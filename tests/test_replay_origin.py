"""Bounded point-in-time origin, artifact and replay regression tests.

Every fixture here is deliberately small and in-memory/temp-database based so
the suite stays fast while exercising the Task 5 audit cases: strict origin
cutoffs, artifact eligibility, revision/correction invariance, same-day and
midnight exclusion, deployment/replay parity, fallbacks, predeclaration
freezing and paired replay seeds/case IDs.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sqlite3
import unittest
import contextlib
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np

from . import (absence_pilot, backtest, calibration, closing, form,
               form_validation, injury_report_history, joint_validation,
               opportunity_validation, replay_origin, revision_store,
               role_validation, schedule, service, short_game, sources,
               thin_history, weekly, weekly_validation)
from .context import TeamHistory
from .model import (BONUSES, SIMULATION_SEED_VERSION, VERSION, forecast, score,
                    scoring_version)
from .service import _save_appearances, _save_team_games, connect, pack, unpack


STANDARD_WEIGHTS = {
    "pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0,
    "to": -1.0, "fg3m": 0.5, "oreb": 0.2, "dreb": 0.8,
}


def deployable_calibration_payload(
        through="2026-12-01", *, cdf=None, count_stats=(), box_stats=(),
        model_version=VERSION, scoring_version_value=None, scope=None,
        fit_information_cutoff=None, source="refresh_fit_at_origin",
        manifest_sha256="a" * 64, predeclaration_sha256="b" * 64,
        evidence_class="predeclared_release_check", gate_passed=True,
        retained_default=False, real_evidence=True, **overrides):
    """Synthetic D01a-shaped contract fixture for a calibration result.

    Mirrors the D01a producer result* shape: the explicit C12 release-gate
    fields in ``releaseCheck``/``fitMetadata``/``replayProvenance`` plus the
    frozen ``fitManifest``/``fitIdentity`` and scope evidence, without any
    D01b-only wrapper disposition key (D01a does not emit one).  All fixtures
    are synthetic contract-only and confer no real evidence or activation
    authority.
    """
    weights = {str(key): float(value)
               for key, value in STANDARD_WEIGHTS.items()}
    score_version = scoring_version_value or scoring_version(weights)
    cutoff = fit_information_cutoff or through
    if scope is None:
        scope_record = {
            "requestedLeague": "L",
            "requestedSeason": "2026",
            "requestedRoster": "R",
            "scoringSource": "test_origin_snapshot",
            "scoringStrictPointInTime": True,
            "scoringWeightsSha256": replay_origin._scope_digest(weights),
        }
    else:
        scope_record = dict(scope)
    accuracy_status = (
        "predeclared_release_check_real_evidence_declared"
        if real_evidence else
        "predeclared_release_check_no_real_evidence_declaration")
    gate_status = (
        "CANDIDATE_PASSED_RELEASE_GATE" if gate_passed and not retained_default
        else "CANDIDATE_FAILED_RELEASE_GATE_DEFAULT_RETAINED")
    thresholds = [22.0, 22.25, 22.5]
    cdf_list = list(cdf) if cdf is not None else None
    candidate_config = {
        "countStats": list(count_stats),
        "boxScoreCountStats": list(box_stats),
        "matchupEnabled": False,
        "historicalWeight": 0.0,
        "calibrated": bool(cdf is not None),
        "scoreThresholds": list(thresholds),
        "cdfFrozenMap": cdf_list,
        "cdfFrozenMapSha256": ("c" * 64 if cdf is not None else None),
    }
    reference_config = {
        "countStats": [],
        "boxScoreCountStats": [],
        "matchupEnabled": False,
        "historicalWeight": 0.0,
        "calibrated": False,
        "scoreThresholds": list(thresholds),
        "cdfFrozenMap": None,
        "cdfFrozenMapSha256": None,
    }
    released_config = (dict(reference_config)
                       if (retained_default or not gate_passed)
                       else dict(candidate_config))
    fit_manifest = {
        "version": "c12-fit-manifest-1",
        "manifestSha256": manifest_sha256,
        "predeclarationSha256": predeclaration_sha256,
        "modelVersion": model_version,
        "scoringVersion": score_version,
        "fitInformationCutoff": cutoff,
        "candidateConfig": copy.deepcopy(candidate_config),
        "referenceConfig": copy.deepcopy(reference_config),
    }
    fit_identity = {
        "identityVersion": "c11-prefix-fit-cache-1",
        "contractVersion": "c11-prefix-fit-cache-1",
        "fitKind": "released_calibration_fit",
        "cacheKey": replay_origin.canonical_json_sha256({
            "manifestSha256": manifest_sha256,
            "predeclarationSha256": predeclaration_sha256,
            "cutoff": cutoff,
            "modelVersion": model_version,
            "scoringVersion": score_version,
            "scope": scope_record,
        }),
        "fitCutoff": cutoff,
        "through": through,
        "config": {
            "fitKind": "released_calibration_fit",
            "fitCutoff": cutoff,
            "through": through,
            "modelVersion": model_version,
            "scoringVersion": None,
            "computedScoringVersion": None,
            "scoringWeightsDigest": scope_record.get(
                "scoringWeightsSha256") or replay_origin._scope_digest(weights),
            "scoringWeights": weights,
            "scope": {
                "league": scope_record.get("requestedLeague"),
                "season": scope_record.get("requestedSeason"),
                "roster": scope_record.get("requestedRoster"),
            },
            "manifestIdentity": None,
        },
    }
    payload = {
        "modelVersion": model_version,
        "through": through,
        "method": "shrunk_empirical_rank_pool",
        "calibrated": bool(cdf is not None),
        "matchupEnabled": False,
        "historicalWeight": 0.0,
        "cdf": cdf,
        "countStats": list(count_stats),
        "boxScoreCountStats": list(box_stats),
        "source": source,
        "fitMetadata": {
            "version": "c10a-fit-metadata-1",
            "fitStatus": "fit_authoritative_labels",
            "authoritativeFitEligible": True,
            "diagnosticOnly": False,
            "originEvidenceAuthoritative": True,
            "legacyDiagnosticFallback": False,
            "fitInformationCutoff": cutoff,
            "fitInformationCutoffBoundary": cutoff,
            "fitInformationCutoffSemantics": "exclusive",
            "fitInformationCutoffSource": "refresh_issued",
            "scoringVersion": score_version,
            "modelVersion": model_version,
            "approximationLabels": [],
            "originApproximationLabels": [],
            "fitManifestSha256": manifest_sha256,
            "predeclarationSha256": predeclaration_sha256,
            "gatePassed": bool(gate_passed),
            "gateStatus": gate_status,
            "retainedDefault": bool(retained_default),
            "releasedFallbackRetained": bool(
                not gate_passed or retained_default),
            "evidenceClass": evidence_class,
            "accuracyClaimStatus": accuracy_status,
            "fitIdentity": copy.deepcopy(fit_identity),
            "evidenceScope": copy.deepcopy(scope_record),
        },
        "replayProvenance": {
            "evidenceClass": evidence_class,
            "historicalRetrospective": False,
            "syntheticFixture": False,
            "untouchedReleaseCheck": True,
            "accuracyClaimStatus": accuracy_status,
            "originEvidenceAuthoritative": True,
            "approximationLabels": [],
            "originApproximationLabels": [],
            "fitInformationCutoff": cutoff,
            "fitInformationCutoffAuthoritative": True,
            "fitManifestSha256": manifest_sha256,
            "predeclarationSha256": predeclaration_sha256,
            "fitIdentity": copy.deepcopy(fit_identity),
            "evidenceScope": copy.deepcopy(scope_record),
        },
        "releaseCheck": {
            "version": "c12-release-gate-1",
            "selectionGateVersion": "c12-selection-gate-1",
            "role": "later_matched_release_check",
            "selectionRole": "training_plus_development_selection",
            "releaseCheckRole":
                "frozen_candidate_vs_reference_release_check",
            "gatePassed": bool(gate_passed),
            "gateStatus": gate_status,
            "retainedDefault": bool(retained_default),
            "failedReasons": [] if gate_passed else [
                "CANDIDATE_NOT_DEPLOYABLE"],
            "rules": [
                {"rule": "combinedCountArm", "applicable": True,
                 "passed": bool(gate_passed)},
                {"rule": "matchedReleaseCheckSample", "applicable": True,
                 "passed": True, "matchedCases": 65, "requiredCases": 65},
            ],
            "matchedCaseCount": 65,
            "evidenceClass": evidence_class,
            "untouchedReleaseCheck": True,
            "historicalRetrospective": False,
            "syntheticFixture": False,
            "realEvidence": bool(real_evidence),
            "independentPerformanceEstimate": bool(real_evidence),
            "accuracyClaimStatus": accuracy_status,
            "frozenPredictionsPreserved": True,
            "selectionUsesReleaseCheckOutcomes": False,
            "releaseCheckOutcomesUsedInSelection": False,
            "releaseCheckOutcomesUsedInFrozenPredictions": False,
            "manifestSha256": manifest_sha256,
            "predeclarationSha256": predeclaration_sha256,
            "scoringVersion": score_version,
            "modelVersion": model_version,
            "candidateConfig": copy.deepcopy(candidate_config),
            "referenceConfig": copy.deepcopy(reference_config),
            "releasedConfig": copy.deepcopy(released_config),
        },
        "selectionGate": {
            "selectionUsesReleaseCheckOutcomes": False,
            "candidateSelectionCompletedBeforeReleaseCheck": True,
            "fitManifest": copy.deepcopy(fit_manifest),
            "predeclaration": {
                "predeclarationSha256": predeclaration_sha256},
        },
        "fitManifest": copy.deepcopy(fit_manifest),
        "fitIdentity": copy.deepcopy(fit_identity),
    }
    payload.update(copy.deepcopy(overrides))
    return payload


def make_row(day, *, game=None, player="p1", team="DEN", opponent="LAL",
             minutes=30.0, starter=True, fga=16, fgm=7, fg3a=5, fg3m=2,
             fta=4, ftm=3, oreb=1, dreb=5, ast=4, stl=1, blk=0, tov=2,
             pf=2, quarter=True):
    row = {
        "game": game or f"g-{player}-{day}", "date": day, "player": player,
        "team": team, "opponent": opponent, "min": minutes, "starter": starter,
        "status": "played", "fga": fga, "fgm": fgm, "fg3a": fg3a, "fg3m": fg3m,
        "fta": fta, "ftm": ftm, "oreb": oreb, "dreb": dreb, "ast": ast,
        "stl": stl, "blk": blk, "tov": tov, "pf": pf, "tf": 0, "ff": 0,
        "pts": 2 * (fgm - fg3m) + 3 * fg3m + ftm,
    }
    if quarter:
        cells = [{"seconds": minutes * 60 / 4, "attempts": [0, 0, 0],
                  "makes": [0, 0, 0]} for _ in range(4)]
        cells.append({"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]})
        row["quarter"] = cells
        cells[3]["attempts"] = [fga - fg3a, fg3a, fta]
        cells[3]["makes"] = [fgm - fg3m, fg3m, ftm]
    return row


def team_fixture_rows(game, day, *, pace=100.0, edge=0.0):
    rows = []
    for team, opp, off in (("DEN", "LAL", 114 + edge), ("LAL", "DEN", 114)):
        rows.append({
            "game": game, "date": day, "team": team, "opponent": opp,
            "pace": pace, "off_rating": off, "def_rating": 108.0,
            "opp_tov_per100": 14.0, "opp_misses_per100": 45.0,
            "opp_fta_per100": 20.0,
        })
    return rows


def ingest_injury_edition(db, published, status, *, observed=None,
                          game_id="target1", date="2026-12-08",
                          home="DEN", away="LAL", team="DEN",
                          player="p0", detail="Ankle"):
    observed = observed or published
    payload = {
        "schemaVersion": "report-edition-a14b-1",
        "parserVersion": "test-parser-1",
        "issued": published,
        "observedAt": observed,
        "reportDate": date,
        "reportDates": [date],
        "games": [{
            "gameId": game_id, "date": date, "home": home, "away": away,
            "matchup": f"{away}@{home}", "tipoff": f"{date}T00:30:00Z",
            "slots": [
                {"team": home, "opponent": away, "status": "submitted",
                 "explicitNotYetSubmitted": False, "statusRowSeen": True,
                 "teamNamedInReport": True},
                {"team": away, "opponent": home, "status": "submitted",
                 "explicitNotYetSubmitted": False, "statusRowSeen": True,
                 "teamNamedInReport": True},
            ],
        }],
        "matchedReports": [{
            "gameId": game_id, "playerId": player, "team": team,
            "status": status, "detail": detail,
            "statusSource": "NBA_INJURY_REPORT",
            "rawPlayer": "Player, Test",
        }],
    }
    return injury_report_history.ingest_edition(
        db, payload, source="NBA_INJURY_REPORT", observed_at=observed,
        recorded_at=observed)


def find_key(value, key):
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for item in value.values():
            found = find_key(item, key)
            if found is not None:
                return found
    elif isinstance(value, (list, tuple)):
        for item in value:
            found = find_key(item, key)
            if found is not None:
                return found
    return None


def strip_private_meta(value):
    """Drop replay-only revision metadata before comparing feature rows."""
    if isinstance(value, dict):
        return {key: strip_private_meta(item) for key, item in value.items()
                if not str(key).startswith("_")}
    if isinstance(value, list):
        return [strip_private_meta(item) for item in value]
    return value


class OriginTimeAndArtifactTest(unittest.TestCase):
    def test_noon_utc_rule_and_target_date_cap(self):
        self.assertEqual(
            replay_origin.known_date_bound("2026-12-08T12:00:00+00:00"),
            "2026-12-08")
        self.assertEqual(
            replay_origin.known_date_bound("2026-12-08T11:59:59+00:00"),
            "2026-12-07")
        self.assertEqual(
            replay_origin.known_date_bound("2026-12-08T00:00:00+00:00"),
            "2026-12-07")
        self.assertEqual(
            replay_origin.known_date_bound("2026-12-08T12:00:00+00:00",
                                           "2026-12-07"),
            "2026-12-07")
        self.assertEqual(
            replay_origin.known_date_bound("2026-12-08T12:00:00+00:00",
                                           policy="refresh"),
            "2026-12-09")
        self.assertEqual(
            replay_origin.known_date_bound(
                "2026-12-07T18:00:00+00:00", "2026-12-08",
                policy="refresh", date_bound_inclusive="2026-12-07"),
            "2026-12-08")

    def test_same_day_and_et_utc_midnight_games_are_excluded(self):
        # Late ET game on Dec 7: final crosses UTC midnight at 05:30Z Dec 8.
        rows = {
            "p1": [
                make_row("2026-12-06", game="g-prior", player="p1"),
                make_row("2026-12-07", game="g-late-et", player="p1"),
                make_row("2026-12-08", game="g-next", player="p1"),
            ],
        }
        # Older game is known long before; late game becomes known at 05:30Z.
        rows["p1"][0]["known_from"] = "2026-12-07T12:00:00+00:00"
        rows["p1"][1]["known_from"] = "2026-12-08T05:30:00+00:00"
        rows["p1"][2]["known_from"] = "2026-12-08T05:30:00+00:00"
        index = replay_origin.EvidenceIndex.from_data(rows, [], snapshots=[])
        # 01:00Z Dec 8 is 20:00 ET Dec 7, during the late game.  Noon rule
        # excludes every game dated Dec 7 (bound Dec 7 exclusive).
        early = index.evidence(
            "2026-12-08T01:00:00+00:00", target_date="2026-12-08",
            policy="strict", include_team=False, include_role_events=False,
            include_injuries=False, scoring_weights=STANDARD_WEIGHTS,
            scoring_provenance="test_explicit")
        self.assertEqual([r["game"] for r in early["histories"]["p1"]],
                         ["g-prior"])
        # At 05:00Z the late ET game is not known yet (known_from 05:30Z) and
        # the strict noon rule still conservatively excludes Dec 7.
        before_final = index.evidence(
            "2026-12-08T05:00:00+00:00", target_date="2026-12-08",
            policy="strict", include_team=False, include_role_events=False,
            include_injuries=False, scoring_weights=STANDARD_WEIGHTS,
            scoring_provenance="test_explicit")
        self.assertNotIn("g-late-et",
                         [r["game"] for r in before_final["histories"]["p1"]])
        # At noon UTC Dec 8 the completed Dec 7 game is known, while the
        # target-date Dec 8 game is still excluded by the target date cap.
        noon = index.evidence(
            "2026-12-08T12:00:00+00:00", target_date="2026-12-08",
            policy="strict", include_team=False, include_role_events=False,
            include_injuries=False, scoring_weights=STANDARD_WEIGHTS,
            scoring_provenance="test_explicit")
        self.assertEqual(sorted(r["game"] for r in noon["histories"]["p1"]),
                         ["g-late-et", "g-prior"])
        # Refresh policy admits same-day finals only when explicitly allowed.
        refresh_filtered = index.evidence(
            "2026-12-08T06:00:00+00:00", target_date="2026-12-08",
            policy="refresh", date_bound_inclusive="2026-12-07",
            include_same_day_finals=True, same_day_date="2026-12-07",
            allowed_same_day_games=(), include_team=False,
            include_role_events=False, include_injuries=False,
            scoring_weights=STANDARD_WEIGHTS, scoring_provenance="test_explicit")
        self.assertNotIn("g-late-et",
                         [r["game"] for r in refresh_filtered["histories"]["p1"]])
        refresh_allowed = index.evidence(
            "2026-12-08T06:00:00+00:00", target_date="2026-12-08",
            policy="refresh", date_bound_inclusive="2026-12-07",
            include_same_day_finals=True, same_day_date="2026-12-07",
            allowed_same_day_games=("g-late-et",), include_team=False,
            include_role_events=False, include_injuries=False,
            scoring_weights=STANDARD_WEIGHTS, scoring_provenance="test_explicit")
        self.assertIn("g-late-et",
                      [r["game"] for r in refresh_allowed["histories"]["p1"]])
        self.assertNotIn("g-next",
                         [r["game"] for r in refresh_allowed["histories"]["p1"]])

    def test_artifact_cutoff_availability_version_and_fallback(self):
        payload = deployable_calibration_payload(
            "2026-12-15", scoring_version_value="score-v1")
        through_15 = replay_origin.make_artifact(
            "calibration", payload, fit_cutoff="2026-12-15",
            available_at="2026-12-15T12:00:00+00:00",
            model_version=VERSION, scoring_version_value="score-v1")
        future_available = replay_origin.make_artifact(
            "calibration", payload, fit_cutoff="2026-12-05",
            available_at="2026-12-09T12:00:00+00:00",
            model_version=VERSION, scoring_version_value="score-v1")
        before_origin = replay_origin.make_artifact(
            "calibration", payload, fit_cutoff="2026-12-05",
            available_at="2026-12-06T12:00:00+00:00",
            model_version=VERSION, scoring_version_value="score-v1")
        records = []
        for envelope in (through_15, future_available, before_origin):
            key = replay_origin.artifact_key(envelope)
            records.append(replay_origin.parse_artifact_record(
                key, replay_origin.pack(envelope)))
        rejected = replay_origin.select_artifact_from_records(
            records[:1], kind="calibration",
            origin="2026-12-07T12:00:00+00:00", target_date="2026-12-07",
            model_version=VERSION, scoring_version_value="score-v1",
            version=VERSION)
        self.assertFalse(rejected["available"])
        self.assertEqual(rejected["reason"], "NO_ELIGIBLE_ARTIFACT")
        self.assertIn("ARTIFACT_FIT_CUTOFF_NOT_BEFORE_ORIGIN",
                      [row["reason"] for row in rejected["candidates"]])
        # Same fit cutoff on the bound day is still rejected (strictly before).
        bound_day = replay_origin.select_artifact_from_records(
            records[:1], kind="calibration",
            origin="2026-12-15T12:00:00+00:00", target_date="2026-12-15",
            model_version=VERSION, scoring_version_value="score-v1",
            version=VERSION)
        self.assertFalse(bound_day["available"])
        eligible = replay_origin.select_artifact_from_records(
            records[:1], kind="calibration",
            origin="2026-12-16T12:00:00+00:00", target_date="2026-12-16",
            model_version=VERSION, scoring_version_value="score-v1",
            version=VERSION)
        self.assertTrue(eligible["available"])
        self.assertTrue(eligible["strictProspective"])
        self.assertTrue(eligible["available"])
        # Availability after the origin is rejected even with an early fit.
        late_available = replay_origin.select_artifact_from_records(
            records[1:2], kind="calibration",
            origin="2026-12-07T12:00:00+00:00", target_date="2026-12-07",
            model_version=VERSION, scoring_version_value="score-v1",
            version=VERSION)
        self.assertFalse(late_available["available"])
        self.assertIn("ARTIFACT_AVAILABLE_AFTER_ORIGIN",
                      [row["reason"] for row in late_available["candidates"]])
        # The early artifact wins at Dec 7; the later one becomes eligible at
        # Dec 16 and is preferred because it has the newer fit cutoff.
        early_pick = replay_origin.select_artifact_from_records(
            records, kind="calibration", origin="2026-12-07T12:00:00+00:00",
            target_date="2026-12-07", model_version=VERSION,
            scoring_version_value="score-v1", version=VERSION)
        self.assertTrue(early_pick["available"])
        self.assertEqual(early_pick["fitCutoff"], "2026-12-05")
        later_pick = replay_origin.select_artifact_from_records(
            records, kind="calibration", origin="2026-12-16T12:00:00+00:00",
            target_date="2026-12-16", model_version=VERSION,
            scoring_version_value="score-v1", version=VERSION)
        self.assertEqual(later_pick["fitCutoff"], "2026-12-15")
        # Version/scoring/model mismatches never select.
        for kwargs in (
                {"version": "other-version"},
                {"model_version": "other-model"},
                {"scoring_version_value": "score-v2"}):
            mismatch = replay_origin.select_artifact_from_records(
                records, kind="calibration",
                origin="2026-12-16T12:00:00+00:00", target_date="2026-12-16",
                version=kwargs.get("version", VERSION),
                model_version=kwargs.get("model_version", VERSION),
                scoring_version_value=kwargs.get("scoring_version_value", "score-v1"))
            self.assertFalse(mismatch["available"], kwargs)
        # Legacy calibration rows remain readable/labelled unversioned, but a
        # legacy cache payload that never carried deployable/gate provenance is
        # excluded from serving selection under the D01b disposition contract.
        legacy_body = pack({"through": "2026-12-15", "modelVersion": VERSION,
                            "historicalWeight": 0.0, "matchupEnabled": False})
        legacy = replay_origin.parse_artifact_record(
            f"validation:score-v1:{VERSION}", legacy_body)
        self.assertTrue(legacy["legacy"])
        self.assertEqual(legacy["fitCutoff"], "2026-12-15")
        legacy_pick = replay_origin.select_artifact_from_records(
            [legacy], kind="calibration", origin="2026-12-16T12:00:00+00:00",
            target_date="2026-12-16", version=VERSION,
            scoring_version_value="score-v1")
        self.assertFalse(legacy_pick["available"])
        legacy_candidate = [
            row for row in legacy_pick["candidates"]
            if row["key"] == f"validation:score-v1:{VERSION}"][0]
        self.assertEqual(legacy_candidate["reason"],
                         "CALIBRATION_GATE_MISSING")
        self.assertIn(
            "CALIBRATION_DISPOSITION_NOT_EXPLICITLY_DEPLOYABLE",
            legacy_candidate["deploymentDisposition"]["reasons"])
        # A legacy row that does carry the explicit deployable disposition and
        # real release gate remains selectable, labelled unversioned/non-strict.
        qualified_legacy = deployable_calibration_payload(
            "2026-12-15", scoring_version_value="score-v1",
            model_version=VERSION, source="legacy_qualified")
        legacy_qualified = replay_origin.parse_artifact_record(
            f"validation:score-v1:{VERSION}", pack(qualified_legacy))
        legacy_qualified_pick = replay_origin.select_artifact_from_records(
            [legacy_qualified], kind="calibration",
            origin="2026-12-16T12:00:00+00:00", target_date="2026-12-16",
            version=VERSION, scoring_version_value="score-v1")
        self.assertTrue(legacy_qualified_pick["available"])
        self.assertFalse(legacy_qualified_pick["strictProspective"])
        self.assertIn("LEGACY_UNVERSIONED_ARTIFACT",
                      legacy_qualified_pick["approximationLabels"])
        self.assertIn("ARTIFACT_AVAILABILITY_UNKNOWN",
                      legacy_qualified_pick["approximationLabels"])
        # Legacy HMM/closing through timestamps are exclusive cutoffs.
        hmm = replay_origin.parse_artifact_record(
            f"form_hmm:{form.HMM_VERSION}",
            pack({"through": "2026-12-08T00:00:00+00:00", "states": []}))
        self.assertEqual(hmm["fitCutoff"], "2026-12-07")
        close = replay_origin.parse_artifact_record(
            f"closing_model:{closing.CLOSING_VERSION}",
            pack({"through": "2026-12-08T00:00:00+00:00", "model": {}}))
        self.assertEqual(close["fitCutoff"], "2026-12-07")

    def test_missing_artifact_fallback_and_unavailable_evidence_labels(self):
        day = date(2026, 12, 1)
        rows = {"p1": [make_row((day + timedelta(days=i * 2)).isoformat(),
                                game=f"g{i}", player="p1") for i in range(8)]}
        index = replay_origin.EvidenceIndex.from_data(
            rows, team_fixture_rows("g0", day.isoformat()), snapshots=[])
        evidence = index.evidence(
            "2026-12-07T12:00:00+00:00", target_date="2026-12-08",
            policy="strict", fallback_weights=STANDARD_WEIGHTS,
            fallback_scoring_provenance="predeclared_test_fallback",
            model_version=VERSION, calibration_mode="artifact_then_uncalibrated",
            include_team=True, include_role_events=True, include_injuries=True,
            include_schedule=True)
        config = evidence["calibration"]
        self.assertEqual(config["source"], "uncalibrated_fallback")
        self.assertFalse(config["calibrated"])
        self.assertEqual(config["artifact"]["reason"],
                         "NO_ELIGIBLE_CALIBRATION_ARTIFACT")
        self.assertIn("UNCALIBRATED_FALLBACK_MISSING_ARTIFACT",
                      evidence["approximations"])
        self.assertIn("NO_ORIGIN_SNAPSHOT_FALLBACK_LEAGUE_WEIGHTS",
                      evidence["approximations"])
        self.assertIn("ROSTER_AT_ORIGIN_UNAVAILABLE", evidence["approximations"])
        self.assertEqual(evidence["sources"]["schedule"]["reason"],
                         "NO_SCHEDULE_INPUT")
        self.assertEqual(evidence["sources"]["identity"]["status"],
                         "unavailable_no_origin_snapshot")
        reasons = {item["evidence"]: item["reason"] for item in evidence["unavailable"]}
        self.assertEqual(reasons["calibration_artifact"],
                         "NO_ELIGIBLE_CALIBRATION_ARTIFACT")
        self.assertFalse(evidence["strictProspective"])
        # Deliberate ablations are separate from unavailable evidence.
        ablated = index.evidence(
            "2026-12-07T12:00:00+00:00", target_date="2026-12-08",
            scoring_weights=STANDARD_WEIGHTS, scoring_provenance="explicit",
            calibration_mode="none", include_team=False,
            include_role_events=False, include_injuries=False)
        self.assertEqual(ablated["sources"]["teamGames"]["status"],
                         "disabled_deliberate_ablation")
        self.assertEqual(ablated["sources"]["roleEvents"]["status"],
                         "disabled_deliberate_ablation")
        self.assertEqual(ablated["sources"]["injuries"]["status"],
                         "disabled_deliberate_ablation")
        self.assertIsNone(ablated["calibration"])
        self.assertTrue({"teamGames", "role_events", "injuries", "calibration"}
                        <= set(ablated["ablations"]))

    def test_predeclaration_validation_and_sha_sidecar(self):
        manifest = {
            "criteriaVersion": "test-replay-1",
            "frozenAt": "2026-12-20T00:00:00Z",
            "splits": {
                "train": {"from": "2025-10-21", "to": "2025-12-31"},
                "development": {"from": "2026-10-01", "to": "2026-11-30"},
                "holdout": {"from": "2026-12-01", "to": "2026-12-15"},
            },
            "sampling": {"maxCases": 100, "rule": "sha256"},
            "leadOrigins": ["target_date_minus_1d_noon_utc"],
            "seed": 20261220,
            "metrics": ["crps", "meanStrictBeatBrier"],
            "gate": {"rule": "strictly lower CRPS and beat Brier"},
        }
        replay_origin.validate_predeclaration(manifest)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(json.dumps(manifest))
            digest = replay_origin.canonical_sha256(manifest)
            Path(str(path) + ".sha256").write_text(digest + "\n")
            self.assertEqual(replay_origin.load_predeclaration(path)["seed"], 20261220)
            Path(str(path) + ".sha256").write_text("0" * 64)
            with self.assertRaises(ValueError):
                replay_origin.load_predeclaration(path)
        for mutation in (
                lambda m: m.pop("metrics"),
                lambda m: m["splits"]["development"].update({"from": "2025-12-01"}),
                lambda m: m.update({"seed": "not-an-int"}),
                lambda m: m["splits"]["holdout"].update({"from": "2026-11-15"}),
                lambda m: m.update({"gate": {}}),
                lambda m: m["splits"]["train"].update({"to": "2026-10-02"})):
            candidate = json.loads(json.dumps(manifest))
            mutation(candidate)
            if candidate == manifest:
                # empty gate still present is acceptable; require a real mutation
                continue
            with self.assertRaises((ValueError, KeyError, TypeError)):
                replay_origin.validate_predeclaration(candidate)


class PointInTimeCutoffContractTest(unittest.TestCase):
    """Shared A01a cutoff, identity, availability and fit-manifest contract."""

    def test_cutoff_resolution_strict_equality_offsets_date_only_and_folds(self):
        date_only = replay_origin.resolve_cutoff("2026-10-28")
        self.assertEqual(date_only["value"], "2026-10-28")
        self.assertTrue(date_only["dateOnly"])
        self.assertEqual(date_only["boundary"], "2026-10-29T00:00:00+00:00")
        self.assertEqual(date_only["latestIncludedDate"], "2026-10-28")
        self.assertEqual(
            date_only["latestAllowedInputAvailability"],
            "2026-10-28T23:59:59.999999+00:00")
        self.assertEqual(
            date_only["semantics"], "date_only_inclusive_end_of_utc_day")
        offset = replay_origin.resolve_cutoff("2026-10-28T14:30:00-04:00")
        self.assertEqual(offset["value"], "2026-10-28T18:30:00+00:00")
        self.assertEqual(offset["boundary"], "2026-10-28T18:30:00+00:00")
        self.assertFalse(offset["dateOnly"])
        self.assertEqual(
            replay_origin.resolve_cutoff("2026-10-28T18:30:00Z")["value"],
            "2026-10-28T18:30:00+00:00")
        crossing = replay_origin.resolve_cutoff("2026-10-28T23:30:00-04:00")
        self.assertEqual(crossing["value"], "2026-10-29T03:30:00+00:00")
        self.assertEqual(crossing["latestIncludedDate"], "2026-10-29")
        self.assertTrue(replay_origin.is_placeholder_cutoff(
            "fixture_mock_no_training_split"))
        self.assertFalse(replay_origin.is_placeholder_cutoff("2026-10-28"))

        # Audit reproduction: target Oct 29 with Oct 24 and Oct 29 origins.
        with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
            replay_origin.validate_information_cutoff(
                "2026-10-28", origin="2026-10-24T12:00:00+00:00",
                target_date="2026-10-29", context="target_oct29_oct24")
        self.assertEqual(
            replay_origin.validate_information_cutoff(
                "2026-10-28", origin="2026-10-29T12:00:00+00:00",
                target_date="2026-10-29", context="target_oct29_oct29"),
            "2026-10-28")
        # Exact timestamp equality is ineligible, including via UTC offsets.
        for cutoff, origin in (
                ("2026-10-29T12:00:00+00:00", "2026-10-29T12:00:00+00:00"),
                ("2026-10-29T08:00:00-04:00", "2026-10-29T12:00:00+00:00"),
                ("2026-10-29T12:00:00+00:00", "2026-10-29T08:00:00-04:00")):
            with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
                replay_origin.validate_information_cutoff(
                    cutoff, origin=origin, target_date="2026-10-30")
        self.assertEqual(
            replay_origin.validate_information_cutoff(
                "2026-10-29T07:59:59-04:00",
                origin="2026-10-29T12:00:00+00:00",
                target_date="2026-10-30"),
            "2026-10-29T11:59:59+00:00")
        # Date-only same-day noon and next-midnight boundary are excluded.
        with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
            replay_origin.validate_information_cutoff(
                "2026-10-29", origin="2026-10-29T12:00:00+00:00",
                target_date="2026-10-30")
        with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
            replay_origin.validate_information_cutoff(
                "2026-10-28", origin="2026-10-29T00:00:00+00:00",
                target_date="2026-10-29")
        self.assertEqual(
            replay_origin.validate_information_cutoff(
                "2026-10-28", origin="2026-10-29T00:00:01+00:00",
                target_date="2026-10-29"),
            "2026-10-28")
        # Target-date and evaluation-start constraints remain additional.
        with self.assertRaisesRegex(ValueError, "targetDate"):
            replay_origin.validate_information_cutoff(
                "2026-10-28T08:00:00+00:00",
                origin="2026-10-28T12:00:00+00:00",
                target_date="2026-10-28")
        with self.assertRaisesRegex(ValueError, "evaluation block start"):
            replay_origin.validate_information_cutoff(
                "2026-10-01T06:00:00+00:00",
                origin="2026-10-01T12:00:00+00:00",
                target_date="2026-10-02", evaluation_start="2026-10-01")
        # Rolling fold constraints stay additional to the origin check.
        self.assertEqual(
            replay_origin.validate_information_cutoff(
                "2026-10-28", origin="2026-10-29T12:00:00+00:00",
                target_date="2026-10-29", fold=6),
            "2026-10-28")
        with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
            replay_origin.validate_information_cutoff(
                "2026-10-28", origin="2026-10-24T12:00:00+00:00",
                target_date="2026-10-29", fold=6)
        with self.assertRaisesRegex(ValueError, "exceeds fold 6 trainEnd"):
            replay_origin.validate_information_cutoff(
                "2026-10-29T06:00:00+00:00",
                origin="2026-10-29T12:00:00+00:00",
                target_date="2026-10-30", fold=6)
        with self.assertRaisesRegex(ValueError, "outside fold 6 validation window"):
            replay_origin.validate_information_cutoff(
                "2026-10-28", origin="2026-12-01T12:00:00+00:00",
                target_date="2026-12-01", fold=6)
        # Both estimator and calibration cutoffs must strictly precede origin.
        with self.assertRaisesRegex(ValueError, "calibrationCutoff"):
            replay_origin.validate_information_cutoff(
                "2026-10-28", origin="2026-10-29T12:00:00+00:00",
                target_date="2026-10-29", calibration_cutoff="2026-10-29")
        with self.assertRaisesRegex(ValueError, "fit cutoff leakage: calibrationCutoff"):
            replay_origin.validate_information_cutoff(
                "2026-10-28", origin="2026-10-29T12:00:00+00:00",
                target_date="2026-10-29",
                calibration_cutoff="2026-10-29T12:00:00+00:00")
        self.assertEqual(
            replay_origin.validate_information_cutoff(
                "2026-10-28", origin="2026-10-29T12:00:00+00:00",
                target_date="2026-10-29",
                calibration_cutoff="2026-10-28T18:00:00+00:00"),
            "2026-10-28")
        # Every fitted-artifact role cutoff is validated with the same rule.
        all_roles = {
            role: "2026-10-28T12:00:00+00:00"
            for role in replay_origin.FIT_ARTIFACT_ROLES
        }
        validated_roles = replay_origin.validate_artifact_cutoffs(
            all_roles, origin="2026-10-29T12:00:00+00:00",
            target_date="2026-10-29")
        self.assertEqual(set(validated_roles),
                         set(replay_origin.FIT_ARTIFACT_ROLES))
        bad_role = dict(all_roles)
        bad_role["threshold_grid"] = "2026-10-29T12:00:00+00:00"
        with self.assertRaisesRegex(
                ValueError, "fit cutoff leakage: artifactCutoffs\\[threshold_grid\\]"):
            replay_origin.validate_artifact_cutoffs(
                bad_role, origin="2026-10-29T12:00:00+00:00")
        with self.assertRaisesRegex(ValueError, "unknown artifactCutoffs role"):
            replay_origin.validate_artifact_cutoffs(
                {"not_a_role": "2026-10-28"},
                origin="2026-10-29T12:00:00+00:00")

    def test_fit_manifest_inputs_authoritative_date_only_overlap_and_later_correction(self):
        rev1 = {
            "source": "appearance_revisions", "revisionId": "rev-100",
            "availableAt": "2026-10-27T22:00:00+00:00",
            "evidenceQuality": "recorded_observation",
        }
        rev2 = {
            "source": "official_box_publication", "revisionId": "box-100",
            "availableAt": "2026-10-28T01:30:00+00:00",
            "evidenceQuality": "verified_publication",
        }
        manifest = replay_origin.make_fit_manifest(
            fit_information_cutoff="2026-10-28",
            training_outcome_ids=["2026-10-27|g1|p1"],
            training_outcome_date_range={"from": "2026-10-01", "to": "2026-10-27"},
            model_version="pit-model-1", calibration_version="pit-cal-1",
            preprocessing_version="pit-prep-1", feature_version="pit-feat-1",
            fit_type="retrospective_reconstruction",
            # Actual execution timestamp is separate from simulated cutoff.
            execution_timestamp="2026-12-20T18:30:00-05:00",
            inputs=[rev1, rev2],
            artifact_cutoffs={"threshold_grid": "2026-10-28"},
            calibration_information_cutoff="2026-10-28T12:00:00+00:00")
        self.assertEqual(manifest["fitInformationCutoff"], "2026-10-28")
        self.assertTrue(manifest["fitInformationCutoffDateOnly"])
        self.assertEqual(
            manifest["fitInformationCutoffBoundary"],
            "2026-10-29T00:00:00+00:00")
        self.assertEqual(
            manifest["maxInputAvailability"],
            "2026-10-28T01:30:00+00:00")
        self.assertEqual(manifest["maxInputAvailabilitySource"],
                         "computed_from_inputs")
        self.assertTrue(manifest["authoritative"])
        self.assertEqual(manifest["executionTimestamp"],
                         "2026-12-20T23:30:00+00:00")
        validated = replay_origin.validate_fit_manifest(
            manifest, origin="2026-10-29T12:00:00+00:00",
            target_date="2026-10-29", require_authoritative=True)
        self.assertEqual(validated["authoritative"], True)
        # Equality at the date-only boundary and max input equality fail.
        with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
            replay_origin.validate_fit_manifest(
                manifest, origin="2026-10-29T00:00:00+00:00",
                target_date="2026-10-29")
        # Evaluated outcome overlap is rejected; mutating the evaluated
        # outcome list changes the result without changing training labels.
        with self.assertRaisesRegex(ValueError, "evaluated outcome"):
            replay_origin.validate_fit_manifest(
                manifest, origin="2026-10-29T12:00:00+00:00",
                evaluated_outcome_ids=["2026-10-27|g1|p1"])
        replay_origin.validate_fit_manifest(
            manifest, origin="2026-10-29T12:00:00+00:00",
            evaluated_outcome_ids=["2026-10-29|g9|p9"])
        self.assertEqual(manifest["trainingOutcomeIds"], ["2026-10-27|g1|p1"])
        # A later corrected appearance revision cannot enter an earlier fit.
        corrected = {
            "source": "appearance_revisions", "revisionId": "rev-100-corrected",
            "availableAt": "2026-10-29T15:00:00+00:00",
            "evidenceQuality": "recorded_observation",
        }
        with self.assertRaisesRegex(ValueError, "exceeds fitInformationCutoff"):
            replay_origin.make_fit_manifest(
                fit_information_cutoff="2026-10-28",
                training_outcome_ids=["2026-10-27|g1|p1"],
                training_outcome_date_range={"from": "2026-10-01", "to": "2026-10-27"},
                model_version="pit-model-1", preprocessing_version="pit-prep-1",
                execution_timestamp="2026-12-20T12:00:00+00:00",
                inputs=[rev1, corrected])
        normalized_corrected = replay_origin.normalize_input_provenance(corrected)
        self.assertTrue(normalized_corrected["authoritative"])
        self.assertEqual(normalized_corrected["availableAt"],
                         "2026-10-29T15:00:00+00:00")
        # Date-only input availability is a conservative diagnostic bound and
        # never qualifies for the authoritative gate.
        date_only = replay_origin.normalize_input_provenance({
            "source": "historical_box", "revisionId": "box-7",
            "availableAt": "2026-10-27"})
        self.assertEqual(date_only["availableAt"],
                         "2026-10-27T23:59:59.999999+00:00")
        self.assertEqual(date_only["evidenceQuality"],
                         "date_level_approximation")
        self.assertFalse(date_only["authoritative"])
        self.assertIn("DATE_LEVEL_AVAILABILITY_APPROXIMATION",
                      date_only["approximationLabels"])
        self.assertEqual(
            replay_origin.normalize_input_provenance(date_only), date_only)
        descriptive = replay_origin.make_fit_manifest(
            fit_information_cutoff="2026-10-28",
            training_outcome_ids=["2026-10-27|g1|p1"],
            training_outcome_date_range={"from": "2026-10-01", "to": "2026-10-27"},
            model_version="pit-model-1", preprocessing_version="pit-prep-1",
            execution_timestamp="2026-12-20T12:00:00+00:00",
            inputs=[date_only])
        self.assertEqual(descriptive["maxInputAvailability"],
                         "2026-10-27T23:59:59.999999+00:00")
        self.assertEqual(
            descriptive["maxInputAvailabilityEvidenceQuality"],
            "date_level_approximation")
        self.assertFalse(descriptive["authoritative"])
        replay_origin.validate_fit_manifest(
            descriptive, origin="2026-10-29T12:00:00+00:00")
        with self.assertRaisesRegex(ValueError, "non-authoritative fit evidence"):
            replay_origin.validate_fit_manifest(
                descriptive, origin="2026-10-29T12:00:00+00:00",
                require_authoritative=True)
        # Date-only maxInputAvailability supplied directly is also
        # conservatively resolved to end of UTC day and non-authoritative.
        supplied_date = replay_origin.make_fit_manifest(
            fit_information_cutoff="2026-10-28",
            training_outcome_ids=["2026-10-27|g1|p1"],
            training_outcome_date_range={"from": "2026-10-01", "to": "2026-10-27"},
            model_version="pit-model-1", preprocessing_version="pit-prep-1",
            execution_timestamp="2026-12-20T12:00:00+00:00",
            max_input_availability="2026-10-28")
        self.assertEqual(supplied_date["maxInputAvailability"],
                         "2026-10-28T23:59:59.999999+00:00")
        self.assertEqual(
            supplied_date["maxInputAvailabilityEvidenceQuality"],
            "date_level_approximation")
        self.assertFalse(supplied_date["authoritative"])
        with self.assertRaisesRegex(
                ValueError, "date-only maxInputAvailability cannot claim authoritative"):
            replay_origin.make_fit_manifest(
                fit_information_cutoff="2026-10-28",
                training_outcome_ids=["2026-10-27|g1|p1"],
                training_outcome_date_range={"from": "2026-10-01", "to": "2026-10-27"},
                model_version="pit-model-1", preprocessing_version="pit-prep-1",
                execution_timestamp="2026-12-20T12:00:00+00:00",
                max_input_availability="2026-10-28",
                max_input_availability_quality="recorded_observation")
        for weak_quality in (None, "unknown", "derived_conservative_bound"):
            date_only_manifest = replay_origin.make_fit_manifest(
                fit_information_cutoff="2026-10-28",
                training_outcome_ids=["2026-10-27|g1|p1"],
                training_outcome_date_range={"from": "2026-10-01", "to": "2026-10-27"},
                model_version="pit-model-1", preprocessing_version="pit-prep-1",
                execution_timestamp="2026-12-20T12:00:00+00:00",
                max_input_availability="2026-10-28",
                max_input_availability_quality=weak_quality)
            self.assertEqual(
                date_only_manifest["maxInputAvailabilityEvidenceQuality"],
                "date_level_approximation")
            self.assertEqual(
                replay_origin.validate_fit_manifest(
                    date_only_manifest,
                    origin="2026-10-29T12:00:00+00:00"),
                date_only_manifest)
        # Placeholder manifests are explicitly non-point-in-time.
        placeholder = replay_origin.make_placeholder_fit_manifest(
            "fixture_mock_no_training_split", model_version="mock-v1")
        self.assertEqual(placeholder["fitManifestStatus"],
                         replay_origin.FIT_MANIFEST_PLACEHOLDER_STATUS)
        self.assertIsNone(placeholder["fitInformationCutoffBoundary"])
        self.assertFalse(placeholder["authoritative"])
        replay_origin.validate_fit_manifest(
            placeholder, allow_placeholder=True)
        with self.assertRaisesRegex(ValueError, "not valid point-in-time"):
            replay_origin.validate_fit_manifest(placeholder)
        with self.assertRaisesRegex(ValueError, "cannot be validated for point-in-time"):
            replay_origin.validate_fit_manifest(
                placeholder, allow_placeholder=True,
                origin="2026-10-29T12:00:00+00:00")
        claiming = dict(placeholder, inputs=[rev1],
                        maxInputAvailability="2026-10-28T01:30:00+00:00",
                        authoritative=True)
        with self.assertRaisesRegex(ValueError, "must not"):
            replay_origin.validate_fit_manifest(
                claiming, allow_placeholder=True)

    def test_repeated_lead_origins_and_later_correction_invariance(self):
        target = "2026-10-29"
        early = replay_origin.canonical_identity(
            origin="2026-10-24T12:00:00+00:00", target_date=target,
            game_id="g-100", player_id="p1")
        late = replay_origin.canonical_identity(
            origin="2026-10-29T08:00:00-04:00", target_date=target,
            game_id="g-100", player_id="p1")
        self.assertEqual(early["outcomeId"], "2026-10-29|g-100|p1")
        self.assertEqual(early["outcomeId"], late["outcomeId"])
        self.assertNotEqual(early["caseId"], late["caseId"])
        self.assertEqual(early["informationCutoff"], early["origin"])
        self.assertEqual(late["origin"], "2026-10-29T12:00:00+00:00")
        with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
            replay_origin.validate_information_cutoff(
                "2026-10-28", origin=early["origin"], target_date=target)
        self.assertEqual(
            replay_origin.validate_information_cutoff(
                "2026-10-28", origin=late["origin"], target_date=target),
            "2026-10-28")
        # Availability date-only normalization is idempotent and changes of
        # later corrected revisions do not alter earlier normalized inputs or
        # an earlier fit manifest.
        early_revision = replay_origin.normalize_input_provenance({
            "source": "appearance_revisions", "revisionId": "rev-1",
            "availableAt": "2026-10-27T20:00:00+00:00",
            "evidenceQuality": "recorded_observation",
            "note": "original observation"})
        corrected_revision = replay_origin.normalize_input_provenance({
            "source": "appearance_revisions", "revisionId": "rev-2-corrected",
            "availableAt": "2026-10-29T15:00:00+00:00",
            "evidenceQuality": "recorded_observation",
            "note": "later correction"})
        before = replay_origin.make_fit_manifest(
            fit_information_cutoff="2026-10-28",
            training_outcome_ids=["2026-10-27|g1|p1"],
            training_outcome_date_range={"from": "2026-10-01", "to": "2026-10-27"},
            model_version="pit-model-1", calibration_version="pit-cal-1",
            preprocessing_version="pit-prep-1",
            execution_timestamp="2026-12-20T12:00:00+00:00",
            inputs=[early_revision])
        mutated_later = dict(corrected_revision, note="mutated later correction",
                             revisionId="rev-2-corrected-b")
        self.assertNotEqual(mutated_later, corrected_revision)
        after = replay_origin.make_fit_manifest(
            fit_information_cutoff="2026-10-28",
            training_outcome_ids=["2026-10-27|g1|p1"],
            training_outcome_date_range={"from": "2026-10-01", "to": "2026-10-27"},
            model_version="pit-model-1", calibration_version="pit-cal-1",
            preprocessing_version="pit-prep-1",
            execution_timestamp="2026-12-20T12:00:00+00:00",
            inputs=[early_revision])
        self.assertEqual(before, after)
        self.assertEqual(replay_origin.validate_fit_manifest(
            before, origin="2026-10-29T12:00:00+00:00",
            target_date="2026-10-29", require_authoritative=True), before)
        with self.assertRaisesRegex(ValueError, "exceeds fitInformationCutoff"):
            replay_origin.make_fit_manifest(
                fit_information_cutoff="2026-10-28",
                training_outcome_ids=["2026-10-27|g1|p1"],
                training_outcome_date_range={"from": "2026-10-01", "to": "2026-10-27"},
                model_version="pit-model-1", preprocessing_version="pit-prep-1",
                execution_timestamp="2026-12-20T12:00:00+00:00",
                inputs=[corrected_revision])


class RevisionInvarianceTest(unittest.TestCase):
    def _seed_history(self, db, *, count=16, start=date(2026, 11, 1), step=2,
                      save_time="2026-12-05T00:00:00+00:00"):
        rows = []
        for i in range(count):
            day = (start + timedelta(days=i * step)).isoformat()
            game = f"g{i}"
            rows.append(make_row(day, game=game, player="p0"))
            team_rows = team_fixture_rows(game, day)
            _save_team_games(db, team_rows, save_time)
        _save_appearances(db, rows, save_time)
        # Team rows must exist for each historical game.
        for i in range(count):
            day = (start + timedelta(days=i * step)).isoformat()
            _save_team_games(db, team_fixture_rows(f"g{i}", day), save_time)
        db.commit()
        return rows

    def _snapshot(self, db, issued, weights, *, team="DEN", name="Player 0"):
        body = {
            "schemaVersion": 1, "modelVersion": VERSION,
            "scoringVersion": scoring_version(weights),
            "issuedAt": issued, "leagueId": "L", "rosterId": "R",
            "leagueName": "Test", "username": "tester",
            "scoringWeights": weights,
            "people": {"p0": {"id": "p0", "name": name, "team": team,
                              "nbaTeamId": team}},
            "roster": [{"playerId": "p0", "sleeperId": "s1", "name": name}],
            "forecasts": {}, "results": {}, "forms": {}, "sources": {},
            "state": "partial", "currentWeek": 8, "dataThrough": issued[:10],
            "validation": None, "scheduleWeeksByDate": {}, "rolePriors": None,
        }
        db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
                   ("L", "R", issued, pack(body)))
        db.commit()

    def test_later_final_correction_roster_schedule_boundary_injury_role_and_artifact_leave_origin_forecast_identical(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "invariance.db")
            try:
                self._seed_history(db)
                self._snapshot(db, "2026-12-06T12:00:00+00:00", STANDARD_WEIGHTS)
                ingest_injury_edition(
                    db, "2026-12-06T18:00:00+00:00", "Questionable",
                    observed="2026-12-06T18:00:00+00:00")
                db.execute(
                    "INSERT OR REPLACE INTO role_events VALUES (?,?,?,?,?)",
                    ("p0", "2026-12-08", "minutes_cap",
                     "2026-12-06T18:00:00+00:00", pack({
                         "player": "p0", "type": "minutes_cap",
                         "effectiveDate": "2026-12-08",
                         "knownFrom": "2026-12-06T18:00:00+00:00",
                         "endDate": None, "note": "baseline known event"})))
                db.commit()

                origin = "2026-12-07T12:00:00+00:00"
                target_day = "2026-12-08"
                game = {
                    "id": "target1", "gameId": "target1", "week": 8,
                    "date": target_day, "home": "DEN", "away": "LAL",
                    "tipoff": "2026-12-08T00:30:00+00:00",
                    "weekAssignmentSource": "test", "weekAssignmentVerified": False,
                }
                weights = {k: float(v) for k, v in STANDARD_WEIGHTS.items()}
                score_version = scoring_version(weights)

                def build_evidence(day_origin, target=target_day):
                    index = replay_origin.EvidenceIndex(db)
                    evidence = index.evidence(
                        day_origin, target_date=target, policy="strict",
                        fallback_weights=weights,
                        fallback_scoring_provenance="test_fallback",
                        model_version=VERSION,
                        scoring_version_value=score_version,
                        calibration_mode="artifact_then_uncalibrated",
                        include_team=True, include_role_events=True,
                        include_injuries=True, include_schedule=False,
                        league="L", season="2026")
                    replay_origin.attach_production_models(
                        index, evidence, fit_models=True,
                        fit_mode="retrospective_prefix_fit")
                    return index, evidence

                def simulate(evidence, day_origin):
                    trace = {}
                    result = replay_origin.production_forecast(
                        evidence, player_id="p0", game=game, team="DEN",
                        opponent="LAL", target_date=day_origin,
                        target_date_override=target_day,
                        n=80, seed=replay_origin.deployment_seed("p0"),
                        trace=trace)
                    return result, trace

                # production_forecast uses target_date argument; pass target
                # date and rely on evidence origin bound for pregame cutoff.
                def forecast_at(evidence, target=target_day):
                    trace = {}
                    result = replay_origin.production_forecast(
                        evidence, player_id="p0", game=game, team="DEN",
                        opponent="LAL", target_date=target,
                        n=80, seed=replay_origin.deployment_seed("p0"),
                        trace=trace)
                    return result, trace

                _, base_evidence = build_evidence(origin)
                base_result, base_trace = forecast_at(base_evidence)
                self.assertEqual(base_result["availability"]["status"],
                                 "questionable")
                base_draws = list(base_result["_draws"])
                base_quantiles = base_result["projectedFpts"]
                self.assertEqual(base_trace["role"], "applied")
                self.assertIsNotNone(base_evidence["hmm"])
                self.assertIsNotNone(base_evidence["rolePriors"])

                # --- post-origin evidence arrives -------------------------
                # Corrected box score for g0 (known after origin).
                corrected = make_row(
                    "2026-11-01", game="g0", player="p0", minutes=37,
                    fga=22, fgm=12, fg3a=8, fg3m=5, fta=3, ftm=3)
                corrected["pts"] = 99
                _save_appearances(db, [corrected],
                                  "2026-12-07T18:00:00+00:00")
                # Later final for a game dated before origin that was missing.
                late_final = make_row("2026-12-06", game="gnew", player="p0")
                _save_appearances(db, [late_final],
                                  "2026-12-07T19:00:00+00:00")
                # Later team-context correction.
                corrected_team = team_fixture_rows(
                    "g0", "2026-11-01", pace=118.0, edge=18.0)[0]
                _save_team_games(db, [corrected_team],
                                 "2026-12-07T18:00:00+00:00")
                # Later roster snapshot with a changed player team/weight map.
                late_weights = dict(weights)
                late_weights["pts"] = 1.25
                self._snapshot(db, "2026-12-08T10:00:00+00:00", late_weights,
                               team="BOS")
                # Late durable injury report changes Questionable to Out.
                ingest_injury_edition(
                    db, "2026-12-07T18:00:00+00:00", "Out",
                    observed="2026-12-07T18:00:00+00:00")
                # Late role event changing effective role.
                db.execute(
                    "INSERT OR REPLACE INTO role_events VALUES (?,?,?,?,?)",
                    ("p0", "2026-12-08", "bench",
                     "2026-12-07T18:00:00+00:00", pack({
                         "player": "p0", "type": "bench",
                         "effectiveDate": "2026-12-08",
                         "knownFrom": "2026-12-07T18:00:00+00:00",
                         "endDate": None, "note": "late role change"})))
                # Later calibration artifact (fit before origin but published
                # after origin) and a future-dated artifact.
                late_payload = deployable_calibration_payload(
                    "2026-12-05",
                    cdf=[0.0] * 10 + list(np.linspace(0.05, 0.95, 10)) + [1.0],
                    count_stats=[], box_stats=[],
                    source="late_artifact")
                late_payload["calibrated"] = True
                late_payload["matchupEnabled"] = True
                late_payload["historicalWeight"] = 0.5
                replay_origin.store_artifact(
                    db, "calibration", late_payload, fit_cutoff="2026-12-05",
                    available_at="2026-12-07T18:00:00+00:00",
                    model_version=VERSION, scoring_version_value=score_version,
                    version=VERSION, source="test_late")
                replay_origin.store_artifact(
                    db, "calibration", {**late_payload, "source": "future_fit"},
                    fit_cutoff="2026-12-15",
                    available_at="2026-12-06T00:00:00+00:00",
                    model_version=VERSION, scoring_version_value=score_version,
                    version=VERSION, source="test_future_fit")
                # Later schedule + boundary revisions.
                late_schedule = {
                    "games": [{
                        "gameId": "target1", "week": 8,
                        "date": target_day,
                        "tipoff": "2026-12-08T00:30:00+00:00",
                        "home": "DEN", "away": "LAL", "status": 1,
                        "source": "synthetic_local_fixture",
                    }],
                    "teams": {"1610612743": "DEN", "1610612747": "LAL"},
                    "source": "synthetic_local_fixture", "season": "2026",
                }
                schedule.store_schedule_revision(
                    db, late_schedule, source="synthetic_local_fixture",
                    known_from="2026-12-08T00:00:00+00:00",
                    season="2026", recorded_at="2026-12-08T00:00:00+00:00")
                schedule.import_boundaries(
                    db, league="L", season="2026",
                    boundaries=[{
                        "week": 8, "startAt": "2026-12-07T12:00:00+00:00",
                        "endAt": "2026-12-14T12:00:00+00:00",
                        "source": "synthetic_local_fixture", "verified": False,
                    }],
                    known_from="2026-12-08T00:00:00+00:00")
                db.commit()

                _, after_evidence = build_evidence(origin)
                after_result, after_trace = forecast_at(after_evidence)
                self.assertEqual(list(after_result["_draws"]), base_draws)
                self.assertEqual(after_result["projectedFpts"], base_quantiles)
                self.assertEqual(
                    after_evidence["appearanceProvenance"]["selectedRows"],
                    base_evidence["appearanceProvenance"]["selectedRows"])
                self.assertGreaterEqual(
                    after_evidence["appearanceProvenance"]["futureKnownRowsExcluded"],
                    2)
                self.assertEqual(
                    after_evidence["appearanceRows"]["g0", "p0"]["pts"],
                    base_evidence["appearanceRows"]["g0", "p0"]["pts"])
                self.assertNotIn("gnew", after_evidence["appearanceRows"])
                team_row = next(row for row in after_evidence["teamRows"]
                                if row["game"] == "g0" and row["team"] == "DEN")
                base_team_row = next(row for row in base_evidence["teamRows"]
                                     if row["game"] == "g0" and row["team"] == "DEN")
                self.assertEqual(team_row["pace"], base_team_row["pace"])
                self.assertEqual(after_evidence["injuries"]["target1", "p0"]["status"],
                                 "questionable")
                self.assertFalse(any(
                    event.get("type") == "bench"
                    for event in after_evidence["roleEvents"].get("p0", [])))
                # Late and future-fit artifacts are rejected at the earlier
                # origin.
                selection = after_evidence["calibrationSelection"]
                self.assertFalse(selection["available"])
                reasons = [row["reason"] for row in selection["candidates"]]
                self.assertIn("ARTIFACT_FIT_CUTOFF_NOT_BEFORE_ORIGIN", reasons)
                self.assertEqual(after_evidence["calibration"]["source"],
                                 "uncalibrated_fallback")
                # The later origin sees the corrections, late report/role and
                # eligible artifact.
                late_origin = "2026-12-08T12:00:00+00:00"
                late_index, late_evidence = build_evidence(
                    late_origin, target=target_day)
                self.assertEqual(late_evidence["appearanceRows"]["g0", "p0"]["pts"],
                                 99)
                self.assertIn(("gnew", "p0"), late_evidence["appearanceRows"])
                late_team = next(row for row in late_evidence["teamRows"]
                                 if row["game"] == "g0" and row["team"] == "DEN")
                self.assertEqual(late_team["pace"], 118.0)
                self.assertEqual(late_evidence["injuries"]["target1", "p0"]["status"],
                                 "out")
                self.assertTrue(any(event.get("type") == "bench"
                                    for event in late_evidence["roleEvents"].get("p0", [])))
                # The later snapshot also changed league scoring weights, so
                # the old-scoring calibration artifact is not compatible with
                # the later origin's current scoring scope (D01b).
                late_selection = late_evidence["calibrationSelection"]
                self.assertFalse(late_selection["available"])
                self.assertIn(
                    "CALIBRATION_SCOPE_MISMATCH",
                    [row["reason"] for row in late_selection["candidates"]])
                self.assertEqual(late_evidence["calibration"]["source"],
                                 "uncalibrated_fallback")
                self.assertEqual(late_evidence["peopleAtOrigin"]["p0"]["team"], "BOS")
                late_result, _ = forecast_at(late_evidence)
                self.assertEqual(late_result["forecastBasis"],
                                 "official_status_zero")
                schedule_early = late_index.schedule_at(
                    origin, league="L", season="2026")
                self.assertFalse(schedule_early["available"])
                self.assertEqual(schedule_early["reason"],
                                 "NO_ELIGIBLE_SCHEDULE_REVISION_KNOWN_AT_ORIGIN")
                schedule_late = late_index.schedule_at(
                    late_origin, league="L", season="2026")
                self.assertTrue(schedule_late["available"])
                self.assertEqual(schedule_late["boundaryRevisionId"],
                                 schedule_late["boundaryRevisionId"])
                self.assertEqual(len(schedule_late["boundaries"]), 1)
            finally:
                db.close()

    def test_appearance_and_team_revision_persistence_and_selection(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "revisions.db")
            try:
                first = make_row("2026-12-01", game="g1", player="p0")
                _save_appearances(db, [first], "2026-12-02T00:00:00+00:00")
                _save_team_games(db, team_fixture_rows("g1", "2026-12-01"),
                                 "2026-12-02T00:00:00+00:00")
                db.commit()
                second = dict(first, pts=44, min=38)
                _save_appearances(db, [second],
                                  "2026-12-04T00:00:00+00:00")
                corrected_team = team_fixture_rows(
                    "g1", "2026-12-01", pace=112.0)[0]
                _save_team_games(db, [corrected_team],
                                 "2026-12-04T00:00:00+00:00")
                db.commit()
                revision = list(db.execute(
                    "SELECT known_from, known_until FROM appearance_revisions "
                    "WHERE game='g1' AND player='p0'"))
                self.assertEqual(revision,
                                 [("2026-12-02T00:00:00+00:00",
                                   "2026-12-04T00:00:00+00:00")])
                team_revision = list(db.execute(
                    "SELECT known_from, known_until FROM team_game_revisions "
                    "WHERE game='g1' AND team='DEN'"))
                self.assertEqual(team_revision,
                                 [("2026-12-02T00:00:00+00:00",
                                   "2026-12-04T00:00:00+00:00")])
                index = replay_origin.EvidenceIndex(db)
                before = index.evidence(
                    "2026-12-03T12:00:00+00:00", target_date="2026-12-04",
                    scoring_weights=STANDARD_WEIGHTS, scoring_provenance="explicit",
                    calibration_mode="none", include_team=True,
                    include_role_events=False, include_injuries=False)
                self.assertEqual(before["appearanceRows"]["g1", "p0"]["pts"],
                                 first["pts"])
                before_team = next(row for row in before["teamRows"]
                                   if row["game"] == "g1" and row["team"] == "DEN")
                self.assertEqual(before_team["pace"], 100.0)
                after = index.evidence(
                    "2026-12-05T12:00:00+00:00", target_date="2026-12-06",
                    scoring_weights=STANDARD_WEIGHTS, scoring_provenance="explicit",
                    calibration_mode="none", include_team=True,
                    include_role_events=False, include_injuries=False)
                self.assertEqual(after["appearanceRows"]["g1", "p0"]["pts"], 44)
                after_team = next(row for row in after["teamRows"]
                                  if row["game"] == "g1" and row["team"] == "DEN")
                self.assertEqual(after_team["pace"], 112.0)
                self.assertEqual(
                    after["appearanceProvenance"]["revisionRowsSelected"], 0)
                self.assertEqual(before["appearanceProvenance"]["revisionRowsSelected"], 1)
            finally:
                db.close()

    def test_backdated_verified_revision_strict_origin_and_history_selection(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "backdated-origin.db")
            try:
                later = make_row("2026-12-01", game="g-b01", player="p1",
                                 fga=16, fgm=7, fg3a=5, fg3m=2, fta=4,
                                 ftm=3, quarter=False)
                later["pts"] = 25
                later["starter"] = True
                _save_appearances(
                    db, [later], "2026-12-03T00:00:00+00:00",
                    merge_periods=False)
                earlier = make_row("2026-12-01", game="g-b01", player="p1",
                                   fga=12, fgm=5, fg3a=3, fg3m=1, fta=2,
                                   ftm=1, quarter=False)
                earlier["pts"] = 17
                earlier.pop("starter", None)
                earlier["disciplineVerified"] = False
                summary = _save_appearances(
                    db, [earlier], "2026-12-02T00:00:00+00:00",
                    merge_periods=False, verified_backdated=True)
                self.assertEqual(summary["backdated"], 1)
                index = replay_origin.EvidenceIndex(db)
                common = dict(
                    target_date="2026-12-05", policy="strict",
                    scoring_weights=STANDARD_WEIGHTS,
                    scoring_provenance="explicit", calibration_mode="none",
                    include_team=False, include_role_events=False,
                    include_injuries=False, include_schedule=False)
                before = index.evidence(
                    "2026-12-01T12:00:00+00:00",
                    date_bound_inclusive="2026-12-01", **common)
                self.assertNotIn(("g-b01", "p1"), before["appearanceRows"])
                self.assertGreaterEqual(
                    before["appearanceProvenance"]["futureKnownRowsExcluded"], 1)
                early = index.evidence(
                    "2026-12-02T12:00:00+00:00", **common)
                self.assertEqual(
                    early["appearanceRows"][("g-b01", "p1")]["pts"], 17)
                self.assertNotIn(
                    "starter", early["appearanceRows"][("g-b01", "p1")])
                self.assertEqual(
                    early["appearanceProvenance"]["revisionRowsSelected"], 1)
                self.assertEqual(
                    early["appearanceProvenance"]["currentRowsSelected"], 0)
                late = index.evidence(
                    "2026-12-03T12:00:00+00:00", **common)
                self.assertEqual(
                    late["appearanceRows"][("g-b01", "p1")]["pts"], 25)
                self.assertEqual(
                    late["appearanceProvenance"]["currentRowsSelected"], 1)
                self.assertEqual(
                    late["appearanceProvenance"]["revisionRowsSelected"], 0)
                history = revision_store.revision_history(
                    db, revision_store.APPEARANCE, "g-b01", "p1")
                self.assertEqual(
                    [(item["knownFrom"], item["knownUntil"],
                      item["body"]["pts"], item["current"])
                     for item in history],
                    [("2026-12-02T00:00:00+00:00",
                      "2026-12-03T00:00:00+00:00", 17, False),
                     ("2026-12-03T00:00:00+00:00", None, 25, True)])
            finally:
                db.close()

    def test_team_game_availability_legacy_rows_are_labelled_approximations(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "legacy.db")
            try:
                rows = team_fixture_rows("g1", "2026-12-01")
                for row in rows:
                    db.execute("INSERT OR REPLACE INTO team_games VALUES (?,?,?)",
                               (row["game"], row["team"], pack(row)))
                db.commit()
                index = replay_origin.EvidenceIndex(db)
                evidence = index.evidence(
                    "2026-12-03T12:00:00+00:00", target_date="2026-12-04",
                    scoring_weights=STANDARD_WEIGHTS,
                    scoring_provenance="explicit",
                    calibration_mode="none", include_team=True,
                    include_role_events=False, include_injuries=False)
                self.assertEqual(evidence["appearanceRows"], {})
                self.assertIn("TEAM_ROWS_WITH_BLANK_AVAILABILITY_LEGACY",
                              evidence["approximations"])
                self.assertGreater(evidence["sources"]["teamGames"]
                                   ["legacyBlankKnownFromRows"], 0)
            finally:
                db.close()


class DeploymentEquivalentReplayTest(unittest.TestCase):
    def test_production_forecast_matches_deployed_refresh_on_frozen_fixture(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "parity.db")
            try:
                team_id, opponent_id = "1610612743", "1610612747"
                save_time = "2026-12-01T00:00:00+00:00"
                rows = []
                for i in range(16):
                    day = (date(2026, 11, 1) + timedelta(days=i * 2)).isoformat()
                    game = f"h{i}"
                    row = make_row(day, game=game, player="12345",
                                   team=team_id, opponent=opponent_id)
                    rows.append(row)
                    team_rows = []
                    for team, opp, off in ((team_id, opponent_id, 114.0),
                                           (opponent_id, team_id, 112.0)):
                        team_rows.append({
                            "game": game, "date": day, "team": team,
                            "opponent": opp, "pace": 100.0,
                            "off_rating": off, "def_rating": 108.0,
                            "opp_tov_per100": 14.0, "opp_misses_per100": 45.0,
                            "opp_fta_per100": 20.0,
                        })
                    _save_team_games(db, team_rows, save_time)
                _save_appearances(db, rows, save_time)
                issued = "2026-12-10T18:00:00+00:00"
                nba_schedule = {
                    "leagueSchedule": {
                        "seasonYear": "2026-27",
                        "gameDates": [
                            {"gameDate": "2026-12-05", "games": [{
                                "gameId": "0022600901",
                                "gameDateEst": "2026-12-05T00:00:00",
                                "gameDateTimeUTC": "2026-12-05T00:30:00Z",
                                "gameStatus": 3, "weekNumber": 8,
                                "homeTeam": {"teamId": int(team_id),
                                             "teamTricode": "DEN",
                                             "teamCity": "Denver",
                                             "teamName": "Nuggets"},
                                "awayTeam": {"teamId": int(opponent_id),
                                             "teamTricode": "LAL",
                                             "teamCity": "Los Angeles",
                                             "teamName": "Lakers"},
                            }]},
                            {"gameDate": "2026-12-11", "games": [{
                                "gameId": "0022600902",
                                "gameDateEst": "2026-12-11T00:00:00",
                                "gameDateTimeUTC": "2026-12-11T00:30:00Z",
                                "gameStatus": 1, "weekNumber": 8,
                                "homeTeam": {"teamId": int(team_id),
                                             "teamTricode": "DEN",
                                             "teamCity": "Denver",
                                             "teamName": "Nuggets"},
                                "awayTeam": {"teamId": int(opponent_id),
                                             "teamTricode": "LAL",
                                             "teamCity": "Los Angeles",
                                             "teamName": "Lakers"},
                            }]},
                        ],
                    },
                }
                service._put(db, "schedule",
                             [nba_schedule, "2026-12-10T17:00:00+00:00"])
                db.commit()
                settings = {
                    "season": "2026", "name": "Frozen League",
                    "scoring_settings": dict(STANDARD_WEIGHTS),
                }
                rosters = [{
                    "roster_id": "7", "owner_id": "owner1",
                    "players": ["sleeper1"], "starters": ["sleeper1"],
                }]
                directory = {"sleeper1": {
                    "full_name": "Test Player", "team": "DEN", "active": True}}
                people = {"12345": {
                    "id": "12345", "name": "Test Player", "team": "DEN"}}
                by_sleeper = {"sleeper1": "12345"}

                with mock.patch.object(
                        sources, "league_inputs",
                        return_value=(settings, rosters, directory, "owner1")), \
                        mock.patch.object(sources, "player_directory",
                                          return_value={"12345": "Test Player"}), \
                        mock.patch.object(sources, "build_identity",
                                          return_value=(people, by_sleeper)), \
                        mock.patch.object(calibration, "fit_release",
                                          return_value=None):
                    service._refresh(
                        db, "L", "tester", offline=True, archive_dir=None,
                        pdf=None, roster="7",
                        now=replay_origin.parse_timestamp(issued),
                        retention_days=None)
                snapshot_row = db.execute(
                    "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                    "AND issued=?", (issued,)).fetchone()
                self.assertIsNotNone(snapshot_row)
                snapshot = unpack(snapshot_row[0])
                projections = snapshot["forecasts"].get("12345") or []
                self.assertTrue(projections)
                deployed = projections[0]
                self.assertEqual(deployed["forecastBasis"], "assumes_playing")
                self.assertTrue(deployed.get("_draws"))

                index = replay_origin.EvidenceIndex(db)
                et_day = replay_origin.parse_timestamp(issued).astimezone(
                    sources.ET).date()
                evidence = index.evidence(
                    issued, policy="refresh", date_bound_inclusive=et_day,
                    include_same_day_finals=True,
                    same_day_date=et_day.isoformat(), allowed_same_day_games=(),
                    scoring_weights={k: float(v) for k, v in STANDARD_WEIGHTS.items()},
                    scoring_provenance="sleeper_league_inputs_at_refresh",
                    model_version=VERSION,
                    scoring_version_value=scoring_version(STANDARD_WEIGHTS),
                    calibration_mode="artifact_then_uncalibrated",
                    include_team=True, include_role_events=True,
                    include_injuries=True, include_opportunity=False,
                    include_schedule=True, league="L", season="2026")
                replay_origin.attach_production_models(index, evidence,
                                                       fit_models=True)
                replay_trace = {}
                replayed = replay_origin.production_forecast(
                    evidence, player_id="12345",
                    game={
                        "id": "0022600902", "gameId": "0022600902",
                        "week": 8, "date": "2026-12-11",
                        "home": "DEN", "away": "LAL",
                        "tipoff": "2026-12-11T00:30:00+00:00",
                        "weekAssignmentSource": "nba_schedule_week",
                        "weekAssignmentVerified": False,
                    },
                    team=team_id, opponent=opponent_id,
                    player=snapshot["people"]["12345"],
                    target_date="2026-12-11", n=320,
                    profile_cache={}, trace=replay_trace)
                self.assertEqual(replayed["forecastBasis"], deployed["forecastBasis"])
                self.assertEqual(list(replayed["_draws"]), list(deployed["_draws"]))
                self.assertEqual(replayed["projectedFpts"], deployed["projectedFpts"])
                # Exact match is expected because both paths share the same
                # origin evidence, profile, role-HMM, closing, scoring,
                # calibration and deployment seed; no numeric slack needed.
                self.assertEqual(replay_trace["seedRule"],
                                 "deployment_default_player_seed")
                self.assertEqual(replay_trace["seed"],
                                 replay_origin.deployment_seed("12345"))
                self.assertEqual(
                    replay_origin.deployment_seed("12345"),
                    int(hashlib.sha256(
                        f"12345:{SIMULATION_SEED_VERSION}".encode()
                    ).hexdigest()[:16], 16))
                # Deterministic replay and explicit alternate seed.
                again = replay_origin.production_forecast(
                    evidence, player_id="12345",
                    game={
                        "id": "0022600902", "gameId": "0022600902",
                        "week": 8, "date": "2026-12-11", "home": "DEN",
                        "away": "LAL", "tipoff": "2026-12-11T00:30:00+00:00",
                    },
                    team=team_id, opponent=opponent_id,
                    player=snapshot["people"]["12345"],
                    target_date="2026-12-11", n=320)
                self.assertEqual(list(again["_draws"]), list(deployed["_draws"]))
                alternate = replay_origin.production_forecast(
                    evidence, player_id="12345",
                    game={
                        "id": "0022600902", "gameId": "0022600902",
                        "week": 8, "date": "2026-12-11", "home": "DEN",
                        "away": "LAL", "tipoff": "2026-12-11T00:30:00+00:00",
                    },
                    team=team_id, opponent=opponent_id,
                    player=snapshot["people"]["12345"],
                    target_date="2026-12-11", n=320,
                    seed=replay_origin.paired_seed("case", "12345"))
                self.assertEqual(len(alternate["_draws"]), 320)
            finally:
                db.close()

    def test_doubtful_out_zero_strict_tie_and_sleeper_bonuses_preserved(self):
        day = "2026-12-08"
        rows = [make_row((date(2026, 11, 1) + timedelta(days=i * 2)).isoformat(),
                         game=f"g{i}", player="p1") for i in range(10)]
        game = {"id": "gx", "week": 8, "date": day, "home": "DEN",
                "away": "LAL", "tipoff": "2026-12-08T00:30:00Z"}
        player = {"id": "p1", "team": "DEN", "nbaTeamId": "DEN"}
        profile = replay_origin.make_profile(
            rows, "DEN", date.fromisoformat(day))
        for status in ("Doubtful", "Out"):
            result = forecast(player, game, rows, STANDARD_WEIGHTS,
                              {"status": status, "team": "DEN",
                               "statusPublishedAt": "2026-12-07T12:00:00Z"},
                              n=80, profile=profile)
            self.assertEqual(result["forecastBasis"], "official_status_zero")
            self.assertEqual(result["projectedFpts"],
                             {"p10": 0, "p25": 0, "p50": 0, "p75": 0, "p90": 0})
            self.assertIn(status.upper(), result["reasonCodes"])
        # Strict lock-in comparison: a tie is not a beat; bonuses apply.
        line = {"pts": 45, "ast": 12, "reb": 12, "oreb": 2, "dreb": 10,
                "blk": 3, "stl": 2, "tov": 1, "fgm": 15, "fga": 25,
                "fg3m": 5, "fg3a": 10, "ftm": 10, "fta": 10}
        weights = {**STANDARD_WEIGHTS, "bonus_pt_40p": 5.0,
                   "bonus_pt_50p": 10.0, "bonus_ast_15p": 3.0,
                   "bonus_reb_20p": 4.0, "dd": 2.0, "td": 6.0}
        # pts 45 triggers bonus_pt_40p but not 50p; reb 12/ast 12 -> dd;
        # ast 12 does not trigger ast_15p.
        value = score(line, weights)
        expected = (45 + 12 + 12 + 2 * 2 + 2 * 3 - 1 + 0.5 * 5
                    + 0.2 * 2 + 0.8 * 10 + 5.0 + 2.0 + 6.0)
        self.assertAlmostEqual(value, expected)
        self.assertAlmostEqual(score({**line, "pts": 50}, weights)
                               - value, 5.0 + 10.0)
        # Strict beat comparisons use > (ties do not count).
        comps = __import__("fantasy_projections.model", fromlist=["comparisons"]).comparisons(
            [{"gameId": "gx", "week": 8, "forecastBasis": "assumes_playing",
              "_draws": [20, 20, 20, 20]}], 20.0, 8)
        self.assertEqual(comps[0]["games"][0]["pBeatsScoreIfPlays"], 0.0)
        self.assertEqual(comps[0]["pBeatsScoreIfPlaysSelectedGames"], 0.0)


class ReplayEntryPointOriginTest(unittest.TestCase):
    def _db_with_snapshot_and_legacy_artifact(self, tmp):
        db = connect(Path(tmp) / "entry.db")
        weights = {k: float(v) for k, v in STANDARD_WEIGHTS.items()}
        score_version = scoring_version(weights)
        body = {
            "schemaVersion": 1, "modelVersion": VERSION,
            "scoringVersion": score_version,
            "issuedAt": "2026-12-06T12:00:00+00:00", "leagueId": "L",
            "rosterId": "R", "leagueName": "Test", "username": "tester",
            "scoringWeights": weights, "people": {}, "roster": [],
            "forecasts": {}, "results": {}, "forms": {}, "sources": {},
            "state": "partial", "currentWeek": 8, "dataThrough": "2026-12-05",
            "validation": None, "scheduleWeeksByDate": {},
        }
        db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
                   ("L", "R", "2026-12-06T12:00:00+00:00", pack(body)))
        legacy = {
            "through": "2026-12-15", "modelVersion": VERSION,
            "matchupEnabled": True, "historicalWeight": 0.5,
            "cdf": [0.0, 0.5, 1.0], "countStats": [], "boxScoreCountStats": [],
        }
        db.execute("INSERT OR REPLACE INTO inputs VALUES (?,?)",
                   (f"validation:{score_version}:{VERSION}", pack(legacy)))
        replay_origin.store_artifact(
            db, "calibration",
            deployable_calibration_payload(
                "2026-12-15", scoring_version_value=score_version,
                source="archived"),
            fit_cutoff="2026-12-15",
            available_at="2026-12-15T12:00:00+00:00",
            model_version=VERSION, scoring_version_value=score_version,
            version=VERSION, source="test")
        db.commit()
        return db, weights, score_version

    def test_weekly_load_config_rejects_latest_calibration_for_earlier_origin(self):
        with TemporaryDirectory() as tmp:
            db, weights, score_version = self._db_with_snapshot_and_legacy_artifact(tmp)
            try:
                scoring, config, key, meta = weekly_validation._load_config(
                    db, origin="2026-12-07T12:00:00+00:00",
                    target_date="2026-12-07")
                self.assertEqual(scoring, weights)
                self.assertEqual(config["source"], "uncalibrated_fallback")
                self.assertFalse(config["calibrated"])
                self.assertTrue(key.startswith("uncalibrated_fallback:"))
                self.assertFalse(meta["calibrationAvailable"])
                self.assertEqual(meta["calibrationSelection"]["reason"],
                                 "NO_ELIGIBLE_ARTIFACT")
                reasons = [row["reason"] for row in
                           meta["calibrationSelection"]["candidates"]]
                self.assertIn("ARTIFACT_FIT_CUTOFF_NOT_BEFORE_ORIGIN", reasons)
                self.assertIn("ARTIFACT_FIT_CUTOFF_NOT_BEFORE_ORIGIN", reasons)
                # At Dec 16 the Dec 15 vintage is eligible, and the versioned
                # artifact is preferred over the legacy row.
                scoring2, config2, key2, meta2 = weekly_validation._load_config(
                    db, origin="2026-12-16T12:00:00+00:00",
                    target_date="2026-12-16")
                self.assertTrue(meta2["calibrationAvailable"])
                self.assertEqual(meta2["calibrationSelection"]["fitCutoff"],
                                 "2026-12-15")
                self.assertFalse(meta2["calibrationSelection"]["legacy"])
                self.assertIn("_artifact", config2)
                self.assertEqual(config2["_artifact"]["fitCutoff"], "2026-12-15")
                self.assertTrue(meta2["calibrationSelection"]["strictProspective"])
                # Legacy diagnostic cache (no deployable/gate disposition) is
                # excluded from serving when only the unversioned row exists.
                db.execute("DELETE FROM inputs WHERE name LIKE 'artifact:%'")
                db.commit()
                _s, legacy_config, legacy_key, legacy_meta = weekly_validation._load_config(
                    db, origin="2026-12-16T12:00:00+00:00",
                    target_date="2026-12-16")
                self.assertFalse(legacy_meta["calibrationAvailable"])
                self.assertEqual(legacy_config["source"],
                                 "uncalibrated_fallback")
                self.assertEqual(legacy_meta["calibrationSelection"]["reason"],
                                 "NO_ELIGIBLE_ARTIFACT")
                legacy_candidate = [
                    row for row in
                    legacy_meta["calibrationSelection"]["candidates"]
                    if row["key"].startswith("validation:")][0]
                self.assertEqual(legacy_candidate["reason"],
                                 "CALIBRATION_GATE_MISSING")
                self.assertIn(
                    "CALIBRATION_DISPOSITION_NOT_EXPLICITLY_DEPLOYABLE",
                    legacy_candidate["deploymentDisposition"]["reasons"])
                # Without an origin no calibration vintage is selected.
                _s3, config3, _k3, meta3 = weekly_validation._load_config(db)
                self.assertEqual(config3["source"], "uncalibrated_fallback")
                self.assertEqual(meta3["calibrationSelection"]["reason"],
                                 "ORIGIN_REQUIRED_FOR_CALIBRATION_CUTOFF")
            finally:
                db.close()

    def test_joint_load_origin_cutoff_and_originless_no_leakage(self):
        with TemporaryDirectory() as tmp:
            db, weights, _score_version = self._db_with_snapshot_and_legacy_artifact(tmp)
            try:
                histories, team_rows, scoring, validation, key = joint_validation._load(
                    db, origin="2026-12-07T12:00:00+00:00",
                    target_date="2026-12-07")
                self.assertEqual(scoring, weights)
                self.assertEqual(validation["source"], "uncalibrated_fallback")
                self.assertTrue(key.startswith("uncalibrated_fallback:"))
                histories2, _team, scoring2, validation2, key2 = joint_validation._load(
                    db, origin="2026-12-16T12:00:00+00:00",
                    target_date="2026-12-16")
                self.assertEqual(validation2["modelVersion"], VERSION)
                self.assertNotEqual(validation2.get("source"),
                                    "uncalibrated_fallback")
                self.assertIn("_artifact", validation2)
                self.assertEqual(validation2["_artifact"]["fitCutoff"],
                                 "2026-12-15")
                self.assertEqual(key2, f"artifact:calibration:{VERSION}:"
                                      f"{scoring_version(weights)}:20261215:20261215T120000Z")
                # Origin-less call uses default weights and no calibration.
                _h, _t, default_scoring, none_validation, none_key = joint_validation._load(db)
                self.assertIsNone(none_validation)
                self.assertIsNone(none_key)
                self.assertEqual(default_scoring["pts"], 1.0)
                self.assertEqual(default_scoring["stl"], 2.0)
            finally:
                db.close()

    def test_weekly_load_schedule_uses_origin_eligible_revisions(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "schedule.db")
            try:
                payload = {
                    "games": [{
                        "gameId": "0022600001", "week": 8,
                        "date": "2026-12-07",
                        "tipoff": "2026-12-07T00:30:00+00:00",
                        "home": "DEN", "away": "LAL", "status": 1,
                        "source": "synthetic_local_fixture",
                    }],
                    "teams": {"1": "DEN", "2": "LAL"},
                }
                service._put(db, "schedule",
                             [payload, "2026-12-10T00:00:00+00:00"])
                db.commit()
                first = {
                    "games": [{
                        "gameId": "0022600001", "week": 8,
                        "date": "2026-12-07",
                        "tipoff": "2026-12-07T00:30:00+00:00",
                        "home": "DEN", "away": "LAL", "status": 1,
                        "source": "synthetic_local_fixture",
                    }],
                    "teams": {"1": "DEN", "2": "LAL"},
                }
                schedule.store_schedule_revision(
                    db, first, source="synthetic_local_fixture",
                    known_from="2026-12-01T00:00:00+00:00", season="2026",
                    recorded_at="2026-12-01T00:00:00+00:00")
                second = {
                    "games": [{
                        "gameId": "0022600001", "week": 9,
                        "date": "2026-12-07",
                        "tipoff": "2026-12-07T00:30:00+00:00",
                        "home": "DEN", "away": "LAL", "status": 1,
                        "source": "synthetic_local_fixture",
                    }],
                    "teams": {"1": "DEN", "2": "LAL"},
                }
                schedule.store_schedule_revision(
                    db, second, source="synthetic_local_fixture",
                    known_from="2026-12-09T00:00:00+00:00", season="2026",
                    recorded_at="2026-12-09T00:00:00+00:00")
                db.commit()
                early = weekly_validation._load_schedule(
                    db, league="L", origin="2026-12-07T12:00:00+00:00")
                self.assertEqual(early["byId"]["0022600001"]["week"], 8)
                self.assertTrue(early["resolution"]["strictPointInTime"])
                self.assertEqual(early["resolution"]["scheduleSource"],
                                 "task5_schedule_revision")
                late = weekly_validation._load_schedule(
                    db, league="L", origin="2026-12-10T12:00:00+00:00")
                self.assertEqual(late["byId"]["0022600001"]["week"], 9)
                before_any = weekly_validation._load_schedule(
                    db, league="L", origin="2026-11-30T12:00:00+00:00")
                self.assertFalse(before_any["resolution"]["strictPointInTime"])
                self.assertIn("NO_SCHEDULE_REVISION_KNOWN_AT_ORIGIN",
                              before_any["resolution"]["approximations"])
                self.assertIn("SAVED_SCHEDULE_FETCHED_AFTER_ORIGIN_NO_DATED_VINTAGE",
                              before_any["resolution"]["approximations"])
                # The fallback saved schedule is labelled but still usable only
                # with its approximation warnings, never as strict provenance.
                self.assertEqual(before_any["resolution"]["scheduleSource"],
                                 "legacy_saved_schedule")
            finally:
                db.close()

    def test_calibration_replay_cases_filter_late_known_rows_and_record_provenance(self):
        start = date(2026, 10, 1)
        base_rows = [make_row((start + timedelta(days=i * 2)).isoformat(),
                              game=f"g{i}", player="p0",
                              team="DEN", opponent="LAL")
                     for i in range(19)]
        late_row = make_row("2026-11-03", game="glate", player="p0")
        late_row["_known_from"] = "2026-11-15T12:00:00+00:00"
        team_rows = []
        for row in base_rows:
            team_rows.extend(team_fixture_rows(row["game"], row["date"]))
        team_history = TeamHistory(team_rows)
        histories = {"p0": list(base_rows)}
        origin = "2026-11-10T12:00:00+00:00"
        cases = calibration.replay_cases(
            histories, team_history, STANDARD_WEIGHTS, "2026-11-09",
            max_cases=12, origin=origin, production=True, point_in_time=True,
            block_days=30, pace_by_game={})
        self.assertTrue(cases)
        for case in cases:
            self.assertEqual(case.provenance["origin"], origin)
            self.assertTrue(case.provenance["productionEquivalent"])
            self.assertIn("blockModels", case.provenance)
            self.assertEqual(case.provenance["blockModels"]["fitMode"],
                             "retrospective_block_start_prefix_fit")
            self.assertEqual(case.provenance["calibrationConfig"]["source"],
                             "uncalibrated_during_fit")
        arrays = [list(case.base) for case in cases]
        # A row known only after the origin cannot enter priors or change the
        # simulated distributions.
        mutated = {"p0": list(base_rows) + [late_row]}
        again = calibration.replay_cases(
            mutated, team_history, STANDARD_WEIGHTS, "2026-11-09",
            max_cases=12, origin=origin, production=True, point_in_time=True,
            block_days=30, pace_by_game={})
        self.assertEqual([case.day for case in again],
                         [case.day for case in cases])
        for left, right in zip(arrays, [list(case.base) for case in again]):
            self.assertEqual(left, right)
        # A deliberately ablated replay is labelled differently and does not
        # claim role/closing/context production inputs.
        ablated = calibration.replay_cases(
            histories, team_history, STANDARD_WEIGHTS, "2026-11-09",
            max_cases=12, origin=origin, production=False,
            point_in_time=True)
        self.assertTrue(ablated)
        self.assertFalse(ablated[0].provenance["productionEquivalent"])
        self.assertNotIn("blockModels", ablated[0].provenance)
        self.assertFalse(ablated[0].provenance["roleContextApplied"])

    def test_role_and_joint_replay_origin_cutoffs_on_bounded_fixture(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "role.db")
            try:
                for gi in range(46):
                    day = (date(2026, 1, 1) + timedelta(days=gi * 2)).isoformat()
                    game = f"g{gi}"
                    for row in team_fixture_rows(game, day,
                                                 edge=0.0 if gi % 2 == 0 else 25.0):
                        db.execute("INSERT OR REPLACE INTO team_games VALUES (?,?,?)",
                                   (game, row["team"], pack(row)))
                    for team, base in (("DEN", 0), ("LAL", 2)):
                        for pi in range(2):
                            pid = f"p{base + pi}"
                            minutes = 32 if pid == "p0" and gi < 32 else 28
                            row = make_row(
                                day, game=game, player=pid, team=team,
                                opponent="LAL" if team == "DEN" else "DEN",
                                minutes=minutes, starter=minutes >= 30,
                                fga=15, fgm=6, fg3a=5, fg3m=2, fta=4, ftm=3)
                            row["closing"] = {
                                "version": closing.CLOSING_VERSION,
                                "reconciled": True, "close": gi % 2 == 0,
                                "overtime": False,
                                "minutes": 4.0 if gi % 2 == 0 else 1.0,
                                "fga": 2 if gi % 2 == 0 else 0,
                                "fta": 1 if gi % 2 == 0 else 0,
                                "pts": 4 if gi % 2 == 0 else 0,
                                "branch": "close" if gi % 2 == 0 else "lopsided",
                            }
                            db.execute(
                                "INSERT OR REPLACE INTO appearances VALUES (?,?,?,?,?)",
                                (game, pid, day, pack(row),
                                 "2026-01-01T00:00:00+00:00"))
                db.commit()
                start_origin = replay_origin.origin_for_day("2026-04-01")
                start_weights, _ = replay_origin.EvidenceIndex(db).scoring_at(
                    start_origin, fallback_weights=STANDARD_WEIGHTS)
                score_version = scoring_version(
                    {str(k): float(v) for k, v in start_weights.items()})
                replay_origin.store_artifact(
                    db, "calibration",
                    {"through": "2026-04-20", "modelVersion": VERSION,
                     "matchupEnabled": False, "historicalWeight": 0.0,
                     "cdf": None, "countStats": [], "boxScoreCountStats": []},
                    fit_cutoff="2026-04-20",
                    available_at="2026-04-20T12:00:00+00:00",
                    model_version=VERSION,
                    scoring_version_value=score_version, version=VERSION,
                    source="late_test")
                db.commit()
                role_report = role_validation.replay(
                    db, start="2026-04-01", end="2026-04-05",
                    max_cases=4, draws=24, focus="p0")
                self.assertFalse(role_report["provenance"]["blockModelProvenance"]
                                 .get("calibration", {}).get("available", False))
                for case in role_report.get("cases", []):
                    self.assertNotEqual(case["provenance"]["origin"],
                                        "2026-04-20T12:00:00+00:00")
                # Per-date provenance must never show the future artifact.
                for day, meta in role_report["provenance"]["perDate"].items():
                    self.assertNotIn(meta["calibration"], ("configured", "late_test"))
                joint_report = joint_validation.replay(
                    db, start="2026-04-01", end="2026-04-04", draws=16,
                    max_cases=4)
                self.assertIn("gateDecision", joint_report)
                for day, meta in joint_report["originProvenance"]["byDate"].items():
                    self.assertEqual(meta["calibrationStatus"],
                                     "uncalibrated_fallback")
                self.assertEqual(joint_report["sample"]["drawsPerForecast"], 16)
            finally:
                db.close()

    def test_backtest_origin_known_lead_and_case_ids(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "backtest.db")
            try:
                rows = []
                start = date(2026, 1, 1)
                for i in range(30):
                    day = (start + timedelta(days=i * 2)).isoformat()
                    game = f"g{i}"
                    rows.append(make_row(day, game=game, player="p0"))
                    _save_team_games(db, team_fixture_rows(game, day),
                                     "2026-01-01T00:00:00+00:00")
                _save_appearances(db, rows, "2026-01-01T00:00:00+00:00")
                db.commit()
                snapshot = {"issuedAt": "2026-03-10T12:00:00+00:00",
                            "scoringWeights": STANDARD_WEIGHTS}
                report = backtest.run(db, snapshot, ["p0"], limit=3,
                                      lead_days=1)
                self.assertGreater(report["cases"], 0)
                self.assertEqual(report["leadDays"], 1)
                self.assertIn("caseIds", report["provenance"])
                self.assertEqual(len(report["provenance"]["caseIds"]),
                                 report["cases"])
                self.assertTrue(all(cid.startswith("2026-")
                                    for cid in report["provenance"]["caseIds"]))
                self.assertTrue(report["provenance"]["origins"])
                provenance = report["provenance"]
                # D38: the snapshot was issued after every evaluated February
                # origin, so its weights were never allowed or applied.
                self.assertIs(provenance["snapshotUsedAtOrigin"], False)
                self.assertIs(
                    provenance["snapshotScoringExcludedWhenLaterThanOrigin"],
                    True)
                origins = provenance["origins"]
                self.assertTrue(all(
                    item["scoringSource"] == "predeclared_default_fallback"
                    for item in origins))
                self.assertTrue(all(
                    item["snapshotScoringRequested"] is True
                    and item["snapshotScoringEligible"] is False
                    and item["scoringWeightsApplied"] is False
                    and item["snapshotScoringStatus"]
                    == "excluded_later_than_origin"
                    for item in origins))
                summary = provenance["snapshotScoringSummary"]
                self.assertEqual(summary["evaluatedOriginCount"], len(origins))
                self.assertEqual(summary["appliedOriginCount"], 0)
                self.assertEqual(summary["excludedLaterThanOriginCount"],
                                 len(origins))
                self.assertEqual(summary["otherFallbackOriginCount"], 0)
                self.assertEqual(summary["appliedOrigins"], [])
                self.assertEqual(
                    summary["excludedLaterThanOriginOrigins"],
                    [item["origin"] for item in origins])
                self.assertEqual(summary["otherFallbackOrigins"], [])
            finally:
                db.close()

    def test_weekly_fixture_contract_helpers_unchanged(self):
        schedule_data = weekly.schedule_fixture(
            Path(__file__).with_name("fixtures") / "task6" / "schedule.json")
        decisions = weekly.decisions_fixture(
            Path(__file__).with_name("fixtures") / "task6" / "decisions.json")
        self.assertTrue(schedule_data["games"])
        self.assertTrue(decisions)
        criteria = weekly_validation.load_predeclared()
        self.assertEqual(criteria["criteriaVersion"],
                         weekly_validation.WEEKLY_GATE["criteriaVersion"])
        with self.assertRaises((ValueError, OSError)):
            weekly_validation.load_predeclared(
                Path("/nonexistent/predeclared_criteria.json"))


def build_refresh_fixture(db):
    """Small frozen pre-tip refresh fixture shared by provenance tests."""
    team_id, opponent_id = "1610612743", "1610612747"
    save_time = "2026-12-01T00:00:00+00:00"
    rows = []
    for i in range(16):
        day = (date(2026, 11, 1) + timedelta(days=i * 2)).isoformat()
        game = f"h{i}"
        rows.append(make_row(day, game=game, player="12345",
                             team=team_id, opponent=opponent_id))
        team_rows = []
        for team, opp, off in ((team_id, opponent_id, 114.0),
                               (opponent_id, team_id, 112.0)):
            team_rows.append({
                "game": game, "date": day, "team": team, "opponent": opp,
                "pace": 100.0, "off_rating": off, "def_rating": 108.0,
                "opp_tov_per100": 14.0, "opp_misses_per100": 45.0,
                "opp_fta_per100": 20.0,
            })
        _save_team_games(db, team_rows, save_time)
    _save_appearances(db, rows, save_time)
    issued = "2026-12-10T18:00:00+00:00"
    nba_schedule = {
        "leagueSchedule": {
            "seasonYear": "2026-27",
            "gameDates": [
                {"gameDate": "2026-12-05", "games": [{
                    "gameId": "0022600901",
                    "gameDateEst": "2026-12-05T00:00:00",
                    "gameDateTimeUTC": "2026-12-05T00:30:00Z",
                    "gameStatus": 3, "weekNumber": 8,
                    "homeTeam": {"teamId": int(team_id), "teamTricode": "DEN",
                                 "teamCity": "Denver", "teamName": "Nuggets"},
                    "awayTeam": {"teamId": int(opponent_id), "teamTricode": "LAL",
                                 "teamCity": "Los Angeles", "teamName": "Lakers"},
                }]},
                {"gameDate": "2026-12-11", "games": [{
                    "gameId": "0022600902",
                    "gameDateEst": "2026-12-11T00:00:00",
                    "gameDateTimeUTC": "2026-12-11T00:30:00Z",
                    "gameStatus": 1, "weekNumber": 8,
                    "homeTeam": {"teamId": int(team_id), "teamTricode": "DEN",
                                 "teamCity": "Denver", "teamName": "Nuggets"},
                    "awayTeam": {"teamId": int(opponent_id), "teamTricode": "LAL",
                                 "teamCity": "Los Angeles", "teamName": "Lakers"},
                }]},
            ],
        },
    }
    service._put(db, "schedule", [nba_schedule, "2026-12-10T17:00:00+00:00"])
    db.commit()
    return {
        "issued": issued,
        "settings": {"season": "2026", "name": "Frozen League",
                     "scoring_settings": dict(STANDARD_WEIGHTS)},
        "rosters": [{"roster_id": "7", "owner_id": "owner1",
                     "players": ["sleeper1"], "starters": ["sleeper1"]}],
        "directory": {"sleeper1": {"full_name": "Test Player", "team": "DEN",
                                   "active": True}},
        "people": {"12345": {"id": "12345", "name": "Test Player", "team": "DEN"}},
        "bySleeper": {"sleeper1": "12345"},
        "coverage": "2026-12-01",
    }


def _refresh_scope(league="L", season="2026", roster="7"):
    weights = {str(key): float(value)
               for key, value in STANDARD_WEIGHTS.items()}
    return {
        "requestedLeague": league,
        "requestedSeason": season,
        "requestedRoster": roster,
        "scoringSource": "sleeper_league_inputs_at_refresh",
        "scoringStrictPointInTime": True,
        "scoringWeightsSha256": replay_origin._scope_digest(weights),
    }


def run_refresh(db, fixture, fit_mock, issued=None):
    stamp = issued or fixture["issued"]
    with mock.patch.object(
            sources, "league_inputs",
            return_value=(fixture["settings"], fixture["rosters"],
                          fixture["directory"], "owner1")), \
            mock.patch.object(sources, "player_directory",
                              return_value={"12345": "Test Player"}), \
            mock.patch.object(sources, "build_identity",
                              return_value=(fixture["people"], fixture["bySleeper"])), \
            mock.patch.object(calibration, "fit_release", fit_mock):
        return service._refresh(
            db, "L", "tester", offline=True, archive_dir=None, pdf=None,
            roster="7", now=replay_origin.parse_timestamp(stamp),
            retention_days=None)


class FormTuningOriginTest(unittest.TestCase):
    def test_tuning_adds_league_prior_for_player_first_seen_after_cutoff(self):
        # Regression: tuning rows known at tuneEnd included a player with no
        # row before tuneStart.  Cohort priors must fall back to the explicit
        # league prior rather than raising KeyError or using post-cutoff rows.
        prepared = {"p_new": [{"date": date(2026, 1, 5)}],
                    "p_old": [{"date": date(2026, 1, 6)}]}
        fake_priors = {
            "cohorts": [],
            "league": {
                "rates": {stat: 0.1 for stat in form.RATE_STATS},
                "conversion": {stat: 0.45 for stat in form.SHOT_STATS},
            },
        }
        dummy = {"halfLifeDays": 60, "targets": 1, "meanLogScore": 0.0,
                 "scores": {"60": 0.0}}
        splits = {"tuneStart": "2026-01-01", "tuneEnd": "2026-01-31"}
        with mock.patch.object(form, "fit_role_priors", return_value=fake_priors), \
                mock.patch.object(form_validation, "tune_stat", return_value=dummy) as tune:
            result = form_validation.tune_half_lives(
                prepared, splits, {}, {}, cohort_prepared={"p_old": []})
        self.assertEqual(result["rateHalfLivesDays"]["fga2"], 60)
        self.assertEqual(tune.call_count,
                         len(form.RATE_STATS) + len(form.COUNT_EFF_STATS)
                         + len(form.SHOT_STATS))


class RefreshArtifactProvenanceTest(unittest.TestCase):
    def _snapshot(self, db, issued):
        row = db.execute(
            "SELECT body FROM snapshots WHERE league='L' AND roster='7' AND issued=?",
            (issued,)).fetchone()
        self.assertIsNotNone(row)
        return unpack(row[0])

    def test_refresh_fit_release_versions_artifact_and_snapshot_keeps_provenance(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "refresh-fit.db")
            try:
                fixture = build_refresh_fixture(db)
                fitted = deployable_calibration_payload(
                    fixture["coverage"], scope=_refresh_scope(),
                    fit_information_cutoff=fixture["issued"])
                fit_mock = mock.Mock(return_value=fitted)
                run_refresh(db, fixture, fit_mock)
                self.assertEqual(fit_mock.call_count, 1)
                snapshot = self._snapshot(db, fixture["issued"])
                validation = snapshot["validation"]
                self.assertEqual(validation["source"], "refresh_fit_at_origin")
                self.assertNotIn("cdf", validation)
                self.assertEqual(validation["_artifact"]["fitCutoff"],
                                 fixture["coverage"])
                self.assertTrue(validation["_artifact"]["strictProspective"])
                self.assertFalse(validation["_artifact"]["legacy"])
                scoring = {str(k): float(v) for k, v in STANDARD_WEIGHTS.items()}
                legacy_key = f"validation:{scoring_version(scoring)}:{VERSION}"
                legacy = db.execute(
                    "SELECT body FROM inputs WHERE name=?", (legacy_key,)).fetchone()
                self.assertIsNotNone(legacy)
                self.assertEqual(unpack(legacy[0])["source"],
                                 "refresh_fit_at_origin")
                records = [record for record in
                           replay_origin.list_artifact_records(db)
                           if record["kind"] == "calibration"]
                self.assertTrue(any(not record["legacy"]
                                    and record["fitCutoff"] == fixture["coverage"]
                                    and record["availableAt"] == fixture["issued"]
                                    for record in records))
                # Re-running at the same origin consumes the stored artifact
                # and does not refit or leak later information.
                fit_mock.reset_mock()
                run_refresh(db, fixture, fit_mock)
                self.assertFalse(fit_mock.called)
                snapshot2 = self._snapshot(db, fixture["issued"])
                self.assertEqual(snapshot2["validation"]["source"],
                                 "refresh_fit_at_origin")
                self.assertEqual(
                    snapshot2["validation"]["_artifact"]["key"],
                    validation["_artifact"]["key"])
            finally:
                db.close()

    def test_refresh_legacy_conversion_and_uncalibrated_fallback_provenance(self):
        with TemporaryDirectory() as tmp:
            # Eligible legacy calibration gets a versioned artifact on refresh
            # without refitting, and the snapshot preserves its provenance.
            db = connect(Path(tmp) / "refresh-legacy.db")
            try:
                fixture = build_refresh_fixture(db)
                legacy = deployable_calibration_payload(
                    fixture["coverage"], scope=_refresh_scope(),
                    fit_information_cutoff=fixture["issued"],
                    source="legacy_calibration")
                scoring = {str(k): float(v) for k, v in STANDARD_WEIGHTS.items()}
                legacy_key = f"validation:{scoring_version(scoring)}:{VERSION}"
                db.execute("INSERT OR REPLACE INTO inputs VALUES (?,?)",
                           (legacy_key, pack(legacy)))
                db.commit()
                fit_mock = mock.Mock(return_value=None)
                run_refresh(db, fixture, fit_mock)
                self.assertFalse(fit_mock.called)
                snapshot = self._snapshot(db, fixture["issued"])
                validation = snapshot["validation"]
                self.assertFalse(validation["_artifact"]["legacy"])
                self.assertEqual(validation["_artifact"]["fitCutoff"],
                                 fixture["coverage"])
                self.assertFalse(validation["_artifact"]["strictProspective"])
                artifact_key_value = validation["_artifact"]["key"]
                self.assertTrue(artifact_key_value.startswith("artifact:calibration:"))
                stored = db.execute(
                    "SELECT body FROM inputs WHERE name=?",
                    (artifact_key_value,)).fetchone()
                self.assertIsNotNone(stored)
                self.assertEqual(unpack(stored[0])["source"],
                                 "refresh_cached_legacy")
            finally:
                db.close()

            db = connect(Path(tmp) / "refresh-fallback.db")
            try:
                fixture = build_refresh_fixture(db)
                fit_mock = mock.Mock(return_value=None)
                run_refresh(db, fixture, fit_mock)
                self.assertEqual(fit_mock.call_count, 1)
                snapshot = self._snapshot(db, fixture["issued"])
                validation = snapshot["validation"]
                self.assertEqual(validation["source"], "uncalibrated_fallback")
                self.assertFalse(validation["calibrated"])
                self.assertTrue(validation["replayBaselineOnly"])
                self.assertNotIn("cdf", validation)
                self.assertFalse(validation["artifact"]["available"])
                self.assertEqual(validation["artifact"]["reason"],
                                 "NO_ELIGIBLE_CALIBRATION_ARTIFACT")
                # Uncalibrated refresh did not fabricate a calibration artifact.
                self.assertEqual(
                    [record for record in replay_origin.list_artifact_records(db)
                     if record["kind"] == "calibration"], [])
            finally:
                db.close()

    def test_completed_current_week_game_does_not_shadow_origin_evidence(self):
        # Regression: grading a completed game inside the current forecast
        # week must not replace the outer origin evidence dict used for the
        # next player's production_forecast call.
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "refresh-evidence-shadow.db")
            try:
                fixture = build_refresh_fixture(db)
                fixture["people"]["67890"] = {
                    "id": "67890", "name": "Second Player", "team": "DEN",
                }
                fixture["bySleeper"]["sleeper2"] = "67890"
                fixture["rosters"][0]["players"].append("sleeper2")
                fixture["rosters"][0].setdefault("starters", []).append(
                    "sleeper2")
                fixture["directory"]["sleeper2"] = {
                    "full_name": "Second Player", "team": "DEN",
                    "active": True,
                }
                save_time = "2026-12-12T00:00:00+00:00"
                team_id, opponent_id = "1610612743", "1610612747"
                _save_appearances(db, [
                    make_row(
                        "2026-12-11", game="0022600902", player="12345",
                        team=team_id, opponent=opponent_id),
                    make_row(
                        "2026-12-11", game="0022600902", player="67890",
                        team=team_id, opponent=opponent_id),
                    make_row(
                        "2026-12-01", game="h15", player="67890",
                        team=team_id, opponent=opponent_id),
                ], save_time)
                _save_team_games(
                    db, team_fixture_rows(
                        "0022600902", "2026-12-11"),
                    save_time)
                schedule_input = {
                    "leagueSchedule": {
                        "seasonYear": "2026-27",
                        "gameDates": [
                            {
                                "gameDate": "2026-12-11",
                                "games": [{
                                    "gameId": "0022600902",
                                    "gameDateEst": "2026-12-11T00:00:00",
                                    "gameDateTimeUTC": "2026-12-12T00:30:00Z",
                                    "gameStatus": 3, "weekNumber": 8,
                                    "homeTeam": {
                                        "teamId": int(team_id),
                                        "teamTricode": "DEN",
                                        "teamCity": "Denver",
                                        "teamName": "Nuggets",
                                    },
                                    "awayTeam": {
                                        "teamId": int(opponent_id),
                                        "teamTricode": "LAL",
                                        "teamCity": "Los Angeles",
                                        "teamName": "Lakers",
                                    },
                                }],
                            },
                            {
                                "gameDate": "2026-12-14",
                                "games": [{
                                    "gameId": "0022600903",
                                    "gameDateEst": "2026-12-14T00:00:00",
                                    "gameDateTimeUTC": "2026-12-15T00:30:00Z",
                                    "gameStatus": 1, "weekNumber": 8,
                                    "homeTeam": {
                                        "teamId": int(team_id),
                                        "teamTricode": "DEN",
                                        "teamCity": "Denver",
                                        "teamName": "Nuggets",
                                    },
                                    "awayTeam": {
                                        "teamId": int(opponent_id),
                                        "teamTricode": "LAL",
                                        "teamCity": "Los Angeles",
                                        "teamName": "Lakers",
                                    },
                                }],
                            },
                        ],
                    },
                }
                service._put(
                    db, "schedule",
                    [schedule_input, "2026-12-12T00:00:00+00:00"])
                db.commit()
                fixture["issued"] = "2026-12-12T18:00:00+00:00"
                fit_mock = mock.Mock(return_value=None)
                response = run_refresh(db, fixture, fit_mock)
                self.assertEqual(response["modelVersion"], VERSION)
                snapshot = self._snapshot(db, fixture["issued"])
                self.assertTrue(any(
                    row.get("gameId") == "0022600902"
                    for row in (snapshot.get("results") or {}).get(
                        "12345", [])
                ))
                second_forecasts = (snapshot.get("forecasts") or {}).get(
                    "67890", [])
                self.assertTrue(any(
                    row.get("gameId") == "0022600903"
                    for row in second_forecasts
                ))
            finally:
                db.close()


class LegacyTask8OriginTest(unittest.TestCase):
    def _seed_legacy_db(self, db):
        weights = {k: float(v) for k, v in STANDARD_WEIGHTS.items()}
        origin_weights = {**weights, "stl": 3.0}
        initial = "2026-10-23T00:00:00+00:00"
        rows = []
        # p_short: 8 prior same-team games (30 min) then a short target.
        for i in range(8):
            day = (date(2026, 10, 1) + timedelta(days=i * 3)).isoformat()
            rows.append(make_row(day, game=f"gs{i}", player="p_short",
                                 minutes=30.0))
        rows.append(make_row("2026-11-01", game="g-target", player="p_short",
                             minutes=18.0))
        # p_thin: 2 prior games -> oneToSeven cohort in thin-history replay.
        rows.append(make_row("2026-10-19", game="gt0", player="p_thin",
                             minutes=30.0))
        rows.append(make_row("2026-10-21", game="gt1", player="p_thin",
                             minutes=30.0))
        rows.append(make_row("2026-11-01", game="g-target", player="p_thin",
                             minutes=30.0))
        # Future row exercises strict date-bound exclusion in origin loaders.
        rows.append(make_row("2026-11-05", game="g-future", player="p_short",
                             minutes=30.0))
        _save_appearances(db, rows, initial)
        team_rows = [{
            "game": "g-target", "date": "2026-11-01", "team": "DEN",
            "opponent": "LAL", "pace": 100.0, "off_rating": 114.0,
            "def_rating": 108.0, "opp_tov_per100": 14.0,
            "opp_misses_per100": 45.0, "opp_fta_per100": 20.0,
        }]
        _save_team_games(db, team_rows, initial)
        origin_issue = "2026-10-27T12:00:00+00:00"
        snapshot_body = {
            "schemaVersion": 1, "modelVersion": VERSION,
            "scoringVersion": scoring_version(origin_weights),
            "issuedAt": origin_issue, "scoringWeights": origin_weights,
            "people": {}, "forecasts": {}, "results": {}, "forms": {},
            "sources": {}, "state": "partial", "dataThrough": "2026-10-22",
            "validation": None, "scheduleWeeksByDate": {},
        }
        db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
                   ("L", "7", origin_issue, pack(snapshot_body)))
        schedule_payload = {
            "games": [{
                "gameId": "g-target", "week": 9, "date": "2026-11-01",
                "tipoff": "2026-11-01T23:00:00+00:00", "status": 1,
                "home": "DEN", "away": "LAL",
                "source": "synthetic_local_fixture",
            }],
            "teams": {"1": "DEN", "2": "LAL"},
        }
        schedule.store_schedule_revision(
            db, schedule_payload, source="synthetic_local_fixture",
            known_from="2026-10-20T00:00:00+00:00", season="2026",
            recorded_at="2026-10-20T00:00:00+00:00")
        db.commit()
        return rows, team_rows, origin_weights, schedule_payload

    def _evidence_for(self, index):
        cache = {}

        def evidence(day):
            day = str(day)[:10]
            if day not in cache:
                origin = replay_origin.origin_for_day(day)
                cache[day] = index.evidence(
                    origin, target_date=day, policy="strict",
                    fallback_weights=STANDARD_WEIGHTS,
                    fallback_scoring_provenance="predeclared_default_fallback",
                    model_version=VERSION,
                    calibration_mode="artifact_then_uncalibrated",
                    include_team=True, include_role_events=True,
                    include_injuries=True, include_schedule=True)
            return cache[day]

        return evidence

    def _signatures(self, histories, evidence_for):
        thin = thin_history._select_cases(
            histories, "2026-11-01", "2026-11-01",
            evidence_for=evidence_for)
        short = short_game._select_cases(
            histories, "2026-11-01", "2026-11-01",
            evidence_for=evidence_for)
        thin_sig = [
            (case["pid"], case["target"]["game"], tuple(case["cohorts"]),
             len(case["priorPlayed"]),
             tuple(sorted((r["date"], r["min"]) for r in case["priorPlayed"])),
             tuple(sorted((r["date"], r["min"]) for r in case["rowsBefore"])))
            for case in thin
        ]
        short_sig = [
            (case["pid"], case["target"]["game"], case["team"],
             len(case["priorSameTeam"]), case["priorEligible"],
             case["priorShort"], case["actualShort"],
             round(case["screen"]["medianMinutes"], 4) if case["screen"]["medianMinutes"] is not None else None,
             tuple(sorted((r["date"], r["min"]) for r in case["rowsBefore"])))
            for case in short
        ]
        return thin_sig, short_sig

    def test_legacy_task8_loaders_and_selection_are_origin_aware_and_invariant(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "task8.db")
            try:
                rows, team_rows, origin_weights, schedule_payload = (
                    self._seed_legacy_db(db))
                origin = "2026-11-02T12:00:00+00:00"
                index_early = replay_origin.EvidenceIndex(db)
                outcomes_early = replay_origin.load_outcomes(db)["byPlayer"]
                ev_early = self._evidence_for(index_early)

                thin_early = thin_history.load_data(db, origin=origin)
                self.assertNotIn(("2026-11-05", "g-future"),
                                 {(r["date"], r["game"]) for r in
                                  thin_early[0].get("p_short", [])})
                self.assertIn(("2026-11-01", "g-target"),
                              {(r["date"], r["game"]) for r in
                               thin_early[0].get("p_short", [])})
                self.assertEqual(thin_early[2]["stl"], 3.0)
                self.assertNotIn("stl", {
                    k: v for k, v in thin_early[2].items() if v == 4.0})
                short_early = short_game.load_data(
                    db, completed_through="2026-12-15", origin=origin)
                self.assertTrue(short_early[2]["knownFromFiltered"])
                self.assertEqual(short_early[2]["origin"], origin)
                self.assertEqual(short_early[2]["scoringSource"],
                                 "origin_snapshot")
                self.assertEqual(short_early[1]["stl"], 3.0)
                store_early = absence_pilot.load_store(
                    db, completed_through="2026-12-15", origin=origin)
                self.assertTrue(store_early["knownFromFiltered"])
                self.assertEqual(store_early["scoring"]["stl"], 3.0)
                self.assertEqual(store_early["scheduleProvenance"]["source"],
                                 "task5_schedule_revisions")
                self.assertEqual(store_early["games"][0]["id"], "g-target")
                self.assertEqual(store_early["games"][0]["tipoff"],
                                 "2026-11-01T23:00:00+00:00")
                thin_sig_early, short_sig_early = self._signatures(
                    outcomes_early, ev_early)
                self.assertEqual([s[0] for s in thin_sig_early], ["p_thin"])
                self.assertIn("oneToSeven", thin_sig_early[0][2])
                self.assertEqual([s[0] for s in short_sig_early], ["p_short"])
                self.assertTrue(short_sig_early[0][6])  # actualShort

                # Later revisions: corrected final for a prior game, corrected
                # team context, later snapshot scoring, later schedule tipoff.
                later = "2026-11-10T00:00:00+00:00"
                corrected = []
                for row in rows:
                    copy = dict(row)
                    if (row["player"], row["game"]) == ("p_short", "gs7"):
                        copy["min"] = 12.0
                        copy["pts"] = 4
                    if (row["player"], row["game"]) == ("p_thin", "gt1"):
                        copy["min"] = 10.0
                        copy["pts"] = 2
                    corrected.append(copy)
                _save_appearances(db, corrected, later)
                _save_team_games(db, [{**team_rows[0], "pace": 112.0}], later)
                later_weights = {**origin_weights, "stl": 4.0}
                later_issue = "2026-11-05T00:00:00+00:00"
                later_body = {
                    "schemaVersion": 1, "modelVersion": VERSION,
                    "scoringVersion": scoring_version(later_weights),
                    "issuedAt": later_issue, "scoringWeights": later_weights,
                    "people": {}, "forecasts": {}, "results": {}, "forms": {},
                    "sources": {}, "state": "partial", "dataThrough": "2026-11-04",
                    "validation": None, "scheduleWeeksByDate": {},
                }
                db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
                           ("L", "7", later_issue, pack(later_body)))
                later_schedule = {
                    "games": [{
                        "gameId": "g-target", "week": 9, "date": "2026-11-02",
                        "tipoff": "2026-11-02T23:00:00+00:00", "status": 1,
                        "home": "DEN", "away": "LAL",
                        "source": "synthetic_local_fixture",
                    }],
                    "teams": {"1": "DEN", "2": "LAL"},
                }
                schedule.store_schedule_revision(
                    db, later_schedule, source="synthetic_local_fixture",
                    known_from=later, season="2026", recorded_at=later)
                db.commit()
                # Verify the later revisions are actually the current records.
                current = replay_origin.load_outcomes(db)["byPlayer"]
                self.assertEqual(
                    next(r for r in current["p_short"] if r["game"] == "gs7")["min"],
                    12.0)

                index_late = replay_origin.EvidenceIndex(db)
                outcomes_late = replay_origin.load_outcomes(db)["byPlayer"]
                ev_late = self._evidence_for(index_late)
                thin_late = thin_history.load_data(db, origin=origin)
                short_late = short_game.load_data(
                    db, completed_through="2026-12-15", origin=origin)
                store_late = absence_pilot.load_store(
                    db, completed_through="2026-12-15", origin=origin)
                self.assertEqual(strip_private_meta(thin_late[0]),
                                 strip_private_meta(thin_early[0]))
                self.assertEqual(thin_late[1], thin_early[1])
                self.assertEqual(thin_late[2], thin_early[2])
                self.assertEqual(strip_private_meta(thin_late[3]),
                                 strip_private_meta(thin_early[3]))
                self.assertEqual(strip_private_meta(short_late[0]),
                                 strip_private_meta(short_early[0]))
                self.assertEqual(short_late[1], short_early[1])
                self.assertEqual(strip_private_meta(store_late["histories"]),
                                 strip_private_meta(store_early["histories"]))
                self.assertEqual(store_late["scoring"], store_early["scoring"])
                self.assertEqual(store_late["games"], store_early["games"])
                self.assertEqual(strip_private_meta(store_late["teamRows"]),
                                 strip_private_meta(store_early["teamRows"]))
                self.assertEqual(store_late["scheduleProvenance"],
                                 store_early["scheduleProvenance"])
                thin_sig_late, short_sig_late = self._signatures(
                    outcomes_late, ev_late)
                self.assertEqual(thin_sig_late, thin_sig_early)
                self.assertEqual(short_sig_late, short_sig_early)
                # Charged origin-known prior values never use the correction.
                self.assertIn(30.0, [row[1] for row in thin_sig_late[0][4]])

                # Origin-less loaders are explicitly grading/outcome stores
                # with predeclared fallback weights, never later snapshots.
                short_outcomes = short_game.load_data(db)
                self.assertFalse(short_outcomes[2]["knownFromFiltered"])
                self.assertEqual(short_outcomes[2]["outcomesStore"],
                                 "current_appearances_grading_only")
                self.assertEqual(short_outcomes[1]["stl"], 2.0)
                self.assertEqual(
                    next(r for r in short_outcomes[0]["p_short"]
                         if r["game"] == "gs7")["min"], 12.0)
                store_outcomes = absence_pilot.load_store(db)
                self.assertFalse(store_outcomes["knownFromFiltered"])
                self.assertEqual(store_outcomes["outcomesStore"],
                                 "current_appearances_grading_only")
                self.assertEqual(store_outcomes["scoring"]["stl"], 2.0)
                thin_outcomes = thin_history.load_data(db)
                self.assertEqual(thin_outcomes[2]["stl"], 2.0)
                self.assertEqual(
                    next(r for r in thin_outcomes[0]["p_short"]
                         if r["game"] == "gs7")["min"], 12.0)

                # Absence join uses the origin-known schedule tipoff rather
                # than a later mutated stored tipoff.
                mutated_store = {
                    **store_early,
                    "games": [{**store_early["games"][0],
                               "tipoff": "2026-11-02T23:00:00+00:00"}],
                }
                report_time = "2026-11-02T12:00:00+00:00"

                @contextlib.contextmanager
                def fake_archive(*_args, **_kwargs):
                    yield {"injury_report": "injury",
                           "player_game_status": "status"}

                def fake_iter(path, batch_size=50000):
                    if path == "injury":
                        return iter([{
                            "game_id": "g-target", "player_id": "p_short",
                            "team_id": "DEN", "status": "Out",
                            "reason": "synthetic", "detail": "",
                            "report_time": report_time,
                        }])
                    return iter([])

                with mock.patch.object(sources, "archive_files",
                                       fake_archive), \
                        mock.patch.object(absence_pilot, "_iter_parquet",
                                          side_effect=fake_iter):
                    origin_join = absence_pilot.collect_absence_join(
                        mutated_store, completed_through="2026-12-15",
                        archive_season=2027, evidence_for=ev_early)
                    self.assertEqual(origin_join["outDesignations"], 0)
                    raw_join = absence_pilot.collect_absence_join(
                        mutated_store, completed_through="2026-12-15",
                        archive_season=2027)
                    self.assertEqual(raw_join["outDesignations"], 1)
            finally:
                db.close()

    def test_opportunity_and_role_origin_loaders_exclude_later_corrections(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "opportunity.db")
            try:
                rows = [make_row((date(2026, 10, 1) + timedelta(days=i * 2)).isoformat(),
                                 game=f"g{i}", player="p0", minutes=30.0)
                        for i in range(6)]
                initial = "2026-10-12T00:00:00+00:00"
                _save_appearances(db, rows, initial)
                db.commit()
                origin = "2026-10-12T12:00:00+00:00"
                early = opportunity_validation._load_histories(db, origin=origin)
                self.assertEqual(
                    [r["min"] for r in early["p0"]], [30.0] * 6)
                corrected = [{**row, "min": 12.0} if row["game"] == "g5"
                             else dict(row) for row in rows]
                _save_appearances(db, corrected, "2026-10-15T00:00:00+00:00")
                db.commit()
                late_origin = opportunity_validation._load_histories(
                    db, origin=origin)
                self.assertEqual(strip_private_meta(late_origin["p0"]),
                                 strip_private_meta(early["p0"]))
                current = opportunity_validation._load_histories(db)
                self.assertEqual(
                    next(r for r in current["p0"] if r["game"] == "g5")["min"],
                    12.0)
                role_histories = role_validation._load(db, origin=origin)
                self.assertEqual(
                    [r["min"] for r in role_histories[0]["p0"]], [30.0] * 6)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
