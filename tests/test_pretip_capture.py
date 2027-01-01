"""Audit exercises for the Part I.3 pre-tip producer and capture command.

Covers the required pre-tip audit exercises:

* eligible pair (both arms result-bearing from the same origin-known inputs);
* debut with a baseline abstention and candidate-only issuance;
* official Doubtful/Out zero for both arms under the shared injury rule;
* revised tipoff (origin-known revised tipoff drives the H24 slot);
* post-tip issuance (``lateIssuance: true``, excluded from H24 window);
* duplicate replay idempotency;
* conflicting duplicate rejection (store untouched);
* interruption before publication leaves the store unchanged, resume recovers;
* no write to ``data/player-projections.sqlite3`` (hash before/after + read-only
  preflight proof);
* a later/target final injected into a private DB copy never enters the
  origin forecast inputs (predictions identical without/with the later final).

The integration class uses a private consistent copy of the main database
(opened read-only at the source); it never writes the main database.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from model import ml_features as mf
from model import online_role_eval as oe
from model import pretip_capture as capture
from model import pretip_grade as grader
from model import pretip_serving as serving
from model import prospective_contract as pc
from tests import test_pretip_grade as grade_support

ROOT = Path(__file__).resolve().parents[1]
MAIN_DB = ROOT / "data/player-projections.sqlite3"
ORIGIN_21Z = "2026-12-30T21:00:00Z"
TARGET_DATE = "2026-12-31"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return pc.iso_utc(dt)


def _draws(seed: int, arm_index: int = 0):
    """Small deterministic valid 320-draw result for synthetic tests."""
    base = float(seed % 17)
    return {
        "drawIds": list(range(serving.DRAW_COUNT)),
        "minutes": [round(min(40.0, 8.0 + base + (i % 9)), 6)
                    for i in range(serving.DRAW_COUNT)],
        "fpts": [round(4.0 + base + 0.5 * (i % 13) + 3.0 * arm_index, 6)
                 for i in range(serving.DRAW_COUNT)],
    }


def _zero_result():
    return {"drawIds": list(range(serving.DRAW_COUNT)),
            "minutes": [0.0] * serving.DRAW_COUNT,
            "fpts": [0.0] * serving.DRAW_COUNT}


def _protocol_dict(status="frozen", *,
                   frozen_at="2026-12-29T00:00:00Z"):
    return {
        "id": "prospective-workload-2027",
        "version": 1,
        "status": status,
        "frozenAtUtc": frozen_at if status == "frozen" else None,
        "sha256": pc.sha256_canonical({"protocol": "unit-test", "status": status}),
        "name": "unit test protocol",
        "part": "I.3-test",
        "rulesSha256": pc.sha256_canonical({"rules": "unit-test"}),
        "path": "unit-test-protocol.json",
    }


def _origin_context(origin: str, *, known_bound="2026-12-30",
                    consumed="2026-12-30T19:58:00Z"):
    snapshot_sha = pc.sha256_canonical({"snapshot": "unit-test"})
    schedule_sha = pc.sha256_canonical({"schedule": "unit-test"})
    injury_sha = pc.sha256_canonical({"injury": "unit-test"})
    return {
        "origin": origin,
        "informationCutoff": origin,
        "knownDateBound": known_bound,
        "weights": dict(serving.SCORING_WEIGHTS),
        "scoringVersion": serving.SCORING_REVISION,
        "scoringProvenance": {},
        "schedule": {
            "revisionId": "sched-test-20261230",
            "knownFrom": "2026-12-30T18:00:00Z",
            "source": "unit_test",
            "payloadHash": schedule_sha,
            "strictProspective": True,
            "approximations": [],
        },
        "snapshot": {
            "revision": "snap:unittest",
            "issuedAt": "2026-12-30T18:00:00Z",
            "digest": snapshot_sha,
            "peopleCount": 10,
            "source": "unit_test",
            "knownAtOrigin": True,
        },
        "injuries": {
            "mode": "durable_strict",
            "policy": "durable_strict",
            "selectedAvailability": "2026-12-30T18:00:00Z",
            "revisionDigest": injury_sha,
            "authoritative": True,
            "strictPointInTime": True,
            "editionsUsed": 1,
            "selectedRows": 1,
            "usableStatusRows": 1,
        },
        "evidenceIds": [
            "schedule:sched-test-20261230",
            "snapshot:unittest",
            f"injury-replay:{injury_sha}",
            f"scoring:{serving.SCORING_REVISION}",
        ],
        "observedSourceCutoffUtc": consumed,
        "databaseSha256": pc.sha256_canonical({"database": "unit-test"}),
    }


def _synthetic_slot(origin: str, *, tipoff=None, player_ids=("900001", "900002", "900003"),
                    schedule_revision="sched-test-20261230",
                    game_id="0022600480", statuses=None):
    """Build a complete synthetic slot-prediction package (no DB required)."""
    origin = pc.iso_utc(origin)
    origin_slot = f"H24@{origin}"
    tipoff = pc.iso_utc(tipoff or (pc.parse_utc(origin) + timedelta(hours=24)))
    target_date = pc.parse_utc(tipoff).astimezone(
        __import__("zoneinfo").ZoneInfo("America/New_York")).date().isoformat()
    context = _origin_context(origin)
    context["schedule"]["revisionId"] = schedule_revision
    universe = []
    for index, player_id in enumerate(player_ids):
        case = pc.build_case(
            season=serving.CASE_SEASON, gameId=game_id, playerId=player_id,
            league=serving.LEAGUE, scoringRevision=serving.SCORING_REVISION,
            slotName="H24", scheduledOriginUtc=origin,
            scheduledTipoffUtc=tipoff, targetDate=target_date)
        universe.append({
            "caseKey": case["caseKey"],
            "season": case["season"],
            "gameId": case["gameId"],
            "playerId": case["playerId"],
            "league": case["league"],
            "scoringRevision": case["scoringRevision"],
            "slotName": case["slotName"],
            "scheduledOriginUtc": case["scheduledOriginUtc"],
            "scheduledTipoffUtc": case["scheduledTipoffUtc"],
            "targetDate": case["targetDate"],
            "originSlot": case["originSlot"],
            "scheduleRevision": schedule_revision,
            "scheduleKnownFrom": context["schedule"]["knownFrom"],
            "team": "1610612737",
            "teamAbbr": "ATL",
            "opponent": "1610612749",
            "opponentAbbr": "MIL",
            "homeAway": 1.0,
            "week": 11,
            "source": "unit_test",
        })
    predictions = {arm: {} for arm in serving.ARMS}
    default_statuses = {
        "900001": {"released_baseline": "issued", "recent_workload": "issued"},
        "900002": {"released_baseline": "abstained", "recent_workload": "issued"},
        "900003": {"released_baseline": "fallback", "recent_workload": "issued"},
    }
    status_map = statuses or default_statuses
    for index, row in enumerate(universe):
        case = serving.case_from_universe_row(row)
        seed = serving.case_seed(case)
        for arm_index, arm in enumerate(serving.ARMS):
            status = status_map.get(row["playerId"], {}).get(
                arm, "issued" if arm == serving.CANDIDATE_ARM else "fallback")
            if status == "issued":
                result = _draws(seed + 11 * index, arm_index)
                reason, fallback = None, None
            elif status == "fallback":
                result = _draws(seed + 11 * index, arm_index)
                reason = "DISCIPLINE_PARTIALLY_VERIFIED"
                fallback = {"source": "unit_test_fallback", "reason": reason,
                            "version": serving.BASELINE_ARTIFACT_VERSION}
            elif status == "official_status_zero":
                result, reason, fallback = _zero_result(), pc.REASON_OFFICIAL_ZERO, None
            elif status == "abstained":
                result = None
                reason = pc.REASON_ABSTAINED_NO_HISTORY
                fallback = None
            else:
                raise AssertionError(f"unknown synthetic status {status}")
            predictions[arm][row["caseKey"]] = {
                "status": status,
                "reason": reason,
                "fallback": fallback,
                "result": result,
                "provenance": {
                    "kind": "serving",
                    "source": "model.pretip_serving.unit_test",
                    "modelVersion": (serving.BASELINE_ARTIFACT_VERSION
                                     if arm == serving.BASELINE_ARM
                                     else serving.RECENT_ARTIFACT_VERSION),
                    "calibration": (
                        {"applied": True, "version": "quarter-role-closing-5",
                         "fitCutoffUtc": "2026-12-15T00:00:00Z",
                         "classification": "historically_reconstructable_reference",
                         "historicalReference": True, "diagnosticOnly": False,
                         "approximationLabels": [], "approximations": []}
                        if arm == serving.BASELINE_ARM else
                        {"applied": False, "reason": "unit test", "version": None,
                         "fitCutoffUtc": "2026-12-09T12:00:00Z"}),
                    "consumedEvidence": {
                        "originSlot": origin_slot,
                        "evidenceIds": context["evidenceIds"],
                    },
                    "caseSeed": seed,
                },
                "fitCutoffUtc": ("2026-12-30T00:00:00Z"
                                 if arm == serving.BASELINE_ARM
                                 else "2026-12-09T12:00:00Z"),
                "evidenceIds": context["evidenceIds"] + [f"artifact:{arm}:test"],
            }
    recent_artifacts = {
        "tuningSha256": pc.sha256_canonical({"tuning": "unit-test"}),
        "priorPoolSha256": pc.sha256_canonical({"pool": "unit-test"}),
        "priorPoolMetaSha256": pc.sha256_canonical({"meta": "unit-test"}),
        "priorPoolBlock": serving.RECENT_PRIOR_BLOCK,
        "priorFitCutoffUtc": "2026-12-09T12:00:00Z",
    }
    return {
        "schemaVersion": serving_slot_schema(),
        "origin": origin,
        "originSlot": origin_slot,
        "slotName": "H24",
        "offsetHours": 24.0,
        "scheduledOriginUtc": origin,
        "scheduledTipoffUtc": tipoff,
        "targetDates": [target_date],
        "scheduleRevision": schedule_revision,
        "scheduleKnownFrom": context["schedule"]["knownFrom"],
        "schedulePayloadHash": context["schedule"]["payloadHash"],
        "games": [{
            "gameId": game_id,
            "scheduledTipoffUtc": tipoff,
            "targetDate": target_date,
            "home": "1610612737",
            "away": "1610612749",
            "rescheduled": False,
            "postponed": False,
            "cancelled": False,
        }],
        "excludedGames": [],
        "unknownCandidates": [],
        "universe": universe,
        "universeStatuses": ["authoritative"],
        "universeRevisions": ["origin-universe:unittest"],
        "eligibleCaseCount": len(universe),
        "caseMeta": {row["caseKey"]: row for row in universe},
        "arms": list(serving.ARMS),
        "predictions": predictions,
        "evidenceIds": list(context["evidenceIds"]),
        "originContext": context,
        "baselineFitIdentity": {
            "arm": serving.BASELINE_ARM,
            "modelVersion": serving.BASELINE_MODEL_VERSION,
            "sourceFitManifestSha256": pc.sha256_canonical({"fit": "baseline"}),
        },
        "baselineFitSha256": pc.sha256_canonical({"fit": "baseline"}),
        "recentFitIdentity": serving.recent_fit_identity({
            "priorPoolBlock": serving.RECENT_PRIOR_BLOCK,
            "priorPoolSha256": recent_artifacts["priorPoolSha256"],
            "tuningSha256": recent_artifacts["tuningSha256"],
            "priorFitCutoffUtc": recent_artifacts["priorFitCutoffUtc"],
            "priorThrough": "2026-12-09",
            "params": {"minutesHalfLifeDays": 14},
        }),
        "recentFitSha256": pc.sha256_canonical({"fit": "recent"}),
        "recentFitCutoffUtc": "2026-12-09T12:00:00Z",
        "recentArtifacts": recent_artifacts,
        "sourceCutoffUtc": "2026-12-30T19:58:00Z",
        "knownDateBound": "2026-12-30",
        "databaseSha256": context["databaseSha256"],
        "scoringWeights": dict(serving.SCORING_WEIGHTS),
        "scoringRevision": serving.SCORING_REVISION,
        "drawCount": serving.DRAW_COUNT,
        "caseSeedRule": "unit-test case seed rule",
    }


def serving_slot_schema():
    return capture.SCHEMA_SLOT_PREDICTIONS


def _write_protocol_file(directory: Path, *, status="frozen",
                         frozen_at="2026-12-29T00:00:00Z",
                         first_eligible="2026-12-30T20:00:00Z",
                         version=1, extra_payload=None) -> Path:
    path = directory / "protocol.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schemaVersion": "prospective-2027-protocol-1",
        "protocol": {
            "id": "prospective-workload-2027",
            "version": version,
            "part": "I.3-test",
            "name": "unit test protocol",
            "status": status,
            "frozenAtUtc": (frozen_at if status == "frozen" else None),
        },
        "firstEligibleSlotUtc": first_eligible,
        "rulesSha256": pc.sha256_canonical({"rules": "unit-test"}),
    }
    if extra_payload:
        payload.update(extra_payload)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return path


def _resume_args(root: Path, origin: str, protocol_file: Path, **overrides):
    values = dict(
        capture_root=root, store=None, universe=None, capture_manifest=None,
        staging_dir=None, protocol_file=protocol_file, db=MAIN_DB,
        slot="H24", offset_hours=None, tuning=serving.DEFAULT_TUNING,
        prior_pool=serving.DEFAULT_PRIOR_POOL,
        prior_pool_meta=serving.DEFAULT_PRIOR_POOL_META,
        require_frozen=False, allow_draft=False, allow_outside_window=False,
        consumed_cutoff=None, check_only=False, origin=origin, json_out=None,
        now=None, clock_mode=None, fixture_clock=False,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def _capture_args(root: Path, origin: str, protocol_file: Path, *,
                  db=None, now=None, fixture_clock=False, clock_mode=None,
                  allow_outside_window=False, allow_draft=False):
    return argparse.Namespace(
        capture_root=root, store=None, universe=None, capture_manifest=None,
        staging_dir=None, protocol_file=protocol_file, db=db or MAIN_DB,
        slot="H24", offset_hours=None, tuning=serving.DEFAULT_TUNING,
        prior_pool=serving.DEFAULT_PRIOR_POOL,
        prior_pool_meta=serving.DEFAULT_PRIOR_POOL_META,
        require_frozen=False, allow_draft=allow_draft,
        allow_outside_window=allow_outside_window, consumed_cutoff=None,
        origin=origin, json_out=None, now=now, clock_mode=clock_mode,
        fixture_clock=fixture_clock)


def _publish_live(paths, protocol, slot, *, issue, commit, **kwargs):
    """Publish with a deterministic live wall clock (issue, then commit)."""
    kwargs.setdefault("clock_mode", capture.CLOCK_MODE_LIVE)
    with mock.patch.object(
            capture, "_wall_clock_now", side_effect=[issue, commit]):
        return capture._publish_predictions(
            paths=paths, protocol=protocol, slot_predictions=slot, **kwargs)


def _grade_synthetic_package(root: Path, paths: dict, *, frozen,
                             protocol_sha, player_ids=("900001",),
                             game_id="0022600480",
                             tipoff="2026-12-31T20:00:00Z",
                             target="2026-12-31"):
    """Run the grader over a synthetic capture store (labels = played)."""
    labels_specs = [{
        "player": player_id, "game": game_id, "tipoff": tipoff,
        "target": target, "box": grade_support.NORMAL_BOX, "minutes": 24.0,
    } for player_id in player_ids]
    labels_dir = grade_support._build_labels(root / "labels", labels_specs)
    capture_inputs = grader.load_capture_inputs(
        paths["store"], universe_path=paths["universe"],
        capture_manifest_path=paths["capture_manifest"])
    label_package = grader.load_final_package(labels_dir)
    return grader.run_grade(
        protocol=frozen, capture_inputs=capture_inputs,
        label_package=label_package, protocol_sha256=protocol_sha)


def _denied_reasons(scorecard) -> list[str]:
    reasons: list[str] = []
    for items in (scorecard.get("releaseEligibility", {}).get("denied") or
                  {}).values():
        reasons.extend(items)
    return reasons


# ---------------------------------------------------------------------------
# Unit-level audit exercises (no database)
# ---------------------------------------------------------------------------


class PretipServingUnitTest(unittest.TestCase):
    def test_case_seed_matches_task2_rule_and_is_deterministic(self):
        case = pc.build_case(
            season="2027", gameId="0022600481", playerId="1626145",
            slotName="H24", scheduledOriginUtc=ORIGIN_21Z,
            scheduledTipoffUtc="2026-12-31T21:00:00Z", targetDate=TARGET_DATE)
        seed = serving.case_seed(case)
        expected = mf.case_seed(ORIGIN_21Z, TARGET_DATE, "0022600481",
                                "1626145", serving.SCORING_REVISION)
        self.assertEqual(seed, expected)
        self.assertEqual(seed, serving.case_seed(dict(case)))
        self.assertIsInstance(seed, int)
        other = pc.build_case(
            season="2027", gameId="0022600481", playerId="1626146",
            slotName="H24", scheduledOriginUtc=ORIGIN_21Z,
            scheduledTipoffUtc="2026-12-31T21:00:00Z", targetDate=TARGET_DATE)
        self.assertNotEqual(seed, serving.case_seed(other))

    def test_official_doubtful_out_rule_and_both_arm_mapping(self):
        # Rule: only a verified non-empty Out/Doubtful status overrides.
        self.assertEqual(
            serving.official_status_from_entry({"status": "Out"})["status"], "out")
        self.assertEqual(
            serving.official_status_from_entry({"status": "doubtful"})["status"],
            "doubtful")
        self.assertEqual(
            serving.official_status_from_entry({"status": "OUT"})["status"], "out")
        for entry in (
                None, {}, {"status": None}, {"status": ""},
                {"status": None, "ambiguous": True, "ambiguousStatuses": ["out", "questionable"]},
                {"status": "questionable"}, {"status": "probable"},
                {"status": "available"}, {"status": "not_listed", "cleared": True},
                {"status": "IR"}):
            self.assertIsNone(serving.official_status_from_entry(entry),
                              f"unexpected override for {entry!r}")
        evidence = {"injuries": {
            ("0022600480", "900001"): {"status": "Out", "provenance": "report_edition_listing",
                                       "statusPublishedAt": "2026-12-30T13:00:00+00:00"},
            ("0022600480", "900002"): {"status": "Questionable"},
            ("0022600480", "900003"): {"status": None, "ambiguous": True},
        }}
        override = serving.official_status(evidence, "0022600480", "900001")
        self.assertIsNotNone(override)
        self.assertEqual(override["status"], "out")
        self.assertIsNone(serving.official_status(evidence, "0022600480", "900002"))
        self.assertIsNone(serving.official_status(evidence, "0022600480", "900003"))
        self.assertIsNone(serving.official_status(evidence, "0022600480", "900009"))

        origin = ORIGIN_21Z
        tipoff = "2026-12-31T21:00:00Z"
        case = pc.build_case(
            season="2027", gameId="0022600480", playerId="900001",
            slotName="H24", scheduledOriginUtc=origin,
            scheduledTipoffUtc=tipoff, targetDate=TARGET_DATE)
        context = _origin_context(origin)
        identity = {"sourceFitManifestSha256": pc.sha256_canonical({"fit": "baseline"})}
        raw = {
            "forecastBasis": "assumes_playing",
            "modelVersion": serving.BASELINE_MODEL_VERSION,
            "scoreDraws": _draws(1)["fpts"],
            "minutesDraws": _draws(1)["minutes"],
            "coverage": {"status": "usable", "reason": None},
            "configuration": {
                "classification": "historically_reconstructable_reference",
                "diagnosticOnly": False,
                "calibration": {"applied": True, "version": "quarter-role-closing-5",
                                "fitCutoff": "2026-12-15",
                                "source": "historical_released_artifact_reference",
                                "historicalReference": True,
                                "approximationLabels": []},
                "applied": {"calibration": True},
            },
            "provenance": {"approximations": [], "unavailable": []},
        }
        baseline = serving.map_baseline_raw(
            raw, case=case, official=override, origin_context=context, seed=1,
            draw_count=serving.DRAW_COUNT, baseline_fit_identity=identity)
        self.assertEqual(baseline["status"], pc.FORECAST_STATUS_OFFICIAL_ZERO)
        self.assertEqual(baseline["reason"], pc.REASON_OFFICIAL_ZERO)
        self.assertEqual(baseline["result"], _zero_result())
        self.assertTrue(baseline["provenance"]["officialOverride"]["applied"])
        self.assertEqual(
            baseline["provenance"]["officialOverride"]["providerForecastBasis"],
            "assumes_playing")
        candidate = serving.map_candidate_result(
            None, case=case, official=override, origin_context=context,
            recent={"priorFitCutoffUtc": "2026-12-09T12:00:00Z",
                    "priorPoolSha256": "a" * 64, "tuningSha256": "b" * 64,
                    "priorPoolBlock": serving.RECENT_PRIOR_BLOCK,
                    "priorThrough": "2026-12-09", "params": {}},
            seed=1, draw_count=serving.DRAW_COUNT, rows_used=0, profile=None)
        self.assertEqual(candidate["status"], pc.FORECAST_STATUS_OFFICIAL_ZERO)
        self.assertEqual(candidate["reason"], pc.REASON_OFFICIAL_ZERO)
        self.assertEqual(candidate["result"], _zero_result())
        self.assertTrue(candidate["provenance"]["officialOverride"]["applied"])

    def test_baseline_abstention_and_candidate_debut_mapping(self):
        origin = ORIGIN_21Z
        case = pc.build_case(
            season="2027", gameId="0022600480", playerId="900004",
            slotName="H24", scheduledOriginUtc=origin,
            scheduledTipoffUtc="2026-12-31T21:00:00Z", targetDate=TARGET_DATE)
        context = _origin_context(origin)
        identity = {"sourceFitManifestSha256": "c" * 64}
        raw = {
            "forecastBasis": "unavailable",
            "modelVersion": serving.BASELINE_MODEL_VERSION,
            "coverage": {"status": "unavailable", "reason": "NO_PLAYED_HISTORY"},
            "flags": {"unavailableReason": "NO_PLAYED_HISTORY"},
            "configuration": {
                "classification": "historically_reconstructable_reference",
                "diagnosticOnly": False,
                "calibration": {"applied": True, "version": "quarter-role-closing-5",
                                "fitCutoff": "2026-12-15"},
                "applied": {"calibration": True},
            },
            "provenance": {"approximations": [], "unavailable": []},
        }
        baseline = serving.map_baseline_raw(
            raw, case=case, official=None, origin_context=context, seed=1,
            draw_count=serving.DRAW_COUNT, baseline_fit_identity=identity)
        self.assertEqual(baseline["status"], pc.FORECAST_STATUS_ABSTAINED)
        self.assertEqual(baseline["reason"], pc.REASON_ABSTAINED_NO_HISTORY)
        self.assertIsNone(baseline["result"])
        # Candidate issues for the same zero-history debut via donor fallback.
        profile = {"onlineRoleMetadata": {"priorSource": "recent_long_run",
                                          "rowsUsed": 0, "mHat": 18.0,
                                          "sigma": 7.0, "priorMinutesMean": 18.0}}
        result = {
            "forecastBasis": "assumes_playing",
            "_draws": _draws(5)["fpts"],
            "_minutesDraws": _draws(5)["minutes"],
            "reasonCodes": ["QUARTER_FEATURES"],
            "profile": profile,
        }
        candidate = serving.map_candidate_result(
            result, case=case, official=None, origin_context=context,
            recent={"priorFitCutoffUtc": "2026-12-09T12:00:00Z",
                    "priorPoolSha256": "a" * 64, "tuningSha256": "b" * 64,
                    "priorPoolBlock": serving.RECENT_PRIOR_BLOCK,
                    "priorThrough": "2026-12-09", "params": {}},
            seed=1, draw_count=serving.DRAW_COUNT, rows_used=0, profile=profile)
        self.assertEqual(candidate["status"], pc.FORECAST_STATUS_ISSUED)
        self.assertIsNotNone(candidate["result"])
        self.assertEqual(len(candidate["result"]["fpts"]), serving.DRAW_COUNT)
        self.assertTrue(candidate["provenance"]["profile"]["fallbackUsed"])
        self.assertEqual(candidate["provenance"]["profile"]["mHat"], 18.0)
        # Candidate with no donor templates at all abstains distinctly.
        candidate_none = serving.map_candidate_result(
            None, case=case, official=None, origin_context=context,
            recent={"priorFitCutoffUtc": "2026-12-09T12:00:00Z",
                    "priorPoolSha256": "a" * 64, "tuningSha256": "b" * 64,
                    "priorPoolBlock": serving.RECENT_PRIOR_BLOCK,
                    "priorThrough": "2026-12-09", "params": {}},
            seed=1, draw_count=serving.DRAW_COUNT, rows_used=0, profile=None)
        self.assertEqual(candidate_none["status"], pc.FORECAST_STATUS_ABSTAINED)
        self.assertEqual(candidate_none["reason"], "abstained_no_profile_templates")

    def test_baseline_fallback_vs_issued_mapping(self):
        origin = ORIGIN_21Z
        case = pc.build_case(
            season="2027", gameId="0022600480", playerId="900005",
            slotName="H24", scheduledOriginUtc=origin,
            scheduledTipoffUtc="2026-12-31T21:00:00Z", targetDate=TARGET_DATE)
        context = _origin_context(origin)
        identity = {"sourceFitManifestSha256": "d" * 64}
        base_raw = {
            "forecastBasis": "assumes_playing",
            "modelVersion": serving.BASELINE_MODEL_VERSION,
            "scoreDraws": _draws(7)["fpts"],
            "minutesDraws": _draws(7)["minutes"],
            "configuration": {
                "classification": "historically_reconstructable_reference",
                "diagnosticOnly": False,
                "calibration": {"applied": True, "version": "quarter-role-closing-5",
                                "fitCutoff": "2026-12-15"},
                "applied": {"calibration": True},
            },
            "provenance": {"approximations": [], "unavailable": []},
        }
        fallback = serving.map_baseline_raw(
            {**base_raw, "coverage": {"status": "fallback",
                                      "reason": "DISCIPLINE_PARTIALLY_VERIFIED"}},
            case=case, official=None, origin_context=context, seed=1,
            draw_count=serving.DRAW_COUNT, baseline_fit_identity=identity)
        self.assertEqual(fallback["status"], pc.FORECAST_STATUS_FALLBACK)
        self.assertEqual(fallback["fallback"]["reason"],
                         "DISCIPLINE_PARTIALLY_VERIFIED")
        self.assertEqual(fallback["fallback"]["version"],
                         serving.BASELINE_MODEL_VERSION)
        self.assertIsNotNone(fallback["result"])
        issued = serving.map_baseline_raw(
            {**base_raw, "coverage": {"status": "usable", "reason": None}},
            case=case, official=None, origin_context=context, seed=1,
            draw_count=serving.DRAW_COUNT, baseline_fit_identity=identity)
        self.assertEqual(issued["status"], pc.FORECAST_STATUS_ISSUED)
        self.assertIsNone(issued["fallback"])

    def test_paired_draws_and_late_issuance_flags(self):
        origin = "2026-12-30T20:00:00Z"
        slot = _synthetic_slot(origin)
        protocol = _protocol_dict()
        manifest = capture.build_store_manifest(slot, protocol)
        self.assertEqual(manifest["drawCount"], serving.DRAW_COUNT)
        self.assertEqual(manifest["protocol"]["id"], protocol["id"])
        records = serving.records_from_predictions(
            slot, manifest, actual_issue_utc="2026-12-30T20:01:12Z",
            consumed_source_cutoff_utc="2026-12-30T19:58:00Z")
        self.assertEqual(len(records), 6)
        for record in records:
            errors = pc.validate_forecast_record(record, manifest=manifest)
            self.assertEqual(errors, [], f"{record['arm']} {record['case']['caseKey']}")
            self.assertEqual(record["diagnostic"], False)
            self.assertEqual(record["provenance"]["kind"], "serving")
            self.assertNotIn("lateIssuance", record)
            # Fix 1: records carry pre-write issue evidence only; the
            # post-append commit is recorded in the capture-manifest slot.
            timing = record["provenance"]["timing"]
            self.assertEqual(timing["actualIssueUtc"], "2026-12-30T20:01:12Z")
            self.assertEqual(timing["clockMode"], "live")
            self.assertEqual(
                record["provenance"]["consumedEvidence"]["publication"]
                ["clockMode"], "live")
            for key in ("actualCommitUtc", "commitUtc", "committedAtUtc"):
                self.assertNotIn(key, record)
                self.assertNotIn(
                    key,
                    record["provenance"]["consumedEvidence"]["publication"])
                self.assertNotIn(key, timing)
            if record["status"] in pc.FORECAST_RESULT_STATUSES:
                self.assertEqual(record["result"]["drawIds"],
                                 list(range(serving.DRAW_COUNT)))
                self.assertEqual(len(record["result"]["fpts"]), serving.DRAW_COUNT)
                self.assertEqual(len(record["result"]["minutes"]), serving.DRAW_COUNT)
        # Paired: same case seed & aligned draw IDs across arms; draws differ.
        by_key = {(r["arm"], r["case"]["caseKey"]): r for r in records}
        case_key = slot["universe"][0]["caseKey"]
        base = by_key[(serving.BASELINE_ARM, case_key)]
        cand = by_key[(serving.CANDIDATE_ARM, case_key)]
        self.assertNotEqual(base["result"]["fpts"], cand["result"]["fpts"])
        self.assertEqual(base["provenance"]["caseSeed"],
                         cand["provenance"]["caseSeed"])
        self.assertEqual(base["case"], cand["case"])
        # Post-tip issuance: lateIssuance flag required and set.
        late_slot = _synthetic_slot(origin)
        late_records = serving.records_from_predictions(
            late_slot, manifest, actual_issue_utc="2026-12-31T20:05:00Z",
            consumed_source_cutoff_utc="2026-12-30T19:58:00Z")
        for record in late_records:
            self.assertIs(record.get("lateIssuance"), True)
            self.assertEqual(pc.validate_forecast_record(record, manifest=manifest), [])
            pub = record["provenance"]["consumedEvidence"]["publication"]
            self.assertFalse(pub["withinPublicationWindow"])
            self.assertFalse(pub["beforeVerifiedTipoff"])
            self.assertTrue(pub["lateIssuance"])
        # Strict pre-tip cutoff: issue exactly at the origin-known tipoff is
        # already late (the grader excludes issue/commit >= tipoff).
        at_tipoff = serving.records_from_predictions(
            _synthetic_slot(origin), manifest,
            actual_issue_utc="2026-12-31T20:00:00Z",
            consumed_source_cutoff_utc="2026-12-30T19:58:00Z")
        for record in at_tipoff:
            self.assertIs(record.get("lateIssuance"), True)
            pub = record["provenance"]["consumedEvidence"]["publication"]
            self.assertFalse(pub["beforeVerifiedTipoff"])
            self.assertTrue(pub["lateIssuance"])
            self.assertEqual(pc.validate_forecast_record(record, manifest=manifest), [])

    def test_interruption_before_publication_resume_and_replay(self):
        root = Path(tempfile.mkdtemp(prefix="pretip-interrupt-"))
        try:
            protocol_file = _write_protocol_file(root)
            protocol = capture.load_protocol(protocol_file)
            origin = _iso(_utc_now() - timedelta(minutes=2))
            slot = _synthetic_slot(origin)
            paths = capture.resolve_paths(capture_root=root)
            # Simulated crash at the start of the store publication step,
            # after predictions were staged and before any atomic store write.
            with mock.patch.object(
                    pc, "append_forecast_records",
                    side_effect=RuntimeError("simulated crash before publication")):
                with self.assertRaises(RuntimeError):
                    capture._publish_predictions(
                        paths=paths, protocol=protocol, slot_predictions=slot,
                        allow_outside_window=False,
                        consumed_source_cutoff="2026-12-30T19:58:00Z")
            self.assertFalse((paths["store"] / "forecast-records.jsonl").exists())
            self.assertFalse((paths["store"] / "manifest.json").exists())
            self.assertFalse(paths["universe"].exists())
            self.assertFalse(paths["capture_manifest"].exists())
            staging_path = capture._staging_path(paths, slot["originSlot"])
            self.assertTrue(staging_path.exists())
            before_resume = capture._file_snapshot(
                paths, {"staging": staging_path, "storeRecords":
                        paths["store"] / "forecast-records.jsonl"})
            self.assertFalse(before_resume["storeRecords"]["exists"])
            # Resume recovers from the staged predictions and publishes at the
            # real resume time (within the window here).
            args = _resume_args(root, origin, protocol_file)
            report = capture.run_resume(args)
            self.assertEqual(report["action"], "published")
            self.assertEqual(report["appended"], 6)
            self.assertEqual(report["recordCount"], 6)
            self.assertEqual(report["clockMode"], "live")
            self.assertEqual(report["diagnostic"], False)
            self.assertTrue(report["qualifiesForRelease"])
            self.assertEqual(report["commitSource"], "post_append_wall_clock")
            self.assertGreaterEqual(
                pc.parse_utc(report["actualCommitUtc"]),
                pc.parse_utc(report["actualIssueUtc"]))
            summary = pc.validate_store(paths["store"])
            self.assertEqual(summary["recordCount"], 6)
            self.assertEqual(summary["distinctRowKeys"], 6)
            records_sha = report["recordsSha256"]
            self.assertTrue(paths["universe"].exists())
            self.assertTrue(paths["capture_manifest"].exists())
            self.assertTrue(
                capture._file_snapshot(
                    paths, {"staging": staging_path})["staging"]["exists"])
            # Idempotent replay: second resume verifies and writes nothing.
            replay = capture.run_resume(args)
            self.assertEqual(replay["action"], "replayed")
            self.assertEqual(replay["appended"], 0)
            self.assertEqual(replay["recordCount"], 6)
            self.assertEqual(replay["recordsSha256"], records_sha)
            # Replay reports the original issue and commit evidence; the
            # capture-manifest slot keeps the original commit time.
            entry = capture._read_json(paths["capture_manifest"])["slots"][0]
            self.assertEqual(entry["actualIssueUtc"], report["actualIssueUtc"])
            self.assertEqual(entry["actualCommitUtc"],
                             report["actualCommitUtc"])
            self.assertEqual(entry["publishedAtUtc"], report["actualCommitUtc"])
            self.assertEqual(entry["publication"]["actualCommitUtc"],
                             report["actualCommitUtc"])
            self.assertEqual(entry["timing"]["actualCommitUtc"],
                             report["actualCommitUtc"])
            original = replay["originalPublication"]
            self.assertEqual(original["actualIssueUtc"],
                             report["actualIssueUtc"])
            self.assertEqual(original["actualCommitUtc"],
                             report["actualCommitUtc"])
            self.assertTrue(original["qualifiesForRelease"])
            self.assertEqual(
                capture._file_snapshot(
                    paths, {"storeRecords":
                            paths["store"] / "forecast-records.jsonl"})["storeRecords"]["sha256"],
                records_sha)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_duplicate_replay_idempotent_and_conflicting_duplicate_rejected(self):
        root = Path(tempfile.mkdtemp(prefix="pretip-conflict-"))
        try:
            protocol_file = _write_protocol_file(root)
            protocol = capture.load_protocol(protocol_file)
            origin = _iso(_utc_now() - timedelta(minutes=2))
            slot = _synthetic_slot(origin)
            paths = capture.resolve_paths(capture_root=root)
            report = capture._publish_predictions(
                paths=paths, protocol=protocol, slot_predictions=slot)
            self.assertEqual(report["action"], "published")
            self.assertEqual(report["appended"], 6)
            self.assertTrue(report["qualifiesForRelease"])
            records_path = paths["store"] / "forecast-records.jsonl"
            records_before = records_path.read_bytes()
            records = pc.read_forecast_records(paths["store"])
            # Identical replay (same content) is idempotent: no new row.
            identical = dict(records[0])
            result = pc.append_forecast_records(paths["store"], [identical],
                                                manifest=None)
            self.assertEqual(result["appended"], 0)
            self.assertEqual(result["replayed"], 1)
            self.assertEqual(records_path.read_bytes(), records_before)
            # Publishing the same slot predictions again is a replay.
            replay = capture._publish_predictions(
                paths=paths, protocol=protocol, slot_predictions=slot)
            self.assertEqual(replay["action"], "replayed")
            self.assertEqual(replay["appended"], 0)
            self.assertEqual(replay["recordCount"], 6)
            self.assertEqual(replay["originalPublication"]["actualIssueUtc"],
                             report["actualIssueUtc"])
            self.assertEqual(replay["originalPublication"]["actualCommitUtc"],
                             report["actualCommitUtc"])
            self.assertEqual(records_path.read_bytes(), records_before)
            # Conflicting duplicate: same row key, different forecast content.
            tampered = json.loads(json.dumps(records[0]))
            tampered["result"]["fpts"][0] = round(
                tampered["result"]["fpts"][0] + 1.0, 6)
            tampered.pop("contentSha256", None)
            tampered["contentSha256"] = pc.forecast_content_sha256(tampered)
            with self.assertRaises(pc.ConflictingDuplicateError) as ctx:
                pc.append_forecast_records(paths["store"], [tampered],
                                           manifest=None)
            self.assertEqual(len(ctx.exception.conflicts), 1)
            self.assertEqual(records_path.read_bytes(), records_before)
            summary = pc.validate_store(paths["store"])
            self.assertEqual(summary["recordCount"], 6)
            # Resume against a tampered store detects the conflict and leaves
            # the store untouched.
            tampered_store = Path(tempfile.mkdtemp(prefix="pretip-tamper-"))
            try:
                shutil.copytree(paths["store"], tampered_store / "store")
                shutil.copytree(paths["staging_dir"], tampered_store / "staging")
                store_records = tampered_store / "store" / "forecast-records.jsonl"
                lines = store_records.read_text(encoding="utf-8").splitlines()
                row = json.loads(lines[0])
                row["result"]["fpts"][0] = round(row["result"]["fpts"][0] + 2.0, 6)
                row.pop("contentSha256", None)
                row["contentSha256"] = pc.forecast_content_sha256(row)
                lines[0] = pc.canonical_json(row)
                store_records.write_text("\n".join(lines) + "\n", encoding="utf-8")
                tampered_bytes = store_records.read_bytes()
                with self.assertRaises(pc.ConflictingDuplicateError):
                    capture.run_resume(_resume_args(tampered_store, origin,
                                                    protocol_file))
                self.assertEqual(store_records.read_bytes(), tampered_bytes)
            finally:
                shutil.rmtree(tampered_store, ignore_errors=True)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_revised_tipoff_and_post_tip_issuance(self):
        # A revised origin-known tipoff (21:30Z instead of 20:00Z) moves the H24
        # origin slot to 21:30Z; the record binds the origin-known tipoff and
        # schedule revision, and issuance before that tipoff is not late.
        root = Path(tempfile.mkdtemp(prefix="pretip-revised-"))
        try:
            protocol_file = _write_protocol_file(root)
            protocol = capture.load_protocol(protocol_file)
            origin = "2026-12-30T21:30:00Z"
            tipoff = "2026-12-31T21:30:00Z"
            slot = _synthetic_slot(
                origin, tipoff=tipoff, player_ids=("900001",),
                schedule_revision="sched-revised-20261230")
            paths = capture.resolve_paths(capture_root=root)
            report = _publish_live(
                paths, protocol, slot,
                issue="2026-12-30T21:30:10Z",
                commit="2026-12-30T21:30:11Z")
            self.assertEqual(report["action"], "published")
            self.assertFalse(report["lateIssuance"])
            self.assertTrue(report["qualifiesForRelease"])
            self.assertFalse(report["diagnostic"])
            self.assertEqual(report["clockMode"], "live")
            records = pc.read_forecast_records(paths["store"])
            self.assertEqual(len(records), 2)
            for record in records:
                self.assertEqual(record["case"]["originSlot"],
                                 "H24@2026-12-30T21:30:00Z")
                self.assertEqual(record["verifiedTipoffUtc"], tipoff)
                self.assertEqual(record["scheduleRevision"],
                                 "sched-revised-20261230")
                self.assertNotIn("lateIssuance", record)
                self.assertLessEqual(pc.parse_utc(record["actualIssueUtc"]),
                                     pc.parse_utc(record["verifiedTipoffUtc"]))
            self.assertEqual(
                capture._read_json(paths["capture_manifest"])["slots"][0]
                ["scheduledTipoffUtc"], tipoff)
            entry = capture._read_json(paths["capture_manifest"])["slots"][0]
            self.assertEqual(entry["actualIssueUtc"], "2026-12-30T21:30:10Z")
            self.assertEqual(entry["actualCommitUtc"], "2026-12-30T21:30:11Z")
            self.assertEqual(entry["publication"]["wallClockUtc"],
                             "2026-12-30T21:30:10Z")
        finally:
            shutil.rmtree(root, ignore_errors=True)

        # Post-tip issuance: at/after the origin-known tipoff, refused on the
        # live path; the audited override publishes a diagnostic record set
        # (lateIssuance=true, diagnostic provenance: never release-eligible).
        root2 = Path(tempfile.mkdtemp(prefix="pretip-posttip-"))
        try:
            protocol_file = _write_protocol_file(root2)
            protocol = capture.load_protocol(protocol_file)
            origin = "2026-12-30T20:00:00Z"
            slot = _synthetic_slot(origin, player_ids=("900001",))
            paths = capture.resolve_paths(capture_root=root2)
            with self.assertRaises(capture.PretipCaptureError):
                _publish_live(
                    paths, protocol, slot,
                    issue="2026-12-31T20:05:00Z",
                    commit="2026-12-31T20:05:01Z")
            self.assertFalse((paths["store"] / "forecast-records.jsonl").exists())
            self.assertFalse((paths["store"] / "manifest.json").exists())
            self.assertFalse(paths["capture_manifest"].exists())
            self.assertFalse(capture._staging_path(paths, slot["originSlot"]).exists())
            report = _publish_live(
                paths, protocol, slot,
                issue="2026-12-31T20:05:00Z",
                commit="2026-12-31T20:05:01Z",
                allow_outside_window=True)
            self.assertEqual(report["action"], "published")
            self.assertTrue(report["lateIssuance"])
            self.assertFalse(report["withinPublicationWindow"])
            self.assertTrue(report["diagnostic"])
            self.assertTrue(report["auditedTimingOverride"])
            self.assertFalse(report["qualifiesForRelease"])
            self.assertIn("issue_at_or_after_origin_known_tipoff",
                          report["timingViolations"])
            records = pc.read_forecast_records(paths["store"])
            for record in records:
                self.assertIs(record.get("lateIssuance"), True)
                self.assertTrue(record["diagnostic"])
                self.assertEqual(record["provenance"]["kind"],
                                 "retrospective_diagnostic")
                pub = record["provenance"]["consumedEvidence"]["publication"]
                self.assertTrue(pub["lateIssuance"])
                self.assertFalse(pub["beforeVerifiedTipoff"])
                self.assertEqual(pub["clockMode"], "live")
                self.assertTrue(pub["auditedTimingOverride"])
                self.assertEqual(pc.validate_forecast_record(record), [])
            entry = capture._read_json(paths["capture_manifest"])["slots"][0]
            self.assertTrue(entry["diagnostic"])
            self.assertTrue(entry["auditedTimingOverride"])
            self.assertEqual(entry["actualCommitUtc"], "2026-12-31T20:05:01Z")
            self.assertFalse(entry["publication"]["qualifiesForRelease"])
            self.assertFalse(entry["timing"]["qualifiesForRelease"])
        finally:
            shutil.rmtree(root2, ignore_errors=True)

    def test_early_publication_refused_and_live_draft_protocol_refused(self):
        root = Path(tempfile.mkdtemp(prefix="pretip-window-"))
        try:
            protocol_file = _write_protocol_file(root)
            protocol = capture.load_protocol(protocol_file)
            future_origin = _iso(_utc_now() + timedelta(hours=5))
            slot = _synthetic_slot(future_origin, player_ids=("900001",))
            paths = capture.resolve_paths(capture_root=root)
            with self.assertRaises(capture.PretipCaptureError) as ctx:
                capture._publish_predictions(
                    paths=paths, protocol=protocol, slot_predictions=slot)
            self.assertIn("publication window", str(ctx.exception))
            self.assertFalse((paths["store"] / "forecast-records.jsonl").exists())
            self.assertFalse(paths["capture_manifest"].exists())
            # Live local clock override (--now) is rejected before any write;
            # --now is available only through the fixture clock path.
            live_now_args = _capture_args(
                root, future_origin, protocol_file,
                db=root / "missing.sqlite3", now="2026-12-30T20:01:00Z")
            with self.assertRaises(capture.PretipCaptureError) as now_ctx:
                capture.run_capture(live_now_args)
            self.assertIn("--fixture-clock", str(now_ctx.exception))
            # Draft protocol is refused under live rules on every capture path
            # (default root and alternate/scratch roots alike).
            draft_file = _write_protocol_file(
                root / "draft", status="draft")
            with self.assertRaises(capture.PretipCaptureError):
                capture.load_protocol(draft_file, require_frozen=True)
            args = _capture_args(
                capture.DEFAULT_CAPTURE_ROOT, ORIGIN_21Z, draft_file,
                allow_draft=True)
            live_paths = capture.resolve_paths(capture_root=capture.DEFAULT_CAPTURE_ROOT)
            with self.assertRaises(capture.PretipCaptureError):
                capture._enforce_frozen(args, live_paths, True)
            # On an alternate/scratch root live rules still apply: a draft
            # protocol with --allow-draft is refused unless fixture clock mode
            # is explicitly selected.
            scratch_paths = capture.resolve_paths(capture_root=root)
            with self.assertRaises(capture.PretipCaptureError):
                capture._enforce_frozen(args, scratch_paths, True)
            scratch_args = _capture_args(
                root, ORIGIN_21Z, draft_file, allow_draft=True)
            with self.assertRaises(capture.PretipCaptureError):
                capture._enforce_frozen(scratch_args, scratch_paths, True)
            # Explicit fixture clock mode is the only path that permits a draft
            # protocol (for diagnostic exercises; never release-eligible).
            fixture_args = _capture_args(
                root, ORIGIN_21Z, draft_file, allow_draft=True,
                fixture_clock=True)
            self.assertEqual(
                capture._enforce_frozen(fixture_args, scratch_paths, True)
                ["status"], "draft")
            fixture_mode_args = _capture_args(
                root, ORIGIN_21Z, draft_file, allow_draft=True,
                clock_mode="fixture")
            self.assertEqual(
                capture._enforce_frozen(fixture_mode_args, scratch_paths, True)
                ["status"], "draft")
            # Fixture clock mode may not target any live prospective capture
            # area (default root or successor roots under data/eval).
            for live_root in (
                    capture.DEFAULT_CAPTURE_ROOT,
                    ROOT / "data/eval/prospective-2027/capture-v2"):
                live_target_paths = capture.resolve_paths(
                    capture_root=live_root)
                with self.assertRaises(capture.PretipCaptureError) as live_fix_ctx:
                    capture._enforce_frozen(
                        fixture_args, live_target_paths, True)
                self.assertIn("live prospective capture area",
                              str(live_fix_ctx.exception))
            with self.assertRaises(capture.PretipCaptureError) as direct_ctx:
                capture._publish_predictions(
                    paths=live_paths, protocol=protocol, slot_predictions=slot,
                    actual_issue_utc="2026-12-30T20:01:00Z",
                    clock_mode="fixture")
            self.assertIn("live prospective capture area",
                          str(direct_ctx.exception))
            # --fixture-clock conflicts with an explicit live --clock-mode.
            conflict_args = _capture_args(
                root, ORIGIN_21Z, draft_file, fixture_clock=True,
                clock_mode="live")
            with self.assertRaises(capture.PretipCaptureError) as conflict_ctx:
                capture._resolve_clock_mode(conflict_args)
            self.assertIn("conflicts", str(conflict_ctx.exception))
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def _two_slot_state(self, root, protocol_file, *, crash_point="append"):
        """Publish slot A, then interrupt slot B at a selected publication step."""
        protocol = capture.load_protocol(protocol_file)
        now_dt = _utc_now()
        origin_a = _iso(now_dt - timedelta(minutes=4))
        origin_b = _iso(now_dt - timedelta(minutes=2))
        issue_a = _iso(now_dt - timedelta(minutes=3, seconds=30))
        commit_a = _iso(now_dt - timedelta(minutes=3, seconds=28))
        issue_b = _iso(now_dt - timedelta(minutes=1, seconds=30))
        commit_b = _iso(now_dt - timedelta(minutes=1, seconds=28))
        slot_a = _synthetic_slot(origin_a, game_id="0022600480")
        slot_b = _synthetic_slot(origin_b, game_id="0022600481")
        paths = capture.resolve_paths(capture_root=root)
        report_a = _publish_live(
            paths, protocol, slot_a, issue=issue_a, commit=commit_a)
        self.assertTrue(report_a["qualifiesForRelease"])
        self.assertEqual(report_a["actualIssueUtc"], issue_a)
        self.assertEqual(report_a["actualCommitUtc"], commit_a)
        manifest_after_a = capture._read_json(paths["capture_manifest"])
        entry_a = next(item for item in manifest_after_a["slots"]
                       if item["originSlot"] == slot_a["originSlot"])
        if crash_point == "append":
            patcher = mock.patch.object(
                capture, "_write_universe_slot",
                side_effect=RuntimeError("simulated crash before universe"))
        elif crash_point == "universe":
            patcher = mock.patch.object(
                capture, "_update_capture_manifest",
                side_effect=RuntimeError("simulated crash before manifest"))
        elif crash_point == "none":
            patcher = mock.patch.object(capture, "_write_universe_slot")
            patcher = None
        else:
            raise AssertionError(crash_point)
        if patcher is None:
            _publish_live(paths, protocol, slot_b,
                          issue=issue_b, commit=commit_b)
        else:
            with patcher:
                with self.assertRaises(RuntimeError):
                    _publish_live(paths, protocol, slot_b,
                                  issue=issue_b, commit=commit_b)
        return {
            "protocol": protocol,
            "paths": paths,
            "slot_a": slot_a,
            "slot_b": slot_b,
            "origin_a": origin_a,
            "origin_b": origin_b,
            "entry_a": entry_a,
            "issue_a": issue_a,
            "commit_a": commit_a,
            "issue_b": issue_b,
            "commit_b": commit_b,
        }

    def test_resume_recovers_second_slot_after_append_before_universe(self):
        root = Path(tempfile.mkdtemp(prefix="pretip-resume-append-"))
        try:
            protocol_file = _write_protocol_file(root)
            state = self._two_slot_state(
                root, protocol_file, crash_point="append")
            paths = state["paths"]
            slot_b = state["slot_b"]
            records_path = paths["store"] / "forecast-records.jsonl"
            records_before = records_path.read_bytes()
            records_b_sel = [
                record for record in pc.read_forecast_records(paths["store"])
                if record["case"]["originSlot"] == slot_b["originSlot"]]
            self.assertEqual(len(records_b_sel), 6)
            manifest_before = capture._read_json(paths["capture_manifest"])
            self.assertEqual(
                [slot["originSlot"] for slot in manifest_before["slots"]],
                [state["slot_a"]["originSlot"]])
            universe_before = capture._read_jsonl(paths["universe"])
            self.assertEqual(
                {row["originSlot"] for row in universe_before},
                {state["slot_a"]["originSlot"]})
            staging_b = capture._staging_path(paths, slot_b["originSlot"])
            self.assertTrue(staging_b.exists())
            staging_payload_before = json.loads(
                gzip.decompress(staging_b.read_bytes()).decode("utf-8"))
            # Interruption happened AFTER the atomic append and post-append
            # commit measurement: the pre-recovery staging already carries the
            # original issue and post-append commit evidence.
            self.assertIn("publication", staging_payload_before)
            self.assertEqual(staging_payload_before["actualIssueUtc"],
                             state["issue_b"])
            self.assertEqual(
                staging_payload_before["publication"]["actualCommitUtc"],
                state["commit_b"])
            self.assertEqual(
                staging_payload_before["publication"]["committedAtUtc"],
                state["commit_b"])
            self.assertEqual(staging_payload_before["clockMode"], "live")
            self.assertEqual(records_b_sel[0]["actualIssueUtc"],
                             state["issue_b"])
            self.assertNotEqual(state["issue_b"], state["commit_b"])
            # Check-only must report the recoverable gap without writing.
            args = _resume_args(
                root, state["origin_b"], protocol_file, check_only=True)
            snapshot_before = capture._file_snapshot(
                paths, {
                    "records": records_path,
                    "universe": paths["universe"],
                    "captureManifest": paths["capture_manifest"],
                    "staging": staging_b,
                })
            check = capture.run_resume(args)
            self.assertEqual(check["action"], "check_only")
            self.assertFalse(check["ok"])
            self.assertTrue(check["recoverable"])
            self.assertIn("universe:missing", check["missing"])
            self.assertIn("captureManifest.slot", check["missing"])
            self.assertEqual(capture._file_snapshot(
                paths, {
                    "records": records_path,
                    "universe": paths["universe"],
                    "captureManifest": paths["capture_manifest"],
                    "staging": staging_b,
                }), snapshot_before)
            # Resume recovers B's universe rows and manifest entry, keeps A,
            # and never rewrites the forecast record bytes.
            report = capture.run_resume(_resume_args(
                root, state["origin_b"], protocol_file))
            self.assertEqual(report["action"], "metadata_recovered")
            self.assertTrue(report["ok"])
            self.assertTrue(report["universeRecovered"])
            self.assertTrue(report["recoveredMetadata"])
            self.assertEqual(records_path.read_bytes(), records_before)
            self.assertIn("recoveredAtUtc", report["recovery"])
            self.assertEqual(report["recovery"]["evidence"], "valid_staging")
            self.assertEqual(report["originalPublication"]["actualIssueUtc"],
                             records_b_sel[0]["actualIssueUtc"])
            self.assertEqual(report["originalPublication"]["actualCommitUtc"],
                             state["commit_b"])
            self.assertEqual(report["originalPublication"]["publishedAtUtc"],
                             state["commit_b"])
            self.assertTrue(
                report["originalPublication"]["qualifiesForRelease"])
            self.assertEqual(report["recovery"]["originalPublishedAtUtc"],
                             state["commit_b"])
            self.assertEqual(report["recovery"]["actualCommitUtc"],
                             state["commit_b"])
            self.assertTrue(report["recovery"]["commitEvidencePresent"])
            self.assertEqual(report["recovery"]["originalIssueUtc"],
                             state["issue_b"])
            manifest_after = capture._read_json(paths["capture_manifest"])
            self.assertEqual(
                {slot["originSlot"] for slot in manifest_after["slots"]},
                {state["slot_a"]["originSlot"], slot_b["originSlot"]})
            entry_a_after = next(
                slot for slot in manifest_after["slots"]
                if slot["originSlot"] == state["slot_a"]["originSlot"])
            self.assertEqual(entry_a_after, state["entry_a"])
            entry_b = next(
                slot for slot in manifest_after["slots"]
                if slot["originSlot"] == slot_b["originSlot"])
            self.assertEqual(entry_b["actualIssueUtc"],
                             records_b_sel[0]["actualIssueUtc"])
            self.assertEqual(entry_b["actualCommitUtc"], state["commit_b"])
            self.assertEqual(entry_b["publishedAtUtc"], state["commit_b"])
            self.assertEqual(entry_b["publication"]["actualCommitUtc"],
                             state["commit_b"])
            self.assertEqual(entry_b["publication"]["committedAtUtc"],
                             state["commit_b"])
            self.assertEqual(entry_b["timing"]["actualCommitUtc"],
                             state["commit_b"])
            self.assertEqual(entry_b["timing"]["actualIssueUtc"],
                             state["issue_b"])
            self.assertEqual(entry_b["timing"]["commitSource"],
                             "post_append_wall_clock")
            self.assertTrue(entry_b["timing"]["qualifiesForRelease"])
            self.assertFalse(entry_b["diagnostic"])
            self.assertEqual(entry_b["clockMode"], "live")
            self.assertEqual(
                entry_b["publication"]["wallClockUtc"],
                records_b_sel[0]["actualIssueUtc"])
            self.assertEqual(
                entry_b["recovery"]["originalIssueUtc"],
                records_b_sel[0]["actualIssueUtc"])
            self.assertIn("recoveredAtUtc", entry_b["recovery"])
            universe_after = capture._read_jsonl(paths["universe"])
            self.assertEqual(
                {row["originSlot"] for row in universe_after},
                {state["slot_a"]["originSlot"], slot_b["originSlot"]})
            self.assertEqual(
                entry_b["universeRowsSha256"],
                capture._slot_rows_sha([
                    row for row in universe_after
                    if row["originSlot"] == slot_b["originSlot"]]))
            # The second successful resume is read-only.
            snapshot = capture._file_snapshot(
                paths, {
                    "records": records_path,
                    "universe": paths["universe"],
                    "captureManifest": paths["capture_manifest"],
                    "staging": staging_b,
                })
            replay = capture.run_resume(_resume_args(
                root, state["origin_b"], protocol_file))
            self.assertEqual(replay["action"], "replayed")
            self.assertEqual(replay["appended"], 0)
            self.assertEqual(replay["recordCount"], 6)
            self.assertEqual(
                replay["originalPublication"]["actualIssueUtc"],
                state["issue_b"])
            self.assertEqual(
                replay["originalPublication"]["actualCommitUtc"],
                state["commit_b"])
            self.assertTrue(
                replay["originalPublication"]["qualifiesForRelease"])
            self.assertEqual(capture._file_snapshot(
                paths, {
                    "records": records_path,
                    "universe": paths["universe"],
                    "captureManifest": paths["capture_manifest"],
                    "staging": staging_b,
                }), snapshot)
            self.assertEqual(records_path.read_bytes(), records_before)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_resume_recovers_after_universe_write_before_manifest(self):
        root = Path(tempfile.mkdtemp(prefix="pretip-resume-universe-"))
        try:
            protocol_file = _write_protocol_file(root)
            state = self._two_slot_state(
                root, protocol_file, crash_point="universe")
            paths = state["paths"]
            slot_b = state["slot_b"]
            records_path = paths["store"] / "forecast-records.jsonl"
            records_before = records_path.read_bytes()
            universe_rows = capture._read_jsonl(paths["universe"])
            self.assertEqual(
                {row["originSlot"] for row in universe_rows},
                {state["slot_a"]["originSlot"], slot_b["originSlot"]})
            manifest_before = capture._read_json(paths["capture_manifest"])
            self.assertEqual(
                {slot["originSlot"] for slot in manifest_before["slots"]},
                {state["slot_a"]["originSlot"]})
            report = capture.run_resume(_resume_args(
                root, state["origin_b"], protocol_file))
            self.assertEqual(report["action"], "metadata_recovered")
            self.assertFalse(report["universeRecovered"])
            self.assertEqual(records_path.read_bytes(), records_before)
            self.assertEqual(report["originalPublication"]["actualIssueUtc"],
                             state["issue_b"])
            self.assertEqual(report["originalPublication"]["actualCommitUtc"],
                             state["commit_b"])
            manifest_after = capture._read_json(paths["capture_manifest"])
            self.assertEqual(
                {slot["originSlot"] for slot in manifest_after["slots"]},
                {state["slot_a"]["originSlot"], slot_b["originSlot"]})
            entry_b = next(slot for slot in manifest_after["slots"]
                           if slot["originSlot"] == slot_b["originSlot"])
            self.assertEqual(entry_b["actualCommitUtc"], state["commit_b"])
            self.assertEqual(entry_b["publication"]["actualCommitUtc"],
                             state["commit_b"])
            replay = capture.run_resume(_resume_args(
                root, state["origin_b"], protocol_file))
            self.assertEqual(replay["action"], "replayed")
            self.assertEqual(replay["originalPublication"]["actualIssueUtc"],
                             state["issue_b"])
            self.assertEqual(replay["originalPublication"]["actualCommitUtc"],
                             state["commit_b"])
            self.assertTrue(
                replay["originalPublication"]["qualifiesForRelease"])
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_resume_missing_and_conflicting_staging_states(self):
        # Missing staging: recover missing metadata from immutable records.
        root = Path(tempfile.mkdtemp(prefix="pretip-resume-missing-staging-"))
        try:
            protocol_file = _write_protocol_file(root)
            state = self._two_slot_state(
                root, protocol_file, crash_point="append")
            paths = state["paths"]
            slot_b = state["slot_b"]
            records_path = paths["store"] / "forecast-records.jsonl"
            records_before = records_path.read_bytes()
            capture._staging_path(paths, slot_b["originSlot"]).unlink()
            report = capture.run_resume(_resume_args(
                root, state["origin_b"], protocol_file))
            self.assertEqual(report["action"], "metadata_recovered")
            self.assertEqual(report["recovery"]["evidence"], "stored_records")
            self.assertEqual(records_path.read_bytes(), records_before)
            # No commit evidence survives when both staging and the manifest
            # slot are gone: recovery preserves the original issue but does
            # NOT fabricate a commit from the issue time, so the recovered
            # slot is not release-eligible.
            self.assertIsNone(report["originalPublication"]["actualCommitUtc"])
            self.assertFalse(report["recovery"]["commitEvidencePresent"])
            self.assertEqual(report["recovery"]["commitEvidence"],
                             "commit_evidence_missing")
            self.assertFalse(
                report["originalPublication"]["qualifiesForRelease"])
            self.assertIn(slot_b["originSlot"], {
                slot["originSlot"] for slot in
                capture._read_json(paths["capture_manifest"])["slots"]})
            entry_b = next(slot for slot in capture._read_json(
                paths["capture_manifest"])["slots"]
                if slot["originSlot"] == slot_b["originSlot"])
            self.assertIsNone(entry_b["actualCommitUtc"])
            self.assertIsNone(entry_b["publishedAtUtc"])
            self.assertFalse(entry_b["timing"]["commitEvidencePresent"])
            self.assertFalse(entry_b["timing"]["qualifiesForRelease"])
            replay = capture.run_resume(_resume_args(
                root, state["origin_b"], protocol_file))
            self.assertEqual(replay["action"], "replayed")
            self.assertIsNone(replay["originalPublication"]["actualCommitUtc"])
            self.assertEqual(records_path.read_bytes(), records_before)
        finally:
            shutil.rmtree(root, ignore_errors=True)
        # Conflicting staging identity is reported without any writes.
        root2 = Path(tempfile.mkdtemp(prefix="pretip-resume-conflict-staging-"))
        try:
            protocol_file = _write_protocol_file(root2)
            state = self._two_slot_state(
                root2, protocol_file, crash_point="append")
            paths = state["paths"]
            slot_b = state["slot_b"]
            staging_path = capture._staging_path(paths, slot_b["originSlot"])
            payload = json.loads(gzip.decompress(
                staging_path.read_bytes()).decode("utf-8"))
            payload["storage"]["storeManifestSha256"] = "f" * 64
            staging_path.write_bytes(gzip.compress(
                (json.dumps(payload, sort_keys=True, separators=(",", ":"))
                 + "\n").encode("utf-8"), mtime=0))
            snapshot = capture._file_snapshot(paths, {
                "records": paths["store"] / "forecast-records.jsonl",
                "universe": paths["universe"],
                "captureManifest": paths["capture_manifest"],
                "staging": staging_path,
            })
            report = capture.run_resume(_resume_args(
                root2, state["origin_b"], protocol_file))
            self.assertEqual(report["action"], "metadata_conflict")
            self.assertFalse(report["ok"])
            self.assertTrue(report["conflicts"])
            self.assertEqual(capture._file_snapshot(paths, {
                "records": paths["store"] / "forecast-records.jsonl",
                "universe": paths["universe"],
                "captureManifest": paths["capture_manifest"],
                "staging": staging_path,
            }), snapshot)
        finally:
            shutil.rmtree(root2, ignore_errors=True)
        # Conflicting staged predictions are rejected by the duplicate check.
        root3 = Path(tempfile.mkdtemp(prefix="pretip-resume-conflict-pred-"))
        try:
            protocol_file = _write_protocol_file(root3)
            state = self._two_slot_state(
                root3, protocol_file, crash_point="append")
            paths = state["paths"]
            slot_b = state["slot_b"]
            staging_path = capture._staging_path(paths, slot_b["originSlot"])
            payload = json.loads(gzip.decompress(
                staging_path.read_bytes()).decode("utf-8"))
            predictions = payload["slotPredictions"]["predictions"]
            arm_map = predictions[serving.BASELINE_ARM]
            first_key = sorted(arm_map)[0]
            if arm_map[first_key].get("result"):
                arm_map[first_key]["result"]["fpts"][0] = round(
                    arm_map[first_key]["result"]["fpts"][0] + 5.0, 6)
            else:
                arm_map[first_key]["status"] = "issued"
            staging_path.write_bytes(gzip.compress(
                (json.dumps(payload, sort_keys=True, separators=(",", ":"))
                 + "\n").encode("utf-8"), mtime=0))
            records_before = (paths["store"] / "forecast-records.jsonl").read_bytes()
            with self.assertRaises(pc.ConflictingDuplicateError):
                capture.run_resume(_resume_args(
                    root3, state["origin_b"], protocol_file))
            self.assertEqual(
                (paths["store"] / "forecast-records.jsonl").read_bytes(),
                records_before)
        finally:
            shutil.rmtree(root3, ignore_errors=True)

    def test_manifest_with_incomplete_universe_recovers_or_reports_conflict(self):
        root = Path(tempfile.mkdtemp(prefix="pretip-resume-incomplete-universe-"))
        try:
            protocol_file = _write_protocol_file(root)
            state = self._two_slot_state(root, protocol_file, crash_point="none")
            paths = state["paths"]
            slot_b = state["slot_b"]
            records_before = (
                paths["store"] / "forecast-records.jsonl").read_bytes()
            universe_rows = capture._read_jsonl(paths["universe"])
            only_a = [row for row in universe_rows
                      if row["originSlot"] == state["slot_a"]["originSlot"]]
            capture._write_jsonl_atomic(paths["universe"], only_a)
            report = capture.run_resume(_resume_args(
                root, state["origin_b"], protocol_file))
            self.assertEqual(report["action"], "metadata_recovered")
            self.assertTrue(report["universeRecovered"])
            self.assertEqual(
                (paths["store"] / "forecast-records.jsonl").read_bytes(),
                records_before)
            recovered_universe = capture._read_jsonl(paths["universe"])
            self.assertEqual(
                {row["originSlot"] for row in recovered_universe},
                {state["slot_a"]["originSlot"], slot_b["originSlot"]})
            self.assertEqual(capture.run_resume(_resume_args(
                root, state["origin_b"], protocol_file))["action"], "replayed")
            # The manifest still lists B but staging is gone and the universe
            # lacks B: the recorded universe hash cannot be reproduced from
            # stored record cases, so recovery must report a conflict.
            capture._write_jsonl_atomic(paths["universe"], only_a)
            capture._staging_path(paths, slot_b["originSlot"]).unlink()
            snapshot = capture._file_snapshot(paths, {
                "records": paths["store"] / "forecast-records.jsonl",
                "universe": paths["universe"],
                "captureManifest": paths["capture_manifest"],
            })
            conflict = capture.run_resume(_resume_args(
                root, state["origin_b"], protocol_file))
            self.assertEqual(conflict["action"], "metadata_conflict")
            self.assertFalse(conflict["ok"])
            self.assertTrue(any(
                "universe" in item or "universeRowsSha256" in item
                for item in conflict["conflicts"]))
            self.assertEqual(capture._file_snapshot(paths, {
                "records": paths["store"] / "forecast-records.jsonl",
                "universe": paths["universe"],
                "captureManifest": paths["capture_manifest"],
            }), snapshot)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_recovered_and_unrecoverable_slots_flow_through_grader(self):
        root = Path(tempfile.mkdtemp(prefix="pretip-resume-grade-"))
        try:
            protocol_path, frozen, protocol_sha = \
                grade_support._frozen_protocol_file(root / "protocol")
            state = self._two_slot_state(
                root, protocol_path, crash_point="append")
            paths = state["paths"]
            slot_b = state["slot_b"]
            captured = capture.run_resume(_resume_args(
                root, state["origin_b"], protocol_path,
                require_frozen=True))
            self.assertEqual(captured["action"], "metadata_recovered")
            capture_inputs = grader.load_capture_inputs(
                paths["store"], universe_path=paths["universe"],
                capture_manifest_path=paths["capture_manifest"])
            label_specs = []
            for case in capture_inputs["cases"]:
                label_specs.append({
                    "player": case["playerId"],
                    "game": case["gameId"],
                    "tipoff": case["scheduledTipoffUtc"],
                    "target": case["targetDate"],
                    "box": grade_support.NORMAL_BOX,
                    "minutes": 24.0,
                })
            labels_dir = grade_support._build_labels(
                root / "labels", label_specs)
            label_package = grader.load_final_package(labels_dir)
            scorecard = grader.run_grade(
                protocol=frozen, capture_inputs=capture_inputs,
                label_package=label_package,
                protocol_sha256=protocol_sha)
            self.assertEqual(
                scorecard["inputs"]["protocolCheck"]["issues"], [])
            self.assertEqual(scorecard["matched"]["explicitPairs"], 4)
            self.assertEqual(
                scorecard["matched"]["releaseEligiblePairs"], 4)
            self.assertTrue(scorecard["releaseEligibility"]["slots"][
                slot_b["originSlot"]]["eligible"])
            # Make B unrecoverable (manifest still lists it, universe lacks
            # its rows, staging is gone). Resume reports conflict and the
            # grader no longer counts the inconsistent slot.
            rows = capture._read_jsonl(paths["universe"])
            only_a = [row for row in rows
                      if row["originSlot"] == state["slot_a"]["originSlot"]]
            capture._write_jsonl_atomic(paths["universe"], only_a)
            capture._staging_path(paths, slot_b["originSlot"]).unlink()
            conflict = capture.run_resume(_resume_args(
                root, state["origin_b"], protocol_path,
                require_frozen=True))
            self.assertEqual(conflict["action"], "metadata_conflict")
            self.assertFalse(conflict["ok"])
            broken_inputs = grader.load_capture_inputs(
                paths["store"], universe_path=paths["universe"],
                capture_manifest_path=paths["capture_manifest"])
            broken_scorecard = grader.run_grade(
                protocol=frozen, capture_inputs=broken_inputs,
                label_package=label_package,
                protocol_sha256=protocol_sha)
            self.assertTrue(broken_scorecard["releaseEligibility"][
                "globalReasons"])
            self.assertEqual(
                broken_scorecard["matched"]["releaseEligiblePairs"], 0)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_fixture_contract_roundtrip_and_scenario_hints(self):
        root = Path(tempfile.mkdtemp(prefix="pretip-fixture-"))
        try:
            manifest = capture.build_capture_fixture(root, overwrite=True)
            store = root / "store"
            package = pc.load_forecast_package(store)
            self.assertEqual(len(package["records"]), 15)
            summary = pc.validate_store(store)
            self.assertEqual(summary["statusCounts"],
                             {"abstained": 1, "fallback": 1, "issued": 11,
                              "official_status_zero": 2})
            self.assertEqual(summary["armCounts"],
                             {"recent_workload": 7, "released_baseline": 8})
            self.assertEqual(manifest["counts"]["universeRows"], 8)
            self.assertEqual(manifest["counts"]["recordCount"], 15)
            records = package["records"]
            by_player = {}
            for record in records:
                by_player.setdefault(record["case"]["playerId"], {})[record["arm"]] = record
                self.assertEqual(record["provenance"]["kind"], "fixture")
                self.assertFalse(record["diagnostic"])
            # normal pair
            for arm in serving.ARMS:
                self.assertEqual(by_player["900001"][arm]["status"], "issued")
            # official zero for both arms
            for arm in serving.ARMS:
                zero = by_player["900002"][arm]
                self.assertEqual(zero["status"], "official_status_zero")
                self.assertEqual(zero["reason"], pc.REASON_OFFICIAL_ZERO)
                self.assertEqual(zero["result"]["minutes"], [0.0] * 320)
                self.assertEqual(zero["result"]["fpts"], [0.0] * 320)
            # baseline abstention, candidate-only issuance
            self.assertEqual(
                by_player["900003"]["released_baseline"]["status"], "abstained")
            self.assertEqual(
                by_player["900003"]["released_baseline"]["reason"],
                pc.REASON_ABSTAINED_NO_HISTORY)
            self.assertNotIn("result", by_player["900003"]["released_baseline"])
            self.assertEqual(
                by_player["900003"]["recent_workload"]["status"], "issued")
            # fallback metadata + pending label hint
            fb = by_player["900004"]["released_baseline"]
            self.assertEqual(fb["status"], "fallback")
            self.assertEqual(fb["fallback"]["reason"],
                             "DISCIPLINE_PARTIALLY_VERIFIED")
            # missing label hint; both arms issued
            self.assertEqual(
                {arm: by_player["900005"][arm]["status"] for arm in serving.ARMS},
                {"released_baseline": "issued", "recent_workload": "issued"})
            # late issuance flagged
            for arm in serving.ARMS:
                self.assertIs(by_player["900006"][arm].get("lateIssuance"), True)
            # revised tipoff hint: record keeps origin-known tipoff
            for arm in serving.ARMS:
                self.assertEqual(by_player["900007"][arm]["verifiedTipoffUtc"],
                                 "2026-12-31T20:00:00Z")
            # missing candidate row
            self.assertNotIn("recent_workload", by_player["900008"])
            self.assertEqual(by_player["900008"]["released_baseline"]["status"],
                             "issued")
            # universe has all 8 cases including the missing-candidate one
            universe = capture._read_jsonl(root / "universe.jsonl")
            self.assertEqual(len(universe), 8)
            self.assertIn("900008", {row["playerId"] for row in universe})
            capture_manifest = capture._read_json(
                root / "capture-manifest.json")
            self.assertEqual(len(capture_manifest["slots"]), 1)
            slot = capture_manifest["slots"][0]
            self.assertEqual(slot["eligibleCaseCount"], 8)
            self.assertEqual(slot["actualIssueUtc"], "2026-12-30T20:01:12Z")
            # fixture-manifest hashes match the artifacts on disk
            hints = capture._read_json(root / "fixture-manifest.json")
            self.assertEqual(hints["hashes"]["manifestSha256"],
                             package["manifestSha256"])
            self.assertEqual(hints["hashes"]["recordsSha256"],
                             package["recordsSha256"])
            self.assertEqual(hints["hashes"]["universeSha256"],
                             pc.sha256_file(root / "universe.jsonl"))
            self.assertEqual(hints["hashes"]["captureManifestSha256"],
                             pc.sha256_file(root / "capture-manifest.json"))
            self.assertIn("pending", {
                case["labelHint"]["outcomeState"]
                for case in hints["cases"] if case["playerId"] == "900004"})
            self.assertIn("missing", {
                case["labelHint"]["outcomeState"]
                for case in hints["cases"] if case["playerId"] == "900005"})
            self.assertTrue((root / "README.md").exists())
        finally:
            shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Fix 1: live publication clock, freeze boundary and commit evidence
# ---------------------------------------------------------------------------


class LivePublicationClockTests(unittest.TestCase):
    """Focused Fix 1 exercises using synthetic slots and temporary roots."""

    ORIGIN = "2026-12-30T20:00:00Z"
    TIPOFF = "2026-12-31T20:00:00Z"
    GAME = "0022600480"
    PLAYER = "900001"
    V1_MANIFEST_SHA256 = (
        "d053b38f51c16287b3077761f2e32e4a4443d61bd2d72d6214c5699d3956e81b")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="pretip-clock-")
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _frozen(self, name, *, now="2026-12-30T19:00:00Z"):
        return grade_support._frozen_protocol_file(
            self.root / name / "protocol", now=now)

    def _store(self, name, *, origin=None, tipoff=None,
               player_ids=None, game_id=None):
        root = self.root / name / "capture"
        paths = capture.resolve_paths(capture_root=root)
        slot = _synthetic_slot(
            origin or self.ORIGIN, tipoff=tipoff or self.TIPOFF,
            player_ids=player_ids or (self.PLAYER,),
            game_id=game_id or self.GAME)
        return root, paths, slot

    def _grade(self, name, paths, *, frozen, protocol_sha, tipoff=None,
               player_ids=None):
        return _grade_synthetic_package(
            self.root / name / "grade", paths, frozen=frozen,
            protocol_sha=protocol_sha,
            player_ids=player_ids or (self.PLAYER,), game_id=self.GAME,
            tipoff=tipoff or self.TIPOFF)

    def test_normal_live_h24_issue_and_post_append_commit_evidence(self):
        protocol_path, frozen, protocol_sha = self._frozen("normal")
        protocol = capture.load_protocol(protocol_path)
        self.assertEqual(protocol["status"], "frozen")
        self.assertEqual(protocol["frozenAtUtc"], "2026-12-30T19:00:00Z")
        _, paths, slot = self._store("normal")
        issue = "2026-12-30T20:01:00Z"
        commit = "2026-12-30T20:01:02Z"
        events: list[str] = []
        real_append = pc.append_forecast_records

        def fake_clock():
            events.append("clock")
            return [issue, commit][
                len([item for item in events if item == "clock"]) - 1]

        def recording_append(*args, **kwargs):
            events.append("append")
            return real_append(*args, **kwargs)

        with mock.patch.object(capture, "_wall_clock_now",
                               side_effect=fake_clock), \
                mock.patch.object(pc, "append_forecast_records",
                                  side_effect=recording_append):
            report = capture._publish_predictions(
                paths=paths, protocol=protocol, slot_predictions=slot)
        # Evidence order: pre-write issue clock -> atomic append -> post-append
        # commit clock.
        self.assertEqual(events, ["clock", "append", "clock"])
        self.assertEqual(report["action"], "published")
        self.assertEqual(report["actualIssueUtc"], issue)
        self.assertEqual(report["actualCommitUtc"], commit)
        self.assertEqual(report["publishedAtUtc"], commit)
        self.assertNotEqual(report["actualIssueUtc"], report["actualCommitUtc"])
        self.assertEqual(report["commitSource"], "post_append_wall_clock")
        self.assertEqual(report["clockMode"], "live")
        self.assertFalse(report["diagnostic"])
        self.assertFalse(report["auditedTimingOverride"])
        self.assertTrue(report["qualifiesForRelease"])
        self.assertTrue(report["withinPublicationWindow"])
        self.assertFalse(report["lateIssuance"])
        self.assertEqual(report["timing"]["violations"], [])
        self.assertEqual(report["timing"]["issueWithinWindow"], True)
        self.assertEqual(report["timing"]["commitWithinWindow"], True)
        self.assertEqual(report["timing"]["bothBeforeTipoff"], True)
        entry = capture._read_json(paths["capture_manifest"])["slots"][0]
        self.assertEqual(entry["actualIssueUtc"], issue)
        self.assertEqual(entry["actualCommitUtc"], commit)
        self.assertEqual(entry["publishedAtUtc"], commit)
        self.assertEqual(entry["publication"]["wallClockUtc"], issue)
        self.assertEqual(entry["publication"]["actualCommitUtc"], commit)
        self.assertEqual(entry["publication"]["committedAtUtc"], commit)
        self.assertEqual(entry["publication"]["actualIssueUtc"], issue)
        self.assertEqual(entry["timing"]["actualIssueUtc"], issue)
        self.assertEqual(entry["timing"]["actualCommitUtc"], commit)
        self.assertEqual(entry["timing"]["commitSource"],
                         "post_append_wall_clock")
        self.assertEqual(entry["timing"]["issueSource"], "pre_write_wall_clock")
        self.assertEqual(entry["timing"]["clockMode"], "live")
        self.assertTrue(entry["timing"]["qualifiesForRelease"])
        self.assertTrue(entry["publication"]["bothWithinWindow"])
        self.assertTrue(entry["publication"]["bothBeforeTipoff"])
        self.assertFalse(entry["diagnostic"])
        self.assertEqual(entry["clockMode"], "live")
        self.assertFalse(entry["auditedTimingOverride"])
        records = pc.read_forecast_records(paths["store"])
        self.assertEqual(len(records), 2)
        for record in records:
            self.assertEqual(record["actualIssueUtc"], issue)
            self.assertFalse(record["diagnostic"])
            self.assertEqual(record["provenance"]["kind"], "serving")
            timing = record["provenance"]["timing"]
            self.assertEqual(timing["actualIssueUtc"], issue)
            self.assertEqual(timing["clockMode"], "live")
            self.assertEqual(timing["issueSource"], "pre_write_wall_clock")
            self.assertEqual(timing["commitEvidence"],
                             "capture-manifest.slot.actualCommitUtc")
            # Immutable records never carry pre-append commit evidence.
            for key in ("actualCommitUtc", "commitUtc", "committedAtUtc"):
                self.assertNotIn(key, record)
                self.assertNotIn(
                    key,
                    record["provenance"]["consumedEvidence"]["publication"])
                self.assertNotIn(key, timing)
        scorecard = self._grade(
            "normal", paths, frozen=frozen, protocol_sha=protocol_sha)
        self.assertTrue(
            scorecard["inputs"]["protocolCheck"]["consistent"])
        self.assertEqual(scorecard["matched"]["explicitPairs"], 1)
        self.assertEqual(scorecard["matched"]["releaseEligiblePairs"], 1)
        self.assertTrue(scorecard["releaseEligibility"]["packageEligible"])
        slot_release = scorecard["releaseEligibility"]["slots"][
            slot["originSlot"]]
        self.assertTrue(slot_release["eligible"], slot_release["reasons"])
        self.assertEqual(scorecard["releaseEligibility"]["denied"], {})

    def test_forged_clock_rejected_live_and_fixture_output_is_diagnostic(self):
        protocol_path, frozen, protocol_sha = self._frozen("forged")
        protocol = capture.load_protocol(protocol_path)
        root, paths, slot = self._store("forged")
        # 1. Explicit issue override on the live path is refused before any
        # write: --now/explicit clock is fixture-clock-only.
        with self.assertRaises(capture.PretipCaptureError) as ctx:
            capture._publish_predictions(
                paths=paths, protocol=protocol, slot_predictions=slot,
                actual_issue_utc="2026-12-30T20:01:00Z")
        self.assertIn("fixture clock", str(ctx.exception))
        self.assertFalse((paths["store"] / "forecast-records.jsonl").exists())
        self.assertFalse(paths["capture_manifest"].exists())
        self.assertFalse(
            capture._staging_path(paths, slot["originSlot"]).exists())
        cli_args = _capture_args(
            root, self.ORIGIN, protocol_path,
            db=self.root / "missing.sqlite3", now="2026-12-30T20:01:00Z")
        with self.assertRaises(capture.PretipCaptureError) as cli_ctx:
            capture.run_capture(cli_args)
        self.assertIn("--fixture-clock", str(cli_ctx.exception))
        # 2. Fixture clock path: issue after freeze (20:15Z), inside the
        # window -> publishes, but every record and the slot are diagnostic
        # and the grader yields zero release-eligible pairs.
        froot, fpaths, fslot = self._store("fixture")
        fixture_protocol_path, fixture_frozen, fixture_sha = self._frozen(
            "fixture", now="2026-12-30T20:15:00Z")
        fixture_protocol = capture.load_protocol(fixture_protocol_path)
        report = capture._publish_predictions(
            paths=fpaths, protocol=fixture_protocol,
            slot_predictions=fslot,
            actual_issue_utc="2026-12-30T20:20:00Z",
            fixture_commit_utc="2026-12-30T20:20:01Z", clock_mode="fixture")
        self.assertEqual(report["action"], "published")
        self.assertEqual(report["clockMode"], "fixture")
        self.assertTrue(report["diagnostic"])
        self.assertFalse(report["auditedTimingOverride"])
        self.assertFalse(report["qualifiesForRelease"])
        self.assertEqual(report["timing"]["violations"], [])
        self.assertIn("fixture_clock", report["releaseTiming"]["reasons"])
        self.assertIn("diagnostic_capture",
                      report["releaseTiming"]["reasons"])
        self.assertEqual(report["actualIssueUtc"], "2026-12-30T20:20:00Z")
        self.assertEqual(report["actualCommitUtc"], "2026-12-30T20:20:01Z")
        entry = capture._read_json(fpaths["capture_manifest"])["slots"][0]
        self.assertTrue(entry["diagnostic"])
        self.assertEqual(entry["clockMode"], "fixture")
        self.assertEqual(entry["actualIssueUtc"], "2026-12-30T20:20:00Z")
        self.assertEqual(entry["actualCommitUtc"], "2026-12-30T20:20:01Z")
        self.assertEqual(entry["publishedAtUtc"], "2026-12-30T20:20:01Z")
        self.assertTrue(entry["publication"]["bothWithinWindow"])
        self.assertFalse(entry["publication"]["qualifiesForRelease"])
        self.assertTrue(entry["publication"]["diagnostic"])
        self.assertFalse(entry["timing"]["qualifiesForRelease"])
        self.assertEqual(entry["timing"]["clockMode"], "fixture")
        records = pc.read_forecast_records(fpaths["store"])
        self.assertEqual(len(records), 2)
        for record in records:
            self.assertTrue(record["diagnostic"])
            self.assertEqual(record["provenance"]["kind"],
                             "retrospective_diagnostic")
            self.assertEqual(record["provenance"]["timing"]["clockMode"],
                             "fixture")
            self.assertEqual(record["actualIssueUtc"],
                             "2026-12-30T20:20:00Z")
            self.assertEqual(pc.validate_forecast_record(record), [])
        scorecard = self._grade(
            "fixture", fpaths, frozen=fixture_frozen,
            protocol_sha=fixture_sha)
        self.assertEqual(scorecard["matched"]["explicitPairs"], 0)
        self.assertEqual(scorecard["matched"]["releaseEligiblePairs"], 0)
        denied = _denied_reasons(scorecard)
        self.assertTrue(
            any("diagnostic_provenance" in item for item in denied), denied)

    def test_issue_at_or_before_freeze_rejected_and_store_unchanged(self):
        protocol_path, frozen, protocol_sha = self._frozen(
            "freeze", now="2026-12-30T20:15:00Z")
        protocol = capture.load_protocol(protocol_path)
        paths = capture.resolve_paths(
            capture_root=self.root / "freeze" / "capture")
        # A valid normal publication under the same frozen protocol first
        # (origin 20:30Z, issue 20:20Z > freeze 20:15Z, inside window).
        slot_a = _synthetic_slot(
            "2026-12-30T20:30:00Z", tipoff="2026-12-31T20:30:00Z",
            player_ids=(self.PLAYER,), game_id=self.GAME)
        report_a = _publish_live(
            paths, protocol, slot_a, issue="2026-12-30T20:20:00Z",
            commit="2026-12-30T20:20:02Z")
        self.assertTrue(report_a["qualifiesForRelease"])
        slot_b = _synthetic_slot(
            self.ORIGIN, tipoff=self.TIPOFF,
            player_ids=(self.PLAYER,), game_id=self.GAME)
        watched = {
            "records": paths["store"] / "forecast-records.jsonl",
            "storeManifest": paths["store"] / "manifest.json",
            "appendLog": paths["store"] / "append-log.jsonl",
            "universe": paths["universe"],
            "captureManifest": paths["capture_manifest"],
            "stagingA": capture._staging_path(paths, slot_a["originSlot"]),
        }
        snapshot = capture._file_snapshot(paths, watched)
        # Issue before freeze, issue equal to freeze, and the same with the
        # audited override (the freeze boundary is never overridable).
        for issue, extra in (
                ("2026-12-30T20:01:00Z", {}),
                ("2026-12-30T20:15:00Z", {}),
                ("2026-12-30T20:15:00Z", {"allow_outside_window": True})):
            with self.assertRaises(capture.PretipCaptureError) as ctx:
                _publish_live(paths, protocol, slot_b, issue=issue,
                              commit="2026-12-30T20:15:02Z", **extra)
            self.assertIn("frozenAtUtc=2026-12-30T20:15:00Z",
                          str(ctx.exception))
            self.assertIn("refusing", str(ctx.exception))
            self.assertEqual(capture._file_snapshot(paths, watched), snapshot)
            self.assertFalse(
                capture._staging_path(paths, slot_b["originSlot"]).exists())
        # The forged fixture-clock reproduction (--fixture-clock --now 20:01Z
        # against freeze 20:15Z) is also rejected at the freeze boundary.
        with self.assertRaises(capture.PretipCaptureError) as fixture_ctx:
            capture._publish_predictions(
                paths=paths, protocol=protocol, slot_predictions=slot_b,
                actual_issue_utc="2026-12-30T20:01:00Z", clock_mode="fixture")
        self.assertIn("frozenAtUtc=2026-12-30T20:15:00Z",
                      str(fixture_ctx.exception))
        self.assertEqual(capture._file_snapshot(paths, watched), snapshot)
        # Live outside-window attempt without override is rejected pre-write
        # and leaves the existing store byte-identical.
        with self.assertRaises(capture.PretipCaptureError) as window_ctx:
            _publish_live(paths, protocol, slot_b,
                          issue="2026-12-30T20:45:00Z",
                          commit="2026-12-30T20:45:01Z")
        self.assertIn("publication window", str(window_ctx.exception))
        self.assertEqual(capture._file_snapshot(paths, watched), snapshot)
        # A live CLI attempt with --now is refused before touching the store.
        cli_args = _capture_args(
            paths["capture_root"], self.ORIGIN, protocol_path,
            db=self.root / "missing.sqlite3", now="2026-12-30T20:15:00Z")
        with self.assertRaises(capture.PretipCaptureError):
            capture.run_capture(cli_args)
        self.assertEqual(capture._file_snapshot(paths, watched), snapshot)

    def test_commit_crossing_window_or_at_tipoff_does_not_qualify(self):
        protocol_path, frozen, protocol_sha = self._frozen("cross")
        protocol = capture.load_protocol(protocol_path)
        # (a) Issue inside the window, real post-append commit crosses +30min.
        _, paths, slot = self._store("cross-window")
        with self.assertRaises(capture.PretipCaptureError) as ctx:
            _publish_live(paths, protocol, slot,
                          issue="2026-12-30T20:01:00Z",
                          commit="2026-12-30T20:45:00Z")
        self.assertIn("commit_outside_origin_window", str(ctx.exception))
        details = getattr(ctx.exception, "report", None)
        self.assertIsNotNone(details)
        self.assertFalse(details["qualifiesForRelease"])
        self.assertFalse(details["withinPublicationWindow"])
        self.assertTrue(details["timing"]["issueWithinWindow"])
        self.assertFalse(details["timing"]["commitWithinWindow"])
        self.assertTrue(details["timing"]["bothBeforeTipoff"])
        entry = capture._read_json(paths["capture_manifest"])["slots"][0]
        self.assertEqual(entry["actualIssueUtc"], "2026-12-30T20:01:00Z")
        self.assertEqual(entry["actualCommitUtc"], "2026-12-30T20:45:00Z")
        self.assertEqual(entry["publishedAtUtc"], "2026-12-30T20:45:00Z")
        # Issue-side flags stay aligned with the grader's recomputation; the
        # combined issue+commit verdict is explicitly false.
        self.assertTrue(entry["publication"]["withinWindow"])
        self.assertTrue(entry["publication"]["beforeTipoff"])
        self.assertFalse(entry["publication"]["lateIssuance"])
        self.assertFalse(entry["publication"]["commitWithinWindow"])
        self.assertFalse(entry["publication"]["bothWithinWindow"])
        self.assertTrue(entry["publication"]["bothBeforeTipoff"])
        self.assertFalse(entry["publication"]["qualifiesForRelease"])
        self.assertEqual(entry["timing"]["violations"],
                         ["commit_outside_origin_window"])
        self.assertFalse(entry["timing"]["qualifiesForRelease"])
        self.assertFalse(entry["diagnostic"])
        scorecard = self._grade(
            "cross-window", paths, frozen=frozen, protocol_sha=protocol_sha)
        self.assertEqual(scorecard["matched"]["explicitPairs"], 1)
        self.assertEqual(scorecard["matched"]["releaseEligiblePairs"], 0)
        denied = _denied_reasons(scorecard)
        self.assertTrue(any(
            "publication_commit_outside_origin_window" in item
            for item in denied), denied)
        # Replay preserves the non-qualifying commit evidence and writes
        # nothing.
        watched = {
            "records": paths["store"] / "forecast-records.jsonl",
            "storeManifest": paths["store"] / "manifest.json",
            "universe": paths["universe"],
            "captureManifest": paths["capture_manifest"],
            "staging": capture._staging_path(paths, slot["originSlot"]),
        }
        snapshot = capture._file_snapshot(paths, watched)
        replay = capture.run_resume(_resume_args(
            paths["capture_root"], self.ORIGIN, protocol_path))
        self.assertEqual(replay["action"], "replayed")
        self.assertEqual(replay["originalPublication"]["actualCommitUtc"],
                         "2026-12-30T20:45:00Z")
        self.assertFalse(
            replay["originalPublication"]["qualifiesForRelease"])
        self.assertEqual(capture._file_snapshot(paths, watched), snapshot)
        # (b) Issue inside the window, real post-append commit at tipoff.
        _, paths2, slot2 = self._store("cross-tipoff")
        with self.assertRaises(capture.PretipCaptureError) as ctx2:
            _publish_live(paths2, protocol, slot2,
                          issue="2026-12-30T20:01:00Z",
                          commit="2026-12-31T20:00:00Z")
        self.assertIn("commit_at_or_after_origin_known_tipoff",
                      str(ctx2.exception))
        entry2 = capture._read_json(paths2["capture_manifest"])["slots"][0]
        self.assertIn("commit_at_or_after_origin_known_tipoff",
                      entry2["timing"]["violations"])
        self.assertFalse(entry2["publication"]["commitBeforeTipoff"])
        self.assertTrue(entry2["publication"]["commitAtOrAfterTipoff"])
        self.assertFalse(entry2["publication"]["bothBeforeTipoff"])
        self.assertFalse(entry2["publication"]["qualifiesForRelease"])
        self.assertFalse(entry2["timing"]["qualifiesForRelease"])
        scorecard2 = self._grade(
            "cross-tipoff", paths2, frozen=frozen, protocol_sha=protocol_sha)
        self.assertEqual(scorecard2["matched"]["explicitPairs"], 1)
        self.assertEqual(scorecard2["matched"]["releaseEligiblePairs"], 0)
        denied2 = _denied_reasons(scorecard2)
        self.assertTrue(any(
            "publication_commit_at_or_after_origin_known_tipoff" in item
            for item in denied2), denied2)
        # (c) Commit crossing with the audited override: published diagnostic,
        # still never release-eligible.
        _, paths3, slot3 = self._store("cross-override")
        report3 = _publish_live(
            paths3, protocol, slot3, issue="2026-12-30T20:01:00Z",
            commit="2026-12-30T20:45:00Z", allow_outside_window=True)
        self.assertEqual(report3["action"], "published")
        self.assertTrue(report3["diagnostic"])
        self.assertTrue(report3["auditedTimingOverride"])
        self.assertFalse(report3["qualifiesForRelease"])
        entry3 = capture._read_json(paths3["capture_manifest"])["slots"][0]
        self.assertTrue(entry3["diagnostic"])
        self.assertTrue(entry3["auditedTimingOverride"])
        self.assertFalse(entry3["publication"]["bothWithinWindow"])
        self.assertFalse(entry3["publication"]["qualifiesForRelease"])
        scorecard3 = self._grade(
            "cross-override", paths3, frozen=frozen,
            protocol_sha=protocol_sha)
        self.assertEqual(scorecard3["matched"]["explicitPairs"], 0)
        self.assertEqual(scorecard3["matched"]["releaseEligiblePairs"], 0)

    def test_audited_override_is_diagnostic_and_grades_to_zero_release(self):
        protocol_path, frozen, protocol_sha = self._frozen("override")
        protocol = capture.load_protocol(protocol_path)
        for name, issue, commit in (
                ("override-in-window", "2026-12-30T20:01:00Z",
                 "2026-12-30T20:01:01Z"),
                ("override-late", "2026-12-30T20:45:00Z",
                 "2026-12-30T20:45:01Z")):
            _, paths, slot = self._store(name)
            report = _publish_live(
                paths, protocol, slot, issue=issue, commit=commit,
                allow_outside_window=True)
            self.assertEqual(report["action"], "published")
            self.assertTrue(report["diagnostic"])
            self.assertTrue(report["auditedTimingOverride"])
            self.assertFalse(report["qualifiesForRelease"])
            self.assertIn("audited_timing_override",
                          report["releaseTiming"]["reasons"])
            entry = capture._read_json(paths["capture_manifest"])["slots"][0]
            self.assertTrue(entry["diagnostic"])
            self.assertTrue(entry["auditedTimingOverride"])
            self.assertFalse(entry["publication"]["qualifiesForRelease"])
            self.assertFalse(entry["timing"]["qualifiesForRelease"])
            records = pc.read_forecast_records(paths["store"])
            for record in records:
                self.assertTrue(record["diagnostic"])
                self.assertEqual(record["provenance"]["kind"],
                                 "retrospective_diagnostic")
                self.assertTrue(
                    record["provenance"]["timing"]
                    ["auditedTimingOverride"])
                self.assertEqual(pc.validate_forecast_record(record), [])
            scorecard = self._grade(
                name, paths, frozen=frozen, protocol_sha=protocol_sha)
            self.assertEqual(scorecard["matched"]["explicitPairs"], 0)
            self.assertEqual(scorecard["matched"]["releaseEligiblePairs"], 0)
            denied = _denied_reasons(scorecard)
            if name == "override-in-window":
                self.assertTrue(any(
                    "diagnostic_provenance" in item for item in denied),
                    denied)
                self.assertTrue(any(
                    "provenance_not_serving:retrospective_diagnostic" in item
                    for item in denied), denied)

    def test_replay_preserves_original_issue_and_commit_without_sampling_clock(
            self):
        protocol_path, frozen, protocol_sha = self._frozen("replay")
        protocol = capture.load_protocol(protocol_path)
        _, paths, slot = self._store("replay")
        issue = "2026-12-30T20:01:00Z"
        commit = "2026-12-30T20:01:03Z"
        report = _publish_live(
            paths, protocol, slot, issue=issue, commit=commit)
        self.assertEqual(report["actualIssueUtc"], issue)
        self.assertEqual(report["actualCommitUtc"], commit)
        watched = {
            "records": paths["store"] / "forecast-records.jsonl",
            "storeManifest": paths["store"] / "manifest.json",
            "appendLog": paths["store"] / "append-log.jsonl",
            "universe": paths["universe"],
            "captureManifest": paths["capture_manifest"],
            "staging": capture._staging_path(paths, slot["originSlot"]),
        }
        snapshot = capture._file_snapshot(paths, watched)
        with mock.patch.object(
                capture, "_wall_clock_now",
                side_effect=AssertionError("replay sampled the clock")):
            replay_resume = capture.run_resume(_resume_args(
                paths["capture_root"], self.ORIGIN, protocol_path))
            replay_publish = capture._publish_predictions(
                paths=paths, protocol=protocol, slot_predictions=slot)
        for replay in (replay_resume, replay_publish):
            self.assertEqual(replay["action"], "replayed")
            self.assertEqual(replay["appended"], 0)
            self.assertEqual(replay["replayed"], 2)
            original = replay["originalPublication"]
            self.assertEqual(original["actualIssueUtc"], issue)
            self.assertEqual(original["actualCommitUtc"], commit)
            self.assertEqual(original["publishedAtUtc"], commit)
            self.assertEqual(original["commitEvidence"],
                             "captureManifest.slot.actualCommitUtc")
            self.assertTrue(original["qualifiesForRelease"])
        self.assertEqual(capture._file_snapshot(paths, watched), snapshot)

    def test_run_capture_cli_forged_clock_freeze_and_fixture_diagnostic(self):
        protocol_path, frozen, protocol_sha = self._frozen(
            "cli", now="2026-12-30T20:15:00Z")
        root = self.root / "cli" / "capture"
        db = self.root / "cli" / "placeholder.sqlite3"
        db.write_bytes(b"fix1-placeholder-db\n")
        slot = _synthetic_slot(
            self.ORIGIN, tipoff=self.TIPOFF,
            player_ids=(self.PLAYER,), game_id=self.GAME)
        meta = {"databasePath": str(db), "databaseSha256": pc.sha256_file(db),
                "provider": {}}

        def run_capture(args):
            with mock.patch.object(capture, "_prepare_slot",
                                   return_value=(slot, meta)):
                return capture.run_capture(args)

        # Live --now is refused (fixture-only clock override).
        with self.assertRaises(capture.PretipCaptureError) as live_ctx:
            run_capture(_capture_args(
                root, self.ORIGIN, protocol_path, db=db,
                now="2026-12-30T20:01:00Z"))
        self.assertIn("--fixture-clock", str(live_ctx.exception))
        self.assertFalse((root / "store" / "forecast-records.jsonl").exists())
        # Fixture --now 20:01Z predates frozenAtUtc=20:15Z: rejected pre-write.
        with self.assertRaises(capture.PretipCaptureError) as before_ctx:
            run_capture(_capture_args(
                root, self.ORIGIN, protocol_path, db=db,
                now="2026-12-30T20:01:00Z", fixture_clock=True))
        self.assertIn("frozenAtUtc=2026-12-30T20:15:00Z",
                      str(before_ctx.exception))
        self.assertFalse((root / "store" / "forecast-records.jsonl").exists())
        self.assertFalse((root / "capture-manifest.json").exists())
        # Fixture --now 20:20Z (after freeze, inside window): publishes a
        # diagnostic package only; the grader gives zero release-eligible
        # pairs.
        report = run_capture(_capture_args(
            root, self.ORIGIN, protocol_path, db=db,
            now="2026-12-30T20:20:00Z", fixture_clock=True))
        self.assertEqual(report["action"], "published")
        self.assertEqual(report["clockMode"], "fixture")
        self.assertTrue(report["diagnostic"])
        self.assertFalse(report["qualifiesForRelease"])
        self.assertEqual(report["actualIssueUtc"], "2026-12-30T20:20:00Z")
        self.assertEqual(report["actualCommitUtc"], "2026-12-30T20:20:01Z")
        entry = capture._read_json(root / "capture-manifest.json")["slots"][0]
        self.assertTrue(entry["diagnostic"])
        self.assertEqual(entry["clockMode"], "fixture")
        scorecard = self._grade(
            "cli", capture.resolve_paths(capture_root=root),
            frozen=frozen, protocol_sha=protocol_sha)
        self.assertEqual(scorecard["matched"]["explicitPairs"], 0)
        self.assertEqual(scorecard["matched"]["releaseEligiblePairs"], 0)
        # Live real wall clock (2027) is far outside the 2026-12-30 window:
        # refused, and no new store is created.
        root2 = self.root / "cli-live" / "capture"
        with self.assertRaises(capture.PretipCaptureError) as real_ctx:
            run_capture(_capture_args(
                root2, self.ORIGIN, protocol_path, db=db))
        self.assertIn("publication window", str(real_ctx.exception))
        self.assertFalse((root2 / "store" / "forecast-records.jsonl").exists())
        self.assertFalse((root2 / "capture-manifest.json").exists())

    def test_fixture_clock_staging_cannot_resume_as_live_publication(self):
        protocol_path, frozen, protocol_sha = self._frozen(
            "staging", now="2026-12-30T20:15:00Z")
        protocol = capture.load_protocol(protocol_path)
        _, paths, slot = self._store("staging")
        # Simulate a fixture-clock attempt that crashes before the atomic
        # append, leaving only fixture-mode staging behind.
        with mock.patch.object(pc, "append_forecast_records",
                               side_effect=RuntimeError("simulated crash")):
            with self.assertRaises(RuntimeError):
                capture._publish_predictions(
                    paths=paths, protocol=protocol, slot_predictions=slot,
                    actual_issue_utc="2026-12-30T20:20:00Z",
                    fixture_commit_utc="2026-12-30T20:20:01Z",
                    clock_mode="fixture")
        staging = capture._staging_path(paths, slot["originSlot"])
        self.assertTrue(staging.exists())
        self.assertFalse((paths["store"] / "forecast-records.jsonl").exists())
        payload = json.loads(gzip.decompress(staging.read_bytes()).decode("utf-8"))
        self.assertEqual(payload["clockMode"], "fixture")
        self.assertTrue(payload["diagnosticCapture"])
        watched = {
            "records": paths["store"] / "forecast-records.jsonl",
            "storeManifest": paths["store"] / "manifest.json",
            "universe": paths["universe"],
            "captureManifest": paths["capture_manifest"],
            "staging": staging,
        }
        snapshot = capture._file_snapshot(paths, watched)
        # A live resume must refuse to turn fixture-clock staging into a live
        # publication; nothing is written.
        live_resume = capture.run_resume(_resume_args(
            paths["capture_root"], self.ORIGIN, protocol_path))
        self.assertEqual(live_resume["action"], "metadata_conflict")
        self.assertFalse(live_resume["ok"])
        self.assertTrue(any("fixture clock" in item
                            for item in live_resume["conflicts"]))
        self.assertEqual(capture._file_snapshot(paths, watched), snapshot)
        self.assertFalse((paths["store"] / "forecast-records.jsonl").exists())
        # Resuming under the explicit fixture clock publishes diagnostic
        # records only; the grader still yields zero release-eligible pairs.
        fixture_resume = capture.run_resume(_resume_args(
            paths["capture_root"], self.ORIGIN, protocol_path,
            fixture_clock=True))
        self.assertEqual(fixture_resume["action"], "published")
        self.assertEqual(fixture_resume["clockMode"], "fixture")
        self.assertTrue(fixture_resume["diagnostic"])
        self.assertFalse(fixture_resume["qualifiesForRelease"])
        self.assertEqual(fixture_resume["actualIssueUtc"],
                         "2026-12-30T20:20:00Z")
        self.assertEqual(fixture_resume["actualCommitUtc"],
                         "2026-12-30T20:20:01Z")
        records = pc.read_forecast_records(paths["store"])
        for record in records:
            self.assertTrue(record["diagnostic"])
            self.assertEqual(record["provenance"]["kind"],
                             "retrospective_diagnostic")
        scorecard = self._grade(
            "staging", paths, frozen=frozen, protocol_sha=protocol_sha)
        self.assertEqual(scorecard["matched"]["explicitPairs"], 0)
        self.assertEqual(scorecard["matched"]["releaseEligiblePairs"], 0)

    def test_v1_store_manifest_bytes_unchanged_and_v2_policy_and_first_eligible(
            self):
        # v1 bytes are preserved exactly (baseline SHA-256 from c6a4104).
        slot_v1 = _synthetic_slot(self.ORIGIN)
        v1_protocol = {
            "id": "prospective-workload-2027", "version": 1,
            "status": "frozen", "frozenAtUtc": "2026-12-30T20:15:00Z",
            "sha256": pc.sha256_canonical(
                {"protocol": "unit-test", "status": "frozen"}),
            "name": "unit test protocol", "part": "I.3-test",
            "rulesSha256": pc.sha256_canonical({"rules": "unit-test"}),
            "path": "unit-test-protocol.json",
        }
        manifest_v1 = capture.build_store_manifest(slot_v1, v1_protocol)
        self.assertEqual(pc.manifest_sha256(manifest_v1),
                         self.V1_MANIFEST_SHA256)
        self.assertNotIn("fitCutoffPolicy", manifest_v1["cutoffPolicy"])
        self.assertIn("strictly before the first H24 origin",
                      manifest_v1["cutoffPolicy"]["fitCutoff"])
        # v2 successor protocol: protocol-aware cutoffPolicy/fitHashes/
        # tolerance/firstEligibleSlotUtc, rolling rule accepted on a
        # non-default capture root.
        v2_root = self.root / "v2"
        v2_protocol_path = _write_protocol_file(
            v2_root, version=2, frozen_at="2027-01-01T00:00:00Z",
            first_eligible="2027-01-01T18:00:00Z",
            extra_payload={
                "fitCutoffPolicy": {
                    "mode": "rolling",
                    "floorUtc": "2026-12-09T12:00:00Z",
                    "rule": ("rolling per-origin fit cutoff; strictly before "
                             "each record origin; floor 2026-12-09T12:00:00Z"),
                },
                "h24": {"publicationToleranceMinutes": 30.0},
            })
        v2_protocol = capture.load_protocol(v2_protocol_path)
        self.assertEqual(v2_protocol["version"], 2)
        origin_v2 = "2027-01-01T18:00:00Z"
        tipoff_v2 = "2027-01-02T18:00:00Z"
        slot_v2 = _synthetic_slot(
            origin_v2, tipoff=tipoff_v2, player_ids=(self.PLAYER,),
            game_id=self.GAME)
        manifest_v2 = capture.build_store_manifest(slot_v2, v2_protocol)
        self.assertEqual(
            manifest_v2["cutoffPolicy"]["fitCutoffPolicy"]["mode"], "rolling")
        self.assertEqual(
            manifest_v2["cutoffPolicy"]["fitCutoffPolicy"]["floorUtc"],
            "2026-12-09T12:00:00Z")
        self.assertEqual(
            manifest_v2["cutoffPolicy"]["firstEligibleSlotUtc"], origin_v2)
        self.assertEqual(
            manifest_v2["eligibility"]["firstEligibleSlotUtc"], origin_v2)
        self.assertIn("rolling per-origin fit cutoff",
                      manifest_v2["cutoffPolicy"]["fitCutoff"])
        self.assertNotIn(
            "strictly before the first H24 origin",
            manifest_v2["cutoffPolicy"]["fitCutoff"])
        self.assertIn(
            "rolling per-origin",
            manifest_v2["fitHashes"][serving.CANDIDATE_ARM]["policy"])
        self.assertEqual(
            manifest_v2["originPolicy"]["publicationToleranceMinutes"], 30.0)
        # v2 live capture on a non-default root: origin == firstEligibleSlotUtc
        # is accepted and the publication is release-timing qualified.
        v2_paths = capture.resolve_paths(
            capture_root=self.root / "v2-capture")
        report = _publish_live(
            v2_paths, v2_protocol, slot_v2,
            issue="2027-01-01T18:01:00Z", commit="2027-01-01T18:01:02Z")
        self.assertEqual(report["action"], "published")
        self.assertTrue(report["qualifiesForRelease"])
        self.assertFalse(report["diagnostic"])
        entry = capture._read_json(v2_paths["capture_manifest"])["slots"][0]
        self.assertEqual(entry["actualCommitUtc"], "2027-01-01T18:01:02Z")
        self.assertTrue(entry["timing"]["qualifiesForRelease"])
        # v2 origin before firstEligibleSlotUtc is refused on the live path.
        v2_early = capture.resolve_paths(capture_root=self.root / "v2-early")
        early_slot = _synthetic_slot(
            self.ORIGIN, tipoff=self.TIPOFF, player_ids=(self.PLAYER,),
            game_id=self.GAME)
        with self.assertRaises(capture.PretipCaptureError) as early_ctx:
            _publish_live(
                v2_early, v2_protocol, early_slot,
                issue="2026-12-30T20:01:00Z", commit="2026-12-30T20:01:02Z")
        self.assertIn("firstEligibleSlotUtc", str(early_ctx.exception))
        self.assertFalse(
            (v2_early["store"] / "forecast-records.jsonl").exists())

    def test_frozen_protocol_requires_canonical_freeze_boundary(self):
        noncanonical = _write_protocol_file(
            self.root / "noncanonical",
            frozen_at="2026-12-30T20:15:00+00:00")
        with self.assertRaises(capture.PretipCaptureError) as ctx:
            capture.load_protocol(noncanonical)
        self.assertIn("canonical UTC", str(ctx.exception))
        missing = _write_protocol_file(self.root / "missing-freeze")
        payload = json.loads(missing.read_text(encoding="utf-8"))
        payload["protocol"]["frozenAtUtc"] = None
        missing.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
        with self.assertRaises(capture.PretipCaptureError) as missing_ctx:
            capture.load_protocol(missing)
        self.assertIn("frozenAtUtc", str(missing_ctx.exception))
        draft = _write_protocol_file(self.root / "draft", status="draft")
        with self.assertRaises(capture.PretipCaptureError):
            capture._enforce_frozen(
                _capture_args(self.root, self.ORIGIN, draft),
                capture.resolve_paths(capture_root=self.root / "draft-cap"),
                True)
        self.assertEqual(
            capture._enforce_frozen(
                _capture_args(self.root, self.ORIGIN, draft,
                              fixture_clock=True, allow_draft=True),
                capture.resolve_paths(capture_root=self.root / "draft-cap"),
                True)["status"], "draft")


# ---------------------------------------------------------------------------
# Integration exercises against a private read-only copy of the main database
# ---------------------------------------------------------------------------


def _copy_database(source: Path, destination: Path) -> None:
    con = sqlite3.connect("file:" + str(source) + "?mode=ro", uri=True)
    con.execute("PRAGMA query_only=ON")
    dest = sqlite3.connect(str(destination))
    try:
        con.backup(dest)
        dest.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        dest.commit()
    finally:
        dest.close()
        con.close()


def _is_dated(row_date, target: str) -> bool:
    return str(row_date or "")[:10] == target


class PretipServingIntegrationTest(unittest.TestCase):
    """Real producer exercises on a private consistent copy of the main DB."""

    @classmethod
    def setUpClass(cls):
        if not MAIN_DB.exists():
            raise unittest.SkipTest("main database not present")
        try:
            serving.load_recent_artifacts()
        except serving.PretipServingError as error:
            raise unittest.SkipTest(
                "archived Task 2 prior pool/tuning not restored (the local "
                f"reconstruction is not the pinned artifact): {error}")
        cls.tmp = Path(tempfile.mkdtemp(prefix="pretip-integration-"))
        cls.main_sha_before = pc.sha256_file(MAIN_DB)
        cls.db_copy = cls.tmp / "coverage-copy.sqlite3"
        _copy_database(MAIN_DB, cls.db_copy)
        cls.server = serving.PretipServer(cls.db_copy)
        cls.origin = ORIGIN_21Z
        cls.slot = cls.server.enumerate_universe(cls.origin, slot_name="H24")
        cls.universe = cls.slot["universe"]
        evidence = cls.server.origin_evidence(cls.origin)
        histories = evidence.get("histories") or {}
        cls.evidence = evidence
        cls.played = {
            row["playerId"]: oe._played_rows(
                histories.get(row["playerId"], []), TARGET_DATE)
            for row in cls.universe
        }
        cls.veteran = next(
            (row for row in cls.universe
             if len(cls.played[row["playerId"]]) >= 10), None)
        cls.debut = next(
            (row for row in cls.universe
             if len(cls.played[row["playerId"]]) == 0), None)
        if cls.veteran is None or cls.debut is None:
            raise AssertionError(
                "expected at least one veteran and one zero-history debut in "
                "the 21:00Z origin universe")
        cls.protocol = _protocol_dict()
        # Predict both selected cases once: the expensive part is the provider's
        # first evidence build / prefix fit, shared for all later cases.
        cls.selected = [cls.veteran, cls.debut]
        cls.predictions = serving.build_slot_predictions(
            cls.server, origin=cls.origin, slot_name="H24",
            universe=cls.selected)

    @classmethod
    def tearDownClass(cls):
        try:
            cls.server.close()
        finally:
            shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_origin_universe_independent_of_arm_forecast(self):
        slot = self.slot
        self.assertEqual(slot["slotName"], "H24")
        self.assertEqual(slot["originSlot"], "H24@2026-12-30T21:00:00Z")
        self.assertEqual(slot["scheduledTipoffUtc"], "2026-12-31T21:00:00Z")
        self.assertEqual(slot["scheduleRevision"], "sched-2026-310cc487147829e0")
        self.assertEqual(slot["scheduleSource"], "task5_schedule_revisions")
        self.assertEqual(slot["targetDates"], ["2026-12-31"])
        self.assertEqual([g["gameId"] for g in slot["games"]], ["0022600481"])
        self.assertGreaterEqual(len(slot["universe"]), 40)
        self.assertEqual(len({row["caseKey"] for row in slot["universe"]}),
                         len(slot["universe"]))
        for row in slot["universe"]:
            case = serving.case_from_universe_row(row)
            self.assertEqual(row["caseKey"], case["caseKey"])
            self.assertEqual(row["targetDate"], "2026-12-31")
            self.assertEqual(row["scheduledTipoffUtc"], "2026-12-31T21:00:00Z")
            self.assertEqual(row["scoringRevision"], serving.SCORING_REVISION)
        # Universe xml comes from the origin roster snapshot x schedule, not
        # from forecastability: it contains a zero-history debut that the
        # baseline cannot forecast.
        self.assertIn(self.debut["caseKey"],
                      {row["caseKey"] for row in slot["universe"]})
        self.assertEqual(self.played[self.debut["playerId"]], [])
        observed = pc.parse_utc(slot["sourceCutoffUtc"])
        self.assertLessEqual(observed, pc.parse_utc(self.origin))
        self.assertEqual(slot["sourceCutoffUtc"], "2026-12-30T14:16:42Z")

    def test_eligible_pair_and_calibration_provenance(self):
        outcome = serving.predict_case(
            self.server, self.veteran,
            origin_context=_origin_context_for(self),
            baseline_fit_identity=_baseline_identity_for(self))
        # Reuse the class-level predictions (same deterministic producer).
        preds = self.predictions["predictions"]
        case_key = self.veteran["caseKey"]
        base = preds[serving.BASELINE_ARM][case_key]
        cand = preds[serving.CANDIDATE_ARM][case_key]
        self.assertEqual(preds, self.predictions["predictions"])
        self.assertIn(base["status"], (pc.FORECAST_STATUS_ISSUED,
                                       pc.FORECAST_STATUS_FALLBACK))
        self.assertEqual(cand["status"], pc.FORECAST_STATUS_ISSUED)
        self.assertEqual(cand["reason"], None)
        for prediction in (base, cand):
            self.assertEqual(prediction["provenance"]["kind"], "serving")
            self.assertEqual(prediction["result"]["drawIds"],
                             list(range(serving.DRAW_COUNT)))
            self.assertEqual(len(prediction["result"]["fpts"]),
                             serving.DRAW_COUNT)
            self.assertEqual(len(prediction["result"]["minutes"]),
                             serving.DRAW_COUNT)
            self.assertEqual(prediction["provenance"]["caseSeed"],
                             outcome["seed"])
        self.assertEqual(base["provenance"]["caseSeed"],
                         cand["provenance"]["caseSeed"])
        self.assertNotEqual(base["result"]["fpts"], cand["result"]["fpts"])
        # Record-level validation through the contract manifest.
        manifest = capture.build_store_manifest(self.predictions, self.protocol)
        records = serving.records_from_predictions(
            self.predictions, manifest,
            actual_issue_utc="2026-12-30T21:00:05Z",
            consumed_source_cutoff_utc="2026-12-30T14:16:42Z")
        self.assertEqual(len(records), 4)
        for record in records:
            self.assertEqual(
                pc.validate_forecast_record(record, manifest=manifest), [])
            self.assertEqual(record["diagnostic"], False)
            self.assertEqual(record["provenance"]["kind"], "serving")
            self.assertEqual(record["consumedSourceCutoffUtc"],
                             "2026-12-30T14:16:42Z")
            self.assertEqual(record["scheduleRevision"],
                             "sched-2026-310cc487147829e0")
            self.assertEqual(record["verifiedTipoffUtc"],
                             "2026-12-31T21:00:00Z")
        by_arm = {record["arm"]: record for record in records
                  if record["case"]["caseKey"] == case_key}
        base_record = by_arm[serving.BASELINE_ARM]
        cand_record = by_arm[serving.CANDIDATE_ARM]
        self.assertEqual(base_record["fitCutoffUtc"], "2026-12-30T00:00:00Z")
        self.assertEqual(cand_record["fitCutoffUtc"], "2026-12-09T12:00:00Z")
        # Baseline calibration provenance is actual, honest and non-diagnostic.
        base_cal = base_record["provenance"]["calibration"]
        self.assertIn(base_cal["classification"], (
            "verified_production_reference", "historically_reconstructable_reference"))
        self.assertFalse(base_cal["diagnosticOnly"])
        self.assertTrue(base_cal["applied"])
        self.assertEqual(base_cal["artifactKey"],
                         "validation:37f110a6426b573b:quarter-role-closing-5")
        self.assertEqual(base_cal["fitCutoffUtc"], "2026-12-15T00:00:00Z")
        self.assertIn(base_cal["source"],
                      ("historical_released_artifact_reference",
                       "retrospective_prefix_fit"))
        self.assertIn("HISTORICAL_RELEASED_ARTIFACT_REFERENCE",
                      base_cal["approximations"])
        self.assertEqual(base_record["provenance"]["modelVersion"],
                         "quarter-role-closing-6")
        self.assertEqual(base_record["provenance"]["configuration"]
                         ["classification"],
                         "historically_reconstructable_reference")
        # Candidate: uncalibrated pinned Task 2 artifact, no refit.
        cand_cal = cand_record["provenance"]["calibration"]
        self.assertFalse(cand_cal["applied"])
        self.assertEqual(cand_cal["fitCutoffUtc"], "2026-12-09T12:00:00Z")
        self.assertEqual(cand_record["provenance"]["fitComponents"]["recent"]
                         ["refit"], False)
        self.assertEqual(cand_record["provenance"]["fitComponents"]["recent"]
                         ["priorPoolSha256"],
                         "2392b9ed164294d5ba61290f48a5c64b764828e41eed18b4d574697f1b8087c9")
        # Fallback metadata present iff the provider reported fallback.
        if base["status"] == pc.FORECAST_STATUS_FALLBACK:
            self.assertEqual(base_record["fallback"]["reason"],
                             "DISCIPLINE_PARTIALLY_VERIFIED")
            self.assertEqual(base_record["fallback"]["version"],
                             "quarter-role-closing-6")
        else:
            self.assertNotIn("fallback", base_record)
        self.assertNotIn("fallback", cand_record)

    def test_debut_baseline_abstains_and_candidate_issues(self):
        preds = self.predictions["predictions"]
        key = self.debut["caseKey"]
        base = preds[serving.BASELINE_ARM][key]
        cand = preds[serving.CANDIDATE_ARM][key]
        self.assertEqual(base["status"], pc.FORECAST_STATUS_ABSTAINED)
        self.assertEqual(base["reason"], pc.REASON_ABSTAINED_NO_HISTORY)
        self.assertIsNone(base["result"])
        self.assertEqual(cand["status"], pc.FORECAST_STATUS_ISSUED)
        self.assertIsNotNone(cand["result"])
        self.assertEqual(len(cand["result"]["fpts"]), serving.DRAW_COUNT)
        self.assertTrue(cand["provenance"]["profile"]["fallbackUsed"])
        self.assertEqual(cand["provenance"]["profile"]["rowsUsed"], 0)
        manifest = capture.build_store_manifest(self.predictions, self.protocol)
        records = serving.records_from_predictions(
            self.predictions, manifest,
            actual_issue_utc="2026-12-30T21:00:05Z",
            consumed_source_cutoff_utc="2026-12-30T14:16:42Z")
        debut_records = {record["arm"]: record for record in records
                         if record["case"]["caseKey"] == key}
        self.assertEqual(set(debut_records), set(serving.ARMS))
        abstained = debut_records[serving.BASELINE_ARM]
        self.assertEqual(abstained["status"], "abstained")
        self.assertNotIn("result", abstained)
        self.assertEqual(pc.validate_forecast_record(abstained,
                                                     manifest=manifest), [])
        issued = debut_records[serving.CANDIDATE_ARM]
        self.assertEqual(issued["status"], "issued")
        self.assertEqual(len(issued["result"]["fpts"]), serving.DRAW_COUNT)

    def test_official_doubtful_out_zero_for_both_arms(self):
        evidence = self.server.origin_evidence(self.origin)
        injected = dict(evidence)
        injected["injuries"] = dict(evidence.get("injuries") or {})
        injected["injuries"][(self.veteran["gameId"], self.veteran["playerId"])] = {
            "status": "Out",
            "statusSource": "NBA_INJURY_REPORT_ARCHIVE",
            "provenance": "report_edition_listing",
            "statusPublishedAt": "2026-12-30T13:00:00+00:00",
            "publishedAt": "2026-12-30T13:00:00+00:00",
            "observedAt": "2026-12-30T14:00:00+00:00",
            "selectedAvailability": "2026-12-30T14:00:00+00:00",
            "editionId": "ire-test-official",
            "ambiguous": False,
            "cleared": False,
        }
        with mock.patch.object(self.server, "origin_evidence",
                               return_value=injected):
            outcome = serving.predict_case(
                self.server, self.veteran,
                origin_context=_origin_context_for(self),
                baseline_fit_identity=_baseline_identity_for(self))
        self.assertIsNotNone(outcome["officialStatus"])
        self.assertEqual(outcome["officialStatus"]["status"], "out")
        for arm in serving.ARMS:
            prediction = outcome["arms"][arm]
            self.assertEqual(prediction["status"],
                             pc.FORECAST_STATUS_OFFICIAL_ZERO)
            self.assertEqual(prediction["reason"], pc.REASON_OFFICIAL_ZERO)
            self.assertEqual(prediction["result"], _zero_result())
            self.assertTrue(prediction["provenance"]["originKnown"]
                            ["officialRuleApplied"])
            self.assertIsNone(prediction["fallback"])
        # The baseline provider itself saw no injury at the origin (the
        # injected entry is test-only); the shared rule overrode its raw
        # assumes_playing output, proving the rule is applied to that arm.
        baseline = outcome["arms"][serving.BASELINE_ARM]
        self.assertEqual(
            baseline["provenance"]["officialOverride"]["providerForecastBasis"],
            "assumes_playing")
        self.assertTrue(
            baseline["provenance"]["officialOverride"]["applied"])
        candidate = outcome["arms"][serving.CANDIDATE_ARM]
        self.assertTrue(
            candidate["provenance"]["officialOverride"]["applied"])
        # Records validate through the contract manifest with zero draws.
        manifest = capture.build_store_manifest(self.predictions, self.protocol)
        slot = {
            **self.predictions,
            "universe": [self.veteran],
            "predictions": {
                arm: {self.veteran["caseKey"]: outcome["arms"][arm]}
                for arm in serving.ARMS},
        }
        slot_manifest = capture.build_store_manifest(slot, self.protocol)
        records = serving.records_from_predictions(
            slot, slot_manifest, actual_issue_utc="2026-12-30T21:00:05Z",
            consumed_source_cutoff_utc="2026-12-30T14:16:42Z")
        self.assertEqual(len(records), 2)
        for record in records:
            self.assertEqual(record["status"], "official_status_zero")
            self.assertEqual(record["reason"], pc.REASON_OFFICIAL_ZERO)
            self.assertEqual(record["result"]["minutes"], [0.0] * 320)
            self.assertEqual(record["result"]["fpts"], [0.0] * 320)
            self.assertEqual(
                pc.validate_forecast_record(record, manifest=slot_manifest), [])
        self.assertIsNotNone(manifest)

    def test_no_target_final_or_later_observation_enters_forecast_inputs(self):
        # Inject a "later final" into a private DB copy: (a) a target-date
        # final observed after the origin, and (b) a same-date row known only
        # after the origin.  Neither may enter origin-known histories or
        # change either arm's forecast.
        injected_db = self.tmp / "coverage-injected.sqlite3"
        _copy_database(self.db_copy, injected_db)
        target_game = self.veteran["gameId"]
        target_player = self.veteran["playerId"]
        con = sqlite3.connect(str(injected_db))
        try:
            donor = con.execute(
                "SELECT game, player, date, body, known_from FROM appearances "
                "WHERE date < '2026-12-20' ORDER BY date DESC LIMIT 1").fetchone()
            self.assertIsNotNone(donor)
            donor_game, donor_player, donor_date, donor_body, donor_known = donor
            before_origin = "2026-12-30T12:00:00+00:00"
            after_origin = "2027-01-01T01:00:00+00:00"
            # (a) target-date "final" (the target game's outcome) known after
            # the game would have finished -- far after the origin.
            con.execute(
                "INSERT INTO appearances (game, player, date, body, known_from) "
                "VALUES (?, ?, ?, ?, ?)",
                (target_game, target_player, "2026-12-31", donor_body, after_origin))
            # (b) an extra 2026-12-30 row observed after the origin.
            con.execute(
                "INSERT INTO appearances (game, player, date, body, known_from) "
                "VALUES (?, ?, ?, ?, ?)",
                ("0022600499", target_player, "2026-12-30", donor_body,
                 after_origin))
            con.commit()
            injected_counts = con.execute(
                "SELECT date, COUNT(*) FROM appearances WHERE player=? AND "
                "date >= '2026-12-30' GROUP BY date ORDER BY date",
                (target_player,)).fetchall()
        finally:
            con.close()
        self.assertEqual(dict(injected_counts), {"2026-12-30": 1, "2026-12-31": 1})
        self.assertFalse(any(_is_dated(row.get("date"), "2026-12-31")
                             for row in self.played[target_player]))
        # Fresh server over the injected copy: histories must not contain the
        # injected rows and the predictions must be identical to the clean copy.
        with serving.PretipServer(injected_db) as injected_server:
            ev = injected_server.origin_evidence(self.origin)
            rows = (ev.get("histories") or {}).get(target_player, [])
            self.assertFalse([row for row in rows
                              if _is_dated(row.get("date"), "2026-12-31")])
            self.assertFalse([row for row in rows
                              if str(row.get("date", ""))[:10] >= "2026-12-30"])
            injected_preds = serving.build_slot_predictions(
                injected_server, origin=self.origin, slot_name="H24",
                universe=[self.veteran])
        clean_key = self.veteran["caseKey"]
        for arm in serving.ARMS:
            self.assertEqual(
                injected_preds["predictions"][arm][clean_key]["status"],
                self.predictions["predictions"][arm][clean_key]["status"])
            self.assertEqual(
                injected_preds["predictions"][arm][clean_key]["result"],
                self.predictions["predictions"][arm][clean_key]["result"])
        self.assertTrue(injected_counts)
        self.assertIsNotNone(donor_known)

    def test_publish_store_resume_and_preflight_no_main_db_write(self):
        root = self.tmp / "capture-e2e"
        root.mkdir(parents=True, exist_ok=True)
        protocol_file = _write_protocol_file(root)
        protocol = capture.load_protocol(protocol_file)
        paths = capture.resolve_paths(capture_root=root)
        actual = "2026-12-30T21:00:05Z"
        commit = "2026-12-30T21:00:06Z"
        report = _publish_live(
            paths, protocol, self.predictions, issue=actual, commit=commit,
            database_path=self.db_copy,
            consumed_source_cutoff="2026-12-30T14:16:42Z")
        self.assertEqual(report["action"], "published")
        self.assertEqual(report["appended"], 4)
        self.assertEqual(report["recordCount"], 4)
        self.assertTrue(report["qualifiesForRelease"])
        self.assertEqual(report["actualIssueUtc"], actual)
        self.assertEqual(report["actualCommitUtc"], commit)
        summary = pc.validate_store(paths["store"])
        self.assertEqual(summary["recordCount"], 4)
        package = pc.load_forecast_package(paths["store"])
        self.assertEqual(len(package["records"]), 4)
        self.assertEqual(package["manifest"]["sourceHashes"]["database"],
                         pc.sha256_file(self.db_copy))
        universe = capture._read_jsonl(paths["universe"])
        self.assertEqual(len(universe), 2)
        capture_manifest = capture._read_json(paths["capture_manifest"])
        self.assertEqual(capture_manifest["slots"][0]["eligibleCaseCount"], 2)
        self.assertEqual(capture_manifest["slots"][0]["actualIssueUtc"], actual)
        self.assertEqual(capture_manifest["slots"][0]["actualCommitUtc"], commit)
        self.assertEqual(capture_manifest["slots"][0]["publishedAtUtc"], commit)
        self.assertEqual(capture_manifest["protocolSha256"],
                         protocol["sha256"])
        # Resume: complete rows -> idempotent replay, bytes untouched.
        records_sha = report["recordsSha256"]
        replay = capture.run_resume(
            _resume_args(root, self.origin, protocol_file,
                         db=self.db_copy))
        self.assertEqual(replay["action"], "replayed")
        self.assertEqual(replay["appended"], 0)
        self.assertEqual(replay["recordsSha256"], records_sha)
        self.assertEqual(replay["recordCount"], 4)
        self.assertEqual(replay["originalPublication"]["actualIssueUtc"], actual)
        self.assertEqual(replay["originalPublication"]["actualCommitUtc"], commit)
        # Read-only preflight over the main DB + scratch capture root: proves
        # read-only hashes and that the main DB is unchanged.
        preflight_root = self.tmp / "preflight-root"
        preflight_root.mkdir(parents=True, exist_ok=True)
        preflight_protocol = _write_protocol_file(preflight_root)
        args = argparse.Namespace(
            db=MAIN_DB, capture_root=preflight_root, store=None, universe=None,
            capture_manifest=None, staging_dir=None,
            protocol_file=preflight_protocol, slot="H24", offset_hours=None,
            tuning=serving.DEFAULT_TUNING,
            prior_pool=serving.DEFAULT_PRIOR_POOL,
            prior_pool_meta=serving.DEFAULT_PRIOR_POOL_META,
            require_frozen=False, origin=self.origin, json_out=None)
        main_before = pc.sha256_file(MAIN_DB)
        preflight = capture.run_preflight(args)
        main_after = pc.sha256_file(MAIN_DB)
        self.assertEqual(main_before, main_after)
        self.assertEqual(preflight["checks"]["readOnlyProof"]["databaseSha256Before"],
                         main_before)
        self.assertEqual(preflight["checks"]["readOnlyProof"]["databaseSha256After"],
                         main_before)
        self.assertTrue(preflight["checks"]["readOnlyProof"]["ok"])
        self.assertEqual(preflight["checks"]["readOnlyProof"]["changed"], [])
        self.assertTrue(preflight["checks"]["database"]["ok"])
        self.assertEqual(preflight["checks"]["database"]["opened"],
                         "read-only (mode=ro, PRAGMA query_only=ON)")
        self.assertEqual(preflight["checks"]["database"]["writableByProducer"],
                         False)
        self.assertTrue(preflight["checks"]["storage"]["ok"])
        self.assertTrue(preflight["checks"]["origin"]["ok"])
        self.assertEqual(preflight["checks"]["origin"]["eligibleCaseCount"],
                         len(self.universe))
        self.assertEqual(preflight["checks"]["origin"]["gameIds"],
                         ["0022600481"])
        self.assertGreaterEqual(preflight["checks"]["storage"]["freeBytes"],
                                capture.MIN_FREE_BYTES)
        self.assertEqual(preflight["errors"], [])
        self.assertEqual(preflight["checks"]["origin"]["publication"]
                         ["withinWindow"],
                         pc.within_publication_window(
                             preflight["checkedAtUtc"], self.origin))
        # Main database hash unchanged after all reads/publications.
        self.assertEqual(pc.sha256_file(MAIN_DB), self.main_sha_before)


def _origin_context_for(test) -> dict:
    return test.server.origin_context(test.origin)


def _baseline_identity_for(test) -> dict:
    return test.server.baseline_fit_identity()


if __name__ == "__main__":
    unittest.main()
