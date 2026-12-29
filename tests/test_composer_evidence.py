"""Regression tests for composer evidence."""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from . import ml_components as mc
from . import ml_components_a09d as a09d
from . import ml_components_real as mcr
from . import ml_composer_evidence as mce
from . import ml_counts_oof as mco
from . import ml_ensemble_evidence as ev
from . import ml_features as mf
from . import ml_replay as mr
from . import model as model_module
from . import replay_origin as replay
from . import scoring_line as sl


# Ml c23a composer donor evidence

def _fixture_outcomes():
    fixture = mco.build_synthetic_fold_fixture(players_per_date=1)
    return fixture, sorted(fixture["outcomes"])


def _clean_outcome(oid, *, revision_id=None, known=None, scoring_version=None,
                   league=None, season=None, model_version=None):
    fixture, _ids = _fixture_outcomes()
    outcome = copy.deepcopy(fixture["outcomes"][oid])
    # Remove explicit synthetic fixture markers so this is a genuine-structure
    # contract row, not a fixture-marked row with authority.
    outcome.pop("gradingFinal", None)
    outcome["source"] = "appearance_revisions_as_of_fit_cutoff"
    known = known if known is not None else outcome.get("revisionKnownFrom")
    outcome["revisionKnownFrom"] = known
    outcome["revisionAvailableAt"] = known
    revision_id = revision_id or (
        "appearance_revisions:" + mce.canonical_sha256({"oid": oid})[:32])
    revision_hash = mce.canonical_sha256(outcome.get("boxScore") or {})
    outcome["revisionId"] = revision_id
    outcome["revisionProvenance"] = {
        "source": "appearance_revisions",
        "revisionId": revision_id,
        "bodySha256": revision_hash,
        "knownFrom": known,
        "availableAt": known,
        "authoritative": True,
        "diagnosticOnly": False,
    }
    outcome["authoritative"] = True
    outcome["diagnosticOnly"] = False
    outcome["notRealEvidence"] = False
    outcome["syntheticOnly"] = False
    if league is not None:
        outcome["league"] = league
    else:
        outcome["league"] = mr.PRIMARY_LEAGUE["leagueId"]
    if season is not None:
        outcome["season"] = season
    if scoring_version is not None:
        outcome["scoringVersion"] = scoring_version
    if model_version is not None:
        outcome["modelVersion"] = model_version
    return outcome


def _row_from_outcome(outcome, *, mutate=None):
    raw = {
        "player": outcome.get("playerId"),
        "game": outcome.get("gameId"),
        "date": str(outcome.get("targetDate") or "")[:10],
        "team": outcome.get("team"),
        "opponent": outcome.get("opponent"),
        "status": "played" if outcome.get("playedVerified", True) else "dnp",
        "min": outcome.get("minutes"),
        "starter": outcome.get("starter"),
        "known_from": outcome.get("revisionKnownFrom"),
    }
    raw.update(copy.deepcopy(outcome.get("boxScore") or {}))
    if "disciplineVerified" in outcome:
        raw["disciplineVerified"] = bool(outcome["disciplineVerified"])
    if mutate:
        mutate(raw)
    return raw


def _store_for_outcomes(outcomes):
    """Build the retained SQLite revision source that strict donor fixtures use.

    D23/C25: a caller mapping (``{"rows": ...}``) is an unbound in-memory
    source and is diagnostic only.  Positive donor-authority fixtures must
    resolve revisions from an independently retained source; the engineering
    fixture helper materializes the rows into an in-memory SQLite retained
    database (``appearances`` + ``appearance_revisions``), matching the
    pattern already used by the later-revision and export tests below.
    """
    return mf._c25_engineering_sqlite_fixture_store(
        [_row_from_outcome(outcome) for outcome in outcomes.values()])


def _resolve_store_outcomes(store, oids, *, cutoff,
                            league=mr.PRIMARY_LEAGUE["leagueId"],
                            season=None):
    resolved = {}
    for oid in oids:
        day, game, player = str(oid).split("|", 2)
        result = store.resolve_as_of(
            game, player, day, cutoff, league=league,
            season=(season if season is not None
                    else mf.season_for_date(day)),
            require_authoritative=True)
        if result.get("status") != "resolved":
            raise AssertionError(
                f"test store did not resolve {oid} at {cutoff}: "
                f"{result.get('status')}")
        resolved[str(oid)] = result["outcome"]
    return resolved


class _RetainedStoreVerifier:
    """Synthetic reviewable retained-store verifier for D23 contract tests."""

    def __init__(self, store, *, allowed_revision_ids=None,
                 method="synthetic_independent_retained_store_check",
                 reject=False):
        self.store = store
        self.revisions = {
            str(rev["revisionId"]): rev for rev in store.all_revisions()}
        self.allowed = (set(str(item) for item in allowed_revision_ids)
                        if allowed_revision_ids is not None
                        else set(self.revisions))
        self.method = method
        self.reject = bool(reject)
        self.calls = []

    def __call__(self, request):
        self.calls.append(request)
        if self.reject:
            return {"verified": False, "method": self.method,
                    "reason": "synthetic_retained_store_rejected"}
        resolved = request.get("resolvedEntries") or {}
        records = []
        for oid, rec in sorted(resolved.items()):
            rid = str(rec.get("revisionId") or "")
            rev = self.revisions.get(rid)
            if rev is None or rid not in self.allowed:
                return {"verified": False, "method": self.method,
                        "reason": "revision_not_in_retained_store"}
            if str(rec.get("revisionHash") or "") != str(
                    rev.get("bodySha256") or ""):
                return {"verified": False, "method": self.method,
                        "reason": "retained_body_hash_mismatch"}
            records.append({
                "outcomeId": str(oid), "revisionId": rid,
                "revisionHash": str(rec.get("revisionHash")),
            })
        if not records:
            return {"verified": False, "method": self.method,
                    "reason": "no_resolved_entries"}
        record_oids = {item["outcomeId"] for item in records}
        record_revs = {item["revisionId"] for item in records}
        for entry in request.get("entries") or ():
            if not isinstance(entry, dict):
                continue
            oid = str(entry.get("outcomeId") or "")
            rid = str(entry.get("revisionId") or "")
            if oid and oid not in record_oids:
                return {"verified": False, "method": self.method,
                        "reason": "entry_missing_in_resolved"}
            if rid and rid not in record_revs:
                return {"verified": False, "method": self.method,
                        "reason": "entry_revision_mismatch"}
        return {
            "verified": True, "independentVerified": True,
            "method": self.method,
            "sourceDigest": request.get("sourceDigest"),
            "verifiedRevisionIds": sorted(self.allowed),
            "entries": records,
        }


def _mock_block(training_sets, *, cutoff="2025-12-20T23:59:59+00:00",
                head_cutoffs=None, max_inputs=None, synthetic=False,
                per_head_cutoffs=None, block_id="probe"):
    heads = {}
    identities = {}
    head_cutoffs_map = {}
    for kind in ("minutes", "shooting", "counts"):
        training_ids = list(training_sets.get(kind, []))
        head_cutoff = ((per_head_cutoffs or {}).get(kind)
                       or (head_cutoffs or {}).get(kind)
                       or cutoff)
        max_input = ((max_inputs or {}).get(kind)
                     or "2025-12-19T12:00:00+00:00")
        fit_manifest = {
            "trainingOutcomeIds": training_ids,
            "fitInformationCutoff": head_cutoff,
            "maxInputAvailability": max_input,
            "modelVersion": f"{kind}-model-1",
            "syntheticOnly": bool(synthetic),
            "evidenceKind": ("synthetic_fixture_only_not_real_oof"
                             if synthetic else "real"),
        }
        heads[kind] = SimpleNamespace(
            fit_manifest=fit_manifest,
            candidateVersion=f"{kind}-model-1",
            source_version=f"{kind}-source-1",
            synthetic_only=bool(synthetic),
            not_real_evidence=bool(synthetic))
        identities[kind] = {
            "trainingCutoff": head_cutoff,
            "maxInputAvailability": max_input,
            "fitManifestSha256": mce.canonical_sha256(fit_manifest),
            "canonicalArtifactManifestSha256": "a" * 64,
            "evidenceKind": ("synthetic_fixture_only_not_real_oof"
                             if synthetic else "real"),
            "syntheticOnly": bool(synthetic),
            "fitManifestAuthoritative": True,
            "modelVersion": f"{kind}-model-1",
        }
        head_cutoffs_map[kind] = head_cutoff
    block_definition = {
        "blockId": block_id, "fold": 1,
        "validationStart": "2026-01-01", "validationEnd": "2026-01-28",
    }
    block_entry = {
        "available": True, "blockId": block_id, "fold": 1,
        "syntheticOnly": bool(synthetic),
        "evidenceKind": ("synthetic_fixture_only_not_real_oof"
                         if synthetic else "real"),
        "maxHeadCutoff": cutoff,
        "headCutoffs": head_cutoffs_map,
        "heads": heads, "identities": identities,
        "fitManifestSha256s": {
            kind: identities[kind]["fitManifestSha256"]
            for kind in ("minutes", "shooting", "counts")},
    }
    return block_entry, block_definition


class ComposerDonorEvidenceUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture, cls.oids = _fixture_outcomes()

    def test_audit_unknown_time_donor_rejected_authoritative(self):
        oid = self.oids[0]
        fixture_outcome = copy.deepcopy(self.fixture["outcomes"][oid])
        for key in ("revisionKnownFrom", "knownFrom", "revisionAvailableAt"):
            fixture_outcome.pop(key, None)
        fixture_outcome["disciplineVerified"] = False
        block_entry, block_def = _mock_block({
            kind: [oid] for kind in ("minutes", "shooting", "counts")})
        pool, identity = a09d.build_fold_donor_pool(
            {oid: fixture_outcome}, block_entry=block_entry,
            block_definition=block_def,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=True)
        self.assertEqual(len(pool), 0)
        self.assertFalse(identity["available"])
        self.assertFalse(identity["authoritative"])
        self.assertFalse(identity["headTrainingUnionUsed"])
        self.assertTrue(identity.get("reason"))
        self.assertTrue(identity.get("blockers"))
        self.assertEqual(identity.get("ledger"), [])
        self.assertEqual(identity.get("donorCount"), 0)
        # End-to-end RealDonorPool / training-outcome helper enforcement.
        real_pool = mcr.RealDonorPool.from_outcomes(
            {oid: fixture_outcome},
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=True)
        self.assertEqual(len(real_pool), 0)
        self.assertFalse(real_pool.identity["available"])
        self.assertFalse(real_pool.authoritative)
        training_pool = mcr.donor_pool_from_training_outcomes(
            {oid: fixture_outcome},
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=True)
        self.assertEqual(len(training_pool), 0)
        self.assertFalse(training_pool.authoritative)
        report = {}
        self.assertEqual(mc.donor_pool_from_outcomes(
            {oid: fixture_outcome},
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=True, report=report), [])
        self.assertTrue(report["blockers"])
        self.assertFalse(report["authoritative"])

    def test_authoritative_donor_requires_exact_timestamp_and_revision(self):
        oid = self.oids[0]
        clean = _clean_outcome(oid)
        cutoff = "2025-12-20T23:59:59+00:00"
        store = _store_for_outcomes({oid: clean})
        verifier = _RetainedStoreVerifier(store)
        pool = mcr.donor_pool_from_training_outcomes(
            {oid: clean}, scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=True, revision_store=store,
            source_verifier=verifier, cutoff=cutoff)
        self.assertEqual(len(pool), 1)
        self.assertTrue(pool.authoritative)
        self.assertTrue(pool.identity.get("independentSourceVerified"))
        donor = pool.donors[0]
        self.assertEqual(donor["availabilityKind"], "exact_timestamp")
        self.assertTrue(donor["strictEarlierEligible"])
        self.assertTrue(donor["authoritative"])
        self.assertFalse(donor["diagnosticOnly"])
        self.assertEqual(donor["evidenceKind"], "real")
        self.assertTrue(donor["revisionId"])
        self.assertTrue(donor["revisionHash"])
        self.assertTrue(donor.get("sourceVerified"))
        # D23: a caller-only raw outcomes map cannot supply strict authority.
        report = {}
        self.assertEqual(mc.donor_pool_from_outcomes(
            {oid: clean}, scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=True, cutoff=cutoff, report=report), [])
        self.assertFalse(report["authoritative"])
        self.assertIn("missing_independent_donor_source", report["blockers"])
        # Required manifest ledger evidence elements are enforced against the
        # independently resolved retained revision source.
        resolved = _resolve_store_outcomes(store, [oid], cutoff=cutoff)
        base_manifest = mce.build_donor_evidence_manifest(
            resolved, fit_information_cutoff=cutoff,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            membership={"fitOutcomeIds": [oid], "evaluationOutcomeIds": []},
            scope={"leagueId": mr.PRIMARY_LEAGUE["leagueId"],
                   "season": resolved[oid]["season"]},
            model_version="manifest-model-1", embed_outcomes=False)

        def _rehashed(manifest):
            manifest["manifestSha256"] = mce.canonical_sha256({
                key: value for key, value in manifest.items()
                if key != "manifestSha256"})
            return manifest

        def _manifest_with_entry_mutation(mutate):
            manifest = copy.deepcopy(base_manifest)
            mutate(manifest["ledger"][0])
            return _rehashed(manifest)

        for mutate, expected_fragment in (
                (lambda row: (row.pop("revisionId", None),
                              row.pop("revisionProvenance", None)),
                 "revision"),
                (lambda row: (row.pop("revisionHash", None),
                              row.pop("revisionProvenance", None)), "hash"),
                (lambda row: (row.pop("revisionKnownFrom", None),
                              row.pop("revisionAvailableAt", None)),
                 "timestamp"),
                (lambda row: row.update(
                    {"revisionKnownFrom": "2025-10-28"}),
                 "observation_timestamp")):
            with self.subTest(expected=expected_fragment):
                validation = mce.validate_donor_manifest(
                    _manifest_with_entry_mutation(mutate),
                    expected_scoring_weights=dict(mr.PRIMARY_WEIGHTS),
                    expected_model_version="manifest-model-1",
                    evaluation_outcome_ids=[],
                    evaluated_origins=["2026-01-01T00:00:00+00:00"],
                    retained_source=store, source_verifier=verifier,
                    require_authoritative=True)
                self.assertFalse(validation["valid"])
                self.assertFalse(validation["authoritative"])
                self.assertTrue(
                    any(expected_fragment in reason.casefold()
                        for reason in validation["errors"]),
                    validation["errors"])
        # Date-only availability is diagnostic only and cannot claim strict
        # earlier authority.
        dated = _clean_outcome(oid, known="2025-10-28")
        diagnostic = mc.donor_pool_from_outcomes(
            {oid: dated}, scoring_weights=dict(mr.PRIMARY_WEIGHTS))
        self.assertEqual(len(diagnostic), 1)
        self.assertEqual(diagnostic[0]["availabilityKind"], "date_only")
        self.assertFalse(diagnostic[0]["strictEarlierEligible"])
        self.assertFalse(diagnostic[0]["authoritative"])
        self.assertTrue(diagnostic[0]["diagnosticOnly"])
        case = {"origin": "2026-01-01T12:00:00+00:00",
                "targetDate": "2026-01-02"}
        self.assertFalse(mc.donor_available(
            diagnostic[0], case, require_authoritative=True))
        # Equality at origin and fit cutoff boundary.
        self.assertFalse(mc.donor_available(
            donor, {"origin": donor["revisionKnownFrom"],
                    "targetDate": "2026-01-02"},
            require_authoritative=True))
        self.assertTrue(mc.donor_available(
            donor, {"origin": "2025-10-28T12:00:00.000001+00:00",
                    "targetDate": "2026-01-02"},
            require_authoritative=True))
        # Fixture-marked synthetic outcome cannot become authoritative.
        fixture_marked = copy.deepcopy(self.fixture["outcomes"][oid])
        self.assertTrue(mce.collect_fixture_markers(fixture_marked))
        self.assertEqual(mc.donor_pool_from_outcomes(
            {oid: fixture_marked},
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=True), [])

    def test_missing_discipline_active_and_zero_weights(self):
        oid = self.oids[0]
        missing = _clean_outcome(oid)
        missing.pop("disciplineVerified", None)
        for field in ("pf", "tf", "ff"):
            missing["boxScore"].pop(field, None)
        cutoff = "2025-12-20T23:59:59+00:00"
        store = _store_for_outcomes({oid: missing})
        verifier = _RetainedStoreVerifier(store)
        active_report = {}
        active = mc.donor_pool_from_outcomes(
            {oid: missing}, scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=True, revision_store=store,
            source_verifier=verifier, cutoff=cutoff, report=active_report)
        self.assertEqual(active, [])
        self.assertTrue(any("discipline" in reason.casefold()
                            for reason in active_report["blockers"]),
                        active_report["blockers"])
        zero_weights = dict(mr.PRIMARY_WEIGHTS)
        zero_weights["tf"] = 0.0
        zero_weights["ff"] = 0.0
        zero = mc.donor_pool_from_outcomes(
            {oid: missing}, scoring_weights=zero_weights,
            require_authoritative=True, revision_store=store,
            source_verifier=verifier, cutoff=cutoff)
        self.assertEqual(len(zero), 1)
        self.assertTrue(zero[0]["authoritative"])
        self.assertFalse(zero[0]["disciplineRequired"])
        self.assertFalse(zero[0]["disciplineComplete"])
        self.assertEqual(set(zero[0]["disciplineMissingFields"]),
                         {"pf", "tf", "ff"})
        # Under active weights the same row is provisional unverified scoring.
        self.assertFalse(mr.PRIMARY_WEIGHTS.get("tf") == 0)
        # Wrong scoring identity even with zero discipline weights is rejected.
        wrong = copy.deepcopy(missing)
        wrong["scoringVersion"] = mr.PRIMARY_SCORING_VERSION
        self.assertEqual(mc.donor_pool_from_outcomes(
            {oid: wrong}, scoring_weights=zero_weights,
            require_authoritative=True, revision_store=store,
            source_verifier=verifier, cutoff=cutoff), [])

    def test_wrong_model_scoring_scope_identity_rejected(self):
        oid = self.oids[0]
        clean = _clean_outcome(
            oid, scoring_version=mr.PRIMARY_SCORING_VERSION,
            model_version="model-1")
        cutoff = "2025-12-20T23:59:59+00:00"
        store = _store_for_outcomes({oid: clean})
        verifier = _RetainedStoreVerifier(store)

        def _pool(outcome, **kwargs):
            return mc.donor_pool_from_outcomes(
                {oid: outcome}, scoring_weights=dict(mr.PRIMARY_WEIGHTS),
                require_authoritative=True, revision_store=store,
                source_verifier=verifier, cutoff=cutoff, **kwargs)

        self.assertEqual(len(_pool(
            clean, expected_scoring_version=mr.PRIMARY_SCORING_VERSION,
            expected_model_version="model-1")), 1)
        wrong_scoring = copy.deepcopy(clean)
        wrong_scoring["scoringVersion"] = mr.ALTERNATE_SCORING_VERSION
        self.assertEqual(_pool(wrong_scoring), [])
        wrong_model = copy.deepcopy(clean)
        wrong_model["modelVersion"] = "model-2"
        self.assertEqual(_pool(
            wrong_model, expected_model_version="model-1"), [])
        wrong_league = copy.deepcopy(clean)
        wrong_league["league"] = "another-league"
        self.assertEqual(_pool(
            wrong_league,
            scope={"leagueId": mr.PRIMARY_LEAGUE["leagueId"],
                   "season": clean["season"]}), [])
        wrong_season = copy.deepcopy(clean)
        wrong_season["season"] = 1999
        self.assertEqual(_pool(
            wrong_season,
            scope={"leagueId": mr.PRIMARY_LEAGUE["leagueId"],
                   "season": clean["season"]}), [])

    def test_independent_donor_fit_cutoff_min_and_origin_checks(self):
        oid = self.oids[0]
        block_entry, block_def = _mock_block(
            {kind: [oid] for kind in ("minutes", "shooting", "counts")},
            per_head_cutoffs={
                "minutes": "2025-12-20T23:59:59+00:00",
                "shooting": "2025-12-19T00:00:00+00:00",
                "counts": "2025-12-21T23:59:59+00:00"},
            max_inputs={
                "minutes": "2025-12-18T12:00:00+00:00",
                "shooting": "2025-12-19T12:00:00+00:00",
                "counts": "2025-12-20T12:00:00+00:00"})

        def _pool(outcome, entry=block_entry, definition=block_def,
                  **kwargs):
            store = _store_for_outcomes({oid: outcome})
            return a09d.build_fold_donor_pool(
                {oid: outcome}, block_entry=entry, block_definition=definition,
                scoring_weights=dict(mr.PRIMARY_WEIGHTS),
                require_authoritative=True, revision_store=store,
                source_verifier=_RetainedStoreVerifier(store), **kwargs)

        # Effective cutoff is the minimum boundary (minutes maxInput
        # 2025-12-18T12:00), not the maximum head cutoff (2025-12-21).
        accepted = _clean_outcome(oid, known="2025-12-18T12:00:00+00:00")
        pool, identity = _pool(accepted)
        self.assertEqual(len(pool), 1)
        self.assertEqual(identity["fitInformationCutoff"],
                         "2025-12-18T12:00:00+00:00")
        self.assertTrue(identity["cutoffStrictlyBeforeEverySelectedSource"])
        self.assertTrue(identity["cutoffStrictlyBeforeAllEvaluatedOrigins"])
        self.assertTrue(identity["authoritative"])
        self.assertTrue(identity.get("independentSourceVerified"))
        # Known after effective cutoff but before max head cutoff is rejected.
        late = _clean_outcome(oid, known="2025-12-18T12:00:01+00:00")
        pool_late, identity_late = _pool(late)
        self.assertEqual(len(pool_late), 0)
        self.assertFalse(identity_late["available"])
        self.assertTrue(identity_late["blockers"])
        # Same-origin equality against an evaluated case is rejected.
        case = {"caseId": "c1", "outcomeId": "eval-outcome",
                "origin": "2025-12-18T12:00:00+00:00",
                "targetDate": "2026-01-02"}
        pool_eq, identity_eq = _pool(accepted, cases=[case])
        self.assertEqual(len(pool_eq), 0)
        self.assertFalse(identity_eq["available"])
        self.assertTrue(any("origin" in blocker
                            for blocker in identity_eq["blockers"]))
        self.assertFalse(identity_eq["cutoffStrictlyBeforeAllEvaluatedOrigins"])
        # Legacy date-only source fit cutoffs resolve conservatively to the
        # last allowed instant of the UTC day (exact donor observation
        # timestamps remain mandatory); donor availability after that instant
        # is rejected.
        dated_block, dated_def = _mock_block(
            {kind: [oid] for kind in ("minutes", "shooting", "counts")},
            cutoff="2025-12-18", per_head_cutoffs={
                kind: "2025-12-18" for kind in ("minutes", "shooting", "counts")},
            max_inputs={kind: "2025-12-17T12:00:00+00:00"
                        for kind in ("minutes", "shooting", "counts")})
        pool_dated, identity_dated = _pool(
            _clean_outcome(oid, known="2025-10-28T12:00:00+00:00"),
            entry=dated_block, definition=dated_def)
        self.assertEqual(len(pool_dated), 1)
        self.assertTrue(identity_dated["authoritative"])
        self.assertEqual(identity_dated["fitInformationCutoff"],
                         "2025-12-17T12:00:00+00:00")
        self.assertTrue(identity_dated["sourceFitCutoffDateOnly"])
        pool_after, identity_after = _pool(
            _clean_outcome(oid, known="2025-12-17T12:00:01+00:00"),
            entry=dated_block, definition=dated_def)
        self.assertEqual(len(pool_after), 0)
        self.assertFalse(identity_after["available"])

    def test_later_corrected_outcome_uses_earlier_revision_from_store(self):
        oid = self.oids[0]
        day = str(self.fixture["outcomes"][oid]["targetDate"])[:10]
        game = str(self.fixture["outcomes"][oid]["gameId"])
        player = str(self.fixture["outcomes"][oid]["playerId"])
        base_box = copy.deepcopy(self.fixture["outcomes"][oid]["boxScore"])
        early_row = {
            "player": player, "game": game, "date": day,
            "team": "1610612738", "opponent": "1610612747",
            "status": "played", "min": 32.0,
            **copy.deepcopy(base_box),
            "disciplineVerified": True, "starter": True,
            "known_from": "2025-10-28T12:00:00+00:00",
        }
        early_row["pts"] = 16
        early_row["fgm"] = 6
        early_row["fg3m"] = 2
        early_row["ftm"] = 2
        late_row = copy.deepcopy(early_row)
        late_row.update({
            "fgm": 8, "fg3m": 3, "ftm": 2, "pts": 21,
            "known_from": "2025-12-28T12:00:00+00:00",
        })
        store = mf._c25_engineering_sqlite_fixture_store(payload={
            "appearance_revisions": [dict(
                early_row, current=False,
                sourceTable="appearance_revisions")],
            "appearances": [dict(late_row, current=True)],
        })
        # Current outcome map contains the later corrected line available
        # after the donor cutoff.
        current = _clean_outcome(
            oid, known="2025-12-28T12:00:00+00:00",
            revision_id="appearances:current-late")
        current["boxScore"]["fgm"] = 8
        current["boxScore"]["fg3m"] = 3
        current["boxScore"]["pts"] = 21
        current["boxScore"]["fga"] = 12
        current["boxScore"]["fg3a"] = 5
        block_entry, block_def = _mock_block({
            kind: [oid] for kind in ("minutes", "shooting", "counts")})
        pool, identity = a09d.build_fold_donor_pool(
            {oid: current}, block_entry=block_entry,
            block_definition=block_def,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=True, revision_store=store,
            source_verifier=_RetainedStoreVerifier(store))
        self.assertEqual(len(pool), 1)
        donor = pool.donors[0]
        self.assertEqual(donor["line"]["pts"], 16)
        self.assertEqual(donor["revisionKnownFrom"],
                         "2025-10-28T12:00:00+00:00")
        self.assertTrue(str(donor["revisionId"]).startswith(
            "appearance_revisions:"))
        self.assertEqual(donor["resolutionSource"],
                         "frozen_outcome_revision_store_as_of_cutoff")
        self.assertNotIn("appearances:current-late",
                         str(donor["revisionId"]))
        self.assertEqual(identity["donorCount"], 1)
        self.assertTrue(identity["cutoffStrictlyBeforeAllEvaluatedOrigins"])
        self.assertTrue(identity.get("independentSourceVerified"))
        self.assertTrue(donor.get("sourceVerified"))
        # Ledger persists compact references, not raw duplicated lines.
        ledger_entry = identity["ledger"][0]
        self.assertEqual(ledger_entry["revisionKnownFrom"],
                         "2025-10-28T12:00:00+00:00")
        self.assertTrue(ledger_entry["revisionId"].startswith(
            "appearance_revisions:"))
        self.assertTrue(ledger_entry["lineSha256"])
        self.assertNotIn("line", ledger_entry)

    def test_disjoint_head_training_intersection_and_contamination(self):
        first, second = self.oids[0], self.oids[1]
        outcomes = {
            first: _clean_outcome(first),
            second: _clean_outcome(second),
        }
        store = _store_for_outcomes(outcomes)
        verifier = _RetainedStoreVerifier(store)
        block_entry, block_def = _mock_block({
            "minutes": [first, second],
            "shooting": [second],
            "counts": [first, second],
        })
        pool, identity = a09d.build_fold_donor_pool(
            outcomes, block_entry=block_entry, block_definition=block_def,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=True, revision_store=store,
            source_verifier=verifier)
        self.assertEqual(len(pool), 1)
        self.assertEqual(pool.donors[0]["outcomeId"], second)
        self.assertTrue(pool.donors[0].get("sourceVerified"))
        self.assertTrue(identity.get("independentSourceVerified"))
        self.assertEqual(identity["headTrainingIntersectionCount"], 1)
        self.assertFalse(identity["headTrainingUnionUsed"])
        self.assertEqual(identity["headTrainingUnionCount"], 2)
        self.assertNotIn(first, {entry["outcomeId"]
                                 for entry in identity["ledger"]})
        # Disjoint head memberships -> explicit missing shared donor set, no
        # silent union fallback.
        empty_block, empty_def = _mock_block({
            "minutes": [first],
            "shooting": [second],
            "counts": [first, second],
        })
        empty_pool, empty_identity = a09d.build_fold_donor_pool(
            outcomes, block_entry=empty_block, block_definition=empty_def,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=True, revision_store=store,
            source_verifier=verifier)
        self.assertEqual(len(empty_pool), 0)
        self.assertFalse(empty_identity["available"])
        self.assertEqual(empty_identity["reason"],
                         "empty_head_training_intersection")
        self.assertTrue(empty_identity["missingSharedDonorSet"])
        self.assertFalse(empty_identity["headTrainingUnionUsed"])
        self.assertEqual(empty_identity["donorCount"], 0)
        # Heldout/evaluated ID contamination in head training membership.
        contaminated_def = dict(block_def)
        contaminated_def["validationStart"] = "2025-10-27"
        contaminated_def["validationEnd"] = "2025-10-27"
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.build_fold_donor_pool(
                outcomes, block_entry=block_entry,
                block_definition=contaminated_def,
                scoring_weights=dict(mr.PRIMARY_WEIGHTS),
                require_authoritative=True, revision_store=store,
                source_verifier=verifier)
        self.assertEqual(ctx.exception.code, "same_block_fit_leakage")

    def test_independent_donor_manifest_validated_and_union_only_with_manifest(self):
        first, second = self.oids[0], self.oids[1]
        clean = {
            first: _clean_outcome(first),
            second: _clean_outcome(second),
        }
        cutoff = "2025-12-20T23:59:59+00:00"
        store = _store_for_outcomes(clean)
        verifier = _RetainedStoreVerifier(store)
        resolved = _resolve_store_outcomes(
            store, [first, second], cutoff=cutoff)
        block_entry, block_def = _mock_block({
            "minutes": [first], "shooting": [second],
            "counts": [first, second]})
        eval_id = "2099-01-01|GX|PX"
        manifest = mce.build_donor_evidence_manifest(
            resolved, fit_information_cutoff=cutoff,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            membership={"fitOutcomeIds": [first, second],
                        "evaluationOutcomeIds": [eval_id]},
            scope={"leagueId": mr.PRIMARY_LEAGUE["leagueId"],
                   "season": resolved[first]["season"]},
            model_version="manifest-model-1", embed_outcomes=True)
        self.assertTrue(mce.collect_fixture_markers(manifest) == [])
        pool, identity = a09d.build_fold_donor_pool(
            clean, block_entry=block_entry, block_definition=block_def,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=True, donor_manifest=manifest,
            revision_store=store, source_verifier=verifier,
            expected_model_version="manifest-model-1")
        self.assertEqual(len(pool), 2)
        self.assertTrue(identity["authoritative"])
        self.assertTrue(identity.get("independentSourceVerified"))
        self.assertTrue(identity["independentDonorManifestUsed"])
        self.assertEqual(identity["manifestSha256"],
                         manifest["manifestSha256"])
        self.assertEqual(identity["sourceType"],
                         "independently_declared_earlier_donor_manifest")
        self.assertEqual(len(identity["ledger"]), 2)
        # Invalid manifests are explicitly rejected, never silently unioned.
        cases = []
        tampered = copy.deepcopy(manifest)
        tampered["donorOutcomeIds"] = []
        cases.append(("donor_manifest_hash_mismatch", tampered,
                      "manifest-model-1", mr.PRIMARY_WEIGHTS))
        fixture_manifest = copy.deepcopy(manifest)
        fixture_manifest["evidenceKind"] = "synthetic_fixture"
        fixture_manifest["syntheticOnly"] = True
        fixture_manifest["manifestSha256"] = mce.canonical_sha256(
            {key: value for key, value in fixture_manifest.items()
             if key != "manifestSha256"})
        cases.append(("fixture_marker_rejected", fixture_manifest,
                      "manifest-model-1", mr.PRIMARY_WEIGHTS))
        dated = copy.deepcopy(manifest)
        dated["fitInformationCutoff"] = "2025-12-20"
        dated["donorFitInformationCutoff"] = "2025-12-20"
        dated["manifestSha256"] = mce.canonical_sha256(
            {key: value for key, value in dated.items()
             if key != "manifestSha256"})
        cases.append(("date_only_cutoff_non_authoritative", dated,
                      "manifest-model-1", mr.PRIMARY_WEIGHTS))
        wrong_scoring = copy.deepcopy(manifest)
        wrong_scoring["scoringConfig"]["scoringVersion"] = "wrong-version"
        wrong_scoring["manifestSha256"] = mce.canonical_sha256(
            {key: value for key, value in wrong_scoring.items()
             if key != "manifestSha256"})
        cases.append(("scoring_version_mismatch", wrong_scoring,
                      "manifest-model-1", mr.PRIMARY_WEIGHTS))
        overlap = copy.deepcopy(manifest)
        overlap["membership"]["evaluationOutcomeIds"] = [first]
        overlap["membership"]["disjointFromEvaluation"] = False
        overlap["manifestSha256"] = mce.canonical_sha256(
            {key: value for key, value in overlap.items()
             if key != "manifestSha256"})
        cases.append(("donor_evaluation_membership_overlap", overlap,
                      "manifest-model-1", mr.PRIMARY_WEIGHTS))
        cases.append(("model_version_mismatch", manifest,
                      "wrong-model", mr.PRIMARY_WEIGHTS))
        cases.append(("scoring_version_mismatch", manifest,
                      "manifest-model-1", dict(mr.ALTERNATE_WEIGHTS)))
        for expected_code, bad_manifest, model, weights in cases:
            with self.subTest(expected=expected_code):
                with self.assertRaises(a09d.A09DEvidenceError) as ctx:
                    a09d.build_fold_donor_pool(
                        clean, block_entry=block_entry,
                        block_definition=block_def,
                        scoring_weights=dict(weights),
                        require_authoritative=True,
                        donor_manifest=bad_manifest,
                        revision_store=store, source_verifier=verifier,
                        expected_model_version=model)
                details = ctx.exception.details or {}
                errors = details.get("errors") or []
                self.assertTrue(
                    expected_code in ctx.exception.code
                    or any(expected_code in str(item) for item in errors),
                    (ctx.exception.code, errors[:8]))

    def test_manifest_compact_references_resolve_from_store_and_not_latest(self):
        oid = self.oids[0]
        clean = _clean_outcome(oid)
        cutoff = "2025-12-20T23:59:59+00:00"
        store = _store_for_outcomes({oid: clean})
        verifier = _RetainedStoreVerifier(store)
        resolved = _resolve_store_outcomes(store, [oid], cutoff=cutoff)
        manifest = mce.build_donor_evidence_manifest(
            resolved, fit_information_cutoff=cutoff,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            membership={"fitOutcomeIds": [oid],
                        "evaluationOutcomeIds": []},
            scope={"leagueId": mr.PRIMARY_LEAGUE["leagueId"],
                   "season": resolved[oid]["season"]},
            model_version="manifest-model-1", embed_outcomes=False)
        self.assertNotIn("outcome", manifest["ledger"][0])
        block_entry, block_def = _mock_block({
            "minutes": [oid], "shooting": [oid], "counts": [oid]})
        pool, identity = a09d.build_fold_donor_pool(
            {oid: clean}, block_entry=block_entry,
            block_definition=block_def,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=True, donor_manifest=manifest,
            revision_store=store, source_verifier=verifier,
            expected_model_version="manifest-model-1")
        self.assertEqual(len(pool), 1)
        self.assertTrue(identity["authoritative"])
        self.assertTrue(identity.get("independentSourceVerified"))
        # Later-corrected current row neither replaces nor corrupts the
        # retained earlier revision selected by the manifest ledger.
        altered = copy.deepcopy(clean)
        altered["boxScore"]["fgm"] = 9
        altered["boxScore"]["fg3m"] = 3
        altered["boxScore"]["ftm"] = 2
        altered["boxScore"]["pts"] = 23
        altered["boxScore"]["fga"] = 14
        altered["boxScore"]["fg3a"] = 5
        pool_altered, identity_altered = a09d.build_fold_donor_pool(
            {oid: altered}, block_entry=block_entry,
            block_definition=block_def,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=True, donor_manifest=manifest,
            revision_store=store, source_verifier=verifier,
            expected_model_version="manifest-model-1")
        self.assertEqual(len(pool_altered), 1)
        self.assertEqual(pool_altered.donors[0]["line"]["pts"],
                         resolved[oid]["boxScore"]["pts"])
        self.assertTrue(identity_altered["authoritative"])
        # A changed/tampered manifest line reference cannot match the retained
        # source body and is rejected.
        tampered = copy.deepcopy(manifest)
        tampered["ledger"][0]["lineSha256"] = mce.canonical_sha256(
            altered["boxScore"])
        tampered["manifestSha256"] = mce.canonical_sha256(
            {key: value for key, value in tampered.items()
             if key != "manifestSha256"})
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.build_fold_donor_pool(
                {oid: altered}, block_entry=block_entry,
                block_definition=block_def,
                scoring_weights=dict(mr.PRIMARY_WEIGHTS),
                require_authoritative=True, donor_manifest=tampered,
                revision_store=store, source_verifier=verifier,
                expected_model_version="manifest-model-1")
        details = ctx.exception.details or {}
        self.assertTrue(
            "donor_line_hash_mismatch" in ctx.exception.code
            or any("donor_line_hash_mismatch" in str(item)
                   for item in (details.get("errors") or [])),
            (ctx.exception.code, details.get("errors")))

    def test_synthetic_fixture_and_genuine_structure_modes(self):
        oid = self.oids[0]
        fixture_outcome = copy.deepcopy(self.fixture["outcomes"][oid])
        self.assertTrue(mce.collect_fixture_markers(fixture_outcome))
        block_entry, block_def = _mock_block(
            {kind: [oid] for kind in ("minutes", "shooting", "counts")},
            synthetic=True)
        strict_pool, strict_identity = a09d.build_fold_donor_pool(
            {oid: fixture_outcome}, block_entry=block_entry,
            block_definition=block_def,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=True)
        self.assertEqual(len(strict_pool), 0)
        self.assertFalse(strict_identity["available"])
        self.assertFalse(strict_identity["authoritative"])
        self.assertTrue(strict_identity["syntheticOnly"])
        self.assertTrue(strict_identity["fixtureMarkers"])
        diagnostic_pool, diagnostic_identity = a09d.build_fold_donor_pool(
            {oid: fixture_outcome}, block_entry=block_entry,
            block_definition=block_def,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=False)
        self.assertGreater(len(diagnostic_pool), 0)
        self.assertFalse(diagnostic_identity["authoritative"])
        self.assertTrue(diagnostic_identity["diagnosticOnly"])
        self.assertTrue(diagnostic_identity["syntheticOnly"])
        self.assertTrue(diagnostic_identity["fixtureMarkers"])
        self.assertIn("diagnostic", diagnostic_identity["strictEarlierRule"])
        # Diagnostic fixture donors never advertise strict authority.
        self.assertFalse(any(donor.get("authoritative") is True
                             for donor in diagnostic_pool.donors))
        # Clean genuine-structure row works in strict and diagnostic modes.
        clean = _clean_outcome(oid)
        clean_store = _store_for_outcomes({oid: clean})
        clean_block, clean_def = _mock_block(
            {kind: [oid] for kind in ("minutes", "shooting", "counts")})
        strict_clean_pool, strict_clean_id = a09d.build_fold_donor_pool(
            {oid: clean}, block_entry=clean_block,
            block_definition=clean_def,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=True, revision_store=clean_store,
            source_verifier=_RetainedStoreVerifier(clean_store))
        self.assertEqual(len(strict_clean_pool), 1)
        self.assertTrue(strict_clean_id["authoritative"])
        self.assertTrue(strict_clean_id.get("independentSourceVerified"))
        self.assertFalse(strict_clean_id["diagnosticOnly"])
        self.assertFalse(strict_clean_id["fixtureMarkers"])

    def test_authoritative_arm_cannot_consume_diagnostic_pool(self):
        oid = self.oids[0]
        fixture_outcome = copy.deepcopy(self.fixture["outcomes"][oid])
        diagnostic_pool = mcr.RealDonorPool.from_outcomes(
            {oid: fixture_outcome},
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=False)
        self.assertFalse(diagnostic_pool.authoritative)
        self.assertTrue(diagnostic_pool.identity["diagnosticOnly"])
        with self.assertRaises(mc.ComponentUnavailableError) as ctx:
            mc.ComponentsCandidate(
                minutes_head=mc.FixtureMinutesHead(),
                shooting_head=mc.FixtureShootingHead(),
                counts_head=mc.FixtureCountsHead(),
                donors=diagnostic_pool, candidate_id="c23a-test",
                candidate_version="1", evidence_kind="fixture_mock",
                training_cutoff="2027-01-02",
                donor_identity=diagnostic_pool.identity,
                require_authoritative=True)
        self.assertEqual(ctx.exception.code, "NON_AUTHORITATIVE_DONOR_POOL")
        minimal_block = {
            "available": True, "blockId": "fold_1",
            "heads": {}, "identities": {}}
        with self.assertRaises(a09d.A09DEvidenceError) as ctx2:
            a09d.build_a09d_fold_candidates(
                minimal_block, donor_pool=diagnostic_pool,
                donor_identity=diagnostic_pool.identity,
                arm_ids=["independent_heads__combined"],
                require_authoritative=True)
        self.assertEqual(ctx2.exception.code, "non_authoritative_donor_pool")
        # A strict pool with no authoritative donor gives no usable candidates.
        unavailable_pool = mcr.RealDonorPool.from_outcomes(
            {oid: fixture_outcome},
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=True)
        candidates, summary = a09d.build_a09d_fold_candidates(
            minimal_block, donor_pool=unavailable_pool,
            donor_identity=unavailable_pool.identity,
            arm_ids=["independent_heads__combined"],
            require_authoritative=True)
        self.assertEqual(candidates, {})
        self.assertFalse(summary["available"])
        self.assertTrue(summary.get("reason"))

    def test_revision_store_can_be_supplied_as_outcomes_source(self):
        oid = self.oids[0]
        clean = _clean_outcome(oid)
        day = str(clean["targetDate"])[:10]
        row = {
            "player": clean["playerId"], "game": clean["gameId"], "date": day,
            "team": clean.get("team"), "opponent": clean.get("opponent"),
            "status": "played", "min": clean["minutes"],
            **copy.deepcopy(clean["boxScore"]),
            "disciplineVerified": True, "starter": True,
            "known_from": clean["revisionKnownFrom"],
        }
        store = mf._c25_engineering_sqlite_fixture_store([row])
        block_entry, block_def = _mock_block({
            kind: [oid] for kind in ("minutes", "shooting", "counts")})
        pool, identity = a09d.build_fold_donor_pool(
            store, block_entry=block_entry, block_definition=block_def,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=True,
            source_verifier=_RetainedStoreVerifier(store))
        self.assertEqual(len(pool), 1)
        self.assertTrue(identity["authoritative"])
        self.assertTrue(identity.get("independentSourceVerified"))
        self.assertEqual(
            pool.donors[0]["resolutionSource"],
            "frozen_outcome_revision_store_as_of_cutoff")

    def test_shared_cutoff_contract_helpers(self):
        combo = mce.combine_source_cutoff_boundaries([
            {"name": "a", "cutoff": "2025-12-20T00:00:00+00:00",
             "maxInputAvailability": "2025-12-18T12:00:00+00:00"},
            {"name": "b", "cutoff": "2025-12-19T00:00:00+00:00"},
        ], require_exact=True)
        self.assertTrue(combo["valid"])
        self.assertEqual(combo["cutoff"]["boundary"],
                         "2025-12-18T12:00:00+00:00")
        equality = mce.validate_cutoff_before_origins(
            combo["cutoff"], ["2025-12-18T12:00:00+00:00"])
        self.assertFalse(equality["valid"])
        self.assertEqual(equality["reason"], "same_origin_equality")
        later = mce.validate_cutoff_before_origins(
            combo["cutoff"], ["2026-01-01T00:00:00+00:00"])
        self.assertTrue(later["valid"])
        self.assertFalse(mce.classify_availability("2025-12-18")[
            "strictEarlierEligible"])
        self.assertTrue(mce.classify_availability(
            "2025-12-18T12:00:00+00:00")["strictEarlierEligible"])
        # Helpers are JSON-safe for downstream ledger persistence.
        json.dumps(combo, sort_keys=True)
        json.dumps(equality, sort_keys=True)


class _UnavailableShootingHead:
    """Real-shaped adapter whose predict_fragment fails to force fallback."""

    def __init__(self, fit_manifest, source_version):
        self.fit_manifest = copy.deepcopy(fit_manifest)
        self.source_version = str(source_version)
        self.candidateVersion = str(source_version)
        self.synthetic_only = True
        self.not_real_evidence = True

    def predict_fragment(self, case, exposure, **kwargs):
        raise mc.ComponentUnavailableError(
            "synthetic forced shooting fallback", code="SHOOTING_UNAVAILABLE")


class ComposerDonorExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = Path(tempfile.mkdtemp(prefix="c23a-export-test-"))
        cls.bundle_root = cls._tmp / "bundle"
        cls.bundle = a09d.build_synthetic_matched_head_bundle(
            cls.bundle_root, draw_count=4, minutes_draw_count=4,
            execution_timestamp="2026-12-22T13:27:41+00:00",
            generated_at_utc="2026-12-22T13:27:41+00:00",
            overwrite=True, fast=True, tuning_configs=((15, 40),),
            minimum_rows=1)
        cls.dataset = mf.read_feature_dataset(cls.bundle_root / "dataset")
        cls.corrected = json.loads(
            (cls.bundle_root / "corrected_manifest.json").read_text())
        cls.common = a09d.build_common_case_manifest(
            cls.dataset["cases"], corrected_manifest=cls.corrected,
            evidence_kind=a09d.SYNTHETIC_EVIDENCE_KIND, synthetic_only=True,
            generated_at_utc="2026-12-22T13:27:41+00:00",
            max_dates_per_block=1, max_cases_per_date_role=1,
            max_cases_per_block=4)
        cls.fold_bundle = a09d.load_a09d_fold_heads(
            cls.bundle_root / "minutes", cls.bundle_root / "shooting",
            cls.bundle_root / "counts", allow_synthetic_fixture=True,
            require_authoritative=False)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def _compose_and_export(self, directory, *, fallback_bundle=None,
                            fallback_mode="exclude"):
        result = a09d.run_a09d_composition(
            self.dataset["cases"], self.dataset["outcomes"],
            fold_bundle=fallback_bundle or self.fold_bundle,
            common_manifest=self.common,
            blocks=["fold_1"], arm_ids=["independent_heads__combined"],
            draw_count=4, min_oof_rows=30, min_donor_rows=12,
            allow_synthetic_fixture=True, auto_synthetic_comparator=True,
            fallback_mode=fallback_mode,
            generated_at_utc="2026-12-22T13:27:41+00:00",
            execution_timestamp="2026-12-22T13:27:41+00:00")
        exported = a09d.export_a09d_result(
            result, directory, outcomes=self.dataset["outcomes"],
            overwrite=True, generated_at_utc="2026-12-22T13:27:41+00:00")
        return result, exported

    def test_export_donor_ledger_and_fallback_binding_alternate_rescore(self):
        # Force an explicit empirical-donor fallback by making the shooting
        # head unavailable, while keeping the donor pool and head manifests
        # valid for the synthetic diagnostic contract.
        bundle = dict(self.fold_bundle)
        bundle["blocks"] = dict(self.fold_bundle["blocks"])
        entry = dict(self.fold_bundle["blocks"]["fold_1"])
        entry["heads"] = dict(entry["heads"])
        entry["heads"]["shooting"] = _UnavailableShootingHead(
            entry["heads"]["shooting"].fit_manifest,
            entry["heads"]["shooting"].source_version)
        bundle["blocks"]["fold_1"] = entry
        export_dir = self._tmp / "export_fallback"
        result, exported = self._compose_and_export(
            export_dir, fallback_bundle=bundle,
            fallback_mode="empirical_donor")
        # Donor evidence is persisted in result/export compact ledgers.
        self.assertIn("donorEvidence", result)
        self.assertIn("fold_1", result["donorEvidence"])
        donor_identity = result["donorEvidence"]["fold_1"]["identity"]
        self.assertEqual(donor_identity["ledgerVersion"],
                         mce.DONOR_LEDGER_VERSION)
        self.assertTrue(result["donorEvidence"]["fold_1"]["ledger"])
        manifest = json.loads(
            (export_dir / "export_manifest.json").read_text())
        self.assertEqual(manifest["exportVersion"], a09d.A09D_EXPORT_VERSION)
        self.assertIn("donorEvidence", manifest)
        self.assertEqual(manifest["donorLedgerVersion"],
                         mce.DONOR_LEDGER_VERSION)
        block_source = manifest["artifactIdentities"]["donorSources"]["fold_1"]
        self.assertEqual(block_source["ledgerVersion"],
                         mce.DONOR_LEDGER_VERSION)
        self.assertTrue(block_source["ledger"])
        self.assertEqual(block_source["ledgerSha256"],
                         mce.canonical_sha256(block_source["ledger"]))
        self.assertEqual(block_source["headTrainingUnionUsed"], False)
        self.assertTrue(block_source["cutoffStrictlyBeforeAllEvaluatedOrigins"])
        # Verify default accepts the new complete donor evidence as verified.
        report = a09d.verify_a09d_export(export_dir)
        self.assertTrue(report["valid"])
        self.assertEqual(report["donorEvidenceValidation"]["status"],
                         "verified")
        self.assertTrue(report["donorEvidenceValidation"]["complete"])
        self.assertTrue(report["checks"]["donorEvidenceComplete"])
        # Fallback rows explicitly bind the approved donor source identity.
        loaded = a09d.load_a09d_arm_export(
            export_dir, "independent_heads__combined")
        fallback_rows = [row for row in loaded["records"]
                         if row["status"] == "fallback"]
        self.assertGreater(len(fallback_rows), 0)
        expected_hash = mce.canonical_sha256(block_source)
        for row in fallback_rows:
            meta = row["fallbackMetadata"]
            binding = row["donorEvidenceBinding"]
            self.assertEqual(meta["donorIdentitySha256"], expected_hash)
            self.assertEqual(binding["donorIdentitySha256"], expected_hash)
            self.assertEqual(meta["donorLedgerSha256"],
                             block_source["ledgerSha256"])
            self.assertEqual(meta["donorAuthoritative"], False)
            self.assertIn("donorSourceIdentity", meta)
            self.assertEqual(len(row["boxScoreDraws"]["pts"]), 4)
            self.assertEqual(len(row["minutesDraws"]), 4)
            # Alternate scoring rescore from coherent complete box lines.
            fields = {
                field: np.asarray(row["boxScoreDraws"][field], dtype=np.int64)
                for field in mc.BOX_FIELDS}
            minutes = np.asarray(row["minutesDraws"], dtype=float)
            alt = np.asarray(sl.score_box_arrays(
                fields, mr.ALTERNATE_WEIGHTS, minutes=minutes),
                dtype=float)
            np.testing.assert_allclose(
                alt, np.asarray(row["scoreDrawsAlternate"], dtype=float),
                atol=1e-9)
            self.assertTrue(all(np.isfinite(alt)))
        with self.assertRaises(a09d.A09DEvidenceError):
            a09d.verify_a09d_export(export_dir, require_authoritative=True)

    def test_legacy_incomplete_manifest_validated_diagnostic_only(self):
        source_dir = self._tmp / "export_complete_for_legacy"
        self._compose_and_export(source_dir)
        self.assertTrue(a09d.verify_a09d_export(
            source_dir)["donorEvidenceValidation"]["complete"])
        legacy_dir = self._tmp / "export_legacy_incomplete"
        if legacy_dir.exists():
            shutil.rmtree(legacy_dir)
        shutil.copytree(source_dir, legacy_dir)
        manifest_path = legacy_dir / "export_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["exportVersion"] = "goal-corrective-a09d-export-1"
        manifest.pop("donorEvidence", None)
        manifest.pop("donorEvidenceContractVersion", None)
        manifest.pop("donorLedgerVersion", None)
        manifest["artifactIdentities"].pop("donorSources", None)
        manifest["blockCoverage"]["fold_1"].pop("donor", None)
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        # Downgrade arm manifest too and recompute its summary hash.
        arm_dir = legacy_dir / "arms" / "independent_heads__combined"
        arm_manifest_path = arm_dir / "arm_manifest.json"
        arm_manifest = json.loads(arm_manifest_path.read_text())
        arm_manifest["armManifestVersion"] = \
            "goal-corrective-a09d-arm-manifest-1"
        arm_manifest.pop("donorEvidence", None)
        arm_manifest.pop("donorEvidenceContractVersion", None)
        arm_manifest.pop("donorLedgerVersion", None)
        arm_manifest["artifactIdentities"].pop("donorSources", None)
        arm_manifest_path.write_text(
            json.dumps(arm_manifest, indent=2, sort_keys=True) + "\n")
        # Recompute arm manifest summary hash and all checksums.
        manifest["arms"]["independent_heads__combined"]["armManifest"][
            "sha256"] = a09d._sha256_file(arm_manifest_path)
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        a09d._write_sha256sums(arm_dir)
        a09d._write_sha256sums(legacy_dir)
        # Non-authoritative legacy/incomplete export is diagnostic-only but
        # default verification reports the legacy status instead of claiming
        # current donor evidence completeness.
        report = a09d.verify_a09d_export(legacy_dir)
        self.assertTrue(report["valid"])
        self.assertEqual(
            report["donorEvidenceValidation"]["status"],
            "legacy_incomplete_diagnostic")
        self.assertFalse(report["donorEvidenceValidation"]["complete"])
        self.assertFalse(report["checks"]["donorEvidenceComplete"])
        # A legacy manifest claiming authority without donor evidence fails.
        for key, value in (
                ("authoritative", True), ("syntheticOnly", False),
                ("notRealEvidence", False), ("evidenceKind", "real_oof")):
            manifest[key] = value
            arm_manifest[key] = value
        arm_manifest_path.write_text(
            json.dumps(arm_manifest, indent=2, sort_keys=True) + "\n")
        manifest["arms"]["independent_heads__combined"]["armManifest"][
            "sha256"] = a09d._sha256_file(arm_manifest_path)
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        a09d._write_sha256sums(arm_dir)
        a09d._write_sha256sums(legacy_dir)
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.verify_a09d_export(legacy_dir)
        self.assertEqual(ctx.exception.code,
                         "legacy_incomplete_donor_manifest")

    def test_main_strict_authoritative_unavailable(self):
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.run_a09d_composition(
                self.dataset["cases"], self.dataset["outcomes"],
                fold_bundle=self.fold_bundle, common_manifest=self.common,
                blocks=["fold_1"],
                arm_ids=["independent_heads__combined"], draw_count=4,
                allow_synthetic_fixture=True,
                require_authoritative=True,
                generated_at_utc="2026-12-22T13:27:41+00:00",
                execution_timestamp="2026-12-22T13:27:41+00:00")
        self.assertEqual(ctx.exception.code, "non_authoritative_fit")
        # Strict helper reports no authoritative donors for synthetic heads.
        entry = self.fold_bundle["blocks"]["fold_1"]
        block_def = next(item for item in self.common["blockDefinitions"]
                         if item["blockId"] == "fold_1")
        pool, identity = a09d.build_fold_donor_pool(
            self.dataset["outcomes"], block_entry=entry,
            block_definition=block_def,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            require_authoritative=True,
            cases=self.dataset["cases"])
        self.assertEqual(len(pool), 0)
        self.assertFalse(identity["available"])
        self.assertFalse(identity["authoritative"])
        self.assertTrue(identity["blockers"])


# Ml residual evidence c23b

class ResidualEvidenceSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = mco.build_synthetic_fold_fixture(players_per_date=1)
        cls.outcomes = cls.fixture["outcomes"]
        cls.cases = cls.fixture["cases"]
        cls.cases_by_id = {str(c["caseId"]): c for c in cls.cases}
        cls.primary_weights = dict(mr.PRIMARY_WEIGHTS)
        cls.scoring_version = model_module.scoring_version(cls.primary_weights)
        cls.outcome_id = sorted(cls.outcomes)[0]
        cls.case = next(
            c for c in cls.cases
            if c.get("outcomeId") == cls.outcome_id
            and c.get("originLeadOffsetDays") == 1)
        cls.other_case = next(
            c for c in cls.cases
            if c.get("outcomeId") == cls.outcome_id
            and c.get("originLeadOffsetDays") == 3)
        cls.current_origin = "2025-12-20T12:00:00+00:00"
        cls.current_cutoff = "2025-12-19T12:00:00+00:00"

    def _raw(self, case=None, outcome_id=None, box=None, minutes=None,
             **overrides):
        case = case or self.case
        outcome_id = outcome_id or self.outcome_id
        raw = {
            "armId": "independent_heads__combined",
            "caseId": case["caseId"],
            "outcomeId": outcome_id,
            "gameId": case.get("gameId"),
            "playerId": case.get("playerId"),
            "origin": case.get("origin"),
            "targetDate": case.get("targetDate"),
            "fold": 1,
            "outOfFold": True,
            "status": "usable",
            "scoringVersion": self.scoring_version,
            "featureVersion": mf.FEATURE_VERSION,
            "box": copy.deepcopy(box or {
                "pts": [1, 2],
                "oreb": [1, 1],
                "dreb": [0, 1],
                "ast": [0, 1],
                "stl": [0, 0],
                "blk": [0, 0],
                "tov": [0, 1],
            }),
            "minutes": list(minutes or [20, 30]),
            "artifactIdentities": {
                "candidateFitManifestSha256": "a" * 64,
                "headFitManifestSha256": {
                    kind: "b" * 64
                    for kind in ("minutes", "shooting", "counts")},
                "headArtifactManifestSha256": {
                    kind: "c" * 64
                    for kind in ("minutes", "shooting", "counts")},
            },
            "cutoffValidation": {
                "valid": True,
                "headEvidence": {
                    kind: {
                        "fitInformationCutoff": "2025-10-19T00:00:00+00:00",
                        "maxInputAvailability": "2025-10-18T12:00:00+00:00",
                        "cutoffStrictlyBeforeOrigin": True,
                        "evaluatedOutcomeDisjoint": True,
                    } for kind in ("minutes", "shooting", "counts")},
            },
        }
        raw.update(overrides)
        return raw

    def _real_outcome(self, outcome_id=None):
        outcome_id = outcome_id or self.outcome_id
        outcome = copy.deepcopy(self.outcomes[outcome_id])
        outcome.pop("gradingFinal", None)
        outcome["source"] = "recorded_appearance_revision"
        outcome["authoritative"] = True
        outcome["revisionId"] = f"revision:{outcome_id}"
        outcome["bodySha256"] = "d" * 64
        return outcome

    def _build(self, raws, outcomes=None, **kwargs):
        params = dict(
            current_block_id="fold_2",
            current_fold_number=2,
            current_earliest_origin=self.current_origin,
            current_fit_information_cutoff=self.current_cutoff,
            scoring_weights=self.primary_weights,
            scoring_version=self.scoring_version,
            feature_version=mf.FEATURE_VERSION,
            model_version=a09d.A09D_CANDIDATE_VERSION,
        )
        params.update(kwargs)
        return a09d.build_earlier_oof_residual_rows(
            raws, self.cases_by_id,
            outcomes if outcomes is not None else self.outcomes, **params)

    def test_missing_timestamp_probe_no_real_residual_or_strict_claim(self):
        # Exact audit reproduction: missing known-time keys/minutesTarget with
        # finite [1,2] channel arrays and [20,30] minutes, fold 2 origin
        # 2025-12-20 12:00Z.
        outcome = copy.deepcopy(self.outcomes[self.outcome_id])
        for key in ("revisionKnownFrom", "knownFrom", "revisionAvailableAt",
                    "revisionProvenance", "minutesTarget"):
            outcome.pop(key, None)
        raw = self._raw(
            box={
                "pts": [1, 2], "oreb": [1, 2], "dreb": [1, 2],
                "ast": [1, 2], "stl": [1, 2], "blk": [1, 2],
                "tov": [1, 2],
            },
            minutes=[20, 30])
        # Minimal self-asserted entry (no artifact/fit binding).
        rows, identity = self._build(
            {self.case["caseId"]: raw}, outcomes={self.outcome_id: outcome})
        self.assertEqual(rows, [])
        self.assertFalse(identity["allRowsStrictlyEarlierThanCurrentOrigin"])
        self.assertFalse(identity["authoritative"])
        self.assertFalse(identity["strictEarlierClaimAllowed"])
        self.assertFalse(identity["authoritativeStrictEarlierClaim"])
        self.assertEqual(identity["rowCount"], 0)
        self.assertTrue(identity["diagnosticRows"])
        diagnostic = identity["diagnosticRows"][0]
        self.assertFalse(diagnostic["authoritative"])
        self.assertFalse(diagnostic["strictlyEarlierThanCurrentFoldOrigin"])
        self.assertTrue(diagnostic["excludedFromFit"])
        self.assertEqual(diagnostic["unavailableReason"],
                         "missing_actual_observation_timestamp")
        # Bound prediction with missing outcome timestamp remains excluded
        # from real rows and is explicitly non-authoritative diagnostic only.
        rows2, identity2 = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: outcome})
        self.assertEqual(rows2, [])
        self.assertFalse(identity2["allRowsStrictlyEarlierThanCurrentOrigin"])
        self.assertFalse(identity2["authoritative"])
        self.assertEqual(identity2["diagnosticRows"][0]["unavailableReason"],
                         "missing_actual_observation_timestamp")
        self.assertIn("missing_actual_observation_timestamp",
                      identity2["excludedCounts"])

    def test_date_only_timestamp_excluded(self):
        outcome = self._real_outcome()
        outcome["revisionKnownFrom"] = "2025-10-27"
        rows, identity = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: outcome})
        self.assertEqual(rows, [])
        self.assertFalse(identity["allRowsStrictlyEarlierThanCurrentOrigin"])
        self.assertIn("date_only_actual_observation_timestamp",
                      identity["excludedCounts"])
        self.assertTrue(any(
            row["unavailableReason"] ==
            "date_only_actual_observation_timestamp"
            for row in identity["diagnosticRows"]))
        missing = dict(outcome)
        missing["revisionKnownFrom"] = None
        rows2, identity2 = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: missing})
        self.assertEqual(rows2, [])
        self.assertIn("missing_actual_observation_timestamp",
                      identity2["excludedCounts"])

    def test_late_correction_uses_preserved_earlier_revision(self):
        late = self._real_outcome()
        late["revisionKnownFrom"] = "2026-06-01T00:00:00+00:00"
        earlier = self._real_outcome()
        earlier["revisionKnownFrom"] = "2025-10-28T00:00:00+00:00"
        earlier["revisionId"] = "revision:earlier"
        earlier["bodySha256"] = "e" * 64
        earlier["pts"] = 9
        earlier["boxScore"]["pts"] = 9
        earlier["boxScore"]["fgm"] = 4
        earlier["boxScore"]["fg3m"] = 1
        earlier["boxScore"]["ftm"] = 0
        store = {self.outcome_id: [late, earlier]}
        rows, identity = self._build(
            {self.case["caseId"]: self._raw()}, outcomes={self.outcome_id: late},
            outcome_revision_store=store)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["actual"]["pts"], 9.0)
        self.assertEqual(row["revisionKnownFrom"], "2025-10-28T00:00:00+00:00")
        self.assertTrue(row["laterCorrectionExcluded"])
        self.assertTrue(row["preservesEarlierRevision"])
        self.assertTrue(row["outcomeRevisionResolvedFromStore"])
        self.assertEqual(row["outcomeRevisionId"], "revision:earlier")
        self.assertEqual(row["outcomeRevisionHash"], "e" * 64)
        # If the store has no eligible earlier revision, fail closed.
        rows2, identity2 = self._build(
            {self.case["caseId"]: self._raw()}, outcomes={self.outcome_id: late},
            outcome_revision_store={self.outcome_id: [late]})
        self.assertEqual(rows2, [])
        self.assertIn("actual_revision_not_known_before_fit_cutoff",
                      identity2["excludedCounts"])

    def test_missing_source_or_time_excluded(self):
        no_source = self._real_outcome()
        no_source.pop("source", None)
        rows, identity = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: no_source})
        self.assertEqual(rows, [])
        self.assertIn("missing_outcome_source_provenance",
                      identity["excludedCounts"])
        no_time = self._real_outcome()
        no_time.pop("revisionKnownFrom", None)
        rows2, identity2 = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: no_time})
        self.assertEqual(rows2, [])
        self.assertIn("missing_actual_observation_timestamp",
                      identity2["excludedCounts"])
        self.assertTrue(identity2["diagnosticRows"])
        # Invalid/corrupt actual box line.
        broken = self._real_outcome()
        broken["boxScore"]["pts"] = 999
        rows3, identity3 = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: broken})
        self.assertEqual(rows3, [])
        self.assertIn("invalid_or_missing_actual_line", identity3["excludedCounts"])

    def test_wrong_case_target_fold_identity_excluded(self):
        cases = [
            ("case_identity_mismatch", {self.case["caseId"]: self._raw(
                caseId="other-case")}),
            ("target_identity_mismatch", {self.case["caseId"]: self._raw(
                targetDate="2025-10-28")}),
            ("case_identity_mismatch", {self.case["caseId"]: self._raw(
                gameId="wrong-game")}),
            ("current_or_later_fold_excluded", {self.case["caseId"]: self._raw(
                fold=2)}),
            ("outcome_identity_mismatch", {self.case["caseId"]: self._raw(
                outcomeId="wrong-outcome")}),
        ]
        for reason, raws in cases:
            rows, identity = self._build(raws)
            self.assertEqual(rows, [], reason)
            self.assertIn(reason, identity["excludedCounts"])
        # Wrong canonical fold on the case record.
        case_bad = copy.deepcopy(self.case)
        case_bad["fold"] = 2
        cases_bad = dict(self.cases_by_id)
        cases_bad[self.case["caseId"]] = case_bad
        rows, identity = a09d.build_earlier_oof_residual_rows(
            {self.case["caseId"]: self._raw()}, cases_bad, self.outcomes,
            current_block_id="fold_2", current_fold_number=2,
            current_earliest_origin=self.current_origin,
            current_fit_information_cutoff=self.current_cutoff,
            scoring_weights=self.primary_weights,
            scoring_version=self.scoring_version,
            feature_version=mf.FEATURE_VERSION,
            model_version=a09d.A09D_CANDIDATE_VERSION)
        self.assertEqual(rows, [])
        self.assertIn("wrong_fold_identity", identity["excludedCounts"])

    def test_duplicate_outcome_deterministic_single_row(self):
        raws = {
            self.case["caseId"]: self._raw(self.case),
            self.other_case["caseId"]: self._raw(self.other_case),
        }
        rows, identity = self._build(raws)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["sourceCaseId"], self.case["caseId"])
        self.assertEqual(identity["duplicateOutcomeCandidates"], 1)
        self.assertGreater(
            identity["duplicateOutcomeCounts"].get(
                "duplicate_outcome_candidates", 0), 0)
        # Reverse insertion order yields the same deterministic selection.
        rows_rev, identity_rev = self._build(dict(reversed(list(raws.items()))))
        self.assertEqual(len(rows_rev), 1)
        self.assertEqual(rows_rev[0]["sourceCaseId"], rows[0]["sourceCaseId"])
        self.assertEqual(rows_rev[0]["rawPredictionDigest"],
                         rows[0]["rawPredictionDigest"])

    def test_invalid_distribution_arrays_rejected(self):
        base = self._raw()
        variants = [
            {**base, "box": {**base["box"], "pts": [1]}},
            {**base, "minutes": [20]},
            {**base, "box": {**base["box"], "ast": [0, float("nan")]}},
            {**base, "box": {**base["box"], "stl": [0, -1]}},
            {**base, "box": {**base["box"], "blk": [0, 1.5]}},
            {**base, "box": {**base["box"], "reb": [9, 9]}},
            {**base, "box": {k: v for k, v in base["box"].items()
                             if k != "tov"}},
            {**base, "minutes": [20, float("inf")]},
            {**base, "box": {**base["box"], "tov": [0, 2**60]}},
        ]
        for index, raw in enumerate(variants):
            rows, identity = self._build({self.case["caseId"]: raw})
            self.assertEqual(rows, [], f"variant {index}")
            self.assertIn("invalid_prediction_distribution",
                          identity["excludedCounts"], f"variant {index}")

    def test_current_evaluated_block_overlap_excluded(self):
        for membership, reason in (
                ({"outcomeIds": [self.outcome_id]},
                 "evaluated_block_outcome_overlap"),
                ({"caseIds": [self.case["caseId"]]},
                 "evaluated_block_case_overlap"),
                ({"targetDates": [self.case["targetDate"]]},
                 "target_overlap_with_evaluated_block"),
                ({"validationStart": "2025-10-01",
                  "validationEnd": "2025-11-01"},
                 "target_overlap_with_evaluated_block")):
            rows, identity = self._build(
                {self.case["caseId"]: self._raw()},
                current_block_membership=membership)
            self.assertEqual(rows, [])
            self.assertIn(reason, identity["excludedCounts"])
        # Membership scope mismatch.
        case_other_league = copy.deepcopy(self.case)
        case_other_league["league"] = "other-league"
        cases_scope = dict(self.cases_by_id)
        cases_scope[self.case["caseId"]] = case_other_league
        rows, identity = a09d.build_earlier_oof_residual_rows(
            {self.case["caseId"]: self._raw(self.case)},
            cases_scope, self.outcomes,
            current_block_id="fold_2", current_fold_number=2,
            current_earliest_origin=self.current_origin,
            current_fit_information_cutoff=self.current_cutoff,
            scoring_weights=self.primary_weights,
            scoring_version=self.scoring_version,
            feature_version=mf.FEATURE_VERSION,
            model_version=a09d.A09D_CANDIDATE_VERSION,
            league_id="expected-league")
        self.assertEqual(rows, [])
        self.assertIn("scope_mismatch", identity["excludedCounts"])
        # Invalid case weight.
        rows, identity = self._build(
            {self.case["caseId"]: self._raw(caseWeight=0)})
        self.assertEqual(rows, [])
        self.assertIn("invalid_case_weight", identity["excludedCounts"])

    def test_fixture_marker_non_authoritative_and_real_authoritative(self):
        # Synthetic fixture outcome marker cannot become authoritative.
        rows, identity = self._build({self.case["caseId"]: self._raw()})
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]["authoritative"])
        self.assertTrue(rows[0]["fixtureMarker"])
        self.assertTrue(rows[0]["syntheticOnly"])
        self.assertTrue(rows[0]["notRealEvidence"])
        self.assertFalse(identity["authoritative"])
        self.assertTrue(identity["fixtureMarker"])
        self.assertTrue(identity["syntheticOnly"])
        # Real/authoritative mode rejects fixture-marked rows.
        rows_fixture_auth, ident_auth = self._build(
            {self.case["caseId"]: self._raw()}, require_authoritative=True)
        self.assertEqual(rows_fixture_auth, [])
        self.assertIn("fixture_marked_residual_evidence_not_authoritative",
                      ident_auth["excludedCounts"])
        # Genuine-structure contract row (synthetic fixture values but no
        # fixture marker) can be authoritative only when explicitly requested.
        real_outcome = self._real_outcome()
        rows_real, ident_real = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: real_outcome},
            require_authoritative=True)
        self.assertEqual(len(rows_real), 1)
        row = rows_real[0]
        self.assertTrue(row["authoritative"])
        self.assertFalse(row["fixtureMarker"])
        self.assertEqual(row["evidenceKind"], a09d.REAL_EVIDENCE_KIND)
        self.assertTrue(ident_real["authoritative"])
        self.assertTrue(ident_real["allRowsAuthoritative"])
        self.assertFalse(ident_real["syntheticOnly"])
        self.assertEqual(
            ident_real["predictionPackageAuthoritative"], False)
        # Manifest/raw marker conflict is rejected.
        rows_marker, ident_marker = self._build(
            {self.case["caseId"]: self._raw(syntheticOnly=True)},
            outcomes={self.outcome_id: real_outcome},
            require_authoritative=True)
        self.assertEqual(rows_marker, [])
        self.assertIn("fixture_marked_residual_evidence_not_authoritative",
                      ident_marker["excludedCounts"])

    def test_prediction_package_binding_and_tamper(self):
        real_outcome = self._real_outcome()
        raw = self._raw()
        package = a09d.build_earlier_oof_prediction_package(
            {self.case["caseId"]: raw}, self.cases_by_id,
            evidence_kind=a09d.REAL_EVIDENCE_KIND, synthetic_only=False,
            not_real_evidence=False,
            scoring_weights=self.primary_weights,
            scoring_version=self.scoring_version,
            feature_version=mf.FEATURE_VERSION,
            model_version=a09d.A09D_CANDIDATE_VERSION)
        self.assertTrue(package["manifest"]["manifestSha256"])
        self.assertEqual(package["manifest"]["entryCount"], 1)
        rows, identity = self._build(
            package["predictions"],
            outcomes={self.outcome_id: real_outcome},
            require_authoritative=True,
            prediction_package_manifest=package["manifest"])
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["authoritative"])
        self.assertEqual(rows[0]["predictionPackageSha256"],
                         package["manifest"]["manifestSha256"])
        self.assertEqual(rows[0]["rawPredictionDigest"],
                         package["manifest"]["entries"][0]["rawPredictionDigest"])
        # Tampered package manifest hash excludes all rows.
        tampered = copy.deepcopy(package["manifest"])
        tampered["entries"][0]["targetDate"] = "2099-01-01"
        rows_tamper, ident_tamper = self._build(
            package["predictions"],
            outcomes={self.outcome_id: real_outcome},
            require_authoritative=True,
            prediction_package_manifest=tampered)
        self.assertEqual(rows_tamper, [])
        self.assertIn("prediction_package_manifest_tamper",
                      ident_tamper["excludedCounts"])
        # Digest mismatch in a bound prediction.
        raw_bad = copy.deepcopy(package["predictions"][self.case["caseId"]])
        raw_bad["predictionBinding"]["rawPredictionDigest"] = "0" * 64
        rows_digest, ident_digest = self._build(
            {self.case["caseId"]: raw_bad},
            outcomes={self.outcome_id: real_outcome},
            require_authoritative=True)
        self.assertEqual(rows_digest, [])
        self.assertIn("prediction_digest_mismatch",
                      ident_digest["excludedCounts"])
        # Unrecognized fallback rows are never admitted.
        rows_fb, ident_fb = self._build(
            {self.case["caseId"]: self._raw(status="fallback")},
            outcomes={self.outcome_id: real_outcome})
        self.assertEqual(rows_fb, [])
        self.assertIn("recognized_fallback_prediction_excluded",
                      ident_fb["excludedCounts"])
        rows_fb2, ident_fb2 = self._build(
            {self.case["caseId"]: self._raw(fallback=True)},
            outcomes={self.outcome_id: real_outcome})
        self.assertEqual(rows_fb2, [])
        self.assertIn("unrecognized_fallback_prediction",
                      ident_fb2["excludedCounts"])

    def test_incompatible_identity_and_threshold_equality(self):
        real_outcome = self._real_outcome()
        # Scoring mismatch in raw and case record.
        rows, identity = self._build(
            {self.case["caseId"]: self._raw(scoringVersion="alternate")},
            outcomes={self.outcome_id: real_outcome})
        self.assertEqual(rows, [])
        self.assertIn("incompatible_scoring", identity["excludedCounts"])
        case_bad = copy.deepcopy(self.case)
        case_bad["scoringVersion"] = "alternate"
        cases_bad = dict(self.cases_by_id)
        cases_bad[self.case["caseId"]] = case_bad
        rows2, ident2 = a09d.build_earlier_oof_residual_rows(
            {self.case["caseId"]: self._raw()}, cases_bad, self.outcomes,
            current_block_id="fold_2", current_fold_number=2,
            current_earliest_origin=self.current_origin,
            current_fit_information_cutoff=self.current_cutoff,
            scoring_weights=self.primary_weights,
            scoring_version=self.scoring_version,
            feature_version=mf.FEATURE_VERSION,
            model_version=a09d.A09D_CANDIDATE_VERSION)
        self.assertEqual(rows2, [])
        self.assertIn("incompatible_scoring", ident2["excludedCounts"])
        # Feature and model digit mismatch.
        rows3, ident3 = self._build(
            {self.case["caseId"]: self._raw(featureVersion="other")},
            outcomes={self.outcome_id: real_outcome})
        self.assertEqual(rows3, [])
        self.assertIn("incompatible_feature_version", ident3["excludedCounts"])
        rows4, ident4 = self._build(
            {self.case["caseId"]: self._raw(modelVersion="other-model")},
            outcomes={self.outcome_id: real_outcome})
        self.assertEqual(rows4, [])
        self.assertIn("incompatible_model_identity", ident4["excludedCounts"])
        # Shared C23a/C23b cutoff semantics: availability at the exact fit
        # cutoff boundary is included, but it must remain strictly before the
        # evaluated origin and origins equality is rejected.
        equal_cutoff = copy.deepcopy(real_outcome)
        equal_cutoff["revisionKnownFrom"] = self.current_cutoff
        rows5, ident5 = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: equal_cutoff})
        self.assertEqual(len(rows5), 1)
        self.assertEqual(rows5[0]["revisionKnownFrom"], self.current_cutoff)
        self.assertTrue(ident5["currentFitInformationCutoffInclusiveAtBoundary"])
        self.assertTrue(ident5["allRowsStrictlyEarlierThanCurrentOrigin"])
        equal_origin = copy.deepcopy(real_outcome)
        equal_origin["revisionKnownFrom"] = self.current_origin
        rows5b, ident5b = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: equal_origin})
        self.assertEqual(rows5b, [])
        self.assertIn("actual_not_known_before_current_fold_origin",
                      ident5b["excludedCounts"])
        # An explicit current fit cutoff equal to the evaluated origin is
        # rejected (cutoff must be strictly earlier than every origin).
        rows5c, ident5c = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: real_outcome},
            current_fit_information_cutoff=self.current_origin)
        self.assertEqual(rows5c, [])
        self.assertIn("current_fit_cutoff_not_strictly_before_current_origin",
                      ident5c["excludedCounts"])
        # Fit evidence cutoff/max input equal to prediction origin excluded.
        raw_fit_equal = self._raw()
        for evidence in raw_fit_equal["cutoffValidation"]["headEvidence"].values():
            evidence["fitInformationCutoff"] = self.case["origin"]
        rows6, ident6 = self._build(
            {self.case["caseId"]: raw_fit_equal},
            outcomes={self.outcome_id: real_outcome})
        self.assertEqual(rows6, [])
        self.assertIn("fit_evidence_not_before_prediction_origin",
                      ident6["excludedCounts"])

    def test_legitimate_earlier_known_structure_and_saved_forecast(self):
        real_outcome = self._real_outcome()
        rows, identity = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: real_outcome},
            require_authoritative=True)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        for field in (
                "predictionArtifactId", "producerFitId",
                "producerArtifactManifestSha256", "rawPredictionDigest",
                "producerDistributionSha256", "canonicalCaseManifestSha256",
                "outcomeRevisionId", "outcomeRevisionHash",
                "outcomeRevisionSource", "predictionKind"):
            self.assertTrue(row.get(field) or field == "canonicalCaseManifestSha256",
                            field)
        self.assertEqual(row["predictionKind"], "reconstructed_earlier_fold")
        self.assertEqual(row["revisionKnownFrom"],
                         real_outcome["revisionKnownFrom"])
        self.assertTrue(row["strictlyEarlierThanCurrentFoldOrigin"])
        self.assertTrue(identity["allRowsStrictlyEarlierThanCurrentOrigin"])
        self.assertTrue(identity["allRowsExactOutcomeObservationTimestamp"])
        self.assertTrue(identity["authoritativeStrictEarlierClaim"])
        self.assertEqual(identity["rowCount"], 1)
        self.assertEqual(identity["rowsSha256"],
                         a09d._canonical_sha256(rows))
        self.assertGreaterEqual(
            replay.parse_timestamp(identity["maxInputAvailability"]),
            replay.parse_timestamp(row["revisionKnownFrom"]))
        report = a09d.validate_dependence_residual_ledger(
            {"identity": identity, "rows": rows},
            require_authoritative=True, current_block_id="fold_2",
            current_fold=2,
            current_fit_information_cutoff=self.current_cutoff)
        self.assertTrue(report["valid"])
        self.assertEqual(report["rowCount"], 1)
        # Saved earlier forecast distinction (explicit pre-event saved time).
        raw_saved = self._raw(
            predictionKind="saved_forecast",
            savedAt="2025-10-26T11:00:00+00:00")
        rows_saved, identity_saved = self._build(
            {self.case["caseId"]: raw_saved},
            outcomes={self.outcome_id: real_outcome},
            require_authoritative=True)
        self.assertEqual(len(rows_saved), 1)
        self.assertEqual(rows_saved[0]["predictionKind"], "saved_forecast")
        self.assertEqual(rows_saved[0]["savedAt"],
                         "2025-10-26T11:00:00+00:00")
        raw_late_saved = self._raw(
            predictionKind="saved_forecast",
            savedAt="2025-10-28T11:00:00+00:00")
        rows_late, ident_late = self._build(
            {self.case["caseId"]: raw_late_saved},
            outcomes={self.outcome_id: real_outcome})
        self.assertEqual(rows_late, [])
        self.assertIn("saved_forecast_after_target",
                      ident_late["excludedCounts"])

    def test_ledger_validator_rejects_tamper_fixture_and_leakage(self):
        real_outcome = self._real_outcome()
        rows, identity = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: real_outcome},
            require_authoritative=True)
        entry = {"identity": identity, "rows": rows}
        # Tampered row hash.
        tampered_rows = copy.deepcopy(rows)
        tampered_rows[0]["revisionKnownFrom"] = "2025-10-29T00:00:00+00:00"
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                {"identity": identity, "rows": tampered_rows},
                require_authoritative=True)
        self.assertEqual(ctx.exception.code, "dependence_rows_tamper")
        # Recompute hash but row known after cutoff -> cutoff leakage.
        leak_known = "2025-12-19T12:00:00.000001+00:00"
        leak_rows = copy.deepcopy(rows)
        leak_rows[0]["revisionKnownFrom"] = leak_known
        leak_identity = copy.deepcopy(identity)
        leak_identity["rowsSha256"] = a09d._canonical_sha256(leak_rows)
        leak_identity["maxKnownTimestampUsed"] = leak_known
        leak_identity["maxInputAvailability"] = leak_known
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                {"identity": leak_identity, "rows": leak_rows},
                require_authoritative=True)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        # Fixture ledger rejected for authoritative validation.
        fixture_rows, fixture_identity = self._build(
            {self.case["caseId"]: self._raw()})
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                {"identity": fixture_identity, "rows": fixture_rows},
                require_authoritative=True)
        self.assertEqual(ctx.exception.code,
                         "fixture_residual_evidence_rejected")
        # Fixture marker with authoritative claim is a conflict.
        conflict_identity = copy.deepcopy(fixture_identity)
        conflict_identity["authoritative"] = True
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                {"identity": conflict_identity, "rows": fixture_rows})
        self.assertEqual(ctx.exception.code,
                         "synthetic_real_evidence_conflict")
        # Diagnostic statement row in fit rows rejected.
        diag_entry = {"identity": copy.deepcopy(identity),
                      "rows": [dict(rows[0], recordType=(
                          "a09d_diagnostic_oof_residual_row"),
                          diagnosticOnly=True, authoritative=False)]}
        diag_entry["identity"]["rowsSha256"] = a09d._canonical_sha256(
            diag_entry["rows"])
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(diag_entry)
        self.assertEqual(ctx.exception.code, "diagnostic_residual_row_in_fit")
        # Overlap with evaluated block membership.
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                entry, require_authoritative=True,
                current_block_membership={"outcomeIds": [self.outcome_id]})
        self.assertEqual(ctx.exception.code, "dependence_target_overlap")
        # Unsupported future version rejected.
        bad_version = copy.deepcopy(identity)
        bad_version["ledgerVersion"] = "unknown-ledger-9"
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                {"identity": bad_version, "rows": rows})
        self.assertEqual(ctx.exception.code,
                         "unsupported_residual_ledger_version")

    def test_estimator_strict_timestamp_authority_and_clamp(self):
        def rows():
            base = replay.parse_timestamp("2026-11-01T12:00:00+00:00")
            result = []
            for index in range(40):
                day = (base + timedelta(days=index)).date().isoformat()
                result.append({
                    "outOfFold": True,
                    "targetDate": day,
                    "revisionKnownFrom": day + "T23:00:00+00:00",
                    "origin": (base + timedelta(days=index - 1)).isoformat(),
                    "minutes": 28.0,
                    "residualRates": {
                        channel: float((index % 5) - 2 + offset * 0.1)
                        for offset, channel in enumerate(mc.DEPENDENCE_CHANNELS)},
                    "authoritative": False,
                    "fixtureMarker": True,
                    "diagnosticOnly": True,
                    "strictlyEarlierThanCurrentFoldOrigin": True,
                })
            return result
        origin = "2026-12-20T12:00:00+00:00"
        target = "2026-12-21"
        base_rows = rows()
        corr, meta = mc.estimate_oof_residual_correlation(
            base_rows, as_of_origin=origin, as_of_target_date=target,
            min_rows=30, seed=3)
        self.assertIsNotNone(corr)
        self.assertTrue(meta["available"])
        # Missing/date-only timestamps never fall back to target-date logic.
        missing = copy.deepcopy(base_rows)
        missing[0]["revisionKnownFrom"] = None
        missing[1]["revisionKnownFrom"] = missing[1]["targetDate"]
        _, meta_missing = mc.estimate_oof_residual_correlation(
            missing, as_of_origin=origin, as_of_target_date=target,
            min_rows=30, seed=3)
        self.assertTrue(meta_missing["available"])
        self.assertEqual(meta_missing["rowCount"], 38)
        self.assertEqual(meta_missing["missingTimestampRows"], 2)
        # Authoritative fit excludes fixture/non-authoritative rows.
        corr_auth, meta_auth = mc.estimate_oof_residual_correlation(
            base_rows, as_of_origin=origin, as_of_target_date=target,
            min_rows=30, seed=3, require_authoritative=True)
        self.assertIsNone(corr_auth)
        self.assertFalse(meta_auth["available"])
        self.assertEqual(meta_auth["rowCount"], 0)
        self.assertEqual(meta_auth["unauthorizedRows"], 40)
        # Huge finite residual rates are clamped safely.
        clamped = copy.deepcopy(base_rows)
        for index, row in enumerate(clamped):
            row["residualRates"] = {
                channel: (
                    (2_000_000.0 + index) if index % 2 == 0
                    else (-2_000_000.0 - index)
                    if channel == "pts" else float((index % 7) - 3) * 0.2 + 0.1)
                for channel in mc.DEPENDENCE_CHANNELS}
        corr_clamped, meta_clamped = mc.estimate_oof_residual_correlation(
            clamped, as_of_origin=origin, as_of_target_date=target,
            min_rows=30, seed=3)
        self.assertIsNotNone(corr_clamped)
        self.assertGreater(meta_clamped["clampedResidualValues"], 0)


class ResidualEvidenceIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = Path(tempfile.mkdtemp(prefix="c23b-test-"))
        cls.bundle_root = cls._tmp / "synthetic_matched_bundle"
        cls.bundle_summary = a09d.build_synthetic_matched_head_bundle(
            cls.bundle_root, draw_count=4, minutes_draw_count=4,
            execution_timestamp="2026-12-22T13:27:41+00:00",
            generated_at_utc="2026-12-22T13:27:41+00:00",
            overwrite=True, fast=True, tuning_configs=((15, 40),),
            minimum_rows=1)
        cls.dataset = mf.read_feature_dataset(cls.bundle_root / "dataset")
        cls.corrected_manifest = json.loads(
            (cls.bundle_root / "corrected_manifest.json").read_text())
        cls.common_manifest = a09d.build_common_case_manifest(
            cls.dataset["cases"],
            corrected_manifest=cls.corrected_manifest,
            evidence_kind=a09d.SYNTHETIC_EVIDENCE_KIND, synthetic_only=True,
            generated_at_utc="2026-12-22T13:27:41+00:00", seed=20261220)
        cls.fold_bundle = a09d.load_a09d_fold_heads(
            cls.bundle_root / "minutes", cls.bundle_root / "shooting",
            cls.bundle_root / "counts", allow_synthetic_fixture=True,
            require_authoritative=False)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    @staticmethod
    def _cli_env():
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env.setdefault(key, "2")
        return env

    def test_composed_export_ledger_and_cli_diagnostic_mode(self):
        result = a09d.run_a09d_composition(
            self.dataset["cases"], self.dataset["outcomes"],
            fold_bundle=self.fold_bundle,
            common_manifest=self.common_manifest,
            blocks=["fold_1", "fold_2"],
            arm_ids=["independent_heads__combined",
                     "residual_dependence__oof_residual_rank__combined"],
            draw_count=4, auto_synthetic_comparator=True,
            allow_synthetic_fixture=True, min_oof_rows=4,
            min_donor_rows=12,
            generated_at_utc="2026-12-22T13:27:41+00:00",
            execution_timestamp="2026-12-22T13:27:41+00:00")
        fold2_prior = result["dependencePriorResidualRows"]["fold_2"]
        rows = fold2_prior["rows"]
        identity = fold2_prior["identity"]
        self.assertEqual(len(rows), 8)
        self.assertEqual(identity["rowCount"], 8)
        self.assertEqual(identity["rowsSha256"], a09d._canonical_sha256(rows))
        self.assertTrue(identity["fixtureMarker"])
        self.assertFalse(identity["authoritative"])
        self.assertTrue(identity["allRowsStrictlyEarlierThanCurrentOrigin"])
        self.assertEqual(identity["ledgerVersion"], a09d.RESIDUAL_LEDGER_VERSION)
        package = result["earlierOofPredictionPackage"]
        self.assertTrue(package["manifestSha256"])
        self.assertTrue(package["syntheticOnly"])
        self.assertFalse(package["authoritative"])
        # Every residual row is bound to the frozen package and exact source
        # artifact/fit/outcome revision identity.
        for row in rows:
            self.assertEqual(row["predictionPackageSha256"],
                             package["manifestSha256"])
            self.assertTrue(row["predictionArtifactId"])
            self.assertTrue(row["rawPredictionDigest"])
            self.assertTrue(row["producerFitId"])
            self.assertTrue(row["outcomeRevisionId"])
            self.assertTrue(row["outcomeRevisionHash"])
            self.assertIn("T", row["revisionKnownFrom"])
            self.assertEqual(row["predictionKind"],
                             "reconstructed_earlier_fold")
            self.assertFalse(row["authoritative"])
            self.assertTrue(row["fixtureMarker"])
            self.assertLessEqual(
                replay.parse_timestamp(row["revisionKnownFrom"]),
                replay.parse_timestamp(identity[
                    "currentFitInformationCutoffBoundary"]))
        export_dir = self._tmp / "export"
        exported = a09d.export_a09d_result(
            result, export_dir, outcomes=self.dataset["outcomes"],
            overwrite=True,
            generated_at_utc="2026-12-22T13:27:41+00:00")
        self.assertEqual(exported["arms"], sorted([
            "independent_heads__combined",
            "residual_dependence__oof_residual_rank__combined"]))
        report = a09d.verify_a09d_export(export_dir)
        self.assertTrue(report["valid"])
        self.assertTrue(report["checks"]["dependenceResidualEvidenceVerified"])
        self.assertEqual(report["residualLedgerVersion"],
                         a09d.RESIDUAL_LEDGER_VERSION)
        export_manifest = json.loads(
            (export_dir / "export_manifest.json").read_text())
        exported_ledger = export_manifest["dependencePriorResidualRows"]["fold_2"]
        self.assertEqual(exported_ledger["identity"]["rowsSha256"],
                         identity["rowsSha256"])
        self.assertEqual(exported_ledger["identity"]["ledgerVersion"],
                         a09d.RESIDUAL_LEDGER_VERSION)
        self.assertEqual(
            export_manifest["earlierOofPredictionPackage"]["manifestSha256"],
            package["manifestSha256"])
        # Same-source compare: independently materialize the exported
        # independent arm and recompute exact prediction digest/means and
        # residual rates from the same source draws and actual outcomes.
        independent = a09d.load_a09d_arm_export(
            export_dir, "independent_heads__combined",
            materialize_draws=True)
        independent_by_case = {
            str(record["caseId"]): record for record in independent["records"]}
        for row in rows:
            source = independent_by_case[row["sourceCaseId"]]
            self.assertEqual(source["status"], "usable")
            validated, error = a09d._validate_prediction_arrays({
                "box": source["boxScoreDraws"],
                "minutes": source["minutesDraws"],
                "distribution": source.get("distribution"),
            })
            self.assertIsNone(error)
            self.assertEqual(validated["rawPredictionDigest"],
                             row["rawPredictionDigest"])
            for channel in mc.DEPENDENCE_CHANNELS:
                self.assertAlmostEqual(
                    validated["predicted"][channel],
                    row["predicted"][channel], places=9)
                rate = (row["actual"][channel] - row["predicted"][channel]) / \
                    validated["meanMinutes"]
                self.assertAlmostEqual(rate, row["residualRates"][channel],
                                       places=9)
        arm_manifest = json.loads(
            (export_dir / "arms" /
             "residual_dependence__oof_residual_rank__combined" /
             "arm_manifest.json").read_text())
        self.assertEqual(
            arm_manifest["dependencePriorResidualRows"]["fold_2"]["identity"][
                "rowsSha256"], identity["rowsSha256"])
        self.assertEqual(
            arm_manifest["artifactIdentities"]["dependencePriorResidualRows"][
                "fold_2"]["rowsSha256"], identity["rowsSha256"])
        # Downstream ensemble validation consumes a supplied ledger and rejects
        # cutoff/fixture-claim tampering.
        package_doc = ev.build_synthetic_evidence_package(
            ensemble_kind="score_only")
        component_id = package_doc["componentIds"][0]
        bundle = package_doc["components"][component_id]
        bundle["dependencePriorResidualRows"] = {
            "fold_2": {"identity": identity, "rows": rows}}
        validated = ev.validate_ensemble_package(package_doc)
        self.assertTrue(validated.get("valid", True))
        bad_package = copy.deepcopy(package_doc)
        bad_bundle = bad_package["components"][component_id]
        bad_ledger = bad_bundle["dependencePriorResidualRows"]["fold_2"]
        bad_row = bad_ledger["rows"][0]
        bad_known_dt = replay.parse_timestamp(identity[
            "currentFitInformationCutoffBoundary"]) + timedelta(microseconds=1)
        bad_row["revisionKnownFrom"] = bad_known_dt.isoformat()
        bad_ledger["identity"]["rowsSha256"] = a09d._canonical_sha256(
            bad_ledger["rows"])
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(bad_package)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        # Normal CLI diagnostic mode: synthetic-only compose + verify and
        # blocker probe reporting no genuine earlier OOF evidence.
        cli_dir = self._tmp / "cli_export"
        cli_summary = self._tmp / "cli_summary.json"
        proc = subprocess.run(
            [sys.executable, "-m", "fantasy_projections", "ml",
             "a09d-compose",
             "--input", str(self.bundle_root / "dataset"),
             "--manifest", str(self.bundle_root / "corrected_manifest.json"),
             "--minutes-root", str(self.bundle_root / "minutes"),
             "--shooting-root", str(self.bundle_root / "shooting"),
             "--counts-root", str(self.bundle_root / "counts"),
             "--output-dir", str(cli_dir),
             "--blocks", "fold_1,fold_2",
             "--arms", "independent_heads__combined,residual_dependence__oof_residual_rank__combined",
             "--draw-count", "4", "--synthetic-fixture",
             "--min-oof-rows", "4",
             "--generated-at-utc", "2026-12-22T13:27:41+00:00",
             "--execution-timestamp", "2026-12-22T13:27:41+00:00",
             "--overwrite", "--output", str(cli_summary)],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True, text=True, env=self._cli_env(), timeout=240)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        summary = json.loads(cli_summary.read_text())
        self.assertTrue(summary["verification"]["valid"])
        self.assertTrue(summary["verification"]["syntheticOnly"])
        self.assertFalse(summary["verification"]["authoritative"])
        cli_manifest = json.loads(
            (cli_dir / "export_manifest.json").read_text())
        self.assertEqual(cli_manifest["residualLedgerVersion"],
                         a09d.RESIDUAL_LEDGER_VERSION)
        self.assertEqual(
            cli_manifest["dependencePriorResidualRows"]["fold_2"]["identity"][
                "rowCount"], 8)
        blocker_proc = subprocess.run(
            [sys.executable, "-m", "fantasy_projections", "ml",
             "a09d-real-blockers",
             "--minutes-root", str(self.bundle_root / "minutes"),
             "--shooting-root", str(self.bundle_root / "shooting"),
             "--counts-root", str(self.bundle_root / "counts")],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True, text=True, env=self._cli_env(), timeout=120)
        self.assertEqual(blocker_proc.returncode, 0, blocker_proc.stderr)
        blocker_report = json.loads(blocker_proc.stdout)
        self.assertFalse(blocker_report["residualEvidenceAvailable"])
        self.assertFalse(blocker_report["activationAllowed"])
        self.assertTrue(blocker_report["residualEvidenceBlockers"])
        self.assertTrue(any(
            "earlier_oof" in item for item in blocker_report["blockers"]))


# Residual ledgers

class ResidualLedgerD21Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = mco.build_synthetic_fold_fixture(players_per_date=1)
        cls.outcomes = cls.fixture["outcomes"]
        cls.cases = cls.fixture["cases"]
        cls.cases_by_id = {str(case["caseId"]): case for case in cls.cases}
        cls.primary_weights = dict(mr.PRIMARY_WEIGHTS)
        cls.scoring_version = model_module.scoring_version(
            cls.primary_weights)
        cls.outcome_id = sorted(cls.outcomes)[0]
        cls.case = next(
            case for case in cls.cases
            if case.get("outcomeId") == cls.outcome_id
            and case.get("originLeadOffsetDays") == 1)
        cls.current_origin = "2025-12-20T12:00:00+00:00"
        cls.current_cutoff = "2025-12-19T12:00:00+00:00"

    def _raw(self, case=None, outcome_id=None, box=None, minutes=None,
             **overrides):
        case = case or self.case
        outcome_id = outcome_id or self.outcome_id
        raw = {
            "armId": "independent_heads__combined",
            "caseId": case["caseId"],
            "outcomeId": outcome_id,
            "gameId": case.get("gameId"),
            "playerId": case.get("playerId"),
            "origin": case.get("origin"),
            "targetDate": case.get("targetDate"),
            "fold": 1,
            "outOfFold": True,
            "status": "usable",
            "scoringVersion": self.scoring_version,
            "featureVersion": mf.FEATURE_VERSION,
            "box": copy.deepcopy(box or {
                "pts": [1, 2], "oreb": [1, 1], "dreb": [0, 1],
                "ast": [0, 1], "stl": [0, 0], "blk": [0, 0], "tov": [0, 1],
            }),
            "minutes": list(minutes or [20, 30]),
            "artifactIdentities": {
                "candidateFitManifestSha256": "a" * 64,
                "headFitManifestSha256": {
                    kind: "b" * 64
                    for kind in ("minutes", "shooting", "counts")},
                "headArtifactManifestSha256": {
                    kind: "c" * 64
                    for kind in ("minutes", "shooting", "counts")},
            },
            "cutoffValidation": {
                "valid": True,
                "headEvidence": {
                    kind: {
                        "fitInformationCutoff": "2025-10-19T00:00:00+00:00",
                        "maxInputAvailability": "2025-10-18T12:00:00+00:00",
                        "cutoffStrictlyBeforeOrigin": True,
                        "evaluatedOutcomeDisjoint": True,
                    } for kind in ("minutes", "shooting", "counts")},
            },
        }
        raw.update(overrides)
        return raw

    def _real_outcome(self, outcome_id=None, *, league=None, known_from=None):
        outcome_id = outcome_id or self.outcome_id
        outcome = copy.deepcopy(self.outcomes[outcome_id])
        outcome.pop("gradingFinal", None)
        outcome["source"] = "recorded_appearance_revision"
        outcome["authoritative"] = True
        outcome["revisionId"] = f"revision:{outcome_id}"
        outcome["bodySha256"] = "d" * 64
        if league not in (None, ""):
            outcome["league"] = league
        if known_from not in (None, ""):
            outcome["revisionKnownFrom"] = known_from
        return outcome

    def _build(self, raws, outcomes=None, *, cases_by_id=None, **kwargs):
        cases_by_id = cases_by_id or self.cases_by_id
        params = dict(
            current_block_id="fold_2",
            current_fold_number=2,
            current_earliest_origin=self.current_origin,
            current_fit_information_cutoff=self.current_cutoff,
            scoring_weights=self.primary_weights,
            scoring_version=self.scoring_version,
            feature_version=mf.FEATURE_VERSION,
            model_version=a09d.A09D_CANDIDATE_VERSION,
            require_authoritative=True,
        )
        params.update(kwargs)
        return a09d.build_earlier_oof_residual_rows(
            raws, cases_by_id,
            outcomes if outcomes is not None else self.outcomes, **params)

    def _valid_ledger(self):
        outcome = self._real_outcome()
        rows, identity = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: outcome})
        self.assertEqual(len(rows), 1)
        return {"identity": identity, "rows": rows}

    def _ledger_with_rows(self, identity, rows, **identity_updates):
        """Recompute consistency summaries so only the targeted check fails."""
        rows = copy.deepcopy(rows)
        ident = copy.deepcopy(identity)
        ident["rowsSha256"] = a09d._canonical_sha256(rows)
        ident["rowCount"] = len(rows)
        outcome_ids = sorted({
            str(row.get("outcomeId")) for row in rows
            if row.get("outcomeId") not in (None, "")})
        case_ids = sorted({
            str(row.get("sourceCaseId")) for row in rows
            if row.get("sourceCaseId") not in (None, "")})
        ident["outcomeIds"] = outcome_ids
        ident["outcomeIdsSha256"] = a09d._canonical_sha256(outcome_ids)
        ident["sourceCaseIds"] = case_ids
        ident["sourceCaseIdsSha256"] = a09d._canonical_sha256(case_ids)
        fold_counts = {}
        for row in rows:
            key = str(int(row.get("fold") or 0))
            fold_counts[key] = fold_counts.get(key, 0) + 1
        ident["sourceFoldCounts"] = fold_counts
        known_values = []
        input_values = []
        target_values = []
        for row in rows:
            if row.get("revisionKnownFrom"):
                known_values.append(a09d.replay.canonical_timestamp(
                    row["revisionKnownFrom"]))
            if row.get("maxInputAvailability"):
                input_values.append(a09d.replay.canonical_timestamp(
                    row["maxInputAvailability"]))
            if row.get("targetDate"):
                target_values.append(str(row["targetDate"])[:10])
        if known_values:
            ident["maxKnownTimestampUsed"] = max(
                known_values, key=a09d.replay.parse_timestamp)
            ident["maxOutcomeRevisionAvailability"] = ident[
                "maxKnownTimestampUsed"]
        if input_values:
            ident["maxInputAvailability"] = max(
                input_values, key=a09d.replay.parse_timestamp)
        if target_values:
            ident["maxTargetDateUsed"] = max(target_values)
        membership = ident.get("membership")
        if isinstance(membership, dict):
            membership["selectedOutcomeIds"] = outcome_ids
            membership["selectedOutcomeIdsSha256"] = a09d._canonical_sha256(
                outcome_ids)
            membership["selectedCaseIds"] = case_ids
            membership["selectedCaseIdsSha256"] = a09d._canonical_sha256(
                case_ids)
            membership["outcomeOverlapCount"] = 0
            membership["caseOverlapCount"] = 0
            membership["targetOverlapCount"] = 0
        ident.update(identity_updates)
        return {"identity": ident, "rows": rows}

    def _compact_summary(self, *, authoritative=True, **updates):
        identity = {
            "ledgerVersion": a09d.RESIDUAL_LEDGER_VERSION,
            "identityVersion": a09d.RESIDUAL_EVIDENCE_VERSION,
            "contractVersion": a09d.COMPOSER_EVIDENCE_CONTRACT_VERSION,
            "cutoffContractVersion": a09d.COMPOSER_CUTOFF_CONTRACT_VERSION,
            "blockId": "fold_2",
            "currentBlockId": "fold_2",
            "currentFold": 2,
            "earliestValidationOrigin": "2026-01-29T12:00:00Z",
            "currentFitInformationCutoff": "2026-01-28T23:59:59Z",
            "currentFitInformationCutoffBoundary": "2026-01-28T23:59:59+00:00",
            "currentFitInformationCutoffSource": (
                "explicit_current_block_fit_information_cutoff"),
            "currentFitInformationCutoffAuthoritative": True,
            "currentFitInformationCutoffInclusiveAtBoundary": True,
            "currentFitCutoffStrictlyBeforeCurrentOrigin": True,
            "currentFitCutoffError": None,
            "effectiveAvailabilityBoundary": "2026-01-28T23:59:59+00:00",
            "scoringVersion": self.scoring_version,
            "scoringWeightsSha256": a09d._canonical_sha256(
                a09d._json_safe({
                    str(k): float(v)
                    for k, v in self.primary_weights.items()})),
            "scoringIdentity": {
                "scoringVersion": self.scoring_version,
                "scoringWeightsSha256": a09d._canonical_sha256(
                    a09d._json_safe({
                        str(k): float(v)
                        for k, v in self.primary_weights.items()})),
            },
            "featureVersion": mf.FEATURE_VERSION,
            "modelVersion": a09d.A09D_CANDIDATE_VERSION,
            "leagueId": "fixture-league-primary",
            "season": "2026",
            "rowCount": 1,
            "rowsSha256": "e" * 64,
            "outcomeIds": ["outcome-compact-1"],
            "outcomeIdsSha256": a09d._canonical_sha256(
                ["outcome-compact-1"]),
            "sourceCaseIds": ["case-compact-1"],
            "sourceCaseIdsSha256": a09d._canonical_sha256(
                ["case-compact-1"]),
            "sourceFoldCounts": {"1": 1},
            "maxKnownTimestampUsed": "2026-01-20T12:00:00Z",
            "maxOutcomeRevisionAvailability": "2026-01-20T12:00:00Z",
            "maxInputAvailability": "2026-01-20T12:00:00Z",
            "maxTargetDateUsed": "2026-01-20",
            "allRowsStrictlyEarlierThanCurrentOrigin": True,
            "allRowsOutOfFold": True,
            "allRowsExactOutcomeObservationTimestamp": True,
            "authoritative": authoritative,
            "fixtureMarker": False,
            "syntheticOnly": False,
            "notRealEvidence": False,
            "evidenceKind": a09d.REAL_EVIDENCE_KIND,
            "membership": {
                "evaluatedBlockId": "fold_2",
                "evaluatedCaseIds": ["evaluated-case-1"],
                "evaluatedOutcomeIds": ["evaluated-outcome-1"],
                "evaluatedCaseIdsSha256": a09d._canonical_sha256(
                    ["evaluated-case-1"]),
                "evaluatedOutcomeIdsSha256": a09d._canonical_sha256(
                    ["evaluated-outcome-1"]),
                "selectedCaseIds": ["case-compact-1"],
                "selectedOutcomeIds": ["outcome-compact-1"],
                "selectedCaseIdsSha256": a09d._canonical_sha256(
                    ["case-compact-1"]),
                "selectedOutcomeIdsSha256": a09d._canonical_sha256(
                    ["outcome-compact-1"]),
                "caseOverlapCount": 0,
                "outcomeOverlapCount": 0,
                "targetOverlapCount": 0,
                "disjointFromEvaluatedBlock": True,
            },
        }
        identity.update(updates)
        return {"identity": identity}


class CompactLedgerD21Tests(ResidualLedgerD21Base):
    def test_compact_authoritative_summary_rejections_and_reporting(self):
        # Exact audit reproduction shape: rejected even though it lacks some
        # newer summary fields.
        exact = {
            "ledgerVersion": a09d.RESIDUAL_LEDGER_VERSION,
            "authoritative": True,
            "rowCount": 1,
            "currentFold": 2,
            "blockId": "fold_2",
            "currentFitInformationCutoff": "2026-01-28T23:59:59Z",
            "earliestValidationOrigin": "2026-01-29T12:00:00Z",
            "maxKnownTimestampUsed": "2026-02-02T00:00:00Z",
            "outcomeIds": ["overlap"],
            "currentFitCutoffStrictlyBeforeCurrentOrigin": True,
            "allRowsStrictlyEarlierThanCurrentOrigin": True,
            "allRowsOutOfFold": True,
        }
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                {"identity": exact}, require_authoritative=True,
                current_block_id="fold_2", current_fold=2,
                current_block_membership={"outcomeIds": ["overlap"]})
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_summary_incomplete")
        # Complete summary: a Feb 2 observation claim against Jan 28 cutoff.
        late_known = self._compact_summary(
            maxKnownTimestampUsed="2026-02-02T00:00:00Z",
            maxOutcomeRevisionAvailability="2026-02-02T00:00:00Z")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                late_known, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        # Summary used-availability after cutoff is also leakage.
        late_input = self._compact_summary(
            maxInputAvailability="2026-01-29T00:00:00Z")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                late_input, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        # Summary observation at the earliest evaluated origin is rejected
        # (without a cutoff bound the exact earliest-origin check fires).
        at_origin = self._compact_summary(
            authoritative=False,
            maxKnownTimestampUsed="2026-01-29T12:00:00Z",
            maxOutcomeRevisionAvailability="2026-01-29T12:00:00Z",
            maxInputAvailability="2026-01-29T12:00:00Z")
        at_origin["identity"].pop("currentFitInformationCutoff", None)
        at_origin["identity"].pop(
            "currentFitInformationCutoffBoundary", None)
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                at_origin, require_authoritative=False,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_origin_leakage")
        # With a normal cutoff earlier than the origin, a summary observation
        # at/after origin is caught as cutoff leakage first.
        at_origin_strict = self._compact_summary(
            maxKnownTimestampUsed="2026-01-29T12:00:00Z",
            maxOutcomeRevisionAvailability="2026-01-29T12:00:00Z",
            maxInputAvailability="2026-01-29T12:00:00Z")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                at_origin_strict, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        # Cutoff equal to earliest origin rejected.
        equal_cutoff = self._compact_summary(
            currentFitInformationCutoff="2026-01-29T12:00:00Z",
            currentFitInformationCutoffBoundary=(
                "2026-01-29T12:00:00+00:00"))
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                equal_cutoff, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(
            ctx.exception.code,
            "current_fit_cutoff_not_strictly_before_current_origin")
        # Target date at earliest origin date rejected.
        late_target = self._compact_summary(
            maxTargetDateUsed="2026-01-29")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                late_target, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_target_leakage")
        # Overlapping evaluated outcome rejected even for a row-less summary.
        overlap = self._compact_summary(
            outcomeIds=["evaluated-outcome-1"],
            outcomeIdsSha256=a09d._canonical_sha256(
                ["evaluated-outcome-1"]),
            membership={
                **self._compact_summary()["identity"]["membership"],
                "selectedOutcomeIds": ["evaluated-outcome-1"],
                "selectedOutcomeIdsSha256": a09d._canonical_sha256(
                    ["evaluated-outcome-1"]),
            })
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                overlap, require_authoritative=True,
                current_block_id="fold_2", current_fold=2,
                current_block_membership={
                    "outcomeIds": ["evaluated-outcome-1"]})
        self.assertEqual(ctx.exception.code, "dependence_target_overlap")
        # A clean row-less authoritative summary still cannot resolve rows.
        clean = self._compact_summary()
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                clean, require_authoritative=True,
                current_block_id="fold_2", current_fold=2,
                current_block_membership={
                    "outcomeIds": ["evaluated-outcome-1"],
                    "caseIds": ["evaluated-case-1"]})
        self.assertEqual(ctx.exception.code, "residual_ledger_rows_unresolved")
        # Even a non-authoritative request rejects an unbacked authoritative
        # nonempty compact claim.
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                clean, require_authoritative=False,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_ledger_rows_unresolved")
        # Compact non-authoritative reporting is allowed, but unperformed
        # checks are reported unavailable (None), never True.
        report_only = self._compact_summary(authoritative=False)
        report = a09d.validate_dependence_residual_ledger(
            report_only, require_authoritative=False,
            current_block_id="fold_2", current_fold=2,
            current_block_membership={
                "outcomeIds": ["evaluated-outcome-1"],
                "caseIds": ["evaluated-case-1"]})
        self.assertTrue(report["valid"])
        self.assertTrue(report["summaryOnly"])
        self.assertFalse(report["rowsPresent"])
        self.assertFalse(report["available"])
        self.assertFalse(report["authoritative"])
        for key in ("rowsHash", "rowCount", "rowFieldCompleteness",
                    "outOfFold", "exactObservationTimestamps",
                    "exactOriginAndFitAvailability", "producerFitIdentity",
                    "residualChannelsFinite", "residualRatesRecomputed",
                    "uniqueOutcomes", "fitEvidenceBeforePredictionOrigin"):
            self.assertIsNone(report["checks"][key], key)
            self.assertIn(key, report["unavailableChecks"])
        self.assertTrue(report["checks"]["summaryCutoffAndEarliestBounds"])
        self.assertTrue(report["checks"]["disjointEvaluatedBlock"])
        self.assertTrue(report["checks"]["scoringAndConfigIdentity"])

    def test_compact_canonical_source_and_resolver(self):
        ledger = self._valid_ledger()
        tmp = Path(tempfile.mkdtemp(prefix="d21-source-"))
        try:
            rows_path = tmp / "retained_residual_rows.json"
            rows_path.write_text(json.dumps({
                "rows": ledger["rows"]}, sort_keys=True), encoding="utf-8")
            compact = {
                "identity": copy.deepcopy(ledger["identity"]),
                "canonicalRowsSource": {
                    "kind": "json_file",
                    "path": str(rows_path),
                    "rowsSha256": ledger["identity"]["rowsSha256"],
                },
            }
            report = a09d.validate_dependence_residual_ledger(
                compact, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
            self.assertTrue(report["rowsPresent"])
            self.assertTrue(report["checks"]["rowsHash"])
            self.assertTrue(
                report["checks"]["rowsResolvedFromCanonicalSource"])
            self.assertEqual(report["rowsResolvedFrom"]["kind"], "json_file")
            self.assertEqual(report["rowsResolvedFrom"]["rowsSha256"],
                             ledger["identity"]["rowsSha256"])
            # Tampered source file cannot resolve authoritative rows.
            tampered = copy.deepcopy(ledger["rows"])
            tampered[0]["residualRates"]["pts"] += 1.0
            rows_path.write_text(json.dumps({
                "rows": tampered}, sort_keys=True), encoding="utf-8")
            with self.assertRaises(a09d.A09DEvidenceError) as ctx:
                a09d.validate_dependence_residual_ledger(
                    compact, require_authoritative=True,
                    current_block_id="fold_2", current_fold=2)
            self.assertEqual(ctx.exception.code,
                             "residual_ledger_rows_unresolved")
            # Caller-supplied exact-rows resolver seam works and fails closed.
            calls = []

            def resolver(source, identity=None, context=None):
                calls.append(source)
                return {"rows": ledger["rows"], "sourceId": "retained-1"}

            compact_resolver = {
                "identity": copy.deepcopy(ledger["identity"]),
                "canonicalRowsSource": {"kind": "retained_store",
                                        "sourceId": "retained-1"},
            }
            resolved = a09d.validate_dependence_residual_ledger(
                compact_resolver, require_authoritative=True,
                rows_resolver=resolver, current_block_id="fold_2",
                current_fold=2)
            self.assertTrue(calls)
            self.assertEqual(resolved["rowsResolvedFrom"]["kind"],
                             "rows_resolver")
            self.assertEqual(resolved["rowsResolvedFrom"]["sourceId"],
                             "retained-1")

            def refusing_resolver(source, identity=None, context=None):
                return {"available": False, "reason": "retained_source_missing"}

            with self.assertRaises(a09d.A09DEvidenceError) as ctx:
                a09d.validate_dependence_residual_ledger(
                    compact_resolver, require_authoritative=True,
                    rows_resolver=refusing_resolver,
                    current_block_id="fold_2", current_fold=2)
            self.assertEqual(ctx.exception.code,
                             "residual_ledger_rows_unresolved")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class FullRowLedgerD21Tests(ResidualLedgerD21Base):
    def test_full_rows_missing_evidence_and_invalid_channels(self):
        ledger = self._valid_ledger()
        identity = ledger["identity"]
        row = ledger["rows"][0]
        # Each required field removal is rejected for an authoritative ledger.
        cases = [
            ("origin", [("origin", None), ("predictionOrigin", None)]),
            ("fitEvidenceMaxInputAvailability", None),
            ("residualRates", None),
            ("rawPredictionDigest", None),
            ("producerFitId", None),
            ("outcomeRevisionHash", None),
        ]
        for label, removals in cases:
            rows = [copy.deepcopy(row)]
            if removals is None:
                rows[0].pop(label, None)
            else:
                for key, _ in removals:
                    rows[0].pop(key, None)
            entry = self._ledger_with_rows(identity, rows)
            with self.assertRaises(a09d.A09DEvidenceError) as ctx:
                a09d.validate_dependence_residual_ledger(
                    entry, require_authoritative=True,
                    current_block_id="fold_2", current_fold=2)
            self.assertEqual(ctx.exception.code,
                             "residual_ledger_row_incomplete", label)
        # Full rows without the recorded rows digest rejected strictly, and
        # non-strict validation reports rowsHash unavailable rather than true.
        no_digest_identity = copy.deepcopy(identity)
        no_digest_identity.pop("rowsSha256", None)
        no_digest_identity["authoritative"] = False
        no_digest = {"identity": no_digest_identity,
                     "rows": copy.deepcopy(ledger["rows"])}
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                no_digest, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_rows_digest_missing")
        nonstrict = a09d.validate_dependence_residual_ledger(
            no_digest, require_authoritative=False,
            current_block_id="fold_2", current_fold=2)
        self.assertIsNone(nonstrict["checks"]["rowsHash"])
        self.assertIn("rowsHash", nonstrict["unavailableChecks"])
        # Missing channel / nonfinite channel / recompute mismatch.
        missing_channel = [copy.deepcopy(row)]
        missing_channel[0]["residualRates"].pop("ast", None)
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, missing_channel),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_channels_missing")
        nonfinite = [copy.deepcopy(row)]
        nonfinite[0]["residualRates"]["pts"] = float("nan")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, nonfinite),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_channels_nonfinite")
        mismatch = [copy.deepcopy(row)]
        mismatch[0]["residualRates"]["pts"] += 0.25
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, mismatch),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code,
                         "residual_rate_recompute_mismatch")

    def test_actual_used_availability_and_summary_checks(self):
        ledger = self._valid_ledger()
        identity = ledger["identity"]
        row = ledger["rows"][0]
        # Missing actual used maxInputAvailability rejected.
        rows = [copy.deepcopy(row)]
        rows[0].pop("maxInputAvailability", None)
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, rows),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_ledger_row_incomplete")
        # Row-level actual availability after the fit cutoff rejected even
        # when the identity summary keeps the valid earlier value.
        late_rows = [copy.deepcopy(row)]
        late_rows[0]["maxInputAvailability"] = (
            "2025-12-19T12:00:00.000001+00:00")
        late_entry = self._ledger_with_rows(
            identity, late_rows,
            maxInputAvailability=identity["maxInputAvailability"])
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                late_entry, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        # Row-level actual availability at/after the earliest evaluated
        # origin is rejected; with an earlier cutoff present the cutoff check
        # reports first, and with no cutoff bound the exact origin check fires.
        origin_rows = [copy.deepcopy(row)]
        origin_rows[0]["maxInputAvailability"] = self.current_origin
        origin_entry = self._ledger_with_rows(
            identity, origin_rows,
            maxInputAvailability=identity["maxInputAvailability"])
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                origin_entry, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        origin_identity = copy.deepcopy(identity)
        origin_identity["authoritative"] = False
        origin_identity.pop("currentFitInformationCutoff", None)
        origin_identity.pop("currentFitInformationCutoffBoundary", None)
        origin_no_cutoff = self._ledger_with_rows(
            origin_identity, origin_rows,
            maxInputAvailability=origin_identity["maxInputAvailability"])
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                origin_no_cutoff, require_authoritative=False,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_origin_leakage")
        # Actual availability earlier than the retained observation/fit
        # evidence is rejected at the row level.
        early_rows = [copy.deepcopy(row)]
        early_rows[0]["maxInputAvailability"] = "2025-10-01T00:00:00+00:00"
        early_entry = self._ledger_with_rows(
            identity, early_rows,
            maxInputAvailability=identity["maxInputAvailability"])
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                early_entry, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_ledger_row_incomplete")
        # Missing per-head fit evidence timing mapping.
        no_fit = [copy.deepcopy(row)]
        no_fit[0].pop("fitEvidence", None)
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, no_fit),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_ledger_row_incomplete")
        # Consumed fit evidence flag and exact cutoff leakage.
        flagged = [copy.deepcopy(row)]
        flagged[0]["fitEvidence"]["counts"][
            "cutoffStrictlyBeforeOrigin"] = False
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, flagged),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_fit_evidence_leakage")
        leak_fit = [copy.deepcopy(row)]
        for head in leak_fit[0]["fitEvidence"].values():
            head["fitInformationCutoff"] = row["origin"]
        leak_fit[0]["fitEvidenceMaxInputAvailability"] = row["origin"]
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, leak_fit),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_fit_evidence_leakage")
        # Full-row identity summary cutoff bounds are re-verified.
        late_summary = self._ledger_with_rows(
            identity, [copy.deepcopy(row)],
            maxKnownTimestampUsed="2025-12-19T12:00:00.000001+00:00",
            maxOutcomeRevisionAvailability="2025-12-19T12:00:00.000001+00:00")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                late_summary, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        # Hash-consistent row summary disagreements are tamper.
        summary_overrides = (
            ("maxKnownTimestampUsed", {
                "maxKnownTimestampUsed": "2025-10-20T00:00:00+00:00",
                "maxOutcomeRevisionAvailability": "2025-10-20T00:00:00+00:00"}),
            ("maxTargetDateUsed", {"maxTargetDateUsed": "2025-10-20"}),
            ("sourceFoldCounts", {"sourceFoldCounts": {"1": 2}}),
            ("outcomeIds", {
                "outcomeIds": ["other-outcome"],
                "outcomeIdsSha256": a09d._canonical_sha256(
                    ["other-outcome"])}),
            ("sourceCaseIds", {
                "sourceCaseIds": ["other-case"],
                "sourceCaseIdsSha256": a09d._canonical_sha256(
                    ["other-case"])}),
        )
        for label, overrides in summary_overrides:
            entry = self._ledger_with_rows(
                identity, [copy.deepcopy(row)], **overrides)
            with self.assertRaises(a09d.A09DEvidenceError) as ctx:
                a09d.validate_dependence_residual_ledger(
                    entry, require_authoritative=True,
                    current_block_id="fold_2", current_fold=2)
            self.assertEqual(ctx.exception.code, "dependence_rows_tamper",
                             label)

    def test_exact_boundaries_fit_scope_scoring_duplicates_hash_and_revisions(self):
        ledger = self._valid_ledger()
        identity = ledger["identity"]
        row = ledger["rows"][0]
        # Valid ledger passes strict validation and logs exact revisions.
        report = a09d.validate_dependence_residual_ledger(
            ledger, require_authoritative=True, current_block_id="fold_2",
            current_fold=2)
        self.assertTrue(report["valid"])
        self.assertEqual(report["uniqueOutcomeCount"], 1)
        self.assertEqual(report["duplicateOutcomeCount"], 0)
        self.assertTrue(report["outcomeRevisions"])
        revision = report["outcomeRevisions"][0]
        self.assertEqual(revision["outcomeRevisionId"],
                         row["outcomeRevisionId"])
        self.assertEqual(revision["outcomeRevisionHash"],
                         row["outcomeRevisionHash"])
        self.assertEqual(revision["outcomeRevisionSource"],
                         row["outcomeRevisionSource"])
        self.assertEqual(revision["revisionKnownFrom"],
                         row["revisionKnownFrom"])
        self.assertEqual(report["outcomeRevisionsSha256"],
                         a09d._canonical_sha256(report["outcomeRevisions"]))
        self.assertEqual(report["scoringIdentity"]["scoringVersion"],
                         self.scoring_version)
        self.assertEqual(report["scoringIdentity"]["featureVersion"],
                         mf.FEATURE_VERSION)
        self.assertEqual(report["scoringIdentity"]["leagueId"],
                         row["league"])
        self.assertTrue(report["checks"]["disjointEvaluatedBlock"])
        # Exact cutoff boundary (revisionKnownFrom == cutoff) accepted.
        boundary_outcome = self._real_outcome(known_from=self.current_cutoff)
        boundary_rows, boundary_identity = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: boundary_outcome})
        self.assertEqual(len(boundary_rows), 1)
        boundary_report = a09d.validate_dependence_residual_ledger(
            {"identity": boundary_identity, "rows": boundary_rows},
            require_authoritative=True, current_block_id="fold_2",
            current_fold=2)
        self.assertTrue(boundary_report["checks"]["rowsHash"])
        # One microsecond after cutoff rejected as cutoff leakage.
        late_rows = copy.deepcopy(ledger["rows"])
        late_rows[0]["revisionKnownFrom"] = (
            "2025-12-19T12:00:00.000001+00:00")
        late_entry = self._ledger_with_rows(
            identity, late_rows,
            maxKnownTimestampUsed=self.current_cutoff,
            maxOutcomeRevisionAvailability=self.current_cutoff,
            maxInputAvailability=self.current_cutoff)
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                late_entry, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        # Prediction origin at earliest evaluated origin rejected.
        origin_rows = copy.deepcopy(ledger["rows"])
        origin_rows[0]["origin"] = self.current_origin
        origin_rows[0]["predictionOrigin"] = self.current_origin
        origin_entry = self._ledger_with_rows(
            identity, origin_rows,
            maxKnownTimestampUsed=self.current_cutoff,
            maxOutcomeRevisionAvailability=self.current_cutoff,
            maxInputAvailability=self.current_cutoff,
            maxTargetDateUsed="2025-10-27")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                origin_entry, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_origin_leakage")
        # Observation at earliest evaluated origin is caught as cutoff leakage
        # when a normal earlier cutoff is present.
        at_origin_rows = copy.deepcopy(ledger["rows"])
        at_origin_rows[0]["revisionKnownFrom"] = self.current_origin
        at_origin_entry = self._ledger_with_rows(
            identity, at_origin_rows,
            maxKnownTimestampUsed=self.current_cutoff,
            maxOutcomeRevisionAvailability=self.current_cutoff,
            maxInputAvailability=self.current_cutoff)
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                at_origin_entry, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        # Cutoff equal to earliest origin rejected.
        equal_identity = copy.deepcopy(identity)
        equal_identity["currentFitInformationCutoff"] = self.current_origin
        equal_identity["currentFitInformationCutoffBoundary"] = (
            self.current_origin)
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                {"identity": equal_identity, "rows": ledger["rows"]},
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(
            ctx.exception.code,
            "current_fit_cutoff_not_strictly_before_current_origin")
        # Missing origin rejected even when rows hash refreshed.
        no_origin_rows = [copy.deepcopy(row)]
        no_origin_rows[0].pop("origin", None)
        no_origin_rows[0].pop("predictionOrigin", None)
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, no_origin_rows),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_ledger_row_incomplete")
        # Fit availability disagreement / leakage.
        fit_mismatch = [copy.deepcopy(row)]
        fit_mismatch[0]["fitEvidenceMaxInputAvailability"] = (
            "2025-10-17T00:00:00+00:00")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, fit_mismatch),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_ledger_fit_mismatch")
        fit_leak = [copy.deepcopy(row)]
        for head in fit_leak[0]["fitEvidence"].values():
            head["fitInformationCutoff"] = row["origin"]
            head["maxInputAvailability"] = row["origin"]
        fit_leak[0]["fitEvidenceMaxInputAvailability"] = row["origin"]
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, fit_leak),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code,
                         "dependence_fit_evidence_leakage")
        # Wrong fit: row block manifest / producer fit head set / expected
        # block manifest mismatch.
        wrong_fit = [copy.deepcopy(row)]
        wrong_fit[0]["currentBlockManifestSha256"] = "f" * 64
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, wrong_fit),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_ledger_fit_mismatch")
        wrong_head = [copy.deepcopy(row)]
        wrong_head[0]["producerFitManifestSha256"]["extra"] = "e" * 64
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, wrong_head),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_ledger_fit_mismatch")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                ledger, require_authoritative=True, current_block_id="fold_2",
                current_fold=2,
                current_block_manifest_sha256="0" * 64)
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_manifest_mismatch")
        # Wrong scope and scoring/config identities.
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                ledger, require_authoritative=True, current_block_id="fold_2",
                current_fold=2, expected_league_id="other-league")
        self.assertEqual(ctx.exception.code, "residual_ledger_scope_mismatch")
        wrong_scope = [copy.deepcopy(row)]
        wrong_scope[0]["league"] = "other-league"
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, wrong_scope),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_ledger_scope_mismatch")
        wrong_scoring = [copy.deepcopy(row)]
        wrong_scoring[0]["scoringVersion"] = "alternate-scoring"
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, wrong_scoring),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_scoring_mismatch")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                ledger, require_authoritative=True, current_block_id="fold_2",
                current_fold=2, expected_scoring_version="alternate")
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_scoring_mismatch")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                ledger, require_authoritative=True, current_block_id="fold_2",
                current_fold=2,
                expected_scoring_weights=dict(mr.ALTERNATE_WEIGHTS))
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_scoring_mismatch")
        wrong_feature = [copy.deepcopy(row)]
        wrong_feature[0]["featureVersion"] = "other-features"
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, wrong_feature),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_ledger_model_mismatch")
        # Duplicate outcomes rejected even after refreshing hashes/summaries.
        duplicate_rows = [copy.deepcopy(row), copy.deepcopy(row)]
        duplicate_rows[1]["sourceCaseId"] = "other-source-case"
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, duplicate_rows),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_duplicate_outcome")
        # Hash and count disagreement rejected.
        tampered_rows = copy.deepcopy(ledger["rows"])
        tampered_rows[0]["residualRates"]["pts"] += 1.0
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                {"identity": identity, "rows": tampered_rows},
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_rows_tamper")
        wrong_count = {"identity": copy.deepcopy(identity),
                       "rows": copy.deepcopy(ledger["rows"])}
        wrong_count["identity"]["rowCount"] = 2
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                wrong_count, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_rows_tamper")
        # Optional independent retained-outcome-revision verifier seam.
        verified = a09d.validate_dependence_residual_ledger(
            ledger, require_authoritative=True, current_block_id="fold_2",
            current_fold=2, outcome_revision_resolver=lambda info: True)
        self.assertTrue(
            verified["outcomeRevisionIndependentVerification"])
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                ledger, require_authoritative=True, current_block_id="fold_2",
                current_fold=2,
                outcome_revision_resolver=lambda info: {
                    "verified": False, "reason": "revision_missing"})
        self.assertEqual(
            ctx.exception.code, "residual_ledger_outcome_revision_mismatch")
        # Embedded membership summary conflict rejected.
        bad_membership = copy.deepcopy(identity)
        bad_membership["membership"]["disjointFromEvaluatedBlock"] = False
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                {"identity": bad_membership, "rows": ledger["rows"]},
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_target_overlap")

    def test_empty_unavailable_ledger_fallback_provenance(self):
        empty_identity = {
            "identityVersion": a09d.RESIDUAL_EVIDENCE_VERSION,
            "ledgerVersion": a09d.RESIDUAL_LEDGER_VERSION,
            "blockId": "fold_1",
            "currentFold": 1,
            "rowsSha256": a09d._canonical_sha256([]),
            "rowCount": 0,
            "authoritative": False,
            "fixtureMarker": False,
            "unavailableReason": "no_verified_earlier_oof_residual_rows",
        }
        entry = {"identity": empty_identity, "rows": []}
        report = a09d.validate_dependence_residual_ledger(
            entry, require_authoritative=True, current_block_id="fold_1",
            current_fold=1)
        self.assertTrue(report["valid"])
        self.assertTrue(report["emptyUnavailable"])
        self.assertFalse(report["available"])
        self.assertFalse(report["authoritative"])
        self.assertTrue(report["fallbackProvenance"][
            "independentReferenceRetained"])
        self.assertEqual(
            report["fallbackProvenance"]["reason"],
            "no_verified_earlier_oof_residual_rows")
        for key in ("rowsHash", "rowCount", "outOfFold",
                    "exactObservationTimestamps",
                    "fitEvidenceBeforePredictionOrigin",
                    "residualChannelsFinite", "uniqueOutcomes"):
            self.assertIsNone(report["checks"][key], key)
            self.assertIn(key, report["unavailableChecks"])
        claiming = copy.deepcopy(entry)
        claiming["identity"]["authoritative"] = True
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                claiming, require_authoritative=True,
                current_block_id="fold_1", current_fold=1)
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_empty_authority_conflict")
        # Existing independent-reference fallback remains explicit in the
        # dependence estimator when no earlier residuals are available.
        correlation, metadata = mc.estimate_oof_residual_correlation(
            [], as_of_origin=self.current_origin,
            as_of_target_date="2025-10-27", min_rows=1)
        self.assertIsNone(correlation)
        self.assertFalse(metadata["available"])
        self.assertEqual(metadata["reason"],
                         "INSUFFICIENT_RESIDUAL_RANK_COVERAGE")
        self.assertEqual(metadata["rowCount"], 0)

    def test_genuine_empty_fallback_replay(self):
        # Builder with no eligible earlier rows produces a genuine empty
        # non-authoritative ledger that stays on the independent fallback.
        rows, identity = self._build({})
        self.assertEqual(rows, [])
        self.assertEqual(identity.get("rowCount"), 0)
        self.assertFalse(identity.get("authoritative"))
        self.assertEqual(identity.get("unavailableReason"),
                         "no_verified_earlier_oof_residual_rows")
        ledger = {"identity": identity, "rows": rows}
        report = a09d.validate_dependence_residual_ledger(
            ledger, require_authoritative=True, current_block_id="fold_2",
            current_fold=2)
        self.assertTrue(report["valid"])
        self.assertTrue(report["emptyUnavailable"])
        self.assertFalse(report["available"])
        self.assertFalse(report["authoritative"])
        provenance = report["fallbackProvenance"]
        self.assertTrue(provenance["independentReferenceRetained"])
        self.assertEqual(provenance["reason"],
                         "no_verified_earlier_oof_residual_rows")
        self.assertEqual(provenance["ledgerRowCount"], 0)
        for key in ("rowsHash", "rowCount", "rowFieldCompleteness",
                    "outOfFold", "exactObservationTimestamps",
                    "exactOriginAndFitAvailability", "producerFitIdentity",
                    "residualChannelsFinite", "residualRatesRecomputed",
                    "uniqueOutcomes", "fitEvidenceBeforePredictionOrigin"):
            self.assertIsNone(report["checks"][key], key)
            self.assertIn(key, report["unavailableChecks"])
        # Replay through the ensemble consumer: the genuine empty ledger is
        # accepted as fallback and carries its provenance without claiming
        # row-level checks.
        package = ev.build_synthetic_evidence_package(
            ensemble_kind="score_only")
        component_id = package["componentIds"][0]
        package["components"][component_id][
            "dependencePriorResidualRows"] = {
                "fold_2": copy.deepcopy(ledger)}
        self.assertTrue(ev.validate_ensemble_package(package).get(
            "valid", True))
        result = ev._validate_dependence_ledgers(
            package, context="d21 empty fallback replay",
            require_authoritative=True,
            evaluated_membership={"outcomeIds": ["evaluated-outcome-1"],
                                  "caseIds": ["evaluated-case-1"],
                                  "targetDates": []},
            scoring_version=self.scoring_version,
            scoring_weights=self.primary_weights,
            feature_version=mf.FEATURE_VERSION)
        self.assertTrue(result["present"])
        entry = next(item for item in result["ledgers"]
                     if item.get("emptyUnavailable"))
        self.assertTrue(entry["emptyUnavailable"])
        self.assertTrue(entry["fallbackProvenance"][
            "independentReferenceRetained"])
        self.assertIn("rowsHash", entry["unavailableChecks"])
        self.assertIsNone(entry["checks"]["rowsHash"])
        # The estimator retains its existing independent-reference fallback.
        correlation, metadata = mc.estimate_oof_residual_correlation(
            rows, as_of_origin=self.current_origin,
            as_of_target_date="2025-10-27", min_rows=1)
        self.assertIsNone(correlation)
        self.assertFalse(metadata["available"])
        self.assertEqual(metadata["reason"],
                         "INSUFFICIENT_RESIDUAL_RANK_COVERAGE")
        self.assertEqual(metadata["rowCount"], 0)
        self.assertFalse(metadata["authoritative"])

    def _package_ledger(self, package):
        """Build a compatible producer fixture matching package context."""
        league = package.get("leagueId")
        cases = copy.deepcopy(self.cases)
        cases_by_id = {}
        for case in cases:
            case["league"] = league
            cases_by_id[str(case["caseId"])] = case
        outcome = self._real_outcome(league=league)
        raw = self._raw(case=self.case, league=league)
        rows, identity = self._build(
            {self.case["caseId"]: raw},
            outcomes={self.outcome_id: outcome},
            cases_by_id=cases_by_id,
            league_id=league)
        self.assertEqual(len(rows), 1)
        return {"identity": identity, "rows": rows}

    def test_ensemble_consumer_membership_scope_scoring_and_compact(self):
        package = ev.build_synthetic_evidence_package(
            ensemble_kind="score_only")
        component_id = package["componentIds"][0]
        bundle = package["components"][component_id]
        evaluated_cases = [
            case for case in bundle["cases"]
            if str(case.get("fold")) not in ("1", "2", "3", "4")
            or str(case.get("split") or case.get("evaluationSplit"))
            in ("development", "confirmation", "untouched_holdout")]
        evaluated_outcome = evaluated_cases[0]["outcomeId"]
        evaluated_case = evaluated_cases[0]["caseId"]
        package_ledger = self._package_ledger(package)
        # Valid matching producer fixture is accepted downstream.
        valid_pkg = copy.deepcopy(package)
        valid_pkg["components"][component_id][
            "dependencePriorResidualRows"] = {
                "fold_2": copy.deepcopy(package_ledger)}
        validated = ev.validate_ensemble_package(valid_pkg)
        self.assertTrue(validated.get("valid", True))
        # Same valid ledger through durable canonical JSON source accepted.
        tmp = Path(tempfile.mkdtemp(prefix="d21-ens-"))
        try:
            source_path = tmp / "rows.json"
            source_path.write_text(json.dumps(
                {"rows": package_ledger["rows"]}, sort_keys=True),
                encoding="utf-8")
            compact_source = {
                "identity": copy.deepcopy(package_ledger["identity"]),
                "canonicalRowsSource": {
                    "kind": "json_file", "path": str(source_path),
                    "rowsSha256":
                        package_ledger["identity"]["rowsSha256"]},
            }
            from_source = copy.deepcopy(package)
            from_source["components"][component_id][
                "dependencePriorResidualRows"] = {"fold_2": compact_source}
            self.assertTrue(ev.validate_ensemble_package(
                from_source).get("valid", True))
            # Caller-supplied resolver seam through ensemble entry point.
            def resolver(source, identity=None, context=None):
                return {"rows": package_ledger["rows"]}
            resolver_pkg = copy.deepcopy(package)
            resolver_pkg["components"][component_id][
                "dependencePriorResidualRows"] = {
                    "fold_2": {
                        "identity": copy.deepcopy(
                            package_ledger["identity"]),
                        "canonicalRowsSource": {
                            "kind": "retained_store",
                            "sourceId": "store-1"},
                    }}
            self.assertTrue(ev.validate_ensemble_package(
                resolver_pkg, residual_rows_resolver=resolver).get(
                    "valid", True))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        # Compact authoritative summary claiming Feb 2 observation against the
        # Jan 28 cutoff and overlapping evaluated outcome is rejected.
        compact_entry = self._compact_summary(
            authoritative=True, leagueId=package["leagueId"],
            earliestValidationOrigin="2026-01-29T12:00:00Z",
            maxKnownTimestampUsed="2026-02-02T00:00:00Z",
            maxOutcomeRevisionAvailability="2026-02-02T00:00:00Z",
            outcomeIds=[evaluated_outcome],
            outcomeIdsSha256=a09d._canonical_sha256([evaluated_outcome]),
            sourceCaseIds=[evaluated_case],
            sourceCaseIdsSha256=a09d._canonical_sha256([evaluated_case]))
        compact_entry["identity"]["membership"]["selectedOutcomeIds"] = [
            evaluated_outcome]
        compact_entry["identity"]["membership"][
            "selectedOutcomeIdsSha256"] = a09d._canonical_sha256(
                [evaluated_outcome])
        compact_entry["identity"]["membership"]["selectedCaseIds"] = [
            evaluated_case]
        compact_entry["identity"]["membership"][
            "selectedCaseIdsSha256"] = a09d._canonical_sha256(
                [evaluated_case])
        compact_pkg = copy.deepcopy(package)
        compact_pkg["components"][component_id][
            "dependencePriorResidualRows"] = {
                "fold_2": copy.deepcopy(compact_entry)}
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(compact_pkg)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        # Same compact summary with valid dates but evaluated overlap rejected.
        overlap_entry = copy.deepcopy(compact_entry)
        overlap_entry["identity"]["maxKnownTimestampUsed"] = (
            "2026-01-20T12:00:00Z")
        overlap_entry["identity"]["maxOutcomeRevisionAvailability"] = (
            "2026-01-20T12:00:00Z")
        overlap_entry["identity"]["maxInputAvailability"] = (
            "2026-01-20T12:00:00Z")
        overlap_pkg = copy.deepcopy(package)
        overlap_pkg["components"][component_id][
            "dependencePriorResidualRows"] = {
                "fold_2": copy.deepcopy(overlap_entry)}
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(overlap_pkg)
        self.assertEqual(ctx.exception.code, "dependence_target_overlap")
        # Outer require_authoritative also rejects the compact summary before
        # any non-ledger synthetic/weights checks.
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(
                overlap_pkg, require_authoritative=True)
        self.assertEqual(ctx.exception.code, "dependence_target_overlap")
        # Full-row negative variants rejected by the ensemble consumer.
        for label in ("origin", "fitEvidenceMaxInputAvailability",
                      "residualRates", "rawPredictionDigest"):
            rows = copy.deepcopy(package_ledger["rows"])
            rows[0].pop(label, None)
            if label == "origin":
                rows[0].pop("predictionOrigin", None)
            entry = self._ledger_with_rows(
                package_ledger["identity"], rows)
            bad_pkg = copy.deepcopy(package)
            bad_pkg["components"][component_id][
                "dependencePriorResidualRows"] = {"fold_2": entry}
            with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
                ev.validate_ensemble_package(bad_pkg)
            self.assertEqual(ctx.exception.code,
                             "residual_ledger_row_incomplete", label)
        # Missing recorded rows digest rejected downstream.
        missing_digest = copy.deepcopy(package_ledger)
        missing_digest["identity"].pop("rowsSha256", None)
        digest_pkg = copy.deepcopy(package)
        digest_pkg["components"][component_id][
            "dependencePriorResidualRows"] = {"fold_2": missing_digest}
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(digest_pkg)
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_rows_digest_missing")
        # Wrong scope / scoring / duplicate outcome / hash disagreement.
        wrong_scope_rows = copy.deepcopy(package_ledger["rows"])
        wrong_scope_rows[0]["league"] = "other-league"
        wrong_scope_entry = self._ledger_with_rows(
            package_ledger["identity"], wrong_scope_rows,
            leagueId="other-league")
        wrong_scope_pkg = copy.deepcopy(package)
        wrong_scope_pkg["components"][component_id][
            "dependencePriorResidualRows"] = {"fold_2": wrong_scope_entry}
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(wrong_scope_pkg)
        self.assertEqual(ctx.exception.code, "residual_ledger_scope_mismatch")
        wrong_scoring = copy.deepcopy(package_ledger["identity"])
        wrong_scoring["scoringVersion"] = "alternate-scoring"
        wrong_scoring_pkg = copy.deepcopy(package)
        wrong_scoring_pkg["components"][component_id][
            "dependencePriorResidualRows"] = {
                "fold_2": {"identity": wrong_scoring,
                           "rows": copy.deepcopy(package_ledger["rows"])}}
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(wrong_scoring_pkg)
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_scoring_mismatch")
        duplicate_rows = [copy.deepcopy(package_ledger["rows"][0]),
                          copy.deepcopy(package_ledger["rows"][0])]
        duplicate_rows[1]["sourceCaseId"] = "other-source-case"
        duplicate_entry = self._ledger_with_rows(
            package_ledger["identity"], duplicate_rows)
        duplicate_pkg = copy.deepcopy(package)
        duplicate_pkg["components"][component_id][
            "dependencePriorResidualRows"] = {"fold_2": duplicate_entry}
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(duplicate_pkg)
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_duplicate_outcome")
        tampered_rows = copy.deepcopy(package_ledger["rows"])
        tampered_rows[0]["residualRates"]["pts"] += 1.0
        tampered_pkg = copy.deepcopy(package)
        tampered_pkg["components"][component_id][
            "dependencePriorResidualRows"] = {
                "fold_2": {
                    "identity": copy.deepcopy(package_ledger["identity"]),
                    "rows": tampered_rows}}
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(tampered_pkg)
        self.assertEqual(ctx.exception.code, "dependence_rows_tamper")
        # Compact non-authoritative report summary inside a record is allowed
        # only when a matching validated full ledger is present, and otherwise
        # reports checks unavailable rather than true.
        summary_report = a09d.validate_dependence_residual_ledger(
            self._compact_summary(authoritative=False),
            require_authoritative=False, current_block_id="fold_2",
            current_fold=2)
        self.assertTrue(summary_report["summaryOnly"])
        self.assertIsNone(summary_report["checks"]["rowsHash"])
        report_doc = {
            "dependence": {
                "ledger": {
                    "ledgerVersion": a09d.RESIDUAL_LEDGER_VERSION,
                    "rowsSha256": "e" * 64,
                    "rowCount": 1,
                    "maxInputAvailability": "2026-01-20T12:00:00Z",
                    "maxKnownTimestampUsed": "2026-01-20T12:00:00Z",
                    "currentFitInformationCutoff": "2026-01-28T23:59:59Z",
                    "currentFitInformationCutoffBoundary":
                        "2026-01-28T23:59:59+00:00",
                    "currentBlockManifestSha256": None,
                    "authoritative": False,
                    "fixtureMarker": False,
                    "evidenceKind": a09d.REAL_EVIDENCE_KIND,
                    "syntheticOnly": False,
                    "notRealEvidence": False,
                    "predictionPackageSha256": None,
                    "diagnosticRowCount": None,
                    "unavailableReason": None,
                }
            }
        }
        report_result = ev._validate_dependence_ledgers(
            report_doc, context="d21 report summary",
            require_authoritative=False,
            evaluated_membership={"outcomeIds": ["evaluated-outcome-1"],
                                  "caseIds": ["evaluated-case-1"],
                                  "targetDates": []},
            scoring_version=self.scoring_version,
            scoring_weights=self.primary_weights,
            feature_version=mf.FEATURE_VERSION)
        self.assertTrue(report_result["present"])
        self.assertEqual(report_result["validatedCount"], 1)
        self.assertTrue(report_result["ledgers"][0]["summaryOnly"])
        # A compact summary that disagrees with an included full ledger fails.
        mismatched = copy.deepcopy(valid_pkg)
        first_record = mismatched["components"][component_id]["cases"][0]
        first_record["dependence"] = {
            "ledger": {
                **{k: v for k, v in package_ledger["identity"].items()
                   if k in (
                       "ledgerVersion", "rowsSha256", "rowCount",
                       "maxInputAvailability", "maxKnownTimestampUsed",
                       "currentFitInformationCutoff",
                       "currentFitInformationCutoffBoundary",
                       "authoritative", "fixtureMarker", "evidenceKind",
                       "syntheticOnly", "notRealEvidence",
                       "predictionPackageSha256")},
                "rowCount": 99,
            }
        }
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(mismatched)
        self.assertEqual(ctx.exception.code, "dependence_rows_tamper")

    def test_composer_export_rejects_tampered_ledger(self):
        cases = [
            {
                "caseId": "case-d21-a", "outcomeId": "out-d21-a",
                "gameId": "game-d21-a", "playerId": "player-d21-a",
                "origin": "2026-01-10T12:00:00+00:00",
                "targetDate": "2026-01-11", "league": "fixture-league-primary",
                "season": "2026",
            },
            {
                "caseId": "case-d21-b", "outcomeId": "out-d21-b",
                "gameId": "game-d21-b", "playerId": "player-d21-b",
                "origin": "2026-01-11T12:00:00+00:00",
                "targetDate": "2026-01-12", "league": "fixture-league-primary",
                "season": "2026",
            },
        ]
        blocks = [{
            "blockId": "fold_2", "fold": 2, "kind": "rolling_fold",
            "validationStart": "2026-01-01", "validationEnd": "2026-01-31",
        }]
        manifest = a09d.build_common_case_manifest(
            cases, blocks=blocks,
            evidence_kind=a09d.SYNTHETIC_EVIDENCE_KIND,
            synthetic_only=True,
            generated_at_utc="2026-01-01T00:00:00+00:00")
        tmp = Path(tempfile.mkdtemp(prefix="d21-export-"))
        try:
            compact = self._compact_summary(
                authoritative=True, leagueId="fixture-league-primary",
                season="2026",
                currentFitInformationCutoff="2026-01-10T00:00:00+00:00",
                currentFitInformationCutoffBoundary=(
                    "2026-01-10T00:00:00+00:00"),
                earliestValidationOrigin="2026-01-11T12:00:00+00:00",
                maxKnownTimestampUsed="2026-01-09T12:00:00+00:00",
                maxOutcomeRevisionAvailability="2026-01-09T12:00:00+00:00",
                maxInputAvailability="2026-01-09T12:00:00+00:00",
                maxTargetDateUsed="2026-01-09")
            result = {
                "scoringConfigurations": a09d._normalize_scoring_configs(),
                "drawCount": 1,
                "generatedAtUtc": "2026-01-01T00:00:00+00:00",
                "commonCaseManifest": manifest,
                "commonCaseManifestSha256": manifest["manifestSha256"],
                "selectedCaseIds": [case["caseId"] for case in cases],
                "authoritative": True,
                "syntheticOnly": False,
                "dependencePriorResidualRows": {"fold_2": compact},
            }
            with self.assertRaises(a09d.A09DEvidenceError) as ctx:
                a09d.export_a09d_result(
                    result, tmp / "export", outcomes={}, overwrite=True,
                    generated_at_utc="2026-01-01T00:00:00+00:00")
            self.assertEqual(ctx.exception.code,
                             "residual_ledger_rows_unresolved")
            # Full rows missing required evidence rejected at export too,
            # including when the outer report claims real evidence.
            ledger = self._valid_ledger()
            base_row = copy.deepcopy(ledger["rows"][0])
            base_row["league"] = "fixture-league-primary"
            base_row["season"] = "2026"
            base_identity = copy.deepcopy(ledger["identity"])
            base_identity["leagueId"] = "fixture-league-primary"
            base_identity["season"] = "2026"
            missing_cases = (
                ("origin", ("origin", "predictionOrigin")),
                ("fitEvidenceMaxInputAvailability", ()),
                ("residualRates", ()),
            )
            for index, (field, extra_pop) in enumerate(missing_cases):
                rows = [copy.deepcopy(base_row)]
                rows[0].pop(field, None)
                for extra in extra_pop:
                    rows[0].pop(extra, None)
                bad_full = self._ledger_with_rows(base_identity, rows)
                result["dependencePriorResidualRows"] = {"fold_2": bad_full}
                with self.assertRaises(a09d.A09DEvidenceError) as ctx:
                    a09d.export_a09d_result(
                        result, tmp / f"export_missing_{index}", outcomes={},
                        overwrite=True,
                        generated_at_utc="2026-01-01T00:00:00+00:00")
                self.assertEqual(ctx.exception.code,
                                 "residual_ledger_row_incomplete", field)
            # Missing recorded rows digest rejected at export.
            no_digest_identity = copy.deepcopy(base_identity)
            no_digest_identity.pop("rowsSha256", None)
            result["dependencePriorResidualRows"] = {
                "fold_2": {"identity": no_digest_identity,
                           "rows": [copy.deepcopy(base_row)]}}
            with self.assertRaises(a09d.A09DEvidenceError) as ctx:
                a09d.export_a09d_result(
                    result, tmp / "export_no_digest", outcomes={},
                    overwrite=True,
                    generated_at_utc="2026-01-01T00:00:00+00:00")
            self.assertEqual(ctx.exception.code,
                             "residual_ledger_rows_digest_missing")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
