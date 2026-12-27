"""Focused C23a tests: verified composed-head earlier donor evidence.

All fixtures are synthetic contract-only; no real OOF, fitted candidate or
activation evidence is claimed.  Tests exercise donor revision identity,
exact cutoff/availability timing, discipline/scoring authority, membership
disjointness, independent donor manifests, fixture-marker propagation and
composed export/fallback/verification behavior.
"""
from __future__ import annotations

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import ml_components as mc
from . import ml_components_a09d as a09d
from . import ml_components_real as mcr
from . import ml_composer_evidence as mce
from . import ml_counts_oof as mco
from . import ml_features as mf
from . import ml_replay as mr
from . import model as model_module
from . import replay_origin as replay
from . import scoring_line as sl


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


if __name__ == "__main__":
    unittest.main()
