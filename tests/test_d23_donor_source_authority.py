"""Focused D23 tests: composed donors require an independently retained source.

All fixtures are synthetic contract-only structural evidence (never real OOF,
fit, calibration or activation evidence).  Tests cover strict refusal of
self-hashed/embedded/caller-only donor authority, independent retained-source
resolution of earlier revisions, source/body/time/scope verification,
membership/disjointness, fixture marks, verifier dispositions and a
production-equivalent fallback export round-trip.
"""
from __future__ import annotations

from tempfile import gettempdir
import copy
import datetime as dt
import json
import shutil
import sqlite3
import tempfile
import unittest
from functools import lru_cache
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
from . import replay_origin as replay

WORKSPACE_TMP = Path(gettempdir())


@lru_cache(maxsize=1)
def _fixture():
    return mco.build_synthetic_fold_fixture(players_per_date=1)


def _oids():
    return sorted(_fixture()["outcomes"])


def _default_known(oid):
    target = dt.date.fromisoformat(str(oid)[:10])
    return (target + dt.timedelta(days=1)).isoformat() + "T12:00:00+00:00"


def _clean_outcome(oid, *, known=None, scoring_version=None,
                   model_version=None, league=None, season=None):
    base = copy.deepcopy(_fixture()["outcomes"][oid])
    base.pop("gradingFinal", None)
    base["source"] = "appearance_revisions_as_of_fit_cutoff"
    known = known if known is not None else (
        base.get("revisionKnownFrom") or _default_known(oid))
    base["revisionKnownFrom"] = known
    base["revisionAvailableAt"] = known
    base["revisionId"] = "appearance_revisions:" + mce.canonical_sha256(
        {"oid": oid, "known": known})
    base["revisionProvenance"] = {
        "source": "appearance_revisions",
        "revisionId": base["revisionId"],
        "bodySha256": mce.canonical_sha256(base.get("boxScore") or {}),
        "knownFrom": known,
        "availableAt": known,
        "authoritative": True,
        "diagnosticOnly": False,
    }
    base["authoritative"] = True
    base["diagnosticOnly"] = False
    base["notRealEvidence"] = False
    base["syntheticOnly"] = False
    base["league"] = league or mr.PRIMARY_LEAGUE["leagueId"]
    base["season"] = season if season is not None else mf.season_for_date(
        str(oid)[:10])
    if scoring_version is not None:
        base["scoringVersion"] = scoring_version
    if model_version is not None:
        base["modelVersion"] = model_version
    return base


def _row_from_outcome(outcome, *, known_from=None, extra=None):
    row = {
        "player": outcome.get("playerId"),
        "game": outcome.get("gameId"),
        "date": str(outcome.get("targetDate") or "")[:10],
        "team": outcome.get("team") or "1610612738",
        "opponent": outcome.get("opponent") or "1610612747",
        "status": "played" if outcome.get("playedVerified", True) else "dnp",
        "min": outcome.get("minutes"),
        "starter": outcome.get("starter"),
        "known_from": known_from or outcome.get("revisionKnownFrom"),
    }
    row.update(copy.deepcopy(outcome.get("boxScore") or {}))
    if "disciplineVerified" in outcome:
        row["disciplineVerified"] = bool(outcome["disciplineVerified"])
    if extra:
        row.update(copy.deepcopy(extra))
    return row


def _store_from_outcomes(outcomes):
    return mf.OutcomeRevisionStore({
        "rows": [_row_from_outcome(outcome) for outcome in outcomes.values()]})


def _retained_store_from_rows(testcase, rows):
    """Build an independently retained SQLite revision source.

    The unpinned in-memory row store is a caller mapping and therefore only
    diagnostic under C25/D02.  Positive donor-authority fixtures must use a
    retained appearance source whose rows carry explicit known-from times.
    The temporary database is closed and removed through testcase cleanup.
    """
    tmp_dir = Path(tempfile.mkdtemp(
        prefix="d23-retained-",
        dir=WORKSPACE_TMP if WORKSPACE_TMP.exists() else None))
    testcase.addCleanup(shutil.rmtree, tmp_dir, True)
    conn = sqlite3.connect(tmp_dir / "revisions.sqlite3")
    testcase.addCleanup(conn.close)
    conn.execute(
        "CREATE TABLE appearances (game TEXT NOT NULL, player TEXT NOT NULL, "
        "date TEXT NOT NULL, body BLOB NOT NULL, known_from TEXT)")
    conn.execute(
        "CREATE TABLE appearance_revisions (game TEXT NOT NULL, "
        "player TEXT NOT NULL, date TEXT NOT NULL, known_from TEXT, "
        "known_until TEXT, body BLOB NOT NULL)")
    for row in rows:
        body = {key: value for key, value in row.items()
                if key not in ("known_from", "known_until", "current",
                               "knownFrom", "knownUntil")}
        known_from = row.get("known_from", row.get("knownFrom"))
        known_until = row.get("known_until", row.get("knownUntil"))
        current = bool(row.get("current", True))
        if current and known_until in (None, ""):
            conn.execute(
                "INSERT INTO appearances VALUES (?,?,?,?,?)",
                (str(row.get("game")), str(row.get("player")),
                 str(row.get("date"))[:10], replay.pack(body), known_from))
        else:
            conn.execute(
                "INSERT INTO appearance_revisions VALUES (?,?,?,?,?,?)",
                (str(row.get("game")), str(row.get("player")),
                 str(row.get("date"))[:10], known_from, known_until,
                 replay.pack(body)))
    conn.commit()
    return mf.OutcomeRevisionStore(conn)


def _retained_store_from_outcomes(testcase, outcomes):
    return _retained_store_from_rows(
        testcase, [_row_from_outcome(outcome) for outcome in outcomes.values()])


def _resolve(store, oid, cutoff, *, league=None, season=None):
    day, game, player = str(oid).split("|", 2)
    result = store.resolve_as_of(
        game, player, day, cutoff,
        league=league or mr.PRIMARY_LEAGUE["leagueId"],
        season=season if season is not None else mf.season_for_date(day),
        require_authoritative=True)
    if result.get("status") != "resolved":
        raise AssertionError(
            f"store failed to resolve {oid} at {cutoff}: "
            f"{result.get('status')}")
    return result["outcome"]


def _resolve_many(store, oids, cutoff, *, league=None, season=None):
    return {
        str(oid): _resolve(store, oid, cutoff, league=league, season=season)
        for oid in oids}


class _RetainedStoreVerifier:
    """Reviewable synthetic verifier bounded to retained store revisions."""

    def __init__(self, store, *, allowed_revision_ids=None, reject=False,
                 method="synthetic_independent_retained_store_check"):
        self.store = store
        self.revisions = {
            str(rev["revisionId"]): rev for rev in store.all_revisions()}
        self.allowed = (set(str(item) for item in allowed_revision_ids)
                        if allowed_revision_ids is not None
                        else set(self.revisions))
        self.reject = bool(reject)
        self.method = method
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
                "outcomeId": str(oid),
                "revisionId": rid,
                "revisionHash": str(rec.get("revisionHash")),
                "revisionKnownFrom": rec.get("revisionKnownFrom"),
                "gameId": rec.get("gameId"),
                "playerId": rec.get("playerId"),
                "targetDate": rec.get("targetDate"),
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
            "verified": True,
            "independentVerified": True,
            "method": self.method,
            "sourceDigest": request.get("sourceDigest"),
            "verifiedRevisionIds": sorted(self.allowed),
            "entries": records,
        }


class _PreverifiedRetainedSource:
    """D02-style retained source carrying an external verification disposition."""

    def __init__(self, store, *, revision_ids):
        self._store = store
        self.source_verification = {
            "contractVersion":
                mce.DONOR_SOURCE_VERIFICATION_CONTRACT_VERSION,
            "verified": True,
            "externalVerified": True,
            "method": "synthetic_d02_external_retention_check",
            "sourceDigest": store.digest,
            "verifiedRevisionIds": sorted(str(item) for item in revision_ids),
        }

    def __getattr__(self, name):
        return getattr(self._store, name)


def _mock_block(training_sets, *, cutoff="2025-12-20T23:59:59+00:00",
                max_inputs=None, synthetic=False, block_id="d23_probe"):
    heads = {}
    identities = {}
    head_cutoffs = {}
    for kind in ("minutes", "shooting", "counts"):
        training_ids = list(training_sets.get(kind, []))
        max_input = (max_inputs or {}).get(kind) or cutoff
        fit_manifest = {
            "trainingOutcomeIds": training_ids,
            "fitInformationCutoff": cutoff,
            "maxInputAvailability": max_input,
            "modelVersion": f"{kind}-model-1",
            "syntheticOnly": bool(synthetic),
            "evidenceKind": ("synthetic_fixture" if synthetic else "real"),
        }
        heads[kind] = SimpleNamespace(
            fit_manifest=fit_manifest,
            candidateVersion=f"{kind}-model-1",
            source_version=f"{kind}-source-1",
            synthetic_only=bool(synthetic),
            not_real_evidence=bool(synthetic))
        identities[kind] = {
            "trainingCutoff": cutoff,
            "maxInputAvailability": max_input,
            "fitManifestSha256": mce.canonical_sha256(fit_manifest),
            "canonicalArtifactManifestSha256": "a" * 64,
            "evidenceKind": ("synthetic_fixture" if synthetic else "real"),
            "syntheticOnly": bool(synthetic),
            "fitManifestAuthoritative": not synthetic,
            "modelVersion": f"{kind}-model-1",
        }
        head_cutoffs[kind] = cutoff
    block_definition = {
        "blockId": block_id,
        "fold": 1,
        "validationStart": "2026-01-01",
        "validationEnd": "2026-01-28",
    }
    block_entry = {
        "available": True,
        "blockId": block_id,
        "fold": 1,
        "syntheticOnly": bool(synthetic),
        "evidenceKind": "synthetic_fixture" if synthetic else "real",
        "maxHeadCutoff": cutoff,
        "headCutoffs": head_cutoffs,
        "heads": heads,
        "identities": identities,
        "fitManifestSha256s": {
            kind: identities[kind]["fitManifestSha256"]
            for kind in ("minutes", "shooting", "counts")},
    }
    return block_entry, block_definition


def _manifest(resolved, *, cutoff, fit_ids, eval_ids=(), embed_outcomes=False,
              model_version="d23-model-1", weights=None):
    first = next(iter(resolved.values()))
    return mce.build_donor_evidence_manifest(
        resolved,
        fit_information_cutoff=cutoff,
        scoring_weights=dict(weights or mr.PRIMARY_WEIGHTS),
        membership={"fitOutcomeIds": list(fit_ids),
                    "evaluationOutcomeIds": list(eval_ids)},
        scope={"leagueId": mr.PRIMARY_LEAGUE["leagueId"],
               "season": first["season"]},
        model_version=model_version,
        embed_outcomes=embed_outcomes)


def _rehash(manifest):
    manifest["manifestSha256"] = mce.canonical_sha256({
        key: value for key, value in manifest.items()
        if key != "manifestSha256"})
    return manifest


class DonorSourceAuthorityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oids = _oids()
        cls.first = cls.oids[0]
        cls.second = cls.oids[1]
        cls.weights = dict(mr.PRIMARY_WEIGHTS)
        cls.league = mr.PRIMARY_LEAGUE["leagueId"]
        cls.cutoff = "2025-12-20T23:59:59+00:00"

    def _clean_pair(self):
        return {
            self.first: _clean_outcome(self.first),
            self.second: _clean_outcome(self.second),
        }

    def _block(self, training_sets=None, **kwargs):
        sets = training_sets or {
            kind: [self.first, self.second]
            for kind in ("minutes", "shooting", "counts")}
        return _mock_block(sets, cutoff=self.cutoff, **kwargs)

    # ------------------------------------------------------------------
    # 1. Existing embedded/compact manifest fixtures & caller-only head path.
    def test_embedded_compact_manifest_and_caller_head_intersection_diagnostic_only(self):
        clean = self._clean_pair()
        block_entry, block_def = self._block()
        embedded = _manifest(
            {oid: _clean_outcome(oid) for oid in (self.first, self.second)},
            cutoff=self.cutoff, fit_ids=[self.first, self.second],
            eval_ids=["2099-01-01|GX|PX"], embed_outcomes=True,
            model_version="d23-model-1", weights=self.weights)
        strict = mce.validate_donor_manifest(
            embedded, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1",
            evaluation_outcome_ids=["2099-01-01|GX|PX"],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            require_authoritative=True)
        self.assertFalse(strict["valid"])
        self.assertFalse(strict["authoritative"])
        self.assertTrue(strict["diagnosticOnly"])
        self.assertFalse(strict["independentSourceVerified"])
        self.assertIn("missing_independent_donor_source", strict["errors"])
        self.assertTrue(all(
            item.get("authoritative") is False
            and item.get("diagnosticOnly") is True
            for item in strict["outcomes"].values()))
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.build_fold_donor_pool(
                clean, block_entry=block_entry, block_definition=block_def,
                scoring_weights=self.weights, require_authoritative=True,
                donor_manifest=embedded,
                expected_model_version="d23-model-1")
        self.assertIn("missing_independent_donor_source",
                      ctx.exception.code)
        # Explicit diagnostic comparison remains readable.
        diagnostic = mce.validate_donor_manifest(
            embedded, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1",
            evaluation_outcome_ids=["2099-01-01|GX|PX"],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            require_authoritative=False)
        self.assertTrue(diagnostic["valid"])
        self.assertFalse(diagnostic["authoritative"])
        self.assertTrue(diagnostic["diagnosticOnly"])
        self.assertFalse(diagnostic["independentSourceVerified"])
        self.assertTrue(all(
            item.get("authoritative") is False
            and item.get("diagnosticOnly") is True
            for item in diagnostic["outcomes"].values()))
        diag_pool, diag_identity = a09d.build_fold_donor_pool(
            clean, block_entry=block_entry, block_definition=block_def,
            scoring_weights=self.weights, require_authoritative=False,
            donor_manifest=embedded,
            expected_model_version="d23-model-1")
        self.assertGreater(len(diag_pool), 0)
        self.assertFalse(diag_identity["authoritative"])
        self.assertTrue(diag_identity["diagnosticOnly"])
        self.assertFalse(diag_identity["independentSourceVerified"])
        self.assertTrue(all(
            donor.get("diagnosticOnly") is True
            and donor.get("authoritative") is False
            and donor.get("sourceVerified") is not True
            for donor in diag_pool))
        # Compact manifest + compatible caller raw outcomes map:
        compact = _manifest(
            {oid: _clean_outcome(oid) for oid in (self.first, self.second)},
            cutoff=self.cutoff, fit_ids=[self.first, self.second],
            eval_ids=["2099-01-01|GX|PX"], embed_outcomes=False,
            model_version="d23-model-1", weights=self.weights)
        compact_validation = mce.validate_donor_manifest(
            compact, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1",
            evaluation_outcome_ids=["2099-01-01|GX|PX"],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            outcomes=clean, require_authoritative=True)
        self.assertFalse(compact_validation["valid"])
        self.assertFalse(compact_validation["authoritative"])
        self.assertIn("missing_independent_donor_source",
                      compact_validation["errors"])
        self.assertFalse(compact_validation["independentSourceVerified"])
        self.assertFalse(any(
            item.get("authoritative") is True
            for item in compact_validation["outcomes"].values()))
        # Caller-only head-training intersection without retained source.
        pool, identity = a09d.build_fold_donor_pool(
            clean, block_entry=block_entry, block_definition=block_def,
            scoring_weights=self.weights, require_authoritative=True)
        self.assertEqual(len(pool), 0)
        self.assertFalse(identity["available"])
        self.assertFalse(identity["authoritative"])
        self.assertEqual(identity["donorCount"], 0)
        self.assertFalse(identity["independentSourceVerified"])
        self.assertFalse(identity["sourceVerification"]["verified"])
        self.assertIn("missing_independent_donor_source",
                      identity["blockers"])
        report = {}
        self.assertEqual(mc.donor_pool_from_outcomes(
            clean, scoring_weights=self.weights, require_authoritative=True,
            cutoff=self.cutoff, report=report), [])
        self.assertFalse(report["authoritative"])
        self.assertIn("missing_independent_donor_source", report["blockers"])
        direct = mcr.donor_pool_from_training_outcomes(
            clean, scoring_weights=self.weights,
            require_authoritative=True, cutoff=self.cutoff)
        self.assertEqual(len(direct), 0)
        self.assertFalse(direct.authoritative)
        self.assertEqual(direct.identity["sourceType"],
                         "unverified_outcomes_diagnostic_only")
        # Diagnostic raw comparisons still work.
        diag_raw = mc.donor_pool_from_outcomes(
            clean, scoring_weights=self.weights, require_authoritative=False)
        self.assertGreater(len(diag_raw), 0)

    # ------------------------------------------------------------------
    # 2. Independently resolved earlier revisions and late corrections.
    def test_independently_resolved_earlier_revision_and_late_correction(self):
        clean = self._clean_pair()
        day = str(self.first)[:10]
        game = clean[self.first]["gameId"]
        player = clean[self.first]["playerId"]
        early_row = _row_from_outcome(clean[self.first])
        late_row = copy.deepcopy(early_row)
        late_row.update({
            "fgm": int(early_row["fgm"]) + 2,
            "fga": int(early_row["fga"]) + 2,
            "pts": int(early_row["pts"]) + 4,
            "known_from": "2025-12-28T12:00:00+00:00",
        })
        second_row = _row_from_outcome(clean[self.second])
        store = _retained_store_from_rows(
            self, [early_row, late_row, second_row])
        resolved = _resolve_many(
            store, [self.first, self.second], self.cutoff, league=self.league)
        early_id = resolved[self.first]["revisionId"]
        self.assertTrue(str(early_id).startswith("appearances:"))
        late_revision = [
            rev for rev in store.all_revisions()
            if rev["key"] == (day, game, player)
            and rev["availability"]["availableAt"]
            == "2025-12-28T12:00:00+00:00"]
        self.assertEqual(len(late_revision), 1)
        verifier = _RetainedStoreVerifier(
            store, allowed_revision_ids=[
                resolved[self.first]["revisionId"],
                resolved[self.second]["revisionId"]])
        current_map = {
            self.first: _clean_outcome(
                self.first, known="2025-12-28T12:00:00+00:00"),
            self.second: _clean_outcome(self.second),
        }
        current_map[self.first]["boxScore"].update({
            "fgm": late_row["fgm"], "fga": late_row["fga"],
            "pts": late_row["pts"]})
        block_entry, block_def = self._block()
        # Head-training intersection strict path resolves earlier revision.
        pool, identity = a09d.build_fold_donor_pool(
            current_map, block_entry=block_entry, block_definition=block_def,
            scoring_weights=self.weights, require_authoritative=True,
            revision_store=store, source_verifier=verifier)
        self.assertEqual(len(pool), 2)
        self.assertTrue(identity["authoritative"])
        self.assertTrue(identity["independentSourceVerified"])
        self.assertTrue(identity["sourceVerification"]["verified"])
        self.assertEqual(identity["sourceVerification"]["method"],
                         verifier.method)
        by_oid = {item["outcomeId"]: item for item in pool}
        donor = by_oid[self.first]
        self.assertEqual(donor["line"]["pts"], early_row["pts"])
        self.assertNotEqual(donor["line"]["pts"], late_row["pts"])
        self.assertEqual(donor["revisionId"], early_id)
        self.assertEqual(donor["revisionKnownFrom"],
                         early_row["known_from"])
        self.assertEqual(donor["resolutionSource"],
                         "frozen_outcome_revision_store_as_of_cutoff")
        self.assertTrue(donor["sourceVerified"])
        self.assertTrue(donor["laterCorrectionExcluded"])
        self.assertTrue(donor.get("sourceObservationId"))
        for entry in identity["ledger"]:
            self.assertTrue(entry["sourceVerified"])
            self.assertTrue(entry["sourceObservationId"])
            self.assertNotIn("line", entry)
        self.assertEqual(by_oid[self.second]["revisionId"],
                         resolved[self.second]["revisionId"])
        # Compact independent manifest resolves the same earlier revision.
        manifest = _manifest(
            resolved, cutoff=self.cutoff,
            fit_ids=[self.first, self.second], embed_outcomes=False,
            model_version="d23-model-1", weights=self.weights)
        validation = mce.validate_donor_manifest(
            manifest, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1",
            evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertTrue(validation["valid"], validation["errors"])
        self.assertTrue(validation["authoritative"])
        self.assertTrue(validation["independentSourceVerified"])
        self.assertEqual(validation["outcomes"][self.first]["revisionId"],
                         early_id)
        pool_m, id_m = a09d.build_fold_donor_pool(
            current_map, block_entry=block_entry,
            block_definition=block_def, scoring_weights=self.weights,
            require_authoritative=True, donor_manifest=manifest,
            revision_store=store, source_verifier=verifier,
            expected_model_version="d23-model-1")
        self.assertEqual(len(pool_m), 2)
        self.assertTrue(id_m["authoritative"])
        self.assertTrue(id_m["independentSourceVerified"])
        self.assertEqual(
            {entry["revisionId"] for entry in id_m["ledger"]},
            {resolved[self.first]["revisionId"],
             resolved[self.second]["revisionId"]})
        self.assertNotIn(late_revision[0]["revisionId"],
                         str([entry["revisionId"]
                              for entry in id_m["ledger"]]))

    # ------------------------------------------------------------------
    # 3. Self-copy, changed body, source identity and canonical ID checks.
    def test_self_copy_changed_body_source_identity_and_canonical_id_rejected(self):
        clean = {self.first: _clean_outcome(self.first)}
        store = _retained_store_from_outcomes(self, clean)
        verifier = _RetainedStoreVerifier(store)
        resolved = _resolve_many(
            store, [self.first], self.cutoff, league=self.league)
        oid = self.first
        manifest = _manifest(
            resolved, cutoff=self.cutoff, fit_ids=[oid],
            embed_outcomes=False, model_version="d23-model-1",
            weights=self.weights)
        ok = mce.validate_donor_manifest(
            manifest, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertTrue(ok["valid"], ok["errors"])
        self.assertTrue(ok["authoritative"])
        # Wrong expected league/season scope fails closed.
        wrong_scope = mce.validate_donor_manifest(
            manifest, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            expected_scope={"leagueId": "other-league", "season": "1999"},
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertFalse(wrong_scope["valid"])
        self.assertFalse(wrong_scope["authoritative"])
        self.assertIn("scope_leagueId_mismatch", wrong_scope["errors"])
        self.assertIn("scope_season_mismatch", wrong_scope["errors"])
        self.assertTrue(
            any(item.startswith("scope_") for item in wrong_scope["errors"]))
        # Self-copy with embedded outcomes and no retained source is rejected.
        embedded = _manifest(
            resolved, cutoff=self.cutoff, fit_ids=[oid],
            embed_outcomes=True, model_version="d23-model-1",
            weights=self.weights)
        self_copy = mce.validate_donor_manifest(
            embedded, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            require_authoritative=True)
        self.assertFalse(self_copy["valid"])
        self.assertFalse(self_copy["authoritative"])
        self.assertIn("missing_independent_donor_source",
                      self_copy["errors"])
        # Embedded body changed after manifest creation (even rehashed).
        changed = copy.deepcopy(embedded)
        changed["ledger"][0]["outcome"]["boxScore"]["pts"] = 99
        changed["ledger"][0]["outcome"]["boxScore"]["fgm"] = 30
        _rehash(changed)
        v_changed = mce.validate_donor_manifest(
            changed, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertFalse(v_changed["valid"])
        self.assertFalse(v_changed["authoritative"])
        self.assertIn("donor_raw_body_mismatch", "|".join(v_changed["errors"]))
        # Even if the ledger line hash is rewritten to the changed body.
        changed_hashed = copy.deepcopy(changed)
        changed_hashed["ledger"][0]["lineSha256"] = mce.canonical_sha256(
            changed_hashed["ledger"][0]["outcome"]["boxScore"])
        _rehash(changed_hashed)
        v_changed2 = mce.validate_donor_manifest(
            changed_hashed, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertFalse(v_changed2["valid"])
        self.assertIn("donor_raw_body_mismatch", "|".join(v_changed2["errors"]))
        # Changed caller raw outcomes map is ignored in strict mode: the
        # retained revision body governs.
        altered_raw = _clean_outcome(oid)
        altered_raw["boxScore"]["pts"] = 99
        altered_raw["boxScore"]["fgm"] = 30
        resolved_ok = mce.validate_donor_manifest(
            manifest, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            outcomes={oid: altered_raw}, retained_source=store,
            source_verifier=verifier, require_authoritative=True)
        self.assertTrue(resolved_ok["valid"], resolved_ok["errors"])
        self.assertEqual(resolved_ok["outcomes"][oid]["boxScore"]["pts"],
                         resolved[oid]["boxScore"]["pts"])
        # Source identity mismatches.
        wrong_source = copy.deepcopy(manifest)
        wrong_source["ledger"][0]["revisionSource"] = "wrong_source_table"
        _rehash(wrong_source)
        v_source = mce.validate_donor_manifest(
            wrong_source, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertFalse(v_source["valid"])
        self.assertIn("donor_source_identity_mismatch:",
                      "|".join(v_source["errors"]))
        self.assertTrue(manifest["ledger"][0].get("sourceObservationId"))
        wrong_obs = copy.deepcopy(manifest)
        wrong_obs["ledger"][0]["sourceObservationId"] = "wrong-observation"
        _rehash(wrong_obs)
        v_obs = mce.validate_donor_manifest(
            wrong_obs, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertFalse(v_obs["valid"])
        self.assertIn("donor_source_identity_mismatch:",
                      "|".join(v_obs["errors"]))
        # Non-canonical / mismatched outcome ID.
        wrong_oid = copy.deepcopy(manifest)
        wrong_oid["ledger"][0]["outcomeId"] = (
            str(oid).split("|")[0] + "|OTHERGAME|" + str(oid).split("|")[2])
        wrong_oid["donorOutcomeIds"] = [wrong_oid["ledger"][0]["outcomeId"]]
        wrong_oid["membership"]["fitOutcomeIds"] = [
            wrong_oid["ledger"][0]["outcomeId"]]
        _rehash(wrong_oid)
        v_oid = mce.validate_donor_manifest(
            wrong_oid, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertFalse(v_oid["valid"])
        self.assertTrue(
            any("canonical_outcome_id" in item or
                "outcome_identity" in item for item in v_oid["errors"]),
            v_oid["errors"])

    # ------------------------------------------------------------------
    # 4. Correct donor/time ties and exact cutoff boundaries.
    def test_correct_donor_time_ties_and_exact_cutoff_boundaries(self):
        oid = self.first
        at_cutoff = _clean_outcome(oid, known=self.cutoff)
        store = _retained_store_from_outcomes(self, {oid: at_cutoff})
        verifier = _RetainedStoreVerifier(store)
        resolved = _resolve_many(store, [oid], self.cutoff, league=self.league)
        manifest = _manifest(
            resolved, cutoff=self.cutoff, fit_ids=[oid],
            model_version="d23-model-1", weights=self.weights)
        validation = mce.validate_donor_manifest(
            manifest, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertTrue(validation["valid"], validation["errors"])
        self.assertTrue(validation["authoritative"])
        pool = mc.donor_pool_from_outcomes(
            {oid: at_cutoff}, scoring_weights=self.weights,
            require_authoritative=True, revision_store=store,
            source_verifier=verifier, cutoff=self.cutoff)
        self.assertEqual(len(pool), 1)
        donor = pool[0]
        self.assertEqual(donor["revisionKnownFrom"], self.cutoff)
        self.assertFalse(mc.donor_available(
            donor, {"origin": self.cutoff, "targetDate": "2026-01-02"},
            require_authoritative=True))
        self.assertTrue(mc.donor_available(
            donor,
            {"origin": "2025-12-21T00:00:00.000001+00:00",
             "targetDate": "2026-01-02"},
            require_authoritative=True))
        # A donor observed after the cutoff is unavailable at that cutoff.
        after = copy.deepcopy(at_cutoff)
        after["revisionKnownFrom"] = "2025-12-21T00:00:00+00:00"
        after_store = _retained_store_from_outcomes(self, {oid: after})
        after_resolve = after_store.resolve_as_of(
            "0022600000", "900000", str(oid)[:10], self.cutoff,
            league=self.league, season=mf.season_for_date(str(oid)[:10]),
            require_authoritative=True)
        self.assertNotEqual(after_resolve["status"], "resolved")
        self.assertEqual(mc.donor_pool_from_outcomes(
            {oid: after}, scoring_weights=self.weights,
            require_authoritative=True, revision_store=after_store,
            source_verifier=_RetainedStoreVerifier(after_store),
            cutoff=self.cutoff), [])
        # Deterministic tie at the same observation instant: the ledger must
        # bind the selected retained revision, not the other tied row.
        clean = _clean_outcome(oid)
        row_a = _row_from_outcome(
            clean, known_from="2025-10-28T12:00:00+00:00")
        row_b = copy.deepcopy(row_a)
        row_b.update({
            "fgm": int(row_a["fgm"]) + 1,
            "fga": int(row_a["fga"]) + 1,
            "pts": int(row_a["pts"]) + 2,
        })
        tie_store = _retained_store_from_rows(self, [row_a, row_b])
        tie_verifier = _RetainedStoreVerifier(tie_store)
        selected = _resolve(
            tie_store, oid, self.cutoff, league=self.league)
        tied = [rev for rev in tie_store.all_revisions()
                if rev["key"] == tuple(str(oid).split("|", 2))]
        self.assertEqual(len(tied), 2)
        other = next(rev for rev in tied
                     if rev["revisionId"] != selected["revisionId"])
        tie_manifest = _manifest(
            {oid: selected}, cutoff=self.cutoff, fit_ids=[oid],
            model_version="d23-model-1", weights=self.weights)
        tie_ok = mce.validate_donor_manifest(
            tie_manifest, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=tie_store, source_verifier=tie_verifier,
            require_authoritative=True)
        self.assertTrue(tie_ok["valid"], tie_ok["errors"])
        tampered_tie = copy.deepcopy(tie_manifest)
        tampered_tie["ledger"][0]["revisionId"] = other["revisionId"]
        tampered_tie["ledger"][0]["revisionHash"] = other["bodySha256"]
        _rehash(tampered_tie)
        v_tie = mce.validate_donor_manifest(
            tampered_tie, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=tie_store, source_verifier=tie_verifier,
            require_authoritative=True)
        self.assertFalse(v_tie["valid"])
        self.assertTrue(any("revision_id_mismatch" in item or
                            "revision_hash_mismatch" in item
                            for item in v_tie["errors"]),
                        v_tie["errors"])

    # ------------------------------------------------------------------
    # 5. Verifier rejection/error/no reviewable binding/preverified source.
    def test_verifier_dispositions_and_preverified_retained_source(self):
        oid = self.first
        clean = {oid: _clean_outcome(oid)}
        store = _retained_store_from_outcomes(self, clean)
        resolved = _resolve_many(
            store, [oid], self.cutoff, league=self.league)
        manifest = _manifest(
            resolved, cutoff=self.cutoff, fit_ids=[oid],
            model_version="d23-model-1", weights=self.weights)
        revision_ids = [resolved[oid]["revisionId"]]

        def _validate(verifier=None, source=store):
            return mce.validate_donor_manifest(
                manifest, expected_scoring_weights=self.weights,
                expected_model_version="d23-model-1",
                evaluation_outcome_ids=[],
                evaluated_origins=["2026-01-01T00:00:00+00:00"],
                retained_source=source, source_verifier=verifier,
                require_authoritative=True)

        rejected = _validate(_RetainedStoreVerifier(store, reject=True))
        self.assertFalse(rejected["valid"])
        self.assertIn("donor_source_verifier_rejected",
                      rejected["errors"])
        no_binding = _validate(lambda request: {"verified": True})
        self.assertFalse(no_binding["valid"])
        self.assertTrue(any(
            "not_reviewable" in item or "method_invalid" in item
            for item in no_binding["errors"]), no_binding["errors"])
        self_method = _validate(lambda request: {
            "verified": True,
            "method": "self_comparison",
            "sourceDigest": request.get("sourceDigest"),
            "verifiedRevisionIds": revision_ids})
        self.assertFalse(self_method["valid"])
        self.assertIn("donor_source_verification_method_invalid",
                      self_method["errors"])

        def _raise(request):
            raise RuntimeError("verifier unavailable")

        errored = _validate(_raise)
        self.assertFalse(errored["valid"])
        self.assertIn("donor_source_verifier_error:RuntimeError",
                      errored["errors"])
        wrong_hash = _validate(lambda request: {
            "verified": True,
            "method": "synthetic_reviewable_check",
            "sourceDigest": request.get("sourceDigest"),
            "verifiedRevisionIds": revision_ids,
            "entries": [{
                "outcomeId": oid,
                "revisionId": revision_ids[0],
                "revisionHash": "0" * 64,
            }],
        })
        self.assertFalse(wrong_hash["valid"])
        self.assertIn("donor_source_verifier_hash_mismatch",
                      "|".join(wrong_hash["errors"]))
        # Store present but no verifier/preverified disposition is rejected.
        no_verifier = _validate(None)
        self.assertFalse(no_verifier["valid"])
        self.assertIn("missing_independent_donor_source_verification",
                      no_verifier["errors"])
        # D02-style retained source carrying external verification works.
        wrapper = _PreverifiedRetainedSource(
            store, revision_ids=revision_ids)
        preverified = _validate(None, source=wrapper)
        self.assertTrue(preverified["valid"], preverified["errors"])
        self.assertTrue(preverified["authoritative"])
        self.assertTrue(preverified["sourceVerification"][
            "preverifiedSourceDisposition"])
        block_entry, block_def = self._block()
        pool, identity = a09d.build_fold_donor_pool(
            clean, block_entry=block_entry, block_definition=block_def,
            scoring_weights=self.weights, require_authoritative=True,
            retained_source=wrapper)
        self.assertEqual(len(pool), 1)
        self.assertTrue(identity["authoritative"])
        self.assertTrue(identity["independentSourceVerified"])

    # ------------------------------------------------------------------
    # 6. Fixture marks and shared/disjoint/evaluated membership.
    def test_fixture_marks_and_membership_with_retained_source(self):
        clean = self._clean_pair()
        store = _retained_store_from_outcomes(self, clean)
        verifier = _RetainedStoreVerifier(store)
        resolved = _resolve_many(
            store, [self.first, self.second], self.cutoff,
            league=self.league)
        manifest = _manifest(
            resolved, cutoff=self.cutoff,
            fit_ids=[self.first, self.second],
            model_version="d23-model-1", weights=self.weights)
        fixture_manifest = copy.deepcopy(manifest)
        fixture_manifest["evidenceKind"] = "synthetic_fixture"
        fixture_manifest["syntheticOnly"] = True
        fixture_manifest["notRealEvidence"] = True
        _rehash(fixture_manifest)
        v_fixture = mce.validate_donor_manifest(
            fixture_manifest, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertFalse(v_fixture["valid"])
        self.assertFalse(v_fixture["authoritative"])
        self.assertIn("fixture_marker_rejected", v_fixture["errors"])
        self.assertTrue(v_fixture["syntheticOnly"])
        # Evaluated membership overlap.
        overlap = copy.deepcopy(manifest)
        overlap["membership"]["evaluationOutcomeIds"] = [self.first]
        overlap["membership"]["disjointFromEvaluation"] = False
        _rehash(overlap)
        v_overlap = mce.validate_donor_manifest(
            overlap, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertFalse(v_overlap["valid"])
        self.assertIn("donor_evaluation_membership_overlap",
                      "|".join(v_overlap["errors"]))
        # Manifest membership must cover every consumed donor.
        missing_member = copy.deepcopy(manifest)
        missing_member["membership"]["fitOutcomeIds"] = [self.first]
        del missing_member["donorOutcomeIds"]
        _rehash(missing_member)
        v_member = mce.validate_donor_manifest(
            missing_member, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertFalse(v_member["valid"])
        self.assertIn(f"donor_not_in_manifest_membership:{self.second}",
                      v_member["errors"])
        # Shared head membership selects only the intersection donor.
        shared_block, shared_def = _mock_block({
            "minutes": [self.first, self.second],
            "shooting": [self.second],
            "counts": [self.first, self.second]}, cutoff=self.cutoff)
        pool, identity = a09d.build_fold_donor_pool(
            clean, block_entry=shared_block, block_definition=shared_def,
            scoring_weights=self.weights, require_authoritative=True,
            revision_store=store, source_verifier=verifier)
        self.assertEqual(len(pool), 1)
        self.assertEqual(pool.donors[0]["outcomeId"], self.second)
        self.assertTrue(identity["independentSourceVerified"])
        self.assertEqual(identity["headTrainingIntersectionCount"], 1)
        self.assertFalse(identity["headTrainingUnionUsed"])
        # Disjoint head membership returns the explicit missing donor set.
        disjoint_block, disjoint_def = _mock_block({
            "minutes": [self.first],
            "shooting": [self.second],
            "counts": [self.first, self.second]}, cutoff=self.cutoff)
        empty_pool, empty_identity = a09d.build_fold_donor_pool(
            clean, block_entry=disjoint_block, block_definition=disjoint_def,
            scoring_weights=self.weights, require_authoritative=True,
            revision_store=store, source_verifier=verifier)
        self.assertEqual(len(empty_pool), 0)
        self.assertFalse(empty_identity["available"])
        self.assertEqual(empty_identity["reason"],
                         "empty_head_training_intersection")
        self.assertTrue(empty_identity["missingSharedDonorSet"])
        self.assertFalse(empty_identity["headTrainingUnionUsed"])
        self.assertEqual(empty_identity["donorCount"], 0)

    # ------------------------------------------------------------------
    # 7a. In-memory-only source remains a diagnostic negative control.
    def test_in_memory_only_source_remains_diagnostic_negative_control(self):
        oid = self.first
        clean = {oid: _clean_outcome(oid)}
        day, game, player = str(oid).split("|", 2)
        in_memory = _store_from_outcomes(clean)
        self.assertEqual(in_memory.source_basis, "unbound_in_memory_source")
        self.assertEqual(in_memory.source_evidence_kind,
                         "diagnostic_unbound_source")
        self.assertFalse(in_memory.authority_eligible)
        availability = in_memory.revisions_for(
            game, player, day)[0]["availability"]
        self.assertFalse(availability.get("authoritative"))
        self.assertTrue(availability.get("diagnosticOnly"))
        self.assertIn("C25_NO_INDEPENDENT_RETAINED_SOURCE",
                      availability.get("approximationLabels") or [])
        self.assertIn("C25_UNVERIFIED_SOURCE_DIAGNOSTIC_ONLY",
                      availability.get("approximationLabels") or [])
        resolution = in_memory.resolve_as_of(
            game, player, day, self.cutoff, league=self.league,
            season=mf.season_for_date(day), require_authoritative=True)
        self.assertEqual(resolution["status"],
                         "no_authoritative_revision_known_at_cutoff")
        self.assertIsNone(resolution.get("outcome"))
        report = {}
        self.assertEqual(mc.donor_pool_from_outcomes(
            clean, scoring_weights=self.weights, require_authoritative=True,
            revision_store=in_memory,
            source_verifier=_RetainedStoreVerifier(in_memory),
            cutoff=self.cutoff, report=report), [])
        self.assertFalse(report["authoritative"])
        self.assertFalse(report["independentSourceVerified"])
        self.assertFalse(report["sourceVerification"]["verified"])
        # The retained positive source resolves authoritative rows.
        retained = _retained_store_from_outcomes(self, clean)
        self.assertEqual(retained.source_basis, "retained_sqlite_database")
        self.assertTrue(retained.authority_eligible)
        positive = retained.resolve_as_of(
            game, player, day, self.cutoff, league=self.league,
            season=mf.season_for_date(day), require_authoritative=True)
        self.assertEqual(positive["status"], "resolved")
        self.assertTrue(positive["outcome"]["authoritative"])

    # ------------------------------------------------------------------
    # 7. Direct strict pool/source-verified availability preservation.
    def test_direct_pool_requires_source_verified_and_preserves_diagnostic_paths(self):
        oid = self.first
        clean = {oid: _clean_outcome(oid)}
        store = _retained_store_from_outcomes(self, clean)
        verifier = _RetainedStoreVerifier(store)
        report = {}
        direct = mc.donor_pool_from_outcomes(
            clean, scoring_weights=self.weights, require_authoritative=True,
            revision_store=store, source_verifier=verifier,
            cutoff=self.cutoff, report=report)
        self.assertEqual(len(direct), 1)
        self.assertTrue(report["authoritative"])
        self.assertTrue(report["independentSourceVerified"])
        self.assertTrue(report["sourceVerification"]["verified"])
        self.assertTrue(direct[0]["sourceVerified"])
        # defense in depth: strict eligibility rejects a donor without a
        # verified retained source mark.
        stripped = copy.deepcopy(direct[0])
        stripped.pop("sourceVerified", None)
        self.assertFalse(mc.donor_available(
            stripped,
            {"origin": "2025-12-21T00:00:00+00:00",
             "targetDate": "2026-01-02"},
            require_authoritative=True))
        self.assertTrue(mc.donor_available(
            direct[0],
            {"origin": "2025-12-21T00:00:00+00:00",
             "targetDate": "2026-01-02"},
            require_authoritative=True))
        # Store without verifier is explicit unavailable, not raw-map trust.
        unavailable_report = {}
        self.assertEqual(mc.donor_pool_from_outcomes(
            clean, scoring_weights=self.weights, require_authoritative=True,
            revision_store=store, cutoff=self.cutoff,
            report=unavailable_report), [])
        self.assertIn("missing_independent_donor_source_verification",
                      unavailable_report["blockers"])
        # Diagnostic construction remains available without a source.
        diagnostic = mc.donor_pool_from_outcomes(
            clean, scoring_weights=self.weights, require_authoritative=False)
        self.assertEqual(len(diagnostic), 1)
        self.assertEqual(diagnostic[0]["outcomeId"], oid)

    # ------------------------------------------------------------------
    # 8. Production-equivalent fallback export round-trip + export seam.
    def test_export_identity_seam_and_fallback_round_trip(self):
        oid = self.first
        clean = {oid: _clean_outcome(oid)}
        store = _retained_store_from_outcomes(self, clean)
        verifier = _RetainedStoreVerifier(store)
        block_entry, block_def = _mock_block(
            {kind: [oid] for kind in ("minutes", "shooting", "counts")},
            cutoff=self.cutoff)
        pool, identity = a09d.build_fold_donor_pool(
            clean, block_entry=block_entry, block_definition=block_def,
            scoring_weights=self.weights, require_authoritative=True,
            revision_store=store, source_verifier=verifier)
        self.assertEqual(len(pool), 1)
        self.assertTrue(identity["authoritative"])
        issues, missing = a09d._donor_export_identity_check(
            identity, block_id="fold_1",
            origins=["2026-01-01T00:00:00+00:00"])
        self.assertEqual(issues, [])
        self.assertEqual(missing, [])
        tampered_unverified = copy.deepcopy(identity)
        tampered_unverified.pop("independentSourceVerified", None)
        issues, _ = a09d._donor_export_identity_check(
            tampered_unverified, block_id="fold_1",
            origins=["2026-01-01T00:00:00+00:00"])
        self.assertTrue(any("authoritative_donor_source_unverified" in item
                            for item in issues), issues)
        tampered_verification = copy.deepcopy(identity)
        tampered_verification["sourceVerification"]["method"] = ""
        issues, _ = a09d._donor_export_identity_check(
            tampered_verification, block_id="fold_1",
            origins=["2026-01-01T00:00:00+00:00"])
        self.assertTrue(any(
            "authoritative_donor_source_verification_invalid" in item
            for item in issues), issues)
        tampered_entry = copy.deepcopy(identity)
        tampered_entry["ledger"][0]["sourceVerified"] = False
        issues, _ = a09d._donor_export_identity_check(
            tampered_entry, block_id="fold_1",
            origins=["2026-01-01T00:00:00+00:00"])
        self.assertTrue(any(
            "authoritative_donor_ledger_entry_unverified" in item
            for item in issues), issues)

        # Production-equivalent fallback export round-trip (synthetic fixture
        # explicitly labelled diagnostic/non-authoritative).
        tmp_parent = WORKSPACE_TMP if WORKSPACE_TMP.exists() else None
        tmp = Path(tempfile.mkdtemp(prefix="d23-fallback-", dir=tmp_parent))
        self.addCleanup(shutil.rmtree, tmp, True)
        bundle_root = tmp / "bundle"
        a09d.build_synthetic_matched_head_bundle(
            bundle_root, draw_count=4, minutes_draw_count=4,
            execution_timestamp="2026-12-22T13:27:41+00:00",
            generated_at_utc="2026-12-22T13:27:41+00:00",
            overwrite=True, fast=True, tuning_configs=((15, 40),),
            minimum_rows=1)
        dataset = mf.read_feature_dataset(bundle_root / "dataset")
        corrected = json.loads(
            (bundle_root / "corrected_manifest.json").read_text())
        common = a09d.build_common_case_manifest(
            dataset["cases"], corrected_manifest=corrected,
            evidence_kind=a09d.SYNTHETIC_EVIDENCE_KIND, synthetic_only=True,
            generated_at_utc="2026-12-22T13:27:41+00:00",
            max_dates_per_block=1, max_cases_per_date_role=1,
            max_cases_per_block=4)
        fold_bundle = a09d.load_a09d_fold_heads(
            bundle_root / "minutes", bundle_root / "shooting",
            bundle_root / "counts", allow_synthetic_fixture=True,
            require_authoritative=False)

        class _UnavailableShooting:
            def __init__(self, head):
                self.fit_manifest = copy.deepcopy(head.fit_manifest)
                self.source_version = str(head.source_version)
                self.candidateVersion = str(head.source_version)
                self.synthetic_only = True
                self.not_real_evidence = True

            def predict_fragment(self, case, exposure, **kwargs):
                raise mc.ComponentUnavailableError(
                    "synthetic forced D23 fallback",
                    code="SHOOTING_UNAVAILABLE")

        fallback_bundle = dict(fold_bundle)
        fallback_bundle["blocks"] = dict(fold_bundle["blocks"])
        entry = dict(fold_bundle["blocks"]["fold_1"])
        entry["heads"] = dict(entry["heads"])
        entry["heads"]["shooting"] = _UnavailableShooting(
            entry["heads"]["shooting"])
        fallback_bundle["blocks"]["fold_1"] = entry
        result = a09d.run_a09d_composition(
            dataset["cases"], dataset["outcomes"],
            fold_bundle=fallback_bundle, common_manifest=common,
            blocks=["fold_1"], arm_ids=["independent_heads__combined"],
            draw_count=4, min_oof_rows=30, min_donor_rows=12,
            allow_synthetic_fixture=True, auto_synthetic_comparator=True,
            fallback_mode="empirical_donor",
            generated_at_utc="2026-12-22T13:27:41+00:00",
            execution_timestamp="2026-12-22T13:27:41+00:00")
        export_dir = tmp / "export"
        a09d.export_a09d_result(
            result, export_dir, outcomes=dataset["outcomes"],
            overwrite=True, generated_at_utc="2026-12-22T13:27:41+00:00")
        report = a09d.verify_a09d_export(export_dir)
        self.assertTrue(report["valid"])
        self.assertEqual(report["donorEvidenceValidation"]["status"],
                         "verified")
        self.assertTrue(report["donorEvidenceValidation"]["complete"])
        manifest = json.loads(
            (export_dir / "export_manifest.json").read_text())
        donor_source = manifest["artifactIdentities"]["donorSources"]["fold_1"]
        self.assertIn("sourceVerification", donor_source)
        self.assertFalse(donor_source.get("independentSourceVerified"))
        self.assertTrue(donor_source.get("ledger"))
        self.assertTrue(all("line" not in row for row in donor_source["ledger"]))
        loaded = a09d.load_a09d_arm_export(
            export_dir, "independent_heads__combined")
        fallback_rows = [
            row for row in loaded["records"] if row["status"] == "fallback"]
        self.assertGreater(len(fallback_rows), 0)
        expected_hash = mce.canonical_sha256(donor_source)
        for row in fallback_rows:
            meta = row["fallbackMetadata"]
            binding = row["donorEvidenceBinding"]
            self.assertEqual(meta["donorIdentitySha256"], expected_hash)
            self.assertEqual(binding["donorIdentitySha256"], expected_hash)
            self.assertEqual(meta["donorLedgerSha256"],
                             donor_source["ledgerSha256"])
            self.assertFalse(meta["donorAuthoritative"])
            self.assertIn("donorSourceIdentity", meta)
        # Tampered donor ledger in the export manifest is rejected.
        manifest["artifactIdentities"]["donorSources"]["fold_1"]["ledger"][0][
            "lineSha256"] = "0" * 64
        manifest_path = export_dir / "export_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        a09d._write_sha256sums(export_dir)
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.verify_a09d_export(export_dir)
        self.assertEqual(ctx.exception.code, "donor_evidence_invalid")


if __name__ == "__main__":
    unittest.main()
