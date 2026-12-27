"""D04c regression tests: bind the weekly gate to the same candidate as the
game-level gate.

All databases, manifests, exports and packages created here are synthetic
temporary contract fixtures.  They exercise structural binding only and never
count as real predictive evidence or model activation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

import numpy as np

from . import lock_in
from . import ml_candidate_identity as mci
from . import ml_evidence_kind as mek
from . import ml_ensemble as me
from . import ml_ensemble_a10b as a10b
from . import ml_ensemble_evidence as mee
from . import ml_features as mf
from . import ml_replay as mr
from . import service, weekly_gate as wg
from .service import connect, pack

STAMP = "2026-12-10T10:00:00+00:00"
DECISION_AT = "2026-12-10T12:00:00+00:00"
TIP1 = "2026-12-12T23:00:00+00:00"
TIP2 = "2026-12-13T23:00:00+00:00"
DEADLINE = "2026-12-12T22:00:00+00:00"
EVAL_CUTOFF = "2026-12-15T00:00:00+00:00"
GRADE_CUTOFF = "2026-12-14T12:00:00+00:00"
CALENDAR = {
    "revisionId": "cal-d04c-1", "verified": True, "knownFrom": STAMP,
    "source": "sleeper_matchup_calendar", "sourceVersion": "d04c-cal-1",
    "sourceHash": "c" * 64, "weekOrder": [8],
    "boundaries": [{
        "week": 8, "startAt": "2026-12-07T00:00:00+00:00",
        "endAt": "2026-12-14T00:00:00+00:00"}],
}
DEFAULT_GAMES = (
    {"gameId": "g1", "tipoff": TIP1, "date": "2026-12-12", "week": 8,
     "baselineDraws": [10, 20, 20, 30], "candidateDraws": [30, 30, 30, 30],
     "pts": 25, "known": "2026-12-13T06:00:00+00:00"},
    {"gameId": "g2", "tipoff": TIP2, "date": "2026-12-13", "week": 8,
     "baselineDraws": [20, 40], "candidateDraws": [30, 30], "pts": 10,
     "known": "2026-12-14T06:00:00+00:00"},
)


def _played_row(game):
    points = int(game.get("pts", 10))
    fgm = points // 2
    return {
        "game": game["gameId"], "player": "p1", "date": game["date"],
        "team": "DEN", "opponent": "LAL", "status": "played",
        "statusSource": "nba_final_box", "statusRaw": "1", "min": 30.0,
        "pts": points, "fgm": fgm, "fga": max(15, fgm + 5), "fg3m": 0,
        "fg3a": 5, "ftm": points % 2, "fta": 5, "oreb": 1, "dreb": 4,
        "ast": 3,
        "stl": 1, "blk": 0, "tov": 1, "pf": 2, "tf": 0, "ff": 0,
        "disciplineVerified": True,
    }


def _component_manifest(component_id="task2_direct_score", **overrides):
    entry = {
        "componentId": component_id, "componentVersion": "v-dir-1",
        "componentRole": "direct", "outputKinds": ["score"],
        "trainingCutoff": "2026-12-01T00:00:00+00:00",
        "fitManifestHashes": ["d" * 64], "sourceVersions": {},
    }
    entry.update(overrides)
    return entry


def _calibration():
    return {
        "calibrationMode":
            "predeclared_fixed_thresholds_identity_distribution",
        "calibrationMetadataVersion": me.CALIBRATION_METADATA_VERSION,
        "thresholds": {"byBlock": {"development": [10.0, 20.0, 30.0]}},
        "thresholdProvenanceByBlock": {
            "development": {"source": "predeclared_fixture"}},
    }


def _build_identity(
    *, candidate_id="cand-c04", candidate_version="v1",
    ensemble_kind="score_only", pipeline_version=None,
    component_ids=("task2_direct_score",), weights=None,
    component_manifests=None, calibration=None, scoring_version="s1",
    scoring_weights=None,
    fit_information_cutoff="2026-12-01T00:00:00+00:00",
    fit_identity_sha256="2" * 64, fit_ledger_sha256="5" * 64,
    path_model_version=None,
):
    ids = list(component_ids)
    if weights is None:
        weights = ({ids[0]: 1.0} if len(ids) == 1
                   else {cid: 1.0 / len(ids) for cid in ids})
    if component_manifests is None:
        component_manifests = [_component_manifest(cid) for cid in ids]
    return mci.build_candidate_identity(
        candidate_id=candidate_id, candidate_version=candidate_version,
        ensemble_kind=ensemble_kind, ensemble_version=me.ENSEMBLE_VERSION,
        pipeline_version=pipeline_version or a10b.A10B_PIPELINE_VERSION,
        league_id="1", baseline_component_id=ids[0], component_ids=ids,
        component_manifests=component_manifests, weights=weights,
        calibration_configuration=calibration or _calibration(),
        scoring_version=scoring_version,
        scoring_weights=dict(scoring_weights or {"pts": 1.0}),
        fit_information_cutoff=fit_information_cutoff,
        path_model_version=path_model_version
        or mci.DEFAULT_WEEKLY_PATH_MODEL_VERSION,
        fit_identity_sha256=fit_identity_sha256,
        fit_ledger_sha256=fit_ledger_sha256,
    )


def _rebuild_identity(identity, **overrides):
    return mci.build_candidate_identity(
        candidate_id=overrides.get("candidate_id", identity["candidateId"]),
        candidate_version=overrides.get(
            "candidate_version", identity["candidateVersion"]),
        ensemble_kind=overrides.get(
            "ensemble_kind", identity["ensembleKind"]),
        ensemble_version=overrides.get(
            "ensemble_version", identity["ensembleVersion"]),
        pipeline_version=overrides.get(
            "pipeline_version", identity["pipelineVersion"]),
        league_id=overrides.get("league_id", identity["leagueId"]),
        baseline_component_id=overrides.get(
            "baseline_component_id", identity["baselineComponentId"]),
        component_ids=overrides.get(
            "component_ids", identity["componentIds"]),
        component_manifests=overrides.get(
            "component_manifests", identity["componentManifests"]),
        weights=overrides.get("weights", identity["weights"]),
        calibration_configuration=overrides.get(
            "calibration_configuration",
            identity["calibrationConfiguration"]),
        scoring_version=overrides.get(
            "scoring_version", identity["scoringVersion"]),
        scoring_weights=overrides.get(
            "scoring_weights", identity["scoringWeights"]),
        fit_information_cutoff=overrides.get(
            "fit_information_cutoff", identity["fitInformationCutoff"]),
        path_model_version=overrides.get(
            "path_model_version", identity["pathModelVersion"]),
        fit_identity_sha256=overrides.get(
            "fit_identity_sha256", identity["fitIdentitySha256"]),
        fit_ledger_sha256=overrides.get(
            "fit_ledger_sha256", identity["fitLedgerSha256"]),
        fit_ledger_input_digest=overrides.get(
            "fit_ledger_input_digest", identity["fitLedgerInputDigest"]),
        fit_case_membership_sha256=overrides.get(
            "fit_case_membership_sha256",
            identity["fitCaseMembershipSha256"]),
        fit_outcome_ids_sha256=overrides.get(
            "fit_outcome_ids_sha256", identity["fitOutcomeIdsSha256"]),
        fit_manifest_sha256=overrides.get(
            "fit_manifest_sha256", identity["fitManifestSha256"]),
    )


def _write_weekly_fixture(base, *, scoring_version="s1",
                          scoring_weights=None, finalize=True,
                          skip_appearance_games=()):
    """Create a temporary synthetic canonical weekly source store."""
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    db_path = base / "d04c-weekly-source.sqlite3"
    db = connect(db_path)
    weights = dict(scoring_weights or {"pts": 1.0})
    games = [dict(item) for item in DEFAULT_GAMES]
    snapshot = {
        "leagueId": "1", "rosterId": "7", "issuedAt": STAMP,
        "modelVersion": "m1", "scoringVersion": scoring_version,
        "scoringWeights": weights, "scheduleVersion": "sched-1",
        "season": "2026", "roster": [{"playerId": "p1"}],
        "forecasts": {"p1": []},
        "scheduleCalendar": copy.deepcopy(CALENDAR),
    }
    for game in games:
        snapshot["forecasts"]["p1"].append({
            "gameId": game["gameId"], "date": game["date"], "week": 8,
            "tipoff": game["tipoff"], "forecastBasis": "assumes_playing",
            "forecastId": f"f-p1-{game['gameId']}", "issuedAt": STAMP,
            "_draws": list(game["baselineDraws"]),
        })
    db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
               ("1", "7", STAMP, pack(snapshot)))
    db.commit()
    decision = lock_in.record(
        db, league="1", roster="7", player="p1", week=8,
        decision_at=DECISION_AT, score_to_beat=20.0, game_ids="g1,g2",
        deadline=DEADLINE, forecast_issued_at=STAMP, action="lock",
        eligibility_source="sleeper_verified", now=DECISION_AT)
    for game in games:
        if game["gameId"] in skip_appearance_games:
            continue
        service._save_appearances(db, [_played_row(game)], game["known"])
    if finalize:
        original_now = lock_in._utc_now_iso
        lock_in._utc_now_iso = lambda: GRADE_CUTOFF
        try:
            lock_in.finalize(
                db, decision["decisionId"], now=GRADE_CUTOFF)
        finally:
            lock_in._utc_now_iso = original_now
    db.commit()
    db.close()
    return {
        "base": base, "dbPath": db_path, "snapshot": snapshot,
        "decision": decision, "games": games, "weights": weights,
        "scoringVersion": scoring_version,
    }


def _weekly_manifest(fixture, identity, *, bind_export=True,
                     include_identity_in_manifest=True,
                     candidate_overrides=None, export_overrides=None,
                     row_overrides=None):
    """Build a canonical reference manifest bound to ``identity``."""
    fields = {
        "candidateId": identity["candidateId"],
        "candidateVersion": identity["candidateVersion"],
        "artifactSha256": identity["artifactSha256"],
        "fitInformationCutoff": identity["fitInformationCutoff"],
        "scoringVersion": identity["scoringVersion"],
        "scoringWeights": dict(identity["scoringWeights"]),
        "pathModelVersion": identity["pathModelVersion"],
    }
    rows = []
    for game in fixture["games"]:
        row = {
            "decisionId": fixture["decision"]["decisionId"],
            "gameId": game["gameId"], "playerId": "p1",
            "leagueId": "1", "rosterId": "7", "season": "2026", "week": 8,
            "forecastId": f"cand-p1-{game['gameId']}",
            "issuedAt": "2026-12-10T11:00:00+00:00",
            "tipoff": game["tipoff"], "draws": list(game["candidateDraws"]),
            **fields,
        }
        if bind_export:
            digest = identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD]
            row["candidateIdentity"] = identity
            row["candidateIdentitySha256"] = digest
        if row_overrides:
            row.update(copy.deepcopy(row_overrides))
        rows.append(row)
    export = {
        "forecastVersion": wg.WEEKLY_CANDIDATE_FORECAST_EXPORT_VERSION,
        "rows": rows, **fields,
    }
    if bind_export:
        export["candidateIdentity"] = identity
        export["candidateIdentitySha256"] = identity[
            mci.CANDIDATE_IDENTITY_DIGEST_FIELD]
    if export_overrides:
        export.update(copy.deepcopy(export_overrides))
    candidate = {
        **fields,
        "forecastExport": export,
        "forecastExportSha256": wg.sha256_canonical(export),
        "protocol": "paired_pretip_as_issued",
    }
    if include_identity_in_manifest:
        candidate["candidateIdentity"] = identity
        candidate["candidateIdentitySha256"] = identity[
            mci.CANDIDATE_IDENTITY_DIGEST_FIELD]
    if candidate_overrides:
        candidate.update(copy.deepcopy(candidate_overrides))
    db_path = Path(fixture["dbPath"])
    return {
        "manifestVersion": wg.WEEKLY_REFERENCE_MANIFEST_VERSION,
        "contractVersion": wg.WEEKLY_GATE_CONTRACT_VERSION,
        "evidenceKind": "synthetic_fixture",
        "evaluationCutoff": EVAL_CUTOFF, "gradeCutoff": GRADE_CUTOFF,
        "sourceStore": {
            "kind": "sqlite_read_only", "path": str(db_path),
            "sha256": hashlib.sha256(db_path.read_bytes()).hexdigest(),
        },
        "candidate": candidate,
        "events": [{
            "referenceId": f"ref-{fixture['decision']['decisionId']}",
            "decisionId": fixture["decision"]["decisionId"],
            "evidenceRevision": 1,
        }],
        "contractFixtureOnly": True, "syntheticOnly": True,
        "provenance": {"contractFixtureOnly": True},
    }


def _evaluate_weekly(manifest, base, *, expected=None,
                     evidence_kind="synthetic_fixture"):
    return a10b.evaluate_weekly_lock_in_events(
        manifest, evidence_kind=evidence_kind, base_dir=base,
        expected_candidate_identity=expected)


def _rewrite_artifact_payload(artifact_dir, payload):
    """Replace payload.json while preserving the original artifact manifest."""
    artifact_dir = Path(artifact_dir)
    payload_bytes = mr.canonical_json(me.to_json_safe(payload)).encode("utf-8")
    (artifact_dir / "payload.json").write_bytes(payload_bytes)
    manifest_path = artifact_dir / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["payload.json"] = hashlib.sha256(
        payload_bytes).hexdigest()
    manifest["manifestSha256"] = mr.canonical_sha256({
        key: value for key, value in manifest.items()
        if key != "manifestSha256"})
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")


def _legacy_package(dev_count=36, conf_count=16, folds_count=4, seed=17):
    """Small synthetic legacy (non-A10a) bundle package for pipeline tests."""
    rng = np.random.default_rng(seed)
    weights = dict(mr.PRIMARY_WEIGHTS)
    rows = {cid: [] for cid in ("baseline", "c2", "c3")}

    def add(target_day, split, fold=None, strata=None):
        mu = float(rng.uniform(8.0, 30.0))
        actual = float(np.round(mu + rng.normal(0, 4.0), 1))
        origin = (date.fromisoformat(target_day)
                  - timedelta(days=1)).isoformat() + "T12:00:00+00:00"
        index = len(rows["baseline"])
        base = {"origin": origin, "targetDate": target_day,
                "gameId": f"synthetic_game_{index}",
                "playerId": f"synthetic_player_{index}",
                "actual": actual, "evaluationSplit": split}
        if fold is not None:
            base["fold"] = fold
            spec = next(item for item in mf.ROLLING_FOLDS
                        if item["fold"] == fold)
            earliest = date.fromisoformat(spec["validationStart"]) \
                - timedelta(days=1)
            base["trainingCutoff"] = (
                earliest - timedelta(days=1)).isoformat() \
                + "T00:00:00+00:00"
        elif split == "development":
            base["trainingCutoff"] = "2026-09-29T00:00:00+00:00"
        elif split in ("confirmation", "untouched_holdout"):
            base["trainingCutoff"] = "2026-12-15T00:00:00+00:00"
        if strata:
            base.update(strata)
        for cid, center, sd in (
                ("baseline", mu, 10.0), ("c2", mu + 1.0, 4.0),
                ("c3", mu - 1.0, 4.0)):
            draws = np.round(rng.normal(center, sd, size=16), 2).tolist()
            rows[cid].append(dict(base, scoreDraws=draws))

    for spec in mf.ROLLING_FOLDS[:folds_count]:
        start = date.fromisoformat(spec["validationStart"])
        end = date.fromisoformat(spec["validationEnd"])
        span = (end - start).days
        for i in range(10):
            add((start + timedelta(days=int(i * span / 9))).isoformat(),
                "fold_validation", fold=spec["fold"])
    for i in range(dev_count):
        day = date(2026, 10, 1) + timedelta(
            days=int(i * 60 / max(1, dev_count - 1)))
        add(day.isoformat(), "development",
            strata={"roleBucket": "starter" if i % 2 == 0 else "bench",
                    "historyBucket": "history_3_9",
                    "leadBucket": "lead_0_48h"})
    for i in range(conf_count):
        day = date(2027, 1, 4) + timedelta(
            days=(i % 4) * 7 + (i // 4) % 2)
        add(day.isoformat(), "confirmation")
    bundles = [
        me.make_synthetic_bundle(
            cid, row_list, scoring_weights=weights,
            component_version="synthetic-1")
        for cid, row_list in rows.items()
    ]
    return {
        "components": bundles, "scoringWeights": weights,
        "scoringVersion": mr.PRIMARY_SCORING_VERSION,
        "leagueId": mr.PRIMARY_LEAGUE["leagueId"],
        "ensembleKind": "score_only", "baselineComponentId": "baseline",
        "evidenceKind": "synthetic_fixture",
    }


class D04cCandidateIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(
            prefix="d04c-test-")
        cls.tmp = Path(cls._tmp.name)
        cls.legacy_package = _legacy_package()
        cls.legacy_meta = cls.tmp / "legacy-pipeline-meta"
        cls.legacy_result = me.run_package_pipeline(
            copy.deepcopy(cls.legacy_package), bootstrap_replicates=30,
            created_utc="2026-12-22T00:00:00Z",
            metadata_output=cls.legacy_meta)
        cls.legacy_identity = cls.legacy_result["candidateIdentity"]
        cls.legacy_payload = json.loads(
            (cls.legacy_meta / "payload.json").read_text(encoding="utf-8"))
        cls.a10b_package = mee.build_synthetic_evidence_package(
            ensemble_kind="score_only")
        cls.a10b_meta = cls.tmp / "a10b-pipeline-meta"
        cls.a10b_result = a10b.run_package_pipeline(
            copy.deepcopy(cls.a10b_package), bootstrap_replicates=20,
            created_utc="2026-12-22T00:00:00Z",
            metadata_output=cls.a10b_meta)
        cls.a10b_identity = cls.a10b_result["candidateIdentity"]
        cls.a10b_payload = json.loads(
            (cls.a10b_meta / "payload.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _dir(self, name):
        path = self.tmp / f"{self._testMethodName}-{name}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _weekly_for(self, name, identity, *, fixture_scoring=None,
                    **manifest_kwargs):
        base = self._dir(name)
        scoring_version = (fixture_scoring or {}).get(
            "scoring_version", identity["scoringVersion"])
        scoring_weights = (fixture_scoring or {}).get(
            "scoring_weights", identity["scoringWeights"])
        fixture = _write_weekly_fixture(
            base, scoring_version=scoring_version,
            scoring_weights=scoring_weights)
        manifest = _weekly_manifest(fixture, identity, **manifest_kwargs)
        return base, fixture, manifest

    # ------------------------------------------------------------------
    # 1. Canonical identity reference shape
    def test_candidate_identity_reference_shape_and_tamper(self):
        identity = _build_identity()
        self.assertEqual(identity["identityVersion"],
                         mci.CANDIDATE_IDENTITY_VERSION)
        self.assertIn("ensemble:score_only:", identity["modelArm"])
        self.assertIn("task2_direct_score", identity["modelArm"])
        self.assertEqual(identity["weightsSha256"],
                         mci.sha256_canonical(identity["weights"]))
        core = {key: identity[key] for key in (
            "identityVersion", "modelArm", "candidateId",
            "candidateVersion", "ensembleKind", "ensembleVersion",
            "pipelineVersion", "leagueId", "pathModelVersion",
            "baselineComponentId", "componentIds", "componentManifestsSha256",
            "weightsSha256", "calibrationSha256", "scoringVersion",
            "scoringWeightsSha256", "scoringIdentitySha256",
            "fitInformationCutoff", "fitIdentitySha256", "fitLedgerSha256",
            "fitLedgerInputDigest", "fitCaseMembershipSha256",
            "fitOutcomeIdsSha256", "fitManifestSha256")}
        self.assertEqual(identity["artifactSha256"],
                         mci.sha256_canonical(core))
        self.assertEqual(identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD],
                         mci.candidate_identity_digest(identity))
        normalized = mci.normalize_candidate_identity(identity)
        self.assertEqual(mci.canonical_json(normalized),
                         mci.canonical_json(identity))
        # Every semantic dimension changes the digest.
        variants = {
            "candidate_id": _rebuild_identity(
                identity, candidate_id="cand-other"),
            "candidate_version": _rebuild_identity(
                identity, candidate_version="v2"),
            "weights": _rebuild_identity(
                _build_identity(component_ids=("baseline", "c2")),
                weights={"baseline": 0.4, "c2": 0.6}),
            "fit_hash": _rebuild_identity(
                identity, fit_identity_sha256="e" * 64),
            "cutoff": _rebuild_identity(
                identity,
                fit_information_cutoff="2026-11-01T00:00:00+00:00"),
            "scoring_version": _rebuild_identity(
                identity, scoring_version="s2"),
            "scoring_weights": _rebuild_identity(
                identity, scoring_weights={"pts": 2.0}),
            "pipeline_version": _rebuild_identity(
                identity, pipeline_version="other-pipeline"),
        }
        digests = {identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD]}
        for label, variant in variants.items():
            digest = variant[mci.CANDIDATE_IDENTITY_DIGEST_FIELD]
            self.assertNotIn(digest, digests, label)
            digests.add(digest)
        tampered = copy.deepcopy(identity)
        tampered[mci.CANDIDATE_IDENTITY_DIGEST_FIELD] = "0" * 64
        with self.assertRaisesRegex(ValueError, "disagrees"):
            mci.normalize_candidate_identity(tampered)
        tampered = copy.deepcopy(identity)
        tampered["weights"] = {"task2_direct_score": 0.9}
        with self.assertRaises(ValueError):
            mci.normalize_candidate_identity(tampered)
        tampered = copy.deepcopy(identity)
        tampered["unexpectedField"] = True
        with self.assertRaisesRegex(ValueError, "unsupported fields"):
            mci.normalize_candidate_identity(tampered)
        missing_digest = copy.deepcopy(identity)
        del missing_digest[mci.CANDIDATE_IDENTITY_DIGEST_FIELD]
        with self.assertRaises(ValueError):
            mci.normalize_candidate_identity(missing_digest)
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            _build_identity(weights={"task2_direct_score": 0.5})
        with self.assertRaises(ValueError):
            _build_identity(component_manifests=[
                {"componentId": "task2_direct_score"}])
        compact = mci.compact_candidate_identity_reference(identity)
        self.assertTrue(compact["compactReference"])
        self.assertEqual(
            compact[mci.CANDIDATE_IDENTITY_DIGEST_FIELD],
            identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD])

    # ------------------------------------------------------------------
    # 2. Exact matching identity: structurally matched but inactive
    def test_weekly_export_binding_exact_match_stays_inactive(self):
        identity = _build_identity()
        base, _fixture, manifest = self._weekly_for("match", identity)
        unmatched = _evaluate_weekly(manifest, base)
        self.assertTrue(unmatched["evaluated"])
        self.assertTrue(unmatched["passed"])
        self.assertIsNone(unmatched["candidateIdentityMatched"])
        self.assertEqual(unmatched["candidateIdentityStatus"],
                         "missing_expected_identity")
        self.assertFalse(unmatched["candidateIdentityEligibleForRelease"])
        self.assertFalse(unmatched["releaseEligible"])
        self.assertFalse(unmatched["fullEvidencePass"])
        self.assertFalse(unmatched["activationAllowed"])
        result = _evaluate_weekly(manifest, base, expected=identity)
        self.assertTrue(result["evaluated"])
        self.assertTrue(result["passed"])
        self.assertTrue(result["candidateIdentityMatched"])
        self.assertEqual(result["candidateIdentityStatus"], "matched")
        self.assertTrue(result["candidateIdentityEligibleForRelease"])
        self.assertEqual(result["candidateIdentityFitRelation"],
                         "same_fit_exact_identity")
        self.assertEqual(result["candidateIdentityMismatchFields"], [])
        self.assertFalse(result["candidateIdentityPriorFrozenFit"])
        binding = result["candidateIdentityBinding"]
        self.assertEqual(binding["expectedCandidateIdentitySha256"],
                         identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
        self.assertEqual(binding["resolvedCandidateIdentitySha256"],
                         identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
        self.assertTrue(binding["resolvedCandidateIdentityFreshResolution"])
        self.assertEqual(binding["resolvedCandidateIdentityErrors"], [])
        self.assertIn("weekly_gate.resolve_reference_manifest",
                      binding["resolvedCandidateIdentitySource"])
        # Positive structural fixture stays inactive: diagnostic arithmetic
        # never certifies full prospective evidence or release authority.
        self.assertFalse(result["fullEvidencePass"])
        self.assertFalse(result["verifiedProspectiveEvidence"])
        self.assertFalse(result["activationAllowed"])
        self.assertTrue(result["diagnosticOnly"])
        self.assertFalse(result["releaseEligible"])

    # ------------------------------------------------------------------
    # 2b. Pending final control: an unfinalized decision stays unusable
    def test_pending_final_control_reports_pending_grade(self):
        identity = _build_identity()
        base = self._dir("pending")
        fixture = _write_weekly_fixture(
            base, scoring_version=identity["scoringVersion"],
            scoring_weights=identity["scoringWeights"],
            skip_appearance_games=("g2",))
        manifest = _weekly_manifest(fixture, identity)
        result = _evaluate_weekly(manifest, base, expected=identity)
        self.assertFalse(result["evaluated"])
        reasons = [
            reason for item in (result.get("rejected") or [])
            for reason in (item.get("reasons") or [])]
        self.assertIn("pending_or_blocked_grade", reasons)
        self.assertIn("pending_final", reasons)
        self.assertFalse(result["candidateIdentityMatched"])
        self.assertFalse(result["candidateIdentityEligibleForRelease"])
        self.assertFalse(result["releaseEligible"])
        self.assertFalse(result["fullEvidencePass"])
        self.assertFalse(result["activationAllowed"])

    # ------------------------------------------------------------------
    # 3. Unbound export / manifest / row tampering is rejected
    def test_weekly_export_unbound_or_tampered_rejected(self):
        identity = _build_identity()
        base, _fixture, unbound = self._weekly_for(
            "unbound", identity, bind_export=False)
        result = _evaluate_weekly(unbound, base, expected=identity)
        self.assertFalse(result["candidateIdentityMatched"])
        self.assertEqual(result["candidateIdentityStatus"],
                         "unresolved_weekly_identity")
        self.assertFalse(result["candidateIdentityEligibleForRelease"])
        errors = result["candidateIdentityBinding"][
            "resolvedCandidateIdentityErrors"]
        self.assertIn("weekly_export_not_bound_to_candidate_identity", errors)
        # Manifest candidate header tamper: identity declares {"pts": 1.0}
        # scoring weights but the manifest candidate header claims {"pts": 2.0}.
        base, _fixture, header_tampered = self._weekly_for(
            "header", identity,
            candidate_overrides={"scoringWeights": {"pts": 2.0}})
        result = _evaluate_weekly(header_tampered, base, expected=identity)
        self.assertFalse(result["candidateIdentityMatched"])
        errors = result["candidateIdentityBinding"][
            "resolvedCandidateIdentityErrors"]
        self.assertIn("weekly_manifest_identity_scoringWeights_mismatch",
                      errors)
        # Export header carries a different hash for the same identity.
        base, _fixture, export_tampered = self._weekly_for(
            "export", identity,
            export_overrides={"weightsSha256": "f" * 64})
        result = _evaluate_weekly(export_tampered, base, expected=identity)
        self.assertEqual(result["candidateIdentityStatus"],
                         "unresolved_weekly_identity")
        errors = result["candidateIdentityBinding"][
            "resolvedCandidateIdentityErrors"]
        self.assertIn("weekly_export_identity_weightsSha256_mismatch", errors)
        # One row tampered with a different fit hash.
        base, _fixture, row_tampered = self._weekly_for(
            "row", identity, row_overrides={"fitIdentitySha256": "e" * 64})
        result = _evaluate_weekly(row_tampered, base, expected=identity)
        self.assertEqual(result["candidateIdentityStatus"],
                         "unresolved_weekly_identity")
        errors = result["candidateIdentityBinding"][
            "resolvedCandidateIdentityErrors"]
        self.assertTrue(any(
            "weekly_export_row_identity_fitIdentitySha256_mismatch" in item
            for item in errors), errors)
        # Reference manifest without candidateIdentity cannot bind.
        base, _fixture, no_identity = self._weekly_for(
            "no-identity", identity, include_identity_in_manifest=False)
        result = _evaluate_weekly(no_identity, base, expected=identity)
        self.assertFalse(result["candidateIdentityMatched"])
        self.assertTrue(result["candidateIdentityBinding"][
            "resolvedCandidateIdentityErrors"])
        self.assertFalse(result["candidateIdentityEligibleForRelease"])

    # ------------------------------------------------------------------
    # 4. Equal human-readable IDs with mismatched identity components
    def test_equal_labels_mismatched_identity_fields_ineligible(self):
        expected = _build_identity()
        two_expected = _build_identity(
            component_ids=("baseline", "c2"),
            weights={"baseline": 0.5, "c2": 0.5})

        def check(name, resolved, expected_identity, relation, fields,
                  *, fixture_scoring=None, prior=False):
            base, _fixture, manifest = self._weekly_for(
                name, resolved, fixture_scoring=fixture_scoring)
            result = _evaluate_weekly(
                manifest, base, expected=expected_identity)
            self.assertTrue(result["evaluated"], name)
            self.assertTrue(result["passed"], name)
            self.assertFalse(result["candidateIdentityMatched"], name)
            self.assertEqual(result["candidateIdentityStatus"], "mismatch",
                             name)
            self.assertFalse(result["candidateIdentityEligibleForRelease"],
                             name)
            self.assertEqual(result["candidateIdentityFitRelation"],
                             relation, name)
            self.assertEqual(result["candidateIdentityPriorFrozenFit"],
                             prior, name)
            self.assertFalse(result["releaseEligible"], name)
            self.assertFalse(result["activationAllowed"], name)
            for field in fields:
                self.assertIn(field,
                              result["candidateIdentityMismatchFields"],
                              f"{name}:{field}")
            binding = result["candidateIdentityBinding"]
            self.assertEqual(binding["resolvedCandidateIdentitySha256"],
                             resolved[mci.CANDIDATE_IDENTITY_DIGEST_FIELD],
                             name)
            self.assertEqual(binding["expectedCandidateIdentitySha256"],
                             expected_identity[
                                 mci.CANDIDATE_IDENTITY_DIGEST_FIELD], name)
            return result

        # Same readable labels but a different weight vector.
        changed_weights = _rebuild_identity(
            two_expected, weights={"baseline": 0.4, "c2": 0.6})
        check("weights", changed_weights, two_expected,
              "alternate_arm_ineligible",
              ("weights", "weightsSha256", "artifactSha256",
               "candidateIdentitySha256"))
        # Same labels + weights but a different fit identity hash.
        check("fit-hash", _rebuild_identity(
            expected, fit_identity_sha256="e" * 64), expected,
            "different_fit_ineligible",
            ("fitIdentitySha256", "artifactSha256",
             "candidateIdentitySha256"))
        # Same labels, different candidateVersion.
        check("version", _rebuild_identity(
            expected, candidate_version="v2"), expected,
            "candidate_label_mismatch_ineligible",
            ("candidateVersion", "artifactSha256",
             "candidateIdentitySha256"))
        # Weekly evidence scored under a different scoring version.
        check("scoring-version", _rebuild_identity(
            expected, scoring_version="s2"), expected,
            "scoring_mismatch_ineligible",
            ("scoringVersion", "scoringIdentitySha256"),
            fixture_scoring={"scoring_version": "s2",
                             "scoring_weights": {"pts": 1.0}})
        # Different scoring weights under the same scoring version.
        check("scoring-weights", _rebuild_identity(
            expected, scoring_weights={"pts": 2.0}), expected,
            "scoring_mismatch_ineligible",
            ("scoringWeights", "scoringWeightsSha256",
             "scoringIdentitySha256"),
            fixture_scoring={"scoring_version": "s1",
                             "scoring_weights": {"pts": 2.0}})
        # Alternate arm / pipeline version.
        check("arm", _rebuild_identity(
            expected, pipeline_version="other-pipeline"), expected,
            "alternate_arm_ineligible",
            ("pipelineVersion", "modelArm", "artifactSha256",
             "candidateIdentitySha256"))
        # Genuine prior frozen fit: earlier fit cutoff + different fit hash.
        check("prior-fit", _rebuild_identity(
            expected, fit_identity_sha256="e" * 64,
            fit_information_cutoff="2026-11-01T00:00:00+00:00"), expected,
            "prior_frozen_fit_ineligible",
            ("fitInformationCutoff", "fitIdentitySha256", "artifactSha256",
             "candidateIdentitySha256"), prior=True)
        # Exact matching identity: structurally eligible, still inactive.
        base, _fixture, match_manifest = self._weekly_for("exact", expected)
        matched = _evaluate_weekly(match_manifest, base, expected=expected)
        self.assertTrue(matched["candidateIdentityMatched"])
        self.assertEqual(matched["candidateIdentityStatus"], "matched")
        self.assertTrue(matched["candidateIdentityEligibleForRelease"])
        self.assertFalse(matched["fullEvidencePass"])
        self.assertFalse(matched["activationAllowed"])

    # ------------------------------------------------------------------
    # 5. Fresh resolver identity vs caller labels / copied summary digest
    def test_fresh_resolver_identity_ignores_caller_labels_and_digest(self):
        expected = _build_identity()
        other = _build_identity(candidate_version="v2",
                                fit_identity_sha256="e" * 64)
        other_base, _f, other_manifest = self._weekly_for("other", other)
        match_base, _f, match_manifest = self._weekly_for("match", expected)
        other_summary = _evaluate_weekly(other_manifest, other_base)
        match_summary = _evaluate_weekly(match_manifest, match_base)
        # Caller labels / digests copied into the summary cannot override the
        # fresh resolution of the embedded manifest/export.
        forged = copy.deepcopy(other_summary)
        forged["resolvedCandidateIdentity"] = expected
        forged["candidateIdentity"] = expected
        forged["candidateVersion"] = expected["candidateVersion"]
        forged[mci.CANDIDATE_IDENTITY_DIGEST_FIELD] = expected[
            mci.CANDIDATE_IDENTITY_DIGEST_FIELD]
        forged["binding"] = copy.deepcopy(forged["binding"])
        forged["binding"]["candidateIdentitySha256"] = expected[
            mci.CANDIDATE_IDENTITY_DIGEST_FIELD]
        forged["binding"]["candidateVersion"] = expected["candidateVersion"]
        binding = mci.evaluate_weekly_candidate_binding(
            forged, expected_candidate_identity=expected,
            evidence_kind="synthetic_fixture")
        self.assertFalse(binding["candidateIdentityMatched"])
        self.assertEqual(binding["identityStatus"], "mismatch")
        self.assertEqual(binding["resolvedCandidateIdentitySha256"],
                         other[mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
        self.assertFalse(binding["identityEligibleForRelease"])
        # D04b validator seam: the fresh identity returned by the canonical
        # summary validator is authoritative over summary labels/digests.
        mismatch_via_validator = mci.evaluate_weekly_candidate_binding(
            match_summary, expected_candidate_identity=expected,
            evidence_kind="synthetic_fixture",
            summary_validation={
                "valid": True, "realFullPass": True,
                "resolvedCandidateIdentity": other,
                "resolvedCandidateIdentitySha256": other[
                    mci.CANDIDATE_IDENTITY_DIGEST_FIELD]})
        self.assertFalse(mismatch_via_validator["candidateIdentityMatched"])
        self.assertEqual(mismatch_via_validator["identityStatus"], "mismatch")
        self.assertIn("validate_weekly_gate_summary",
                      mismatch_via_validator[
                          "resolvedCandidateIdentitySource"])
        matched_via_validator = mci.evaluate_weekly_candidate_binding(
            other_summary, expected_candidate_identity=expected,
            evidence_kind="synthetic_fixture",
            summary_validation={
                "valid": True, "realFullPass": True,
                "resolvedCandidateIdentity": expected,
                "resolvedCandidateIdentitySha256": expected[
                    mci.CANDIDATE_IDENTITY_DIGEST_FIELD]})
        self.assertTrue(matched_via_validator["candidateIdentityMatched"])
        self.assertEqual(matched_via_validator["identityStatus"], "matched")
        # Validator identity with a mismatched declared digest is rejected.
        bad_digest = mci.evaluate_weekly_candidate_binding(
            match_summary, expected_candidate_identity=expected,
            evidence_kind="synthetic_fixture",
            summary_validation={
                "valid": True, "realFullPass": True,
                "resolvedCandidateIdentity": expected,
                "resolvedCandidateIdentitySha256": "0" * 64})
        self.assertFalse(bad_digest["candidateIdentityMatched"])
        self.assertEqual(bad_digest["identityStatus"],
                         "unresolved_weekly_identity")
        self.assertFalse(bad_digest["identityEligibleForRelease"])
        self.assertTrue(any("weekly_validator_identity_invalid" in err
                            for err in bad_digest[
                                "resolvedCandidateIdentityErrors"]))
        # Tampered manifest digest in the summary binding fails re-resolution.
        tampered_summary = copy.deepcopy(match_summary)
        tampered_summary["binding"]["manifestCanonicalSha256"] = "0" * 64
        tampered = mci.evaluate_weekly_candidate_binding(
            tampered_summary, expected_candidate_identity=expected,
            evidence_kind="synthetic_fixture")
        self.assertFalse(tampered["candidateIdentityMatched"])
        self.assertIn("weekly_summary_manifest_digest_mismatch",
                      tampered["resolvedCandidateIdentityErrors"])

    # ------------------------------------------------------------------
    # 6. Both activation evaluators accept/pass the expected identity
    def test_activation_evaluators_diagnostic_identity_fields(self):
        from .test_ml_release_gates_b05 import (
            _build_real_gate_dataset, _gate_cases_for_split)
        _c, _o, _s, split_manifest = _build_real_gate_dataset(
            development_weeks=8, development_outcomes=40,
            confirmation_outcomes=20, holdout_outcomes=20)
        dev = _gate_cases_for_split(split_manifest, "development")
        conf = _gate_cases_for_split(split_manifest, "confirmation")
        hold = _gate_cases_for_split(split_manifest, "untouched_holdout")
        expected = _build_identity()
        other = _build_identity(candidate_version="v2",
                                fit_identity_sha256="e" * 64)
        base, _f, manifest = self._weekly_for("expected", expected)
        weekly_match = _evaluate_weekly(manifest, base, expected=expected)
        base_other, _f2, manifest_other = self._weekly_for("other", other)
        weekly_mismatch = _evaluate_weekly(
            manifest_other, base_other, expected=expected)
        self.assertTrue(weekly_match["candidateIdentityMatched"])
        self.assertFalse(weekly_mismatch["candidateIdentityMatched"])
        weights = {"baseline": 0.0, "good": 1.0}

        def run_legacy(weekly, expected_identity=expected):
            return me.evaluate_activation_candidate(
                dev, conf, weights, component_ids=["baseline", "good"],
                baseline_component_id="baseline",
                evidence_kind="synthetic_fixture",
                untouched_holdout_cases=hold,
                best_single_fit_component="good",
                bootstrap_replicates=50, bootstrap_seed=20261220,
                split_manifest=split_manifest,
                weekly_lock_in_result=weekly,
                expected_candidate_identity=expected_identity)

        def run_a10b(weekly, expected_identity=expected):
            return a10b.evaluate_candidate_a10b(
                dev, conf, weights, component_ids=["baseline", "good"],
                baseline_component_id="baseline",
                evidence_kind="synthetic_fixture",
                untouched_holdout_cases=hold,
                best_single_fit_component="good",
                bootstrap_replicates=50, bootstrap_seed=20261220,
                split_manifest=split_manifest,
                weekly_lock_in_result=weekly,
                expected_candidate_identity=expected_identity)

        for label, runner in (("legacy", run_legacy), ("a10b", run_a10b)):
            matched = runner(weekly_match)
            self.assertEqual(matched["candidateIdentity"], expected, label)
            self.assertEqual(matched["candidateIdentitySha256"],
                             expected[mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
            self.assertTrue(matched["weeklyCandidateIdentityMatched"], label)
            self.assertEqual(matched["weeklyCandidateIdentityStatus"],
                             "matched", label)
            self.assertTrue(
                matched["weeklyCandidateIdentityEligibleForRelease"], label)
            self.assertEqual(matched["weeklyCandidateIdentityFitRelation"],
                             "same_fit_exact_identity", label)
            self.assertFalse(matched["activationAllowed"], label)
            self.assertFalse(matched["savedWeeklyLockInGatePass"], label)
            self.assertFalse(matched["weeklyLockInFullEvidencePass"], label)
            self.assertEqual(matched["defaultModelUnchanged"], True, label)
            mismatched = runner(weekly_mismatch)
            self.assertFalse(
                mismatched["weeklyCandidateIdentityMatched"], label)
            self.assertEqual(mismatched["weeklyCandidateIdentityStatus"],
                             "mismatch", label)
            self.assertFalse(
                mismatched["weeklyCandidateIdentityEligibleForRelease"], label)
            self.assertEqual(
                mismatched["weeklyCandidateIdentityFitRelation"],
                "different_fit_ineligible", label)
            self.assertFalse(mismatched["activationAllowed"], label)
            self.assertIn("candidateVersion",
                          mismatched["weeklyCandidateIdentityMismatchFields"])
            missing = runner(weekly_match, expected_identity=None)
            self.assertFalse(
                missing["weeklyCandidateIdentityEligibleForRelease"], label)
            self.assertEqual(missing["weeklyCandidateIdentityStatus"],
                             "missing_expected_identity", label)
            self.assertIsNone(missing["weeklyCandidateIdentityMatched"], label)
            self.assertFalse(missing["activationAllowed"], label)

    # ------------------------------------------------------------------
    # 7. Real-evidence branch: prior-fit / mismatched identity blocks release
    def test_activation_evaluators_block_real_weekly_identity_mismatch(self):
        from .test_ml_release_gates_b05 import (
            _build_real_gate_dataset, _gate_cases_for_split,
            _provenance_with_grid)
        _c, _o, _s, split_manifest = _build_real_gate_dataset()
        dev = _gate_cases_for_split(split_manifest, "development")
        conf = _gate_cases_for_split(split_manifest, "confirmation")
        hold = _gate_cases_for_split(split_manifest, "untouched_holdout")
        expected = _build_identity()
        prior_fit = _rebuild_identity(
            expected, fit_identity_sha256="e" * 64,
            fit_information_cutoff="2026-11-01T00:00:00+00:00")
        weekly = {
            "evaluated": True, "pending": False, "passed": True,
            "partial": False, "fullEvidencePass": True,
            "verifiedProspectiveEvidence": True,
            "verificationRequired": True, "diagnosticOnly": False,
            "realEvidenceBound": True, "authoritativeEligible": True,
            "evidenceKind": "real",
            "gatePolicyVersion": me.GATE_POLICY_VERSION,
            "gateCriteriaSha256": me.FROZEN_GATE_CRITERIA_SHA256,
            "activationAllowed": False, "usableSavedEvents": 3,
        }
        verifier = lambda binding, context=None: {"verified": True}
        validation = {
            "valid": True, "bindingPresent": True, "realFullPass": True,
            "resolvedCandidateIdentity": prior_fit,
            "resolvedCandidateIdentitySha256": prior_fit[
                mci.CANDIDATE_IDENTITY_DIGEST_FIELD],
        }
        weights = {"baseline": 0.0, "good": 1.0}
        with mock.patch.object(
                wg, "validate_weekly_gate_summary",
                lambda summary, **kwargs: dict(validation)):
            a10b_result = a10b.evaluate_candidate_a10b(
                dev, conf, weights, component_ids=["baseline", "good"],
                baseline_component_id="baseline", evidence_kind="real",
                source_verifier=verifier, untouched_holdout_cases=hold,
                best_single_fit_component="good",
                bootstrap_replicates=2000, bootstrap_seed=20261220,
                threshold_provenance_by_block=_provenance_with_grid(),
                split_manifest=split_manifest,
                weekly_lock_in_result=copy.deepcopy(weekly),
                expected_candidate_identity=expected)
            legacy_result = me.evaluate_activation_candidate(
                dev, conf, weights, component_ids=["baseline", "good"],
                baseline_component_id="baseline", evidence_kind="real",
                source_verifier=verifier, untouched_holdout_cases=hold,
                best_single_fit_component="good",
                bootstrap_replicates=2000, bootstrap_seed=20261220,
                split_manifest=split_manifest,
                weekly_lock_in_result=copy.deepcopy(weekly),
                expected_candidate_identity=expected)
        for label, result in (("a10b", a10b_result),
                              ("legacy", legacy_result)):
            self.assertEqual(
                result["activationStatus"],
                "experimental_ineligible_weekly_candidate_identity", label)
            self.assertFalse(result["activationAllowed"], label)
            self.assertFalse(result["savedWeeklyLockInGatePass"], label)
            self.assertFalse(result["weeklyLockInFullEvidencePass"], label)
            self.assertFalse(result["weeklyCandidateIdentityMatched"], label)
            self.assertFalse(
                result["weeklyCandidateIdentityEligibleForRelease"], label)
            self.assertEqual(result["weeklyCandidateIdentityStatus"],
                             "mismatch", label)
            self.assertEqual(result["weeklyCandidateIdentityFitRelation"],
                             "prior_frozen_fit_ineligible", label)
            self.assertTrue(
                result["weeklyCandidateIdentityPriorFrozenFit"], label)
            self.assertIn("fitInformationCutoff",
                          result["weeklyCandidateIdentityMismatchFields"],
                          label)
            self.assertEqual(result["candidateIdentitySha256"],
                             expected[mci.CANDIDATE_IDENTITY_DIGEST_FIELD],
                             label)
            self.assertIn("ineligible",
                          result["activationReason"].lower(), label)

    # ------------------------------------------------------------------
    # 8. Trusted game-level workflows derive + pass the same identity
    def test_pipelines_derive_identity_and_bind_weekly_evidence(self):
        legacy_again = me.run_package_pipeline(
            copy.deepcopy(self.legacy_package), bootstrap_replicates=30,
            created_utc="2026-12-22T00:00:00Z")
        legacy_identity = legacy_again["candidateIdentity"]
        self.assertEqual(
            legacy_identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD],
            self.legacy_identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
        self.assertEqual(legacy_again["candidateIdentitySha256"],
                         self.legacy_identity[
                             mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
        # Legacy fit cutoffs are date-only inclusive values.  A weekly
        # manifest must use a timestamp cutoff, so weekly evidence for the
        # same labels/fit hash at the same-day timestamp is still ineligible
        # (exact identity comparison, never silently relaxed).
        legacy_other_ts = _rebuild_identity(
            legacy_identity, fit_identity_sha256="e" * 64,
            fit_information_cutoff=(
                legacy_identity["fitInformationCutoff"]
                + "T23:59:59.999999+00:00"))
        base = self._dir("legacy-mismatch")
        fixture = _write_weekly_fixture(
            base, scoring_version=legacy_identity["scoringVersion"],
            scoring_weights=legacy_identity["scoringWeights"])
        manifest = _weekly_manifest(fixture, legacy_other_ts)
        package = copy.deepcopy(self.legacy_package)
        package["_weeklyLockInBaseDir"] = str(base)
        out = self._dir("legacy-mismatch-meta")
        result = me.run_package_pipeline(
            package, bootstrap_replicates=30,
            created_utc="2026-12-22T00:00:00Z", metadata_output=out,
            weekly_lock_in_events=manifest)
        activation = result["activation"]
        self.assertFalse(activation["weeklyCandidateIdentityMatched"])
        self.assertEqual(activation["weeklyCandidateIdentityStatus"], "mismatch")
        self.assertFalse(
            activation["weeklyCandidateIdentityEligibleForRelease"])
        self.assertEqual(activation["weeklyCandidateIdentityFitRelation"],
                         "different_fit_ineligible")
        self.assertIn("fitInformationCutoff",
                      activation["weeklyCandidateIdentityMismatchFields"])
        self.assertFalse(activation["activationAllowed"])
        self.assertEqual(result["candidateIdentitySha256"],
                         legacy_identity[
                             mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
        loaded = me.load_ensemble_metadata(
            out, expected_candidate_identity=legacy_identity)
        loaded_binding = loaded["weeklyCandidateIdentityBinding"]
        self.assertFalse(loaded_binding["candidateIdentityMatched"])
        self.assertEqual(loaded_binding["identityStatus"], "mismatch")
        a10b_again = a10b.run_package_pipeline(
            copy.deepcopy(self.a10b_package), bootstrap_replicates=20,
            created_utc="2026-12-22T00:00:00Z")
        a10b_identity = a10b_again["candidateIdentity"]
        self.assertEqual(
            a10b_identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD],
            self.a10b_identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
        a10b_other = _rebuild_identity(
            a10b_identity, fit_identity_sha256="e" * 64)
        for label, identity, expect_match in (
                ("match", a10b_identity, True),
                ("mismatch", a10b_other, False)):
            base = self._dir(f"a10b-{label}")
            fixture = _write_weekly_fixture(
                base, scoring_version=identity["scoringVersion"],
                scoring_weights=identity["scoringWeights"])
            manifest = _weekly_manifest(fixture, identity)
            out = self._dir(f"a10b-{label}-meta")
            result = a10b.run_package_pipeline(
                copy.deepcopy(self.a10b_package),
                bootstrap_replicates=20,
                created_utc="2026-12-22T00:00:00Z", metadata_output=out,
                weekly_lock_in_events=manifest, base_dir=str(base))
            activation = result["activation"]
            self.assertEqual(activation["weeklyCandidateIdentityMatched"],
                             expect_match, f"a10b:{label}")
            self.assertEqual(activation["weeklyCandidateIdentityStatus"],
                             "matched" if expect_match else "mismatch",
                             f"a10b:{label}")
            self.assertEqual(
                activation["weeklyCandidateIdentityEligibleForRelease"],
                expect_match, f"a10b:{label}")
            self.assertFalse(activation["activationAllowed"],
                             f"a10b:{label}")
            self.assertFalse(activation["savedWeeklyLockInGatePass"])
            self.assertEqual(result["candidateIdentitySha256"],
                             a10b_identity[
                                 mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
            loaded = me.load_ensemble_metadata(
                out, expected_candidate_identity=a10b_identity)
            self.assertEqual(loaded["candidateIdentity"][
                mci.CANDIDATE_IDENTITY_DIGEST_FIELD],
                a10b_identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
            self.assertIs(
                loaded["weeklyCandidateIdentityBinding"][
                    "candidateIdentityMatched"], expect_match)

    # ------------------------------------------------------------------
    # 9. Metadata persistence identity binding, tamper and legacy artifacts
    def test_metadata_identity_persistence_tamper_and_legacy_artifact(self):
        identity = self.a10b_identity
        payload_base = self.a10b_payload
        meta_dir_base = self.a10b_meta
        other = _rebuild_identity(identity, fit_identity_sha256="e" * 64)
        common = {
            "scoring_version": identity["scoringVersion"],
            "scoring_weights": identity["scoringWeights"],
            "component_ids": identity["componentIds"],
            "training_cutoff": identity["fitInformationCutoff"],
            "evidence_kind": "synthetic_fixture",
            "created_utc": "2026-12-22T00:00:00Z",
        }
        loaded = me.load_ensemble_metadata(
            meta_dir_base, expected_candidate_identity=identity)
        self.assertEqual(
            loaded["candidateIdentity"][
                mci.CANDIDATE_IDENTITY_DIGEST_FIELD],
            identity[mci.CANDIDATE_IDENTITY_DIGEST_FIELD])
        with self.assertRaisesRegex(
                ValueError, "disagrees with expected candidate identity"):
            me.load_ensemble_metadata(
                meta_dir_base, expected_candidate_identity=other)
        with self.assertRaisesRegex(ValueError, "identityVersion"):
            me.load_ensemble_metadata(
                meta_dir_base, expected_candidate_identity={"bad": 1})
        with self.assertRaisesRegex(
                ValueError, "disagrees with expected candidate identity"):
            me.save_ensemble_metadata(
                self._dir("save-other"), copy.deepcopy(payload_base),
                expected_candidate_identity=other, **common)
        saved = me.save_ensemble_metadata(
            self._dir("save-match"), copy.deepcopy(payload_base),
            expected_candidate_identity=identity, **common)
        self.assertIn("payload.json", saved["files"])
        base, _fixture, manifest_other = self._weekly_for(
            "meta-other", other)
        weekly_mismatch = _evaluate_weekly(
            manifest_other, base, expected=identity)
        self.assertFalse(weekly_mismatch["candidateIdentityMatched"])
        authority = copy.deepcopy(payload_base)
        authority["weeklyLockIn"] = copy.deepcopy(weekly_mismatch)
        authority["savedWeeklyLockInGatePass"] = True
        with self.assertRaisesRegex(
                ValueError, "weekly_candidate_identity_mismatch"):
            me.save_ensemble_metadata(
                self._dir("save-authority"), authority,
                expected_candidate_identity=identity, **common)
        diagnostic = copy.deepcopy(payload_base)
        diagnostic["weeklyLockIn"] = copy.deepcopy(weekly_mismatch)
        diagnostic["activationAllowed"] = False
        meta_dir = self._dir("save-diagnostic")
        me.save_ensemble_metadata(
            meta_dir, diagnostic, expected_candidate_identity=identity,
            **common)
        saved_payload = json.loads(
            (meta_dir / "payload.json").read_text(encoding="utf-8"))
        self.assertFalse(saved_payload["weeklyCandidateIdentityMatched"])
        self.assertEqual(saved_payload["weeklyCandidateIdentityStatus"],
                         "mismatch")
        self.assertFalse(
            saved_payload["weeklyCandidateIdentityEligibleForRelease"])
        self.assertFalse(saved_payload["activationAllowed"])
        self.assertFalse(saved_payload["savedWeeklyLockInGatePass"])
        self.assertFalse(saved_payload["weeklyLockInFullEvidencePass"])
        diagnostic_loaded = me.load_ensemble_metadata(
            meta_dir, expected_candidate_identity=identity)
        self.assertFalse(diagnostic_loaded[
            "weeklyCandidateIdentityBinding"]["candidateIdentityMatched"])
        self.assertFalse(diagnostic_loaded["payload"]["activationAllowed"])
        # Older artifacts without candidateIdentity stay readable unbound,
        # but cannot be loaded against an expected identity.
        old_payload = copy.deepcopy(payload_base)
        for key in list(old_payload):
            if key.startswith("weeklyCandidateIdentity") \
                    or key == "candidateIdentity":
                del old_payload[key]
        old_dir = self._dir("legacy-artifact")
        me.save_ensemble_metadata(old_dir, old_payload, **common)
        old_loaded = me.load_ensemble_metadata(old_dir)
        self.assertIsNone(old_loaded.get("candidateIdentity"))
        with self.assertRaisesRegex(
                ValueError, "lacks candidateIdentity required"):
            me.load_ensemble_metadata(
                old_dir, expected_candidate_identity=identity)
        # Tampered compact candidateIdentity digest fails load.
        tampered_payload = copy.deepcopy(payload_base)
        tampered_payload["candidateIdentity"][
            mci.CANDIDATE_IDENTITY_DIGEST_FIELD] = "0" * 64
        tampered_dir = self._dir("tampered-digest")
        shutil.copytree(
            meta_dir_base, tampered_dir, dirs_exist_ok=True)
        _rewrite_artifact_payload(tampered_dir, tampered_payload)
        with self.assertRaisesRegex(
                ValueError, "metadata_candidate_identity_sha_mismatch"):
            me.load_ensemble_metadata(tampered_dir)
        # Tampering the weights fit identity also alters the D06 source
        # identity binding (weights artifact hash), so it is rejected at that
        # earlier integrity boundary before candidate identity reconstruction.
        tampered_fit = copy.deepcopy(payload_base)
        tampered_fit["weights"] = copy.deepcopy(tampered_fit["weights"])
        tampered_fit["weights"]["fitIdentity"] = {
            "fitIdentitySha256": "f" * 64}
        fit_dir = self._dir("tampered-fit")
        shutil.copytree(meta_dir_base, fit_dir, dirs_exist_ok=True)
        _rewrite_artifact_payload(fit_dir, tampered_fit)
        with self.assertRaisesRegex(
                ValueError, mek.SOURCE_IDENTITY_MISMATCH_CODE):
            me.load_ensemble_metadata(fit_dir)


if __name__ == "__main__":
    unittest.main()
