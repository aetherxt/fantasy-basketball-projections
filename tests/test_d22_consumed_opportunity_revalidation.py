"""D22 regression tests: revalidate consumed opportunity evidence on load.

All fixtures are synthetic/diagnostic contract fixtures (fold and direct count
heads), never real evidence or activation approval.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import numpy as np

from . import ml_counts as mc
from . import ml_counts_oof as mo
from . import ml_replay as mr
from . import opportunity_denominator as od
from . import replay_origin as replay
from .test_ml_counts import (
    fit_small, future_case, marginal_exposure, synthetic_training_set)
from .test_ml_counts_oof import fit_fold_for_tests
from .test_opportunity_and_matchup_rates import (
    CUTOFF, OBSERVED, _outcome, _real_shaped_exposures_copy,
    _real_shaped_outcome_copy, _record)


def _load_artifact_json(path):
    payload = json.loads((Path(path) / "payload.json").read_text(
        encoding="utf-8"))
    manifest = json.loads((Path(path) / "artifact_manifest.json").read_text(
        encoding="utf-8"))
    return payload, manifest


def _save_artifact_json(path, payload, manifest):
    path = Path(path)
    if isinstance(payload.get("fitManifest"), dict):
        payload["fitManifestSha256"] = mo.canonical_sha256(
            payload["fitManifest"])
        manifest["fitManifest"] = copy.deepcopy(payload["fitManifest"])
    payload_text = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    (path / "payload.json").write_text(payload_text, encoding="utf-8")
    manifest["files"]["payload.json"] = hashlib.sha256(
        (path / "payload.json").read_bytes()).hexdigest()
    unsigned = {key: value for key, value in manifest.items()
                if key != "manifestSha256"}
    manifest["manifestSha256"] = mo.canonical_sha256(unsigned)
    (path / "artifact_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2)
        + "\n", encoding="utf-8")


def _rewrite_arrays(path, manifest, *, drop_keys=()):
    path = Path(path)
    array_name = manifest.get("arrayFile")
    with np.load(path / array_name, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files
                  if key not in set(drop_keys)}
    np.savez_compressed(path / array_name, **arrays)
    manifest["files"][array_name] = hashlib.sha256(
        (path / array_name).read_bytes()).hexdigest()


def _rehash_entry(entry):
    entry["entrySha256"] = od.canonical_sha256(
        {key: value for key, value in entry.items()
         if key != "entrySha256"})
    return entry


def _rebuild_ledger(entries, fit_cutoff, rejection_reasons=None):
    entries = [_rehash_entry(entry) for entry in entries]
    return od.build_opportunity_consumed_ledger(
        entries, fit_cutoff=fit_cutoff,
        rejection_reasons=rejection_reasons or {})


def _sync_artifact_ledger(
        payload, manifest, ledger, *, update_authority=None,
        update_kind=None, sync_metadata=True, sync_fit_manifest=True,
        sync_payload_ledger=True, sync_binding=True):
    fit_manifest = payload.get("fitManifest")
    if sync_payload_ledger:
        payload["opportunityLedger"] = ledger
        payload["opportunityLedgerSha256"] = ledger.get("ledgerSha256")
    if sync_binding:
        payload["opportunityLedgerBinding"] = od.ledger_binding_summary(
            ledger)
    if sync_fit_manifest and isinstance(fit_manifest, dict):
        fit_manifest["opportunityConsumedLedger"] = ledger
        fit_manifest["opportunityConsumedLedgerSha256"] = ledger.get(
            "ledgerSha256")
    if update_authority is not None:
        payload["opportunityAuthority"] = bool(update_authority)
        if isinstance(fit_manifest, dict):
            fit_manifest["opportunityAuthority"] = bool(update_authority)
    if update_kind is not None:
        payload["opportunityEvidenceKind"] = update_kind
        if isinstance(fit_manifest, dict):
            fit_manifest["opportunityEvidenceKind"] = update_kind
    if sync_metadata:
        for stat, meta in (payload.get("opportunityMetadata") or {}).items():
            if not isinstance(meta, dict):
                continue
            stat_entry = (ledger.get("byStat") or {}).get(stat) or {}
            if meta.get("consumedLedgerSha256") not in (None, ""):
                meta["consumedLedgerSha256"] = ledger.get("ledgerSha256")
            if "consumedLedgerEntriesSha256" in meta:
                if "consumedLedgerStatEntriesSha256" in meta:
                    meta["consumedLedgerEntriesSha256"] = ledger.get(
                        "entriesSha256")
                else:
                    meta["consumedLedgerEntriesSha256"] = stat_entry.get(
                        "entriesSha256")
            if "consumedLedgerStatEntriesSha256" in meta:
                meta["consumedLedgerStatEntriesSha256"] = stat_entry.get(
                    "entriesSha256")
            if meta.get("consumedLedgerFitCutoff") not in (None, ""):
                meta["consumedLedgerFitCutoff"] = ledger.get("fitCutoff")
            if "consumedFields" in meta:
                meta["consumedFields"] = list(stat_entry.get("consumedFields")
                                              or [])
            if "consumedSourceIds" in meta:
                meta["consumedSourceIds"] = list(stat_entry.get("sourceIds")
                                                 or [])
            if "consumedSourceRevisionIds" in meta:
                meta["consumedSourceRevisionIds"] = list(
                    stat_entry.get("sourceRevisionIds") or [])
            if "consumedSourceRecordSha256s" in meta:
                meta["consumedSourceRecordSha256s"] = list(
                    stat_entry.get("sourceRecordSha256s") or [])
            if "consumedContentSha256s" in meta:
                meta["consumedContentSha256s"] = list(
                    stat_entry.get("contentSha256s") or [])
            if "consumedLabelRevisionKnownFromValues" in meta:
                meta["consumedLabelRevisionKnownFromValues"] = list(
                    stat_entry.get("labelRevisionKnownFromValues") or [])
            if "consumedObservedAtValues" in meta:
                meta["consumedObservedAtValues"] = list(
                    stat_entry.get("observedAtValues") or [])
    return payload, manifest


def _ast_entry(ledger):
    return next(entry for entry in ledger["entries"]
                if entry.get("stat") == "ast")


class D22ConsumedOpportunityRevalidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="d22-opp-")
        base = Path(cls._tmp.name)
        cls.fold_fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8, include_opportunity=True)
        cls.fold_model, cls.fold_spec = fit_fold_for_tests(
            cls.fold_fixture, 1, opportunity_min_rows=4)
        cls.fold_artifact = base / "fold_base"
        cls.fold_model.save_artifact(cls.fold_artifact)
        cls.fold_cutoff = replay.resolve_cutoff(
            cls.fold_model.fit_manifest["fitInformationCutoff"])["value"]

        cls.count_cases, raw_outcomes = synthetic_training_set(
            count=12, opportunity=True)
        cls.count_outcomes = copy.deepcopy(raw_outcomes)
        for outcome in cls.count_outcomes.values():
            outcome["revisionKnownFrom"] = (
                f"{outcome['targetDate']}T07:00:00+00:00")
        cls.count_model = fit_small(cls.count_cases, cls.count_outcomes)
        cls.count_artifact = base / "count_base"
        cls.count_model.save_artifact(cls.count_artifact)
        cls.count_cutoff = replay.resolve_cutoff(
            cls.count_model.fit_manifest["fitInformationCutoff"])["value"]

        pm_cases, pm_outcomes = synthetic_training_set(
            count=8, opportunity=False)
        cls.perminute_model = fit_small(pm_cases, pm_outcomes)
        cls.perminute_artifact = base / "perminute_base"
        cls.perminute_model.save_artifact(cls.perminute_artifact)

        cls.cases = cls.fold_fixture["cases"]
        cls.exposures = cls.fold_fixture["exposureFixtures"]
        cls.prediction_case = next(
            case for case in cls.cases
            if "2026-01-01" <= case["targetDate"] <= "2026-01-28")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _copy(self, base_artifact, name="case"):
        tmp = tempfile.TemporaryDirectory(prefix=f"d22-{name}-")
        self.addCleanup(tmp.cleanup)
        target = Path(tmp.name) / "artifact"
        shutil.copytree(base_artifact, target)
        return target

    def _load_fold_raises(self, path, *, require_authoritative=False,
                          verifier=None, reasons=None):
        with self.assertRaises((ValueError, mr.ConsumerEvidenceError)) as ctx:
            mo.load_fold_artifact(
                path, require_authoritative=require_authoritative,
                opportunity_evidence_verifier=verifier)
        if reasons:
            error = ctx.exception
            text = f"{getattr(error, 'reason', '')} {error}".casefold()
            self.assertTrue(any(str(reason).casefold() in text
                                for reason in reasons),
                            f"expected one of {reasons}, got {error!r}")
        return ctx.exception

    def _load_count_raises(self, path, *, require_authoritative=False,
                           verifier=None, reasons=None):
        with self.assertRaises((ValueError, mr.ConsumerEvidenceError)) as ctx:
            mc.CountHeadModel.load_artifact(
                path, require_authoritative=require_authoritative,
                opportunity_evidence_verifier=verifier)
        if reasons:
            error = ctx.exception
            text = f"{getattr(error, 'reason', '')} {error}".casefold()
            self.assertTrue(any(str(reason).casefold() in text
                                for reason in reasons),
                            f"expected one of {reasons}, got {error!r}")
        return ctx.exception

    # -- reproduction and ordinary diagnostics ---------------------------
    def test_reproduction_negative_ast_exposure_and_2099_observation(self):
        path = self._copy(self.fold_artifact, "negative-2099")
        payload, manifest = _load_artifact_json(path)
        ledger = copy.deepcopy(payload["opportunityLedger"])
        entry = _ast_entry(ledger)
        entry["value"] = -7
        entry["informativeZero"] = False
        entry["observedAt"] = "2099-01-01T00:00:00+00:00"
        entry["effectiveAvailability"] = "2099-01-01T00:00:00+00:00"
        new_ledger = _rebuild_ledger(
            ledger["entries"], ledger["fitCutoff"],
            ledger.get("rejectionReasonsByStat"))
        _sync_artifact_ledger(
            payload, manifest, new_ledger, update_authority=True,
            update_kind="synthetic_fixture")
        for meta in payload["opportunityMetadata"].values():
            if isinstance(meta, dict) and meta.get("consumedLedgerSha256"):
                meta["opportunityAuthority"] = True
        _save_artifact_json(path, payload, manifest)
        self.assertFalse(od.validate_ledger_binding(
            new_ledger, fit_cutoff=self.fold_cutoff)[0])
        self._load_fold_raises(
            path, reasons=("opportunity_consumed_ledger_negative_value",
                           "invalid_opportunity_ledger"))

        # Positive count but future observation only.
        path2 = self._copy(self.fold_artifact, "future-2099")
        payload, manifest = _load_artifact_json(path2)
        ledger = copy.deepcopy(payload["opportunityLedger"])
        entry = _ast_entry(ledger)
        entry["observedAt"] = "2099-01-01T00:00:00+00:00"
        entry["effectiveAvailability"] = "2099-01-01T00:00:00+00:00"
        new_ledger = _rebuild_ledger(
            ledger["entries"], ledger["fitCutoff"],
            ledger.get("rejectionReasonsByStat"))
        self.assertEqual(
            od.validate_ledger_binding(
                new_ledger, fit_cutoff=self.fold_cutoff)[0], False)
        self.assertEqual(
            od.validate_ledger_binding(
                new_ledger, fit_cutoff=self.fold_cutoff)[1],
            "opportunity_consumed_ledger_observed_after_cutoff")
        _sync_artifact_ledger(payload, manifest, new_ledger)
        _save_artifact_json(path2, payload, manifest)
        self._load_fold_raises(
            path2,
            reasons=("opportunity_consumed_ledger_observed_after_cutoff",
                     "invalid_opportunity_ledger"))

        # Same negative/future ledger rejected by the direct count loader too.
        count_path = self._copy(self.count_artifact, "count-negative")
        payload, manifest = _load_artifact_json(count_path)
        ledger = copy.deepcopy(payload["opportunityLedger"])
        entry = _ast_entry(ledger)
        entry["value"] = -3
        entry["observedAt"] = "2099-01-01T00:00:00+00:00"
        entry["effectiveAvailability"] = "2099-01-01T00:00:00+00:00"
        new_ledger = _rebuild_ledger(
            ledger["entries"], ledger["fitCutoff"],
            ledger.get("rejectionReasonsByStat"))
        _sync_artifact_ledger(payload, manifest, new_ledger)
        _save_artifact_json(count_path, payload, manifest)
        self._load_count_raises(
            count_path,
            reasons=("opportunity_consumed_ledger_negative_value",
                     "invalid_opportunity_ledger"))

    def test_valid_synthetic_diagnostics_and_per_minute_fallback_roundtrip(self):
        fold_path = self._copy(self.fold_artifact, "fold-valid")
        loaded, _manifest = mo.load_fold_artifact(fold_path)
        self.assertFalse(loaded.opportunity_authority)
        self.assertFalse(loaded.opportunity_authority_claimed)
        self.assertFalse(loaded.opportunity_authority_verified)
        self.assertIsNone(loaded.opportunity_authority_reason)
        self.assertTrue(loaded.opportunity_ledger_validated)
        self.assertEqual(loaded.opportunity_evidence_kind, "synthetic_fixture")
        self.assertTrue(loaded.synthetic_only)
        self.assertEqual(loaded.opportunity_metadata["ast"]["opportunityAuthority"],
                         False)
        self.assertTrue(loaded.opportunity_metadata["ast"]["fixtureMarked"])
        exposure = self.exposures[self.prediction_case["caseId"]]
        out = loaded.predict_counts(
            self.prediction_case, exposure,
            seed=self.prediction_case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(out["metadata"]["opportunityAuthority"])
        self.assertFalse(out["metadata"]["opportunityAuthorityClaimed"])
        self.assertTrue(out["metadata"]["opportunityLedgerRevalidated"])
        self.assertEqual(out["metadata"]["opportunityEvidenceKind"],
                         "synthetic_fixture")
        ast_meta = out["metadata"]["perStat"]["ast"]
        self.assertFalse(ast_meta["opportunityAuthority"])
        self.assertEqual(ast_meta["opportunityLedgerSha256"],
                         loaded.opportunity_ledger["ledgerSha256"])

        count_path = self._copy(self.count_artifact, "count-valid")
        loaded_count, _manifest = mc.CountHeadModel.load_artifact(count_path)
        self.assertFalse(loaded_count.opportunity_authority)
        self.assertFalse(loaded_count.opportunity_authority_claimed)
        self.assertTrue(loaded_count.opportunity_ledger_validated)
        self.assertEqual(loaded_count.opportunity_evidence_kind,
                         "synthetic_fixture")
        case = future_case(self.count_cases[0])
        exposure = marginal_exposure(case, 40)
        count_out = loaded_count.predict_counts(
            case, exposure, seed=case["seed"])
        self.assertFalse(count_out["metadata"]["opportunityAuthority"])
        self.assertFalse(count_out["metadata"]["opportunityAuthorityClaimed"])
        self.assertTrue(count_out["metadata"]["opportunityLedgerRevalidated"])
        self.assertEqual(count_out["metadata"]["opportunityEvidenceKind"],
                         "synthetic_fixture")

        pm_path = self._copy(self.perminute_artifact, "perminute-valid")
        loaded_pm, _manifest = mc.CountHeadModel.load_artifact(pm_path)
        self.assertFalse(loaded_pm.opportunity_authority)
        self.assertTrue(loaded_pm.opportunity_ledger_validated)
        self.assertEqual(loaded_pm.opportunity_ledger["entryCount"], 0)
        self.assertEqual(loaded_pm.opportunity_evidence_kind, "unspecified")
        pm_out = loaded_pm.predict_counts(case, exposure, seed=case["seed"])
        self.assertFalse(pm_out["metadata"]["perStat"]["ast"]["opportunityUsed"])
        self.assertFalse(pm_out["metadata"]["perStat"]["ast"]
                         ["opportunityAvailable"])
        self.assertFalse(pm_out["metadata"]["opportunityAuthority"])

    # -- identity, metadata and cutoff ------------------------------------
    def test_mismatched_source_identities_and_metadata_claims_rejected(self):
        # Ledger mutated but per-stat metadata source identity lists stale.
        path = self._copy(self.fold_artifact, "source-mismatch")
        payload, manifest = _load_artifact_json(path)
        ledger = copy.deepcopy(payload["opportunityLedger"])
        _ast_entry(ledger)["sourceId"] = "different_provider_source"
        new_ledger = _rebuild_ledger(
            ledger["entries"], ledger["fitCutoff"],
            ledger.get("rejectionReasonsByStat"))
        _sync_artifact_ledger(payload, manifest, new_ledger,
                              sync_metadata=False)
        _save_artifact_json(path, payload, manifest)
        self._load_fold_raises(
            path, reasons=("opportunity_metadata_consumedSourceIds_mismatch",
                           "invalid_opportunity_ledger"))

        # Metadata source list altered only.
        path2 = self._copy(self.fold_artifact, "metadata-source")
        payload, manifest = _load_artifact_json(path2)
        payload["opportunityMetadata"]["ast"]["consumedSourceIds"] = [
            "someone_else"]
        _save_artifact_json(path2, payload, manifest)
        self._load_fold_raises(
            path2, reasons=("opportunity_metadata_consumedSourceIds_mismatch",
                            "invalid_opportunity_ledger"))

        # Payload and fit-manifest ledger copies disagree.
        path3 = self._copy(self.fold_artifact, "ledger-copy")
        payload, manifest = _load_artifact_json(path3)
        ledger = copy.deepcopy(payload["opportunityLedger"])
        _ast_entry(ledger)["sourceRevisionId"] = "rev-copy-drift"
        new_ledger = _rebuild_ledger(
            ledger["entries"], ledger["fitCutoff"],
            ledger.get("rejectionReasonsByStat"))
        payload["opportunityLedger"] = new_ledger
        payload["opportunityLedgerSha256"] = new_ledger["ledgerSha256"]
        payload["opportunityLedgerBinding"] = od.ledger_binding_summary(
            new_ledger)
        _save_artifact_json(path3, payload, manifest)
        self._load_fold_raises(
            path3, reasons=("opportunity_consumed_ledger_copy_mismatch",
                            "invalid_opportunity_ledger"))

        # Tampered payload binding summary.
        path4 = self._copy(self.fold_artifact, "binding-tamper")
        payload, manifest = _load_artifact_json(path4)
        payload["opportunityLedgerBinding"]["byStat"]["ast"]["sourceIds"] = [
            "spoofed"]
        _save_artifact_json(path4, payload, manifest)
        self._load_fold_raises(
            path4, reasons=("opportunity_consumed_ledger_binding_mismatch",
                            "invalid_opportunity_ledger"))

        # Hash-consistent fixture ledger with a claimed authority flag must not
        # make the loaded artifact authoritative.
        path5 = self._copy(self.fold_artifact, "claimed-authority")
        payload, manifest = _load_artifact_json(path5)
        payload["opportunityAuthority"] = True
        payload["fitManifest"]["opportunityAuthority"] = True
        for meta in payload["opportunityMetadata"].values():
            if isinstance(meta, dict) and meta.get("consumedLedgerSha256"):
                meta["opportunityAuthority"] = True
        _save_artifact_json(path5, payload, manifest)
        self._load_fold_raises(
            path5, reasons=("opportunity_ledger_authority_mismatch",
                            "invalid_opportunity_ledger"))

    def test_missing_fit_cutoff_and_cutoff_mismatch_rejected(self):
        path = self._copy(self.fold_artifact, "no-fit-cutoff")
        payload, manifest = _load_artifact_json(path)
        ledger = copy.deepcopy(payload["opportunityLedger"])
        new_ledger = _rebuild_ledger(
            ledger["entries"], None, ledger.get("rejectionReasonsByStat"))
        self.assertEqual(
            od.validate_ledger_binding(
                new_ledger, fit_cutoff=self.fold_cutoff),
            (False, "opportunity_consumed_ledger_fit_cutoff_missing"))
        _sync_artifact_ledger(payload, manifest, new_ledger)
        _save_artifact_json(path, payload, manifest)
        self._load_fold_raises(
            path, reasons=("opportunity_consumed_ledger_fit_cutoff_missing",
                           "invalid_opportunity_ledger"))

        path2 = self._copy(self.fold_artifact, "no-entry-cutoff")
        payload, manifest = _load_artifact_json(path2)
        ledger = copy.deepcopy(payload["opportunityLedger"])
        _ast_entry(ledger).pop("fitCutoff", None)
        new_ledger = _rebuild_ledger(
            ledger["entries"], ledger["fitCutoff"],
            ledger.get("rejectionReasonsByStat"))
        self.assertEqual(
            od.validate_ledger_binding(
                new_ledger, fit_cutoff=self.fold_cutoff)[0], False)
        _sync_artifact_ledger(payload, manifest, new_ledger)
        _save_artifact_json(path2, payload, manifest)
        self._load_fold_raises(
            path2, reasons=("opportunity_consumed_ledger_entry_cutoff_mismatch",
                            "invalid_opportunity_ledger"))

        path3 = self._copy(self.fold_artifact, "cutoff-mismatch")
        payload, manifest = _load_artifact_json(path3)
        ledger = copy.deepcopy(payload["opportunityLedger"])
        other_cutoff = (
            replay.parse_timestamp(self.fold_cutoff)
            - timedelta(days=1)).isoformat()
        entries = ledger["entries"]
        for entry in entries:
            entry["fitCutoff"] = other_cutoff
        new_ledger = _rebuild_ledger(
            entries, other_cutoff, ledger.get("rejectionReasonsByStat"))
        self.assertEqual(
            od.validate_ledger_binding(
                new_ledger, fit_cutoff=self.fold_cutoff),
            (False, "opportunity_consumed_ledger_cutoff_mismatch"))
        _sync_artifact_ledger(payload, manifest, new_ledger)
        _save_artifact_json(path3, payload, manifest)
        self._load_fold_raises(
            path3, reasons=("opportunity_consumed_ledger_cutoff_mismatch",
                            "invalid_opportunity_ledger"))

    # -- value, zero, event subset and stale correction -------------------
    def test_impossible_zero_subset_bounds_and_stale_correction_rejected(self):
        base_payload, _manifest = _load_artifact_json(
            self._copy(self.fold_artifact, "zeros-base"))
        base_ledger = copy.deepcopy(base_payload["opportunityLedger"])

        def _validate_mutation(mutator, reason):
            ledger = copy.deepcopy(base_ledger)
            mutator(_ast_entry(ledger))
            new_ledger = _rebuild_ledger(
                ledger["entries"], ledger["fitCutoff"],
                ledger.get("rejectionReasonsByStat"))
            ok, found = od.validate_ledger_binding(
                new_ledger, fit_cutoff=self.fold_cutoff)
            self.assertFalse(ok)
            self.assertEqual(found, reason)
            return new_ledger

        _validate_mutation(
            lambda entry: entry.update(value=0, informativeZero=False),
            "opportunity_consumed_ledger_impossible_zero")
        _validate_mutation(
            lambda entry: entry.update(value=0, informativeZero=True,
                                       realizedEventCount=5),
            "opportunity_consumed_ledger_impossible_zero")
        _validate_mutation(
            lambda entry: entry.update(value=0, informativeZero=True,
                                       realizedEventCount=None),
            "opportunity_consumed_ledger_zero_events_unverified")
        _validate_mutation(
            lambda entry: entry.update(value=3, realizedEventCount=5),
            "opportunity_consumed_ledger_subset_bounds_violation")

        # A genuine informative zero (0 opportunities / 0 realized events).
        ledger = copy.deepcopy(base_ledger)
        _ast_entry(ledger).update(value=0, informativeZero=True,
                                  realizedEventCount=0)
        zero_ledger = _rebuild_ledger(
            ledger["entries"], ledger["fitCutoff"],
            ledger.get("rejectionReasonsByStat"))
        self.assertEqual(
            od.validate_ledger_binding(
                zero_ledger, fit_cutoff=self.fold_cutoff), (True, None))

        # Loader rejects an impossible-zero ledger after consistent hashing.
        path = self._copy(self.fold_artifact, "impossible-zero-load")
        payload, manifest = _load_artifact_json(path)
        ledger = copy.deepcopy(payload["opportunityLedger"])
        _ast_entry(ledger).update(value=0, informativeZero=False)
        new_ledger = _rebuild_ledger(
            ledger["entries"], ledger["fitCutoff"],
            ledger.get("rejectionReasonsByStat"))
        _sync_artifact_ledger(payload, manifest, new_ledger)
        _save_artifact_json(path, payload, manifest)
        self._load_fold_raises(
            path, reasons=("opportunity_consumed_ledger_impossible_zero",
                           "invalid_opportunity_ledger"))

        # Stale correction: observed/effective availability or label revision
        # after the actual fit cutoff, or availability before observedAt.
        future = (replay.parse_timestamp(self.fold_cutoff)
                  + timedelta(days=1)).isoformat()
        _validate_mutation(
            lambda entry: entry.update(observedAt=future,
                                       effectiveAvailability=future),
            "opportunity_consumed_ledger_observed_after_cutoff")
        _validate_mutation(
            lambda entry: entry.update(labelRevisionKnownFrom=future),
            "opportunity_consumed_ledger_label_revision_after_cutoff")
        _validate_mutation(
            lambda entry: entry.update(effectiveAvailability="2025-10-01T00:00:00+00:00"),
            "opportunity_consumed_ledger_availability_conflict")

    def test_wrong_stat_field_unit_and_source_identities_rejected(self):
        base_payload, _manifest = _load_artifact_json(
            self._copy(self.fold_artifact, "fields-base"))
        base_ledger = copy.deepcopy(base_payload["opportunityLedger"])

        cases = (
            ({"consumedField": "reboundChances"},
             "opportunity_consumed_ledger_consumed_field_mismatch"),
            ({"denominator": "reboundChances"},
             "opportunity_consumed_ledger_denominator_mismatch"),
            ({"sourceNativeField": "opponentNearRimFga"},
             "opportunity_consumed_ledger_source_field_mismatch"),
            ({"scope": "opponent_team_game"},
             "opportunity_consumed_ledger_scope_mismatch"),
            ({"unit": "per100"},
             "opportunity_consumed_ledger_non_game_count_unit"),
            ({"stat": "tov"},
             "opportunity_consumed_ledger_tov_forbidden"),
            ({"stat": "xyz"},
             "opportunity_consumed_ledger_unsupported_stat"),
            ({"sourceId": ""},
             "opportunity_consumed_ledger_missing_source_id"),
            ({"sourceRevisionId": ""},
             "opportunity_consumed_ledger_missing_source_revision_id"),
            ({"sourceRecordSha256": "xyz"},
             "opportunity_consumed_ledger_invalid_source_record_sha256"),
            ({"contentSha256": "0" * 64},
             "opportunity_consumed_ledger_invalid_content_sha256"),
        )
        for update, expected_reason in cases:
            ledger = copy.deepcopy(base_ledger)
            _ast_entry(ledger).update(update)
            new_ledger = _rebuild_ledger(
                ledger["entries"], ledger["fitCutoff"],
                ledger.get("rejectionReasonsByStat"))
            ok, reason = od.validate_ledger_binding(
                new_ledger, fit_cutoff=self.fold_cutoff)
            self.assertFalse(ok, update)
            self.assertEqual(reason, expected_reason, update)

        # Missing identity field.
        ledger = copy.deepcopy(base_ledger)
        _ast_entry(ledger)["identity"].pop("playerId", None)
        new_ledger = _rebuild_ledger(
            ledger["entries"], ledger["fitCutoff"],
            ledger.get("rejectionReasonsByStat"))
        self.assertEqual(
            od.validate_ledger_binding(
                new_ledger, fit_cutoff=self.fold_cutoff),
            (False, "opportunity_consumed_ledger_missing_identity"))

        # Loader rejects a hash-consistent wrong-unit ledger.
        path = self._copy(self.fold_artifact, "wrong-unit-load")
        payload, manifest = _load_artifact_json(path)
        ledger = copy.deepcopy(payload["opportunityLedger"])
        _ast_entry(ledger)["unit"] = "per100"
        new_ledger = _rebuild_ledger(
            ledger["entries"], ledger["fitCutoff"],
            ledger.get("rejectionReasonsByStat"))
        _sync_artifact_ledger(payload, manifest, new_ledger)
        _save_artifact_json(path, payload, manifest)
        self._load_fold_raises(
            path, reasons=("opportunity_consumed_ledger_non_game_count_unit",
                           "invalid_opportunity_ledger"))

    # -- duplicate rows, estimator/ledger pairs ---------------------------
    def test_duplicate_rows_and_outcomes_rejected(self):
        base_payload, _manifest = _load_artifact_json(
            self._copy(self.fold_artifact, "dupes-base"))
        base_ledger = copy.deepcopy(base_payload["opportunityLedger"])

        # Exact duplicate entry.
        ledger = copy.deepcopy(base_ledger)
        ledger["entries"].append(copy.deepcopy(_ast_entry(ledger)))
        new_ledger = _rebuild_ledger(
            ledger["entries"], ledger["fitCutoff"],
            ledger.get("rejectionReasonsByStat"))
        self.assertEqual(
            od.validate_ledger_binding(
                new_ledger, fit_cutoff=self.fold_cutoff),
            (False, "opportunity_consumed_ledger_duplicate_entry"))

        # Same outcome row repeated under a changed source revision.
        ledger = copy.deepcopy(base_ledger)
        duplicate = copy.deepcopy(_ast_entry(ledger))
        duplicate["sourceRevisionId"] = "rev-duplicate-outcome"
        duplicate.pop("entrySha256", None)
        ledger["entries"].append(_rehash_entry(duplicate))
        new_ledger = _rebuild_ledger(
            ledger["entries"], ledger["fitCutoff"],
            ledger.get("rejectionReasonsByStat"))
        self.assertEqual(
            od.validate_ledger_binding(
                new_ledger, fit_cutoff=self.fold_cutoff),
            (False, "opportunity_consumed_ledger_duplicate_outcome_row"))

        # Same stat identity repeated with a different outcome ID.
        ledger = copy.deepcopy(base_ledger)
        duplicate = copy.deepcopy(_ast_entry(ledger))
        duplicate["outcomeId"] = duplicate["outcomeId"] + "-dup"
        ledger["entries"].append(_rehash_entry(duplicate))
        new_ledger = _rebuild_ledger(
            ledger["entries"], ledger["fitCutoff"],
            ledger.get("rejectionReasonsByStat"))
        self.assertEqual(
            od.validate_ledger_binding(
                new_ledger, fit_cutoff=self.fold_cutoff),
            (False, "opportunity_consumed_ledger_duplicate_outcome_row"))

        # Loader rejects duplicate ledger rows.
        path = self._copy(self.fold_artifact, "dupes-load")
        payload, manifest = _load_artifact_json(path)
        ledger = copy.deepcopy(payload["opportunityLedger"])
        duplicate = copy.deepcopy(_ast_entry(ledger))
        duplicate["sourceRevisionId"] = "rev-dup-load"
        ledger["entries"].append(_rehash_entry(duplicate))
        new_ledger = _rebuild_ledger(
            ledger["entries"], ledger["fitCutoff"],
            ledger.get("rejectionReasonsByStat"))
        _sync_artifact_ledger(payload, manifest, new_ledger)
        _save_artifact_json(path, payload, manifest)
        self._load_fold_raises(
            path, reasons=("opportunity_consumed_ledger_duplicate_outcome_row",
                           "opportunity_consumed_ledger_duplicate_entry",
                           "invalid_opportunity_ledger"))

    def test_missing_estimator_ledger_pair_rejected(self):
        # Ledger removed from both payload and fit manifest while opportunity
        # metadata/head metadata claim availability.
        path = self._copy(self.fold_artifact, "no-ledger")
        payload, manifest = _load_artifact_json(path)
        payload.pop("opportunityLedger", None)
        payload.pop("opportunityLedgerSha256", None)
        payload.pop("opportunityLedgerBinding", None)
        payload["fitManifest"].pop("opportunityConsumedLedger", None)
        payload["fitManifest"].pop("opportunityConsumedLedgerSha256", None)
        _save_artifact_json(path, payload, manifest)
        self._load_fold_raises(
            path, reasons=("missing_opportunity_consumed_ledger",
                           "invalid_opportunity_ledger"))

        # Fit manifest copy missing while payload ledger remains.
        path2 = self._copy(self.fold_artifact, "fit-ledger-missing")
        payload, manifest = _load_artifact_json(path2)
        payload["fitManifest"].pop("opportunityConsumedLedger", None)
        _save_artifact_json(path2, payload, manifest)
        self._load_fold_raises(
            path2, reasons=("opportunity_consumed_ledger_missing_from_artifact",
                            "invalid_opportunity_ledger"))

        # Payload copy missing while fit manifest ledger remains.
        path3 = self._copy(self.fold_artifact, "payload-ledger-missing")
        payload, manifest = _load_artifact_json(path3)
        payload.pop("opportunityLedger", None)
        _save_artifact_json(path3, payload, manifest)
        self._load_fold_raises(
            path3, reasons=("opportunity_consumed_ledger_missing_from_artifact",
                            "invalid_opportunity_ledger"))

        # Estimator array missing while metadata says the head is available.
        path4 = self._copy(self.fold_artifact, "count-estimator-missing")
        payload, manifest = _load_artifact_json(path4)
        _rewrite_arrays(path4, manifest, drop_keys=("opp_count_ast",))
        _save_artifact_json(path4, payload, manifest)
        self._load_fold_raises(
            path4, reasons=("missing_opportunity_estimator",))

        # Direct count loader also rejects the missing count estimator pair.
        count5 = self._copy(self.count_artifact, "count-estimator-missing")
        payload, manifest = _load_artifact_json(count5)
        _rewrite_arrays(count5, manifest, drop_keys=("opp_count_ast",))
        _save_artifact_json(count5, payload, manifest)
        self._load_count_raises(
            count5, reasons=("missing_opportunity_estimator",))

        # Denominator estimator missing while metadata says it was fitted.
        path6 = self._copy(self.fold_artifact, "denom-estimator-missing")
        payload, manifest = _load_artifact_json(path6)
        fitted_stat = next(
            stat for stat, meta in payload["opportunityMetadata"].items()
            if isinstance(meta, dict) and meta.get("denominatorModelFitted"))
        _rewrite_arrays(
            path6, manifest, drop_keys=(f"opp_denom_{fitted_stat}",))
        _save_artifact_json(path6, payload, manifest)
        self._load_fold_raises(
            path6, reasons=("missing_opportunity_estimator",))

        # Estimator present while metadata marks the head unavailable.
        path7 = self._copy(self.fold_artifact, "estimator-unavailable")
        payload, manifest = _load_artifact_json(path7)
        payload["opportunityMetadata"]["ast"]["available"] = False
        payload["opportunityMetadata"]["ast"]["opportunity_available"] = False
        _save_artifact_json(path7, payload, manifest)
        self._load_fold_raises(
            path7, reasons=("invalid_opportunity_metadata",
                            "opportunity array present for unavailable"))

    # -- earlier fixture resolution and authority seam --------------------
    def test_resolved_earlier_fixture_and_authority_requires_retained_evidence(self):
        # A late snapshot correction resolved by a genuinely earlier matching
        # revision remains a valid diagnostic ledger entry.
        late_rec = od.build_opportunity_record(
            {"potentialAssists": 8},
            source_id="verified_provider_fixture",
            source_revision_id="rev-late",
            observed_at="2026-10-03T12:00:00+00:00",
            game_id="G1", player_id="P1", target_date="2026-10-01",
            team_id="T1", units="game_count",
            evidence_kind="synthetic_fixture", synthetic_only=True,
            not_real_evidence=True, fixture_only=True,
            diagnostic_only=True)
        late_out = _outcome("ast", 4, record=late_rec)
        late_out["opportunityAvailableAt"] = "2026-10-03T12:00:00+00:00"
        earlier = _outcome("ast", 4, record=_record("ast", 7))
        resolved = od.resolve_opportunity_stat_evidence(
            late_out, "ast", claims=[("external", earlier)], cutoff=CUTOFF,
            allow_fixture=True)
        self.assertTrue(resolved["eligible"])
        self.assertEqual(resolved["exposure"], 7.0)
        self.assertEqual(resolved["lateClaimsIgnored"], 1)
        entry = od.ledger_entry(
            resolved, outcome_id="2026-10-01|G1|P1", outcome=earlier,
            cutoff=CUTOFF)
        entry["fitCutoff"] = CUTOFF
        self.assertIsNotNone(entry["realizedEventCount"])
        ledger = od.build_opportunity_consumed_ledger(
            [entry], fit_cutoff=CUTOFF)
        self.assertEqual(
            od.validate_ledger_binding(ledger, fit_cutoff=CUTOFF),
            (True, None))
        audit = od.audit_opportunity_consumed_ledger(
            ledger, fit_cutoff=CUTOFF)
        self.assertTrue(audit["valid"])
        self.assertFalse(audit["claimsRealAuthority"])
        self.assertEqual(audit["derivedEvidenceKind"], "synthetic_fixture")

        # A stale correction with no earlier resolution stays rejected.
        late_only = od.resolve_opportunity_stat_evidence(
            late_out, "ast", cutoff=CUTOFF, allow_fixture=True)
        self.assertFalse(late_only["eligible"])
        self.assertEqual(late_only["reason"],
                         "verified_opportunity_after_fit_cutoff")

        # Authority-claiming rows require retained evidence verification.
        base_payload, _manifest = _load_artifact_json(
            self._copy(self.fold_artifact, "authority-base"))
        real_entries = []
        for original in base_payload["opportunityLedger"]["entries"]:
            entry = copy.deepcopy(original)
            entry.update({
                "evidenceKind": "real",
                "fixtureMarked": False,
                "sourceId": "nba_stats_tracking",
                "sourceRevisionId": "tracking:" + str(
                    entry["sourceRevisionId"]),
                "sourceVerified": True,
                "opportunityAuthority": True,
                "verification": {
                    "sourceVerifierProvided": True,
                    "verified": True,
                    "reason": None,
                    "result": {"verificationId": "d22-test-only-seam"},
                },
            })
            real_entries.append(_rehash_entry(entry))
        authority_ledger = od.build_opportunity_consumed_ledger(
            real_entries, fit_cutoff=base_payload["opportunityLedger"][
                "fitCutoff"],
            rejection_reasons=base_payload["opportunityLedger"].get(
                "rejectionReasonsByStat"))
        audit = od.audit_opportunity_consumed_ledger(
            authority_ledger, fit_cutoff=self.fold_cutoff)
        self.assertTrue(audit["valid"])
        self.assertTrue(audit["claimsRealAuthority"])
        self.assertFalse(audit["authorityVerified"])
        self.assertTrue(audit["authorityWithheld"])
        self.assertEqual(
            audit["authorityReason"],
            "opportunity_ledger_authority_requires_retained_evidence")
        self.assertEqual(
            od.validate_ledger_binding(
                authority_ledger, fit_cutoff=self.fold_cutoff),
            (False,
             "opportunity_ledger_authority_requires_retained_evidence"))

        def verifying(raw):
            return {
                "verified": True,
                "sourceId": raw["sourceId"],
                "sourceRevisionId": raw["sourceRevisionId"],
                "sourceRecordSha256": raw["sourceRecordSha256"],
                "contentSha256": raw["contentSha256"],
                "stat": raw["stat"],
                "denominator": raw["denominator"],
                "unit": raw["unit"],
                "value": raw["value"],
                "observedAt": raw["observedAt"],
                "outcomeId": raw["outcomeId"],
                "labelRevisionKnownFrom": raw["labelRevisionKnownFrom"],
                "labelRevisionSha256": raw["labelRevisionSha256"],
                "fitCutoff": raw["fitCutoff"],
                "realizedEventCount": raw["realizedEventCount"],
            }

        self.assertEqual(
            od.validate_ledger_binding(
                authority_ledger, fit_cutoff=self.fold_cutoff,
                source_verifier=verifying),
            (True, None))
        mismatch = lambda raw: {"verified": True,
                                "sourceId": "other_provider"}
        self.assertEqual(
            od.validate_ledger_binding(
                authority_ledger, fit_cutoff=self.fold_cutoff,
                source_verifier=mismatch),
            (False, "opportunity_source_verifier_binding_mismatch"))
        refuse = lambda raw: {"verified": False}
        self.assertEqual(
            od.validate_ledger_binding(
                authority_ledger, fit_cutoff=self.fold_cutoff,
                source_verifier=refuse),
            (False, "opportunity_source_unverified"))

        def raises(raw):
            raise RuntimeError("retained source unavailable")

        self.assertEqual(
            od.validate_ledger_binding(
                authority_ledger, fit_cutoff=self.fold_cutoff,
                source_verifier=raises),
            (False, "opportunity_source_verifier_error"))

    def test_loader_rejects_unverified_authority_and_accepts_retained_verifier(self):
        # Engineering-only real-shaped fold fixture: exercises the loader
        # authority path without claiming real evidence or activation.
        fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8, include_opportunity=True)
        modified_outcomes = copy.deepcopy(fixture["outcomes"])
        for outcome in modified_outcomes.values():
            record = outcome.get("opportunityEvidence")
            if not isinstance(record, dict):
                continue
            record.update({
                "evidenceKind": "real", "syntheticOnly": False,
                "notRealEvidence": False, "fixtureOnly": False,
                "diagnosticOnly": False, "contractFixtureOnly": False,
                "sourceId": "nba_stats_tracking",
                "sourceRevisionId": "tracking:" + record[
                    "sourceRevisionId"].split(":")[-1],
            })
            canonical_values = {}
            for stat in ("ast", "oreb", "dreb", "stl", "blk"):
                key = od.DENOMINATOR_CONTRACTS[stat][
                    "canonicalDenominatorKey"]
                if key in record["values"]:
                    canonical_values[key] = record["values"][key]
            record["sourceRecordSha256"] = od.canonical_sha256({
                "sourceId": record["sourceId"],
                "sourceRevisionId": record["sourceRevisionId"],
                "gameId": record["gameId"],
                "playerId": record["playerId"],
                "targetDate": record["targetDate"],
                "teamId": record.get("teamId"),
                "opponentTeamId": record.get("opponentTeamId"),
                "values": {key: od._canonical_number(value)
                           for key, value in canonical_values.items()},
            })
            record["contentSha256"] = od.compute_content_sha256(
                record, canonical_values=canonical_values,
                observed_at_iso=record["observedAt"])

        def verifier(binding):
            return {
                "verified": True,
                "sourceId": binding["sourceId"],
                "sourceRevisionId": binding["sourceRevisionId"],
                "sourceRecordSha256": binding["sourceRecordSha256"],
                "contentSha256": binding["contentSha256"],
                "verificationId": "d22-test-only-retained-seam",
            }

        modified = dict(fixture)
        modified["outcomes"] = _real_shaped_outcome_copy(
            modified_outcomes, keep_opportunity=True)
        modified["exposureFixtures"] = _real_shaped_exposures_copy(
            fixture["exposureFixtures"])
        modified["cases"] = [
            dict(case, featureRowDigest=mo._c19b_case_feature_row_digest(case))
            for case in fixture["cases"]]
        model, _fold = fit_fold_for_tests(
            modified, 1, opportunity_min_rows=4,
            extra_kwargs={
                "opportunity_source_verifier": verifier,
                "synthetic_only": False,
                "source_verifier": lambda binding, context=None: {
                    "verified": True, "sourceId": "nba_stats_tracking"},
            })
        self.assertTrue(model.opportunity_authority)
        tmp = tempfile.TemporaryDirectory(prefix="d22-authority-")
        self.addCleanup(tmp.cleanup)
        artifact = Path(tmp.name) / "fold_1"
        model.save_artifact(artifact)
        payload, manifest = _load_artifact_json(artifact)
        # Strip the synthetic exposition token so the engineering fixture has
        # no diagnostic marker that would otherwise fail the shared artifact
        # fixture-marker guard before reaching the D22 ledger authority check.
        payload_text = json.dumps(
            payload, ensure_ascii=False, sort_keys=True,
            separators=(",", ":")).replace(
                "shared_exposure_fixture",
                "shared_sampled_minutes_exposure")
        (artifact / "payload.json").write_text(payload_text, encoding="utf-8")
        manifest["files"]["payload.json"] = hashlib.sha256(
            (artifact / "payload.json").read_bytes()).hexdigest()
        unsigned = {key: value for key, value in manifest.items()
                    if key != "manifestSha256"}
        manifest["manifestSha256"] = mo.canonical_sha256(unsigned)
        (artifact / "artifact_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True,
                       indent=2) + "\n", encoding="utf-8")

        # Without retained verification the loader downgrades to diagnostic
        # and withholds the opportunity head in favor of per-minute fallback.
        loaded, _manifest = mo.load_fold_artifact(artifact)
        self.assertFalse(loaded.opportunity_authority)
        self.assertTrue(loaded.opportunity_authority_claimed)
        self.assertFalse(loaded.opportunity_authority_verified)
        self.assertEqual(
            loaded.opportunity_authority_reason,
            "opportunity_ledger_authority_requires_retained_evidence")
        self.assertEqual(loaded.opportunity_evidence_kind,
                         "unverified_real_claim")
        self.assertFalse(loaded.opportunity_metadata["ast"]["available"])
        self.assertIn(
            "requires_retained_evidence",
            loaded.opportunity_metadata["ast"]["reason"])
        case = next(c for c in modified["cases"]
                    if "2026-01-01" <= c["targetDate"] <= "2026-01-28")
        exposure = modified["exposureFixtures"][case["caseId"]]
        out = loaded.predict_counts(
            case, exposure, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertFalse(out["metadata"]["opportunityAuthority"])
        self.assertTrue(out["metadata"]["opportunityAuthorityClaimed"])
        self.assertFalse(out["metadata"]["opportunityAuthorityVerified"])
        self.assertFalse(
            out["metadata"]["perStat"]["ast"]["opportunityUsed"])
        self.assertIn(
            "requires_retained_evidence",
            out["metadata"]["perStat"]["ast"]["opportunityFallbackReason"])

        # Strict loading without retained evidence fails closed.
        with self.assertRaises(mr.ConsumerEvidenceError) as ctx:
            mo.load_fold_artifact(artifact, require_authoritative=True)
        self.assertEqual(ctx.exception.reason,
                         "opportunity_authority_unverified")

        # Supplying the independent retained-evidence verifier restores the
        # verified authority state.
        verified, _manifest = mo.load_fold_artifact(
            artifact, opportunity_evidence_verifier=verifier)
        self.assertTrue(verified.opportunity_authority)
        self.assertTrue(verified.opportunity_authority_claimed)
        self.assertTrue(verified.opportunity_authority_verified)
        self.assertIsNone(verified.opportunity_authority_reason)
        self.assertEqual(verified.opportunity_evidence_kind, "verified_real")
        self.assertTrue(verified.opportunity_metadata["ast"]["available"])


if __name__ == "__main__":
    unittest.main()
