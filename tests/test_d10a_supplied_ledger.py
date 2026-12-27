"""D10a regression tests: independently verify supplied lead-fit ledgers.

All fixtures and databases are synthetic/contract-only local fixtures.  The
positive fixture uses a local retained-fixture verifier to exercise the code
path; it is not real evidence, does not confer holdout/release authority, and
never activates a candidate or touches the main database.
"""
from __future__ import annotations

import copy
import unittest
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from . import lead_calibration as lc
from . import lead_fit_evidence as evidence
from . import model
from .calibration import pit
from .model import scoring_version
from .test_lead_calibration import _structural_release_ledger
from .test_lead_fit_evidence_c13 import (
    FIT_CUTOFF as C13_FIT_CUTOFF, finalize_case, genuine_case,
)
from .test_lead_release_selection import audit_fixture, matching_fit_cases


WEIGHTS = {"pts": 1.0}
SCORING = scoring_version(WEIGHTS)
MODEL = "d10a-lead-model"
LEAGUE = "1"
ROSTER = "7"
FIT_CUTOFF = "2026-11-10T12:00:00+00:00"
AVAILABLE = "2026-11-11T00:00:00+00:00"
LEADS = {"nearTip": 24.0, "twoToFourDays": 72.0, "fivePlusDays": 168.0}


def _retained_source_verifier(binding):
    return {"verified": True, "reason": "local retained source verified",
            "errors": []}


def fixture_cases(count=48):
    cases = []
    for bucket, lead in LEADS.items():
        for index in range(count):
            day = date(2026, 11, 1) + timedelta(days=index % 6)
            tipoff = datetime.combine(day, time(23), tzinfo=timezone.utc)
            issued = tipoff - timedelta(hours=lead)
            draws = [float(10 + (index % 7) * 2 + offset)
                     for offset in (-4, -2, 0, 2, 4, 6, 8, 10)]
            case = genuine_case(
                player=f"p{index}", game=f"g{index}",
                target_date=day.isoformat(), issued_at=issued.isoformat(),
                tipoff=tipoff.isoformat(),
                outcome_known_at=(tipoff + timedelta(hours=2)).isoformat(),
                completion_known_from=(tipoff + timedelta(hours=3)).isoformat(),
                schedule_known_from=(tipoff + timedelta(hours=1)).isoformat(),
                draws=draws, points=float(10 + (index % 7) * 2),
                week=1 + (index % 6), model_version=MODEL, scoring=SCORING,
                weights=WEIGHTS)
            case["provenance"] = {
                "source": "local_retained_ledger_store",
                "sourceManifestSha256": "a" * 64,
            }
            case["source"] = "local_retained_ledger_store"
            finalize_case(case)
            cases.append(case)
    return cases


def build_fixture():
    cases = fixture_cases()
    ledger = lc.ledger_from_cases(
        cases, model_version=MODEL, scoring_version=SCORING,
        fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE,
        scoring_weights=WEIGHTS, league=LEAGUE, diagnostic_mode=False,
        validation_mode="production",
        source_verifier=_retained_source_verifier)
    return cases, ledger


def resolver(cases, *, source_id="local-retained-ledger-store",
             method="retained_local_ledger"):
    def verify(binding):
        return {
            "verified": True,
            "resolvedCases": copy.deepcopy(cases),
            "sourceId": source_id,
            "method": method,
        }
    return verify


def fit_kwargs(**overrides):
    kwargs = {
        "model_version": MODEL,
        "scoring_version": SCORING,
        "fit_cutoff": FIT_CUTOFF,
        "available_at": AVAILABLE,
        "scoring_weights": WEIGHTS,
        "league": LEAGUE,
    }
    kwargs.update(overrides)
    return kwargs


class VerifiedSuppliedLedgerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, cls.ledger = build_fixture()
        assert cls.ledger["authoritativeEligible"] is True
        assert cls.ledger["counts"]["authoritativeEligibleRows"] == 144

    def _fit(self, ledger=None, *, cases=None, verifier=None, **kwargs):
        return lc.fit_lead_artifact(
            self.cases if cases is None else cases,
            ledger=self.ledger if ledger is None else ledger,
            ledger_verifier=(resolver(self.cases) if verifier is None
                             else verifier),
            source_verifier=_retained_source_verifier,
            **fit_kwargs(**kwargs))

    def test_positive_independently_verified_local_fixture_and_identity(self):
        artifact = self._fit(active=True)
        self.assertEqual(artifact["fitStatus"], lc.FIT_STATUS_AUTHORITATIVE)
        self.assertTrue(artifact["authoritativeEligible"])
        self.assertTrue(artifact["productionEligible"])
        self.assertFalse(artifact["diagnosticOnly"])
        self.assertFalse(artifact["structuralValidationOnly"])
        self.assertFalse(artifact["activationAllowed"])
        self.assertTrue(artifact["releaseRequired"])
        self.assertEqual(artifact["support"]["usableRows"], 144)
        self.assertEqual(artifact["support"]["uniqueOutcomes"], 48)
        for key in LEADS:
            self.assertTrue(artifact["buckets"][key]["supported"], key)
            self.assertTrue(artifact["buckets"][key]["authoritativeSupported"])
        identity = artifact["validatedLedgerIdentity"]
        self.assertEqual(identity["identityVersion"],
                         evidence.VALIDATED_LEDGER_IDENTITY_VERSION)
        self.assertIs(identity["verification"]["verified"], True)
        self.assertEqual(identity["ledgerHash"], self.ledger["ledgerHash"])
        self.assertEqual(identity["ledgerHash"],
                         artifact["fitManifest"]["ledgerHash"])
        self.assertEqual(
            identity["membershipDigest"],
            evidence.digest(self.ledger["membership"]))
        self.assertEqual(
            artifact["fitManifest"]["validatedLedgerIdentityHash"],
            identity["identityHash"])
        self.assertEqual(
            artifact["cacheKeyComponents"]["validatedLedgerIdentityHash"],
            identity["identityHash"])
        for key in ("holdoutAuthority", "holdoutVerified",
                    "activationAllowed"):
            self.assertIs(identity[key], False, key)
        self.assertTrue(identity["releaseRequired"])
        self.assertIs(identity["verification"]["holdoutAuthority"], False)
        self.assertIs(identity["verification"]["holdoutVerified"], False)
        self.assertIs(identity["verification"]["releaseRequired"], True)
        self.assertIs(identity["verification"]["activationAllowed"], False)
        verification = artifact["suppliedLedgerVerification"]
        self.assertIs(verification["verified"], True)
        self.assertEqual(verification["sourceId"],
                         "local-retained-ledger-store")
        for key in ("membershipRecomputed", "pitRecomputed",
                    "appearanceTimingVerified", "forecastHashesVerified",
                    "scoringVerified", "cutoffAndScopeVerified",
                    "sourceDispositionRecomputed",
                    "resolvedInputsFromSource"):
            self.assertIs(verification[key], True, key)
        validation = lc.validate_artifact(
            artifact, model_version=MODEL, scoring_version=SCORING)
        self.assertTrue(validation["valid"], validation)
        self.assertTrue(validation["authoritativeEligible"])
        # Deterministic repeat fit produces the same version/identity.
        repeat = self._fit(active=True)
        self.assertEqual(repeat["calibrationVersion"],
                         artifact["calibrationVersion"])
        self.assertEqual(repeat["validatedLedgerIdentity"]["identityHash"],
                         identity["identityHash"])
        # No holdout/release authority is conferred: production selection
        # requires an explicit reviewer release proof and applies nothing.
        selection = lc.select_calibration(
            artifact, lead_hours_value=24.0,
            pooled_cdf=artifact["pooledCdf"], model_version=MODEL,
            scoring_version=SCORING, issued_at="2026-11-11T00:00:00Z",
            target_date="2026-11-12")
        self.assertFalse(selection["metadata"]["candidateApplied"])
        self.assertEqual(selection["metadata"]["fallbackReason"],
                         lc.FALLBACK_RELEASE_REQUIRED)
        self.assertEqual(selection["cdf"], artifact["pooledCdf"])

    def test_structural_prebuilt_ledger_without_retained_source_is_non_deployable(self):
        # Reproduce the reported C14 structural fixture path through public fit.
        fixture = audit_fixture()
        cases = matching_fit_cases(fixture)
        structural = _structural_release_ledger(
            cases, model_version=model.VERSION,
            scoring_version=fixture["scoreVersion"],
            fit_cutoff="2026-11-30", available_at="2026-12-01T00:00:00Z")
        artifact = lc.fit_lead_artifact(
            cases, ledger=structural, model_version=model.VERSION,
            scoring_version=fixture["scoreVersion"],
            fit_cutoff="2026-11-30", available_at="2026-12-01T00:00:00Z",
            active=True)
        self.assertFalse(artifact["authoritativeEligible"])
        self.assertFalse(artifact["productionEligible"])
        self.assertTrue(artifact["diagnosticOnly"])
        self.assertTrue(artifact["structuralValidationOnly"])
        self.assertFalse(artifact["activationAllowed"])
        self.assertTrue(artifact["pending"])
        self.assertEqual(artifact["fitStatus"], lc.FIT_STATUS_PENDING)
        self.assertEqual(artifact["support"]["usableRows"], 0)
        self.assertFalse(artifact["buckets"]["nearTip"]["supported"])
        self.assertNotIn("validatedLedgerIdentity", artifact)
        self.assertIs(artifact["suppliedLedgerVerification"]["verified"], False)
        self.assertTrue(artifact["blockers"])
        self.assertFalse(lc.validate_artifact(artifact)["authoritativeEligible"])

    def test_fit_ledger_copy_without_retained_source_is_non_deployable(self):
        artifact = lc.fit_lead_artifact(
            self.cases, ledger=copy.deepcopy(self.ledger),
            source_verifier=_retained_source_verifier, active=True,
            **fit_kwargs())
        self.assertFalse(artifact["authoritativeEligible"])
        self.assertFalse(artifact["productionEligible"])
        self.assertTrue(artifact["diagnosticOnly"])
        self.assertTrue(artifact["structuralValidationOnly"])
        self.assertFalse(artifact["activationAllowed"])
        self.assertEqual(artifact["support"]["usableRows"], 0)
        self.assertNotIn("validatedLedgerIdentity", artifact)
        verification = artifact["suppliedLedgerVerification"]
        self.assertIs(verification["verified"], False)
        self.assertIn("suppliedLedgerIndependentVerificationRequired",
                      verification["reasons"])
        self.assertIn("suppliedLedgerIndependentVerificationRequired",
                      artifact["blockers"])

    def test_verifier_refusal_exception_and_missing_resolved_inputs(self):
        refused = lc.fit_lead_artifact(
            self.cases, ledger=self.ledger,
            ledger_verifier=lambda binding: {
                "verified": False, "errors": ["source_mismatch"]},
            source_verifier=_retained_source_verifier, active=True,
            **fit_kwargs())
        self.assertFalse(refused["authoritativeEligible"])
        self.assertIn("suppliedLedgerVerifierRefused",
                      refused["suppliedLedgerVerification"]["reasons"])
        self.assertIn("source_mismatch",
                      refused["suppliedLedgerVerification"]["reasons"])

        def boom(binding):
            raise RuntimeError("retained store unavailable")

        errored = lc.fit_lead_artifact(
            self.cases, ledger=self.ledger, ledger_verifier=boom,
            source_verifier=_retained_source_verifier, active=True,
            **fit_kwargs())
        self.assertFalse(errored["authoritativeEligible"])
        self.assertIn("suppliedLedgerVerifierError",
                      errored["suppliedLedgerVerification"]["reasons"])

        empty = lc.fit_lead_artifact(
            self.cases, ledger=self.ledger,
            ledger_verifier=lambda binding: {"verified": True,
                                             "resolvedCases": []},
            source_verifier=_retained_source_verifier, active=True,
            **fit_kwargs())
        self.assertFalse(empty["authoritativeEligible"])
        self.assertIn("suppliedLedgerResolvedInputsMissing",
                      empty["suppliedLedgerVerification"]["reasons"])

    def test_altered_pit_and_draws_are_rejected(self):
        altered_pit = copy.deepcopy(self.ledger)
        altered_pit["authoritativeEntries"][0]["pit"] += 0.1
        artifact = self._fit(ledger=altered_pit, active=True)
        self.assertFalse(artifact["authoritativeEligible"])
        self.assertTrue(artifact["diagnosticOnly"])
        self.assertEqual(artifact["support"]["usableRows"], 0)
        self.assertIn("suppliedLedgerPitMismatch",
                      artifact["suppliedLedgerVerification"]["reasons"])
        self.assertIn("suppliedLedgerEntryHashMismatch",
                      artifact["suppliedLedgerVerification"]["reasons"])

        # Mutate draws and recompute all content hashes so only independent
        # source comparison can detect the altered consumed member.
        altered_draws = copy.deepcopy(self.ledger)
        for key in ("authoritativeEntries", "diagnosticEntries"):
            for entry in altered_draws[key]:
                if entry.get("caseId") == altered_draws["authoritativeEntries"][0]["caseId"]:
                    entry["draws"] = list(entry["draws"])
                    entry["draws"][0] += 5.0
                    entry["distributionHash"] = evidence.distribution_hash(entry["draws"])
                    entry["distributionHashComputed"] = entry["distributionHash"]
                    entry["forecastRevisionHash"] = evidence.forecast_revision_hash({
                        "league": entry.get("league"), "roster": entry.get("roster"),
                        "player": entry.get("player"), "game": entry.get("game"),
                        "targetDate": entry.get("targetDate"),
                        "issuedAt": entry.get("issuedAt"),
                        "tipoff": entry.get("tipoff"),
                        "modelVersion": entry.get("modelVersion"),
                        "scoringVersion": entry.get("scoringVersion"),
                        "scoringWeights": entry["scorePolicy"]["scoringWeights"],
                        "forecastRevisionId": entry.get("forecastRevisionId"),
                        "forecastBasis": entry.get("forecastBasis"),
                        "distributionHash": entry["distributionHash"],
                        "sampleCount": entry.get("sampleCount"),
                    })
                    jitter = entry.get("pitJitter")
                    entry["pit"] = float(pit(
                        sorted(entry["draws"]), float(entry["actual"]), float(jitter)))
                    entry["entryHash"] = evidence._entry_hash(entry)
        for entry in altered_draws["entries"]:
            if entry.get("caseId") == altered_draws["authoritativeEntries"][0]["caseId"]:
                entry["distributionHash"] = altered_draws["authoritativeEntries"][0]["distributionHash"]
                entry["forecastRevisionHash"] = altered_draws["authoritativeEntries"][0]["forecastRevisionHash"]
                entry["entryHash"] = altered_draws["authoritativeEntries"][0]["entryHash"]
        # Recompute membership/ledgerHash from tampered entry hashes.
        membership = altered_draws["membership"]
        membership["entryHashes"] = sorted(
            entry["entryHash"] for entry in altered_draws["entries"])
        hashes = {entry["caseId"]: entry["entryHash"]
                  for entry in altered_draws["entries"]}
        membership["authoritativeEntryHashes"] = sorted(
            hashes[entry["caseId"]]
            for entry in altered_draws["authoritativeEntries"])
        altered_draws["ledgerHash"] = evidence.digest({
            "ledgerVersion": altered_draws["ledgerVersion"],
            "modelVersion": altered_draws["modelVersion"],
            "scoringVersion": altered_draws["scoringVersion"],
            "fitCutoff": altered_draws["fitCutoff"],
            "availableAt": altered_draws["availableAt"],
            "entryHashes": membership["entryHashes"],
            "authoritativeEntryHashes": membership["authoritativeEntryHashes"],
        })
        artifact = self._fit(ledger=altered_draws, active=True)
        self.assertFalse(artifact["authoritativeEligible"])
        self.assertTrue(artifact["diagnosticOnly"])
        self.assertEqual(artifact["support"]["usableRows"], 0)
        reasons = artifact["suppliedLedgerVerification"]["reasons"]
        self.assertTrue(
            {"suppliedLedgerConsumedMembersMismatch",
             "suppliedLedgerLedgerHashMismatch",
             "suppliedLedgerMembershipMismatch",
             "suppliedLedgerDistributionHashMismatch"}
            & set(reasons), reasons)

    def test_model_scope_and_cutoff_mismatches_are_rejected(self):
        for label, override in (
                ("model", {"model_version": "other-model"}),
                ("scoring", {"scoring_version": "other-scoring"}),
                ("cutoff", {"fit_cutoff": "2026-11-09T12:00:00+00:00"}),
                ("available", {"available_at": "2026-11-12T00:00:00+00:00"})):
            with self.subTest(label):
                with self.assertRaises(ValueError):
                    lc.fit_lead_artifact(
                        self.cases, ledger=self.ledger,
                        ledger_verifier=resolver(self.cases),
                        source_verifier=_retained_source_verifier,
                        **fit_kwargs(**override))
        # Verifier resolving inputs for another scope/cutoff fails closed.
        for label, cases in (
                ("model", [{**case, "modelVersion": "other-model"}
                           for case in self.cases]),
                ("scoring", [{**case, "scoringVersion": "other-scoring"}
                             for case in self.cases]),
                ("cutoff", [{**case, "outcomeKnownAt": "2026-11-10T13:00:00+00:00",
                             "labelAvailableAt": "2026-11-10T13:00:00+00:00"}
                            for case in self.cases])):
            with self.subTest("resolved_" + label):
                artifact = lc.fit_lead_artifact(
                    self.cases, ledger=self.ledger,
                    ledger_verifier=resolver(cases),
                    source_verifier=_retained_source_verifier, active=True,
                    **fit_kwargs())
                self.assertFalse(artifact["authoritativeEligible"])
                self.assertTrue(artifact["diagnosticOnly"])
                self.assertEqual(artifact["support"]["usableRows"], 0)
        # Entry-level league/scope tampering fails closed.
        bad_scope = copy.deepcopy(self.ledger)
        for entry in bad_scope["authoritativeEntries"] + bad_scope["entries"]:
            entry["league"] = "999"
            entry["outcomeKey"] = evidence.canonical_outcome_key(
                "999", entry.get("player"), entry.get("game"),
                entry.get("scoringVersion"), entry.get("modelVersion"))
        artifact = self._fit(ledger=bad_scope, active=True)
        self.assertFalse(artifact["authoritativeEligible"])
        self.assertIn("suppliedLedgerScopeMismatch",
                      artifact["suppliedLedgerVerification"]["reasons"])

    def test_source_disposition_recomputed_and_fixture_markers_rejected(self):
        # External source verifier refusal fails the recomputed disposition.
        artifact = lc.fit_lead_artifact(
            self.cases, ledger=self.ledger,
            ledger_verifier=resolver(self.cases),
            source_verifier=lambda binding: {
                "verified": False, "errors": ["untrusted_source"]},
            active=True, **fit_kwargs())
        self.assertFalse(artifact["authoritativeEligible"])
        self.assertTrue(artifact["diagnosticOnly"])
        verification = artifact["suppliedLedgerVerification"]
        self.assertFalse(verification["verified"])
        self.assertTrue(
            {"suppliedLedgerResolvedSourceNotAuthoritative"}
            <= set(verification["reasons"])
            or "independently_verified_source_identity_required"
            in verification["reasons"], verification["reasons"])
        # Resolved fixture-marked rows never qualify even with positive verifier.
        marked = copy.deepcopy(self.cases)
        for case in marked:
            case["syntheticOnly"] = True
        artifact = lc.fit_lead_artifact(
            self.cases, ledger=self.ledger,
            ledger_verifier=resolver(marked),
            source_verifier=_retained_source_verifier, active=True,
            **fit_kwargs())
        self.assertFalse(artifact["authoritativeEligible"])
        self.assertTrue(artifact["diagnosticOnly"])
        self.assertNotIn("validatedLedgerIdentity", artifact)

    def test_diagnostic_structural_mode_preserves_inactive_arithmetic(self):
        fixture = audit_fixture()
        cases = matching_fit_cases(fixture)
        structural = _structural_release_ledger(
            cases, model_version=model.VERSION,
            scoring_version=fixture["scoreVersion"],
            fit_cutoff="2026-11-30", available_at="2026-12-01T00:00:00Z")
        artifact = lc.fit_lead_artifact(
            cases, ledger=structural, model_version=model.VERSION,
            scoring_version=fixture["scoreVersion"],
            fit_cutoff="2026-11-30", available_at="2026-12-01T00:00:00Z",
            active=True, diagnostic_mode=True,
            validation_mode="contract_fixture")
        self.assertFalse(artifact["authoritativeEligible"])
        self.assertFalse(artifact["productionEligible"])
        self.assertTrue(artifact["diagnosticOnly"])
        self.assertTrue(artifact["structuralValidationOnly"])
        self.assertFalse(artifact["activationAllowed"])
        self.assertEqual(artifact["fitStatus"], lc.FIT_STATUS_DIAGNOSTIC)
        self.assertGreater(artifact["support"]["usableRows"], 0)
        self.assertTrue(artifact["buckets"]["nearTip"]["supported"])
        self.assertNotIn("validatedLedgerIdentity", artifact)
        self.assertIs(
            artifact["suppliedLedgerVerification"]["verified"], False)

    def test_tampered_validated_identity_is_rejected_by_artifact_validation(self):
        artifact = self._fit(active=True)
        self.assertTrue(lc.validate_artifact(artifact)["valid"])
        tampered = copy.deepcopy(artifact)
        tampered["validatedLedgerIdentity"]["holdoutAuthority"] = True
        # Recompute calibrationVersion so metadata validation must catch it.
        identity = {key: value for key, value in tampered.items()
                    if key != "calibrationVersion"}
        tampered["calibrationVersion"] = (
            f"{lc.VERSION_PREFIX}:{lc._digest(identity)[:16]}")
        self.assertFalse(lc.validate_artifact(tampered)["valid"])
        tampered2 = copy.deepcopy(artifact)
        tampered2["validatedLedgerIdentity"]["ledgerHash"] = "0" * 64
        identity2 = {key: value for key, value in tampered2.items()
                     if key != "calibrationVersion"}
        tampered2["calibrationVersion"] = (
            f"{lc.VERSION_PREFIX}:{lc._digest(identity2)[:16]}")
        self.assertFalse(lc.validate_artifact(tampered2)["valid"])
        tampered3 = copy.deepcopy(artifact)
        tampered3["suppliedLedgerVerification"]["verified"] = False
        identity3 = {key: value for key, value in tampered3.items()
                     if key != "calibrationVersion"}
        tampered3["calibrationVersion"] = (
            f"{lc.VERSION_PREFIX}:{lc._digest(identity3)[:16]}")
        self.assertFalse(lc.validate_artifact(tampered3)["valid"])

    def test_store_load_and_public_components_keep_identity_without_release(self):
        artifact = self._fit(active=True)
        from .service import connect
        with TemporaryDirectory(prefix="d10a-test-") as tmp:
            db = connect(Path(tmp) / "artifact.db")
            try:
                result = lc.store_artifact(db, artifact)
                self.assertFalse(result["liveSelectionUpdated"])
                loaded = lc.load_latest_artifact(db, SCORING, MODEL)
                self.assertEqual(loaded["calibrationVersion"],
                                 artifact["calibrationVersion"])
                self.assertEqual(loaded["validatedLedgerIdentity"],
                                 artifact["validatedLedgerIdentity"])
                self.assertTrue(lc.validate_artifact(loaded)["valid"])
                self.assertIsNone(lc.load_artifact(
                    db, SCORING, MODEL, origin="2026-11-11T01:00:00Z"))
                summary = lc.public_artifact_summary(
                    loaded, origin="2026-11-11T01:00:00Z",
                    model_version=MODEL, scoring_version=SCORING)
                self.assertEqual(summary["fallbackReason"],
                                 lc.FALLBACK_RELEASE_REQUIRED)
                self.assertFalse(summary["active"])
            finally:
                db.close()

    def test_build_lead_fit_cases_from_db_export_exists(self):
        self.assertTrue(callable(lc.build_lead_fit_cases_from_db))
        self.assertTrue(callable(evidence.build_lead_fit_cases_from_db))
        self.assertTrue(callable(lc.verify_supplied_ledger))
        self.assertTrue(callable(evidence.verify_supplied_ledger))
        self.assertEqual(C13_FIT_CUTOFF, FIT_CUTOFF)


if __name__ == "__main__":
    unittest.main()
