"""D10b regression tests: reproducible lead release evidence and load check.

All databases, saved distributions, finals and resolver fixtures are synthetic
contract fixtures in temporary SQLite databases in the system temporary directory.  They
establish code behavior only; no real evidence, candidate activation or main
database write is claimed or performed.
"""
from __future__ import annotations

import copy
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import lead_calibration as lc
from . import lead_fit_evidence as evidence
from . import lead_release_evidence as lre
from . import model, service
from .service import connect, pack
from .test_lead_calibration import (
    RELEASE_RESOLVER_ID, build_release_holdout_cases, fit_cases_for,
    fit_valid_artifact, release_evidence_for, tempdir,
    _reconstructed_fit_ledger_identity,
)
from .test_replay_origin import make_row


SCORING_WEIGHTS = {"pts": 1.0}
SCORING = model.scoring_version(SCORING_WEIGHTS)
WRONG_SCORING = model.scoring_version({"pts": 2.0})


def structural_artifact(*, shrinkage=None, timings=None, buckets=None,
                        scoring=SCORING):
    cases = fit_cases_for(
        48, buckets=buckets or ("nearTip", "twoToFourDays", "fivePlusDays"),
        timings=timings)
    cases = [{**case, "modelVersion": model.VERSION,
              "scoringVersion": scoring} for case in cases]
    kwargs = {"shrinkage": shrinkage} if shrinkage is not None else {}
    artifact = fit_valid_artifact(
        cases=cases, model_version=model.VERSION,
        scoring_version=scoring, active=False,
        timings=timings, **kwargs)
    return artifact, cases


def audit_rows_fixture():
    weights = {"pts": 1.0}
    rows = [make_row(f"2026-11-{index + 1:02d}", game=f"g{index}",
                     player="p1") for index in range(10)]
    return rows, weights, model.scoring_version(weights)


def _d10a_validated_identity(artifact, cases, *, ledger_verifier_id="independent_ledger_verifier"):
    """D10a exported ``validatedLedgerIdentity`` reconstructed from the ledger.

    Production seals the identity over the independently retained fit-ledger
    envelope (membership, counts, scoring policy and verification
    disposition); a hand-shaped identity with placeholder membership does not
    satisfy artifact validation.  Rebuild the real envelope and seal it.
    """
    identity = _reconstructed_fit_ledger_identity(artifact)
    if identity is None:
        raise AssertionError("fixture artifact has no retained fit identity")
    return copy.deepcopy(identity)


def _without_ledger_identity(artifact):
    """Return a pre-D10a-shaped artifact without an embedded validated identity."""
    stripped = copy.deepcopy(artifact)
    stripped.pop("validatedLedgerIdentity", None)
    stripped.pop("suppliedLedgerVerification", None)
    fit_manifest = stripped.get("fitManifest")
    if isinstance(fit_manifest, dict):
        fit_manifest.pop("validatedLedgerIdentityHash", None)
        cache = fit_manifest.get("cacheKeyComponents")
        if isinstance(cache, dict):
            cache.pop("validatedLedgerIdentityHash", None)
    identity_view = {key: value for key, value in stripped.items()
                     if key != "calibrationVersion"}
    stripped["calibrationVersion"] = (
        f"{lc.VERSION_PREFIX}:{lc._digest(identity_view)[:16]}")
    return stripped


def _reseal_identity(identity):
    resealed = copy.deepcopy(identity)
    resealed.pop("identityHash", None)
    resealed["identityHash"] = evidence.digest(resealed)
    return resealed


def _wrap_resolver(params, mutator):
    base = params["evidence_resolver"]

    def resolver(binding, context=None):
        result = copy.deepcopy(base(binding, context))
        mutator(result)
        return result

    return resolver


def _release(db, artifact, params):
    return lc.release_artifact(
        db, artifact["calibrationVersion"],
        scoring_version=str(artifact["scoringVersion"]),
        model_version=model.VERSION, **params)


class LeadReleaseEvidenceResolutionTest(unittest.TestCase):
    def test_unresolved_holdout_source_refused_and_live_reads_cannot_apply(self):
        artifact, cases = structural_artifact()
        params = release_evidence_for(artifact, cases)
        params["source_evidence"].update({
            "sourceId": "unresolved-source",
            "sourceManifestSha256": "f" * 64,
        })
        # Remove the independent resolver: claimed verified source and
        # favorable aggregate metrics alone must never release the pointer.
        params.pop("evidence_resolver")
        with tempdir() as tmp:
            db = connect(Path(tmp) / "unresolved.db")
            try:
                lc.store_artifact(db, artifact)
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact, params)
                self.assertIn("independent release evidence resolver required",
                              str(caught.exception))
                self.assertEqual(
                    lc.list_release_records(db, SCORING, model.VERSION), [])
                self.assertIsNone(lc.load_selection_pointer(
                    db, SCORING, model.VERSION))
                selection = lc.load_release_selection(
                    db, SCORING, model.VERSION,
                    origin="2026-12-17T00:00:00Z")
                self.assertFalse(selection["available"])
                self.assertEqual(selection["status"], "unavailable")
                self.assertIsNone(lc.load_artifact(
                    db, SCORING, model.VERSION,
                    origin="2026-12-17T00:00:00Z"))
                found, summary = service._lead_calibration_output(
                    db, SCORING, "2026-12-17T00:00:00Z", None)
                self.assertFalse(isinstance(found, dict)
                                 and found.get("_release") is not None)
                self.assertFalse(summary["active"])
                self.assertFalse(summary["releaseValid"])
                self.assertNotEqual(summary.get("selectionStatus"), "released")
                # A resolver that cannot resolve the promised holdout also
                # fails closed and leaves serving untouched.
                bad = dict(params)
                bad["evidence_resolver"] = lambda binding, context=None: {
                    "verified": False,
                    "reason": "holdout source unresolved",
                }
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact, bad)
                self.assertIn("did not verify resolved evidence",
                              str(caught.exception))
                self.assertEqual(
                    lc.list_release_records(db, SCORING, model.VERSION), [])
                selection = lc.load_release_selection(
                    db, SCORING, model.VERSION,
                    origin="2026-12-17T00:00:00Z")
                self.assertFalse(selection["available"])
            finally:
                db.close()

    def test_resolved_source_with_changed_holdout_cases_or_counts_rejected(self):
        artifact, cases = structural_artifact()
        params = release_evidence_for(artifact, cases)
        with tempdir() as tmp:
            db = connect(Path(tmp) / "changed.db")
            try:
                lc.store_artifact(db, artifact)
                # Changed holdout final/actual: recomputed metrics no longer
                # match the claimed frozen gate metrics.
                changed_cases = copy.deepcopy(params)

                def _change_final(result):
                    import numpy as np
                    from . import lead_fit_evidence as evidence
                    from .calibration import pit as calibration_pit
                    case = result["holdout"]["cases"][0]
                    case["actual"] = case["actual"] + 5.0
                    case["authoritativeFpts"] = case["actual"]
                    canonical = evidence.canonical_outcome_key(
                        "", case["player"], case["game"],
                        case["scoringVersion"], case["modelVersion"])
                    jitter = evidence.deterministic_jitter(
                        canonical,
                        evidence.parse_timestamp(
                            case["issuedAt"], "issuedAt").isoformat())
                    case["pit"] = float(calibration_pit(
                        np.sort(np.asarray(case["draws"], dtype=float)),
                        case["actual"], jitter))
                    case["pitJitter"] = jitter

                changed_cases["evidence_resolver"] = _wrap_resolver(
                    params, _change_final)
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact, changed_cases)
                self.assertIn("does not match recomputation",
                              str(caught.exception))
                # Changed holdout draws without updated distribution hash.
                changed_draws = copy.deepcopy(params)
                changed_draws["evidence_resolver"] = _wrap_resolver(
                    params,
                    lambda result: result["holdout"]["cases"][0]["draws"]
                    .__setitem__(0, result["holdout"]["cases"][0]["draws"][0] + 1.0))
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact, changed_draws)
                self.assertIn("distribution hash mismatch",
                              str(caught.exception))
                # Changed holdout case count while claims remain original.
                changed_counts = copy.deepcopy(params)
                changed_counts["evidence_resolver"] = _wrap_resolver(
                    params,
                    lambda result: result["holdout"]["cases"].pop())
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact, changed_counts)
                self.assertIn("holdoutCases", str(caught.exception))
                # Claimed counts inflated despite resolved cases unchanged.
                inflated_counts = copy.deepcopy(params)
                inflated_counts["holdout_gate"]["provenance"][
                    "holdoutCases"] += 1
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact, inflated_counts)
                self.assertIn("holdoutCases", str(caught.exception))
                self.assertEqual(
                    lc.list_release_records(db, SCORING, model.VERSION), [])
            finally:
                db.close()

    def test_changed_candidate_artifact_wrong_scoring_and_fit_identity(self):
        artifact, cases = structural_artifact()
        params = release_evidence_for(artifact, cases)
        other_artifact, _ = structural_artifact(shrinkage=0.25)
        # A pre-D10a artifact without an embedded identity still supplies a
        # verified fit block; it lets the resolved fit scoring guard be hit
        # directly.  The ordinary fixture above carries the full identity.
        identity_free_artifact = _without_ledger_identity(artifact)
        identity_free_params = release_evidence_for(
            identity_free_artifact, cases)
        with tempdir() as tmp:
            db = connect(Path(tmp) / "candidate.db")
            try:
                lc.store_artifact(db, artifact)
                lc.store_artifact(db, identity_free_artifact)
                # Resolver resolves a different candidate artifact digest.
                wrong_artifact = copy.deepcopy(params)
                wrong_artifact["evidence_resolver"] = _wrap_resolver(
                    params,
                    lambda result: result["fit"].__setitem__(
                        "artifactSha256", "0" * 64))
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact, wrong_artifact)
                self.assertIn("resolved fit artifact digest mismatch",
                              str(caught.exception))
                # Resolver claim bound to another artifact version/digest.
                other_version = copy.deepcopy(params)
                other_version["evidence_resolver"] = _wrap_resolver(
                    params,
                    lambda result: result["fit"].__setitem__(
                        "artifactVersion",
                        other_artifact["calibrationVersion"]))
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact, other_version)
                self.assertIn("resolved fit artifact version mismatch",
                              str(caught.exception))
                # Holdout cases scored under a different scoring version.
                wrong_scoring = copy.deepcopy(params)
                wrong_scoring["evidence_resolver"] = _wrap_resolver(
                    params,
                    lambda result: result["holdout"]["cases"][0].__setitem__(
                        "scoringVersion", WRONG_SCORING))
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact, wrong_scoring)
                self.assertIn("scoringVersion mismatch", str(caught.exception))
                # Resolved fit identity scoring/model mismatch on an artifact
                # whose resolver-supplied fit identity is checked directly.
                wrong_scoring_identity = copy.deepcopy(identity_free_params)
                wrong_scoring_identity["evidence_resolver"] = _wrap_resolver(
                    identity_free_params,
                    lambda result: result["fit"].__setitem__(
                        "scoringVersion", WRONG_SCORING))
                with self.assertRaises(ValueError) as caught:
                    _release(db, identity_free_artifact,
                             wrong_scoring_identity)
                self.assertIn("resolved fit scoringVersion mismatch",
                              str(caught.exception))
                # Missing D10a verified ledger identity fails closed.
                missing_identity = copy.deepcopy(params)
                missing_identity["evidence_resolver"] = _wrap_resolver(
                    params,
                    lambda result: (
                        result["fit"].pop("validatedLedgerIdentity", None),
                        result["fit"].__setitem__("verified", False)))
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact, missing_identity)
                self.assertIn("validated fit ledger identity required",
                              str(caught.exception))
                # Fit ledger hash must bind the stored artifact fit manifest.
                wrong_ledger = copy.deepcopy(identity_free_params)
                wrong_ledger["evidence_resolver"] = _wrap_resolver(
                    identity_free_params,
                    lambda result: result["fit"].__setitem__(
                        "ledgerHash", "1" * 64))
                with self.assertRaises(ValueError) as caught:
                    _release(db, identity_free_artifact, wrong_ledger)
                self.assertIn("resolved fit ledger hash does not match artifact",
                              str(caught.exception))
                # A resolved fit that contradicts its nested validated
                # identity fails closed as conflicting identity evidence.
                conflicting_ledger = copy.deepcopy(params)
                conflicting_ledger["evidence_resolver"] = _wrap_resolver(
                    params,
                    lambda result: result["fit"].__setitem__(
                        "ledgerHash", "1" * 64))
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact, conflicting_ledger)
                self.assertIn(
                    "conflicting resolved fit ledger identity field: ledgerHash",
                    str(caught.exception))
                self.assertEqual(
                    lc.list_release_records(db, SCORING, model.VERSION), [])
            finally:
                db.close()

    def test_holdout_fit_leak_and_wrong_timing_or_cutoffs_rejected(self):
        artifact, cases = structural_artifact()
        params = release_evidence_for(artifact, cases)
        with tempdir() as tmp:
            db = connect(Path(tmp) / "leak.db")
            try:
                lc.store_artifact(db, artifact)
                # Same outcome key as a fit ledger case.
                leaked = copy.deepcopy(params)
                leaked["evidence_resolver"] = _wrap_resolver(
                    params,
                    lambda result: result["holdout"]["cases"][0].__setitem__(
                        "outcomeKey", cases[0]["outcomeKey"]))
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact, leaked)
                self.assertIn("leak", str(caught.exception).lower())
                # Holdout case issued before the holdout start (fit period).
                earlier = copy.deepcopy(params)
                earlier["evidence_resolver"] = _wrap_resolver(
                    params,
                    lambda result: result["holdout"]["cases"][0].update({
                        "issuedAt": "2026-11-29T00:00:00Z"}))
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact, earlier)
                self.assertIn("outside holdout window", str(caught.exception))
                # Claimed timing/timing proof mismatch (supplied status alone
                # cannot prove verified timing).
                fake_timing = copy.deepcopy(params)
                fake_timing["evidence_resolver"] = _wrap_resolver(
                    params,
                    lambda result: result["holdout"]["cases"][0][
                        "timingEvidence"].update({
                            "timingVerified": False,
                            "tipoffSource": "scheduled_time_fallback",
                        }))
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact, fake_timing)
                self.assertIn("timing", str(caught.exception).lower())
                # Date-only full timestamp cutoffs are rejected.
                date_only = copy.deepcopy(params)
                date_only["holdout_gate"]["holdoutStart"] = "2026-12-01"
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact, date_only)
                self.assertIn("full timezone-qualified timestamp",
                              str(caught.exception))
                # Resolved holdout identity/digest/source mismatch.
                source_mismatch = copy.deepcopy(params)
                source_mismatch["evidence_resolver"] = _wrap_resolver(
                    params,
                    lambda result: result["holdout"].__setitem__(
                        "holdoutId", "other-holdout"))
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact, source_mismatch)
                self.assertIn("holdout id does not match source evidence",
                              str(caught.exception))
                self.assertEqual(
                    lc.list_release_records(db, SCORING, model.VERSION), [])
            finally:
                db.close()

    def test_resolved_source_with_mixed_verified_timing_recomputes_coverage(self):
        artifact, cases = structural_artifact()
        holdout_cases, thresholds = build_release_holdout_cases(
            artifact, scheduled_every=10)
        params = release_evidence_for(
            artifact, cases, holdout_cases=holdout_cases,
            holdout_thresholds=thresholds)
        with tempdir() as tmp:
            db = connect(Path(tmp) / "timing.db")
            try:
                lc.store_artifact(db, artifact)
                released = _release(db, artifact, params)
                chain = released["record"]["evidenceChain"]
                self.assertLess(chain["holdout"]["timingCoverage"]["overall"], 1.0)
                self.assertGreaterEqual(
                    chain["holdout"]["timingCoverage"]["overall"], 0.8)
                self.assertTrue(chain["holdout"]["fitDisjointness"]["verified"])
                # Inflated timing coverage claim fails recomputation.
                inflated = copy.deepcopy(params)
                inflated["holdout_gate"]["timingCoverage"]["overall"] = 1.0
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact, inflated)
                self.assertIn("timingCoverage", str(caught.exception))
            finally:
                db.close()


    def test_d10a_exported_validated_ledger_identity_binding(self):
        artifact, cases = structural_artifact()
        identity = _d10a_validated_identity(artifact, cases)
        artifact = copy.deepcopy(artifact)
        artifact["validatedLedgerIdentity"] = copy.deepcopy(identity)
        artifact["fitManifest"]["validatedLedgerIdentityHash"] = (
            identity["identityHash"])
        # Adding the D10a identity to the artifact re-seals its version and
        # digest exactly as the D10a producer does before persisting it.
        identity_view = {key: value for key, value in artifact.items()
                         if key != "calibrationVersion"}
        artifact["calibrationVersion"] = (
            f"{lc.VERSION_PREFIX}:{lc._digest(identity_view)[:16]}")
        params = release_evidence_for(artifact, cases)
        base = params["evidence_resolver"]

        def d10a_resolver(binding, context=None):
            result = copy.deepcopy(base(binding, context))
            result["fit"] = {
                "verified": True,
                "validatedLedgerIdentity": copy.deepcopy(identity),
                "verifiedAt": params["source_evidence"]["verifiedAt"],
                "resolver": {"id": RELEASE_RESOLVER_ID},
            }
            return result

        params["evidence_resolver"] = d10a_resolver
        with tempdir() as tmp:
            db = connect(Path(tmp) / "d10a-identity.db")
            try:
                lc.store_artifact(db, artifact)
                released = _release(db, artifact, params)
                chain = released["record"]["evidenceChain"]
                self.assertEqual(chain["fit"]["identityHash"],
                                 identity["identityHash"])
                self.assertFalse(chain["fit"]["holdoutAuthority"])
                binding = released["record"]["evidenceBinding"]
                self.assertEqual(binding["evidenceResolutionVerified"], True)
                # A D10a identity that claims holdout authority is never
                # accepted as fit evidence.
                claim_holdout = copy.deepcopy(identity)
                claim_holdout["holdoutAuthority"] = True
                claim_holdout["holdoutVerified"] = True
                claim_holdout = _reseal_identity(claim_holdout)
                holdout_params = copy.deepcopy(params)

                def holdout_resolver(binding, context=None, _identity=claim_holdout):
                    result = copy.deepcopy(base(binding, context))
                    result["fit"] = {
                        "verified": True,
                        "validatedLedgerIdentity": copy.deepcopy(_identity),
                        "verifiedAt": params["source_evidence"]["verifiedAt"],
                        "resolver": {"id": RELEASE_RESOLVER_ID},
                    }
                    return result

                holdout_params["evidence_resolver"] = holdout_resolver
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact, holdout_params)
                self.assertIn("claims holdout authority",
                              str(caught.exception))
                # A tampered identity without a matching seal is rejected.
                tampered_identity = copy.deepcopy(identity)
                tampered_identity["scoringVersion"] = WRONG_SCORING
                tampered_params = copy.deepcopy(params)

                def tampered_resolver(binding, context=None):
                    result = copy.deepcopy(base(binding, context))
                    result["fit"] = {
                        "verified": True,
                        "validatedLedgerIdentity": copy.deepcopy(tampered_identity),
                        "verifiedAt": params["source_evidence"]["verifiedAt"],
                        "resolver": {"id": RELEASE_RESOLVER_ID},
                    }
                    return result

                tampered_params["evidence_resolver"] = tampered_resolver
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact, tampered_params)
                self.assertIn("identity hash mismatch", str(caught.exception))
                # A resolved D10a identity whose hash differs from the stored
                # artifact's validatedLedgerIdentityHash is rejected.
                other_identity = _reseal_identity({
                    **{key: value for key, value in identity.items()
                       if key != "identityHash"},
                    "ledgerVersion": "other-ledger-version",
                })
                other_params = copy.deepcopy(params)

                def other_resolver(binding, context=None):
                    result = copy.deepcopy(base(binding, context))
                    result["fit"] = {
                        "verified": True,
                        "validatedLedgerIdentity": copy.deepcopy(other_identity),
                        "verifiedAt": params["source_evidence"]["verifiedAt"],
                        "resolver": {"id": RELEASE_RESOLVER_ID},
                    }
                    return result

                other_params["evidence_resolver"] = other_resolver
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact, other_params)
                self.assertIn("identity hash does not match stored artifact",
                              str(caught.exception))
                self.assertEqual(len(lc.list_release_records(
                    db, SCORING, model.VERSION)), 1)
            finally:
                db.close()


class LeadReleaseEvidenceChainTest(unittest.TestCase):
    def test_positive_release_origin_before_after_and_pooled_fallback(self):
        weights = {"pts": 1.0}
        scoring = model.scoring_version(weights)
        artifact, cases = structural_artifact(scoring=scoring)
        # Fixture prerequisites: all three fit buckets are supported (no
        # scoring-policy mismatch) before exercising holdout/activation edges.
        for bucket in lc.BUCKET_BY_KEY:
            self.assertTrue(
                artifact["buckets"][bucket]["supported"], bucket)
        self.assertNotIn(
            "scoringPolicyMismatch",
            artifact["fitManifest"].get("reasonCounts") or {})
        identity = artifact["validatedLedgerIdentity"]
        self.assertEqual(
            identity["identityHash"],
            artifact["fitManifest"]["validatedLedgerIdentityHash"])
        params = release_evidence_for(artifact, cases)
        # The independent resolver reconstructs the exact retained fit-ledger
        # identity before any holdout or activation boundary is tested.
        resolved_fit = params["evidence_resolver"]({})["fit"]
        self.assertEqual(
            resolved_fit["validatedLedgerIdentity"]["identityHash"],
            identity["identityHash"])
        with tempdir() as tmp:
            db = connect(Path(tmp) / "positive.db")
            try:
                lc.store_artifact(db, artifact)
                with self.assertRaises(ValueError):
                    _release(db, artifact, {**params,
                                            "evidence_resolver": None})
                released = _release(db, artifact, params)
                record = released["record"]
                binding = record["evidenceBinding"]
                self.assertTrue(released["selected"])
                self.assertEqual(binding["evidenceChainVersion"],
                                 lre.RELEASE_EVIDENCE_VERSION)
                self.assertTrue(binding["evidenceResolutionVerified"])
                self.assertTrue(binding["recomputedGatePassed"])
                self.assertTrue(binding["evidenceChainSha256"])
                chain = record["evidenceChain"]
                self.assertTrue(chain["verified"])
                self.assertEqual(chain["fit"]["identityHash"],
                                 identity["identityHash"])
                self.assertEqual(binding["resolvedFitIdentitySha256"],
                                 chain["fit"]["identitySha256"])
                self.assertTrue(chain["gate"]["recomputation"]["gatePassed"])
                self.assertEqual(chain["fit"]["verified"], True)
                self.assertFalse(chain["fit"]["holdoutAuthority"])
                self.assertEqual(chain["source"]["sourceId"],
                                 params["source_evidence"]["sourceId"])
                self.assertEqual(chain["holdout"]["fitDisjointness"][
                    "outcomeOverlap"], 0)
                self.assertTrue(chain["reviewerBinding"]["approved"])
                self.assertEqual(
                    chain["reviewerDecisionSha256"],
                    binding["reviewerDecisionSha256"])
                # Origin before release selection -> future candidate only.
                before = lc.load_release_selection(
                    db, scoring, model.VERSION,
                    origin="2026-12-16T00:00:00Z")
                self.assertFalse(before["available"])
                self.assertEqual(before["reason"], lc.FALLBACK_RELEASE_FUTURE)
                self.assertIsNone(lc.load_artifact(
                    db, scoring, model.VERSION,
                    origin="2026-12-16T00:00:00Z"))
                # Origin after release -> released artifact is selected and the
                # production selector applies the candidate map.
                after = lc.load_release_selection(
                    db, scoring, model.VERSION,
                    origin="2026-12-17T00:00:00Z")
                self.assertTrue(after["available"])
                self.assertEqual(after["status"], "released")
                self.assertEqual(after["releaseVersion"],
                                 record["releaseVersion"])
                self.assertEqual(after["evidenceChainVersion"],
                                 lre.RELEASE_EVIDENCE_VERSION)
                loaded = lc.load_artifact(
                    db, scoring, model.VERSION,
                    origin="2026-12-17T00:00:00Z")
                self.assertEqual(loaded["calibrationVersion"],
                                 artifact["calibrationVersion"])
                self.assertIn("_release", loaded)
                selected = lc.select_calibration(
                    artifact, lead_hours_value=24.0,
                    pooled_cdf=artifact["pooledCdf"],
                    model_version=model.VERSION, scoring_version=scoring,
                    issued_at="2026-12-17T00:00:00Z",
                    target_date="2026-12-18", release=record)
                self.assertTrue(selected["metadata"]["candidateApplied"])
                self.assertTrue(selected["metadata"]["releaseValid"])
                self.assertTrue(
                    selected["metadata"]["releaseEvidenceChainVerified"])
                self.assertEqual(
                    selected["metadata"]["releaseEvidenceVersion"],
                    lre.RELEASE_EVIDENCE_VERSION)
                self.assertEqual(
                    selected["cdf"], artifact["buckets"]["nearTip"]["cdf"])
                # Inactive / unsupported variants stay on the eligible pooled
                # baseline.
                inactive_artifact, _ = structural_artifact(
                    shrinkage=0.25, scoring=scoring)
                lc.store_artifact(db, inactive_artifact)
                inactive_sel = lc.select_calibration(
                    inactive_artifact, lead_hours_value=24.0,
                    pooled_cdf=artifact["pooledCdf"],
                    model_version=model.VERSION, scoring_version=scoring,
                    issued_at="2026-12-17T00:00:00Z",
                    target_date="2026-12-18")
                self.assertFalse(inactive_sel["metadata"]["candidateApplied"])
                self.assertEqual(inactive_sel["cdf"], artifact["pooledCdf"])
                self.assertEqual(
                    inactive_sel["metadata"]["fallbackReason"],
                    lc.FALLBACK_CANDIDATE_INACTIVE)
                # Live service read loads the release as-of origin and applies
                # no fit/tune during the read.
                from unittest import mock
                with mock.patch.object(
                        lc, "fit_lead_artifact",
                        side_effect=AssertionError("must not fit")), \
                        mock.patch.object(
                        lc, "tune_lead_calibration",
                        side_effect=AssertionError("must not tune")):
                    found, summary = service._lead_calibration_output(
                        db, scoring, "2026-12-17T00:00:00Z", None)
                self.assertEqual(found["calibrationVersion"],
                                 artifact["calibrationVersion"])
                self.assertEqual(summary["selectionStatus"], "released")
                self.assertTrue(summary["releaseValid"])
                self.assertEqual(summary["releaseVersion"],
                                 record["releaseVersion"])
                # Model forecast applies the released map with the bound chain.
                rows, weights, _ = audit_rows_fixture()
                player = {"id": "p1", "team": "DEN", "nbaTeamId": "DEN"}
                game = {"id": "g-target", "week": 9, "date": "2026-12-18",
                        "home": "DEN", "away": "LAL",
                        "tipoff": "2026-12-18T00:00:00Z"}
                baseline = model.forecast(
                    player, game, rows, weights, None, n=48, seed=7,
                    issued_at="2026-12-17T00:00:00Z", calibration=None)
                applied = model.forecast(
                    player, game, rows, weights, None, n=48, seed=7,
                    issued_at="2026-12-17T00:00:00Z", calibration=None,
                    lead_calibration=loaded, lead_release=record)
                self.assertTrue(applied["leadCalibration"]["candidateApplied"])
                self.assertEqual(applied["calibrationVersion"],
                                 artifact["calibrationVersion"])
                self.assertEqual(applied["leadCalibration"]["releaseVersion"],
                                 record["releaseVersion"])
                self.assertTrue(
                    applied["leadCalibration"]["releaseEvidenceChainVerified"])
                self.assertNotEqual(applied["_draws"],
                                    baseline.get("_draws"))
            finally:
                db.close()

    def test_rejected_request_preserves_existing_serving_selection(self):
        artifact_a, cases = structural_artifact()
        artifact_b, cases_b = structural_artifact(shrinkage=0.25)
        params_a = release_evidence_for(artifact_a, cases)
        params_b = release_evidence_for(artifact_b, cases_b)
        with tempdir() as tmp:
            db = connect(Path(tmp) / "preserve.db")
            try:
                lc.store_artifact(db, artifact_a)
                lc.store_artifact(db, artifact_b)
                release_a = _release(db, artifact_a, params_a)
                pointer_a = lc.load_selection_pointer(
                    db, SCORING, model.VERSION)
                count_a = len(lc.list_release_records(
                    db, SCORING, model.VERSION))
                # Rejected release B: resolver cannot resolve holdout.
                rejected = copy.deepcopy(params_b)
                rejected["evidence_resolver"] = lambda binding, context=None: {
                    "verified": False}
                with self.assertRaises(ValueError):
                    _release(db, artifact_b, rejected)
                # Rejected release B: resolved holdout metrics changed after
                # resolution.
                mutated = copy.deepcopy(params_b)
                mutated["evidence_resolver"] = _wrap_resolver(
                    params_b,
                    lambda result: result["holdout"]["cases"][0].__setitem__(
                        "actual", result["holdout"]["cases"][0]["actual"] + 1.0))
                with self.assertRaises(ValueError):
                    _release(db, artifact_b, mutated)
                identity_b = artifact_b["validatedLedgerIdentity"]
                # Missing resolved fit identity fails closed.
                missing_identity = copy.deepcopy(params_b)
                missing_identity["evidence_resolver"] = _wrap_resolver(
                    params_b,
                    lambda result: (
                        result["fit"].pop("validatedLedgerIdentity", None),
                        result["fit"].__setitem__("verified", False)))
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact_b, missing_identity)
                self.assertIn("validated fit ledger identity required",
                              str(caught.exception))
                # Conflicting resolved fit identity hashes fail closed.
                conflicting_identity = copy.deepcopy(params_b)

                def _conflict(result):
                    other = _reseal_identity({
                        **{key: value for key, value in identity_b.items()
                           if key != "identityHash"},
                        "ledgerVersion": "other-ledger-version"})
                    result["fit"]["fitLedgerIdentity"] = other

                conflicting_identity["evidence_resolver"] = _wrap_resolver(
                    params_b, _conflict)
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact_b, conflicting_identity)
                self.assertIn("conflicting resolved fit ledger identity hashes",
                              str(caught.exception))
                # Tampered resolved fit identity without a matching seal fails
                # closed.
                tampered_identity = copy.deepcopy(params_b)

                def _tamper(result):
                    result["fit"]["validatedLedgerIdentity"][
                        "scoringVersion"] = WRONG_SCORING

                tampered_identity["evidence_resolver"] = _wrap_resolver(
                    params_b, _tamper)
                with self.assertRaises(ValueError) as caught:
                    _release(db, artifact_b, tampered_identity)
                self.assertIn("identity hash mismatch", str(caught.exception))
                self.assertEqual(len(lc.list_release_records(
                    db, SCORING, model.VERSION)), count_a)
                self.assertEqual(
                    lc.load_selection_pointer(db, SCORING, model.VERSION),
                    pointer_a)
                selection = lc.load_release_selection(
                    db, SCORING, model.VERSION,
                    origin="2026-12-17T00:00:00Z")
                self.assertTrue(selection["available"])
                self.assertEqual(selection["releaseVersion"],
                                 release_a["releaseVersion"])
                self.assertEqual(selection["calibrationVersion"],
                                 artifact_a["calibrationVersion"])
                found, summary = service._lead_calibration_output(
                    db, SCORING, "2026-12-17T00:00:00Z", None)
                self.assertEqual(found["calibrationVersion"],
                                 artifact_a["calibrationVersion"])
                self.assertTrue(summary["releaseValid"])
                # Identical repeat is idempotent and does not rewrite rows.
                repeat = _release(db, artifact_a, params_a)
                self.assertEqual(repeat["releaseVersion"],
                                 release_a["releaseVersion"])
                self.assertFalse(repeat["liveSelectionUpdated"])
            finally:
                db.close()

    def test_archived_release_without_verified_chain_readable_but_diagnostic(self):
        artifact, cases = structural_artifact()
        params = release_evidence_for(artifact, cases)
        with tempdir() as tmp:
            db = connect(Path(tmp) / "legacy.db")
            try:
                lc.store_artifact(db, artifact)
                released = _release(db, artifact, params)
                legacy = copy.deepcopy(released["record"])
                # Simulate a C14-era archived release: immutable record digest
                # is valid and artifact/reviewer/gate fields remain intact, but
                # there is no independently verified evidence chain.
                legacy.pop("evidenceChain")
                for key in ("evidenceChainVersion", "evidenceChainSha256",
                            "evidenceResolutionVerified",
                            "recomputedGatePassed", "recomputedGateSha256",
                            "resolvedSourceId", "resolvedHoldoutDigest",
                            "resolvedFitIdentitySha256",
                            "reviewerDecisionSha256",
                            "fullTimestampCutoffs"):
                    legacy["evidenceBinding"].pop(key, None)
                legacy["releaseVersion"] = (
                    f"{lc.RELEASE_PREFIX}:{lc._release_digest(legacy)[:16]}")
                original_name = lc.release_input_name(
                    SCORING, model.VERSION, released["releaseVersion"])
                legacy_name = lc.release_input_name(
                    SCORING, model.VERSION, legacy["releaseVersion"])
                db.execute("DELETE FROM inputs WHERE name IN (?,?)",
                           (original_name,
                            lc.selection_input_name(SCORING, model.VERSION)))
                db.execute("INSERT INTO inputs(name, body) VALUES (?,?)",
                           (legacy_name, pack(legacy)))
                db.commit()
                selection = lc.load_release_selection(
                    db, SCORING, model.VERSION,
                    origin="2026-12-17T00:00:00Z")
                self.assertFalse(selection["available"])
                self.assertEqual(selection["reason"],
                                 lc.FALLBACK_RELEASE_EVIDENCE_UNVERIFIED)
                self.assertEqual(len(selection["diagnosticReleases"]), 1)
                diagnostic = selection["diagnosticReleases"][0]
                self.assertTrue(diagnostic["diagnosticOnly"])
                self.assertTrue(diagnostic["readable"])
                self.assertEqual(
                    diagnostic["release"]["releaseVersion"],
                    legacy["releaseVersion"])
                self.assertEqual(
                    diagnostic["artifact"]["calibrationVersion"],
                    artifact["calibrationVersion"])
                self.assertEqual(
                    len(lc.list_release_records(db, SCORING, model.VERSION)),
                    1)
                # Explicit selection with the legacy record refuses deployment
                # and falls back to the external pooled map.
                selected = lc.select_calibration(
                    artifact, lead_hours_value=24.0,
                    pooled_cdf=artifact["pooledCdf"],
                    model_version=model.VERSION, scoring_version=SCORING,
                    issued_at="2026-12-17T00:00:00Z",
                    target_date="2026-12-18", release=legacy)
                self.assertFalse(selected["metadata"]["candidateApplied"])
                self.assertFalse(selected["metadata"]["releaseValid"])
                self.assertEqual(
                    selected["metadata"]["releaseRejectionReason"],
                    lc.FALLBACK_RELEASE_EVIDENCE_UNVERIFIED)
                self.assertEqual(selected["cdf"], artifact["pooledCdf"])
                found, summary = service._lead_calibration_output(
                    db, SCORING, "2026-12-17T00:00:00Z", None)
                self.assertFalse(summary["releaseValid"])
                self.assertNotEqual(summary.get("selectionStatus"), "released")
                # Tampered chain on an otherwise valid record is invalid, not
                # deployed, and rejected with evidence-invalid reason.
                tampered = copy.deepcopy(released["record"])
                tampered["evidenceChain"]["holdout"]["rowCount"] += 1
                tampered["releaseVersion"] = (
                    f"{lc.RELEASE_PREFIX}:{lc._release_digest(tampered)[:16]}")
                tampered_name = lc.release_input_name(
                    SCORING, model.VERSION, tampered["releaseVersion"])
                db.execute("DELETE FROM inputs WHERE name=?",
                           (legacy_name,))
                db.execute("INSERT INTO inputs(name, body) VALUES (?,?)",
                           (tampered_name, pack(tampered)))
                db.commit()
                selection_tampered = lc.load_release_selection(
                    db, SCORING, model.VERSION,
                    origin="2026-12-17T00:00:00Z")
                self.assertFalse(selection_tampered["available"])
                self.assertEqual(selection_tampered["reason"],
                                 lc.FALLBACK_RELEASE_EVIDENCE)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
