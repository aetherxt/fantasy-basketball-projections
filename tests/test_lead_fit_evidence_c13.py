"""C13 acceptance tests: lead-fit evidence ledger, timing, PIT and fit gates.

All databases and rows are synthetic temp fixtures.  Synthetic/contract
fixture evidence is always explicitly diagnostic/non-authoritative; no real
source identity or activation is fabricated and the main DB is never touched.
"""
from __future__ import annotations

import copy
import json
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import final_coverage as fc
from . import lead_calibration as lc
from . import lead_calibration_replay as replay
from . import lead_fit_evidence as evidence
from . import model, schedule, service
from .calibration import pit
from .model import scoring_version
from .service import _save_appearances, connect, pack



def tempdir():
    return TemporaryDirectory(prefix="c13-test-")


WEIGHTS = {"pts": 1.0}
SCORING = scoring_version(WEIGHTS)
MODEL = "c13-model"
LEAGUE = "1"
ROSTER = "7"
ISSUED = "2026-10-31T23:00:00+00:00"
TIPOFF = "2026-11-01T23:00:00+00:00"
OUTCOME_AVAIL = "2026-11-02T10:00:00+00:00"
COMPLETION_KNOWN = "2026-11-02T12:00:00+00:00"
SCHEDULE_KNOWN = "2026-11-02T13:00:00+00:00"
FIT_CUTOFF = "2026-11-10T12:00:00+00:00"
AVAILABLE = "2026-11-11T00:00:00+00:00"


def _shooting_counts(points, *, fgm=9, fga=18, fg3m=2, fg3a=5,
                     ftm=5, fta=6):
    """Return internally consistent shooting totals for ``points``.

    Keeps the original fixed 25-point fixture values when they already
    reconcile; otherwise derives the same 3-point/free-throw shape and
    attempt totals so the D33 points identity holds for generated points.
    """
    points = int(points)
    if (2 * fgm + fg3m + ftm == points and fgm <= fga and fg3m <= fg3a
            and fg3m <= fgm and fg3a <= fga
            and fgm - fg3m <= fga - fg3a and ftm <= fta):
        return fgm, fga, fg3m, fg3a, ftm, fta
    target = max(0, points)
    triples = min(fg3m, target // 3)
    chosen = None
    while True:
        remaining = target - triples
        for free_throws in range(min(fta, remaining), -1, -1):
            if (remaining - free_throws) % 2:
                continue
            makes = (remaining - free_throws) // 2
            if triples <= makes:
                chosen = (makes, free_throws)
                break
        if chosen is not None or triples == 0:
            break
        triples -= 1
    if chosen is None:
        makes, free_throws, triples = target // 2, target % 2, 0
    else:
        makes, free_throws = chosen
    out_fg3a = max(fg3a, triples)
    out_fga = max(fga, makes, out_fg3a + max(0, makes - triples))
    out_fta = max(fta, free_throws)
    return makes, out_fga, triples, out_fg3a, free_throws, out_fta


def outcome_body(player="p1", game="g1", day="2026-11-01", points=25.0):
    fgm, fga, fg3m, fg3a, ftm, fta = _shooting_counts(points)
    return {
        "game": game, "player": player, "date": day, "team": "DEN",
        "opponent": "LAL", "min": 30.0, "pts": points,
        "fgm": fgm, "fga": fga, "fg3m": fg3m, "fg3a": fg3a,
        "ftm": ftm, "fta": fta, "oreb": 1, "dreb": 5,
        "ast": 4, "stl": 1, "blk": 0, "tov": 2, "pf": 2, "tf": 0, "ff": 0,
        "status": "played",
    }


def genuine_case(*, player="p1", game="g1", target_date="2026-11-01",
                 issued_at=ISSUED, tipoff=TIPOFF,
                 outcome_known_at=OUTCOME_AVAIL,
                 completion_known_from=COMPLETION_KNOWN,
                 schedule_known_from=SCHEDULE_KNOWN,
                 draws=None, points=25.0, weights=None, week=1,
                 model_version=MODEL, scoring=None, outcome_key=None):
    weights = dict(weights or WEIGHTS)
    scoring = scoring or scoring_version(weights)
    draws = list(draws if draws is not None else [10.0, 15.0, 20.0, 25.0,
                                                  30.0, 35.0, 40.0, 45.0])
    actual = float(points)
    body = outcome_body(player=player, game=game, day=target_date,
                        points=points)
    outcome_hash = evidence.digest(body)
    case = {
        "league": LEAGUE, "roster": ROSTER,
        "player": player, "game": game,
        "targetDate": target_date, "date": target_date, "week": week,
        "modelVersion": model_version, "scoringVersion": scoring,
        "scoringWeights": weights,
        "forecastId": f"forecast-{game}-{player}",
        "forecastBasis": "assumes_playing",
        "draws": draws,
        "issuedAt": issued_at,
        "tipoff": tipoff,
        "leadHours": None,
        "bucket": None,
        "timingEvidence": {
            "timingStatus": "verified_actual",
            "timingVerified": True,
            "tipoffSource": "verified_actual_start",
            "scheduleRevisionId": f"sched-{game}",
            "scheduleRevisionSource": "nba_official_record",
            "scheduleRevisionKnownFrom": schedule_known_from,
            "tipoff": tipoff,
            "issuedAt": issued_at,
        },
        "outcomeKnownAt": outcome_known_at,
        "labelAvailableAt": outcome_known_at,
        "labelRevisionId": f"label-{game}-{player}",
        "labelRevisionHash": outcome_hash,
        "outcomeRevisionId": f"outcome-rev-{game}-{player}",
        "outcomeRevisionHash": outcome_hash,
        "outcomeBody": body,
        "outcomeIdentity": {"game": game, "player": player, "date": target_date},
        "completionCheck": {
            "checked": True, "present": True, "verifiedFinal": True,
            "blocksScoring": False, "eligibleForGrading": True,
            "completionState": "complete", "reason": None,
            "finalKnownFrom": completion_known_from,
            "finalRevision": f"final-{game}", "stateRevision": f"state-{game}",
            "legacy": False,
        },
        "resultState": "verified_played",
        "labelStatus": "authoritative",
        "labelEligibility": "authoritative",
        "authoritative": True,
        "gradeAvailability": "authoritative",
        "scoringEvidenceStatus": "verified_complete",
        "disciplineRequired": any(
            key in weights for key in ("tf", "ff")
        ) and any(float(weights.get(key) or 0) != 0 for key in ("tf", "ff")),
        "disciplineVerified": True,
        "authoritativeFpts": actual,
        "labelValue": actual,
        "labelContractVersion": "c10a-target-label-1",
        "caseLabelContractVersion": "c10a-case-label-1",
        "fitInformationCutoff": FIT_CUTOFF,
        "fitInformationCutoffDateOnly": False,
        "fitInformationCutoffAuthoritative": True,
        "source": "c13_contract_rows",
    }
    if outcome_key is not None:
        case["outcomeKey"] = outcome_key
    # Verify exact lead/bucket and deterministic PIT when times are coherent.
    try:
        issued_dt = evidence.parse_timestamp(issued_at, "issuedAt")
        tipoff_dt = evidence.parse_timestamp(tipoff, "tipoff")
        lead = (tipoff_dt - issued_dt).total_seconds() / 3600.0
        if lead > 0:
            case["leadHours"] = round(lead, 6)
            case["bucket"] = lc.lead_bucket(lead)
    except ValueError:
        pass
    finalize_case(case)
    return case


def finalize_case(case):
    """Recompute exact distribution/forecast hashes and PIT from current fields."""
    case["distributionHash"] = evidence.distribution_hash(case.get("draws"))
    case["forecastRevisionHash"] = evidence.forecast_revision_hash({
        "league": case.get("league"), "roster": case.get("roster"),
        "player": case.get("player"), "game": case.get("game"),
        "targetDate": case.get("targetDate"),
        "issuedAt": case.get("issuedAt"), "tipoff": case.get("tipoff"),
        "modelVersion": case.get("modelVersion"),
        "scoringVersion": case.get("scoringVersion"),
        "scoringWeights": case.get("scoringWeights"),
        "forecastRevisionId": case.get("forecastId"),
        "forecastBasis": case.get("forecastBasis"),
        "distributionHash": case.get("distributionHash"),
        "sampleCount": len(case.get("draws") or []) or None,
    })
    if case.get("draws") is not None and case.get("labelStatus") == "authoritative":
        outcome_key = evidence.canonical_outcome_key(
            case.get("league"), case.get("player"), case.get("game"),
            case.get("scoringVersion"), case.get("modelVersion"))
        try:
            issued_iso = evidence.parse_timestamp(
                case.get("issuedAt"), "issuedAt").isoformat()
        except ValueError:
            issued_iso = ""
        jitter = evidence.deterministic_jitter(outcome_key, issued_iso)
        if case.get("authoritativeFpts") is not None:
            case["pitJitter"] = jitter
            case["pit"] = float(pit(
                np.sort(np.asarray(case["draws"], dtype=float)),
                float(case["authoritativeFpts"]), jitter))
    return case


def case_ledger(cases, *, fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE,
                validation_mode="contract_fixture", diagnostic_mode=False,
                model_version=MODEL, scoring_version_value=SCORING,
                weights=None, source_verifier=None):
    return lc.ledger_from_cases(
        cases, model_version=model_version,
        scoring_version=scoring_version_value, fit_cutoff=fit_cutoff,
        available_at=available_at, scoring_weights=weights,
        league=LEAGUE, diagnostic_mode=diagnostic_mode,
        validation_mode=validation_mode, source_verifier=source_verifier)


class LeadFitReproductionTest(unittest.TestCase):
    def test_48_invalid_rows_have_zero_real_eligible_and_no_production_candidate(self):
        # Exact audit reproduction: issuedAt=tipoff, leadHours=3, unrelated
        # model/scoring labels, no outcome availability.
        from .test_lead_calibration import fit_cases_for
        cases = fit_cases_for(48, buckets=("nearTip",))
        for case in cases:
            tip = datetime.fromisoformat(case["tipoff"]).isoformat()
            case["issuedAt"] = tip
            case["tipoff"] = tip
            case["leadHours"] = 3.0
            case["modelVersion"] = "unrelated"
            case["scoringVersion"] = "unrelated"
            case.pop("outcomeKnownAt", None)
        artifact = lc.fit_lead_artifact(
            cases, model_version="m1", scoring_version="s1",
            fit_cutoff="2026-11-30", available_at="2026-12-01T00:00:00Z",
            active=True)
        self.assertEqual(artifact["support"]["usableRows"], 0)
        self.assertEqual(artifact["support"]["realEligibleRows"], 0)
        self.assertEqual(artifact["support"]["authoritativeEligibleRows"], 0)
        self.assertEqual(artifact["support"]["uniqueOutcomes"], 0)
        self.assertFalse(artifact["authoritativeEligible"])
        self.assertFalse(artifact["productionEligible"])
        self.assertFalse(artifact["activationAllowed"])
        self.assertEqual(artifact["fitStatus"], lc.FIT_STATUS_PENDING)
        self.assertTrue(artifact["pending"])
        near = artifact["buckets"]["nearTip"]
        self.assertFalse(near["supported"])
        self.assertFalse(near["fitSupported"])
        self.assertFalse(near["verifiedTimingSupported"])
        self.assertEqual(near["source"], "pooled_fallback")
        self.assertIsNone(near["candidateCdf"])
        self.assertEqual(near["sampleSizes"]["fitOutcomes"], 0)
        # Ledger records the real defects as diagnostic reason counters.
        reasons = artifact["support"]["reasonCounts"]
        for expected in ("leadNotPositive", "leadHoursMismatch",
                         "modelVersionMismatch", "scoringVersionMismatch",
                         "missingOutcomeAvailability", "timingAuthorityMissing"):
            self.assertGreaterEqual(reasons.get(expected, 0), 48, expected)
        selection = lc.select_calibration(
            artifact, issued_at="2026-12-02T12:00:00Z",
            tipoff="2026-12-02T15:00:00Z",
            pooled_cdf=artifact["pooledCdf"], model_version="m1",
            scoring_version="s1")
        self.assertFalse(selection["metadata"]["candidateApplied"])
        self.assertEqual(selection["cdf"], artifact["pooledCdf"])
        self.assertEqual(selection["metadata"]["leadBucket"], "nearTip")
        self.assertEqual(selection["metadata"]["leadHours"], 3.0)
        self.assertIsNotNone(selection["metadata"]["rejectionReason"])
        # Artifact carries C13/C14 handoff contract and pending manifest.
        for key in ("productVersion", "cdfVersion", "evidenceContractVersion",
                    "ledgerVersion", "fitManifestVersion", "fitManifest",
                    "ledger"):
            self.assertIn(key, artifact)
        manifest = artifact["fitManifest"]
        self.assertEqual(manifest["manifestVersion"],
                         evidence.FIT_MANIFEST_VERSION)
        self.assertEqual(manifest["membership"]["uniqueOutcomes"], 0)
        self.assertEqual(manifest["membership"]["rowCount"], 0)
        self.assertEqual(manifest["fitCutoff"], artifact["fitCutoff"])
        self.assertFalse(manifest["activationAllowed"])
        self.assertTrue(manifest["membership"]["membershipDigest"])


class LeadFitDefectIsolationTest(unittest.TestCase):
    def _assert_defect(self, case, expected_reason, *,
                       fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE,
                       weights=None, diagnostic_mode=False):
        ledger = case_ledger([case], fit_cutoff=fit_cutoff,
                             available_at=available_at, weights=weights,
                             diagnostic_mode=diagnostic_mode)
        entry = ledger["entries"][0]
        self.assertFalse(entry["structuralEligible"], expected_reason)
        self.assertFalse(entry["eligibleForAuthoritative"], expected_reason)
        if diagnostic_mode:
            self.assertFalse(entry["eligibleForDiagnostic"], expected_reason)
        self.assertIn(expected_reason, entry["reasons"])
        self.assertGreaterEqual(ledger["reasonCounts"].get(expected_reason, 0), 1)
        self.assertEqual(ledger["counts"]["authoritativeEligibleRows"], 0)
        return ledger, entry

    def test_genuine_structure_baseline_is_structurally_eligible_but_diagnostic(self):
        ledger = case_ledger([genuine_case()])
        entry = ledger["entries"][0]
        self.assertTrue(entry["structuralEligible"])
        self.assertTrue(entry["eligibleForDiagnostic"])
        self.assertFalse(entry["eligibleForAuthoritative"])
        self.assertEqual(entry["timingStatus"], "verified_actual")
        self.assertEqual(entry["timingAuthority"], "verified_schedule_revision")
        self.assertEqual(entry["leadHours"], 24.0)
        self.assertEqual(entry["bucket"], "nearTip")
        self.assertIn(entry["pitDerivation"],
                      {"recomputed", "recomputed_match"})
        self.assertEqual(entry["labelStatus"], "authoritative")
        self.assertEqual(ledger["counts"]["structuralEligibleRows"], 1)
        self.assertEqual(ledger["counts"]["authoritativeEligibleRows"], 0)
        self.assertFalse(ledger["authoritativeEligible"])
        self.assertFalse(ledger["activationAllowed"])
        self.assertTrue(ledger["diagnosticOnly"])
        self.assertEqual(ledger["maxInputAvailability"], SCHEDULE_KNOWN)

    def test_wrong_model_and_wrong_scoring_are_rejected_independently(self):
        self._assert_defect(
            finalize_case({**genuine_case(), "modelVersion": "wrong-model"}),
            "modelVersionMismatch")
        self._assert_defect(
            finalize_case({**genuine_case(), "scoringVersion": "wrong-scoring"}),
            "scoringVersionMismatch")
        # Persisted-refit-compatible: a scoring version that disagrees with its
        # own score policy weights is also rejected.
        case = genuine_case()
        case["scoringVersion"] = "s1"
        finalize_case(case)
        self._assert_defect(case, "scoringPolicyMismatch")

    def test_positive_lead_inconsistent_with_timestamps_rejected(self):
        case = genuine_case()
        case["leadHours"] = 3.0
        ledger, entry = self._assert_defect(case, "leadHoursMismatch")
        self.assertEqual(ledger["legacyExcludedCounts"]["invalidLead"], 1)
        # Bucket must match the recomputed lead too.
        case = genuine_case()
        case["bucket"] = "fivePlusDays"
        self._assert_defect(case, "bucketMismatch")

    def test_equal_and_after_tipoff_forecasts_rejected(self):
        equal = genuine_case(issued_at=TIPOFF, tipoff=TIPOFF,
                             outcome_known_at=OUTCOME_AVAIL)
        _, equal_entry = self._assert_defect(equal, "leadNotPositive")
        self.assertIsNone(equal_entry["leadHours"])
        after = genuine_case(
            issued_at="2026-11-02T01:00:00+00:00", tipoff=TIPOFF)
        self._assert_defect(after, "leadNotPositive")

    def test_missing_outcome_availability_rejected(self):
        case = genuine_case(outcome_known_at=None)
        case["labelAvailableAt"] = None
        self._assert_defect(case, "missingOutcomeAvailability")
        # Explicitly marked production-only gap; no eligibility is inferred
        # from a caller-supplied timing/label claim.
        ledger = case_ledger([case], diagnostic_mode=True)
        self.assertFalse(ledger["entries"][0]["structuralEligible"])
        self.assertFalse(ledger["authoritativeEligible"])

    def test_outcome_available_after_exact_fit_cutoff_before_publication_rejected(self):
        cutoff = "2026-11-10T12:00:00.123456+00:00"
        case = genuine_case(outcome_known_at="2026-11-10T12:00:00.123457+00:00")
        case["labelAvailableAt"] = case["outcomeKnownAt"]
        ledger, entry = self._assert_defect(
            case, "knownAfterFitCutoff", fit_cutoff=cutoff,
            available_at="2026-11-11T00:00:00+00:00")
        self.assertIn("knownAfterAvailability",
                      entry["reasons"])
        self.assertEqual(ledger["legacyExcludedCounts"]["knownAfterAvailability"], 1)
        # Same UTC date but after an exact timestamp cutoff is rejected; the
        # old date-only comparison incorrectly admitted it.
        same_day = genuine_case(outcome_known_at="2026-11-10T18:00:00+00:00")
        same_day["labelAvailableAt"] = same_day["outcomeKnownAt"]
        self._assert_defect(
            same_day, "knownAfterFitCutoff",
            fit_cutoff="2026-11-10T12:00:00+00:00",
            available_at="2026-11-11T00:00:00+00:00")
        # Exact equality is inclusive and structurally eligible.
        exact = genuine_case(outcome_known_at=cutoff)
        exact["labelAvailableAt"] = cutoff
        exact_ledger = case_ledger(
            [exact], fit_cutoff=cutoff, available_at="2026-11-11T00:00:00+00:00")
        self.assertTrue(exact_ledger["entries"][0]["structuralEligible"])

    def test_invalid_out_of_range_and_unbound_pit_rejected(self):
        for bad in (-0.01, 1.01, "not-a-number", True, float("nan")):
            case = genuine_case()
            case["pit"] = bad
            self._assert_defect(case, "invalidPit")
        # Valid-looking PIT that disagrees with saved draws + verified actual
        # and has no derivation proof is rejected.
        case = genuine_case()
        case["pit"] = min(0.99, float(case["pit"]) + 0.01)
        self._assert_defect(case, "pitMismatch")
        # Invalid jitter is rejected.
        case = genuine_case()
        case["pitJitter"] = 1.5
        self._assert_defect(case, "invalidPitJitter")
        # Independently verified stored PIT plus exact proof is accepted.
        case = genuine_case()
        recomputed = float(case["pit"])
        supplied = min(0.99, recomputed + 0.005)
        case["pit"] = supplied
        case["pitProof"] = {
            "formula": evidence.PIT_DERIVATION,
            "derivationVerified": True,
            "drawsHash": case["distributionHash"],
            "actual": case["authoritativeFpts"],
            "jitter": case["pitJitter"],
            "pit": supplied,
            "recomputedPit": recomputed,
        }
        ledger = case_ledger([case])
        entry = ledger["entries"][0]
        self.assertTrue(entry["structuralEligible"])
        self.assertEqual(entry["pit"], supplied)
        self.assertEqual(entry["pitDerivation"], "verified_stored_proof")

    def test_mutated_score_or_forecast_hash_rejected(self):
        case = genuine_case()
        case["distributionHash"] = "0" * 64
        self._assert_defect(case, "distributionHashMismatch")
        case = genuine_case()
        case["forecastRevisionHash"] = "f" * 64
        self._assert_defect(case, "forecastHashMismatch")
        # Mutating saved draws without updating either hash is detected.
        case = genuine_case()
        case["draws"] = list(case["draws"])
        case["draws"][0] += 1.0
        ledger = case_ledger([case])
        entry = ledger["entries"][0]
        self.assertFalse(entry["structuralEligible"])
        self.assertTrue({"distributionHashMismatch", "forecastHashMismatch"}
                        & set(entry["reasons"]))

    def test_fixture_markers_propagate_and_override_verifier(self):
        case = genuine_case()
        case.update({
            "contractFixtureOnly": True,
            "evidenceKind": "real",
            "provenance": {
                "realEvidence": True,
                "source": "c13_contract_fixture_builder",
            },
        })
        ledger = lc.ledger_from_cases(
            [case], model_version=MODEL, scoring_version=SCORING,
            fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE,
            scoring_weights=WEIGHTS, league=LEAGUE,
            validation_mode="production",
            requested_evidence_kind="real",
            source_verifier=lambda binding: {"verified": True,
                                             "reason": "mock verifier"})
        self.assertFalse(ledger["authoritativeEligible"])
        self.assertFalse(ledger["activationAllowed"])
        self.assertTrue(ledger["diagnosticOnly"])
        self.assertTrue(ledger["markers"])
        self.assertTrue(ledger["blockers"])
        self.assertIn("synthetic_real_evidence_conflict", ledger["blockers"])
        entry = ledger["entries"][0]
        self.assertEqual(entry["evidenceDisposition"]["evidenceKind"],
                         "contract_fixture")
        self.assertFalse(entry["eligibleForAuthoritative"])

    def test_unverified_discipline_partial_final_dnp_and_expired_distributions(self):
        weights = {"pts": 1.0, "tf": -0.5, "ff": -1.0}
        case = genuine_case(weights=weights)
        case.update({
            "labelStatus": "provisional",
            "labelEligibility": "provisional_diagnostic",
            "authoritative": False,
            "provisional": True,
            "diagnosticOnly": True,
            "scoringEvidenceStatus": "provisional_unverified_discipline",
            "gradeAvailability": "provisional_summary_only",
            "disciplineRequired": True,
            "disciplineVerified": False,
            "authoritativeFpts": None,
            "provisionalFpts": 22.5,
        })
        self._assert_defect(case, "unverifiedDiscipline", weights=weights)
        # Missing discipline flag even with an authoritative claim is rejected.
        case = genuine_case(weights=weights)
        case["disciplineVerified"] = False
        self._assert_defect(case, "unverifiedDiscipline", weights=weights)
        # Partial final outcome (missing required box input) stays pending.
        case = genuine_case()
        case.update({
            "labelStatus": "pending",
            "labelEligibility": "pending_unknown_incomplete",
            "authoritative": False,
            "pending": True,
            "resultState": "unknown_incomplete",
            "missingInputs": ["fgm"],
            "authoritativeFpts": None,
        })
        self._assert_defect(case, "partialFinal")
        # Documented DNP/nonappearance is excluded, never zero-scored.
        case = genuine_case()
        case.update({
            "labelStatus": "excluded_nonappearance",
            "labelEligibility": "excluded_nonappearance",
            "excludedNonappearance": True,
            "authoritative": False,
            "resultState": "verified_dnp",
            "authoritativeFpts": None,
        })
        self._assert_defect(case, "nonAppearanceDnp")
        # Expired distribution evidence is rejected.
        case = genuine_case()
        case["drawsExpired"] = True
        self._assert_defect(case, "expiredOrEmptyDraws")
        case = genuine_case()
        case["draws"] = []
        self._assert_defect(case, "expiredOrEmptyDraws")

    def test_duplicate_outcome_aliases_dedup_by_canonical_outcome(self):
        cases = []
        for index in range(24):
            for alias in ("alias-a", "alias-b"):
                case = genuine_case(
                    player=f"p{index}", game=f"g{index}",
                    outcome_key=f"{alias}-{index}")
                # Same canonical outcome, different supplied alias string.
                cases.append(case)
        ledger = case_ledger(cases)
        self.assertEqual(ledger["counts"]["inputRows"], 48)
        self.assertEqual(ledger["counts"]["diagnosticEligibleRows"], 48)
        self.assertEqual(ledger["counts"]["duplicateOutcomeRows"], 24)
        self.assertEqual(ledger["counts"]["outcomeAliasMismatch"], 24)
        self.assertEqual(ledger["counts"]["uniqueDiagnosticOutcomes"], 24)
        self.assertEqual(len({entry["outcomeKey"]
                              for entry in ledger["diagnosticEntries"]}), 24)
        for entry in ledger["diagnosticEntries"]:
            self.assertNotIn("alias-", entry["outcomeKey"])
        artifact = lc.fit_lead_artifact(
            [], model_version=MODEL, scoring_version=SCORING,
            fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE,
            active=True, diagnostic_mode=True, ledger=ledger,
            scoring_weights=WEIGHTS, league=LEAGUE)
        near = artifact["buckets"]["nearTip"]
        self.assertEqual(near["sampleSizes"]["fitOutcomes"], 24)
        self.assertFalse(near["fitSupported"])
        self.assertFalse(near["supported"])
        self.assertEqual(near["fallbackReason"], lc.FALLBACK_SPARSE_BUCKET)
        self.assertFalse(artifact["authoritativeEligible"])
        self.assertTrue(artifact["diagnosticOnly"])

    def test_cutoff_precision_available_at_and_forecast_known_timing(self):
        # datetime fit cutoff preserves microseconds instead of truncating to date.
        cutoff_dt = datetime(2026, 11, 30, 12, 0, 0, 123456, tzinfo=timezone.utc)
        norm = evidence.normalize_cutoff(cutoff_dt)
        self.assertEqual(norm["boundary"],
                         "2026-11-30T12:00:00.123456+00:00")
        self.assertFalse(norm["dateOnly"])
        self.assertEqual(norm["semantics"], "inclusive_utc_timestamp")
        # Date-only uses a conservative inclusive end-of-UTC-day boundary.
        date_norm = evidence.normalize_cutoff("2026-11-30")
        self.assertTrue(date_norm["dateOnly"])
        self.assertEqual(date_norm["boundary"],
                         "2026-11-30T23:59:59.999999+00:00")
        self.assertEqual(date_norm["semantics"], "inclusive_end_of_utc_day")
        # availableAt before fit cutoff is rejected for both ledger and fit.
        with self.assertRaises(ValueError):
            case_ledger([genuine_case()], fit_cutoff=FIT_CUTOFF,
                        available_at="2026-11-10T11:59:59+00:00")
        with self.assertRaises(ValueError):
            lc.fit_lead_artifact(
                [genuine_case()], model_version=MODEL,
                scoring_version=SCORING, fit_cutoff=FIT_CUTOFF,
                available_at="2026-11-10T11:59:59+00:00",
                diagnostic_mode=True)
        # Forecast saved/known after the actual fit cutoff is rejected even if
        # it precedes artifact publication.
        case = genuine_case()
        case["forecastAvailableAt"] = "2026-11-10T12:00:01+00:00"
        self._assert_defect(case, "forecastKnownAfterFitCutoff")
        # Input availability after the cutoff is flagged (tail revision known
        # after cutoff is not consumed).
        late = genuine_case(
            schedule_known_from="2026-11-10T12:00:01+00:00")
        ledger, entry = self._assert_defect(
            late, "timingKnownAfterFitCutoff")
        self.assertIn("maxInputAvailabilityAfterFitCutoff", entry["reasons"])
        # artifact validation rejects availableAt before fitCutoff and a
        # manifest maxInputAvailability after cutoff.
        artifact = lc.fit_lead_artifact(
            [genuine_case()], model_version=MODEL,
            scoring_version=SCORING, fit_cutoff=FIT_CUTOFF,
            available_at=AVAILABLE, active=False, diagnostic_mode=True,
            ledger=case_ledger([genuine_case()]))
        self.assertTrue(lc.validate_artifact(artifact)["valid"])
        tampered = copy.deepcopy(artifact)
        tampered["availableAt"] = "2026-11-10T00:00:00+00:00"
        tampered["fitManifest"]["availableAt"] = tampered["availableAt"]
        tampered["ledger"]["availableAt"] = tampered["availableAt"]
        identity = {key: value for key, value in tampered.items()
                    if key != "calibrationVersion"}
        tampered["calibrationVersion"] = (
            f"{lc.VERSION_PREFIX}:{lc._digest(identity)[:16]}")
        # fitManifest membership digest doesn't include availableAt; digest valid.
        self.assertFalse(lc.validate_artifact(tampered)["valid"])
        tampered_max = copy.deepcopy(artifact)
        tampered_max["fitManifest"]["maxInputAvailability"] = (
            "2026-11-10T12:00:01+00:00")
        membership = tampered_max["fitManifest"]["membership"]
        membership["membershipDigest"] = evidence.digest({
            key: value for key, value in membership.items()
            if key != "membershipDigest"})
        # ledgerHash is unaffected; recompute artifact version.
        identity = {key: value for key, value in tampered_max.items()
                    if key != "calibrationVersion"}
        tampered_max["calibrationVersion"] = (
            f"{lc.VERSION_PREFIX}:{lc._digest(identity)[:16]}")
        result = lc.validate_artifact(tampered_max)
        self.assertFalse(result["valid"])
        self.assertEqual(result["reason"], lc.FALLBACK_ARTIFACT_CUTOFF)


class LeadFitGenuineStructureDBTest(unittest.TestCase):
    def _build_db(self, *, with_final_coverage=True):
        tmp = tempdir()
        self.addCleanup(tmp.cleanup)
        db = connect(Path(tmp.name) / "c13.db")
        self.addCleanup(db.close)
        weights = dict(WEIGHTS)
        scoring = scoring_version(weights)
        games = []
        rows = []
        forecasts = {}
        for day_index in range(6):
            day = (date(2026, 11, 1) + timedelta(days=day_index)).isoformat()
            game_id = f"g{day_index + 1}"
            tipoff = f"{day}T23:00:00+00:00"
            issued = (datetime.fromisoformat(tipoff)
                      - timedelta(hours=24)).isoformat()
            games.append({
                "gameId": game_id, "week": day_index + 1, "date": day,
                "tipoff": tipoff, "home": "DEN", "away": "LAL",
                "homeTeamId": "1", "awayTeamId": "2",
            })
            for player_index in range(8):
                player = f"p{day_index * 8 + player_index + 1}"
                points = 16 + ((day_index + player_index) % 7) * 3
                row = outcome_body(
                    player=player, game=game_id, day=day, points=points)
                row["team"] = "1" if player_index < 4 else "2"
                row["opponent"] = "2" if player_index < 4 else "1"
                row["disciplineVerified"] = True
                rows.append(row)
                draws = [float(points + offset)
                         for offset in (-9, -6, -3, 0, 3, 6, 9, 2, -2, 12)]
                forecasts.setdefault(player, []).append({
                    "gameId": game_id, "date": day, "week": day_index + 1,
                    "tipoff": tipoff, "issuedAt": issued,
                    "forecastBasis": "assumes_playing",
                    "forecastId": f"f-{game_id}-{player}",
                    "_draws": draws,
                })
            # Snapshot per game/date containing all eight players.
            snapshot = {
                "leagueId": LEAGUE, "rosterId": ROSTER, "issuedAt": issued,
                "modelVersion": MODEL, "scoringVersion": scoring,
                "scoringWeights": weights,
                "roster": [{"playerId": f"p{day_index * 8 + j + 1}"}
                           for j in range(8)],
                "forecasts": {
                    player: [game] for player, items in forecasts.items()
                    for game in items if game["gameId"] == game_id
                },
            }
            db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                       (LEAGUE, ROSTER, issued, pack(snapshot)))
            # Remove snapshot-player entries after packaging to keep per-game map.
        # The loop above builds per-game forecast maps; rebuild snapshots
        # cleanly (the comprehension above only included matching game rows).
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": games},
            known_from="2026-10-01T00:00:00+00:00", season="2026")
        _save_appearances(db, rows, "2026-11-07T10:00:00+00:00")
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                {**game, "verifiedTipoff": game["tipoff"],
                 "verifiedTipoffSource": "nba_official_record"}
                for game in games
            ]}, source="nba_official_record",
            known_from="2026-11-07T13:00:00+00:00", season="2026")
        if with_final_coverage:
            fc.record_archive_success(
                db, season=2026, rows=rows, team_rows=[],
                closing_evidence=[], now="2026-11-07T12:00:00+00:00",
                available_partitions=["player_game_logs", "team_game_logs"],
                required_partitions=["player_game_logs", "team_game_logs"],
                missing_partitions=[])
        db.commit()
        return db, scoring, weights, rows

    def test_canonical_db_ledger_fit_tuning_validation_and_selection(self):
        db, scoring, weights, rows = self._build_db()
        # Ensure snapshot contents were built per game, not cumulative.
        ledger = lc.build_lead_fit_ledger(
            db, LEAGUE, model_version=MODEL, scoring_version=scoring,
            fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE,
            scoring_weights=weights, roster=ROSTER,
            validation_mode="contract_fixture")
        self.assertEqual(ledger["source"], "saved_revision_db")
        self.assertEqual(ledger["counts"]["inputRows"], 48)
        self.assertEqual(ledger["counts"]["structuralEligibleRows"], 48)
        self.assertEqual(ledger["counts"]["diagnosticEligibleRows"], 48)
        self.assertEqual(ledger["counts"]["authoritativeEligibleRows"], 0)
        self.assertEqual(ledger["counts"]["uniqueDiagnosticOutcomes"], 48)
        self.assertFalse(ledger["authoritativeEligible"])
        self.assertTrue(ledger["diagnosticOnly"])
        self.assertTrue(ledger["structuralValidationOnly"])
        self.assertEqual(ledger["maxInputAvailability"],
                         "2026-11-07T13:00:00+00:00")
        self.assertNotIn("knownAfterFitCutoff", ledger["reasonCounts"])
        for entry in ledger["entries"]:
            self.assertTrue(entry["structuralEligible"])
            self.assertEqual(entry["timingAuthority"],
                             "verified_schedule_revision")
            self.assertEqual(entry["pitDerivation"], "recomputed")
            self.assertEqual(entry["labelStatus"], "authoritative")
            self.assertTrue(entry["outcomeRevisionId"])
            self.assertTrue(entry["outcomeRevisionHash"])
            self.assertTrue(entry["forecastRevisionHash"])
            self.assertTrue(entry["distributionHash"])
        # Production fit on the same saved rows is explicitly pending and has
        # zero real eligible rows (no independently verified source identity).
        production = lc.fit_lead_artifact(
            [], model_version=MODEL, scoring_version=scoring,
            fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE,
            active=True, scoring_weights=weights, league=LEAGUE,
            ledger=lc.build_lead_fit_ledger(
                db, LEAGUE, model_version=MODEL, scoring_version=scoring,
                fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE,
                scoring_weights=weights, roster=ROSTER))
        self.assertEqual(production["support"]["realEligibleRows"], 0)
        self.assertEqual(production["support"]["usableRows"], 0)
        self.assertFalse(production["authoritativeEligible"])
        self.assertFalse(production["buckets"]["nearTip"]["supported"])
        self.assertEqual(production["fitStatus"], lc.FIT_STATUS_PENDING)
        self.assertTrue(production["pending"])
        self.assertGreaterEqual(
            production["support"]["reasonCounts"].get(
                "independentlyVerifiedSourceIdentityRequired", 0), 48)
        # Explicit diagnostic/contract-fixture mode exercises artifact fit and
        # structural support while remaining non-authoritative.
        artifact = lc.fit_lead_artifact(
            [], model_version=MODEL, scoring_version=scoring,
            fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE, active=True,
            diagnostic_mode=True, ledger=ledger, scoring_weights=weights,
            league=LEAGUE)
        self.assertEqual(artifact["support"]["usableRows"], 48)
        self.assertEqual(artifact["support"]["uniqueOutcomes"], 48)
        self.assertFalse(artifact["authoritativeEligible"])
        self.assertFalse(artifact["productionEligible"])
        self.assertTrue(artifact["diagnosticOnly"])
        self.assertTrue(artifact["structuralValidationOnly"])
        self.assertFalse(artifact["activationAllowed"])
        self.assertEqual(artifact["fitStatus"], lc.FIT_STATUS_DIAGNOSTIC)
        near = artifact["buckets"]["nearTip"]
        self.assertTrue(near["fitSupported"])
        self.assertTrue(near["verifiedTimingSupported"])
        self.assertTrue(near["supported"])
        self.assertTrue(near["diagnosticSupported"])
        self.assertFalse(near["authoritativeSupported"])
        self.assertFalse(near["productionSupported"])
        self.assertEqual(near["sampleSizes"]["fitOutcomes"], 48)
        self.assertEqual(near["sampleSizes"]["fitBlocks"], 6)
        self.assertEqual(near["sampleSizes"]["verifiedTimingCases"], 48)
        # Threshold classification from verified outcomes (strict >).
        thresholds = replay.thresholds_from_fit(ledger["diagnosticEntries"])
        self.assertTrue(thresholds)
        probs = lc.threshold_probabilities(
            [20.0, 22.0, 22.0, 24.0], [22.0], strict=True)
        self.assertAlmostEqual(probs[0]["probability"], 0.25)
        metrics = lc.case_metrics([20.0, 22.0, 22.0, 24.0], 22.0,
                                  thresholds=[22.0])
        self.assertAlmostEqual(metrics["beatBrier"], 0.0625)
        # Manifest/ledger immutable membership and deterministic versioning.
        manifest = artifact["fitManifest"]
        self.assertEqual(manifest["productVersion"], lc.PRODUCT_VERSION)
        self.assertEqual(manifest["cdfVersion"], lc.CDF_VERSION)
        self.assertEqual(manifest["membership"]["rowCount"], 48)
        self.assertEqual(len(manifest["membership"]["outcomeKeys"]), 48)
        self.assertEqual(len(manifest["membership"]["entryHashes"]), 48)
        self.assertEqual(manifest["maxInputAvailability"],
                         "2026-11-07T13:00:00+00:00")
        repeat = lc.fit_lead_artifact(
            [], model_version=MODEL, scoring_version=scoring,
            fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE, active=True,
            diagnostic_mode=True, ledger=ledger, scoring_weights=weights,
            league=LEAGUE)
        self.assertEqual(repeat["calibrationVersion"],
                         artifact["calibrationVersion"])
        self.assertEqual(repeat["fitManifest"], artifact["fitManifest"])
        # Validation and C14 selection: production rejects diagnostic artifact;
        # explicit diagnostic selector applies the structural candidate map.
        validation = lc.validate_artifact(
            artifact, model_version=MODEL, scoring_version=scoring,
            origin="2026-11-11T00:00:00Z", target_date="2026-11-12")
        self.assertTrue(validation["valid"], validation)
        self.assertFalse(validation["authoritativeEligible"])
        self.assertTrue(validation["diagnosticOnly"])
        prod_selection = lc.select_calibration(
            artifact, issued_at="2026-11-11T00:00:00Z",
            tipoff="2026-11-12T00:00:00Z",
            pooled_cdf=artifact["pooledCdf"], model_version=MODEL,
            scoring_version=scoring)
        self.assertFalse(prod_selection["metadata"]["candidateApplied"])
        self.assertEqual(prod_selection["metadata"]["fallbackReason"],
                         lc.FALLBACK_ARTIFACT_DIAGNOSTIC)
        self.assertEqual(prod_selection["cdf"], artifact["pooledCdf"])
        diag_selection = lc.select_calibration(
            artifact, issued_at="2026-11-11T00:00:00Z",
            tipoff="2026-11-12T00:00:00Z",
            pooled_cdf=artifact["pooledCdf"], model_version=MODEL,
            scoring_version=scoring, diagnostic_mode=True)
        self.assertTrue(diag_selection["metadata"]["candidateApplied"])
        self.assertTrue(diag_selection["metadata"]["diagnosticOnly"])
        self.assertEqual(diag_selection["metadata"]["calibrationVersion"],
                         artifact["calibrationVersion"])
        self.assertEqual(diag_selection["metadata"]["leadBucket"], "nearTip")
        self.assertEqual(diag_selection["cdf"], near["cdf"])
        # Production validation/evaluation uses the same authoritative policy:
        # no authoritative sample is silently substituted in diagnostic mode.
        comparison = lc.compare_arms(
            [], artifact["pooledCdf"], artifact,
            scoring_version=scoring, model_version=MODEL,
            diagnostic_mode=True, evaluation_cutoff="2026-11-12T00:00:00Z",
            ledger=ledger, thresholds=thresholds, resamples=20)
        self.assertEqual(comparison["caseCounts"]["overall"], 48)
        self.assertTrue(comparison["evidence"]["diagnosticOnly"])
        self.assertFalse(comparison["evidence"]["authoritativeEligible"])
        # Tuning operates in labelled diagnostic mode using the same ledger
        # policy; no candidate is activatable or promoted.
        tune_cases = [
            genuine_case(
                player=f"tune{i}", game=f"tg{i}",
                target_date="2026-11-12",
                issued_at="2026-11-11T23:00:00+00:00",
                tipoff="2026-11-12T23:00:00+00:00",
                outcome_known_at="2026-11-13T10:00:00+00:00",
                completion_known_from="2026-11-13T12:00:00+00:00",
                schedule_known_from="2026-11-13T13:00:00+00:00")
            for i in range(12)
        ]
        tune_ledger = case_ledger(
            tune_cases, fit_cutoff="2026-11-14T12:00:00+00:00",
            available_at="2026-11-15T00:00:00+00:00")
        tuning = lc.tune_lead_calibration(
            [], [], model_version=MODEL, scoring_version=scoring,
            fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE,
            evaluation_cutoff="2026-11-14T12:00:00+00:00",
            diagnostic_mode=True, ledger=ledger, tune_ledger=tune_ledger,
            prior_grid=(50, 100), shrinkage_grid=(0.5, 1.0),
            bandwidth_grid=(None,), thresholds=thresholds,
            scoring_weights=weights, league=LEAGUE)
        self.assertEqual(len(tuning["candidates"]), 4)
        self.assertTrue(tuning["diagnosticOnly"])
        self.assertFalse(tuning["authoritativeEligible"])
        self.assertFalse(tuning["productionEligible"])
        self.assertFalse(tuning["activationAllowed"])
        self.assertFalse(tuning["selected"]["artifact"]["authoritativeEligible"])
        self.assertFalse(tuning["selected"]["artifact"]["activationAllowed"])
        self.assertTrue(tuning["selected"]["artifact"]["diagnosticOnly"])
        # Structural-only selection eligibility cannot be granted by simply
        # asserting active on an artifact.
        self.assertFalse(artifact["activationAllowed"])
        # Missing final coverage keeps explicit pending (main-like case).
        db2, scoring2, weights2, _ = self._build_db(with_final_coverage=False)
        pending_ledger = lc.build_lead_fit_ledger(
            db2, LEAGUE, model_version=MODEL, scoring_version=scoring2,
            fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE,
            scoring_weights=weights2, roster=ROSTER,
            validation_mode="contract_fixture")
        self.assertEqual(pending_ledger["counts"]["structuralEligibleRows"], 0)
        self.assertEqual(pending_ledger["counts"]["diagnosticEligibleRows"], 0)
        self.assertFalse(pending_ledger["authoritativeEligible"])
        self.assertTrue(pending_ledger["blockers"])
        pending_artifact = lc.fit_lead_artifact(
            [], model_version=MODEL, scoring_version=scoring2,
            fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE, active=True,
            diagnostic_mode=True, ledger=pending_ledger,
            scoring_weights=weights2, league=LEAGUE)
        self.assertEqual(pending_artifact["support"]["usableRows"], 0)
        self.assertFalse(pending_artifact["buckets"]["nearTip"]["supported"])
        self.assertTrue(pending_artifact["diagnosticOnly"])
        self.assertFalse(pending_artifact["authoritativeEligible"])
        pending_selection = lc.select_calibration(
            pending_artifact, issued_at="2026-11-11T00:00:00Z",
            tipoff="2026-11-12T00:00:00Z",
            pooled_cdf=pending_artifact["pooledCdf"],
            model_version=MODEL, scoring_version=scoring2)
        self.assertFalse(pending_selection["metadata"]["candidateApplied"])
        pending_tuning = lc.tune_lead_calibration(
            [], [], model_version=MODEL, scoring_version=scoring2,
            fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE,
            evaluation_cutoff="2026-11-12T00:00:00Z",
            diagnostic_mode=False, ledger=pending_ledger,
            tune_ledger=pending_ledger, prior_grid=(50,),
            shrinkage_grid=(0.5,), bandwidth_grid=(None,),
            scoring_weights=weights2, league=LEAGUE)
        self.assertEqual(pending_tuning["selected"]["mode"], "pooled")
        self.assertFalse(pending_tuning["activationAllowed"])
        self.assertFalse(pending_tuning["authoritativeEligible"])


    def test_build_ledger_dispatcher_and_release_proof_contract(self):
        ledger = lc.build_lead_fit_ledger(
            cases=[genuine_case()], model_version=MODEL,
            scoring_version=SCORING, fit_cutoff=FIT_CUTOFF,
            available_at=AVAILABLE, scoring_weights=WEIGHTS, league=LEAGUE,
            validation_mode="contract_fixture")
        self.assertEqual(ledger["counts"]["structuralEligibleRows"], 1)
        self.assertEqual(ledger["source"], "cases")
        artifact = lc.fit_lead_artifact(
            [], model_version=MODEL, scoring_version=SCORING,
            fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE, active=True,
            diagnostic_mode=True, ledger=ledger, scoring_weights=WEIGHTS,
            league=LEAGUE)
        # Active=True never activates in production; a diagnostic artifact is
        # rejected even if it carries release-like fields.
        self.assertEqual(artifact["fitStatus"], lc.FIT_STATUS_DIAGNOSTIC)
        self.assertFalse(artifact["activationAllowed"])
        self.assertTrue(artifact["cacheKeyComponents"]["ledgerHash"])
        # Release proof validation is bound to the exact immutable artifact.
        fake = {
            "authoritativeEligible": True, "productionEligible": True,
            "diagnosticOnly": False, "structuralValidationOnly": False,
            "activationAllowed": False, "calibrationVersion": "lead-rank-v2:abc",
            "productVersion": lc.PRODUCT_VERSION,
            "fitManifestVersion": lc.FIT_MANIFEST_VERSION,
            "fitManifest": {"ledgerHash": "ledgerhash"},
        }
        proof = {
            "approved": True, "approvedBy": "reviewer",
            "approvedAt": "2026-11-11T00:00:00+00:00",
            "calibrationVersion": "lead-rank-v2:abc",
            "ledgerHash": "ledgerhash",
            "productVersion": lc.PRODUCT_VERSION,
            "fitManifestVersion": lc.FIT_MANIFEST_VERSION,
            "gatePassed": True,
        }
        self.assertTrue(lc._validate_release_proof(fake, proof)["valid"])
        for bad in (
                None,
                {**proof, "approved": False},
                {**proof, "calibrationVersion": "other"},
                {**proof, "ledgerHash": "other"},
                {**proof, "gatePassed": False},
                {**proof, "approvedBy": ""},
                {**proof, "approvedAt": "not-a-time"},
                {**proof, "approvedAt": None}):
            self.assertFalse(lc._validate_release_proof(fake, bad)["valid"])

    def test_c09_grading_evidence_resolver_mismatch_blocks_fit_rows(self):
        from unittest import mock
        from . import final_resolution
        db, scoring, weights, _rows = self._build_db()
        blocking = {
            "appearance": {"revisionId": "rev-c09", "bodySha256": "hash-c09"},
            "gradingAllowed": False,
            "blockKind": "pending",
            "reason": "coverage_appearance_revision_mismatch",
            "mismatch": {"reason": "coverage_appearance_revision_mismatch"},
            "resultState": "missing_final",
            "gradeAvailability": "pending_missing_final",
            "scoringEvidenceStatus": "not_evaluated",
        }
        with mock.patch.object(final_resolution, "resolve_grading_evidence_at",
                               return_value=blocking, create=True):
            ledger = lc.build_lead_fit_ledger(
                db, LEAGUE, model_version=MODEL, scoring_version=scoring,
                fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE,
                scoring_weights=weights, roster=ROSTER,
                validation_mode="contract_fixture")
        self.assertEqual(ledger["counts"]["structuralEligibleRows"], 0)
        self.assertGreaterEqual(ledger["reasonCounts"].get("completionBlocked", 0), 48)
        self.assertGreaterEqual(ledger["reasonCounts"].get("pendingFinal", 0), 48)
        self.assertFalse(ledger["authoritativeEligible"])

    def test_c10a_style_nested_target_label_consumed(self):
        case = genuine_case()
        label_keys = (
            "labelStatus", "labelEligibility", "authoritative",
            "gradeAvailability", "scoringEvidenceStatus",
            "disciplineRequired", "disciplineVerified", "authoritativeFpts",
            "labelValue", "labelContractVersion", "caseLabelContractVersion",
            "completionCheck", "labelRevisionId", "labelRevisionHash",
            "labelAvailableAt", "fitInformationCutoff",
            "fitInformationCutoffDateOnly", "fitInformationCutoffAuthoritative",
            "resultState", "outcomeRevisionId", "outcomeRevisionHash",
        )
        nested = {key: case.pop(key) for key in label_keys if key in case}
        nested["predictionOrigin"] = case["issuedAt"]
        case["targetLabel"] = nested
        case["caseId"] = "origin|2026-11-01|p1|g1"
        ledger = case_ledger([case])
        entry = ledger["entries"][0]
        self.assertTrue(entry["structuralEligible"])
        self.assertEqual(entry["labelStatus"], "authoritative")
        self.assertEqual(entry["outcomeKnownAt"], OUTCOME_AVAIL)
        self.assertIn(entry["pitDerivation"],
                      {"recomputed", "recomputed_match"})


if __name__ == "__main__":
    unittest.main()
