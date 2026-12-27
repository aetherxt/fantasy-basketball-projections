"""D04a acceptance tests: exact zero in canonical weekly metric verification.

All databases and manifests are synthetic temporary contract fixtures built
with the existing C04 helpers.  The authoritative resolver result injected at
the validator boundary is a structural test seam used to isolate metric
validation; it is not real evidence and never confers activation authority.
"""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from . import ml_ensemble_a10b as a10b
from . import test_c04_weekly_gate_binding as c04
from . import test_d04b_weekly_release_verdict as d04b
from . import weekly_gate as wg

ALL_MISS_GAMES = (
    {"gameId": "g1", "tipoff": c04.TIP1, "date": "2026-12-12", "week": 8,
     "baselineDraws": [10, 20, 20, 30], "candidateDraws": [10, 20],
     "pts": 10, "known": "2026-12-13T06:00:00+00:00"},
    {"gameId": "g2", "tipoff": c04.TIP2, "date": "2026-12-13", "week": 8,
     "baselineDraws": [20, 40], "candidateDraws": [10, 20],
     "pts": 10, "known": "2026-12-14T06:00:00+00:00"},
)
EQUAL_ERROR_GAMES = (
    {"gameId": "g1", "tipoff": c04.TIP1, "date": "2026-12-12", "week": 8,
     "baselineDraws": [10, 20, 20, 30],
     "candidateDraws": [10, 20, 20, 30],
     "pts": 25, "known": "2026-12-13T06:00:00+00:00"},
    {"gameId": "g2", "tipoff": c04.TIP2, "date": "2026-12-13", "week": 8,
     "baselineDraws": [20, 40], "candidateDraws": [20, 40],
     "pts": 25, "known": "2026-12-14T06:00:00+00:00"},
)


def _authoritative_seam(fixture, result):
    """Exercise the metric validator using a controlled resolver seam."""
    resolution = wg.resolve_reference_manifest(
        fixture["manifest"], evidence_kind="synthetic_fixture",
        base_dir=fixture["tmp"])
    auth_resolution = d04b._promote_real_resolution(resolution)
    for key in ("evidenceDisposition", "evidenceDispositionFull"):
        auth_resolution[key] = copy.deepcopy(d04b.CLEAN_DISPOSITION)
    with mock.patch.object(
            wg, "resolve_reference_manifest", return_value=auth_resolution):
        summary = wg.evaluate_reference_manifest(
            fixture["manifest"], evidence_kind="real", base_dir=fixture["tmp"])
    # The structural seam may alter the verdict, but never the metrics.
    if summary.get("metrics") != result.get("metrics"):
        raise AssertionError("fixture metric arithmetic changed at the resolver seam")
    return summary, auth_resolution


class D04aExactZeroWeeklyMetricsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _validate_at_seam(self, summary, resolution):
        with mock.patch.object(
                wg, "resolve_reference_manifest", return_value=resolution):
            return wg.validate_weekly_gate_summary(summary)

    def _assert_forged(self, summary, resolution, *,
                       message_contains=None):
        with self.assertRaises(wg.WeeklyGateResolutionError) as ctx:
            self._validate_at_seam(summary, resolution)
        self.assertEqual(ctx.exception.code,
                         "WEEKLY_GATE_FORGED_OR_UNBOUND_SUMMARY")
        if message_contains is not None:
            self.assertIn(message_contains, str(ctx.exception))
        return ctx.exception

    def test_perfect_zero_brier_and_calibration_survive_round_trip(self):
        fixture = c04.make_fixture(self.tmp / "perfect")
        result = c04._evaluate(fixture)
        self.assertTrue(result["evaluated"])
        self.assertTrue(result["passed"])
        self.assertFalse(result["partial"])
        self.assertEqual(result["metrics"]["meanBrier"], 0.0)
        self.assertEqual(result["metrics"]["meanCalibrationError"], 0.0)
        self.assertIsInstance(result["metrics"]["meanBrier"], float)
        # Diagnostic arithmetic never becomes real authority.
        self.assertFalse(result["fullEvidencePass"])
        self.assertFalse(result["verifiedProspectiveEvidence"])
        self.assertFalse(result["realEvidenceBound"])
        self.assertFalse(result["authoritativeEligible"])
        self.assertFalse(result["activationAllowed"])
        self.assertTrue(result["diagnosticOnly"])
        summary, resolution = _authoritative_seam(fixture, result)
        validation = self._validate_at_seam(summary, resolution)
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["realFullPass"])
        self.assertEqual(validation["eventCount"], 1)
        self.assertEqual(validation["canonicalEventSetSha256"],
                         result["binding"]["canonicalEventSetSha256"])
        # JSON summary round-trip keeps exact zero and the bound digests.
        round_trip = json.loads(json.dumps(summary, allow_nan=False))
        for key in ("meanBrier", "meanCalibrationError"):
            self.assertEqual(summary["metrics"][key], 0.0)
            self.assertEqual(round_trip["metrics"][key], 0.0)
            self.assertIsInstance(round_trip["metrics"][key], float)
        self.assertEqual(
            wg.sha256_canonical(round_trip["metrics"]),
            wg.sha256_canonical(summary["metrics"]))
        self.assertEqual(
            round_trip["binding"]["metricsSha256"],
            summary["binding"]["metricsSha256"])
        round_validation = self._validate_at_seam(round_trip, resolution)
        self.assertTrue(round_validation["valid"])
        self.assertTrue(round_validation["realFullPass"])
        # The same flagged summary cannot pass without the authoritative seam.
        with self.assertRaises(wg.WeeklyGateResolutionError) as ctx:
            wg.validate_weekly_gate_summary(summary)
        self.assertEqual(ctx.exception.code,
                         "WEEKLY_GATE_FORGED_OR_UNBOUND_SUMMARY")

    def test_all_miss_sample_zero_strict_beat_rate(self):
        fixture = c04.make_fixture(
            self.tmp / "all-miss", games=ALL_MISS_GAMES)
        result = c04._evaluate(fixture)
        self.assertTrue(result["evaluated"])
        self.assertTrue(result["passed"])
        self.assertFalse(result["partial"])
        metrics = result["metrics"]
        self.assertEqual(metrics["observedStrictBeatRate"], 0.0)
        self.assertEqual(metrics["meanSavedProbability"], 0.0)
        self.assertEqual(metrics["meanBrier"], 0.0)
        self.assertEqual(metrics["meanCalibrationError"], 0.0)
        self.assertGreater(metrics["baselineMeanBrier"], 0.0)
        self.assertGreater(metrics["baselineMeanCalibrationError"], 0.0)
        summary, resolution = _authoritative_seam(fixture, result)
        round_trip = json.loads(json.dumps(summary, allow_nan=False))
        self.assertEqual(round_trip["metrics"]["observedStrictBeatRate"], 0.0)
        self.assertEqual(round_trip["metrics"]["meanSavedProbability"], 0.0)
        validation = self._validate_at_seam(round_trip, resolution)
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["realFullPass"])
        self.assertFalse(result["fullEvidencePass"])
        self.assertFalse(result["activationAllowed"])

    def test_equal_baseline_candidate_errors_zero_deterioration(self):
        fixture = c04.make_fixture(
            self.tmp / "equal", games=EQUAL_ERROR_GAMES)
        result = c04._evaluate(fixture)
        self.assertTrue(result["evaluated"])
        self.assertTrue(result["passed"])
        self.assertFalse(result["partial"])
        metrics = result["metrics"]
        self.assertEqual(metrics["brierDeterioration"], 0.0)
        self.assertEqual(metrics["calibrationErrorDeterioration"], 0.0)
        self.assertGreater(metrics["meanBrier"], 0.0)
        self.assertGreater(metrics["meanCalibrationError"], 0.0)
        for check in result["checks"].values():
            self.assertTrue(check["pass"])
            self.assertEqual(check["observedDeterioration"], 0.0)
        summary, resolution = _authoritative_seam(fixture, result)
        round_trip = json.loads(json.dumps(summary, allow_nan=False))
        self.assertEqual(
            round_trip["metrics"]["brierDeterioration"], 0.0)
        self.assertEqual(
            round_trip["metrics"]["calibrationErrorDeterioration"], 0.0)
        validation = self._validate_at_seam(round_trip, resolution)
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["realFullPass"])
        self.assertFalse(result["fullEvidencePass"])
        self.assertFalse(result["activationAllowed"])

    def test_missing_nonfinite_and_boolean_metrics_fail_closed(self):
        fixture = c04.make_fixture(self.tmp / "invalid")
        result = c04._evaluate(fixture)
        base_summary, resolution = _authoritative_seam(fixture, result)
        for key in result["metrics"]:
            with self.subTest(missing=key):
                summary = copy.deepcopy(base_summary)
                summary["metrics"].pop(key)
                self._assert_forged(
                    summary, resolution,
                    message_contains="metric set disagrees")
        for value in (None, float("nan"), float("inf"), float("-inf"),
                      "nan", "inf", True, False):
            with self.subTest(nonfinite=repr(value)):
                summary = copy.deepcopy(base_summary)
                summary["metrics"]["meanBrier"] = value
                self._assert_forged(
                    summary, resolution,
                    message_contains="missing/non-finite")
        for bad_metrics in (None, [], ["meanBrier", 0.0], "0.0"):
            with self.subTest(metrics=repr(bad_metrics)):
                summary = copy.deepcopy(base_summary)
                summary["metrics"] = bad_metrics
                self._assert_forged(
                    summary, resolution,
                    message_contains="metrics are missing or malformed")

    def test_tampered_metrics_tolerance_and_binding_checks_preserved(self):
        fixture = c04.make_fixture(self.tmp / "tamper")
        result = c04._evaluate(fixture)
        base_summary, resolution = _authoritative_seam(fixture, result)
        # Metric tolerance remains 1e-9, including around finite zero.
        within = copy.deepcopy(base_summary)
        within["metrics"]["meanSavedProbability"] = 1.0 + 5e-10
        within["metrics"]["meanBrier"] = 5e-10
        validation = self._validate_at_seam(within, resolution)
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["realFullPass"])
        for mutation in (
                {"meanSavedProbability": 1.0 + 1e-6},
                {"meanBrier": 0.5},
                {"meanCalibrationError": 1e-5},
                {"brierDeterioration": 1e-5},
                {"observedStrictBeatRate": 0.5}):
            with self.subTest(tampered=mutation):
                summary = copy.deepcopy(base_summary)
                summary["metrics"].update(mutation)
                self._assert_forged(
                    summary, resolution,
                    message_contains="disagrees with fresh canonical resolution")
        # Hash, event-set, identity and count binding checks are unchanged.
        summary = copy.deepcopy(base_summary)
        summary["binding"]["metricsSha256"] = "0" * 64
        summary["canonicalSummaryBinding"]["metricsSha256"] = "0" * 64
        self._assert_forged(
            summary, resolution,
            message_contains="binding field 'metricsSha256' disagrees")
        summary = copy.deepcopy(base_summary)
        summary["binding"]["canonicalEventSetSha256"] = "0" * 64
        summary["canonicalSummaryBinding"]["canonicalEventSetSha256"] = "0" * 64
        self._assert_forged(
            summary, resolution,
            message_contains="canonical event set digest disagrees")
        summary = copy.deepcopy(base_summary)
        summary["binding"]["sourceStoreSha256"] = "0" * 64
        summary["canonicalSummaryBinding"]["sourceStoreSha256"] = "0" * 64
        self._assert_forged(
            summary, resolution,
            message_contains="source store digest disagrees")
        summary = copy.deepcopy(base_summary)
        summary["binding"]["eventCount"] = 2
        summary["canonicalSummaryBinding"]["eventCount"] = 2
        self._assert_forged(
            summary, resolution,
            message_contains="binding field 'eventCount' disagrees")
        summary = copy.deepcopy(base_summary)
        summary["binding"]["decisionIds"] = ["other-decision"]
        summary["canonicalSummaryBinding"]["decisionIds"] = ["other-decision"]
        self._assert_forged(
            summary, resolution,
            message_contains="binding field 'decisionIds' disagrees")
        summary = copy.deepcopy(base_summary)
        summary["binding"]["evidenceRevisionIds"] = ["other-revision"]
        summary["canonicalSummaryBinding"]["evidenceRevisionIds"] = ["other-revision"]
        self._assert_forged(
            summary, resolution,
            message_contains="binding field 'evidenceRevisionIds' disagrees")
        # Full-pass claims still require a complete authoritative binding.
        summary = copy.deepcopy(base_summary)
        summary.pop("binding", None)
        summary.pop("canonicalSummaryBinding", None)
        self._assert_forged(
            summary, resolution,
            message_contains="without canonical summary binding")

    def test_package_level_weekly_consumer_preserves_zero_and_authority(self):
        fixture = c04.make_fixture(self.tmp / "consumer")
        result = a10b.evaluate_weekly_lock_in_events(
            fixture["manifest"], evidence_kind="synthetic_fixture",
            base_dir=str(fixture["tmp"]))
        self.assertTrue(result["evaluated"])
        self.assertTrue(result["passed"])
        self.assertFalse(result["partial"])
        self.assertEqual(result["metrics"]["meanBrier"], 0.0)
        self.assertEqual(result["metrics"]["meanCalibrationError"], 0.0)
        self.assertEqual(result["metrics"]["observedStrictBeatRate"], 1.0)
        self.assertFalse(result["fullEvidencePass"])
        self.assertFalse(result["verifiedProspectiveEvidence"])
        self.assertFalse(result["realEvidenceBound"])
        self.assertFalse(result["authoritativeEligible"])
        self.assertFalse(result["activationAllowed"])
        self.assertTrue(result["diagnosticOnly"])
        self.assertEqual(result["binding"]["resolvedBy"],
                         "weekly_gate.resolve_reference_manifest")
        validation = wg.validate_weekly_gate_summary(result)
        self.assertFalse(validation["realFullPass"])


if __name__ == "__main__":
    unittest.main()
