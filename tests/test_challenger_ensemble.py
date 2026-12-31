"""Audit tests for the Part II.7 adaptive-ensemble challenger.

Covers the frozen fit, adaptive weekly update, delayed/corrected labels, ties,
missing-component fallback, score-only vs rescoreable mixtures, scoring/case
rejection, resume/idempotent state, fit-cutoff manifest binding, contract
forecast records, and same-cohort/coverage accounting.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from model import challenger_ensemble as ce
from model import prospective_contract as pc
from model import prospective_eval as pe
from model import scoring_line as sl

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "model/fixtures/prospective-2027/ensemble"
RESCOREABLE = FIXTURE / "rescoreable"


# ---------------------------------------------------------------------------
# Fixture loading helpers
# ---------------------------------------------------------------------------


def _jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(
        encoding="utf-8").splitlines() if line.strip()]


def load_fixture():
    cases = _jsonl(FIXTURE / "cases.jsonl")
    labels = _jsonl(FIXTURE / "labels.jsonl")
    expected = json.loads((FIXTURE / "expected.json").read_text(encoding="utf-8"))
    manifest = json.loads((FIXTURE / "ensemble-manifest.json").read_text(
        encoding="utf-8"))
    npz = np.load(FIXTURE / "component-forecasts.npz", allow_pickle=False)
    keys = [str(value) for value in npz["caseKeys"]]
    case_keys = [case["caseKey"] for case in cases]
    if keys != case_keys:
        raise AssertionError("fixture caseKey order mismatch")
    forecasts = {component: {} for component in expected["components"]}
    for component in expected["components"]:
        fpts = np.asarray(npz[f"{component}__fpts"], dtype=np.float64)
        minutes = np.asarray(npz[f"{component}__minutes"], dtype=np.float64)
        present = np.asarray(npz[f"{component}__present"], dtype=bool)
        for index, key in enumerate(case_keys):
            if not present[index]:
                continue
            forecasts[component][key] = {
                "fpts": fpts[index],
                "minutes": minutes[index],
                "scoringVersion": pc.SCORING_REVISION,
            }
    return cases, labels, forecasts, expected, manifest


def load_rescoreable():
    cases = _jsonl(RESCOREABLE / "cases.jsonl")
    expected = json.loads((RESCOREABLE / "expected.json").read_text(
        encoding="utf-8"))
    npz = np.load(RESCOREABLE / "forecasts.npz", allow_pickle=False)
    components = expected["components"]
    forecasts = {component: {} for component in components}
    for index, case in enumerate(cases):
        for component in components:
            payload = {
                "fpts": np.asarray(
                    npz[f"{component}__fpts__{index}"], dtype=np.float64),
                "minutes": np.asarray(
                    npz[f"{component}__minutes__{index}"], dtype=np.float64),
                "scoringVersion": pc.SCORING_REVISION,
                "boxLines": {
                    field: np.asarray(
                        npz[f"{component}__box__{field}__{index}"], dtype=np.int64)
                    for field in sl.COUNT_FIELDS},
            }
            forecasts[component][case["caseKey"]] = payload
    return cases, forecasts, expected


def _events(cases, labels, *, exclude_pg=(), override=None):
    out = []
    for label in labels:
        if label["playerGameKey"] in exclude_pg:
            continue
        event = dict(label)
        if override:
            event.update(override.get(label["playerGameKey"], {}))
        out.append(event)
    return out


# ---------------------------------------------------------------------------
# Frozen fit and best component
# ---------------------------------------------------------------------------


class FrozenFitTests(unittest.TestCase):
    def setUp(self):
        (self.cases, self.labels, self.forecasts, self.expected,
         self.manifest) = load_fixture()

    def test_fit_matches_fixture_expected(self):
        fit = ce.fit_fixed_ensemble(
            self.cases, self.forecasts, self.labels,
            components=self.expected["components"],
            fit_cutoff_utc=self.expected["fitCutoffUtc"],
            draw_count=self.expected["drawCount"])
        for component, value in self.expected["fit"]["weights"].items():
            self.assertAlmostEqual(fit["weights"][component], value, places=12)
        self.assertEqual(fit["bestComponent"], self.expected["fit"]["bestComponent"])
        self.assertAlmostEqual(fit["expectedCrps"],
                               self.expected["fit"]["expectedCrps"], places=12)
        for component, value in self.expected["fit"]["componentCrps"].items():
            self.assertAlmostEqual(fit["componentCrps"][component], value,
                                   places=12)
        self.assertEqual(fit["fitCohort"]["cases"],
                         self.expected["fit"]["fitCohort"]["cases"])
        self.assertEqual(fit["fitCohort"]["distinctOutcomes"], 3)
        self.assertEqual(fit["fitCohort"]["caseKeysSha256"],
                         self.expected["fit"]["fitCohort"]["caseKeysSha256"])
        self.assertEqual(ce.fit_evidence_sha256(fit),
                         self.expected["fit"]["evidenceSha256"])

    def test_fit_cutoff_excludes_later_labels(self):
        # All adaptive-block outcomes (Feb 2-9) have knownFrom after the fit
        # cutoff (Jan 19), so none can enter the frozen fit.
        fit = ce.fit_fixed_ensemble(
            self.cases, self.forecasts, self.labels,
            components=self.expected["components"],
            fit_cutoff_utc=self.expected["fitCutoffUtc"],
            draw_count=self.expected["drawCount"])
        fit_keys = set()
        # Recompute fit cohort keys independently.
        for label in self.labels:
            if label["revision"] != 1:
                continue
            if pc.parse_utc(label["knownFrom"]) <= pc.parse_utc(
                    self.expected["fitCutoffUtc"]):
                for case in self.cases:
                    if case["playerGameKey"] == label["playerGameKey"]:
                        fit_keys.add(case["caseKey"])
        self.assertEqual(fit["fitCohort"]["cases"], len(fit_keys))
        self.assertEqual(fit["fitCohort"]["distinctOutcomes"], 3)
        self.assertTrue(all(key.startswith("2026|002250000")
                            for key in fit_keys))
        # Missing the best component on one eval case must not change the fit.
        altered = {c: dict(v) for c, v in self.forecasts.items()}
        missing = self.expected["missingCaseKey"]
        altered[self.expected["missingComponent"]].pop(missing, None)
        fit_after = ce.fit_fixed_ensemble(
            self.cases, altered, self.labels,
            components=self.expected["components"],
            fit_cutoff_utc=self.expected["fitCutoffUtc"],
            draw_count=self.expected["drawCount"])
        self.assertEqual(fit_after["weights"], fit["weights"])

    def test_fit_weights_minimise_expected_crps(self):
        fit = ce.fit_fixed_ensemble(
            self.cases, self.forecasts, self.labels,
            components=self.expected["components"],
            fit_cutoff_utc=self.expected["fitCutoffUtc"],
            draw_count=self.expected["drawCount"])
        alpha = np.asarray(fit["alpha"])
        beta = np.asarray(fit["beta"])
        vector = np.asarray(fit["weightsVector"])

        def objective(w):
            return float(alpha @ w - 0.5 * w @ beta @ w)

        self.assertAlmostEqual(objective(vector), fit["expectedCrps"], places=12)
        equal = np.full(len(vector), 1.0 / len(vector))
        self.assertLessEqual(objective(vector), objective(equal) + 1e-12)
        for index in range(len(vector)):
            corner = np.zeros(len(vector))
            corner[index] = 1.0
            self.assertLessEqual(objective(vector), objective(corner) + 1e-12)
        self.assertAlmostEqual(float(vector.sum()), 1.0, places=12)
        # Best component is the minimum weighted component CRPS.
        best = min(fit["componentCrps"],
                   key=lambda c: (fit["componentCrps"][c], c))
        self.assertEqual(fit["bestComponent"], best)


# ---------------------------------------------------------------------------
# Ties and exact CRPS identities
# ---------------------------------------------------------------------------


class TieAndIdentityTests(unittest.TestCase):
    def test_empirical_crps_handles_ties(self):
        draws = np.array([5.0, 5.0, 5.0, 5.0])
        self.assertAlmostEqual(float(ce.empirical_crps(draws, 7.0)), 2.0,
                               places=12)
        draws = np.array([1.0, 1.0, 3.0, 3.0])
        actual = 2.0
        brute = (np.abs(draws - actual).mean()
                 - 0.5 * np.abs(draws[:, None] - draws[None, :]).mean())
        self.assertAlmostEqual(float(ce.empirical_crps(draws, actual)),
                               brute, places=12)
        # All-equal draws and actual on the mass: zero CRPS.
        self.assertEqual(float(ce.empirical_crps(np.zeros(8), 0.0)), 0.0)

    def test_pair_expectation_handles_ties(self):
        rng = np.random.default_rng(3)
        left = rng.integers(0, 5, size=(6, 9)).astype(np.float64)
        right = rng.integers(0, 5, size=(6, 9)).astype(np.float64)
        expected = np.asarray([
            np.abs(left[row][:, None] - right[row][None, :]).mean()
            for row in range(6)])
        np.testing.assert_allclose(
            ce.case_pair_expectation(left, right), expected, atol=1e-12)

    def test_allocation_largest_remainder_and_ties(self):
        counts = ce.allocation_counts([0.5, 0.5, 0.0], 4)
        self.assertEqual(list(counts), [2, 2, 0])
        # Four-way tie at .25 * 2 = .5 each: stable order gives the remainder
        # to the first components in canonical order.
        self.assertEqual(list(ce.allocation_counts([0.25] * 4, 2)),
                         [1, 1, 0, 0])
        for weights, draw_count in (([0.6, 0.3, 0.1], 320),
                                    ([1.0, 0.0], 16),
                                    ([0.999, 0.001], 320)):
            counts = ce.allocation_counts(weights, draw_count)
            self.assertEqual(int(counts.sum()), draw_count)
            self.assertEqual(len(counts), len(weights))

    def test_expected_mixture_crps_matches_selection_enumeration(self):
        rng = np.random.default_rng(11)
        draws = [rng.normal(10.0 + index, 2.0, size=4) for index in range(3)]
        actual = 12.5
        weights = np.array([0.5, 0.3, 0.2])
        # Enumerate all component combinations of one draw (empirical CRPS of
        # the selected-component distribution) and compare with the A/B form.
        a_terms = np.asarray([[np.abs(draws[i] - actual).mean()
                               for i in range(3)]])
        b_terms = np.asarray([[[np.abs(draws[i][:, None]
                                       - draws[j][None, :]).mean()
                                for j in range(3)] for i in range(3)]])
        vector = weights.reshape(1, 3)
        from_ab = float((vector @ a_terms.T).ravel()[0]
                        - 0.5 * np.einsum("i,ij,j->", weights, b_terms[0],
                                          weights))
        brute = 0.0
        for i in range(3):
            for j in range(3):
                brute += weights[i] * weights[j] * b_terms[0, i, j]
        brute = float(weights @ a_terms[0]) - 0.5 * brute
        self.assertAlmostEqual(from_ab, brute, places=12)


# ---------------------------------------------------------------------------
# Draw-level selection and forecast paths
# ---------------------------------------------------------------------------


class ForecastSelectionTests(unittest.TestCase):
    def setUp(self):
        (self.cases, self.labels, self.forecasts, self.expected,
         self.manifest) = load_fixture()

    def test_single_component_identity_and_full_line(self):
        case = self.cases[0]
        for component in self.expected["components"]:
            if case["caseKey"] not in self.forecasts[component]:
                continue
            weights = {c: (1.0 if c == component else 0.0)
                       for c in self.expected["components"]}
            result = ce.forecast_ensemble_case(
                case, self.forecasts, weights,
                components=self.expected["components"],
                draw_count=self.expected["drawCount"],
                fallback_component=self.expected["fit"]["bestComponent"])
            payload = self.forecasts[component][case["caseKey"]]
            np.testing.assert_array_equal(result["fpts"], payload["fpts"])
            np.testing.assert_array_equal(result["minutes"],
                                          payload["minutes"])
            self.assertEqual(set(result["sampledComponentCounts"]),
                             {component})
            # Every draw keeps the component's own draw ID (aligned lines).
            assignments = result["componentAssignments"]
            self.assertTrue((assignments == 0).all())
            self.assertEqual(result["drawIds"],
                             list(range(self.expected["drawCount"])))

    def test_mixed_weights_assign_counts_and_determinism(self):
        case = self.cases[0]
        weights = {"comp_mean": 0.5, "comp_shift": 0.0,
                   "comp_trend": 0.375, "comp_wide": 0.125}
        first = ce.forecast_ensemble_case(
            case, self.forecasts, weights,
            components=self.expected["components"], draw_count=16,
            fallback_component="comp_mean")
        second = ce.forecast_ensemble_case(
            case, self.forecasts, weights,
            components=self.expected["components"], draw_count=16,
            fallback_component="comp_mean")
        np.testing.assert_array_equal(first["fpts"], second["fpts"])
        np.testing.assert_array_equal(first["componentAssignments"],
                                      second["componentAssignments"])
        self.assertEqual(first["sampledComponentCounts"],
                         {"comp_mean": 8, "comp_trend": 6, "comp_wide": 2})
        # Draw d of the ensemble is draw d of the assigned component.
        payloads = {c: self.forecasts[c][case["caseKey"]]
                    for c in ("comp_mean", "comp_trend", "comp_wide")}
        ordered = [c for c in self.expected["components"]
                   if c in first["sampledComponentCounts"]]
        for draw_index, component_index in enumerate(
                first["componentAssignments"]):
            component = ordered[int(component_index)]
            self.assertEqual(first["fpts"][draw_index],
                             payloads[component]["fpts"][draw_index])
            self.assertEqual(first["minutes"][draw_index],
                             payloads[component]["minutes"][draw_index])

    def test_fixture_frozen_and_adaptive_forecasts_match_expected(self):
        fit = ce.fit_fixed_ensemble(
            self.cases, self.forecasts, self.labels,
            components=self.expected["components"],
            fit_cutoff_utc=self.expected["fitCutoffUtc"], draw_count=16)
        frozen = ce.forecast_panel(
            self.cases, self.forecasts, fit["weights"],
            arm="frozen_mixture", components=self.expected["components"],
            draw_count=16, fallback_component=fit["bestComponent"],
            fit_cutoff_utc=fit["fitCutoffUtc"])
        for key, expected in self.expected["forecastCaseKeys"][
                "frozen_mixture"].items():
            result = frozen[key]
            self.assertEqual(result["status"], expected["status"])
            self.assertEqual(result["effectiveWeights"],
                             expected["effectiveWeights"])
            self.assertEqual([int(v) for v in result["componentAssignments"]],
                             expected["assignment"])

    def test_component_arm_and_evaluation_mapping(self):
        mapping = ce.component_arm_panel(
            self.cases, self.forecasts, "comp_trend", draw_count=16)
        self.assertEqual(len(mapping), len(self.cases))
        item = mapping[self.cases[0]["caseKey"]]
        self.assertEqual(item["status"], "issued")
        self.assertTrue(item["diagnostic"])
        self.assertEqual(item["provenanceKind"], "retrospective_diagnostic")
        np.testing.assert_array_equal(
            item["fpts"], self.forecasts["comp_trend"][self.cases[0]["caseKey"]]["fpts"])


# ---------------------------------------------------------------------------
# Missing-component fallback and coverage
# ---------------------------------------------------------------------------


class MissingComponentTests(unittest.TestCase):
    def setUp(self):
        (self.cases, self.labels, self.forecasts, self.expected,
         self.manifest) = load_fixture()
        self.missing = self.expected["missingCaseKey"]
        self.missing_component = self.expected["missingComponent"]

    def test_missing_component_deterministic_fallback(self):
        fit = ce.fit_fixed_ensemble(
            self.cases, self.forecasts, self.labels,
            components=self.expected["components"],
            fit_cutoff_utc=self.expected["fitCutoffUtc"], draw_count=16)
        case = next(c for c in self.cases
                    if c["caseKey"] == self.missing)
        frozen = ce.forecast_ensemble_case(
            case, self.forecasts, fit["weights"],
            components=self.expected["components"], draw_count=16,
            fallback_component=fit["bestComponent"])
        self.assertEqual(frozen["status"], "fallback")
        self.assertEqual(frozen["missingComponents"], [self.missing_component])
        self.assertEqual(frozen["effectiveWeights"], {"comp_trend": 1.0})
        self.assertEqual(frozen["fallback"]["reason"],
                         "missing_component_renormalized")
        # Draws fall back to the remaining positive-weight component exactly.
        payload = self.forecasts["comp_trend"][self.missing]
        np.testing.assert_array_equal(frozen["fpts"], payload["fpts"])
        # Equal weights: three available components renormalise to 1/3 each.
        equal = ce.forecast_ensemble_case(
            case, self.forecasts,
            {c: 1.0 / 4 for c in self.expected["components"]},
            components=self.expected["components"], draw_count=16,
            fallback_component=fit["bestComponent"])
        self.assertEqual(equal["status"], "fallback")
        for component in ("comp_shift", "comp_trend", "comp_wide"):
            self.assertAlmostEqual(equal["effectiveWeights"][component],
                                   1.0 / 3.0, places=12)
        self.assertNotIn(self.missing_component, equal["effectiveWeights"])
        # Best-component arm: configured component missing and fallback is the
        # same missing component -> deterministic abstention.
        best = ce.forecast_ensemble_case(
            case, self.forecasts,
            {c: (1.0 if c == fit["bestComponent"] else 0.0)
             for c in self.expected["components"]},
            components=self.expected["components"], draw_count=16,
            fallback_component=fit["bestComponent"])
        self.assertEqual(best["status"], "abstained")
        self.assertEqual(best["reason"], "no_component_available")
        self.assertIsNone(best["fpts"])

    def test_declared_best_component_fallback_when_all_positive_missing(self):
        case = next(c for c in self.cases if c["caseKey"] == self.missing)
        # Suppose only the missing component had positive weight and the
        # declared fallback (comp_trend) is available.
        weights = {"comp_mean": 1.0, "comp_shift": 0.0,
                   "comp_trend": 0.0, "comp_wide": 0.0}
        result = ce.forecast_ensemble_case(
            case, self.forecasts, weights,
            components=self.expected["components"], draw_count=16,
            fallback_component="comp_trend")
        self.assertEqual(result["status"], "fallback")
        self.assertEqual(result["effectiveWeights"], {"comp_trend": 1.0})
        self.assertEqual(result["fallback"]["reason"],
                         "all_configured_components_unavailable")
        payload = self.forecasts["comp_trend"][self.missing]
        np.testing.assert_array_equal(result["fpts"], payload["fpts"])
        # Both the configured component and the fallback are missing.
        altered = {c: dict(v) for c, v in self.forecasts.items()}
        altered["comp_trend"].pop(self.missing)
        absent = ce.forecast_ensemble_case(
            case, altered, weights, components=self.expected["components"],
            draw_count=16, fallback_component="comp_trend")
        self.assertEqual(absent["status"], "abstained")
        self.assertEqual(absent["reason"], "no_component_available")

    def test_full_cohort_coverage_matches_fixture_expected(self):
        coverage = self.expected["coverage"]
        self.assertEqual(coverage["cases"], 12)
        self.assertEqual(coverage["authoritativeCases"], 12)
        self.assertEqual(coverage["arms"]["best_fixed_component"]["abstained"], 1)
        self.assertEqual(coverage["arms"]["best_fixed_component"]["issued"], 11)
        self.assertEqual(coverage["arms"]["frozen_mixture"]["fallback"], 1)
        self.assertEqual(coverage["arms"]["frozen_mixture"]["issued"], 11)
        self.assertEqual(coverage["arms"]["simple_average_mixture"]["fallback"], 1)
        self.assertEqual(coverage["arms"]["adaptive_mixture"]["fallback"], 1)
        self.assertEqual(
            coverage["arms"]["adaptive_mixture"]["forecastAvailable"], 12)

    def test_presence_metadata_and_unknown_presence(self):
        cases = [{"caseKey": "c1", "playerGameKey": "p1",
                  "targetDate": "2026-02-02",
                  "comp_meanPresent": True, "comp_shiftPresent": False},
                 {"caseKey": "c2", "playerGameKey": "p2",
                  "targetDate": "2026-02-02",
                  "comp_meanPresent": False, "comp_shiftPresent": True}]
        presence = ce.component_presence_from_cases(
            cases, components=("comp_mean", "comp_shift"))
        self.assertTrue(presence["comp_mean"]["c1"])
        self.assertFalse(presence["comp_mean"]["c2"])
        with self.assertRaises(ce.EnsembleContractError):
            ce.component_presence_from_cases(
                [{"caseKey": "c3", "playerGameKey": "p3",
                  "targetDate": "2026-02-02", "comp_meanPresent": True}],
                components=("comp_mean", "comp_shift"))


# ---------------------------------------------------------------------------
# Adaptive state: delayed finals, corrected finals, update formula, resume
# ---------------------------------------------------------------------------


class AdaptiveStateTests(unittest.TestCase):
    def setUp(self):
        (self.cases, self.labels, self.forecasts, self.expected,
         self.manifest) = load_fixture()
        self.eval_cases = [c for c in self.cases
                           if c["targetDate"] >= "2026-02-02"]
        self.hyper = dict(self.expected["tuning"]["selected"])

    def _state(self, labels=None, cases=None):
        return ce.AdaptiveEnsemble(
            components=self.expected["components"],
            fixed_weights=self.expected["fit"]["weights"],
            hyperparameters=self.hyper,
            pool_cases=cases if cases is not None else self.eval_cases,
            labels=self.labels if labels is None else labels,
            component_forecasts=self.forecasts, draw_count=16)

    def test_delayed_final_excluded_until_known(self):
        state = self._state()
        w06 = state.weights_at("2026-02-02T12:00:00Z")
        self.assertFalse(w06["updated"])
        self.assertEqual(w06["reason"], "no_labels_known_before_cutoff")
        self.assertEqual(w06["feedCaseCount"], 0)
        w07 = state.weights_at("2026-02-09T12:00:00Z")
        self.assertTrue(w07["updated"])
        # Outcome 4 (target 2026-02-09) is known from 2026-02-11; it must not
        # enter the 2026-02-09T12:00Z update.
        self.assertEqual(w07["feedOutcomeCount"], 3)
        self.assertEqual(w07["feedCaseCount"], 9)
        self.assertEqual(self.expected["adaptiveWeeks"]["2026-W07"]["weights"],
                         w07["weights"])
        self.assertEqual(len(w07["componentRecentCrps"]), 4)
        # A later cutoff includes the delayed final and the corrected revision.
        w08 = state.weights_at("2026-02-16T12:00:00Z")
        self.assertEqual(w08["feedOutcomeCount"], 4)
        # Outcome 4 contributes only its two component-complete origins (the
        # missing best-component origin is excluded from the feed).
        self.assertEqual(w08["feedCaseCount"], 11)
        self.assertNotEqual(w08["componentRecentCrps"],
                            w07["componentRecentCrps"])
        self.assertAlmostEqual(
            w08["componentRecentCrps"]["comp_mean"],
            self.expected["adaptiveWeeks"]["2026-W08"][
                "componentRecentCrps"]["comp_mean"], places=12)

    def test_corrected_final_revision_used_only_after_known_from(self):
        state = self._state()
        w07 = state.weights_at("2026-02-09T12:00:00Z")
        w08 = state.weights_at("2026-02-16T12:00:00Z")
        # Manual recency-weighted component CRPS from the two revisions.
        pg_corrected = "2026|0022500011|100011"
        actuals_w07 = {
            "2026|0022500011|100011": 28.0,
            "2026|0022500012|100012": 18.5,
            "2026|0022500013|100013": 30.0,
        }
        actuals_w08 = dict(actuals_w07)
        actuals_w08[pg_corrected] = 29.5
        actuals_w08["2026|0022500014|100014"] = 22.0

        def manual(cutoff, actuals, lead_filter=None):
            from datetime import date, datetime, timezone
            cut = datetime.fromisoformat(cutoff.replace("Z", "+00:00"))
            weights = {}
            recency = {}
            for case in self.eval_cases:
                pg = case["playerGameKey"]
                if pg not in actuals:
                    continue
                if case["caseKey"] == self.expected["missingCaseKey"]:
                    continue
                if lead_filter is not None and not lead_filter(case):
                    continue
                age = (cut.date() - date.fromisoformat(case["targetDate"])).days
                if age < 0:
                    continue
                weights[case["caseKey"]] = case["caseWeight"] * (
                    0.5 ** (age / self.hyper["recencyHalfLifeDays"]))
                recency[case["caseKey"]] = actuals[pg]
            total = sum(weights.values())
            result = {}
            for component in self.expected["components"]:
                value = 0.0
                for key, weight in weights.items():
                    draws = self.forecasts[component][key]["fpts"]
                    value += (weight / total) * float(
                        ce.empirical_crps(draws, recency[key]))
                result[component] = value
            return result

        # W07 feed: outcomes 1-3 at revision 1, all three leads each.
        expected_w07 = manual("2026-02-09T12:00:00Z", actuals_w07)
        for component, value in expected_w07.items():
            self.assertAlmostEqual(w07["componentRecentCrps"][component],
                                   value, places=10)
        # W08 feed: outcomes 1-3 (outcome 1 at revision 2) + outcome 4's two
        # component-complete leads.
        expected_w08 = manual("2026-02-16T12:00:00Z", actuals_w08)
        for component, value in expected_w08.items():
            self.assertAlmostEqual(w08["componentRecentCrps"][component],
                                   value, places=10)
        # The corrected revision must change the recency statistic.
        self.assertNotAlmostEqual(expected_w07["comp_mean"],
                                  expected_w08["comp_mean"], places=4)

    def test_update_formula_prior_pull_and_cap(self):
        state = self._state()
        w07 = state.weights_at("2026-02-09T12:00:00Z")
        fixed = state.fixed_weights_vector
        recent = np.asarray([w07["componentRecentCrps"][c]
                             for c in self.expected["components"]])
        positive = fixed > 0
        logits = np.full(len(fixed), -np.inf)
        logits[positive] = np.log(fixed[positive]) - self.hyper[
            "learningRate"] * (recent[positive] - recent[positive].min())
        raw = np.exp(logits - logits.max())
        raw = raw / raw.sum()
        expected_vector = ce._project_simplex_cap(raw, self.hyper["weightCap"])
        np.testing.assert_allclose(np.asarray(w07["weightsVector"]),
                                   expected_vector,
                                   atol=1e-12)
        self.assertTrue(np.all(np.asarray(w07["weightsVector"]) <=
                               self.hyper["weightCap"] + 1e-12))
        # Zero-weight frozen components can never re-enter through the KL pull.
        for index, component in enumerate(self.expected["components"]):
            if fixed[index] == 0.0:
                self.assertEqual(w07["weightsVector"][index], 0.0)
        self.assertAlmostEqual(float(sum(w07["weightsVector"])), 1.0,
                               places=12)

    def test_conflicting_revision_rejected_and_replay_idempotent(self):
        state = self._state(labels=[])
        event = dict(self.labels[0])
        self.assertTrue(state.add_label(event))
        self.assertFalse(state.add_label(dict(event)))
        conflict = dict(event)
        conflict["actualFpts"] = event["actualFpts"] + 5.0
        with self.assertRaises(ce.EnsembleStateConflictError):
            state.add_label(conflict)
        # A correction must use a new revision; then it is accepted.
        correction = dict(self.labels[-1])
        self.assertTrue(state.add_label(correction))
        self.assertFalse(state.add_label(dict(correction)))

    def test_insufficient_feed_weight_keeps_prior(self):
        labels = [label for label in self.labels
                  if label["playerGameKey"] == "2026|0022500012|100012"
                  and label["revision"] == 1]
        hyper = {**self.hyper, "minFeedWeight": 500.0}
        state = ce.AdaptiveEnsemble(
            components=self.expected["components"],
            fixed_weights=self.expected["fit"]["weights"],
            hyperparameters=hyper, pool_cases=self.eval_cases, labels=labels,
            component_forecasts=self.forecasts, draw_count=16)
        record = state.weights_at("2026-02-16T12:00:00Z")
        self.assertFalse(record["updated"])
        self.assertEqual(record["reason"], "insufficient_feed_weight")
        self.assertEqual(record["weights"],
                         self.expected["fit"]["weights"])
        self.assertGreater(record["feedCaseCount"], 0)

    def test_inclusive_known_from_boundary(self):
        # knownFrom <= cutoff is inclusive: a label whose knownFrom equals the
        # update cutoff enters that update, one second later does not.
        eval_pgs = {case["playerGameKey"] for case in self.eval_cases}
        base = [dict(label) for label in self.labels
                if label["playerGameKey"] in eval_pgs
                and label["revision"] == 1]
        outcome4 = "2026|0022500014|100014"
        for label in base:
            if label["playerGameKey"] == outcome4:
                label["knownFrom"] = "2026-02-09T12:00:00Z"
        labels = base + [dict(label) for label in self.labels
                         if label["playerGameKey"] in eval_pgs
                         and label["revision"] == 2]
        state = ce.AdaptiveEnsemble(
            components=self.expected["components"],
            fixed_weights=self.expected["fit"]["weights"],
            hyperparameters=self.hyper, pool_cases=self.eval_cases,
            labels=labels, component_forecasts=self.forecasts,
            draw_count=16)
        on_boundary = state.weights_at("2026-02-09T12:00:00Z")
        self.assertTrue(on_boundary["updated"])
        self.assertEqual(on_boundary["feedOutcomeCount"], 4)
        self.assertEqual(on_boundary["feedCaseCount"], 11)
        for label in labels:
            if label["playerGameKey"] == outcome4:
                label["knownFrom"] = "2026-02-09T12:00:01Z"
        later = ce.AdaptiveEnsemble(
            components=self.expected["components"],
            fixed_weights=self.expected["fit"]["weights"],
            hyperparameters=self.hyper, pool_cases=self.eval_cases,
            labels=labels, component_forecasts=self.forecasts,
            draw_count=16).weights_at("2026-02-09T12:00:00Z")
        self.assertEqual(later["feedOutcomeCount"], 3)
        self.assertEqual(later["feedCaseCount"], 9)
        self.assertNotEqual(on_boundary["componentRecentCrps"],
                            later["componentRecentCrps"])

    def test_resume_reproduces_exact_weights(self):
        state = self._state()
        cutoffs = ["2026-02-02T12:00:00Z", "2026-02-09T12:00:00Z",
                   "2026-02-16T12:00:00Z"]
        records = [state.weights_at(cutoff) for cutoff in cutoffs]
        payload = state.state_payload()
        # JSON round trip, then resume with the label feed supplied separately.
        reloaded = json.loads(json.dumps(payload, sort_keys=True))
        resumed = ce.AdaptiveEnsemble.resume(
            reloaded, pool_cases=self.eval_cases, labels=self.labels,
            component_forecasts=self.forecasts)
        for cutoff, original in zip(cutoffs, records):
            replayed = resumed.weights_at(cutoff)
            self.assertEqual(replayed["weights"], original["weights"])
            self.assertTrue(np.array_equal(
                np.asarray(replayed["weightsVector"]),
                np.asarray(original["weightsVector"])))
            self.assertEqual(replayed["feedCaseCount"],
                             original["feedCaseCount"])
            self.assertEqual(replayed["componentRecentCrps"],
                             original["componentRecentCrps"])
        # Extending both states to a new cutoff yields identical weights.
        self.assertEqual(len(resumed.update_history()), 3)
        next_cutoff = "2026-02-23T12:00:00Z"
        self.assertEqual(state.weights_at(next_cutoff)["weights"],
                         resumed.weights_at(next_cutoff)["weights"])
        # Replayed history is not duplicated (3 recorded + 1 new cutoff).
        self.assertEqual(len(resumed.update_history()), 4)

    def test_resume_rejects_tampered_history(self):
        state = self._state()
        state.weights_at("2026-02-09T12:00:00Z")
        payload = state.state_payload()
        tampered = json.loads(json.dumps(payload))
        tampered["updateHistory"][0]["weights"]["comp_mean"] += 0.01
        with self.assertRaises(ce.EnsembleStateConflictError):
            ce.AdaptiveEnsemble.resume(
                tampered, pool_cases=self.eval_cases,
                labels=self.labels, component_forecasts=self.forecasts)
        # A different label feed than recorded is also detected.
        altered_labels = [dict(label) for label in self.labels]
        for label in altered_labels:
            if label["playerGameKey"] == "2026|0022500013|100013":
                label["actualFpts"] = 40.0
        with self.assertRaises(ce.EnsembleStateConflictError):
            ce.AdaptiveEnsemble.resume(
                payload, pool_cases=self.eval_cases,
                labels=altered_labels, component_forecasts=self.forecasts)

    def test_tuning_selection_rule_and_determinism(self):
        tuning = ce.tune_adaptive_hyperparameters(
            self.eval_cases, self.forecasts, self.labels,
            fixed_weights=self.expected["fit"]["weights"],
            components=self.expected["components"],
            grid={"recencyHalfLifeDays": (7, 14),
                  "learningRate": (2.0, 8.0),
                  "weightCap": (0.5, 0.7)},
            tolerance=0.001, min_feed_weight=0.5, draw_count=16)
        self.assertEqual(tuning["selected"],
                         self.expected["tuning"]["selected"])
        self.assertAlmostEqual(tuning["devCrpsFrozen"],
                               self.expected["tuning"]["devCrpsFrozen"],
                               places=12)
        self.assertAlmostEqual(tuning["devCrpsSelected"],
                               self.expected["tuning"]["devCrpsSelected"],
                               places=12)
        self.assertEqual(tuning["devWeeks"],
                         self.expected["tuning"]["devWeeks"])
        self.assertEqual(tuning["devCaseCount"],
                         self.expected["tuning"]["devCaseCount"])
        # Selection rule: dev CRPS within tolerance of the grid minimum and
        # largest learningRate/cap/half-life among those candidates.
        minimum = tuning["devCrpsMinimum"]
        best = [candidate for candidate in tuning["candidates"]
                if candidate["devCrps"] <= minimum + 0.001 + 1e-12]
        expected_selected = max(
            best, key=lambda candidate: (
                candidate["hyperparameters"]["learningRate"],
                candidate["hyperparameters"]["weightCap"],
                candidate["hyperparameters"]["recencyHalfLifeDays"]))
        self.assertEqual(tuning["selected"],
                         expected_selected["hyperparameters"])

    def test_adaptive_panel_uses_weekly_weights(self):
        state = self._state()
        results, schedule = ce.forecast_adaptive_panel(
            state, self.eval_cases, self.forecasts,
            fallback_component=self.expected["fit"]["bestComponent"],
            fit_cutoff_utc=self.expected["fitCutoffUtc"])
        self.assertEqual(sorted(schedule),
                         ["2026-W06", "2026-W07"])
        for case in self.eval_cases:
            key = case["caseKey"]
            week = ce.iso_week(case["targetDate"])
            result = results[key]
            self.assertEqual(result["updateCutoffUtc"],
                             schedule[week]["updateCutoffUtc"])
            if key in self.expected["forecastCaseKeys"]["adaptive_mixture"]:
                expected = self.expected["forecastCaseKeys"][
                    "adaptive_mixture"][key]
                self.assertEqual(result["status"], expected["status"])
                self.assertEqual([int(v) for v in
                                  result["componentAssignments"]],
                                 expected["assignment"])


# ---------------------------------------------------------------------------
# Score-only vs rescoreable, case and scoring rejection
# ---------------------------------------------------------------------------


class RescoreableAndRejectionTests(unittest.TestCase):
    def setUp(self):
        self.cases, self.forecasts, self.expected = load_rescoreable()
        self.components = self.expected["components"]
        self.draw_count = self.expected["drawCount"]
        self.alternate = self.expected["alternateWeights"]
        self.alternate_revision = self.expected["alternateScoringRevision"]

    def _selected_fields(self, assignment, component):
        index = self.components.index(component)
        mask = assignment == index
        payload = self.forecasts[component][self.cases[0]["caseKey"]]
        return mask, payload

    def test_rescoreable_selection_keeps_whole_lines_and_exact_rescore(self):
        for case in self.cases:
            primary = ce.forecast_ensemble_case(
                case, self.forecasts,
                {"comp_alpha": 0.5, "comp_beta": 0.5},
                components=self.components,
                ensemble_kind=ce.RESCOREABLE,
                draw_count=self.draw_count,
                scoring_revision=pc.SCORING_REVISION,
                scoring_weights=pc.PRIMARY_WEIGHTS,
                fallback_component="comp_alpha")
            expected = self.expected["forecasts"][case["caseKey"]]
            self.assertEqual(primary["status"], "issued")
            self.assertEqual([int(v) for v in primary["componentAssignments"]],
                             expected["assignment"])
            np.testing.assert_array_equal(primary["minutes"],
                                          expected["minutes"])
            np.testing.assert_allclose(primary["fpts"],
                                       expected["fptsPrimary"], atol=1e-9)
            # Whole coherent box lines: every selected field row comes from
            # the same component draw as the selected minutes.
            masked = {field: np.empty(self.draw_count, dtype=np.int64)
                      for field in sl.COUNT_FIELDS}
            masked_minutes = np.empty(self.draw_count)
            for component in self.components:
                index = self.components.index(component)
                mask = primary["componentAssignments"] == index
                payload = self.forecasts[component][case["caseKey"]]
                for field in sl.COUNT_FIELDS:
                    masked[field][mask] = payload["boxLines"][field][mask]
                masked_minutes[mask] = payload["minutes"][mask]
            for field in sl.COUNT_FIELDS:
                np.testing.assert_array_equal(primary["boxLines"][field],
                                              masked[field])
            np.testing.assert_array_equal(primary["minutes"], masked_minutes)
            # Independent rescore of the selected whole lines.
            rescored = sl.score_box_arrays(
                masked, pc.PRIMARY_WEIGHTS, minutes=masked_minutes)
            np.testing.assert_allclose(primary["fpts"], rescored, atol=1e-9)
            # Alternative scoring weights: same selection, exact rescoring.
            alternate = ce.forecast_ensemble_case(
                case, self.forecasts,
                {"comp_alpha": 0.5, "comp_beta": 0.5},
                components=self.components,
                ensemble_kind=ce.RESCOREABLE,
                draw_count=self.draw_count,
                scoring_revision=self.alternate_revision,
                scoring_weights=self.alternate,
                fallback_component="comp_alpha")
            self.assertEqual([int(v) for v in
                              alternate["componentAssignments"]],
                             expected["assignment"])
            expected_alt = sl.score_box_arrays(
                masked, self.alternate, minutes=masked_minutes)
            np.testing.assert_allclose(alternate["fpts"], expected_alt,
                                       atol=1e-9)
            self.assertGreater(float(np.max(np.abs(
                alternate["fpts"] - primary["fpts"]))), 1e-6)

    def test_rescoreable_identity_matches_component_under_alternate(self):
        case = self.cases[0]
        for component in self.components:
            weights = {c: (1.0 if c == component else 0.0)
                       for c in self.components}
            result = ce.forecast_ensemble_case(
                case, self.forecasts, weights,
                components=self.components,
                ensemble_kind=ce.RESCOREABLE,
                draw_count=self.draw_count,
                scoring_revision=self.alternate_revision,
                scoring_weights=self.alternate,
                fallback_component="comp_alpha")
            payload = self.forecasts[component][case["caseKey"]]
            np.testing.assert_allclose(
                result["fpts"],
                sl.score_box_arrays(payload["boxLines"], self.alternate,
                                    minutes=payload["minutes"]),
                atol=1e-9)
            for field in sl.COUNT_FIELDS:
                np.testing.assert_array_equal(result["boxLines"][field],
                                              payload["boxLines"][field])

    def test_score_only_components_in_rescoreable_mode_renormalize(self):
        case = self.cases[0]
        # Build a score-only payload (no boxLines) for comp_beta.
        score_only_payload = {
            "fpts": self.forecasts["comp_beta"][case["caseKey"]]["fpts"],
            "minutes": self.forecasts["comp_beta"][case["caseKey"]]["minutes"],
            "scoringVersion": pc.SCORING_REVISION,
        }
        mixed = {
            "comp_alpha": {case["caseKey"]:
                           self.forecasts["comp_alpha"][case["caseKey"]]},
            "comp_beta": {case["caseKey"]: score_only_payload},
        }
        result = ce.forecast_ensemble_case(
            case, mixed, {"comp_alpha": 0.5, "comp_beta": 0.5},
            components=self.components,
            ensemble_kind=ce.RESCOREABLE,
            draw_count=self.draw_count,
            scoring_revision=self.alternate_revision,
            scoring_weights=self.alternate,
            fallback_component="comp_alpha")
        self.assertEqual(result["status"], "fallback")
        self.assertEqual(result["incompatibleComponents"], ["comp_beta"])
        self.assertEqual(result["effectiveWeights"], {"comp_alpha": 1.0})
        self.assertIn("incompatible_component_renormalized",
                      result["fallback"]["reason"])
        # No rescoreable component available -> deterministic abstention.
        only_score = {"comp_alpha": {case["caseKey"]: score_only_payload},
                      "comp_beta": {case["caseKey"]: score_only_payload}}
        absent = ce.forecast_ensemble_case(
            case, only_score, {"comp_alpha": 0.5, "comp_beta": 0.5},
            components=self.components,
            ensemble_kind=ce.RESCOREABLE,
            draw_count=self.draw_count,
            scoring_revision=self.alternate_revision,
            scoring_weights=self.alternate,
            fallback_component="comp_alpha")
        self.assertEqual(absent["status"], "abstained")
        self.assertEqual(absent["reason"], "no_component_available")

    def test_scoring_mismatch_and_case_mismatch_rejected(self):
        case = self.cases[0]
        wrong = {
            "comp_alpha": {case["caseKey"]: {
                **self.forecasts["comp_alpha"][case["caseKey"]],
                "scoringVersion": "0000000000000000",
            }}
        }
        with self.assertRaises(ce.EnsembleContractError):
            ce.forecast_ensemble_case(
                case, wrong, {"comp_alpha": 1.0},
                components=("comp_alpha",), draw_count=self.draw_count,
                scoring_revision=pc.SCORING_REVISION,
                fallback_component="comp_alpha")
        # Score-only component without an explicit scoringVersion is rejected
        # (a direct test for the code-enforced requirement).
        no_version = {
            "comp_alpha": {case["caseKey"]: {
                "fpts": self.forecasts["comp_alpha"][case["caseKey"]]["fpts"],
                "minutes": self.forecasts["comp_alpha"][
                    case["caseKey"]]["minutes"],
            }}
        }
        with self.assertRaises(ce.EnsembleContractError):
            ce.forecast_ensemble_case(
                case, no_version, {"comp_alpha": 1.0},
                components=("comp_alpha",), draw_count=self.draw_count,
                scoring_revision=pc.SCORING_REVISION,
                fallback_component="comp_alpha")
        # Case mismatch: component forecast keyed to an unknown case.
        extra = {c: dict(v) for c, v in self.forecasts.items()}
        extra["comp_alpha"]["not-a-case"] = dict(
            self.forecasts["comp_alpha"][case["caseKey"]])
        with self.assertRaises(ce.EnsembleContractError):
            ce.validate_component_panel(
                self.cases, extra, components=self.components,
                draw_count=self.draw_count,
                scoring_revision=pc.SCORING_REVISION)
        # Duplicate cases rejected.
        with self.assertRaises(ce.EnsembleContractError):
            ce.validate_component_panel(
                self.cases + [self.cases[0]], self.forecasts,
                components=self.components, draw_count=self.draw_count,
                scoring_revision=pc.SCORING_REVISION)
        # Draw-ID misalignment rejected.
        misaligned = {c: dict(v) for c, v in self.forecasts.items()}
        misaligned["comp_alpha"] = dict(misaligned["comp_alpha"])
        bad = dict(misaligned["comp_alpha"][case["caseKey"]])
        bad["drawIds"] = list(range(1, self.draw_count + 1))
        misaligned["comp_alpha"][case["caseKey"]] = bad
        with self.assertRaises(ce.EnsembleContractError):
            ce.forecast_ensemble_case(
                case, misaligned, {"comp_alpha": 1.0},
                components=self.components, draw_count=self.draw_count,
                fallback_component="comp_alpha")
        # Wrong draw length / non-finite / out-of-range minutes rejected.
        for field, value in (("fpts", np.zeros(self.draw_count + 1)),
                             ("minutes", np.full(self.draw_count, -1.0)),
                             ("fpts", np.full(self.draw_count, np.nan))):
            broken = {c: dict(v) for c, v in self.forecasts.items()}
            broken["comp_alpha"] = dict(broken["comp_alpha"])
            payload = dict(broken["comp_alpha"][case["caseKey"]])
            payload[field] = value
            broken["comp_alpha"][case["caseKey"]] = payload
            with self.assertRaises(ce.EnsembleContractError):
                ce.forecast_ensemble_case(
                    case, broken, {"comp_alpha": 1.0},
                    components=self.components, draw_count=self.draw_count,
                    fallback_component="comp_alpha")


# ---------------------------------------------------------------------------
# Manifest binding and contract record round trip
# ---------------------------------------------------------------------------


class ManifestAndRecordTests(unittest.TestCase):
    def setUp(self):
        (self.cases, self.labels, self.forecasts, self.expected,
         self.manifest) = load_fixture()
        self.fit = ce.fit_fixed_ensemble(
            self.cases, self.forecasts, self.labels,
            components=self.expected["components"],
            fit_cutoff_utc=self.expected["fitCutoffUtc"], draw_count=16)
        self.eval_cases = [c for c in self.cases
                           if c["targetDate"] >= "2026-02-02"]

    def test_manifest_validates_and_binds_fit_cutoff(self):
        self.assertEqual(ce.validate_ensemble_manifest(self.manifest), [])
        self.assertEqual(pc.sha256_canonical(self.manifest),
                         self.expected["manifestSha256"])
        binding = ce.check_fit_cutoff_binding(self.manifest, self.eval_cases)
        self.assertTrue(binding["fitCutoffStrictlyBeforeAllOrigins"])
        self.assertEqual(binding["fitCutoffUtc"],
                         self.expected["fitCutoffUtc"])
        # Tampering with the fit cutoff breaks the evidence hash and binding.
        tampered = json.loads(json.dumps(self.manifest))
        tampered["fitCutoffUtc"] = "2026-02-01T00:00:00Z"
        tampered["fit"]["fitCutoffUtc"] = "2026-02-01T00:00:00Z"
        tampered["cutoffPolicy"]["fitCutoff"] = "2026-02-01T00:00:00Z"
        errors = ce.validate_ensemble_manifest(
            tampered, evaluation_cases=self.eval_cases)
        self.assertTrue(any("evidenceSha256" in error for error in errors))
        self.assertTrue(any("fit cutoff" in error for error in errors))
        with self.assertRaises(ce.EnsembleContractError):
            ce.check_fit_cutoff_binding(tampered, self.eval_cases)
        # Tampering with frozen weights breaks the evidence hash.
        tampered = json.loads(json.dumps(self.manifest))
        tampered["fit"]["weights"]["comp_mean"] = 0.1
        self.assertTrue(any(
            "evidenceSha256" in error
            for error in ce.validate_ensemble_manifest(tampered)))
        # An evaluation case whose origin precedes the fit cutoff is rejected.
        early = dict(self.eval_cases[0])
        early["scheduledOriginUtc"] = "2026-01-18T12:00:00Z"
        early["origin"] = "2026-01-18T12:00:00Z"
        errors = ce.validate_ensemble_manifest(
            self.manifest, evaluation_cases=[early])
        self.assertTrue(any("postdates evaluation origin" in error
                            for error in errors))

    def test_contract_records_and_store_round_trip(self):
        # Contract records require exactly 320 aligned draws; tile the 16-draw
        # fixture component draws deterministically for the record round trip.
        components = self.expected["components"]
        tiled = {component: {} for component in components}
        for component in components:
            for key, payload in self.forecasts[component].items():
                tiled[component][key] = {
                    "fpts": np.tile(np.asarray(payload["fpts"]), 20),
                    "minutes": np.tile(np.asarray(payload["minutes"]), 20),
                    "scoringVersion": payload["scoringVersion"],
                }
        fit = self.fit
        fit_cutoff = fit["fitCutoffUtc"]
        adaptive = ce.AdaptiveEnsemble(
            components=components, fixed_weights=fit["weights"],
            hyperparameters=self.expected["tuning"]["selected"],
            pool_cases=self.eval_cases, labels=self.labels,
            component_forecasts=tiled, draw_count=320)
        best_weights = {c: (1.0 if c == fit["bestComponent"] else 0.0)
                        for c in components}
        results = {
            "best_fixed_component": ce.forecast_panel(
                self.eval_cases, tiled, best_weights,
                arm="best_fixed_component", components=components,
                draw_count=320, fallback_component=fit["bestComponent"],
                fit_cutoff_utc=fit_cutoff),
            "frozen_mixture": ce.forecast_panel(
                self.eval_cases, tiled, fit["weights"],
                arm="frozen_mixture", components=components, draw_count=320,
                fallback_component=fit["bestComponent"],
                fit_cutoff_utc=fit_cutoff),
            "adaptive_mixture": ce.forecast_adaptive_panel(
                adaptive, self.eval_cases, tiled, arm="adaptive_mixture",
                fallback_component=fit["bestComponent"],
                fit_cutoff_utc=fit_cutoff)[0],
        }
        arms = ["best_fixed_component", "frozen_mixture", "adaptive_mixture"]
        manifest = ce.retrospective_manifest_for_arms(
            arms, fit=fit,
            source_hashes={
                "fixture:cases": pc.sha256_canonical(self.cases),
                "fixture:labels": pc.sha256_canonical(self.labels),
            })
        self.assertEqual(manifest["cutoffPolicy"]["fitCutoff"], fit_cutoff)
        self.assertEqual(manifest["cutoffPolicy"]["fitCutoffEvidenceSha256"],
                         ce.fit_evidence_sha256(fit))
        records = []
        for arm in arms:
            for case in self.eval_cases:
                records.append(ce.build_forecast_record(
                    manifest, case, results[arm][case["caseKey"]],
                    arm=arm, fit_cutoff_utc=fit_cutoff))
        for record in records:
            self.assertEqual(record["provenance"]["kind"],
                             "retrospective_diagnostic")
            self.assertTrue(record["diagnostic"])
            self.assertEqual(record["fitCutoffUtc"], fit_cutoff)
            if record["arm"] == "best_fixed_component" and \
                    record["case"]["caseKey"] == self.expected["missingCaseKey"]:
                self.assertEqual(record["status"], "abstained")
                self.assertNotIn("result", record)
                self.assertTrue(record["reason"])
                continue
            self.assertIn(record["status"], ("issued", "fallback"))
            self.assertEqual(len(record["result"]["fpts"]), 320)
            self.assertEqual(len(record["result"]["minutes"]), 320)
        # The missing-component case carries explicit fallback metadata for
        # both frozen and adaptive (renormalised to comp_trend); the best
        # component arm cannot fall back to itself and abstains.
        fallback_records = [r for r in records if r["status"] == "fallback"]
        self.assertEqual(len(fallback_records), 2)
        for record in fallback_records:
            self.assertIn("source", record["fallback"])
            self.assertIn("reason", record["fallback"])
        abstained = [r for r in records if r["status"] == "abstained"]
        self.assertEqual(len(abstained), 1)
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory) / "store"
            append = pc.append_forecast_records(store, records,
                                                manifest=manifest)
            self.assertEqual(append["appended"], len(records))
            replay = pc.append_forecast_records(store, records,
                                                manifest=manifest)
            self.assertEqual(replay["appended"], 0)
            self.assertEqual(replay["replayed"], len(records))
            summary = pc.validate_store(store)
            self.assertEqual(summary["recordCount"], len(records))
            outcomes = {}
            for case in self.eval_cases:
                pg = case["playerGameKey"]
                revision = 2 if pg == "2026|0022500011|100011" else 1
                label = next(label for label in self.labels
                             if label["playerGameKey"] == pg
                             and label["revision"] == revision)
                outcomes[pg] = {
                    "outcomeState": pc.OUTCOME_VERIFIED_PLAYED,
                    "actualFpts": label["actualFpts"],
                    "actualMinutes": label["actualMinutes"],
                }
            stored_scorecard = pe.evaluate_store(
                store, self.eval_cases, outcomes,
                control_arm="frozen_mixture",
                candidate_arms=["adaptive_mixture", "best_fixed_component"])
            mappings = {
                arm: ce.results_to_evaluation_mappings(results[arm])
                for arm in arms}
            memory_scorecard = pe.evaluate_forecasts(
                self.eval_cases, mappings, outcomes,
                control_arm="frozen_mixture",
                candidate_arms=["adaptive_mixture", "best_fixed_component"])
            for arm in arms:
                self.assertEqual(
                    stored_scorecard["arms"][arm]["common"]["counts"]["cases"],
                    11)
                self.assertEqual(
                    stored_scorecard["arms"][arm]["common"]["counts"]["cases"],
                    memory_scorecard["arms"][arm]["common"]["counts"]["cases"])
            for arm in ("frozen_mixture", "adaptive_mixture"):
                for metric in ("fptsCrps", "fptsMedianMae", "meanBrier",
                               "minutesMedianMae"):
                    self.assertAlmostEqual(
                        stored_scorecard["arms"][arm]["common"]["metrics"][
                            metric],
                        memory_scorecard["arms"][arm]["common"]["metrics"][
                            metric], places=9)
            self.assertEqual(
                stored_scorecard["coverage"]["adaptive_mixture"][
                    "forecastAvailableOnAuthoritative"], 12)
            self.assertEqual(
                stored_scorecard["coverage"]["best_fixed_component"][
                    "forecastAvailableOnAuthoritative"], 11)
            self.assertEqual(
                stored_scorecard["coverage"]["adaptive_mixture"][
                    "outcomeStates"][pc.OUTCOME_VERIFIED_PLAYED], 12)
            self.assertEqual(
                stored_scorecard["contrasts"][
                    "adaptive_mixture - frozen_mixture"]["counts"]["cases"],
                12)
            self.assertIn("weekBlock", stored_scorecard["contrasts"][
                "adaptive_mixture - frozen_mixture"]["bootstrap"])


# ---------------------------------------------------------------------------
# Same-cohort accounting with the shared evaluator
# ---------------------------------------------------------------------------


class CohortAccountingTests(unittest.TestCase):
    def setUp(self):
        (self.cases, self.labels, self.forecasts, self.expected,
         self.manifest) = load_fixture()
        self.fit = ce.fit_fixed_ensemble(
            self.cases, self.forecasts, self.labels,
            components=self.expected["components"],
            fit_cutoff_utc=self.expected["fitCutoffUtc"], draw_count=16)
        self.eval_cases = [c for c in self.cases
                           if c["targetDate"] >= "2026-02-02"]

    def test_same_cohort_and_coverage_over_full_cohort(self):
        components = self.expected["components"]
        fit = self.fit
        best_weights = {c: (1.0 if c == fit["bestComponent"] else 0.0)
                        for c in components}
        equal_weights = {c: 1.0 / len(components) for c in components}
        adaptive = ce.AdaptiveEnsemble(
            components=components, fixed_weights=fit["weights"],
            hyperparameters=self.expected["tuning"]["selected"],
            pool_cases=self.eval_cases, labels=self.labels,
            component_forecasts=self.forecasts, draw_count=16)
        adaptive_results, schedule = ce.forecast_adaptive_panel(
            adaptive, self.eval_cases, self.forecasts,
            fallback_component=fit["bestComponent"],
            fit_cutoff_utc=fit["fitCutoffUtc"])
        mappings = {
            "best_fixed_component": ce.results_to_evaluation_mappings(
                ce.forecast_panel(
                    self.eval_cases, self.forecasts, best_weights,
                    arm="best_fixed_component", components=components,
                    draw_count=16, fallback_component=fit["bestComponent"],
                    fit_cutoff_utc=fit["fitCutoffUtc"])),
            "simple_average_mixture": ce.results_to_evaluation_mappings(
                ce.forecast_panel(
                    self.eval_cases, self.forecasts, equal_weights,
                    arm="simple_average_mixture", components=components,
                    draw_count=16, fallback_component=fit["bestComponent"],
                    fit_cutoff_utc=fit["fitCutoffUtc"])),
            "frozen_mixture": ce.results_to_evaluation_mappings(
                ce.forecast_panel(
                    self.eval_cases, self.forecasts, fit["weights"],
                    arm="frozen_mixture", components=components,
                    draw_count=16, fallback_component=fit["bestComponent"],
                    fit_cutoff_utc=fit["fitCutoffUtc"])),
            "adaptive_mixture": ce.results_to_evaluation_mappings(
                adaptive_results),
        }
        outcomes = {}
        for case in self.eval_cases:
            label = next(
                label for label in self.labels
                if label["playerGameKey"] == case["playerGameKey"]
                and label["revision"] == (2 if case["playerGameKey"]
                                          == "2026|0022500011|100011" else 1))
            outcomes[case["playerGameKey"]] = {
                "outcomeState": pc.OUTCOME_VERIFIED_PLAYED,
                "actualFpts": label["actualFpts"],
                "actualMinutes": label["actualMinutes"],
            }
        scorecard = pe.evaluate_forecasts(
            self.eval_cases, mappings, outcomes,
            control_arm="best_fixed_component",
            candidate_arms=["simple_average_mixture", "frozen_mixture",
                            "adaptive_mixture"])
        self.assertEqual(scorecard["metadata"]["caseCount"], 12)
        self.assertEqual(scorecard["metadata"]["authoritativeCases"], 12)
        # The best-component arm abstains on the missing-component case, so
        # the matched (common) cohort is 11 cases for every arm; standalone
        # metrics use each arm's own available set.
        for arm in mappings:
            self.assertEqual(scorecard["arms"][arm]["common"]["counts"]["cases"],
                             11)
            self.assertEqual(scorecard["coverage"][arm][
                "forecastAvailableOnAuthoritative"],
                11 if arm == "best_fixed_component" else 12)
        self.assertEqual(scorecard["contrasts"][
            "adaptive_mixture - best_fixed_component"]["counts"]["cases"], 11)
        self.assertEqual(scorecard["contrasts"][
            "frozen_mixture - best_fixed_component"]["counts"]["cases"], 11)
        self.assertIn("weekBlock",
                      scorecard["contrasts"][
                          "adaptive_mixture - best_fixed_component"][
                              "bootstrap"])
        # Coverage accounting over the full eval cohort by raw status.
        counts = {
            arm: {"issued": 0, "fallback": 0, "abstained": 0}
            for arm in mappings}
        for arm, mapping in mappings.items():
            for item in mapping.values():
                if item["status"] in ("missing", "abstained"):
                    counts[arm]["abstained"] += 1
                elif item["status"] == "fallback":
                    counts[arm]["fallback"] += 1
                    self.assertEqual(
                        scorecard["coverage"][arm]["forecastCategories"][
                            "diagnostic"], 12)
                else:
                    counts[arm]["issued"] += 1
        self.assertEqual(counts["best_fixed_component"],
                         {"issued": 11, "fallback": 0, "abstained": 1})
        self.assertEqual(counts["frozen_mixture"],
                         {"issued": 11, "fallback": 1, "abstained": 0})
        self.assertEqual(counts["adaptive_mixture"],
                         {"issued": 11, "fallback": 1, "abstained": 0})
        self.assertEqual(scorecard["coverage"]["frozen_mixture"][
            "rawStatusCounts"], {"issued": 11, "fallback": 1})


if __name__ == "__main__":
    unittest.main()
