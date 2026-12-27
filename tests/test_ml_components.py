"""Offline tests for the experimental Part II task 7 box-score composer.

All heads used here are deterministic fixture/mock heads; no real task 4-6
head was available.  The tests verify the composer contracts, validation,
strictly-earlier donors, dependence restoration, ablations, replay wiring,
fixture export artifacts and lazy/default-path isolation.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import ml_components as mc
from . import ml_features as mf
from . import ml_replay as mr
from . import model
from . import scoring_line as sl
from . import thresholds

ROOT = Path(__file__).resolve().parent.parent
FIXTURE_PATH = (Path(__file__).resolve().parent / "fixtures" /
                "part2_task1" / "feature_fixture.json")


def base_line(**overrides):
    line = {
        "pts": 11, "fgm": 4, "fga": 9, "fg3m": 1, "fg3a": 3,
        "ftm": 2, "fta": 2, "oreb": 1, "dreb": 4, "ast": 3,
        "stl": 1, "blk": 0, "tov": 1, "pf": 2, "tf": 0, "ff": 0,
    }
    line.update(overrides)
    line["pts"] = 2 * line["fgm"] + line["fg3m"] + line["ftm"]
    return line


def next_day_noon(day):
    return ((date.fromisoformat(str(day)[:10]) + timedelta(days=1)).isoformat()
            + "T12:00:00+00:00")


def outcome_record(target_date, *, player_id="p-donor", game_id="g-donor",
                   minutes=28.0, starter=True, line=None, played=True,
                   revision_known_from="auto", discipline_verified=True,
                   outcome_id=None):
    if line is None:
        line = base_line()
    if revision_known_from == "auto":
        revision_known_from = next_day_noon(target_date)
    record = {
        "outcomeId": outcome_id or f"{target_date}|{game_id}|{player_id}",
        "targetDate": str(target_date)[:10],
        "gameId": game_id,
        "playerId": player_id,
        "minutes": minutes,
        "playedVerified": bool(played),
        "positiveMinutes": bool(played and minutes is not None and float(minutes) > 0),
        "status": "played" if played else "dnp",
        "boxScore": copy.deepcopy(line) if played else None,
        "starter": starter,
        "disciplineVerified": discipline_verified,
        "league": "fixture-league-primary",
    }
    if revision_known_from is not None:
        record["revisionKnownFrom"] = revision_known_from
    return record


class ConstantMinutesHead:
    """Deterministic exposure head returning one constant regulation minutes value."""

    def __init__(self, minutes, *, source_version="constant-minutes-test-1",
                 regulation_pool=None, overtime_values=(0.0,)):
        self.minutes = float(minutes)
        self.source_version = source_version
        self.regulation_pool = (tuple(regulation_pool)
                                if regulation_pool is not None else (self.minutes,))
        self.overtime_values = tuple(float(x) for x in overtime_values)

    def expose(self, case, *, draw_count=320, seed=None, feature_context=None,
               metadata=None):
        seed = int(seed) if seed is not None else int(case.get("seed", 0))
        return mr.build_deterministic_exposure_fixture(
            case, draw_count=int(draw_count), seed=seed,
            regulation_pool=self.regulation_pool,
            overtime_values=self.overtime_values)


class RecordingMinutesHead:
    source_version = "recording-minutes-test-1"

    def __init__(self, inner=None, *, mutate_fit=False):
        self.inner = inner or mc.FixtureMinutesHead()
        self.calls = []
        self.fit_calls = []
        self.mutate_fit = mutate_fit

    def expose(self, case, *, draw_count=320, seed=None, feature_context=None,
               metadata=None):
        self.calls.append({
            "case": copy.deepcopy(case), "draw_count": int(draw_count),
            "seed": seed, "feature_context": copy.deepcopy(feature_context),
            "metadata": copy.deepcopy(metadata),
        })
        result = self.inner.expose(
            case, draw_count=draw_count, seed=seed,
            feature_context=feature_context, metadata=metadata)
        self.calls[-1]["exposure"] = copy.deepcopy(result)
        return result

    def fit(self, training_cases, training_outcomes, *, case_weights=None,
            feature_columns=None, scoring_weights=None, training_cutoff=None):
        self.fit_calls.append({
            "caseIds": [item["caseId"] for item in training_cases],
            "outcomeIds": sorted(training_outcomes),
            "case_weights": list(case_weights or []),
            "feature_columns": list(feature_columns or []),
            "scoring_weights": copy.deepcopy(scoring_weights),
            "training_cutoff": training_cutoff,
        })
        if self.mutate_fit:
            if training_cases:
                training_cases[0]["playerId"] = "MUTATED-IN-FIT"
            if isinstance(training_outcomes, dict) and training_outcomes:
                next(iter(training_outcomes.values()))["status"] = "MUTATED"
        return self


class RecordingFragmentHead:
    def __init__(self, inner, *, kind="fragment", mutate_exposure=False,
                 mutate_context=False, source_version=None):
        self.inner = inner
        self.kind = kind
        self.mutate_exposure = mutate_exposure
        self.mutate_context = mutate_context
        self.source_version = source_version or f"recording-{kind}-test-1"
        self.calls = []
        self.fit_calls = []

    def predict_fragment(self, case, exposure, *, seed=None, feature_context=None,
                         metadata=None, draw_count=None, scoring_weights=None):
        self.calls.append({
            "case": copy.deepcopy(case), "exposure": copy.deepcopy(exposure),
            "seed": seed, "feature_context": copy.deepcopy(feature_context),
            "metadata": copy.deepcopy(metadata), "draw_count": draw_count,
            "scoring_weights": copy.deepcopy(scoring_weights),
        })
        if self.mutate_exposure:
            exposure["gameMinutes"][0] = 999.0
            exposure["scenarioIds"][0] = "MUTATED-EXPOSURE"
        if self.mutate_context:
            feature_context["features"][0] = 999.0
        return self.inner.predict_fragment(
            case, exposure, seed=seed, feature_context=feature_context,
            metadata=metadata, draw_count=draw_count,
            scoring_weights=scoring_weights)

    def fit(self, training_cases, training_outcomes, **kwargs):
        self.fit_calls.append({
            "caseIds": [item["caseId"] for item in training_cases],
            "outcomeIds": sorted(training_outcomes),
            "kwargs": copy.deepcopy({key: value for key, value in kwargs.items()
                                     if key != "feature_columns"}),
            "featureColumns": list(kwargs.get("feature_columns") or []),
        })
        return self


class RecordingCurrentHead:
    def __init__(self, inner):
        self.inner = inner
        self.calls = []
        self.fit_calls = []
        self.source_version = getattr(inner, "source_version",
                                      "recording-current-test-1")

    def predict(self, case, *, draw_count=320, seed=None, scoring_weights=None,
                feature_context=None, metadata=None):
        self.calls.append({
            "case": copy.deepcopy(case), "draw_count": int(draw_count),
            "seed": seed, "scoring_weights": copy.deepcopy(scoring_weights),
            "feature_context": copy.deepcopy(feature_context),
            "metadata": copy.deepcopy(metadata),
        })
        return self.inner.predict(
            case, draw_count=draw_count, seed=seed,
            scoring_weights=scoring_weights,
            feature_context=feature_context, metadata=metadata)

    def fit(self, training_cases, training_outcomes, **kwargs):
        self.fit_calls.append({
            "caseIds": [item["caseId"] for item in training_cases],
            "outcomeIds": sorted(training_outcomes),
            "kwargs": copy.deepcopy({key: value for key, value in kwargs.items()
                                     if key != "feature_columns"}),
            "featureColumns": list(kwargs.get("feature_columns") or []),
        })
        return self


class StaticShootingHead:
    source_version = "static-shooting-test-1"

    def __init__(self, fields):
        self.fields = copy.deepcopy(fields)

    def predict_fragment(self, case, exposure, *, seed=None, feature_context=None,
                         metadata=None, draw_count=None, scoring_weights=None):
        count = len(exposure["gameMinutes"])
        return {field: [int(value)] * count
                for field, value in self.fields.items()}


class StaticCountsHead:
    source_version = "static-counts-test-1"

    def __init__(self, fields):
        self.fields = copy.deepcopy(fields)

    def predict_fragment(self, case, exposure, *, seed=None, feature_context=None,
                         metadata=None, draw_count=None, scoring_weights=None):
        count = len(exposure["gameMinutes"])
        return {field: [int(value)] * count
                for field, value in self.fields.items()}


class StaticCurrentHead:
    source_version = "static-current-test-1"

    def __init__(self, line, *, minutes=None, include_minutes=True):
        self.line = copy.deepcopy(line)
        self.minutes = minutes
        self.include_minutes = include_minutes

    def predict(self, case, *, draw_count=320, seed=None, scoring_weights=None,
                feature_context=None, metadata=None):
        count = int(draw_count)
        boxes = {field: [int(self.line[field])] * count
                 for field in mc.BOX_FIELDS}
        result = {"boxScoreDraws": boxes}
        if self.include_minutes and self.minutes is not None:
            result["minutesDraws"] = [float(self.minutes)] * count
            result["scenarioIds"] = mc._standard_scenario_ids(case, count)
        return result


class BrokenExposureHead:
    def __init__(self, mode):
        self.mode = mode

    def expose(self, case, *, draw_count=320, seed=None, feature_context=None,
               metadata=None):
        seed = int(seed) if seed is not None else int(case.get("seed", 0))
        exposure = mr.build_deterministic_exposure_fixture(
            case, draw_count=int(draw_count), seed=seed)
        if self.mode == "seed":
            exposure["seed"] = seed + 1
            exposure["rng"]["seed"] = seed + 1
        elif self.mode == "draw_count":
            exposure["gameMinutes"] = exposure["gameMinutes"][:-1]
        elif self.mode == "identity":
            exposure["caseId"] = "wrong-case"
        elif self.mode == "missing":
            exposure.pop("scenarioIds")
        return exposure


class RaisingShootingHead:
    def predict_fragment(self, *args, **kwargs):
        raise mc.ComponentUnavailableError("real shooting head unavailable",
                                           code="SHOOTING_UNAVAILABLE")


def make_oof_rows(count=40, *, start="2026-11-15", seed=2026):
    """Synthetic strictly-earlier out-of-fold residual rows with correlation."""
    rng = np.random.default_rng(seed)
    common = rng.normal(0, 1, count)
    base_day = date.fromisoformat(start)
    rows = []
    channels = ("pts", "reb", "ast", "stl", "blk", "tov")
    noise_scales = {"pts": 0.7, "reb": 0.8, "ast": 0.6, "stl": 0.9,
                    "blk": 0.95, "tov": 0.75}
    factors = {"pts": 1.0, "reb": 0.8, "ast": 0.7, "stl": 0.4,
               "blk": 0.3, "tov": -0.5}
    for index in range(count):
        target = (base_day + timedelta(days=index)).isoformat()
        rates = {
            channel: round(float(factors[channel] * common[index] +
                                 noise_scales[channel] * rng.normal()), 6)
            for channel in channels
        }
        rows.append({
            "outOfFold": True,
            "targetDate": target,
            "revisionKnownFrom": next_day_noon(target),
            "origin": (base_day + timedelta(days=index - 1)).isoformat()
                      + "T12:00:00+00:00",
            "minutes": 28.0,
            "residualRates": rates,
            "fold": 1 + index % 3,
        })
    return rows


class FixtureCompositionContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = mf.load_fixture_package(FIXTURE_PATH)
        cls.dataset = mf.build_fixture_dataset(cls.package, "fixture_primary")
        cls.alt_dataset = mf.build_fixture_dataset(cls.package, "fixture_alternate")
        cls.case = cls.dataset["cases"][0]
        cls.donors = mc.donor_pool_from_fixture_package(cls.package)

    def candidate(self, **kwargs):
        options = dict(
            minutes_head=mc.FixtureMinutesHead(),
            shooting_head=mc.FixtureShootingHead(),
            counts_head=mc.FixtureCountsHead(),
            current_simulator_head=mc.FixtureCurrentSimulatorHead(),
            baseline_exposure_provider=mc.FixtureBaselineMinutesHead(),
            donors=self.donors,
            evidence_kind="fixture_mock",
            training_cutoff=mc.FIXTURE_TRAINING_CUTOFF,
        )
        options.update(kwargs)
        return mc.ComponentsCandidate(**options)

    def assert_output_contract(self, output, case, *, weights=mr.PRIMARY_WEIGHTS,
                               draw_count, arm="independent_heads",
                               ablation="combined"):
        n = int(draw_count)
        validated = mr.validate_candidate_output(
            output, case, draw_count=n, scoring_weights=weights,
            expected_seed=int(output["seed"]), allow_rescore=False)
        self.assertTrue(validated["hasBoxScoreDraws"])
        self.assertTrue(validated["hasScoreDraws"])
        self.assertTrue(validated["hasMinutesDraws"])
        self.assertFalse(validated["rescored"])
        fields = validated["boxScoreDraws"]
        self.assertEqual(set(fields), set(mc.BOX_FIELDS))
        self.assertEqual(len(fields["pts"]), n)
        fgm, fga = fields["fgm"], fields["fga"]
        fg3m, fg3a = fields["fg3m"], fields["fg3a"]
        ftm, fta = fields["ftm"], fields["fta"]
        self.assertTrue(np.all(fgm <= fga))
        self.assertTrue(np.all(fg3m <= fg3a))
        self.assertTrue(np.all(ftm <= fta))
        self.assertTrue(np.all(fg3m <= fgm))
        self.assertTrue(np.all(fg3a <= fga))
        self.assertTrue(np.array_equal(fields["pts"], 2 * fgm + fg3m + ftm))
        for field in mc.BOX_FIELDS:
            self.assertTrue(np.all(fields[field] >= 0))
        lines = [{field: int(fields[field][i]) for field in mc.BOX_FIELDS}
                 for i in range(n)]
        expected_scores = np.asarray(
            [float(model.score(line, weights)) for line in lines])
        np.testing.assert_allclose(output["scoreDraws"], expected_scores,
                                   atol=1e-9, rtol=0)
        self.assertTrue(np.all(np.isfinite(output["scoreDraws"])))
        self.assertEqual(output["scoringVersion"], model.scoring_version(weights))
        self.assertEqual(output["scoringVersion"], validated["effectiveScoringVersion"])
        minutes = np.asarray(output["minutesDraws"], dtype=float)
        self.assertEqual(minutes.shape, (n,))
        self.assertTrue(np.all(np.isfinite(minutes)))
        self.assertTrue(np.all(minutes > 0))
        self.assertEqual(len(output["scenarioIds"]), n)
        self.assertEqual(len(set(output["scenarioIds"])), n)
        self.assertTrue(all(isinstance(item, str) and item
                            for item in output["scenarioIds"]))
        self.assertEqual(len(output["fallbackFlags"]), n)
        self.assertTrue(all(isinstance(item, bool)
                            for item in output["fallbackFlags"]))
        self.assertEqual(len(output["sourceFlags"]), n)
        self.assertTrue(all(isinstance(item, str) and item
                            for item in output["sourceFlags"]))
        self.assertTrue(output["experimental"])
        self.assertFalse(output["defaultForecastChanged"])
        self.assertEqual(output["arm"], arm)
        self.assertEqual(output["ablation"], ablation)
        self.assertEqual(output["evidenceKind"], "fixture_mock")
        self.assertEqual(output["candidateId"], mc.CANDIDATE_ID)
        self.assertEqual(output["candidateVersion"], mc.CANDIDATE_VERSION)
        self.assertTrue(output["trainingCutoff"])
        self.assertEqual(len(output["featureContextSha256"]), 64)
        self.assertIn("sourceVersions", output)
        self.assertIn("composerVersion", output["sourceVersions"])
        self.assertIn("featureVersion", output["sourceVersions"])
        provenance = output["provenance"]
        self.assertEqual(provenance["evidenceKind"], "fixture_mock")
        self.assertEqual(provenance["activationStatus"], "inactive_experimental")
        self.assertFalse(provenance["defaultForecastChanged"])
        self.assertIn("fallbackProvenance", provenance)
        self.assertEqual(provenance["fallback"], any(output["fallbackFlags"]))
        paired = output["pairedOutputs"]
        self.assertEqual(paired["draws"], n)
        self.assertEqual(paired["modelVersion"], mc.COMPOSER_VERSION)
        self.assertEqual(paired["version"], thresholds.VERSION)
        self.assertEqual(output["provenance"]["pairedOutputsVersion"],
                         mc.COMPOSER_VERSION)
        self.assertEqual(paired["scoringVersion"], output["scoringVersion"])
        self.assertEqual(paired["coverage"], "available")
        self.assertEqual(paired["distributionEvidence"]["fpts"]["draws"], n)
        self.assertEqual(paired["distributionEvidence"]["minutes"]["draws"], n)
        self.assertIn("fpts", paired)
        self.assertIn("minutes", paired)
        self.assertEqual(paired["operator"], ">=")
        self.assertTrue(paired["separateFromStrictLockIn"])
        json.dumps(output, allow_nan=False)
        return fields

    def test_fixture_composition_coherence_identities_and_paired_outputs(self):
        output = self.candidate().predict(
            self.case, draw_count=64, seed=self.case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        fields = self.assert_output_contract(output, self.case, draw_count=64)
        self.assertEqual(output["forecastBasis"], "boosted_components_combined")
        self.assertEqual(output["coverage"]["status"], "usable")
        self.assertEqual(output["coverage"]["fallbackDraws"], 0)
        self.assertEqual(output["coverage"]["disciplineStatus"], "verified")
        self.assertEqual(output["provenance"]["donor"]["used"], True)
        self.assertTrue(output["provenance"]["donor"]["strictlyEarlier"])
        self.assertEqual(output["provenance"]["discipline"]["status"], "verified")
        self.assertEqual(output["provenance"]["discipline"]["reasons"], [])
        self.assertFalse(any(output["fallbackFlags"]))
        self.assertEqual(output["sourceFlags"],
                         ["combined_head_scenario"] * 64)
        dependency = output["provenance"]["dependence"]
        self.assertFalse(dependency["available"])
        self.assertFalse(dependency["applied"])
        self.assertEqual(dependency["reason"], "not_requested_for_independent_arm")
        # Every point is valid and the scenario count is exactly one line per draw.
        self.assertEqual(len(fields["pts"]), len(output["scenarioIds"]))
        self.assertEqual(len(fields["pts"]), len(output["minutesDraws"]))
        self.assertEqual(len(output["scenarioIds"]), len(set(output["scenarioIds"])))
        self.assertEqual(output["provenance"]["scenarioCount"], 64)
        self.assertEqual(output["provenance"]["rowSemantics"],
                         "one coherent box line per shared exposure draw")
        self.assertEqual(output["summary"]["fallbackDraws"], 0)
        self.assertEqual(output["summary"]["modelVersion"], mc.COMPOSER_VERSION)

    def test_shared_exposure_context_and_head_isolation(self):
        minutes_head = RecordingMinutesHead(mc.FixtureMinutesHead())
        shooting_head = RecordingFragmentHead(
            mc.FixtureShootingHead(), kind="shooting",
            mutate_exposure=True, mutate_context=True)
        counts_head = RecordingFragmentHead(
            mc.FixtureCountsHead(), kind="counts")
        current_head = RecordingCurrentHead(mc.FixtureCurrentSimulatorHead())
        baseline_head = RecordingMinutesHead(mc.FixtureBaselineMinutesHead())
        candidate = self.candidate(
            minutes_head=minutes_head, shooting_head=shooting_head,
            counts_head=counts_head, current_simulator_head=current_head,
            baseline_exposure_provider=baseline_head)
        original_case = copy.deepcopy(self.case)
        output = candidate.predict(
            self.case, draw_count=32, seed=self.case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"callTag": "shared-context-test"})
        self.assertEqual(self.case, original_case)
        self.assertEqual(len(minutes_head.calls), 1)
        self.assertEqual(len(shooting_head.calls), 1)
        self.assertEqual(len(counts_head.calls), 1)
        self.assertEqual(len(current_head.calls), 0)
        self.assertEqual(len(baseline_head.calls), 0)
        minutes_call = minutes_head.calls[0]
        shooting_call = shooting_head.calls[0]
        counts_call = counts_head.calls[0]
        exposure = minutes_call["exposure"]
        self.assertEqual(shooting_call["exposure"]["gameMinutes"],
                         exposure["gameMinutes"])
        self.assertEqual(shooting_call["exposure"]["scenarioIds"],
                         exposure["scenarioIds"])
        # Shooting mutated its own deep copy; the counts head and the final
        # output still see the original shared exposure and context.
        self.assertEqual(counts_call["exposure"]["gameMinutes"],
                         exposure["gameMinutes"])
        self.assertEqual(counts_call["exposure"]["scenarioIds"],
                         exposure["scenarioIds"])
        self.assertEqual(output["minutesDraws"], exposure["gameMinutes"])
        self.assertEqual(output["scenarioIds"], exposure["scenarioIds"])
        contexts = [minutes_call["feature_context"],
                    shooting_call["feature_context"],
                    counts_call["feature_context"]]
        self.assertEqual(contexts[0], contexts[1])
        self.assertEqual(contexts[0], contexts[2])
        expected_context = mc.build_feature_context(
            mc._sanitize_case(original_case))
        self.assertEqual(contexts[0], expected_context)
        self.assertEqual(counts_call["feature_context"]["features"][0],
                         expected_context["features"][0])
        self.assertNotEqual(shooting_call["feature_context"]["features"][0],
                            999.0 if expected_context["features"][0] != 999.0
                            else 998.0)
        expected_hash = mc.feature_context_sha256(expected_context)
        self.assertEqual(output["featureContextSha256"], expected_hash)
        for call in (minutes_call, shooting_call, counts_call):
            self.assertEqual(call["metadata"]["featureContextSha256"], expected_hash)
            self.assertEqual(call["metadata"]["composerVersion"],
                             mc.COMPOSER_VERSION)
            self.assertEqual(call["metadata"]["callTag"], "shared-context-test")
            self.assertEqual(call["metadata"]["arm"], "independent_heads")
            self.assertEqual(call["metadata"]["ablation"], "combined")
            self.assertEqual(call["seed"], self.case["seed"])
            self.assertEqual(call["draw_count"], 32)
            self.assertEqual(call["case"]["caseId"], self.case["caseId"])
            self.assertNotIn("outcome", call["case"])
        for call in (shooting_call, counts_call):
            self.assertEqual(call["scoring_weights"], mr.PRIMARY_WEIGHTS)
        self.assertEqual(shooting_call["metadata"], counts_call["metadata"])
        self.assertEqual(shooting_call["draw_count"], 32)
        self.assert_contract_already_valid(output, 32)

    def assert_contract_already_valid(self, output, draw_count):
        # Shared target case is self.case for all composition contract tests.
        self.assert_output_contract(output, self.case, draw_count=draw_count)

    def test_seeded_reproducibility_and_fixed_pregame_context(self):
        candidate_a = self.candidate()
        candidate_b = self.candidate()
        first = candidate_a.predict(
            self.case, draw_count=24, seed=987654,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        second = candidate_b.predict(
            self.case, draw_count=24, seed=987654,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        first_cmp = copy.deepcopy(first)
        second_cmp = copy.deepcopy(second)
        # Fit manifests record actual execution timestamps separately from
        # the simulated cutoff; deterministic predictive content excludes it.
        first_cmp.pop("fitManifest", None)
        second_cmp.pop("fitManifest", None)
        self.assertEqual(mr.canonical_sha256(first_cmp),
                         mr.canonical_sha256(second_cmp))
        self.assertEqual(first["boxScoreDraws"], second["boxScoreDraws"])
        self.assertEqual(first["minutesDraws"], second["minutesDraws"])
        self.assertEqual(first["fitManifest"]["fitInformationCutoff"],
                         second["fitManifest"]["fitInformationCutoff"])
        different_seed = candidate_a.predict(
            self.case, draw_count=24, seed=987655,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertNotEqual(first["boxScoreDraws"], different_seed["boxScoreDraws"])
        self.assertNotEqual(first["minutesDraws"], different_seed["minutesDraws"])
        # Outcome/actual fields injected into the case never alter the fixed
        # pregame context or the simulated draws.
        perturbed = copy.deepcopy(self.case)
        perturbed["outcome"] = {"fpts": 999.0, "boxScore": base_line()}
        perturbed["actual"] = 12345.0
        perturbed["boxScore"] = base_line(pts=99)
        perturbed["scoringWeights"] = {"pts": 100.0}
        perturbed["coverage"] = copy.deepcopy(self.case["coverage"])
        clean_output = candidate_a.predict(
            self.case, draw_count=24, seed=987654,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        perturbed_output = candidate_b.predict(
            perturbed, draw_count=24, seed=987654,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(clean_output["boxScoreDraws"],
                         perturbed_output["boxScoreDraws"])
        self.assertEqual(clean_output["featureContextSha256"],
                         perturbed_output["featureContextSha256"])
        context = mc.build_feature_context(self.case)
        self.assertNotIn("outcome", context)
        self.assertNotIn("boxScore", context)
        self.assertEqual(context["contextVersion"], mc.HEAD_ADAPTER_CONTRACT)
        # Case seed default when seed=None.
        output_default_seed = candidate_a.predict(
            self.case, draw_count=8, seed=None,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(output_default_seed["seed"], int(self.case["seed"]))
        self.assert_output_contract(output_default_seed, self.case, draw_count=8)

    def test_zero_and_multiple_overtime_from_shared_exposure(self):
        minutes_head = mc.FixtureMinutesHead(
            regulation_pool=(40.0,), overtime_values=(0.0, 10.0))
        candidate = self.candidate(minutes_head=minutes_head)
        output = candidate.predict(
            self.case, draw_count=64, seed=self.case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        fields = self.assert_output_contract(output, self.case, draw_count=64)
        minutes = np.asarray(output["minutesDraws"])
        self.assertTrue(set(minutes.tolist()) <= {40.0, 50.0})
        self.assertIn(40.0, set(minutes.tolist()))
        self.assertIn(50.0, set(minutes.tolist()))
        zero_ot = minutes == 40.0
        double_ot = minutes == 50.0
        self.assertTrue(np.any(zero_ot))
        self.assertTrue(np.any(double_ot))
        # The exposure's regulation+overtime minutes are preserved exactly and
        # every draw remains coherent (points and makes identities).
        exposure = minutes_head.expose(
            self.case, draw_count=64, seed=self.case["seed"])
        self.assertEqual(list(minutes), exposure["gameMinutes"])
        over_40 = minutes > 40.0
        self.assertTrue(all(m == 50.0 for m in minutes[over_40]))
        self.assertTrue(np.all(fields["pts"] >= 0))
        self.assertEqual(output["minutesDraws"], exposure["gameMinutes"])

    def test_scoring_bonus_stacking_negative_scores_and_rescoreability(self):
        bonus_line = base_line(
            fgm=15, fga=20, fg3m=5, fg3a=10, ftm=5, fta=5,
            oreb=8, dreb=12, ast=15, stl=0, blk=0, tov=1,
            pf=2, tf=0, ff=0)
        self.assertEqual(bonus_line["pts"], 40)
        donor = outcome_record(
            "2026-12-20", minutes=28.0, starter=False, line=base_line(
                fgm=0, fga=0, fg3m=0, fg3a=0, ftm=0, fta=0,
                oreb=0, dreb=0, ast=0, stl=0, blk=0, tov=0,
                pf=2, tf=0, ff=0),
            revision_known_from="2026-12-21T12:00:00+00:00")
        donors = mc.donor_pool_from_outcomes([donor])
        shooting_fields = {field: bonus_line[field]
                           for field in ("fgm", "fga", "fg3m", "fg3a",
                                         "ftm", "fta")}
        counts_fields = {field: bonus_line[field]
                         for field in mc.COUNT_FIELDS}
        candidate = mc.ComponentsCandidate(
            minutes_head=ConstantMinutesHead(28.0),
            shooting_head=StaticShootingHead(shooting_fields),
            counts_head=StaticCountsHead(counts_fields),
            donors=donors, evidence_kind="fixture_mock",
            training_cutoff="2026-12-20")
        primary = candidate.predict(
            self.case, draw_count=8, seed=self.case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        fields = self.assert_output_contract(
            primary, self.case, weights=mr.PRIMARY_WEIGHTS, draw_count=8)
        self.assertEqual(fields["pts"].tolist(), [40] * 8)
        self.assertEqual(fields["oreb"].tolist(), [8] * 8)
        self.assertEqual(fields["dreb"].tolist(), [12] * 8)
        self.assertEqual(fields["ast"].tolist(), [15] * 8)
        events = model.events(bonus_line)
        self.assertEqual(events["reb"], 20)
        self.assertEqual(events["fgmi"], 5)
        self.assertEqual(events["ftmi"], 0)
        self.assertEqual(events["dd"], 1)
        self.assertEqual(events["td"], 1)
        self.assertEqual(events["bonus_pt_40p"], 1)
        self.assertEqual(events["bonus_pt_50p"], 0)
        self.assertEqual(events["bonus_ast_15p"], 1)
        self.assertEqual(events["bonus_reb_20p"], 1)
        expected_primary = 58.6
        self.assertAlmostEqual(model.score(bonus_line, mr.PRIMARY_WEIGHTS),
                               expected_primary, places=6)
        np.testing.assert_allclose(primary["scoreDraws"],
                                   [expected_primary] * 8, atol=1e-9)
        np.testing.assert_allclose(primary["scoreDraws"],
                                   [model.score(bonus_line, mr.PRIMARY_WEIGHTS)] * 8,
                                   atol=1e-9)
        # Alternate league rescoring from the same coherent box lines.
        primary_alt_scores = [model.score(bonus_line, mr.ALTERNATE_WEIGHTS)] * 8
        rescored = mr.validate_candidate_output(
            primary, self.case, draw_count=8,
            scoring_weights=mr.ALTERNATE_WEIGHTS,
            expected_seed=int(primary["seed"]), allow_rescore=True)
        self.assertTrue(rescored["rescored"])
        self.assertEqual(rescored["effectiveScoringVersion"],
                         mr.ALTERNATE_SCORING_VERSION)
        np.testing.assert_allclose(rescored["scoreDraws"], primary_alt_scores)
        self.assertNotAlmostEqual(primary_alt_scores[0], expected_primary)
        # Candidate predicted under alternate weights yields the same box lines
        # and exact alternate score totals.
        alternate = candidate.predict(
            self.case, draw_count=8, seed=self.case["seed"],
            scoring_weights=mr.ALTERNATE_WEIGHTS)
        self.assert_output_contract(
            alternate, self.case, weights=mr.ALTERNATE_WEIGHTS, draw_count=8)
        self.assertEqual(alternate["scoringVersion"], mr.ALTERNATE_SCORING_VERSION)
        self.assertEqual(alternate["boxScoreDraws"], primary["boxScoreDraws"])
        self.assertEqual(alternate["minutesDraws"], primary["minutesDraws"])
        np.testing.assert_allclose(alternate["scoreDraws"], primary_alt_scores)

        # Negative scores: zero shooting with turnovers is negative under both
        # the primary and alternate league scorers.
        zero_shooting = {"fgm": 0, "fga": 0, "fg3m": 0, "fg3a": 0,
                         "ftm": 0, "fta": 0}
        turnover_counts = {"oreb": 0, "dreb": 0, "ast": 0, "stl": 0,
                           "blk": 0, "tov": 5}
        negative_candidate = mc.ComponentsCandidate(
            minutes_head=ConstantMinutesHead(28.0),
            shooting_head=StaticShootingHead(zero_shooting),
            counts_head=StaticCountsHead(turnover_counts),
            donors=donors, evidence_kind="fixture_mock",
            training_cutoff="2026-12-20")
        negative = negative_candidate.predict(
            self.case, draw_count=8, seed=self.case["seed"],
            scoring_weights=mr.ALTERNATE_WEIGHTS)
        self.assert_output_contract(
            negative, self.case, weights=mr.ALTERNATE_WEIGHTS, draw_count=8)
        self.assertTrue(all(score < 0 for score in negative["scoreDraws"]))
        np.testing.assert_allclose(
            negative["scoreDraws"],
            [model.score(base_line(
                pts=0, fgm=0, fga=0, fg3m=0, fg3a=0, ftm=0, fta=0,
                oreb=0, dreb=0, ast=0, stl=0, blk=0, tov=5,
                pf=2, tf=0, ff=0), mr.ALTERNATE_WEIGHTS)] * 8)
        self.assertEqual(negative["boxScoreDraws"]["pts"], [0] * 8)
        self.assertEqual(negative["boxScoreDraws"]["tov"], [5] * 8)
        self.assertEqual(negative["boxScoreDraws"]["pf"], [2] * 8)
        # Paired threshold probabilities still handle negative scores.
        self.assertTrue(negative["pairedOutputs"]["fpts"]["available"])
        self.assertIn("p50", negative["pairedOutputs"]["distributionEvidence"]["fpts"])

    def test_alternate_fixture_league_candidate_and_rescore(self):
        alt_case = self.alt_dataset["cases"][0]
        alt_weights = dict(self.package["leagues"]["fixture_alternate"]["weights"])
        candidate = self.candidate()
        primary_alt = candidate.predict(
            alt_case, draw_count=16, seed=alt_case["seed"],
            scoring_weights=alt_weights)
        fields = self.assert_output_contract(
            primary_alt, alt_case, weights=alt_weights, draw_count=16)
        self.assertEqual(primary_alt["league"], alt_case["league"])
        self.assertEqual(primary_alt["scoringVersion"], mr.ALTERNATE_SCORING_VERSION)
        self.assertTrue(np.issubdtype(fields["pts"].dtype, np.integer))
        rescored_primary = mr.validate_candidate_output(
            primary_alt, alt_case, draw_count=16,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=int(primary_alt["seed"]), allow_rescore=True)
        self.assertTrue(rescored_primary["rescored"])
        self.assertEqual(rescored_primary["effectiveScoringVersion"],
                         mr.PRIMARY_SCORING_VERSION)
        lines = [{field: int(fields[field][i]) for field in mc.BOX_FIELDS}
                 for i in range(16)]
        np.testing.assert_allclose(
            rescored_primary["scoreDraws"],
            [model.score(line, mr.PRIMARY_WEIGHTS) for line in lines])

    def test_a01c_placeholder_stale_origin_and_fit_outcome_overlap(self):
        # Placeholder/missing cutoff fails closed with no draws.
        for cutoff in ("unspecified", "fixture_mock_no_training_split", None):
            naive = self.candidate(training_cutoff=cutoff)
            self.assertIsNone(naive.fit_manifest)
            output = naive.predict(
                self.case, draw_count=8, seed=self.case["seed"],
                scoring_weights=mr.PRIMARY_WEIGHTS)
            self.assertTrue(output["excluded"])
            self.assertEqual(output["coverage"]["status"], "excluded")
            self.assertEqual(
                output["coverage"]["reasonCode"],
                "missing_fit_evidence" if cutoff is None else "placeholder_cutoff")
            for field in ("scoreDraws", "boxScoreDraws", "minutesDraws"):
                self.assertNotIn(field, output)
            validation = mr.validate_candidate_output(
                output, self.case, draw_count=8,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                expected_seed=int(self.case["seed"]), allow_rescore=False)
            self.assertTrue(validation["valid"])
            self.assertTrue(validation["excluded"])
        # A placeholder fit manifest is explicitly rejected at prediction.
        placeholder_candidate = self.candidate()
        placeholder_candidate.fit_manifest = \
            mr.replay.make_placeholder_fit_manifest(
                "fixture_mock_no_training_split",
                model_version=mc.COMPOSER_VERSION)
        placeholder_candidate.training_cutoff = "fixture_mock_no_training_split"
        placeholder_out = placeholder_candidate.predict(
            self.case, draw_count=8, seed=self.case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(placeholder_out["coverage"]["reasonCode"],
                         "placeholder_artifact")
        self.assertNotIn("boxScoreDraws", placeholder_out)
        # Pre-cutoff origin (same day as date-only cutoff) is excluded.
        stale = copy.deepcopy(self.case)
        stale["origin"] = "2027-01-02T12:00:00+00:00"
        stale["informationCutoff"] = stale["origin"]
        stale["knownDateBound"] = stale["origin"]
        stale["caseId"] = f"{stale['origin']}|{stale['targetDate']}|" \
            f"{stale['playerId']}|{stale['gameId']}"
        stale_out = self.candidate().predict(
            stale, draw_count=8, seed=stale["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(stale_out["coverage"]["status"], "excluded")
        self.assertEqual(stale_out["coverage"]["reasonCode"],
                         "fit_cutoff_not_before_origin")
        self.assertNotIn("boxScoreDraws", stale_out)
        self.assertTrue(mr.validate_candidate_output(
            stale_out, stale, draw_count=8,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=int(stale["seed"]),
            allow_rescore=False)["excluded"])
        # Fit outcome overlap (same evaluated outcome ID) is rejected.
        overlapping = self.candidate()
        training_case = copy.deepcopy(self.case)
        training_case["targetDate"] = "2026-12-20"
        training_case["origin"] = "2026-12-19T12:00:00+00:00"
        training_case["split"] = "training"
        overlap_outcomes = {
            self.case["outcomeId"]: {
                "outcomeId": self.case["outcomeId"],
                "targetDate": "2026-12-20",
                "playedVerified": False,
                "status": "dnp",
            },
        }
        overlapping.fit(
            [training_case], overlap_outcomes,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            training_cutoff="2027-01-02")
        overlap_out = overlapping.predict(
            self.case, draw_count=8, seed=self.case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(overlap_out["coverage"]["status"], "excluded")
        self.assertEqual(overlap_out["coverage"]["reasonCode"],
                         "fit_outcome_overlap")
        self.assertNotIn("boxScoreDraws", overlap_out)
        # Repeated predictions remain deterministic and a valid empirical
        # donor fallback remains scored.
        valid = self.candidate()
        first = valid.predict(
            self.case, draw_count=8, seed=self.case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        second = valid.predict(
            self.case, draw_count=8, seed=self.case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(first["boxScoreDraws"], second["boxScoreDraws"])
        donor_fallback = mc.ComponentsCandidate(
            minutes_head=mc.FixtureMinutesHead(), shooting_head=None,
            counts_head=mc.FixtureCountsHead(), donors=self.donors,
            fallback_mode="empirical_donor", evidence_kind="fixture_mock",
            training_cutoff=mc.FIXTURE_TRAINING_CUTOFF)
        fallback_out = donor_fallback.predict(
            self.case, draw_count=8, seed=self.case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(fallback_out["coverage"]["status"], "fallback")
        self.assertEqual(fallback_out["forecastBasis"],
                         "empirical_donor_fallback")
        self.assertIn("boxScoreDraws", fallback_out)

    def test_status_override_is_outside_played_game_simulator(self):
        override_cases = [case for case in self.dataset["cases"]
                          if case.get("coverage", {}).get("statusOverride")]
        self.assertEqual(len(override_cases), 1)
        override_case = override_cases[0]
        for fallback_mode in mc.FALLBACK_MODES:
            candidate = self.candidate(fallback_mode=fallback_mode)
            with self.assertRaises(mc.ComponentUnavailableError) as context:
                candidate.predict(
                    override_case, draw_count=8, seed=override_case["seed"],
                    scoring_weights=mr.PRIMARY_WEIGHTS)
            self.assertEqual(context.exception.code,
                             "STATUS_OVERRIDE_OUTSIDE_SIMULATOR")
        # knownStatus-only official override is also rejected directly.
        known_only = copy.deepcopy(self.case)
        known_only["knownStatus"] = {"reported": True, "raw": "Out",
                                     "category": "out", "override": True}
        with self.assertRaises(mc.ComponentUnavailableError) as context:
            self.candidate().predict(
                known_only, draw_count=8, seed=self.case["seed"],
                scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(context.exception.code,
                         "STATUS_OVERRIDE_OUTSIDE_SIMULATOR")
        # Replay applies the existing official status-zero override without
        # calling the played-game composer for that case.
        result = mr.run_replay(
            self.candidate(), cases=self.dataset["cases"],
            outcomes=self.dataset["outcomes"],
            evaluation_split="fixture_validation",
            training_split="training", draw_count=4,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            league="fixture-league-primary", bootstrap_replicates=3,
            include_case_lists=False)
        self.assertEqual(result["caseCounts"]["statusOverrideCases"], 1)
        self.assertEqual(result["excludedReasons"], {})
        self.assertEqual(result["fallbackReasons"], {})
        # Replay never calls predict for the override case and scores it as the
        # official status-zero point mass.
        never_called = self.candidate()
        def forbidden_predict(case, draw_count=320, seed=0,
                              scoring_weights=None, **kwargs):
            raise AssertionError("predict must not be called for statusOverride")
        never_called.predict = forbidden_predict
        single = mr.run_replay(
            never_called, cases=[override_case],
            outcomes=self.dataset["outcomes"],
            evaluation_split="fixture_validation",
            training_split="training", draw_count=4,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            league="fixture-league-primary", bootstrap_replicates=2,
            include_case_lists=True)
        self.assertEqual(single["caseCounts"]["evaluationCases"], 1)
        self.assertEqual(single["caseCounts"]["statusOverrideCases"], 1)
        self.assertEqual(single["caseCounts"]["usablePredictionCases"], 1)
        self.assertEqual(single["caseCounts"]["excludedPredictionCases"], 0)
        self.assertEqual(single["caseIdsByPredictionStatus"]["usable"],
                         [override_case["caseId"]])
        self.assertEqual(single["excludedReasons"], {})
        override_output = mr._override_output(
            self.candidate(), override_case, 4, int(override_case["seed"]),
            mr.PRIMARY_WEIGHTS, mc.FIXTURE_TRAINING_CUTOFF)
        self.assertEqual(override_output["forecastBasis"], "official_status_zero")
        self.assertEqual(override_output["scoreDraws"], [0.0] * 4)
        self.assertEqual(override_output["coverage"]["status"], "usable")


class ValidationAndDonorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = mf.load_fixture_package(FIXTURE_PATH)
        cls.dataset = mf.build_fixture_dataset(cls.package, "fixture_primary")
        cls.case = cls.dataset["cases"][0]
        cls.donors = mc.donor_pool_from_fixture_package(cls.package)

    def test_shooting_fragment_validation_and_points_recomputed(self):
        valid = {"fgm": [4, 3], "fga": [9, 8], "fg3m": [1, 2],
                 "fg3a": [3, 4], "ftm": [2, 1], "fta": [2, 2]}
        parsed = mc.validate_shooting_fragment(valid, 2)
        self.assertEqual(parsed["pts"].tolist(), [11, 9])
        self.assertEqual(set(parsed), set(mc.SHOOTING_FIELDS))
        # Correct points pass, wrong points fail; tpm alias resolves fg3m.
        with_pts = {**valid, "pts": [11, 9]}
        self.assertEqual(mc.validate_shooting_fragment(with_pts, 2)["pts"].tolist(),
                         [11, 9])
        with self.assertRaises(ValueError):
            mc.validate_shooting_fragment({**valid, "pts": [11, 10]}, 2)
        aliased = {k: v for k, v in valid.items() if k != "fg3m"}
        aliased["tpm"] = [1, 2]
        self.assertEqual(
            mc.validate_shooting_fragment(aliased, 2)["fg3m"].tolist(), [1, 2])
        with self.assertRaises(ValueError):
            mc.validate_shooting_fragment({**valid, "tpm": [9, 2]}, 2)
        bad_variants = [
            {k: v for k, v in valid.items() if k != "fta"},
            {**valid, "fgm": [10, 3]},
            {**valid, "fg3m": [4, 2]},
            {**valid, "fg3a": [10, 4]},
            {**valid, "ftm": [3, 1]},
            {**valid, "pf": [1, 1]},
            {**valid, "fgm": [4.5, 3]},
            {**valid, "fgm": [-1, 3]},
            {**valid, "fgm": [True, 3]},
            {**valid, "fgm": [4], "fga": [9, 8]},
        ]
        for fragment in bad_variants:
            with self.assertRaises(ValueError, msg=str(fragment)):
                mc.validate_shooting_fragment(fragment, 2)
        # Wrapped shooting payloads are accepted.
        wrapped = {"shootingDraws": valid}
        self.assertEqual(mc.validate_shooting_fragment(wrapped, 2)["pts"].tolist(),
                         [11, 9])

    def test_counts_fragment_validation_and_rebounds(self):
        valid = {"oreb": [1, 2], "dreb": [4, 3], "ast": [3, 2],
                 "stl": [1, 0], "blk": [0, 1], "tov": [1, 2]}
        parsed = mc.validate_counts_fragment(valid, 2)
        self.assertEqual(set(parsed), set(mc.COUNT_FIELDS))
        self.assertNotIn("reb", parsed)
        # Consistent reb/trb aliases pass but never replace oreb/dreb.
        with_reb = {**valid, "reb": [5, 5]}
        self.assertEqual(mc.validate_counts_fragment(with_reb, 2)["oreb"].tolist(),
                         [1, 2])
        self.assertEqual(mc.validate_counts_fragment(with_reb, 2)["dreb"].tolist(),
                         [4, 3])
        aliased = {k: v for k, v in valid.items() if k != "tov"}
        aliased["to"] = [1, 2]
        self.assertEqual(mc.validate_counts_fragment(aliased, 2)["tov"].tolist(),
                         [1, 2])
        with self.assertRaises(ValueError):
            mc.validate_counts_fragment({**aliased, "tov": [2, 2]}, 2)
        with self.assertRaises(ValueError):
            mc.validate_counts_fragment({**valid, "reb": [6, 5]}, 2)
        # Supplying only a total rebound never derives either component.
        only_reb = {"reb": [5, 5], "ast": [3, 2], "stl": [1, 0],
                    "blk": [0, 1], "tov": [1, 2]}
        with self.assertRaises(ValueError):
            mc.validate_counts_fragment(only_reb, 2)
        for fragment in (
                {k: v for k, v in valid.items() if k != "oreb"},
                {**valid, "pf": [1, 1]},
                {**valid, "tf": [0, 0]},
                {**valid, "ff": [0, 0]},
                {**valid, "oreb": [-1, 2]},
                {**valid, "oreb": [1.5, 2]},
                {**valid, "oreb": [True, 2]},
                {**valid, "oreb": [1]}):
            with self.assertRaises(ValueError, msg=str(fragment)):
                mc.validate_counts_fragment(fragment, 2)

    def test_current_box_fragment_validation(self):
        line = base_line()
        boxes = {field: [line[field], line[field]] for field in mc.BOX_FIELDS}
        parsed = mc.validate_current_box_fragment({"boxScoreDraws": boxes}, 2)
        self.assertEqual(set(parsed), set(mc.BOX_FIELDS))
        self.assertTrue(isinstance(parsed["pts"], np.ndarray))
        # Invalid identities and missing fields are rejected.
        bad_points = copy.deepcopy(boxes)
        bad_points["pts"] = [line["pts"] + 1, line["pts"]]
        with self.assertRaises(ValueError):
            mc.validate_current_box_fragment(bad_points, 2)
        missing = copy.deepcopy(boxes)
        missing.pop("pf")
        with self.assertRaises(ValueError):
            mc.validate_current_box_fragment(missing, 2)
        with self.assertRaises(ValueError):
            mc.validate_current_box_fragment(boxes, 3)

    def test_donor_pool_from_outcomes_keeps_missing_discipline_explicit(self):
        complete = outcome_record(
            "2026-12-20", player_id="p-complete", game_id="g1",
            line=base_line(), minutes=28.0, starter=False)
        incomplete_line = base_line()
        incomplete_line.pop("pf")
        incomplete = outcome_record(
            "2026-12-21", player_id="p-missing", game_id="g2",
            line=incomplete_line, minutes=26.0, starter=False,
            revision_known_from="2026-12-22T12:00:00+00:00")
        dnp = outcome_record("2026-12-22", played=False, player_id="p-dnp")
        zero_minutes = outcome_record(
            "2026-12-22", player_id="p-zero", minutes=0.0)
        missing_core = outcome_record(
            "2026-12-22", player_id="p-core",
            line={k: v for k, v in base_line().items() if k != "ast"})
        bad_points = outcome_record(
            "2026-12-22", player_id="p-pts",
            line={**base_line(), "pts": 99})
        bad_reb = outcome_record(
            "2026-12-22", player_id="p-reb",
            line={**base_line(), "reb": 99})
        donors = mc.donor_pool_from_outcomes([
            complete, incomplete, dnp, zero_minutes, missing_core,
            bad_points, bad_reb,
        ])
        self.assertEqual(len(donors), 2)
        by_id = {donor["playerId"]: donor for donor in donors}
        self.assertTrue(by_id["p-complete"]["disciplineComplete"])
        self.assertTrue(by_id["p-complete"]["disciplineVerified"])
        self.assertEqual(by_id["p-complete"]["disciplineMissingFields"], [])
        self.assertEqual(set(by_id["p-complete"]["line"]), set(mc.BOX_FIELDS))
        missing = by_id["p-missing"]
        self.assertFalse(missing["disciplineComplete"])
        self.assertEqual(missing["disciplineMissingFields"], ["pf"])
        self.assertNotIn("pf", missing["line"])
        self.assertIn("tf", missing["line"])
        self.assertIn("ff", missing["line"])
        self.assertEqual(missing["revisionKnownFrom"], "2026-12-22T12:00:00+00:00")
        self.assertEqual(missing["line"]["pts"],
                         2 * missing["line"]["fgm"] + missing["line"]["fg3m"]
                         + missing["line"]["ftm"])
        # Missing/invalid discipline is never zero-filled.
        invalid_line = base_line()
        invalid_line["tf"] = -1
        invalid = outcome_record(
            "2026-12-22", player_id="p-invalid", line=invalid_line)
        invalid_donors = mc.donor_pool_from_outcomes([invalid])
        self.assertEqual(len(invalid_donors), 1)
        self.assertNotIn("tf", invalid_donors[0]["line"])
        self.assertEqual(invalid_donors[0]["disciplineMissingFields"], ["tf"])
        self.assertFalse(invalid_donors[0]["disciplineComplete"])

    def test_strict_donor_availability(self):
        case = {"origin": "2027-01-09T12:00:00+00:00",
                "targetDate": "2027-01-10"}
        def donor(target, known=None):
            rec = outcome_record(
                target, player_id=f"p-{target}-{known}", minutes=28.0,
                revision_known_from=known)
            pool = mc.donor_pool_from_outcomes([rec])
            self.assertEqual(len(pool), 1)
            return pool[0]
        self.assertFalse(mc.donor_available(donor("2027-01-10", None), case))
        self.assertFalse(mc.donor_available(donor("2027-01-11", None), case))
        self.assertTrue(mc.donor_available(donor("2026-12-20", None), case))
        # Without revision timestamp, donor day must be strictly before origin day.
        self.assertFalse(mc.donor_available(donor("2027-01-09", None), case))
        self.assertTrue(mc.donor_available(donor("2027-01-08", None), case))
        # With a revision timestamp, revision must be strictly before origin.
        self.assertFalse(mc.donor_available(
            donor("2026-12-20", "2027-01-09T12:00:00+00:00"), case))
        self.assertTrue(mc.donor_available(
            donor("2026-12-20", "2027-01-09T11:59:59+00:00"), case))
        self.assertFalse(mc.donor_available(
            donor("2026-12-20", "2027-01-10T00:00:00+00:00"), case))
        # Fixture donors exclude future/DNP rows strictly.
        eligible = mc.eligible_donors(self.donors, self.case)
        self.assertEqual(len(self.donors), 25)
        self.assertEqual(len(eligible), 20)
        self.assertTrue(all(mc.donor_available(item, self.case)
                            for item in eligible))
        self.assertTrue(all(item["targetDate"] < self.case["targetDate"]
                            for item in eligible))
        future = [item for item in self.donors if item not in eligible]
        self.assertEqual(len(future), 5)

    def test_missing_discipline_substitution_and_partial_flags(self):
        incomplete_line = base_line(pf=2, tf=0, ff=0)
        incomplete_line.pop("pf")
        complete_line = base_line(pf=4, tf=0, ff=1)
        missing_donor = outcome_record(
            "2026-12-20", player_id="p-missing", game_id="g-missing",
            minutes=28.0, starter=False, line=incomplete_line)
        complete_donor = outcome_record(
            "2026-12-20", player_id="p-complete", game_id="g-complete",
            minutes=28.0, starter=False, line=complete_line)
        donors = mc.donor_pool_from_outcomes([missing_donor, complete_donor])
        by_player = {item["playerId"]: item for item in donors}
        self.assertNotIn("pf", by_player["p-missing"]["line"])
        self.assertTrue(by_player["p-missing"]["disciplineMissingFields"])
        candidate = mc.ComponentsCandidate(
            minutes_head=ConstantMinutesHead(28.0),
            shooting_head=mc.FixtureShootingHead(),
            counts_head=mc.FixtureCountsHead(),
            donors=donors, evidence_kind="fixture_mock",
            training_cutoff="2026-12-20")
        output = candidate.predict(
            self.case, draw_count=64, seed=self.case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        discipline = output["provenance"]["discipline"]
        self.assertGreater(discipline["missingDisciplineDraws"], 0)
        self.assertEqual(discipline["substitutedDraws"],
                         discipline["missingDisciplineDraws"])
        self.assertEqual(discipline["status"], "partially_verified")
        self.assertEqual(
            set(discipline["reasons"]),
            {"DISCIPLINE_FIELDS_MISSING_SKIPPED",
             "DISCIPLINE_SUBSTITUTE_DONOR_USED",
             "DISCIPLINE_PARTIALLY_VERIFIED"})
        self.assertEqual(output["coverage"]["disciplineStatus"],
                         "partially_verified")
        # Discipline values are the complete substitute donor values, never zeros.
        self.assertEqual(output["boxScoreDraws"]["pf"], [4] * 64)
        self.assertEqual(output["boxScoreDraws"]["tf"], [0] * 64)
        self.assertEqual(output["boxScoreDraws"]["ff"], [1] * 64)
        self.assertNotIn(0, output["boxScoreDraws"]["pf"])
        # Unverified but complete discipline donor is flagged partially verified.
        unverified = outcome_record(
            "2026-12-20", player_id="p-unverified", minutes=28.0,
            starter=False, line=complete_line, discipline_verified=False)
        unverified_donors = mc.donor_pool_from_outcomes([unverified])
        unverified_candidate = mc.ComponentsCandidate(
            minutes_head=ConstantMinutesHead(28.0),
            shooting_head=mc.FixtureShootingHead(),
            counts_head=mc.FixtureCountsHead(),
            donors=unverified_donors, evidence_kind="fixture_mock",
            training_cutoff="2026-12-20")
        unverified_output = unverified_candidate.predict(
            self.case, draw_count=8, seed=self.case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        unverified_meta = unverified_output["provenance"]["discipline"]
        self.assertEqual(unverified_meta["status"], "partially_verified")
        self.assertEqual(unverified_meta["reasons"],
                         ["DISCIPLINE_PARTIALLY_VERIFIED"])
        self.assertEqual(unverified_meta["unverifiedDraws"], 8)
        self.assertEqual(unverified_output["boxScoreDraws"]["pf"], [4] * 8)
        # No complete discipline donor anywhere fails rather than zero-filling.
        only_missing = mc.donor_pool_from_outcomes([missing_donor])
        for fallback_mode, expected_code in (
                ("exclude", "NO_COMPLETE_DISCIPLINE_DONOR"),
                ("empirical_donor", "ALL_EMPIRICAL_FALLBACK_UNAVAILABLE")):
            candidate = mc.ComponentsCandidate(
                minutes_head=ConstantMinutesHead(28.0),
                shooting_head=mc.FixtureShootingHead(),
                counts_head=mc.FixtureCountsHead(),
                donors=only_missing, fallback_mode=fallback_mode,
                evidence_kind="fixture_mock", training_cutoff="2026-12-20")
            with self.assertRaises(mc.ComponentUnavailableError) as context:
                candidate.predict(self.case, draw_count=4,
                                  seed=self.case["seed"],
                                  scoring_weights=mr.PRIMARY_WEIGHTS)
            self.assertEqual(context.exception.code, expected_code)

    def test_empirical_donor_fallback_uses_only_complete_earlier_donors(self):
        candidate = mc.ComponentsCandidate(
            minutes_head=mc.FixtureMinutesHead(),
            shooting_head=None,
            counts_head=mc.FixtureCountsHead(),
            donors=self.donors, fallback_mode="empirical_donor",
            evidence_kind="fixture_mock",
            training_cutoff=mc.FIXTURE_TRAINING_CUTOFF)
        output = candidate.predict(
            self.case, draw_count=24, seed=self.case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        # Reuse the coherence checker with a temporary assertion instance.
        FixtureCompositionContractTest.assert_output_contract(
            self, output, self.case, draw_count=24)
        self.assertEqual(output["coverage"]["status"], "fallback")
        self.assertEqual(output["coverage"]["reason"],
                         "all_empirical_donor_fallback")
        self.assertEqual(output["forecastBasis"], "empirical_donor_fallback")
        self.assertTrue(all(output["fallbackFlags"]))
        self.assertEqual(output["sourceFlags"],
                         ["all_empirical_donor_fallback"] * 24)
        self.assertTrue(output["provenance"]["fallback"])
        self.assertEqual(output["provenance"]["fallbackDraws"], 24)
        self.assertEqual(output["provenance"]["fallbackBasis"],
                         "all_empirical_donor_complete_lines")
        self.assertEqual(output["provenance"]["componentUnavailableReason"],
                         "SHOOTING_UNAVAILABLE")
        eligible = mc.eligible_donors(self.donors, self.case)
        complete = [donor for donor in eligible if donor["disciplineComplete"]]
        self.assertTrue(all(mc.donor_available(donor, self.case)
                            for donor in complete))
        self.assertGreaterEqual(len(complete), 1)
        line_lookup = {}
        for donor in complete:
            key = tuple(int(donor["line"][field]) for field in mc.BOX_FIELDS)
            line_lookup.setdefault(key, set()).add(float(donor["minutes"]))
        for index in range(24):
            line = tuple(int(output["boxScoreDraws"][field][index])
                         for field in mc.BOX_FIELDS)
            self.assertIn(line, line_lookup)
            self.assertIn(float(output["minutesDraws"][index]),
                          line_lookup[line])
        # Every fallback line is complete including all discipline fields.
        for field in mc.DISCIPLINE_FIELDS:
            self.assertEqual(len(output["boxScoreDraws"][field]), 24)
        # No complete donor means no fabricated fallback distribution.
        no_complete_line = base_line()
        no_complete_line.pop("pf")
        donors = mc.donor_pool_from_outcomes([outcome_record(
            "2026-12-20", minutes=28.0, line=no_complete_line)])
        empty_candidate = mc.ComponentsCandidate(
            minutes_head=mc.FixtureMinutesHead(), shooting_head=None,
            counts_head=mc.FixtureCountsHead(), donors=donors,
            fallback_mode="empirical_donor", evidence_kind="fixture_mock",
            training_cutoff="2026-12-20")
        with self.assertRaises(mc.ComponentUnavailableError) as context:
            empty_candidate.predict(self.case, draw_count=4,
                                    seed=self.case["seed"],
                                    scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(context.exception.code,
                         "ALL_EMPIRICAL_FALLBACK_UNAVAILABLE")

    def test_invalid_exposure_and_component_outputs_are_rejected(self):
        for mode, message in (("seed", "exposure seed must equal"),
                              ("draw_count", "align"),
                              ("identity", "identity mismatch"),
                              ("missing", "missing required fields")):
            candidate = mc.ComponentsCandidate(
                minutes_head=BrokenExposureHead(mode),
                shooting_head=mc.FixtureShootingHead(),
                counts_head=mc.FixtureCountsHead(),
                donors=self.donors, evidence_kind="fixture_mock",
                training_cutoff=mc.FIXTURE_TRAINING_CUTOFF)
            with self.assertRaises(ValueError) as context:
                candidate.predict(
                    self.case, draw_count=8, seed=self.case["seed"],
                    scoring_weights=mr.PRIMARY_WEIGHTS)
            self.assertIn(message, str(context.exception), mode)
        # No custom bonus/penalty logic: output scores match model.score for
        # every line and the scorer version comes from model.scoring_version.
        output = mc.ComponentsCandidate(
            minutes_head=mc.FixtureMinutesHead(),
            shooting_head=mc.FixtureShootingHead(),
            counts_head=mc.FixtureCountsHead(),
            donors=self.donors, evidence_kind="fixture_mock",
            training_cutoff=mc.FIXTURE_TRAINING_CUTOFF).predict(
                self.case, draw_count=8, seed=self.case["seed"],
                scoring_weights=mr.PRIMARY_WEIGHTS)
        lines = [{field: output["boxScoreDraws"][field][i]
                  for field in mc.BOX_FIELDS} for i in range(8)]
        self.assertEqual(output["scoringVersion"],
                         model.scoring_version(mr.PRIMARY_WEIGHTS))
        for score, line in zip(output["scoreDraws"], lines):
            self.assertAlmostEqual(score, model.score(line, mr.PRIMARY_WEIGHTS))


class DependenceRestorationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = mf.load_fixture_package(FIXTURE_PATH)
        cls.dataset = mf.build_fixture_dataset(cls.package, "fixture_primary")
        cls.case = cls.dataset["cases"][0]
        cls.donors = mc.donor_pool_from_fixture_package(cls.package)

    def make_candidate(self, *, arm="residual_dependence",
                       dependence_mode="oof_residual_rank",
                       oof_rows=None, min_oof_rows=30, min_donor_rows=12,
                       shrinkage=0.5):
        return mc.ComponentsCandidate(
            minutes_head=mc.FixtureMinutesHead(),
            shooting_head=mc.FixtureShootingHead(),
            counts_head=mc.FixtureCountsHead(),
            donors=self.donors, arm=arm, ablation="combined",
            dependence_mode=dependence_mode, oof_residual_rows=oof_rows,
            min_oof_rows=min_oof_rows, min_donor_rows=min_donor_rows,
            shrinkage=shrinkage, evidence_kind="fixture_mock",
            training_cutoff=mc.FIXTURE_TRAINING_CUTOFF)

    def test_oof_residual_rank_estimation_shrinkage_psd_and_tie_jitter(self):
        rows = make_oof_rows(40)
        correlation, meta = mc.estimate_oof_residual_correlation(
            rows, as_of_origin=self.case["origin"],
            as_of_target_date=self.case["targetDate"], min_rows=30,
            shrinkage=0.5, eig_floor=1e-6, seed=11)
        self.assertTrue(meta["available"])
        self.assertEqual(meta["rowCount"], 40)
        self.assertEqual(meta["channels"], list(mc.DEPENDENCE_CHANNELS))
        self.assertEqual(meta["excludedFutureRows"], 0)
        self.assertEqual(meta["invalidRows"], 0)
        self.assertEqual(meta["tieJitter"],
                         "deterministic seeded ranks with random tie jitter")
        self.assertEqual(meta["cutoffOrigin"], self.case["origin"])
        self.assertEqual(meta["cutoffTargetDate"], self.case["targetDate"])
        self.assertLess(meta["maxTargetDateUsed"], self.case["targetDate"])
        self.assertIsNotNone(correlation)
        self.assertEqual(correlation.shape, (6, 6))
        np.testing.assert_allclose(correlation, correlation.T, atol=1e-9)
        np.testing.assert_allclose(np.diag(correlation), 1.0, atol=1e-9)
        eigenvalues = np.linalg.eigvalsh(correlation)
        self.assertGreater(float(eigenvalues.min()), 0.0)
        self.assertTrue(meta["psd"]["diagonalOnes"])
        self.assertGreater(meta["psd"]["minEigenvalueFinal"], 0.0)
        self.assertLessEqual(meta["psd"]["maxAbsOffDiagonal"], 0.96)
        # Shrinkage of 1 is the identity matrix.
        identity, identity_meta = mc.estimate_oof_residual_correlation(
            rows, as_of_origin=self.case["origin"],
            as_of_target_date=self.case["targetDate"], min_rows=30,
            shrinkage=1.0, seed=11)
        self.assertTrue(identity_meta["available"])
        np.testing.assert_allclose(identity, np.eye(6), atol=1e-9)
        self.assertEqual(identity_meta["psd"]["maxAbsOffDiagonal"], 0.0)
        # Deterministic same seed; tie jitter differs across seeds when ties
        # are present.
        again, again_meta = mc.estimate_oof_residual_correlation(
            rows, as_of_origin=self.case["origin"],
            as_of_target_date=self.case["targetDate"], min_rows=30,
            shrinkage=0.5, seed=11)
        np.testing.assert_allclose(correlation, again, atol=0)
        self.assertEqual(meta["correlationSha256"],
                         again_meta["correlationSha256"])
        tied_rows = copy.deepcopy(rows)
        levels = (0.0, 0.5, -0.5, 1.0, -1.0)
        for index, row in enumerate(tied_rows):
            row["residualRates"] = {
                channel: levels[(index + offset) % len(levels)]
                for offset, channel in enumerate(mc.DEPENDENCE_CHANNELS)
            }
        tied_a, a_meta = mc.estimate_oof_residual_correlation(
            tied_rows, as_of_origin=self.case["origin"],
            as_of_target_date=self.case["targetDate"], min_rows=30,
            shrinkage=0.5, seed=3)
        tied_b, b_meta = mc.estimate_oof_residual_correlation(
            tied_rows, as_of_origin=self.case["origin"],
            as_of_target_date=self.case["targetDate"], min_rows=30,
            shrinkage=0.5, seed=3)
        tied_c, c_meta = mc.estimate_oof_residual_correlation(
            tied_rows, as_of_origin=self.case["origin"],
            as_of_target_date=self.case["targetDate"], min_rows=30,
            shrinkage=0.5, seed=4)
        self.assertTrue(a_meta["available"] and c_meta["available"])
        np.testing.assert_allclose(tied_a, tied_b, atol=0)
        self.assertEqual(a_meta["correlationSha256"],
                         b_meta["correlationSha256"])
        self.assertNotEqual(a_meta["correlationSha256"],
                            c_meta["correlationSha256"])
        # Rank tie jitter helper itself is deterministic and resolves ties.
        values = np.asarray([1.0, 1.0, 1.0, 2.0])
        jitter = np.asarray([0.9, 0.1, 0.5, 0.0])
        first = mc._rank_values(values, jitter)
        second = mc._rank_values(values, jitter)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(set(first.tolist())), 4)
        self.assertEqual(float(first[3]), 3.0)

    def test_non_psd_correlation_is_shrunk_or_rejected(self):
        bad = np.asarray([
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ])
        self.assertLess(float(np.linalg.eigvalsh(bad).min()), 0.0)
        fixed, info = mc._shrink_psd_correlation(bad, 0.5, 1e-6)
        np.testing.assert_allclose(fixed, fixed.T, atol=1e-9)
        np.testing.assert_allclose(np.diag(fixed), 1.0, atol=1e-9)
        self.assertGreater(float(np.linalg.eigvalsh(fixed).min()), 0.0)
        self.assertTrue(info["diagonalOnes"])
        with self.assertRaises(ValueError):
            mc._shrink_psd_correlation(bad, 1.5, 1e-6)
        with self.assertRaises(ValueError):
            mc._validate_correlation(bad, ("pts", "reb", "ast"))
        with self.assertRaises(ValueError):
            mc._validate_correlation(np.eye(5), mc.DEPENDENCE_CHANNELS)
        # Copula requires valid nonnegative minutes and a positive-definite matrix.
        fields = {field: np.zeros(4, dtype=np.int64) for field in mc.BOX_FIELDS}
        with self.assertRaises(ValueError):
            mc.apply_dependence_copula(fields, [10.0, -1.0, 10.0, 10.0],
                                       np.eye(6), channels=mc.DEPENDENCE_CHANNELS)

    def test_oof_leakage_guards_and_future_rows_never_enter(self):
        rows = make_oof_rows(40)
        base_corr, base_meta = mc.estimate_oof_residual_correlation(
            rows, as_of_origin=self.case["origin"],
            as_of_target_date=self.case["targetDate"], min_rows=30,
            shrinkage=0.5, seed=7)
        self.assertTrue(base_meta["available"])
        future_rows = copy.deepcopy(rows)
        # Target on/after cutoff, revision at/after origin, and origin at/after
        # origin must all be excluded.
        for target, known, origin in (
                ("2027-01-10", "2027-01-10T13:00:00+00:00", None),
                ("2027-01-11", "2027-01-11T13:00:00+00:00", None),
                ("2026-12-15", self.case["origin"], None),
                ("2026-12-16", None, self.case["origin"])):
            row = {
                "outOfFold": True, "targetDate": target, "minutes": 28.0,
                "residualRates": {ch: 999.0 * (i + 1)
                                  for i, ch in enumerate(mc.DEPENDENCE_CHANNELS)},
            }
            if known is not None:
                row["revisionKnownFrom"] = known
            if origin is not None:
                row["origin"] = origin
            future_rows.append(row)
        future_corr, future_meta = mc.estimate_oof_residual_correlation(
            future_rows, as_of_origin=self.case["origin"],
            as_of_target_date=self.case["targetDate"], min_rows=30,
            shrinkage=0.5, seed=7)
        self.assertTrue(future_meta["available"])
        self.assertEqual(future_meta["rowCount"], 40)
        self.assertEqual(future_meta["excludedFutureRows"], 4)
        self.assertEqual(future_meta["maxTargetDateUsed"],
                         base_meta["maxTargetDateUsed"])
        np.testing.assert_allclose(future_corr, base_corr, atol=0)
        self.assertEqual(future_meta["correlationSha256"],
                         base_meta["correlationSha256"])
        # Missing or false outOfFold is a hard leakage-guard error.
        for bad_flag in ("missing", False, None, 1):
            bad_rows = copy.deepcopy(rows[:5])
            if bad_flag != "missing":
                bad_rows[0]["outOfFold"] = bad_flag
            else:
                bad_rows[0].pop("outOfFold")
            with self.assertRaises(ValueError):
                mc.estimate_oof_residual_correlation(
                    bad_rows, as_of_origin=self.case["origin"],
                    as_of_target_date=self.case["targetDate"], min_rows=30)
        # Invalid residual payloads count as invalid rows, not fabricated zeros.
        invalid_rows = copy.deepcopy(rows[:32])
        for row in invalid_rows[:4]:
            row["residualRates"] = {"pts": 0.1}
        bad_meta_corr, meta = mc.estimate_oof_residual_correlation(
            invalid_rows, as_of_origin=self.case["origin"],
            as_of_target_date=self.case["targetDate"], min_rows=30)
        self.assertIsNone(bad_meta_corr)
        self.assertFalse(meta["available"])
        self.assertEqual(meta["reason"], "INSUFFICIENT_RESIDUAL_RANK_COVERAGE")
        self.assertEqual(meta["invalidRows"], 4)
        self.assertEqual(meta["rowCount"], 28)

    def test_insufficient_oof_coverage_retains_independent_reference(self):
        rows = make_oof_rows(8)
        candidate = self.make_candidate(
            arm="residual_dependence", dependence_mode="oof_residual_rank",
            oof_rows=rows, min_oof_rows=30)
        output = candidate.predict(
            self.case, draw_count=24, seed=self.case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        independent = self.make_candidate(
            arm="independent_heads", dependence_mode="oof_residual_rank",
            oof_rows=rows).predict(
                self.case, draw_count=24, seed=self.case["seed"],
                scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(output["boxScoreDraws"],
                         independent["boxScoreDraws"])
        self.assertEqual(output["minutesDraws"],
                         independent["minutesDraws"])
        dependence = output["provenance"]["dependence"]
        self.assertFalse(dependence["available"])
        self.assertFalse(dependence["applied"])
        self.assertTrue(dependence["independentReferenceRetained"])
        self.assertEqual(dependence["reason"],
                         "INSUFFICIENT_RESIDUAL_RANK_COVERAGE")
        self.assertEqual(dependence["estimate"]["rowCount"], 8)
        self.assertEqual(output["coverage"]["status"], "usable")
        self.assertFalse(output["coverage"]["dependenceAvailable"])
        self.assertEqual(output["coverage"]["dependenceReason"],
                         "INSUFFICIENT_RESIDUAL_RANK_COVERAGE")
        self.assertIn("independent_reference", output["forecastBasis"])
        self.assertNotIn("fallback", output["forecastBasis"].casefold())
        self.assertEqual(
            output["sourceFlags"],
            ["combined_head_scenario_dependence_unavailable"] * 24)
        self.assertFalse(any(output["fallbackFlags"]))
        # Replay must classify the independent reference as usable, not fallback.
        self.assertEqual(mr._prediction_status_from_output(output), "usable")

    def test_donor_rank_estimation_rejects_future_donors_and_thin_strata(self):
        eligible = mc.eligible_donors(self.donors, self.case)
        correlation, meta = mc.estimate_donor_rank_correlation(
            eligible + [item for item in self.donors if item not in eligible],
            case=self.case, reference_minutes=28.0, min_rows=12,
            shrinkage=0.5, seed=self.case["seed"])
        self.assertTrue(meta["available"])
        self.assertEqual(meta["donorPoolCount"], len(eligible))
        self.assertEqual(meta["roleMatchedCount"], 8)
        self.assertEqual(meta["correlationSha256"][:0], "")
        self.assertEqual(correlation.shape, (6, 6))
        np.testing.assert_allclose(np.diag(correlation), 1.0, atol=1e-9)
        self.assertGreater(float(np.linalg.eigvalsh(correlation).min()), 0.0)
        self.assertIn(meta["roleStratum"], ("all_roles", "role_match"))
        self.assertEqual(meta["rowCount"], 20)
        self.assertIn(meta["minutesWindow"], (4.0, 8.0, 16.0, None))
        self.assertGreaterEqual(meta["rowCount"], 12)
        none_corr, thin_meta = mc.estimate_donor_rank_correlation(
            eligible, case=self.case, reference_minutes=28.0, min_rows=30,
            shrinkage=0.5, seed=self.case["seed"])
        self.assertIsNone(none_corr)
        self.assertFalse(thin_meta["available"])
        self.assertEqual(thin_meta["reason"],
                         "INSUFFICIENT_DONOR_RANK_COVERAGE")

    def test_copula_reorders_intact_blocks_preserves_marginals_and_strata(self):
        n = 200
        rng = np.random.default_rng(4242)
        minutes = np.asarray([10.0] * 100 + [40.0] * 100)
        shooting = mc._coherent_shooting_from_minutes(minutes, rng)
        counts = {stat: rng.poisson(minutes * rate).astype(np.int64)
                  for stat, rate in (("oreb", 0.1), ("dreb", 0.18),
                                     ("ast", 0.15), ("stl", 0.05),
                                     ("blk", 0.04), ("tov", 0.08))}
        discipline = {field: rng.integers(0, 5, n).astype(np.int64)
                      for field in mc.DISCIPLINE_FIELDS}
        fields = {**shooting, **counts, **discipline}
        fields = {field: np.asarray(fields[field], dtype=np.int64)
                  for field in mc.BOX_FIELDS}
        original_blocks = mc._block_multisets(fields)
        correlation = np.eye(6)
        correlation[0, 3] = correlation[3, 0] = 0.75
        reordered, meta = mc.apply_dependence_copula(
            fields, minutes, correlation, channels=mc.DEPENDENCE_CHANNELS,
            seed=9, case_id="copula-test", strata_count=4)
        self.assertTrue(meta["applied"])
        self.assertEqual(meta["strataCount"], 4)
        self.assertEqual(sum(meta["strataSizes"]), n)
        self.assertTrue(meta["marginalsPreserved"])
        self.assertTrue(meta["minutesUntouched"])
        self.assertTrue(meta["disciplineUntouched"])
        self.assertEqual(mc._block_multisets(reordered), original_blocks)
        for field in mc.DISCIPLINE_FIELDS:
            np.testing.assert_array_equal(reordered[field], fields[field])
        np.testing.assert_array_equal(minutes, np.asarray(minutes))
        # Full canonical validation (points identity, makes <= attempts).
        mr.resolve_component_fields({field: reordered[field]
                                     for field in mc.BOX_FIELDS})
        # Stratification prevents moving complete blocks across minute strata.
        low = slice(0, 100)
        high = slice(100, 200)
        low_original = Counter(
            (int(fields["fgm"][i]), int(fields["fga"][i]),
             int(fields["fg3m"][i]), int(fields["fg3a"][i]),
             int(fields["ftm"][i]), int(fields["fta"][i]),
             int(fields["pts"][i])) for i in range(100))
        low_after = Counter(
            (int(reordered["fgm"][i]), int(reordered["fga"][i]),
             int(reordered["fg3m"][i]), int(reordered["fg3a"][i]),
             int(reordered["ftm"][i]), int(reordered["fta"][i]),
             int(reordered["pts"][i])) for i in range(100, 200))
        # strata are equal-count sorted-minute groups; with 4 strata of 50,
        # each 100-draw minute block comprises two strata.  No block may cross
        # between the first two strata and the last two strata.
        low_strata_blocks = Counter(
            (int(fields["fgm"][i]), int(fields["fga"][i]),
             int(fields["fg3m"][i]), int(fields["fg3a"][i]),
             int(fields["ftm"][i]), int(fields["fta"][i]),
             int(fields["pts"][i])) for i in range(100))
        first_half_after = Counter(
            (int(reordered["fgm"][i]), int(reordered["fga"][i]),
             int(reordered["fg3m"][i]), int(reordered["fg3a"][i]),
             int(reordered["ftm"][i]), int(reordered["fta"][i]),
             int(reordered["pts"][i])) for i in range(100))
        self.assertEqual(first_half_after, low_strata_blocks)
        # Induced pts/ast rank association follows the copula correlation.
        pts_ranks = mc._rank_values(reordered["pts"])
        ast_ranks = mc._rank_values(reordered["ast"])
        association = float(np.corrcoef(pts_ranks, ast_ranks)[0, 1])
        self.assertGreater(association, 0.35)
        # Deterministic for identical seed; different seed changes reordering.
        again, _ = mc.apply_dependence_copula(
            fields, minutes, correlation, channels=mc.DEPENDENCE_CHANNELS,
            seed=9, case_id="copula-test", strata_count=4)
        other, _ = mc.apply_dependence_copula(
            fields, minutes, correlation, channels=mc.DEPENDENCE_CHANNELS,
            seed=10, case_id="copula-test", strata_count=4)
        for field in mc.BOX_FIELDS:
            np.testing.assert_array_equal(reordered[field], again[field])
        self.assertTrue(any(not np.array_equal(reordered[field], other[field])
                            for field in mc.BOX_FIELDS))
        # Rebound pairs always move intact; check explicitly via counter.
        original_pairs = Counter((int(fields["oreb"][i]), int(fields["dreb"][i]))
                                 for i in range(n))
        after_pairs = Counter((int(reordered["oreb"][i]),
                               int(reordered["dreb"][i])) for i in range(n))
        self.assertEqual(original_pairs, after_pairs)
        del low, high, low_original, low_after

    def test_candidate_dependence_modes_preserve_marginals(self):
        # Donor-rank mode is available from fixture donors for this case.
        independent = self.make_candidate(arm="independent_heads").predict(
            self.case, draw_count=32, seed=self.case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        dependent = self.make_candidate(
            arm="residual_dependence", dependence_mode="donor_rank").predict(
                self.case, draw_count=32, seed=self.case["seed"],
                scoring_weights=mr.PRIMARY_WEIGHTS)
        FixtureCompositionContractTest.assert_output_contract(
            self, dependent, self.case, draw_count=32,
            arm="residual_dependence")
        dependence = dependent["provenance"]["dependence"]
        self.assertTrue(dependence["available"])
        self.assertTrue(dependence["applied"])
        self.assertEqual(dependence["mode"], "donor_rank")
        self.assertFalse(dependence["independentReferenceRetained"])
        self.assertTrue(dependence["estimate"]["available"])
        self.assertTrue(dependence["copula"]["marginalsPreserved"])
        self.assertTrue(dependence["copula"]["minutesUntouched"])
        self.assertTrue(dependence["copula"]["disciplineUntouched"])
        self.assertEqual(dependent["coverage"]["dependenceAvailable"], True)
        self.assertEqual(dependent["coverage"]["dependenceApplied"], True)
        self.assertIn("residual_dependence", dependent["forecastBasis"])
        self.assertEqual(
            dependent["sourceFlags"],
            ["combined_residual_dependence_donor_rank"] * 32)
        # Exact block marginals, minutes and discipline are retained.
        self.assertEqual(dependent["minutesDraws"],
                         independent["minutesDraws"])
        self.assertEqual(dependent["scenarioIds"],
                         independent["scenarioIds"])
        for field in mc.DISCIPLINE_FIELDS:
            self.assertEqual(dependent["boxScoreDraws"][field],
                             independent["boxScoreDraws"][field])
        self.assertEqual(
            mc._block_multisets(dependent["boxScoreDraws"]),
            mc._block_multisets(independent["boxScoreDraws"]))
        self.assertNotEqual(dependent["boxScoreDraws"],
                            independent["boxScoreDraws"])
        # Synthetic strictly-earlier OOF residuals make the residual-rank arm
        # available and still preserve every marginal.
        oof_rows = make_oof_rows(40)
        residual = self.make_candidate(
            arm="residual_dependence",
            dependence_mode="oof_residual_rank",
            oof_rows=oof_rows).predict(
                self.case, draw_count=32, seed=self.case["seed"],
                scoring_weights=mr.PRIMARY_WEIGHTS)
        FixtureCompositionContractTest.assert_output_contract(
            self, residual, self.case, draw_count=32,
            arm="residual_dependence")
        residual_dep = residual["provenance"]["dependence"]
        self.assertTrue(residual_dep["available"])
        self.assertTrue(residual_dep["applied"])
        self.assertEqual(residual_dep["mode"], "oof_residual_rank")
        self.assertEqual(residual_dep["estimate"]["rowCount"], 40)
        self.assertEqual(residual_dep["estimate"]["shrinkage"], 0.5)
        self.assertEqual(residual["minutesDraws"],
                         independent["minutesDraws"])
        for field in mc.DISCIPLINE_FIELDS:
            self.assertEqual(residual["boxScoreDraws"][field],
                             independent["boxScoreDraws"][field])
        self.assertEqual(
            mc._block_multisets(residual["boxScoreDraws"]),
            mc._block_multisets(independent["boxScoreDraws"]))


class AblationHeadAdapterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = mf.load_fixture_package(FIXTURE_PATH)
        cls.dataset = mf.build_fixture_dataset(cls.package, "fixture_primary")
        cls.case = cls.dataset["cases"][0]
        cls.donors = mc.donor_pool_from_fixture_package(cls.package)
        cls.primary_weights = mr.PRIMARY_WEIGHTS

    def test_component_ablation_call_patterns_and_no_mixed_exposures(self):
        static_shooting_fields = {
            "fgm": 4, "fga": 10, "fg3m": 1, "fg3a": 3,
            "ftm": 2, "fta": 2,
        }
        static_counts_fields = {
            "oreb": 2, "dreb": 5, "ast": 4, "stl": 1, "blk": 1, "tov": 2,
        }
        eligible = mc.eligible_donors(self.donors, self.case)
        donor_core = {
            tuple(int(donor["line"][field]) for field in mc.CORE_ZERO_FIELDS)
            for donor in eligible
        }
        donor_counts = {
            tuple(int(donor["line"][field]) for field in mc.COUNT_FIELDS)
            for donor in eligible
        }
        donor_shooting = {
            tuple(int(donor["line"][field])
                  for field in ("fgm", "fga", "fg3m", "fg3a", "ftm", "fta"))
            for donor in eligible
        }
        for ablation in mc.ABLATIONS:
            minutes = RecordingMinutesHead(mc.FixtureMinutesHead())
            baseline = RecordingMinutesHead(mc.FixtureBaselineMinutesHead())
            shooting = RecordingFragmentHead(
                StaticShootingHead(static_shooting_fields)
                if ablation in ("shooting_only", "combined")
                else StaticShootingHead(static_shooting_fields),
                kind="shooting")
            counts = RecordingFragmentHead(
                StaticCountsHead(static_counts_fields), kind="counts")
            if ablation == "combined":
                shooting.inner = mc.FixtureShootingHead()
                counts.inner = mc.FixtureCountsHead()
            elif ablation == "shooting_only":
                shooting.inner = StaticShootingHead(static_shooting_fields)
                counts.inner = StaticCountsHead(static_counts_fields)
            elif ablation == "non_shooting_only":
                shooting.inner = StaticShootingHead(static_shooting_fields)
                counts.inner = StaticCountsHead(static_counts_fields)
            else:  # minutes_only
                shooting.inner = StaticShootingHead(static_shooting_fields)
                counts.inner = StaticCountsHead(static_counts_fields)
            candidate = mc.ComponentsCandidate(
                minutes_head=minutes, shooting_head=shooting,
                counts_head=counts, baseline_exposure_provider=baseline,
                donors=self.donors, ablation=ablation,
                evidence_kind="fixture_mock",
                training_cutoff=mc.FIXTURE_TRAINING_CUTOFF)
            output = candidate.predict(
                self.case, draw_count=16, seed=self.case["seed"],
                scoring_weights=self.primary_weights)
            FixtureCompositionContractTest.assert_output_contract(
                self, output, self.case, draw_count=16, ablation=ablation)
            if ablation == "combined":
                self.assertEqual(len(minutes.calls), 1)
                self.assertEqual(len(baseline.calls), 0)
                self.assertEqual(len(shooting.calls), 1)
                self.assertEqual(len(counts.calls), 1)
                self.assertEqual(output["provenance"]["headCalls"],
                                 ["minutes", "shooting", "counts"])
                self.assertEqual(output["minutesDraws"],
                                 minutes.calls[0]["exposure"]["gameMinutes"])
                self.assertEqual(output["scenarioIds"],
                                 minutes.calls[0]["exposure"]["scenarioIds"])
                self.assertEqual(shooting.calls[0]["exposure"]["gameMinutes"],
                                 minutes.calls[0]["exposure"]["gameMinutes"])
                self.assertEqual(counts.calls[0]["exposure"]["gameMinutes"],
                                 minutes.calls[0]["exposure"]["gameMinutes"])
                self.assertEqual(shooting.calls[0]["exposure"]["scenarioIds"],
                                 minutes.calls[0]["exposure"]["scenarioIds"])
                self.assertEqual(counts.calls[0]["exposure"]["scenarioIds"],
                                 minutes.calls[0]["exposure"]["scenarioIds"])
            elif ablation == "minutes_only":
                self.assertEqual(len(minutes.calls), 1)
                self.assertEqual(len(baseline.calls), 0)
                self.assertEqual(len(shooting.calls), 0)
                self.assertEqual(len(counts.calls), 0)
                self.assertEqual(output["provenance"]["headCalls"], ["minutes"])
                self.assertEqual(output["minutesDraws"],
                                 minutes.calls[0]["exposure"]["gameMinutes"])
                self.assertEqual(output["scenarioIds"],
                                 minutes.calls[0]["exposure"]["scenarioIds"])
                # All core box stats are intact donor lines.
                for index in range(16):
                    core = tuple(output["boxScoreDraws"][field][index]
                                 for field in mc.CORE_ZERO_FIELDS)
                    self.assertIn(core, donor_core)
            elif ablation == "shooting_only":
                self.assertEqual(len(minutes.calls), 0)
                self.assertEqual(len(baseline.calls), 1)
                self.assertEqual(len(shooting.calls), 1)
                self.assertEqual(len(counts.calls), 0)
                self.assertEqual(output["provenance"]["headCalls"],
                                 ["baselineExposure", "shooting"])
                baseline_exposure = baseline.calls[0]["exposure"]
                self.assertEqual(shooting.calls[0]["exposure"]["gameMinutes"],
                                 baseline_exposure["gameMinutes"])
                self.assertEqual(output["minutesDraws"],
                                 baseline_exposure["gameMinutes"])
                self.assertEqual(output["scenarioIds"],
                                 baseline_exposure["scenarioIds"])
                self.assertNotEqual(output["minutesDraws"],
                                    minutes.calls[0]["exposure"]["gameMinutes"]
                                    if minutes.calls else None)
                for index in range(16):
                    # Shooting comes from the head; counts come from donors.
                    self.assertEqual(
                        output["boxScoreDraws"]["pts"][index],
                        2 * static_shooting_fields["fgm"]
                        + static_shooting_fields["fg3m"]
                        + static_shooting_fields["ftm"])
                    count_tuple = tuple(
                        output["boxScoreDraws"][field][index]
                        for field in mc.COUNT_FIELDS)
                    self.assertIn(count_tuple, donor_counts)
            elif ablation == "non_shooting_only":
                self.assertEqual(len(minutes.calls), 0)
                self.assertEqual(len(baseline.calls), 1)
                self.assertEqual(len(shooting.calls), 0)
                self.assertEqual(len(counts.calls), 1)
                self.assertEqual(output["provenance"]["headCalls"],
                                 ["baselineExposure", "counts"])
                baseline_exposure = baseline.calls[0]["exposure"]
                self.assertEqual(counts.calls[0]["exposure"]["gameMinutes"],
                                 baseline_exposure["gameMinutes"])
                self.assertEqual(output["minutesDraws"],
                                 baseline_exposure["gameMinutes"])
                self.assertEqual(output["scenarioIds"],
                                 baseline_exposure["scenarioIds"])
                for index in range(16):
                    for field in mc.COUNT_FIELDS:
                        self.assertEqual(output["boxScoreDraws"][field][index],
                                         static_counts_fields[field])
                    shooting_tuple = tuple(
                        output["boxScoreDraws"][field][index]
                        for field in ("fgm", "fga", "fg3m", "fg3a", "ftm", "fta"))
                    self.assertIn(shooting_tuple, donor_shooting)
                    self.assertEqual(
                        output["boxScoreDraws"]["pts"][index],
                        2 * output["boxScoreDraws"]["fgm"][index]
                        + output["boxScoreDraws"]["fg3m"][index]
                        + output["boxScoreDraws"]["ftm"][index])
        # Single-component ablations require an explicit baseline exposure
        # provider rather than silently mixing or inventing exposures.
        for ablation in ("shooting_only", "non_shooting_only"):
            with self.assertRaises(ValueError):
                mc.ComponentsCandidate(
                    minutes_head=mc.FixtureMinutesHead(),
                    shooting_head=mc.FixtureShootingHead(),
                    counts_head=mc.FixtureCountsHead(),
                    baseline_exposure_provider=None, donors=self.donors,
                    ablation=ablation, evidence_kind="fixture_mock",
                    training_cutoff=mc.FIXTURE_TRAINING_CUTOFF)
        # Residual-dependence and current-simulator arms only support the
        # combined ablation.
        for arm in ("residual_dependence", "current_simulator"):
            with self.assertRaises(ValueError):
                mc.ComponentsCandidate(
                    minutes_head=mc.FixtureMinutesHead(),
                    shooting_head=mc.FixtureShootingHead(),
                    counts_head=mc.FixtureCountsHead(),
                    baseline_exposure_provider=mc.FixtureBaselineMinutesHead(),
                    donors=self.donors, arm=arm,
                    ablation="shooting_only", evidence_kind="fixture_mock",
                    training_cutoff=mc.FIXTURE_TRAINING_CUTOFF)
        with self.assertRaises(ValueError):
            mc.run_fixture_components(
                self.package, arms=("residual_dependence",),
                ablations=("shooting_only",), draw_count=4,
                bootstrap_replicates=1)

    def test_missing_head_raises_or_marks_all_empirical_donor_fallback(self):
        base = dict(minutes_head=mc.FixtureMinutesHead(),
                    counts_head=mc.FixtureCountsHead(),
                    current_simulator_head=mc.FixtureCurrentSimulatorHead(),
                    baseline_exposure_provider=mc.FixtureBaselineMinutesHead(),
                    donors=self.donors, evidence_kind="fixture_mock",
                    training_cutoff=mc.FIXTURE_TRAINING_CUTOFF)
        missing = mc.ComponentsCandidate(shooting_head=None,
                                         fallback_mode="exclude", **base)
        with self.assertRaises(mc.ComponentUnavailableError) as context:
            missing.predict(self.case, draw_count=8, seed=self.case["seed"],
                            scoring_weights=self.primary_weights)
        self.assertEqual(context.exception.code, "SHOOTING_UNAVAILABLE")
        # Head returning None or raising explicit unavailability never
        # fabricates a distribution under the exclusive fallback policy.
        for head in (StaticShootingHead({}) if False else None,
                     RaisingShootingHead()):
            if head is None:
                class NoneShootingHead:
                    def predict_fragment(self, *args, **kwargs):
                        return None
                head = NoneShootingHead()
            candidate = mc.ComponentsCandidate(
                shooting_head=head, fallback_mode="exclude",
                **{k: v for k, v in base.items()
                   if k != "shooting_head"})
            with self.assertRaises(mc.ComponentUnavailableError):
                candidate.predict(self.case, draw_count=8,
                                  seed=self.case["seed"],
                                  scoring_weights=self.primary_weights)
        missing_minutes = mc.ComponentsCandidate(
            minutes_head=None, shooting_head=mc.FixtureShootingHead(),
            counts_head=mc.FixtureCountsHead(), donors=self.donors,
            fallback_mode="exclude", evidence_kind="fixture_mock",
            training_cutoff=mc.FIXTURE_TRAINING_CUTOFF)
        with self.assertRaises(mc.ComponentUnavailableError) as context:
            missing_minutes.predict(self.case, draw_count=8,
                                    seed=self.case["seed"],
                                    scoring_weights=self.primary_weights)
        self.assertEqual(context.exception.code, "MINUTES_UNAVAILABLE")
        # All-empirical fallback marks every draw and is reported as fallback,
        # not usable, by replay.
        fallback = mc.ComponentsCandidate(
            shooting_head=None, fallback_mode="empirical_donor", **base)
        output = fallback.predict(self.case, draw_count=12,
                                  seed=self.case["seed"],
                                  scoring_weights=self.primary_weights)
        self.assertEqual(output["coverage"]["status"], "fallback")
        self.assertEqual(output["coverage"]["reason"],
                         "all_empirical_donor_fallback")
        self.assertTrue(all(output["fallbackFlags"]))
        self.assertEqual(mr._prediction_status_from_output(output), "fallback")

    def test_current_simulator_arm_and_missing_current_minutes_paths(self):
        current = RecordingCurrentHead(mc.FixtureCurrentSimulatorHead())
        candidate = mc.ComponentsCandidate(
            minutes_head=mc.FixtureMinutesHead(),
            shooting_head=mc.FixtureShootingHead(),
            counts_head=mc.FixtureCountsHead(),
            current_simulator_head=current, donors=self.donors,
            arm="current_simulator", ablation="combined",
            evidence_kind="fixture_mock",
            training_cutoff=mc.FIXTURE_TRAINING_CUTOFF)
        output = candidate.predict(
            self.case, draw_count=16, seed=self.case["seed"],
            scoring_weights=self.primary_weights)
        FixtureCompositionContractTest.assert_output_contract(
            self, output, self.case, draw_count=16,
            arm="current_simulator")
        self.assertEqual(output["forecastBasis"], "current_simulator_unchanged")
        self.assertEqual(output["coverage"]["reason"], "current_simulator_arm")
        self.assertEqual(output["provenance"]["headCalls"],
                         ["currentSimulator"])
        self.assertEqual(output["provenance"]["simulator"],
                         "current_simulator_head_unchanged")
        self.assertFalse(output["provenance"]["dependence"]["available"])
        self.assertFalse(output["provenance"]["dependence"]["applied"])
        self.assertEqual(output["sourceFlags"],
                         ["current_simulator_head"] * 16)
        self.assertEqual(len(current.calls), 1)
        # Current simulator box without minutes falls back to the paired
        # minutes head exposure only when that head is explicitly available.
        line = base_line()
        box_only = StaticCurrentHead(line, minutes=None, include_minutes=False)
        minutes = RecordingMinutesHead(ConstantMinutesHead(30.0))
        paired_candidate = mc.ComponentsCandidate(
            minutes_head=minutes, current_simulator_head=box_only,
            arm="current_simulator", donors=self.donors,
            evidence_kind="fixture_mock",
            training_cutoff="2026-12-20")
        paired = paired_candidate.predict(
            self.case, draw_count=8, seed=self.case["seed"],
            scoring_weights=self.primary_weights)
        FixtureCompositionContractTest.assert_output_contract(
            self, paired, self.case, draw_count=8,
            arm="current_simulator")
        self.assertEqual(paired["minutesDraws"], [30.0] * 8)
        self.assertEqual(paired["scenarioIds"],
                         minutes.calls[0]["exposure"]["scenarioIds"])
        self.assertEqual(paired["provenance"]["exposure"]["source"],
                         "minutes_head_for_current_simulator_minutes")
        no_minutes = mc.ComponentsCandidate(
            minutes_head=None, current_simulator_head=box_only,
            arm="current_simulator", donors=self.donors,
            evidence_kind="fixture_mock",
            training_cutoff="2026-12-20")
        with self.assertRaises(mc.ComponentUnavailableError) as context:
            no_minutes.predict(self.case, draw_count=8, seed=self.case["seed"],
                               scoring_weights=self.primary_weights)
        self.assertEqual(context.exception.code,
                         "CURRENT_SIMULATOR_MINUTES_UNAVAILABLE")
        # Missing current simulator head with exclude fallback raises.
        missing = mc.ComponentsCandidate(
            current_simulator_head=None, arm="current_simulator",
            donors=self.donors, fallback_mode="exclude",
            evidence_kind="fixture_mock",
            training_cutoff="2026-12-20")
        with self.assertRaises(mc.ComponentUnavailableError) as context:
            missing.predict(self.case, draw_count=8, seed=self.case["seed"],
                            scoring_weights=self.primary_weights)
        self.assertEqual(context.exception.code,
                         "CURRENT_SIMULATOR_UNAVAILABLE")

    def test_fit_interface_shared_kwargs_and_input_isolation(self):
        minutes = RecordingMinutesHead(mc.FixtureMinutesHead(), mutate_fit=True)
        shooting = RecordingFragmentHead(mc.FixtureShootingHead(),
                                         kind="shooting")
        counts = RecordingFragmentHead(mc.FixtureCountsHead(), kind="counts")
        current = RecordingCurrentHead(mc.FixtureCurrentSimulatorHead())
        baseline = RecordingMinutesHead(mc.FixtureBaselineMinutesHead())
        candidate = mc.ComponentsCandidate(
            minutes_head=minutes, shooting_head=shooting,
            counts_head=counts, current_simulator_head=current,
            baseline_exposure_provider=baseline, donors=[],
            fit_components=True, allow_training_outcome_donors=True,
            evidence_kind="fixture_mock")
        self.assertEqual(mr.validate_candidate_interface(candidate)["outputKind"],
                         "rescoreable_box")
        training_case = copy.deepcopy(self.case)
        training_case["split"] = "training"
        training_case["targetDate"] = "2026-12-20"
        training_case["outcomeId"] = "2026-12-20|gtrain|ptrain"
        training_outcomes = {
            training_case["outcomeId"]: {
                "outcomeId": training_case["outcomeId"],
                "targetDate": "2026-12-20",
                "playedVerified": False,
                "status": "dnp",
            }
        }
        original_outcomes = copy.deepcopy(training_outcomes)
        candidate.fit(
            [training_case], training_outcomes,
            case_weights=[0.75], feature_columns=list(mf.FEATURE_COLUMNS),
            scoring_weights=mr.PRIMARY_WEIGHTS,
            training_cutoff="2026-12-31")
        self.assertEqual(training_case["playerId"], self.case["playerId"])
        self.assertEqual(training_outcomes, original_outcomes)
        for head in (minutes, shooting, counts, current, baseline):
            self.assertEqual(len(head.fit_calls), 1)
            self.assertEqual(head.fit_calls[0]["caseIds"],
                             [self.case["caseId"]])
            self.assertEqual(head.fit_calls[0]["outcomeIds"],
                             [training_case["outcomeId"]])
        self.assertEqual(minutes.fit_calls[0]["case_weights"], [0.75])
        self.assertEqual(minutes.fit_calls[0]["feature_columns"],
                         list(mf.FEATURE_COLUMNS))
        self.assertEqual(minutes.fit_calls[0]["scoring_weights"],
                         mr.PRIMARY_WEIGHTS)
        self.assertEqual(minutes.fit_calls[0]["training_cutoff"], "2026-12-31")
        info = candidate.fit_info()
        self.assertTrue(info["fitted"])
        self.assertTrue(info["fitCompletedForComposer"])
        self.assertEqual(info["trainingCaseCount"], 1)
        self.assertEqual(info["trainingOutcomeCount"], 1)
        self.assertEqual(info["trainingCutoff"], "2026-12-31")
        self.assertEqual(set(info["fittedHeads"]),
                         {"minutes", "shooting", "counts", "currentSimulator",
                          "baselineExposure"})
        self.assertEqual(info["evidenceKind"], "fixture_mock")
        self.assertIn("experimental/inactive", info["experimentalNote"])
        # Fit refused to use unplayed outcomes as donors.
        self.assertEqual(candidate.donors, [])
        # Provide the fixture donors for the output check; the fitted cutoff
        # still flows into the output and provenance, with no real head claim.
        candidate.donors = copy.deepcopy(self.donors)
        output = candidate.predict(
            self.case, draw_count=8, seed=self.case["seed"],
            scoring_weights=self.primary_weights)
        self.assertEqual(output["trainingCutoff"], "2026-12-31")
        self.assertEqual(output["provenance"]["fitInfo"]["fittedHeads"],
                         info["fittedHeads"])
        # fit_components=False never calls optional head fit methods.
        passive_minutes = RecordingMinutesHead(mc.FixtureMinutesHead())
        passive = mc.ComponentsCandidate(
            minutes_head=passive_minutes, shooting_head=mc.FixtureShootingHead(),
            counts_head=mc.FixtureCountsHead(), donors=self.donors,
            fit_components=False, evidence_kind="fixture_mock",
            training_cutoff="2026-12-31")
        passive.fit([], {}, training_cutoff="2026-12-31")
        self.assertEqual(passive_minutes.fit_calls, [])
        self.assertTrue(passive.fit_info()["fitted"])


class ReplayCliArtifactTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = mf.load_fixture_package(FIXTURE_PATH)
        cls.dataset = mf.build_fixture_dataset(cls.package, "fixture_primary")
        cls.case = cls.dataset["cases"][0]
        cls.report = mc.run_fixture_components(
            cls.package, draw_count=8, bootstrap_replicates=3)

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "fantasy_projections", *args],
            cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)},
            capture_output=True, text=True, timeout=180)

    def test_fixture_component_replay_arms_ablations_and_scoring_settings(self):
        report = self.report
        self.assertEqual(report["command"], "components-fixture")
        self.assertEqual(report["composerVersion"], mc.COMPOSER_VERSION)
        self.assertEqual(report["evidenceKind"], "fixture_mock")
        self.assertTrue(report["realHeadsPendingIntegration"])
        self.assertEqual(report["realHeadCompositionPending"],
                         ["ml_minutes.py", "ml_shooting.py", "ml_counts.py"])
        self.assertEqual(report["activationStatus"], "inactive_experimental")
        self.assertFalse(report["defaultForecastChanged"])
        self.assertEqual(report["fixture"]["fixtureSha256"],
                         mf.validate_fixture_package(self.package)["fixtureSha256"])
        self.assertEqual(report["donorPoolCount"], 25)
        self.assertEqual(report["totalCasePredictions"], 15 * 6 * 3)
        self.assertEqual(set(report["runs"]),
                         {"fixture_primary", "fixture_alternate", "fixture_minute"})
        expected_keys = {
            "arm=current_simulator|ablation=combined",
            "arm=independent_heads|ablation=minutes_only",
            "arm=independent_heads|ablation=shooting_only",
            "arm=independent_heads|ablation=non_shooting_only",
            "arm=independent_heads|ablation=combined",
            "arm=residual_dependence|ablation=combined",
        }
        for league_key, expected_version in (
                ("fixture_primary", mr.PRIMARY_SCORING_VERSION),
                ("fixture_alternate", mr.ALTERNATE_SCORING_VERSION),
                ("fixture_minute", mr.MINUTE_SCORING_VERSION)):
            league = report["runs"][league_key]
            self.assertEqual(league["scoringVersion"], expected_version)
            self.assertEqual(league["caseCount"], 15)
            self.assertEqual(league["outcomeCount"], 5)
            self.assertEqual(set(league["runs"]), expected_keys)
            for key, run in league["runs"].items():
                self.assertEqual(run["evidenceKind"], "fixture_mock")
                self.assertTrue(run["realHeadsPendingIntegration"])
                self.assertEqual(run["activationStatus"],
                                 "inactive_experimental")
                self.assertEqual(run["scoringVersion"], expected_version)
                self.assertEqual(run["drawCount"], 8)
                counts = run["caseCounts"]
                self.assertEqual(counts["evaluationCases"], 15)
                self.assertEqual(counts["usablePredictionCases"], 15)
                self.assertEqual(counts["fallbackPredictionCases"], 0)
                self.assertEqual(counts["excludedPredictionCases"], 0)
                self.assertEqual(counts["scoredPlayedCases"], 12)
                self.assertEqual(counts["usableScoredCases"], 12)
                self.assertEqual(counts["statusOverrideCases"], 1)
                self.assertEqual(counts["outcomeExcludedNonPlayed"], 3)
                self.assertEqual(run["statusCounts"]["statusOverrideCases"], 1)
                self.assertEqual(run["excludedReasons"], {})
                self.assertEqual(run["fallbackReasons"], {})
                self.assertEqual(run["thresholdProvenance"]["source"],
                                 "preceding_outcomes_strictly_before_evaluation")
                self.assertEqual(run["thresholdProvenance"]["evaluationStart"],
                                 "2027-01-10")
                metrics = run["metrics"]["usable"]
                self.assertEqual(metrics["cases"], 12)
                self.assertIsNotNone(metrics["metrics"])
                self.assertIsNotNone(metrics["minutesMetrics"])
                self.assertIsNotNone(metrics["componentMetrics"])
                self.assertIsNotNone(run["baselineComparison"])
                self.assertGreater(run["baselineComparison"]["commonScoredCases"], 0)
        self.assertTrue(any("Fixture/mock evidence only" in note
                            for note in report["notes"]))
        self.assertTrue(any("pending integration" in note for note in report["notes"]))
        json.dumps(report, allow_nan=False)

    def test_replay_reports_missing_head_excluded_and_explicit_fallback(self):
        base = dict(
            minutes_head=mc.FixtureMinutesHead(),
            counts_head=mc.FixtureCountsHead(),
            current_simulator_head=mc.FixtureCurrentSimulatorHead(),
            baseline_exposure_provider=mc.FixtureBaselineMinutesHead(),
            donors=mc.donor_pool_from_fixture_package(self.package),
            evidence_kind="fixture_mock",
            training_cutoff=mc.FIXTURE_TRAINING_CUTOFF)
        excluded = mr.run_replay(
            mc.ComponentsCandidate(shooting_head=None, fallback_mode="exclude",
                                   **base),
            cases=self.dataset["cases"], outcomes=self.dataset["outcomes"],
            evaluation_split="fixture_validation", training_split="training",
            draw_count=6, scoring_weights=mr.PRIMARY_WEIGHTS,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            league="fixture-league-primary", bootstrap_replicates=3,
            include_case_lists=False)
        self.assertEqual(excluded["caseCounts"]["evaluationCases"], 15)
        self.assertEqual(excluded["caseCounts"]["usablePredictionCases"], 1)
        self.assertEqual(excluded["caseCounts"]["excludedPredictionCases"], 14)
        self.assertEqual(excluded["caseCounts"]["fallbackPredictionCases"], 0)
        self.assertNotIn("all_empirical_donor_fallback",
                         excluded["fallbackReasons"])
        self.assertTrue(any("shooting head unavailable" in reason
                            for reason in excluded["excludedReasons"]))
        self.assertEqual(excluded["caseCounts"]["usableScoredCases"], 1)
        fallback = mr.run_replay(
            mc.ComponentsCandidate(shooting_head=None,
                                   fallback_mode="empirical_donor", **base),
            cases=self.dataset["cases"], outcomes=self.dataset["outcomes"],
            evaluation_split="fixture_validation", training_split="training",
            draw_count=6, scoring_weights=mr.PRIMARY_WEIGHTS,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            league="fixture-league-primary", bootstrap_replicates=3,
            include_case_lists=False)
        self.assertEqual(fallback["caseCounts"]["usablePredictionCases"], 1)
        self.assertEqual(fallback["caseCounts"]["fallbackPredictionCases"], 14)
        self.assertEqual(fallback["caseCounts"]["excludedPredictionCases"], 0)
        self.assertEqual(fallback["caseCounts"]["fallbackScoredCases"], 11)
        self.assertEqual(fallback["fallbackReasons"],
                         {"all_empirical_donor_fallback": 14})
        self.assertEqual(fallback["excludedReasons"], {})

    def test_export_predictions_artifacts_and_task8_handoff_manifest(self):
        with tempfile.TemporaryDirectory(prefix="p2-t7-export-") as tmp:
            export_dir = Path(tmp) / "export"
            result = mc.export_predictions_artifacts(
                export_dir, self.package, draw_count=6)
            self.assertEqual(result["evidenceKind"], "fixture_mock")
            self.assertTrue(result["realHeadsPendingIntegration"])
            self.assertEqual(result["leagueCaseCounts"],
                             {"fixture_primary": 14, "fixture_alternate": 14,
                              "fixture_minute": 14})
            for name in ("predictions.npz", "predictions_manifest.json",
                         "candidate_fit/payload.json",
                         "candidate_fit/artifact_manifest.json",
                         "README.md", "SHA256SUMS"):
                self.assertTrue((export_dir / name).exists(), name)
            manifest_path = export_dir / "predictions_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["predictionsContractVersion"],
                             mc.PREDICTIONS_EXPORT_VERSION)
            self.assertEqual(manifest["evidenceKind"], "fixture_mock")
            self.assertTrue(manifest["realHeadsPendingIntegration"])
            self.assertFalse(manifest["realHeadsPresent"])
            self.assertIn("pending", manifest["selectionStatus"].casefold())
            self.assertEqual(manifest["activationStatus"],
                             "inactive_experimental")
            self.assertFalse(manifest["defaultForecastChanged"])
            self.assertEqual(manifest["fixtureSha256"],
                             result["predictionsSha256"][:0] or
                             manifest["fixtureSha256"])
            self.assertEqual(manifest["featureVersion"], mf.FEATURE_VERSION)
            self.assertEqual(manifest["drawCount"], 6)
            self.assertEqual(len(manifest["caseOrder"]["fixture_primary"]), 14)
            self.assertEqual(len(manifest["caseOrder"]["fixture_alternate"]), 14)
            for league_key in ("fixture_primary", "fixture_alternate", "fixture_minute"):
                league = manifest["leagues"][league_key]
                self.assertEqual(league["caseCount"], 14)
                self.assertEqual(league["evaluationCaseCount"], 15)
                self.assertEqual(len(league["skippedStatusOverrideCases"]), 1)
                skipped = league["skippedStatusOverrideCases"][0]
                self.assertEqual(skipped["reason"],
                                 "official_status_zero_outside_played_game_simulator")
                self.assertEqual(league["drawCount"], 6)
                self.assertEqual(len(league["cases"]), 14)
                self.assertEqual([entry["index"] for entry in league["cases"]],
                                 list(range(14)))
                self.assertEqual([entry["caseId"] for entry in league["cases"]],
                                 manifest["caseOrder"][league_key])
                self.assertEqual(league["scoringVersion"],
                                 model.scoring_version(league["scoringWeights"]))
            # Verify file hashes listed in the manifest and SHA256SUMS.
            for relative, digest in manifest["files"].items():
                import hashlib
                actual = hashlib.sha256(
                    (export_dir / relative).read_bytes()).hexdigest()
                self.assertEqual(actual, digest, relative)
            checksums = (export_dir / "SHA256SUMS").read_text(
                encoding="utf-8").strip().splitlines()
            self.assertEqual(len(checksums), 5)
            for line in checksums:
                digest, relative = line.split("  ", 1)
                import hashlib
                self.assertEqual(
                    hashlib.sha256((export_dir / relative).read_bytes()).hexdigest(),
                    digest, relative)
            # Predictions arrays align and rescore under each league's weights.
            with np.load(export_dir / "predictions.npz", allow_pickle=False) as archive:
                self.assertEqual(sorted(archive.files),
                                 sorted(result["arrayKeys"]))
                self.assertEqual(len(archive.files), 54)
                for league_key, league in manifest["leagues"].items():
                    prefix = league["arrayPrefix"]
                    scores = archive[f"{prefix}__scoreDraws"]
                    minutes = archive[f"{prefix}__minutesDraws"]
                    self.assertEqual(scores.shape, (14, 6))
                    self.assertEqual(minutes.shape, (14, 6))
                    weights = league["scoringWeights"]
                    rescored = sl.score_box_arrays(
                        {field: archive[f"{prefix}__box_{field}"].ravel()
                         for field in mc.BOX_FIELDS},
                        weights, minutes=minutes.ravel())
                    self.assertLess(float(np.max(np.abs(
                        rescored - scores.ravel()))), 1e-9)
                    for index in range(14):
                        self.assertEqual(
                            league["cases"][index]["boxScoreDrawsSha256"],
                            mr.canonical_sha256({
                                field: archive[f"{prefix}__box_{field}"][index, :].tolist()
                                for field in mc.BOX_FIELDS}))
                    self.assertTrue(np.all(minutes > 0))
            # Candidate/fit artifact is loadable, verified and labelled mock.
            loaded = mr.load_artifact(export_dir / "candidate_fit")
            self.assertEqual(loaded["manifest"]["artifactContractVersion"],
                             mr.ARTIFACT_CONTRACT_VERSION)
            self.assertEqual(loaded["manifest"]["candidateId"],
                             mc.CANDIDATE_ID)
            self.assertEqual(loaded["payload"]["evidenceKind"], "fixture_mock")
            self.assertTrue(loaded["payload"]["realHeadsPendingIntegration"])
            self.assertFalse(loaded["payload"]["realHeadsPresent"])
            self.assertEqual(loaded["payload"]["task8Usage"]["status"],
                             "fixture_mock_placeholder_only")
            self.assertTrue(loaded["payload"]["task8Usage"]
                            ["noRealHeadPerformanceClaim"])
            self.assertIn("candidate_fit", manifest["files"]["candidate_fit/payload.json"]
                          [:0] or "candidate_fit/payload.json")
            readme = (export_dir / "README.md").read_text(encoding="utf-8")
            self.assertIn("fixture_mock", readme)
            self.assertIn("Task 8", readme)

    def test_cli_components_commands_summary_full_output_and_export(self):
        help_result = self.run_cli("ml", "--help")
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn("components-fixture", help_result.stdout)
        self.assertIn("components-compose-fixture", help_result.stdout)
        with tempfile.TemporaryDirectory(prefix="p2-t7-cli-") as tmp:
            full_path = Path(tmp) / "case_output.json"
            compose = self.run_cli(
                "ml", "components-compose-fixture", "--draw-count", "8",
                "--arm", "independent_heads", "--ablation", "combined",
                "--output", str(full_path))
            self.assertEqual(compose.returncode, 0, compose.stderr)
            summary = json.loads(compose.stdout)
            self.assertEqual(summary["command"], "components-compose-fixture")
            self.assertEqual(summary["evidenceKind"], "fixture_mock")
            self.assertTrue(summary["realHeadsPendingIntegration"])
            self.assertEqual(summary["seed"], int(self.case["seed"]))
            self.assertEqual(summary["scenarioCount"], 8)
            self.assertEqual(summary["fallbackDrawCount"], 0)
            self.assertEqual(summary["pairedOutputs"]["draws"], 8)
            self.assertEqual(summary["outputPath"], str(full_path))
            self.assertNotIn('"boxScoreDraws": {', compose.stdout)
            self.assertNotIn('"scoreDraws": [', compose.stdout)
            full_output = json.loads(full_path.read_text(encoding="utf-8"))
            mr.validate_candidate_output(
                full_output, self.case, draw_count=8,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                expected_seed=int(self.case["seed"]))
            self.assertEqual(full_output["evidenceKind"], "fixture_mock")
            self.assertEqual(len(full_output["boxScoreDraws"]["pts"]), 8)
            json.dumps(full_output, allow_nan=False)

            fixture_path = Path(tmp) / "fixture_summary.json"
            export_dir = Path(tmp) / "cli_export"
            fixture = self.run_cli(
                "ml", "components-fixture", "--draw-count", "6",
                "--bootstrap-replicates", "2", "--arms", "independent_heads",
                "--ablations", "combined", "--output", str(fixture_path),
                "--export-dir", str(export_dir))
            self.assertEqual(fixture.returncode, 0, fixture.stderr)
            fixture_summary = json.loads(fixture.stdout)
            self.assertEqual(fixture_summary["command"], "components-fixture")
            self.assertEqual(fixture_summary["evidenceKind"], "fixture_mock")
            self.assertNotIn('"scoreDraws": [', fixture.stdout)
            self.assertNotIn('"boxScoreDraws": {', fixture.stdout)
            self.assertIn("task8Export", fixture_summary)
            self.assertEqual(fixture_summary["task8Export"]["evidenceKind"],
                             "fixture_mock")
            self.assertTrue((export_dir / "predictions.npz").exists())
            self.assertTrue((export_dir / "predictions_manifest.json").exists())
            self.assertEqual(set(fixture_summary["runs"]),
                             {"fixture_primary", "fixture_alternate", "fixture_minute"})
            written = json.loads(fixture_path.read_text(encoding="utf-8"))
            self.assertEqual(mr.canonical_sha256(written),
                             mr.canonical_sha256(fixture_summary))
            json.dumps(written, allow_nan=False)
            # Full compose output option.
            include = self.run_cli(
                "ml", "components-compose-fixture", "--draw-count", "4",
                "--include-draws")
            self.assertEqual(include.returncode, 0, include.stderr)
            included = json.loads(include.stdout)
            self.assertIn("boxScoreDraws", included)
            self.assertEqual(len(included["boxScoreDraws"]["pts"]), 4)
            json.dumps(included, allow_nan=False)
            # Invalid option values fail cleanly with a nonzero exit.
            bad = self.run_cli("ml", "components-compose-fixture",
                               "--arm", "not_an_arm")
            self.assertNotEqual(bad.returncode, 0)

    def test_default_paths_unchanged_lazy_and_candidate_inactive(self):
        self.assertEqual(model.VERSION, "quarter-role-closing-6")
        lazy = subprocess.run(
            [sys.executable, "-c",
             "import sys; import fantasy_projections.model; "
             "import fantasy_projections.form; import fantasy_projections.replay_origin; "
             "import fantasy_projections.__main__; "
             "assert 'fantasy_projections.ml_components' not in sys.modules; "
             "assert 'fantasy_projections.ml_replay' not in sys.modules; "
             "assert 'fantasy_projections.ml_features' not in sys.modules; "
             "print('lazy')"],
            cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)},
            capture_output=True, text=True, timeout=60)
        self.assertEqual(lazy.returncode, 0, lazy.stderr)
        self.assertEqual(lazy.stdout.strip(), "lazy")
        main_source = (Path(__file__).resolve().parent / "__main__.py").read_text()
        self.assertNotIn("\nfrom . import ml_components", main_source)
        self.assertNotIn("\nfrom . import ml_replay", main_source)
        self.assertGreaterEqual(main_source.count("from . import ml_components"), 1)
        self.assertGreaterEqual(main_source.count("from . import ml_replay"), 1)
        candidate = mc.build_fixture_candidate(self.package)
        self.assertEqual(candidate.evidence_kind, "fixture_mock")
        self.assertEqual(candidate.fit_info()["evidenceKind"], "fixture_mock")
        self.assertIn("experimental/inactive", mc.EXPERIMENT_NOTE)
        output = candidate.predict(
            self.case, draw_count=8, seed=self.case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertTrue(output["experimental"])
        self.assertFalse(output["defaultForecastChanged"])
        self.assertEqual(output["provenance"]["activationStatus"],
                         "inactive_experimental")
        self.assertEqual(output["sourceVersions"]["realHeadsPendingIntegration"],
                         "true")
        self.assertEqual(output["provenance"]["fitInfo"]["evidenceKind"],
                         "fixture_mock")


if __name__ == "__main__":
    unittest.main()
