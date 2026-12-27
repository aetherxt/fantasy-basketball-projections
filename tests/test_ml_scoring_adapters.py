"""A16b acceptance tests for experimental scoring adapters.

Covers the corrected direct outcome/training target (42.5 under minute rules),
canonical rejection of impossible/partial/fractional/alias/derived lines on
regular provider and export paths, aligned fractional minutes through
forest/composer/real-head/ensemble rescoring, conditional component exposure,
calibration-index reordering, score-only vs rescoreable separation, legacy
cache/version rejection, released comparator parity and unchanged default
forecast output.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from . import calibration
from . import ml_components as mc
from . import ml_components_real as mcr
from . import ml_direct as md
from . import ml_ensemble as me
from . import ml_features as mf
from . import ml_forest as ff
from . import ml_replay as mr
from . import ml_scoring_adapters as msa
from . import model
from . import replay_origin as replay
from . import scoring_line as sl
from . import test_ml_components as components_tests
from . import test_ml_ensemble as ensemble_tests
from . import test_ml_replay as tr
from . import test_replay_origin_a03b as a03b_tests

PACKAGE_ROOT = Path(__file__).resolve().parent
A16A_FIXTURE = PACKAGE_ROOT / "fixtures" / "a16a" / "canonical_scoring_line_fixture.json"
A03A_FIXTURE = PACKAGE_ROOT / "fixtures" / "a03a" / "released_score_export_fixture.json"
A03B_FIXTURE = PACKAGE_ROOT / "fixtures" / "a03b" / "provider_fixture.json"
TASK1_FIXTURE = PACKAGE_ROOT / "fixtures" / "part2_task1" / "feature_fixture.json"


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _line(fixture, line_id):
    return next(item for item in fixture["canonicalLines"]
                if item["id"] == line_id)


def _outcome_from_row(row, *, league=None):
    row = dict(row)
    row.setdefault("disciplineVerified", True)
    return mf.build_outcome_record(
        row, league=league or mr.PRIMARY_LEAGUE["leagueId"], season="2027")


def _case_for_outcome(outcome, *, index=0):
    case = tr.make_case(
        outcome["targetDate"], outcome["playerId"], outcome["gameId"],
        split="reserved_diagnostic", league=mr.PRIMARY_LEAGUE["leagueId"])
    case["outcomeId"] = outcome["outcomeId"]
    case["features"] = [0.0] * len(mf.FEATURE_COLUMNS)
    case["featureVectorLength"] = len(mf.FEATURE_COLUMNS)
    case["coverage"] = {"status": "usable", "usableForPlayedModeling": True}
    case["caseWeight"] = 1.0
    case["seed"] = 1000 + index
    return case


class _DummyHead:
    def __init__(self, version):
        self.source_version = version
        self.candidateVersion = version


class _FakeRealComposerCandidate:
    """Minimal rescoreable-box candidate for real-head export adapter tests."""

    candidateId = "a16b_fake_real_composer"
    candidateVersion = mc.CANDIDATE_VERSION
    arm = "independent_heads"
    ablation = "combined"
    training_cutoff = "2026-09-30"

    def __init__(self, outputs_by_case):
        self.outputs = copy.deepcopy(outputs_by_case)
        self.source_versions = {
            "donorPolicy": "synthetic_adapter_test",
            "evidenceKind": "synthetic",
        }
        self.donors = []
        self.minutes_head = _DummyHead("fake-minutes-1")
        self.shooting_head = _DummyHead("fake-shooting-1")
        self.counts_head = _DummyHead("fake-counts-1")
        self.baseline_exposure_provider = _DummyHead("fake-baseline-1")
        self.fit_manifest = mr.make_consumer_fit_manifest(
            model_version=self.candidateVersion,
            training_cutoff=self.training_cutoff,
            training_outcome_ids=["2026-09-01|gsynthetic|psynthetic"],
            training_outcome_date_range={"from": "2026-09-01",
                                         "to": "2026-09-01"},
            feature_version=mf.FEATURE_VERSION,
            preprocessing_version="synthetic_real_composer_export_test",
            execution_timestamp="2026-09-01T00:00:00+00:00")

    def _source_versions_for(self, case):
        return dict(self.source_versions)

    def predict(self, case, draw_count=320, seed=0, scoring_weights=None):
        weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
        template = self.outputs[str(case["caseId"])]
        n = int(draw_count)
        repeats = (n + len(template["lines"]) - 1) // len(template["lines"])
        lines = (template["lines"] * repeats)[:n]
        minutes = (template["minutes"] * repeats)[:n]
        boxes = {field: [int(line[field]) for line in lines]
                 for field in model.COUNTS}
        scores = sl.score_box_arrays(boxes, weights, minutes=minutes)
        return {
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "league": case.get("league") or "unknown",
            "scoringVersion": model.scoring_version(weights),
            "featureVersion": case.get("featureVersion", mf.FEATURE_VERSION),
            "origin": case["origin"],
            "gameId": case["gameId"],
            "playerId": case["playerId"],
            "outputKind": "rescoreable_box",
            "forecastBasis": "synthetic_real_composer_box",
            "coverage": {"status": "usable", "reason": "synthetic_test"},
            "trainingCutoff": self.training_cutoff,
            "sourceVersions": dict(self.source_versions),
            "seed": int(seed),
            "scenarioIds": [f"{case['caseId']}::draw::{i:04d}"
                            for i in range(n)],
            "boxScoreDraws": boxes,
            "minutesDraws": list(map(float, minutes)),
            "scoreDraws": [float(value) for value in scores],
            "fallbackFlags": [False] * n,
            "sourceFlags": ["synthetic_adapter_test"] * n,
            "provenance": {"source": "synthetic_adapter_test"},
        }


class _FakeForestExportCandidate:
    """Minimal forest candidate exposing a donor pool with exact minutes."""

    candidateId = "fake_forest_export"
    candidateVersion = ff.FOREST_CANDIDATE_VERSION
    fit_id = "fake-fit"
    training_cutoff = "2026-01-01"
    config = {"nEstimators": 1}

    def __init__(self, line, minutes):
        self.pool_count = len(minutes)
        self._pool_lines = np.asarray(
            [[int(line[field]) for field in model.COUNTS]] * len(minutes),
            dtype=np.int32)
        self._pool_minutes = np.asarray(minutes, dtype=np.float64)
        self._pool_discipline_verified = np.ones(len(minutes), dtype=np.int8)

    def simulate_case(self, case, draw_count=320, seed=0,
                      scoring_weights=None):
        count = int(draw_count)
        indices = np.asarray(
            [i % self.pool_count for i in range(count)], dtype=np.int32)
        return {"unavailable": False, "sampledPoolIndices": indices}


class A16bScoringAdaptersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = _load(A16A_FIXTURE)
        cls.defect = _line(cls.fixture, "defect_32_5_minutes_10_points")
        cls.bonus = _line(cls.fixture, "bonus_thresholds_triple_double")
        cls.impossible = next(
            item for item in cls.fixture["rejectionCases"]
            if item["id"] == "impossible_two_point_line")["line"]

    # ------------------------------------------------------------------
    # Direct outcome target / training labels
    # ------------------------------------------------------------------
    def test_direct_outcome_and_training_labels_use_minute_aware_complete_line(self):
        row = dict(self.fixture["defectReproduction"]["row"])
        row.setdefault("disciplineVerified", True)
        row.update(self.defect["counts"])
        outcome = _outcome_from_row(row)
        probe_weights = dict(self.fixture["defectReproduction"]["weights"])
        self.assertEqual(outcome["minutes"], 32.5)
        self.assertEqual(outcome["boxScore"], self.defect["counts"])
        self.assertEqual(mf.score_outcome(outcome, probe_weights), 42.5)
        self.assertEqual(
            mf.score_outcome(outcome, mr.MINUTE_WEIGHTS), 48.8)
        self.assertEqual(mf.score_outcome(outcome, mr.PRIMARY_WEIGHTS), 10.5)
        self.assertEqual(mf.score_outcome(outcome, mr.ALTERNATE_WEIGHTS), 21.9)
        missing = copy.deepcopy(outcome)
        missing["minutes"] = None
        self.assertIsNone(mf.score_outcome(missing, probe_weights))
        self.assertIsNone(mf.score_outcome(missing, mr.MINUTE_WEIGHTS))
        self.assertIsNone(mf.score_outcome(missing, mr.PRIMARY_WEIGHTS))

        case = _case_for_outcome(outcome)
        case["scoringVersion"] = model.scoring_version(probe_weights)
        case["scoringWeights"] = dict(probe_weights)
        x, y, w, summary = md._collect_training_arrays(
            [case], {outcome["outcomeId"]: outcome},
            scoring_weights=probe_weights)
        self.assertEqual(x.shape[0], 1)
        self.assertEqual(float(y[0]), 42.5)
        self.assertEqual(summary["excludedCounts"], {})

        minute_case = _case_for_outcome(outcome, index=2)
        minute_case["scoringVersion"] = mr.MINUTE_SCORING_VERSION
        minute_case["scoringWeights"] = dict(mr.MINUTE_WEIGHTS)
        xm, ym, wm, summary_m = md._collect_training_arrays(
            [minute_case], {outcome["outcomeId"]: outcome},
            scoring_weights=mr.MINUTE_WEIGHTS)
        self.assertEqual(float(ym[0]), 48.8)

        missing_case = _case_for_outcome(missing, index=1)
        missing_case["scoringVersion"] = model.scoring_version(probe_weights)
        missing_case["scoringWeights"] = dict(probe_weights)
        x2, y2, w2, summary2 = md._collect_training_arrays(
            [missing_case], {missing["outcomeId"]: missing},
            scoring_weights=probe_weights)
        self.assertEqual(len(y2), 0)
        self.assertEqual(summary2["excludedCounts"].get("missing_minutes"), 1)

        with self.assertRaises(sl.ScoringLineError) as context:
            mf.outcome_line_for_scoring(
                {"playedVerified": True, "boxScore": dict(self.impossible)})
        self.assertEqual(context.exception.code, "two_point_makes_exceed_attempts")

        direct = md.DirectQuantileCandidate()
        out = direct.predict(case, draw_count=4, seed=7,
                             scoring_weights=probe_weights)
        self.assertEqual(out["coverage"]["status"], "unavailable")
        self.assertNotIn("minutesDraws", out)
        self.assertNotIn("boxScoreDraws", out)
        self.assertNotIn("scoreDraws", out)
        self.assertEqual(md.CANDIDATE_VERSION, "part2-task2-direct-quantile-2")

    def test_canonical_validator_rejections_reproduce_contract_cases(self):
        for rejection in self.fixture["rejectionCases"]:
            line = dict(rejection["line"])
            operation = rejection["operation"]
            if operation == "validate_scoring_line":
                with self.assertRaises(sl.ScoringLineError) as context:
                    sl.validate_scoring_line(line)
                self.assertEqual(context.exception.code, rejection["expectedCode"],
                                 rejection["description"])
            elif operation == "score_scoring_line":
                weights = mr.MINUTE_WEIGHTS
                with self.assertRaises(sl.ScoringLineError) as context:
                    if rejection["id"] == "negative_minutes_for_minute_rule":
                        sl.score_scoring_line(line, weights, minutes=-1.0)
                    else:
                        sl.score_scoring_line(line, weights)
                self.assertEqual(context.exception.code, rejection["expectedCode"],
                                 rejection["description"])

    # ------------------------------------------------------------------
    # A03 provider/replay canonical validation and rescoring
    # ------------------------------------------------------------------
    def test_provider_rescore_validates_complete_lines_and_minutes(self):
        lines = [self.defect["counts"], self.bonus["counts"]]
        minutes = [32.5, 38.75]
        fields = {field: [int(line[field]) for line in lines]
                  for field in model.COUNTS}
        for weights in (mr.PRIMARY_WEIGHTS, mr.ALTERNATE_WEIGHTS,
                        mr.MINUTE_WEIGHTS):
            expected = [
                model.score({**line, "min": minute}, weights)
                for line, minute in zip(lines, minutes)]
            self.assertEqual(
                replay.rescore_complete_lines(fields, minutes, weights),
                expected)
        with self.assertRaises(ValueError) as context:
            replay.rescore_complete_lines(fields, None, mr.MINUTE_WEIGHTS)
        self.assertEqual(getattr(context.exception, "code", None), "missing_minutes")
        self.assertEqual(
            replay.rescore_complete_lines(fields, None, mr.PRIMARY_WEIGHTS),
            [model.score(line, mr.PRIMARY_WEIGHTS) for line in lines])

        bad_fields = {field: list(values) for field, values in fields.items()}
        for field, value in self.impossible.items():
            bad_fields[field][0] = int(value)
        with self.assertRaises(ValueError) as context:
            replay.rescore_complete_lines(bad_fields, minutes, mr.PRIMARY_WEIGHTS)
        self.assertIn("two-point", str(context.exception))
        partial = {field: list(values) for field, values in fields.items()
                   if field != "ast"}
        with self.assertRaises(ValueError):
            replay.rescore_complete_lines(partial, minutes, mr.PRIMARY_WEIGHTS)
        fractional = {field: list(values) for field, values in fields.items()}
        fractional["pts"] = [float(v) + 0.5 for v in fractional["pts"]]
        with self.assertRaises(ValueError):
            replay.rescore_complete_lines(
                fractional, minutes, mr.PRIMARY_WEIGHTS)
        alias_conflict = {field: list(values) for field, values in fields.items()}
        alias_conflict["tpm"] = [
            int(v) + 1 for v in alias_conflict["fg3m"]]
        with self.assertRaises(ValueError):
            replay.rescore_complete_lines(
                alias_conflict, minutes, mr.PRIMARY_WEIGHTS)
        derived_bad = {field: list(values) for field, values in fields.items()}
        derived_bad["fgmi"] = [
            int(v) + 1 for v in
            (np.asarray(derived_bad["fga"]) - np.asarray(derived_bad["fgm"]))]
        with self.assertRaises(ValueError):
            replay.rescore_complete_lines(
                derived_bad, minutes, mr.PRIMARY_WEIGHTS)

        # Fractional/minuted precision, negative scoring and bonuses rescore
        # exactly under the released Decimal scorer for all canonical lines.
        for line in self.fixture["canonicalLines"]:
            counts_list = [
                {field: int(line["counts"][field]) for field in model.COUNTS}
                for _ in range(2)]
            box_fields = {
                field: [item[field] for item in counts_list]
                for field in model.COUNTS
            }
            minutes_list = [line["minutes"], line["minutes"]]
            for probe_name, probe in self.fixture["probeConfigs"].items():
                weights = dict(probe["weights"])
                expected = [float(line["expected"]["probes"][probe_name])] * 2
                self.assertEqual(
                    replay.rescore_complete_lines(
                        box_fields, minutes_list, weights),
                    expected, (line["id"], probe_name))
        tie = self.fixture["roundingAndTie"]["strictTie"]
        tie_metrics = mr.case_score_metrics(
            tie["draws"], tie["actual"], [tie["threshold"]])
        self.assertEqual(
            tie_metrics["strictBeatProbabilities"][tie["threshold"]],
            tie["expectedStrictBeatProbability"])
        self.assertEqual(
            tie_metrics["strictBeatBrier"],
            tie["expectedStrictBeatBrier"])

        score_only = {
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "scoreDraws": [1.0, 2.0],
            "drawCount": 2,
        }
        self.assertEqual(
            replay.rescore_provider_output(score_only, mr.PRIMARY_WEIGHTS),
            [1.0, 2.0])
        with self.assertRaises(ValueError):
            replay.rescore_provider_output(score_only, mr.ALTERNATE_WEIGHTS)
        with_minutes = copy.deepcopy(score_only)
        with_minutes["minutesDraws"] = [20.0, 20.0]
        with self.assertRaises(ValueError):
            replay.rescore_provider_output(with_minutes, mr.PRIMARY_WEIGHTS)
        official = {
            "externalZeroOverride": True, "drawCount": 2,
            "scoreDraws": [0.0, 0.0], "boxScoreDraws": None,
            "minutesDraws": None,
        }
        self.assertEqual(
            replay.rescore_provider_output(official, mr.PRIMARY_WEIGHTS),
            [0.0, 0.0])
        official_bad = dict(official, boxScoreDraws=bad_fields)
        with self.assertRaises(ValueError):
            replay.rescore_provider_output(official_bad, mr.PRIMARY_WEIGHTS)

    def test_fixture_provider_rejects_impossible_line_and_exact_minute_rescore(self):
        fixture = a03b_tests._fixture()
        provider = replay.FixtureReleasedComparatorProvider(A03B_FIXTURE)
        case = next(c for c in a03b_tests._fixture_cases(fixture)
                    if c["caseId"] in
                    fixture["scenarioCoverage"]["completeLines"])
        weights = dict(fixture["defaultScoringWeights"])
        n = int(case["drawCount"]) if "drawCount" in case else 8
        output = provider.predict(
            case, draw_count=n, seed=case["seed"], scoring_weights=weights)
        replay.validate_provider_output(
            output, case, provider=provider, expected_draw_count=n,
            expected_seed=case["seed"], scoring_weights=weights)
        minute_scores = replay.rescore_complete_lines(
            output["boxScoreDraws"], output["minutesDraws"], mr.MINUTE_WEIGHTS)
        for index, score in enumerate(minute_scores):
            counts = {field: output["boxScoreDraws"][field][index]
                      for field in model.COUNTS}
            self.assertEqual(
                score,
                sl.score_scoring_line(
                    counts, mr.MINUTE_WEIGHTS,
                    minutes=output["minutesDraws"][index]))
        export = replay.build_comparator_export(
            [case], provider, scoring_weights=weights, draw_count=n,
            alternate_scoring_weights=mr.MINUTE_WEIGHTS)
        validation = replay.validate_comparator_export(export)
        self.assertTrue(validation["valid"])
        entry = export["entries"][case["caseId"]]
        alt = export["alternateScoring"]["entries"][case["caseId"]]
        self.assertEqual(alt["scoreDraws"], minute_scores)
        self.assertNotEqual(alt["scoreDraws"], entry["scoreDraws"])
        tampered = copy.deepcopy(export)
        tampered["entries"][case["caseId"]]["scoreDraws"] = [
            float(value) + 1.0 for value in
            tampered["entries"][case["caseId"]]["scoreDraws"]]
        tampered.pop("checksum", None)
        tampered["checksum"] = replay._export_checksum(tampered)
        with self.assertRaises(ValueError):
            replay.validate_comparator_export(tampered)
        mutated = copy.deepcopy(fixture)
        record = mutated["cases"][case["caseId"]]
        for field, value in self.impossible.items():
            record["boxScoreDraws"][field] = [int(value)] * n
        impossible_provider = replay.FixtureReleasedComparatorProvider(mutated)
        with self.assertRaises(ValueError) as context:
            impossible_provider.predict(
                case, draw_count=n, seed=case["seed"],
                scoring_weights=weights)
        self.assertIn("two-point", str(context.exception))

    def test_production_provider_requires_a03a_validation_and_supports_minute_rescore(self):
        with tempfile.TemporaryDirectory(prefix="a16b-provider-") as tmp:
            db, context = a03b_tests._synthetic_production_db(
                Path(tmp) / "prod.db")
            try:
                provider = replay.ReleasedProductionComparatorProvider(
                    replay.EvidenceIndex(db))
                case = a03b_tests._production_case(context)
                weights = dict(context["weights"])
                output = provider.predict(
                    case, draw_count=16, seed=1234,
                    scoring_weights=weights)
                replay.validate_provider_output(
                    output, case, provider=provider, expected_draw_count=16,
                    expected_seed=1234, scoring_weights=weights)
                self.assertEqual(output["forecastBasis"], "assumes_playing")
                self.assertTrue(output["flags"]["canonicalValidationApplied"])
                self.assertTrue(output["flags"]["canonicalValidationValid"])
                self.assertEqual(
                    output["flags"]["exportSchemaVersion"],
                    "a03a-released-score-export-2")
                self.assertTrue(output["coverage"]["canonicalValidationValid"])
                minute_scores = [
                    sl.score_scoring_line(
                        {field: output["boxScoreDraws"][field][i]
                         for field in model.COUNTS},
                        mr.MINUTE_WEIGHTS,
                        minutes=output["minutesDraws"][i])
                    for i in range(16)]
                self.assertEqual(
                    replay.rescore_provider_output(
                        output, mr.MINUTE_WEIGHTS),
                    minute_scores)
                self.assertEqual(
                    replay.rescore_provider_output(output, weights),
                    output["scoreDraws"])

                export = replay.build_comparator_export(
                    [case], provider, scoring_weights=weights, draw_count=16,
                    alternate_scoring_weights=mr.MINUTE_WEIGHTS)
                self.assertTrue(
                    replay.validate_comparator_export(export)["valid"])
                entry = export["entries"][case["caseId"]]
                alt = export["alternateScoring"]["entries"][case["caseId"]]
                self.assertEqual(alt["scoreDraws"], minute_scores)
                self.assertEqual(entry["rescoreVerification"]["maxAbsDiff"], 0.0)

                original_forecast = replay.production_forecast

                def patched(mutator):
                    def _call(*args, **kwargs):
                        result = original_forecast(*args, **kwargs)
                        research = result.get("_research")
                        if isinstance(research, dict):
                            mutator(research, result)
                        return result
                    return _call

                def bad_schema(research, result):
                    research["exportSchemaVersion"] = "legacy-provisional-1"

                with mock.patch.object(
                        replay, "production_forecast",
                        side_effect=patched(bad_schema)):
                    bad = provider.predict(
                        case, draw_count=16, seed=1234,
                        scoring_weights=weights)
                self.assertEqual(bad["forecastBasis"], "unavailable")
                self.assertIn(
                    "UNSUPPORTED_RESEARCH_EXPORT_SCHEMA_VERSION",
                    bad["coverage"]["reason"])
                self.assertIsNone(bad["boxScoreDraws"])
                self.assertIsNone(bad["minutesDraws"])

                def bad_flag(research, result):
                    research["flags"]["canonicalValidationValid"] = False

                with mock.patch.object(
                        replay, "production_forecast",
                        side_effect=patched(bad_flag)):
                    bad_flag_out = provider.predict(
                        case, draw_count=16, seed=1234,
                        scoring_weights=weights)
                self.assertEqual(bad_flag_out["forecastBasis"], "unavailable")
                self.assertIn(
                    "CANONICAL_LINE_VALIDATION",
                    bad_flag_out["coverage"]["reason"])

                def impossible_line(research, result):
                    for line in research["lines"]:
                        for field, value in self.impossible.items():
                            line[field] = int(value)

                with mock.patch.object(
                        replay, "production_forecast",
                        side_effect=patched(impossible_line)):
                    bad_line = provider.predict(
                        case, draw_count=16, seed=1234,
                        scoring_weights=weights)
                self.assertEqual(bad_line["forecastBasis"], "unavailable")
                self.assertIn("INVALID_COMPLETE_LINE_EVIDENCE",
                              bad_line["coverage"]["reason"])
                self.assertIn("two-point",
                              bad_line["coverage"]["reason"])

                def missing_minutes(research, result):
                    research["minutes"] = []

                with mock.patch.object(
                        replay, "production_forecast",
                        side_effect=patched(missing_minutes)):
                    bad_minutes = provider.predict(
                        case, draw_count=16, seed=1234,
                        scoring_weights=weights)
                self.assertEqual(bad_minutes["forecastBasis"], "unavailable")
                self.assertIn("INVALID_COMPLETE_LINE_EVIDENCE",
                              bad_minutes["coverage"]["reason"])
            finally:
                db.close()

    # ------------------------------------------------------------------
    # Composer / real-head exports
    # ------------------------------------------------------------------
    def test_components_export_adapter_verify_rescore_and_version_rejection(self):
        package = mf.load_fixture_package(TASK1_FIXTURE)
        donors = mc.donor_pool_from_fixture_package(package)
        minute_case = mf.build_fixture_dataset(
            package, "fixture_minute")["cases"][0]

        def _candidate(minutes_head, ablation, baseline_exposure):
            return mc.ComponentsCandidate(
                minutes_head=minutes_head,
                shooting_head=components_tests.StaticShootingHead({
                    "fgm": 4, "fga": 10, "fg3m": 1, "fg3a": 3,
                    "ftm": 2, "fta": 2,
                }),
                counts_head=components_tests.StaticCountsHead({
                    "oreb": 2, "dreb": 5, "ast": 4, "stl": 1, "blk": 1,
                    "tov": 2,
                }),
                baseline_exposure_provider=baseline_exposure,
                donors=donors, ablation=ablation,
                evidence_kind="fixture_mock",
                training_cutoff=mc.FIXTURE_TRAINING_CUTOFF)

        combined = _candidate(
            components_tests.ConstantMinutesHead(35.0), "combined",
            components_tests.ConstantMinutesHead(20.0)).predict(
                minute_case, draw_count=8, seed=int(minute_case["seed"]),
                scoring_weights=mr.MINUTE_WEIGHTS)
        np.testing.assert_allclose(combined["minutesDraws"], [35.0] * 8)
        combined_boxes = {field: combined["boxScoreDraws"][field]
                          for field in model.COUNTS}
        np.testing.assert_allclose(
            combined["scoreDraws"],
            sl.score_box_arrays(
                combined_boxes, mr.MINUTE_WEIGHTS,
                minutes=combined["minutesDraws"]), atol=1e-12)
        shooting_only = _candidate(
            components_tests.ConstantMinutesHead(35.0), "shooting_only",
            components_tests.ConstantMinutesHead(20.0)).predict(
                minute_case, draw_count=8, seed=int(minute_case["seed"]),
                scoring_weights=mr.MINUTE_WEIGHTS)
        np.testing.assert_allclose(shooting_only["minutesDraws"], [20.0] * 8)
        shooting_boxes = {field: shooting_only["boxScoreDraws"][field]
                          for field in model.COUNTS}
        rescored_20 = sl.score_box_arrays(
            shooting_boxes, mr.MINUTE_WEIGHTS,
            minutes=shooting_only["minutesDraws"])
        np.testing.assert_allclose(
            shooting_only["scoreDraws"], rescored_20, atol=1e-12)
        wrong_35 = sl.score_box_arrays(
            shooting_boxes, mr.MINUTE_WEIGHTS, minutes=[35.0] * 8)
        np.testing.assert_allclose(
            np.asarray(shooting_only["scoreDraws"]) - wrong_35, -15.0,
            atol=1e-9)

        with tempfile.TemporaryDirectory(prefix="a16b-components-") as tmp:
            export_dir = Path(tmp) / "export"
            result = mc.export_predictions_artifacts(
                export_dir, TASK1_FIXTURE, draw_count=4)
            self.assertTrue(Path(result["predictionsPath"]).exists())
            report = msa.verify_components_predictions_export(export_dir)
            self.assertTrue(report["verified"])
            self.assertEqual(report["manifestVersion"],
                             mc.PREDICTIONS_EXPORT_VERSION)
            self.assertEqual(report["leagueCount"], 3)
            for league_key in ("fixture_primary", "fixture_alternate",
                               "fixture_minute"):
                league = report["leagues"][league_key]
                self.assertEqual(league["activeScoreMaxAbsDiff"], 0.0)
                self.assertEqual(
                    set(league["rescoreConfigs"]),
                    {"primary", "alternate", "minute_weighted"})
                self.assertTrue(
                    league["rescoreConfigs"]["minute_weighted"]["requiresMinutes"])
            loaded = msa.load_components_predictions_export(export_dir)
            self.assertIn("primary__scoreDraws", loaded["arrays"])
            self.assertEqual(loaded["verification"]["verified"], True)
            manifest_path = export_dir / "predictions_manifest.json"
            body = json.loads(manifest_path.read_text(encoding="utf-8"))
            legacy = copy.deepcopy(body)
            legacy["predictionsContractVersion"] = \
                "part2-task7-fixture-predictions-1"
            manifest_path.write_text(json.dumps(legacy), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "legacy.*version"):
                msa.verify_components_predictions_export(export_dir)

    def test_real_heads_export_adapter_verify_rescore_and_version_rejection(self):
        cases = []
        outcomes = {}
        outputs = {}
        line_defect = self.defect["counts"]
        line_bonus = self.bonus["counts"]
        templates = [
            ([line_defect, line_bonus], [32.5, 38.75]),
            ([line_bonus, line_defect], [41.3, 12.25]),
        ]
        for index, (lines, minutes) in enumerate(templates):
            day = f"2026-12-{10 + index:02d}"
            origin = f"2026-12-{9 + index:02d}T12:00:00+00:00"
            case = {
                "caseId": f"{origin}|{day}|p{index}|g{index}",
                "outcomeId": f"{day}|g{index}|p{index}",
                "gameId": f"g{index}", "playerId": f"p{index}",
                "origin": origin, "targetDate": day,
                "featureVersion": mf.FEATURE_VERSION,
                "caseWeight": 1.0, "split": "development",
                "seed": 4200 + index,
                "coverage": {"status": "usable",
                             "usableForPlayedModeling": True},
            }
            cases.append(case)
            outcomes[case["outcomeId"]] = {
                "outcomeId": case["outcomeId"], "targetDate": day,
                "playedVerified": True,
            }
            outputs[case["caseId"]] = {"lines": lines, "minutes": minutes}
        candidate = _FakeRealComposerCandidate(outputs)
        with tempfile.TemporaryDirectory(prefix="a16b-real-export-") as tmp:
            export_dir = Path(tmp) / "export"
            result = mcr.export_real_predictions_artifacts(
                export_dir, candidate, cases, outcomes,
                scoring_weights=mr.MINUTE_WEIGHTS, draw_count=4,
                cohort_meta={"weekBlocks": ["2026-W50"]})
            self.assertEqual(result["caseCount"], 2)
            report = msa.verify_real_heads_predictions_export(export_dir)
            self.assertTrue(report["verified"])
            self.assertEqual(report["manifestVersion"], mcr.REAL_EXPORT_VERSION)
            self.assertEqual(report["scoringVersion"],
                             mr.MINUTE_SCORING_VERSION)
            self.assertTrue(report["requiresMinutes"])
            self.assertEqual(report["drawRescoreMaxAbsDiff"], 0.0)
            self.assertEqual(
                set(report["rescoreConfigs"]),
                {"primary", "alternate", "minute_weighted"})
            loaded = msa.load_real_heads_predictions_export(export_dir)
            arrays = loaded["arrays"]
            self.assertEqual(arrays["minutesDraws"].dtype, np.float64)
            self.assertEqual(arrays["scoreDraws"].shape, (2, 4))
            flat = arrays["drawLineIndex"].reshape(-1)
            line_table = arrays["lineTable"]
            boxes = {field: line_table[flat, column]
                     for column, field in enumerate(model.COUNTS)}
            minutes = arrays["minutesDraws"].reshape(-1)
            for weights in (mr.PRIMARY_WEIGHTS, mr.ALTERNATE_WEIGHTS,
                            mr.MINUTE_WEIGHTS):
                rescored = sl.score_box_arrays(
                    boxes, weights, minutes=minutes)
                direct = np.asarray([
                    model.score({**{field: int(boxes[field][i])
                                    for field in model.COUNTS},
                                 "min": float(minutes[i])}, weights)
                    for i in range(len(minutes))])
                np.testing.assert_allclose(rescored, direct, atol=1e-12)
                if weights == mr.MINUTE_WEIGHTS:
                    np.testing.assert_allclose(
                        rescored, arrays["scoreDraws"].reshape(-1), atol=1e-12)
            manifest_path = export_dir / "predictions_manifest.json"
            body = json.loads(manifest_path.read_text(encoding="utf-8"))
            legacy = copy.deepcopy(body)
            legacy["predictionsContractVersion"] = \
                "part2-task7-real-head-predictions-1"
            manifest_path.write_text(json.dumps(legacy), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "legacy.*version"):
                msa.verify_real_heads_predictions_export(export_dir)

    # ------------------------------------------------------------------
    # Forest export exact fractional minutes / legacy rejection
    # ------------------------------------------------------------------
    def test_forest_export_preserves_exact_fractional_minutes_and_rejects_legacy(self):
        minutes = [20.0, 20.0000004]
        candidate = _FakeForestExportCandidate(self.defect["counts"], minutes)
        case = tr.make_case("2027-01-10", "p1", "g1",
                            league=mr.PRIMARY_LEAGUE["leagueId"])
        outcome = tr.make_outcome(
            case["targetDate"], case["playerId"], case["gameId"],
            line=dict(self.defect["counts"]), minutes=20.0)
        case["outcomeId"] = outcome["outcomeId"]
        case["features"] = [0.0] * len(mf.FEATURE_COLUMNS)
        case["coverage"] = {"status": "usable", "usableForPlayedModeling": True}
        with tempfile.TemporaryDirectory(prefix="a16b-forest-") as tmp:
            export_dir = Path(tmp) / "export"
            summary = ff.export_development_fold_lines(
                {5: candidate}, {5: [case]},
                {outcome["outcomeId"]: outcome}, output_dir=export_dir,
                draw_count=4)
            self.assertEqual(summary["lineCount"], 2)
            with np.load(export_dir / "development_lines.npz",
                         allow_pickle=False) as archive:
                exported_minutes = archive["lineMinutes"]
                draw_indices = archive["drawLineIndex"]
                line_table = archive["lineTable"]
            self.assertEqual(exported_minutes.tolist(), minutes)
            report = msa.verify_forest_development_export(export_dir)
            self.assertTrue(report["verified"])
            self.assertEqual(report["maxMinuteLineScoreDiff"], 0.0)
            boxes = {field: line_table[draw_indices.reshape(-1), column]
                     for column, field in enumerate(model.COUNTS)}
            draw_minutes = exported_minutes[draw_indices.reshape(-1)]
            minute_scores = sl.score_box_arrays(
                boxes, mr.MINUTE_WEIGHTS, minutes=draw_minutes)
            expected = [model.score(
                {**self.defect["counts"],
                 "min": float(draw_minutes[i])}, mr.MINUTE_WEIGHTS)
                for i in range(len(draw_minutes))]
            np.testing.assert_allclose(minute_scores, expected, atol=1e-12)
            manifest_path = export_dir / "manifest.json"
            body = json.loads(manifest_path.read_text(encoding="utf-8"))
            body["exportVersion"] = "part2-task3-development-lines-export-1"
            manifest_path.write_text(json.dumps(body), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "forest export version"):
                msa.verify_forest_development_export(export_dir)

    # ------------------------------------------------------------------
    # Ensemble conditional exposure, calibration indices, score-only
    # ------------------------------------------------------------------
    def _ensemble_bundle(self, component_id, line, minutes):
        rows = [{
            "origin": "2027-01-08T12:00:00+00:00",
            "targetDate": "2027-01-10", "gameId": "9001",
            "playerId": "8001", "actual": 10.0,
            "boxLines": [dict(line)],
            "minutesDraws": [float(minutes)],
            "trainingCutoff": "2027-01-01",
        }]
        return me.make_synthetic_bundle(
            component_id, rows, scoring_weights=mr.MINUTE_WEIGHTS,
            league_id=mr.MINUTE_LEAGUE["leagueId"],
            output_kind="rescoreable_box")

    def test_ensemble_conditional_exposure_calibration_indices_and_score_only(self):
        case = {
            **ensemble_tests._case_identity_fields(),
            "league": mr.MINUTE_LEAGUE["leagueId"], "coverage": {},
        }
        bundle_a = self._ensemble_bundle("A", self.defect["counts"], 20.0)
        bundle_b = self._ensemble_bundle("B", self.bonus["counts"], 35.0)
        predictions = {
            "A": bundle_a["cases"][0]["prediction"],
            "B": bundle_b["cases"][0]["prediction"],
        }
        output = me.sample_ensemble_case(
            case, predictions, {"A": 0.5, "B": 0.5},
            ensemble_kind="rescoreable_box",
            scoring_weights=mr.MINUTE_WEIGHTS, draw_count=64, seed=4242,
            training_cutoff="2027-01-01")
        boxes = {field: np.asarray(output["boxScoreDraws"][field],
                                   dtype=np.int64)
                 for field in model.COUNTS}
        minutes = np.asarray(output["minutesDraws"], dtype=float)
        scores = np.asarray(output["scoreDraws"], dtype=float)
        defect_tuple = tuple(self.defect["counts"][field]
                             for field in model.COUNTS)
        bonus_tuple = tuple(self.bonus["counts"][field]
                            for field in model.COUNTS)
        seen = set()
        for index in range(64):
            row = tuple(int(boxes[field][index]) for field in model.COUNTS)
            expected_minutes = 20.0 if row == defect_tuple else 35.0
            self.assertEqual(float(minutes[index]), expected_minutes)
            seen.add("A" if row == defect_tuple else "B")
            self.assertAlmostEqual(
                float(scores[index]),
                model.score({**{field: int(boxes[field][index])
                                for field in model.COUNTS},
                             "min": float(minutes[index])},
                            mr.MINUTE_WEIGHTS),
                places=9)
        self.assertEqual(seen, {"A", "B"})
        self.assertNotIn(27.5, minutes.tolist())
        for weights in (mr.PRIMARY_WEIGHTS, mr.ALTERNATE_WEIGHTS,
                        mr.MINUTE_WEIGHTS):
            rescored = msa.rescore_ensemble_case_output(output, weights)
            expected = sl.score_box_arrays(boxes, weights, minutes=minutes)
            np.testing.assert_allclose(rescored["scoreDraws"], expected,
                                       atol=1e-12)
            self.assertTrue(rescored["rescoringAvailable"])
            self.assertTrue(rescored["rescoredFromCompleteLines"])
            if weights == mr.MINUTE_WEIGHTS:
                np.testing.assert_allclose(rescored["scoreDraws"], scores,
                                           atol=1e-12)
        cdf = list(np.linspace(0.0, 1.0, len(calibration.GRID)))
        indices = calibration.weighted_draws(scores, cdf)
        reindexed = copy.deepcopy(output)
        reindexed["boxScoreDraws"] = {
            field: values[indices] for field, values in boxes.items()}
        reindexed["minutesDraws"] = minutes[indices]
        reindexed["scoreDraws"] = scores[indices]
        rescored = msa.rescore_ensemble_case_output(
            reindexed, mr.MINUTE_WEIGHTS)
        np.testing.assert_allclose(
            rescored["scoreDraws"], scores[indices], atol=1e-12)
        for index in range(len(indices)):
            row = tuple(int(boxes[field][indices[index]])
                        for field in model.COUNTS)
            self.assertEqual(
                float(reindexed["minutesDraws"][index]),
                20.0 if row == defect_tuple else 35.0)
        missing_minutes = copy.deepcopy(predictions)
        missing_minutes["A"].pop("minutesDraws", None)
        with self.assertRaises(sl.ScoringLineError) as context:
            me.sample_ensemble_case(
                case, missing_minutes, {"A": 0.5, "B": 0.5},
                ensemble_kind="rescoreable_box",
                scoring_weights=mr.MINUTE_WEIGHTS, draw_count=8, seed=1,
                training_cutoff="2027-01-01")
        self.assertEqual(context.exception.code, "missing_minutes")

        score_rows = [{
            "origin": "2027-01-08T12:00:00+00:00",
            "targetDate": "2027-01-10", "gameId": "9001",
            "playerId": "8001",
            "outcomeLine": dict(self.defect["counts"]),
            "outcomeMinutes": 32.5,
            "scoreDraws": [48.8, 48.8],
            "trainingCutoff": "2027-01-01",
        }]
        score_bundle = me.make_synthetic_bundle(
            "direct", score_rows, scoring_weights=mr.MINUTE_WEIGHTS,
            league_id=mr.MINUTE_LEAGUE["leagueId"],
            output_kind="score_only")
        cohort = me.build_cohort(
            [score_bundle], scoring_weights=mr.MINUTE_WEIGHTS,
            scoring_version=mr.MINUTE_SCORING_VERSION,
            ensemble_kind="score_only")
        eligible = cohort["eligibleCases"][0]
        self.assertEqual(eligible["actual"], 48.8)
        score_output = me.sample_ensemble_case(
            eligible, {"direct": score_bundle["cases"][0]["prediction"]},
            {"direct": 1.0}, ensemble_kind="score_only",
            scoring_weights=mr.MINUTE_WEIGHTS, draw_count=8, seed=77,
            training_cutoff="2027-01-01")
        self.assertNotIn("boxScoreDraws", score_output)
        self.assertNotIn("minutesDraws", score_output)
        with self.assertRaises(ValueError):
            msa.rescore_ensemble_case_output(score_output, mr.PRIMARY_WEIGHTS)
        validated = msa.verify_ensemble_case_output(
            score_output, mr.MINUTE_WEIGHTS)
        self.assertFalse(validated["rescoringAvailable"])
        with self.assertRaises(ValueError):
            msa.verify_ensemble_case_output(score_output, mr.PRIMARY_WEIGHTS)
        with self.assertRaises(ValueError):
            me.make_synthetic_bundle(
                "score_only",
                [dict(score_rows[0], minutesDraws=[32.5, 32.5])],
                scoring_weights=mr.MINUTE_WEIGHTS,
                league_id=mr.MINUTE_LEAGUE["leagueId"],
                output_kind="score_only")

    # ------------------------------------------------------------------
    # Default forecast parity / legacy version handling
    # ------------------------------------------------------------------
    def test_default_forecast_unchanged_and_canonical_scoring_parity(self):
        self.assertEqual(model.VERSION, "quarter-role-closing-6")
        self.assertEqual(model.SIMULATION_SEED_VERSION,
                         "quarter-conditional-3")
        self.assertEqual(model.scoring_version(mr.PRIMARY_WEIGHTS),
                         "37f110a6426b573b")
        self.assertEqual(model.scoring_version(mr.ALTERNATE_WEIGHTS),
                         "4effbd2a355f2e82")
        self.assertEqual(model.scoring_version(mr.MINUTE_WEIGHTS),
                         "cda6783d3aec2c7e")
        fixture = _load(A03A_FIXTURE)
        fx = fixture["forecastFixture"]
        weights = fixture["scoringConfigs"][fx["weightsConfig"]]["weights"]
        profile = model.make_profile(
            fx["rows"], fx["game"]["home"],
            __import__("datetime").date.fromisoformat(fx["game"]["date"]))
        normal = model.forecast(
            fx["player"], fx["game"], fx["rows"], weights, fx["injury"],
            n=fx["n"], profile=profile, calibration=fx["calibration"],
            seed=fx["seed"])
        self.assertNotIn("_research", normal)
        digest = hashlib.sha256(
            json.dumps(normal, sort_keys=True, separators=(",", ":"),
                       allow_nan=False).encode("utf-8")).hexdigest()
        self.assertEqual(
            digest,
            "abce0596b254832061e80a7c676663355e9f9d700857190e9aff3513771b931c")
        researched = model.forecast(
            fx["player"], fx["game"], fx["rows"], weights, fx["injury"],
            n=fx["n"], profile=profile, calibration=fx["calibration"],
            seed=fx["seed"], research_export=True)
        without = {key: value for key, value in researched.items()
                   if key != "_research"}
        self.assertEqual(
            hashlib.sha256(json.dumps(
                without, sort_keys=True, separators=(",", ":"),
                allow_nan=False).encode("utf-8")).hexdigest(), digest)
        self.assertEqual(researched["_research"]["exportSchemaVersion"],
                         "a03a-released-score-export-2")
        self.assertTrue(
            researched["_research"]["lineValidation"]["wholeLineRescoreExact"])
        for line in self.fixture["canonicalLines"]:
            outcome = {"playedVerified": True, "status": "played",
                       "disciplineVerified": True,
                       "minutes": line["minutes"],
                       "boxScore": dict(line["counts"])}
            self.assertEqual(
                mf.score_outcome(outcome, mr.PRIMARY_WEIGHTS),
                line["expected"]["primary"])
            self.assertEqual(
                mf.score_outcome(outcome, mr.ALTERNATE_WEIGHTS),
                line["expected"]["alternate"])
            self.assertEqual(
                mf.score_outcome(outcome, mr.MINUTE_WEIGHTS),
                line["expected"]["minute_weighted"])

    def test_legacy_artifact_and_export_versions_rejected(self):
        with tempfile.TemporaryDirectory(prefix="a16b-legacy-") as tmp:
            directory = Path(tmp) / "legacy"
            manifest = mr.save_artifact(
                directory, {"weights": [0.5, 0.5]},
                candidate_id="cand", candidate_version="v1",
                training_cutoff="2026-10-28",
                source_versions={"source": "test"},
                training_outcome_ids=["2026-10-27|g1|p1"],
                model_version="model-1", fit_type="retrospective_reconstruction",
                inputs=[{"source": "appearance_revisions",
                         "revisionId": "rev-1",
                         "publishedAt": "2026-10-28T01:30:00+00:00",
                         "availableAt": "2026-10-28T01:30:00+00:00",
                         "evidenceQuality": "verified_publication"}],
                available_at="2026-10-28T04:00:00+00:00")
            body = copy.deepcopy(manifest)
            body["artifactContractVersion"] = "part2-task1-artifact-1"
            body["manifestSha256"] = mr.canonical_sha256(
                {key: value for key, value in body.items()
                 if key != "manifestSha256"})
            (directory / "artifact_manifest.json").write_text(
                json.dumps(body), encoding="utf-8")
            with self.assertRaisesRegex(
                    ValueError, "legacy artifact contract version .* re-export"):
                mr.load_artifact(directory, read_only=True)
            cache_dir = Path(tmp) / "legacy-cache"
            cache_manifest = mr.save_artifact(
                cache_dir, {"kind": "old_cache"},
                candidate_id="cand", candidate_version="v1",
                training_cutoff="2026-09-30",
                source_versions={"source": "test"})
            cache_body = copy.deepcopy(cache_manifest)
            cache_body["artifactContractVersion"] = "part2-task1-artifact-1"
            cache_body["manifestSha256"] = mr.canonical_sha256(
                {key: value for key, value in cache_body.items()
                 if key != "manifestSha256"})
            (cache_dir / "artifact_manifest.json").write_text(
                json.dumps(cache_body), encoding="utf-8")
            loaded = mr.load_artifact(cache_dir, read_only=True)
            self.assertEqual(loaded["manifest"]["artifactContractVersion"],
                             "part2-task1-artifact-1")
            with self.assertRaises(ValueError):
                mr.validate_artifact_origin(
                    cache_body, origin="2026-10-29T12:00:00+00:00")
        self.assertEqual(mr.REPLAY_VERSION, "part2-task1-ml-replay-2")
        self.assertEqual(mr.OUTPUT_CONTRACT_VERSION,
                         "part2-task1-candidate-output-2")
        self.assertEqual(mr.ARTIFACT_CONTRACT_VERSION,
                         "part2-task1-artifact-2")
        self.assertEqual(mc.COMPOSER_VERSION, "part2-task7-components-2")
        self.assertEqual(mcr.REAL_EXPORT_VERSION,
                         "part2-task7-real-head-predictions-2")
        self.assertEqual(ff.FOREST_EXPORT_VERSION,
                         "part2-task3-development-lines-export-2")
        self.assertEqual(me.ENSEMBLE_VERSION, "part2-task8-ensemble-3")


if __name__ == "__main__":
    unittest.main()
