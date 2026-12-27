"""Focused regressions for D39: supported ``trb`` rebound alias scoring.

All fixtures in this module are synthetic contract-only rows.  They verify
that ``model.events``/``model.score`` expand aliases from the computed result
mapping, preserve canonical scoring/numeric semantics, reject undecodable
compact rebound shapes explicitly, and propagate the corrected ``trb`` result
through form simulation, grading/scorecard, replay rescoring and forecast
consumers.
"""
from __future__ import annotations

import copy
import json
import math
import unittest
from datetime import date, timedelta

import numpy as np

from . import form
from . import grading_evidence
from . import ml_features
from . import ml_replay
from . import model
from . import replay_origin
from . import scoring_line

# Synthetic compact canonical box line: 20 points, 2 OREB + 8 DREB = 10 REB,
# 2 3PM on 5 3PA, 1 turnover, one double-double.
CANONICAL_LINE = {
    "pts": 20, "fgm": 8, "fga": 16, "fg3m": 2, "fg3a": 5,
    "ftm": 2, "fta": 2, "oreb": 2, "dreb": 8, "ast": 3,
    "stl": 1, "blk": 0, "tov": 1, "pf": 2, "tf": 0, "ff": 0,
}

# Synthetic milestone/bonus line: 52 points, 21 rebounds, 16 assists.
BONUS_LINE = {
    "pts": 52, "fgm": 17, "fga": 30, "fg3m": 6, "fg3a": 14,
    "ftm": 12, "fta": 14, "oreb": 5, "dreb": 16, "ast": 16,
    "stl": 3, "blk": 2, "tov": 2, "pf": 2, "tf": 0, "ff": 0,
}

# Synthetic posterior parameters for ``form._simulate_box_scores``.
SIM_ROLE_PROBS = np.asarray([0.2, 0.6, 0.2], dtype=float)
SIM_RATE_POST = {stat: (4.0, 100.0) for stat in form.RATE_STATS}
SIM_SHOT_POST = {"fg2": (20.0, 20.0), "fg3": (10.0, 30.0), "ft": (15.0, 5.0)}
SIM_HMM = {
    "mu": [0.0, 0.0, 0.0],
    "sigma": [0.2, 0.2, 0.2],
    "defaultCenter": math.log(28.0),
    "overtimeRate": 0.07,
}


def _box_fields(line):
    return {field: [int(line[field])] for field in model.COUNTS}


def _simulate(weights, *, n=64, seed=20261225):
    return form._simulate_box_scores(
        SIM_ROLE_PROBS, SIM_RATE_POST, SIM_SHOT_POST, 1.0, n, seed,
        weights, SIM_HMM)


class D39ReboundAliasTests(unittest.TestCase):
    def test_events_populates_supported_values_and_is_idempotent(self):
        line = dict(CANONICAL_LINE, min=34.5)
        original = copy.deepcopy(line)
        events = model.events(line)
        self.assertEqual(set(model.SUPPORTED) - set(events), set())
        self.assertEqual(events["reb"], 10)
        self.assertEqual(events["trb"], 10)
        self.assertEqual(events["fgmi"], 8)
        self.assertEqual(events["ftmi"], 0)
        self.assertEqual(events["dd"], 1)
        self.assertEqual(events["td"], 0)
        self.assertEqual(events["tpm"], 2)
        self.assertEqual(events["tpa"], 5)
        self.assertEqual(events["to"], 1)
        for bonus in model.BONUSES:
            self.assertEqual(events[bonus], 0, bonus)
        # Input mapping is not mutated and re-scoring is idempotent.
        self.assertEqual(line, original)
        self.assertNotIn("trb", line)
        self.assertEqual(model.events(events), events)

        # Stale derived/alias fields supplied by a caller are recomputed from
        # canonical counts instead of leaking through.
        stale = dict(
            line, reb=999, trb=999, fgmi=999, ftmi=999, dd=0, td=1,
            tpm=9, tpa=9, to=9, bonus_pt_40p=1, bonus_reb_20p=1)
        recomputed = model.events(stale)
        for field in ("reb", "trb", "fgmi", "ftmi", "dd", "td", "tpm",
                      "tpa", "to", "bonus_pt_40p", "bonus_reb_20p"):
            self.assertEqual(recomputed[field], events[field], field)
        self.assertEqual(model.events(recomputed), recomputed)

    def test_all_aliases_individually_and_mixed_with_canonical_weights(self):
        line = CANONICAL_LINE
        expected = (
            ("trb", "reb", 10.0),
            ("tpm", "fg3m", 2.0),
            ("tpa", "fg3a", 5.0),
            ("to", "tov", 1.0),
        )
        for alias, canonical, value in expected:
            with self.subTest(alias=alias):
                self.assertEqual(model.score(line, {alias: 1.0}), value)
                self.assertEqual(model.score(line, {alias: 1.0}),
                                 model.score(line, {canonical: 1.0}))

        mixed = {
            "pts": 0.5, "trb": 1.2, "tpm": 0.5, "tpa": -0.2,
            "to": -1.0, "ast": 1.5, "reb": 0.25,
        }
        canonical_mixed = {
            "pts": 0.5, "reb": 1.45, "fg3m": 0.5, "fg3a": -0.2,
            "tov": -1.0, "ast": 1.5,
        }
        mixed_before = copy.deepcopy(mixed)
        self.assertEqual(model.score(line, mixed), 28.0)
        self.assertEqual(model.score(line, mixed),
                         model.score(line, canonical_mixed))
        self.assertEqual(mixed, mixed_before)

    def test_trb_zero_rebounds_and_zero_weights(self):
        zero = dict(CANONICAL_LINE, oreb=0, dreb=0)
        events = model.events(zero)
        self.assertEqual(events["reb"], 0)
        self.assertEqual(events["trb"], 0)
        self.assertTrue(events["trb"] == events["reb"] == 0)
        self.assertEqual(model.score(zero, {"trb": 2.0}), 0.0)
        self.assertEqual(model.score(zero, {"reb": 2.0}), 0.0)
        self.assertEqual(model.score(zero, {"trb": 2.0, "reb": 3.0}), 0.0)
        self.assertEqual(model.score(CANONICAL_LINE, {}), 0.0)
        self.assertEqual(model.score(CANONICAL_LINE, {"trb": 0.0}), 0.0)

    def test_trb_with_bonuses_and_milestones(self):
        line = BONUS_LINE
        weights_trb = {
            "trb": 1.0, "bonus_reb_20p": 2.0, "bonus_pt_40p": 1.5,
            "bonus_pt_50p": 2.5, "bonus_ast_15p": 1.0, "dd": 1.25,
            "td": 2.5,
        }
        weights_reb = dict(weights_trb)
        weights_reb["reb"] = weights_reb.pop("trb")
        before = copy.deepcopy(weights_trb)
        self.assertEqual(model.score(line, weights_trb), 31.75)
        self.assertEqual(model.score(line, weights_reb), 31.75)
        self.assertEqual(weights_trb, before)
        additive = {**weights_trb, "reb": 1.0}
        self.assertEqual(model.score(line, additive), 52.75)

        # Exact 20-rebound threshold and one below it.
        at_threshold = dict(BONUS_LINE, oreb=5, dreb=15)
        below_threshold = dict(BONUS_LINE, oreb=4, dreb=15)
        self.assertEqual(model.events(at_threshold)["trb"], 20)
        self.assertEqual(model.events(at_threshold)["bonus_reb_20p"], 1)
        self.assertEqual(model.events(below_threshold)["trb"], 19)
        self.assertEqual(model.events(below_threshold)["bonus_reb_20p"], 0)
        self.assertEqual(model.score(
            at_threshold, {"trb": 1.0, "bonus_reb_20p": 10.0}), 30.0)
        self.assertEqual(model.score(
            below_threshold, {"trb": 1.0, "bonus_reb_20p": 10.0}), 19.0)

    def test_reb_and_trb_weights_are_additive_without_mutation(self):
        line = CANONICAL_LINE
        weights = {"reb": 1.25, "trb": 0.75}
        before = copy.deepcopy(weights)
        self.assertEqual(model.score(line, weights), 20.0)
        self.assertEqual(model.score(line, {"reb": 2.0}), 20.0)
        self.assertEqual(weights, before)

        fractional = {"reb": 0.505, "trb": 0.5}
        fractional_before = copy.deepcopy(fractional)
        self.assertEqual(model.score(line, fractional), 10.05)
        self.assertEqual(scoring_line.score_scoring_line(line, fractional), 10.05)
        self.assertEqual(fractional, fractional_before)

    def test_form_simulate_box_scores_alias_and_fast_path_parity(self):
        weights_reb = {"reb": 1.0}
        weights_trb = {"trb": 1.0}
        weights_both = {"reb": 1.0, "trb": 1.0}
        before = (copy.deepcopy(weights_trb), copy.deepcopy(weights_both))
        minutes_reb, fpts_reb = _simulate(weights_reb)
        minutes_trb, fpts_trb = _simulate(weights_trb)
        minutes_both, fpts_both = _simulate(weights_both)
        self.assertEqual(len(minutes_reb), 64)
        self.assertTrue(np.any(fpts_reb > 0))
        np.testing.assert_array_equal(minutes_reb, minutes_trb)
        np.testing.assert_array_equal(minutes_reb, minutes_both)
        np.testing.assert_array_equal(fpts_reb, fpts_trb)
        np.testing.assert_array_equal(fpts_both, fpts_reb * 2.0)
        self.assertEqual(weights_trb, before[0])
        self.assertEqual(weights_both, before[1])

        # All aliases in the simulated fast-path dictionary match canonical
        # names, in a cent-valued rule set.
        mixed_alias = {
            "pts": 0.5, "trb": 1.2, "tpm": 0.5, "tpa": 0.1,
            "to": -1.0, "ast": 1.5,
        }
        mixed_canonical = {
            "pts": 0.5, "reb": 1.2, "fg3m": 0.5, "fg3a": 0.1,
            "tov": -1.0, "ast": 1.5,
        }
        _, fpts_alias = _simulate(mixed_alias)
        _, fpts_canonical = _simulate(mixed_canonical)
        np.testing.assert_array_equal(fpts_alias, fpts_canonical)

        # Non-cent weights take the per-line fallback and must still agree
        # exactly between reb and trb.
        _, fpts_nc_reb = _simulate({"reb": 1.005})
        _, fpts_nc_trb = _simulate({"trb": 1.005})
        np.testing.assert_array_equal(fpts_nc_reb, fpts_nc_trb)
        self.assertGreater(float(fpts_nc_trb.max()), 0.0)

    def test_form_score_box_arrays_fast_path_preserves_alias_semantics(self):
        values = {field: np.asarray([CANONICAL_LINE[field]], dtype=np.int64)
                  for field in model.COUNTS}
        values["reb"] = values["oreb"] + values["dreb"]
        for alias, target in model.ALIASES.items():
            values[alias] = values[target]
        minutes = np.asarray([34.5], dtype=float)
        self.assertEqual(float(form._score_box_arrays(
            values, minutes, {"trb": 1.0})[0]), 10.0)
        self.assertEqual(float(form._score_box_arrays(
            values, minutes, {"reb": 1.0, "trb": 1.0})[0]), 20.0)
        self.assertEqual(float(form._score_box_arrays(
            values, minutes, {"trb": 1.005})[0]), 10.05)

    def test_reb_only_compact_input_rejected_and_validation_unchanged(self):
        base = CANONICAL_LINE
        for field in ("reb", "trb"):
            only = {key: value for key, value in base.items()
                    if key not in ("oreb", "dreb")}
            only[field] = 10
            with self.assertRaises(ValueError) as context:
                model.events(only)
            self.assertIn("oreb", str(context.exception))
            self.assertIn("dreb", str(context.exception))
            with self.assertRaises(ValueError):
                model.score(only, {field: 1.0})
            with self.assertRaises(scoring_line.ScoringLineError) as error:
                scoring_line.validate_scoring_line(only)
            self.assertEqual(error.exception.code,
                             "missing_required_scoring_fields")
            with self.assertRaises(scoring_line.ScoringLineError) as error:
                scoring_line.validate_scoring_line(
                    only, require_complete=False)
            self.assertEqual(error.exception.code,
                             "derived_field_dependency_missing")

        partial = {key: value for key, value in base.items() if key != "dreb"}
        with self.assertRaises(ValueError):
            model.events(partial)

        # Existing canonical/derived/alias validation and conflicts unchanged.
        self.assertEqual(scoring_line.validate_scoring_line(base), base)
        derived = dict(base, reb=10, trb=10, fgmi=8, ftmi=0, dd=1, td=0,
                       tpm=2, tpa=5, to=1, bonus_pt_40p=0, bonus_pt_50p=0,
                       bonus_ast_15p=0, bonus_reb_20p=0)
        self.assertEqual(scoring_line.validate_scoring_line(derived), base)
        for field in ("reb", "trb"):
            with self.assertRaises(scoring_line.ScoringLineError) as error:
                scoring_line.validate_scoring_line(dict(base, **{field: 9}))
            self.assertEqual(error.exception.code, "rebound_identity_failed")
        with self.assertRaises(scoring_line.ScoringLineError) as error:
            scoring_line.validate_scoring_line(dict(base, reb=10, trb=9))
        self.assertEqual(error.exception.code, "conflicting_alias_values")

    def test_scoring_line_scoring_rounding_and_version_digests_unchanged(self):
        base = CANONICAL_LINE
        self.assertEqual(scoring_line.score_scoring_line(base, {"trb": 1.0}),
                         10.0)
        self.assertEqual(scoring_line.score_scoring_line(base, {"reb": 1.0}),
                         10.0)
        self.assertEqual(scoring_line.score_scoring_line(
            base, {"reb": 1.0, "trb": 1.0}), 20.0)
        # Existing non-cent half-up rounding is unchanged.
        self.assertEqual(model.score(base, {"pts": 0.3333}), 6.67)
        self.assertEqual(model.score(base, {"tov": -0.335}), -0.34)
        self.assertEqual(model.score(base, {"reb": 1.005}), 10.05)
        self.assertEqual(scoring_line.score_scoring_line(
            base, {"trb": 1.005}), 10.05)

        draws = _box_fields(base)
        self.assertEqual(
            scoring_line.score_box_arrays(draws, {"trb": 1.0}).tolist(),
            [10.0])
        self.assertEqual(
            scoring_line.score_box_arrays(draws, {"reb": 1.0}).tolist(),
            [10.0])
        self.assertEqual(
            scoring_line.score_box_arrays(draws, {"trb": 1.005}).tolist(),
            [10.05])
        self.assertEqual(
            scoring_line.score_box_arrays(
                draws, {"reb": 1.0, "trb": 1.0}).tolist(),
            [20.0])

        # scoring_version hashes remain pure weight digests from the baseline.
        self.assertEqual(model.scoring_version({"reb": 1.0}),
                         "dd54ee65f03359a3")
        self.assertEqual(model.scoring_version({"trb": 1.0}),
                         "02f4084c45ce70cc")
        self.assertEqual(
            model.scoring_version({"pts": 0.5, "reb": 1.2, "ast": 1.0}),
            "8722bcc85f2c23a7")
        self.assertEqual(
            model.scoring_version({"pts": 0.5, "trb": 1.2, "ast": 1.0}),
            "97bcdf81b4230280")
        self.assertEqual(model.scoring_version({"reb": 1.0, "trb": 1.0}),
                         "5cf55ce720b6f4cc")

    def test_saved_line_scored_under_reb_and_trb_versions_and_consumers(self):
        record = {
            "date": "2026-12-01", "game": "g1", "player": "p1",
            "team": "DEN", "opponent": "LAL", "min": 34.5,
            "status": "played", "disciplineVerified": True,
            **CANONICAL_LINE,
        }
        reb_weights = {"reb": 1.0}
        trb_weights = {"trb": 1.0}

        # Scorecard/grading evidence consumer.
        reb_result = grading_evidence.classify(
            record, scoring_weights=reb_weights, source="appearance")
        trb_result = grading_evidence.classify(
            record, scoring_weights=trb_weights, source="appearance")
        for result in (reb_result, trb_result):
            self.assertEqual(result["resultState"], "verified_played")
            self.assertEqual(result["scoring"]["status"], "verified_complete")
            self.assertEqual(result["scoring"]["authoritativeFpts"], 10.0)
            self.assertEqual(result["scoring"]["computedFpts"], 10.0)
        self.assertEqual(
            reb_result["scoring"]["config"]["scoringVersion"],
            model.scoring_version(reb_weights))
        self.assertEqual(
            trb_result["scoring"]["config"]["scoringVersion"],
            model.scoring_version(trb_weights))

        # Saved ML outcome record round-tripped through JSON (replay/ML consumer).
        outcome = ml_features.build_outcome_record(record, season="2026")
        saved = json.loads(json.dumps(outcome))
        self.assertEqual(ml_features.score_outcome(saved, reb_weights), 10.0)
        self.assertEqual(ml_features.score_outcome(saved, trb_weights), 10.0)
        self.assertEqual(
            ml_features.score_outcome(saved, {"reb": 1.005}),
            ml_features.score_outcome(saved, {"trb": 1.005}))

        # Replay complete-line rescoring consumer.
        draws = _box_fields(CANONICAL_LINE)
        for left, right, expected in (
                ({"reb": 1.0}, {"trb": 1.0}, 10.0),
                ({"reb": 1.005}, {"trb": 1.005}, 10.05)):
            left_scores = replay_origin.rescore_complete_lines(
                draws, [34.5], left)
            right_scores = replay_origin.rescore_complete_lines(
                draws, [34.5], right)
            self.assertEqual(left_scores, [expected])
            self.assertEqual(right_scores, [expected])

        # Replay component-alias canonicalization remains intact.
        components = ml_replay.component_probability_metrics(
            {"fg3m": [0, 1, 2], "reb": [5, 10, 15]},
            {"tpm": 2, "trb": 15})
        self.assertAlmostEqual(components["fg3m"]["p1Plus"], 2.0 / 3.0)
        self.assertAlmostEqual(components["fg3m"]["p2Plus"], 1.0 / 3.0)
        self.assertNotIn("reb", components)

    def test_public_model_forecast_matches_reb_and_trb_versions(self):
        rows = []
        for index in range(12):
            rows.append({
                "game": f"g{index}",
                "date": (date(2026, 1, 1) + timedelta(days=index * 2)).isoformat(),
                "player": "p1", "team": "DEN", "opponent": "LAL",
                "min": 30.0, "status": "played", "starter": True,
                **CANONICAL_LINE,
            })
        profile = model.make_profile(rows, "DEN", date(2026, 2, 3))
        self.assertIsNotNone(profile)
        player = {"id": "p1", "team": "DEN"}
        game = {
            "id": "g90", "week": 10, "date": "2026-02-03", "home": "DEN",
            "away": "LAL", "tipoff": "2026-02-04T02:00:00Z",
        }

        def run(weights):
            return model.forecast(
                player, game, rows, weights, None, n=40, profile=profile)

        reb_result = run({"reb": 1.0})
        trb_result = run({"trb": 1.0})
        both_result = run({"reb": 1.0, "trb": 1.0})
        self.assertEqual(reb_result["projectedFpts"],
                         trb_result["projectedFpts"])
        self.assertEqual(
            both_result["projectedFpts"],
            {key: value * 2.0
             for key, value in trb_result["projectedFpts"].items()})
        self.assertEqual(
            run({"pts": 0.5, "trb": 1.2})["projectedFpts"],
            run({"pts": 0.5, "reb": 1.2})["projectedFpts"])


if __name__ == "__main__":
    unittest.main()
