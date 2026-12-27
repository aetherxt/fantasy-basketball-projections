"""Acceptance tests for A03a released calibrated score-line export.

Synthetic fixtures only.  Covers opt-in parity, calibrated draw order/ties,
A16a canonical validation and exact rescore under primary/alternate/minute
configurations, discipline/count evidence, structured/empirical mixtures,
standalone stats arm separation, applied/available context flags, Out/Doubtful
and unavailable branches, closing/role/matchup contexts, and the production
replay/comparator/JSON integration paths.
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import calibration, closing, model, replay_origin as replay
from . import scoring_line as sl
from . import service
from .model import VERSION, scoring_version
from .service import _save_appearances, _save_team_games, connect, pack, unpack


PRIMARY_WEIGHTS = {
    "ast": 0.75, "blk": 1.5, "bonus_ast_15p": 3.0, "bonus_pt_40p": 2.5,
    "bonus_pt_50p": 5.0, "bonus_reb_20p": 3.0, "dd": 1.25, "dreb": 0.5,
    "ff": -1.0, "fga": 0.15, "fgmi": -0.2, "oreb": 0.7, "pts": 0.5,
    "reb": 0.0, "stl": 1.5, "td": 2.5, "tf": -0.5, "to": -0.5, "tpm": 0.4,
}
ALTERNATE_WEIGHTS = {
    "ast": 1.2, "blk": 2.0, "dreb": 1.0, "fg3m": 0.5, "oreb": 0.2,
    "pts": 1.0, "reb": 1.2, "stl": 2.0, "to": -1.0,
}
MINUTE_WEIGHTS = {
    "ast": 0.5, "blk": 1.0, "bonus_ast_15p": 2.0, "bonus_pt_40p": 2.0,
    "bonus_reb_20p": 2.0, "dd": 1.0, "ff": 0.0, "fg3m": 0.5, "min": 1.0,
    "pts": 1.0, "reb": 1.2, "stl": 1.0, "td": 1.5, "tf": -0.5, "to": -1.0,
}
ALL_CONFIGS = {
    "primary": PRIMARY_WEIGHTS,
    "alternate": ALTERNATE_WEIGHTS,
    "minute": MINUTE_WEIGHTS,
}


def make_row(day, *, game=None, player="a03a-p1", team="DEN",
             opponent="LAL", minutes=30.0, starter=True, fga=16, fgm=7,
             fg3a=5, fg3m=2, fta=4, ftm=3, oreb=1, dreb=5, ast=4, stl=1,
             blk=0, tov=2, pf=2, tf=0, ff=0, quarter=True,
             discipline=True, extra=None):
    row = {
        "game": game or f"g-{player}-{day}", "date": day, "player": player,
        "team": team, "opponent": opponent, "min": minutes,
        "starter": starter, "status": "played", "fga": fga, "fgm": fgm,
        "fg3a": fg3a, "fg3m": fg3m, "fta": fta, "ftm": ftm, "oreb": oreb,
        "dreb": dreb, "ast": ast, "stl": stl, "blk": blk, "tov": tov,
        "pf": pf, "tf": tf, "ff": ff,
        "pts": 2 * (fgm - fg3m) + 3 * fg3m + ftm,
    }
    if discipline is not None:
        row["disciplineVerified"] = discipline
    if quarter:
        cells = [{"seconds": minutes * 60 / 4, "attempts": [0, 0, 0],
                  "makes": [0, 0, 0]} for _ in range(4)]
        cells.append({"seconds": 0.0, "attempts": [0, 0, 0],
                      "makes": [0, 0, 0]})
        row["quarter"] = cells
        cells[3]["attempts"] = [fga - fg3a, fg3a, fta]
        cells[3]["makes"] = [fgm - fg3m, fg3m, ftm]
        row["periodCounts"] = {
            stat: [0, int(row[stat]) // 2,
                   int(row[stat]) - int(row[stat]) // 2, 0, 0]
            for stat in model.PERIOD_COUNTS
        }
    if extra:
        row.update(extra)
    return row


def model_rows(n=16, *, player="a03a-p1", team="DEN", opponent="LAL",
               **row_overrides):
    rows = []
    for offset in range(n):
        day = (date(2026, 11, 1) + timedelta(days=offset * 2)).isoformat()
        rows.append(make_row(day, player=player, team=team,
                             opponent=opponent, **row_overrides))
    return rows


def uniform_calibration(*, cdf=None, historical_weight=0.0, count_stats=(),
                        box_stats=(), matchup_enabled=False,
                        model_version=VERSION):
    return {
        "cdf": cdf, "historicalWeight": float(historical_weight),
        "countStats": list(count_stats),
        "boxScoreCountStats": list(box_stats),
        "matchupEnabled": bool(matchup_enabled),
        "modelVersion": model_version,
    }


def game_obj(day="2026-12-10", game_id="a03a-g1", player_team="DEN",
             opponent="LAL"):
    home, away = (player_team, opponent) if player_team <= opponent else (opponent, player_team)
    return {"id": game_id, "gameId": game_id, "week": 8, "date": day,
            "home": home, "away": away, "tipoff": f"{day}T19:00:00+00:00"}


def canonical_sha(value):
    return replay.canonical_json_sha256(value)


def counts_of(line):
    return {field: int(line[field]) for field in model.COUNTS}


def line_with_min(line):
    return {**counts_of(line), "min": float(line["min"])}


class ModelExportContractTest(unittest.TestCase):
    def setUp(self):
        self.rows = model_rows()
        self.weights = dict(PRIMARY_WEIGHTS)
        self.profile = model.make_profile(self.rows, "DEN", date(2026, 12, 10))
        self.game = game_obj()
        self.player = {"id": "a03a-p1", "team": "DEN",
                       "nbaTeamId": "1610612743"}
        self.injury = {"status": "unknown"}
        self.calibration = uniform_calibration(
            cdf=[i / 20.0 for i in range(21)])

    def forecast(self, *, research=False, rows=None, profile=None,
                 weights=None, calibration=None, injury=None, n=16,
                 seed=4242, **kwargs):
        return model.forecast(
            self.player, kwargs.pop("game", self.game),
            self.rows if rows is None else rows,
            self.weights if weights is None else weights,
            self.injury if injury is None else injury,
            n=n,
            profile=self.profile if profile is None else profile,
            calibration=self.calibration if calibration is None else calibration,
            seed=seed, research_export=research, **kwargs)

    def test_opt_in_parity_no_extra_rng_and_schema(self):
        normal = self.forecast(research=False)
        researched = self.forecast(research=True)
        self.assertNotIn("_research", normal)
        self.assertIn("_research", researched)
        self.assertEqual(set(researched) - {"_research"}, set(normal))
        without = {key: value for key, value in researched.items()
                   if key != "_research"}
        self.assertEqual(canonical_sha(normal), canonical_sha(without))
        self.assertEqual(normal["_draws"], researched["_draws"])
        self.assertEqual(normal["_minutesDraws"], researched["_minutesDraws"])
        for key in ("projectedFpts", "minutesIfPlays", "statsIfPlays",
                    "thresholdStats", "rareEventOddsIfPlays",
                    "calibrationStatus", "reasonCodes", "availability",
                    "sample", "closingScenarios", "jointSimulator",
                    "matchup", "roleModel"):
            self.assertEqual(normal.get(key), researched.get(key))

        research = researched["_research"]
        self.assertEqual(research["contractVersion"], "released-score-lines-1")
        self.assertEqual(research["exportSchemaVersion"],
                         "a03a-released-score-export-2")
        self.assertEqual(research["exportSchemaRevision"], 2)
        self.assertEqual(research["canonicalScoringLineContractVersion"],
                         "canonical-scoring-line-1")
        self.assertEqual(research["forecastBasis"], "assumes_playing")
        self.assertEqual(research["drawCount"], 16)
        self.assertEqual(research["seed"], 4242)
        self.assertEqual(research["modelVersion"], VERSION)
        self.assertEqual(research["scoringVersion"],
                         scoring_version(self.weights))
        self.assertEqual(research["scoringWeights"], self.weights)
        self.assertEqual(
            research["scoringWeightsSha256"],
            hashlib.sha256(json.dumps(
                self.weights, sort_keys=True, separators=(",", ":")
            ).encode()).hexdigest())
        self.assertEqual(research["columns"], list(model.COUNTS))
        self.assertEqual(research["scoreDraws"], researched["_draws"])
        self.assertEqual(research["minutes"], researched["_minutesDraws"])
        self.assertEqual(len(research["lines"]), 16)
        self.assertEqual(len(research["minutes"]), 16)
        self.assertEqual(len(research["scenarioIds"]), 16)
        self.assertEqual(len(set(research["scenarioIds"])), 16)
        self.assertTrue(all(
            item.startswith("a03a-p1|a03a-g1|2026-12-10|4242::draw::")
            for item in research["scenarioIds"]))
        for line in research["lines"]:
            self.assertEqual(set(line), set(model.COUNTS) | {"min"})
            self.assertTrue(all(isinstance(line[field], int)
                                for field in model.COUNTS))
        validation = research["lineValidation"]
        self.assertTrue(validation["available"])
        self.assertTrue(validation["valid"])
        self.assertEqual(validation["status"], "valid")
        self.assertEqual(validation["invalidDrawCount"], 0)
        self.assertEqual(validation["validDrawCount"], 16)
        self.assertEqual(validation["wholeLineRescoreMaxAbsDiff"], 0.0)
        self.assertTrue(validation["wholeLineRescoreExact"])
        self.assertEqual(validation["errors"], [])
        self.assertEqual(validation["perDrawErrors"], [])
        self.assertEqual(validation["validatorContractVersion"],
                         "canonical-scoring-line-1")
        self.assertTrue(research["lineEvidenceComplete"])
        self.assertEqual(research["lineEvidenceStatus"], "complete")
        self.assertFalse(research["externalZeroOverride"])
        self.assertIsNone(research["statusOverride"])
        self.assertIsNone(research["unavailableReason"])
        self.assertEqual(research["calibration"]["status"],
                         "held_out_rank_adjustment")
        self.assertIsNotNone(research["calibration"]["version"])
        self.assertTrue(research["calibration"]["applied"])
        self.assertTrue(research["flags"]["calibrationApplied"])
        self.assertTrue(research["flags"]["canonicalValidationApplied"])
        self.assertTrue(research["flags"]["canonicalValidationValid"])
        self.assertEqual(research["flags"]["exportSchemaVersion"],
                         "a03a-released-score-export-2")

        repeated = self.forecast(research=True)
        self.assertEqual(canonical_sha(researched["_research"]),
                         canonical_sha(repeated["_research"]))
        explicit = model.forecast(
            self.player, self.game, self.rows, self.weights, self.injury,
            n=16, profile=self.profile, calibration=self.calibration,
            seed=4242, research_export={"caseId": "case-explicit"})
        self.assertTrue(all(
            item.startswith("case-explicit::draw::")
            for item in explicit["_research"]["scenarioIds"]))

    def test_normal_forecast_uses_canonical_donor_validation_without_ml(self):
        code = """
import sys
from datetime import date, timedelta
from fantasy_projections import model
rows = []
for offset in range(16):
    day = (date(2026, 11, 1) + timedelta(days=offset * 2)).isoformat()
    row = {"game": "g" + str(offset), "date": day, "player": "p1",
           "team": "DEN", "opponent": "LAL", "min": 30.0, "starter": True,
           "status": "played", "fga": 16, "fgm": 7, "fg3a": 5, "fg3m": 2,
           "fta": 4, "ftm": 3, "oreb": 1, "dreb": 5, "ast": 4, "stl": 1,
           "blk": 0, "tov": 2, "pf": 2, "tf": 0, "ff": 0, "pts": 19,
           "disciplineVerified": True}
    rows.append(row)
weights = {"pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0,
           "to": -1.0, "tpm": 0.5, "oreb": 0.2, "dreb": 0.8}
game = {"id": "g1", "week": 8, "date": "2026-12-10", "home": "DEN",
        "away": "LAL"}
player = {"id": "p1", "team": "DEN"}
normal = model.forecast(player, game, rows, weights, {"status": "unknown"},
                        n=8, seed=7)
assert "_research" not in normal
# C18 validates donors through the canonical scoring-line contract on the
# ordinary forecast path; experimental ML modules stay lazy.
assert "fantasy_projections.scoring_line" in sys.modules
blocked = [name for name in ("ml_replay", "ml_features", "ml_forest")
           if "fantasy_projections." + name in sys.modules]
assert not blocked, blocked
researched = model.forecast(player, game, rows, weights,
                            {"status": "unknown"}, n=8, seed=7,
                            research_export=True)
assert researched["_research"]["lineValidation"]["valid"]
print("LAZY_ML_IMPORT_OK")
"""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("LAZY_ML_IMPORT_OK", proc.stdout)

    def test_calibration_resampling_ties_preserve_lines_minutes_and_rescore(self):
        rows = model_rows()
        for index, row in enumerate(rows):
            row.update(min=30.0 + index * 0.1, pts=20, fgm=8, fga=16,
                       fg3m=1, fg3a=4, ftm=3, fta=4)
        profile = model.make_profile(rows, "DEN", date(2026, 12, 10))
        cdf = [0.0] + [0.2] * 19 + [1.0]
        calibration_value = uniform_calibration(
            cdf=cdf, historical_weight=1.0)
        seed = 4242
        n = 16
        rng = np.random.default_rng(seed)
        picks = rng.choice(len(profile["rows"]), n,
                           p=profile["weights"])
        raw = [profile["rows"][int(index)] for index in picks]
        raw_scores = [model.score(line, self.weights) for line in raw]
        expected_indices = calibration.weighted_draws(raw_scores, cdf)
        self.assertLess(len(set(int(item) for item in expected_indices)), n)
        expected_indices = np.random.default_rng(seed + 1).permutation(
            expected_indices)
        expected_lines = [raw[int(index)] for index in expected_indices]
        researched = model.forecast(
            self.player, self.game, rows, self.weights, self.injury, n=n,
            profile=profile, calibration=calibration_value, seed=seed,
            research_export=True)
        research = researched["_research"]
        self.assertTrue(research["calibration"]["applied"])
        self.assertEqual(research["calibration"]["indices"],
                         [int(item) for item in expected_indices])
        self.assertEqual(research["scoreDraws"], researched["_draws"])
        self.assertEqual(len(set(research["scoreDraws"])), 1)
        self.assertEqual(
            [float(item["min"]) for item in expected_lines],
            research["minutes"])
        for exported, source in zip(research["lines"], expected_lines):
            self.assertEqual(exported, {
                **{field: int(source[field]) for field in model.COUNTS},
                "min": float(source["min"]),
            })
        for line, score in zip(research["lines"], research["scoreDraws"]):
            canonical = sl.validate_scoring_line(counts_of(line))
            self.assertEqual(
                sl.score_scoring_line(canonical, self.weights,
                                      minutes=line["min"]),
                score)
        fields = {field: [line[field] for line in research["lines"]]
                  for field in model.COUNTS}
        self.assertEqual(
            list(sl.score_box_arrays(fields, self.weights,
                                     minutes=research["minutes"])),
            research["scoreDraws"])
        self.assertTrue(research["lineValidation"]["wholeLineRescoreExact"])

    def test_exact_rescore_alternate_negative_bonus_fractional_ties(self):
        td = make_row(
            "2026-11-01", minutes=38.25, fga=28, fgm=14, fg3a=12, fg3m=5,
            fta=8, ftm=7, oreb=1, dreb=9, ast=10, stl=2, blk=1, tov=3, pf=2,
            quarter=False)
        negative = make_row(
            "2026-11-03", minutes=9.75, fga=5, fgm=0, fg3a=4, fg3m=0,
            fta=0, ftm=0, oreb=0, dreb=0, ast=0, stl=0, blk=0, tov=0, pf=0,
            tf=4, ff=4, quarter=False)
        tie = make_row(
            "2026-11-05", minutes=38.25, fga=28, fgm=14, fg3a=12, fg3m=5,
            fta=8, ftm=7, oreb=1, dreb=9, ast=10, stl=2, blk=1, tov=3, pf=2,
            quarter=False)
        normal = make_row("2026-11-07", minutes=21.5, quarter=False)
        rows = [td, negative, tie, normal]
        profile = model.make_profile(rows, "DEN", date(2026, 12, 10))
        profile = dict(profile)
        profile["rows"] = rows
        profile["weights"] = np.array([0.2, 0.2, 0.2, 0.4])
        calibration_value = uniform_calibration(historical_weight=1.0)
        for seed in range(1, 100):
            result = model.forecast(
                self.player, self.game, rows, self.weights, self.injury,
                n=32, profile=profile, calibration=calibration_value,
                seed=seed, research_export=True)
            research = result["_research"]
            pts_values = {line["pts"] for line in research["lines"]}
            has_negative = any(score < 0 for score in research["scoreDraws"])
            has_td = 40 in pts_values
            has_tie = len(research["lines"]) > len({
                tuple(sorted(line.items())) for line in research["lines"]})
            if has_negative and has_td and has_tie:
                break
        else:
            self.fail("could not sample rich line fixture")
        self.assertTrue(research["lineValidation"]["valid"])
        rescored = {}
        for label, weights in ALL_CONFIGS.items():
            expected = []
            for line in research["lines"]:
                canonical = sl.validate_scoring_line(counts_of(line))
                expected.append(sl.score_scoring_line(
                    canonical, weights, minutes=line["min"]))
            fields = {field: [line[field] for line in research["lines"]]
                      for field in model.COUNTS}
            self.assertEqual(
                list(sl.score_box_arrays(fields, weights,
                                         minutes=research["minutes"])),
                expected)
            rescored[label] = expected
        self.assertEqual(rescored["primary"], research["scoreDraws"])
        self.assertLess(min(rescored["primary"]), 0.0)
        self.assertEqual(rescored["primary"][0],
                         sl.score_scoring_line(
                             counts_of(research["lines"][0]), self.weights,
                             minutes=research["lines"][0]["min"]))
        # Alternate weights change scores; minute weights depend on minutes.
        self.assertNotEqual(rescored["alternate"], rescored["primary"])
        minute_index = next(
            index for index, line in enumerate(research["lines"])
            if rescored["minute"][index] != sl.score_scoring_line(
                counts_of(line),
                {key: value for key, value in MINUTE_WEIGHTS.items()
                 if key != "min"},
                minutes=line["min"]))
        self.assertIsNotNone(minute_index)
        # Bonuses and negative discipline terms are active in primary rescore.
        without_bonuses = {
            key: value for key, value in self.weights.items()
            if key not in {"bonus_pt_40p", "bonus_pt_50p",
                           "bonus_ast_15p", "bonus_reb_20p", "dd", "td"}}
        self.assertNotEqual(
            rescored["primary"],
            [sl.score_scoring_line(counts_of(line), without_bonuses,
                                   minutes=line["min"])
             for line in research["lines"]])
        # A03b provider rescoring agrees with canonical whole-line rescore.
        fields = {field: [line[field] for line in research["lines"]]
                  for field in model.COUNTS}
        for weights in ALL_CONFIGS.values():
            self.assertEqual(
                replay.rescore_complete_lines(
                    fields, research["minutes"], weights),
                [sl.score_scoring_line(counts_of(line), weights,
                                       minutes=line["min"])
                 for line in research["lines"]])

    def test_structured_empirical_mixture_and_standalone_stats_arm(self):
        rows = model_rows()
        profile = model.make_profile(rows, "DEN", date(2026, 12, 10))
        seed, n = 91, 24
        calibration_value = uniform_calibration(
            historical_weight=0.5, box_stats=("ast",))
        expected = model.samples(
            profile, seed, n, mode="ensemble", matchup=None,
            historical_weight=0.5, count_stats=(), closing_probability=None)
        researched = model.forecast(
            self.player, self.game, rows, self.weights, self.injury, n=n,
            profile=profile, calibration=calibration_value, seed=seed,
            research_export=True)
        research = researched["_research"]
        self.assertEqual(
            [line_with_min(line) for line in research["lines"]],
            [line_with_min(line) for line in expected])
        self.assertEqual(research["scoreDraws"], researched["_draws"])
        self.assertEqual(research["flags"]["statsArm"],
                         "standalone_quarter_arm")
        self.assertTrue(research["flags"]["statsArmDiffersFromScoreArm"])
        self.assertEqual(research["context"]["statsArm"],
                         "standalone_quarter_arm")
        self.assertTrue(research["lineValidation"]["valid"])
        # The separate box_lines arm is not substituted into exported lines.
        box_arm = model.samples(
            profile, seed, n, mode="quarter", matchup=None,
            historical_weight=0.0, count_stats=("ast",),
            closing_probability=None)
        self.assertNotEqual(
            [line["ast"] for line in research["lines"]],
            [line["ast"] for line in box_arm])

        # Main scored-arm count stats are used when both arms are requested.
        calibration_both = uniform_calibration(
            historical_weight=0.0, count_stats=("ast",),
            box_stats=("blk",))
        expected_scores = model.samples(
            profile, seed, n, mode="quarter", matchup=None,
            historical_weight=0.0, count_stats=("ast",),
            closing_probability=None)
        both = model.forecast(
            self.player, self.game, rows, self.weights, self.injury, n=n,
            profile=profile, calibration=calibration_both, seed=seed,
            research_export=True)["_research"]
        self.assertEqual(
            [line_with_min(line) for line in both["lines"]],
            [line_with_min(line) for line in expected_scores])
        self.assertEqual(both["flags"]["statsArm"],
                         "standalone_quarter_arm")
        self.assertTrue(both["lineValidation"]["valid"])

        joint_config = {"enabled": True, "mode": "joint",
                        "countStats": ["ast"]}
        joint = model.forecast(
            self.player, self.game, rows, self.weights, self.injury, n=16,
            profile=profile, calibration=uniform_calibration(), seed=seed,
            joint_config=joint_config, research_export=True)
        joint_research = joint["_research"]
        self.assertTrue(joint_research["flags"]["jointApplied"])
        self.assertEqual(joint_research["flags"]["statsArm"],
                         "shared_scored_draws")
        self.assertFalse(joint_research["flags"]["statsArmDiffersFromScoreArm"])
        self.assertTrue(joint_research["context"]["joint"]["applied"])
        self.assertEqual(joint_research["context"]["joint"]["mode"], "joint")
        self.assertTrue(joint_research["lineValidation"]["valid"])
        for line, score in zip(joint_research["lines"],
                               joint_research["scoreDraws"]):
            self.assertEqual(
                sl.score_scoring_line(counts_of(line), self.weights,
                                      minutes=line["min"]), score)

    def test_discipline_evidence_preserved_and_missing_never_fabricated(self):
        rows = model_rows()
        for index, row in enumerate(rows):
            row["boxSource"] = "test_box"
            row["disciplineMissingFields"] = []
            row["disciplineComplete"] = True
        profile = model.make_profile(rows, "DEN", date(2026, 12, 10))
        calibration_value = uniform_calibration(historical_weight=1.0)
        all_verified = model.forecast(
            self.player, self.game, rows, self.weights, self.injury, n=8,
            profile=profile, calibration=calibration_value, seed=11,
            research_export=True)["_research"]
        discipline = all_verified["discipline"]
        self.assertTrue(discipline["requiredByScoring"])
        self.assertTrue(discipline["allVerified"])
        self.assertEqual(discipline["status"], "verified")
        self.assertEqual(discipline["perDraw"], [True] * 8)
        self.assertEqual(discipline["evidencePerDraw"][0]["boxSource"],
                         "test_box")
        self.assertEqual(
            discipline["evidencePerDraw"][0]["disciplineMissingFields"], [])
        self.assertTrue(discipline["evidencePerDraw"][0]["disciplineComplete"])

        mixed_rows = [copy.deepcopy(row) for row in rows[:4]]
        mixed_rows[0]["disciplineVerified"] = True
        mixed_rows[1]["disciplineVerified"] = False
        mixed_rows[2].pop("disciplineVerified", None)
        mixed_rows[2].pop("boxSource", None)
        mixed_rows[2].pop("disciplineMissingFields", None)
        mixed_rows[2].pop("disciplineComplete", None)
        mixed_profile = dict(profile)
        mixed_profile["rows"] = mixed_rows
        mixed_profile["weights"] = np.ones(len(mixed_rows)) / len(mixed_rows)
        mixed = model.forecast(
            self.player, self.game, mixed_rows, self.weights, self.injury,
            n=128, profile=mixed_profile, calibration=calibration_value,
            seed=13, research_export=True)["_research"]
        values = mixed["discipline"]["perDraw"]
        self.assertEqual(len(values), 128)
        self.assertTrue(set(values) <= {True, False, None})
        self.assertEqual(mixed["discipline"]["verifiedCount"],
                         sum(value is True for value in values))
        self.assertEqual(mixed["discipline"]["unverifiedCount"],
                         sum(value is False for value in values))
        self.assertEqual(mixed["discipline"]["missingCount"],
                         sum(value is None for value in values))
        self.assertFalse(mixed["discipline"]["allVerified"])
        self.assertTrue(mixed["discipline"]["anyMissing"])
        self.assertTrue(all("disciplineVerified" in item
                            for item in mixed["discipline"]["evidencePerDraw"]))
        missing_evidence = [
            item for item in mixed["discipline"]["evidencePerDraw"]
            if item["disciplineVerified"] is None]
        self.assertTrue(missing_evidence)
        self.assertTrue(all(
            "boxSource" not in item for item in missing_evidence))

    def test_missing_counts_and_invalid_canonical_line_are_explicit(self):
        rows = model_rows()
        profile = model.make_profile(rows, "DEN", date(2026, 12, 10))
        for row in rows:
            row.pop("pf", None)
        profile = dict(profile)
        profile["rows"] = rows
        profile["weights"] = np.ones(len(rows)) / len(rows)
        calibration_value = uniform_calibration(historical_weight=1.0)
        missing = model.forecast(
            self.player, self.game, rows, self.weights, self.injury, n=8,
            profile=profile, calibration=calibration_value, seed=17,
            research_export=True)
        research = missing["_research"]
        self.assertTrue(all("pf" in item
                            for item in research["missingCountsPerDraw"]))
        self.assertFalse(research["lineEvidenceComplete"])
        self.assertEqual(research["lineEvidenceStatus"],
                         "missing_required_count_evidence")
        self.assertEqual(research["lineValidation"]["status"],
                         "missing_required_counts")
        self.assertFalse(research["lineValidation"]["valid"])
        self.assertIn("pf", research["lineValidation"]["missingCountFields"])
        self.assertIn("missing_required_scoring_fields",
                      {item["code"] for item in
                       research["lineValidation"]["errors"]})
        self.assertFalse(research["flags"]["canonicalValidationValid"])
        self.assertEqual(research["scoreDraws"], missing["_draws"])

        bad_line = make_row("2026-11-01", fgm=5, fga=5, fg3m=0, fg3a=4,
                            ftm=0, fta=0)
        bad_rows = [bad_line] + model_rows()[1:]
        bad_profile = dict(profile)
        bad_profile["rows"] = bad_rows
        bad_weights = np.zeros(len(bad_rows))
        bad_weights[0] = 1.0
        bad_profile["weights"] = bad_weights
        invalid = model.forecast(
            self.player, self.game, bad_rows, self.weights, self.injury, n=8,
            profile=bad_profile, calibration=calibration_value, seed=19,
            research_export=True)
        invalid_research = invalid["_research"]
        self.assertFalse(invalid_research["lineEvidenceComplete"])
        self.assertEqual(invalid_research["lineEvidenceStatus"],
                         "invalid_line_evidence")
        self.assertFalse(invalid_research["lineValidation"]["valid"])
        codes = {item["code"] for item in
                 invalid_research["lineValidation"]["errors"]}
        self.assertIn("two_point_makes_exceed_attempts", codes)
        self.assertEqual(invalid_research["lineValidation"]["invalidDrawCount"],
                         8)
        self.assertEqual(invalid_research["lines"][0]["pts"], 10)
        self.assertEqual(invalid_research["scoreDraws"], invalid["_draws"])
        self.assertFalse(invalid_research["flags"]["canonicalValidationValid"])

    def test_applied_and_available_context_role_matchup_closing_calibration(self):
        rows = model_rows()
        for offset, row in enumerate(rows):
            row["closing"] = {
                "version": closing.CLOSING_VERSION,
                "featureVersion": closing.CLOSING_FEATURE_VERSION,
                "reconciled": True, "close": offset % 2 == 0,
                "overtime": False,
                "minutes": 4.0 if offset % 2 == 0 else 1.0,
                "fga": 2 if offset % 2 == 0 else 0,
                "fta": 1 if offset % 2 == 0 else 0,
                "pts": 4 if offset % 2 == 0 else 0,
                "branch": "close" if offset % 2 == 0 else "lopsided",
            }
        role_context = {
            "version": "role-test-1", "hmmVersion": "role-hmm-4",
            "stateProbabilities": [0.6, 0.3, 0.1],
            "stateMu": [-0.1, 0.0, 0.1],
            "stateSigma": [0.2, 0.2, 0.2],
            "startProbability": 0.8, "startModel": "start-test-1",
            "expectedMinutes": 30.0, "predictiveMinutes": 29.5,
        }
        profile = model.make_profile(rows, "DEN", date(2026, 12, 10),
                                     role_context=role_context)
        self.assertTrue(profile.get("closingModel", {}).get("available"))
        matchup = {
            "attempts": 1.05, "freeThrows": 1.02, "rebounds": 1.03,
            "assists": 1.01, "steals": 1.0, "turnovers": 0.98,
            "estimatedPace": 100.0, "opponentDefensiveRating": 108.0,
            "opponentTurnoversPer100": 14.0, "opponentMissedFGPer100": 45.0,
            "sampleGames": 20, "through": "2026-12-09",
        }
        calibration_value = uniform_calibration(
            cdf=[i / 20.0 for i in range(21)], matchup_enabled=True)
        result = model.forecast(
            self.player, self.game, rows, self.weights, self.injury, n=16,
            profile=profile, calibration=calibration_value, matchup=matchup,
            closing_probability=0.55, seed=23, research_export=True)
        research = result["_research"]
        flags = research["flags"]
        self.assertTrue(flags["calibrationApplied"])
        self.assertTrue(flags["roleApplied"])
        self.assertTrue(flags["matchupApplied"])
        self.assertTrue(flags["closingApplied"])
        self.assertFalse(flags["jointApplied"])
        context = research["context"]
        self.assertEqual(context["calibration"]["source"], None)
        self.assertTrue(context["calibration"]["available"])
        self.assertTrue(context["calibration"]["applied"])
        self.assertEqual(context["role"]["version"], "role-test-1")
        self.assertEqual(context["role"]["hmmVersion"], "role-hmm-4")
        self.assertTrue(context["role"]["applied"])
        self.assertTrue(context["matchup"]["applied"])
        self.assertTrue(context["matchup"]["available"])
        self.assertEqual(context["matchup"]["through"], "2026-12-09")
        self.assertTrue(context["closing"]["applied"])
        self.assertEqual(context["closing"]["version"],
                         closing.CLOSING_VERSION)
        self.assertEqual(context["closing"]["reason"],
                         "CLOSING_SCENARIOS_APPLIED")
        self.assertEqual(context["closing"]["probabilityClose"], 0.55)
        self.assertTrue(research["lineValidation"]["valid"])

        # Closing model available but probability missing -> not applied.
        no_probability = model.forecast(
            self.player, self.game, rows, self.weights, self.injury, n=16,
            profile=profile, calibration=calibration_value, matchup=matchup,
            closing_probability=None, seed=23, research_export=True)["_research"]
        self.assertFalse(no_probability["flags"]["closingApplied"])
        self.assertTrue(no_probability["context"]["closing"]["available"])
        self.assertEqual(no_probability["context"]["closing"]["reason"],
                         "CLOSING_PROBABILITY_UNAVAILABLE")

        # Historical empirical-only blend keeps closing rows unchanged.
        empirical_only = model.forecast(
            self.player, self.game, rows, self.weights, self.injury, n=16,
            profile=profile,
            calibration=uniform_calibration(historical_weight=1.0),
            closing_probability=0.55, seed=23,
            research_export=True)["_research"]
        self.assertFalse(empirical_only["flags"]["closingApplied"])
        self.assertEqual(empirical_only["context"]["closing"]["reason"],
                         "CLOSING_EMPIRICAL_BLEND_ONLY")

        # Uncalibrated fallback is explicit, with no calibration version.
        uncalibrated = model.forecast(
            self.player, self.game, rows, self.weights, self.injury, n=16,
            profile=profile, calibration=None, seed=23,
            research_export=True)["_research"]
        self.assertEqual(uncalibrated["calibration"],
                         {"status": "preliminary", "version": None,
                          "applied": False, "indices": None})
        self.assertFalse(uncalibrated["flags"]["calibrationApplied"])
        self.assertFalse(uncalibrated["context"]["calibration"]["applied"])
        self.assertFalse(uncalibrated["context"]["calibration"]["available"])
        self.assertFalse(uncalibrated["context"]["calibration"]["configured"])

    def test_out_doubtful_unavailable_sparse_and_traded(self):
        for status in ("Out", "Doubtful"):
            zero = model.forecast(
                self.player, self.game, self.rows, self.weights,
                {"status": status}, n=16, profile=self.profile,
                calibration=self.calibration, seed=29,
                research_export=True)
            self.assertEqual(zero["forecastBasis"], "official_status_zero")
            research = zero["_research"]
            self.assertEqual(research["forecastBasis"],
                             "official_status_zero")
            self.assertEqual(research["drawCount"], 0)
            self.assertEqual(research["lines"], [])
            self.assertEqual(research["minutes"], [])
            self.assertEqual(research["scoreDraws"], [])
            self.assertEqual(research["scenarioIds"], [])
            self.assertTrue(research["externalZeroOverride"])
            self.assertEqual(research["statusOverride"], status.casefold())
            self.assertEqual(research["seed"], 29)
            self.assertEqual(research["modelVersion"], VERSION)
            self.assertEqual(research["scoringVersion"],
                             scoring_version(self.weights))
            self.assertEqual(research["lineValidation"]["status"],
                             "not_applicable")
            self.assertIsNone(research["lineValidation"]["valid"])
            self.assertFalse(research["lineEvidenceComplete"])
            self.assertEqual(research["lineEvidenceStatus"],
                             "not_applicable")
            self.assertEqual(research["context"]["forecastBasis"],
                             "official_status_zero")
            with_normal = model.forecast(
                self.player, self.game, self.rows, self.weights,
                {"status": status}, n=16, profile=self.profile,
                calibration=self.calibration, seed=29)
            self.assertEqual(
                canonical_sha({key: value for key, value in zero.items()
                               if key != "_research"}),
                canonical_sha(with_normal))

        unavailable = model.forecast(
            self.player, self.game, [], self.weights, self.injury, n=16,
            profile=None, calibration=self.calibration, seed=31,
            research_export=True)
        self.assertEqual(unavailable["forecastBasis"], "unavailable")
        research = unavailable["_research"]
        self.assertEqual(research["drawCount"], 0)
        self.assertEqual(research["lines"], [])
        self.assertEqual(research["scoreDraws"], [])
        self.assertEqual(research["scenarioIds"], [])
        self.assertFalse(research["externalZeroOverride"])
        self.assertIsNone(research["statusOverride"])
        self.assertEqual(research["unavailableReason"], "NO_PLAYED_HISTORY")
        self.assertEqual(research["seed"], 31)
        self.assertEqual(research["lineValidation"]["status"],
                         "not_applicable")
        self.assertEqual(research["lineEvidenceStatus"], "not_applicable")
        self.assertEqual(research["context"]["forecastBasis"], "unavailable")

        sparse_rows = model_rows(3)
        sparse_profile = model.make_profile(
            sparse_rows, "DEN", date(2026, 12, 10))
        sparse = model.forecast(
            self.player, self.game, sparse_rows, self.weights, self.injury,
            n=8, profile=sparse_profile, calibration=self.calibration,
            seed=33, research_export=True)
        self.assertIn("THIN_HISTORY", sparse["reasonCodes"])
        sparse_research = sparse["_research"]
        self.assertTrue(sparse_research["lineValidation"]["valid"])
        self.assertEqual(len(sparse_research["lines"]), 8)
        self.assertEqual(sparse_research["scoreDraws"], sparse["_draws"])

        traded_rows = []
        for offset in range(16):
            day = (date(2026, 11, 1) + timedelta(days=offset * 2)).isoformat()
            team = "DEN" if offset < 8 else "LAL"
            traded_rows.append(make_row(day, player="traded-1", team=team,
                                        opponent="LAL" if team == "DEN" else "DEN"))
        traded_profile = model.make_profile(
            traded_rows, "LAL", date(2026, 12, 10))
        traded_player = {"id": "traded-1", "team": "DEN",
                         "nbaTeamId": "LAL"}
        traded = model.forecast(
            traded_player, game_obj(player_team="LAL", opponent="DEN"),
            traded_rows, self.weights, self.injury, n=16,
            profile=traded_profile, calibration=self.calibration, seed=35,
            research_export=True)
        traded_research = traded["_research"]
        self.assertTrue(traded_research["lineValidation"]["valid"])
        self.assertEqual(traded_research["scoreDraws"], traded["_draws"])
        self.assertTrue(all(
            item.startswith("traded-1|a03a-g1|2026-12-10|35::draw::")
            for item in traded_research["scenarioIds"]))


class ProductionProviderExportIntegrationTest(unittest.TestCase):
    def _synthetic_db(self, path, *, discipline=True, weights=None,
                      row_count=16):
        db = connect(Path(path))
        player_id = "12345"
        team_id = "1610612743"
        opponent_id = "1610612747"
        save_time = "2026-12-01T00:00:00+00:00"
        for offset in range(row_count):
            day = (date(2026, 11, 1) + timedelta(days=offset * 2)).isoformat()
            game = f"h{offset}"
            row = make_row(day, game=game, player=player_id, team=team_id,
                           opponent=opponent_id, discipline=discipline)
            _save_appearances(db, [row], save_time)
            team_rows = []
            for team, opponent, off in ((team_id, opponent_id, 114.0),
                                        (opponent_id, team_id, 112.0)):
                team_rows.append({
                    "game": game, "date": day, "team": team,
                    "opponent": opponent, "pace": 100.0, "off_rating": off,
                    "def_rating": 108.0, "opp_tov_per100": 14.0,
                    "opp_misses_per100": 45.0, "opp_fta_per100": 20.0,
                })
            _save_team_games(db, team_rows, save_time)
        weights = {key: float(value) for key, value in
                   (weights or PRIMARY_WEIGHTS).items()}
        version = scoring_version(weights)
        origin = "2026-12-10T18:00:00+00:00"
        body = {
            "schemaVersion": 1, "modelVersion": VERSION,
            "scoringVersion": version, "issuedAt": origin,
            "leagueId": "L", "rosterId": "R", "leagueName": "Test",
            "username": "t", "scoringWeights": weights, "people": {},
            "roster": [], "forecasts": {}, "results": {}, "forms": {},
            "sources": {}, "state": "partial", "currentWeek": 8,
            "dataThrough": "2026-12-05", "validation": None,
            "scheduleWeeksByDate": {}, "inputs": {},
        }
        db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
                   ("L", "R", origin, pack(body)))
        db.commit()
        context = {
            "team": team_id, "opponent": opponent_id, "league": "L",
            "season": "2026", "origin": origin,
            "scoringVersion": version, "weights": weights,
            "playerId": player_id,
        }
        return db, context

    def _case(self, context, *, case_id="case-1", player_id=None, **extra):
        case = {
            "caseId": case_id, "outcomeId": f"outcome-{case_id}",
            "playerId": player_id or context["playerId"],
            "gameId": "0022600902", "origin": context["origin"],
            "targetDate": "2026-12-11", "league": context["league"],
            "season": context["season"],
            "featureVersion": "pit-ml-features-1",
            "scoringWeights": dict(context["weights"]), "seed": 1234,
            "team": context["team"], "opponent": context["opponent"],
            "homeAway": 1.0, "coverage": {"statusOverride": False},
            "knownStatus": {"reported": False, "category": None,
                            "override": False},
        }
        case.update(extra)
        return case

    def _historical_artifact(self, db, weights):
        version = scoring_version(weights)
        payload = {
            "cdf": None, "calibrated": True, "matchupEnabled": False,
            "historicalWeight": 1.0, "countStats": [],
            "boxScoreCountStats": [], "through": "2026-12-05",
            "fitCutoff": "2026-12-05",
            "availableAt": "2026-12-06T00:00:00+00:00",
            "modelVersion": "quarter-role-closing-5",
            "version": "quarter-role-closing-5",
            "scoringVersion": version,
        }
        db.execute("INSERT OR REPLACE INTO inputs VALUES (?,?)",
                   (f"validation:{version}:quarter-role-closing-5",
                    pack(payload)))
        db.commit()

    def test_production_provider_export_views_rescore_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, context = self._synthetic_db(Path(tmp) / "prod.db")
            try:
                self._historical_artifact(db, context["weights"])
                index = replay.EvidenceIndex(db)
                provider = replay.ReleasedProductionComparatorProvider(index)
                case = self._case(context)
                out_case = self._case(
                    context, case_id="case-out",
                    coverage={"statusOverride": True},
                    knownStatus={"reported": True, "category": "out",
                                 "override": True,
                                 "publishedAt": "2026-12-10T08:00:00+00:00"})
                missing_case = self._case(
                    context, case_id="case-missing", player_id="999999")
                output = provider.predict(
                    case, draw_count=16, seed=1234,
                    scoring_weights=context["weights"])
                replay.validate_provider_output(
                    output, case, provider=provider,
                    expected_draw_count=16, expected_seed=1234,
                    scoring_weights=context["weights"])
                self.assertEqual(output["forecastBasis"], "assumes_playing")
                self.assertEqual(len(output["boxScoreDraws"]), len(model.COUNTS))
                self.assertEqual(len(output["minutesDraws"]), 16)
                self.assertTrue(output["flags"]["canonicalValidationApplied"])
                self.assertTrue(output["flags"]["canonicalValidationValid"])
                self.assertEqual(output["flags"]["exportSchemaVersion"],
                                 "a03a-released-score-export-2")
                self.assertTrue(output["coverage"]["rescoringAvailable"])
                for line_index in range(16):
                    counts = {field: output["boxScoreDraws"][field][line_index]
                              for field in model.COUNTS}
                    self.assertEqual(
                        sl.score_scoring_line(
                            counts, context["weights"],
                            minutes=output["minutesDraws"][line_index]),
                        output["scoreDraws"][line_index])
                self.assertEqual(
                    replay.rescore_provider_output(
                        output, context["weights"]),
                    output["scoreDraws"])

                # Actual replay adapter entry point reuses the same draws.
                from . import ml_replay as mr
                baseline = mr._baseline_predict(
                    provider, case, 16, 1234, context["weights"])
                self.assertTrue(baseline["rescoringAvailable"])
                self.assertEqual(
                    list(baseline["scoreDraws"]),
                    replay.rescore_provider_output(
                        output, context["weights"]))
                self.assertEqual(baseline["providerFields"]["providerKind"],
                                 "production")

                out_output = provider.predict(
                    out_case, draw_count=16, seed=1234,
                    scoring_weights=context["weights"])
                self.assertEqual(out_output["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(out_output["scoreDraws"], [0.0] * 16)
                self.assertIsNone(out_output["boxScoreDraws"])
                self.assertTrue(out_output["externalZeroOverride"])
                self.assertEqual(out_output["lineDrawCount"], 0)
                missing_output = provider.predict(
                    missing_case, draw_count=16, seed=1234,
                    scoring_weights=context["weights"])
                self.assertEqual(missing_output["forecastBasis"],
                                 "unavailable")
                self.assertIsNone(missing_output["scoreDraws"])

                export = replay.build_comparator_export(
                    [case, out_case, missing_case], provider,
                    scoring_weights=context["weights"], draw_count=16,
                    alternate_scoring_weights=ALTERNATE_WEIGHTS,
                    thresholds=[18.0, 22.0])
                validation = replay.validate_comparator_export(export)
                self.assertTrue(validation["valid"])
                entry = export["entries"]["case-1"]
                self.assertEqual(entry["flags"]["exportSchemaVersion"],
                                 "a03a-released-score-export-2")
                self.assertTrue(entry["flags"]["canonicalValidationValid"])
                self.assertEqual(entry["rescoreVerification"]["maxAbsDiff"], 0.0)
                self.assertTrue(entry["rescoreVerification"]["exact"])
                alt = export["alternateScoring"]["entries"]["case-1"]
                fields = entry["boxScoreDraws"]
                self.assertEqual(
                    alt["scoreDraws"],
                    [sl.score_scoring_line(
                        {field: fields[field][index] for field in model.COUNTS},
                        ALTERNATE_WEIGHTS,
                        minutes=entry["minutesDraws"][index])
                     for index in range(16)])
                views = replay.build_comparator_views(export)
                score_only, rescoreable = views["scoreOnly"], views["rescoreable"]
                self.assertEqual(score_only["caseSet"], export["caseSet"])
                self.assertEqual(rescoreable["caseSet"], export["caseSet"])
                self.assertNotIn("boxScoreDraws",
                                 score_only["entries"]["case-1"])
                self.assertEqual(
                    rescoreable["entries"]["case-1"]["boxScoreDraws"],
                    entry["boxScoreDraws"])
                self.assertEqual(
                    score_only["entries"]["case-out"]["scoreDraws"],
                    [0.0] * 16)
                self.assertIsNone(
                    score_only["entries"]["case-missing"]["scoreDraws"])

                # Cache roundtrip does not re-call provider.
                cache = replay.ComparatorExportCache(Path(tmp) / "cache")
                saved = replay.save_comparator_export(
                    export, Path(tmp) / "export.json")
                loaded = replay.load_comparator_export(Path(tmp) / "export.json")
                self.assertEqual(saved["checksum"], export["checksum"])
                self.assertEqual(loaded["checksum"], export["checksum"])
                score_path = Path(tmp) / "score-only.json"
                replay.save_comparator_view(score_only, score_path)
                self.assertEqual(
                    replay.load_comparator_view(score_path)["view"],
                    "score_only")
            finally:
                db.close()

    def test_discipline_fallback_missing_counts_and_date_correction(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, context = self._synthetic_db(
                Path(tmp) / "fallback.db", discipline=None)
            try:
                self._historical_artifact(db, context["weights"])
                index = replay.EvidenceIndex(db)
                provider = replay.ReleasedProductionComparatorProvider(index)
                case = self._case(context)
                output = provider.predict(
                    case, draw_count=16, seed=1234,
                    scoring_weights=context["weights"])
                # Rows lack disciplineVerified; the export preserves that and
                # the comparator marks fallback rather than fabricating it.
                self.assertFalse(output["coverage"]["rescoringAvailable"] is False)
                self.assertEqual(output["coverage"]["status"], "fallback")
                self.assertEqual(output["coverage"]["reason"],
                                 "DISCIPLINE_PARTIALLY_VERIFIED")
                discipline = output["lineEvidence"]["discipline"]
                self.assertFalse(discipline["allVerified"])
                self.assertIn(None, discipline["perDraw"])
                self.assertTrue(output["flags"]["canonicalValidationValid"])
                self.assertEqual(
                    replay.rescore_provider_output(
                        output, context["weights"]),
                    output["scoreDraws"])
            finally:
                db.close()

            path = Path(tmp) / "missing_count.db"
            db, context = self._synthetic_db(path)
            try:
                self._historical_artifact(db, context["weights"])
                # Remove pf from every appearance row -> missing count evidence.
                for (game, player, body) in list(db.execute(
                        "SELECT game,player,body FROM appearances")):
                    row = unpack(body)
                    row.pop("pf", None)
                    db.execute(
                        "UPDATE appearances SET body=? WHERE game=? AND player=?",
                        (pack(row), game, player))
                db.commit()
                index = replay.EvidenceIndex(db)
                provider = replay.ReleasedProductionComparatorProvider(index)
                case = self._case(context)
                output = provider.predict(
                    case, draw_count=16, seed=1234,
                    scoring_weights=context["weights"])
                self.assertEqual(output["forecastBasis"], "unavailable")
                self.assertIsNone(output["scoreDraws"])
                self.assertEqual(output["coverage"]["status"], "unavailable")
                self.assertEqual(output["coverage"]["reason"],
                                 "MISSING_REQUIRED_COUNT_EVIDENCE")
                self.assertIn("pf", output["coverage"]["missingCounts"])
            finally:
                db.close()

    def test_date_corrections_change_origin_filtered_export_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, context = self._synthetic_db(
                Path(tmp) / "corrections.db", row_count=4)
            try:
                self._historical_artifact(db, context["weights"])
                corrected_day = (date(2026, 11, 1) + timedelta(days=6)).isoformat()
                corrected = make_row(
                    corrected_day, game="h3", player=context["playerId"],
                    team=context["team"], opponent=context["opponent"],
                    minutes=34.0, fga=18, fgm=11, fg3a=6, fg3m=3,
                    fta=5, ftm=4)
                _save_appearances(
                    db, [corrected], "2026-12-08T00:00:00+00:00")
                db.commit()
                index = replay.EvidenceIndex(db)
                provider = replay.ReleasedProductionComparatorProvider(index)
                before_case = self._case(
                    context, case_id="case-before-correction",
                    origin="2026-12-07T18:00:00+00:00",
                    targetDate="2026-12-08")
                after_case = self._case(
                    context, case_id="case-after-correction",
                    origin="2026-12-09T18:00:00+00:00",
                    targetDate="2026-12-10")
                before = provider.predict(
                    before_case, draw_count=64, seed=777,
                    scoring_weights=context["weights"])
                after = provider.predict(
                    after_case, draw_count=64, seed=777,
                    scoring_weights=context["weights"])
                self.assertEqual(before["forecastBasis"], "assumes_playing")
                self.assertEqual(after["forecastBasis"], "assumes_playing")
                self.assertTrue(before["flags"]["canonicalValidationValid"])
                self.assertTrue(after["flags"]["canonicalValidationValid"])
                before_pts = set(before["boxScoreDraws"]["pts"])
                after_pts = set(after["boxScoreDraws"]["pts"])
                self.assertNotEqual(before_pts, after_pts)
                self.assertNotIn(29, before_pts)
                self.assertIn(29, after_pts)
                self.assertNotEqual(before["scoreDraws"], after["scoreDraws"])
                self.assertEqual(
                    replay.rescore_provider_output(
                        after, context["weights"]),
                    after["scoreDraws"])
            finally:
                db.close()

    def test_normal_entry_points_do_not_expose_research_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, context = self._synthetic_db(Path(tmp) / "json.db")
            try:
                self._historical_artifact(db, context["weights"])
                index = replay.EvidenceIndex(db)
                batch = index.evidence(
                    context["origin"], target_date="2026-12-11",
                    policy="strict", scoring_weights=context["weights"],
                    scoring_provenance="test_snapshot", model_version=VERSION,
                    scoring_version_value=context["scoringVersion"],
                    calibration_mode="artifact_then_uncalibrated",
                    include_team=True, include_role_events=True,
                    include_injuries=True, include_opportunity=False,
                    include_schedule=False, league="L", season="2026")
                row = replay.production_forecast(
                    batch, player_id=context["playerId"],
                    game={"id": "0022600902", "week": 8,
                          "date": "2026-12-11", "home": context["team"],
                          "away": context["opponent"]},
                    team=context["team"], opponent=context["opponent"],
                    target_date=date(2026, 12, 11), n=16, seed=1234,
                    issued_at=context["origin"])
                self.assertNotIn("_research", row)
                snapshot = {
                    "leagueId": "L", "rosterId": "R", "modelVersion": VERSION,
                    "scoringVersion": context["scoringVersion"],
                    "scoringWeights": context["weights"],
                    "issuedAt": context["origin"],
                    "people": {context["playerId"]: {
                        "id": context["playerId"], "name": "Test Player",
                        "team": "DEN"}},
                    "roster": [{"playerId": context["playerId"]}],
                    "forecasts": {context["playerId"]: [row]},
                    "results": {context["playerId"]: []},
                    "forms": {}, "sources": {}, "state": "partial",
                    "weekCounts": {}, "weekSchedule": {"weeks": []},
                    "scheduleWeeksByDate": {}, "inputs": {},
                    "dataThrough": "2026-12-05",
                }
                before_size = len(pack(snapshot))
                view = service.player_view(snapshot, context["playerId"])
                self.assertNotIn("_research", json.dumps(view))
                self.assertNotIn("boxScoreDraws", json.dumps(view))
                self.assertNotIn("scoreDraws", json.dumps(view))
                for game in view["games"]:
                    self.assertFalse(any(key.startswith("_")
                                         for key in game))
                roster = service.roster_view(snapshot)
                serialized = json.dumps(roster)
                self.assertNotIn("_research", serialized)
                self.assertNotIn("boxScoreDraws", serialized)
                self.assertNotIn("scoreDraws", serialized)
                self.assertEqual(len(pack(snapshot)), before_size)
            finally:
                db.close()


class FixturePublicationTest(unittest.TestCase):
    PACKAGE_DIR = Path(__file__).resolve().parent / "fixtures" / "a03a"
    FIXTURE_PATH = PACKAGE_DIR / "released_score_export_fixture.json"
    MANIFEST_PATH = PACKAGE_DIR / "export_manifest.json"

    def test_fixture_manifest_checksums_parity_and_rescore_expectations(self):
        fixture = json.loads(self.FIXTURE_PATH.read_text(encoding="utf-8"))
        manifest = json.loads(self.MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(fixture["fixtureVersion"],
                         "a03a-released-score-export-fixture-1")
        self.assertTrue(fixture["syntheticOnly"])
        self.assertTrue(fixture["notRealEvidence"])
        self.assertTrue(fixture["syntheticRecordsOnly"])
        self.assertEqual(manifest["manifestVersion"],
                         "a03a-comparator-export-manifest-1")
        self.assertEqual(manifest["modelExportFixture"]["sha256"],
                         hashlib.sha256(self.FIXTURE_PATH.read_bytes()).hexdigest())
        self.assertEqual(manifest["contract"], fixture["contract"])
        sums = {}
        for line in (self.PACKAGE_DIR / "SHA256SUMS").read_text(
                encoding="utf-8").strip().splitlines():
            digest, name = line.split()
            sums[name] = digest
        for name in ("released_score_export_fixture.json",
                     "export_manifest.json", "README.md"):
            self.assertEqual(
                sums[name],
                hashlib.sha256((self.PACKAGE_DIR / name).read_bytes()).hexdigest())
        self.assertEqual(manifest["boundedValidation"]
                         ["realComparatorPackageStatus"], "blocked")
        self.assertTrue(manifest["boundedValidation"]
                        ["realComparatorPackageBlockers"])
        self.assertEqual(
            manifest["consumerRequirements"]["requireExportSchemaVersion"],
            "a03a-released-score-export-2")

        currency = fixture["forecastFixture"]
        weights = fixture["scoringConfigs"][
            currency["weightsConfig"]]["weights"]
        profile = model.make_profile(
            currency["rows"], "DEN", date(2026, 12, 10))
        normal = model.forecast(
            currency["player"], currency["game"], currency["rows"], weights,
            currency["injury"], n=currency["n"], profile=profile,
            calibration=currency["calibration"], seed=currency["seed"])
        researched = model.forecast(
            currency["player"], currency["game"], currency["rows"], weights,
            currency["injury"], n=currency["n"], profile=profile,
            calibration=currency["calibration"], seed=currency["seed"],
            research_export=True)
        research = researched["_research"]
        without = {key: value for key, value in researched.items()
                   if key != "_research"}
        expected = currency["expected"]
        self.assertEqual(canonical_sha(normal),
                         expected["normalForecastCanonicalSha256"])
        self.assertEqual(canonical_sha(without),
                         expected["researchedWithoutResearchCanonicalSha256"])
        self.assertEqual(canonical_sha(research),
                         expected["researchCanonicalSha256"])
        self.assertEqual(research, currency["researchExport"])
        self.assertEqual(sorted(research),
                         fixture["contract"]["requiredResearchFields"])
        self.assertEqual(sorted(research["flags"]),
                         fixture["contract"]["requiredFlags"])
        self.assertEqual(sorted(research["context"]),
                         fixture["contract"]["requiredContextSections"])
        self.assertEqual(research["lineValidation"],
                         expected["lineValidation"])
        self.assertTrue(research["lineValidation"]["valid"])
        self.assertTrue(research["lineValidation"]["wholeLineRescoreExact"])
        self.assertEqual(research["scoreDraws"],
                         expected["rescore"]["primary"]["scores"])
        self.assertTrue(expected["primaryEqualsScoreDraws"])
        for label, config in fixture["scoringConfigs"].items():
            entry = expected["rescore"][label]
            self.assertTrue(entry["exact"])
            self.assertEqual(entry["maxAbsDiff"], 0.0)
            self.assertEqual(entry["requiresMinutes"],
                             sl.requires_minutes(config["weights"]))
            scores = []
            fields = {field: [line[field] for line in research["lines"]]
                      for field in model.COUNTS}
            for line in research["lines"]:
                canonical = sl.validate_scoring_line(counts_of(line))
                scores.append(sl.score_scoring_line(
                    canonical, config["weights"], minutes=line["min"]))
            self.assertEqual(scores, entry["scores"])
            self.assertEqual(
                [float(value) for value in sl.score_box_arrays(
                    fields, config["weights"],
                    minutes=research["minutes"])],
                entry["scores"])


if __name__ == "__main__":
    unittest.main()
