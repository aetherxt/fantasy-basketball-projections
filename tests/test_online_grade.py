"""Regression tests for the Task 2 online role-update grader.

Covers metric parity with the December implementation, weighted week-block
and player-cluster bootstrap reproducibility, outcome-state classification,
and a synthetic end-to-end scorecard run.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import math
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "implementation" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import eval_common_scorecard_v2 as score  # noqa: E402
import eval_online_20261230_grade as grade  # noqa: E402
from model import ml_features as mf  # noqa: E402
from model import ml_replay as mr  # noqa: E402

BOX = {
    "pts": 13,
    "fgm": 5,
    "fga": 12,
    "fg3m": 1,
    "fg3a": 4,
    "ftm": 2,
    "fta": 2,
    "oreb": 1,
    "dreb": 4,
    "ast": 3,
    "stl": 1,
    "blk": 0,
    "tov": 2,
    "pf": 2,
    "tf": 0,
    "ff": 0,
}
ACTUAL_OPPORTUNITY = 12.0 + 0.44 * 2.0 + 3.0
DRAW_COUNT = 320
SEED = 20261220


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _outcome_record(
    outcome_id: str,
    player: str,
    target: str,
    game: str,
    minutes: float,
    season: str,
    *,
    played: bool = True,
    discipline_verified: bool = True,
    status: str = "played",
) -> dict:
    if not played:
        return {
            "recordType": "outcome",
            "outcomeId": outcome_id,
            "gameId": game,
            "playerId": player,
            "targetDate": target,
            "season": season,
            "status": status,
            "playedVerified": False,
            "positiveMinutes": False,
            "minutes": None,
            "boxScore": None,
            "disciplineVerified": None,
            "starter": None,
            "source": "appearance",
        }
    return {
        "recordType": "outcome",
        "outcomeId": outcome_id,
        "gameId": game,
        "playerId": player,
        "targetDate": target,
        "league": "1411448359499075584",
        "season": season,
        "team": "synthetic-team",
        "opponent": "synthetic-opponent",
        "status": status,
        "playedVerified": True,
        "positiveMinutes": True,
        "minutes": float(minutes),
        "boxScore": dict(BOX),
        "disciplineVerified": discipline_verified,
        "starter": False,
        "source": "appearance",
    }


class MetricParityTests(unittest.TestCase):
    def test_known_crps_quantiles_coverage_and_brier(self):
        # 320 draws: half 10, half 30.  Actual = 20.
        draws = np.tile(np.array([10.0, 30.0]), 160)[None, :]
        flat = grade.compute_fpts_case_metrics(draws, np.array([20.0]))
        self.assertAlmostEqual(float(flat["crps"][0]), 5.0)
        self.assertAlmostEqual(float(flat["medianMae"][0]), 0.0)
        self.assertAlmostEqual(float(flat["coverage_50"][0]), 1.0)
        self.assertAlmostEqual(float(flat["coverage_80"][0]), 1.0)
        # Linear-interpolated quantiles of 160 draws at 10 and 160 at 30:
        # q25 = 10, q75 = 30, q10 = 10, q90 = 30.
        self.assertAlmostEqual(float(flat["width_50"][0]), 20.0)
        self.assertAlmostEqual(float(flat["width_80"][0]), 20.0)
        for threshold, expected_probability in (
            (10.6, 0.5),
            (16.5, 0.5),
            (19.95, 0.5),
            (22.35, 0.5),
        ):
            expected = (
                expected_probability - (1.0 if 20.0 > threshold else 0.0)
            ) ** 2
            self.assertAlmostEqual(
                float(flat[f"brier_{threshold:g}"][0]), expected
            )
        self.assertAlmostEqual(float(flat["meanBrier"][0]), 0.25)

    def test_strict_threshold_uses_greater_than(self):
        # 100 draws at 10 and 220 at 30: P(draw > 22.35) = 220/320.
        draws = np.array([[10.0] * 100 + [30.0] * 220])
        actual = np.array([22.35])  # exactly on the strict threshold
        flat = grade.compute_fpts_case_metrics(draws, actual)
        probability = 220.0 / 320.0
        self.assertAlmostEqual(
            float(flat["brier_22.35"][0]), probability ** 2
        )  # strict: 22.35 > 22.35 is false
        self.assertNotAlmostEqual(
            float(flat["brier_22.35"][0]), (probability - 1.0) ** 2
        )

    def test_minutes_quantiles_coverage_width(self):
        draws = np.vstack(
            [
                np.tile(np.array([10.0, 30.0]), 160),
                np.tile(np.array([10.0, 30.0]), 160),
            ]
        )
        flat = grade.compute_minutes_case_metrics(
            draws, np.array([20.0, 35.0])
        )
        self.assertAlmostEqual(float(flat["minutesMedianMae"][0]), 0.0)
        self.assertAlmostEqual(float(flat["minutesCoverage50"][0]), 1.0)
        self.assertAlmostEqual(float(flat["minutesCoverage80"][0]), 1.0)
        self.assertAlmostEqual(float(flat["minutesWidth50"][0]), 20.0)
        self.assertAlmostEqual(float(flat["minutesWidth80"][0]), 20.0)
        # q50=20, q10=10, q90=30; actual 35 is outside both intervals.
        self.assertAlmostEqual(float(flat["minutesMedianMae"][1]), 15.0)
        self.assertAlmostEqual(float(flat["minutesCoverage50"][1]), 0.0)
        self.assertAlmostEqual(float(flat["minutesCoverage80"][1]), 0.0)

    def test_parity_with_december_helpers_and_ml_replay(self):
        rng = np.random.default_rng(20261230)
        draws = rng.normal(15.0, 6.0, size=(9, DRAW_COUNT))
        actual = rng.normal(15.0, 5.0, size=9)
        flat = grade.compute_fpts_case_metrics(draws, actual)
        reference = score.case_metrics_flat(draws, actual)["flat"]
        for key in grade.FPTS_FLAT_KEYS:
            np.testing.assert_allclose(flat[key], reference[key])
        for row in range(len(actual)):
            per_case = mr.case_score_metrics(
                draws[row], actual[row], score.THRESHOLDS
            )
            self.assertAlmostEqual(
                float(flat["crps"][row]), float(per_case["crps"])
            )
            self.assertAlmostEqual(
                float(flat["medianMae"][row]), float(per_case["medianMae"])
            )
            self.assertAlmostEqual(
                float(flat["coverage_50"][row]),
                float(per_case["coverage50"]),
            )
            self.assertAlmostEqual(
                float(flat["coverage_80"][row]),
                float(per_case["coverage80"]),
            )
            self.assertAlmostEqual(
                float(flat["width_50"][row]), float(per_case["width50"])
            )
            self.assertAlmostEqual(
                float(flat["width_80"][row]), float(per_case["width80"])
            )
            for threshold in grade.THRESHOLDS:
                outcome = 1.0 if actual[row] > threshold else 0.0
                expected = (
                    per_case["strictBeatProbabilities"][threshold] - outcome
                ) ** 2
                self.assertAlmostEqual(
                    float(flat[f"brier_{threshold:g}"][row]), expected
                )
        minutes_draws = rng.normal(25.0, 5.0, size=(9, DRAW_COUNT))
        minutes_actual = rng.normal(25.0, 4.0, size=9)
        flat_minutes = grade.compute_minutes_case_metrics(
            minutes_draws, minutes_actual
        )
        quantiles = np.quantile(
            minutes_draws, [0.10, 0.25, 0.50, 0.75, 0.90], axis=1
        )
        np.testing.assert_allclose(
            flat_minutes["minutesMedianMae"],
            np.abs(quantiles[2] - minutes_actual),
        )
        np.testing.assert_allclose(
            flat_minutes["minutesCoverage50"],
            ((quantiles[1] <= minutes_actual) & (minutes_actual <= quantiles[3])).astype(float),
        )
        np.testing.assert_allclose(
            flat_minutes["minutesCoverage80"],
            ((quantiles[0] <= minutes_actual) & (minutes_actual <= quantiles[4])).astype(float),
        )


class BootstrapTests(unittest.TestCase):
    def _fixture(self, n: int = 42, seed: int = 77):
        rng = np.random.default_rng(seed)
        base = date(2026, 1, 19)
        target_dates = np.asarray(
            [
                (base + timedelta(days=(index * 2) % 24)).isoformat()
                for index in range(n)
            ]
        )
        player_ids = np.asarray([f"p{(index * 7) % 11}" for index in range(n)])
        weights = np.full(n, 1.0 / 3.0)
        diff_flat = {
            "crps": rng.normal(0.0, 0.1, size=n),
            "meanBrier": rng.normal(0.0, 0.01, size=n),
            "minutesMedianMae": rng.normal(0.0, 0.2, size=n),
        }
        return diff_flat, weights, target_dates, player_ids

    def test_week_block_bootstrap_matches_december_and_repeats(self):
        import eval_dec16_29_grade as dec_grade

        diff_flat, weights, target_dates, player_ids = self._fixture()
        first = grade.bootstrap_contrast(
            diff_flat,
            weights,
            target_dates,
            player_ids,
            replicates=2000,
            seed=SEED,
        )
        second = grade.bootstrap_contrast(
            diff_flat,
            weights,
            target_dates,
            player_ids,
            replicates=2000,
            seed=SEED,
        )
        self.assertEqual(first, second)
        reference = dec_grade._bootstrap_differences(
            diff_flat,
            weights,
            target_dates,
            replicates=2000,
            seed=SEED,
        )
        for name in diff_flat:
            ours = first["weekBlock"]["metrics"][name]
            theirs = reference["metrics"][name]
            for key in ("point", "lower95", "upper95", "upperOneSided95"):
                self.assertAlmostEqual(
                    ours[key], theirs[key], places=12,
                    msg=f"{name}.{key}",
                )
            expected_point = float(
                (diff_flat[name] * weights).sum() / weights.sum()
            )
            self.assertAlmostEqual(ours["point"], expected_point, places=12)
        self.assertEqual(
            first["weekBlock"]["blocks"],
            reference["weekBlocks"],
        )

    def test_player_cluster_bootstrap_resamples_whole_players(self):
        diff_flat, weights, target_dates, player_ids = self._fixture()
        result = grade.bootstrap_contrast(
            diff_flat,
            weights,
            target_dates,
            player_ids,
            replicates=2000,
            seed=SEED,
        )
        # Independent reference implementation of whole-player resampling.
        players = sorted(set(str(value) for value in player_ids))
        player_index = {player: idx for idx, player in enumerate(players)}
        indices = np.asarray(
            [player_index[str(value)] for value in player_ids], dtype=np.int64
        )
        rng = np.random.default_rng(SEED)
        draws = rng.integers(
            0, len(players), size=(2000, len(players))
        )
        counts = np.zeros((2000, len(players)), dtype=np.float64)
        rows = np.repeat(np.arange(2000), len(players))
        np.add.at(counts, (rows, draws.ravel()), 1.0)
        names = ["crps", "meanBrier", "minutesMedianMae"]
        matrix = np.stack(
            [np.asarray(diff_flat[name], dtype=np.float64) for name in names],
            axis=1,
        )
        player_weights = np.bincount(indices, weights=weights, minlength=len(players))
        player_sums = np.zeros((len(players), len(names)))
        np.add.at(player_sums, indices, matrix * weights[:, None])
        boot = (counts @ player_sums) / (counts @ player_weights)[:, None]
        point = (matrix * weights[:, None]).sum(axis=0) / weights.sum()
        lower = np.percentile(boot, 2.5, axis=0)
        upper = np.percentile(boot, 97.5, axis=0)
        one_sided = np.percentile(boot, 95.0, axis=0)
        for position, name in enumerate(names):
            ours = result["playerCluster"]["metrics"][name]
            self.assertAlmostEqual(ours["point"], float(point[position]), places=12)
            self.assertAlmostEqual(ours["lower95"], float(lower[position]), places=12)
            self.assertAlmostEqual(ours["upper95"], float(upper[position]), places=12)
            self.assertAlmostEqual(
                ours["upperOneSided95"], float(one_sided[position]), places=12
            )
        self.assertEqual(result["playerCluster"]["blocks"], len(players))


class OutcomeStateTests(unittest.TestCase):
    def _base(self):
        return _outcome_record(
            "2026-01-20|g1|p1",
            "p1",
            "2026-01-20",
            "g1",
            30.0,
            "2025",
        )

    def test_authoritative_provisional_dnp_missing_absent(self):
        record = self._base()
        actual, minutes, state, reason = grade._outcome_state(record)
        self.assertEqual(state, "authoritative_played")
        self.assertIsNotNone(actual)
        self.assertAlmostEqual(
            float(actual), float(mf.score_outcome(record, grade.PRIMARY))
        )
        self.assertAlmostEqual(minutes, 30.0)
        self.assertIsNone(reason)
        self.assertEqual(grade._outcome_category(state), "authoritative")

        provisional = self._base()
        provisional["disciplineVerified"] = False
        actual, minutes, state, reason = grade._outcome_state(provisional)
        self.assertEqual(state, "provisional_played")
        self.assertIsNone(actual)
        self.assertIsNone(minutes)
        self.assertEqual(grade._outcome_category(state), "provisional")

        dnp = self._base()
        dnp.update(
            {
                "status": "dnd",
                "playedVerified": False,
                "positiveMinutes": False,
                "minutes": None,
                "boxScore": None,
                "disciplineVerified": None,
            }
        )
        actual, minutes, state, reason = grade._outcome_state(dnp)
        self.assertEqual(state, "verified_dnp")
        self.assertIsNone(actual)
        self.assertEqual(grade._outcome_category(state), "dnp")

        missing = self._base()
        missing.update(
            {
                "status": None,
                "playedVerified": False,
                "positiveMinutes": False,
                "minutes": None,
                "boxScore": None,
                "disciplineVerified": None,
            }
        )
        actual, minutes, state, reason = grade._outcome_state(missing)
        self.assertIsNone(actual)
        self.assertNotIn(state, ("authoritative_played", "provisional_played", "verified_dnp"))
        self.assertEqual(grade._outcome_category(state), "missing")

        actual, minutes, state, reason = grade._outcome_state(None)
        self.assertIsNone(actual)
        self.assertEqual(state, "OUTCOME_RECORD_ABSENT")
        self.assertEqual(grade._outcome_category(state), "missing")

    def test_forecast_row_classification(self):
        self.assertEqual(
            grade.classify_forecast_row(True, True, "usable", "assumes_playing"),
            "usable",
        )
        self.assertEqual(
            grade.classify_forecast_row(False, True, "unavailable", "unavailable"),
            "unavailable",
        )
        self.assertEqual(
            grade.classify_forecast_row(True, True, "error", "unavailable"),
            "unavailable",
        )
        self.assertEqual(
            grade.classify_forecast_row(True, True, "fallback", "assumes_playing"),
            "fallback",
        )
        self.assertEqual(
            grade.classify_forecast_row(True, True, "usable", "fallback_prior"),
            "fallback",
        )
        self.assertEqual(
            grade.classify_forecast_row(False, False, "usable", "assumes_playing"),
            "unavailable",
        )
        self.assertEqual(
            grade.classify_forecast_row(True, False, "usable", "assumes_playing"),
            "unavailable",
        )


# ---------------------------------------------------------------------------
# Synthetic end-to-end fixture


def _case_row(
    *,
    case_id: str,
    outcome_id: str,
    origin: str,
    target: str,
    game: str,
    player: str,
    block: str,
    season: str,
    lead: int,
    **extra,
) -> dict:
    row = {
        "recordType": "preparedCase",
        "caseId": case_id,
        "outcomeId": outcome_id,
        "origin": origin,
        "targetDate": target,
        "gameId": game,
        "playerId": player,
        "leadOffsetDays": lead,
        "block": block,
        "caseWeight": 1.0 / 3.0,
        "season": season,
        "league": "1411448359499075584",
        "trueRookie": False,
        "bioAvailable": True,
        "firstSeasonYear": None,
        "priorVerifiedAppearances": 20,
        "earlyBucket": None,
        "debut": False,
        "earlyRookie": False,
        "sustainedOpeningStart": None,
        "stableRole": False,
        "injuryReturn": False,
        "absenceEpisodeId": None,
        "returnHorizon": None,
        "absenceLengthGames": None,
        "absenceLengthBucket": None,
        "roleChange": False,
        "roleDirection": None,
        "roleForecastIndex": None,
        "roleTriggerDate": None,
        "roleTriggerType": None,
        "roleTriggerTypes": [],
        "trailingMinutesMean": 20.0,
        "trailingOpportunityMean": 13.0,
        "roleTrailingMinutesMean": None,
        "roleTrailingOpportunityMean": None,
        "controlTrailingMinutesMean": None,
        "controlTrailingOpportunityMean": None,
        "oneGameSpike": False,
        "overtimeTrigger": False,
        "hotShootingTrigger": False,
        "teammateAbsenceOpening": False,
        "starterEvidenceAvailable": False,
        "anchorKind": "block_start",
        "fixedThroughDate": None,
    }
    row.update(extra)
    return row


def _add_game(
    cases: list[dict],
    outcomes: dict[str, dict],
    *,
    player: str,
    target: str,
    game: str,
    minutes: float,
    block: str,
    season: str,
    base_extra: dict | None = None,
    primary_extra: dict | None = None,
    build_cases: bool = True,
) -> None:
    outcome_id = f"{target}|{game}|{player}"
    outcomes[outcome_id] = _outcome_record(
        outcome_id, player, target, game, minutes, season
    )
    if not build_cases:
        return
    target_day = date.fromisoformat(target)
    for lead in (1, 3, 7):
        origin_day = target_day - timedelta(days=lead)
        origin = f"{origin_day.isoformat()}T12:00:00+00:00"
        case_id = f"{origin}|{target}|{player}|{game}"
        extra = dict(base_extra or {})
        if lead == 1 and primary_extra:
            extra.update(primary_extra)
        cases.append(
            _case_row(
                case_id=case_id,
                outcome_id=outcome_id,
                origin=origin,
                target=target,
                game=game,
                player=player,
                block=block,
                season=season,
                lead=lead,
                **extra,
            )
        )


def _build_fixture(root: Path) -> dict:
    cases: list[dict] = []
    outcomes: dict[str, dict] = {}

    # Role-expansion player B: trigger 2026-01-18 (played, no prepared cases);
    # five primary-lead target games after it with roleForecastIndex 1..5.
    _add_game(
        cases,
        outcomes,
        player="B",
        target="2026-01-18",
        game="gB0",
        minutes=30.0,
        block="confirmation",
        season="2025",
        build_cases=False,
    )
    role_minutes = {
        "2026-01-20": 22.0,
        "2026-01-21": 23.0,
        "2026-01-22": 21.0,
        "2026-01-23": 24.0,
        "2026-01-24": 25.0,
    }
    role_primary = {
        "roleChange": True,
        "roleDirection": "expansion",
        "roleForecastIndex": None,  # replaced per game
        "roleTriggerDate": "2026-01-18",
        "roleTriggerType": "minutes_jump_up",
        "roleTriggerTypes": ["minutes_jump_up"],
        "roleTrailingMinutesMean": 20.0,
        "roleTrailingOpportunityMean": 13.0,
        "stableRole": False,
    }
    for index, (target, minutes) in enumerate(role_minutes.items(), start=1):
        primary = dict(role_primary)
        primary["roleForecastIndex"] = index
        _add_game(
            cases,
            outcomes,
            player="B",
            target=target,
            game=f"gB{index}",
            minutes=minutes,
            block="confirmation",
            season="2025",
            base_extra={"stableRole": True},
            primary_extra=primary,
        )

    # Rookie player A: debut plus early buckets 1..5.
    rookie_minutes = [26.0, 27.0, 25.0, 28.0, 26.0, 27.0]
    for bucket, (target, minutes) in enumerate(
        zip(
            ["2026-01-20", "2026-01-21", "2026-01-22",
             "2026-01-23", "2026-01-24", "2026-01-25"],
            rookie_minutes,
        )
    ):
        _add_game(
            cases,
            outcomes,
            player="A",
            target=target,
            game=f"gA{bucket}",
            minutes=minutes,
            block="confirmation",
            season="2025",
            base_extra={
                "trueRookie": True,
                "firstSeasonYear": 2025,
                "priorVerifiedAppearances": bucket,
                "earlyBucket": bucket,
                "debut": bucket == 0,
                "earlyRookie": True,
                "sustainedOpeningStart": True,
                "stableRole": False,
            },
        )

    # Injury-return player C: h0..h5 in final validation.
    for horizon, minutes in enumerate([20.0, 21.0, 22.0, 23.0, 21.0, 22.0]):
        target = (date(2026, 11, 2) + timedelta(days=horizon)).isoformat()
        _add_game(
            cases,
            outcomes,
            player="C",
            target=target,
            game=f"gC{horizon}",
            minutes=minutes,
            block="final_validation",
            season="2026",
            base_extra={
                "injuryReturn": True,
                "absenceEpisodeId": "absC",
                "returnHorizon": horizon,
                "absenceLengthGames": 2,
                "absenceLengthBucket": "2-3",
                "stableRole": False,
            },
        )

    # Controls / stable-role player D: three games in final validation, plus
    # a warm-up game that must be excluded from scored eligibility.
    control_flags = [
        {"oneGameSpike": True},
        {"overtimeTrigger": True},
        {"hotShootingTrigger": True, "teammateAbsenceOpening": True},
    ]
    for index, (target, minutes) in enumerate(
        zip(["2026-11-10", "2026-11-11", "2026-11-12"], [21.0, 22.0, 23.0])
    ):
        extra = {"stableRole": True}
        extra.update(control_flags[index])
        _add_game(
            cases,
            outcomes,
            player="D",
            target=target,
            game=f"gD{index}",
            minutes=minutes,
            block="final_validation",
            season="2026",
            base_extra=extra,
        )
    _add_game(
        cases,
        outcomes,
        player="D",
        target="2025-11-10",
        game="gWarm",
        minutes=20.0,
        block="warmup",
        season="2025",
        build_cases=True,
    )

    # Per-case actuals from the shared grader helper.
    actual_by_outcome = {}
    for outcome_id, outcome in outcomes.items():
        actual, minutes, state, _reason = grade._outcome_state(outcome)
        actual_by_outcome[outcome_id] = (
            float(actual) if actual is not None else None,
            minutes,
            state,
        )

    # Build predictions on the prepared-case order.
    n = len(cases)
    case_ids = np.asarray([case["caseId"] for case in cases], dtype=str)
    blocks = np.asarray([case["block"] for case in cases], dtype=str)
    fpts_offsets = {
        "hmm_current": 1.0,
        "hmm_role_off": 1.2,
        "hmm_dispersion": 1.0,
        "recent_workload": 1.1,
        "pooled_fixed": 1.5,
        "online_update": 0.5,
    }
    pointer = 0
    arrays: dict[str, np.ndarray] = {}
    for arm_index, arm in enumerate(grade.ARMS):
        mean_minutes = np.empty(n)
        mean_fpts = np.empty(n)
        present = np.ones(n, dtype=bool)
        for index, case in enumerate(cases):
            actual_fpts, actual_minutes, _state = actual_by_outcome[case["outcomeId"]]
            player = case["playerId"]
            lead = int(case["leadOffsetDays"])
            bucket = case.get("earlyBucket")
            horizon = case.get("returnHorizon")
            role_index = case.get("roleForecastIndex")
            minutes_mean = actual_minutes + {
                "hmm_current": 0.5,
                "hmm_role_off": -0.5,
                "hmm_dispersion": 0.5,
                "recent_workload": 0.2,
                "pooled_fixed": -6.0,
                "online_update": 0.5,
            }[arm]
            if arm == "pooled_fixed":
                minutes_mean = 20.0
            if player == "B" and lead == 1 and role_index is not None:
                if arm == "online_update":
                    minutes_mean = 26.0
                elif arm in ("hmm_current", "hmm_dispersion", "hmm_role_off"):
                    minutes_mean = 21.0
                elif arm == "recent_workload":
                    minutes_mean = 22.0
            if player == "A" and lead == 1 and bucket is not None and bucket >= 1:
                if arm == "online_update":
                    minutes_mean = 28.0
            if player == "C" and lead == 1 and horizon is not None:
                if arm == "online_update":
                    minutes_mean = 24.0
            if player == "B" and lead == 1 and role_index is not None:
                if arm == "pooled_fixed":
                    minutes_mean = 20.0
            mean_minutes[index] = minutes_mean
            mean_fpts[index] = actual_fpts + fpts_offsets[arm]
            if arm == "online_update" and player == "A" and lead == 3:
                present[index] = False
        rng = np.random.default_rng(20261230 + arm_index)
        score_draws = rng.normal(
            mean_fpts[:, None], 6.0, size=(n, DRAW_COUNT)
        )
        minutes_draws = np.clip(
            rng.normal(mean_minutes[:, None], 4.0, size=(n, DRAW_COUNT)),
            0.5,
            58.0,
        )
        arrays[f"{arm}_scoreDraws"] = score_draws
        arrays[f"{arm}_minutesDraws"] = minutes_draws
        arrays[f"{arm}_present"] = present
        arrays[f"{arm}_status"] = np.asarray(
            ["usable" if value else "unavailable" for value in present], dtype=str
        )
        arrays[f"{arm}_forecastBasis"] = np.asarray(
            ["assumes_playing" if value else "unavailable" for value in present],
            dtype=str,
        )
        box = dict(BOX)
        actual_opp = {
            "fga": box["fga"],
            "fg3a": box["fg3a"],
            "fta": box["fta"],
            "ast": box["ast"],
            "reb": box["oreb"] + box["dreb"],
            "stl": box["stl"],
            "blk": box["blk"],
            "tov": box["tov"],
        }
        for channel, value in actual_opp.items():
            forecast = max(0.0, float(value) - 1.0)
            arrays[f"{arm}_{channel}Mean"] = np.full(n, forecast)
            arrays[f"{arm}_{channel}Median"] = np.full(n, forecast)
        pointer = index
    # Shuffle prediction rows so the grader must join by caseId.
    order = np.random.default_rng(4242).permutation(n)
    payload = {
        "caseIds": case_ids[order],
        "block": blocks[order],
    }
    for key, value in arrays.items():
        payload[key] = value[order]
    predictions_path = root / "predictions.npz"
    np.savez_compressed(predictions_path, **payload)

    cases_path = root / "cases.jsonl.gz"
    outcomes_path = root / "outcomes.jsonl.gz"
    with gzip.open(cases_path, "wt", encoding="utf-8") as handle:
        for row in cases:
            handle.write(json.dumps(row) + "\n")
    with gzip.open(outcomes_path, "wt", encoding="utf-8") as handle:
        for row in outcomes.values():
            handle.write(json.dumps(row) + "\n")
    freeze_path = root / "freeze.json"
    freeze_path.write_text(
        json.dumps(
            {
                "freezeId": "synthetic-task2-freeze",
                "schemaVersion": "test-freeze-1",
                "createdAtUtc": "2026-01-01T00:00:00+00:00",
                "planSha256": "0" * 64,
                "confirmationOutcomesOpened": False,
                "labels": {
                    "retrospective": True,
                    "authoritative": False,
                    "activationAllowed": False,
                },
            }
        ),
        encoding="utf-8",
    )
    return {
        "cases": cases,
        "outcomes": outcomes,
        "case_ids": case_ids,
        "blocks": blocks,
        "predictions": predictions_path,
        "cases_path": cases_path,
        "outcomes_path": outcomes_path,
        "freeze_path": freeze_path,
        "n": n,
        "order": order,
        "actual_by_outcome": actual_by_outcome,
    }


class EndToEndTests(unittest.TestCase):
    def test_synthetic_scorecard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = _build_fixture(root)
            output_dir = root / "scorecard"
            argv = [
                "--cases", str(fixture["cases_path"]),
                "--outcomes", str(fixture["outcomes_path"]),
                "--episodes", str(root / "missing-episodes.jsonl.gz"),
                "--predictions", str(fixture["predictions"]),
                "--freeze", str(fixture["freeze_path"]),
                "--output-dir", str(output_dir),
            ]
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                code = grade.main(argv)
            self.assertEqual(code, 0)
            summary = json.loads(captured.getvalue())
            self.assertEqual(summary["status"], "ok")
            scorecard_path = output_dir / "scorecard.json"
            labels_path = output_dir / "case-labels.jsonl.gz"
            tables_path = output_dir / "tables.md"
            self.assertTrue(scorecard_path.exists())
            self.assertTrue(labels_path.exists())
            self.assertTrue(tables_path.exists())
            scorecard = json.loads(scorecard_path.read_text(encoding="utf-8"))
            for section in (
                "metadata", "coverage", "headline", "paired", "cohorts",
                "earlyResponse", "falseBreakout", "gateStatus", "reproduction",
            ):
                self.assertIn(section, scorecard)
            metadata = scorecard["metadata"]
            self.assertEqual(metadata["schemaVersion"], "online-role-updates-scorecard-1")
            self.assertFalse(metadata["labels"]["authoritative"])
            self.assertFalse(metadata["labels"]["activationAllowed"])
            self.assertFalse(metadata["labels"]["testOutcomesUsedForTuning"])
            self.assertTrue(metadata["labels"]["testOutcomesUsedForTuningByBlock"]["development"])
            self.assertFalse(
                metadata["labels"]["testOutcomesUsedForTuningByBlock"]["confirmation"]
            )
            self.assertFalse(
                metadata["labels"]["testOutcomesUsedForTuningByBlock"]["final_validation"]
            )
            self.assertTrue(metadata["freeze"]["present"])
            self.assertEqual(
                metadata["freeze"]["sha256"],
                _sha256(fixture["freeze_path"]),
            )
            self.assertEqual(
                metadata["inputs"]["predictions"]["sha256"],
                _sha256(fixture["predictions"]),
            )
            self.assertTrue(metadata["warnings"])
            coverage = scorecard["coverage"]
            # 60 scored cases + 3 warm-up cases; warm-up is excluded.
            self.assertEqual(coverage["eligibility"]["inputCases"], 63)
            self.assertEqual(coverage["eligibility"]["eligibleCases"], 60)
            self.assertEqual(coverage["eligibility"]["warmupCasesExcluded"], 3)
            self.assertEqual(coverage["byBlock"]["confirmation"]["eligibleCases"], 33)
            self.assertEqual(
                coverage["byBlock"]["final_validation"]["eligibleCases"], 27
            )
            self.assertEqual(
                coverage["byBlock"]["confirmation"]["authoritativePlayed"], 33
            )
            self.assertEqual(
                coverage["byBlock"]["final_validation"]["authoritativePlayed"], 27
            )
            # online_update is unavailable for 6 player-A lead-3 cases.
            self.assertEqual(
                coverage["overall"]["perArm"]["online_update"]["usableCases"], 54
            )
            self.assertEqual(
                coverage["overall"]["perArm"]["hmm_current"]["usableCases"], 60
            )
            self.assertEqual(
                coverage["overall"]["perArm"]["online_update"]["unavailableCases"], 6
            )
            headline = scorecard["headline"]
            self.assertEqual(
                headline["byBlock"]["confirmation"]["counts"]["cases"], 27
            )
            self.assertEqual(
                headline["byBlock"]["final_validation"]["counts"]["cases"], 27
            )
            self.assertEqual(headline["byBlock"]["confirmation"]["counts"]["distinctOutcomes"], 11)
            for arm in grade.ARMS:
                arm_metrics = headline["byBlock"]["confirmation"]["arms"][arm]
                self.assertTrue(math.isfinite(arm_metrics["fpts"]["crps"]))
                self.assertTrue(
                    math.isfinite(arm_metrics["minutes"]["minutesMedianMae"])
                )
                self.assertEqual(
                    arm_metrics["opportunity"]["channels"],
                    ["fga", "fg3a", "fta", "ast"],
                )
                self.assertIsNotNone(
                    arm_metrics["opportunity"]["medianAbsoluteError"]["fga"]
                )
                self.assertIsNotNone(
                    arm_metrics["opportunity"]["perMinuteAbsoluteError"]["fga"]
                )
                self.assertGreater(
                    arm_metrics["opportunity"]["perMinuteCases"], 0
                )
            paired = scorecard["paired"]["byBlock"]["confirmation"]
            self.assertEqual(
                set(paired["contrasts"]),
                {
                    "hmm_role_off_minus_hmm_current",
                    "hmm_dispersion_minus_hmm_current",
                    "recent_workload_minus_hmm_current",
                    "pooled_fixed_minus_hmm_current",
                    "online_update_minus_hmm_current",
                    "online_update_minus_pooled_fixed",
                },
            )
            for contrast in paired["contrasts"].values():
                self.assertIn("weekBlock", contrast)
                self.assertIn("playerCluster", contrast)
                self.assertEqual(contrast["weekBlock"]["replicates"], 2000)
                self.assertEqual(contrast["weekBlock"]["seed"], SEED)
                self.assertIn("crps", contrast["weekBlock"]["metrics"])
                self.assertIn("minutesMedianMae", contrast["weekBlock"]["metrics"])
                self.assertIn("meanBrier", contrast["weekBlock"]["metrics"])
                self.assertIn("coverage_80", contrast["weekBlock"]["metrics"])
            # Cohorts: build the full list for each block; claimability enforced.
            for block in grade.BLOCKS:
                self.assertEqual(
                    set(scorecard["cohorts"]["byBlock"][block]),
                    set(grade.COHORT_ORDER),
                )
            self.assertEqual(
                scorecard["cohorts"]["byBlock"]["confirmation"]["roleExpansion"][
                    "counts"
                ]["cases"],
                5,
            )
            self.assertFalse(
                scorecard["cohorts"]["byBlock"]["confirmation"]["roleExpansion"][
                    "claimability"
                ]["claimableSubgroup"]
            )
            self.assertEqual(
                scorecard["cohorts"]["byBlock"]["confirmation"]["debut"]["counts"][
                    "cases"
                ],
                2,
            )
            self.assertEqual(
                scorecard["cohorts"]["byBlock"]["confirmation"]["early1to5"][
                    "counts"
                ]["cases"],
                10,
            )
            self.assertEqual(
                scorecard["cohorts"]["byBlock"]["confirmation"]["debut"][
                    "eligible"
                ]["cases"],
                3,
            )
            self.assertEqual(
                scorecard["cohorts"]["byBlock"]["confirmation"]["early1to5"][
                    "eligible"
                ]["cases"],
                15,
            )
            self.assertEqual(
                scorecard["cohorts"]["byBlock"]["final_validation"][
                    "absenceLength2to3"
                ]["counts"]["cases"],
                18,
            )
            self.assertEqual(
                scorecard["cohorts"]["byBlock"]["final_validation"]["returnH0"][
                    "counts"
                ]["cases"],
                3,
            )
            early = scorecard["earlyResponse"]
            online_role = early["byBlock"]["confirmation"]["role"]["expansion"][
                "arms"
            ]["online_update"]
            self.assertEqual(online_role["episodesDefined"], 1)
            self.assertEqual(online_role["metWithin5"], 1)
            self.assertEqual(online_role["medianUpdatesToCriterion"], 1.0)
            self.assertEqual(online_role["medianElapsedDays"], 1.0)
            current_role = early["byBlock"]["confirmation"]["role"]["expansion"][
                "arms"
            ]["hmm_current"]
            self.assertEqual(current_role["metWithin5"], 0)
            self.assertEqual(current_role["censoredByH5"], 1)
            online_rookie = early["byBlock"]["confirmation"]["rookies"]["arms"][
                "online_update"
            ]
            self.assertEqual(online_rookie["evaluablePlayers"], 1)
            self.assertEqual(online_rookie["metWithin5"], 1)
            self.assertEqual(online_rookie["medianUpdatesToCriterion"], 1.0)
            pooled_rookie = early["byBlock"]["confirmation"]["rookies"]["arms"][
                "pooled_fixed"
            ]
            self.assertEqual(pooled_rookie["metWithin5"], 0)
            self.assertEqual(pooled_rookie["censoredByBucket5"], 1)
            online_return = early["byBlock"]["final_validation"]["returns"][
                "arms"
            ]["online_update"]
            self.assertEqual(online_return["metByH5"], 1)
            self.assertEqual(online_return["medianFirstHorizonMet"], 0.0)
            pooled_return = early["byBlock"]["final_validation"]["returns"][
                "arms"
            ]["pooled_fixed"]
            self.assertEqual(pooled_return["metByH5"], 0)
            self.assertEqual(pooled_return["censoredByH5"], 1)
            fb = scorecard["falseBreakout"]["byBlock"]["confirmation"][
                "caseLevel"
            ]["roleExpansion"]["allLeads"]["all"]["arms"]["online_update"]
            self.assertEqual(fb["eligibleCases"], 5)
            self.assertEqual(fb["upwardRevisionCases"], 5)
            self.assertEqual(fb["falseBreakoutCases"], 3)
            self.assertAlmostEqual(fb["falseBreakoutRateAmongUpward"], 0.6)
            episodes = scorecard["falseBreakout"]["byBlock"]["confirmation"][
                "episodes"
            ]["expansion"]
            self.assertEqual(episodes["arms"]["online_update"]["episodesTotal"], 1)
            self.assertEqual(
                episodes["arms"]["online_update"]["episodesWithUpwardRevision"], 1
            )
            self.assertEqual(
                episodes["arms"]["online_update"]["followupEvaluableEpisodes"], 1
            )
            self.assertEqual(
                episodes["arms"]["online_update"]["falsePositiveEpisodes"], 1
            )
            self.assertEqual(
                episodes["arms"]["online_update"]["sustainedEpisodes"], 0
            )
            self.assertEqual(episodes["episodes"][0]["followup"]["followupPlayedGames"], 5)
            gate = scorecard["gateStatus"]
            self.assertFalse(gate["activationAllowed"])
            self.assertEqual(gate["candidateArms"], ["hmm_dispersion", "online_update"])
            self.assertEqual(gate["arms"]["hmm_current"]["role"], "baseline")
            self.assertEqual(gate["arms"]["hmm_role_off"]["role"], "control")
            self.assertFalse(gate["arms"]["hmm_role_off"]["candidate"])
            self.assertTrue(gate["prerequisites"]["freezePresent"])
            for arm in ("hmm_dispersion", "online_update"):
                payload = gate["arms"][arm]
                self.assertTrue(payload["candidate"])
                # Tiny synthetic sample: sample minima fail -> inconclusive.
                self.assertEqual(
                    payload["blocks"]["confirmation"]["status"], "inconclusive"
                )
                self.assertEqual(
                    payload["blocks"]["final_validation"]["status"], "inconclusive"
                )
                self.assertFalse(payload["earnsProspectiveTest"])
                self.assertIn("sampleMinimaBlock", payload["blocks"]["confirmation"]["checks"])
            # Case labels.
            with gzip.open(labels_path, "rt", encoding="utf-8") as handle:
                label_rows = [json.loads(line) for line in handle]
            self.assertEqual(len(label_rows), 63)
            by_case = {row["caseId"]: row for row in label_rows}
            role_case = next(
                row for row in label_rows
                if row["playerId"] == "B" and row["leadOffsetDays"] == 1
            )
            self.assertEqual(role_case["roleEpisodeKey"], "B|2026-01-18|expansion")
            self.assertEqual(role_case["roleForecastIndex"], 1)
            self.assertTrue(role_case["online_updateUsable"])
            warm_case = next(row for row in label_rows if row["block"] == "warmup")
            self.assertFalse(warm_case["eligible"])
            self.assertIn("block_not_scored", warm_case["eligibilityReasons"])
            absent_case = next(
                row for row in label_rows
                if row["playerId"] == "A" and row["leadOffsetDays"] == 3
            )
            self.assertFalse(absent_case["online_updateUsable"])
            self.assertEqual(absent_case["online_updateStatus"], "unavailable")
            self.assertEqual(absent_case["online_updateForecastBasis"], "unavailable")
            # Tables and reproduction hashes.
            tables_text = tables_path.read_text(encoding="utf-8")
            for heading in (
                "## Coverage", "## Headline", "## Paired differences",
                "## Cohorts", "## Early response",
                "## False breakout / overreaction", "## Gate status",
            ):
                self.assertIn(heading, tables_text)
            self.assertIn("activationAllowed=false", tables_text)
            reproduction = scorecard["reproduction"]
            self.assertIn("commands", reproduction)
            self.assertEqual(
                reproduction["outputs"]["caseLabels"]["sha256"],
                _sha256(labels_path),
            )
            self.assertEqual(
                reproduction["outputs"]["tables"]["sha256"],
                _sha256(tables_path),
            )
            self.assertIsNone(reproduction["outputs"]["scorecard"]["sha256"])

            # Missing npz block array: join block from cases and warn.
            with np.load(fixture["predictions"], allow_pickle=False) as data:
                payload_without_block = {
                    key: data[key] for key in data.files if key != "block"
                }
            predictions_no_block = root / "predictions-no-block.npz"
            np.savez_compressed(predictions_no_block, **payload_without_block)
            output_dir_2 = root / "scorecard-no-block"
            captured_2 = io.StringIO()
            with contextlib.redirect_stdout(captured_2):
                code_2 = grade.main(
                    [
                        "--cases", str(fixture["cases_path"]),
                        "--outcomes", str(fixture["outcomes_path"]),
                        "--episodes", str(root / "missing-episodes.jsonl.gz"),
                        "--predictions", str(predictions_no_block),
                        "--freeze", str(fixture["freeze_path"]),
                        "--output-dir", str(output_dir_2),
                    ]
                )
            self.assertEqual(code_2, 0)
            scorecard_2 = json.loads(
                (output_dir_2 / "scorecard.json").read_text(encoding="utf-8")
            )
            self.assertTrue(
                any(
                    "lacks block array" in warning
                    for warning in scorecard_2["metadata"]["warnings"]
                )
            )
            self.assertEqual(
                scorecard_2["headline"]["byBlock"]["confirmation"]["counts"]["cases"],
                27,
            )
            self.assertEqual(
                scorecard_2["headline"]["byBlock"]["final_validation"]["counts"]["cases"],
                27,
            )


if __name__ == "__main__":
    unittest.main()
