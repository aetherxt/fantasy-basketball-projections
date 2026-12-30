"""Offline fixture tests for the Task 2 origin-aware cohort labels.

All inputs are synthetic dicts; no database, dataset or network access is
used.  Run from the project root with either::

    PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python -m unittest \
        tests.test_online_cohorts -v

or through the package-qualified compatibility path if a symlink is added
under ``fantasy_projections/``.
"""
from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from model import online_cohorts as oc


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def played_row(
    *,
    player="p1",
    day="2025-11-01",
    game="g1",
    minutes=20.0,
    fga=8,
    fgm=4,
    fg3m=1,
    fg3a=3,
    fta=2,
    ast=2,
    team="T1",
    starter=False,
    status="played",
):
    return {
        "player": player,
        "game": game,
        "date": day,
        "team": team,
        "min": minutes,
        "fga": fga,
        "fgm": fgm,
        "fg3m": fg3m,
        "fg3a": fg3a,
        "fta": fta,
        "ast": ast,
        "starter": starter,
        "status": status,
    }


def series(
    minutes_list,
    *,
    player="p1",
    start_day=date(2025, 11, 1),
    step_days=2,
    fga=8,
    fgm=4,
    fg3m=1,
    fta=2,
    ast=2,
    team="T1",
    starter=False,
):
    rows = []
    for index, minutes in enumerate(minutes_list):
        day = date.fromordinal(start_day.toordinal() + step_days * index).isoformat()
        rows.append(
            played_row(
                player=player,
                day=day,
                game=f"g{index + 1}",
                minutes=minutes,
                fga=fga,
                fgm=fgm,
                fg3m=fg3m,
                fta=fta,
                ast=ast,
                team=team,
                starter=starter,
            )
        )
    return rows


def outcomes_for_game(rows):
    """Convert compact outcome dicts into the keys control helpers read."""
    return [
        {
            "playerId": player,
            "team": team,
            "positiveMinutes": played,
            "playedVerified": played,
            "minutes": 30.0 if played else None,
        }
        for player, team, played in rows
    ]


# ---------------------------------------------------------------------------
# Season year, rookie/debut bucketing and bios
# ---------------------------------------------------------------------------


class SeasonAndBioTests(unittest.TestCase):
    def test_season_year_cutoff_july_first(self):
        self.assertEqual(oc.season_year_for_date("2025-10-21"), "2025")
        self.assertEqual(oc.season_year_for_date("2026-01-15"), "2025")
        self.assertEqual(oc.season_year_for_date("2026-06-30"), "2025")
        self.assertEqual(oc.season_year_for_date("2026-07-01"), "2026")
        self.assertEqual(oc.season_year_for_date("2026-12-28"), "2026")
        self.assertEqual(oc.season_year_for_date("2025-07-01T12:00:00+00:00"), "2025")

    def test_block_boundaries(self):
        self.assertEqual(oc.block_for_date("2025-10-21"), "warmup")
        self.assertEqual(oc.block_for_date("2025-11-21"), "warmup")
        self.assertEqual(oc.block_for_date("2025-11-22"), "development")
        self.assertEqual(oc.block_for_date("2026-01-15"), "development")
        self.assertEqual(oc.block_for_date("2026-01-16"), "confirmation")
        self.assertEqual(oc.block_for_date("2026-04-15"), "confirmation")
        self.assertIsNone(oc.block_for_date("2026-04-16"))
        self.assertIsNone(oc.block_for_date("2026-10-20"))
        self.assertEqual(oc.block_for_date("2026-10-21"), "final_validation")
        self.assertEqual(oc.block_for_date("2026-12-15"), "final_validation")
        self.assertEqual(oc.block_for_date("2026-12-16"), "diagnostic")
        self.assertEqual(oc.block_for_date("2026-12-28"), "diagnostic")
        self.assertEqual(oc.block_prior_fit_date("development"), "2025-11-15")
        self.assertEqual(oc.block_prior_fit_date("diagnostic"), "2026-12-09")
        self.assertIsNone(oc.block_prior_fit_date("warmup"))

    def test_bio_labels_first_season_and_from_year_fallback(self):
        bios = {
            "p_rookie": {"playerId": "p_rookie", "firstSeasonYear": 2025},
            "p_fallback": {
                "playerId": "p_fallback",
                "firstSeasonYear": None,
                "fromYear": 2026,
                "draftYear": 2026,
            },
            "p_vet": {"playerId": "p_vet", "firstSeasonYear": 2015},
            "p_missing_fields": {"playerId": "p_missing_fields", "firstSeasonYear": None, "fromYear": None},
            "p_gleague_redirect": {
                "playerId": "p_gleague_redirect",
                "error": "__NEXT_DATA__ player.info missing",
                "errorKind": "no_player_info",
                "firstSeasonYear": 2024,
            },
        }
        # 2025-26 season: a 2025 first season is a true rookie.
        labels = oc.bio_labels(bios, "p_rookie", "2026-01-15")
        self.assertTrue(labels["bioAvailable"])
        self.assertEqual(labels["firstSeasonYear"], 2025)
        self.assertEqual(labels["firstSeasonYearSource"], "firstSeasonYear")
        self.assertTrue(labels["trueRookie"])
        # Same player in the following season is no longer a true rookie.
        self.assertFalse(oc.bio_labels(bios, "p_rookie", "2026-11-01")["trueRookie"])
        # fromYear fallback resolves the 2026 class.
        fallback = oc.bio_labels(bios, "p_fallback", "2026-11-01")
        self.assertTrue(fallback["bioAvailable"])
        self.assertEqual(fallback["firstSeasonYear"], 2026)
        self.assertEqual(fallback["firstSeasonYearSource"], "fromYear")
        self.assertTrue(fallback["trueRookie"])
        # Before the season falls back to the prior season year, so no.
        self.assertFalse(oc.bio_labels(bios, "p_fallback", "2026-01-15")["trueRookie"])
        # Veteran is never a true rookie in the replay window.
        self.assertFalse(oc.bio_labels(bios, "p_vet", "2026-01-15")["trueRookie"])
        # Missing fields / error / absent records degrade gracefully.
        for player in ("p_missing_fields", "p_gleague_redirect", "not_in_file"):
            label = oc.bio_labels(bios, player, "2026-01-15")
            self.assertFalse(label["bioAvailable"])
            self.assertFalse(label["trueRookie"])
            self.assertIsNone(label["firstSeasonYear"])
        # No bio at all -> same graceful defaults.
        self.assertFalse(oc.bio_labels({}, "p_rookie", "2026-01-15")["bioAvailable"])

    def test_early_bucket_and_debut(self):
        self.assertEqual(oc.early_bucket(True, 0), 0)
        self.assertEqual(oc.early_bucket(True, 1), 1)
        self.assertEqual(oc.early_bucket(True, 5), 5)
        self.assertIsNone(oc.early_bucket(True, 6))
        self.assertIsNone(oc.early_bucket(False, 0))
        self.assertIsNone(oc.early_bucket(True, None))

    def test_sustained_opening_start(self):
        def rows(starts):
            return [{"starter": value} for value in starts]

        self.assertIsNone(oc.sustained_opening_start(rows([True, True])))
        self.assertTrue(oc.sustained_opening_start(rows([True, True, True])))
        self.assertFalse(oc.sustained_opening_start(rows([True, True, False])))
        self.assertTrue(
            oc.sustained_opening_start(rows([True, False, True, True, False, True]))
        )
        self.assertFalse(oc.sustained_opening_start(rows([True, False, False])))
        self.assertFalse(
            oc.sustained_opening_start(rows([True, True, False, False, False, True]))
        )
        # 3 or 4 career rows use all available first rows.
        self.assertTrue(oc.sustained_opening_start(rows([True, True, True, False])))
        self.assertFalse(oc.sustained_opening_start(rows([True, False, False, False])))

    def test_load_bios_degrades_and_reads_gzip(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = oc.load_bios(Path(tmp) / "does-not-exist")
            self.assertEqual(missing[0], {})
            self.assertIsNone(missing[1])
            self.assertFalse(missing[2]["biosFound"])
            # Now write a real gz + manifest.
            directory = Path(tmp) / "bios"
            directory.mkdir()
            with gzip.open(directory / "bios.jsonl.gz", "wt", encoding="utf-8") as handle:
                handle.write(json.dumps({"playerId": "1", "firstSeasonYear": 2025}) + "\n")
                handle.write(json.dumps({"playerId": "2", "firstSeasonYear": None, "fromYear": 2026}) + "\n")
            (directory / "manifest.json").write_text(
                json.dumps({"counts": {"ok": 2}, "failedPlayers": []}), encoding="utf-8"
            )
            bios, manifest, coverage = oc.load_bios(directory)
            self.assertEqual(len(bios), 2)
            self.assertEqual(manifest["counts"]["ok"], 2)
            self.assertTrue(coverage["biosFound"])
            summary = oc.bios_coverage(bios, manifest)
            self.assertEqual(summary["resolved"], 2)
            self.assertEqual(summary["fromYearFallback"], 1)
            self.assertEqual(summary["fromYearFallbackPlayerIds"], ["2"])


# ---------------------------------------------------------------------------
# Role triggers
# ---------------------------------------------------------------------------


class RoleTriggerTests(unittest.TestCase):
    def test_minutes_jump_up_and_forecast_index(self):
        # 8 baseline games at 20 minutes, then a 30-minute game.
        rows = oc.normalize_played_rows(series([20.0] * 8 + [30.0]))
        summary = oc.role_event_summary(rows)
        self.assertTrue(summary["roleChange"])
        self.assertEqual(summary["roleForecastIndex"], 1)
        self.assertEqual(summary["roleTriggerTypes"], ["minutes_jump_up"])
        self.assertEqual(summary["roleTriggerType"], "minutes_jump_up")
        self.assertEqual(summary["roleDirection"], "expansion")
        self.assertEqual(summary["roleTriggerDate"], rows[-1]["date"])
        self.assertAlmostEqual(summary["trailingMinutesMean"], 20.0)
        # prior-8 opportunity mean: fga 8 + 0.44*2 + 2 = 10.88
        self.assertAlmostEqual(summary["trailingOpportunityMean"], 10.88)
        # Trigger 5 player-games before the target (two intervening games) is
        # still in the cohort; six intervening games is outside it.
        rows3 = oc.normalize_played_rows(series([20.0] * 8 + [30.0, 20.0, 20.0]))
        summary3 = oc.role_event_summary(rows3)
        self.assertTrue(summary3["roleChange"])
        self.assertEqual(summary3["roleForecastIndex"], 3)
        rows7 = oc.normalize_played_rows(series([20.0] * 8 + [30.0] + [20.0] * 6))
        summary7 = oc.role_event_summary(rows7)
        self.assertFalse(summary7["roleChange"])
        self.assertEqual(summary7["latestForecastIndex"], 7)
        self.assertIsNone(summary7["roleForecastIndex"])
        self.assertIsNone(summary7["trailingMinutesMean"])

    def test_role_requires_eight_prior_played(self):
        # Trigger at index 5, only six played rows at the origin.
        rows = oc.normalize_played_rows(series([20.0] * 5 + [30.0]))
        summary = oc.role_event_summary(rows)
        self.assertIsNotNone(summary["latestEvent"])
        self.assertEqual(summary["latestForecastIndex"], 1)
        self.assertFalse(summary["roleChange"])
        self.assertIsNone(summary["roleForecastIndex"])

    def test_minutes_jump_down(self):
        rows = oc.normalize_played_rows(series([30.0] * 8 + [18.0]))
        summary = oc.role_event_summary(rows)
        self.assertTrue(summary["roleChange"])
        self.assertEqual(summary["roleTriggerTypes"], ["minutes_jump_down"])
        self.assertEqual(summary["roleDirection"], "contraction")
        self.assertAlmostEqual(summary["trailingMinutesMean"], 30.0)

    def test_opportunity_jump_up_relative_and_absolute(self):
        baseline = series(
            [30.0] * 8, fga=8, fta=2, ast=2
        )  # opp 10.88, rate 0.3627
        trigger = played_row(
            day="2025-11-17",
            game="g9",
            minutes=20.0,
            fga=14,
            fta=4,
            ast=6,
        )  # opp 21.76, rate 1.088
        rows = oc.normalize_played_rows(baseline + [trigger])
        summary = oc.role_event_summary(rows)
        self.assertTrue(summary["roleChange"])
        self.assertEqual(summary["roleTriggerTypes"], ["opportunity_jump_up"])
        self.assertEqual(summary["roleDirection"], "expansion")
        self.assertAlmostEqual(summary["trailingOpportunityMean"], 10.88)
        self.assertAlmostEqual(summary["trailingMinutesMean"], 30.0)

    def test_opportunity_relative_pass_but_absolute_guard_blocks(self):
        # Same prior-8 baseline (opp 10.88, rate 0.3627).  Trigger opp 12.88
        # is replaced by opp 13.76 (rate 0.5504), which clears rate*1.50
        # (0.5504 >= 0.5440) but not prior-8 opp mean + 3 (13.76 < 13.88),
        # so no opportunity trigger.
        baseline = series([30.0] * 8, fga=8, fta=2, ast=2)
        trigger = played_row(
            day="2025-11-17",
            game="g9",
            minutes=25.0,
            fga=10,
            fta=4,
            ast=2,
        )  # opp 13.76, rate 0.5504: clears 0.544 but below 10.88+3
        rows = oc.normalize_played_rows(baseline + [trigger])
        summary = oc.role_event_summary(rows)
        self.assertEqual(summary["events"], [])
        self.assertFalse(summary["roleChange"])

    def test_opportunity_jump_down(self):
        baseline = series([20.0] * 8, fga=12, fta=4, ast=4)  # opp 17.76, rate 0.888
        trigger = played_row(
            day="2025-11-17",
            game="g9",
            minutes=15.0,
            fga=4,
            fta=1,
            ast=2,
        )  # opp 6.44, rate 0.4293
        rows = oc.normalize_played_rows(baseline + [trigger])
        summary = oc.role_event_summary(rows)
        self.assertTrue(summary["roleChange"])
        self.assertEqual(summary["roleTriggerTypes"], ["opportunity_jump_down"])
        self.assertEqual(summary["roleDirection"], "contraction")

    def test_opportunity_absolute_guard_blocks_down(self):
        # Relative threshold passes (prior rate 0.444*0.60 = 0.2664; trigger
        # rate 6/25 = 0.24) but opp 6.0 is not at least three below the prior-8
        # mean opportunity count (8.88 - 3 = 5.88), so the guard blocks it.
        baseline = series([20.0] * 8, fga=6, fta=2, ast=2)
        trigger = played_row(
            day="2025-11-17",
            game="g9",
            minutes=25.0,
            fga=4,
            fta=0,
            ast=2,
        )  # opp 6.0, rate 0.24
        rows = oc.normalize_played_rows(baseline + [trigger])
        summary = oc.role_event_summary(rows)
        self.assertEqual(summary["events"], [])
        self.assertFalse(summary["roleChange"])

    def test_opportunity_minutes_floor(self):
        # Rate and absolute guards pass, but the trigger game has 12 minutes
        # (below the 15-minute floor for expansion).
        baseline = series([10.0] * 8, fga=4, fta=0, ast=2)  # opp 6.0, rate 0.6
        trigger = played_row(
            day="2025-11-17",
            game="g9",
            minutes=12.0,
            fga=8,
            fta=2,
            ast=2,
        )  # opp 10.88, rate 0.9067
        rows = oc.normalize_played_rows(baseline + [trigger])
        summary = oc.role_event_summary(rows)
        self.assertEqual(summary["events"], [])

    def test_starter_change_requires_starter_evidence(self):
        baseline = series([20.0] * 9, starter=False)
        trigger = played_row(day="2025-11-19", game="g10", minutes=20.0, starter=True)
        rows = oc.normalize_played_rows(baseline + [trigger])
        summary = oc.role_event_summary(rows)
        self.assertTrue(summary["roleChange"])
        self.assertEqual(summary["roleTriggerTypes"], ["starter_change"])
        self.assertEqual(summary["roleDirection"], "expansion")
        self.assertTrue(summary["starterEvidenceAvailable"])
        # A missing starter bool in the prior-8 window blocks starter_change.
        baseline_missing = series([20.0] * 9, starter=False)
        baseline_missing[-1]["starter"] = None
        rows_missing = oc.normalize_played_rows(baseline_missing + [trigger])
        summary_missing = oc.role_event_summary(rows_missing)
        self.assertEqual(summary_missing["events"], [])
        self.assertFalse(summary_missing["starterEvidenceAvailable"])
        # A non-bool starter on the trigger row also blocks it.
        trigger_missing = dict(trigger)
        trigger_missing["starter"] = None
        rows_trigger_missing = oc.normalize_played_rows(baseline + [trigger_missing])
        self.assertEqual(
            oc.role_event_summary(rows_trigger_missing)["events"], []
        )

    def test_no_trigger_and_not_played_rows_ignored(self):
        rows = oc.normalize_played_rows(series([20.0] * 9))
        summary = oc.role_event_summary(rows)
        self.assertEqual(summary["events"], [])
        self.assertFalse(summary["roleChange"])
        self.assertIsNone(summary["roleDirection"])
        self.assertEqual(summary["roleTriggerTypes"], [])
        # DNP rows and zero-minute rows never count as played rows.
        dnp = played_row(day="2025-11-20", game="g99", minutes=0.0, status="dnd")
        zero = played_row(day="2025-11-21", game="g100", minutes=0.0, status="played")
        self.assertEqual(oc.normalize_played_rows([dnp, zero]), [])
        rows_after = oc.normalize_played_rows(series([20.0] * 8) + [dnp, zero])
        self.assertEqual(len(rows_after), 8)

    def test_latest_event_direction_is_used(self):
        # An old expansion jump followed by a later contraction jump; the
        # latest event is the contraction and the forecast index is from it.
        minutes = [20.0] * 5 + [35.0] + [25.0] * 5 + [10.0]
        rows = oc.normalize_played_rows(series(minutes))
        summary = oc.role_event_summary(rows)
        self.assertTrue(summary["roleChange"])
        self.assertEqual(summary["roleForecastIndex"], 1)
        self.assertEqual(summary["roleTriggerTypes"], ["minutes_jump_down"])
        self.assertEqual(summary["roleDirection"], "contraction")
        self.assertEqual(summary["roleTriggerDate"], rows[-1]["date"])

    def test_prior5_baseline_floors(self):
        # minutes_jump_up needs a prior-5 mean of at least 12.
        rows = oc.normalize_played_rows(series([11.0] * 8 + [30.0]))
        self.assertEqual(oc.role_event_summary(rows)["events"], [])
        # minutes_jump_down needs a prior-5 mean of at least 24.
        rows = oc.normalize_played_rows(series([23.0] * 8 + [8.0]))
        self.assertEqual(oc.role_event_summary(rows)["events"], [])

    def test_opportunity_prior8_mean_floors(self):
        # prior-8 mean opportunity 3.0 is below the expansion floor of 6;
        # rate and absolute guards would otherwise pass.
        baseline = series([10.0] * 8, fga=2, fta=0, ast=1)  # opp 3.0, rate 0.3
        trigger = played_row(
            day="2025-11-17", game="g9", minutes=12.0, fga=8, fta=2, ast=2
        )  # opp 10.88, rate 0.9067
        rows = oc.normalize_played_rows(baseline + [trigger])
        self.assertEqual(oc.role_event_summary(rows)["events"], [])
        # prior-8 mean opportunity 7.0 is below the contraction floor of 8.
        baseline = series([10.0] * 8, fga=5, fta=0, ast=2)  # opp 7.0, rate 0.7
        trigger = played_row(
            day="2025-11-17", game="g9", minutes=15.0, fga=2, fta=0, ast=0
        )  # opp 2.0, rate 0.1333
        rows = oc.normalize_played_rows(baseline + [trigger])
        self.assertEqual(oc.role_event_summary(rows)["events"], [])


# ---------------------------------------------------------------------------
# Control flags
# ---------------------------------------------------------------------------


class ControlTests(unittest.TestCase):
    def test_one_game_spike_and_prior5_baseline(self):
        rows = oc.normalize_played_rows(series([20.0] * 5 + [30.0]))
        self.assertTrue(oc.one_game_spike(rows))
        control = oc.control_event_summary(rows, overtime_by_game={rows[-1]["gameId"]: 0})
        self.assertTrue(control["oneGameSpike"])
        self.assertEqual(control["controlTriggerTypes"], ["oneGameSpike"])
        self.assertAlmostEqual(control["controlTrailingMinutesMean"], 20.0)
        self.assertEqual(control["controlTriggerDate"], rows[-1]["date"])
        self.assertEqual(control["controlTriggerGameId"], rows[-1]["gameId"])
        # Only five played rows -> no prior-5 baseline, no spike.
        short = oc.normalize_played_rows(series([20.0] * 4 + [30.0]))
        self.assertFalse(oc.one_game_spike(short))

    def test_overtime_and_hot_shooting(self):
        rows = oc.normalize_played_rows(series([20.0] * 5 + [20.0]))
        trigger_game = rows[-1]["gameId"]
        control = oc.control_event_summary(rows, overtime_by_game={trigger_game: 2})
        self.assertTrue(control["overtimeTrigger"])
        self.assertFalse(control["hotShootingTrigger"])
        self.assertEqual(control["controlTriggerTypes"], ["overtimeTrigger"])
        hot = played_row(minutes=20.0, fga=12, fgm=8, fg3m=2)
        self.assertTrue(oc.hot_shooting_trigger(hot))  # 8/12 = 0.667
        three = played_row(minutes=20.0, fga=8, fgm=2, fg3m=4)
        self.assertTrue(oc.hot_shooting_trigger(three))
        cold = played_row(minutes=20.0, fga=12, fgm=7, fg3m=1)
        self.assertFalse(oc.hot_shooting_trigger(cold))  # 7/12 < 0.65
        low_volume = played_row(minutes=20.0, fga=9, fgm=8, fg3m=0)
        self.assertFalse(oc.hot_shooting_trigger(low_volume))  # fga < 10

    def test_teammate_absence_opening(self):
        trigger = {"playerId": "p1", "team": "T1", "date": "2025-11-10", "gameId": "g5"}
        game_outcomes = outcomes_for_game(
            [
                ("p1", "T1", True),
                ("p2", "T1", False),  # high-minute teammate DNP
                ("p3", "T2", False),  # other team, ignored
                ("p4", "T1", True),
            ]
        )
        prior = [
            {"gameId": f"h{i}", "date": f"2025-11-0{i}", "minutes": 30.0, "starter": False}
            for i in range(1, 6)
        ]
        self.assertTrue(
            oc.teammate_absence_opening(
                trigger, game_outcomes, {"p2": prior, "p4": prior}
            )
        )
        # Teammate's prior-5 mean below 28 -> no flag.
        low_prior = [dict(row, minutes=27.0) for row in prior]
        self.assertFalse(
            oc.teammate_absence_opening(
                trigger, game_outcomes, {"p2": low_prior, "p4": prior}
            )
        )
        # Fewer than five prior teammate rows -> no flag.
        self.assertFalse(
            oc.teammate_absence_opening(
                trigger, game_outcomes, {"p2": prior[:4], "p4": prior}
            )
        )
        # Teammate played the trigger game -> not a DNP.
        played_outcomes = outcomes_for_game(
            [("p1", "T1", True), ("p2", "T1", True)]
        )
        self.assertFalse(
            oc.teammate_absence_opening(trigger, played_outcomes, {"p2": prior})
        )
        # Teammate rows after the trigger game are not used as priors.
        future_only = [
            {"gameId": f"h{i}", "date": f"2025-11-1{i}", "minutes": 35.0, "starter": False}
            for i in range(1, 6)
        ]
        self.assertFalse(
            oc.teammate_absence_opening(trigger, game_outcomes, {"p2": future_only})
        )


# ---------------------------------------------------------------------------
# Absence episodes and origin state
# ---------------------------------------------------------------------------


def calendar_from_dates(dates, team="T1"):
    return [
        {"gameId": f"g{index + 1}", "date": day}
        for index, day in enumerate(dates)
    ]


ABSENCE_DATES = [
    "2025-11-01",
    "2025-11-03",
    "2025-11-05",
    "2025-11-07",
    "2025-11-09",
    "2025-11-11",
    "2025-11-13",
    "2025-11-15",
    "2025-11-17",
    "2025-11-19",
    "2025-11-21",
    "2025-11-23",
    "2025-11-25",
    "2025-11-27",
    "2025-11-29",
]


class AbsenceEpisodeTests(unittest.TestCase):
    def setUp(self):
        self.calendar = calendar_from_dates(ABSENCE_DATES)
        self.calendars = {("T1", "2025"): self.calendar}
        self.team_info = {
            ("p1", "2025"): {"team": "T1"},
            ("p2", "2025"): {"team": "T1"},
            ("p3", "2025"): {"team": "T1"},
            ("p4", "2025"): {"team": "T1"},
        }
        # p1: played g1,g2,g7,g8,g9,g11,g12,g13; absent g3,g4,g5.
        # p2: played g1,g2,g5,g6,g7,g10,g11,g12,g13,g14,g15; absent g3,g8,g9.
        # p3: played g1 only; absent g2,g3; never returns within 10 games.
        # p4: played g1; absent g14,g15 (season end).
        self.played = {
            "p1": {"g1", "g2", "g7", "g8", "g9", "g11", "g12", "g13"},
            "p2": {"g1", "g2", "g5", "g6", "g7", "g10", "g11", "g12", "g13", "g14", "g15"},
            "p3": {"g1"},
            "p4": {"g1"},
        }
        self.absent = {
            "p1": {"g3", "g4", "g5"},
            "p2": {"g3", "g8", "g9"},
            "p3": {"g2", "g3"},
            "p4": {"g14", "g15"},
        }
        self.played_dates = {
            player: sorted(
                ABSENCE_DATES[int(game[1:]) - 1]
                for game in games
            )
            for player, games in self.played.items()
        }
        result = oc.build_absence_episodes(
            self.calendars,
            self.absent,
            self.played,
            self.played_dates,
            self.team_info,
        )
        self.result = result
        self.by_id = {episode["episodeId"]: episode for episode in result["episodes"]}
        self.p1 = self.by_id["abs|p1|2025|2025-11-05|g3"]
        self.p2_early = self.by_id["abs|p2|2025|2025-11-05|g3"]
        self.p2_late = self.by_id["abs|p2|2025|2025-11-15|g8"]
        self.p3 = self.by_id["abs|p3|2025|2025-11-03|g2"]
        self.p4 = self.by_id["abs|p4|2025|2025-11-27|g14"]

    def test_buckets(self):
        for length, expected in [
            (1, "1"),
            (2, "2-3"),
            (3, "2-3"),
            (4, "4-7"),
            (7, "4-7"),
            (8, "8+"),
            (20, "8+"),
        ]:
            self.assertEqual(oc.absence_length_bucket(length), expected)
        self.assertIsNone(oc.absence_length_bucket(0))
        self.assertIsNone(oc.absence_length_bucket(None))

    def test_included_run_and_horizons(self):
        episode = self.p1
        self.assertTrue(episode["included"])
        self.assertTrue(episode["returnedWithinWindow"])
        self.assertEqual(episode["absenceLengthGames"], 3)
        self.assertEqual(episode["absenceLengthBucket"], "2-3")
        self.assertEqual(episode["runGameIds"], ["g3", "g4", "g5"])
        self.assertEqual(episode["firstMissedDate"], "2025-11-05")
        self.assertEqual(episode["lastMissedDate"], "2025-11-09")
        self.assertEqual(episode["priorPlayedDate"], "2025-11-03")
        self.assertEqual(episode["returnGameId"], "g7")
        self.assertEqual(episode["returnDate"], "2025-11-13")
        self.assertEqual(episode["interveningDnpGameIds"], ["g6"])
        self.assertEqual(
            episode["horizonGameIds"],
            ["g7", "g8", "g9", "g11", "g12", "g13"],
        )
        self.assertEqual(
            episode["horizonDates"],
            [
                "2025-11-13",
                "2025-11-15",
                "2025-11-17",
                "2025-11-21",
                "2025-11-23",
                "2025-11-25",
            ],
        )
        self.assertEqual(episode["horizonCount"], 6)
        self.assertFalse(episode["censored"])
        self.assertIsNone(episode["censorReason"])
        self.assertEqual(episode["postReturnDnpGameIds"], ["g10"])
        self.assertEqual(
            episode["linkedGameIds"],
            ["g3", "g4", "g5", "g6", "g10", "g7", "g8", "g9", "g11", "g12", "g13"],
        )
        self.assertIsNone(episode["exclusionReason"])

    def test_new_absence_run_censors_horizons(self):
        episode = self.p2_early
        self.assertTrue(episode["included"])
        self.assertEqual(episode["absenceLengthGames"], 1)
        self.assertEqual(episode["absenceLengthBucket"], "1")
        self.assertEqual(episode["returnGameId"], "g5")
        self.assertEqual(episode["interveningDnpGameIds"], ["g4"])
        # h0=g5, h1=g6, h2=g7; g8 starts another report-confirmed run.
        self.assertEqual(episode["horizonGameIds"], ["g5", "g6", "g7"])
        self.assertTrue(episode["censored"])
        self.assertEqual(episode["censorReason"], "new_absence_run")
        self.assertNotIn("g8", episode["linkedGameIds"])
        # The second run on the same calendar is its own episode with six
        # horizons through the end of the season (g10..g15, no DNP gaps).
        second = self.p2_late
        self.assertTrue(second["included"])
        self.assertEqual(second["absenceLengthGames"], 2)
        self.assertEqual(second["absenceLengthBucket"], "2-3")
        self.assertEqual(second["returnGameId"], "g10")
        self.assertEqual(
            second["horizonGameIds"], ["g10", "g11", "g12", "g13", "g14", "g15"]
        )
        self.assertFalse(second["censored"])

    def test_excluded_runs(self):
        # p3 returns only after the 10-team-game return window.
        self.assertFalse(self.p3["included"])
        self.assertFalse(self.p3["returnedWithinWindow"])
        self.assertIsNone(self.p3["returnGameId"])
        self.assertEqual(self.p3["exclusionReason"], "no_played_appearance_within_10_team_games")
        self.assertEqual(self.p3["horizonGames"], [])
        # p4's run reaches the end of the season with no subsequent team game.
        self.assertFalse(self.p4["included"])
        self.assertEqual(self.p4["exclusionReason"], "season_end_before_return")
        stats = self.result["stats"]
        self.assertEqual(stats["runs"], 5)
        self.assertEqual(stats["includedRuns"], 3)
        self.assertEqual(stats["excludedRuns"], 2)
        self.assertEqual(stats["excludedNoReturnWithinWindow"], 1)
        self.assertEqual(stats["excludedSeasonEnd"], 1)
        self.assertEqual(stats["censoredEpisodes"], 1)

    def test_new_run_before_return_is_ambiguous_and_horizons_do_not_overlap(self):
        # p5: run g2,g3; g4 unreported DNP; a new report-confirmed run g5,g6;
        # first played game g7.  The earlier run has no clean return (report
        # gap/ambiguous) and must not claim the return that belongs to g5,g6.
        calendar = calendar_from_dates(ABSENCE_DATES[:10])
        result = oc.build_absence_episodes(
            {("T1", "2025"): calendar},
            {"p5": {"g2", "g3", "g5", "g6"}},
            {"p5": {"g1", "g7", "g8", "g9", "g10"}},
            {"p5": ["2025-11-01", "2025-11-13", "2025-11-15", "2025-11-17", "2025-11-19"]},
            {("p5", "2025"): {"team": "T1"}},
        )
        episodes = result["episodes"]
        self.assertEqual(len(episodes), 2)
        first, second = episodes
        self.assertEqual(first["firstMissedDate"], "2025-11-03")
        self.assertFalse(first["included"])
        self.assertEqual(first["exclusionReason"], "new_absence_run_before_return")
        self.assertEqual(first["horizonGames"], [])
        self.assertTrue(second["included"])
        self.assertEqual(second["firstMissedDate"], "2025-11-09")
        self.assertEqual(second["returnGameId"], "g7")
        self.assertEqual(second["horizonGameIds"], ["g7", "g8", "g9", "g10"])
        self.assertTrue(second["censored"])
        self.assertEqual(second["censorReason"], "season_end")
        self.assertEqual(result["stats"]["excludedAmbiguousReportGap"], 1)
        # No (player, game) is a horizon of two included episodes.
        seen = set()
        for episode in episodes:
            if not episode["included"]:
                continue
            for game_id in episode["horizonGameIds"]:
                self.assertNotIn(("p5", game_id), seen)
                seen.add(("p5", game_id))

    def test_absence_state_at_origin_active_then_recent_return(self):
        episodes = [self.p1]
        # During the run: p1 played g1,g2 before the run.
        during_rows = oc.normalize_played_rows(
            [
                played_row(player="p1", day="2025-11-01", game="g1"),
                played_row(player="p1", day="2025-11-03", game="g2"),
            ]
        )
        state = oc.absence_state_at_origin(episodes, "2025-11-09", during_rows)
        self.assertTrue(state["found"])
        self.assertTrue(state["activeRun"])
        self.assertFalse(state["recentReturn"])
        self.assertEqual(state["absenceStartDate"], "2025-11-05")
        self.assertIsNone(state["appearancesSinceReturn"])
        # Before the run starts the absence is not yet known at the origin.
        before = oc.absence_state_at_origin(
            episodes,
            "2025-11-02",
            oc.normalize_played_rows(
                [played_row(player="p1", day="2025-11-01", game="g1")]
            ),
        )
        self.assertFalse(before["found"])
        # Origin the day after the return: return is the most recent of 1
        # verified appearance -> recent-return window.
        after_return_rows = oc.normalize_played_rows(
            [
                played_row(player="p1", day="2025-11-01", game="g1"),
                played_row(player="p1", day="2025-11-03", game="g2"),
                played_row(player="p1", day="2025-11-13", game="g7"),
            ]
        )
        state = oc.absence_state_at_origin(episodes, "2025-11-14", after_return_rows)
        self.assertTrue(state["found"])
        self.assertFalse(state["activeRun"])
        self.assertTrue(state["recentReturn"])
        self.assertEqual(state["appearancesSinceReturn"], 1)
        self.assertEqual(state["absenceStartDate"], "2025-11-05")
        self.assertEqual(state["returnDate"], "2025-11-13")
        # At origin 2025-11-26 the origin-known played rows from the return
        # date onward are g7,g8,g9,g11,g12,g13 -> six, so the return is no
        # longer within the last five verified appearances.
        late_rows = oc.normalize_played_rows(
            [
                played_row(player="p1", day="2025-11-13", game="g7"),
                played_row(player="p1", day="2025-11-15", game="g8"),
                played_row(player="p1", day="2025-11-17", game="g9"),
                played_row(player="p1", day="2025-11-21", game="g11"),
                played_row(player="p1", day="2025-11-23", game="g12"),
                played_row(player="p1", day="2025-11-25", game="g13"),
            ]
        )
        state = oc.absence_state_at_origin(episodes, "2025-11-26", late_rows)
        self.assertFalse(state["found"])
        # At origin 2025-11-24 only five return-window rows are known.
        state = oc.absence_state_at_origin(episodes, "2025-11-24", late_rows[:5])
        self.assertTrue(state["found"])
        self.assertTrue(state["recentReturn"])
        self.assertEqual(state["appearancesSinceReturn"], 5)


# ---------------------------------------------------------------------------
# Anchor selection
# ---------------------------------------------------------------------------


class AnchorTests(unittest.TestCase):
    def test_block_start_fixed_through_is_day_before_prior_fit(self):
        for block, expected in [
            ("development", "2025-11-14"),
            ("confirmation", "2026-01-08"),
            ("final_validation", "2026-10-13"),
            ("diagnostic", "2026-12-08"),
        ]:
            anchor = oc.select_anchor(
                true_rookie=False,
                prior_verified_appearances=20,
                block_prior_fit_date=oc.block_prior_fit_date(block),
                played_dates=["2025-11-01"],
            )
            self.assertEqual(anchor["anchorKind"], "block_start")
            self.assertEqual(anchor["fixedThroughDate"], expected)
            self.assertIsNone(anchor["anchorEventDate"])

    def test_role_event_anchor(self):
        anchor = oc.select_anchor(
            role_trigger_date="2025-11-12",
            true_rookie=False,
            prior_verified_appearances=12,
            block_prior_fit_date="2025-11-15",
            played_dates=["2025-11-05", "2025-11-08", "2025-11-10", "2025-11-14"],
        )
        self.assertEqual(anchor["anchorKind"], "role_change")
        self.assertEqual(anchor["anchorEventDate"], "2025-11-12")
        # Last played game strictly before the event; 2025-11-14 is after the
        # event and must not be used.
        self.assertEqual(anchor["fixedThroughDate"], "2025-11-10")

    def test_absence_event_anchor_and_most_recent_event(self):
        anchor = oc.select_anchor(
            absence_start_date="2025-11-11",
            true_rookie=False,
            prior_verified_appearances=12,
            block_prior_fit_date="2025-11-15",
            played_dates=["2025-11-01", "2025-11-08"],
        )
        self.assertEqual(anchor["anchorKind"], "injury_return")
        self.assertEqual(anchor["anchorEventDate"], "2025-11-11")
        self.assertEqual(anchor["fixedThroughDate"], "2025-11-08")
        # Role trigger older than the absence start -> absence event wins.
        anchor = oc.select_anchor(
            role_trigger_date="2025-11-08",
            absence_start_date="2025-11-11",
            prior_verified_appearances=12,
            block_prior_fit_date="2025-11-15",
            played_dates=["2025-11-01", "2025-11-08"],
        )
        self.assertEqual(anchor["anchorKind"], "injury_return")
        self.assertEqual(anchor["anchorEventDate"], "2025-11-11")
        # Absence start older than role trigger -> role event wins.
        anchor = oc.select_anchor(
            role_trigger_date="2025-11-12",
            absence_start_date="2025-11-11",
            prior_verified_appearances=12,
            block_prior_fit_date="2025-11-15",
            played_dates=["2025-11-01", "2025-11-08", "2025-11-10"],
        )
        self.assertEqual(anchor["anchorKind"], "role_change")
        self.assertEqual(anchor["anchorEventDate"], "2025-11-12")
        self.assertEqual(anchor["fixedThroughDate"], "2025-11-10")

    def test_event_anchor_without_prior_played_game(self):
        anchor = oc.select_anchor(
            role_trigger_date="2025-11-12",
            prior_verified_appearances=8,
            block_prior_fit_date="2025-11-15",
            played_dates=[],
        )
        self.assertEqual(anchor["anchorKind"], "role_change")
        self.assertIsNone(anchor["fixedThroughDate"])
        # A played game on the event date itself is not "strictly before".
        anchor = oc.select_anchor(
            role_trigger_date="2025-11-12",
            prior_verified_appearances=8,
            block_prior_fit_date="2025-11-15",
            played_dates=["2025-11-12"],
        )
        self.assertIsNone(anchor["fixedThroughDate"])

    def test_career_start_for_early_true_rookie(self):
        anchor = oc.select_anchor(
            true_rookie=True,
            prior_verified_appearances=0,
            block_prior_fit_date="2025-11-15",
            played_dates=[],
        )
        self.assertEqual(anchor["anchorKind"], "career_start")
        self.assertIsNone(anchor["anchorEventDate"])
        self.assertIsNone(anchor["fixedThroughDate"])
        anchor = oc.select_anchor(
            true_rookie=True,
            prior_verified_appearances=5,
            block_prior_fit_date="2026-01-09",
            played_dates=["2026-01-02"],
        )
        self.assertEqual(anchor["anchorKind"], "career_start")
        self.assertIsNone(anchor["fixedThroughDate"])
        # Six prior appearances is outside the early buckets -> block_start.
        anchor = oc.select_anchor(
            true_rookie=True,
            prior_verified_appearances=6,
            block_prior_fit_date="2026-01-09",
            played_dates=["2026-01-02"],
        )
        self.assertEqual(anchor["anchorKind"], "block_start")
        self.assertEqual(anchor["fixedThroughDate"], "2026-01-08")
        # An event takes precedence over the early-rookie career start.
        anchor = oc.select_anchor(
            role_trigger_date="2026-01-05",
            true_rookie=True,
            prior_verified_appearances=3,
            block_prior_fit_date="2026-01-09",
            played_dates=["2026-01-01", "2026-01-03"],
        )
        self.assertEqual(anchor["anchorKind"], "role_change")
        self.assertEqual(anchor["fixedThroughDate"], "2026-01-03")

    def test_stable_role_exclusions(self):
        self.assertTrue(
            oc.stable_role(
                true_rookie=False,
                prior_verified_appearances=20,
                injury_return=False,
                role_change=False,
                one_game_spike=False,
            )
        )
        self.assertFalse(
            oc.stable_role(
                true_rookie=True,
                prior_verified_appearances=5,
                injury_return=False,
                role_change=False,
                one_game_spike=False,
            )
        )
        # A true rookie with six prior appearances is no longer "early".
        self.assertTrue(
            oc.stable_role(
                true_rookie=True,
                prior_verified_appearances=6,
                injury_return=False,
                role_change=False,
                one_game_spike=False,
            )
        )
        for flag in ("injury_return", "role_change", "one_game_spike"):
            kwargs = {
                "true_rookie": False,
                "prior_verified_appearances": 20,
                "injury_return": False,
                "role_change": False,
                "one_game_spike": False,
            }
            kwargs[flag] = True
            self.assertFalse(oc.stable_role(**kwargs))

    def test_origin_safe_anchor_gating_scenario(self):
        # End-to-end: gated absence state + select_anchor keeps the fixed
        # through date strictly before the origin even for an h0 case.
        calendar = calendar_from_dates(ABSENCE_DATES)
        episodes = oc.build_absence_episodes(
            {("T1", "2025"): calendar},
            {"p1": {"g3", "g4", "g5"}},
            {"p1": {"g1", "g2", "g7", "g8", "g9", "g11"}},
            {"p1": ["2025-11-01", "2025-11-03", "2025-11-13", "2025-11-15", "2025-11-17", "2025-11-21"]},
            {("p1", "2025"): {"team": "T1"}},
        )["episodes"]
        p1 = episodes[0]
        self.assertTrue(p1["included"])
        # 7-day lead origin for the h0 return game (target 2025-11-13) is
        # 2025-11-06, which is during the run: active absence is known.
        origin_rows = oc.normalize_played_rows(
            series([20.0, 20.0], start_day=date(2025, 11, 1))
        )
        state = oc.absence_state_at_origin(episodes, "2025-11-06", origin_rows)
        self.assertTrue(state["found"])
        anchor = oc.select_anchor(
            absence_start_date=state["absenceStartDate"],
            true_rookie=False,
            prior_verified_appearances=len(origin_rows),
            block_prior_fit_date="2025-11-15",
            played_dates=[row["date"] for row in origin_rows],
        )
        self.assertEqual(anchor["anchorKind"], "injury_return")
        self.assertEqual(anchor["fixedThroughDate"], "2025-11-03")
        self.assertLess(anchor["fixedThroughDate"], "2025-11-06")
        # A 7-day lead origin before the run starts (2025-11-02) has no
        # absence state, so the anchor falls back instead of leaking the
        # post-origin absence start.
        early_rows = oc.normalize_played_rows(
            series([20.0], start_day=date(2025, 11, 1))
        )
        state = oc.absence_state_at_origin(episodes, "2025-11-02", early_rows)
        self.assertFalse(state["found"])
        anchor = oc.select_anchor(
            true_rookie=False,
            prior_verified_appearances=len(early_rows),
            block_prior_fit_date="2025-11-15",
            played_dates=[row["date"] for row in early_rows],
        )
        self.assertEqual(anchor["anchorKind"], "block_start")
        self.assertEqual(anchor["fixedThroughDate"], "2025-11-14")


if __name__ == "__main__":
    unittest.main()
