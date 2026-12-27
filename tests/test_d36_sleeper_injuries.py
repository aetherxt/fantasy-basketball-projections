"""D36 Sleeper primary live injury source regression tests.

Synthetic contract-only fixtures: a controlled fresh Sleeper player directory
and controlled official PDF layouts are injected at the source seams; no
network access is used.  No real-data coverage is claimed.
"""
from __future__ import annotations

import datetime as dt
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from . import calibration, replay_origin, service, sources

GAME_ID = "0022600902"
SECOND_GAME_ID = "0022600903"
TARGET = "2026-12-11"
SECOND_TARGET = "2026-12-13"
NOW = "2026-12-10T18:00:00+00:00"
TEAM_DEN = "1610612743"
TEAM_LAL = "1610612747"
TEAM_BOS = "1610612738"
VALID_NEWS = 1796920000000  # 2026-12-10T16:26:40+00:00


def _row(day, game, player="12345", team=TEAM_DEN, opp=TEAM_LAL):
    return {
        "game": game, "date": day, "player": player, "team": team,
        "opponent": opp, "min": 30.0, "starter": True, "status": "played",
        "fga": 16, "fgm": 7, "fg3a": 5, "fg3m": 2, "fta": 4, "ftm": 3,
        "oreb": 1, "dreb": 5, "ast": 4, "stl": 1, "blk": 0, "tov": 2,
        "pf": 2, "tf": 0, "ff": 0, "pts": 19,
    }


def _schedule(*, include_second=False, second_week=9, first_home="DEN",
              first_away="LAL"):
    def game(game_id, date, tipoff, week, status, home, away,
             home_id, away_id, home_name, away_name):
        return {
            "gameId": game_id, "gameDateEst": f"{date}T00:00:00",
            "gameDateTimeUTC": tipoff, "gameStatus": status,
            "weekNumber": week,
            "homeTeam": {"teamId": int(home_id), "teamTricode": home,
                         "teamCity": home_name.split()[0],
                         "teamName": " ".join(home_name.split()[1:])},
            "awayTeam": {"teamId": int(away_id), "teamTricode": away,
                         "teamCity": away_name.split()[0],
                         "teamName": " ".join(away_name.split()[1:])},
        }

    dates = [
        {"gameDate": "2026-12-05", "games": [game(
            "0022600901", "2026-12-05", "2026-12-05T00:30:00Z", 8, 3,
            "DEN", "LAL", TEAM_DEN, TEAM_LAL,
            "Denver Nuggets", "Los Angeles Lakers")]},
        {"gameDate": TARGET, "games": [game(
            GAME_ID, TARGET, "2026-12-11T00:30:00Z", 8, 1,
            first_home, first_away,
            TEAM_DEN if first_home == "DEN" else TEAM_LAL,
            TEAM_DEN if first_away == "DEN" else TEAM_LAL,
            "Denver Nuggets" if first_home == "DEN" else "Los Angeles Lakers",
            "Denver Nuggets" if first_away == "DEN" else "Los Angeles Lakers")]},
    ]
    if include_second:
        dates.append({"gameDate": SECOND_TARGET, "games": [game(
            SECOND_GAME_ID, SECOND_TARGET, "2026-12-13T00:30:00Z",
            second_week, 1, "DEN", "LAL", TEAM_DEN, TEAM_LAL,
            "Denver Nuggets", "Los Angeles Lakers")]})
    return {"leagueSchedule": {
        "seasonYear": "2026-27", "gameDates": dates}}


def _layout(*, status="Out", title="12/10/26 01:00 PM", denver="row"):
    lines = [
        "                                         Injury Report: " + title,
        "Game Date    Game Time    Matchup   Team                        "
        "Player Name         Current Status   Reason",
        "12/11/2026   07:00 (ET)   LAL@DEN   Los Angeles Lakers         "
        "No injuries to report.",
    ]
    if denver == "row":
        lines.append(
            "                                    Denver Nuggets             "
            f"Player, Test        {status:<12}     Ankle")
    elif denver == "no_injuries":
        lines.append(
            "                                    Denver Nuggets             "
            "No injuries to report.")
    elif denver == "missing":
        pass
    else:
        raise AssertionError(f"unknown denver layout mode {denver!r}")
    return "\n".join(lines) + "\n"


def _directory(injury_status="Out", *, team="DEN", active=True,
               news_updated=VALID_NEWS, sleeper_id="sleeper1",
               extra=None, include_field=True):
    entry = {
        "full_name": "Test Player", "team": team, "active": active,
        "status": "ACT", "injury_body_part": "Ankle",
        "injury_notes": "synthetic note", "injury_start_date": "2026-12-09",
        "practice_participation": "LP", "practice_description": "limited",
        "news_updated": news_updated, "depth_chart_order": 1,
        "depth_chart_position": "PG",
    }
    if include_field:
        entry["injury_status"] = injury_status
    payload = {sleeper_id: entry}
    if extra:
        payload.update(extra)
    return payload


class SleeperInjuryAdapterTest(unittest.TestCase):
    def _adapter(self, directory, *, names=None, observed_at=NOW,
                 refresh_cutoff=NOW, fresh=True, people=None,
                 by_sleeper=None):
        names = names or {"12345": "Test Player"}
        if people is None or by_sleeper is None:
            people, by_sleeper = sources.build_identity(
                directory if isinstance(directory, dict) else {},
                names, {}, {TEAM_DEN: "DEN", TEAM_LAL: "LAL",
                            TEAM_BOS: "BOS"})
        return sources.sleeper_injuries(
            directory, people, by_sleeper, observed_at=observed_at,
            refresh_cutoff=refresh_cutoff, fresh=fresh)

    def test_adapter_returns_full_source_tagged_fields_and_converts_news(self):
        directory = _directory("  Out  ")
        people, by_sleeper = sources.build_identity(
            directory, {"12345": "Test Player"}, {}, {TEAM_DEN: "DEN"})
        result = sources.sleeper_injuries(
            directory, people, by_sleeper, observed_at=NOW,
            refresh_cutoff=NOW)
        self.assertTrue(result["usable"])
        self.assertEqual(result["source"], "SLEEPER")
        self.assertEqual(result["observedAt"],
                         "2026-12-10T18:00:00+00:00")
        row = result["players"]["12345"]
        self.assertEqual(row["sleeperId"], "sleeper1")
        self.assertEqual(row["playerId"], "12345")
        self.assertEqual(row["team"], "DEN")
        self.assertEqual(row["injury_status"], "  Out  ")
        self.assertEqual(row["injuryStatusRaw"], "  Out  ")
        self.assertEqual(row["status"], "ACT")
        self.assertEqual(row["normalizedStatus"], "out")
        self.assertTrue(row["gating"])
        self.assertTrue(row["primaryUsable"])
        self.assertEqual(row["injury_body_part"], "Ankle")
        self.assertEqual(row["injury_notes"], "synthetic note")
        self.assertEqual(row["injury_start_date"], "2026-12-09")
        self.assertEqual(row["practice_participation"], "LP")
        self.assertEqual(row["practice_description"], "limited")
        self.assertEqual(row["news_updated"],
                         "2026-12-10T16:26:40+00:00")
        self.assertEqual(row["newsUpdated"], row["news_updated"])
        self.assertEqual(row["depth_chart_order"], 1)
        self.assertEqual(row["depth_chart_position"], "PG")
        self.assertEqual(row["observedAt"], NOW)
        self.assertEqual(result["playerCount"], 1)
        self.assertEqual(result["matchedPlayerCount"], 1)
        self.assertIsNotNone(result["payloadSha256"])

    def test_status_normalization_matrix(self):
        cases = {
            "Out": ("out", True, True),
            "Doubtful": ("doubtful", True, True),
            "  oUt  ": ("out", True, True),
            "DOUBTFUL": ("doubtful", True, True),
            "GTD": ("gtd", False, True),
            "game-time decision": ("gtd", False, True),
            "DTD": ("dtd", False, True),
            "day-to-day": ("dtd", False, True),
            "Questionable": ("questionable", False, True),
            "Probable": ("probable", False, True),
            "Available": ("available", False, True),
            None: ("no_designation", False, True),
            "   ": ("no_designation", False, True),
            "Suspended": ("unknown", False, False),
            "IR": ("unknown", False, False),
            7: ("unknown", False, False),
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                normalized, gating, recognized = (
                    sources.normalize_sleeper_injury_status(raw))
                self.assertEqual((normalized, gating, recognized), expected)
                self.assertNotEqual(normalized, "not_listed")

    def test_present_blank_no_designation_and_missing_field_payload(self):
        blank = _directory(None)
        result = self._adapter(blank)
        row = result["players"]["12345"]
        self.assertEqual(row["normalizedStatus"], "no_designation")
        self.assertTrue(row["primaryUsable"])
        self.assertFalse(row["gating"])
        self.assertNotEqual(row["status"], "not_listed")
        missing_entry = _directory(include_field=False)
        result = self._adapter(missing_entry)
        self.assertFalse(result["usable"])
        self.assertEqual(result["status"],
                         "unavailable_missing_injury_status_field")
        row = result["entries"][0]
        self.assertEqual(row["normalizedStatus"], "missing_field")
        self.assertFalse(row["primaryUsable"])
        self.assertEqual(row["reason"], "payload_missing_injury_status_field")

    def test_unknown_unmapped_inactive_and_invalid_payloads(self):
        unmapped = self._adapter(
            {"other": {"full_name": "Other Player", "team": "DEN",
                       "active": True, "injury_status": "Out"}},
            names={"12345": "Test Player"})
        self.assertEqual(unmapped["entries"][0]["reason"], "unmapped_player")
        self.assertFalse(unmapped["entries"][0]["primaryUsable"])
        self.assertEqual(unmapped["diagnostics"]["unmappedPlayers"], 1)
        inactive = self._adapter(_directory("Out", team=None, active=False))
        row = inactive["entries"][0]
        self.assertFalse(row["primaryUsable"])
        self.assertIn("no_team", row["diagnostics"])
        self.assertIn("inactive_or_off_roster", row["diagnostics"])
        unknown = self._adapter(_directory("Suspended"))
        row = unknown["entries"][0]
        self.assertEqual(row["normalizedStatus"], "unknown")
        self.assertFalse(row["primaryUsable"])
        self.assertEqual(row["reason"], "unknown_injury_status")
        not_mapping = self._adapter(["not", "a", "mapping"])
        self.assertFalse(not_mapping["usable"])
        self.assertEqual(not_mapping["status"], "unavailable_invalid_payload")
        empty = self._adapter({})
        self.assertTrue(empty["usable"])
        self.assertEqual(empty["players"], {})
        self.assertTrue(empty["diagnostics"]["emptyPayload"])

    def test_news_updated_and_observation_freshness_rules(self):
        missing_news = _directory("Out", news_updated=None)
        result = self._adapter(missing_news)
        self.assertTrue(result["players"]["12345"]["primaryUsable"])
        self.assertEqual(result["players"]["12345"]["newsUpdatedStatus"],
                         "missing")
        self.assertEqual(result["diagnostics"]["newsUpdatedMissing"], 1)
        malformed_news = _directory("Out", news_updated="not-a-timestamp")
        result = self._adapter(malformed_news)
        row = result["players"]["12345"]
        self.assertTrue(row["primaryUsable"])
        self.assertEqual(row["newsUpdatedStatus"], "malformed")
        self.assertIsNone(row["news_updated"])
        self.assertEqual(result["diagnostics"]["newsUpdatedMalformed"], 1)
        future_news = _directory(
            "Out", news_updated=1797000000000)  # 2026-12-11T14:40:00Z
        result = self._adapter(future_news)
        row = result["entries"][0]
        self.assertFalse(row["primaryUsable"])
        self.assertEqual(row["reason"], "news_updated_after_cutoff")
        # Observation exactly at cutoff is accepted; after cutoff is not.
        at_cutoff = self._adapter(_directory("Out"), observed_at=NOW)
        self.assertTrue(at_cutoff["usable"])
        after_cutoff = self._adapter(
            _directory("Out"), observed_at="2026-12-10T18:00:01+00:00")
        self.assertFalse(after_cutoff["usable"])
        self.assertEqual(after_cutoff["status"],
                         "unavailable_observed_after_cutoff")
        invalid_observed = self._adapter(_directory("Out"),
                                         observed_at="garbled")
        self.assertFalse(invalid_observed["usable"])
        self.assertEqual(invalid_observed["status"],
                         "unavailable_invalid_observation_time")
        not_fresh = self._adapter(_directory("Out"), fresh=False)
        self.assertFalse(not_fresh["usable"])
        self.assertEqual(not_fresh["status"], "unavailable_not_fresh")


class D36RefreshTest(unittest.TestCase):
    def _seed(self, db, *, schedule=None, players=None):
        schedule = schedule or _schedule()
        save_time = "2026-12-01T00:00:00+00:00"
        players = players or [("12345", TEAM_DEN)]
        for index in range(16):
            day = (dt.date(2026, 11, 8)
                   + dt.timedelta(days=index * 2)).isoformat()
            game = f"h{index}"
            for pid, team in players:
                opponent = TEAM_LAL if team == TEAM_DEN else TEAM_DEN
                if team not in {TEAM_DEN, TEAM_LAL}:
                    opponent = TEAM_DEN
                service._save_appearances(
                    db, [_row(day, game, pid, team, opponent)], save_time)
            team_rows = []
            for team, opponent, off in ((TEAM_DEN, TEAM_LAL, 114.0),
                                        (TEAM_LAL, TEAM_DEN, 112.0)):
                team_rows.append({
                    "game": game, "date": day, "team": team,
                    "opponent": opponent, "pace": 100.0, "off_rating": off,
                    "def_rating": 108.0, "opp_tov_per100": 14.0,
                    "opp_misses_per100": 45.0, "opp_fta_per100": 20.0,
                })
            service._save_team_games(db, team_rows, save_time)
        service._put(db, "schedule", [
            schedule, "2026-12-10T17:00:00+00:00"])
        db.commit()
        return schedule

    def _refresh(self, db, tmp, *, directory, names=None, schedule=None,
                 now=NOW, layout=None, pdf_fail=False, league_inputs_error=False,
                 extra_patches=(), offline=False):
        """Run the public refresh entry point with controlled source seams."""
        tmp = Path(tmp)
        empty_archive = tmp / "empty_archive"
        empty_archive.mkdir(exist_ok=True)
        schedule = schedule if schedule is not None else _schedule()
        names = names or {"12345": "Test Player"}
        settings = {
            "season": "2026", "name": "Frozen League",
            "scoring_settings": {
                "pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0,
                "blk": 2.0, "to": -1.0, "fg3m": 0.5, "oreb": 0.2,
                "dreb": 0.8,
            },
        }
        rosters = [{
            "roster_id": "7", "owner_id": "owner1",
            "players": ["sleeper1"], "starters": ["sleeper1"],
        }]
        fitted = {
            "through": "2026-12-01", "modelVersion": service.VERSION,
            "matchupEnabled": False, "historicalWeight": 0.0, "cdf": None,
            "countStats": [], "boxScoreCountStats": [],
        }
        pdf_path = None
        if not pdf_fail:
            pdf_path = tmp / "fake-report.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 synthetic report bytes")

        def http_json(url):
            if "scheduleLeagueV2_1" in str(url):
                return schedule
            raise OSError("synthetic network disabled")

        patches = [
            mock.patch.object(service, "clock_now", return_value=service.ts(now)),
            mock.patch.object(sources, "player_directory",
                              return_value=names),
            mock.patch.object(sources, "http_json", side_effect=http_json),
            mock.patch.object(calibration, "fit_release",
                              return_value=fitted),
            mock.patch.object(
                service, "_catch_up_finals",
                return_value={"status": "not_needed", "pending": 0}),
        ]
        if league_inputs_error:
            patches.extend([
                mock.patch.object(
                    sources, "league_inputs",
                    side_effect=OSError("synthetic Sleeper fetch failed")),
                mock.patch.object(
                    sources, "saved_inputs",
                    return_value=(settings, rosters, {}, "owner1")),
            ])
        else:
            patches.append(mock.patch.object(
                sources, "league_inputs",
                return_value=(settings, rosters, directory, "owner1")))
        if pdf_fail:
            patches.append(mock.patch.object(
                sources, "latest_injuries",
                side_effect=OSError("synthetic PDF unavailable")))
        else:
            completed = mock.Mock(
                stdout=(layout if layout is not None
                        else _layout()).encode("utf-8"))
            patches.append(mock.patch.object(
                sources.subprocess, "run", return_value=completed))
        patches.extend(extra_patches)
        from contextlib import ExitStack
        with ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            response = service.refresh(
                db, "L", "tester", offline=offline,
                archive_dir=(None if offline else empty_archive),
                pdf=(str(pdf_path) if pdf_path is not None else None),
                roster="7", now=service.ts(now), retention_days=None)
        return response

    def _snapshot(self, db, issued=NOW):
        return service.snapshot(db, "L", "7", as_of=issued)

    def _forecast(self, snapshot, pid="12345", game_id=GAME_ID):
        for row in snapshot["forecasts"].get(pid) or []:
            if row["gameId"] == game_id:
                return row
        self.fail(f"forecast for {pid}/{game_id} missing")

    def test_a_fresh_sleeper_out_gates_with_pdf_agree_conflict_or_unavailable(self):
        scenarios = [
            ("agree", _layout(status="Out", denver="row"), "agrees", "Out",
             "NBA_INJURY_REPORT", False),
            ("pdf_available", _layout(status="Available", denver="row"),
             "conflict", "Available", "NBA_INJURY_REPORT", True),
            ("pdf_no_injuries", _layout(denver="no_injuries"),
             "conflict", None, None, True),
            ("pdf_missing_denver", _layout(denver="missing"),
             "conflict", None, None, True),
            ("pdf_unavailable", None, "secondary_unavailable", None, None,
             False),
        ]
        for label, layout, comparison, pdf_raw, pdf_source, conflict in scenarios:
            with self.subTest(label=label), TemporaryDirectory(
                    prefix="d36-a-") as tmp:
                tmp = Path(tmp)
                db = service.connect(tmp / "refresh.sqlite3")
                try:
                    schedule = self._seed(db)
                    response = self._refresh(
                        db, tmp, directory=_directory("Out"),
                        schedule=schedule, layout=layout,
                        pdf_fail=layout is None)
                    snapshot = self._snapshot(db)
                    forecast = self._forecast(snapshot)
                    availability = forecast["availability"]
                    self.assertEqual(forecast["forecastBasis"],
                                     "official_status_zero")
                    self.assertEqual(availability["status"], "out")
                    self.assertEqual(availability["statusRaw"], "Out")
                    self.assertEqual(availability["statusSource"], "SLEEPER")
                    self.assertEqual(availability["source"], "SLEEPER")
                    self.assertEqual(availability["sourceAuthority"],
                                     "SLEEPER_LIVE_PLAYER_DIRECTORY")
                    self.assertFalse(
                        availability["officialEditionAuthority"])
                    self.assertEqual(availability["observedAt"], NOW)
                    self.assertEqual(availability["pdfComparison"],
                                     comparison)
                    self.assertEqual(bool(availability["conflict"]),
                                     conflict)
                    self.assertEqual(availability["pdfStatusRaw"], pdf_raw)
                    self.assertEqual(availability["pdfStatusSource"],
                                     pdf_source)
                    source = snapshot["sources"]["injuries"]
                    self.assertTrue(source["primary"]["available"])
                    self.assertEqual(source["primary"]["selectedCount"], 1)
                    self.assertEqual(
                        source["comparisons"][0]["comparison"], comparison)
                    self.assertEqual(
                        source["comparisons"][0]["pdfRawStatus"], pdf_raw)
                    if conflict:
                        self.assertEqual(
                            source["comparisonCounts"]["conflict"], 1)
                    else:
                        self.assertEqual(
                            source["comparisonCounts"]["conflict"], 0)
                    # PDF secondary remains parsed, ingested and inspectable.
                    if layout is not None:
                        self.assertEqual(
                            service.injury_report_history._count(
                                db, "injury_report_editions"), 1)
                    else:
                        self.assertFalse(source["secondary"]["available"])
                finally:
                    db.close()

    def test_a_non_gating_sleeper_conflicts_with_pdf_out_and_pdf_remains_durable(self):
        cases = [
            ("no_designation", None, "no_designation", "Out"),
            ("GTD", "gtd", "gtd", "Doubtful"),
            ("DTD", "dtd", "dtd", "Out"),
            ("Available", "available", "available", "Out"),
        ]
        for label, raw, expected, pdf_status in cases:
            with self.subTest(raw=label), TemporaryDirectory(
                    prefix="d36-conflict-") as tmp:
                tmp = Path(tmp)
                db = service.connect(tmp / "refresh.sqlite3")
                try:
                    schedule = self._seed(db)
                    self._refresh(
                        db, tmp, directory=_directory(raw),
                        schedule=schedule,
                        layout=_layout(status=pdf_status))
                    snapshot = self._snapshot(db)
                    forecast = self._forecast(snapshot)
                    self.assertNotEqual(forecast["forecastBasis"],
                                        "official_status_zero")
                    self.assertEqual(forecast["forecastBasis"],
                                     "assumes_playing")
                    availability = forecast["availability"]
                    self.assertEqual(availability["status"], expected)
                    self.assertEqual(availability["statusSource"], "SLEEPER")
                    self.assertTrue(availability["conflict"])
                    self.assertEqual(availability["pdfComparison"], "conflict")
                    self.assertEqual(availability["pdfStatusRaw"], pdf_status)
                    self.assertEqual(availability["pdfStatusSource"],
                                     "NBA_INJURY_REPORT")
                    source = snapshot["sources"]["injuries"]
                    self.assertEqual(
                        source["comparisonCounts"]["conflict"], 1)
                    # Official PDF edition persisted and strict history sees
                    # only the official PDF Out/Doubtful status.
                    self.assertEqual(
                        service.injury_report_history._count(
                            db, "injury_report_editions"), 1)
                    resolved = service.injury_report_history.status_as_of(
                        db, NOW)
                    self.assertEqual(
                        resolved["statusIndex"][f"{GAME_ID}|12345"]["status"],
                        pdf_status.casefold())
                    index = replay_origin.EvidenceIndex(db)
                    evidence = index.evidence(
                        NOW, policy="strict", include_team=True,
                        include_role_events=True, include_injuries=True,
                        scoring_weights=snapshot["scoringWeights"],
                        scoring_provenance="test_explicit",
                        model_version=service.VERSION,
                        calibration_mode="none", include_schedule=True,
                        league="L", season="2026")
                    strict_injury = evidence["injuries"][(GAME_ID, "12345")]
                    self.assertEqual(
                        strict_injury["source"], "NBA_INJURY_REPORT")
                    self.assertEqual(
                        strict_injury["status"], pdf_status.casefold())
                    self.assertNotEqual(
                        strict_injury.get("statusSource"), "SLEEPER")
                finally:
                    db.close()

    def test_b_unknown_missing_field_and_stale_cache_fall_through_to_pdf(self):
        with TemporaryDirectory(prefix="d36-fall-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                schedule = self._seed(db)
                # Unrecognized status falls through to PDF Out.
                self._refresh(
                    db, tmp, directory=_directory("Suspended"),
                    schedule=schedule, layout=_layout(status="Out"))
                forecast = self._forecast(self._snapshot(db))
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "NBA_INJURY_REPORT")
                self.assertEqual(forecast["availability"]["status"], "Out")
                self.assertEqual(
                    self._snapshot(db)["sources"]["injuries"]["primary"]
                    ["counts"]["selected"], 0)
                # Entire payload missing the injury_status field falls through.
                now = "2026-12-10T19:00:00+00:00"
                self._refresh(
                    db, tmp,
                    directory=_directory(include_field=False),
                    schedule=schedule, layout=_layout(
                        title="12/10/26 02:00 PM", status="Out"),
                    now=now)
                forecast = self._forecast(self._snapshot(db, now))
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "NBA_INJURY_REPORT")
                primary = self._snapshot(db, now)["sources"]["injuries"][
                    "primary"]
                self.assertFalse(primary["available"])
                self.assertEqual(primary["status"],
                                 "unavailable_missing_injury_status_field")
                # Stale cached Sleeper directory is never a fresh primary.
                stale_now = "2026-12-10T20:00:00+00:00"
                cache_entry = [
                    {
                        "season": "2026", "name": "Frozen League",
                        "scoring_settings": {
                            "pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0,
                            "blk": 2.0, "to": -1.0, "fg3m": 0.5,
                            "oreb": 0.2, "dreb": 0.8},
                    },
                    [{"roster_id": "7", "owner_id": "owner1",
                      "players": ["sleeper1"], "starters": ["sleeper1"]}],
                    _directory("Out"), "owner1", NOW,
                ]
                service._put(db, "sleeper:L:tester", cache_entry)
                db.commit()
                self._refresh(
                    db, tmp, directory=_directory("Out"),
                    schedule=schedule, layout=_layout(
                        title="12/10/26 03:00 PM", status="Out"),
                    now=stale_now, league_inputs_error=True)
                snapshot = self._snapshot(db, stale_now)
                forecast = self._forecast(snapshot)
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "NBA_INJURY_REPORT")
                self.assertNotEqual(forecast["availability"]["statusSource"],
                                    "SLEEPER")
                source = snapshot["sources"]["injuries"]
                self.assertEqual(snapshot["sources"]["sleeper"]["status"],
                                 "stale")
                self.assertFalse(source["primary"]["available"])
                self.assertEqual(source["primary"]["status"],
                                 "unavailable_stale_cached_directory")
            finally:
                db.close()

    def test_c_pdf_secondary_works_without_sleeper_and_both_missing_is_unknown(self):
        with TemporaryDirectory(prefix="d36-nosleeper-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                schedule = self._seed(db)
                # Fresh Sleeper unavailable payload -> PDF Out still gates.
                self._refresh(
                    db, tmp, directory=["not", "a", "mapping"],
                    schedule=schedule, layout=_layout(status="Out"))
                snapshot = self._snapshot(db)
                forecast = self._forecast(snapshot)
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "NBA_INJURY_REPORT")
                source = snapshot["sources"]["injuries"]
                self.assertFalse(source["primary"]["available"])
                self.assertEqual(source["primary"]["status"],
                                 "unavailable_invalid_payload")
                self.assertTrue(source["secondary"]["available"])
            finally:
                db.close()
        # Neither source usable on a fresh database -> assumes playing with
        # explicit provenance rather than crashing.
        with TemporaryDirectory(prefix="d36-bothmissing-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                schedule = self._seed(db)
                self._refresh(
                    db, tmp, directory=["not", "a", "mapping"],
                    schedule=schedule, pdf_fail=True)
                snapshot = self._snapshot(db)
                forecast = self._forecast(snapshot)
                self.assertEqual(forecast["forecastBasis"],
                                 "assumes_playing")
                availability = forecast["availability"]
                self.assertEqual(availability["status"], "unknown")
                self.assertEqual(availability["statusSource"], "UNKNOWN")
                self.assertIsNone(availability["statusRaw"])
                self.assertFalse(availability["conflict"])
                source = snapshot["sources"]["injuries"]
                self.assertFalse(source["primary"]["available"])
                self.assertFalse(source["secondary"]["available"])
            finally:
                db.close()

    def test_d_two_upcoming_games_only_first_gets_sleeper_status(self):
        with TemporaryDirectory(prefix="d36-horizon-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                schedule = self._seed(
                    db, schedule=_schedule(include_second=True))
                self._refresh(
                    db, tmp, directory=_directory("Out"),
                    schedule=schedule, layout=_layout(denver="no_injuries"))
                snapshot = self._snapshot(db)
                first = self._forecast(snapshot, game_id=GAME_ID)
                second = self._forecast(snapshot,
                                        game_id=SECOND_GAME_ID)
                self.assertEqual(first["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(first["availability"]["statusSource"],
                                 "SLEEPER")
                self.assertEqual(second["forecastBasis"],
                                 "assumes_playing")
                self.assertEqual(second["availability"]["status"], "unknown")
                self.assertEqual(second["availability"]["statusSource"],
                                 "UNKNOWN")
                source = snapshot["sources"]["injuries"]
                self.assertEqual(source["primary"]["selectedCount"], 1)
                self.assertEqual(source["comparisonCounts"]["conflict"], 1)
                self.assertIsNone(source["comparisons"][0]["pdfRawStatus"])
            finally:
                db.close()

    def test_d_team_identity_trade_and_ineligible_players_use_pdf_or_unknown(self):
        with TemporaryDirectory(prefix="d36-team-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                # Trade: current verified Sleeper team LAL takes the LAL side
                # of DEN vs LAL; history rows remain DEN but identity uses the
                # current Sleeper team.
                schedule = self._seed(db, schedule=_schedule())
                self._refresh(
                    db, tmp, directory=_directory("Out", team="LAL"),
                    schedule=schedule, layout=_layout(denver="no_injuries"))
                snapshot = self._snapshot(db)
                forecast = self._forecast(snapshot)
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "SLEEPER")
                self.assertEqual(forecast["availability"]["team"], "LAL")
                # Unmapped player is not primary-gated and falls to PDF.
                now = "2026-12-10T19:00:00+00:00"
                unmapped_directory = {
                    "sleeper1": {
                        "full_name": "Unknown Rookie", "team": "DEN",
                        "active": True, "status": "ACT",
                        "injury_status": "Out",
                        "news_updated": VALID_NEWS,
                    },
                    "sleeper2": {
                        "full_name": "Test Player", "team": "DEN",
                        "active": True, "status": "ACT",
                        "news_updated": VALID_NEWS,
                    },
                }
                self._refresh(
                    db, tmp, directory=unmapped_directory, schedule=schedule,
                    layout=_layout(title="12/10/26 02:00 PM", status="Out"),
                    now=now)
                snapshot = self._snapshot(db, now)
                forecast = self._forecast(snapshot)
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "NBA_INJURY_REPORT")
                source = snapshot["sources"]["injuries"]
                self.assertEqual(source["primary"]["adapter"][
                    "unmappedPlayers"], 1)
                # Direct selection helper: wrong team / unverified identity.
                adapter = sources.sleeper_injuries(
                    _directory("Out"), {
                        "12345": {"id": "12345", "name": "Test Player",
                                  "team": "DEN",
                                  "teamSource": "sleeper_player_directory"}},
                    {"sleeper1": "12345"}, observed_at=NOW,
                    refresh_cutoff=NOW)
                selection = service._sleeper_primary_selection(
                    adapter,
                    people={"12345": {"id": "12345", "name": "Test Player",
                                      "team": "BOS"}},
                    team_ids={"DEN": TEAM_DEN, "LAL": TEAM_LAL,
                              "BOS": TEAM_BOS},
                    future_games=[{
                        "id": GAME_ID, "home": "DEN", "away": "LAL",
                        "status": 1,
                        "tipoff": "2026-12-11T00:30:00+00:00"}],
                    now=service.ts(NOW), known_teams={"DEN", "LAL", "BOS"})
                self.assertEqual(selection["selected"], {})
                self.assertEqual(
                    selection["diagnostics"]["excluded"][0]["reason"],
                    "team_mapping_mismatch")
                no_identity = service._sleeper_primary_selection(
                    adapter,
                    people={"12345": {"id": "12345", "team": "DEN"}},
                    team_ids={},
                    future_games=[{
                        "id": GAME_ID, "home": "DEN", "away": "LAL",
                        "status": 1,
                        "tipoff": "2026-12-11T00:30:00+00:00"}],
                    now=service.ts(NOW), known_teams={"DEN"})
                self.assertEqual(no_identity["selected"], {})
                self.assertEqual(
                    no_identity["diagnostics"]["excluded"][0]["reason"],
                    "unverified_team_identity")
            finally:
                db.close()

    def test_e_news_updated_after_cutoff_blocks_primary_and_malformed_is_diagnosed(self):
        with TemporaryDirectory(prefix="d36-cutoff-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                schedule = self._seed(db)
                self._refresh(
                    db, tmp,
                    directory=_directory(
                        "Out", news_updated=1797000000000),
                    schedule=schedule, layout=_layout(status="Out"))
                snapshot = self._snapshot(db)
                forecast = self._forecast(snapshot)
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "NBA_INJURY_REPORT")
                source = snapshot["sources"]["injuries"]
                self.assertEqual(source["primary"]["selectedCount"], 0)
                self.assertEqual(
                    source["primary"]["excluded"][0]["reason"],
                    "news_updated_after_cutoff")
                # Malformed news_updated is diagnosed metadata only; the valid
                # designation still gates (documented contract interpretation).
                now = "2026-12-10T19:00:00+00:00"
                self._refresh(
                    db, tmp,
                    directory=_directory(
                        "Out", news_updated="garbled"),
                    schedule=schedule,
                    layout=_layout(title="12/10/26 02:00 PM",
                                   denver="no_injuries"),
                    now=now)
                snapshot = self._snapshot(db, now)
                forecast = self._forecast(snapshot)
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "SLEEPER")
                self.assertEqual(
                    forecast["availability"]["newsUpdatedStatus"],
                    "malformed")
                self.assertEqual(
                    snapshot["sources"]["injuries"]["primary"]["adapter"]
                    ["newsUpdatedMalformed"], 1)
            finally:
                db.close()

    def test_f_snapshot_persistence_append_only_idempotent_and_failure_live_only(self):
        with TemporaryDirectory(prefix="d36-persist-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                schedule = self._seed(db)
                self._refresh(
                    db, tmp, directory=_directory("Out"),
                    schedule=schedule, layout=_layout(status="Out"))
                first_rows = service.sleeper_injury_snapshots(
                    db, league="L", roster="7")
                self.assertEqual(len(first_rows), 1)
                first_body = first_rows[0]["body"]
                self.assertEqual(first_rows[0]["source"], "SLEEPER")
                self.assertEqual(first_body["observedAt"], NOW)
                self.assertEqual(len(first_body["rows"]), 1)
                row = first_body["rows"][0]
                self.assertEqual(row["playerId"], "12345")
                self.assertEqual(row["gameId"], GAME_ID)
                self.assertEqual(row["status"], "out")
                self.assertEqual(row["statusRaw"], "Out")
                self.assertEqual(row["observedAt"], NOW)
                self.assertEqual(
                    service.sleeper_injury_snapshots(
                        db, league="L", roster="7",
                        as_of="2026-12-10T17:00:00+00:00"), [])
                # A repeat at the same issue timestamp preserves earlier rows
                # and appends by observation identity when the existing PDF
                # duplicate-diagnostic revision rule allocates a new issue
                # timestamp (append-only, never rewriting earlier rows).
                first_snapshots = db.execute(
                    "SELECT issued, body FROM snapshots ORDER BY issued"
                ).fetchall()
                self._refresh(
                    db, tmp, directory=_directory("Out"),
                    schedule=schedule, layout=_layout(status="Out"))
                rows_after_repeat = service.sleeper_injury_snapshots(
                    db, league="L", roster="7")
                self.assertGreaterEqual(len(rows_after_repeat), 1)
                self.assertEqual(rows_after_repeat[0]["body"], first_body)
                self.assertTrue(all(
                    row["payloadSha256"] == first_body["payloadSha256"]
                    for row in rows_after_repeat))
                snapshots_after = db.execute(
                    "SELECT issued, body FROM snapshots ORDER BY issued"
                ).fetchall()
                self.assertEqual(snapshots_after[:len(first_snapshots)],
                                 first_snapshots)
                latest_forecast = self._forecast(self._snapshot(db))
                self.assertEqual(latest_forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(
                    latest_forecast["availability"]["statusSource"],
                    "SLEEPER")
                rows_before_later = len(rows_after_repeat)
                # A later observation appends without rewriting earlier rows.
                later = "2026-12-10T18:30:00+00:00"
                self._refresh(
                    db, tmp, directory=_directory("Out"),
                    schedule=schedule,
                    layout=_layout(title="12/10/26 01:30 PM", status="Out"),
                    now=later)
                rows = service.sleeper_injury_snapshots(
                    db, league="L", roster="7")
                self.assertEqual(len(rows), rows_before_later + 1)
                self.assertEqual(rows[0]["body"], first_body)
                self.assertEqual(rows[-1]["observedAt"], later)
                self.assertEqual(
                    service.sleeper_injury_snapshots(
                        db, league="L", roster="7",
                        as_of=NOW)[0]["body"], first_body)
                # Persistence failure still publishes a live-only Sleeper zero.
                later2 = "2026-12-10T19:00:00+00:00"
                rows_before_failure = len(rows)
                with mock.patch.object(
                        service, "_persist_sleeper_injury_snapshot",
                        side_effect=RuntimeError("synthetic snapshot write fail")):
                    self._refresh(
                        db, tmp, directory=_directory("Out"),
                        schedule=schedule,
                        layout=_layout(title="12/10/26 02:00 PM",
                                       status="Out"),
                        now=later2)
                snapshot = self._snapshot(db, later2)
                forecast = self._forecast(snapshot)
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                availability = forecast["availability"]
                self.assertEqual(availability["statusSource"], "SLEEPER")
                self.assertTrue(availability["liveOnly"])
                self.assertEqual(availability["snapshotPersistence"],
                                 "live_only")
                source = snapshot["sources"]["injuries"]
                self.assertTrue(source["sleeper"]["liveOnly"])
                self.assertFalse(source["sleeper"]["persisted"])
                self.assertEqual(
                    source["primary"]["persistence"]["liveOnlyReason"],
                    "snapshot_persistence_failed")
                self.assertIn("synthetic snapshot write fail",
                              source["primary"]["persistence"]["error"])
                self.assertEqual(len(service.sleeper_injury_snapshots(
                    db, league="L", roster="7")), rows_before_failure)
                # Strict replay never uses live-only or persisted Sleeper rows.
                index = replay_origin.EvidenceIndex(db)
                evidence = index.evidence(
                    later2, policy="strict", include_team=True,
                    include_role_events=True, include_injuries=True,
                    scoring_weights=snapshot["scoringWeights"],
                    scoring_provenance="test_explicit",
                    model_version=service.VERSION, calibration_mode="none",
                    include_schedule=True, league="L", season="2026")
                strict_injury = evidence["injuries"].get((GAME_ID, "12345"))
                self.assertIsNotNone(strict_injury)
                self.assertEqual(strict_injury["source"],
                                 "NBA_INJURY_REPORT")
                self.assertNotEqual(strict_injury.get("statusSource"),
                                    "SLEEPER")
            finally:
                db.close()

    def test_f_identical_repeat_payload_is_idempotent_and_preserves_snapshot(self):
        with TemporaryDirectory(prefix="d36-idem-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                schedule = self._seed(db)
                self._refresh(
                    db, tmp, directory=_directory("Out"),
                    schedule=schedule, pdf_fail=True)
                first_snapshots = db.execute(
                    "SELECT issued, body FROM snapshots ORDER BY issued"
                ).fetchall()
                first_sleeper = service.sleeper_injury_snapshots(
                    db, league="L", roster="7")
                self.assertEqual(len(first_snapshots), 1)
                self.assertEqual(len(first_sleeper), 1)
                self._refresh(
                    db, tmp, directory=_directory("Out"),
                    schedule=schedule, pdf_fail=True)
                second_snapshots = db.execute(
                    "SELECT issued, body FROM snapshots ORDER BY issued"
                ).fetchall()
                second_sleeper = service.sleeper_injury_snapshots(
                    db, league="L", roster="7")
                self.assertEqual(second_snapshots, first_snapshots)
                self.assertEqual(len(second_sleeper), 1)
                self.assertEqual(second_sleeper[0]["body"],
                                 first_sleeper[0]["body"])
            finally:
                db.close()

    def test_f_lookup_is_read_only_and_sees_same_selected_source(self):
        with TemporaryDirectory(prefix="d36-lookup-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                schedule = self._seed(db)
                self._refresh(
                    db, tmp, directory=_directory("Out"),
                    schedule=schedule, layout=_layout(status="Out"))
                snapshot = self._snapshot(db)
                forecast = self._forecast(snapshot)
                expected_availability = forecast["availability"]
                counts_before = {
                    table: service.injury_report_history._count(db, table)
                    for table in ("injury_report_editions",
                                  "injury_report_edition_observations")
                }
                counts_before["snapshots"] = db.execute(
                    "SELECT COUNT(*) FROM snapshots").fetchone()[0]
                counts_before["sleeper_injury_snapshots"] = db.execute(
                    "SELECT COUNT(*) FROM sleeper_injury_snapshots"
                ).fetchone()[0]
                counts_before["inputs"] = db.execute(
                    "SELECT COUNT(*) FROM inputs").fetchone()[0]
                with mock.patch.object(
                        sources, "league_inputs",
                        side_effect=AssertionError("no fetch")), \
                        mock.patch.object(
                            sources, "http_json",
                            side_effect=AssertionError("no fetch")), \
                        mock.patch.object(
                            sources, "http_bytes",
                            side_effect=AssertionError("no fetch")):
                    player = service.player_view(snapshot, "12345")
                    roster = service.roster_view(snapshot)
                    searched = service.search(snapshot, "Test")
                self.assertEqual(
                    player["games"][0]["availability"]["statusSource"],
                    "SLEEPER")
                self.assertEqual(
                    player["games"][0]["availability"]["status"],
                    expected_availability["status"])
                roster_player = next(
                    row for row in roster["players"]
                    if row.get("playerId") == "12345")
                self.assertEqual(
                    roster_player["games"][0]["availability"]["statusSource"],
                    "SLEEPER")
                self.assertEqual(searched[0]["id"], "12345")
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM snapshots"
                               ).fetchone()[0], counts_before["snapshots"])
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM sleeper_injury_snapshots"
                    ).fetchone()[0],
                    counts_before["sleeper_injury_snapshots"])
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM inputs").fetchone()[0],
                    counts_before["inputs"])
                for table, count in counts_before.items():
                    if table in ("injury_report_editions",
                                 "injury_report_edition_observations"):
                        self.assertEqual(
                            service.injury_report_history._count(db, table),
                            count)
                # Scorecard refresh input consumption sees the same selected
                # zero basis for the issued snapshot.
                input_row = db.execute(
                    """SELECT forecast_basis FROM scorecard_inputs
                       WHERE league='L' AND roster='7' AND player='12345'
                         AND game=? AND issued_at=?""",
                    (GAME_ID, NOW)).fetchone()
                self.assertIsNotNone(input_row)
                self.assertEqual(input_row[0], "official_status_zero")
            finally:
                db.close()

    def test_g_offline_refresh_reports_primary_unavailable_and_keeps_pdf_path(self):
        with TemporaryDirectory(prefix="d36-offline-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                schedule = self._seed(db)
                # Seed a previously cached live Sleeper row; offline must not
                # treat it as a fresh primary observation or official row.
                service._put(db, "future_injuries", [[
                    GAME_ID, "12345", {
                        "gameId": GAME_ID, "playerId": "12345",
                        "status": "out", "statusRaw": "Out",
                        "statusSource": "SLEEPER", "observedAt": NOW,
                    }]])
                db.commit()
                # Offline PDF control continues to use official PDF Out.
                self._refresh(
                    db, tmp, directory=_directory("Out"),
                    schedule=schedule, layout=_layout(status="Out"),
                    offline=True)
                snapshot = self._snapshot(db)
                forecast = self._forecast(snapshot)
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "NBA_INJURY_REPORT")
                source = snapshot["sources"]["injuries"]
                self.assertFalse(source["primary"]["available"])
                self.assertEqual(source["primary"]["status"],
                                 "unavailable_offline")
            finally:
                db.close()
        # Offline refresh with only a cached Sleeper row and no official PDF
        # edition must not gate: no fresh primary observation exists offline.
        with TemporaryDirectory(prefix="d36-offline-cache-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                schedule = self._seed(db)
                service._put(db, "future_injuries", [[
                    GAME_ID, "12345", {
                        "gameId": GAME_ID, "playerId": "12345",
                        "status": "out", "statusRaw": "Out",
                        "statusSource": "SLEEPER", "observedAt": NOW,
                    }]])
                db.commit()
                self._refresh(
                    db, tmp, directory=_directory("Out"),
                    schedule=schedule, layout=None, pdf_fail=True,
                    offline=True)
                snapshot = self._snapshot(db)
                forecast = self._forecast(snapshot)
                self.assertEqual(forecast["forecastBasis"],
                                 "assumes_playing")
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "UNKNOWN")
                self.assertFalse(
                    snapshot["sources"]["injuries"]["primary"]["available"])
                self.assertEqual(
                    snapshot["sources"]["injuries"]["primary"]["status"],
                    "unavailable_offline")
            finally:
                db.close()

    def test_g_read_only_snapshot_reader_without_table_does_not_migrate(self):
        with TemporaryDirectory(prefix="d36-readonly-") as tmp:
            tmp = Path(tmp)
            db = service.connect(tmp / "refresh.sqlite3")
            try:
                db.execute("DROP TABLE sleeper_injury_snapshots")
                db.commit()
                self.assertEqual(
                    service.sleeper_injury_snapshots(db), [])
                exists = db.execute(
                    """SELECT name FROM sqlite_master WHERE type='table'
                       AND name='sleeper_injury_snapshots'""").fetchone()
                self.assertIsNone(exists)
                service.migrate_sleeper_injury_snapshots(db)
                service.migrate_sleeper_injury_snapshots(db)
                self.assertEqual(
                    service.sleeper_injury_snapshots(db), [])
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
