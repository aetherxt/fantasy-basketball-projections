"""D37 regression tests: per-stat per-game rates use valid-observation denominators.

Synthetic contract-only fixtures; no production/baseline database writes and
no network access.
"""
from __future__ import annotations

import http.client
import importlib
import json
import threading
import unittest
from datetime import date, timedelta
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from . import history_aggregates, player_outputs, service
from .service import connect, pack

WEIGHTS = {"pts": 1.0, "tf": -0.5, "ff": -1.0}
AS_OF = "2026-12-19T12:00:00+00:00"
CUTOFF = "2026-12-19"
STAT_VALUES = {
    "pts": 20, "fgm": 7, "fga": 16, "fg3m": 2, "fg3a": 5,
    "ftm": 4, "fta": 4, "oreb": 1, "dreb": 4, "ast": 6,
    "stl": 1, "blk": 1, "tov": 2,
}


def played_row(day, game, *, minutes=30.0, player="p1", team="DEN",
               opponent="LAL", discipline=True, **overrides):
    row = {
        "game": game, "date": day, "player": player, "team": team,
        "opponent": opponent, "min": minutes, "starter": True,
        "status": "played", "disciplineVerified": bool(discipline),
        "pf": 1, "tf": 0, "ff": 0,
    }
    row.update(STAT_VALUES)
    row.update(overrides)
    return row


def omit(row, *fields):
    for field in fields:
        row.pop(field, None)
    return row


def role_for(rows):
    return player_outputs.role_comparison(
        rows, WEIGHTS, as_of=AS_OF, cutoff_date=CUTOFF)


def assert_json_finite(test, value):
    encoded = json.dumps(value, allow_nan=False)
    test.assertIsInstance(encoded, str)


class PerStatDenominatorTest(unittest.TestCase):
    def test_reported_reproduction_missing_ast_uses_observed_games(self):
        first = played_row("2026-12-01", "g1", minutes=30.0, ast=6)
        second = omit(played_row("2026-12-02", "g2", minutes=30.0), "ast")
        role = role_for([first, second])
        recent = role["recent"]
        self.assertEqual(recent["playedGames"], 2)
        self.assertEqual(recent["perStat"]["ast"], {
            "sampleSize": 1,
            "missingGames": 1,
            "sampleMinutes": 30.0,
            "total": 6.0,
            "perGame": 6.0,
            "per36": 7.2,
        })
        # The missing row is not excluded from other valid stat fields.
        self.assertEqual(recent["perStat"]["pts"]["sampleSize"], 2)
        self.assertEqual(recent["perStat"]["pts"]["missingGames"], 0)
        self.assertEqual(recent["perStat"]["pts"]["sampleMinutes"], 60.0)
        self.assertEqual(recent["perStat"]["pts"]["total"], 40.0)
        self.assertEqual(recent["perStat"]["pts"]["perGame"], 20.0)

        resolved = history_aggregates.resolve_aggregate_entries(
            [first, second], WEIGHTS, cutoff_date=CUTOFF, as_of=AS_OF)
        stats = history_aggregates.per_stat_samples(resolved["playedEntries"])
        self.assertEqual(stats["perStat"]["ast"], recent["perStat"]["ast"])
        assert_json_finite(self, role)

    def test_all_fields_present_control_stays_unchanged(self):
        rows = [
            played_row("2026-12-01", "g1", minutes=30.0),
            played_row("2026-12-02", "g2", minutes=30.0),
            played_row("2026-12-03", "g3", minutes=30.0),
        ]
        recent = role_for(rows)["recent"]
        self.assertEqual(recent["playedGames"], 3)
        for field in history_aggregates.COUNTING_STAT_FIELDS:
            stat = recent["perStat"][field]
            expected_total = float(STAT_VALUES[field] * 3)
            self.assertEqual(stat["sampleSize"], 3, field)
            self.assertEqual(stat["missingGames"], 0, field)
            self.assertEqual(stat["sampleMinutes"], 90.0, field)
            self.assertEqual(stat["total"], expected_total, field)
            self.assertEqual(stat["perGame"], float(STAT_VALUES[field]), field)
            self.assertEqual(stat["perGame"] * stat["sampleSize"],
                             stat["total"], field)
            self.assertEqual(stat["per36"],
                             round(36.0 * expected_total / 90.0, 2), field)
        # Separate score-cohort denominators remain unchanged.
        self.assertEqual(recent["authoritativeGames"], 3)
        self.assertEqual(recent["provisionalGames"], 0)
        self.assertEqual(recent["unavailableScoreGames"], 0)
        self.assertEqual(recent["fptsTotal"], 60.0)
        self.assertEqual(recent["fptsPerGame"], 20.0)
        self.assertEqual(recent["authoritativeFptsPer36"],
                         round(36.0 * 60.0 / 90.0, 2))

    def test_field_absent_from_every_row_is_null_not_zero(self):
        rows = [
            omit(played_row("2026-12-01", "g1"), "ast"),
            omit(played_row("2026-12-02", "g2"), "ast"),
        ]
        recent = role_for(rows)["recent"]
        self.assertEqual(recent["playedGames"], 2)
        self.assertEqual(recent["perStat"]["ast"], {
            "sampleSize": 0,
            "missingGames": 2,
            "sampleMinutes": 0.0,
            "total": 0.0,
            "perGame": None,
            "per36": None,
        })
        self.assertEqual(recent["perStat"]["pts"]["sampleSize"], 2)
        self.assertEqual(recent["perStat"]["pts"]["perGame"], 20.0)

        empty = history_aggregates.per_stat_samples([])["perStat"]
        for field in history_aggregates.COUNTING_STAT_FIELDS:
            self.assertEqual(empty[field], {
                "sampleSize": 0,
                "missingGames": 0,
                "sampleMinutes": 0.0,
                "total": 0.0,
                "perGame": None,
                "per36": None,
            }, field)

    def test_multiple_missing_fields_in_different_games(self):
        rows = [
            omit(played_row("2026-12-01", "g1"), "ast"),
            omit(played_row("2026-12-02", "g2"), "ast", "stl", "blk"),
            omit(played_row("2026-12-03", "g3", ast=8), "blk"),
        ]
        rows[1]["ast"] = 4
        rows[0]["stl"] = 1
        rows[2]["stl"] = 3
        recent = role_for(rows)["recent"]
        self.assertEqual(recent["playedGames"], 3)
        expected = {
            "ast": (2, 1, 12.0, 6.0),
            "stl": (2, 1, 4.0, 2.0),
            "blk": (1, 2, 1.0, 1.0),
        }
        for field, (size, missing, total, per_game) in expected.items():
            stat = recent["perStat"][field]
            self.assertEqual(stat["sampleSize"], size, field)
            self.assertEqual(stat["missingGames"], missing, field)
            self.assertEqual(stat["total"], total, field)
            self.assertEqual(stat["perGame"], per_game, field)
            self.assertEqual(stat["perGame"] * stat["sampleSize"],
                             stat["total"], field)
        for field in history_aggregates.COUNTING_STAT_FIELDS:
            stat = recent["perStat"][field]
            self.assertEqual(stat["missingGames"],
                             recent["playedGames"] - stat["sampleSize"], field)
            if stat["sampleSize"]:
                self.assertEqual(stat["perGame"] * stat["sampleSize"],
                                 stat["total"], field)
            else:
                self.assertIsNone(stat["perGame"], field)
        # Neighbor valid counts from partially missing rows remain usable.
        self.assertEqual(recent["perStat"]["pts"]["sampleSize"], 3)
        self.assertEqual(recent["perStat"]["tov"]["sampleSize"], 3)
        self.assertEqual(recent["observedAttempts"], 60.0)
        assert_json_finite(self, recent)

    def test_invalid_nonfinite_and_negative_counts_follow_invalid_field_rules(self):
        rows = [
            played_row("2026-12-01", "g1", minutes=30.0, ast=6),
            played_row("2026-12-02", "g2", minutes=30.0, ast=-2),
            played_row("2026-12-03", "g3", minutes=30.0, ast=float("nan")),
            played_row("2026-12-04", "g4", minutes=30.0, ast="bad"),
        ]
        role = role_for(rows)
        recent = role["recent"]
        self.assertEqual(recent["playedGames"], 4)
        self.assertEqual(recent["perStat"]["ast"], {
            "sampleSize": 1,
            "missingGames": 3,
            "sampleMinutes": 30.0,
            "total": 6.0,
            "perGame": 6.0,
            "per36": 7.2,
        })
        self.assertEqual(recent["perStat"]["pts"]["sampleSize"], 4)
        self.assertEqual(recent["authoritativeGames"], 1)
        self.assertEqual(recent["unavailableScoreGames"], 3)
        entries = [
            history_aggregates.classify_aggregate_row(row, WEIGHTS)
            for row in rows
        ]
        self.assertEqual(entries[0]["participation"], "verified_played")
        self.assertEqual(entries[0]["stats"].get("ast"), 6)
        self.assertEqual(entries[0]["scoreStatus"], "authoritative")
        for entry in entries[1:]:
            self.assertEqual(entry["participation"], "verified_played")
            self.assertNotIn("ast", entry["stats"])
            self.assertEqual(entry["invalidStats"], ["ast"])
            self.assertEqual(entry["scoreStatus"], "unavailable")
            self.assertIn("INVALID_COUNT_EVIDENCE", entry["reasons"])
        assert_json_finite(self, role)

    def test_mixed_score_cohorts_count_each_valid_observation_once(self):
        rows = [
            played_row("2026-12-01", "g1", minutes=24.0, ast=6),
            played_row("2026-12-02", "g2", minutes=32.0, ast=4,
                       discipline=False),
            omit(played_row("2026-12-03", "g3", minutes=34.0, ast=8), "fgm"),
        ]
        role = role_for(rows)
        recent = role["recent"]
        self.assertEqual(recent["playedGames"], 3)
        self.assertEqual(recent["authoritativeGames"], 1)
        self.assertEqual(recent["provisionalGames"], 1)
        self.assertEqual(recent["unavailableScoreGames"], 1)
        ast = recent["perStat"]["ast"]
        self.assertEqual(ast["sampleSize"], 3)
        self.assertEqual(ast["missingGames"], 0)
        self.assertEqual(ast["sampleMinutes"], 90.0)
        self.assertEqual(ast["total"], 18.0)
        self.assertEqual(ast["perGame"], 6.0)
        self.assertEqual(ast["perGame"] * ast["sampleSize"], ast["total"])
        self.assertEqual(ast["per36"], 7.2)
        # Score-cohort minutes/totals/per-36 values are untouched.
        self.assertEqual(recent["authoritativeMinutes"], 24.0)
        self.assertEqual(recent["provisionalMinutes"], 32.0)
        self.assertEqual(recent["unavailableScoreMinutes"], 34.0)
        self.assertEqual(recent["fptsTotal"], 20.0)
        self.assertEqual(recent["provisionalFptsTotal"], 20.0)
        self.assertEqual(recent["authoritativeFptsPer36"],
                         round(36.0 * 20.0 / 24.0, 2))
        self.assertEqual(recent["provisionalFptsPer36"],
                         round(36.0 * 20.0 / 32.0, 2))
        self.assertEqual(role["scoreEvidence"]["authoritativeGames"], 1)
        self.assertEqual(role["scoreEvidence"]["provisionalGames"], 1)
        self.assertEqual(role["scoreEvidence"]["unavailableScoreGames"], 1)
        assert_json_finite(self, role)

    def test_per36_uses_valid_sample_minutes_not_full_window_minutes(self):
        rows = [
            played_row("2026-12-01", "g1", minutes=20.0, ast=2),
            played_row("2026-12-02", "g2", minutes=30.0, ast=3),
            played_row("2026-12-03", "g3", minutes=10.0, ast=1),
            omit(played_row("2026-12-04", "g4", minutes=40.0), "ast"),
        ]
        recent = role_for(rows)["recent"]
        self.assertEqual(recent["totalMinutes"], 100.0)
        ast = recent["perStat"]["ast"]
        self.assertEqual(ast["sampleSize"], 3)
        self.assertEqual(ast["missingGames"], 1)
        self.assertEqual(ast["sampleMinutes"], 60.0)
        self.assertEqual(ast["total"], 6.0)
        self.assertEqual(ast["perGame"], 2.0)
        self.assertEqual(ast["per36"], 3.6)
        self.assertNotEqual(ast["per36"], round(36.0 * 6.0 / 100.0, 2))
        pts = recent["perStat"]["pts"]
        self.assertEqual(pts["sampleSize"], 4)
        self.assertEqual(pts["sampleMinutes"], 100.0)
        self.assertEqual(pts["perGame"], 20.0)
        self.assertEqual(pts["per36"], 28.8)

    def test_every_stat_field_and_role_window_uses_valid_denominator(self):
        missing = {
            0: ("ftm",), 1: ("ftm",),
            7: ("fgm", "ast"), 8: ("pts", "fg3a"), 10: ("pts", "dreb"),
            12: ("pts", "dreb"), 15: ("fgm", "tov", "blk"),
            18: ("fga",), 20: ("ast",), 22: ("fg3a",), 24: ("tov",),
            25: ("oreb",),
            27: ("pts", "ast"), 28: ("fg3a", "stl"), 29: ("fg3m", "tov"),
            30: ("pts", "fg3a"), 31: ("fg3m",), 32: ("tov",),
            34: ("fta",),
        }
        rows = []
        for index in range(35):
            day = (date(2026, 1, 1) + timedelta(days=index)).isoformat()
            row = played_row(day, f"r{index:02d}", minutes=24.0 + index % 5)
            omit(row, *missing.get(index, ()))
            rows.append(row)
        role = player_outputs.role_comparison(
            rows, WEIGHTS, as_of="2026-03-01T12:00:00+00:00",
            cutoff_date="2026-03-01")
        self.assertEqual(role["totalPlayedGames"], 35)

        def expected(indices, field):
            present = [rows[i] for i in indices if field in rows[i]]
            sample_minutes = sum(float(rows[i]["min"]) for i in indices
                                 if field in rows[i])
            total = sum(float(rows[i][field]) for i in indices
                        if field in rows[i])
            size = len(present)
            return {
                "sampleSize": size,
                "missingGames": len(indices) - size,
                "sampleMinutes": round(sample_minutes, 2),
                "total": round(total, 2),
                "perGame": round(total / size, 2) if size else None,
                "per36": (round(36.0 * total / sample_minutes, 2)
                          if sample_minutes > 0 else None),
            }

        windows = {
            "recent": list(range(27, 35)),
            "prior": list(range(7, 27)),
        }
        for label, indices in windows.items():
            view = role[label]
            self.assertEqual(view["playedGames"], len(indices), label)
            for field in history_aggregates.COUNTING_STAT_FIELDS:
                stat = view["perStat"][field]
                self.assertEqual(stat, expected(indices, field),
                                 f"{label}.{field}")
                if stat["sampleSize"]:
                    self.assertEqual(stat["perGame"] * stat["sampleSize"],
                                     stat["total"], f"{label}.{field}")
                else:
                    self.assertIsNone(stat["perGame"], f"{label}.{field}")
                self.assertEqual(stat["missingGames"],
                                 view["playedGames"] - stat["sampleSize"],
                                 f"{label}.{field}")

        resolved = history_aggregates.resolve_aggregate_entries(
            rows, WEIGHTS, cutoff_date="2026-03-01",
            as_of="2026-03-01T12:00:00+00:00")
        all_stats = history_aggregates.per_stat_samples(
            resolved["playedEntries"])["perStat"]
        for field in history_aggregates.COUNTING_STAT_FIELDS:
            stat = all_stats[field]
            self.assertEqual(stat, expected(list(range(35)), field), field)
            self.assertEqual(stat["missingGames"],
                             35 - stat["sampleSize"], field)
            if stat["sampleSize"]:
                self.assertEqual(stat["perGame"] * stat["sampleSize"],
                                 stat["total"], field)
            else:
                self.assertIsNone(stat["perGame"], field)

        pooled = role["pooledPrior"]
        self.assertEqual(pooled["allObserved"]["observedGames"], 35)
        for label, indices in windows.items():
            evidence = pooled["windows"][label]
            self.assertEqual(evidence["observedGames"], len(indices), label)
            self.assertEqual(
                evidence["scoreEvidence"]["validStatSamples"],
                {field: expected(indices, field)["sampleSize"]
                 for field in ("fga", "fta")},
                label)
        self.assertEqual(
            pooled["allObserved"]["scoreEvidence"]["validStatSamples"],
            {field: expected(list(range(35)), field)["sampleSize"]
             for field in ("fga", "fta")})
        self.assertEqual(role["observedVersusPooled"]["recent"],
                         pooled["windows"]["recent"])
        self.assertEqual(role["observedVersusPooled"]["prior"],
                         pooled["windows"]["prior"])
        self.assertEqual(role["observedVersusPooled"]["all"],
                         pooled["allObserved"])
        assert_json_finite(self, role)

    def test_empty_rows_and_nonpositive_minutes_not_valid_denominator(self):
        empty_role = role_for([])
        recent = empty_role["recent"]
        self.assertEqual(recent["playedGames"], 0)
        for field in history_aggregates.COUNTING_STAT_FIELDS:
            self.assertEqual(recent["perStat"][field], {
                "sampleSize": 0,
                "missingGames": 0,
                "sampleMinutes": 0.0,
                "total": 0.0,
                "perGame": None,
                "per36": None,
            }, field)
        stats = history_aggregates.per_stat_samples([
            {"minutes": 30.0, "stats": {"ast": 6}},
            {"minutes": 0.0, "stats": {}},
            {"minutes": -5.0, "stats": {"ast": 2}},
        ])["perStat"]["ast"]
        self.assertEqual(stats, {
            "sampleSize": 1,
            "missingGames": 0,
            "sampleMinutes": 30.0,
            "total": 6.0,
            "perGame": 6.0,
            "per36": 7.2,
        })

    def test_service_player_history_and_api_history_response(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "d37_history.sqlite3"
            db = connect(path)
            pid = "1627750"
            try:
                rows = [
                    played_row("2026-12-01", "h1", minutes=30.0, player=pid),
                    omit(played_row("2026-12-02", "h2", minutes=30.0,
                                    player=pid), "ast"),
                ]
                service._save_appearances(
                    db, rows, "2026-12-19T00:00:00+00:00")
                snapshot = {
                    "schemaVersion": 1,
                    "modelVersion": "quarter-role-closing-6",
                    "scoringVersion": "s1",
                    "issuedAt": "2026-12-19T10:27:02+00:00",
                    "dataThrough": "2026-12-02",
                    "leagueId": "1",
                    "leagueName": "L",
                    "rosterId": "7",
                    "username": "u",
                    "currentWeek": 10,
                    "sources": {},
                    "state": "complete",
                    "validation": None,
                    "scoringWeights": dict(WEIGHTS),
                    "scheduleWeeksByDate": {
                        "2026-12-01": 10, "2026-12-02": 10,
                    },
                    "people": {
                        pid: {
                            "id": pid, "name": "Test Player", "team": "DEN",
                            "nbaTeamId": "1610612743",
                        },
                    },
                    "forecasts": {pid: []},
                    "results": {},
                    "forms": {},
                    "roster": [{
                        "playerId": pid, "sleeperId": "1",
                        "name": "Test Player",
                    }],
                }
                db.execute(
                    "INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
                    ("1", "7", snapshot["issuedAt"], pack(snapshot)))
                db.commit()
                result = service.player_history(
                    db, snapshot, pid, 10, "appearances")
                recent = result["roleComparison"]["recent"]
                self.assertEqual(recent["playedGames"], 2)
                self.assertEqual(recent["perStat"]["ast"], {
                    "sampleSize": 1,
                    "missingGames": 1,
                    "sampleMinutes": 30.0,
                    "total": 6.0,
                    "perGame": 6.0,
                    "per36": 7.2,
                })
                self.assertEqual(recent["perStat"]["pts"]["perGame"], 20.0)
                assert_json_finite(self, result)

                cli_main = importlib.import_module("fantasy_projections.__main__")
                server = ThreadingHTTPServer(
                    ("127.0.0.1", 0), cli_main.handler(str(path)))
                thread = threading.Thread(
                    target=server.serve_forever, daemon=True)
                thread.start()
                connection = None
                try:
                    connection = http.client.HTTPConnection(
                        "127.0.0.1", server.server_port)
                    connection.request(
                        "GET",
                        f"/api/v1/leagues/1/players/{pid}/history?lastN=10")
                    response = connection.getresponse()
                    body = json.loads(response.read())
                    self.assertEqual(response.status, 200, body)
                    api_recent = body["roleComparison"]["recent"]
                    self.assertEqual(api_recent["perStat"]["ast"],
                                     recent["perStat"]["ast"])
                    self.assertEqual(
                        api_recent["perStat"]["ast"]["perGame"], 6.0)
                finally:
                    if connection is not None:
                        connection.close()
                    server.shutdown()
                    server.server_close()
                    thread.join(timeout=5)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
