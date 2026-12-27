"""Offline tests for A11b source coverage adapters.

All fixtures are synthetic cache files and synthetic schedule/appearance rows
written into temporary directories. No network calls and no shared production
databases or archives are touched.
"""
import copy
import gzip
import hashlib
import io
import json
import os
import sqlite3
import sys
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from fantasy_projections import advanced_stats as adv
from fantasy_projections import service
from fantasy_projections import source_coverage as sc
from fantasy_projections import sources

NAMES = {
    "1001": "Alice Alpha",
    "1002": "Bob Beta",
    "1003": "Cara Gamma",
    "1004": "Cara Gamma",
    "1005": "Dana Delta",
}

TEAM_IDS = {abbr: adv.TEAM_ABBR_TO_ID[abbr] for abbr in (
    "ORL", "BOS", "MIA", "DEN", "NYK", "TOR", "PHX", "LAL", "UTA", "SAC")}

TEAM_CITY_NAME = {
    "ORL": ("Orlando", "Magic"),
    "BOS": ("Boston", "Celtics"),
    "MIA": ("Miami", "Heat"),
    "DEN": ("Denver", "Nuggets"),
    "NYK": ("New York", "Knicks"),
    "TOR": ("Toronto", "Raptors"),
    "PHX": ("Phoenix", "Suns"),
    "LAL": ("Los Angeles", "Lakers"),
    "UTA": ("Utah", "Jazz"),
    "SAC": ("Sacramento", "Kings"),
}

BASE_ROW = {
    "GameId": "0022600001",
    "Date": "2026-11-16",
    "Team": "ORL",
    "Opponent": "BOS",
    "Minutes": "32:30",
    "Points": 20,
    "FG2M": 5,
    "FG2A": 8,
    "FG3M": 2,
    "FG3A": 5,
    "FTA": 4,
    "FtPoints": 4,
    "AtRimFGA": 3,
    "ShortMidRangeFGA": 2,
    "LongMidRangeFGA": 3,
    "Arc3FGA": 4,
    "Corner3FGA": 1,
    "AtRimFGM": 3,
    "ShortMidRangeFGM": 1,
    "LongMidRangeFGM": 1,
    "Arc3FGM": 2,
    "OffRebounds": 1,
    "DefRebounds": 4,
    "Rebounds": 5,
    "Assists": 6,
    "Steals": 1,
    "Turnovers": 3,
    "Fouls": 2,
    "OffPoss": 90,
    "DefPoss": 85,
    "TotalPoss": 175,
    "OnOffRtg": 115.5,
    "OnDefRtg": 108.0,
    "Usage": 24.5,
    "PlusMinus": 7,
    "ShotQualityAvg": 0.512,
    "PtsAssisted2s": 4,
    "PtsAssisted3s": 6,
    "Avg2ptShotDistance": 10.2,
    "Avg3ptShotDistance": 24.8,
    "EfgPct": 0.55,
    "TsPct": 0.60,
}


def _epoch(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def _row(**updates):
    row = copy.deepcopy(BASE_ROW)
    row.update(updates)
    return row


def _row_for(game, day, team, opponent, **updates):
    return _row(GameId=game, Date=day, Team=team, Opponent=opponent, **updates)


def _cache_payload(rows, name):
    return {
        "single_row_table_data": {"Name": name, "ShortName": name.split()[0]},
        "multi_row_table_data": rows,
    }


def write_cache(root, pid, rows, *, mtime, name=None, filename=None,
                payload=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if filename is None:
        if pid is None:
            raise ValueError("filename required when pid is None")
        filename = sc.pbpstats_cache_filename(pid)
    if payload is None:
        payload = _cache_payload(rows, name if name is not None
                                 else NAMES.get(str(pid), "Test Player"))
    raw = gzip.compress(json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                        compresslevel=4, mtime=0)
    path = root / filename
    path.write_bytes(raw)
    epoch = _epoch(mtime) if isinstance(mtime, str) else float(mtime)
    os.utime(path, (epoch, epoch))
    return path


def _schedule_game(game_id, day, home, away, tipoff_utc):
    def team(abbr):
        city, name = TEAM_CITY_NAME[abbr]
        return {"teamId": int(TEAM_IDS[abbr]), "teamTricode": abbr,
                "teamCity": city, "teamName": name}
    return {
        "gameId": game_id,
        "gameDateEst": f"{day}T00:00:00Z",
        "gameDateTimeUTC": tipoff_utc,
        "weekNumber": 1,
        "homeTeam": team(home),
        "awayTeam": team(away),
        "gameStatus": 3,
        "postponedStatus": "",
    }


def seed_schedule(db, games):
    payload = {"leagueSchedule": {"gameDates": [{"games": games}]}}
    db.execute("INSERT OR REPLACE INTO inputs VALUES ('schedule', ?)",
               (sc._pack([payload, "2026-11-15T00:00:00+00:00"]),))
    db.commit()


def seed_appearance(db, game, player, day, team, opponent, *, status="played",
                    minutes=32.5):
    row = {
        "game": game, "player": str(player), "date": day,
        "team": str(TEAM_IDS[team]) if team in TEAM_IDS else str(team),
        "opponent": str(TEAM_IDS[opponent]) if opponent in TEAM_IDS else str(opponent),
        "status": status, "min": minutes,
    }
    db.execute("INSERT OR REPLACE INTO appearances(game,player,date,body,known_from) "
               "VALUES (?,?,?,?,?)",
               (game, str(player), day, sc._pack(row),
                "2026-11-01T00:00:00+00:00"))
    db.commit()


REPORT_LAYOUT = """\
                             Injury Report: 11/16/26 02:15 AM

Game Date    Game Time    Matchup   Team                        Player Name         Current Status   Reason

11/16/2026   07:00 (ET)   ORL@BOS   Orlando Magic               Alpha, Alice       Out              Injury/Illness - Knee

                                                                Rocky, Rookie      Questionable     Injury/Illness - Ankle
\f                             Injury Report: 11/16/26 02:15 AM
                                                                Gamma, Cara        Out              Injury/Illness - Back
                                    Boston Celtics                                                 NOT YET SUBMITTED
11/16/2026   09:00 (ET)   MIA@DEN   Miami Heat                  Unknown, Player    Out              Injury/Illness - Back
                                    Denver Nuggets              Beta, Bob          Available        Injury/Illness - Rest
11/16/2026   08:30 (ET)   PHX@LAL
11/17/2026   07:30 (ET)   NYK@TOR   New York Knicks                                                NOT YET SUBMITTED
                                    Toronto Raptors                                                NOT YET SUBMITTED
"""


def report_schedule_games():
    return [
        _schedule_game("0022600301", "2026-11-16", "BOS", "ORL",
                       "2026-11-17T00:30:00Z"),
        _schedule_game("0022600302", "2026-11-16", "DEN", "MIA",
                       "2026-11-17T02:00:00Z"),
        _schedule_game("0022600303", "2026-11-16", "LAL", "PHX",
                       "2026-11-17T03:30:00Z"),
        _schedule_game("0022600304", "2026-11-16", "SAC", "UTA",
                       "2026-11-17T04:00:00Z"),
        _schedule_game("0022600305", "2026-11-17", "TOR", "NYK",
                       "2026-11-18T00:30:00Z"),
    ]


class SourceCoverageBase(unittest.TestCase):
    def setUp(self):
        self._temp = TemporaryDirectory()
        self.temp = Path(self._temp.name)
        self.workspace = self.temp / "workspace"
        self.canonical = self.workspace / "data" / "historical-cache"
        self.research = (self.workspace / "research" / "test-cache" /
                         "data" / "historical-cache")
        self.names_path = self.temp / "names.json"
        self.names_path.write_text(json.dumps(NAMES), encoding="utf-8")
        self.db_path = self.temp / "db.sqlite3"
        self.db = service.connect(self.db_path)
        seed_appearance(self.db, "0022600001", "1001", "2026-11-16",
                        "ORL", "BOS", minutes=32.5)
        seed_appearance(self.db, "0022600002", "1002", "2026-11-17",
                        "BOS", "ORL", minutes=30.0)
        seed_appearance(self.db, "0022600003", "1005", "2026-11-18",
                        "ORL", "BOS", minutes=5.0)
        seed_appearance(self.db, "0022600004", "1005", "2026-11-19",
                        "ORL", "BOS", status="dnp", minutes=0.0)

    def tearDown(self):
        self.db.close()
        self._temp.cleanup()

    def specs(self, *roots):
        if roots:
            return list(roots)
        return [
            {"root": "canonical_data", "role": "canonical",
             "path": str(self.canonical)},
            {"root": "research_cache", "role": "research",
             "path": str(self.research)},
        ]


class SourceCoverageCacheTest(SourceCoverageBase):
    def test_url_binding_inventory_and_unverified_handling(self):
        self.assertEqual(
            sc.pbpstats_game_log_url("1001"),
            "https://api.pbpstats.com/get-game-logs/nba"
            "?Season=2025-26%2C2026-27&SeasonType=Regular+Season"
            "&EntityType=Player&EntityId=1001")
        expected_name = hashlib.sha256(
            sc.pbpstats_game_log_url("1001").encode()).hexdigest() + ".json.gz"
        self.assertEqual(sc.pbpstats_cache_filename("1001"), expected_name)
        path = write_cache(self.canonical, "1001", [_row()],
                           mtime="2026-11-17T10:00:00Z")
        self.assertEqual(path.name, expected_name)
        inventory = sc.inventory_cache_roots(
            self.specs(), names=NAMES, workspace=self.workspace)
        summary = inventory["summary"]
        self.assertEqual(summary["fileCount"], 1)
        self.assertEqual(summary["rowCount"], 1)
        self.assertEqual(summary["urlVerifiedFiles"], 1)
        self.assertEqual(summary["urlMismatchCount"], 0)
        self.assertEqual(summary["nameMismatchCount"], 0)
        self.assertEqual(summary["distinctBoundPlayers"], 1)
        self.assertEqual(summary["observedAtMin"], "2026-11-17T10:00:00+00:00")
        self.assertEqual(summary["dateMin"], "2026-11-16")
        self.assertEqual(summary["dateMax"], "2026-11-16")

        # Unknown filename hash fails closed by default and can be skipped/reported.
        bad_root = self.workspace / "research" / "bad-cache"
        write_cache(bad_root, None, [_row()],
                    mtime="2026-11-17T11:00:00Z",
                    filename="deadbeef" * 8 + ".json.gz",
                    payload=_cache_payload([_row()], "Alice Alpha"))
        specs = self.specs(
            self.specs()[0],
            {"root": "bad_cache", "role": "research", "path": str(bad_root)})
        inventory = sc.inventory_cache_roots(
            specs, names=NAMES, workspace=self.workspace)
        self.assertEqual(inventory["summary"]["urlMismatchCount"], 1)
        self.assertEqual(
            inventory["summary"]["urlMismatchFiles"][0]["failureReason"],
            "filename_hash_not_bound_to_known_player")
        with self.assertRaises(sc.SourceCoverageError):
            sc.build_pbpstats_records(
                self.db, specs, names=NAMES, workspace=self.workspace)
        records, evidence = sc.build_pbpstats_records(
            self.db, specs, names=NAMES, workspace=self.workspace,
            strict_url=False)
        self.assertEqual(len(records), 1)
        self.assertEqual(evidence["filesConsidered"], 2)
        self.assertEqual(evidence["filesSelected"], 1)
        self.assertEqual(evidence["unverifiedRowsSkipped"], 1)
        self.assertEqual(evidence["unverifiedFiles"][0]["root"], "bad_cache")

        # URL-verified file with mismatched provider name is rejected per row.
        self.db.execute("DELETE FROM player_advanced_features")
        seed_appearance(self.db, "0022600006", "1002", "2026-11-21",
                        "BOS", "ORL", minutes=30.0)
        write_cache(self.research, "1002",
                    [_row_for("0022600006", "2026-11-21", "BOS", "ORL")],
                    mtime="2026-11-22T10:00:00Z", name="Wrong Player Name")
        records, evidence = sc.build_pbpstats_records(
            self.db, self.specs(), names=NAMES, workspace=self.workspace)
        self.assertEqual(len(records), 1)
        self.assertEqual(evidence["rejectedRows"], 1)
        self.assertEqual(evidence["rejectedReasons"],
                         {"provider_name_mismatch": 1})
        inventory = sc.inventory_cache_roots(
            self.specs(), names=NAMES, workspace=self.workspace)
        self.assertEqual(inventory["summary"]["nameMismatchCount"], 1)
        self.assertFalse(inventory["roots"][1]["files"][0]
                         ["nameMatchesFilenamePlayer"])

    def test_mapping_sparse_zero_percent_recompute_and_provider_values(self):
        write_cache(self.canonical, "1001", [_row()],
                    mtime="2026-11-17T10:00:00.500000Z")
        records, evidence = sc.build_pbpstats_records(
            self.db, self.specs(), names=NAMES, workspace=self.workspace)
        self.assertEqual(len(records), 1)
        self.assertEqual(evidence["rowsRead"], 1)
        self.assertEqual(evidence["matchedRows"], 1)
        self.assertEqual(evidence["rejectedRows"], 0)
        self.assertEqual(evidence["recordsPrepared"], 1)
        self.assertEqual(evidence["filesSelected"], 1)
        record = records[0]
        self.assertEqual(record["featureVersion"], sc.PBPSTATS_FEATURE_VERSION)
        self.assertEqual(record["provider"], sc.PBPSTATS_PROVIDER)
        self.assertEqual(record["source"], sc.PBPSTATS_SOURCE)
        self.assertTrue(record["sourceRevision"].startswith(
            "pbpstats-game-log-cache-sha256:"))
        self.assertEqual(record["game"], "0022600001")
        self.assertEqual(record["player"], "1001")
        self.assertEqual(record["team"], TEAM_IDS["ORL"])
        self.assertEqual(record["opponent"], TEAM_IDS["BOS"])
        self.assertEqual(record["observationDate"], "2026-11-16")
        self.assertEqual(record["season"], 2027)
        self.assertEqual(record["observedAt"], "2026-11-17T10:00:00+00:00")
        self.assertEqual(record["availableFrom"], "2026-11-17T10:00:00+00:00")
        self.assertEqual(record["availabilityBasis"],
                         "verified_cache_file_mtime_utc")
        self.assertTrue(record["sourceFileMtime"].startswith(
            "2026-11-17T10:00:00.500000"))
        self.assertEqual(record["cacheRoot"], "canonical_data")
        self.assertEqual(record["cacheRootRole"], "canonical")
        self.assertTrue(record["sourceUrlVerified"])
        self.assertEqual(record["sourceUrl"],
                         sc.pbpstats_game_log_url("1001"))
        self.assertEqual(record["providerPlayerName"], "Alice Alpha")
        self.assertEqual(record["providerTeamAbbr"], "ORL")
        self.assertEqual(record["providerOpponentAbbr"], "BOS")
        self.assertEqual(record["revisionIndex"], 0)
        self.assertEqual(record["revisionsForGamePlayer"], 1)
        self.assertIsNone(record["supersedesAvailableFrom"])
        self.assertEqual(record["observationCountForRevision"], 1)
        self.assertTrue(record["explanatoryOnly"])
        self.assertFalse(record["affectsDefaultForecast"])
        values = record["values"]
        self.assertEqual(values["minutes"], 32.5)
        self.assertEqual(values["pts"], 20)
        self.assertEqual(values["fgm"], 7)
        self.assertEqual(values["fga"], 13)
        self.assertEqual(values["fg3m"], 2)
        self.assertEqual(values["fg3a"], 5)
        self.assertEqual(values["fta"], 4)
        self.assertEqual(values["ftm"], 4)
        self.assertEqual(values["oreb"], 1)
        self.assertEqual(values["dreb"], 4)
        self.assertEqual(values["reb"], 5)
        self.assertEqual(values["ast"], 6)
        self.assertEqual(values["stl"], 1)
        self.assertEqual(values["blk"], 0)  # sparse absent counting field -> zero
        self.assertEqual(values["tov"], 3)
        self.assertEqual(values["pf"], 2)
        self.assertEqual(values["plusMinus"], 7)
        self.assertEqual(values["usgPct"], 24.5)  # already percent
        self.assertEqual(values["offRtg"], 115.5)
        self.assertEqual(values["defRtg"], 108.0)
        self.assertEqual(values["netRtg"], 7.5)
        self.assertEqual(values["onCourtOffPoss"], 90.0)
        self.assertEqual(values["onCourtDefPoss"], 85.0)
        self.assertEqual(values["onCourtTotalPoss"], 175.0)
        self.assertEqual(values["rimFga"], 3)
        self.assertEqual(values["shortMidFga"], 2)
        self.assertEqual(values["longMidFga"], 3)
        self.assertEqual(values["threePa"], 5)
        self.assertEqual(values["pbpFga"], 13)
        self.assertEqual(values["pbpFgm"], 7)
        self.assertEqual(values["pbpFta"], 4)
        # Canonical percentages are recomputed from counts, not provider fractions.
        self.assertAlmostEqual(values["efgPct"], 8.0 / 13.0 * 100.0, places=3)
        self.assertAlmostEqual(values["tsPct"],
                               20.0 / (2.0 * (13.0 + 0.44 * 4.0)) * 100.0,
                               places=3)
        self.assertIn("Blocks", record["sparseZeroProviderFields"])
        self.assertIn("Corner3FGM", record["sparseZeroProviderFields"])
        self.assertEqual(record["missingFields"], [])
        self.assertEqual(record["imputedFields"], [])
        # Raw provider fields stay under providerValues with provider semantics.
        self.assertEqual(record["providerValues"]["ShotQualityAvg"], 0.512)
        self.assertEqual(record["providerValues"]["PtsAssisted2s"], 4)
        self.assertEqual(record["providerValues"]["EfgPct"], 0.55)
        self.assertNotIn("GameId", record["providerValues"])
        self.assertNotIn("ShotQualityAvg", values)
        self.assertNotIn("assistedFgm", values)
        self.assertNotIn("avgShotDistanceFeet", values)
        self.assertNotIn("touches", values)
        self.assertIn("touches", record["unavailableFields"])
        self.assertIn("reboundChances", record["unavailableFields"])
        self.assertIn("assistedFgm", record["unavailableFields"])
        self.assertIn("teamPossessions", record["unavailableFields"])
        self.assertIn("pace", record["unavailableFields"])

        evidence_import = sc.import_pbpstats_cache(
            self.db, self.specs(), names=NAMES, workspace=self.workspace)
        self.assertEqual(evidence_import["rowsStoredThisImport"], 1)
        self.assertEqual(evidence_import["rowsInDatabaseForFeatureVersion"], 1)
        self.assertEqual(
            evidence_import["defaultFeatureVersionRowsInDatabase"], 0)
        metadata = adv.load_feature_metadata(
            self.db, version=sc.PBPSTATS_FEATURE_VERSION)
        self.assertEqual(sorted(metadata), [
            f"advanced_features:{sc.PBPSTATS_FEATURE_VERSION}:definitions",
            f"advanced_features:{sc.PBPSTATS_FEATURE_VERSION}:sources"])
        definitions_payload = metadata[
            f"advanced_features:{sc.PBPSTATS_FEATURE_VERSION}:definitions"]
        self.assertEqual(definitions_payload["featureVersion"],
                         sc.PBPSTATS_FEATURE_VERSION)
        self.assertEqual(definitions_payload["defaultFeatureVersionUnchanged"],
                         adv.FEATURE_VERSION)
        self.assertTrue(definitions_payload["explanatoryOnly"])
        self.assertIn("touches", definitions_payload["unavailableFields"])
        self.assertEqual(adv.load_feature_metadata(self.db), {})
        self.assertEqual(adv.FEATURE_VERSION, "advanced-box-pbp-1")
        # Idempotent re-import keeps the same primary-key rows.
        again = sc.import_pbpstats_cache(
            self.db, self.specs(), names=NAMES, workspace=self.workspace)
        self.assertEqual(again["rowsInDatabaseForFeatureVersion"], 1)
        self.assertEqual(self.db.execute(
            "SELECT COUNT(*) FROM player_advanced_features").fetchone()[0], 1)

    def test_zero_fga_and_missing_noncount_fields_not_inferred(self):
        row = _row_for("0022600003", "2026-11-18", "ORL", "BOS")
        for key in list(row):
            if key not in ("GameId", "Date", "Team", "Opponent", "Minutes"):
                row.pop(key)
        row["Minutes"] = "5:00"
        write_cache(self.canonical, "1005", [row],
                    mtime="2026-11-19T10:00:00Z")
        records, evidence = sc.build_pbpstats_records(
            self.db, self.specs(), names=NAMES, workspace=self.workspace)
        self.assertEqual(len(records), 1)
        self.assertEqual(evidence["rejectedRows"], 0)
        record = records[0]
        values = record["values"]
        self.assertEqual(values["minutes"], 5.0)
        self.assertEqual(values["pts"], 0)
        self.assertEqual(values["fga"], 0)
        self.assertEqual(values["fgm"], 0)
        self.assertEqual(values["fg3a"], 0)
        self.assertEqual(values["fta"], 0)
        self.assertEqual(values["reb"], 0)
        self.assertEqual(values["ast"], 0)
        self.assertEqual(values["tov"], 0)
        # Non-counting absent fields are not fabricated as zeros.
        for key in ("plusMinus", "usgPct", "offRtg", "defRtg", "netRtg",
                    "efgPct", "tsPct", "onCourtOffPoss", "onCourtDefPoss",
                    "onCourtTotalPoss"):
            self.assertNotIn(key, values)
            self.assertIn(key, record["missingFields"])
        self.assertIn("Blocks", record["sparseZeroProviderFields"])
        self.assertIn("Points", record["sparseZeroProviderFields"])
        # Total possessions derived only when both off/def are present.
        row2 = _row_for("0022600001", "2026-11-16", "ORL", "BOS")
        row2.pop("TotalPoss")
        row2.pop("PlusMinus")
        row2.pop("Usage")
        write_cache(self.research, "1001", [row2],
                    mtime="2026-11-17T11:00:00Z")
        records, _ = sc.build_pbpstats_records(
            self.db, self.specs(), names=NAMES, workspace=self.workspace)
        by_player = {item["player"]: item for item in records}
        record2 = by_player["1001"]
        self.assertEqual(record2["values"]["onCourtTotalPoss"], 175.0)
        self.assertIn("plusMinus", record2["missingFields"])
        self.assertIn("usgPct", record2["missingFields"])
        row3 = copy.deepcopy(row2)
        row3.pop("DefPoss")
        write_cache(self.research, "1001", [row3],
                    mtime="2026-11-17T12:00:00Z")
        records, _ = sc.build_pbpstats_records(
            self.db, self.specs(), names=NAMES, workspace=self.workspace)
        record3 = next(item for item in records if item["player"] == "1001")
        self.assertNotIn("onCourtTotalPoss", record3["values"])
        self.assertNotIn("onCourtDefPoss", record3["values"])
        self.assertIn("onCourtTotalPoss", record3["missingFields"])

    def test_identity_validation_rejections_recorded(self):
        rows = [
            _row(),
            _row(Date="2026-11-15"),
            _row(Team="BOS"),
            _row(Opponent="MIA"),
            _row(Minutes="0:00"),
            _row(Minutes="bad"),
            _row(Points=21),
            _row(Rebounds=6),
            _row(GameId="12345"),
            _row(Assists="six"),
            _row(PlusMinus="x"),
        ]
        write_cache(self.canonical, "1001", rows,
                    mtime="2026-11-17T10:00:00Z")
        analysis = sc.analyze_cache_against_db(
            self.db, self.specs(), names=NAMES, workspace=self.workspace)
        self.assertEqual(analysis["rowsRead"], 11)
        self.assertEqual(analysis["matchedRows"], 1)
        self.assertEqual(analysis["rejectedRows"], 10)
        reasons = analysis["rejectedReasons"]
        for key in ("date_mismatch", "team_mismatch", "opponent_mismatch",
                    "nonpositive:Minutes", "invalid:Minutes",
                    "identity_mismatch:points", "identity_mismatch:rebounds",
                    "invalid:GameId", "invalid_numeric:Assists",
                    "invalid_numeric:PlusMinus", "no_local_played_appearance"):
            self.assertIn(key, reasons)
        self.assertEqual(reasons["no_local_played_appearance"], 1)
        records, evidence = sc.build_pbpstats_records(
            self.db, self.specs(), names=NAMES, workspace=self.workspace)
        self.assertEqual(len(records), 1)
        self.assertEqual(evidence["rowsRead"], 11)
        self.assertEqual(evidence["matchedRows"], 1)
        self.assertEqual(evidence["rejectedRows"], 10)
        self.assertGreater(evidence["rejectedIssueCount"], 10)
        self.assertEqual(len(evidence["rejectedSamples"]), 10)
        # Local non-played status is rejected, not treated as an appearance.
        write_cache(self.research, "1005",
                    [_row_for("0022600004", "2026-11-19", "ORL", "BOS")],
                    mtime="2026-11-20T10:00:00Z")
        analysis = sc.analyze_cache_against_db(
            self.db, self.specs(), names=NAMES, workspace=self.workspace)
        self.assertGreaterEqual(analysis["rejectedReasons"]
                                ["no_local_played_appearance"], 1)
        # Identity mismatch analysis includes raw provider field differences.
        self.assertTrue(analysis["identityFieldsValidated"])
        self.assertTrue(analysis["internalIdentitiesVerified"])

    def test_duplicate_dedup_earliest_mtime_and_canonical_tiebreak(self):
        payload = _cache_payload([_row()], "Alice Alpha")
        write_cache(self.canonical, "1001", [_row()], payload=payload,
                    mtime="2026-11-17T11:00:00.250000Z")
        write_cache(self.research, "1001", [_row()], payload=payload,
                    mtime="2026-11-17T10:00:00.500000Z")
        analysis = sc.analyze_cache_against_db(
            self.db, self.specs(), names=NAMES, workspace=self.workspace)
        self.assertEqual(analysis["matchedRows"], 2)
        self.assertEqual(analysis["matchedUniquePairs"], 1)
        self.assertEqual(analysis["identicalDuplicatePairs"], 1)
        self.assertEqual(analysis["conflictingPairs"], 0)
        self.assertEqual(analysis["selectedRevisions"], 1)
        self.assertEqual(analysis["collapsedDuplicateObservations"], 1)
        records, evidence = sc.build_pbpstats_records(
            self.db, self.specs(), names=NAMES, workspace=self.workspace)
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["availableFrom"], "2026-11-17T10:00:00+00:00")
        self.assertTrue(record["sourceFileMtime"].startswith(
            "2026-11-17T10:00:00.500000"))
        self.assertEqual(record["cacheRoot"], "research_cache")
        self.assertEqual(record["observationCountForRevision"], 2)
        self.assertEqual(evidence["duplicatePairsCollapsed"], 1)
        self.assertEqual(evidence["duplicateObservationsCollapsed"], 1)
        # Same mtime tie-break prefers canonical role.
        for path in (self.canonical / sc.pbpstats_cache_filename("1001"),
                     self.research / sc.pbpstats_cache_filename("1001")):
            os.utime(path, (_epoch("2026-11-17T12:00:00Z"),) * 2)
        records, _ = sc.build_pbpstats_records(
            self.db, self.specs(), names=NAMES, workspace=self.workspace)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["cacheRoot"], "canonical_data")
        self.assertEqual(records[0]["cacheRootRole"], "canonical")
        self.assertEqual(records[0]["observationCountForRevision"], 2)

    def test_conflicting_revisions_as_of_and_observed_before(self):
        first_sha = None
        first_path = write_cache(
            self.canonical, "1001", [_row()],
            mtime="2026-11-17T10:00:00Z")
        first_sha = hashlib.sha256(first_path.read_bytes()).hexdigest()
        second_path = write_cache(
            self.research, "1001", [_row(Assists=7)],
            mtime="2026-11-18T11:30:45Z")
        second_sha = hashlib.sha256(second_path.read_bytes()).hexdigest()
        analysis = sc.analyze_cache_against_db(
            self.db, self.specs(), names=NAMES, workspace=self.workspace)
        self.assertEqual(analysis["conflictingPairs"], 1)
        self.assertEqual(analysis["selectedRevisions"], 2)
        conflict = analysis["conflicts"][0]
        self.assertEqual((conflict["game"], conflict["player"]),
                         ("0022600001", "1001"))
        self.assertEqual(conflict["differingFields"]["Assists"], [6, 7])
        self.assertEqual(conflict["availableFrom"], [
            "2026-11-17T10:00:00+00:00", "2026-11-18T11:30:45+00:00"])
        self.assertEqual(analysis["ambiguousSameTimestampConflicts"], [])

        records, evidence = sc.build_pbpstats_records(
            self.db, self.specs(), names=NAMES, workspace=self.workspace)
        self.assertEqual(len(records), 2)
        self.assertEqual(evidence["conflictingPairs"], 1)
        self.assertEqual(records[0]["revisionIndex"], 0)
        self.assertEqual(records[1]["revisionIndex"], 1)
        self.assertEqual(records[1]["revisionsForGamePlayer"], 2)
        self.assertIsNone(records[0]["supersedesAvailableFrom"])
        self.assertEqual(records[1]["supersedesAvailableFrom"],
                         records[0]["availableFrom"])
        self.assertEqual(records[0]["values"]["ast"], 6)
        self.assertEqual(records[1]["values"]["ast"], 7)
        self.assertEqual(records[0]["sourceRevision"],
                         f"pbpstats-game-log-cache-sha256:{first_sha}")
        self.assertEqual(records[1]["sourceRevision"],
                         f"pbpstats-game-log-cache-sha256:{second_sha}")
        sc.import_pbpstats_cache(
            self.db, self.specs(), names=NAMES, workspace=self.workspace)
        self.assertEqual(self.db.execute(
            "SELECT COUNT(*) FROM player_advanced_features WHERE feature_version=?",
            (sc.PBPSTATS_FEATURE_VERSION,)).fetchone()[0], 2)
        revisions = adv.load_all_revisions(
            self.db, "player_advanced_features", player="1001",
            version=sc.PBPSTATS_FEATURE_VERSION)
        self.assertEqual(len(revisions), 2)
        self.assertEqual([item["availableFrom"] for item in revisions],
                         ["2026-11-17T10:00:00+00:00",
                          "2026-11-18T11:30:45+00:00"])
        # As-of reader sees only the revision available at that origin.
        before = adv.lookup_player(
            self.db, "1001", as_of="2026-11-17T12:00:00+00:00",
            target_date="2026-12-01", version=sc.PBPSTATS_FEATURE_VERSION)
        after = adv.lookup_player(
            self.db, "1001", as_of="2026-11-18T12:00:00+00:00",
            target_date="2026-12-01", version=sc.PBPSTATS_FEATURE_VERSION)
        self.assertEqual(before["recentGames"][0]["values"]["ast"], 6)
        self.assertEqual(after["recentGames"][0]["values"]["ast"], 7)
        self.assertEqual(before["recentGames"][0]["availableFrom"],
                         "2026-11-17T10:00:00+00:00")
        self.assertEqual(after["recentGames"][0]["availableFrom"],
                         "2026-11-18T11:30:45+00:00")
        origin_before_all = adv.lookup_player(
            self.db, "1001", as_of="2026-11-17T09:00:00+00:00",
            target_date="2026-12-01", version=sc.PBPSTATS_FEATURE_VERSION)
        self.assertEqual(origin_before_all["recentGames"], [])
        self.assertFalse(origin_before_all["available"])

        # observed_before imports only cache files observed at/before cutoff.
        cutoff_db_path = self.temp / "cutoff.sqlite3"
        cutoff_db = service.connect(cutoff_db_path)
        try:
            seed_appearance(cutoff_db, "0022600001", "1001", "2026-11-16",
                            "ORL", "BOS", minutes=32.5)
            evidence1 = sc.import_pbpstats_cache(
                cutoff_db, self.specs(), names=NAMES, workspace=self.workspace,
                observed_before="2026-11-17T23:59:59+00:00")
            self.assertEqual(evidence1["filesSelected"], 1)
            self.assertEqual(evidence1["filesSkippedAfterObservedBefore"], 1)
            self.assertEqual(evidence1["recordsPrepared"], 1)
            self.assertEqual(evidence1["rowsInDatabaseForFeatureVersion"], 1)
            self.assertEqual(evidence1["observedBefore"],
                             "2026-11-17T23:59:59+00:00")
            evidence2 = sc.import_pbpstats_cache(
                cutoff_db, self.specs(), names=NAMES, workspace=self.workspace)
            self.assertEqual(evidence2["recordsPrepared"], 2)
            self.assertEqual(evidence2["rowsInDatabaseForFeatureVersion"], 2)
        finally:
            cutoff_db.close()

    def test_same_second_conflicting_fingerprints_fail_closed(self):
        write_cache(self.canonical, "1001", [_row()],
                    mtime="2026-11-17T10:00:00.100000Z")
        write_cache(self.research, "1001", [_row(Assists=7)],
                    mtime="2026-11-17T10:00:00.900000Z")
        analysis = sc.analyze_cache_against_db(
            self.db, self.specs(), names=NAMES, workspace=self.workspace)
        self.assertEqual(analysis["conflictingPairs"], 1)
        self.assertEqual(len(analysis["ambiguousSameTimestampConflicts"]), 1)
        self.assertEqual(
            analysis["ambiguousSameTimestampConflicts"][0]["availableFrom"],
            ["2026-11-17T10:00:00+00:00", "2026-11-17T10:00:00+00:00"])
        with self.assertRaises(sc.SourceCoverageError):
            sc.build_pbpstats_records(
                self.db, self.specs(), names=NAMES, workspace=self.workspace)
        with self.assertRaises(sc.SourceCoverageError):
            sc.import_pbpstats_cache(
                self.db, self.specs(), names=NAMES, workspace=self.workspace)
        self.assertEqual(self.db.execute(
            "SELECT COUNT(*) FROM player_advanced_features").fetchone()[0], 0)
        self.assertEqual(self.db.execute(
            "SELECT COUNT(*) FROM inputs WHERE name LIKE 'advanced_features:%'"
        ).fetchone()[0], 0)

    def test_lookup_cli_versions_consumption_and_prune_opt_in(self):
        rows = []
        for index, day in enumerate(("2026-11-14", "2026-11-15", "2026-11-16")):
            game = f"00226001{index:02d}"
            seed_appearance(self.db, game, "1001", day, "ORL", "BOS",
                            minutes=32.5)
            rows.append(_row_for(game, day, "ORL", "BOS"))
        write_cache(self.canonical, "1001", rows,
                    mtime="2026-11-17T10:00:00Z")
        evidence = sc.import_pbpstats_cache(
            self.db, self.specs(), names=NAMES, workspace=self.workspace)
        self.assertEqual(evidence["rowsInDatabaseForFeatureVersion"], 3)
        lookup = adv.lookup_player(
            self.db, "1001", as_of="2026-12-01T00:00:00+00:00",
            target_date="2026-12-02", version=sc.PBPSTATS_FEATURE_VERSION)
        self.assertTrue(lookup["available"])
        self.assertTrue(lookup["explanatoryOnly"])
        self.assertFalse(lookup["affectsDefaultForecast"])
        self.assertEqual(lookup["featureVersion"], sc.PBPSTATS_FEATURE_VERSION)
        self.assertEqual(lookup["rolling"]["provider"], sc.PBPSTATS_PROVIDER)
        self.assertEqual(lookup["rolling"]["source"], sc.PBPSTATS_SOURCE)
        self.assertEqual(lookup["rolling"]["provenance"]["provider"],
                         sc.PBPSTATS_PROVIDER)
        self.assertTrue(lookup["rolling"]["advancedAvailable"])
        self.assertEqual(lookup["rolling"]["window"]["gamesInWindow"], 3)
        self.assertEqual(len(lookup["recentGames"]), 3)
        self.assertEqual(lookup["recentGames"][0]["featureVersion"],
                         sc.PBPSTATS_FEATURE_VERSION)
        # Default version readers and fallback behavior are untouched.
        default_lookup = adv.lookup_player(
            self.db, "1001", as_of="2026-12-01T00:00:00+00:00",
            target_date="2026-12-02")
        self.assertFalse(default_lookup["available"])
        self.assertEqual(default_lookup["featureVersion"], adv.FEATURE_VERSION)
        self.assertEqual(default_lookup["recentGames"], [])
        self.assertEqual(default_lookup["rolling"]["provider"], adv.PROVIDER)
        self.assertEqual(default_lookup["rolling"]["source"], adv.SOURCE)
        self.assertFalse(default_lookup["rolling"]["advancedAvailable"])
        self.assertEqual(adv.load_feature_metadata(self.db), {})
        # CLI --version consumption for lookup and team-rolling.
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            adv.main(["lookup", "--db", str(self.db_path), "--player", "1001",
                      "--as-of", "2026-12-01T00:00:00+00:00",
                      "--date", "2026-12-02",
                      "--version", sc.PBPSTATS_FEATURE_VERSION])
        cli_lookup = json.loads(buffer.getvalue())
        self.assertTrue(cli_lookup["available"])
        self.assertEqual(cli_lookup["rolling"]["provider"], sc.PBPSTATS_PROVIDER)
        self.assertEqual(cli_lookup["rolling"]["source"], sc.PBPSTATS_SOURCE)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            adv.main(["team-rolling", "--db", str(self.db_path), "--team", "ORL",
                      "--as-of", "2026-12-01T00:00:00+00:00",
                      "--date", "2026-12-02",
                      "--version", sc.PBPSTATS_FEATURE_VERSION])
        team_cli = json.loads(buffer.getvalue())
        self.assertEqual(team_cli["featureVersion"], sc.PBPSTATS_FEATURE_VERSION)
        # No team-level PBP Stats features exist; fallback provenance is
        # truthful to the default local team source, not mislabeled as PBP.
        self.assertEqual(team_cli["provider"], adv.PROVIDER)
        self.assertEqual(team_cli["source"], adv.SOURCE)
        self.assertFalse(team_cli["advancedAvailable"])
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            adv.main(["team-rolling", "--db", str(self.db_path), "--team", "ORL",
                      "--as-of", "2026-12-01T00:00:00+00:00",
                      "--date", "2026-12-02"])
        default_team = json.loads(buffer.getvalue())
        self.assertEqual(default_team["provider"], adv.PROVIDER)
        self.assertEqual(default_team["source"], adv.SOURCE)
        # Pruning of the non-default version is explicit opt-in only.
        dry = adv.prune_advanced_features(self.db, apply=False)
        self.assertEqual(dry["featureVersion"], adv.FEATURE_VERSION)
        self.assertEqual(dry["playerRevisions"], 0)
        self.assertEqual(self.db.execute(
            "SELECT COUNT(*) FROM player_advanced_features").fetchone()[0], 3)
        pbp_dry = adv.prune_advanced_features(
            self.db, version=sc.PBPSTATS_FEATURE_VERSION, apply=False)
        self.assertEqual(pbp_dry["mode"], "dry_run")
        self.assertEqual(self.db.execute(
            "SELECT COUNT(*) FROM player_advanced_features").fetchone()[0], 3)


class SourceCoverageReportTest(SourceCoverageBase):
    def setUp(self):
        super().setUp()
        seed_schedule(self.db, report_schedule_games())
        self.report_dir = self.workspace / "research" / "week5-lineup-2026-11-16"
        self.report_dir.mkdir(parents=True)
        self.text_path = self.report_dir / "injury-report.txt"
        self.text_path.write_text(REPORT_LAYOUT, encoding="utf-8")
        os.utime(self.text_path,
                 (_epoch("2026-11-16T08:00:00Z"),) * 2)
        self.pdf_path = self.report_dir / "injury-report-2026-11-16-0215ET.pdf"
        self.pdf_path.write_bytes(b"%PDF-synthetic-test-bytes")
        os.utime(self.pdf_path,
                 (_epoch("2026-11-16T07:05:00Z"),) * 2)

    def _games(self):
        games, teams = sc.schedule_games_from_db(self.db)
        self.assertIn("ORL", teams.values())
        return games

    def test_report_edition_parse_submission_pregame_and_crosscheck(self):
        games = self._games()
        layout = REPORT_LAYOUT
        with mock.patch.object(sc, "_extract_pdf_layout", return_value=layout):
            edition = sc.build_report_edition(
                pdf_path=self.pdf_path, text_path=self.text_path,
                names=NAMES, games=games)
        self.assertEqual(edition["schemaVersion"],
                         sc.REPORT_EDITION_SCHEMA_VERSION)
        self.assertEqual(edition["parserVersion"],
                         sc.REPORT_EDITION_PARSER_VERSION)
        self.assertTrue(edition["editionId"].startswith(
            "nba-injury-report-"))
        self.assertEqual(edition["issued"], "2026-11-16T02:15:00-05:00")
        self.assertEqual(edition["issuedUtc"], "2026-11-16T07:15:00+00:00")
        self.assertEqual(edition["observedAt"], "2026-11-16T08:00:00+00:00")
        self.assertEqual(edition["observedAtSource"],
                         "max_local_file_mtime_utc")
        self.assertTrue(edition["observedAfterPublishedIssue"])
        self.assertTrue(edition["sourceFiles"]["pdfLayoutMatchesSavedText"])
        self.assertEqual(edition["sourceFiles"]["layoutLineCount"],
                         len(REPORT_LAYOUT.splitlines()))
        self.assertEqual(edition["sourceFiles"]["pdf"]["bytes"],
                         self.pdf_path.stat().st_size)
        self.assertEqual(edition["sourceFiles"]["pdf"]["sha256"],
                         hashlib.sha256(self.pdf_path.read_bytes()).hexdigest())
        self.assertEqual(edition["sourceFiles"]["text"]["observedAt"],
                         "2026-11-16T08:00:00+00:00")
        self.assertEqual(edition["reportDates"], ["2026-11-16", "2026-11-17"])
        submitted = {tuple(pair) for pair in edition["submittedPairs"]}
        not_yet = {tuple(pair) for pair in edition["notYetSubmittedPairs"]}
        missing = {tuple(pair) for pair in edition["missingPairs"]}
        self.assertEqual(submitted, {
            ("0022600301", "ORL"), ("0022600302", "MIA"),
            ("0022600302", "DEN")})
        self.assertEqual(not_yet, {
            ("0022600301", "BOS"), ("0022600305", "NYK"),
            ("0022600305", "TOR")})
        self.assertEqual(missing, {
            ("0022600303", "PHX"), ("0022600303", "LAL")})
        self.assertEqual(edition["conflictPairs"], [])
        self.assertEqual(edition["playerReportCounts"], {
            "totalStatusRows": 5, "matched": 2, "unmatched": 2,
            "ambiguous": 1, "uniqueMatchedGamePlayerPairs": 2})
        matched = {(item["gameId"], item["playerId"]): item
                   for item in edition["matchedReports"]}
        self.assertEqual(matched[("0022600301", "1001")]["status"], "Out")
        self.assertEqual(matched[("0022600302", "1002")]["status"], "Available")
        ambiguous = [item for item in edition["unmatchedStatusRows"]
                     if item["matchStatus"] == "ambiguous"]
        self.assertEqual(len(ambiguous), 1)
        self.assertEqual(ambiguous[0]["rawPlayer"], "Gamma, Cara")
        self.assertEqual(sorted(ambiguous[0]["matchedPlayerIds"]),
                         ["1003", "1004"])
        self.assertEqual(
            {item["gameId"] for item in edition["unreportedScheduleGames"]},
            {"0022600304"})
        self.assertEqual(edition["unmatchedNotYetSubmittedLines"], [])
        self.assertEqual(edition["anomalies"], [])
        self.assertTrue(edition["parserCrossCheck"]["matches"])
        self.assertEqual(edition["parserCrossCheck"]
                         ["existingSubmittedPairCount"], 3)
        self.assertEqual(edition["parserCrossCheck"]
                         ["existingMatchedReportCount"], 2)
        by_date = edition["byDate"]
        self.assertEqual(by_date["2026-11-16"]["games"], 3)
        self.assertEqual(by_date["2026-11-16"]["teamSlots"], 6)
        self.assertEqual(by_date["2026-11-16"]["submitted"], 3)
        self.assertEqual(by_date["2026-11-16"]["notYetSubmitted"], 1)
        self.assertEqual(by_date["2026-11-16"]["missing"], 2)
        self.assertEqual(by_date["2026-11-16"]["playerReportRowsMatched"], 2)
        self.assertEqual(by_date["2026-11-16"]["playerReportRowsUnmatched"], 3)
        self.assertEqual(by_date["2026-11-17"]["notYetSubmitted"], 2)
        self.assertEqual(len(edition["pregameGames"]), 4)
        self.assertTrue(edition["pregameAllGames"])
        self.assertTrue(all(item["pregameAtPublishedIssue"] and
                            item["pregameAtObservation"]
                            for item in edition["pregameGames"]))
        # Existing sources.parse_report return shapes remain unchanged.
        plain = sources.parse_report(layout, NAMES, games)
        with_coverage = sources.parse_report(
            layout, NAMES, games, include_coverage=True)
        self.assertEqual(len(plain), 2)
        self.assertEqual(len(with_coverage), 3)
        self.assertEqual(plain[0], with_coverage[0])
        self.assertEqual(plain[1], with_coverage[1])
        # Stored edition is compact, idempotent, and namespaced in inputs.
        key1 = sc.store_report_edition(self.db, edition)
        key2 = sc.store_report_edition(self.db, edition)
        self.assertEqual(key1, key2)
        self.assertTrue(key1.startswith(sc.REPORT_EDITION_METADATA_PREFIX))
        stored = sc.load_report_editions(self.db)
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0]["editionId"], edition["editionId"])
        with mock.patch.object(sc, "_extract_pdf_layout",
                               return_value=layout):
            packet = sc.import_report_edition(
                self.db, pdf_path=self.pdf_path, text_path=self.text_path,
                names=NAMES, games=games)
        self.assertEqual(len(sc.load_report_editions(self.db)), 1)
        self.assertEqual(packet["metadataKey"], key1)

    def test_report_anomalies_observation_before_issue_and_after_tipoff(self):
        games = self._games()
        early = sc.build_report_edition(
            pdf_path=None, text_path=self.text_path, names=NAMES, games=games,
            observed_at_override="2026-11-16T07:00:00+00:00")
        self.assertFalse(early["observedAfterPublishedIssue"])
        self.assertIn("published_issue_after_local_observation",
                      {item["type"] for item in early["anomalies"]})
        self.assertTrue(early["pregameAllGames"])
        late = sc.build_report_edition(
            pdf_path=None, text_path=self.text_path, names=NAMES, games=games,
            observed_at_override="2026-11-17T01:00:00+00:00")
        self.assertFalse(late["pregameAllGames"])
        first = next(item for item in late["pregameGames"]
                     if item["gameId"] == "0022600301")
        self.assertFalse(first["pregameAtObservation"])
        self.assertTrue(first["pregameAtPublishedIssue"])
        # PDF layout differing from saved text is recorded, not hidden.
        differing = REPORT_LAYOUT.replace("Alpha, Alice", "Alpha, Alice")
        with mock.patch.object(sc, "_extract_pdf_layout",
                               return_value=differing + "\nextra line"):
            mismatch = sc.build_report_edition(
                pdf_path=self.pdf_path, text_path=self.text_path,
                names=NAMES, games=games)
        self.assertFalse(
            mismatch["sourceFiles"]["pdfLayoutMatchesSavedText"])
        self.assertIn("pdf_layout_differs_from_saved_text",
                      {item["type"] for item in mismatch["anomalies"]})

    def test_report_manifest_gaps_and_stored_edition_section(self):
        games = self._games()
        manifest_missing = sc.build_coverage_manifest(
            None, names=NAMES, workspace=self.workspace,
            include_file_lists=False)
        self.assertIsNone(manifest_missing["reportEditions"]["localEdition"])
        self.assertIn("schedule required",
                      manifest_missing["reportEditions"]["localEditionError"])
        manifest_no_files = sc.build_coverage_manifest(
            self.db, root_specs=self.specs(), names=NAMES,
            workspace=self.workspace,
            report_pdf=self.temp / "missing.pdf",
            report_text=self.temp / "missing.txt",
            daily_root=self.temp / "missing-daily")
        self.assertIsNone(manifest_no_files["reportEditions"]["localEdition"])
        self.assertIn("no local report",
                      manifest_no_files["reportEditions"]["localEditionError"])
        self.assertFalse(manifest_no_files["reportEditions"]
                         ["historicalSeries"]["localEditionParsed"])
        self.assertTrue(manifest_no_files["reportEditions"]
                        ["missingHistoricalEditions"])
        self.assertIn("No saved official pregame report edition",
                      manifest_no_files["reportEditions"]["historicalSeries"]
                      ["gapReason"])
        self.assertEqual(manifest_no_files["dailyTotalsSecondary"]["exists"],
                         False)
        # Store an edition and build manifest with local report files present.
        with mock.patch.object(sc, "_extract_pdf_layout",
                               return_value=REPORT_LAYOUT):
            packet = sc.import_report_edition(
                self.db, pdf_path=self.pdf_path, text_path=self.text_path,
                names=NAMES, games=games)
            manifest = sc.build_coverage_manifest(
                self.db, root_specs=self.specs(), names=NAMES,
                workspace=self.workspace, report_pdf=self.pdf_path,
                report_text=self.text_path,
                daily_root=self.temp / "missing-daily",
                include_file_lists=False)
        report_section = manifest["reportEditions"]
        self.assertEqual(report_section["localEdition"]["editionId"],
                         packet["edition"]["editionId"])
        self.assertEqual(report_section["storedEditionKeys"],
                         [packet["metadataKey"]])
        self.assertEqual(len(report_section["storedEditions"]), 1)
        series = report_section["historicalSeries"]
        self.assertTrue(series["localEditionParsed"])
        self.assertEqual(series["localEditionCount"], 1)
        self.assertEqual(series["storedEditionCount"], 1)
        self.assertEqual(series["editionDatesCovered"], ["2026-11-16"])
        self.assertEqual(series["reportDatesInPayloads"],
                         ["2026-11-16", "2026-11-17"])
        self.assertEqual(series["scheduleDatesWithGames"], 2)
        self.assertEqual(series["scheduleDatesWithEdition"], 1)
        self.assertEqual(series["scheduleDatesMissingEditionCount"], 1)
        self.assertTrue(series["missingHistoricalEditions"])
        self.assertIn("Only one saved official pregame report edition",
                      series["gapReason"])
        self.assertEqual(manifest["imported"]["defaultFeatureVersionRowsInDatabase"],
                         0)
        self.assertTrue(manifest["imported"]["defaultUntouched"])
        self.assertIn("opportunityFeatures", manifest["evidenceGaps"])
        self.assertIn("trackingUnavailable", manifest["evidenceGaps"])
        self.assertIn("coordinationA13b", manifest["provenanceContract"])
        self.assertIn("coordinationA14b", manifest["provenanceContract"])
        self.assertEqual(manifest["schemaVersion"],
                         sc.COVERAGE_SCHEMA_VERSION)


class SourceCoverageDailyAndManifestTest(SourceCoverageBase):
    def setUp(self):
        super().setUp()
        seed_schedule(self.db, report_schedule_games())
        write_cache(self.canonical, "1001", [_row()],
                    mtime="2026-11-17T10:00:00Z")
        self.daily_parent = (self.workspace / "research" /
                             "all-roster-weekly-peaks-2026-11-12" /
                             "source-attempts")
        self.daily = self.daily_parent / "daily-totals"
        self.daily.mkdir(parents=True)

    def _write_daily(self, day, rows, mtime):
        payload = {"multi_row_table_data": rows}
        path = self.daily / f"{day}.json.gz"
        path.write_bytes(gzip.compress(
            json.dumps(payload).encode("utf-8"), compresslevel=4, mtime=0))
        os.utime(path, (_epoch(mtime),) * 2)
        return path

    def test_daily_totals_inventory_only_and_mapping(self):
        self._write_daily("2026-11-16", [
            {"EntityId": 1001, "Name": "Alice Alpha",
             "TeamId": int(TEAM_IDS["ORL"]), "TeamAbbreviation": "ORL",
             "Minutes": 33, "Points": 20},
            {"EntityId": 1002, "Name": "Bob Beta",
             "TeamId": int(TEAM_IDS["BOS"]), "TeamAbbreviation": "BOS",
             "Minutes": 30, "Points": 18},
        ], "2026-11-12T08:48:26.978959Z")
        self._write_daily("2026-11-17", [
            {"EntityId": 1002, "Name": "Bob Beta",
             "TeamId": int(TEAM_IDS["BOS"]), "TeamAbbreviation": "BOS",
             "Minutes": 30, "Points": 18},
            {"EntityId": 1001, "Name": "Alice Alpha",
             "TeamId": int(TEAM_IDS["ORL"]), "TeamAbbreviation": "ORL",
             "Minutes": 32, "Points": 20, "Blocks": None},
        ], "2026-11-12T08:49:00Z")
        self._write_daily("2026-11-18", [
            {"EntityId": 1005, "Name": "Dana Delta",
             "TeamId": int(TEAM_IDS["MIA"]), "TeamAbbreviation": "MIA",
             "Minutes": 5, "Points": 0},
        ], "2026-11-12T08:50:00Z")
        self._write_daily("2026-11-19", [], "2026-11-12T08:51:00Z")
        (self.daily_parent / "daily-manifest.json").write_text(json.dumps({
            "requested_dates": 196, "successful_dates": 63,
            "errors": [{"url": "https://example.invalid/err"}],
            "player_games": 4}), encoding="utf-8")
        (self.daily_parent / "fetch_daily.py").write_text(
            "# synthetic fixture\n", encoding="utf-8")
        result = sc.inventory_daily_totals(
            self.daily, db=self.db,
            known_game_log_pairs={("0022600001", "1001")},
            workspace=self.workspace)
        self.assertFalse(result["imported"])
        self.assertEqual(result["role"], "secondary_inventory_only")
        self.assertEqual(result["files"], 4)
        self.assertEqual(result["emptyFiles"], 1)
        self.assertEqual(result["emptyFileNames"], ["2026-11-19.json.gz"])
        self.assertEqual(result["filesWithRows"], 3)
        self.assertEqual(result["rows"], 5)
        self.assertEqual(result["uniqueFileHashes"], 4)
        self.assertEqual(result["dateMin"], "2026-11-16")
        self.assertEqual(result["dateMax"], "2026-11-18")
        self.assertEqual(result["minutesNumericRows"], 5)
        self.assertEqual(result["minutesStringRows"], 0)
        self.assertGreaterEqual(result["distinctRowFieldCount"], 5)
        self.assertEqual(result["localPlayedAppearances"], 3)
        self.assertEqual(result["mappedRowsToLocalPlayedAppearances"], 3)
        self.assertEqual(result["unmappedRows"], 2)
        self.assertEqual(result["teamMatches"], 2)
        self.assertEqual(result["teamMismatches"], 1)
        self.assertEqual(result["uniqueMappedPairs"], 3)
        self.assertEqual(result["overlapWithVerifiedGameLogPairs"], 1)
        self.assertEqual(result["newPairsBeyondVerifiedGameLogs"], 2)
        self.assertEqual(result["unionGamePlayerPairs"], 3)
        self.assertEqual(result["unionCoveragePct"], 100.0)
        self.assertEqual(result["observedAtMin"],
                         "2026-11-12T08:48:26+00:00")
        self.assertEqual(result["observedAtMax"],
                         "2026-11-12T08:51:00+00:00")
        self.assertEqual(result["dailyManifest"]["requestedDates"], 196)
        self.assertEqual(result["dailyManifest"]["errorCount"], 1)
        self.assertEqual(result["dailyManifest"]["playerGames"], 4)
        self.assertTrue(result["reasonNotImported"])
        self.assertTrue(any("hash" in item.lower()
                            for item in result["reasonNotImported"]))
        no_db = sc.inventory_daily_totals(
            self.daily, workspace=self.workspace)
        self.assertEqual(no_db["rows"], 5)
        self.assertNotIn("unmappedRows", no_db)
        missing = sc.inventory_daily_totals(
            self.temp / "nope", workspace=self.workspace)
        self.assertFalse(missing["exists"])
        # Manifest embeds daily inventory without importing it.
        manifest = sc.build_coverage_manifest(
            self.db, root_specs=self.specs(), names=NAMES,
            workspace=self.workspace, report_pdf=self.temp / "missing.pdf",
            report_text=self.temp / "missing.txt", daily_root=self.daily,
            include_file_lists=False)
        daily_section = manifest["dailyTotalsSecondary"]
        self.assertFalse(daily_section["imported"])
        self.assertEqual(daily_section["rows"], 5)
        self.assertNotIn("_mappedPairKeys", daily_section)
        self.assertEqual(daily_section["unionCoveragePct"], 100.0)
        self.assertEqual(daily_section["reasonNotImported"],
                         result["reasonNotImported"])
        self.assertEqual(manifest["imported"]["playerRowsInDatabase"], 0)
        self.assertEqual(
            manifest["pbpStatsCache"]["databaseMatching"]
            ["uniqueContentHashes"] if "uniqueContentHashes" in
            manifest["pbpStatsCache"]["databaseMatching"] else
            manifest["pbpStatsCache"]["inventory"]["summary"]
            ["uniqueContentHashes"], 1)

    def test_scan_local_evidence_and_cli_roundtrip(self):
        self._write_daily("2026-11-16", [], "2026-11-12T08:48:26Z")
        (self.canonical / "dummy.parquet").write_bytes(b"parquet-placeholder")
        report_dir = self.workspace / "research" / "week5-lineup-2026-11-16"
        report_dir.mkdir(parents=True)
        report_text = report_dir / "injury-report.txt"
        report_text.write_text(REPORT_LAYOUT, encoding="utf-8")
        os.utime(report_text, (_epoch("2026-11-16T08:00:00Z"),) * 2)
        missing_pdf = report_dir / "missing.pdf"
        evidence = sc.scan_local_evidence(self.workspace)
        self.assertEqual(evidence["parquetFileCount"], 1)
        self.assertIn(str(self.canonical.resolve()),
                      evidence["historicalCacheDirs"])
        self.assertIn(str(self.daily.resolve()), evidence["dailyTotalsDirs"])
        self.assertIn(str(report_text.resolve()),
                      evidence["injuryReportFiles"])
        # Remove placeholder so manifest evidence matches real absence.
        (self.canonical / "dummy.parquet").unlink()

        roots = [
            f"canonical_data:canonical={self.canonical}",
        ]
        base_args = [
            "--workspace", str(self.workspace),
            "--root", roots[0],
            "--names", str(self.names_path),
        ]
        # Probe CLI.
        probe_out = self.temp / "probe.json"
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            sc.main(["probe", "--db", str(self.db_path), *base_args,
                     "--daily-root", str(self.daily),
                     "--report-pdf", str(missing_pdf),
                     "--report-text", str(report_text),
                     "--output", str(probe_out)])
        probe = json.loads(buffer.getvalue())
        self.assertEqual(probe, json.loads(probe_out.read_text()))
        self.assertEqual(probe["action"], "probe")
        self.assertEqual(probe["cacheInventory"]["summary"]["urlVerifiedFiles"], 1)
        self.assertEqual(probe["dailyTotalsSecondary"]["files"], 1)
        self.assertTrue(probe["reportFiles"]["text"]["exists"])
        self.assertFalse(probe["reportFiles"]["pdf"]["exists"])

        # Strict import-cache fails closed on unverified files; allow flag skips.
        bad_root = self.workspace / "research" / "bad-cache"
        write_cache(bad_root, None, [_row()],
                    mtime="2026-11-17T11:00:00Z",
                    filename="0" * 64 + ".json.gz",
                    payload=_cache_payload([_row()], "Alice Alpha"))
        fresh_db = self.temp / "fresh.sqlite3"
        fresh = service.connect(fresh_db)
        better = service.connect(self.db_path)
        # Placeholder opening is closed immediately; fresh_db is seeded below.
        better.close()
        seed_appearance(fresh, "0022600001", "1001", "2026-11-16",
                        "ORL", "BOS", minutes=32.5)
        seed_schedule(fresh, report_schedule_games())
        fresh.close()
        strict_args = [
            "--db", str(fresh_db), *base_args,
            "--root", f"bad_cache:research={bad_root}",
        ]
        with self.assertRaises(sc.SourceCoverageError):
            sc.main(["import-cache", *strict_args])
        out = self.temp / "import_cache.json"
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            sc.main(["import-cache", *strict_args, "--allow-unverified-url",
                     "--output", str(out)])
        imported_cli = json.loads(buffer.getvalue())
        self.assertEqual(imported_cli["rowsStoredThisImport"], 1)
        self.assertEqual(len(imported_cli["unverifiedFiles"]), 1)
        self.assertEqual(imported_cli, json.loads(out.read_text()))

        # import-report CLI (text-only path; missing PDF is explicit).
        report_out = self.temp / "report.json"
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            sc.main(["import-report", "--db", str(fresh_db),
                     "--names", str(self.names_path),
                     "--pdf", str(missing_pdf),
                     "--text", str(report_text),
                     "--observed-at", "2026-11-16T08:00:00+00:00",
                     "--output", str(report_out)])
        report_cli = json.loads(buffer.getvalue())
        self.assertEqual(report_cli["metadataKey"],
                         report_cli["metadataKey"])
        self.assertTrue(report_cli["metadataKey"].startswith(
            sc.REPORT_EDITION_METADATA_PREFIX))
        self.assertEqual(report_cli["edition"]["playerReportCounts"]
                         ["uniqueMatchedGamePlayerPairs"], 2)
        self.assertEqual(report_cli["edition"]["observedAt"],
                         "2026-11-16T08:00:00+00:00")
        self.assertEqual(report_cli, json.loads(report_out.read_text()))

        # Manifest CLI stores latest manifest and writes coverage JSON.
        manifest_out = self.temp / "manifest.json"
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            sc.main(["manifest", "--db", str(fresh_db), *base_args,
                     "--daily-root", str(self.daily),
                     "--report-pdf", str(missing_pdf),
                     "--report-text", str(report_text),
                     "--no-file-lists", "--output", str(manifest_out)])
        manifest = json.loads(buffer.getvalue())
        self.assertEqual(manifest, json.loads(manifest_out.read_text()))
        self.assertEqual(manifest["schemaVersion"], sc.COVERAGE_SCHEMA_VERSION)
        self.assertEqual(manifest["imported"]["playerRowsInDatabase"], 1)
        self.assertTrue(manifest["imported"]["defaultUntouched"])
        self.assertEqual(manifest["reportEditions"]["localEdition"]
                         ["editionId"],
                         report_cli["edition"]["editionId"])
        self.assertFalse(manifest["dailyTotalsSecondary"]["imported"])
        self.assertEqual(manifest["dailyTotalsSecondary"]["files"], 1)
        check_db = sqlite3.connect(fresh_db)
        names = [row[0] for row in check_db.execute(
            "SELECT name FROM inputs ORDER BY name")]
        check_db.close()
        self.assertIn(sc.MANIFEST_METADATA_KEY, names)
        self.assertIn(report_cli["metadataKey"], names)
        self.assertIn(
            f"advanced_features:{sc.PBPSTATS_FEATURE_VERSION}:definitions",
            names)

        # all CLI on another fresh DB creates cache/report/manifest artifacts.
        all_db_path = self.temp / "all.sqlite3"
        all_db = service.connect(all_db_path)
        seed_appearance(all_db, "0022600001", "1001", "2026-11-16",
                        "ORL", "BOS", minutes=32.5)
        seed_schedule(all_db, report_schedule_games())
        all_db.close()
        all_out = self.temp / "all_manifest.json"
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            sc.main(["all", "--db", str(all_db_path), *base_args,
                     "--daily-root", str(self.daily),
                     "--report-pdf", str(missing_pdf),
                     "--report-text", str(report_text),
                     "--no-file-lists", "--output", str(all_out)])
        combined = json.loads(buffer.getvalue())
        self.assertEqual(combined["action"], "all")
        self.assertEqual(combined["cacheImport"]["rowsInDatabaseForFeatureVersion"], 1)
        self.assertEqual(combined["manifestStoredKey"], sc.MANIFEST_METADATA_KEY)
        self.assertEqual(combined["manifest"],
                         json.loads(all_out.read_text()))
        self.assertEqual(combined["reportImport"]["metadataKey"],
                         report_cli["metadataKey"])
        check_db = sqlite3.connect(all_db_path)
        self.assertEqual(check_db.execute(
            "SELECT COUNT(*) FROM player_advanced_features WHERE "
            "feature_version=?", (sc.PBPSTATS_FEATURE_VERSION,)).fetchone()[0], 1)
        self.assertEqual(check_db.execute(
            "SELECT COUNT(*) FROM player_advanced_features WHERE "
            "feature_version=?", (adv.FEATURE_VERSION,)).fetchone()[0], 0)
        check_db.close()

    def test_cli_manifest_no_store(self):
        no_store_db_path = self.temp / "nostore.sqlite3"
        no_store = service.connect(no_store_db_path)
        seed_appearance(no_store, "0022600001", "1001", "2026-11-16",
                        "ORL", "BOS", minutes=32.5)
        seed_schedule(no_store, report_schedule_games())
        no_store.close()
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            sc.main([
                "manifest", "--db", str(no_store_db_path),
                "--workspace", str(self.workspace),
                "--root", f"canonical_data:canonical={self.canonical}",
                "--names", str(self.names_path),
                "--daily-root", str(self.daily),
                "--report-pdf", str(self.temp / "missing.pdf"),
                "--report-text", str(self.temp / "missing.txt"),
                "--no-store", "--no-file-lists"])
        manifest = json.loads(buffer.getvalue())
        self.assertEqual(manifest["imported"]["playerRowsInDatabase"], 0)
        check_db = sqlite3.connect(no_store_db_path)
        keys = [row[0] for row in check_db.execute(
            "SELECT name FROM inputs WHERE name LIKE 'source_coverage:a11b:%'")]
        check_db.close()
        self.assertEqual(keys, [])


if __name__ == "__main__":
    unittest.main()
