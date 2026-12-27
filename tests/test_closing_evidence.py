"""Acceptance tests for A02b closing evidence revisions and validation."""
from __future__ import annotations

import copy
import importlib
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq

from fantasy_projections import (closing, closing_revisions, closing_validation,
                                 replay_origin, role_validation, schedule,
                                 service, sources)
from fantasy_projections.service import connect, pack, unpack


def _event(game, period, time_value, home, away, *, action="period",
           action_id=1, action_number=1, person=None, result=None,
           shot_value=None, pts=0, matches=True, description="",
           home_team="1", away_team="2", is_field_goal=False,
           sub_type=None):
    return {
        "game_id": game, "action_id": action_id,
        "action_number": action_number, "period": period,
        "time": time_value, "home_score": home, "away_score": away,
        "action_type": action, "sub_type": sub_type,
        "is_field_goal": is_field_goal, "shot_value": shot_value,
        "shot_result": result, "pts": pts, "person_id": person,
        "description": description, "matches_box_score": matches,
        "home_team_id": home_team, "away_team_id": away_team,
    }


def _box_row(game, day, player, team, opponent, seconds, *, minutes=None, **stats):
    base = {
        "tov": 0, "pts": 0, "fgm": 0, "fga": 0, "fg3m": 0, "fg3a": 0,
        "ftm": 0, "fta": 0, "oreb": 0, "dreb": 0, "ast": 0, "stl": 0,
        "blk": 0, "pf": 0,
    }
    base.update(stats)
    return {
        "game_id": game, "player_id": player, "team_id": team,
        "game_date": date.fromisoformat(day), "opp_team_id": opponent,
        "min": minutes if minutes is not None else round(seconds / 60.0, 4),
        **base,
    }


def _pad_complete_team(box, rotations, game, day, duration_seconds):
    """Pad a miniature box to D31 physically plausible team participation."""
    team_specs = (("1", "2", "home"), ("2", "1", "away"))
    duration_minutes = duration_seconds / 60.0
    for team, opponent, side in team_specs:
        existing = [item for item in box
                    if str(item["team_id"]) == team]
        used = sum(float(item["min"]) for item in existing)
        remaining = duration_minutes * 5.0 - used
        need = max(0, 5 - len(existing))
        if remaining > 0:
            need = max(need, int(-(-remaining // duration_minutes)))
        if need <= 0:
            continue
        slots = []
        left = remaining
        for _ in range(need):
            take = min(duration_minutes, left)
            slots.append(take)
            left -= take
        for index, minutes in enumerate(slots):
            player = f"{side}_fill_{index + 1}"
            box.append(_box_row(game, day, player, team, opponent,
                                minutes * 60.0))
            rotations[player] = [(0.0, minutes * 60.0, True)]


def _game_spec(game, day, variant="closing", *, complete_team=False):
    """Return a compact synthetic game specification for archive parquet."""
    home_team, away_team = "1", "2"
    events = []
    rotations = {}
    box = []
    action_id = 0

    def add(period, time_value, home, away, **kwargs):
        nonlocal action_id
        action_id += 1
        events.append(_event(game, period, time_value, home, away,
                             action_id=action_id, action_number=action_id,
                             **kwargs))

    if variant == "closing":
        add(1, 0.0, 0, 0)
        add(2, 720.0, 0, 0)
        add(3, 1440.0, 0, 0)
        add(4, 2160.0, 0, 0)
        add(4, 2600.0, 2, 0, action="Made Shot", person="p1",
            result="Made", shot_value=2, pts=2, is_field_goal=True)
        add(4, 2880.0, 2, 0)
        box = [
            _box_row(game, day, "p1", "1", "2", 2880, fgm=1, fga=1, pts=2),
            _box_row(game, day, "p2", "2", "1", 2580),
        ]
        rotations = {"p1": [(0.0, 2880.0, True)],
                     "p2": [(0.0, 2580.0, True)]}
    elif variant == "overtime":
        add(1, 0.0, 0, 0)
        add(2, 720.0, 0, 0)
        add(3, 1440.0, 0, 0)
        add(4, 2160.0, 0, 0)
        add(4, 2880.0, 0, 0)
        add(5, 2880.0, 0, 0)
        add(5, 3000.0, 3, 0, action="Made Shot", person="p1",
            result="Made", shot_value=3, pts=3, is_field_goal=True)
        add(5, 3180.0, 3, 0)
        box = [
            _box_row(game, day, "p1", "1", "2", 3180, fgm=1, fga=1,
                     fg3m=1, fg3a=1, pts=3),
            _box_row(game, day, "p2", "2", "1", 1200),
        ]
        rotations = {"p1": [(0.0, 3180.0, True)],
                     "p2": [(0.0, 1200.0, True)]}
    elif variant == "missing":
        box = [_box_row(game, day, "p3", "1", "2", 2880)]
        rotations = {"p3": [(0.0, 2880.0, True)]}
    elif variant == "partial_stints":
        add(1, 0.0, 0, 0)
        add(2, 720.0, 0, 0)
        add(3, 1440.0, 0, 0)
        add(4, 2160.0, 0, 0)
        add(4, 2600.0, 2, 0, action="Made Shot", person="p1",
            result="Made", shot_value=2, pts=2, is_field_goal=True)
        add(4, 2880.0, 2, 0)
        box = [
            _box_row(game, day, "p1", "1", "2", 2880, fgm=1, fga=1, pts=2),
            _box_row(game, day, "p2", "2", "1", 2580),
        ]
        rotations = {"p1": [(0.0, 2880.0, True), (100.0, 200.0, True)],
                     "p2": [(0.0, 2580.0, True)]}
    elif variant == "rejected_game":
        add(1, 0.0, 0, 0)
        add(2, 720.0, 0, 0)
        add(3, 1440.0, 0, 0)
        add(4, 2160.0, 0, 0)
        add(4, 2600.0, 3, 0, action="Made Shot", person="p1",
            result="Made", shot_value=2, pts=2, is_field_goal=True)
        add(4, 2880.0, 3, 0)
        box = [
            _box_row(game, day, "p1", "1", "2", 2880, fgm=1, fga=1, pts=2),
            _box_row(game, day, "p2", "2", "1", 2580),
        ]
        rotations = {"p1": [(0.0, 2880.0, True)],
                     "p2": [(0.0, 2580.0, True)]}
    elif variant == "trade":
        add(1, 0.0, 0, 0)
        add(2, 720.0, 0, 0)
        add(3, 1440.0, 0, 0)
        add(4, 2160.0, 0, 0)
        add(4, 2600.0, 2, 0, action="Made Shot", person="p1",
            result="Made", shot_value=2, pts=2, is_field_goal=True)
        add(4, 2880.0, 2, 0)
        box = [
            _box_row(game, day, "p1", "1", "2", 2880, fgm=1, fga=1, pts=2),
            _box_row(game, day, "p2", "2", "1", 2580),
        ]
        rotations = {"p1": [(0.0, 2880.0, True)],
                     "p2": [(0.0, 2580.0, True)]}
    else:
        raise ValueError(variant)
    if complete_team:
        _pad_complete_team(box, rotations, game, day,
                           3180.0 if variant == "overtime" else 2880.0)
    team_rows = []
    for team, opponent, off, dfn in (("1", "2", 110.0, 108.0),
                                      ("2", "1", 108.0, 110.0)):
        team_rows.append({
            "game_id": game, "team_id": team, "opp_team_id": opponent,
            "game_date": date.fromisoformat(day), "pace": 100.0,
            "off_rating": off, "def_rating": dfn, "poss": 100.0,
            "fga": 45.0, "fgm": 20.0, "fta": 10.0, "tov": 12.0,
        })
    return {
        "game": game, "date": day, "box": box, "events": events,
        "rotations": rotations, "team_rows": team_rows,
    }


def _write_archive(directory, season, specs):
    directory.mkdir(parents=True, exist_ok=True)
    box_rows = []
    events = []
    rotations = []
    team_rows = []
    for spec in specs:
        box_rows.extend(spec["box"])
        events.extend(spec["events"])
        team_rows.extend(spec["team_rows"])
        for player, stints in spec["rotations"].items():
            for start, end, ok in stints:
                rotations.append({
                    "game_id": spec["game"], "player_id": player,
                    "in_time": start, "out_time": end,
                    "matches_box_score": ok,
                })
    pq.write_table(pa.Table.from_pylist(box_rows),
                   directory / f"fantasy-player_game_logs-{season}.parquet")
    if events:
        pq.write_table(pa.Table.from_pylist(events),
                       directory / f"fantasy-game_events-{season}.parquet")
    else:
        # Empty table with the expected schema.
        schema = pa.schema([
            ("game_id", pa.string()), ("person_id", pa.string()),
            ("period", pa.int64()), ("action_type", pa.string()),
            ("sub_type", pa.string()), ("shot_value", pa.int64()),
            ("is_field_goal", pa.bool_()), ("shot_result", pa.string()),
            ("pts", pa.int64()), ("description", pa.string()),
            ("time", pa.float64()), ("home_score", pa.int64()),
            ("away_score", pa.int64()), ("action_number", pa.int64()),
            ("matches_box_score", pa.bool_()), ("action_id", pa.int64()),
            ("home_team_id", pa.string()), ("away_team_id", pa.string()),
        ])
        pq.write_table(pa.Table.from_pylist([], schema=schema),
                       directory / f"fantasy-game_events-{season}.parquet")
    pq.write_table(pa.Table.from_pylist(rotations),
                   directory / f"fantasy-game_rotations-{season}.parquet")
    pq.write_table(pa.Table.from_pylist(team_rows),
                   directory / f"fantasy-team_game_logs-{season}.parquet")
    return directory


def _archive_paths(directory, season):
    return {table: directory / f"fantasy-{table}-{season}.parquet"
            for table in sources.TABLES
            if (directory / f"fantasy-{table}-{season}.parquet").is_file()}


class ClosingEvidenceTest(unittest.TestCase):
    def test_official_reconciliation_fixture_examples(self):
        fixture = closing_validation.load_official_examples()
        self.assertEqual(fixture["fixtureVersion"], "official-reconciliation-1")
        games = {item["game"] for item in fixture["examples"]}
        self.assertEqual(games, {"0022500001", "0022501147",
                                 "0022600208", "0022600283"})
        report = closing_validation.reconcile_fixture_examples(fixture)
        self.assertTrue(report["allOk"], report)
        self.assertEqual(report["examples"], 4)
        for example in fixture["examples"]:
            self.assertEqual(len(example["pdfSha256"]), 64)
            self.assertIn("statsdmz.nba.com/pdfs/", example["sourceUrl"])
            self.assertNotIn("playByPlay", example)
            self.assertTrue(example["finalBox"])
            self.assertTrue(example["q4Box"])
            self.assertIn("archiveExtractorSummary", example)
        # Representative closing game (no OT) and overtime games are present.
        by_game = {item["game"]: item for item in fixture["examples"]}
        self.assertEqual(by_game["0022600208"]["overtimePeriods"], [])
        self.assertEqual(by_game["0022500001"]["overtimePeriods"], [5, 6])
        self.assertEqual(by_game["0022501147"]["overtimePeriods"], [5])
        # A corrupted window score is detected by the fixture validator.
        corrupted = copy.deepcopy(by_game["0022600208"])
        corrupted["q4WindowPoints"] = {"home": 1, "away": 1}
        self.assertFalse(closing_validation.fixture_integrity_checks(
            corrupted)["ok"])
        # Reconciliation rejects empty extractor output with explicit reasons.
        result = closing_validation.reconcile_official_example(
            by_game["0022600208"], [], {})
        self.assertFalse(result["ok"])
        self.assertIn("missing_evidence", result["mismatches"])

    def test_extractor_representative_closing_overtime_missing_zero_and_partial(self):
        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "archive"
            specs = [
                _game_spec("0022600901", "2026-12-05", "closing"),
                _game_spec("0022600902", "2026-12-05", "overtime"),
                _game_spec("0022600903", "2026-12-05", "missing"),
                _game_spec("0022600904", "2026-12-05", "partial_stints"),
                _game_spec("0022600905", "2026-12-05", "rejected_game"),
            ]
            _write_archive(archive, 2027, specs)
            cutoff = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
            rows, _reports, _teams, evidence = sources.load_archive(
                _archive_paths(archive, 2027), cutoff, set(),
                return_evidence=True)
            rows_by_game = {}
            for row in rows:
                rows_by_game.setdefault(row["game"], {})[row["player"]] = row
            evidence_by_game = {item["game"]: item for item in evidence}

            # Representative closing game: observed two-minute? zero production
            # for a bench player is distinct from missing coverage.
            closing_game = rows_by_game["0022600901"]
            self.assertAlmostEqual(closing_game["p1"]["closing"]["minutes"], 5.0)
            self.assertEqual(closing_game["p1"]["closing"]["pts"], 2)
            self.assertEqual(closing_game["p2"]["closing"]["minutes"], 0.0)
            self.assertEqual(closing_game["p2"]["closing"]["pts"], 0)
            close_ev = evidence_by_game["0022600901"]
            self.assertEqual(close_ev["status"], "reconciled")
            self.assertTrue(close_ev["close"])
            self.assertFalse(close_ev["overtime"])
            self.assertEqual(close_ev["closingPlayers"], 2)
            self.assertEqual(close_ev["zeroMinutePlayers"], 1)
            self.assertEqual(close_ev["coverage"]["zeroProductionPlayers"], 1)
            self.assertEqual(close_ev["coverage"]["missingCoverage"], [])
            self.assertEqual(close_ev["denominator"]["boxPlayedPlayers"], 2)
            self.assertTrue(close_ev["quality"]["verified"])
            self.assertIn("availabilityAssumption", close_ev)

            # Overtime is separate: OT shot does not enter Q4 closing counts.
            ot_rows = rows_by_game["0022600902"]
            ot_feature = ot_rows["p1"]["closing"]
            self.assertTrue(ot_feature["overtime"])
            self.assertEqual(ot_feature["overtimePeriods"], [5])
            self.assertEqual(ot_feature["periods"], 5)
            self.assertEqual((ot_feature["fga"], ot_feature["pts"]), (0, 0))
            self.assertAlmostEqual(ot_feature["minutes"], 5.0)
            self.assertEqual(ot_rows["p1"]["quarter"][4]["attempts"], [0, 1, 0])
            ot_ev = evidence_by_game["0022600902"]
            self.assertTrue(ot_ev["overtime"])
            self.assertEqual(ot_ev["overtimePeriods"], [5])
            self.assertEqual(ot_ev["totalPts"], 0)
            self.assertEqual(ot_ev["reconciliation"]["overtimePeriods"], [5])

            # Missing events are incomplete coverage, never observed zero.
            missing_ev = evidence_by_game["0022600903"]
            self.assertEqual(missing_ev["status"], "incomplete")
            self.assertEqual(missing_ev["reason"], "missing_events")
            self.assertEqual(missing_ev["closingPlayers"], 0)
            self.assertEqual(missing_ev["zeroMinutePlayers"], 0)
            self.assertEqual(missing_ev["coverage"]["events"], "missing")
            self.assertEqual(missing_ev["coverage"]["missingCoverage"],
                             ["missing_events"])
            self.assertNotIn("closing", rows_by_game["0022600903"]["p3"])

            # Partial rejected stint: only the invalid player group is removed;
            # the teammate's verified quarter/closing zero-minute feature stays.
            partial_rows = rows_by_game["0022600904"]
            self.assertNotIn("quarter", partial_rows["p1"])
            self.assertNotIn("closing", partial_rows["p1"])
            self.assertIn("quarter", partial_rows["p2"])
            self.assertIn("closing", partial_rows["p2"])
            self.assertEqual(partial_rows["p2"]["closing"]["minutes"], 0.0)
            partial_ev = evidence_by_game["0022600904"]
            self.assertEqual(partial_ev["status"], "reconciled")
            self.assertEqual(partial_ev["closingPlayers"], 1)
            self.assertEqual(partial_ev["rejectedPlayers"],
                             {"p1": "overlapping_stints"})
            self.assertEqual(partial_ev["rejectionReasons"],
                             {"overlapping_stints": 1})

            # A game-level event/box mismatch rejects closing evidence but
            # preserves the independently verified quarter totals.
            rejected_rows = rows_by_game["0022600905"]
            self.assertIn("quarter", rejected_rows["p1"])
            self.assertNotIn("closing", rejected_rows["p1"])
            rejected_ev = evidence_by_game["0022600905"]
            self.assertEqual(rejected_ev["status"], "rejected")
            self.assertIn("event_box_score_mismatch", rejected_ev["gameReasons"])
            self.assertEqual(rejected_ev["closingPlayers"], 0)
            self.assertEqual(rejected_ev["totalPts"], 0)

    def test_revision_store_idempotency_conflict_backdating_and_asof(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "revisions.sqlite3")
            try:
                item = {
                    "game": "g1", "featureVersion": closing.CLOSING_FEATURE_VERSION,
                    "date": "2026-12-01", "season": 2027, "status": "reconciled",
                    "reason": None, "branch": "close", "overtime": False,
                    "overtimePeriods": [], "close": True, "marginAtWindowStart": 2,
                    "closingPlayers": 2, "zeroMinutePlayers": 1, "totalPts": 4,
                    "totalFga": 2, "totalFta": 0, "totalClosingMinutes": 5.0,
                    "window": {"seconds": 300.0}, "gameReasons": [],
                    "rejectionReasons": {}, "rejectedPlayers": {},
                }
                t1 = "2026-12-02T12:00:00Z"
                first = closing_revisions.save_closing_evidence(
                    db, [item], t1,
                    expected_feature_version=closing.CLOSING_FEATURE_VERSION)
                self.assertEqual(first["inserted"], 1)
                self.assertEqual(first["corrected"], 0)
                # Normalized UTC known-from/availability and provenance.
                row = db.execute(
                    "SELECT available_from,observed_at,status FROM closing_evidence "
                    "WHERE game='g1'").fetchone()
                self.assertEqual(row[0], "2026-12-02T12:00:00+00:00")
                self.assertEqual(row[1], "2026-12-02T12:00:00+00:00")
                meta = db.execute(
                    "SELECT known_from,source,source_revision,observation_type,"
                    "availability_assumption,verified,body_sha256 FROM "
                    "closing_evidence_meta WHERE game='g1'").fetchone()
                self.assertEqual(meta[0], "2026-12-02T12:00:00+00:00")
                self.assertEqual(meta[2][:4], "src-")
                self.assertEqual(meta[3], "observed_archive_import")
                self.assertIn("game date is not treated as availability", meta[4])
                self.assertEqual(int(meta[5]), 1)
                self.assertEqual(len(meta[6]), 64)
                body = unpack(db.execute(
                    "SELECT body FROM closing_evidence WHERE game='g1'").fetchone()[0])
                self.assertEqual(body["provenance"]["sourceRevision"], meta[2])
                self.assertEqual(body["provenance"]["observationType"],
                                 "observed_archive_import")
                self.assertIn("denominator", body["provenance"])
                self.assertIn("quality", body["provenance"])

                resolver = closing_revisions.ClosingEvidenceResolver(db)
                self.assertEqual(resolver.resolve("g1", "2026-12-01T12:00:00Z")["status"],
                                 "future_unknown")
                self.assertEqual(resolver.resolve("g1", t1)["status"], "available")
                self.assertEqual(resolver.resolve("g1", t1)["evidenceStatus"],
                                 "reconciled")

                # Repeated import at a later time is idempotent, preserves the
                # original observation timestamp and creates no revision.
                t2 = "2026-12-03T12:00:00Z"
                dup = closing_revisions.save_closing_evidence(
                    db, [item, dict(item)], t2,
                    expected_feature_version=closing.CLOSING_FEATURE_VERSION)
                self.assertEqual(dup["inserted"], 0)
                self.assertEqual(dup["corrected"], 0)
                self.assertEqual(dup["unchanged"], 1)
                self.assertEqual(dup["duplicates"], 2)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM closing_evidence_revisions").fetchone()[0], 0)
                self.assertEqual(db.execute(
                    "SELECT available_from FROM closing_evidence WHERE game='g1'"
                ).fetchone()[0], "2026-12-02T12:00:00+00:00")

                # Two differing bodies for one key in one batch reject atomically.
                conflict_item = {**item, "totalPts": 6}
                with self.assertRaises(closing_revisions.ClosingEvidenceConflictError):
                    closing_revisions.save_closing_evidence(
                        db, [item, conflict_item], "2026-12-03T13:00:00Z",
                        expected_feature_version=closing.CLOSING_FEATURE_VERSION)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM closing_evidence_conflicts").fetchone()[0], 1)

                # Forward correction: old bytes remain immutable in revisions.
                corrected = {**item, "status": "rejected",
                             "reason": "event_box_score_mismatch",
                             "close": None, "branch": None, "totalPts": 0}
                t3 = "2026-12-04T12:00:00Z"
                correction = closing_revisions.save_closing_evidence(
                    db, [corrected], t3,
                    expected_feature_version=closing.CLOSING_FEATURE_VERSION)
                self.assertEqual(correction["corrected"], 1)
                revs = db.execute(
                    "SELECT known_from,known_until,status FROM "
                    "closing_evidence_revisions WHERE game='g1'").fetchall()
                self.assertEqual(revs, [("2026-12-02T12:00:00+00:00",
                                         "2026-12-04T12:00:00+00:00",
                                         "reconciled")])
                resolver = closing_revisions.ClosingEvidenceResolver(db)
                at_t2 = resolver.resolve("g1", t2)
                at_t3 = resolver.resolve("g1", t3)
                self.assertEqual(at_t2["evidenceStatus"], "reconciled")
                self.assertFalse(at_t2["current"])
                self.assertEqual(at_t2["knownUntil"], "2026-12-04T12:00:00+00:00")
                self.assertEqual(at_t3["evidenceStatus"], "rejected")
                self.assertTrue(at_t3["current"])
                self.assertTrue(at_t2["interval"]["untilExclusive"])

                # Same-timestamp differing body conflicts explicitly and never
                # overwrites issued evidence.
                with self.assertRaises(closing_revisions.ClosingEvidenceConflictError):
                    closing_revisions.save_closing_evidence(
                        db, [{**corrected, "totalPts": 1}], t3,
                        expected_feature_version=closing.CLOSING_FEATURE_VERSION)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM closing_evidence_conflicts").fetchone()[0], 2)
                self.assertEqual(resolver.resolve("g1", t3)["body"]["totalPts"], 0)

                # Unverified backdated import is rejected with audit evidence.
                earlier = {**item, "totalPts": 8}
                with self.assertRaises(closing_revisions.ClosingEvidenceBackdatedError):
                    closing_revisions.save_closing_evidence(
                        db, [earlier], "2026-12-01T12:00:00Z",
                        expected_feature_version=closing.CLOSING_FEATURE_VERSION)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM closing_evidence_rejections").fetchone()[0], 1)
                # The explicit label mode records a labelled rejection and does
                # not create a historical fact.
                labelled = closing_revisions.save_closing_evidence(
                    db, [earlier], "2026-12-01T13:00:00Z",
                    expected_feature_version=closing.CLOSING_FEATURE_VERSION,
                    label_unverified_backdated=True)
                self.assertEqual(labelled["rejected"], 1)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM closing_evidence_rejections").fetchone()[0], 2)
                self.assertEqual(resolver.resolve("g1", "2026-12-01T13:00:00Z")["status"],
                                 "future_unknown")

                # Verified backdated vintage splits the predecessor interval
                # without replacing the newer current version.
                backdated = {**item, "totalPts": 6}
                tb = "2026-12-03T00:00:00Z"
                verified = closing_revisions.save_closing_evidence(
                    db, [backdated], tb,
                    expected_feature_version=closing.CLOSING_FEATURE_VERSION,
                    verified_backdated=True)
                self.assertEqual(verified["backdated"], 1)
                resolver = closing_revisions.ClosingEvidenceResolver(db)
                history = resolver.history("g1")
                self.assertEqual([(h["knownFrom"], h["knownUntil"], h["body"]["totalPts"])
                                  for h in history], [
                    ("2026-12-02T12:00:00+00:00", "2026-12-03T00:00:00+00:00", 4),
                    ("2026-12-03T00:00:00+00:00", "2026-12-04T12:00:00+00:00", 6),
                    ("2026-12-04T12:00:00+00:00", None, 0),
                ])
                self.assertEqual(resolver.resolve("g1", "2026-12-03T06:00:00Z")["body"]["totalPts"], 6)
                self.assertEqual(resolver.resolve("g1", t3)["body"]["totalPts"], 0)
                self.assertTrue(resolver.resolve("g1", t3)["current"])
                self.assertTrue(resolver.history("g1")[1]["backdated"])
            finally:
                db.close()

    def test_migration_twice_and_legacy_row_normalization(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.sqlite3"
            raw = __import__("sqlite3").connect(path)
            raw.execute("""CREATE TABLE closing_evidence (
                game TEXT NOT NULL, feature_version TEXT NOT NULL, date TEXT,
                season INTEGER, status TEXT NOT NULL, reason TEXT, branch TEXT,
                available_from TEXT NOT NULL, observed_at TEXT NOT NULL,
                source TEXT NOT NULL, body BLOB NOT NULL,
                PRIMARY KEY(game, feature_version)) WITHOUT ROWID""")
            raw.execute("""CREATE TABLE inputs (name TEXT PRIMARY KEY, body BLOB NOT NULL)
                           WITHOUT ROWID""")
            legacy_body = {
                "game": "legacy1", "featureVersion": closing.CLOSING_FEATURE_VERSION,
                "status": "reconciled", "closingPlayers": 1,
                "zeroMinutePlayers": 0, "gameReasons": [],
            }
            raw.execute(
                "INSERT INTO closing_evidence VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                ("legacy1", closing.CLOSING_FEATURE_VERSION, "2026-11-01", 2027,
                 "reconciled", None, "close", "2026-11-02T00:00:00Z",
                 "2026-11-02T00:00:00Z", closing.CLOSING_SOURCE,
                 pack(legacy_body)))
            raw.commit()
            raw.close()
            db = connect(path)
            try:
                status1 = closing_revisions.migration_status(db)
                self.assertEqual(status1["currentVersion"], 1)
                self.assertEqual(status1["applied"][0]["details"]["metadataSeeded"], 1)
                self.assertEqual(status1["applied"][0]["details"]["normalizedTimestamps"], 1)
                resolver = closing_revisions.ClosingEvidenceResolver(db)
                resolved = resolver.resolve("legacy1", "2026-11-02T00:00:00Z")
                self.assertEqual(resolved["status"], "available")
                self.assertEqual(resolved["knownFrom"],
                                 "2026-11-02T00:00:00+00:00")
                self.assertEqual(resolved["body"]["closingPlayers"], 1)
                self.assertEqual(resolver.resolve(
                    "legacy1", "2026-11-01T23:59:59Z")["status"], "future_unknown")
                before_counts = {
                    table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                    for table in ("closing_evidence", "closing_evidence_meta",
                                  "closing_evidence_revisions",
                                  "closing_evidence_coverage",
                                  "closing_evidence_migrations")
                }
            finally:
                db.close()
            # Second open runs the idempotent migration no-op.
            db2 = connect(path)
            try:
                status2 = closing_revisions.migration_status(db2)
                self.assertEqual(len(status2["applied"]), 1)
                after_counts = {
                    table: db2.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                    for table in before_counts
                }
                self.assertEqual(after_counts, before_counts)
                self.assertEqual(db2.execute(
                    "SELECT body FROM closing_evidence WHERE game='legacy1'"
                ).fetchone()[0], pack(legacy_body))
            finally:
                db2.close()

    def test_archive_import_old_snapshot_correction_asof_and_refresh_path(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            game = "0022600901"
            spec = _game_spec(game, "2026-12-01", "closing",
                              complete_team=True)
            _write_archive(archive, 2027, [spec])
            db = connect(tmp / "import.sqlite3")
            try:
                old_rows = []
                for item in spec["box"]:
                    row = {
                        "game": game, "player": item["player_id"],
                        "date": "2026-12-01", "min": item["min"],
                        "team": item["team_id"], "opponent": item["opp_team_id"],
                        "status": "played", "tf": 0, "ff": 0,
                        **{key: item[key] for key in (
                            "tov", "pts", "fgm", "fga", "fg3m", "fg3a",
                            "ftm", "fta", "oreb", "dreb", "ast", "stl",
                            "blk", "pf")},
                    }
                    old_rows.append(row)
                for old_item in old_rows:
                    db.execute(
                        "INSERT OR REPLACE INTO appearances "
                        "(game,player,date,body,known_from) VALUES (?,?,?,?,?)",
                        (old_item["game"], old_item["player"],
                         old_item["date"], pack(old_item), ""))
                    db.execute(
                        "INSERT OR IGNORE INTO appearance_coverage "
                        "(game,player,first_known_from) VALUES (?,?,?)",
                        (old_item["game"], old_item["player"], ""))
                old_snapshot = {"forecasts": {"p1": [{
                    "gameId": game, "date": "2026-12-01", "min": 30.0,
                    "reasonCodes": ["CLOSING_HISTORY_UNAVAILABLE"]}]}}
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                           ("1", "1", "2026-12-01T00:00:00+00:00",
                            pack(old_snapshot)))
                db.commit()
                # Old rows/snapshot carry no closing fields.
                before_rows = [unpack(body) for (body,) in db.execute(
                    "SELECT body FROM appearances")]
                self.assertTrue(all("closing" not in row for row in before_rows))
                old_snapshot_read = service.snapshot(
                    db, "1", "1", as_of="2026-12-01T00:00:00+00:00")
                self.assertEqual(old_snapshot_read, old_snapshot)
                index = replay_origin.EvidenceIndex(db)
                before_ev = index.evidence(
                    "2026-12-02T11:59:59Z", target_date="2026-12-02",
                    policy="strict",
                    fallback_weights={"pts": 1.0}, fallback_scoring_provenance="t",
                    model_version="m", calibration_mode="none",
                    include_team=True, include_role_events=True,
                    include_injuries=True, include_schedule=False, league=None)
                self.assertEqual(sum(
                    1 for rows in before_ev["histories"].values() for row in rows
                    if row.get("closing")), 0)

                t1 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                _reports, states = service._import_archive(
                    db, (2027,), t1, archive, False, set())
                self.assertEqual(states[0]["status"], "ok")
                self.assertEqual(states[0]["closingRows"], 11)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM closing_evidence").fetchone()[0], 1)
                current = unpack(db.execute(
                    "SELECT body FROM closing_evidence WHERE game=?",
                    (game,)).fetchone()[0])
                self.assertEqual(current["status"], "reconciled")
                self.assertEqual(current["observationType"], "observed_archive_import")
                self.assertIn("provenance", current)
                audit = service.closing_audit(db)
                self.assertEqual(audit["evidence"]["rows"], 1)
                self.assertEqual(audit["evidenceRevisions"]["games"], 1)
                self.assertEqual(audit["evidenceRevisions"]["versions"], 1)
                self.assertEqual(audit["asOf"], None)

                # Earlier origin still sees the old revision without closing;
                # the observation origin sees the new closing feature.
                index = replay_origin.EvidenceIndex(db)
                for origin, expected_closing in (
                        ("2026-12-02T11:59:59Z", 0),
                        ("2026-12-02T12:00:00Z", 11)):
                    ev = index.evidence(
                        origin, target_date="2026-12-03", policy="strict",
                        fallback_weights={"pts": 1.0},
                        fallback_scoring_provenance="t", model_version="m",
                        calibration_mode="none", include_team=True,
                        include_role_events=True, include_injuries=True,
                        include_schedule=False, league=None)
                    closing_rows = [
                        row for rows in ev["histories"].values() for row in rows
                        if row.get("closing")]
                    self.assertEqual(len(closing_rows), expected_closing, origin)
                # As-of evidence reader boundary.
                self.assertEqual(service.closing_evidence_at(
                    db, as_of="2026-12-02T11:59:59Z")["count"], 0)
                at_after = service.closing_evidence_at(
                    db, as_of="2026-12-02T12:00:00Z")
                self.assertEqual(at_after["count"], 1)
                self.assertEqual(at_after["rows"][0]["evidenceStatus"], "reconciled")
                self.assertEqual(at_after["rows"][0]["revisionId"][:4], "rev-")

                # Repeated identical archive import at a later observation is
                # idempotent for evidence revisions and preserves timestamps.
                t2 = t1 + timedelta(minutes=10)
                _reports, states = service._import_archive(
                    db, (2027,), t2, archive, False, set())
                self.assertEqual(states[0]["status"], "ok")
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM closing_evidence").fetchone()[0], 1)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM closing_evidence_revisions").fetchone()[0], 0)
                row = db.execute(
                    "SELECT available_from,observed_at FROM closing_evidence "
                    "WHERE game=?", (game,)).fetchone()
                self.assertEqual(row[0], "2026-12-02T12:00:00+00:00")

                # Later archive correction rejects closing but preserves the
                # reconciled quarter and prior evidence revision.
                corrected = _game_spec(game, "2026-12-01", "rejected_game",
                                        complete_team=True)
                _write_archive(archive, 2027, [corrected])
                t3 = t2 + timedelta(minutes=10)
                _reports, states = service._import_archive(
                    db, (2027,), t3, archive, False, set())
                self.assertEqual(states[0]["status"], "ok")
                self.assertEqual(states[0]["closingRows"], 0)
                current = unpack(db.execute(
                    "SELECT body FROM closing_evidence WHERE game=?",
                    (game,)).fetchone()[0])
                self.assertEqual(current["status"], "rejected")
                self.assertIn("event_box_score_mismatch", current["gameReasons"])
                revisions = db.execute(
                    "SELECT known_from,known_until,status FROM "
                    "closing_evidence_revisions WHERE game=?",
                    (game,)).fetchall()
                self.assertEqual(revisions, [("2026-12-02T12:00:00+00:00",
                                              "2026-12-02T12:20:00+00:00",
                                              "reconciled")])
                audit = service.closing_audit(db)
                self.assertEqual(audit["evidenceRevisions"]["currentVersions"], 1)
                self.assertEqual(audit["evidenceRevisions"]["historicalVersions"], 1)
                self.assertEqual(audit["evidenceRevisions"]["statusCounts"],
                                 {"reconciled": 1, "rejected": 1})
                at_before = service.closing_evidence_at(
                    db, as_of="2026-12-02T12:19:59Z")
                self.assertEqual(at_before["rows"][0]["evidenceStatus"], "reconciled")
                at_now = service.closing_evidence_at(
                    db, as_of="2026-12-02T12:20:00Z")
                self.assertEqual(at_now["rows"][0]["evidenceStatus"], "rejected")
                # Old appearance revision retains closing; current has quarter
                # preserved but no usable closing feature.
                current_row = unpack(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0])
                self.assertIn("quarter", current_row)
                self.assertNotIn("closing", current_row)
                revisions_app = [unpack(body) for (body,) in db.execute(
                    "SELECT body FROM appearance_revisions WHERE game=? AND player='p1'",
                    (game,))]
                self.assertTrue(any("closing" in row for row in revisions_app))
            finally:
                db.close()

    def test_closing_backfill_preserves_unrelated_fields_dry_run_and_idempotence(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            game = "0022600910"
            spec = _game_spec(game, "2026-12-01", "trade")
            _write_archive(archive, 2027, [spec])
            db = connect(tmp / "backfill.sqlite3")
            try:
                old = {
                    "game": game, "player": "p1", "date": "2026-12-01",
                    "min": 48.0, "team": "1", "opponent": "2",
                    "status": "played", "starter": True, "tf": 0, "ff": 0,
                    "tov": 0, "pts": 2, "fgm": 1, "fga": 1, "fg3m": 0,
                    "fg3a": 0, "ftm": 0, "fta": 0, "oreb": 0, "dreb": 0,
                    "ast": 0, "stl": 0, "blk": 0, "pf": 0,
                    "quarter": [{"seconds": 720.0, "attempts": [0, 0, 0],
                                 "makes": [0, 0, 0]} for _ in range(4)],
                    "periodCounts": {"oreb": [0, 0, 0, 0, 0]},
                    "periodEvidence": {"featureVersion": "quarter-period-1"},
                    "tradeNote": "preserve-me",
                }
                old["quarter"][3] = {"seconds": 720.0, "attempts": [1, 0, 0],
                                     "makes": [1, 0, 0]}
                db.execute(
                    "INSERT OR REPLACE INTO appearances "
                    "(game,player,date,body,known_from) VALUES (?,?,?,?,?)",
                    (old["game"], old["player"], old["date"], pack(old), ""))
                db.execute(
                    "INSERT OR IGNORE INTO appearance_coverage "
                    "(game,player,first_known_from) VALUES (?,?,?)",
                    (old["game"], old["player"], ""))
                db.commit()
                before = unpack(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0])

                dry = service.backfill_closing_evidence(
                    db, seasons=(2027,), archive_dir=archive,
                    now="2026-12-02T12:00:00Z", dry_run=True)
                self.assertTrue(dry["dryRun"])
                self.assertEqual(dry["totals"]["wouldPatchRows"], 1)
                self.assertEqual(dry["totals"]["patchedRows"], 0)
                self.assertEqual(dry["totals"]["closingEvidenceInserted"], 1)
                self.assertEqual(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0], pack(before))
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM closing_evidence").fetchone()[0], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM closing_evidence_meta").fetchone()[0], 0)

                t1 = "2026-12-02T12:00:00Z"
                report = service.backfill_closing_evidence(
                    db, seasons=(2027,), archive_dir=archive, now=t1)
                self.assertEqual(report["totals"]["patchedRows"], 1)
                self.assertEqual(report["totals"]["closingEvidenceInserted"], 1)
                self.assertEqual(report["totals"]["skippedNoClosing"], 0)
                after = unpack(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0])
                for key in ("team", "opponent", "starter", "quarter",
                            "periodCounts", "periodEvidence", "tradeNote",
                            "tf", "ff", "min", "pts"):
                    self.assertEqual(after[key], before[key], key)
                self.assertIn("closing", after)
                self.assertEqual(after["closing"]["pts"], 2)
                # Old body remains in revisions at the blank legacy vintage.
                revision = unpack(db.execute(
                    "SELECT body FROM appearance_revisions WHERE game=? "
                    "AND player='p1' AND known_from=''", (game,)).fetchone()[0])
                self.assertEqual(revision, before)
                # Repeat at a later observation time is idempotent.
                t2 = "2026-12-02T12:10:00Z"
                repeated = service.backfill_closing_evidence(
                    db, seasons=(2027,), archive_dir=archive, now=t2)
                self.assertEqual(repeated["totals"]["patchedRows"], 0)
                self.assertEqual(repeated["totals"]["unchangedRows"], 1)
                self.assertEqual(repeated["totals"]["closingEvidenceUnchanged"], 1)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM closing_evidence").fetchone()[0], 1)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM closing_evidence_revisions").fetchone()[0], 0)
                # A backdated targeted import with different evidence is
                # labelled/rejected, not silently rewritten or backdated.
                changed_archive = tmp / "changed_archive"
                _write_archive(changed_archive, 2027, [
                    _game_spec(game, "2026-12-01", "rejected_game")])
                backdated = service.backfill_closing_evidence(
                    db, seasons=(2027,), archive_dir=changed_archive,
                    now="2026-12-02T11:00:00Z",
                    label_unverified_backdated=True)
                self.assertEqual(backdated["totals"]["closingEvidenceRejected"], 1)
                self.assertEqual(backdated["totals"]["patchedRows"], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM closing_evidence_rejections").fetchone()[0], 1)
                with self.assertRaises(ValueError):
                    service.backfill_closing_evidence(
                        db, seasons=(2027,), archive_dir=archive,
                        now="2026-12-02T12:00:00")  # naive timestamp
            finally:
                db.close()

    def test_role_validation_arms_and_retrospective_reconstruction(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "replay.db")
            try:
                rows = []
                for gi in range(70):
                    day = (date(2026, 1, 1) + timedelta(days=gi * 2)).isoformat()
                    game = f"g{gi}"
                    close = gi % 2 == 0
                    edge = 0.0 if close else 25.0
                    for team, opp, off in (("DEN", "LAL", 114 + edge), ("LAL", "DEN", 114)):
                        tr = {"game": game, "date": day, "team": team, "pace": 100,
                              "off_rating": off, "def_rating": 108,
                              "opp_tov_per100": 14, "opp_misses_per100": 45,
                              "opp_fta_per100": 20}
                        db.execute("INSERT OR REPLACE INTO team_games VALUES (?,?,?)",
                                   (game, team, pack(tr)))
                    for team, base in (("DEN", 0), ("LAL", 2)):
                        for pi in range(2):
                            pid = f"p{base + pi}"
                            if pid == "p0":
                                minutes = 32 if gi < 50 else 20
                                starter = gi < 50
                            else:
                                minutes = 28 + (2 if close else 0)
                                starter = True
                            row = {
                                "game": game, "player": pid, "date": day,
                                "min": minutes, "team": team,
                                "opponent": "LAL" if team == "DEN" else "DEN",
                                "starter": starter, "status": "played",
                                "pts": 21.0, "ast": 3, "reb": 6, "stl": 1,
                                "blk": 0, "to": 2, "fg3m": 2, "fgm": 8,
                                "fga": 16, "fg3a": 5, "fta": 4, "ftm": 3,
                                "oreb": 1, "dreb": 5, "tov": 2, "pf": 2,
                                "tf": 0, "ff": 0,
                                "quarter": [
                                    {"seconds": minutes * 60 / 4,
                                     "attempts": [0, 0, 0],
                                     "makes": [0, 0, 0]}
                                    for _ in range(4)
                                ] + [{"seconds": 0.0, "attempts": [0, 0, 0],
                                      "makes": [0, 0, 0]}],
                            }
                            row["quarter"][3]["attempts"] = [11, 5, 4]
                            row["quarter"][3]["makes"] = [6, 2, 3]
                            row["closing"] = {
                                "version": closing.CLOSING_VERSION,
                                "featureVersion": closing.CLOSING_FEATURE_VERSION,
                                "reconciled": True, "close": close,
                                "overtime": False,
                                "minutes": 4.0 if close else 1.0,
                                "fga": 2 if close else 0,
                                "fta": 1 if close else 0,
                                "pts": 4 if close else 0,
                                "branch": "close" if close else "lopsided",
                            }
                            rows.append(row)
                # All rows are observed at 2026-06-01, after the early target
                # block: strict PIT origins cannot see them, while the labelled
                # retrospective observation origin can.
                observation = "2026-06-01T12:00:00+00:00"
                for row in rows:
                    db.execute("INSERT OR REPLACE INTO appearances VALUES (?,?,?,?,?)",
                               (row["game"], row["player"], row["date"],
                                pack(row), observation))
                # A12a origin-only identity requires an origin-known schedule
                # revision to resolve the forecast opponent; target outcome
                # opponent fields are never used for pregame identity.
                schedule.store_schedule_revision(
                    db,
                    {"season": "2026", "source": "synthetic_role_replay_schedule",
                     "teams": {"DEN": "DEN", "LAL": "LAL"},
                     "games": [
                         {"gameId": f"g{gi}", "week": 1,
                          "date": (date(2026, 1, 1)
                                   + timedelta(days=gi * 2)).isoformat(),
                          "tipoff": (date(2026, 1, 1)
                                     + timedelta(days=gi * 2)).isoformat()
                          + "T19:00:00+00:00",
                          "home": "DEN", "away": "LAL"}
                         for gi in range(70)]},
                    source="synthetic_role_replay_schedule",
                    known_from="2026-01-01T00:00:00+00:00",
                    season="2026", recorded_at="2026-01-01T00:00:00+00:00")
                db.commit()
                start = (date(2026, 1, 1) + timedelta(days=64 * 2)).isoformat()
                end = (date(2026, 1, 1) + timedelta(days=69 * 2)).isoformat()
                strict = role_validation.replay(
                    db, start=start, end=end, max_cases=12, draws=16,
                    focus="p0")
                # Strict chronological origins precede the observation time:
                # no closing features/applications, explicitly a data blocker
                # rather than a performance claim.
                self.assertEqual(strict["sample"]["cases"], 0)
                self.assertEqual(strict["sample"]["closingAppliedCases"], {})
                self.assertFalse(strict["retrospectiveReconstruction"])
                self.assertTrue(strict["strictPointInTime"])
                retro = role_validation.replay(
                    db, start=start, end=end, max_cases=12, draws=16,
                    focus="p0", observation_origin="2026-06-10T12:00:00Z")
                self.assertTrue(retro["retrospectiveReconstruction"])
                self.assertFalse(retro["strictPointInTime"])
                self.assertEqual(retro["observationOrigin"],
                                 "2026-06-10T12:00:00+00:00")
                self.assertGreater(retro["sample"]["cases"], 0)
                self.assertGreater(
                    retro["sample"]["closingFeatureAppearancesInHistory"], 0)
                self.assertTrue(retro["sample"]["closingFitAvailable"])
                coverage = retro["sample"]["armApplicationCoverage"]
                self.assertGreater(coverage["fastRole"]["roleApplied"], 0)
                self.assertGreater(coverage["closingScenarios"]["closingApplied"], 0)
                self.assertGreater(coverage["fastRoleAndClosing"]["roleApplied"], 0)
                self.assertGreater(coverage["fastRoleAndClosing"]["closingApplied"], 0)
                self.assertGreater(
                    retro["sample"]["closingAppliedCases"]["closingScenarios"], 0)
                gate = retro["releaseGate"]
                self.assertFalse(gate["passed"])
                self.assertFalse(gate["promotionEligible"])
                self.assertIsNone(gate["promotedCandidate"])
                self.assertFalse(gate["defaultModelChangedByReplay"])
                self.assertEqual(gate["decision"], "KEEP_DEFAULT_MODEL")
                self.assertEqual(gate["reason"],
                                 "RETROSPECTIVE_RECONSTRUCTION_NOT_ELIGIBLE_FOR_PROMOTION")
            finally:
                db.close()

    def test_cli_closing_evidence_at_and_audit_asof(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cli.sqlite3"
            db = connect(path)
            try:
                item = {
                    "game": "0022600999",
                    "featureVersion": closing.CLOSING_FEATURE_VERSION,
                    "date": "2026-12-01", "season": 2027,
                    "status": "reconciled", "reason": None, "branch": "close",
                    "overtime": False, "overtimePeriods": [], "close": True,
                    "marginAtWindowStart": 3, "closingPlayers": 2,
                    "zeroMinutePlayers": 0, "totalPts": 4, "totalFga": 2,
                    "totalFta": 0, "totalClosingMinutes": 5.0,
                    "window": {"seconds": 300.0}, "gameReasons": [],
                    "rejectionReasons": {}, "rejectedPlayers": {},
                }
                closing_revisions.save_closing_evidence(
                    db, [item], "2026-12-02T12:00:00Z",
                    expected_feature_version=closing.CLOSING_FEATURE_VERSION)
                db.commit()
            finally:
                db.close()
            cli_main = importlib.import_module("fantasy_projections.__main__")
            with mock.patch.object(sys, "argv", [
                    "fantasy_projections", "--db", str(path),
                    "closing-evidence-at", "--as-of", "2026-12-02T11:59:59Z"]):
                buffer = io.StringIO()
                with redirect_stdout(buffer):
                    cli_main.cli()
                before = json.loads(buffer.getvalue())
            self.assertEqual(before["count"], 0)
            with mock.patch.object(sys, "argv", [
                    "fantasy_projections", "--db", str(path),
                    "closing-evidence-at", "--as-of", "2026-12-02T12:00:00Z"]):
                buffer = io.StringIO()
                with redirect_stdout(buffer):
                    cli_main.cli()
                after = json.loads(buffer.getvalue())
            self.assertEqual(after["count"], 1)
            self.assertEqual(after["rows"][0]["evidenceStatus"], "reconciled")
            db = connect(path)
            try:
                audit = service.closing_audit(
                    db, as_of="2026-12-02T11:59:59Z")
                self.assertEqual(audit["evidence"]["rows"], 0)
                self.assertEqual(audit["evidenceRevisions"]["versions"], 1)
                audit_after = service.closing_audit(
                    db, as_of="2026-12-02T12:00:00Z")
                self.assertEqual(audit_after["evidence"]["rows"], 1)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
