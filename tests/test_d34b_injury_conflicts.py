"""D34b regression tests: injury-report conflicts across archive, PDF, durable
history and refresh merge boundaries.

All fixtures are synthetic/contract-only; no network or main DB access.
"""
from __future__ import annotations

import datetime as dt_mod
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq

from . import calibration, injury_report_history as history, model
from . import service, sources

UTC = dt_mod.timezone.utc
GAMES = [{
    "id": "g1", "date": "2026-12-11", "home": "DEN", "away": "LAL",
    "homeName": "Denver Nuggets", "awayName": "Los Angeles Lakers",
    "tipoff": "2026-12-11T00:30:00Z", "week": 8, "status": 1,
}]
NAMES = {"12345": "Test Player"}


def _slot(team, opponent, status):
    return {
        "team": team, "opponent": opponent, "status": status,
        "explicitNotYetSubmitted": status == "not_yet_submitted",
        "statusRowSeen": status == "submitted",
        "teamNamedInReport": status != "unknown",
    }


def make_edition(published, statuses=(), *, observed=None, slots=None,
                 games=None, unmatched=None, source=None):
    if observed is None:
        observed = (history._parse_ts(published) +
                    dt_mod.timedelta(minutes=5)).isoformat()
    if games is None:
        if slots is None:
            slots = {"LAL": "submitted", "DEN": "submitted"}
        slot_rows = [
            _slot(team, "DEN" if team == "LAL" else "LAL", status)
            for team, status in slots.items()
        ]
        games = [{
            "gameId": "g1", "date": "2026-12-11", "matchup": "LAL@DEN",
            "home": "DEN", "away": "LAL",
            "tipoff": "2026-12-11T00:30:00Z", "slots": slot_rows,
        }]
    normalized_statuses = []
    for item in statuses:
        if isinstance(item, dict):
            row = dict(item)
            row.setdefault("statusSource", "TEST_REPORT")
            row.setdefault("detail", "Ankle")
            row.setdefault("rawPlayer", "Player, Test")
            row.setdefault("team", "DEN")
            normalized_statuses.append(row)
        else:
            gid, pid, raw, team = item[:4]
            detail = item[4] if len(item) > 4 else "Ankle"
            normalized_statuses.append({
                "gameId": gid, "playerId": pid, "team": team,
                "status": raw, "detail": detail, "rawPlayer": "Player, Test",
                "statusSource": "TEST_REPORT",
            })
    payload = {
        "schemaVersion": "report-edition-a14b-1",
        "parserVersion": "test-parser-1",
        "issued": published,
        "issuedUtc": history._parse_ts(published).isoformat(),
        "reportDate": "2026-12-11",
        "reportDates": ["2026-12-11"],
        "games": games,
        "matchedReports": normalized_statuses,
        "unmatchedStatusRows": list(unmatched or []),
        "unreportedScheduleGames": [],
        "anomalies": [],
        "gaps": {},
        "observedAt": history._parse_ts(observed).isoformat(),
        "observedAtSource": "test_observation",
        "sourceFiles": {},
    }
    if source is not None:
        payload["source"] = source
    return payload


def layout(*lines, title="12/10/26 02:00 PM"):
    return (
        "                                         Injury Report: " + title + "\n"
        "Game Date    Game Time    Matchup   Team                        Player Name         Current Status   Reason\n"
        + "\n".join(lines) + "\n"
    )


def row_line(team_name, player, status, detail="Ankle",
             date="12/11/2026", matchup="LAL@DEN"):
    return (
        f"{date}   07:00 (ET)   {matchup}   {team_name:<26} "
        f"{player:<18} {status:<16} {detail}")


class _HistoryDbMixin:
    def open_db(self):
        tmp = TemporaryDirectory(prefix="d34b-test-")
        self.addCleanup(tmp.cleanup)
        db = sqlite3.connect(Path(tmp.name) / "store.sqlite3")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE inputs (name TEXT PRIMARY KEY, body BLOB)")
        history.migrate(db, now="2026-12-10T00:00:00+00:00")
        return db

    def ingest(self, db, edition, **kwargs):
        kwargs.setdefault("observed_at", edition["observedAt"])
        kwargs.setdefault("recorded_at", edition["observedAt"])
        return history.ingest_edition(db, edition, **kwargs)


class ArchiveInjuryConflictTest(unittest.TestCase, _HistoryDbMixin):
    def _parquet(self, tmp, rows, name="injury.parquet"):
        path = Path(tmp) / name
        pq.write_table(pa.Table.from_pylist(rows), path)
        return path

    def test_same_time_conflict_ambiguous_both_orders_archive_and_history(self):
        report_dt = dt_mod.datetime(2026, 12, 10, 19, 0, tzinfo=UTC)
        rows = [
            {"game_id": "g1", "player_id": "12345", "team_id": "DEN",
             "status": "Out", "report_time": report_dt, "detail": "Ankle"},
            {"game_id": "g1", "player_id": "12345", "team_id": "DEN",
             "status": "Available", "report_time": report_dt,
             "detail": "Ankle"},
        ]
        cutoff = dt_mod.datetime(2026, 12, 10, 20, 0, tzinfo=UTC)
        outcomes = []
        with TemporaryDirectory(prefix="d34b-archive-") as tmp:
            for label, ordered in (("out_first", rows),
                                   ("available_first", list(reversed(rows)))):
                path = self._parquet(tmp, ordered, f"injury-{label}.parquet")
                _, injuries, _ = sources.load_archive(
                    {"injury_report": path}, cutoff)
                injury = injuries[("g1", "12345")]
                self.assertIsNone(injury["status"])
                self.assertTrue(injury["ambiguous"])
                self.assertEqual(
                    {item["status"] for item in injury["ambiguousStatuses"]},
                    {"out", "available"})
                editions = sources.load_archive_report_editions(
                    {"injury_report": path}, cutoff=cutoff.isoformat(),
                    observed_at="2026-12-10T20:00:00+00:00",
                    games_by_id={})
                self.assertEqual(len(editions), 1)
                edition = editions[0]
                self.assertEqual(
                    [item["status"] for item in edition["matchedReports"]],
                    ["Available", "Out"])
                self.assertEqual(
                    {item["type"] for item in edition["anomalies"]},
                    {"conflicting_same_time_archive_injury_reports"})
                db = self.open_db()
                result = self.ingest(db, edition)
                snap = history.status_as_of(
                    db, "2026-12-10T20:30:00+00:00")
                resolved = snap["statusIndex"]["g1|12345"]
                self.assertTrue(resolved["ambiguous"])
                self.assertIsNone(resolved["status"])
                self.assertFalse(resolved["cleared"])
                self.assertEqual(
                    {item["status"] for item in resolved["ambiguousStatuses"]},
                    {"available", "out"})
                self.assertEqual(snap["provenance"]["ambiguousStatusRows"], 1)
                replay, provenance = history.replay_injuries_at(
                    db, "2026-12-10T20:30:00+00:00")
                self.assertTrue(replay[("g1", "12345")]["ambiguous"])
                self.assertIsNone(replay[("g1", "12345")]["status"])
                self.assertEqual(provenance["ambiguousRowsKnown"], 1)
                forecast = model.forecast(
                    {"id": "12345", "team": "DEN", "nbaTeamId": "DEN"},
                    GAMES[0], [], {"pts": 1.0}, injury, n=8, seed=1)
                self.assertNotEqual(forecast["forecastBasis"],
                                    "official_status_zero")
                self.assertEqual(forecast["availability"]["status"], "unknown")
                self.assertTrue(forecast["availability"]["ambiguous"])
                outcomes.append((result["editionId"],
                                 resolved["status"],
                                 [c["status"] for c in
                                  resolved["ambiguousStatuses"]]))
            self.assertEqual(outcomes[0], outcomes[1])

    def test_latest_visible_equivalence_correction_cutoff_and_invalid_times(self):
        t18 = dt_mod.datetime(2026, 12, 10, 18, 0, tzinfo=UTC)
        t19 = dt_mod.datetime(2026, 12, 10, 19, 0, tzinfo=UTC)
        t21 = dt_mod.datetime(2026, 12, 10, 21, 0, tzinfo=UTC)
        cutoff = dt_mod.datetime(2026, 12, 10, 20, 0, tzinfo=UTC)
        with TemporaryDirectory(prefix="d34b-archive2-") as tmp:
            # Equivalent duplicates collapse and later reports beyond the
            # cutoff are invisible.
            equivalent = [
                {"game_id": "g1", "player_id": "12345", "team_id": "DEN",
                 "status": "Out", "report_time": t18, "detail": "Ankle"},
                {"game_id": "g1", "player_id": "12345", "team_id": "DEN",
                 "status": "Out", "report_time": t18, "detail": "Ankle"},
                {"game_id": "g1", "player_id": "12345", "team_id": "DEN",
                 "status": "Available", "report_time": t21,
                 "detail": "Ankle"},
            ]
            for label, rows in (("a", equivalent),
                                ("b", list(reversed(equivalent)))):
                path = self._parquet(tmp, rows, f"equiv-{label}.parquet")
                _, injuries, _ = sources.load_archive(
                    {"injury_report": path}, cutoff)
                self.assertEqual(injuries[("g1", "12345")]["status"], "Out")
                self.assertFalse(injuries[("g1", "12345")].get("ambiguous"))
                editions = sources.load_archive_report_editions(
                    {"injury_report": path}, cutoff=cutoff.isoformat(),
                    observed_at="2026-12-10T20:00:00+00:00",
                    games_by_id={})
                self.assertEqual(len(editions), 1)
                self.assertEqual(
                    [item["status"] for item in editions[0]["matchedReports"]],
                    ["Out"])
                self.assertEqual(editions[0]["anomalies"], [])

            # Independently identified later correction wins in both orders.
            corrected = [
                {"game_id": "g1", "player_id": "12345", "team_id": "DEN",
                 "status": "Out", "report_time": t18, "detail": "Ankle"},
                {"game_id": "g1", "player_id": "12345", "team_id": "DEN",
                 "status": "Available", "report_time": t19,
                 "detail": "Ankle"},
            ]
            for label, rows in (("c", corrected),
                                ("d", list(reversed(corrected)))):
                path = self._parquet(tmp, rows, f"correct-{label}.parquet")
                _, injuries, _ = sources.load_archive(
                    {"injury_report": path}, cutoff)
                self.assertEqual(
                    injuries[("g1", "12345")]["status"], "Available")
                editions = sources.load_archive_report_editions(
                    {"injury_report": path}, cutoff=cutoff.isoformat(),
                    observed_at="2026-12-10T20:00:00+00:00",
                    games_by_id={})
                self.assertEqual(len(editions), 2)
                self.assertEqual(
                    [item["status"]
                     for item in editions[0]["matchedReports"]], ["Out"])
                self.assertEqual(
                    [item["status"]
                     for item in editions[-1]["matchedReports"]],
                    ["Available"])
                db = self.open_db()
                for index, edition in enumerate(editions):
                    self.ingest(db, edition,
                                observed_at=f"2026-12-10T20:0{index}:00+00:00")
                resolved = history.status_as_of(
                    db, "2026-12-10T20:30:00+00:00")[
                        "statusIndex"]["g1|12345"]
                self.assertEqual(resolved["status"], "available")
                self.assertFalse(resolved["ambiguous"])
                earlier = history.status_as_of(
                    db, "2026-12-10T18:30:00+00:00",
                    availability="published_only")[
                        "statusIndex"]["g1|12345"]
                self.assertEqual(earlier["status"], "out")

            # Invalid timestamp row is skipped without hiding valid neighbor.
            invalid = [
                {"game_id": "g1", "player_id": "12345", "team_id": "DEN",
                 "status": "Out", "report_time": "garbled",
                 "detail": "Ankle"},
                {"game_id": "g1", "player_id": "12345", "team_id": "DEN",
                 "status": "Doubtful", "report_time": t19.isoformat(),
                 "detail": "Knee"},
            ]
            path = self._parquet(tmp, invalid, "invalid-time.parquet")
            _, injuries, _ = sources.load_archive(
                {"injury_report": path}, cutoff)
            self.assertEqual(injuries[("g1", "12345")]["status"], "Doubtful")
            editions = sources.load_archive_report_editions(
                {"injury_report": path}, cutoff=cutoff.isoformat(),
                observed_at="2026-12-10T20:00:00+00:00", games_by_id={})
            self.assertEqual(len(editions), 1)
            self.assertEqual(
                [item["status"] for item in editions[0]["matchedReports"]],
                ["Doubtful"])
            self.assertIn("invalid_report_time",
                          {item["type"] for item in editions[0]["anomalies"]})

    def test_archive_valid_out_doubtful_zero_and_missing_distinct_from_conflict(self):
        t19 = dt_mod.datetime(2026, 12, 10, 19, 0, tzinfo=UTC)
        cutoff = dt_mod.datetime(2026, 12, 10, 20, 0, tzinfo=UTC)
        db = self.open_db()
        empty = history.status_as_of(db, "2026-12-10T20:00:00+00:00")
        self.assertEqual(empty["statuses"], [])
        self.assertEqual(empty["provenance"]["status"],
                         "unavailable_no_report_editions")
        self.assertEqual(empty["provenance"]["ambiguousStatusRows"], 0)
        with TemporaryDirectory(prefix="d34b-archive3-") as tmp:
            for status in ("Out", "Doubtful"):
                path = self._parquet(tmp, [{
                    "game_id": "g1", "player_id": "12345",
                    "team_id": "DEN", "status": status,
                    "report_time": t19, "detail": "Ankle"}],
                    f"{status}.parquet")
                _, injuries, _ = sources.load_archive(
                    {"injury_report": path}, cutoff)
                injury = injuries[("g1", "12345")]
                forecast = model.forecast(
                    {"id": "12345", "team": "DEN", "nbaTeamId": "DEN"},
                    GAMES[0], [], {"pts": 1.0}, injury, n=8, seed=1)
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(forecast["reasonCodes"], [status.upper()])


class PdfReportConflictTest(unittest.TestCase, _HistoryDbMixin):
    def test_cross_team_conflict_resolution_requires_team_identity(self):
        lal_out = row_line("Los Angeles Lakers", "Player, Test", "Out")
        den_available = row_line(
            "Denver Nuggets", "Player, Test", "Available")
        for label, lines in (("lal_first", [lal_out, den_available]),
                             ("den_first", [den_available, lal_out])):
            with self.subTest(order=label, identity=False):
                text = layout(*lines)
                _, reports = sources.parse_report(text, NAMES, GAMES)
                row = reports[("g1", "12345")]
                self.assertIsNone(row["status"])
                self.assertTrue(row["ambiguous"])
                self.assertEqual(
                    {c["status"] for c in row["ambiguousStatuses"]},
                    {"out", "available"})
                edition = sources.parse_report_edition(
                    text, NAMES, GAMES,
                    observed_at="2026-12-10T19:30:00+00:00",
                    observed_at_source="test")
                self.assertEqual(
                    [(r["status"], r["team"])
                     for r in edition["matchedReports"]],
                    [("Available", "DEN"), ("Out", "LAL")])
                self.assertEqual(
                    edition["listingConflicts"][0]["resolution"], "ambiguous")
                db = self.open_db()
                self.ingest(db, edition)
                resolved = history.status_as_of(
                    db, "2026-12-10T20:00:00+00:00")[
                        "statusIndex"]["g1|12345"]
                self.assertIsNone(resolved["status"])
                self.assertTrue(resolved["ambiguous"])
                self.assertNotEqual((resolved["status"], resolved["team"]),
                                    ("out", "LAL"))
            with self.subTest(order=label, identity=True):
                teams = {"12345": "DEN"}
                text = layout(*lines)
                _, reports = sources.parse_report(
                    text, NAMES, GAMES, player_teams=teams)
                row = reports[("g1", "12345")]
                self.assertEqual(row["status"], "Available")
                self.assertEqual(row["team"], "DEN")
                edition = sources.parse_report_edition(
                    text, NAMES, GAMES,
                    observed_at="2026-12-10T19:30:00+00:00",
                    observed_at_source="test", player_teams=teams)
                self.assertEqual(
                    [(r["status"], r["team"])
                     for r in edition["matchedReports"]],
                    [("Available", "DEN")])
                self.assertEqual(
                    edition["listingConflicts"][0]["resolution"],
                    "resolved_by_team_identity")
                db = self.open_db()
                self.ingest(db, edition)
                resolved = history.status_as_of(
                    db, "2026-12-10T20:00:00+00:00")[
                        "statusIndex"]["g1|12345"]
                self.assertEqual(resolved["status"], "available")
                self.assertEqual(resolved["team"], "DEN")
                self.assertFalse(resolved["ambiguous"])

    def test_same_team_conflict_is_ambiguous_in_both_orders(self):
        out = row_line("Denver Nuggets", "Player, Test", "Out")
        available = row_line("Denver Nuggets", "Player, Test", "Available")
        outcomes = []
        for label, lines in (("out_first", [out, available]),
                             ("avail_first", [available, out])):
            text = layout(*lines)
            teams = {"12345": "DEN"}
            _, reports = sources.parse_report(
                text, NAMES, GAMES, player_teams=teams)
            row = reports[("g1", "12345")]
            self.assertIsNone(row["status"])
            self.assertTrue(row["ambiguous"])
            edition = sources.parse_report_edition(
                text, NAMES, GAMES,
                observed_at="2026-12-10T19:30:00+00:00",
                observed_at_source="test", player_teams=teams)
            self.assertEqual(
                sorted(r["status"] for r in edition["matchedReports"]),
                ["Available", "Out"])
            self.assertEqual(
                edition["listingConflicts"][0]["resolution"], "ambiguous")
            db = self.open_db()
            result = self.ingest(db, edition)
            snap = history.status_as_of(db, "2026-12-10T20:00:00+00:00")
            resolved = snap["statusIndex"]["g1|12345"]
            self.assertIsNone(resolved["status"])
            self.assertTrue(resolved["ambiguous"])
            self.assertEqual(resolved["team"], "DEN")
            self.assertEqual(snap["provenance"]["ambiguousStatusRows"], 1)
            self.assertEqual(
                {c["status"] for c in resolved["ambiguousStatuses"]},
                {"available", "out"})
            # Historical report rows keep both ambiguous candidates rather
            # than choosing or discarding one.
            rows = history.report_rows_as_of(
                db, "2026-12-10T20:00:00+00:00")
            self.assertEqual(
                sorted((item["status"], item["ambiguous"], item["cleared"])
                       for item in rows),
                [("Available", True, False), ("Out", True, False)])
            forecast = model.forecast(
                {"id": "12345", "team": "DEN", "nbaTeamId": "DEN"},
                GAMES[0], [], {"pts": 1.0}, row, n=8, seed=1)
            self.assertNotEqual(forecast["forecastBasis"],
                                "official_status_zero")
            self.assertEqual(forecast["availability"]["status"], "unknown")
            self.assertTrue(forecast["availability"]["ambiguous"])
            outcomes.append((result["editionId"], resolved["status"],
                             sorted(c["status"] for c in
                                    resolved["ambiguousStatuses"])))
        self.assertEqual(outcomes[0], outcomes[1])

    def test_exact_duplicate_and_valid_clear_controls(self):
        row = row_line("Denver Nuggets", "Player, Test", "Out")
        text = layout(row, row)
        _, reports = sources.parse_report(text, NAMES, GAMES)
        self.assertEqual(reports[("g1", "12345")]["status"], "Out")
        self.assertFalse(reports[("g1", "12345")].get("ambiguous"))
        edition = sources.parse_report_edition(
            text, NAMES, GAMES, observed_at="2026-12-10T19:30:00+00:00",
            observed_at_source="test")
        self.assertEqual(len(edition["matchedReports"]), 1)
        self.assertEqual(edition["listingConflicts"], [])
        single = sources.parse_report_edition(
            layout(row), NAMES, GAMES,
            observed_at="2026-12-10T19:30:00+00:00", observed_at_source="test")
        self.assertEqual(edition["matchedReports"], single["matchedReports"])
        db = self.open_db()
        first = self.ingest(db, edition)
        repeat = self.ingest(db, edition)
        self.assertEqual(first["editionId"], repeat["editionId"])
        self.assertEqual(repeat["disposition"], "duplicate")
        self.assertEqual(history._count(db, "injury_report_editions"), 1)
        resolved = history.status_as_of(
            db, "2026-12-10T20:00:00+00:00")["statusIndex"]["g1|12345"]
        self.assertEqual(resolved["status"], "out")
        self.assertFalse(resolved["ambiguous"])
        # Genuine later confirmed no-injury submission clears the listing.
        clear_layout = layout(
            row_line("Denver Nuggets", "No injuries to report.", "",
                     date="12/11/2026"),
            title="12/10/26 04:00 PM")
        # Construct the no-injury line in the parser's recognised layout.
        clear_layout = layout(
            "12/11/2026   07:00 (ET)   LAL@DEN   Denver Nuggets         "
            "No injuries to report.",
            "12/11/2026   07:00 (ET)   LAL@DEN   Los Angeles Lakers      "
            "No injuries to report.",
            title="12/10/26 04:00 PM")
        issued, reports = sources.parse_report(clear_layout, NAMES, GAMES)
        self.assertEqual(reports, {})
        edition2 = sources.parse_report_edition(
            clear_layout, NAMES, GAMES,
            observed_at="2026-12-10T22:00:00+00:00",
            observed_at_source="test")
        self.assertEqual(
            set(tuple(p) for p in edition2["submittedPairs"]),
            {("g1", "DEN"), ("g1", "LAL")})
        self.ingest(db, edition2)
        resolved = history.status_as_of(
            db, "2026-12-10T22:30:00+00:00")["statusIndex"]["g1|12345"]
        self.assertTrue(resolved["cleared"])
        self.assertEqual(resolved["status"], "not_listed")
        self.assertEqual(history._count(db, "injury_report_clears"), 1)

    def test_submission_conflicts_no_injuries_not_yet_and_listing_preserved(self):
        no_injuries = (
            "12/11/2026   07:00 (ET)   LAL@DEN   Denver Nuggets         "
            "No injuries to report.")
        not_yet = (
            "12/11/2026   07:00 (ET)   LAL@DEN   Denver Nuggets         "
            "Not Yet Submitted")
        explicit = row_line("Denver Nuggets", "Player, Other", "Out", "Knee")
        names = {"12345": "Test Player", "22222": "Other Player"}
        for label, lines in (("noinj_first", [no_injuries, not_yet]),
                             ("notyet_first", [not_yet, no_injuries])):
            text = layout(*lines)
            _, reports, submitted = sources.parse_report(
                text, names, GAMES, include_coverage=True)
            self.assertNotIn(("g1", "DEN"), submitted)
            edition = sources.parse_report_edition(
                text, names, GAMES,
                observed_at="2026-12-10T19:30:00+00:00",
                observed_at_source="test")
            slot = {s["team"]: s for s in edition["games"][0]["slots"]}["DEN"]
            self.assertEqual(slot["status"], "conflict")
            self.assertEqual(
                slot["ambiguousSlotStatuses"],
                ["not_yet_submitted", "submitted"])
            self.assertIn("team_both_submitted_and_not_yet",
                          {a["type"] for a in edition["anomalies"]})
        for label, lines in (("noinj_first", [no_injuries, explicit]),
                             ("listing_first", [explicit, no_injuries])):
            text = layout(*lines)
            _, reports, submitted = sources.parse_report(
                text, names, GAMES, include_coverage=True)
            self.assertNotIn(("g1", "DEN"), submitted)
            self.assertEqual(reports[("g1", "22222")]["status"], "Out")
            self.assertEqual(reports[("g1", "22222")]["team"], "DEN")
            edition = sources.parse_report_edition(
                text, names, GAMES,
                observed_at="2026-12-10T19:30:00+00:00",
                observed_at_source="test")
            slot = {s["team"]: s for s in edition["games"][0]["slots"]}["DEN"]
            self.assertEqual(slot["status"], "conflict")
            self.assertEqual(
                slot["ambiguousSlotStatuses"],
                ["explicit_listing", "no_injuries_declaration"])
            self.assertEqual(
                [r["status"] for r in edition["matchedReports"]], ["Out"])
            self.assertIn("team_no_injuries_and_explicit_listing",
                          {a["type"] for a in edition["anomalies"]})

    def test_direct_ingest_duplicate_matched_reports_canonical_hash(self):
        for label, statuses in (
                ("out_first", [("g1", "12345", "Out", "DEN"),
                               ("g1", "12345", "Available", "DEN")]),
                ("available_first", [("g1", "12345", "Available", "DEN"),
                                     ("g1", "12345", "Out", "DEN")])):
            edition = make_edition(
                "2026-12-10T19:00:00+00:00", statuses)
            identity = history.edition_identity(
                edition, observed_at="2026-12-10T19:05:00+00:00")
            db = self.open_db()
            result = self.ingest(db, edition)
            self.assertEqual(result["editionId"], identity["editionId"])
            resolved = history.status_as_of(
                db, "2026-12-10T20:00:00+00:00")["statusIndex"]["g1|12345"]
            self.assertIsNone(resolved["status"])
            self.assertTrue(resolved["ambiguous"])
            self.assertEqual(
                {c["status"] for c in resolved["ambiguousStatuses"]},
                {"available", "out"})
            if label == "out_first":
                reference_id = identity["editionId"]
                reference_db = db
            else:
                self.assertEqual(identity["editionId"], reference_id)
        # Exact repeated row collapses to the single-row content identity.
        single = make_edition(
            "2026-12-10T19:00:00+00:00",
            [("g1", "12345", "Out", "DEN")])
        repeated = make_edition(
            "2026-12-10T19:00:00+00:00",
            [("g1", "12345", "Out", "DEN"),
             ("g1", "12345", "Out", "DEN")])
        single_id = history.edition_identity(
            single, observed_at="2026-12-10T19:05:00+00:00")["editionId"]
        repeat_id = history.edition_identity(
            repeated, observed_at="2026-12-10T19:05:00+00:00")["editionId"]
        self.assertEqual(single_id, repeat_id)
        # Team identity resolves cross-team direct conflicts only when
        # supplied; same-team conflicts stay ambiguous.
        cross = [("g1", "12345", "Out", "LAL"),
                 ("g1", "12345", "Available", "DEN")]
        edition = make_edition("2026-12-10T19:00:00+00:00", cross)
        resolved_identity = history.edition_identity(
            edition, observed_at="2026-12-10T19:05:00+00:00",
            player_teams={"12345": "DEN"})
        db = self.open_db()
        self.ingest(db, edition, player_teams={"12345": "DEN"})
        resolved = history.status_as_of(
            db, "2026-12-10T20:00:00+00:00")["statusIndex"]["g1|12345"]
        self.assertEqual(resolved["status"], "available")
        self.assertEqual(resolved["team"], "DEN")
        self.assertFalse(resolved["ambiguous"])
        self.assertEqual(resolved["editionId"],
                         resolved_identity["editionId"])

    def test_direct_ingest_conflicting_slots_single_and_duplicate_games(self):
        meta = GAMES[0]
        pub = "2026-12-10T19:00:00+00:00"

        def edition_with_games(games, statuses=()):
            payload = make_edition(pub, statuses)
            payload["games"] = games
            return payload

        single_game = {
            "gameId": "g1", "date": "2026-12-11",
            "matchup": "LAL@DEN", "home": "DEN", "away": "LAL",
            "tipoff": "2026-12-11T00:30:00Z",
            "slots": [_slot("DEN", "LAL", "submitted"),
                      _slot("DEN", "LAL", "not_yet_submitted"),
                      _slot("LAL", "DEN", "submitted")],
        }
        duplicate_games = [
            {**single_game, "slots": [_slot("DEN", "LAL", "submitted"),
                                      _slot("LAL", "DEN", "submitted")]},
            {**single_game, "slots": [_slot("DEN", "LAL",
                                            "not_yet_submitted")]},
        ]
        shapes = [
            edition_with_games([single_game]),
            edition_with_games([{
                **single_game,
                "slots": list(reversed(single_game["slots"])),
            }]),
            edition_with_games(duplicate_games),
            edition_with_games(list(reversed(duplicate_games))),
        ]
        identities = {
            history.edition_identity(
                shape, observed_at="2026-12-10T19:05:00+00:00")["editionId"]
            for shape in shapes}
        self.assertEqual(len(identities), 1)
        team_outcomes = []
        for shape in shapes:
            db = self.open_db()
            self.ingest(db, make_edition(
                "2026-12-10T18:00:00+00:00",
                [("g1", "12345", "Out", "DEN")]))
            before = history.status_as_of(
                db, "2026-12-10T18:30:00+00:00")["statusIndex"]["g1|12345"]
            self.assertEqual(before["status"], "out")
            self.ingest(db, shape)
            snap = history.status_as_of(db, "2026-12-10T19:30:00+00:00")
            slot = snap["teamSubmissions"]["g1|DEN"]
            self.assertEqual(slot["status"], "conflict")
            self.assertTrue(slot["ambiguous"])
            self.assertFalse(slot["clearingEligible"])
            self.assertEqual(slot["ambiguousSlotStatuses"],
                             ["not_yet_submitted", "submitted"])
            after = snap["statusIndex"]["g1|12345"]
            self.assertEqual(after["status"], "out")
            self.assertFalse(after["cleared"])
            self.assertEqual(history._count(db, "injury_report_clears"), 0)
            team_outcomes.append((slot["status"], slot["ambiguousSlotStatuses"],
                                  after["status"]))
        self.assertEqual(len(set(map(str, team_outcomes))), 1)
        # Exact duplicate slots/games are idempotent and match a single row.
        duplicate_identical = [
            {**single_game, "slots": [_slot("LAL", "DEN", "submitted"),
                                      _slot("DEN", "LAL", "submitted")]},
            {**single_game, "slots": [_slot("DEN", "LAL", "submitted"),
                                      _slot("LAL", "DEN", "submitted")]},
        ]
        single_clean = edition_with_games([{
            **single_game, "slots": [_slot("LAL", "DEN", "submitted"),
                                     _slot("DEN", "LAL", "submitted")],
        }])
        self.assertEqual(
            history.edition_identity(
                edition_with_games(duplicate_identical),
                observed_at="2026-12-10T19:05:00+00:00")["editionId"],
            history.edition_identity(
                single_clean,
                observed_at="2026-12-10T19:05:00+00:00")["editionId"])
        db = self.open_db()
        first = self.ingest(db, edition_with_games(duplicate_identical))
        second = self.ingest(db, edition_with_games(duplicate_identical))
        self.assertEqual(first["status"], "created")
        self.assertEqual(second["status"], "duplicate")
        slot = history.team_submission_as_of(
            db, "g1", "DEN", "2026-12-10T19:30:00+00:00")
        self.assertEqual(slot["status"], "submitted")
        self.assertTrue(slot["clearingEligible"])
        self.assertFalse(slot["ambiguous"])

    def test_direct_ingest_clearance_blocked_by_typo_and_ambiguous_candidates(self):
        db = self.open_db()
        prior = make_edition(
            "2026-12-10T18:00:00+00:00",
            [("g1", "12345", "Out", "DEN")])
        self.ingest(db, prior)
        before = history.status_as_of(
            db, "2026-12-10T18:30:00+00:00")["statusIndex"]["g1|12345"]
        self.assertEqual(before["status"], "out")
        typo = make_edition(
            "2026-12-10T19:00:00+00:00", [],
            unmatched=[{
                "gameId": "g1", "team": "DEN", "rawPlayer": "Player, Tst",
                "status": "Out", "detail": "Ankle",
                "matchStatus": "unmatched"}])
        self.ingest(db, typo)
        after = history.status_as_of(
            db, "2026-12-10T19:30:00+00:00")["statusIndex"]["g1|12345"]
        self.assertEqual(after["status"], "out")
        self.assertFalse(after["cleared"])
        self.assertTrue(after["clearanceBlocked"])
        self.assertTrue(after["unresolvedContinuingListings"])
        self.assertEqual(history._count(db, "injury_report_clears"), 0)
        rows = history.report_rows_as_of(
            db, "2026-12-10T19:30:00+00:00")
        self.assertFalse(any(row.get("cleared") for row in rows))

        # Identical raw name now ambiguous across two directory players keeps
        # candidate IDs and never clears either plausible continuation.
        text = layout(row_line("Denver Nuggets", "Player, Test", "Out"))
        edition = sources.parse_report_edition(
            text, {"12345": "Test Player", "99999": "Test Player"}, GAMES,
            observed_at="2026-12-10T19:30:00+00:00",
            observed_at_source="test")
        self.assertEqual(
            edition["unmatchedStatusRows"][0]["matchStatus"], "ambiguous")
        self.assertEqual(
            sorted(edition["unmatchedStatusRows"][0]["matchedPlayerIds"]),
            ["12345", "99999"])
        db2 = self.open_db()
        self.ingest(db2, prior)
        self.ingest(db2, edition)
        statuses = history.status_as_of(
            db2, "2026-12-10T20:00:00+00:00")
        after2 = statuses["statusIndex"]["g1|12345"]
        self.assertEqual(after2["status"], "out")
        self.assertFalse(after2["cleared"])
        self.assertTrue(after2["clearanceBlocked"])
        self.assertNotIn("g1|99999", statuses["statusIndex"])
        unresolved = after2["unresolvedContinuingListings"]
        self.assertEqual(sorted(unresolved[0]["matchedPlayerIds"]),
                         ["12345", "99999"])
        self.assertEqual(history._count(db2, "injury_report_clears"), 0)

    def test_unrelated_unmatched_does_not_block_valid_clear(self):
        db = self.open_db()
        prior = make_edition(
            "2026-12-10T18:00:00+00:00",
            [("g1", "22222", "Out", "DEN", "Ankle")])
        self.ingest(db, prior)
        later = make_edition(
            "2026-12-10T19:00:00+00:00",
            [("g1", "12345", "Out", "DEN", "Knee")],
            unmatched=[{
                "gameId": "g1", "team": "DEN",
                "rawPlayer": "Stranger, Someone", "status": "Out",
                "detail": "Wrist", "matchStatus": "unmatched"}])
        # The explicit listing row uses a distinct rawPlayer for p1.
        later["matchedReports"][0]["rawPlayer"] = "Player, Test"
        self.ingest(db, later)
        statuses = history.status_as_of(
            db, "2026-12-10T19:30:00+00:00")["statusIndex"]
        self.assertEqual(statuses["g1|12345"]["status"], "out")
        self.assertFalse(statuses["g1|12345"]["cleared"])
        self.assertTrue(statuses["g1|22222"]["cleared"])
        self.assertEqual(statuses["g1|22222"]["status"], "not_listed")
        self.assertEqual(history._count(db, "injury_report_clears"), 1)


class _RefreshFixtureMixin:
    @staticmethod
    def _make_row(day, game, player, team, opponent):
        return {
            "game": game, "date": day, "player": player, "team": team,
            "opponent": opponent, "min": 30.0, "starter": True,
            "status": "played", "fga": 16, "fgm": 7, "fg3a": 5,
            "fg3m": 2, "fta": 4, "ftm": 3, "oreb": 1, "dreb": 5, "ast": 4,
            "stl": 1, "blk": 0, "tov": 2, "pf": 2, "tf": 0, "ff": 0, "pts": 19,
        }

    def _seed_refresh_fixture(self, tmp):
        db = service.connect(Path(tmp) / "refresh.sqlite3")
        self.addCleanup(db.close)
        team_id, opponent_id = "1610612743", "1610612747"
        save_time = "2026-12-01T00:00:00+00:00"
        for i in range(16):
            day = (dt_mod.date(2026, 11, 1) +
                   dt_mod.timedelta(days=i * 2)).isoformat()
            game = f"h{i}"
            service._save_appearances(
                db, [self._make_row(day, game, "12345", team_id,
                                    opponent_id)], save_time)
            team_rows = []
            for team, opponent, off in ((team_id, opponent_id, 114.0),
                                        (opponent_id, team_id, 112.0)):
                team_rows.append({
                    "game": game, "date": day, "team": team,
                    "opponent": opponent, "pace": 100.0, "off_rating": off,
                    "def_rating": 108.0, "opp_tov_per100": 14.0,
                    "opp_misses_per100": 45.0, "opp_fta_per100": 20.0,
                })
            service._save_team_games(db, team_rows, save_time)
        nba_schedule = {
            "leagueSchedule": {
                "seasonYear": "2026-27",
                "gameDates": [
                    {"gameDate": "2026-12-05", "games": [{
                        "gameId": "0022600901",
                        "gameDateEst": "2026-12-05T00:00:00",
                        "gameDateTimeUTC": "2026-12-05T00:30:00Z",
                        "gameStatus": 3, "weekNumber": 8,
                        "homeTeam": {"teamId": int(team_id),
                                     "teamTricode": "DEN",
                                     "teamCity": "Denver",
                                     "teamName": "Nuggets"},
                        "awayTeam": {"teamId": int(opponent_id),
                                     "teamTricode": "LAL",
                                     "teamCity": "Los Angeles",
                                     "teamName": "Lakers"},
                    }]},
                    {"gameDate": "2026-12-11", "games": [{
                        "gameId": "0022600902",
                        "gameDateEst": "2026-12-11T00:00:00",
                        "gameDateTimeUTC": "2026-12-11T00:30:00Z",
                        "gameStatus": 1, "weekNumber": 8,
                        "homeTeam": {"teamId": int(team_id),
                                     "teamTricode": "DEN",
                                     "teamCity": "Denver",
                                     "teamName": "Nuggets"},
                        "awayTeam": {"teamId": int(opponent_id),
                                     "teamTricode": "LAL",
                                     "teamCity": "Los Angeles",
                                     "teamName": "Lakers"},
                    }]},
                ],
            },
        }
        service._put(db, "schedule",
                     [nba_schedule, "2026-12-10T17:00:00+00:00"])
        db.commit()
        fixture = {
            "settings": {
                "season": "2026", "name": "Frozen League",
                "scoring_settings": {
                    "pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0,
                    "blk": 2.0, "to": -1.0, "fg3m": 0.5, "oreb": 0.2,
                    "dreb": 0.8}},
            "rosters": [{"roster_id": "7", "owner_id": "owner1",
                         "players": ["sleeper1"], "starters": ["sleeper1"]}],
            "directory": {"sleeper1": {"full_name": "Test Player",
                                       "team": "DEN", "active": True}},
            "people": {"12345": {"id": "12345", "name": "Test Player",
                                 "team": "DEN"}},
            "bySleeper": {"sleeper1": "12345"},
            "coverage": "2026-12-01",
        }
        return db, fixture

    def _refresh(self, db, fixture, now_text, *, layout_text, names=None,
                 persist_failure=False):
        names = names or {"12345": "Test Player"}
        fitted = {
            "through": fixture["coverage"], "modelVersion": service.VERSION,
            "matchupEnabled": False, "historicalWeight": 0.0, "cdf": None,
            "countStats": [], "boxScoreCountStats": [],
        }
        completed = mock.Mock(stdout=layout_text.encode("utf-8"))
        patches = [
            mock.patch.object(
                sources, "league_inputs",
                return_value=(fixture["settings"], fixture["rosters"],
                              fixture["directory"], "owner1")),
            mock.patch.object(sources, "player_directory",
                              return_value=names),
            mock.patch.object(sources, "build_identity",
                              return_value=(fixture["people"],
                                            fixture["bySleeper"])),
            mock.patch.object(calibration, "fit_release",
                              mock.Mock(return_value=fitted)),
            mock.patch.object(sources.subprocess, "run",
                              return_value=completed),
        ]
        if persist_failure:
            patches.append(mock.patch.object(
                history, "ingest_edition",
                side_effect=RuntimeError("fixture persistence failure")))
        pdf_path = Path(db.execute("PRAGMA database_list").fetchone()[2]).parent / "fake.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake report bytes")
        for patch in patches:
            patch.start()
        try:
            return service._refresh(
                db, "L", "tester", offline=True, archive_dir=None,
                pdf=str(pdf_path), roster="7", now=service.ts(now_text),
                retention_days=None)
        finally:
            for patch in reversed(patches):
                patch.stop()

    def _forecast_for(self, db, issued, player_id="12345"):
        row = db.execute(
            "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
            "AND issued=?", (issued,)).fetchone()
        self.assertIsNotNone(row)
        snapshot = service.unpack(row[0])
        forecasts = snapshot["forecasts"].get(player_id) or []
        self.assertTrue(forecasts)
        return forecasts[0], snapshot


class ServiceMergeAndRefreshTest(unittest.TestCase, _RefreshFixtureMixin):
    def test_latest_reports_equal_instant_orders_idempotence_and_precedence(self):
        key = ("g1", "12345")
        archive = {key: {
            "status": "Out", "team": "DEN", "detail": "Ankle",
            "statusSource": "NBA_INJURY_REPORT_ARCHIVE",
            "statusPublishedAt": "2026-12-10T19:00:00+00:00"}}
        live = {key: {
            "status": "Available", "team": "DEN", "detail": "Ankle",
            "statusSource": "NBA_INJURY_REPORT",
            "statusPublishedAt": "2026-12-10T14:00:00-05:00"}}
        first = service._latest_reports(archive, live)
        second = service._latest_reports(live, archive)
        self.assertEqual(first, second)
        merged = first[key]
        self.assertIsNone(merged["status"])
        self.assertTrue(merged["ambiguous"])
        self.assertTrue(merged["sameTimeConflict"])
        self.assertEqual(
            merged["statusSource"],
            "AMBIGUOUS_SAME_TIME_CONFLICTING_EDITIONS")
        self.assertEqual(
            {item["status"] for item in merged["ambiguousStatuses"]},
            {"available", "out"})
        self.assertEqual(merged["statusPublishedAt"],
                         "2026-12-10T19:00:00+00:00")
        for remerged in (
                service._latest_reports(first, live),
                service._latest_reports(first, archive),
                service._latest_reports(first, first),
                service._latest_reports(archive, first),
                service._latest_reports(second, archive),
                service._latest_reports(second, live)):
            self.assertIsNone(remerged[key]["status"])
            self.assertTrue(remerged[key]["ambiguous"])
            self.assertEqual(
                {item["status"]
                 for item in remerged[key]["ambiguousStatuses"]},
                {"available", "out"})
        self.assertEqual(archive[key]["status"], "Out")
        self.assertEqual(live[key]["status"], "Available")
        # Equivalent duplicates at the same instant collapse and prefer the
        # live official source provenance regardless of argument order.
        archive_out = {key: {
            "status": "Out", "team": "DEN", "detail": "Ankle",
            "statusSource": "NBA_INJURY_REPORT_ARCHIVE",
            "statusPublishedAt": "2026-12-10T19:00:00+00:00"}}
        live_out = {key: {
            "status": "Out", "team": "DEN", "detail": "Ankle",
            "statusSource": "NBA_INJURY_REPORT",
            "statusPublishedAt": "2026-12-10T14:00:00-05:00"}}
        for merged_map in (
                service._latest_reports(archive_out, live_out),
                service._latest_reports(live_out, archive_out)):
            row = merged_map[key]
            self.assertEqual(row["status"], "Out")
            self.assertEqual(row["statusSource"], "NBA_INJURY_REPORT")
            self.assertFalse(row.get("ambiguous", False))
        # Legacy cached rows lack official authority at an equal instant.
        legacy_out = {key: {
            "status": "Out", "team": "DEN",
            "statusPublishedAt": "2026-12-10T19:00:00+00:00"}}
        live_available = {key: {
            "status": "Available", "team": "DEN",
            "statusSource": "NBA_INJURY_REPORT",
            "statusPublishedAt": "2026-12-10T19:00:00+00:00"}}
        for merged_map in (
                service._latest_reports(legacy_out, live_available),
                service._latest_reports(live_available, legacy_out)):
            self.assertEqual(merged_map[key]["status"], "Available")
            self.assertEqual(merged_map[key]["statusSource"],
                             "NBA_INJURY_REPORT")
        # Invalid cached timestamp never raises and cannot beat valid evidence.
        malformed = {key: {
            "status": "Out", "team": "DEN",
            "statusPublishedAt": "garbled"}}
        for merged_map in (
                service._latest_reports(malformed, live_available),
                service._latest_reports(live_available, malformed)):
            self.assertEqual(merged_map[key]["status"], "Available")
        # Strictly later report wins in either order.
        later = {key: {
            "status": "Questionable", "team": "DEN",
            "statusSource": "NBA_INJURY_REPORT",
            "statusPublishedAt": "2026-12-10T19:05:00+00:00"}}
        for merged_map in (
                service._latest_reports(live_out, later),
                service._latest_reports(later, live_out)):
            self.assertEqual(merged_map[key]["status"], "Questionable")

    def test_refresh_pdf_cross_team_and_same_team_ordering_parity(self):
        lal_out = row_line("Los Angeles Lakers", "Player, Test", "Out")
        den_avail = row_line("Denver Nuggets", "Player, Test", "Available")
        results = []
        for title, lines in (
                ("cross_lal_first", [lal_out, den_avail]),
                ("cross_den_first", [den_avail, lal_out])):
            with TemporaryDirectory(prefix="d34b-refresh-cross-") as tmp:
                db, fixture = self._seed_refresh_fixture(tmp)
                now = "2026-12-10T18:00:00+00:00"
                response = self._refresh(
                    db, fixture, now,
                    layout_text=layout(
                        *lines, title="12/10/26 01:00 PM"))
                forecast, _ = self._forecast_for(db, now)
                latest = {(g, p): i for g, p, i in
                          history._get_input_value(db, "future_injuries")}
                resolved = history.status_as_of(db, now)[
                    "statusIndex"].get("0022600902|12345")
                self.assertEqual(forecast["forecastBasis"],
                                 "assumes_playing")
                self.assertEqual(forecast["availability"]["status"],
                                 "Available")
                self.assertEqual(forecast["availability"]["team"], "DEN")
                self.assertEqual(forecast["availability"]["statusSource"],
                                 "NBA_INJURY_REPORT")
                self.assertEqual(
                    latest[("0022600902", "12345")]["status"], "Available")
                self.assertEqual(resolved["status"], "available")
                self.assertEqual(resolved["team"], "DEN")
                self.assertNotIn("LAL", {resolved.get("team")})
                results.append((forecast["availability"]["status"],
                                forecast["availability"]["team"],
                                forecast["forecastBasis"],
                                latest[("0022600902", "12345")]["status"],
                                resolved["status"], resolved["team"]))
        self.assertEqual(results[0], results[1])
        same_results = []
        den_out = row_line("Denver Nuggets", "Player, Test", "Out")
        for title, lines in (
                ("same_out_first", [den_out, den_avail]),
                ("same_avail_first", [den_avail, den_out])):
            with TemporaryDirectory(prefix="d34b-refresh-same-") as tmp:
                db, fixture = self._seed_refresh_fixture(tmp)
                now = "2026-12-10T18:00:00+00:00"
                self._refresh(
                    db, fixture, now,
                    layout_text=layout(
                        *lines, title="12/10/26 01:00 PM"))
                forecast, _ = self._forecast_for(db, now)
                latest = {(g, p): i for g, p, i in
                          history._get_input_value(db, "future_injuries")}
                resolved = history.status_as_of(db, now)[
                    "statusIndex"]["0022600902|12345"]
                self.assertEqual(forecast["forecastBasis"],
                                 "assumes_playing")
                self.assertEqual(forecast["availability"]["status"],
                                 "unknown")
                self.assertTrue(forecast["availability"]["ambiguous"])
                self.assertIsNone(latest[("0022600902", "12345")]["status"])
                self.assertTrue(latest[("0022600902", "12345")]["ambiguous"])
                self.assertIsNone(resolved["status"])
                self.assertTrue(resolved["ambiguous"])
                self.assertEqual(
                    {item["status"] for item in resolved["ambiguousStatuses"]},
                    {"available", "out"})
                same_results.append((forecast["forecastBasis"],
                                     forecast["availability"]["status"],
                                     resolved["status"],
                                     resolved["ambiguous"]))
        self.assertEqual(same_results[0], same_results[1])
        # Valid Out control still yields the existing zero forecast.
        with TemporaryDirectory(prefix="d34b-refresh-out-") as tmp:
            db, fixture = self._seed_refresh_fixture(tmp)
            now = "2026-12-10T18:00:00+00:00"
            self._refresh(
                db, fixture, now,
                layout_text=layout(
                    den_out, title="12/10/26 01:00 PM"))
            forecast, _ = self._forecast_for(db, now)
            self.assertEqual(forecast["forecastBasis"],
                             "official_status_zero")
            self.assertEqual(forecast["availability"]["status"], "Out")

    def test_refresh_live_only_pdf_conflict_parity_matches_durable(self):
        lal_out = row_line("Los Angeles Lakers", "Player, Test", "Out")
        den_avail = row_line("Denver Nuggets", "Player, Test", "Available")
        den_out = row_line("Denver Nuggets", "Player, Test", "Out")
        cases = (
            ("cross", [lal_out, den_avail]),
            ("cross_reversed", [den_avail, lal_out]),
            ("same", [den_out, den_avail]),
            ("same_reversed", [den_avail, den_out]),
        )
        outcomes = {}
        for mode, persist_failure in (("durable", False), ("live_only", True)):
            for name, lines in cases:
                with TemporaryDirectory(prefix="d34b-refresh-liveonly-") as tmp:
                    db, fixture = self._seed_refresh_fixture(tmp)
                    now = "2026-12-10T18:00:00+00:00"
                    self._refresh(
                        db, fixture, now,
                        layout_text=layout(
                            *lines, title="12/10/26 01:00 PM"),
                        persist_failure=persist_failure)
                    forecast, _ = self._forecast_for(db, now)
                    latest = {(g, p): i for g, p, i in
                              history._get_input_value(db, "future_injuries")}
                    row = latest[("0022600902", "12345")]
                    self.assertEqual(
                        history._count(db, "injury_report_editions"),
                        0 if persist_failure else 1)
                    if persist_failure:
                        self.assertIsNone(history.status_as_of(db, now)[
                            "statusIndex"].get("0022600902|12345"))
                    outcomes[(mode, name)] = (
                        forecast["forecastBasis"],
                        forecast["availability"]["status"],
                        forecast["availability"].get("team"),
                        bool(forecast["availability"].get("ambiguous")),
                        row["status"], bool(row.get("ambiguous")))
        for mode in ("durable", "live_only"):
            self.assertEqual(outcomes[(mode, "cross")],
                             outcomes[(mode, "cross_reversed")])
            self.assertEqual(outcomes[(mode, "same")],
                             outcomes[(mode, "same_reversed")])
        for name in ("cross", "cross_reversed", "same", "same_reversed"):
            self.assertEqual(outcomes[("durable", name)],
                             outcomes[("live_only", name)])
        self.assertEqual(outcomes[("durable", "cross")][:3],
                         ("assumes_playing", "Available", "DEN"))
        self.assertEqual(outcomes[("durable", "same")][:4],
                         ("assumes_playing", "unknown", "DEN", True))

    def test_refresh_contradictory_submission_no_clear_durable_and_live_only(self):
        initial_out = row_line("Denver Nuggets", "Player, Test", "Out")
        no_injuries = (
            "12/11/2026   07:00 (ET)   LAL@DEN   Denver Nuggets         "
            "No injuries to report.")
        not_yet = (
            "12/11/2026   07:00 (ET)   LAL@DEN   Denver Nuggets         "
            "Not Yet Submitted")
        for label, lines in (("noinj_first", [no_injuries, not_yet]),
                             ("notyet_first", [not_yet, no_injuries])):
            for persist_failure in (False, True):
                with self.subTest(order=label, failure=persist_failure), \
                        TemporaryDirectory(prefix="d34b-refresh-sub-") as tmp:
                    db, fixture = self._seed_refresh_fixture(tmp)
                    self._refresh(
                        db, fixture, "2026-12-10T18:00:00+00:00",
                        layout_text=layout(
                            initial_out, title="12/10/26 01:00 PM"))
                    now = "2026-12-10T22:00:00+00:00"
                    self._refresh(
                        db, fixture, now,
                        layout_text=layout(
                            *lines, title="12/10/26 04:00 PM"),
                        persist_failure=persist_failure)
                    latest = {(g, p): i for g, p, i in
                              history._get_input_value(db, "future_injuries")}
                    row = latest[("0022600902", "12345")]
                    self.assertEqual(row["status"], "Out")
                    self.assertNotEqual(row["status"], "not_listed")
                    forecast, _ = self._forecast_for(db, now)
                    self.assertEqual(forecast["forecastBasis"],
                                     "official_status_zero")
                    self.assertEqual(history._count(
                        db, "injury_report_clears"), 0)
                    resolved = history.status_as_of(db, now)[
                        "statusIndex"].get("0022600902|12345")
                    self.assertEqual(resolved["status"], "out")
                    self.assertFalse(resolved["cleared"])

    def test_refresh_no_injuries_plus_listing_preserves_explicit_row(self):
        initial_out = row_line("Denver Nuggets", "Player, Test", "Out")
        no_injuries = (
            "12/11/2026   07:00 (ET)   LAL@DEN   Denver Nuggets         "
            "No injuries to report.")
        explicit = row_line("Denver Nuggets", "Player, Other", "Out", "Knee")
        names = {"12345": "Test Player", "22222": "Other Player"}
        for label, lines in (("noinj_first", [no_injuries, explicit]),
                             ("listing_first", [explicit, no_injuries])):
            for persist_failure in (False, True):
                with self.subTest(order=label, failure=persist_failure), \
                        TemporaryDirectory(prefix="d34b-refresh-list-") as tmp:
                    db, fixture = self._seed_refresh_fixture(tmp)
                    self._refresh(
                        db, fixture, "2026-12-10T18:00:00+00:00",
                        layout_text=layout(
                            initial_out, title="12/10/26 01:00 PM"))
                    now = "2026-12-10T22:00:00+00:00"
                    response = self._refresh(
                        db, fixture, now,
                        layout_text=layout(
                            *lines, title="12/10/26 04:00 PM"),
                        names=names, persist_failure=persist_failure)
                    latest = {(g, p): i for g, p, i in
                              history._get_input_value(db, "future_injuries")}
                    self.assertEqual(
                        latest[("0022600902", "12345")]["status"], "Out")
                    self.assertEqual(
                        latest[("0022600902", "22222")]["status"], "Out")
                    self.assertIn(
                        ("0022600902", "22222"), latest)
                    self.assertEqual(history._count(
                        db, "injury_report_clears"), 0)
                    if not persist_failure:
                        edition = history._rows(
                            db, "SELECT * FROM injury_report_editions "
                                "ORDER BY published_at DESC LIMIT 1")[0]
                        content = history._edition_row_to_content(edition)
                        self.assertEqual(
                            [item["rawStatus"]
                             for item in content["statuses"]], ["Out"])
                        self.assertEqual(
                            content["statuses"][0]["playerId"], "22222")
                    resolved = history.status_as_of(db, now)[
                        "statusIndex"].get("0022600902|12345")
                    self.assertEqual(resolved["status"], "out")
                    self.assertFalse(resolved["cleared"])

    def test_refresh_unresolved_typo_and_ambiguous_directory_no_clear(self):
        initial_out = row_line("Denver Nuggets", "Player, Test", "Out")
        typo = row_line("Denver Nuggets", "Player, Tst", "Out", "Ankle")
        for persist_failure in (False, True):
            with self.subTest(typo=True, failure=persist_failure), \
                    TemporaryDirectory(prefix="d34b-refresh-typo-") as tmp:
                db, fixture = self._seed_refresh_fixture(tmp)
                self._refresh(
                    db, fixture, "2026-12-10T18:00:00+00:00",
                    layout_text=layout(
                        initial_out, title="12/10/26 01:00 PM"))
                now = "2026-12-10T22:00:00+00:00"
                self._refresh(
                    db, fixture, now,
                    layout_text=layout(
                        typo, title="12/10/26 04:00 PM"),
                    persist_failure=persist_failure)
                latest = {(g, p): i for g, p, i in
                          history._get_input_value(db, "future_injuries")}
                self.assertEqual(
                    latest[("0022600902", "12345")]["status"], "Out")
                forecast, _ = self._forecast_for(db, now)
                self.assertEqual(forecast["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(history._count(
                    db, "injury_report_clears"), 0)
                resolved = history.status_as_of(db, now)[
                    "statusIndex"]["0022600902|12345"]
                self.assertEqual(resolved["status"], "out")
                self.assertFalse(resolved["cleared"])
                if not persist_failure:
                    self.assertTrue(resolved.get("clearanceBlocked"))
        for persist_failure in (False, True):
            names = {"12345": "Test Player", "99999": "Test Player"}
            with self.subTest(ambiguous_name=True,
                              failure=persist_failure), \
                    TemporaryDirectory(prefix="d34b-refresh-ambig-") as tmp:
                db, fixture = self._seed_refresh_fixture(tmp)
                self._refresh(
                    db, fixture, "2026-12-10T18:00:00+00:00",
                    layout_text=layout(
                        initial_out, title="12/10/26 01:00 PM"))
                now = "2026-12-10T22:00:00+00:00"
                self._refresh(
                    db, fixture, now,
                    layout_text=layout(
                        initial_out, title="12/10/26 04:00 PM"),
                    names=names, persist_failure=persist_failure)
                latest = {(g, p): i for g, p, i in
                          history._get_input_value(db, "future_injuries")}
                self.assertEqual(
                    latest[("0022600902", "12345")]["status"], "Out")
                self.assertNotIn(("0022600902", "99999"), latest)
                self.assertEqual(history._count(
                    db, "injury_report_clears"), 0)
                resolved = history.status_as_of(db, now)[
                    "statusIndex"]["0022600902|12345"]
                self.assertEqual(resolved["status"], "out")
                self.assertFalse(resolved["cleared"])
                if not persist_failure:
                    self.assertTrue(resolved.get("clearanceBlocked"))
                    unresolved = (resolved.get("unresolvedContinuingListings")
                                  or [])
                    self.assertEqual(
                        unresolved[0]["matchedPlayerIds"],
                        ["12345", "99999"])


if __name__ == "__main__":
    unittest.main()
