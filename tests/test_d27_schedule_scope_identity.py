"""D27 explicit NBA schedule scope, identity and verification-mode tests.

Synthetic/temporary SQLite fixtures only: no production/baseline database
writes and no network access.  These tests reproduce the pre-fix schedule
reader defects and cover the canonical alias/normalized import validation
contract plus scorecard, schedule lookup and Lock-In refusal paths.
"""
from __future__ import annotations

import copy
import json
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from . import final_resolution, lock_in, schedule
from . import evaluation as evaluate_module
from . import scorecard as scorecard_module
from . import test_projections as tp
from .service import connect


def _game(game_id, *, date="2026-12-11", tipoff="2026-12-11T22:00:00Z",
          verified=None, week=8, home="MIA", away="CHI",
          home_team="1610612748", away_team="1610612741", **extra):
    game = {
        "gameId": game_id, "date": date, "week": week,
        "tipoff": tipoff, "scheduledTipoff": tipoff,
        "verifiedTipoff": verified,
        "home": home, "away": away,
        "homeTeamId": home_team, "awayTeamId": away_team,
    }
    game.update(extra)
    return game


class D27ScheduleScopeIdentityTest(unittest.TestCase):
    def _db(self, name="d27.db"):
        tmp = TemporaryDirectory(prefix="d27-")
        self.addCleanup(tmp.cleanup)
        db = connect(Path(tmp.name) / name)
        self.addCleanup(db.close)
        return db

    def _boundaries(self, db, *, season="2026", known_from="2026-12-01T00:00:00Z",
                    rows=None):
        rows = rows or [
            {"week": 8, "startAt": "2026-12-07T00:00:00Z",
             "endAt": "2026-12-14T00:00:00Z", "verified": True},
            {"week": 9, "startAt": "2026-12-14T00:00:00Z",
             "endAt": "2026-12-21T00:00:00Z", "verified": True},
        ]
        return schedule.import_boundaries(
            db, league="1", season=season, boundaries=rows,
            known_from=known_from, source="sleeper_matchup_calendar",
            verified=True)

    def test_explicit_season_never_resolves_foreign_season_verified_game(self):
        db = self._db("explicit-season.db")
        schedule.import_boundaries(
            db, league="1", season="2025",
            boundaries=[{"week": 8, "startAt": "2025-12-08T00:00:00Z",
                         "endAt": "2025-12-15T00:00:00Z", "verified": True}],
            known_from="2025-12-01T00:00:00Z",
            source="sleeper_matchup_calendar", verified=True)
        schedule.store_schedule_revision(
            db, {"season": "2025", "games": [
                _game("0022500801", date="2025-12-11",
                      tipoff="2025-12-11T22:00:00Z",
                      verified="2025-12-11T22:10:00Z")]},
            source="nba_official_record", known_from="2025-12-01T00:00:00Z",
            season="2025")
        saved = {"date": "2026-12-11", "week": 8,
                 "tipoff": "2026-12-11T22:00:00Z"}
        mismatch = schedule.resolve_game(
            db, "1", "0022500801", season="2026", saved=saved, actual=True)
        self.assertEqual(mismatch["season"], "2026")
        self.assertIsNone(mismatch["revisionId"])
        self.assertFalse(mismatch["identityVerified"])
        self.assertEqual(mismatch["identityStatus"], "season_scope_mismatch")
        self.assertEqual(mismatch["resolutionStatus"], "identity_unverified")
        self.assertFalse(mismatch["gradingEligible"])
        self.assertFalse(mismatch["timingVerified"])
        self.assertIsNone(mismatch["verifiedTipoff"])
        self.assertNotEqual(mismatch["resolvedTipoff"],
                            "2025-12-11T22:10:00+00:00")
        self.assertEqual(mismatch["seasonScope"], "explicit")
        self.assertFalse(mismatch["seasonMatched"])
        self.assertTrue(mismatch["seasonMismatch"])
        self.assertEqual(mismatch["availableGameSeasons"], ["2025"])
        self.assertIn("SEASON_SCOPE_MISMATCH", mismatch["coverageGaps"])
        self.assertIn("GAME_FOUND_IN_OTHER_SEASON", mismatch["coverageGaps"])
        self.assertTrue(mismatch["provenance"]["season"]["mismatch"])
        self.assertNotIn("GAME_NOT_IN_SCHEDULE_REVISION",
                         mismatch["coverageGaps"])

        control = schedule.resolve_game(
            db, "1", "0022500801", season="2025", saved=saved, actual=True)
        self.assertEqual(control["season"], "2025")
        self.assertTrue(control["identityVerified"])
        self.assertTrue(control["timingVerified"])
        self.assertEqual(control["verifiedTipoff"],
                         "2025-12-11T22:10:00+00:00")
        self.assertTrue(control["gradingEligible"])
        self.assertTrue(control["seasonMatched"])
        self.assertFalse(control["seasonMismatch"])

        # Alternate season formatting normalizes before the scope check.
        formatted = schedule.resolve_game(
            db, "1", "0022500801", season="2026-27", saved=saved, actual=True)
        self.assertEqual(formatted["season"], "2026")
        self.assertFalse(formatted["identityVerified"])
        self.assertFalse(formatted["gradingEligible"])

        # The public schedule state / historical lookup exposes the same
        # refusal for both forecast-time and actual resolutions.
        state = schedule.schedule_state(
            db, league="1", season="2026", cutoff="2026-12-12T00:00:00Z",
            game_id="0022500801")
        for key in ("resolution", "actualResolution"):
            resolution = state[key]
            self.assertFalse(resolution["identityVerified"])
            self.assertEqual(resolution["identityStatus"],
                             "season_scope_mismatch")
            self.assertEqual(resolution["resolutionStatus"],
                             "identity_unverified")
            self.assertFalse(resolution["gradingEligible"])
            self.assertTrue(resolution["seasonMismatch"])
            self.assertEqual(resolution["availableGameSeasons"], ["2025"])
            self.assertNotEqual(resolution["resolvedTipoff"],
                                "2025-12-11T22:10:00+00:00")

    def test_conflicting_official_aliases_are_order_independent_and_unverified(self):
        results = {}
        for label, order in (("ab", ["0022600898", "0022600899"]),
                             ("ba", ["0022600899", "0022600898"])):
            db = self._db(f"conflicting-alias-{label}.db")
            payload = {
                "season": "2026", "source": "nba_official_schedule",
                "games": [
                    _game(order[0], verified="2026-12-11T22:00:00Z"),
                    _game(order[1], verified="2026-12-11T22:00:00Z"),
                ],
                "gameIdAliases": [
                    {"fromGameId": "0022600805", "toGameId": order[0],
                     "identitySource": "nba_official_schedule"},
                    {"fromGameId": "0022600805", "toGameId": order[1],
                     "identitySource": "nba_official_schedule"},
                ],
            }
            schedule.store_schedule_revision(
                db, payload, source="nba_official_schedule",
                known_from="2026-12-12T00:00:00Z", season="2026")
            resolved = schedule.resolve_game(
                db, "1", "0022600805", actual=True,
                saved={"date": "2026-12-11", "week": 8,
                       "tipoff": "2026-12-11T22:00:00Z"})
            self.assertIsNone(resolved["resolvedGameId"])
            self.assertFalse(resolved["identityVerified"])
            self.assertEqual(resolved["identityStatus"], "conflicting_alias")
            self.assertEqual(resolved["resolutionStatus"], "identity_unverified")
            self.assertFalse(resolved["gradingEligible"])
            self.assertTrue(resolved["identityConflict"])
            self.assertEqual(resolved["candidateGameIds"],
                             ["0022600898", "0022600899"])
            self.assertEqual(
                resolved["identityEvidence"]["conflictReason"],
                "multiple_distinct_replacements")
            self.assertIn("CONFLICTING_ALIAS_IDENTITY", resolved["coverageGaps"])
            self.assertIn("IDENTITY_CONFLICT", resolved["coverageGaps"])
            results[label] = {
                key: resolved[key] for key in (
                    "resolvedGameId", "identityVerified", "identityStatus",
                    "resolutionStatus", "gradingEligible", "identityConflict",
                    "candidateGameIds", "identityEvidence")
            }
        self.assertEqual(results["ab"], results["ba"])

        # Conflicting explicit replacements on separate games in one payload.
        db = self._db("conflicting-replaces.db")
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                _game("0022600898", verified="2026-12-11T22:00:00Z",
                      replacesGameId="0022600805"),
                _game("0022600899", verified="2026-12-11T22:00:00Z",
                      replacesGameId="0022600805"),
            ]}, source="nba_official_record",
            known_from="2026-12-12T00:00:00Z", season="2026")
        replaces = schedule.resolve_game(
            db, "1", "0022600805", actual=True,
            saved={"date": "2026-12-11", "week": 8,
                   "tipoff": "2026-12-11T22:00:00Z"})
        self.assertIsNone(replaces["resolvedGameId"])
        self.assertFalse(replaces["identityVerified"])
        self.assertEqual(replaces["identityStatus"], "conflicting_alias")
        self.assertEqual(replaces["resolutionStatus"], "identity_unverified")
        self.assertFalse(replaces["gradingEligible"])

        # Distinct replacement claims across independently stored revisions
        # are also reported as a conflict instead of taking the newest.
        db = self._db("conflicting-cross-revision.db")
        for seed, target, known in (
                ("a", "0022600898", "2026-12-12T00:00:00Z"),
                ("b", "0022600899", "2026-12-13T00:00:00Z")):
            schedule.store_schedule_revision(
                db, {"season": "2026", "games": [
                    _game(target, verified="2026-12-11T22:00:00Z")],
                    "identityAliases": [
                        {"oldGameId": "0022600805", "newGameId": target,
                         "identitySource": "nba_official_record"}],
                    "seed": seed},
                source="nba_official_record", known_from=known, season="2026")
        cross = schedule.resolve_game(
            db, "1", "0022600805", actual=True,
            saved={"date": "2026-12-11", "week": 8,
                   "tipoff": "2026-12-11T22:00:00Z"})
        self.assertFalse(cross["identityVerified"])
        self.assertEqual(cross["identityStatus"], "conflicting_alias")
        self.assertEqual(cross["resolutionStatus"], "identity_unverified")
        self.assertEqual(cross["candidateGameIds"],
                         ["0022600898", "0022600899"])
        self.assertFalse(cross["gradingEligible"])

    def test_single_and_repeated_equivalent_verified_aliases_resolve(self):
        db = self._db("single-alias.db")
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                _game("0022600799", verified="2026-12-11T22:00:00Z",
                      replacesGameId="0022600700")],
                "gameIdAliases": {
                    "0022600700": {
                        "toGameId": "0022600799",
                        "identitySource": "nba_official_record"}}},
            source="nba_official_record", known_from="2026-12-12T00:00:00Z",
            season="2026")
        single = schedule.resolve_game(
            db, "1", "0022600700", actual=True,
            saved={"date": "2026-12-11", "week": 8,
                   "tipoff": "2026-12-11T22:00:00Z"})
        self.assertEqual(single["resolvedGameId"], "0022600799")
        self.assertTrue(single["changedGameId"])
        self.assertTrue(single["identityVerified"])
        self.assertEqual(single["identityStatus"], "verified_alias")
        self.assertEqual(single["resolutionStatus"], "verified")
        self.assertTrue(single["timingVerified"])
        self.assertTrue(single["gradingEligible"])

        db = self._db("repeated-alias.db")
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                _game("0022600798", verified="2026-12-11T22:00:00Z")],
                "identityAliases": [
                    {"fromGameId": "0022600701", "toGameId": "0022600798",
                     "identitySource": "nba_official_schedule"},
                    {"fromGameId": "0022600701", "toGameId": "0022600798",
                     "identitySource": "nba_official_schedule"},
                    {"oldGameId": "0022600701", "newGameId": "0022600798",
                     "identitySource": "nba_official_schedule"},
                ],
                "gameIdAliases": {"0022600701": "0022600798"}},
            source="nba_official_schedule", known_from="2026-12-12T00:00:00Z",
            season="2026")
        repeated = schedule.resolve_game(
            db, "1", "0022600701", actual=True,
            saved={"date": "2026-12-11", "week": 8,
                   "tipoff": "2026-12-11T22:00:00Z"})
        self.assertEqual(repeated["resolvedGameId"], "0022600798")
        self.assertTrue(repeated["identityVerified"])
        self.assertEqual(repeated["identityStatus"], "verified_alias")
        self.assertEqual(repeated["resolutionStatus"], "verified")
        self.assertFalse(repeated["identityConflict"])
        self.assertTrue(repeated["gradingEligible"])
        self.assertNotIn("IDENTITY_CONFLICT", repeated["coverageGaps"])

    def test_allow_verified_false_suppresses_normalized_and_raw_verified_starts(self):
        db = self._db("allow-verified.db")
        payload = {"season": "2026", "games": [
            _game("0022600877", tipoff="2026-12-11T22:00:00Z",
                  verified="2026-12-11T22:05:00Z",
                  verifiedTipoffSource="nba_official_record"),
            {"gameId": "0022600878", "week": 8,
             "tipoff": "2026-12-12T22:00:00Z",
             "verifiedTipoff": "2026-12-13T00:05:00Z",
             "home": "BOS", "away": "NYK",
             "homeTeamId": "14", "awayTeamId": "15"},
        ]}
        stored = schedule.store_schedule_revision(
            db, payload, source="nba_official_record",
            known_from="2026-12-12T00:00:00Z", season="2026",
            allow_verified=False)
        stored_games = {game["gameId"]: game
                        for game in stored["payload"]["games"]}
        self.assertIsNone(stored_games["0022600877"]["verifiedTipoff"])
        self.assertEqual(stored_games["0022600877"]["scheduledTipoff"],
                         "2026-12-11T22:00:00+00:00")
        self.assertTrue(stored_games["0022600877"]["verifiedTipoffSuppressed"])
        # Date is derived from the scheduled start, never the suppressed
        # proposed actual start.
        self.assertEqual(stored_games["0022600878"]["date"], "2026-12-12")
        self.assertIsNone(stored_games["0022600878"]["verifiedTipoff"])
        resolved = schedule.resolve_game(db, "1", "0022600877", actual=True)
        self.assertIsNone(resolved["verifiedTipoff"])
        self.assertEqual(resolved["scheduledTipoff"],
                         "2026-12-11T22:00:00+00:00")
        self.assertEqual(resolved["tipoff"],
                         "2026-12-11T22:00:00+00:00")
        self.assertFalse(resolved["timingVerified"])
        self.assertTrue(resolved["scheduledTimeFallback"])
        self.assertEqual(resolved["tipoffSource"], "scheduled_time_fallback")
        self.assertEqual(resolved["resolutionStatus"],
                         "scheduled_time_fallback")

        # With verification enabled the official start remains separate from
        # the suggested scheduled time.
        db = self._db("allow-verified-control.db")
        control = schedule.store_schedule_revision(
            db, copy.deepcopy(payload), source="nba_official_record",
            known_from="2026-12-12T00:00:00Z", season="2026",
            allow_verified=True)
        control_game = next(game for game in control["payload"]["games"]
                            if game["gameId"] == "0022600877")
        self.assertEqual(control_game["verifiedTipoff"],
                         "2026-12-11T22:05:00+00:00")
        self.assertEqual(control_game["scheduledTipoff"],
                         "2026-12-11T22:00:00+00:00")
        control_resolved = schedule.resolve_game(
            db, "1", "0022600877", actual=True)
        self.assertTrue(control_resolved["timingVerified"])
        self.assertEqual(control_resolved["tipoffSource"],
                         "verified_actual_start")
        self.assertEqual(control_resolved["verifiedTipoff"],
                         "2026-12-11T22:05:00+00:00")
        self.assertEqual(control_resolved["scheduledTipoff"],
                         "2026-12-11T22:00:00+00:00")
        self.assertEqual(control_resolved["tipoff"],
                         "2026-12-11T22:05:00+00:00")

        # The raw NBA parser already honors the switch; the suppressed flag is
        # recorded only when a proposed verified start was discarded.
        raw = {"leagueSchedule": {
            "seasonYear": "2026-27", "weeks": [],
            "gameDates": [{"games": [{
                "gameId": "0022600879",
                "gameDateTimeUTC": "2026-12-11T22:00:00Z",
                "gameDateEst": "2026-12-11T00:00:00Z",
                "weekNumber": 8, "verifiedTipoff": "2026-12-11T22:05:00Z",
                "homeTeam": {"teamId": 1, "teamTricode": "MIA"},
                "awayTeam": {"teamId": 2, "teamTricode": "CHI"},
            }]}]}}
        raw_disabled = schedule.parse_nba_schedule(
            raw, source="nba_official_record", allow_verified=False)
        self.assertIsNone(raw_disabled["games"][0]["verifiedTipoff"])
        self.assertTrue(raw_disabled["games"][0]["verifiedTipoffSuppressed"])
        self.assertEqual(raw_disabled["games"][0]["scheduledTipoff"],
                         "2026-12-11T22:00:00+00:00")
        raw_enabled = schedule.parse_nba_schedule(
            raw, source="nba_official_record", allow_verified=True)
        self.assertEqual(raw_enabled["games"][0]["verifiedTipoff"],
                         "2026-12-11T22:05:00+00:00")
        self.assertNotIn("verifiedTipoffSuppressed",
                         raw_enabled["games"][0])

    def test_conflicting_duplicate_game_ids_rejected_and_exact_duplicates_kept(self):
        db = self._db("duplicate-games.db")
        # Duplicate gameId rows describing different team matchups are
        # rejected before any revision is stored.
        with self.assertRaisesRegex(ValueError, "conflicting duplicate gameId"):
            schedule.store_schedule_revision(
                db, {"season": "2026", "games": [
                    _game("0022600888", tipoff="2026-12-11T22:00:00Z"),
                    _game("0022600888", tipoff="2026-12-11T23:30:00Z",
                          home="BOS", away="NYK",
                          home_team="1610612738", away_team="1610612752"),
                ]}, source="nba_official_schedule",
                known_from="2026-12-12T00:00:00Z", season="2026")
        self.assertEqual(0, db.execute(
            "SELECT COUNT(*) FROM schedule_revisions").fetchone()[0])

        # The raw NBA parser applies the same conflict validation.
        duplicate_raw = {"leagueSchedule": {
            "seasonYear": "2026-27", "weeks": [],
            "gameDates": [{"games": [
                {"gameId": "0022600889",
                 "gameDateTimeUTC": "2026-12-11T22:00:00Z",
                 "gameDateEst": "2026-12-11T00:00:00Z",
                 "weekNumber": 8,
                 "homeTeam": {"teamId": 1, "teamTricode": "MIA"},
                 "awayTeam": {"teamId": 2, "teamTricode": "CHI"}},
                {"gameId": "0022600889",
                 "gameDateTimeUTC": "2026-12-12T01:00:00Z",
                 "gameDateEst": "2026-12-12T00:00:00Z",
                 "weekNumber": 8,
                 "homeTeam": {"teamId": 3, "teamTricode": "BOS"},
                 "awayTeam": {"teamId": 4, "teamTricode": "NYK"}},
            ]}]}}
        with self.assertRaisesRegex(ValueError, "conflicting duplicate gameId"):
            schedule.parse_nba_schedule(duplicate_raw,
                                        source="nba_official_schedule")

        # Same-matchup duplicate rows remain the established reschedule
        # representation (deduped by player-schedule readers), but the
        # canonical reader refuses to pick one by array order.
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                _game("0022600893", date="2026-12-11",
                      tipoff="2026-12-11T22:00:00Z", week=8),
                _game("0022600893", date="2026-12-15",
                      tipoff="2026-12-15T22:00:00Z", week=9),
            ]}, source="nba_official_schedule",
            known_from="2026-12-12T00:00:00Z", season="2026")
        duplicate_resolution = schedule.resolve_game(
            db, "1", "0022600893", actual=True)
        self.assertFalse(duplicate_resolution["identityVerified"])
        self.assertEqual(duplicate_resolution["identityStatus"],
                         "conflicting_duplicate_game_id")
        self.assertEqual(duplicate_resolution["resolutionStatus"],
                         "identity_unverified")
        self.assertFalse(duplicate_resolution["gradingEligible"])
        self.assertIsNone(duplicate_resolution["resolvedGameId"])
        self.assertTrue(duplicate_resolution["identityConflict"])
        self.assertIn("CONFLICTING_DUPLICATE_GAME_ID",
                      duplicate_resolution["coverageGaps"])

        # Exact repeated rows are accepted unchanged (the existing duplicate
        # reporting/dedup contract for task3 fixtures depends on them being
        # retained) and resolve to the same verified identity.
        exact_game = _game("0022600890")
        stored = schedule.store_schedule_revision(
            db, {"season": "2026", "games": [exact_game, copy.deepcopy(exact_game)]},
            source="nba_official_schedule",
            known_from="2026-12-12T00:00:00Z", season="2026")
        self.assertEqual(2, len(stored["payload"]["games"]))
        exact_resolution = schedule.resolve_game(
            db, "1", "0022600890", actual=True)
        self.assertTrue(exact_resolution["identityVerified"])
        self.assertFalse(exact_resolution["identityConflict"])
        self.assertEqual(exact_resolution["identityStatus"], "unchanged")

        # Structural alias validation rejects missing targets and bad shapes.
        with self.assertRaisesRegex(ValueError, "references no game"):
            schedule.store_schedule_revision(
                db, {"season": "2026", "games": [
                    _game("0022600891")],
                    "gameIdAliases": {"0022600700": "0022699999"}},
                source="nba_official_schedule",
                known_from="2026-12-12T00:00:00Z", season="2026")
        with self.assertRaisesRegex(ValueError, "must be an object or list"):
            schedule.store_schedule_revision(
                db, {"season": "2026", "games": [
                    _game("0022600892")], "gameIdAliases": "bad"},
                source="nba_official_schedule",
                known_from="2026-12-12T00:00:00Z", season="2026")

    def test_inferred_rollover_and_ambiguous_inferred_scope(self):
        db = self._db("rollover.db")
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                _game("0022600805", date="2026-12-11",
                      tipoff="2026-12-11T22:00:00Z",
                      verified="2026-12-11T22:00:00Z")]},
            source="nba_official_record", known_from="2026-12-01T00:00:00Z",
            season="2026")
        schedule.store_schedule_revision(
            db, {"season": "2027", "games": [
                _game("0022700001", date="2027-10-19",
                      tipoff="2027-10-19T23:00:00Z",
                      verified="2027-10-19T23:00:00Z")]},
            source="nba_official_record", known_from="2027-06-01T00:00:00Z",
            season="2027")
        self._boundaries(db, season="2027", known_from="2027-06-01T00:00:00Z",
                         rows=[{"week": 1, "startAt": "2027-10-18T00:00:00Z",
                                "endAt": "2027-10-25T00:00:00Z",
                                "verified": True}])
        rollover = schedule.resolve_game(
            db, "1", "0022700001", cutoff="2027-06-02T00:00:00Z",
            saved={"date": "2027-10-19", "week": 1,
                   "tipoff": "2027-10-19T23:00:00Z"})
        self.assertEqual(rollover["season"], "2027")
        self.assertTrue(rollover["identityVerified"])
        self.assertTrue(rollover["gradingEligible"])
        self.assertEqual(rollover["seasonScope"], "inferred")
        self.assertFalse(rollover["seasonAmbiguous"])
        self.assertFalse(rollover["seasonMismatch"])

        # Unique inferred fallback into a new season remains supported and is
        # explicitly labelled when no inference candidate matched.
        fallback = schedule.resolve_game(
            db, "1", "0022700001", cutoff="2027-06-02T00:00:00Z")
        self.assertEqual(fallback["season"], "2027")
        self.assertTrue(fallback["identityVerified"])
        self.assertTrue(fallback["inferredSeasonFallback"])

        # Ambiguous inferred scope: saved date and cutoff disagree while both
        # seasons contain the same game identity -> report ambiguity instead of
        # selecting by array/SQL order.  The saved date alone would pick 2027
        # and the cutoff alone would pick 2026.
        ambiguous_db = self._db("ambiguous-scope.db")
        for season, day, tip, known in (
                ("2026", "2026-12-11", "2026-12-11T22:00:00Z",
                 "2026-12-01T00:00:00Z"),
                ("2027", "2027-10-19", "2027-10-19T23:00:00Z",
                 "2027-06-01T00:00:00Z")):
            schedule.store_schedule_revision(
                ambiguous_db, {"season": season, "games": [
                    _game("g-ambiguous", date=day, tipoff=tip,
                          verified=tip)]},
                source="nba_official_record", known_from=known,
                season=season)
        ambiguous = schedule.resolve_game(
            ambiguous_db, "1", "g-ambiguous", actual=True,
            as_of="2027-06-02T00:00:00Z",
            saved={"date": "2027-10-19", "week": 1,
                   "tipoff": "2027-10-19T23:00:00Z"})
        self.assertIsNone(ambiguous["revisionId"])
        self.assertFalse(ambiguous["identityVerified"])
        self.assertEqual(ambiguous["identityStatus"], "season_scope_ambiguous")
        self.assertEqual(ambiguous["resolutionStatus"], "identity_unverified")
        self.assertFalse(ambiguous["gradingEligible"])
        self.assertTrue(ambiguous["seasonAmbiguous"])
        self.assertFalse(ambiguous["seasonMismatch"])
        self.assertEqual(ambiguous["availableGameSeasons"], ["2026", "2027"])
        self.assertIn("AMBIGUOUS_SCHEDULE_SEASON_SCOPE",
                      ambiguous["coverageGaps"])
        self.assertFalse(ambiguous["timingVerified"])

        # With no saved/cutoff inference signal, two matching seasons are also
        # ambiguous instead of choosing the newest revision row.
        ambiguous_plain = schedule.resolve_game(
            ambiguous_db, "1", "g-ambiguous", actual=True)
        self.assertFalse(ambiguous_plain["identityVerified"])
        self.assertTrue(ambiguous_plain["seasonAmbiguous"])
        self.assertEqual(ambiguous_plain["resolutionStatus"],
                         "identity_unverified")
        self.assertFalse(ambiguous_plain["gradingEligible"])

    def test_schedule_lookup_and_scorecard_refuse_conflicting_identity_without_dnp(self):
        db = self._db("integration-identity.db")
        self._boundaries(db)
        old_id = "0022600805"
        new_a = "0022600898"
        new_b = "0022600899"
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                _game(old_id)]},
            source="nba_official_schedule",
            known_from="2026-12-01T00:00:00Z", season="2026")
        stamp = "2026-12-10T10:00:00+00:00"
        tp.lock_save_snapshot(db, stamp, tp.lock_snapshot(stamp, {
            "p1": [tp.lock_game(old_id, week=8, day="2026-12-11",
                                tipoff="2026-12-11T22:00:00Z",
                                draws=(10, 30), issued_at=stamp)],
        }))
        decision = lock_in.record(
            db, league="1", roster="7", player="p1", week=8,
            decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
            game_ids=old_id, eligibility_source="sleeper_verified",
            now="2026-12-10T12:00:00+00:00")
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                _game(new_a, verified="2026-12-11T22:00:00Z"),
                _game(new_b, verified="2026-12-11T22:00:00Z")],
                "gameIdAliases": [
                    {"fromGameId": old_id, "toGameId": new_a,
                     "identitySource": "nba_official_schedule"},
                    {"fromGameId": old_id, "toGameId": new_b,
                     "identitySource": "nba_official_schedule"}]},
            source="nba_official_schedule",
            known_from="2026-12-12T00:00:00Z", season="2026")
        # Seed DNP rows only for the two conflicting replacement IDs; the old
        # game itself has no appearance.  A buggy reader that picked either
        # replacement would fabricate a DNP for the old game.
        tp._save_appearances(db, [
            tp.lock_appearance(new_a, "2026-12-11", player="p1",
                               status="dnp"),
            tp.lock_appearance(new_b, "2026-12-11", player="p1",
                               status="dnp"),
        ], "2026-12-13T00:00:00+00:00")

        # Public schedule state / historical lookup reports the conflict.
        state = schedule.schedule_state(
            db, league="1", season="2026",
            cutoff="2026-12-13T00:00:00Z", game_id=old_id)
        for key in ("resolution", "actualResolution"):
            resolution = state[key]
            self.assertFalse(resolution["identityVerified"])
            self.assertEqual(resolution["identityStatus"], "conflicting_alias")
            self.assertEqual(resolution["resolutionStatus"],
                             "identity_unverified")
            self.assertFalse(resolution["gradingEligible"])
            self.assertIsNone(resolution["resolvedGameId"])
            self.assertTrue(resolution["identityConflict"])

        updated = scorecard_module.update_scorecard(
            db, "1", now="2026-12-20T12:00:00+00:00")
        self.assertEqual(updated["written"], 0)
        card = scorecard_module.scorecard(
            db, "1", as_of="2026-12-20T12:00:00+00:00")
        evaluated = evaluate_module.evaluate(
            db, "1", as_of="2026-12-20T12:00:00+00:00")
        self.assertEqual(card["recordCount"], 0)
        self.assertEqual(card["exclusionReasons"], {"identity_unverified": 1})
        self.assertEqual(evaluated["exclusionReasons"],
                         {"identity_unverified": 1})
        self.assertNotIn("non_appearance", card["exclusionReasons"])
        self.assertEqual(card["nonAppearancesExcluded"], 0)
        self.assertEqual(db.execute(
            "SELECT COUNT(*) FROM scorecard_records").fetchone()[0], 0)

        # Weekly gate (Lock-In finalization) refuses the unverified identity
        # and does not classify either replacement's DNP as the old game's DNP.
        finalized = lock_in.finalize(
            db, decision["decisionId"], now="2026-12-13T01:00:00+00:00")
        self.assertEqual(finalized["gradeStatus"], "pending")
        self.assertEqual(finalized["reason"], "identity_unverified")
        self.assertEqual(finalized["identityUnverifiedGameIds"], [old_id])
        self.assertTrue(finalized["flags"]["identityUnverified"])
        self.assertFalse(finalized["flags"]["nonAppearance"])
        self.assertEqual(finalized["dnpGameIds"], [])
        self.assertEqual(finalized["playedGameIds"], [])
        game = finalized["games"][0]
        self.assertNotEqual(game["status"], "dnp")
        self.assertFalse(game["identityVerified"])
        self.assertEqual(game["resolutionStatus"], "identity_unverified")
        self.assertEqual(game["resolutionReason"], "identity_unverified")
        self.assertEqual(game["singleGameGradeStatus"], "pending")
        self.assertEqual(game["singleGameReason"], "identity_unverified")
        history = final_resolution.resolve_final_game(
            db, decision_output(db, decision["decisionId"]),
            {"gameId": old_id, "date": "2026-12-11", "week": 8,
             "tipoff": "2026-12-11T22:00:00Z"},
            "2026-12-13T01:00:00+00:00")
        self.assertFalse(history["identityVerified"])
        self.assertNotEqual(history["status"], "dnp")
        self.assertTrue(history["reschedulePendingVerification"])
        self.assertEqual(history["resolutionStatus"], "identity_unverified")

    def test_weekly_gate_and_scorecard_refuse_suppressed_timing_without_dnp(self):
        db = self._db("integration-timing.db")
        self._boundaries(db)
        game_id = "0022600806"
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                _game(game_id, date="2026-12-11",
                      tipoff="2026-12-11T23:00:00Z")]},
            source="nba_official_schedule",
            known_from="2026-12-01T00:00:00Z", season="2026")
        stamp = "2026-12-10T10:00:00+00:00"
        tp.lock_save_snapshot(db, stamp, tp.lock_snapshot(stamp, {
            "p1": [tp.lock_game(game_id, week=8, day="2026-12-11",
                                tipoff="2026-12-11T23:00:00Z",
                                draws=(10, 30), issued_at=stamp)],
        }))
        decision = lock_in.record(
            db, league="1", roster="7", player="p1", week=8,
            decision_at="2026-12-10T12:00:00+00:00", score_to_beat=20,
            game_ids=game_id, eligibility_source="sleeper_verified",
            now="2026-12-10T12:00:00+00:00")
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                _game(game_id, date="2026-12-15", week=9,
                      tipoff="2026-12-15T22:00:00Z",
                      verified="2026-12-15T22:05:00Z",
                      verifiedTipoffSource="nba_official_record")]},
            source="nba_official_record",
            known_from="2026-12-14T12:00:00Z", season="2026",
            allow_verified=False)
        tp._save_appearances(db, [
            tp.lock_appearance(game_id, "2026-12-15", player="p1", pts=25),
        ], "2026-12-16T00:00:00+00:00")
        resolved = schedule.resolve_game(
            db, "1", game_id, actual=True,
            saved={"date": "2026-12-11", "week": 8,
                   "tipoff": "2026-12-11T23:00:00Z"})
        self.assertTrue(resolved["rescheduled"])
        self.assertFalse(resolved["timingVerified"])
        self.assertIsNone(resolved["verifiedTipoff"])
        self.assertEqual(resolved["scheduledTipoff"],
                         "2026-12-15T22:00:00+00:00")
        self.assertEqual(resolved["resolutionStatus"],
                         "scheduled_time_fallback")

        updated = scorecard_module.update_scorecard(
            db, "1", now="2026-12-20T12:00:00+00:00")
        self.assertEqual(updated["written"], 0)
        card = scorecard_module.scorecard(
            db, "1", as_of="2026-12-20T12:00:00+00:00")
        evaluated = evaluate_module.evaluate(
            db, "1", as_of="2026-12-20T12:00:00+00:00")
        self.assertEqual(card["recordCount"], 0)
        self.assertEqual(card["exclusionReasons"],
                         {"scheduled_time_fallback_move": 1})
        self.assertEqual(evaluated["exclusionReasons"],
                         {"scheduled_time_fallback_move": 1})
        self.assertNotIn("non_appearance", card["exclusionReasons"])
        self.assertEqual(card["nonAppearancesExcluded"], 0)

        finalized = lock_in.finalize(
            db, decision["decisionId"], now="2026-12-17T00:00:00+00:00")
        self.assertEqual(finalized["gradeStatus"], "pending")
        self.assertIn(finalized["reason"], {
            "scheduled_time_fallback_move", "reschedule_pending_verification"})
        self.assertFalse(finalized["flags"]["nonAppearance"])
        self.assertEqual(finalized["dnpGameIds"], [])
        self.assertEqual(finalized["singleGame"][0]["gradeStatus"], "pending")
        self.assertIn(finalized["singleGame"][0]["reason"], {
            "scheduled_time_fallback_move", "reschedule_pending_verification"})
        self.assertEqual(finalized["games"][0]["resolutionReason"],
                         "scheduled_time_fallback_move")
        self.assertFalse(finalized["games"][0]["timingVerified"])
        self.assertIsNone(finalized["games"][0]["verifiedTipoff"])


def decision_output(db, decision_id):
    listed = lock_in.list_decisions(db, league="1", roster="7",
                                    decision_id=decision_id)
    return listed["decisions"][0]


if __name__ == "__main__":
    unittest.main()
