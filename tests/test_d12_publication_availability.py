"""D12 regression tests: distinguish forecast cutoff from publication availability.

Synthetic/contract tests use temporary SQLite databases and controlled clocks.
No network, main database, candidate activation or model policy change is used.
"""
from __future__ import annotations

import io
import json
import shutil
import sqlite3
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from . import (calibration, lead_calibration_replay, lead_fit_evidence,
               lock_in, readiness, replay_origin, revision_store, scorecard,
               service, sources, weekly_gate)
from .test_replay_origin import build_refresh_fixture, unpack

LEAGUE = "1411448359499075584"
ROSTER = "7"
ISSUE_FIRST = "2026-12-10T17:00:00+00:00"
ISSUE_SECOND = "2026-12-10T18:00:00+00:00"
TIPOFF_902 = "2026-12-11T00:30:00+00:00"
GAME_ID = "0022600902"
PLAYER_ID = "12345"

FITTED = {
    "through": "2026-12-01", "modelVersion": service.VERSION,
    "matchupEnabled": False, "historicalWeight": 0.0, "cdf": None,
    "countStats": [], "boxScoreCountStats": [],
}


def _clock(times):
    iterator = iter(service.ts(value) for value in times)

    def next_time():
        return next(iterator)

    return next_time


def _offline_refresh(db, fixture, issue, times):
    fitted = dict(FITTED, through=fixture["coverage"])
    with mock.patch.object(
            sources, "league_inputs",
            return_value=(fixture["settings"], fixture["rosters"],
                          fixture["directory"], "owner1")), \
            mock.patch.object(sources, "player_directory",
                              return_value={PLAYER_ID: "Test Player"}), \
            mock.patch.object(sources, "build_identity",
                              return_value=(fixture["people"],
                                            fixture["bySleeper"])), \
            mock.patch.object(calibration, "fit_release",
                              mock.Mock(return_value=fitted)), \
            service.simulated_clock(_clock(times)):
        return service.refresh(
            db, LEAGUE, "tester", offline=True, roster=ROSTER,
            now=service.ts(issue))


def _add_final_902(db):
    row = {
        "game": GAME_ID, "player": PLAYER_ID, "date": "2026-12-11",
        "team": "1610612743", "opponent": "1610612747", "min": 30.0,
        "starter": True, "status": "played", "fga": 16, "fgm": 7,
        "fg3a": 5, "fg3m": 2, "fta": 4, "ftm": 3, "oreb": 1, "dreb": 5,
        "ast": 4, "stl": 1, "blk": 0, "tov": 2, "pf": 2, "tf": 0, "ff": 0,
        "pts": 19,
    }
    service._save_appearances(db, [row], "2026-12-11T03:00:00+00:00")
    db.commit()


class PublicationTimingContractTest(unittest.TestCase):
    def test_public_refresh_separates_timestamps_and_retries_idempotently(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "timing.sqlite3")
            try:
                fixture = build_refresh_fixture(db)
                result = _offline_refresh(
                    db, fixture, ISSUE_SECOND,
                    ["2026-12-10T18:00:00+00:00",
                     "2026-12-10T18:00:20+00:00",
                     "2026-12-10T18:00:30+00:00"])
                publication = result["publication"]
                self.assertEqual(result["issuedAt"], ISSUE_SECOND)
                self.assertEqual(publication["modelCutoffAt"], ISSUE_SECOND)
                self.assertEqual(publication["requestStartedAt"],
                                 "2026-12-10T18:00:00+00:00")
                self.assertEqual(publication["computedAt"],
                                 "2026-12-10T18:00:20+00:00")
                self.assertEqual(publication["publishedAt"],
                                 "2026-12-10T18:00:30+00:00")
                self.assertEqual(publication["firstPublishedAt"],
                                 "2026-12-10T18:00:30+00:00")
                self.assertEqual(publication["availableAt"],
                                 "2026-12-10T18:00:30+00:00")
                self.assertEqual(publication["availabilityBasis"],
                                 revision_store.AVAILABILITY_DURABLE)
                self.assertTrue(publication["availabilityVerified"])
                self.assertFalse(publication["legacy"])

                stored_body = db.execute(
                    "SELECT body FROM snapshots WHERE issued=?",
                    (ISSUE_SECOND,)).fetchone()[0]
                stored = unpack(stored_body)
                self.assertEqual(stored["issuedAt"], ISSUE_SECOND)
                self.assertEqual(stored["publication"]["publishedAt"],
                                 "2026-12-10T18:00:30+00:00")
                row = stored["forecasts"][PLAYER_ID][0]
                self.assertEqual(row["issuedAt"], ISSUE_SECOND)

                identities = revision_store.publication_identity_rows(
                    db, league=LEAGUE, roster=ROSTER)
                self.assertEqual(len(identities), 1)
                identity = identities[0]
                self.assertEqual(identity["modelCutoffAt"], ISSUE_SECOND)
                self.assertEqual(identity["requestStartedAt"],
                                 "2026-12-10T18:00:00+00:00")
                self.assertEqual(identity["computedAt"],
                                 "2026-12-10T18:00:20+00:00")
                self.assertEqual(identity["publishedAt"],
                                 "2026-12-10T18:00:30+00:00")
                self.assertTrue(identity["availabilityVerified"])
                self.assertFalse(identity["legacy"])

                # Historical selection excludes the row before publication
                # (even after its model cutoff) and includes it at publication.
                with self.assertRaises(LookupError):
                    service.snapshot(
                        db, LEAGUE, ROSTER,
                        as_of="2026-12-10T18:00:25+00:00")
                at_publication = service.snapshot(
                    db, LEAGUE, ROSTER,
                    as_of="2026-12-10T18:00:30+00:00")
                self.assertEqual(at_publication["issuedAt"], ISSUE_SECOND)
                # Latest selection follows the same availability clock.
                with service.simulated_clock("2026-12-10T18:00:25+00:00"):
                    with self.assertRaises(LookupError):
                        service.snapshot(db, LEAGUE, ROSTER)
                with service.simulated_clock("2026-12-10T18:00:30+00:00"):
                    self.assertEqual(
                        service.snapshot(db, LEAGUE, ROSTER)["issuedAt"],
                        ISSUE_SECOND)

                # Same immutable cutoff + same content is an idempotent retry:
                # the retry's later request/source timing never rewrites the
                # saved payload, publication timestamp or forecast identity.
                retry = _offline_refresh(
                    db, fixture, ISSUE_SECOND,
                    ["2026-12-10T18:05:00+00:00"])
                self.assertEqual(retry["publication"]["publishedAt"],
                                 "2026-12-10T18:00:30+00:00")
                self.assertEqual(
                    db.execute("SELECT body FROM snapshots WHERE issued=?",
                               (ISSUE_SECOND,)).fetchone()[0],
                    stored_body)
                self.assertEqual(len(revision_store.publication_identity_rows(
                    db, league=LEAGUE, roster=ROSTER)), 1)
                self.assertEqual(
                    len(revision_store.publication_conflicts(db)), 0)
            finally:
                db.close()

    def test_crossing_tipoff_refresh_excludes_late_rows_and_preserves_fallback(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "crossing.sqlite3"
            db = service.connect(path)
            try:
                fixture = build_refresh_fixture(db)
                _add_final_902(db)
                first = _offline_refresh(
                    db, fixture, ISSUE_FIRST,
                    ["2026-12-10T17:00:00+00:00",
                     "2026-12-10T17:00:05+00:00",
                     "2026-12-10T17:00:10+00:00"])
                self.assertEqual(first["publication"]["publishedAt"],
                                 "2026-12-10T17:00:10+00:00")
                # Request/model cutoff 18:00 precedes the 00:30 tipoff, but
                # this refresh completes and publishes after that tipoff.
                second = _offline_refresh(
                    db, fixture, ISSUE_SECOND,
                    ["2026-12-10T18:00:00+00:00",
                     "2026-12-11T00:35:00+00:00",
                     "2026-12-11T00:36:00+00:00"])
                self.assertEqual(second["publication"]["modelCutoffAt"],
                                 ISSUE_SECOND)
                self.assertEqual(second["publication"]["computedAt"],
                                 "2026-12-11T00:35:00+00:00")
                self.assertEqual(second["publication"]["publishedAt"],
                                 "2026-12-11T00:36:00+00:00")
                self.assertGreater(second["publication"]["publishedAt"],
                                   TIPOFF_902)

                # API/service selection at instructions-relevant instants:
                # before model cutoff, between cutoff/publication, at
                # publication and after it.  The older legitimately available
                # pretip revision is the fallback until publication.
                for moment in ("2026-12-10T17:30:00+00:00",
                               "2026-12-10T18:30:00+00:00",
                               "2026-12-10T20:00:00+00:00"):
                    self.assertEqual(
                        service.snapshot(db, LEAGUE, ROSTER, as_of=moment)[
                            "issuedAt"], ISSUE_FIRST)
                self.assertEqual(
                    service.snapshot(
                        db, LEAGUE, ROSTER,
                        as_of="2026-12-11T00:36:00+00:00")["issuedAt"],
                    ISSUE_SECOND)
                self.assertEqual(
                    service.snapshot(
                        db, LEAGUE, ROSTER,
                        as_of="2026-12-11T02:00:00+00:00")["issuedAt"],
                    ISSUE_SECOND)
                with self.assertRaises(LookupError):
                    service.snapshot(db, LEAGUE, ROSTER,
                                     as_of="2026-12-10T16:30:00+00:00")

                # CLI public snapshot selection shares the same availability.
                from . import __main__ as main_module
                buffer = io.StringIO()
                with mock.patch.object(sys, "argv", [
                        "fantasy-projections", "--db", str(path),
                        "projections", "--league", LEAGUE, "--roster", ROSTER,
                        "--as-of", "2026-12-10T18:30:00+00:00"]):
                    with redirect_stdout(buffer):
                        main_module.cli()
                cli_payload = json.loads(buffer.getvalue())
                self.assertEqual(cli_payload["issuedAt"], ISSUE_FIRST)

                # Future display labels the tipped game unavailable while
                # retaining the stored row (no silent deletion).
                second_snapshot = service.snapshot(
                    db, LEAGUE, ROSTER, as_of="2026-12-11T00:36:00+00:00")
                second_view = service.player_view(
                    second_snapshot, PLAYER_ID)
                second_game = next(
                    item for item in second_view["games"]
                    if item["gameId"] == GAME_ID)
                availability = second_game["publicationAvailability"]
                self.assertEqual(availability["status"],
                                 "available_after_tipoff")
                self.assertFalse(availability["displayEligible"])
                self.assertFalse(availability["strictPretipEligible"])
                self.assertEqual(availability["unavailableReason"],
                                 "PUBLISHED_AT_OR_AFTER_TIPOFF")
                first_view = service.player_view(
                    service.snapshot(db, LEAGUE, ROSTER,
                                     as_of="2026-12-10T18:30:00+00:00"),
                    PLAYER_ID)
                first_game = next(
                    item for item in first_view["games"]
                    if item["gameId"] == GAME_ID)
                self.assertEqual(
                    first_game["publicationAvailability"]["status"],
                    "available_pretip")
                self.assertTrue(
                    first_game["publicationAvailability"]["displayEligible"])
                self.assertTrue(
                    first_game["publicationAvailability"]
                    ["strictPretipEligible"])

                # Lock-In implicit selection: before second cutoff and between
                # cutoff/publication both choose the older available revision.
                implicit_early = lock_in.record(
                    db, league=LEAGUE, roster=ROSTER, player=PLAYER_ID,
                    week=8, decision_at="2026-12-10T17:30:00+00:00",
                    score_to_beat=20, game_ids=GAME_ID,
                    now="2026-12-10T17:30:00+00:00")
                self.assertEqual(implicit_early["forecastIssuedAt"],
                                 ISSUE_FIRST)
                implicit_between = lock_in.record(
                    db, league=LEAGUE, roster=ROSTER, player=PLAYER_ID,
                    week=8, decision_at="2026-12-10T18:30:00+00:00",
                    score_to_beat=21, game_ids=GAME_ID,
                    now="2026-12-10T18:30:00+00:00")
                self.assertEqual(implicit_between["forecastIssuedAt"],
                                 ISSUE_FIRST)
                # Explicit reference to the late-published snapshot before its
                # publication must fail with a precise availability error.
                with self.assertRaises(
                        lock_in.ForecastNotPublishedAtDecision) as caught:
                    lock_in.record(
                        db, league=LEAGUE, roster=ROSTER, player=PLAYER_ID,
                        week=8, decision_at="2026-12-10T18:30:00+00:00",
                        score_to_beat=22, game_ids=GAME_ID,
                        forecast_issued_at=ISSUE_SECOND,
                        now="2026-12-10T18:30:00+00:00")
                self.assertEqual(
                    caught.exception.code,
                    "FORECAST_NOT_PUBLISHED_AT_DECISION")
                # Explicit reference to the older available revision succeeds.
                explicit_older = lock_in.record(
                    db, league=LEAGUE, roster=ROSTER, player=PLAYER_ID,
                    week=8, decision_at="2026-12-10T18:35:00+00:00",
                    score_to_beat=23, game_ids=GAME_ID,
                    forecast_issued_at=ISSUE_FIRST,
                    now="2026-12-10T18:35:00+00:00")
                self.assertEqual(explicit_older["forecastIssuedAt"],
                                 ISSUE_FIRST)
                explicit_selection = (
                    (explicit_older.get("evidence") or {}).get("forecast") or {}
                ).get("snapshotSelection") or {}
                self.assertEqual(
                    explicit_selection.get("selectedForecastIssuedAt"),
                    ISSUE_FIRST)

                # Replay origin input uses the older snapshot between cutoff
                # and publication, and switches only once published.
                index = replay_origin.EvidenceIndex(db)
                before_pub = index.select_snapshot_at(
                    "2026-12-10T18:30:00+00:00", league=LEAGUE,
                    season="2026", require_scoring=True)
                self.assertTrue(before_pub["available"])
                self.assertEqual(
                    before_pub["provenance"]["snapshotIssuedAt"], ISSUE_FIRST)
                self.assertTrue(
                    before_pub["provenance"]["snapshotAvailabilityVerified"])
                after_pub = index.select_snapshot_at(
                    "2026-12-11T00:36:00+00:00", league=LEAGUE,
                    season="2026", require_scoring=True)
                self.assertEqual(after_pub["provenance"]["snapshotIssuedAt"],
                                 ISSUE_SECOND)

                # Scorecard never persists or selects the late publication as
                # pretip input; the older revision remains available fallback.
                inputs = db.execute(
                    "SELECT issued_at FROM scorecard_inputs").fetchall()
                self.assertEqual({row[0] for row in inputs}, {ISSUE_FIRST})
                _candidates, counts = scorecard._scan_snapshots(
                    db, LEAGUE, ROSTER,
                    as_of="2026-12-12T12:00:00+00:00")
                self.assertGreaterEqual(counts["availabilityExcluded"], 1)
                self.assertGreaterEqual(
                    counts["exclusionReasons"].get(
                        "published_at_or_after_tipoff", 0), 1)
                update = scorecard.update_scorecard(
                    db, LEAGUE,
                    now=service.ts("2026-12-12T12:00:00+00:00"),
                    availability_cutoff="2026-12-12T12:00:00+00:00")
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM scorecard_records "
                        "WHERE issued_at=?", (ISSUE_SECOND,)).fetchone()[0], 0)
                self.assertEqual(
                    update.get("availabilityExcludedByReason", {}).get(
                        "published_at_or_after_tipoff", 0), 0)
                # Lead calibration excludes the late publication from pretip
                # OOF/holdout cases and keeps the older legitimate revision.
                collected = lead_calibration_replay.collect_saved_revisions(
                    db, LEAGUE, outcome_known_by="2026-12-12T00:00:00+00:00")
                self.assertEqual(
                    collected["counts"].get("latePublicationExcluded"), 1)
                self.assertTrue(collected["selectedCases"])
                self.assertEqual(
                    {case["issuedAt"] for case in collected["selectedCases"]},
                    {ISSUE_FIRST})
                case = collected["selectedCases"][0]
                self.assertTrue(case["publicationAvailabilityVerified"])
                self.assertEqual(case["publishedAt"],
                                 "2026-12-10T17:00:10+00:00")
            finally:
                db.close()

    def test_publication_before_tipoff_same_time_control(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "control.sqlite3")
            try:
                fixture = build_refresh_fixture(db)
                result = _offline_refresh(
                    db, fixture, ISSUE_SECOND,
                    ["2026-12-10T18:00:00+00:00",
                     "2026-12-10T18:00:00+00:00",
                     "2026-12-10T18:00:00+00:00"])
                publication = result["publication"]
                self.assertEqual(publication["modelCutoffAt"], ISSUE_SECOND)
                self.assertEqual(publication["requestStartedAt"], ISSUE_SECOND)
                self.assertEqual(publication["computedAt"], ISSUE_SECOND)
                self.assertEqual(publication["publishedAt"], ISSUE_SECOND)
                self.assertLess(publication["publishedAt"], TIPOFF_902)

                with self.assertRaises(LookupError):
                    service.snapshot(db, LEAGUE, ROSTER,
                                     as_of="2026-12-10T17:59:59+00:00")
                self.assertEqual(
                    service.snapshot(db, LEAGUE, ROSTER,
                                     as_of=ISSUE_SECOND)["issuedAt"],
                    ISSUE_SECOND)
                snapshot = service.snapshot(db, LEAGUE, ROSTER,
                                            as_of=ISSUE_SECOND)
                view = service.player_view(snapshot, PLAYER_ID)
                game = next(item for item in view["games"]
                            if item["gameId"] == GAME_ID)
                self.assertEqual(game["publicationAvailability"]["status"],
                                 "available_pretip")
                self.assertTrue(game["publicationAvailability"]
                                ["strictPretipEligible"])
                self.assertTrue(game["publicationAvailability"]
                                ["displayEligible"])

                decision = lock_in.record(
                    db, league=LEAGUE, roster=ROSTER, player=PLAYER_ID,
                    week=8, decision_at="2026-12-10T18:30:00+00:00",
                    score_to_beat=20, game_ids=GAME_ID,
                    now="2026-12-10T18:30:00+00:00")
                self.assertEqual(decision["forecastIssuedAt"], ISSUE_SECOND)
                explicit = lock_in.record(
                    db, league=LEAGUE, roster=ROSTER, player=PLAYER_ID,
                    week=8, decision_at="2026-12-10T18:31:00+00:00",
                    score_to_beat=21, game_ids=GAME_ID,
                    forecast_issued_at=ISSUE_SECOND,
                    now="2026-12-10T18:31:00+00:00")
                self.assertEqual(explicit["forecastIssuedAt"], ISSUE_SECOND)

                index = replay_origin.EvidenceIndex(db)
                selection = index.select_snapshot_at(
                    ISSUE_SECOND, league=LEAGUE, season="2026",
                    require_scoring=True)
                self.assertTrue(selection["available"])
                self.assertEqual(
                    selection["provenance"]["snapshotIssuedAt"], ISSUE_SECOND)
                self.assertEqual(
                    {row[0] for row in db.execute(
                        "SELECT issued_at FROM scorecard_inputs")},
                    {ISSUE_SECOND})
                collected = lead_calibration_replay.collect_saved_revisions(
                    db, LEAGUE, outcome_known_by="2026-12-12T00:00:00+00:00")
                self.assertEqual(
                    collected["counts"].get("latePublicationExcluded", 0), 0)
            finally:
                db.close()

    def test_replay_origin_rejects_snapshot_not_yet_published(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "unpublished.sqlite3")
            try:
                fixture = build_refresh_fixture(db)
                _offline_refresh(
                    db, fixture, ISSUE_SECOND,
                    ["2026-12-10T18:00:00+00:00",
                     "2026-12-11T00:35:00+00:00",
                     "2026-12-11T00:36:00+00:00"])
                index = replay_origin.EvidenceIndex(db)
                selection = index.select_snapshot_at(
                    "2026-12-10T18:30:00+00:00", league=LEAGUE,
                    season="2026", require_scoring=True)
                self.assertFalse(selection["available"])
                self.assertEqual(selection["reason"],
                                 "NO_SNAPSHOT_PUBLISHED_AT_ORIGIN")
                self.assertEqual(
                    selection["candidateRejections"].get(
                        "SNAPSHOT_NOT_YET_PUBLISHED_AT_ORIGIN"), 1)
                published = index.select_snapshot_at(
                    "2026-12-11T00:36:00+00:00", league=LEAGUE,
                    season="2026", require_scoring=True)
                self.assertTrue(published["available"])
                self.assertEqual(
                    published["provenance"]["snapshotIssuedAt"], ISSUE_SECOND)
            finally:
                db.close()


class LegacyAndSourceObservationTest(unittest.TestCase):
    def test_legacy_rows_retained_with_unverified_availability_provenance(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "legacy.sqlite3")
            try:
                issued = "2026-12-10T10:00:00+00:00"
                payload = {
                    "leagueId": LEAGUE, "rosterId": ROSTER,
                    "issuedAt": issued, "modelVersion": "m1",
                    "scoringVersion": "s1", "scoringWeights": {"pts": 1.0},
                    "season": "2026", "dataThrough": "2026-12-09",
                    "scheduleWeeksByDate": {"2026-12-10": 8},
                    "people": {PLAYER_ID: {"id": PLAYER_ID,
                                           "name": "Legacy Player"}},
                    "roster": [{"playerId": PLAYER_ID}],
                    "forecasts": {PLAYER_ID: [{
                        "gameId": GAME_ID, "date": "2026-12-11", "week": 8,
                        "issuedAt": issued, "tipoff": TIPOFF_902,
                        "forecastBasis": "assumes_playing",
                        "forecastId": "legacy-f1",
                        "projectedFpts": {"p50": 20.0},
                    }]},
                    "results": {PLAYER_ID: []},
                }
                db.execute(
                    "INSERT INTO snapshots VALUES (?,?,?,?)",
                    (LEAGUE, ROSTER, issued, service.pack(payload)))
                db.commit()
                self.assertEqual(revision_store.publication_identity_rows(
                    db, league=LEAGUE, roster=ROSTER), [])
                snap = service.snapshot(db, LEAGUE, ROSTER,
                                        as_of="2026-12-10T12:00:00+00:00")
                self.assertEqual(snap, payload)
                meta = service.public_meta(snap)["publication"]
                self.assertFalse(meta["availabilityVerified"])
                self.assertTrue(meta["legacy"])
                self.assertIsNone(meta["publishedAt"])
                self.assertEqual(meta["availableAt"], issued)
                view = service.player_view(snap, PLAYER_ID)
                game_pub = view["games"][0]["publicationAvailability"]
                self.assertEqual(game_pub["status"],
                                 "legacy_availability_unverified")
                self.assertFalse(game_pub["availabilityVerified"])
                self.assertFalse(game_pub["strictPretipEligible"])

                index = replay_origin.EvidenceIndex(db)
                selection = index.select_snapshot_at(
                    "2026-12-10T12:00:00+00:00", league=LEAGUE,
                    season="2026", require_scoring=True)
                self.assertTrue(selection["available"])
                provenance = selection["provenance"]
                self.assertFalse(provenance["snapshotAvailabilityVerified"])
                self.assertIn(
                    "SNAPSHOT_AVAILABILITY_LEGACY_ISSUED_FALLBACK",
                    provenance["approximationLabels"])
                self.assertFalse(
                    provenance["strictProspectiveAvailabilityEligible"])

                revisions = scorecard._snapshot_revisions(db, LEAGUE, ROSTER)
                self.assertTrue(revisions)
                self.assertFalse(revisions[0]["availabilityVerified"])
                self.assertEqual(revisions[0]["availabilityBasis"],
                                 revision_store.AVAILABILITY_LEGACY_FALLBACK)

                # Strict prospective readiness must not count legacy rows as
                # verified timing coverage without proven publication.
                assessment = readiness._lead_assessment({
                    "selectedCases": [{
                        "bucket": "nearTip", "week": 8,
                        "date": "2026-12-11", "timingVerified": True,
                        "timingStatus": "verified_actual",
                        "publicationAvailabilityVerified": False,
                    }], "counts": {}})
                self.assertEqual(assessment["verifiedTimingCases"], 0)
                self.assertIn("VERIFIED_TIMING_COVERAGE_BELOW_80_PERCENT",
                              assessment["blockers"])
            finally:
                db.close()

    def test_migrated_publication_identity_is_not_promoted_to_proven_evidence(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.sqlite3"
            raw = sqlite3.connect(path)
            try:
                raw.executescript("""
                  CREATE TABLE snapshots (
                    league TEXT NOT NULL, roster TEXT NOT NULL,
                    issued TEXT NOT NULL, body BLOB NOT NULL,
                    PRIMARY KEY(league, roster, issued)) WITHOUT ROWID;
                  CREATE TABLE publication_identity (
                    league TEXT NOT NULL, roster TEXT NOT NULL,
                    issued TEXT NOT NULL, body_sha256 TEXT NOT NULL,
                    issued_at_canonical TEXT NOT NULL,
                    payload_issued_at TEXT, recorded_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'published',
                    PRIMARY KEY(league, roster, issued)) WITHOUT ROWID;
                """)
                issued = "2026-12-10T10:00:00Z"
                payload = {
                    "leagueId": LEAGUE, "rosterId": ROSTER,
                    "issuedAt": issued, "modelVersion": "m1",
                    "scoringVersion": "s1",
                    "scoringWeights": {"pts": 1.0},
                    "forecasts": {},
                }
                from .revision_store import publication_digest
                raw.execute(
                    "INSERT INTO snapshots VALUES (?,?,?,?)",
                    (LEAGUE, ROSTER, issued, service.pack(payload)))
                raw.execute(
                    "INSERT INTO publication_identity VALUES (?,?,?,?,?,?,?,?)",
                    (LEAGUE, ROSTER, issued, publication_digest(payload),
                     "2026-12-10T10:00:00+00:00", issued,
                     "2026-12-20T00:00:00+00:00", "published"))
                raw.commit()
            finally:
                raw.close()
            db = service.connect(path)
            try:
                rows = revision_store.publication_identity_rows(
                    db, league=LEAGUE, roster=ROSTER)
                self.assertEqual(len(rows), 1)
                self.assertIsNone(rows[0]["publishedAt"])
                self.assertFalse(rows[0]["availabilityVerified"])
                index = revision_store.snapshot_availability_index(
                    db, league=LEAGUE, roster=ROSTER)
                availability = index.resolve(LEAGUE, ROSTER, issued)
                self.assertFalse(availability["availabilityVerified"])
                self.assertTrue(availability["legacy"])
                self.assertIsNone(availability["publishedAt"])
                # The old recordedAt (Dec 20) is NOT promoted as physical
                # availability; legacy fallback remains the issued cutoff.
                self.assertEqual(availability["availableAt"],
                                 "2026-12-10T10:00:00+00:00")
                ok, reason = revision_store.snapshot_available_at(
                    availability, "2026-12-10T12:00:00+00:00")
                self.assertTrue(ok)
                self.assertIsNone(reason)
                self.assertEqual(
                    service.snapshot(db, LEAGUE, ROSTER)["issuedAt"], issued)
            finally:
                db.close()

    def test_restored_legacy_database_reads_stay_compatible_and_unpromoted(self):
        backup = (
            Path(__file__).resolve().parents[4] / "data" / "backups" /
            "player-projections-main-backup-20261221-022627.sqlite3")
        if not backup.is_file():
            self.skipTest("retained restored-database backup unavailable")
        with TemporaryDirectory() as tmp:
            copy_path = Path(tmp) / "restored.sqlite3"
            shutil.copyfile(backup, copy_path)
            db = service.connect(copy_path)
            try:
                leagues = db.execute(
                    "SELECT DISTINCT league, roster FROM snapshots").fetchall()
                self.assertTrue(leagues)
                rows = revision_store.publication_identity_rows(db)
                self.assertTrue(rows)
                self.assertTrue(all(row["publishedAt"] is None for row in rows))
                self.assertTrue(all(not row["availabilityVerified"]
                                    for row in rows))
                self.assertTrue(all(row["legacy"] for row in rows))
                league, roster = leagues[0]
                expected = db.execute(
                    "SELECT MAX(issued) FROM snapshots WHERE league=? AND roster=?",
                    (league, roster)).fetchone()[0]
                snap = service.snapshot(db, league, roster)
                # Backward-compatible read: original payload shape is preserved
                # and the legacy fallback still resolves the latest revision.
                self.assertNotIn("publication", snap)
                self.assertEqual(snap.get("issuedAt", expected), expected)
            finally:
                db.close()

    def test_live_backdated_refresh_uses_actual_source_observation_times(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "live.sqlite3")
            try:
                fixture = build_refresh_fixture(db)
                schedule = unpack(db.execute(
                    "SELECT body FROM inputs WHERE name='schedule'"
                ).fetchone()[0])[0]
                archive_dir = Path(tmp) / "empty-archive"
                archive_dir.mkdir()
                captured_injuries = []

                def injury_fetch(*args, **kwargs):
                    captured_injuries.append(kwargs.get("observed_at"))
                    raise OSError("synthetic unavailable report")

                def http_json(url):
                    if "scheduleLeague" in url:
                        return schedule
                    return {}

                fitted = dict(FITTED)
                first_times = [
                    "2026-12-26T12:00:00+00:00",
                    "2026-12-26T12:00:05+00:00",
                    "2026-12-26T12:00:10+00:00",
                    "2026-12-26T12:00:15+00:00",
                    "2026-12-26T12:00:20+00:00",
                    "2026-12-26T12:00:25+00:00",
                ]
                with mock.patch.object(
                        sources, "league_inputs",
                        return_value=(fixture["settings"], fixture["rosters"],
                                      fixture["directory"], "owner1")), \
                        mock.patch.object(
                            sources, "player_directory",
                            return_value={PLAYER_ID: "Test Player"}), \
                        mock.patch.object(
                            sources, "build_identity",
                            return_value=(fixture["people"],
                                          fixture["bySleeper"])), \
                        mock.patch.object(sources, "http_json",
                                          side_effect=http_json), \
                        mock.patch.object(sources, "latest_injuries",
                                          side_effect=injury_fetch), \
                        mock.patch.object(calibration, "fit_release",
                                          mock.Mock(return_value=fitted)), \
                        service.simulated_clock(_clock(first_times)):
                    result = service.refresh(
                        db, LEAGUE, "tester", offline=False, roster=ROSTER,
                        now=service.ts("2026-12-10T18:00:00+00:00"),
                        archive_dir=archive_dir)
                pub = result["publication"]
                self.assertEqual(pub["modelCutoffAt"], ISSUE_SECOND)
                self.assertEqual(pub["requestStartedAt"],
                                 "2026-12-26T12:00:00+00:00")
                self.assertEqual(pub["observedAt"],
                                 "2026-12-26T12:00:15+00:00")
                self.assertEqual(pub["computedAt"],
                                 "2026-12-26T12:00:20+00:00")
                self.assertEqual(pub["publishedAt"],
                                 "2026-12-26T12:00:25+00:00")
                self.assertEqual(result["issuedAt"], ISSUE_SECOND)
                self.assertEqual(result["sources"]["sleeper"]["fetchedAt"],
                                 "2026-12-26T12:00:05+00:00")
                self.assertEqual(result["sources"]["sleeper"]["observedAt"],
                                 "2026-12-26T12:00:05+00:00")
                self.assertEqual(result["sources"]["schedule"]["fetchedAt"],
                                 "2026-12-26T12:00:10+00:00")
                self.assertEqual(result["sources"]["schedule"]["observedAt"],
                                 "2026-12-26T12:00:10+00:00")
                self.assertEqual(len(captured_injuries), 1)
                self.assertEqual(
                    captured_injuries[0],
                    service.ts("2026-12-26T12:00:15+00:00"))
                self.assertEqual(
                    pub["sourceObservations"],
                    {"sleeper": "2026-12-26T12:00:05+00:00",
                     "schedule": "2026-12-26T12:00:10+00:00",
                     "injuries": "2026-12-26T12:00:15+00:00"})
                # The model/data cutoff remains the requested backdated value.
                stored_body = db.execute(
                    "SELECT body FROM snapshots WHERE issued=?",
                    (ISSUE_SECOND,)).fetchone()[0]
                row = unpack(stored_body)["forecasts"][PLAYER_ID][0]
                self.assertEqual(row["issuedAt"], ISSUE_SECOND)

                # A same-cutoff retry with later observation times is still an
                # idempotent publication of the same immutable payload.
                retry_times = [
                    "2026-12-26T13:00:00+00:00",
                    "2026-12-26T13:00:05+00:00",
                    "2026-12-26T13:00:10+00:00",
                    "2026-12-26T13:00:15+00:00",
                ]
                with mock.patch.object(
                        sources, "league_inputs",
                        return_value=(fixture["settings"], fixture["rosters"],
                                      fixture["directory"], "owner1")), \
                        mock.patch.object(
                            sources, "player_directory",
                            return_value={PLAYER_ID: "Test Player"}), \
                        mock.patch.object(
                            sources, "build_identity",
                            return_value=(fixture["people"],
                                          fixture["bySleeper"])), \
                        mock.patch.object(sources, "http_json",
                                          side_effect=http_json), \
                        mock.patch.object(sources, "latest_injuries",
                                          side_effect=injury_fetch), \
                        mock.patch.object(calibration, "fit_release",
                                          mock.Mock(return_value=fitted)), \
                        service.simulated_clock(_clock(retry_times)):
                    retry = service.refresh(
                        db, LEAGUE, "tester", offline=False, roster=ROSTER,
                        now=service.ts("2026-12-10T18:00:00+00:00"),
                        archive_dir=archive_dir)
                self.assertEqual(retry["publication"]["publishedAt"],
                                 "2026-12-26T12:00:25+00:00")
                self.assertEqual(
                    db.execute("SELECT body FROM snapshots WHERE issued=?",
                               (ISSUE_SECOND,)).fetchone()[0],
                    stored_body)
                self.assertEqual(len(revision_store.publication_identity_rows(
                    db, league=LEAGUE, roster=ROSTER)), 1)
                self.assertEqual(
                    len(revision_store.publication_conflicts(db)), 0)
            finally:
                db.close()


class CommitFailureRetryTest(unittest.TestCase):
    def test_commit_failure_leaves_no_partial_publication_and_retry_succeeds(self):
        class FailingCommit:
            def __init__(self, connection):
                self._connection = connection
                self.fail_next = True

            def __getattr__(self, name):
                return getattr(self._connection, name)

            def commit(self):
                if self.fail_next:
                    self.fail_next = False
                    raise sqlite3.OperationalError(
                        "simulated commit failure")
                return self._connection.commit()

            def rollback(self):
                return self._connection.rollback()

        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "commit.sqlite3")
            try:
                fixture = build_refresh_fixture(db)
                fitted = dict(FITTED, through=fixture["coverage"])
                proxy = FailingCommit(db)
                with mock.patch.object(
                        sources, "league_inputs",
                        return_value=(fixture["settings"], fixture["rosters"],
                                      fixture["directory"], "owner1")), \
                        mock.patch.object(sources, "player_directory",
                                          return_value={PLAYER_ID: "Test Player"}), \
                        mock.patch.object(sources, "build_identity",
                                          return_value=(fixture["people"],
                                                        fixture["bySleeper"])), \
                        mock.patch.object(calibration, "fit_release",
                                          mock.Mock(return_value=fitted)), \
                        service.simulated_clock(_clock([
                            "2026-12-10T18:00:00+00:00",
                            "2026-12-10T18:00:20+00:00",
                            "2026-12-10T18:00:30+00:00"])):
                    with self.assertRaises(sqlite3.OperationalError):
                        service._refresh(
                            proxy, LEAGUE, "tester", offline=True,
                            archive_dir=None, pdf=None, roster=ROSTER,
                            now=service.ts(ISSUE_SECOND),
                            retention_days=None)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM snapshots").fetchone()[0], 0)
                self.assertEqual(revision_store.publication_identity_rows(
                    db, league=LEAGUE, roster=ROSTER), [])
                self.assertEqual(
                    len(revision_store.publication_conflicts(db)), 0)

                # Retry publishes cleanly with a fresh publication time.
                with mock.patch.object(
                        sources, "league_inputs",
                        return_value=(fixture["settings"], fixture["rosters"],
                                      fixture["directory"], "owner1")), \
                        mock.patch.object(sources, "player_directory",
                                          return_value={PLAYER_ID: "Test Player"}), \
                        mock.patch.object(sources, "build_identity",
                                          return_value=(fixture["people"],
                                                        fixture["bySleeper"])), \
                        mock.patch.object(calibration, "fit_release",
                                          mock.Mock(return_value=fitted)), \
                        service.simulated_clock(_clock([
                            "2026-12-10T18:01:00+00:00",
                            "2026-12-10T18:01:20+00:00",
                            "2026-12-10T18:01:30+00:00"])):
                    result = service._refresh(
                        proxy, LEAGUE, "tester", offline=True,
                        archive_dir=None, pdf=None, roster=ROSTER,
                        now=service.ts(ISSUE_SECOND), retention_days=None)
                self.assertEqual(result["issuedAt"], ISSUE_SECOND)
                self.assertEqual(result["publication"]["publishedAt"],
                                 "2026-12-10T18:01:30+00:00")
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM snapshots").fetchone()[0], 1)
                self.assertEqual(len(revision_store.publication_identity_rows(
                    db, league=LEAGUE, roster=ROSTER)), 1)
            finally:
                db.close()


class AvailabilityBoundaryAndConsumersTest(unittest.TestCase):
    def test_availability_boundaries_for_scan_and_lock_in_selection(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "boundary.sqlite3")
            try:
                fixture = build_refresh_fixture(db)
                _add_final_902(db)
                _offline_refresh(
                    db, fixture, ISSUE_FIRST,
                    ["2026-12-10T17:00:00+00:00",
                     "2026-12-10T17:00:05+00:00",
                     "2026-12-10T17:00:10+00:00"])
                # Published 18:36, before the 00:30 tipoff: a valid pretip
                # revision only once its durable publication instant arrives.
                second = _offline_refresh(
                    db, fixture, ISSUE_SECOND,
                    ["2026-12-10T18:00:00+00:00",
                     "2026-12-10T18:35:00+00:00",
                     "2026-12-10T18:36:00+00:00"])
                self.assertEqual(second["publication"]["publishedAt"],
                                 "2026-12-10T18:36:00+00:00")
                self.assertLess(second["publication"]["publishedAt"],
                                TIPOFF_902)

                # One second before publication the evaluation scan excludes
                # the second revision by availability (not by tipoff).
                _candidates, before_counts = scorecard._scan_snapshots(
                    db, LEAGUE, ROSTER,
                    as_of="2026-12-10T18:35:59+00:00")
                self.assertEqual(before_counts.get("availabilityExcluded"), 1)
                self.assertEqual(
                    before_counts["exclusionReasons"].get(
                        "not_published_at_evaluation_cutoff"), 1)
                self.assertNotIn(
                    "published_at_or_after_tipoff",
                    before_counts["exclusionReasons"])
                # At publication it is an ordinary available pretip revision.
                _candidates, at_counts = scorecard._scan_snapshots(
                    db, LEAGUE, ROSTER,
                    as_of="2026-12-10T18:36:00+00:00")
                self.assertEqual(at_counts.get("availabilityExcluded", 0), 0)
                self.assertNotIn(
                    "not_published_at_evaluation_cutoff",
                    at_counts["exclusionReasons"])

                # Implicit Lock-In selection follows the same boundary.
                before = lock_in.record(
                    db, league=LEAGUE, roster=ROSTER, player=PLAYER_ID,
                    week=8, decision_at="2026-12-10T18:35:59+00:00",
                    score_to_beat=20, game_ids=GAME_ID,
                    now="2026-12-10T18:35:59+00:00")
                self.assertEqual(before["forecastIssuedAt"], ISSUE_FIRST)
                at = lock_in.record(
                    db, league=LEAGUE, roster=ROSTER, player=PLAYER_ID,
                    week=8, decision_at="2026-12-10T18:36:00+00:00",
                    score_to_beat=21, game_ids=GAME_ID,
                    now="2026-12-10T18:36:00+00:00")
                self.assertEqual(at["forecastIssuedAt"], ISSUE_SECOND)

                # A historical scorecard evaluation cutoff before publication
                # excludes the persisted compact input by availability; once
                # the cutoff reaches publication no availability exclusion is
                # applied.
                pre_update = scorecard.update_scorecard(
                    db, LEAGUE,
                    now=service.ts("2026-12-12T12:00:00+00:00"),
                    availability_cutoff="2026-12-10T18:35:59+00:00")
                self.assertEqual(
                    pre_update.get("availabilityExcludedByReason"), {
                        "not_published_at_evaluation_cutoff": 1})
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM scorecard_records "
                        "WHERE issued_at=?", (ISSUE_SECOND,)).fetchone()[0], 0)
                post_update = scorecard.update_scorecard(
                    db, LEAGUE,
                    now=service.ts("2026-12-12T12:00:00+00:00"),
                    availability_cutoff="2026-12-12T12:00:00+00:00")
                self.assertEqual(
                    post_update.get("availabilityExcludedByReason", {}), {})
            finally:
                db.close()

    def test_weekly_gate_rejects_baseline_snapshot_not_published_at_decision(self):
        # Reuses the C04 synthetic weekly-gate fixture (contract fixture only).
        from .test_c04_weekly_gate_binding import (
            STAMP as weekly_stamp,
            _refresh_fixture as refresh_weekly_fixture,
            make_fixture as make_weekly_fixture,
        )
        with TemporaryDirectory() as tmp:
            for name, published_at, expected_usable in (
                    ("late", "2026-12-10T13:00:00+00:00", 0),
                    ("control", "2026-12-10T11:55:00+00:00", 1)):
                fixture = make_weekly_fixture(Path(tmp) / name)
                db = service.connect(fixture["dbPath"])
                try:
                    revision_store.record_publication_identity(
                        db, league="1", roster="7", issued=weekly_stamp,
                        payload=fixture["snapshot"],
                        payload_issued_at=weekly_stamp,
                        model_cutoff_at=weekly_stamp,
                        request_started_at="2026-12-10T09:55:00+00:00",
                        computed_at="2026-12-10T12:30:00+00:00",
                        observed_at="2026-12-10T12:20:00+00:00",
                        published_at=published_at,
                        availability_basis=revision_store.AVAILABILITY_DURABLE,
                        availability_verified=True, legacy=False)
                    db.commit()
                finally:
                    db.close()
                refresh_weekly_fixture(fixture)
                resolution = weekly_gate.resolve_reference_manifest(
                    fixture["manifest"], evidence_kind="synthetic_fixture",
                    base_dir=fixture["tmp"])
                self.assertEqual(
                    resolution.get("usableEvents"), expected_usable)
                if expected_usable:
                    self.assertEqual(resolution.get("rejected"), [])
                    continue
                reasons = [
                    reason for item in resolution.get("rejected") or []
                    for reason in item.get("reasons") or []]
                self.assertIn(
                    "baseline_snapshot_not_published_at_decision", reasons)
                # The Cascade also surfaces the lock-in finalize guard.
                self.assertIn(
                    "grade_resolution_error:FORECAST_NOT_PUBLISHED_AT_DECISION",
                    reasons)
                self.assertEqual(
                    resolution.get("canonicalEvents") or [], [])

    def test_lead_fit_ledger_excludes_late_publication_from_pretip_rows(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "ledger.sqlite3")
            try:
                def _insert(issued, published_at, forecast_id):
                    payload = {
                        "leagueId": LEAGUE, "rosterId": ROSTER,
                        "issuedAt": issued, "modelVersion": "m1",
                        "scoringVersion": "s1",
                        "scoringWeights": {"pts": 1.0}, "season": "2026",
                        "people": {PLAYER_ID: {
                            "id": PLAYER_ID, "name": "Test Player"}},
                        "roster": [{"playerId": PLAYER_ID}],
                        "forecasts": {PLAYER_ID: [{
                            "gameId": GAME_ID, "date": "2026-12-11",
                            "week": 8, "issuedAt": issued,
                            "tipoff": TIPOFF_902,
                            "forecastBasis": "assumes_playing",
                            "forecastId": forecast_id,
                            "_draws": [10.0, 15.0, 20.0, 25.0],
                        }]},
                    }
                    db.execute(
                        "INSERT INTO snapshots VALUES (?,?,?,?)",
                        (LEAGUE, ROSTER, issued, service.pack(payload)))
                    revision_store.record_publication_identity(
                        db, league=LEAGUE, roster=ROSTER, issued=issued,
                        payload=payload, payload_issued_at=issued,
                        model_cutoff_at=issued,
                        request_started_at="2026-12-10T09:55:00+00:00",
                        computed_at=published_at, observed_at=published_at,
                        published_at=published_at,
                        availability_basis=revision_store.AVAILABILITY_DURABLE,
                        availability_verified=True, legacy=False)

                _insert(ISSUE_FIRST, "2026-12-10T17:00:10+00:00", "early")
                _insert(ISSUE_SECOND, "2026-12-11T00:36:00+00:00", "late")
                db.commit()
                ledger = lead_fit_evidence.build_lead_fit_ledger_from_db(
                    db, LEAGUE, model_version="m1", scoring_version="s1",
                    fit_cutoff="2026-12-01T00:00:00+00:00",
                    available_at="2026-12-12T00:00:00+00:00",
                    scoring_weights={"pts": 1.0}, roster=ROSTER,
                    validation_mode="contract_fixture")
                pre = ledger.get("preLedgerCounts") or {}
                self.assertEqual(pre.get("revisionCount"), 2)
                self.assertEqual(pre.get("latePublicationExcluded"), 1)
                self.assertEqual(pre.get("missingOutcome"), 1)
                # Only the legitimately available pretip revision becomes a
                # ledger input row; the late publication never reaches it.
                self.assertEqual(
                    ledger.get("counts", {}).get("inputRows"), 1)
                entries = ledger.get("entries") or []
                self.assertTrue(entries)
                self.assertEqual(
                    {entry.get("issuedAt") for entry in entries},
                    {ISSUE_FIRST})
                self.assertEqual(
                    {entry.get("forecastId") for entry in entries},
                    {"early"})
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
