"""Offline acceptance tests for A13b durable feature revisions.

These tests use only temporary SQLite databases and synthetic feature rows;
no network access, raw PBP persistence, or modifications to the shared
baseline database occur.
"""
import copy
import gzip
import hashlib
import json
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from fantasy_projections import advanced_stats as adv
from fantasy_projections import closing
from fantasy_projections import feature_revisions as fr
from fantasy_projections import opportunities
from fantasy_projections import replay_origin
from fantasy_projections import service


def _opportunity_feature(game="g1", team="LAL", opponent="DEN",
                         day="2026-12-01", live=10.0, near=20.0, **more):
    feature = {
        "featureVersion": opportunities.FEATURE_VERSION,
        "source": opportunities.SOURCE,
        "game": game, "team": team, "opponent": opponent,
        "date": day, "observedDate": day,
        "computedAt": "2026-12-20T00:00:00+00:00",
        "liveBallTurnoversCommittedPer100": live,
        "opponentLiveBallTurnoversPer100": live,
        "nearRimFgaPer100": near,
        "opponentNearRimFgaPer100": near,
        "teamPossessions": 100.0,
    }
    feature.update(more)
    return feature


def _advanced_player_feature(game="ag1", player="p1", day="2026-12-10",
                             usage=15.0, **more):
    feature = {
        "featureVersion": adv.FEATURE_VERSION, "rowType": "playerGame",
        "provider": adv.PROVIDER, "source": adv.SOURCE,
        "sourceRevision": "synthetic-v1",
        "game": game, "player": player, "team": "DEN", "opponent": "LAL",
        "observationDate": day, "season": 2027,
        "units": "percent/per36/per100",
        "denominators": {"minutes": 30.0, "pbpFga": 10.0},
        "providerAvailability": {"llimllib": True, "ramiroPbp": True,
                                 "ramiroPossessions": True},
        "values": {"usgPct": usage, "minutes": 30.0, "fga": 10.0},
        "missingFields": [], "unavailableFields": [], "imputedFields": [],
    }
    feature.update(more)
    return feature


def _advanced_team_feature(game="ag1", team="DEN", day="2026-12-10",
                           pace=100.0, **more):
    feature = {
        "featureVersion": adv.FEATURE_VERSION, "rowType": "teamGame",
        "provider": adv.PROVIDER, "source": adv.SOURCE,
        "sourceRevision": "synthetic-v1",
        "game": game, "team": team, "opponent": "LAL",
        "observationDate": day, "season": 2027,
        "units": "team per-game, pace, ratings, and per-100-team-possession rates",
        "denominators": {"teamPossessions": 100.0, "minutes": 240.0},
        "providerAvailability": {"llimllib": True, "ramiroPbp": True,
                                 "ramiroPossessions": True},
        "values": {"pace": pace, "teamPossessions": 100.0},
        "missingFields": [], "unavailableFields": [], "imputedFields": [],
    }
    feature.update(more)
    return feature


def _closing_feature(game="0022600001", status="reconciled", day="2026-12-01"):
    return {
        "game": game, "featureVersion": closing.CLOSING_FEATURE_VERSION,
        "date": day, "season": 2027, "status": status,
        "reason": None if status == "reconciled" else "event_box_score_mismatch",
        "branch": "close" if status == "reconciled" else None,
        "source": closing.CLOSING_SOURCE,
        "close": status == "reconciled", "overtime": False,
        "zeroMinutePlayers": 1, "closingPlayers": 2,
        "gameReasons": [] if status == "reconciled" else ["event_box_score_mismatch"],
    }


class FeatureRevisionTest(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._temp.name)

    def tearDown(self):
        self._temp.cleanup()

    def _db(self, name="features.db"):
        return service.connect(self.tmp / name)

    def test_fixture_manifest_matches_contract_versions_and_expected_as_of(self):
        fixture_path = (Path(__file__).parent / "fixtures" /
                        "a13b_feature_revisions_correction_fixture.json")
        fixture = json.loads(fixture_path.read_text())
        self.assertEqual(fixture["fixtureVersion"],
                         "a13b-feature-revisions-fixture-1")
        self.assertEqual(fixture["contractVersion"], fr.CONTRACT_VERSION)
        self.assertTrue(fixture["syntheticOnly"])
        self.assertTrue(fixture["notRealEvidence"])
        cases = fixture["cases"]
        for name in ("opportunityCorrection", "advancedUsageCorrection",
                     "lateClosingCorrection", "backdatedAndConflict"):
            self.assertIn(name, cases)
        db = self._db("fixture.db")
        try:
            opp_case = cases["opportunityCorrection"]
            v1 = _opportunity_feature(
                game=opp_case["game"], team=opp_case["subject"],
                availableFrom=opp_case["v1"]["availableFrom"],
                live=opp_case["v1"]["liveBallTurnoversCommittedPer100"])
            v2 = _opportunity_feature(
                game=opp_case["game"], team=opp_case["subject"],
                availableFrom=opp_case["v2"]["availableFrom"],
                live=opp_case["v2"]["liveBallTurnoversCommittedPer100"])
            opportunities.store_features(db, [v1, v2])
            for check in opp_case["asOf"]:
                loaded = opportunities.load_features(
                    db, as_of=check["at"], team=opp_case["subject"])
                self.assertEqual(loaded[0]["game"], check["expectedGame"])
                self.assertEqual(
                    loaded[0]["liveBallTurnoversCommittedPer100"],
                    check["expectedLiveBallTurnoversCommittedPer100"])
            history = opportunities.load_feature_history(
                db, opp_case["game"], opp_case["subject"])
            self.assertEqual(
                [[h["availableFrom"], h["availableUntil"]] for h in history],
                opp_case["expectedHistoryIntervals"])
            self.assertTrue(history[0]["retrospectiveApproximation"])
            self.assertEqual(history[0]["availableBasis"],
                             fixture["availabilityLabels"]["proxy"]["availableBasis"])
            self.assertFalse(history[1]["retrospectiveApproximation"])
            closing_case = cases["lateClosingCorrection"]
            for version in closing_case["versions"]:
                service._save_closing_evidence(
                    db, [_closing_feature(
                        game=closing_case["game"], status=version["status"],
                        day="2026-12-01")], version["availableFrom"])
            db.commit()
            for check in closing_case["asOf"]:
                rec = service.load_closing_evidence(
                    db, game=closing_case["game"], as_of=check["at"])
                self.assertEqual(rec["body"]["status"],
                                 check["expectedStatus"])
        finally:
            db.close()

    def test_opportunity_v1_remains_visible_before_v2_and_history_intervals(self):
        db = self._db("opp.db")
        try:
            v1 = _opportunity_feature(
                availableFrom="2026-12-02T12:00:00+00:00", live=10.0)
            v2 = _opportunity_feature(
                availableFrom="2026-12-05T12:00:00+00:00", live=30.0)
            opportunities.store_features(db, [v1])
            self.assertEqual(
                [f["game"] for f in opportunities.load_features(
                    db, as_of="2026-12-03T00:00:00+00:00")], ["g1"])
            opportunities.store_features(db, [v2])
            # The later correction must not erase v1 from earlier as-of reads.
            early = opportunities.load_features(
                db, as_of="2026-12-03T00:00:00+00:00")
            self.assertEqual([f["game"] for f in early], ["g1"])
            self.assertEqual(early[0]["liveBallTurnoversCommittedPer100"], 10.0)
            late = opportunities.load_features(
                db, as_of="2026-12-06T00:00:00+00:00")
            self.assertEqual(late[0]["liveBallTurnoversCommittedPer100"], 30.0)
            # Legacy single-row table remains the current newest version.
            rows = db.execute(
                "SELECT available_from FROM opportunity_features").fetchall()
            self.assertEqual(rows, [("2026-12-05T12:00:00+00:00",)])
            history = opportunities.load_feature_history(db, "g1", "LAL")
            self.assertEqual(len(history), 2)
            self.assertEqual(history[0]["availableFrom"],
                             "2026-12-02T12:00:00+00:00")
            self.assertEqual(history[0]["availableUntil"],
                             "2026-12-05T12:00:00+00:00")
            self.assertTrue(history[0]["retrospectiveApproximation"])
            self.assertEqual(history[0]["evidenceQuality"],
                             "date_level_approximation")
            self.assertEqual(history[1]["availableFrom"],
                             "2026-12-05T12:00:00+00:00")
            self.assertIsNone(history[1]["availableUntil"])
            self.assertFalse(history[1]["retrospectiveApproximation"])
            before = opportunities.resolve_feature(
                db, "g1", "LAL", as_of="2026-12-03T00:00:00+00:00")
            self.assertEqual(before["status"], fr.STATUS_AVAILABLE)
            self.assertEqual(before["body"]["liveBallTurnoversCommittedPer100"], 10.0)
            self.assertEqual(
                before["body"]["revisionId"], history[0]["revisionId"])
        finally:
            db.close()

    def test_advanced_player_and_team_usage_15_before_later_30(self):
        db = self._db("adv.db")
        try:
            # Direct store without availableFrom (the original audit defect):
            # v1 gets the next-day proxy and v2's later observation stays later.
            v1 = _advanced_player_feature(
                observedAt="2026-12-11T12:00:00+00:00", usage=15.0)
            v2 = _advanced_player_feature(
                observedAt="2026-12-13T12:00:00+00:00", usage=30.0)
            adv.store_player_features(db, [v1])
            self.assertEqual(
                [r["values"]["usgPct"] for r in adv.load_player_features(
                    db, as_of="2026-12-12T00:00:00+00:00", player="p1")], [15.0])
            adv.store_player_features(db, [v2])
            before = adv.load_player_features(
                db, as_of="2026-12-12T00:00:00+00:00", player="p1")
            after = adv.load_player_features(
                db, as_of="2026-12-14T00:00:00+00:00", player="p1")
            self.assertEqual([r["values"]["usgPct"] for r in before], [15.0])
            self.assertEqual([r["values"]["usgPct"] for r in after], [30.0])
            self.assertEqual(
                before[0]["availableFrom"], "2026-12-11T12:00:00+00:00")
            self.assertEqual(
                after[0]["availableFrom"], "2026-12-13T12:00:00+00:00")
            self.assertTrue(before[0]["retrospectiveApproximation"])
            self.assertFalse(after[0]["retrospectiveApproximation"])
            rows = db.execute(
                "SELECT available_from FROM player_advanced_features "
                "WHERE game='ag1' AND player='p1' ORDER BY available_from").fetchall()
            self.assertEqual(rows, [("2026-12-11T12:00:00+00:00",),
                                    ("2026-12-13T12:00:00+00:00",)])
            hist = adv.load_player_feature_history(db, "ag1", "p1")
            self.assertEqual(len(hist), 2)

            # Team advanced features follow the same nonoverlapping intervals.
            t1 = _advanced_team_feature(
                observedAt="2026-12-11T12:00:00+00:00", pace=98.0)
            t2 = _advanced_team_feature(
                observedAt="2026-12-13T12:00:00+00:00", pace=104.0)
            adv.store_team_features(db, [t1])
            adv.store_team_features(db, [t2])
            early_team = adv.load_team_features(
                db, as_of="2026-12-12T00:00:00+00:00", team="DEN")
            late_team = adv.load_team_features(
                db, as_of="2026-12-14T00:00:00+00:00", team="DEN")
            self.assertEqual(early_team[0]["values"]["pace"], 98.0)
            self.assertEqual(late_team[0]["values"]["pace"], 104.0)
        finally:
            db.close()

    def test_late_closing_correction_is_append_only_and_audit_consistent(self):
        db = self._db("closing.db")
        try:
            t1 = "2026-12-02T02:15:00+00:00"
            t2 = "2026-12-03T02:15:00+00:00"
            t3 = "2026-12-04T02:15:00+00:00"
            service._save_closing_evidence(
                db, [_closing_feature(status="reconciled")], t1)
            db.commit()
            service._save_closing_evidence(
                db, [_closing_feature(status="rejected")], t2)
            db.commit()
            as_of_before = service.load_closing_evidence(
                db, game="0022600001", as_of="2026-12-02T12:00:00+00:00")
            as_of_after = service.load_closing_evidence(
                db, game="0022600001", as_of="2026-12-03T12:00:00+00:00")
            self.assertEqual(as_of_before["body"]["status"], "reconciled")
            self.assertEqual(as_of_after["body"]["status"], "rejected")
            # Latest import restores reconciled; legacy table keeps one current row.
            service._save_closing_evidence(
                db, [_closing_feature(status="reconciled")], t3)
            db.commit()
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM closing_evidence").fetchone()[0], 1)
            current_body = service.unpack(db.execute(
                "SELECT body FROM closing_evidence WHERE game='0022600001'"
            ).fetchone()[0])
            self.assertEqual(current_body["status"], "reconciled")
            self.assertEqual(current_body["availableFrom"], t3)
            history = service.closing_evidence_history(db, "0022600001")
            self.assertEqual([h["body"]["status"] for h in history],
                             ["reconciled", "rejected", "reconciled"])
            self.assertEqual([h["availableFrom"] for h in history], [t1, t2, t3])
            self.assertEqual(history[0]["availableUntil"], t2)
            self.assertEqual(history[1]["availableUntil"], t3)
            again = service.load_closing_evidence(
                db, game="0022600001", as_of="2026-12-03T12:00:00+00:00")
            self.assertEqual(again["body"]["status"], "rejected")
            audit = service.closing_audit(db)
            self.assertEqual(audit["evidence"]["statusCounts"], {"reconciled": 1})
            self.assertEqual(audit["evidence"]["rows"], 1)
            self.assertIn("featureRevisions", audit)
            # Repeating the identical current core at a new timestamp is
            # skipped as unchanged (no redundant revision).
            service._save_closing_evidence(
                db, [_closing_feature(status="reconciled")],
                "2026-12-05T02:15:00+00:00")
            db.commit()
            self.assertEqual(len(service.closing_evidence_history(
                db, "0022600001")), 3)
        finally:
            db.close()

    def test_same_timestamp_conflict_utc_equivalence_and_idempotence(self):
        db = self._db("conflict.db")
        try:
            base = _advanced_player_feature(
                availableFrom="2026-12-11T12:00:00+00:00",
                observedAt="2026-12-11T12:00:00+00:00", usage=15.0)
            adv.store_player_features(db, [base])
            # Equivalent UTC spellings are identical bodies/instants.
            same = copy.deepcopy(base)
            same["availableFrom"] = "2026-12-11T07:00:00-05:00"
            same["observedAt"] = "2026-12-11T12:00:00Z"
            adv.store_player_features(db, [same])
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM player_advanced_features").fetchone()[0], 1)
            self.assertEqual(len(adv.load_player_feature_history(db, "ag1", "p1")), 1)
            # Re-import with only computed/observed trace time changed is
            # idempotent: content/timestamp identity is unchanged.
            reimport = copy.deepcopy(base)
            reimport["computedAt"] = "2026-12-20T05:00:00+00:00"
            reimport["observedAt"] = "2026-12-20T05:00:00+00:00"
            adv.store_player_features(db, [reimport])
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM player_advanced_features").fetchone()[0], 1)
            # Differing body at the same canonical instant is rejected, audited,
            # and never overwrites issued evidence.
            conflict = copy.deepcopy(base)
            conflict["availableFrom"] = "2026-12-11T07:00:00-05:00"
            conflict["values"]["usgPct"] = 99.0
            with self.assertRaises(fr.FeatureRevisionConflictError):
                adv.store_player_features(db, [conflict])
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM feature_revision_conflicts").fetchone()[0], 1)
            audit_row = db.execute(
                "SELECT kind,known_from,existing_body,incoming_body,resolution "
                "FROM feature_revision_conflicts").fetchone()
            self.assertEqual(audit_row[0], fr.ADVANCED_PLAYER)
            self.assertEqual(audit_row[1], "2026-12-11T12:00:00+00:00")
            self.assertIsNotNone(audit_row[2])
            self.assertIsNotNone(audit_row[3])
            self.assertEqual(audit_row[4], "rejected_same_timestamp_conflict")
            loaded = adv.load_player_features(
                db, as_of="2026-12-12T00:00:00+00:00", player="p1")
            self.assertEqual(loaded[0]["values"]["usgPct"], 15.0)
            hist = adv.load_player_feature_history(db, "ag1", "p1")
            self.assertEqual(len(hist), 1)

            # Duplicate item keys with differing bodies in one batch reject.
            one = _opportunity_feature(
                game="batch", availableFrom="2026-12-03T12:00:00+00:00")
            two = _opportunity_feature(
                game="batch", availableFrom="2026-12-03T12:00:00+00:00", live=44.0)
            with self.assertRaises(fr.FeatureRevisionConflictError):
                opportunities.store_features(db, [one, two])
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM opportunity_features WHERE game='batch'"
            ).fetchone()[0], 0)
            self.assertGreaterEqual(db.execute(
                "SELECT COUNT(*) FROM feature_revision_conflicts "
                "WHERE resolution='rejected_batch_conflict'").fetchone()[0], 1)
        finally:
            db.close()

    def test_verified_and_unverified_backdated_vintages(self):
        db = self._db("backdated.db")
        try:
            newer = _opportunity_feature(
                availableFrom="2026-12-05T12:00:00+00:00", live=30.0)
            older = _opportunity_feature(
                availableFrom="2026-12-02T12:00:00+00:00", live=10.0)
            opportunities.store_features(db, [newer])
            # Unverified backdated import is rejected and audited; current
            # rows and earlier as-of remain untouched.
            with self.assertRaises(fr.FeatureBackdatedRevisionError):
                opportunities.store_features(db, [older])
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM feature_revision_rejections").fetchone()[0], 1)
            self.assertEqual(
                [f["liveBallTurnoversCommittedPer100"] for f in
                 opportunities.load_features(
                     db, as_of="2026-12-03T00:00:00+00:00")], [])
            self.assertEqual(db.execute(
                "SELECT available_from FROM opportunity_features").fetchall(),
                [("2026-12-05T12:00:00+00:00",)])
            # Verified backdated vintage fills the earlier interval without
            # replacing the newer current legacy row.
            opportunities.store_features(
                db, [older], verified_backdated=True)
            early = opportunities.load_features(
                db, as_of="2026-12-03T00:00:00+00:00")
            late = opportunities.load_features(
                db, as_of="2026-12-06T00:00:00+00:00")
            self.assertEqual([f["liveBallTurnoversCommittedPer100"] for f in early],
                             [10.0])
            self.assertEqual([f["liveBallTurnoversCommittedPer100"] for f in late],
                             [30.0])
            self.assertEqual(db.execute(
                "SELECT available_from FROM opportunity_features").fetchall(),
                [("2026-12-05T12:00:00+00:00",)])
            history = opportunities.load_feature_history(db, "g1", "LAL")
            self.assertEqual([h["availableFrom"] for h in history],
                             ["2026-12-02T12:00:00+00:00",
                              "2026-12-05T12:00:00+00:00"])
            self.assertTrue(history[0]["verifiedBackdated"])
            self.assertEqual(history[0]["evidenceQuality"],
                             "verified_source_artifact")
            self.assertFalse(history[0]["retrospectiveApproximation"])
            self.assertEqual(history[0]["availableUntil"],
                             "2026-12-05T12:00:00+00:00")
            # Verified source-name spelling is also accepted for an advanced
            # team backdated vintage.
            t_new = _advanced_team_feature(
                game="bt", availableFrom="2026-12-05T12:00:00+00:00", pace=104.0)
            t_old = _advanced_team_feature(
                game="bt", availableFrom="2026-12-02T12:00:00+00:00", pace=98.0)
            adv.store_team_features(db, [t_new])
            adv.store_team_features(
                db, [t_old], source="verified_source_vintage")
            self.assertEqual(adv.load_team_features(
                db, as_of="2026-12-03T00:00:00+00:00", team="DEN")[0]["values"]["pace"],
                98.0)
            self.assertEqual(adv.load_team_features(
                db, as_of="2026-12-06T00:00:00+00:00", team="DEN")[0]["values"]["pace"],
                104.0)
            self.assertEqual(fr.feature_history(
                db, fr.ADVANCED_TEAM, "bt", "DEN")[0]["verifiedBackdated"], True)
        finally:
            db.close()

    def test_migration_is_additive_idempotent_and_labels_legacy_evidence(self):
        path = self.tmp / "legacy.db"
        raw = sqlite3.connect(path)
        raw.executescript("""
          CREATE TABLE opportunity_features (
            game TEXT NOT NULL, team TEXT NOT NULL, date TEXT NOT NULL,
            feature_version TEXT NOT NULL, available_from TEXT NOT NULL,
            source TEXT NOT NULL, computed_at TEXT NOT NULL, body BLOB NOT NULL,
            PRIMARY KEY(game, team, feature_version)) WITHOUT ROWID;
          CREATE TABLE player_advanced_features (
            game TEXT NOT NULL, player TEXT NOT NULL, team TEXT NOT NULL,
            opponent TEXT NOT NULL, date TEXT NOT NULL, feature_version TEXT NOT NULL,
            available_from TEXT NOT NULL, source TEXT NOT NULL, computed_at TEXT NOT NULL,
            body BLOB NOT NULL, PRIMARY KEY(game, player, feature_version, available_from));
          CREATE TABLE closing_evidence (
            game TEXT NOT NULL, feature_version TEXT NOT NULL, date TEXT, season INTEGER,
            status TEXT NOT NULL, reason TEXT, branch TEXT, available_from TEXT NOT NULL,
            observed_at TEXT NOT NULL, source TEXT NOT NULL, body BLOB NOT NULL,
            PRIMARY KEY(game, feature_version)) WITHOUT ROWID;
          CREATE TABLE snapshots (league TEXT NOT NULL, roster TEXT NOT NULL,
            issued TEXT NOT NULL, body BLOB NOT NULL, PRIMARY KEY(league, roster, issued)) WITHOUT ROWID;
        """)
        legacy_feat = _opportunity_feature(
            live=10.0, availableFrom="2026-12-02T12:00:00+00:00")
        raw.execute(
            "INSERT INTO opportunity_features VALUES (?,?,?,?,?,?,?,?)",
            ("g1", "LAL", "2026-12-01", opportunities.FEATURE_VERSION,
             "2026-12-02T12:00:00+00:00", opportunities.SOURCE,
             "2026-12-20T00:00:00+00:00", opportunities._pack(legacy_feat)))
        legacy_adv = _advanced_player_feature(
            observedAt="2026-12-20T00:00:00+00:00", usage=15.0,
            availableFrom="2026-12-11T12:00:00+00:00")
        raw.execute(
            "INSERT INTO player_advanced_features VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("ag1", "p1", "DEN", "LAL", "2026-12-10", adv.FEATURE_VERSION,
             "2026-12-11T12:00:00+00:00", adv.SOURCE,
             "2026-12-20T00:00:00+00:00", adv._pack_feature(legacy_adv)))
        legacy_closing = _closing_feature(status="reconciled")
        legacy_closing.update(observedAt="2026-12-02T00:00:00+00:00",
                              availableFrom="2026-12-02T00:00:00+00:00")
        raw.execute(
            "INSERT INTO closing_evidence VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("c1", closing.CLOSING_FEATURE_VERSION, "2026-12-01", 2027,
             "reconciled", None, "close", "2026-12-02T00:00:00+00:00",
             "2026-12-02T00:00:00+00:00", closing.CLOSING_SOURCE,
             gzip.compress(json.dumps(legacy_closing).encode(), mtime=0)))
        snapshot_body = gzip.compress(json.dumps(
            {"issuedAt": "2026-12-01T00:00:00+00:00", "forecasts": {}}).encode(),
            mtime=0)
        raw.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                    ("1", "1", "2026-12-01T00:00:00+00:00", snapshot_body))
        raw.commit()
        legacy_hash = hashlib.sha256(path.read_bytes()).hexdigest()

        first = fr.migrate(raw)
        self.assertTrue(first["applied"])
        self.assertEqual(first["details"]["legacyRows"], 3)
        self.assertEqual(raw.execute(
            "SELECT COUNT(*) FROM feature_revisions").fetchone()[0], 3)
        coverage_before = fr.coverage_report(raw)
        snapshot_after = raw.execute("SELECT body FROM snapshots").fetchone()[0]
        self.assertEqual(snapshot_after, snapshot_body)
        second = fr.migrate(raw)
        self.assertFalse(second["applied"])
        self.assertEqual(raw.execute(
            "SELECT COUNT(*) FROM feature_revisions").fetchone()[0], 3)
        self.assertEqual(fr.coverage_report(raw)["kinds"], coverage_before["kinds"])
        raw.close()
        self.assertNotEqual(legacy_hash, "")

        # Restored connection still reads legacy rows with explicit flags.
        restored = service.connect(path)
        try:
            opp = opportunities.load_features(
                restored, as_of="2026-12-02T12:00:00+00:00")[0]
            self.assertTrue(opp["legacyEvidence"])
            self.assertTrue(opp["retrospectiveApproximation"])
            self.assertEqual(opp["availabilityBasis"],
                             "next_day_default_proxy")
            self.assertEqual(opp["evidenceQuality"], "date_level_approximation")
            advrec = adv.load_player_features(
                restored, as_of="2026-12-11T12:00:00+00:00", player="p1")[0]
            self.assertTrue(advrec["legacyEvidence"])
            self.assertTrue(advrec["retrospectiveApproximation"])
            self.assertEqual(advrec["values"]["usgPct"], 15.0)
            close_rec = service.load_closing_evidence(
                restored, game="c1", as_of="2026-12-03T00:00:00+00:00")
            self.assertEqual(close_rec["status"], fr.STATUS_AVAILABLE)
            self.assertTrue(close_rec["body"]["legacyEvidence"])
            self.assertTrue(close_rec["body"]["retrospectiveApproximation"])
            self.assertEqual(restored.execute(
                "SELECT COUNT(*) FROM feature_revision_migrations").fetchone()[0], 1)
            # Historical/newer writes coexist after migration.
            newer = _opportunity_feature(
                live=30.0, availableFrom="2026-12-05T12:00:00+00:00")
            opportunities.store_features(restored, [newer])
            self.assertEqual(opportunities.load_features(
                restored, as_of="2026-12-03T00:00:00+00:00")[0][
                    "liveBallTurnoversCommittedPer100"], 10.0)
            self.assertEqual(opportunities.load_features(
                restored, as_of="2026-12-06T00:00:00+00:00")[0][
                    "liveBallTurnoversCommittedPer100"], 30.0)
        finally:
            restored.close()

    def test_restored_database_preserves_current_and_historical_reads(self):
        path = self.tmp / "restore.db"
        db = service.connect(path)
        try:
            adv.store_player_features(db, [_advanced_player_feature(
                observedAt="2026-12-11T12:00:00+00:00", usage=15.0)])
            adv.store_player_features(db, [_advanced_player_feature(
                observedAt="2026-12-13T12:00:00+00:00", usage=30.0)])
            opportunities.store_features(db, [
                _opportunity_feature(availableFrom="2026-12-02T12:00:00+00:00", live=10.0),
                _opportunity_feature(availableFrom="2026-12-05T12:00:00+00:00", live=30.0)])
            service._save_closing_evidence(
                db, [_closing_feature(status="reconciled")],
                "2026-12-02T02:15:00+00:00")
            service._save_closing_evidence(
                db, [_closing_feature(status="rejected")],
                "2026-12-03T02:15:00+00:00")
            db.commit()
        finally:
            db.close()
        copy_path = self.tmp / "restore-copy.db"
        shutil.copy2(path, copy_path)
        restored = service.connect(copy_path)
        try:
            self.assertEqual(adv.load_player_features(
                restored, as_of="2026-12-12T00:00:00+00:00", player="p1"
            )[0]["values"]["usgPct"], 15.0)
            self.assertEqual(adv.load_player_features(
                restored, as_of="2026-12-14T00:00:00+00:00", player="p1"
            )[0]["values"]["usgPct"], 30.0)
            self.assertEqual(opportunities.load_features(
                restored, as_of="2026-12-03T00:00:00+00:00")[0][
                    "liveBallTurnoversCommittedPer100"], 10.0)
            self.assertEqual(service.load_closing_evidence(
                restored, game="0022600001",
                as_of="2026-12-02T12:00:00+00:00")["body"]["status"],
                "reconciled")
            self.assertEqual(service.load_closing_evidence(
                restored, game="0022600001",
                as_of="2026-12-03T12:00:00+00:00")["body"]["status"],
                "rejected")
        finally:
            restored.close()

    def test_missing_future_dnp_and_proxy_metadata_distinction(self):
        db = self._db("states.db")
        try:
            # Absent/DNP player has no feature row and resolves as missing.
            self.assertEqual(adv.load_player_features(
                db, as_of="2026-12-12T00:00:00+00:00", player="dnp-player"), [])
            missing = fr.resolve_feature_at(
                db, fr.ADVANCED_PLAYER, "ag1", "dnp-player",
                as_of="2026-12-12T00:00:00+00:00")
            self.assertEqual(missing["status"], fr.STATUS_MISSING)
            self.assertEqual(missing["reason"], fr.REASON_NO_EVIDENCE)
            self.assertFalse(missing["available"])
            self.assertTrue(missing["missing"])
            # Existing player with future availability resolves future_unknown
            # before its interval and available after it.
            adv.store_player_features(db, [_advanced_player_feature(
                game="future", player="p2", day="2026-12-10", usage=12.0,
                availableFrom="2026-12-11T12:00:00+00:00",
                observedAt="2026-12-11T12:00:00+00:00")])
            future = fr.resolve_feature_at(
                db, fr.ADVANCED_PLAYER, "future", "p2",
                as_of="2026-12-11T11:59:59+00:00")
            self.assertEqual(future["status"], fr.STATUS_FUTURE_UNKNOWN)
            self.assertTrue(future["futureUnknown"])
            available = fr.resolve_feature_at(
                db, fr.ADVANCED_PLAYER, "future", "p2",
                as_of="2026-12-11T12:00:00+00:00")
            self.assertEqual(available["status"], fr.STATUS_AVAILABLE)
            self.assertEqual(available["body"]["values"]["usgPct"], 12.0)
            # A raw legacy closing row written after migration remains readable
            # and is explicitly flagged as legacy/proxy, never verified.
            db.execute(
                "INSERT INTO closing_evidence VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                ("rawgame", closing.CLOSING_FEATURE_VERSION, "2026-12-01", 2027,
                 "incomplete", "missing_events", None,
                 "2026-12-01T00:00:00+00:00", "2026-12-01T00:00:00+00:00",
                 closing.CLOSING_SOURCE,
                 service.pack({"game": "rawgame",
                               "featureVersion": closing.CLOSING_FEATURE_VERSION,
                               "status": "incomplete", "date": "2026-12-01"})))
            db.commit()
            raw = service.load_closing_evidence(
                db, game="rawgame", as_of="2026-12-02T00:00:00+00:00")
            self.assertEqual(raw["status"], fr.STATUS_AVAILABLE)
            self.assertEqual(raw["body"]["status"], "incomplete")
            self.assertTrue(raw["body"]["legacyEvidence"])
            self.assertTrue(raw["body"]["retrospectiveApproximation"])
            self.assertEqual(raw["body"]["evidenceQuality"],
                             "date_level_approximation")
            self.assertEqual(raw["body"]["availableFrom"],
                             "2026-12-01T00:00:00+00:00")
            audit = service.closing_audit(db)
            self.assertEqual(audit["evidence"]["statusCounts"],
                             {"incomplete": 1})
            self.assertEqual(audit["evidence"]["rows"], 1)
        finally:
            db.close()

    def test_source_and_definition_provenance_are_distinct(self):
        db = self._db("defs.db")
        try:
            base = _advanced_player_feature(
                game="defgame", availableFrom="2026-12-11T12:00:00+00:00",
                observedAt="2026-12-11T12:00:00+00:00", usage=15.0)
            other_source = copy.deepcopy(base)
            other_source["source"] = "other-provider-source"
            other_source["sourceRevision"] = "other-v1"
            other_source["values"]["usgPct"] = 22.0
            adv.store_player_features(db, [base, other_source])
            by_source = adv.load_player_features(
                db, as_of="2026-12-12T00:00:00+00:00", player="p1",
                source="other-provider-source")
            self.assertEqual(len(by_source), 1)
            self.assertEqual(by_source[0]["values"]["usgPct"], 22.0)
            self.assertEqual(by_source[0]["source"], "other-provider-source")
            all_rows = adv.load_player_features(
                db, as_of="2026-12-12T00:00:00+00:00", player="p1",
                all_sources=True)
            self.assertEqual(len(all_rows), 2)
            self.assertEqual({r["source"] for r in all_rows},
                             {adv.SOURCE, "other-provider-source"})
            history = adv.load_player_feature_history(db, "defgame", "p1")
            self.assertEqual(len(history), 2)
            self.assertEqual(len({h["revisionId"] for h in history}), 2)
            # Different denominators/definitions at the same timestamp are kept
            # separate rather than overwriting each other.
            variant_a = _advanced_player_feature(
                game="defgame2", player="p9",
                availableFrom="2026-12-11T12:00:00+00:00",
                observedAt="2026-12-11T12:00:00+00:00",
                usage=11.0, definitionKey="definition-a")
            variant_b = _advanced_player_feature(
                game="defgame2", player="p9",
                availableFrom="2026-12-11T12:00:00+00:00",
                observedAt="2026-12-11T12:00:00+00:00",
                usage=44.0, definitionKey="definition-b",
                denominators={"minutes": 30.0, "onCourtOffPoss": 55.0})
            adv.store_player_features(db, [variant_a, variant_b])
            a = adv.load_player_features(
                db, as_of="2026-12-12T00:00:00+00:00", player="p9",
                definition_key="definition-a")
            b = adv.load_player_features(
                db, as_of="2026-12-12T00:00:00+00:00", player="p9",
                definition_key="definition-b")
            self.assertEqual(a[0]["values"]["usgPct"], 11.0)
            self.assertEqual(b[0]["values"]["usgPct"], 44.0)
            self.assertEqual(
                b[0]["denominators"]["onCourtOffPoss"], 55.0)
            hist2 = adv.load_player_feature_history(db, "defgame2", "p9")
            self.assertEqual({h["definitionKey"] for h in hist2},
                             {"definition-a", "definition-b"})
        finally:
            db.close()

    def test_prune_expiry_coverage_and_replay_proxy_metadata(self):
        db = self._db("expiry.db")
        try:
            adv.store_player_features(db, [_advanced_player_feature(
                observedAt="2026-12-11T12:00:00+00:00", usage=15.0)])
            adv.store_player_features(db, [_advanced_player_feature(
                observedAt="2026-12-13T12:00:00+00:00", usage=30.0)])
            plan = adv.prune_advanced_features(db, before_date="2026-12-20")
            self.assertEqual(plan["mode"], "dry_run")
            self.assertEqual(fr.resolve_feature_at(
                db, fr.ADVANCED_PLAYER, "ag1", "p1",
                as_of="2026-12-12T00:00:00+00:00")["status"],
                fr.STATUS_AVAILABLE)
            applied = adv.prune_advanced_features(
                db, before_date="2026-12-20", apply=True)
            self.assertEqual(applied["mode"], "apply")
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM player_advanced_features "
                "WHERE game='ag1' AND player='p1'").fetchone()[0], 1)
            expired = fr.resolve_feature_at(
                db, fr.ADVANCED_PLAYER, "ag1", "p1",
                as_of="2026-12-12T00:00:00+00:00")
            self.assertEqual(expired["status"], fr.STATUS_EXPIRED)
            self.assertTrue(expired["expired"])
            self.assertEqual(expired["reason"],
                             fr.REASON_HISTORICAL_REVISION_EXPIRED)
            self.assertTrue(fr.feature_expired_history(
                db, fr.ADVANCED_PLAYER, game="ag1", subject="p1"))
            coverage = fr.feature_coverage(
                db, fr.ADVANCED_PLAYER, feature_version=adv.FEATURE_VERSION,
                as_of="2026-12-12T00:00:00+00:00")
            row = next(item for item in coverage
                       if item["game"] == "ag1" and item["subject"] == "p1")
            self.assertEqual(row["status"], fr.STATUS_EXPIRED)
            self.assertEqual(row["expiredVersionCount"], 1)
            report = fr.coverage_report(db)
            self.assertGreaterEqual(
                report["kinds"][fr.ADVANCED_PLAYER]["expiredVersions"], 1)

            # Opportunity proxy rows are explicitly labelled and the replay
            # origin metadata does not claim strict authoritative provenance.
            opportunities.store_features(db, [_opportunity_feature(
                game="proxy", live=10.0)])
            index = replay_origin.EvidenceIndex(db)
            features, meta = index.opportunity_features_at(
                datetime(2026, 12, 3, tzinfo=timezone.utc))
            self.assertEqual(len(features), 1)
            self.assertTrue(features[0]["retrospectiveApproximation"])
            self.assertFalse(meta["strictPointInTime"])
            self.assertEqual(meta["status"], "available_retrospective_proxy")
            self.assertEqual(meta["retrospectiveApproximationRows"], 1)
            # A verified/publication-timestamped row can be authoritative.
            opportunities.store_features(db, [dict(
                _opportunity_feature(game="obs", live=20.0),
                availableFrom="2026-12-04T12:00:00+00:00",
                observedAt="2026-12-04T12:00:00+00:00")])
            features2, meta2 = index.opportunity_features_at(
                datetime(2026, 12, 5, tzinfo=timezone.utc))
            self.assertEqual(len(features2), 2)
            # One proxy row remains in the result, so strict stays false.
            self.assertFalse(meta2["strictPointInTime"])
            obs_only = [f for f in features2 if f["game"] == "obs"][0]
            self.assertFalse(obs_only["retrospectiveApproximation"])
            self.assertEqual(obs_only["evidenceQuality"], "recorded_observation")
        finally:
            db.close()

    def test_archive_import_conflict_rolls_back_partial_rows_and_keeps_audit(self):
        path = self.tmp / "import-conflict.db"
        db = service.connect(path)
        issued = "2026-12-02T02:15:00+00:00"
        try:
            service._save_closing_evidence(
                db, [_closing_feature(status="reconciled")], issued)
            db.commit()
            appearance = {
                "game": "0022600001", "player": "p1", "team": "1",
                "opponent": "2", "date": "2026-12-01", "min": 10.0,
                "pts": 2, "fgm": 1, "fga": 1, "fg3m": 0, "fg3a": 0,
                "ftm": 0, "fta": 0, "oreb": 0, "dreb": 0, "ast": 0,
                "stl": 0, "blk": 0, "tov": 0, "pf": 0, "tf": 0, "ff": 0,
                "status": "played",
            }

            @contextmanager
            def archive_files(season, archive_dir=None):
                yield {"player_game_logs": Path("fake-player.parquet")}

            def load_archive(paths, cutoff, same_day_finals=(), *,
                             return_evidence=False):
                evidence = [_closing_feature(status="rejected")]
                return [appearance], {}, [], evidence

            with mock.patch.object(service.sources, "archive_files", archive_files), \
                    mock.patch.object(service.sources, "load_archive", load_archive):
                _, states = service._import_archive(
                    db, (2027,),
                    datetime(2026, 12, 2, 2, 15, tzinfo=timezone.utc),
                    self.tmp, False, set())
            self.assertEqual(states[0]["status"], "unavailable")
            db.close()
            reopened = service.connect(path)
            try:
                conflicts = reopened.execute(
                    "SELECT COUNT(*) FROM feature_revision_conflicts "
                    "WHERE kind='closing' AND game='0022600001'").fetchone()[0]
                self.assertEqual(conflicts, 1)
                current = service.unpack(reopened.execute(
                    "SELECT body FROM closing_evidence WHERE game='0022600001'"
                ).fetchone()[0])
                self.assertEqual(current["status"], "reconciled")
                self.assertEqual(reopened.execute(
                    "SELECT COUNT(*) FROM appearances").fetchone()[0], 0)
            finally:
                reopened.close()
        finally:
            try:
                db.close()
            except Exception:
                pass

    def test_plan_batch_rejects_backdated_unverified_without_partial_writes(self):
        db = self._db("batch.db")
        try:
            v2 = _opportunity_feature(
                game="g9", availableFrom="2026-12-05T12:00:00+00:00", live=30.0)
            v1 = _opportunity_feature(
                game="g9", availableFrom="2026-12-02T12:00:00+00:00", live=10.0)
            good = _opportunity_feature(
                game="g10", availableFrom="2026-12-03T12:00:00+00:00")
            opportunities.store_features(db, [v2])
            with self.assertRaises(fr.FeatureBackdatedRevisionError):
                opportunities.store_features(db, [good, v1])
            # The whole batch aborts: g10 was not partially written.
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM opportunity_features WHERE game='g10'"
            ).fetchone()[0], 0)
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM feature_revisions "
                "WHERE game='g10'").fetchone()[0], 0)
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM feature_revision_rejections").fetchone()[0], 1)
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
