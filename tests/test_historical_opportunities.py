"""Regression tests for historical opportunities."""
from __future__ import annotations

from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import copy
import gzip
import io
import json
import sqlite3
import sys
import unittest

from . import advanced_stats as adv
from . import feature_revisions as fr
from . import input_retention
from . import ml_features
from . import replay_origin
from . import service
from .test_advanced_stats import synthetic_archive


# Advanced expiry

VER = adv.FEATURE_VERSION
T0 = "2026-12-10T12:00:00+00:00"
T1 = "2026-12-11T12:00:00+00:00"
T2 = "2026-12-13T12:00:00+00:00"
T3 = "2026-12-15T12:00:00+00:00"


def player_feature(game="0022600101", player="p1", day="2026-12-09",
                   available=T0, usage=15.0, *, source=None,
                   source_revision="synthetic-v1", definition_key=None,
                   version=VER, team="DEN", opponent="LAL"):
    body = {
        "featureVersion": version, "rowType": "playerGame",
        "provider": "synthetic-provider",
        "source": source or adv.SOURCE,
        "sourceRevision": source_revision,
        "game": game, "player": player, "team": team, "opponent": opponent,
        "observationDate": day, "season": 2027,
        "availableFrom": available,
        "units": "percent/per36/per100",
        "denominators": {"minutes": 30.0, "pbpFga": 10.0},
        "providerAvailability": {"llimllib": True, "ramiroPbp": True,
                                 "ramiroPossessions": True},
        "values": {"usgPct": usage, "minutes": 30.0, "fga": 10.0},
        "missingFields": [], "unavailableFields": [], "imputedFields": [],
    }
    if definition_key is not None:
        body["definitionKey"] = definition_key
    return body


def team_feature(game="0022600101", team="DEN", day="2026-12-09",
                 available=T0, pace=100.0, *, source=None,
                 source_revision="synthetic-v1", version=VER,
                 opponent="LAL"):
    return {
        "featureVersion": version, "rowType": "teamGame",
        "provider": "synthetic-provider",
        "source": source or adv.SOURCE,
        "sourceRevision": source_revision,
        "game": game, "team": team, "opponent": opponent,
        "observationDate": day, "season": 2027,
        "availableFrom": available,
        "units": "team per-game",
        "denominators": {"teamPossessions": 100.0, "minutes": 240.0},
        "providerAvailability": {"llimllib": True, "ramiroPbp": True,
                                 "ramiroPossessions": True},
        "values": {"pace": pace, "teamPossessions": 100.0},
        "missingFields": [], "unavailableFields": [], "imputedFields": [],
    }


def insert_snapshot(db, issued):
    snapshot = {
        "leagueId": "1", "rosterId": "7", "issuedAt": issued,
        "modelVersion": "m1", "scoringVersion": "s1",
        "scoringWeights": {"pts": 1.0}, "roster": [{"playerId": "p1"}],
        "forecasts": {},
    }
    db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
               ("1", "7", issued, service.pack(snapshot)))


def legacy_count(db, table, game, subject):
    col = "player" if table == "player_advanced_features" else "team"
    return db.execute(
        f"SELECT COUNT(*) FROM {table} WHERE game=? AND {col}=?",
        (game, subject)).fetchone()[0]


def sidecar_count(db, kind, game, subject):
    return db.execute(
        "SELECT COUNT(*) FROM feature_revisions WHERE kind=? AND game=? AND subject=?",
        (kind, game, subject)).fetchone()[0]


class D30AdvancedFeatureExpiryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._class_temp = TemporaryDirectory()
        cls.archive_dir = Path(cls._class_temp.name) / "archive-src"
        synthetic_archive(cls.archive_dir)

    @classmethod
    def tearDownClass(cls):
        cls._class_temp.cleanup()

    def setUp(self):
        self._temp = TemporaryDirectory()
        self.tmp = Path(self._temp.name)
        self.db_path = self.tmp / "d30.sqlite3"
        self.db = service.connect(self.db_path)

    def tearDown(self):
        try:
            self.db.close()
        finally:
            self._temp.cleanup()

    def test_pinned_row_is_protected_by_standalone_prune_and_dry_run_breakdown(self):
        pinned_game = "0022600101"
        control_game = "0022600102"
        adv.store_player_features(self.db, [player_feature(
            game=pinned_game, player="p1", day="2026-12-09", available=T0,
            usage=15.0)])
        adv.store_player_features(self.db, [player_feature(
            game=pinned_game, player="p1", day="2026-12-12", available=T2,
            usage=30.0)])
        adv.store_player_features(self.db, [player_feature(
            game=control_game, player="p2", day="2026-12-08", available=T0,
            usage=11.0)])
        adv.store_player_features(self.db, [player_feature(
            game=control_game, player="p2", day="2026-12-10",
            available="2026-12-11T06:00:00+00:00", usage=22.0)])
        insert_snapshot(self.db, T1)
        self.db.commit()
        before_digest = fr.resolve_feature_at(
            self.db, fr.ADVANCED_PLAYER, pinned_game, "p1", as_of=T1)[
            "bodySha256"]

        compact = input_retention.expire_compact_inputs(
            self.db, retention_days=1, now="2026-12-25T00:00:00+00:00",
            dry_run=True)
        report = compact["kinds"]["player_advanced_features"]
        self.assertGreaterEqual(report["protectedRows"], 1)
        self.assertGreaterEqual(report["candidateRows"], 1)
        self.assertTrue(any(
            key.startswith("retained_snapshot_origin@")
            for key in report["protectedReasons"]))

        dry = adv.prune_advanced_features(
            self.db, before_date="2026-12-31")
        self.assertEqual(dry["mode"], "dry_run")
        self.assertEqual(dry["beforeDate"], "2026-12-31")
        self.assertEqual(dry["featureVersion"], VER)
        self.assertEqual(dry["playerRevisions"], 1)  # control old legacy row
        self.assertEqual(dry["protectedLegacyRows"], 1)
        self.assertEqual(dry["protectedSidecarRows"], 1)
        self.assertEqual(dry["protectedRows"], 2)
        self.assertEqual(dry["eligibleLegacyRows"], 1)
        self.assertEqual(dry["eligibleSidecarRows"], 1)
        self.assertEqual(dry["eligibleRows"], 2)
        self.assertTrue(any(
            key.startswith("retained_snapshot_origin@")
            for key in dry["protectedReasons"]))
        kind_plan = dry["kinds"][fr.ADVANCED_PLAYER]
        self.assertEqual(kind_plan["protectedRows"], 2)
        self.assertEqual(kind_plan["protectedSample"][0]["game"], pinned_game)
        self.assertTrue(kind_plan["protectedSample"][0]["hasLegacyRow"])
        self.assertEqual(
            kind_plan["protectedSample"][0]["sidecarRevisionCount"], 1)
        self.assertEqual(kind_plan["eligibleSample"][0]["game"], control_game)
        self.assertEqual(legacy_count(
            self.db, "player_advanced_features", pinned_game, "p1"), 2)
        self.assertEqual(sidecar_count(
            self.db, fr.ADVANCED_PLAYER, pinned_game, "p1"), 2)

        applied = adv.prune_advanced_features(
            self.db, before_date="2026-12-31", apply=True)
        self.assertEqual(applied["mode"], "apply")
        self.assertEqual(applied["protectedRows"], 2)
        self.assertEqual(applied["expiredLegacyRows"], 1)
        self.assertEqual(applied["expiredSidecarRows"], 1)
        self.assertEqual(applied["expiredRows"], 2)
        self.assertEqual(applied["featureAuditRows"], 1)
        self.assertEqual(applied["compactAuditRows"], 1)
        # Pinned revision retained in both legacy and sidecar with same digest.
        self.assertEqual(legacy_count(
            self.db, "player_advanced_features", pinned_game, "p1"), 2)
        self.assertEqual(sidecar_count(
            self.db, fr.ADVANCED_PLAYER, pinned_game, "p1"), 2)
        still = fr.resolve_feature_at(
            self.db, fr.ADVANCED_PLAYER, pinned_game, "p1", as_of=T1)
        self.assertEqual(still["status"], fr.STATUS_AVAILABLE)
        self.assertEqual(still["bodySha256"], before_digest)
        # Unpinned control old revision is genuinely expired.
        self.assertEqual(legacy_count(
            self.db, "player_advanced_features", control_game, "p2"), 1)
        self.assertEqual(sidecar_count(
            self.db, fr.ADVANCED_PLAYER, control_game, "p2"), 1)
        expired = fr.resolve_feature_at(
            self.db, fr.ADVANCED_PLAYER, control_game, "p2",
            as_of="2026-12-11T00:00:00+00:00")
        self.assertEqual(expired["status"], fr.STATUS_EXPIRED)

    def test_exact_extra_pins_and_frozen_manifest_protect_revision(self):
        # Exact extra pin protects one entity/version without any snapshot.
        game = "0022600111"
        adv.store_player_features(self.db, [player_feature(
            game=game, player="p1", day="2026-12-09", available=T0)])
        adv.store_player_features(self.db, [player_feature(
            game=game, player="p1", day="2026-12-12", available=T2,
            usage=30.0)])
        self.db.commit()
        pin = {
            "kind": "player_advanced_features",
            "entityKey": [game, "p1", VER],
            "versionKey": T0,
            "reason": "exact_keep",
            "source": "extraPin:test",
        }
        dry = adv.prune_advanced_features(
            self.db, before_date="2026-12-31", extra_pins=[pin])
        self.assertEqual(dry["eligibleRows"], 0)
        self.assertEqual(dry["protectedRows"], 2)
        self.assertIn("exact_keep@extraPin", dry["protectedReasons"])
        applied = adv.prune_advanced_features(
            self.db, before_date="2026-12-31", apply=True, extra_pins=[pin])
        self.assertEqual(applied["expiredRows"], 0)
        self.assertEqual(legacy_count(
            self.db, "player_advanced_features", game, "p1"), 2)
        self.assertEqual(sidecar_count(self.db, fr.ADVANCED_PLAYER, game, "p1"), 2)

        # A frozen manifest date cutoff protects the interval covering it.
        manifest_db = service.connect(self.tmp / "manifest.sqlite3")
        try:
            manifest_game = "0022600112"
            adv.store_player_features(manifest_db, [player_feature(
                game=manifest_game, player="p2", day="2026-12-09",
                available=T0)])
            adv.store_player_features(manifest_db, [player_feature(
                game=manifest_game, player="p2", day="2026-12-12",
                available=T2, usage=25.0)])
            manifest_db.commit()
            manifest = self.tmp / "manifest.json"
            manifest.write_text(json.dumps({"fitCutoff": "2026-12-11"}),
                                encoding="utf-8")
            dry_manifest = adv.prune_advanced_features(
                manifest_db, before_date="2026-12-31",
                extra_manifests=[manifest])
            self.assertEqual(dry_manifest["eligibleRows"], 0)
            self.assertEqual(dry_manifest["protectedRows"], 2)
            self.assertTrue(any(
                key.startswith("manifest:fitCutoff@")
                for key in dry_manifest["protectedReasons"]))
            applied_manifest = adv.prune_advanced_features(
                manifest_db, before_date="2026-12-31", apply=True,
                extra_manifests=[manifest])
            self.assertEqual(applied_manifest["expiredRows"], 0)
            self.assertEqual(fr.resolve_feature_at(
                manifest_db, fr.ADVANCED_PLAYER, manifest_game, "p2",
                as_of=T1)["status"], fr.STATUS_AVAILABLE)
        finally:
            manifest_db.close()

    def test_future_season_row_on_earlier_season_prune_stale_is_unchanged(self):
        future_game = "0022600001"
        stale_game = "0022500017"       # synthetic 2026 post-cutoff row
        pinned_stale_game = "0022500018"
        boundary_game = "0022500019"    # date == cutoff remains eligible-safe
        future_day = "2026-12-20"
        future_avail = "2026-12-21T12:00:00+00:00"
        adv.store_team_features(self.db, [team_feature(
            game=future_game, team="DEN", day=future_day,
            available=future_avail, pace=101.0)])
        adv.store_player_features(self.db, [player_feature(
            game=stale_game, player="1001", day="2026-01-20",
            available="2026-01-21T12:00:00+00:00", usage=10.0)])
        adv.store_player_features(self.db, [player_feature(
            game=pinned_stale_game, player="1002", day="2026-01-19",
            available="2026-01-19T12:00:00+00:00", usage=12.0)])
        adv.store_player_features(self.db, [player_feature(
            game=boundary_game, player="1003", day="2026-01-16",
            available="2026-01-17T12:00:00+00:00", usage=9.0)])
        # Snapshot at 2026-01-20 covers the pinned stale revision interval
        # (starts Jan 19) but not the unpinned stale revision (starts Jan 21).
        insert_snapshot(self.db, "2026-01-20T00:00:00+00:00")
        self.db.commit()
        future_digest = fr.resolve_feature_at(
            self.db, fr.ADVANCED_TEAM, future_game, "DEN",
            as_of=future_avail)["bodySha256"]

        result = adv.extract_advanced_features(
            self.db, [2026], source_dir=self.archive_dir,
            cutoff="2026-01-16", source_revision="d30-test",
            computed_at="2026-01-20T00:00:00+00:00", prune_stale=True)
        self.assertGreater(result["playerRowsStored"], 0)
        report = result["pruneStale"]
        self.assertEqual(report["seasons"], [2026])
        self.assertEqual(report["cutoff"], "2026-01-16")
        self.assertGreaterEqual(report["eligibleRows"], 2)  # stale legacy+sidecar
        self.assertGreaterEqual(report["protectedRows"], 2)  # pinned stale
        self.assertGreaterEqual(report["outOfSeasonRows"], 1)  # future legacy row
        self.assertGreaterEqual(report["expiredLegacyRows"], 1)
        self.assertGreaterEqual(report["expiredSidecarRows"], 1)
        self.assertTrue(any(
            key.startswith("retained_snapshot_origin@")
            for key in report["protectedReasons"]))

        # Future-season legacy + sidecar rows and availability are unchanged.
        self.assertEqual(legacy_count(
            self.db, "team_advanced_features", future_game, "DEN"), 1)
        self.assertEqual(sidecar_count(
            self.db, fr.ADVANCED_TEAM, future_game, "DEN"), 1)
        future = fr.resolve_feature_at(
            self.db, fr.ADVANCED_TEAM, future_game, "DEN", as_of=future_avail)
        self.assertEqual(future["status"], fr.STATUS_AVAILABLE)
        self.assertEqual(future["bodySha256"], future_digest)

        # Pinned selected-season stale row is retained.
        self.assertEqual(legacy_count(
            self.db, "player_advanced_features", pinned_stale_game, "1002"), 1)
        self.assertEqual(sidecar_count(
            self.db, fr.ADVANCED_PLAYER, pinned_stale_game, "1002"), 1)
        self.assertEqual(fr.resolve_feature_at(
            self.db, fr.ADVANCED_PLAYER, pinned_stale_game, "1002",
            as_of="2026-01-19T12:00:00+00:00")["status"], fr.STATUS_AVAILABLE)

        # date == cutoff is retained by prune_stale (strictly date > cutoff).
        self.assertEqual(legacy_count(
            self.db, "player_advanced_features", boundary_game, "1003"), 1)
        self.assertEqual(sidecar_count(
            self.db, fr.ADVANCED_PLAYER, boundary_game, "1003"), 1)

        # Unpinned selected-season stale row is coordinated expired with audit.
        self.assertEqual(legacy_count(
            self.db, "player_advanced_features", stale_game, "1001"), 0)
        self.assertEqual(sidecar_count(
            self.db, fr.ADVANCED_PLAYER, stale_game, "1001"), 0)
        expired = fr.resolve_feature_at(
            self.db, fr.ADVANCED_PLAYER, stale_game, "1001",
            as_of="2026-01-21T12:00:00+00:00")
        self.assertEqual(expired["status"], fr.STATUS_EXPIRED)
        audit = self.db.execute(
            """SELECT COUNT(*) FROM feature_revision_expirations
               WHERE kind=? AND game=? AND subject=? AND reason=?""",
            (fr.ADVANCED_PLAYER, stale_game, "1001", "prune_stale_cutoff")
        ).fetchone()[0]
        self.assertGreaterEqual(audit, 1)
        compact = self.db.execute(
            """SELECT COUNT(*) FROM compact_input_expirations
               WHERE kind='player_advanced_features' AND reason=?""",
            ("prune_stale_cutoff",)).fetchone()[0]
        self.assertGreaterEqual(compact, 1)

    def test_date_boundaries_season_version_scope_and_cli_dry_run(self):
        def pair(game, player, old_day, new_day, *, version=VER):
            adv.store_player_features(self.db, [player_feature(
                game=game, player=player, day=old_day, available=T0,
                version=version)])
            adv.store_player_features(self.db, [player_feature(
                game=game, player=player, day=new_day, available=T3,
                usage=30.0, version=version)])

        pair("0022500201", "p_eq", "2026-12-20", "2026-12-21")
        pair("0022500202", "p_after", "2026-12-21", "2026-12-22")
        pair("0022500203", "p_before", "2026-12-19", "2026-12-20")
        pair("0022600204", "p_future", "2026-12-19", "2026-12-25")
        pair("0022500205", "p_other_ver", "2026-12-19", "2026-12-20",
             version="other-feature-version")
        self.db.commit()

        dry = adv.prune_advanced_features(
            self.db, before_date="2026-12-20", seasons=[2026])
        by_game = {
            item["game"]: item for item in
            dry["kinds"][fr.ADVANCED_PLAYER]["eligibleSample"]}
        self.assertIn("0022500201", by_game)   # date == before included
        self.assertIn("0022500203", by_game)   # date < before included
        self.assertNotIn("0022500202", by_game)  # date > before excluded
        self.assertNotIn("0022600204", by_game)  # out of selected season
        self.assertNotIn("0022500205", by_game)  # other feature version
        self.assertGreaterEqual(dry["afterDateRows"], 1)
        self.assertGreaterEqual(dry["outOfSeasonRows"], 1)
        self.assertEqual(legacy_count(
            self.db, "player_advanced_features", "0022600204", "p_future"), 2)
        self.assertEqual(legacy_count(
            self.db, "player_advanced_features", "0022500205", "p_other_ver"), 2)

        # Timestamp cutoff is canonicalized to its UTC date: 23:30-05:00 on
        # Dec 20 is Dec 21 UTC, so p_after's 2026-12-21 old row is included.
        timestamp_dry = adv.prune_advanced_features(
            self.db, before_date="2026-12-20T23:30:00-05:00", seasons=[2026])
        self.assertEqual(timestamp_dry["beforeDate"], "2026-12-21")
        games = {
            item["game"] for item in
            timestamp_dry["kinds"][fr.ADVANCED_PLAYER]["eligibleSample"]}
        self.assertIn("0022500202", games)
        self.assertIn("0022500201", games)
        self.assertNotIn("0022600204", games)

        count_before = self.db.execute(
            "SELECT COUNT(*) FROM player_advanced_features").fetchone()[0]
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            adv.main(["prune", "--db", str(self.db_path),
                      "--before-date", "2026-12-20", "--season", "2026"])
        cli = json.loads(buffer.getvalue())
        self.assertEqual(cli["mode"], "dry_run")
        self.assertEqual(cli["seasons"], [2026])
        self.assertIn("eligibleRows", cli)
        self.assertIn("protectedRows", cli)
        self.assertIn("kinds", cli)
        self.assertEqual(self.db.execute(
            "SELECT COUNT(*) FROM player_advanced_features").fetchone()[0],
            count_before)

        applied = adv.prune_advanced_features(
            self.db, before_date="2026-12-20", seasons=[2026], apply=True)
        self.assertGreaterEqual(applied["expiredLegacyRows"], 2)
        # Equal/before boundaries pruned old revisions; after/out-of-scope/
        # other-version revisions remain untouched.
        self.assertEqual(legacy_count(
            self.db, "player_advanced_features", "0022500201", "p_eq"), 1)
        self.assertEqual(legacy_count(
            self.db, "player_advanced_features", "0022500203", "p_before"), 1)
        self.assertEqual(legacy_count(
            self.db, "player_advanced_features", "0022500202", "p_after"), 2)
        self.assertEqual(legacy_count(
            self.db, "player_advanced_features", "0022600204", "p_future"), 2)
        self.assertEqual(legacy_count(
            self.db, "player_advanced_features", "0022500205", "p_other_ver"), 2)

    def test_disjoint_provider_revisions_preserve_active_per_provider(self):
        game = "0022600301"
        adv.store_player_features(self.db, [player_feature(
            game=game, player="p1", day="2026-12-09", available=T0,
            usage=10.0, source="provider-a", source_revision="a1")])
        adv.store_player_features(self.db, [player_feature(
            game=game, player="p1", day="2026-12-10", available=T1,
            usage=20.0, source="provider-b", source_revision="b1")])
        adv.store_player_features(self.db, [player_feature(
            game=game, player="p1", day="2026-12-12", available=T2,
            usage=30.0, source="provider-a", source_revision="a2")])
        self.db.commit()
        self.assertEqual(legacy_count(
            self.db, "player_advanced_features", game, "p1"), 3)
        self.assertEqual(sidecar_count(self.db, fr.ADVANCED_PLAYER, game, "p1"), 3)

        dry = adv.prune_advanced_features(self.db, before_date="2026-12-31")
        self.assertEqual(dry["eligibleLegacyRows"], 1)
        self.assertEqual(dry["activeLegacyRows"], 2)
        applied = adv.prune_advanced_features(
            self.db, before_date="2026-12-31", apply=True)
        self.assertEqual(applied["expiredLegacyRows"], 1)
        self.assertEqual(applied["expiredSidecarRows"], 1)
        # Provider B's only revision is its active current revision and is
        # retained even though provider A has a later revision.
        self.assertEqual(legacy_count(
            self.db, "player_advanced_features", game, "p1"), 2)
        self.assertEqual(sidecar_count(self.db, fr.ADVANCED_PLAYER, game, "p1"), 2)
        by_b = fr.resolve_feature_at(
            self.db, fr.ADVANCED_PLAYER, game, "p1", as_of=T1,
            source="provider-b")
        self.assertEqual(by_b["status"], fr.STATUS_AVAILABLE)
        self.assertEqual(by_b["body"]["values"]["usgPct"], 20.0)
        by_a = fr.resolve_feature_at(
            self.db, fr.ADVANCED_PLAYER, game, "p1",
            as_of="2026-12-13T12:00:00+00:00", source="provider-a")
        self.assertEqual(by_a["status"], fr.STATUS_AVAILABLE)
        self.assertEqual(by_a["body"]["values"]["usgPct"], 30.0)
        expired_a0 = fr.resolve_feature_at(
            self.db, fr.ADVANCED_PLAYER, game, "p1", as_of=T0,
            source="provider-a")
        self.assertEqual(expired_a0["status"], fr.STATUS_EXPIRED)

    def test_coordinated_deletion_audits_forecast_replay_and_missing_states(self):
        game = "0022600401"
        adv.store_player_features(self.db, [player_feature(
            game=game, player="p1", day="2026-12-09", available=T0,
            usage=15.0)])
        adv.store_player_features(self.db, [player_feature(
            game=game, player="p1", day="2026-12-12", available=T2,
            usage=30.0)])
        self.db.commit()
        applied = adv.prune_advanced_features(
            self.db, before_date="2026-12-31", apply=True)
        self.assertEqual(applied["expiredLegacyRows"], 1)
        self.assertEqual(applied["expiredSidecarRows"], 1)
        self.assertEqual(applied["featureAuditRows"], 1)
        self.assertEqual(applied["compactAuditRows"], 1)

        expired = fr.resolve_feature_at(
            self.db, fr.ADVANCED_PLAYER, game, "p1", as_of=T1)
        self.assertEqual(expired["status"], fr.STATUS_EXPIRED)
        self.assertEqual(expired["reason"], fr.REASON_HISTORICAL_REVISION_EXPIRED)
        self.assertEqual(len(fr.feature_expired_history(
            self.db, fr.ADVANCED_PLAYER, subject="p1")), 1)
        compact = input_retention.expired_evidence_at(
            self.db, T1, kinds=["player_advanced_features"])
        self.assertEqual(compact["expiredCount"], 1)
        self.assertIn(
            "PLAYER_ADVANCED_FEATURES_HISTORICAL_REVISION_EXPIRED",
            compact["approximations"])

        # Rolling/forecast lookup distinguishes genuinely expired evidence
        # from missing or retained data.
        rolling = adv.rolling_player_features(
            self.db, "p1", as_of=T1, target_date="2026-12-12",
            team="DEN", opponent="LAL")
        self.assertFalse(rolling["advancedAvailable"])
        self.assertEqual(rolling["stateReason"], "expired_evidence")
        self.assertEqual(rolling["fieldStates"]["fgaPer36"], "expired")
        self.assertIn("fgaPer36", rolling["expiredFields"])
        self.assertEqual(rolling["expiredEvidenceCount"], 1)
        self.assertEqual(
            rolling["expiredEvidence"][0]["reason"], "prune_advanced_features")
        lookup = adv.lookup_player(
            self.db, "p1", as_of=T1, target_date="2026-12-12")
        self.assertFalse(lookup["available"])
        self.assertEqual(lookup["evidenceStatus"], "expired")
        self.assertTrue(lookup["expired"])
        self.assertEqual(lookup["expiredEvidenceCount"], 1)

        absent = adv.rolling_player_features(
            self.db, "888888", as_of=T1, target_date="2026-12-12",
            team="DEN", opponent="LAL")
        self.assertEqual(absent["stateReason"], "no_advanced_records_for_player")
        self.assertEqual(absent["fieldStates"]["fgaPer36"], "missing")
        self.assertEqual(absent["expiredEvidenceCount"], 0)
        absent_lookup = adv.lookup_player(
            self.db, "888888", as_of=T1, target_date="2026-12-12")
        self.assertEqual(absent_lookup["evidenceStatus"], "missing")
        self.assertEqual(absent_lookup["expiredEvidenceCount"], 0)

        # ML weighted-forecast feature block and replay provenance distinguish
        # expired evidence explicitly and accept it as an optional fallback.
        _, advanced_available, _, detail = ml_features._advanced_block(
            self.db, T1, "p1", "LAL")
        self.assertEqual(advanced_available, 0.0)
        self.assertEqual(detail["advancedStatus"], "expired_evidence")
        self.assertTrue(detail["advancedExpired"])
        self.assertEqual(detail["advancedExpiredEvidenceCount"], 1)
        self.assertEqual(
            detail["advancedExpiredApproximation"],
            "PLAYER_ADVANCED_FEATURES_HISTORICAL_REVISION_EXPIRED")
        _, sources = ml_features._optional_block_entries(detail)
        self.assertEqual(
            sources["advancedStats"]["status"], "expired_evidence")
        self.assertTrue(ml_features._status_matches_tokens(
            "expired_evidence", ml_features._OPTIONAL_FALLBACK_STATUS_TOKENS))
        _, _, _, absent_detail = ml_features._advanced_block(
            self.db, T1, "888888", "LAL")
        self.assertEqual(
            absent_detail["advancedStatus"], "empty_or_unavailable_at_origin")
        self.assertFalse(absent_detail["advancedExpired"])

        index = replay_origin.EvidenceIndex(self.db)
        replay = index.evidence(
            T1, target_date="2026-12-12", policy="strict",
            fallback_weights={"pts": 1.0},
            fallback_scoring_provenance="synthetic_test_fallback",
            model_version="m1", calibration_mode="none",
            include_team=False, include_role_events=False,
            include_injuries=False, include_schedule=False)
        self.assertEqual(replay["sources"]["compactInputs"]["status"],
                         "expired_evidence")
        self.assertIn(
            "PLAYER_ADVANCED_FEATURES_HISTORICAL_REVISION_EXPIRED",
            replay["approximations"])

    def test_compact_maintenance_expiry_reports_expired_not_missing(self):
        game = "0022600451"
        adv.store_player_features(self.db, [player_feature(
            game=game, player="p9", day="2026-12-09", available=T0)])
        adv.store_player_features(self.db, [player_feature(
            game=game, player="p9", day="2026-12-12", available=T2,
            usage=30.0)])
        self.db.commit()
        applied = input_retention.expire_compact_inputs(
            self.db, retention_days=1, now="2026-12-25T00:00:00+00:00")
        self.db.commit()
        self.assertGreaterEqual(
            applied["kinds"]["player_advanced_features"]["expiredRows"], 1)
        self.assertGreaterEqual(
            applied["kinds"]["feature_revision"]["expiredRows"], 1)
        rolling = adv.rolling_player_features(
            self.db, "p9", as_of=T1, target_date="2026-12-12",
            team="DEN", opponent="LAL")
        self.assertEqual(rolling["stateReason"], "expired_evidence")
        self.assertEqual(rolling["expiredEvidenceCount"], 1)
        self.assertEqual(
            rolling["expiredEvidence"][0]["auditSource"],
            "compact_input_expirations")
        lookup = adv.lookup_player(
            self.db, "p9", as_of=T1, target_date="2026-12-12")
        self.assertEqual(lookup["evidenceStatus"], "expired")
        self.assertEqual(lookup["expiredEvidenceCount"], 1)
        # The same expired state is visible to the ML forecast feature block.
        _, advanced_available, _, detail = ml_features._advanced_block(
            self.db, T1, "p9", "LAL")
        self.assertEqual(advanced_available, 0.0)
        self.assertEqual(detail["advancedStatus"], "expired_evidence")
        self.assertEqual(detail["advancedExpiredEvidenceCount"], 1)
        index = replay_origin.EvidenceIndex(self.db)
        replay = index.evidence(
            T1, target_date="2026-12-12", policy="strict",
            fallback_weights={"pts": 1.0},
            fallback_scoring_provenance="synthetic_test_fallback",
            model_version="m1", calibration_mode="none",
            include_team=False, include_role_events=False,
            include_injuries=False, include_schedule=False)
        self.assertEqual(replay["sources"]["compactInputs"]["status"],
                         "expired_evidence")

    def test_team_rolling_expired_and_legacy_only_deletion_audit(self):
        game = "0022600501"
        den_id = adv.TEAM_ABBR_TO_ID["DEN"]
        adv.store_team_features(self.db, [team_feature(
            game=game, team=den_id, day="2026-12-09", available=T0)])
        adv.store_team_features(self.db, [team_feature(
            game=game, team=den_id, day="2026-12-12", available=T2, pace=104.0)])
        self.db.commit()
        adv.prune_advanced_features(
            self.db, before_date="2026-12-31", apply=True)
        rolling = adv.rolling_team_features(
            self.db, "DEN", as_of=T1, target_date="2026-12-12")
        self.assertFalse(rolling["advancedAvailable"])
        self.assertEqual(rolling["stateReason"], "expired_evidence")
        self.assertEqual(rolling["fieldStates"]["pace"], "expired")
        self.assertIn("pace", rolling["expiredFields"])
        self.assertEqual(rolling["expiredEvidenceCount"], 1)

        # A legacy row with no sidecar still records explicit loss and expiring
        # it leaves consistent audit rows (contract helper path).
        legacy_db = service.connect(self.tmp / "legacy-only.sqlite3")
        try:
            body = team_feature(
                game="0022600502", team="LAL", day="2026-12-01",
                available="2026-12-02T12:00:00+00:00", version=VER)
            legacy_db.execute(
                """INSERT INTO team_advanced_features
                   (game,team,opponent,date,feature_version,available_from,
                    source,computed_at,body)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                ("0022600502", "LAL", "DEN", "2026-12-01", VER,
                 "2026-12-02T12:00:00+00:00", adv.SOURCE,
                 "2026-12-02T12:00:00+00:00", adv._pack_feature(body)))
            legacy_db.commit()
            report = fr.expire_advanced_legacy_rows(
                legacy_db, fr.ADVANCED_TEAM,
                [("0022600502", "LAL", VER, "2026-12-02T12:00:00+00:00")],
                version=VER, reason="explicit_test")
            self.assertEqual(report["expired"], 1)
            self.assertEqual(report["featureAuditRows"], 1)
            self.assertEqual(report["compactAuditRows"], 1)
            self.assertEqual(legacy_db.execute(
                "SELECT COUNT(*) FROM team_advanced_features "
                "WHERE game='0022600502'").fetchone()[0], 0)
            self.assertEqual(legacy_db.execute(
                """SELECT COUNT(*) FROM feature_revision_expirations
                   WHERE kind=? AND game='0022600502' AND reason='explicit_test'""",
                (fr.ADVANCED_TEAM,)).fetchone()[0], 1)
            self.assertEqual(legacy_db.execute(
                """SELECT COUNT(*) FROM compact_input_expirations
                   WHERE kind='team_advanced_features'
                     AND reason='explicit_test'""").fetchone()[0], 1)
        finally:
            legacy_db.close()

    def test_legacy_sidecar_expiration_helper_scopes_seasons_and_pins(self):
        game_2026 = "0022500601"
        game_2027 = "0022600602"
        for game in (game_2026, game_2027):
            adv.store_player_features(self.db, [player_feature(
                game=game, player="p1", day="2026-12-09", available=T0)])
            adv.store_player_features(self.db, [player_feature(
                game=game, player="p1", day="2026-12-12", available=T2,
                usage=30.0)])
        self.db.commit()
        # Season-scoped sidecar expiry only removes the 2027 old revision.
        result = fr.expire_sidecar_where(
            self.db, fr.ADVANCED_PLAYER, version=VER,
            date_after="2026-12-09", reason="test_scope",
            season_codes=["00226"])
        self.assertEqual(result["expired"], 1)
        self.assertEqual(sidecar_count(
            self.db, fr.ADVANCED_PLAYER, game_2026, "p1"), 2)
        self.assertEqual(sidecar_count(
            self.db, fr.ADVANCED_PLAYER, game_2027, "p1"), 1)

        # Re-seed one 2027 old revision, then protect it with a snapshot pin.
        adv.store_player_features(self.db, [player_feature(
            game=game_2027, player="p1", day="2026-12-09", available=T0,
            usage=5.0, source="reseed-source")])
        insert_snapshot(self.db, T1)
        self.db.commit()
        pins = fr.collect_advanced_protection_pins(self.db)
        protected = fr.expire_sidecar_where(
            self.db, fr.ADVANCED_PLAYER, version=VER,
            date_after="2026-12-09", reason="test_pin",
            season_codes=["00226"], pins=pins)
        self.assertEqual(protected["expired"], 0)
        self.assertGreaterEqual(
            sidecar_count(self.db, fr.ADVANCED_PLAYER, game_2027, "p1"), 2)

    def test_rollback_on_apply_failure_restores_rows_and_audits(self):
        for game, team in (("0022600701", "DEN"), ("0022600702", "LAL")):
            adv.store_team_features(self.db, [team_feature(
                game=game, team=team, day="2026-12-09", available=T0)])
            adv.store_team_features(self.db, [team_feature(
                game=game, team=team, day="2026-12-12", available=T2,
                pace=103.0)])
        adv.store_player_features(self.db, [player_feature(
            game="0022600703", player="p1", day="2026-12-09", available=T0)])
        adv.store_player_features(self.db, [player_feature(
            game="0022600703", player="p1", day="2026-12-12", available=T2,
            usage=30.0)])
        self.db.commit()
        before_legacy = self.db.execute(
            "SELECT COUNT(*) FROM player_advanced_features").fetchone()[0] + \
            self.db.execute(
                "SELECT COUNT(*) FROM team_advanced_features").fetchone()[0]
        before_sidecar = self.db.execute(
            "SELECT COUNT(*) FROM feature_revisions").fetchone()[0]
        original = fr._insert_compact_advanced_expiration
        calls = {"count": 0}

        def fail_on_second(db, **kwargs):
            calls["count"] += 1
            if calls["count"] >= 2:
                raise RuntimeError("synthetic compact audit failure")
            return original(db, **kwargs)

        with mock.patch.object(
                fr, "_insert_compact_advanced_expiration", side_effect=fail_on_second):
            with self.assertRaises(RuntimeError):
                adv.prune_advanced_features(
                    self.db, before_date="2026-12-31", apply=True)
        self.assertGreaterEqual(calls["count"], 2)
        self.assertEqual(self.db.execute(
            "SELECT COUNT(*) FROM player_advanced_features").fetchone()[0] + \
            self.db.execute(
                "SELECT COUNT(*) FROM team_advanced_features").fetchone()[0],
            before_legacy)
        self.assertEqual(self.db.execute(
            "SELECT COUNT(*) FROM feature_revisions").fetchone()[0],
            before_sidecar)
        self.assertEqual(self.db.execute(
            "SELECT COUNT(*) FROM feature_revision_expirations").fetchone()[0], 0)
        self.assertEqual(self.db.execute(
            "SELECT COUNT(*) FROM compact_input_expirations").fetchone()[0], 0)
        self.assertEqual(fr.resolve_feature_at(
            self.db, fr.ADVANCED_PLAYER, "0022600703", "p1",
            as_of=T1)["status"], fr.STATUS_AVAILABLE)

        # Same rollback guarantee through extract(..., prune_stale=True).
        stale_game = "0022500017"
        adv.store_player_features(self.db, [player_feature(
            game=stale_game, player="1001", day="2026-01-20",
            available="2026-01-21T12:00:00+00:00", usage=10.0)])
        self.db.commit()
        with mock.patch.object(
                fr, "_insert_compact_advanced_expiration",
                side_effect=RuntimeError("synthetic prune-stale audit failure")):
            with self.assertRaises(RuntimeError):
                adv.extract_advanced_features(
                    self.db, [2026], source_dir=self.archive_dir,
                    cutoff="2026-01-16", source_revision="d30-rollback",
                    computed_at="2026-01-20T00:00:00+00:00",
                    prune_stale=True)
        self.assertEqual(legacy_count(
            self.db, "player_advanced_features", stale_game, "1001"), 1)
        self.assertEqual(sidecar_count(
            self.db, fr.ADVANCED_PLAYER, stale_game, "1001"), 1)
        self.assertEqual(self.db.execute(
            "SELECT COUNT(*) FROM feature_revision_expirations").fetchone()[0], 0)

    def test_compact_run_defaults_and_read_only_dry_run(self):
        game = "0022600801"
        adv.store_player_features(self.db, [player_feature(
            game=game, player="p1", day="2026-12-09", available=T0)])
        adv.store_player_features(self.db, [player_feature(
            game=game, player="p1", day="2026-12-12", available=T2,
            usage=30.0)])
        # Freeze compact-run defaults: compact expiry still requires an
        # explicit window and normal refresh maintenance does not expire it.
        with self.assertRaises(ValueError):
            input_retention.expire_compact_inputs(self.db)
        service._apply_refresh_retention(
            self.db, "L", "7", now=__import__("datetime").datetime(
                2026, 12, 25, tzinfo=__import__("datetime").timezone.utc),
            retention_days=None)
        self.assertEqual(legacy_count(
            self.db, "player_advanced_features", game, "p1"), 2)
        self.assertEqual(sidecar_count(self.db, fr.ADVANCED_PLAYER, game, "p1"), 2)

        # Standalone prune default remains a non-mutating dry run that works
        # on a read-only SQLite connection (D09 coordination).
        before_bytes = self.db_path.read_bytes()
        ro = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        try:
            dry = adv.prune_advanced_features(
                ro, before_date="2026-12-31")
        finally:
            ro.close()
        self.assertEqual(dry["mode"], "dry_run")
        self.assertGreaterEqual(dry["eligibleRows"], 2)
        self.assertEqual(dry["expiredRows"], 0)
        self.assertEqual(self.db_path.read_bytes(), before_bytes)
        self.assertEqual(legacy_count(
            self.db, "player_advanced_features", game, "p1"), 2)


# Local game date

PID = "1627750"
LEAGUE = "1"
ROSTER = "7"
TEAM_DEN_ID = "1610612743"
ISSUED_2000_ET = "2026-12-11T01:00:00+00:00"  # 2026-12-10 20:00 ET


def _person(pid=PID, *, team="DEN", nba_team_id=TEAM_DEN_ID):
    person = {"id": str(pid), "name": "Synthetic Player", "team": team}
    if nba_team_id is not None:
        person["nbaTeamId"] = nba_team_id
    return person


def _game(game_id, day, opponent="LAL", tipoff=None, **extra):
    game = {
        "gameId": game_id,
        "date": day,
        "week": 10,
        "opponent": opponent,
        "forecastBasis": "assumes_playing",
        "projectedFpts": {"p50": 30.0},
    }
    if tipoff is not None:
        game["tipoff"] = tipoff
    game.update(extra)
    return game


def _snapshot(issued, forecasts, pid=PID, **person_kwargs):
    return {
        "schemaVersion": 1,
        "leagueId": LEAGUE,
        "leagueName": "Synthetic League",
        "rosterId": ROSTER,
        "issuedAt": issued,
        "currentWeek": 10,
        "season": "2026",
        "scoringVersion": "s1",
        "scoringWeights": {"pts": 1.0},
        "scheduleWeeksByDate": {},
        "scheduleVersion": None,
        "people": {str(pid): _person(pid, **person_kwargs)},
        "forecasts": {str(pid): copy.deepcopy(forecasts)},
        "results": {str(pid): []},
        "roster": [{"playerId": str(pid)}],
        "weekSchedule": {},
    }


def _lookup_result(target_date):
    return {
        "available": True,
        "explanatoryOnly": True,
        "affectsDefaultForecast": False,
        "targetDate": target_date,
        "rolling": {"targetDate": target_date, "window": {"gamesInWindow": 3}},
        "recentGames": [],
    }


_UNSET = object()


def _capturing_lookup(calls, payload=_UNSET, error=None):
    def fake(db, player, **kwargs):
        calls.append({"db": db, "player": player, **kwargs})
        if error is not None:
            raise error
        if payload is not _UNSET:
            return copy.deepcopy(payload)
        return _lookup_result(kwargs.get("target_date"))

    return fake


def _attach(value, pid=PID, response=None, payload=_UNSET, error=None):
    calls = []
    if response is None:
        response = {
            "player": copy.deepcopy(value["people"][str(pid)]),
            "games": copy.deepcopy(value["forecasts"].get(str(pid), [])),
        }
    stub = _capturing_lookup(calls, payload=payload, error=error)
    with mock.patch("fantasy_projections.advanced_stats.lookup_player",
                    side_effect=stub):
        result = service.attach_advanced_context(None, value, pid, response)
    return result, response, calls


def _assert_selected(testcase, result, calls, *, game_id, date_text, opponent,
                     issued, team=TEAM_DEN_ID):
    testcase.assertEqual(len(calls), 1, calls)
    call = calls[0]
    testcase.assertEqual(call["player"], PID)
    testcase.assertEqual(call["as_of"], issued)
    testcase.assertEqual(call["target_date"], date_text)
    testcase.assertEqual(call["game"], game_id)
    testcase.assertEqual(call["opponent"], opponent)
    testcase.assertEqual(call["recent"], 5)
    if team is not None:
        testcase.assertEqual(call["team"], team)
    context = result.get("advancedContext")
    testcase.assertIsInstance(context, dict)
    testcase.assertTrue(context["explanatoryOnly"])
    testcase.assertFalse(context["affectsDefaultForecast"])
    testcase.assertEqual(context["forecastGameId"], game_id)
    testcase.assertEqual(context["forecastDate"], date_text)
    testcase.assertEqual(context["rolling"]["targetDate"], date_text)
    if "targetDate" in context:
        testcase.assertEqual(context["targetDate"], date_text)


class AdvancedContextTargetSelectionTest(unittest.TestCase):
    def test_2000_et_issue_selects_unplayed_same_et_date_game(self):
        games = [
            _game("g1", "2026-12-10", "LAL", "2026-12-11T03:00:00+00:00"),
            _game("g2", "2026-12-12", "BOS", "2026-12-12T00:30:00+00:00"),
        ]
        value = _snapshot(ISSUED_2000_ET, games)
        response = {
            "player": copy.deepcopy(value["people"][PID]),
            "games": copy.deepcopy(games),
        }
        value_before = json.dumps(value, sort_keys=True)
        games_before = copy.deepcopy(response["games"])
        result, returned, calls = _attach(value, response=response)
        self.assertIs(returned, result)
        self.assertEqual(json.dumps(value, sort_keys=True), value_before)
        self.assertEqual(response["games"], games_before)
        _assert_selected(
            self, result, calls, game_id="g1", date_text="2026-12-10",
            opponent="LAL", issued=ISSUED_2000_ET)

    def test_response_without_games_uses_snapshot_forecast_rows(self):
        games = [
            _game("g1", "2026-12-10", "LAL", "2026-12-11T03:00:00+00:00"),
            _game("g2", "2026-12-12", "BOS", "2026-12-12T00:30:00+00:00"),
        ]
        value = _snapshot(ISSUED_2000_ET, games)
        response = {"player": copy.deepcopy(value["people"][PID])}
        result, _, calls = _attach(value, response=response)
        _assert_selected(
            self, result, calls, game_id="g1", date_text="2026-12-10",
            opponent="LAL", issued=ISSUED_2000_ET)

    def test_daytime_issue_before_any_game_date_selects_earliest(self):
        issued = "2026-12-10T15:00:00+00:00"  # 10:00 ET
        games = [
            _game("g1", "2026-12-12", "BOS"),
            _game("g2", "2026-12-14", "NYK"),
        ]
        value = _snapshot(issued, games)
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g1", date_text="2026-12-12",
            opponent="BOS", issued=issued)

    def test_same_et_date_completed_early_game_skips_to_later_same_day_game(self):
        issued = ISSUED_2000_ET
        games = [
            _game("g1", "2026-12-10", "LAL", "2026-12-11T00:00:00+00:00"),
            _game("g2", "2026-12-10", "BOS", "2026-12-11T04:00:00+00:00"),
            _game("g3", "2026-12-12", "NYK", "2026-12-12T00:30:00+00:00"),
        ]
        value = _snapshot(issued, games)
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g2", date_text="2026-12-10",
            opponent="BOS", issued=issued)

    def test_issue_after_tipoff_selects_next_game(self):
        issued = "2026-12-11T04:00:00+00:00"  # 23:00 ET
        games = [
            _game("g1", "2026-12-10", "LAL", "2026-12-11T03:00:00+00:00"),
            _game("g2", "2026-12-12", "BOS", "2026-12-12T00:30:00+00:00"),
        ]
        value = _snapshot(issued, games)
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g2", date_text="2026-12-12",
            opponent="BOS", issued=issued)
        # Tipoff equal to the issue instant is not strictly upcoming.
        boundary = "2026-12-11T03:00:00+00:00"
        boundary_value = _snapshot(boundary, games)
        result2, _, calls2 = _attach(boundary_value)
        _assert_selected(
            self, result2, calls2, game_id="g2", date_text="2026-12-12",
            opponent="BOS", issued=boundary)

    def test_verified_tipoff_overrides_scheduled_tipoff(self):
        issued = ISSUED_2000_ET
        games = [
            _game("g1", "2026-12-10", "LAL", "2026-12-11T04:00:00+00:00",
                  verifiedTipoff="2026-12-11T00:30:00+00:00"),
            _game("g2", "2026-12-12", "BOS", "2026-12-12T00:30:00+00:00"),
        ]
        value = _snapshot(issued, games)
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g2", date_text="2026-12-12",
            opponent="BOS", issued=issued)
        delayed = [
            _game("g1", "2026-12-10", "LAL", "2026-12-11T00:00:00+00:00",
                  verifiedTipoff="2026-12-11T03:00:00+00:00"),
            _game("g2", "2026-12-12", "BOS", "2026-12-12T00:30:00+00:00"),
        ]
        delayed_value = _snapshot(issued, delayed)
        result2, _, calls2 = _attach(delayed_value)
        _assert_selected(
            self, result2, calls2, game_id="g1", date_text="2026-12-10",
            opponent="LAL", issued=issued)

    def test_et_date_conversion_respects_daylight_saving_time(self):
        issued = "2026-07-11T00:30:00+00:00"  # 2026-07-10 20:30 EDT
        games = [
            _game("g1", "2026-07-10", "LAL", "2026-07-11T02:00:00+00:00"),
            _game("g2", "2026-07-12", "BOS", "2026-07-12T00:00:00+00:00"),
        ]
        value = _snapshot(issued, games)
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g1", date_text="2026-07-10",
            opponent="LAL", issued=issued)

    def test_late_completed_previous_et_day_game_skipped_and_absent_case(self):
        issued = "2026-12-10T12:00:00+00:00"  # 07:00 ET 12-10
        completed = _game(
            "g_late", "2026-12-09", "LAL", "2026-12-10T03:00:00+00:00")
        upcoming = _game(
            "g_next", "2026-12-10", "BOS", "2026-12-11T00:30:00+00:00")
        later = _game(
            "g_later", "2026-12-12", "NYK", "2026-12-12T00:30:00+00:00")
        value = _snapshot(issued, [completed, upcoming, later])
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g_next", date_text="2026-12-10",
            opponent="BOS", issued=issued)
        absent_value = _snapshot(issued, [upcoming, later])
        result2, _, calls2 = _attach(absent_value)
        _assert_selected(
            self, result2, calls2, game_id="g_next", date_text="2026-12-10",
            opponent="BOS", issued=issued)

    def test_date_only_legacy_issued_at_and_date_only_games(self):
        games = [
            _game("g1", "2026-12-10", "LAL"),
            _game("g2", "2026-12-12", "BOS"),
        ]
        value = _snapshot("2026-12-10", games)
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g1", date_text="2026-12-10",
            opponent="LAL", issued="2026-12-10")
        value_next = _snapshot("2026-12-11", games)
        result2, _, calls2 = _attach(value_next)
        _assert_selected(
            self, result2, calls2, game_id="g2", date_text="2026-12-12",
            opponent="BOS", issued="2026-12-11")
        value_full = _snapshot(ISSUED_2000_ET, games)
        result3, _, calls3 = _attach(value_full)
        _assert_selected(
            self, result3, calls3, game_id="g1", date_text="2026-12-10",
            opponent="LAL", issued=ISSUED_2000_ET)

    def test_timestamp_game_date_spelling_normalizes_to_et_date(self):
        issued = ISSUED_2000_ET
        games = [_game("g1", "2026-12-11T01:00:00+00:00", "LAL")]
        value = _snapshot(issued, games)
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g1", date_text="2026-12-10",
            opponent="LAL", issued=issued)

    def test_missing_date_uses_tipoff_et_date_and_handles_missing_both(self):
        issued = ISSUED_2000_ET
        undated = _game("g_undated", None, "LAL", "2026-12-11T03:00:00+00:00")
        del undated["date"]
        later = _game(
            "g_later", "2026-12-12", "BOS", "2026-12-12T00:30:00+00:00")
        value = _snapshot(issued, [undated, later])
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g_undated", date_text="2026-12-10",
            opponent="LAL", issued=issued)
        missing_no_tip = {"gameId": "g_unknown", "opponent": "NYK"}
        value2 = _snapshot(issued, [missing_no_tip, later])
        result2, _, calls2 = _attach(value2)
        _assert_selected(
            self, result2, calls2, game_id="g_later", date_text="2026-12-12",
            opponent="BOS", issued=issued)
        value3 = _snapshot(issued, [missing_no_tip])
        result3, _, calls3 = _attach(value3)
        _assert_selected(
            self, result3, calls3, game_id="g_unknown", date_text=None,
            opponent="NYK", issued=issued)

    def test_all_past_games_preserve_last_stored_fallback(self):
        issued = "2026-12-13T12:00:00+00:00"  # 07:00 ET 12-13
        games = [
            _game("g1", "2026-12-10", "LAL", "2026-12-11T00:30:00+00:00"),
            _game("g2", "2026-12-11", "BOS", "2026-12-12T00:30:00+00:00"),
        ]
        value = _snapshot(issued, games)
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g2", date_text="2026-12-11",
            opponent="BOS", issued=issued)

    def test_stored_forecast_order_preserved_for_equal_date_legacy_rows(self):
        issued = "2026-12-10T15:00:00+00:00"
        games = [
            _game("g_first", "2026-12-12", "LAL"),
            _game("g_second", "2026-12-12", "BOS"),
        ]
        value = _snapshot(issued, games)
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g_first", date_text="2026-12-12",
            opponent="LAL", issued=issued)

    def test_team_falls_back_to_person_team_when_nba_team_id_absent(self):
        games = [_game("g1", "2026-12-12", "BOS")]
        value = _snapshot(
            "2026-12-10T15:00:00+00:00", games, nba_team_id=None, team="DEN")
        result, _, calls = _attach(value)
        _assert_selected(
            self, result, calls, game_id="g1", date_text="2026-12-12",
            opponent="BOS", issued="2026-12-10T15:00:00+00:00", team="DEN")

    def test_stub_payload_target_fields_are_normalized_to_selected_game(self):
        issued = ISSUED_2000_ET
        games = [
            _game("g1", "2026-12-10", "LAL", "2026-12-11T03:00:00+00:00"),
            _game("g2", "2026-12-12", "BOS", "2026-12-12T00:30:00+00:00"),
        ]
        value = _snapshot(issued, games)
        stale_payload = {
            "available": True,
            "explanatoryOnly": True,
            "affectsDefaultForecast": False,
            "targetDate": "2099-01-01",
            "rolling": {"targetDate": "2099-01-01"},
            "recentGames": [],
        }
        result, _, calls = _attach(value, payload=stale_payload)
        _assert_selected(
            self, result, calls, game_id="g1", date_text="2026-12-10",
            opponent="LAL", issued=issued)

    def test_empty_or_non_list_forecasts_return_unchanged_without_lookup(self):
        issued = "2026-12-10T15:00:00+00:00"
        cases = [
            (_snapshot(issued, []), {"player": _person(), "games": []}),
            (_snapshot(issued, []), {"player": _person(), "games": None}),
            (_snapshot(issued, []), {"player": _person()}),
            (_snapshot(issued, []), {"player": _person(), "games": "not-a-list"}),
        ]
        value_games = _snapshot(
            ISSUED_2000_ET,
            [{"gameId": "g1", "date": "2026-12-12", "opponent": "BOS"}])
        value_games["issuedAt"] = ""
        cases.append((
            value_games,
            {"player": _person(),
             "games": [{"gameId": "g1", "date": "2026-12-12", "opponent": "BOS"}]}))
        for value, response in cases:
            before = copy.deepcopy(response)
            stub = mock.Mock(side_effect=AssertionError("lookup must not run"))
            with mock.patch("fantasy_projections.advanced_stats.lookup_player", stub):
                returned = service.attach_advanced_context(None, value, PID, response)
            self.assertIs(returned, response)
            self.assertEqual(response, before)
            self.assertNotIn("advancedContext", response)
            stub.assert_not_called()

    def test_unavailable_malformed_or_failed_lookup_returns_unchanged_response(self):
        issued = ISSUED_2000_ET
        games = [
            _game("g1", "2026-12-10", "LAL", "2026-12-11T03:00:00+00:00"),
            _game("g2", "2026-12-12", "BOS", "2026-12-12T00:30:00+00:00"),
        ]
        value = _snapshot(issued, games)
        payloads = [
            {"available": False, "explanatoryOnly": True,
             "affectsDefaultForecast": False,
             "rolling": {"targetDate": "2026-12-10"}, "recentGames": []},
            None,
            "not-a-dict",
            [],
            {"available": True},
            {"available": True, "rolling": None},
            {"available": True, "rolling": "not-a-dict"},
            {"rolling": {"targetDate": "2026-12-10"}},
        ]
        for payload in payloads:
            response = {
                "player": copy.deepcopy(value["people"][PID]),
                "games": copy.deepcopy(games),
            }
            before = copy.deepcopy(response)
            result, returned, calls = _attach(value, response=response, payload=payload)
            self.assertIs(result, response)
            self.assertEqual(response, before)
            self.assertNotIn("advancedContext", response)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["game"], "g1")
            self.assertEqual(calls[0]["target_date"], "2026-12-10")
            self.assertEqual(calls[0]["as_of"], issued)
        response = {
            "player": copy.deepcopy(value["people"][PID]),
            "games": copy.deepcopy(games),
        }
        before = copy.deepcopy(response)
        result, returned, calls = _attach(
            value, response=response, error=RuntimeError("synthetic failure"))
        self.assertIs(result, response)
        self.assertEqual(response, before)
        self.assertNotIn("advancedContext", response)
        self.assertEqual(calls[0]["game"], "g1")
        self.assertEqual(calls[0]["as_of"], issued)


class PublicPlayerLookupIntegrationTest(unittest.TestCase):
    def setUp(self):
        self._temp = TemporaryDirectory(
            prefix="d40-test-")
        self.db_path = Path(self._temp.name) / "d40.sqlite3"
        self.db = service.connect(self.db_path)
        self.issued = ISSUED_2000_ET
        self.games = [
            _game("g1", "2026-12-10", "LAL", "2026-12-11T03:00:00+00:00"),
            _game("g2", "2026-12-12", "BOS", "2026-12-12T00:30:00+00:00"),
        ]
        self.snapshot = _snapshot(self.issued, self.games)
        self.db.execute(
            "INSERT OR REPLACE INTO snapshots(league,roster,issued,body) "
            "VALUES (?,?,?,?)",
            (LEAGUE, ROSTER, self.issued, service.pack(self.snapshot)))
        self.db.commit()
        self.value = service.snapshot(self.db, LEAGUE, ROSTER)

    def tearDown(self):
        self.db.close()
        self._temp.cleanup()

    def test_cli_player_lookup_selects_same_et_date_game(self):
        from . import __main__ as main_module

        calls = []
        stub = _capturing_lookup(calls)
        buffer = io.StringIO()
        with mock.patch.object(sys, "argv", [
                "fantasy-projections", "--db", str(self.db_path),
                "player-lookup", "--league", LEAGUE, "--roster", ROSTER,
                "--player", PID]):
            with mock.patch(
                    "fantasy_projections.advanced_stats.lookup_player",
                    side_effect=stub):
                with redirect_stdout(buffer):
                    main_module.cli()
        payload = json.loads(buffer.getvalue())
        self.assertEqual([g["gameId"] for g in payload["games"]], ["g1", "g2"])
        _assert_selected(
            self, payload, calls, game_id="g1", date_text="2026-12-10",
            opponent="LAL", issued=self.issued)

    def test_http_player_lookup_route_selects_same_et_date_game(self):
        from . import __main__ as main_module

        calls = []
        stub = _capturing_lookup(calls)
        api_class = main_module.handler(str(self.db_path))
        instance = api_class.__new__(api_class)
        instance.path = (
            f"/api/v1/leagues/{LEAGUE}/players/{PID}/projections"
            f"?rosterId={ROSTER}")
        instance.command = "GET"
        instance.headers = {"Host": "127.0.0.1"}
        replies = []
        instance.reply = lambda data, status=200: replies.append((data, status))
        with mock.patch(
                "fantasy_projections.advanced_stats.lookup_player",
                side_effect=stub):
            instance.run_api()
        self.assertEqual(len(replies), 1)
        payload, status = replies[0]
        self.assertEqual(status, 200)
        self.assertEqual([g["gameId"] for g in payload["games"]], ["g1", "g2"])
        _assert_selected(
            self, payload, calls, game_id="g1", date_text="2026-12-10",
            opponent="LAL", issued=self.issued)


if __name__ == "__main__":
    unittest.main()
