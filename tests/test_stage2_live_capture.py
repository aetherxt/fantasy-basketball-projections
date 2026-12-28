"""Focused tests for the Stage 2 prospective live capture runner."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "implementation" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import eval_capture_dryrun_20261228 as capture_dryrun  # noqa: E402
import stage2_live_capture_20261228 as live_capture  # noqa: E402


def _case(case_id: str, game_id: str, tipoff: str, *,
          player_id: str = "p1",
          origin: str = "2027-01-04T00:00:00+00:00",
          target_date: str = "2027-01-04") -> dict:
    return {
        "caseId": case_id,
        "gameId": game_id,
        "playerId": player_id,
        "origin": origin,
        "targetDate": target_date,
        "targetScheduledTipoff": tipoff,
        "caseWeight": 1.0,
        "scoringVersion": live_capture.SCORING_VERSION,
        "season": "2026",
    }


def _invoked(case_count: int) -> dict:
    rng = np.random.default_rng(20261228)
    return {
        arm: {
            "draws": rng.normal(10.0, 1.0, size=(case_count, live_capture.DRAW_COUNT)),
            "coverage": [{"status": "usable"} for _ in range(case_count)],
            "armRole": "test",
            "modelVersion": "test-version",
            "modelHash": "test-hash",
            "sourceArtifact": "test-artifact",
            "sourceManifest": "test-manifest",
            "seeds": list(range(case_count)),
            "extra": {},
        }
        for arm in live_capture.LINEUP
    }


class H24SelectionTest(unittest.TestCase):
    def test_next_day_window_and_publication_tolerance(self):
        origin = "2027-01-04T00:00:00+00:00"
        cases = [
            _case(
                f"{origin}|2027-01-04|p1|g1", "g1",
                "2027-01-05T00:00:00+00:00"),
            _case(
                f"{origin}|2027-01-04|p1|g2", "g2",
                "2027-01-05T00:30:00+00:00"),
            _case(
                f"{origin}|2027-01-04|p1|g3", "g3",
                "2027-01-05T00:31:00+00:00"),
        ]
        selected, checks, excluded = live_capture.select_batch_cases(
            cases, origin=origin, target_date="2027-01-04")
        self.assertEqual({case["gameId"] for case in selected}, {"g1", "g2"})
        self.assertEqual({check["gameId"] for check in checks}, {"g1", "g2"})
        self.assertEqual(
            {item["gameId"] for item in excluded}, {"g3"})

        # Publication at 00:31 is late for the 00:00-tip game but remains
        # inside the 24h +/-30m window for the 00:30-tip game.
        selected_late, _, excluded_late = live_capture.select_batch_cases(
            cases, origin=origin, target_date="2027-01-04",
            publication_time="2027-01-04T00:31:00+00:00")
        self.assertEqual(
            {case["gameId"] for case in selected_late}, {"g2"})
        reasons = {
            item["gameId"]: item["reasons"] for item in excluded_late}
        self.assertIn(
            "PUBLICATION_TOO_LATE_FOR_H24_WINDOW", reasons["g1"])

    def test_origin_outside_h24_window_is_excluded(self):
        cases = [
            _case(
                "2027-01-04T00:00:00+00:00|2027-01-04|p1|g1", "g1",
                "2027-01-05T00:00:00+00:00"),
        ]
        selected, _, excluded = live_capture.select_batch_cases(
            cases, origin="2027-01-04T00:31:00+00:00",
            target_date="2027-01-04")
        self.assertEqual(selected, [])
        self.assertIn(
            "ORIGIN_TOO_LATE_FOR_H24_WINDOW",
            excluded[0]["reasons"])

    def test_batch_date_inference(self):
        batch, wait = live_capture._batch_date_for_start(
            datetime(2026, 12, 28, 0, 5, tzinfo=timezone.utc))
        self.assertEqual(batch, "2026-12-28")
        self.assertEqual(wait.date().isoformat(), "2026-12-28")
        batch, wait = live_capture._batch_date_for_start(
            datetime(2026, 12, 28, 23, 35, tzinfo=timezone.utc))
        self.assertEqual(batch, "2026-12-29")
        self.assertEqual(wait.date().isoformat(), "2026-12-29")
        batch, wait = live_capture._batch_date_for_start(
            datetime(2026, 12, 28, 23, 0, tzinfo=timezone.utc))
        self.assertEqual(batch, "2026-12-29")
        batch, wait = live_capture._batch_date_for_start(
            datetime(2026, 12, 28, 22, 30, tzinfo=timezone.utc))
        self.assertEqual(batch, "2026-12-29")
        with self.assertRaises(RuntimeError):
            live_capture._batch_date_for_start(
                datetime(2026, 12, 28, 22, 29, tzinfo=timezone.utc))
        with self.assertRaises(RuntimeError):
            live_capture._batch_date_for_start(
                datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc))


class SourceProjectionTest(unittest.TestCase):
    @staticmethod
    def _keys(payload) -> set[str]:
        found = set()
        if isinstance(payload, dict):
            for key, value in payload.items():
                found.add(str(key))
                found.update(SourceProjectionTest._keys(value))
        elif isinstance(payload, list):
            for value in payload:
                found.update(SourceProjectionTest._keys(value))
        return found

    def test_schedule_projection_removes_scores_and_standings(self):
        raw = {
            "leagueSchedule": {
                "seasonYear": "2026-27",
                "leagueId": "league",
                "week": [{"standings": True}],
                "gameDates": [{"gameDate": "2026-12-01", "games": [{
                    "gameId": "g1",
                    "gameDateTimeUTC": "2026-12-01T00:00:00Z",
                    "gameStatus": 3,
                    "gameStatusText": "Final",
                    "homeTeam": {
                        "teamId": 1, "teamTricode": "AAA",
                        "score": 123, "wins": 5, "losses": 2, "seed": 1,
                    },
                    "awayTeam": {
                        "teamId": 2, "teamTricode": "BBB",
                        "score": 100, "wins": 4, "losses": 3, "seed": 2,
                    },
                }]}],
            }
        }
        stored, projection, redaction = live_capture._sanitized_projection(
            "https://cdn.nba.com/static/json/staticData/"
            "scheduleLeagueV2_1.json",
            json.dumps(raw).encode("utf-8"),
            "2026-12-28T00:00:00+00:00",
        )
        payload = json.loads(stored)
        keys = self._keys(payload)
        self.assertEqual(projection, "scheduleMetadataProjection")
        self.assertFalse(redaction["rawPayloadRetained"])
        self.assertTrue(redaction["rawPayloadRetained"] is False)
        for forbidden in ("score", "wins", "losses", "seed", "standings"):
            self.assertNotIn(forbidden, keys)
        self.assertIn("gameId", keys)
        self.assertIn("gameStatusText", keys)

    def test_roster_projection_removes_fantasy_outcome_fields(self):
        raw = [{
            "roster_id": 1,
            "owner_id": "owner",
            "players": ["p1"],
            "starters": ["p1"],
            "settings": {"fpts": 2000, "wins": 4, "losses": 2},
            "metadata": {"record": "4-2"},
            "player_map": {"p1": "Player"},
        }]
        stored, projection, redaction = live_capture._sanitized_projection(
            "https://api.sleeper.app/v1/league/1/rosters",
            json.dumps(raw).encode("utf-8"),
            "2026-12-28T00:00:00+00:00",
        )
        payload = json.loads(stored)
        self.assertEqual(projection, "sleeperRosterMembershipProjection")
        self.assertFalse(redaction["rawPayloadRetained"])
        self.assertEqual(payload[0]["players"], ["p1"])
        keys = self._keys(payload)
        for forbidden in ("settings", "metadata", "player_map", "fpts", "wins"):
            self.assertNotIn(forbidden, keys)

    def test_raw_injury_payload_is_retained_without_outcomes(self):
        stored, projection, redaction = live_capture._sanitized_projection(
            "https://www.nba.com/players/injury-report",
            b"<html>injury report</html>",
            "2026-12-28T00:00:00+00:00",
        )
        self.assertEqual(projection, "rawSourcePayload")
        self.assertTrue(redaction["rawPayloadRetained"])
        self.assertFalse(redaction["rawOutcomeBearingPayloadRetained"])
        self.assertEqual(stored, b"<html>injury report</html>")

    def test_user_projection_removes_private_fields(self):
        raw = {
            "user_id": "u1",
            "display_name": "Tester",
            "username": "tester",
            "email": "private@example.invalid",
            "cookies": ["private-session"],
        }
        stored, projection, redaction = live_capture._sanitized_projection(
            "https://api.sleeper.app/v1/user/tester",
            json.dumps(raw).encode("utf-8"),
            "2026-12-28T00:00:00+00:00",
        )
        payload = json.loads(stored)
        self.assertEqual(projection, "sleeperUserIdentityProjection")
        self.assertFalse(redaction["rawPayloadRetained"])
        self.assertNotIn("email", payload)
        self.assertNotIn("cookies", payload)


class ManifestPublicationTest(unittest.TestCase):
    def _manifest(self, cases, invoked, *, published_at):
        identity = live_capture._case_identity(cases)
        labels = live_capture._capture_labels("confirmation", False)
        return live_capture.build_capture_manifest(
            identity=identity,
            cases=cases,
            invoked=invoked,
            origin="2027-01-04T00:00:00+00:00",
            target_date="2027-01-04",
            window="confirmation",
            published_at=published_at,
            published_at_source="test",
            invocation_metadata={},
            source_bundle={
                "schemaVersion": "test-source-1",
                "files": [],
                "fetchLog": [],
                "sha256": "test",
            },
            prepared_bundle={
                "schemaVersion": "test-prepared-1",
                "files": {},
                "sourceTreeSha256": "test",
            },
            code={"sha256": "test"},
            labels=labels,
            h24_game_checks=[],
            excluded_games=[],
            origin_evidence={"test": True},
        )

    def test_round_trip_publication_is_idempotent(self):
        tipoff = "2027-01-05T00:00:00+00:00"
        cases = [
            _case(
                "2027-01-04T00:00:00+00:00|2027-01-04|p1|g1",
                "g1", tipoff),
        ]
        manifest, blobs = self._manifest(
            cases, _invoked(1),
            published_at="2027-01-04T00:10:00+00:00")
        with tempfile.TemporaryDirectory() as tmp:
            store = capture_dryrun.CaptureStore(Path(tmp) / "store")
            first = store.publish(
                capture_dryrun.CaptureBatch(manifest, blobs))
            second = store.publish(
                capture_dryrun.CaptureBatch(manifest, blobs))
            self.assertEqual(first["status"], "published")
            self.assertEqual(second["status"], "idempotent")
            self.assertEqual(
                [event["event"] for event in store.events()],
                ["published", "idempotent_recapture"])
            loaded = capture_dryrun.load_capture_store_for_grading(
                Path(tmp) / "store")
            self.assertTrue(loaded["integrity"]["allHashesMatch"])
            self.assertEqual(len(loaded["cases"]), 1)

    def test_store_rejects_post_tip_publication(self):
        tipoff = "2027-01-05T00:00:00+00:00"
        cases = [
            _case(
                "2027-01-04T00:00:00+00:00|2027-01-04|p1|g1",
                "g1", tipoff),
        ]
        manifest, blobs = self._manifest(
            cases, _invoked(1),
            published_at="2027-01-04T00:10:00+00:00")
        late = json.loads(json.dumps(manifest))
        late["publishedAt"] = "2027-01-05T00:00:01+00:00"
        late["captureId"] = capture_dryrun.capture_content_id(late)
        late["contentSha256"] = late["captureId"]
        with tempfile.TemporaryDirectory() as tmp:
            store = capture_dryrun.CaptureStore(Path(tmp) / "store")
            result = store.publish(
                capture_dryrun.CaptureBatch(late, blobs))
            self.assertEqual(result["status"], "rejected")
            self.assertEqual(result["reason"], "LATE_PUBLICATION")

    def test_builder_refuses_post_tip_publication(self):
        tipoff = "2027-01-05T00:00:00+00:00"
        cases = [
            _case(
                "2027-01-04T00:00:00+00:00|2027-01-04|p1|g1",
                "g1", tipoff),
        ]
        with self.assertRaises(ValueError):
            self._manifest(
                cases, _invoked(1),
                published_at="2027-01-05T00:00:01+00:00")

    def test_partial_missing_arm_is_captured_and_gradeable(self):
        tipoff = "2027-01-05T00:00:00+00:00"
        origin = "2027-01-04T00:00:00+00:00"
        cases = [
            _case(
                f"{origin}|2027-01-04|p1|g1", "g1", tipoff,
                player_id="p1"),
            _case(
                f"{origin}|2027-01-04|p2|g1", "g1", tipoff,
                player_id="p2"),
        ]
        case_ids = sorted(case["caseId"] for case in cases)
        invoked = _invoked(2)
        direct = invoked["direct"]
        direct["presentCaseIds"] = [case_ids[0]]
        direct["draws"] = direct["draws"][:1]
        direct["coverage"] = direct["coverage"][:1]
        direct["seeds"] = direct["seeds"][:1]
        direct["missing"] = {
            case_ids[1]: {
                "reason": "NO_SCORE_DRAWS:NO_PLAYED_HISTORY",
                "status": "unavailable",
                "coverage": {
                    "status": "unavailable",
                    "reason": "NO_PLAYED_HISTORY",
                },
                "modelVersion": "test-version",
                "forecastBasis": "unavailable",
            }
        }
        manifest, blobs = self._manifest(
            cases, invoked,
            published_at="2027-01-04T00:10:00+00:00")
        self.assertEqual(
            manifest["armBlobs"]["direct"]["shape"],
            [1, live_capture.DRAW_COUNT])
        self.assertEqual(
            manifest["armBlobs"]["direct"]["presentCases"], 1)
        self.assertEqual(
            manifest["counts"]["arms"]["direct"],
            {"requested": 2, "present": 1, "missing": 1})
        by_id = {case["caseId"]: case for case in manifest["cases"]}
        self.assertEqual(
            by_id[case_ids[0]]["arms"]["direct"]["status"], "present")
        self.assertEqual(
            by_id[case_ids[1]]["arms"]["direct"]["status"], "missing")
        self.assertEqual(
            by_id[case_ids[1]]["arms"]["direct"]["reason"],
            "NO_SCORE_DRAWS:NO_PLAYED_HISTORY")
        self.assertEqual(
            manifest["counts"]["missingReasonCounts"].get(
                "direct:NO_SCORE_DRAWS:NO_PLAYED_HISTORY"), 1)
        with tempfile.TemporaryDirectory() as tmp:
            store = capture_dryrun.CaptureStore(Path(tmp) / "store")
            result = store.publish(
                capture_dryrun.CaptureBatch(manifest, blobs))
            self.assertEqual(result["status"], "published")
            loaded = capture_dryrun.load_capture_store_for_grading(
                Path(tmp) / "store")
            self.assertTrue(loaded["integrity"]["allHashesMatch"])
            self.assertEqual(len(loaded["cases"]), 2)


class ArmInvocationTest(unittest.TestCase):
    def test_missing_draws_and_errors_become_explicit_missing(self):
        tipoff = "2027-01-05T00:00:00+00:00"
        origin = "2027-01-04T00:00:00+00:00"
        cases = [
            _case(
                f"{origin}|2027-01-04|p1|g1", "g1", tipoff,
                player_id="p1"),
            _case(
                f"{origin}|2027-01-04|p2|g1", "g1", tipoff,
                player_id="p2"),
            _case(
                f"{origin}|2027-01-04|p3|g1", "g1", tipoff,
                player_id="p3"),
        ]
        present_id, missing_id, error_id = (
            str(case["caseId"]) for case in cases)
        outputs = {
            present_id: {
                "scoreDraws": np.ones(live_capture.DRAW_COUNT),
                "coverage": {"status": "usable"},
                "seed": 7,
                "modelVersion": "test-version",
                "modelHash": "test-hash",
                "sourceArtifact": "artifact",
                "sourceManifest": "manifest",
                "metadata": {"servingMode": "test"},
            },
            missing_id: {
                "scoreDraws": None,
                "status": "unavailable",
                "coverage": {
                    "status": "unavailable",
                    "reason": "NO_PLAYED_HISTORY",
                },
                "modelVersion": "test-version",
                "modelHash": "test-hash",
                "sourceArtifact": "artifact",
                "sourceManifest": "manifest",
                "metadata": {"servingMode": "test"},
            },
        }
        errors = {
            error_id: {"errorType": "ValueError", "error": "synthetic"},
        }
        result = live_capture._arm_invocation(
            arm="direct", arm_role="test-role", cases=cases,
            outputs=outputs, errors=errors,
            expected_model_version="fallback-version")
        self.assertEqual(result["presentCaseIds"], [present_id])
        self.assertEqual(
            result["draws"].shape, (1, live_capture.DRAW_COUNT))
        self.assertEqual(result["seeds"], [7])
        self.assertIn(missing_id, result["missing"])
        self.assertIn(error_id, result["missing"])
        self.assertEqual(
            result["missing"][missing_id]["reason"],
            "NO_SCORE_DRAWS:NO_PLAYED_HISTORY")
        self.assertEqual(
            result["missing"][error_id]["reason"],
            "SERVING_ERROR:ValueError")


if __name__ == "__main__":
    unittest.main()
