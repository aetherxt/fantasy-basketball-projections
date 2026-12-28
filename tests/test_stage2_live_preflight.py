from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "implementation" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import stage2_live_preflight_20261228 as preflight  # noqa: E402


def _code_hashes(dirty: list[str] | None = None) -> dict:
    return {
        "gitCommit": "test",
        "files": {
            preflight.RUNNER_RELPATH: {
                "sha256": preflight.EXPECTED_RUNNER_SHA256,
            },
            preflight.CANDIDATE_MANIFEST_RELPATH: {
                "sha256": preflight.EXPECTED_CANDIDATE_MANIFEST_SHA256,
            },
            preflight.STAGE2_PACKAGE_MANIFEST_RELPATH: {
                "sha256": preflight.EXPECTED_STAGE2_PACKAGE_MANIFEST_SHA256,
            },
        },
        "dirtyCriticalFiles": list(dirty or []),
    }


def _report(
    now: datetime,
    *,
    window: str = "confirmation",
    mode: str = "confirm-start",
    code: dict | None = None,
    first_capture: bool = True,
    stores: dict | None = None,
    expected_batch_date: str | None = "2027-01-04",
) -> dict:
    return preflight.evaluate_preflight(
        now=now,
        window=window,
        mode=mode,
        code_hashes=code or _code_hashes(),
        main_database={
            "exists": True,
            "sha256": preflight.EXPECTED_MAIN_DB_SHA256,
            "bytes": 1,
        },
        working_database={
            "exists": True,
            "sha256": "working",
            "bytes": 1,
            "quickCheck": "ok",
        },
        free_bytes=preflight.DEFAULT_MIN_FREE_BYTES,
        min_free_bytes=preflight.DEFAULT_MIN_FREE_BYTES,
        stores=stores or {
            "confirmation": {
                "exists": False,
                "indexExists": False,
                "publishedEventCount": 0,
                "publishedCaptureIds": [],
                "indexSha256": None,
            },
            "holdout": {
                "exists": False,
                "indexExists": False,
                "publishedEventCount": 0,
                "publishedCaptureIds": [],
                "indexSha256": None,
            },
        },
        expected_batch_date=expected_batch_date,
        first_capture=first_capture,
    )


class TimingTest(unittest.TestCase):
    def test_prep_window_targets_next_day(self):
        report = _report(
            datetime(2027, 1, 3, 23, 0, tzinfo=timezone.utc))
        self.assertEqual(report["start"]["batchDate"], "2027-01-04")
        self.assertEqual(report["status"], "passed")

    def test_post_midnight_window_targets_same_day(self):
        report = _report(
            datetime(2027, 1, 4, 0, 20, tzinfo=timezone.utc))
        self.assertEqual(report["start"]["batchDate"], "2027-01-04")
        self.assertEqual(report["status"], "passed")

    def test_daytime_is_not_a_confirm_start_window(self):
        report = _report(
            datetime(2027, 1, 3, 12, 0, tzinfo=timezone.utc))
        self.assertFalse(report["start"]["eligible"])
        self.assertEqual(report["status"], "failed")
        failed = {
            check["name"] for check in report["checks"] if not check["passed"]
        }
        self.assertIn("start_window_eligible", failed)

    def test_inspect_mode_does_not_require_start_window(self):
        report = _report(
            datetime(2027, 1, 3, 12, 0, tzinfo=timezone.utc), mode="inspect")
        self.assertEqual(report["status"], "passed")
        self.assertFalse(report["startConfirmation"])

    def test_window_boundaries(self):
        self.assertEqual(
            preflight._window_for_batch("2027-01-04"), "confirmation")
        self.assertEqual(
            preflight._window_for_batch("2027-01-31"), "confirmation")
        self.assertEqual(
            preflight._window_for_batch("2027-02-01"), "holdout")
        self.assertEqual(
            preflight._window_for_batch("2027-03-31"), "holdout")
        self.assertIsNone(preflight._window_for_batch("2027-01-03"))
        self.assertIsNone(preflight._window_for_batch("2027-04-01"))

    def test_expected_batch_date_mismatch_fails(self):
        report = _report(
            datetime(2027, 1, 3, 23, 0, tzinfo=timezone.utc),
            expected_batch_date="2027-01-05",
        )
        self.assertEqual(report["status"], "failed")
        failed = {
            check["name"] for check in report["checks"] if not check["passed"]
        }
        self.assertIn("expected_batch_date_matches", failed)


class StoreAndRecordTest(unittest.TestCase):
    def test_store_state_absent_and_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "store"
            state = preflight._store_state(root)
            self.assertFalse(state["exists"])
            self.assertEqual(state["publishedEventCount"], 0)
            root.mkdir()
            (root / "index.jsonl").write_text(
                json.dumps({"event": "published", "captureId": "capture-1"})
                + "\n"
                + json.dumps({"event": "rejected", "reason": "test"})
                + "\n",
                encoding="utf-8",
            )
            state = preflight._store_state(root)
            self.assertTrue(state["exists"])
            self.assertEqual(state["publishedEventCount"], 1)
            self.assertEqual(state["publishedCaptureIds"], ["capture-1"])

    def test_first_capture_requires_empty_official_stores(self):
        stores = {
            "confirmation": {
                "exists": True,
                "indexExists": True,
                "publishedEventCount": 1,
                "publishedCaptureIds": ["capture-1"],
                "indexSha256": "x",
            },
            "holdout": {
                "exists": False,
                "indexExists": False,
                "publishedEventCount": 0,
                "publishedCaptureIds": [],
                "indexSha256": None,
            },
        }
        report = _report(
            datetime(2027, 1, 3, 23, 0, tzinfo=timezone.utc),
            stores=stores,
        )
        self.assertEqual(report["status"], "failed")
        failed = {
            check["name"] for check in report["checks"] if not check["passed"]
        }
        self.assertIn("first_capture_confirmation_store_empty", failed)

    def test_dirty_critical_code_fails(self):
        report = _report(
            datetime(2027, 1, 3, 23, 0, tzinfo=timezone.utc),
            code=_code_hashes([" M fantasy_projections/model.py"]),
        )
        self.assertEqual(report["status"], "failed")
        failed = {
            check["name"] for check in report["checks"] if not check["passed"]
        }
        self.assertIn("critical_code_clean", failed)

    def test_record_write_is_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.json"
            report = _report(
                datetime(2027, 1, 3, 23, 0, tzinfo=timezone.utc))
            written = preflight._write_exclusive_record(path, report)
            self.assertTrue(path.exists())
            self.assertEqual(written["sha256"], preflight._sha256_file(path))
            with self.assertRaises(FileExistsError):
                preflight._write_exclusive_record(path, copy.deepcopy(report))
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8"))["status"],
                "passed",
            )


if __name__ == "__main__":
    unittest.main()
