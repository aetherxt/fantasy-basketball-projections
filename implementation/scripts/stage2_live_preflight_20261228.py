#!/usr/bin/env python3
"""Read-only Stage 2 live-capture preflight and start confirmation.

This utility never fetches sources, publishes captures, loads grading
outcomes, or changes production serving. It verifies the frozen critical
code/candidate hashes, the main database hash, the private working database
integrity, storage reserve, official-store state and the UTC start window, and
can write a timestamped start-confirmation record for the audit trail.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True

SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[2]
if str(SCRIPT_PATH.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_PATH.parent))

import stage2_live_capture_20261228 as capture  # noqa: E402

EXPECTED_RUNNER_SHA256 = (
    "d61bf1079823c36eec4f55a36ddaf4d40a730937f94dc4c7f6b6aa3282bc068d"
)
EXPECTED_CANDIDATE_MANIFEST_SHA256 = (
    "ec1b28cc08356391b8b644f9eb75cef122a3d3ff073517efb4d8ca0716b253e5"
)
EXPECTED_STAGE2_PACKAGE_MANIFEST_SHA256 = (
    "f56e2f99c94559bdc8b72d3f68777722f243f73a1ace4aff25929cb4b9703b2e"
)
EXPECTED_MAIN_DB_SHA256 = (
    "3b8ae1819d50515bc90b14da9da36d4eda9c64871c50eab850010fc5bb916693"
)
DEFAULT_MIN_FREE_BYTES = 1_073_741_824

RUNNER_RELPATH = "implementation/scripts/stage2_live_capture_20261228.py"
CANDIDATE_MANIFEST_RELPATH = (
    "implementation/stage2-pre-capture-20261228/candidate-freeze-manifest.json"
)
STAGE2_PACKAGE_MANIFEST_RELPATH = (
    "implementation/stage2-pre-capture-20261228/stage2-pre-capture-manifest.json"
)

STORE_ROOTS = {
    "confirmation": capture.DEFAULT_ROOT / "confirmation",
    "holdout": capture.DEFAULT_ROOT / "holdout",
}


def _utc_iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    return capture.sha256_file(path)


def _store_state(store_root: Path) -> dict:
    index = store_root / "index.jsonl"
    state = {
        "exists": store_root.exists(),
        "indexExists": index.exists(),
        "publishedEventCount": 0,
        "publishedCaptureIds": [],
        "indexSha256": None,
    }
    if not index.exists():
        return state
    state["indexSha256"] = _sha256_file(index)
    events = []
    with index.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                events.append(json.loads(line))
    published = [event for event in events if event.get("event") == "published"]
    state["publishedEventCount"] = len(published)
    state["publishedCaptureIds"] = sorted(
        str(event["captureId"]) for event in published
    )
    return state


def _database_state(path: Path, *, check_integrity: bool = False) -> dict:
    state = {
        "path": capture._relpath(path),
        "exists": path.exists(),
        "bytes": None,
        "sha256": None,
        "quickCheck": None,
    }
    if not path.exists():
        return state
    state["bytes"] = path.stat().st_size
    state["sha256"] = _sha256_file(path)
    if check_integrity:
        connection = None
        try:
            connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            row = connection.execute("PRAGMA quick_check").fetchone()
            state["quickCheck"] = str(row[0]) if row else None
        except Exception as exc:  # pragma: no cover - defensive reporting
            state["quickCheck"] = f"error: {exc}"
        finally:
            if connection is not None:
                connection.close()
    return state


def _free_bytes(path: Path = ROOT) -> int:
    stat = os.statvfs(path)
    return int(stat.f_bavail * stat.f_frsize)


def _check(name: str, passed: bool, detail: str) -> dict:
    return {"name": name, "passed": bool(passed), "detail": detail}


def _window_for_batch(batch_date: str) -> str | None:
    for name, (start, end) in capture.WINDOWS.items():
        if start <= batch_date <= end:
            return name
    return None


def evaluate_preflight(
    *,
    now: datetime,
    window: str,
    mode: str,
    code_hashes: dict,
    main_database: dict,
    working_database: dict,
    free_bytes: int,
    min_free_bytes: int,
    stores: dict,
    expected_batch_date: str | None = None,
    first_capture: bool = False,
) -> dict:
    """Evaluate a preflight from already-collected, read-only facts."""
    code_files = code_hashes.get("files") or {}
    start_error = None
    batch_date = None
    freeze_floor = None
    try:
        batch_date, freeze_floor = capture._batch_date_for_start(now)
    except Exception as exc:
        start_error = str(exc)
    batch_window = _window_for_batch(batch_date) if batch_date else None

    checks = [
        _check(
            "critical_code_clean",
            not code_hashes.get("dirtyCriticalFiles"),
            (
                f"{len(code_hashes.get('dirtyCriticalFiles') or [])} dirty critical "
                "files"
            ),
        ),
        _check(
            "runner_sha_matches_frozen",
            (code_files.get(RUNNER_RELPATH) or {}).get("sha256")
            == EXPECTED_RUNNER_SHA256,
            "live runner SHA-256 compared with the frozen readiness baseline",
        ),
        _check(
            "candidate_manifest_sha_matches_frozen",
            (code_files.get(CANDIDATE_MANIFEST_RELPATH) or {}).get("sha256")
            == EXPECTED_CANDIDATE_MANIFEST_SHA256,
            "candidate freeze manifest SHA-256 compared with the frozen baseline",
        ),
        _check(
            "stage2_package_manifest_sha_matches_frozen",
            (code_files.get(STAGE2_PACKAGE_MANIFEST_RELPATH) or {}).get("sha256")
            == EXPECTED_STAGE2_PACKAGE_MANIFEST_SHA256,
            "Stage 2 package manifest SHA-256 compared with the frozen baseline",
        ),
        _check(
            "main_database_sha_matches",
            bool(main_database.get("exists"))
            and main_database.get("sha256") == EXPECTED_MAIN_DB_SHA256,
            (
                f"main DB SHA-256 is {main_database.get('sha256')!r}; "
                f"expected {EXPECTED_MAIN_DB_SHA256}"
            ),
        ),
        _check(
            "working_database_quick_check",
            bool(working_database.get("exists"))
            and working_database.get("quickCheck") == "ok",
            (
                f"exists={working_database.get('exists')} "
                f"quickCheck={working_database.get('quickCheck')!r}"
            ),
        ),
        _check(
            "free_space_reserve",
            int(free_bytes) >= int(min_free_bytes),
            f"freeBytes={free_bytes} minimumReserveBytes={min_free_bytes}",
        ),
    ]

    if first_capture:
        for store_name in ("confirmation", "holdout"):
            state = stores.get(store_name) or {}
            checks.append(
                _check(
                    f"first_capture_{store_name}_store_empty",
                    int(state.get("publishedEventCount") or 0) == 0,
                    (
                        f"publishedEventCount="
                        f"{state.get('publishedEventCount')!r} "
                        f"indexSha256={state.get('indexSha256')!r}"
                    ),
                )
            )

    if mode == "confirm-start":
        checks.append(
            _check(
                "start_window_eligible",
                batch_date is not None,
                start_error
                or f"batchDate={batch_date} freezeFloor={_utc_iso(freeze_floor)}",
            )
        )
        checks.append(
            _check(
                "batch_date_in_selected_window",
                batch_window == window,
                f"batchDate={batch_date} batchWindow={batch_window!r} selected={window}",
            )
        )
        if expected_batch_date:
            checks.append(
                _check(
                    "expected_batch_date_matches",
                    batch_date == expected_batch_date,
                    f"batchDate={batch_date} expected={expected_batch_date}",
                )
            )

    all_passed = all(item["passed"] for item in checks)
    capture_command = (
        "cd /home/aether/Documents/fantasy/fantasy-projections && "
        "PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python "
        "implementation/scripts/stage2_live_capture_20261228.py "
        f"--mode capture --window {window} "
        f"--min-free-bytes {int(min_free_bytes)}"
    )
    return {
        "schemaVersion": "stage2-live-preflight-1",
        "labels": {
            "stage2Preflight": True,
            "outcomeValuesRead": False,
            "outcomeValuesReported": False,
            "officialCapturePublished": False,
            "activationAllowed": False,
        },
        "generatedAtUtc": _utc_iso(now),
        "mode": mode,
        "window": window,
        "windowRange": list(capture.WINDOWS[window]),
        "firstCaptureAssertion": bool(first_capture),
        "status": "passed" if all_passed else "failed",
        "startConfirmation": bool(mode == "confirm-start" and all_passed),
        "start": {
            "eligible": batch_date is not None,
            "error": start_error,
            "batchDate": batch_date,
            "plannedOrigin": f"{batch_date}T00:00:00Z" if batch_date else None,
            "freezeFloor": _utc_iso(freeze_floor) if freeze_floor else None,
            "batchWindow": batch_window,
            "expectedBatchDate": expected_batch_date,
            "captureCommand": capture_command,
        },
        "checks": checks,
        "expected": {
            "runnerSha256": EXPECTED_RUNNER_SHA256,
            "candidateFreezeManifestSha256": EXPECTED_CANDIDATE_MANIFEST_SHA256,
            "stage2PackageManifestSha256": EXPECTED_STAGE2_PACKAGE_MANIFEST_SHA256,
            "mainDatabaseSha256": EXPECTED_MAIN_DB_SHA256,
            "minimumFreeBytes": int(min_free_bytes),
        },
        "code": code_hashes,
        "mainDatabase": main_database,
        "workingDatabase": working_database,
        "storage": {
            "freeBytes": int(free_bytes),
            "minimumReserveBytes": int(min_free_bytes),
            "stores": stores,
        },
    }


def _write_exclusive_record(path: Path, report: dict) -> dict:
    sidecar = path.with_name(path.name + ".sha256")
    if path.exists() or sidecar.exists():
        raise FileExistsError(f"preflight record already exists: {path}")
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)
    digest = capture.sha256_bytes(payload.encode("utf-8"))
    with sidecar.open("x", encoding="utf-8") as handle:
        handle.write(f"{digest}  {path.name}\n")
    return {
        "path": capture._relpath(path),
        "sha256": digest,
        "sidecar": capture._relpath(sidecar),
    }


def run_preflight(args: argparse.Namespace) -> tuple[dict, int]:
    now = datetime.now(timezone.utc)
    code_hashes = capture.build_code_hashes()
    main_database = _database_state(args.main_db)
    working_database = _database_state(args.working_db, check_integrity=True)
    stores = {name: _store_state(path) for name, path in STORE_ROOTS.items()}
    report = evaluate_preflight(
        now=now,
        window=args.window,
        mode=args.mode,
        code_hashes=code_hashes,
        main_database=main_database,
        working_database=working_database,
        free_bytes=_free_bytes(ROOT),
        min_free_bytes=args.min_free_bytes,
        stores=stores,
        expected_batch_date=args.expected_batch_date,
        first_capture=args.first_capture,
    )
    if report["status"] == "passed":
        output = args.output
        if output is None and args.mode == "confirm-start":
            timestamp = now.strftime("%Y%m%dT%H%M%SZ")
            output = (
                capture.DEFAULT_ROOT
                / "runs"
                / args.window
                / f"pre-start-confirmation-{report['start']['batchDate']}-{timestamp}.json"
            )
        if output is not None:
            output = output if output.is_absolute() else ROOT / output
            report["record"] = _write_exclusive_record(output, report)
    return report, 0 if report["status"] == "passed" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", choices=tuple(capture.WINDOWS), required=True)
    parser.add_argument(
        "--mode", choices=("inspect", "confirm-start"), default="inspect",
        help="inspect does not require the start window; confirm-start does",
    )
    parser.add_argument(
        "--expected-batch-date",
        help="optional YYYY-MM-DD that the computed UTC batch date must equal",
    )
    parser.add_argument(
        "--first-capture", action="store_true",
        help="assert both official stores have no published captures",
    )
    parser.add_argument(
        "--min-free-bytes", type=int, default=DEFAULT_MIN_FREE_BYTES,
    )
    parser.add_argument(
        "--output", type=Path,
        help="optional JSON record path; confirm-start defaults to a run directory",
    )
    parser.add_argument("--main-db", type=Path, default=capture.MAIN_DB)
    parser.add_argument(
        "--working-db", type=Path, default=capture.DEFAULT_WORKING_DB,
    )
    args = parser.parse_args(argv)
    report, code = run_preflight(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
