"""Fix 1 reproduction: live publication clock and freeze boundary.

Run from the project root with the pinned interpreter::

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
      model/.venv/bin/python \
      implementation/prospective-2027/part-1-fix-1/reproduce_fix1.py \
      --label baseline --out implementation/prospective-2027/part-1-fix-1/reproduction-baseline.json

No ``data/`` tree is required: the origin slot is the synthetic helper
``tests.test_pretip_capture._synthetic_slot`` and ``_prepare_slot`` is mocked
to return that slot; only a tiny placeholder database file is created inside a
temporary capture root.  The frozen protocol is the Part I.4 test protocol
(``tests.test_pretip_grade._frozen_protocol_file``) with
``frozenAtUtc=2026-12-30T20:15:00Z`` and H24 origin ``2026-12-30T20:00:00Z``.

Scenarios (all on fresh temporary roots under a temporary directory):
  * forged_live_now: ``capture --now 2026-12-30T20:01:00Z`` (live path)
  * forged_fixture_clock_before_freeze: ``capture --fixture-clock --now 20:01Z``
  * forged_fixture_clock_at_freeze: ``capture --fixture-clock --now 20:15Z``
  * fixture_clock_after_freeze: ``capture --fixture-clock --now 20:20Z``
  * live_real_clock_no_override: ``capture`` with the real wall clock
  * live_real_clock_audited_override: ``capture --allow-outside-window``

Each scenario records the CLI outcome (report or error), the forecast records'
issue/window evidence, the capture-manifest slot publication/timing evidence,
and -- when a store was published -- a grader run over the resulting package.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import pretip_capture as capture  # noqa: E402
from model import pretip_grade as grader  # noqa: E402
from model import prospective_contract as pc  # noqa: E402
from tests import test_pretip_capture as capture_support  # noqa: E402
from tests import test_pretip_grade as grade_support  # noqa: E402

ORIGIN = "2026-12-30T20:00:00Z"
TIPOFF = "2026-12-31T20:00:00Z"
FREEZE = "2026-12-30T20:15:00Z"
TARGET = "2026-12-31"
GAME = "0022600480"
PLAYER = "900001"
PROTOCOL_FROZEN_NOW = "2026-12-30T20:15:00Z"


def _iso_now() -> str:
    return pc.iso_utc(datetime.now(timezone.utc))


def _args(root: Path, protocol_file: Path, db: Path, *, now, fixture_clock,
          allow_outside_window=False):
    return argparse.Namespace(
        capture_root=root, store=None, universe=None, capture_manifest=None,
        staging_dir=None, protocol_file=protocol_file, db=db, slot="H24",
        offset_hours=None, tuning=None, prior_pool=None, prior_pool_meta=None,
        require_frozen=False, allow_draft=False,
        allow_outside_window=allow_outside_window, consumed_cutoff=None,
        origin=ORIGIN, json_out=None, now=now,
        # Fix 1 clock-mode attributes (ignored by the pre-fix baseline).
        fixture_clock=fixture_clock, clock_mode=("fixture" if fixture_clock else None))


def _read_store_evidence(root: Path) -> dict:
    store = root / "store"
    out = {"storeExists": store.exists(), "records": [], "captureManifest": None,
           "publication": None, "timing": None}
    records_path = store / "forecast-records.jsonl"
    if records_path.exists():
        for line in records_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            provenance = record.get("provenance") or {}
            consumed = provenance.get("consumedEvidence") or {}
            publication = consumed.get("publication") if isinstance(
                consumed, dict) else None
            out["records"].append({
                "arm": record.get("arm"),
                "caseKey": (record.get("case") or {}).get("caseKey"),
                "actualIssueUtc": record.get("actualIssueUtc"),
                "diagnostic": record.get("diagnostic"),
                "provenanceKind": provenance.get("kind"),
                "lateIssuance": record.get("lateIssuance"),
                "withinPublicationWindow": (publication or {}).get(
                    "withinPublicationWindow"),
                "beforeVerifiedTipoff": (publication or {}).get(
                    "beforeVerifiedTipoff"),
                "publicationWallClockUtc": (publication or {}).get(
                    "wallClockUtc"),
                "publicationClockMode": (publication or {}).get("clockMode"),
                "publicationActualCommitUtc": (publication or {}).get(
                    "actualCommitUtc"),
                "timing": provenance.get("timing"),
            })
    manifest_path = root / "capture-manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        out["captureManifest"] = {
            "protocol": manifest.get("protocol"),
            "capturePolicy": manifest.get("capturePolicy"),
            "slots": [{
                "originSlot": slot.get("originSlot"),
                "actualIssueUtc": slot.get("actualIssueUtc"),
                "publishedAtUtc": slot.get("publishedAtUtc"),
                "actualCommitUtc": slot.get("actualCommitUtc"),
                "diagnostic": slot.get("diagnostic"),
                "clockMode": slot.get("clockMode"),
                "auditedTimingOverride": slot.get("auditedTimingOverride"),
                "publication": slot.get("publication"),
                "timing": slot.get("timing"),
                "source": slot.get("source"),
                "records": slot.get("records"),
            } for slot in (manifest.get("slots") or [])],
        }
        if out["captureManifest"]["slots"]:
            slot = out["captureManifest"]["slots"][0]
            out["publication"] = slot.get("publication")
            out["timing"] = slot.get("timing")
    return out


def _grade_package(root: Path, frozen, protocol_sha: str) -> dict:
    store = root / "store"
    universe = root / "universe.jsonl"
    capture_manifest = root / "capture-manifest.json"
    labels_specs = [{
        "player": PLAYER, "game": GAME, "tipoff": TIPOFF, "target": TARGET,
        "box": grade_support.NORMAL_BOX, "minutes": 24.0,
    }]
    labels_dir = grade_support._build_labels(root / "labels", labels_specs)
    try:
        inputs = grader.load_capture_inputs(
            store, universe_path=universe,
            capture_manifest_path=capture_manifest)
        label_package = grader.load_final_package(labels_dir)
        scorecard = grader.run_grade(
            protocol=frozen, capture_inputs=inputs,
            label_package=label_package, protocol_sha256=protocol_sha)
    except Exception as error:  # noqa: BLE001 - evidence capture
        return {"ok": False, "error": f"{type(error).__name__}: {error}"}
    release = scorecard.get("releaseEligibility") or {}
    return {
        "ok": True,
        "explicitPairs": (scorecard.get("matched") or {}).get("explicitPairs"),
        "releaseEligiblePairs": (scorecard.get("matched") or {}).get(
            "releaseEligiblePairs"),
        "packageEligible": release.get("packageEligible"),
        "globalReasons": release.get("globalReasons"),
        "slots": {
            key: {"eligible": value.get("eligible"),
                  "reasons": value.get("reasons")}
            for key, value in (release.get("slots") or {}).items()
        },
        "denied": release.get("denied"),
        "protocolCheckIssues": (scorecard.get("inputs") or {}).get(
            "protocolCheck", {}).get("issues"),
        "warnings": (scorecard.get("inputs") or {}).get("warnings"),
    }


def run_scenario(name: str, *, now, fixture_clock, allow_outside_window=False):
    tmp = Path(tempfile.mkdtemp(prefix=f"fix1-repro-{name}-"))
    try:
        protocol_path, frozen, protocol_sha = \
            grade_support._frozen_protocol_file(
                tmp / "protocol", now=PROTOCOL_FROZEN_NOW)
        root = tmp / "capture"
        db = tmp / "placeholder.sqlite3"
        db.write_bytes(b"fix1-reproduction-placeholder-db\n")
        slot = capture_support._synthetic_slot(
            ORIGIN, tipoff=TIPOFF, player_ids=(PLAYER,),
            game_id=GAME)
        args = _args(root, protocol_path, db, now=now,
                     fixture_clock=fixture_clock,
                     allow_outside_window=allow_outside_window)
        wall_before = _iso_now()
        result = {"scenario": name, "command": {
            "origin": ORIGIN, "now": now, "fixtureClock": fixture_clock,
            "allowOutsideWindow": allow_outside_window,
            "protocolFrozenAtUtc": FREEZE,
        }}
        published = False
        try:
            with mock.patch.object(
                    capture, "_prepare_slot",
                    return_value=(slot, {"databasePath": str(db),
                                         "databaseSha256": pc.sha256_file(db),
                                         "provider": {}})):
                report = capture.run_capture(args)
            published = True
            result["outcome"] = "published"
            result["report"] = report
        except Exception as error:  # noqa: BLE001 - evidence capture
            result["outcome"] = "error"
            result["error"] = {
                "type": type(error).__name__, "message": str(error)}
        wall_after = _iso_now()
        result["wallClockUtc"] = {"before": wall_before, "after": wall_after,
                                  "realWriteIs2027": wall_before.startswith("2027-")}
        evidence = _read_store_evidence(root)
        result["capture"] = evidence
        if published:
            result["grader"] = _grade_package(root, frozen, protocol_sha)
        else:
            result["grader"] = {"skipped": "no store published"}
        return result
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


SCENARIOS = [
    ("forged_live_now", {"now": "2026-12-30T20:01:00Z", "fixture_clock": False}),
    ("forged_fixture_clock_before_freeze",
     {"now": "2026-12-30T20:01:00Z", "fixture_clock": True}),
    ("forged_fixture_clock_at_freeze",
     {"now": "2026-12-30T20:15:00Z", "fixture_clock": True}),
    ("fixture_clock_after_freeze",
     {"now": "2026-12-30T20:20:00Z", "fixture_clock": True}),
    ("live_real_clock_no_override", {"now": None, "fixture_clock": False}),
    ("live_real_clock_audited_override",
     {"now": None, "fixture_clock": False, "allow_outside_window": True}),
]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    payload = {
        "label": args.label,
        "generatedAtUtc": _iso_now(),
        "origin": ORIGIN,
        "tipoff": TIPOFF,
        "protocolFrozenAtUtc": FREEZE,
        "syntheticSource": "tests.test_pretip_capture._synthetic_slot",
        "dataAvailability": (
            "No data/ directory in this checkout; _prepare_slot is mocked to "
            "the synthetic slot and a placeholder DB file is hashed only."),
        "scenarios": {},
    }
    for name, kwargs in SCENARIOS:
        payload["scenarios"][name] = run_scenario(name, **kwargs)
    text = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
