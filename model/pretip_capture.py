"""Pre-tip capture command for the prospective-2027 H24 comparison.

Owns the isolated evaluation capture: origin-known universe enumeration,
publication of the two serving arms (``released_baseline`` and
``recent_workload``), immutable contract-store appends, recovery/resume,
read-only live preflight and the synthetic contract-shaped capture fixture.

CLI (see ``implementation/prospective-2027/part-1-task-3/runbook-addendum.md``)::

    python -m model.pretip_capture preflight --origin 2026-12-30T20:00:00Z --slot H24
    python -m model.pretip_capture capture   --origin 2026-12-30T20:00:00Z --slot H24
    python -m model.pretip_capture resume    --origin 2026-12-30T20:00:00Z --slot H24
    python -m model.pretip_capture fixture   --output model/fixtures/prospective-2027/capture

Layout (default live root ``data/eval/prospective-2027/capture``)::

    store/manifest.json            contract manifest (written once, pinned)
    store/forecast-records.jsonl   immutable contract records (append-only)
    store/append-log.jsonl         append/replay/rejection log
    universe.jsonl                 eligible player-game universe per captured slot
    capture-manifest.json          per-slot universe/game/issue/publication index
    staging/<slotKey>.json.gz      staged predictions + publication metadata
    preflight/<timestamp>.json     read-only preflight reports (optional)

The store is isolated from the main database; the main database is always
opened read-only (``mode=ro`` + ``PRAGMA query_only=ON``).  A live capture uses
a private consistent copy under ``data/eval/prospective-2027/working/`` when a
fresher refresh is available; the exact consumed-source cutoff is recorded.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import prospective_contract as pc
from . import prospective_protocol as pp
from . import pretip_serving as serving

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DB = ROOT / "data/player-projections.sqlite3"
DEFAULT_CAPTURE_ROOT = ROOT / "data/eval/prospective-2027/capture"
DEFAULT_PROTOCOL = (
    ROOT / "implementation/prospective-2027/protocol/protocol.json")
DEFAULT_FIXTURE_ROOT = ROOT / "model/fixtures/prospective-2027/capture"

SCHEMA_CAPTURE_MANIFEST = "prospective-2027-capture-manifest-1"
SCHEMA_SLOT_PREDICTIONS = "prospective-2027-slot-predictions-1"
SCHEMA_STAGING = "prospective-2027-capture-staging-1"
SCHEMA_PREFLIGHT = "prospective-2027-pretip-preflight-1"
SCHEMA_FIXTURE = "prospective-2027-capture-fixture-1"

PUBLICATION_TOLERANCE_MINUTES = 30.0
MIN_FREE_BYTES = 100 * 1024 * 1024  # 100 MiB headroom guard for publication

# Fix 1: live publication uses the actual wall clock.  An explicit clock
# override (``--now``/``actual_issue_utc``/``fixture_commit_utc``) is only
# available in the separate fixture clock mode, and its output is always
# diagnostic / never release-eligible.
CLOCK_MODE_LIVE = "live"
CLOCK_MODE_FIXTURE = "fixture"
CLOCK_MODES = (CLOCK_MODE_LIVE, CLOCK_MODE_FIXTURE)


class PretipCaptureError(RuntimeError):
    """Raised when capture/preflight cannot proceed safely."""


# ---------------------------------------------------------------------------
# Paths, atomic IO, hashing
# ---------------------------------------------------------------------------


def _relpath(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_bytes(payload) -> bytes:
    return (pc.canonical_json(payload) + "\n").encode("utf-8")


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="." + path.name + ".",
                                    suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _write_json_atomic(path: Path, payload) -> None:
    _write_bytes_atomic(
        path, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def _write_jsonl_atomic(path: Path, rows) -> None:
    payload = "".join(pc.canonical_json(row) + "\n" for row in rows)
    _write_bytes_atomic(path, payload.encode("utf-8"))


def _read_json(path: Path, default=None):
    if not Path(path).exists():
        return default
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _slot_key(origin_slot: str) -> str:
    return origin_slot.replace("@", "_").replace(":", "").replace("-", "")


def resolve_paths(*, capture_root=None, store=None, universe=None,
                  capture_manifest=None, staging_dir=None) -> dict:
    root = Path(capture_root).resolve() if capture_root else DEFAULT_CAPTURE_ROOT
    return {
        "capture_root": root,
        "store": Path(store).resolve() if store else root / "store",
        "universe": Path(universe).resolve() if universe else root / "universe.jsonl",
        "capture_manifest": (Path(capture_manifest).resolve()
                             if capture_manifest else root / "capture-manifest.json"),
        "staging_dir": (Path(staging_dir).resolve()
                        if staging_dir else root / "staging"),
    }


def _is_live_root(paths: dict) -> bool:
    """True only for the default live capture root (informational).

    Fix 1 applies live publication rules to *every* capture path by default;
    the only opt-out is the explicit fixture clock mode (``--fixture-clock`` /
    ``--clock-mode fixture``), which is for fixtures/tests only.  This helper
    is retained for reports/backwards compatibility and must not be used to
    decide whether a path gets live rules.
    """
    try:
        return paths["capture_root"] == DEFAULT_CAPTURE_ROOT.resolve()
    except Exception:  # pragma: no cover - defensive
        return False


# ---------------------------------------------------------------------------
# Fix 1: live publication clock, protocol freeze and timing evidence
# ---------------------------------------------------------------------------


def _wall_clock_now() -> str:
    """Actual wall-clock UTC used for live issue and post-append commit evidence.

    Keeping this in one helper makes the live source explicit and testable
    (tests patch this function); production live capture never reads a
    user-supplied clock override.
    """
    return serving.iso_now()


def _resolve_clock_mode(args=None, *, clock_mode=None, fixture_clock=None) -> str:
    """Resolve the capture clock mode: live (default) or fixture-only."""
    mode = clock_mode if clock_mode is not None else getattr(
        args, "clock_mode", None)
    flag = (fixture_clock if fixture_clock is not None
            else getattr(args, "fixture_clock", False))
    if mode in (None, ""):
        mode = CLOCK_MODE_FIXTURE if flag else CLOCK_MODE_LIVE
    mode = str(mode)
    if mode not in CLOCK_MODES:
        raise PretipCaptureError(
            f"unknown clock mode {mode!r}; expected one of {CLOCK_MODES}")
    if flag and mode != CLOCK_MODE_FIXTURE:
        raise PretipCaptureError(
            "--fixture-clock conflicts with --clock-mode live; choose one "
            "clock mode")
    return mode


def _explicit_clock_requested(args=None, *, now=None, actual_issue_utc=None,
                              fixture_commit_utc=None) -> bool:
    values = [now, actual_issue_utc, fixture_commit_utc]
    if args is not None:
        values.append(getattr(args, "now", None))
    return any(value not in (None, "") for value in values)


def _reject_fixture_clock_on_live_store(paths: dict) -> None:
    """Fixture clock mode may never write into the live prospective store area.

    The fixture-only clock path is for fixtures/tests; its output is always
    diagnostic and must not pollute any live prospective capture root
    (including successor roots under ``data/eval/prospective-2027/``).
    """
    live_eval_root = DEFAULT_CAPTURE_ROOT.parent.resolve()
    try:
        root = Path(paths["capture_root"]).resolve()
    except Exception:  # pragma: no cover - defensive
        return
    if root == live_eval_root or live_eval_root in root.parents:
        raise PretipCaptureError(
            "--fixture-clock/--clock-mode fixture is not permitted for the "
            f"live prospective capture area ({_relpath(live_eval_root)}); "
            "use a temporary or scratch capture root for fixture diagnostics")


def _protocol_payload(protocol) -> dict:
    """Return the raw protocol artifact payload (or the protocol mapping)."""
    if not isinstance(protocol, dict):
        return {}
    payload = protocol.get("payload")
    if isinstance(payload, dict):
        return payload
    if isinstance(protocol.get("protocol"), dict):
        return protocol
    return {}


def _protocol_header(protocol) -> dict:
    payload = _protocol_payload(protocol)
    block = payload.get("protocol")
    return block if isinstance(block, dict) else {}


def _protocol_freeze_utc(protocol) -> str | None:
    """Return canonical frozenAtUtc for a frozen protocol, else None.

    A frozen protocol must declare a canonical UTC freeze boundary; a draft
    protocol has no freeze boundary at all.
    """
    status = protocol.get("status") if isinstance(protocol, dict) else None
    if status is None:
        status = _protocol_header(protocol).get("status")
    if status != "frozen":
        return None
    raw = protocol.get("frozenAtUtc") if isinstance(protocol, dict) else None
    if raw is None:
        raw = _protocol_header(protocol).get("frozenAtUtc")
        if raw is None:
            raw = _protocol_payload(protocol).get("frozenAtUtc")
    if not raw:
        raise PretipCaptureError(
            "frozen protocol must declare a canonical frozenAtUtc boundary")
    try:
        canonical = pc.iso_utc(raw)
    except Exception as error:  # noqa: BLE001
        raise PretipCaptureError(
            f"protocol.frozenAtUtc is not a valid UTC timestamp: {raw!r} "
            f"({error})")
    if not isinstance(raw, str) or canonical != raw:
        raise PretipCaptureError(
            "protocol.frozenAtUtc must be canonical UTC "
            f"(YYYY-MM-DDTHH:MM:SSZ), got {raw!r}; freeze evidence must be "
            "unambiguous")
    return canonical


def _protocol_tolerance_minutes(protocol) -> float:
    """Publication tolerance declared by the protocol (default +/-30 min)."""
    payload = _protocol_payload(protocol)
    h24 = payload.get("h24") if isinstance(payload.get("h24"), dict) else {}
    for key in ("publicationToleranceMinutes", "commonOriginToleranceMinutes"):
        value = h24.get(key)
        if value is not None:
            try:
                tolerance = float(value)
            except (TypeError, ValueError):
                raise PretipCaptureError(
                    f"protocol.h24.{key} must be a finite number, got "
                    f"{value!r}")
            if not math.isfinite(tolerance) or tolerance < 0:
                raise PretipCaptureError(
                    f"protocol.h24.{key} must be a non-negative finite "
                    f"number, got {value!r}")
            return tolerance
    return PUBLICATION_TOLERANCE_MINUTES


def _protocol_first_eligible_slot(protocol) -> tuple[str, bool]:
    """Return (canonical first eligible origin slot UTC, explicitly declared).

    v1 fixture protocols in tests may omit the field; in that case fall back
    to ``prospective_protocol.FIRST_ELIGIBLE_SLOT_UTC``.  It is enforced when
    declared or when the protocol is frozen (live publication).
    """
    payload = _protocol_payload(protocol)
    raw = payload.get("firstEligibleSlotUtc")
    declared = raw not in (None, "")
    if not declared:
        eligibility = payload.get("eligibility")
        if isinstance(eligibility, dict):
            raw = eligibility.get("firstEligibleSlotUtc")
            declared = raw not in (None, "")
    if declared:
        try:
            return pc.iso_utc(raw), True
        except Exception as error:  # noqa: BLE001
            raise PretipCaptureError(
                f"protocol.firstEligibleSlotUtc is not a valid UTC timestamp: "
                f"{raw!r} ({error})")
    return pp.FIRST_ELIGIBLE_SLOT_UTC, False


_PROTOCOL_POLICY_CONTAINERS = ("eligibility", "h24", "gates", "cutoffPolicy")
_FIT_CUTOFF_POLICY_KEYS = ("fitCutoffPolicy", "fitCutoffRule", "fitPolicy")


def _extract_fit_cutoff_policy(protocol):
    """Extract the declared fit-cutoff policy from the protocol payload.

    Mirrors the grader's lookup order (top level, eligibility, h24, gates,
    cutoffPolicy / cutoffPolicy.fitCutoff) so the capture store manifest
    records the same rule the grader enforces.
    """
    payload = _protocol_payload(protocol)
    containers = [payload] + [
        payload.get(name) for name in _PROTOCOL_POLICY_CONTAINERS
        if isinstance(payload.get(name), dict)]
    for container in containers:
        for key in _FIT_CUTOFF_POLICY_KEYS:
            value = container.get(key)
            if isinstance(value, dict):
                return dict(value)
            if isinstance(value, str) and value.strip():
                return {"rule": value.strip()}
    cutoff_policy = payload.get("cutoffPolicy")
    if isinstance(cutoff_policy, dict) and isinstance(
            cutoff_policy.get("fitCutoff"), dict):
        return dict(cutoff_policy["fitCutoff"])
    return None


def _fit_cutoff_mode(policy: dict) -> str:
    text = " ".join(str(policy.get(key) or "") for key in (
        "mode", "type", "rule", "description")).lower()
    if "rolling" in text or "per-origin" in text or "per_origin" in text or \
            "each origin" in text:
        return "rolling"
    if "fixed" in text or any(policy.get(key) for key in (
            "cutoffUtc", "fixedCutoffUtc", "effectiveFitCutoffUtc",
            "maxFitCutoffUtc", "fitCutoffUtc", "cutoffDate", "date")):
        return "fixed"
    return "declared"


def _fit_cutoff_summary(protocol) -> dict:
    """Protocol-aware fit-cutoff description used in the store manifest (v2+)."""
    policy = _extract_fit_cutoff_policy(protocol)
    first_eligible, _ = _protocol_first_eligible_slot(protocol)
    if policy is None:
        return {
            "mode": "unspecified",
            "fitCutoffPolicy": None,
            "firstEligibleSlotUtc": first_eligible,
            "fitCutoff": (
                "protocol declares no structured fitCutoffPolicy; the grader "
                "applies its conservative fit-before-first-origin fallback"),
        }
    mode = _fit_cutoff_mode(policy)
    normalized = dict(policy)
    normalized["mode"] = mode
    if mode == "rolling":
        floor = (policy.get("floorUtc") or policy.get("minimumCutoffUtc")
                 or policy.get("notBeforeUtc"))
        if floor:
            normalized["floorUtc"] = pc.iso_utc(floor)
            floor_text = f" and not before the declared floor {normalized['floorUtc']}"
        else:
            floor_text = ""
        prose = (
            "rolling per-origin fit cutoff: each record's fitCutoffUtc must be "
            "strictly before its own scheduled origin" + floor_text +
            "; no prospective refit")
    elif mode == "fixed":
        cutoff = None
        for key in ("cutoffUtc", "fixedCutoffUtc", "effectiveFitCutoffUtc",
                    "maxFitCutoffUtc", "fitCutoffUtc", "cutoffDate", "date"):
            value = policy.get(key)
            if value:
                cutoff = value
                break
        if isinstance(cutoff, str) and len(cutoff) == 10:
            cutoff = cutoff + "T00:00:00Z"
        cutoff_iso = pc.iso_utc(cutoff) if cutoff else None
        if cutoff_iso:
            normalized["cutoffUtc"] = cutoff_iso
        prose = (
            "fixed fit cutoff" +
            (f" {cutoff_iso}" if cutoff_iso else "") +
            ": each record's fitCutoffUtc must not postdate the declared "
            "cutoff; no prospective refit")
    else:
        prose = str(policy.get("rule") or policy.get("description") or
                    "declared fit-cutoff policy")
    return {
        "mode": mode,
        "fitCutoffPolicy": normalized,
        "firstEligibleSlotUtc": first_eligible,
        "fitCutoff": prose,
    }


def _origin_known_tipoffs(rows: list[dict]) -> list[str]:
    """Return canonical origin-known tipoffs for a slot's universe rows."""
    tipoffs = []
    for row in rows:
        value = row.get("scheduledTipoffUtc")
        if value in (None, ""):
            raise PretipCaptureError(
                "universe row has no origin-known scheduledTipoffUtc; cannot "
                "enforce the strict pre-tip publication cutoff")
        try:
            tipoffs.append(pc.iso_utc(value))
        except Exception as error:  # noqa: BLE001
            raise PretipCaptureError(
                f"universe row scheduledTipoffUtc is not valid UTC: "
                f"{value!r} ({error})")
    if not tipoffs:
        raise PretipCaptureError(
            "universe has no origin-known tipoff; cannot enforce the strict "
            "pre-tip publication cutoff")
    return tipoffs


def _publication_timing(*, actual_issue_utc, commit_utc, origin_utc,
                        tipoff_utc, freeze_utc=None,
                        tolerance_minutes=PUBLICATION_TOLERANCE_MINUTES) -> dict:
    """Evaluate the Fix 1 release timing rules for issue and commit evidence.

    A publication qualifies only when BOTH the pre-write issue time and the
    real post-append commit time are strictly after the protocol freeze,
    inside the origin +/- tolerance window, and strictly before the earliest
    origin-known tipoff, and the commit is not before the issue.  A missing
    commit (``commit_utc is None``) never qualifies.
    """
    issue_iso = pc.iso_utc(actual_issue_utc)
    origin_iso = pc.iso_utc(origin_utc)
    tipoff_iso = pc.iso_utc(tipoff_utc)
    freeze_iso = pc.iso_utc(freeze_utc) if freeze_utc else None
    tolerance = float(tolerance_minutes)
    issue_dt = pc.parse_utc(issue_iso)
    origin_dt = pc.parse_utc(origin_iso)
    tipoff_dt = pc.parse_utc(tipoff_iso)
    freeze_dt = pc.parse_utc(freeze_iso) if freeze_iso else None

    def within_window(when: datetime) -> bool:
        return abs((when - origin_dt).total_seconds()) / 60.0 <= \
            tolerance + 1e-9

    issue_within = within_window(issue_dt)
    issue_before = issue_dt < tipoff_dt
    issue_after_freeze = None if freeze_dt is None else issue_dt > freeze_dt
    result = {
        "actualIssueUtc": issue_iso,
        "actualCommitUtc": None,
        "commitEvidencePresent": False,
        "protocolFrozenAtUtc": freeze_iso,
        "scheduledOriginUtc": origin_iso,
        "originKnownTipoffUtc": tipoff_iso,
        "toleranceMinutes": tolerance,
        "issueWithinWindow": issue_within,
        "issueBeforeTipoff": issue_before,
        "issueAfterFreeze": issue_after_freeze,
        "commitWithinWindow": None,
        "commitBeforeTipoff": None,
        "commitAfterFreeze": None,
        "commitNotBeforeIssue": None,
        "bothWithinWindow": False,
        "bothBeforeTipoff": False,
        "bothAfterFreeze": None if freeze_dt is None else False,
        "timingQualified": False,
        "violations": [],
    }
    violations: list[str] = []
    if freeze_dt is not None and not issue_after_freeze:
        violations.append("issue_at_or_before_protocol_freeze")
    if not issue_within:
        violations.append("issue_outside_origin_window")
    if not issue_before:
        violations.append("issue_at_or_after_origin_known_tipoff")
    if commit_utc is None:
        violations.append("commit_evidence_missing")
        result["violations"] = violations
        result["issueDeltaMinutes"] = round(
            (issue_dt - origin_dt).total_seconds() / 60.0, 3)
        return result
    commit_iso = pc.iso_utc(commit_utc)
    commit_dt = pc.parse_utc(commit_iso)
    commit_within = within_window(commit_dt)
    commit_before = commit_dt < tipoff_dt
    commit_after_freeze = None if freeze_dt is None else commit_dt > freeze_dt
    commit_not_before_issue = commit_dt >= issue_dt
    both_within = issue_within and commit_within
    both_before = issue_before and commit_before
    both_after_freeze = (None if freeze_dt is None else
                         bool(issue_after_freeze and commit_after_freeze))
    if freeze_dt is not None and not commit_after_freeze:
        violations.append("commit_at_or_before_protocol_freeze")
    if not commit_within:
        violations.append("commit_outside_origin_window")
    if not commit_before:
        violations.append("commit_at_or_after_origin_known_tipoff")
    if not commit_not_before_issue:
        violations.append("commit_before_issue")
    result.update({
        "actualCommitUtc": commit_iso,
        "commitEvidencePresent": True,
        "commitWithinWindow": commit_within,
        "commitBeforeTipoff": commit_before,
        "commitAfterFreeze": commit_after_freeze,
        "commitNotBeforeIssue": commit_not_before_issue,
        "bothWithinWindow": both_within,
        "bothBeforeTipoff": both_before,
        "bothAfterFreeze": both_after_freeze,
        "commitDeltaMinutes": round(
            (commit_dt - origin_dt).total_seconds() / 60.0, 3),
        "issueDeltaMinutes": round(
            (issue_dt - origin_dt).total_seconds() / 60.0, 3),
        "timingQualified": not violations,
        "violations": list(dict.fromkeys(violations)),
    })
    return result


def _release_timing_verdict(timing: dict, *, diagnostic=False,
                            audited_timing_override=False,
                            fixture_clock=False) -> dict:
    """Combine timing with provenance flags into the release-timing verdict."""
    reasons = list(timing.get("violations") or [])
    if fixture_clock:
        reasons.append("fixture_clock")
    if audited_timing_override:
        reasons.append("audited_timing_override")
    if diagnostic:
        reasons.append("diagnostic_capture")
    reasons = list(dict.fromkeys(reasons))
    return {
        "qualifiesForRelease": not reasons,
        "reasons": reasons,
        "diagnostic": bool(diagnostic),
        "auditedTimingOverride": bool(audited_timing_override),
        "fixtureClock": bool(fixture_clock),
    }


# ---------------------------------------------------------------------------
# Protocol loading
# ---------------------------------------------------------------------------


def load_protocol(path=DEFAULT_PROTOCOL, *, require_frozen: bool = False) -> dict:
    """Load the frozen protocol artifact and return its canonical identity."""
    path = Path(path).resolve()
    if not path.exists():
        raise PretipCaptureError(
            f"protocol artifact not found: {path}; the H24 protocol must be "
            "frozen before the first eligible publication (Part I.4 owns the "
            "freeze under implementation/prospective-2027/protocol/)")
    raw_bytes = path.read_bytes()
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise PretipCaptureError(f"protocol artifact is not valid JSON: {error}")
    block = payload.get("protocol") if isinstance(payload, dict) else None
    if not isinstance(block, dict):
        raise PretipCaptureError("protocol artifact has no top-level 'protocol' object")
    for field in ("id", "version", "status"):
        if block.get(field) in (None, ""):
            raise PretipCaptureError(f"protocol artifact missing protocol.{field}")
    status = str(block.get("status"))
    if status not in ("draft", "frozen"):
        raise PretipCaptureError(f"protocol.status must be draft|frozen, got {status!r}")
    frozen_at = block.get("frozenAtUtc") or payload.get("frozenAtUtc")
    frozen_canonical = None
    if status == "frozen":
        if not isinstance(frozen_at, str) or not frozen_at.strip():
            raise PretipCaptureError(
                "frozen protocol artifact must carry a canonical "
                "protocol.frozenAtUtc boundary")
        try:
            frozen_canonical = pc.iso_utc(frozen_at)
        except Exception as error:  # noqa: BLE001
            raise PretipCaptureError(
                f"protocol.frozenAtUtc is not a valid UTC timestamp: "
                f"{frozen_at!r} ({error})")
        if frozen_canonical != frozen_at:
            raise PretipCaptureError(
                "protocol.frozenAtUtc must be canonical UTC "
                f"(YYYY-MM-DDTHH:MM:SSZ), got {frozen_at!r}; freeze evidence "
                "must be unambiguous")
    elif frozen_at:
        try:
            frozen_canonical = pc.iso_utc(frozen_at)
        except Exception as error:  # noqa: BLE001
            raise PretipCaptureError(
                f"protocol.frozenAtUtc is not a valid UTC timestamp: "
                f"{frozen_at!r} ({error})")
    first_eligible_raw = payload.get("firstEligibleSlotUtc")
    if first_eligible_raw in (None, ""):
        eligibility = payload.get("eligibility")
        if isinstance(eligibility, dict):
            first_eligible_raw = eligibility.get("firstEligibleSlotUtc")
    if first_eligible_raw not in (None, ""):
        try:
            pc.iso_utc(first_eligible_raw)
        except Exception as error:  # noqa: BLE001
            raise PretipCaptureError(
                f"protocol.firstEligibleSlotUtc is not a valid UTC timestamp: "
                f"{first_eligible_raw!r} ({error})")
    if require_frozen and status != "frozen":
        raise PretipCaptureError(
            "protocol is not frozen; refusing to publish H24 records before the "
            "Part I.4 protocol freeze (implementation/prospective-2027/protocol/protocol.json)")
    return {
        "path": str(path),
        "pathRelative": _relpath(path),
        "sha256": _sha256_bytes(raw_bytes),
        "bytes": len(raw_bytes),
        "id": str(block["id"]),
        "version": int(block["version"]),
        "status": status,
        "frozenAtUtc": frozen_canonical if status == "frozen" else (
            pc.iso_utc(frozen_at) if frozen_at else None),
        "name": block.get("name"),
        "part": block.get("part"),
        "rulesSha256": payload.get("rulesSha256"),
        "payload": payload,
    }


def protocol_block(protocol: dict) -> dict:
    return {
        "id": protocol["id"],
        "version": protocol["version"],
        "status": protocol["status"],
        "frozenAtUtc": protocol.get("frozenAtUtc"),
        "sha256": protocol["sha256"],
        "name": protocol.get("name"),
        "part": protocol.get("part"),
        "rulesSha256": protocol.get("rulesSha256"),
        "path": protocol.get("pathRelative"),
    }


def _verify_store_protocol(store_manifest: dict, protocol: dict) -> None:
    if store_manifest is None:
        return
    block = store_manifest.get("protocol") or {}
    checks = (
        ("id", block.get("id"), protocol["id"]),
        ("version", block.get("version"), protocol["version"]),
        ("status", block.get("status"), protocol["status"]),
        ("sha256", block.get("sha256"), protocol["sha256"]),
    )
    for name, stored, supplied in checks:
        if stored != supplied:
            raise PretipCaptureError(
                "store manifest protocol does not match the supplied protocol "
                f"file ({name}: stored {stored!r} != supplied {supplied!r}); "
                "start a new protocol version/store rather than retro-editing")


# ---------------------------------------------------------------------------
# Contract manifest for the capture store
# ---------------------------------------------------------------------------


def _source_hashes(slot_predictions: dict, *, database_path=None) -> dict:
    context = slot_predictions["originContext"]
    snapshot = context.get("snapshot") or {}
    snapshot_digest = snapshot.get("digest")
    if not isinstance(snapshot_digest, str) or len(snapshot_digest) != 64:
        snapshot_digest = pc.sha256_canonical(snapshot)
    schedule_payload = context.get("schedule") or {}
    schedule_digest = schedule_payload.get("payloadHash")
    if not isinstance(schedule_digest, str) or len(schedule_digest) != 64:
        schedule_digest = pc.sha256_canonical(schedule_payload)
    database_sha = slot_predictions.get("databaseSha256")
    sources = {
        "database": database_sha,
        "snapshot": snapshot_digest,
        "scheduleRevision": schedule_digest,
        "baselineModel": slot_predictions["baselineFitSha256"],
        "recentWorkload": slot_predictions["recentFitSha256"],
        "tuning": slot_predictions["recentArtifacts"]["tuningSha256"],
        "priorPool": slot_predictions["recentArtifacts"]["priorPoolSha256"],
        "priorPoolMeta": slot_predictions["recentArtifacts"]["priorPoolMetaSha256"],
    }
    return {key: value for key, value in sorted(sources.items()) if value}


def build_store_manifest(slot_predictions: dict, protocol: dict, *,
                         database_path=None) -> dict:
    """Build the capture store's contract manifest from the first publication."""
    context = slot_predictions["originContext"]
    baseline_cutoff = serving._date_start_utc(slot_predictions["knownDateBound"])
    baseline_identity = slot_predictions["baselineFitIdentity"]
    protocol_version = int(protocol.get("version") or 0)
    protocol_aware = protocol_version >= 2
    fit_summary = _fit_cutoff_summary(protocol) if protocol_aware else None
    publication_tolerance = (
        _protocol_tolerance_minutes(protocol) if protocol_aware
        else PUBLICATION_TOLERANCE_MINUTES)
    first_eligible_slot = (
        _protocol_first_eligible_slot(protocol)[0] if protocol_aware
        else None)
    baseline_fit_policy = (
        "released quarter-role-closing-6 model; released calibration "
        "artifact/historical reference fit cutoff 2026-12-15 plus "
        "prefix-fitted role/closing/prior components at the origin's "
        "known-date bound (strictly before the origin slot); "
        "effective fitCutoffUtc = max(component cutoffs)")
    candidate_fit_policy = (
        "pinned retained Task 2 diagnostic-block prior pool and "
        "recent_workload tuning params; no prospective refit; fit "
        "cutoff strictly before the first origin")
    if protocol_aware and fit_summary is not None:
        baseline_fit_policy = (
            "released quarter-role-closing-6 model; released calibration "
            "artifact/historical reference fit cutoff 2026-12-15 plus "
            "prefix-fitted role/closing/prior components at the origin's "
            "known-date bound; effective fitCutoffUtc = max(component "
            "cutoffs); " + fit_summary["fitCutoff"])
        candidate_fit_policy = (
            "pinned retained Task 2 diagnostic-block prior pool and "
            "recent_workload tuning params; no prospective refit; " +
            fit_summary["fitCutoff"])
    # v1 store manifest bytes are preserved exactly; the Fix 1 clock/commit
    # policy text is added only for a successor (v2+) protocol store.
    capture_policy = {
        "schemaVersion": SCHEMA_CAPTURE_MANIFEST,
        "actualIssueUtc": "real wall-clock UTC at publication",
        "publicationWindow": (
            "symmetric +/-30 min around the scheduled origin slot; "
            "post-tip issuance flagged lateIssuance=true"),
        "resume": (
            "idempotent replay of identical rows; conflicting duplicate "
            "rejected atomically; interruption before publication leaves "
            "the store unchanged and staging recoverable"),
        "evidenceSeparation": (
            "forecast records store evidenceIds/provenance only; final "
            "labels and outcome evidence live in the separate grader "
            "final-label package"),
    }
    if protocol_aware:
        capture_policy.update({
            "actualIssueUtc": (
                "real wall-clock UTC immediately before publication; "
                "explicit clock overrides exist only in fixture clock mode "
                "and are diagnostic/never release-eligible"),
            "actualCommitUtc": (
                "real wall-clock UTC measured after the atomic store append "
                "and post-append read; recorded per slot in the capture "
                "manifest and staging publication evidence"),
            "publicationWindow": (
                "symmetric +/-30 min around the scheduled origin slot; BOTH "
                "issue and commit must be inside the window, after the "
                "protocol freeze and strictly before the origin-known tipoff; "
                "post-tip issuance flagged lateIssuance=true"),
            "clockPolicy": {
                "live": (
                    "default for every capture path: actual wall clock for "
                    "issue and commit; --now/explicit overrides rejected"),
                "fixture": (
                    "explicit --fixture-clock/--clock-mode fixture only; "
                    "--now allowed; all records diagnostic=true with "
                    "provenance.kind=retrospective_diagnostic; never "
                    "release-eligible"),
                "auditedOverride": (
                    "--allow-outside-window only for audited exercises; "
                    "output is diagnostic=true and never release-eligible"),
            },
            "firstEligibleSlotUtc": first_eligible_slot,
        })
    calibration_artifact = {
        "fitCutoff": "2026-12-15",
        "version": "quarter-role-closing-5",
        "note": (
            "Historical released calibration reference selected by the released "
            "provider at the origin; recorded per record with the actual "
            "classification and approximation labels."),
    }
    source_hashes = _source_hashes(slot_predictions, database_path=database_path)
    if not source_hashes:
        raise PretipCaptureError("empty sourceHashes for capture manifest")
    return pc.build_manifest(
        protocol=protocol_block(protocol),
        representation={
            "version": "aligned-draws-1",
            "drawCount": serving.DRAW_COUNT,
            "drawIds": f"0..{serving.DRAW_COUNT - 1}",
            "fields": ["minutes", "fpts"],
            "jointGroupIds": "not_used",
            "pairedAcrossArms": True,
        },
        scoring=pc.scoring_block(serving.SCORING_WEIGHTS),
        candidateArtifacts={
            serving.BASELINE_ARM: {
                "version": serving.BASELINE_ARTIFACT_VERSION,
                "sha256": slot_predictions["baselineFitSha256"],
            },
            serving.CANDIDATE_ARM: {
                "version": serving.RECENT_ARTIFACT_VERSION,
                "sha256": slot_predictions["recentFitSha256"],
            },
        },
        sourceHashes=source_hashes,
        fitHashes={
            serving.BASELINE_ARM: {
                "sha256": slot_predictions["baselineFitSha256"],
                "cutoffUtc": baseline_cutoff,
                "calibrationArtifactFitCutoff": calibration_artifact["fitCutoff"],
                "prefixFitKnownDateBound": slot_predictions["knownDateBound"],
                "policy": baseline_fit_policy,
            },
            serving.CANDIDATE_ARM: {
                "sha256": slot_predictions["recentFitSha256"],
                "cutoffUtc": slot_predictions["recentFitCutoffUtc"],
                "priorPoolBlock": serving.RECENT_PRIOR_BLOCK,
                "priorFitCutoffUtc": slot_predictions["recentFitCutoffUtc"],
                "policy": candidate_fit_policy,
            },
        },
        seed={
            "bootstrapSeed": pc.BOOTSTRAP_SEED,
            "bootstrapReplicates": pc.BOOTSTRAP_REPLICATES,
            "caseSeedPolicy": slot_predictions["caseSeedRule"],
            "caseSeedImplementation": "model.ml_features.case_seed",
            "pairedAcrossArms": True,
            "drawIds": f"0..{serving.DRAW_COUNT - 1}",
        },
        originPolicy={
            "primarySlot": serving.PRIMARY_SLOT,
            "slotOffsetHours": 24.0,
            "publicationToleranceMinutes": publication_tolerance,
            "requirePublicationBeforeTipoff": True,
            "secondarySlots": [
                {"slotName": "H3", "slotOffsetHours": 3.0},
                {"slotName": "H48", "slotOffsetHours": 48.0},
            ],
            "originRule": (
                "scheduled origin = origin-known tipoff - slot offset; the "
                "origin-known schedule revision and origin roster snapshot are "
                "fixed at capture; both arms consume only origin-known inputs"),
        },
        cutoffPolicy=(
            {
                "fitCutoff": fit_summary["fitCutoff"],
                "fitCutoffPolicy": fit_summary["fitCutoffPolicy"],
                "firstEligibleSlotUtc": fit_summary["firstEligibleSlotUtc"],
                "consumedSourceCutoff": (
                    "min(scheduled origin, observed-at of the consistent "
                    "private DB snapshot / schedule revision / injury replay); "
                    "never after the origin slot or actual issue/commit time"),
                "lateCorrections": (
                    "retain original forecasts; never retro-edit records"),
            }
            if protocol_aware else
            {
                "fitCutoff": (
                    "strictly before the first H24 origin: released baseline "
                    "calibration artifact fit cutoff 2026-12-15 and prefix fits "
                    "at each origin's known-date bound; recent_workload pinned "
                    "prior pool fit cutoff 2026-12-09T12:00:00Z; no prospective "
                    "refit"),
                "consumedSourceCutoff": (
                    "min(scheduled origin, observed-at of the consistent private "
                    "DB snapshot / schedule revision / injury replay); never "
                    "after the origin slot or actual issue time"),
                "lateCorrections": (
                    "retain original forecasts; never retro-edit records"),
            }
        ),
        eligibility={
            "season": serving.CASE_SEASON,
            "seasonType": "regular",
            "league": serving.LEAGUE,
            "scoringRevision": serving.SCORING_REVISION,
            "universeRule": (
                "all origin-known scheduled player-games on the slot's target "
                "date from the origin-known schedule revision and origin roster "
                "snapshot/team spells, enumerated independently of whether an "
                "arm can forecast; postponed/cancelled games excluded; "
                "rescheduled games use the origin-known tipoff"),
            "independentOfArmForecast": True,
            "debutsIncluded": True,
            "officialInjuryRule": (
                "origin-known durable injury replay status Out/Doubtful -> both "
                "arms emit official_status_zero (reason official_doubtful_or_out)"),
            **({"firstEligibleSlotUtc": first_eligible_slot}
               if protocol_aware else {}),
        },
        labels={
            "finalLabelPackage": "separate (grader input)",
            "producer": "model.pretip_capture",
            "diagnosticOnly": False,
        },
        extra={
            "capturePolicy": capture_policy,
            "baselineCalibrationArtifactReference": calibration_artifact,
            "producer": {
                "module": "model.pretip_serving",
                "command": "python -m model.pretip_capture capture",
                "database": _relpath(database_path) if database_path else None,
                "databaseSha256": slot_predictions.get("databaseSha256"),
            },
        },
    )


# ---------------------------------------------------------------------------
# Staging, universe and capture-manifest maintenance
# ---------------------------------------------------------------------------


def _staging_path(paths: dict, origin_slot: str) -> Path:
    return paths["staging_dir"] / (_slot_key(origin_slot) + ".json.gz")


def _write_staging(paths: dict, payload: dict) -> tuple[Path, str]:
    path = _staging_path(paths, payload["originSlot"])
    data = gzip.compress(
        (json.dumps(payload, sort_keys=True, separators=(",", ":"))
         + "\n").encode("utf-8"), mtime=0)
    _write_bytes_atomic(path, data)
    return path, _sha256_bytes(data)


def _load_staging(paths: dict, origin_slot: str):
    path = _staging_path(paths, origin_slot)
    if not path.exists():
        return None, None, None
    raw = path.read_bytes()
    payload = json.loads(gzip.decompress(raw).decode("utf-8"))
    return payload, path, _sha256_bytes(raw)


def _universe_rows_for_slot(paths: dict, origin_slot: str) -> list[dict]:
    rows = [row for row in _read_jsonl(paths["universe"])
            if row.get("originSlot") == origin_slot]
    rows.sort(key=lambda item: (item.get("gameId"), item.get("playerId")))
    return rows


def _write_universe_slot(paths: dict, origin_slot: str, rows: list[dict]) -> dict:
    existing = [row for row in _read_jsonl(paths["universe"])
                if row.get("originSlot") != origin_slot]
    merged = existing + list(rows)
    merged.sort(key=lambda item: (str(item.get("scheduledOriginUtc")),
                                  str(item.get("gameId")),
                                  str(item.get("playerId"))))
    _write_jsonl_atomic(paths["universe"], merged)
    raw = paths["universe"].read_bytes()
    rows_sorted = sorted(rows, key=lambda item: (item.get("gameId"),
                                                 item.get("playerId")))
    return {
        "path": _relpath(paths["universe"]),
        "sha256": _sha256_bytes(raw),
        "rowCount": len(merged),
        "slotRowCount": len(rows),
        "slotRowsSha256": _sha256_text("".join(
            pc.canonical_json(row) + "\n" for row in rows_sorted)),
    }


def _universe_row_from_record(record: dict) -> dict:
    case = record["case"]
    return {
        "caseKey": case["caseKey"],
        "season": case["season"],
        "gameId": case["gameId"],
        "playerId": case["playerId"],
        "league": case["league"],
        "scoringRevision": case["scoringRevision"],
        "slotName": case["slotName"],
        "scheduledOriginUtc": case["scheduledOriginUtc"],
        "scheduledTipoffUtc": case.get("scheduledTipoffUtc"),
        "targetDate": case.get("targetDate"),
        "originSlot": case["originSlot"],
        "scheduleRevision": record.get("scheduleRevision"),
        "source": "reconstructed_from_existing_store_records",
    }


_CASE_METADATA_FIELDS = (
    "season", "gameId", "playerId", "league", "scoringRevision", "slotName",
    "originSlot", "scheduledOriginUtc", "scheduledTipoffUtc", "targetDate",
)


def _slot_rows_sorted(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda item: (item.get("gameId"),
                                          item.get("playerId")))


def _slot_rows_sha(rows: list[dict]) -> str:
    ordered = _slot_rows_sorted(rows)
    return _sha256_text("".join(
        pc.canonical_json(row) + "\n" for row in ordered))


def _universe_merged_rows(existing_rows: list[dict], origin_slot: str,
                          slot_rows: list[dict]) -> list[dict]:
    merged = [row for row in existing_rows
              if row.get("originSlot") != origin_slot] + list(slot_rows)
    merged.sort(key=lambda item: (str(item.get("scheduledOriginUtc")),
                                  str(item.get("gameId")),
                                  str(item.get("playerId"))))
    return merged


def _universe_sha_for_rows(rows: list[dict]) -> str:
    return _sha256_text("".join(
        pc.canonical_json(row) + "\n" for row in rows))


def _case_key_sha(case_keys: list[str]) -> str:
    return _sha256_text("\n".join(sorted(case_keys)))


def _rows_from_records(records: list[dict]) -> list[dict]:
    by_key: dict[str, dict] = {}
    for record in records:
        row = _universe_row_from_record(record)
        key = row["caseKey"]
        if key in by_key and pc.canonical_json(by_key[key]) != \
                pc.canonical_json(row):
            raise PretipCaptureError(
                f"conflicting stored record cases for {key}: cannot "
                "reconstruct one universe row")
        by_key[key] = row
    return _slot_rows_sorted(list(by_key.values()))


def _row_case_fields(row: dict) -> dict:
    return {
        "season": row["season"], "gameId": str(row["gameId"]),
        "playerId": str(row["playerId"]), "league": str(row["league"]),
        "scoringRevision": str(row["scoringRevision"]),
        "slotName": str(row["slotName"]),
        "originSlot": str(row["originSlot"]),
        "scheduledOriginUtc": str(row["scheduledOriginUtc"]),
        "scheduledTipoffUtc": (str(row["scheduledTipoffUtc"])
                               if row.get("scheduledTipoffUtc") else None),
        "targetDate": (str(row["targetDate"])
                       if row.get("targetDate") else None),
    }


def _validate_rows_against_records(rows: list[dict], records: list[dict],
                                   origin_slot: str) -> dict:
    """Validate a complete universe row roster against immutable store rows."""
    if not rows:
        raise PretipCaptureError(
            f"no universe rows available for {origin_slot}")
    rows_by_key: dict[str, dict] = {}
    for row in rows:
        key = row.get("caseKey")
        if not key:
            raise PretipCaptureError(
                f"universe row for {origin_slot} has no caseKey")
        if row.get("originSlot") != origin_slot:
            raise PretipCaptureError(
                f"universe row {key} originSlot {row.get('originSlot')!r} "
                f"does not match requested {origin_slot!r}")
        if key in rows_by_key:
            raise PretipCaptureError(
                f"duplicate universe caseKey {key} for {origin_slot}")
        rows_by_key[key] = row
    record_cases: dict[str, dict] = {}
    record_arms = set()
    for record in records:
        case = record["case"]
        key = case["caseKey"]
        if record.get("arm") not in serving.ARMS:
            raise PretipCaptureError(
                f"store contains unexpected arm {record.get('arm')!r} for "
                f"{origin_slot}")
        record_arms.add(record["arm"])
        if key not in record_cases:
            record_cases[key] = case
        else:
            for field in _CASE_METADATA_FIELDS:
                if record_cases[key].get(field) != case.get(field):
                    raise PretipCaptureError(
                        f"stored records disagree on case {key} field {field}")
    if set(record_cases) != set(rows_by_key):
        missing = sorted(set(rows_by_key) - set(record_cases))
        unexpected = sorted(set(record_cases) - set(rows_by_key))
        raise PretipCaptureError(
            f"universe and stored records disagree for {origin_slot}: "
            f"missing={missing[:4]} unexpected={unexpected[:4]}")
    for key, row in rows_by_key.items():
        row_case = _row_case_fields(row)
        record_case = record_cases[key]
        differences = [
            field for field in _CASE_METADATA_FIELDS
            if row_case.get(field) != record_case.get(field)]
        if differences:
            raise PretipCaptureError(
                f"universe row {key} disagrees with stored record case on "
                f"{differences}")
    expected_keys = {(arm, key) for key in rows_by_key
                     for arm in serving.ARMS}
    actual_keys = [(record.get("arm"), record["case"]["caseKey"])
                   for record in records]
    if sorted(actual_keys) != sorted(expected_keys) or \
            len(actual_keys) != len(expected_keys):
        raise PretipCaptureError(
            f"stored record set for {origin_slot} does not match the expected "
            f"{len(expected_keys)} rows")
    return rows_by_key


_COMMIT_KEYS = (
    "actualCommitUtc", "commitUtc", "committedAtUtc",
    "publicationCommitUtc", "actualCommitTimeUtc", "commitTimeUtc",
    "actualWriteUtc", "writeUtc", "writeCompletedAtUtc",
)


def _original_commit_evidence(records: list[dict], entry=None,
                              staging_payload=None):
    """Return the original distinct commit time when it is already recorded."""
    def from_container(container, source):
        if not isinstance(container, dict):
            return None
        for key in _COMMIT_KEYS:
            value = container.get(key)
            if value:
                try:
                    return pc.iso_utc(value), f"{source}.{key}"
                except Exception:  # noqa: BLE001
                    return None
        return None

    pluckers = []
    for record in records:
        provenance = record.get("provenance") or {}
        consumed = provenance.get("consumedEvidence")
        publication = consumed.get("publication") if isinstance(
            consumed, dict) else None
        pluckers.extend([
            from_container(record, "record"),
            from_container(record.get("publication"), "record.publication"),
            from_container(record.get("timing"), "record.timing"),
            from_container(record.get("publicationEvidence"),
                           "record.publicationEvidence"),
            from_container(provenance.get("publication"),
                           "record.provenance.publication"),
            from_container(provenance.get("timing"),
                           "record.provenance.timing"),
            from_container(publication,
                           "record.provenance.consumedEvidence.publication"),
        ])
    if staging_payload:
        pluckers.append(from_container(
            staging_payload.get("publication"),
            "staging.publication"))
        pluckers.append(from_container(staging_payload, "staging"))
    if entry:
        pluckers.append(from_container(entry, "captureManifest.slot"))
        pluckers.append(from_container(
            entry.get("publication"),
            "captureManifest.slot.publication"))
        pluckers.append(from_container(
            entry.get("timing"), "captureManifest.slot.timing"))
        if entry.get("publishedAtUtc"):
            try:
                pluckers.append((pc.iso_utc(entry["publishedAtUtc"]),
                                 "captureManifest.slot.publishedAtUtc"))
            except Exception:  # noqa: BLE001
                pluckers.append(None)
    values = [item for item in pluckers if item]
    if not values:
        return None, None
    unique = sorted({value[0] for value in values})
    if len(unique) > 1:
        raise PretipCaptureError(
            "conflicting original publication commit evidence: "
            + ", ".join(unique))
    return values[0]


def _entry_commit_evidence(entry: dict, publication=None, timing=None):
    """Collect a slot entry's declared commit evidence.

    Returns ``(canonical_commit, sources, problem)`` where ``problem`` is a
    conflict/invalid marker when the same slot declares different commit
    values in different containers.  A missing commit evidence value is
    reported as ``(None, [], None)`` -- the grader then denies release with
    ``capture_manifest_commit_time_missing`` rather than inferring the commit
    from the pre-write issue time.
    """
    if publication is None:
        publication = entry.get("publication")
    if timing is None:
        timing = entry.get("timing")
    containers = [
        ("captureManifest.slot", entry),
        ("captureManifest.slot.publication", publication),
        ("captureManifest.slot.timing", timing),
    ]
    values: list[tuple[str, str]] = []
    for name, container in containers:
        if not isinstance(container, dict):
            continue
        for key in _COMMIT_KEYS:
            value = container.get(key)
            if value:
                try:
                    values.append((pc.iso_utc(value), f"{name}.{key}"))
                except Exception:  # noqa: BLE001
                    return None, [], f"{name}.{key}:invalid"
                break
    published = entry.get("publishedAtUtc")
    if published not in (None, ""):
        try:
            values.append((pc.iso_utc(published),
                           "captureManifest.slot.publishedAtUtc"))
        except Exception:  # noqa: BLE001
            return None, [], "captureManifest.slot.publishedAtUtc:invalid"
    if not values:
        return None, [], None
    unique = sorted({value for value, _ in values})
    if len(unique) > 1:
        return None, [source for _, source in values], (
            "conflicting_commit_evidence:" + ",".join(unique))
    return unique[0], [source for _, source in values], None


def _universe_state(paths: dict, origin_slot: str, expected_rows: list[dict],
                    *, strict_rows: bool) -> dict:
    existing_rows = _universe_rows_for_slot(paths, origin_slot)
    expected_by_key = {row["caseKey"]: row for row in expected_rows}
    existing_by_key = {row.get("caseKey"): row for row in existing_rows}
    if not existing_rows:
        return {"status": "missing", "rows": existing_rows,
                "missingKeys": sorted(expected_by_key),
                "conflicts": []}
    extra = sorted(set(existing_by_key) - set(expected_by_key))
    if extra:
        return {"status": "conflict", "rows": existing_rows,
                "missingKeys": [], "conflicts": [
                    f"universe contains caseKeys not in the expected roster: "
                    f"{extra[:4]}"]}
    missing = sorted(set(expected_by_key) - set(existing_by_key))
    if missing:
        return {"status": "incomplete", "rows": existing_rows,
                "missingKeys": missing, "conflicts": []}
    if strict_rows:
        differences = [key for key in expected_by_key
                       if pc.canonical_json(existing_by_key[key]) !=
                       pc.canonical_json(expected_by_key[key])]
        if differences:
            return {"status": "conflict", "rows": existing_rows,
                    "missingKeys": [], "conflicts": [
                        f"universe rows differ from the staged expected rows "
                        f"for {differences[:4]}"]}
    else:
        # Without staging, stored records cannot reproduce extra universe
        # metadata fields; compare the case metadata actually used by the
        # forecast and the case roster.
        for key, expected in expected_by_key.items():
            existing = existing_by_key[key]
            try:
                row_case = _row_case_fields(existing)
                expected_case = _row_case_fields(expected)
                built = serving.case_from_universe_row(existing)
            except Exception as error:  # noqa: BLE001
                return {"status": "conflict", "rows": existing_rows,
                        "missingKeys": [], "conflicts": [
                            f"universe row {key} is invalid: {error}"]}
            differences = [
                field for field in _CASE_METADATA_FIELDS
                if row_case.get(field) != expected_case.get(field)]
            if differences or built.get("caseKey") != key:
                return {"status": "conflict", "rows": existing_rows,
                        "missingKeys": [], "conflicts": [
                            f"universe row {key} disagrees with stored record "
                            f"case on {differences or ['caseKey']}"]}
    return {"status": "complete", "rows": existing_rows,
            "missingKeys": [], "conflicts": []}


def _slot_entry_conflicts(entry: dict, *, origin_slot: str,
                          expected_rows: list[dict], records: list[dict],
                          records_sha: str, protocol: dict,
                          store_manifest: dict | None,
                          staging_sha: str | None) -> dict:
    """Compare a capture-manifest slot entry with expected slot evidence."""
    conflicts: list[str] = []
    missing: list[str] = []
    rows_by_key = {row["caseKey"]: row for row in expected_rows}
    case_keys = sorted(rows_by_key)
    unique_issues = sorted({record["actualIssueUtc"] for record in records})
    unique_cutoffs = sorted({
        record["consumedSourceCutoffUtc"] for record in records})
    unique_arms = sorted({record["arm"] for record in records})
    expected = {
        "originSlot": origin_slot,
        "scheduledOriginUtc": expected_rows[0]["scheduledOriginUtc"],
        "slotName": expected_rows[0]["slotName"],
        "eligibleCaseCount": len(expected_rows),
        "universeRowCount": len(expected_rows),
        "universeRowsSha256": _slot_rows_sha(expected_rows),
        "caseKeys": case_keys,
        "caseKeysSha256": _case_key_sha(case_keys),
        "actualIssueUtc": unique_issues[0] if len(unique_issues) == 1 else None,
        "consumedSourceCutoffUtc": (unique_cutoffs[0]
                                    if len(unique_cutoffs) == 1 else None),
    }
    expected["records"] = {"count": len(records),
                           "recordsSha256": records_sha}
    for key, expected_value in expected.items():
        if expected_value is None:
            missing.append(key)
            continue
        if key == "records":
            continue
        if key not in entry:
            missing.append(key)
        elif entry.get(key) != expected_value:
            conflicts.append(
                f"{key}: manifest={entry.get(key)!r} expected={expected_value!r}")
    if entry.get("records") is not None and \
            isinstance(entry.get("records"), dict):
        for key in ("count", "recordsSha256"):
            expected_value = expected["records"][key]
            if key not in entry["records"]:
                missing.append(f"records.{key}")
            elif entry["records"].get(key) != expected_value:
                conflicts.append(
                    f"records.{key}: manifest={entry['records'].get(key)!r} "
                    f"expected={expected_value!r}")
    if "storeRecordsSha256" in entry and \
            entry.get("storeRecordsSha256") != records_sha:
        conflicts.append("storeRecordsSha256 does not match the store records")
    staging_available = staging_sha is not None
    if "staging" in entry:
        declared_staging = entry.get("staging") or {}
        if staging_sha is not None and declared_staging.get("sha256") and \
                declared_staging.get("sha256") != staging_sha:
            missing.append("staging.sha256")
        if staging_available and declared_staging.get("path") is None:
            missing.append("staging.path")
    elif staging_available:
        missing.append("staging")
    if entry.get("arms") not in (None, unique_arms):
        if entry.get("arms") is not None:
            conflicts.append("arms does not match the stored arm roster")
    publication = entry.get("publication")
    if not isinstance(publication, dict) or not publication:
        missing.append("publication")
    else:
        issue_text = expected["actualIssueUtc"]
        origin_text = expected["scheduledOriginUtc"]
        tolerance = _protocol_tolerance_minutes(protocol)
        issue_dt = None
        try:
            issue_dt = pc.parse_utc(issue_text)
            computed_window = pc.within_publication_window(
                issue_text, origin_text, tolerance)
            tipoffs = [row.get("scheduledTipoffUtc") for row in expected_rows
                       if row.get("scheduledTipoffUtc")]
            computed_before = bool(tipoffs) and all(
                issue_dt < pc.parse_utc(tip) for tip in tipoffs)
        except Exception:  # noqa: BLE001
            computed_window = computed_before = None
        for key, computed in (
                ("withinWindow", computed_window),
                ("beforeTipoff", computed_before),
                ("lateIssuance", (not computed_before
                                  if computed_before is not None else None))):
            if key not in publication:
                missing.append(f"publication.{key}")
            elif computed is not None and publication.get(key) != computed:
                conflicts.append(
                    f"publication.{key}: manifest={publication.get(key)!r} "
                    f"expected={computed!r}")
        if "toleranceMinutes" not in publication:
            missing.append("publication.toleranceMinutes")
        elif float(publication.get("toleranceMinutes")) != \
                float(tolerance):
            conflicts.append("publication.toleranceMinutes mismatch")
        if publication.get("wallClockUtc") not in (
                None, expected["actualIssueUtc"]):
            conflicts.append(
                "publication.wallClockUtc differs from original issue time")
        if publication.get("wallClockUtc") is None:
            missing.append("publication.wallClockUtc")
        commit_iso, commit_sources, commit_problem = _entry_commit_evidence(
            entry, publication)
        if commit_problem:
            conflicts.append(commit_problem)
        elif commit_iso is not None and issue_dt is not None:
            try:
                freeze_iso = _protocol_freeze_utc(protocol)
                tipoff_values = sorted(
                    {row.get("scheduledTipoffUtc") for row in expected_rows
                     if row.get("scheduledTipoffUtc")},
                    key=lambda value: pc.parse_utc(value))
                earliest_tipoff = tipoff_values[0] if tipoff_values else None
                if earliest_tipoff is None:
                    conflicts.append(
                        "expected_rows have no origin-known tipoff for commit "
                        "timing validation")
                else:
                    computed_timing = _publication_timing(
                        actual_issue_utc=expected["actualIssueUtc"],
                        commit_utc=commit_iso,
                        origin_utc=origin_text,
                        tipoff_utc=earliest_tipoff,
                        freeze_utc=freeze_iso,
                        tolerance_minutes=tolerance)
                    for key in (
                            "commitEvidencePresent", "commitWithinWindow",
                            "commitBeforeTipoff", "commitAfterFreeze",
                            "commitNotBeforeIssue", "bothWithinWindow",
                            "bothBeforeTipoff", "bothAfterFreeze",
                            "timingQualified"):
                        if key in publication and \
                                publication.get(key) is not None and \
                                computed_timing.get(key) is not None and \
                                publication.get(key) != computed_timing[key]:
                            conflicts.append(
                                f"publication.{key}: "
                                f"manifest={publication.get(key)!r} "
                                f"expected={computed_timing[key]!r}")
                    verdict = _release_timing_verdict(
                        computed_timing,
                        diagnostic=bool(entry.get("diagnostic")),
                        audited_timing_override=bool(
                            entry.get("auditedTimingOverride")),
                        fixture_clock=(entry.get("clockMode") ==
                                       CLOCK_MODE_FIXTURE))
                    if "qualifiesForRelease" in publication and \
                            publication.get("qualifiesForRelease") is not None \
                            and publication.get("qualifiesForRelease") != \
                            verdict["qualifiesForRelease"]:
                        conflicts.append(
                            "publication.qualifiesForRelease: "
                            f"manifest="
                            f"{publication.get('qualifiesForRelease')!r} "
                            f"expected={verdict['qualifiesForRelease']!r}")
                    timing_block = entry.get("timing")
                    if isinstance(timing_block, dict) and \
                            timing_block.get("actualCommitUtc"):
                        try:
                            if pc.iso_utc(timing_block["actualCommitUtc"]) != \
                                    commit_iso:
                                conflicts.append(
                                    "timing.actualCommitUtc differs from "
                                    "slot commit evidence")
                        except Exception:  # noqa: BLE001
                            conflicts.append("timing.actualCommitUtc invalid")
                    if isinstance(timing_block, dict) and \
                            timing_block.get("qualifiesForRelease") is not None \
                            and timing_block.get("qualifiesForRelease") != \
                            verdict["qualifiesForRelease"]:
                        conflicts.append(
                            "timing.qualifiesForRelease differs from the "
                            "computed release timing verdict")
            except PretipCaptureError as error:
                conflicts.append(str(error))
            except Exception as error:  # noqa: BLE001
                conflicts.append(f"commit timing evidence invalid: {error}")
    return {"conflicts": conflicts, "missing": sorted(set(missing))}


def _slot_entry_from_publication(*, slot_predictions: dict, records: list[dict],
                                 actual_issue_utc: str, published_at_utc: str,
                                 consumed_cutoff_utc: str,
                                 universe_info: dict, staging_path: Path,
                                 staging_sha256: str, source_kind: str,
                                 database_path=None, database_sha256=None,
                                 protocol=None,
                                 clock_mode: str = CLOCK_MODE_LIVE,
                                 diagnostic: bool = False,
                                 audited_timing_override: bool = False,
                                 commit_source: str = "post_append_wall_clock",
                                 issue_source: str = "live_wall_clock",
                                 freeze_utc=None,
                                 tolerance_minutes=None) -> dict:
    universe_rows = list(slot_predictions["universe"])
    games = []
    for game in slot_predictions.get("games") or []:
        count = sum(1 for row in universe_rows
                    if row["gameId"] == game["gameId"])
        games.append({
            "gameId": game["gameId"],
            "scheduledTipoffUtc": game["scheduledTipoffUtc"],
            "targetDate": game["targetDate"],
            "home": game.get("home"),
            "away": game.get("away"),
            "rescheduled": bool(game.get("rescheduled")),
            "eligiblePlayerCount": count,
        })
    players = sorted({row["playerId"] for row in universe_rows})
    case_keys = sorted(row["caseKey"] for row in universe_rows)
    target_dates = sorted({row["targetDate"] for row in universe_rows})
    first_case = records[0]["case"] if records else {}
    slot_name = (slot_predictions.get("slotName")
                 or first_case.get("slotName") or serving.PRIMARY_SLOT)
    origin = (slot_predictions.get("origin")
              or slot_predictions.get("scheduledOriginUtc")
              or first_case.get("scheduledOriginUtc"))
    offset_hours = slot_predictions.get("offsetHours")
    if offset_hours is None:
        try:
            offset_hours = serving.slot_offset_hours(slot_name)
        except Exception:  # noqa: BLE001
            offset_hours = 24.0
    scheduled_tipoffs = sorted({row.get("scheduledTipoffUtc")
                                for row in universe_rows
                                if row.get("scheduledTipoffUtc")})
    scheduled_tipoff = (slot_predictions.get("scheduledTipoffUtc")
                        or (scheduled_tipoffs[0]
                            if len(scheduled_tipoffs) == 1 else
                            first_case.get("scheduledTipoffUtc")))
    context = slot_predictions.get("originContext") or {}
    snapshot_context = context.get("snapshot") or {}
    injury_context = context.get("injuries") or {}
    first_consumed = {}
    if records:
        provenance = records[0].get("provenance") or {}
        consumed = provenance.get("consumedEvidence")
        if isinstance(consumed, dict):
            first_consumed = consumed
    actual_dt = pc.parse_utc(actual_issue_utc)
    origin_dt = pc.parse_utc(origin)
    origin_known_tipoffs = _origin_known_tipoffs(universe_rows)
    earliest_tipoff = min(origin_known_tipoffs,
                          key=lambda value: pc.parse_utc(value))
    before_tipoff = all(actual_dt < pc.parse_utc(tip)
                        for tip in origin_known_tipoffs)
    late = not before_tipoff
    if protocol is not None:
        protocol_freeze = _protocol_freeze_utc(protocol)
        tolerance = (_protocol_tolerance_minutes(protocol)
                     if tolerance_minutes is None else float(tolerance_minutes))
    else:
        protocol_freeze = pc.iso_utc(freeze_utc) if freeze_utc else None
        tolerance = float(PUBLICATION_TOLERANCE_MINUTES
                          if tolerance_minutes is None else tolerance_minutes)
    commit_iso = (pc.iso_utc(published_at_utc)
                  if published_at_utc not in (None, "") else None)
    timing = _publication_timing(
        actual_issue_utc=actual_issue_utc, commit_utc=commit_iso,
        origin_utc=origin, tipoff_utc=earliest_tipoff,
        freeze_utc=protocol_freeze, tolerance_minutes=tolerance)
    fixture_clock = clock_mode == CLOCK_MODE_FIXTURE
    verdict = _release_timing_verdict(
        timing, diagnostic=diagnostic,
        audited_timing_override=audited_timing_override,
        fixture_clock=fixture_clock)
    publication = {
        # Legacy/key issue-side flags: the grader recomputes these from
        # entry.actualIssueUtc and compares them; keep the exact same
        # semantics (strict pre-tip).  The combined issue+commit verdict is
        # recorded under bothWithinWindow/bothBeforeTipoff/qualifiesForRelease
        # and in the top-level timing block.
        "withinWindow": timing["issueWithinWindow"],
        "beforeTipoff": before_tipoff,
        "lateIssuance": late,
        "toleranceMinutes": tolerance,
        "actualIssueDeltaMinutes": timing["issueDeltaMinutes"],
        "wallClockUtc": actual_issue_utc,
        "actualIssueUtc": actual_issue_utc,
        "issueWithinWindow": timing["issueWithinWindow"],
        "issueBeforeTipoff": timing["issueBeforeTipoff"],
        "issueAfterFreeze": timing["issueAfterFreeze"],
        "commitEvidencePresent": timing["commitEvidencePresent"],
        "commitWithinWindow": timing["commitWithinWindow"],
        "commitBeforeTipoff": timing["commitBeforeTipoff"],
        "commitAfterFreeze": timing["commitAfterFreeze"],
        "commitNotBeforeIssue": timing["commitNotBeforeIssue"],
        "bothWithinWindow": timing["bothWithinWindow"],
        "bothBeforeTipoff": timing["bothBeforeTipoff"],
        "bothAfterFreeze": timing["bothAfterFreeze"],
        "commitAtOrAfterTipoff": (
            None if timing["commitBeforeTipoff"] is None
            else not timing["commitBeforeTipoff"]),
        "timingQualified": timing["timingQualified"],
        "qualifiesForRelease": verdict["qualifiesForRelease"],
        "timingViolations": list(timing["violations"]),
        "timingReleaseReasons": list(verdict["reasons"]),
        "clockMode": clock_mode,
        "diagnostic": bool(diagnostic),
        "auditedOverride": bool(audited_timing_override),
    }
    if commit_iso is not None:
        publication["actualCommitUtc"] = commit_iso
        publication["committedAtUtc"] = commit_iso
        publication["commitDeltaMinutes"] = timing.get("commitDeltaMinutes")
    timing_block = dict(timing)
    timing_block.update({
        "clockMode": clock_mode,
        "issueSource": issue_source,
        "commitSource": commit_source,
        "diagnostic": bool(diagnostic),
        "auditedTimingOverride": bool(audited_timing_override),
        "fixtureClock": fixture_clock,
        "qualifiesForRelease": verdict["qualifiesForRelease"],
        "releaseReasons": list(verdict["reasons"]),
    })
    return {
        "slotName": slot_name,
        "scheduledOriginUtc": origin,
        "originSlot": (slot_predictions.get("originSlot")
                       or first_case.get("originSlot")),
        "offsetHours": offset_hours,
        "scheduledTipoffUtc": scheduled_tipoff,
        "targetDate": target_dates[0] if len(target_dates) == 1 else None,
        "targetDates": target_dates,
        "scheduleRevision": (slot_predictions.get("scheduleRevision")
                             or (records[0].get("scheduleRevision")
                                 if records else None)),
        "scheduleKnownFrom": (slot_predictions.get("scheduleKnownFrom")
                              or first_consumed.get("scheduleKnownFrom")),
        "schedulePayloadHash": slot_predictions.get("schedulePayloadHash"),
        "gameIds": [game["gameId"] for game in games],
        "games": games,
        "excludedGames": list(slot_predictions.get("excludedGames") or []),
        "eligiblePlayers": players,
        "eligibleCaseCount": len(universe_rows),
        "caseKeys": case_keys,
        "caseKeysSha256": _sha256_text("\n".join(case_keys)),
        "actualIssueUtc": actual_issue_utc,
        "publishedAtUtc": commit_iso,
        "actualCommitUtc": commit_iso,
        "diagnostic": bool(diagnostic),
        "clockMode": clock_mode,
        "auditedTimingOverride": bool(audited_timing_override),
        "consumedSourceCutoffUtc": consumed_cutoff_utc,
        "publication": publication,
        "timing": timing_block,
        "source": {
            "kind": source_kind,
            "clockMode": clock_mode,
            "diagnostic": bool(diagnostic),
            "auditedTimingOverride": bool(audited_timing_override),
            "protocolFrozenAtUtc": protocol_freeze,
            "databasePath": _relpath(database_path) if database_path else None,
            "databaseSha256": database_sha256 or slot_predictions.get("databaseSha256"),
            "snapshotRevision": (snapshot_context.get("revision")
                                 or first_consumed.get("snapshotRevision")),
            "snapshotIssuedAt": (snapshot_context.get("issuedAt")
                                 or first_consumed.get("snapshotIssuedAt")),
            "injuryReplayDigest": (injury_context.get("revisionDigest")
                                   or first_consumed.get(
                                       "injuryReplayDigest")),
            "injurySelectedAvailability": (
                injury_context.get("selectedAvailability")
                or first_consumed.get("injurySelectedAvailability")),
            "observedSourceCutoffUtc": (
                slot_predictions.get("sourceCutoffUtc")
                or first_consumed.get("consumedSourceCutoffUtc")),
            "baseline": "released_production_comparator+production_forecast",
            "candidate": "recent_workload (Task 2 pinned artifacts)",
        },
        "universeVersion": "origin-universe-1",
        "universeRowCount": len(universe_rows),
        "universeRowsSha256": universe_info["slotRowsSha256"],
        "records": {
            "count": len(records),
            "recordsSha256": (
                pc.sha256_file(paths_store_records_placeholder(records))
                if False else None),
        },
        "statusCounts": serving.summarize_records(records),
        "staging": {
            "path": _relpath(staging_path) if staging_path is not None else None,
            "sha256": staging_sha256,
        },
    }


def paths_store_records_placeholder(records):  # pragma: no cover - unused guard
    raise NotImplementedError


def _update_capture_manifest(paths: dict, *, protocol: dict, store_manifest: dict,
                             slot_entry: dict, universe_info: dict,
                             records_sha256: str,
                             source_kind: str = "prospective_live_capture") -> dict:
    current = _read_json(paths["capture_manifest"], default=None)
    slots = []
    if isinstance(current, dict):
        slots = [slot for slot in (current.get("slots") or [])
                 if slot.get("originSlot") != slot_entry["originSlot"]]
    entry = dict(slot_entry)
    entry["records"] = {
        "count": slot_entry["records"]["count"],
        "recordsSha256": records_sha256,
    }
    entry.setdefault("storeRecordsSha256", records_sha256)
    slots.append(entry)
    slots.sort(key=lambda item: (str(item.get("scheduledOriginUtc")),
                                 str(item.get("slotName"))))
    now = serving.iso_now()
    manifest = {
        "schemaVersion": SCHEMA_CAPTURE_MANIFEST,
        "generatedAtUtc": ((current or {}).get("generatedAtUtc") if isinstance(
            current, dict) else None) or now,
        "updatedAtUtc": now,
        "producer": "model.pretip_capture",
        "storeDir": _relpath(paths["store"]),
        "storeManifestSha256": pc.manifest_sha256(store_manifest),
        "protocol": protocol_block(protocol),
        "protocolSha256": protocol["sha256"],
        "arms": list(serving.ARMS),
        "drawCount": serving.DRAW_COUNT,
        "scoringRevision": serving.SCORING_REVISION,
        "universe": {
            "path": universe_info["path"],
            "sha256": universe_info["sha256"],
            "rowCount": universe_info["rowCount"],
        },
        "slots": slots,
        "capturePolicy": {
            "actualIssueUtc": (
                "real wall-clock UTC immediately before publication; explicit "
                "clock overrides are permitted only in fixture clock mode and "
                "are diagnostic/never release-eligible"),
            "actualCommitUtc": (
                "real wall-clock UTC measured after the atomic store append "
                "and post-append read; recorded per slot in actualCommitUtc/"
                "publishedAtUtc/publication/timing and staging publication"),
            "publicationWindow": (
                "symmetric +/-30 min around scheduled origin; BOTH issue and "
                "commit must be inside the window, strictly after the frozen "
                "protocol boundary and strictly before the origin-known "
                "tipoff; post-tip issuance flagged lateIssuance=true"),
            "clockMode": (
                "live (default for every capture path) uses the actual wall "
                "clock; fixture (explicit --fixture-clock/--clock-mode "
                "fixture only) is diagnostic and never release-eligible; "
                "audited --allow-outside-window override is diagnostic and "
                "never release-eligible"),
            "commitEvidence": (
                "forecast records are immutable and built pre-append, so they "
                "carry issue evidence (actualIssueUtc, provenance publication/"
                "timing); the distinct post-append commit is recorded in the "
                "capture-manifest slot and staging publication and read by "
                "the grader's _record_commit_evidence fallback"),
            "universeRule": (
                "origin-known schedule revision x origin roster snapshot/team "
                "spells; independent of arm forecastability; postponed/cancelled "
                "excluded; rescheduled use origin-known tipoff"),
            "missingRows": (
                "every eligible case gets an explicit result or abstention/error "
                "row per arm; tautological gaps are errors, not silent omissions"),
        },
        "source": {"kind": source_kind},
    }
    _write_json_atomic(paths["capture_manifest"], manifest)
    return manifest


# ---------------------------------------------------------------------------
# Fingerprints and conflict detection
# ---------------------------------------------------------------------------


def _record_fingerprint(record: dict) -> dict:
    return {
        "status": record.get("status"),
        "reason": record.get("reason"),
        "fallback": record.get("fallback"),
        "result": record.get("result"),
    }


def _prediction_fingerprint(prediction: dict) -> dict:
    return {
        "status": prediction.get("status"),
        "reason": prediction.get("reason"),
        "fallback": prediction.get("fallback"),
        "result": prediction.get("result"),
    }


def _conflict(key: str, existing_sha: str, new_sha: str) -> dict:
    return {"key": key, "existingSha256": existing_sha, "newSha256": new_sha}


def _key_for(arm: str, case_key: str) -> str:
    return f"{arm}|{case_key}|rev1"


def _check_existing_against_predictions(existing: list[dict],
                                        slot_predictions: dict) -> None:
    """Raise ConflictingDuplicateError if stored rows disagree with predictions."""
    expected = {}
    for row in slot_predictions["universe"]:
        for arm in serving.ARMS:
            pred = (slot_predictions["predictions"].get(arm) or {}).get(row["caseKey"])
            if pred is not None:
                expected[_key_for(arm, row["caseKey"])] = pred
    conflicts = []
    for record in existing:
        key = f"{record['arm']}|{record['case']['caseKey']}|rev{record['forecastRevision']}"
        pred = expected.get(key)
        if pred is None:
            conflicts.append(_conflict(
                key, pc.sha256_canonical(_record_fingerprint(record)),
                pc.sha256_canonical({"unexpected": "row not in slot universe"})))
            continue
        existing_fp = _record_fingerprint(record)
        new_fp = _prediction_fingerprint(pred)
        if existing_fp != new_fp:
            conflicts.append(_conflict(
                key, pc.sha256_canonical(existing_fp),
                pc.sha256_canonical(new_fp)))
    if conflicts:
        raise pc.ConflictingDuplicateError(conflicts)


# ---------------------------------------------------------------------------
# Core publish / capture / resume
# ---------------------------------------------------------------------------


def _store_manifest(paths: dict):
    manifest_path = paths["store"] / "manifest.json"
    if not manifest_path.exists():
        return None
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _records_for_slot(paths: dict, origin_slot: str) -> list[dict]:
    return [record for record in pc.read_forecast_records(paths["store"])
            if record["case"]["originSlot"] == origin_slot]


def _check_db_pinned(paths: dict, store_manifest, database_sha256: str) -> None:
    if store_manifest is None:
        return
    pinned = (store_manifest.get("sourceHashes") or {}).get("database")
    if pinned and database_sha256 and pinned != database_sha256:
        raise PretipCaptureError(
            "store manifest is pinned to a different database snapshot "
            f"({pinned} != {database_sha256}); capture from the same consistent "
            "snapshot or start a new protocol/store version (other snapshot is "
            "not silently mixed into this store)")


def _compute_consumed_cutoff(slot_predictions: dict, override=None) -> str:
    origin_dt = pc.parse_utc(slot_predictions["origin"])
    value = override if override is not None else slot_predictions.get("sourceCutoffUtc")
    if value is None:
        value = slot_predictions["origin"]
    cutoff_dt = pc.parse_utc(value)
    if cutoff_dt > origin_dt:
        raise PretipCaptureError(
            f"consumed source cutoff {pc.iso_utc(cutoff_dt)} postdates the "
            f"scheduled origin slot {slot_predictions['origin']}")
    return pc.iso_utc(cutoff_dt)


def _publish_predictions(*, paths: dict, protocol: dict, slot_predictions: dict,
                         actual_issue_utc=None, now=None,
                         allow_outside_window=False, database_path=None,
                         consumed_source_cutoff=None, source_kind="prospective_live_capture",
                         monotonic_started=None, monotonic_ended=None,
                         clock_mode=None, fixture_clock=False,
                         fixture_commit_utc=None,
                         allow_draft=False) -> dict:
    """Publish one slot's predictions into the immutable store (all-or-nothing).

    Fix 1 clock contract:

    * live mode (default for every capture path) samples the pre-write issue
      time and the post-append commit time from the actual wall clock; an
      explicit clock override is rejected;
    * fixture clock mode (explicit ``--fixture-clock``/``--clock-mode
      fixture`` only) is the only path for explicit override times, and all
      of its records/publication evidence is diagnostic and never
      release-eligible;
    * a frozen protocol with a canonical freeze boundary is required (only an
      explicit fixture-mode ``allow_draft`` exercise may use a draft); the
      freeze boundary ``issue > frozenAtUtc`` is hard and cannot be
      overridden;
    * both issue and commit must be inside the protocol window and strictly
      before the origin-known tipoff; the audited ``allow_outside_window``
      override is diagnostic and never release-eligible;
    * the real commit time is measured after the atomic append and recorded
      separately from the pre-write issue in the capture-manifest slot and
      staging publication; the immutable forecast records carry issue
      evidence only.
    """
    mode = _resolve_clock_mode(clock_mode=clock_mode,
                               fixture_clock=fixture_clock)
    explicit_override = _explicit_clock_requested(
        now=now, actual_issue_utc=actual_issue_utc,
        fixture_commit_utc=fixture_commit_utc)
    if explicit_override and mode != CLOCK_MODE_FIXTURE:
        raise PretipCaptureError(
            "explicit publication clock override (--now / actual_issue_utc / "
            "fixture_commit_utc) is available only in fixture clock mode "
            "(--fixture-clock or --clock-mode fixture); live publication must "
            "use the actual wall clock, and forged-clock evidence is never "
            "release-eligible")
    fixture_clock_active = mode == CLOCK_MODE_FIXTURE
    if fixture_clock_active:
        _reject_fixture_clock_on_live_store(paths)
    audited_override = bool(allow_outside_window)
    origin = pc.iso_utc(slot_predictions["origin"])
    origin_slot = slot_predictions["originSlot"]
    origin_dt = pc.parse_utc(origin)
    existing = _records_for_slot(paths, origin_slot)
    expected_keys = [(arm, row["caseKey"]) for row in slot_predictions["universe"]
                     for arm in serving.ARMS]
    existing_by_key = {
        (record["arm"], record["case"]["caseKey"]): record for record in existing}
    missing_keys = {(arm, case_key) for arm, case_key in expected_keys
                    if (arm, case_key) not in existing_by_key}
    if existing and slot_predictions.get("predictions"):
        _check_existing_against_predictions(existing, slot_predictions)
    replay_only = bool(existing) and not missing_keys
    if replay_only:
        # Read-only idempotent replay: verify the already published rows and
        # preserve the original issue + commit + publication evidence without
        # sampling a clock or rewriting any byte.
        store_manifest = _store_manifest(paths)
        if store_manifest is not None:
            _verify_store_protocol(store_manifest, protocol)
        report = _replay_report(
            paths=paths, protocol=protocol, origin_slot=origin_slot,
            existing=existing, slot_predictions=None,
            capture_manifest=_read_json(paths["capture_manifest"], default=None))
        report["sourceKind"] = source_kind
        return report

    # Protocol policy: frozen protocol + canonical freeze boundary + first
    # eligible origin + tolerance.  Only an explicit fixture-mode dry-run may
    # use a draft protocol, and such output is always diagnostic.
    protocol_status = protocol.get("status")
    if protocol_status != "frozen" and not (
            fixture_clock_active and allow_draft):
        raise PretipCaptureError(
            "protocol is not frozen; live publication requires a valid frozen "
            "protocol artifact with a canonical frozenAtUtc boundary (a draft "
            "protocol is permitted only with --fixture-clock --allow-draft "
            "for diagnostic exercises)")
    freeze_iso = (_protocol_freeze_utc(protocol)
                  if protocol_status == "frozen" else None)
    tolerance = _protocol_tolerance_minutes(protocol)
    first_eligible, first_declared = _protocol_first_eligible_slot(protocol)
    if (first_declared or protocol_status == "frozen") and \
            origin_dt < pc.parse_utc(first_eligible):
        raise PretipCaptureError(
            f"origin slot {origin} predates protocol.firstEligibleSlotUtc "
            f"{first_eligible}; refusing to publish a non-eligible origin")
    origin_known_tipoffs = _origin_known_tipoffs(
        list(slot_predictions["universe"]))
    earliest_tipoff = min(origin_known_tipoffs,
                          key=lambda value: pc.parse_utc(value))
    tipoff_dt = pc.parse_utc(earliest_tipoff)

    # Pre-write issue time.  Live mode always samples the real wall clock.
    # Extending a partial slot keeps the single original issue time of the
    # existing rows so every row of one slot shares one issue timestamp.
    explicit_issue = actual_issue_utc if actual_issue_utc is not None else now
    if explicit_issue is not None:
        issue_iso = pc.iso_utc(explicit_issue)
        issue_source = "fixture_clock"
    elif existing:
        issue_values = sorted({record["actualIssueUtc"] for record in existing})
        if len(issue_values) != 1:
            raise PretipCaptureError(
                "existing partial rows do not share one original issue time; "
                "refusing to extend an ambiguous slot")
        issue_iso = issue_values[0]
        issue_source = "original_issue_from_existing_rows"
    else:
        issue_iso = _wall_clock_now()
        issue_source = ("wall_clock_in_fixture_mode" if fixture_clock_active
                        else "pre_write_wall_clock")
    issue_dt = pc.parse_utc(issue_iso)
    # The freeze boundary is hard: issue at or before the protocol freeze can
    # never be published, not even with --allow-outside-window or fixture clock.
    if freeze_iso is not None and issue_dt <= pc.parse_utc(freeze_iso):
        raise PretipCaptureError(
            f"publication issue time {issue_iso} is at or before the frozen "
            f"protocol boundary frozenAtUtc={freeze_iso}; refusing to publish "
            "before/at the protocol freeze (the freeze boundary cannot be "
            "overridden)")
    issue_window_ok = abs((issue_dt - origin_dt).total_seconds()) / 60.0 <= \
        tolerance + 1e-9
    issue_before_tipoff = issue_dt < tipoff_dt
    issue_problems: list[str] = []
    if not issue_window_ok:
        delta = (issue_dt - origin_dt).total_seconds() / 60.0
        direction = "early" if delta < 0 else "late"
        issue_problems.append(
            f"publication issue time {issue_iso} is {abs(delta):.1f} min "
            f"{direction} of the scheduled origin {origin} (tolerance "
            f"+/-{tolerance:.0f} min)")
    if not issue_before_tipoff:
        issue_problems.append(
            f"publication issue time {issue_iso} is at or after the "
            f"origin-known tipoff {earliest_tipoff}")
    if issue_problems and not audited_override:
        raise PretipCaptureError(
            "; ".join(issue_problems) + "; refusing live publication outside "
            "the H24 publication window / strict pre-tip cutoff (pass "
            "--allow-outside-window only for audited diagnostic exercises)")
    diagnostic_capture = bool(fixture_clock_active or audited_override)
    if fixture_clock_active and "_fixture_clock" not in source_kind:
        source_kind = source_kind + "_fixture_clock"
    if audited_override and "audited_override" not in source_kind:
        source_kind = source_kind + "_audited_override"
    store_manifest = _store_manifest(paths)
    database_sha256 = slot_predictions.get("databaseSha256")
    if store_manifest is None:
        manifest = build_store_manifest(slot_predictions, protocol,
                                        database_path=database_path)
    else:
        manifest = store_manifest
        _verify_store_protocol(store_manifest, protocol)
        _check_db_pinned(paths, store_manifest, database_sha256)
    consumed_cutoff = _compute_consumed_cutoff(
        slot_predictions, override=consumed_source_cutoff)
    if pc.parse_utc(consumed_cutoff) > issue_dt:
        raise PretipCaptureError(
            f"consumed source cutoff {consumed_cutoff} postdates actual issue "
            f"{issue_iso}")

    missing_records = []
    if missing_keys:
        built = serving.records_from_predictions(
            slot_predictions, manifest, actual_issue_utc=issue_iso,
            consumed_source_cutoff_utc=consumed_cutoff,
            monotonic_started=monotonic_started,
            monotonic_ended=monotonic_ended,
            diagnostic_capture=diagnostic_capture,
            clock_mode=mode,
            audited_timing_override=audited_override,
            issue_source=issue_source)
        missing_records = [
            record for record in built
            if (record["arm"], record["case"]["caseKey"]) in missing_keys]

    all_records = existing + missing_records
    all_records.sort(key=lambda record: (
        record["case"]["gameId"], record["case"]["playerId"], record["arm"],
        record["forecastRevision"]))

    # Stage before publication: interruption before the atomic append leaves
    # the store untouched and recovery can publish the staged predictions.
    staging_payload = {
        "schemaVersion": SCHEMA_STAGING,
        "originSlot": origin_slot,
        "origin": origin,
        "slotName": slot_predictions["slotName"],
        "updatedAtUtc": serving.iso_now(),
        "storage": {
            "storeDir": _relpath(paths["store"]),
            "storeManifestSha256": pc.manifest_sha256(manifest),
            "protocolSha256": protocol["sha256"],
        },
        "actualIssueUtc": issue_iso,
        "issueSource": issue_source,
        "clockMode": mode,
        "diagnosticCapture": diagnostic_capture,
        "auditedTimingOverride": audited_override,
        "protocolFrozenAtUtc": freeze_iso,
        "sourceKind": source_kind,
        "consumedSourceCutoffUtc": consumed_cutoff,
        "databaseSha256": database_sha256,
        "slotPredictions": slot_predictions,
    }
    staging_path, staging_sha = _write_staging(paths, staging_payload)

    append_result = {"appended": 0, "replayed": len(existing),
                     "conflicts": 0, "recordCount": len(all_records),
                     "recordsSha256": None}
    if missing_records:
        append_result = pc.append_forecast_records(
            paths["store"], missing_records,
            manifest=manifest if store_manifest is None else None,
            now=issue_iso)
    store_records = _records_for_slot(paths, origin_slot)
    if len(store_records) != len(expected_keys):
        raise PretipCaptureError(
            f"store publication incomplete for {origin_slot}: "
            f"{len(store_records)} rows != {len(expected_keys)} expected")
    store_records_sha = pc.sha256_file(paths["store"] / "forecast-records.jsonl")
    # Commit evidence is measured AFTER the atomic store append and the
    # post-append read.  The immutable forecast rows were already written with
    # the pre-write issue time, so the distinct commit time is recorded in the
    # staging publication (persisted immediately, before metadata writes) and
    # in the capture-manifest slot; the grader reads it via
    # ``_record_commit_evidence``'s capture-manifest slot fallback.
    if fixture_clock_active and fixture_commit_utc is not None:
        commit_iso = pc.iso_utc(fixture_commit_utc)
        commit_source = "fixture_clock_explicit_commit"
    elif fixture_clock_active and explicit_issue is not None:
        commit_iso = pc.iso_utc(pc.parse_utc(issue_iso) + timedelta(seconds=1))
        commit_source = "fixture_clock_post_append"
    else:
        commit_iso = _wall_clock_now()
        commit_source = "post_append_wall_clock"
    timing = _publication_timing(
        actual_issue_utc=issue_iso, commit_utc=commit_iso,
        origin_utc=origin, tipoff_utc=earliest_tipoff,
        freeze_utc=freeze_iso, tolerance_minutes=tolerance)
    verdict = _release_timing_verdict(
        timing, diagnostic=diagnostic_capture,
        audited_timing_override=audited_override,
        fixture_clock=fixture_clock_active)
    commit_failures = [code for code in timing["violations"]
                       if code.startswith("commit_")]
    # Persist the post-append commit evidence in staging before universe or
    # capture-manifest writes so interruption recovery preserves the original
    # issue AND commit evidence.
    staging_payload["publication"] = {
        "actualCommitUtc": commit_iso,
        "committedAtUtc": commit_iso,
        "publishedAtUtc": commit_iso,
        "actualIssueUtc": issue_iso,
        "clockMode": mode,
        "diagnosticCapture": diagnostic_capture,
        "auditedTimingOverride": audited_override,
        "commitSource": commit_source,
        "commitEvidence": commit_source,
        "appended": int(append_result.get("appended", 0)),
        "replayed": int(append_result.get("replayed", 0)),
        "recordsSha256": store_records_sha,
        "storeManifestSha256": pc.manifest_sha256(manifest),
    }
    staging_path, staging_sha = _write_staging(paths, staging_payload)
    universe_info = _write_universe_slot(
        paths, origin_slot, list(slot_predictions["universe"]))
    slot_entry = _slot_entry_from_publication(
        slot_predictions=slot_predictions, records=store_records,
        actual_issue_utc=issue_iso, published_at_utc=commit_iso,
        consumed_cutoff_utc=consumed_cutoff, universe_info=universe_info,
        staging_path=staging_path, staging_sha256=staging_sha,
        source_kind=source_kind, database_path=database_path,
        database_sha256=database_sha256, protocol=protocol,
        clock_mode=mode, diagnostic=diagnostic_capture,
        audited_timing_override=audited_override,
        commit_source=commit_source, issue_source=issue_source)
    slot_entry["records"] = {"count": len(store_records),
                             "recordsSha256": store_records_sha}
    slot_entry["publication"]["source"] = source_kind
    _update_capture_manifest(
        paths, protocol=protocol, store_manifest=manifest,
        slot_entry=slot_entry, universe_info=universe_info,
        records_sha256=store_records_sha, source_kind=source_kind)
    report = {
        "action": "published",
        "ok": True,
        "originSlot": origin_slot,
        "slotName": slot_predictions["slotName"],
        "scheduledOriginUtc": origin,
        "actualIssueUtc": issue_iso,
        "issueSource": issue_source,
        "actualCommitUtc": commit_iso,
        "publishedAtUtc": commit_iso,
        "commitSource": commit_source,
        "clockMode": mode,
        "diagnostic": diagnostic_capture,
        "auditedTimingOverride": audited_override,
        "consumedSourceCutoffUtc": consumed_cutoff,
        "withinPublicationWindow": timing["bothWithinWindow"],
        "lateIssuance": not timing["bothBeforeTipoff"],
        "timing": timing,
        "releaseTiming": verdict,
        "qualifiesForRelease": verdict["qualifiesForRelease"],
        "timingViolations": list(timing["violations"]),
        "eligibleCaseCount": len(slot_predictions["universe"]),
        "recordCount": len(store_records),
        "appended": int(append_result.get("appended", 0)),
        "replayed": len(existing),
        "statusCounts": serving.summarize_records(store_records),
        "storeDir": _relpath(paths["store"]),
        "storeManifestSha256": pc.manifest_sha256(manifest),
        "recordsSha256": store_records_sha,
        "staging": {"path": _relpath(staging_path), "sha256": staging_sha},
        "universe": universe_info,
        "captureManifest": {
            "path": _relpath(paths["capture_manifest"]),
            "sha256": pc.sha256_file(paths["capture_manifest"]),
        },
        "protocolSha256": protocol["sha256"],
    }
    if commit_failures and not audited_override:
        error = PretipCaptureError(
            f"publication commit time {commit_iso} ({commit_source}) measured "
            "after the atomic store append violates the publication timing "
            "contract: " + ", ".join(timing["violations"]) + "; the immutable "
            f"forecast rows were appended with pre-write issue evidence "
            f"{issue_iso}, and the capture manifest records the non-qualifying "
            "commit evidence (qualifiesForRelease=false); this capture is not "
            "release-eligible (pass --allow-outside-window only for audited "
            "diagnostic exercises)")
        error.report = report
        raise error
    return report


def _replay_report(*, paths: dict, protocol: dict, origin_slot: str,
                   existing: list[dict], slot_predictions=None,
                   capture_manifest=None, staging_payload=None) -> dict:
    """Read-only verification of an already published slot (idempotent replay).

    Replays verify the immutable rows and report the ORIGINAL issue and commit
    evidence from the records/capture-manifest/staging; no row, manifest entry
    or staging byte is rewritten and no clock is sampled.
    """
    if slot_predictions is not None and existing:
        _check_existing_against_predictions(existing, slot_predictions)
    store_records_sha = pc.sha256_file(paths["store"] / "forecast-records.jsonl")
    universe_info = {
        "path": _relpath(paths["universe"]),
        "sha256": (pc.sha256_file(paths["universe"])
                   if paths["universe"].exists() else None),
    }
    entry = None
    if isinstance(capture_manifest, dict):
        entries = [item for item in (capture_manifest.get("slots") or [])
                   if item.get("originSlot") == origin_slot]
        if len(entries) == 1:
            entry = entries[0]
    issue_values = sorted({record.get("actualIssueUtc") for record in existing})
    consumed_values = sorted({
        record.get("consumedSourceCutoffUtc") for record in existing})
    commit_iso, commit_source = None, None
    commit_problem = None
    try:
        if entry is not None:
            # Prefer the authoritative capture-manifest slot evidence; fall
            # back to staging only when the slot has no commit evidence.
            commit_iso, commit_source = _original_commit_evidence(
                existing, entry)
            if commit_iso is None and staging_payload is not None:
                commit_iso, commit_source = _original_commit_evidence(
                    existing, None, staging_payload)
        else:
            commit_iso, commit_source = _original_commit_evidence(
                existing, None, staging_payload)
    except PretipCaptureError as error:
        commit_problem = str(error)
    original_publication = {
        "actualIssueUtc": issue_values[0] if len(issue_values) == 1 else None,
        "actualCommitUtc": commit_iso,
        "publishedAtUtc": commit_iso,
        "commitEvidence": commit_source,
        "commitEvidenceProblem": commit_problem,
        "consumedSourceCutoffUtc": (consumed_values[0]
                                    if len(consumed_values) == 1 else None),
    }
    if entry is not None:
        for key in ("clockMode", "diagnostic", "auditedTimingOverride"):
            if key in entry:
                original_publication[key] = entry.get(key)
        if isinstance(entry.get("timing"), dict):
            original_publication["timing"] = entry["timing"]
            original_publication["qualifiesForRelease"] = entry["timing"].get(
                "qualifiesForRelease")
            original_publication["releaseReasons"] = entry["timing"].get(
                "releaseReasons")
        if isinstance(entry.get("publication"), dict):
            original_publication["publication"] = entry["publication"]
            if original_publication.get("qualifiesForRelease") is None:
                original_publication["qualifiesForRelease"] = entry[
                    "publication"].get("qualifiesForRelease")
    report = {
        "action": "replayed",
        "ok": True,
        "originSlot": origin_slot,
        "recordCount": len(existing),
        "appended": 0,
        "replayed": len(existing),
        "statusCounts": serving.summarize_records(existing),
        "storeDir": _relpath(paths["store"]),
        "recordsSha256": store_records_sha,
        "universe": universe_info,
        "protocolSha256": protocol["sha256"],
        "originalPublication": original_publication,
        "note": (
            "existing immutable rows verified; identical replay is idempotent "
            "and no row was rewritten"),
    }
    if capture_manifest is not None:
        report["captureManifest"] = {
            "path": _relpath(paths["capture_manifest"]),
            "sha256": pc.sha256_file(paths["capture_manifest"]),
        }
    return report


def _prepare_slot(*, database_path, origin, slot_name=serving.PRIMARY_SLOT,
                  offset_hours=None, tuning_path=serving.DEFAULT_TUNING,
                  prior_pool_path=serving.DEFAULT_PRIOR_POOL,
                  prior_pool_meta_path=serving.DEFAULT_PRIOR_POOL_META,
                  universe=None) -> tuple[dict, dict]:
    """Open read-only server, enumerate (or accept) universe and predict arms."""
    server = serving.PretipServer(
        database_path, tuning_path=tuning_path,
        prior_pool_path=prior_pool_path,
        prior_pool_meta_path=prior_pool_meta_path)
    try:
        slot = serving.build_slot_predictions(
            server, origin=origin, slot_name=slot_name,
            offset_hours=offset_hours, universe=universe)
        meta = {
            "databasePath": str(server.database_path),
            "databaseSha256": server.database_sha256,
            "provider": server.provider_descriptor,
        }
        return slot, meta
    finally:
        server.close()


def _staging_slot_predictions(staging_payload: dict, fallback_paths: dict) -> dict:
    return staging_payload["slotPredictions"]


def _enforce_frozen(args, paths: dict, protocol_required: bool) -> dict:
    """Load the protocol under the live/fixture clock policy.

    Live rules (frozen protocol + canonical freeze boundary) apply to every
    capture path by default, regardless of the capture root; ``_is_live_root``
    is informational only.  A draft protocol is allowed only for an explicit
    fixture-clock diagnostic exercise (``--fixture-clock --allow-draft``).
    """
    mode = _resolve_clock_mode(args)
    allow_draft = bool(getattr(args, "allow_draft", False))
    if mode == CLOCK_MODE_LIVE:
        if allow_draft:
            raise PretipCaptureError(
                "--allow-draft is permitted only with --fixture-clock / "
                "--clock-mode fixture for diagnostic exercises; live "
                "publication requires a valid frozen protocol")
        require_frozen = True
    else:
        _reject_fixture_clock_on_live_store(paths)
        require_frozen = bool(protocol_required) and not allow_draft
    if getattr(args, "require_frozen", False):
        require_frozen = True
    return load_protocol(args.protocol_file, require_frozen=require_frozen)


def run_capture(args) -> dict:
    """Publish one origin slot from the live/private origin-known evidence."""
    mode = _resolve_clock_mode(args)
    fixture_issue = None
    if getattr(args, "now", None) not in (None, ""):
        if mode != CLOCK_MODE_FIXTURE:
            raise PretipCaptureError(
                "--now is available only with --fixture-clock / --clock-mode "
                "fixture; live publication always uses the actual wall clock "
                "and its output is never release-eligible")
        fixture_issue = pc.iso_utc(args.now)
    paths = resolve_paths(
        capture_root=args.capture_root, store=args.store,
        universe=args.universe, capture_manifest=args.capture_manifest,
        staging_dir=args.staging_dir)
    protocol = _enforce_frozen(args, paths, True)
    origin = pc.iso_utc(args.origin)
    slot_name = args.slot
    offset = serving.slot_offset_hours(slot_name, args.offset_hours)
    started_wall = serving.iso_now()
    started_monotonic = time.monotonic()
    db_path = Path(args.db).resolve()
    if not db_path.exists():
        raise PretipCaptureError(f"database not found: {db_path}")
    database_sha = pc.sha256_file(db_path)
    store_manifest = _store_manifest(paths)
    _check_db_pinned(paths, store_manifest, database_sha)
    existing_universe_only = None
    staging_payload, staging_path, staging_sha = _load_staging(
        paths, f"{slot_name}@{origin}")
    slot, meta = _prepare_slot(
        database_path=db_path, origin=origin, slot_name=slot_name,
        offset_hours=offset, tuning_path=args.tuning,
        prior_pool_path=args.prior_pool,
        prior_pool_meta_path=args.prior_pool_meta)
    origin_slot = slot["originSlot"]
    existing = _records_for_slot(paths, origin_slot)
    expected_keys = [(arm, row["caseKey"]) for row in slot["universe"]
                     for arm in serving.ARMS]
    existing_keys = {(record["arm"], record["case"]["caseKey"])
                     for record in existing}
    if existing and existing_keys == set(expected_keys):
        report = _replay_report(
            paths=paths, protocol=protocol, origin_slot=origin_slot,
            existing=existing, slot_predictions=slot,
            capture_manifest=_read_json(paths["capture_manifest"], default=None),
            staging_payload=staging_payload)
        report["databaseSha256"] = database_sha
        report["elapsedMonotonicSeconds"] = round(
            time.monotonic() - started_monotonic, 3)
        report["wallStartedUtc"] = started_wall
        return report
    if existing and not existing_keys.issubset(set(expected_keys)):
        conflicts = [
            _conflict(f"{arm}|{case_key}|rev1", "existing", "not-in-universe")
            for arm, case_key in sorted(existing_keys - set(expected_keys))]
        raise pc.ConflictingDuplicateError(conflicts)
    if existing:
        _check_existing_against_predictions(existing, slot)
    ended_monotonic = time.monotonic()
    report = _publish_predictions(
        paths=paths, protocol=protocol, slot_predictions=slot,
        actual_issue_utc=fixture_issue,
        allow_outside_window=args.allow_outside_window,
        database_path=db_path, consumed_source_cutoff=args.consumed_cutoff,
        monotonic_started=started_monotonic, monotonic_ended=ended_monotonic,
        clock_mode=mode, fixture_clock=(mode == CLOCK_MODE_FIXTURE),
        allow_draft=bool(getattr(args, "allow_draft", False)))
    report["databaseSha256"] = database_sha
    report["databasePath"] = _relpath(db_path)
    report["wallStartedUtc"] = started_wall
    report["elapsedMonotonicSeconds"] = round(
        time.monotonic() - started_monotonic, 3)
    return report


def run_resume(args) -> dict:
    """Resume/verify one origin slot: idempotent replay or recovery from staging.

    * complete published rows -> verify and replay (no writes, store untouched);
    * interrupted publication with staging -> republish staged predictions at
      the real resume time (atomic append; conflicting rows rejected);
    * nothing staged -> full capture from origin-known evidence.

    Live rules apply by default: resume publication uses the actual wall
    clock, requires a frozen protocol, and a fixture-clock staging attempt
    cannot be resumed as a live publication (resume it with the explicit
    fixture clock mode, which stays diagnostic).
    """
    mode = _resolve_clock_mode(args)
    if getattr(args, "now", None) not in (None, ""):
        if mode != CLOCK_MODE_FIXTURE:
            raise PretipCaptureError(
                "--now is available only with --fixture-clock / --clock-mode "
                "fixture; live resume always uses the actual wall clock")
    paths = resolve_paths(
        capture_root=args.capture_root, store=args.store,
        universe=args.universe, capture_manifest=args.capture_manifest,
        staging_dir=args.staging_dir)
    protocol = _enforce_frozen(args, paths, True)
    origin = pc.iso_utc(args.origin)
    slot_name = args.slot
    origin_slot = f"{slot_name}@{origin}"
    store_manifest = _store_manifest(paths)
    if store_manifest is not None:
        _verify_store_protocol(store_manifest, protocol)
    staging_payload, staging_path, staging_sha = _load_staging(paths, origin_slot)
    existing = _records_for_slot(paths, origin_slot)
    slot = None
    database_sha = None
    database_path = None
    if staging_payload is not None:
        staging_conflicts: list[str] = []
        if staging_payload.get("clockMode") == CLOCK_MODE_FIXTURE and \
                mode != CLOCK_MODE_FIXTURE:
            return {
                "action": "metadata_conflict",
                "ok": False,
                "originSlot": origin_slot,
                "conflicts": [
                    "staged publication was created in fixture clock mode; a "
                    "fixture-clock attempt cannot be resumed as a live "
                    "publication (use --fixture-clock/--clock-mode fixture "
                    "for diagnostic recovery or remove the fixture staging)"],
                "note": "fixture-clock staging cannot be resumed as live; no "
                        "byte was written",
            }
        if staging_payload.get("originSlot") != origin_slot:
            staging_conflicts.append(
                f"staging originSlot {staging_payload.get('originSlot')!r} "
                f"does not match {origin_slot!r}")
        storage = staging_payload.get("storage") or {}
        if storage.get("protocolSha256") and \
                storage.get("protocolSha256") != protocol["sha256"]:
            staging_conflicts.append(
                "staging protocolSha256 does not match the supplied protocol")
        if store_manifest is not None and \
                storage.get("storeManifestSha256") and \
                storage.get("storeManifestSha256") != pc.manifest_sha256(
                    store_manifest):
            staging_conflicts.append(
                "staging storeManifestSha256 does not match the store manifest")
        slot = staging_payload.get("slotPredictions")
        if not isinstance(slot, dict) or \
                slot.get("originSlot") != origin_slot:
            staging_conflicts.append(
                "staging slotPredictions originSlot does not match")
        if staging_conflicts:
            return {
                "action": "metadata_conflict",
                "ok": False,
                "originSlot": origin_slot,
                "conflicts": staging_conflicts,
                "note": "staging evidence conflicts with the requested slot "
                        "or current protocol/store; no metadata was rebuilt",
            }
        database_sha = staging_payload.get("databaseSha256")
    elif existing:
        # Derive the universe from the immutable rows for replay verification.
        rows = _rows_from_records(existing)
        first_record = existing[0]
        first_case = first_record["case"]
        provenance = first_record.get("provenance") or {}
        consumed = provenance.get("consumedEvidence")
        consumed = consumed if isinstance(consumed, dict) else {}
        try:
            offset_hours = serving.slot_offset_hours(slot_name)
        except Exception:  # noqa: BLE001
            offset_hours = 24.0
        cutoff_values = sorted({
            record.get("consumedSourceCutoffUtc") for record in existing
            if record.get("consumedSourceCutoffUtc")})
        slot = {
            "origin": origin,
            "originSlot": origin_slot,
            "slotName": slot_name,
            "scheduledOriginUtc": origin,
            "offsetHours": offset_hours,
            "scheduledTipoffUtc": (first_record.get("verifiedTipoffUtc")
                                   or first_case.get("scheduledTipoffUtc")),
            "scheduleRevision": first_record.get("scheduleRevision"),
            "scheduleKnownFrom": consumed.get("scheduleKnownFrom"),
            "sourceCutoffUtc": cutoff_values[0] if cutoff_values else None,
            "universe": rows,
            "predictions": {arm: {} for arm in serving.ARMS},
            "games": [],
            "originContext": {
                "snapshot": {
                    "revision": consumed.get("snapshotRevision"),
                    "issuedAt": consumed.get("snapshotIssuedAt"),
                },
                "injuries": {
                    "revisionDigest": consumed.get("injuryReplayDigest"),
                    "selectedAvailability": consumed.get(
                        "injurySelectedAvailability"),
                },
            },
        }
        database_sha = (store_manifest or {}).get("sourceHashes", {}).get("database")
    else:
        db_path = Path(args.db).resolve()
        if not db_path.exists():
            raise PretipCaptureError(
                f"nothing staged or published for {origin_slot} and database "
                f"not found: {db_path}")
        database_sha = pc.sha256_file(db_path)
        _check_db_pinned(paths, store_manifest, database_sha)
        database_path = db_path
        slot, meta = _prepare_slot(
            database_path=db_path, origin=origin, slot_name=slot_name,
            offset_hours=args.offset_hours, tuning_path=args.tuning,
            prior_pool_path=args.prior_pool,
            prior_pool_meta_path=args.prior_pool_meta)
    expected = [(arm, row["caseKey"]) for row in slot["universe"]
                for arm in serving.ARMS]
    existing_keys = {(record["arm"], record["case"]["caseKey"])
                     for record in existing}
    if existing and staging_payload is None and not slot.get("predictions", {}).get(
            serving.BASELINE_ARM):
        if existing_keys != set(expected):
            missing = sorted(set(expected) - existing_keys)
            raise PretipCaptureError(
                f"store has partial rows for {origin_slot} and no staging to "
                f"recover from; missing {len(missing)} rows: {missing[:4]}")
        report = _verify_or_recover_slot_metadata(
            paths=paths, protocol=protocol, origin_slot=origin_slot, slot=slot,
            existing=existing, staging_payload=staging_payload,
            staging_path=staging_path, staging_sha=staging_sha,
            store_manifest=store_manifest, database_sha=database_sha,
            check_only=bool(args.check_only))
        report["databaseSha256"] = database_sha
        return report
    if existing:
        _check_existing_against_predictions(existing, slot)
    if existing and existing_keys == set(expected) and \
            len(existing) == len(expected):
        report = _verify_or_recover_slot_metadata(
            paths=paths, protocol=protocol, origin_slot=origin_slot, slot=slot,
            existing=existing, staging_payload=staging_payload,
            staging_path=staging_path, staging_sha=staging_sha,
            store_manifest=store_manifest, database_sha=database_sha,
            check_only=bool(args.check_only))
        report["databaseSha256"] = database_sha
        return report
    if args.check_only:
        return {
            "action": "check_only",
            "ok": False,
            "originSlot": origin_slot,
            "existingRows": len(existing),
            "expectedRows": len(expected),
            "missingRows": len(set(expected) - existing_keys),
            "note": "staged predictions exist but publication is incomplete",
        }
    fixture_issue = None
    if mode == CLOCK_MODE_FIXTURE:
        if getattr(args, "now", None) not in (None, ""):
            fixture_issue = pc.iso_utc(args.now)
        elif staging_payload is not None and \
                staging_payload.get("actualIssueUtc"):
            fixture_issue = staging_payload["actualIssueUtc"]
    audited_override = bool(args.allow_outside_window) or bool(
        staging_payload and staging_payload.get("auditedTimingOverride"))
    base_source_kind = (
        "prospective_live_capture"
        if staging_payload is None else "prospective_live_capture_resume")
    if mode == CLOCK_MODE_FIXTURE:
        base_source_kind += "_fixture_clock"
    if audited_override:
        base_source_kind += "_audited_override"
    report = _publish_predictions(
        paths=paths, protocol=protocol, slot_predictions=slot,
        actual_issue_utc=fixture_issue,
        allow_outside_window=audited_override,
        database_path=database_path, consumed_source_cutoff=args.consumed_cutoff,
        source_kind=base_source_kind, clock_mode=mode,
        fixture_clock=(mode == CLOCK_MODE_FIXTURE),
        allow_draft=bool(getattr(args, "allow_draft", False)))
    report["databaseSha256"] = database_sha
    report["resumedFromStaging"] = staging_payload is not None
    return report


def _games_from_universe_rows(rows: list[dict]) -> list[dict]:
    games = []
    for game_id in sorted({row["gameId"] for row in rows}):
        game_rows = [row for row in rows if row["gameId"] == game_id]
        tipoffs = sorted({row.get("scheduledTipoffUtc") for row in game_rows
                          if row.get("scheduledTipoffUtc")})
        targets = sorted({row.get("targetDate") for row in game_rows
                          if row.get("targetDate")})
        games.append({
            "gameId": game_id,
            "scheduledTipoffUtc": tipoffs[0] if len(tipoffs) == 1 else None,
            "targetDate": targets[0] if len(targets) == 1 else None,
            "home": None,
            "away": None,
            "rescheduled": False,
            "eligiblePlayerCount": len(game_rows),
        })
    return games


def _verify_or_recover_slot_metadata(*, paths: dict, protocol: dict,
                                     origin_slot: str, slot: dict,
                                     existing: list[dict],
                                     staging_payload, staging_path,
                                     staging_sha, store_manifest,
                                     database_sha=None,
                                     check_only: bool = False) -> dict:
    """Verify the requested slot's records/universe/manifest, recovering if safe."""
    staging_present = staging_payload is not None
    existing_universe_all = _read_jsonl(paths["universe"])
    existing_slot_rows = [row for row in existing_universe_all
                          if row.get("originSlot") == origin_slot]
    record_cases: dict[str, dict] = {}
    for record in existing:
        case = record.get("case") or {}
        key = case.get("caseKey")
        if key and key not in record_cases:
            record_cases[key] = case
    conflicts: list[str] = []
    for row in existing_slot_rows:
        key = row.get("caseKey")
        if key not in record_cases:
            conflicts.append(
                f"universe row {key!r} has no stored forecast case")
            continue
        try:
            fields = _row_case_fields(row)
        except Exception as error:  # noqa: BLE001
            conflicts.append(f"universe row {key!r} is invalid: {error}")
            continue
        differences = [
            field for field in _CASE_METADATA_FIELDS
            if fields.get(field) != record_cases[key].get(field)]
        if differences:
            conflicts.append(
                f"universe row {key} disagrees with the stored record case on "
                f"{differences}")
    if conflicts:
        return {
            "action": "metadata_conflict",
            "ok": False,
            "originSlot": origin_slot,
            "conflicts": conflicts,
            "note": "universe rows conflict with immutable stored records; "
                    "no metadata was rebuilt",
        }
    if staging_present:
        expected_rows = list(slot.get("universe") or [])
        strict_rows = True
    else:
        if existing_slot_rows and {
                row.get("caseKey") for row in existing_slot_rows} == set(
                    record_cases):
            expected_rows = existing_slot_rows
        else:
            try:
                expected_rows = _rows_from_records(existing)
            except PretipCaptureError as error:
                return {
                    "action": "metadata_conflict",
                    "ok": False,
                    "originSlot": origin_slot,
                    "conflicts": [str(error)],
                    "note": "stored records do not define one universe",
                }
        strict_rows = False
    try:
        _validate_rows_against_records(expected_rows, existing, origin_slot)
    except PretipCaptureError as error:
        return {
            "action": "metadata_conflict",
            "ok": False,
            "originSlot": origin_slot,
            "conflicts": [str(error)],
            "note": "expected universe/record agreement failed; no metadata "
                    "was rebuilt",
        }
    universe_state = _universe_state(
        paths, origin_slot, expected_rows, strict_rows=strict_rows)
    conflicts.extend(universe_state.get("conflicts") or [])
    missing: list[str] = []
    if universe_state["status"] in ("missing", "incomplete"):
        missing.append(f"universe:{universe_state['status']}")
    capture_manifest = _read_json(paths["capture_manifest"], default=None)
    entry = None
    records_sha = pc.sha256_file(paths["store"] / "forecast-records.jsonl")
    store_manifest_sha = (pc.manifest_sha256(store_manifest)
                          if store_manifest is not None else None)
    expected_merged = _universe_merged_rows(
        existing_universe_all, origin_slot, expected_rows)
    expected_merged_sha = _universe_sha_for_rows(expected_merged)
    if capture_manifest is None:
        missing.append("captureManifest")
    else:
        entries = [item for item in capture_manifest.get("slots") or []
                   if item.get("originSlot") == origin_slot]
        if len(entries) > 1:
            conflicts.append(
                f"capture manifest contains {len(entries)} entries for "
                f"{origin_slot}")
        elif entries:
            entry = entries[0]
        else:
            missing.append("captureManifest.slot")
        declared_protocol_sha = capture_manifest.get("protocolSha256")
        if not declared_protocol_sha:
            missing.append("captureManifest.protocolSha256")
        elif declared_protocol_sha != protocol["sha256"]:
            conflicts.append(
                "capture manifest protocolSha256 conflicts with the supplied "
                "protocol")
        declared_store_sha = capture_manifest.get("storeManifestSha256")
        if not declared_store_sha:
            missing.append("captureManifest.storeManifestSha256")
        elif store_manifest_sha and declared_store_sha != store_manifest_sha:
            conflicts.append(
                "capture manifest storeManifestSha256 conflicts with the store "
                "manifest")
        top_universe = capture_manifest.get("universe") or {}
        if entry is not None:
            if not top_universe.get("sha256"):
                missing.append("captureManifest.universe.sha256")
            elif top_universe.get("sha256") != expected_merged_sha:
                conflicts.append(
                    "capture manifest universe sha256 does not match the "
                    "recovered universe rows")
            if top_universe.get("rowCount") is None:
                missing.append("captureManifest.universe.rowCount")
            elif int(top_universe.get("rowCount")) != len(expected_merged):
                conflicts.append(
                    "capture manifest universe rowCount does not match the "
                    "recovered universe rows")
    if entry is not None:
        check = _slot_entry_conflicts(
            entry, origin_slot=origin_slot, expected_rows=expected_rows,
            records=existing, records_sha=records_sha, protocol=protocol,
            store_manifest=store_manifest,
            staging_sha=staging_sha if staging_present else None)
        conflicts.extend(check["conflicts"])
        missing.extend(check["missing"])
    if conflicts:
        return {
            "action": "metadata_conflict",
            "ok": False,
            "originSlot": origin_slot,
            "conflicts": sorted(set(conflicts)),
            "missing": sorted(set(missing)),
            "existingRows": len(existing),
            "universeStatus": universe_state["status"],
            "manifestSlotPresent": entry is not None,
            "note": "conflicting slot metadata; no universe or capture "
                    "manifest was rewritten",
        }
    complete = (
        capture_manifest is not None and entry is not None
        and not missing and universe_state["status"] == "complete")
    if complete:
        report = _replay_report(
            paths=paths, protocol=protocol, origin_slot=origin_slot,
            existing=existing,
            slot_predictions=slot if staging_present else None,
            capture_manifest=capture_manifest,
            staging_payload=staging_payload)
        report["metadata"] = {
            "recordsComplete": True,
            "universeComplete": True,
            "captureManifestSlotPresent": True,
            "complete": True,
        }
        return report
    if check_only:
        return {
            "action": "check_only",
            "ok": False,
            "originSlot": origin_slot,
            "existingRows": len(existing),
            "expectedRows": len(expected_rows) * len(serving.ARMS),
            "missing": sorted(set(missing)),
            "universeStatus": universe_state["status"],
            "manifestSlotPresent": entry is not None,
            "recoverable": True,
            "note": "check-only: slot metadata is incomplete but recoverable; "
                    "nothing was written",
        }
    if store_manifest is None:
        return {
            "action": "metadata_incomplete",
            "ok": False,
            "originSlot": origin_slot,
            "missing": sorted(set(missing)),
            "conflicts": [],
            "note": "store manifest is missing; cannot verify immutable "
                    "record integrity for metadata recovery",
        }
    record_errors: list[str] = []
    for record in existing:
        errors = pc.validate_forecast_record(record, manifest=store_manifest)
        if errors:
            record_errors.extend(errors[:2])
            break
    if record_errors:
        return {
            "action": "metadata_conflict",
            "ok": False,
            "originSlot": origin_slot,
            "conflicts": record_errors,
            "note": "stored records fail contract validation; metadata was "
                    "not rebuilt",
        }
    issue_values = sorted({record["actualIssueUtc"] for record in existing})
    consumed_values = sorted({
        record["consumedSourceCutoffUtc"] for record in existing})
    if len(issue_values) != 1 or len(consumed_values) != 1:
        return {
            "action": "metadata_conflict",
            "ok": False,
            "originSlot": origin_slot,
            "conflicts": [
                "stored records do not share one original issue/consumed "
                "cutoff; original publication evidence is ambiguous"],
            "note": "metadata was not rebuilt",
        }
    actual_issue = issue_values[0]
    consumed = consumed_values[0]
    try:
        published_at, commit_source = _original_commit_evidence(
            existing, entry, staging_payload)
    except PretipCaptureError as error:
        return {
            "action": "metadata_conflict",
            "ok": False,
            "originSlot": origin_slot,
            "conflicts": [str(error)],
            "note": "metadata was not rebuilt",
        }
    # A missing post-append commit evidence value is NOT inferred from the
    # pre-write issue time: the recovered entry records no commit evidence so
    # the grader denies release (capture_manifest_commit_time_missing /
    # publication_commit_missing) instead of qualifying on an unverified
    # commit.  When commit evidence exists it is preserved byte-for-byte.
    if published_at is None:
        commit_source = "commit_evidence_missing"
    record_diagnostic = False
    record_clock_mode = None
    record_override = False
    for record in existing:
        provenance = record.get("provenance") or {}
        timing_prov = provenance.get("timing")
        timing_prov = timing_prov if isinstance(timing_prov, dict) else {}
        if record.get("diagnostic") or \
                provenance.get("kind") == "retrospective_diagnostic":
            record_diagnostic = True
        if timing_prov.get("clockMode") == CLOCK_MODE_FIXTURE:
            record_clock_mode = CLOCK_MODE_FIXTURE
        if timing_prov.get("auditedTimingOverride"):
            record_override = True
    entry_dict = entry if isinstance(entry, dict) else {}
    staging_dict = staging_payload if isinstance(staging_payload, dict) else {}
    original_clock_mode = (
        entry_dict.get("clockMode") or staging_dict.get("clockMode")
        or record_clock_mode
        or (CLOCK_MODE_FIXTURE if staging_dict.get("diagnosticCapture")
            else CLOCK_MODE_LIVE))
    original_diagnostic = bool(
        entry_dict.get("diagnostic")
        if "diagnostic" in entry_dict else
        staging_dict.get("diagnosticCapture", False)) or record_diagnostic or \
        original_clock_mode == CLOCK_MODE_FIXTURE
    original_override = bool(
        entry_dict.get("auditedTimingOverride")
        if "auditedTimingOverride" in entry_dict else
        staging_dict.get("auditedTimingOverride", False)) or record_override
    original_source_kind = (
        (entry_dict.get("source") or {}).get("kind")
        or staging_dict.get("sourceKind"))
    if not original_source_kind:
        original_source_kind = "prospective_live_capture_recovered"
        if original_clock_mode == CLOCK_MODE_FIXTURE:
            original_source_kind += "_fixture_clock"
        if original_override:
            original_source_kind += "_audited_override"
    original_commit_source = (
        (entry_dict.get("timing") or {}).get("commitSource")
        or (staging_dict.get("publication") or {}).get("commitSource")
        or commit_source)
    if universe_state["status"] != "complete":
        universe_info = _write_universe_slot(paths, origin_slot, expected_rows)
        universe_written = True
    else:
        raw_universe = paths["universe"].read_bytes()
        universe_rows_now = _read_jsonl(paths["universe"])
        universe_info = {
            "path": _relpath(paths["universe"]),
            "sha256": _sha256_bytes(raw_universe),
            "rowCount": len(universe_rows_now),
            "slotRowCount": len(expected_rows),
            "slotRowsSha256": _slot_rows_sha(expected_rows),
        }
        universe_written = False
        if _sha256_bytes(raw_universe) != expected_merged_sha:
            return {
                "action": "metadata_conflict",
                "ok": False,
                "originSlot": origin_slot,
                "conflicts": [
                    "existing universe bytes do not match the expected merged "
                    "universe; refusing to claim recovery"],
            }
    slot_for_entry = dict(slot)
    if not slot_for_entry.get("games"):
        slot_for_entry["games"] = _games_from_universe_rows(expected_rows)
    if not slot_for_entry.get("scheduledTipoffUtc"):
        tipoffs = sorted({row.get("scheduledTipoffUtc")
                          for row in expected_rows
                          if row.get("scheduledTipoffUtc")})
        slot_for_entry["scheduledTipoffUtc"] = (
            tipoffs[0] if len(tipoffs) == 1 else None)
    if not slot_for_entry.get("targetDates"):
        slot_for_entry["targetDates"] = sorted({
            row.get("targetDate") for row in expected_rows
            if row.get("targetDate")})
    fresh = _slot_entry_from_publication(
        slot_predictions=slot_for_entry, records=existing,
        actual_issue_utc=actual_issue, published_at_utc=published_at,
        consumed_cutoff_utc=consumed, universe_info=universe_info,
        staging_path=(staging_path if staging_present else None),
        staging_sha256=(staging_sha if staging_present else None),
        source_kind=original_source_kind,
        database_path=None, database_sha256=database_sha,
        protocol=protocol, clock_mode=original_clock_mode,
        diagnostic=original_diagnostic,
        audited_timing_override=original_override,
        commit_source=original_commit_source,
        issue_source="recovered_original_issue")
    fresh["records"] = {"count": len(existing),
                        "recordsSha256": records_sha}
    fresh["storeRecordsSha256"] = records_sha
    if entry is not None:
        for key in (
                "actualIssueUtc", "publishedAtUtc", "actualCommitUtc",
                "diagnostic", "clockMode", "auditedTimingOverride", "timing",
                "consumedSourceCutoffUtc", "publication", "source",
                "games", "targetDates", "targetDate", "scheduledTipoffUtc",
                "scheduleRevision", "scheduleKnownFrom", "offsetHours",
                "excludedGames", "eligiblePlayers", "caseKeys",
                "caseKeysSha256", "eligibleCaseCount", "universeRowCount",
                "universeRowsSha256", "universeVersion", "statusCounts"):
            if key in entry:
                fresh[key] = entry[key]
        if not staging_present and entry.get("staging"):
            fresh["staging"] = entry["staging"]
    previous_recovery = entry.get("recovery") if entry is not None else None
    recovered_at = serving.iso_now()
    fresh["recoveredMetadata"] = True
    fresh["recovery"] = {
        "recoveredAtUtc": recovered_at,
        "evidence": ("valid_staging" if staging_present
                     else "stored_records"),
        "originalIssueUtc": actual_issue,
        "originalPublishedAtUtc": published_at,
        "actualCommitUtc": published_at,
        "commitEvidencePresent": published_at is not None,
        "commitEvidence": commit_source,
        "clockMode": original_clock_mode,
        "diagnostic": bool(original_diagnostic),
        "auditedTimingOverride": bool(original_override),
        "qualifiesForRelease": bool(
            (fresh.get("timing") or {}).get("qualifiesForRelease")),
        "missing": sorted(set(missing)),
        "universeRecovered": universe_written,
        "captureManifestRecovered": True,
        "forecastRecordsUntouched": True,
    }
    if previous_recovery is not None:
        fresh["recovery"]["priorRecovery"] = previous_recovery
    _update_capture_manifest(
        paths, protocol=protocol, store_manifest=store_manifest,
        slot_entry=fresh, universe_info=universe_info,
        records_sha256=records_sha,
        source_kind=((fresh.get("source") or {}).get("kind")
                     or "prospective_live_capture_recovered"))
    return {
        "action": "metadata_recovered",
        "ok": True,
        "originSlot": origin_slot,
        "recordCount": len(existing),
        "appended": 0,
        "replayed": len(existing),
        "statusCounts": serving.summarize_records(existing),
        "recordsSha256": records_sha,
        "universe": universe_info,
        "universeRecovered": universe_written,
        "recoveredMetadata": True,
        "recovery": fresh["recovery"],
        "captureManifest": {
            "path": _relpath(paths["capture_manifest"]),
            "sha256": pc.sha256_file(paths["capture_manifest"]),
        },
        "originalPublication": {
            "actualIssueUtc": actual_issue,
            "actualCommitUtc": published_at,
            "publishedAtUtc": published_at,
            "commitEvidence": commit_source,
            "commitEvidencePresent": published_at is not None,
            "clockMode": original_clock_mode,
            "diagnostic": bool(original_diagnostic),
            "auditedTimingOverride": bool(original_override),
            "qualifiesForRelease": bool(
                (fresh.get("timing") or {}).get("qualifiesForRelease")),
            "timing": fresh.get("timing"),
            "consumedSourceCutoffUtc": consumed,
        },
        "note": "metadata recovered from valid staging/stored records; "
                "forecast record bytes unchanged; recovery time recorded "
                "separately",
    }


def _publish_metadata_only(*, paths: dict, protocol: dict, slot: dict,
                           existing: list[dict], database_sha=None) -> dict:
    """Write universe + capture manifest for rows already present in the store."""
    origin_slot = slot["originSlot"]
    actual_values = sorted({record["actualIssueUtc"] for record in existing})
    actual_iso = actual_values[0] if actual_values else serving.iso_now()
    store_manifest = _store_manifest(paths)
    consumed_values = sorted({record["consumedSourceCutoffUtc"] for record in existing})
    consumed = consumed_values[0] if consumed_values else None
    universe_info = _write_universe_slot(paths, origin_slot, list(slot["universe"]))
    store_records_sha = pc.sha256_file(paths["store"] / "forecast-records.jsonl")
    staging_path = _staging_path(paths, origin_slot)
    staging_sha = pc.sha256_file(staging_path) if staging_path.exists() else None
    commit_iso, commit_source = _original_commit_evidence(existing)
    if commit_iso is None:
        commit_source = "commit_evidence_missing"
    record_diagnostic = any(
        record.get("diagnostic") or
        (record.get("provenance") or {}).get("kind") == "retrospective_diagnostic"
        for record in existing)
    record_override = any(
        ((record.get("provenance") or {}).get("timing") or {}).get(
            "auditedTimingOverride")
        for record in existing)
    record_fixture = any(
        ((record.get("provenance") or {}).get("timing") or {}).get("clockMode")
        == CLOCK_MODE_FIXTURE for record in existing)
    source_kind = "prospective_live_capture_recovered"
    if record_fixture:
        source_kind += "_fixture_clock"
    if record_override:
        source_kind += "_audited_override"
    slot_entry = _slot_entry_from_publication(
        slot_predictions=slot, records=existing, actual_issue_utc=actual_iso,
        published_at_utc=commit_iso,
        consumed_cutoff_utc=consumed or actual_iso,
        universe_info=universe_info, staging_path=staging_path,
        staging_sha256=staging_sha, source_kind=source_kind,
        database_path=None, database_sha256=database_sha, protocol=protocol,
        clock_mode=(CLOCK_MODE_FIXTURE if record_fixture else CLOCK_MODE_LIVE),
        diagnostic=bool(record_diagnostic or record_fixture or record_override),
        audited_timing_override=bool(record_override),
        commit_source=commit_source,
        issue_source="recovered_original_issue")
    slot_entry["records"] = {"count": len(existing),
                             "recordsSha256": store_records_sha}
    slot_entry["recoveredMetadata"] = True
    capture_manifest = _update_capture_manifest(
        paths, protocol=protocol, store_manifest=store_manifest or {},
        slot_entry=slot_entry, universe_info=universe_info,
        records_sha256=store_records_sha,
        source_kind="prospective_live_capture_recovered")
    return {
        "action": "metadata_recovered",
        "ok": True,
        "originSlot": origin_slot,
        "recordCount": len(existing),
        "appended": 0,
        "replayed": len(existing),
        "statusCounts": serving.summarize_records(existing),
        "recordsSha256": store_records_sha,
        "universe": universe_info,
        "captureManifest": {
            "path": _relpath(paths["capture_manifest"]),
            "sha256": pc.sha256_file(paths["capture_manifest"]),
        },
    }


# ---------------------------------------------------------------------------
# Read-only live preflight
# ---------------------------------------------------------------------------


def _free_bytes(path: Path) -> int:
    probe = Path(path)
    while not probe.exists():
        probe = probe.parent
    try:
        return int(shutil.disk_usage(probe).free)
    except OSError:
        return 0


def _file_snapshot(paths: dict, files) -> dict:
    snapshot = {}
    for key, path in files.items():
        path = Path(path)
        snapshot[key] = {
            "exists": path.exists(),
            "bytes": path.stat().st_size if path.exists() else None,
            "sha256": pc.sha256_file(path) if path.exists() else None,
        }
    return snapshot


def run_preflight(args) -> dict:
    """Read-only live preflight: hashes, DB/store read-only, eligibility, storage.

    Performs no writes to the database, store, capture root or protocol.  The
    filesystem snapshot of the database and capture artifacts is compared
    before/after the checks to prove the command is read-only.

    Preflight always uses the actual wall clock (no clock override) and
    reports protocol freeze/eligibility and origin publication-window gates
    for the live path; every capture root gets the same live checks.
    """
    errors: list[str] = []
    warnings: list[str] = []
    now_iso = _wall_clock_now()
    now_dt = pc.parse_utc(now_iso)
    paths = resolve_paths(
        capture_root=args.capture_root, store=args.store,
        universe=args.universe, capture_manifest=args.capture_manifest,
        staging_dir=args.staging_dir)
    db_path = Path(args.db).resolve()
    watched = {
        "database": db_path,
        "protocol": Path(args.protocol_file).resolve(),
        "storeManifest": paths["store"] / "manifest.json",
        "storeRecords": paths["store"] / "forecast-records.jsonl",
        "storeAppendLog": paths["store"] / "append-log.jsonl",
        "universe": paths["universe"],
        "captureManifest": paths["capture_manifest"],
    }
    before = _file_snapshot(paths, watched)

    report: dict = {
        "schemaVersion": SCHEMA_PREFLIGHT,
        "ok": False,
        "readOnly": True,
        "checkedAtUtc": now_iso,
        "clockMode": CLOCK_MODE_LIVE,
        "paths": {
            "database": _relpath(db_path),
            "captureRoot": _relpath(paths["capture_root"]),
            "store": _relpath(paths["store"]),
            "universe": _relpath(paths["universe"]),
            "captureManifest": _relpath(paths["capture_manifest"]),
            "protocol": _relpath(Path(args.protocol_file).resolve()),
        },
        "errors": errors,
        "warnings": warnings,
        "checks": {},
    }

    # 1. Protocol.
    require_frozen = bool(getattr(args, "require_frozen", False))
    protocol = None
    freeze_iso = None
    first_eligible = None
    tolerance = PUBLICATION_TOLERANCE_MINUTES
    frozen_boundary_ok = None
    try:
        protocol = load_protocol(args.protocol_file,
                                 require_frozen=require_frozen)
        freeze_iso = _protocol_freeze_utc(protocol)
        tolerance = _protocol_tolerance_minutes(protocol)
        first_eligible, first_declared = _protocol_first_eligible_slot(protocol)
        if freeze_iso is not None:
            frozen_boundary_ok = now_dt > pc.parse_utc(freeze_iso)
            if not frozen_boundary_ok:
                errors.append(
                    f"current wall clock {now_iso} is at or before "
                    f"protocol.frozenAtUtc {freeze_iso}; live publication "
                    "requires issue > freeze, so capturing now is not "
                    "permitted")
        report["checks"]["protocol"] = {
            "ok": True,
            "id": protocol["id"],
            "version": protocol["version"],
            "status": protocol["status"],
            "frozenAtUtc": protocol["frozenAtUtc"],
            "firstEligibleSlotUtc": first_eligible if first_declared else None,
            "publicationToleranceMinutes": tolerance,
            "frozenBoundaryOk": frozen_boundary_ok,
            "clockMode": CLOCK_MODE_LIVE,
            "sha256": protocol["sha256"],
            "path": protocol["pathRelative"],
        }
        if protocol["status"] != "frozen":
            warnings.append(
                "protocol is not frozen yet; real H24 publication requires a "
                "frozen protocol artifact")
    except PretipCaptureError as error:
        errors.append(str(error))
        report["checks"]["protocol"] = {"ok": False, "error": str(error)}
        protocol = None

    # 2. Database read-only access and identity.
    db_ok = False
    database_sha = None
    server = None
    if not db_path.exists():
        errors.append(f"database not found: {db_path}")
        report["checks"]["database"] = {"ok": False, "error": "missing"}
    else:
        try:
            database_sha = pc.sha256_file(db_path)
            con = sqlite3.connect("file:" + str(db_path) + "?mode=ro", uri=True)
            try:
                con.execute("PRAGMA query_only = ON")
                count = con.execute(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type='table'"
                ).fetchone()[0]
            finally:
                con.close()
            db_ok = True
            report["checks"]["database"] = {
                "ok": True,
                "path": _relpath(db_path),
                "sha256": database_sha,
                "tables": int(count),
                "opened": "read-only (mode=ro, PRAGMA query_only=ON)",
                "writableByProducer": False,
            }
        except Exception as error:  # noqa: BLE001
            errors.append(f"database read-only open failed: {error}")
            report["checks"]["database"] = {"ok": False, "error": str(error)}

    # 3. Store integrity + pinned identity.
    store_info = {"exists": paths["store"].exists()}
    store_manifest = None
    if paths["store"].exists():
        try:
            store_manifest = _store_manifest(paths)
            summary = pc.validate_store(paths["store"])
            store_info.update({"ok": True, "validation": summary})
            report["checks"]["store"] = store_info
            if store_manifest is not None and protocol is not None:
                _verify_store_protocol(store_manifest, protocol)
                store_info["protocolMatches"] = True
            if store_manifest is not None and database_sha is not None:
                pinned = (store_manifest.get("sourceHashes") or {}).get("database")
                if pinned and pinned != database_sha:
                    msg = (
                        "database snapshot differs from the store manifest's "
                        f"pinned snapshot ({database_sha} != {pinned}); capture "
                        "for new slots must use the pinned snapshot or a new "
                        "protocol/store version")
                    errors.append(msg)
                    store_info["databasePinned"] = False
                    store_info["pinnedDatabaseSha256"] = pinned
                else:
                    store_info["databasePinned"] = True
        except Exception as error:  # noqa: BLE001
            errors.append(f"store validation failed: {error}")
            report["checks"]["store"] = {"ok": False, "error": str(error)}
            store_info["ok"] = False
    else:
        store_info["ok"] = True
        store_info["note"] = "store not yet created (first publication)"
        report["checks"]["store"] = store_info

    # 4. Origin evidence / universe eligibility / publication window.
    origin = pc.iso_utc(args.origin) if args.origin else None
    if origin and db_ok:
        try:
            server = serving.PretipServer(
                db_path, tuning_path=args.tuning,
                prior_pool_path=args.prior_pool,
                prior_pool_meta_path=args.prior_pool_meta)
            slot = server.enumerate_universe(
                origin, slot_name=args.slot, offset_hours=args.offset_hours)
            origin_dt = pc.parse_utc(origin)
            games = slot["games"]
            if not games:
                errors.append(
                    f"no origin-known scheduled games imply origin {origin} for "
                    f"slot {args.slot} (offset {slot['offsetHours']}h)")
            if not slot["universe"]:
                errors.append("universe enumeration returned zero eligible cases")
            if protocol is not None and first_eligible is not None and \
                    origin_dt < pc.parse_utc(first_eligible):
                if protocol.get("status") == "frozen":
                    errors.append(
                        f"origin slot {origin} predates "
                        f"protocol.firstEligibleSlotUtc {first_eligible}; the "
                        "live capture path refuses non-eligible origins")
                else:
                    warnings.append(
                        f"origin slot {origin} predates "
                        f"protocol.firstEligibleSlotUtc {first_eligible}")
            existing = _records_for_slot(paths, slot["originSlot"])
            existing_keys = {(record["arm"], record["case"]["caseKey"])
                             for record in existing}
            expected = [(arm, row["caseKey"]) for row in slot["universe"]
                        for arm in serving.ARMS]
            missing = sorted(set(expected) - existing_keys)
            extra = sorted(existing_keys - set(expected))
            if missing:
                warnings.append(
                    f"{len(missing)} expected rows not yet published for "
                    f"{slot['originSlot']} (capture pending)")
            if extra:
                warnings.append(
                    f"{len(extra)} existing rows are not in the current "
                    "enumerated universe")
            within = pc.within_publication_window(
                now_iso, origin, tolerance)
            delta_min = (now_dt - origin_dt).total_seconds() / 60.0
            earliest_tipoff = slot.get("scheduledTipoffUtc")
            before_tipoff = (
                now_dt < pc.parse_utc(earliest_tipoff)
                if earliest_tipoff else None)
            if not within:
                if delta_min < -tolerance:
                    warnings.append(
                        f"capture window opens in "
                        f"{(-delta_min - tolerance):.1f} min "
                        f"(origin {origin}); do not publish before the window")
                else:
                    warnings.append(
                        f"publication window closed {-delta_min:.1f} min after "
                        f"origin {origin}; lateIssuance would apply")
            if before_tipoff is False:
                warnings.append(
                    f"current wall clock {now_iso} is at or after the "
                    f"origin-known tipoff {earliest_tipoff}; live publication "
                    "would be late/post-tip and is ineligible for release")
            report["checks"]["origin"] = {
                "ok": bool(games and slot["universe"]),
                "origin": origin,
                "originSlot": slot["originSlot"],
                "slotName": slot["slotName"],
                "offsetHours": slot["offsetHours"],
                "scheduledTipoffUtc": slot["scheduledTipoffUtc"],
                "targetDates": slot["targetDates"],
                "scheduleRevision": slot["scheduleRevision"],
                "scheduleKnownFrom": slot["scheduleKnownFrom"],
                "scheduleSource": slot["scheduleSource"],
                "gameIds": [g["gameId"] for g in games],
                "games": [{
                    "gameId": g["gameId"],
                    "scheduledTipoffUtc": g["scheduledTipoffUtc"],
                    "targetDate": g["targetDate"],
                    "rescheduled": bool(g.get("rescheduled")),
                } for g in games],
                "excludedGames": slot["excludedGames"],
                "eligibleCaseCount": len(slot["universe"]),
                "eligiblePlayers": sorted({row["playerId"] for row in slot["universe"]}),
                "unknownCandidates": len(slot.get("unknownCandidates") or []),
                "universeStatuses": slot["universeStatuses"],
                "observedSourceCutoffUtc": slot["sourceCutoffUtc"],
                "knownDateBound": slot["knownDateBound"],
                "existingRows": len(existing),
                "expectedRows": len(expected),
                "missingRows": len(missing),
                "publication": {
                    "nowUtc": now_iso,
                    "withinWindow": within,
                    "deltaMinutes": round(delta_min, 3),
                    "toleranceMinutes": tolerance,
                    "beforeTipoff": before_tipoff,
                    "lateIssuance": (not before_tipoff
                                     if before_tipoff is not None else None),
                    "protocolFrozenAtUtc": freeze_iso,
                    "frozenBoundaryOk": frozen_boundary_ok,
                    "firstEligibleSlotUtc": (
                        first_eligible if protocol is not None else None),
                    "clockMode": CLOCK_MODE_LIVE,
                    "note": (
                        "preflight is read-only and uses the real wall clock; "
                        "publication requires issue AND post-append commit "
                        "inside the window, after freeze and strictly before "
                        "the origin-known tipoff"),
                },
            }
            report["checks"]["arms"] = {
                "ok": True,
                "arms": list(serving.ARMS),
                "baseline": {
                    "modelVersion": serving.BASELINE_MODEL_VERSION,
                    "providerId": server.provider_descriptor.get("providerId"),
                    "providerVersion": server.provider_descriptor.get("providerVersion"),
                    "calibrationMode": server.provider_config["calibration_mode"],
                    "historicalReference": server.provider_config["historical_reference"],
                    "fitSha256": server.baseline_fit_sha256(),
                },
                "candidate": {
                    "artifactVersion": serving.RECENT_ARTIFACT_VERSION,
                    "priorPoolBlock": server.recent["priorPoolBlock"],
                    "priorFitCutoffUtc": server.recent["priorFitCutoffUtc"],
                    "tuningSha256": server.recent["tuningSha256"],
                    "priorPoolSha256": server.recent["priorPoolSha256"],
                    "fitSha256": server.recent["fitSha256"],
                },
                "drawCount": server.draw_count,
                "scoringRevision": serving.SCORING_REVISION,
            }
        except Exception as error:  # noqa: BLE001
            errors.append(f"origin/universe preflight failed: {error}")
            report["checks"]["origin"] = {"ok": False, "error": str(error)}
        finally:
            if server is not None:
                server.close()
    elif not origin:
        warnings.append("no --origin supplied; skipped origin/universe checks")

    # 5. Storage headroom and write intent (no writes performed).
    capture_root = paths["capture_root"]
    free = _free_bytes(capture_root)
    writable_target = capture_root
    while not writable_target.exists():
        writable_target = writable_target.parent
    storage_ok = free >= MIN_FREE_BYTES and os.access(writable_target, os.W_OK)
    report["checks"]["storage"] = {
        "ok": bool(storage_ok),
        "captureRoot": _relpath(capture_root),
        "freeBytes": free,
        "minFreeBytes": MIN_FREE_BYTES,
        "captureRootWritable": os.access(writable_target, os.W_OK),
        "note": "preflight writes nothing; headroom checked read-only",
    }
    if not storage_ok:
        errors.append(
            f"insufficient storage headroom at {_relpath(capture_root)}: "
            f"{free} bytes free (need {MIN_FREE_BYTES})")

    # 6. Read-only proof: watched files must be byte-identical after checks.
    after = _file_snapshot(paths, watched)
    changed = [key for key in watched
               if before[key]["sha256"] != after[key]["sha256"]
               or before[key]["bytes"] != after[key]["bytes"]]
    report["checks"]["readOnlyProof"] = {
        "ok": not changed,
        "watched": sorted(watched),
        "changed": changed,
        "databaseSha256Before": before["database"]["sha256"],
        "databaseSha256After": after["database"]["sha256"],
        "note": "no database, store or protocol bytes changed during preflight",
    }
    if changed:
        errors.append(f"preflight changed watched files: {changed}")

    report["ok"] = not errors
    report["errors"] = errors
    report["warnings"] = warnings
    return report


# ---------------------------------------------------------------------------
# Synthetic capture fixture for Part I.4
# ---------------------------------------------------------------------------


def _fixture_draws(seed: int, *, arm_index: int, minutes_mean: float = 24.0):
    rng = np.random.default_rng((int(seed) + 7919 * (arm_index + 1)) & 0xFFFFFFFF)
    minutes = np.clip(rng.normal(minutes_mean, 6.0, serving.DRAW_COUNT), 0.0, 40.0)
    fpts = np.clip(minutes * 0.9 + rng.normal(0.0, 5.0, serving.DRAW_COUNT), 0.0, 80.0)
    return {
        "drawIds": list(range(serving.DRAW_COUNT)),
        "minutes": [round(float(value), 6) for value in minutes],
        "fpts": [round(float(value), 6) for value in fpts],
    }


def _fixture_case_specs():
    base = {
        "season": serving.CASE_SEASON,
        "gameId": "0022600478",
        "league": serving.LEAGUE,
        "scoringRevision": serving.SCORING_REVISION,
        "slotName": "H24",
        "scheduledOriginUtc": "2026-12-30T20:00:00Z",
        "scheduledTipoffUtc": "2026-12-31T20:00:00Z",
        "targetDate": "2026-12-31",
    }
    specs = [
        {"playerId": "900001", "scenario": "normal_pair",
         "labelHint": {"outcomeState": "verified_played", "note": "normal matched pair"},
         "baseline": "issued", "candidate": "issued"},
        {"playerId": "900002", "scenario": "official_zero",
         "labelHint": {"outcomeState": "verified_dnp",
                       "note": "official Out/Doubtful zero for both arms -> verified nonappearance label"},
         "baseline": "official_status_zero", "candidate": "official_status_zero"},
        {"playerId": "900003", "scenario": "baseline_abstention_candidate_only",
         "labelHint": {"outcomeState": "verified_played",
                       "note": "debut: baseline abstains for no personal history, candidate issues from league/rookie donor prior"},
         "baseline": "abstained", "candidate": "issued"},
        {"playerId": "900004", "scenario": "fallback_pair_pending_label",
         "labelHint": {"outcomeState": "pending",
                       "note": "pending final label; baseline result-bearing fallback with declared fallback metadata"},
         "baseline": "fallback", "candidate": "issued"},
        {"playerId": "900005", "scenario": "pair_missing_label",
         "labelHint": {"outcomeState": "missing",
                       "note": "missing final label; both arms issued"},
         "baseline": "issued", "candidate": "issued"},
        {"playerId": "900006", "scenario": "late_issuance_pair",
         "labelHint": {"outcomeState": "verified_played",
                       "note": "post-tip issuance: lateIssuance=true, excluded from H24 primary by grader"},
         "baseline": "issued", "candidate": "issued",
         "actualIssueUtc": "2026-12-31T20:05:00Z", "late": True},
        {"playerId": "900007", "scenario": "revised_tipoff_pair",
         "labelHint": {"outcomeState": "verified_played",
                       "verifiedTipoffUtc": "2026-12-31T21:30:00Z",
                       "scheduleIdentity": "revised",
                       "note": "origin-known tipoff 20:00Z later revised to 21:30Z; record keeps origin-known tipoff and is excluded from H24 primary as revised identity"},
         "baseline": "issued", "candidate": "issued"},
        {"playerId": "900008", "scenario": "missing_forecast_candidate",
         "labelHint": {"outcomeState": "verified_played",
                       "note": "candidate row deliberately omitted -> grader reports missing for candidate, issued for baseline"},
         "baseline": "issued", "candidate": None},
    ]
    for spec in specs:
        case = pc.build_case(**base, playerId=spec["playerId"])
        spec["case"] = case
    return specs


def build_capture_fixture(output_dir=DEFAULT_FIXTURE_ROOT, *, overwrite=False) -> dict:
    """Write the synthetic contract-shaped capture fixture (Part I.4 input).

    Not real evidence: all records carry ``provenance.kind="fixture"`` and
    synthetic draws.  Scenarios cover a normal pair, official Doubtful/Out
    zero, baseline abstention with candidate-only issuance, fallback/pending
    label, missing label, post-tip issuance, revised tipoff, and a missing
    forecast row for one arm.
    """
    output = Path(output_dir).resolve()
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise PretipCaptureError(
            f"fixture output {output} exists and is not empty; pass overwrite=True")
    if output.exists() and overwrite:
        for child in output.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    output.mkdir(parents=True, exist_ok=True)
    store = output / "store"
    store.mkdir(parents=True, exist_ok=True)
    protocol_payload = {
        "schemaVersion": "prospective-2027-protocol-1",
        "protocol": {
            "id": "prospective-capture-fixture",
            "version": 1,
            "part": "I.3 fixture",
            "name": "Synthetic capture fixture for Part I.4 grader development",
            "status": "draft",
            "frozenAtUtc": "2026-12-30T19:00:00Z",
        },
        "fixture": True,
        "note": (
            "Synthetic fixture only; never real evidence and never release-"
            "eligible. Real H24 protocol is frozen by Part I.4."),
    }
    protocol_path = output / "protocol.fixture.json"
    _write_json_atomic(protocol_path, protocol_payload)
    protocol = load_protocol(protocol_path, require_frozen=False)
    origin = "2026-12-30T20:00:00Z"
    origin_slot = f"H24@{origin}"
    schedule_revision = "sched-fixture-20261230"
    specs = _fixture_case_specs()
    universe_rows = []
    for spec in specs:
        case = spec["case"]
        universe_rows.append({
            "caseKey": case["caseKey"],
            "season": case["season"],
            "gameId": case["gameId"],
            "playerId": case["playerId"],
            "league": case["league"],
            "scoringRevision": case["scoringRevision"],
            "slotName": case["slotName"],
            "scheduledOriginUtc": case["scheduledOriginUtc"],
            "scheduledTipoffUtc": case["scheduledTipoffUtc"],
            "targetDate": case["targetDate"],
            "originSlot": case["originSlot"],
            "scheduleRevision": schedule_revision,
            "scheduleKnownFrom": "2026-12-30T19:55:00Z",
            "team": "1610612737",
            "teamAbbr": "ATL",
            "opponent": "1610612749",
            "opponentAbbr": "MIL",
            "homeAway": 1.0,
            "week": 11,
            "membershipStatus": "verified",
            "membershipVerified": True,
            "teamSource": "fixture",
            "scheduleStatus": "authoritative",
            "scheduledGameRescheduled": False,
            "universeVersion": "origin-universe-1",
            "universeRevisionId": "fixture-universe-20261230",
            "source": "synthetic_capture_fixture",
        })
    baseline_identity = pc.sha256_canonical({
        "arm": serving.BASELINE_ARM, "version": serving.BASELINE_ARTIFACT_VERSION,
        "fixture": True})
    recent_identity = pc.sha256_canonical({
        "arm": serving.CANDIDATE_ARM, "version": serving.RECENT_ARTIFACT_VERSION,
        "fixture": True})
    manifest = pc.build_manifest(
        protocol=protocol_block(protocol),
        representation={
            "version": "aligned-draws-1",
            "drawCount": serving.DRAW_COUNT,
            "drawIds": f"0..{serving.DRAW_COUNT - 1}",
            "fields": ["minutes", "fpts"],
            "pairedAcrossArms": True,
        },
        scoring=pc.scoring_block(serving.SCORING_WEIGHTS),
        candidateArtifacts={
            serving.BASELINE_ARM: {"version": serving.BASELINE_ARTIFACT_VERSION,
                                   "sha256": baseline_identity},
            serving.CANDIDATE_ARM: {"version": serving.RECENT_ARTIFACT_VERSION,
                                    "sha256": recent_identity},
        },
        sourceHashes={
            "fixture:generator": pc.sha256_canonical(
                {"generator": "model.pretip_capture.build_capture_fixture",
                 "version": 1}),
        },
        fitHashes={
            serving.BASELINE_ARM: {
                "sha256": baseline_identity,
                "cutoffUtc": "2026-12-16T00:00:00Z",
                "note": "fixture baseline fit identity (not a real fit)",
            },
            serving.CANDIDATE_ARM: {
                "sha256": recent_identity,
                "cutoffUtc": "2026-12-09T12:00:00Z",
                "note": "fixture candidate fit identity (not a real fit)",
            },
        },
        seed={
            "bootstrapSeed": pc.BOOTSTRAP_SEED,
            "bootstrapReplicates": pc.BOOTSTRAP_REPLICATES,
            "caseSeedPolicy": (
                "fixture: deterministic case seed from canonical caseKey "
                "(sha256) shared by both arms; drawIds 0..319"),
            "pairedAcrossArms": True,
        },
        originPolicy={
            "primarySlot": "H24",
            "slotOffsetHours": 24.0,
            "publicationToleranceMinutes": PUBLICATION_TOLERANCE_MINUTES,
            "requirePublicationBeforeTipoff": True,
            "secondarySlots": [
                {"slotName": "H3", "slotOffsetHours": 3.0},
                {"slotName": "H48", "slotOffsetHours": 48.0},
            ],
            "fixture": True,
        },
        cutoffPolicy={
            "fitCutoff": "fixture only; pinned cutoffs strictly before origin",
            "consumedSourceCutoff": "fixture only; 2026-12-30T19:58:00Z <= origin",
            "lateCorrections": "fixture: original forecasts retained",
        },
        eligibility={
            "season": serving.CASE_SEASON,
            "seasonType": "regular",
            "fixture": True,
            "independentOfArmForecast": True,
            "debutsIncluded": True,
        },
        labels={"finalLabelPackage": "separate (grader input)", "fixture": True},
        extra={
            "fixture": True,
            "fixtureNote": (
                "Synthetic contract-shaped capture fixture; provenance.kind="
                "'fixture' on every row; never release-eligible."),
        },
    )
    records = []
    for spec in specs:
        case = spec["case"]
        scenario = spec["scenario"]
        late = bool(spec.get("late"))
        actual_issue = spec.get("actualIssueUtc", "2026-12-30T20:01:12Z")
        seed = int(hashlib.sha256(case["caseKey"].encode("utf-8")).hexdigest()[:16], 16)
        for arm_index, arm in enumerate(serving.ARMS):
            status_expected = spec[("baseline" if arm == serving.BASELINE_ARM
                                    else "candidate")]
            if status_expected is None:
                continue
            calibration = (
                {"applied": False, "reason": "synthetic fixture (not a real serving output)",
                 "source": "fixture", "version": None,
                 "fitCutoffUtc": ("2026-12-16T00:00:00Z"
                                  if arm == serving.BASELINE_ARM
                                  else "2026-12-09T12:00:00Z")})
            provenance = {
                "kind": "fixture",
                "source": "model.pretip_capture.build_capture_fixture",
                "modelVersion": (serving.BASELINE_ARTIFACT_VERSION
                                 if arm == serving.BASELINE_ARM
                                 else serving.RECENT_ARTIFACT_VERSION),
                "calibration": calibration,
                "consumedEvidence": {
                    "originSlot": case["originSlot"],
                    "evidenceIds": [f"fixture:schedule:{schedule_revision}",
                                    "fixture:snapshot:fixture",
                                    "fixture:injury:fixture"],
                    "fixture": True,
                },
                "fixtureScenario": scenario,
                "caseSeed": seed,
                "drawCount": serving.DRAW_COUNT,
                "note": (
                    "Synthetic fixture row for Part I.4 grader development; "
                    "not a real serving output and never release-eligible."),
            }
            reason = None
            fallback = None
            result = None
            extra = None
            if status_expected == "issued":
                result = _fixture_draws(seed, arm_index=arm_index,
                                        minutes_mean=24.0 + 4.0 * arm_index)
            elif status_expected == "fallback":
                result = _fixture_draws(seed, arm_index=arm_index,
                                        minutes_mean=22.0)
                fallback = {
                    "source": "fixture_declared_fallback",
                    "reason": "DISCIPLINE_PARTIALLY_VERIFIED",
                    "version": serving.BASELINE_ARTIFACT_VERSION,
                }
                reason = "DISCIPLINE_PARTIALLY_VERIFIED"
            elif status_expected == "official_status_zero":
                result = {"drawIds": list(range(serving.DRAW_COUNT)),
                          "minutes": [0.0] * serving.DRAW_COUNT,
                          "fpts": [0.0] * serving.DRAW_COUNT}
                reason = pc.REASON_OFFICIAL_ZERO
            elif status_expected == "abstained":
                reason = pc.REASON_ABSTAINED_NO_HISTORY
            else:
                raise PretipCaptureError(
                    f"unknown fixture arm status {status_expected!r}")
            if late:
                extra = {"lateIssuance": True}
            records.append(pc.build_forecast_record(
                manifest=manifest, case=case, arm=arm, forecastRevision=1,
                actualIssueUtc=actual_issue,
                verifiedTipoffUtc=case["scheduledTipoffUtc"],
                scheduleRevision=schedule_revision,
                fitCutoffUtc=("2026-12-16T00:00:00Z"
                              if arm == serving.BASELINE_ARM
                              else "2026-12-09T12:00:00Z"),
                consumedSourceCutoffUtc="2026-12-30T19:58:00Z",
                evidenceIds=[f"fixture:schedule:{schedule_revision}",
                             "fixture:snapshot:fixture",
                             f"fixture:artifact:{arm}"],
                provenance=provenance,
                status=status_expected, reason=reason, result=result,
                fallback=fallback, diagnostic=False, extra=extra))
    records.sort(key=lambda record: (
        record["case"]["gameId"], record["case"]["playerId"], record["arm"]))
    append_result = pc.append_forecast_records(
        store, records, manifest=manifest, now="2026-12-30T20:01:12Z")
    universe_path = output / "universe.jsonl"
    _write_jsonl_atomic(universe_path, universe_rows)
    universe_sha = pc.sha256_file(universe_path)
    records_sha = pc.sha256_file(store / "forecast-records.jsonl")
    manifest_sha = pc.manifest_sha256(manifest)
    capture_manifest = {
        "schemaVersion": SCHEMA_CAPTURE_MANIFEST,
        "generatedAtUtc": "2026-12-30T20:01:12Z",
        "updatedAtUtc": "2026-12-30T20:01:12Z",
        "producer": "model.pretip_capture.build_capture_fixture",
        "fixture": True,
        "storeDir": _relpath(store),
        "storeManifestSha256": manifest_sha,
        "protocol": protocol_block(protocol),
        "protocolSha256": protocol["sha256"],
        "arms": list(serving.ARMS),
        "drawCount": serving.DRAW_COUNT,
        "scoringRevision": serving.SCORING_REVISION,
        "universe": {
            "path": _relpath(universe_path),
            "sha256": universe_sha,
            "rowCount": len(universe_rows),
        },
        "slots": [{
            "slotName": "H24",
            "scheduledOriginUtc": origin,
            "originSlot": origin_slot,
            "offsetHours": 24.0,
            "scheduledTipoffUtc": "2026-12-31T20:00:00Z",
            "targetDate": "2026-12-31",
            "targetDates": ["2026-12-31"],
            "scheduleRevision": schedule_revision,
            "scheduleKnownFrom": "2026-12-30T19:55:00Z",
            "gameIds": ["0022600478"],
            "games": [{
                "gameId": "0022600478",
                "scheduledTipoffUtc": "2026-12-31T20:00:00Z",
                "targetDate": "2026-12-31",
                "eligiblePlayerCount": len(universe_rows),
            }],
            "excludedGames": [],
            "eligiblePlayers": [spec["playerId"] for spec in specs],
            "eligibleCaseCount": len(universe_rows),
            "actualIssueUtc": "2026-12-30T20:01:12Z",
            "publishedAtUtc": "2026-12-30T20:01:12Z",
            "consumedSourceCutoffUtc": "2026-12-30T19:58:00Z",
            "publication": {
                "withinWindow": True,
                "beforeTipoff": True,
                "lateIssuance": False,
                "toleranceMinutes": PUBLICATION_TOLERANCE_MINUTES,
                "note": ("one late-issuance case (player 900006) carries "
                         "lateIssuance=true at the record level"),
            },
            "source": {
                "kind": "fixture",
                "note": "synthetic fixture; not real evidence",
            },
            "universeRowCount": len(universe_rows),
            "records": {"count": len(records), "recordsSha256": records_sha},
            "statusCounts": serving.summarize_records(records),
        }],
        "capturePolicy": {
            "fixture": True,
            "note": "Synthetic fixture matching the real capture schema; see fixture-manifest.json",
        },
        "source": {"kind": "fixture"},
    }
    capture_manifest_path = output / "capture-manifest.json"
    _write_json_atomic(capture_manifest_path, capture_manifest)
    fixture_cases = []
    for spec in specs:
        case = spec["case"]
        fixture_cases.append({
            "caseKey": case["caseKey"],
            "gameId": case["gameId"],
            "playerId": case["playerId"],
            "scenario": spec["scenario"],
            "labelHint": spec["labelHint"],
            "expectedArmStatus": {
                serving.BASELINE_ARM: spec["baseline"],
                serving.CANDIDATE_ARM: spec["candidate"],
            },
        })
    fixture_manifest = {
        "schemaVersion": SCHEMA_FIXTURE,
        "generatedAtUtc": "2026-12-30T19:00:00Z",
        "fixture": True,
        "generator": "model.pretip_capture.build_capture_fixture",
        "regenerateCommand": (
            "PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python "
            "-m model.pretip_capture fixture --output model/fixtures/prospective-2027/capture --overwrite"),
        "note": (
            "Synthetic contract-shaped capture fixture for Part I.4 grader "
            "development. All forecast rows have provenance.kind='fixture' and "
            "must never be treated as real evidence or release-eligible."),
        "paths": {
            "storeDir": "store",
            "storeManifest": "store/manifest.json",
            "forecastRecords": "store/forecast-records.jsonl",
            "universe": "universe.jsonl",
            "captureManifest": "capture-manifest.json",
            "protocol": "protocol.fixture.json",
        },
        "hashes": {
            "manifestSha256": manifest_sha,
            "recordsSha256": records_sha,
            "universeSha256": universe_sha,
            "captureManifestSha256": pc.sha256_file(capture_manifest_path),
            "protocolSha256": protocol["sha256"],
        },
        "counts": {
            "universeRows": len(universe_rows),
            "recordCount": len(records),
            "eligibleCaseCount": len(universe_rows),
            "statusCounts": serving.summarize_records(records),
            "append": {key: append_result.get(key) for key in
                       ("appended", "replayed", "conflicts", "recordCount")},
        },
        "cases": fixture_cases,
        "scenarioHints": {
            "normal_pair": "player 900001: both arms issued, label verified_played",
            "official_zero": "player 900002: both arms official_status_zero (all-zero draws), label verified_dnp",
            "baseline_abstention_candidate_only": "player 900003: baseline abstained (abstained_no_personal_history), candidate issued; label verified_played",
            "fallback_pending": "player 900004: baseline fallback with declared fallback metadata, candidate issued; label pending",
            "missing_label": "player 900005: both arms issued; label missing",
            "late_issuance": "player 900006: both arms issued with lateIssuance=true and actualIssueUtc after origin-known tipoff; label verified_played; excluded from H24 primary with late-issuance reason",
            "revised_tipoff": "player 900007: both arms issued using origin-known tipoff 2026-12-31T20:00:00Z; label hint says verified tipoff revised to 21:30Z and scheduleIdentity='revised'; excluded from H24 primary as revised game identity",
            "missing_forecast_candidate": "player 900008: baseline issued, candidate row absent -> grader reports missing for candidate",
        },
        "finalLabelHints": {
            "package": "grader-owned; NOT included in this fixture",
            "note": (
                "fixture-manifest.json case.labelHint gives the intended final-"
                "label outcome scenario for grader tests; real final-label "
                "packages are built separately by Part I.4 from verified finals."),
        },
    }
    _write_json_atomic(output / "fixture-manifest.json", fixture_manifest)
    readme = """# Synthetic capture fixture (Part I.3 -> Part I.4)

Synthetic, contract-shaped capture package for developing and testing the
Part I.4 prospective grader **before** the first real H24 publication.  Every
forecast row carries `provenance.kind = "fixture"`; nothing here is real
evidence and nothing is release-eligible.  Real H24 records are captured under
`data/eval/prospective-2027/capture/` with `provenance.kind = "serving"`.

## Contents

| Path | Purpose |
| --- | --- |
| `store/manifest.json` | contract manifest (`model.prospective_contract`) |
| `store/forecast-records.jsonl` | immutable forecast records (one row per arm/case/revision) |
| `store/append-log.jsonl` | append/replay log |
| `universe.jsonl` | full eligible player-game universe for the slot (8 cases) |
| `capture-manifest.json` | per-slot universe/game/publication index (same schema as live capture) |
| `fixture-manifest.json` | scenario hints, label hints, expected arm statuses, hashes |
| `protocol.fixture.json` | draft fixture protocol block (not the frozen H24 protocol) |

Regenerate with:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \\
  -m model.pretip_capture fixture \\
  --output model/fixtures/prospective-2027/capture --overwrite
```

## Scenarios (one H24 slot: `H24@2026-12-30T20:00:00Z`, game `0022600478`)

| playerId | scenario | baseline | candidate | label hint |
| --- | --- | --- | --- | --- |
| 900001 | normal pair | issued | issued | verified_played |
| 900002 | official Out/Doubtful zero | official_status_zero | official_status_zero | verified_dnp |
| 900003 | debut, baseline abstains | abstained (`abstained_no_personal_history`) | issued | verified_played |
| 900004 | fallback + pending label | fallback (declared metadata) | issued | pending |
| 900005 | missing label | issued | issued | missing |
| 900006 | post-tip issuance | issued, `lateIssuance=true` | issued, `lateIssuance=true` | verified_played (excluded from primary) |
| 900007 | revised tipoff hint | issued (origin-known tipoff 20:00Z) | issued | verified_played, verified tipoff 21:30Z, `scheduleIdentity=revised` (excluded from primary) |
| 900008 | missing candidate row | issued | no row -> missing | verified_played |

15 forecast rows: baseline issued 5 / fallback 1 / official_status_zero 1 /
abstained 1; candidate issued 6 / official_status_zero 1 / missing 1.

Final labels are **not** part of this fixture: the grader owns the separate
final-label package and can construct labels from `fixture-manifest.json`
`cases[].labelHint`.  The fixture universe mirrors the live capture universe
schema so the same loader (`model.prospective_eval.load_forecast_package` /
`model.pretip_capture` helpers) works for both.
"""
    _write_bytes_atomic(output / "README.md", readme.encode("utf-8"))
    return fixture_manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _add_common(parser):
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite database (opened read-only)")
    parser.add_argument("--capture-root", type=Path, default=None,
                        help="capture root (default data/eval/prospective-2027/capture)")
    parser.add_argument("--store", type=Path, default=None)
    parser.add_argument("--universe", type=Path, default=None)
    parser.add_argument("--capture-manifest", type=Path, default=None)
    parser.add_argument("--staging-dir", type=Path, default=None)
    parser.add_argument("--protocol-file", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--slot", default=serving.PRIMARY_SLOT,
                        help="slot name (H24 primary; H3/H48 secondary)")
    parser.add_argument("--offset-hours", type=float, default=None,
                        help="override slot offset hours (default H24=24, H3=3, H48=48)")
    parser.add_argument("--tuning", type=Path, default=serving.DEFAULT_TUNING)
    parser.add_argument("--prior-pool", type=Path, default=serving.DEFAULT_PRIOR_POOL)
    parser.add_argument("--prior-pool-meta", type=Path, default=serving.DEFAULT_PRIOR_POOL_META)
    parser.add_argument("--require-frozen", action="store_true",
                        help="require a frozen protocol artifact even outside the live root")
    parser.add_argument("--json-out", type=Path, default=None,
                        help="also write the JSON report to this path")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m model.pretip_capture",
        description="Pre-tip capture for the prospective-2027 H24 comparison.")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_clock_args(command):
        command.add_argument(
            "--clock-mode", choices=list(CLOCK_MODES), default=None,
            help=("publication clock mode: live (default; actual wall clock for "
                  "issue and commit) or fixture (fixtures/tests only; "
                  "--now allowed and all output diagnostic/never "
                  "release-eligible)"))
        command.add_argument(
            "--fixture-clock", action="store_true",
            help=("fixture-only clock path: permits --now and marks every "
                  "record/publication diagnostic (never release-eligible)"))
        command.add_argument(
            "--now", default=None,
            help=("fixture clock only: fixed issue time (UTC); rejected on "
                  "the live path"))

    preflight = sub.add_parser(
        "preflight", help="read-only live preflight (no writes)")
    _add_common(preflight)
    preflight.add_argument("--origin", default=None,
                           help="scheduled origin slot UTC (e.g. 2026-12-30T20:00:00Z)")

    capture = sub.add_parser(
        "capture", help="publish both arms for one origin slot")
    _add_common(capture)
    capture.add_argument("--origin", required=True)
    capture.add_argument("--allow-outside-window", action="store_true",
                         help=("audited override: permit publication outside "
                               "the +/-window or at/after tipoff for exercises; "
                               "output is diagnostic and never release-eligible"))
    capture.add_argument("--allow-draft", action="store_true",
                         help=("fixture clock only: permit a draft protocol "
                               "for diagnostic exercises"))
    capture.add_argument("--consumed-cutoff", default=None,
                         help="explicit consumed source cutoff UTC (must be <= origin)")
    add_clock_args(capture)

    resume = sub.add_parser(
        "resume", help="idempotent replay / recovery of one origin slot")
    _add_common(resume)
    resume.add_argument("--origin", required=True)
    resume.add_argument("--allow-outside-window", action="store_true",
                        help=("audited override: permit a resume publication "
                              "outside the window/tipoff; diagnostic only"))
    resume.add_argument("--allow-draft", action="store_true",
                        help="fixture clock only: permit a draft protocol")
    add_clock_args(resume)
    resume.add_argument("--consumed-cutoff", default=None)
    resume.add_argument("--check-only", action="store_true",
                        help="verify only; never write")

    fixture = sub.add_parser(
        "fixture", help="write the synthetic contract-shaped capture fixture")
    fixture.add_argument("--output", type=Path, default=DEFAULT_FIXTURE_ROOT)
    fixture.add_argument("--overwrite", action="store_true")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "preflight":
            report = run_preflight(args)
            code = 0 if report.get("ok") else 1
        elif args.command == "capture":
            report = run_capture(args)
            code = 0
        elif args.command == "resume":
            report = run_resume(args)
            code = 0 if report.get("ok", True) else 1
        elif args.command == "fixture":
            report = build_capture_fixture(args.output, overwrite=args.overwrite)
            code = 0
        else:  # pragma: no cover - argparse enforces choices
            parser.error(f"unknown command: {args.command}")
            return 2
    except pc.ConflictingDuplicateError as error:
        report = {
            "ok": False,
            "error": "conflicting_duplicate",
            "message": str(error),
            "conflicts": error.conflicts,
        }
        code = 3
    except PretipCaptureError as error:
        report = {"ok": False, "error": "capture_error", "message": str(error)}
        details = getattr(error, "report", None)
        if details is not None:
            report["details"] = details
        code = 2
    except Exception as error:  # noqa: BLE001 - CLI error surface
        report = {"ok": False, "error": type(error).__name__,
                  "message": str(error)}
        code = 4
    json_out = getattr(args, "json_out", None)
    if json_out:
        try:
            _write_json_atomic(Path(json_out), report)
        except OSError:
            pass
    print(json.dumps(report, indent=2, sort_keys=True, default=str))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
