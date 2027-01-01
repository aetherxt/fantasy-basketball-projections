"""Pre-tip prospective grader for Part I.4 (H24 primary protocol).

Two strictly separated inputs:

* the **forecast store** written by the pre-tip producer (``model.pretip_capture``)
  and loaded through ``model.prospective_contract.load_forecast_package``;
* the **final-label package** built here from the database's verified finals /
  scoring evidence resolvers (``model.result_evidence`` and the
  ``final_player_coverage`` / ``final_game_coverage`` revision tables), and
  stored separately under ``data/eval/prospective-2027/grading/final-labels/``.

The grader never edits forecasts or labels.  It:

1. ingests an as-of snapshot of verified finals into one canonical label per
   ``playerGameKey`` (corrected final = new label revision, new package);
2. joins labels to canonical H24 player-games after schedule-change
   resolution (revised game identities / unverified tipoffs are excluded from
   the primary score with a reason);
3. applies the frozen H24 rule (origin-known tipoff - 24 h; common input
   origin and actual publication within 30 min; publication before final
   tipoff; latest common eligible origin in the slot; secondary lead windows
   outside primary aggregates);
4. reports coverage on the full eligible cohort (issued / fallback /
   official_zero / diagnostic / abstained / error / missing / excluded, each
   arm's absence reason, outcome states, origin counts) separately from
   matched performance;
5. scores matched pairs with the Task 2 formulas: FPTS CRPS, minutes median
   MAE, 50/80 coverage and widths, strict-threshold Brier at
   ``(10.6, 16.5, 19.95, 22.35)`` with strict ``FPTS > threshold``; paired
   week-block bootstrap (2,000 replicates, seed 20261220) and player-cluster
   sensitivity;
6. reports focal / descriptive strata, the separately frozen I.2 episode
   endpoint (``model.episode_grade``), and the predeclared gate checks;
7. writes revision-keyed grade manifests and scorecards; repeating the same
   grade for the same label revision is idempotent.

CLI::

    # 1. ingest verified finals from the DB into a separate final-label package
    python -m model.pretip_grade ingest-labels --store data/eval/prospective-2027/capture/store \\
        --universe data/eval/prospective-2027/capture/universe.jsonl \\
        --db data/player-projections.sqlite3

    # 2. grade a capture store against the latest label package
    python -m model.pretip_grade grade --store data/eval/prospective-2027/capture/store \\
        --protocol implementation/prospective-2027/protocol/protocol.json

    # 3. dry-run against the versioned grading fixture (no DB, no capture)
    python -m model.pretip_grade grade --fixture model/fixtures/prospective-2027/grading \\
        --protocol <draft protocol.json> --allow-draft

    # 4. freeze the protocol after the dry-run verification
    python -m model.pretip_grade freeze --protocol <draft protocol.json> \\
        --dry-run-manifest <dry-run grade-manifest.json> --out implementation/prospective-2027/protocol
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
import os
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import episode_grade as eg
from . import final_resolution as fr
from . import grading_evidence as ge
from . import online_cohorts as oc
from . import prospective_contract as pc
from . import prospective_eval as pe
from . import prospective_protocol as pp
from . import result_evidence as rev
from . import scoring_line

ROOT = Path(__file__).resolve().parents[1]
GRADING_ROOT = ROOT / "data" / "eval" / "prospective-2027" / "grading"
CAPTURE_ROOT_V1 = ROOT / "data" / "eval" / "prospective-2027" / "capture"
CAPTURE_ROOT_V2 = ROOT / pp.SUCCESSOR_CAPTURE_ROOT
# The default protocol artifact is the frozen successor v2 protocol, so the
# default capture paths point at the v2 store/capture root.  The v1 first pair
# remains at CAPTURE_ROOT_V1 and is graded/regraded only with explicit
# --store/--universe/--capture-manifest paths and the archived v1 protocol.
CAPTURE_ROOT = CAPTURE_ROOT_V2
DEFAULT_STORE = CAPTURE_ROOT_V2 / "store"
DEFAULT_UNIVERSE = CAPTURE_ROOT_V2 / "universe.jsonl"
DEFAULT_CAPTURE_MANIFEST = CAPTURE_ROOT_V2 / "capture-manifest.json"
DEFAULT_DB = ROOT / "data" / "player-projections.sqlite3"
DEFAULT_PROTOCOL = pp.DEFAULT_PROTOCOL_PATH / "protocol.json"
DEFAULT_FIXTURE = ROOT / "model" / "fixtures" / "prospective-2027" / "grading"
DEFAULT_BIOS_DIR = (ROOT / "data" / "eval" / "20261230" / "online-role-updates"
                    / "player-bios")

GRADE_SCHEMA_VERSION = "prospective-pretip-grade-1"
GRADE_MANIFEST_VERSION = "prospective-grade-manifest-1"
LABEL_PACKAGE_VERSION = pc.FINAL_PACKAGE_VERSION
INGEST_SOURCE = "model.pretip_grade.ingest_final_labels"

BOX_FIELDS = ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb",
              "dreb", "ast", "stl", "blk", "tov", "pf", "tf", "ff")
COVERAGE_BUCKETS = ("issued", "fallback", "official_zero", "diagnostic",
                    "abstained", "error", "missing", "excluded")
USABLE_BUCKETS = ("issued", "fallback")
COVERED_BUCKETS = ("issued", "fallback", "official_zero")
OUTCOME_GROUND = ("verified_played", "verified_dnp", "pending", "missing",
                  "unverified")
EXCLUSION_CODES = (
    "excluded_revised_game_identity", "excluded_unverified_tipoff",
    "excluded_late_issuance", "excluded_publication_outside_window",
    "excluded_non_h24_slot", "excluded_secondary_lead_window",
    "excluded_scoring_revision_mismatch", "excluded_non_primary_arm",
    "excluded_after_stop_date", "excluded_non_regular_season",
    "excluded_outside_study_start", "excluded_unknown_game",
)


# ===========================================================================
# Small helpers
# ===========================================================================


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def sha256_canonical(value) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def grader_source_sha256() -> str:
    """SHA-256 of this grader module, recorded in grade keys/manifests.

    A post-freeze grader patch changes this hash and therefore the grade key,
    so the earlier grade directory is preserved rather than overwritten.
    """
    return sha256_file(Path(__file__).resolve())


def _read_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    opener = gzip.open if path.suffix == ".gz" else open
    rows: list[dict] = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _jsonl_bytes(rows) -> bytes:
    return "".join(canonical_json(row) + "\n" for row in rows).encode("utf-8")


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _write_json_atomic(path: Path, payload) -> None:
    _write_bytes_atomic(path, (json.dumps(payload, sort_keys=True, indent=2,
                                          ensure_ascii=True) + "\n").encode())


def _utc(value) -> datetime:
    return pc.parse_utc(value)


def _iso(value) -> str:
    return pc.iso_utc(value)


def _minutes_apart(left, right) -> float:
    return pc.minutes_apart(left, right)


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _db_iso(value):
    """Normalise a DB timestamp (possibly with microseconds) to canonical UTC."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return pc.iso_utc(text)
    except Exception:  # noqa: BLE001
        return None


def _db_dt(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return pc.parse_utc(text)
    except Exception:  # noqa: BLE001
        return None


def _open_ro(db_path) -> sqlite3.Connection:
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA query_only=ON")
    return db


def _table_exists(db, name: str) -> bool:
    row = db.execute(
        "select 1 from sqlite_master where type='table' and name=?",
        (name,)).fetchone()
    return row is not None


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except Exception:  # noqa: BLE001
            return [text]
        return parsed if isinstance(parsed, list) else [parsed]
    return [value]


def _decompress_body(body):
    if body is None:
        return None
    if isinstance(body, (bytes, bytearray)):
        raw = bytes(body)
        try:
            raw = gzip.decompress(raw)
        except OSError:
            pass
        return json.loads(raw.decode("utf-8"))
    if isinstance(body, str):
        return json.loads(body)
    return dict(body)


# ===========================================================================
# Final-label ingestion from verified DB evidence
# ===========================================================================


def _hidden_revision(rows, as_of: datetime, *,
                     from_key: str = "available_from",
                     until_key: str = "available_until"):
    """Pick the revision visible at ``as_of`` from (from, until) rows."""
    for row in sorted(rows, key=lambda item: _db_dt(item.get(from_key))
                      or datetime.min.replace(tzinfo=timezone.utc),
                      reverse=True):
        start = _db_dt(row.get(from_key))
        end = _db_dt(row.get(until_key))
        if start is not None and start > as_of:
            continue
        if end is not None and end <= as_of:
            continue
        return row
    return None


def _visible_appearance(revisions, appearance, as_of: datetime):
    """Origin-known / as-of appearance row for one (game, player)."""
    if revisions:
        row = _hidden_revision(revisions, as_of, from_key="known_from",
                               until_key="known_until")
        if row is not None:
            return {
                "body": row.get("body"),
                "known_from": _db_iso(row.get("known_from"))
                or _db_iso(row.get("known_until")),
                "known_until": _db_iso(row.get("known_until")),
                "revision": True,
            }
        # No revision interval covers as_of: the current appearance row may be
        # the successor of the last closed revision interval.
    if appearance is None:
        return None
    known_from = _db_dt(appearance.get("known_from"))
    if known_from is not None and known_from > as_of:
        return None
    return {
        "body": appearance.get("body"),
        "known_from": _db_iso(appearance.get("known_from")),
        "known_until": None,
        "revision": False,
    }


def _schedule_index(db, as_of: datetime):
    """Map gameId -> {game, revisionId, knownFrom}; latest revision visible."""
    if not _table_exists(db, "schedule_revisions"):
        return {}
    rows = []
    for row in db.execute(
            "select revision_id, source, known_from, season, payload_hash, "
            "payload from schedule_revisions"):
        known = _db_dt(row["known_from"])
        if known is not None and known > as_of:
            continue
        rows.append(row)
    rows.sort(key=lambda row: _db_dt(row["known_from"])
              or datetime.min.replace(tzinfo=timezone.utc))
    index: dict[str, dict] = {}
    for row in rows:
        try:
            payload = _decompress_body(row["payload"])
        except Exception:  # noqa: BLE001 - payload not needed for grading
            continue
        games = payload.get("games") if isinstance(payload, dict) else None
        if not isinstance(games, list):
            continue
        for game in games:
            game_id = str(game.get("gameId") or "")
            if game_id:
                index[game_id] = {
                    "game": game,
                    "revisionId": row["revision_id"],
                    "knownFrom": _db_iso(row["known_from"]),
                    "payloadHash": row["payload_hash"],
                }
    return index


def _schedule_identity(game_row, schedule_entry) -> tuple[str, str, dict]:
    """Return (scheduleIdentity, tipoffStatus, detail) for one game."""
    detail: dict = {"reasons": []}
    revised = False
    payload_game = (schedule_entry or {}).get("game") or {}
    for flag in ("rescheduled", "postponed", "cancelled", "canceled"):
        if payload_game.get(flag) is True:
            revised = True
            detail["reasons"].append(f"schedule_{flag}")
    if payload_game.get("replacesGameId"):
        revised = True
        detail["reasons"].append("schedule_replaces_game")
    scheduled_tipoff = payload_game.get("scheduledTipoff")
    verified_tipoff = payload_game.get("verifiedTipoff")
    if verified_tipoff and scheduled_tipoff and _minutes_apart(
            verified_tipoff, scheduled_tipoff) > pp.TIPOFF_CHANGE_TOLERANCE_MINUTES:
        revised = True
        detail["reasons"].append("schedule_verified_tipoff_differs")
    row_tipoff = (game_row or {}).get("tipoff") if game_row else None
    if row_tipoff and scheduled_tipoff and _minutes_apart(
            row_tipoff, scheduled_tipoff) > pp.TIPOFF_CHANGE_TOLERANCE_MINUTES:
        revised = True
        detail["reasons"].append("coverage_tipoff_differs_from_schedule")
    tipoff = _db_iso(row_tipoff) or _db_iso(verified_tipoff) or _db_iso(
        scheduled_tipoff)
    final_status = str((game_row or {}).get("final_status") or "")
    coverage_status = str((game_row or {}).get("coverage_status") or "")
    if game_row is not None and int(game_row.get("verified_final") or 0) and \
            _db_iso(row_tipoff):
        tipoff_status = "final_verified"
    elif game_row is not None and (
            final_status in ("scheduled", "postponed", "rescheduled")
            or coverage_status in ("scheduled", "postponed", "rescheduled")):
        tipoff_status = "scheduled_origin_known"
    elif game_row is not None:
        tipoff_status = "unverified"
    elif tipoff:
        tipoff_status = "scheduled"
    else:
        tipoff_status = "unverified"
    return ("revised" if revised else "original"), tipoff_status, detail


def _classify_appearance(appearance_row, weights):
    """Classify one appearance body through the shared verified-result resolver."""
    body = _decompress_body(appearance_row.get("body"))
    if not isinstance(body, dict):
        return None, None
    record = dict(body)
    known_from = appearance_row.get("known_from")
    if known_from:
        record["known_from"] = known_from
    classification = rev.classify_result(
        record, scoring_weights=weights, source="appearance")
    return body, classification


def _history_appearance(revs, app, as_of: datetime):
    """Return (body, known_from) for as-of history, preferring revisions."""
    if revs:
        row = _hidden_revision(revs, as_of, from_key="known_from",
                               until_key="known_until")
        if row is not None:
            body = _decompress_body(row.get("body"))
            known = _db_iso(row.get("known_from")) or _db_iso(
                row.get("known_until"))
            return body, known
    if app is None:
        return None, None
    kf = _db_dt(app.get("known_from"))
    if kf is not None and kf > as_of:
        return None, None
    return _decompress_body(app.get("body")), _db_iso(app.get("known_from"))


def _overtime_flag(body) -> bool:
    """Best-effort origin-known overtime flag from a raw appearance body."""
    if not isinstance(body, dict):
        return False
    closing = body.get("closing")
    if isinstance(closing, dict) and closing.get("overtime") is True:
        return True
    period_counts = body.get("periodCounts")
    if isinstance(period_counts, dict):
        oreb = period_counts.get("oreb")
        if isinstance(oreb, list) and len(oreb) > 4:
            return True
    return False


def _label_for_player_game(*, game_row, player_row, appearance, schedule_entry,
                           as_of: datetime, protocol, scoring_weights,
                           target_date: str | None,
                           game_id: str | None = None,
                           player_id: str | None = None) -> dict:
    """Build one canonical final label for a (game, player) from DB evidence."""
    game_id = str(game_id or (game_row or {}).get("game")
                  or (player_row or {}).get("game") or "")
    player_id = str(player_id or (player_row or {}).get("player") or "")
    season = str((game_row or {}).get("season") or pp.SEASON)
    if not player_id:
        raise ValueError("player id required")
    if not game_id:
        raise ValueError("game id required")
    schedule_identity, tipoff_status, identity_detail = _schedule_identity(
        game_row, schedule_entry)
    verified_tipoff = None
    if game_row is not None and tipoff_status == "final_verified":
        verified_tipoff = _db_iso(game_row.get("tipoff"))
    # Pending / unverified games carry no verified final tipoff; their
    # origin-known tipoff comes from the capture case / schedule revision and
    # is recorded in provenance.tipoffStatus.
    schedule_revision = None
    if game_row is not None and game_row.get("schedule_revision_id"):
        schedule_revision = str(game_row["schedule_revision_id"])
    elif schedule_entry is not None:
        schedule_revision = schedule_entry.get("revisionId")
    if target_date is None:
        target_date = (game_row or {}).get("date") if game_row else None
        if not target_date and schedule_entry is not None:
            target_date = (schedule_entry.get("game") or {}).get("date")
    target_date = str(target_date or "1970-01-01")

    evidence: list[str] = []
    if schedule_revision:
        evidence.append(f"ev:schedule:{schedule_revision}")
    if game_row is not None:
        evidence.append(
            "ev:game-coverage:"
            f"{game_id}:{game_row.get('state_revision') or game_row.get('final_revision') or 'current'}")
    if player_row is not None:
        evidence.append(
            "ev:player-coverage:"
            f"{game_id}:{player_id}:{player_row.get('state_revision') or player_row.get('evidence_fingerprint') or 'current'}")
    if appearance is not None and appearance.get("known_from"):
        evidence.append(
            f"ev:appearance:{game_id}:{player_id}:{appearance['known_from']}")
    evidence = list(dict.fromkeys(item for item in evidence if item))

    game_final = bool(
        game_row is not None
        and int(game_row.get("verified_final") or 0)
        and str(game_row.get("final_status") or "") == "verified_final"
        and str(game_row.get("coverage_status") or "") == "complete"
        and not _as_list(game_row.get("unresolved_reasons")))
    game_state = str((game_row or {}).get("coverage_status") or "")
    game_final_status = str((game_row or {}).get("final_status") or "")

    def _known_from(*candidates):
        parsed = [(_db_dt(value), _db_iso(value)) for value in candidates
                  if value]
        parsed = [(dt, text) for dt, text in parsed if dt is not None]
        if not parsed:
            return None
        return max(parsed, key=lambda item: item[0])[1]

    outcome_state: str
    reason: str
    minutes = None
    box = None
    fpts = None
    stats_validated = False
    detail: dict = {
        "gameFinal": game_final,
        "gameCoverageStatus": game_state or None,
        "gameFinalStatus": game_final_status or None,
        "identity": identity_detail,
        "tipoffStatus": tipoff_status,
        "resolver": "model.result_evidence.classify_result",
    }
    known: str | None = None
    if game_row is None:
        outcome_state = "missing"
        reason = "missing_final"
        evidence = evidence or [f"ev:game-coverage-missing:{game_id}"]
        known = _known_from(
            (schedule_entry or {}).get("knownFrom"))
    elif not game_final:
        if game_final_status in ("scheduled", "postponed", "rescheduled") or \
                game_state in ("scheduled", "postponed", "rescheduled"):
            outcome_state = "pending"
            reason = "pending_final"
        elif game_final_status in ("unverified", "incomplete", "stale") or \
                game_state in ("incomplete", "stale", "pending"):
            outcome_state = "unverified"
            reason = f"unverified_final:{game_state or game_final_status or 'incomplete'}"
        else:
            outcome_state = "pending"
            reason = "pending_final"
        evidence = evidence or [f"ev:game-coverage-pending:{game_id}"]
        known = _known_from(
            (game_row or {}).get("final_known_from"),
            (game_row or {}).get("updated_at"),
            (game_row or {}).get("last_attempt_at"),
            (schedule_entry or {}).get("knownFrom"))
    elif player_row is None:
        outcome_state = "missing"
        reason = "missing_player_coverage"
        evidence = evidence or [f"ev:player-coverage-missing:{game_id}:{player_id}"]
        known = _known_from(
            (game_row or {}).get("final_known_from"),
            (game_row or {}).get("updated_at"))
    else:
        result_state = str(player_row.get("result_state") or "")
        if result_state == "verified_played" or (
                not result_state and appearance is not None):
            body, classification = (
                _classify_appearance(appearance, scoring_weights)
                if appearance is not None else (None, None))
            if appearance is None or classification is None:
                outcome_state = "missing"
                reason = "missing_appearance"
                evidence = evidence or [
                    f"ev:appearance-missing:{game_id}:{player_id}"]
            elif ge.is_authoritative_played(classification):
                raw_box = {field: body.get(field) for field in BOX_FIELDS
                           if field in body}
                try:
                    canonical, rescored = pc._resolve_box_line(
                        raw_box, scoring_weights,
                        context=f"final label {game_id}/{player_id}")
                except Exception as exc:  # noqa: BLE001
                    outcome_state = "unverified"
                    reason = f"box_identity_invalid:{type(exc).__name__}"
                    detail["boxError"] = str(exc)[:200]
                else:
                    scored = classification.get("scoring") or {}
                    authoritative = scored.get("authoritativeFpts")
                    computed = scored.get("computedFpts")
                    if authoritative is not None and computed is not None and \
                            abs(float(authoritative) - float(computed)) > 1e-6:
                        outcome_state = "unverified"
                        reason = "scoring_evidence_mismatch"
                    else:
                        outcome_state = "verified_played"
                        reason = pc.REASON_VERIFIED_PLAYED
                        minutes = float(
                            (classification.get("appearance") or {}).get(
                                "minutes"))
                        box = canonical
                        fpts = float(authoritative if authoritative is not None
                                     else rescored)
                        stats_validated = True
                        detail["scoringStatus"] = scored.get("status")
                        detail["authoritativeFptsSource"] = scored.get(
                            "authoritativeFptsSource")
            elif ge.is_provisional_played(classification) or str(
                    classification.get("resultState")) == "verified_played":
                outcome_state = "unverified"
                reason = "provisional_scoring_evidence"
                detail["classification"] = {
                    "resultState": classification.get("resultState"),
                    "availability": (classification.get("grade") or {}).get(
                        "availability"),
                    "scoringStatus": (classification.get("scoring") or {}).get(
                        "status"),
                }
            else:
                result = str(classification.get("resultState") or "")
                if result == "verified_dnp":
                    outcome_state = "verified_dnp"
                    reason = pc.REASON_VERIFIED_DNP
                elif result in ("missing_final",):
                    outcome_state = "pending"
                    reason = "pending_final"
                else:
                    outcome_state = "unverified"
                    reason = f"unverified:{result or 'unknown'}"
        elif result_state == "verified_dnp":
            outcome_state = "verified_dnp"
            reason = pc.REASON_VERIFIED_DNP
            detail["playerStatus"] = player_row.get("status")
        else:
            mapped = {
                "pending": ("pending", "pending_final"),
                "unknown_incomplete": ("pending", "pending_final"),
                "missing_final": ("missing", "missing_final"),
                "corrupt_contradictory": ("unverified", "corrupt_contradictory"),
                "unverified": ("unverified", "unverified_final"),
                "incomplete": ("unverified", "incomplete_final"),
            }
            outcome_state, reason = mapped.get(
                result_state, ("unverified", f"unverified:{result_state or 'unknown'}"))
        known = _known_from(
            (game_row or {}).get("final_known_from"),
            (player_row or {}).get("appearance_revision"),
            (player_row or {}).get("box_known_from"),
            (appearance or {}).get("known_from"),
            (game_row or {}).get("updated_at"),
            (schedule_entry or {}).get("knownFrom"))

    known = known or _iso(as_of)
    game_state_revision = None
    if game_row is not None:
        game_state_revision = (game_row.get("state_revision")
                               or game_row.get("final_revision"))
    player_state_revision = None
    if player_row is not None:
        player_state_revision = (player_row.get("state_revision")
                                 or player_row.get("evidence_fingerprint"))
    appearance_known = (appearance or {}).get("known_from")
    appearance_known_until = (appearance or {}).get("known_until")
    revision_basis = {
        "playerGameKey": pc.player_game_key(season, game_id, player_id),
        "outcomeState": outcome_state,
        "reason": reason,
        "targetDate": target_date,
        "minutes": minutes,
        "boxScore": box,
        "fpts": fpts,
        "verifiedTipoffUtc": verified_tipoff if (
            game_row is not None and verified_tipoff) else None,
        "scheduleRevision": schedule_revision,
        "scheduleIdentity": schedule_identity,
        "finalEvidenceIds": evidence,
        "knownFrom": known,
        "gameStateRevision": game_state_revision,
        "playerStateRevision": player_state_revision,
        "appearanceKnownFrom": appearance_known,
        "appearanceKnownUntil": appearance_known_until,
    }
    revision_id = "dbfinal-" + sha256_canonical(revision_basis)[:16]
    provenance = {
        "source": INGEST_SOURCE,
        "resolver": "model.result_evidence.classify_result (A17a) with "
                    "final_game_coverage / final_player_coverage revision "
                    "tables",
        "gameStateRevision": game_state_revision,
        "playerStateRevision": player_state_revision,
        "appearanceKnownFrom": appearance_known,
        "appearanceKnownUntil": appearance_known_until,
        "evidenceFingerprint": ((player_row or {}).get("evidence_fingerprint")),
        "finalRevision": (game_row or {}).get("final_revision"),
        "finalPayloadHash": (game_row or {}).get("final_payload_hash"),
        "tipoffStatus": tipoff_status,
        "identity": identity_detail,
        "scheduleRevision": schedule_revision,
        "statsValidated": stats_validated,
        "detail": detail,
    }
    label = pc.build_final_label(
        season=season,
        gameId=game_id,
        playerId=player_id,
        targetDate=target_date,
        outcomeState=outcome_state,
        reason=reason,
        revisionId=revision_id,
        verifiedTipoffUtc=verified_tipoff if verified_tipoff else None,
        scheduleRevision=schedule_revision,
        scheduleIdentity=schedule_identity,
        finalEvidenceIds=evidence,
        minutes=minutes,
        boxScore=box,
        fpts=fpts,
        knownFrom=known,
        provenance=provenance,
    )
    return label


def _chunks(items, size=250):
    items = list(items)
    for index in range(0, len(items), size):
        yield items[index:index + size]


def _select_db_evidence(db, game_ids, as_of: datetime):
    """Load as-of game, player-coverage and appearance evidence for games."""
    schedule = _schedule_index(db, as_of)
    have_game_rev = _table_exists(db, "final_game_coverage_revisions")
    have_player_rev = _table_exists(db, "final_player_coverage_revisions")
    have_app_rev = _table_exists(db, "appearance_revisions")
    games: dict[str, dict] = {}
    player_rows: dict[tuple[str, str], dict] = {}
    appearances: dict[tuple[str, str], dict] = {}
    app_revisions: dict[tuple[str, str], list[dict]] = defaultdict(list)
    game_ids = [str(game) for game in sorted(set(game_ids))]
    for chunk in _chunks(game_ids):
        marks = ",".join("?" for _ in chunk)
        game_revision_rows: dict[str, list[dict]] = defaultdict(list)
        if have_game_rev:
            for row in db.execute(
                    f"select * from final_game_coverage_revisions where game "
                    f"in ({marks})", chunk):
                game_revision_rows[row["game"]].append(dict(row))
        current_games = {}
        for row in db.execute(
                f"select * from final_game_coverage where game in ({marks})",
                chunk):
            current_games[row["game"]] = dict(row)
        player_revision_rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
        if have_player_rev:
            for row in db.execute(
                    f"select * from final_player_coverage_revisions where game "
                    f"in ({marks})", chunk):
                player_revision_rows[(row["game"], row["player"])].append(
                    dict(row))
        current_players: dict[tuple[str, str], dict] = {}
        for row in db.execute(
                f"select * from final_player_coverage where game in ({marks})",
                chunk):
            current_players[(row["game"], row["player"])] = dict(row)
        current_apps: dict[tuple[str, str], dict] = {}
        for row in db.execute(
                f"select * from appearances where game in ({marks})", chunk):
            current_apps[(row["game"], row["player"])] = dict(row)
        if have_app_rev:
            for row in db.execute(
                    f"select * from appearance_revisions where game in ({marks})",
                    chunk):
                app_revisions[(row["game"], row["player"])].append(dict(row))
        for game_id in chunk:
            rev_rows = game_revision_rows.get(game_id) or []
            row = _hidden_revision(rev_rows, as_of) if rev_rows else None
            if row is None and not rev_rows:
                current = current_games.get(game_id)
                # Current-row fallback only when the game has no revision
                # history at all (legacy snapshots); an empty as-of window
                # means the game state was not observable yet.
                row = current
            games[game_id] = {"row": row, "revised": bool(rev_rows)}
            keys = {key for key in current_players if key[0] == game_id}
            keys |= {key for key in player_revision_rows if key[0] == game_id}
            for key in keys:
                prev_rows = player_revision_rows.get(key) or []
                prow = _hidden_revision(prev_rows, as_of) if prev_rows else None
                if prow is None and not prev_rows:
                    prow = current_players.get(key)
                if prow is not None:
                    player_rows[key] = prow
            app_keys = {key for key in current_apps if key[0] == game_id}
            app_keys |= {key for key in app_revisions if key[0] == game_id}
            for key in app_keys:
                app = _visible_appearance(
                    app_revisions.get(key) or [], current_apps.get(key), as_of)
                if app is not None:
                    appearances[key] = app
    return {
        "schedule": schedule,
        "games": games,
        "player_rows": player_rows,
        "appearances": appearances,
    }


def _collect_game_ids(db, cases, followup: bool, as_of: datetime):
    """Game ids needed for labels: captured games + case-player follow-up games."""
    case_games = {str(case["gameId"]) for case in cases}
    case_players = {str(case["playerId"]) for case in cases}
    game_ids = set(case_games)
    if not followup or not case_players:
        return sorted(game_ids), set(case_players)
    as_of_date = as_of.date().isoformat()
    players = sorted(case_players)
    follow_games: set[str] = set()
    for chunk in _chunks(players, 200):
        marks = ",".join("?" for _ in chunk)
        try:
            rows = db.execute(
                f"select distinct game from final_player_coverage where player "
                f"in ({marks})", chunk).fetchall()
        except sqlite3.Error:
            rows = []
        for row in rows:
            follow_games.add(str(row[0]))
    follow_games -= case_games
    if follow_games:
        season_games: dict[str, str] = {}
        for chunk in _chunks(sorted(follow_games), 200):
            marks = ",".join("?" for _ in chunk)
            for row in db.execute(
                    f"select game, date, season from final_game_coverage where "
                    f"game in ({marks})", chunk):
                season_games[str(row["game"])] = (
                    str(row["date"]), str(row["season"]))
        for game_id in sorted(follow_games):
            info = season_games.get(game_id)
            if info is None:
                continue
            day, season = info
            if season == pp.SEASON and day <= as_of_date:
                game_ids.add(game_id)
    return sorted(game_ids), case_players


def ingest_final_labels(db_path, *, cases, label_package_dir=None,
                        grading_root=None, as_of=None, protocol=None,
                        followup=True, followup_players=None) -> dict:
    """Ingest verified DB finals into a separate canonical final-label package.

    ``cases`` is the list of canonical cases (from the capture universe and
    store records).  Labels are produced for every case player-game (missing
    rows become ``pending``/``missing`` labels) plus, when ``followup`` is
    true, the case players' other 2027 regular-season games so the episode
    endpoint can label post-trigger persistence.  Labels are keyed by
    canonical ``playerGameKey``: one label per identity per package snapshot.
    """
    as_of_dt = _utc(as_of or pc.utc_now())
    protocol = protocol or {}
    as_of_text = _iso(as_of_dt)
    db_path = Path(db_path)
    db = _open_ro(db_path)
    try:
        game_ids, case_players = _collect_game_ids(
            db, cases, followup, as_of_dt)
        evidence = _select_db_evidence(db, game_ids, as_of_dt)
        schedule = evidence["schedule"]
        games = evidence["games"]
        player_rows = evidence["player_rows"]
        appearances = evidence["appearances"]
        cases_by_pg: dict[str, dict] = {}
        target_dates: dict[str, str] = {}
        for case in cases:
            pg = pc.player_game_key(case["season"], case["gameId"],
                                    case["playerId"])
            cases_by_pg.setdefault(pg, case)
            if case.get("targetDate"):
                target_dates.setdefault(pg, str(case["targetDate"]))
        # Follow-up player-games from the loaded evidence.
        followup_players = set(followup_players or ())
        if followup:
            followup_players |= case_players
        pg_pairs: set[tuple[str, str]] = {
            (str(case["gameId"]), str(case["playerId"])) for case in cases}
        if followup_players:
            for (game_id, player_id) in player_rows:
                if player_id not in followup_players:
                    continue
                row = (games.get(game_id) or {}).get("row")
                if row is None:
                    continue
                if str(row.get("season")) != pp.SEASON:
                    continue
                if str(row.get("date") or "") > as_of_dt.date().isoformat():
                    continue
                pg_pairs.add((game_id, player_id))
        labels: list[dict] = []
        for game_id, player_id in sorted(pg_pairs):
            game_entry = games.get(game_id) or {}
            game_row = game_entry.get("row")
            label = _label_for_player_game(
                game_row=game_row,
                game_id=game_id,
                player_id=player_id,
                player_row=player_rows.get((game_id, player_id)),
                appearance=appearances.get((game_id, player_id)),
                schedule_entry=schedule.get(game_id),
                as_of=as_of_dt,
                protocol=protocol,
                scoring_weights=pc.PRIMARY_WEIGHTS,
                target_date=target_dates.get(
                    pc.player_game_key(pp.SEASON, game_id, player_id)),
            )
            labels.append(label)
    finally:
        db.close()
    labels.sort(key=lambda item: item["playerGameKey"])
    labels_sha = hashlib.sha256(_jsonl_bytes(labels)).hexdigest()
    revision_ids = sorted({label["revisionId"] for label in labels})
    key_basis = {
        "labelRevisionIds": revision_ids,
        "labels": [[label["playerGameKey"], label["revisionId"],
                    label["contentSha256"]] for label in labels],
    }
    label_revision_key = "lbl-" + sha256_canonical(key_basis)[:16]
    evidence_index: list[dict] = []
    seen_evidence: set[tuple[str, str]] = set()
    for label in labels:
        for evidence_id in label["finalEvidenceIds"]:
            pair = (evidence_id, label["playerGameKey"])
            if pair in seen_evidence:
                continue
            seen_evidence.add(pair)
            evidence_index.append({"evidenceId": evidence_id,
                                   "playerGameKey": label["playerGameKey"]})
    source_hashes = {
        "model/pretip_grade.py": sha256_file(Path(__file__)),
        "model/prospective_contract.py": sha256_file(
            ROOT / "model/prospective_contract.py"),
        "model/prospective_protocol.py": sha256_file(
            ROOT / "model/prospective_protocol.py"),
        "model/result_evidence.py": sha256_file(
            ROOT / "model/result_evidence.py"),
        "model/scoring_line.py": sha256_file(
            ROOT / "model/scoring_line.py"),
        "data/player-projections.sqlite3": sha256_file(db_path),
    }
    manifest = {
        "packageVersion": LABEL_PACKAGE_VERSION,
        "contractVersion": pc.CONTRACT_VERSION,
        "generatedAtUtc": as_of_text,
        "protocol": {
            "id": protocol.get("protocol", {}).get("id", pp.PROTOCOL_ID)
            if protocol else pp.PROTOCOL_ID,
            "version": protocol.get("protocol", {}).get("version", pp.PROTOCOL_VERSION)
            if protocol else pp.PROTOCOL_VERSION,
            "part": pp.PROTOCOL_PART,
            "status": protocol.get("protocol", {}).get("status", "draft")
            if protocol else "draft",
            "frozenAtUtc": protocol.get("protocol", {}).get("frozenAtUtc")
            if protocol else None,
            "rulesSha256": protocol.get("rulesSha256"),
        },
        "scoring": pc.scoring_block(),
        "sourceHashes": source_hashes,
        "finalEvidence": evidence_index,
        "labelRevisionIds": revision_ids,
        "labelsSha256": labels_sha,
        "labelRevisionKey": label_revision_key,
        "labelCount": len(labels),
        "dbAsOfUtc": as_of_text,
        "followupGames": bool(followup),
        "labelsFile": "final-labels.jsonl",
    }
    if protocol and protocol.get("protocol", {}).get("status") == "frozen" and \
            protocol.get("protocol", {}).get("frozenAtUtc"):
        manifest["protocol"]["frozenAtUtc"] = protocol["protocol"]["frozenAtUtc"]
    errors = pc.validate_final_package(manifest, labels)
    if errors:
        raise ValueError("final label package failed validation: "
                         + "; ".join(errors))
    if grading_root is not None:
        base = Path(grading_root) / "final-labels"
    elif label_package_dir is not None:
        base = Path(label_package_dir).parent
    else:
        base = GRADING_ROOT / "final-labels"
    package_dir = Path(label_package_dir) if label_package_dir is not None \
        else base / label_revision_key
    manifest["packageDir"] = str(package_dir)
    replayed = False
    manifest_path = package_dir / "final-manifest.json"
    labels_path = package_dir / "final-labels.jsonl"
    existing = None
    if manifest_path.exists() and labels_path.exists():
        try:
            existing_manifest = _read_json(manifest_path)
            existing_labels_sha = sha256_file(labels_path)
        except Exception:  # noqa: BLE001
            existing_manifest, existing_labels_sha = None, None
        if (existing_manifest is not None
                and existing_manifest.get("labelsSha256") == labels_sha
                and existing_labels_sha == labels_sha
                and sorted(existing_manifest.get("labelRevisionIds") or [])
                == revision_ids):
            existing = existing_manifest
            replayed = True
    package_dir.mkdir(parents=True, exist_ok=True)
    if not replayed:
        _write_bytes_atomic(labels_path, _jsonl_bytes(labels))
        _write_json_atomic(manifest_path, manifest)
    else:
        manifest = existing
    manifest_sha = sha256_file(manifest_path)
    pointer = {
        "labelRevisionKey": label_revision_key,
        "labelRevisionIds": revision_ids,
        "labelsSha256": labels_sha,
        "finalManifestSha256": manifest_sha,
        "packageDir": str(package_dir),
        "generatedAtUtc": manifest.get("generatedAtUtc"),
        "labelCount": len(labels),
    }
    _write_json_atomic(base / "current.json", pointer)
    return {
        "labelRevisionKey": label_revision_key,
        "labelRevisionIds": revision_ids,
        "labelsSha256": labels_sha,
        "finalManifestSha256": manifest_sha,
        "packageDir": str(package_dir),
        "labelCount": len(labels),
        "outcomeStates": dict(sorted(Counter(
            label["outcomeState"] for label in labels).items())),
        "replayed": replayed,
        "dbAsOfUtc": manifest.get("dbAsOfUtc", as_of_text),
    }


def load_final_package(directory) -> dict:
    """Load and validate a final-label package directory."""
    directory = Path(directory)
    manifest_path = directory / "final-manifest.json"
    labels_path = directory / "final-labels.jsonl"
    if not manifest_path.exists() or not labels_path.exists():
        raise FileNotFoundError(
            f"final label package incomplete: {directory}")
    manifest = _read_json(manifest_path)
    labels = _read_jsonl(labels_path)
    errors = pc.validate_final_package(manifest, labels)
    if errors:
        raise ValueError("invalid final label package: " + "; ".join(errors))
    labels_sha = sha256_file(labels_path)
    if manifest.get("labelsSha256") != labels_sha:
        raise ValueError(
            "final manifest labelsSha256 does not match final-labels.jsonl")
    revision_ids = sorted({label["revisionId"] for label in labels})
    if sorted(manifest.get("labelRevisionIds") or []) != revision_ids:
        raise ValueError(
            "final manifest labelRevisionIds do not match label rows")
    evidence_ids = {item["evidenceId"] for item in
                    manifest.get("finalEvidence") or []}
    for label in labels:
        for evidence_id in label["finalEvidenceIds"]:
            if evidence_id not in evidence_ids:
                raise ValueError(
                    f"label evidence {evidence_id!r} missing from "
                    "finalEvidence")
    by_pg = {label["playerGameKey"]: label for label in labels}
    label_revision_key = "lbl-" + sha256_canonical({
        "labelRevisionIds": revision_ids,
        "labels": [[label["playerGameKey"], label["revisionId"],
                    label["contentSha256"]] for label in labels],
    })[:16]
    return {
        "directory": str(directory),
        "manifest": manifest,
        "manifestSha256": sha256_file(manifest_path),
        "labels": labels,
        "labelsByPlayerGame": by_pg,
        "labelsSha256": labels_sha,
        "labelRevisionKey": label_revision_key,
        "labelRevisionIds": revision_ids,
        "labelCount": len(labels),
    }


def current_label_package(grading_root=None) -> Path:
    root = Path(grading_root or GRADING_ROOT)
    pointer = _read_json(root / "final-labels" / "current.json")
    return Path(pointer["packageDir"])


# ===========================================================================
# Capture / universe loading and leakage checks
# ===========================================================================


def _normalise_case(case) -> dict:
    return {
        "caseKey": case["caseKey"],
        "season": str(case["season"]),
        "gameId": str(case["gameId"]),
        "playerId": str(case["playerId"]),
        "league": str(case["league"]),
        "scoringRevision": str(case["scoringRevision"]),
        "slotName": str(case["slotName"]),
        "originSlot": str(case["originSlot"]),
        "scheduledOriginUtc": str(case["scheduledOriginUtc"]),
        "scheduledTipoffUtc": (str(case["scheduledTipoffUtc"])
                               if case.get("scheduledTipoffUtc") else None),
        "targetDate": (str(case["targetDate"])
                       if case.get("targetDate") else None),
        "playerGameKey": pc.player_game_key(case["season"], case["gameId"],
                                            case["playerId"]),
        "caseValid": True,
    }


def _universe_row_to_case(row: dict) -> dict:
    payload = {
        "season": str(row["season"]),
        "gameId": str(row["gameId"]),
        "playerId": str(row["playerId"]),
        "league": str(row.get("league") or pc.PRIMARY_LEAGUE),
        "scoringRevision": str(row.get("scoringRevision")
                               or pc.SCORING_REVISION),
        "slotName": str(row.get("slotName") or pp.SLOT_NAME),
        "scheduledOriginUtc": str(row["scheduledOriginUtc"]),
        "scheduledTipoffUtc": (str(row["scheduledTipoffUtc"])
                               if row.get("scheduledTipoffUtc") else None),
        "targetDate": (str(row["targetDate"])
                       if row.get("targetDate") else None),
    }
    case = pc.build_case(**payload)
    errors = pc.validate_case(case)
    if errors:
        raise ValueError(f"invalid universe row: {errors}")
    return case


def load_capture_inputs(store_dir=None, *, universe_path=None,
                        capture_manifest_path=None, package=None,
                        cases_override=None, universe_override=None) -> dict:
    """Load the immutable capture store, universe export and slot manifest."""
    store = package if package is not None else pc.load_forecast_package(
        store_dir)
    records = list(store["records"])
    manifest = store["manifest"]
    append_log: list[dict] = []
    store_dir_value = store.get("storeDir")
    if store_dir_value:
        append_log_path = Path(store_dir_value) / "append-log.jsonl"
        if append_log_path.exists():
            try:
                append_log = _read_jsonl(append_log_path)
            except (OSError, json.JSONDecodeError):
                append_log = []
    warnings: list[str] = []
    universe_info = {"source": None, "sha256": None, "rowCount": 0}
    universe_rows: list[dict] = []
    universe_cases: list[dict] = []
    if universe_override is not None:
        universe_rows = [dict(row) for row in universe_override]
        for row in universe_override:
            universe_cases.append(
                pc.build_case(**{k: row[k] for k in (
                    "season", "gameId", "playerId", "league",
                    "scoringRevision", "slotName", "scheduledOriginUtc",
                    "scheduledTipoffUtc", "targetDate") if k in row
                    and row[k] is not None}))
        universe_info = {"source": "override", "sha256": sha256_canonical(
            universe_override), "rowCount": len(universe_cases)}
    elif universe_path is not None and Path(universe_path).exists():
        raw = _read_jsonl(universe_path)
        universe_rows = raw
        for row in raw:
            universe_cases.append(_universe_row_to_case(row))
        universe_info = {
            "source": str(universe_path),
            "sha256": sha256_file(universe_path),
            "rowCount": len(universe_cases),
            "rowsSha256": sha256_canonical(raw),
        }
    cases_by_key: dict[str, dict] = {}
    for case in universe_cases:
        cases_by_key.setdefault(case["caseKey"], _normalise_case(case))
    record_cases: dict[str, dict] = {}
    for record in records:
        case = record.get("case")
        if not isinstance(case, dict):
            raise ValueError("forecast record missing canonical case")
        key = case.get("caseKey")
        if key not in record_cases:
            record_cases[key] = _normalise_case(case)
    not_in_universe = sorted(set(record_cases) - set(cases_by_key))
    if universe_cases:
        if not_in_universe:
            warnings.append(
                f"{len(not_in_universe)} record case keys are absent from the "
                "universe export")
            for key in not_in_universe:
                cases_by_key[key] = record_cases[key]
    else:
        cases_by_key.update(record_cases)
        universe_info["source"] = universe_info["source"] or "record-cases"
    if cases_override is not None:
        cases_by_key = {}
        for case in cases_override:
            key = case["caseKey"]
            cases_by_key[key] = _normalise_case(case)
    cases = sorted(cases_by_key.values(),
                   key=lambda item: (item["scheduledOriginUtc"],
                                     item["gameId"], item["playerId"]))
    capture_manifest = None
    capture_manifest_sha = None
    if capture_manifest_path is not None and Path(capture_manifest_path).exists():
        capture_manifest = _read_json(capture_manifest_path)
        capture_manifest_sha = sha256_file(capture_manifest_path)
        declared = capture_manifest.get("universe") or {}
        if declared.get("sha256") and universe_info.get("sha256") and \
                declared["sha256"] != universe_info["sha256"]:
            warnings.append(
                "capture manifest universe sha256 differs from the loaded "
                "universe export")
    return {
        "store": store,
        "records": records,
        "manifest": manifest,
        "appendLog": append_log,
        "manifestSha256": store["manifestSha256"],
        "recordsSha256": store["recordsSha256"],
        "cases": cases,
        "casesByKey": cases_by_key,
        "universe": {**universe_info,
                     "rows": universe_rows,
                     "cases": universe_cases,
                     "notInUniverse": not_in_universe,
                     "caseCount": len(cases)},
        "captureManifest": capture_manifest,
        "captureManifestSha256": capture_manifest_sha,
        "warnings": warnings,
    }


_FORBIDDEN_RECORD_KEYS = (
    "finalEvidenceIds", "outcomeState", "actualFpts", "actualMinutes",
    "finalRevision", "labelRevisionId", "boxScore",
)


def check_no_label_leakage(records, labels) -> dict:
    """Verify final evidence never appears in forecast records.

    Forecasts are origin-known inputs; the grader rejects a store that embeds
    final-label evidence ids, label revision ids or outcome fields anywhere in
    a record (top level or nested under provenance/case/fallback/extra), and
    scans the whole record for embedded final evidence tokens.  Schedule
    evidence ids (``ev:schedule:*``) are origin-known and remain allowed.  (A
    forecast's own simulated ``boxLines`` are forecast draws, not labels.)
    """
    tokens: dict[str, str] = {}
    for label in labels:
        revision = label.get("revisionId")
        if revision:
            tokens[str(revision)] = (
                f"label revisionId of {label['playerGameKey']}")
        for value in label.get("finalEvidenceIds") or []:
            if value and not str(value).startswith("ev:schedule:"):
                tokens[str(value)] = (
                    f"final evidence id of {label['playerGameKey']}")

    def _walk(value, path: str):
        if isinstance(value, dict):
            for key, item in value.items():
                child = f"{path}.{key}" if path else str(key)
                if key in _FORBIDDEN_RECORD_KEYS:
                    yield ("field", child, str(key))
                yield from _walk(item, child)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                yield from _walk(item, f"{path}[{index}]")
        elif isinstance(value, str):
            yield ("string", path, value)

    findings: list[dict] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        where = f"record[{index}] {record.get('arm')}/{record.get('recordType')}"
        string_paths: list[tuple[str, str]] = []
        for kind, path, value in _walk(record, ""):
            if kind == "field":
                findings.append({
                    "where": where, "field": path, "key": value,
                    "issue": "forbidden final/label field in forecast "
                             "record"})
            else:
                string_paths.append((path, value))
        blob = canonical_json(record)
        for token, description in tokens.items():
            matched_paths = [
                path for path, value in string_paths if token in value]
            if not matched_paths and len(token) >= 8 and token in blob:
                # Long tokens (db final revision ids / final evidence ids) are
                # matched anywhere in the record, including embedded text.
                matched_paths = ["<embedded>"]
            for path in matched_paths:
                findings.append({
                    "where": where, "token": token, "path": path,
                    "issue": f"forecast record embeds {description}"})
    return {"checked": True, "findings": findings,
            "tokensChecked": len(tokens)}


def check_protocol_consistency(protocol, capture_inputs, *,
                               protocol_sha256=None,
                               protocol_path=None) -> dict:
    """Cross-check store manifest, capture manifest and protocol identity."""
    issues: list[str] = []
    header = (protocol or {}).get("protocol") or {}
    status = header.get("status")
    store_protocol = (capture_inputs.get("manifest") or {}).get("protocol") or {}
    expected_sha = protocol_sha256
    if expected_sha is None and protocol_path is not None and \
            Path(protocol_path).exists():
        expected_sha = sha256_file(protocol_path)
    if expected_sha is None and status == "frozen":
        # A frozen protocol loaded as a document is written as canonical file
        # bytes; derive its content identity when the caller did not pass the
        # on-disk hash so a helper call cannot silently skip the check.
        try:
            expected_sha = hashlib.sha256(
                pp.protocol_file_bytes(protocol)).hexdigest()
        except Exception:  # noqa: BLE001 - malformed document
            expected_sha = None
    if status == "frozen":
        if not header.get("id") or not header.get("version") or \
                not header.get("frozenAtUtc"):
            issues.append(
                "frozen protocol header is missing id/version/frozenAtUtc")
        if not isinstance(protocol.get("rulesSha256"), str) or \
                not protocol["rulesSha256"]:
            issues.append("frozen protocol rulesSha256 is missing")
        if not expected_sha:
            issues.append(
                "frozen protocol file sha256 is unavailable for comparison")
        if store_protocol.get("id") != header.get("id"):
            issues.append("store manifest protocol id mismatch")
        if store_protocol.get("version") != header.get("version"):
            issues.append("store manifest protocol version mismatch")
        if store_protocol.get("status") != "frozen":
            issues.append("store manifest protocol status is not frozen")
        if store_protocol.get("frozenAtUtc") != header.get("frozenAtUtc"):
            issues.append("store manifest protocol frozenAtUtc mismatch")
        if store_protocol.get("rulesSha256") != protocol.get("rulesSha256"):
            issues.append("store manifest protocol rulesSha256 mismatch")
        declared_sha = store_protocol.get("sha256")
        if not declared_sha:
            issues.append(
                "store manifest protocol sha256 is missing")
        elif expected_sha and declared_sha != expected_sha:
            issues.append(
                "store manifest protocol sha256 does not match the frozen "
                "protocol file")
        capture = capture_inputs.get("captureManifest") or {}
        if not capture:
            issues.append("capture manifest is missing")
        declared_capture = capture.get("protocol") or {}
        if capture:
            for field, label in (
                    ("id", "id"), ("version", "version"),
                    ("status", "status"), ("frozenAtUtc", "frozenAtUtc")):
                if declared_capture.get(field) != header.get(field):
                    issues.append(
                        f"capture manifest protocol {label} mismatch")
            if declared_capture.get("rulesSha256") != \
                    protocol.get("rulesSha256"):
                issues.append(
                    "capture manifest protocol rulesSha256 mismatch")
        capture_sha = declared_capture.get("sha256")
        if capture and not capture_sha:
            issues.append("capture manifest protocol sha256 is missing")
        elif expected_sha and capture_sha and capture_sha != expected_sha:
            issues.append(
                "capture manifest protocol sha256 does not match the frozen "
                "protocol file")
        if capture and declared_capture.get("status") != "frozen":
            issues.append("capture manifest protocol status is not frozen")
        if capture and capture.get("protocolSha256") and expected_sha and \
                capture.get("protocolSha256") != expected_sha:
            issues.append(
                "capture manifest protocolSha256 does not match the frozen "
                "protocol file")
        scoring = (capture_inputs.get("manifest") or {}).get("scoring") or {}
        if scoring.get("scoringRevision") != pc.SCORING_REVISION:
            issues.append("store manifest scoring revision mismatch")
        if scoring.get("league") != pc.PRIMARY_LEAGUE:
            issues.append("store manifest league mismatch")
        manifest_sha = (capture_inputs.get("manifestSha256"))
        capture_store_sha = (capture_inputs.get("captureManifest") or {}).get(
            "storeManifestSha256")
        if not capture_store_sha:
            issues.append(
                "capture manifest storeManifestSha256 is missing")
        elif manifest_sha and capture_store_sha != manifest_sha:
            issues.append(
                "capture manifest storeManifestSha256 does not match the "
                "store manifest")
        if capture and capture.get("scoringRevision") != pc.SCORING_REVISION:
            issues.append(
                "capture manifest scoringRevision does not match the frozen "
                "scoring revision")
    else:
        if capture_inputs.get("captureManifest") and \
                (capture_inputs.get("captureManifest") or {}).get(
                    "protocol", {}).get("status") == "frozen":
            issues.append(
                "capture manifest claims a frozen protocol but grading used "
                "a draft protocol")
        if store_protocol.get("status") == "frozen":
            issues.append(
                "store manifest claims a frozen protocol but grading used a "
                "draft protocol")
    return {
        "protocolStatus": status,
        "protocolId": header.get("id"),
        "protocolVersion": header.get("version"),
        "protocolSha256": expected_sha,
        "protocolRulesSha256": (protocol or {}).get("rulesSha256"),
        "expectedProtocolSha256": expected_sha,
        "storeProtocol": {
            "id": store_protocol.get("id"),
            "version": store_protocol.get("version"),
            "status": store_protocol.get("status"),
            "frozenAtUtc": store_protocol.get("frozenAtUtc"),
            "sha256": store_protocol.get("sha256"),
        },
        "issues": issues,
        "consistent": not issues,
    }


# ===========================================================================
# Release provenance, timing and fit-cutoff eligibility
# ===========================================================================


_COMMIT_EVIDENCE_KEYS = (
    "actualCommitUtc", "commitUtc", "committedAtUtc",
    "publicationCommitUtc", "actualCommitTimeUtc", "commitTimeUtc",
    "actualWriteUtc", "writeUtc", "writeCompletedAtUtc",
)

# Clock-mode hints that mark diagnostic timing evidence (Fix 1 fixture/forged
# clocks, audited overrides, tests/mocks).  Absent or unrecognised live labels
# (for example "live", "wall_clock", "real") remain allowed; a mode carrying
# any of these hints is never release evidence.
_NON_LIVE_CLOCK_HINTS = (
    "fixture", "forged", "override", "audited", "test", "mock", "fake",
    "simulat", "diagnostic", "manual", "synthetic",
)


def _clock_mode_is_live(mode) -> bool:
    text = str(mode or "").strip().lower()
    if not text:
        return True
    return not any(hint in text for hint in _NON_LIVE_CLOCK_HINTS)


def _commit_time_from_containers(*containers) -> tuple[str | None, str | None]:
    """Return (canonical commit UTC, evidence path) from evidence containers."""
    for name, container in containers:
        if not isinstance(container, dict):
            continue
        for key in _COMMIT_EVIDENCE_KEYS:
            value = container.get(key)
            if value:
                try:
                    return pc.iso_utc(value), f"{name}.{key}"
                except Exception:  # noqa: BLE001 - invalid evidence is reported
                    return None, f"{name}.{key}:invalid"
    return None, None


def _record_commit_evidence(record, slot_entry=None):
    """Extract the distinct publication commit time for one forecast record.

    Fix 1 records the real commit time separately from ``actualIssueUtc``.
    For compatibility with older or staged evidence, the capture-manifest
    slot's explicit commit/published time is accepted as a fallback; it is
    never inferred from the issue time itself.
    """
    provenance = record.get("provenance") or {}
    consumed = provenance.get("consumedEvidence")
    publication = consumed.get("publication") if isinstance(
        consumed, dict) else None
    iso, source = _commit_time_from_containers(
        ("record", record),
        ("record.publication", record.get("publication")),
        ("record.timing", record.get("timing")),
        ("record.publicationEvidence", record.get("publicationEvidence")),
        ("record.provenance.publication", provenance.get("publication")),
        ("record.provenance.timing", provenance.get("timing")),
        ("record.provenance.consumedEvidence.publication", publication),
    )
    if iso is not None or source is not None:
        return iso, source
    if slot_entry:
        manifest_publication = slot_entry.get("publication")
        iso, source = _commit_time_from_containers(
            ("captureManifest.slot", slot_entry),
            ("captureManifest.slot.publication", manifest_publication),
        )
        if iso is not None or source is not None:
            return iso, source
        for key in ("publishedAtUtc", "committedAtUtc"):
            value = slot_entry.get(key)
            if value:
                try:
                    return pc.iso_utc(value), f"captureManifest.slot.{key}"
                except Exception:  # noqa: BLE001
                    return None, f"captureManifest.slot.{key}:invalid"
        if isinstance(manifest_publication, dict) and \
                manifest_publication.get("wallClockUtc"):
            try:
                return (pc.iso_utc(manifest_publication["wallClockUtc"]),
                        "captureManifest.slot.publication.wallClockUtc")
            except Exception:  # noqa: BLE001
                return None, "captureManifest.slot.publication.wallClockUtc:invalid"
    return None, None


def _fit_cutoff_policy(protocol) -> dict:
    """Normalise the protocol's declared fit-cutoff policy.

    The v1 protocol declares the rule in prose (``arms.definitions.*.fitArtifactNote``
    and the store ``cutoffPolicy``): the effective fit cutoff must be strictly
    before the first eligible origin.  A successor protocol may declare a
    structured fixed cutoff or rolling rule under ``fitCutoffPolicy`` (top
    level, ``eligibility``, ``h24`` or ``gates``).  Supported structured forms::

        {"mode": "fixed", "cutoffUtc": "2026-12-30T00:00:00Z"}
        {"mode": "rolling", "floorUtc": "2026-12-30T00:00:00Z"}

    A fixed policy requires each record's ``fitCutoffUtc <= cutoffUtc``.  A
    rolling policy requires each record's cutoff to be strictly before its
    own scheduled origin (and not before a declared floor).  Unknown
    structured modes fall back to the strict v1 rule.
    """
    containers = []
    for container in (
            protocol, protocol.get("eligibility"), protocol.get("h24"),
            protocol.get("gates"), protocol.get("cutoffPolicy")):
        if isinstance(container, dict):
            containers.append(container)
    candidate = None
    for container in containers:
        for key in ("fitCutoffPolicy", "fitCutoffRule", "fitPolicy"):
            value = container.get(key)
            if isinstance(value, dict):
                candidate = value
                break
            if isinstance(value, str) and value.strip():
                candidate = {"rule": value}
                break
        if candidate is not None:
            break
    if candidate is None:
        cutoff_policy = protocol.get("cutoffPolicy")
        if isinstance(cutoff_policy, dict) and isinstance(
                cutoff_policy.get("fitCutoff"), dict):
            candidate = cutoff_policy["fitCutoff"]
    if candidate is None:
        for container in containers:
            for key in ("fitCutoffUtc", "fixedFitCutoffUtc",
                        "baselineFitCutoffUtc", "fitCutoff"):
                value = container.get(key)
                if isinstance(value, dict):
                    candidate = value
                    break
                if isinstance(value, str) and len(value) >= 10 and \
                        value[4] == "-" and value[7] == "-":
                    candidate = {"mode": "fixed", "cutoffUtc": value}
                    break
            if candidate is not None:
                break
    first_origin = (protocol.get("firstEligibleSlotUtc")
                    or (protocol.get("eligibility") or {}).get(
                        "firstEligibleSlotUtc")
                    or pp.FIRST_ELIGIBLE_SLOT_UTC)
    default_first = pc.iso_utc(first_origin)
    if candidate is None:
        # v1 declarations are prose under arms.definitions[*].fitArtifactNote
        # and store cutoffPolicy; enforce the stated strict-before-first-origin
        # rule directly rather than treating it as unconstrained prose.
        return {
            "mode": "strict_before_first_origin",
            "firstOriginUtc": default_first,
            "source": "protocol.firstEligibleSlotUtc (v1 fit-before-first-origin rule)",
            "description": "effective fit cutoff strictly before the first "
                           "eligible origin",
        }
    mode_text = " ".join(str(candidate.get(key) or "") for key in (
        "mode", "type", "rule", "description")).lower()
    if "rolling" in mode_text:
        out = {
            "mode": "rolling",
            "source": "protocol fit-cutoff policy",
            "description": (candidate.get("rule")
                            or candidate.get("description")),
        }
        floor = (candidate.get("floorUtc")
                 or candidate.get("minimumCutoffUtc")
                 or candidate.get("notBeforeUtc"))
        if floor:
            try:
                out["floorUtc"] = pc.iso_utc(floor)
            except Exception:  # noqa: BLE001
                out["floorUtc"] = str(floor)
                out["invalid"] = True
        per_arm = (candidate.get("perArmFloorUtc")
                   or candidate.get("perArmFloorsUtc")
                   or candidate.get("armFloorsUtc"))
        if isinstance(per_arm, dict):
            normalised: dict[str, str] = {}
            for arm, value in sorted(per_arm.items()):
                if not value:
                    continue
                try:
                    normalised[str(arm)] = pc.iso_utc(value)
                except Exception:  # noqa: BLE001
                    normalised[str(arm)] = str(value)
                    out["invalid"] = True
            if normalised:
                out["perArmFloorUtc"] = normalised
        # A rolling rule must pin a floor (global or per arm); without one a
        # stale fit could pass as long as it precedes its own origin.
        if not out.get("floorUtc") and not out.get("perArmFloorUtc"):
            out["invalid"] = True
        for flag in ("requireStrictlyBeforeOrigin", "requireNotAfterIssue",
                     "requireNotAfterCommit"):
            if flag in candidate:
                out[flag] = bool(candidate[flag])
        return out
    cutoff = None
    for key in ("cutoffUtc", "fixedCutoffUtc", "effectiveFitCutoffUtc",
                "maxFitCutoffUtc", "fitCutoffUtc", "cutoffDate", "date"):
        value = candidate.get(key)
        if value:
            cutoff = value
            break
    if "fixed" in mode_text or cutoff is not None:
        if isinstance(cutoff, str) and len(cutoff) == 10 and \
                cutoff[4] == "-" and cutoff[7] == "-":
            cutoff = cutoff + "T00:00:00Z"
        try:
            cutoff_iso = pc.iso_utc(cutoff) if cutoff else None
        except Exception:  # noqa: BLE001
            cutoff_iso = None
        return {
            "mode": "fixed",
            "cutoffUtc": cutoff_iso,
            "source": "protocol fit-cutoff policy",
            "description": (candidate.get("rule")
                            or candidate.get("description")),
            "invalid": cutoff_iso is None,
        }
    if "each origin" in mode_text or "per-origin" in mode_text or \
            "per_origin" in mode_text or "rolling" in mode_text:
        return {
            "mode": "rolling",
            "source": "protocol fit-cutoff policy",
            "description": (candidate.get("rule")
                            or candidate.get("description")),
        }
    # Conservative fallback: enforce the v1 strict-before-first-origin rule.
    return {
        "mode": "strict_before_first_origin",
        "firstOriginUtc": default_first,
        "source": "protocol fit-cutoff policy fallback",
        "description": (candidate.get("rule")
                        or candidate.get("description")),
    }


def _fit_cutoff_release_reasons(record, case, policy,
                                slot_entry=None) -> list[str]:
    reasons: list[str] = []
    raw = record.get("fitCutoffUtc")
    origin = _utc(case["scheduledOriginUtc"])
    if raw is None:
        return ["fit_cutoff_missing"]
    try:
        cutoff = _utc(raw)
    except Exception:  # noqa: BLE001
        return ["fit_cutoff_invalid"]
    if cutoff >= origin:
        reasons.append("fit_cutoff_not_before_record_origin")
    try:
        issue = _utc(record["actualIssueUtc"])
    except Exception:  # noqa: BLE001
        issue = None
    if issue is not None and cutoff > issue:
        reasons.append("fit_cutoff_after_actual_issue")
    commit_iso, commit_source = _record_commit_evidence(record, slot_entry)
    if commit_iso is not None:
        try:
            commit = _utc(commit_iso)
        except Exception:  # noqa: BLE001
            commit = None
        if commit is not None and cutoff > commit:
            reasons.append("fit_cutoff_after_publication_commit")
    mode = policy.get("mode")
    if mode == "strict_before_first_origin":
        first = policy.get("firstOriginUtc") or pp.FIRST_ELIGIBLE_SLOT_UTC
        try:
            if cutoff >= _utc(first):
                reasons.append("fit_cutoff_not_before_first_origin")
        except Exception:  # noqa: BLE001
            reasons.append("fit_cutoff_first_origin_invalid")
    elif mode == "fixed":
        if policy.get("invalid") or not policy.get("cutoffUtc"):
            reasons.append("fit_cutoff_policy_invalid")
        else:
            try:
                if cutoff > _utc(policy["cutoffUtc"]):
                    reasons.append(
                        "fit_cutoff_after_declared_fixed_cutoff")
            except Exception:  # noqa: BLE001
                reasons.append("fit_cutoff_policy_invalid")
    elif mode == "rolling":
        if policy.get("invalid"):
            reasons.append("fit_cutoff_policy_invalid")
        arm = str(record.get("arm") or "")
        per_arm = policy.get("perArmFloorUtc") or {}
        floor = per_arm.get(arm) or policy.get("floorUtc")
        if not floor:
            reasons.append("fit_cutoff_floor_missing")
        else:
            try:
                if cutoff < _utc(floor):
                    reasons.append("fit_cutoff_before_declared_floor")
            except Exception:  # noqa: BLE001
                reasons.append("fit_cutoff_policy_invalid")
    else:
        reasons.append("fit_cutoff_policy_unknown")
    return list(dict.fromkeys(reasons))


def _release_timing_reasons(*, record, case, label, protocol,
                            slot_entry=None) -> list[str]:
    """Timing checks for release eligibility (diagnostic selection unchanged)."""
    reasons: list[str] = []
    header = (protocol or {}).get("protocol") or {}
    freeze_raw = header.get("frozenAtUtc")
    freeze = None
    if freeze_raw:
        try:
            freeze = _utc(freeze_raw)
        except Exception:  # noqa: BLE001
            reasons.append("protocol_freeze_time_invalid")
    if freeze is None:
        reasons.append("protocol_freeze_time_missing")
    try:
        issue = _utc(record["actualIssueUtc"])
    except Exception:  # noqa: BLE001
        issue = None
        reasons.append("publication_issue_missing")
    origin = _utc(case["scheduledOriginUtc"])
    origin_tipoff = _origin_known_tipoff(record, case)
    final_tipoff = None
    if label is not None and label.get("outcomeState") in (
            "verified_played", "verified_dnp") and \
            label.get("verifiedTipoffUtc"):
        try:
            final_tipoff = _utc(label["verifiedTipoffUtc"])
        except Exception:  # noqa: BLE001
            final_tipoff = None
    tolerance = float((protocol.get("h24") or {}).get(
        "publicationToleranceMinutes", pp.PUBLICATION_TOLERANCE_MINUTES))
    if issue is not None:
        if freeze is not None and issue <= freeze:
            reasons.append("publication_before_protocol_freeze")
        if issue >= origin_tipoff:
            reasons.append("publication_at_or_after_origin_known_tipoff")
        if final_tipoff is not None and issue >= final_tipoff:
            reasons.append("publication_at_or_after_final_tipoff")
        if abs((issue - origin).total_seconds()) / 60.0 > tolerance + 1e-9:
            reasons.append("publication_outside_origin_window")
    commit_iso, commit_source = _record_commit_evidence(record, slot_entry)
    commit = None
    if commit_iso is None:
        reasons.append("publication_commit_missing")
        if commit_source and commit_source.endswith(":invalid"):
            reasons.append("publication_commit_invalid")
    else:
        try:
            commit = _utc(commit_iso)
        except Exception:  # noqa: BLE001
            reasons.append("publication_commit_invalid")
        else:
            if freeze is not None and commit <= freeze:
                reasons.append("publication_commit_before_protocol_freeze")
            if commit >= origin_tipoff:
                reasons.append(
                    "publication_commit_at_or_after_origin_known_tipoff")
            if final_tipoff is not None and commit >= final_tipoff:
                reasons.append(
                    "publication_commit_at_or_after_final_tipoff")
            if abs((commit - origin).total_seconds()) / 60.0 > \
                    tolerance + 1e-9:
                reasons.append("publication_commit_outside_origin_window")
            if issue is not None and commit < issue:
                reasons.append("publication_commit_before_issue")
    if record.get("lateIssuance") is True:
        reasons.append("late_issuance_flag")
    # A claimed publication flag may not contradict the computed actual
    # issue/commit timing.  Absent flags are tolerated; conflicting true
    # claims are not.
    provenance = record.get("provenance") or {}
    consumed = provenance.get("consumedEvidence")
    publication = consumed.get("publication") if isinstance(
        consumed, dict) else None
    if isinstance(publication, dict) and issue is not None:
        claimed_window = publication.get("withinPublicationWindow")
        computed_window = abs(
            (issue - origin).total_seconds()) / 60.0 <= tolerance + 1e-9
        if isinstance(claimed_window, bool) and claimed_window != computed_window:
            reasons.append("publication_window_evidence_conflict")
        claimed_before = publication.get("beforeVerifiedTipoff")
        computed_before = issue < origin_tipoff
        if isinstance(claimed_before, bool) and claimed_before != computed_before:
            reasons.append("publication_tipoff_evidence_conflict")
        claimed_late = publication.get("lateIssuance")
        computed_late = issue >= origin_tipoff
        if isinstance(claimed_late, bool) and claimed_late != computed_late:
            reasons.append("publication_late_evidence_conflict")
    # Fix 1 diagnostic clock contract: fixture/forged clocks and audited
    # timing overrides are diagnostic, never release evidence, even if a
    # record claims serving provenance.
    if isinstance(publication, dict):
        if publication.get("diagnosticCapture") is True:
            reasons.append("publication_diagnostic_capture")
        if publication.get("auditedTimingOverride") is True:
            reasons.append("publication_audited_timing_override")
        clock_mode = str(publication.get("clockMode") or "").strip().lower()
        if clock_mode and not _clock_mode_is_live(clock_mode):
            reasons.append(f"publication_non_live_clock:{clock_mode}")
    if record.get("diagnostic") is True:
        reasons.append("record_diagnostic")
    return list(dict.fromkeys(reasons))


def _canonical_slot_universe_sha(rows: list[dict]) -> str:
    ordered = sorted(rows, key=lambda item: (item.get("gameId"),
                                              item.get("playerId")))
    return hashlib.sha256("".join(
        pc.canonical_json(row) + "\n" for row in ordered).encode("utf-8")
    ).hexdigest()


def _case_keys_sha(case_keys: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(case_keys)).encode("utf-8")
                          ).hexdigest()


_CASE_METADATA_FIELDS = (
    "season", "gameId", "playerId", "league", "scoringRevision", "slotName",
    "originSlot", "scheduledOriginUtc", "scheduledTipoffUtc", "targetDate",
)


def _case_metadata_matches(left: dict, right: dict) -> list[str]:
    differences = []
    for field in _CASE_METADATA_FIELDS:
        if left.get(field) != right.get(field):
            differences.append(field)
    return differences


def _slot_release_checks(slot: str, protocol, capture_inputs,
                         policy: dict) -> dict:
    """Verify one published slot's universe, roster, record and manifest evidence."""
    reasons: list[str] = []
    capture_manifest = capture_inputs.get("captureManifest") or {}
    universe = capture_inputs.get("universe") or {}
    rows = [row for row in (universe.get("rows") or [])
            if row.get("originSlot") == slot]
    records = [record for record in capture_inputs.get("records") or []
               if (record.get("case") or {}).get("originSlot") == slot]
    cases = [case for case in capture_inputs.get("cases") or []
             if case.get("originSlot") == slot]
    entries = [entry for entry in (capture_manifest.get("slots") or [])
               if entry.get("originSlot") == slot]
    if len(entries) > 1:
        reasons.append("capture_manifest_slot_duplicate")
    entry = entries[0] if len(entries) == 1 else None
    if entry is None:
        reasons.append("capture_manifest_slot_missing")
    if not rows:
        reasons.append("universe_slot_rows_missing")
    if not cases:
        reasons.append("case_roster_missing")
    rows_by_key = {}
    for row in rows:
        key = row.get("caseKey")
        if not key:
            reasons.append("universe_row_missing_case_key")
            continue
        rows_by_key[key] = _normalise_case(_universe_row_to_case(row))
    row_keys = sorted(rows_by_key)
    if sorted(case.get("caseKey") for case in cases) != row_keys:
        reasons.append("loaded_case_roster_mismatch")
    record_cases = {}
    for record in records:
        case = _normalise_case(record["case"])
        record_cases.setdefault(case["caseKey"], case)
        row_case = rows_by_key.get(case["caseKey"])
        if row_case is None:
            reasons.append("record_case_absent_from_slot_universe")
        else:
            differences = _case_metadata_matches(row_case, case)
            if differences:
                reasons.append(
                    "record_case_metadata_mismatch:" + ",".join(differences))
    if sorted(record_cases) != row_keys:
        reasons.append("record_case_roster_mismatch")
    manifest_arms = sorted(
        capture_manifest.get("arms")
        or ((protocol.get("arms") or {}).get("primary") or []))
    record_keys = set()
    for record in records:
        arm = str(record.get("arm"))
        key = (record["case"] or {}).get("caseKey")
        record_keys.add((arm, key))
    for key in row_keys:
        for arm in manifest_arms:
            if (arm, key) not in record_keys:
                reasons.append("slot_record_missing_for_universe_case")
                break
        else:
            continue
        break
    if len(records) != len(row_keys) * len(manifest_arms):
        reasons.append("slot_record_count_mismatch")
    if entry is not None:
        if entry.get("slotName") not in (None, "H24"):
            reasons.append("capture_manifest_slot_name_mismatch")
        if entry.get("scheduledOriginUtc") and \
                any(case.get("scheduledOriginUtc") !=
                    entry.get("scheduledOriginUtc") for case in cases):
            reasons.append("capture_manifest_origin_mismatch")
        if entry.get("eligibleCaseCount") != len(rows):
            reasons.append("capture_manifest_eligible_case_count_mismatch")
        if entry.get("universeRowCount") != len(rows):
            reasons.append("capture_manifest_universe_row_count_mismatch")
        if entry.get("caseKeys") is not None:
            if sorted(entry.get("caseKeys") or []) != row_keys:
                reasons.append("capture_manifest_case_keys_mismatch")
        if entry.get("caseKeysSha256") != _case_keys_sha(row_keys):
            reasons.append("capture_manifest_case_keys_sha256_mismatch")
        if entry.get("universeRowsSha256") != _canonical_slot_universe_sha(rows):
            reasons.append("capture_manifest_universe_rows_sha256_mismatch")
        records_block = entry.get("records") or {}
        if records_block.get("count") != len(records):
            reasons.append("capture_manifest_record_count_mismatch")
        allowed_record_hashes = {
            capture_inputs.get("recordsSha256")} | {
                event.get("recordsSha256")
                for event in (capture_inputs.get("appendLog") or [])
                if event.get("recordsSha256")}
        if records_block.get("recordsSha256") not in allowed_record_hashes:
            reasons.append("capture_manifest_records_sha256_mismatch")
        if entry.get("storeRecordsSha256") not in (
                None, *allowed_record_hashes):
            reasons.append("capture_manifest_store_records_sha256_mismatch")
        if entry.get("storeManifestSha256") not in (
                None, capture_inputs.get("manifestSha256")):
            reasons.append("capture_manifest_store_manifest_sha256_mismatch")
        if entry.get("gameIds") is not None:
            if sorted(entry.get("gameIds") or []) != sorted(
                    {row.get("gameId") for row in rows}):
                reasons.append("capture_manifest_game_ids_mismatch")
        issue_values = sorted({record.get("actualIssueUtc") for record in records})
        entry_issue = entry.get("actualIssueUtc")
        if not entry_issue:
            reasons.append("capture_manifest_issue_time_missing")
        elif issue_values and issue_values != [entry_issue]:
            reasons.append("capture_manifest_issue_time_mismatch")
        commit_iso, _ = _commit_time_from_containers(
            ("captureManifest.slot", entry),
            ("captureManifest.slot.publication", entry.get("publication")),
        )
        if commit_iso is None and entry.get("publishedAtUtc"):
            try:
                commit_iso = pc.iso_utc(entry["publishedAtUtc"])
            except Exception:  # noqa: BLE001
                commit_iso = None
        if commit_iso is None:
            reasons.append("capture_manifest_commit_time_missing")
        publication = entry.get("publication") or {}
        if not isinstance(publication, dict) or not publication:
            reasons.append("capture_manifest_publication_evidence_missing")
        else:
            origin = entry.get("scheduledOriginUtc") or (
                cases[0].get("scheduledOriginUtc") if cases else None)
            tolerance = float((protocol.get("h24") or {}).get(
                "publicationToleranceMinutes",
                pp.PUBLICATION_TOLERANCE_MINUTES))
            try:
                issue_dt = _utc(entry_issue)
                origin_dt = _utc(origin)
                computed_window = abs(
                    (issue_dt - origin_dt).total_seconds()) / 60.0 <= \
                    tolerance + 1e-9
                tipoffs = [entry.get("scheduledTipoffUtc")] + [
                    row.get("scheduledTipoffUtc") for row in rows]
                parsed_tipoffs = []
                for value in tipoffs:
                    if value:
                        try:
                            parsed_tipoffs.append(_utc(value))
                        except Exception:  # noqa: BLE001
                            pass
                computed_before = bool(parsed_tipoffs) and all(
                    issue_dt < tipoff for tipoff in parsed_tipoffs)
                computed_late = bool(parsed_tipoffs) and not computed_before
            except Exception:  # noqa: BLE001
                computed_window = computed_before = computed_late = None
            for key, computed, reason in (
                    ("withinWindow", computed_window,
                     "capture_manifest_publication_window_conflict"),
                    ("beforeTipoff", computed_before,
                     "capture_manifest_publication_tipoff_conflict"),
                    ("lateIssuance", computed_late,
                     "capture_manifest_publication_late_conflict")):
                claimed = publication.get(key)
                if computed is not None and isinstance(claimed, bool) and \
                        claimed != computed:
                    reasons.append(reason)
            wall = publication.get("wallClockUtc")
            if wall and entry_issue:
                try:
                    if pc.iso_utc(wall) != pc.iso_utc(entry_issue):
                        reasons.append(
                            "capture_manifest_wall_clock_issue_conflict")
                except Exception:  # noqa: BLE001
                    reasons.append("capture_manifest_wall_clock_invalid")
            # Diagnostic clock / timing-override evidence can never qualify
            # for release, even if individual records claim serving provenance.
            slot_clock = str(
                entry.get("clockMode") or publication.get("clockMode")
                or "").strip().lower()
            if slot_clock and not _clock_mode_is_live(slot_clock):
                reasons.append(
                    f"capture_manifest_slot_non_live_clock:{slot_clock}")
            if entry.get("diagnostic") is True or \
                    publication.get("diagnosticCapture") is True or \
                    entry.get("diagnosticCapture") is True:
                reasons.append("capture_manifest_slot_diagnostic_capture")
            if entry.get("auditedTimingOverride") is True or \
                    publication.get("auditedTimingOverride") is True:
                reasons.append(
                    "capture_manifest_slot_audited_timing_override")
    return {
        "originSlot": slot,
        "eligible": not reasons,
        "reasons": sorted(set(reasons)),
        "universeRows": len(rows),
        "records": len(records),
        "manifestSlotPresent": entry is not None,
        "fitCutoffPolicy": policy,
        "_entry": entry,
    }


def _release_eligibility(protocol, capture_inputs, selected, protocol_check,
                         protocol_leakage) -> dict:
    """Compute package/slot release-eligibility reasons independent of diagnostics."""
    global_reasons: list[str] = []
    header = (protocol or {}).get("protocol") or {}
    if header.get("status") != "frozen":
        global_reasons.append("protocol_not_frozen")
    if not protocol_check.get("consistent"):
        global_reasons.append("protocol_check_inconsistent")
        for issue in protocol_check.get("issues") or []:
            global_reasons.append(f"protocol_check:{issue}")
    if not protocol_check.get("protocolSha256"):
        global_reasons.append("protocol_sha256_missing")
    findings = protocol_leakage.get("findings") or []
    if findings:
        global_reasons.append(f"label_leakage_findings:{len(findings)}")
    capture_manifest = capture_inputs.get("captureManifest")
    if not capture_manifest:
        global_reasons.append("capture_manifest_missing")
    universe = capture_inputs.get("universe") or {}
    rows = universe.get("rows") or []
    if not rows:
        global_reasons.append("universe_evidence_missing")
    if capture_manifest:
        declared = capture_manifest.get("universe") or {}
        if not declared.get("sha256"):
            global_reasons.append("capture_manifest_universe_sha256_missing")
        elif not universe.get("sha256") or \
                declared.get("sha256") != universe.get("sha256"):
            global_reasons.append(
                "capture_manifest_universe_sha256_mismatch")
        if declared.get("rowCount") is None:
            global_reasons.append("capture_manifest_universe_row_count_missing")
        elif int(declared.get("rowCount")) != len(rows):
            global_reasons.append(
                "capture_manifest_universe_row_count_mismatch")
    policy = _fit_cutoff_policy(protocol)
    if policy.get("invalid"):
        global_reasons.append("fit_cutoff_policy_invalid")
    slot_names = set()
    for case in capture_inputs.get("cases") or []:
        slot_names.add(str(case.get("originSlot")))
    for row in rows:
        slot_names.add(str(row.get("originSlot")))
    if capture_manifest:
        for entry in capture_manifest.get("slots") or []:
            slot_names.add(str(entry.get("originSlot")))
    slot_blocks = {}
    for slot in sorted(slot_names):
        slot_blocks[slot] = _slot_release_checks(slot, protocol, capture_inputs,
                                                 policy)
    return {
        "protocol": {
            "status": header.get("status"),
            "frozenAtUtc": header.get("frozenAtUtc"),
            "consistent": bool(protocol_check.get("consistent")),
            "protocolSha256": protocol_check.get("protocolSha256"),
            "issues": list(protocol_check.get("issues") or []),
        },
        "leakage": {
            "checked": bool(protocol_leakage.get("checked")),
            "findings": len(findings),
            "eligible": not findings,
        },
        "fitCutoffPolicy": policy,
        "globalReasons": sorted(set(global_reasons)),
        "slots": slot_blocks,
        "packageEligible": not global_reasons,
    }


def _apply_release_eligibility(selected, release_block, protocol) -> dict:
    """Attach release reasons to per-arm entries without changing diagnostics."""
    policy = release_block.get("fitCutoffPolicy") or _fit_cutoff_policy(protocol)
    global_reasons = list(release_block.get("globalReasons") or [])
    denied: dict[str, list[str]] = {}
    for pg, item in (selected.get("playerGames") or {}).items():
        slot = item.get("originSlot")
        slot_block = (release_block.get("slots") or {}).get(slot) or {}
        slot_reasons = list(slot_block.get("reasons") or [])
        entry = (slot_block.get("_entry") if isinstance(slot_block, dict)
                 else None)
        for arm, arm_entry in (item.get("arms") or {}).items():
            record = arm_entry.get("selected")
            calibration = arm_entry.get("calibration") or {}
            reasons = list(calibration.get("reasons") or [])
            reasons.extend(global_reasons)
            reasons.extend(slot_reasons)
            if record is not None:
                reasons.extend(_release_timing_reasons(
                    record=record, case=item["case"], label=item.get("label"),
                    protocol=protocol, slot_entry=entry))
                reasons.extend(_fit_cutoff_release_reasons(
                    record, item["case"], policy, slot_entry=entry))
            reasons = list(dict.fromkeys(reasons))
            arm_entry["releaseReasons"] = sorted(reasons)
            if arm_entry.get("bucket") in USABLE_BUCKETS or \
                    arm_entry.get("bucket") == "official_zero":
                arm_entry["releaseEligible"] = not reasons
            else:
                arm_entry["releaseEligible"] = False
            if reasons:
                denied.setdefault(slot or "", []).append(
                    f"{pg}:{arm}:{','.join(reasons)}")
    return denied


# ===========================================================================
# H24 eligibility, selection and exclusion
# ===========================================================================


def _record_category(record) -> str:
    norm = pe.normalize_forecast(record)
    return norm["category"]


def _calibration_status(arm, record, protocol) -> dict:
    """Judge provenance / calibration for release eligibility."""
    provenance = record.get("provenance") or {}
    kind = provenance.get("kind")
    diagnostic = bool(record.get("diagnostic")) or \
        kind == "retrospective_diagnostic"
    calibration = provenance.get("calibration")
    reasons: list[str] = []
    classification = None
    diagnostic_only = None
    if kind != "serving":
        reasons.append(f"provenance_not_serving:{kind}")
    if diagnostic:
        reasons.append("diagnostic_provenance")
    if not isinstance(calibration, dict) or not calibration:
        reasons.append("missing_calibration_provenance")
        calibration = {}
    else:
        classification = calibration.get("classification")
        diagnostic_only = calibration.get("diagnosticOnly")
        if diagnostic_only is True:
            reasons.append("calibration_diagnostic_only")
        if classification == "non_authoritative_uncalibrated_diagnostic":
            reasons.append("calibration_non_authoritative_uncalibrated")
        if classification is not None and classification not in (
                "verified_production_reference",
                "historically_reconstructable_reference"):
            reasons.append(f"calibration_classification:{classification}")
    info = (protocol.get("arms", {}).get("definitions", {}) or {}).get(arm) or {}
    allowed = info.get("calibrationClassificationsAllowed") or [
        "verified_production_reference",
        "historically_reconstructable_reference"]
    if arm == pp.CONTROL_ARM:
        if calibration:
            if classification is None:
                reasons.append("missing_calibration_classification")
            elif classification not in allowed:
                reasons.append(
                    f"baseline_calibration_not_production_equivalent:"
                    f"{classification}")
            if calibration.get("applied") is False and classification is None:
                reasons.append("baseline_uncalibrated")
    else:
        if calibration:
            if classification is None:
                if calibration.get("applied") is False and str(
                        calibration.get("reason") or "").strip():
                    pass  # declared uncalibrated pinned artifact
                else:
                    reasons.append("missing_calibration_classification")
            elif classification not in allowed:
                reasons.append(
                    f"candidate_calibration_not_production_equivalent:"
                    f"{classification}")
    reasons = list(dict.fromkeys(reasons))
    return {
        "releaseEligible": not reasons,
        "reasons": reasons,
        "provenanceKind": kind,
        "diagnostic": diagnostic,
        "classification": classification,
        "diagnosticOnly": diagnostic_only,
        "applied": calibration.get("applied"),
    }


def _structural_record_eligibility(record, case, label, protocol) -> list[str]:
    """Per-record H24 structural eligibility (publication/slot/tipoff)."""
    reasons: list[str] = []
    if case["slotName"] != pp.SLOT_NAME:
        if case["slotName"] in (protocol.get("h24", {}).get(
                "secondaryLeadWindows") or {}):
            reasons.append("excluded_secondary_lead_window")
        else:
            reasons.append("excluded_non_h24_slot")
    if case["scoringRevision"] != pc.SCORING_REVISION:
        reasons.append("excluded_scoring_revision_mismatch")
    if record.get("lateIssuance") is True:
        reasons.append("excluded_late_issuance")
    origin = _utc(case["scheduledOriginUtc"])
    origin_tipoff = _origin_known_tipoff(record, case)
    try:
        actual_issue = _utc(record["actualIssueUtc"])
    except Exception:  # noqa: BLE001
        reasons.append("excluded_publication_outside_window")
        return list(dict.fromkeys(reasons))
    if origin_tipoff is not None:
        expected = origin_tipoff - timedelta(
            hours=pp.SLOT_OFFSET_HOURS)
        if _minutes_apart(origin, expected) > pp.COMMON_ORIGIN_TOLERANCE_MINUTES:
            reasons.append("excluded_non_h24_slot")
        if actual_issue >= origin_tipoff:
            reasons.append("excluded_late_issuance")
    else:
        reasons.append("excluded_unverified_tipoff")
    if abs((actual_issue - origin).total_seconds()) / 60.0 > \
            pp.PUBLICATION_TOLERANCE_MINUTES + 1e-9:
        reasons.append("excluded_publication_outside_window")
    if label is not None and label.get("outcomeState") in (
            "verified_played", "verified_dnp"):
        final_tipoff = label.get("verifiedTipoffUtc")
        if final_tipoff:
            if actual_issue >= _utc(final_tipoff):
                reasons.append("excluded_late_issuance")
    return list(dict.fromkeys(reasons))


def _origin_known_tipoff(record, case):
    for value in ((record or {}).get("verifiedTipoffUtc"),
                  case.get("scheduledTipoffUtc")):
        if value:
            try:
                return _utc(value)
            except Exception:  # noqa: BLE001
                continue
    return None


def _pick_latest_revision(records):
    """Latest eligible revision: max actualIssueUtc, forecastRevision, content."""
    def key(item):
        record = item[0]
        return (
            _utc(record["actualIssueUtc"]),
            int(record.get("forecastRevision") or 0),
            sha256_canonical(record),
        )
    return max(records, key=key)


def _case_fec_prefilter(case, label, origin_tipoff, protocol) -> str | None:
    """Return a cohort-level exclusion reason, or None when H24-eligible."""
    if case["season"] != pp.SEASON:
        return "excluded_non_regular_season"
    if not (case["gameId"].startswith("002") and len(case["gameId"]) == 10):
        return "excluded_non_regular_season"
    if case["slotName"] != pp.SLOT_NAME:
        secondary = protocol.get("h24", {}).get("secondaryLeadWindows") or {}
        if case["slotName"] in secondary:
            return "excluded_secondary_lead_window"
        return "excluded_non_h24_slot"
    if origin_tipoff is None:
        return "excluded_unverified_tipoff"
    origin = _utc(case["scheduledOriginUtc"])
    expected = origin_tipoff - timedelta(
        hours=pp.SLOT_OFFSET_HOURS)
    if _minutes_apart(origin, expected) > pp.COMMON_ORIGIN_TOLERANCE_MINUTES:
        return "excluded_non_h24_slot"
    stop = date.fromisoformat(protocol.get("stopDate") or pp.STOP_DATE)
    target = _case_target_date(case, label)
    if target is not None and target > stop:
        return "excluded_after_stop_date"
    first_slot = _utc(protocol.get("firstEligibleSlotUtc")
                      or pp.FIRST_ELIGIBLE_SLOT_UTC)
    if origin < first_slot:
        return "excluded_outside_study_start"
    return None


def _case_target_date(case, label=None):
    for value in (case.get("targetDate"),
                  (label or {}).get("targetDate")):
        if value:
            try:
                return date.fromisoformat(str(value)[:10])
            except ValueError:
                continue
    tipoff = case.get("scheduledTipoffUtc")
    if tipoff:
        try:
            return _utc(tipoff).date()
        except Exception:  # noqa: BLE001
            pass
    return None


def select_h24(protocol, capture_inputs, label_package) -> dict:
    """Apply the frozen H24 rule to every case and arm.

    Returns a dict with per-player-game selections in ``playerGames`` (FEC),
    cohort-level exclusions, and origin audit counts.
    """
    cases = capture_inputs["cases"]
    records = capture_inputs["records"]
    labels = label_package["labelsByPlayerGame"]
    primary_arms = [protocol["arms"]["control"], protocol["arms"]["candidate"]]
    all_arms = sorted({str(record.get("arm")) for record in records}
                      | set(primary_arms))
    arms = list(primary_arms)
    extra_arms = [arm for arm in all_arms if arm not in primary_arms]

    records_by_pg_arm: dict[tuple[str, str], list[tuple[dict, dict]]] = \
        defaultdict(list)
    records_by_pg: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    cases_by_pg: dict[str, list[dict]] = defaultdict(list)
    case_key_map = {case["caseKey"]: case for case in cases}
    for case in cases:
        cases_by_pg[case["playerGameKey"]].append(case)
    for record in records:
        case = record.get("case") or {}
        key = case.get("caseKey")
        if key not in case_key_map:
            continue
        normalised = case_key_map[key]
        pg = normalised["playerGameKey"]
        arm = str(record.get("arm"))
        records_by_pg_arm[(pg, arm)].append((record, normalised))
        records_by_pg[pg].append((record, normalised))

    outside_cohort: list[dict] = []
    origin_counts: dict = {
        "byArm": {arm: Counter() for arm in all_arms},
        "originsSeen": Counter(),
        "selectedOrigins": Counter(),
        "supersededOrigins": Counter(),
        "records": len(records),
        "extraArms": extra_arms,
    }
    for record in records:
        case = record.get("case") or {}
        arm = str(record.get("arm"))
        origin_counts["byArm"].setdefault(arm, Counter())["records"] += 1
        origin_counts["originsSeen"][str(case.get("originSlot"))] += 1
    player_games: dict[str, dict] = {}
    pg_order: list[str] = []
    labels_probe: dict = {}
    for pg in sorted(records_by_pg.keys() | {c["playerGameKey"] for c in cases}):
        pg_cases = cases_by_pg.get(pg) or []
        label = labels.get(pg)
        # Per-origin / per-arm structural eligibility.
        per_origin: dict[str, dict] = {}
        for case in pg_cases:
            origin_slot = case["originSlot"]
            origin_tipoff = None
            inline_records = records_by_pg.get(pg) or []
            for record, rcase in inline_records:
                if rcase["originSlot"] != origin_slot:
                    continue
                tip = _origin_known_tipoff(record, rcase)
                if tip is not None:
                    origin_tipoff = tip
                    break
            if origin_tipoff is None:
                origin_tipoff = _origin_known_tipoff(None, case)
            prefilter = _case_fec_prefilter(case, label, origin_tipoff,
                                            protocol)
            per_origin[origin_slot] = {
                "case": case,
                "originTipoff": origin_tipoff,
                "prefilter": prefilter,
                "arms": {},
            }
            for arm in arms:
                candidates = [
                    (record, rcase) for record, rcase in records_by_pg_arm.get(
                        (pg, arm), [])
                    if rcase["originSlot"] == origin_slot
                ]
                eligible = []
                rejected: list[tuple[dict, list[str]]] = []
                for record, rcase in candidates:
                    reasons = _structural_record_eligibility(
                        record, rcase, label, protocol)
                    if reasons:
                        rejected.append((record, reasons))
                    else:
                        eligible.append((record, rcase))
                entry = {
                    "candidates": len(candidates),
                    "eligibleCount": len(eligible),
                    "rejected": rejected,
                    "selected": None,
                    "bucket": "missing",
                    "category": None,
                    "reason": None,
                    "releaseEligible": False,
                    "calibration": None,
                    "rawCategory": None,
                }
                if eligible:
                    record, _ = _pick_latest_revision(eligible)
                    category = _record_category(record)
                    calibration = _calibration_status(arm, record, protocol)
                    entry["selected"] = record
                    entry["rawCategory"] = category
                    entry["calibration"] = calibration
                    if category == "diagnostic":
                        entry["bucket"] = "diagnostic"
                        entry["reason"] = record.get("reason") or \
                            "diagnostic_reconstruction"
                        entry["releaseEligible"] = False
                    elif category in USABLE_BUCKETS:
                        entry["bucket"] = category
                        entry["reason"] = record.get("reason")
                        entry["releaseEligible"] = calibration[
                            "releaseEligible"]
                    elif category == "official_zero":
                        entry["bucket"] = "official_zero"
                        entry["reason"] = record.get("reason") or \
                            pc.REASON_OFFICIAL_ZERO
                        entry["releaseEligible"] = calibration[
                            "releaseEligible"]
                    elif category == "abstained":
                        entry["bucket"] = "abstained"
                        entry["reason"] = record.get("reason") or \
                            "abstained_unspecified"
                    elif category == "error":
                        entry["bucket"] = "error"
                        entry["reason"] = record.get("reason") or \
                            "error_unspecified"
                    else:
                        entry["bucket"] = "error"
                        entry["reason"] = record.get("reason") or \
                            "error_unspecified"
                    entry["category"] = entry["bucket"] if \
                        entry["bucket"] in USABLE_BUCKETS or \
                        entry["bucket"] == "official_zero" else category
                elif candidates:
                    record, rcase = _pick_latest_revision(candidates)
                    reasons = _structural_record_eligibility(
                        record, rcase, label, protocol) or [
                            "excluded_unknown_game"]
                    entry["rawCategory"] = _record_category(record)
                    entry["bucket"] = "excluded"
                    entry["reason"] = reasons[0]
                    entry["ineligibleReasons"] = reasons
                    entry["selected"] = None
                    entry["excludedRecord"] = {
                        "actualIssueUtc": record.get("actualIssueUtc"),
                        "forecastRevision": record.get("forecastRevision"),
                        "rawCategory": entry["rawCategory"],
                    }
                else:
                    entry["bucket"] = "missing"
                    entry["reason"] = pc.REASON_MISSING_FORECAST
                entry["category"] = entry["rawCategory"] or entry["bucket"] \
                    if entry["bucket"] in ("diagnostic", "excluded") else \
                    entry["bucket"]
                per_origin[origin_slot]["arms"][arm] = entry

        eligible_origins = [
            slot for slot, info in per_origin.items()
            if info["prefilter"] is None]
        if not eligible_origins:
            # Report as outside the full eligible cohort using the earliest
            # available prefilter among cases (diagnostic audit).
            reasons = sorted({info["prefilter"] for info in per_origin.values()
                              if info["prefilter"]})
            case0 = pg_cases[0] if pg_cases else {}
            for reason in reasons or ["excluded_unknown_game"]:
                outside_cohort.append({
                    "playerGameKey": pg,
                    "caseKey": case0.get("caseKey"),
                    "slotName": case0.get("slotName"),
                    "scheduledOriginUtc": case0.get("scheduledOriginUtc"),
                    "reason": reason,
                })
            continue
        origins_any = []
        origins_common = []
        for slot in eligible_origins:
            info = per_origin[slot]
            any_arm = any(
                info["arms"][arm]["eligibleCount"] > 0 or
                info["arms"][arm]["bucket"] in (
                    "abstained", "error", "missing")
                for arm in arms)
            if any_arm:
                origins_any.append(slot)
            if all(info["arms"][arm]["eligibleCount"] > 0 for arm in arms):
                origins_common.append(slot)
        selected_pool = origins_common or origins_any or eligible_origins
        selected_slot = max(
            selected_pool,
            key=lambda slot: (_utc(per_origin[slot]["case"][
                "scheduledOriginUtc"]), slot))
        selected = per_origin[selected_slot]
        case = selected["case"]
        origin_tipoff = selected["originTipoff"]
        # Outcome/label resolution and primary exclusions.
        exclusion = None
        if label is None:
            outcome_state = "missing"
            outcome_reason = "missing_final_label"
            label_missing = True
        else:
            outcome_state = label["outcomeState"]
            outcome_reason = label.get("reason")
            label_missing = False
        if origin_tipoff is None:
            exclusion = {"code": "excluded_unverified_tipoff",
                         "detail": "origin-known tipoff missing"}
        elif label is not None:
            label_target = _case_target_date(case, label)
            case_target = _case_target_date(case)
            if outcome_state in ("verified_played", "verified_dnp"):
                if label.get("scheduleIdentity") == "revised":
                    exclusion = {
                        "code": "excluded_revised_game_identity",
                        "detail": "final label scheduleIdentity=revised",
                    }
                elif not label.get("verifiedTipoffUtc"):
                    exclusion = {
                        "code": "excluded_unverified_tipoff",
                        "detail": "resolved final has no verified tipoff",
                    }
                elif _minutes_apart(label["verifiedTipoffUtc"],
                                    origin_tipoff) > \
                        pp.TIPOFF_CHANGE_TOLERANCE_MINUTES:
                    exclusion = {
                        "code": "excluded_revised_game_identity",
                        "detail": "final verified tipoff differs from "
                                  "origin-known tipoff by more than 30 min",
                        "originKnownTipoffUtc": _iso(origin_tipoff),
                        "finalVerifiedTipoffUtc": label["verifiedTipoffUtc"],
                    }
                elif label_target is not None and case_target is not None \
                        and label_target != case_target:
                    exclusion = {
                        "code": "excluded_revised_game_identity",
                        "detail": "final target date differs from the "
                                  "origin-known target date",
                    }
            else:
                tipoff_status = (label.get("provenance") or {}).get(
                    "tipoffStatus")
                if label.get("scheduleIdentity") == "revised":
                    exclusion = {
                        "code": "excluded_revised_game_identity",
                        "detail": "schedule identity revised on the label",
                    }
                elif tipoff_status in ("unverified", "missing") or (
                        tipoff_status is None and not label.get(
                            "verifiedTipoffUtc")):
                    if outcome_state == "unverified":
                        exclusion = {
                            "code": "excluded_unverified_tipoff",
                            "detail": "unresolved outcome with unverified "
                                      "tipoff",
                        }
        # Other origins for this player-game are superseded audit rows.
        for slot, info in per_origin.items():
            origin_counts["originsSeen"][slot] += 0
            if slot != selected_slot and info["prefilter"] is None:
                origin_counts["supersededOrigins"][slot] += 1
        origin_counts["selectedOrigins"][selected_slot] += 1
        player_games[pg] = {
            "playerGameKey": pg,
            "case": case,
            "caseKey": case["caseKey"],
            "originSlot": selected_slot,
            "originTipoff": origin_tipoff,
            "originKnownTipoffUtc": _iso(origin_tipoff)
            if origin_tipoff else None,
            "targetDate": _case_target_date(case, label),
            "arms": {arm: selected["arms"][arm] for arm in arms},
            "extraArms": {
                arm: per_origin[selected_slot]["arms"][arm]
                for arm in extra_arms
                if arm in per_origin[selected_slot]["arms"]},
            "exclusion": exclusion,
            "outcomeState": outcome_state,
            "outcomeReason": outcome_reason,
            "label": label,
            "labelMissing": label_missing,
            "supersededCases": [slot for slot in per_origin
                                if slot != selected_slot],
        }
        pg_order.append(pg)
    return {
        "primaryArms": arms,
        "allArms": all_arms,
        "extraArms": extra_arms,
        "playerGames": player_games,
        "order": pg_order,
        "outsideCohort": outside_cohort,
        "originCounts": origin_counts,
        "recordsByPlayerGame": records_by_pg,
    }


def _arm_ineligible_reasons_row(entry) -> dict:
    if entry["bucket"] == "excluded":
        return {"bucket": "excluded", "reason": entry["reason"],
                "rawCategory": entry.get("rawCategory")}
    return {"bucket": entry["bucket"], "reason": entry.get("reason")}


# ===========================================================================
# Coverage
# ===========================================================================


def _coverage_block(playerGames, order, arms, *, outcome_state_of,
                    label_of) -> dict:
    n = len(order)
    outcome_states = Counter()
    distinct_outcomes = set()
    weeks: set[str] = set()
    for pg in order:
        state = outcome_state_of[pg]
        outcome_states[state] += 1
        distinct_outcomes.add(pg)
        target = playerGames[pg].get("targetDate")
        if target is not None:
            weeks.add(pe.iso_week(target.isoformat()
                                  if isinstance(target, date) else target))
    per_arm: dict[str, dict] = {}
    for arm in arms:
        buckets = Counter()
        reasons = Counter()
        fallback_reasons = Counter()
        release_buckets = Counter()
        by_state: dict[str, Counter] = defaultdict(Counter)
        for pg in order:
            entry = playerGames[pg]["arms"][arm]
            bucket = entry["bucket"]
            buckets[bucket] += 1
            if bucket in ("abstained", "error", "missing", "excluded"):
                reasons[str(entry.get("reason") or bucket)] += 1
            if bucket == "fallback":
                fallback = (entry.get("selected") or {}).get("fallback")
                if isinstance(fallback, dict):
                    fallback_reasons[str(fallback.get("reason")
                                         or fallback.get("source")
                                         or "fallback")] += 1
            if entry.get("releaseEligible"):
                release_buckets[bucket] += 1
            state = outcome_state_of[pg]
            by_state[state][bucket] += 1
        usable = sum(buckets.get(key, 0) for key in USABLE_BUCKETS)
        covered = sum(buckets.get(key, 0) for key in COVERED_BUCKETS)
        release_usable = sum(release_buckets.get(key, 0)
                             for key in USABLE_BUCKETS)
        release_covered = sum(release_buckets.get(key, 0)
                              for key in COVERED_BUCKETS)
        per_arm[arm] = {
            "eligibleCases": n,
            "categories": {key: int(buckets.get(key, 0))
                           for key in COVERAGE_BUCKETS},
            "releaseEligibleCategories": {
                key: int(release_buckets.get(key, 0))
                for key in COVERAGE_BUCKETS},
            "absenceReasons": dict(sorted(reasons.items())),
            "fallbackReasons": dict(sorted(fallback_reasons.items())),
            "usable": int(usable),
            "covered": int(covered),
            "usableRate": (usable / n) if n else None,
            "coveredRate": (covered / n) if n else None,
            "releaseEligibleUsable": int(release_usable),
            "releaseEligibleCovered": int(release_covered),
            "releaseEligibleUsableRate": (
                release_usable / n) if n else None,
            "releaseEligibleCoveredRate": (
                release_covered / n) if n else None,
            "categoriesByOutcomeState": {
                state: {key: int(counter.get(key, 0))
                        for key in COVERAGE_BUCKETS}
                for state, counter in sorted(by_state.items())},
        }
    return {
        "eligibleCases": n,
        "distinctOutcomes": len(distinct_outcomes),
        "isoWeeks": len(weeks),
        "weekKeys": sorted(weeks),
        "outcomeStates": {state: int(outcome_states.get(state, 0))
                          for state in OUTCOME_GROUND
                          if outcome_states.get(state, 0) or True},
        "perArm": per_arm,
    }


def _non_vacuous_outcome_states(counter):
    return {state: int(counter.get(state, 0)) for state in OUTCOME_GROUND
            if counter.get(state, 0)}


# ===========================================================================
# Successor coverage accountancy (missed slots) and baseline fallbacks
# ===========================================================================


def _is_successor_protocol(protocol) -> bool:
    """True for successor (version >= 2) protocol documents."""
    try:
        version = ((protocol or {}).get("protocol") or {}).get("version")
        return int(version or 1) >= pp.SUCCESSOR_PROTOCOL_VERSION
    except (TypeError, ValueError):
        return False


def _label_h24_origin(label, *, offset_hours=24.0,
                      tolerance_minutes=30.0):
    """Derive the H24 origin slot UTC from a final-label tipoff, or None.

    Only regular-season 2027 labels with a known tipoff and non-revised
    schedule identity are eligible.  Labels carry the final verified (or
    scheduled origin-known) tipoff; the H24 origin is ``tipoff - 24 h``.
    """
    if not isinstance(label, dict):
        return None
    game = str(label.get("gameId") or "")
    if len(game) != 10 or not game.startswith("002"):
        return None
    if str(label.get("season")) != pp.SEASON:
        return None
    if label.get("scheduleIdentity") == "revised":
        return None
    tipoff_raw = label.get("verifiedTipoffUtc")
    if not tipoff_raw:
        provenance = label.get("provenance") or {}
        tipoff_raw = provenance.get("scheduledTipoffUtc") or provenance.get(
            "originKnownTipoffUtc")
    if not tipoff_raw:
        return None
    try:
        tipoff = _utc(tipoff_raw)
    except Exception:  # noqa: BLE001
        return None
    origin = tipoff - timedelta(hours=offset_hours)
    expected = tipoff - timedelta(hours=offset_hours)
    if abs((origin - expected).total_seconds()) / 60.0 > \
            tolerance_minutes + 1e-9:
        return None
    return origin


def _coverage_accountancy(protocol, capture_inputs, label_package, *,
                          full_eligible_cases=0,
                          primary_eligible_cases=0) -> dict:
    """Report missed H24 slots separately from capture-conditional coverage.

    Capture-conditional denominators (``coverage.fullEligible`` /
    ``coverage.primaryEligible``) are never changed here: they count captured
    universe cases only.  Eligible H24 slots in the declared successor study
    window with no capture/universe evidence are derived from final-label
    evidence, the capture manifest's optional expected-slot list and the
    protocol's declared missed slots; declared predecessor-gap slots before
    the study start are reported as historical gap evidence only.
    """
    block = protocol.get("coverageAccountancy") or {}
    window = block.get("studyWindow") or {}
    first_iso = window.get("firstEligibleSlotUtc") \
        or protocol.get("firstEligibleSlotUtc") \
        or pp.FIRST_ELIGIBLE_SLOT_UTC
    first_dt = _utc(first_iso)
    stop = date.fromisoformat(protocol.get("stopDate") or pp.STOP_DATE)
    h24 = protocol.get("h24") or {}
    offset_hours = float(h24.get("slotOffsetHours",
                                 pp.SLOT_OFFSET_HOURS) or 24.0)
    origin_tol = float(h24.get("commonOriginToleranceMinutes",
                               pp.COMMON_ORIGIN_TOLERANCE_MINUTES) or 30.0)
    rows = (capture_inputs.get("universe") or {}).get("rows") or []
    cases = capture_inputs.get("cases") or []
    records = capture_inputs.get("records") or []
    capture_manifest = capture_inputs.get("captureManifest") or {}
    manifest_slots = capture_manifest.get("slots") or []

    def _slot_origin(slot, fallback=None):
        raw = fallback
        if raw is None and isinstance(slot, str) and "@" in slot:
            raw = slot.split("@", 1)[1]
        if raw is None:
            return None, None
        try:
            dt = _utc(raw)
        except Exception:  # noqa: BLE001
            return None, None
        return dt, _iso(dt)

    def _slot_key(origin_dt):
        return f"H24@{_iso(origin_dt)}"

    # --- Slots with capture/universe evidence (universe rows, cases, records).
    evidence: dict[str, dict] = {}

    def _evidence_entry(slot, *, origin=None, target=None, tipoff=None,
                        game=None):
        info = evidence.setdefault(slot, {
            "scheduledOriginUtc": None, "scheduledTipoffUtc": None,
            "targetDate": None, "gameIds": set(), "caseKeys": set(),
            "universeRows": 0, "records": 0,
        })
        if origin and not info["scheduledOriginUtc"]:
            info["scheduledOriginUtc"] = origin
        if tipoff and not info["scheduledTipoffUtc"]:
            info["scheduledTipoffUtc"] = tipoff
        if target and not info["targetDate"]:
            info["targetDate"] = target
        if game:
            info["gameIds"].add(str(game))
        return info

    for case in cases:
        slot = str(case.get("originSlot"))
        info = _evidence_entry(
            slot, origin=case.get("scheduledOriginUtc"),
            target=case.get("targetDate"), game=case.get("gameId"))
        info["caseKeys"].add(case.get("caseKey"))
        if case.get("scheduledTipoffUtc") and not info["scheduledTipoffUtc"]:
            info["scheduledTipoffUtc"] = case.get("scheduledTipoffUtc")
    for row in rows:
        slot = str(row.get("originSlot"))
        info = _evidence_entry(
            slot, origin=row.get("scheduledOriginUtc"),
            target=row.get("targetDate"), tipoff=row.get("scheduledTipoffUtc"),
            game=row.get("gameId"))
        info["universeRows"] += 1
        info["caseKeys"].add(row.get("caseKey"))
    for record in records:
        case = record.get("case") or {}
        slot = str(case.get("originSlot"))
        info = _evidence_entry(
            slot, origin=case.get("scheduledOriginUtc"),
            target=case.get("targetDate"),
            tipoff=case.get("scheduledTipoffUtc"), game=case.get("gameId"))
        info["records"] += 1

    manifest_by_slot: dict[str, dict] = {}
    for entry in manifest_slots:
        if not isinstance(entry, dict):
            continue
        slot = str(entry.get("originSlot") or "")
        if not slot:
            origin_dt, origin_iso = _slot_origin(
                None, entry.get("scheduledOriginUtc"))
            if origin_iso is None:
                continue
            slot = _slot_key(origin_dt)
        manifest_by_slot.setdefault(slot, entry)

    captured_slots: list[dict] = []
    evidence_origins: list[tuple[datetime, str]] = []
    captured_game_ids: set[str] = set()
    captured_origin_by_iso: dict[str, datetime] = {}
    out_of_window: list[dict] = []
    for slot in sorted(
            evidence,
            key=lambda name: (str(evidence[name].get("scheduledOriginUtc")),
                              name)):
        info = evidence[slot]
        origin_dt, origin_iso = _slot_origin(
            slot, info.get("scheduledOriginUtc"))
        target = info.get("targetDate")
        try:
            target_date = date.fromisoformat(str(target)[:10]) if target \
                else None
        except ValueError:
            target_date = None
        in_window = bool(
            origin_dt is not None and origin_dt >= first_dt and
            (target_date is None or target_date <= stop))
        entry = manifest_by_slot.get(slot)
        row = {
            "originSlot": slot,
            "scheduledOriginUtc": origin_iso,
            "scheduledTipoffUtc": info.get("scheduledTipoffUtc"),
            "targetDate": target,
            "gameIds": sorted(info["gameIds"]),
            "universeRows": int(info["universeRows"]),
            "records": int(info["records"]),
            "eligibleCases": len(info["caseKeys"]),
            "captureManifestEntry": entry is not None,
            "captureManifestRecordCount": (
                (entry.get("records") or {}).get("count")
                if isinstance(entry, dict) else None),
            "inStudyWindow": in_window,
        }
        captured_slots.append(row)
        if origin_dt is not None:
            evidence_origins.append((origin_dt, slot))
            captured_origin_by_iso[origin_iso] = origin_dt
        captured_game_ids.update(info["gameIds"])
        if not in_window:
            out_of_window.append({
                "originSlot": slot,
                "scheduledOriginUtc": origin_iso,
                "targetDate": target,
                "reason": "evidence_slot_outside_declared_v2_study_window",
                "eligibleCases": len(info["caseKeys"]),
            })

    manifest_only: list[dict] = []
    for slot in sorted(manifest_by_slot):
        if slot in evidence:
            continue
        entry = manifest_by_slot[slot]
        origin_dt, origin_iso = _slot_origin(
            slot, entry.get("scheduledOriginUtc"))
        case_keys = entry.get("caseKeys") or []
        manifest_only.append({
            "originSlot": slot,
            "scheduledOriginUtc": origin_iso,
            "scheduledTipoffUtc": entry.get("scheduledTipoffUtc"),
            "targetDate": entry.get("targetDate"),
            "gameIds": sorted(entry.get("gameIds") or []),
            "eligibleCaseCount": entry.get("eligibleCaseCount"),
            "caseKeys": list(case_keys),
            "reason": "capture_manifest_slot_without_universe_evidence",
            "note": "capture manifest lists the slot but there are no "
                    "universe rows or forecast records for it; it is not "
                    "captured coverage evidence and is not silently dropped",
            "originDt": origin_dt,
        })

    # --- Missed slots in the v2 study window (unified by canonical origin).
    missed: dict[str, dict] = {}

    def _missed_entry(origin_dt, *, source, reason, game_ids=(),
                      label_cases=(), declared_cases=None,
                      expected_cases=None, manifest_only=False,
                      note=None):
        origin_iso = _iso(origin_dt)
        slot = _slot_key(origin_dt)
        info = missed.setdefault(slot, {
            "originSlot": slot,
            "scheduledOriginUtc": origin_iso,
            "sources": [],
            "reasons": [],
            "gameIds": set(),
            "labelDerivedCaseKeys": set(),
            "declaredEligibleCases": None,
            "expectedEligibleCases": None,
            "manifestEligibleCaseCount": None,
            "notes": [],
        })
        if source not in info["sources"]:
            info["sources"].append(source)
        if reason not in info["reasons"]:
            info["reasons"].append(reason)
        info["gameIds"].update(str(game) for game in game_ids if game)
        info["labelDerivedCaseKeys"].update(
            str(key) for key in label_cases if key)
        if declared_cases is not None and info["declaredEligibleCases"] is None:
            info["declaredEligibleCases"] = int(declared_cases)
        if expected_cases is not None and info["expectedEligibleCases"] is None:
            info["expectedEligibleCases"] = int(expected_cases)
        if manifest_only:
            info["manifestEligibleCaseCount"] = 0
        if note and note not in info["notes"]:
            info["notes"].append(note)
        return info

    # Declared predecessor gap (before study start; never v2 missed slots).
    predecessor = block.get("predecessorGap") or {}
    predecessor_slots = []
    for row in predecessor.get("slots") or []:
        if not isinstance(row, dict):
            continue
        entry = copy.deepcopy(row)
        try:
            origin_dt = _utc(row.get("scheduledOriginUtc")
                             or str(row.get("originSlot", "")).split("@")[-1])
            entry["beforeV2StudyStart"] = origin_dt < first_dt
        except Exception:  # noqa: BLE001
            entry["beforeV2StudyStart"] = None
        predecessor_slots.append(entry)
    predecessor_captured = [row for row in predecessor_slots
                            if row.get("captured") is True]
    predecessor_uncaptured = [row for row in predecessor_slots
                              if row.get("captured") is not True]

    def _case_sum(rows, key, *, captured=None):
        total = 0
        for row in rows:
            if captured is not None and row.get("captured") is not captured:
                continue
            value = row.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                total += value
        return total

    predecessor_counts = {
        "slotsListed": len(predecessor_slots),
        "capturedSlots": len(predecessor_captured),
        "uncapturedSlots": len(predecessor_uncaptured),
        "eligibleCasesKnown": _case_sum(predecessor_slots, "eligibleCases"),
        "capturedCases": _case_sum(predecessor_slots, "eligibleCases",
                                   captured=True),
        "uncapturedCasesKnown": _case_sum(predecessor_slots, "eligibleCases",
                                          captured=False),
        "declaredSummary": copy.deepcopy(predecessor.get("summary")),
    }

    # Declared missed slots inside the study window.
    declared_rows = block.get("declaredMissedSlots") or []
    declared_in_window: list[dict] = []
    declared_captured: list[dict] = []
    for row in declared_rows:
        if not isinstance(row, dict):
            continue
        raw = row.get("scheduledOriginUtc") or row.get("originSlot")
        try:
            origin_dt = _utc(raw)
        except Exception:  # noqa: BLE001
            continue
        if origin_dt < first_dt:
            continue
        slot = row.get("originSlot") or _slot_key(origin_dt)
        if slot in evidence or any(
                abs((origin_dt - captured_dt).total_seconds()) / 60.0 <=
                origin_tol for captured_dt, _ in evidence_origins):
            declared_captured.append({
                "originSlot": slot,
                "scheduledOriginUtc": _iso(origin_dt),
                "note": "declared missed slot has capture/universe evidence; "
                        "counted as captured, not missed",
            })
            continue
        entry = _missed_entry(
            origin_dt, source="protocol_declared_missed_slot",
            reason=str(row.get("reason") or "declared_missed_slot"),
            game_ids=row.get("gameIds") or [],
            declared_cases=row.get("eligibleCases"))
        entry["declared"] = True
        declared_in_window.append({
            "originSlot": entry["originSlot"],
            "scheduledOriginUtc": entry["scheduledOriginUtc"],
            "gameIds": sorted(entry["gameIds"]),
            "eligibleCases": row.get("eligibleCases"),
            "reason": row.get("reason"),
            "source": "protocol.declaredMissedSlots",
        })

    # Label-derived slots inside the study window with no capture evidence.
    label_groups: dict[str, dict] = {}
    for label in (label_package or {}).get("labels") or []:
        origin_dt = _label_h24_origin(
            label, offset_hours=offset_hours,
            tolerance_minutes=origin_tol)
        if origin_dt is None or origin_dt < first_dt:
            continue
        target_raw = label.get("targetDate")
        try:
            target_date = date.fromisoformat(str(target_raw)[:10]) \
                if target_raw else origin_dt.date() + timedelta(days=1)
        except ValueError:
            target_date = None
        if target_date is not None and target_date > stop:
            continue
        game_id = str(label.get("gameId") or "")
        if game_id in captured_game_ids:
            continue
        if any(abs((origin_dt - captured_dt).total_seconds()) / 60.0 <=
               origin_tol for captured_dt, _ in evidence_origins):
            # Within the H24 tolerance of a captured slot origin: treat as
            # that captured slot (no false missed slot for rounded origins).
            continue
        group = label_groups.setdefault(_slot_key(origin_dt), {
            "originDt": origin_dt, "gameIds": set(), "caseKeys": set(),
            "tipoffs": set()})
        group["gameIds"].add(game_id)
        group["caseKeys"].add(str(label.get("playerGameKey")))
        if label.get("verifiedTipoffUtc"):
            try:
                group["tipoffs"].add(_iso(_utc(label["verifiedTipoffUtc"])))
            except Exception:  # noqa: BLE001
                pass
    for slot, group in sorted(label_groups.items(),
                              key=lambda item: item[1]["originDt"]):
        entry = _missed_entry(
            group["originDt"],
            source="final_label_evidence",
            reason="no_capture_or_universe_evidence",
            game_ids=sorted(group["gameIds"]),
            label_cases=sorted(group["caseKeys"]),
            note="label-derived lower bound: the final-label package covers "
                 "captured cases and case-player follow-ups only")
        entry["labelDerivedScheduledTipoffUtc"] = sorted(group["tipoffs"])
        entry["labelDerivedCaseKeys"] = sorted(group["caseKeys"])

    # Optional capture-manifest expected-slot evidence.
    expected_entries: list[dict] = []
    for key in ("expectedSlots", "scheduleSlots", "expectedH24Slots"):
        value = capture_manifest.get(key)
        if isinstance(value, list):
            expected_entries.extend(
                entry for entry in value if isinstance(entry, dict))
    for row in expected_entries:
        raw = row.get("scheduledOriginUtc") or row.get("originSlot")
        try:
            origin_dt = _utc(raw)
        except Exception:  # noqa: BLE001
            continue
        if origin_dt < first_dt:
            continue
        slot = row.get("originSlot") or _slot_key(origin_dt)
        if slot in evidence or any(
                abs((origin_dt - captured_dt).total_seconds()) / 60.0 <=
                origin_tol for captured_dt, _ in evidence_origins):
            continue
        cases_value = row.get("eligibleCaseCount", row.get("caseCount",
                                                           row.get("eligibleCases")))
        entry = _missed_entry(
            origin_dt,
            source="capture_manifest_expected_slots",
            reason=str(row.get("reason")
                       or "expected_slot_not_captured"),
            game_ids=row.get("gameIds") or ([row["gameId"]]
                                            if row.get("gameId") else []),
            expected_cases=(cases_value
                            if isinstance(cases_value, int)
                            and not isinstance(cases_value, bool) else None),
            note="capture manifest expectedSlots entry without capture/"
                 "universe evidence")

    # Manifest slots with no universe evidence (not silently dropped).
    for row in manifest_only:
        origin_dt = row.pop("originDt", None)
        if origin_dt is None or origin_dt < first_dt:
            continue
        if row["originSlot"] in evidence:
            continue
        eligible = row.get("eligibleCaseCount")
        entry = _missed_entry(
            origin_dt,
            source="capture_manifest_slot_without_universe_evidence",
            reason="capture_manifest_slot_without_universe_evidence",
            game_ids=row.get("gameIds") or [],
            manifest_only=True,
            note=row["note"])
        entry["manifestEligibleCaseCount"] = (
            int(eligible) if isinstance(eligible, int) and not isinstance(
                eligible, bool) else 0)
        entry["manifestCaseKeys"] = list(row.get("caseKeys") or [])

    missed_rows: list[dict] = []
    for slot in sorted(missed, key=lambda name: missed[name][
            "scheduledOriginUtc"]):
        info = missed[slot]
        declared_cases = info["declaredEligibleCases"]
        expected_cases = info["expectedEligibleCases"]
        manifest_cases = info["manifestEligibleCaseCount"]
        label_cases = len(info["labelDerivedCaseKeys"])
        known = [value for value in (declared_cases, expected_cases,
                                     manifest_cases, label_cases)
                 if isinstance(value, int)]
        cases_lower_bound = max(known) if known else None
        missed_rows.append({
            "originSlot": slot,
            "scheduledOriginUtc": info["scheduledOriginUtc"],
            "gameIds": sorted(info["gameIds"]),
            "sources": list(info["sources"]),
            "reasons": list(info["reasons"]),
            "declared": bool(info.get("declared")),
            "declaredEligibleCases": declared_cases,
            "expectedEligibleCases": expected_cases,
            "manifestEligibleCaseCount": manifest_cases,
            "labelDerivedCases": label_cases,
            "labelDerivedCaseKeys": sorted(info["labelDerivedCaseKeys"]),
            "eligibleCasesKnownLowerBound": cases_lower_bound,
            "inStudyWindow": True,
            "captureConditionalDenominatorEligible": False,
            "retroactivePublicationAllowed": False,
            "notes": list(info["notes"]),
        })
    reason_counts: dict[str, int] = {}
    for row in missed_rows:
        for reason in row["reasons"]:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    missed_cases_lower_bound = sum(
        row["eligibleCasesKnownLowerBound"] or 0 for row in missed_rows)
    captured_eligible_cases = sum(row["eligibleCases"] for row in captured_slots)
    label_derived_rows = [row for row in missed_rows
                          if "final_label_evidence" in row["sources"]]
    results = {
        "schemaVersion": block.get("schemaVersion")
        or "prospective-coverage-accountancy-1",
        "declared": True,
        "basis": "capture_conditional",
        "statement": block.get("statement"),
        "studyWindow": {
            "firstEligibleSlotUtc": first_iso,
            "stopDate": stop.isoformat(),
            "inclusive": bool(window.get("inclusive", True)),
            "eligibleSlotRule": window.get("eligibleSlotRule"),
            "firstSlotRule": window.get("firstSlotRule"),
        },
        "missedSlotDefinition": block.get("missedSlotDefinition"),
        "capturedSlots": captured_slots,
        "capturedSlotsWithoutUniverseEvidence": manifest_only,
        "outOfStudyWindowEvidenceSlots": out_of_window,
        "missedSlots": {
            "declared": declared_in_window,
            "declaredButCaptured": declared_captured,
            "derivedFromLabels": label_derived_rows,
            "derivedFromCaptureManifestExpectedSlots": [
                row for row in missed_rows
                if "capture_manifest_expected_slots" in row["sources"]],
            "capturedSlotsWithoutUniverseEvidence": [
                row for row in missed_rows
                if "capture_manifest_slot_without_universe_evidence" in
                row["sources"]],
            "all": missed_rows,
            "counts": {
                "capturedSlots": len(captured_slots),
                "capturedEligibleCases": captured_eligible_cases,
                "capturedSlotsWithoutUniverseEvidence": len(manifest_only),
                "declaredMissedSlots": len(declared_in_window),
                "declaredMissedCases": sum(
                    row.get("eligibleCases") or 0
                    for row in declared_in_window),
                "declaredMissedSlotsWithCaptureEvidence": len(
                    declared_captured),
                "labelDerivedMissedSlots": len(label_derived_rows),
                "labelDerivedMissedCasesLowerBound": sum(
                    row["labelDerivedCases"] for row in label_derived_rows),
                "captureManifestExpectedMissedSlots": len([
                    row for row in missed_rows
                    if "capture_manifest_expected_slots" in row["sources"]]),
                "totalMissedSlots": len(missed_rows),
                "missedCasesKnownLowerBound": missed_cases_lower_bound,
            },
            "reasons": dict(sorted(reason_counts.items())),
            "note": "missed slots/cases are reported separately from the "
                    "capture-conditional coverage denominators; label-derived "
                    "case counts are lower bounds (labels cover captured "
                    "cases and case-player follow-ups only)",
        },
        "predecessorGap": {
            "scope": predecessor.get("scope"),
            "inV2StudyWindow": False,
            "slots": predecessor_slots,
            "counts": predecessor_counts,
            "note": predecessor.get("note"),
        },
        "reconciliation": {
            "captureConditionalDenominatorsOnly": True,
            "coverageDenominators": {
                "fullEligibleCases": int(full_eligible_cases),
                "primaryEligibleCases": int(primary_eligible_cases),
                "capturedSlots": len(captured_slots),
                "capturedUniverseCases": captured_eligible_cases,
            },
            "expectedEligibleCasesKnownLowerBound": (
                captured_eligible_cases + missed_cases_lower_bound),
            "missedSlotsEnterCoverageDenominators": False,
            "missedSlotsEnterMatchedPairs": False,
            "missedSlotsEnterGates": False,
            "retroactivePublicationAllowed": False,
            "formula": (block.get("reconciliation") or {}).get("formula"),
            "noSilentDrop": (block.get("reconciliation") or {}).get(
                "noSilentDrop"),
            "missingUniverseEvidence": (block.get("reconciliation") or {}).get(
                "missingUniverseEvidence"),
            "note": "the full/primary eligible denominators count captured "
                    "universe cases only; missed slots/cases above are never "
                    "added to these denominators, matched pairs or gates",
        },
        "evidenceSources": copy.deepcopy(block.get("evidenceSources")),
        "reporting": copy.deepcopy(block.get("reporting")),
    }
    return results


_BASELINE_COMPONENT_NAMES = ("closing", "role", "matchup", "injury")
_BASELINE_FLAT_COMPONENT_FIELDS = {
    "closing": "closingStatus",
    "role": "roleStatus",
    "matchup": "matchupStatus",
    "injury": "injuryStatus",
}


def _component_status_text(value) -> str:
    if value is True:
        return "applied"
    if value is False:
        return "unavailable"
    if isinstance(value, dict):
        for key in ("status", "state", "value", "applied"):
            if key in value and value[key] is not None:
                return _component_status_text(value[key])
        return ""
    return str(value or "").strip()


def _component_status_applied(text: str) -> bool:
    return str(text or "").strip().lower() in (
        "applied", "true", "used", "ok", "present")


def _component_status_not_applicable(text: str) -> bool:
    return str(text or "").strip().lower() in (
        "not_applicable", "not applicable", "n/a", "na", "none",
        "not_applicable_origin_known", "not_applicable_no_injury")


def _record_component_statuses(record) -> dict:
    statuses: dict[str, str] = {}
    if not isinstance(record, dict):
        return statuses
    provenance = record.get("provenance") or {}
    fit = provenance.get("fitComponents")
    if isinstance(fit, dict):
        for name in _BASELINE_COMPONENT_NAMES:
            if name in fit and fit[name] is not None:
                text = _component_status_text(fit[name])
                if text:
                    statuses[name] = text
    applied = (provenance.get("configuration") or {}).get("applied")
    if isinstance(applied, dict):
        for name, field in _BASELINE_FLAT_COMPONENT_FIELDS.items():
            if name not in statuses and applied.get(field):
                text = _component_status_text(applied.get(field))
                if text:
                    statuses[name] = text
    for name, field in _BASELINE_FLAT_COMPONENT_FIELDS.items():
        if name in statuses:
            continue
        value = record.get(field)
        if value is None:
            value = provenance.get(field)
        if value is not None:
            text = _component_status_text(value)
            if text:
                statuses[name] = text
    return statuses


def _baseline_component_fallbacks(protocol, player_games, order) -> dict:
    """Report baseline fallback + component evidence from the graded store."""
    declaration = protocol.get("baselineComponentFallbacks") or {}
    control_arm = protocol["arms"]["control"]
    buckets: Counter = Counter()
    fallback_reasons: Counter = Counter()
    abstention_reasons: Counter = Counter()
    component_statuses = {name: Counter() for name in _BASELINE_COMPONENT_NAMES}
    records_with_components = 0
    for pg in order:
        item = player_games.get(pg) or {}
        entry = (item.get("arms") or {}).get(control_arm) or {}
        bucket = str(entry.get("bucket") or "missing")
        buckets[bucket] += 1
        record = entry.get("selected")
        if bucket == "fallback":
            fallback = (record or {}).get("fallback")
            if isinstance(fallback, dict):
                fallback_reasons[str(fallback.get("reason")
                                     or fallback.get("source")
                                     or "fallback")] += 1
            else:
                fallback_reasons[str((record or {}).get("reason")
                                     or "fallback")] += 1
        if bucket == "abstained":
            abstention_reasons[str(entry.get("reason") or "abstained")] += 1
        statuses = _record_component_statuses(record)
        if statuses:
            records_with_components += 1
        for name, text in statuses.items():
            component_statuses[name][text] += 1
    components: dict[str, dict] = {}
    for name in _BASELINE_COMPONENT_NAMES:
        counter = component_statuses[name]
        applied = sum(count for status, count in counter.items()
                      if _component_status_applied(status))
        not_applicable = sum(count for status, count in counter.items()
                             if not _component_status_applied(status)
                             and _component_status_not_applicable(status))
        unavailable = sum(count for status, count in counter.items()
                          if not _component_status_applied(status)
                          and not _component_status_not_applicable(status))
        components[name] = {
            "statuses": dict(sorted(counter.items())),
            "applied": int(applied),
            "unavailable": int(unavailable),
            "notApplicable": int(not_applicable),
            "unavailableReasons": {
                status: int(count) for status, count in sorted(counter.items())
                if not _component_status_applied(status)
                and not _component_status_not_applicable(status)},
            "evidenceRecords": int(sum(counter.values())),
            "evidenceAvailable": bool(counter),
        }
    fallback_count = int(buckets.get("fallback", 0))
    return {
        "declared": bool(declaration),
        "arm": control_arm,
        "policy": copy.deepcopy(declaration.get("policy"))
        if declaration else None,
        "componentsDeclared": copy.deepcopy(declaration.get("components"))
        if declaration else None,
        "historicalEvidence": {
            "label": "declared_historical_evidence_not_live_v2_counts",
            "knownFirstPairEvidence": copy.deepcopy(
                declaration.get("knownFirstPairEvidence"))
            if declaration else None,
            "scratchEvidence": copy.deepcopy(
                declaration.get("scratchEvidence")) if declaration else None,
        },
        "liveCounts": copy.deepcopy(declaration.get("successorLiveCounts"))
        if declaration else {"status": "not_declared"},
        "reporting": {
            "basis": "selected baseline records on the full eligible cohort "
                     "in this graded store; extracted from provenance."
                     "fitComponents and record fallback fields",
            "eligibleCases": len(order),
            "buckets": {key: int(buckets.get(key, 0))
                        for key in COVERAGE_BUCKETS if buckets.get(key)},
            "fallbackCount": fallback_count,
            "fallbackReasons": dict(sorted(fallback_reasons.items())),
            "abstainedCount": int(buckets.get("abstained", 0)),
            "abstentionReasons": dict(sorted(abstention_reasons.items())),
            "recordsWithComponentEvidence": int(records_with_components),
            "componentEvidenceAvailable": records_with_components > 0,
            "components": components,
            "fallbackCountMatchesCoverage": True,
        },
        "note": (
            "component counts are extracted per graded store from baseline "
            "records; a store without component evidence reports "
            "evidenceRecords=0 rather than borrowing the historical first-pair "
            "or scratch counts. v2 live counts are pending a fresh-snapshot "
            "capture/grade (data-blocked in this checkout)."),
    }


# ===========================================================================
# Matched metrics, contrasts and uncertainty
# ===========================================================================


def _outcome_mapping(label_package) -> dict:
    """Map playerGameKey -> outcome dict for ``prospective_eval``."""
    outcomes: dict[str, dict] = {}
    for pg, label in label_package["labelsByPlayerGame"].items():
        state = label["outcomeState"]
        payload = {
            "playerGameKey": pg,
            "outcomeState": state,
            "reason": label.get("reason"),
            "revisionId": label.get("revisionId"),
            "knownFrom": label.get("knownFrom"),
        }
        if state == "verified_played":
            fpts = label.get("fpts")
            if fpts is None:
                _, fpts = pc._resolve_box_line(
                    label["boxScore"], pc.PRIMARY_WEIGHTS,
                    context=f"outcome {pg}")
            payload["actualFpts"] = float(fpts)
            payload["fpts"] = float(fpts)
            payload["actualMinutes"] = float(label["minutes"])
            payload["minutes"] = float(label["minutes"])
            payload["boxScore"] = label.get("boxScore")
        outcomes[pg] = payload
    return outcomes


def _metric_subset(cases, forecast_map, outcomes, *, control_arm,
                   candidate_arm, arms, block="all") -> dict:
    """Evaluate one case subset with the shared Task 2 metric formulas."""
    if not cases:
        return {"cases": 0, "pairs": 0, "contrast": None,
                "armMetrics": {}, "commonCounts": {},
                "standalone": {}, "weeks": []}
    prepared = []
    for case in cases:
        item = dict(case)
        item["block"] = block
        prepared.append(item)
    try:
        result = pe.evaluate_forecasts(
            prepared, forecast_map, outcomes, control_arm=control_arm,
            candidate_arms=[candidate_arm], arms=list(arms),
            block_field="block", include_blocks=False)
    except Exception as exc:  # noqa: BLE001 - empty/small subsets
        return {"cases": len(cases), "pairs": 0, "contrast": None,
                "armMetrics": {}, "commonCounts": {},
                "standalone": {}, "weeks": [], "error": str(exc)}
    contrast_key = f"{candidate_arm} - {control_arm}"
    contrast = result["contrasts"].get(contrast_key)
    pair_counts = (result["arms"][candidate_arm]["common"]["counts"]
                   if candidate_arm in result["arms"] else {})
    return {
        "cases": len(cases),
        "pairs": int(pair_counts.get("cases", 0)),
        "pairCounts": pair_counts,
        "contrast": contrast,
        "armMetrics": {
            arm: result["arms"][arm]["common"]["metrics"] for arm in arms
        },
        "standalone": {
            arm: result["arms"][arm]["standalone"] for arm in arms
        },
        "commonCounts": {
            arm: result["arms"][arm]["common"]["counts"] for arm in arms
        },
        "weeks": sorted({pe.iso_week(c["targetDate"]) for c in cases
                         if c.get("targetDate")}),
    }


def _case_block(case: dict, block: str) -> dict:
    return dict(case)


def _player_cluster_sensitivity(pair_cases, forecast_map, outcomes,
                                *, control_arm, candidate_arm,
                                seed=pc.BOOTSTRAP_SEED,
                                replicates=pc.BOOTSTRAP_REPLICATES) -> dict | None:
    """True player-id cluster bootstrap on the matched pair differences."""
    if not pair_cases:
        return None
    arms = [control_arm, candidate_arm]
    actual_fpts = []
    actual_minutes = []
    weights = []
    week_keys = []
    player_keys = []
    per_arm = {arm: {"fpts": [], "minutes": []} for arm in arms}
    for case in pair_cases:
        key = case["caseKey"]
        pg = case["playerGameKey"]
        outcome = outcomes.get(pg) or {}
        if outcome.get("outcomeState") != "verified_played":
            continue
        actual_fpts.append(float(outcome["actualFpts"]))
        actual_minutes.append(float(outcome["actualMinutes"]))
        weights.append(float(case.get("caseWeight", 1.0)))
        week_keys.append(pe.iso_week(case["targetDate"]))
        player_keys.append(str(case["playerId"]))
        for arm in arms:
            record = forecast_map.get(arm, {}).get(key)
            if record is None:
                return None
            norm = pe.normalize_forecast(record)
            per_arm[arm]["fpts"].append(norm["fpts"])
            per_arm[arm]["minutes"].append(norm["minutes"])
    if not actual_fpts:
        return None
    fpts = {arm: np.stack(per_arm[arm]["fpts"]) for arm in arms}
    minutes = {arm: np.stack(per_arm[arm]["minutes"]) for arm in arms}
    actual_fpts = np.asarray(actual_fpts, dtype=np.float64)
    actual_minutes = np.asarray(actual_minutes, dtype=np.float64)
    lf = {}
    lf.update(pe.fpts_flat_metrics(fpts[candidate_arm], actual_fpts))
    lf.update(pe.minutes_flat_metrics(minutes[candidate_arm], actual_minutes))
    rf = {}
    rf.update(pe.fpts_flat_metrics(fpts[control_arm], actual_fpts))
    rf.update(pe.minutes_flat_metrics(minutes[control_arm], actual_minutes))
    diff = {name: lf[name] - rf[name] for name in pe.CONTRAST_METRICS}
    boot = pe.paired_bootstrap(
        diff, np.asarray(weights, dtype=np.float64), week_keys,
        player_keys=player_keys, seed=seed, replicates=replicates)
    return {
        "method": "player-cluster bootstrap over distinct player ids "
                  "(week-block bootstrap reported alongside)",
        "seed": int(seed),
        "replicates": int(replicates),
        "playerCluster": boot["playerCluster"],
        "weekBlock": boot["weekBlock"],
        "playerClusterCount": len(set(player_keys)),
        "cases": len(actual_fpts),
    }


# ===========================================================================
# Strata / cohorts
# ===========================================================================


def _empty_cohorts() -> dict:
    return {}


def _stratum_metrics(stratum_names, protocol, selected, order, labels_by_pg,
                     outcomes, forecast_map, pair_cases, *,
                     control_arm, candidate_arm, arms, cohort_of) -> dict:
    """Matched metrics and coverage for each predeclared stratum."""
    focal = list((protocol.get("strata") or {}).get("focalCohorts") or [])
    subgroup_min = (protocol.get("eligibility") or {}).get(
        "subgroupMinimum") or {"distinctVerifiedPlayedOutcomes": 50,
                               "isoWeeks": 4}
    focal_minima = (protocol.get("eligibility") or {}).get("focalMinima") or {}
    results: dict[str, dict] = {}
    for name in stratum_names:
        members = [pg for pg in order if cohort_of.get(pg, {}).get(name)]
        member_set = set(members)
        if not members:
            results[name] = {
                "definition": (protocol.get("strata", {}).get(
                    "definitions", {}).get(name) or {}).get("definition"),
                "eligibleCases": 0,
                "verifiedPlayedOutcomes": 0,
                "isoWeeks": 0,
                "matchedPairs": 0,
                "sampleMinimum": {"met": False, "reason": "cohort_absent"},
                "status": "not_applicable",
            }
            continue
        played = [pg for pg in members
                  if selected[pg]["outcomeState"] == "verified_played"]
        played_weeks = sorted({
            pe.iso_week(selected[pg]["targetDate"].isoformat())
            for pg in played if selected[pg].get("targetDate") is not None})
        limit = focal_minima.get(name) if name in focal else subgroup_min
        limit = limit or subgroup_min
        min_outcomes = int(limit.get("distinctVerifiedPlayedOutcomes", 50))
        min_weeks = int(limit.get("isoWeeks", 4))
        enough = len(played) >= min_outcomes and len(played_weeks) >= min_weeks
        claim = str(limit.get("claimLevel") or "inferential")
        stratum_cases = [case for case in pair_cases
                         if case["playerGameKey"] in member_set]
        metrics = _metric_subset(
            stratum_cases,
            {arm: {key: value for key, value in forecast_map.get(arm, {}).items()
                   if key in {c["caseKey"] for c in stratum_cases}}
             for arm in arms},
            outcomes, control_arm=control_arm, candidate_arm=candidate_arm,
            arms=arms, block=name)
        coverage = {}
        for arm in arms:
            buckets = Counter(selected[pg]["arms"][arm]["bucket"]
                              for pg in members)
            coverage[arm] = {
                "eligibleCases": len(members),
                "categories": {key: int(buckets.get(key, 0))
                               for key in COVERAGE_BUCKETS},
                "usable": int(sum(buckets.get(k, 0) for k in USABLE_BUCKETS)),
                "covered": int(sum(buckets.get(k, 0) for k in COVERED_BUCKETS)),
                "usableRate": (sum(buckets.get(k, 0) for k in USABLE_BUCKETS)
                               / len(members)) if members else None,
                "coveredRate": (sum(buckets.get(k, 0) for k in COVERED_BUCKETS)
                                / len(members)) if members else None,
            }
        if enough and metrics["pairs"] > 0:
            status = "inferential" if claim == "inferential" else "descriptive"
        elif enough:
            status = "descriptive"
        else:
            status = "descriptive" if claim == "descriptive" else "inconclusive"
        results[name] = {
            "definition": (protocol.get("strata", {}).get(
                "definitions", {}).get(name) or {}).get("definition"),
            "focal": name in focal,
            "eligibleCases": len(members),
            "verifiedPlayedOutcomes": len(played),
            "verifiedDnpOutcomes": sum(
                1 for pg in members
                if selected[pg]["outcomeState"] == "verified_dnp"),
            "isoWeeks": len(played_weeks),
            "weekKeys": played_weeks,
            "matchedPairs": metrics["pairs"],
            "sampleMinimum": {
                "met": bool(enough),
                "minDistinctVerifiedPlayedOutcomes": min_outcomes,
                "minIsoWeeks": min_weeks,
                "claimLevel": claim,
                "observedOutcomes": len(played),
                "observedIsoWeeks": len(played_weeks),
            },
            "status": status,
            "metrics": metrics.get("armMetrics"),
            "contrast": metrics.get("contrast"),
            "coverage": coverage,
        }
    return results


# ===========================================================================
# Episode endpoint (I.2 module; secondary / descriptive)
# ===========================================================================


def _episode_policy(protocol) -> "eg.EpisodePolicy":
    policy = (protocol.get("episodeRule") or {}).get("policy") or {}
    return eg.EpisodePolicy(**policy)


def _outcome_rows_for_episodes(label_package) -> list[dict]:
    rows: list[dict] = []
    for pg, label in sorted(label_package["labelsByPlayerGame"].items()):
        state = label["outcomeState"]
        mapped = {
            "verified_played": "authoritative_played",
            "verified_dnp": "verified_dnp",
            "pending": "pending",
            "missing": "missing",
            "unverified": "missing",
        }.get(state, "missing")
        row = {
            "outcomeId": pg,
            "playerId": label["playerId"],
            "gameId": label["gameId"],
            "targetDate": label["targetDate"],
            "season": label["season"],
            "state": mapped,
            "outcomeState": mapped,
            "labelRevisionId": label.get("revisionId"),
            "labelKnownFrom": label.get("knownFrom"),
        }
        box = label.get("boxScore") or {}
        if state == "verified_played":
            row.update({
                "minutes": label["minutes"],
                "fga": box.get("fga"),
                "fta": box.get("fta"),
                "ast": box.get("ast"),
                "fpts": label["fpts"],
            })
        rows.append(row)
    return rows


def _episode_forecasts(selected, order, arms) -> dict:
    forecasts: dict[str, dict] = {arm: {} for arm in arms}
    for pg in order:
        item = selected[pg]
        case = item["case"]
        for arm in arms:
            entry = item["arms"][arm]
            record = entry.get("selected")
            usable = (entry["bucket"] in USABLE_BUCKETS
                      and record is not None
                      and not entry.get("calibration", {}).get("diagnostic"))
            payload = {"usable": bool(usable)}
            if usable:
                norm = pe.normalize_forecast(record)
                minutes = norm.get("minutes")
                fpts = norm.get("fpts")
                if minutes is not None and fpts is not None:
                    payload["minutesMedian"] = float(np.median(minutes))
                    payload["meanFpts"] = float(np.mean(fpts))
                    payload["minutesDraws"] = [float(v) for v in minutes]
                    payload["fptsDraws"] = [float(v) for v in fpts]
            forecasts[arm][case["caseKey"]] = payload
    return forecasts


def _episode_targets(selected, order) -> list[dict]:
    targets: list[dict] = []
    for pg in order:
        item = selected[pg]
        case = item["case"]
        target_date = item.get("targetDate")
        targets.append({
            "caseId": case["caseKey"],
            "caseKey": case["caseKey"],
            "playerId": case["playerId"],
            "gameId": case["gameId"],
            "targetDate": target_date.isoformat()
            if isinstance(target_date, date) else target_date,
            "origin": case["scheduledOriginUtc"],
            "originDate": case["scheduledOriginUtc"][:10],
            "isH24": True,
            "primaryLead": True,
            "season": case["season"],
        })
    return targets


def _summarise_episode_metrics(metrics: dict) -> dict:
    """Compact summary of ``grade_episode_endpoint`` output."""
    if not isinstance(metrics, dict):
        return {"status": "unavailable", "detail": str(metrics)[:300]}
    summary: dict = {
        "schemaVersion": metrics.get("schemaVersion"),
        "arms": {},
        "byBlock": {},
        "followup": {},
    }
    all_blocks = metrics.get("allBlocks") or {}
    followup = metrics.get("labelDenominators") or {}
    summary["followup"] = {
        "followupEpisodes": followup.get("followupEpisodes"),
        "followupCensoredEpisodes": followup.get("followupCensoredEpisodes"),
        "followupObservedDistribution": followup.get(
            "followupObservedDistribution"),
    }
    for event_type, block in sorted(all_blocks.items()):
        if event_type == "followup" or not isinstance(block, dict):
            continue
        arms_out = {}
        for arm, payload in sorted((block.get("arms") or {}).items()):
            if not isinstance(payload, dict):
                continue
            arms_out[arm] = {
                key: payload.get(key) for key in (
                    "alerts", "usableForecastAlerts", "evaluableAlerts",
                    "falseAlerts", "falseAlertRateAmongEvaluableAlerts",
                    "missedChanges", "missedRateAmongSustained",
                    "sustainedEpisodes", "evaluableSustainedEpisodes",
                    "responseDelay",
                    "byFollowupCompleteness", "forecastCoverage",
                ) if key in payload
            }
        summary["byBlock"][event_type] = {
            "episodes": block.get("episodes"),
            "arms": arms_out,
        }
    return summary


def run_episode_endpoint(protocol, selected, order, label_package,
                         arms, *, episodes=None, targets=None,
                         forecasts=None, outcomes=None, alerts_out_path=None
                         ) -> dict:
    """Run the separately frozen I.2 episode endpoint (descriptive only)."""
    episode_rule = protocol.get("episodeRule") or {}
    policy = _episode_policy(protocol)
    case_targets = targets if targets is not None else _episode_targets(
        selected, order)
    forecasts = forecasts if forecasts is not None else _episode_forecasts(
        selected, order, arms)
    outcomes = outcomes if outcomes is not None else \
        _outcome_rows_for_episodes(label_package)
    episodes = list(episodes or [])
    base = {
        "module": episode_rule.get("module", "model.episode_grade"),
        "schemaVersion": eg.SCHEMA_VERSION,
        "role": "secondary/descriptive; never qualifies an arm for release",
        "decisionRule": copy.deepcopy(episode_rule.get("decisionRule")),
        "policy": eg.policy_dict(policy),
        "episodeCount": len(episodes),
        "caseTargetCount": len(case_targets),
        "outcomeRows": len(outcomes),
    }
    if not episodes:
        return {**base, "status": "no_episodes",
                "reason": "no origin-known role-trigger episodes available "
                          "for the eligible cohort"}
    try:
        # I.2 rule: the eligible targets are the first five distinct H24
        # target dates after the trigger is known, derived by the I.2 module
        # itself from the episode roster and the candidate H24 case targets.
        episode_targets = eg.build_episode_targets(
            episodes, case_targets, policy=policy)
        result = eg.grade_episode_endpoint(
            episodes, episode_targets, forecasts, outcomes, policy=policy,
            arms=list(arms))
    except Exception as exc:  # noqa: BLE001 - endpoint is descriptive
        return {**base, "status": "error",
                "error": f"{type(exc).__name__}: {exc}"[:500]}
    alerts = result.get("alerts") or []
    metrics = result.get("metrics") or {}
    fired = [row for row in alerts
             if isinstance(row, dict) and row.get("alert") is True]
    status_counts = Counter(
        str(row.get("alertStatus") or "unknown")
        for row in alerts if isinstance(row, dict))
    if alerts_out_path is not None:
        try:
            _write_bytes_atomic(
                Path(alerts_out_path),
                _jsonl_bytes([{
                    "episodeKey": row.get("episodeKey"),
                    "arm": row.get("arm"),
                    "eventType": row.get("eventType"),
                    "alert": row.get("alert"),
                    "alertStatus": row.get("alertStatus"),
                    "alertTargetOrdinal": row.get("alertTargetOrdinal"),
                    "alertTargetDate": row.get("alertTargetDate"),
                    "alertMinutesMedian": row.get("alertMinutesMedian"),
                    "alertMeanOpportunity": row.get("alertMeanOpportunity"),
                    "eligibleTargets": row.get("eligibleTargets"),
                    "usableTargets": row.get("usableTargets"),
                } for row in alerts if isinstance(row, dict)]))
        except Exception:  # noqa: BLE001 - auxiliary evidence only
            pass
    return {
        **base,
        "status": "ok",
        "targetCount": len(episode_targets),
        "alertCount": len(fired),
        "alertRosterRows": len(alerts),
        "alertStatusCounts": dict(sorted(status_counts.items())),
        "metrics": _summarise_episode_metrics(metrics),
    }


def _sustained_case_cohorts(episodes, targets, outcomes, policy,
                            base_cohort_of, order) -> dict:
    """Map sustained expansion/contraction episodes to their eligible cases."""
    updates: dict[str, dict] = {pg: {} for pg in order}
    if not episodes:
        return updates
    try:
        outcome_index: dict[str, list[dict]] = defaultdict(list)
        for row in outcomes:
            outcome_index[str(row.get("playerId"))].append(row)
        ordered_targets = sorted(
            [t for t in targets if t.get("isH24")],
            key=lambda t: (str(t.get("targetDate")), str(t.get("origin"))))
        for episode in episodes:
            event_type = ep_event_type(episode)
            if event_type not in ("roleExpansion", "roleContraction"):
                continue
            followup = eg.build_followup_label(
                episode, outcome_index, policy=policy)
            if followup.get("sustained") is not True:
                continue
            trigger_date = str(episode.get("triggerDate"))
            trigger_known = episode.get("triggerKnownAt")
            trigger_game = episode.get("triggerGameId")
            player = str(episode.get("playerId"))
            eligible = []
            seen_dates = set()
            for target in ordered_targets:
                if str(target.get("playerId")) != player:
                    continue
                target_date = str(target.get("targetDate"))
                if target_date <= trigger_date:
                    continue
                if target.get("gameId") and str(target["gameId"]) == str(
                        trigger_game):
                    continue
                if trigger_known and str(target.get("origin")) < str(
                        trigger_known):
                    continue
                if target_date in seen_dates:
                    continue
                seen_dates.add(target_date)
                eligible.append(target)
                if len(eligible) >= policy.max_targets:
                    break
            for target in eligible:
                pg = pc.player_game_key(
                    pp.SEASON, target["gameId"], target["playerId"])
                if pg in updates:
                    key = ("sustainedExpansion"
                           if event_type == "roleExpansion"
                           else "sustainedContraction")
                    updates[pg][key] = True
                    updates[pg]["episodeKey"] = episode.get("episodeKey")
    except Exception:  # noqa: BLE001 - strata are descriptive
        return updates
    return updates


def ep_event_type(episode: dict) -> str:
    event_type = episode.get("eventType") or episode.get("cohort")
    if event_type:
        return str(event_type)
    return eg.episode_event_type(episode)


# ===========================================================================
# Gates
# ===========================================================================


def _pct(value):
    return None if value is None else 100.0 * float(value)


def evaluate_gates(protocol, *, release_eval, matched_eval, coverage_primary,
                   cohort, focal_coverage, comparator_info,
                   episode_summary, release_eligibility=None,
                   leakage=None, accountancy=None) -> dict:
    """Apply the predeclared candidate release gates (never activation)."""
    margins = (protocol.get("metrics") or {}).get("effectMargins") or {}
    minimum = (protocol.get("eligibility") or {}).get("headlineMinimum") or {}
    control_arm = protocol["arms"]["control"]
    candidate_arm = protocol["arms"]["candidate"]
    checks: dict[str, dict] = {}
    release_pairs = int((release_eval or {}).get("pairs") or 0)
    pair_counts = (release_eval or {}).get("pairCounts") or {}
    distinct_outcomes = int(pair_counts.get("distinctOutcomes") or 0)
    iso_weeks = int(pair_counts.get("isoWeeks") or 0)
    min_outcomes = int(minimum.get("distinctVerifiedPlayedOutcomes", 500))
    min_weeks = int(minimum.get("isoWeeks", 8))
    sample_met = (release_pairs > 0 and distinct_outcomes >= min_outcomes
                  and iso_weeks >= min_weeks)
    checks["headlineSampleMinimum"] = {
        "rule": f">= {min_outcomes} distinct verified played outcomes over "
                f">= {min_weeks} ISO weeks",
        "observed": {"distinctVerifiedPlayedOutcomes": distinct_outcomes,
                     "isoWeeks": iso_weeks,
                     "matchedPairs": release_pairs},
        "status": "pass" if sample_met else (
            "pending" if release_pairs == 0 else "fail"),
    }
    contrast = (release_eval or {}).get("contrast") or {}
    point = contrast.get("point") or {}
    boots = ((contrast.get("bootstrap") or {}).get("weekBlock") or {})
    crps_boot = ((boots.get("metrics") or {}).get("fptsCrps") or {})
    relative_improvement = None
    if contrast.get("relativeFptsCrpsPct") is not None:
        relative_improvement = -float(contrast["relativeFptsCrpsPct"]) / 100.0
    crps_ok = bool(
        relative_improvement is not None
        and relative_improvement >= float(
            (margins.get("fptsCrps") or {}).get("minRelativeImprovement", 0.01))
        - 1e-12
        and crps_boot.get("upper95") is not None
        and float(crps_boot["upper95"]) < 0)
    checks["fptsCrpsImprovement"] = {
        "rule": "relative improvement >= 1.0% AND paired 95% week-block "
                "upper bound < 0",
        "observed": {
            "relativeImprovement": relative_improvement,
            "candidateCrps": (
                (release_eval or {}).get("armMetrics", {}).get(
                    candidate_arm, {}) or {}).get("fptsCrps"),
            "baselineCrps": (
                (release_eval or {}).get("armMetrics", {}).get(
                    control_arm, {}) or {}).get("fptsCrps"),
            "pointDifference": point.get("fptsCrps"),
            "upper95": crps_boot.get("upper95"),
            "lower95": crps_boot.get("lower95"),
        },
        "status": "pass" if crps_ok else ("pending" if not release_pairs
                                          else "fail"),
    }
    brier_diff = point.get("meanBrier")
    brier_limit = float((margins.get("meanBrier") or {}).get(
        "maxAbsoluteDeterioration", 0.001))
    brier_ok = brier_diff is not None and float(brier_diff) <= brier_limit + 1e-12
    checks["meanBrierTolerance"] = {
        "rule": "mean strict-threshold Brier deterioration <= +0.001 absolute",
        "observed": {"difference": brier_diff,
                     "candidate": (
                         (release_eval or {}).get("armMetrics", {}).get(
                             candidate_arm, {}) or {}).get("meanBrier"),
                     "baseline": (
                         (release_eval or {}).get("armMetrics", {}).get(
                             control_arm, {}) or {}).get("meanBrier")},
        "status": "pass" if brier_ok else (
            "pending" if not release_pairs else "fail"),
    }
    minutes_point = point.get("minutesMedianMae")
    minutes_rel = None
    cand_minutes = ((release_eval or {}).get("armMetrics", {}).get(
        candidate_arm, {}) or {}).get("minutesMedianMae")
    base_minutes = ((release_eval or {}).get("armMetrics", {}).get(
        control_arm, {}) or {}).get("minutesMedianMae")
    if cand_minutes is not None and base_minutes not in (None, 0):
        minutes_rel = (float(cand_minutes) - float(base_minutes)) / float(
            base_minutes)
    minutes_limit = float((margins.get("minutesMedianMae") or {}).get(
        "maxRelativeDeterioration", 0.005))
    minutes_ok = minutes_rel is not None and minutes_rel <= minutes_limit + 1e-12
    checks["minutesMedianMaeTolerance"] = {
        "rule": "minutes median MAE relative deterioration <= 0.5%",
        "observed": {"relativeDeterioration": minutes_rel,
                     "candidate": cand_minutes,
                     "baseline": base_minutes,
                     "pointDifference": minutes_point},
        "status": "pass" if minutes_ok else (
            "pending" if not release_pairs else "fail"),
    }
    cov_limit = float((margins.get("coverage") or {}).get(
        "maxAbsoluteErrorWorseThanBaselinePp", 2.0)) / 100.0
    cov_checks: dict[str, dict] = {}
    cov_ok = release_pairs > 0
    for arm_key, nominal in (("fptsCoverage50", 0.50),
                             ("fptsCoverage80", 0.80),
                             ("minutesCoverage50", 0.50),
                             ("minutesCoverage80", 0.80)):
        c_arm = ((release_eval or {}).get("armMetrics", {}).get(
            candidate_arm, {}) or {}).get(arm_key)
        b_arm = ((release_eval or {}).get("armMetrics", {}).get(
            control_arm, {}) or {}).get(arm_key)
        if c_arm is None or b_arm is None:
            cov_checks[arm_key] = {"status": "pending", "nominal": nominal,
                                   "candidate": c_arm, "baseline": b_arm}
            cov_ok = False
            continue
        err_arm = abs(float(c_arm) - nominal)
        err_base = abs(float(b_arm) - nominal)
        ok = err_arm <= err_base + cov_limit + 1e-12
        cov_checks[arm_key] = {
            "status": "pass" if ok else "fail",
            "nominal": nominal,
            "candidate": c_arm,
            "baseline": b_arm,
            "candidateError": err_arm,
            "baselineError": err_base,
            "tolerance": cov_limit,
        }
        cov_ok = cov_ok and ok
    checks["intervalCoverageTolerance"] = {
        "rule": "50% and 80% coverage error versus nominal no more than 2 "
                "percentage points worse than baseline (FPTS and minutes)",
        "observed": cov_checks,
        "status": "pass" if cov_ok else (
            "pending" if not release_pairs else "fail"),
    }
    usable_cov = margins.get("usableCoverage") or {}
    overall_min = float(usable_cov.get("overallMinimum", 0.90))
    cov_per_arm = (coverage_primary or {}).get("perArm") or {}
    cand_cov = cov_per_arm.get(candidate_arm) or {}
    base_cov = cov_per_arm.get(control_arm) or {}
    covered_rate = cand_cov.get("releaseEligibleCoveredRate")
    if covered_rate is None:
        covered_rate = cand_cov.get("coveredRate")
    overall_ok = covered_rate is not None and \
        float(covered_rate) >= overall_min - 1e-12
    checks["usableCoverageOverall"] = {
        "rule": "eligible covered rate (issued+fallback+official_zero) >= 90% "
                "of the primary eligible cohort",
        "observed": {
            "candidateCoveredRate": covered_rate,
            "candidateUsableRate": (
                cand_cov.get("releaseEligibleUsableRate")
                if cand_cov.get("releaseEligibleUsableRate") is not None
                else cand_cov.get("usableRate")),
            "baselineCoveredRate": (
                base_cov.get("releaseEligibleCoveredRate")
                if base_cov.get("releaseEligibleCoveredRate") is not None
                else base_cov.get("coveredRate")),
            "candidateCategories": cand_cov.get("categories"),
            "baselineCategories": base_cov.get("categories"),
        },
        "status": "pass" if overall_ok else "fail",
    }
    focal_checks: dict[str, dict] = {}
    focal_ok = True
    for name, info in (focal_coverage or {}).items():
        minimum_met = bool(info.get("sampleMinimumMet"))
        if not minimum_met:
            focal_checks[name] = {
                "status": "inconclusive",
                "reason": "below_predeclared_focal_minimum",
                "sampleMinimumMet": False,
                "observed": info.get("observed"),
                "candidateUsableRate": info.get("candidateUsableRate"),
                "baselineUsableRate": info.get("baselineUsableRate"),
            }
            continue
        c_rate = info.get("candidateUsableRate")
        b_rate = info.get("baselineUsableRate")
        if c_rate is None or b_rate is None:
            focal_checks[name] = {"status": "inconclusive",
                                  "reason": "missing_coverage_rate",
                                  "sampleMinimumMet": True}
            continue
        ok = float(c_rate) >= float(b_rate) - 1e-12
        focal_checks[name] = {
            "status": "pass" if ok else "fail",
            "sampleMinimumMet": True,
            "candidateUsableRate": c_rate,
            "baselineUsableRate": b_rate,
        }
        focal_ok = focal_ok and ok
    focal_status = "pass"
    if any(item["status"] == "fail" for item in focal_checks.values()):
        focal_status = "fail"
    elif any(item["status"] == "inconclusive"
             for item in focal_checks.values()):
        focal_status = "inconclusive"
    checks["usableCoverageFocalCohorts"] = {
        "rule": "candidate usable coverage >= baseline usable coverage in "
                "each focal cohort with an adequate sample",
        "observed": focal_checks,
        "status": focal_status,
    }
    episode_check = {
        "rule": "episode endpoint is secondary and descriptive-only; carried "
                "forward original decision as issued",
        "observed": {
            "status": (episode_summary or {}).get("status"),
            "episodeCount": (episode_summary or {}).get("episodeCount"),
            "alertCount": (episode_summary or {}).get("alertCount"),
        },
        "status": "descriptive",
    }
    checks["episodeEndpoint"] = episode_check
    if release_eligibility is not None:
        package_reasons = list(
            release_eligibility.get("globalReasons") or [])
        bad_slots = {
            slot: list(block.get("reasons") or [])
            for slot, block in (release_eligibility.get("slots") or {}).items()
            if not block.get("eligible")}
        provenance_ok = not package_reasons and not bad_slots
        checks["releaseProvenanceConsistent"] = {
            "rule": "frozen protocol identity/hashes, store manifest and "
                    "record integrity, published slot universe/roster, and "
                    "actual issue/commit timing agree before a pair may be "
                    "release-eligible",
            "observed": {
                "packageReasons": package_reasons,
                "slots": bad_slots,
                "packageEligible": bool(
                    release_eligibility.get("packageEligible")),
                "releaseEligiblePairs": release_pairs,
            },
            "status": "pass" if provenance_ok else "fail",
        }
    if leakage is not None:
        findings = list(leakage.get("findings") or [])
        checks["leakageClean"] = {
            "rule": "no final-label evidence id, label revision id or outcome "
                    "field may appear in forecast records",
            "observed": {
                "checked": bool(leakage.get("checked")),
                "findingCount": len(findings),
                "tokensChecked": leakage.get("tokensChecked"),
            },
            "status": "pass" if (leakage.get("checked") and not findings)
            else "fail",
        }
    if accountancy is not None:
        missed_counts = (accountancy.get("missedSlots") or {}).get(
            "counts") or {}
        captured_counts = {
            "capturedSlots": missed_counts.get("capturedSlots"),
            "capturedEligibleCases": missed_counts.get(
                "capturedEligibleCases"),
        }
        reported = bool(
            accountancy.get("capturedSlots") is not None
            and (accountancy.get("missedSlots") or {}).get("all") is not None
            and (accountancy.get("reconciliation") or {}).get(
                "captureConditionalDenominatorsOnly") is True)
        checks["coverageAccountancy"] = {
            "rule": "missed H24 slots/cases are reported separately in "
                    "coverage.accountancy and never enter capture-conditional "
                    "coverage denominators, matched pairs or release gates",
            "observed": {
                "basis": accountancy.get("basis"),
                "capturedSlots": captured_counts["capturedSlots"],
                "capturedEligibleCases": captured_counts[
                    "capturedEligibleCases"],
                "missedSlots": missed_counts.get("totalMissedSlots"),
                "missedCasesKnownLowerBound": missed_counts.get(
                    "missedCasesKnownLowerBound"),
                "predecessorGapUncapturedSlots": (
                    (accountancy.get("predecessorGap") or {}).get(
                        "counts") or {}).get("uncapturedSlots"),
                "missedSlotsEnterCoverageDenominators": False,
                "missedSlotsEnterGates": False,
            },
            "status": "pass" if reported else "fail",
            "reportingOnly": True,
        }

    comparator_state = (comparator_info or {}).get("valid")
    comparator_reasons = list((comparator_info or {}).get("reasons") or [])
    candidate_reasons = list(
        (comparator_info or {}).get("candidateReasons") or [])
    if comparator_state is False:
        checks["validComparatorAndProvenance"] = {
            "rule": "baseline comparator production-equivalent and valid; "
                    "both arms serving, non-diagnostic; no diagnostic arm may "
                    "qualify release",
            "observed": {"comparatorValid": False,
                         "reasons": comparator_reasons,
                         "candidateReasons": candidate_reasons},
            "status": "fail",
        }
    elif comparator_state is None:
        checks["validComparatorAndProvenance"] = {
            "rule": "baseline comparator production-equivalent and valid; "
                    "both arms serving, non-diagnostic; no diagnostic arm may "
                    "qualify release",
            "observed": {"comparatorValid": None,
                         "reasons": comparator_reasons,
                         "candidateReasons": candidate_reasons,
                         "verifiedPlayedCases": (comparator_info or {}).get(
                             "verifiedPlayedCases")},
            "status": "pending",
        }
    else:
        candidate_release_ok = not candidate_reasons
        checks["validComparatorAndProvenance"] = {
            "rule": "baseline comparator production-equivalent and valid; "
                    "both arms serving, non-diagnostic; no diagnostic arm may "
                    "qualify release",
            "observed": {
                "comparatorValid": True,
                "comparator": comparator_info.get("calibration"),
                "releaseEligiblePairs": release_pairs,
                "candidateReasons": candidate_reasons,
                "candidateReleaseEligible": bool(
                    (comparator_info or {}).get("candidateReleaseEligible")),
            },
            "status": "pass" if (release_pairs > 0 and candidate_release_ok)
            else "pending",
        }

    if comparator_state is False:
        conclusion = "invalid_comparator"
        release_eligible = False
    elif comparator_state is None:
        conclusion = "pending_no_verified_played_outcomes"
        release_eligible = False
    elif release_pairs == 0:
        conclusion = "pending_no_release_eligible_pairs"
        release_eligible = False
    elif not sample_met:
        conclusion = "pending_headline_minimum"
        release_eligible = False
    else:
        failed = [name for name, item in checks.items()
                  if item["status"] == "fail"
                  and not item.get("reportingOnly")]
        pending = [name for name, item in checks.items()
                   if item["status"] in ("pending", "inconclusive")
                   and not item.get("reportingOnly")]
        if failed:
            conclusion = "candidate_fails_gates"
        elif pending:
            conclusion = "inconclusive"
        else:
            conclusion = "candidate_passes_gates_reviewer_decision"
        release_eligible = True
    return {
        "activationAllowed": False,
        "releaseEligible": release_eligible,
        "releaseConclusion": conclusion,
        "reviewerOwnsReleaseDecision": True,
        "comparator": copy.deepcopy(comparator_info),
        "checks": checks,
        "failedChecks": [name for name, item in checks.items()
                         if item["status"] == "fail"
                         and not item.get("reportingOnly")],
        "pendingChecks": [name for name, item in checks.items()
                          if item["status"] in ("pending", "inconclusive")
                          and not item.get("reportingOnly")],
    }


# ===========================================================================
# Focal coverage and comparator analysis
# ===========================================================================


def _focal_coverage(protocol, selected, order, cohort_of) -> dict:
    focal = list((protocol.get("strata") or {}).get("focalCohorts") or [])
    focal_minima = (protocol.get("eligibility") or {}).get("focalMinima") or {}
    control_arm = protocol["arms"]["control"]
    candidate_arm = protocol["arms"]["candidate"]
    out: dict[str, dict] = {}
    for name in focal:
        members = [pg for pg in order if cohort_of.get(pg, {}).get(name)
                   and selected[pg].get("exclusion") is None]
        played_weeks = sorted({
            pe.iso_week(selected[pg]["targetDate"].isoformat())
            for pg in members
            if selected[pg]["outcomeState"] == "verified_played"
            and selected[pg].get("targetDate") is not None})
        played = sum(1 for pg in members
                     if selected[pg]["outcomeState"] == "verified_played")
        limit = focal_minima.get(name) or {}
        min_outcomes = int(limit.get("distinctVerifiedPlayedOutcomes", 50))
        min_weeks = int(limit.get("isoWeeks", 4))
        rates = {}
        for arm in (control_arm, candidate_arm):
            buckets = Counter(selected[pg]["arms"][arm]["bucket"]
                              for pg in members)
            usable = sum(buckets.get(k, 0) for k in USABLE_BUCKETS)
            covered = sum(buckets.get(k, 0) for k in COVERED_BUCKETS)
            rates[arm] = {
                "eligible": len(members),
                "usable": usable,
                "covered": covered,
                "usableRate": (usable / len(members)) if members else None,
                "coveredRate": (covered / len(members)) if members else None,
                "categories": {key: int(buckets.get(key, 0))
                               for key in COVERAGE_BUCKETS},
            }
        out[name] = {
            "eligibleCases": len(members),
            "verifiedPlayedOutcomes": played,
            "isoWeeks": len(played_weeks),
            "sampleMinimumMet": bool(
                played >= min_outcomes and len(played_weeks) >= min_weeks),
            "predeclaredMinimum": {"distinctVerifiedPlayedOutcomes":
                                   min_outcomes, "isoWeeks": min_weeks,
                                   "claimLevel": limit.get("claimLevel")},
            "observed": {"verifiedPlayedOutcomes": played,
                         "isoWeeks": len(played_weeks)},
            "candidateUsableRate": rates[candidate_arm]["usableRate"],
            "baselineUsableRate": rates[control_arm]["usableRate"],
            "candidateCoveredRate": rates[candidate_arm]["coveredRate"],
            "baselineCoveredRate": rates[control_arm]["coveredRate"],
            "perArm": rates,
        }
    return out


def _comparator_analysis(protocol, selected, order, arms) -> dict:
    """Validate the baseline comparator and candidate provenance."""
    control_arm = protocol["arms"]["control"]
    candidate_arm = protocol["arms"]["candidate"]
    reasons: list[str] = []
    baseline_used = 0
    baseline_valid = 0
    baseline_invalid: Counter = Counter()
    baseline_kinds: Counter = Counter()
    baseline_classifications: Counter = Counter()
    candidate_used = 0
    candidate_valid = 0
    candidate_invalid: Counter = Counter()
    candidate_classifications: Counter = Counter()
    for pg in order:
        item = selected[pg]
        if item.get("exclusion") is not None:
            continue
        played = item["outcomeState"] == "verified_played"
        if not played:
            continue
        for arm in (control_arm, candidate_arm):
            entry = item["arms"][arm]
            if entry["bucket"] not in USABLE_BUCKETS:
                continue
            calibration = entry.get("calibration") or {}
            if arm == control_arm:
                baseline_used += 1
                baseline_kinds[str(calibration.get("provenanceKind"))] += 1
                baseline_classifications[str(
                    calibration.get("classification"))] += 1
                if calibration.get("releaseEligible"):
                    baseline_valid += 1
                else:
                    baseline_invalid[",".join(
                        calibration.get("reasons") or ["invalid"])] += 1
            else:
                candidate_used += 1
                candidate_classifications[str(
                    calibration.get("classification"))] += 1
                if calibration.get("releaseEligible"):
                    candidate_valid += 1
                else:
                    candidate_invalid[",".join(
                        calibration.get("reasons") or ["invalid"])] += 1
    candidate_reasons: list[str] = []
    if candidate_used == 0:
        candidate_reasons.append(
            "no_candidate_usable_forecasts_on_verified_played_cases")
    if candidate_invalid:
        for key, count in sorted(candidate_invalid.items()):
            candidate_reasons.append(f"candidate_release_invalid:{key} "
                                     f"(n={count})")
    verified_played_cases = baseline_used + sum(
        1 for pg in order
        if selected[pg].get("exclusion") is None
        and selected[pg]["outcomeState"] == "verified_played"
        and selected[pg]["arms"][control_arm]["bucket"] not in USABLE_BUCKETS)
    # Comparator validity: None while no verified played outcome has been
    # resolved (pre-final / pending state); False when the baseline comparator
    # is missing or its provenance/calibration is not production-equivalent;
    # candidate coverage/calibration issues are tracked separately.
    if verified_played_cases == 0:
        valid = None
        reasons = ["no_verified_played_outcomes_yet"]
    elif baseline_used == 0:
        valid = False
        reasons = ["no_baseline_usable_forecasts_on_verified_played_cases"]
    else:
        valid = not baseline_invalid
        if baseline_invalid:
            for key, count in sorted(baseline_invalid.items()):
                reasons.append(
                    f"baseline_invalid_calibration:{key} (n={count})")
    return {
        "valid": valid,
        "reasons": reasons,
        "candidateReasons": candidate_reasons,
        "verifiedPlayedCases": verified_played_cases,
        "baseline": {
            "arm": control_arm,
            "usableOnVerifiedPlayed": baseline_used,
            "releaseEligible": baseline_valid,
            "invalidReasons": dict(sorted(baseline_invalid.items())),
            "provenanceKinds": dict(sorted(baseline_kinds.items())),
            "calibrationClassifications": dict(sorted(
                baseline_classifications.items())),
        },
        "candidate": {
            "arm": candidate_arm,
            "usableOnVerifiedPlayed": candidate_used,
            "releaseEligible": candidate_valid,
            "invalidReasons": dict(sorted(candidate_invalid.items())),
            "calibrationClassifications": dict(sorted(
                candidate_classifications.items())),
        },
        "candidateReleaseEligible": candidate_valid == candidate_used
        and candidate_used > 0,
        "calibration": {
            "baselineClassifications": dict(sorted(
                baseline_classifications.items())),
            "candidateClassifications": dict(sorted(
                candidate_classifications.items())),
        },
    }


# ===========================================================================
# Grade orchestration
# ===========================================================================


def _counts_by_game(selected, order) -> dict:
    games: dict[str, dict] = {}
    for pg in order:
        item = selected[pg]
        case = item["case"]
        game_id = case["gameId"]
        bucket = games.setdefault(game_id, {
            "gameId": game_id,
            "targetDate": item["targetDate"].isoformat()
            if isinstance(item["targetDate"], date) else item["targetDate"],
            "originSlot": item["originSlot"],
            "originKnownTipoffUtc": item["originKnownTipoffUtc"],
            "eligibleCases": 0,
            "excludedCases": 0,
            "outcomeStates": Counter(),
        })
        bucket["eligibleCases"] += 1
        if item.get("exclusion") is not None:
            bucket["excludedCases"] += 1
        bucket["outcomeStates"][item["outcomeState"]] += 1
    for game in games.values():
        game["outcomeStates"] = dict(sorted(
            (state, int(count)) for state, count in
            game["outcomeStates"].items()))
    return games


def run_grade(*, protocol, capture_inputs, label_package, cohorts=None,
              episodes=None, targets=None, episode_forecasts=None,
              episode_outcomes=None, generated_at_utc=None,
              protocol_sha256=None, command=None, source_root=None) -> dict:
    """Compute the full scorecard for one store / label-package pair.

    Pure computation: no files are written.  ``cohorts`` maps playerGameKey to
    origin-known cohort flags; when absent, all cohorts are empty and strata
    are reported as not applicable.
    """
    generated_at = generated_at_utc or pc.utc_now()
    arms = [protocol["arms"]["control"], protocol["arms"]["candidate"]]
    control_arm, candidate_arm = arms
    selected = select_h24(protocol, capture_inputs, label_package)
    player_games = selected["playerGames"]
    order = selected["order"]
    outcomes = _outcome_mapping(label_package)
    leakage = check_no_label_leakage(capture_inputs["records"],
                                     label_package["labels"])
    protocol_check = check_protocol_consistency(
        protocol, capture_inputs, protocol_sha256=protocol_sha256)
    release_block = _release_eligibility(
        protocol, capture_inputs, selected, protocol_check, leakage)
    release_block["denied"] = _apply_release_eligibility(
        selected, release_block, protocol)

    cohort_of = cohorts or {}
    # Full eligible cohort and primary eligible cohort.
    fec_order = [pg for pg in order if pg in player_games]
    psc_order = [pg for pg in fec_order
                 if player_games[pg].get("exclusion") is None]
    psc_set = set(psc_order)
    outside = selected["outsideCohort"]
    secondary_cases = [case for case in capture_inputs["cases"]
                       if case["slotName"] in (protocol.get("h24", {}).get(
                           "secondaryLeadWindows") or {})]
    excluded_rows = [{
        "playerGameKey": pg,
        "caseKey": player_games[pg]["caseKey"],
        "originSlot": player_games[pg]["originSlot"],
        "targetDate": player_games[pg]["targetDate"].isoformat()
        if isinstance(player_games[pg]["targetDate"], date)
        else player_games[pg]["targetDate"],
        "outcomeState": player_games[pg]["outcomeState"],
        "code": player_games[pg]["exclusion"]["code"],
        "detail": player_games[pg]["exclusion"].get("detail"),
    } for pg in fec_order if player_games[pg].get("exclusion") is not None]
    exclusion_counts = Counter(row["code"] for row in excluded_rows)

    def _state_of(pg):
        return player_games[pg]["outcomeState"]

    full_coverage = _coverage_block(
        player_games, fec_order, arms,
        outcome_state_of={pg: _state_of(pg) for pg in fec_order}, label_of={})
    primary_coverage = _coverage_block(
        player_games, psc_order, arms,
        outcome_state_of={pg: _state_of(pg) for pg in psc_order}, label_of={})
    successor = _is_successor_protocol(protocol)
    accountancy = None
    if successor and protocol.get("coverageAccountancy"):
        accountancy = _coverage_accountancy(
            protocol, capture_inputs, label_package,
            full_eligible_cases=len(fec_order),
            primary_eligible_cases=len(psc_order))
    baseline_fallbacks = None
    if successor and protocol.get("baselineComponentFallbacks"):
        baseline_fallbacks = _baseline_component_fallbacks(
            protocol, player_games, fec_order)

    # Usable eligible forecasts at the selected origin (dry-run and release).
    forecast_map: dict[str, dict] = {arm: {} for arm in arms}
    pair_cases_any: list[dict] = []
    pair_cases_release: list[dict] = []
    for pg in psc_order:
        item = player_games[pg]
        if item["outcomeState"] != "verified_played":
            continue
        case = item["case"]
        usable = {arm: item["arms"][arm]["bucket"] in USABLE_BUCKETS
                  for arm in arms}
        release = {arm: (usable[arm]
                         and item["arms"][arm].get("releaseEligible"))
                   for arm in arms}
        case_payload = {
            "caseKey": case["caseKey"],
            "playerGameKey": pg,
            "playerId": case["playerId"],
            "gameId": case["gameId"],
            "season": case["season"],
            "targetDate": item["targetDate"].isoformat()
            if isinstance(item["targetDate"], date) else item["targetDate"],
            "caseWeight": 1.0,
            "scheduledOriginUtc": case["scheduledOriginUtc"],
            "originSlot": case["originSlot"],
            "slotName": case["slotName"],
            "block": pe.iso_week(
                item["targetDate"].isoformat()
                if isinstance(item["targetDate"], date)
                else item["targetDate"]),
        }
        if all(usable.values()):
            pair_cases_any.append(case_payload)
            for arm in arms:
                forecast_map[arm][case["caseKey"]] = item["arms"][arm][
                    "selected"]
        if all(release.values()):
            pair_cases_release.append(case_payload)

    def _usables_only_map(pair_cases):
        keys = {c["caseKey"] for c in pair_cases}
        mapping = {arm: {} for arm in arms}
        for pg in psc_order:
            item = player_games[pg]
            case = item["case"]
            if case["caseKey"] not in keys:
                continue
            for arm in arms:
                entry = item["arms"][arm]
                if entry["bucket"] in USABLE_BUCKETS and \
                        entry["selected"] is not None:
                    mapping[arm][case["caseKey"]] = entry["selected"]
        return mapping

    def _all_psc_cases():
        cases = []
        for pg in psc_order:
            item = player_games[pg]
            case = item["case"]
            target = item["targetDate"]
            cases.append({
                "caseKey": case["caseKey"],
                "playerGameKey": pg,
                "playerId": case["playerId"],
                "gameId": case["gameId"],
                "season": case["season"],
                "targetDate": target.isoformat()
                if isinstance(target, date) else target,
                "caseWeight": 1.0,
                "scheduledOriginUtc": case["scheduledOriginUtc"],
                "originSlot": case["originSlot"],
                "slotName": case["slotName"],
                "block": pe.iso_week(
                    target.isoformat() if isinstance(target, date) else target),
            })
        return cases

    psc_cases = _all_psc_cases()
    matched_eval = _metric_subset(
        psc_cases, _usables_only_map(psc_cases), outcomes,
        control_arm=control_arm, candidate_arm=candidate_arm,
        arms=arms, block="matched")
    matched_eval["pairs"] = int((matched_eval.get("pairCounts") or {}).get(
        "cases", 0))
    matched_eval["explicitPairs"] = len(pair_cases_any)
    release_eval = _metric_subset(
        pair_cases_release, _usables_only_map(pair_cases_release), outcomes,
        control_arm=control_arm, candidate_arm=candidate_arm,
        arms=arms, block="release")
    release_eval["pairs"] = int((release_eval.get("pairCounts") or {}).get(
        "cases", 0))
    release_eval["explicitPairs"] = len(pair_cases_release)
    # True player-cluster sensitivity: release pairs when available, else the
    # dry-run matched pairs.
    sensitivity_cases = pair_cases_release or pair_cases_any
    sensitivity_map = _usables_only_map(sensitivity_cases)
    player_cluster = _player_cluster_sensitivity(
        sensitivity_cases, sensitivity_map, outcomes,
        control_arm=control_arm, candidate_arm=candidate_arm)
    sensitivity_basis = ("release" if pair_cases_release
                         else "matched_dry_run")

    comparator_info = _comparator_analysis(protocol, player_games, psc_order,
                                           arms)
    focal_coverage = _focal_coverage(protocol, player_games, psc_order,
                                     cohort_of)

    # Strata: predeclared focal + secondary + controls.
    strata_names = ["debut", "firstAppearances", "injuryReturn",
                    "roleExpansion", "roleContraction", "sustainedExpansion",
                    "sustainedContraction", "stableRole", "debutOrNoPriorPlayed"]
    for control in ("oneGameSpike", "overtimeTrigger", "hotShootingTrigger",
                    "teammateAbsenceOpening"):
        strata_names.append(control)
    stratum_cases = pair_cases_release or pair_cases_any
    stratum_forecasts = _usables_only_map(stratum_cases)
    strata = _stratum_metrics(
        strata_names, protocol, player_games, psc_order,
        label_package["labelsByPlayerGame"], outcomes, stratum_forecasts,
        stratum_cases, control_arm=control_arm, candidate_arm=candidate_arm,
        arms=arms, cohort_of=cohort_of)

    # Episode endpoint (secondary, descriptive).
    episode_summary = run_episode_endpoint(
        protocol, player_games, psc_order, label_package, arms,
        episodes=episodes, targets=targets, forecasts=episode_forecasts,
        outcomes=episode_outcomes)

    # Sustained expansion/contraction strata: fill from follow-up labels when
    # the module was available, never overriding origin-known cohort flags.
    if episodes:
        try:
            policy = _episode_policy(protocol)
            ep_outcomes = episode_outcomes if episode_outcomes is not None else \
                _outcome_rows_for_episodes(label_package)
            ep_targets = targets if targets is not None else \
                _episode_targets(player_games, psc_order)
            sustained = _sustained_case_cohorts(
                episodes, ep_targets, ep_outcomes, policy, cohort_of,
                psc_order)
            for pg, flags in sustained.items():
                if pg in cohort_of and flags:
                    cohort_of[pg] = {**cohort_of[pg], **flags}
            strata = _stratum_metrics(
                strata_names, protocol, player_games, psc_order,
                label_package["labelsByPlayerGame"], outcomes,
                stratum_forecasts, stratum_cases,
                control_arm=control_arm, candidate_arm=candidate_arm,
                arms=arms, cohort_of=cohort_of)
        except Exception:  # noqa: BLE001 - sustained strata descriptive
            pass

    episode_for_gate = episode_summary
    gates = evaluate_gates(
        protocol, release_eval=release_eval, matched_eval=matched_eval,
        coverage_primary=primary_coverage, cohort={
            "fullEligible": full_coverage,
            "primaryEligible": primary_coverage},
        focal_coverage=focal_coverage, comparator_info=comparator_info,
        episode_summary=episode_for_gate,
        release_eligibility=release_block, leakage=leakage,
        accountancy=accountancy)

    # Secondary-window audit (outside primary aggregates).
    secondary_audit = {
        "caseCount": len(secondary_cases),
        "bySlot": dict(sorted(Counter(
            case["slotName"] for case in secondary_cases).items())),
        "note": "secondary lead windows are reported here only; they never "
                "enter H24 coverage, matched performance or gates",
    }

    # Diagnostic comparators: non-primary arms or primary arms with
    # diagnostic provenance are reported but never qualify release.
    diagnostic: dict[str, dict] = {}
    for arm in arms:
        categories = Counter(player_games[pg]["arms"][arm]["bucket"]
                             for pg in psc_order)
        diagnostic[arm] = {
            "protocolArm": True,
            "releaseEligible": bool(
                categories.get("issued", 0) + categories.get("fallback", 0)
                == comparator_info["baseline" if arm == control_arm
                                   else "candidate"]["usableOnVerifiedPlayed"]
                and comparator_info["baseline" if arm == control_arm
                                    else "candidate"]["releaseEligible"]
                == comparator_info["baseline" if arm == control_arm
                                    else "candidate"]["usableOnVerifiedPlayed"]
                and comparator_info["baseline" if arm == control_arm
                                    else "candidate"]["usableOnVerifiedPlayed"]
                > 0),
            "categoriesOnPrimary": {key: int(categories.get(key, 0))
                                    for key in COVERAGE_BUCKETS},
            "qualifiesForRelease": False,
        }
    for arm in selected["extraArms"]:
        categories = Counter(
            player_games[pg]["extraArms"].get(arm, {}).get("bucket", "missing")
            for pg in psc_order)
        diagnostic[arm] = {
            "protocolArm": False,
            "releaseEligible": False,
            "categoriesOnPrimary": {key: int(categories.get(key, 0))
                                    for key in COVERAGE_BUCKETS},
            "qualifiesForRelease": False,
            "note": "non-protocol / diagnostic arm; excluded from primary "
                    "matched performance and release qualification",
        }

    # Origin counts summary.
    origin_counts = {
        "records": selected["originCounts"]["records"],
        "extraArms": selected["originCounts"]["extraArms"],
        "originsSeen": dict(sorted(selected["originCounts"][
            "originsSeen"].items())),
        "selectedOrigins": dict(sorted(selected["originCounts"][
            "selectedOrigins"].items())),
        "supersededOrigins": dict(sorted(selected["originCounts"][
            "supersededOrigins"].items())),
        "byArm": {arm: dict(sorted(counter.items()))
                  for arm, counter in selected["originCounts"]["byArm"].items()},
        "ineligibleRecordsByReason": {
            arm: dict(sorted(Counter(
                reason for pg in fec_order
                for reason in (player_games[pg]["arms"][arm].get(
                    "ineligibleReasons") or [])).items()))
            for arm in arms
        },
        "selectedOriginCases": len(fec_order),
        "supersededCaseCount": sum(
            1 for pg in fec_order if player_games[pg].get("supersededCases")),
    }

    grader_info = {
        "module": "model.pretip_grade",
        "schemaVersion": GRADE_SCHEMA_VERSION,
        "sourceSha256": grader_source_sha256(),
        "note": "post-freeze grader patches change sourceSha256 and therefore "
                "gradeKey; the frozen protocol bytes and rules are unchanged",
    }
    scorecard = {
        "schemaVersion": GRADE_SCHEMA_VERSION,
        "generatedAtUtc": generated_at,
        "grader": grader_info,
        "study": {
            "protocolId": protocol["protocol"]["id"],
            "protocolVersion": protocol["protocol"]["version"],
            "protocolPart": protocol["protocol"].get("part"),
            "protocolStatus": protocol["protocol"]["status"],
            "protocolFrozenAtUtc": protocol["protocol"].get("frozenAtUtc"),
            "protocolRulesSha256": protocol["rulesSha256"],
            "protocolSha256": protocol_sha256,
            "season": protocol["season"],
            "seasonType": protocol["seasonType"],
            "stopDate": protocol["stopDate"],
            "arms": {"control": control_arm, "candidate": candidate_arm},
            "activationAllowed": False,
            "evidenceKind": "prospective_h24"
            if protocol["protocol"]["status"] == "frozen"
            else "dry_run_draft_protocol",
            "diagnosticComparatorRule": protocol["gates"][
                "diagnosticComparatorRule"],
            "releaseEligible": bool(gates["releaseEligible"]),
            "releaseConclusion": gates["releaseConclusion"],
        },
        "inputs": {
            "store": {
                "storeDir": capture_inputs["store"].get("storeDir"),
                "manifestSha256": capture_inputs["manifestSha256"],
                "recordsSha256": capture_inputs["recordsSha256"],
                "recordCount": len(capture_inputs["records"]),
                "protocol": capture_inputs["manifest"].get("protocol"),
            },
            "universe": {
                "source": capture_inputs["universe"].get("source"),
                "sha256": capture_inputs["universe"].get("sha256"),
                "rowCount": capture_inputs["universe"].get("rowCount"),
                "caseCount": capture_inputs["universe"].get("caseCount"),
                "notInUniverse": capture_inputs["universe"].get(
                    "notInUniverse"),
            },
            "captureManifest": {
                "path": capture_inputs.get("captureManifest") and
                str(capture_inputs.get("captureManifestPath") or ""),
                "sha256": capture_inputs.get("captureManifestSha256"),
            },
            "labels": {
                "directory": label_package["directory"],
                "labelRevisionKey": label_package["labelRevisionKey"],
                "labelRevisionIds": label_package["labelRevisionIds"],
                "labelsSha256": label_package["labelsSha256"],
                "manifestSha256": label_package["manifestSha256"],
                "labelCount": label_package["labelCount"],
            },
            "cohorts": {
                "source": (cohorts or {}).get("__source__", "none"),
                "sha256": (cohorts or {}).get("__sha256__"),
                "caseCount": len([pg for pg in cohort_of
                                  if pg in player_games]),
            },
            "protocolCheck": protocol_check,
            "warnings": list(capture_inputs.get("warnings") or []),
        },
        "leakage": leakage,
        "releaseEligibility": {
            key: value for key, value in release_block.items()
            if key != "denied" and key != "slots"
        } | {
            "slots": {
                slot: {key: value for key, value in block.items()
                       if key != "_entry"}
                for slot, block in (release_block.get("slots") or {}).items()
            },
            "denied": release_block.get("denied") or {},
        },
        "cohort": {
            "fullEligible": {
                "distinctOutcomes": full_coverage["distinctOutcomes"],
                "eligibleCases": full_coverage["eligibleCases"],
                "isoWeeks": full_coverage["isoWeeks"],
                "weekKeys": full_coverage["weekKeys"],
                "outcomeStates": full_coverage["outcomeStates"],
                "games": _counts_by_game(player_games, fec_order),
            },
            "primaryEligible": {
                "distinctOutcomes": primary_coverage["distinctOutcomes"],
                "eligibleCases": primary_coverage["eligibleCases"],
                "isoWeeks": primary_coverage["isoWeeks"],
                "weekKeys": primary_coverage["weekKeys"],
                "outcomeStates": primary_coverage["outcomeStates"],
                "verifiedPlayedOutcomes": sum(
                    1 for pg in psc_order
                    if player_games[pg]["outcomeState"] == "verified_played"),
                "games": _counts_by_game(player_games, psc_order),
            },
            "excluded": {
                "count": len(excluded_rows),
                "byReason": dict(sorted(exclusion_counts.items())),
                "cases": excluded_rows,
            },
            "outsideCohort": {
                "count": len(outside),
                "byReason": dict(sorted(Counter(
                    row["reason"] for row in outside).items())),
                "cases": outside,
            },
            "secondaryWindows": secondary_audit,
            "originCounts": origin_counts,
        },
        "coverage": {
            "fullEligible": full_coverage,
            "primaryEligible": primary_coverage,
        },
        "matched": {
            "basis": "usable (issued or fallback) eligible forecasts from both "
                     "arms on common verified_played outcomes in the primary "
                     "eligible cohort",
            "pairs": matched_eval["pairs"],
            "explicitPairs": matched_eval.get("explicitPairs"),
            "pairCounts": matched_eval["pairCounts"],
            "releaseEligiblePairs": release_eval["pairs"],
            "releaseExplicitPairs": release_eval.get("explicitPairs"),
            "releaseEligible": bool(release_eval["pairs"] > 0),
            "armMetrics": matched_eval.get("armMetrics"),
            "contrast": matched_eval.get("contrast"),
            "standalone": matched_eval.get("standalone"),
            "byWeek": matched_eval.get("byWeek"),
            "releaseArmMetrics": release_eval.get("armMetrics"),
            "releaseContrast": release_eval.get("contrast"),
            "releaseStandalone": release_eval.get("standalone"),
            "releaseByWeek": release_eval.get("byWeek"),
            "playerClusterSensitivity": {
                "basis": sensitivity_basis,
                **(player_cluster or {"available": False}),
            },
            "counterfactualOfficialZeroPolicy": _official_zero_policy_table(
                player_games, psc_order, arms),
        },
        "gates": gates,
        "strata": {
            "focalCohorts": list((protocol.get("strata") or {}).get(
                "focalCohorts") or []),
            "focalCoverage": focal_coverage,
            "byStratum": strata,
        },
        "episodes": episode_summary,
        "diagnosticComparators": diagnostic,
        "notes": [
            "activationAllowed=false: prospective evidence never activates a "
            "model; reviewer owns release decision",
            "diagnostic / fixture / retrospective_diagnostic provenance "
            "cannot qualify an arm for release",
            "official zeros are policy results reported separately; matched "
            "conditional accuracy uses issued and fallback usable forecasts",
            "secondary lead windows (H3/H48) stay outside H24 primary "
            "aggregates",
        ],
    }
    if successor:
        scorecard["study"].update({
            "firstEligibleSlotUtc": protocol.get("firstEligibleSlotUtc"),
            "coverageBasis": "capture_conditional",
            "storeVersion": (protocol.get("store") or {}).get("storeVersion"),
            "captureRoot": (protocol.get("store") or {}).get("captureRoot"),
            "fitCutoffPolicy": copy.deepcopy(release_block.get(
                "fitCutoffPolicy")),
            "missedSlotsPolicy": (
                "missed H24 slots/cases in the declared study window are "
                "reported separately under coverage.accountancy and never "
                "enter capture-conditional coverage denominators, matched "
                "pairs or release gates"),
        })
        if accountancy is not None:
            scorecard["coverage"]["accountancy"] = accountancy
        if baseline_fallbacks is not None:
            scorecard["baselineComponentFallbacks"] = baseline_fallbacks
    return scorecard


def _official_zero_policy_table(player_games, order, arms) -> dict:
    out: dict[str, dict] = {}
    for arm in arms:
        table = Counter()
        actual_on_played = []
        for pg in order:
            item = player_games[pg]
            entry = item["arms"][arm]
            if entry["bucket"] != "official_zero":
                continue
            state = item["outcomeState"]
            table[f"on_{state}"] += 1
            if state == "verified_played":
                label = item.get("label") or {}
                fpts = label.get("fpts")
                if fpts is None and label.get("boxScore"):
                    _, fpts = pc._resolve_box_line(
                        label["boxScore"], pc.PRIMARY_WEIGHTS,
                        context=f"official-zero outcome {pg}")
                actual_on_played.append(float(fpts or 0.0))
        on_played = table.get("on_verified_played", 0)
        on_dnp = table.get("on_verified_dnp", 0)
        out[arm] = {
            "officialZeroCases": sum(table.values()),
            "byOutcomeState": dict(sorted(table.items())),
            "onVerifiedPlayed": on_played,
            "onVerifiedDnp": on_dnp,
            "policyErrorRateOnVerifiedPlayed": (
                on_played / (on_played + on_dnp))
            if (on_played + on_dnp) else None,
            "meanActualFptsOnVerifiedPlayed": (
                float(np.mean(actual_on_played)) if actual_on_played else None),
            "excludedFromMatchedConditionalAccuracy": True,
        }
    return out


# ===========================================================================
# Cohorts from origin-known DB evidence
# ===========================================================================


def derive_cohorts(db_path, cases, *, as_of=None, bios_dir=None,
                   labels=None, protocol=None) -> dict:
    """Derive origin-known cohort flags from DB verified appearances.

    All cohort evidence is origin-known: verified appearances whose
    ``known_from`` is not after the H24 origin slot (and games before the
    target date); no post-origin or outcome information is used for the
    cohort flags.  Bio first-season evidence (Task 2 archived NBA.com bios)
    verifies career starts / true rookies.
    """
    as_of_dt = _utc(as_of or pc.utc_now())
    db = _open_ro(db_path)
    cohorts: dict[str, dict] = {}
    try:
        schedule = _schedule_index(db, as_of_dt)
        bios, _manifest, bio_coverage = oc.load_bios(
            bios_dir or DEFAULT_BIOS_DIR)
        # Load per-player appearance evidence once.
        players = sorted({str(case["playerId"]) for case in cases})
        histories: dict[str, list[dict]] = defaultdict(list)
        known_from_by_game: dict[tuple[str, str], str] = {}
        for chunk in _chunks(players, 200):
            marks = ",".join("?" for _ in chunk)
            appearances = {}
            for row in db.execute(
                    f"select game, player, date, body, known_from from "
                    f"appearances where player in ({marks})", chunk):
                appearances[(row["game"], row["player"])] = dict(row)
            revisions: dict[tuple[str, str], list[dict]] = defaultdict(list)
            if _table_exists(db, "appearance_revisions"):
                for row in db.execute(
                        f"select game, player, known_from, known_until, body "
                        f"from appearance_revisions where player in ({marks})",
                        chunk):
                    revisions[(row["game"], row["player"])].append(dict(row))
            for key, app in appearances.items():
                revs = revisions.get(key) or []
                body, known = _history_appearance(revs, app, as_of_dt)
                if not isinstance(body, dict):
                    continue
                body = dict(body)
                body["known_from"] = known
                histories[key[1]].append(body)
                known_from_by_game[(key[0], key[1])] = known
        # Game metadata and verified DNPs for previous-team-game detection.
        game_info: dict[str, dict] = {}
        for game_id, entry in schedule.items():
            game = entry["game"]
            game_info[game_id] = {
                "date": str(game.get("date") or ""),
                "tipoff": _db_iso(game.get("tipoff")),
                "homeTeamId": str(game.get("homeTeamId") or ""),
                "awayTeamId": str(game.get("awayTeamId") or ""),
                "teams": [str(game.get("homeTeamId") or ""),
                          str(game.get("awayTeamId") or "")],
            }
        # Team membership per player from their latest origin-known appearance.
        for player in players:
            rows = sorted(histories.get(player) or [],
                          key=lambda r: (str(r.get("date") or ""),
                                         str(r.get("game") or "")))
            histories[player] = rows
            if not rows:
                continue
            latest_team = None
            for row in rows:
                team = row.get("team")
                if team:
                    latest_team = str(team)
            for row in rows:
                row["_team"] = latest_team
        # Previous team game verified DNP evidence for (player, target game).
        team_games: dict[str, list[dict]] = defaultdict(list)
        for game_id, info in game_info.items():
            if not info["date"]:
                continue
            for team in info["teams"]:
                if team:
                    team_games[team].append({
                        "gameId": game_id, "date": info["date"],
                        "tipoff": info["tipoff"] or ""})
        for team in team_games:
            team_games[team].sort(key=lambda item: (item["date"],
                                                    item["tipoff"],
                                                    item["gameId"]))
        # Verified DNP per (game, player) visible as-of (final player coverage).
        dnp_known: dict[tuple[str, str], str] = {}
        have_pcov_rev = _table_exists(db, "final_player_coverage_revisions")
        for chunk in _chunks(players, 200):
            marks = ",".join("?" for _ in chunk)
            pcov_rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
            if have_pcov_rev:
                for row in db.execute(
                        f"select game, player, available_from, "
                        f"available_until, result_state from "
                        f"final_player_coverage_revisions where player in "
                        f"({marks})", chunk):
                    pcov_rows[(row["game"], row["player"])].append(dict(row))
            current: dict[tuple[str, str], dict] = {}
            for row in db.execute(
                    f"select game, player, result_state, appearance_revision "
                    f"from final_player_coverage where player in ({marks})",
                    chunk):
                current[(row["game"], row["player"])] = dict(row)
            for key in set(pcov_rows) | set(current):
                rows = pcov_rows.get(key)
                row = _hidden_revision(rows, as_of_dt) if rows else None
                if row is None and not rows:
                    row = current.get(key)
                if row is not None and str(row.get("result_state")) == \
                        "verified_dnp":
                    dnp_known[key] = _db_iso(row.get("available_from")) or \
                        _db_iso(row.get("appearance_revision")) or ""
        for case in cases:
            pg = pc.player_game_key(case["season"], case["gameId"],
                                    case["playerId"])
            player = str(case["playerId"])
            origin = _utc(case["scheduledOriginUtc"])
            target_date = str(case.get("targetDate") or
                              (schedule.get(case["gameId"], {}).get(
                                  "game", {}) or {}).get("date") or "")
            prior_rows = [row for row in histories.get(player) or []
                          if str(row.get("date") or "") < target_date
                          and (_db_dt(row.get("known_from")) is None
                               or _db_dt(row["known_from"]) <= origin)]
            played = oc.normalize_played_rows(prior_rows)
            prior_count = len(played)
            bio = oc.bio_labels(bios, player, target_date or "2026-12-30")
            true_rookie = bool(bio.get("trueRookie"))
            role_summary = oc.role_event_summary(played)
            role_expansion = bool(
                role_summary.get("roleChange")
                and role_summary.get("roleDirection") == "expansion")
            role_contraction = bool(
                role_summary.get("roleChange")
                and role_summary.get("roleDirection") == "contraction")
            role_known = role_summary.get("roleChange")
            # Return from verified absence: previous team game verified DNP.
            team = None
            for row in played[::-1]:
                if row.get("team"):
                    team = str(row["team"])
                    break
            if team is None:
                for row in (histories.get(player) or [])[::-1]:
                    if row.get("team"):
                        team = str(row["team"])
                        break
            prev_game = None
            if team and target_date:
                for entry in team_games.get(team, []):
                    if entry["date"] < target_date:
                        prev_game = entry
                    else:
                        break
            prev_dnp = False
            if prev_game is not None:
                known = dnp_known.get((prev_game["gameId"], player))
                if known is not None and (_db_dt(known) is None
                                          or _db_dt(known) <= origin):
                    prev_dnp = True
            injury_return = bool(prior_count >= 3 and prev_dnp)
            latest_body = (histories.get(player) or [None])[-1]
            controls = {
                "oneGameSpike": bool(oc.one_game_spike(played))
                if played else False,
                "hotShootingTrigger": bool(oc.hot_shooting_trigger(
                    latest_body)) if latest_body else False,
                "overtimeTrigger": _overtime_flag(latest_body),
                "teammateAbsenceOpening": False,
            }
            cohorts[pg] = {
                "priorPlayed": prior_count,
                "bioAvailable": bool(bio.get("bioAvailable")),
                "firstSeasonYear": bio.get("firstSeasonYear"),
                "trueRookie": true_rookie,
                "debut": bool(prior_count == 0 and true_rookie),
                "debutOrNoPriorPlayed": bool(prior_count == 0),
                "firstAppearances": bool(true_rookie and 1 <= prior_count <= 4),
                "injuryReturn": injury_return,
                "roleExpansion": role_expansion,
                "roleContraction": role_contraction,
                "stableRole": not role_expansion and not role_contraction,
                "roleForecastIndex": role_summary.get("roleForecastIndex"),
                "roleTriggerDate": role_summary.get("roleTriggerDate"),
                "roleTriggerGameId": role_summary.get("roleTriggerGameId"),
                "roleTriggerTypes": role_summary.get("roleTriggerTypes"),
                "roleTrailingMinutesMean": role_summary.get(
                    "roleTrailingMinutesMean"),
                "roleTrailingOpportunityMean": role_summary.get(
                    "roleTrailingOpportunityMean"),
                "previousTeamGame": prev_game,
                "previousTeamGameVerifiedDnp": prev_dnp,
                "controls": controls,
                **{key: controls[key] for key in controls},
            }
        for case in cases:
            pg = pc.player_game_key(case["season"], case["gameId"],
                                    case["playerId"])
            cohorts.setdefault(pg, {
                "priorPlayed": 0, "bioAvailable": False, "trueRookie": False,
                "debut": False, "debutOrNoPriorPlayed": False,
                "firstAppearances": False, "injuryReturn": False,
                "roleExpansion": False, "roleContraction": False,
                "stableRole": True, "controls": {
                    "oneGameSpike": False, "hotShootingTrigger": False,
                    "overtimeTrigger": False,
                    "teammateAbsenceOpening": False},
            })
    finally:
        db.close()
    return cohorts


def derive_episodes(db_path, cases, cohorts, *, as_of=None) -> dict:
    """Build origin-known role-trigger episodes (and controls) for I.2."""
    as_of_dt = _utc(as_of or pc.utc_now())
    db = _open_ro(db_path)
    episodes: list[dict] = []
    targets = []
    for case in cases:
        targets.append({
            "caseId": case["caseKey"],
            "caseKey": case["caseKey"],
            "playerId": case["playerId"],
            "gameId": case["gameId"],
            "targetDate": case.get("targetDate"),
            "origin": case["scheduledOriginUtc"],
            "originDate": case["scheduledOriginUtc"][:10],
            "isH24": True,
            "primaryLead": True,
            "season": case["season"],
        })
    try:
        schedule = _schedule_index(db, as_of_dt)
        target_game_ids = {str(case["gameId"]) for case in cases}
        # Team schedules from the origin-known schedule revision: an episode
        # is eligible for the prospective endpoint only when the player's
        # next team game after the trigger is a captured H24 target (so the
        # first five eligible H24 targets after the trigger are the captured
        # targets, not uncaptured earlier games).
        team_games: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for game_id, entry in schedule.items():
            game = entry.get("game") or {}
            for team_key in ("homeTeamId", "awayTeamId"):
                team = str(game.get(team_key) or "")
                if team and game.get("date"):
                    team_games[team].append((str(game["date"]), str(game_id)))
        for team in team_games:
            team_games[team].sort()
        final_known: dict[str, str] = {}
        for row in db.execute(
                "select game, final_known_from, verified_final from "
                "final_game_coverage"):
            value = _db_iso(row["final_known_from"])
            if value:
                final_known[str(row["game"])] = value
        players = sorted({str(case["playerId"]) for case in cases})
        histories: dict[str, list[dict]] = defaultdict(list)
        for chunk in _chunks(players, 200):
            marks = ",".join("?" for _ in chunk)
            appearances = {}
            for row in db.execute(
                    f"select game, player, date, body, known_from from "
                    f"appearances where player in ({marks})", chunk):
                appearances[(row["game"], row["player"])] = dict(row)
            revisions: dict[tuple[str, str], list[dict]] = defaultdict(list)
            if _table_exists(db, "appearance_revisions"):
                for row in db.execute(
                        f"select game, player, known_from, known_until, body "
                        f"from appearance_revisions where player in ({marks})",
                        chunk):
                    revisions[(row["game"], row["player"])].append(dict(row))
            for key, app in appearances.items():
                revs = revisions.get(key) or []
                body, known = _history_appearance(revs, app, as_of_dt)
                if not isinstance(body, dict):
                    continue
                body = dict(body)
                body["known_from"] = known
                body["_known_from"] = known
                body["_game"] = key[0]
                histories[key[1]].append(body)
        for player in players:
            rows = sorted(histories.get(player) or [],
                          key=lambda r: (str(r.get("date") or ""),
                                         str(r.get("game") or "")))
            played = oc.normalize_played_rows(rows)
            if not played:
                continue
            # Trigger knownFrom: verified final knownFrom or appearance known.
            known_by_game = {}
            for raw in rows:
                known_by_game[str(raw.get("game"))] = raw.get("_known_from")
            team = None
            for raw in rows[::-1]:
                if raw.get("team"):
                    team = str(raw.get("team"))
                    break
            schedule_dates = team_games.get(team or "", [])

            def _next_captured_game(trigger_day: str) -> str | None:
                for day, game_id in schedule_dates:
                    if day > trigger_day:
                        return game_id if game_id in target_game_ids else None
                return None

            events = oc.role_trigger_events(played)
            for event in events:
                trigger_game = str(event.get("gameId"))
                trigger_known = final_known.get(trigger_game) or \
                    known_by_game.get(trigger_game)
                if not trigger_known:
                    continue
                if _next_captured_game(str(event.get("date") or "")) is None:
                    continue
                trailing_fpts = None
                trigger_index = int(event.get("index", -1))
                prior8 = played[max(0, trigger_index - 8):trigger_index]
                prior8_fpts = [
                    r.get("fpts") for r in played[max(0, trigger_index - 8):
                                                  trigger_index]
                    if r.get("fpts") is not None]
                if prior8_fpts:
                    trailing_fpts = float(np.mean(prior8_fpts))
                event_type = ("roleExpansion"
                              if event.get("direction") == "expansion"
                              else "roleContraction")
                episode = {
                    "episodeKey": f"role|{player}|{event.get('date')}|"
                                  f"{trigger_game}|{event.get('direction')}",
                    "eventType": event_type,
                    "cohort": event_type,
                    "playerId": player,
                    "triggerDate": event.get("date"),
                    "triggerGameId": trigger_game,
                    "direction": event.get("direction"),
                    "triggerTypes": list(event.get("types") or []),
                    "triggerVerified": True,
                    "triggerKnownAt": trigger_known,
                    "trailingMinutesMean": event.get("prior5MinutesMean"),
                    "trailingOpportunityMean": event.get(
                        "prior8OpportunityMean"),
                    "trailingFptsMean": trailing_fpts,
                    "season": pp.SEASON,
                    "block": "all",
                }
                episodes.append(episode)
            # Controls: latest played row when the control flag fires.
            latest = played[-1] if played else None
            latest_raw = rows[-1] if rows else None
            if latest is not None and latest_raw is not None:
                control_triggers = {
                    "oneGameSpike": oc.one_game_spike(played),
                    "hotShootingTrigger": oc.hot_shooting_trigger(latest_raw),
                    "overtimeTrigger": _overtime_flag(latest_raw),
                }
                for event_type, fired in control_triggers.items():
                    if not fired:
                        continue
                    trigger_game = str(latest.get("gameId"))
                    trigger_known = final_known.get(trigger_game) or \
                        known_by_game.get(trigger_game)
                    if not trigger_known:
                        continue
                    if _next_captured_game(
                            str(latest.get("date") or "")) is None:
                        continue
                    episode = {
                        "episodeKey": f"{event_type}|{player}|"
                                      f"{latest.get('date')}|{trigger_game}",
                        "eventType": event_type,
                        "cohort": event_type,
                        "playerId": player,
                        "triggerDate": latest.get("date"),
                        "triggerGameId": trigger_game,
                        "direction": "",
                        "triggerTypes": [event_type],
                        "triggerVerified": True,
                        "triggerKnownAt": trigger_known,
                        "trailingMinutesMean": float(np.mean([
                            r["minutes"] for r in played[-5:]])),
                        "trailingOpportunityMean": float(np.mean([
                            r["opportunity"] for r in played[-8:]
                            if r.get("opportunity") is not None]))
                        if any(r.get("opportunity") is not None
                               for r in played[-8:]) else None,
                        "trailingFptsMean": None,
                        "season": pp.SEASON,
                        "block": "all",
                    }
                    episodes.append(episode)
    finally:
        db.close()
    return {"episodes": episodes, "targets": targets}


# ===========================================================================
# Grade writing (revision-keyed, idempotent)
# ===========================================================================


def _grade_key(protocol, capture_inputs, label_package, cohorts=None,
               episodes=None, protocol_sha256=None) -> str:
    basis = {
        "protocolRulesSha256": protocol.get("rulesSha256"),
        "protocolFileSha256": protocol_sha256,
        "protocolStatus": (protocol.get("protocol") or {}).get("status"),
        "protocolFrozenAtUtc": (protocol.get("protocol") or {}).get(
            "frozenAtUtc"),
        "graderSourceSha256": grader_source_sha256(),
        "graderSchemaVersion": GRADE_SCHEMA_VERSION,
        "storeManifestSha256": capture_inputs.get("manifestSha256"),
        "storeRecordsSha256": capture_inputs.get("recordsSha256"),
        "universeSha256": (capture_inputs.get("universe") or {}).get("sha256"),
        "captureManifestSha256": capture_inputs.get("captureManifestSha256"),
        "labelsSha256": label_package.get("labelsSha256"),
        "labelRevisionKey": label_package.get("labelRevisionKey"),
        "cohortsSha256": (cohorts or {}).get("__sha256__"),
        "episodesSha256": (episodes or {}).get("__sha256__"),
    }
    return "grade-" + sha256_canonical(basis)[:16]


def _scorecard_content_hash(scorecard: dict) -> str:
    payload = copy.deepcopy(scorecard)
    payload.pop("generatedAtUtc", None)
    payload.pop("contentSha256", None)
    return sha256_canonical(payload)


def _render_tables(scorecard: dict) -> str:
    lines: list[str] = []
    study = scorecard["study"]
    lines.append("# Prospective H24 pre-tip grade")
    lines.append("")
    lines.append(f"- protocol: `{study['protocolId']}` v{study['protocolVersion']} "
                 f"status **{study['protocolStatus']}**"
                 + (f" frozenAtUtc `{study['protocolFrozenAtUtc']}`"
                    if study.get("protocolFrozenAtUtc") else ""))
    lines.append(f"- protocol rules sha256: `{study['protocolRulesSha256']}`")
    lines.append(f"- protocol file sha256: `{study['protocolSha256']}`")
    lines.append(f"- evidence kind: `{study['evidenceKind']}`; "
                 f"releaseEligible={study['releaseEligible']}; "
                 f"releaseConclusion=`{study['releaseConclusion']}`; "
                 f"activationAllowed=false")
    lines.append(f"- generatedAtUtc: `{scorecard['generatedAtUtc']}`")
    cohort = scorecard["cohort"]
    lines.append("")
    lines.append("## Cohort")
    lines.append("")
    lines.append(f"- full eligible: {cohort['fullEligible']['distinctOutcomes']} "
                 f"distinct outcomes, {cohort['fullEligible']['isoWeeks']} ISO "
                 f"weeks, outcome states {cohort['fullEligible']['outcomeStates']}")
    lines.append(f"- primary eligible: "
                 f"{cohort['primaryEligible']['distinctOutcomes']} distinct "
                 f"outcomes, {cohort['primaryEligible']['isoWeeks']} ISO weeks, "
                 f"outcome states {cohort['primaryEligible']['outcomeStates']}")
    lines.append(f"- excluded from primary: {cohort['excluded']['count']} "
                 f"{cohort['excluded']['byReason']}")
    lines.append(f"- outside cohort: {cohort['outsideCohort']['count']} "
                 f"{cohort['outsideCohort']['byReason']}")
    lines.append("")
    lines.append("## Coverage (full eligible cohort)")
    lines.append("")
    header = ("| arm | issued | fallback | official_zero | diagnostic | "
              "abstained | error | missing | excluded | usable rate | "
              "covered rate |")
    lines.append(header)
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    cov = scorecard["coverage"]["fullEligible"]
    for arm, payload in cov["perArm"].items():
        cats = payload["categories"]
        lines.append(
            f"| {arm} | {cats['issued']} | {cats['fallback']} | "
            f"{cats['official_zero']} | {cats['diagnostic']} | "
            f"{cats['abstained']} | {cats['error']} | {cats['missing']} | "
            f"{cats['excluded']} | {_fmt_rate(payload['usableRate'])} | "
            f"{_fmt_rate(payload['coveredRate'])} |")
    for arm, payload in cov["perArm"].items():
        if payload["absenceReasons"]:
            lines.append(f"- {arm} absence reasons: `{payload['absenceReasons']}`")
    lines.append("")
    accountancy = (scorecard.get("coverage") or {}).get("accountancy")
    if accountancy:
        missed = accountancy.get("missedSlots") or {}
        counts = missed.get("counts") or {}
        predecessor = (accountancy.get("predecessorGap") or {}).get(
            "counts") or {}
        lines.append("## Coverage accountancy — missed slots (separate from "
                     "capture-conditional denominators)")
        lines.append("")
        lines.append(f"- basis: `{accountancy.get('basis')}`; study window "
                     f"`{(accountancy.get('studyWindow') or {}).get('firstEligibleSlotUtc')}` "
                     f".. `{(accountancy.get('studyWindow') or {}).get('stopDate')}`")
        lines.append(f"- captured slots: {counts.get('capturedSlots')} "
                     f"({counts.get('capturedEligibleCases')} eligible cases); "
                     f"missed slots in window: "
                     f"{counts.get('totalMissedSlots')} "
                     f"(cases known lower bound "
                     f"{counts.get('missedCasesKnownLowerBound')}); "
                     f"missed slots/cases never enter the coverage "
                     f"denominators above")
        lines.append(f"- declared missed slots: "
                     f"{counts.get('declaredMissedSlots')}; label-derived "
                     f"missed slots: {counts.get('labelDerivedMissedSlots')} "
                     f"(lower bound "
                     f"{counts.get('labelDerivedMissedCasesLowerBound')} "
                     f"cases); manifest slots without universe evidence: "
                     f"{counts.get('capturedSlotsWithoutUniverseEvidence')}")
        lines.append(f"- predecessor gap (before v2 study start; not v2 "
                     f"denominators): {predecessor.get('slotsListed')} slots, "
                     f"{predecessor.get('capturedSlots')} captured (v1 first "
                     f"pair), {predecessor.get('uncapturedSlots')} uncaptured, "
                     f"{predecessor.get('uncapturedCasesKnown')} known "
                     f"uncaptured cases")
        for row in missed.get("all") or []:
            lines.append(
                f"  - missed `{row.get('originSlot')}`: sources="
                f"{row.get('sources')}, reasons={row.get('reasons')}, "
                f"games={row.get('gameIds')}, casesLowerBound="
                f"{row.get('eligibleCasesKnownLowerBound')}")
        lines.append("")
    baseline = scorecard.get("baselineComponentFallbacks")
    if baseline:
        reporting = baseline.get("reporting") or {}
        lines.append("## Baseline component fallbacks")
        lines.append("")
        lines.append(f"- arm: `{baseline.get('arm')}`; fallback count: "
                     f"{reporting.get('fallbackCount')} "
                     f"(`{reporting.get('fallbackReasons')}`); abstained: "
                     f"{reporting.get('abstainedCount')} "
                     f"(`{reporting.get('abstentionReasons')}`); component "
                     f"evidence records: "
                     f"{reporting.get('recordsWithComponentEvidence')}/"
                     f"{reporting.get('eligibleCases')}")
        for name, info in (reporting.get("components") or {}).items():
            lines.append(f"  - {name}: applied {info.get('applied')}, "
                         f"unavailable {info.get('unavailable')} "
                         f"(`{info.get('statuses')}`)")
        live = baseline.get("liveCounts") or {}
        lines.append(f"- live v2 counts status: "
                     f"`{live.get('status')}` (historical first-pair/scratch "
                     f"evidence is declared in the protocol and "
                     f"`scorecard.baselineComponentFallbacks`; it is not a v2 "
                     f"live count)")
        lines.append("")
    lines.append("## Matched performance (common eligible pairs)")
    lines.append("")
    matched = scorecard["matched"]
    lines.append(f"- matched pairs: {matched['pairs']} "
                 f"({matched['pairCounts']}); release-eligible pairs: "
                 f"{matched['releaseEligiblePairs']}")
    for label, arm_metrics in (("all usable pairs", matched.get("armMetrics")),
                               ("release-eligible pairs",
                                matched.get("releaseArmMetrics"))):
        if not arm_metrics:
            continue
        lines.append("")
        lines.append(f"### {label}")
        lines.append("")
        lines.append("| arm | FPTS CRPS | FPTS medMAE | 50% cov | 80% cov | "
                     "50% w | 80% w | Brier | min medMAE | min 50% cov | "
                     "min 80% cov |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for arm in (study["arms"]["control"], study["arms"]["candidate"]):
            m = arm_metrics.get(arm) or {}
            lines.append(
                f"| {arm} | {_fmt(m.get('fptsCrps'), 4)} | "
                f"{_fmt(m.get('fptsMedianMae'), 3)} | "
                f"{_fmt_rate(m.get('fptsCoverage50'))} | "
                f"{_fmt_rate(m.get('fptsCoverage80'))} | "
                f"{_fmt(m.get('fptsWidth50'), 2)} | "
                f"{_fmt(m.get('fptsWidth80'), 2)} | "
                f"{_fmt(m.get('meanBrier'), 4)} | "
                f"{_fmt(m.get('minutesMedianMae'), 3)} | "
                f"{_fmt_rate(m.get('minutesCoverage50'))} | "
                f"{_fmt_rate(m.get('minutesCoverage80'))} |")
        contrast = (matched.get("contrast") if label == "all usable pairs"
                    else matched.get("releaseContrast")) or {}
        if contrast.get("point"):
            point = contrast["point"]
            boots = ((contrast.get("bootstrap") or {}).get("weekBlock") or {}
                     ).get("metrics") or {}
            crps_boot = boots.get("fptsCrps") or {}
            lines.append("")
            lines.append(
                f"- contrast (candidate - baseline): CRPS "
                f"{_fmt(point.get('fptsCrps'), 4)} "
                f"[{_fmt(crps_boot.get('lower95'), 4)}, "
                f"{_fmt(crps_boot.get('upper95'), 4)}] "
                f"(upper95<0: {crps_boot.get('upper95') is not None and float(crps_boot['upper95']) < 0}); "
                f"relative improvement "
                f"{_fmt((contrast.get('relativeFptsCrpsPct') or 0) * -1, 2)}%; "
                f"Brier {_fmt(point.get('meanBrier'), 5)}; "
                f"minutes medMAE {_fmt(point.get('minutesMedianMae'), 3)}")
    sens = matched.get("playerClusterSensitivity") or {}
    if sens.get("playerCluster"):
        pc_metrics = (sens["playerCluster"].get("metrics") or {})
        lines.append("")
        lines.append("- player-cluster sensitivity (basis "
                     f"{sens.get('basis')}): "
                     + "; ".join(
                         f"{name} [{_fmt(item.get('lower95'), 4)}, "
                         f"{_fmt(item.get('upper95'), 4)}]"
                         for name, item in pc_metrics.items()))
    lines.append("")
    lines.append("## Gates")
    lines.append("")
    gates = scorecard["gates"]
    lines.append(f"- releaseEligible={gates['releaseEligible']}; "
                 f"releaseConclusion=`{gates['releaseConclusion']}`; "
                 f"activationAllowed={gates['activationAllowed']} "
                 "(reviewer owns release decision)")
    lines.append("")
    lines.append("| check | status | observed |")
    lines.append("| --- | --- | --- |")
    for name, item in gates["checks"].items():
        observed = item.get("observed")
        text = canonical_json(observed) if not isinstance(observed, str) \
            else observed
        if len(text) > 220:
            text = text[:217] + "..."
        lines.append(f"| {name} | {item['status']} | {text} |")
    lines.append("")
    lines.append("## Strata")
    lines.append("")
    lines.append("| stratum | eligible | played | weeks | pairs | status | "
                 "CRPS cand | CRPS base | delta | rel impr | sample min |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, item in scorecard["strata"]["byStratum"].items():
        contrast = item.get("contrast") or {}
        point = contrast.get("point") or {}
        cand = ((item.get("metrics") or {}).get(
            study["arms"]["candidate"]) or {}).get("fptsCrps")
        base = ((item.get("metrics") or {}).get(
            study["arms"]["control"]) or {}).get("fptsCrps")
        rel = contrast.get("relativeFptsCrpsPct")
        lines.append(
            f"| {name} | {item.get('eligibleCases', 0)} | "
            f"{item.get('verifiedPlayedOutcomes', 0)} | "
            f"{item.get('isoWeeks', 0)} | {item.get('matchedPairs', 0)} | "
            f"{item.get('status', '')} | {_fmt(cand, 4)} | {_fmt(base, 4)} | "
            f"{_fmt(point.get('fptsCrps'), 4)} | "
            f"{_fmt(None if rel is None else -rel, 2)}% | "
            f"{'met' if (item.get('sampleMinimum') or {}).get('met') else 'below'} |")
    lines.append("")
    lines.append("## Episode endpoint (secondary / descriptive)")
    lines.append("")
    ep = scorecard.get("episodes") or {}
    lines.append(f"- status: `{ep.get('status')}`; episodes "
                 f"{ep.get('episodeCount')}, targets {ep.get('targetCount')}, "
                 f"alerts {ep.get('alertCount')}")
    if ep.get("status") == "error":
        lines.append(f"- error: {ep.get('error')}")
    if ep.get("status") == "no_episodes":
        lines.append(f"- reason: {ep.get('reason')}")
    for event_type, block in ((ep.get("metrics") or {}).get("byBlock") or {}
                              ).items():
        for arm, payload in (block.get("arms") or {}).items():
            lines.append(
                f"- {event_type} / {arm}: alerts={payload.get('alerts')}, "
                f"falseAlertRate={_fmt(payload.get('falseAlertRateAmongEvaluableAlerts'), 3)}, "
                f"missedRate={_fmt(payload.get('missedRateAmongSustained'), 3)}")
    lines.append("")
    return "\n".join(lines) + "\n"


def _fmt(value, digits=4):
    if value is None:
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_rate(value):
    if value is None:
        return "-"
    return f"{100.0 * float(value):.1f}%"


def write_grade(scorecard: dict, *, grading_root=None, command=None,
                protocol_sha256=None, force=False, derivation=None) -> dict:
    """Write a revision-keyed grade directory; idempotent on identical content."""
    root = Path(grading_root or GRADING_ROOT)
    grade_key = scorecard["gradeKey"]
    grade_dir = root / "grades" / grade_key
    content_sha = _scorecard_content_hash(scorecard)
    scorecard = copy.deepcopy(scorecard)
    scorecard["contentSha256"] = content_sha
    manifest = {
        "gradeManifestVersion": GRADE_MANIFEST_VERSION,
        "gradeKey": grade_key,
        "contentSha256": content_sha,
        "protocolRulesSha256": scorecard["study"]["protocolRulesSha256"],
        "protocolSha256": protocol_sha256,
        "protocolStatus": scorecard["study"]["protocolStatus"],
        "protocolFrozenAtUtc": scorecard["study"].get("protocolFrozenAtUtc"),
        "labelRevisionKey": scorecard["inputs"]["labels"]["labelRevisionKey"],
        "labelRevisionIds": scorecard["inputs"]["labels"]["labelRevisionIds"],
        "labelsSha256": scorecard["inputs"]["labels"]["labelsSha256"],
        "finalManifestSha256": scorecard["inputs"]["labels"]["manifestSha256"],
        "storeManifestSha256": scorecard["inputs"]["store"]["manifestSha256"],
        "storeRecordsSha256": scorecard["inputs"]["store"]["recordsSha256"],
        "universeSha256": scorecard["inputs"]["universe"]["sha256"],
        "captureManifestSha256": scorecard["inputs"]["captureManifest"][
            "sha256"],
        "cohortsSha256": scorecard["inputs"]["cohorts"]["sha256"],
        "episodesSha256": scorecard["inputs"].get("episodes", {}).get("sha256"),
        "generatedAtUtc": scorecard["generatedAtUtc"],
        "grader": scorecard.get("grader"),
        "derivation": derivation,
        "command": command,
        "evidenceKind": scorecard["study"]["evidenceKind"],
        "releaseEligible": scorecard["study"]["releaseEligible"],
        "releaseConclusion": scorecard["study"]["releaseConclusion"],
        "activationAllowed": False,
        "counts": {
            "fullEligibleDistinctOutcomes": scorecard["cohort"][
                "fullEligible"]["distinctOutcomes"],
            "primaryEligibleDistinctOutcomes": scorecard["cohort"][
                "primaryEligible"]["distinctOutcomes"],
            "matchedPairs": scorecard["matched"]["pairs"],
            "releaseEligiblePairs": scorecard["matched"][
                "releaseEligiblePairs"],
            "samples": {
                arm: scorecard["coverage"]["fullEligible"]["perArm"][arm][
                    "categories"] for arm in (
                        scorecard["study"]["arms"]["control"],
                        scorecard["study"]["arms"]["candidate"])},
            "excludedByReason": scorecard["cohort"]["excluded"]["byReason"],
            "outsideCohortByReason": scorecard["cohort"]["outsideCohort"][
                "byReason"],
        },
        "files": {
            "scorecard": "scorecard.json",
            "tables": "scorecard-tables.md",
        },
    }
    accountancy = (scorecard.get("coverage") or {}).get("accountancy")
    if accountancy:
        missed = accountancy.get("missedSlots") or {}
        missed_counts = missed.get("counts") or {}
        predecessor = accountancy.get("predecessorGap") or {}
        manifest["firstEligibleSlotUtc"] = (
            accountancy.get("studyWindow") or {}).get("firstEligibleSlotUtc")
        manifest["coverageBasis"] = accountancy.get("basis")
        manifest["counts"]["coverageBasis"] = accountancy.get("basis")
        manifest["counts"]["coverageAccountancy"] = {
            "studyWindow": copy.deepcopy(accountancy.get("studyWindow")),
            "capturedSlots": missed_counts.get("capturedSlots"),
            "capturedEligibleCases": missed_counts.get(
                "capturedEligibleCases"),
            "capturedSlotsWithoutUniverseEvidence": missed_counts.get(
                "capturedSlotsWithoutUniverseEvidence"),
            "declaredMissedSlots": missed_counts.get("declaredMissedSlots"),
            "declaredMissedCases": missed_counts.get("declaredMissedCases"),
            "labelDerivedMissedSlots": missed_counts.get(
                "labelDerivedMissedSlots"),
            "labelDerivedMissedCasesLowerBound": missed_counts.get(
                "labelDerivedMissedCasesLowerBound"),
            "totalMissedSlots": missed_counts.get("totalMissedSlots"),
            "missedCasesKnownLowerBound": missed_counts.get(
                "missedCasesKnownLowerBound"),
            "missedSlotsEnterCoverageDenominators": False,
            "missedSlotsEnterMatchedPairs": False,
            "missedSlotsEnterGates": False,
            "predecessorGapCounts": copy.deepcopy(
                predecessor.get("counts")),
            "note": "missed slots/cases are reported separately from "
                    "capture-conditional coverage denominators",
        }
    baseline = scorecard.get("baselineComponentFallbacks")
    if baseline:
        reporting = baseline.get("reporting") or {}
        manifest["counts"]["baselineComponentFallbacks"] = {
            "arm": baseline.get("arm"),
            "eligibleCases": reporting.get("eligibleCases"),
            "fallbackCount": reporting.get("fallbackCount"),
            "fallbackReasons": copy.deepcopy(
                reporting.get("fallbackReasons")),
            "abstainedCount": reporting.get("abstainedCount"),
            "abstentionReasons": copy.deepcopy(
                reporting.get("abstentionReasons")),
            "recordsWithComponentEvidence": reporting.get(
                "recordsWithComponentEvidence"),
            "components": {
                name: {
                    "applied": info.get("applied"),
                    "unavailable": info.get("unavailable"),
                    "notApplicable": info.get("notApplicable"),
                }
                for name, info in (reporting.get("components") or {}).items()
            },
            "liveCounts": copy.deepcopy(baseline.get("liveCounts")),
            "note": "actual counts extracted from this graded store's baseline "
                    "records; historical first-pair/scratch evidence is in the "
                    "protocol declaration and scorecard",
        }
    manifest_path = grade_dir / "grade-manifest.json"
    replayed = False
    if manifest_path.exists() and not force:
        try:
            existing = _read_json(manifest_path)
        except Exception:  # noqa: BLE001
            existing = None
        if existing is not None:
            if existing.get("contentSha256") == content_sha:
                replayed = True
                manifest = existing
            else:
                raise ValueError(
                    f"grade directory {grade_dir} already holds a different "
                    "content hash; pass --force to replace")
    grade_dir.mkdir(parents=True, exist_ok=True)
    if not replayed:
        _write_json_atomic(grade_dir / "scorecard.json", scorecard)
        _write_bytes_atomic(grade_dir / "scorecard-tables.md",
                            _render_tables(scorecard).encode("utf-8"))
        _write_json_atomic(manifest_path, manifest)
        # Auxiliary evidence: episode alerts (when produced).
        ep = scorecard.get("episodes") or {}
        if ep.get("status") == "ok":
            _write_json_atomic(grade_dir / "episode-summary.json", ep)
    manifest_sha = sha256_file(manifest_path)
    pointer = {
        "gradeKey": grade_key,
        "contentSha256": content_sha,
        "gradeDir": str(grade_dir),
        "gradeManifestSha256": manifest_sha,
        "labelRevisionKey": manifest["labelRevisionKey"],
        "generatedAtUtc": manifest.get("generatedAtUtc"),
        "releaseConclusion": manifest.get("releaseConclusion"),
    }
    _write_json_atomic(root / "grades" / "latest.json", pointer)
    return {
        "gradeKey": grade_key,
        "gradeDir": str(grade_dir),
        "contentSha256": content_sha,
        "gradeManifestSha256": manifest_sha,
        "replayed": replayed,
        "manifest": manifest,
        "scorecard": scorecard,
        "tables": _render_tables(scorecard),
    }


# ===========================================================================
# High-level entry points
# ===========================================================================


def grade_fixture(fixture_dir=None, *, protocol=None, grading_root=None,
                  command=None, force=False, protocol_path=None) -> dict:
    """Dry-run the grader against the versioned grading fixture (no DB)."""
    fixture = Path(fixture_dir or DEFAULT_FIXTURE)
    protocol = protocol or pp.load_protocol(
        protocol_path or DEFAULT_PROTOCOL)
    protocol_sha = sha256_file(protocol_path) if protocol_path and \
        Path(protocol_path).exists() else None
    store_dir = fixture / "store"
    universe_path = fixture / "universe.jsonl"
    capture_manifest_path = fixture / "capture-manifest.json"
    labels_dir = fixture / "final-labels"
    capture_inputs = load_capture_inputs(
        store_dir, universe_path=universe_path,
        capture_manifest_path=capture_manifest_path)
    label_package = load_final_package(labels_dir)
    cohorts = None
    cohorts_path = fixture / "cohorts.json"
    if cohorts_path.exists():
        raw = _read_json(cohorts_path)
        cohorts = {key: value for key, value in raw.items()
                   if not key.startswith("__")}
        cohorts["__source__"] = str(cohorts_path)
        cohorts["__sha256__"] = sha256_file(cohorts_path)
    episodes = None
    episodes_path = fixture / "episodes.json"
    episode_outcomes = None
    if episodes_path.exists():
        raw = _read_json(episodes_path)
        episodes = list(raw.get("episodes") or [])
        episode_outcomes = raw.get("outcomes")
        episodes_payload = {"__source__": str(episodes_path),
                            "__sha256__": sha256_file(episodes_path)}
    else:
        episodes_payload = None
    scorecard = run_grade(
        protocol=protocol, capture_inputs=capture_inputs,
        label_package=label_package, cohorts=cohorts, episodes=episodes,
        episode_outcomes=episode_outcomes, protocol_sha256=protocol_sha,
        command=command)
    if episodes_payload is not None:
        scorecard["inputs"]["episodes"] = {
            "source": episodes_payload["__source__"],
            "sha256": episodes_payload["__sha256__"],
            "episodeCount": len(episodes),
        }
        scorecard["inputs"]["cohorts"]["sha256"] = scorecard["inputs"][
            "cohorts"].get("sha256")
    scorecard["inputs"]["captureManifest"]["path"] = str(capture_manifest_path)
    scorecard["gradeKey"] = _grade_key(protocol, capture_inputs, label_package,
                                       cohorts, episodes_payload,
                                       protocol_sha256=protocol_sha)
    result = write_grade(scorecard, grading_root=grading_root, command=command,
                         protocol_sha256=protocol_sha, force=force)
    manifest = result["manifest"]
    # Attach dry-run verification fields used by ``freeze``.
    manifest["fixture"] = {
        "directory": str(fixture),
        "storeManifestSha256": capture_inputs["manifestSha256"],
        "storeRecordsSha256": capture_inputs["recordsSha256"],
        "universeSha256": capture_inputs["universe"].get("sha256"),
        "labelsSha256": label_package["labelsSha256"],
        "labelRevisionKey": label_package["labelRevisionKey"],
    }
    manifest["rulesSha256"] = protocol["rulesSha256"]
    manifest["filename"] = str(Path(result["gradeDir"]) / "grade-manifest.json")
    return result


def grade_capture(*, store_dir=None, universe_path=None,
                  capture_manifest_path=None, label_package_dir=None,
                  grading_root=None, db_path=None, protocol_path=None,
                  as_of=None, cohorts_path=None, command=None, force=False,
                  allow_draft=False, derive_cohorts_from_db=True,
                  followup=True, episodes_from_db=True) -> dict:
    """Ingest labels (when needed) and grade the real capture store."""
    protocol_path = Path(protocol_path or DEFAULT_PROTOCOL)
    protocol = pp.load_protocol(protocol_path)
    protocol_sha = sha256_file(protocol_path)
    if protocol["protocol"]["status"] != "frozen" and not allow_draft:
        raise ValueError(
            "protocol is not frozen; formal grading requires a frozen "
            "protocol (use --allow-draft only for a dry-run)")
    store_dir = Path(store_dir or DEFAULT_STORE)
    universe_path = Path(universe_path or DEFAULT_UNIVERSE)
    capture_manifest_path = Path(capture_manifest_path
                                 or DEFAULT_CAPTURE_MANIFEST)
    capture_inputs = load_capture_inputs(
        store_dir, universe_path=universe_path if universe_path.exists()
        else None,
        capture_manifest_path=capture_manifest_path
        if capture_manifest_path.exists() else None)
    if not capture_inputs["records"]:
        raise ValueError(f"capture store {store_dir} has no forecast records")
    grading_root = Path(grading_root or GRADING_ROOT)
    as_of_text = _iso(_utc(as_of or pc.utc_now()))
    if label_package_dir is None:
        db_path = Path(db_path or DEFAULT_DB)
        ingested = ingest_final_labels(
            db_path, cases=capture_inputs["cases"],
            grading_root=grading_root, as_of=as_of_text,
            protocol=protocol, followup=followup)
        label_package_dir = Path(ingested["packageDir"])
    label_package = load_final_package(label_package_dir)
    cohorts = None
    cohorts_source = "none"
    # Derivation source strings are content-stable (no wall-clock in the
    # scorecard): the DB state and the as-of cutoff determine cohorts/episodes;
    # if the DB is unchanged a repeated grade hashes identically.  The as-of
    # cutoff itself is recorded in the grade manifest's ``derivation`` block.
    if cohorts_path is not None:
        raw = _read_json(cohorts_path)
        cohorts = {key: value for key, value in raw.items()
                   if not key.startswith("__")}
        cohorts["__source__"] = str(cohorts_path)
        cohorts["__sha256__"] = sha256_file(cohorts_path)
    elif derive_cohorts_from_db:
        db_path = Path(db_path or DEFAULT_DB)
        cohorts = derive_cohorts(db_path, capture_inputs["cases"],
                                 as_of=as_of_text, protocol=protocol)
        cohorts["__source__"] = f"derived:{db_path}"
        cohorts["__sha256__"] = sha256_canonical(
            {key: value for key, value in cohorts.items()
             if not key.startswith("__")})
    episodes_payload = None
    episodes = None
    if episodes_from_db and derive_cohorts_from_db:
        db_path = Path(db_path or DEFAULT_DB)
        derived = derive_episodes(db_path, capture_inputs["cases"],
                                  cohorts or {}, as_of=as_of_text)
        episodes = derived["episodes"]
        episodes_payload = {
            "__source__": f"derived:{db_path}",
            "__sha256__": sha256_canonical(episodes),
        }
    scorecard = run_grade(
        protocol=protocol, capture_inputs=capture_inputs,
        label_package=label_package, cohorts=cohorts, episodes=episodes,
        protocol_sha256=protocol_sha, command=command)
    if episodes_payload is not None:
        scorecard["inputs"]["episodes"] = {
            "source": episodes_payload["__source__"],
            "sha256": episodes_payload["__sha256__"],
            "episodeCount": len(episodes or []),
        }
    if capture_inputs.get("captureManifest") is not None:
        scorecard["inputs"]["captureManifest"]["path"] = str(
            capture_manifest_path)
    scorecard["gradeKey"] = _grade_key(protocol, capture_inputs,
                                       label_package, cohorts,
                                       episodes_payload,
                                       protocol_sha256=protocol_sha)
    derivation = {
        "asOfCutoffUtc": as_of_text,
        "dbPath": str(db_path) if db_path is not None else None,
        "derivedCohorts": bool(derive_cohorts_from_db),
        "derivedEpisodes": bool(episodes_from_db and derive_cohorts_from_db),
        "followupLabels": bool(followup),
        "note": "as-of cutoff used to derive cohorts/episodes and ingest "
                "labels; same DB state and inputs give identical scorecard "
                "content regardless of wall-clock time",
    }
    result = write_grade(scorecard, grading_root=grading_root, command=command,
                         protocol_sha256=protocol_sha, force=force,
                         derivation=derivation)
    result["labelPackage"] = {
        "directory": label_package["directory"],
        "labelRevisionKey": label_package["labelRevisionKey"],
        "labelRevisionIds": label_package["labelRevisionIds"],
    }
    return result


# ===========================================================================
# Protocol freeze
# ===========================================================================


def _hash_paths(paths: list[str | Path]) -> dict:
    out = {}
    for path in paths:
        path = Path(path)
        if path.exists():
            out[str(path.relative_to(ROOT))
                if path.is_relative_to(ROOT) else str(path)] = sha256_file(
                    path)
    return out


def collect_freeze_hashes(fixture_dir=None, *, protocol_path=None) -> dict:
    """Collect source / contract / fixture hashes pinned in the frozen protocol."""
    fixture = Path(fixture_dir or DEFAULT_FIXTURE)
    version = None
    if protocol_path is not None and Path(protocol_path).exists():
        try:
            version = (json.loads(
                Path(protocol_path).read_text(encoding="utf-8")
            ).get("protocol") or {}).get("version")
        except (OSError, ValueError):
            version = None
    successor = isinstance(version, int) and \
        version >= pp.SUCCESSOR_PROTOCOL_VERSION
    source = _hash_paths([
        ROOT / "model/pretip_grade.py",
        ROOT / "model/prospective_protocol.py",
        ROOT / "tests/test_pretip_grade.py",
    ])
    if successor:
        # Successor freeze additionally pins the capture/producer and the
        # successor test module so a post-freeze capture/grader change is
        # visible as an artifact deviation.
        source.update(_hash_paths([
            ROOT / "model/pretip_capture.py",
            ROOT / "model/pretip_serving.py",
            ROOT / "tests/test_pretip_capture.py",
            ROOT / "tests/test_prospective_protocol_successor.py",
        ]))
    contract = _hash_paths([
        ROOT / "model/prospective_contract.py",
        ROOT / "model/prospective_eval.py",
        ROOT / "model/episode_grade.py",
        ROOT / "model/scoring_line.py",
        ROOT / "model/result_evidence.py",
        ROOT / "model/grading_evidence.py",
    ])
    fixture_files = [
        fixture / "store/manifest.json",
        fixture / "store/forecast-records.jsonl",
        fixture / "universe.jsonl",
        fixture / "capture-manifest.json",
        fixture / "final-labels/final-manifest.json",
        fixture / "final-labels/final-labels.jsonl",
        fixture / "cohorts.json",
        fixture / "episodes.json",
        fixture / "expected.json",
    ]
    if successor:
        fixture_files.extend([
            fixture / "README.md",
            fixture / "build_fixture.py",
            fixture / "SHA256SUMS",
        ])
    fixtures = _hash_paths(fixture_files)
    return {"source": source, "contract": contract, "fixture": fixtures}


def first_eligible_publication(store_dir) -> dict:
    """Earliest H24 publication in a capture store (for freeze ordering)."""
    store_dir = Path(store_dir)
    if not (store_dir / "manifest.json").exists():
        return {"storeDir": str(store_dir), "present": False,
                "earliestH24IssueUtc": None, "h24RecordCount": 0}
    package = pc.load_forecast_package(store_dir)
    records = package["records"]
    h24 = [record for record in records
           if (record.get("case") or {}).get("slotName") == pp.SLOT_NAME]
    issues = [record["actualIssueUtc"] for record in h24
              if record.get("actualIssueUtc")]
    earliest = min(issues, key=_utc) if issues else None
    return {
        "storeDir": str(store_dir),
        "present": True,
        "manifestSha256": package["manifestSha256"],
        "recordsSha256": package["recordsSha256"],
        "recordCount": len(records),
        "h24RecordCount": len(h24),
        "earliestH24IssueUtc": earliest,
    }


def freeze_from_dry_run(*, protocol_path, dry_run_manifest_path,
                        out_dir=None, fixture_dir=None, capture_store=None,
                        test_result=None, tests_command=None,
                        now=None) -> dict:
    """Freeze the draft protocol using a completed dry-run grade manifest."""
    protocol_path = Path(protocol_path)
    draft = json.loads(protocol_path.read_text(encoding="utf-8"))
    dry = _read_json(dry_run_manifest_path)
    if dry.get("protocolStatus") != "draft":
        raise ValueError("dry-run manifest must come from a draft-protocol "
                         "dry run")
    if dry.get("rulesSha256") != draft.get("rulesSha256"):
        raise ValueError(
            "dry-run rulesSha256 does not match the draft protocol; rerun the "
            "dry-run grade with the current protocol before freezing")
    if not dry.get("contentSha256"):
        raise ValueError("dry-run manifest missing contentSha256")
    if not dry.get("fixture"):
        raise ValueError("dry-run manifest missing fixture evidence")
    now_dt = _utc(now or pc.utc_now())
    capture_info = (first_eligible_publication(capture_store)
                    if capture_store is not None else {
                        "storeDir": None, "present": False,
                        "earliestH24IssueUtc": None, "h24RecordCount": 0})
    hashes = collect_freeze_hashes(fixture_dir, protocol_path=protocol_path)
    dry_command = dry.get("command")
    argv = []
    if isinstance(dry_command, dict):
        argv = list(dry_command.get("argv") or [])
    elif isinstance(dry_command, list):
        argv = list(dry_command)
    if argv:
        import shlex
        command_text = "model.pretip_grade " + " ".join(
            shlex.quote(str(item)) for item in argv)
    else:
        command_text = (
            "model.pretip_grade grade --fixture "
            f"{fixture_dir or DEFAULT_FIXTURE} --protocol "
            f"{protocol_path} --allow-draft --out-root "
            "<dry-run-grading-root>")
    dry_run = {
        "rulesSha256": draft["rulesSha256"],
        "command": command_text,
        "scorecardSha256": dry["contentSha256"],
        "gradeKey": dry.get("gradeKey"),
        "testResult": test_result or "not-recorded",
        "testsCommand": tests_command,
        "fixtureStoreSha256": dry["fixture"].get("storeRecordsSha256"),
        "fixtureDirectory": dry["fixture"].get("directory"),
        "fixtureManifestSha256": dry["fixture"].get("storeManifestSha256"),
        "fixtureLabelsSha256": dry["fixture"].get("labelsSha256"),
        "runAtUtc": dry.get("generatedAtUtc") or _iso(now_dt),
        "captureStoreAtFreeze": capture_info,
    }
    frozen = pp.freeze_protocol(
        draft, dry_run=dry_run, source_hashes=hashes["source"],
        contract_hashes=hashes["contract"],
        fixture_hashes=hashes["fixture"],
        first_eligible_publication_utc=capture_info.get(
            "earliestH24IssueUtc"),
        now=now_dt)
    out_dir = Path(out_dir or pp.DEFAULT_PROTOCOL_PATH)
    written = pp.write_protocol(frozen, out_dir)
    return {**written, "frozen": frozen, "dryRun": dry_run,
            "captureStoreAtFreeze": capture_info}


# ===========================================================================
# CLI
# ===========================================================================


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Prospective H24 pre-tip grader (Part I.4)")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser(
        "ingest-labels",
        help="ingest DB verified finals into a separate final-label package")
    ingest.add_argument("--db", default=str(DEFAULT_DB))
    ingest.add_argument("--store", default=str(DEFAULT_STORE))
    ingest.add_argument("--universe", default=str(DEFAULT_UNIVERSE))
    ingest.add_argument("--capture-manifest",
                        default=str(DEFAULT_CAPTURE_MANIFEST))
    ingest.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    ingest.add_argument("--as-of", default=None)
    ingest.add_argument("--out-root", default=str(GRADING_ROOT))
    ingest.add_argument("--no-followup", action="store_true")

    grade = sub.add_parser("grade", help="grade a capture store or fixture")
    grade.add_argument("--fixture", default=None,
                       help="grade the versioned grading fixture (dry-run)")
    grade.add_argument("--store", default=str(DEFAULT_STORE))
    grade.add_argument("--universe", default=str(DEFAULT_UNIVERSE))
    grade.add_argument("--capture-manifest",
                       default=str(DEFAULT_CAPTURE_MANIFEST))
    grade.add_argument("--labels-dir", default=None)
    grade.add_argument("--db", default=str(DEFAULT_DB))
    grade.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    grade.add_argument("--as-of", default=None)
    grade.add_argument("--cohorts", default=None)
    grade.add_argument("--out-root", default=str(GRADING_ROOT))
    grade.add_argument("--allow-draft", action="store_true")
    grade.add_argument("--force", action="store_true")
    grade.add_argument("--no-followup", action="store_true")
    grade.add_argument("--no-episodes", action="store_true")

    freeze = sub.add_parser("freeze", help="freeze the draft protocol")
    freeze.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    freeze.add_argument("--dry-run-manifest", required=True)
    freeze.add_argument("--capture-store", default=None)
    freeze.add_argument("--fixture", default=None)
    freeze.add_argument("--out", default=str(pp.DEFAULT_PROTOCOL_PATH))
    freeze.add_argument("--test-result", default=None)
    freeze.add_argument("--tests-command", default=None)
    freeze.add_argument("--now", default=None)

    show = sub.add_parser("show", help="show the latest grade manifest")
    show.add_argument("--grading-root", default=str(GRADING_ROOT))

    labels = sub.add_parser("show-labels", help="list final-label packages")
    labels.add_argument("--grading-root", default=str(GRADING_ROOT))
    return parser


def _write_dry_run_marker(grade: dict, manifest_path: Path) -> None:
    manifest = dict(grade["manifest"])
    manifest["fixture"] = manifest.get("fixture")
    manifest["rulesSha256"] = manifest.get("protocolRulesSha256")
    _write_json_atomic(manifest_path, manifest)


def _cmd_grade(args, argv) -> int:
    command = {
        "argv": list(argv),
        "grader": "model.pretip_grade",
        "version": GRADE_SCHEMA_VERSION,
    }
    if args.fixture:
        result = grade_fixture(
            args.fixture, protocol_path=args.protocol,
            grading_root=args.out_root, command=command, force=args.force)
        manifest_path = Path(result["gradeDir"]) / "grade-manifest.json"
        manifest = _read_json(manifest_path)
        manifest["fixture"] = result["manifest"].get("fixture") or {
            "directory": str(Path(args.fixture).resolve()),
            "storeManifestSha256": result["manifest"].get(
                "storeManifestSha256"),
            "storeRecordsSha256": result["manifest"].get(
                "storeRecordsSha256"),
            "universeSha256": result["manifest"].get("universeSha256"),
            "labelsSha256": result["manifest"].get("labelsSha256"),
            "labelRevisionKey": result["manifest"].get("labelRevisionKey"),
        }
        manifest["fixtureDirectory"] = str(Path(args.fixture).resolve())
        manifest["rulesSha256"] = result["manifest"].get(
            "protocolRulesSha256")
        manifest["protocolStatus"] = result["manifest"].get("protocolStatus")
        if result["replayed"]:
            # Reconstruct fixture evidence deterministically from the fixture.
            fixture = Path(args.fixture)
            manifest["fixture"] = {
                "directory": str(fixture.resolve()),
                "storeManifestSha256": sha256_file(
                    fixture / "store/manifest.json"),
                "storeRecordsSha256": sha256_file(
                    fixture / "store/forecast-records.jsonl"),
                "universeSha256": sha256_file(fixture / "universe.jsonl"),
                "labelsSha256": sha256_file(
                    fixture / "final-labels/final-labels.jsonl"),
                "labelRevisionKey": manifest.get("labelRevisionKey"),
            }
            manifest["rulesSha256"] = manifest.get("protocolRulesSha256")
            _write_json_atomic(manifest_path, manifest)
        else:
            _write_json_atomic(manifest_path, manifest)
        fixture_payload = {
            "command": "grade --fixture",
            "gradeKey": result["gradeKey"],
            "gradeDir": result["gradeDir"],
            "manifestPath": str(manifest_path),
            "contentSha256": result["contentSha256"],
            "replayed": result["replayed"],
            "protocolStatus": manifest.get("protocolStatus"),
            "fullEligible": result["scorecard"]["cohort"]["fullEligible"][
                "distinctOutcomes"],
            "primaryEligible": result["scorecard"]["cohort"][
                "primaryEligible"]["distinctOutcomes"],
            "matchedPairs": result["scorecard"]["matched"]["pairs"],
            "releaseEligiblePairs": result["scorecard"]["matched"][
                "releaseEligiblePairs"],
            "releaseConclusion": result["scorecard"]["study"][
                "releaseConclusion"],
            "episodeStatus": (result["scorecard"].get("episodes") or {}).get(
                "status"),
        }
        accountancy = (result["scorecard"].get("coverage") or {}).get(
            "accountancy")
        if accountancy:
            fixture_payload["coverageAccountancy"] = {
                "basis": accountancy.get("basis"),
                "counts": copy.deepcopy(
                    (accountancy.get("missedSlots") or {}).get("counts")),
                "predecessorGapCounts": copy.deepcopy(
                    (accountancy.get("predecessorGap") or {}).get("counts")),
            }
        baseline = result["scorecard"].get("baselineComponentFallbacks")
        if baseline:
            fixture_payload["baselineComponentFallbacks"] = {
                "fallbackCount": (baseline.get("reporting") or {}).get(
                    "fallbackCount"),
                "fallbackReasons": (baseline.get("reporting") or {}).get(
                    "fallbackReasons"),
                "abstainedCount": (baseline.get("reporting") or {}).get(
                    "abstainedCount"),
                "liveCountsStatus": (baseline.get("liveCounts") or {}).get(
                    "status"),
            }
        print(json.dumps(fixture_payload, indent=2, sort_keys=True))
        return 0
    result = grade_capture(
        store_dir=args.store, universe_path=args.universe,
        capture_manifest_path=args.capture_manifest,
        label_package_dir=args.labels_dir, grading_root=args.out_root,
        db_path=args.db, protocol_path=args.protocol, as_of=args.as_of,
        cohorts_path=args.cohorts, command=command, force=args.force,
        allow_draft=args.allow_draft, followup=not args.no_followup,
        episodes_from_db=not args.no_episodes)
    manifest = result["manifest"]
    capture_payload = {
        "command": "grade",
        "gradeKey": result["gradeKey"],
        "gradeDir": result["gradeDir"],
        "manifestPath": str(Path(result["gradeDir"]) / "grade-manifest.json"),
        "contentSha256": result["contentSha256"],
        "replayed": result["replayed"],
        "protocolStatus": manifest.get("protocolStatus"),
        "labelPackage": result.get("labelPackage"),
        "fullEligible": result["scorecard"]["cohort"]["fullEligible"][
            "distinctOutcomes"],
        "primaryEligible": result["scorecard"]["cohort"]["primaryEligible"][
            "distinctOutcomes"],
        "outcomeStates": result["scorecard"]["cohort"]["fullEligible"][
            "outcomeStates"],
        "matchedPairs": result["scorecard"]["matched"]["pairs"],
        "releaseEligiblePairs": result["scorecard"]["matched"][
            "releaseEligiblePairs"],
        "releaseConclusion": result["scorecard"]["study"][
            "releaseConclusion"],
        "activationAllowed": False,
        "episodeStatus": (result["scorecard"].get("episodes") or {}).get(
            "status"),
    }
    accountancy = (result["scorecard"].get("coverage") or {}).get(
        "accountancy")
    if accountancy:
        capture_payload["coverageAccountancy"] = {
            "basis": accountancy.get("basis"),
            "counts": copy.deepcopy(
                (accountancy.get("missedSlots") or {}).get("counts")),
            "predecessorGapCounts": copy.deepcopy(
                (accountancy.get("predecessorGap") or {}).get("counts")),
        }
    baseline = result["scorecard"].get("baselineComponentFallbacks")
    if baseline:
        capture_payload["baselineComponentFallbacks"] = {
            "fallbackCount": (baseline.get("reporting") or {}).get(
                "fallbackCount"),
            "fallbackReasons": (baseline.get("reporting") or {}).get(
                "fallbackReasons"),
            "abstainedCount": (baseline.get("reporting") or {}).get(
                "abstainedCount"),
            "liveCountsStatus": (baseline.get("liveCounts") or {}).get(
                "status"),
        }
    print(json.dumps(capture_payload, indent=2, sort_keys=True))
    return 0


def _cmd_ingest(args, argv) -> int:
    protocol = None
    if args.protocol and Path(args.protocol).exists():
        try:
            protocol = pp.load_protocol(args.protocol)
        except Exception:  # noqa: BLE001 - draft protocol may exist
            protocol = json.loads(Path(args.protocol).read_text(
                encoding="utf-8"))
    capture_inputs = load_capture_inputs(
        args.store,
        universe_path=args.universe if Path(args.universe).exists() else None,
        capture_manifest_path=args.capture_manifest
        if Path(args.capture_manifest).exists() else None)
    result = ingest_final_labels(
        args.db, cases=capture_inputs["cases"], grading_root=args.out_root,
        as_of=args.as_of, protocol=protocol,
        followup=not args.no_followup)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _cmd_freeze(args, argv) -> int:
    result = freeze_from_dry_run(
        protocol_path=args.protocol,
        dry_run_manifest_path=args.dry_run_manifest,
        out_dir=args.out, fixture_dir=args.fixture,
        capture_store=args.capture_store, test_result=args.test_result,
        tests_command=args.tests_command, now=args.now)
    payload = {
        "protocolPath": result["protocolPath"],
        "protocolSha256": result["protocolSha256"],
        "manifestPath": result["manifestPath"],
        "manifestSha256": result["manifestSha256"],
        "frozenAtUtc": result["frozen"]["protocol"]["frozenAtUtc"],
        "rulesSha256": result["frozen"]["rulesSha256"],
        "captureStoreAtFreeze": result["captureStoreAtFreeze"],
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _cmd_show(args, argv) -> int:
    root = Path(args.grading_root)
    latest = root / "grades" / "latest.json"
    if not latest.exists():
        print(json.dumps({"error": "no grades yet", "root": str(root)}))
        return 1
    pointer = _read_json(latest)
    manifest = _read_json(Path(pointer["gradeDir"]) / "grade-manifest.json")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


def _cmd_show_labels(args, argv) -> int:
    root = Path(args.grading_root) / "final-labels"
    current = root / "current.json"
    packages = []
    if root.exists():
        for entry in sorted(root.iterdir()):
            if entry.is_dir():
                manifest = entry / "final-manifest.json"
                if manifest.exists():
                    payload = _read_json(manifest)
                    packages.append({
                        "labelRevisionKey": entry.name,
                        "labelRevisionIds": payload.get("labelRevisionIds"),
                        "labelsSha256": payload.get("labelsSha256"),
                        "generatedAtUtc": payload.get("generatedAtUtc"),
                        "labelCount": payload.get("labelCount"),
                    })
    print(json.dumps({
        "current": _read_json(current) if current.exists() else None,
        "packages": packages,
    }, indent=2, sort_keys=True))
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "ingest-labels":
        return _cmd_ingest(args, argv)
    if args.command == "grade":
        return _cmd_grade(args, argv)
    if args.command == "freeze":
        return _cmd_freeze(args, argv)
    if args.command == "show":
        return _cmd_show(args, argv)
    if args.command == "show-labels":
        return _cmd_show_labels(args, argv)
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
