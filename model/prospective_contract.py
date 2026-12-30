"""Shared producer/consumer contract for the prospective-2027 study.

This module is the single source of truth for the contract described in
``plan/tasks.md`` ("Minimum producer/consumer contract"):

* a **manifest** identifies the protocol, representation, scoring, candidate
  artifact versions, source/fit hashes, draw count, seed and origin/cutoff
  policy;
* a **canonical case** binds season, NBA game ID, NBA player ID, league /
  scoring revision and the scheduled origin slot;
* an immutable **forecast record** carries the forecast revision, actual
  issue UTC, verified tipoff UTC, schedule revision, fit and consumed-source
  cutoffs, evidence IDs and provenance separately, plus the arm's status /
  reason, aligned draw IDs and minutes with FPTS or exact reconstructible
  coherent box lines, and joint group IDs when applicable;
* a separate **final label package** carries verified outcome evidence and its
  revision ID; it is a grader input and never part of the forecast store;
* one canonical row per (arm, case, forecast revision).  Identical replay is
  idempotent; a conflicting duplicate is rejected and never overwrites.

The module is deliberately standard-library only at import time.  Exact box
line rescoring lazily imports the released scoring modules.  Heavy fitting,
grading and evaluation live in the consumer modules
(``prospective_eval``, the Part I capture/grade commands and the Part II
challenger adapters).

Public helpers
--------------
``build_case`` / ``validate_case``
``build_manifest`` / ``validate_manifest`` / ``manifest_sha256``
``build_forecast_record`` / ``validate_forecast_record``
``validate_forecast_package`` / ``validate_store``
``append_forecast_records`` / ``read_forecast_records``
``build_final_label`` / ``validate_final_label`` / ``validate_final_package``
``build_example_bundle`` (versioned normal pair + official zero + abstention)
"""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

CONTRACT_VERSION = "prospective-2027-contract-1"
MANIFEST_VERSION = "prospective-2027-manifest-1"
FORECAST_RECORD_VERSION = "prospective-2027-forecast-record-1"
FINAL_LABEL_VERSION = "prospective-2027-final-label-1"
FINAL_PACKAGE_VERSION = "prospective-2027-final-package-1"
STORE_VERSION = "prospective-2027-forecast-store-1"
ENVELOPE_VERSION = "prospective-2027-envelope-1"

PROTOCOL_ID = "prospective-workload-2027"
PROTOCOL_VERSION = 1

DRAW_COUNT = 320
BOOTSTRAP_SEED = 20261220
BOOTSTRAP_REPLICATES = 2000

PRIMARY_LEAGUE = "1411448359499075584"
# Frozen primary scoring weights (same canonical order/values as Task 2).
PRIMARY_WEIGHTS = {
    "ast": 0.75, "blk": 1.5, "bonus_ast_15p": 3.0, "bonus_pt_40p": 2.5,
    "bonus_pt_50p": 5.0, "bonus_reb_20p": 3.0, "dd": 1.25, "dreb": 0.5,
    "ff": -1.0, "fga": 0.15, "fgmi": -0.2, "oreb": 0.7, "pts": 0.5,
    "reb": 0.0, "stl": 1.5, "td": 2.5, "tf": -0.5, "to": -0.5,
    "tpm": 0.4,
}
SCORING_REVISION = "37f110a6426b573b"
# Strict-beat FPTS threshold grid frozen for Task 2 and carried forward.
THRESHOLDS = (10.6, 16.5, 19.95, 22.35)

# Forecast statuses.  Result-bearing statuses carry a ``result`` block;
# abstention statuses must not.  ``diagnostic`` marks a usable reconstruction
# that is not a verified serving output and can never qualify an arm for
# release; the same is true of any record whose provenance kind is not
# ``serving``.
FORECAST_STATUS_ISSUED = "issued"
FORECAST_STATUS_FALLBACK = "fallback"
FORECAST_STATUS_OFFICIAL_ZERO = "official_status_zero"
FORECAST_STATUS_DIAGNOSTIC = "diagnostic"
FORECAST_STATUS_ABSTAINED = "abstained"
FORECAST_STATUS_ERROR = "error"
FORECAST_STATUSES = (
    FORECAST_STATUS_ISSUED,
    FORECAST_STATUS_FALLBACK,
    FORECAST_STATUS_OFFICIAL_ZERO,
    FORECAST_STATUS_DIAGNOSTIC,
    FORECAST_STATUS_ABSTAINED,
    FORECAST_STATUS_ERROR,
)
FORECAST_RESULT_STATUSES = (
    FORECAST_STATUS_ISSUED,
    FORECAST_STATUS_FALLBACK,
    FORECAST_STATUS_OFFICIAL_ZERO,
    FORECAST_STATUS_DIAGNOSTIC,
)
FORECAST_ABSTENTION_STATUSES = (
    FORECAST_STATUS_ABSTAINED,
    FORECAST_STATUS_ERROR,
)

PROVENANCE_KINDS = ("serving", "retrospective_diagnostic", "fixture")

# Final outcome states.  The first two are verified labels; the rest are
# explicit missing states carrying a distinct reason.
OUTCOME_VERIFIED_PLAYED = "verified_played"
OUTCOME_VERIFIED_DNP = "verified_dnp"
OUTCOME_PENDING = "pending"
OUTCOME_MISSING = "missing"
OUTCOME_UNVERIFIED = "unverified"
OUTCOME_STATES = (
    OUTCOME_VERIFIED_PLAYED,
    OUTCOME_VERIFIED_DNP,
    OUTCOME_PENDING,
    OUTCOME_MISSING,
    OUTCOME_UNVERIFIED,
)
VERIFIED_OUTCOME_STATES = (OUTCOME_VERIFIED_PLAYED, OUTCOME_VERIFIED_DNP)

# Reasons that must remain distinct in coverage accounting.  Free-form reason
# codes are allowed, but these canonical codes are recognised by the grader
# and documented in the protocol.
REASON_OFFICIAL_ZERO = "official_doubtful_or_out"
REASON_ABSTAINED_NO_HISTORY = "abstained_no_personal_history"
REASON_ABSTAINED_MISSING_EVIDENCE = "abstained_missing_evidence"
REASON_ABSTAINED_POST_TIP = "abstained_post_tip_issuance"
REASON_ABSTAINED_UNVERIFIED_TIPOFF = "abstained_unverified_tipoff"
REASON_ABSTAINED_INFEASIBLE = "abstained_infeasible_input"
REASON_EXCLUDED_REVISED_IDENTITY = "excluded_revised_game_identity"
REASON_EXCLUDED_UNVERIFIED_TIPOFF = "excluded_unverified_tipoff"
REASON_PENDING_FINAL = "pending_final"
REASON_MISSING_FINAL = "missing_final"
REASON_UNVERIFIED_FINAL = "unverified_final"
REASON_VERIFIED_DNP = "verified_nonappearance"
REASON_VERIFIED_PLAYED = "verified_played_final"
REASON_MISSING_FORECAST = "missing_forecast"

MAX_PLAYER_MINUTES = 72.0
MAX_DRAWS = 2000
MIN_DRAWS = 1

_SEASON_RE = re.compile(r"^[0-9]{4}$")
_GAME_RE = re.compile(r"^[0-9]{10}$")
_PLAYER_RE = re.compile(r"^[0-9]{1,16}$")
_LEAGUE_RE = re.compile(r"^[0-9]{1,32}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_REV_RE = re.compile(r"^[0-9a-f]{16}$")
_DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_UTC_RE = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,6})?Z$"
)
_SLOT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,23}$")


class ContractError(ValueError):
    """Raised when a contract object is invalid."""

    def __init__(self, errors, *, kind="contract"):
        if isinstance(errors, str):
            errors = [errors]
        self.errors = list(errors)
        self.kind = kind
        super().__init__(
            f"{kind} validation failed: " + "; ".join(self.errors[:8])
            + (" ..." if len(self.errors) > 8 else "")
        )


class ConflictingDuplicateError(ContractError):
    """Raised when the same row key is presented with different content."""

    def __init__(self, conflicts):
        self.conflicts = list(conflicts)
        super().__init__(
            [f"conflicting duplicate {item['key']} (existing "
             f"{item['existingSha256']}, new {item['newSha256']})"
             for item in self.conflicts],
            kind="conflicting_duplicate",
        )


# ---------------------------------------------------------------------------
# Canonical JSON and time helpers
# ---------------------------------------------------------------------------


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


def utc_now() -> str:
    return iso_utc(datetime.now(timezone.utc))


def parse_utc(value) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        parsed = datetime.fromisoformat(text)
    else:
        raise ValueError(f"not a UTC timestamp: {value!r}")
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp must be timezone-aware: {value!r}")
    return parsed.astimezone(timezone.utc)


def iso_utc(value, *, microseconds=False) -> str:
    parsed = parse_utc(value)
    parsed = parsed.replace(microsecond=parsed.microsecond if microseconds else 0)
    text = parsed.strftime("%Y-%m-%dT%H:%M:%S")
    if parsed.microsecond:
        text += f".{parsed.microsecond:06d}"
    return text + "Z"


def _utc_ok(value) -> bool:
    if not isinstance(value, str) or not _UTC_RE.match(value):
        return False
    try:
        parse_utc(value)
    except ValueError:
        return False
    return True


def origin_slot(slot_name: str, scheduled_origin_utc) -> str:
    """Return ``"<slotName>@<scheduledOriginUtc>"`` in canonical form."""
    if not isinstance(slot_name, str) or not _SLOT_NAME_RE.match(slot_name):
        raise ValueError(f"invalid slot name: {slot_name!r}")
    return f"{slot_name}@{iso_utc(scheduled_origin_utc)}"


def parse_origin_slot(value) -> tuple[str, str]:
    if not isinstance(value, str) or "@" not in value:
        raise ValueError(f"invalid origin slot: {value!r}")
    name, _, origin = value.partition("@")
    if not _SLOT_NAME_RE.match(name) or not _utc_ok(origin):
        raise ValueError(f"invalid origin slot: {value!r}")
    return name, origin


def h24_origin(tipoff_utc, *, slot_name="H24", offset_hours=24) -> str:
    """Scheduled origin slot 24 hours before an origin-known tipoff."""
    origin = parse_utc(tipoff_utc) - timedelta(hours=float(offset_hours))
    return origin_slot(slot_name, origin)


def minutes_apart(left, right) -> float:
    return abs((parse_utc(left) - parse_utc(right)).total_seconds()) / 60.0


def within_publication_window(actual_issue_utc, scheduled_origin_utc,
                              tolerance_minutes=30.0) -> bool:
    """True when actual publication is within tolerance of the origin slot."""
    return minutes_apart(actual_issue_utc, scheduled_origin_utc) <= \
        float(tolerance_minutes) + 1e-9


# ---------------------------------------------------------------------------
# Scoring identity and exact box line validation
# ---------------------------------------------------------------------------


def scoring_revision(weights) -> str:
    return sha256_canonical(dict(weights))[:16]


def scoring_block(weights=None, *, league=PRIMARY_LEAGUE,
                  revision=None) -> dict:
    weights = dict(PRIMARY_WEIGHTS if weights is None else weights)
    computed = scoring_revision(weights)
    revision = computed if revision is None else revision
    return {
        "league": str(league),
        "scoringRevision": revision,
        "weights": {str(k): float(v) for k, v in weights.items()},
    }


def validate_scoring_block(scoring) -> list[str]:
    errors: list[str] = []
    if not isinstance(scoring, dict):
        return ["scoring must be an object"]
    league = scoring.get("league")
    if not isinstance(league, str) or not _LEAGUE_RE.match(league):
        errors.append("scoring.league must be a numeric league id string")
    weights = scoring.get("weights")
    if not isinstance(weights, dict) or not weights:
        errors.append("scoring.weights must be a non-empty object")
        return errors
    try:
        for key, value in weights.items():
            if not isinstance(key, str) or not key:
                errors.append("scoring.weights keys must be non-empty strings")
                break
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(float(value)):
                errors.append(f"scoring.weights[{key!r}] must be a finite number")
                break
        computed = scoring_revision(weights)
    except Exception as exc:  # pragma: no cover - defensive
        errors.append(f"scoring.weights cannot be hashed: {exc}")
        return errors
    revision = scoring.get("revision")
    if revision is None:
        revision = scoring.get("scoringRevision")
    if revision != computed:
        errors.append(
            "scoring revision mismatch: declared "
            f"{revision!r} but weights hash to {computed!r}"
        )
    return errors


def _resolve_box_line(line, weights, *, context):
    """Validate one coherent canonical box line and return (canonical, fpts)."""
    from . import model as model_module
    from . import scoring_line

    canonical = scoring_line.validate_scoring_line(
        line, require_complete=True, context=context)
    fpts = float(model_module.score(canonical, dict(weights)))
    return canonical, fpts


def validate_box_lines(box_lines, *, weights=None, expected_fpts=None,
                       draw_count=None) -> tuple[list[dict], list[float], list[str]]:
    """Validate coherent box lines and return canonical lines and FPTS.

    Stat identities (points, rebounds, derived fields and bonuses) are checked
    by the released ``scoring_line`` validator; exact league rescoring uses
    the manifest scoring weights.  When ``expected_fpts`` is supplied, every
    draw's rescored FPTS must match it exactly (within 1e-9).
    """
    errors: list[str] = []
    weights = dict(PRIMARY_WEIGHTS if weights is None else weights)
    lines = list(box_lines or [])
    canonical: list[dict] = []
    fpts: list[float] = []
    if draw_count is not None and len(lines) != int(draw_count):
        errors.append(
            f"boxLines length {len(lines)} != drawCount {draw_count}")
        return canonical, fpts, errors
    for index, line in enumerate(lines):
        try:
            canonical_line, score = _resolve_box_line(
                line, weights, context=f"boxLines[{index}]")
        except Exception as exc:  # noqa: BLE001 - contract error surface
            errors.append(f"boxLines[{index}]: {exc}")
            continue
        canonical.append(canonical_line)
        fpts.append(score)
        if expected_fpts is not None:
            try:
                expected = float(expected_fpts[index])
            except (TypeError, ValueError, IndexError):
                errors.append(f"fpts[{index}] is not numeric")
                continue
            if not math.isfinite(expected):
                errors.append(f"fpts[{index}] is not finite")
            elif abs(score - expected) > 1e-9:
                errors.append(
                    f"fpts[{index}]={expected:.10f} does not equal exact "
                    f"rescored box line {score:.10f}")
    return canonical, fpts, errors


# ---------------------------------------------------------------------------
# Canonical case
# ---------------------------------------------------------------------------

_CASE_REQUIRED = (
    "season", "gameId", "playerId", "league", "scoringRevision",
    "originSlot", "slotName", "scheduledOriginUtc",
)
_CASE_OPTIONAL = ("scheduledTipoffUtc", "targetDate")
_CASE_FIELDS = frozenset(_CASE_REQUIRED + _CASE_OPTIONAL + ("caseKey",))


def case_key(case) -> str:
    """Canonical case key: season|gameId|playerId|scoringRevision|originSlot."""
    return "|".join((
        str(case["season"]), str(case["gameId"]), str(case["playerId"]),
        str(case["scoringRevision"]), str(case["originSlot"]),
    ))


def build_case(*, season, gameId, playerId, league=PRIMARY_LEAGUE,
               scoringRevision=SCORING_REVISION, slotName, scheduledOriginUtc,
               scheduledTipoffUtc=None, targetDate=None) -> dict:
    """Build a canonical case dict with normalized fields."""
    season_text = str(season)
    game_text = str(gameId)
    player_text = str(playerId)
    league_text = str(league)
    revision_text = str(scoringRevision)
    slot_text = str(slotName)
    origin_text = iso_utc(scheduledOriginUtc)
    slot = origin_slot(slot_text, origin_text)
    payload = {
        "season": season_text,
        "gameId": game_text,
        "playerId": player_text,
        "league": league_text,
        "scoringRevision": revision_text,
        "originSlot": slot,
        "slotName": slot_text,
        "scheduledOriginUtc": origin_text,
    }
    if scheduledTipoffUtc is not None:
        payload["scheduledTipoffUtc"] = iso_utc(scheduledTipoffUtc)
    if targetDate is not None:
        payload["targetDate"] = str(targetDate)
    payload["caseKey"] = case_key(payload)
    errors = validate_case(payload)
    if errors:
        raise ContractError(errors, kind="case")
    return payload


def validate_case(case, *, manifest=None) -> list[str]:
    errors: list[str] = []
    if not isinstance(case, dict):
        return ["case must be an object"]
    unknown = sorted(set(case) - _CASE_FIELDS)
    if unknown:
        errors.append(f"case has unknown fields: {unknown}")
    for field in _CASE_REQUIRED:
        if field not in case:
            errors.append(f"case missing required field {field!r}")
    if errors:
        return errors
    if not isinstance(case["season"], str) or not _SEASON_RE.match(case["season"]):
        errors.append("case.season must be a 4-digit season label")
    if not isinstance(case["gameId"], str) or not _GAME_RE.match(case["gameId"]):
        errors.append("case.gameId must be a 10-digit NBA game id string")
    if not isinstance(case["playerId"], str) or not _PLAYER_RE.match(case["playerId"]):
        errors.append("case.playerId must be a numeric NBA player id string")
    if not isinstance(case["league"], str) or not _LEAGUE_RE.match(case["league"]):
        errors.append("case.league must be a numeric league id string")
    if not isinstance(case["scoringRevision"], str) or \
            not _REV_RE.match(case["scoringRevision"]):
        errors.append("case.scoringRevision must be a 16-hex scoring revision")
    slot_name = case["slotName"]
    if not isinstance(slot_name, str) or not _SLOT_NAME_RE.match(slot_name):
        errors.append("case.slotName must be a short slot name")
    if not _utc_ok(case["scheduledOriginUtc"]):
        errors.append("case.scheduledOriginUtc must be canonical UTC")
    if "scheduledTipoffUtc" in case and not _utc_ok(case["scheduledTipoffUtc"]):
        errors.append("case.scheduledTipoffUtc must be canonical UTC")
    if "targetDate" in case and (
            not isinstance(case["targetDate"], str)
            or not _DATE_RE.match(case["targetDate"])):
        errors.append("case.targetDate must be YYYY-MM-DD")
    if errors:
        return errors
    expected_slot = f"{slot_name}@{case['scheduledOriginUtc']}"
    if case["originSlot"] != expected_slot:
        errors.append(
            "case.originSlot must equal slotName@scheduledOriginUtc "
            f"({expected_slot!r})")
    expected_key = "|".join((
        case["season"], case["gameId"], case["playerId"],
        case["scoringRevision"], case["originSlot"]))
    if case.get("caseKey") != expected_key:
        errors.append(f"case.caseKey must equal {expected_key!r}")
    if manifest is not None:
        scoring = manifest.get("scoring") or {}
        if case["scoringRevision"] != scoring.get("scoringRevision"):
            errors.append(
                "case.scoringRevision does not match manifest scoring revision "
                f"({case['scoringRevision']!r} != {scoring.get('scoringRevision')!r})"
            )
        if case["league"] != scoring.get("league"):
            errors.append(
                "case.league does not match manifest scoring league "
                f"({case['league']!r} != {scoring.get('league')!r})")
        # targetDate is the NBA game date (US local); UTC tipoff may fall on
        # the next UTC day, so the two are recorded independently.
    return errors


def player_game_key(season, gameId, playerId) -> str:
    return f"{season}|{gameId}|{playerId}"


def outcome_id(targetDate, gameId, playerId) -> str:
    return f"{targetDate}|{gameId}|{playerId}"


def parse_outcome_id(value) -> tuple[str, str, str]:
    parts = str(value).split("|")
    if len(parts) != 3 or not _DATE_RE.match(parts[0]) or \
            not _GAME_RE.match(parts[1]) or not _PLAYER_RE.match(parts[2]):
        raise ValueError(f"invalid outcomeId: {value!r}")
    return parts[0], parts[1], parts[2]


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

_MANIFEST_REQUIRED = (
    "manifestVersion", "contractVersion", "protocol", "representation",
    "scoring", "candidateArtifacts", "sourceHashes", "fitHashes", "drawCount",
    "seed", "originPolicy", "cutoffPolicy",
)


def build_manifest(*, protocol, representation=None, scoring=None,
                   candidateArtifacts, sourceHashes, fitHashes,
                   originPolicy, cutoffPolicy, seed=None,
                   drawCount=DRAW_COUNT, eligibility=None, gates=None,
                   stopDate=None, secondaryLeadWindows=None,
                   labels=None, extra=None) -> dict:
    """Build a manifest and validate it."""
    if isinstance(protocol, str):
        protocol = {"id": protocol, "version": PROTOCOL_VERSION,
                    "status": "draft"}
    representation = representation or {
        "version": "aligned-draws-1",
        "drawCount": int(drawCount),
        "drawIds": f"0..{int(drawCount) - 1}",
        "fields": ["minutes", "fpts"],
    }
    scoring = scoring or scoring_block()
    seed = seed or {
        "bootstrapSeed": BOOTSTRAP_SEED,
        "bootstrapReplicates": BOOTSTRAP_REPLICATES,
        "caseSeedPolicy": (
            "deterministic per canonical case; identical aligned draw IDs "
            "across arms"),
    }
    payload = {
        "manifestVersion": MANIFEST_VERSION,
        "contractVersion": CONTRACT_VERSION,
        "protocol": protocol,
        "representation": representation,
        "scoring": scoring,
        "candidateArtifacts": candidateArtifacts,
        "sourceHashes": sourceHashes,
        "fitHashes": fitHashes,
        "drawCount": int(drawCount),
        "seed": seed,
        "originPolicy": originPolicy,
        "cutoffPolicy": cutoffPolicy,
    }
    if eligibility is not None:
        payload["eligibility"] = eligibility
    if gates is not None:
        payload["gates"] = gates
    if stopDate is not None:
        payload["stopDate"] = str(stopDate)
    if secondaryLeadWindows is not None:
        payload["secondaryLeadWindows"] = secondaryLeadWindows
    if labels is not None:
        payload["labels"] = labels
    if extra:
        for key, value in dict(extra).items():
            if key in payload:
                raise ContractError([f"extra would overwrite {key!r}"],
                                    kind="manifest")
            payload[key] = value
    errors = validate_manifest(payload)
    if errors:
        raise ContractError(errors, kind="manifest")
    return payload


def manifest_sha256(manifest) -> str:
    return sha256_canonical(manifest)


def validate_manifest(manifest) -> list[str]:
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["manifest must be an object"]
    for field in _MANIFEST_REQUIRED:
        if field not in manifest:
            errors.append(f"manifest missing required field {field!r}")
    if errors:
        return errors
    if manifest["manifestVersion"] != MANIFEST_VERSION:
        errors.append(
            f"manifestVersion must be {MANIFEST_VERSION!r}")
    if manifest["contractVersion"] != CONTRACT_VERSION:
        errors.append(f"contractVersion must be {CONTRACT_VERSION!r}")
    protocol = manifest["protocol"]
    if not isinstance(protocol, dict):
        errors.append("protocol must be an object")
    else:
        if not isinstance(protocol.get("id"), str) or not protocol["id"].strip():
            errors.append("protocol.id must be a non-empty string")
        version = protocol.get("version")
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            errors.append("protocol.version must be a positive integer")
        if protocol.get("status") not in ("draft", "frozen"):
            errors.append("protocol.status must be 'draft' or 'frozen'")
    draw_count = manifest["drawCount"]
    if isinstance(draw_count, bool) or not isinstance(draw_count, int) or \
            not (MIN_DRAWS <= draw_count <= MAX_DRAWS):
        errors.append(
            f"drawCount must be an integer in [{MIN_DRAWS}, {MAX_DRAWS}]")
        draw_count = None
    representation = manifest["representation"]
    if not isinstance(representation, dict):
        errors.append("representation must be an object")
    else:
        if not isinstance(representation.get("version"), str) or \
                not representation["version"].strip():
            errors.append("representation.version must be a non-empty string")
        if draw_count is not None and representation.get("drawCount") != draw_count:
            errors.append("representation.drawCount must equal drawCount")
        fields = representation.get("fields")
        if not isinstance(fields, list) or not fields or \
                not all(isinstance(item, str) and item for item in fields):
            errors.append("representation.fields must be a non-empty list of strings")
        elif "minutes" not in fields:
            errors.append("representation.fields must include 'minutes'")
        elif "fpts" not in fields and "boxLines" not in fields:
            errors.append(
                "representation.fields must include 'fpts' or 'boxLines'")
    scoring_errors = validate_scoring_block(manifest["scoring"])
    errors.extend(scoring_errors)
    artifacts = manifest["candidateArtifacts"]
    if not isinstance(artifacts, dict) or not artifacts:
        errors.append("candidateArtifacts must be a non-empty object")
    else:
        for arm, info in artifacts.items():
            if not isinstance(arm, str) or not arm:
                errors.append("candidateArtifacts keys must be non-empty strings")
                break
            if not isinstance(info, dict):
                errors.append(f"candidateArtifacts[{arm!r}] must be an object")
                break
            if not isinstance(info.get("version"), str) or not info["version"].strip():
                errors.append(
                    f"candidateArtifacts[{arm!r}].version must be non-empty")
                break
            sha = info.get("sha256")
            if sha is not None and (not isinstance(sha, str) or not _SHA_RE.match(sha)):
                errors.append(
                    f"candidateArtifacts[{arm!r}].sha256 must be 64-hex")
                break
    for field in ("sourceHashes", "fitHashes"):
        block = manifest[field]
        if not isinstance(block, dict):
            errors.append(f"{field} must be an object")
            continue
        if not block:
            errors.append(f"{field} must be non-empty")
            continue
        for key, value in block.items():
            if not isinstance(key, str) or not key:
                errors.append(f"{field} keys must be non-empty strings")
                break
            if isinstance(value, str):
                if not _SHA_RE.match(value):
                    errors.append(f"{field}[{key!r}] must be a 64-hex sha256")
                    break
            elif isinstance(value, dict):
                sha = value.get("sha256")
                if sha is not None and (
                        not isinstance(sha, str) or not _SHA_RE.match(sha)):
                    errors.append(f"{field}[{key!r}].sha256 must be 64-hex")
                    break
                if "cutoffUtc" in value and not _utc_ok(value["cutoffUtc"]):
                    errors.append(f"{field}[{key!r}].cutoffUtc must be UTC")
                    break
            else:
                errors.append(
                    f"{field}[{key!r}] must be a sha256, object, or null")
                break
    seed = manifest["seed"]
    if not isinstance(seed, dict):
        errors.append("seed must be an object")
    else:
        for field in ("bootstrapSeed", "bootstrapReplicates"):
            value = seed.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                errors.append(f"seed.{field} must be a non-negative integer")
        if not isinstance(seed.get("caseSeedPolicy"), str) or \
                not seed["caseSeedPolicy"].strip():
            errors.append("seed.caseSeedPolicy must be a non-empty string")
    origin = manifest["originPolicy"]
    if not isinstance(origin, dict):
        errors.append("originPolicy must be an object")
    else:
        slot = origin.get("primarySlot")
        if not isinstance(slot, str) or not _SLOT_NAME_RE.match(slot):
            errors.append("originPolicy.primarySlot must be a slot name")
        offset = origin.get("slotOffsetHours")
        if isinstance(offset, bool) or not isinstance(offset, (int, float)) or \
                offset < 0:
            errors.append("originPolicy.slotOffsetHours must be non-negative")
        tol = origin.get("publicationToleranceMinutes")
        if isinstance(tol, bool) or not isinstance(tol, (int, float)) or tol < 0:
            errors.append(
                "originPolicy.publicationToleranceMinutes must be non-negative")
        if not isinstance(origin.get("requirePublicationBeforeTipoff", True), bool):
            errors.append(
                "originPolicy.requirePublicationBeforeTipoff must be boolean")
        secondary = origin.get("secondarySlots", [])
        if not isinstance(secondary, list):
            errors.append("originPolicy.secondarySlots must be a list")
    cutoff = manifest["cutoffPolicy"]
    if not isinstance(cutoff, dict):
        errors.append("cutoffPolicy must be an object")
    else:
        for field in ("fitCutoff", "consumedSourceCutoff"):
            if not isinstance(cutoff.get(field), str) or not cutoff[field].strip():
                errors.append(f"cutoffPolicy.{field} must be a non-empty string")
    if not isinstance(manifest.get("labels", {}), dict):
        errors.append("labels must be an object when present")
    return errors


# ---------------------------------------------------------------------------
# Forecast records
# ---------------------------------------------------------------------------

_FORECAST_REQUIRED = (
    "recordType", "contractVersion", "recordVersion", "manifestSha256",
    "case", "arm", "forecastRevision", "actualIssueUtc", "verifiedTipoffUtc",
    "scheduleRevision", "fitCutoffUtc", "consumedSourceCutoffUtc",
    "evidenceIds", "provenance", "status", "reason", "diagnostic",
)


def forecast_record_key(record) -> str:
    case = record["case"]
    return f"{record['arm']}|{case['caseKey']}|rev{record['forecastRevision']}"


def forecast_content_sha256(record) -> str:
    payload = {key: value for key, value in record.items()
               if key not in ("contentSha256",)}
    return sha256_canonical(payload)


def build_forecast_record(*, manifest, case, arm, forecastRevision=1,
                          actualIssueUtc, verifiedTipoffUtc, scheduleRevision,
                          fitCutoffUtc=None, consumedSourceCutoffUtc,
                          evidenceIds=(), provenance, status, reason=None,
                          result=None, fallback=None, diagnostic=None,
                          extra=None) -> dict:
    """Build a canonical immutable forecast record and validate it."""
    manifest_errors = validate_manifest(manifest)
    if manifest_errors:
        raise ContractError(manifest_errors, kind="manifest")
    provenance = dict(provenance or {})
    if diagnostic is None:
        diagnostic = provenance.get("kind") == "retrospective_diagnostic"
    record = {
        "recordType": "forecast",
        "contractVersion": CONTRACT_VERSION,
        "recordVersion": FORECAST_RECORD_VERSION,
        "manifestSha256": manifest_sha256(manifest),
        "case": case,
        "arm": str(arm),
        "forecastRevision": int(forecastRevision),
        "actualIssueUtc": actualIssueUtc,
        "verifiedTipoffUtc": verifiedTipoffUtc,
        "scheduleRevision": scheduleRevision,
        "fitCutoffUtc": fitCutoffUtc,
        "consumedSourceCutoffUtc": consumedSourceCutoffUtc,
        "evidenceIds": list(evidenceIds),
        "provenance": provenance,
        "status": status,
        "reason": reason,
        "diagnostic": bool(diagnostic),
    }
    if result is not None:
        record["result"] = result
    if fallback is not None:
        record["fallback"] = fallback
    if extra:
        for key, value in dict(extra).items():
            if key in record:
                raise ContractError([f"extra would overwrite {key!r}"],
                                    kind="record")
            record[key] = value
    errors = validate_forecast_record(record, manifest=manifest)
    if errors:
        raise ContractError(errors, kind="record")
    record["contentSha256"] = forecast_content_sha256(record)
    return record


def _validate_provenance(provenance, diagnostic, errors) -> None:
    if not isinstance(provenance, dict):
        errors.append("provenance must be an object")
        return
    kind = provenance.get("kind")
    if kind not in PROVENANCE_KINDS:
        errors.append(f"provenance.kind must be one of {PROVENANCE_KINDS}")
    if not isinstance(provenance.get("source"), str) or \
            not provenance["source"].strip():
        errors.append("provenance.source must be a non-empty string")
    if not isinstance(provenance.get("modelVersion"), str) or \
            not provenance["modelVersion"].strip():
        errors.append("provenance.modelVersion must be a non-empty string")
    calibration = provenance.get("calibration")
    if not isinstance(calibration, dict):
        errors.append("provenance.calibration must be an object")
    elif not isinstance(calibration.get("applied"), bool):
        errors.append("provenance.calibration.applied must be boolean")
    consumed = provenance.get("consumedEvidence")
    if not isinstance(consumed, (dict, list)):
        errors.append("provenance.consumedEvidence must be an object or list")
    if diagnostic and kind == "serving":
        errors.append("diagnostic records cannot have provenance.kind='serving'")
    if kind == "retrospective_diagnostic" and not diagnostic:
        errors.append(
            "provenance.kind='retrospective_diagnostic' requires diagnostic=true")


def _validate_result(result, *, draw_count, weights, errors) -> None:
    if not isinstance(result, dict):
        errors.append("result must be an object")
        return
    draw_ids = result.get("drawIds")
    expected_ids = list(range(int(draw_count)))
    if not isinstance(draw_ids, list) or draw_ids != expected_ids:
        errors.append(
            f"result.drawIds must be the aligned list 0..{int(draw_count) - 1}")
    minutes = result.get("minutes")
    if not isinstance(minutes, list) or len(minutes) != int(draw_count):
        errors.append(
            f"result.minutes must be a list of {int(draw_count)} finite numbers")
        minutes = None
    else:
        for index, value in enumerate(minutes):
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(float(value)) or float(value) < 0 \
                    or float(value) > MAX_PLAYER_MINUTES:
                errors.append(
                    f"result.minutes[{index}] must be finite in "
                    f"[0, {MAX_PLAYER_MINUTES}]")
                break
    fpts = result.get("fpts")
    box_lines = result.get("boxLines")
    if fpts is None and box_lines is None:
        errors.append("result must carry fpts or boxLines")
    if fpts is not None:
        if not isinstance(fpts, list) or len(fpts) != int(draw_count):
            errors.append(
                f"result.fpts must be a list of {int(draw_count)} finite numbers")
        else:
            for index, value in enumerate(fpts):
                if isinstance(value, bool) or not isinstance(value, (int, float)) \
                        or not math.isfinite(float(value)):
                    errors.append(f"result.fpts[{index}] must be finite")
                    break
    if box_lines is not None:
        if not isinstance(box_lines, list):
            errors.append("result.boxLines must be a list")
        else:
            _, _, box_errors = validate_box_lines(
                box_lines, weights=weights,
                expected_fpts=fpts if fpts is not None else None,
                draw_count=draw_count)
            errors.extend(f"result.{item}" for item in box_errors)
    joint = result.get("jointGroupIds")
    if joint is not None:
        if not isinstance(joint, list) or len(joint) != int(draw_count):
            errors.append(
                f"result.jointGroupIds must be a list of {int(draw_count)} ids")
        elif not all(isinstance(item, (str, int)) and not isinstance(item, bool)
                     for item in joint):
            errors.append("result.jointGroupIds entries must be strings or ints")


def validate_forecast_record(record, *, manifest=None, draw_count=None) -> list[str]:
    errors: list[str] = []
    if not isinstance(record, dict):
        return ["forecast record must be an object"]
    for field in _FORECAST_REQUIRED:
        if field not in record:
            errors.append(f"forecast record missing required field {field!r}")
    if errors:
        return errors
    if record["recordType"] != "forecast":
        errors.append("recordType must be 'forecast'")
    if record["recordVersion"] != FORECAST_RECORD_VERSION:
        errors.append(f"recordVersion must be {FORECAST_RECORD_VERSION!r}")
    if record["contractVersion"] != CONTRACT_VERSION:
        errors.append(f"contractVersion must be {CONTRACT_VERSION!r}")
    if not isinstance(record["arm"], str) or not record["arm"].strip():
        errors.append("arm must be a non-empty string")
    revision = record["forecastRevision"]
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        errors.append("forecastRevision must be a positive integer")
    if not _utc_ok(record["actualIssueUtc"]):
        errors.append("actualIssueUtc must be canonical UTC")
    if not _utc_ok(record["verifiedTipoffUtc"]):
        errors.append("verifiedTipoffUtc must be canonical UTC")
    if not isinstance(record["scheduleRevision"], str) or \
            not record["scheduleRevision"].strip():
        errors.append("scheduleRevision must be a non-empty string")
    if record["fitCutoffUtc"] is not None and not _utc_ok(record["fitCutoffUtc"]):
        errors.append("fitCutoffUtc must be canonical UTC or null")
    if not _utc_ok(record["consumedSourceCutoffUtc"]):
        errors.append("consumedSourceCutoffUtc must be canonical UTC")
    evidence = record["evidenceIds"]
    if not isinstance(evidence, list) or not all(
            isinstance(item, str) and item for item in evidence):
        errors.append("evidenceIds must be a list of non-empty strings")
    status = record["status"]
    if status not in FORECAST_STATUSES:
        errors.append(f"status must be one of {FORECAST_STATUSES}")
    diagnostic = record["diagnostic"]
    if not isinstance(diagnostic, bool):
        errors.append("diagnostic must be boolean")
        diagnostic = False
    _validate_provenance(record["provenance"], diagnostic, errors)
    reason = record["reason"]
    if reason is not None and not isinstance(reason, str):
        errors.append("reason must be a string or null")
    if status in FORECAST_RESULT_STATUSES:
        if "result" not in record:
            errors.append(f"status={status!r} requires a result block")
        if status == FORECAST_STATUS_FALLBACK:
            fallback = record.get("fallback")
            if not isinstance(fallback, dict) or not isinstance(
                    fallback.get("source"), str) or \
                    not fallback["source"].strip() or \
                    not isinstance(fallback.get("reason"), str) or \
                    not fallback["reason"].strip():
                errors.append(
                    "fallback status requires fallback.source and "
                    "fallback.reason")
        if status == FORECAST_STATUS_OFFICIAL_ZERO and \
                (not isinstance(reason, str) or not reason.strip()):
            errors.append(
                "official_status_zero requires a non-empty reason")
        if status == FORECAST_STATUS_DIAGNOSTIC and not diagnostic:
            errors.append("status='diagnostic' requires diagnostic=true")
    else:
        if record.get("result") is not None:
            errors.append(f"status={status!r} must not carry a result")
        if not isinstance(reason, str) or not reason.strip():
            errors.append(f"status={status!r} requires a non-empty reason")
        if "fallback" in record and record["fallback"] is not None:
            errors.append(f"status={status!r} must not carry fallback metadata")
    if manifest is not None:
        manifest_errors = validate_manifest(manifest)
        if manifest_errors:
            errors.extend(f"manifest: {item}" for item in manifest_errors)
        else:
            expected_manifest_sha = manifest_sha256(manifest)
            if record["manifestSha256"] != expected_manifest_sha:
                errors.append(
                    "manifestSha256 does not match the supplied manifest")
            scoring = manifest["scoring"]
            case_errors = validate_case(record["case"], manifest=manifest)
            errors.extend(f"case: {item}" for item in case_errors)
            if record["arm"] not in manifest["candidateArtifacts"]:
                errors.append(
                    f"arm {record['arm']!r} is not declared in manifest "
                    "candidateArtifacts")
            if draw_count is None:
                draw_count = manifest["drawCount"]
            if record["status"] in FORECAST_RESULT_STATUSES:
                weights = scoring.get("weights", PRIMARY_WEIGHTS)
                _validate_result(record.get("result"), draw_count=draw_count,
                                 weights=weights, errors=errors)
            # Cutoffs must not postdate actual issuance; consumed inputs are
            # origin-known, so they must be known by the origin slot.
            if _utc_ok(record["actualIssueUtc"]):
                actual = parse_utc(record["actualIssueUtc"])
                if record["fitCutoffUtc"] is not None and \
                        _utc_ok(record["fitCutoffUtc"]) and \
                        parse_utc(record["fitCutoffUtc"]) > actual:
                    errors.append("fitCutoffUtc must not postdate actual issue")
                if _utc_ok(record["consumedSourceCutoffUtc"]):
                    consumed = parse_utc(record["consumedSourceCutoffUtc"])
                    if consumed > actual:
                        errors.append(
                            "consumedSourceCutoffUtc must not postdate actual "
                            "issue")
                    origin = parse_utc(record["case"]["scheduledOriginUtc"])
                    if consumed > origin:
                        errors.append(
                            "consumedSourceCutoffUtc must not postdate the "
                            "scheduled origin slot (origin-known inputs)")
                    if record["fitCutoffUtc"] is not None and \
                            _utc_ok(record["fitCutoffUtc"]) and \
                            parse_utc(record["fitCutoffUtc"]) > origin:
                        errors.append(
                            "fitCutoffUtc must not postdate the scheduled "
                            "origin slot (origin-known fit)")
                if _utc_ok(record["case"].get("scheduledOriginUtc", "")) and \
                        parse_utc(record["case"]["scheduledOriginUtc"]) > \
                        parse_utc(record["verifiedTipoffUtc"]):
                    errors.append(
                        "scheduledOriginUtc must not postdate verifiedTipoffUtc")
            if _utc_ok(record["actualIssueUtc"]) and \
                    _utc_ok(record["verifiedTipoffUtc"]) and \
                    parse_utc(record["actualIssueUtc"]) > \
                    parse_utc(record["verifiedTipoffUtc"]):
                flag = record.get("lateIssuance")
                if flag is not True:
                    errors.append(
                        "actualIssueUtc postdates verifiedTipoffUtc; post-tip "
                        "issuance must set lateIssuance=true")
    else:
        case_errors = validate_case(record["case"])
        errors.extend(f"case: {item}" for item in case_errors)
        if record["status"] in FORECAST_RESULT_STATUSES:
            draw_count = draw_count or DRAW_COUNT
            _validate_result(record.get("result"), draw_count=draw_count,
                             weights=PRIMARY_WEIGHTS, errors=errors)
    if record.get("contentSha256") is not None:
        expected = forecast_content_sha256(record)
        if record["contentSha256"] != expected:
            errors.append("contentSha256 does not match record content")
    return errors


def validate_forecast_package(records, manifest) -> list[str]:
    """Validate a manifest and a full list of forecast records against it."""
    errors = [f"manifest: {item}" for item in validate_manifest(manifest)]
    if errors:
        return errors
    seen: dict[str, str] = {}
    for index, record in enumerate(records):
        record_errors = validate_forecast_record(record, manifest=manifest)
        errors.extend(f"records[{index}]: {item}" for item in record_errors)
        if record_errors:
            continue
        key = forecast_record_key(record)
        digest = forecast_content_sha256(record)
        if key in seen:
            if seen[key] != digest:
                errors.append(
                    f"records[{index}]: duplicate row key {key!r} with "
                    "different content")
        else:
            seen[key] = digest
    return errors


# ---------------------------------------------------------------------------
# Final label package (grader input; separate from the forecast store)
# ---------------------------------------------------------------------------

_FINAL_REQUIRED = (
    "recordType", "contractVersion", "labelVersion", "playerGameKey",
    "season", "gameId", "playerId", "league", "scoringRevision",
    "targetDate", "outcomeState", "reason", "revisionId", "verifiedTipoffUtc",
    "scheduleRevision", "finalEvidenceIds", "minutes", "boxScore", "fpts",
    "verified", "knownFrom", "provenance",
)


def build_final_label(*, season, gameId, playerId, targetDate, outcomeState,
                      revisionId, verifiedTipoffUtc=None, scheduleRevision=None,
                      finalEvidenceIds=(), minutes=None, boxScore=None,
                      fpts=None, knownFrom=None, provenance=None,
                      reason=None, scheduleIdentity="original",
                      league=PRIMARY_LEAGUE,
                      scoringRevision=SCORING_REVISION, extra=None) -> dict:
    """Build one final-label record and validate it."""
    label = {
        "recordType": "final_label",
        "contractVersion": CONTRACT_VERSION,
        "labelVersion": FINAL_LABEL_VERSION,
        "playerGameKey": player_game_key(str(season), str(gameId), str(playerId)),
        "season": str(season),
        "gameId": str(gameId),
        "playerId": str(playerId),
        "league": str(league),
        "scoringRevision": str(scoringRevision),
        "targetDate": str(targetDate),
        "outcomeState": outcomeState,
        "reason": reason,
        "revisionId": revisionId,
        "verifiedTipoffUtc": verifiedTipoffUtc,
        "scheduleRevision": scheduleRevision,
        "scheduleIdentity": scheduleIdentity,
        "finalEvidenceIds": list(finalEvidenceIds),
        "minutes": minutes,
        "boxScore": boxScore,
        "fpts": fpts,
        "verified": outcomeState in VERIFIED_OUTCOME_STATES,
        "knownFrom": knownFrom or utc_now(),
        "provenance": dict(provenance or {}),
    }
    if extra:
        for key, value in dict(extra).items():
            if key in label:
                raise ContractError([f"extra would overwrite {key!r}"],
                                    kind="final_label")
            label[key] = value
    errors = validate_final_label(label)
    if errors:
        raise ContractError(errors, kind="final_label")
    label["contentSha256"] = final_label_content_sha256(label)
    return label


def final_label_content_sha256(label) -> str:
    payload = {key: value for key, value in label.items()
               if key not in ("contentSha256",)}
    return sha256_canonical(payload)


def validate_final_label(label, *, scoring=None) -> list[str]:
    errors: list[str] = []
    if not isinstance(label, dict):
        return ["final label must be an object"]
    for field in _FINAL_REQUIRED:
        if field not in label:
            errors.append(f"final label missing required field {field!r}")
    if errors:
        return errors
    if label["recordType"] != "final_label":
        errors.append("recordType must be 'final_label'")
    if label["labelVersion"] != FINAL_LABEL_VERSION:
        errors.append(f"labelVersion must be {FINAL_LABEL_VERSION!r}")
    if label["contractVersion"] != CONTRACT_VERSION:
        errors.append(f"contractVersion must be {CONTRACT_VERSION!r}")
    season = label["season"]
    if not isinstance(season, str) or not _SEASON_RE.match(season):
        errors.append("season must be a 4-digit season label")
    if not isinstance(label["gameId"], str) or not _GAME_RE.match(label["gameId"]):
        errors.append("gameId must be a 10-digit NBA game id string")
    if not isinstance(label["playerId"], str) or \
            not _PLAYER_RE.match(label["playerId"]):
        errors.append("playerId must be a numeric NBA player id string")
    if not isinstance(label["league"], str) or \
            not _LEAGUE_RE.match(label["league"]):
        errors.append("league must be a numeric league id string")
    if not isinstance(label["scoringRevision"], str) or \
            not _REV_RE.match(label["scoringRevision"]):
        errors.append("scoringRevision must be a 16-hex scoring revision")
    if not isinstance(label["targetDate"], str) or \
            not _DATE_RE.match(label["targetDate"]):
        errors.append("targetDate must be YYYY-MM-DD")
    try:
        expected_pg = player_game_key(season, label["gameId"], label["playerId"])
    except Exception:  # pragma: no cover - defensive
        expected_pg = None
    if expected_pg is not None and label["playerGameKey"] != expected_pg:
        errors.append(f"playerGameKey must equal {expected_pg!r}")
    state = label["outcomeState"]
    if state not in OUTCOME_STATES:
        errors.append(f"outcomeState must be one of {OUTCOME_STATES}")
    if not isinstance(label["revisionId"], str) or not label["revisionId"].strip():
        errors.append("revisionId must be a non-empty string")
    if label.get("scheduleIdentity", "original") not in ("original", "revised"):
        errors.append("scheduleIdentity must be 'original' or 'revised'")
    if not isinstance(label["finalEvidenceIds"], list) or not all(
            isinstance(item, str) and item for item in label["finalEvidenceIds"]):
        errors.append("finalEvidenceIds must be a list of non-empty strings")
    if not isinstance(label["provenance"], dict):
        errors.append("provenance must be an object")
    if not isinstance(label["verified"], bool):
        errors.append("verified must be boolean")
    if label["verifiedTipoffUtc"] is not None and not _utc_ok(label["verifiedTipoffUtc"]):
        errors.append("verifiedTipoffUtc must be canonical UTC or null")
    if label["scheduleRevision"] is not None and (
            not isinstance(label["scheduleRevision"], str)
            or not label["scheduleRevision"].strip()):
        errors.append("scheduleRevision must be a non-empty string or null")
    known_from = label["knownFrom"]
    if not _utc_ok(known_from):
        errors.append("knownFrom must be canonical UTC")
    weights = dict(PRIMARY_WEIGHTS if scoring is None
                   else scoring.get("weights", PRIMARY_WEIGHTS))
    if state == OUTCOME_VERIFIED_PLAYED:
        if label["verified"] is not True:
            errors.append("verified_played requires verified=true")
        minutes = label["minutes"]
        if isinstance(minutes, bool) or not isinstance(minutes, (int, float)) or \
                not math.isfinite(float(minutes)) or float(minutes) < 0:
            errors.append("verified_played requires finite non-negative minutes")
        box = label["boxScore"]
        if not isinstance(box, dict):
            errors.append("verified_played requires a boxScore object")
        else:
            try:
                _, score = _resolve_box_line(box, weights,
                                             context="final label boxScore")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"boxScore invalid: {exc}")
                score = None
            if score is not None:
                fpts = label["fpts"]
                if fpts is not None:
                    if isinstance(fpts, bool) or not isinstance(fpts, (int, float)) \
                            or not math.isfinite(float(fpts)):
                        errors.append("fpts must be finite or null")
                    elif abs(float(fpts) - score) > 1e-9:
                        errors.append(
                            f"fpts={fpts} does not equal exact rescored "
                            f"boxScore {score}")
        if not label["finalEvidenceIds"]:
            errors.append("verified_played requires finalEvidenceIds")
        if not _utc_ok(label["verifiedTipoffUtc"] or ""):
            errors.append("verified_played requires verifiedTipoffUtc")
        if not isinstance(label["scheduleRevision"], str) or \
                not label["scheduleRevision"].strip():
            errors.append("verified_played requires scheduleRevision")
        if not isinstance(label["reason"], str) or not label["reason"].strip():
            errors.append("verified_played requires a non-empty reason")
    elif state == OUTCOME_VERIFIED_DNP:
        if label["verified"] is not True:
            errors.append("verified_dnp requires verified=true")
        for field in ("minutes", "boxScore", "fpts"):
            if label[field] is not None:
                errors.append(f"verified_dnp requires {field}=null")
        if not label["finalEvidenceIds"]:
            errors.append("verified_dnp requires finalEvidenceIds")
        if not _utc_ok(label["verifiedTipoffUtc"] or ""):
            errors.append("verified_dnp requires verifiedTipoffUtc")
        if not isinstance(label["scheduleRevision"], str) or \
                not label["scheduleRevision"].strip():
            errors.append("verified_dnp requires scheduleRevision")
        if not isinstance(label["reason"], str) or not label["reason"].strip():
            errors.append("verified_dnp requires a non-empty reason")
    else:
        if label["verified"] is not False:
            errors.append(f"{state} requires verified=false")
        for field in ("minutes", "boxScore", "fpts"):
            if label[field] is not None:
                errors.append(f"{state} requires {field}=null")
        if not isinstance(label["reason"], str) or not label["reason"].strip():
            errors.append(f"{state} requires a distinct non-empty reason")
    if label.get("contentSha256") is not None and \
            label["contentSha256"] != final_label_content_sha256(label):
        errors.append("contentSha256 does not match label content")
    return errors


def validate_final_package(manifest, labels) -> list[str]:
    """Validate a final-label package manifest and its label rows."""
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["final package manifest must be an object"]
    if manifest.get("packageVersion") != FINAL_PACKAGE_VERSION:
        errors.append(f"packageVersion must be {FINAL_PACKAGE_VERSION!r}")
    if manifest.get("contractVersion") != CONTRACT_VERSION:
        errors.append(f"contractVersion must be {CONTRACT_VERSION!r}")
    if not isinstance(manifest.get("protocol"), dict) or \
            not isinstance(manifest["protocol"].get("id"), str):
        errors.append("protocol must identify the study protocol")
    scoring = manifest.get("scoring")
    scoring_errors = validate_scoring_block(scoring)
    errors.extend(f"scoring: {item}" for item in scoring_errors)
    if not isinstance(manifest.get("sourceHashes"), dict) or \
            not manifest["sourceHashes"]:
        errors.append("sourceHashes must be a non-empty object")
    if not isinstance(manifest.get("finalEvidence"), list) or \
            not manifest["finalEvidence"]:
        errors.append("finalEvidence must be a non-empty list")
    if not isinstance(manifest.get("labelRevisionIds"), list) or \
            not manifest["labelRevisionIds"]:
        errors.append("labelRevisionIds must be a non-empty list")
    if not _utc_ok(manifest.get("generatedAtUtc", "")):
        errors.append("generatedAtUtc must be canonical UTC")
    if not isinstance(manifest.get("labelsSha256"), str) or \
            not _SHA_RE.match(manifest["labelsSha256"]):
        errors.append("labelsSha256 must be a 64-hex sha256")
    seen: dict[str, str] = {}
    for index, label in enumerate(labels or []):
        label_errors = validate_final_label(label, scoring=scoring)
        errors.extend(f"labels[{index}]: {item}" for item in label_errors)
        if label_errors:
            continue
        key = label["playerGameKey"]
        digest = final_label_content_sha256(label)
        if key in seen and seen[key] != digest:
            errors.append(
                f"labels[{index}]: duplicate playerGameKey {key!r} with "
                "different content (one canonical label per identity)")
        seen[key] = digest
    return errors


# ---------------------------------------------------------------------------
# Immutable forecast store
# ---------------------------------------------------------------------------

_STORE_RECORDS = "forecast-records.jsonl"
_STORE_APPEND_LOG = "append-log.jsonl"
_STORE_MANIFEST = "manifest.json"


def _store_paths(store_dir):
    root = Path(store_dir)
    return {
        "root": root,
        "records": root / _STORE_RECORDS,
        "appendLog": root / _STORE_APPEND_LOG,
        "manifest": root / _STORE_MANIFEST,
        "lock": root / ".lock",
    }


def read_forecast_records(store_dir) -> list[dict]:
    """Read store records, validating JSON and content hashes."""
    paths = _store_paths(store_dir)
    if not paths["records"].exists():
        return []
    records: list[dict] = []
    with paths["records"].open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ContractError(
                    [f"malformed record line {line_number}: {exc}"],
                    kind="store") from exc
            records.append(record)
    return records


def load_forecast_package(store_dir) -> dict:
    """Load and validate a forecast package directory."""
    paths = _store_paths(store_dir)
    manifest_path = paths["manifest"]
    if not manifest_path.exists():
        raise ContractError(
            ["forecast package has no manifest.json"], kind="package")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = read_forecast_records(store_dir)
    errors = validate_forecast_package(records, manifest)
    if errors:
        raise ContractError(errors, kind="package")
    return {
        "manifest": manifest,
        "manifestSha256": manifest_sha256(manifest),
        "records": records,
        "storeDir": str(store_dir),
        "recordsSha256": sha256_file(paths["records"])
        if paths["records"].exists() else None,
    }


def validate_store(store_dir) -> dict:
    """Validate an immutable store and return a compact summary."""
    paths = _store_paths(store_dir)
    manifest_path = paths["manifest"]
    manifest = None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = read_forecast_records(store_dir)
    if manifest is not None:
        errors = validate_forecast_package(records, manifest)
    else:
        errors = []
        seen: dict[str, str] = {}
        for index, record in enumerate(records):
            record_errors = validate_forecast_record(record)
            errors.extend(f"records[{index}]: {item}" for item in record_errors)
            if record_errors:
                continue
            key = forecast_record_key(record)
            digest = forecast_content_sha256(record)
            if key in seen and seen[key] != digest:
                errors.append(
                    f"records[{index}]: duplicate row key {key!r} with "
                    "different content")
            seen[key] = digest
    if errors:
        raise ContractError(errors, kind="store")
    keys = [forecast_record_key(record) for record in records]
    return {
        "storeVersion": STORE_VERSION,
        "storeDir": str(store_dir),
        "manifestSha256": manifest_sha256(manifest) if manifest is not None else None,
        "recordCount": len(records),
        "distinctRowKeys": len(set(keys)),
        "armCounts": dict(sorted(Counter(
            str(record.get("arm")) for record in records).items())),
        "statusCounts": dict(sorted(Counter(
            str(record.get("status")) for record in records).items())),
        "recordsSha256": sha256_file(paths["records"])
        if paths["records"].exists() else None,
    }


def append_forecast_records(store_dir, records, *, manifest=None,
                            now=None) -> dict:
    """Atomically append immutable forecast records to an isolated store.

    All-or-nothing: existing records are re-read under a lock, every new
    record is validated against the store manifest, identical replays are
    recognised (no duplicate row is written), and any conflicting duplicate
    aborts the whole batch without changing the store.  Publication is an
    atomic rename, so an interruption before the replace leaves the prior
    store untouched.
    """
    paths = _store_paths(store_dir)
    root = paths["root"]
    root.mkdir(parents=True, exist_ok=True)
    new_records = list(records)
    with open(paths["lock"], "a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            existing = read_forecast_records(root)
            store_manifest = manifest
            if paths["manifest"].exists():
                stored = json.loads(
                    paths["manifest"].read_text(encoding="utf-8"))
                if manifest is not None and \
                        manifest_sha256(manifest) != manifest_sha256(stored):
                    raise ContractError(
                        ["supplied manifest does not match the store manifest"],
                        kind="store")
                store_manifest = stored
            elif manifest is not None:
                manifest_errors = validate_manifest(manifest)
                if manifest_errors:
                    raise ContractError(manifest_errors, kind="manifest")
            errors = _validate_record_batch(new_records, store_manifest)
            if errors:
                raise ContractError(errors, kind="store")
            existing_time = (
                parse_utc(now) if now is not None else
                (parse_utc(max((record.get("actualIssueUtc")
                                for record in existing), default=utc_now()))
                 if existing else None)
            )
            by_key: dict[str, tuple[str, dict]] = {}
            for record in existing:
                key = forecast_record_key(record)
                by_key[key] = (forecast_content_sha256(record), record)
            appended: list[str] = []
            replayed: list[str] = []
            conflicts: list[dict] = []
            pending: list[tuple[str, dict]] = []
            batch_keys: dict[str, str] = {}
            for record in new_records:
                key = forecast_record_key(record)
                digest = forecast_content_sha256(record)
                if key in batch_keys:
                    if batch_keys[key] != digest:
                        conflicts.append({"key": key,
                                          "existingSha256": batch_keys[key],
                                          "newSha256": digest})
                    continue
                batch_keys[key] = digest
                if key in by_key:
                    existing_digest, existing_record = by_key[key]
                    if existing_digest != digest:
                        conflicts.append({"key": key,
                                          "existingSha256": existing_digest,
                                          "newSha256": digest})
                    elif record.get("contentSha256") is not None:
                        replayed.append(key)
                    else:
                        # Same content; canonical content hash is identical.
                        replayed.append(key)
                    continue
                if record.get("contentSha256") is None:
                    record = dict(record)
                    record["contentSha256"] = forecast_content_sha256(record)
                pending.append((key, record))
                appended.append(key)
            if conflicts:
                _append_log(paths, {
                    "event": "append_rejected",
                    "atUtc": now or utc_now(),
                    "requested": len(new_records),
                    "conflicts": conflicts,
                })
                raise ConflictingDuplicateError(conflicts)
            if pending:
                all_records = existing + [record for _, record in pending]
                payload = "".join(
                    canonical_json(record) + "\n" for record in all_records)
                tmp_fd, tmp_name = tempfile.mkstemp(
                    prefix=".forecast-records.", suffix=".tmp", dir=str(root))
                try:
                    with os.fdopen(tmp_fd, "w", encoding="utf-8") as handle:
                        handle.write(payload)
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(tmp_name, paths["records"])
                except BaseException:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
                    raise
                if store_manifest is not None and not paths["manifest"].exists():
                    manifest_tmp = root / ".manifest.tmp"
                    manifest_tmp.write_text(
                        json.dumps(store_manifest, indent=2, sort_keys=True)
                        + "\n", encoding="utf-8")
                    os.replace(manifest_tmp, paths["manifest"])
            log_entry = {
                "event": "append",
                "atUtc": now or utc_now(),
                "requested": len(new_records),
                "appended": len(appended),
                "replayed": len(replayed),
                "appendedKeys": appended,
                "replayedKeys": replayed,
                "recordsSha256": sha256_file(paths["records"])
                if paths["records"].exists() else None,
            }
            _append_log(paths, log_entry)
            return {
                "appended": len(appended),
                "replayed": len(replayed),
                "conflicts": 0,
                "appendedKeys": appended,
                "replayedKeys": replayed,
                "recordCount": len(existing) + len(appended),
                "recordsSha256": log_entry["recordsSha256"],
                "storeDir": str(root),
            }
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def _validate_record_batch(records, manifest=None) -> list[str]:
    """Validate each batch row against the manifest without duplicate-key
    conflict errors (the store's append logic classifies identical replays and
    conflicting duplicates separately)."""
    errors: list[str] = []
    for index, record in enumerate(records):
        record_errors = (validate_forecast_record(record, manifest=manifest)
                         if manifest is not None
                         else validate_forecast_record(record))
        errors.extend(f"records[{index}]: {item}" for item in record_errors)
    return errors


def _validate_records_standalone(records) -> list[str]:
    errors: list[str] = []
    for index, record in enumerate(records):
        record_errors = validate_forecast_record(record)
        errors.extend(f"records[{index}]: {item}" for item in record_errors)
    if not errors:
        seen: dict[str, str] = {}
        for index, record in enumerate(records):
            key = forecast_record_key(record)
            digest = forecast_content_sha256(record)
            if key in seen and seen[key] != digest:
                errors.append(
                    f"records[{index}]: duplicate row key {key!r} with "
                    "different content")
            seen[key] = digest
    return errors


def _append_log(paths, entry) -> None:
    with open(paths["appendLog"], "a", encoding="utf-8") as handle:
        handle.write(canonical_json(entry) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


# ---------------------------------------------------------------------------
# Versioned example bundle: normal pair, official zero, abstention
# ---------------------------------------------------------------------------


def _example_draws(seed: int, *, minutes: float, fpts: float):
    """Deterministic small spread around a center; stdlib-only."""
    minutes_draws: list[float] = []
    fpts_draws: list[float] = []
    state = (seed * 2654435761) & 0xFFFFFFFF
    for index in range(DRAW_COUNT):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        unit = state / 0x7FFFFFFF  # [0, 1]
        offset = (unit - 0.5) * 2.0
        minutes_draws.append(round(max(0.0, minutes + 6.0 * offset), 4))
        fpts_draws.append(round(fpts + 7.5 * offset, 4))
    return minutes_draws, fpts_draws


def build_example_bundle() -> dict:
    """Return the versioned example: manifest, cases, records, final labels.

    Cases:
      1. normal pair (both arms issued on a common case);
      2. official zero (both arms official_status_zero for a Doubtful/Out
         player ruled out before the origin);
      3. candidate-only debut (baseline explicitly abstains for no personal
         history; the recent-workload challenger issues a forecast).
    """
    example_protocol = {
        "id": "prospective-contract-example",
        "version": 1,
        "name": "Contract example: normal pair, official zero, abstention",
        "status": "draft",
        "part": "example",
    }
    origin = "2026-12-30T20:00:00Z"
    tipoff = "2026-12-31T20:00:00Z"
    scoring = scoring_block()
    cases = [
        build_case(season="2027", gameId="0022600478", playerId="101108",
                   league=PRIMARY_LEAGUE,
                   scoringRevision=SCORING_REVISION, slotName="H24",
                   scheduledOriginUtc=origin, scheduledTipoffUtc=tipoff,
                   targetDate="2026-12-31"),
        build_case(season="2027", gameId="0022600478", playerId="1626156",
                   league=PRIMARY_LEAGUE,
                   scoringRevision=SCORING_REVISION, slotName="H24",
                   scheduledOriginUtc=origin, scheduledTipoffUtc=tipoff,
                   targetDate="2026-12-31"),
        build_case(season="2027", gameId="0022600479", playerId="1641705",
                   league=PRIMARY_LEAGUE,
                   scoringRevision=SCORING_REVISION, slotName="H24",
                   scheduledOriginUtc="2026-12-30T20:00:00Z",
                   scheduledTipoffUtc="2026-12-31T20:00:00Z",
                   targetDate="2026-12-31"),
    ]
    normal_case, zero_case, abstain_case = cases
    schedule_revision = "sched-2026-example"
    manifest = build_manifest(
        protocol=example_protocol,
        representation={
            "version": "aligned-draws-1",
            "drawCount": DRAW_COUNT,
            "drawIds": f"0..{DRAW_COUNT - 1}",
            "fields": ["minutes", "fpts"],
            "jointGroupIds": "optional",
        },
        scoring=scoring,
        candidateArtifacts={
            "released_baseline": {
                "version": "quarter-role-closing-6",
                "sha256": sha256_canonical({"model": "quarter-role-closing-6"}),
            },
            "recent_workload": {
                "version": "recent-workload-ref-1",
                "sha256": sha256_canonical({"recent": "reference-1"}),
            },
        },
        sourceHashes={
            "example:catalog": sha256_canonical({"fixture": "prospective-contract-example"}),
        },
        fitHashes={
            "released_baseline": {
                "sha256": sha256_canonical({"fit": "released-baseline"}),
                "cutoffUtc": "2026-12-16T00:00:00Z",
            },
            "recent_workload": {
                "sha256": sha256_canonical({"fit": "recent-workload"}),
                "cutoffUtc": "2026-12-30T00:00:00Z",
            },
        },
        drawCount=DRAW_COUNT,
        originPolicy={
            "primarySlot": "H24",
            "slotOffsetHours": 24,
            "publicationToleranceMinutes": 30,
            "requirePublicationBeforeTipoff": True,
            "secondarySlots": [],
        },
        cutoffPolicy={
            "fitCutoff": "strictly before the first origin",
            "consumedSourceCutoff": "not after the scheduled origin slot",
            "lateCorrections": "retain original forecasts",
        },
        eligibility={
            "season": "2027",
            "seasonType": "regular",
            "headlineMinimum": {
                "distinctVerifiedPlayedOutcomes": 500,
                "isoWeeks": 8,
            },
        },
        labels={"finalLabelPackage": "separate", "example": True},
    )
    provenance_base = {
        "kind": "fixture",
        "source": "model.prospective_contract.build_example_bundle",
        "modelVersion": "quarter-role-closing-6",
        "calibration": {"applied": True, "identity": "example-calibration",
                        "sha256": sha256_canonical({"cal": "example"})},
        "consumedEvidence": {
            "evidenceIds": ["ev:schedule:sched-2026-example",
                            "ev:injury:example"],
            "cutoffs": {"schedule": "2026-12-30T19:55:00Z",
                        "injury": "2026-12-30T19:58:00Z"},
        },
    }
    recent_provenance = {
        **provenance_base,
        "modelVersion": "recent-workload-ref-1",
        "calibration": {"applied": False,
                        "reason": "pinned Task 2 artifact, uncalibrated"},
    }
    normal_minutes = {
        "released_baseline": (31.0, 34.5),
        "recent_workload": (32.0, 35.25),
    }
    normal_records = []
    for arm, (minutes_center, fpts_center) in normal_minutes.items():
        minutes, fpts = _example_draws(
            int(sha256_canonical({"arm": arm, "case": normal_case["caseKey"]})[:8], 16),
            minutes=minutes_center, fpts=fpts_center)
        result = {"drawIds": list(range(DRAW_COUNT)),
                  "minutes": minutes, "fpts": fpts}
        normal_records.append(build_forecast_record(
            manifest=manifest, case=normal_case, arm=arm,
            forecastRevision=1,
            actualIssueUtc="2026-12-30T20:01:12Z",
            verifiedTipoffUtc=tipoff,
            scheduleRevision=schedule_revision,
            fitCutoffUtc="2026-12-30T00:00:00Z" if arm == "recent_workload"
            else "2026-12-16T00:00:00Z",
            consumedSourceCutoffUtc="2026-12-30T19:58:00Z",
            evidenceIds=["ev:schedule:sched-2026-example",
                         "ev:roster:example", "ev:injury:example"],
            provenance=dict(provenance_base if arm == "released_baseline"
                            else recent_provenance),
            status=FORECAST_STATUS_ISSUED,
            reason=None,
            result=result,
        ))
    zero_records = []
    for arm in ("released_baseline", "recent_workload"):
        minutes, fpts = _example_draws(
            int(sha256_canonical({"arm": arm, "case": zero_case["caseKey"]})[:8], 16),
            minutes=0.0, fpts=0.0)
        # Official zero: all draws pinned to zero (deterministic).
        minutes = [0.0] * DRAW_COUNT
        fpts = [0.0] * DRAW_COUNT
        zero_records.append(build_forecast_record(
            manifest=manifest, case=zero_case, arm=arm,
            forecastRevision=1,
            actualIssueUtc="2026-12-30T20:02:35Z",
            verifiedTipoffUtc=tipoff,
            scheduleRevision=schedule_revision,
            fitCutoffUtc="2026-12-30T00:00:00Z" if arm == "recent_workload"
            else "2026-12-16T00:00:00Z",
            consumedSourceCutoffUtc="2026-12-30T19:58:00Z",
            evidenceIds=["ev:schedule:sched-2026-example",
                         "ev:injury:example:official-out"],
            provenance=dict(provenance_base if arm == "released_baseline"
                            else recent_provenance),
            status=FORECAST_STATUS_OFFICIAL_ZERO,
            reason=REASON_OFFICIAL_ZERO,
            result={"drawIds": list(range(DRAW_COUNT)),
                    "minutes": minutes, "fpts": fpts},
        ))
    abstain_case_tipoff = "2026-12-31T20:00:00Z"
    baseline_abstain = build_forecast_record(
        manifest=manifest, case=abstain_case, arm="released_baseline",
        forecastRevision=1,
        actualIssueUtc="2026-12-30T20:03:04Z",
        verifiedTipoffUtc=abstain_case_tipoff,
        scheduleRevision=schedule_revision,
        fitCutoffUtc="2026-12-16T00:00:00Z",
        consumedSourceCutoffUtc="2026-12-30T19:58:00Z",
        evidenceIds=["ev:schedule:sched-2026-example",
                     "ev:roster:example"],
        provenance=dict(provenance_base),
        status=FORECAST_STATUS_ABSTAINED,
        reason=REASON_ABSTAINED_NO_HISTORY,
    )
    debut_minutes, debut_fpts = _example_draws(
        int(sha256_canonical({"arm": "recent_workload",
                              "case": abstain_case["caseKey"]})[:8], 16),
        minutes=18.0, fpts=14.5)
    candidate_debut = build_forecast_record(
        manifest=manifest, case=abstain_case, arm="recent_workload",
        forecastRevision=1,
        actualIssueUtc="2026-12-30T20:03:11Z",
        verifiedTipoffUtc=abstain_case_tipoff,
        scheduleRevision=schedule_revision,
        fitCutoffUtc="2026-12-30T00:00:00Z",
        consumedSourceCutoffUtc="2026-12-30T19:58:00Z",
        evidenceIds=["ev:schedule:sched-2026-example",
                     "ev:roster:example"],
        provenance=dict(recent_provenance),
        status=FORECAST_STATUS_ISSUED,
        reason=None,
        result={"drawIds": list(range(DRAW_COUNT)),
                "minutes": debut_minutes, "fpts": debut_fpts},
    )
    records = normal_records + zero_records + [baseline_abstain, candidate_debut]
    final_labels = [
        build_final_label(
            season="2027", gameId="0022600478", playerId="101108",
            targetDate="2026-12-31", outcomeState=OUTCOME_VERIFIED_PLAYED,
            revisionId="final-rev-1", verifiedTipoffUtc=tipoff,
            scheduleRevision=schedule_revision,
            finalEvidenceIds=["ev:final:0022600478:101108"],
            minutes=30.5,
            boxScore={"pts": 22, "fgm": 8, "fga": 17, "fg3m": 2, "fg3a": 6,
                      "ftm": 4, "fta": 4, "oreb": 1, "dreb": 4, "ast": 5,
                      "stl": 1, "blk": 0, "tov": 2, "pf": 2, "tf": 0, "ff": 0},
            fpts=None, knownFrom="2026-12-31T23:10:00Z",
            provenance={"source": "example verified final",
                        "evidenceIds": ["ev:final:0022600478:101108"]},
            reason=REASON_VERIFIED_PLAYED,
        ),
        build_final_label(
            season="2027", gameId="0022600478", playerId="1626156",
            targetDate="2026-12-31", outcomeState=OUTCOME_VERIFIED_DNP,
            revisionId="final-rev-1", verifiedTipoffUtc=tipoff,
            scheduleRevision=schedule_revision,
            finalEvidenceIds=["ev:final:0022600478:1626156"],
            knownFrom="2026-12-31T23:10:00Z",
            provenance={"source": "example verified final",
                        "evidenceIds": ["ev:final:0022600478:1626156"]},
            reason=REASON_VERIFIED_DNP,
        ),
        build_final_label(
            season="2027", gameId="0022600479", playerId="1641705",
            targetDate="2026-12-31", outcomeState=OUTCOME_VERIFIED_PLAYED,
            revisionId="final-rev-1",
            verifiedTipoffUtc="2026-12-31T20:00:00Z",
            scheduleRevision=schedule_revision,
            finalEvidenceIds=["ev:final:0022600479:1641705"],
            minutes=18.6,
            boxScore={"pts": 12, "fgm": 5, "fga": 9, "fg3m": 1, "fg3a": 3,
                      "ftm": 1, "fta": 2, "oreb": 0, "dreb": 2, "ast": 1,
                      "stl": 0, "blk": 0, "tov": 1, "pf": 1, "tf": 0, "ff": 0},
            fpts=None, knownFrom="2026-12-31T23:10:00Z",
            provenance={"source": "example verified final",
                        "evidenceIds": ["ev:final:0022600479:1641705"]},
            reason=REASON_VERIFIED_PLAYED,
        ),
    ]
    # Labels are generated before the manifest hash could cite their file
    # hash, so the package manifest hashes the label rows directly.
    final_manifest = {
        "packageVersion": FINAL_PACKAGE_VERSION,
        "contractVersion": CONTRACT_VERSION,
        "protocol": example_protocol,
        "scoring": scoring,
        "sourceHashes": {
            "example:final-evidence": sha256_canonical(
                {"evidence": "example-final"}),
        },
        "finalEvidence": [
            {"evidenceId": "ev:final:0022600478:101108",
             "playerGameKey": "2027|0022600478|101108"},
            {"evidenceId": "ev:final:0022600478:1626156",
             "playerGameKey": "2027|0022600478|1626156"},
            {"evidenceId": "ev:final:0022600479:1641705",
             "playerGameKey": "2027|0022600479|1641705"},
        ],
        "labelRevisionIds": ["final-rev-1"],
        "generatedAtUtc": "2026-12-31T23:30:00Z",
        "labelsSha256": sha256_canonical(final_labels),
    }
    errors = validate_final_package(final_manifest, final_labels)
    if errors:
        raise ContractError(errors, kind="final_package")
    return {
        "manifest": manifest,
        "cases": cases,
        "records": records,
        "finalManifest": final_manifest,
        "finalLabels": final_labels,
    }


def write_example_package(root) -> dict:
    """Write the versioned example bundle into ``root`` and return hashes."""
    root = Path(root)
    bundle = build_example_bundle()
    root.mkdir(parents=True, exist_ok=True)
    manifest = bundle["manifest"]
    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    cases_path = root / "cases.jsonl"
    cases_path.write_text("".join(
        canonical_json(case) + "\n" for case in bundle["cases"]),
        encoding="utf-8")
    records_path = root / "forecast-records.jsonl"
    records_path.write_text("".join(
        canonical_json(record) + "\n" for record in bundle["records"]),
        encoding="utf-8")
    final_manifest_path = root / "final-manifest.json"
    final_manifest_path.write_text(
        json.dumps(bundle["finalManifest"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    labels_path = root / "final-labels.jsonl"
    labels_path.write_text("".join(
        canonical_json(label) + "\n" for label in bundle["finalLabels"]),
        encoding="utf-8")
    summary = {
        "manifestSha256": manifest_sha256(manifest),
        "casesSha256": sha256_file(cases_path),
        "recordsSha256": sha256_file(records_path),
        "finalManifestSha256": sha256_canonical(bundle["finalManifest"]),
        "finalLabelsSha256": sha256_file(labels_path),
        "caseCount": len(bundle["cases"]),
        "recordCount": len(bundle["records"]),
        "finalLabelCount": len(bundle["finalLabels"]),
        "statusCounts": dict(sorted(Counter(
            record["status"] for record in bundle["records"]).items())),
    }
    (root / "expected.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
