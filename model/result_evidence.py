"""Shared final-result, status and scoring-evidence classifier (assignment A17a).

This module owns the contract used by ingestion (A14a), scoring-line builders
(A16a/A16b), and authoritative grade consumers (A17b).  It deliberately does
not modify any consumer behaviour itself; it provides explicit evidence states
so scorecard, evaluation, Lock-In, history and ML consumers can agree.

The classifier keeps the user's scoring configuration exactly as supplied.
It derives the actual scoring inputs required by that configuration, validates
the observation without zero-filling missing fields, and separates:

* the appearance/result state (played, documented DNP, unknown/incomplete,
  corrupt/contradictory, missing final), from
* the scoring-evidence state (verified complete, provisional because required
  discipline is unverified, or unavailable), from
* authoritative grade/threshold eligibility.

Raw source status and observation revision metadata are always preserved.
"""
from __future__ import annotations

import copy
import datetime as _datetime
import hashlib
import json
import math
import numbers
import re
from pathlib import Path

from . import model as model_module

CLASSIFIER_VERSION = "result-evidence-1"
FIXTURE_VERSION = "a17a-result-evidence-fixture-1"
FIXTURE_PATH = (Path(__file__).resolve().parent / "fixtures" / "a17a" /
                "result_evidence_fixture.json")

RESULT_STATES = (
    "verified_played",
    "verified_dnp",
    "unknown_incomplete",
    "corrupt_contradictory",
    "missing_final",
)
RESULT_STATE_LABELS = {
    "verified_played": "verified played",
    "verified_dnp": "documented verified DNP/inactive",
    "unknown_incomplete": "unknown/incomplete",
    "corrupt_contradictory": "corrupt/contradictory",
    "missing_final": "missing final",
}
SCORING_EVIDENCE_STATES = (
    "verified_complete",
    "provisional_unverified_discipline",
    "unavailable_incomplete",
    "unavailable_corrupt",
    "not_applicable",
    "not_evaluated",
)
GRADE_AVAILABILITY_STATES = (
    "authoritative",
    "provisional_summary_only",
    "excluded_verified_nonappearance",
    "pending_unknown_incomplete",
    "pending_missing_final",
    "unavailable_corrupt_contradictory",
    "unavailable_scoring_evidence",
)
GRADE_STATUSES = ("graded", "provisional", "excluded", "pending", "unavailable")

PLAYED_STATUS_TOKENS = frozenset({"played"})
# Only documented nonappearance statuses establish a verified DNP.  Unrecognized
# nonempty strings such as "unrecognized" must remain unknown/incomplete.
DOCUMENTED_NONAPPEARANCE_TOKENS = frozenset({
    "dnp", "dnd", "inactive", "nwt", "out",
    "did_not_play", "did_not_dress", "didnotplay", "not_with_team",
    "not_playing", "notplaying",
})
DISCIPLINE_FIELDS = ("tf", "ff")
DISCIPLINE_WEIGHT_RULES = frozenset({"tf", "ff"})
COUNT_FIELDS = tuple(model_module.COUNTS)
COUNT_FIELD_SET = frozenset(COUNT_FIELDS)

# Raw count inputs required by model.events() for *any* call to model.score().
# The released scorer indexes these fields unconditionally when constructing
# derived aliases/bonuses, so a line missing them cannot be evaluated without
# guessing/zero-filling.
CORE_SCORER_INPUTS = (
    "pts", "fgm", "fga", "ftm", "fta", "oreb", "dreb", "ast", "stl", "blk",
)

# Dependency closure for each supported Sleeper scoring rule.  Derived rules
# (rebounds, misses, double-doubles, triple-doubles and bonuses) require the
# raw counts from which the released scorer derives them.
RULE_INPUTS = {
    "pts": ("pts",),
    "fgm": ("fgm",),
    "fga": ("fga",),
    "fg3m": ("fg3m",),
    "tpm": ("fg3m",),
    "fg3a": ("fg3a",),
    "tpa": ("fg3a",),
    "ftm": ("ftm",),
    "fta": ("fta",),
    "oreb": ("oreb",),
    "dreb": ("dreb",),
    "reb": ("oreb", "dreb"),
    "trb": ("oreb", "dreb"),
    "ast": ("ast",),
    "stl": ("stl",),
    "blk": ("blk",),
    "tov": ("tov",),
    "to": ("tov",),
    "pf": ("pf",),
    "tf": ("tf",),
    "ff": ("ff",),
    "min": ("min",),
    "fgmi": ("fgm", "fga"),
    "ftmi": ("ftm", "fta"),
    "dd": ("pts", "oreb", "dreb", "ast", "stl", "blk"),
    "td": ("pts", "oreb", "dreb", "ast", "stl", "blk"),
    "bonus_pt_40p": ("pts",),
    "bonus_pt_50p": ("pts",),
    "bonus_ast_15p": ("ast",),
    "bonus_reb_20p": ("oreb", "dreb"),
}

DERIVED_RULE_METADATA = {
    "reb": {
        "kind": "sum", "components": ["oreb", "dreb"],
        "formula": "reb = oreb + dreb",
    },
    "trb": {
        "kind": "alias_sum", "components": ["oreb", "dreb"],
        "formula": "trb alias of reb = oreb + dreb",
    },
    "fgmi": {
        "kind": "difference", "components": ["fgm", "fga"],
        "formula": "fgmi = fga - fgm",
    },
    "ftmi": {
        "kind": "difference", "components": ["ftm", "fta"],
        "formula": "ftmi = fta - ftm",
    },
    "dd": {
        "kind": "multi_stat_threshold", "count": 2,
        "threshold": 10, "components": ["pts", "reb", "ast", "stl", "blk"],
        "rebComponents": ["oreb", "dreb"],
        "formula": "at least 2 of {pts, reb, ast, stl, blk} >= 10",
    },
    "td": {
        "kind": "multi_stat_threshold", "count": 3,
        "threshold": 10, "components": ["pts", "reb", "ast", "stl", "blk"],
        "rebComponents": ["oreb", "dreb"],
        "formula": "at least 3 of {pts, reb, ast, stl, blk} >= 10",
    },
    "bonus_pt_40p": {
        "kind": "threshold", "stat": "pts", "threshold": 40,
        "formula": "pts >= 40",
    },
    "bonus_pt_50p": {
        "kind": "threshold", "stat": "pts", "threshold": 50,
        "formula": "pts >= 50",
    },
    "bonus_ast_15p": {
        "kind": "threshold", "stat": "ast", "threshold": 15,
        "formula": "ast >= 15",
    },
    "bonus_reb_20p": {
        "kind": "threshold", "stat": "reb", "threshold": 20,
        "components": ["oreb", "dreb"],
        "formula": "reb = oreb + dreb; reb >= 20",
    },
}

SOURCE_STATUS_MAPS = {
    "appearance": {
        "played": sorted(PLAYED_STATUS_TOKENS),
        "documentedNonappearance": sorted(DOCUMENTED_NONAPPEARANCE_TOKENS),
        "structuredFlags": [],
    },
    "nba_final_box": {
        "playedFlag": {"1": "played", "true": "played",
                       "0": "dnp", "false": "dnp"},
        "documentedNonappearance": ["playedFlag=0"],
        "note": "Official final box player row: played=0 is a documented DNP.",
    },
    "player_game_logs": {
        "played": ["played"],
        "note": "Rows present in the official game-log box with positive minutes.",
    },
    "player_game_status": {
        "played": ["true"],
        "documentedNonappearance": sorted(DOCUMENTED_NONAPPEARANCE_TOKENS),
        "requiresInBoxScoreForDnp": True,
        "note": "A nonappearance requires in_box_score=true and a documented status.",
    },
}


def _status_token(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    text = str(value).strip()
    if not text:
        return ""
    text = text.replace("-", " ").replace("_", " ").casefold()
    return "_".join(text.split())


def _flag_value(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == 1:
            return True
        if value == 0:
            return False
        return None
    token = str(value).strip().casefold()
    if token in {"1", "true", "yes", "y"}:
        return True
    if token in {"0", "false", "no", "n"}:
        return False
    return None


def _is_documented_nonappearance(token):
    if token is None:
        return False
    if token in DOCUMENTED_NONAPPEARANCE_TOKENS:
        return True
    # Common status-table labels append a reason, e.g.
    # "DNP - Coach's Decision" or "Not With Team - Personal".
    for prefix in ("dnp_", "dnd_", "inactive_", "nwt_", "out_",
                   "did_not_play_", "did_not_dress_", "not_with_team_"):
        if token.startswith(prefix):
            return True
    return False


def _source_key(source):
    if source is None:
        return "appearance"
    token = str(source).strip()
    if not token:
        return "appearance"
    normalized = token.casefold().replace("-", "_").replace(" ", "_")
    aliases = {
        "nba_final_box": "nba_final_box",
        "nba_final_boxscore": "nba_final_box",
        "final_box": "nba_final_box",
        "official_final_box": "nba_final_box",
        "player_game_logs": "player_game_logs",
        "nba_stats_player_game_logs": "player_game_logs",
        "player_game_status": "player_game_status",
        "nba_stats_player_game_status": "player_game_status",
        "appearance": "appearance",
        "store": "appearance",
        "current_appearances": "appearance",
        "current_appearances_final_rows_grading_only": "appearance",
        "current_appearances_final_rows": "appearance",
        "sleeper": "appearance",
    }
    return aliases.get(normalized, normalized)


def map_source_status(raw_status=None, *, source=None, played=None,
                      in_box_score=None, reason=None):
    """Map a source-specific status to a documented canonical status.

    Original ``rawStatus``, source, reason and structured flags are preserved.
    Unknown, blank or unrecognized values map to ``unknown`` and are never
    treated as a verified DNP.  Source-specific mappings belong here so A14a
    ingestion can reuse the exact same seam rather than re-implementing it.
    """
    source_key = _source_key(source)
    raw_played = _flag_value(played)
    raw_in_box = _flag_value(in_box_score)
    token = _status_token(raw_status)
    canonical = "unknown"
    documented = False
    rule = "unrecognized_status"
    if raw_status is None:
        rule = "missing_status"
    elif token in {"", "unknown", "none", "null", "unrecognized"}:
        rule = "missing_status" if token in {"", "none", "null"} else "unrecognized_status"

    box_flag = raw_played
    if source_key == "nba_final_box" and box_flag is None:
        # Stored rows may retain only the raw official played flag ("0"/"1")
        # after the structured field has been normalized away.
        box_flag = _flag_value(token)
    if source_key == "nba_final_box" and box_flag is not None:
        # The official final box explicitly carries a played flag for each
        # player row in the payload.  Preserve the raw payload field.
        if box_flag:
            canonical, documented, rule = "played", True, "box_played_flag_true"
        else:
            canonical, documented, rule = "dnp", True, "box_played_flag_false"
    elif source_key == "player_game_status" and raw_played is not None:
        if raw_played and raw_in_box is not False:
            canonical, documented, rule = "played", True, "status_table_played_true"
        elif raw_played and raw_in_box is False:
            rule = "in_box_score_false_not_documented"
        elif raw_played is False:
            if raw_in_box is True and _is_documented_nonappearance(token):
                canonical, documented = "dnp", True
                rule = "status_table_documented_nonappearance"
            elif raw_in_box is False:
                rule = "in_box_score_false_not_documented"
            elif _is_documented_nonappearance(token):
                # A documented status label without the official box-score
                # inclusion flag is not enough to establish nonappearance.
                rule = "in_box_score_missing_not_documented"
            else:
                # An unrecognized/blank status stays unknown even when the
                # played flag is false; never convert unknown status to DNP.
                rule = "unrecognized_or_incomplete_status"
    else:
        if raw_played is True and source_key in {"nba_final_box", "player_game_status"}:
            canonical, documented, rule = "played", True, "structured_played_true"
        elif raw_played is False and source_key in {"nba_final_box", "player_game_status"}:
            if (_is_documented_nonappearance(token)
                    and raw_in_box is not False):
                canonical, documented, rule = "dnp", True, "structured_documented_nonappearance"
        elif token in PLAYED_STATUS_TOKENS:
            canonical, documented, rule = "played", True, "documented_played_status"
        elif _is_documented_nonappearance(token):
            canonical, documented, rule = "dnp", True, "documented_nonappearance_status"

    return {
        "rawStatus": raw_status,
        "originalStatus": raw_status,
        "rawSource": source,
        "source": source_key,
        "canonicalStatus": canonical,
        "documented": bool(documented),
        "documentedNonappearance": bool(canonical == "dnp" and documented),
        "mappingRule": rule,
        "reason": reason,
        "playedFlag": played,
        "playedFlagNormalized": raw_played,
        "inBoxScore": in_box_score,
        "inBoxScoreNormalized": raw_in_box,
    }


def _ordered_input_fields(fields):
    fields = set(fields)
    result = [field for field in COUNT_FIELDS if field in fields]
    if "min" in fields:
        result.append("min")
    return result


def scoring_config_evidence(weights):
    """Describe exact required scoring inputs for a Sleeper/league config.

    ``weights`` is never mutated.  The returned ``weights`` is an exact deep
    copy, and dependency closures include bonus derivations, double/triple
    doubles, misses, rebound sums and weighted discipline fields.  The
    released ``model.events`` scorer indexes the core count fields for every
    scoring call, so those core fields are required as well as any rule-specific
    dependencies.
    """
    errors = []
    if not isinstance(weights, dict):
        return {
            "valid": False,
            "errors": ["scoringWeights must be a mapping"],
            "weights": copy.deepcopy(weights),
            "weightedRules": [],
            "weightedInputs": [],
            "scorerInputs": list(CORE_SCORER_INPUTS),
            "requiredInputs": _ordered_input_fields(set(CORE_SCORER_INPUTS)),
            "disciplineRequired": False,
            "disciplineWeights": {},
            "disciplineRules": [],
            "derivations": {},
            "bonuses": {},
            "inputDependencies": {},
            "unsupportedNonzeroRules": [],
            "scoringVersion": None,
        }
    numeric = {}
    for key, value in weights.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"nonnumeric weight for {key!r}")
            continue
        number = float(value)
        if not math.isfinite(number):
            errors.append(f"nonfinite weight for {key!r}")
            continue
        numeric[str(key)] = number
    weighted_rules = sorted(
        key for key, value in numeric.items()
        if value != 0.0 and key in model_module.SUPPORTED
    )
    unsupported = sorted(
        key for key, value in numeric.items()
        if value != 0.0 and key not in model_module.SUPPORTED
    )
    weighted_inputs = set()
    for rule in weighted_rules:
        weighted_inputs.update(RULE_INPUTS.get(rule, ()))
    required_inputs = _ordered_input_fields(set(CORE_SCORER_INPUTS) | weighted_inputs)
    weighted_inputs_ordered = _ordered_input_fields(weighted_inputs)
    discipline_weights = {
        key: numeric[key] for key in DISCIPLINE_FIELDS if key in numeric
    }
    discipline_required = any(
        rule in DISCIPLINE_WEIGHT_RULES for rule in weighted_rules
    )
    derivations = {
        rule: copy.deepcopy(DERIVED_RULE_METADATA[rule])
        for rule in weighted_rules if rule in DERIVED_RULE_METADATA
    }
    bonuses = {
        rule: copy.deepcopy(DERIVED_RULE_METADATA[rule])
        for rule in weighted_rules if rule.startswith("bonus_")
    }
    try:
        version = model_module.scoring_version(weights)
    except (TypeError, ValueError):
        version = None
        errors.append("scoring weights are not JSON-serializable")
    valid = not errors and not unsupported
    return {
        "valid": valid,
        "errors": errors,
        "unsupportedNonzeroRules": unsupported,
        "weights": copy.deepcopy(weights),
        "normalizedWeights": dict(numeric),
        "scoringVersion": version,
        "weightedRules": weighted_rules,
        "weightedInputs": weighted_inputs_ordered,
        "scorerInputs": list(CORE_SCORER_INPUTS),
        "requiredInputs": required_inputs,
        "disciplineRequired": bool(discipline_required),
        "disciplineWeights": discipline_weights,
        "disciplineRules": sorted(
            rule for rule in weighted_rules if rule in DISCIPLINE_WEIGHT_RULES
        ),
        "derivations": derivations,
        "bonuses": bonuses,
        "inputDependencies": {
            rule: list(RULE_INPUTS.get(rule, ())) for rule in weighted_rules
        },
    }


def _extract_minutes(record):
    if "min" in record:
        raw = record.get("min")
    elif "minutes" in record:
        raw = record.get("minutes")
    else:
        raw = None
    if raw is None:
        return {"raw": None, "value": None, "evidence": "missing"}
    if isinstance(raw, bool):
        return {"raw": raw, "value": None, "evidence": "invalid"}
    try:
        number = float(raw)
    except (TypeError, ValueError, OverflowError):
        return {"raw": raw, "value": None, "evidence": "invalid"}
    if not math.isfinite(number) or number < 0:
        return {"raw": raw, "value": None, "evidence": "invalid"}
    if number == 0:
        return {"raw": raw, "value": 0.0, "evidence": "zero"}
    return {"raw": raw, "value": number, "evidence": "positive"}


def minutes_evidence(record):
    """Public wrapper for the shared raw-minutes classification.

    Keeps missing, zero, positive and invalid (bool, malformed, nonfinite,
    negative) values distinct for raw ingestion and the normalized archive
    validator.
    """
    return _extract_minutes(record if isinstance(record, dict) else {})


def raw_count_status(value, *, allow_numeric_text=False):
    """Classify one uncoerced box count before any int() coercion.

    Returns ``(status, normalized)`` where status is ``missing``, ``valid`` or
    ``invalid``.  Python/NumPy integral values and finite integer-valued
    numeric floats are valid nonnegative counts; booleans, fractional values,
    negatives, nonfinite values and malformed values are invalid.  With
    ``allow_numeric_text`` (raw JSON/transport payloads) a whitespace-trimmed
    unsigned decimal integer string is also accepted and an empty string is
    treated as missing; fractional/negative text and booleans stay invalid.
    Missing (``None``) is distinct from invalid evidence.
    """
    if value is None:
        return "missing", None
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        return "invalid", None
    if isinstance(value, numbers.Integral):
        number = int(value)
        return ("valid", number) if number >= 0 else ("invalid", None)
    if isinstance(value, numbers.Real):
        try:
            real = float(value)
        except (TypeError, ValueError, OverflowError):
            return "invalid", None
        if (not math.isfinite(real) or real < 0 or real != math.floor(real)):
            return "invalid", None
        return "valid", int(real)
    if allow_numeric_text and isinstance(value, str):
        text = value.strip()
        if not text:
            return "missing", None
        if not text.isdigit():
            return "invalid", None
        try:
            return "valid", int(text)
        except ValueError:
            return "invalid", None
    return "invalid", None


_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_RESERVED_IDENTIFIERS = frozenset({
    "true", "false", "none", "null", "nan", "inf", "-inf",
})
_DATE_TEXT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def normalize_source_identifier(value):
    """Return a safe canonical string identifier or ``None`` when malformed.

    Accepted source representations are positive Python/NumPy integral values
    and non-whitespace alphanumeric identifiers (including the project's
    explicit internal fixture aliases such as ``p1``/``teamA``) that do not
    start or end with whitespace.  Booleans, floats, zero/negative numeric
    values, blank/whitespace strings and reserved stringified sentinels
    (``false``/``none``/``null``/``nan``) are rejected rather than coerced into
    a persisted key.
    """
    if value is None or isinstance(value, bool) or type(value).__name__ == "bool_":
        return None
    if isinstance(value, numbers.Integral):
        number = int(value)
        return str(number) if number > 0 else None
    if isinstance(value, str):
        text = value
        if not text or text != text.strip():
            return None
        if not _IDENTIFIER_RE.fullmatch(text):
            return None
        if text.casefold() in _RESERVED_IDENTIFIERS:
            return None
        if text.isdigit() and int(text) <= 0:
            return None
        return text
    return None


def normalize_source_date(value):
    """Return a canonical ISO date (``YYYY-MM-DD``) or ``None`` if invalid."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, _datetime.datetime):
        try:
            if value != value:  # NaT-like value
                return None
            return value.date().isoformat()
        except Exception:
            return None
    if isinstance(value, _datetime.date):
        try:
            if value != value:
                return None
            return value.isoformat()
        except Exception:
            return None
    if isinstance(value, str):
        text = value.strip()
        if not _DATE_TEXT_RE.fullmatch(text):
            return None
        try:
            return _datetime.date.fromisoformat(text).isoformat()
        except ValueError:
            return None
    return None


def parse_exact_game_status(value):
    """Parse an NBA game status without accepting fractional/Boolean guesses.

    Exact integral numbers (including integer-valued numeric floats and numeric
    digit strings) are returned as ``int``.  Booleans, fractional values,
    nonfinite values, malformed text and missing values return ``None`` so the
    caller can distinguish a supported in-progress status from corrupt input.
    """
    if value is None or isinstance(value, bool) or type(value).__name__ == "bool_":
        return None
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        try:
            real = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(real) or real != math.floor(real):
            return None
        return int(real)
    if isinstance(value, str):
        text = value.strip()
        if not text or not text.isdigit():
            return None
        try:
            return int(text)
        except ValueError:
            return None
    return None


def box_consistency_reasons(normalized_counts):
    """Return stable reason codes for contradictory normalized NBA box counts.

    Only relationships whose fields are present are checked, preserving
    partial-field handling.  The identities match ``scoring_line``: shooting
    makes cannot exceed attempts or containing totals, two-point makes cannot
    exceed two-point attempts, and complete ``pts``/``fgm``/``fg3m``/``ftm``
    evidence must reconcile ``pts == 2*fgm + fg3m + ftm``.
    """
    counts = normalized_counts if isinstance(normalized_counts, dict) else {}

    def has(*fields):
        return all(field in counts for field in fields)

    reasons = []
    if has("fgm", "fga") and counts["fgm"] > counts["fga"]:
        reasons.append("makes_exceed_attempts")
    if has("fg3m", "fg3a") and counts["fg3m"] > counts["fg3a"]:
        reasons.append("makes_exceed_attempts")
    if has("ftm", "fta") and counts["ftm"] > counts["fta"]:
        reasons.append("makes_exceed_attempts")
    if has("fg3m", "fgm") and counts["fg3m"] > counts["fgm"]:
        reasons.append("three_point_fields_exceed_totals")
    if has("fg3a", "fga") and counts["fg3a"] > counts["fga"]:
        reasons.append("three_point_fields_exceed_totals")
    if has("fgm", "fga", "fg3m", "fg3a") and (
            counts["fgm"] - counts["fg3m"] > counts["fga"] - counts["fg3a"]):
        reasons.append("two_point_makes_exceed_attempts")
    if has("pts", "fgm", "fg3m", "ftm"):
        expected = 2 * counts["fgm"] + counts["fg3m"] + counts["ftm"]
        if counts["pts"] != expected:
            reasons.append("points_identity_failed")
    return reasons


def box_consistency_evidence(normalized_counts):
    """Return explicit box-consistency evidence for a classification result.

    ``reasons`` lists every violated relationship; ``skipped`` records
    relationships that could not be evaluated because one of their fields is
    absent from partial evidence (missing fields are never zero-filled).
    """
    counts = normalized_counts if isinstance(normalized_counts, dict) else {}

    def has(*fields):
        return all(field in counts for field in fields)

    reasons = box_consistency_reasons(counts)
    checked = []
    skipped = []
    for name, fields in (
            ("fgm<=fga", ("fgm", "fga")),
            ("fg3m<=fg3a", ("fg3m", "fg3a")),
            ("ftm<=fta", ("ftm", "fta")),
            ("fg3m<=fgm", ("fg3m", "fgm")),
            ("fg3a<=fga", ("fg3a", "fga")),
            ("two_point_makes<=two_point_attempts",
             ("fgm", "fga", "fg3m", "fg3a")),
            ("pts==2*fgm+fg3m+ftm", ("pts", "fgm", "fg3m", "ftm"))):
        (checked if has(*fields) else skipped).append(name)
    return {
        "valid": not reasons,
        "reasons": reasons,
        "checkedRelationships": checked,
        "skippedRelationships": skipped,
        "partial": bool(skipped),
        "normalizedCounts": copy.deepcopy(counts),
    }


def dnp_box_contradictions(counts):
    """Return invalid/positive count fields contradicting a DNP status."""
    counts = counts if isinstance(counts, dict) else {}
    invalid = list(counts.get("invalidFields") or [])
    normalized = counts.get("normalizedCounts") or {}
    positive = sorted(field for field, value in normalized.items()
                      if isinstance(value, (int, float))
                      and not isinstance(value, bool) and value > 0)
    return {"invalidFields": invalid, "positiveFields": positive}


def _count_source(record):
    if isinstance(record.get("boxScore"), dict):
        return record["boxScore"]
    return record


def _extract_counts(record):
    source = _count_source(record)
    values = {}
    for field in COUNT_FIELDS:
        if field in source:
            values[field] = source.get(field)
        elif field in record and not isinstance(record.get("boxScore"), dict):
            values[field] = record.get(field)
    # Preserve recognized aliases only when the canonical field is absent.
    for alias, canonical in model_module.ALIASES.items():
        if canonical not in values and alias in source:
            values[canonical] = source.get(alias)
    return values


def _check_counts(record, required_fields):
    raw_counts = _extract_counts(record)
    normalized = {}
    missing = []
    invalid = []
    present = []
    for field in COUNT_FIELDS:
        if field not in raw_counts:
            if field in required_fields:
                missing.append(field)
            continue
        value = raw_counts[field]
        present.append(field)
        if value is None:
            if field in required_fields:
                missing.append(field)
            continue
        status, number = raw_count_status(value)
        if status == "valid":
            normalized[field] = number
        else:
            invalid.append(field)
    return {
        "presentFields": present,
        "normalizedCounts": normalized,
        "rawCounts": raw_counts,
        "missingFields": missing,
        "invalidFields": invalid,
    }


def inspect_counts(record, required_fields=()):
    """Public shared raw-count inspection used by ingestion validators."""
    return _check_counts(record if isinstance(record, dict) else {},
                         tuple(required_fields or ()))


def _observation(record, *, known_from=None, known_until=None, source=None,
                 original_status=None, wrapper_hash=None, wrapper_date=None,
                 record_status="__unset__"):
    actual = record if isinstance(record, dict) else {}
    def _first(*values):
        for value in values:
            if value is not None:
                return value
        return None
    revision = _first(
        known_from,
        actual.get("knownFrom"),
        actual.get("known_from"),
        actual.get("revisionKnownFrom"),
        actual.get("_known_from"),
    )
    revision_until = _first(
        known_until,
        actual.get("knownUntil"),
        actual.get("known_until"),
    )
    if record_status == "__unset__":
        record_status = actual.get("status")
    return {
        "knownFrom": revision,
        "revisionKnownFrom": revision,
        "knownUntil": revision_until,
        "hash": _first(wrapper_hash, actual.get("resultHash"), actual.get("hash")),
        "recordHash": _first(actual.get("resultHash"), actual.get("hash")),
        "date": _first(actual.get("date"), actual.get("targetDate"), wrapper_date),
        "game": _first(actual.get("game"), actual.get("gameId")),
        "player": _first(actual.get("player"), actual.get("playerId")),
        "source": source,
        "sourceCanonical": _source_key(source) if source is not None else None,
        "originalStatus": original_status,
        "rawStatus": original_status,
        "recordStatus": record_status,
    }


def _extract_posted_total_evidence(record, posted_total=None,
                                   posted_scoring_version=None,
                                   posted_total_verified=None):
    """Normalize optional posted Sleeper total evidence without trusting it.

    A posted total is only authoritative when it is finite, explicitly marked
    verified, and carries the exact same scoring-version hash as the supplied
    league weights.  Original raw values and mismatch reasons are preserved.
    """
    source = record if isinstance(record, dict) else {}
    present = posted_total is not None or "postedTotal" in source
    if not present:
        return None
    raw = posted_total if posted_total is not None else source.get("postedTotal")
    version = (posted_scoring_version if posted_scoring_version is not None
               else source.get("postedScoringVersion"))
    verified_raw = (posted_total_verified if posted_total_verified is not None
                    else source.get("postedTotalVerified"))
    value = None
    valid = False
    error = None
    if isinstance(raw, bool):
        error = "INVALID_POSTED_TOTAL"
    else:
        try:
            number = float(raw)
            if math.isfinite(number):
                value = number
                valid = True
            else:
                error = "INVALID_POSTED_TOTAL"
        except (TypeError, ValueError, OverflowError):
            error = "INVALID_POSTED_TOTAL"
    return {
        "raw": raw,
        "value": value,
        "valid": valid,
        "error": error,
        "scoringVersion": version,
        "scoringVersionRaw": version,
        "verified": verified_raw is True,
        "verifiedFlagRaw": verified_raw,
        "comparable": False,
        "authoritativeUsable": False,
        "agreesWithComputed": None,
        "reason": error,
    }


def _empty_classification(state, *, reasons, status_mapping, observation,
                          minutes=None, counts=None, config=None,
                          discipline_verified=None):
    scoring_status = {
        "verified_played": "not_evaluated",
        "verified_dnp": "not_applicable",
        "unknown_incomplete": "unavailable_incomplete",
        "corrupt_contradictory": "unavailable_corrupt",
        "missing_final": "not_evaluated",
    }[state]
    grade_availability = {
        "verified_played": "unavailable_scoring_evidence",
        "verified_dnp": "excluded_verified_nonappearance",
        "unknown_incomplete": "pending_unknown_incomplete",
        "corrupt_contradictory": "unavailable_corrupt_contradictory",
        "missing_final": "pending_missing_final",
    }[state]
    grade_status = {
        "verified_dnp": "excluded",
        "unknown_incomplete": "pending",
        "missing_final": "pending",
        "corrupt_contradictory": "unavailable",
        "verified_played": "unavailable",
    }[state]
    return {
        "classifierVersion": CLASSIFIER_VERSION,
        "resultState": state,
        "state": state,
        "stateLabel": RESULT_STATE_LABELS[state],
        "appearance": {
            "status": state,
            "verifiedPlayed": state == "verified_played",
            "verifiedDnp": state == "verified_dnp",
            "documentedNonappearance": state == "verified_dnp",
            "minutes": (minutes or {}).get("value"),
            "minutesRaw": (minutes or {}).get("raw"),
            "minutesEvidence": (minutes or {}).get("evidence"),
            "positiveMinutes": (minutes or {}).get("evidence") == "positive",
        },
        "status": status_mapping,
        "source": ((status_mapping or {}).get("rawSource")
                   if (status_mapping or {}).get("rawSource") is not None
                   else (status_mapping or {}).get("source")),
        "sourceCanonical": (status_mapping or {}).get("source"),
        "originalStatus": (status_mapping or {}).get("originalStatus"),
        "observation": observation,
        "observationRevision": observation.get("knownFrom"),
        "countEvidence": counts or {
            "presentFields": [], "normalizedCounts": {}, "rawCounts": {},
            "missingFields": [], "invalidFields": [],
            "requiredFields": list(config["requiredInputs"]) if config else [],
        },
        "scoring": {
            "status": scoring_status,
            "reason": (reasons[0] if reasons else None),
            "config": config,
            "requiredInputs": list(config["requiredInputs"]) if config else [],
            "missingInputs": list((counts or {}).get("missingFields", [])),
            "invalidInputs": list((counts or {}).get("invalidFields", [])),
            "disciplineRequired": bool(config and config.get("disciplineRequired")),
            "disciplineVerified": discipline_verified,
            "disciplineUnverified": bool(
                state == "verified_played" and config
                and config.get("disciplineRequired")
                and discipline_verified is not True
            ),
            "provisionalFpts": None,
            "authoritativeFpts": None,
            "computedFpts": None,
            "authoritativeFptsSource": None,
            "postedTotalEvidence": None,
            "formulaVersion": "model.score",
        },
        "grade": {
            "availability": grade_availability,
            "status": grade_status,
            "authoritativeEligible": False,
            "provisionalSummaryEligible": state in {"verified_played", "verified_dnp"},
            "pending": state in {"unknown_incomplete", "missing_final"},
            "excludedNonappearance": state == "verified_dnp",
            "reason": reasons[0] if reasons else None,
            "reasons": list(reasons),
        },
        "reasons": list(reasons),
        "evidenceFingerprint": None,
    }


def _json_safe(value):
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return repr(value)


def _fingerprint(payload):
    encoded = json.dumps(_json_safe(payload), sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _finalize_fingerprint(result):
    substantive = {
        "classifierVersion": result["classifierVersion"],
        "resultState": result["resultState"],
        "originalStatus": result["originalStatus"],
        "source": result["source"],
        "observationGame": result["observation"].get("game"),
        "observationPlayer": result["observation"].get("player"),
        "observationDate": result["observation"].get("date"),
        "minutesRaw": result["appearance"].get("minutesRaw"),
        "minutesValue": result["appearance"].get("minutes"),
        "minutesEvidence": result["appearance"].get("minutesEvidence"),
        "normalizedCounts": result["countEvidence"].get("normalizedCounts"),
        "missingFields": list(result["countEvidence"].get("missingFields") or []),
        "invalidFields": list(result["countEvidence"].get("invalidFields") or []),
        "statusCanonical": (result["status"] or {}).get("canonicalStatus"),
        "statusRule": (result["status"] or {}).get("mappingRule"),
        "statusDocumented": (result["status"] or {}).get("documented"),
        "scoringStatus": result["scoring"].get("status"),
        "scoringVersion": ((result["scoring"].get("config") or {})
                           .get("scoringVersion")),
        "requiredInputs": list(result["scoring"].get("requiredInputs") or []),
        "disciplineRequired": result["scoring"].get("disciplineRequired"),
        "disciplineVerified": result["scoring"].get("disciplineVerified"),
        "provisionalFpts": result["scoring"].get("provisionalFpts"),
        "computedFpts": result["scoring"].get("computedFpts"),
        "authoritativeFpts": result["scoring"].get("authoritativeFpts"),
        "authoritativeFptsSource": result["scoring"].get(
            "authoritativeFptsSource"),
        "postedTotalEvidence": result["scoring"].get("postedTotalEvidence"),
        "gradeAvailability": result["grade"].get("availability"),
        "gradeStatus": result["grade"].get("status"),
        "reasons": list(result["reasons"]),
    }
    observation_basis = {
        "knownFrom": result["observation"].get("knownFrom"),
        "knownUntil": result["observation"].get("knownUntil"),
        "hash": result["observation"].get("hash"),
        "recordHash": result["observation"].get("recordHash"),
    }
    result["evidenceKey"] = _fingerprint(substantive)
    result["evidenceFingerprint"] = _fingerprint({
        "evidenceKey": result["evidenceKey"],
        "observation": observation_basis,
    })
    return result


def classify_result(record=None, *, scoring_weights=None, source=None,
                    known_from=None, known_until=None, decode_error=None,
                    raw_body_invalid=False, missing_context=None,
                    posted_total=None, posted_scoring_version=None,
                    posted_total_verified=None):
    """Classify one final appearance/outcome record with explicit evidence state.

    ``record=None`` is a missing final.  A scorecard-style revision wrapper
    ``{"actual": ..., "invalid": ..., "knownFrom": ..., "hash": ...}`` is
    accepted as well as a raw appearance row or an ML outcome record with a
    nested ``boxScore``/``minutes``.  ``decode_error``/``raw_body_invalid``
    mark an undecodable stored body as corrupt rather than missing.
    """
    config = (scoring_config_evidence(scoring_weights)
              if scoring_weights is not None else None)
    wrapper = record if isinstance(record, dict) else None
    wrapper_hash = wrapper.get("hash") if wrapper else None
    wrapper_date = wrapper.get("date") if wrapper else None
    wrapper_known = None
    if wrapper is not None and (
            "actual" in wrapper and
            any(key in wrapper for key in ("invalid", "hash", "knownFrom"))):
        wrapper_known = wrapper.get("knownFrom")
        known_from = known_from if known_from is not None else wrapper_known
        if wrapper.get("invalid") or decode_error or raw_body_invalid:
            observation = _observation(
                {}, known_from=known_from, known_until=known_until,
                source=source,
                original_status=None, wrapper_hash=wrapper_hash,
                wrapper_date=wrapper_date)
            result = _empty_classification(
                "corrupt_contradictory",
                reasons=["FINAL_BODY_DECODE_FAILED"],
                status_mapping=map_source_status(None, source=source),
                observation=observation, config=config)
            return _finalize_fingerprint(result)
        record = wrapper.get("actual")
        if record is None:
            observation = _observation(
                {}, known_from=known_from, known_until=known_until,
                source=source,
                original_status=None, wrapper_hash=wrapper_hash,
                wrapper_date=wrapper_date)
            result = _empty_classification(
                "corrupt_contradictory",
                reasons=["FINAL_BODY_MISSING_ACTUAL"],
                status_mapping=map_source_status(None, source=source),
                observation=observation, config=config)
            return _finalize_fingerprint(result)

    if decode_error or raw_body_invalid:
        observation = _observation(
            wrapper or {}, known_from=known_from, known_until=known_until,
            source=source,
            original_status=None, wrapper_hash=wrapper_hash,
            wrapper_date=wrapper_date)
        result = _empty_classification(
            "corrupt_contradictory",
            reasons=["FINAL_BODY_DECODE_FAILED"],
            status_mapping=map_source_status(None, source=source),
            observation=observation, config=config)
        return _finalize_fingerprint(result)

    if record is None:
        observation = _observation(
            missing_context if isinstance(missing_context, dict) else {},
            known_from=known_from, known_until=known_until, source=source,
            original_status=None, wrapper_hash=wrapper_hash,
            wrapper_date=wrapper_date)
        result = _empty_classification(
            "missing_final",
            reasons=["MISSING_FINAL"],
            status_mapping=map_source_status(None, source=source),
            observation=observation, config=config)
        if missing_context:
            result["missingContext"] = copy.deepcopy(missing_context)
        return _finalize_fingerprint(result)

    if not isinstance(record, dict):
        observation = _observation(
            {}, known_from=known_from, known_until=known_until, source=source,
            original_status=None, wrapper_hash=wrapper_hash,
            wrapper_date=wrapper_date)
        result = _empty_classification(
            "corrupt_contradictory",
            reasons=["FINAL_BODY_NOT_A_MAPPING"],
            status_mapping=map_source_status(None, source=source),
            observation=observation, config=config)
        return _finalize_fingerprint(result)

    record_status = record.get("status")
    original_status = (record.get("statusRaw")
                       if "statusRaw" in record else record_status)
    source_value = (source if source is not None else
                    record.get("statusSource") or record.get("boxSource") or
                    record.get("source") or "appearance")
    played_flag = record.get("played")
    if played_flag is None and "playedVerified" in record:
        played_flag = record.get("playedVerified")
    if played_flag is None:
        played_flag = record.get("statusPlayedFlag")
    in_box_value = record.get("inBoxScore")
    if in_box_value is None:
        in_box_value = record.get("statusInBoxScore")
    status_mapping = map_source_status(
        original_status, source=source_value,
        played=played_flag, in_box_score=in_box_value,
        reason=record.get("reason"))
    observation = _observation(
        record, known_from=known_from, known_until=known_until,
        source=source_value,
        original_status=original_status, wrapper_hash=wrapper_hash,
        wrapper_date=wrapper_date, record_status=record_status)
    minutes = _extract_minutes(record)
    discipline_raw = record.get("disciplineVerified")
    if discipline_raw is None and "discipline_verified" in record:
        discipline_raw = record.get("discipline_verified")
    discipline_verified = True if discipline_raw is True else (
        False if discipline_raw is False else None)

    required_fields = (config["requiredInputs"] if config is not None
                       else _ordered_input_fields(COUNT_FIELD_SET))
    counts = _check_counts(record, required_fields)
    counts["requiredFields"] = list(required_fields)

    explicit_played = _flag_value(played_flag)
    canonical_status = status_mapping["canonicalStatus"]

    # Corrupt/invalid evidence checks first: invalid minutes are neither played
    # nor a verified nonappearance.
    if minutes["evidence"] == "invalid":
        result = _empty_classification(
            "corrupt_contradictory", reasons=["INVALID_MINUTES"],
            status_mapping=status_mapping, observation=observation,
            minutes=minutes, counts=counts, config=config,
            discipline_verified=discipline_verified)
        return _finalize_fingerprint(result)

    # A stored ingestion canonical status or canonical record status must not
    # contradict the raw status/source mapping.  Missing/unrecognized labels
    # are not an assertion of a canonical state and are left to the mapping.
    provenance_conflict = False
    stored_canonical = record.get("statusCanonical")
    if (stored_canonical in {"played", "dnp", "unknown"}
            and stored_canonical != canonical_status):
        provenance_conflict = True
    if record_status is not None:
        record_mapping = map_source_status(record_status, source=source_value)
        if (record_mapping["canonicalStatus"] in {"played", "dnp"}
                and record_mapping["canonicalStatus"] != canonical_status):
            provenance_conflict = True
    if provenance_conflict:
        result = _empty_classification(
            "corrupt_contradictory", reasons=["CONTRADICTORY_STATUS_PROVENANCE"],
            status_mapping=status_mapping, observation=observation,
            minutes=minutes, counts=counts, config=config,
            discipline_verified=discipline_verified)
        return _finalize_fingerprint(result)

    if explicit_played is True and canonical_status == "dnp":
        result = _empty_classification(
            "corrupt_contradictory",
            reasons=["CONTRADICTORY_PLAYED_FLAG_AND_NONAPPEARANCE_STATUS"],
            status_mapping=status_mapping, observation=observation,
            minutes=minutes, counts=counts, config=config,
            discipline_verified=discipline_verified)
        return _finalize_fingerprint(result)
    if explicit_played is False and canonical_status == "played":
        result = _empty_classification(
            "corrupt_contradictory",
            reasons=["CONTRADICTORY_PLAYED_FLAG_AND_PLAYED_STATUS"],
            status_mapping=status_mapping, observation=observation,
            minutes=minutes, counts=counts, config=config,
            discipline_verified=discipline_verified)
        return _finalize_fingerprint(result)

    if canonical_status == "played":
        if minutes["evidence"] == "zero":
            result = _empty_classification(
                "corrupt_contradictory",
                reasons=["PLAYED_STATUS_ZERO_MINUTES"],
                status_mapping=status_mapping, observation=observation,
                minutes=minutes, counts=counts, config=config,
                discipline_verified=discipline_verified)
            return _finalize_fingerprint(result)
        if minutes["evidence"] == "missing":
            result = _empty_classification(
                "unknown_incomplete",
                reasons=["MISSING_MINUTES_FOR_PLAYED_STATUS"],
                status_mapping=status_mapping, observation=observation,
                minutes=minutes, counts=counts, config=config,
                discipline_verified=discipline_verified)
            return _finalize_fingerprint(result)
        if counts["invalidFields"]:
            result = _empty_classification(
                "corrupt_contradictory",
                reasons=["INVALID_COUNT_EVIDENCE"],
                status_mapping=status_mapping, observation=observation,
                minutes=minutes, counts=counts, config=config,
                discipline_verified=discipline_verified)
            result["countEvidence"] = counts
            return _finalize_fingerprint(result)
        if counts["missingFields"]:
            result = _empty_classification(
                "unknown_incomplete",
                reasons=["MISSING_REQUIRED_SCORING_EVIDENCE"],
                status_mapping=status_mapping, observation=observation,
                minutes=minutes, counts=counts, config=config,
                discipline_verified=discipline_verified)
            result["countEvidence"] = counts
            return _finalize_fingerprint(result)
        box_evidence = box_consistency_evidence(counts["normalizedCounts"])
        if box_evidence["reasons"]:
            result = _empty_classification(
                "corrupt_contradictory",
                reasons=["BOX_CONSISTENCY_FAILED",
                         *("BOX_" + reason.upper()
                           for reason in box_evidence["reasons"])],
                status_mapping=status_mapping, observation=observation,
                minutes=minutes, counts=counts, config=config,
                discipline_verified=discipline_verified)
            result["countEvidence"] = counts
            result["boxConsistency"] = box_evidence
            return _finalize_fingerprint(result)
        # Verified played with complete required count evidence.  Discipline
        # verification affects scoring/grade authority, not appearance state.
        result = _empty_classification(
            "verified_played", reasons=[],
            status_mapping=status_mapping, observation=observation,
            minutes=minutes, counts=counts, config=config,
            discipline_verified=discipline_verified)
        result["countEvidence"] = counts
        result["boxConsistency"] = box_evidence
        result["appearance"]["status"] = "verified_played"
        result["appearance"]["verifiedPlayed"] = True
        result["appearance"]["minutes"] = minutes["value"]
        result["scoring"]["missingInputs"] = []
        result["scoring"]["invalidInputs"] = []
        posted_evidence = _extract_posted_total_evidence(
            record, posted_total, posted_scoring_version,
            posted_total_verified)
        _populate_scoring_evidence(
            result, record, scoring_weights, config, counts, minutes,
            discipline_verified, posted_evidence)
        return _finalize_fingerprint(result)

    if canonical_status == "dnp" and status_mapping["documented"]:
        if minutes["evidence"] == "positive":
            result = _empty_classification(
                "corrupt_contradictory",
                reasons=["NONAPPEARANCE_STATUS_POSITIVE_MINUTES"],
                status_mapping=status_mapping, observation=observation,
                minutes=minutes, counts=counts, config=config,
                discipline_verified=discipline_verified)
            result["countEvidence"] = counts
            return _finalize_fingerprint(result)
        dnp_counts = dnp_box_contradictions(counts)
        if dnp_counts["invalidFields"]:
            result = _empty_classification(
                "corrupt_contradictory",
                reasons=["INVALID_COUNT_EVIDENCE"],
                status_mapping=status_mapping, observation=observation,
                minutes=minutes, counts=counts, config=config,
                discipline_verified=discipline_verified)
            result["countEvidence"] = counts
            result["boxConsistency"] = {
                "valid": False,
                "reasons": ["invalid_count_evidence"],
                "invalidFields": dnp_counts["invalidFields"],
                "normalizedCounts": copy.deepcopy(
                    counts["normalizedCounts"]),
            }
            return _finalize_fingerprint(result)
        if dnp_counts["positiveFields"]:
            result = _empty_classification(
                "corrupt_contradictory",
                reasons=["NONAPPEARANCE_STATUS_POSITIVE_COUNTS"],
                status_mapping=status_mapping, observation=observation,
                minutes=minutes, counts=counts, config=config,
                discipline_verified=discipline_verified)
            result["countEvidence"] = counts
            result["boxConsistency"] = {
                "valid": False,
                "reasons": ["nonappearance_positive_counts"],
                "positiveFields": dnp_counts["positiveFields"],
                "normalizedCounts": copy.deepcopy(
                    counts["normalizedCounts"]),
            }
            return _finalize_fingerprint(result)
        reason = "DOCUMENTED_NONAPPEARANCE_STATUS"
        result = _empty_classification(
            "verified_dnp", reasons=[reason],
            status_mapping=status_mapping, observation=observation,
            minutes=minutes, counts=counts, config=config,
            discipline_verified=discipline_verified)
        result["countEvidence"] = counts
        result["scoring"].update({
            "status": "not_applicable",
            "reason": reason,
            "missingInputs": [],
            "invalidInputs": [],
            "disciplineUnverified": False,
        })
        result["grade"].update({
            "availability": "excluded_verified_nonappearance",
            "status": "excluded",
            "authoritativeEligible": False,
            "provisionalSummaryEligible": True,
            "pending": False,
            "excludedNonappearance": True,
            "reason": reason,
            "reasons": [reason],
        })
        return _finalize_fingerprint(result)

    # Unknown/blank/unrecognized status: never a DNP and never scoreable as a
    # played game until status evidence is corrected.
    missing_status = status_mapping.get("mappingRule") == "missing_status"
    reason = ("MISSING_STATUS" if missing_status else
              "UNRECOGNIZED_OR_UNKNOWN_STATUS")
    if minutes["evidence"] == "positive":
        reason = ("MISSING_STATUS_WITH_POSITIVE_MINUTES" if missing_status else
                  "UNRECOGNIZED_STATUS_WITH_POSITIVE_MINUTES")
    result = _empty_classification(
        "unknown_incomplete", reasons=[reason],
        status_mapping=status_mapping, observation=observation,
        minutes=minutes, counts=counts, config=config,
        discipline_verified=discipline_verified)
    result["countEvidence"] = counts
    result["grade"].update({
        "availability": "pending_unknown_incomplete",
        "status": "pending",
        "authoritativeEligible": False,
        "provisionalSummaryEligible": False,
        "pending": True,
        "excludedNonappearance": False,
        "reason": reason,
        "reasons": [reason],
    })
    return _finalize_fingerprint(result)


def _build_scoring_line(normalized_counts, minutes):
    line = {field: int(value) for field, value in normalized_counts.items()}
    if minutes and minutes.get("value") is not None:
        line["min"] = float(minutes["value"])
    return line


def _populate_scoring_evidence(result, record, weights, config, counts,
                               minutes, discipline_verified,
                               posted_evidence=None):
    if weights is None:
        result["scoring"].update({
            "status": "not_evaluated",
            "reason": "SCORING_CONFIG_MISSING",
            "disciplineUnverified": False,
            "provisionalFpts": None,
            "authoritativeFpts": None,
            "authoritativeFptsSource": None,
            "postedTotalEvidence": copy.deepcopy(posted_evidence),
        })
        result["grade"].update({
            "availability": "unavailable_scoring_evidence",
            "status": "unavailable",
            "authoritativeEligible": False,
            "provisionalSummaryEligible": False,
            "pending": False,
            "excludedNonappearance": False,
            "reason": "SCORING_CONFIG_MISSING",
            "reasons": ["SCORING_CONFIG_MISSING"],
        })
        result["reasons"] = ["SCORING_CONFIG_MISSING"]
        return
    if not config.get("valid"):
        reason = ("UNSUPPORTED_SCORING_RULES"
                  if config.get("unsupportedNonzeroRules") else
                  "INVALID_SCORING_CONFIG")
        result["scoring"].update({
            "status": "unavailable_corrupt",
            "reason": reason,
            "disciplineUnverified": False,
            "provisionalFpts": None,
            "authoritativeFpts": None,
            "authoritativeFptsSource": None,
            "postedTotalEvidence": copy.deepcopy(posted_evidence),
        })
        result["grade"].update({
            "availability": "unavailable_scoring_evidence",
            "status": "unavailable",
            "authoritativeEligible": False,
            "provisionalSummaryEligible": False,
            "pending": False,
            "excludedNonappearance": False,
            "reason": reason,
            "reasons": [reason],
        })
        result["reasons"] = [reason]
        return
    line = _build_scoring_line(counts["normalizedCounts"], minutes)
    computed = None
    try:
        value = float(model_module.score(line, weights))
        if math.isfinite(value):
            computed = value
    except (KeyError, TypeError, ValueError, ArithmeticError):
        computed = None
    if computed is None:
        result["scoring"].update({
            "status": "unavailable_corrupt",
            "reason": "SCORER_EVALUATION_FAILED",
            "disciplineUnverified": False,
            "provisionalFpts": None,
            "authoritativeFpts": None,
            "computedFpts": None,
            "authoritativeFptsSource": None,
            "postedTotalEvidence": copy.deepcopy(posted_evidence),
        })
        result["grade"].update({
            "availability": "unavailable_scoring_evidence",
            "status": "unavailable",
            "authoritativeEligible": False,
            "provisionalSummaryEligible": False,
            "pending": False,
            "excludedNonappearance": False,
            "reason": "SCORER_EVALUATION_FAILED",
            "reasons": ["SCORER_EVALUATION_FAILED"],
        })
        result["reasons"] = ["SCORER_EVALUATION_FAILED"]
        return
    posted = copy.deepcopy(posted_evidence)
    if posted is not None:
        version_match = bool(
            config.get("scoringVersion") is not None
            and posted.get("scoringVersion") == config.get("scoringVersion"))
        posted["comparable"] = bool(version_match and posted.get("valid"))
        if not posted.get("valid"):
            posted["reason"] = "INVALID_POSTED_TOTAL"
        elif not version_match:
            posted["reason"] = "POSTED_TOTAL_SCORING_VERSION_MISMATCH"
        elif not posted.get("verified"):
            posted["reason"] = "POSTED_TOTAL_UNVERIFIED"
        else:
            posted["reason"] = None
            posted["agreesWithComputed"] = math.isclose(
                float(posted["value"]), computed, rel_tol=0.0, abs_tol=1e-9)
        posted["authoritativeUsable"] = bool(
            posted.get("comparable") and posted.get("verified")
            and posted.get("value") is not None)
    result["scoring"]["computedFpts"] = computed
    result["scoring"]["postedTotalEvidence"] = posted
    if config["disciplineRequired"] and discipline_verified is not True:
        result["scoring"].update({
            "status": "provisional_unverified_discipline",
            "reason": "DISCIPLINE_UNVERIFIED_REQUIRED",
            "provisionalFpts": computed,
            "authoritativeFpts": None,
            "authoritativeFptsSource": None,
            "disciplineUnverified": True,
            "provisionalNote": ("Required technical/flagrant discipline weights "
                                "are nonzero and disciplineVerified is not true; "
                                "value is diagnostic/provisional only."),
        })
        result["grade"].update({
            "availability": "provisional_summary_only",
            "status": "provisional",
            "authoritativeEligible": False,
            "provisionalSummaryEligible": True,
            "pending": False,
            "excludedNonappearance": False,
            "reason": "DISCIPLINE_UNVERIFIED_REQUIRED",
            "reasons": ["DISCIPLINE_UNVERIFIED_REQUIRED"],
        })
        result["reasons"] = ["DISCIPLINE_UNVERIFIED_REQUIRED"]
        return
    if posted is not None and posted.get("authoritativeUsable"):
        authoritative_fpts = float(posted["value"])
        authoritative_source = "posted_total"
    else:
        authoritative_fpts = computed
        authoritative_source = "computed_box_line"
    result["scoring"].update({
        "status": "verified_complete",
        "reason": None,
        "provisionalFpts": computed,
        "authoritativeFpts": authoritative_fpts,
        "authoritativeFptsSource": authoritative_source,
        "disciplineUnverified": False,
    })
    result["grade"].update({
        "availability": "authoritative",
        "status": "graded",
        "authoritativeEligible": True,
        "provisionalSummaryEligible": True,
        "pending": False,
        "excludedNonappearance": False,
        "reason": None,
        "reasons": [],
    })
    result["reasons"] = []


def provisional_summary(classification):
    """Return a clearly labeled provisional historical summary, never a grade."""
    result = classification
    scoring = result.get("scoring") or {}
    return {
        "recordType": "provisional_historical_summary",
        "authoritative": False,
        "diagnosticOnly": True,
        "classifierVersion": result.get("classifierVersion"),
        "resultState": result.get("resultState"),
        "scoringEvidenceStatus": scoring.get("status"),
        "gradeAvailability": (result.get("grade") or {}).get("availability"),
        "provisionalSummaryEligible": bool(
            (result.get("grade") or {}).get("provisionalSummaryEligible")),
        "excludedNonappearance": bool(
            (result.get("grade") or {}).get("excludedNonappearance")),
        "fpts": scoring.get("provisionalFpts"),
        "computedFpts": scoring.get("computedFpts"),
        "authoritativeFpts": scoring.get("authoritativeFpts"),
        "authoritativeFptsSource": scoring.get("authoritativeFptsSource"),
        "authoritativeGradeEligible": bool(
            (result.get("grade") or {}).get("authoritativeEligible")),
        "reason": scoring.get("reason") or (
            result.get("grade") or {}).get("reason"),
        "provenance": {
            "originalStatus": result.get("originalStatus"),
            "source": result.get("source"),
            "observation": copy.deepcopy(result.get("observation")),
            "weights": copy.deepcopy(
                (scoring.get("config") or {}).get("weights")),
            "scoringVersion": (scoring.get("config") or {}).get(
                "scoringVersion"),
            "disciplineRequired": scoring.get("disciplineRequired"),
            "disciplineVerified": scoring.get("disciplineVerified"),
            "requiredInputs": list(scoring.get("requiredInputs") or []),
            "postedTotalEvidence": copy.deepcopy(
                scoring.get("postedTotalEvidence")),
        },
    }


def authoritative_grade(classification):
    """Return grade evidence; only verified-complete played outcomes grade."""
    result = classification
    grade = result.get("grade") or {}
    scoring = result.get("scoring") or {}
    available = bool(grade.get("authoritativeEligible")
                     and scoring.get("status") == "verified_complete"
                     and scoring.get("authoritativeFpts") is not None)
    return {
        "recordType": "authoritative_grade_evidence",
        "available": available,
        "authoritative": available,
        "resultState": result.get("resultState"),
        "gradeAvailability": grade.get("availability"),
        "gradeStatus": grade.get("status"),
        "authoritativeEligible": bool(grade.get("authoritativeEligible")),
        "provisionalSummaryEligible": bool(
            grade.get("provisionalSummaryEligible")),
        "excludedNonappearance": bool(grade.get("excludedNonappearance")),
        "pending": bool(grade.get("pending")),
        "fpts": scoring.get("authoritativeFpts") if available else None,
        "provisionalFpts": scoring.get("provisionalFpts"),
        "computedFpts": scoring.get("computedFpts"),
        "authoritativeFptsSource": (
            scoring.get("authoritativeFptsSource") if available else None),
        "postedTotalEvidence": copy.deepcopy(
            scoring.get("postedTotalEvidence")),
        "reason": grade.get("reason"),
        "observationRevision": result.get("observationRevision"),
        "observationKnownUntil": (result.get("observation") or {}).get(
            "knownUntil"),
        "originalStatus": result.get("originalStatus"),
        "source": result.get("source"),
        "scoringEvidenceStatus": scoring.get("status"),
        "evidenceFingerprint": result.get("evidenceFingerprint"),
    }


def evaluate_beat_threshold(classification, score_to_beat):
    """Evaluate strict FPTS > scoreToBeat with provisional/authoritative split."""
    if isinstance(score_to_beat, bool):
        raise ValueError("scoreToBeat must be a finite number")
    try:
        threshold = float(score_to_beat)
    except (TypeError, ValueError) as error:
        raise ValueError("scoreToBeat must be a finite number") from error
    if not math.isfinite(threshold):
        raise ValueError("scoreToBeat must be a finite number")
    scoring = classification.get("scoring") or {}
    grade = classification.get("grade") or {}
    provisional = scoring.get("provisionalFpts")
    authoritative = scoring.get("authoritativeFpts")
    provisional_available = provisional is not None and math.isfinite(float(provisional))
    authoritative_available = bool(
        grade.get("authoritativeEligible")
        and scoring.get("status") == "verified_complete"
        and authoritative is not None and math.isfinite(float(authoritative)))
    return {
        "rule": "FPTS > scoreToBeat",
        "strictGreaterThan": True,
        "scoreToBeat": threshold,
        "provisionalAvailable": provisional_available,
        "provisionalFpts": (float(provisional) if provisional_available else None),
        "provisionalBeat": (bool(float(provisional) > threshold)
                            if provisional_available else None),
        "authoritativeAvailable": authoritative_available,
        "authoritativeFpts": (float(authoritative)
                              if authoritative_available else None),
        "authoritativeBeat": (bool(float(authoritative) > threshold)
                              if authoritative_available else None),
        "reason": (grade.get("reason") if not authoritative_available else None),
    }


def classify_transition(previous, current):
    """Describe a correction transition and required append-only regrade work."""
    prev_state = previous.get("resultState")
    curr_state = current.get("resultState")
    prev_score = (previous.get("scoring") or {}).get("status")
    curr_score = (current.get("scoring") or {}).get("status")
    prev_auth = bool((previous.get("grade") or {}).get("authoritativeEligible"))
    curr_auth = bool((current.get("grade") or {}).get("authoritativeEligible"))
    prev_fpts = (previous.get("scoring") or {}).get("authoritativeFpts")
    curr_fpts = (current.get("scoring") or {}).get("authoritativeFpts")
    prev_fp = previous.get("evidenceFingerprint")
    curr_fp = current.get("evidenceFingerprint")
    previous_observation = previous.get("observation") or {}
    current_observation = current.get("observation") or {}
    observation_changed = any(
        previous_observation.get(key) != current_observation.get(key)
        for key in ("knownFrom", "knownUntil", "hash"))
    if "evidenceKey" in previous or "evidenceKey" in current:
        evidence_changed = (previous.get("evidenceKey")
                            != current.get("evidenceKey"))
    else:
        evidence_changed = bool(prev_fp != curr_fp)
    if prev_state == "unknown_incomplete" and curr_state == "verified_played":
        kind = "unknown_to_played"
    elif prev_state == "verified_played" and curr_state == "verified_dnp":
        kind = "played_to_verified_dnp"
    elif prev_state == "verified_dnp" and curr_state == "verified_played":
        kind = "verified_dnp_to_played"
    elif prev_state == "verified_played" and curr_state == "unknown_incomplete":
        kind = "played_to_unknown"
    elif prev_state == "verified_played" and curr_state == "verified_played":
        if (prev_score == "provisional_unverified_discipline"
                and curr_score == "verified_complete"):
            kind = "unverified_discipline_to_verified"
        elif (prev_score == "verified_complete"
                and curr_score == "provisional_unverified_discipline"):
            kind = "verified_discipline_to_unverified"
        elif evidence_changed:
            kind = "played_evidence_corrected"
        elif observation_changed:
            kind = "observation_revision_changed"
        else:
            kind = "unchanged"
    elif (prev_state == curr_state and prev_score == curr_score
          and evidence_changed):
        kind = "evidence_corrected"
    elif (prev_state == curr_state and prev_score == curr_score
          and observation_changed):
        kind = "observation_revision_changed"
    elif prev_state == curr_state and prev_score == curr_score:
        kind = "unchanged"
    else:
        kind = f"{prev_state}_to_{curr_state}"
    requires_regrade = bool(evidence_changed or observation_changed
                            or prev_state != curr_state
                            or prev_score != curr_score)
    invalidate_authoritative = bool(
        prev_auth and (not curr_auth or prev_fpts != curr_fpts
                       or (evidence_changed
                           and kind in {"played_evidence_corrected",
                                        "evidence_corrected",
                                        "unverified_discipline_to_verified",
                                        "verified_discipline_to_unverified"})))
    if prev_auth == curr_auth and not requires_regrade:
        direction = "unchanged"
    elif curr_auth and not prev_auth:
        direction = "upgrade"
    elif prev_auth and not curr_auth:
        direction = "downgrade"
    elif (prev_auth == curr_auth and prev_fpts == curr_fpts
          and not evidence_changed):
        direction = "provenance_only"
    else:
        direction = "change" if requires_regrade else "unchanged"
    return {
        "transitionKind": kind,
        "fromResultState": prev_state,
        "toResultState": curr_state,
        "fromScoringStatus": prev_score,
        "toScoringStatus": curr_score,
        "fromAuthoritativeEligible": prev_auth,
        "toAuthoritativeEligible": curr_auth,
        "authoritativeEligibilityChanged": prev_auth != curr_auth,
        "fromAuthoritativeFpts": prev_fpts,
        "toAuthoritativeFpts": curr_fpts,
        "evidenceChanged": evidence_changed,
        "observationRevisionChanged": observation_changed,
        "requiresRegrade": requires_regrade,
        "invalidateAuthoritative": invalidate_authoritative,
        "appendOnlyHistoryRequired": requires_regrade,
        "direction": direction,
        "fromObservation": copy.deepcopy(previous.get("observation")),
        "toObservation": copy.deepcopy(current.get("observation")),
        "fromEvidenceKey": previous.get("evidenceKey"),
        "toEvidenceKey": current.get("evidenceKey"),
        "fromEvidenceFingerprint": prev_fp,
        "toEvidenceFingerprint": curr_fp,
    }


def legacy_appearance_status(appearance):
    """Compatibility status for legacy callers expecting played/dnp/unknown.

    Corrupt, incomplete and missing evidence collapse to ``unknown`` (pending)
    rather than nonappearance.  Full consumers should use classify_result().
    """
    result = classify_result(appearance)
    if result["resultState"] == "verified_played":
        return "played"
    if result["resultState"] == "verified_dnp":
        return "dnp"
    return "unknown"


def load_fixture(path=None):
    fixture_path = Path(path) if path is not None else FIXTURE_PATH
    return json.loads(fixture_path.read_text())


def validate_fixture(fixture):
    """Validate the versioned A17a fixture contract and return a summary."""
    if not isinstance(fixture, dict):
        raise ValueError("fixture must be a mapping")
    for key in ("fixtureVersion", "classifierVersion", "scoringConfigs",
                "sourceStatusMappings", "cases", "transitions"):
        if key not in fixture:
            raise ValueError(f"fixture missing {key}")
    if fixture["fixtureVersion"] != FIXTURE_VERSION:
        raise ValueError(f"unsupported fixture version {fixture['fixtureVersion']!r}")
    if fixture["classifierVersion"] != CLASSIFIER_VERSION:
        raise ValueError(
            f"unsupported classifier version {fixture['classifierVersion']!r}")
    case_ids = [case.get("caseId") for case in fixture["cases"]]
    if any(not case_id for case_id in case_ids) or len(case_ids) != len(set(case_ids)):
        raise ValueError("fixture caseIds must be unique nonempty strings")
    configs = fixture["scoringConfigs"]
    if not isinstance(configs, dict) or not configs:
        raise ValueError("fixture scoringConfigs must be a nonempty mapping")
    for name, config in configs.items():
        if not isinstance(config, dict) or "weights" not in config:
            raise ValueError(f"scoringConfig {name!r} lacks weights")
    for case in fixture["cases"]:
        if "record" not in case and "decodeError" not in case:
            raise ValueError(f"case {case.get('caseId')} lacks record")
        if "weightsRef" not in case and "weights" not in case:
            raise ValueError(f"case {case.get('caseId')} lacks scoring weights")
        if "weightsRef" in case and case["weightsRef"] not in configs:
            raise ValueError(
                f"case {case.get('caseId')} refers to unknown weightsRef")
        if "expected" not in case:
            raise ValueError(f"case {case.get('caseId')} lacks expected")
        expected = case["expected"]
        if expected.get("resultState") not in RESULT_STATES:
            raise ValueError(f"case {case.get('caseId')} has invalid resultState")
        if ("scoringStatus" in expected and expected["scoringStatus"]
                not in SCORING_EVIDENCE_STATES):
            raise ValueError(
                f"case {case.get('caseId')} has invalid scoringStatus")
        if ("gradeAvailability" in expected and expected["gradeAvailability"]
                not in GRADE_AVAILABILITY_STATES):
            raise ValueError(
                f"case {case.get('caseId')} has invalid gradeAvailability")
    mapping_states = {"played", "dnp", "unknown"}
    for mapping in fixture["sourceStatusMappings"]:
        if "input" not in mapping or "expected" not in mapping:
            raise ValueError("sourceStatusMapping lacks input/expected")
        if mapping["expected"].get("canonicalStatus") not in mapping_states:
            raise ValueError("sourceStatusMapping has invalid canonicalStatus")
    for transition in fixture["transitions"]:
        for key in ("fromCaseId", "toCaseId"):
            if transition.get(key) not in case_ids:
                raise ValueError(
                    f"transition {transition.get('transitionId')!r} has "
                    f"unknown {key}")
    return {
        "fixtureVersion": fixture["fixtureVersion"],
        "classifierVersion": fixture["classifierVersion"],
        "scoringConfigCount": len(fixture["scoringConfigs"]),
        "sourceMappingCount": len(fixture["sourceStatusMappings"]),
        "caseCount": len(fixture["cases"]),
        "transitionCount": len(fixture["transitions"]),
        "caseIds": case_ids,
    }
