"""C20 canonical opportunity denominator contracts and source-ledger helpers.

Verified opportunity heads model a realized event count against a genuine
*opportunity* denominator (potential assists, rebound chances, opponent live-ball
turnovers or opponent near-rim attempts).  The realized event count itself is
never a denominator and legacy per-stat/``Per100`` aliases are not silently
treated as game-count opportunities.

This module is the single source of truth for:

* source-native denominator contracts per opportunity head (canonical field,
  scope, physical unit, source definition and event/opportunity subset rule);
* structural validation of supplied opportunity records (source identity,
  content digest, canonical game/player/team/date identity, observed
  availability, explicit game-count units and value sanity);
* independent source verification through a fail-closed verifier seam (there is
  no authoritative opportunity source in the current repository, so real
  opportunity heads remain unavailable unless an independently verified source
  binding is supplied);
* consumed-source ledger construction and hashing.

Contract fixtures and tests are synthetic/diagnostic only and never confer
real authority, model approval or activation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Mapping
from datetime import date, datetime, timezone

from . import replay_origin as replay

CONTRACT_VERSION = "c20-opportunity-denominator-1"
RECORD_CONTRACT_VERSION = "c20-opportunity-evidence-1"
LEDGER_VERSION = "c20-opportunity-consumed-ledger-1"
DENOMINATOR_DEFINITION_VERSION = "c20-source-native-denominators-1"
AUTHORITATIVE_OPPORTUNITY_SOURCE_AVAILABLE = False

GAME_COUNT_UNITS = frozenset({"game_count", "count"})
_RATE_UNIT_TOKENS = ("per100", "per_100", "per 100", "per-100", "perposs",
                     "per_poss", "per 100 poss", "rate")
_FIXTURE_SOURCE_TOKENS = frozenset({
    "synthetic", "fixture", "mock", "stub", "test", "legacy", "dummy",
    "fake", "contract",
})
_PLACEHOLDER_SOURCE_IDS = frozenset({
    "", "unknown", "none", "null", "na", "n/a", "unspecified", "tbd",
})

# ---------------------------------------------------------------------------
# Source-native denominator contracts
# ---------------------------------------------------------------------------
DENOMINATOR_CONTRACTS = {
    "ast": {
        "stat": "ast",
        "supported": True,
        "canonicalDenominatorKey": "potentialAssists",
        "sourceNativeField": "potentialAssists",
        "providerDefinition": (
            "Player-game passes that directly create a teammate field-goal "
            "attempt (made or missed); full-game provider tracking count."
        ),
        "scope": "player_game",
        "scopeFields": ("gameId", "playerId", "teamId", "targetDate"),
        "teamGame": False,
        "unit": "game_count",
        "unitSemantics": "nonnegative_integer_count_per_player_game",
        "eventSubsetOfOpportunity": True,
        "eventSubsetRule": "realized assists <= potential assists",
        "allowedRootKeys": ("potentialAssists",),
        "allowedShorthandKeys": ("ast",),
        "sharedDenominatorWith": (),
        "conversion": "identity (verified game-count denominator; no conversion)",
        "separatePredictorFields": (),
    },
    "oreb": {
        "stat": "oreb",
        "supported": True,
        "canonicalDenominatorKey": "reboundChances",
        "sourceNativeField": "reboundChances",
        "providerDefinition": (
            "Player-game total rebound chances recorded by the provider "
            "(offensive plus defensive opportunities)."
        ),
        "scope": "player_game",
        "scopeFields": ("gameId", "playerId", "teamId", "targetDate"),
        "teamGame": False,
        "unit": "game_count",
        "unitSemantics": "nonnegative_integer_count_per_player_game",
        "eventSubsetOfOpportunity": True,
        "eventSubsetRule": "realized offensive rebounds <= rebound chances",
        "allowedRootKeys": ("reboundChances",),
        "allowedShorthandKeys": ("oreb",),
        "sharedDenominatorWith": ("dreb",),
        "sharedDefinition": (
            "reboundChances is the provider's shared total player-game rebound "
            "chance count; oreb and dreb are separate realizations and both "
            "are subsets of the shared total. No separate offensive/defensive "
            "chance counts are asserted; conversion context is events per "
            "shared total rebound chance separately per head."
        ),
        "conversion": "identity (shared total game-count denominator)",
        "separatePredictorFields": (),
    },
    "dreb": {
        "stat": "dreb",
        "supported": True,
        "canonicalDenominatorKey": "reboundChances",
        "sourceNativeField": "reboundChances",
        "providerDefinition": (
            "Player-game total rebound chances recorded by the provider "
            "(offensive plus defensive opportunities)."
        ),
        "scope": "player_game",
        "scopeFields": ("gameId", "playerId", "teamId", "targetDate"),
        "teamGame": False,
        "unit": "game_count",
        "unitSemantics": "nonnegative_integer_count_per_player_game",
        "eventSubsetOfOpportunity": True,
        "eventSubsetRule": "realized defensive rebounds <= rebound chances",
        "allowedRootKeys": ("reboundChances",),
        "allowedShorthandKeys": ("dreb",),
        "sharedDenominatorWith": ("oreb",),
        "sharedDefinition": (
            "reboundChances is the provider's shared total player-game rebound "
            "chance count; oreb and dreb are separate realizations and both "
            "are subsets of the shared total. No separate offensive/defensive "
            "chance counts are asserted; conversion context is events per "
            "shared total rebound chance separately per head."
        ),
        "conversion": "identity (shared total game-count denominator)",
        "separatePredictorFields": (),
    },
    "stl": {
        "stat": "stl",
        "supported": True,
        "canonicalDenominatorKey": "opponentLiveBallTurnovers",
        "sourceNativeField": "opponentLiveBallTurnovers",
        "providerDefinition": (
            "Opponent team-game live-ball turnovers committed in the target "
            "game (provider live-ball turnover definition, e.g. bad pass / "
            "lost ball); full opponent team-game count, not a per-100 rate."
        ),
        "scope": "opponent_team_game",
        "scopeFields": ("gameId", "playerId", "teamId", "opponentTeamId",
                        "targetDate"),
        "teamGame": True,
        "unit": "game_count",
        "unitSemantics": "nonnegative_integer_count_per_opponent_team_game",
        "eventSubsetOfOpportunity": True,
        "eventSubsetRule": "realized steals <= opponent live-ball turnovers",
        "allowedRootKeys": ("opponentLiveBallTurnovers",),
        "allowedShorthandKeys": ("stl",),
        "sharedDenominatorWith": (),
        "conversion": "identity (verified opponent-team-game count)",
        "separatePredictorFields": (
            "opp_live_ball_turnovers_committed_per100",
            "opponentLiveBallTurnoversPer100",
        ),
        "per100Policy": (
            "opponentLiveBallTurnoversPer100 is a per-100-possession rate and "
            "is retained only as an origin-known predictor/per-minute fallback; "
            "it is never treated as a game-count denominator and no conversion "
            "is performed without independently verified possession exposure "
            "and a documented formula matching training and inference."
        ),
    },
    "blk": {
        "stat": "blk",
        "supported": True,
        "canonicalDenominatorKey": "opponentNearRimFga",
        "sourceNativeField": "opponentNearRimFga",
        "providerDefinition": (
            "Opponent team-game field-goal attempts within the provider "
            "near-rim distance (made and missed); full opponent team-game "
            "count, not a per-100 rate."
        ),
        "scope": "opponent_team_game",
        "scopeFields": ("gameId", "playerId", "teamId", "opponentTeamId",
                        "targetDate"),
        "teamGame": True,
        "unit": "game_count",
        "unitSemantics": "nonnegative_integer_count_per_opponent_team_game",
        "eventSubsetOfOpportunity": True,
        "eventSubsetRule": "realized blocks <= opponent near-rim attempts",
        "allowedRootKeys": ("opponentNearRimFga",),
        "allowedShorthandKeys": ("blk",),
        "sharedDenominatorWith": (),
        "conversion": "identity (verified opponent-team-game count)",
        "separatePredictorFields": (
            "opp_near_rim_fga_per100",
            "opponentNearRimFgaPer100",
        ),
        "per100Policy": (
            "opponentNearRimFgaPer100 is a per-100-possession rate and is "
            "retained only as an origin-known predictor/per-minute fallback; "
            "it is never treated as a game-count denominator and no conversion "
            "is performed without independently verified possession exposure "
            "and a documented formula matching training and inference."
        ),
    },
    "tov": {
        "stat": "tov",
        "supported": False,
        "canonicalDenominatorKey": None,
        "sourceNativeField": None,
        "providerDefinition": None,
        "scope": None,
        "scopeFields": (),
        "teamGame": None,
        "unit": None,
        "unitSemantics": None,
        "eventSubsetOfOpportunity": None,
        "allowedRootKeys": (),
        "allowedShorthandKeys": (),
        "sharedDenominatorWith": (),
        "conversion": "retained per-minute only; no verified denominator",
        "separatePredictorFields": (),
    },
}

# Legacy aliases that are never accepted as denominators.
LEGACY_DENOMINATOR_ALIASES = {
    "ast": ("potential_assists", "potentialAssistsPer100"),
    "oreb": ("rebound_chances", "reboundChancesPer100"),
    "dreb": ("rebound_chances", "reboundChancesPer100"),
    "stl": ("opponent_live_ball_turnovers",
            "opponentLiveBallTurnoversPer100",
            "opp_live_ball_turnovers_committed_per100"),
    "blk": ("opponent_near_rim_fga", "opponentNearRimFgaPer100",
            "opp_near_rim_fga_per100"),
}

CANONICAL_TO_STATS = {}
for _stat, _contract in DENOMINATOR_CONTRACTS.items():
    _key = _contract.get("canonicalDenominatorKey")
    if _key:
        CANONICAL_TO_STATS.setdefault(_key, []).append(_stat)
for _key in CANONICAL_TO_STATS:
    CANONICAL_TO_STATS[_key] = tuple(sorted(CANONICAL_TO_STATS[_key]))


def contract_for(stat):
    contract = DENOMINATOR_CONTRACTS.get(str(stat))
    return copy.deepcopy(contract) if contract else None


def denominator_contracts_summary():
    summary = {}
    for stat, contract in DENOMINATOR_CONTRACTS.items():
        summary[stat] = {
            "supported": bool(contract.get("supported")),
            "denominatorContractVersion": CONTRACT_VERSION,
            "definitionVersion": DENOMINATOR_DEFINITION_VERSION,
            "canonicalDenominatorKey": contract.get(
                "canonicalDenominatorKey"),
            "sourceNativeField": contract.get("sourceNativeField"),
            "scope": contract.get("scope"),
            "unit": contract.get("unit"),
            "unitSemantics": contract.get("unitSemantics"),
            "providerDefinition": contract.get("providerDefinition"),
            "eventSubsetOfOpportunity": contract.get(
                "eventSubsetOfOpportunity"),
            "eventSubsetRule": contract.get("eventSubsetRule"),
            "allowedRootKeys": list(contract.get("allowedRootKeys") or ()),
            "allowedShorthandKeys": list(
                contract.get("allowedShorthandKeys") or ()),
            "sharedDenominatorWith": list(
                contract.get("sharedDenominatorWith") or ()),
            "sharedDefinition": contract.get("sharedDefinition"),
            "conversion": contract.get("conversion"),
            "separatePredictorFields": list(
                contract.get("separatePredictorFields") or ()),
            "per100Policy": contract.get("per100Policy"),
        }
    return summary


# ---------------------------------------------------------------------------
# Canonical helpers
# ---------------------------------------------------------------------------
def _canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def canonical_sha256(value):
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _canonical_number(value):
    if isinstance(value, (bool, str, bytes)) or value is None:
        raise ValueError("value is not a JSON number")
    if isinstance(value, int):
        return int(value)
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("value is nonfinite")
    if abs(number - round(number)) <= 1e-9:
        return int(round(number))
    return float(number)


def _numeric_value_or_reason(raw):
    if isinstance(raw, (bool, str, bytes)) or raw is None:
        return None, "opportunity_denominator_invalid_type"
    try:
        number = float(raw)
    except (TypeError, ValueError):
        return None, "opportunity_denominator_invalid_type"
    if not math.isfinite(number):
        return None, "opportunity_denominator_nonfinite"
    return _canonical_number(raw), None


def _parse_timestamp(value, *, label="timestamp"):
    if value in (None, "") or (isinstance(value, str)
                               and not value.strip()):
        raise ValueError(f"{label} is required")
    try:
        return replay.parse_timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} is invalid: {value!r}") from error


def _timestamp_is_date_only(value):
    return replay._is_date_only_cutoff(value)


def _allowed_availability(cutoff):
    if cutoff in (None, ""):
        return None, None
    resolved = replay.resolve_cutoff(cutoff, label="opportunity cutoff")
    return resolved["latestAllowedInputAvailability"], resolved["value"]


def _normalize_unit_text(value):
    if not isinstance(value, str):
        return None
    text = value.strip().casefold().replace("-", "_")
    text = re.sub(r"\s+", "_", text)
    return text


def _is_rate_unit(value):
    if not isinstance(value, str):
        return False
    lowered = value.strip().casefold().replace("-", "_").replace(" ", "_")
    compact = lowered.replace("_", "")
    if "per100" in compact or "per_100" in lowered or "per100" in lowered:
        return True
    if "poss" in lowered and "per" in lowered:
        return True
    if lowered in {"rate", "percent", "ratio"}:
        return True
    return any(token in lowered for token in ("per100", "per_100", "perposs",
                                               "rate_per", "per_rate"))


def _source_tokens(value):
    if not isinstance(value, str):
        return set()
    return {token for token in re.split(r"[^a-z0-9]+", value.casefold())
            if token}


def _is_sha256_hex(value):
    return (isinstance(value, str) and len(value) == 64 and
            all(ch in "0123456789abcdef" for ch in value.casefold()))


def _reject(reason, **extra):
    result = {
        "eligible": False,
        "reason": reason,
        "exposure": None,
        "informativeZero": False,
        "authoritativeSourceVerified": False,
        "opportunityAuthority": False,
    }
    result.update(extra)
    return result


def _normalize_identity(identity, fallback=None):
    identity = dict(identity or {})
    source = fallback if isinstance(fallback, Mapping) else {}
    if not identity:
        for out_key, id_key in (
                ("gameId", "gameId"), ("playerId", "playerId"),
                ("targetDate", "targetDate"), ("teamId", "teamId"),
                ("opponentTeamId", "opponentTeamId")):
            value = source.get(out_key)
            if value in (None, "") and out_key == "teamId":
                value = source.get("team")
            if value in (None, "") and out_key == "opponentTeamId":
                value = source.get("opponent")
            if value not in (None, ""):
                identity[id_key] = str(value)
        if "targetDate" in identity:
            identity["targetDate"] = str(identity["targetDate"])[:10]
    return identity


def _identity_from_outcome(outcome):
    if not isinstance(outcome, Mapping):
        return {}
    identity = {}
    for out_key, id_key in (
            ("gameId", "gameId"), ("playerId", "playerId"),
            ("targetDate", "targetDate"), ("teamId", "teamId"),
            ("opponentTeamId", "opponentTeamId")):
        value = outcome.get(out_key)
        if value in (None, "") and out_key == "teamId":
            value = outcome.get("team")
        if value in (None, "") and out_key == "opponentTeamId":
            value = outcome.get("opponent")
        if value not in (None, ""):
            identity[id_key] = str(value)
    if "targetDate" in identity:
        identity["targetDate"] = identity["targetDate"][:10]
    return identity


def record_identity(record):
    if not isinstance(record, Mapping):
        return {}
    identity = {}
    for key in ("gameId", "playerId", "targetDate", "teamId",
                "opponentTeamId"):
        value = record.get(key)
        if value not in (None, ""):
            identity[key] = str(value)[:10] if key == "targetDate" else str(value)
    return identity


def normalize_units(record, stat=None, contract=None):
    """Return normalized unit declaration for a record/stat."""
    if not isinstance(record, Mapping):
        return None
    if stat and isinstance(record.get("statUnits"), Mapping):
        mapping = record["statUnits"]
        key_candidates = [stat]
        if contract and contract.get("canonicalDenominatorKey"):
            key_candidates.append(contract["canonicalDenominatorKey"])
        for key in key_candidates:
            if key in mapping:
                return mapping[key]
    if isinstance(record.get("units"), Mapping):
        mapping = record["units"]
        key_candidates = [stat] if stat else []
        if contract and contract.get("canonicalDenominatorKey"):
            key_candidates.insert(0, contract["canonicalDenominatorKey"])
        for key in key_candidates:
            if key in mapping:
                return mapping[key]
    return record.get("units")


def _units_for_content(record):
    units = record.get("units")
    stat_units = record.get("statUnits")
    if isinstance(units, str) and not stat_units:
        return _normalize_unit_text(units)
    if isinstance(units, Mapping) or isinstance(stat_units, Mapping):
        def clean(mapping):
            if not isinstance(mapping, Mapping):
                return None
            return {str(key): _normalize_unit_text(value)
                    for key, value in sorted(mapping.items())}
        return {"units": clean(units), "statUnits": clean(stat_units)}
    return _normalize_unit_text(units)


def _has_verified_possession_context(record):
    if not isinstance(record, Mapping):
        return False
    for key in ("verifiedPossessions", "possessionExposure",
                "verifiedPossessionExposure"):
        value = record.get(key)
        if isinstance(value, bool):
            if value:
                return True
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            if math.isfinite(float(value)) and float(value) > 0:
                return True
    context = record.get("possessionContext")
    if isinstance(context, Mapping):
        if context.get("verified") is True:
            return True
        exposure = context.get("possessions")
        if isinstance(exposure, (int, float)) and not isinstance(exposure, bool):
            if math.isfinite(float(exposure)) and float(exposure) > 0:
                return True
    return False


def canonical_content_payload(record, *, canonical_values=None,
                              observed_at_iso=None):
    """Canonical consumed-record payload covered by ``contentSha256``."""
    if not isinstance(record, Mapping):
        raise ValueError("opportunity record must be a mapping")
    observed_raw = record.get("observedAt")
    if observed_at_iso is None:
        if observed_raw in (None, ""):
            raise ValueError("observedAt is required")
        observed_at_iso = _parse_timestamp(
            observed_raw, label="opportunity observedAt").isoformat()
    values = canonical_values
    if values is None:
        raw_values = record.get("values")
        if not isinstance(raw_values, Mapping):
            raw_values = {}
        values = {}
        for key, value in raw_values.items():
            key = str(key)
            canonical_key = key
            stat_match = None
            for stat in DENOMINATOR_CONTRACTS:
                contract = DENOMINATOR_CONTRACTS[stat]
                if contract.get("canonicalDenominatorKey") == key:
                    stat_match = stat
                    break
                if key == stat:
                    stat_match = stat
                    if stat in _all_contract_key_aliases():
                        # Shorthand is canonicalized via stat definition.
                        canonical_key = DENOMINATOR_CONTRACTS[stat].get(
                            "canonicalDenominatorKey") or key
                    break
            del stat_match
            values[canonical_key] = _canonical_number(value)
    else:
        values = {str(key): _canonical_number(value)
                  for key, value in values.items()}
    identity = record_identity(record)
    return {
        "contractVersion": record.get("contractVersion"),
        "denominatorContractVersion": record.get(
            "denominatorContractVersion", CONTRACT_VERSION),
        "sourceId": record.get("sourceId"),
        "sourceRevisionId": record.get("sourceRevisionId"),
        "sourceRecordSha256": record.get("sourceRecordSha256"),
        "observedAt": observed_at_iso,
        "identity": {
            key: identity.get(key)
            for key in ("gameId", "playerId", "targetDate", "teamId",
                        "opponentTeamId")
        },
        "units": _units_for_content(record),
        "values": {key: values[key] for key in sorted(values)},
    }


def compute_content_sha256(record, *, canonical_values=None,
                           observed_at_iso=None):
    return canonical_sha256(canonical_content_payload(
        record, canonical_values=canonical_values,
        observed_at_iso=observed_at_iso))


def build_opportunity_record(
        values, *, source_id, source_revision_id, observed_at, game_id,
        player_id, target_date, team_id=None, opponent_team_id=None,
        units="game_count", source_fields=None, evidence_kind="real",
        synthetic_only=False, not_real_evidence=False, fixture_only=False,
        diagnostic_only=False, contract_fixture_only=False,
        source_record_sha256=None, key_semantics=None,
        stat_definitions=None, verified_possession_context=None,
        extra=None):
    """Build a canonical opportunity evidence record with computed digest.

    ``values`` uses canonical denominator keys (``potentialAssists``,
    ``reboundChances``, ``opponentLiveBallTurnovers``,
    ``opponentNearRimFga``).  Per-stat shorthand keys (``ast``, ``oreb``,
    ``dreb``, ``stl``, ``blk``) are accepted only with explicit
    ``key_semantics="per_stat_canonical_denominator"`` and matching
    ``stat_definitions``.
    """
    if not isinstance(values, Mapping) or not values:
        raise ValueError("opportunity record requires nonempty values")
    if key_semantics == "per_stat_canonical_denominator":
        if not isinstance(stat_definitions, Mapping):
            raise ValueError("per-stat shorthand requires statDefinitions")
        normalized_defs = {}
        for stat, canonical_key in stat_definitions.items():
            contract = DENOMINATOR_CONTRACTS.get(str(stat))
            if not contract or not contract.get("supported"):
                raise ValueError(f"unsupported stat definition {stat!r}")
            if canonical_key != contract.get("canonicalDenominatorKey"):
                raise ValueError(
                    f"statDefinitions[{stat!r}] must equal canonical "
                    "denominator key")
            normalized_defs[str(stat)] = str(canonical_key)
    else:
        normalized_defs = None
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("source_id is required")
    if not isinstance(source_revision_id, str) or not source_revision_id.strip():
        raise ValueError("source_revision_id is required")
    observed_iso = _parse_timestamp(
        observed_at, label="observed_at").isoformat()
    if _timestamp_is_date_only(observed_at):
        raise ValueError("observed_at must be a full timestamp")
    if not game_id or not player_id or not target_date:
        raise ValueError("game_id, player_id and target_date are required")
    target_day = replay._date(target_date).isoformat()
    record = {
        "contractVersion": RECORD_CONTRACT_VERSION,
        "denominatorContractVersion": CONTRACT_VERSION,
        "definitionVersion": DENOMINATOR_DEFINITION_VERSION,
        "evidenceKind": evidence_kind,
        "syntheticOnly": bool(synthetic_only),
        "notRealEvidence": bool(not_real_evidence),
        "fixtureOnly": bool(fixture_only),
        "diagnosticOnly": bool(diagnostic_only),
        "contractFixtureOnly": bool(contract_fixture_only),
        "sourceId": source_id.strip(),
        "sourceRevisionId": source_revision_id.strip(),
        "observedAt": observed_iso,
        "gameId": str(game_id),
        "playerId": str(player_id),
        "targetDate": target_day,
        "units": units,
        "values": {str(key): value for key, value in values.items()},
    }
    if team_id not in (None, ""):
        record["teamId"] = str(team_id)
    if opponent_team_id not in (None, ""):
        record["opponentTeamId"] = str(opponent_team_id)
    if source_fields is not None:
        record["sourceFields"] = {
            str(key): str(value) for key, value in source_fields.items()}
    if key_semantics is not None:
        record["keySemantics"] = key_semantics
    if normalized_defs is not None:
        record["statDefinitions"] = normalized_defs
    if verified_possession_context is not None:
        if isinstance(verified_possession_context, Mapping):
            record["possessionContext"] = dict(verified_possession_context)
        else:
            record["verifiedPossessions"] = verified_possession_context
    if extra:
        record.update(copy.deepcopy(extra))
    canonical_values = {
        contract["canonicalDenominatorKey"]: value
        for stat, contract in DENOMINATOR_CONTRACTS.items()
        if contract.get("supported")
        and contract["canonicalDenominatorKey"] in record["values"]
        for value in [record["values"][contract["canonicalDenominatorKey"]]]
    }
    if normalized_defs is not None:
        for stat, canonical_key in normalized_defs.items():
            if stat in record["values"]:
                canonical_values.setdefault(
                    canonical_key, record["values"][stat])
    if source_record_sha256 is None:
        source_record_sha256 = canonical_sha256({
            "sourceId": record["sourceId"],
            "sourceRevisionId": record["sourceRevisionId"],
            "gameId": record["gameId"],
            "playerId": record["playerId"],
            "targetDate": record["targetDate"],
            "teamId": record.get("teamId"),
            "opponentTeamId": record.get("opponentTeamId"),
            "values": {key: _canonical_number(value)
                       for key, value in canonical_values.items()},
        })
    if not _is_sha256_hex(source_record_sha256):
        raise ValueError("source_record_sha256 must be a 64-char hex digest")
    record["sourceRecordSha256"] = source_record_sha256.lower()
    record["contentSha256"] = compute_content_sha256(
        record, canonical_values=canonical_values,
        observed_at_iso=observed_iso)
    return record


def _all_contract_key_aliases():
    aliases = set()
    for stat, contract in DENOMINATOR_CONTRACTS.items():
        if not contract.get("supported"):
            continue
        key = contract.get("canonicalDenominatorKey")
        if key:
            aliases.add(key)
        for wins in contract.get("allowedShorthandKeys") or ():
            aliases.add(wins)
        for legacy in LEGACY_DENOMINATOR_ALIASES.get(stat, ()):
            aliases.add(legacy)
    return aliases


# ---------------------------------------------------------------------------
# Evidence classification / availability / realized events
# ---------------------------------------------------------------------------
def classify_record_evidence(record):
    """Classify a supplied opportunity record as real claim vs fixture mark."""
    if not isinstance(record, Mapping):
        return {"evidenceKind": "unspecified", "fixtureMarked": False,
                "realClaim": False, "conflict": False, "markers": []}
    markers = []
    fixture_positive = False
    real_claim = False
    for key in ("syntheticOnly", "notRealEvidence", "notRealEvidenceOnly",
                "nonRealEvidence", "fixtureOnly", "fixtureMarked",
                "contractFixtureOnly", "diagnosticOnly", "mockOnly",
                "isFixture", "structuralFixtureOnly", "fixtureStub"):
        if record.get(key) is True:
            markers.append(key)
            fixture_positive = True
        elif record.get(key) is False and key == "realEvidence":
            markers.append("realEvidence=false")
            fixture_positive = True
    declared = record.get("evidenceKind")
    normalized_declared = None
    if isinstance(declared, str) and declared.strip():
        normalized_declared = declared.strip().casefold()
        if ("synthetic" in normalized_declared or
                "fixture" in normalized_declared or
                "diagnostic" in normalized_declared or
                "mock" in normalized_declared or "stub" in normalized_declared):
            markers.append(f"evidenceKind={declared}")
            fixture_positive = True
        elif normalized_declared in ("real", "observed_real", "genuine_real",
                                     "verified_real"):
            real_claim = True
            markers.append(f"evidenceKind={declared}")
        elif normalized_declared in ("unspecified", "unknown"):
            pass
        else:
            # Any non-real explicit label is a fixture/diagnostic marker.
            markers.append(f"evidenceKind={declared}")
            fixture_positive = True
    if record.get("realEvidence") is True:
        real_claim = True
    for field in ("sourceId", "sourceRevisionId"):
        value = record.get(field)
        tokens = _source_tokens(value)
        if tokens & _FIXTURE_SOURCE_TOKENS:
            fixture_positive = True
            markers.append(f"{field}FixtureToken")
    if fixture_positive and real_claim:
        evidence_kind = "conflicting_fixture_real_claim"
        conflict = True
    elif fixture_positive:
        if normalized_declared and "contract" in normalized_declared:
            evidence_kind = "contract_fixture"
        elif normalized_declared and "diagnostic" in normalized_declared:
            evidence_kind = "diagnostic_fixture"
        else:
            evidence_kind = "synthetic_fixture"
        conflict = False
    elif real_claim:
        evidence_kind = "real"
        conflict = False
    else:
        evidence_kind = "unverified_real_claim"
        conflict = False
    return {
        "evidenceKind": evidence_kind,
        "fixtureMarked": bool(fixture_positive),
        "realClaim": bool(real_claim),
        "conflict": bool(conflict),
        "markers": sorted(set(markers)),
    }


def _realized_event_count(outcome, stat):
    if not isinstance(outcome, Mapping):
        return None
    box = outcome.get("boxScore")
    raw = None
    if isinstance(box, Mapping) and stat in box:
        raw = box.get(stat)
    elif stat in outcome:
        raw = outcome.get(stat)
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value < 0 or abs(value - round(value)) > 1e-6:
        return None
    return int(round(value))


def _extract_claim_record_and_values(claim, stat, contract):
    """Locate structured record, typed container and raw values in a claim."""
    if not isinstance(claim, Mapping):
        return None, {}, None, None
    records = []
    record_fields = ("opportunityEvidence", "opportunityProvenance")
    for field in record_fields:
        value = claim.get(field)
        if value is not None:
            if not isinstance(value, Mapping):
                return None, {}, f"opportunity_{field}_must_be_mapping", field
            if value:
                records.append((field, value))
    exposure = claim.get("opportunityExposure")
    exposure_container = None
    if exposure is not None:
        if not isinstance(exposure, Mapping):
            return None, {}, "opportunity_exposure_must_be_mapping", \
                "opportunityExposure"
        if exposure and any(key in exposure for key in (
                "contractVersion", "sourceId", "sourceRevisionId",
                "sourceRecordSha256")):
            records.append(("opportunityExposure", exposure))
        elif exposure:
            exposure_container = exposure
    if len(records) > 1:
        fingerprints = set()
        for _field, record in records:
            fingerprints.add(_canonical_json({
                "contractVersion": record.get("contractVersion"),
                "sourceId": record.get("sourceId"),
                "sourceRevisionId": record.get("sourceRevisionId"),
                "sourceRecordSha256": record.get("sourceRecordSha256"),
                "observedAt": record.get("observedAt"),
                "units": _units_for_content(record),
                "values": record.get("values"),
                "identity": record_identity(record),
            }))
        if len(fingerprints) > 1:
            return None, {}, "opportunity_source_revision_conflict", \
                "opportunityEvidence"
    record = records[0][1] if records else None
    values = {}
    location = None
    if record is not None and isinstance(record.get("values"), Mapping):
        values.update(record["values"])
        location = "record.values"
    elif record is not None and record.get("values") is not None:
        return None, {}, "opportunity_values_must_be_mapping", \
            "record.values"
    elif record is not None:
        # A clearly typed opportunity container may place canonical keys (or
        # unit/source-proof-compliant shorthand) directly on the record rather
        # than nesting them under ``values``.
        direct_keys = _all_contract_key_aliases()
        direct_values = {
            key: value for key, value in record.items()
            if str(key) in direct_keys}
        if direct_values:
            values.update(direct_values)
            location = "record.direct_values"
    if exposure_container is not None:
        if values:
            for key, value in exposure_container.items():
                if key in values:
                    try:
                        if _canonical_number(values[key]) != \
                                _canonical_number(value):
                            return None, {}, \
                                "opportunity_conflicting_denominator_fields", \
                                "opportunityExposure"
                    except ValueError:
                        return None, {}, \
                            "opportunity_conflicting_denominator_fields", \
                            "opportunityExposure"
                else:
                    values[key] = value
        else:
            values.update(exposure_container)
            location = "opportunityExposure"
    if not values:
        # Root canonical keys only (never stat fields or aliases).
        root_values = {}
        for key in contract.get("allowedRootKeys") or ():
            if key in claim and claim[key] is not None:
                root_values[key] = claim[key]
        if root_values:
            values.update(root_values)
            location = "outcome.root_canonical_key"
    return record, values, location, (records[0][0] if records else None)


def has_opportunity_evidence(claim):
    if not isinstance(claim, Mapping):
        return False
    if claim.get("opportunityVerified") not in (None, False):
        return True
    for field in ("opportunityEvidence", "opportunityProvenance",
                  "opportunityExposure", "opportunities",
                  "opportunityExposures", "verifiedOpportunityExposure"):
        value = claim.get(field)
        if isinstance(value, Mapping) and any(
                item is not None for item in value.values()):
            return True
    for contract in DENOMINATOR_CONTRACTS.values():
        if not contract.get("supported"):
            continue
        for key in contract.get("allowedRootKeys") or ():
            if claim.get(key) is not None:
                return True
        for key in contract.get("allowedShorthandKeys") or ():
            if claim.get(key) is not None:
                return True
    for stat in DENOMINATOR_CONTRACTS:
        for alias in LEGACY_DENOMINATOR_ALIASES.get(stat, ()):
            if claim.get(alias) is not None:
                return True
        if claim.get(stat) is not None:
            return True
    for key in ("opportunityAvailableFrom", "opportunityAvailableAt",
                "opportunityExposureAvailableAt", "opportunityKnownFrom"):
        if claim.get(key) not in (None, ""):
            return True
    return False


# ---------------------------------------------------------------------------
# Structural validation / extraction
# ---------------------------------------------------------------------------
def inspect_opportunity_evidence(
        outcome, stat, *, cutoff=None, strict_availability=True,
        expected_identity=None, realized_event_count=None,
        source_verifier=None, allow_fixture=True,
        require_independent_source=False):
    """Validate one claim for one stat and return a detailed evidence result.

    Structural validation never falls back to the realized target-stat field,
    legacy aliases or per-100 rate fields.  Real claims require an
    independently verified source binding when ``require_independent_source``
    is true (fixture-marked records can never claim real authority).
    """
    contract = DENOMINATOR_CONTRACTS.get(str(stat))
    if not contract or not contract.get("supported"):
        reason = ("no_verified_opportunity_denominator_defined"
                  if str(stat) in DENOMINATOR_CONTRACTS
                  else "unsupported_count_stat")
        return _reject(reason, stat=str(stat))
    if not isinstance(outcome, Mapping):
        return _reject("opportunity_denominator_source_record_missing",
                       stat=stat)
    verified = outcome.get("opportunityVerified")
    if isinstance(verified, Mapping):
        if stat in verified and verified.get(stat) is not True:
            return _reject(
                "verified_opportunity_not_marked_true_for_stat", stat=stat)
    elif verified is not None and verified is not True:
        return _reject("verified_opportunity_not_marked_true", stat=stat)

    record, raw_values, location, _field = _extract_claim_record_and_values(
        outcome, stat, contract)
    if isinstance(location, str) and location.startswith("opportunity_"):
        return _reject(location, stat=stat)
    if record is None:
        # Explicitly reject legacy untyped containers and non-strict fields.
        for legacy in ("opportunities", "opportunityExposures",
                       "verifiedOpportunityExposure"):
            if isinstance(outcome.get(legacy), Mapping) and outcome[legacy]:
                return _reject("opportunity_legacy_container_rejected",
                               stat=stat, container=legacy)
        exposure_container = outcome.get("opportunityExposure")
        if isinstance(exposure_container, Mapping) and exposure_container:
            if stat in exposure_container:
                return _reject(
                    "opportunity_ambiguous_stat_shorthand_alias", stat=stat,
                    field=stat,
                    detail="per-stat shorthand in an untyped exposure "
                           "container lacks source proof/units")
            for alias in LEGACY_DENOMINATOR_ALIASES.get(stat, ()):
                if alias in exposure_container:
                    if _is_rate_unit(alias):
                        return _reject(
                            "opportunity_denominator_per100_rate_not_game_count",
                            stat=stat, field=alias)
                    return _reject(
                        "opportunity_noncanonical_denominator_alias",
                        stat=stat, field=alias)
        # Report noncanonical alias/rate attempts precisely.
        for stat_name, aliases in LEGACY_DENOMINATOR_ALIASES.items():
            if stat_name != stat:
                continue
            for alias in aliases:
                if outcome.get(alias) is None:
                    continue
                if _is_rate_unit(alias):
                    return _reject(
                        "opportunity_denominator_per100_rate_not_game_count",
                        stat=stat, field=alias)
                return _reject("opportunity_noncanonical_denominator_alias",
                               stat=stat, field=alias)
        if outcome.get(stat) is not None:
            return _reject("opportunity_denominator_source_record_missing",
                           stat=stat, statFieldIgnored=True,
                           detail="actual realized target-stat field is never "
                                  "an opportunity denominator")
        return _reject("opportunity_denominator_source_record_missing",
                       stat=stat)
    if not isinstance(record, Mapping):
        return _reject("opportunity_denominator_source_record_missing",
                       stat=stat)
    if record.get("contractVersion") != RECORD_CONTRACT_VERSION:
        return _reject(
            "opportunity_contract_version_unsupported", stat=stat,
            found=record.get("contractVersion"))
    classification = classify_record_evidence(record)
    if classification["conflict"]:
        return _reject("opportunity_fixture_real_claim_conflict", stat=stat,
                       evidenceKind=classification["evidenceKind"],
                       markers=classification["markers"])
    evidence_kind = classification["evidenceKind"]

    # Source identity: never trust opportunityVerified/claimed booleans.
    source_id = record.get("sourceId")
    if not isinstance(source_id, str) or not source_id.strip() or \
            source_id.strip().casefold() in _PLACEHOLDER_SOURCE_IDS:
        return _reject("opportunity_missing_source_id", stat=stat)
    source_revision_id = record.get("sourceRevisionId")
    if not isinstance(source_revision_id, str) or \
            not source_revision_id.strip():
        return _reject("opportunity_missing_source_revision_id", stat=stat)
    source_record_sha = record.get("sourceRecordSha256")
    if source_record_sha in (None, ""):
        return _reject("opportunity_missing_source_record_sha256", stat=stat)
    if not _is_sha256_hex(source_record_sha):
        return _reject("opportunity_invalid_source_record_sha256", stat=stat)

    # Observed availability timestamp.
    observed_raw = record.get("observedAt")
    if observed_raw in (None, ""):
        return _reject("verified_opportunity_missing_availability_timestamp",
                       stat=stat)
    if _timestamp_is_date_only(observed_raw):
        return _reject(
            "verified_opportunity_date_only_availability_non_authoritative",
            stat=stat)
    try:
        observed_dt = _parse_timestamp(
            observed_raw, label="opportunity observedAt")
    except ValueError:
        return _reject(
            "verified_opportunity_invalid_availability_timestamp", stat=stat)

    # Outer legacy availability fields: validated conservatively.
    effective_availability = observed_dt
    for key in ("opportunityAvailableFrom", "opportunityAvailableAt",
                "opportunityExposureAvailableAt", "opportunityKnownFrom"):
        raw = outcome.get(key)
        if raw in (None, ""):
            continue
        if _timestamp_is_date_only(raw):
            return _reject(
                "verified_opportunity_date_only_availability_non_authoritative",
                stat=stat, field=key)
        try:
            outer_dt = _parse_timestamp(raw, label=f"opportunity {key}")
        except ValueError:
            return _reject(
                "verified_opportunity_invalid_availability_timestamp",
                stat=stat, field=key)
        if outer_dt < observed_dt:
            return _reject("opportunity_availability_conflict", stat=stat,
                           field=key,
                           detail="claimed availability precedes source "
                                  "observedAt")
        if outer_dt > effective_availability:
            effective_availability = outer_dt
    prov_container = outcome.get("opportunityProvenance")
    if isinstance(prov_container, Mapping):
        for key in ("availableAt", "availableFrom", "knownFrom"):
            raw = prov_container.get(key)
            if raw not in (None, ""):
                if _timestamp_is_date_only(raw):
                    return _reject(
                        "verified_opportunity_date_only_availability_non_authoritative",
                        stat=stat, field=f"opportunityProvenance.{key}")
                try:
                    prov_dt = _parse_timestamp(
                        raw, label=f"opportunity provenance {key}")
                except ValueError:
                    return _reject(
                        "verified_opportunity_invalid_availability_timestamp",
                        stat=stat, field=f"opportunityProvenance.{key}")
                if prov_dt < observed_dt:
                    return _reject("opportunity_availability_conflict",
                                   stat=stat, field=f"opportunityProvenance.{key}")
                if prov_dt > effective_availability:
                    effective_availability = prov_dt

    # Identity binding to canonical outcome game/player/team/date.
    canonical_identity = _normalize_identity(
        expected_identity, fallback=_identity_from_outcome(outcome))
    record_id = record_identity(record)
    required_identity_fields = ["gameId", "playerId", "targetDate"]
    if contract.get("teamGame"):
        required_identity_fields.append("opponentTeamId")
    else:
        required_identity_fields.append("teamId")
    for field in required_identity_fields:
        if record_id.get(field) in (None, ""):
            return _reject("opportunity_missing_identity", stat=stat,
                           field=field)
    for field in ("gameId", "playerId", "targetDate"):
        if canonical_identity.get(field) is not None and \
                str(record_id.get(field)) != str(canonical_identity[field]):
            return _reject("opportunity_identity_mismatch", stat=stat,
                           field=field, expected=canonical_identity[field],
                           found=record_id.get(field))
    if contract.get("teamGame"):
        if canonical_identity.get("opponentTeamId") is not None and \
                str(record_id.get("opponentTeamId")) != \
                str(canonical_identity["opponentTeamId"]):
            return _reject("opportunity_identity_mismatch", stat=stat,
                           field="opponentTeamId",
                           expected=canonical_identity["opponentTeamId"],
                           found=record_id.get("opponentTeamId"))
        if canonical_identity.get("teamId") is not None and \
                record_id.get("teamId") not in (None, "") and \
                str(record_id.get("teamId")) != str(canonical_identity["teamId"]):
            return _reject("opportunity_identity_mismatch", stat=stat,
                           field="teamId", expected=canonical_identity["teamId"],
                           found=record_id.get("teamId"))
    else:
        if canonical_identity.get("teamId") is not None and \
                str(record_id.get("teamId")) != \
                str(canonical_identity["teamId"]):
            return _reject("opportunity_identity_mismatch", stat=stat,
                           field="teamId", expected=canonical_identity["teamId"],
                           found=record_id.get("teamId"))

    # Unit validation: only explicit game-count units; per-100 rates are
    # rejected (predictor/per-minute fallback retained).
    unit_raw = normalize_units(record, stat=stat, contract=contract)
    if unit_raw in (None, ""):
        return _reject("opportunity_missing_units", stat=stat)
    if _is_rate_unit(unit_raw):
        if _has_verified_possession_context(record):
            return _reject(
                "opportunity_denominator_per100_verified_possessions_conversion_unsupported",
                stat=stat, unit=unit_raw)
        return _reject(
            "opportunity_denominator_per100_rate_not_game_count",
            stat=stat, unit=unit_raw)
    normalized_unit = _normalize_unit_text(unit_raw)
    if normalized_unit not in GAME_COUNT_UNITS:
        return _reject("opportunity_denominator_unit_not_game_count",
                       stat=stat, unit=unit_raw)
    ledger_unit = "game_count"

    # Validate all keys in raw_values, rejecting aliases/rate fields.
    canonical_key = contract["canonicalDenominatorKey"]
    canonical_values = {}
    consumed_fields = {}
    shorthand_allowed = (
        record.get("keySemantics") == "per_stat_canonical_denominator" and
        isinstance(record.get("statDefinitions"), Mapping) and
        record.get("statDefinitions", {}).get(stat) == canonical_key)
    for raw_key, raw_value in raw_values.items():
        key = str(raw_key)
        if key == canonical_key:
            parsed_value, value_reason = _numeric_value_or_reason(raw_value)
            if value_reason:
                return _reject(value_reason, stat=stat, field=key)
            if canonical_key in canonical_values and \
                    canonical_values[canonical_key] != parsed_value:
                return _reject("opportunity_conflicting_denominator_fields",
                               stat=stat, field=key)
            canonical_values[canonical_key] = parsed_value
            consumed_fields[canonical_key] = key
            continue
        matched_stat = None
        for other_stat, other_contract in DENOMINATOR_CONTRACTS.items():
            if not other_contract.get("supported"):
                continue
            if key == other_contract.get("canonicalDenominatorKey"):
                matched_stat = other_stat
                break
        if matched_stat is not None:
            parsed_value, value_reason = _numeric_value_or_reason(raw_value)
            if value_reason:
                return _reject(value_reason, stat=stat, field=key)
            canonical_values[key] = parsed_value
            consumed_fields[key] = key
            continue
        if _is_rate_unit(key):
            if _has_verified_possession_context(record):
                return _reject(
                    "opportunity_denominator_per100_verified_possessions_conversion_unsupported",
                    stat=stat, field=key)
            return _reject(
                "opportunity_denominator_per100_rate_not_game_count",
                stat=stat, field=key)
        if key in LEGACY_DENOMINATOR_ALIASES.get(stat, ()):
            alias_value, alias_reason = _numeric_value_or_reason(raw_value)
            if not alias_reason and canonical_key in canonical_values and \
                    canonical_values[canonical_key] != alias_value:
                return _reject("opportunity_conflicting_denominator_fields",
                               stat=stat, field=key)
            return _reject("opportunity_noncanonical_denominator_alias",
                           stat=stat, field=key)
        # Per-stat shorthand alias inside the typed record.
        if key in DENOMINATOR_CONTRACTS and \
                DENOMINATOR_CONTRACTS[key].get("supported"):
            if key != stat:
                return _reject("opportunity_ambiguous_stat_shorthand_alias",
                               stat=stat, field=key)
            if not shorthand_allowed:
                return _reject("opportunity_ambiguous_stat_shorthand_alias",
                               stat=stat, field=key,
                               detail="per-stat shorthand requires typed "
                                      "keySemantics and statDefinitions")
            shorthand_value, shorthand_reason = _numeric_value_or_reason(
                raw_value)
            if shorthand_reason:
                return _reject(shorthand_reason, stat=stat, field=key)
            if canonical_key in canonical_values and \
                    canonical_values[canonical_key] != shorthand_value:
                return _reject("opportunity_conflicting_denominator_fields",
                               stat=stat, field=key)
            canonical_values[canonical_key] = shorthand_value
            consumed_fields[canonical_key] = key
            continue
        if key in _all_contract_key_aliases():
            return _reject("opportunity_noncanonical_denominator_alias",
                           stat=stat, field=key)
        return _reject("opportunity_unknown_denominator_field", stat=stat,
                       field=key)

    # Root canonical key as value source (must match typed record values).
    for root_key in contract.get("allowedRootKeys") or ():
        if root_key in outcome and outcome.get(root_key) is not None:
            root_value, root_reason = _numeric_value_or_reason(
                outcome[root_key])
            if root_reason:
                return _reject(root_reason, stat=stat, field=root_key)
            if root_key in canonical_values and \
                    canonical_values[root_key] != root_value:
                return _reject("opportunity_conflicting_denominator_fields",
                               stat=stat, field=root_key)
            canonical_values[root_key] = root_value
            consumed_fields.setdefault(root_key, root_key)

    # Noncanonical root alias / Per100 fields are never accepted even when a
    # canonical record value exists; conflicting canonical/alias values are
    # reported as a denominator-field conflict.
    for alias in LEGACY_DENOMINATOR_ALIASES.get(stat, ()):
        if outcome.get(alias) is None:
            continue
        if _is_rate_unit(alias):
            return _reject(
                "opportunity_denominator_per100_rate_not_game_count",
                stat=stat, field=alias)
        alias_value, alias_reason = _numeric_value_or_reason(outcome[alias])
        if not alias_reason and canonical_key in canonical_values and \
                canonical_values[canonical_key] != alias_value:
            return _reject("opportunity_conflicting_denominator_fields",
                           stat=stat, field=alias)
        return _reject("opportunity_noncanonical_denominator_alias",
                       stat=stat, field=alias)
    if canonical_key not in canonical_values:
        return _reject("opportunity_denominator_field_missing", stat=stat,
                       canonicalDenominatorKey=canonical_key)

    # Source field declaration must match the source-native field.
    source_fields = record.get("sourceFields")
    if isinstance(source_fields, Mapping):
        declared_source_field = source_fields.get(stat)
        if declared_source_field is None:
            declared_source_field = source_fields.get(canonical_key)
        if declared_source_field is not None and \
                str(declared_source_field) != contract["sourceNativeField"]:
            return _reject("opportunity_source_field_mismatch", stat=stat,
                           field=declared_source_field)

    # Content digest binds exact consumed values/units/identity/revision.
    content_sha = record.get("contentSha256")
    if content_sha in (None, ""):
        return _reject("opportunity_denominator_content_digest_missing",
                       stat=stat)
    try:
        computed_content_sha = compute_content_sha256(
            record, canonical_values=canonical_values,
            observed_at_iso=observed_dt.isoformat())
    except (ValueError, TypeError):
        return _reject("opportunity_denominator_content_digest_missing",
                       stat=stat)
    if not isinstance(content_sha, str) or \
            content_sha.casefold() != computed_content_sha:
        return _reject("opportunity_denominator_content_digest_mismatch",
                       stat=stat)

    raw_value = canonical_values[canonical_key]
    if isinstance(raw_value, bool):
        return _reject("opportunity_denominator_invalid_type", stat=stat)
    number = float(raw_value)
    if not math.isfinite(number):
        return _reject("opportunity_denominator_nonfinite", stat=stat)
    if number < 0:
        return _reject("opportunity_denominator_negative", stat=stat)
    if abs(number - round(number)) > 1e-9:
        return _reject("opportunity_denominator_noninteger_count", stat=stat)
    event_count = realized_event_count
    if event_count is None:
        event_count = _realized_event_count(outcome, stat)
    informative_zero = False
    if number == 0:
        if event_count is None:
            return _reject(
                "opportunity_zero_exposure_requires_verified_zero_events",
                stat=stat)
        if event_count > 0:
            return _reject("opportunity_denominator_zero_with_positive_events",
                           stat=stat, realizedEvents=event_count)
        informative_zero = True
    elif event_count is not None and event_count > number + 1e-9:
        return _reject(
            "opportunity_denominator_smaller_than_realized_events",
            stat=stat, exposure=number, realizedEvents=event_count)

    # Cutoff availability eligibility.
    allowed_iso, cutoff_value = _allowed_availability(cutoff)
    if strict_availability and allowed_iso is not None:
        allowed_dt = _parse_timestamp(allowed_iso, label="allowed cutoff")
        if effective_availability > allowed_dt:
            return _reject("verified_opportunity_after_fit_cutoff",
                           stat=stat,
                           observedAt=effective_availability.isoformat(),
                           cutoff=cutoff_value)

    # Independent source verification / fixture authority.
    verification = {
        "sourceVerifierProvided": source_verifier is not None,
        "verified": False,
        "reason": None,
        "result": None,
    }
    authoritative = False
    if classification["fixtureMarked"]:
        if require_independent_source and not allow_fixture:
            return _reject(
                "opportunity_fixture_marker_in_authoritative_fit",
                stat=stat, evidenceKind=evidence_kind,
                markers=classification["markers"])
        # Fixture/diagnostic records are structurally valid for labelled
        # diagnostic use only; they can never become authoritative.
        authoritative = False
    else:
        binding = {
            "stat": stat,
            "contractVersion": RECORD_CONTRACT_VERSION,
            "sourceId": source_id,
            "sourceRevisionId": source_revision_id,
            "sourceRecordSha256": str(source_record_sha).lower(),
            "contentSha256": computed_content_sha,
            "observedAt": observed_dt.isoformat(),
            "gameId": record_id["gameId"],
            "playerId": record_id["playerId"],
            "targetDate": record_id["targetDate"],
            "teamId": record_id.get("teamId"),
            "opponentTeamId": record_id.get("opponentTeamId"),
            "denominator": canonical_key,
            "unit": ledger_unit,
            "value": number,
        }
        if source_verifier is not None:
            try:
                verifier_result = source_verifier(copy.deepcopy(binding))
            except Exception as error:  # fail closed on verifier errors
                verification.update({
                    "reason": "opportunity_source_verifier_error",
                    "result": {"error": f"{type(error).__name__}: {error}"},
                })
                return _reject("opportunity_source_verifier_error", stat=stat,
                               verification=verification)
            if not isinstance(verifier_result, Mapping) or \
                    verifier_result.get("verified") is not True:
                verification.update({
                    "reason": "opportunity_source_unverified",
                    "result": (copy.deepcopy(verifier_result)
                               if isinstance(verifier_result, Mapping)
                               else {"result": str(verifier_result)}),
                })
                return _reject("opportunity_source_unverified", stat=stat,
                               verification=verification)
            for key in ("sourceId", "sourceRevisionId",
                        "sourceRecordSha256", "contentSha256"):
                if key in verifier_result and verifier_result.get(key) not in (
                        None, "") and str(verifier_result[key]) != str(binding[key]):
                    verification.update({
                        "reason": "opportunity_source_verifier_binding_mismatch",
                        "result": copy.deepcopy(verifier_result),
                    })
                    return _reject(
                        "opportunity_source_verifier_binding_mismatch",
                        stat=stat, field=key, verification=verification)
            verification.update({
                "verified": True,
                "reason": None,
                "result": copy.deepcopy(verifier_result),
            })
            authoritative = True
        elif require_independent_source:
            verification["reason"] = "opportunity_source_unverified"
            return _reject("opportunity_source_unverified", stat=stat,
                           verification=verification)
        else:
            verification["reason"] = (
                "independent_source_verifier_not_supplied_structural_only")

    record_for_ledger = {
        "contractVersion": record.get("contractVersion"),
        "definitionVersion": record.get("definitionVersion"),
        "evidenceKind": evidence_kind,
        "fixtureMarked": bool(classification["fixtureMarked"]),
        "syntheticOnly": bool(record.get("syntheticOnly")),
        "notRealEvidence": bool(record.get("notRealEvidence")),
        "fixtureOnly": bool(record.get("fixtureOnly")),
        "diagnosticOnly": bool(record.get("diagnosticOnly")),
        "contractFixtureOnly": bool(record.get("contractFixtureOnly")),
        "sourceId": source_id,
        "sourceRevisionId": source_revision_id,
        "sourceRecordSha256": str(source_record_sha).lower(),
        "contentSha256": computed_content_sha,
        "observedAt": observed_dt.isoformat(),
        "effectiveAvailability": effective_availability.isoformat(),
        "identity": record_id,
        "units": ledger_unit,
        "unitDeclaration": unit_raw,
        "values": copy.deepcopy(canonical_values),
        "consumedField": consumed_fields.get(canonical_key, canonical_key),
        "location": location,
        "syntheticOnlyMarker": bool(record.get("syntheticOnly")),
    }
    return {
        "eligible": True,
        "reason": None,
        "stat": stat,
        "exposure": number,
        "informativeZero": informative_zero,
        "canonicalDenominatorKey": canonical_key,
        "denominator": canonical_key,
        "sourceNativeField": contract["sourceNativeField"],
        "unit": ledger_unit,
        "scope": contract["scope"],
        "contract": copy.deepcopy(contract),
        "contractVersion": CONTRACT_VERSION,
        "recordContractVersion": RECORD_CONTRACT_VERSION,
        "record": record_for_ledger,
        "evidenceKind": evidence_kind,
        "fixtureMarked": bool(classification["fixtureMarked"]),
        "sourceVerified": bool(verification["verified"]),
        "authoritativeSourceVerified": bool(authoritative),
        "opportunityAuthority": bool(authoritative),
        "verification": verification,
        "binding": {
            "sourceId": source_id,
            "sourceRevisionId": source_revision_id,
            "sourceRecordSha256": str(source_record_sha).lower(),
            "contentSha256": computed_content_sha,
            "observedAt": observed_dt.isoformat(),
            "gameId": record_id["gameId"],
            "playerId": record_id["playerId"],
            "targetDate": record_id["targetDate"],
            "teamId": record_id.get("teamId"),
            "opponentTeamId": record_id.get("opponentTeamId"),
        },
        "observedAt": observed_dt.isoformat(),
        "effectiveAvailability": effective_availability.isoformat(),
        "realizedEventCount": event_count,
        "cutoff": cutoff_value,
    }


def extract_opportunity_exposure(
        outcome, stat, *, cutoff=None, strict_availability=True,
        expected_identity=None, realized_event_count=None,
        source_verifier=None, allow_fixture=True,
        require_independent_source=False):
    """Return ``(exposure, reason)``; zero/zero returns ``(0.0, None)``."""
    result = inspect_opportunity_evidence(
        outcome, stat, cutoff=cutoff,
        strict_availability=strict_availability,
        expected_identity=expected_identity,
        realized_event_count=realized_event_count,
        source_verifier=source_verifier, allow_fixture=allow_fixture,
        require_independent_source=require_independent_source)
    if result.get("eligible"):
        return float(result["exposure"]), None
    return None, result.get("reason")


# ---------------------------------------------------------------------------
# Snapshot / external evidence selection and conflict resolution
# ---------------------------------------------------------------------------
def _claim_fingerprint(record):
    return _canonical_json({
        "sourceId": record.get("sourceId"),
        "sourceRevisionId": record.get("sourceRevisionId"),
        "sourceRecordSha256": record.get("sourceRecordSha256"),
        "contentSha256": record.get("contentSha256"),
        "observedAt": record.get("observedAt"),
        "units": _units_for_content(record),
        "values": record.get("values"),
        "identity": record_identity(record),
    })


def resolve_opportunity_stat_evidence(
        outcome, stat, *, claims=(), cutoff=None, strict_availability=True,
        source_verifier=None, expected_identity=None,
        realized_event_count=None, allow_fixture=True,
        require_independent_source=False):
    """Resolve one stat across outcome/attached/supplied evidence claims.

    The canonical outcome supplies identity/realized-event context.  Any
    snapshot/attached/external claims with opportunity evidence are each
    structurally inspected: valid revisions available at the cutoff must
    agree; a later-observed correction is ignored only when an independently
    matching earlier revision is available, and disagreeing available
    revisions are rejected as a source-revision conflict.
    """
    contract = DENOMINATOR_CONTRACTS.get(str(stat))
    if not contract or not contract.get("supported"):
        reason = ("no_verified_opportunity_denominator_defined"
                  if str(stat) in DENOMINATOR_CONTRACTS
                  else "unsupported_count_stat")
        return _reject(reason, stat=str(stat))
    canonical_identity = _normalize_identity(
        expected_identity, fallback=_identity_from_outcome(outcome))
    event_count = realized_event_count
    if event_count is None:
        event_count = _realized_event_count(outcome, stat)
    claim_pairs = [("outcome", outcome)]
    seen_ids = {id(outcome)}
    for label, claim in claims or ():
        if not isinstance(claim, Mapping):
            continue
        if id(claim) in seen_ids:
            continue
        claim_pairs.append((str(label), claim))
        seen_ids.add(id(claim))
    active_claims = [
        (label, claim) for label, claim in claim_pairs
        if has_opportunity_evidence(claim)]
    if not active_claims:
        return _reject("opportunity_evidence_missing_for_row", stat=stat)
    structural = []
    invalid = []
    for label, claim in active_claims:
        inspected = inspect_opportunity_evidence(
            claim, stat, cutoff=None, strict_availability=False,
            expected_identity=canonical_identity,
            realized_event_count=event_count, source_verifier=None,
            allow_fixture=True, require_independent_source=False)
        if inspected.get("eligible"):
            inspected = dict(inspected)
            inspected["claimSource"] = label
            structural.append(inspected)
        else:
            invalid.append((label, inspected))
    if invalid and structural:
        return _reject(
            "opportunity_evidence_conflict_unverifiable", stat=stat,
            invalidClaims=[
                {"source": label, "reason": item.get("reason")}
                for label, item in invalid],
            validClaims=[item["claimSource"] for item in structural])
    if not structural:
        # Prefer the most specific invalid reason from canonical outcome.
        for label, item in invalid:
            if label == "outcome":
                return item
        return invalid[0][1] if invalid else _reject(
            "opportunity_evidence_missing_for_row", stat=stat)
    allowed_iso, cutoff_value = _allowed_availability(cutoff)
    if strict_availability and allowed_iso is not None:
        allowed_dt = _parse_timestamp(allowed_iso, label="allowed cutoff")
        available = []
        late = []
        for item in structural:
            availability_dt = _parse_timestamp(
                item["effectiveAvailability"], label="availability")
            if availability_dt <= allowed_dt:
                available.append(item)
            else:
                late.append(item)
        if not available:
            first = late[0] if late else structural[0]
            return _reject("verified_opportunity_after_fit_cutoff",
                           stat=stat,
                           observedAt=first["effectiveAvailability"],
                           cutoff=cutoff_value,
                           lateClaimSources=[item["claimSource"]
                                             for item in late])
    else:
        available = structural
        late = []
    fingerprints = {}
    for item in available:
        fingerprint = _claim_fingerprint(item["record"])
        fingerprints.setdefault(fingerprint, []).append(item)
    if len(fingerprints) > 1:
        return _reject(
            "opportunity_source_revision_conflict", stat=stat,
            revisions=[
                {"claimSource": item["claimSource"],
                 "sourceId": item["record"].get("sourceId"),
                 "sourceRevisionId": item["record"].get("sourceRevisionId"),
                 "sourceRecordSha256": item["record"].get(
                     "sourceRecordSha256"),
                 "observedAt": item["record"].get("observedAt")}
                for group in fingerprints.values() for item in group])
    chosen = next(iter(fingerprints.values()))[0]
    chosen = copy.deepcopy(chosen)
    chosen["cutoff"] = cutoff_value

    # Independent authority decision for the selected revision.
    verification = {
        "sourceVerifierProvided": source_verifier is not None,
        "verified": False,
        "reason": None,
        "result": None,
    }
    authoritative = False
    if chosen.get("fixtureMarked"):
        if require_independent_source and not allow_fixture:
            return _reject(
                "opportunity_fixture_marker_in_authoritative_fit",
                stat=stat, evidenceKind=chosen.get("evidenceKind"),
                markers=classify_record_evidence(chosen["record"])["markers"],
                lateClaimsIgnored=len(late))
        authoritative = False
    else:
        binding = copy.deepcopy(chosen["binding"])
        binding.update({
            "stat": stat,
            "contractVersion": RECORD_CONTRACT_VERSION,
            "denominator": chosen["denominator"],
            "unit": chosen["unit"],
            "value": chosen["exposure"],
        })
        if source_verifier is not None:
            try:
                verifier_result = source_verifier(binding)
            except Exception as error:
                verification.update({
                    "reason": "opportunity_source_verifier_error",
                    "result": {"error": f"{type(error).__name__}: {error}"},
                })
                return _reject("opportunity_source_verifier_error", stat=stat,
                               verification=verification)
            if not isinstance(verifier_result, Mapping) or \
                    verifier_result.get("verified") is not True:
                verification.update({
                    "reason": "opportunity_source_unverified",
                    "result": (copy.deepcopy(verifier_result)
                               if isinstance(verifier_result, Mapping)
                               else {"result": str(verifier_result)}),
                })
                return _reject("opportunity_source_unverified", stat=stat,
                               verification=verification)
            for key in ("sourceId", "sourceRevisionId",
                        "sourceRecordSha256", "contentSha256"):
                if key in verifier_result and verifier_result.get(key) not in (
                        None, "") and str(verifier_result[key]) != str(binding[key]):
                    verification.update({
                        "reason": "opportunity_source_verifier_binding_mismatch",
                        "result": copy.deepcopy(verifier_result),
                    })
                    return _reject(
                        "opportunity_source_verifier_binding_mismatch",
                        stat=stat, field=key, verification=verification)
            verification.update({
                "verified": True, "reason": None,
                "result": copy.deepcopy(verifier_result),
            })
            authoritative = True
        elif require_independent_source:
            verification["reason"] = "opportunity_source_unverified"
            return _reject("opportunity_source_unverified", stat=stat,
                           verification=verification,
                           lateClaimsIgnored=len(late))
        else:
            verification["reason"] = (
                "independent_source_verifier_not_supplied_structural_only")
    chosen["verification"] = verification
    chosen["sourceVerified"] = bool(verification["verified"])
    chosen["authoritativeSourceVerified"] = bool(authoritative)
    chosen["opportunityAuthority"] = bool(authoritative)
    chosen["lateClaimsIgnored"] = len(late)
    chosen["claimSource"] = chosen.get("claimSource")
    chosen["rejectedClaimReasons"] = []
    return chosen


# ---------------------------------------------------------------------------
# Consumed-source ledger
# ---------------------------------------------------------------------------
def ledger_entry(evidence, *, outcome_id, outcome, cutoff=None):
    """Build one exact consumed opportunity ledger entry."""
    record = evidence.get("record") or {}
    label_revision = outcome.get("revisionKnownFrom") if isinstance(
        outcome, Mapping) else None
    label_payload = {
        "outcomeId": str(outcome_id),
        "targetDate": (str(outcome.get("targetDate", ""))[:10]
                       if isinstance(outcome, Mapping) else None),
        "revisionKnownFrom": label_revision,
        "boxScore": (copy.deepcopy(outcome.get("boxScore"))
                     if isinstance(outcome, Mapping) else None),
    }
    entry = {
        "ledgerVersion": LEDGER_VERSION,
        "stat": evidence.get("stat"),
        "denominator": evidence.get("denominator"),
        "sourceNativeField": evidence.get("sourceNativeField"),
        "consumedField": record.get("consumedField"),
        "value": evidence.get("exposure"),
        "unit": evidence.get("unit"),
        "scope": evidence.get("scope"),
        "informativeZero": bool(evidence.get("informativeZero")),
        "realizedEventCount": evidence.get("realizedEventCount"),
        "outcomeId": str(outcome_id),
        "identity": copy.deepcopy(record.get("identity") or {}),
        "labelRevisionKnownFrom": label_revision,
        "labelRevisionSha256": canonical_sha256(label_payload),
        "fitCutoff": cutoff,
        "observedAt": evidence.get("observedAt"),
        "effectiveAvailability": evidence.get("effectiveAvailability"),
        "sourceId": record.get("sourceId"),
        "sourceRevisionId": record.get("sourceRevisionId"),
        "sourceRecordSha256": record.get("sourceRecordSha256"),
        "contentSha256": record.get("contentSha256"),
        "recordContractVersion": evidence.get("recordContractVersion"),
        "denominatorContractVersion": evidence.get("contractVersion"),
        "evidenceKind": evidence.get("evidenceKind"),
        "fixtureMarked": bool(evidence.get("fixtureMarked")),
        "sourceVerified": bool(evidence.get("sourceVerified")),
        "opportunityAuthority": bool(evidence.get("opportunityAuthority")),
        "verification": copy.deepcopy(evidence.get("verification")),
        "lateClaimsIgnored": int(evidence.get("lateClaimsIgnored") or 0),
    }
    entry["entrySha256"] = canonical_sha256(entry)
    return entry


def build_opportunity_consumed_ledger(entries, *, fit_cutoff,
                                      rejection_reasons=None,
                                      contract_version=CONTRACT_VERSION):
    entries = sorted(
        (copy.deepcopy(entry) for entry in entries or ()),
        key=lambda item: (str(item.get("stat")),
                          str(item.get("outcomeId")),
                          str(item.get("sourceRevisionId")),
                          str(item.get("entrySha256"))))
    by_stat = {}
    for stat, contract in DENOMINATOR_CONTRACTS.items():
        stat_entries = [entry for entry in entries
                        if entry.get("stat") == stat]
        by_stat[stat] = {
            "denominator": contract.get("canonicalDenominatorKey"),
            "sourceNativeField": contract.get("sourceNativeField"),
            "scope": contract.get("scope"),
            "unit": contract.get("unit"),
            "supported": bool(contract.get("supported")),
            "consumedRows": len(stat_entries),
            "informativeZeroRows": sum(
                1 for entry in stat_entries if entry.get("informativeZero")),
            "positiveExposureRows": sum(
                1 for entry in stat_entries
                if not entry.get("informativeZero") and
                (entry.get("value") or 0) > 0),
            "consumedFields": sorted({
                str(entry.get("consumedField")) for entry in stat_entries
                if entry.get("consumedField")}),
            "sourceIds": sorted({
                str(entry.get("sourceId")) for entry in stat_entries
                if entry.get("sourceId")}),
            "sourceRevisionIds": sorted({
                str(entry.get("sourceRevisionId")) for entry in stat_entries
                if entry.get("sourceRevisionId")}),
            "sourceRecordSha256s": sorted({
                str(entry.get("sourceRecordSha256")) for entry in stat_entries
                if entry.get("sourceRecordSha256")}),
            "contentSha256s": sorted({
                str(entry.get("contentSha256")) for entry in stat_entries
                if entry.get("contentSha256")}),
            "evidenceKinds": sorted({
                str(entry.get("evidenceKind")) for entry in stat_entries
                if entry.get("evidenceKind")}),
            "authoritativeRows": sum(
                1 for entry in stat_entries
                if entry.get("opportunityAuthority")),
            "fixtureRows": sum(
                1 for entry in stat_entries if entry.get("fixtureMarked")),
            "labelRevisionKnownFromValues": sorted({
                str(entry.get("labelRevisionKnownFrom"))
                for entry in stat_entries
                if entry.get("labelRevisionKnownFrom")}),
            "observedAtValues": sorted({
                str(entry.get("observedAt")) for entry in stat_entries
                if entry.get("observedAt")}),
            "entriesSha256": canonical_sha256(stat_entries),
        }
    ledger = {
        "ledgerVersion": LEDGER_VERSION,
        "contractVersion": contract_version,
        "definitionVersion": DENOMINATOR_DEFINITION_VERSION,
        "fitCutoff": fit_cutoff,
        "authoritativeOpportunitySourceAvailableInRepository": (
            AUTHORITATIVE_OPPORTUNITY_SOURCE_AVAILABLE),
        "entryCount": len(entries),
        "entries": entries,
        "entriesSha256": canonical_sha256(entries),
        "byStat": by_stat,
        "rejectionReasonsByStat": copy.deepcopy(rejection_reasons or {}),
        "labelRevisionField": "revisionKnownFrom",
        "bindingRule": (
            "each entry binds consumed stat field/value/unit/scope, canonical "
            "outcome identity, outcome label revisionKnownFrom/hash, observed "
            "availability, fit cutoff, source id/revision/record hash and "
            "content digest; only verified eligible opportunity rows enter "
            "the opportunity-head count sample"),
    }
    ledger["ledgerSha256"] = canonical_sha256(ledger)
    return ledger


def ledger_binding_summary(ledger, *, include_entries=False):
    """Compact ledger binding persisted in training/prediction metadata."""
    if not isinstance(ledger, Mapping):
        return None
    summary = {
        "ledgerVersion": ledger.get("ledgerVersion"),
        "contractVersion": ledger.get("contractVersion"),
        "definitionVersion": ledger.get("definitionVersion"),
        "fitCutoff": ledger.get("fitCutoff"),
        "entryCount": ledger.get("entryCount"),
        "entriesSha256": ledger.get("entriesSha256"),
        "ledgerSha256": ledger.get("ledgerSha256"),
        "authoritativeOpportunitySourceAvailableInRepository": bool(
            ledger.get("authoritativeOpportunitySourceAvailableInRepository")),
        "labelRevisionField": ledger.get("labelRevisionField"),
        "bindingRule": ledger.get("bindingRule"),
        "byStat": {
            stat: {
                key: copy.deepcopy(value)
                for key, value in (entry or {}).items()
                if key in (
                    "denominator", "sourceNativeField", "scope", "unit",
                    "supported", "consumedRows", "informativeZeroRows",
                    "positiveExposureRows", "consumedFields", "sourceIds",
                    "sourceRevisionIds", "sourceRecordSha256s",
                    "contentSha256s", "evidenceKinds", "authoritativeRows",
                    "fixtureRows", "labelRevisionKnownFromValues",
                    "observedAtValues", "entriesSha256")
            }
            for stat, entry in (ledger.get("byStat") or {}).items()
        },
        "rejectionReasonsByStat": copy.deepcopy(
            ledger.get("rejectionReasonsByStat") or {}),
    }
    if include_entries:
        summary["entries"] = copy.deepcopy(ledger.get("entries") or [])
    return summary


# ---------------------------------------------------------------------------
# D22: consumed-ledger semantic revalidation and authority verification
# ---------------------------------------------------------------------------
_LEDGER_FIXTURE_KINDS = frozenset({
    "synthetic_fixture", "contract_fixture", "diagnostic_fixture"})
_LEDGER_REAL_KINDS = frozenset({"real", "unverified_real_claim"})


def _ledger_resolve_cutoff(cutoff, *, label="opportunity ledger fit cutoff"):
    if cutoff in (None, "") or (isinstance(cutoff, str)
                                and not cutoff.strip()):
        return None, "missing"
    if replay.is_placeholder_cutoff(cutoff):
        return None, "placeholder"
    try:
        return replay.resolve_cutoff(cutoff, label=label), None
    except (TypeError, ValueError):
        return None, "invalid"


def _ledger_valid_sha256(value):
    return _is_sha256_hex(value) and str(value).casefold() != "0" * 64


def _ledger_integer_value(raw):
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None, "invalid_type"
    try:
        number = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None, "invalid_type"
    if not math.isfinite(number):
        return None, "nonfinite"
    if abs(number - round(number)) > 1e-9:
        return None, "noninteger"
    if number < 0:
        return None, "negative"
    return int(round(number)), None


def _ledger_entry_reason(entry, *, stat, contract, ledger_cutoff_res):
    """Return ``(reason_or_none, info)`` for one ledger row."""
    allowed_iso = ledger_cutoff_res["latestAllowedInputAvailability"]
    allowed_dt = _parse_timestamp(allowed_iso,
                                  label="opportunity ledger allowed cutoff")
    if entry.get("ledgerVersion") != LEDGER_VERSION:
        return "opportunity_consumed_ledger_entry_version_unsupported", None
    if entry.get("recordContractVersion") != RECORD_CONTRACT_VERSION:
        return "opportunity_consumed_ledger_record_version_unsupported", None
    if entry.get("denominatorContractVersion") != CONTRACT_VERSION:
        return ("opportunity_consumed_ledger_denominator_version_unsupported",
                None)
    if entry.get("denominator") != contract.get("canonicalDenominatorKey"):
        return "opportunity_consumed_ledger_denominator_mismatch", None
    if entry.get("sourceNativeField") != contract.get("sourceNativeField"):
        return "opportunity_consumed_ledger_source_field_mismatch", None
    if entry.get("scope") != contract.get("scope"):
        return "opportunity_consumed_ledger_scope_mismatch", None
    if entry.get("unit") != contract.get("unit"):
        return "opportunity_consumed_ledger_non_game_count_unit", None
    consumed_field = entry.get("consumedField")
    allowed_fields = {contract.get("canonicalDenominatorKey")}
    allowed_fields.update(contract.get("allowedShorthandKeys") or ())
    if not isinstance(consumed_field, str) or \
            consumed_field not in allowed_fields:
        return "opportunity_consumed_ledger_consumed_field_mismatch", None

    raw_value = entry.get("value")
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        return "opportunity_consumed_ledger_invalid_value", None
    try:
        value = float(raw_value)
    except (TypeError, ValueError, OverflowError):
        return "opportunity_consumed_ledger_invalid_value", None
    if not math.isfinite(value):
        return "opportunity_consumed_ledger_nonfinite_value", None
    if value < 0:
        return "opportunity_consumed_ledger_negative_value", None
    if abs(value - round(value)) > 1e-9:
        return "opportunity_consumed_ledger_noninteger_value", None
    informative_zero = entry.get("informativeZero")
    if not isinstance(informative_zero, bool):
        return "opportunity_consumed_ledger_invalid_informative_zero", None
    if value == 0 and not informative_zero:
        return "opportunity_consumed_ledger_impossible_zero", None
    if informative_zero and value != 0:
        return "opportunity_consumed_ledger_informative_zero_nonzero", None
    realized = entry.get("realizedEventCount")
    if realized is not None:
        realized_int, realized_reason = _ledger_integer_value(realized)
        if realized_reason:
            return (f"opportunity_consumed_ledger_realized_events_"
                    f"{realized_reason}", None)
        if value == 0 and realized_int != 0:
            return "opportunity_consumed_ledger_impossible_zero", None
        if informative_zero and realized_int != 0:
            return "opportunity_consumed_ledger_impossible_zero", None
        if realized_int > value + 1e-9:
            return ("opportunity_consumed_ledger_subset_bounds_violation",
                    None)
    else:
        realized_int = None
        if value == 0:
            return ("opportunity_consumed_ledger_zero_events_unverified",
                    None)

    identity = entry.get("identity")
    if not isinstance(identity, Mapping):
        return "opportunity_consumed_ledger_missing_identity", None
    required_identity = ["gameId", "playerId", "targetDate"]
    required_identity.append(
        "opponentTeamId" if contract.get("teamGame") else "teamId")
    for field in required_identity:
        field_value = identity.get(field)
        if not isinstance(field_value, str) or not field_value.strip():
            return ("opportunity_consumed_ledger_missing_identity", None)
    try:
        target_day = date.fromisoformat(str(identity.get("targetDate")))
    except ValueError:
        return "opportunity_consumed_ledger_invalid_identity_date", None
    if len(str(identity.get("targetDate"))) != 10:
        return "opportunity_consumed_ledger_invalid_identity_date", None

    outcome_id = entry.get("outcomeId")
    if not isinstance(outcome_id, str) or not outcome_id.strip():
        return "opportunity_consumed_ledger_missing_outcome_id", None

    # Outcome label revision binding.
    label_known = entry.get("labelRevisionKnownFrom")
    if label_known in (None, "") or _timestamp_is_date_only(label_known):
        return "opportunity_consumed_ledger_label_revision_missing", None
    try:
        label_dt = _parse_timestamp(
            label_known, label="opportunity label revision knownFrom")
    except ValueError:
        return "opportunity_consumed_ledger_label_revision_invalid", None
    if label_dt > allowed_dt:
        return "opportunity_consumed_ledger_label_revision_after_cutoff", None
    if not _ledger_valid_sha256(entry.get("labelRevisionSha256")):
        return "opportunity_consumed_ledger_label_revision_digest_invalid", \
            None

    # Source identity and exact observed availability.
    source_id = entry.get("sourceId")
    if not isinstance(source_id, str) or not source_id.strip() or \
            source_id.strip().casefold() in _PLACEHOLDER_SOURCE_IDS:
        return "opportunity_consumed_ledger_missing_source_id", None
    source_revision = entry.get("sourceRevisionId")
    if not isinstance(source_revision, str) or \
            not source_revision.strip() or \
            source_revision.strip().casefold() in _PLACEHOLDER_SOURCE_IDS:
        return "opportunity_consumed_ledger_missing_source_revision_id", None
    if not _ledger_valid_sha256(entry.get("sourceRecordSha256")):
        return "opportunity_consumed_ledger_invalid_source_record_sha256", None
    if not _ledger_valid_sha256(entry.get("contentSha256")):
        return "opportunity_consumed_ledger_invalid_content_sha256", None
    observed_raw = entry.get("observedAt")
    effective_raw = entry.get("effectiveAvailability")
    if observed_raw in (None, "") or _timestamp_is_date_only(observed_raw):
        return "opportunity_consumed_ledger_observed_time_missing", None
    if effective_raw in (None, "") or \
            _timestamp_is_date_only(effective_raw):
        return ("opportunity_consumed_ledger_effective_availability_missing",
                None)
    try:
        observed_dt = _parse_timestamp(
            observed_raw, label="opportunity ledger observedAt")
        effective_dt = _parse_timestamp(
            effective_raw, label="opportunity ledger effectiveAvailability")
    except ValueError:
        return "opportunity_consumed_ledger_observed_time_invalid", None
    if effective_dt < observed_dt:
        return "opportunity_consumed_ledger_availability_conflict", None
    if effective_dt > allowed_dt:
        return "opportunity_consumed_ledger_observed_after_cutoff", None

    # Evidence kind / authority consistency inside the row.
    evidence_kind = entry.get("evidenceKind")
    fixture_marked = entry.get("fixtureMarked")
    if not isinstance(fixture_marked, bool):
        return "opportunity_consumed_ledger_invalid_fixture_flag", None
    if not isinstance(evidence_kind, str) or not evidence_kind.strip():
        return "opportunity_consumed_ledger_invalid_evidence_kind", None
    if fixture_marked and evidence_kind not in _LEDGER_FIXTURE_KINDS:
        return "opportunity_consumed_ledger_evidence_kind_mismatch", None
    if not fixture_marked and evidence_kind not in _LEDGER_REAL_KINDS:
        return "opportunity_consumed_ledger_evidence_kind_mismatch", None
    source_verified = entry.get("sourceVerified")
    authority = entry.get("opportunityAuthority")
    if not isinstance(source_verified, bool) or not isinstance(authority, bool):
        return "opportunity_consumed_ledger_invalid_authority_flag", None
    if fixture_marked and (source_verified or authority):
        return "opportunity_consumed_ledger_fixture_authority_conflict", None
    if source_verified != authority:
        return "opportunity_consumed_ledger_authority_mismatch", None
    verification = entry.get("verification")
    if not isinstance(verification, Mapping):
        return "opportunity_consumed_ledger_missing_verification", None
    verified_flag = verification.get("verified")
    if not isinstance(verified_flag, bool):
        return "opportunity_consumed_ledger_invalid_verification", None
    if verified_flag != source_verified:
        return "opportunity_consumed_ledger_verification_mismatch", None
    if authority:
        if evidence_kind != "real":
            return "opportunity_consumed_ledger_authority_evidence_mismatch", \
                None
        if verification.get("reason") not in (None, ""):
            return "opportunity_consumed_ledger_verification_mismatch", None
    late_ignored = entry.get("lateClaimsIgnored", 0)
    if isinstance(late_ignored, bool) or not isinstance(late_ignored, int) or \
            late_ignored < 0:
        return "opportunity_consumed_ledger_invalid_late_claims", None

    info = {
        "stat": stat,
        "value": value,
        "informativeZero": informative_zero,
        "realizedEventCount": realized_int,
        "fixtureMarked": fixture_marked,
        "sourceVerified": source_verified,
        "opportunityAuthority": authority,
        "evidenceKind": evidence_kind,
        "identity": copy.deepcopy(dict(identity)),
        "outcomeId": outcome_id,
        "sourceId": source_id,
        "sourceRevisionId": source_revision,
        "sourceRecordSha256": str(entry.get("sourceRecordSha256")).lower(),
        "contentSha256": str(entry.get("contentSha256")).lower(),
        "observedAt": observed_dt.isoformat(),
        "effectiveAvailability": effective_dt.isoformat(),
        "labelRevisionKnownFrom": label_dt.isoformat(),
        "labelRevisionSha256": entry.get("labelRevisionSha256"),
        "fitCutoff": ledger_cutoff_res["value"],
    }
    return None, info


def _verify_ledger_authority_entry(info, entry, source_verifier):
    """Verify one authority-claiming ledger row against retained evidence."""
    realized = info.get("realizedEventCount")
    binding = {
        "stat": info["stat"],
        "contractVersion": entry.get("denominatorContractVersion"),
        "recordContractVersion": entry.get("recordContractVersion"),
        "sourceId": info["sourceId"],
        "sourceRevisionId": info["sourceRevisionId"],
        "sourceRecordSha256": info["sourceRecordSha256"],
        "contentSha256": info["contentSha256"],
        "observedAt": info["observedAt"],
        "effectiveAvailability": info["effectiveAvailability"],
        "gameId": info["identity"].get("gameId"),
        "playerId": info["identity"].get("playerId"),
        "targetDate": info["identity"].get("targetDate"),
        "teamId": info["identity"].get("teamId"),
        "opponentTeamId": info["identity"].get("opponentTeamId"),
        "scope": entry.get("scope"),
        "denominator": entry.get("denominator"),
        "sourceNativeField": entry.get("sourceNativeField"),
        "unit": entry.get("unit"),
        "value": info["value"],
        "informativeZero": info["informativeZero"],
        "realizedEventCount": realized,
        "outcomeId": info["outcomeId"],
        "labelRevisionKnownFrom": info["labelRevisionKnownFrom"],
        "labelRevisionSha256": info["labelRevisionSha256"],
        "fitCutoff": info["fitCutoff"],
        "evidenceKind": info["evidenceKind"],
        "fixtureMarked": False,
    }
    try:
        result = source_verifier(copy.deepcopy(binding))
    except Exception:
        return False, "opportunity_source_verifier_error"
    if not isinstance(result, Mapping) or result.get("verified") is not True:
        return False, "opportunity_source_unverified"
    for key in ("sourceId", "sourceRevisionId", "sourceRecordSha256",
                "contentSha256", "stat", "observedAt", "outcomeId",
                "denominator", "unit", "value", "realizedEventCount",
                "labelRevisionKnownFrom", "labelRevisionSha256", "fitCutoff"):
        if key in result and result.get(key) not in (None, "") and \
                str(result.get(key)) != str(binding.get(key)):
            return False, "opportunity_source_verifier_binding_mismatch"
    if realized is None:
        # Older ledger rows without a retained realized-event count need the
        # verifier to supply one so the event-subset bound is checked.
        retained = result.get("realizedEventCount")
        retained_int, retained_reason = _ledger_integer_value(retained)
        if retained_reason or retained_int > info["value"] + 1e-9:
            return (False,
                    "opportunity_consumed_ledger_subset_bounds_unverified")
        if info["value"] == 0 and retained_int != 0:
            return False, "opportunity_consumed_ledger_impossible_zero"
    return True, None


def audit_opportunity_consumed_ledger(ledger, *, fit_cutoff=None,
                                      source_verifier=None):
    """Revalidate ledger content and authority claims (D22).

    A hash-consistent serialized ledger only proves content integrity; every
    row is rechecked against its stat contract, identity, exposure bounds,
    source identity, observed time, label revision and fit cutoff.  Real
    authority additionally requires ``source_verifier`` to resolve the
    retained record evidence for every authority-claiming row.
    """
    result = {
        "valid": False,
        "reason": None,
        "ledgerSha256": None,
        "fitCutoff": None,
        "entryCount": 0,
        "authoritativeEntryCount": 0,
        "fixtureEntryCount": 0,
        "claimsRealAuthority": False,
        "authorityVerified": False,
        "authorityWithheld": False,
        "authorityReason": None,
        "sourceVerifierProvided": source_verifier is not None,
        "derivedEvidenceKind": "unspecified",
        "byStat": {},
        "rejectionReasonsByStat": {},
    }

    def _invalid(reason):
        result["valid"] = False
        result["reason"] = reason
        return result

    if not isinstance(ledger, Mapping):
        return _invalid("missing_opportunity_consumed_ledger")
    if ledger.get("ledgerVersion") != LEDGER_VERSION:
        return _invalid("unsupported_opportunity_consumed_ledger_version")
    if ledger.get("contractVersion") != CONTRACT_VERSION:
        return _invalid("unsupported_opportunity_denominator_contract_version")
    if ledger.get("definitionVersion") != DENOMINATOR_DEFINITION_VERSION:
        return _invalid(
            "unsupported_opportunity_denominator_definition_version")
    entries = ledger.get("entries")
    if not isinstance(entries, list):
        return _invalid("invalid_opportunity_consumed_ledger_entries")
    if ledger.get("entriesSha256") != canonical_sha256(entries):
        return _invalid("opportunity_consumed_ledger_entries_digest_mismatch")
    unsigned = {key: value for key, value in ledger.items()
                if key != "ledgerSha256"}
    if ledger.get("ledgerSha256") != canonical_sha256(unsigned):
        return _invalid("opportunity_consumed_ledger_digest_mismatch")
    if not isinstance(ledger.get("labelRevisionField"), str) or \
            ledger.get("labelRevisionField") != "revisionKnownFrom":
        return _invalid("opportunity_consumed_ledger_label_field_invalid")
    if not isinstance(
            ledger.get("authoritativeOpportunitySourceAvailableInRepository"),
            bool):
        return _invalid("opportunity_consumed_ledger_repository_flag_invalid")
    if ledger.get("authoritativeOpportunitySourceAvailableInRepository") and \
            not AUTHORITATIVE_OPPORTUNITY_SOURCE_AVAILABLE:
        return _invalid(
            "opportunity_consumed_ledger_repository_authority_conflict")
    if isinstance(ledger.get("entryCount"), bool) or not isinstance(
            ledger.get("entryCount"), int) or \
            ledger.get("entryCount") != len(entries):
        return _invalid("opportunity_consumed_ledger_entry_count_mismatch")
    rejection_reasons = ledger.get("rejectionReasonsByStat")
    if rejection_reasons is None:
        rejection_reasons = {}
    if not isinstance(rejection_reasons, Mapping):
        return _invalid(
            "opportunity_consumed_ledger_rejection_reasons_invalid")
    for stat_key, reasons in rejection_reasons.items():
        if not isinstance(reasons, Mapping):
            return _invalid(
                "opportunity_consumed_ledger_rejection_reasons_invalid")
        for reason_key, count in reasons.items():
            if not isinstance(reason_key, str) or isinstance(count, bool) or \
                    not isinstance(count, int) or count < 0:
                return _invalid(
                    "opportunity_consumed_ledger_rejection_reasons_invalid")

    ledger_cutoff = ledger.get("fitCutoff")
    ledger_cutoff_res, cutoff_reason = _ledger_resolve_cutoff(
        ledger_cutoff, label="opportunity ledger fitCutoff")
    if cutoff_reason == "missing":
        return _invalid("opportunity_consumed_ledger_fit_cutoff_missing")
    if cutoff_reason == "placeholder":
        return _invalid("opportunity_consumed_ledger_fit_cutoff_placeholder")
    if cutoff_reason:
        return _invalid("opportunity_consumed_ledger_fit_cutoff_invalid")
    if fit_cutoff not in (None, "") and \
            (isinstance(fit_cutoff, str) and not fit_cutoff.strip()):
        return _invalid("opportunity_consumed_ledger_fit_cutoff_missing")
    if fit_cutoff not in (None, ""):
        fit_res, fit_reason = _ledger_resolve_cutoff(
            fit_cutoff, label="artifact fit cutoff")
        if fit_reason or fit_res["value"] != ledger_cutoff_res["value"]:
            return _invalid("opportunity_consumed_ledger_cutoff_mismatch")

    seen_entry_hashes = set()
    seen_outcome_keys = set()
    seen_identity_keys = set()
    infos = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            return _invalid("invalid_opportunity_consumed_ledger_entry")
        unsigned_entry = {key: value for key, value in entry.items()
                          if key != "entrySha256"}
        if entry.get("entrySha256") != canonical_sha256(unsigned_entry):
            return _invalid(
                "opportunity_consumed_ledger_entry_digest_mismatch")
        stat = entry.get("stat")
        if stat == "tov":
            return _invalid("opportunity_consumed_ledger_tov_forbidden")
        contract = DENOMINATOR_CONTRACTS.get(str(stat))
        if not contract or not contract.get("supported"):
            return _invalid("opportunity_consumed_ledger_unsupported_stat")
        if entry.get("unit") != "game_count":
            return _invalid("opportunity_consumed_ledger_non_game_count_unit")
        entry_fit = entry.get("fitCutoff")
        entry_fit_res, entry_fit_reason = _ledger_resolve_cutoff(
            entry_fit, label="opportunity ledger entry fitCutoff")
        if entry_fit_reason or \
                entry_fit_res["value"] != ledger_cutoff_res["value"]:
            return _invalid(
                "opportunity_consumed_ledger_entry_cutoff_mismatch")
        reason, info = _ledger_entry_reason(
            entry, stat=str(stat), contract=contract,
            ledger_cutoff_res=ledger_cutoff_res)
        if reason:
            return _invalid(reason)
        entry_hash = entry.get("entrySha256")
        if entry_hash in seen_entry_hashes:
            return _invalid("opportunity_consumed_ledger_duplicate_entry")
        seen_entry_hashes.add(entry_hash)
        outcome_key = (str(stat), info["outcomeId"])
        if outcome_key in seen_outcome_keys:
            return _invalid(
                "opportunity_consumed_ledger_duplicate_outcome_row")
        seen_outcome_keys.add(outcome_key)
        identity_key = (str(stat), info["identity"].get("gameId"),
                        info["identity"].get("playerId"),
                        info["identity"].get("targetDate"))
        if identity_key in seen_identity_keys:
            return _invalid(
                "opportunity_consumed_ledger_duplicate_outcome_row")
        seen_identity_keys.add(identity_key)
        infos.append((entry, info))

    # Recompute per-stat summaries and reject hand-edited summary metadata.
    expected = build_opportunity_consumed_ledger(
        entries, fit_cutoff=ledger_cutoff,
        rejection_reasons=rejection_reasons,
        contract_version=ledger.get("contractVersion"))
    if ledger.get("byStat") != expected.get("byStat"):
        return _invalid("opportunity_consumed_ledger_by_stat_mismatch")
    if ledger.get("entriesSha256") != expected.get("entriesSha256"):
        return _invalid("opportunity_consumed_ledger_entries_order_mismatch")

    authority_infos = [(entry, info) for entry, info in infos
                       if info["opportunityAuthority"]]
    fixture_count = sum(1 for _entry, info in infos
                        if info["fixtureMarked"])
    authority_count = len(authority_infos)
    result.update({
        "valid": True,
        "reason": None,
        "ledgerSha256": ledger.get("ledgerSha256"),
        "fitCutoff": ledger_cutoff_res["value"],
        "entryCount": len(infos),
        "authoritativeEntryCount": authority_count,
        "fixtureEntryCount": fixture_count,
        "claimsRealAuthority": bool(authority_count),
        "byStat": copy.deepcopy(expected.get("byStat") or {}),
        "rejectionReasonsByStat": copy.deepcopy(dict(rejection_reasons)),
    })
    if not infos:
        if any((reasons or {}).get("opportunity_source_unverified", 0) > 0
               for reasons in rejection_reasons.values()):
            derived_kind = "unverified_real_claim"
        else:
            derived_kind = "unspecified"
    elif fixture_count and authority_count:
        derived_kind = "mixed_fixture_and_verified"
    elif fixture_count:
        derived_kind = "synthetic_fixture"
    elif authority_count:
        derived_kind = "verified_real"
    else:
        derived_kind = "unverified_real_claim"
    result["derivedEvidenceKind"] = derived_kind

    if authority_count:
        if source_verifier is None:
            result["authorityVerified"] = False
            result["authorityWithheld"] = True
            result["authorityReason"] = (
                "opportunity_ledger_authority_requires_retained_evidence")
        else:
            verified_count = 0
            failure_reason = None
            for entry, info in authority_infos:
                ok, reason = _verify_ledger_authority_entry(
                    info, entry, source_verifier)
                if not ok:
                    failure_reason = reason
                    break
                verified_count += 1
            if failure_reason is None and verified_count == authority_count:
                result["authorityVerified"] = True
                result["authorityWithheld"] = False
                result["authorityReason"] = None
            else:
                result["authorityVerified"] = False
                result["authorityWithheld"] = True
                result["authorityReason"] = (
                    failure_reason or "opportunity_source_unverified")
    return result


def _ledger_list_equal(actual, expected):
    return sorted(str(item) for item in (actual or [])) == \
        sorted(str(item) for item in (expected or []))


def validate_opportunity_ledger_metadata(
        ledger, audit, *, fit_manifest=None, payload=None,
        opportunity_metadata=None, artifact_synthetic_only=False,
        artifact_authoritative=False):
    """Cross-check ledger against serialized artifact metadata (D22)."""
    if not isinstance(audit, Mapping) or not audit.get("valid"):
        return False, (audit or {}).get("reason") if isinstance(
            audit, Mapping) else "invalid_opportunity_consumed_ledger"
    if not isinstance(ledger, Mapping):
        return False, "missing_opportunity_consumed_ledger"
    fit_manifest = fit_manifest if isinstance(fit_manifest, Mapping) else {}
    payload = payload if isinstance(payload, Mapping) else {}
    ledger_sha = ledger.get("ledgerSha256")
    ledger_fit_cutoff = audit.get("fitCutoff")
    claims_authority = bool(audit.get("claimsRealAuthority"))
    derived_kind = audit.get("derivedEvidenceKind")
    by_stat = audit.get("byStat") or {}
    canonical_ledger = canonical_sha256(ledger)

    # Both artifact payload and training fit manifest must retain the exact
    # ledger for the same ledger membership; a hash-consistent copy in only one
    # place is not sufficient.
    payload_ledger = payload.get("opportunityLedger")
    manifest_ledger = fit_manifest.get("opportunityConsumedLedger")
    if not isinstance(payload_ledger, Mapping) or \
            not isinstance(manifest_ledger, Mapping):
        return False, "opportunity_consumed_ledger_missing_from_artifact"
    if canonical_sha256(payload_ledger) != canonical_ledger or \
            canonical_sha256(manifest_ledger) != canonical_ledger:
        return False, "opportunity_consumed_ledger_copy_mismatch"
    if fit_manifest.get("opportunityConsumedLedgerSha256") != ledger_sha:
        return False, "opportunity_consumed_ledger_manifest_digest_mismatch"
    if payload.get("opportunityLedgerSha256") != ledger_sha:
        return False, "opportunity_consumed_ledger_payload_digest_mismatch"
    recorded_binding = payload.get("opportunityLedgerBinding")
    expected_binding = ledger_binding_summary(ledger)
    if not isinstance(recorded_binding, Mapping) or \
            canonical_sha256(recorded_binding) != \
            canonical_sha256(expected_binding):
        return False, "opportunity_consumed_ledger_binding_mismatch"

    # Authority claims must agree with the revalidated entries.
    if "opportunityAuthority" not in fit_manifest or \
            not isinstance(fit_manifest.get("opportunityAuthority"), bool):
        return False, "opportunity_ledger_metadata_missing_authority"
    if "opportunityAuthority" not in payload or \
            not isinstance(payload.get("opportunityAuthority"), bool):
        return False, "opportunity_ledger_metadata_missing_authority"
    if bool(fit_manifest.get("opportunityAuthority")) != claims_authority or \
            bool(payload.get("opportunityAuthority")) != claims_authority:
        return False, "opportunity_ledger_authority_mismatch"
    if claims_authority and (artifact_synthetic_only or
                             not isinstance(fit_manifest.get("authoritative"),
                                            bool) or
                             not fit_manifest.get("authoritative")):
        return False, "opportunity_ledger_authority_artifact_conflict"
    if artifact_synthetic_only and claims_authority:
        return False, "opportunity_ledger_synthetic_authority_conflict"

    # Evidence kind claims must agree with ledger entries and rejections.
    for claimed in (fit_manifest.get("opportunityEvidenceKind"),
                    payload.get("opportunityEvidenceKind")):
        if not isinstance(claimed, str) or not claimed:
            return False, "opportunity_ledger_metadata_missing_evidence_kind"
        if claimed != derived_kind:
            return False, "opportunity_ledger_evidence_kind_mismatch"

    # Every consumed outcome must belong to the training-label membership.
    training_ids = fit_manifest.get("trainingOutcomeIds")
    if isinstance(training_ids, list) and training_ids:
        training_set = {str(item) for item in training_ids}
        for entry in ledger.get("entries") or ():
            if str(entry.get("outcomeId")) not in training_set:
                return (False,
                        "opportunity_consumed_ledger_outcome_not_in_training_"
                        "membership")

    if not isinstance(opportunity_metadata, Mapping):
        return False, "opportunity_metadata_missing"
    for stat, contract in DENOMINATOR_CONTRACTS.items():
        meta = opportunity_metadata.get(stat)
        if meta is None:
            continue
        if not isinstance(meta, Mapping):
            return False, "opportunity_metadata_entry_invalid"
        stat_summary = by_stat.get(stat) or {}
        if stat_summary.get("denominator") != \
                contract.get("canonicalDenominatorKey"):
            return False, "opportunity_metadata_denominator_mismatch"
        available = bool(meta.get("available") or
                         meta.get("opportunity_available"))
        if "available" in meta and "opportunity_available" in meta and \
                bool(meta.get("available")) != bool(
                    meta.get("opportunity_available")):
            return False, "opportunity_metadata_availability_mismatch"
        if not contract.get("supported"):
            if available:
                return False, "opportunity_metadata_unsupported_available"
            if meta.get("consumedLedgerSha256") not in (None, "") and \
                    meta.get("consumedLedgerSha256") != ledger_sha:
                return False, "opportunity_metadata_ledger_sha_mismatch"
            continue
        if meta.get("evidenceKind") not in (None, "") and \
                str(meta.get("evidenceKind")) != derived_kind:
            return False, "opportunity_metadata_evidence_kind_mismatch"
        has_ledger_fields = any(
            meta.get(key) not in (None, "") for key in (
                "consumedLedgerSha256", "consumedLedgerEntriesSha256",
                "consumedLedgerStatEntriesSha256",
                "consumedLedgerFitCutoff"))
        if not available and not has_ledger_fields:
            continue
        if meta.get("consumedLedgerSha256") != ledger_sha:
            return False, "opportunity_metadata_ledger_sha_mismatch"
        meta_cutoff = meta.get("consumedLedgerFitCutoff")
        meta_cutoff_res, meta_cutoff_reason = _ledger_resolve_cutoff(
            meta_cutoff, label="opportunity metadata consumed ledger cutoff")
        if meta_cutoff_reason or \
                meta_cutoff_res["value"] != ledger_fit_cutoff:
            return False, "opportunity_metadata_ledger_cutoff_mismatch"
        entries_sha = meta.get("consumedLedgerEntriesSha256")
        stat_entries_sha = meta.get("consumedLedgerStatEntriesSha256")
        if entries_sha in (None, "") and stat_entries_sha in (None, ""):
            return False, "opportunity_metadata_entries_hash_missing"
        if entries_sha not in (None, "") and entries_sha not in (
                ledger.get("entriesSha256"),
                stat_summary.get("entriesSha256")):
            return False, "opportunity_metadata_entries_hash_mismatch"
        if stat_entries_sha not in (None, "") and stat_entries_sha != \
                stat_summary.get("entriesSha256"):
            return False, "opportunity_metadata_entries_hash_mismatch"
        list_fields = (
            ("consumedFields", "consumedFields"),
            ("consumedSourceIds", "sourceIds"),
            ("consumedSourceRevisionIds", "sourceRevisionIds"),
            ("consumedSourceRecordSha256s", "sourceRecordSha256s"),
            ("consumedContentSha256s", "contentSha256s"),
            ("consumedLabelRevisionKnownFromValues",
             "labelRevisionKnownFromValues"),
            ("consumedObservedAtValues", "observedAtValues"),
        )
        for meta_key, summary_key in list_fields:
            if meta_key not in meta:
                return False, (f"opportunity_metadata_missing_{meta_key}")
            if not _ledger_list_equal(meta.get(meta_key),
                                      stat_summary.get(summary_key)):
                return False, (f"opportunity_metadata_{meta_key}_mismatch")
        if "opportunityAuthority" in meta and bool(
                meta.get("opportunityAuthority")) != claims_authority:
            return False, "opportunity_metadata_authority_mismatch"
        if "authoritativeSourceVerified" in meta and bool(
                meta.get("authoritativeSourceVerified")) != bool(
                    claims_authority and
                    int(stat_summary.get("authoritativeRows") or 0) > 0):
            return False, \
                "opportunity_metadata_authoritative_verified_mismatch"
        if "fixtureMarked" in meta and bool(meta.get("fixtureMarked")) != (
                int(stat_summary.get("fixtureRows") or 0) > 0):
            return False, "opportunity_metadata_fixture_flag_mismatch"
        if available:
            if meta.get("denominator") != contract.get("canonicalDenominatorKey"):
                return False, "opportunity_metadata_denominator_mismatch"
            if meta.get("unit") != contract.get("unit"):
                return False, "opportunity_metadata_unit_mismatch"
            if meta.get("scope") != contract.get("scope"):
                return False, "opportunity_metadata_scope_mismatch"
            if meta.get("sourceNativeField") != \
                    contract.get("sourceNativeField"):
                return False, "opportunity_metadata_source_field_mismatch"
            if int(stat_summary.get("consumedRows") or 0) <= 0:
                return False, "opportunity_metadata_ledger_support_mismatch"
            if int(stat_summary.get("positiveExposureRows") or 0) <= 0:
                return False, "opportunity_metadata_ledger_support_mismatch"
    return True, None


def validate_ledger_binding(ledger, *, fit_cutoff=None, source_verifier=None,
                            require_authoritative=False):
    audit = audit_opportunity_consumed_ledger(
        ledger, fit_cutoff=fit_cutoff, source_verifier=source_verifier)
    if not audit.get("valid"):
        return False, audit.get("reason")
    if audit.get("claimsRealAuthority") and not audit.get("authorityVerified"):
        return False, (audit.get("authorityReason")
                       or "opportunity_ledger_authority_requires_retained_evidence")
    if require_authoritative and not ledger:
        return False, "missing_opportunity_consumed_ledger"
    return True, None
