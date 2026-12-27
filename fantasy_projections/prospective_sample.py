"""Prospective Lock-In sample eligibility, canonical deduplication and gates (A18c).

This module owns the single prospective-sample contract consumed by
``lock_in.list_decisions``/``_summary``, ``form_replay.prospective_report`` and
the A11c readiness adapters.  It consumes the immutable A18a decision evidence
fields, the A18b as-of finalization outcome/scoring fields and the A19a
game-set coverage fields; it never rewrites decisions, odds or results.

Key rules:
* Eligibility is defined before outcomes from the immutable decision evidence:
  canonical identity, declared action/score/eligible games, complete pre-tip
  forecast IDs, verified retained snapshot, strict pre-cutoff timing and
  grading coverage.  Self-asserted source labels are never authoritative.
* Retrospective, fixture/excluded, synthetic, assertion-only and
  legacy-unverified rows are reported separately and never count toward the
  authoritative prospective sample or release gates.
* Deduplication uses the frozen A18a selection rule over canonical
  league/roster/season/matchup/player identities; underlying weekly outcomes
  (cross-roster event-week keys) and single-game outcomes (event-game keys) are
  counted once so repeated revisions or roster records cannot inflate sample
  size.
* A zero/insufficient genuine sample is reported explicitly with blockers.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone

PROSPECTIVE_SAMPLE_VERSION = "a18c-prospective-sample-2"
PROSPECTIVE_CONTRACT_VERSION = "lock-in-prospective-sample-2"
EVIDENCE_VERIFICATION_CONTRACT_VERSION = "lock-in-evidence-verification-3"
SELECTION_RULE = (
    "earliest_non_excluded_claimed_decision_at_then_actual_recorded_at_then_decision_id"
)
SELECTION_RULE_VERSION = "lock-in-decision-selection-1"
DEFAULT_REQUIREMENTS = {
    "matchedWeeklyEvents": 100,
    "distinctPlayers": 30,
    "independentWeeks": 2,
    "singleGameGraded": 25,
}
PROSPECTIVE_BLOCKER = "INSUFFICIENT_PROSPECTIVE_EVIDENCE"

ERROR_OUTCOME_REASONS = {
    "FINALIZATION_BEFORE_DECISION",
    "FINALIZATION_BEFORE_EVIDENCE_OBSERVATION",
    "DECISION_NOT_RECORDED_AT_CUTOFF",
    "DECISION_RECORDED_AT_UNKNOWN",
}

# Blockers that make a decision ineligible for authoritative prospective
# sampling (recorded before outcomes).  Advisory-only codes are kept separate.
SAMPLE_BLOCKERS = frozenset({
    "LEGACY_UNVERIFIED_EVIDENCE",
    "EXCLUDED_FIXTURE",
    "EXCLUDED_SCHEDULED_PLAN",
    "SYNTHETIC_FIXTURE_RECORD",
    "CLAIMED_DECISION_AFTER_ACTUAL_RECORD",
    "NOT_CONTEMPORANEOUS",
    "RECORDED_AT_OR_AFTER_RELEVANT_CUTOFF",
    "EVIDENCE_OBSERVED_AT_OR_AFTER_RELEVANT_CUTOFF",
    "CLAIMED_AT_OR_AFTER_RELEVANT_CUTOFF",
    "MISSING_RELEVANT_CUTOFF",
    "ACTION_UNDECLARED",
    "MISSING_ELIGIBLE_GAMES",
    "MISSING_SCORE_TO_BEAT",
    "MISSING_PRE_TIP_FORECAST_ID",
    "FORECAST_ISSUED_AFTER_DECISION",
    "FORECAST_ISSUED_AT_OR_AFTER_RELEVANT_CUTOFF",
    "MISSING_CANONICAL_IDENTITY",
    "SNAPSHOT_UNAVAILABLE_OR_MISMATCH",
    "NO_SELECTED_GAMES",
    "GRADING_COVERAGE_UNAVAILABLE",
    "SELF_REPORTED_UNVERIFIED",
    "PARTIAL_AUTHORITATIVE_VERIFICATION",
    "AUTHORITATIVE_EVIDENCE_MISSING",
    "EVIDENCE_RECORD_NOT_VERIFIED",
    "EVIDENCE_RECORD_MISSING",
    "EVIDENCE_PROVENANCE_INCOMPLETE",
    "NO_BACKING_ARTIFACT",
    "UNVERIFIED_TIMESTAMP_METHOD",
    "UNSUPPORTED_EVIDENCE_CHANNEL",
    "SYNTHETIC_ARTIFACT",
    "LEGACY_DECLARATION_ONLY_UNVERIFIED",
    "SNAPSHOT_RETENTION_EXPIRED",
    "INDEPENDENT_SOURCE_UNAVAILABLE",
    "UNVERIFIED_INLINE_EXPORT",
    "CALLER_CHOSEN_ARTIFACT_ROOT_ONLY",
    "PROVIDER_TIMESTAMP_UNVERIFIED",
    "UNVERIFIED_PROVIDER_IDENTITY",
    "NO_INDEPENDENT_CAPTURE_PROOF",
    "LEGACY_INLINE_EXPORT_UNVERIFIED",
    "LEGACY_RETAINED_ARTIFACT_UNVERIFIED",
    "CAPTURE_REGISTRY_NOT_CONFIGURED",
    "CAPTURE_NOT_FOUND",
    "CAPTURE_DIGEST_MISMATCH",
    "CAPTURE_CONTENT_MISMATCH",
    "CAPTURE_IDENTITY_MISMATCH",
    "CAPTURE_MANIFEST_INVALID",
    "CAPTURE_ARTIFACT_INVALID",
    "CAPTURE_ID_INVALID",
    "CAPTURE_PATH_TRAVERSAL",
    "CAPTURE_OBSERVED_IN_FUTURE",
    "CAPTURE_FIXTURE_ONLY",
    "FIXTURE_ONLY_NOT_AUTHORITATIVE",
    "PROVIDER_PROOF_MISSING",
    "CAPTURE_TIMESTAMP_INVALID",
    "CURRENT_SAFETY_DOWNGRADED",
    "HISTORICAL_EVIDENCE_TIMING_UNKNOWN",
    "DECISION_RECORDED_AT_UNKNOWN",
    "DECISION_NOT_RECORDED_AT_CUTOFF",
    "EVIDENCE_NOT_IMPORTED_AT_CUTOFF",
    "EVIDENCE_IMPORT_TIME_UNKNOWN",
    "EVIDENCE_VERIFIED_AFTER_CUTOFF",
    "EVIDENCE_VERIFICATION_TIME_UNKNOWN_AT_CUTOFF",
    "EVIDENCE_OBSERVED_AFTER_CUTOFF",
    "EVIDENCE_RETENTION_EXPIRED_AT_CUTOFF",
    "EVIDENCE_PERSISTED_AT_UNKNOWN",
    "EVIDENCE_ATTACHED_AFTER_CUTOFF",
    "EVIDENCE_ATTACH_TIME_UNKNOWN",
    "NO_LINKED_EVIDENCE_RECORDS",
    "EVIDENCE_NOT_AVAILABLE_AT_CUTOFF",
})

SAMPLE_GROUPS = (
    "authoritative_independently_verified",
    "contemporaneous_local_self_reported",
    "retrospective",
    "assertion_only_unverified",
    "excluded_fixture_or_plan",
    "legacy_unverified",
)
PROSPECTIVE_CATEGORIES = (
    "independently_verified_contemporaneous",
    "contemporaneous_local",
    "assertion_only",
    "independently_verified_retrospective",
    "retrospective_local",
    "excluded_fixture",
    "excluded_scheduled_plan",
    "legacy_unverified",
)


def _sha256_canonical(value):
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _parse_ts(value):
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def _finite(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _text(value):
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _table_exists(db, name):
    try:
        return bool(db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (str(name),),
        ).fetchone())
    except Exception:
        return False


def _odds_coverage(decision):
    """Read additive A19a coverage from a decision view without mutating it."""
    if not isinstance(decision, dict):
        return {}
    coverage = decision.get("gameSetCoverage")
    if isinstance(coverage, dict):
        return coverage
    status = decision.get("coverageStatus")
    if status:
        return {
            "status": status,
            "probabilityStatus": decision.get("probabilityStatus"),
            "usableGameIds": list(decision.get("usableGameIds") or []),
            "requestedGameIds": list(decision.get("requestedGameIds") or []),
            "omittedGameIds": list(decision.get("omittedGameIds") or []),
            "partial": bool(decision.get("partial", status == "partial")),
            "complete": bool(decision.get("complete", status == "complete")),
        }
    try:
        from . import game_sets
        if hasattr(game_sets, "coverage_from_odds"):
            derived = game_sets.coverage_from_odds(
                decision.get("odds") or {}, decision)
            if isinstance(derived, dict):
                return derived
    except Exception:
        pass
    return {}


def canonical_identity(decision):
    """Return canonical identity fields for a decision (A18a shape)."""
    decision = decision if isinstance(decision, dict) else {}
    evidence = decision.get("evidence")
    evidence = evidence if isinstance(evidence, dict) else {}
    stored = evidence.get("canonicalIdentity")
    stored = stored if isinstance(stored, dict) else {}
    league = _text(stored.get("leagueId") or decision.get("leagueId"))
    roster = _text(stored.get("rosterId") or decision.get("rosterId"))
    player = _text(stored.get("playerId") or decision.get("playerId"))
    week = stored.get("matchupWeek")
    if week is None:
        week = decision.get("week")
    try:
        week = int(week) if week is not None else None
    except (TypeError, ValueError):
        week = week
    season = stored.get("season")
    if season in (None, ""):
        season = decision.get("season")
    if season in (None, ""):
        season = "unknown"
    season = str(season)
    matchup_id = _text(stored.get("matchupId"))
    if not matchup_id:
        matchup_id = f"{league}:{season}:{week}"
    game_ids = stored.get("gameIds")
    if not isinstance(game_ids, list) or not game_ids:
        game_ids = sorted(
            str(game) for game in (decision.get("gameIds") or []))
    else:
        game_ids = sorted(str(game) for game in game_ids)
    weights = decision.get("scoringWeights") or {}
    if isinstance(weights, dict):
        weights = {str(k): float(v) for k, v in weights.items()
                   if _finite(v) is not None}
    scoring_config = stored.get("scoringConfiguration")
    if not isinstance(scoring_config, dict):
        scoring_config = {
            "scoringVersion": decision.get("scoringVersion"),
            "modelVersion": decision.get("modelVersion"),
            "scoringWeightsHash": _sha256_canonical(weights) if weights else None,
        }
    scoring_key = stored.get("scoringConfigurationKey")
    if not scoring_key:
        scoring_key = "li_sc_" + _sha256_canonical(scoring_config)[:24]
    group_payload = {
        "leagueId": league,
        "rosterId": roster,
        "season": season,
        "matchupId": matchup_id,
        "matchupWeek": week,
        "playerId": player,
    }
    event_payload = {
        "leagueId": league,
        "season": season,
        "matchupId": matchup_id,
        "matchupWeek": week,
        "playerId": player,
    }
    group_key = (
        stored.get("playerWeekKey") or evidence.get("groupKey")
        or decision.get("groupKey")
        or "li_pw_" + _sha256_canonical(group_payload)[:24]
    )
    event_key = (
        stored.get("eventWeekKey")
        or "li_ev_" + _sha256_canonical(event_payload)[:24]
    )
    stored_pgk = stored.get("playerGameKeys")
    player_game_keys = dict(stored_pgk) if isinstance(stored_pgk, dict) else {}
    if not player_game_keys:
        player_game_keys = {
            gid: "li_pg_" + _sha256_canonical(
                {**group_payload, "gameId": gid})[:24]
            for gid in game_ids
        }
    stored_egk = stored.get("eventGameKeys")
    event_game_keys = dict(stored_egk) if isinstance(stored_egk, dict) else {}
    if not event_game_keys:
        event_game_keys = {
            gid: "li_eg_" + _sha256_canonical(
                {**event_payload, "gameId": gid})[:24]
            for gid in game_ids
        }
    for gid in game_ids:
        player_game_keys.setdefault(
            gid, "li_pg_" + _sha256_canonical(
                {**group_payload, "gameId": gid})[:24])
        event_game_keys.setdefault(
            gid, "li_eg_" + _sha256_canonical(
                {**event_payload, "gameId": gid})[:24])
    complete = bool(league and roster and player and week is not None
                    and season and game_ids)
    return {
        "identityVersion": stored.get(
            "identityVersion", "lock-in-canonical-identity-1"),
        "leagueId": league,
        "rosterId": roster,
        "season": season,
        "seasonSource": stored.get("seasonSource"),
        "matchupId": matchup_id,
        "matchupSource": stored.get("matchupSource"),
        "matchupWeek": week,
        "playerId": player,
        "gameIds": game_ids,
        "groupKey": group_key,
        "eventWeekKey": event_key,
        "playerGameKeys": player_game_keys,
        "eventGameKeys": event_game_keys,
        "scoringConfiguration": scoring_config,
        "scoringConfigurationKey": scoring_key,
        "complete": complete,
    }


def decision_sort_key(row):
    """Frozen A18a selection sort key (excluded classes last)."""
    decision = row.get("_decision") if isinstance(row, dict) else None
    if not isinstance(decision, dict):
        decision = row if isinstance(row, dict) else {}
    if "excludedFromEvidence" in row:
        excluded = bool(row.get("excludedFromEvidence")
                        or row.get("syntheticOrExcluded"))
    else:
        evidence = decision.get("evidence")
        evidence = evidence if isinstance(evidence, dict) else {}
        classification = evidence.get("classification") or {}
        excluded = bool(classification.get("excludedFromEvidence"))
    return (
        1 if excluded else 0,
        str(row.get("decisionAt")
            or decision.get("decisionAt") or ""),
        str(row.get("recordedAt")
            or decision.get("recordedAt") or ""),
        str(row.get("decisionId")
            or decision.get("decisionId") or ""),
    )


def _synthetic_or_excluded(decision, evidence, evidence_class):
    reasons = []
    classification = evidence.get("classification") or {}
    actual = evidence.get("actualRecord") or {}
    case_kind = (
        decision.get("caseKind") or actual.get("caseKind")
        or evidence.get("caseKind"))
    if case_kind == "fixture":
        reasons.append("excluded_fixture")
    elif case_kind == "scheduled_plan":
        reasons.append("excluded_scheduled_plan")
    if classification.get("excludedFromEvidence"):
        reason = classification.get("exclusionReason")
        if reason == "scheduled_plan" or case_kind == "scheduled_plan":
            if "excluded_scheduled_plan" not in reasons:
                reasons.append("excluded_scheduled_plan")
        elif "excluded_fixture" not in reasons:
            reasons.append("excluded_fixture")
    if str(evidence_class or "").startswith("excluded_"):
        if evidence_class not in reasons:
            reasons.append(evidence_class)
    for flag in ("syntheticOnly", "notRealEvidence", "syntheticRecordsOnly"):
        if decision.get(flag):
            reasons.append("synthetic_fixture_record")
            break
    detail = decision.get("detail")
    if isinstance(detail, dict) and (detail.get("fixture")
                                     or detail.get("syntheticOnly")
                                     or detail.get("notRealEvidence")):
        reasons.append("synthetic_fixture_record")
    if not reasons:
        return False, []
    deduped = list(dict.fromkeys(reasons))
    return True, deduped


def _linked_evidence_record_status(db, decision, *, as_of=None):
    """Reload canonical linked evidence records and verify C03 provenance.

    Stored decision summary booleans are never trusted: every linked imported
    record must carry the current C03 verification contract, structural
    validation, independent capture/provider proof, artifact digest, source
    identity and no blockers; fixture-only/synthetic records are excluded.
    When ``as_of`` is supplied, linked records must also have been imported,
    verified and retained by that historical local cutoff; later verification
    or expired retention is reported explicitly and cannot grant authority.
    """
    cutoff_dt = _parse_ts(as_of) if as_of is not None else None
    if as_of is not None and cutoff_dt is None:
        raise ValueError("asOf must be a timezone-qualified ISO 8601 timestamp")
    ids = decision.get("evidenceRecordIds")
    if not isinstance(ids, list) or not ids:
        evidence = decision.get("evidence")
        ids = (evidence.get("evidenceRecordIds") or []
               if isinstance(evidence, dict) else [])
    if not isinstance(ids, list):
        ids = []
    ids = [str(item) for item in ids if item not in (None, "")]
    result = {
        "recordIds": ids,
        "records": [],
        "verifiedRecordIds": [],
        "unverifiedRecordIds": [],
        "missingRecordIds": [],
        "syntheticRecordIds": [],
        "fixtureOnlyRecordIds": [],
        "blockers": [],
        "allVerified": False,
        "verificationStatus": "no_linked_records" if not ids else "unverified",
    }
    if not ids:
        return result
    if db is None or not _table_exists(db, "lock_in_evidence_records"):
        result["missingRecordIds"] = list(ids)
        result["blockers"] = ["EVIDENCE_RECORD_MISSING"]
        result["verificationStatus"] = "missing"
        return result
    try:
        info = db.execute(
            "PRAGMA table_info(lock_in_evidence_records)").fetchall()
    except Exception:
        info = []
    available = {row[1] for row in info}
    if not available:
        result["missingRecordIds"] = list(ids)
        result["blockers"] = ["EVIDENCE_RECORD_MISSING"]
        result["verificationStatus"] = "missing"
        return result
    columns = ["evidence_id", "payload"]
    extra_columns = (
        "verified", "verification_status", "verification_method",
        "verification_contract_version", "artifact_digest",
        "source_identity", "verification_blockers", "synthetic",
        "observed_at", "verified_source_published_at", "imported_at",
        "structural_status", "verification_result", "capture_id",
        "provider_published_at", "actual_observed_at", "fixture_only",
        "provider_proof", "capture_manifest", "verification_disposition",
        "claimed_source_published_at", "verified_at",
        "retention_expires_at",
    )
    defaults = {
        "verification_status": "'legacy_unverified'",
        "verification_method": "'legacy_claim_only'",
        "verification_contract_version": "NULL",
        "source_identity": "'{}'",
        "verification_blockers":
            "'[\"LEGACY_DECLARATION_ONLY_UNVERIFIED\"]'",
        "synthetic": "0",
        "structural_status": "'legacy_unvalidated'",
        "verification_result": "'legacy_downgraded'",
        "fixture_only": "0",
        "provider_proof": "'null'",
        "capture_manifest": "'null'",
        "verification_disposition": "'{}'",
    }
    select_cols = []
    for column in columns + [item for item in extra_columns if item not in columns]:
        if column in available:
            select_cols.append(column)
        elif column in defaults:
            select_cols.append(f"{defaults[column]} AS {column}")
        else:
            select_cols.append(f"NULL AS {column}")
    selected_columns = columns + [item for item in extra_columns if item not in columns]
    try:
        placeholders = ",".join("?" for _ in ids)
        rows = db.execute(
            "SELECT " + ",".join(select_cols) +
            " FROM lock_in_evidence_records "
            f"WHERE evidence_id IN ({placeholders})",
            ids,
        ).fetchall()
    except Exception:
        rows = []
    rows_by_id = {}
    for row in rows:
        values = dict(zip(selected_columns, row))
        rows_by_id[str(values["evidence_id"])] = values
    blockers = []

    def add_blocker(code):
        if code and code not in blockers:
            blockers.append(code)

    disallowed_methods = frozenset({
        None, "", "claim_only_declaration", "legacy_claim_only",
        "legacy_claim_only_v1", "legacy_declaration_only_v1",
        "legacy_v2_inline_export_downgraded",
        "legacy_v2_retained_artifact_downgraded",
        "inline_export_structural_only",
        "retained_artifact_path_structural_only",
        "unsupported_evidence_channel", "configured_capture_registry_unavailable",
        "unverified_timestamp_method", "rejected_synthetic_artifact",
        "unsupported_timestamp_method",
    })
    for evidence_id in ids:
        values = rows_by_id.get(evidence_id)
        if values is None:
            result["missingRecordIds"].append(evidence_id)
            result["unverifiedRecordIds"].append(evidence_id)
            add_blocker("EVIDENCE_RECORD_MISSING")
            result["records"].append({
                "evidenceId": evidence_id,
                "status": "missing",
                "verified": False,
                "blockers": ["EVIDENCE_RECORD_MISSING"],
            })
            continue
        try:
            payload = json.loads(values.get("payload") or "{}")
        except Exception:
            payload = {}
        payload = payload if isinstance(payload, dict) else {}
        try:
            identity = json.loads(values.get("source_identity") or "{}")
        except Exception:
            identity = {}
        identity = identity if isinstance(identity, dict) else {}
        try:
            record_blockers = json.loads(
                values.get("verification_blockers") or "[]")
        except Exception:
            record_blockers = []
        if not isinstance(record_blockers, list):
            record_blockers = []
        try:
            disposition = json.loads(
                values.get("verification_disposition") or "{}")
        except Exception:
            disposition = {}
        disposition = disposition if isinstance(disposition, dict) else {}
        status = values.get("verification_status") or "legacy_unverified"
        method = values.get("verification_method") or "legacy_claim_only"
        digest = values.get("artifact_digest")
        structural_status = (
            values.get("structural_status") or "legacy_unvalidated")
        verification_result = (
            values.get("verification_result") or "legacy_downgraded")
        fixture_only = bool(values.get("fixture_only")) or bool(
            disposition.get("fixtureOnly"))
        capture_id = values.get("capture_id") or disposition.get("captureId")
        provider_proof = values.get("provider_proof")
        if provider_proof in (None, "null", ""):
            provider_proof = disposition.get("providerProof")
        detail = payload.get("detail")
        synthetic = bool(values.get("synthetic")) or fixture_only or bool(
            payload.get("syntheticOnly") or payload.get("notRealEvidence")
            or payload.get("syntheticRecordsOnly")
            or (isinstance(detail, dict)
                and (detail.get("fixture") or detail.get("syntheticOnly")
                     or detail.get("notRealEvidence")
                     or detail.get("syntheticRecordsOnly")))
            or (isinstance(payload.get("artifact"), dict)
                and (payload["artifact"].get("syntheticOnly")
                     or payload["artifact"].get("fixture")
                     or payload["artifact"].get("notRealEvidence")))
            or "SYNTHETIC_ARTIFACT" in record_blockers
            or "SYNTHETIC_FIXTURE_MARKER" in record_blockers
            or "FIXTURE_ONLY_NOT_AUTHORITATIVE" in record_blockers
            or bool(disposition.get("synthetic"))
            or bool(disposition.get("fixtureOnly")))
        verified_flag = bool(values.get("verified"))
        provenance_complete = bool(
            isinstance(digest, str) and len(digest) == 64
            and identity.get("sourceRecordId") and identity.get("source"))
        capture_proof = bool(
            capture_id or provider_proof
            or identity.get("captureId")
            or identity.get("providerProofPresent"))
        contract_ok = (
            values.get("verification_contract_version")
            == EVIDENCE_VERIFICATION_CONTRACT_VERSION)
        disposition_ok = True
        if disposition:
            disposition_ok = bool(
                disposition.get("independentVerified") is True
                and disposition.get("structurallyValid") is True
                and not disposition.get("fixtureOnly")
                and not disposition.get("synthetic")
                and not (disposition.get("blockers") or []))
        independent = bool(
            verified_flag
            and status == "independently_verified"
            and method not in disallowed_methods
            and structural_status == "structurally_valid"
            and verification_result == "independently_verified"
            and provenance_complete
            and capture_proof
            and contract_ok
            and disposition_ok
            and not record_blockers
            and not synthetic
            and not fixture_only)
        cutoff_blockers = []
        available_at_cutoff = None
        expired_at_cutoff = False
        if cutoff_dt is not None:
            imported_dt = _parse_ts(values.get("imported_at"))
            verified_dt = _parse_ts(values.get("verified_at"))
            retention_dt = _parse_ts(values.get("retention_expires_at"))
            observed_dt = _parse_ts(
                values.get("verified_source_published_at")
                or values.get("observed_at"))
            if imported_dt is None:
                cutoff_blockers.append("EVIDENCE_IMPORT_TIME_UNKNOWN")
                available_at_cutoff = False
                independent = False
            elif imported_dt > cutoff_dt:
                cutoff_blockers.append("EVIDENCE_NOT_IMPORTED_AT_CUTOFF")
                available_at_cutoff = False
                independent = False
            else:
                available_at_cutoff = True
            if retention_dt is not None and retention_dt <= cutoff_dt:
                expired_at_cutoff = True
                cutoff_blockers.append(
                    "EVIDENCE_RETENTION_EXPIRED_AT_CUTOFF")
                cutoff_blockers.append("EVIDENCE_RETENTION_EXPIRED")
                independent = False
            if verified_flag and status == "independently_verified":
                if verified_dt is None:
                    cutoff_blockers.append(
                        "EVIDENCE_VERIFICATION_TIME_UNKNOWN_AT_CUTOFF")
                    independent = False
                elif verified_dt > cutoff_dt:
                    cutoff_blockers.append("EVIDENCE_VERIFIED_AFTER_CUTOFF")
                    independent = False
            if observed_dt is not None and observed_dt > cutoff_dt:
                cutoff_blockers.append("EVIDENCE_OBSERVED_AFTER_CUTOFF")
                independent = False
            for code in cutoff_blockers:
                add_blocker(code)
            if expired_at_cutoff:
                add_blocker("EVIDENCE_RETENTION_EXPIRED")
        if fixture_only:
            result["fixtureOnlyRecordIds"].append(evidence_id)
            add_blocker("FIXTURE_ONLY_NOT_AUTHORITATIVE")
        if synthetic:
            result["syntheticRecordIds"].append(evidence_id)
        if independent:
            result["verifiedRecordIds"].append(evidence_id)
        else:
            result["unverifiedRecordIds"].append(evidence_id)
            if synthetic:
                add_blocker("SYNTHETIC_ARTIFACT")
            if status == "legacy_unverified" or not contract_ok:
                add_blocker("LEGACY_DECLARATION_ONLY_UNVERIFIED")
            if structural_status == "legacy_unvalidated":
                add_blocker("NO_INDEPENDENT_CAPTURE_PROOF")
            if not provenance_complete and not synthetic:
                add_blocker("EVIDENCE_PROVENANCE_INCOMPLETE")
            if not capture_proof and not synthetic:
                add_blocker("NO_INDEPENDENT_CAPTURE_PROOF")
            for code in record_blockers:
                add_blocker(code)
            for code in disposition.get("blockers") or []:
                add_blocker(code)
            if not record_blockers and not synthetic and not disposition.get("blockers"):
                add_blocker("EVIDENCE_RECORD_NOT_VERIFIED")
        result["records"].append({
            "evidenceId": evidence_id,
            "status": status,
            "verificationStatus": status,
            "verificationResult": verification_result,
            "verificationMethod": method,
            "verificationContractVersion": values.get(
                "verification_contract_version"),
            "structuralStatus": structural_status,
            "structurallyValid": structural_status == "structurally_valid",
            "independentVerified": independent,
            "verified": independent,
            "verifiedAt": values.get("verified_at"),
            "verifiedSourcePublishedAt": values.get(
                "verified_source_published_at"),
            "importedAt": values.get("imported_at"),
            "observedAt": values.get("observed_at"),
            "actualObservedAt": values.get("actual_observed_at"),
            "providerPublishedAt": values.get("provider_published_at"),
            "sourceIdentity": identity,
            "artifactDigest": digest,
            "captureId": capture_id,
            "providerProof": provider_proof,
            "fixtureOnly": fixture_only,
            "synthetic": synthetic,
            "blockers": list(record_blockers),
            "cutoffBlockers": list(cutoff_blockers),
            "availableAtCutoff": available_at_cutoff,
            "expiredAtCutoff": expired_at_cutoff,
            "retentionExpiresAt": values.get("retention_expires_at"),
            "verificationDisposition": disposition,
        })
    result["blockers"] = blockers
    result["allVerified"] = bool(
        ids and not result["unverifiedRecordIds"]
        and not result["missingRecordIds"]
        and len(result["verifiedRecordIds"]) == len(ids))
    result["verificationStatus"] = (
        "independently_verified" if result["allVerified"]
        else "unverified")
    return result


def _evidence_records_synthetic(db, decision):
    """Inspect linked imported evidence payloads for synthetic fixture markers."""
    status = _linked_evidence_record_status(db, decision)
    return list(status.get("syntheticRecordIds") or [])


def _snapshot_check(db, decision, evidence):
    """Verify the saved forecast snapshot revision remains retained."""
    if db is None:
        return None, None
    has_evidence = bool(evidence)
    has_snapshots = _table_exists(db, "snapshots")
    if not has_evidence and not (
            has_snapshots and decision.get("odds")
            and decision.get("gameInputs")):
        return None, None
    if not has_snapshots and not has_evidence:
        return None, None
    if not (decision.get("leagueId") and decision.get("rosterId")
            and decision.get("forecastIssuedAt")):
        return None, None
    try:
        from . import lock_in
        lock_in._snapshot_for_decision(db, decision)
        return True, None
    except Exception as error:
        code = getattr(error, "code", None)
        if code == "FORECAST_REVISION_EXPIRED":
            return False, "FORECAST_REVISION_EXPIRED"
        return False, f"SNAPSHOT_UNAVAILABLE_OR_MISMATCH:{type(error).__name__}"


def _assertion_details(evidence, decision, authoritative_verified):
    sources = evidence.get("sources") if isinstance(evidence, dict) else None
    sources = sources if isinstance(sources, dict) else {}
    declared_labels = []
    source_label_only = False
    for field, entry in sources.items():
        if not isinstance(entry, dict):
            continue
        declared = entry.get("declared")
        if declared and declared != "user_entered":
            declared_labels.append(f"{field}:{declared}")
        if (entry.get("sourceLabelOnly")
                and entry.get("verificationStatus") == "declared_label_only"):
            source_label_only = True
    if not sources:
        for key in ("scoreSource", "eligibilitySource"):
            value = decision.get(key)
            if value and value not in ("user_entered", "undeclared"):
                declared_labels.append(f"{key}:{value}")
                if value == "sleeper_verified" and not authoritative_verified:
                    source_label_only = True
    assertion_only = bool(
        source_label_only and not authoritative_verified)
    return {
        "assertionOnly": assertion_only,
        "sourceLabelOnly": source_label_only,
        "declaredSourceLabels": sorted(set(declared_labels)),
    }


def evaluate_decision_pre_outcome(decision, *, db=None, as_of=None):
    """Evaluate pre-outcome prospective eligibility from immutable evidence.

    ``as_of`` applies the same historical local cutoff as the lock-in
    decision/evidence resolver: linked source evidence must have been
    imported/verified/retained by that cutoff, current C03 safety downgrades
    still exclude archived authority, and decisions with unknown local
    recording time cannot qualify as authoritative history.
    """
    decision = decision if isinstance(decision, dict) else {}
    cutoff_dt = _parse_ts(as_of) if as_of is not None else None
    if as_of is not None and cutoff_dt is None:
        raise ValueError("asOf must be a timezone-qualified ISO 8601 timestamp")
    evidence = decision.get("evidence")
    evidence = evidence if isinstance(evidence, dict) else {}
    evidence_present = bool(evidence)
    provider_fixture_view = bool(
        not evidence_present and "evidenceClass" in decision)
    classification = evidence.get("classification") or {}
    verification = evidence.get("verification") or {}
    eligibility = evidence.get("prospectiveEligibility") or {}
    claimed = evidence.get("claimed") or {}
    timing = evidence.get("timing") or {}
    actual = evidence.get("actualRecord") or {}
    identity = canonical_identity(decision)

    evidence_class = (
        decision.get("evidenceClass")
        or classification.get("evidenceClass")
        or verification.get("evidenceClass")
    )
    if not evidence_class:
        evidence_class = "legacy_unverified"
    timing_class = (
        decision.get("timingClass")
        or classification.get("timingClass")
        or ("unknown_legacy" if not evidence_present else "retrospective")
    )
    verification_status = (
        decision.get("verificationStatus")
        or verification.get("verificationStatus")
        or classification.get("verificationClass")
        or ("legacy_unverified" if not evidence_present
            else "self_reported_unverified")
    )
    verification_class = (
        decision.get("verificationClass")
        or classification.get("verificationClass")
        or verification.get("verificationClass")
    )
    authoritative_verified = bool(
        decision.get("authoritativeVerified")
        if decision.get("authoritativeVerified") is not None
        else verification.get("authoritativeVerified", False)
    )
    excluded_flag = bool(
        decision.get("excludedFromEvidence")
        if decision.get("excludedFromEvidence") is not None
        else classification.get("excludedFromEvidence", False)
    )
    synthetic_or_excluded, exclusion_reasons = _synthetic_or_excluded(
        decision, evidence, evidence_class)
    linked_evidence_status = _linked_evidence_record_status(
        db, decision, as_of=as_of)
    linked_evidence_ids = linked_evidence_status["recordIds"]
    synthetic_evidence_ids = list(
        linked_evidence_status.get("syntheticRecordIds") or [])
    if synthetic_evidence_ids:
        synthetic_or_excluded = True
        if "synthetic_fixture_record" not in exclusion_reasons:
            exclusion_reasons.append("synthetic_fixture_record")
    linked_records_verified = (
        bool(linked_evidence_status.get("verifiedRecordIds")
             and not linked_evidence_status.get("missingRecordIds")
             and not linked_evidence_status.get("unverifiedRecordIds")
             and linked_evidence_status.get("allVerified"))
        if linked_evidence_ids else None)
    if linked_evidence_ids and not linked_records_verified:
        authoritative_verified = False
    if evidence_class in (
            "independently_verified_contemporaneous",
            "independently_verified_retrospective") and             linked_records_verified is not True:
        authoritative_verified = False
    excluded_flag = excluded_flag or synthetic_or_excluded
    assertion = _assertion_details(
        evidence, decision, authoritative_verified)

    snapshot_verified, snapshot_reason = _snapshot_check(db, decision, evidence)
    action = claimed.get("action")
    if action in (None, "", "unknown"):
        action = decision.get("action")
    action_declared = bool(action not in (None, "", "unknown",
                                          "undeclared"))
    score = claimed.get("scoreToBeat")
    if score is None:
        score = decision.get("scoreToBeat")
    score_value = _finite(score)
    eligible_ids = claimed.get("eligibleGameIds")
    if not isinstance(eligible_ids, list) or not eligible_ids:
        eligible_ids = list(decision.get("gameIds") or [])
    eligible_ids = [str(item) for item in eligible_ids]
    odds = decision.get("odds") if isinstance(decision.get("odds"), dict) else {}
    selected_ids = claimed.get("selectedGameIds")
    if not isinstance(selected_ids, list):
        selected_ids = odds.get("selectedGameIds")
    if not isinstance(selected_ids, list):
        selected_ids = []
    selected_ids = [str(item) for item in selected_ids]
    if not selected_ids and not evidence_present:
        usable_fallback = decision.get("usableGameIds")
        if not isinstance(usable_fallback, list):
            usable_fallback = (decision.get("gameSetCoverage") or {}).get(
                "usableGameIds")
        if isinstance(usable_fallback, list):
            selected_ids = [str(item) for item in usable_fallback]
    forecast = evidence.get("forecast") if isinstance(
        evidence.get("forecast"), dict) else {}
    forecast_ids = forecast.get("forecastIds") or claimed.get("forecastIds") or []
    forecast_map = {}
    if isinstance(forecast_ids, list):
        for entry in forecast_ids:
            if isinstance(entry, dict) and entry.get("gameId"):
                forecast_map[str(entry["gameId"])] = entry.get("forecastId")
    for entry in decision.get("gameInputs") or []:
        if isinstance(entry, dict) and entry.get("gameId"):
            forecast_map.setdefault(
                str(entry["gameId"]), entry.get("forecastId"))
    forecast_complete = bool(
        eligible_ids and all(
            forecast_map.get(gid) not in (None, "")
            for gid in eligible_ids))
    missing_forecast_ids = [
        gid for gid in eligible_ids
        if forecast_map.get(gid) in (None, "")]
    coverage = _odds_coverage(decision)
    coverage_status = (
        coverage.get("status") or coverage.get("coverageStatus")
        or decision.get("coverageStatus"))
    probability_status = (
        coverage.get("probabilityStatus")
        or decision.get("probabilityStatus"))
    usable_ids = coverage.get("usableGameIds")
    if not isinstance(usable_ids, list):
        usable_ids = decision.get("usableGameIds")
    if not isinstance(usable_ids, list):
        usable_ids = []
    omitted_ids = coverage.get("omittedGameIds")
    if not isinstance(omitted_ids, list):
        omitted_ids = decision.get("omittedGameIds") or []
    partial = bool(
        coverage.get("partial", coverage_status == "partial")
        or decision.get("partial"))
    gradeable_coverage = bool(
        selected_ids and coverage_status not in ("unavailable", "empty")
        and probability_status != "unavailable"
        and forecast_complete)

    blockers = []
    advisories = []
    for code in (decision.get("prospectiveBlockers")
                 or eligibility.get("blockers") or []):
        if code and code not in blockers:
            blockers.append(code)
    if cutoff_dt is not None:
        decision_recorded_at = _parse_ts(
            actual.get("recordedAt") or decision.get("recordedAt"))
        if decision_recorded_at is None:
            if "DECISION_RECORDED_AT_UNKNOWN" not in blockers:
                blockers.append("DECISION_RECORDED_AT_UNKNOWN")
            authoritative_verified = False
        elif decision_recorded_at > cutoff_dt:
            if "DECISION_NOT_RECORDED_AT_CUTOFF" not in blockers:
                blockers.append("DECISION_NOT_RECORDED_AT_CUTOFF")
            authoritative_verified = False
        if (decision.get("evidenceRevision") is None
                and decision.get("evidenceAvailability")
                in ("no_evidence_revision_at_cutoff",)):
            if "EVIDENCE_NOT_AVAILABLE_AT_CUTOFF" not in blockers:
                blockers.append("EVIDENCE_NOT_AVAILABLE_AT_CUTOFF")
            authoritative_verified = False
    expects_independent_authority = bool(
        evidence_class in (
            "independently_verified_contemporaneous",
            "independently_verified_retrospective")
        or decision.get("authoritativeVerified")
        or decision.get("authoritativeProspectiveEligible"))
    if expects_independent_authority and linked_evidence_status.get("blockers"):
        for code in linked_evidence_status.get("blockers") or []:
            if code in SAMPLE_BLOCKERS and code not in blockers:
                blockers.append(code)
    if (cutoff_dt is not None
            and linked_evidence_status.get("blockers")
            and evidence_class in (
                "independently_verified_contemporaneous",
                "independently_verified_retrospective")):
        authoritative_verified = False
    if decision.get("evidenceTimingUncertain"):
        if "HISTORICAL_EVIDENCE_TIMING_UNKNOWN" not in blockers:
            blockers.append("HISTORICAL_EVIDENCE_TIMING_UNKNOWN")
        authoritative_verified = False
    if exclusion_reasons:
        for reason in exclusion_reasons:
            if reason == "excluded_fixture":
                code = "EXCLUDED_FIXTURE"
            elif reason == "excluded_scheduled_plan":
                code = "EXCLUDED_SCHEDULED_PLAN"
            else:
                code = "SYNTHETIC_FIXTURE_RECORD"
            if code not in blockers:
                blockers.append(code)
    if evidence_class == "legacy_unverified" or (
            not evidence_present and "evidenceClass" not in decision):
        if "LEGACY_UNVERIFIED_EVIDENCE" not in blockers:
            blockers.append("LEGACY_UNVERIFIED_EVIDENCE")
    if not identity["complete"] and not provider_fixture_view:
        if "MISSING_CANONICAL_IDENTITY" not in blockers:
            blockers.append("MISSING_CANONICAL_IDENTITY")
    if not provider_fixture_view:
        if not action_declared:
            if "ACTION_UNDECLARED" not in blockers:
                blockers.append("ACTION_UNDECLARED")
        if score_value is None:
            if "MISSING_SCORE_TO_BEAT" not in blockers:
                blockers.append("MISSING_SCORE_TO_BEAT")
        if not eligible_ids:
            if "MISSING_ELIGIBLE_GAMES" not in blockers:
                blockers.append("MISSING_ELIGIBLE_GAMES")
        if not forecast_complete:
            if "MISSING_PRE_TIP_FORECAST_ID" not in blockers:
                blockers.append("MISSING_PRE_TIP_FORECAST_ID")
        if not selected_ids:
            if "NO_SELECTED_GAMES" not in blockers:
                blockers.append("NO_SELECTED_GAMES")
        if (coverage_status in ("unavailable", "empty")
                or probability_status == "unavailable"):
            if "GRADING_COVERAGE_UNAVAILABLE" not in blockers:
                blockers.append("GRADING_COVERAGE_UNAVAILABLE")
    if partial:
        advisories.append("PARTIAL_GRADING_COVERAGE")
    if snapshot_verified is False:
        if "SNAPSHOT_UNAVAILABLE_OR_MISMATCH" not in blockers:
            blockers.append("SNAPSHOT_UNAVAILABLE_OR_MISMATCH")
    # Recompute strict timing from immutable evidence when available; preserves
    # exact tipoff/deadline equality as ineligible.
    cutoff_value = (
        timing.get("relevantCutoffAt") or timing.get("cutoffAt")
        or timing.get("cutoff"))
    cutoff_dt = _parse_ts(cutoff_value)
    decision_dt = _parse_ts(
        claimed.get("decisionAt") or decision.get("decisionAt"))
    recorded_dt = _parse_ts(
        actual.get("recordedAt") or decision.get("recordedAt"))
    forecast_dt = _parse_ts(
        forecast.get("snapshotIssuedAt")
        or decision.get("forecastIssuedAt"))
    if evidence_present or cutoff_value is not None:
        if cutoff_dt is None:
            if "MISSING_RELEVANT_CUTOFF" not in blockers:
                blockers.append("MISSING_RELEVANT_CUTOFF")
        else:
            if decision_dt is not None and decision_dt >= cutoff_dt:
                if "CLAIMED_AT_OR_AFTER_RELEVANT_CUTOFF" not in blockers:
                    blockers.append("CLAIMED_AT_OR_AFTER_RELEVANT_CUTOFF")
            if (recorded_dt is not None and recorded_dt >= cutoff_dt
                    and not authoritative_verified):
                if "RECORDED_AT_OR_AFTER_RELEVANT_CUTOFF" not in blockers:
                    blockers.append("RECORDED_AT_OR_AFTER_RELEVANT_CUTOFF")
    if decision_dt is not None and recorded_dt is not None:
        if decision_dt > recorded_dt and not (
                actual.get("claimTimeExempt")
                or (synthetic_or_excluded
                    and actual.get("caseKind") in
                    ("fixture", "scheduled_plan"))):
            if "CLAIMED_DECISION_AFTER_ACTUAL_RECORD" not in blockers:
                blockers.append("CLAIMED_DECISION_AFTER_ACTUAL_RECORD")
    if forecast_dt is not None and decision_dt is not None:
        if forecast_dt > decision_dt:
            if "FORECAST_ISSUED_AFTER_DECISION" not in blockers:
                blockers.append("FORECAST_ISSUED_AFTER_DECISION")
    if forecast_dt is not None and cutoff_dt is not None:
        if forecast_dt >= cutoff_dt:
            if "FORECAST_ISSUED_AT_OR_AFTER_RELEVANT_CUTOFF" not in blockers:
                blockers.append("FORECAST_ISSUED_AT_OR_AFTER_RELEVANT_CUTOFF")
    # Evidence observation timing for verified contemporaneous decisions.
    records = evidence.get("evidenceRecords") or []
    if evidence_present and authoritative_verified and cutoff_dt is not None:
        observed_times = []
        for record in records:
            if isinstance(record, dict) and record.get("verified"):
                raw_observed = (
                    record.get("verifiedSourcePublishedAt")
                    or record.get("observedAt"))
                parsed = _parse_ts(raw_observed)
                if parsed is not None:
                    observed_times.append(parsed)
        if not observed_times and linked_evidence_ids:
            for item in linked_evidence_status.get("records") or []:
                if not isinstance(item, dict) or not item.get("verified"):
                    continue
                parsed = _parse_ts(
                    item.get("verifiedSourcePublishedAt")
                    or item.get("observedAt"))
                if parsed is not None:
                    observed_times.append(parsed)
        if observed_times and not all(obs < cutoff_dt for obs in observed_times):
            if "EVIDENCE_OBSERVED_AT_OR_AFTER_RELEVANT_CUTOFF" not in blockers:
                blockers.append("EVIDENCE_OBSERVED_AT_OR_AFTER_RELEVANT_CUTOFF")

    # Prospective categories (mutually exclusive detailed provenance).
    independent_evidence_effective = bool(
        evidence_class in (
            "independently_verified_contemporaneous",
            "independently_verified_retrospective")
        and authoritative_verified
        and (linked_records_verified is not False))
    if "excluded_scheduled_plan" in exclusion_reasons:
        category = "excluded_scheduled_plan"
    elif synthetic_or_excluded:
        category = "excluded_fixture"
    elif evidence_class == "legacy_unverified" or (
            not evidence_present and evidence_class == "legacy_unverified"):
        category = "legacy_unverified"
    elif evidence_class == "independently_verified_contemporaneous":
        if independent_evidence_effective:
            category = "independently_verified_contemporaneous"
        elif timing_class == "contemporaneous":
            category = "contemporaneous_local"
        else:
            category = ("assertion_only" if assertion["assertionOnly"]
                        else "retrospective_local")
    elif evidence_class == "contemporaneous_local":
        # Local pre-cutoff records remain contemporaneous local even when a
        # declared source label is self-reported; assertionOnly records the
        # unverified declaration separately and they never become authoritative.
        category = "contemporaneous_local"
    elif evidence_class == "independently_verified_retrospective":
        if independent_evidence_effective:
            category = ("assertion_only" if assertion["assertionOnly"]
                        else "independently_verified_retrospective")
        else:
            category = ("assertion_only" if assertion["assertionOnly"]
                        else "retrospective_local")
    elif evidence_class == "retrospective_local":
        category = ("assertion_only" if assertion["assertionOnly"]
                    else "retrospective_local")
    elif evidence_class.startswith("excluded_"):
        category = "excluded_fixture"
    else:
        category = "legacy_unverified"
    if category in ("excluded_scheduled_plan", "excluded_fixture"):
        sample_group = "excluded_fixture_or_plan"
    elif category == "legacy_unverified":
        sample_group = "legacy_unverified"
    elif category == "independently_verified_contemporaneous":
        sample_group = "authoritative_independently_verified"
    elif category == "contemporaneous_local":
        sample_group = "contemporaneous_local_self_reported"
    elif category == "assertion_only":
        sample_group = "assertion_only_unverified"
    else:
        sample_group = "retrospective"

    # Verification blockers are kept separate from timing/structural
    # blockers: a contemporaneous local record is still gradeable/reportable
    # while remaining non-authoritative.
    verification_blockers = []
    if (not synthetic_or_excluded
            and category not in (
                "independently_verified_contemporaneous",
                "legacy_unverified")
            and verification_status in (
                "self_reported_unverified",
                "partially_verified_authoritative")):
        verification_blockers.append("SELF_REPORTED_UNVERIFIED")
        if verification_status == "partially_verified_authoritative":
            verification_blockers.append("PARTIAL_AUTHORITATIVE_VERIFICATION")
    if (not synthetic_or_excluded
            and evidence_class == "independently_verified_contemporaneous"
            and (not authoritative_verified or category !=
                 "independently_verified_contemporaneous")):
        verification_blockers.append("AUTHORITATIVE_EVIDENCE_MISSING")
    if linked_evidence_ids and not linked_records_verified:
        for code in (linked_evidence_status.get("blockers")
                     or ["EVIDENCE_RECORD_NOT_VERIFIED"]):
            verification_blockers.append(code)
        if "EVIDENCE_RECORD_NOT_VERIFIED" not in verification_blockers and \
                linked_evidence_status.get("unverifiedRecordIds"):
            verification_blockers.append("EVIDENCE_RECORD_NOT_VERIFIED")
    elif linked_evidence_ids and linked_evidence_status.get("unverifiedRecordIds"):
        # Earlier self-reported/claim-only links remain visible in the linked
        # record disposition but cannot block a later independently verified
        # correction that satisfies the release contract.
        pass
    if assertion["assertionOnly"]:
        verification_blockers.append("ASSERTION_ONLY_SOURCE_LABEL")
    if authoritative_verified and category == "independently_verified_contemporaneous" \
            and linked_records_verified is not False:
        verification_blockers = []
    verification_blockers = list(dict.fromkeys(verification_blockers))

    if provider_fixture_view:
        pre_outcome_eligible = bool(
            not synthetic_or_excluded
            and decision.get("prospectiveEligible")
            and category in ("independently_verified_contemporaneous",
                             "contemporaneous_local"))
        authoritative_pre_outcome_eligible = bool(
            pre_outcome_eligible
            and decision.get("authoritativeProspectiveEligible")
            and category == "independently_verified_contemporaneous"
            and authoritative_verified)
    else:
        pre_outcome_eligible = bool(
            not synthetic_or_excluded
            and category in ("independently_verified_contemporaneous",
                             "contemporaneous_local")
            and timing_class == "contemporaneous"
            and not blockers)
        authoritative_pre_outcome_eligible = bool(
            pre_outcome_eligible
            and category == "independently_verified_contemporaneous"
            and authoritative_verified
            and (linked_records_verified is not False)
            and verification_status == "independently_verified"
            and snapshot_verified is not False
            and gradeable_coverage
            and not verification_blockers)
    if authoritative_pre_outcome_eligible and not selected_ids:
        authoritative_pre_outcome_eligible = False
    if authoritative_pre_outcome_eligible and "NO_SELECTED_GAMES" in blockers:
        authoritative_pre_outcome_eligible = False

    blocking_reasons = [code for code in blockers
                        if code in SAMPLE_BLOCKERS]
    authoritative_blockers = list(dict.fromkeys(
        blocking_reasons + verification_blockers))
    return {
        "decisionId": decision.get("decisionId"),
        "leagueId": identity["leagueId"],
        "rosterId": identity["rosterId"],
        "playerId": identity["playerId"],
        "week": identity["matchupWeek"],
        "season": identity["season"],
        "matchupId": identity["matchupId"],
        "decisionAt": decision.get("decisionAt"),
        "recordedAt": decision.get("recordedAt"),
        "deadline": decision.get("deadline"),
        "forecastIssuedAt": decision.get("forecastIssuedAt"),
        "scoreToBeat": score_value,
        "action": action,
        "scoringVersion": decision.get("scoringVersion"),
        "modelVersion": decision.get("modelVersion"),
        "scheduleVersion": decision.get("scheduleVersion"),
        "caseKind": actual.get("caseKind") or decision.get("caseKind"),
        "caseLabel": actual.get("caseLabel") or decision.get("caseLabel"),
        "evidencePayloadPresent": evidence_present,
        "evidenceClass": evidence_class,
        "timingClass": timing_class,
        "verificationStatus": verification_status,
        "verificationClass": verification_class,
        "authoritativeVerified": authoritative_verified,
        "independentSourceVerified": bool(
            authoritative_verified and independent_evidence_effective),
        "evidenceRecordVerification": linked_evidence_status,
        "evidenceVerificationMethod": (
            (decision.get("evidenceVerificationMethod")
             or verification.get("verificationMethod")
             or verification.get("method"))
            if authoritative_verified else None),
        "evidenceSourceIdentity": (
            (decision.get("evidenceSourceIdentity")
             or verification.get("sourceIdentity"))
            if authoritative_verified else None),
        "evidenceArtifactDigest": (
            (decision.get("evidenceArtifactDigest")
             or verification.get("artifactDigest"))
            if authoritative_verified else None),
        "evidenceVerificationBlockers": list(verification_blockers),
        "evidenceStructuralStatus": (
            decision.get("evidenceStructuralStatus")
            or ((linked_evidence_status.get("records") or [{}])[0].get(
                "structuralStatus"))),
        "evidenceVerificationResult": (
            decision.get("evidenceVerificationResult")
            or ((linked_evidence_status.get("records") or [{}])[0].get(
                "verificationResult"))),
        "evidenceCaptureId": (
            decision.get("evidenceCaptureId")
            or ((linked_evidence_status.get("records") or [{}])[0].get(
                "captureId"))),
        "evidenceFixtureOnly": bool(
            decision.get("evidenceFixtureOnly")
            or linked_evidence_status.get("fixtureOnlyRecordIds")),
        "excludedFromEvidence": excluded_flag,
        "exclusionReasons": exclusion_reasons,
        "syntheticEvidenceIds": synthetic_evidence_ids,
        "selfReported": bool(
            verification_class == "self_reported"
            or verification_status == "self_reported_unverified"
            or (linked_evidence_ids and not linked_records_verified)),
        "assertionOnly": assertion["assertionOnly"],
        "sourceLabelOnly": assertion["sourceLabelOnly"],
        "declaredSourceLabels": assertion["declaredSourceLabels"],
        "syntheticOrExcluded": synthetic_or_excluded,
        "prospectiveCategory": category,
        "sampleGroup": sample_group,
        "prospectiveBlockerCodes": blockers,
        "blockingReasons": blocking_reasons,
        "verificationBlockers": verification_blockers,
        "authoritativeBlockers": authoritative_blockers,
        "advisories": list(dict.fromkeys(advisories)),
        "preOutcomeEligible": pre_outcome_eligible,
        "authoritativePreOutcomeEligible": authoritative_pre_outcome_eligible,
        "prospectiveEligible": bool(
            decision.get("prospectiveEligible")
            if decision.get("prospectiveEligible") is not None
            else eligibility.get("eligible", pre_outcome_eligible)),
        "authoritativeProspectiveEligible": bool(
            (decision.get("authoritativeProspectiveEligible")
             if decision.get("authoritativeProspectiveEligible") is not None
             else eligibility.get("authoritativeEligible",
                                  authoritative_pre_outcome_eligible))
            and authoritative_verified
            and not (linked_evidence_ids and not linked_records_verified)),
        "snapshotVerified": snapshot_verified,
        "snapshotReason": snapshot_reason,
        "canonicalIdentity": identity,
        "groupKey": identity["groupKey"],
        "eventWeekKey": identity["eventWeekKey"],
        "playerGameKeys": identity["playerGameKeys"],
        "eventGameKeys": identity["eventGameKeys"],
        "scoringConfigurationKey": identity["scoringConfigurationKey"],
        "gradingCoverage": {
            "eligibleGameIds": eligible_ids,
            "selectedGameIds": selected_ids,
            "usableGameIds": [str(item) for item in usable_ids],
            "omittedGameIds": [str(item) for item in omitted_ids],
            "forecastComplete": forecast_complete,
            "missingForecastGameIds": missing_forecast_ids,
            "coverageStatus": coverage_status,
            "probabilityStatus": probability_status,
            "partial": partial,
            "gradeable": gradeable_coverage,
            "actionDeclared": action_declared,
            "scoreToBeat": score_value,
        },
        "_decision": decision,
    }


def evaluate_outcome(payload, pre):
    """Classify the graded outcome state for one decision payload."""
    result = {
        "gradeStatus": None,
        "reason": None,
        "reasonCodes": [],
        "outcomeState": "not_finalized",
        "outcomeAuthoritative": False,
        "authoritativeGrade": False,
        "prospectiveGradeable": bool(pre.get("preOutcomeEligible")),
        "pending": False,
        "provisional": False,
        "unknownOutcome": False,
        "excludedOutcome": False,
        "blocked": False,
        "outcomeError": None,
        "weeklyGradeStatus": None,
        "weeklyReason": None,
        "weeklyBeat": None,
        "realizedBestFpts": None,
        "weeklyPrediction": None,
    }
    if not isinstance(payload, dict):
        return result
    if payload.get("_blocked") or payload.get("outcomeError"):
        code = payload.get("outcomeError") or payload.get("reason")
        result.update({
            "gradeStatus": "blocked",
            "reason": code,
            "reasonCodes": [code],
            "outcomeState": "blocked",
            "blocked": True,
            "outcomeError": code,
            "prospectiveGradeable": False,
        })
        return result
    grade_status = payload.get("gradeStatus")
    reason = payload.get("reason")
    weekly = payload.get("weekly") if isinstance(
        payload.get("weekly"), dict) else {}
    games = payload.get("games") if isinstance(payload.get("games"), list) else []
    summary = payload.get("outcomeEvidenceSummary")
    if not isinstance(summary, dict):
        summary = payload.get("scoringEvidenceSummary")
    if not isinstance(summary, dict):
        summary = {}
    result.update({
        "gradeStatus": grade_status,
        "reason": reason,
        "reasonCodes": list(payload.get("reasonCodes") or []),
        "weeklyGradeStatus": weekly.get("gradeStatus", grade_status),
        "weeklyReason": weekly.get("reason", reason),
        "weeklyBeat": weekly.get("beat"),
        "realizedBestFpts": weekly.get("realizedBestFpts"),
        "weeklyPrediction": weekly.get("pBeatsScoreIfPlaysSelectedGames"),
    })
    if grade_status == "graded":
        per_game_auth = True
        for game in games:
            if not isinstance(game, dict):
                continue
            if not game.get("selectedForOdds"):
                continue
            if game.get("outcomeAuthoritative") is False:
                per_game_auth = False
            availability = game.get("gradeAvailability")
            if availability in ("provisional_summary_only",
                                "unavailable_scoring_evidence",
                                "pending_unknown_incomplete",
                                "pending_missing_final"):
                per_game_auth = False
            result_state = game.get("resultState")
            if result_state not in (None, "verified_played"):
                per_game_auth = False
            scoring_status = game.get("scoringStatus")
            if scoring_status not in (None, "verified_complete"):
                per_game_auth = False
            if game.get("decisionAfterTipoff") or game.get("forecastAfterTipoff"):
                per_game_auth = False
        if summary and summary.get("allPlayedAuthoritative") is False:
            per_game_auth = False
        if pre.get("syntheticOrExcluded") or pre.get("snapshotVerified") is False:
            authoritative = False
        else:
            authoritative = bool(per_game_auth)
        result["outcomeAuthoritative"] = authoritative
        if authoritative:
            result["outcomeState"] = "graded_authoritative"
            result["authoritativeGrade"] = bool(
                pre.get("authoritativePreOutcomeEligible")
                and authoritative)
        else:
            result["outcomeState"] = "graded_non_authoritative_scoring"
        result["prospectiveGradeable"] = bool(
            pre.get("preOutcomeEligible")
            and pre.get("snapshotVerified") is not False)
    elif grade_status == "pending":
        result["pending"] = True
        if reason in ("scoring_provisional", "pending_scoring_evidence"):
            state = "pending_provisional"
            result["provisional"] = True
        elif reason == "scoring_unavailable":
            state = "pending_unavailable_scoring"
            result["provisional"] = True
        elif reason == "pending_final":
            states = {game.get("resultState") for game in games
                      if isinstance(game, dict)}
            if states & {"unknown_incomplete", "corrupt_contradictory"}:
                state = "pending_unknown_or_incomplete"
                result["unknownOutcome"] = True
            else:
                state = "pending_missing_final"
                result["unknownOutcome"] = True
        elif reason == "reschedule_pending_verification":
            state = "pending_reschedule_verification"
            result["unknownOutcome"] = True
        else:
            state = "pending_other"
            result["unknownOutcome"] = True
        result["outcomeState"] = state
        result["prospectiveGradeable"] = bool(
            pre.get("preOutcomeEligible")
            and pre.get("snapshotVerified") is not False)
    elif grade_status == "excluded":
        result["excludedOutcome"] = True
        result["outcomeState"] = f"excluded_outcome:{reason}"
        result["prospectiveGradeable"] = False
    elif grade_status == "blocked":
        result["blocked"] = True
        result["outcomeState"] = "blocked"
        result["prospectiveGradeable"] = False
    return result


def _single_game_authoritative(entry):
    if not isinstance(entry, dict):
        return False
    if entry.get("gradeStatus") != "graded":
        return False
    if entry.get("graded") is False:
        return False
    if entry.get("outcomeAuthoritative") is False:
        return False
    if entry.get("resultState") not in (None, "verified_played"):
        return False
    if entry.get("scoringStatus") not in (None, "verified_complete"):
        return False
    if entry.get("gradeAvailability") not in (None, "authoritative"):
        return False
    return True


def analyze_decisions(decisions, *, db=None, extra_results=None,
                      requirements=None, as_of=None):
    """Analyze decisions, deduplicate canonically and compute sample reports.

    Returns ``{"rows": [...], "summary": {...}}``.  ``extra_results`` maps a
    decision ID to an outcome payload (used by replay grading); otherwise any
    ``latestResult`` on the decision is consumed.  With ``as_of``, decisions
    whose local recordedAt is after the cutoff are excluded and linked
    evidence/cutoff safety is evaluated at the same cutoff.
    """
    requirements = dict(requirements or DEFAULT_REQUIREMENTS)
    cutoff_dt = _parse_ts(as_of) if as_of is not None else None
    if as_of is not None and cutoff_dt is None:
        raise ValueError("asOf must be a timezone-qualified ISO 8601 timestamp")
    rows = []
    for info in decisions or []:
        if not isinstance(info, dict):
            continue
        if cutoff_dt is not None:
            recorded_dt = _parse_ts(
                (info.get("currentSafety") or {}).get("decisionRecordedAt")
                if isinstance(info.get("currentSafety"), dict) else None)
            if recorded_dt is None:
                recorded_dt = _parse_ts(info.get("recordedAt"))
            if recorded_dt is not None and recorded_dt > cutoff_dt:
                continue
        pre = evaluate_decision_pre_outcome(info, db=db, as_of=as_of)
        decision_id = str(info.get("decisionId"))
        if extra_results is not None and decision_id in extra_results:
            payload = extra_results.get(decision_id)
            payload_source = "replay_graded"
        else:
            payload = info.get("latestResult")
            payload_source = "stored_latest_result"
        outcome = evaluate_outcome(payload, pre)
        row = {
            **pre,
            **outcome,
            "outcomePayloadSource": payload_source,
            "decisionId": decision_id,
            "primaryForPlayerWeek": False,
            "duplicatePlayerWeek": False,
            "representativeForGroup": False,
            "duplicateReasons": [],
            "primaryForEventWeek": False,
            "duplicateEventWeek": False,
            "primaryForPlayerGameOutcome": {},
            "duplicatePlayerGameOutcome": False,
            "singleGameOutcomeKeys": [],
            "authoritativeWeeklyPrimary": False,
            "authoritativeSingleGamePrimaryKeys": [],
            "hasWeeklyOutcome": bool(
                (outcome.get("weeklyGradeStatus") or "graded") == "graded"),
            "_decision": info,
            "_payload": payload,
        }
        rows.append(row)

    # 1. Canonical player-week decision groups (frozen selection rule).
    groups = defaultdict(list)
    for row in rows:
        groups[row["groupKey"]].append(row)
    duplicates = []
    for key in sorted(groups):
        items = sorted(groups[key], key=decision_sort_key)
        representative = items[0]
        representative["primaryForPlayerWeek"] = True
        representative["representativeForGroup"] = True
        for extra in items[1:]:
            extra["duplicatePlayerWeek"] = True
            extra["duplicateReasons"].append("duplicate_player_week_decision")
            if (extra.get("scoringConfigurationKey")
                    != representative.get("scoringConfigurationKey")):
                extra["duplicateReasons"].append(
                    "duplicate_player_week_different_scoring_configuration")
            duplicates.append({
                "decisionId": extra["decisionId"],
                "groupKey": key,
                "selectedDecisionId": representative["decisionId"],
                "reason": "duplicate_player_week_decision",
                "pinnedTo": representative["decisionId"],
                "selectedSortKey": list(decision_sort_key(representative)),
                "duplicateSortKey": list(decision_sort_key(extra)),
            })
    representatives = [row for row in rows if row["primaryForPlayerWeek"]]

    # 2. Underlying weekly outcomes: one per canonical event-week key across
    # roster records (eventWeekKey excludes roster).
    event_groups = defaultdict(list)
    for row in representatives:
        event_groups[row["eventWeekKey"]].append(row)
    roster_duplicates = []
    for key in sorted(event_groups):
        items = sorted(event_groups[key], key=decision_sort_key)
        primary = items[0]
        primary["primaryForEventWeek"] = True
        for extra in items[1:]:
            extra["duplicateEventWeek"] = True
            reason = (
                "duplicate_roster_player_week_outcome"
                if extra["groupKey"] != primary["groupKey"]
                else "duplicate_event_week_outcome")
            extra["duplicateReasons"].append(reason)
            roster_duplicates.append({
                "decisionId": extra["decisionId"],
                "groupKey": extra["groupKey"],
                "selectedDecisionId": primary["decisionId"],
                "reason": reason,
                "eventWeekKey": key,
            })

    # 3. Underlying player-game single outcomes: one per canonical event-game
    # key across repeated revisions/roster records.
    game_primaries = {}
    game_duplicate_rows = []
    # Only canonical player-week group representatives contribute underlying
    # outcomes; non-representative revisions are already deduplicated above.
    for row in sorted(representatives, key=decision_sort_key):
        payload = row.get("_payload")
        games = payload.get("singleGame") if isinstance(payload, dict) else None
        if not isinstance(games, list) or not games:
            continue
        decision = row.get("_decision") or {}
        event_keys = row.get("eventGameKeys") or {}
        for entry in games:
            if not isinstance(entry, dict):
                continue
            game_id = str(entry.get("gameId"))
            event_key = event_keys.get(game_id) or (
                "li_eg_" + _sha256_canonical({
                    "leagueId": row.get("leagueId"),
                    "season": row.get("season"),
                    "matchupId": row.get("matchupId"),
                    "matchupWeek": row.get("week"),
                    "playerId": row.get("playerId"),
                    "gameId": game_id,
                })[:24])
            if game_id not in row["playerGameKeys"]:
                row["playerGameKeys"][game_id] = "li_pg_" + _sha256_canonical({
                    "leagueId": row.get("leagueId"),
                    "rosterId": row.get("rosterId"),
                    "season": row.get("season"),
                    "matchupId": row.get("matchupId"),
                    "matchupWeek": row.get("week"),
                    "playerId": row.get("playerId"),
                    "gameId": game_id,
                })[:24]
            graded_entry = bool(
                entry.get("graded")
                or entry.get("gradeStatus") == "graded")
            primary = game_primaries.get(event_key)
            if primary is None:
                game_primaries[event_key] = {
                    "decisionId": row["decisionId"],
                    "eventGameKey": event_key,
                    "gameId": game_id,
                    "sortKey": list(decision_sort_key(row)),
                    "row": row,
                    "entry": entry,
                    "graded": graded_entry,
                }
                row["primaryForPlayerGameOutcome"][game_id] = True
                row["singleGameOutcomeKeys"].append(event_key)
            else:
                if graded_entry or primary.get("graded"):
                    row["duplicatePlayerGameOutcome"] = True
                    if "duplicate_player_game_outcome" not in row["duplicateReasons"]:
                        row["duplicateReasons"].append(
                            "duplicate_player_game_outcome")
                    game_duplicate_rows.append({
                        "decisionId": row["decisionId"],
                        "gameId": game_id,
                        "eventGameKey": event_key,
                        "selectedDecisionId": primary["decisionId"],
                        "reason": "duplicate_player_game_outcome",
                    })
                row["primaryForPlayerGameOutcome"][game_id] = False
                row["singleGameOutcomeKeys"].append(event_key)
    # Annotate singleGame entries in payloads with canonical keys and primacy.
    for row in rows:
        payload = row.get("_payload")
        games = payload.get("singleGame") if isinstance(payload, dict) else None
        if not isinstance(games, list):
            continue
        for entry in games:
            if not isinstance(entry, dict):
                continue
            game_id = str(entry.get("gameId"))
            event_key = (row.get("eventGameKeys") or {}).get(game_id)
            if not event_key:
                continue
            primary = game_primaries.get(event_key)
            entry["canonicalEventGameKey"] = event_key
            entry["canonicalPlayerGameKey"] = (
                row.get("playerGameKeys") or {}).get(game_id)
            entry["primaryForPlayerGameOutcome"] = bool(
                primary and primary["decisionId"] == row["decisionId"])
            entry["duplicatePlayerGameOutcome"] = bool(
                primary and primary["decisionId"] != row["decisionId"])

    # Authoritative weekly event sample: event primary + authoritative
    # pre-outcome eligibility + authoritative graded outcome.
    authoritative_weekly = []
    for row in representatives:
        if not row.get("primaryForEventWeek"):
            continue
        if not row.get("authoritativePreOutcomeEligible"):
            continue
        if row.get("outcomeState") != "graded_authoritative":
            continue
        if not row.get("authoritativeGrade"):
            continue
        if row.get("snapshotVerified") is False:
            continue
        row["authoritativeWeeklyPrimary"] = True
        authoritative_weekly.append(row)

    # Authoritative single-game cases: primary per underlying event-game key
    # and authoritative row/outcome.
    authoritative_single = []
    for event_key, primary in sorted(game_primaries.items()):
        row = primary["row"]
        entry = primary["entry"]
        if not (row.get("authoritativePreOutcomeEligible")
                and row.get("outcomeState") == "graded_authoritative"
                and row.get("authoritativeGrade")):
            continue
        if not _single_game_authoritative(entry):
            continue
        if entry.get("primaryForPlayerGameOutcome") is False:
            continue
        row["authoritativeSingleGamePrimaryKeys"].append(event_key)
        authoritative_single.append({
            "decisionId": row["decisionId"],
            "gameId": primary["gameId"],
            "eventGameKey": event_key,
            "eventWeekKey": row["eventWeekKey"],
            "playerId": row["playerId"],
            "leagueId": row["leagueId"],
            "week": row["week"],
        })

    for row in rows:
        reasons = []
        if row.get("syntheticOrExcluded"):
            reasons.append("excluded_fixture_or_synthetic")
        if row.get("duplicatePlayerWeek"):
            reasons.append("duplicate_player_week_decision")
        elif not row.get("authoritativePreOutcomeEligible"):
            if row.get("prospectiveCategory") != "independently_verified_contemporaneous":
                reasons.append(
                    f"non_authoritative_provenance:{row.get('prospectiveCategory')}")
            else:
                for code in row.get("authoritativeBlockers") or []:
                    reasons.append(f"blocker:{code}")
        if (row.get("authoritativePreOutcomeEligible")
                and not row.get("primaryForEventWeek")
                and row.get("duplicateEventWeek")):
            reasons.append("duplicate_roster_player_week_outcome")
        if (row.get("prospectiveCategory")
                == "independently_verified_contemporaneous"
                and row.get("outcomeState") != "graded_authoritative"):
            reasons.append(f"outcome:{row.get('outcomeState')}")
        row["authoritativeSampleMember"] = bool(
            row.get("authoritativeWeeklyPrimary")
            or row.get("authoritativeSingleGamePrimaryKeys"))
        row["authoritativeSampleExclusionReasons"] = list(dict.fromkeys(reasons))

    # ----- Reports ------------------------------------------------------
    all_category_counts = Counter(row["prospectiveCategory"] for row in rows)
    rep_category_counts = Counter(
        row["prospectiveCategory"] for row in representatives)
    group_counts = Counter(row["sampleGroup"] for row in rows)
    rep_group_counts = Counter(row["sampleGroup"] for row in representatives)
    outcome_counts = Counter(row["outcomeState"] for row in representatives)
    all_outcome_counts = Counter(row["outcomeState"] for row in rows)
    blocker_counts = Counter()
    rep_blocker_counts = Counter()
    for row in rows:
        for code in row.get("blockingReasons") or []:
            blocker_counts[code] += 1
    for row in representatives:
        for code in row.get("blockingReasons") or []:
            rep_blocker_counts[code] += 1
    verification_blocker_counts = Counter()
    for row in rows:
        for code in row.get("verificationBlockers") or []:
            verification_blocker_counts[code] += 1
    duplicate_reason_counts = Counter()
    for row in rows:
        for reason in row.get("duplicateReasons") or []:
            duplicate_reason_counts[reason] += 1

    def group_stats(items):
        return {
            "totalDecisions": len(items),
            "distinctDecisions": sum(
                1 for row in items if row.get("primaryForPlayerWeek")),
            "preOutcomeEligible": sum(
                1 for row in items if row.get("preOutcomeEligible")),
            "authoritativePreOutcomeEligible": sum(
                1 for row in items if row.get("authoritativePreOutcomeEligible")),
            "snapshotVerified": sum(
                1 for row in items if row.get("snapshotVerified") is True),
            "assertionOnly": sum(
                1 for row in items if row.get("assertionOnly")),
            "gradedAuthoritative": sum(
                1 for row in items if row.get("authoritativeGrade")),
            "pending": sum(1 for row in items if row.get("pending")),
            "provisional": sum(1 for row in items if row.get("provisional")),
            "unknown": sum(1 for row in items if row.get("unknownOutcome")),
            "excludedOutcome": sum(
                1 for row in items if row.get("excludedOutcome")),
            "blocked": sum(1 for row in items if row.get("blocked")),
            "syntheticOrExcluded": sum(
                1 for row in items if row.get("syntheticOrExcluded")),
        }

    sample_group_reports = {}
    for group in SAMPLE_GROUPS:
        items = [row for row in rows if row["sampleGroup"] == group]
        stats = group_stats(items)
        stats["prospectiveCategories"] = dict(sorted(Counter(
            row["prospectiveCategory"] for row in items).items()))
        sample_group_reports[group] = stats

    weeks = sorted({str(row.get("week")) for row in authoritative_weekly})
    players = {str(row.get("playerId")) for row in authoritative_weekly}
    blocks = sorted({
        "|".join(str(value) for value in (
            row.get("leagueId"), row.get("season"),
            row.get("matchupId"), row.get("week")))
        for row in authoritative_weekly
    })
    distinct_weekly_events = sorted({
        row.get("eventWeekKey") for row in authoritative_weekly})
    distinct_single_keys = sorted({
        item["eventGameKey"] for item in authoritative_single})
    # Reported (non-authoritative) canonical sample: all provenance groups,
    # deduplicated by the same frozen group/event/game identity so old callers
    # still see truthful total counts without inflating across duplicates.
    reported_weekly = []
    for row in representatives:
        if not row.get("primaryForEventWeek"):
            continue
        if (row.get("weeklyGradeStatus") or row.get("gradeStatus")) != "graded":
            continue
        reported_weekly.append(row)
    reported_weekly_events = sorted({
        row.get("eventWeekKey") for row in reported_weekly})
    reported_weeks = sorted({
        str(row.get("week")) for row in reported_weekly})
    reported_players = {
        str(row.get("playerId")) for row in reported_weekly}
    reported_single_keys = sorted({
        key for key, primary in game_primaries.items()
        if primary.get("graded")})
    reported_brier = []
    for row in reported_weekly:
        prediction = row.get("weeklyPrediction")
        outcome = row.get("weeklyBeat")
        if prediction is None or outcome is None:
            continue
        reported_brier.append(
            (float(prediction) - (1.0 if outcome else 0.0)) ** 2)
    authoritative_brier = []
    for row in authoritative_weekly:
        prediction = row.get("weeklyPrediction")
        outcome = row.get("weeklyBeat")
        if prediction is None or outcome is None:
            continue
        authoritative_brier.append(
            (float(prediction) - (1.0 if outcome else 0.0)) ** 2)
    pending_rows = [row for row in representatives
                    if row.get("pending") or row.get("provisional")]
    gradeable_rows = [row for row in representatives
                      if row.get("prospectiveGradeable")]
    gradeable_weekly_keys = sorted({
        row.get("eventWeekKey") for row in gradeable_rows
        if row.get("primaryForEventWeek")})
    gradeable_row_ids = {id(row) for row in gradeable_rows}
    gradeable_single_keys = sorted({
        key for key, primary in game_primaries.items()
        if id(primary.get("row")) in gradeable_row_ids
        and isinstance(primary.get("entry"), dict)
        and (_single_game_authoritative(primary.get("entry"))
             or primary["entry"].get("gradeStatus") == "pending")})
    gradeable_blocks = sorted({
        "|".join(str(value) for value in (
            row.get("leagueId"), row.get("season"),
            row.get("matchupId"), row.get("week")))
        for row in gradeable_rows
    })
    sufficient = bool(
        len(distinct_weekly_events) >= requirements["matchedWeeklyEvents"]
        and len(players) >= requirements["distinctPlayers"]
        and len(weeks) >= requirements["independentWeeks"]
        and len(distinct_single_keys) >= requirements["singleGameGraded"])
    sample_blockers = []
    if not authoritative_weekly:
        if not rows:
            sample_blockers.append("NO_REAL_RECORDED_DECISIONS")
        else:
            sample_blockers.append(
                "NO_AUTHORITATIVE_VERIFIED_CONTEMPORANEOUS_DECISIONS")
    if not sufficient:
        sample_blockers.append(PROSPECTIVE_BLOCKER)
    if len(distinct_weekly_events) < requirements["matchedWeeklyEvents"]:
        sample_blockers.append("INSUFFICIENT_PROSPECTIVE_WEEKLY_EVENTS")
    if len(players) < requirements["distinctPlayers"]:
        sample_blockers.append("INSUFFICIENT_PROSPECTIVE_DISTINCT_PLAYERS")
    if len(weeks) < requirements["independentWeeks"]:
        sample_blockers.append("INSUFFICIENT_PROSPECTIVE_INDEPENDENT_WEEKS")
    if len(distinct_single_keys) < requirements["singleGameGraded"]:
        sample_blockers.append("INSUFFICIENT_PROSPECTIVE_SINGLE_GAME")
    outcome_error_counts = Counter(
        str(row.get("outcomeError")) for row in representatives
        if row.get("outcomeError"))
    for code in sorted(outcome_error_counts):
        if code not in sample_blockers:
            sample_blockers.append(code)
    sample_blockers = list(dict.fromkeys(sample_blockers))

    total = len(rows)
    distinct = len(representatives)
    verified_contemporaneous = sum(
        1 for row in rows
        if row["prospectiveCategory"] == "independently_verified_contemporaneous"
        and not row.get("syntheticOrExcluded"))
    verified_distinct = sum(
        1 for row in representatives
        if row["prospectiveCategory"] == "independently_verified_contemporaneous"
        and not row.get("syntheticOrExcluded"))
    pre_outcome_auth = sum(
        1 for row in rows if row.get("authoritativePreOutcomeEligible"))
    pre_outcome_auth_distinct = sum(
        1 for row in representatives
        if row.get("authoritativePreOutcomeEligible"))
    assertion_only_total = sum(1 for row in rows if row.get("assertionOnly"))
    assertion_only_distinct = sum(
        1 for row in representatives if row.get("assertionOnly"))
    synthetic_total = sum(
        1 for row in rows if row.get("syntheticOrExcluded"))
    self_reported_total = sum(
        1 for row in rows
        if row.get("selfReported") or row.get("assertionOnly"))

    authoritative_sample = {
        "distinctDecisions": sum(
            1 for row in authoritative_weekly
            if row.get("authoritativeWeeklyPrimary")),
        "distinctWeeklyEvents": len(distinct_weekly_events),
        "distinctPlayers": len(players),
        "distinctWeeks": weeks,
        "distinctWeekCount": len(weeks),
        "distinctBlocks": len(blocks),
        "blocks": blocks,
        "distinctSingleGameCases": len(distinct_single_keys),
        "gradedWeeklyEvents": [
            {
                "decisionId": row["decisionId"],
                "eventWeekKey": row["eventWeekKey"],
                "groupKey": row["groupKey"],
                "leagueId": row["leagueId"],
                "rosterId": row["rosterId"],
                "season": row["season"],
                "matchupId": row["matchupId"],
                "playerId": row["playerId"],
                "week": row["week"],
                "decisionAt": row["decisionAt"],
                "recordedAt": row["recordedAt"],
                "evidenceClass": row["evidenceClass"],
                "scoringVersion": row["scoringVersion"],
                "weeklyBeat": row["weeklyBeat"],
                "realizedBestFpts": row["realizedBestFpts"],
            }
            for row in authoritative_weekly
        ],
        "singleGameCases": authoritative_single[:200],
        "brierReference": (
            float(sum(authoritative_brier) / len(authoritative_brier))
            if authoritative_brier else None),
        "sufficient": sufficient,
        "required": requirements,
        "blocker": None if sufficient else PROSPECTIVE_BLOCKER,
        "blockers": sample_blockers,
        "syntheticIncluded": False,
        "note": (
            "Only distinct independently verified contemporaneous real "
            "decisions with verified pre-outcome eligibility and authoritative "
            "graded outcomes count; retrospective, self-reported, assertion-only, "
            "fixture/synthetic and legacy rows are excluded."
        ),
    }
    verified_coverage = {
        "totalDecisionClaims": total,
        "totalDecisions": total,
        "distinctCanonicalGroups": distinct,
        "verifiedContemporaneousDecisions": verified_contemporaneous,
        "verifiedContemporaneousDistinctDecisions": verified_distinct,
        "authoritativePreOutcomeEligibleDecisions": pre_outcome_auth,
        "authoritativePreOutcomeEligibleDistinctDecisions": pre_outcome_auth_distinct,
        "authoritativeGradedDistinctWeeklyEvents": len(distinct_weekly_events),
        "authoritativeGradedDistinctSingleGameCases": len(distinct_single_keys),
        "verifiedDecisionRate": (
            round(verified_distinct / distinct, 6) if distinct else None),
        "verifiedClaimRate": (
            round(verified_contemporaneous / total, 6) if total else None),
        "assertionOnlyDecisions": assertion_only_total,
        "assertionOnlyDistinctDecisions": assertion_only_distinct,
        "selfReportedOrAssertionOnlyDecisions": self_reported_total,
        "syntheticOrFixtureDecisions": synthetic_total,
        "trueVerifiedCoverage": {
            "totalDecisions": total,
            "distinctDecisions": distinct,
            "verifiedContemporaneous": verified_contemporaneous,
            "preOutcomeAuthoritativeEligible": pre_outcome_auth,
            "gradeableDistinctDecisions": len(gradeable_rows),
            "authoritativeGradedWeeklyEvents": len(distinct_weekly_events),
            "authoritativeGradedSingleGameCases": len(distinct_single_keys),
            "verifiedFractionOfClaims": (
                round(pre_outcome_auth / total, 6) if total else 0.0),
        },
    }
    linked_record_verified_counts = Counter()
    linked_record_unverified_counts = Counter()
    for row in rows:
        status = row.get("evidenceRecordVerification") or {}
        if isinstance(status, dict):
            if status.get("verifiedRecordIds"):
                linked_record_verified_counts[row["decisionId"]] += len(
                    status.get("verifiedRecordIds") or [])
            if status.get("unverifiedRecordIds"):
                linked_record_unverified_counts[row["decisionId"]] += len(
                    status.get("unverifiedRecordIds") or [])
    summary = {
        "version": PROSPECTIVE_SAMPLE_VERSION,
        "contractVersion": PROSPECTIVE_CONTRACT_VERSION,
        "eligibilityVersion": "lock-in-prospective-eligibility-2",
        "evidenceVerificationContractVersion":
            EVIDENCE_VERIFICATION_CONTRACT_VERSION,
        "selectionRule": {
            "version": SELECTION_RULE_VERSION,
            "rule": SELECTION_RULE,
            "groupBasis": "league_roster_season_matchup_player",
            "eventBasis": "league_season_matchup_week_player",
            "gameBasis": "league_season_matchup_week_player_game",
            "sortKeys": ["decisionAt", "recordedAt", "decisionId"],
            "excludedClasses": ["excluded_fixture", "excluded_scheduled_plan"],
            "frozen": True,
        },
        "requirements": requirements,
        "totalClaims": total,
        "totalDecisions": total,
        "distinctCanonicalGroups": distinct,
        "distinctDecisions": distinct,
        "duplicateDecisionCount": total - distinct,
        "duplicatePlayerWeekCount": total - distinct,
        "duplicateEventWeekOutcomeCount": len(roster_duplicates),
        "duplicatePlayerGameOutcomeCount": len(game_duplicate_rows),
        "duplicateReasons": dict(sorted(duplicate_reason_counts.items())),
        "duplicates": duplicates,
        "eventWeekDuplicates": roster_duplicates,
        "playerGameDuplicates": game_duplicate_rows[:200],
        "provenanceCounts": {
            key: all_category_counts.get(key, 0)
            for key in PROSPECTIVE_CATEGORIES
        },
        "representativeProvenanceCounts": {
            key: rep_category_counts.get(key, 0)
            for key in PROSPECTIVE_CATEGORIES
        },
        "sampleGroupCounts": {
            key: group_counts.get(key, 0) for key in SAMPLE_GROUPS
        },
        "representativeSampleGroupCounts": {
            key: rep_group_counts.get(key, 0) for key in SAMPLE_GROUPS
        },
        "sampleGroups": sample_group_reports,
        "assertionOnly": {
            "totalDecisions": assertion_only_total,
            "distinctDecisions": assertion_only_distinct,
            "authoritativeDecisions": 0,
            "byCategory": dict(sorted(Counter(
                row["prospectiveCategory"] for row in rows
                if row.get("assertionOnly")).items())),
            "note": (
                "Declared sleeper_verified labels without imported "
                "authoritative evidence are assertion-only and never count as "
                "verified."
            ),
        },
        "preOutcomeEligibility": {
            "preOutcomeEligibleDecisions": sum(
                1 for row in rows if row.get("preOutcomeEligible")),
            "preOutcomeEligibleDistinctDecisions": sum(
                1 for row in representatives if row.get("preOutcomeEligible")),
            "authoritativePreOutcomeEligibleDecisions": pre_outcome_auth,
            "authoritativePreOutcomeEligibleDistinctDecisions":
                pre_outcome_auth_distinct,
            "snapshotVerifiedDecisions": sum(
                1 for row in rows if row.get("snapshotVerified") is True),
            "snapshotUnverifiedDecisions": sum(
                1 for row in rows if row.get("snapshotVerified") is False),
            "gradingCoverageCompleteDecisions": sum(
                1 for row in rows
                if (row.get("gradingCoverage") or {}).get("gradeable")),
            "declaredActionDecisions": sum(
                1 for row in rows
                if (row.get("gradingCoverage") or {}).get("actionDeclared")),
            "blockerCounts": dict(sorted(blocker_counts.items())),
            "representativeBlockerCounts": dict(sorted(rep_blocker_counts.items())),
            "verificationBlockerCounts": dict(sorted(
                verification_blocker_counts.items())),
        },
        "outcomeCounts": dict(sorted(outcome_counts.items())),
        "allRowOutcomeCounts": dict(sorted(all_outcome_counts.items())),
        "outcomeErrorCounts": dict(sorted(outcome_error_counts.items())),
        "gradeable": {
            "distinctDecisions": len(gradeable_rows),
            "distinctCases": len(gradeable_weekly_keys) + len(gradeable_single_keys),
            "distinctWeeklyCases": len(gradeable_weekly_keys),
            "distinctSingleGameCases": len(gradeable_single_keys),
            "distinctBlocks": len(gradeable_blocks),
            "blocks": gradeable_blocks,
            "pending": sum(1 for row in representatives if row.get("pending")),
            "provisional": sum(
                1 for row in representatives if row.get("provisional")),
            "unknown": sum(
                1 for row in representatives if row.get("unknownOutcome")),
            "gradedAuthoritative": sum(
                1 for row in representatives if row.get("authoritativeGrade")),
            "blocked": sum(1 for row in representatives if row.get("blocked")),
            "rows": [
                {
                    "decisionId": row["decisionId"],
                    "prospectiveCategory": row["prospectiveCategory"],
                    "outcomeState": row["outcomeState"],
                    "gradeStatus": row["gradeStatus"],
                    "reason": row["reason"],
                }
                for row in pending_rows[:100]
            ],
        },
        "reportedSample": {
            "distinctWeeklyEvents": len(reported_weekly_events),
            "distinctPlayers": len(reported_players),
            "distinctWeeks": reported_weeks,
            "distinctWeekCount": len(reported_weeks),
            "distinctSingleGameCases": len(reported_single_keys),
            "brierReference": (
                float(sum(reported_brier) / len(reported_brier))
                if reported_brier else None),
            "gradeStatusCounts": dict(sorted(Counter(
                str(row.get("gradeStatus"))
                for row in representatives).items())),
            "note": ("All provenance groups reported for visibility; counts "
                     "are canonically deduplicated but never satisfy the "
                     "authoritative prospective gate."),
        },
        "authoritativeSample": authoritative_sample,
        "sample": {
            "sufficient": sufficient,
            "required": requirements,
            "blocker": None if sufficient else PROSPECTIVE_BLOCKER,
            "blockers": sample_blockers,
            "authoritative": {
                "distinctWeeklyEvents": len(distinct_weekly_events),
                "distinctPlayers": len(players),
                "distinctWeeks": len(weeks),
                "distinctBlocks": len(blocks),
                "distinctSingleGameCases": len(distinct_single_keys),
                "sufficient": sufficient,
            },
            "note": (
                "Only distinct independently verified contemporaneous real "
                "Lock-In decisions with verified snapshots, declared action/"
                "score/eligible games, grading coverage and authoritative graded "
                "outcomes count toward this sample; synthetic/retrospective/"
                "self-reported rows never satisfy the gate."
            ),
        },
        "verifiedCoverage": verified_coverage,
        "evidenceRecordVerification": {
            "verifiedLinkedRecords": sum(linked_record_verified_counts.values()),
            "unverifiedLinkedRecords": sum(linked_record_unverified_counts.values()),
            "decisionsWithVerifiedLinkedRecords": len(
                linked_record_verified_counts),
            "decisionsWithUnverifiedLinkedRecords": len(
                linked_record_unverified_counts),
        },
        "blockers": sample_blockers,
        "notes": [
            "Claimed decision time and actual local record time remain independent.",
            "Source labels supplied at record time are declarations only.",
            "Repeated/revised decisions and roster duplicates share one underlying outcome.",
        ],
    }
    return {"rows": rows, "summary": summary}


def public_decision_sample(row):
    """Compact prospective annotation attached to a listed decision."""
    if not isinstance(row, dict):
        return None
    return {
        "version": PROSPECTIVE_SAMPLE_VERSION,
        "prospectiveCategory": row.get("prospectiveCategory"),
        "sampleGroup": row.get("sampleGroup"),
        "evidenceClass": row.get("evidenceClass"),
        "timingClass": row.get("timingClass"),
        "verificationStatus": row.get("verificationStatus"),
        "authoritativeVerified": row.get("authoritativeVerified"),
        "independentSourceVerified": row.get("independentSourceVerified"),
        "evidenceRecordVerification": row.get("evidenceRecordVerification"),
        "evidenceVerificationMethod": row.get("evidenceVerificationMethod"),
        "evidenceSourceIdentity": row.get("evidenceSourceIdentity"),
        "evidenceArtifactDigest": row.get("evidenceArtifactDigest"),
        "evidenceVerificationBlockers": list(
            row.get("evidenceVerificationBlockers") or []),
        "excludedFromEvidence": row.get("excludedFromEvidence"),
        "assertionOnly": row.get("assertionOnly"),
        "sourceLabelOnly": row.get("sourceLabelOnly"),
        "syntheticOrExcluded": row.get("syntheticOrExcluded"),
        "selfReported": row.get("selfReported"),
        "preOutcomeEligible": row.get("preOutcomeEligible"),
        "authoritativePreOutcomeEligible":
            row.get("authoritativePreOutcomeEligible"),
        "prospectiveEligible": row.get("prospectiveEligible"),
        "authoritativeProspectiveEligible":
            row.get("authoritativeProspectiveEligible"),
        "blockers": list(row.get("prospectiveBlockerCodes") or []),
        "blockingReasons": list(row.get("blockingReasons") or []),
        "verificationBlockers": list(row.get("verificationBlockers") or []),
        "authoritativeBlockers": list(row.get("authoritativeBlockers") or []),
        "advisories": list(row.get("advisories") or []),
        "snapshotVerified": row.get("snapshotVerified"),
        "snapshotReason": row.get("snapshotReason"),
        "canonicalIdentity": {
            key: row["canonicalIdentity"].get(key)
            for key in (
                "leagueId", "rosterId", "season", "matchupId", "matchupWeek",
                "playerId", "gameIds", "groupKey", "eventWeekKey",
                "scoringConfigurationKey", "complete")
        } if isinstance(row.get("canonicalIdentity"), dict) else None,
        "gradingCoverage": row.get("gradingCoverage"),
        "outcomeState": row.get("outcomeState"),
        "gradeStatus": row.get("gradeStatus"),
        "reason": row.get("reason"),
        "outcomeAuthoritative": row.get("outcomeAuthoritative"),
        "authoritativeGrade": row.get("authoritativeGrade"),
        "prospectiveGradeable": row.get("prospectiveGradeable"),
        "pending": row.get("pending"),
        "provisional": row.get("provisional"),
        "unknownOutcome": row.get("unknownOutcome"),
        "excludedOutcome": row.get("excludedOutcome"),
        "blocked": row.get("blocked"),
        "primaryForPlayerWeek": row.get("primaryForPlayerWeek"),
        "duplicatePlayerWeek": row.get("duplicatePlayerWeek"),
        "duplicateReasons": list(row.get("duplicateReasons") or []),
        "primaryForEventWeek": row.get("primaryForEventWeek"),
        "duplicateEventWeek": row.get("duplicateEventWeek"),
        "primaryForPlayerGameOutcome":
            dict(row.get("primaryForPlayerGameOutcome") or {}),
        "duplicatePlayerGameOutcome": row.get("duplicatePlayerGameOutcome"),
        "authoritativeWeeklyPrimary": row.get("authoritativeWeeklyPrimary"),
        "authoritativeSampleMember": row.get("authoritativeSampleMember"),
        "authoritativeSampleExclusionReasons": list(
            row.get("authoritativeSampleExclusionReasons") or []),
    }


def annotate_decisions(decisions, *, db=None, requirements=None, as_of=None):
    """Return ``(annotated_decisions, summary)`` for lock_in/list consumers."""
    analysis = analyze_decisions(
        decisions, db=db, requirements=requirements, as_of=as_of)
    rows_by_id = {row["decisionId"]: row for row in analysis["rows"]}
    annotated = []
    for info in decisions or []:
        if not isinstance(info, dict):
            continue
        copy = dict(info)
        row = rows_by_id.get(str(info.get("decisionId")))
        if row is not None:
            copy["prospectiveSample"] = public_decision_sample(row)
        annotated.append(copy)
    return annotated, analysis["summary"]


def summarize_decisions(decisions, *, db=None, requirements=None, as_of=None):
    return analyze_decisions(
        decisions, db=db, requirements=requirements, as_of=as_of)["summary"]

def add_to_lock_in_summary(summary, prospective_summary):
    """Attach the A18c prospective sample contract to a Lock-In summary dict.

    Keeps all pre-existing keys/values and extends A18a's ``evidenceProvenance``
    block additively when present (fresh/legacy summaries without it still get
    the full ``prospectiveSample`` contract).
    """
    if not isinstance(summary, dict) or not isinstance(prospective_summary, dict):
        return summary
    prospective = prospective_summary
    summary["prospectiveSample"] = prospective
    prov = summary.get("evidenceProvenance")
    if isinstance(prov, dict):
        auth = prospective.get("authoritativeSample") or {}
        prov.update({
            "prospectiveSampleVersion": prospective.get("version"),
            "preOutcomeEligibleDecisions": (
                prospective.get("preOutcomeEligibility") or {}).get(
                    "preOutcomeEligibleDecisions"),
            "authoritativePreOutcomeEligibleDecisions": (
                prospective.get("preOutcomeEligibility") or {}).get(
                    "authoritativePreOutcomeEligibleDecisions"),
            "assertionOnlyDecisions": (
                prospective.get("assertionOnly") or {}).get("totalDecisions"),
            "syntheticOrFixtureDecisions": (
                prospective.get("verifiedCoverage") or {}).get(
                    "syntheticOrFixtureDecisions"),
            "duplicateRosterOutcomeCount": prospective.get(
                "duplicateEventWeekOutcomeCount"),
            "duplicatePlayerGameOutcomeCount": prospective.get(
                "duplicatePlayerGameOutcomeCount"),
            "authoritativeSampleSufficient": auth.get("sufficient"),
            "authoritativeSampleWeeklyEvents": auth.get("distinctWeeklyEvents"),
            "trueVerifiedCoverage": (
                prospective.get("verifiedCoverage") or {}).get(
                    "trueVerifiedCoverage"),
            "prospectiveSampleBlockers": prospective.get("blockers") or [],
            "prospectiveCategoryCounts": prospective.get("provenanceCounts") or {},
            "representativeProspectiveCategoryCounts": prospective.get(
                "representativeProvenanceCounts") or {},
        })
    return summary

