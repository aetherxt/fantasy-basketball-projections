"""Independent release evidence resolution and load-time verification (D10b).

A lead calibration artifact may change the deployed selection only when an
independent resolver resolves the exact retained fit ledger identity exported
by D10a and the exact retained holdout evidence (matched saved distributions
and verified finals).  The frozen holdout metrics, outcome/game coverage,
verified lead timing, fit/holdout disjointness and blockwise paired
uncertainty are recomputed from the resolved holdout cases and bound to the
immutable release record.  Archived release records without this verified
evidence chain remain readable for diagnostics but never deploy.

No database schema migration is used; the release record remains an immutable
``inputs`` row written by :func:`lead_calibration.release_artifact`.
"""
from __future__ import annotations

import copy
import math
from datetime import date, datetime, timezone

from . import lead_fit_evidence as evidence

RELEASE_EVIDENCE_VERSION = "lead-release-evidence-1"
RELEASE_EVIDENCE_METHOD = "matched_saved_distributions_and_finals_v1"
FIT_LEDGER_VERIFICATION_VERSION = "d10a-validated-fit-ledger-1"

_REQUIRED_GATE_PROVENANCE = (
    "authoritativeSavedProspectiveHoldout",
    "untouchedHoldout",
    "fitCutoffStrictlyBeforeHoldout",
    "artifactKeysAndCutoffValid",
    "noTuningOnHoldout",
    "task5CorrectedReplayHarness",
)
_FIT_IDENTITY_KEYS = (
    "ledgerVerification",
    "fitLedgerVerification",
    "validatedLedgerIdentity",
    "fitLedgerIdentity",
    "fitVerification",
    "verification",
    "identity",
)
_EMBEDDED_FIT_IDENTITY_KEYS = (
    "fitLedgerVerification",
    "ledgerVerification",
    "validatedLedgerIdentity",
    "fitLedgerIdentity",
    "fitVerification",
    "sourceVerification",
)
_METRIC_TOLERANCE = 1e-5
_COVERAGE_TOLERANCE = 1e-6


class ReleaseEvidenceError(ValueError):
    """Raised when release evidence cannot be independently resolved."""


def _lc():
    from . import lead_calibration as lc
    return lc


def _digest(value):
    return _lc()._digest(value)


def _first_value(mapping, keys):
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        value = mapping.get(key)
        if value is not None and value != "":
            return value
    return None


def _full_dt(value, label):
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ReleaseEvidenceError(f"{label} is required")
    if isinstance(value, date) and not isinstance(value, datetime):
        raise ReleaseEvidenceError(f"{label} requires a full timezone-qualified timestamp")
    if isinstance(value, str) and len(value.strip()) == 10:
        raise ReleaseEvidenceError(f"{label} requires a full timezone-qualified timestamp")
    try:
        parsed = evidence.parse_timestamp(value, label)
    except ValueError as error:
        raise ReleaseEvidenceError(str(error)) from error
    if parsed is None:
        raise ReleaseEvidenceError(f"{label} is required")
    return parsed


def _full_iso(value, label):
    return _full_dt(value, label).isoformat()


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReleaseEvidenceError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ReleaseEvidenceError(f"{label} must be a finite number")
    return number


def _normalize_resolver_identity(result):
    raw = _first_value(
        result, ("resolver", "resolvedBy", "resolverIdentity", "verifier",
                 "independentVerifier"))
    if raw is None:
        raise ReleaseEvidenceError("release evidence resolver identity required")
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ReleaseEvidenceError("release evidence resolver identity required")
        return {"id": text, "name": text}
    if not isinstance(raw, dict):
        raise ReleaseEvidenceError("release evidence resolver identity must be a mapping or string")
    identity = _first_value(raw, ("id", "name", "resolver", "resolverId",
                                  "verifiedBy", "verifier"))
    if not isinstance(identity, str) or not identity.strip():
        raise ReleaseEvidenceError("release evidence resolver identity required")
    normalized = {"id": identity.strip(), "name": identity.strip()}
    for key in ("kind", "version", "implementation", "sourceKind"):
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            normalized[key] = value.strip()
    return normalized


def _reject_markers(document, label):
    markers = _lc()._fixture_markers(document, _path=label)
    if markers:
        raise ReleaseEvidenceError(
            f"resolved release evidence contains fixture/diagnostic markers: {markers[0]}")


def _normalize_source_resolution(resolved, source_summary, resolved_at):
    if not isinstance(resolved, dict):
        raise ReleaseEvidenceError("resolved release source identity missing")
    _reject_markers(resolved, "resolvedSource")
    if resolved.get("verified") is not True:
        raise ReleaseEvidenceError("resolved release source is not verified")
    source_id = _first_value(
        resolved, ("sourceId", "holdoutId", "evidenceId", "sourceManifestId"))
    if not isinstance(source_id, str) or not source_id.strip():
        raise ReleaseEvidenceError("resolved release source identity missing")
    if str(source_id) != str(source_summary.get("sourceId")):
        raise ReleaseEvidenceError("resolved release source id does not match source evidence")
    manifest_sha = _first_value(
        resolved, ("sourceManifestSha256", "manifestSha256", "sourceSha256",
                   "manifestDigest", "digest"))
    if not lc_is_sha(manifest_sha) or str(manifest_sha).lower() != str(
            source_summary.get("manifestSha256") or "").lower():
        raise ReleaseEvidenceError("resolved release source digest does not match source evidence")
    source_kind = _first_value(
        resolved, ("sourceKind", "kind", "evidenceType", "sourceType"))
    if not isinstance(source_kind, str) or not source_kind.strip():
        raise ReleaseEvidenceError("resolved release source kind required")
    if str(source_kind) != str(source_summary.get("sourceKind")):
        raise ReleaseEvidenceError("resolved release source kind does not match source evidence")
    verified_by = _first_value(
        resolved, ("verifiedBy", "independentVerifier", "verifier",
                   "verificationSource"))
    if not isinstance(verified_by, str) or not verified_by.strip():
        raise ReleaseEvidenceError("resolved release source verifier required")
    expected_verified_by = source_summary.get("verifiedBy")
    if (isinstance(expected_verified_by, str) and expected_verified_by.strip()
            and verified_by.strip() != expected_verified_by.strip()):
        raise ReleaseEvidenceError("resolved release source verifier does not match source evidence")
    verified_at = _full_dt(
        _first_value(resolved, ("verifiedAt", "observedAt", "resolvedAt",
                                "maxAvailability", "availableAt")),
        "resolvedSource.verifiedAt")
    evidence_verified_at = _full_dt(source_summary.get("verifiedAt"),
                                    "sourceEvidence.verifiedAt")
    if verified_at != evidence_verified_at:
        raise ReleaseEvidenceError("resolved release source verification time mismatch")
    if verified_at > resolved_at:
        raise ReleaseEvidenceError("resolved release source verification after resolution time")
    evidence_kind = resolved.get("evidenceKind")
    if isinstance(evidence_kind, str):
        low = evidence_kind.strip().lower()
        if any(token in low for token in _lc()._FIXTURE_MARKER_TOKENS):
            raise ReleaseEvidenceError("resolved release source evidence kind is fixture-like")
    return {
        "sourceId": source_id.strip(),
        "sourceKind": source_kind.strip(),
        "manifestSha256": str(manifest_sha).lower(),
        "verified": True,
        "verifiedBy": verified_by.strip(),
        "verifiedAt": verified_at.isoformat(),
        "recordSha256": source_summary.get("sha256"),
    }


def lc_is_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdefABCDEF" for character in value)


def _resolved_cases_from_fit_document(document):
    if isinstance(document, list):
        return document
    if not isinstance(document, dict):
        return None
    for key in ("eligibleCases", "cases", "fitCases", "rows", "members",
                "authoritativeEntries", "entries"):
        value = document.get(key)
        if isinstance(value, list):
            return value
    return None


def _fit_case_membership(cases):
    """Canonical membership summary for a fit ledger case list."""
    lc = _lc()
    outcomes = set()
    aliases = set()
    pairs = set()
    forecast_ids = set()
    entry_hashes = set()
    buckets = {key: 0 for key in lc.BUCKET_BY_KEY}
    rows = 0
    for case in cases or []:
        if not isinstance(case, dict):
            continue
        if case.get("usable") is False:
            continue
        rows += 1
        declared = _first_value(case, ("outcomeKey", "outcomeId", "outcome_key"))
        if declared is not None:
            aliases.add(str(declared))
        player = _first_value(case, ("playerId", "player", "player_id"))
        game = _first_value(case, ("gameId", "game", "game_id"))
        model = case.get("modelVersion")
        scoring = case.get("scoringVersion")
        league = _first_value(case, ("league", "leagueId")) or ""
        if player is not None or game is not None:
            canonical = evidence.canonical_outcome_key(
                league, player, game, scoring, model)
            outcomes.add(canonical)
            pairs.add((str(player), str(game)))
        if declared is not None:
            outcomes.add(str(declared))
        for key in ("forecastRevisionId", "forecastId"):
            value = case.get(key)
            if value not in (None, ""):
                forecast_ids.add(str(value))
        for key in ("entryHash", "caseId"):
            value = case.get(key)
            if value not in (None, ""):
                entry_hashes.add(str(value))
        bucket = case.get("bucket") or case.get("leadBucket")
        if bucket in buckets:
            buckets[bucket] += 1
    return {
        "rows": rows,
        "uniqueOutcomes": len(outcomes),
        "outcomeKeys": outcomes,
        "outcomeAliases": aliases,
        "playerGamePairs": pairs,
        "forecastIds": forecast_ids,
        "entryHashes": entry_hashes,
        "buckets": buckets,
    }


def _identity_verification_payload(document):
    if not isinstance(document, dict):
        return None
    for key in ("verification", "ledgerVerification", "d10aVerification"):
        value = document.get(key)
        if isinstance(value, dict):
            return value
    return None


def _identity_is_verified(document):
    if not isinstance(document, dict):
        return False
    if document.get("verified") is True:
        return True
    payload = _identity_verification_payload(document)
    return isinstance(payload, dict) and payload.get("verified") is True


def _identity_hash(document, label):
    """Verify an exported D10a ``identityHash`` over the identity core."""
    if not isinstance(document, dict):
        return None
    for key in ("identityHash", "identitySha256"):
        value = document.get(key)
        if value is None:
            continue
        if not lc_is_sha(value):
            raise ReleaseEvidenceError(f"{label} identity hash invalid")
        core = {item: content for item, content in document.items()
                if item != key}
        if evidence.digest(core) != str(value).lower():
            raise ReleaseEvidenceError(f"{label} identity hash mismatch")
        return str(value).lower()
    return None


def _fit_identity_raw_documents(resolved_fit, explicit):
    documents = []
    if isinstance(explicit, dict):
        documents.append(("fit_ledger_verification", explicit))
    if isinstance(resolved_fit, dict):
        for key in _FIT_IDENTITY_KEYS:
            value = resolved_fit.get(key)
            if isinstance(value, dict):
                documents.append((f"resolvedFit.{key}", value))
        documents.append(("resolvedFit", resolved_fit))
    return documents


def _fit_identity_document(resolved_fit, explicit):
    """Collect a D10a validated ledger identity from resolver/explicit/parent."""
    documents = []
    for label, document in _fit_identity_raw_documents(resolved_fit, explicit):
        documents.append((label, document))
        payload = _identity_verification_payload(document)
        if isinstance(payload, dict):
            documents.append((f"{label}.verification", payload))
    merged = {}
    source_of = {}
    for label, document in documents:
        for key, value in document.items():
            if key in _FIT_IDENTITY_KEYS and isinstance(value, dict):
                continue
            if value is None:
                continue
            if key in ("cases", "entries", "authoritativeEntries", "fitLedger",
                       "ledger", "files", "members"):
                continue
            if key == "sourceId" and label.endswith(".verification"):
                # Nested D10a verification.sourceId identifies the ledger
                # verifier rather than the holdout source record.
                if "verifiedBy" not in merged:
                    merged["verifiedBy"] = value
                    source_of["verifiedBy"] = label
                continue
            if key in merged and _lc()._canonical(merged[key]) != _lc()._canonical(value):
                # Explicit/nested verifier identities may carry extra metadata;
                # conflicting core identity fields fail closed.
                core = {"verified", "ledgerHash", "artifactVersion",
                        "artifactSha256", "ledgerDocumentSha256",
                        "ledgerSha256", "fitLedgerSha256",
                        "sourceId", "sourceManifestSha256"}
                if key in core:
                    raise ReleaseEvidenceError(
                        f"conflicting resolved fit ledger identity field: {key}")
                continue
            merged[key] = value
            source_of[key] = label
    return merged


def _validate_fit_resolution(resolved_fit, explicit_identity, artifact,
                             artifact_sha, fit_summary, source_summary,
                             release_dt, resolved_at, model_version,
                             scoring_version):
    if not isinstance(resolved_fit, dict):
        raise ReleaseEvidenceError("resolved fit ledger evidence missing")
    _reject_markers(resolved_fit, "resolvedFit")
    identity = _fit_identity_document(resolved_fit, explicit_identity)
    if identity.get("verified") is not True or not _identity_is_verified(resolved_fit):
        raise ReleaseEvidenceError("validated fit ledger identity required (D10a)")
    if resolved_fit.get("verified") is False:
        raise ReleaseEvidenceError("resolved fit ledger is not verified")
    for key in ("holdoutAuthority", "holdoutVerified"):
        if identity.get(key) is True or resolved_fit.get(key) is True:
            raise ReleaseEvidenceError(
                "resolved fit ledger identity claims holdout authority")

    fit_manifest = artifact.get("fitManifest") if isinstance(
        artifact.get("fitManifest"), dict) else {}
    compact_ledger = artifact.get("ledger") if isinstance(
        artifact.get("ledger"), dict) else {}
    artifact_identity_hashes = set()
    manifest_identity_hash = fit_manifest.get("validatedLedgerIdentityHash")
    if manifest_identity_hash is not None:
        if not lc_is_sha(manifest_identity_hash):
            raise ReleaseEvidenceError(
                "artifact validated ledger identity hash invalid")
        artifact_identity_hashes.add(str(manifest_identity_hash).lower())
    for container in (artifact, fit_manifest, compact_ledger):
        if not isinstance(container, dict):
            continue
        for key in _EMBEDDED_FIT_IDENTITY_KEYS:
            embedded = container.get(key)
            if isinstance(embedded, dict):
                embedded_hash = _identity_hash(embedded, f"artifact {key}")
                if embedded_hash is not None:
                    artifact_identity_hashes.add(embedded_hash)
    resolved_identity_hash = None
    for label, document in _fit_identity_raw_documents(resolved_fit, explicit_identity):
        document_hash = _identity_hash(document, label)
        if document_hash is None:
            continue
        if resolved_identity_hash is not None and resolved_identity_hash != document_hash:
            raise ReleaseEvidenceError(
                "conflicting resolved fit ledger identity hashes")
        resolved_identity_hash = document_hash
    if resolved_identity_hash is not None:
        if not artifact_identity_hashes:
            raise ReleaseEvidenceError(
                "resolved fit ledger identity hash is not bound by the stored artifact")
        if resolved_identity_hash not in artifact_identity_hashes:
            raise ReleaseEvidenceError(
                "resolved fit ledger identity hash does not match stored artifact")
    elif artifact_identity_hashes:
        raise ReleaseEvidenceError(
            "stored artifact validated ledger identity is not confirmed by resolved fit")
    expected_ledger_hash = (fit_manifest.get("ledgerHash")
                            or compact_ledger.get("ledgerHash"))
    if not isinstance(expected_ledger_hash, str) or not expected_ledger_hash:
        expected_ledger_hash = identity.get("ledgerHash")
    if not isinstance(expected_ledger_hash, str) or not expected_ledger_hash:
        raise ReleaseEvidenceError("artifact fit ledger hash missing for validation")
    identity_ledger_hash = _first_value(
        identity, ("ledgerHash", "fitLedgerHash", "validatedLedgerHash"))
    if identity_ledger_hash != expected_ledger_hash:
        raise ReleaseEvidenceError("resolved fit ledger hash does not match artifact")

    artifact_version = _first_value(
        identity, ("artifactVersion", "calibrationVersion"))
    if artifact_version is not None and str(artifact_version) != str(
            artifact.get("calibrationVersion")):
        raise ReleaseEvidenceError("resolved fit artifact version mismatch")
    if artifact_version is None:
        artifact_version = artifact.get("calibrationVersion")
    identity_sha = _first_value(
        identity, ("artifactSha256", "artifactDigest", "artifactHash"))
    if identity_sha is not None and str(identity_sha).lower() != artifact_sha:
        raise ReleaseEvidenceError("resolved fit artifact digest mismatch")
    if identity_sha is None:
        # A D10a validated ledger identity binds the ledger rather than the
        # artifact record; it must still be bound by the stored artifact's
        # validated ledger identity hash.
        if (resolved_identity_hash is None
                or resolved_identity_hash not in artifact_identity_hashes):
            raise ReleaseEvidenceError("resolved fit artifact digest required")
    for key, expected in (("modelVersion", model_version),
                          ("scoringVersion", scoring_version)):
        value = identity.get(key)
        if value is not None and str(value) != str(expected):
            raise ReleaseEvidenceError(f"resolved fit {key} mismatch")

    verification_version = _first_value(
        identity, ("verificationVersion", "contractVersion", "identityVersion",
                   "fitLedgerVerificationVersion"))
    if verification_version is None:
        verification_version = FIT_LEDGER_VERIFICATION_VERSION

    verified_by = _first_value(
        identity, ("resolvedBy", "verifiedBy", "resolver", "independentVerifier",
                   "verifier"))
    if isinstance(verified_by, dict):
        verified_by = _first_value(verified_by, ("id", "name", "resolver"))
    if not isinstance(verified_by, str) or not verified_by.strip():
        raise ReleaseEvidenceError("resolved fit ledger verifier identity required")
    verified_at = _full_dt(
        _first_value(identity, ("verifiedAt", "resolvedAt", "validatedAt")),
        "resolvedFit.verifiedAt")
    if verified_at > release_dt:
        raise ReleaseEvidenceError("resolved fit ledger verification after release cutoff")
    if verified_at > resolved_at:
        raise ReleaseEvidenceError("resolved fit ledger verification after resolution time")

    for key in ("sourceId",):
        value = identity.get(key)
        if value is not None and str(value) != str(source_summary.get("sourceId")):
            raise ReleaseEvidenceError("resolved fit source id mismatch")
    for key in ("sourceManifestSha256", "manifestSha256"):
        value = identity.get(key)
        if value is not None and str(value).lower() != str(
                source_summary.get("manifestSha256") or "").lower():
            raise ReleaseEvidenceError("resolved fit source digest mismatch")

    ledger_document_sha = _first_value(
        identity, ("ledgerDocumentSha256", "fitLedgerSha256", "ledgerSha256",
                   "ledgerDigest"))
    if ledger_document_sha is not None:
        if not lc_is_sha(ledger_document_sha) or str(
                ledger_document_sha).lower() != str(fit_summary.get("sha256") or "").lower():
            raise ReleaseEvidenceError("resolved fit ledger document digest mismatch")
    else:
        ledger_document_sha = fit_summary.get("sha256")

    # D10a identity embedded on the artifact/ledger must agree when present.
    for container in (artifact, fit_manifest, compact_ledger):
        if not isinstance(container, dict):
            continue
        for key in _EMBEDDED_FIT_IDENTITY_KEYS:
            embedded = container.get(key)
            if embedded is None:
                continue
            if not isinstance(embedded, dict):
                raise ReleaseEvidenceError(f"artifact {key} must be a mapping")
            if not _identity_is_verified(embedded):
                raise ReleaseEvidenceError("artifact embedded fit ledger identity is not verified")
            for forbidden in ("holdoutAuthority", "holdoutVerified"):
                if embedded.get(forbidden) is True:
                    raise ReleaseEvidenceError(
                        "artifact embedded fit ledger identity claims holdout authority")
            embedded_hash = _identity_hash(embedded, f"artifact {key}")
            if (resolved_identity_hash is not None and embedded_hash is not None
                    and embedded_hash != resolved_identity_hash):
                raise ReleaseEvidenceError(
                    "artifact embedded fit identity hash mismatch")
            for field, expected in (
                    ("ledgerHash", expected_ledger_hash),
                    ("artifactVersion", str(artifact_version)),
                    ("artifactSha256", artifact_sha)):
                value = embedded.get(field)
                if value is not None and str(value).lower() != str(expected).lower():
                    raise ReleaseEvidenceError(
                        f"artifact embedded fit identity {field} mismatch")
            for field, expected in (("modelVersion", model_version),
                                    ("scoringVersion", scoring_version)):
                value = embedded.get(field)
                if value is not None and str(value) != str(expected):
                    raise ReleaseEvidenceError(
                        f"artifact embedded fit identity {field} mismatch")

    membership = None
    resolved_cases = _resolved_cases_from_fit_document(resolved_fit)
    if resolved_cases is not None:
        membership = _fit_case_membership(resolved_cases)
        if membership["rows"] == 0:
            raise ReleaseEvidenceError("resolved fit ledger has no eligible cases")
        artifact_membership = fit_manifest.get("membership") or {}
        if artifact_membership.get("rowCount") is not None:
            if int(artifact_membership.get("rowCount")) != membership["rows"]:
                raise ReleaseEvidenceError(
                    "resolved fit ledger row count does not match artifact membership")
        artifact_outcomes = set(str(item) for item in (
            artifact_membership.get("outcomeKeys") or []))
        if artifact_outcomes and not artifact_outcomes <= membership["outcomeKeys"]:
            raise ReleaseEvidenceError(
                "resolved fit ledger outcomes do not match artifact membership")
        artifact_forecasts = set(str(item) for item in (
            artifact_membership.get("forecastRevisionIds") or []))
        if artifact_forecasts and not artifact_forecasts <= membership["forecastIds"]:
            raise ReleaseEvidenceError(
                "resolved fit forecast revisions do not match artifact membership")
        artifact_hashes = set(str(item) for item in (
            artifact_membership.get("entryHashes") or []))
        if artifact_hashes and not artifact_hashes <= membership["entryHashes"]:
            raise ReleaseEvidenceError(
                "resolved fit entry hashes do not match artifact membership")

    if fit_summary.get("eligibleRows") is not None and membership is None:
        # Without a resolved case list the released ledger identity still binds
        # the exact supplied ledger document digest and artifact membership.
        pass
    normalized_identity = {
        "verificationVersion": str(verification_version),
        "verified": True,
        "verifiedBy": verified_by.strip(),
        "verifiedAt": verified_at.isoformat(),
        "artifactVersion": str(artifact_version),
        "artifactSha256": artifact_sha,
        "ledgerHash": expected_ledger_hash,
        "ledgerDocumentSha256": str(ledger_document_sha),
        "identityHash": resolved_identity_hash,
        "modelVersion": str(model_version),
        "scoringVersion": str(scoring_version),
        "sourceId": str(source_summary.get("sourceId")),
        "sourceManifestSha256": str(source_summary.get("manifestSha256")),
        "maxInputAvailability": fit_summary.get("maxInputAvailability"),
        "eligibleRows": fit_summary.get("eligibleRows"),
        "uniqueOutcomes": fit_summary.get("uniqueOutcomes"),
        "holdoutAuthority": False,
    }
    identity_sha256 = _digest(normalized_identity)
    return normalized_identity, identity_sha256


def _normalize_holdout_case(case, index, *, artifact, model_version,
                            scoring_version, holdout_start_dt, holdout_cutoff_dt,
                            fit_cutoff_dt, scoring_policy):
    lc = _lc()
    label = f"holdoutCase[{index}]"
    if not isinstance(case, dict):
        raise ReleaseEvidenceError(f"{label} must be a mapping")
    _reject_markers(case, label)

    def require_text(*keys, label_name):
        value = _first_value(case, keys)
        if not isinstance(value, str) or not value.strip():
            raise ReleaseEvidenceError(f"{label} missing {label_name}")
        return value.strip()

    player = require_text("playerId", "player", label_name="player")
    game = require_text("gameId", "game", label_name="game")
    # Contradictory aliases fail closed.
    for first, second, expected in (
            ("player", "playerId", player), ("game", "gameId", game)):
        values = {
            str(case.get(first)) if case.get(first) not in (None, "") else None,
            str(case.get(second)) if case.get(second) not in (None, "") else None,
        } - {None}
        if any(value != expected for value in values):
            raise ReleaseEvidenceError(f"{label} contradictory identity alias")
    league = _first_value(case, ("league", "leagueId"))
    league_text = str(league) if league not in (None, "") else None
    roster = _first_value(case, ("roster", "rosterId"))
    roster_text = str(roster) if roster not in (None, "") else None

    case_model = require_text("modelVersion", label_name="modelVersion")
    if case_model != str(model_version):
        raise ReleaseEvidenceError(f"{label} modelVersion mismatch")
    case_scoring = require_text("scoringVersion", label_name="scoringVersion")
    if case_scoring != str(scoring_version):
        raise ReleaseEvidenceError(f"{label} scoringVersion mismatch")

    weights = case.get("scoringWeights")
    weight_hash = None
    if weights is not None:
        if not isinstance(weights, dict):
            raise ReleaseEvidenceError(f"{label} scoringWeights must be a mapping")
        weight_hash = evidence.scoring_weights_hash(weights)
        if weight_hash is None:
            raise ReleaseEvidenceError(f"{label} scoringWeights invalid")
        policy_weights = (scoring_policy or {}).get("scoringWeights")
        if isinstance(policy_weights, dict):
            if evidence.scoring_weights_hash(policy_weights) != weight_hash:
                raise ReleaseEvidenceError(f"{label} scoring weights mismatch")
        expected_policy_hash = _first_value(
            scoring_policy or {}, ("scoringWeightsSha256", "scoringWeightsHash"))
        if expected_policy_hash is not None and str(expected_policy_hash).lower() != weight_hash:
            raise ReleaseEvidenceError(f"{label} scoring weights mismatch")
    elif isinstance((scoring_policy or {}).get("scoringWeights"), dict):
        weights = copy.deepcopy(scoring_policy["scoringWeights"])
        weight_hash = evidence.scoring_weights_hash(weights)
    declared_policy_hash = _first_value(
        scoring_policy or {}, ("scoringWeightsSha256", "scoringWeightsHash"))
    if declared_policy_hash is not None and weight_hash is not None \
            and str(declared_policy_hash).lower() != weight_hash:
        raise ReleaseEvidenceError(f"{label} scoring weights mismatch")

    raw_draws = case.get("draws")
    if raw_draws is None and isinstance(case.get("distribution"), dict):
        raw_draws = case["distribution"].get("draws")
    draws = evidence._extract_draws_list(raw_draws)
    if draws is None or not draws:
        raise ReleaseEvidenceError(f"{label} exact saved distribution draws required")
    if any(isinstance(value, bool) for value in (raw_draws or [])):
        raise ReleaseEvidenceError(f"{label} draws must be numeric")
    draws = sorted(float(value) for value in draws)
    distribution_hash = evidence.distribution_hash(draws)
    supplied_dist = _first_value(
        case, ("distributionHash", "distributionDigest"))
    if not isinstance(supplied_dist, str) or supplied_dist.lower() != distribution_hash:
        raise ReleaseEvidenceError(f"{label} distribution hash mismatch")
    sample_count = case.get("sampleCount")
    if sample_count is not None and (
            isinstance(sample_count, bool) or not isinstance(sample_count, int)
            or sample_count != len(draws)):
        raise ReleaseEvidenceError(f"{label} sampleCount mismatch")
    if case.get("drawsExpired") is True:
        raise ReleaseEvidenceError(f"{label} distribution expired")
    basis = case.get("forecastBasis")
    if basis not in (None, "assumes_playing"):
        raise ReleaseEvidenceError(f"{label} forecastBasis is not eligible")

    issued_dt = _full_dt(_first_value(
        case, ("issuedAt", "predictionOrigin", "origin")), f"{label}.issuedAt")
    tipoff_dt = _full_dt(_first_value(
        case, ("verifiedTipoff", "tipoff", "effectiveTipoff")), f"{label}.tipoff")
    if tipoff_dt <= issued_dt:
        raise ReleaseEvidenceError(f"{label} tipoff must follow issuedAt")
    if not (holdout_start_dt <= issued_dt <= holdout_cutoff_dt):
        raise ReleaseEvidenceError(f"{label} forecast origin outside holdout window")
    if issued_dt <= fit_cutoff_dt:
        raise ReleaseEvidenceError(f"{label} forecast origin not after fit cutoff")
    lead = (tipoff_dt - issued_dt).total_seconds() / 3600.0
    if not math.isfinite(lead) or lead <= 0:
        raise ReleaseEvidenceError(f"{label} invalid lead hours")
    bucket = lc.lead_bucket(lead)
    if bucket is None:
        raise ReleaseEvidenceError(f"{label} invalid lead bucket")
    supplied_lead = case.get("leadHours")
    if supplied_lead is not None:
        if isinstance(supplied_lead, bool) or not isinstance(supplied_lead, (int, float)) \
                or abs(float(supplied_lead) - lead) > 1e-6:
            raise ReleaseEvidenceError(f"{label} leadHours mismatch")
    supplied_bucket = case.get("bucket") or case.get("leadBucket")
    if supplied_bucket is not None and str(supplied_bucket) != bucket:
        raise ReleaseEvidenceError(f"{label} lead bucket mismatch")

    timing = case.get("timingEvidence")
    if not isinstance(timing, dict):
        timing = case.get("timing") if isinstance(case.get("timing"), dict) else {}
    timing_status_nested = timing.get("timingStatus")
    timing_status_case = case.get("timingStatus")
    if (timing_status_nested is not None and timing_status_case is not None
            and str(timing_status_nested) != str(timing_status_case)):
        raise ReleaseEvidenceError(f"{label} contradictory timing status")
    timing_verified_nested = timing.get("timingVerified")
    timing_verified_case = case.get("timingVerified")
    if (timing_verified_nested is not None and timing_verified_case is not None
            and bool(timing_verified_nested) != bool(timing_verified_case)):
        raise ReleaseEvidenceError(f"{label} contradictory timing verification")
    if timing_verified_nested is not None:
        verified_flag = timing_verified_nested is True
    else:
        verified_flag = timing_verified_case is True
    tipoff_source = _first_value(
        timing, ("tipoffSource",)) or case.get("tipoffSource")
    schedule_revision_id = _first_value(
        timing, ("scheduleRevisionId", "revisionId")) or case.get("scheduleRevisionId")
    schedule_revision_source = _first_value(
        timing, ("scheduleRevisionSource", "revisionSource")) or case.get(
            "scheduleRevisionSource")
    schedule_known_raw = _first_value(
        timing, ("scheduleRevisionKnownFrom", "revisionKnownFrom",
                 "timingEvidenceKnownFrom")) or case.get("scheduleRevisionKnownFrom")
    if not isinstance(schedule_revision_id, str) or not schedule_revision_id.strip():
        raise ReleaseEvidenceError(f"{label} timing proof missing schedule revision id")
    if not isinstance(schedule_revision_source, str) or not schedule_revision_source.strip():
        raise ReleaseEvidenceError(f"{label} timing proof missing schedule revision source")
    schedule_known = _full_dt(schedule_known_raw, f"{label}.scheduleRevisionKnownFrom")
    if schedule_known > holdout_cutoff_dt:
        raise ReleaseEvidenceError(f"{label} timing proof known after holdout cutoff")
    if tipoff_source == "verified_actual_start" and verified_flag:
        timing_status = "verified_actual"
        if timing_status_case is not None and timing_status_case != timing_status:
            raise ReleaseEvidenceError(f"{label} timing status mismatch")
        if timing_status_nested is not None and timing_status_nested != timing_status:
            raise ReleaseEvidenceError(f"{label} timing status mismatch")
    elif tipoff_source == "scheduled_time_fallback" and not verified_flag:
        timing_status = "scheduled_fallback"
        if timing_status_case is not None and timing_status_case not in (
                timing_status, "scheduled_fallback"):
            raise ReleaseEvidenceError(f"{label} timing status mismatch")
        if timing_status_nested is not None and timing_status_nested not in (
                timing_status, "scheduled_fallback"):
            raise ReleaseEvidenceError(f"{label} timing status mismatch")
    else:
        raise ReleaseEvidenceError(f"{label} timing proof required")
    timing_tipoff = timing.get("tipoff") or timing.get("verifiedTipoff")
    if timing_tipoff is not None:
        if _full_dt(timing_tipoff, f"{label}.timingEvidence.tipoff") != tipoff_dt:
            raise ReleaseEvidenceError(f"{label} timing proof tipoff mismatch")
    timing_issued = timing.get("issuedAt")
    if timing_issued is not None:
        if _full_dt(timing_issued, f"{label}.timingEvidence.issuedAt") != issued_dt:
            raise ReleaseEvidenceError(f"{label} timing proof issuedAt mismatch")

    target_date_raw = _first_value(case, ("targetDate", "date", "outcomeDate"))
    if not isinstance(target_date_raw, str) or len(target_date_raw) != 10:
        raise ReleaseEvidenceError(f"{label} target date required")
    try:
        target_day = date.fromisoformat(target_date_raw)
    except ValueError as error:
        raise ReleaseEvidenceError(f"{label} invalid target date") from error
    for other_key in ("date", "outcomeDate", "targetDate"):
        value = case.get(other_key)
        if value is not None and str(value)[:10] != target_day.isoformat():
            raise ReleaseEvidenceError(f"{label} contradictory target date")
    if target_day < holdout_start_dt.date() or target_day > holdout_cutoff_dt.date():
        raise ReleaseEvidenceError(f"{label} target date outside holdout window")
    if target_day <= fit_cutoff_dt.date() and issued_dt <= fit_cutoff_dt:
        raise ReleaseEvidenceError(f"{label} target date overlaps fit period")

    forecast_id = _first_value(case, ("forecastRevisionId", "forecastId"))
    if not isinstance(forecast_id, str) or not forecast_id.strip():
        raise ReleaseEvidenceError(f"{label} forecast revision id required")
    forecast_hash_supplied = _first_value(
        case, ("forecastRevisionHash", "forecastHash"))
    if not isinstance(forecast_hash_supplied, str) or not forecast_hash_supplied:
        raise ReleaseEvidenceError(f"{label} forecast revision hash required")
    expected_forecast_hash = evidence.forecast_revision_hash({
        "league": league_text, "roster": roster_text, "player": player,
        "game": game, "targetDate": target_day.isoformat(),
        "issuedAt": issued_dt.isoformat(), "tipoff": tipoff_dt.isoformat(),
        "modelVersion": case_model, "scoringVersion": case_scoring,
        "scoringWeights": weights, "forecastRevisionId": forecast_id,
        "forecastBasis": basis,
        "distributionHash": distribution_hash,
        "sampleCount": len(draws),
    })
    if forecast_hash_supplied.lower() != expected_forecast_hash:
        raise ReleaseEvidenceError(f"{label} forecast revision hash mismatch")

    actual = _finite_number(case.get("actual"), f"{label}.actual")
    authoritative_fpts = case.get("authoritativeFpts")
    if authoritative_fpts is not None and abs(
            _finite_number(authoritative_fpts, f"{label}.authoritativeFpts") - actual) > 1e-9:
        raise ReleaseEvidenceError(f"{label} authoritative final mismatch")
    outcome_revision_id = _first_value(
        case, ("outcomeRevisionId", "labelRevisionId"))
    if not isinstance(outcome_revision_id, str) or not outcome_revision_id.strip():
        raise ReleaseEvidenceError(f"{label} outcome revision id required")
    outcome_hash = _first_value(
        case, ("outcomeRevisionHash", "labelRevisionHash"))
    if not isinstance(outcome_hash, str) or not outcome_hash.strip():
        raise ReleaseEvidenceError(f"{label} outcome revision hash required")
    outcome_body = case.get("outcomeBody")
    if isinstance(outcome_body, dict):
        if evidence.digest(outcome_body) != outcome_hash.strip().lower():
            raise ReleaseEvidenceError(f"{label} outcome revision hash mismatch")
        body_game = outcome_body.get("game")
        body_player = outcome_body.get("player")
        if body_game not in (None, "") and str(body_game) != game:
            raise ReleaseEvidenceError(f"{label} outcome body game mismatch")
        if body_player not in (None, "") and str(body_player) != player:
            raise ReleaseEvidenceError(f"{label} outcome body player mismatch")
        if outcome_body.get("status") not in (None, "played"):
            raise ReleaseEvidenceError(f"{label} outcome body is not a played final")

    outcome_known_dt = _full_dt(
        _first_value(case, ("outcomeKnownAt", "labelAvailableAt", "knownAt")),
        f"{label}.outcomeKnownAt")
    if outcome_known_dt > holdout_cutoff_dt:
        raise ReleaseEvidenceError(f"{label} outcome known after holdout cutoff")
    if outcome_known_dt < tipoff_dt:
        raise ReleaseEvidenceError(f"{label} outcome known before tipoff")
    if outcome_known_dt <= fit_cutoff_dt:
        raise ReleaseEvidenceError(f"{label} outcome known at/before fit cutoff")
    label_known_raw = case.get("labelAvailableAt")
    if label_known_raw is not None:
        label_known = _full_dt(label_known_raw, f"{label}.labelAvailableAt")
        if label_known > holdout_cutoff_dt:
            raise ReleaseEvidenceError(f"{label} label known after holdout cutoff")
        if label_known <= fit_cutoff_dt:
            raise ReleaseEvidenceError(f"{label} label known at/before fit cutoff")
    result_state = case.get("resultState")
    if result_state not in (None, "verified_played"):
        raise ReleaseEvidenceError(f"{label} final result state is not verified played")
    label_status = case.get("labelStatus")
    if label_status not in (None, "authoritative"):
        raise ReleaseEvidenceError(f"{label} final label is not authoritative")
    completion = case.get("completionCheck")
    if completion is not None:
        if not isinstance(completion, dict):
            raise ReleaseEvidenceError(f"{label} completionCheck must be a mapping")
        if completion.get("blocksScoring") is True:
            raise ReleaseEvidenceError(f"{label} completion blocks scoring")
        if completion.get("eligibleForGrading") is False:
            raise ReleaseEvidenceError(f"{label} completion not eligible for grading")
        if completion.get("verifiedFinal") is False or completion.get("present") is False:
            raise ReleaseEvidenceError(f"{label} final completion not verified")
        final_known_raw = completion.get("finalKnownFrom")
        if final_known_raw is not None:
            final_known = _full_dt(final_known_raw, f"{label}.completionKnownFrom")
            if final_known > holdout_cutoff_dt:
                raise ReleaseEvidenceError(f"{label} completion known after holdout cutoff")
            if final_known <= fit_cutoff_dt:
                raise ReleaseEvidenceError(f"{label} completion known at/before fit cutoff")

    league_for_key = league_text if league_text is not None else ""
    canonical_key = evidence.canonical_outcome_key(
        league_for_key, player, game, case_scoring, case_model)
    declared_outcome_key = _first_value(
        case, ("outcomeKey", "outcomeId", "outcome_key"))
    outcome_key = str(declared_outcome_key) if declared_outcome_key not in (
        None, "") else canonical_key
    if case.get("pit") is not None:
        pit_value = _finite_number(case.get("pit"), f"{label}.pit")
        if not 0.0 <= pit_value <= 1.0:
            raise ReleaseEvidenceError(f"{label} pit out of range")
        jitter = evidence.deterministic_jitter(canonical_key, issued_dt.isoformat())
        from .calibration import pit as calibration_pit
        computed_pit = float(calibration_pit(sorted(draws), actual, jitter))
        if abs(pit_value - computed_pit) > 1e-9:
            raise ReleaseEvidenceError(f"{label} pit mismatch")
        supplied_jitter = case.get("pitJitter")
        if supplied_jitter is not None and abs(
                _finite_number(supplied_jitter, f"{label}.pitJitter") - jitter) > 1e-12:
            raise ReleaseEvidenceError(f"{label} pit jitter mismatch")

    week = case.get("week")
    if week is not None and (isinstance(week, bool) or not isinstance(week, (int, str))):
        raise ReleaseEvidenceError(f"{label} invalid week")

    return {
        "outcomeKey": outcome_key,
        "canonicalOutcomeKey": canonical_key,
        "player": player,
        "game": game,
        "league": league_text,
        "roster": roster_text,
        "date": target_day.isoformat(),
        "week": week,
        "bucket": bucket,
        "leadHours": round(lead, 6),
        "issuedAt": issued_dt.isoformat(),
        "tipoff": tipoff_dt.isoformat(),
        "timingStatus": timing_status,
        "timingVerified": timing_status == "verified_actual",
        "scheduleRevisionId": schedule_revision_id.strip(),
        "scheduleRevisionSource": schedule_revision_source.strip(),
        "scheduleRevisionKnownFrom": schedule_known.isoformat(),
        "draws": draws,
        "sampleCount": len(draws),
        "distributionHash": distribution_hash,
        "forecastRevisionId": forecast_id.strip(),
        "forecastRevisionHash": expected_forecast_hash,
        "outcomeRevisionId": outcome_revision_id.strip(),
        "outcomeRevisionHash": outcome_hash.strip().lower(),
        "outcomeKnownAt": outcome_known_dt.isoformat(),
        "actual": actual,
        "modelVersion": case_model,
        "scoringVersion": case_scoring,
        "scoringWeights": copy.deepcopy(weights) if isinstance(weights, dict) else None,
        "scoringWeightsHash": weight_hash,
    }


def _normalize_thresholds(raw, label="thresholds"):
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ReleaseEvidenceError(f"{label} must be a non-empty list")
    thresholds = []
    for index, value in enumerate(raw):
        number = _finite_number(value, f"{label}[{index}]")
        thresholds.append(number)
    return thresholds


def evaluate_holdout_cases(artifact, entries, *, thresholds, holdout_start,
                           holdout_cutoff, holdout_availability):
    """Recompute frozen pooled/candidate metrics and blockwise uncertainty."""
    lc = _lc()
    supported = sorted(
        [key for key, entry in (artifact.get("buckets") or {}).items()
         if isinstance(entry, dict) and entry.get("supported")],
        key=lambda key: list(lc.BUCKET_BY_KEY).index(key) if key in lc.BUCKET_BY_KEY else 99)
    pooled = artifact.get("pooledCdf")
    if not isinstance(pooled, list) or not pooled:
        raise ReleaseEvidenceError("artifact pooledCdf missing for recomputation")
    evaluation_entries = []
    for entry in entries:
        evaluation_entries.append({
            "outcomeKey": entry["outcomeKey"],
            "caseId": "holdout:" + entry["canonicalOutcomeKey"],
            "draws": list(entry["draws"]),
            "actual": entry["actual"],
            "bucket": entry["bucket"],
            "leadBucket": entry["bucket"],
            "week": entry["week"],
            "date": entry["date"],
            "timingStatus": entry["timingStatus"],
            "modelVersion": entry["modelVersion"],
            "scoringVersion": entry["scoringVersion"],
            "entryHash": _digest({
                "outcomeKey": entry["canonicalOutcomeKey"],
                "forecastRevisionId": entry["forecastRevisionId"],
                "forecastRevisionHash": entry["forecastRevisionHash"],
                "distributionHash": entry["distributionHash"],
                "outcomeRevisionId": entry["outcomeRevisionId"],
                "outcomeRevisionHash": entry["outcomeRevisionHash"],
            }),
        })
    ledger = {
        "ledgerVersion": evidence.LEDGER_VERSION,
        "contractVersion": evidence.CONTRACT_VERSION,
        "ledgerHash": _digest({
            "holdoutStart": holdout_start,
            "holdoutCutoff": holdout_cutoff,
            "entryHashes": sorted(e["entryHash"] for e in evaluation_entries),
        }),
        "fitCutoff": holdout_cutoff,
        "fitCutoffDateOnly": False,
        "diagnosticOnly": False,
        "authoritativeEligible": True,
        "evidenceDispositionFull": {"authoritativeEligible": True},
        "counts": {
            "inputRows": len(evaluation_entries),
            "authoritativeEligibleRows": len(evaluation_entries),
        },
        "reasonCounts": {},
        "evidenceKind": "real",
        "blockers": [],
        "entries": evaluation_entries,
        "authoritativeEntries": evaluation_entries,
        "diagnosticEntries": [],
    }

    def candidate_cdf(case):
        bucket = case.get("bucket")
        if bucket in supported:
            return ((artifact.get("buckets") or {}).get(bucket) or {}).get("cdf")
        return pooled

    comparison = lc.compare_arms(
        [], pooled, candidate_cdf, thresholds=thresholds,
        scoring_version=str(artifact.get("scoringVersion")),
        model_version=str(artifact.get("modelVersion")),
        resamples=lc.BOOTSTRAP_RESAMPLES, diagnostic_mode=False,
        evaluation_cutoff=holdout_cutoff, available_at=holdout_availability,
        ledger=ledger)
    return {
        "pooled": comparison["pooled"],
        "candidate": comparison["candidate"],
        "uncertainty": comparison["pairedDifference"],
        "caseCounts": comparison["caseCounts"],
        "supportedBuckets": supported,
        "thresholds": thresholds,
    }


def _compare_numeric_mapping(claimed, recomputed, label, *, tolerance=_METRIC_TOLERANCE):
    if not isinstance(claimed, dict):
        raise ReleaseEvidenceError(f"{label} missing")
    for key in sorted(set(claimed) | set(recomputed)):
        if key not in claimed:
            if recomputed.get(key) is not None:
                raise ReleaseEvidenceError(f"{label}.{key} missing from gate claim")
            continue
        if key not in recomputed:
            raise ReleaseEvidenceError(f"{label}.{key} not supported by recomputation")
        expected = recomputed[key]
        actual = claimed[key]
        if expected is None or actual is None:
            if expected is not actual:
                raise ReleaseEvidenceError(f"{label}.{key} does not match recomputation")
            continue
        if isinstance(expected, bool) or isinstance(actual, bool) or not isinstance(
                expected, (int, float)) or not isinstance(actual, (int, float)):
            if expected != actual:
                raise ReleaseEvidenceError(f"{label}.{key} does not match recomputation")
            continue
        if abs(float(expected) - float(actual)) > tolerance:
            raise ReleaseEvidenceError(f"{label}.{key} does not match recomputation")


def _compare_metric_payload(claimed, recomputed, label):
    lc = _lc()
    if not isinstance(claimed, dict):
        raise ReleaseEvidenceError(f"gate {label} missing")
    if not isinstance(recomputed, dict):
        raise ReleaseEvidenceError(f"recomputed {label} missing")
    _compare_numeric_mapping(claimed.get("overall"), recomputed.get("overall"),
                             f"{label}.overall")
    claimed_buckets = claimed.get("buckets")
    recomputed_buckets = recomputed.get("buckets")
    if not isinstance(claimed_buckets, dict) or not isinstance(recomputed_buckets, dict):
        raise ReleaseEvidenceError(f"gate {label}.buckets missing")
    for bucket in lc.BUCKET_BY_KEY:
        _compare_numeric_mapping(claimed_buckets.get(bucket),
                                 recomputed_buckets.get(bucket),
                                 f"{label}.buckets.{bucket}")


def _compare_uncertainty(claimed, recomputed):
    lc = _lc()
    if not isinstance(claimed, dict):
        raise ReleaseEvidenceError("gate uncertainty missing")
    for key in ("method", "blockKey"):
        if claimed.get(key) is not None and claimed.get(key) != recomputed.get(key):
            raise ReleaseEvidenceError(f"gate uncertainty.{key} does not match recomputation")
    for key in ("blockCount", "resamples", "seed"):
        if claimed.get(key) is not None:
            try:
                if int(claimed.get(key)) != int(recomputed.get(key)):
                    raise ReleaseEvidenceError(
                        f"gate uncertainty.{key} does not match recomputation")
            except (TypeError, ValueError) as error:
                raise ReleaseEvidenceError(f"gate uncertainty.{key} invalid") from error
    if claimed.get("adequateBlocks") is not None and bool(
            claimed.get("adequateBlocks")) != bool(recomputed.get("adequateBlocks")):
        raise ReleaseEvidenceError("gate uncertainty.adequateBlocks does not match recomputation")
    claimed_metrics = claimed.get("metrics")
    recomputed_metrics = recomputed.get("metrics")
    if not isinstance(claimed_metrics, dict) or not isinstance(recomputed_metrics, dict):
        raise ReleaseEvidenceError("gate uncertainty.metrics missing")
    for key in lc.METRIC_KEYS:
        entry = claimed_metrics.get(key)
        expected = recomputed_metrics.get(key)
        if not isinstance(entry, dict) or not isinstance(expected, dict):
            raise ReleaseEvidenceError(f"gate uncertainty.metrics.{key} missing")
        for field in ("candidateMinusPooled", "ci95"):
            _compare_numeric_or_list(entry.get(field), expected.get(field),
                                     f"uncertainty.metrics.{key}.{field}")
        for field in ("pooled", "candidate"):
            if field in entry:
                _compare_numeric_or_list(entry.get(field), expected.get(field),
                                         f"uncertainty.metrics.{key}.{field}")
    claimed_buckets = claimed.get("buckets")
    recomputed_buckets = recomputed.get("buckets")
    if not isinstance(claimed_buckets, dict) or not isinstance(recomputed_buckets, dict):
        raise ReleaseEvidenceError("gate uncertainty.buckets missing")
    for bucket in lc.BUCKET_BY_KEY:
        bucket_claim = claimed_buckets.get(bucket)
        bucket_expected = recomputed_buckets.get(bucket)
        if not isinstance(bucket_claim, dict) or not isinstance(bucket_expected, dict):
            raise ReleaseEvidenceError(f"gate uncertainty.buckets.{bucket} missing")
        for key in lc.METRIC_KEYS:
            entry = bucket_claim.get(key)
            expected = bucket_expected.get(key)
            if not isinstance(entry, dict) or not isinstance(expected, dict):
                raise ReleaseEvidenceError(
                    f"gate uncertainty.buckets.{bucket}.{key} missing")
            _compare_numeric_or_list(
                entry.get("candidateMinusPooled"),
                expected.get("candidateMinusPooled"),
                f"uncertainty.buckets.{bucket}.{key}.candidateMinusPooled")
            _compare_numeric_or_list(
                entry.get("ci95"), expected.get("ci95"),
                f"uncertainty.buckets.{bucket}.{key}.ci95")


def _compare_numeric_or_list(actual, expected, label, tolerance=_METRIC_TOLERANCE):
    if expected is None or actual is None:
        if expected is not actual:
            raise ReleaseEvidenceError(f"{label} does not match recomputation")
        return
    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        if len(expected) != len(actual):
            raise ReleaseEvidenceError(f"{label} does not match recomputation")
        for left, right in zip(actual, expected):
            _compare_numeric_or_list(left, right, label, tolerance)
        return
    if isinstance(expected, (int, float)) and not isinstance(expected, bool) \
            and isinstance(actual, (int, float)) and not isinstance(actual, bool):
        if abs(float(actual) - float(expected)) > tolerance:
            raise ReleaseEvidenceError(f"{label} does not match recomputation")
        return
    if actual != expected:
        raise ReleaseEvidenceError(f"{label} does not match recomputation")


def _normalized_claim_set(values):
    return sorted({str(value) for value in (values or [])})


def _compare_provenance_claims(claim_prov, entries, bucket_counts, weeks, dates,
                               timing_coverage, supported_buckets):
    lc = _lc()
    if not isinstance(claim_prov, dict):
        raise ReleaseEvidenceError("gate provenance missing")
    row_count = len(entries)
    for key in _REQUIRED_GATE_PROVENANCE:
        if claim_prov.get(key) is not True:
            raise ReleaseEvidenceError(f"gate provenance {key} must be verified true")
    claimed_cases = claim_prov.get("holdoutCases")
    if claimed_cases is None or isinstance(claimed_cases, bool):
        raise ReleaseEvidenceError("gate provenance holdoutCases missing")
    try:
        claimed_cases_int = int(claimed_cases)
    except (TypeError, ValueError) as error:
        raise ReleaseEvidenceError("gate provenance holdoutCases invalid") from error
    if claimed_cases_int != row_count:
        raise ReleaseEvidenceError(
            "gate provenance holdoutCases does not match resolved holdout coverage")
    claimed_buckets = claim_prov.get("holdoutCasesByBucket")
    if not isinstance(claimed_buckets, dict):
        raise ReleaseEvidenceError("gate provenance holdoutCasesByBucket missing")
    normalized_claim_buckets = {}
    for key, value in claimed_buckets.items():
        if isinstance(value, bool):
            raise ReleaseEvidenceError("gate provenance bucket count invalid")
        try:
            normalized_claim_buckets[str(key)] = int(value)
        except (TypeError, ValueError) as error:
            raise ReleaseEvidenceError("gate provenance bucket count invalid") from error
    for bucket in lc.BUCKET_BY_KEY:
        recomputed_count = int(bucket_counts.get(bucket, 0))
        claimed_count = normalized_claim_buckets.get(bucket, 0)
        if recomputed_count != claimed_count and (
                recomputed_count > 0 or claimed_count > 0):
            raise ReleaseEvidenceError(
                f"gate provenance holdoutCasesByBucket mismatch for {bucket}")
        if bucket in supported_buckets and claimed_count != recomputed_count:
            raise ReleaseEvidenceError(
                f"gate provenance holdoutCasesByBucket mismatch for {bucket}")
    for key in normalized_claim_buckets:
        if key not in lc.BUCKET_BY_KEY and normalized_claim_buckets[key] != 0:
            raise ReleaseEvidenceError(
                f"gate provenance unknown bucket count: {key}")
    claimed_weeks = claim_prov.get("holdoutWeeks")
    if claimed_weeks is not None:
        if _normalized_claim_set(claimed_weeks) != _normalized_claim_set(weeks):
            raise ReleaseEvidenceError("gate provenance holdoutWeeks mismatch")
    elif weeks:
        raise ReleaseEvidenceError("gate provenance holdoutWeeks missing")
    claimed_dates = claim_prov.get("holdoutDates")
    if claimed_dates is not None:
        if _normalized_claim_set(claimed_dates) != _normalized_claim_set(dates):
            raise ReleaseEvidenceError("gate provenance holdoutDates mismatch")
    elif dates:
        raise ReleaseEvidenceError("gate provenance holdoutDates missing")
    for key in ("uniqueOutcomes", "holdoutUniqueOutcomes", "uniqueGames",
                "holdoutGames"):
        if key in claim_prov:
            expected_map = {
                "uniqueOutcomes": len({e["canonicalOutcomeKey"] for e in entries}),
                "holdoutUniqueOutcomes": len({e["canonicalOutcomeKey"] for e in entries}),
                "uniqueGames": len({e["game"] for e in entries}),
                "holdoutGames": len({e["game"] for e in entries}),
            }
            try:
                if int(claim_prov.get(key)) != expected_map[key]:
                    raise ReleaseEvidenceError(
                        f"gate provenance {key} does not match resolved holdout coverage")
            except (TypeError, ValueError) as error:
                raise ReleaseEvidenceError(f"gate provenance {key} invalid") from error
    return timing_coverage


def _gate_claims(holdout_gate):
    lc = _lc()
    pooled = (_first_value(holdout_gate, ("pooledMetrics",))
              or holdout_gate.get("pooled"))
    candidate = (_first_value(holdout_gate, ("candidateMetrics",))
                 or holdout_gate.get("candidate"))
    uncertainty = (_first_value(holdout_gate, ("uncertainty",))
                   or holdout_gate.get("pairedDifference"))
    provenance = holdout_gate.get("provenance")
    timing_coverage = (_first_value(holdout_gate, ("timingCoverage",))
                       or holdout_gate.get("timing_coverage"))
    if not isinstance(timing_coverage, dict):
        raise ReleaseEvidenceError("gate timingCoverage missing")
    return pooled, candidate, uncertainty, provenance, timing_coverage


def _resolved_gate_provenance(resolved_gate):
    if not isinstance(resolved_gate, dict):
        raise ReleaseEvidenceError("resolved holdout gate record missing")
    _reject_markers(resolved_gate, "resolvedGate")
    provenance = resolved_gate.get("provenance")
    if not isinstance(provenance, dict):
        raise ReleaseEvidenceError("resolved gate provenance missing")
    for key in _REQUIRED_GATE_PROVENANCE:
        if provenance.get(key) is not True:
            raise ReleaseEvidenceError(f"resolved gate provenance {key} not verified")
    return provenance


def build_release_evidence(*, artifact, artifact_sha, fit_ledger, fit_summary,
                           holdout_gate, gate_summary, source_evidence,
                           source_summary, reviewer, decision_record,
                           selected_iso, release_iso, model_version,
                           scoring_version, evidence_resolver=None,
                           fit_ledger_verification=None,
                           gate_artifact_validation=None):
    """Independently resolve and recompute all lead-release evidence.

    Returns ``(evidence_chain, evidence_binding_updates)`` or raises
    :class:`ReleaseEvidenceError` when resolution, binding, disjointness,
    coverage, timing, metric/uncertainty recomputation or gate verification
    fails.
    """
    lc = _lc()
    if not callable(evidence_resolver):
        raise ReleaseEvidenceError(
            "independent release evidence resolver required before a release can change the pointer")
    selected_dt = _full_dt(selected_iso, "selectedAt")
    release_dt = _full_dt(release_iso, "releaseCutoff")
    if release_dt > selected_dt:
        raise ReleaseEvidenceError("release_cutoff must not be after selected_at")
    fit_cutoff = evidence.normalize_cutoff(artifact.get("fitCutoff"), "fitCutoff")
    fit_cutoff_dt = fit_cutoff["_dt"]
    fit_cutoff_boundary = fit_cutoff["boundary"]

    gate_fit_value = _first_value(
        holdout_gate, ("fitCutoff", "fitInformationCutoff"))
    gate_fit_boundary = _full_dt(gate_fit_value, "holdoutGate.fitCutoff")
    if gate_fit_boundary != fit_cutoff_dt:
        raise ReleaseEvidenceError("holdout gate fitCutoff full timestamp mismatch")
    holdout_start_dt = _full_dt(
        _first_value(holdout_gate, ("holdoutStart", "holdoutOrigin", "origin",
                                    "forecastOrigin")),
        "holdoutGate.holdoutStart")
    holdout_cutoff_dt = _full_dt(
        _first_value(holdout_gate, ("holdoutCutoff", "evaluatedThrough",
                                    "holdoutEnd", "cutoff")),
        "holdoutGate.holdoutCutoff")
    if fit_cutoff_dt >= holdout_start_dt:
        raise ReleaseEvidenceError("holdout gate fit cutoff is not before holdout start")
    if holdout_start_dt > holdout_cutoff_dt:
        raise ReleaseEvidenceError("holdout gate start is after holdout cutoff")
    if holdout_cutoff_dt > release_dt:
        raise ReleaseEvidenceError("holdout cutoff is after release cutoff")
    holdout_start_iso = holdout_start_dt.isoformat()
    holdout_cutoff_iso = holdout_cutoff_dt.isoformat()
    release_iso_full = release_dt.isoformat()
    selected_iso_full = selected_dt.isoformat()

    binding = {
        "evidenceVersion": RELEASE_EVIDENCE_VERSION,
        "context": "lead_release_evidence",
        "modelVersion": str(model_version),
        "scoringVersion": str(scoring_version),
        "calibrationVersion": str(artifact.get("calibrationVersion")),
        "artifactSha256": artifact_sha,
        "fitCutoff": fit_cutoff_boundary,
        "maxInputAvailability": fit_summary.get("maxInputAvailability"),
        "holdoutStart": holdout_start_iso,
        "holdoutCutoff": holdout_cutoff_iso,
        "releaseCutoff": release_iso_full,
        "selectedAt": selected_iso_full,
        "fitLedgerSha256": fit_summary.get("sha256"),
        "sourceEvidence": copy.deepcopy(source_evidence),
        "holdoutGate": copy.deepcopy(holdout_gate),
        "reviewerDecision": copy.deepcopy(decision_record),
    }
    try:
        resolved = evidence_resolver(copy.deepcopy(binding), "lead_release_evidence")
    except Exception as error:  # noqa: BLE001 - resolver failure fails closed
        raise ReleaseEvidenceError(
            f"release evidence resolver error: {type(error).__name__}") from error
    if not isinstance(resolved, dict) or resolved.get("verified") is not True:
        raise ReleaseEvidenceError(
            "release evidence resolver did not verify resolved evidence")
    resolver_identity = _normalize_resolver_identity(resolved)
    resolved_at = _full_dt(
        _first_value(resolved, ("verifiedAt", "resolvedAt")),
        "resolvedEvidence.verifiedAt")
    if resolved_at > release_dt:
        raise ReleaseEvidenceError("resolved evidence verification after release cutoff")
    if resolved_at > selected_dt:
        raise ReleaseEvidenceError("resolved evidence verification after selection time")
    if resolved_at < holdout_cutoff_dt:
        raise ReleaseEvidenceError("resolved evidence verification before holdout cutoff")

    resolved_source = _first_value(
        resolved, ("source", "sourceEvidence", "sourceIdentity"))
    source_normalized = _normalize_source_resolution(
        resolved_source, source_summary, resolved_at)

    resolved_fit = _first_value(
        resolved, ("fit", "fitArtifact", "fitLedgerResolution", "fitEvidence"))
    if resolved_fit is None and resolved.get("fitLedgerVerification") is not None:
        resolved_fit = {
            "verification": resolved.get("fitLedgerVerification"),
            "verified": resolved.get("verified") is True,
        }
    fit_normalized, fit_identity_sha = _validate_fit_resolution(
        resolved_fit, fit_ledger_verification, artifact, artifact_sha,
        fit_summary, source_summary, release_dt, resolved_at,
        model_version, scoring_version)

    resolved_holdout = _first_value(
        resolved, ("holdout", "holdoutEvidence", "holdoutSource",
                   "holdoutResolution"))
    if not isinstance(resolved_holdout, dict):
        raise ReleaseEvidenceError("resolved holdout evidence missing")
    _reject_markers(resolved_holdout, "resolvedHoldout")
    if resolved_holdout.get("verified") is not True:
        raise ReleaseEvidenceError("resolved holdout evidence is not verified")
    resolved_holdout_id = _first_value(
        resolved_holdout, ("holdoutId", "sourceId", "evidenceId"))
    if str(resolved_holdout_id or "") != str(source_summary.get("sourceId")):
        raise ReleaseEvidenceError("resolved holdout id does not match source evidence")
    resolved_holdout_manifest = _first_value(
        resolved_holdout, ("sourceManifestSha256", "manifestSha256", "sourceSha256",
                           "manifestDigest", "digest"))
    if not lc_is_sha(resolved_holdout_manifest) or str(
            resolved_holdout_manifest).lower() != str(
            source_summary.get("manifestSha256") or "").lower():
        raise ReleaseEvidenceError(
            "resolved holdout digest does not match source evidence manifest")
    resolved_holdout_start = _full_dt(
        _first_value(resolved_holdout, ("holdoutStart", "holdoutOrigin",
                                        "origin")),
        "resolvedHoldout.holdoutStart")
    resolved_holdout_cutoff = _full_dt(
        _first_value(resolved_holdout, ("holdoutCutoff", "evaluatedThrough",
                                        "cutoff")),
        "resolvedHoldout.holdoutCutoff")
    if resolved_holdout_start != holdout_start_dt:
        raise ReleaseEvidenceError("resolved holdout start does not match gate")
    if resolved_holdout_cutoff != holdout_cutoff_dt:
        raise ReleaseEvidenceError("resolved holdout cutoff does not match gate")
    resolved_thresholds = _first_value(
        resolved_holdout, ("thresholds", "scoreThresholds", "beatThresholds"))
    if resolved_thresholds is None:
        resolved_thresholds = _first_value(
            resolved, ("thresholds", "scoreThresholds"))
    if resolved_thresholds is None:
        resolved_thresholds = _first_value(
            holdout_gate, ("thresholds", "scoreThresholds", "beatThresholds"))
    thresholds = _normalize_thresholds(resolved_thresholds, "holdout thresholds")
    gate_thresholds_raw = _first_value(
        holdout_gate, ("thresholds", "scoreThresholds", "beatThresholds"))
    if gate_thresholds_raw is not None:
        gate_thresholds = _normalize_thresholds(gate_thresholds_raw, "gate thresholds")
        if len(gate_thresholds) != len(thresholds) or any(
                abs(left - right) > 1e-9
                for left, right in zip(gate_thresholds, thresholds)):
            raise ReleaseEvidenceError("gate thresholds do not match resolved holdout")
    elif _first_value(resolved_holdout, ("thresholds", "scoreThresholds")) is None:
        raise ReleaseEvidenceError("gate thresholds missing from bound gate record")

    raw_cases = resolved_holdout.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ReleaseEvidenceError("resolved holdout cases required")
    fit_manifest = artifact.get("fitManifest") if isinstance(
        artifact.get("fitManifest"), dict) else {}
    scoring_policy = fit_manifest.get("scorePolicy")
    if not isinstance(scoring_policy, dict):
        scoring_policy = artifact.get("scorePolicy") if isinstance(
            artifact.get("scorePolicy"), dict) else {}
    entries = []
    for index, raw_case in enumerate(raw_cases):
        entries.append(_normalize_holdout_case(
            raw_case, index, artifact=artifact, model_version=model_version,
            scoring_version=scoring_version,
            holdout_start_dt=holdout_start_dt,
            holdout_cutoff_dt=holdout_cutoff_dt,
            fit_cutoff_dt=fit_cutoff_dt, scoring_policy=scoring_policy))

    # Outcome/game coverage, bucket counts, blocks and verified timing coverage.
    seen_pairs = set()
    duplicate_keys = set()
    bucket_counts = {key: 0 for key in lc.BUCKET_BY_KEY}
    bucket_verified = {key: 0 for key in lc.BUCKET_BY_KEY}
    weeks = []
    dates = []
    for entry in entries:
        pair = (entry["canonicalOutcomeKey"], entry["bucket"])
        if pair in seen_pairs:
            duplicate_keys.add(pair)
        seen_pairs.add(pair)
        bucket_counts[entry["bucket"]] += 1
        if entry["timingVerified"]:
            bucket_verified[entry["bucket"]] += 1
        if entry["week"] is not None and entry["week"] not in weeks:
            weeks.append(entry["week"])
        if entry["date"] not in dates:
            dates.append(entry["date"])
    if duplicate_keys:
        raise ReleaseEvidenceError("resolved holdout contains duplicate outcome/bucket rows")
    weeks = sorted(weeks, key=lambda value: (isinstance(value, str), str(value)))
    dates = sorted(dates)
    row_count = len(entries)
    unique_outcomes = len({entry["canonicalOutcomeKey"] for entry in entries})
    unique_games = len({entry["game"] for entry in entries})
    timing_overall = round(
        sum(1 for entry in entries if entry["timingVerified"]) / row_count, 6)
    timing_buckets = {
        bucket: (round(bucket_verified[bucket] / bucket_counts[bucket], 6)
                 if bucket_counts[bucket] else None)
        for bucket in lc.BUCKET_BY_KEY
    }
    verified_counts = {
        "overall": sum(1 for entry in entries if entry["timingVerified"]),
        "buckets": {bucket: bucket_verified[bucket] for bucket in lc.BUCKET_BY_KEY},
    }

    # Fit/holdout disjointness from exact identities and chronology.
    fit_membership = _fit_case_membership(
        _resolved_cases_from_fit_document(fit_ledger) or [])
    artifact_membership = fit_manifest.get("membership") or {}
    fit_outcomes = set(fit_membership["outcomeKeys"])
    fit_outcomes |= fit_membership["outcomeAliases"]
    fit_outcomes |= set(str(item) for item in (
        artifact_membership.get("outcomeKeys") or []))
    fit_pairs = set(fit_membership["playerGamePairs"])
    fit_forecast_ids = set(fit_membership["forecastIds"])
    fit_forecast_ids |= set(str(item) for item in (
        artifact_membership.get("forecastRevisionIds") or []))
    fit_entry_hashes = set(fit_membership["entryHashes"])
    fit_entry_hashes |= set(str(item) for item in (
        artifact_membership.get("entryHashes") or []))
    for index, entry in enumerate(entries):
        if entry["canonicalOutcomeKey"] in fit_outcomes or entry["outcomeKey"] in fit_outcomes:
            raise ReleaseEvidenceError(
                f"holdout case {index} outcome leaks from fit evidence")
        if (entry["player"], entry["game"]) in fit_pairs:
            raise ReleaseEvidenceError(
                f"holdout case {index} game/player leaks from fit evidence")
        if entry["forecastRevisionId"] in fit_forecast_ids:
            raise ReleaseEvidenceError(
                f"holdout case {index} forecast revision leaks from fit evidence")
        if entry["forecastRevisionHash"] in fit_entry_hashes:
            raise ReleaseEvidenceError(
                f"holdout case {index} forecast hash leaks from fit evidence")
        if entry["issuedAt"] <= fit_cutoff_boundary:
            raise ReleaseEvidenceError(
                f"holdout case {index} origin is not after fit cutoff")
        if entry["outcomeKnownAt"] <= fit_cutoff_boundary:
            raise ReleaseEvidenceError(
                f"holdout case {index} final is not after fit cutoff")
        if entry["date"] < holdout_start_dt.date().isoformat():
            raise ReleaseEvidenceError(
                f"holdout case {index} target date precedes holdout start")
        if entry["date"] <= fit_cutoff_dt.date().isoformat() and \
                holdout_start_dt.date() <= fit_cutoff_dt.date():
            raise ReleaseEvidenceError(
                f"holdout case {index} target date overlaps fit period")

    supported_buckets = [
        key for key in lc.BUCKET_BY_KEY
        if isinstance((artifact.get("buckets") or {}).get(key), dict)
        and (artifact.get("buckets") or {})[key].get("supported")]
    sparse_buckets = [key for key in lc.BUCKET_BY_KEY if key not in supported_buckets]
    if not supported_buckets:
        raise ReleaseEvidenceError("artifact has no supported buckets for release")
    for bucket in supported_buckets:
        if bucket_counts.get(bucket, 0) == 0:
            raise ReleaseEvidenceError(
                f"resolved holdout has no cases for supported bucket {bucket}")

    # Compare claimed coverage/timing blocks to recomputed holdout evidence.
    claim_pooled, claim_candidate, claim_uncertainty, claim_prov, claim_timing = \
        _gate_claims(holdout_gate)
    _compare_provenance_claims(
        claim_prov, entries, bucket_counts, weeks, dates,
        {"overall": timing_overall, "buckets": timing_buckets}, supported_buckets)
    if not isinstance(claim_timing, dict):
        raise ReleaseEvidenceError("gate timingCoverage missing")
    claimed_overall = claim_timing.get("overall")
    if claimed_overall is None or isinstance(claimed_overall, bool) or not isinstance(
            claimed_overall, (int, float)) or abs(
            float(claimed_overall) - timing_overall) > _COVERAGE_TOLERANCE:
        raise ReleaseEvidenceError(
            "gate timingCoverage overall does not match resolved holdout")
    claimed_bucket_timing = claim_timing.get("buckets")
    if not isinstance(claimed_bucket_timing, dict):
        raise ReleaseEvidenceError("gate timingCoverage buckets missing")
    for bucket in supported_buckets:
        value = claimed_bucket_timing.get(bucket)
        expected = timing_buckets.get(bucket)
        if value is None or isinstance(value, bool) or not isinstance(
                value, (int, float)) or expected is None or abs(
                float(value) - expected) > _COVERAGE_TOLERANCE:
            raise ReleaseEvidenceError(
                f"gate timingCoverage mismatch for bucket {bucket}")
    for bucket, value in claimed_bucket_timing.items():
        if bucket in lc.BUCKET_BY_KEY and timing_buckets.get(bucket) is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or abs(
                    float(value) - timing_buckets[bucket]) > _COVERAGE_TOLERANCE:
                raise ReleaseEvidenceError(
                    f"gate timingCoverage mismatch for bucket {bucket}")
        elif bucket not in supported_buckets and float(value) != 0.0:
            raise ReleaseEvidenceError(
                f"gate timingCoverage claims cases for sparse bucket {bucket}")

    resolved_gate = _first_value(
        resolved, ("gate", "gateRecord", "holdoutGate", "gateEvidence"))
    resolved_gate_prov = _resolved_gate_provenance(resolved_gate)
    for key in ("holdoutId", "sourceId", "evidenceId"):
        if resolved_gate.get(key) is not None and str(
                resolved_gate.get(key)) != str(source_summary.get("sourceId")):
            raise ReleaseEvidenceError("resolved gate source id mismatch")
    gate_manifest = _first_value(
        resolved_gate, ("sourceManifestSha256", "manifestSha256", "sourceSha256",
                        "manifestDigest", "digest"))
    if gate_manifest is not None and str(gate_manifest).lower() != str(
            source_summary.get("manifestSha256") or "").lower():
        raise ReleaseEvidenceError("resolved gate source digest mismatch")
    resolved_gate_version = _first_value(
        resolved_gate, ("gateVersion", "holdoutGateVersion", "gateId", "version",
                        "kind"))
    if resolved_gate_version is not None and str(resolved_gate_version) != str(
            gate_summary.get("gateVersion")):
        raise ReleaseEvidenceError("resolved gate version does not match gate record")
    resolved_gate_digest = _first_value(
        resolved_gate, ("documentSha256", "gateSha256", "recordSha256"))
    if resolved_gate_digest is not None and str(
            resolved_gate_digest).lower() != str(gate_summary.get("sha256") or "").lower():
        raise ReleaseEvidenceError("resolved gate record digest does not match gate")

    # Recompute frozen metrics, uncertainty and the full release gate.
    recomputed = evaluate_holdout_cases(
        artifact, entries, thresholds=thresholds,
        holdout_start=holdout_start_iso, holdout_cutoff=holdout_cutoff_iso,
        holdout_availability=resolved_at.isoformat())
    _compare_metric_payload(claim_pooled, recomputed["pooled"], "pooledMetrics")
    _compare_metric_payload(claim_candidate, recomputed["candidate"], "candidateMetrics")
    _compare_uncertainty(claim_uncertainty, recomputed["uncertainty"])

    if gate_artifact_validation is None:
        gate_artifact_validation = lc.validate_artifact(
            artifact, model_version=model_version,
            scoring_version=scoring_version, origin=holdout_start_iso)
    if not gate_artifact_validation.get("valid"):
        raise ReleaseEvidenceError(
            f"artifact invalid at holdout start: {gate_artifact_validation.get('reason')}")
    recomputed_provenance = {
        "authoritativeSavedProspectiveHoldout": True,
        "untouchedHoldout": True,
        "fitCutoffStrictlyBeforeHoldout": fit_cutoff_dt < holdout_start_dt,
        "artifactKeysAndCutoffValid": bool(gate_artifact_validation.get("valid")),
        "noTuningOnHoldout": True,
        "task5CorrectedReplayHarness": True,
        "holdoutCases": row_count,
        "holdoutCasesByBucket": {key: bucket_counts.get(key, 0)
                                 for key in lc.BUCKET_BY_KEY},
        "holdoutWeeks": weeks,
        "holdoutDates": dates,
    }
    # Every required gate attestation must be supplied by both the supplied gate
    # record and the independently resolved gate record.
    for key in _REQUIRED_GATE_PROVENANCE:
        if claim_prov.get(key) is not True or resolved_gate_prov.get(key) is not True:
            raise ReleaseEvidenceError(f"gate provenance {key} not verified")
    timing_coverage_payload = {
        "overall": timing_overall,
        "buckets": {bucket: timing_buckets[bucket] for bucket in supported_buckets},
    }
    candidate_applied_to_sparse = bool(
        holdout_gate.get("candidateAppliedToSparse", False))
    if candidate_applied_to_sparse:
        raise ReleaseEvidenceError("candidate must not be applied to sparse buckets")
    gate_result = lc.release_gate(
        recomputed["pooled"], recomputed["candidate"], recomputed["uncertainty"],
        provenance=recomputed_provenance, timing_coverage=timing_coverage_payload,
        supported_buckets=supported_buckets, sparse_buckets=sparse_buckets,
        candidate_applied_to_sparse=False,
        artifact_validation=gate_artifact_validation)
    if not gate_result.get("passed") or gate_result.get("blockers"):
        raise ReleaseEvidenceError(
            "recomputed release gate failed: "
            + ",".join(gate_result.get("blockers") or ["unknown"]))

    decision_source = decision_record.get("source")
    reviewer_binding = {
        "approved": True,
        "decision": decision_record.get("decision"),
        "reference": decision_record.get("reference"),
        "source": decision_source,
        "reviewer": copy.deepcopy(reviewer),
    }
    reviewer_decision_sha = _digest({
        "reviewer": reviewer,
        "decision": decision_record,
        "selectedAt": selected_iso_full,
        "releaseCutoff": release_iso_full,
    })
    gate_payload = {
        "pooled": recomputed["pooled"],
        "candidate": recomputed["candidate"],
        "uncertainty": recomputed["uncertainty"],
        "provenance": recomputed_provenance,
        "timingCoverage": timing_coverage_payload,
        "thresholds": thresholds,
        "supportedBuckets": supported_buckets,
        "sparseBuckets": sparse_buckets,
    }
    gate_result_digest = _digest({
        "passed": bool(gate_result.get("passed")),
        "blockers": list(gate_result.get("blockers") or []),
        "checks": copy.deepcopy(gate_result.get("checks") or {}),
        "supportedBuckets": list(gate_result.get("supportedBuckets") or []),
        "sparseBuckets": list(gate_result.get("sparseBuckets") or []),
    })
    normalized_cases_for_digest = [{
        "outcomeKey": entry["outcomeKey"],
        "canonicalOutcomeKey": entry["canonicalOutcomeKey"],
        "player": entry["player"], "game": entry["game"],
        "league": entry["league"], "roster": entry["roster"],
        "date": entry["date"], "week": entry["week"],
        "bucket": entry["bucket"], "leadHours": entry["leadHours"],
        "issuedAt": entry["issuedAt"], "tipoff": entry["tipoff"],
        "timingStatus": entry["timingStatus"],
        "timingVerified": entry["timingVerified"],
        "scheduleRevisionId": entry["scheduleRevisionId"],
        "scheduleRevisionSource": entry["scheduleRevisionSource"],
        "scheduleRevisionKnownFrom": entry["scheduleRevisionKnownFrom"],
        "draws": entry["draws"], "sampleCount": entry["sampleCount"],
        "distributionHash": entry["distributionHash"],
        "forecastRevisionId": entry["forecastRevisionId"],
        "forecastRevisionHash": entry["forecastRevisionHash"],
        "outcomeRevisionId": entry["outcomeRevisionId"],
        "outcomeRevisionHash": entry["outcomeRevisionHash"],
        "outcomeKnownAt": entry["outcomeKnownAt"], "actual": entry["actual"],
        "modelVersion": entry["modelVersion"],
        "scoringVersion": entry["scoringVersion"],
        "scoringWeightsHash": entry["scoringWeightsHash"],
    } for entry in entries]
    cases_digest = _digest(normalized_cases_for_digest)
    finals_digest = _digest(sorted(
        [{"canonicalOutcomeKey": entry["canonicalOutcomeKey"],
          "outcomeRevisionId": entry["outcomeRevisionId"],
          "outcomeRevisionHash": entry["outcomeRevisionHash"],
          "outcomeKnownAt": entry["outcomeKnownAt"],
          "actual": entry["actual"]} for entry in entries],
        key=lambda item: (item["canonicalOutcomeKey"], item["outcomeRevisionId"])))
    distributions_digest = _digest(sorted(
        [{"canonicalOutcomeKey": entry["canonicalOutcomeKey"],
          "forecastRevisionId": entry["forecastRevisionId"],
          "distributionHash": entry["distributionHash"],
          "sampleCount": entry["sampleCount"]} for entry in entries],
        key=lambda item: (item["canonicalOutcomeKey"], item["forecastRevisionId"])))
    membership_digest = _digest({
        "rowCount": row_count, "uniqueOutcomes": unique_outcomes,
        "uniqueGames": unique_games, "bucketCounts": bucket_counts,
        "weeks": weeks, "dates": dates,
        "outcomeKeys": sorted({entry["canonicalOutcomeKey"] for entry in entries}),
        "forecastRevisionIds": sorted({entry["forecastRevisionId"] for entry in entries}),
    })
    chain = {
        "evidenceVersion": RELEASE_EVIDENCE_VERSION,
        "method": RELEASE_EVIDENCE_METHOD,
        "verified": True,
        "resolver": resolver_identity,
        "resolvedAt": resolved_at.isoformat(),
        "modelVersion": str(model_version),
        "scoringVersion": str(scoring_version),
        "calibrationVersion": str(artifact.get("calibrationVersion")),
        "artifactSha256": artifact_sha,
        "fitCutoff": fit_cutoff_boundary,
        "holdoutStart": holdout_start_iso,
        "holdoutCutoff": holdout_cutoff_iso,
        "releaseCutoff": release_iso_full,
        "selectedAt": selected_iso_full,
        "cutoffs": {
            "fitCutoff": fit_cutoff_boundary,
            "maxInputAvailability": fit_summary.get("maxInputAvailability"),
            "holdoutStart": holdout_start_iso,
            "holdoutCutoff": holdout_cutoff_iso,
            "sourceVerifiedAt": source_normalized["verifiedAt"],
            "resolvedVerifiedAt": resolved_at.isoformat(),
            "releaseCutoff": release_iso_full,
            "selectedAt": selected_iso_full,
        },
        "source": source_normalized,
        "fit": {**fit_normalized, "identitySha256": fit_identity_sha},
        "holdout": {
            "holdoutId": str(resolved_holdout_id),
            "sourceManifestSha256": str(source_summary.get("manifestSha256")).lower(),
            "holdoutStart": holdout_start_iso,
            "holdoutCutoff": holdout_cutoff_iso,
            "verified": True,
            "rowCount": row_count,
            "uniqueOutcomes": unique_outcomes,
            "uniqueGames": unique_games,
            "bucketCounts": {key: bucket_counts.get(key, 0)
                             for key in lc.BUCKET_BY_KEY},
            "weeks": weeks,
            "dates": dates,
            "timingCoverage": {"overall": timing_overall, "buckets": timing_buckets},
            "verifiedTimingCounts": verified_counts,
            "thresholds": thresholds,
            "casesDigest": cases_digest,
            "finalsDigest": finals_digest,
            "distributionsDigest": distributions_digest,
            "membershipDigest": membership_digest,
            "fitDisjointness": {
                "verified": True,
                "outcomeOverlap": 0,
                "gameOverlap": 0,
                "forecastOverlap": 0,
                "fitCutoffStrictlyBeforeHoldout": True,
                "holdoutOutcomesAfterFitCutoff": True,
            },
        },
        "gate": {
            "verified": True,
            "gateVersion": gate_summary.get("gateVersion"),
            "sourceId": str(source_summary.get("sourceId")),
            "holdoutId": str(resolved_holdout_id),
            "documentSha256": gate_summary.get("sha256"),
            "supportedBuckets": supported_buckets,
            "sparseBuckets": sparse_buckets,
            "candidateAppliedToSparse": False,
            "thresholds": thresholds,
            "provenance": recomputed_provenance,
            "timingCoverage": timing_coverage_payload,
            "artifactValidation": {
                "valid": True,
                "reason": None,
                "fitCutoff": gate_artifact_validation.get("fitCutoff"),
                "availableAt": gate_artifact_validation.get("availableAt"),
                "fitCutoffSemantics": gate_artifact_validation.get("fitCutoffSemantics"),
                "fitCutoffDateOnly": bool(gate_artifact_validation.get("fitCutoffDateOnly")),
            },
            "frozenMetrics": {
                "pooled": recomputed["pooled"],
                "candidate": recomputed["candidate"],
                "uncertainty": recomputed["uncertainty"],
            },
            "recomputation": {
                "method": RELEASE_EVIDENCE_METHOD,
                "gatePassed": True,
                "blockers": [],
                "claimedMatchesRecomputed": True,
                "metricsSha256": _digest(gate_payload),
                "frozenGateResultSha256": gate_result_digest,
                "checks": copy.deepcopy(gate_result.get("checks") or {}),
            },
            "gatePassed": True,
        },
        "reviewerBinding": reviewer_binding,
        "reviewerDecisionSha256": reviewer_decision_sha,
        "gatePassed": True,
    }
    chain_sha = _digest(chain)
    binding_updates = {
        "evidenceChainVersion": RELEASE_EVIDENCE_VERSION,
        "evidenceChainSha256": chain_sha,
        "evidenceResolutionVerified": True,
        "recomputedGatePassed": True,
        "recomputedGateSha256": gate_result_digest,
        "resolvedSourceId": str(source_summary.get("sourceId")),
        "resolvedHoldoutDigest": cases_digest,
        "resolvedFitIdentitySha256": fit_identity_sha,
        "reviewerDecisionSha256": reviewer_decision_sha,
        "fullTimestampCutoffs": copy.deepcopy(chain["cutoffs"]),
    }
    return chain, binding_updates


def _invalid(detail, *, legacy=False):
    return {
        "valid": False,
        "reason": "unverified" if legacy else "invalid",
        "legacy": bool(legacy),
        "detail": detail,
    }


def validate_evidence_chain(release, *, artifact=None, model_version=None,
                            scoring_version=None):
    """Verify the immutable release evidence chain for deployed selections.

    A missing chain (legacy C14 archived release) is returned as an
    ``unverified`` diagnostic result; present but inconsistent/tampered chains
    are ``invalid``.  Neither may deploy.
    """
    lc = _lc()
    if not isinstance(release, dict):
        return _invalid("release_not_mapping")
    chain = release.get("evidenceChain")
    if chain is None:
        return _invalid("evidence_chain_missing", legacy=True)
    if not isinstance(chain, dict):
        return _invalid("evidence_chain_not_mapping")
    binding = release.get("evidenceBinding")
    if not isinstance(binding, dict):
        return _invalid("evidence_binding_missing")
    if binding.get("evidenceChainVersion") != RELEASE_EVIDENCE_VERSION:
        return _invalid("evidence_chain_version_mismatch")
    if binding.get("evidenceChainSha256") != _digest(chain):
        return _invalid("evidence_chain_digest_mismatch")
    if binding.get("evidenceResolutionVerified") is not True:
        return _invalid("evidence_resolution_not_verified")
    if binding.get("recomputedGatePassed") is not True:
        return _invalid("recomputed_gate_not_passed")
    if chain.get("evidenceVersion") != RELEASE_EVIDENCE_VERSION:
        return _invalid("evidence_chain_version_mismatch")
    if chain.get("verified") is not True:
        return _invalid("evidence_chain_not_verified")
    if chain.get("gatePassed") is not True:
        return _invalid("evidence_gate_not_passed")
    for key in ("calibrationVersion", "artifactSha256", "modelVersion",
                "scoringVersion"):
        if str(chain.get(key)) != str(release.get(key)):
            return _invalid(f"evidence_chain_{key}_mismatch")
    if artifact is not None:
        if not isinstance(artifact, dict):
            return _invalid("evidence_artifact_missing")
        if lc.artifact_digest(artifact) != chain.get("artifactSha256"):
            return _invalid("evidence_artifact_digest_mismatch")
        if str(artifact.get("calibrationVersion")) != str(
                chain.get("calibrationVersion")):
            return _invalid("evidence_artifact_version_mismatch")
    try:
        release_cutoff = lc._parse_utc(release.get("releaseCutoff"), "releaseCutoff")
        selected_at = lc._parse_utc(release.get("selectedAt"), "selectedAt")
        chain_release_cutoff = _full_dt(chain.get("releaseCutoff"), "chain.releaseCutoff")
        chain_selected_at = _full_dt(chain.get("selectedAt"), "chain.selectedAt")
        fit_cutoff = _full_dt(chain.get("fitCutoff"), "chain.fitCutoff")
        holdout_start = _full_dt(chain.get("holdoutStart"), "chain.holdoutStart")
        holdout_cutoff = _full_dt(chain.get("holdoutCutoff"), "chain.holdoutCutoff")
        resolved_at = _full_dt(chain.get("resolvedAt"), "chain.resolvedAt")
    except (ReleaseEvidenceError, ValueError):
        return _invalid("evidence_chain_cutoff_invalid")
    if chain_release_cutoff != release_cutoff or chain_selected_at != selected_at:
        return _invalid("evidence_chain_release_cutoff_mismatch")
    if release_cutoff > selected_at:
        return _invalid("evidence_chain_cutoff_order")
    if fit_cutoff >= holdout_start:
        return _invalid("evidence_chain_fit_not_before_holdout")
    if holdout_start > holdout_cutoff or holdout_cutoff > release_cutoff:
        return _invalid("evidence_chain_holdout_window_invalid")
    if resolved_at < holdout_cutoff or resolved_at > release_cutoff:
        return _invalid("evidence_chain_resolved_at_invalid")
    if artifact is not None:
        try:
            artifact_fit = lc._parse_cutoff_boundary(
                artifact.get("fitCutoff"), "fitCutoff")
        except ValueError:
            return _invalid("evidence_artifact_fit_cutoff_invalid")
        if artifact_fit != fit_cutoff:
            return _invalid("evidence_chain_fit_cutoff_mismatch")
    cutoffs = chain.get("cutoffs")
    if not isinstance(cutoffs, dict):
        return _invalid("evidence_cutoffs_missing")
    expected_cutoffs = {
        "fitCutoff": fit_cutoff,
        "holdoutStart": holdout_start,
        "holdoutCutoff": holdout_cutoff,
        "releaseCutoff": release_cutoff,
        "selectedAt": selected_at,
        "resolvedVerifiedAt": resolved_at,
    }
    for key, expected in expected_cutoffs.items():
        try:
            actual = _full_dt(cutoffs.get(key), f"chain.cutoffs.{key}")
        except ReleaseEvidenceError:
            return _invalid(f"evidence_cutoff_{key}_invalid")
        if actual != expected:
            return _invalid(f"evidence_cutoff_{key}_mismatch")
    for key in ("maxInputAvailability", "sourceVerifiedAt"):
        if cutoffs.get(key) is not None:
            try:
                _full_dt(cutoffs.get(key), f"chain.cutoffs.{key}")
            except ReleaseEvidenceError:
                return _invalid(f"evidence_cutoff_{key}_invalid")

    resolver = chain.get("resolver")
    if not isinstance(resolver, dict) or not str(resolver.get("id") or "").strip():
        return _invalid("evidence_resolver_missing")
    source = chain.get("source")
    if not isinstance(source, dict) or source.get("verified") is not True:
        return _invalid("evidence_source_not_verified")
    if source.get("recordSha256") != binding.get("sourceEvidenceSha256"):
        return _invalid("evidence_source_record_mismatch")
    if str(source.get("sourceId")) != str(binding.get("sourceEvidenceId")):
        return _invalid("evidence_source_id_mismatch")
    if str(source.get("manifestSha256")).lower() != str(
            binding.get("sourceManifestSha256") or "").lower():
        return _invalid("evidence_source_digest_mismatch")
    try:
        source_verified_at = _full_dt(source.get("verifiedAt"), "chain.source.verifiedAt")
    except ReleaseEvidenceError:
        return _invalid("evidence_source_verified_at_invalid")
    if source_verified_at > release_cutoff or source_verified_at > resolved_at:
        return _invalid("evidence_source_verified_at_order")
    if not isinstance(source.get("verifiedBy"), str) or not source.get("verifiedBy").strip():
        return _invalid("evidence_source_verifier_missing")

    fit = chain.get("fit")
    if not isinstance(fit, dict) or fit.get("verified") is not True:
        return _invalid("evidence_fit_not_verified")
    if str(fit.get("artifactVersion")) != str(release.get("calibrationVersion")):
        return _invalid("evidence_fit_artifact_version_mismatch")
    if str(fit.get("artifactSha256")) != str(release.get("artifactSha256")):
        return _invalid("evidence_fit_artifact_digest_mismatch")
    if fit.get("ledgerDocumentSha256") != binding.get("fitLedgerSha256"):
        return _invalid("evidence_fit_ledger_mismatch")
    if fit.get("identitySha256") != binding.get("resolvedFitIdentitySha256"):
        return _invalid("evidence_fit_identity_mismatch")
    if fit.get("identitySha256") != _digest({
            key: value for key, value in fit.items() if key != "identitySha256"}):
        return _invalid("evidence_fit_identity_digest_mismatch")
    if fit.get("holdoutAuthority") is True:
        return _invalid("evidence_fit_holdout_authority_invalid")
    if artifact is not None:
        manifest = artifact.get("fitManifest") if isinstance(
            artifact.get("fitManifest"), dict) else {}
        compact = artifact.get("ledger") if isinstance(artifact.get("ledger"), dict) else {}
        expected_ledger_hash = manifest.get("ledgerHash") or compact.get("ledgerHash")
        if expected_ledger_hash is not None and fit.get("ledgerHash") != expected_ledger_hash:
            return _invalid("evidence_fit_ledger_hash_mismatch")
    if str(fit.get("modelVersion")) != str(release.get("modelVersion")):
        return _invalid("evidence_fit_model_mismatch")
    if str(fit.get("scoringVersion")) != str(release.get("scoringVersion")):
        return _invalid("evidence_fit_scoring_mismatch")

    holdout = chain.get("holdout")
    if not isinstance(holdout, dict) or holdout.get("verified") is not True:
        return _invalid("evidence_holdout_not_verified")
    if str(holdout.get("holdoutId")) != str(binding.get("resolvedSourceId")):
        return _invalid("evidence_holdout_id_mismatch")
    if str(holdout.get("sourceManifestSha256")).lower() != str(
            binding.get("sourceManifestSha256") or "").lower():
        return _invalid("evidence_holdout_source_digest_mismatch")
    if holdout.get("casesDigest") != binding.get("resolvedHoldoutDigest"):
        return _invalid("evidence_holdout_digest_mismatch")
    for key in ("casesDigest", "finalsDigest", "distributionsDigest",
                "membershipDigest"):
        if not lc_is_sha(holdout.get(key)):
            return _invalid(f"evidence_holdout_{key}_invalid")
    disjoint = holdout.get("fitDisjointness")
    if not isinstance(disjoint, dict) or disjoint.get("verified") is not True \
            or int(disjoint.get("outcomeOverlap", 0) or 0) != 0 \
            or int(disjoint.get("gameOverlap", 0) or 0) != 0 \
            or int(disjoint.get("forecastOverlap", 0) or 0) != 0:
        return _invalid("evidence_holdout_disjointness_invalid")
    try:
        holdout_start_chain = _full_dt(holdout.get("holdoutStart"), "chain.holdout.start")
        holdout_cutoff_chain = _full_dt(holdout.get("holdoutCutoff"), "chain.holdout.cutoff")
        resolved_holdout_start = _full_dt(
            _first_value(holdout, ("holdoutStart",)), "holdoutStart")
        resolved_holdout_cutoff = _full_dt(
            _first_value(holdout, ("holdoutCutoff",)), "holdoutCutoff")
    except ReleaseEvidenceError:
        return _invalid("evidence_holdout_window_invalid")
    if resolved_holdout_start != holdout_start or resolved_holdout_cutoff != holdout_cutoff:
        return _invalid("evidence_holdout_window_mismatch")
    if not isinstance(holdout.get("rowCount"), int) or holdout.get("rowCount") <= 0:
        return _invalid("evidence_holdout_row_count_invalid")
    if not isinstance(holdout.get("bucketCounts"), dict):
        return _invalid("evidence_holdout_bucket_counts_missing")
    if not isinstance(holdout.get("timingCoverage"), dict):
        return _invalid("evidence_holdout_timing_coverage_missing")
    thresholds = _normalize_thresholds(holdout.get("thresholds"), "chain thresholds")

    gate = chain.get("gate")
    if not isinstance(gate, dict) or gate.get("verified") is not True \
            or gate.get("gatePassed") is not True:
        return _invalid("evidence_gate_not_verified")
    if gate.get("documentSha256") != binding.get("holdoutGateSha256"):
        return _invalid("evidence_gate_record_mismatch")
    if str(gate.get("sourceId")) != str(source.get("sourceId")):
        return _invalid("evidence_gate_source_mismatch")
    if str(gate.get("holdoutId")) != str(holdout.get("holdoutId")):
        return _invalid("evidence_gate_holdout_mismatch")
    recomputation = gate.get("recomputation")
    if not isinstance(recomputation, dict) or recomputation.get("gatePassed") is not True \
            or recomputation.get("claimedMatchesRecomputed") is not True:
        return _invalid("evidence_gate_recomputation_invalid")
    if recomputation.get("metricsSha256") != _digest({
            "pooled": (gate.get("frozenMetrics") or {}).get("pooled"),
            "candidate": (gate.get("frozenMetrics") or {}).get("candidate"),
            "uncertainty": (gate.get("frozenMetrics") or {}).get("uncertainty"),
            "provenance": gate.get("provenance"),
            "timingCoverage": gate.get("timingCoverage"),
            "thresholds": gate.get("thresholds"),
            "supportedBuckets": gate.get("supportedBuckets"),
            "sparseBuckets": gate.get("sparseBuckets"),
    }):
        return _invalid("evidence_gate_metrics_digest_mismatch")
    if recomputation.get("frozenGateResultSha256") != binding.get("recomputedGateSha256"):
        return _invalid("evidence_gate_result_digest_mismatch")
    provenance = gate.get("provenance")
    if not isinstance(provenance, dict):
        return _invalid("evidence_gate_provenance_missing")
    for key in _REQUIRED_GATE_PROVENANCE:
        if provenance.get(key) is not True:
            return _invalid(f"evidence_gate_provenance_{key}_invalid")
    if provenance.get("fitCutoffStrictlyBeforeHoldout") is not True \
            or provenance.get("artifactKeysAndCutoffValid") is not True:
        return _invalid("evidence_gate_provenance_chronology_invalid")
    if gate.get("candidateAppliedToSparse") is not False:
        return _invalid("evidence_gate_sparse_application_invalid")
    supported = gate.get("supportedBuckets")
    sparse = gate.get("sparseBuckets")
    if not isinstance(supported, list) or not supported \
            or not isinstance(sparse, list):
        return _invalid("evidence_gate_buckets_invalid")
    if set(supported) & set(sparse) or set(supported) | set(sparse) != set(
            lc.BUCKET_BY_KEY):
        return _invalid("evidence_gate_buckets_invalid")
    for key in supported:
        if int((holdout.get("bucketCounts") or {}).get(key, 0)) <= 0:
            return _invalid("evidence_gate_supported_bucket_without_cases")
    threshold_values = gate.get("thresholds")
    if threshold_values is not None and _normalize_thresholds(
            threshold_values, "gate thresholds") != thresholds:
        return _invalid("evidence_gate_thresholds_mismatch")
    frozen = gate.get("frozenMetrics")
    if not isinstance(frozen, dict):
        return _invalid("evidence_gate_metrics_missing")
    artifact_validation = gate.get("artifactValidation")
    if not isinstance(artifact_validation, dict):
        return _invalid("evidence_gate_artifact_validation_missing")
    if artifact is not None:
        recomputed_artifact_validation = lc.validate_artifact(
            artifact, model_version=model_version if model_version is not None else release.get("modelVersion"),
            scoring_version=scoring_version if scoring_version is not None else release.get("scoringVersion"),
            origin=holdout_start.isoformat())
        if not recomputed_artifact_validation.get("valid"):
            return _invalid("evidence_artifact_invalid_at_holdout_start")
    else:
        recomputed_artifact_validation = {"valid": bool(artifact_validation.get("valid"))}
        if not recomputed_artifact_validation["valid"]:
            return _invalid("evidence_gate_artifact_validation_missing")
    try:
        gate_result = lc.release_gate(
            frozen.get("pooled"), frozen.get("candidate"),
            frozen.get("uncertainty"), provenance=provenance,
            timing_coverage=gate.get("timingCoverage"),
            supported_buckets=list(supported), sparse_buckets=list(sparse),
            candidate_applied_to_sparse=False,
            artifact_validation=recomputed_artifact_validation)
    except Exception:
        return _invalid("evidence_gate_recompute_error")
    if not gate_result.get("passed") or gate_result.get("blockers"):
        return _invalid("evidence_gate_recompute_failed")
    expected_gate_result_digest = _digest({
        "passed": bool(gate_result.get("passed")),
        "blockers": list(gate_result.get("blockers") or []),
        "checks": copy.deepcopy(gate_result.get("checks") or {}),
        "supportedBuckets": list(gate_result.get("supportedBuckets") or []),
        "sparseBuckets": list(gate_result.get("sparseBuckets") or []),
    })
    if expected_gate_result_digest != recomputation.get("frozenGateResultSha256"):
        return _invalid("evidence_gate_result_digest_mismatch")

    reviewer_binding = chain.get("reviewerBinding")
    if not isinstance(reviewer_binding, dict) or reviewer_binding.get("approved") is not True:
        return _invalid("evidence_reviewer_binding_invalid")
    expected_reviewer_sha = _digest({
        "reviewer": reviewer_binding.get("reviewer"),
        "decision": {
            "approved": True,
            "decision": reviewer_binding.get("decision"),
            "reference": reviewer_binding.get("reference"),
            "source": reviewer_binding.get("source"),
        },
        "selectedAt": selected_at.isoformat(),
        "releaseCutoff": release_cutoff.isoformat(),
    })
    release_decision = release.get("decision") if isinstance(
        release.get("decision"), dict) else {}
    if release_decision.get("approved") is not True:
        return _invalid("evidence_release_decision_invalid")
    if str(release_decision.get("decision")) != str(reviewer_binding.get("decision")):
        return _invalid("evidence_reviewer_decision_mismatch")
    if release_decision.get("reference") != reviewer_binding.get("reference"):
        return _invalid("evidence_reviewer_reference_mismatch")
    if release_decision.get("source") != reviewer_binding.get("source"):
        return _invalid("evidence_reviewer_source_mismatch")
    if lc._canonical(release.get("reviewer")) != lc._canonical(
            reviewer_binding.get("reviewer")):
        return _invalid("evidence_reviewer_mismatch")
    if chain.get("reviewerDecisionSha256") != expected_reviewer_sha \
            or binding.get("reviewerDecisionSha256") != expected_reviewer_sha:
        return _invalid("evidence_reviewer_digest_mismatch")
    return {
        "valid": True,
        "reason": None,
        "evidenceVersion": RELEASE_EVIDENCE_VERSION,
        "evidenceChainSha256": binding.get("evidenceChainSha256"),
    }
