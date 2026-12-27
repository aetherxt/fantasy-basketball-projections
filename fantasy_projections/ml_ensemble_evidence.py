"""Strict evidence, join and out-of-fold validation for ensemble packages.

Assignment A10a - Ensemble package evidence checks.

This additive module is the strict package validator/loader that the A10b
ensemble optimizer/pipeline calls before fitting or evaluating weights.  It is
deliberately separate from the optimizer/pipeline implementation and never
fits, selects, activates or changes a production default.

The validator consumes the shared dependency contracts:

* A01a ``replay_origin``/``ml_replay`` point-in-time cutoff, fit-manifest and
  artifact-cutoff primitives,
* A04a ``ml_prediction_contract`` canonical statuses, fallback metadata,
  coverage denominators and expected effective weights,
* A16a ``scoring_line`` canonical box-line/minute validation and scoring,
* A17a ``result_evidence`` final-result / scoring-evidence classification, and
* A01b/A01c/A03b published interfaces (split manifest version fields, consumer
  evidence errors, released comparator authority flags).

All packages used by tests or helpers here are synthetic evidence unless the
caller supplies genuinely authoritative evidence.  No helper in this module
performs a real fit or selection, writes a database, or marks a candidate
active.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import ml_ensemble as me
from . import ml_ensemble_fit_ledger as mfl
from . import ml_features as mf
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import model as model_module
from . import replay_origin as replay
from . import result_evidence as rev
from . import scoring_line as sl

# ---------------------------------------------------------------------------
# Versions, reasons and errors

EVIDENCE_VALIDATOR_VERSION = "part2-task8-ensemble-evidence-1"
EVIDENCE_CONTRACT_VERSION = "part2-task8-ensemble-evidence-1"
SUPPORTED_PACKAGE_VERSIONS = (
    EVIDENCE_CONTRACT_VERSION,
    "part2-task8-ensemble-input-2",
    "part2-task8-ensemble-input-1",
)
EVIDENCE_KINDS = (
    "synthetic_fixture", "unspecified", "real", "observed_real", "genuine_real",
)
REAL_EVIDENCE_KINDS = tuple(me.REAL_EVIDENCE_KINDS)
CANONICAL_JOIN_FIELDS = (
    "caseId", "outcomeId", "gameId", "playerId", "origin", "targetDate",
    "scoringVersion", "featureVersion", "originVersion", "leagueId", "caseWeight",
)
LEGACY_ARTIFACT_CONTRACT_VERSIONS = tuple(
    getattr(mr, "LEGACY_ARTIFACT_CONTRACT_VERSIONS", ("part2-task1-artifact-1",)))
LEGACY_FIT_MANIFEST_VERSIONS = ("pit-fit-manifest-0",)
DEFAULT_EARLIER_FIT_FOLDS = (1, 2, 3, 4)
TIE_TOLERANCE = 1e-9

REJECTION_REASONS = (
    "missing_baseline", "missing_component_head", "missing_head",
    "duplicate_component", "duplicate_case", "canonical_identity_mismatch",
    "case_join_mismatch", "duplicate_outcome_mismatch", "outcome_mismatch",
    "case_weight_mismatch", "outcome_weight_mismatch", "out_of_fold_required",
    "fit_cutoff_leakage", "folds_5_6_fit_leakage", "missing_earlier_fold_coverage",
    "same_block_fit", "pseudo_fold_substitution", "fit_fold_mismatch",
    "missing_fold_metadata", "outcome_evidence_invalid", "outcome_dnp_scored",
    "outcome_provisional_unverified", "outcome_corrupt", "actual_score_mismatch",
    "score_mismatch", "incompatible_scoring", "mixed_scoring_versions",
    "incompatible_representation", "score_only_in_rescoreable_ensemble",
    "box_lines_invalid", "minutes_invalid", "score_only_box_leak",
    "mixed_status_semantics", "official_zero_invalid", "official_override_invalid",
    "excluded_with_draws", "fallback_metadata_missing",
    "fallback_metadata_mismatch", "fallback_fabricated_zero", "fallback_authority",
    "missing_fit_manifest", "missing_artifact_cutoff", "placeholder_artifact",
    "legacy_artifact", "stale_artifact", "artifact_manifest_mismatch",
    "artifact_cutoff_leakage", "calibration_cutoff_leakage",
    "incompatible_fit_manifest", "non_authoritative_fit",
    "missing_weight_fit_evidence", "weight_artifact_after_origin",
    "missing_calibration_fit_evidence", "calibration_artifact_after_origin",
    "weights_not_simplex", "weight_component_mismatch",
    "effective_weight_mismatch", "weekly_coverage_mismatch",
    "split_manifest_mismatch", "stale_split_manifest",
    "package_version_unsupported", "invalid_package",
    "activation_not_allowed", "synthetic_real_evidence_conflict",
)


class EnsembleEvidenceError(ValueError):
    """Typed strict package validation rejection."""

    def __init__(self, code, message, **details):
        self.code = str(code)
        self.reason = self.code
        self.details = details
        text = f"{self.code}: {message}" if message else self.code
        super().__init__(text)

    def to_dict(self):
        return {
            "code": self.code,
            "reason": self.reason,
            "message": str(self),
            "details": _json_safe(self.details),
        }


def _fail(code, message, **details):
    raise EnsembleEvidenceError(code, message, **details)


# ---------------------------------------------------------------------------
# Small deterministic/JSON helpers

def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_json_safe(item) for item in value)
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite float cannot be serialized")
        if value == 0.0:
            return 0.0
        return value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Counter):
        return {str(key): int(count) for key, count in sorted(value.items())}
    return value


def _canonical_json(value):
    return json.dumps(_json_safe(value), sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def _sha256_json(value):
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _sha256_value(value):
    try:
        return _sha256_json(value)
    except ValueError:
        return None


def _day(value, label="date"):
    text = str(value or "").strip()
    if len(text) < 10:
        _fail("invalid_package", f"{label} must be an ISO date YYYY-MM-DD")
    try:
        return date.fromisoformat(text[:10]).isoformat()
    except ValueError:
        _fail("invalid_package", f"{label} must be an ISO date YYYY-MM-DD: {value!r}")


def _finite_number(value, label, code="invalid_package"):
    if isinstance(value, (bool, np.bool_)):
        _fail(code, f"{label} must be a finite number, not boolean")
    try:
        number = float(value)
    except (TypeError, ValueError):
        _fail(code, f"{label} must be a finite number")
    if not math.isfinite(number):
        _fail(code, f"{label} must be finite")
    return number


def _mapping(value, label, code="invalid_package"):
    if not isinstance(value, dict):
        _fail(code, f"{label} must be a mapping")
    return value


def _looks_like_dependence_ledger(value, path=""):
    if not isinstance(value, dict):
        return False
    path_text = str(path).casefold()
    path_hint = any(token in path_text for token in (
        "dependence", "residual", "dependencepriorresidualrows"))
    version = str(value.get("ledgerVersion") or "").casefold()
    identity_version = str(value.get("identityVersion") or "").casefold()
    if version:
        return version.startswith("c23b-")
    if identity_version:
        return identity_version.startswith("c23b-")
    identity = value.get("identity")
    if isinstance(identity, dict):
        identity_version = str(
            identity.get("ledgerVersion") or identity.get("identityVersion")
            or "").casefold()
        if identity_version.startswith("c23b-"):
            return True
        if path_hint or any(key in identity for key in (
                "rowsSha256", "currentBlockId", "sourceFoldCounts",
                "currentFitInformationCutoff", "predictionPackageSha256",
                "allRowsStrictlyEarlierThanCurrentOrigin",
                "currentBlockManifestSha256")):
            return True
    if "rowsSha256" in value and path_hint and any(
            key in value for key in (
                "rowCount", "maxInputAvailability", "authoritative",
                "fixtureMarker", "currentFitInformationCutoff",
                "currentBlockManifestSha256", "sourceFoldCounts",
                "unavailableReason")):
        return True
    return False


def _iter_dependence_ledgers(document, *, path="root", depth=0, seen=None,
                             skip_data=True):
    if depth > 8 or not isinstance(document, (dict, list, tuple)):
        return
    if seen is None:
        seen = set()
    object_id = id(document)
    if object_id in seen:
        return
    seen.add(object_id)
    if isinstance(document, dict):
        if _looks_like_dependence_ledger(document, path=path):
            yield path, document
            if any(key in document for key in ("identity", "rows",
                                               "diagnosticRows")):
                document = {k: v for k, v in document.items()
                            if k not in ("identity", "rows", "diagnosticRows")}
        for key, value in document.items():
            norm = str(key).casefold()
            if skip_data and norm in (
                    "box", "boxscoredraws", "minutes", "minutesdraws",
                    "scoredraws", "features", "featurevector", "arrays",
                    "lineTable".casefold(), "drawlineindex", "residualrates",
                    "predicted", "actual", "entries", "cases", "predictions",
                    "rows"):
                continue
            if isinstance(value, (dict, list, tuple)):
                yield from _iter_dependence_ledgers(
                    value, path=f"{path}.{key}", depth=depth + 1,
                    seen=seen, skip_data=skip_data)
    else:
        for index, value in enumerate(document[:2000]):
            if isinstance(value, (dict, list, tuple)):
                yield from _iter_dependence_ledgers(
                    value, path=f"{path}[{index}]", depth=depth + 1,
                    seen=seen, skip_data=skip_data)
    seen.discard(object_id)


def _is_dependence_report_summary(entry, path):
    if not isinstance(entry, dict):
        return False
    if "identity" in entry:
        return False
    if isinstance(entry.get("rows"), list):
        return False
    path_text = str(path).casefold()
    return (path_text.endswith(".dependence.ledger")
            or ".dependence.ledger." in path_text
            or path_text.endswith("dependence.ledger")
            or path_text.endswith(".ledger_summary")
            or ".ledger_summary." in path_text)


def _dependence_ledger_summary_compare(summary, report, *, path, context):
    """A compact reporting summary may not claim values different from rows."""
    if not isinstance(summary, dict):
        return
    identity = report.get("_identity_used") or {}
    expected_values = {
        "ledgerVersion": report.get("ledgerVersion"),
        "rowsSha256": report.get("rowsSha256"),
        "rowCount": report.get("rowCount"),
        "maxInputAvailability": report.get("maxInputAvailability"),
        "maxKnownTimestampUsed": report.get("maxKnownTimestampUsed"),
        "currentFitInformationCutoff": report.get(
            "currentFitInformationCutoff"),
        "currentFitInformationCutoffBoundary": report.get(
            "currentFitInformationCutoffBoundary"),
        "currentBlockManifestSha256": identity.get(
            "currentBlockManifestSha256"),
        "authoritative": report.get("authoritative"),
        "fixtureMarker": report.get("fixtureMarker"),
        "predictionPackageSha256": identity.get("predictionPackageSha256"),
        "diagnosticRowCount": identity.get("diagnosticRowCount"),
        "unavailableReason": identity.get("unavailableReason"),
        "evidenceKind": identity.get("evidenceKind"),
        "syntheticOnly": identity.get("syntheticOnly"),
        "notRealEvidence": identity.get("notRealEvidence"),
    }
    for key, expected in expected_values.items():
        if key not in summary:
            continue
        actual = summary.get(key)
        if expected is None and actual is None:
            continue
        if key in ("maxInputAvailability", "maxKnownTimestampUsed",
                   "currentFitInformationCutoff",
                   "currentFitInformationCutoffBoundary"):
            if actual in (None, "") or expected in (None, ""):
                if actual != expected:
                    _fail("dependence_rows_tamper",
                          f"{context}: compact residual report summary {key} "
                          "disagrees with validated ledger", path=path)
                continue
            try:
                if replay.parse_timestamp(actual) != replay.parse_timestamp(
                        expected):
                    _fail("dependence_rows_tamper",
                          f"{context}: compact residual report summary {key} "
                          "disagrees with validated ledger", path=path)
            except Exception:
                _fail("dependence_rows_tamper",
                      f"{context}: compact residual report summary {key} "
                      "invalid", path=path)
            continue
        if key == "rowCount":
            try:
                if int(actual) != int(expected):
                    _fail("dependence_rows_tamper",
                          f"{context}: compact residual report summary {key} "
                          "disagrees with validated ledger", path=path)
            except (TypeError, ValueError):
                _fail("dependence_rows_tamper",
                      f"{context}: compact residual report summary {key} "
                      "invalid", path=path)
            continue
        if actual != expected:
            _fail("dependence_rows_tamper",
                  f"{context}: compact residual report summary {key} "
                  "disagrees with validated ledger", path=path)


def _validate_dependence_ledgers(
        document, *, context, require_authoritative=False,
        evaluated_membership=None, scoring_version=None,
        scoring_weights=None, feature_version=None, league_id=None,
        rows_resolver=None, source_base_dir=None,
        expected_model_version=None, full_ledger_index=None):
    """Validate any C23b/D21 residual/dependence ledger present in a document."""
    leaves = [(path, leaf) for path, leaf in _iter_dependence_ledgers(
        document, skip_data=True)]
    if not leaves:
        return {"present": False, "validatedCount": 0}
    try:
        from . import ml_components_a09d as a09d
    except Exception as error:  # pragma: no cover - defensive
        _fail("dependence_ledger_unavailable",
              f"{context}: cannot import residual ledger validator: {error}")

    def _entry_pairs(path, leaf):
        if isinstance(leaf, dict) and not (
                "identity" in leaf or "ledgerVersion" in leaf
                or "identityVersion" in leaf or "rowsSha256" in leaf):
            return [(key, value) for key, value in leaf.items()
                    if isinstance(value, dict)]
        return [(None, leaf)]

    # Index full ledgers so compact per-record reporting summaries can be
    # checked against the exact validated rows rather than trusted alone.
    # When callers validate several documents of one package they may share a
    # single index so a per-record summary can be compared with the full
    # ledger included elsewhere in the package.
    full_ledgers = (full_ledger_index
                    if isinstance(full_ledger_index, dict) else {})
    for path, leaf in leaves:
        if _is_dependence_report_summary(leaf, path):
            continue
        for block_id, entry in _entry_pairs(path, leaf):
            if not isinstance(entry, dict):
                continue
            rows = entry.get("rows")
            identity = entry.get("identity") if isinstance(
                entry.get("identity"), dict) else entry
            if isinstance(rows, list) and rows:
                rows_sha = identity.get("rowsSha256")
                if rows_sha not in (None, ""):
                    bucket = full_ledgers.setdefault(str(rows_sha), [])
                    if not any(item[2] is entry for item in bucket):
                        bucket.append((path, block_id, entry, identity))

    ledger_kwargs = {
        "evaluated_membership": evaluated_membership,
        "scoring_version": scoring_version,
        "scoring_weights": scoring_weights,
        "feature_version": feature_version,
        "league_id": league_id,
        "rows_resolver": rows_resolver,
        "source_base_dir": source_base_dir,
        "expected_model_version": expected_model_version,
    }

    def _validate_one(entry, *, path, block_id, require_auth, report_only=False):
        entry_identity = entry.get("identity") if isinstance(
            entry, dict) and isinstance(entry.get("identity"), dict) else entry
        entry_strict_scope = bool(
            require_auth or (isinstance(entry_identity, dict)
                             and entry_identity.get("authoritative") is True))
        try:
            report = a09d.validate_dependence_residual_ledger(
                entry,
                require_authoritative=bool(require_auth),
                current_block_id=block_id,
                current_block_membership=ledger_kwargs["evaluated_membership"],
                expected_scoring_version=ledger_kwargs["scoring_version"],
                expected_scoring_weights=ledger_kwargs["scoring_weights"],
                expected_feature_version=ledger_kwargs["feature_version"],
                expected_model_version=ledger_kwargs["expected_model_version"],
                expected_league_id=(
                    ledger_kwargs["league_id"]
                    if entry_strict_scope else None),
                rows_resolver=ledger_kwargs["rows_resolver"],
                source_base_dir=ledger_kwargs["source_base_dir"],
                context=f"{context} {path}")
        except a09d.A09DEvidenceError as error:
            _fail(error.code or "dependence_evidence_invalid",
                  f"{context}: {error}", path=path)
        except ValueError as error:
            _fail("dependence_evidence_invalid",
                  f"{context}: {error}", path=path)
        return report

    validated = []
    for path, leaf in leaves:
        if _is_dependence_report_summary(leaf, path):
            rows_sha = leaf.get("rowsSha256")
            matches = full_ledgers.get(str(rows_sha), []) if rows_sha else []
            if matches:
                validated_match = None
                for full_path, full_block_id, full_entry, full_identity in matches:
                    report = _validate_one(
                        full_entry, path=full_path, block_id=full_block_id,
                        require_auth=require_authoritative)
                    report = copy.deepcopy(report)
                    report["_identity_used"] = copy.deepcopy(full_identity)
                    if validated_match is None:
                        validated_match = report
                        _dependence_ledger_summary_compare(
                            leaf, report, path=path, context=context)
                    else:
                        if report.get("rowsSha256") != validated_match.get(
                                "rowsSha256"):
                            _fail("dependence_rows_tamper",
                                  f"{context}: compact residual report summary "
                                  "matches conflicting full ledgers", path=path)
                report = copy.deepcopy(validated_match)
                report.pop("_identity_used", None)
                report["path"] = path
                report["matchedFullLedgerPath"] = matches[0][0]
                report["compactReportSummary"] = True
                validated.append({
                    "path": path, "blockId": report.get("blockId"),
                    "ledgerVersion": report.get("ledgerVersion"),
                    "rowCount": report.get("rowCount"),
                    "rowsSha256": report.get("rowsSha256"),
                    "authoritative": report.get("authoritative"),
                    "fixtureMarker": report.get("fixtureMarker"),
                    "legacy": report.get("legacy"),
                    "summaryOnly": report.get("summaryOnly"),
                    "emptyUnavailable": report.get("emptyUnavailable"),
                    "available": report.get("available"),
                    "rowsPresent": report.get("rowsPresent"),
                    "rowsResolvedFrom": report.get("rowsResolvedFrom"),
                    "unavailableReason": report.get("unavailableReason"),
                    "fallbackProvenance": copy.deepcopy(
                        report.get("fallbackProvenance")),
                    "checks": copy.deepcopy(report.get("checks")),
                    "unavailableChecks": list(
                        report.get("unavailableChecks") or []),
                    "outcomeRevisions": copy.deepcopy(
                        report.get("outcomeRevisions")),
                    "outcomeRevisionsSha256": report.get(
                        "outcomeRevisionsSha256"),
                    "scoringIdentity": copy.deepcopy(
                        report.get("scoringIdentity")),
                    "membershipVerifiedAgainstConsumer": report.get(
                        "membershipVerifiedAgainstConsumer"),
                    "matchedFullLedgerPath": matches[0][0],
                    "compactReportSummary": True,
                })
                continue
            row_count = leaf.get("rowCount")
            try:
                row_count_int = int(row_count) if row_count not in (
                    None, "") else None
            except (TypeError, ValueError):
                row_count_int = None
            claims_nonempty = row_count_int is not None and row_count_int > 0
            if claims_nonempty and (
                    leaf.get("authoritative") is True or
                    bool(require_authoritative)):
                _fail("residual_ledger_rows_unresolved",
                      f"{context}: compact residual report summary claims "
                      "nonempty authoritative evidence without exact rows",
                      path=path)
        entries = _entry_pairs(path, leaf)
        entry_require_auth = (
            False if _is_dependence_report_summary(leaf, path)
            else require_authoritative)
        for block_id, entry in entries:
            report = _validate_one(
                entry, path=path, block_id=block_id,
                require_auth=entry_require_auth)
            report = copy.deepcopy(report)
            report["_identity_used"] = copy.deepcopy(
                entry.get("identity") if isinstance(
                    entry.get("identity"), dict) else entry)
            if _is_dependence_report_summary(entry, path):
                _dependence_ledger_summary_compare(
                    entry, report, path=path, context=context)
            report.pop("_identity_used", None)
            validated.append({
                "path": path, "blockId": report.get("blockId"),
                "ledgerVersion": report.get("ledgerVersion"),
                "rowCount": report.get("rowCount"),
                "rowsSha256": report.get("rowsSha256"),
                "authoritative": report.get("authoritative"),
                "fixtureMarker": report.get("fixtureMarker"),
                "legacy": report.get("legacy"),
                "summaryOnly": report.get("summaryOnly"),
                "emptyUnavailable": report.get("emptyUnavailable"),
                "available": report.get("available"),
                "rowsPresent": report.get("rowsPresent"),
                "rowsResolvedFrom": report.get("rowsResolvedFrom"),
                "unavailableReason": report.get("unavailableReason"),
                "fallbackProvenance": copy.deepcopy(
                    report.get("fallbackProvenance")),
                "checks": copy.deepcopy(report.get("checks")),
                "unavailableChecks": list(report.get("unavailableChecks")
                                          or []),
                "outcomeRevisions": copy.deepcopy(
                    report.get("outcomeRevisions")),
                "outcomeRevisionsSha256": report.get(
                    "outcomeRevisionsSha256"),
                "scoringIdentity": copy.deepcopy(report.get("scoringIdentity")),
                "membershipVerifiedAgainstConsumer": report.get(
                    "membershipVerifiedAgainstConsumer"),
            })
    return {"present": True, "validatedCount": len(validated),
            "ledgers": validated}

def _week_block(day):
    return mr._week_block(day) if hasattr(mr, "_week_block") else (
        "{}-W{:02d}".format(*date.fromisoformat(str(day)[:10]).isocalendar()[:2]))


def _iso_week_bounds(week_block):
    # ``YYYY-Www`` -> Monday/Sunday ISO dates.
    year_text, week_text = str(week_block).split("-W", 1)
    monday = date.fromisocalendar(int(year_text), int(week_text), 1)
    return monday.isoformat(), (monday + timedelta(days=6)).isoformat()


def _fold_spec_by_number(number):
    try:
        value = int(number)
    except (TypeError, ValueError):
        return None
    for item in mf.ROLLING_FOLDS:
        if int(item["fold"]) == value:
            return {
                "fold": int(item["fold"]),
                "trainEnd": str(item["trainEnd"])[:10],
                "validationStart": str(item["validationStart"])[:10],
                "validationEnd": str(item["validationEnd"])[:10],
            }
    return None


def _canonical_fold_for_date(target_day):
    matches = []
    for item in mf.ROLLING_FOLDS:
        if (str(item["validationStart"])[:10] <= target_day
                <= str(item["validationEnd"])[:10]):
            matches.append({
                "fold": int(item["fold"]),
                "trainEnd": str(item["trainEnd"])[:10],
                "validationStart": str(item["validationStart"])[:10],
                "validationEnd": str(item["validationEnd"])[:10],
            })
    return matches[0] if len(matches) == 1 else None


def _normalize_fold_payload(value, label):
    if value is None:
        return None
    if isinstance(value, dict):
        provided = dict(value)
        for key in ("fold", "trainEnd", "validationStart", "validationEnd"):
            if provided.get(key) in (None, ""):
                _fail("invalid_package", f"{label} missing {key}")
        try:
            provided["fold"] = int(provided["fold"])
        except (TypeError, ValueError):
            _fail("invalid_package", f"{label} fold must be an integer")
        for key in ("trainEnd", "validationStart", "validationEnd"):
            provided[key] = _day(provided[key], f"{label}.{key}")
        return provided
    if isinstance(value, (int, np.integer)):
        return _fold_spec_by_number(int(value))
    text = str(value).strip()
    if not text:
        return None
    if text.startswith("fold_"):
        text = text.split("_", 1)[1]
    try:
        return _fold_spec_by_number(int(text))
    except ValueError:
        _fail("invalid_package", f"{label} has invalid fold identifier {value!r}")


def _same_fold_spec(left, right):
    if left is None or right is None:
        return left is right
    return all(int(left["fold"]) == int(right["fold"])
               if key == "fold" else str(left[key]) == str(right[key])
               for key in ("fold", "trainEnd", "validationStart", "validationEnd"))


def _is_real_evidence(evidence_kind):
    return str(evidence_kind or "").casefold() in {
        str(item).casefold() for item in REAL_EVIDENCE_KINDS}


def _legacy_or_stale_version(value, current, label, *, legacy_values=()):
    text = str(value or "").strip()
    if not text:
        return
    if current is not None and text == str(current):
        return
    if text in legacy_values or str(value).endswith("-1") and str(current).endswith("-2"):
        _fail("legacy_artifact", f"{label} {value!r} is a legacy version; "
              f"refit/re-export under {current!r}")
    _fail("stale_artifact", f"{label} {value!r} does not match current {current!r}")


def _check_artifact_version_fields(source, context):
    if not isinstance(source, dict):
        return
    current_artifact = getattr(mr, "ARTIFACT_CONTRACT_VERSION", None)
    legacy_artifact = LEGACY_ARTIFACT_CONTRACT_VERSIONS
    for key in ("artifactContractVersion", "artifactVersion"):
        if source.get(key) not in (None, ""):
            value = str(source[key])
            if current_artifact is not None and value == str(current_artifact):
                continue
            if value in legacy_artifact:
                _fail("legacy_artifact", f"{context}: {key} {value!r} is a legacy "
                      f"artifact contract; refit/re-export under {current_artifact!r}")
            _fail("stale_artifact", f"{context}: {key} {value!r} does not match "
                  f"current {current_artifact!r}")
    artifact = source.get("artifact")
    if isinstance(artifact, dict):
        for key in ("contractVersion", "artifactContractVersion", "schemaVersion"):
            value = artifact.get(key)
            if value in (None, ""):
                continue
            if current_artifact is not None and str(value) == str(current_artifact):
                continue
            if str(value) in legacy_artifact:
                _fail("legacy_artifact", f"{context}: artifact {key} {value!r} is "
                      f"legacy; refit/re-export under {current_artifact!r}")
            if key == "schemaVersion" and str(value) in ("1", 1):
                # A01a artifact schema envelope is version 1 in v2 contract.
                continue
            _fail("stale_artifact", f"{context}: artifact {key} {value!r} does "
                  f"not match {current_artifact!r}")
        _check_artifact_version_fields(artifact, f"{context}.artifact")


def _normalize_required_version(value, label):
    if value in (None, ""):
        return None
    return str(value)


# ---------------------------------------------------------------------------
# Synthetic package builder (synthetic contract fixture only)

def _synthetic_box_line(base="low"):
    line = {field: 0 for field in model_module.COUNTS}
    if base == "low":
        line.update({
            "pts": 12, "fgm": 5, "fga": 10, "fg3m": 1, "fg3a": 3,
            "ftm": 1, "fta": 2, "oreb": 1, "dreb": 4, "ast": 2, "stl": 1,
            "blk": 0, "tov": 1, "pf": 2, "tf": 0, "ff": 0,
        })
    elif base == "mid":
        line.update({
            "pts": 20, "fgm": 8, "fga": 16, "fg3m": 2, "fg3a": 5,
            "ftm": 2, "fta": 2, "oreb": 2, "dreb": 5, "ast": 3, "stl": 1,
            "blk": 1, "tov": 1, "pf": 1, "tf": 0, "ff": 0,
        })
    elif base == "high":
        line.update({
            "pts": 31, "fgm": 11, "fga": 20, "fg3m": 4, "fg3a": 8,
            "ftm": 5, "fta": 6, "oreb": 1, "dreb": 7, "ast": 6, "stl": 2,
            "blk": 1, "tov": 2, "pf": 2, "tf": 1, "ff": 0,
        })
    elif base == "zero":
        pass
    else:
        raise ValueError(f"unknown synthetic box line: {base}")
    return line


def _box_fields_lists(lines):
    fields = {field: [int(line[field]) for line in lines]
              for field in model_module.COUNTS}
    return fields


def _score_line(line, weights, minutes=None):
    return float(sl.score_scoring_line(
        {field: int(line[field]) for field in model_module.COUNTS},
        dict(weights), minutes=minutes))


def _synthetic_fit_manifest(*, component_id, fold, fit_cutoff, training_ids,
                            date_from, date_to, model_version=None,
                            calibration_version="synthetic-calibration-1",
                            preprocessing_version="synthetic-preprocessing-1",
                            feature_version=None, extra_cutoffs=None,
                            execution_timestamp="2026-12-22T00:00:00+00:00"):
    cutoff_res = replay.resolve_cutoff(fit_cutoff, label="fitInformationCutoff")
    latest = cutoff_res["latestIncludedDate"]
    available_dt = replay.parse_timestamp(cutoff_res["boundary"]) - timedelta(hours=1)
    available = available_dt.isoformat()
    inputs = [{
        "source": "synthetic_fixture_input",
        "revisionId": f"synthetic-revision-{component_id}-fold-{fold}",
        "availableAt": available,
        "evidenceQuality": "recorded_observation",
    }]
    cutoffs = {
        "component": fit_cutoff,
        "calibration_transform": fit_cutoff,
        "threshold_grid": fit_cutoff,
        "feature_imputer": fit_cutoff,
        "preprocessing": fit_cutoff,
    }
    if extra_cutoffs:
        cutoffs.update(extra_cutoffs)
    return replay.make_fit_manifest(
        fit_information_cutoff=fit_cutoff,
        max_input_availability=available,
        max_input_availability_quality="recorded_observation",
        max_input_availability_source="supplied",
        training_outcome_ids=list(training_ids),
        training_outcome_date_range={"from": date_from, "to": date_to},
        model_version=model_version or f"synthetic-{component_id}-model-1",
        calibration_version=calibration_version,
        preprocessing_version=preprocessing_version,
        feature_version=feature_version or mf.FEATURE_VERSION,
        fit_type="retrospective_reconstruction",
        retrospective=True,
        execution_timestamp=execution_timestamp,
        inputs=inputs,
        artifact_cutoffs=cutoffs,
        calibration_information_cutoff=fit_cutoff,
    )


def _synthetic_case_specs():
    """Return deterministic synthetic case specifications across folds 1-6.

    Every row is synthetic contract data (no real player/game evidence).
    Folds 1-4 each carry two distinct ISO weeks/games; one outcome has a
    repeated lead origin (weights .5/.5) to exercise canonical duplicate-outcome
    handling.  Development folds 5-6 include one multi-game player-week, one
    one-game week, one verified DNP outcome and one official Out override.
    """
    specs = []

    def add(key, fold, target_day, player, game, *, outcome_kind="played",
            line="low", case_weight=1.0, lead_days=2, split=None,
            origin_override=None, extra=None):
        origin_day = date.fromisoformat(target_day) - timedelta(days=lead_days)
        origin = origin_override or (origin_day.isoformat() + "T12:00:00+00:00")
        spec = {
            "key": key, "fold": fold, "targetDate": target_day,
            "origin": origin, "playerId": player, "gameId": game,
            "outcomeKind": outcome_kind, "line": line,
            "caseWeight": float(case_weight),
            "split": split or ("fold_validation" if fold <= 4 else "development"),
            "roleBucket": ("starter" if sum(ord(ch) for ch in str(player)) % 2 == 0
                           else "bench"),
            "historyBucket": "history_3_9",
            "leadBucket": "lead_0_48h",
        }
        if extra:
            spec.update(extra)
        specs.append(spec)

    # Folds 1-4: two distinct weeks/games per fold + repeated lead for fold 1.
    fold_days = {
        1: ("2026-01-05", "2026-01-19"),
        2: ("2026-02-02", "2026-02-16"),
        3: ("2026-03-02", "2026-03-16"),
        4: ("2026-04-06", "2026-04-20"),
    }
    for fold, days in fold_days.items():
        for idx, day in enumerate(days):
            add(f"f{fold}_{idx}", fold, day, f"p{fold}{idx}w", f"g{fold}{idx}w",
                line=("low", "mid", "high", "low")[idx])
    # Repeated lead origin for the same fold-1 outcome (same outcomeId, distinct caseId).
    add("f1_0_lead", 1, "2026-01-05", "p10w", "g10w", line="low",
        case_weight=0.5, lead_days=4)
    specs[0]["caseWeight"] = 0.5
    # Verified DNP outcome in fold 1 (never scored as zero).
    add("f1_dnp", 1, "2026-01-12", "p1dnp", "g1dnp", outcome_kind="dnp")
    # Development fold 5: multi-game player-week (same player, two games, one week).
    add("dev_multi_1", 5, "2026-10-05", "pdevmulti", "gdevm1", line="low")
    add("dev_multi_2", 5, "2026-10-08", "pdevmulti", "gdevm2", line="mid")
    # Development fold 5: one-game player.
    add("dev_single", 5, "2026-10-19", "pdevsingle", "gdevs1", line="high")
    # Development fold 6: official Out override and another one-game player.
    add("dev_official", 6, "2026-11-03", "pdevout", "gdevout",
        outcome_kind="official", line="zero")
    add("dev_f6", 6, "2026-11-10", "pdevf6", "gdevf6", line="mid")
    return specs


def build_synthetic_evidence_package(*, ensemble_kind="score_only",
                                     scoring_weights=None, scoring_version=None,
                                     league_id=None, include_weights=True,
                                     include_calibration=True,
                                     min_draw_count=4):
    """Build a small valid synthetic A10a package (NOT real evidence).

    The returned mapping carries ``syntheticOnly=True``/``notRealEvidence=True``
    and provenance markers.  It is intentionally small but covers folds 1-4,
    development folds 5/6, repeated lead origin weighting, fallback, exclusion,
    verified DNP, official status zero, exact fixtures and a multi-game weekly
    case.  No real fit/selection is performed; weights are fixed synthetic
    constants used only for contract tests.
    """
    scoring_weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    scoring_version = scoring_version or model_module.scoring_version(scoring_weights)
    if model_module.scoring_version(scoring_weights) != scoring_version:
        _fail("incompatible_scoring",
              "synthetic scoringVersion disagrees with scoringWeights")
    league_id = str(league_id or mr.PRIMARY_LEAGUE["leagueId"])
    if ensemble_kind not in me.ENSEMBLE_KINDS:
        _fail("incompatible_representation",
              f"unsupported synthetic ensembleKind {ensemble_kind!r}")
    component_ids = (
        ["released_baseline", "task2_direct_score", "task3_forest_box"]
        if ensemble_kind == "score_only"
        else ["released_baseline", "task3_forest_box"])
    component_meta = {
        "released_baseline": {
            "componentVersion": "synthetic-released-baseline-1",
            "componentRole": "released_baseline",
            "outputKind": "rescoreable_box",
        },
        "task2_direct_score": {
            "componentVersion": "synthetic-task2-direct-1",
            "componentRole": "task2_direct_score",
            "outputKind": "score_only",
        },
        "task3_forest_box": {
            "componentVersion": "synthetic-task3-forest-1",
            "componentRole": "task3_forest_box",
            "outputKind": "rescoreable_box",
        },
    }
    specs = _synthetic_case_specs()
    max_fold = 6
    fold_outcome_ids = defaultdict(set)
    for spec in specs:
        spec["targetDate"] = _day(spec["targetDate"], "targetDate")
        spec["origin"] = replay.canonical_origin(spec["origin"])
        spec["caseId"] = replay.case_id(
            spec["origin"], spec["targetDate"], spec["playerId"], spec["gameId"])
        spec["outcomeId"] = mf.outcome_id(
            spec["targetDate"], spec["gameId"], spec["playerId"])
        fold_outcome_ids[int(spec["fold"])].add(spec["outcomeId"])
    # Fit manifests per fold: cutoff strictly before fold origins; training ids
    # only earlier folds (plus one synthetic pre-fold training id for fold 1).
    fold_manifests = {}
    training_ids_before_eval = sorted(
        {"synthetic_training_outcome|2025-12-01|ptrain|gtrain"}
        | set().union(*(fold_outcome_ids.get(fold, set())
                        for fold in range(1, min(4, max_fold) + 1))))
    for component_id in component_ids:
        manifests = {}
        earlier_ids = ["synthetic_training_outcome|2025-12-01|ptrain|gtrain"]
        for fold in range(1, max_fold + 1):
            spec = _fold_spec_by_number(fold)
            if fold <= 4:
                fit_cutoff = spec["trainEnd"] + "T23:59:59+00:00"
                date_from = mf.SPLIT_TRAINING[0]
                date_to = spec["trainEnd"]
                training_ids = list(earlier_ids)
            else:
                fit_cutoff = "2026-09-30T23:59:59+00:00"
                date_from = mf.SPLIT_TRAINING[0]
                date_to = "2026-09-30"
                training_ids = list(training_ids_before_eval)
            manifests[str(fold)] = _synthetic_fit_manifest(
                component_id=component_id, fold=fold,
                fit_cutoff=fit_cutoff,
                training_ids=training_ids,
                date_from=date_from, date_to=date_to)
            if fold <= 4:
                earlier_ids = sorted(
                    set(earlier_ids) | fold_outcome_ids.get(fold, set()))
        fold_manifests[component_id] = manifests

    line_map = {name: _synthetic_box_line(name)
                for name in ("low", "mid", "high", "zero")}
    # Synthetic B04 provenance/availability fields: these are explicitly
    # synthetic contract data, never real observations.  They let the B04
    # ledger exercise actual observed timestamps (never target-date derived)
    # while the package remains synthetic/diagnostic-only.
    for spec in specs:
        origin_dt = replay.parse_timestamp(spec["origin"])
        input_available = (origin_dt - timedelta(hours=1)).isoformat()
        spec["inputProvenance"] = mf.make_case_input_provenance(
            [{
                "source": "synthetic_fixture_input",
                "revisionId": f"synthetic-input:{spec['caseId']}",
                "availableAt": input_available,
                "evidenceQuality": "recorded_observation",
                "authoritative": True,
            }],
            origin=spec["origin"],
            player_id=spec["playerId"], game_id=spec["gameId"],
            target_date=spec["targetDate"])
        observed_dt = datetime.combine(
            date.fromisoformat(spec["targetDate"]) + timedelta(days=1),
            datetime.min.time(), tzinfo=timezone.utc).replace(hour=12)
        spec["outcomeObservedAt"] = observed_dt.isoformat()
        spec["caseUniverse"] = {
            "version": mf.CASE_UNIVERSE_VERSION,
            "targetIdentificationSource": "origin_known_player_game_universe",
            "retrospectiveMatchedCohort": False,
            "forecastOpportunity": True,
            "cohort": "synthetic_origin_universe",
            "diagnosticRetrospective": False,
            "originIdentityCertified": True,
            "originMatchupCertified": True,
            "originKnownPlayerUniverse": True,
            "originKnownGameUniverse": True,
            "authoritativeTeamClaimEligible": True,
            "authoritativeMatchupClaimEligible": True,
            "authoritativeActivationEligible": True,
        }

    # Precompute outcome actual scores from complete coherent box lines.
    case_outcomes = {}
    for spec in specs:
        kind = spec["outcomeKind"]
        observed = spec["outcomeObservedAt"]
        revision_fields = {
            "revisionId": (
                f"synthetic-revision|{spec['outcomeId']}"),
            "revisionSource": "synthetic_fixture_builder",
            "revisionAvailableAt": observed,
            "revisionKnownFrom": observed,
            "revisionContractVersion": mf.REVISION_CONTRACT_VERSION,
            "outcomeRevisionVersion": mf.OUTCOME_REVISION_VERSION,
            "revisionProvenance": {
                "source": "synthetic_fixture_builder",
                "revisionId": f"synthetic-revision|{spec['outcomeId']}",
                "availableAt": observed,
                "knownFrom": observed,
                "dateOnly": False,
                "evidenceQuality": "recorded_observation",
                "authoritative": True,
                "diagnosticOnly": False,
            },
            "authoritative": True,
            "diagnosticOnly": False,
        }
        if kind == "played":
            line = line_map[spec["line"]]
            minutes = 32.5
            actual = _score_line(line, scoring_weights, minutes=minutes)
            outcome = {
                "outcomeId": spec["outcomeId"],
                "targetDate": spec["targetDate"],
                "gameId": spec["gameId"], "playerId": spec["playerId"],
                "status": "played", "playedVerified": True,
                "minutes": minutes, "min": minutes,
                "boxScore": {field: int(line[field]) for field in model_module.COUNTS},
                "disciplineVerified": True,
                "actualScore": actual, "actual": actual,
                "source": "synthetic_fixture_builder",
                **revision_fields,
            }
        elif kind == "dnp":
            outcome = {
                "outcomeId": spec["outcomeId"],
                "targetDate": spec["targetDate"],
                "gameId": spec["gameId"], "playerId": spec["playerId"],
                "status": "dnp", "playedVerified": False,
                "minutes": 0.0, "min": 0.0,
                "boxScore": None,
                "source": "synthetic_fixture_builder",
                **revision_fields,
            }
        elif kind == "official":
            outcome = {
                "outcomeId": spec["outcomeId"],
                "targetDate": spec["targetDate"],
                "gameId": spec["gameId"], "playerId": spec["playerId"],
                "status": "out", "playedVerified": False,
                "minutes": 0.0, "min": 0.0,
                "boxScore": None,
                "statusOverride": True,
                "knownStatus": {"category": "out", "label": "Out"},
                "actualScore": 0.0, "actual": 0.0,
                "source": "synthetic_fixture_builder",
                **revision_fields,
            }
        else:
            raise ValueError(f"unknown synthetic outcome kind: {kind}")
        case_outcomes[spec["caseId"]] = outcome

    # Component bundles/cases.
    bundles = {}
    for component_id in component_ids:
        meta = component_meta[component_id]
        output_kind = meta["outputKind"]
        records = []
        for spec in specs:
            kind = spec["outcomeKind"]
            outcome = copy.deepcopy(case_outcomes[spec["caseId"]])
            fold = int(spec["fold"])
            manifest = copy.deepcopy(fold_manifests[component_id][str(fold)])
            case_id = spec["caseId"]
            # Default usable prediction.
            if kind == "official":
                prediction = {
                    "candidateId": component_id,
                    "candidateVersion": meta["componentVersion"],
                    "outputKind": output_kind,
                    "status": "official_status_zero",
                    "forecastBasis": "official_status_zero",
                    "overrideApplied": True,
                    "coverage": {
                        "status": "official_status_zero",
                        "reason": "official_status_override",
                        "overrideApplied": True,
                    },
                    "scoringVersion": scoring_version,
                    "featureVersion": mf.FEATURE_VERSION,
                    "origin": spec["origin"], "gameId": spec["gameId"],
                    "playerId": spec["playerId"], "seed": 1000 + len(records),
                    "reason": "official_status_override",
                    "trainingCutoff": manifest["fitInformationCutoff"],
                }
                if output_kind == "score_only":
                    prediction["scoreDraws"] = [0.0] * min_draw_count
                    prediction["drawCount"] = min_draw_count
                else:
                    zero_fields = _box_fields_lists(
                        [_synthetic_box_line("zero") for _ in range(min_draw_count)])
                    prediction["boxScoreDraws"] = zero_fields
                    prediction["minutesDraws"] = [0.0] * min_draw_count
                    prediction["scoreDraws"] = [0.0] * min_draw_count
                    prediction["drawCount"] = min_draw_count
            else:
                # Deterministic draw values per component/case (synthetic).
                index = len(records)
                if output_kind == "score_only":
                    draws = [round(4.0 + ((index + j * 3) % 9) * 1.5, 4)
                             for j in range(min_draw_count)]
                    prediction = {
                        "candidateId": component_id,
                        "candidateVersion": meta["componentVersion"],
                        "outputKind": "score_only",
                        "status": "usable",
                        "scoringVersion": scoring_version,
                        "featureVersion": mf.FEATURE_VERSION,
                        "origin": spec["origin"], "gameId": spec["gameId"],
                        "playerId": spec["playerId"], "seed": 2000 + index,
                        "scoreDraws": draws,
                        "drawCount": len(draws),
                        "trainingCutoff": manifest["fitInformationCutoff"],
                        "coverage": {"status": "usable", "reason": "synthetic_usable"},
                    }
                    # Excluded missing-feature component case on one dev case.
                    if (component_id == "task2_direct_score"
                            and spec["key"] == "dev_single"):
                        prediction = {
                            "candidateId": component_id,
                            "candidateVersion": meta["componentVersion"],
                            "outputKind": "score_only",
                            "status": "excluded",
                            "scoringVersion": scoring_version,
                            "featureVersion": mf.FEATURE_VERSION,
                            "origin": spec["origin"], "gameId": spec["gameId"],
                            "playerId": spec["playerId"], "seed": 2000 + index,
                            "reason": "missing_feature_columns",
                            "trainingCutoff": manifest["fitInformationCutoff"],
                            "coverage": {
                                "status": "excluded",
                                "reason": "missing_feature_columns",
                            },
                            "evidenceError": {"reasonCode": "missing_feature_columns"},
                        }
                else:
                    line_names = ("low", "mid", "high", "low")
                    lines = [line_map[line_names[j % len(line_names)]]
                             for j in range(min_draw_count)]
                    box = _box_fields_lists(lines)
                    minutes = [30.0 + 1.5 * (j % 20)
                               for j in range(min_draw_count)]
                    scores = [_score_line(lines[j], scoring_weights, minutes=minutes[j])
                              for j in range(min_draw_count)]
                    prediction = {
                        "candidateId": component_id,
                        "candidateVersion": meta["componentVersion"],
                        "outputKind": "rescoreable_box",
                        "status": "usable",
                        "scoringVersion": scoring_version,
                        "featureVersion": mf.FEATURE_VERSION,
                        "origin": spec["origin"], "gameId": spec["gameId"],
                        "playerId": spec["playerId"], "seed": 3000 + index,
                        "boxScoreDraws": box,
                        "minutesDraws": minutes,
                        "scoreDraws": scores,
                        "drawCount": len(lines),
                        "trainingCutoff": manifest["fitInformationCutoff"],
                        "coverage": {"status": "usable", "reason": "synthetic_usable"},
                    }
                    # Genuine delegated released fallback on one dev case.
                    if (component_id == "task3_forest_box"
                            and spec["key"] == "dev_f6"):
                        fallback_scores = [
                            _score_line(line_map["mid"], scoring_weights,
                                        minutes=31.0) for _ in range(min_draw_count)]
                        fallback_lines = [line_map["mid"] for _ in range(min_draw_count)]
                        prediction = {
                            "candidateId": component_id,
                            "candidateVersion": meta["componentVersion"],
                            "outputKind": "rescoreable_box",
                            "status": "fallback",
                            "scoringVersion": scoring_version,
                            "featureVersion": mf.FEATURE_VERSION,
                            "origin": spec["origin"], "gameId": spec["gameId"],
                            "playerId": spec["playerId"], "seed": 3000 + index,
                            "boxScoreDraws": _box_fields_lists(fallback_lines),
                            "minutesDraws": [31.0] * min_draw_count,
                            "scoreDraws": fallback_scores,
                            "drawCount": min_draw_count,
                            "reason": "component_unavailable_released_fallback",
                            "trainingCutoff": manifest["fitInformationCutoff"],
                            "coverage": {
                                "status": "fallback",
                                "reason": "component_unavailable_released_fallback",
                                "fallback": {
                                    "source": "released_model",
                                    "version": "synthetic-released-provider-1",
                                    "reason": "component_unavailable_released_fallback",
                                    "usableDrawCount": min_draw_count,
                                    "scoringVersion": scoring_version,
                                    "scoringWeightsSha256": mpc.scoring_identity(
                                        scoring_version, scoring_weights)[
                                            "scoringWeightsSha256"],
                                    "scoringIdentity": mpc.scoring_identity(
                                        scoring_version, scoring_weights),
                                    "delegatedToReleased": True,
                                    "independentEvidence": False,
                                },
                            },
                            "fallbackMetadata": mpc.build_fallback_metadata(
                                source="released_model",
                                version="synthetic-released-provider-1",
                                reason="component_unavailable_released_fallback",
                                usable_draw_count=min_draw_count,
                                scoring_version=scoring_version,
                                scoring_weights=scoring_weights,
                                delegated_to_released=True),
                        }
            # Add A04a predictionOutcome for available outputs (synthetic contract).
            if prediction.get("status") not in ("excluded",):
                try:
                    prediction["predictionOutcome"] = mpc.build_prediction_outcome(
                        prediction, scoring_weights=scoring_weights)
                except Exception:
                    pass
            record = {
                "caseId": case_id, "outcomeId": spec["outcomeId"],
                "origin": spec["origin"], "targetDate": spec["targetDate"],
                "gameId": spec["gameId"], "playerId": spec["playerId"],
                "featureVersion": mf.FEATURE_VERSION,
                "originVersion": replay.ORIGIN_VERSION,
                "leagueId": league_id, "scoringVersion": scoring_version,
                "caseWeight": float(spec["caseWeight"]),
                "outOfFold": True,
                "fold": fold,
                "foldInfo": _fold_spec_by_number(fold),
                "split": spec["split"],
                "evaluationSplit": spec["split"],
                "trainingCutoff": manifest["fitInformationCutoff"],
                "fitManifest": copy.deepcopy(manifest),
                "calibrationCutoff": manifest["fitInformationCutoff"],
                "artifactCutoffs": copy.deepcopy(manifest["artifactCutoffs"]),
                "roleBucket": spec["roleBucket"],
                "historyBucket": spec["historyBucket"],
                "leadBucket": spec["leadBucket"],
                "historyGames": 6,
                "originLeadHours": 48.0,
                "inputProvenance": copy.deepcopy(spec["inputProvenance"]),
                "caseUniverse": copy.deepcopy(spec["caseUniverse"]),
                "outcomeRevisionId": outcome.get("revisionId"),
                "outcomeObservedAt": spec["outcomeObservedAt"],
                "outcome": outcome,
                "prediction": prediction,
            }
            if spec["outcomeKind"] == "played":
                record["outcome"]["disciplineVerified"] = True
            records.append(record)
        bundles[component_id] = {
            "bundleVersion": me.BUNDLE_VERSION,
            "componentId": component_id,
            "componentVersion": meta["componentVersion"],
            "componentRole": meta["componentRole"],
            "outputKind": output_kind,
            "leagueId": league_id,
            "scoringVersion": scoring_version,
            "scoringWeights": dict(scoring_weights),
            "featureVersion": mf.FEATURE_VERSION,
            "originVersion": replay.ORIGIN_VERSION,
            "replayVersion": getattr(mr, "REPLAY_VERSION", None),
            "outputContractVersion": getattr(mr, "OUTPUT_CONTRACT_VERSION", None),
            "artifactContractVersion": getattr(mr, "ARTIFACT_CONTRACT_VERSION", None),
            "outOfFold": True,
            "trainingCutoff": None,
            "sourceVersions": {
                "synthetic": me.SYNTHETIC_FIXTURE_VERSION,
                "component": meta["componentVersion"],
            },
            "provenance": {
                "source": "synthetic_fixture_builder",
                "realEvidence": False,
                "syntheticOnly": True,
                "notRealEvidence": True,
            },
            "fitManifests": copy.deepcopy(fold_manifests[component_id]),
            "artifactCutoffs": {
                "component": fold_manifests[component_id]["1"]["fitInformationCutoff"],
                "calibration_transform":
                    fold_manifests[component_id]["1"]["fitInformationCutoff"],
            },
            "cases": records,
        }

    package = {
        "packageVersion": EVIDENCE_CONTRACT_VERSION,
        "evidenceKind": "synthetic_fixture",
        "syntheticOnly": True,
        "notRealEvidence": True,
        "ensembleKind": ensemble_kind,
        "leagueId": league_id,
        "scoringVersion": scoring_version,
        "scoringWeights": dict(scoring_weights),
        "featureVersion": mf.FEATURE_VERSION,
        "originVersion": replay.ORIGIN_VERSION,
        "baselineComponentId": "released_baseline",
        "componentIds": list(component_ids),
        "fallbackPolicy": "renormalize",
        "earlierFoldNumbers": list(DEFAULT_EARLIER_FIT_FOLDS),
        "components": bundles,
        "activationStatus": "experimental_not_activated",
        "provenance": {
            "source": "synthetic_fixture_builder",
            "syntheticOnly": True,
            "notRealEvidence": True,
        },
    }
    # Evaluation cases for artifact fit validation: folds 5/6 (development).
    eval_specs = [spec for spec in specs if int(spec["fold"]) > 4]
    eval_outcome_ids = sorted({spec["outcomeId"] for spec in eval_specs})
    eval_origins = [spec["origin"] for spec in eval_specs]
    earliest_eval_origin = min(eval_origins, key=replay.parse_timestamp)
    if include_weights:
        weight_cutoff = "2026-04-30T23:59:59+00:00"
        weight_manifest = _synthetic_fit_manifest(
            component_id="ensemble_weights", fold="weights",
            fit_cutoff=weight_cutoff,
            training_ids=sorted({spec["outcomeId"] for spec in specs
                                 if int(spec["fold"]) <= 4}),
            date_from=mf.SPLIT_TRAINING[0], date_to="2026-04-30",
            model_version="synthetic-ensemble-weights-model-1",
            extra_cutoffs={"ensemble_weights": weight_cutoff})
        weights = {
            "released_baseline": 0.5,
            "task2_direct_score": 0.2,
            "task3_forest_box": 0.3,
        }
        if ensemble_kind == "rescoreable_box":
            weights = {"released_baseline": 0.6, "task3_forest_box": 0.4}
        package["weights"] = {
            "weightMetadataVersion": me.WEIGHT_METADATA_VERSION,
            "ensembleVersion": me.ENSEMBLE_VERSION,
            "createdUtc": "2026-12-22T00:00:00Z",
            "evidenceKind": "synthetic_fixture",
            "activationStatus": "experimental_not_activated",
            "defaultModelUnchanged": True,
            "scoringVersion": scoring_version,
            "scoringWeights": dict(scoring_weights),
            "leagueId": league_id,
            "ensembleKind": ensemble_kind,
            "baselineComponentId": "released_baseline",
            "componentIds": list(component_ids),
            "weights": dict(weights),
            "weightsVector": [weights[cid] for cid in component_ids],
            "fitManifest": weight_manifest,
            "trainingCutoff": weight_manifest["fitInformationCutoff"],
            "artifactCutoffs": copy.deepcopy(weight_manifest["artifactCutoffs"]),
            "targetDateMax": "2026-04-30",
            "rawPredictiveDrawsRetained": False,
        }
    if include_calibration:
        calibration_cutoff = "2026-04-30T23:59:59+00:00"
        calibration_manifest = _synthetic_fit_manifest(
            component_id="calibration", fold="calibration",
            fit_cutoff=calibration_cutoff,
            training_ids=sorted({spec["outcomeId"] for spec in specs
                                 if int(spec["fold"]) <= 4}),
            date_from=mf.SPLIT_TRAINING[0], date_to="2026-04-30",
            model_version="synthetic-calibration-model-1",
            extra_cutoffs={"threshold_grid": calibration_cutoff})
        package["calibration"] = {
            "calibrationMetadataVersion": me.CALIBRATION_METADATA_VERSION,
            "createdUtc": "2026-12-22T00:00:00Z",
            "evidenceKind": "synthetic_fixture",
            "activationStatus": "experimental_not_activated",
            "thresholds": list(me.DEVELOPMENT_THRESHOLDS),
            "fitManifest": calibration_manifest,
            "trainingCutoff": calibration_manifest["fitInformationCutoff"],
            "artifactCutoffs": copy.deepcopy(
                calibration_manifest["artifactCutoffs"]),
        }
    return package


# ---------------------------------------------------------------------------
# Weekly coverage helper

def compute_weekly_coverage(case_records):
    """Compute one-game/multi-game player-week coverage fields."""
    records = list(case_records)
    weeks = defaultdict(lambda: {
        "caseIds": [], "outcomeIds": set(), "games": set(), "players": set(),
        "eligibleCases": 0, "playerGames": defaultdict(set),
    })
    player_weeks = defaultdict(lambda: {"games": set()})
    for record in records:
        target_day = _day(record.get("targetDate"), "targetDate")
        week = _week_block(target_day)
        week_entry = weeks[week]
        case_id = str(record.get("caseId"))
        week_entry["caseIds"].append(case_id)
        week_entry["outcomeIds"].add(str(record.get("outcomeId")))
        week_entry["games"].add(str(record.get("gameId")))
        player = str(record.get("playerId"))
        game = str(record.get("gameId"))
        week_entry["players"].add(player)
        week_entry["playerGames"][player].add(game)
        if record.get("eligible"):
            week_entry["eligibleCases"] += 1
        key = f"{week}|{player}"
        player_weeks[key]["weekBlock"] = week
        player_weeks[key]["playerId"] = player
        player_weeks[key]["games"].add(game)
    week_output = {}
    one_game_player_weeks = 0
    multi_game_player_weeks = 0
    max_games_per_player_week = 0
    for week in sorted(weeks):
        entry = weeks[week]
        start, end = _iso_week_bounds(week)
        player_game_counts = {
            player: len(games)
            for player, games in sorted(entry["playerGames"].items())}
        multi_players = sorted(player for player, count in player_game_counts.items()
                               if count > 1)
        week_output[week] = {
            "weekBlock": week,
            "startDate": start,
            "endDate": end,
            "caseCount": len(entry["caseIds"]),
            "eligibleCaseCount": int(entry["eligibleCases"]),
            "distinctOutcomes": len(entry["outcomeIds"]),
            "distinctGames": len(entry["games"]),
            "distinctPlayers": len(entry["players"]),
            "games": sorted(entry["games"]),
            "playerGameCounts": player_game_counts,
            "playersWithMultipleGames": multi_players,
            "oneGamePlayerWeeks": sum(
                1 for count in player_game_counts.values() if count == 1),
            "multiGamePlayerWeeks": len(multi_players),
            "maxGamesPerPlayerWeek": max(player_game_counts.values(), default=0),
        }
    player_week_output = {}
    for key in sorted(player_weeks):
        entry = player_weeks[key]
        games = sorted(entry["games"])
        count = len(games)
        one_game_player_weeks += 1 if count == 1 else 0
        multi_game_player_weeks += 1 if count > 1 else 0
        max_games_per_player_week = max(max_games_per_player_week, count)
        player_week_output[key] = {
            "weekBlock": entry["weekBlock"],
            "playerId": entry["playerId"],
            "gameCount": count,
            "games": games,
            "oneGame": count == 1,
            "multiGame": count > 1,
        }
    return {
        "distinctWeeks": len(weeks),
        "weeks": week_output,
        "playerWeeks": player_week_output,
        "distinctPlayerWeeks": len(player_week_output),
        "oneGamePlayerWeeks": int(one_game_player_weeks),
        "multiGamePlayerWeeks": int(multi_game_player_weeks),
        "maxGamesPerPlayerWeek": int(max_games_per_player_week),
        "weekBlocks": sorted(weeks),
    }


# ---------------------------------------------------------------------------
# Case parsing / identity / fold helpers

def _pick(record, case_obj, *keys, default=None):
    for source in (record, case_obj):
        if not isinstance(source, dict):
            continue
        for key in keys:
            if key in source and source[key] is not None and source[key] != "":
                return source[key]
    return default


def _parse_case_identity(record, case_obj, bundle, component_id, index):
    origin_raw = _pick(record, case_obj, "origin")
    target_raw = _pick(record, case_obj, "targetDate", "date")
    game_raw = _pick(record, case_obj, "gameId", "game")
    player_raw = _pick(record, case_obj, "playerId", "player")
    if origin_raw in (None, "") or target_raw in (None, "") \
            or game_raw in (None, "") or player_raw in (None, ""):
        _fail("canonical_identity_mismatch",
              f"component {component_id} case #{index} requires origin, "
              "targetDate, gameId and playerId")
    target_day = _day(target_raw, f"component {component_id} case #{index} targetDate")
    origin = replay.canonical_origin(origin_raw, context=f"component {component_id} case #{index}")
    identity = replay.canonical_identity(
        origin=origin, target_date=target_day, game_id=str(game_raw),
        player_id=str(player_raw))
    provided_case_id = _pick(record, case_obj, "caseId")
    if provided_case_id not in (None, "") and str(provided_case_id) != identity["caseId"]:
        _fail("canonical_identity_mismatch",
              f"caseId {provided_case_id!r} does not match canonical identity "
              f"{identity['caseId']!r}", componentId=component_id)
    provided_outcome_id = _pick(record, case_obj, "outcomeId")
    if provided_outcome_id not in (None, "") \
            and str(provided_outcome_id) != identity["outcomeId"]:
        _fail("canonical_identity_mismatch",
              f"outcomeId {provided_outcome_id!r} does not match canonical "
              f"{identity['outcomeId']!r}", componentId=component_id)
    info_cutoff = _pick(record, case_obj, "informationCutoff")
    if info_cutoff not in (None, "") and replay.canonical_origin(
            info_cutoff, context="informationCutoff") != origin:
        _fail("canonical_identity_mismatch",
              "informationCutoff must equal canonical origin")
    # Fold resolution: canonical rolling fold for target date; reject relabeling.
    canonical_fold = _canonical_fold_for_date(target_day)
    provided_fold_raw = _pick(record, case_obj, "foldInfo")
    if provided_fold_raw is None:
        provided_fold_raw = _pick(record, case_obj, "fold")
    if provided_fold_raw is None:
        bundle_fold_raw = bundle.get("foldInfo", bundle.get("fold"))
        if bundle_fold_raw is not None:
            provided_fold_raw = bundle_fold_raw
    provided_fold = _normalize_fold_payload(provided_fold_raw, "case fold")
    if canonical_fold is None:
        if provided_fold is not None:
            _fail("pseudo_fold_substitution",
                  f"case {identity['caseId']} targetDate {target_day} is outside "
                  "the frozen rolling fold windows but declares a fold")
        fold = None
    else:
        if provided_fold is None:
            _fail("missing_fold_metadata",
                  f"case {identity['caseId']} requires canonical rolling fold "
                  f"{canonical_fold['fold']} metadata")
        if not _same_fold_spec(provided_fold, canonical_fold):
            _fail("pseudo_fold_substitution",
                  f"case {identity['caseId']} fold metadata {provided_fold} "
                  f"does not match canonical rolling fold {canonical_fold}")
        fold = canonical_fold
        if bundle.get("foldInfo", bundle.get("fold")) is not None:
            bundle_fold = _normalize_fold_payload(
                bundle.get("foldInfo", bundle.get("fold")), "bundle fold")
            if bundle_fold is not None and not _same_fold_spec(bundle_fold, fold):
                _fail("pseudo_fold_substitution",
                      f"component {component_id} bundle fold {bundle_fold} "
                      f"conflicts with case fold {fold}")
    split_raw = _pick(record, case_obj, "evaluationSplit", "split")
    if split_raw in (None, ""):
        split_raw = bundle.get("evaluationSplit", bundle.get("split"))
    if split_raw in (None, ""):
        split_raw = mf.split_for_date(target_day)
    split = str(split_raw)
    if split == "training":
        _fail("out_of_fold_required",
              f"case {identity['caseId']} cannot be a training-split "
              "out-of-fold component prediction")
    if split in ("", "outside_contract"):
        _fail("out_of_fold_required",
              f"case {identity['caseId']} has invalid out-of-fold split {split!r}")
    week_value = _pick(record, case_obj, "weekBlock")
    canonical_week = _week_block(target_day)
    if week_value not in (None, "") and str(week_value) != canonical_week:
        _fail("weekly_coverage_mismatch",
              f"case {identity['caseId']} weekBlock {week_value!r} does not "
              f"match canonical {canonical_week!r}")
    case_weight_raw = _pick(record, case_obj, "caseWeight", default=1.0)
    case_weight = _finite_number(case_weight_raw, "caseWeight", "invalid_package")
    if case_weight <= 0:
        _fail("invalid_package", f"case {identity['caseId']} caseWeight must be positive")
    feature_version = _pick(record, case_obj, "featureVersion",
                            default=bundle.get("featureVersion"))
    origin_version = _pick(record, case_obj, "originVersion",
                           default=bundle.get("originVersion", replay.ORIGIN_VERSION))
    league_raw = _pick(record, case_obj, "leagueId")
    if league_raw in (None, ""):
        league_value = _pick(record, case_obj, "league")
        if isinstance(league_value, dict):
            league_raw = league_value.get("leagueId")
        elif isinstance(league_value, str) and league_value:
            league_raw = league_value
    scoring_version = _pick(record, case_obj, "scoringVersion")
    component_version = _pick(record, case_obj, "componentVersion",
                              default=bundle.get("componentVersion"))
    input_provenance = _pick(record, case_obj, "inputProvenance",
                             "input_provenance")
    if not isinstance(input_provenance, dict):
        input_provenance = None
    case_universe = _pick(record, case_obj, "caseUniverse", "case_universe")
    if not isinstance(case_universe, dict):
        case_universe = None
    point_in_time = _pick(record, case_obj, "pointInTime", "point_in_time")
    predictive_artifact_sha = None
    for source in (record, case_obj, bundle):
        if not isinstance(source, dict):
            continue
        for key in ("predictiveArtifactSha256", "componentArtifactSha256",
                    "artifactSha256", "modelArtifactSha256"):
            value = source.get(key)
            if value not in (None, ""):
                predictive_artifact_sha = str(value)
                break
        if predictive_artifact_sha:
            break
    return {
        "identity": identity,
        "targetDate": target_day,
        "origin": origin,
        "gameId": identity["gameId"],
        "playerId": identity["playerId"],
        "fold": fold,
        "foldNumber": fold["fold"] if fold else None,
        "split": split,
        "weekBlock": canonical_week,
        "caseWeight": case_weight,
        "featureVersion": str(feature_version) if feature_version is not None else None,
        "originVersion": str(origin_version) if origin_version is not None else None,
        "leagueId": str(league_raw) if league_raw not in (None, "") else None,
        "scoringVersion": str(scoring_version) if scoring_version not in (None, "") else None,
        "componentVersion": str(component_version) if component_version not in (None, "") else None,
        "inputProvenance": input_provenance,
        "caseUniverse": case_universe,
        "pointInTime": point_in_time,
        "predictiveArtifactSha256": predictive_artifact_sha,
        "providedCaseId": provided_case_id,
        "providedOutcomeId": provided_outcome_id,
    }


def _case_strata(record, case_obj, origin, target_date, outcome_status):
    explicit = {}
    record = record if isinstance(record, dict) else {}
    case_obj = case_obj if isinstance(case_obj, dict) else {}
    for key in ("roleBucket", "historyBucket", "leadBucket"):
        value = record.get(key)
        if value in (None, ""):
            value = case_obj.get(key)
        if value not in (None, ""):
            explicit[key] = str(value)
    role = explicit.get("roleBucket")
    if role is None:
        role_raw = record.get("role", case_obj.get("role"))
        if isinstance(role_raw, str) and role_raw:
            role = role_raw
        else:
            starter = record.get("starter", case_obj.get("starter"))
            if outcome_status == "played" and isinstance(starter, bool):
                role = "starter" if starter else "bench"
            else:
                role = "role_unknown"
    history = explicit.get("historyBucket")
    if history is None:
        games = record.get("historyGames", case_obj.get("historyGames"))
        if games is None:
            history = "history_unknown"
        else:
            games = int(games)
            history = ("history_0_2" if games < 3
                       else ("history_3_9" if games < 10 else "history_10_plus"))
    lead = explicit.get("leadBucket")
    if lead is None:
        hours = record.get("originLeadHours", case_obj.get("originLeadHours"))
        if hours is None:
            offset = record.get("originLeadOffsetDays",
                                case_obj.get("originLeadOffsetDays"))
            if offset is not None:
                hours = float(offset) * 24.0
        if hours is None:
            target_midnight = datetime.combine(
                date.fromisoformat(target_date), datetime.min.time(),
                tzinfo=timezone.utc)
            hours = (target_midnight - replay.parse_timestamp(origin)).total_seconds() / 3600.0
        hours = float(hours)
        lead = "lead_unknown"
        for lower, upper, name in mf.LEAD_BUCKETS:
            if hours >= lower and (upper is None or hours < upper):
                lead = name
                break
    return {"roleBucket": role, "historyBucket": history, "leadBucket": lead}


# ---------------------------------------------------------------------------
# Weight / calibration artifact helpers

def _extract_weights_mapping(artifact, component_ids):
    if not isinstance(artifact, dict):
        _fail("weights_not_simplex", "ensemble weights artifact must be a mapping")
    metadata_keys = {"weights", "weightsVector", "fitManifest", "trainingCutoff",
                     "weightMetadataVersion", "createdUtc", "fitInformationCutoff",
                     "targetDateMax", "artifactCutoffs"}
    if any(key in artifact for key in metadata_keys):
        if "weights" in artifact:
            raw = artifact["weights"]
        elif "weightsVector" in artifact and len(artifact["weightsVector"]) == len(component_ids):
            raw = {cid: artifact["weightsVector"][i]
                   for i, cid in enumerate(component_ids)}
        else:
            _fail("weights_not_simplex", "weights artifact missing weights mapping")
    else:
        raw = artifact
    if not isinstance(raw, dict):
        _fail("weights_not_simplex", "weights must be a mapping componentId -> weight")
    weights = {}
    for key, value in raw.items():
        number = _finite_number(value, f"weight[{key}]", "weights_not_simplex")
        if number < -1e-12:
            _fail("weights_not_simplex", f"weight[{key}] is negative: {number}")
        weights[str(key)] = max(0.0, number)
    if set(weights) != set(component_ids):
        missing = sorted(set(component_ids) - set(weights))
        extra = sorted(set(weights) - set(component_ids))
        _fail("weight_component_mismatch",
              f"weights keys disagree with componentIds (missing={missing}, extra={extra})")
    total = float(sum(weights.values()))
    if abs(total - 1.0) > 1e-6:
        _fail("weights_not_simplex",
              f"weights must be nonnegative and sum to 1.0 (sum={total})")
    # Normalize tiny floating noise deterministically.
    if abs(total - 1.0) > 0.0:
        weights = {key: value / total for key, value in weights.items()}
    return weights


def _validate_artifact_fit_manifest(manifest, *, origin, evaluated_outcome_ids,
                                     require_authoritative, context,
                                     code_cutoff, code_overlap):
    if not isinstance(manifest, dict):
        _fail("invalid_package", f"{context}: fitManifest must be a mapping")
    if (manifest.get("fitManifestStatus") == replay.FIT_MANIFEST_PLACEHOLDER_STATUS
            or replay.is_placeholder_cutoff(manifest.get("fitInformationCutoff"))):
        _fail("placeholder_artifact", f"{context}: placeholder fit manifest")
    if manifest.get("fitManifestVersion") != replay.FIT_MANIFEST_VERSION:
        version = manifest.get("fitManifestVersion")
        if version in LEGACY_FIT_MANIFEST_VERSIONS:
            _fail("legacy_artifact", f"{context}: legacy fitManifestVersion {version!r}")
        _fail("stale_artifact", f"{context}: fitManifestVersion {version!r} "
              f"does not match {replay.FIT_MANIFEST_VERSION!r}")
    _check_artifact_version_fields(manifest, context)
    if manifest.get("artifactCutoffs") is not None:
        try:
            replay.validate_artifact_cutoffs(
                manifest["artifactCutoffs"], origin=origin, context=context)
        except ValueError as error:
            message = str(error)
            if "not strictly before origin" in message or "fit cutoff leakage" in message:
                _fail(code_cutoff, f"{context}: {message}")
            _fail("artifact_cutoffs_invalid", f"{context}: {message}")
    try:
        validated = replay.validate_fit_manifest(
            manifest, origin=origin, evaluated_outcome_ids=evaluated_outcome_ids,
            require_authoritative=require_authoritative, context=context)
    except ValueError as error:
        message = str(error)
        lowered = message.casefold()
        if "placeholder" in lowered:
            _fail("placeholder_artifact", f"{context}: {message}")
        if "fitmanifestversion" in lowered or "legacy" in lowered:
            _fail("legacy_artifact", f"{context}: {message}")
        if "evaluated outcome" in lowered:
            _fail(code_overlap, f"{context}: {message}")
        if ("not strictly before origin" in lowered
                or "fit cutoff leakage" in lowered
                or "exceeds fold" in lowered
                or "validationstart" in lowered
                or "maxinputavailability" in lowered
                or "exceeds fitinformationcutoff" in lowered
                or "input availability" in lowered):
            _fail(code_cutoff, f"{context}: {message}")
        if "authoritative" in lowered:
            _fail("non_authoritative_fit", f"{context}: {message}")
        _fail("incompatible_fit_manifest", f"{context}: {message}")
    return validated


def _validate_distinct_artifact_manifest(
        manifest, *, origin, evaluated_outcome_ids, require_authoritative,
        context, code_cutoff, code_overlap, required_roles,
        top_level_cutoff=None, top_level_cutoffs=None,
        top_level_training_ids=None, fit_target_date_max=None,
        earliest_evaluation_target=None, require_roles=True):
    validated = _validate_artifact_fit_manifest(
        manifest, origin=origin, evaluated_outcome_ids=evaluated_outcome_ids,
        require_authoritative=require_authoritative, context=context,
        code_cutoff=code_cutoff, code_overlap=code_overlap)
    if top_level_cutoff not in (None, ""):
        if replay.is_placeholder_cutoff(top_level_cutoff):
            _fail("placeholder_artifact", f"{context}: placeholder trainingCutoff")
        try:
            resolved = replay.resolve_cutoff(top_level_cutoff, label="trainingCutoff")
            manifest_cutoff = replay.resolve_cutoff(
                validated["fitInformationCutoff"], label="fitInformationCutoff")
        except ValueError as error:
            _fail("invalid_package", f"{context}: {error}")
        if resolved["value"] != manifest_cutoff["value"]:
            _fail("artifact_manifest_mismatch",
                  f"{context}: trainingCutoff {resolved['value']!r} disagrees with "
                  f"fitManifest {manifest_cutoff['value']!r}")
        if not replay.cutoff_precedes_origin(
                top_level_cutoff, origin, label="trainingCutoff"):
            _fail(code_cutoff, f"{context}: trainingCutoff does not strictly "
                  f"precede origin {origin}")
    manifest_cutoffs = validated.get("artifactCutoffs")
    if manifest_cutoffs is None or not isinstance(manifest_cutoffs, dict):
        if require_roles:
            _fail("missing_artifact_cutoff",
                  f"{context}: fitManifest requires artifactCutoffs roles")
        manifest_cutoffs = {}
    missing_roles = [role for role in required_roles if role not in manifest_cutoffs]
    if missing_roles and require_roles:
        _fail("missing_artifact_cutoff",
              f"{context}: fitManifest artifactCutoffs missing required roles "
              f"{missing_roles}")
    source_cutoffs = {}
    if isinstance(manifest_cutoffs, dict):
        source_cutoffs.update(manifest_cutoffs)
    if isinstance(top_level_cutoffs, dict):
        source_cutoffs.update(top_level_cutoffs)
    if top_level_cutoffs is not None:
        if not isinstance(top_level_cutoffs, dict):
            _fail("artifact_cutoffs_invalid", f"{context}: artifactCutoffs must be a mapping")
        try:
            replay.validate_artifact_cutoffs(
                top_level_cutoffs, origin=origin, context=context)
        except ValueError as error:
            message = str(error)
            if "not strictly before origin" in message or "fit cutoff leakage" in message:
                _fail(code_cutoff, f"{context}: {message}")
            _fail("artifact_cutoffs_invalid", f"{context}: {message}")
    if top_level_cutoffs is not None and isinstance(manifest_cutoffs, dict):
        for role, cutoff in top_level_cutoffs.items():
            if role in manifest_cutoffs:
                try:
                    left = replay.resolve_cutoff(cutoff, label=f"artifactCutoffs[{role}]")
                    right = replay.resolve_cutoff(
                        manifest_cutoffs[role], label=f"manifest artifactCutoffs[{role}]")
                except ValueError as error:
                    _fail("invalid_package", f"{context}: {error}")
                if left["value"] != right["value"]:
                    _fail("artifact_manifest_mismatch",
                          f"{context}: artifactCutoffs[{role}] disagrees with fitManifest")
    if top_level_training_ids is not None:
        ids = ([str(top_level_training_ids)]
               if isinstance(top_level_training_ids, (str, bytes))
               else [str(item) for item in top_level_training_ids])
        evaluated = {str(item) for item in (evaluated_outcome_ids or [])}
        overlap = sorted(set(ids) & evaluated)
        if overlap:
            _fail(code_overlap, f"{context}: training outcomes overlap evaluated "
                  f"outcomes {overlap[:3]}")
    if fit_target_date_max not in (None, "") and earliest_evaluation_target is not None:
        if _day(fit_target_date_max, "targetDateMax") >= earliest_evaluation_target:
            _fail("same_block_fit",
                  f"{context}: fit target date max {fit_target_date_max} is not "
                  f"strictly before earliest evaluation target "
                  f"{earliest_evaluation_target}")
    return validated


# ---------------------------------------------------------------------------
# Outcome evidence verification

def _normalize_outcome_entry(raw_outcome, *, identity, scoring_weights,
                             scoring_version, record, case_obj, context):
    if not isinstance(raw_outcome, dict):
        _fail("outcome_evidence_invalid", f"{context}: outcome must be a mapping")
    outcome = raw_outcome
    for field, expected in (
            ("outcomeId", identity["outcomeId"]),
            ("gameId", identity["gameId"]),
            ("playerId", identity["playerId"]),
            ("targetDate", identity["targetDate"])):
        if outcome.get(field) not in (None, "") and str(outcome[field]) != str(expected):
            _fail("canonical_identity_mismatch",
                  f"{context}: outcome {field} {outcome[field]!r} disagrees "
                  f"with canonical {expected!r}")
    if outcome.get("scoringVersion") not in (None, "") \
            and str(outcome["scoringVersion"]) != str(scoring_version):
        _fail("incompatible_scoring",
              f"{context}: outcome scoringVersion {outcome['scoringVersion']!r} "
              f"disagrees with package {scoring_version!r}")
    outcome_revision_evidence = mfl.extract_outcome_revision_evidence(
        outcome, record=record, case_obj=case_obj)
    _revision_fields = {
        "revisionId": outcome_revision_evidence.get("revisionId"),
        "revisionSource": outcome_revision_evidence.get("revisionSource"),
        "observedAvailableAt": outcome_revision_evidence.get(
            "observedAvailableAt"),
        "observations": outcome_revision_evidence.get("observations"),
        "observationDateOnly": outcome_revision_evidence.get("dateOnly"),
        "evidenceQuality": outcome_revision_evidence.get("evidenceQuality"),
        "declaredAuthoritative": outcome_revision_evidence.get(
            "declaredAuthoritative"),
        "revisionDiagnosticOnly": outcome_revision_evidence.get("diagnosticOnly"),
        "revisionAuthoritative": outcome_revision_evidence.get("authoritative"),
        "revisionProvenance": outcome_revision_evidence.get("provenanceBlock"),
    }
    # Official Out/Doubtful override detection.
    coverage = record.get("coverage") if isinstance(record.get("coverage"), dict) else {}
    case_coverage = case_obj.get("coverage") if isinstance(
        case_obj.get("coverage"), dict) else {}
    override = bool(
        coverage.get("statusOverride") or case_coverage.get("statusOverride")
        or outcome.get("statusOverride") or outcome.get("officialStatusZero")
        or outcome.get("officialZero")
        or str(outcome.get("forecastBasis") or "") == "official_status_zero"
        or str(record.get("forecastBasis") or "") == "official_status_zero")
    known = None
    for source in (outcome, record, case_obj):
        if isinstance(source.get("knownStatus"), dict):
            known = source["knownStatus"]
            break
    raw_status = str(outcome.get("status") or "").strip().casefold()
    if override:
        category = None
        if isinstance(known, dict):
            category = str(known.get("category") or "").strip().casefold()
        if category not in ("out", "doubtful") and raw_status not in ("out", "doubtful"):
            _fail("official_override_invalid",
                  f"{context}: official status zero override requires an "
                  "official Out/Doubtful known status category")
        if outcome.get("playedVerified") is True or outcome.get("played") is True:
            if raw_status != "played":
                _fail("outcome_dnp_scored",
                      f"{context}: official Out/Doubtful override cannot be "
                      "marked playedVerified")
            _fail("official_override_invalid",
                  f"{context}: official Out/Doubtful outcome cannot claim a "
                  "played result")
        for field in ("actualScore", "actual", "score"):
            if outcome.get(field) is not None:
                value = _finite_number(outcome[field], f"outcome.{field}",
                                       "official_override_invalid")
                if abs(value) > 0.0:
                    _fail("official_override_invalid",
                          f"{context}: official status zero override must have "
                          "zero actual score")
        classification = rev.classify_result(
            outcome, scoring_weights=scoring_weights,
            source=outcome.get("source") or "outcome")
        return {
            "officialOverride": True,
            "played": False,
            "dnp": False,
            "eligible": True,
            "actual": 0.0,
            "outcomeLine": None,
            "minutes": None,
            "resultState": "official_status_zero",
            "scoringStatus": "official_status_zero",
            "gradeAvailability": "official_status_zero",
            "authoritative": True,
            "evidenceFingerprint": classification.get("evidenceFingerprint"),
            "evidenceKey": "official_status_zero|" + str(outcome.get("status")),
            "sourceStatus": raw_status,
            "rawOutcomeEvidence": {
                "status": raw_status,
                "knownStatus": known,
                "override": True,
            },
            **_revision_fields,
        }
    classification = rev.classify_result(
        outcome, scoring_weights=scoring_weights,
        source=outcome.get("source") or "outcome")
    result_state = classification.get("resultState")
    scoring = classification.get("scoring") or {}
    grade = classification.get("grade") or {}
    scoring_status = scoring.get("status")
    if result_state == "verified_dnp":
        if outcome.get("playedVerified") is True or outcome.get("played") is True:
            _fail("outcome_dnp_scored",
                  f"{context}: verified DNP outcome cannot be marked played")
        for field in ("actualScore", "actual", "score"):
            if outcome.get(field) is not None:
                _fail("outcome_dnp_scored",
                      f"{context}: verified DNP outcome must not carry an actual "
                      "score (never score DNP as zero)")
        return {
            "officialOverride": False,
            "played": False,
            "dnp": True,
            "eligible": False,
            "actual": None,
            "outcomeLine": None,
            "minutes": None,
            "resultState": result_state,
            "scoringStatus": scoring_status,
            "gradeAvailability": grade.get("availability"),
            "authoritative": False,
            "evidenceFingerprint": classification.get("evidenceFingerprint"),
            "evidenceKey": classification.get("evidenceKey"),
            "sourceStatus": raw_status,
            "rawOutcomeEvidence": {"status": raw_status},
            **_revision_fields,
        }
    if result_state in ("unknown_incomplete", "missing_final"):
        _fail("outcome_evidence_invalid",
              f"{context}: outcome resultState {result_state!r} is not verified "
              f"played/dnp (reasons={classification.get('reasons')})")
    if result_state == "corrupt_contradictory":
        _fail("outcome_corrupt",
              f"{context}: corrupt/contradictory outcome evidence "
              f"(reasons={classification.get('reasons')})")
    if result_state != "verified_played":
        _fail("outcome_evidence_invalid",
              f"{context}: unsupported outcome resultState {result_state!r}")
    if scoring_status == "provisional_unverified_discipline":
        _fail("outcome_provisional_unverified",
              f"{context}: provisional unverified-discipline outcome cannot be "
              "authoritative ensemble evidence")
    if scoring_status != "verified_complete":
        _fail("outcome_evidence_invalid",
              f"{context}: outcome scoring evidence status {scoring_status!r} "
              "is not verified_complete")
    if not grade.get("authoritativeEligible"):
        _fail("outcome_evidence_invalid",
              f"{context}: outcome grade evidence is not authoritative")
    box = outcome.get("boxScore")
    if not isinstance(box, dict):
        _fail("outcome_evidence_invalid",
              f"{context}: played outcome requires complete boxScore to verify "
              "actual scoring")
    try:
        line = sl.validate_scoring_line(
            box, require_complete=True, context=f"{context} outcome boxScore")
    except sl.ScoringLineError as error:
        _fail("outcome_evidence_invalid",
              f"{context}: outcome box score invalid ({error.code}): {error}")
    raw_minutes = outcome.get("minutes", outcome.get("min"))
    minutes = None
    if raw_minutes is not None:
        try:
            minutes = sl.validate_minutes_value(
                raw_minutes, label="outcome minutes", allow_zero=False)
        except sl.ScoringLineError as error:
            _fail("outcome_evidence_invalid",
                  f"{context}: outcome minutes invalid ({error.code}): {error}")
    try:
        expected_actual = float(sl.score_scoring_line(
            line, dict(scoring_weights), minutes=minutes,
            context=f"{context} outcome"))
    except sl.ScoringLineError as error:
        _fail("outcome_evidence_invalid",
              f"{context}: outcome scoring failed ({error.code}): {error}")
    provided_actual = outcome.get("actualScore")
    if provided_actual is None:
        provided_actual = outcome.get("actual", outcome.get("score"))
    if provided_actual is not None:
        value = _finite_number(provided_actual, "outcome actual", "outcome_evidence_invalid")
        if abs(value - expected_actual) > TIE_TOLERANCE:
            _fail("actual_score_mismatch",
                  f"{context}: outcome actual {value} disagrees with recalculated "
                  f"canonical box score {expected_actual}")
    computed = scoring.get("computedFpts")
    if computed is not None and abs(float(computed) - expected_actual) > TIE_TOLERANCE:
        _fail("actual_score_mismatch",
              f"{context}: A17a computed score {computed} disagrees with "
              f"recalculated canonical box score {expected_actual}")
    posted = scoring.get("postedTotalEvidence")
    if isinstance(posted, dict):
        if posted.get("agreesWithComputed") is False and posted.get(
                "authoritativeUsable"):
            _fail("actual_score_mismatch",
                  f"{context}: verified posted total disagrees with recalculated "
                  "box score")
    authoritative = scoring.get("authoritativeFpts")
    if authoritative is not None and abs(float(authoritative) - expected_actual) > TIE_TOLERANCE:
        _fail("actual_score_mismatch",
              f"{context}: authoritative score {authoritative} disagrees with "
              f"recalculated canonical box score {expected_actual}")
    return {
        "officialOverride": False,
        "played": True,
        "dnp": False,
        "eligible": True,
        "actual": expected_actual,
        "outcomeLine": line,
        "minutes": minutes,
        "resultState": result_state,
        "scoringStatus": scoring_status,
        "gradeAvailability": grade.get("availability"),
        "authoritative": True,
        "evidenceFingerprint": classification.get("evidenceFingerprint"),
        "evidenceKey": classification.get("evidenceKey"),
        "sourceStatus": raw_status,
        "rawOutcomeEvidence": {
            "status": raw_status,
            "playedVerified": True,
            "actualScore": expected_actual,
        },
        **_revision_fields,
    }


# ---------------------------------------------------------------------------
# Prediction validation helpers

def _normalize_status_value(value):
    if value in (None, ""):
        return None
    text = str(value).strip().casefold()
    if text == "missing":
        return "missing"
    normalized = mpc.normalize_status(text)
    return normalized


def _finite_draws(values, label, *, min_draw_count, code="incompatible_representation"):
    if isinstance(values, (str, bytes)) or not hasattr(values, "__len__"):
        _fail(code, f"{label} must be a nonempty finite numeric sequence")
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as error:
        _fail(code, f"{label} must be numeric: {error}")
    if arr.ndim != 1 or len(arr) == 0:
        _fail(code, f"{label} must be a nonempty 1D sequence")
    if len(arr) < int(min_draw_count):
        _fail(code, f"{label} length {len(arr)} is below minimum {min_draw_count}")
    if not np.all(np.isfinite(arr)):
        _fail(code, f"{label} must contain finite values only")
    return arr


def _validate_fallback_metadata(meta, *, draw_count, scoring_weights,
                                scoring_version, prediction, context):
    if not isinstance(meta, dict):
        _fail("fallback_metadata_missing",
              f"{context}: fallback prediction requires explicit fallback metadata")
    for field in ("source", "version", "reason", "scoringVersion"):
        if not isinstance(meta.get(field), str) or not meta[field].strip():
            _fail("fallback_metadata_missing",
                  f"{context}: fallback metadata missing {field}")
    count = meta.get("usableDrawCount")
    if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or int(count) <= 0:
        _fail("fallback_metadata_mismatch",
              f"{context}: fallback usableDrawCount must be a positive integer")
    if int(count) != int(draw_count):
        _fail("fallback_metadata_mismatch",
              f"{context}: fallback usableDrawCount {count} disagrees with draw "
              f"count {draw_count}")
    if str(meta.get("scoringVersion")) != str(scoring_version):
        _fail("fallback_metadata_mismatch",
              f"{context}: fallback scoringVersion {meta.get('scoringVersion')!r} "
              f"disagrees with target {scoring_version!r}")
    identity = mpc.scoring_identity(scoring_version, scoring_weights)
    if meta.get("scoringWeightsSha256") not in (None, "") and str(
            meta.get("scoringWeightsSha256")) != identity["scoringWeightsSha256"]:
        _fail("fallback_metadata_mismatch",
              f"{context}: fallback scoringWeightsSha256 disagrees with target")
    if isinstance(meta.get("scoringIdentity"), dict):
        recorded_sha = meta["scoringIdentity"].get("scoringIdentitySha256")
        if recorded_sha is not None and str(recorded_sha) != identity["scoringIdentitySha256"]:
            _fail("fallback_metadata_mismatch",
                  f"{context}: fallback scoringIdentity disagrees with target")
    delegated = meta.get("delegatedToReleased")
    independent = meta.get("independentEvidence")
    if not isinstance(delegated, bool) or not isinstance(independent, bool):
        _fail("fallback_metadata_mismatch",
              f"{context}: fallback metadata requires boolean delegatedToReleased "
              "and independentEvidence")
    if delegated and independent:
        _fail("fallback_authority",
              f"{context}: delegated released fallback cannot claim independent evidence")
    for source in (meta, prediction,
                   prediction.get("coverage") if isinstance(prediction.get("coverage"), dict) else {}):
        if source.get("authoritative") is True or source.get("productionEquivalent") is True:
            _fail("fallback_authority",
                  f"{context}: fallback output cannot claim authoritative/production "
                  "authority")
    if str(meta.get("providerKind") or "").casefold() == "fixture_stub" and (
            meta.get("productionEquivalent") is True
            or meta.get("authoritative") is True):
        _fail("fallback_authority",
              f"{context}: fixture stub cannot claim production authority")
    return meta


def _validate_prediction_for_case(raw_prediction, *, component_id, bundle,
                                  record, case_obj, identity, outcome_info,
                                  config, ensemble_kind, min_draw_count,
                                  require_authoritative, context,
                                  evaluated_membership=None,
                                  scoring_version=None,
                                  scoring_weights=None,
                                  feature_version=None,
                                  league_id=None,
                                  rows_resolver=None,
                                  source_base_dir=None,
                                  expected_model_version=None,
                                  full_ledger_index=None):
    """Validate one component prediction (or missing entry)."""
    record_status = str(_pick(record, case_obj, "status") or "").strip().casefold()
    if raw_prediction is None:
        if record_status == "missing":
            reason = _pick(record, case_obj, "reason") or "component_case_missing"
            return {
                "available": False, "missing": True, "excluded": False,
                "status": "missing", "reason": str(reason),
                "outputKind": _pick(record, case_obj, "outputKind")
                or bundle.get("outputKind"),
                "scoreDraws": None, "boxFields": None, "minutesDraws": None,
                "drawCount": 0, "outputScoringVersion": None, "rescored": False,
                "seed": None, "explicitFallback": False,
                "fallbackMetadata": None, "delegatedToReleased": False,
                "independentEvidence": False, "officialStatusZero": False,
                "missingFeatureReasons": list(
                    _pick(record, case_obj, "missingFeatureReasons") or []),
            }
        _fail("incompatible_representation",
              f"{context}: component {component_id} case has no prediction")
    if not isinstance(raw_prediction, dict):
        _fail("incompatible_representation",
              f"{context}: component prediction must be a mapping")
    for label, document in (("prediction", raw_prediction),
                            ("record", record), ("case", case_obj)):
        _validate_dependence_ledgers(
            document, context=f"{context} component {component_id} {label}",
            require_authoritative=require_authoritative,
            evaluated_membership=evaluated_membership,
            scoring_version=scoring_version,
            scoring_weights=scoring_weights,
            feature_version=feature_version,
            league_id=league_id,
            rows_resolver=rows_resolver,
            source_base_dir=source_base_dir,
            expected_model_version=expected_model_version,
            full_ledger_index=full_ledger_index)
    prediction = raw_prediction
    # Component identity/version fields.
    if prediction.get("candidateId") not in (None, "") \
            and str(prediction["candidateId"]) != str(component_id):
        _fail("case_join_mismatch",
              f"{context}: prediction candidateId {prediction['candidateId']!r} "
              f"disagrees with componentId {component_id!r}")
    if prediction.get("candidateVersion") not in (None, "") \
            and str(prediction["candidateVersion"]) != str(bundle.get("componentVersion")):
        _fail("stale_artifact",
              f"{context}: prediction candidateVersion "
              f"{prediction['candidateVersion']!r} disagrees with bundle "
              f"{bundle.get('componentVersion')!r}")
    for field, expected in (
            ("origin", identity["origin"]),
            ("gameId", identity["gameId"]),
            ("playerId", identity["playerId"])):
        if prediction.get(field) not in (None, ""):
            actual = (replay.canonical_origin(prediction[field], context=field)
                      if field == "origin" else str(prediction[field]))
            if actual != str(expected):
                _fail("canonical_identity_mismatch",
                      f"{context}: prediction {field} {prediction[field]!r} "
                      f"disagrees with canonical {expected!r}")
    if prediction.get("featureVersion") not in (None, "") \
            and str(prediction["featureVersion"]) != str(mf.FEATURE_VERSION):
        _fail("incompatible_representation",
              f"{context}: prediction featureVersion "
              f"{prediction['featureVersion']!r} does not match "
              f"{mf.FEATURE_VERSION!r}")
    if prediction.get("leagueId") not in (None, "") \
            and str(prediction["leagueId"]) != str(config["leagueId"]):
        _fail("canonical_identity_mismatch",
              f"{context}: prediction leagueId disagrees with package league")
    _check_artifact_version_fields(prediction, f"{context} prediction")
    if prediction.get("artifact") is not None:
        _check_artifact_version_fields(prediction, f"{context} prediction")
    # Unknown/missing status handled before prediction validation.
    if record_status == "missing":
        status_override = "missing"
    else:
        status_override = None
    # Output kind.
    output_kind = (prediction.get("outputKind") or record.get("outputKind")
                   or case_obj.get("outputKind") or bundle.get("outputKind"))
    if output_kind not in me.ENSEMBLE_KINDS:
        _fail("incompatible_representation",
              f"{context}: component {component_id} prediction requires valid "
              f"outputKind; got {output_kind!r}")
    bundle_output_kind = bundle.get("outputKind")
    if bundle_output_kind not in (None, "") and str(bundle_output_kind) != str(output_kind):
        _fail("incompatible_representation",
              f"{context}: prediction outputKind {output_kind!r} conflicts with "
              f"bundle outputKind {bundle_output_kind!r}")
    if ensemble_kind == "rescoreable_box" and output_kind == "score_only":
        _fail("score_only_in_rescoreable_ensemble",
              f"{context}: score-only component {component_id} cannot enter a "
              "rescoreable box ensemble")
    if ensemble_kind == "rescoreable_box" and output_kind != "rescoreable_box":
        _fail("incompatible_representation",
              f"{context}: rescoreable box ensemble requires rescoreable_box "
              f"component outputs, got {output_kind!r}")
    # Scoring version.
    target_version = str(config["scoringVersion"])
    pred_version = (prediction.get("scoringVersion") or record.get("scoringVersion")
                    or bundle.get("scoringVersion"))
    if pred_version in (None, ""):
        _fail("incompatible_scoring",
              f"{context}: component prediction requires scoringVersion")
    pred_version = str(pred_version)
    record_version = record.get("scoringVersion")
    if record_version not in (None, "") and str(record_version) != target_version:
        _fail("mixed_scoring_versions",
              f"{context}: record scoringVersion {record_version!r} disagrees "
              f"with package {target_version!r}")
    bundle_version = bundle.get("scoringVersion")
    if bundle_version not in (None, "") and str(bundle_version) != target_version:
        _fail("mixed_scoring_versions",
              f"{context}: bundle scoringVersion {bundle_version!r} disagrees "
              f"with package {target_version!r}")
    local_scoring_weights = dict(config["scoringWeights"])
    rescored = False
    if pred_version != target_version:
        if output_kind == "score_only":
            _fail("incompatible_scoring",
                  f"{context}: score-only component scoringVersion {pred_version!r} "
                  f"disagrees with target {target_version!r}; rescoring is not allowed")
        matches = [item for item in mr.CANONICAL_LEAGUES.values()
                   if str(item["scoringVersion"]) == pred_version]
        if not matches:
            _fail("incompatible_scoring",
                  f"{context}: rescoreable component scoringVersion {pred_version!r} "
                  "is not a recognized canonical scoring configuration")
        local_scoring_weights = dict(matches[0]["weights"])
        rescored = True
    # Declared statuses / semantics.
    coverage = prediction.get("coverage") if isinstance(prediction.get("coverage"), dict) else {}
    prediction_outcome = prediction.get("predictionOutcome")
    declared = set()
    raw_declared_statuses = []
    for source, field in ((prediction, "status"),
                          (coverage, "status"),
                          (prediction_outcome if isinstance(prediction_outcome, dict) else {}, "status")):
        value = source.get(field)
        if value in (None, ""):
            continue
        normalized = _normalize_status_value(value)
        if normalized is None:
            _fail("mixed_status_semantics",
                  f"{context}: unsupported declared status {value!r}")
        raw_declared_statuses.append((field, str(value), normalized))
        if normalized != "missing":
            declared.add(normalized)
    if status_override == "missing":
        declared.add("missing")
    forecast_basis = str(prediction.get("forecastBasis") or "").casefold()
    has_official = bool(
        prediction.get("overrideApplied") is True
        or prediction.get("officialZeroOverride") is True
        or coverage.get("overrideApplied") is True
        or coverage.get("statusOverride") is True
        or forecast_basis == "official_status_zero"
        or (isinstance(prediction_outcome, dict)
            and prediction_outcome.get("officialStatusZero") is True)
        or (isinstance(prediction_outcome, dict)
            and _normalize_status_value(prediction_outcome.get("status"))
            == "official_status_zero"))
    fallback_meta = None
    for candidate in (
            prediction.get("fallbackMetadata"),
            coverage.get("fallback") if isinstance(coverage.get("fallback"), dict) else None,
            prediction.get("provenance", {}).get("fallback")
            if isinstance(prediction.get("provenance"), dict) else None,
            prediction_outcome.get("fallbackMetadata")
            if isinstance(prediction_outcome, dict) else None):
        if isinstance(candidate, dict):
            fallback_meta = candidate
            break
    has_fallback = bool(
        prediction.get("fallback") is True
        or fallback_meta is not None
        or "fallback" in forecast_basis
        or str(coverage.get("status") or "").casefold() == "fallback"
        or prediction.get("delegatedToReleased") is True
        or coverage.get("delegatedToReleased") is True
        or (isinstance(prediction_outcome, dict)
            and prediction_outcome.get("delegatedToReleased") is True))
    excluded_flag = bool(
        prediction.get("excluded") is True
        or prediction.get("available") is False
        or str(coverage.get("status") or "").casefold() == "excluded"
        or (isinstance(prediction_outcome, dict)
            and _normalize_status_value(prediction_outcome.get("status")) == "excluded"))
    canonical_status = None
    if has_official:
        canonical_status = "official_status_zero"
        allowed = {"official_status_zero"}
        if any(value not in allowed for value in declared):
            _fail("mixed_status_semantics",
                  f"{context}: official status zero mixed with other declared "
                  f"statuses {sorted(declared)}")
        if has_fallback:
            _fail("mixed_status_semantics",
                  f"{context}: official status zero mixed with fallback metadata")
    elif "excluded" in declared or excluded_flag:
        canonical_status = "excluded"
        if "fallback" in declared or has_fallback or has_official \
                or "usable" in declared:
            _fail("mixed_status_semantics",
                  f"{context}: excluded output mixes fallback/usable/official semantics")
    elif "fallback" in declared or has_fallback:
        canonical_status = "fallback"
        if "usable" in declared or "excluded" in declared:
            _fail("mixed_status_semantics",
                  f"{context}: fallback output mixes usable/excluded semantics")
    else:
        canonical_status = "usable"
        if declared and declared != {"usable"}:
            _fail("mixed_status_semantics",
                  f"{context}: usable output has conflicting declared status {sorted(declared)}")
        if fallback_meta is not None:
            _fail("mixed_status_semantics",
                  f"{context}: usable output carries fallback metadata")
    if isinstance(prediction_outcome, dict) and not has_official \
            and canonical_status != "excluded":
        try:
            mpc.validate_prediction_outcome(prediction_outcome, output=prediction)
        except ValueError as error:
            _fail("mixed_status_semantics",
                  f"{context}: predictionOutcome validation failed: {error}")
    mpc_status = mpc.classify_output(prediction)
    if mpc_status != canonical_status:
        _fail("mixed_status_semantics",
              f"{context}: A04a canonical status {mpc_status!r} disagrees with "
              f"declared evidence status {canonical_status!r}")
    # Official override consistency with case outcome.
    if canonical_status == "official_status_zero" and not outcome_info["officialOverride"]:
        _fail("mixed_status_semantics",
              f"{context}: official status zero output requires official "
              "Out/Doubtful outcome override")
    if outcome_info["officialOverride"] and canonical_status not in (
            "official_status_zero", "excluded", "missing"):
        _fail("mixed_status_semantics",
              f"{context}: official Out/Doubtful case cannot mix usable/fallback "
              f"component semantics ({canonical_status})")
    # Excluded output.
    if canonical_status == "excluded":
        for key in ("scoreDraws", "boxScoreDraws", "minutesDraws"):
            if prediction.get(key) is not None:
                _fail("excluded_with_draws",
                      f"{context}: excluded prediction must not carry {key}")
        reason = None
        for source in (prediction, coverage,
                       prediction.get("evidenceError") if isinstance(
                           prediction.get("evidenceError"), dict) else {}):
            for key in ("reasonCode", "reason", "excludedReason", "unavailableReason"):
                if source.get(key) not in (None, ""):
                    reason = str(source[key])
                    break
            if reason:
                break
        if not reason:
            _fail("mixed_status_semantics",
                  f"{context}: excluded prediction requires a structured reason")
        return {
            "available": False, "missing": False, "excluded": True,
            "status": "excluded", "reason": reason,
            "outputKind": output_kind, "scoreDraws": None, "boxFields": None,
            "minutesDraws": None, "drawCount": 0,
            "outputScoringVersion": pred_version, "rescored": False,
            "seed": prediction.get("seed"), "explicitFallback": False,
            "fallbackMetadata": None, "delegatedToReleased": False,
            "independentEvidence": False, "officialStatusZero": False,
            "missingFeatureReasons": list(
                _pick(record, case_obj, "missingFeatureReasons") or []),
        }
    # Draw validation per representation.
    if output_kind == "score_only":
        if prediction.get("boxScoreDraws") is not None:
            _fail("score_only_box_leak",
                  f"{context}: score-only prediction must not carry boxScoreDraws")
        if prediction.get("minutesDraws") is not None:
            _fail("score_only_box_leak",
                  f"{context}: score-only prediction must not invent minutesDraws")
        if canonical_status == "official_status_zero":
            if prediction.get("scoreDraws") is None:
                _fail("official_zero_invalid",
                      f"{context}: official zero score-only output requires "
                      "explicit zero scoreDraws")
            draws = _finite_draws(prediction["scoreDraws"], "scoreDraws",
                                  min_draw_count=min_draw_count,
                                  code="official_zero_invalid")
            if np.any(np.abs(draws) > 0.0):
                _fail("official_zero_invalid",
                      f"{context}: official status zero scoreDraws must be exactly zero")
            declared_count = prediction.get("drawCount")
            if declared_count is not None and int(declared_count) != len(draws):
                _fail("official_zero_invalid",
                      f"{context}: declared drawCount disagrees with draw length")
            return {
                "available": True, "missing": False, "excluded": False,
                "status": "official_status_zero", "reason": "official_status_override",
                "outputKind": "score_only", "scoreDraws": draws,
                "boxFields": None, "minutesDraws": None,
                "drawCount": len(draws), "outputScoringVersion": pred_version,
                "rescored": False, "seed": prediction.get("seed"),
                "explicitFallback": False, "fallbackMetadata": None,
                "delegatedToReleased": False, "independentEvidence": False,
                "officialStatusZero": True, "missingFeatureReasons": [],
            }
        draws = _finite_draws(prediction.get("scoreDraws"), "scoreDraws",
                              min_draw_count=min_draw_count,
                              code="incompatible_representation")
        declared_count = prediction.get("drawCount")
        if declared_count is not None and int(declared_count) != len(draws):
            _fail("incompatible_representation",
                  f"{context}: declared drawCount disagrees with scoreDraws length")
        seed = prediction.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, (int, np.integer))):
            _fail("incompatible_representation", f"{context}: seed must be an integer")
        fallback_metadata = None
        if canonical_status == "fallback":
            fallback_metadata = _validate_fallback_metadata(
                fallback_meta, draw_count=len(draws),
                scoring_weights=config["scoringWeights"],
                scoring_version=target_version, prediction=prediction,
                context=context)
            if np.all(draws == 0.0):
                _fail("fallback_fabricated_zero",
                      f"{context}: fallback distribution cannot be all zeros")
        return {
            "available": True, "missing": False, "excluded": False,
            "status": canonical_status,
            "reason": (prediction.get("reason") or coverage.get("reason")
                       or (fallback_metadata or {}).get("reason")),
            "outputKind": "score_only", "scoreDraws": draws,
            "boxFields": None, "minutesDraws": None, "drawCount": len(draws),
            "outputScoringVersion": pred_version, "rescored": False,
            "seed": int(seed) if seed is not None else None,
            "explicitFallback": canonical_status == "fallback",
            "fallbackMetadata": fallback_metadata,
            "delegatedToReleased": bool(
                (fallback_metadata or {}).get("delegatedToReleased")),
            "independentEvidence": bool(
                canonical_status == "usable"),
            "officialStatusZero": False,
            "missingFeatureReasons": list(
                _pick(record, case_obj, "missingFeatureReasons") or []),
        }
    # rescoreable_box
    box_raw = prediction.get("boxScoreDraws")
    if not isinstance(box_raw, dict) or not box_raw:
        _fail("incompatible_representation",
              f"{context}: rescoreable_box prediction requires complete "
              "boxScoreDraws")
    try:
        resolved_box = sl.resolve_box_arrays(
            box_raw, context=f"{context} boxScoreDraws", require_complete=True)
    except sl.ScoringLineError as error:
        _fail("box_lines_invalid",
              f"{context}: incoherent box lines ({error.code}): {error}")
    n = int(resolved_box["drawCount"])
    if n < int(min_draw_count):
        _fail("incompatible_representation",
              f"{context}: box draw count {n} below minimum {min_draw_count}")
    declared_count = prediction.get("drawCount")
    if declared_count is not None and int(declared_count) != n:
        _fail("incompatible_representation",
              f"{context}: declared drawCount disagrees with box draw length")
    minutes_values = prediction.get("minutesDraws")
    minutes_array = None
    if minutes_values is not None:
        try:
            minutes_array = sl.validate_minutes_array(
                minutes_values, label="minutesDraws", length=n, allow_zero=True,
                max_value=sl.MAX_WHOLE_GAME_FALLBACK_MINUTES)
        except sl.ScoringLineError as error:
            _fail("minutes_invalid",
                  f"{context}: invalid minutesDraws ({error.code}): {error}")
    if sl.requires_minutes(config["scoringWeights"]) and minutes_array is None:
        _fail("minutes_invalid",
              f"{context}: minute-weighted scoring requires aligned minutesDraws")
    canonical_box_fields = {
        field: resolved_box["fields"][field]
        for field in sl.COUNT_FIELDS}
    if canonical_status == "official_status_zero":
        if any(np.any(canonical_box_fields[field] != 0)
               for field in sl.COUNT_FIELDS):
            _fail("official_zero_invalid",
                  f"{context}: official status zero boxScoreDraws must be all zero")
        if minutes_array is not None and np.any(minutes_array != 0.0):
            _fail("official_zero_invalid",
                  f"{context}: official status zero minutesDraws must be all zero")
        if prediction.get("scoreDraws") is not None:
            zero_draws = _finite_draws(
                prediction["scoreDraws"], "scoreDraws",
                min_draw_count=min_draw_count, code="official_zero_invalid")
            if len(zero_draws) != n or np.any(np.abs(zero_draws) > 0.0):
                _fail("official_zero_invalid",
                      f"{context}: official status zero scoreDraws must be aligned zeros")
        score_draws = np.zeros(n, dtype=float)
        return {
            "available": True, "missing": False, "excluded": False,
            "status": "official_status_zero", "reason": "official_status_override",
            "outputKind": "rescoreable_box", "scoreDraws": score_draws,
            "boxFields": canonical_box_fields,
            "minutesDraws": (minutes_array if minutes_array is not None
                             else np.zeros(n, dtype=float)),
            "drawCount": n, "outputScoringVersion": pred_version,
            "rescored": False, "seed": prediction.get("seed"),
            "explicitFallback": False, "fallbackMetadata": None,
            "delegatedToReleased": False, "independentEvidence": False,
            "officialStatusZero": True, "missingFeatureReasons": [],
        }
    try:
        rescored_scores = sl.score_box_arrays(
            canonical_box_fields, config["scoringWeights"],
            minutes=minutes_array, context=f"{context} rescore")
    except sl.ScoringLineError as error:
        _fail("box_lines_invalid",
              f"{context}: rescoring failed ({error.code}): {error}")
    given_scores = prediction.get("scoreDraws")
    if given_scores is not None:
        try:
            given = np.asarray(given_scores, dtype=float)
        except (TypeError, ValueError):
            _fail("score_mismatch", f"{context}: scoreDraws must be numeric")
        if given.ndim != 1 or len(given) != n or not np.all(np.isfinite(given)):
            _fail("score_mismatch",
                  f"{context}: scoreDraws must be finite and aligned with box draws")
        if rescored:
            try:
                local_scores = sl.score_box_arrays(
                    canonical_box_fields, local_scoring_weights,
                    minutes=minutes_array, context=f"{context} local score")
            except sl.ScoringLineError as error:
                _fail("box_lines_invalid",
                      f"{context}: local scoring failed ({error.code}): {error}")
            if float(np.max(np.abs(given - local_scores))) > TIE_TOLERANCE:
                _fail("score_mismatch",
                      f"{context}: scoreDraws disagree with local canonical "
                      "box-line scoring")
        elif float(np.max(np.abs(given - rescored_scores))) > TIE_TOLERANCE:
            _fail("score_mismatch",
                  f"{context}: scoreDraws disagree with rescored coherent box lines")
    fallback_metadata = None
    if canonical_status == "fallback":
        fallback_metadata = _validate_fallback_metadata(
            fallback_meta, draw_count=n,
            scoring_weights=config["scoringWeights"],
            scoring_version=target_version, prediction=prediction,
            context=context)
        if np.all(rescored_scores == 0.0):
            _fail("fallback_fabricated_zero",
                  f"{context}: fallback box distribution cannot score all zeros")
    seed = prediction.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, (int, np.integer))):
        _fail("incompatible_representation", f"{context}: seed must be an integer")
    return {
        "available": True, "missing": False, "excluded": False,
        "status": canonical_status,
        "reason": (prediction.get("reason") or coverage.get("reason")
                   or (fallback_metadata or {}).get("reason")),
        "outputKind": "rescoreable_box", "scoreDraws": rescored_scores,
        "boxFields": canonical_box_fields,
        "minutesDraws": minutes_array,
        "drawCount": n, "outputScoringVersion": pred_version,
        "rescored": bool(rescored), "seed": int(seed) if seed is not None else None,
        "explicitFallback": canonical_status == "fallback",
        "fallbackMetadata": fallback_metadata,
        "delegatedToReleased": bool(
            (fallback_metadata or {}).get("delegatedToReleased")),
        "independentEvidence": bool(canonical_status == "usable"),
        "officialStatusZero": False,
        "missingFeatureReasons": list(
            _pick(record, case_obj, "missingFeatureReasons") or []),
    }


# ---------------------------------------------------------------------------
# Fit evidence resolution/validation

def _fold_manifest_lookup(container, fold_number, fold_label):
    if not isinstance(container, dict):
        return None
    keys = []
    if fold_number is not None:
        keys.extend([str(fold_number), int(fold_number), f"fold_{fold_number}"])
    if fold_label:
        keys.append(str(fold_label))
    for key in keys:
        if key in container:
            return container[key]
    return None


def _resolve_fit_manifests(bundle, record, case_obj, prediction, fold_number,
                           fold_label):
    manifests = []

    def add(manifest, label):
        if isinstance(manifest, dict):
            manifests.append((label, manifest))

    for label, source in (("bundle", bundle), ("record", record),
                          ("case", case_obj), ("prediction", prediction)):
        if not isinstance(source, dict):
            continue
        add(source.get("fitManifest"), f"{label}.fitManifest")
        artifacts = source.get("fitArtifacts")
        if isinstance(artifacts, dict):
            entry = _fold_manifest_lookup(artifacts, fold_number, fold_label)
            if isinstance(entry, dict):
                add(entry.get("fitManifest") or entry.get("manifest"),
                    f"{label}.fitArtifacts")
        elif isinstance(source.get("fitArtifact"), dict):
            add(source["fitArtifact"].get("fitManifest")
                or source["fitArtifact"].get("manifest"),
                f"{label}.fitArtifact")
        artifact = source.get("artifact")
        if isinstance(artifact, dict):
            add(artifact.get("fitManifest"), f"{label}.artifact.fitManifest")
    if not manifests:
        bundle_manifests = bundle.get("fitManifests")
        if isinstance(bundle_manifests, dict):
            entry = _fold_manifest_lookup(bundle_manifests, fold_number, fold_label)
            if isinstance(entry, dict):
                add(entry, "bundle.fitManifests")
        bundle_artifacts = bundle.get("fitArtifacts")
        if isinstance(bundle_artifacts, dict):
            entry = _fold_manifest_lookup(bundle_artifacts, fold_number, fold_label)
            if isinstance(entry, dict):
                add(entry.get("fitManifest") or entry.get("manifest"),
                    "bundle.fitArtifacts")
    return manifests


def _collect_artifact_cutoffs(bundle, record, case_obj, prediction, manifest):
    found = []
    for label, source in (("bundle", bundle), ("record", record),
                          ("case", case_obj), ("prediction", prediction)):
        if not isinstance(source, dict):
            continue
        cutoffs = source.get("artifactCutoffs")
        if cutoffs is not None:
            found.append((f"{label}.artifactCutoffs", cutoffs))
        for key in ("calibrationCutoff", "calibrationTrainingCutoff",
                    "calibrationFitCutoff", "calibrationInformationCutoff"):
            if source.get(key) not in (None, ""):
                found.append((f"{label}.{key}", source[key]))
        artifact = source.get("artifact")
        if isinstance(artifact, dict):
            if artifact.get("artifactCutoffs") is not None:
                found.append((f"{label}.artifact.artifactCutoffs",
                              artifact["artifactCutoffs"]))
            for key in ("calibrationCutoff", "calibrationInformationCutoff"):
                if artifact.get(key) not in (None, ""):
                    found.append((f"{label}.artifact.{key}", artifact[key]))
    if isinstance(manifest, dict):
        if manifest.get("artifactCutoffs") is not None:
            found.append(("fitManifest.artifactCutoffs", manifest["artifactCutoffs"]))
        for key in ("calibrationInformationCutoff", "calibrationCutoff"):
            if manifest.get(key) not in (None, ""):
                found.append((f"fitManifest.{key}", manifest[key]))
    return found


def _validate_component_fit_evidence(*, bundle, record, case_obj, prediction,
                                     identity, target_day, fold_spec,
                                     evaluation_start, evaluation_outcome_ids,
                                     require_authoritative, context):
    fold_number = fold_spec["fold"] if fold_spec else None
    fold_label = f"fold_{fold_number}" if fold_number is not None else None
    manifests = _resolve_fit_manifests(
        bundle, record, case_obj, prediction, fold_number, fold_label)
    if not manifests:
        # A missing component record may rely on a bundle-level manifest; if
        # there is none anywhere, strict validation rejects the bundle.
        _fail("missing_fit_manifest",
              f"{context}: no fit manifest/artifact found for component")
    validated_hashes = []
    validated_manifests = []
    for label, manifest in manifests:
        if manifest.get("fitManifestStatus") == replay.FIT_MANIFEST_PLACEHOLDER_STATUS \
                or replay.is_placeholder_cutoff(manifest.get("fitInformationCutoff")):
            _fail("placeholder_artifact",
                  f"{context} ({label}): placeholder fit manifest")
        version = manifest.get("fitManifestVersion")
        if version in LEGACY_FIT_MANIFEST_VERSIONS:
            _fail("legacy_artifact",
                  f"{context} ({label}): legacy fitManifestVersion {version!r}")
        if version != replay.FIT_MANIFEST_VERSION:
            _fail("stale_artifact",
                  f"{context} ({label}): unsupported fitManifestVersion {version!r}")
        _check_artifact_version_fields(manifest, f"{context} ({label})")
        try:
            validated = replay.validate_fit_manifest(
                manifest, origin=identity["origin"], target_date=target_day,
                fold=fold_spec, evaluation_start=evaluation_start,
                evaluated_outcome_ids=evaluation_outcome_ids,
                require_authoritative=require_authoritative,
                context=f"{context} {label}")
        except ValueError as error:
            message = str(error)
            lowered = message.casefold()
            if "placeholder" in lowered:
                _fail("placeholder_artifact", f"{context} ({label}): {message}")
            if "fitmanifestversion" in lowered or "legacy" in lowered:
                _fail("legacy_artifact", f"{context} ({label}): {message}")
            if "evaluated outcome" in lowered:
                _fail("same_block_fit", f"{context} ({label}): {message}")
            if ("not strictly before origin" in lowered
                    or "fit cutoff leakage" in lowered
                    or "exceeds fold" in lowered
                    or "validationstart" in lowered
                    or "maxinputavailability" in lowered
                    or "input availability" in lowered
                    or "exceeds fitinformationcutoff" in lowered):
                _fail("fit_cutoff_leakage", f"{context} ({label}): {message}")
            if "authoritative" in lowered:
                _fail("non_authoritative_fit", f"{context} ({label}): {message}")
            _fail("incompatible_fit_manifest",
                  f"{context} ({label}): {message}")
        manifest_cutoffs = validated.get("artifactCutoffs")
        if not isinstance(manifest_cutoffs, dict) or "component" not in manifest_cutoffs:
            _fail("missing_artifact_cutoff",
                  f"{context} ({label}): fitManifest requires component "
                  "artifactCutoffs role")
        if (validated.get("calibrationInformationCutoff") not in (None, "")
                or validated.get("calibrationVersion") not in (None, "")):
            if "calibration_transform" not in manifest_cutoffs:
                _fail("missing_artifact_cutoff",
                      f"{context} ({label}): calibrated component requires "
                      "calibration_transform artifactCutoffs role")
        validated_hashes.append(_sha256_json(validated))
        validated_manifests.append((label, validated))
    # Top-level training cutoff and calibration/artifact cutoffs at origin.
    for label, source in (("bundle", bundle), ("record", record),
                          ("case", case_obj), ("prediction", prediction)):
        if not isinstance(source, dict):
            continue
        cutoff = source.get("trainingCutoff")
        if cutoff not in (None, ""):
            if replay.is_placeholder_cutoff(cutoff):
                _fail("placeholder_artifact",
                      f"{context} ({label}.trainingCutoff): placeholder cutoff")
            try:
                resolved = replay.resolve_cutoff(
                    cutoff, label=f"{label}.trainingCutoff")
            except ValueError as error:
                _fail("incompatible_fit_manifest", f"{context}: {error}")
            manifest_cutoffs = {
                replay.resolve_cutoff(item["fitInformationCutoff"],
                                      label="fitManifest")["value"]
                for _, item in validated_manifests}
            if resolved["value"] not in manifest_cutoffs:
                _fail("artifact_manifest_mismatch",
                      f"{context} ({label}.trainingCutoff): {resolved['value']!r} "
                      "disagrees with fitManifest")
            try:
                replay.validate_information_cutoff(
                    cutoff, origin=identity["origin"],
                    label=f"{label}.trainingCutoff", target_date=target_day,
                    fold=fold_spec, evaluation_start=evaluation_start,
                    context=context)
            except ValueError as error:
                _fail("fit_cutoff_leakage", f"{context}: {error}")
        for cutoff_label, cutoffs in _collect_artifact_cutoffs(
                bundle, record, case_obj, prediction, None):
            if isinstance(cutoffs, dict):
                for role, value in cutoffs.items():
                    if replay.is_placeholder_cutoff(value):
                        _fail("placeholder_artifact",
                              f"{context}: placeholder artifactCutoffs[{role}]")
                try:
                    replay.validate_artifact_cutoffs(
                        cutoffs, origin=identity["origin"],
                        target_date=target_day, fold=fold_spec,
                        evaluation_start=evaluation_start,
                        context=f"{context} {label}")
                except ValueError as error:
                    message = str(error)
                    if "not strictly before origin" in message or "fit cutoff leakage" in message:
                        _fail("artifact_cutoff_leakage", f"{context}: {message}")
                    _fail("artifact_cutoffs_invalid", f"{context}: {message}")
            else:
                if replay.is_placeholder_cutoff(cutoffs):
                    _fail("placeholder_artifact",
                          f"{context}: placeholder {cutoff_label}")
                try:
                    replay.validate_information_cutoff(
                        cutoffs, origin=identity["origin"],
                        label=cutoff_label, target_date=target_day,
                        fold=fold_spec, evaluation_start=evaluation_start,
                        context=context)
                except ValueError as error:
                    _fail("calibration_cutoff_leakage", f"{context}: {error}")
    manifest_summaries = []
    fit_inputs = []
    max_availability_items = []
    for _, item in validated_manifests:
        manifest_summaries.append({
            "fitManifestSha256": _sha256_json(item),
            "fitInformationCutoff": item.get("fitInformationCutoff"),
            "maxInputAvailability": item.get("maxInputAvailability"),
            "maxInputAvailabilitySource": item.get("maxInputAvailabilitySource"),
            "maxInputAvailabilityEvidenceQuality": item.get(
                "maxInputAvailabilityEvidenceQuality"),
            "authoritative": bool(item.get("authoritative")),
            "inputs": copy.deepcopy(item.get("inputs") or []),
        })
        if item.get("maxInputAvailability") not in (None, ""):
            max_availability_items.append({
                "availableAt": item["maxInputAvailability"],
                "source": item.get("maxInputAvailabilitySource"),
                "evidenceQuality": item.get(
                    "maxInputAvailabilityEvidenceQuality"),
                "authoritative": bool(item.get("authoritative")),
            })
        fit_inputs.extend(copy.deepcopy(item.get("inputs") or []))
    max_availability_item = (
        max(max_availability_items,
            key=lambda entry: replay.parse_timestamp(entry["availableAt"]))
        if max_availability_items else None)
    return {
        "manifests": validated_manifests,
        "hashes": sorted(set(validated_hashes)),
        "fitInformationCutoffMax": max(
            (item["fitInformationCutoff"] for _, item in validated_manifests),
            key=replay.parse_timestamp),
        "maxInputAvailability": (
            max_availability_item["availableAt"]
            if max_availability_item else None),
        "maxInputAvailabilitySource": (
            max_availability_item["source"] if max_availability_item else None),
        "maxInputAvailabilityEvidenceQuality": (
            max_availability_item["evidenceQuality"]
            if max_availability_item else None),
        "authoritative": bool(
            validated_manifests
            and all(bool(item.get("authoritative"))
                    for _, item in validated_manifests)),
        "fitManifestSummaries": manifest_summaries,
        "inputs": fit_inputs,
    }


# ---------------------------------------------------------------------------
# B03a canonical case provenance / manifest membership binding

def _real_evidence_synthetic_markers(package):
    """Canonical C02 marker scan (delegates to ml_evidence_kind)."""
    from . import ml_evidence_kind as mek
    return mek.collect_evidence_markers(package, root_label="package")


def _manifest_generated_hash(manifest):
    if not isinstance(manifest, dict):
        return None
    immutability = manifest.get("immutability")
    if isinstance(immutability, dict) \
            and immutability.get("generatedManifestSha256") not in (None, ""):
        return immutability.get("generatedManifestSha256")
    for key in ("caseManifestSha256", "manifestSha256", "splitManifestSha256"):
        if manifest.get(key) not in (None, ""):
            return manifest.get(key)
    return None


def _recompute_manifest_hash(manifest, hash_fields):
    copy_manifest = copy.deepcopy(manifest)
    for field in hash_fields:
        target = copy_manifest
        parts = field.split(".")
        for part in parts[:-1]:
            if not isinstance(target.get(part), dict):
                target = None
                break
            target = target[part]
        if isinstance(target, dict) and parts[-1] in target:
            target[parts[-1]] = None
    return _sha256_json(copy_manifest)


def _validate_real_split_manifest(split_manifest, *, context,
                                  target_version, target_league,
                                  target_weights):
    _mapping(split_manifest, f"{context}: splitManifest")
    version = None
    for key in ("splitManifestVersion", "manifestVersion", "version"):
        if split_manifest.get(key) not in (None, ""):
            version = str(split_manifest[key])
            break
    accepted = {str(getattr(mr, "CORRECTED_SPLIT_MANIFEST_VERSION", ""))} - {""}
    if version is None:
        _fail("missing_corrected_dataset_manifest",
              f"{context}: real package requires a corrected dataset/split "
              "manifest with splitManifestVersion")
    if version not in accepted:
        if version in {str(getattr(mr, "SPLIT_MANIFEST_VERSION", ""))} \
                or str(version).endswith("-1"):
            _fail("stale_split_manifest",
                  f"{context}: splitManifest version {version!r} is legacy; "
                  f"real package requires {sorted(accepted)}")
        _fail("stale_split_manifest",
              f"{context}: splitManifest version {version!r} is not the "
              f"corrected contract {sorted(accepted)}")
    for flag in ("outcomeIdsDisjoint", "datesDisjoint"):
        if split_manifest.get(flag) is False:
            _fail("split_manifest_mismatch",
                  f"{context}: splitManifest {flag} must be true")
    if str(split_manifest.get("datasetVersion") or "") != str(
            mf.CORRECTED_DATASET_VERSION):
        _fail("stale_split_manifest",
              f"{context}: splitManifest datasetVersion "
              f"{split_manifest.get('datasetVersion')!r} disagrees with "
              f"{mf.CORRECTED_DATASET_VERSION!r}")
    if str(split_manifest.get("featureVersion") or "") != str(mf.FEATURE_VERSION):
        _fail("incompatible_representation",
              f"{context}: splitManifest featureVersion disagrees with "
              f"{mf.FEATURE_VERSION!r}")
    expected_columns_hash = _sha256_json(list(mf.FEATURE_COLUMNS))
    if split_manifest.get("featureColumnsSha256") not in (None, "") \
            and str(split_manifest.get("featureColumnsSha256")) \
            != expected_columns_hash:
        _fail("incompatible_representation",
              f"{context}: splitManifest featureColumnsSha256 disagrees with "
              "current feature columns")
    if split_manifest.get("revisionContractVersion") not in (None, "") \
            and str(split_manifest.get("revisionContractVersion")) \
            != str(mf.REVISION_CONTRACT_VERSION):
        _fail("stale_split_manifest",
              f"{context}: splitManifest revisionContractVersion disagrees "
              f"with {mf.REVISION_CONTRACT_VERSION!r}")
    if str(split_manifest.get("inputProvenanceVersion") or "") \
            != str(mf.INPUT_PROVENANCE_VERSION):
        _fail("stale_split_manifest",
              f"{context}: splitManifest inputProvenanceVersion "
              f"{split_manifest.get('inputProvenanceVersion')!r} disagrees "
              f"with {mf.INPUT_PROVENANCE_VERSION!r}")
    if str(split_manifest.get("sourceRequirementContractVersion") or "") \
            != str(mf.SOURCE_REQUIREMENT_CONTRACT_VERSION):
        _fail("stale_split_manifest",
              f"{context}: splitManifest sourceRequirementContractVersion "
              f"{split_manifest.get('sourceRequirementContractVersion')!r} "
              f"disagrees with {mf.SOURCE_REQUIREMENT_CONTRACT_VERSION!r}")
    if str(split_manifest.get("caseFeatureRowContractVersion") or "") \
            != str(mf.CASE_FEATURE_ROW_VERSION):
        _fail("stale_split_manifest",
              f"{context}: splitManifest caseFeatureRowContractVersion "
              f"{split_manifest.get('caseFeatureRowContractVersion')!r} "
              f"disagrees with {mf.CASE_FEATURE_ROW_VERSION!r}")
    if split_manifest.get("sourceRequirementContractSha256") not in (None, "") \
            and str(split_manifest.get("sourceRequirementContractSha256")) \
            != str(mf.source_requirement_contract()["requirementsSha256"]):
        _fail("stale_split_manifest",
              f"{context}: splitManifest sourceRequirementContractSha256 "
              "disagrees with current versioned source requirement mapping")
    if split_manifest.get("scoringVersion") not in (None, "") \
            and str(split_manifest.get("scoringVersion")) != str(target_version):
        _fail("incompatible_scoring",
              f"{context}: splitManifest scoringVersion disagrees with package")
    if split_manifest.get("league") not in (None, "") \
            and str(split_manifest.get("league")) != str(target_league):
        _fail("canonical_identity_mismatch",
              f"{context}: splitManifest league disagrees with package")
    canonical_weights = (split_manifest.get("canonicalScoringWeights") or {})
    if isinstance(canonical_weights, dict) and isinstance(
            canonical_weights.get("active"), dict):
        active_weights = {
            str(k): float(v) for k, v in canonical_weights["active"].items()}
        if active_weights != {str(k): float(v)
                              for k, v in target_weights.items()}:
            _fail("incompatible_scoring",
                  f"{context}: splitManifest active scoring weights disagree "
                  "with package")
    recomputed_hash = _recompute_manifest_hash(
        split_manifest, ["immutability.generatedManifestSha256"])
    supplied_hash = _manifest_generated_hash(split_manifest)
    if not supplied_hash:
        _fail("missing_corrected_dataset_manifest",
              f"{context}: splitManifest requires "
              "immutability.generatedManifestSha256")
    if str(supplied_hash) != recomputed_hash:
        _fail("split_manifest_hash_mismatch",
              f"{context}: splitManifest generatedManifestSha256 "
              f"{supplied_hash!r} disagrees with canonical recomputation "
              f"{recomputed_hash!r}")
    rolling = split_manifest.get("rollingFolds")
    if not isinstance(rolling, list) or not rolling:
        _fail("split_manifest_mismatch",
              f"{context}: real splitManifest requires rollingFolds")
    fold_map = {}
    canonical_folds = {
        int(item["fold"]): {
            "fold": int(item["fold"]),
            "trainEnd": str(item["trainEnd"])[:10],
            "validationStart": str(item["validationStart"])[:10],
            "validationEnd": str(item["validationEnd"])[:10],
        } for item in mf.ROLLING_FOLDS}
    for entry in rolling:
        if not isinstance(entry, dict) or entry.get("fold") is None:
            _fail("split_manifest_mismatch",
                  f"{context}: splitManifest rollingFolds entry invalid")
        fold_number = int(entry["fold"])
        if fold_number not in canonical_folds:
            _fail("split_manifest_mismatch",
                  f"{context}: splitManifest unknown rolling fold {fold_number}")
        expected_spec = canonical_folds[fold_number]
        for key in ("trainEnd", "validationStart", "validationEnd"):
            if entry.get(key) not in (None, "") \
                    and str(entry.get(key))[:10] != expected_spec[key]:
                _fail("split_manifest_mismatch",
                      f"{context}: splitManifest fold {fold_number} {key} "
                      f"{entry.get(key)!r} disagrees with canonical "
                      f"{expected_spec[key]!r}")
        fold_map[fold_number] = entry
    for fold_number in DEFAULT_EARLIER_FIT_FOLDS:
        if fold_number not in fold_map:
            _fail("split_manifest_mismatch",
                  f"{context}: splitManifest missing earlier fold {fold_number}")
    split_defs = mr.corrected_split_definitions()
    splits = split_manifest.get("splits")
    if not isinstance(splits, dict) or not splits:
        _fail("split_manifest_mismatch",
              f"{context}: real splitManifest requires split records")
    required_split_names = {"training", "development", "confirmation",
                            "untouched_holdout"}
    missing_splits = sorted(required_split_names - set(splits))
    if missing_splits:
        _fail("split_manifest_mismatch",
              f"{context}: splitManifest missing corrected splits "
              f"{missing_splits}")
    membership_by_split = {}
    for name in sorted(split_defs):
        block = splits.get(name)
        if not isinstance(block, dict):
            _fail("split_manifest_mismatch",
                  f"{context}: splitManifest split {name!r} invalid")
        spec = split_defs[name]
        for key in ("start", "end"):
            if block.get(key) not in (None, "") \
                    and str(block.get(key))[:10] != str(spec[key])[:10]:
                _fail("split_manifest_mismatch",
                      f"{context}: splitManifest split {name} {key} "
                      f"{block.get(key)!r} disagrees with {spec[key]!r}")
        if block.get("datesDisjoint") is False \
                or block.get("outcomeIdsDisjoint") is False:
            _fail("split_manifest_mismatch",
                  f"{context}: splitManifest split {name} disjointness flags "
                  "must be true")
        entries = block.get("membershipEntries")
        if entries is None and isinstance(block.get("membership"), dict):
            entries = block["membership"].get("entries")
        if entries is None:
            _fail("missing_split_membership",
                  f"{context}: splitManifest split {name} lacks membership "
                  "entries; counts alone are insufficient")
        if not isinstance(entries, list):
            _fail("split_manifest_mismatch",
                  f"{context}: splitManifest split {name} membership entries "
                  "must be a list")
        normalized_entries = []
        seen_entry_cases = set()
        for entry in entries:
            if not isinstance(entry, dict):
                _fail("split_manifest_mismatch",
                      f"{context}: splitManifest split {name} membership entry "
                      "must be a mapping")
            case_id = str(entry.get("caseId") or "")
            if not case_id:
                _fail("split_manifest_mismatch",
                      f"{context}: splitManifest split {name} membership entry "
                      "missing caseId")
            if case_id in seen_entry_cases:
                _fail("split_manifest_mismatch",
                      f"{context}: splitManifest split {name} duplicate "
                      f"membership caseId {case_id}")
            seen_entry_cases.add(case_id)
            try:
                weight = float(entry.get("weight"))
            except (TypeError, ValueError):
                _fail("split_manifest_mismatch",
                      f"{context}: splitManifest split {name} membership "
                      f"weight invalid for {case_id}")
            if not math.isfinite(weight) or weight <= 0:
                _fail("split_manifest_mismatch",
                      f"{context}: splitManifest split {name} membership "
                      f"weight must be positive for {case_id}")
            if "caseFeatureRowDigest" not in entry:
                _fail("case_feature_row_missing",
                      f"{context}: splitManifest split {name} membership "
                      f"entry {case_id} lacks caseFeatureRowDigest; "
                      "regenerate with the current source contract")
            normalized_entries.append({
                "caseId": case_id,
                "outcomeId": str(entry.get("outcomeId") or ""),
                "origin": entry.get("origin"),
                "targetDate": entry.get("targetDate"),
                "gameId": str(entry.get("gameId") or ""),
                "playerId": str(entry.get("playerId") or ""),
                "weight": weight,
                "caseFeatureRowDigest": entry.get("caseFeatureRowDigest"),
                "caseFeatureRowContractVersion": entry.get(
                    "caseFeatureRowContractVersion"),
            })
        membership_by_split[name] = normalized_entries
        if block.get("eligibleCaseCount") is not None \
                and int(block["eligibleCaseCount"]) != len(normalized_entries):
            _fail("split_manifest_mismatch",
                  f"{context}: splitManifest split {name} eligibleCaseCount "
                  f"{block['eligibleCaseCount']} disagrees with membership "
                  f"entry count {len(normalized_entries)}")
        if block.get("eligibleOutcomeCount") is not None:
            actual_outcomes = len({item["outcomeId"]
                                   for item in normalized_entries})
            if int(block["eligibleOutcomeCount"]) != actual_outcomes:
                _fail("split_manifest_mismatch",
                      f"{context}: splitManifest split {name} "
                      f"eligibleOutcomeCount disagrees with membership entries")
    return {
        "splitManifestVersion": version,
        "splitManifestSha256": str(supplied_hash),
        "manifestHashRecomputed": recomputed_hash,
        "folds": {str(k): v for k, v in fold_map.items()},
        "membershipBySplit": membership_by_split,
        "splitBlocks": splits,
        "manifest": split_manifest,
    }


def _canonical_provenance_projection(canonical):
    if not isinstance(canonical, dict):
        return None
    keys = (
        "inputProvenanceVersion", "revisionContractVersion", "origin",
        "playerId", "gameId", "targetDate", "sources", "inputs",
        "requiredInputSources", "maxInputAvailability",
        "maxInputAvailabilitySource", "maxInputAvailabilityEvidenceQuality",
        "worstInputEvidenceQuality", "missingTimestampSources",
        "nonAuthoritativeSources", "authoritative", "diagnosticOnly",
        "cohortTag", "approximationLabels", "revisionDigest",
        "sourceRequirementContractVersion", "sourceDerivationVersion",
        "requiredSourceMap", "usedSourceMap", "unavailableSourceMap",
        "requiredSourceMapSha256", "usedSourceMapSha256",
        "unavailableSourceMapSha256", "sourceCompletenessDigest",
        "featureSourceDerivations", "featureSourceDerivationSha256",
        "selectedPathsByFamily", "sourceCompletenessStatus",
    )
    return {key: copy.deepcopy(canonical.get(key)) for key in keys
            if key in canonical}


def _case_binding_value(record, case_obj, keys):
    for source in (record, case_obj,
                   record.get("caseRecord") if isinstance(record, dict) else None):
        if not isinstance(source, dict):
            continue
        for key in keys:
            if key in source and source[key] not in (None, ""):
                return source[key], source
    return None, None


def _validate_real_case_manifest(case_manifest, *, context, target_version,
                                 target_league, target_weights,
                                 split_manifest_info):
    _mapping(case_manifest, f"{context}: caseManifest")
    version = case_manifest.get("caseManifestVersion")
    if version in (None, ""):
        _fail("missing_case_manifest",
              f"{context}: real package requires a canonical caseManifest "
              "with caseManifestVersion")
    if str(version) != str(mr.CANONICAL_CASE_MANIFEST_VERSION):
        if str(version) in ("pit-ml-case-manifest-1",
                            "pit-ml-case-manifest-0"):
            _fail("legacy_case_manifest",
                  f"{context}: legacy caseManifestVersion {version!r}; "
                  "source-complete feature rows require "
                  f"{mr.CANONICAL_CASE_MANIFEST_VERSION!r}")
        _fail("stale_case_manifest",
              f"{context}: caseManifest version {version!r} disagrees with "
              f"{mr.CANONICAL_CASE_MANIFEST_VERSION!r}")
    expected_columns_hash = _sha256_json(list(mf.FEATURE_COLUMNS))
    checks = (
        ("datasetVersion", mf.CORRECTED_DATASET_VERSION, "stale_case_manifest"),
        ("featureVersion", mf.FEATURE_VERSION, "incompatible_representation"),
        ("revisionContractVersion", mf.REVISION_CONTRACT_VERSION,
         "stale_case_manifest"),
        ("inputProvenanceVersion", mf.INPUT_PROVENANCE_VERSION,
         "stale_case_manifest"),
        ("sourceRequirementContractVersion",
         mf.SOURCE_REQUIREMENT_CONTRACT_VERSION, "stale_case_manifest"),
        ("caseFeatureRowContractVersion", mf.CASE_FEATURE_ROW_VERSION,
         "stale_case_manifest"),
        ("caseUniverseVersion", mf.CASE_UNIVERSE_VERSION,
         "stale_case_manifest"),
        ("originUniverseVersion", mf.CASE_UNIVERSE_VERSION,
         "stale_case_manifest"),
        ("splitManifestVersion", mr.CORRECTED_SPLIT_MANIFEST_VERSION,
         "stale_case_manifest"),
    )
    for field, expected, code in checks:
        if str(case_manifest.get(field) or "") != str(expected):
            _fail(code,
                  f"{context}: caseManifest {field} "
                  f"{case_manifest.get(field)!r} disagrees with {expected!r}")
    if case_manifest.get("featureColumnsSha256") not in (None, "") \
            and str(case_manifest.get("featureColumnsSha256")) \
            != expected_columns_hash:
        _fail("incompatible_representation",
              f"{context}: caseManifest featureColumnsSha256 disagrees with "
              "current feature columns")
    if case_manifest.get("scoringVersion") not in (None, "") \
            and str(case_manifest.get("scoringVersion")) != str(target_version):
        _fail("incompatible_scoring",
              f"{context}: caseManifest scoringVersion disagrees with package")
    if case_manifest.get("leagueId") not in (None, "") \
            and str(case_manifest.get("leagueId")) != str(target_league):
        _fail("canonical_identity_mismatch",
              f"{context}: caseManifest leagueId disagrees with package")
    if case_manifest.get("datasetMode") not in (None, "") \
            and str(case_manifest.get("datasetMode")) != "origin_universe":
        _fail("case_universe_ineligible",
              f"{context}: caseManifest datasetMode "
              f"{case_manifest.get('datasetMode')!r} is not origin_universe; "
              "retrospective diagnostic membership cannot enter real release "
              "evidence")
    if case_manifest.get("retrospectiveMatchedCohort") is True:
        _fail("case_universe_ineligible",
              f"{context}: caseManifest claims retrospectiveMatchedCohort; "
              "outcome-derived membership cannot enter real release evidence")
    if isinstance(case_manifest.get("scoringWeights"), dict):
        manifest_weights = {
            str(k): float(v)
            for k, v in case_manifest["scoringWeights"].items()}
        if manifest_weights != {str(k): float(v)
                                for k, v in target_weights.items()}:
            _fail("incompatible_scoring",
                  f"{context}: caseManifest scoringWeights disagree with package")
    supplied_split_sha = case_manifest.get("splitManifestSha256")
    if supplied_split_sha in (None, ""):
        _fail("case_manifest_hash_mismatch",
              f"{context}: caseManifest requires splitManifestSha256 binding")
    if str(supplied_split_sha) != str(
            split_manifest_info["splitManifestSha256"]):
        _fail("case_manifest_hash_mismatch",
              f"{context}: caseManifest splitManifestSha256 "
              f"{supplied_split_sha!r} disagrees with corrected split manifest "
              f"{split_manifest_info['splitManifestSha256']!r}")
    recomputed_hash = _recompute_manifest_hash(
        case_manifest, ["immutability.generatedManifestSha256",
                        "caseManifestSha256"])
    supplied_hashes = []
    if case_manifest.get("caseManifestSha256") not in (None, ""):
        supplied_hashes.append(str(case_manifest["caseManifestSha256"]))
    immutability = case_manifest.get("immutability")
    if isinstance(immutability, dict) \
            and immutability.get("generatedManifestSha256") not in (None, ""):
        supplied_hashes.append(str(immutability["generatedManifestSha256"]))
    if not supplied_hashes:
        _fail("case_manifest_hash_mismatch",
              f"{context}: caseManifest requires a generated manifest hash")
    if any(item != recomputed_hash for item in supplied_hashes):
        _fail("case_manifest_hash_mismatch",
              f"{context}: caseManifest hash {supplied_hashes!r} disagrees "
              f"with canonical recomputation {recomputed_hash!r}")
    raw_cases = case_manifest.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        _fail("missing_case_manifest",
              f"{context}: caseManifest requires a nonempty cases membership "
              "list")
    rows_by_id = {}
    canonical_rows = []
    for index, row in enumerate(raw_cases):
        if not isinstance(row, dict):
            _fail("invalid_package",
                  f"{context}: caseManifest case #{index} must be a mapping")
        origin_raw = row.get("origin")
        target_raw = row.get("targetDate")
        game_raw = row.get("gameId")
        player_raw = row.get("playerId")
        if any(value in (None, "") for value in
               (origin_raw, target_raw, game_raw, player_raw)):
            _fail("case_manifest_identity_mismatch",
                  f"{context}: caseManifest case #{index} requires canonical "
                  "origin/targetDate/gameId/playerId")
        target_day = _day(target_raw, f"caseManifest case #{index} targetDate")
        origin = replay.canonical_origin(
            origin_raw, context=f"caseManifest case #{index} origin")
        identity = replay.canonical_identity(
            origin=origin, target_date=target_day, game_id=str(game_raw),
            player_id=str(player_raw))
        case_id = identity["caseId"]
        outcome_id = identity["outcomeId"]
        if str(row.get("caseId") or "") != case_id:
            _fail("case_manifest_identity_mismatch",
                  f"{context}: caseManifest row caseId {row.get('caseId')!r} "
                  f"disagrees with canonical {case_id!r}")
        if str(row.get("outcomeId") or "") != outcome_id:
            _fail("case_manifest_identity_mismatch",
                  f"{context}: caseManifest row outcomeId "
                  f"{row.get('outcomeId')!r} disagrees with canonical "
                  f"{outcome_id!r}")
        if case_id in rows_by_id:
            _fail("case_manifest_duplicate_case",
                  f"{context}: caseManifest duplicate case {case_id!r}")
        row_digest = row.get("caseSha256")
        if row_digest in (None, ""):
            _fail("case_manifest_case_digest_missing",
                  f"{context}: caseManifest case {case_id} requires caseSha256")
        digest_payload = {key: copy.deepcopy(value)
                          for key, value in row.items() if key != "caseSha256"}
        if str(row_digest) != _sha256_json(digest_payload):
            _fail("case_manifest_case_digest_mismatch",
                  f"{context}: caseManifest case {case_id} caseSha256 disagrees "
                  "with canonical row recomputation")
        row_scoring = row.get("scoringVersion")
        if row_scoring not in (None, "") \
                and str(row_scoring) != str(target_version):
            _fail("incompatible_scoring",
                  f"{context}: caseManifest case {case_id} scoringVersion "
                  f"disagrees with package")
        row_league = row.get("leagueId")
        if row_league not in (None, "") \
                and str(row_league) != str(target_league):
            _fail("canonical_identity_mismatch",
                  f"{context}: caseManifest case {case_id} leagueId disagrees "
                  "with package")
        if str(row.get("featureVersion") or "") != str(mf.FEATURE_VERSION):
            _fail("incompatible_representation",
                  f"{context}: caseManifest case {case_id} featureVersion "
                  "disagrees with current schema")
        if str(row.get("originVersion") or "") != str(replay.ORIGIN_VERSION):
            _fail("incompatible_representation",
                  f"{context}: caseManifest case {case_id} originVersion "
                  "disagrees with current origin contract")
        expected_corrected_split = mr.corrected_split_for_day(target_day)
        corrected_split = str(row.get("correctedSplit") or "")
        if corrected_split != expected_corrected_split:
            _fail("case_manifest_split_mismatch",
                  f"{context}: caseManifest case {case_id} correctedSplit "
                  f"{corrected_split!r} disagrees with canonical "
                  f"{expected_corrected_split!r}")
        evaluation_split = str(row.get("evaluationSplit")
                               or row.get("split") or "")
        if row.get("split") not in (None, "") \
                and row.get("evaluationSplit") not in (None, "") \
                and str(row.get("split")) != str(row.get("evaluationSplit")):
            _fail("case_manifest_split_mismatch",
                  f"{context}: caseManifest case {case_id} split disagrees "
                  "with evaluationSplit")
        if not evaluation_split or evaluation_split in ("training",
                                                         "outside_contract"):
            _fail("out_of_fold_required",
                  f"{context}: caseManifest case {case_id} has invalid "
                  f"out-of-fold split {evaluation_split!r}")
        expected_fold = mr.canonical_fold_spec_for_day(target_day)
        expected_fold_number = expected_fold["fold"] if expected_fold else None
        row_fold = row.get("fold")
        row_fold_number = int(row_fold) if row_fold not in (None, "") else None
        if row_fold_number != expected_fold_number:
            _fail("case_manifest_fold_mismatch",
                  f"{context}: caseManifest case {case_id} fold "
                  f"{row_fold!r} disagrees with canonical "
                  f"{expected_fold_number!r} for target date {target_day}")
        if expected_fold is not None and row.get("foldInfo") is not None:
            try:
                normalized_fold = _normalize_fold_payload(
                    row.get("foldInfo"), "caseManifest foldInfo")
            except EnsembleEvidenceError:
                normalized_fold = None
            if normalized_fold is None \
                    or not _same_fold_spec(normalized_fold, expected_fold):
                _fail("case_manifest_fold_mismatch",
                      f"{context}: caseManifest case {case_id} foldInfo "
                      "disagrees with canonical fold")
        if expected_fold_number in (1, 2, 3, 4) \
                and expected_corrected_split == "training":
            if evaluation_split != "fold_validation" \
                    and not evaluation_split.startswith("fold_"):
                _fail("case_manifest_split_mismatch",
                      f"{context}: caseManifest case {case_id} earlier-fold "
                      f"evaluation split {evaluation_split!r} is not a fold "
                      "validation split")
        elif expected_corrected_split in ("development", "confirmation",
                                          "untouched_holdout"):
            if evaluation_split != expected_corrected_split:
                _fail("case_manifest_split_mismatch",
                      f"{context}: caseManifest case {case_id} evaluation split "
                      f"{evaluation_split!r} disagrees with corrected split "
                      f"{expected_corrected_split!r}")
        try:
            row_weight = float(row.get("caseWeight"))
        except (TypeError, ValueError):
            _fail("case_manifest_weight_mismatch",
                  f"{context}: caseManifest case {case_id} caseWeight invalid")
        if not math.isfinite(row_weight) or row_weight <= 0:
            _fail("case_manifest_weight_mismatch",
                  f"{context}: caseManifest case {case_id} caseWeight must be "
                  "positive")
        universe = row.get("caseUniverse")
        if not isinstance(universe, dict):
            _fail("missing_case_universe",
                  f"{context}: caseManifest case {case_id} requires "
                  "caseUniverse")
        universe_case = {
            "origin": origin, "targetDate": target_day,
            "gameId": identity["gameId"], "playerId": identity["playerId"],
            "caseId": case_id, "outcomeId": outcome_id,
            "team": row.get("team"), "opponent": row.get("opponent"),
            "caseUniverse": universe,
        }
        universe_validation = mf.validate_case_universe(
            universe_case, origin=origin, player_id=identity["playerId"],
            game_id=identity["gameId"], target_date=target_day,
            require_authoritative=True, allow_diagnostic=False)
        if not universe_validation.get("eligibleAuthoritative"):
            _fail("case_universe_ineligible",
                  f"{context}: caseManifest case {case_id} origin universe "
                  f"ineligible: status={universe_validation.get('status')} "
                  f"reasons={','.join(universe_validation.get('rejectionReasons') or [])}")
        origin_universe_row = row.get("originUniverse")
        if origin_universe_row is not None:
            if not isinstance(origin_universe_row, dict):
                _fail("case_manifest_universe_mismatch",
                      f"{context}: caseManifest case {case_id} originUniverse "
                      "must be a mapping")
            for field, expected_value in (
                    ("origin", origin), ("targetDate", target_day),
                    ("gameId", identity["gameId"]),
                    ("playerId", identity["playerId"])):
                if origin_universe_row.get(field) not in (None, "") \
                        and (str(origin_universe_row.get(field))[:10]
                             if field == "targetDate"
                             else str(origin_universe_row.get(field))) \
                        != str(expected_value):
                    _fail("case_manifest_universe_mismatch",
                          f"{context}: caseManifest case {case_id} "
                          f"originUniverse.{field} disagrees with canonical "
                          "identity")
            if origin_universe_row.get("forecastOpportunity") is False \
                    or origin_universe_row.get(
                        "authoritativeActivationEligible") is False:
                _fail("case_universe_ineligible",
                      f"{context}: caseManifest case {case_id} "
                      "originUniverse is not forecast/activation eligible")
            if origin_universe_row.get("targetIdentificationSource") not in (
                    None, "", "origin_known_player_game_universe"):
                _fail("case_universe_ineligible",
                      f"{context}: caseManifest case {case_id} "
                      "originUniverse targetIdentificationSource is not "
                      "origin-known")
        provenance = row.get("inputProvenance")
        if not isinstance(provenance, dict):
            _fail("missing_case_input_provenance",
                  f"{context}: caseManifest case {case_id} requires full "
                  "inputProvenance")
        feature_row = row.get("featureRow")
        if row.get("featureRowStatus") != "complete" \
                or not isinstance(feature_row, dict):
            _fail("missing_case_feature_row",
                  f"{context}: caseManifest case {case_id} requires a frozen "
                  "featureRow with canonical source/missingness digest")
        if str(feature_row.get("version") or "") \
                != str(mf.CASE_FEATURE_ROW_VERSION):
            _fail("stale_case_feature_row",
                  f"{context}: caseManifest case {case_id} featureRow version "
                  f"{feature_row.get('version')!r} disagrees with "
                  f"{mf.CASE_FEATURE_ROW_VERSION!r}")
        if str(feature_row.get("featureVersion") or "") \
                != str(mf.FEATURE_VERSION) \
                or str(feature_row.get("sourceRequirementContractVersion")
                       or "") != str(mf.SOURCE_REQUIREMENT_CONTRACT_VERSION):
            _fail("stale_case_feature_row",
                  f"{context}: caseManifest case {case_id} featureRow contract "
                  "versions disagree with current schema")
        for field, expected_value in (
                ("caseId", case_id), ("outcomeId", outcome_id),
                ("origin", origin), ("targetDate", target_day),
                ("gameId", identity["gameId"]),
                ("playerId", identity["playerId"])):
            if str(feature_row.get(field) or "") != str(expected_value):
                _fail("case_feature_row_mismatch",
                      f"{context}: caseManifest case {case_id} featureRow "
                      f"{field} {feature_row.get(field)!r} disagrees with "
                      f"canonical {expected_value!r}")
        if str(feature_row.get("featureColumnsSha256") or "") \
                != _sha256_json(list(mf.FEATURE_COLUMNS)):
            _fail("feature_column_order_mismatch",
                  f"{context}: caseManifest case {case_id} featureRow "
                  "featureColumnsSha256 disagrees with ordered schema")
        raw_row_features = feature_row.get("features")
        raw_row_missingness = feature_row.get("missingness")
        try:
            canonical_row_features, canonical_row_missing = (
                mf._canonical_feature_values(raw_row_features,
                                             raw_row_missingness))
        except ValueError as error:
            _fail("malformed_feature_vector",
                  f"{context}: caseManifest case {case_id} featureRow invalid: "
                  f"{error}")
        if str(feature_row.get("featuresSha256") or "") \
                != _sha256_json(canonical_row_features) \
                or str(feature_row.get("missingnessSha256") or "") \
                != _sha256_json(canonical_row_missing):
            _fail("case_feature_row_mismatch",
                  f"{context}: caseManifest case {case_id} featureRow "
                  "features/missingness digest mismatch")
        feature_flags = feature_row.get("missingnessFlags")
        if not isinstance(feature_flags, dict):
            _fail("case_feature_row_mismatch",
                  f"{context}: caseManifest case {case_id} featureRow "
                  "missingnessFlags must be a mapping")
        feature_derivations = feature_row.get("sourceDerivations")
        if not isinstance(feature_derivations, dict) \
                or str(feature_row.get("sourceDerivationSha256") or "") \
                != _sha256_json(feature_derivations):
            _fail("case_feature_row_mismatch",
                  f"{context}: caseManifest case {case_id} featureRow "
                  "sourceDerivations missing or digest mismatch")
        recomputed_row_digest = mf.canonical_case_feature_row_digest(row)
        if str(row.get("featureRowDigest") or "") \
                != str(recomputed_row_digest) \
                or str(feature_row.get("rowDigest") or "") \
                != str(recomputed_row_digest):
            _fail("case_manifest_provenance_mismatch",
                  f"{context}: caseManifest case {case_id} featureRow digest "
                  "disagrees with canonical identity/features/derivation/"
                  f"provenance binding (recomputed {recomputed_row_digest!r})")
        feature_case = {
            "origin": origin, "targetDate": target_day,
            "gameId": identity["gameId"], "playerId": identity["playerId"],
            "caseId": case_id, "outcomeId": outcome_id,
            "features": canonical_row_features,
            "missingness": canonical_row_missing,
            "missingnessFlags": copy.deepcopy(feature_flags),
            "featureColumns": list(mf.FEATURE_COLUMNS),
            "featureColumnsSha256": mf.feature_columns_sha256(),
            "featureVectorLength": len(mf.FEATURE_COLUMNS),
            "caseUniverse": universe,
            "scoringVersion": row.get("scoringVersion"),
        }
        provenance_result = mf.recompute_case_input_provenance(
            provenance, origin=origin,
            expected_identity={
                "playerId": identity["playerId"],
                "gameId": identity["gameId"],
                "targetDate": target_day,
            }, require_identity=True, case=feature_case)
        if provenance_result.get("status") != "authoritative_eligible" \
                or not provenance_result.get("canonical", {}).get(
                    "authoritative"):
            _fail("case_provenance_invalid",
                  f"{context}: caseManifest case {case_id} input provenance "
                  f"is not canonical authoritative: "
                  f"status={provenance_result.get('status')} "
                  f"reasons={','.join(provenance_result.get('rejectionReasons') or [])}")
        canonical_prov = provenance_result["canonical"]
        if str(feature_row.get("inputProvenanceDigest") or "") \
                != str(canonical_prov.get("revisionDigest") or "") \
                or str(feature_row.get("sourceCompletenessDigest") or "") \
                != str(canonical_prov.get("sourceCompletenessDigest") or ""):
            _fail("case_manifest_provenance_mismatch",
                  f"{context}: caseManifest case {case_id} featureRow "
                  "provenance/source-completeness digest disagrees with "
                  "canonical provenance recomputation")
        source_observations = row.get("sourceObservations")
        if not isinstance(source_observations, list) or not source_observations:
            _fail("case_manifest_source_observation_mismatch",
                  f"{context}: caseManifest case {case_id} requires nonempty "
                  "sourceObservations")
        expected_observations = mf.canonical_source_observations(provenance)
        if _canonical_json(source_observations) != _canonical_json(
                expected_observations):
            _fail("case_manifest_source_observation_mismatch",
                  f"{context}: caseManifest case {case_id} sourceObservations "
                  "disagree with canonical provenance inputs")
        if row.get("sourceObservationDigest") not in (None, "") \
                and str(row.get("sourceObservationDigest")) \
                != _sha256_json(expected_observations):
            _fail("case_manifest_source_observation_mismatch",
                  f"{context}: caseManifest case {case_id} "
                  "sourceObservationDigest disagrees with source observations")
        if row.get("inputProvenanceDigest") not in (None, "") \
                and str(row.get("inputProvenanceDigest")) \
                != str(canonical_prov.get("revisionDigest")):
            _fail("case_manifest_provenance_mismatch",
                  f"{context}: caseManifest case {case_id} "
                  "inputProvenanceDigest disagrees with canonical provenance")
        if row.get("inputProvenanceAuthoritative") is False \
                or row.get("inputProvenanceStatus") not in (
                    None, "", "authoritative_eligible"):
            _fail("case_manifest_provenance_mismatch",
                  f"{context}: caseManifest case {case_id} records "
                  "non-authoritative input provenance")
        outcome = row.get("outcome")
        if outcome is not None and not isinstance(outcome, dict):
            _fail("outcome_evidence_invalid",
                  f"{context}: caseManifest case {case_id} outcome must be a "
                  "mapping or null for an unobserved scheduled opportunity")
        expected_primary = mr._case_manifest_primary_membership(outcome)
        if "primarySplitMembership" not in row \
                or not isinstance(row.get("primarySplitMembership"), bool):
            _fail("case_manifest_membership_mismatch",
                  f"{context}: caseManifest case {case_id} requires boolean "
                  "primarySplitMembership")
        if bool(row.get("primarySplitMembership")) != expected_primary:
            _fail("case_manifest_membership_mismatch",
                  f"{context}: caseManifest case {case_id} "
                  "primarySplitMembership disagrees with outcome evidence")
        if outcome is None:
            if bool(row.get("primarySplitMembership")):
                _fail("case_manifest_outcome_mismatch",
                      f"{context}: caseManifest case {case_id} primary case "
                      "requires an observed outcome revision/status record")
            if any(key in row and row.get(key) not in (None, "") for key in (
                    "outcomeRevisionId", "outcomeStatus",
                    "outcomePlayedVerified")):
                _fail("case_manifest_outcome_mismatch",
                      f"{context}: caseManifest case {case_id} has null outcome "
                      "but non-null flattened outcome fields")
        else:
            for field, expected in (
                    ("outcomeId", outcome_id), ("targetDate", target_day),
                    ("gameId", identity["gameId"]),
                    ("playerId", identity["playerId"])):
                if outcome.get(field) not in (None, "") \
                        and str(outcome.get(field)) != str(expected):
                    _fail("case_manifest_outcome_mismatch",
                          f"{context}: caseManifest case {case_id} outcome "
                          f"{field} disagrees with canonical identity")
            if str(outcome.get("outcomeId") or "") != outcome_id \
                    or str(outcome.get("targetDate") or "")[:10] != target_day \
                    or str(outcome.get("gameId") or "") != identity["gameId"] \
                    or str(outcome.get("playerId") or "") != identity["playerId"]:
                _fail("case_manifest_outcome_mismatch",
                      f"{context}: caseManifest case {case_id} outcome identity "
                      "incomplete or mismatched")
            if not str(outcome.get("revisionId") or "").strip():
                _fail("case_manifest_outcome_mismatch",
                      f"{context}: caseManifest case {case_id} outcome requires "
                      "revisionId")
            if not str(outcome.get("status") or "").strip():
                _fail("case_manifest_outcome_mismatch",
                      f"{context}: caseManifest case {case_id} outcome requires "
                      "status")
            if "playedVerified" not in outcome \
                    or not isinstance(outcome.get("playedVerified"), bool):
                _fail("case_manifest_outcome_mismatch",
                      f"{context}: caseManifest case {case_id} outcome requires "
                      "boolean playedVerified")
            if outcome.get("outcomeRevisionVersion") not in (None, "") \
                    and str(outcome.get("outcomeRevisionVersion")) \
                    != str(mf.OUTCOME_REVISION_VERSION):
                _fail("stale_case_manifest",
                      f"{context}: caseManifest case {case_id} "
                      "outcomeRevisionVersion disagrees with current contract")
            if outcome.get("revisionContractVersion") not in (None, "") \
                    and str(outcome.get("revisionContractVersion")) \
                    != str(mf.REVISION_CONTRACT_VERSION):
                _fail("stale_case_manifest",
                      f"{context}: caseManifest case {case_id} "
                      "revisionContractVersion disagrees with current contract")
            for flat_key, outcome_key in (
                    ("outcomeRevisionId", "revisionId"),
                    ("outcomeStatus", "status"),
                    ("outcomePlayedVerified", "playedVerified")):
                if flat_key in row and row.get(flat_key) != outcome.get(
                        outcome_key):
                    _fail("case_manifest_outcome_mismatch",
                          f"{context}: caseManifest case {case_id} {flat_key} "
                          f"disagrees with outcome.{outcome_key}")
        stored = {
            "row": row, "origin": origin, "targetDate": target_day,
            "caseId": case_id, "outcomeId": outcome_id,
            "identity": identity, "fold": row_fold_number,
            "foldInfo": row.get("foldInfo"),
            "split": evaluation_split,
            "correctedSplit": corrected_split,
            "caseWeight": row_weight,
            "primarySplitMembership": expected_primary,
            "caseUniverse": universe,
            "originUniverse": origin_universe_row,
            "universeValidation": universe_validation,
            "provenance": provenance,
            "canonicalProvenance": canonical_prov,
            "provenanceProjection": _canonical_provenance_projection(
                canonical_prov),
            "sourceObservations": expected_observations,
            "featureRow": feature_row,
            "featureRowDigest": recomputed_row_digest,
            "featureRowStatus": row.get("featureRowStatus"),
            "outcome": outcome,
        }
        rows_by_id[case_id] = stored
        canonical_rows.append(stored)
    counts = case_manifest.get("counts")
    if not isinstance(counts, dict):
        _fail("case_manifest_count_mismatch",
              f"{context}: caseManifest requires exact counts")
    primary_rows = [item for item in canonical_rows
                    if item.get("primarySplitMembership")]
    computed_counts = {
        "caseCount": len(canonical_rows),
        "outcomeCount": len({item["outcomeId"] for item in canonical_rows}),
        "primaryMembershipCaseCount": len(primary_rows),
        "nonPrimaryCaseCount": len(canonical_rows) - len(primary_rows),
        "bySplit": dict(sorted(Counter(
            item["split"] for item in canonical_rows).items())),
        "byCorrectedSplit": dict(sorted(Counter(
            item["correctedSplit"] for item in canonical_rows).items())),
        "byFold": dict(sorted(Counter(
            str(item["fold"]) if item["fold"] is not None else "none"
            for item in canonical_rows).items())),
        "byScoringVersion": dict(sorted(Counter(
            str(item["row"].get("scoringVersion"))
            for item in canonical_rows).items())),
        "byLeague": dict(sorted(Counter(
            str(item["row"].get("leagueId")) for item in canonical_rows).items())),
    }
    if int(counts.get("caseCount", -1)) != computed_counts["caseCount"]:
        _fail("case_manifest_count_mismatch",
              f"{context}: caseManifest counts.caseCount "
              f"{counts.get('caseCount')!r} disagrees with actual cases "
              f"{computed_counts['caseCount']}")
    if int(counts.get("outcomeCount", -1)) != computed_counts["outcomeCount"]:
        _fail("case_manifest_count_mismatch",
              f"{context}: caseManifest counts.outcomeCount disagrees with "
              "actual cases")
    for key in ("primaryMembershipCaseCount", "nonPrimaryCaseCount"):
        if key in counts and int(counts[key]) != computed_counts[key]:
            _fail("case_manifest_count_mismatch",
                  f"{context}: caseManifest counts.{key} disagrees with "
                  "actual cases")
    for key in ("bySplit", "byCorrectedSplit", "byFold",
                "byScoringVersion", "byLeague"):
        supplied_map = counts.get(key)
        if supplied_map is None:
            continue
        if not isinstance(supplied_map, dict) or {
                str(k): int(v) for k, v in supplied_map.items()} \
                != computed_counts[key]:
            _fail("case_manifest_count_mismatch",
                  f"{context}: caseManifest counts.{key} disagrees with "
                  "actual case membership")
    case_ids = sorted(rows_by_id)
    if case_manifest.get("caseIds") is not None:
        supplied_ids = [str(item) for item in case_manifest.get("caseIds") or []]
        if sorted(supplied_ids) != case_ids:
            _fail("case_manifest_membership_mismatch",
                  f"{context}: caseManifest caseIds list disagrees with actual "
                  "case rows")
    if case_manifest.get("caseIdsSha256") not in (None, "") \
            and str(case_manifest["caseIdsSha256"]) != _sha256_json(case_ids):
        _fail("case_manifest_hash_mismatch",
              f"{context}: caseManifest caseIdsSha256 disagrees with actual "
              "case rows")
    pregame_membership = case_manifest.get("pregameOpportunityMembership")
    if isinstance(pregame_membership, dict):
        pregame_entries = pregame_membership.get("entries")
        if not isinstance(pregame_entries, list):
            _fail("case_manifest_membership_mismatch",
                  f"{context}: caseManifest pregameOpportunityMembership "
                  "requires an entries list")
        pregame_ids = sorted(
            str(entry.get("caseId"))
            for entry in pregame_entries if isinstance(entry, dict))
        if pregame_ids != case_ids:
            _fail("case_manifest_membership_mismatch",
                  f"{context}: caseManifest pregameOpportunityMembership "
                  "entries disagree with frozen case membership")
        pregame_counts = pregame_membership.get("counts")
        if isinstance(pregame_counts, dict) \
                and pregame_counts.get("caseCount") is not None \
                and int(pregame_counts["caseCount"]) != len(case_ids):
            _fail("case_manifest_membership_mismatch",
                  f"{context}: caseManifest pregameOpportunityMembership "
                  "caseCount disagrees with frozen case membership")
        if pregame_membership.get("caseIdsSha256") not in (None, "") \
                and str(pregame_membership["caseIdsSha256"]) \
                != _sha256_json(case_ids):
            _fail("case_manifest_membership_mismatch",
                  f"{context}: caseManifest pregameOpportunityMembership "
                  "caseIdsSha256 disagrees with frozen case membership")
        if case_manifest.get("pregameInputProvenanceSha256") not in (None, "") \
                and pregame_membership.get("inputProvenanceSha256") not in (
                    None, "") \
                and str(case_manifest["pregameInputProvenanceSha256"]) \
                != str(pregame_membership["inputProvenanceSha256"]):
            _fail("case_manifest_provenance_mismatch",
                  f"{context}: caseManifest pregameInputProvenanceSha256 "
                  "disagrees with pregameOpportunityMembership")
    identity_rows = [
        {
            "caseId": item["caseId"], "outcomeId": item["outcomeId"],
            "origin": item["origin"], "targetDate": item["targetDate"],
            "gameId": item["identity"]["gameId"],
            "playerId": item["identity"]["playerId"],
            "leagueId": str(item["row"].get("leagueId")),
            "scoringVersion": str(item["row"].get("scoringVersion")),
            "split": item["split"],
            "correctedSplit": item["correctedSplit"],
            "fold": item["fold"],
            "caseWeight": item["caseWeight"],
        } for item in canonical_rows]
    if case_manifest.get("membershipSha256") not in (None, "") \
            and str(case_manifest["membershipSha256"]) \
            != _sha256_json(identity_rows):
        _fail("case_manifest_membership_mismatch",
              f"{context}: caseManifest membershipSha256 disagrees with actual "
              "case membership")
    sorted_rows = sorted((item["row"] for item in canonical_rows),
                         key=lambda item: str(item.get("caseId")))
    if case_manifest.get("casesSha256") not in (None, "") \
            and str(case_manifest["casesSha256"]) != _sha256_json(sorted_rows):
        _fail("case_manifest_hash_mismatch",
              f"{context}: caseManifest casesSha256 disagrees with actual cases")
    # Cross-check split-manifest membership exactly against canonical rows.
    membership_by_split = split_manifest_info["membershipBySplit"]
    expected_by_split = defaultdict(list)
    for item in primary_rows:
        expected_by_split[item["correctedSplit"]].append({
            "caseId": item["caseId"], "outcomeId": item["outcomeId"],
            "origin": item["origin"], "targetDate": item["targetDate"],
            "gameId": item["identity"]["gameId"],
            "playerId": item["identity"]["playerId"],
            "weight": item["caseWeight"],
            "caseFeatureRowDigest": item.get("featureRowDigest"),
            "caseFeatureRowContractVersion": mf.CASE_FEATURE_ROW_VERSION,
        })
    for split_name, entries in membership_by_split.items():
        expected_entries = sorted(expected_by_split.get(split_name, []),
                                  key=lambda item: item["caseId"])
        supplied_entries = sorted(entries, key=lambda item: item["caseId"])
        if supplied_entries != expected_entries:
            supplied_ids = {item["caseId"] for item in supplied_entries}
            expected_ids = {item["caseId"] for item in expected_entries}
            _fail("case_manifest_membership_mismatch",
                  f"{context}: splitManifest split {split_name} membership "
                  "disagrees with canonical case manifest: "
                  f"missingFromSplit={sorted(expected_ids - supplied_ids)[:5]} "
                  f"extraInSplit={sorted(supplied_ids - expected_ids)[:5]}")
    for split_name in expected_by_split:
        if split_name not in membership_by_split \
                and changed_membership_required(split_name):
            _fail("case_manifest_membership_mismatch",
                  f"{context}: case manifest has cases in split {split_name!r} "
                  "absent from splitManifest membership")
    for split_name, block in split_manifest_info["splitBlocks"].items():
        if not isinstance(block, dict) or not isinstance(
                block.get("outcomeIds"), list):
            continue
        expected_outcome_ids = sorted({
            item["outcomeId"] for item in canonical_rows
            if item["correctedSplit"] == split_name})
        supplied_outcome_ids = sorted(
            str(item) for item in block.get("outcomeIds"))
        if supplied_outcome_ids != expected_outcome_ids:
            _fail("case_manifest_membership_mismatch",
                  f"{context}: splitManifest split {split_name} outcomeIds "
                  "disagrees with canonical case manifest")
    # Cross-check rolling fold validation membership where present.
    for fold_number, entry in split_manifest_info["folds"].items():
        validation = entry.get("validation")
        if not isinstance(validation, dict):
            continue
        fold_entries = validation.get("entries")
        if not isinstance(fold_entries, list):
            continue
        supplied_fold_cases = sorted(str(item.get("caseId"))
                                     for item in fold_entries
                                     if isinstance(item, dict))
        expected_fold_cases = sorted(
            item["caseId"] for item in primary_rows
            if item["fold"] == int(fold_number))
        if supplied_fold_cases != expected_fold_cases:
            exclusion_counts = validation.get("exclusionCounts") or {}
            fit_validation = entry.get("fitManifestValidation") or {}
            cleared_for_fit = (
                not supplied_fold_cases
                and expected_fold_cases
                and int(validation.get("eligibleCaseCount") or 0) == 0
                and int(exclusion_counts.get(
                    "excluded_fit_manifest_non_authoritative", 0))
                == len(expected_fold_cases)
                and entry.get("fitManifestAuthoritative") is False
                and fit_validation.get("authoritativeGateMet") is False)
            if not cleared_for_fit:
                _fail("case_manifest_fold_mismatch",
                      f"{context}: splitManifest fold {fold_number} validation "
                      "membership disagrees with canonical case manifest")
    return {
        "caseManifestVersion": str(version),
        "caseManifestSha256": str(recomputed_hash),
        "casesById": rows_by_id,
        "caseIds": case_ids,
        "counts": computed_counts,
        "manifest": case_manifest,
    }


def changed_membership_required(split_name):
    return split_name in ("training", "development", "confirmation",
                          "untouched_holdout")


def _validate_real_package_case_bindings(
        *, canonical_cases, parsed_components, component_ids, context,
        target_version, target_league, case_manifest_info, split_manifest_info):
    manifest_cases = case_manifest_info["casesById"]
    exported_ids = set(canonical_cases)
    manifest_ids = set(manifest_cases)
    # Scheduled origin-universe opportunities with no observed outcome may be
    # frozen as non-primary rows (outcome=null) in the canonical manifest; a
    # real package exports exactly the observed-outcome membership rows.
    manifest_exportable_ids = {
        case_id for case_id, item in manifest_cases.items()
        if isinstance(item.get("outcome"), dict)}
    missing_from_manifest = sorted(exported_ids - manifest_ids)
    extra_exported = sorted(exported_ids - manifest_exportable_ids)
    missing_from_package = sorted(manifest_exportable_ids - exported_ids)
    extra_in_manifest = sorted(manifest_ids - exported_ids
                               - {case_id for case_id, item in
                                  manifest_cases.items()
                                  if item.get("outcome") is None})
    if missing_from_manifest or missing_from_package or extra_exported \
            or extra_in_manifest:
        _fail("case_manifest_membership_mismatch",
              f"{context}: exported case membership differs from frozen "
              f"caseManifest observed membership: "
              f"missingFromManifest={missing_from_manifest[:5]} "
              f"missingFromPackage={missing_from_package[:5]} "
              f"extraExported={extra_exported[:5]} "
              f"extraInManifest={extra_in_manifest[:5]}")
    bindings = {}
    for case_id in sorted(canonical_cases):
        canonical = canonical_cases[case_id]
        manifest_case = manifest_cases[case_id]
        identity = canonical["identity"]
        row = manifest_case["row"]
        # Every component record for a real case must carry the binding.
        component_bindings = []
        for component_id in component_ids:
            parsed = canonical["entries"].get(component_id)
            if parsed is None:
                continue
            record = parsed["record"]
            case_obj = parsed["caseObj"]
            provenance, _ = _case_binding_value(
                record, case_obj, ("inputProvenance", "caseInputProvenance"))
            universe, _ = _case_binding_value(
                record, case_obj, ("caseUniverse",))
            origin_universe, _ = _case_binding_value(
                record, case_obj, ("originUniverse",))
            observations, _ = _case_binding_value(
                record, case_obj, ("sourceObservations",))
            if not isinstance(provenance, dict):
                _fail("missing_case_input_provenance",
                      f"{context} component {component_id} case {case_id}: "
                      "real package requires full inputProvenance on every "
                      "exported case")
            if not isinstance(universe, dict):
                _fail("missing_case_universe",
                      f"{context} component {component_id} case {case_id}: "
                      "real package requires caseUniverse on every exported "
                      "case")
            if not isinstance(observations, list) or not observations:
                _fail("case_manifest_source_observation_mismatch",
                      f"{context} component {component_id} case {case_id}: "
                      "real package requires exported sourceObservations")
            frozen_feature_row = manifest_case.get("featureRow")
            if manifest_case.get("featureRowStatus") != "complete" \
                    or not isinstance(frozen_feature_row, dict):
                _fail("missing_case_feature_row",
                      f"{context} component {component_id} case {case_id}: "
                      "real package requires the frozen manifest featureRow")
            frozen_features = frozen_feature_row.get("features")
            frozen_missingness = frozen_feature_row.get("missingness")
            frozen_flags = frozen_feature_row.get("missingnessFlags") or {}
            try:
                frozen_canonical_features, frozen_canonical_missing = (
                    mf._canonical_feature_values(
                        frozen_features, frozen_missingness))
            except ValueError as error:
                _fail("malformed_feature_vector",
                      f"{context} component {component_id} case {case_id}: "
                      f"frozen featureRow invalid: {error}")
            exported_features, exported_source_obj = _case_binding_value(
                record, case_obj, ("features",))
            exported_columns, _ = _case_binding_value(
                record, case_obj, ("featureColumns",))
            if exported_columns not in (None, "") \
                    and list(exported_columns) != list(mf.FEATURE_COLUMNS):
                _fail("feature_column_order_mismatch",
                      f"{context} component {component_id} case {case_id}: "
                      "exported featureColumns do not match ordered current "
                      "schema")
            exported_columns_sha, _ = _case_binding_value(
                record, case_obj, ("featureColumnsSha256",))
            if exported_columns_sha not in (None, "") \
                    and str(exported_columns_sha) \
                    != mf.feature_columns_sha256():
                _fail("feature_column_order_mismatch",
                      f"{context} component {component_id} case {case_id}: "
                      "exported featureColumnsSha256 disagrees with current "
                      "ordered schema")
            exported_length, _ = _case_binding_value(
                record, case_obj, ("featureVectorLength",))
            if exported_length not in (None, "") \
                    and int(exported_length) != len(mf.FEATURE_COLUMNS):
                _fail("malformed_feature_vector_length",
                      f"{context} component {component_id} case {case_id}: "
                      f"exported featureVectorLength {exported_length!r} != "
                      f"{len(mf.FEATURE_COLUMNS)}")
            exported_missingness, _ = _case_binding_value(
                record, case_obj, ("missingness",))
            exported_feature_row_digest, _ = _case_binding_value(
                record, case_obj, ("featureRowDigest",
                                   "caseFeatureRowDigest"))
            if exported_feature_row_digest not in (None, "") \
                    and str(exported_feature_row_digest) \
                    != str(manifest_case.get("featureRowDigest") or ""):
                _fail("case_feature_row_mismatch",
                      f"{context} component {component_id} case {case_id}: "
                      "exported featureRowDigest disagrees with frozen "
                      "caseManifest")
            if exported_features is not None:
                if not isinstance(exported_features, (list, tuple, np.ndarray)) \
                        or len(exported_features) != len(mf.FEATURE_COLUMNS):
                    _fail("malformed_feature_vector_length",
                          f"{context} component {component_id} case {case_id}: "
                          f"exported feature vector length "
                          f"{len(exported_features) if isinstance(exported_features, (list, tuple, np.ndarray)) else 'invalid'} "
                          f"!= {len(mf.FEATURE_COLUMNS)}")
                try:
                    exported_canonical_features, exported_derived_missing = (
                        mf._canonical_feature_values(
                            exported_features, exported_missingness))
                except ValueError as error:
                    _fail("malformed_feature_vector",
                          f"{context} component {component_id} case {case_id}: "
                          f"exported feature vector invalid: {error}")
                if exported_canonical_features != frozen_canonical_features:
                    _fail("case_feature_row_mismatch",
                          f"{context} component {component_id} case {case_id}: "
                          "exported feature values disagree with the frozen "
                          "caseManifest featureRow")
                if exported_missingness is not None \
                        and exported_derived_missing != frozen_canonical_missing:
                    _fail("case_feature_row_mismatch",
                          f"{context} component {component_id} case {case_id}: "
                          "exported missingness vector disagrees with frozen "
                          "caseManifest featureRow")
            exported_flags, _ = _case_binding_value(
                record, case_obj, ("missingnessFlags",))
            if exported_flags is not None \
                    and _canonical_json(exported_flags) \
                    != _canonical_json(frozen_flags):
                _fail("case_feature_row_mismatch",
                      f"{context} component {component_id} case {case_id}: "
                      "exported missingnessFlags disagree with frozen "
                      "caseManifest featureRow")
            binding_case = dict(record)
            for key in ("origin", "targetDate", "gameId", "playerId",
                        "caseId", "outcomeId", "team", "opponent",
                        "coverage", "scoringVersion"):
                if key not in binding_case and key in case_obj:
                    binding_case[key] = case_obj[key]
            for key, expected_value in (
                    ("origin", canonical["origin"]),
                    ("targetDate", canonical["targetDate"]),
                    ("gameId", canonical["gameId"]),
                    ("playerId", canonical["playerId"]),
                    ("caseId", case_id),
                    ("outcomeId", identity["outcomeId"])):
                binding_case[key] = expected_value
            # Use exported features when present (already verified equal to the
            # frozen row); otherwise retrieve the frozen row rather than
            # silently disabling source/feature checks.
            binding_case["features"] = (
                exported_canonical_features
                if exported_features is not None else frozen_canonical_features)
            binding_case["missingness"] = (
                exported_derived_missing
                if exported_features is not None and exported_missingness is not None
                else frozen_canonical_missing)
            binding_case["missingnessFlags"] = copy.deepcopy(
                exported_flags if isinstance(exported_flags, dict)
                else frozen_flags)
            binding_case["featureColumns"] = list(mf.FEATURE_COLUMNS)
            binding_case["featureColumnsSha256"] = mf.feature_columns_sha256()
            binding_case["featureVectorLength"] = len(mf.FEATURE_COLUMNS)
            # Feature/source completeness is recomputed against the frozen
            # manifest origin-universe contract; exported universe claims are
            # validated independently below so tampering is reported as a
            # universe failure rather than masked as a digest mismatch.
            binding_case["caseUniverse"] = copy.deepcopy(
                manifest_case.get("caseUniverse"))
            if binding_case.get("scoringVersion") in (None, ""):
                binding_case["scoringVersion"] = row.get("scoringVersion")
            coverage_obj = binding_case.get("coverage")
            if not isinstance(coverage_obj, dict):
                binding_case["coverage"] = {
                    "caseUniverse": copy.deepcopy(
                        manifest_case.get("caseUniverse")),
                    "missingnessFlags": copy.deepcopy(binding_case[
                        "missingnessFlags"]),
                }
            else:
                coverage_copy = copy.deepcopy(coverage_obj)
                coverage_copy["caseUniverse"] = copy.deepcopy(
                    manifest_case.get("caseUniverse"))
                binding_case["coverage"] = coverage_copy
            try:
                provenance_validation = mf.validate_case_input_provenance(
                    provenance, origin=canonical["origin"],
                    require_authoritative=True, allow_diagnostic=False,
                    raise_on_leakage=True, raise_on_non_authoritative=False,
                    raise_on_inconsistency=False,
                    expected_identity={
                        "playerId": canonical["playerId"],
                        "gameId": canonical["gameId"],
                        "targetDate": canonical["targetDate"],
                    }, require_identity=True, required_sources=None,
                    case=binding_case, allow_legacy=False)
            except ValueError as error:
                code = ("case_input_leakage"
                        if "leakage" in str(error).casefold()
                        else "case_provenance_invalid")
                _fail(code,
                      f"{context} component {component_id} case {case_id}: "
                      f"{error}")
            if not provenance_validation.get("authoritativeEligible"):
                _fail("case_provenance_invalid",
                      f"{context} component {component_id} case {case_id}: "
                      "input provenance is not canonical authoritative: "
                      f"status={provenance_validation.get('status')} "
                      f"reasons={','.join(provenance_validation.get('rejectionReasons') or [])}")
            if str(provenance_validation.get("sourceCompletenessDigest") or "") \
                    != str(frozen_feature_row.get(
                        "sourceCompletenessDigest") or ""):
                _fail("case_manifest_provenance_mismatch",
                      f"{context} component {component_id} case {case_id}: "
                      "canonical source-completeness digest disagrees with "
                      "frozen caseManifest featureRow")
            if str(provenance_validation.get("featureRowDigest") or "") \
                    != str(manifest_case.get("featureRowDigest") or ""):
                _fail("case_feature_row_mismatch",
                      f"{context} component {component_id} case {case_id}: "
                      "recomputed feature-row digest disagrees with frozen "
                      "caseManifest")
            universe_validation = mf.validate_case_universe(
                {**binding_case, "caseUniverse": universe},
                origin=canonical["origin"],
                player_id=canonical["playerId"],
                game_id=canonical["gameId"],
                target_date=canonical["targetDate"],
                require_authoritative=True, allow_diagnostic=False)
            if not universe_validation.get("eligibleAuthoritative"):
                _fail("case_universe_ineligible",
                      f"{context} component {component_id} case {case_id}: "
                      "origin universe is not authoritative activation "
                      f"eligible: status={universe_validation.get('status')} "
                      f"reasons={','.join(universe_validation.get('reasons') or [])}")
            expected_observations = mf.canonical_source_observations(provenance)
            if _canonical_json(observations) != _canonical_json(
                    expected_observations):
                _fail("case_manifest_source_observation_mismatch",
                      f"{context} component {component_id} case {case_id}: "
                      "exported sourceObservations disagree with canonical "
                      "inputProvenance")
            provenance_projection = _canonical_provenance_projection(
                provenance_validation["canonical"])
            component_bindings.append({
                "componentId": component_id,
                "provenanceProjection": provenance_projection,
                "provenanceDigest": provenance_validation["canonical"].get(
                    "revisionDigest"),
                "universe": universe,
                "originUniverse": origin_universe,
                "universeStatus": universe_validation.get("status"),
                "universeReasons": list(
                    universe_validation.get("rejectionReasons") or []),
                "sourceObservations": expected_observations,
                "sourceObservationDigest": _sha256_json(
                    expected_observations),
                "featureRow": frozen_feature_row,
                "featureRowDigest": manifest_case.get("featureRowDigest"),
                "features": frozen_canonical_features,
                "missingness": frozen_canonical_missing,
                "missingnessFlags": copy.deepcopy(frozen_flags),
                "sourceCompletenessDigest": provenance_validation.get(
                    "sourceCompletenessDigest"),
                "rawOutcome": canonical["rawOutcomes"][0][1],
            })
        if not component_bindings:
            _fail("missing_case_input_provenance",
                  f"{context}: case {case_id} has no component binding")
        anchor = component_bindings[0]
        for other in component_bindings[1:]:
            if other["provenanceProjection"] != anchor["provenanceProjection"]:
                _fail("case_provenance_mismatch",
                      f"{context}: case {case_id} inputProvenance differs "
                      "across components")
            if _canonical_json(other["universe"]) != _canonical_json(
                    anchor["universe"]):
                _fail("case_manifest_universe_mismatch",
                      f"{context}: case {case_id} caseUniverse differs across "
                      "components")
            if _canonical_json(other["originUniverse"]) != _canonical_json(
                    anchor["originUniverse"]):
                _fail("case_manifest_universe_mismatch",
                      f"{context}: case {case_id} originUniverse differs "
                      "across components")
            if other["sourceObservations"] != anchor["sourceObservations"]:
                _fail("case_manifest_source_observation_mismatch",
                      f"{context}: case {case_id} sourceObservations differ "
                      "across components")
            if other.get("featureRowDigest") != anchor.get("featureRowDigest"):
                _fail("case_feature_row_mismatch",
                      f"{context}: case {case_id} frozen feature row digest "
                      "differs across components")
            if other.get("sourceCompletenessDigest") \
                    != anchor.get("sourceCompletenessDigest"):
                _fail("case_manifest_provenance_mismatch",
                      f"{context}: case {case_id} source-completeness digest "
                      "differs across components")
        # Compare exported case fields against the frozen case manifest.
        for field, package_value, manifest_value, code in (
                ("origin", canonical["origin"], manifest_case["origin"],
                 "case_manifest_identity_mismatch"),
                ("targetDate", canonical["targetDate"],
                 manifest_case["targetDate"], "case_manifest_identity_mismatch"),
                ("gameId", canonical["gameId"],
                 manifest_case["identity"]["gameId"],
                 "case_manifest_identity_mismatch"),
                ("playerId", canonical["playerId"],
                 manifest_case["identity"]["playerId"],
                 "case_manifest_identity_mismatch"),
                ("outcomeId", identity["outcomeId"],
                 manifest_case["outcomeId"],
                 "case_manifest_identity_mismatch"),
                ("split", canonical["split"], manifest_case["split"],
                 "case_manifest_split_mismatch"),
                ("caseWeight", float(canonical["caseWeight"]),
                 float(manifest_case["caseWeight"]),
                 "case_manifest_weight_mismatch")):
            if package_value != manifest_value:
                _fail(code,
                      f"{context}: case {case_id} exported {field} "
                      f"{package_value!r} disagrees with frozen caseManifest "
                      f"{manifest_value!r}")
        if canonical.get("foldNumber") != manifest_case["fold"]:
            _fail("case_manifest_fold_mismatch",
                  f"{context}: case {case_id} exported fold "
                  f"{canonical.get('foldNumber')!r} disagrees with frozen "
                  f"caseManifest fold {manifest_case['fold']!r}")
        if manifest_case.get("foldInfo") is not None \
                and canonical.get("fold") is not None \
                and not _same_fold_spec(canonical.get("fold"),
                                        manifest_case["foldInfo"]):
            _fail("case_manifest_fold_mismatch",
                  f"{context}: case {case_id} exported foldInfo disagrees "
                  "with frozen caseManifest")
        record = canonical["anchorRecord"]
        case_obj = canonical["anchorCaseObj"]
        anchor_split_obj, _ = _case_binding_value(
            record, case_obj, ("evaluationSplit", "split"))
        if anchor_split_obj not in (None, "") \
                and str(anchor_split_obj) != str(manifest_case["split"]):
            _fail("case_manifest_split_mismatch",
                  f"{context}: case {case_id} exported split "
                  f"{anchor_split_obj!r} disagrees with frozen caseManifest "
                  f"{manifest_case['split']!r}")
        exported_corrected_split, _ = _case_binding_value(
            record, case_obj, ("correctedSplit",))
        if exported_corrected_split not in (None, "") \
                and str(exported_corrected_split) \
                != str(manifest_case["correctedSplit"]):
            _fail("case_manifest_split_mismatch",
                  f"{context}: case {case_id} exported correctedSplit "
                  f"{exported_corrected_split!r} disagrees with frozen "
                  f"caseManifest {manifest_case['correctedSplit']!r}")
        for field in ("team", "opponent"):
            exported_value, _ = _case_binding_value(record, case_obj, (field,))
            if exported_value not in (None, "") \
                    and row.get(field) not in (None, "") \
                    and str(exported_value) != str(row.get(field)):
                _fail("case_manifest_identity_mismatch",
                      f"{context}: case {case_id} exported {field} "
                      f"{exported_value!r} disagrees with frozen caseManifest "
                      f"{row.get(field)!r}")
        if anchor["provenanceProjection"] != manifest_case["provenanceProjection"]:
            _fail("case_manifest_provenance_mismatch",
                  f"{context}: case {case_id} exported inputProvenance "
                  "disagrees with frozen caseManifest")
        if _canonical_json(anchor["universe"]) != _canonical_json(
                manifest_case["caseUniverse"]):
            _fail("case_manifest_universe_mismatch",
                  f"{context}: case {case_id} exported caseUniverse disagrees "
                  "with frozen caseManifest")
        manifest_origin_universe = manifest_case.get("originUniverse")
        if anchor.get("originUniverse") is not None:
            if not isinstance(anchor.get("originUniverse"), dict) \
                    or not isinstance(manifest_origin_universe, dict) \
                    or _canonical_json(anchor["originUniverse"]) \
                    != _canonical_json(manifest_origin_universe):
                _fail("case_manifest_universe_mismatch",
                      f"{context}: case {case_id} exported originUniverse "
                      "disagrees with frozen caseManifest")
        if _canonical_json(anchor["sourceObservations"]) \
                != _canonical_json(manifest_case["sourceObservations"]):
            _fail("case_manifest_source_observation_mismatch",
                  f"{context}: case {case_id} exported sourceObservations "
                  "disagree with frozen caseManifest")
        if str(anchor.get("featureRowDigest") or "") \
                != str(manifest_case.get("featureRowDigest") or "") \
                or str(manifest_case.get("featureRowStatus") or "") \
                != "complete":
            _fail("case_feature_row_mismatch",
                  f"{context}: case {case_id} feature-row digest disagrees "
                  "with frozen caseManifest")
        # Validate exported outcome revision/status against manifest and
        # require agreement across components.
        manifest_outcome = manifest_case["outcome"]
        normalized_outcome = canonical["outcome"]
        raw_outcomes = canonical["rawOutcomes"]
        raw_fields = (
            "revisionId", "revisionSource", "revisionKnownFrom",
            "revisionAvailableAt", "revisionContractVersion",
            "outcomeRevisionVersion", "status", "playedVerified",
            "authoritative", "diagnosticOnly", "resultState",
            "scoringStatus", "gradeAvailability", "targetDate", "gameId",
            "playerId", "outcomeId",
        )
        for component_id, raw_outcome in raw_outcomes:
            if not isinstance(raw_outcome, dict):
                _fail("case_manifest_outcome_mismatch",
                      f"{context}: case {case_id} component {component_id}: "
                      "outcome must be a mapping")
            if not str(raw_outcome.get("revisionId") or "").strip():
                _fail("case_manifest_outcome_mismatch",
                      f"{context}: case {case_id} component {component_id}: "
                      "exported outcome requires revisionId")
            if not str(raw_outcome.get("status") or "").strip():
                _fail("case_manifest_outcome_mismatch",
                      f"{context}: case {case_id} component {component_id}: "
                      "exported outcome requires status")
            if "playedVerified" not in raw_outcome \
                    or not isinstance(raw_outcome.get("playedVerified"), bool):
                _fail("case_manifest_outcome_mismatch",
                      f"{context}: case {case_id} component {component_id}: "
                      "exported outcome requires boolean playedVerified")
            for field in raw_fields:
                if field not in manifest_outcome:
                    continue
                expected_value = manifest_outcome.get(field)
                if expected_value in (None, "") and field not in (
                        "revisionKnownFrom", "revisionAvailableAt"):
                    continue
                if field in raw_outcome:
                    package_value = raw_outcome.get(field)
                else:
                    fallback_map = {
                        "playedVerified": normalized_outcome.get("played"),
                        "status": normalized_outcome.get("sourceStatus"),
                        "resultState": normalized_outcome.get("resultState"),
                        "scoringStatus": normalized_outcome.get("scoringStatus"),
                        "gradeAvailability": normalized_outcome.get(
                            "gradeAvailability"),
                        "outcomeId": identity["outcomeId"],
                        "targetDate": canonical["targetDate"],
                        "gameId": canonical["gameId"],
                        "playerId": canonical["playerId"],
                    }
                    if field not in fallback_map:
                        continue
                    package_value = fallback_map[field]
                if field in ("revisionKnownFrom", "revisionAvailableAt"):
                    if expected_value in (None, "") \
                            and package_value in (None, ""):
                        continue
                    try:
                        expected_ts = (replay.canonical_timestamp(expected_value)
                                       if expected_value not in (None, "")
                                       else None)
                        package_ts = (replay.canonical_timestamp(package_value)
                                      if package_value not in (None, "")
                                      else None)
                    except Exception:
                        expected_ts, package_ts = expected_value, package_value
                    if expected_ts != package_ts:
                        _fail("case_manifest_outcome_mismatch",
                              f"{context}: case {case_id} component "
                              f"{component_id} outcome {field} "
                              f"{package_value!r} disagrees with frozen "
                              f"caseManifest {expected_value!r}")
                elif bool(package_value) != bool(expected_value) \
                        if field in ("playedVerified", "authoritative",
                                     "diagnosticOnly") else \
                        str(package_value) != str(expected_value):
                    _fail("case_manifest_outcome_mismatch",
                          f"{context}: case {case_id} component "
                          f"{component_id} outcome {field} {package_value!r} "
                          f"disagrees with frozen caseManifest "
                          f"{expected_value!r}")
        bindings[case_id] = {
            "provenance": provenance_validation["canonical"],
            "provenanceDigest": anchor["provenanceDigest"],
            "universe": anchor["universe"],
            "universeStatus": anchor["universeStatus"],
            "sourceObservations": anchor["sourceObservations"],
            "sourceObservationDigest": anchor["sourceObservationDigest"],
            "featureRow": copy.deepcopy(anchor.get("featureRow")),
            "featureRowDigest": anchor.get("featureRowDigest"),
            "features": copy.deepcopy(anchor.get("features")),
            "missingness": copy.deepcopy(anchor.get("missingness")),
            "missingnessFlags": copy.deepcopy(
                anchor.get("missingnessFlags")),
            "sourceCompletenessDigest": anchor.get(
                "sourceCompletenessDigest"),
            "caseManifestRow": row,
            "caseManifestCaseSha256": row.get("caseSha256"),
            "outcomeRevisionId": manifest_outcome.get("revisionId"),
            "outcomeStatus": manifest_outcome.get("status"),
            "outcomeRevisionKnownFrom": manifest_outcome.get(
                "revisionKnownFrom"),
        }
    return bindings


# ---------------------------------------------------------------------------
# Main package validator

def package_synthetic_markers(package):
    """Return canonical explicit synthetic/fixture/diagnostic markers."""
    from . import ml_evidence_kind as mek
    if not isinstance(package, (dict, list)):
        return []
    return mek.collect_evidence_markers(package, root_label="package")


def _ledger_case_map_for_validation(*, canonical_cases, normalized_entries,
                                   component_ids, bundles,
                                   real_case_bindings=None):
    result = {}
    for case_id, canonical in canonical_cases.items():
        info = canonical.get("outcome") or {}
        binding = (real_case_bindings or {}).get(case_id)
        components = {}
        for cid in component_ids:
            entry = normalized_entries.get(cid, {}).get(case_id) or {}
            parsed_entry = (canonical.get("entries") or {}).get(cid) or {}
            bundle_meta = bundles.get(cid) or {}
            components[cid] = {
                "componentVersion": str(bundle_meta.get("componentVersion")),
                "componentRole": bundle_meta.get("componentRole"),
                "outputKind": entry.get("outputKind"),
                "bundleVersion": bundle_meta.get("bundleVersion"),
                "sourceVersions": copy.deepcopy(
                    bundle_meta.get("sourceVersions") or {}),
                "predictiveArtifactSha256": (
                    parsed_entry.get("predictiveArtifactSha256")
                    or bundle_meta.get("predictiveArtifactSha256")
                    or bundle_meta.get("artifactSha256")),
                "fitManifestHashes": list(
                    entry.get("fitManifestHashes") or []),
                "fitManifestSummaries": copy.deepcopy(
                    entry.get("fitManifestSummaries") or []),
                "fitInputs": copy.deepcopy(entry.get("fitInputs") or []),
                "fitMaxInputAvailability": entry.get(
                    "fitMaxInputAvailability"),
                "fitMaxInputAvailabilitySource": entry.get(
                    "fitMaxInputAvailabilitySource"),
                "fitMaxInputAvailabilityEvidenceQuality": entry.get(
                    "fitMaxInputAvailabilityEvidenceQuality"),
                "fitManifestAuthoritative": bool(
                    entry.get("fitManifestAuthoritative")),
                "trainingCutoff": entry.get("fitInformationCutoff"),
            }
        result[case_id] = {
            "caseId": case_id,
            "outcomeId": canonical["identity"]["outcomeId"],
            "origin": canonical["origin"],
            "targetDate": canonical["targetDate"],
            "gameId": canonical["gameId"],
            "playerId": canonical["playerId"],
            "fold": canonical["foldNumber"],
            "split": canonical["split"],
            "weekBlock": canonical["weekBlock"],
            "caseWeight": canonical["caseWeight"],
            "inputProvenance": copy.deepcopy(
                binding["provenance"] if binding else
                canonical.get("inputProvenance")),
            "caseUniverse": copy.deepcopy(
                binding["universe"] if binding else
                canonical.get("caseUniverse")),
            "components": components,
            "outcomeEvidence": {
                "resultState": info.get("resultState"),
                "scoringStatus": info.get("scoringStatus"),
                "gradeAvailability": info.get("gradeAvailability"),
                "authoritative": info.get("authoritative"),
                "evidenceFingerprint": info.get("evidenceFingerprint"),
                "revisionId": info.get("revisionId"),
                "revisionSource": info.get("revisionSource"),
                "observedAvailableAt": info.get("observedAvailableAt"),
                "observations": copy.deepcopy(
                    info.get("observations") or []),
                "dateOnly": bool(info.get("observationDateOnly")),
                "evidenceQuality": info.get("evidenceQuality"),
                "declaredAuthoritative": info.get("declaredAuthoritative"),
                "diagnosticOnly": bool(info.get("revisionDiagnosticOnly")),
                "revisionAuthoritative": bool(
                    info.get("revisionAuthoritative")),
                "revisionProvenance": copy.deepcopy(
                    info.get("revisionProvenance")),
            },
        }
    return result


def validate_ensemble_package(
    package, *,
    ensemble_kind=None,
    scoring_weights=None,
    scoring_version=None,
    league_id=None,
    baseline_component_id=None,
    fallback_policy=None,
    earlier_fold_numbers=None,
    evidence_kind=None,
    min_draw_count=None,
    require_fit_manifests=True,
    require_outcome_weight_sum_one=True,
    require_common_fit_cases=True,
    require_authoritative=None,
    require_weight_fit_evidence=True,
    require_calibration_fit_evidence=True,
    strict_weekly=True,
    validation_mode="production",
    source_verifier=None,
    residual_rows_resolver=None,
    residual_source_base_dir=None,
    context="ensemble package",
):
    """Strictly validate an ensemble input package and return evidence.

    Raises :class:`EnsembleEvidenceError` (a ``ValueError`` with ``.code``)
    for the first contract violation.  The returned mapping contains both a
    compact evidence summary/manifest identity and a ``cohort`` compatible with
    the existing ``ml_ensemble`` fit/evaluate helpers (raw draws are in-memory
    only and never included in the durable manifest hash).
    """
    if not isinstance(package, dict):
        _fail("invalid_package", f"{context} must be a mapping")
    package_version = package.get("packageVersion")
    if package_version not in (None, "") and str(package_version) \
            not in SUPPORTED_PACKAGE_VERSIONS:
        _fail("package_version_unsupported",
              f"{context}: unsupported packageVersion {package_version!r}")
    if package.get("activationStatus") not in (None, "") \
            and str(package["activationStatus"]) != "experimental_not_activated":
        _fail("activation_not_allowed",
              f"{context}: package claims activationStatus "
              f"{package['activationStatus']!r}; candidates must remain inactive")
    if package.get("activationAllowed") is True:
        _fail("activation_not_allowed",
              f"{context}: package claims activationAllowed=True")
    if package.get("syntheticOnly") is False and str(
            package.get("evidenceKind") or "").casefold() == "synthetic_fixture":
        _fail("synthetic_real_evidence_conflict",
              f"{context}: synthetic fixture package cannot claim non-synthetic")
    # Comparator/provider authority claims must fail closed for stubs and
    # delegated/fallback references.
    for key in ("comparator", "baselineReference", "baselineProvider",
                "releasedProvider", "provider"):
        provider = package.get(key)
        if not isinstance(provider, dict):
            continue
        provider_kind = str(provider.get("providerKind") or "").casefold()
        if provider_kind == "fixture_stub" and (
                provider.get("productionEquivalent") is True
                or provider.get("authoritative") is True
                or provider.get("isProductionComparator") is True
                or provider.get("isProductionEquivalentComparator") is True):
            _fail("fallback_authority",
                  f"{context}: fixture stub comparator/provider {key} cannot "
                  "claim production/authoritative authority")
        if provider.get("delegatedToReleased") is True and (
                provider.get("authoritative") is True
                or provider.get("independentEvidence") is True):
            _fail("fallback_authority",
                  f"{context}: delegated provider {key} cannot claim "
                  "independent/authoritative evidence")
    kind = ensemble_kind or package.get("ensembleKind") or "score_only"
    if kind not in me.ENSEMBLE_KINDS:
        _fail("incompatible_representation",
              f"{context}: unsupported ensembleKind {kind!r}")
    from . import ml_evidence_kind as mek
    evidence = evidence_kind or package.get("evidenceKind") or "unspecified"
    evidence_is_real = _is_real_evidence(evidence)
    structural_mode = (
        validation_mode == mek.CONTRACT_FIXTURE_VALIDATION_MODE)
    if validation_mode not in mek.VALIDATION_MODES:
        _fail("invalid_package",
              f"{context}: unsupported validation_mode {validation_mode!r}")
    initial_disposition = mek.inspect_evidence(
        package, requested_evidence_kind=evidence, context=context,
        validation_mode=validation_mode, source_verifier=source_verifier)
    if initial_disposition["realModeRequested"] and not structural_mode:
        conflict_reason = mek.real_mode_conflict_reason(initial_disposition)
        if conflict_reason is not None:
            _fail("synthetic_real_evidence_conflict",
                  f"{context}: {conflict_reason}")
        # Explicitly marked synthetic/diagnostic inputs can never enter real
        # mode, regardless of the requested evidence_kind.
        synthetic_markers = list(initial_disposition["markers"])
        if synthetic_markers:
            _fail("synthetic_real_evidence_conflict",
                  f"{context}: real evidence cannot claim a synthetic/fixture "
                  f"or diagnostic input ({', '.join(synthetic_markers[:6])})")
    if require_authoritative is None:
        require_authoritative = bool(evidence_is_real and not structural_mode)
    elif structural_mode:
        # Structural validation intentionally enforces schema strictness only;
        # authoritative outputs remain false regardless of this flag.
        require_authoritative = bool(require_authoritative)
    if min_draw_count in (None, ""):
        min_draw_count = (int(me.PREDECLARED_GATE[
            "realEvidenceMinDrawsPerComponent"]) if evidence_is_real else 1)
    min_draw_count = int(min_draw_count)
    if min_draw_count < 1:
        _fail("invalid_package", f"{context}: min_draw_count must be positive")
    # Scoring configuration resolution.
    pkg_weights = scoring_weights if scoring_weights is not None else package.get("scoringWeights")
    if pkg_weights is None and package.get("scoring") is not None:
        scoring_name = str(package["scoring"]).casefold()
        if scoring_name == "primary":
            pkg_weights = dict(mr.PRIMARY_WEIGHTS)
        elif scoring_name == "alternate":
            pkg_weights = dict(mr.ALTERNATE_WEIGHTS)
        else:
            _fail("incompatible_scoring",
                  f"{context}: unknown scoring selection {package['scoring']!r}")
    pkg_version = scoring_version if scoring_version is not None else package.get("scoringVersion")
    pkg_league = league_id if league_id is not None else package.get("leagueId")
    try:
        config = me.resolve_scoring_config(
            scoring_version=pkg_version, scoring_weights=pkg_weights,
            league_id=pkg_league)
    except ValueError as error:
        _fail("incompatible_scoring", f"{context}: {error}")
    target_version = str(config["scoringVersion"])
    target_weights = {str(k): float(v) for k, v in config["scoringWeights"].items()}
    target_league = str(config["leagueId"])
    if package.get("scoringVersion") not in (None, "") \
            and str(package["scoringVersion"]) != target_version:
        _fail("mixed_scoring_versions",
              f"{context}: package scoringVersion {package['scoringVersion']!r} "
              f"disagrees with resolved {target_version!r}")
    if package.get("scoringWeights") is not None:
        try:
            resolved_pkg_weights = {
                str(k): float(v) for k, v in dict(package["scoringWeights"]).items()}
        except (TypeError, ValueError):
            _fail("incompatible_scoring", f"{context}: package scoringWeights invalid")
        if resolved_pkg_weights != target_weights:
            _fail("incompatible_scoring",
                  f"{context}: package scoringWeights disagree with target weights")
    if package.get("leagueId") not in (None, "") \
            and str(package["leagueId"]) != target_league:
        _fail("canonical_identity_mismatch",
              f"{context}: package leagueId disagrees with resolved league")
    target_feature_version = package.get("featureVersion") or mf.FEATURE_VERSION
    if str(target_feature_version) != str(mf.FEATURE_VERSION):
        _fail("incompatible_representation",
              f"{context}: featureVersion {target_feature_version!r} does not "
              f"match {mf.FEATURE_VERSION!r}")
    target_origin_version = package.get("originVersion") or replay.ORIGIN_VERSION
    if str(target_origin_version) != str(replay.ORIGIN_VERSION):
        _fail("incompatible_representation",
              f"{context}: originVersion {target_origin_version!r} does not "
              f"match {replay.ORIGIN_VERSION!r}")
    policy = fallback_policy or package.get("fallbackPolicy") \
        or me.PREDECLARED_GATE["fallbackPolicy"]["default"]
    if policy not in me.FALLBACK_POLICIES:
        _fail("invalid_package", f"{context}: unknown fallbackPolicy {policy!r}")
    earlier_folds = earlier_fold_numbers if earlier_fold_numbers is not None \
        else package.get("earlierFoldNumbers", list(DEFAULT_EARLIER_FIT_FOLDS))
    try:
        earlier_folds = [int(item) for item in earlier_folds]
    except (TypeError, ValueError):
        _fail("invalid_package", f"{context}: earlierFoldNumbers must be integers")
    if not earlier_folds:
        _fail("missing_earlier_fold_coverage",
              f"{context}: earlierFoldNumbers cannot be empty")
    if len(set(earlier_folds)) != len(earlier_folds):
        _fail("invalid_package", f"{context}: duplicate earlierFoldNumbers")
    if any(fold in (5, 6) or fold > 4 or fold < 1 for fold in earlier_folds):
        _fail("folds_5_6_fit_leakage",
              f"{context}: fit/earlier folds must come from genuine earlier "
              f"folds 1-4, not folds 5/6 or substituted folds {earlier_folds}")
    missing_declared_folds = [fold for fold in earlier_folds
                              if fold not in DEFAULT_EARLIER_FIT_FOLDS]
    if missing_declared_folds:
        _fail("missing_earlier_fold_coverage",
              f"{context}: earlier fit folds must cover 1-4; got {earlier_folds}")
    # Real packages require the corrected dataset/split manifest and the
    # canonical case membership/provenance manifest before any component,
    # prediction, fit or evaluation processing.
    real_binding = None
    if evidence_is_real or structural_mode:
        split_manifest_raw = package.get("splitManifest")
        if not isinstance(split_manifest_raw, dict):
            _fail("missing_corrected_dataset_manifest",
                  f"{context}: real package requires corrected dataset/split "
                  "manifest (splitManifest)")
        case_manifest_raw = package.get("caseManifest")
        if case_manifest_raw is None:
            case_manifest_raw = package.get("canonicalCaseManifest")
        if case_manifest_raw is None:
            case_manifest_raw = package.get("correctedCaseManifest")
        if not isinstance(case_manifest_raw, dict):
            _fail("missing_case_manifest",
                  f"{context}: real package requires canonical case manifest "
                  "(caseManifest), not counts or self-asserted case IDs")
        split_info = _validate_real_split_manifest(
            split_manifest_raw, context=f"{context} real correction binding",
            target_version=target_version, target_league=target_league,
            target_weights=target_weights)
        case_info = _validate_real_case_manifest(
            case_manifest_raw, context=f"{context} real correction binding",
            target_version=target_version, target_league=target_league,
            target_weights=target_weights,
            split_manifest_info=split_info)
        real_binding = {
            "splitManifest": split_manifest_raw,
            "splitInfo": split_info,
            "caseManifest": case_manifest_raw,
            "caseInfo": case_info,
        }
    # Components collection.
    raw_components = package.get("components")
    if raw_components is None:
        raw_components = package.get("bundles")
    if not raw_components:
        _fail("invalid_package", f"{context}: package requires components/bundles")
    component_items = []
    if isinstance(raw_components, dict):
        for key, item in raw_components.items():
            if not isinstance(item, dict):
                _fail("invalid_package", f"{context}: component {key!r} must be mapping")
            component_items.append((key, item))
    elif isinstance(raw_components, list):
        for index, item in enumerate(raw_components):
            if not isinstance(item, dict):
                _fail("invalid_package", f"{context}: component #{index} must be mapping")
            component_items.append((None, item))
    else:
        _fail("invalid_package", f"{context}: components must be list or mapping")
    bundles = {}
    bundle_order = []
    for key, bundle in component_items:
        component_id = str(bundle.get("componentId") or "").strip()
        if not component_id:
            _fail("case_join_mismatch", f"{context}: component requires componentId")
        if key is not None and str(key) != component_id:
            _fail("case_join_mismatch",
                  f"{context}: component mapping key {key!r} disagrees with "
                  f"componentId {component_id!r}")
        if component_id in bundles:
            _fail("duplicate_component",
                  f"{context}: duplicate componentId {component_id!r}")
        if not str(bundle.get("componentVersion") or "").strip():
            _fail("missing_component_head",
                  f"{context}: component {component_id!r} requires componentVersion")
        bundle_version = bundle.get("bundleVersion")
        if bundle_version in (None, ""):
            _fail("stale_artifact",
                  f"{context}: component {component_id!r} requires bundleVersion")
        _legacy_or_stale_version(bundle_version, me.BUNDLE_VERSION,
                                 f"component {component_id} bundleVersion",
                                 legacy_values=("part2-task8-component-bundle-1",)
                                 if str(me.BUNDLE_VERSION) != "part2-task8-component-bundle-1"
                                 else ())
        _check_artifact_version_fields(bundle, f"component {component_id}")
        if bundle.get("replayVersion") not in (None, "") \
                and hasattr(mr, "REPLAY_VERSION") \
                and str(bundle["replayVersion"]) != str(mr.REPLAY_VERSION):
            _legacy_or_stale_version(bundle["replayVersion"], mr.REPLAY_VERSION,
                                     f"component {component_id} replayVersion")
        if bundle.get("outputContractVersion") not in (None, "") \
                and hasattr(mr, "OUTPUT_CONTRACT_VERSION") \
                and str(bundle["outputContractVersion"]) != str(mr.OUTPUT_CONTRACT_VERSION):
            _legacy_or_stale_version(bundle["outputContractVersion"],
                                     mr.OUTPUT_CONTRACT_VERSION,
                                     f"component {component_id} outputContractVersion")
        if bundle.get("featureVersion") not in (None, "") \
                and str(bundle["featureVersion"]) != str(mf.FEATURE_VERSION):
            _fail("incompatible_representation",
                  f"{context}: component {component_id} featureVersion "
                  f"{bundle['featureVersion']!r} disagrees with "
                  f"{mf.FEATURE_VERSION!r}")
        bundle_origin_version = bundle.get("originVersion")
        if bundle_origin_version not in (None, "") \
                and str(bundle_origin_version) != str(replay.ORIGIN_VERSION):
            _fail("incompatible_representation",
                  f"{context}: component {component_id} originVersion "
                  f"{bundle_origin_version!r} disagrees with "
                  f"{replay.ORIGIN_VERSION!r}")
        bundle_league = bundle.get("leagueId")
        if bundle_league in (None, "") and isinstance(bundle.get("league"), dict):
            bundle_league = bundle["league"].get("leagueId")
        if bundle_league not in (None, "") and str(bundle_league) != target_league:
            _fail("canonical_identity_mismatch",
                  f"{context}: component {component_id} leagueId "
                  f"{bundle_league!r} disagrees with package {target_league!r}")
        bundle_scoring = bundle.get("scoringVersion")
        if bundle_scoring not in (None, "") \
                and str(bundle_scoring) != target_version:
            _fail("mixed_scoring_versions",
                  f"{context}: component {component_id} scoringVersion "
                  f"{bundle_scoring!r} disagrees with package {target_version!r}")
        if bundle.get("scoringWeights") is not None:
            try:
                comp_weights = {
                    str(k): float(v) for k, v in dict(bundle["scoringWeights"]).items()}
            except (TypeError, ValueError):
                _fail("incompatible_scoring",
                      f"{context}: component {component_id} scoringWeights invalid")
            if comp_weights != target_weights:
                _fail("incompatible_scoring",
                      f"{context}: component {component_id} scoringWeights "
                      "disagree with target")
        if bundle.get("outOfFold") is not True:
            _fail("out_of_fold_required",
                  f"{context}: component {component_id} requires outOfFold=true")
        records = bundle.get("cases")
        if records is None:
            records = bundle.get("predictions")
        if not isinstance(records, list) or not records:
            _fail("invalid_package",
                  f"{context}: component {component_id} requires nonempty cases")
        bundles[component_id] = bundle
        bundle_order.append(component_id)
    declared_components = package.get("componentIds")
    if declared_components is not None:
        if not isinstance(declared_components, (list, tuple)):
            _fail("invalid_package", f"{context}: componentIds must be a list")
        declared = [str(item) for item in declared_components]
        if len(set(declared)) != len(declared):
            _fail("duplicate_component",
                  f"{context}: duplicate componentIds declaration")
        missing_components = [cid for cid in declared if cid not in bundles]
        if missing_components:
            _fail("missing_component_head",
                  f"{context}: declared component head(s) missing bundle(s): "
                  f"{missing_components}")
        extra_components = [cid for cid in bundles if cid not in declared]
        if extra_components:
            _fail("case_join_mismatch",
                  f"{context}: undeclared component bundles: {extra_components}")
        component_ids = declared
    else:
        component_ids = list(bundle_order)
    if not component_ids:
        _fail("invalid_package", f"{context}: at least one component is required")
    baseline_id = str(baseline_component_id or package.get("baselineComponentId")
                      or me.DEFAULT_BASELINE_COMPONENT)
    if baseline_id not in bundles:
        _fail("missing_baseline",
              f"{context}: baseline component {baseline_id!r} is missing")
    # Optional declared head artifacts must reference valid component bundles.
    heads = package.get("heads")
    if heads is not None:
        entries = []
        if isinstance(heads, dict):
            entries = [{"headId": key, **(value if isinstance(value, dict)
                                            else {"componentId": value})}
                       for key, value in heads.items()]
        elif isinstance(heads, list):
            for index, item in enumerate(heads):
                if isinstance(item, str):
                    entries.append({"headId": item, "componentId": item})
                elif isinstance(item, dict):
                    entries.append(item)
                else:
                    _fail("invalid_package", f"{context}: invalid heads entry #{index}")
        else:
            _fail("invalid_package", f"{context}: heads must be a list or mapping")
        for entry in entries:
            head_id = entry.get("headId") or entry.get("name") or entry.get("componentId")
            if not head_id:
                _fail("missing_head", f"{context}: head declaration missing headId")
            component_ref = entry.get("componentId") or entry.get("component")
            if component_ref in (None, ""):
                _fail("missing_head",
                      f"{context}: head {head_id!r} missing component binding")
            if str(component_ref) not in bundles:
                _fail("missing_head",
                      f"{context}: head {head_id!r} component {component_ref!r} "
                      "is missing")
            if entry.get("fitManifest") is not None and not isinstance(
                    entry.get("fitManifest"), dict):
                _fail("missing_head",
                      f"{context}: head {head_id!r} fitManifest must be a mapping")

    # ------------------------------------------------------------------
    # First pass: parse component cases, canonical identities and folds.
    parsed_components = {}
    for component_id in component_ids:
        bundle = bundles[component_id]
        records = bundle.get("cases")
        if records is None:
            records = bundle.get("predictions")
        component_entries = {}
        component_order = []
        case_obj_map = {}
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                _fail("invalid_package",
                      f"{context}: component {component_id} case #{index} must "
                      "be a mapping")
            case_obj = record.get("case") if isinstance(record.get("case"), dict) else {}
            if record.get("componentId") not in (None, "") \
                    and str(record["componentId"]) != component_id:
                _fail("case_join_mismatch",
                      f"{context}: component {component_id} record componentId "
                      f"{record['componentId']!r} disagrees")
            if record.get("componentVersion") not in (None, "") \
                    and str(record["componentVersion"]) != str(
                        bundle.get("componentVersion")):
                _fail("stale_artifact",
                      f"{context}: component {component_id} record "
                      "componentVersion disagrees with bundle")
            parsed = _parse_case_identity(
                record, case_obj, bundle, component_id, index)
            case_id = parsed["identity"]["caseId"]
            if case_id in component_entries:
                _fail("duplicate_case",
                      f"{context}: duplicate caseId {case_id!r} in component "
                      f"{component_id!r}")
            parsed.update({
                "componentId": component_id, "record": record,
                "caseObj": case_obj, "index": index,
            })
            component_entries[case_id] = parsed
            component_order.append(case_id)
            case_obj_map[case_id] = case_obj
        parsed_components[component_id] = {
            "entries": component_entries, "order": component_order,
            "caseObj": case_obj_map,
        }
    # ------------------------------------------------------------------
    # Canonical join across components.
    canonical_cases = {}
    for component_id in component_ids:
        for case_id, parsed in parsed_components[component_id]["entries"].items():
            if case_id not in canonical_cases:
                canonical_cases[case_id] = {
                    "caseId": case_id,
                    "identity": dict(parsed["identity"]),
                    "caseWeight": parsed["caseWeight"],
                    "fold": parsed["fold"],
                    "foldNumber": parsed["foldNumber"],
                    "split": parsed["split"],
                    "weekBlock": parsed["weekBlock"],
                    "targetDate": parsed["targetDate"],
                    "origin": parsed["origin"],
                    "gameId": parsed["gameId"],
                    "playerId": parsed["playerId"],
                    "featureVersion": parsed["featureVersion"],
                    "originVersion": parsed["originVersion"],
                    "leagueId": parsed["leagueId"],
                    "scoringVersion": parsed["scoringVersion"],
                    "entries": {},
                    "rawOutcomes": [],
                    "anchorRecord": parsed["record"],
                    "anchorCaseObj": parsed["caseObj"],
                    "inputProvenance": parsed.get("inputProvenance"),
                    "caseUniverse": parsed.get("caseUniverse"),
                    "pointInTime": parsed.get("pointInTime"),
                }
            canonical = canonical_cases[case_id]
            for field in ("inputProvenance", "caseUniverse", "pointInTime"):
                value = parsed.get(field)
                if value is None:
                    continue
                existing = canonical.get(field)
                if existing is None:
                    canonical[field] = copy.deepcopy(value)
                elif field in ("inputProvenance", "caseUniverse") and existing != value:
                    if field == "caseUniverse":
                        eligible_existing = bool(
                            isinstance(existing, dict)
                            and existing.get("forecastOpportunity")
                            and existing.get("authoritativeActivationEligible"))
                        eligible_value = bool(
                            isinstance(value, dict)
                            and value.get("forecastOpportunity")
                            and value.get("authoritativeActivationEligible"))
                        if not (eligible_existing and eligible_value):
                            _fail("case_universe_ineligible",
                                  f"{context}: case {case_id} caseUniverse "
                                  "disagrees across components with ineligible "
                                  "origin-universe flags")
                    _fail("case_join_mismatch",
                          f"{context}: case {case_id} {field} disagrees across "
                          "components")
            for field in ("targetDate", "origin", "gameId", "playerId",
                          "foldNumber", "split", "weekBlock"):
                if field in ("foldNumber",) and parsed[field] is None:
                    continue
                if canonical[field] != parsed[field]:
                    if field in ("foldNumber", "weekBlock", "split"):
                        _fail("pseudo_fold_substitution",
                              f"{context}: case {case_id} {field} joins disagree "
                              f"({canonical[field]!r} vs {parsed[field]!r})")
                    _fail("case_join_mismatch",
                          f"{context}: case {case_id} {field} joins disagree "
                          f"({canonical[field]!r} vs {parsed[field]!r})")
            if abs(float(canonical["caseWeight"]) - float(parsed["caseWeight"])) > 1e-9:
                _fail("case_weight_mismatch",
                      f"{context}: case {case_id} caseWeight disagrees across "
                      f"components ({canonical['caseWeight']} vs {parsed['caseWeight']})")
            for field, expected in (
                    ("featureVersion", mf.FEATURE_VERSION),
                    ("originVersion", replay.ORIGIN_VERSION)):
                value = parsed[field]
                if value not in (None, "") and str(value) != str(expected):
                    _fail("incompatible_representation",
                          f"{context}: case {case_id} {field} {value!r} "
                          f"disagrees with {expected!r}")
            if parsed["leagueId"] not in (None, "") \
                    and str(parsed["leagueId"]) != target_league:
                _fail("canonical_identity_mismatch",
                      f"{context}: case {case_id} leagueId {parsed['leagueId']!r} "
                      f"disagrees with {target_league!r}")
            if parsed["scoringVersion"] not in (None, "") \
                    and str(parsed["scoringVersion"]) != target_version:
                _fail("mixed_scoring_versions",
                      f"{context}: case {case_id} scoringVersion "
                      f"{parsed['scoringVersion']!r} disagrees with "
                      f"{target_version!r}")
            if parsed["componentVersion"] not in (None, "") \
                    and str(parsed["componentVersion"]) != str(
                        bundles[component_id].get("componentVersion")):
                _fail("stale_artifact",
                      f"{context}: case {case_id} componentVersion disagrees")
            raw_outcome = _pick(parsed["record"], parsed["caseObj"],
                                "outcome", "outcomeRecord")
            if raw_outcome is None:
                raw_outcome = _pick(parsed["record"], parsed["caseObj"], "outcome_raw")
            if not isinstance(raw_outcome, dict):
                _fail("outcome_evidence_invalid",
                      f"{context}: case {case_id} component {component_id} "
                      "requires an outcome mapping")
            canonical["rawOutcomes"].append((component_id, raw_outcome))
            canonical["entries"][component_id] = parsed
    if not canonical_cases:
        _fail("invalid_package", f"{context}: package has no canonical cases")
    # Parse predictions for each component entry.
    prediction_raw_map = {}
    for component_id in component_ids:
        bundle = bundles[component_id]
        for case_id, parsed in parsed_components[component_id]["entries"].items():
            record = parsed["record"]
            case_obj = parsed["caseObj"]
            if "prediction" in record:
                raw_prediction = record.get("prediction")
            elif "prediction" in case_obj:
                raw_prediction = case_obj.get("prediction")
            else:
                raw_prediction = None
                status_value = str(_pick(record, case_obj, "status") or "").casefold()
                if status_value != "missing" and any(
                        key in record or key in case_obj for key in (
                            "outputKind", "scoreDraws", "boxScoreDraws",
                            "minutesDraws", "fallbackMetadata", "coverage",
                            "forecastBasis", "overrideApplied")):
                    raw_prediction = dict(record)
                    for key in ("outputKind", "status", "reason", "coverage",
                                "forecastBasis", "overrideApplied",
                                "fallbackMetadata", "predictionOutcome",
                                "scoreDraws", "boxScoreDraws", "minutesDraws",
                                "drawCount", "scoringVersion", "featureVersion",
                                "origin", "gameId", "playerId", "seed",
                                "trainingCutoff", "fitManifest", "artifactCutoffs",
                                "calibrationCutoff", "candidateId",
                                "candidateVersion", "delegatedToReleased"):
                        if key in case_obj and key not in raw_prediction:
                            raw_prediction[key] = case_obj[key]
            prediction_raw_map[(component_id, case_id)] = raw_prediction
    # ------------------------------------------------------------------
    # Outcome evidence per canonical case and duplicate-outcome agreement.
    outcome_evidence = {}
    for case_id, canonical in canonical_cases.items():
        identity = canonical["identity"]
        record = canonical["anchorRecord"]
        case_obj = canonical["anchorCaseObj"]
        first_component, first_raw = canonical["rawOutcomes"][0]
        outcome_info = _normalize_outcome_entry(
            first_raw, identity=identity, scoring_weights=target_weights,
            scoring_version=target_version, record=record,
            case_obj=case_obj,
            context=f"case {case_id} component {first_component} outcome")
        for component_id, raw_outcome in canonical["rawOutcomes"][1:]:
            other = _normalize_outcome_entry(
                raw_outcome, identity=identity, scoring_weights=target_weights,
                scoring_version=target_version, record=record,
                case_obj=case_obj,
                context=f"case {case_id} component {component_id} outcome")
            for field in ("officialOverride", "played", "dnp", "eligible",
                          "actual", "outcomeLine", "resultState", "scoringStatus",
                          "authoritative"):
                if other.get(field) != outcome_info.get(field):
                    _fail("outcome_mismatch",
                          f"{context}: case {case_id} outcome field {field} "
                          f"disagrees across components")
        canonical["outcome"] = outcome_info
        outcome_evidence[case_id] = outcome_info
    real_case_bindings = {}
    if real_binding is not None:
        real_case_bindings = _validate_real_package_case_bindings(
            canonical_cases=canonical_cases,
            parsed_components=parsed_components,
            component_ids=component_ids,
            context=f"{context} real correction binding",
            target_version=target_version, target_league=target_league,
            case_manifest_info=real_binding["caseInfo"],
            split_manifest_info=real_binding["splitInfo"])
        try:
            corrected_split_validation = mr.validate_corrected_split_manifest(
                real_binding["splitManifest"],
                cases=list(real_binding["caseManifest"].get("cases") or []),
                require_membership=True, require_exact_cases=True,
                context=f"{context} corrected split/predeclaration")
        except ValueError as error:
            message = str(error)
            code = ("stale_split_manifest"
                    if "version" in message.casefold()
                    or "predeclaration" in message.casefold()
                    else "split_manifest_mismatch")
            _fail(code, f"{context}: {message}")
        real_binding["correctedSplitValidation"] = corrected_split_validation
    # Repeated lead origins share outcomeId (distinct caseIds); require agreement.
    outcome_groups = defaultdict(list)
    for case_id, canonical in canonical_cases.items():
        outcome_groups[canonical["identity"]["outcomeId"]].append(canonical)
    for outcome_id, group in outcome_groups.items():
        anchor = group[0]
        anchor_outcome = anchor["outcome"]
        anchor_fp = anchor_outcome.get("evidenceFingerprint")
        for other in group[1:]:
            other_outcome = other["outcome"]
            for field in ("officialOverride", "played", "dnp", "eligible",
                          "actual", "outcomeLine", "resultState", "scoringStatus"):
                if other_outcome.get(field) != anchor_outcome.get(field):
                    _fail("duplicate_outcome_mismatch",
                          f"{context}: repeated outcome {outcome_id} disagrees "
                          f"on {field} across origins")
            if anchor_fp is not None and other_outcome.get(
                    "evidenceFingerprint") is not None \
                    and other_outcome["evidenceFingerprint"] != anchor_fp:
                _fail("duplicate_outcome_mismatch",
                      f"{context}: repeated outcome {outcome_id} evidence "
                      "fingerprint disagrees across origins")
            if other["caseWeight"] != anchor["caseWeight"]:
                # Different lead origins may have distinct per-origin weights;
                # only the sum-to-one policy below applies.
                pass
        if require_outcome_weight_sum_one:
            weight_sum = float(sum(item["caseWeight"] for item in group))
            if abs(weight_sum - 1.0) > 1e-6:
                _fail("outcome_weight_mismatch",
                      f"{context}: outcome {outcome_id} origin case weights sum "
                      f"to {weight_sum}, expected 1.0")
    # D21: validate any supplied residual/dependence ledger against the
    # consumer's canonical evaluated membership, scoring/config and scope.
    if require_authoritative is not True:
        ledger_require_auth = bool(evidence_is_real)
    else:
        ledger_require_auth = True
    evaluated_cases_for_membership = [
        case for case in canonical_cases.values()
        if case["foldNumber"] not in earlier_folds
        or case["split"] in ("development", "confirmation",
                             "untouched_holdout")]
    membership_cases = evaluated_cases_for_membership or list(
        canonical_cases.values())
    evaluated_membership = {
        "blockId": "ensemble_evaluated_membership",
        "caseIds": sorted({case["caseId"] for case in membership_cases}),
        "outcomeIds": sorted({
            case["identity"]["outcomeId"] for case in membership_cases}),
        "targetDates": sorted({
            str(case["targetDate"])[:10] for case in membership_cases
            if case.get("targetDate")}),
    }
    ledger_full_ledger_index = {}
    ledger_validation_kwargs = {
        "evaluated_membership": evaluated_membership,
        "scoring_version": target_version,
        "scoring_weights": target_weights,
        "feature_version": mf.FEATURE_VERSION,
        "league_id": target_league,
        "rows_resolver": residual_rows_resolver,
        "source_base_dir": residual_source_base_dir,
        "expected_model_version": package.get("modelVersion") or None,
        "full_ledger_index": ledger_full_ledger_index,
    }
    _validate_dependence_ledgers(
        package, context=f"{context} package",
        require_authoritative=ledger_require_auth,
        **ledger_validation_kwargs)
    for component_id in component_ids:
        _validate_dependence_ledgers(
            bundles[component_id],
            context=f"{context} component {component_id} bundle",
            require_authoritative=ledger_require_auth,
            **ledger_validation_kwargs)
    # Fold/split evaluation scope outcome ids for fit-manifest overlap checks.
    scatter = defaultdict(set)
    for case_id, canonical in canonical_cases.items():
        outcome_id = canonical["identity"]["outcomeId"]
        if canonical["foldNumber"] is not None:
            scatter[("fold", canonical["foldNumber"])].add(outcome_id)
        scatter[("split", canonical["split"])].add(outcome_id)
    def _evaluation_scope(canonical):
        ids = set()
        if canonical["foldNumber"] is not None:
            ids.update(scatter[("fold", canonical["foldNumber"])])
        if canonical["split"] in ("development", "confirmation",
                                  "untouched_holdout", "reserved_diagnostic"):
            ids.update(scatter[("split", canonical["split"])])
        if not ids:
            ids.add(canonical["identity"]["outcomeId"])
        return sorted(ids)
    # ------------------------------------------------------------------
    # Validate component predictions and fit artifacts per canonical case.
    normalized_entries = {cid: {} for cid in component_ids}
    component_fit_hashes = {cid: set() for cid in component_ids}
    component_fit_cutoffs = {cid: [] for cid in component_ids}
    component_output_kinds = {cid: set() for cid in component_ids}
    for case_id, canonical in canonical_cases.items():
        identity = canonical["identity"]
        target_day = canonical["targetDate"]
        fold_spec = canonical["fold"]
        outcome_info = canonical["outcome"]
        scope_ids = _evaluation_scope(canonical)
        for component_id in component_ids:
            bundle = bundles[component_id]
            parsed = canonical["entries"].get(component_id)
            record = parsed["record"] if parsed else {}
            case_obj = parsed["caseObj"] if parsed else {}
            raw_prediction = prediction_raw_map.get((component_id, case_id))
            entry_context = f"{context} component {component_id} case {case_id}"
            # Fit evidence: a component bundle must at least declare a
            # bundle-level manifest/fitManifests/fitArtifacts; each case with a
            # record/prediction requires resolved per-case evidence.
            bundle_has_fit = any(
                isinstance(bundle.get(key), (dict, list))
                and bool(bundle.get(key))
                for key in ("fitManifest", "fitManifests", "fitArtifacts",
                            "artifact"))
            if require_fit_manifests and parsed is None and not bundle_has_fit:
                _fail("missing_fit_manifest",
                      f"{entry_context}: component bundle requires fit evidence")
            fit_result = None
            manifests_for_case = _resolve_fit_manifests(
                bundle, record, case_obj, raw_prediction if isinstance(
                    raw_prediction, dict) else None,
                canonical["foldNumber"],
                f"fold_{canonical['foldNumber']}" if canonical["foldNumber"] else None)
            if require_fit_manifests:
                if parsed is not None:
                    if not manifests_for_case:
                        _fail("missing_fit_manifest",
                              f"{entry_context}: no fit manifest/artifact found")
                    fit_result = _validate_component_fit_evidence(
                        bundle=bundle, record=record, case_obj=case_obj,
                        prediction=raw_prediction if isinstance(
                            raw_prediction, dict) else None,
                        identity=identity, target_day=target_day,
                        fold_spec=fold_spec, evaluation_start=None,
                        evaluation_outcome_ids=scope_ids,
                        require_authoritative=bool(require_authoritative),
                        context=entry_context)
                elif manifests_for_case:
                    fit_result = _validate_component_fit_evidence(
                        bundle=bundle, record=record, case_obj=case_obj,
                        prediction=None, identity=identity,
                        target_day=target_day, fold_spec=fold_spec,
                        evaluation_start=None,
                        evaluation_outcome_ids=scope_ids,
                        require_authoritative=bool(require_authoritative),
                        context=entry_context)
                else:
                    # Component has no case record here; validate bundle-level
                    # manifests if present against this origin.
                    bundle_manifests = []
                    if isinstance(bundle.get("fitManifest"), dict):
                        bundle_manifests.append(("bundle.fitManifest",
                                                 bundle["fitManifest"]))
                    if isinstance(bundle.get("fitManifests"), dict):
                        entry = _fold_manifest_lookup(
                            bundle["fitManifests"], canonical["foldNumber"],
                            f"fold_{canonical['foldNumber']}"
                            if canonical["foldNumber"] else None)
                        if isinstance(entry, dict):
                            bundle_manifests.append(("bundle.fitManifests", entry))
                    if not bundle_manifests:
                        # Missing bundle-level evidence for a missing component
                        # is allowed only if bundle has other fit evidence.
                        if not bundle_has_fit:
                            _fail("missing_fit_manifest",
                                  f"{entry_context}: component bundle requires fit evidence")
                    else:
                        fit_result = _validate_component_fit_evidence(
                            bundle=bundle, record={}, case_obj={},
                            prediction=None, identity=identity,
                            target_day=target_day, fold_spec=fold_spec,
                            evaluation_start=None,
                            evaluation_outcome_ids=scope_ids,
                            require_authoritative=bool(require_authoritative),
                            context=entry_context)
                # Also check bundle-level manifests on present cases (so a
                # conflicting bundle manifest cannot be hidden by record one).
                if parsed is not None:
                    extra_manifests = []
                    if isinstance(bundle.get("fitManifest"), dict):
                        extra_manifests.append(bundle["fitManifest"])
                    if isinstance(bundle.get("fitArtifacts"), dict):
                        entry = _fold_manifest_lookup(
                            bundle["fitArtifacts"], canonical["foldNumber"],
                            f"fold_{canonical['foldNumber']}"
                            if canonical["foldNumber"] else None)
                        if isinstance(entry, dict):
                            manifest = entry.get("fitManifest") or entry.get("manifest")
                            if isinstance(manifest, dict):
                                extra_manifests.append(manifest)
                    for index, manifest in enumerate(extra_manifests):
                        try:
                            validated = replay.validate_fit_manifest(
                                manifest, origin=identity["origin"],
                                target_date=target_day, fold=fold_spec,
                                evaluation_start=None,
                                evaluated_outcome_ids=scope_ids,
                                require_authoritative=bool(require_authoritative),
                                context=f"{entry_context} bundle manifest #{index}")
                        except ValueError as error:
                            message = str(error)
                            lowered = message.casefold()
                            if "evaluated outcome" in lowered:
                                _fail("same_block_fit", f"{entry_context}: {message}")
                            if ("not strictly before origin" in lowered
                                    or "fit cutoff leakage" in lowered
                                    or "exceeds fold" in lowered):
                                _fail("fit_cutoff_leakage", f"{entry_context}: {message}")
                            _fail("incompatible_fit_manifest",
                                  f"{entry_context}: {message}")
            elif parsed is not None and manifests_for_case:
                fit_result = _validate_component_fit_evidence(
                    bundle=bundle, record=record, case_obj=case_obj,
                    prediction=raw_prediction if isinstance(
                        raw_prediction, dict) else None,
                    identity=identity, target_day=target_day,
                    fold_spec=fold_spec, evaluation_start=None,
                    evaluation_outcome_ids=scope_ids,
                    require_authoritative=bool(require_authoritative),
                    context=entry_context)
            if parsed is None:
                # Component missing from this bundle -> recorded missing reason.
                normalized = {
                    "available": False, "missing": True, "excluded": False,
                    "status": "missing",
                    "reason": "component_case_missing",
                    "outputKind": bundle.get("outputKind"),
                    "scoreDraws": None, "boxFields": None,
                    "minutesDraws": None, "drawCount": 0,
                    "outputScoringVersion": None, "rescored": False,
                    "seed": None, "explicitFallback": False,
                    "fallbackMetadata": None, "delegatedToReleased": False,
                    "independentEvidence": False, "officialStatusZero": False,
                    "missingFeatureReasons": [],
                    "fitManifestHashes": (fit_result or {}).get("hashes", []),
                    "fitInformationCutoff": (fit_result or {}).get(
                        "fitInformationCutoffMax"),
                    "fitManifestSummaries": copy.deepcopy(
                        (fit_result or {}).get("fitManifestSummaries") or []),
                    "fitInputs": copy.deepcopy(
                        (fit_result or {}).get("inputs") or []),
                    "fitMaxInputAvailability": (fit_result or {}).get(
                        "maxInputAvailability"),
                    "fitMaxInputAvailabilitySource": (fit_result or {}).get(
                        "maxInputAvailabilitySource"),
                    "fitMaxInputAvailabilityEvidenceQuality": (
                        fit_result or {}).get(
                            "maxInputAvailabilityEvidenceQuality"),
                    "fitManifestAuthoritative": bool(
                        (fit_result or {}).get("authoritative")),
                    "presentInBundle": False,
                }
            else:
                normalized = _validate_prediction_for_case(
                    raw_prediction, component_id=component_id, bundle=bundle,
                    record=record, case_obj=case_obj, identity=identity,
                    outcome_info=outcome_info, config=config,
                    ensemble_kind=kind, min_draw_count=min_draw_count,
                    require_authoritative=bool(require_authoritative),
                    context=entry_context,
                    **ledger_validation_kwargs)
                normalized["presentInBundle"] = True
                normalized["fitManifestHashes"] = (fit_result or {}).get("hashes", [])
                normalized["fitInformationCutoff"] = (fit_result or {}).get(
                    "fitInformationCutoffMax")
                normalized["fitManifestSummaries"] = copy.deepcopy(
                    (fit_result or {}).get("fitManifestSummaries") or [])
                normalized["fitInputs"] = copy.deepcopy(
                    (fit_result or {}).get("inputs") or [])
                normalized["fitMaxInputAvailability"] = (fit_result or {}).get(
                    "maxInputAvailability")
                normalized["fitMaxInputAvailabilitySource"] = (fit_result or {}).get(
                    "maxInputAvailabilitySource")
                normalized["fitMaxInputAvailabilityEvidenceQuality"] = (
                    fit_result or {}).get("maxInputAvailabilityEvidenceQuality")
                normalized["fitManifestAuthoritative"] = bool(
                    (fit_result or {}).get("authoritative"))
                if normalized.get("missingFeatureReasons") is None:
                    normalized["missingFeatureReasons"] = []
            if normalized.get("outputKind"):
                component_output_kinds[component_id].add(str(normalized["outputKind"]))
            if fit_result:
                component_fit_hashes[component_id].update(fit_result.get("hashes", []))
                if fit_result.get("fitInformationCutoffMax"):
                    component_fit_cutoffs[component_id].append(
                        fit_result["fitInformationCutoffMax"])
            normalized_entries[component_id][case_id] = normalized
    for component_id, kinds in component_output_kinds.items():
        if len(kinds) > 1:
            _fail("incompatible_representation",
                  f"{context}: component {component_id} mixes outputKinds {sorted(kinds)}")
    # Baseline must have at least one available prediction case.
    baseline_entries = normalized_entries.get(baseline_id, {})
    if not any(entry.get("available") for entry in baseline_entries.values()):
        _fail("missing_baseline",
              f"{context}: baseline component {baseline_id!r} has no available "
              "predictions")
    # ------------------------------------------------------------------
    # Weights artifact / configured weights validation.
    weight_artifact = package.get("weights")
    if weight_artifact is None:
        weight_artifact = package.get("ensembleWeights")
    configured_weights = None
    weights_source = None
    weights_summary = None
    ledger_validation = None
    evaluation_cases = [
        case for case in canonical_cases.values()
        if case["foldNumber"] not in earlier_folds
        or case["split"] in ("development", "confirmation", "untouched_holdout")]
    artifact_check_cases = evaluation_cases or list(canonical_cases.values())
    earliest_eval_origin = min(
        (case["origin"] for case in artifact_check_cases),
        key=replay.parse_timestamp)
    earliest_eval_target = min(case["targetDate"] for case in artifact_check_cases)
    eval_outcome_ids = sorted(
        {case["identity"]["outcomeId"] for case in artifact_check_cases})
    if weight_artifact is not None:
        _mapping(weight_artifact, f"{context}: weights artifact")
        computed_weights = _extract_weights_mapping(weight_artifact, component_ids)
        validation_cohort_cases = _ledger_case_map_for_validation(
            canonical_cases=canonical_cases,
            normalized_entries=normalized_entries,
            component_ids=component_ids, bundles=bundles,
            real_case_bindings=real_case_bindings)
        configured_weights = computed_weights
        weights_source = "fit_manifest_weight_artifact"
        has_weight_metadata = any(
            key in weight_artifact for key in (
                "weightMetadataVersion", "fitManifest", "trainingCutoff",
                "fitInformationCutoff", "createdUtc", "weightsVector",
                "evidenceKind", "artifactCutoffs"))
        if has_weight_metadata:
            _check_artifact_version_fields(weight_artifact, f"{context} weights")
            if weight_artifact.get("weightMetadataVersion") not in (None, ""):
                _legacy_or_stale_version(
                    weight_artifact["weightMetadataVersion"],
                    me.WEIGHT_METADATA_VERSION,
                    f"{context} weightMetadataVersion")
            if weight_artifact.get("ensembleVersion") not in (None, "") \
                    and str(weight_artifact["ensembleVersion"]) != str(me.ENSEMBLE_VERSION):
                _legacy_or_stale_version(
                    weight_artifact["ensembleVersion"], me.ENSEMBLE_VERSION,
                    f"{context} weight ensembleVersion")
            if weight_artifact.get("evidenceKind") not in (None, "") \
                    and _is_real_evidence(weight_artifact["evidenceKind"]) \
                    and not evidence_is_real:
                _fail("synthetic_real_evidence_conflict",
                      f"{context}: weights artifact claims real evidence in a "
                      "non-real package")
            weight_manifest = weight_artifact.get("fitManifest")
            if not isinstance(weight_manifest, dict):
                if require_weight_fit_evidence:
                    _fail("missing_weight_fit_evidence",
                          f"{context}: weights artifact requires an A01a "
                          "fitManifest")
                weight_manifest = None
            if isinstance(weight_manifest, dict):
                validated = _validate_distinct_artifact_manifest(
                    weight_manifest, origin=earliest_eval_origin,
                    evaluated_outcome_ids=eval_outcome_ids,
                    require_authoritative=bool(
                        require_authoritative and not structural_mode),
                    context=f"{context} ensemble weights",
                    code_cutoff="weight_artifact_after_origin",
                    code_overlap="same_block_fit",
                    required_roles=("ensemble_weights",),
                    top_level_cutoff=weight_artifact.get("trainingCutoff",
                                                         weight_artifact.get("fitInformationCutoff")),
                    top_level_cutoffs=weight_artifact.get("artifactCutoffs"),
                    top_level_training_ids=weight_artifact.get("trainingOutcomeIds"),
                    fit_target_date_max=weight_artifact.get(
                        "targetDateMax",
                        (weight_manifest.get("trainingOutcomeDateRange") or {}).get("to")
                        if isinstance(weight_manifest.get("trainingOutcomeDateRange"), dict)
                        else None),
                    earliest_evaluation_target=earliest_eval_target)
                try:
                    ledger_validation = mfl.validate_fit_artifact_ledger(
                        weight_artifact, role="ensemble_weights",
                        cases_or_cohort=artifact_check_cases,
                        evaluated_outcome_ids=eval_outcome_ids,
                        earliest_eval_origin=earliest_eval_origin,
                        earliest_eval_target=earliest_eval_target,
                        require_authoritative=bool(require_authoritative),
                        validation_mode=validation_mode,
                        source_verifier=source_verifier,
                        component_ids=component_ids,
                        fit_manifest=weight_manifest,
                        fit_validated=validated,
                        validated_cohort_cases=validation_cohort_cases,
                        validation_package=package,
                        context=f"{context} ensemble weights")
                except mfl.FitLedgerError as error:
                    _fail(error.code, error.message, **error.details)
                weights_summary = {
                    "manifestSha256": _sha256_json(validated),
                    "fitInformationCutoff": validated["fitInformationCutoff"],
                    "trainingOutcomeCount": len(validated.get("trainingOutcomeIds") or []),
                    "earliestEvaluationOrigin": earliest_eval_origin,
                    "precedesEarliestEvaluationOrigin": True,
                    "fitLedgerPresent": bool(
                        ledger_validation.get("ledgerPresent")),
                    "fitLedgerValidated": bool(
                        ledger_validation.get("ledgerValidated")),
                    "fitLedgerSha256": ledger_validation.get(
                        "fitLedgerSha256"),
                    "fitLedgerInputDigest": ledger_validation.get(
                        "fitLedgerInputDigest"),
                    "fitLedgerAuthoritative": bool(
                        ledger_validation.get("authoritative")),
                    "fitLedgerDiagnosticOnly": bool(
                        ledger_validation.get("diagnosticOnly")),
                    "fitLedgerMaxInputAvailability": ledger_validation.get(
                        "maxInputAvailability"),
                }
        else:
            weights_summary = {
                "manifestSha256": None,
                "fitInformationCutoff": None,
                "earliestEvaluationOrigin": earliest_eval_origin,
                "source": "configured_weights_without_fit_evidence",
            }
    if configured_weights is None and package.get("configuredWeights") is not None:
        configured_weights = _extract_weights_mapping(
            package["configuredWeights"], component_ids)
        weights_source = "configured_weights"
    if configured_weights is None:
        configured_weights = {cid: 1.0 / len(component_ids) for cid in component_ids}
        weights_source = "equal_reference_no_weight_artifact"
    # Calibration artifact validation (if supplied).
    calibration_artifact = package.get("calibration")
    calibration_summary = None
    if calibration_artifact is not None:
        _mapping(calibration_artifact, f"{context}: calibration artifact")
        _check_artifact_version_fields(calibration_artifact, f"{context} calibration")
        if calibration_artifact.get("calibrationMetadataVersion") not in (None, ""):
            _legacy_or_stale_version(
                calibration_artifact["calibrationMetadataVersion"],
                me.CALIBRATION_METADATA_VERSION,
                f"{context} calibrationMetadataVersion")
        cal_manifest = calibration_artifact.get("fitManifest")
        if not isinstance(cal_manifest, dict):
            if require_calibration_fit_evidence and (
                    calibration_artifact.get("thresholds") is not None
                    or calibration_artifact.get("calibrationMetadataVersion")
                    is not None):
                _fail("missing_calibration_fit_evidence",
                      f"{context}: calibration artifact requires an A01a fitManifest")
        else:
            validated = _validate_distinct_artifact_manifest(
                cal_manifest, origin=earliest_eval_origin,
                evaluated_outcome_ids=eval_outcome_ids,
                require_authoritative=bool(
                    require_authoritative and not structural_mode),
                context=f"{context} calibration",
                code_cutoff="calibration_artifact_after_origin",
                code_overlap="same_block_fit",
                required_roles=("threshold_grid",),
                top_level_cutoff=calibration_artifact.get(
                    "trainingCutoff", calibration_artifact.get("fitInformationCutoff")),
                top_level_cutoffs=calibration_artifact.get("artifactCutoffs"),
                fit_target_date_max=calibration_artifact.get(
                    "targetDateMax",
                    (cal_manifest.get("trainingOutcomeDateRange") or {}).get("to")
                    if isinstance(cal_manifest.get("trainingOutcomeDateRange"), dict)
                    else None),
                earliest_evaluation_target=earliest_eval_target)
            try:
                validation_cohort_cases = _ledger_case_map_for_validation(
                    canonical_cases=canonical_cases,
                    normalized_entries=normalized_entries,
                    component_ids=component_ids, bundles=bundles,
                    real_case_bindings=real_case_bindings)
                cal_ledger_validation = mfl.validate_fit_artifact_ledger(
                    calibration_artifact, role="threshold_grid",
                    cases_or_cohort=artifact_check_cases,
                    evaluated_outcome_ids=eval_outcome_ids,
                    earliest_eval_origin=earliest_eval_origin,
                    earliest_eval_target=earliest_eval_target,
                    require_authoritative=bool(require_authoritative),
                    validation_mode=validation_mode,
                    source_verifier=source_verifier,
                    component_ids=component_ids,
                    fit_manifest=cal_manifest,
                    fit_validated=validated,
                    weight_fit_ledger_sha256=(
                        (ledger_validation or {}).get("fitLedgerSha256")
                        if weight_artifact is not None else None),
                    validated_cohort_cases=validation_cohort_cases,
                    validation_package=package,
                    context=f"{context} calibration")
            except mfl.FitLedgerError as error:
                _fail(error.code, error.message, **error.details)
            calibration_summary = {
                "manifestSha256": _sha256_json(validated),
                "fitInformationCutoff": validated["fitInformationCutoff"],
                "thresholds": list(calibration_artifact.get("thresholds") or
                                   calibration_artifact.get("thresholdsByBlock") or [])
                if isinstance(calibration_artifact.get("thresholds"),
                              (list, tuple)) else None,
                "earliestEvaluationOrigin": earliest_eval_origin,
                "precedesEarliestEvaluationOrigin": True,
                "fitLedgerPresent": bool(
                    cal_ledger_validation.get("ledgerPresent")),
                "fitLedgerValidated": bool(
                    cal_ledger_validation.get("ledgerValidated")),
                "fitLedgerSha256": cal_ledger_validation.get(
                    "fitLedgerSha256"),
                "fitLedgerInputDigest": cal_ledger_validation.get(
                    "fitLedgerInputDigest"),
                "fitLedgerAuthoritative": bool(
                    cal_ledger_validation.get("authoritative")),
                "fitLedgerDiagnosticOnly": bool(
                    cal_ledger_validation.get("diagnosticOnly")),
                "fitLedgerMaxInputAvailability": (
                    cal_ledger_validation.get("maxInputAvailability")),
            }
            thresholds = calibration_artifact.get("thresholds")
            if isinstance(thresholds, (list, tuple)):
                previous = None
                for value in thresholds:
                    number = _finite_number(value, "calibration threshold",
                                            "invalid_package")
                    if previous is not None and number < previous:
                        _fail("invalid_package",
                              f"{context}: calibration thresholds must be sorted")
                    previous = number
        if calibration_summary is None:
            calibration_summary = {
                "manifestSha256": None,
                "fitInformationCutoff": None,
                "earliestEvaluationOrigin": earliest_eval_origin,
                "source": "metadata_without_fit_manifest",
            }
    # ------------------------------------------------------------------
    # Per-case decisions, effective weight checks and coverage records.
    ensemble_outputs = package.get("ensembleOutputs")
    if ensemble_outputs is not None:
        _mapping(ensemble_outputs, f"{context}: ensembleOutputs")
        unknown_outputs = sorted(set(ensemble_outputs) - set(canonical_cases))
        if unknown_outputs:
            _fail("case_join_mismatch",
                  f"{context}: ensembleOutputs references unknown caseIds "
                  f"{unknown_outputs[:3]}")
    case_decisions = {}
    coverage_records = []
    case_strata = {}
    component_accounting = {
        cid: {
            "componentId": cid,
            "componentVersion": str(bundles[cid].get("componentVersion")),
            "componentRole": bundles[cid].get("componentRole"),
            "outputKinds": sorted(component_output_kinds.get(cid) or
                                  {str(bundles[cid].get("outputKind") or "unknown")}),
            "presentCases": 0, "missingCases": 0, "usableCases": 0,
            "fallbackCases": 0, "officialStatusZeroCases": 0,
            "excludedCases": 0, "unscoredNonPlayedCases": 0,
            "eligibleUsableCases": 0, "eligibleFallbackCases": 0,
            "eligibleCommonUsableCases": 0,
            "statusCounts": Counter(), "missingComponentReasons": Counter(),
            "missingFeatureReasons": Counter(), "excludedReasons": Counter(),
            "fallbackReasons": Counter(),
            "independenceCounts": Counter(),
            "fitManifestHashes": sorted(component_fit_hashes[cid]),
            "fitInformationCutoffMax": (
                max(component_fit_cutoffs[cid], key=replay.parse_timestamp)
                if component_fit_cutoffs[cid] else None),
        }
        for cid in component_ids
    }
    fallback_metadata_sources = Counter()
    fallback_metadata_versions = Counter()
    fallback_metadata_reasons = Counter()
    delegated_cases = Counter()
    missing_component_reasons = Counter()
    missing_feature_reasons = Counter()
    excluded_reasons = Counter()
    fallback_component_reasons = Counter()
    effective_weight_signatures = Counter()
    effective_weight_mismatches = []
    independent_component_ids = set()
    non_independent_component_ids = set()
    fallback_component_ids = set()
    delegated_component_ids = set()
    for case_id, canonical in sorted(canonical_cases.items()):
        outcome_info = canonical["outcome"]
        eligible = bool(outcome_info["eligible"])
        official_override = bool(outcome_info["officialOverride"])
        # Per-component statuses/independence.
        statuses = {}
        availability = {}
        independence_map = {}
        component_statuses_for_decision = {}
        for component_id in component_ids:
            entry = normalized_entries[component_id][case_id]
            status = str(entry.get("status") or "missing")
            statuses[component_id] = status
            availability[component_id] = bool(entry.get("available"))
            component_statuses_for_decision[component_id] = status
            independence = mpc.component_independence(
                {"status": status, "fallbackMetadata": entry.get("fallbackMetadata"),
                 "delegatedToReleased": entry.get("delegatedToReleased"),
                 "coverage": {}, "forecastBasis": ""}
                if status in ("usable", "fallback") else
                {"status": status})
            if status == "official_status_zero":
                independent = False
                delegated = False
            else:
                independent = bool(entry.get("independentEvidence")) and status == "usable"
                delegated = bool(entry.get("delegatedToReleased"))
            independence_map[component_id] = {
                "status": status, "independentEvidence": independent,
                "delegatedToReleased": delegated,
                "fallbackSource": (entry.get("fallbackMetadata") or {}).get("source"),
                "fallbackVersion": (entry.get("fallbackMetadata") or {}).get("version"),
                "fallbackReason": (entry.get("fallbackMetadata") or {}).get("reason"),
            }
            if independent:
                independent_component_ids.add(component_id)
            elif status in ("usable", "fallback"):
                non_independent_component_ids.add(component_id)
            if status == "fallback":
                fallback_component_ids.add(component_id)
            if delegated:
                delegated_component_ids.add(component_id)
                delegated_cases[component_id] += 1
            account = component_accounting[component_id]
            account["presentCases"] += 1 if entry.get("presentInBundle") else 0
            if entry.get("missing"):
                account["missingCases"] += 1
                reason = str(entry.get("reason") or "component_case_missing")
                account["missingComponentReasons"][reason] += 1
                missing_component_reasons[reason] += 1
            elif status == "excluded":
                account["excludedCases"] += 1
                reason = str(entry.get("reason") or "excluded")
                account["excludedReasons"][reason] += 1
                account["missingComponentReasons"][reason] += 1
                missing_component_reasons[reason] += 1
                excluded_reasons[reason] += 1
            elif status == "usable":
                account["usableCases"] += 1
            elif status == "fallback":
                account["fallbackCases"] += 1
                account["fallbackReasons"][str(entry.get("reason") or "fallback")] += 1
                fallback_component_reasons[str(entry.get("reason") or "fallback")] += 1
            elif status == "official_status_zero":
                account["officialStatusZeroCases"] += 1
            account["statusCounts"][status] += 1
            account["independenceCounts"][
                "independent" if independent else "nonIndependent"] += 1
            if not eligible:
                account["unscoredNonPlayedCases"] += 1
            else:
                if status == "usable":
                    account["eligibleUsableCases"] += 1
                    account["eligibleCommonUsableCases"] += 1
                elif status == "fallback":
                    account["eligibleFallbackCases"] += 1
            for feature_reason in entry.get("missingFeatureReasons") or []:
                account["missingFeatureReasons"][str(feature_reason)] += 1
                missing_feature_reasons[str(feature_reason)] += 1
            if status in ("missing", "excluded") or entry.get("missing"):
                reason_text = str(entry.get("reason") or "")
                if "feature" in reason_text.casefold():
                    account["missingFeatureReasons"][reason_text] += 1
                    missing_feature_reasons[reason_text] += 1
        # Case-level decision.
        if official_override:
            positive = {cid: float(w) for cid, w in configured_weights.items()
                        if float(w) > 0}
            total = float(sum(positive.values()))
            effective = ({cid: w / total for cid, w in sorted(positive.items())}
                         if total > 0 else {})
            decision = {
                "effectiveWeights": effective,
                "policy": policy,
                "missingComponents": [],
                "renormalized": False,
                "fallbackUsed": False,
                "reason": "official_status_override",
                "baselineFallback": False,
                "fallbackComponents": [],
                "overrideApplied": True,
                "available": True,
                "status": "official_status_zero",
            }
        else:
            expected = mpc.expected_effective_weights(
                configured_weights, availability, component_statuses_for_decision,
                policy=policy, baseline_component_id=baseline_id)
            decision = expected
            if not eligible:
                decision["status"] = "excluded"
                decision["available"] = False
                decision["reason"] = "outcome_not_played"
                decision["fallbackUsed"] = False
                decision["overrideApplied"] = False
                decision["effectiveWeights"] = {}
                decision["missingComponents"] = []
                decision["fallbackComponents"] = []
                decision["renormalized"] = False
                decision["baselineFallback"] = False
            else:
                decision["overrideApplied"] = False
                if decision["effectiveWeights"]:
                    decision["status"] = (
                        "fallback" if decision.get("fallbackUsed") else "usable")
                else:
                    decision["status"] = "excluded"
                decision["available"] = bool(decision["effectiveWeights"])
        case_status = decision["status"]
        scored = bool(eligible and decision.get("available")
                      and (official_override or decision.get("effectiveWeights")))
        if not eligible:
            scored = False
        decision["scored"] = scored
        decision["eligible"] = eligible
        decision["caseId"] = case_id
        effective = {str(k): float(v)
                     for k, v in (decision.get("effectiveWeights") or {}).items()}
        effective_sum = float(sum(effective.values())) if effective else 0.0
        effective_valid = (
            (not effective and not scored)
            or (abs(effective_sum - 1.0) <= 1e-9 and all(v >= 0 for v in effective.values()))
        )
        if scored and not effective_valid:
            _fail("effective_weight_mismatch",
                  f"{context}: case {case_id} effective weights invalid "
                  f"(sum={effective_sum})")
        if effective:
            effective_weight_signatures[_canonical_json(
                {key: round(value, 12) for key, value in sorted(effective.items())}
            )] += 1
        # Validate reported effective weights if package provides ensemble outputs.
        reported_sources = []
        if isinstance(ensemble_outputs, dict) and case_id in ensemble_outputs:
            reported_sources.append(("package.ensembleOutputs",
                                     ensemble_outputs[case_id]))
        for source_label, source in (
                ("case.effectiveWeights", canonical["anchorRecord"].get(
                    "effectiveWeights")),
                ("case.reportedEffectiveWeights", canonical["anchorRecord"].get(
                    "reportedEffectiveWeights")),
                ("case.ensemble", canonical["anchorRecord"].get("ensemble"))):
            if isinstance(source, dict):
                reported_sources.append((source_label, source))
        for source_label, reported in reported_sources:
            if not isinstance(reported, dict):
                continue
            reported_effective = None
            for key in ("effectiveWeights", "modelWeights"):
                if isinstance(reported.get(key), dict):
                    reported_effective = reported[key]
                    break
            if reported_effective is not None:
                normalized_reported = {
                    str(key): float(value)
                    for key, value in reported_effective.items()}
                if set(normalized_reported) != set(effective) or any(
                        abs(normalized_reported[key] - effective[key]) > 1e-9
                        for key in effective):
                    effective_weight_mismatches.append({
                        "caseId": case_id, "source": source_label,
                        "expected": effective, "reported": normalized_reported,
                    })
                    _fail("effective_weight_mismatch",
                          f"{context}: case {case_id} reported effective weights "
                          f"disagree with predeclared policy {policy}")
            if isinstance(reported.get("configuredWeights"), dict):
                normalized_configured = {
                    str(key): float(value)
                    for key, value in reported["configuredWeights"].items()}
                if normalized_configured != configured_weights:
                    _fail("effective_weight_mismatch",
                          f"{context}: case {case_id} reported configuredWeights "
                          "disagree with package weights")
        # Fallback metadata aggregation.
        case_fallback_metadata = []
        for component_id in component_ids:
            entry = normalized_entries[component_id][case_id]
            meta = entry.get("fallbackMetadata")
            if isinstance(meta, dict):
                case_fallback_metadata.append(meta)
                fallback_metadata_sources[str(meta.get("source"))] += 1
                fallback_metadata_versions[str(meta.get("version"))] += 1
                fallback_metadata_reasons[str(meta.get("reason"))] += 1
        if decision.get("fallbackUsed"):
            fallback_component_reasons[str(decision.get("reason") or "fallback")] += 1
        # Strata and coverage record.
        outcome_status = "played" if outcome_info["played"] else (
            "official_status_zero" if official_override else "non_played")
        strata = _case_strata(
            canonical["anchorRecord"], canonical["anchorCaseObj"],
            canonical["origin"], canonical["targetDate"], outcome_status)
        case_strata[case_id] = strata
        baseline_entry = normalized_entries[baseline_id][case_id]
        baseline_available = bool(baseline_entry.get("available")) and not bool(
            baseline_entry.get("excluded"))
        coverage_record = {
            "caseId": case_id,
            "outcomeId": canonical["identity"]["outcomeId"],
            "eligible": eligible,
            "scored": scored,
            "status": case_status if eligible else "excluded",
            "caseWeight": canonical["caseWeight"],
            "strata": strata,
            "baselineAvailable": bool(baseline_available and not official_override),
            "fallbackMetadata": (case_fallback_metadata[0]
                                 if case_fallback_metadata else None),
            "ensemble": {
                "status": case_status,
                "configuredWeights": configured_weights,
                "effectiveWeights": effective,
                "effectiveWeightSum": effective_sum,
                "effectiveWeightSumValid": bool(effective_valid or not scored),
                "fallbackPolicy": policy,
                "renormalized": bool(decision.get("renormalized")),
                "componentStatuses": statuses,
                "componentIndependence": independence_map,
                "fallbackUsed": bool(decision.get("fallbackUsed")),
                "nonPlayed": not eligible,
            },
        }
        coverage_records.append(coverage_record)
        case_decisions[case_id] = {
            "decision": decision,
            "status": case_status,
            "eligible": eligible,
            "scored": scored,
            "effectiveWeights": effective,
            "effectiveWeightSum": effective_sum,
            "effectiveWeightSumValid": bool(effective_valid or not scored),
            "independence": independence_map,
        }
    # A04a coverage contract summary.
    coverage = mpc.summarize_coverage_records(coverage_records)
    # Add explicit usable/fallback/all-eligible/common case accounting.
    eligible_records = [r for r in coverage_records if r["eligible"]]
    non_played_records = [r for r in coverage_records if not r["eligible"]]
    positive_component_ids = [cid for cid in component_ids
                              if configured_weights.get(cid, 0.0) > 0]
    common_all_configured_cases = []
    for record in eligible_records:
        case_id = record["caseId"]
        official = canonical_cases[case_id]["outcome"]["officialOverride"]
        if official:
            continue
        if all(normalized_entries[cid][case_id].get("status") == "usable"
               for cid in positive_component_ids):
            common_all_configured_cases.append(case_id)
    eligible_ids = [record["caseId"] for record in eligible_records]
    usable_case_ids = [record["caseId"] for record in eligible_records
                       if record["status"] == "usable"]
    fallback_case_ids = [record["caseId"] for record in eligible_records
                         if record["status"] == "fallback"]
    official_case_ids = [record["caseId"] for record in eligible_records
                         if record["status"] == "official_status_zero"]
    excluded_eligible_ids = [record["caseId"] for record in eligible_records
                             if not record["scored"]]
    distinct_eligible_outcomes = sorted(
        {canonical_cases[cid]["identity"]["outcomeId"] for cid in eligible_ids})
    distinct_eligible_games = sorted(
        {canonical_cases[cid]["gameId"] for cid in eligible_ids})
    distinct_eligible_weeks = sorted(
        {canonical_cases[cid]["weekBlock"] for cid in eligible_ids})
    case_accounting = {
        "evaluationCases": len(coverage_records),
        "eligiblePlayedCases": len(eligible_ids),
        "nonPlayedOutcomes": len(non_played_records),
        "nonPlayedCaseIds": [record["caseId"] for record in non_played_records],
        "allEligibleScoredCases": int(coverage["counts"]["allEligibleScoredCases"]),
        "usableStrictScoredCases": int(coverage["counts"]["usableStrictScoredCases"]),
        "fallbackScoredCases": int(coverage["counts"]["fallbackScoredCases"]),
        "officialStatusZeroScoredCases": int(
            coverage["counts"]["officialStatusZeroScoredCases"]),
        "excludedEligibleCases": len(excluded_eligible_ids),
        "excludedEligibleCaseIds": excluded_eligible_ids,
        "commonUsableScoredCases": int(coverage["counts"]["commonUsableScoredCases"]),
        "commonUsableAllConfiguredComponentCases": len(common_all_configured_cases),
        "usableCaseIds": usable_case_ids,
        "fallbackCaseIds": fallback_case_ids,
        "officialStatusZeroCaseIds": official_case_ids,
        "distinctEligibleOutcomes": len(distinct_eligible_outcomes),
        "distinctEligibleGames": len(distinct_eligible_games),
        "distinctEligibleWeeks": len(distinct_eligible_weeks),
        "eligibleWeeks": sorted({canonical_cases[cid]["weekBlock"]
                                 for cid in eligible_ids}),
    }
    # Fallback accounting summary.
    fallback_cases_status = int(coverage["counts"]["fallbackScoredCases"])
    fallback_accounting = {
        "policy": policy,
        "configuredWeights": configured_weights,
        "fallbackScoredCases": fallback_cases_status,
        "fallbackComponentCases": {
            cid: int(component_accounting[cid]["fallbackCases"])
            for cid in component_ids if component_accounting[cid]["fallbackCases"]},
        "fallbackReasons": dict(sorted(fallback_metadata_reasons.items())),
        "fallbackDecisionReasons": dict(sorted(fallback_component_reasons.items())),
        "fallbackSources": dict(sorted(fallback_metadata_sources.items())),
        "fallbackVersions": dict(sorted(fallback_metadata_versions.items())),
        "renormalizedCases": int(sum(
            1 for item in case_decisions.values()
            if item["decision"].get("renormalized"))),
        "baselineFallbackCases": int(sum(
            1 for item in case_decisions.values()
            if item["decision"].get("baselineFallback"))),
        "delegatedReleasedCasesByComponent": dict(sorted(delegated_cases.items())),
        "delegatedReleasedComponentIds": sorted(delegated_component_ids),
        "fallbackComponentIds": sorted(fallback_component_ids),
        "nonIndependentComponentIds": sorted(non_independent_component_ids),
        "componentIndependence": copy.deepcopy(coverage["ensembleAccounting"][
            "componentIndependenceCounts"]),
        "byStrata": {
            dimension: {
                value: {
                    "fallbackScoredCases": int(entry["statusCounts"].get("fallback", 0)),
                    "usableScoredCases": int(entry["statusCounts"].get("usable", 0)),
                    "officialStatusZeroScoredCases": int(
                        entry["statusCounts"].get("officialStatusZero", 0)),
                    "eligibleCases": int(entry["eligiblePlayedCases"]),
                }
                for value, entry in dimension_entries.items()
            }
            for dimension, dimension_entries in coverage["strata"].items()
        },
    }
    # Missing component/feature reasons.
    missing_summary = {
        "missingComponentReasons": dict(sorted(missing_component_reasons.items())),
        "missingFeatureReasons": dict(sorted(missing_feature_reasons.items())),
        "excludedReasons": dict(sorted(excluded_reasons.items())),
        "missingComponentCaseCount": int(sum(
            1 for cid in component_ids for case_id in canonical_cases
            if normalized_entries[cid][case_id].get("missing"))),
        "excludedComponentCaseCount": int(sum(
            1 for cid in component_ids for case_id in canonical_cases
            if normalized_entries[cid][case_id].get("status") == "excluded")),
        "byComponent": {
            cid: {
                "missingCases": int(component_accounting[cid]["missingCases"]),
                "excludedCases": int(component_accounting[cid]["excludedCases"]),
                "missingComponentReasons": dict(sorted(
                    component_accounting[cid]["missingComponentReasons"].items())),
                "missingFeatureReasons": dict(sorted(
                    component_accounting[cid]["missingFeatureReasons"].items())),
            }
            for cid in component_ids
        },
    }
    # Effective weights summary.
    effective_weight_summary = {
        "configuredWeights": configured_weights,
        "weightsSource": weights_source,
        "policy": policy,
        "baselineComponentId": baseline_id,
        "effectiveWeightSignatures": dict(sorted(
            effective_weight_signatures.items())),
        "allEffectiveWeightSumsValid": bool(all(
            item["effectiveWeightSumValid"] for item in case_decisions.values())),
        "independentComponentIds": sorted(independent_component_ids),
        "nonIndependentComponentIds": sorted(non_independent_component_ids),
        "fallbackComponentIds": sorted(fallback_component_ids),
        "delegatedReleasedComponentIds": sorted(delegated_component_ids),
        "casesWithEffectiveWeights": int(sum(
            1 for item in case_decisions.values() if item["effectiveWeights"])),
        "casesWithFallback": int(sum(
            1 for item in case_decisions.values()
            if item["decision"].get("fallbackUsed"))),
        "renormalizedCases": int(sum(
            1 for item in case_decisions.values()
            if item["decision"].get("renormalized"))),
        "reportedMismatches": len(effective_weight_mismatches),
        "perCase": {
            case_id: {
                "effectiveWeights": item["effectiveWeights"],
                "effectiveWeightSum": item["effectiveWeightSum"],
                "effectiveWeightSumValid": item["effectiveWeightSumValid"],
                "status": item["status"],
                "eligible": item["eligible"],
                "scored": item["scored"],
            }
            for case_id, item in sorted(case_decisions.items())
        },
    }
    # ------------------------------------------------------------------
    # Fold summaries (distinct games/weeks/outcomes before fitting).
    folds = {}
    for fold_number in sorted({canonical["foldNumber"]
                               for canonical in canonical_cases.values()
                               if canonical["foldNumber"] is not None}):
        fold_cases = [canonical for canonical in canonical_cases.values()
                      if canonical["foldNumber"] == fold_number]
        spec = _fold_spec_by_number(fold_number)
        outcomes = sorted({item["identity"]["outcomeId"] for item in fold_cases})
        games = sorted({item["gameId"] for item in fold_cases})
        weeks = sorted({item["weekBlock"] for item in fold_cases})
        eligible_fold = [item for item in fold_cases
                         if item["outcome"]["eligible"]]
        usable_common = 0
        for item in eligible_fold:
            case_id = item["caseId"]
            if item["outcome"]["officialOverride"]:
                continue
            if all(normalized_entries[cid][case_id].get("status") == "usable"
                   for cid in positive_component_ids):
                usable_common += 1
        fold_fit_cutoffs = []
        for component_id in component_ids:
            for item in fold_cases:
                entry = normalized_entries[component_id][item["caseId"]]
                if entry.get("fitInformationCutoff"):
                    fold_fit_cutoffs.append(entry["fitInformationCutoff"])
        earliest_origin = min((item["origin"] for item in fold_cases),
                              key=replay.parse_timestamp)
        latest_origin = max((item["origin"] for item in fold_cases),
                            key=replay.parse_timestamp)
        # Count repeated lead origins per outcome.
        lead_counts = Counter(item["identity"]["outcomeId"] for item in fold_cases)
        folds[str(fold_number)] = {
            "fold": fold_number,
            "trainEnd": spec["trainEnd"] if spec else None,
            "validationStart": spec["validationStart"] if spec else None,
            "validationEnd": spec["validationEnd"] if spec else None,
            "isEarlierFitFold": fold_number in earlier_folds,
            "caseCount": len(fold_cases),
            "distinctOutcomes": len(outcomes),
            "distinctGames": len(games),
            "distinctWeeks": len(weeks),
            "games": games,
            "weeks": weeks,
            "targetDateMin": min(item["targetDate"] for item in fold_cases),
            "targetDateMax": max(item["targetDate"] for item in fold_cases),
            "earliestOrigin": earliest_origin,
            "latestOrigin": latest_origin,
            "eligibleCases": len(eligible_fold),
            "nonPlayedCases": len(fold_cases) - len(eligible_fold),
            "commonUsableCases": usable_common,
            "usableCases": sum(1 for item in eligible_fold
                               if case_decisions[item["caseId"]]["status"] == "usable"),
            "fallbackCases": sum(1 for item in eligible_fold
                                 if case_decisions[item["caseId"]]["status"] == "fallback"),
            "officialStatusZeroCases": sum(
                1 for item in eligible_fold
                if case_decisions[item["caseId"]]["status"] == "official_status_zero"),
            "excludedCases": sum(1 for item in eligible_fold
                                 if not case_decisions[item["caseId"]]["scored"]),
            "repeatedLeadOrigins": {
                outcome_id: count for outcome_id, count in sorted(lead_counts.items())
                if count > 1},
            "fitInformationCutoffMax": (
                max(fold_fit_cutoffs, key=replay.parse_timestamp)
                if fold_fit_cutoffs else None),
            "fitCutoffBeforeEarliestOrigin": bool(
                not fold_fit_cutoffs or all(
                    replay.cutoff_precedes_origin(
                        cutoff, earliest_origin, label="fit cutoff")
                    for cutoff in fold_fit_cutoffs)),
            "beforeFitting": {
                "distinctGames": len(games),
                "distinctWeeks": len(weeks),
                "distinctOutcomes": len(outcomes),
                "eligibleCases": len(eligible_fold),
                "commonUsableCases": usable_common,
                "weeks": weeks,
                "games": games,
            },
        }
    # Require genuine earlier fold coverage (all folds 1-4 present and common).
    for fold_number in earlier_folds:
        if str(fold_number) not in folds:
            _fail("missing_earlier_fold_coverage",
                  f"{context}: package has no cases for earlier fit fold "
                  f"{fold_number}; folds 5/6/pseudo-folds cannot substitute")
        if require_common_fit_cases and folds[str(fold_number)][
                "commonUsableCases"] < 1:
            _fail("missing_earlier_fold_coverage",
                  f"{context}: earlier fit fold {fold_number} has no common "
                  "usable eligible cases across configured components")
    # Weekly coverage.
    weekly_records = [{
        "caseId": canonical["caseId"],
        "outcomeId": canonical["identity"]["outcomeId"],
        "targetDate": canonical["targetDate"],
        "gameId": canonical["gameId"],
        "playerId": canonical["playerId"],
        "eligible": bool(canonical["outcome"]["eligible"]),
    } for canonical in canonical_cases.values()]
    weekly_coverage = compute_weekly_coverage(weekly_records)
    if strict_weekly and weekly_coverage["distinctWeeks"] < 1:
        _fail("weekly_coverage_mismatch",
              f"{context}: weekly coverage must include at least one week")
    # ------------------------------------------------------------------
    # Optional split manifest contract (A01b) validation.  Real packages have
    # already passed strict corrected-manifest/case-manifest membership
    # validation above; non-real packages retain the lightweight contract.
    split_manifest_summary = None
    case_manifest_summary = None
    split_manifest = package.get("splitManifest")
    if real_binding is not None:
        split_info = real_binding["splitInfo"]
        case_info = real_binding["caseInfo"]
        split_manifest_summary = {
            "splitManifestVersion": split_info["splitManifestVersion"],
            "predeclarationVersion": real_binding[
                "correctedSplitValidation"].get("predeclarationVersion"),
            "releaseGatePolicyVersion": real_binding[
                "correctedSplitValidation"].get("releaseGatePolicyVersion"),
            "releaseGateCriteriaSha256": real_binding[
                "correctedSplitValidation"].get("releaseGateCriteriaSha256"),
            "membershipDeclarationSha256": real_binding[
                "correctedSplitValidation"].get("declarationSha256"),
            "caseWeightPolicy": split_manifest.get("caseWeightPolicy"),
            "manifestSha256": split_info["splitManifestSha256"],
            "canonicalManifestSha256": _sha256_json(split_manifest),
            "correctedDatasetManifestValidated": True,
            "membershipBoundToCaseManifest": True,
            "membershipSha256": _sha256_json(
                split_info["membershipBySplit"]),
        }
        case_manifest_summary = {
            "caseManifestVersion": case_info["caseManifestVersion"],
            "manifestSha256": case_info["caseManifestSha256"],
            "caseCount": case_info["counts"]["caseCount"],
            "outcomeCount": case_info["counts"]["outcomeCount"],
            "counts": copy.deepcopy(case_info["counts"]),
            "caseIdsSha256": _sha256_json(case_info["caseIds"]),
            "membershipSha256": real_binding["caseManifest"].get(
                "membershipSha256"),
            "casesSha256": real_binding["caseManifest"].get("casesSha256"),
            "splitManifestSha256": split_info["splitManifestSha256"],
            "allCasesInputAuthoritative": True,
            "allCasesOriginUniverseEligible": True,
            "membershipBound": True,
        }
    elif split_manifest is not None:
        _mapping(split_manifest, f"{context}: splitManifest")
        version = None
        for key in ("splitManifestVersion", "manifestVersion", "version"):
            if split_manifest.get(key) not in (None, ""):
                version = str(split_manifest[key])
                break
        if version is None:
            _fail("stale_split_manifest",
                  f"{context}: splitManifest requires a version")
        if version != str(mr.CORRECTED_SPLIT_MANIFEST_VERSION):
            _fail("stale_split_manifest",
                  f"{context}: splitManifest version {version!r} is "
                  "incompatible/rejected; requires corrected B05 version "
                  f"{mr.CORRECTED_SPLIT_MANIFEST_VERSION!r} "
                  f"(pit-ml-predeclaration-3); historical Oct 1-Nov 30 "
                  "declaration is preserved for old reports only")
        member_cases = None
        if evidence_is_real:
            member_cases = []
            for case_id, canonical in sorted(canonical_cases.items()):
                anchor_record = canonical.get("anchorRecord") or {}
                anchor_case_obj = canonical.get("anchorCaseObj") or {}
                target_day = canonical["targetDate"]
                member_cases.append({
                    "caseId": case_id,
                    "outcomeId": canonical["identity"]["outcomeId"],
                    "origin": canonical["origin"],
                    "targetDate": target_day,
                    "gameId": canonical["gameId"],
                    "playerId": canonical["playerId"],
                    "split": mr.split_for_corrected_date(target_day),
                    "fold": mr.canonical_fold_for_day(target_day),
                    "inputProvenance": anchor_record.get(
                        "inputProvenance",
                        anchor_case_obj.get("inputProvenance")),
                    "caseUniverse": anchor_record.get(
                        "caseUniverse",
                        anchor_case_obj.get("caseUniverse")),
                })
        try:
            manifest_validation = mr.validate_corrected_split_manifest(
                split_manifest, cases=member_cases,
                require_membership=bool(evidence_is_real),
                require_exact_cases=bool(evidence_is_real),
                context=f"{context} splitManifest")
        except ValueError as error:
            message = str(error)
            code = ("stale_split_manifest"
                    if "version" in message.casefold()
                    or "predeclaration" in message.casefold()
                    else "split_manifest_mismatch")
            _fail(code, f"{context}: {message}")
        for flag in ("outcomeIdsDisjoint", "datesDisjoint"):
            if split_manifest.get(flag) is False:
                _fail("split_manifest_mismatch",
                      f"{context}: splitManifest {flag} must be true")
        split_folds = split_manifest.get("rollingFolds",
                                         split_manifest.get("folds"))
        if isinstance(split_folds, list):
            fold_map = {}
            for item in split_folds:
                if isinstance(item, dict) and item.get("fold") is not None:
                    fold_map[int(item["fold"])] = item
        elif isinstance(split_folds, dict):
            fold_map = {}
            for key, item in split_folds.items():
                if isinstance(item, dict):
                    try:
                        fold_map[int(item.get("fold", key))] = item
                    except (TypeError, ValueError):
                        continue
        else:
            fold_map = None
        if fold_map is not None:
            for fold_number in earlier_folds:
                if fold_number not in fold_map:
                    _fail("split_manifest_mismatch",
                          f"{context}: splitManifest missing earlier fold "
                          f"{fold_number}")
            for fold_number, entry in fold_map.items():
                if str(fold_number) in folds:
                    computed = folds[str(fold_number)]
                    for key, computed_key in (
                            ("distinctGames", "distinctGames"),
                            ("distinctWeeks", "distinctWeeks"),
                            ("caseCount", "caseCount")):
                        if entry.get(key) is not None \
                                and int(entry[key]) != int(computed[computed_key]):
                            _fail("split_manifest_mismatch",
                                  f"{context}: splitManifest fold {fold_number} "
                                  f"{key} disagrees with package coverage")
        split_manifest_summary = {
            "splitManifestVersion": version,
            "predeclarationVersion": manifest_validation.get(
                "predeclarationVersion"),
            "releaseGatePolicyVersion": manifest_validation.get(
                "releaseGatePolicyVersion"),
            "membershipSha256": manifest_validation.get("membershipSha256"),
            "manifestSha256": manifest_validation.get("manifestSha256"),
            "canonicalManifestSha256": _sha256_json(split_manifest),
            "caseWeightPolicy": split_manifest.get("caseWeightPolicy"),
        }
    elif evidence_is_real:
        _fail("stale_split_manifest",
              f"{context}: real evidence requires a validated corrected "
              f"splitManifest {mr.CORRECTED_SPLIT_MANIFEST_VERSION!r} / "
              f"{mr.CORRECTED_PREDECLARATION_VERSION!r} with immutable "
              "case/fold membership binding")
    # ------------------------------------------------------------------
    # Outcome evidence summary and canonical joins/hashes.
    outcome_counts = Counter()
    for canonical in canonical_cases.values():
        info = canonical["outcome"]
        outcome_counts["officialOverrideCases"] += int(info["officialOverride"])
        outcome_counts["verifiedPlayedCases"] += int(info["played"])
        outcome_counts["verifiedDnpCases"] += int(info["dnp"])
        outcome_counts["authoritativeCases"] += int(info["authoritative"])
        outcome_counts["nonPlayedCases"] += int(not info["eligible"])
    join_identities = []
    for case_id in sorted(canonical_cases):
        canonical = canonical_cases[case_id]
        identity_item = {
            "caseId": case_id,
            "outcomeId": canonical["identity"]["outcomeId"],
            "gameId": canonical["gameId"],
            "playerId": canonical["playerId"],
            "origin": canonical["origin"],
            "targetDate": canonical["targetDate"],
            "scoringVersion": target_version,
            "featureVersion": str(mf.FEATURE_VERSION),
            "originVersion": str(replay.ORIGIN_VERSION),
            "leagueId": target_league,
            "caseWeight": canonical["caseWeight"],
            "fold": canonical["foldNumber"],
            "split": canonical["split"],
            "weekBlock": canonical["weekBlock"],
        }
        if real_binding is not None:
            binding = real_case_bindings[case_id]
            identity_item.update({
                "inputProvenanceDigest": binding["provenanceDigest"],
                "caseUniverseDigest": _sha256_json(binding["universe"]),
                "caseUniverseStatus": binding["universeStatus"],
                "sourceObservationDigest": binding["sourceObservationDigest"],
                "featureRowDigest": binding.get("featureRowDigest"),
                "sourceCompletenessDigest": binding.get(
                    "sourceCompletenessDigest"),
                "caseManifestCaseSha256": binding["caseManifestCaseSha256"],
                "outcomeRevisionId": binding["outcomeRevisionId"],
                "outcomeStatus": binding["outcomeStatus"],
                "outcomeRevisionKnownFrom": binding[
                    "outcomeRevisionKnownFrom"],
            })
        join_identities.append(identity_item)
    identity_sha256 = _sha256_json({
        "joinFields": list(CANONICAL_JOIN_FIELDS),
        "cases": join_identities,
    })
    production_real = bool(
        initial_disposition["realModeRequested"] and not structural_mode)
    if production_real:
        conflict_reason = mek.real_mode_conflict_reason(initial_disposition)
        if conflict_reason is not None:
            _fail("synthetic_real_evidence_conflict",
                  f"{context}: {conflict_reason}")
        if not initial_disposition["authoritativeEligible"]:
            codes = list(initial_disposition.get("blockerCodes") or [
                mek.UNVERIFIED_SOURCE_IDENTITY_CODE])
            code = next((item for item in codes if item not in (
                mek.STRUCTURAL_ONLY_CODE,)), codes[0])
            _fail(code,
                  f"{context}: real evidence requires independently verified "
                  "frozen source identity and compatible source/manifest "
                  f"provenance (blockers={codes})",
                  disposition=mek.disposition_summary(initial_disposition))
        if real_binding is None:
            _fail("missing_real_provenance_binding",
                  f"{context}: real evidence requires validated frozen "
                  "split/case manifest provenance binding")
    final_disposition = copy.deepcopy(initial_disposition)
    if structural_mode:
        final_disposition.update({
            "evidenceKind": "contract_fixture",
            "syntheticOnly": True,
            "notRealEvidence": True,
            "fixtureOnly": True,
            "contractFixtureOnly": True,
            "diagnosticOnly": True,
            "structuralValidationOnly": True,
            "authoritativeEligible": False,
            "realEvidenceBound": False,
            "activationAllowed": False,
            "defaultModelUnchanged": True,
        })
    elif production_real:
        final_disposition.update({
            "evidenceKind": "real",
            "syntheticOnly": False,
            "notRealEvidence": False,
            "fixtureOnly": False,
            "contractFixtureOnly": False,
            "diagnosticOnly": False,
            "structuralValidationOnly": False,
            "authoritativeEligible": True,
            "realEvidenceBound": True,
            "activationAllowed": False,
            "defaultModelUnchanged": True,
        })
    else:
        final_disposition.update({
            "evidenceKind": initial_disposition["evidenceKind"],
            "syntheticOnly": bool(
                initial_disposition["syntheticOnly"]
                or package.get("syntheticOnly") is True),
            "notRealEvidence": bool(
                initial_disposition["notRealEvidence"]
                or package.get("notRealEvidence") is True),
            "fixtureOnly": bool(
                initial_disposition["fixtureOnly"]
                or package.get("syntheticOnly") is True
                or package.get("notRealEvidence") is True),
            "diagnosticOnly": True,
            "authoritativeEligible": False,
            "realEvidenceBound": False,
            "activationAllowed": False,
            "defaultModelUnchanged": True,
        })
    final_disposition = mek.disposition_summary(final_disposition)
    manifest_payload = {
        "validatorVersion": EVIDENCE_VALIDATOR_VERSION,
        "contractVersion": EVIDENCE_CONTRACT_VERSION,
        "packageVersion": package_version or EVIDENCE_CONTRACT_VERSION,
        "evidenceKind": final_disposition["evidenceKind"],
        "syntheticOnly": bool(final_disposition["syntheticOnly"]),
        "notRealEvidence": bool(final_disposition["notRealEvidence"]),
        "fixtureOnly": bool(final_disposition["fixtureOnly"]),
        "diagnosticOnly": bool(final_disposition["diagnosticOnly"]),
        "structuralValidationOnly": bool(
            final_disposition["structuralValidationOnly"]),
        "validationMode": validation_mode,
        "realModeRequested": bool(final_disposition["realModeRequested"]),
        "evidenceDisposition": copy.deepcopy(final_disposition),
        "ensembleKind": kind,
        "leagueId": target_league,
        "scoringVersion": target_version,
        "scoringWeights": target_weights,
        "featureVersion": str(mf.FEATURE_VERSION),
        "originVersion": str(replay.ORIGIN_VERSION),
        "baselineComponentId": baseline_id,
        "componentIds": sorted(str(cid) for cid in component_ids),
        "fallbackPolicy": policy,
        "earlierFoldNumbers": list(earlier_folds),
        "components": {
            cid: {
                "componentId": cid,
                "componentVersion": str(bundles[cid].get("componentVersion")),
                "componentRole": bundles[cid].get("componentRole"),
                "outputKinds": component_accounting[cid]["outputKinds"],
                "sourceVersions": bundles[cid].get("sourceVersions") or {},
                "fitManifestHashes": sorted(component_fit_hashes[cid]),
            }
            for cid in sorted(component_ids)
        },
        "weights": {
            "configuredWeights": {key: configured_weights[key]
                                  for key in sorted(configured_weights)},
            "weightsSource": weights_source,
            "manifestSha256": (weights_summary or {}).get("manifestSha256"),
        },
        "calibration": {
            "manifestSha256": (calibration_summary or {}).get("manifestSha256"),
        },
        "cases": [
            {
                "identity": item,
                "evidence": {
                    "resultState": canonical_cases[item["caseId"]]["outcome"]["resultState"],
                    "scoringStatus": canonical_cases[item["caseId"]]["outcome"]["scoringStatus"],
                    "actual": canonical_cases[item["caseId"]]["outcome"]["actual"],
                    "outcomeLine": canonical_cases[item["caseId"]]["outcome"]["outcomeLine"],
                    "evidenceFingerprint": canonical_cases[item["caseId"]]["outcome"].get(
                        "evidenceFingerprint"),
                },
                "components": {
                    cid: {
                        "status": normalized_entries[cid][item["caseId"]].get("status"),
                        "reason": normalized_entries[cid][item["caseId"]].get("reason"),
                        "outputKind": normalized_entries[cid][item["caseId"]].get("outputKind"),
                        "rescored": bool(normalized_entries[cid][item["caseId"]].get("rescored")),
                        "fitManifestHashes": normalized_entries[cid][item["caseId"]].get(
                            "fitManifestHashes", []),
                    }
                    for cid in sorted(component_ids)
                },
                "caseDecision": {
                    "status": case_decisions[item["caseId"]]["status"],
                    "effectiveWeights": case_decisions[item["caseId"]]["effectiveWeights"],
                },
            }
            for item in join_identities
        ],
    }
    if real_binding is not None:
        manifest_payload["realEvidenceBinding"] = {
            "required": bool(production_real),
            "structuralValidationOnly": bool(structural_mode),
            "authoritativeEligible": bool(
                final_disposition["authoritativeEligible"]),
            "splitManifestVersion": split_manifest_summary[
                "splitManifestVersion"],
            "splitManifestSha256": split_manifest_summary["manifestSha256"],
            "caseManifestVersion": case_manifest_summary[
                "caseManifestVersion"],
            "caseManifestSha256": case_manifest_summary["manifestSha256"],
            "caseCount": case_manifest_summary["caseCount"],
            "counts": copy.deepcopy(case_manifest_summary["counts"]),
            "membershipSha256": case_manifest_summary["membershipSha256"],
            "casesSha256": case_manifest_summary["casesSha256"],
            "allCasesInputAuthoritative": True,
            "allCasesOriginUniverseEligible": True,
        }
        for item in manifest_payload["cases"]:
            binding = real_case_bindings[item["identity"]["caseId"]]
            item["evidence"].update({
                "inputProvenanceDigest": binding["provenanceDigest"],
                "caseUniverseDigest": _sha256_json(binding["universe"]),
                "caseUniverseStatus": binding["universeStatus"],
                "sourceObservationDigest": binding["sourceObservationDigest"],
                "featureRowDigest": binding.get("featureRowDigest"),
                "sourceCompletenessDigest": binding.get(
                    "sourceCompletenessDigest"),
                "caseManifestCaseSha256": binding["caseManifestCaseSha256"],
                "outcomeRevisionId": binding["outcomeRevisionId"],
                "outcomeStatus": binding["outcomeStatus"],
                "outcomeRevisionKnownFrom": binding[
                    "outcomeRevisionKnownFrom"],
            })
    manifest_sha256 = _sha256_json(manifest_payload)
    # ------------------------------------------------------------------
    # Representation separation summary.
    rescoreable_ids = [cid for cid in component_ids
                       if component_accounting[cid]["outputKinds"] == ["rescoreable_box"]]
    score_only_ids = [cid for cid in component_ids
                      if component_accounting[cid]["outputKinds"] == ["score_only"]]
    representation = {
        "ensembleKind": kind,
        "scoreOnlyEnsemble": kind == "score_only",
        "rescoreableEnsemble": kind == "rescoreable_box",
        "scoreOnlyComponentIds": score_only_ids,
        "rescoreableComponentIds": rescoreable_ids,
        "allComponentsRescoreable": len(rescoreable_ids) == len(component_ids),
        "scoreOnlyComponentsExposeBoxes": False,
        "componentOutputKinds": {
            cid: component_accounting[cid]["outputKinds"] for cid in component_ids},
        "rescoredComponentCases": {
            cid: int(sum(1 for case_id in canonical_cases
                         if normalized_entries[cid][case_id].get("rescored")))
            for cid in component_ids
        },
    }
    # ------------------------------------------------------------------
    # Build evidence/cohort objects.
    case_evidence = {}
    cohort_cases = []
    ordered_case_ids = sorted(
        canonical_cases,
        key=lambda cid: (
            canonical_cases[cid]["targetDate"],
            canonical_cases[cid]["origin"],
            canonical_cases[cid]["gameId"],
            canonical_cases[cid]["playerId"],
            cid))
    for case_id in ordered_case_ids:
        canonical = canonical_cases[case_id]
        info = canonical["outcome"]
        decision = case_decisions[case_id]
        components_out = {}
        for component_id in component_ids:
            entry = normalized_entries[component_id][case_id]
            parsed_entry = canonical["entries"].get(component_id) or {}
            bundle_meta = bundles[component_id]
            comp_out = {
                "available": bool(entry.get("available")),
                "status": entry.get("status"),
                "reason": entry.get("reason"),
                "explicitFallback": bool(entry.get("explicitFallback")),
                "missing": bool(entry.get("missing")),
                "missingFromBundle": not bool(entry.get("presentInBundle", True)),
                "outputKind": entry.get("outputKind"),
                "componentVersion": str(bundle_meta.get("componentVersion")),
                "componentRole": bundle_meta.get("componentRole"),
                "bundleVersion": bundle_meta.get("bundleVersion"),
                "sourceVersions": copy.deepcopy(
                    bundle_meta.get("sourceVersions") or {}),
                "predictiveArtifactSha256": (
                    parsed_entry.get("predictiveArtifactSha256")
                    or bundle_meta.get("predictiveArtifactSha256")
                    or bundle_meta.get("artifactSha256")),
                "scoreDraws": (np.asarray(entry["scoreDraws"], dtype=float)
                               if entry.get("scoreDraws") is not None else None),
                "boxFields": entry.get("boxFields"),
                "minutesDraws": (np.asarray(entry["minutesDraws"], dtype=float)
                                 if entry.get("minutesDraws") is not None else None),
                "drawCount": int(entry.get("drawCount") or 0),
                "outputScoringVersion": entry.get("outputScoringVersion"),
                "rescored": bool(entry.get("rescored")),
                "seed": entry.get("seed"),
                "trainingCutoff": entry.get("fitInformationCutoff"),
                "predictionTrainingCutoff": entry.get("outputScoringVersion"),
                "fallbackMetadata": copy.deepcopy(entry.get("fallbackMetadata")),
                "delegatedToReleased": bool(entry.get("delegatedToReleased")),
                "independentEvidence": bool(entry.get("independentEvidence")),
                "officialStatusZero": bool(entry.get("officialStatusZero")),
                "missingFeatureReasons": list(entry.get("missingFeatureReasons") or []),
                "fitManifestHashes": list(entry.get("fitManifestHashes") or []),
                "fitManifestSummaries": copy.deepcopy(
                    entry.get("fitManifestSummaries") or []),
                "fitInputs": copy.deepcopy(entry.get("fitInputs") or []),
                "fitMaxInputAvailability": entry.get(
                    "fitMaxInputAvailability"),
                "fitMaxInputAvailabilitySource": entry.get(
                    "fitMaxInputAvailabilitySource"),
                "fitMaxInputAvailabilityEvidenceQuality": entry.get(
                    "fitMaxInputAvailabilityEvidenceQuality"),
                "fitManifestAuthoritative": bool(
                    entry.get("fitManifestAuthoritative")),
            }
            components_out[component_id] = comp_out
        component_cutoffs = {
            cid: components_out[cid].get("trainingCutoff") for cid in component_ids}
        case_training_cutoff = (
            max((value for value in component_cutoffs.values() if value),
                key=replay.parse_timestamp, default=None))
        cohort_case = {
            "caseId": case_id,
            "outcomeId": canonical["identity"]["outcomeId"],
            "gameId": canonical["gameId"],
            "playerId": canonical["playerId"],
            "targetDate": canonical["targetDate"],
            "origin": canonical["origin"],
            "featureVersion": str(mf.FEATURE_VERSION),
            "originVersion": str(replay.ORIGIN_VERSION),
            "leagueId": target_league,
            "scoringVersion": target_version,
            "scoringWeights": dict(target_weights),
            "caseWeight": float(canonical["caseWeight"]),
            "split": canonical["split"],
            "fold": canonical["foldNumber"],
            "trainingCutoff": case_training_cutoff,
            "actual": info["actual"],
            "playedVerified": bool(info["played"]),
            "officialZeroOverride": bool(info["officialOverride"]),
            "playedEligible": bool(info["eligible"]),
            "ineligibleReason": (
                None if info["eligible"] else
                ("outcome_verified_dnp" if info["dnp"] else "outcome_not_played")),
            "outcomeLine": (copy.deepcopy(info["outcomeLine"])
                            if info["outcomeLine"] is not None else None),
            "strata": case_strata[case_id],
            "weekBlock": canonical["weekBlock"],
            "inputProvenance": copy.deepcopy(canonical.get("inputProvenance")),
            "caseUniverse": copy.deepcopy(canonical.get("caseUniverse")),
            "pointInTime": copy.deepcopy(canonical.get("pointInTime")),
            "components": components_out,
            "caseDecision": {
                "status": decision["status"],
                "eligible": decision["eligible"],
                "scored": decision["scored"],
                "effectiveWeights": decision["effectiveWeights"],
                "effectiveWeightSumValid": decision["effectiveWeightSumValid"],
            },
            "outcomeEvidence": {
                "resultState": info["resultState"],
                "scoringStatus": info["scoringStatus"],
                "gradeAvailability": info["gradeAvailability"],
                "authoritative": info["authoritative"],
                "evidenceFingerprint": info.get("evidenceFingerprint"),
                "revisionId": info.get("revisionId"),
                "revisionSource": info.get("revisionSource"),
                "observedAvailableAt": info.get("observedAvailableAt"),
                "observations": copy.deepcopy(info.get("observations") or []),
                "dateOnly": bool(info.get("observationDateOnly")),
                "evidenceQuality": info.get("evidenceQuality"),
                "declaredAuthoritative": info.get("declaredAuthoritative"),
                "diagnosticOnly": bool(info.get("revisionDiagnosticOnly")),
                "revisionAuthoritative": bool(info.get("revisionAuthoritative")),
                "revisionProvenance": copy.deepcopy(
                    info.get("revisionProvenance")),
            },
        }
        if real_binding is not None:
            binding = real_case_bindings[case_id]
            cohort_case.update({
                "inputProvenanceDigest": binding["provenanceDigest"],
                "inputProvenance": copy.deepcopy(binding["provenance"]),
                "caseUniverse": copy.deepcopy(binding["universe"]),
                "caseUniverseStatus": binding["universeStatus"],
                "sourceObservations": copy.deepcopy(
                    binding["sourceObservations"]),
                "sourceObservationDigest": binding["sourceObservationDigest"],
                "features": copy.deepcopy(binding.get("features")),
                "missingness": copy.deepcopy(binding.get("missingness")),
                "missingnessFlags": copy.deepcopy(
                    binding.get("missingnessFlags")),
                "featureRowDigest": binding.get("featureRowDigest"),
                "featureRow": copy.deepcopy(binding.get("featureRow")),
                "sourceCompletenessDigest": binding.get(
                    "sourceCompletenessDigest"),
                "sourceRequirementContractVersion": (
                    mf.SOURCE_REQUIREMENT_CONTRACT_VERSION),
                "caseFeatureRowContractVersion": mf.CASE_FEATURE_ROW_VERSION,
                "authoritativeEligible": True,
                "caseManifestCaseSha256": binding["caseManifestCaseSha256"],
                "outcomeRevisionId": binding["outcomeRevisionId"],
                "outcomeStatus": binding["outcomeStatus"],
                "outcomeRevisionKnownFrom": binding[
                    "outcomeRevisionKnownFrom"],
            })
        cohort_cases.append(cohort_case)
        case_evidence[case_id] = {
            "caseId": case_id,
            "outcomeId": canonical["identity"]["outcomeId"],
            "origin": canonical["origin"],
            "targetDate": canonical["targetDate"],
            "gameId": canonical["gameId"],
            "playerId": canonical["playerId"],
            "caseWeight": canonical["caseWeight"],
            "fold": canonical["foldNumber"],
            "split": canonical["split"],
            "weekBlock": canonical["weekBlock"],
            "inputProvenanceDigest": (
                _sha256_json(canonical["inputProvenance"])
                if isinstance(canonical.get("inputProvenance"), dict) else None),
            "inputProvenanceAuthoritative": bool(
                (canonical.get("inputProvenance") or {}).get("authoritative")
                if isinstance(canonical.get("inputProvenance"), dict) else False),
            "caseUniverseEligible": bool(
                (canonical.get("caseUniverse") or {}).get(
                    "authoritativeActivationEligible")
                if isinstance(canonical.get("caseUniverse"), dict) else False),
            "outcomeEvidence": copy.deepcopy(cohort_case["outcomeEvidence"]),
            "actual": info["actual"],
            "playedEligible": bool(info["eligible"]),
            "officialZeroOverride": bool(info["officialOverride"]),
            "componentEvidence": {
                cid: {
                    "status": components_out[cid]["status"],
                    "reason": components_out[cid]["reason"],
                    "outputKind": components_out[cid]["outputKind"],
                    "drawCount": components_out[cid]["drawCount"],
                    "rescored": components_out[cid]["rescored"],
                    "explicitFallback": components_out[cid]["explicitFallback"],
                    "delegatedToReleased": components_out[cid]["delegatedToReleased"],
                    "independentEvidence": components_out[cid]["independentEvidence"],
                    "officialStatusZero": components_out[cid]["officialStatusZero"],
                    "missingFromBundle": components_out[cid]["missingFromBundle"],
                    "fitManifestHashes": components_out[cid]["fitManifestHashes"],
                    "componentVersion": components_out[cid]["componentVersion"],
                    "fitInformationCutoff": components_out[cid]["trainingCutoff"],
                }
                for cid in component_ids
            },
            "caseDecision": copy.deepcopy(cohort_case["caseDecision"]),
            "strata": case_strata[case_id],
            "effectiveWeights": decision["effectiveWeights"],
            "effectiveWeightSum": decision["effectiveWeightSum"],
        }
        if real_binding is not None:
            binding = real_case_bindings[case_id]
            case_evidence[case_id].update({
                "inputProvenanceDigest": binding["provenanceDigest"],
                "caseUniverseDigest": _sha256_json(binding["universe"]),
                "caseUniverseStatus": binding["universeStatus"],
                "sourceObservationDigest": binding["sourceObservationDigest"],
                "featureRowDigest": binding.get("featureRowDigest"),
                "sourceCompletenessDigest": binding.get(
                    "sourceCompletenessDigest"),
                "sourceRequirementContractVersion": (
                    mf.SOURCE_REQUIREMENT_CONTRACT_VERSION),
                "caseManifestCaseSha256": binding["caseManifestCaseSha256"],
                "outcomeRevisionId": binding["outcomeRevisionId"],
                "outcomeStatus": binding["outcomeStatus"],
                "outcomeRevisionKnownFrom": binding[
                    "outcomeRevisionKnownFrom"],
            })
    component_metadata = {}
    for component_id in component_ids:
        bundle = bundles[component_id]
        component_metadata[component_id] = {
            "componentId": component_id,
            "componentVersion": str(bundle.get("componentVersion")),
            "componentRole": bundle.get("componentRole"),
            "outputKind": (component_accounting[component_id]["outputKinds"][0]
                           if len(component_accounting[component_id]["outputKinds"]) == 1
                           else None),
            "outputKinds": component_accounting[component_id]["outputKinds"],
            "scoringVersion": target_version,
            "trainingCutoff": component_accounting[component_id][
                "fitInformationCutoffMax"],
            "fitManifestHashes": component_accounting[component_id][
                "fitManifestHashes"],
            "sourceVersions": copy.deepcopy(bundle.get("sourceVersions") or {}),
            "provenance": copy.deepcopy(bundle.get("provenance") or {}),
            "caseCount": len(bundles[component_id].get("cases")
                             or bundles[component_id].get("predictions")),
            "usableCases": int(component_accounting[component_id]["usableCases"]),
            "fallbackCases": int(component_accounting[component_id]["fallbackCases"]),
            "officialStatusZeroCases": int(
                component_accounting[component_id]["officialStatusZeroCases"]),
            "excludedCases": int(component_accounting[component_id]["excludedCases"]),
            "missingCases": int(component_accounting[component_id]["missingCases"]),
        }
    cohort_counts = {
        "matchedCases": len(cohort_cases),
        "eligiblePlayedCases": len(eligible_ids),
        "ineligibleCases": len(cohort_cases) - len(eligible_ids),
        "distinctEligibleOutcomes": len(distinct_eligible_outcomes),
        "distinctEligibleWeeks": len(distinct_eligible_weeks),
        "distinctEligibleGames": len(distinct_eligible_games),
        "officialZeroOverrideCases": len(official_case_ids),
        "componentAvailableCases": {
            cid: int(component_accounting[cid]["usableCases"]
                     + component_accounting[cid]["fallbackCases"]
                     + component_accounting[cid]["officialStatusZeroCases"])
            for cid in component_ids},
        "componentStatusCounts": {
            f"{cid}:{status}": int(count)
            for cid in component_ids
            for status, count in sorted(component_accounting[cid]["statusCounts"].items())},
        "explicitFallbackCases": {
            cid: int(component_accounting[cid]["fallbackCases"])
            for cid in component_ids},
    }
    cohort = {
        "cohortVersion": getattr(me, "ENSEMBLE_INPUT_CONTRACT_VERSION",
                                 EVIDENCE_CONTRACT_VERSION),
        "evidenceValidatorVersion": EVIDENCE_VALIDATOR_VERSION,
        "ensembleKind": kind,
        "leagueId": target_league,
        "scoringVersion": target_version,
        "scoringWeights": dict(target_weights),
        "baselineComponentId": baseline_id,
        "components": component_metadata,
        "componentIds": list(component_ids),
        "cases": cohort_cases,
        "eligibleCases": [case for case in cohort_cases if case["playedEligible"]],
        "counts": cohort_counts,
        "coverage": copy.deepcopy(coverage),
        "caseDecisions": {
            case_id: {
                "status": item["status"], "eligible": item["eligible"],
                "scored": item["scored"],
                "effectiveWeights": item["effectiveWeights"],
            }
            for case_id, item in sorted(case_decisions.items())
        },
        "caseWeights": {
            canonical["caseId"]: canonical["caseWeight"]
            for canonical in canonical_cases.values()
        },
    }
    component_accounting_json = {
        cid: {
            key: (dict(sorted(value.items())) if isinstance(value, Counter)
                  else value)
            for key, value in account.items()
        }
        for cid, account in component_accounting.items()
    }
    identity_summary = {
        "joinFields": list(CANONICAL_JOIN_FIELDS),
        "caseCount": len(join_identities),
        "identitySha256": identity_sha256,
        "manifestSha256": manifest_sha256,
        "canonicalJson": "sort_keys=true,separators=(',',':'),allow_nan=false",
    }
    summary = {
        "validatorVersion": EVIDENCE_VALIDATOR_VERSION,
        "contractVersion": EVIDENCE_CONTRACT_VERSION,
        "packageVersion": package_version or EVIDENCE_CONTRACT_VERSION,
        "evidenceKind": final_disposition["evidenceKind"],
        "declaredEvidenceKind": final_disposition["declaredEvidenceKind"],
        "requestedEvidenceKind": final_disposition["requestedEvidenceKind"],
        "syntheticOnly": bool(final_disposition["syntheticOnly"]),
        "notRealEvidence": bool(final_disposition["notRealEvidence"]),
        "fixtureOnly": bool(final_disposition["fixtureOnly"]),
        "contractFixtureOnly": bool(final_disposition["contractFixtureOnly"]),
        "diagnosticOnly": bool(final_disposition["diagnosticOnly"]),
        "structuralValidationOnly": bool(
            final_disposition["structuralValidationOnly"]),
        "validationMode": validation_mode,
        "realModeRequested": bool(final_disposition["realModeRequested"]),
        "sourceIdentityVerified": bool(
            final_disposition["sourceIdentityVerified"]),
        "evidenceDisposition": copy.deepcopy(final_disposition),
        "blockerCodes": list(final_disposition["blockerCodes"]),
        "markers": list(final_disposition["markers"]),
        "activationStatus": "experimental_not_activated",
        "activationAllowed": False,
        "defaultModelUnchanged": True,
        "ensembleKind": kind,
        "leagueId": target_league,
        "scoringVersion": target_version,
        "scoringWeights": target_weights,
        "featureVersion": str(mf.FEATURE_VERSION),
        "originVersion": str(replay.ORIGIN_VERSION),
        "baselineComponentId": baseline_id,
        "componentIds": sorted(str(cid) for cid in component_ids),
        "fallbackPolicy": policy,
        "earlierFoldNumbers": list(earlier_folds),
        "representation": representation,
        "identity": identity_summary,
        "components": component_metadata,
        "componentAccounting": component_accounting_json,
        "caseAccounting": case_accounting,
        "coverage": copy.deepcopy(coverage),
        "fallbackAccounting": fallback_accounting,
        "missing": missing_summary,
        "effectiveWeights": effective_weight_summary,
        "weightsArtifact": weights_summary,
        "calibration": calibration_summary,
        "outcomeEvidence": {
            "counts": dict(sorted(outcome_counts.items())),
            "byCase": {
                case_id: {
                    "resultState": info["resultState"],
                    "scoringStatus": info["scoringStatus"],
                    "gradeAvailability": info["gradeAvailability"],
                    "authoritative": info["authoritative"],
                    "played": info["played"],
                    "dnp": info["dnp"],
                    "officialOverride": info["officialOverride"],
                    "evidenceFingerprint": info.get("evidenceFingerprint"),
                }
                for case_id, info in sorted(outcome_evidence.items())
            },
        },
        "folds": folds,
        "foldsBeforeFitting": {
            fold_id: item["beforeFitting"] for fold_id, item in sorted(folds.items())},
        "weeklyCoverage": weekly_coverage,
        "splitManifest": split_manifest_summary,
        "caseManifest": case_manifest_summary,
        "diagnosticFixturePath": not bool(
            final_disposition["authoritativeEligible"]),
        "realEvidenceBound": bool(final_disposition["realEvidenceBound"]),
        "realEvidenceBindingRequired": bool(
            production_real and not structural_mode),
        "authoritativeEligible": bool(
            final_disposition["authoritativeEligible"]),
        "cases": case_evidence,
        "canonicalJoins": join_identities,
    }
    validated = {
        **summary,
        "cohort": cohort,
        "caseEvidence": case_evidence,
        "normalizedEntries": normalized_entries,
        "canonicalCases": {
            case_id: {
                "identity": canonical["identity"],
                "caseWeight": canonical["caseWeight"],
                "fold": canonical["fold"],
                "foldNumber": canonical["foldNumber"],
                "split": canonical["split"],
                "weekBlock": canonical["weekBlock"],
                "targetDate": canonical["targetDate"],
                "origin": canonical["origin"],
                "gameId": canonical["gameId"],
                "playerId": canonical["playerId"],
                "outcome": canonical["outcome"],
                **({
                    "inputProvenance": copy.deepcopy(
                        real_case_bindings[case_id]["provenance"]),
                    "inputProvenanceDigest": real_case_bindings[case_id][
                        "provenanceDigest"],
                    "caseUniverse": copy.deepcopy(
                        real_case_bindings[case_id]["universe"]),
                    "sourceObservationDigest": real_case_bindings[case_id][
                        "sourceObservationDigest"],
                    "caseManifestCaseSha256": real_case_bindings[case_id][
                        "caseManifestCaseSha256"],
                } if real_binding is not None else {}),
            }
            for case_id, canonical in canonical_cases.items()
        },
        "caseManifest": (
            copy.deepcopy(real_binding["caseManifest"])
            if real_binding is not None else None),
        "splitManifestValidated": (
            copy.deepcopy(real_binding["splitManifest"])
            if real_binding is not None else None),
        "summary": summary,
    }
    return validated


# ---------------------------------------------------------------------------
# Loader and compact helpers

def load_ensemble_package(path, **kwargs):
    """Load and strictly validate a JSON (or gzip JSON) ensemble package."""
    path = Path(path)
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    try:
        package = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        _fail("invalid_package", f"ensemble package is not valid JSON: {error}")
    validated = validate_ensemble_package(package, **kwargs)
    validated["source"] = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
    return validated


def compact_evidence_summary(validated):
    """Return a JSON-safe compact summary with no raw predictive draws."""
    summary = validated.get("summary")
    if summary is None:
        summary = {key: value for key, value in validated.items()
                   if key not in ("cohort", "normalizedEntries", "canonicalCases")}
    return _json_safe(copy.deepcopy(summary))


def package_identity(validated):
    """Return the deterministic canonical join identity and manifest hashes."""
    identity = validated.get("identity") or {}
    return {
        "joinFields": list(CANONICAL_JOIN_FIELDS),
        "identitySha256": identity.get("identitySha256"),
        "manifestSha256": identity.get("manifestSha256"),
    }


def validate_ensemble_weight_artifact(artifact, cases_or_cohort, *,
                                      component_ids,
                                      scoring_version, scoring_weights,
                                      baseline_component_id=None,
                                      evaluation_origin=None,
                                      evaluation_target_date=None,
                                      evaluated_outcome_ids=None,
                                      require_fit_evidence=True,
                                      require_authoritative=False,
                                      validation_mode="production",
                                      source_verifier=None,
                                      context="ensemble weight artifact"):
    """Standalone validation of a weight artifact against evaluation cases.

    A10b can call this directly for weight/calibration artifacts produced after
    package validation.  ``evaluation_origin`` defaults to the earliest origin
    in ``cases_or_cohort``; ``evaluated_outcome_ids`` defaults to all outcome
    IDs in those cases.  ``cases_or_cohort`` may be a validated cohort mapping
    or an iterable of case mappings.
    """
    from . import ml_evidence_kind as mek
    if validation_mode not in mek.VALIDATION_MODES:
        _fail("invalid_package",
              f"{context}: unsupported validation_mode {validation_mode!r}")
    if isinstance(cases_or_cohort, dict):
        cases = list(cases_or_cohort.get("cases") or [])
    else:
        cases = list(cases_or_cohort or [])
    cases = [case for case in cases if isinstance(case, dict)]
    if not cases:
        _fail("invalid_package", f"{context}: evaluation cases are required")
    structural_mode = (
        validation_mode == mek.CONTRACT_FIXTURE_VALIDATION_MODE)
    artifact_requested = artifact.get("evidenceKind") if isinstance(
        artifact, dict) else None
    requested_kind = (
        "real" if (require_authoritative
                   or mek.is_real_evidence_kind(artifact_requested))
        else (artifact_requested or "unspecified"))
    initial_disposition = mek.inspect_evidence(
        {"artifact": artifact, "evaluationCases": cases},
        requested_evidence_kind=requested_kind, context=context,
        root_label="artifact", validation_mode=validation_mode,
        source_verifier=source_verifier)
    if initial_disposition["realModeRequested"] and not structural_mode:
        conflict_reason = mek.real_mode_conflict_reason(initial_disposition)
        if conflict_reason is not None:
            _fail("synthetic_real_evidence_conflict",
                  f"{context}: {conflict_reason}")
    require_authoritative = bool(require_authoritative)
    manifest_require_authoritative = bool(
        require_authoritative and not structural_mode)
    scored_cases = [
        case for case in cases
        if str(case.get("split") or "") in (
            "development", "confirmation", "untouched_holdout",
            "reserved_diagnostic")]
    if scored_cases:
        cases = scored_cases
    if evaluation_origin is None:
        evaluation_origin = min(
            (replay.canonical_origin(case["origin"], context="case origin")
             for case in cases if case.get("origin")),
            key=replay.parse_timestamp, default=None)
    if evaluation_origin is None:
        _fail("missing_origin", f"{context}: evaluation origin is required")
    evaluation_origin = replay.canonical_origin(
        evaluation_origin, context="evaluation origin")
    if evaluation_target_date is None:
        targets = [str(case.get("targetDate"))[:10]
                   for case in cases if case.get("targetDate")]
        evaluation_target_date = min(targets) if targets else None
    if evaluated_outcome_ids is None:
        evaluated_outcome_ids = sorted({
            str(case.get("outcomeId")) for case in cases
            if case.get("outcomeId") not in (None, "")})
    weights = _extract_weights_mapping(artifact, component_ids)
    _mapping(artifact, f"{context}: artifact")
    _check_artifact_version_fields(artifact, context)
    if artifact.get("weightMetadataVersion") not in (None, ""):
        _legacy_or_stale_version(
            artifact["weightMetadataVersion"], me.WEIGHT_METADATA_VERSION,
            f"{context} weightMetadataVersion")
    if artifact.get("ensembleVersion") not in (None, "") \
            and str(artifact["ensembleVersion"]) != str(me.ENSEMBLE_VERSION):
        _legacy_or_stale_version(
            artifact["ensembleVersion"], me.ENSEMBLE_VERSION,
            f"{context} ensembleVersion")
    if artifact.get("scoringVersion") not in (None, "") \
            and str(artifact["scoringVersion"]) != str(scoring_version):
        _fail("incompatible_scoring",
              f"{context}: scoringVersion disagrees with target")
    if artifact.get("scoringWeights") is not None:
        try:
            recorded = {str(k): float(v) for k, v in dict(
                artifact["scoringWeights"]).items()}
        except (TypeError, ValueError):
            _fail("incompatible_scoring", f"{context}: scoringWeights invalid")
        if recorded != {str(k): float(v) for k, v in dict(scoring_weights).items()}:
            _fail("incompatible_scoring",
                  f"{context}: scoringWeights disagree with target")
    artifact_components = artifact.get("componentIds")
    if artifact_components is not None and list(map(str, artifact_components)) \
            != list(map(str, component_ids)):
        _fail("weight_component_mismatch",
              f"{context}: componentIds disagree with package componentIds")
    if artifact.get("baselineComponentId") not in (None, "") \
            and baseline_component_id not in (None, "") \
            and str(artifact["baselineComponentId"]) != str(baseline_component_id):
        _fail("weight_component_mismatch",
              f"{context}: baselineComponentId disagrees")
    fit_manifest = artifact.get("fitManifest")
    if not isinstance(fit_manifest, dict):
        if require_fit_evidence:
            _fail("missing_weight_fit_evidence",
                  f"{context}: fitManifest is required")
        fit_validated = None
    else:
        fit_validated = _validate_distinct_artifact_manifest(
            fit_manifest, origin=evaluation_origin,
            evaluated_outcome_ids=evaluated_outcome_ids,
            require_authoritative=manifest_require_authoritative,
            context=context,
            code_cutoff="weight_artifact_after_origin",
            code_overlap="same_block_fit",
            required_roles=("ensemble_weights",),
            top_level_cutoff=artifact.get("trainingCutoff",
                                          artifact.get("fitInformationCutoff")),
            top_level_cutoffs=artifact.get("artifactCutoffs"),
            top_level_training_ids=artifact.get("trainingOutcomeIds"),
            fit_target_date_max=artifact.get(
                "targetDateMax",
                (fit_manifest.get("trainingOutcomeDateRange") or {}).get("to")
                if isinstance(fit_manifest.get("trainingOutcomeDateRange"), dict)
                else None),
            earliest_evaluation_target=evaluation_target_date)
    try:
        ledger_validation = mfl.validate_fit_artifact_ledger(
            artifact, role="ensemble_weights", cases_or_cohort=cases,
            evaluated_outcome_ids=evaluated_outcome_ids,
            earliest_eval_origin=evaluation_origin,
            earliest_eval_target=evaluation_target_date,
            require_authoritative=bool(require_authoritative),
            validation_mode=validation_mode,
            source_verifier=source_verifier,
            component_ids=component_ids,
            fit_manifest=fit_manifest,
            fit_validated=fit_validated,
            context=context)
    except mfl.FitLedgerError as error:
        _fail(error.code, error.message, **error.details)
    production_real = bool(
        initial_disposition["realModeRequested"] and not structural_mode)
    if production_real:
        if not initial_disposition["authoritativeEligible"]:
            codes = list(initial_disposition.get("blockerCodes") or [
                mek.UNVERIFIED_SOURCE_IDENTITY_CODE])
            _fail(codes[0],
                  f"{context}: real evidence artifact requires independently "
                  "verified frozen source identity and compatible "
                  f"source/manifest provenance (blockers={codes})")
        disposition = dict(initial_disposition)
        disposition.update({
            "evidenceKind": "real", "syntheticOnly": False,
            "notRealEvidence": False, "fixtureOnly": False,
            "diagnosticOnly": False, "structuralValidationOnly": False,
            "authoritativeEligible": True, "realEvidenceBound": True,
            "activationAllowed": False,
        })
    elif structural_mode:
        disposition = dict(initial_disposition)
        disposition.update({
            "evidenceKind": "contract_fixture", "syntheticOnly": True,
            "notRealEvidence": True, "fixtureOnly": True,
            "contractFixtureOnly": True, "diagnosticOnly": True,
            "structuralValidationOnly": True,
            "authoritativeEligible": False, "realEvidenceBound": False,
            "activationAllowed": False,
        })
    else:
        disposition = dict(initial_disposition)
        disposition.update({
            "diagnosticOnly": True, "authoritativeEligible": False,
            "realEvidenceBound": False, "activationAllowed": False,
        })
    disposition = mek.disposition_summary(disposition)
    return {
        "valid": True,
        "evidenceKind": disposition["evidenceKind"],
        "syntheticOnly": bool(disposition["syntheticOnly"]),
        "diagnosticOnly": bool(disposition["diagnosticOnly"]),
        "structuralValidationOnly": bool(
            disposition["structuralValidationOnly"]),
        "authoritativeEligible": bool(
            disposition["authoritativeEligible"]),
        "realEvidenceBound": bool(disposition["realEvidenceBound"]),
        "activationAllowed": False,
        "evidenceDisposition": copy.deepcopy(disposition),
        "blockerCodes": list(disposition["blockerCodes"]),
        "markers": list(disposition["markers"]),
        "weights": weights,
        "componentIds": list(component_ids),
        "weightsSource": "fit_manifest_weight_artifact" if fit_validated else "configured",
        "fitManifestSha256": _sha256_json(fit_validated) if fit_validated else None,
        "fitInformationCutoff": (fit_validated or {}).get("fitInformationCutoff"),
        "evaluationOrigin": evaluation_origin,
        "precedesEarliestEvaluationOrigin": bool(
            fit_validated is None or replay.cutoff_precedes_origin(
                fit_validated["fitInformationCutoff"], evaluation_origin,
                label="fitInformationCutoff")),
        "fitLedgerPresent": bool(ledger_validation.get("ledgerPresent")),
        "fitLedgerValidated": bool(ledger_validation.get("ledgerValidated")),
        "fitLedgerSha256": ledger_validation.get("fitLedgerSha256"),
        "fitLedgerInputDigest": ledger_validation.get("fitLedgerInputDigest"),
        "fitLedgerAuthoritative": bool(ledger_validation.get("authoritative")),
        "fitLedgerDiagnosticOnly": bool(
            ledger_validation.get("diagnosticOnly")),
        "fitLedgerMaxInputAvailability": ledger_validation.get(
            "maxInputAvailability"),
        "manifestSha256": _sha256_json({
            "weights": {key: weights[key] for key in sorted(weights)},
            "fitManifestSha256": _sha256_json(fit_validated) if fit_validated else None,
            "fitLedgerSha256": ledger_validation.get("fitLedgerSha256"),
        }),
    }


__all__ = [
    "EVIDENCE_VALIDATOR_VERSION", "EVIDENCE_CONTRACT_VERSION",
    "SUPPORTED_PACKAGE_VERSIONS", "CANONICAL_JOIN_FIELDS",
    "REJECTION_REASONS", "EnsembleEvidenceError",
    "build_synthetic_evidence_package", "compute_weekly_coverage",
    "validate_ensemble_package", "validate_ensemble_weight_artifact",
    "load_ensemble_package", "compact_evidence_summary", "package_identity",
]
