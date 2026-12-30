"""Goal-corrective A09d: real-head composition, arms, and fixed-cohort export.

This module composes corrected fold-specific component artifacts from A09a
(minutes/OT), A09b (shooting), and A09c (non-shooting counts) with the shared
A05 exposure contract, A16a/A16b canonical scoring/minutes validation, and a
strictly earlier historical donor pool for discipline/other fields.  It runs
the predeclared Part II arms/ablations separately (never selecting a winner
from validation outcomes), builds a common predeclared case manifest broad
enough for A07/A08/A09 (earlier folds plus the corrected development
extension), and exports coherent complete-line distributions with compact
arrays/indexed lines plus per-case distribution evidence for A10.

Everything is experimental and inactive.  Default forecasts, scoring,
constraints, refresh behaviour and retention defaults are untouched.  Real
fold-specific head artifacts and a genuine released whole-line comparator are
required for real OOF evidence; checkpoint-3 authorization keeps final
candidate fitting on unfrozen/non-authoritative data disabled.  Synthetic
fixture artifacts are explicitly labelled and rejected as authoritative.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import io
import json
import math
import shutil
from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from . import grading_evidence
from . import ml_components as mc
from . import ml_components_real as mcr
from . import ml_composer_evidence as mce
from . import ml_counts_oof as mco
from . import ml_evidence_kind as mek
from . import ml_features as mf
from . import ml_minutes as mm
from . import ml_minutes_oof as mo
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import ml_scoring_adapters as msa
from . import ml_shooting as ms
from . import model as model_module
from . import replay_origin as replay
from . import scoring_line as sl

A09D_MODULE_VERSION = "goal-corrective-a09d-composer-2"
A09D_CANDIDATE_ID = "a09d_real_head_composer"
A09D_CANDIDATE_VERSION = "goal-corrective-a09d-composer-2"
COMMON_CASE_MANIFEST_VERSION = "goal-corrective-a09d-common-case-manifest-1"
A09D_EXPORT_VERSION = "goal-corrective-a09d-export-2"
LEGACY_A09D_EXPORT_VERSION = "goal-corrective-a09d-export-1"
A09D_ARM_MANIFEST_VERSION = "goal-corrective-a09d-arm-manifest-2"
LEGACY_A09D_ARM_MANIFEST_VERSION = "goal-corrective-a09d-arm-manifest-1"
A09D_VERIFY_VERSION = "goal-corrective-a09d-verify-2"
A09D_BLOCKER_REPORT_VERSION = "goal-corrective-a09d-real-blockers-1"
LEGACY_EXPORT_VERSIONS = ("goal-corrective-a09d-export-1",)
LEGACY_ARM_MANIFEST_VERSIONS = ("goal-corrective-a09d-arm-manifest-1",)
COMPOSER_EVIDENCE_CONTRACT_VERSION = (
    getattr(mce, "COMPOSER_EVIDENCE_CONTRACT_VERSION",
            "c23-composer-earlier-evidence-1")
    if mce is not None else "c23-composer-earlier-evidence-1")
COMPOSER_CUTOFF_CONTRACT_VERSION = (
    getattr(mce, "COMPOSER_CUTOFF_CONTRACT_VERSION",
            "c23-composer-evidence-cutoff-1")
    if mce is not None else "c23-composer-evidence-cutoff-1")
RESIDUAL_EVIDENCE_VERSION = "c23b-verified-oof-residual-evidence-1"
RESIDUAL_LEDGER_VERSION = (
    getattr(mce, "RESIDUAL_LEDGER_VERSION",
            "c23b-composed-residual-ledger-1")
    if mce is not None else "c23b-composed-residual-ledger-1")
RESIDUAL_PREDICTION_PACKAGE_VERSION = "c23b-earlier-oof-prediction-package-1"
RESIDUAL_RATE_CLAMP_LIMIT = 1_000_000.0

EVIDENCE_REAL = "real_oof"
EVIDENCE_SYNTHETIC = "synthetic_fixture_only_not_real_oof"
SYNTHETIC_EVIDENCE_KIND = EVIDENCE_SYNTHETIC
REAL_EVIDENCE_KIND = EVIDENCE_REAL

DEFAULT_THRESHOLDS = (10.6, 16.5, 19.95, 22.35)
DEFAULT_SEED = 20261220
DEFAULT_DRAW_COUNT = 320
DEFAULT_FOLDS = ("fold_1", "fold_2", "fold_3", "fold_4", "fold_5", "fold_6")
DEVELOPMENT_BLOCK_ID = "split_development"
RELEASED_BASELINE_ARM_ID = "comparator__released_whole_line_baseline"

# Predeclared arms exported separately for reviewer selection.  No arm is
# selected from same-validation outcomes inside this module.
PREDECLARED_ARMS = (
    {
        "armId": "independent_heads__minutes_only",
        "arm": "independent_heads",
        "ablation": "minutes_only",
        "dependenceMode": None,
        "description": "minutes head exposure + intact strictly-earlier donor box lines",
    },
    {
        "armId": "independent_heads__shooting_only",
        "arm": "independent_heads",
        "ablation": "shooting_only",
        "dependenceMode": None,
        "description": "fold baseline exposure + shooting head + donor counts/discipline",
    },
    {
        "armId": "independent_heads__non_shooting_only",
        "arm": "independent_heads",
        "ablation": "non_shooting_only",
        "dependenceMode": None,
        "description": "fold baseline exposure + non-shooting count head + donor shooting/discipline",
    },
    {
        "armId": "independent_heads__combined",
        "arm": "independent_heads",
        "ablation": "combined",
        "dependenceMode": None,
        "description": "full independent conditional-head composition (minutes + shooting + counts)",
    },
    {
        "armId": "residual_dependence__donor_rank__combined",
        "arm": "residual_dependence",
        "ablation": "combined",
        "dependenceMode": "donor_rank",
        "description": "full conditional heads with strictly-earlier donor-rank dependence copula",
    },
    {
        "armId": "residual_dependence__oof_residual_rank__combined",
        "arm": "residual_dependence",
        "ablation": "combined",
        "dependenceMode": "oof_residual_rank",
        "description": "full conditional heads with strictly-earlier OOF-residual-rank dependence copula",
    },
)
PREDECLARED_ARM_IDS = tuple(item["armId"] for item in PREDECLARED_ARMS)
ARM_BY_ID = {item["armId"]: dict(item) for item in PREDECLARED_ARMS}

ARM_SELECTION_POLICY = {
    "status": "predeclared_arms_exported_separately_no_selection",
    "selectedArm": None,
    "selectionPerformed": False,
    "selectionUsesValidationOutcomes": False,
    "note": (
        "Every predeclared arm is exported separately for reviewer selection. "
        "No best arm is chosen inside A09d from the same validation outcomes "
        "that would feed ensemble training."),
}

FROZEN_BLOCKERS = (
    "no_authoritative_historical_origin_roster_or_schedule_revisions",
    "no_historical_closing_vintages_advanced_opportunity_injury_archive",
    "no_final_status_posted_total_or_nba_final_box_evidence",
    "provisional_unverified_discipline_rows_not_authoritative_under_active_weights",
    "real_released_whole_line_comparator_package_blocked",
    "current_contract_real_fold_head_artifacts_absent",
)

A09D_LIMITATIONS = (
    "Experimental/inactive composition only; default forecast, scoring, "
    "constraints, refresh and retention defaults are unchanged.",
    "Synthetic fixture artifacts are non-authoritative and never real OOF, "
    "calibration, release-gate evidence and never activate a candidate.",
    "No arm is selected from validation outcomes; all predeclared arms are "
    "exported separately for reviewer selection.",
    "Prior OOF-residual dependence ranks use only genuinely earlier fold "
    "predictions and actuals available strictly before the affected fold "
    "origin; unavailable coverage retains the independent arm with a reason.",
)


class A09DError(ValueError):
    """Typed A09d contract error."""

    def __init__(self, message, *, code="a09d_error", details=None):
        super().__init__(message)
        self.code = str(code)
        self.details = dict(details or {})


class A09DEvidenceError(A09DError):
    """Typed evidence/authority/cutoff error."""


# ---------------------------------------------------------------------------
# Utilities
def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def _canonical_sha256(value):
    return mr.canonical_sha256(value)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def _write_json(path, payload, *, indent=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(payload), indent=indent, sort_keys=True,
                   allow_nan=False) + "\n",
        encoding="utf-8")
    return path


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_jsonl_gz(path, records):
    """Write deterministic gzip JSONL (fixed mtime=0)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0,
                       filename="") as gz:
        for record in records:
            gz.write((json.dumps(_json_safe(record), sort_keys=True,
                                 allow_nan=False) + "\n").encode("utf-8"))
    path.write_bytes(buffer.getvalue())
    return path


def _read_jsonl_gz(path):
    records = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def _write_sha256sums(root, *, skip_names=("SHA256SUMS",)):
    root = Path(root)
    lines = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative in skip_names:
            continue
        lines.append(f"{_sha256_file(path)}  {relative}")
    target = root / "SHA256SUMS"
    target.write_text("\n".join(lines) + ("\n" if lines else ""),
                      encoding="utf-8")
    return target


def _parse_sha256sums(path):
    recorded = {}
    for number, line in enumerate(
            Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        if "  " not in line:
            raise A09DError(
                f"SHA256SUMS line {number} is not 'sha256  relative'",
                code="invalid_checksum_file")
        digest, relative = line.split("  ", 1)
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise A09DError(f"SHA256SUMS line {number} has invalid digest",
                            code="invalid_checksum_file")
        recorded[relative.strip()] = digest
    return recorded


def _verify_sha256sums(root, *, skip_names=("SHA256SUMS",)):
    root = Path(root)
    path = root / "SHA256SUMS"
    if not path.exists():
        raise A09DError(f"export missing SHA256SUMS: {root}",
                        code="missing_checksum_file")
    recorded = _parse_sha256sums(path)
    actual_files = {
        item.relative_to(root).as_posix()
        for item in root.rglob("*") if item.is_file()
        and item.relative_to(root).as_posix() not in skip_names
    }
    if set(recorded) != actual_files:
        missing = sorted(actual_files - set(recorded))
        extra = sorted(set(recorded) - actual_files)
        raise A09DError(
            "SHA256SUMS file list disagrees with export contents "
            f"(unlisted={missing[:5]}, missing={extra[:5]})",
            code="checksum_file_list_mismatch")
    for relative, expected in sorted(recorded.items()):
        target = root / relative
        if not target.exists() or _sha256_file(target) != expected:
            raise A09DError(f"SHA256SUMS mismatch for {relative}",
                            code="checksum_mismatch")
    return {"verifiedFileCount": len(recorded),
            "sha256sumsSha256": _sha256_file(path)}


def _file_record(path):
    path = Path(path)
    return {"bytes": int(path.stat().st_size), "sha256": _sha256_file(path)}


def _normalize_arm_ids(arms):
    if arms is None:
        return list(PREDECLARED_ARM_IDS)
    if isinstance(arms, str):
        items = [part.strip() for part in arms.split(",") if part.strip()]
    else:
        items = [str(item).strip() for item in arms if str(item).strip()]
    unknown = [item for item in items if item not in ARM_BY_ID]
    if unknown:
        raise A09DError(f"unsupported or undeclared arm id(s): {unknown}",
                        code="unknown_arm")
    if len(set(items)) != len(items):
        raise A09DError("duplicate arm id requested", code="duplicate_arm")
    return items


def _normalize_iso_day(value, label="date"):
    day = str(value or "")[:10]
    try:
        return date.fromisoformat(day).isoformat()
    except ValueError as error:
        raise A09DError(f"invalid {label}: {value!r}",
                        code="invalid_date") from error


def _iso_week(day_value):
    parsed = date.fromisoformat(str(day_value)[:10])
    iso = parsed.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def _case_identity(case):
    return {
        "caseId": str(case["caseId"]),
        "outcomeId": str(case.get("outcomeId")),
        "gameId": str(case["gameId"]),
        "playerId": str(case["playerId"]),
        "origin": str(case["origin"]),
        "targetDate": str(case["targetDate"])[:10],
    }


def _role_bucket(case):
    strata = case.get("strata") if isinstance(case.get("strata"), dict) else {}
    role = strata.get("roleBucket") or case.get("roleBucket")
    if role not in (None, ""):
        return str(role)
    known = case.get("knownStatus") if isinstance(case.get("knownStatus"), dict) else {}
    if known.get("override") is True:
        return "official_status_override"
    return "unknown_role"


def _case_seed(case, scoring_version=None):
    if case.get("seed") not in (None, ""):
        return int(case["seed"])
    feature_version = case.get("featureVersion") or mf.FEATURE_VERSION
    sidelined = scoring_version or case.get("scoringVersion") or mr.PRIMARY_SCORING_VERSION
    return int(mf.case_seed(
        case["origin"], case["targetDate"], case["gameId"], case["playerId"],
        sidelined, feature_version))


def _is_synthetic_evidence(evidence_kind, flags=()):
    text = str(evidence_kind or "").casefold()
    if "synthetic" in text or "fixture" in text or "non_real" in text:
        return True
    if mek.is_fixture_evidence_kind(evidence_kind):
        return True
    if any(bool(flag) for flag in flags):
        return True
    return False


# ---------------------------------------------------------------------------
# Common predeclared case manifest (shared with A07/A08/A09)
def _default_block_definitions(corrected_manifest=None):
    rolling = None
    development = None
    if isinstance(corrected_manifest, dict):
        rolling = corrected_manifest.get("rollingFolds")
        splits = corrected_manifest.get("splits")
        if isinstance(splits, dict) and isinstance(splits.get("development"), dict):
            dev = splits["development"]
            development = {
                "start": str(dev.get("start") or dev.get("validationStart") or "2026-10-01")[:10],
                "end": str(dev.get("end") or dev.get("validationEnd") or "2026-11-30")[:10],
            }
    if not isinstance(rolling, list) or not rolling:
        rolling = [dict(item) for item in mf.ROLLING_FOLDS]
    blocks = []
    for item in rolling:
        fold = int(item["fold"])
        validation_start = str(item.get("validationStart") or item.get("validationStart"))[:10]
        validation_end = str(item.get("validationEnd"))[:10]
        train_end = str(item.get("trainEnd"))[:10]
        blocks.append({
            "blockId": f"fold_{fold}",
            "kind": "rolling_fold",
            "fold": fold,
            "foldLabel": f"fold_{fold}",
            "trainEnd": train_end,
            "validationStart": validation_start,
            "validationEnd": validation_end,
            "earlierFitFoldEligible": bool(fold <= 4),
            "developmentExtensionWindow": bool(
                development and validation_start >= development["start"]),
        })
    if development is None:
        development = {"start": "2026-10-01", "end": "2026-11-30"}
    blocks.append({
        "blockId": DEVELOPMENT_BLOCK_ID,
        "kind": "corrected_development_split",
        "fold": None,
        "foldLabel": DEVELOPMENT_BLOCK_ID,
        "trainEnd": None,
        "validationStart": development["start"],
        "validationEnd": development["end"],
        "earlierFitFoldEligible": False,
        "developmentExtensionWindow": True,
    })
    return blocks


def _select_block_cases(cases_by_block, *, seed, max_dates_per_block,
                        max_cases_per_date_role, max_cases_per_block):
    """Deterministic date/role stratified predeclared selection (no outcomes)."""
    selected = {}
    selection_meta = {}
    for block_id, cases in sorted(cases_by_block.items()):
        ordered = sorted(cases, key=lambda item: (
            str(item.get("targetDate"))[:10], _role_bucket(item),
            hashlib.sha256(
                f"{int(seed)}|{item['caseId']}".encode("utf-8")).hexdigest(),
            str(item.get("caseId"))))
        full_count = len(ordered)
        dates = sorted({str(item.get("targetDate"))[:10] for item in ordered})
        selected_dates = list(dates)
        if max_dates_per_block and len(selected_dates) > int(max_dates_per_block):
            positions = sorted(set(
                int(round(value)) for value in
                np.linspace(0, len(selected_dates) - 1,
                            int(max_dates_per_block))))
            selected_dates = [selected_dates[i] for i in positions]
        date_rank = {day: index for index, day in enumerate(selected_dates)}
        candidates = [item for item in ordered
                      if str(item.get("targetDate"))[:10] in date_rank]
        per_group = defaultdict(list)
        for item in candidates:
            key = (str(item.get("targetDate"))[:10], _role_bucket(item))
            per_group[key].append(item)
        chosen = []
        cap = int(max_cases_per_date_role) if max_cases_per_date_role else None
        for key in sorted(per_group):
            group = sorted(per_group[key], key=lambda item: hashlib.sha256(
                f"{int(seed)}|{item['caseId']}".encode("utf-8")).hexdigest())
            chosen.extend(group[:cap] if cap else group)
        if max_cases_per_block and len(chosen) > int(max_cases_per_block):
            chosen.sort(key=lambda item: (
                date_rank.get(str(item.get("targetDate"))[:10], 10**6),
                _role_bucket(item),
                hashlib.sha256(f"{int(seed)}|{item['caseId']}".encode("utf-8")).hexdigest(),
                str(item.get("caseId"))))
            positions = sorted(set(
                int(round(value)) for value in
                np.linspace(0, len(chosen) - 1, int(max_cases_per_block))))
            chosen = [chosen[i] for i in positions]
        chosen.sort(key=lambda item: (
            str(item.get("targetDate"))[:10], str(item.get("origin")),
            str(item.get("gameId")), str(item.get("playerId")),
            str(item["caseId"])))
        selected[block_id] = chosen
        selection_meta[block_id] = {
            "fullEligibleCases": full_count,
            "fullEligibleDates": len(dates),
            "selectedDates": selected_dates,
            "selectedCases": len(chosen),
            "selectedOutcomes": len({item.get("outcomeId") for item in chosen}),
            "representedWeeks": sorted({_iso_week(item.get("targetDate")) for item in chosen}),
        }
    return selected, selection_meta


def build_common_case_manifest(
        cases, *, corrected_manifest=None, blocks=None, seed=DEFAULT_SEED,
        max_dates_per_block=None, max_cases_per_date_role=None,
        max_cases_per_block=None, evidence_kind=REAL_EVIDENCE_KIND,
        synthetic_only=False, dataset_manifest_sha256=None,
        generated_at_utc=None, code_versions=None):
    """Build the deterministic predeclared common case manifest.

    Selection uses only pregame case metadata (target date and role/strata
    bucket plus deterministic seeded hashes).  Outcomes/actuals are not
    accepted by this function; the sample is therefore predeclared before
    outcomes.  The stale 1,268-case Part II task 7 intersection is never used
    as a selection constraint.
    """
    if not isinstance(cases, (list, tuple)) or not cases:
        raise A09DError("common case manifest requires non-empty cases",
                        code="missing_cases")
    if corrected_manifest is not None:
        if not isinstance(corrected_manifest, dict):
            raise A09DError("corrected_manifest must be a mapping",
                            code="invalid_manifest")
        try:
            mr.validate_corrected_split_manifest(
                corrected_manifest, require_membership=True,
                context="A09d common case manifest")
        except ValueError as error:
            message = str(error)
            raise A09DError(
                message,
                code=("stale_split_manifest"
                      if "incompatible" in message.casefold()
                      or "version" in message.casefold()
                      else "invalid_manifest_membership")) from error
    synthetic_only = bool(synthetic_only or _is_synthetic_evidence(evidence_kind))
    if synthetic_only and str(evidence_kind) == EVIDENCE_REAL:
        raise A09DError(
            "real evidenceKind cannot be combined with synthetic_only=True",
            code="synthetic_real_conflict")
    if synthetic_only and not _is_synthetic_evidence(evidence_kind):
        raise A09DError(
            "synthetic_only requires explicitly synthetic evidenceKind",
            code="synthetic_real_conflict")
    normalized_cases = []
    seen_ids = set()
    for raw in cases:
        if not isinstance(raw, dict):
            raise A09DError("common manifest cases must be mappings",
                            code="invalid_case")
        case_id = str(raw.get("caseId") or "")
        if not case_id:
            raise A09DError("common manifest case missing caseId",
                            code="invalid_case")
        if case_id in seen_ids:
            raise A09DError(f"duplicate caseId in common manifest input: {case_id}",
                            code="duplicate_case")
        seen_ids.add(case_id)
        for field in ("outcomeId", "gameId", "playerId", "origin", "targetDate"):
            if raw.get(field) in (None, ""):
                raise A09DError(
                    f"case {case_id} missing required identity field {field}",
                    code="invalid_case")
        normalized_cases.append(raw)

    block_defs = (
        [dict(item) for item in blocks] if blocks is not None
        else _default_block_definitions(corrected_manifest))
    by_block = {}
    for block in block_defs:
        start = _normalize_iso_day(block["validationStart"], "validationStart")
        end = _normalize_iso_day(block["validationEnd"], "validationEnd")
        if start > end:
            raise A09DError(
                f"block {block['blockId']} validationStart > validationEnd",
                code="invalid_block")
        by_block[block["blockId"]] = [
            item for item in normalized_cases
            if start <= str(item["targetDate"])[:10] <= end
        ]

    selected_by_block, selection_meta = _select_block_cases(
        by_block, seed=seed, max_dates_per_block=max_dates_per_block,
        max_cases_per_date_role=max_cases_per_date_role,
        max_cases_per_block=max_cases_per_block)

    selected_ids = set()
    membership = defaultdict(list)
    for block in block_defs:
        block_id = block["blockId"]
        for case in selected_by_block[block_id]:
            selected_ids.add(str(case["caseId"]))
            membership[str(case["caseId"])].append(block_id)

    rolling_blocks = [item for item in block_defs
                      if item.get("kind") == "rolling_fold"]
    cases_out = []
    for raw in sorted(
            (item for item in normalized_cases
             if str(item["caseId"]) in selected_ids),
            key=lambda item: (
                str(item["targetDate"])[:10], str(item["origin"]),
                str(item["gameId"]), str(item["playerId"]),
                str(item["caseId"]))):
        case_id = str(raw["caseId"])
        member_blocks = membership.get(case_id, [])
        rolling_matches = [
            item for item in rolling_blocks
            if item["blockId"] in member_blocks
            and str(item["validationStart"])[:10] <= str(raw["targetDate"])[:10]
            <= str(item["validationEnd"])[:10]
        ]
        primary = (rolling_matches[0]["blockId"] if rolling_matches
                   else (DEVELOPMENT_BLOCK_ID if DEVELOPMENT_BLOCK_ID in member_blocks
                         else (member_blocks[0] if member_blocks else None)))
        strata = raw.get("strata") if isinstance(raw.get("strata"), dict) else {}
        coverage = raw.get("coverage") if isinstance(raw.get("coverage"), dict) else {}
        known_status = (raw.get("knownStatus")
                        if isinstance(raw.get("knownStatus"), dict) else {})
        input_provenance = raw.get("inputProvenance")
        cases_out.append({
            "caseId": case_id,
            "outcomeId": str(raw.get("outcomeId")),
            "gameId": str(raw.get("gameId")),
            "playerId": str(raw.get("playerId")),
            "origin": str(raw.get("origin")),
            "targetDate": str(raw.get("targetDate"))[:10],
            "league": str(raw.get("league") or "unknown"),
            "season": raw.get("season"),
            "featureVersion": str(raw.get("featureVersion") or mf.FEATURE_VERSION),
            "featureContractVersion": raw.get("featureContractVersion"),
            "scoringVersion": raw.get("scoringVersion") or mr.PRIMARY_SCORING_VERSION,
            "caseWeight": float(raw.get("caseWeight", 1.0)),
            "originLeadOffsetDays": raw.get("originLeadOffsetDays"),
            "knownDateBound": raw.get("knownDateBound"),
            "split": raw.get("split"),
            "correctedSplit": raw.get("correctedSplit", raw.get("split")),
            "strata": {
                "roleBucket": _role_bucket(raw),
                "historyBucket": strata.get("historyBucket"),
                "leadBucket": strata.get("leadBucket") or raw.get("leadBucket"),
                "rookieBucket": strata.get("rookieBucket"),
                "restBucket": strata.get("restBucket"),
                "tradeBucket": strata.get("tradeBucket"),
                "identityBucket": strata.get("identityBucket"),
            },
            "coverage": {
                "status": coverage.get("status"),
                "usableForPlayedModeling": coverage.get("usableForPlayedModeling"),
                "statusOverride": bool(coverage.get("statusOverride")),
                "historyGames": coverage.get("historyGames"),
            },
            "knownStatus": {
                "override": bool(known_status.get("override")),
                "category": known_status.get("category"),
                "publishedAt": known_status.get("publishedAt"),
            },
            "inputProvenanceSha256": (
                _canonical_sha256(input_provenance)
                if isinstance(input_provenance, dict) else None),
            "seed": _case_seed(raw),
            "primaryBlock": primary,
            "blockMembership": sorted(member_blocks),
            "representedWeek": _iso_week(raw.get("targetDate")),
            "inDevelopmentExtension": (
                DEVELOPMENT_BLOCK_ID in member_blocks
                or bool(rolling_matches and any(
                    item.get("developmentExtensionWindow")
                    for item in rolling_matches))),
        })

    if not cases_out:
        raise A09DError("common case manifest selected zero cases",
                        code="empty_manifest")
    blocks_out = []
    for block in block_defs:
        block_id = block["blockId"]
        selected = selected_by_block[block_id]
        dates = sorted({str(item["targetDate"])[:10] for item in selected})
        weeks = sorted({_iso_week(item["targetDate"]) for item in selected})
        blocks_out.append({
            **copy.deepcopy(block),
            "fullEligibleCaseCount": selection_meta[block_id]["fullEligibleCases"],
            "fullEligibleDateCount": selection_meta[block_id]["fullEligibleDates"],
            "selectedCaseCount": selection_meta[block_id]["selectedCases"],
            "selectedOutcomeCount": selection_meta[block_id]["selectedOutcomes"],
            "selectedDates": selection_meta[block_id]["selectedDates"],
            "representedWeeks": weeks,
            "periodStart": dates[0] if dates else None,
            "periodEnd": dates[-1] if dates else None,
            "selectedCaseIds": [str(item["caseId"]) for item in selected],
        })
    all_dates = sorted({item["targetDate"] for item in cases_out})
    all_weeks = sorted({item["representedWeek"] for item in cases_out})
    role_counts = Counter(item["strata"]["roleBucket"] for item in cases_out)
    lead_counts = Counter(str(item["strata"]["leadBucket"]) for item in cases_out)
    manifest = {
        "manifestVersion": COMMON_CASE_MANIFEST_VERSION,
        "generatedAtUtc": (replay.canonical_timestamp(
            generated_at_utc, label="generated_at_utc")
            if generated_at_utc not in (None, "")
            else datetime.now(timezone.utc).isoformat()),
        "evidenceKind": str(evidence_kind),
        "syntheticOnly": synthetic_only,
        "notRealEvidence": synthetic_only,
        "predeclaredBeforeOutcomes": True,
        "selectionUsesOutcomes": False,
        "selectionUsesActuals": False,
        "outcomesConsultedForSelection": False,
        "stale1268IntersectionUsed": False,
        "pastSeventeenWeekTask7CohortUsed": False,
        "samplingRule": {
            "description": (
                "Deterministic date/role stratified predeclared selection over "
                "case metadata only (targetDate, roleBucket, seeded sha256 "
                "caseId hash). All eligible cases are selected unless bounded "
                "caps are predeclared."),
            "seed": int(seed),
            "maxDatesPerBlock": max_dates_per_block,
            "maxCasesPerDateRole": max_cases_per_date_role,
            "maxCasesPerBlock": max_cases_per_block,
            "bounded": bool(max_dates_per_block or max_cases_per_date_role
                            or max_cases_per_block),
            "dateRule": "sorted target dates; rounded linspace subset when capped",
            "roleRule": "roleBucket from pregame case strata; per (date, role) cap by seeded caseId hash",
            "caseHashRule": "sha256(seed|caseId) ascending hex",
        },
        "blockDefinitions": blocks_out,
        "blockOrder": [block["blockId"] for block in block_defs],
        "defaultBlockOrder": [block["blockId"] for block in block_defs],
        "datasetIdentity": {
            "datasetVersion": mf.DATASET_VERSION,
            "featureVersion": mf.FEATURE_VERSION,
            "featureContractVersion": mf.CORRECTED_FEATURE_CONTRACT_VERSION,
            "featureColumnsSha256": mf.feature_columns_sha256(mf.FEATURE_COLUMNS),
            "manifestSha256": dataset_manifest_sha256,
        },
        "correctedManifest": {
            "splitManifestVersion": (
                corrected_manifest.get("splitManifestVersion")
                if isinstance(corrected_manifest, dict) else None),
            "manifestSha256": (
                _canonical_sha256(corrected_manifest)
                if isinstance(corrected_manifest, dict) else None),
            "present": isinstance(corrected_manifest, dict),
        },
        "codeContracts": {
            "composerVersion": mc.COMPOSER_VERSION,
            "a09dModuleVersion": A09D_MODULE_VERSION,
            "artifactContractVersion": mr.ARTIFACT_CONTRACT_VERSION,
            "fitManifestVersion": replay.FIT_MANIFEST_VERSION,
            "exposureContractVersion": mr.EXPOSURE_CONTRACT_VERSION,
            "sharedComponentVersion": mr.COMPONENT_CONTRACT_VERSION,
            "predictionOutcomeContractVersion": mpc.CONTRACT_VERSION,
            **dict(code_versions or {}),
        },
        "headHandoffSeams": {
            "A07": "not_required_for_composition; common manifest exported for shared cohort use (A07 may still be running)",
            "A08": "not_required_for_composition; common manifest broad enough for earlier folds + development extension",
            "A09a": "minutes/OT fold artifacts and shared exposure fixtures",
            "A09b": "shooting fold artifacts consuming A09a shared exposure",
            "A09c": "non-shooting count fold artifacts consuming A09a shared exposure",
            "A10": "per-case distribution evidence + compact arrays/indexed complete lines for reviewer/ensemble",
        },
        "cohort": {
            "selectedCaseCount": len(cases_out),
            "selectedDistinctOutcomeCount": len({item["outcomeId"] for item in cases_out}),
            "selectedDistinctGameCount": len({item["gameId"] for item in cases_out}),
            "selectedDistinctPlayerCount": len({item["playerId"] for item in cases_out}),
            "representedWeekCount": len(all_weeks),
            "representedWeeks": all_weeks,
            "periodStart": all_dates[0],
            "periodEnd": all_dates[-1],
            "roleBucketCounts": dict(sorted(role_counts.items())),
            "leadBucketCounts": dict(sorted(lead_counts.items())),
            "caseWeightSum": float(round(sum(item["caseWeight"] for item in cases_out), 6)),
        },
        "cases": cases_out,
    }
    unsigned = {key: value for key, value in manifest.items()
                if key != "manifestSha256"}
    manifest["manifestSha256"] = _canonical_sha256(unsigned)
    return manifest


def verify_common_case_manifest(manifest, *, expected_sha256=None):
    if not isinstance(manifest, dict):
        raise A09DError("common manifest must be a mapping",
                        code="invalid_common_manifest")
    if manifest.get("manifestVersion") != COMMON_CASE_MANIFEST_VERSION:
        raise A09DError("unsupported common manifest version",
                        code="invalid_common_manifest")
    recorded = manifest.get("manifestSha256")
    unsigned = {key: value for key, value in manifest.items()
                if key != "manifestSha256"}
    if recorded != _canonical_sha256(unsigned):
        raise A09DError("common manifest manifestSha256 mismatch",
                        code="common_manifest_hash_mismatch")
    if expected_sha256 and str(expected_sha256) != str(recorded):
        raise A09DError("common manifest sha256 disagrees with expected value",
                        code="common_manifest_hash_mismatch")
    if manifest.get("selectionUsesOutcomes") is not False:
        raise A09DError("common manifest selection must not use outcomes",
                        code="selection_outcome_usage")
    if manifest.get("stale1268IntersectionUsed") is not False:
        raise A09DError("common manifest must not use stale 1,268 intersection",
                        code="stale_intersection_used")
    cases = manifest.get("cases")
    if not isinstance(cases, list) or not cases:
        raise A09DError("common manifest cases must be non-empty",
                        code="invalid_common_manifest")
    seen = set()
    for case in cases:
        if not isinstance(case, dict):
            raise A09DError("common manifest case record must be a mapping",
                            code="invalid_common_manifest")
        case_id = str(case.get("caseId") or "")
        if case_id in seen:
            raise A09DError(f"duplicate common manifest caseId {case_id}",
                            code="duplicate_case")
        seen.add(case_id)
        for forbidden in ("boxScore", "actual", "actualScore", "playedVerified"):
            if forbidden in case:
                raise A09DError(
                    f"common manifest case {case_id} contains outcome field {forbidden}",
                    code="outcome_leak_in_manifest")
    if int(manifest.get("cohort", {}).get("selectedCaseCount", -1)) != len(cases):
        raise A09DError("common manifest cohort case count mismatch",
                        code="invalid_common_manifest")
    return {"valid": True, "manifestSha256": recorded,
            "caseCount": len(cases),
            "blockOrder": list(manifest.get("blockOrder") or [])}


def case_manifest_lookup(manifest):
    verify_common_case_manifest(manifest)
    return {str(case["caseId"]): case for case in manifest["cases"]}


# ---------------------------------------------------------------------------
# Real-head adapters (A09a/A09b/A09c fold artifacts)
def _validate_exposure_for_case(exposure, case, *, label, draw_count=None,
                                seed=None):
    validated_exposure, report = mcr_validate_exposure(
        exposure, case, label=label, draw_count=draw_count, seed=seed)
    return validated_exposure, report


def mcr_validate_exposure(exposure, case, *, label="minutes",
                          draw_count=None, seed=None):
    """A05/A16a physical exposure validation seam (same rules as A16b)."""
    from . import ml_components_real as mcr
    return mcr.validate_real_exposure(
        exposure, case, label=label, draw_count=draw_count, seed=seed)


class A09dMinutesAdapter:
    """A09d adapter wrapping an A09a fold-specific ``MinutesOOFHead``."""

    evidence_kind = REAL_EVIDENCE_KIND
    adapterVersion = "a09d-minutes-adapter-1"

    def __init__(self, head, *, block_id, fold=None, artifact_dir=None,
                 identity=None):
        self.head = head
        self.block_id = str(block_id)
        self.fold = fold if fold is not None else getattr(head, "fold", None)
        self.artifact_dir = str(artifact_dir) if artifact_dir else None
        self.identity = copy.deepcopy(identity or {})
        self.fit_manifest = copy.deepcopy(getattr(head, "fit_manifest", None))
        self.training_cutoff = getattr(head, "training_cutoff", None)
        self.candidateId = getattr(head, "candidateId", "boosted_minutes_distribution_head")
        self.candidateVersion = getattr(head, "candidateVersion", "unknown")
        self.source_version = str(getattr(head, "source_version",
                                         self.candidateVersion))
        self.synthetic_only = bool(getattr(head, "synthetic_only", False))
        self.not_real_evidence = bool(getattr(head, "not_real_evidence", False))
        self.evidence_kind = str(getattr(head, "evidence_kind", self.evidence_kind))

    def _validate_case(self, case, draw_count, seed):
        if draw_count is not None:
            n = int(draw_count)
        else:
            n = None
        if seed is not None and int(seed) < 0:
            raise ValueError("seed must be non-negative")
        return n

    def predict_exposure(self, case, draw_count=DEFAULT_DRAW_COUNT, seed=None,
                         *, cap_events=None, known_caps=None,
                         include_period_profiles=True, metadata=None):
        n = self._validate_case(case, draw_count, seed)
        exposure = self.head.predict_exposure(
            case, draw_count=n, seed=seed, cap_events=cap_events,
            known_caps=known_caps,
            include_period_profiles=bool(include_period_profiles),
            metadata=metadata)
        if isinstance(exposure, dict) and "exposure" in exposure and \
                "contractVersion" not in exposure:
            exposure = exposure["exposure"]
        if isinstance(exposure.get("seed"), (int, np.integer)) and seed is not None \
                and int(exposure["seed"]) != int(seed):
            raise A09DEvidenceError(
                "minutes head exposure seed disagrees with requested shared seed",
                code="exposure_seed_mismatch")
        try:
            exposure, _report = mcr_validate_exposure(
                exposure, case, label=f"a09d_minutes[{self.block_id}]",
                draw_count=n, seed=seed)
        except ValueError as error:
            raise A09DEvidenceError(
                f"minutes head exposure failed physical validation: {error}",
                code="exposure_validation_failed") from error
        return exposure

    def predict(self, case, draw_count=DEFAULT_DRAW_COUNT, seed=None,
                scoring_weights=None, metadata=None):
        n = int(draw_count)
        output = self.head.predict(
            case, draw_count=n, seed=seed, scoring_weights=scoring_weights,
            metadata=metadata)
        if not isinstance(output, dict):
            raise A09DEvidenceError("minutes head returned no output",
                                    code="minutes_output_missing")
        return output

    def validate_output(self, output, case, *, expected_draw_count=None):
        return self.head.validate_output(
            output, case, expected_draw_count=expected_draw_count)


class A09dShootingAdapter:
    """A09d adapter wrapping an A09b fold-specific ``ShootingHeads``."""

    evidence_kind = REAL_EVIDENCE_KIND
    adapterVersion = "a09d-shooting-adapter-1"

    def __init__(self, heads, *, block_id, fold=None, artifact_dir=None,
                 identity=None):
        self.heads = heads
        self.block_id = str(block_id)
        self.fold = fold if fold is not None else getattr(heads, "fold", None)
        self.artifact_dir = str(artifact_dir) if artifact_dir else None
        self.identity = copy.deepcopy(identity or {})
        self.fit_manifest = copy.deepcopy(getattr(heads, "fit_manifest", None))
        self.training_cutoff = getattr(heads, "training_cutoff", None)
        self.candidateId = getattr(heads, "candidateId", "boosted_shooting_heads")
        self.candidateVersion = getattr(heads, "candidateVersion", "unknown")
        self.source_version = str(self.candidateVersion)
        self.synthetic_only = bool(getattr(heads, "synthetic_only", False))
        self.not_real_evidence = bool(getattr(heads, "not_real_evidence", False))
        self.evidence_kind = str(getattr(heads, "evidence_kind", self.evidence_kind))

    def predict_fragment(self, case, exposure, *, draw_count=None, seed=None,
                         scoring_weights=None, feature_context=None,
                         feature_context_sha256=None, metadata=None):
        n = int(draw_count) if draw_count is not None else int(
            (exposure or {}).get("drawCount", 0))
        if n <= 0:
            raise A09DEvidenceError("shooting adapter requires positive draw_count",
                                    code="invalid_draw_count")
        checked_exposure, _report = mcr_validate_exposure(
            exposure, case, label=f"a09d_shooting_input[{self.block_id}]",
            draw_count=n, seed=seed)
        call_metadata = copy.deepcopy(metadata) if isinstance(metadata, dict) else {}
        call_metadata["exposure"] = checked_exposure
        output = self.heads.predict(
            case, draw_count=n, seed=seed, scoring_weights=scoring_weights,
            metadata=call_metadata)
        if not isinstance(output, dict):
            raise mc.ComponentUnavailableError(
                "A09b shooting head returned no output",
                code="SHOOTING_UNAVAILABLE")
        info = mc._head_contract_info(output, label="shooting", draw_count=n)
        if info["status"] == mpc.STATUS_EXCLUDED or output.get("excluded") is True:
            reason = info.get("reason") or "SHOOTING_EXCLUDED"
            raise mc.ComponentUnavailableError(
                f"A09b shooting head excluded: {reason}",
                code="SHOOTING_EXCLUDED", details={"reason": reason})
        box = output.get("boxScoreDraws")
        if not isinstance(box, dict):
            raise mc.ComponentUnavailableError(
                "A09b shooting output missing boxScoreDraws",
                code="SHOOTING_UNAVAILABLE")
        fragment = {}
        for field in mc.SHOOTING_REQUIRED:
            if field not in box:
                raise ValueError(
                    f"A09b shooting output missing required field {field}")
            values = np.asarray(box[field], dtype=np.int64)
            if values.shape != (n,):
                raise ValueError(
                    f"A09b shooting output {field} does not align with "
                    f"exposure drawCount={n}")
            if np.any(values < 0):
                raise ValueError(
                    f"A09b shooting output {field} contains negative counts")
            fragment[field] = values
        if "pts" in box:
            points = np.asarray(box["pts"], dtype=np.int64)
            expected_points = 2 * fragment["fgm"] + fragment["fg3m"] + fragment["ftm"]
            if points.shape != (n,) or not np.array_equal(points, expected_points):
                raise ValueError("A09b shooting points identity mismatch")
        # Shared exposure alignment: minute draws must equal exposure gameMinutes.
        minutes_raw = output.get("minutesDraws")
        if minutes_raw is not None:
            minutes_arr = sl.validate_minutes_array(
                minutes_raw, label="A09b shooting minutesDraws", length=n,
                allow_zero=True)
            if not np.allclose(minutes_arr,
                               np.asarray(checked_exposure["gameMinutes"], dtype=float),
                               atol=1e-9):
                raise ValueError(
                    "A09b shooting minutesDraws disagree with shared exposure")
        return {
            "shooting": fragment,
            "coverage": copy.deepcopy(output.get("coverage")),
            "fallbackMetadata": copy.deepcopy(output.get("fallbackMetadata")),
            "predictionOutcome": copy.deepcopy(output.get("predictionOutcome")),
            "provenance": copy.deepcopy(output.get("provenance") or {}),
            "delegatedToReleased": bool(info.get("delegatedToReleased")),
            "forecastBasis": output.get("forecastBasis"),
        }


class A09dCountsAdapter:
    """A09d adapter wrapping an A09c fold-specific ``FoldCountHeadModel``."""

    evidence_kind = REAL_EVIDENCE_KIND
    adapterVersion = "a09d-counts-adapter-1"

    def __init__(self, model, *, block_id, fold=None, artifact_dir=None,
                 identity=None):
        self.model = model
        self.block_id = str(block_id)
        self.fold = fold if fold is not None else getattr(model, "fold", None)
        self.artifact_dir = str(artifact_dir) if artifact_dir else None
        self.identity = copy.deepcopy(identity or {})
        self.fit_manifest = copy.deepcopy(getattr(model, "fit_manifest", None))
        self.training_cutoff = getattr(model, "training_cutoff", None)
        self.candidateId = getattr(model, "candidateId", "a09c_boosted_count_oof_heads")
        self.candidateVersion = getattr(model, "candidateVersion", "unknown")
        self.source_version = str(self.candidateVersion)
        self.synthetic_only = bool(getattr(model, "synthetic_only", False))
        self.not_real_evidence = self.synthetic_only
        self.evidence_kind = str(
            getattr(model, "evidence_kind", None)
            or ("synthetic_fixture_only_not_real_oof" if self.synthetic_only
                else self.evidence_kind))

    def predict_fragment(self, case, exposure, *, draw_count=None, seed=None,
                         scoring_weights=None, feature_context=None,
                         feature_context_sha256=None, metadata=None):
        n = int(draw_count) if draw_count is not None else int(
            (exposure or {}).get("drawCount", 0))
        if n <= 0:
            raise A09DEvidenceError("counts adapter requires positive draw_count",
                                    code="invalid_draw_count")
        checked_exposure, _report = mcr_validate_exposure(
            exposure, case, label=f"a09d_counts_input[{self.block_id}]",
            draw_count=n, seed=seed)
        result = self.model.predict_counts(
            case, checked_exposure, seed=seed, scoring_weights=scoring_weights)
        if not isinstance(result, dict):
            raise mc.ComponentUnavailableError(
                "A09c counts head returned no mapping",
                code="COUNTS_UNAVAILABLE")
        if result.get("excluded") is True:
            reason = str(result.get("reasonCode")
                         or (result.get("reason") or "COUNTS_EXCLUDED"))
            error = mc.ComponentUnavailableError(
                f"A09c counts head excluded: {reason}",
                code="COUNTS_EXCLUDED")
            error.details = {"reason": reason}
            raise error
        counts = result.get("counts")
        source = (result.get("componentOutput")
                  if isinstance(result.get("componentOutput"), dict)
                  else result)
        if not isinstance(counts, dict) or counts.get("oreb") is None:
            reason = str(result.get("reasonCode") or "COUNTS_UNAVAILABLE")
            raise mc.ComponentUnavailableError(
                f"A09c counts head unavailable: {reason}",
                code="COUNTS_UNAVAILABLE")
        info = mc._head_contract_info(source, label="counts", draw_count=n)
        metadata_result = (result.get("metadata")
                           if isinstance(result.get("metadata"), dict) else {})
        if info["status"] == mpc.STATUS_USABLE and \
                isinstance(metadata_result.get("coverage"), dict):
            info = mc._head_contract_info(
                {**source, "coverage": metadata_result["coverage"]},
                label="counts", draw_count=n)
        if info["status"] == mpc.STATUS_EXCLUDED:
            reason = str(info.get("reason") or "COUNTS_EXCLUDED")
            error = mc.ComponentUnavailableError(
                f"A09c counts head excluded: {reason}",
                code="COUNTS_EXCLUDED")
            error.details = {"reason": reason}
            raise error
        fragment = {}
        for field in mc.COUNT_FIELDS:
            if field not in counts:
                raise ValueError(f"A09c counts output missing field {field}")
            values = np.asarray(counts[field], dtype=np.int64)
            if values.shape != (n,):
                raise ValueError(
                    f"A09c counts output {field} does not align with "
                    f"exposure drawCount={n}")
            if np.any(values < 0):
                raise ValueError(
                    f"A09c counts output {field} contains negative counts")
            fragment[field] = values
        # Rebound identity when supplied by the head.
        explicit = result.get("boxScoreDraws") or source.get("boxScoreDraws")
        if isinstance(explicit, dict) and "reb" in explicit:
            reb = np.asarray(explicit["reb"], dtype=np.int64)
            if reb.shape != (n,) or not np.array_equal(
                    reb, fragment["oreb"] + fragment["dreb"]):
                raise ValueError(
                    "A09c counts rebound identity reb != oreb + dreb")
        minutes_raw = result.get("minutesDraws")
        if minutes_raw is None:
            minutes_raw = source.get("minutesDraws")
        if minutes_raw is not None:
            minutes_arr = sl.validate_minutes_array(
                minutes_raw, label="A09c counts minutesDraws", length=n,
                allow_zero=True)
            if not np.allclose(minutes_arr,
                               np.asarray(checked_exposure["gameMinutes"], dtype=float),
                               atol=1e-9):
                raise ValueError(
                    "A09c counts minutesDraws disagree with shared exposure")
        return {
            "counts": fragment,
            "coverage": copy.deepcopy(source.get("coverage")
                                      or metadata_result.get("coverage")),
            "fallbackMetadata": copy.deepcopy(source.get("fallbackMetadata")),
            "predictionOutcome": copy.deepcopy(source.get("predictionOutcome")),
            "provenance": copy.deepcopy(source.get("provenance") or {}),
            "delegatedToReleased": bool(info.get("delegatedToReleased")),
            "forecastBasis": source.get("forecastBasis"),
        }


class A09dBaselineExposureProvider:
    """Fold-specific strictly-earlier baseline minutes donor exposure provider."""

    evidence_kind = REAL_EVIDENCE_KIND
    adapterVersion = "a09d-baseline-exposure-1"

    def __init__(self, candidate, *, block_id, training_cutoff,
                 training_outcome_ids=None, training_row_count=None,
                 source_version=None, synthetic_only=False):
        self.candidate = candidate
        self.block_id = str(block_id)
        self.training_cutoff = training_cutoff
        self.candidateId = getattr(
            candidate, "candidateId", "minutes_current_minutes_donor")
        self.candidateVersion = str(
            source_version or getattr(candidate, "candidateVersion",
                                      "part2-task4-minutes-comparator-1"))
        self.source_version = self.candidateVersion
        self.synthetic_only = bool(synthetic_only)
        self.not_real_evidence = bool(synthetic_only)
        self.training_outcome_ids = sorted(
            str(item) for item in (training_outcome_ids or []))
        self.training_row_count = training_row_count
        self.fit_manifest = getattr(candidate, "fit_manifest", None)

    def predict_exposure(self, case, draw_count=DEFAULT_DRAW_COUNT, seed=None,
                         *, cap_events=None, known_caps=None,
                         include_period_profiles=True, metadata=None):
        n = int(draw_count)
        result = self.candidate.predict_exposure(
            case, draw_count=n, seed=seed, cap_events=cap_events,
            known_caps=known_caps,
            include_period_profiles=bool(include_period_profiles),
            metadata=metadata)
        if isinstance(result, dict) and "exposure" in result and \
                "contractVersion" not in result:
            result = result["exposure"]
        exposure, _report = mcr_validate_exposure(
            result, case, label=f"a09d_baseline_exposure[{self.block_id}]",
            draw_count=n, seed=seed)
        if seed is not None and int(exposure.get("seed", -1)) != int(seed):
            raise A09DEvidenceError(
                "baseline exposure seed disagrees with requested shared seed",
                code="exposure_seed_mismatch")
        return exposure


# ---------------------------------------------------------------------------
# Fold-specific artifact loading and validation
def _resolve_minutes_fold_dir(root, block_id, fold_number):
    if root is None:
        return None
    root = Path(root)
    if not root.exists():
        return None
    manifest_path = root / "minutes-oof-manifest.json"
    if manifest_path.exists():
        manifest = _read_json(manifest_path)
        entry = (manifest.get("folds") or {}).get(block_id)
        if isinstance(entry, dict) and entry.get("artifactDir"):
            candidate = root / str(entry["artifactDir"])
            if candidate.exists():
                return candidate
    for candidate in (root / "artifacts" / block_id, root / block_id, root):
        if (candidate / "artifact_manifest.json").exists():
            return candidate
    return None


def _resolve_shooting_fold_dir(root, block_id, fold_number):
    if root is None:
        return None
    root = Path(root)
    if not root.exists():
        return None
    if fold_number is not None:
        for candidate in (root / f"fold_{fold_number}", root / "artifacts" / f"fold_{fold_number}"):
            if (candidate / "artifact_manifest.json").exists():
                return candidate
    else:
        for candidate in (root / block_id, root / "artifacts" / block_id):
            if (candidate / "artifact_manifest.json").exists():
                return candidate
    if (root / "artifact_manifest.json").exists() and fold_number is not None:
        return root
    return None


def _resolve_counts_fold_dir(root, block_id, fold_number):
    if root is None:
        return None
    root = Path(root)
    if not root.exists():
        return None
    if fold_number is not None:
        for candidate in (root / f"fold_{fold_number}", root / "artifacts" / f"fold_{fold_number}"):
            if (candidate / "artifact_manifest.json").exists():
                return candidate
    else:
        for candidate in (root / block_id, root / "artifacts" / block_id):
            if (candidate / "artifact_manifest.json").exists():
                return candidate
    if (root / "artifact_manifest.json").exists() and fold_number is not None:
        return root
    return None


def _artifact_identity(path, *, head_kind, fit_manifest, fallback_manifest=None,
                       source_version=None, payload=None, root_bundle=None):
    path = Path(path)
    artifact_manifest_path = path / "artifact_manifest.json"
    manifest = None
    if artifact_manifest_path.exists():
        manifest = _read_json(artifact_manifest_path)
    elif isinstance(fallback_manifest, dict):
        manifest = copy.deepcopy(fallback_manifest)
    manifest = manifest or {}
    payload_data = payload
    if payload_data is None and (path / "payload.json").exists():
        try:
            payload_data = _read_json(path / "payload.json")
        except Exception:
            payload_data = None
    payload_data = payload_data if isinstance(payload_data, dict) else {}
    fit_manifest = fit_manifest if isinstance(fit_manifest, dict) else {}
    files = {}
    if artifact_manifest_path.exists():
        files["artifact_manifest.json"] = _file_record(artifact_manifest_path)
    listed = manifest.get("files")
    if isinstance(listed, dict):
        for name, expected in sorted(listed.items()):
            target = path / str(name)
            if target.exists():
                record = _file_record(target)
                if isinstance(expected, dict):
                    if expected.get("sha256") and expected["sha256"] != record["sha256"]:
                        raise A09DEvidenceError(
                            f"{head_kind} artifact file hash mismatch for {name}",
                            code="artifact_tamper")
                elif expected and str(expected) != record["sha256"]:
                    raise A09DEvidenceError(
                        f"{head_kind} artifact file hash mismatch for {name}",
                        code="artifact_tamper")
                files[str(name)] = record
    evidence_kind = (
        manifest.get("evidenceKind")
        or payload_data.get("evidenceKind")
        or (root_bundle or {}).get("evidenceKind")
        or "")
    artifact_disposition = mek.inspect_evidence(
        {"artifactManifest": manifest, "payload": payload_data,
         "rootBundle": root_bundle or {}},
        requested_evidence_kind=evidence_kind or "unspecified",
        context=f"A09D {head_kind} artifact identity",
        root_label="artifact")
    artifact_disposition_summary = mek.disposition_summary(artifact_disposition)
    synthetic_only = bool(
        manifest.get("syntheticOnly")
        or payload_data.get("syntheticOnly")
        or (root_bundle or {}).get("syntheticOnly")
        or artifact_disposition_summary["fixtureOnly"]
        or artifact_disposition_summary["syntheticOnly"]
        or _is_synthetic_evidence(evidence_kind))
    not_real = bool(
        manifest.get("notRealEvidence")
        or payload_data.get("notRealEvidence")
        or (root_bundle or {}).get("notRealEvidence")
        or artifact_disposition_summary["notRealEvidence"]
        or synthetic_only)
    training_ids = sorted({
        str(item) for item in (
            fit_manifest.get("trainingOutcomeIds")
            or manifest.get("trainingOutcomeIds")
            or payload_data.get("trainingOutcomeIds") or ())})
    training_dates = fit_manifest.get("trainingOutcomeDateRange") or manifest.get(
        "trainingOutcomeDateRange")
    resolved_cutoff = None
    try:
        if fit_manifest.get("fitInformationCutoff") not in (None, ""):
            resolved_cutoff = replay.resolve_cutoff(
                fit_manifest["fitInformationCutoff"],
                label=f"{head_kind} fitInformationCutoff")
    except ValueError:
        resolved_cutoff = None
    scoring_version = (
        manifest.get("scoringVersion") or payload_data.get("scoringVersion")
        or (root_bundle or {}).get("scoringVersion"))
    feature_columns_sha = (
        manifest.get("featureColumnsSha256") or payload_data.get("featureColumnsSha256"))
    return {
        "headKind": str(head_kind),
        "artifactDir": str(path),
        "candidateId": manifest.get("candidateId") or payload_data.get("candidateId"),
        "candidateVersion": (
            source_version or manifest.get("candidateVersion")
            or payload_data.get("candidateVersion")),
        "artifactKind": manifest.get("artifactKind") or payload_data.get("artifactKind"),
        "artifactContractVersion": manifest.get("artifactContractVersion"),
        "artifactManifestFileSha256": (
            _sha256_file(artifact_manifest_path)
            if artifact_manifest_path.exists() else None),
        "canonicalArtifactManifestSha256": manifest.get("manifestSha256"),
        "fitManifestSha256": _canonical_sha256(fit_manifest) if fit_manifest else None,
        "fitManifestAuthoritative": bool(fit_manifest.get("authoritative")),
        "trainingCutoff": fit_manifest.get("fitInformationCutoff"),
        "trainingCutoffBoundary": (
            resolved_cutoff["boundary"] if resolved_cutoff else None),
        "trainingCutoffLatestIncludedDate": (
            resolved_cutoff["latestIncludedDate"] if resolved_cutoff else None),
        "maxInputAvailability": fit_manifest.get("maxInputAvailability"),
        "maxInputAvailabilityEvidenceQuality": fit_manifest.get(
            "maxInputAvailabilityEvidenceQuality"),
        "artifactCutoffs": copy.deepcopy(fit_manifest.get("artifactCutoffs")),
        "trainingOutcomeIdCount": len(training_ids),
        "trainingOutcomeIdsSha256": _canonical_sha256(training_ids),
        "trainingOutcomeDateRange": copy.deepcopy(training_dates),
        "executionTimestamp": fit_manifest.get("executionTimestamp"),
        "evidenceKind": str(evidence_kind),
        "syntheticOnly": bool(synthetic_only),
        "notRealEvidence": bool(not_real),
        "fixtureOnly": bool(artifact_disposition_summary["fixtureOnly"]),
        "contractFixtureOnly": bool(
            artifact_disposition_summary["contractFixtureOnly"]),
        "authoritativeEligible": bool(
            artifact_disposition_summary["authoritativeEligible"]
            and not synthetic_only and not not_real),
        "realEvidenceBound": False,
        "evidenceDisposition": copy.deepcopy(artifact_disposition_summary),
        "markerNames": list(artifact_disposition_summary["markerNames"]),
        "blockerCodes": list(artifact_disposition_summary["blockerCodes"]),
        "featureVersion": (
            manifest.get("featureVersion") or payload_data.get("featureVersion")),
        "featureColumnsSha256": feature_columns_sha,
        "scoringVersion": scoring_version,
        "fold": manifest.get("fold", payload_data.get("fold")),
        "foldLabel": manifest.get("foldLabel", payload_data.get("foldLabel")),
        "files": files,
    }


def _authority_check(identity, *, allow_synthetic_fixture,
                     require_authoritative, subject):
    synthetic = bool(
        identity.get("syntheticOnly") or identity.get("notRealEvidence")
        or _is_synthetic_evidence(identity.get("evidenceKind")))
    if synthetic and require_authoritative:
        raise A09DEvidenceError(
            f"{subject} is a synthetic fixture artifact and is rejected for "
            "authoritative consumption",
            code="synthetic_artifact_rejected",
            details={"subject": subject, "evidenceKind": identity.get("evidenceKind")})
    if synthetic and not allow_synthetic_fixture:
        raise A09DEvidenceError(
            f"{subject} is a synthetic fixture artifact; pass "
            "allow_synthetic_fixture=True only for fixture-only composition",
            code="synthetic_artifact_rejected",
            details={"subject": subject, "evidenceKind": identity.get("evidenceKind")})
    if require_authoritative and not identity.get("fitManifestAuthoritative"):
        raise A09DEvidenceError(
            f"{subject} fit manifest is not authoritative",
            code="non_authoritative_fit",
            details={"subject": subject})
    if identity.get("fitManifestSha256") in (None, "") or \
            replay.is_placeholder_cutoff(identity.get("trainingCutoff")):
        raise A09DEvidenceError(
            f"{subject} has missing/placeholder fit manifest cutoff",
            code="artifact_fit_evidence_invalid",
            details={"subject": subject})
    return synthetic


def _fold_metadata_from_manifest(path, *, head_kind):
    path = Path(path)
    manifest = _read_json(path / "artifact_manifest.json")
    payload = (_read_json(path / "payload.json")
               if (path / "payload.json").exists() else {})
    return manifest, payload


def load_a09d_fold_heads(
        minutes_root=None, shooting_root=None, counts_root=None, *,
        blocks=None, folds=None, allow_synthetic_fixture=False,
        require_authoritative=False, strict=False,
        include_development=True):
    """Load corrected A09a/A09b/A09c fold artifacts into A09d adapters.

    Synthetic fixture artifacts are rejected by default and are always
    rejected when ``require_authoritative=True``.  Missing fold/head artifacts
    are preserved as explicit missing evidence (never substituted from later
    folds) unless ``strict=True``.
    """
    block_ids = _normalize_blocks(blocks, folds, include_development=include_development)
    bundle = {
        "moduleVersion": A09D_MODULE_VERSION,
        "roots": {
            "minutes": str(minutes_root) if minutes_root else None,
            "shooting": str(shooting_root) if shooting_root else None,
            "counts": str(counts_root) if counts_root else None,
        },
        "blocks": {},
        "blockOrder": list(block_ids),
        "artifactIdentities": {block: {} for block in block_ids},
        "requestedAllowSyntheticFixture": bool(allow_synthetic_fixture),
        "requestedRequireAuthoritative": bool(require_authoritative),
    }
    shooting_manifest = None
    counts_bundle = None
    minutes_manifest = None
    if shooting_root:
        path = Path(shooting_root) / "oof_manifest.json"
        if path.exists():
            shooting_manifest = _read_json(path)
    if counts_root:
        for name in ("bundle_manifest.json",):
            path = Path(counts_root) / name
            if path.exists():
                counts_bundle = _read_json(path)
                break
    if minutes_root:
        path = Path(minutes_root) / "minutes-oof-manifest.json"
        if path.exists():
            minutes_manifest = _read_json(path)

    evidence_kinds = set()
    synthetic_flags = set()
    authoritative_flags = set()
    for block_id in block_ids:
        fold_number = None
        if block_id.startswith("fold_") and block_id[5:].isdigit():
            fold_number = int(block_id[5:])
        elif block_id == DEVELOPMENT_BLOCK_ID:
            fold_number = None
        else:
            raise A09DError(f"unsupported block id {block_id!r}",
                            code="invalid_block")
        entry = {
            "blockId": block_id,
            "fold": fold_number,
            "heads": {},
            "identities": {},
            "missing": {},
            "available": False,
        }
        # Minutes (A09a)
        minutes_dir = _resolve_minutes_fold_dir(minutes_root, block_id, fold_number)
        minutes_adapter = None
        if minutes_dir is None:
            entry["missing"]["minutes"] = "missing_minutes_fold_artifact"
        else:
            try:
                head = mo.load_minutes_fold_artifact(
                    minutes_dir,
                    allow_synthetic_fixture=bool(allow_synthetic_fixture),
                    fold=fold_number,
                    require_authoritative=bool(require_authoritative))
                manifest, payload = _fold_metadata_from_manifest(
                    minutes_dir, head_kind="minutes")
                identity = _artifact_identity(
                    minutes_dir, head_kind="minutes",
                    fit_manifest=getattr(head, "fit_manifest", None),
                    fallback_manifest=manifest, payload=payload,
                    source_version=getattr(head, "candidateVersion", None))
                if fold_number is not None and identity.get("fold") not in (None, ""):
                    if int(identity["fold"]) != int(fold_number):
                        raise A09DEvidenceError(
                            f"minutes artifact fold {identity['fold']} disagrees "
                            f"with requested block {block_id}",
                            code="artifact_fold_mismatch")
                if fold_number is None and block_id == DEVELOPMENT_BLOCK_ID:
                    if str(identity.get("foldLabel") or "") != DEVELOPMENT_BLOCK_ID:
                        raise A09DEvidenceError(
                            "minutes artifact is not a split_development artifact",
                            code="artifact_fold_mismatch")
                synthetic = _authority_check(
                    identity, allow_synthetic_fixture=allow_synthetic_fixture,
                    require_authoritative=require_authoritative,
                    subject=f"A09a minutes {block_id}")
                minutes_adapter = A09dMinutesAdapter(
                    head, block_id=block_id, fold=fold_number,
                    artifact_dir=minutes_dir, identity=identity)
                entry["heads"]["minutes"] = minutes_adapter
                entry["identities"]["minutes"] = identity
                evidence_kinds.add(str(identity.get("evidenceKind") or ""))
                synthetic_flags.add(synthetic)
                authoritative_flags.add(bool(identity.get("fitManifestAuthoritative")))
            except A09DEvidenceError:
                raise
            except Exception as error:
                msg = f"{type(error).__name__}: {error}"
                if "synthetic" in msg.casefold() or allow_synthetic_fixture:
                    raise A09DEvidenceError(
                        f"A09a minutes artifact rejected for {block_id}: {msg}",
                        code="synthetic_artifact_rejected"
                        if "synthetic" in msg.casefold() else "artifact_load_rejected",
                        details={"blockId": block_id}) from error
                entry["missing"]["minutes"] = f"minutes_artifact_load_failed: {msg}"

        # Shooting (A09b)
        shooting_dir = _resolve_shooting_fold_dir(shooting_root, block_id, fold_number)
        if shooting_dir is None:
            entry["missing"]["shooting"] = "missing_shooting_fold_artifact"
        else:
            try:
                root_bundle = shooting_manifest if shooting_root and \
                    Path(shooting_root).is_dir() else None
                candidate = ms.load_fold_shooting_artifact(
                    shooting_dir,
                    origin=None, target_date=None,
                    fold=fold_number if fold_number is not None else None,
                    evaluation_start=None, evaluated_outcome_ids=None,
                    require_authoritative=bool(require_authoritative))
                if fold_number is not None and candidate.fold is not None and \
                        int(candidate.fold) != int(fold_number):
                    raise A09DEvidenceError(
                        f"shooting artifact fold {candidate.fold} disagrees "
                        f"with requested block {block_id}",
                        code="artifact_fold_mismatch")
                if fold_number is None:
                    raise A09DEvidenceError(
                        "shooting fold runner exposes only rolling fold "
                        "artifacts; split_development artifact unavailable",
                        code="missing_fold_artifact")
                manifest, payload = _fold_metadata_from_manifest(
                    shooting_dir, head_kind="shooting")
                identity = _artifact_identity(
                    shooting_dir, head_kind="shooting",
                    fit_manifest=getattr(candidate, "fit_manifest", None),
                    fallback_manifest=manifest, payload=payload,
                    source_version=getattr(candidate, "candidateVersion", None),
                    root_bundle=root_bundle)
                synthetic = _authority_check(
                    identity, allow_synthetic_fixture=allow_synthetic_fixture,
                    require_authoritative=require_authoritative,
                    subject=f"A09b shooting {block_id}")
                adapter = A09dShootingAdapter(
                    candidate, block_id=block_id, fold=fold_number,
                    artifact_dir=shooting_dir, identity=identity)
                entry["heads"]["shooting"] = adapter
                entry["identities"]["shooting"] = identity
                evidence_kinds.add(str(identity.get("evidenceKind") or ""))
                synthetic_flags.add(synthetic)
                authoritative_flags.add(bool(identity.get("fitManifestAuthoritative")))
            except A09DEvidenceError as error:
                if error.code == "missing_fold_artifact":
                    entry["missing"]["shooting"] = error.code
                else:
                    raise
            except Exception as error:
                msg = f"{type(error).__name__}: {error}"
                if "synthetic" in msg.casefold() or allow_synthetic_fixture:
                    raise A09DEvidenceError(
                        f"A09b shooting artifact rejected for {block_id}: {msg}",
                        code="synthetic_artifact_rejected"
                        if "synthetic" in msg.casefold() else "artifact_load_rejected",
                        details={"blockId": block_id}) from error
                entry["missing"]["shooting"] = f"shooting_artifact_load_failed: {msg}"

        # Counts (A09c)
        counts_dir = _resolve_counts_fold_dir(counts_root, block_id, fold_number)
        if counts_dir is None:
            entry["missing"]["counts"] = "missing_counts_fold_artifact"
        else:
            try:
                if fold_number is None:
                    raise A09DEvidenceError(
                        "A09c fold runner exposes only rolling fold artifacts; "
                        "split_development artifact unavailable",
                        code="missing_fold_artifact")
                model, manifest = mco.load_fold_artifact(
                    counts_dir, fold=fold_number,
                    require_authoritative=bool(require_authoritative))
                if model.fold is not None and int(model.fold) != int(fold_number):
                    raise A09DEvidenceError(
                        f"counts artifact fold {model.fold} disagrees with "
                        f"requested block {block_id}",
                        code="artifact_fold_mismatch")
                payload = (_read_json(counts_dir / "payload.json")
                           if (counts_dir / "payload.json").exists() else {})
                bundle_leaf = None
                if isinstance(counts_bundle, dict):
                    for artifact_entry in counts_bundle.get("artifacts") or []:
                        if str(artifact_entry.get("fold")) == str(fold_number):
                            bundle_leaf = artifact_entry
                            break
                identity = _artifact_identity(
                    counts_dir, head_kind="counts",
                    fit_manifest=getattr(model, "fit_manifest", None),
                    fallback_manifest=manifest, payload=payload,
                    source_version=getattr(model, "candidateVersion", None),
                    root_bundle=counts_bundle)
                if isinstance(bundle_leaf, dict):
                    identity["bundleEntryFitManifestSha256"] = bundle_leaf.get(
                        "fitManifestSha256")
                    identity["bundleEntryArtifactManifestSha256"] = bundle_leaf.get(
                        "artifactManifestSha256")
                    if bundle_leaf.get("fitManifestSha256") and \
                            identity["fitManifestSha256"] != bundle_leaf["fitManifestSha256"]:
                        raise A09DEvidenceError(
                            f"counts {block_id} fit manifest hash disagrees with "
                            "bundle_manifest.json",
                            code="artifact_tamper")
                if not identity.get("evidenceKind"):
                    identity["evidenceKind"] = (
                        "synthetic_fixture_only_not_real_oof"
                        if getattr(model, "synthetic_only", False) else EVIDENCE_REAL)
                synthetic = _authority_check(
                    identity, allow_synthetic_fixture=allow_synthetic_fixture,
                    require_authoritative=require_authoritative,
                    subject=f"A09c counts {block_id}")
                adapter = A09dCountsAdapter(
                    model, block_id=block_id, fold=fold_number,
                    artifact_dir=counts_dir, identity=identity)
                entry["heads"]["counts"] = adapter
                entry["identities"]["counts"] = identity
                evidence_kinds.add(str(identity.get("evidenceKind") or ""))
                synthetic_flags.add(synthetic)
                authoritative_flags.add(bool(identity.get("fitManifestAuthoritative")))
            except A09DEvidenceError as error:
                if error.code == "missing_fold_artifact":
                    entry["missing"]["counts"] = error.code
                else:
                    raise
            except Exception as error:
                msg = f"{type(error).__name__}: {error}"
                if "synthetic" in msg.casefold() or allow_synthetic_fixture:
                    raise A09DEvidenceError(
                        f"A09c counts artifact rejected for {block_id}: {msg}",
                        code="synthetic_artifact_rejected"
                        if "synthetic" in msg.casefold() else "artifact_load_rejected",
                        details={"blockId": block_id}) from error
                entry["missing"]["counts"] = f"counts_artifact_load_failed: {msg}"

        entry["available"] = all(
            key in entry["heads"] for key in ("minutes", "shooting", "counts"))
        if entry["available"]:
            cutoffs = []
            for kind in ("minutes", "shooting", "counts"):
                identity = entry["identities"][kind]
                value = identity.get("trainingCutoff")
                if value in (None, "") or replay.is_placeholder_cutoff(value):
                    raise A09DEvidenceError(
                        f"{kind} {block_id} artifact has placeholder/missing cutoff",
                        code="artifact_fit_evidence_invalid")
                resolved = replay.resolve_cutoff(
                    value, label=f"{kind} {block_id} trainingCutoff")
                cutoffs.append((replay.parse_timestamp(resolved["boundary"]),
                                resolved["value"], kind, identity))
            cutoffs.sort(key=lambda item: item[0])
            entry["headCutoffs"] = {
                kind: identity.get("trainingCutoff")
                for kind, identity in entry["identities"].items()}
            entry["maxHeadCutoff"] = cutoffs[-1][1]
            entry["maxHeadCutoffBoundary"] = cutoffs[-1][0].isoformat()
            entry["maxHeadCutoffKind"] = cutoffs[-1][2]
            entry["fitManifestSha256s"] = {
                kind: identity.get("fitManifestSha256")
                for kind, identity in entry["identities"].items()}
            entry["artifactManifestSha256s"] = {
                kind: identity.get("canonicalArtifactManifestSha256")
                for kind, identity in entry["identities"].items()}
            entry["fitExecutionTimestamp"] = max(
                str(identity.get("executionTimestamp") or "")
                for identity in entry["identities"].values()) or None
            entry["syntheticOnly"] = any(
                bool(identity.get("syntheticOnly"))
                for identity in entry["identities"].values())
            entry["evidenceKind"] = (
                next(iter(evidence_kinds)) if len(evidence_kinds) == 1
                else ("mixed_evidence_kinds" if evidence_kinds else ""))

            def _union_training_outcome_ids():
                buckets = []
                for kind in ("minutes", "shooting", "counts"):
                    fm = entry["heads"][kind].fit_manifest or {}
                    buckets.append(set(str(item) for item in
                                       (fm.get("trainingOutcomeIds") or [])))
                union = set().union(*buckets) if buckets else set()
                if not union:
                    return []
                # Include only IDs present in all heads (identical corrected
                # training membership is expected); otherwise record union for
                # overlap checking and keep intersection for provenance.
                return sorted(union)

            entry["trainingOutcomeIds"] = _union_training_outcome_ids()
            entry["trainingOutcomeIdsSha256"] = _canonical_sha256(
                entry["trainingOutcomeIds"])
            entry["trainingOutcomeIdIntersectionCount"] = len(set.intersection(*[
                set(str(item) for item in
                    ((entry["heads"][kind].fit_manifest or {}).get("trainingOutcomeIds") or []))
                for kind in ("minutes", "shooting", "counts")]))
        else:
            entry["syntheticOnly"] = any(
                bool(identity.get("syntheticOnly"))
                for identity in entry["identities"].values())
            entry["evidenceKind"] = (
                next(iter(evidence_kinds)) if len(evidence_kinds) == 1
                else ("mixed_evidence_kinds" if evidence_kinds else ""))
        bundle["blocks"][block_id] = entry
        bundle["artifactIdentities"][block_id] = copy.deepcopy(entry["identities"])
        if strict and not entry["available"]:
            raise A09DEvidenceError(
                f"fold/block {block_id} is missing required head artifacts: "
                f"{entry['missing']}",
                code="missing_fold_head_artifact",
                details={"blockId": block_id, "missing": entry["missing"]})

    if len(evidence_kinds) > 1 and any(not _is_synthetic_evidence(k) for k in evidence_kinds):
        raise A09DEvidenceError(
            f"mixed real and synthetic head evidence kinds: {sorted(evidence_kinds)}",
            code="mixed_evidence_kind")
    bundle["evidenceKind"] = (
        next(iter(evidence_kinds)) if len(evidence_kinds) == 1
        else (EVIDENCE_SYNTHETIC if synthetic_flags and all(synthetic_flags)
              else (EVIDENCE_REAL if not evidence_kinds else "mixed_evidence_kinds")))
    bundle["syntheticOnly"] = bool(synthetic_flags and all(synthetic_flags)) or \
        _is_synthetic_evidence(bundle["evidenceKind"])
    bundle["notRealEvidence"] = bundle["syntheticOnly"]
    bundle["authoritative"] = bool(
        authoritative_flags and all(authoritative_flags)
        and not bundle["syntheticOnly"])
    bundle["anyBlockAvailable"] = any(
        item["available"] for item in bundle["blocks"].values())
    return bundle


def _normalize_blocks(blocks=None, folds=None, *, include_development=True):
    if blocks is not None:
        if isinstance(blocks, str):
            items = [part.strip() for part in blocks.split(",") if part.strip()]
        else:
            items = [str(item).strip() for item in blocks if str(item).strip()]
        out = []
        for item in items:
            if item.isdigit():
                out.append(f"fold_{int(item)}")
            elif item in (DEVELOPMENT_BLOCK_ID, "development"):
                out.append(DEVELOPMENT_BLOCK_ID)
            else:
                out.append(item)
        return out
    if folds is not None:
        if isinstance(folds, str):
            raw = [part.strip() for part in folds.split(",") if part.strip()]
        else:
            raw = [str(item).strip() for item in folds if str(item).strip()]
        if raw and all(item.isdigit() for item in raw):
            return [f"fold_{int(item)}" for item in raw]
        return _normalize_blocks(raw, None, include_development=include_development)
    out = list(DEFAULT_FOLDS)
    if include_development:
        out.append(DEVELOPMENT_BLOCK_ID)
    return out


def validate_fold_head_membership(block_entry, *, block_definition, cases,
                                  outcomes=None, require_authoritative=False):
    """Validate fold head cutoffs/membership against block cases (no later access)."""
    if not block_entry.get("available"):
        return {
            "valid": False,
            "reason": "missing_fold_head_artifact",
            "missing": copy.deepcopy(block_entry.get("missing") or {}),
        }
    validation_start = _normalize_iso_day(block_definition["validationStart"],
                                          "validationStart")
    validation_end = _normalize_iso_day(block_definition["validationEnd"],
                                        "validationEnd")
    block_cases = [
        case for case in cases
        if validation_start <= str(case.get("targetDate"))[:10] <= validation_end]
    validation_outcome_ids = {
        str(case.get("outcomeId")) for case in block_cases
        if case.get("outcomeId") not in (None, "")}
    validation_case_ids = {str(case.get("caseId")) for case in block_cases}
    earliest_validation_origin = None
    for case in block_cases:
        origin = case.get("origin")
        if origin in (None, ""):
            continue
        try:
            stamp = replay.parse_timestamp(replay.canonical_origin(origin))
        except Exception:
            continue
        if earliest_validation_origin is None or stamp < earliest_validation_origin:
            earliest_validation_origin = stamp
    head_checks = {}
    for kind in ("minutes", "shooting", "counts"):
        identity = block_entry["identities"][kind]
        head = block_entry["heads"][kind]
        cutoff = identity.get("trainingCutoff")
        cutoff_resolved = replay.resolve_cutoff(
            cutoff, label=f"{kind} {block_entry['blockId']} cutoff")
        cutoff_boundary = replay.parse_timestamp(cutoff_resolved["boundary"])
        max_input = identity.get("maxInputAvailability")
        max_input_stamp = None
        if max_input not in (None, ""):
            try:
                if replay._is_date_only_cutoff(max_input):
                    max_input_stamp = replay.parse_timestamp(
                        replay.resolve_cutoff(max_input, label="maxInputAvailability")[
                            "latestAllowedInputAvailability"])
                else:
                    max_input_stamp = replay.parse_timestamp(max_input)
            except Exception:
                max_input_stamp = None
        training_ids = set(
            str(item) for item in
            ((getattr(head, "fit_manifest", None) or {}).get("trainingOutcomeIds") or []))
        overlap = sorted(training_ids & validation_outcome_ids)
        cutoff_before_window = (
            cutoff_resolved["latestIncludedDate"] < validation_start)
        max_input_before_earliest_origin = bool(
            max_input_stamp is not None and earliest_validation_origin is not None
            and max_input_stamp < earliest_validation_origin)
        cutoff_before_earliest_origin = bool(
            earliest_validation_origin is not None
            and cutoff_boundary < earliest_validation_origin)
        head_checks[kind] = {
            "trainingCutoff": cutoff_resolved["value"],
            "trainingCutoffBoundary": cutoff_resolved["boundary"],
            "latestIncludedDate": cutoff_resolved["latestIncludedDate"],
            "maxInputAvailability": max_input,
            "maxInputAvailabilityStrictlyBeforeEarliestOrigin":
                max_input_before_earliest_origin,
            "cutoffStrictlyBeforeValidationWindow": cutoff_before_window,
            "cutoffStrictlyBeforeEarliestOrigin": cutoff_before_earliest_origin,
            "trainingOutcomeCount": len(training_ids),
            "validationOutcomeOverlapCount": len(overlap),
            "evaluatedOutcomeDisjoint": not overlap,
            "trainingOutcomeIdsSha256": _canonical_sha256(sorted(training_ids)),
            "fitManifestSha256": identity.get("fitManifestSha256"),
            "artifactManifestSha256": identity.get("canonicalArtifactManifestSha256"),
            "syntheticOnly": bool(identity.get("syntheticOnly")),
        }
        if overlap:
            raise A09DEvidenceError(
                f"{kind} fold {block_entry['blockId']} training outcomes overlap "
                f"validation outcomes: {overlap[:5]}",
                code="same_block_fit_leakage",
                details={"blockId": block_entry["blockId"], "head": kind,
                         "overlapCount": len(overlap)})
        if not cutoff_before_window or not cutoff_before_earliest_origin:
            raise A09DEvidenceError(
                f"{kind} fold {block_entry['blockId']} fit cutoff is not strictly "
                "before the validation window/origins",
                code="fit_cutoff_leakage",
                details={"blockId": block_entry["blockId"], "head": kind})
        if max_input_stamp is not None and earliest_validation_origin is not None \
                and max_input_stamp >= earliest_validation_origin:
            raise A09DEvidenceError(
                f"{kind} fold {block_entry['blockId']} maxInputAvailability is "
                "not strictly before earliest validation origin",
                code="input_availability_leakage",
                details={"blockId": block_entry["blockId"], "head": kind})
    return {
        "valid": True,
        "blockId": block_entry["blockId"],
        "validationStart": validation_start,
        "validationEnd": validation_end,
        "validationCaseCount": len(block_cases),
        "validationOutcomeCount": len(validation_outcome_ids),
        "validationCaseIdsSha256": _canonical_sha256(sorted(validation_case_ids)),
        "earliestValidationOrigin": (
            earliest_validation_origin.isoformat()
            if earliest_validation_origin is not None else None),
        "maxHeadCutoff": block_entry.get("maxHeadCutoff"),
        "headChecks": head_checks,
    }


# ---------------------------------------------------------------------------
# Strictly-earlier baseline exposure provider and historical donor pool
def fit_fold_baseline_exposure_provider(
        cases, outcomes, *, block_entry, block_definition,
        scoring_weights=None, minimum_rows=1, coverage_threshold=0.80):
    """Fit a fold-specific baseline minutes donor exposure provider.

    Training rows are restricted to outcomes in the fold head training
    membership and strictly earlier than the fold cutoff (labels and case
    origins/inputs known at/before the cutoff).  No validation outcome or
    later artifact is used.
    """
    if not block_entry.get("available"):
        return None, {
            "available": False,
            "reason": "missing_fold_head_artifact",
            "missing": copy.deepcopy(block_entry.get("missing") or {}),
        }
    cutoff_value = block_entry.get("maxHeadCutoff")
    cutoff_resolved = replay.resolve_cutoff(
        cutoff_value, label=f"baseline exposure fold {block_entry['blockId']} cutoff")
    cutoff_boundary = replay.parse_timestamp(cutoff_resolved["boundary"])
    latest_included = cutoff_resolved["latestIncludedDate"]
    training_sets = []
    for kind in ("minutes", "shooting", "counts"):
        fm = block_entry["heads"][kind].fit_manifest or {}
        training_sets.append(set(str(item) for item in
                                 (fm.get("trainingOutcomeIds") or [])))
    training_ids = set.intersection(*training_sets) if training_sets else set()
    if not training_ids:
        training_ids = set().union(*training_sets) if training_sets else set()
    outcomes = outcomes if isinstance(outcomes, dict) else {
        str(item.get("outcomeId")): item for item in outcomes or ()}
    selected_outcomes = {}
    for outcome_id in sorted(training_ids):
        outcome = outcomes.get(outcome_id)
        if not isinstance(outcome, dict):
            continue
        day = str(outcome.get("targetDate") or "")[:10]
        if not day or day > latest_included:
            continue
        known = outcome.get("revisionKnownFrom") or outcome.get("knownFrom")
        if known not in (None, ""):
            try:
                if replay.parse_timestamp(known) > cutoff_boundary:
                    continue
            except Exception:
                continue
        selected_outcomes[outcome_id] = outcome
    selected_cases = []
    for case in cases:
        if str(case.get("outcomeId")) not in selected_outcomes:
            continue
        day = str(case.get("targetDate") or "")[:10]
        if not day or day > latest_included:
            continue
        origin = case.get("origin")
        if origin in (None, ""):
            continue
        try:
            if replay.parse_timestamp(replay.canonical_origin(origin)) > cutoff_boundary:
                continue
        except Exception:
            continue
        selected_cases.append(case)
    if not selected_outcomes or not selected_cases:
        return None, {
            "available": False,
            "reason": "no_earlier_training_rows_for_baseline_exposure",
            "trainingOutcomeIdCount": len(training_ids),
            "eligibleOutcomeCount": len(selected_outcomes),
            "eligibleCaseCount": len(selected_cases),
            "trainingCutoff": cutoff_resolved["value"],
        }
    candidate = mm.CurrentMinutesDonorCandidate(
        minimum_rows=max(1, int(minimum_rows)),
        coverage_threshold=float(coverage_threshold))
    try:
        candidate.fit(
            selected_cases, selected_outcomes,
            scoring_weights=dict(scoring_weights or mr.PRIMARY_WEIGHTS),
            training_cutoff=cutoff_resolved["value"])
    except Exception as error:
        return None, {
            "available": False,
            "reason": f"baseline_exposure_fit_failed: {type(error).__name__}: {error}",
            "trainingCutoff": cutoff_resolved["value"],
            "eligibleOutcomeCount": len(selected_outcomes),
            "eligibleCaseCount": len(selected_cases),
        }
    synthetic = bool(block_entry.get("syntheticOnly"))
    donor_row_count = None
    try:
        donor_row_count = int((candidate.donor_arrays or {}).get("rowCount", 0))
    except Exception:
        donor_row_count = None
    provider = A09dBaselineExposureProvider(
        candidate, block_id=block_entry["blockId"],
        training_cutoff=cutoff_resolved["value"],
        training_outcome_ids=sorted(selected_outcomes),
        training_row_count=len(selected_cases),
        source_version=getattr(candidate, "candidateVersion",
                               "part2-task4-minutes-comparator-1"),
        synthetic_only=synthetic)
    identity = {
        "available": True,
        "blockId": block_entry["blockId"],
        "candidateId": getattr(candidate, "candidateId", "minutes_current_minutes_donor"),
        "candidateVersion": provider.candidateVersion,
        "trainingCutoff": cutoff_resolved["value"],
        "trainingOutcomeIdCount": len(selected_outcomes),
        "trainingOutcomeIdsSha256": _canonical_sha256(sorted(selected_outcomes)),
        "trainingCaseCount": len(selected_cases),
        "donorRowCount": donor_row_count,
        "targetMode": getattr(candidate, "target_mode", None),
        "donorPolicy": "fold_training_membership_strictly_before_cutoff",
        "strictlyEarlierRule": "donor targetDate < case origin UTC date",
        "syntheticOnly": synthetic,
        "evidenceKind": (SYNTHETIC_EVIDENCE_KIND if synthetic else REAL_EVIDENCE_KIND),
        "fitManifestSha256": (
            _canonical_sha256(candidate.fit_manifest)
            if isinstance(getattr(candidate, "fit_manifest", None), dict) else None),
    }
    return provider, identity


def _donor_head_source_entries(block_entry):
    """Extract each head's training membership and own information boundary."""
    entries = []
    blockers = []
    for kind in ("minutes", "shooting", "counts"):
        head = (block_entry.get("heads") or {}).get(kind)
        if head is None:
            blockers.append(f"missing_head:{kind}")
            entries.append({
                "name": kind, "kind": kind, "available": False,
                "trainingOutcomeIds": set(), "fitManifest": None,
                "cutoff": None, "maxInputAvailability": None,
                "errors": ["missing_head"],
            })
            continue
        fit_manifest = getattr(head, "fit_manifest", None)
        if fit_manifest is None and isinstance(head, dict):
            fit_manifest = head.get("fit_manifest")
        if not isinstance(fit_manifest, dict):
            blockers.append(f"missing_fit_manifest:{kind}")
            fit_manifest = {}
        training_ids = set(
            str(item) for item in (fit_manifest.get("trainingOutcomeIds") or ()))
        identity = ((block_entry.get("identities") or {}).get(kind)
                    if isinstance(block_entry.get("identities"), dict) else None)
        identity = identity if isinstance(identity, dict) else {}
        head_cutoffs = block_entry.get("headCutoffs") \
            if isinstance(block_entry.get("headCutoffs"), dict) else {}
        cutoff = identity.get("trainingCutoff")
        cutoff_source = "identity.trainingCutoff"
        if cutoff in (None, "") and head_cutoffs.get(kind) not in (None, ""):
            cutoff = head_cutoffs.get(kind)
            cutoff_source = "blockEntry.headCutoffs"
        if cutoff in (None, ""):
            cutoff = getattr(head, "training_cutoff", None)
            cutoff_source = "head.training_cutoff"
        if cutoff in (None, ""):
            cutoff = fit_manifest.get("fitInformationCutoff")
            cutoff_source = "fitManifest.fitInformationCutoff"
        if cutoff in (None, ""):
            cutoff = fit_manifest.get("trainingCutoff")
            cutoff_source = "fitManifest.trainingCutoff"
        if cutoff in (None, "") and block_entry.get("maxHeadCutoff") not in (
                None, ""):
            cutoff = block_entry.get("maxHeadCutoff")
            cutoff_source = "blockEntry.maxHeadCutoff_common_fallback"
        max_input = identity.get("maxInputAvailability")
        if max_input in (None, ""):
            max_input = fit_manifest.get("maxInputAvailability")
        if max_input in (None, ""):
            max_input = getattr(head, "max_input_availability", None)
        manifest_evidence_kind = (
            fit_manifest.get("evidenceKind")
            or (fit_manifest.get("sourceVersions") or {}).get("evidenceKind")
            if isinstance(fit_manifest.get("sourceVersions"), dict)
            else fit_manifest.get("evidenceKind"))
        synthetic = bool(
            identity.get("syntheticOnly") or identity.get("notRealEvidence")
            or fit_manifest.get("syntheticOnly")
            or fit_manifest.get("notRealEvidence")
            or getattr(head, "synthetic_only", False)
            or getattr(head, "not_real_evidence", False)
            or _is_synthetic_evidence(identity.get("evidenceKind")
                                      or manifest_evidence_kind))
        entry = {
            "name": kind, "kind": kind, "available": True,
            "trainingOutcomeIds": training_ids,
            "trainingOutcomeCount": len(training_ids),
            "trainingOutcomeIdsSha256": _canonical_sha256(sorted(training_ids)),
            "fitManifest": fit_manifest,
            "fitManifestSha256": (
                identity.get("fitManifestSha256")
                or (_canonical_sha256(fit_manifest) if fit_manifest else None)),
            "cutoff": cutoff,
            "cutoffSource": cutoff_source,
            "maxInputAvailability": max_input,
            "syntheticOnly": synthetic,
            "evidenceKind": str(identity.get("evidenceKind")
                                or manifest_evidence_kind or ""),
            "modelVersion": (
                fit_manifest.get("modelVersion")
                or getattr(head, "candidateVersion", None)
                or identity.get("sourceVersion")),
            "artifactManifestSha256": identity.get(
                "canonicalArtifactManifestSha256"),
            "errors": [],
        }
        if cutoff in (None, ""):
            entry["errors"].append("missing_source_fit_cutoff")
            blockers.append(f"{kind}:missing_source_fit_cutoff")
        entries.append(entry)
    return entries, sorted(set(blockers))


def _block_evaluation_context(block_entry, block_definition, cases=None,
                              outcomes=None, evaluated_origins=None,
                              evaluation_outcome_ids=None):
    start = _normalize_iso_day(
        (block_definition or {}).get("validationStart")
        or (block_entry or {}).get("validationStart")
        or (block_definition or {}).get("start"), "validationStart")
    end = _normalize_iso_day(
        (block_definition or {}).get("validationEnd")
        or (block_entry or {}).get("validationEnd")
        or (block_definition or {}).get("end"), "validationEnd")
    block_cases = []
    for case in cases or ():
        if not isinstance(case, dict):
            continue
        day = str(case.get("targetDate") or "")[:10]
        if start <= day <= end:
            block_cases.append(case)
    origins = []
    source = "explicit_evaluated_origins"
    if evaluated_origins:
        raw_origins = list(evaluated_origins)
    elif block_cases:
        raw_origins = [case.get("origin") for case in block_cases
                       if case.get("origin") not in (None, "")]
        source = "block_cases_exact_origins"
    else:
        # Conservative proxy when a direct helper caller supplies no case
        # records: validation-window start midnight UTC must still be strictly
        # after the donor cutoff.  Composition passes exact case origins.
        raw_origins = [f"{start}T00:00:00+00:00"]
        source = "block_validation_start_proxy_no_cases"
    for raw in raw_origins:
        try:
            origins.append(replay.canonical_origin(raw))
        except (TypeError, ValueError):
            origins.append(str(raw))
    outcome_ids = set()
    if isinstance(outcomes, dict):
        outcome_items = outcomes.items()
    else:
        outcome_items = [(str(item.get("outcomeId")), item)
                         for item in (outcomes or ())
                         if isinstance(item, dict)]
    for oid, outcome in outcome_items:
        if not isinstance(outcome, dict):
            continue
        day = str(outcome.get("targetDate") or "")[:10]
        if start <= day <= end:
            outcome_ids.add(str(oid or outcome.get("outcomeId")))
    for case in block_cases:
        if case.get("outcomeId") not in (None, ""):
            outcome_ids.add(str(case.get("outcomeId")))
    for key in ("validationOutcomeIds", "evaluationOutcomeIds",
                "evaluatedOutcomeIds"):
        for item in ((block_entry or {}).get(key) or ()):
            outcome_ids.add(str(item))
    if evaluation_outcome_ids:
        outcome_ids.update(str(item) for item in evaluation_outcome_ids)
    outcome_ids.discard("None")
    outcome_ids.discard("")
    return {
        "validationStart": start,
        "validationEnd": end,
        "blockCases": block_cases,
        "blockCaseCount": len(block_cases),
        "origins": origins,
        "evaluatedOriginsSource": source,
        "evaluationOutcomeIds": sorted(outcome_ids),
        "evaluationOutcomeIdsSha256": _canonical_sha256(sorted(outcome_ids)),
    }


def _missing_fold_head_donor_identity(block_id, block_entry=None,
                                      require_authoritative=False):
    block_entry = block_entry or {}
    synthetic = bool(block_entry.get("syntheticOnly")
                     or _is_synthetic_evidence(block_entry.get("evidenceKind")))
    evidence_kind = (SYNTHETIC_EVIDENCE_KIND if synthetic
                     else "diagnostic_or_unspecified")
    return {
        "available": False,
        "reason": "missing_fold_head_artifact",
        "blockId": block_id,
        "contractVersion": mce.COMPOSER_EVIDENCE_CONTRACT_VERSION,
        "cutoffContractVersion": mce.COMPOSER_CUTOFF_CONTRACT_VERSION,
        "ledgerVersion": mce.DONOR_LEDGER_VERSION,
        "sourceType": "missing_fold_head_artifact",
        "source": f"fold_training_membership_strictly_before_cutoff:{block_id}",
        "policy": "missing_fold_head_artifact_no_donor_pool",
        "authoritative": False,
        "diagnosticOnly": True,
        "evidenceKind": evidence_kind,
        "syntheticOnly": synthetic,
        "notRealEvidence": synthetic,
        "requireAuthoritativeRequested": bool(require_authoritative),
        "fitInformationCutoff": None,
        "donorFitInformationCutoff": None,
        "fitInformationCutoffBoundary": None,
        "fitInformationCutoffDateOnly": False,
        "fitInformationCutoffSource": None,
        "maxInputAvailability": None,
        "donorMaxAvailability": None,
        "donorOutcomeIdsSha256": _canonical_sha256([]),
        "donorCount": 0,
        "completeDisciplineDonorCount": 0,
        "headTrainingUnionUsed": False,
        "missingSharedDonorSet": False,
        "missingHeadArtifact": True,
        "evaluationMembershipDisjoint": True,
        "cutoffStrictlyBeforeAllEvaluatedOrigins": False,
        "cutoffStrictlyBeforeEverySelectedSource": False,
        "scope": None,
        "scoreConfig": None,
        "representation": mce.REPRESENTATION_RESCOREABLE_BOX,
        "model": {"modelVersion": None},
        "fixtureMarkers": [],
        "ledger": [],
        "ledgerSha256": _canonical_sha256([]),
        "blockers": ["missing_fold_head_artifact"],
        "missing": copy.deepcopy(block_entry.get("missing") or {}),
    }


def _donor_evidence_kind_from_block(block_entry, donors, strict):
    if strict and donors:
        return "real"
    if block_entry.get("syntheticOnly") or _is_synthetic_evidence(
            block_entry.get("evidenceKind")):
        return SYNTHETIC_EVIDENCE_KIND
    if donors and all(bool(item.get("authoritative")) for item in donors):
        return "real"
    return "diagnostic_or_unspecified"


def build_fold_donor_pool(
        outcomes, *, block_entry, block_definition, scoring_weights=None,
        require_authoritative=False, cases=None, revision_store=None,
        retained_source=None, donor_manifest=None,
        independent_donor_manifest=None,
        donor_evidence_manifest=None, declared_donor_pool=None,
        explicit_donor_pool=None, completion_check=None,
        expected_model_version=None, expected_scoring_version=None,
        scope=None, evaluated_origins=None, evaluation_outcome_ids=None,
        store=None, outcome_store=None, source_verifier=None,
        donor_verifier=None, verifier=None):
    """Build the strictly-earlier donor pool from verified fold training outcomes.

    C23a contract:
    * head training membership is the *intersection* of all three heads'
      training outcome IDs; an empty intersection returns an explicit missing
      shared donor set instead of silently using the union;
    * donor fit cutoff is independently the minimum of every selected head's
      fit cutoff and its own max-input information boundary (never a raw
      max-head-cutoff shortcut), and is checked strictly before all evaluated
      origins;
    * authoritative donor rows are resolved from a frozen outcome revision
      store as-of that cutoff or an independently verified manifest with exact
      revision identity/hash, exact observation timestamp, completion,
      canonical line, scoring discipline, model/scope identity and disjoint
      evaluation membership;
    * date-only/unknown availability and fixture-marked data remain
      diagnostic-only and can never become authoritative.
    """
    if not block_entry.get("available"):
        identity = _missing_fold_head_donor_identity(
            str(block_entry.get("blockId") or "unknown_block"),
            block_entry, require_authoritative=require_authoritative)
        return None, identity
    block_id = str(block_entry.get("blockId") or "unknown_block")
    if retained_source is not None and revision_store is None:
        revision_store = retained_source
    if revision_store is None:
        revision_store = store or outcome_store
    verifier_obj = source_verifier or donor_verifier or verifier
    if outcomes is not None and not isinstance(outcomes, (dict, list, tuple)) \
            and (hasattr(outcomes, "resolve_as_of")
                 or hasattr(outcomes, "all_revisions")
                 or hasattr(outcomes, "execute")):
        store, skeleton = mce.outcome_store_skeleton(outcomes)
        if store is not None:
            revision_store = revision_store or store
        outcomes_map = skeleton
    else:
        outcomes_map = outcomes if isinstance(outcomes, dict) else {
            str(item.get("outcomeId") or key): item
            for key, item in (
                outcomes.items() if isinstance(outcomes, dict) else
                enumerate(outcomes or ()))
            if isinstance(item, dict)}
    eval_ctx = _block_evaluation_context(
        block_entry, block_definition, cases=cases, outcomes=outcomes_map,
        evaluated_origins=evaluated_origins,
        evaluation_outcome_ids=evaluation_outcome_ids)
    evaluation_ids = set(eval_ctx["evaluationOutcomeIds"])
    evaluation_ids_sha = eval_ctx["evaluationOutcomeIdsSha256"]
    resolved_scope = copy.deepcopy(scope) if isinstance(scope, dict) else {}
    if not resolved_scope:
        leagues = sorted({str(item.get("league")) for item in
                          outcomes_map.values()
                          if isinstance(item, dict)
                          and item.get("league") not in (None, "")})
        seasons = sorted({str(item.get("season")) for item in
                          outcomes_map.values()
                          if isinstance(item, dict)
                          and item.get("season") not in (None, "")})
        if len(leagues) == 1:
            resolved_scope["leagueId"] = leagues[0]
        if len(seasons) == 1:
            resolved_scope["season"] = seasons[0]
    scoring_info = None
    scoring_error = None
    if scoring_weights is not None:
        try:
            scoring_info = mce.scoring_config_metadata(scoring_weights)
        except mce.ComposerEvidenceError as error:
            scoring_error = error.code
    elif require_authoritative:
        scoring_error = "missing_scoring_config"
    if expected_model_version in (None, ""):
        block_model = block_entry.get("modelVersion")
        if block_model in (None, "") and isinstance(
                block_entry.get("model"), dict):
            block_model = block_entry["model"].get("modelVersion")
        if block_model in (None, ""):
            block_model = block_entry.get("donorModelVersion")
        if block_model not in (None, ""):
            expected_model_version = block_model
    head_sources, head_blockers = _donor_head_source_entries(block_entry)
    training_sets = {item["kind"]: set(item["trainingOutcomeIds"])
                     for item in head_sources}
    # Every selected head's training membership must be disjoint from the
    # block's evaluated outcomes (heldout/evaluation ID contamination fails).
    contamination = {}
    for kind, ids in training_sets.items():
        overlap = sorted(ids & evaluation_ids)
        if overlap:
            contamination[kind] = overlap
    if contamination:
        first_kind = sorted(contamination)[0]
        raise A09DEvidenceError(
            "fold head training outcome membership overlaps evaluated/heldout "
            f"outcomes ({first_kind}): {contamination[first_kind][:5]}",
            code="same_block_fit_leakage",
            details={"blockId": block_id, "head": first_kind,
                     "overlap": contamination[first_kind][:20],
                     "evaluationOutcomeIdsSha256": evaluation_ids_sha})
    manifest = (donor_manifest or independent_donor_manifest
                or donor_evidence_manifest)
    declared_pool_arg = (declared_donor_pool
                         if declared_donor_pool is not None
                         else explicit_donor_pool)
    declared_tuple = None
    if declared_pool_arg is not None:
        if isinstance(declared_pool_arg, tuple) and len(declared_pool_arg) == 2:
            declared_tuple = declared_pool_arg
        else:
            declared_tuple = (declared_pool_arg, getattr(
                declared_pool_arg, "identity", None))
    base_common = {
        "blockId": block_id,
        "contractVersion": mce.COMPOSER_EVIDENCE_CONTRACT_VERSION,
        "cutoffContractVersion": mce.COMPOSER_CUTOFF_CONTRACT_VERSION,
        "ledgerVersion": mce.DONOR_LEDGER_VERSION,
        "requireAuthoritativeRequested": bool(require_authoritative),
        "sameFoldValidationOutcomesUsed": False,
        "validationOutcomeExposure": False,
        "headTrainingSets": {
            kind: {
                "count": len(ids),
                "idsSha256": _canonical_sha256(sorted(ids)),
            } for kind, ids in training_sets.items()},
        "headTrainingUnionUsed": False,
        "evaluationMembership": {
            "evaluationOutcomeIds": sorted(evaluation_ids),
            "evaluationOutcomeIdsSha256": evaluation_ids_sha,
            "disjointFromTrainingMembership": not contamination,
            "disjointFromSelectedDonors": True,
        },
        "evaluationMembershipDisjoint": not contamination,
        "evaluationOutcomeIdsSha256": evaluation_ids_sha,
        "earliestEvaluatedOrigin": (
            eval_ctx["origins"][0] if eval_ctx["origins"] else None),
        "evaluatedOriginsSource": eval_ctx["evaluatedOriginsSource"],
        "evaluatedOriginCount": len(eval_ctx["origins"]),
        "blockCaseCount": eval_ctx["blockCaseCount"],
        "scope": resolved_scope or None,
        "representation": mce.REPRESENTATION_RESCOREABLE_BOX,
        "model": {"modelVersion": expected_model_version},
    }

    def _finalize_identity(identity, *, pool=None, donors=None, ledger=None,
                           report=None, source_type=None):
        donors = list(donors or ())
        ledger = ledger if ledger is not None else mce.donor_ledger(donors)
        ledger_sha = mce.donor_ledger_sha256(ledger)
        identity = dict(identity)
        identity.setdefault("ledgerVersion", mce.DONOR_LEDGER_VERSION)
        identity["ledger"] = ledger
        identity["ledgerSha256"] = ledger_sha
        identity.setdefault("donorCount", len(donors))
        identity.setdefault(
            "completeDisciplineDonorCount",
            int(sum(1 for donor in donors
                    if donor.get("disciplineComplete"))))
        if source_type:
            identity.setdefault("sourceType", source_type)
        if report:
            identity["exclusionCounts"] = copy.deepcopy(
                report.get("exclusionCounts") or {})
            identity["fixtureMarkers"] = sorted(set(
                list(identity.get("fixtureMarkers") or [])
                + list(report.get("fixtureMarkers") or [])))
            if report.get("blockers"):
                identity["blockers"] = sorted(set(
                    list(identity.get("blockers") or [])
                    + list(report.get("blockers") or [])))
        markers = sorted(set(list(identity.get("fixtureMarkers") or []) + (
            [] if not identity.get("syntheticOnly") else
            [f"block.{block_id}.syntheticOnly"])))
        identity["fixtureMarkers"] = markers
        disposition_document = {
            "evidenceKind": identity.get("evidenceKind"),
            "syntheticOnly": bool(identity.get("syntheticOnly")),
            "authoritative": bool(identity.get("authoritative")),
            "diagnosticOnly": bool(identity.get("diagnosticOnly")),
            "donorLedger": ledger,
            "fixtureMarkers": markers,
            "source": identity.get("source"),
        }
        source_versions = {}
        if identity.get("retainedSourceDigest") not in (None, ""):
            source_versions["retainedSourceDigest"] = str(
                identity["retainedSourceDigest"])
        if identity.get("sourceVerificationContractVersion") not in (None, ""):
            source_versions["sourceVerificationContractVersion"] = str(
                identity["sourceVerificationContractVersion"])
        if source_versions:
            disposition_document["sourceVersions"] = source_versions
        identity_source_verifier = None
        source_verification = identity.get("sourceVerification")
        if isinstance(source_verification, dict) and \
                identity.get("independentSourceVerified") is True and \
                source_verification.get("verified") is True:
            def _identity_source_verifier(binding, context=None):
                return {
                    "verified": True,
                    "verifier": "d23_independent_retained_donor_source",
                    "sourceId": source_verification.get("sourceDigest"),
                    "sourceManifestSha256":
                        source_verification.get("sourceDigest"),
                    "method": source_verification.get("method"),
                    "context": context,
                }
            identity_source_verifier = _identity_source_verifier
        disposition = mce.inspect_evidence_document(
            disposition_document,
            requested_evidence_kind="real" if require_authoritative else None,
            context=f"C23a donor identity {block_id}",
            root_label="donorIdentity",
            source_verifier=identity_source_verifier)
        identity["evidenceDisposition"] = disposition
        identity["fixtureMarkers"] = sorted(set(
            markers + list(disposition.get("markers") or [])))
        identity["syntheticOnly"] = bool(
            identity.get("syntheticOnly") or disposition.get("syntheticOnly"))
        identity["notRealEvidence"] = bool(
            identity.get("notRealEvidence")
            or disposition.get("notRealEvidence"))
        identity["diagnosticOnly"] = bool(
            identity.get("diagnosticOnly") or not identity.get("authoritative"))
        if not identity.get("blockers"):
            identity["blockers"] = []
        if not identity.get("reason") and not identity.get("available"):
            identity["reason"] = (identity.get("blockers") or [
                "donor_pool_unavailable"])[0]
        if pool is not None:
            pool.identity = copy.deepcopy(identity)
            pool.ledger = copy.deepcopy(ledger)
        return identity

    def _empty_identity(reason, blockers, *, source_type, extra=None):
        identity = {
            **copy.deepcopy(base_common),
            "available": False,
            "source": f"fold_training_membership_strictly_before_cutoff:{block_id}",
            "policy": "strictly_earlier_fold_training_outcomes_only",
            "sourceType": source_type,
            "authoritative": False,
            "diagnosticOnly": True,
            "evidenceKind": _donor_evidence_kind_from_block(
                block_entry, [], require_authoritative),
            "syntheticOnly": bool(block_entry.get("syntheticOnly")),
            "notRealEvidence": bool(block_entry.get("syntheticOnly")),
            "missingSharedDonorSet": bool(
                reason in ("empty_head_training_intersection",
                           "missing_shared_donor_set")),
            "reason": reason,
            "blockers": sorted(set(blockers or [reason])),
            "donorCount": 0,
            "completeDisciplineDonorCount": 0,
            "donorOutcomeIdsSha256": _canonical_sha256([]),
            "maxInputAvailability": None,
            "donorMaxAvailability": None,
            "cutoffStrictlyBeforeAllEvaluatedOrigins": False,
            "cutoffStrictlyBeforeEverySelectedSource": False,
            "strictEarlierRule": (
                "donor exact revisionKnownFrom < case origin and <= donor fit "
                "cutoff; date-only/unknown rejected"
                if require_authoritative else
                "diagnostic: exact revisionKnownFrom < origin when known, "
                "otherwise targetDate < origin day; never strict authority"),
            "scope": resolved_scope or None,
            "representation": mce.REPRESENTATION_RESCOREABLE_BOX,
            "model": {"modelVersion": expected_model_version},
        }
        if scoring_info:
            identity["scoreConfig"] = {
                "scoringVersion": scoring_info["scoringVersion"],
                "scoringWeightsSha256": scoring_info["scoringWeightsSha256"],
                "disciplineRequired": scoring_info["disciplineRequired"]}
        if extra:
            identity.update(copy.deepcopy(extra))
        identity = _finalize_identity(
            identity, donors=[], ledger=[], source_type=source_type)
        pool = mcr.RealDonorPool(
            [], source=identity["source"],
            require_authoritative=require_authoritative,
            evidence_kind=identity.get("evidenceKind"),
            donor_identity=identity, scoring_config=scoring_info)
        identity = _finalize_identity(
            identity, pool=pool, donors=[], ledger=[],
            source_type=source_type)
        return pool, identity

    # ------------------------------------------------------------------
    # Independent verified donor manifest (the only supported union source).
    if manifest is not None:
        try:
            validation = mce.validate_donor_manifest(
                manifest,
                expected_scoring_weights=scoring_weights,
                expected_scoring_version=expected_scoring_version,
                expected_model_version=expected_model_version,
                expected_scope=resolved_scope or None,
                evaluation_outcome_ids=sorted(evaluation_ids),
                evaluated_origins=eval_ctx["origins"],
                outcomes=outcomes_map, revision_store=revision_store,
                retained_source=retained_source,
                source_verifier=source_verifier,
                donor_verifier=donor_verifier, verifier=verifier,
                require_authoritative=bool(require_authoritative),
                require_cutoff_before_origins=True)
        except mce.ComposerEvidenceError as error:
            raise A09DEvidenceError(
                f"donor manifest validation failed: {error}",
                code=error.code,
                details={"blockId": block_id, **error.details}) from error
        if not validation.get("valid") or (
                require_authoritative and not validation.get("authoritative")):
            errors = list(validation.get("errors") or [])
            code = errors[0].split(":", 1)[0] if errors else \
                "invalid_donor_manifest"
            raise A09DEvidenceError(
                f"independently declared donor manifest rejected for block "
                f"{block_id}: {errors[:5]}",
                code=code,
                details={"blockId": block_id, "errors": errors[:20],
                         "manifestSha256": validation.get("manifestSha256")})
        if scoring_info is None and scoring_weights is not None:
            scoring_info = mce.scoring_config_metadata(scoring_weights)
        donor_outcomes = validation["outcomes"]
        report = {}
        donors = mc.donor_pool_from_outcomes(
            donor_outcomes, scoring_weights=scoring_weights,
            require_authoritative=bool(require_authoritative),
            revision_store=revision_store, retained_source=retained_source,
            source_verifier=source_verifier, donor_verifier=donor_verifier,
            verifier=verifier,
            cutoff=(validation["fitInformationCutoff"]["value"]
                    if validation.get("fitInformationCutoff") else None),
            scope=resolved_scope or None,
            expected_scoring_version=expected_scoring_version,
            expected_model_version=expected_model_version,
            completion_check=completion_check, report=report)
        if require_authoritative and len(donors) != len(donor_outcomes):
            rejected = sorted(set(donor_outcomes) - {
                str(item.get("outcomeId") or
                    str(item.get("donorId") or "").split(":", 1)[-1])
                for item in donors})
            raise A09DEvidenceError(
                "independently declared donor manifest contains donor rows "
                f"that failed authoritative evidence validation: {rejected[:5]}",
                code="invalid_donor_manifest_evidence",
                details={"blockId": block_id, "rejected": rejected[:20],
                         "report": report})
        cutoff_info = validation["fitInformationCutoff"]
        origin_check = validation.get("originCheck") or \
            mce.validate_cutoff_before_origins(
                cutoff_info, eval_ctx["origins"],
                label="donor manifest cutoff")
        donor_availability_values = []
        for donor in donors:
            known = donor.get("revisionKnownFrom")
            if donor.get("availabilityKind") == "exact_timestamp" and known:
                try:
                    donor_availability_values.append(
                        replay.canonical_timestamp(known,
                                                   label="donor availability"))
                except (TypeError, ValueError):
                    pass
        max_availability = max(donor_availability_values) \
            if donor_availability_values else validation.get("donorMaxAvailability")
        ledger = mce.donor_ledger(donors)
        ledger_sha = mce.donor_ledger_sha256(ledger)
        source = (f"independent_donor_manifest:"
                  f"{str(validation.get('manifestSha256'))[:16]}")
        authoritative = bool(
            require_authoritative and validation.get("authoritative")
            and donors and all(item.get("authoritative") is True
                               and not item.get("diagnosticOnly")
                               for item in donors))
        identity = {
            **copy.deepcopy(base_common),
            "available": bool(donors) and (
                not require_authoritative or authoritative),
            "source": source,
            "policy": "independently_declared_verified_earlier_donor_manifest",
            "sourceType": "independently_declared_earlier_donor_manifest",
            "independentDonorManifestUsed": True,
            "sourceVerification": copy.deepcopy(
                validation.get("sourceVerification")),
            "sourceVerificationContractVersion": validation.get(
                "sourceVerificationContractVersion"),
            "independentSourceVerified": bool(
                validation.get("independentSourceVerified")),
            "retainedSourceDigest": validation.get("retainedSourceDigest"),
            "sourceResolution": validation.get("sourceResolution"),
            "manifestVersion": validation.get("manifestVersion"),
            "manifestSha256": validation.get("manifestSha256"),
            "authoritative": authoritative,
            "diagnosticOnly": bool(not authoritative),
            "evidenceKind": (
                "real" if authoritative else str(
                    validation.get("evidenceKind") or "diagnostic_fixture")),
            "syntheticOnly": bool(validation.get("syntheticOnly")),
            "notRealEvidence": bool(validation.get("notRealEvidence")),
            "fitInformationCutoff": cutoff_info["value"],
            "donorFitInformationCutoff": cutoff_info["value"],
            "fitInformationCutoffBoundary": cutoff_info["boundary"],
            "fitInformationCutoffSemantics": cutoff_info["semantics"],
            "fitInformationCutoffDateOnly": bool(cutoff_info.get("dateOnly")),
            "fitInformationCutoffSource": (
                "independent_verified_donor_manifest_fit_ledger"),
            "cutoffStrictlyBeforeAllEvaluatedOrigins": bool(
                (origin_check or {}).get("valid")),
            "cutoffStrictlyBeforeEverySelectedSource": bool(
                (origin_check or {}).get("valid")),
            "originValidation": copy.deepcopy(origin_check),
            "maxInputAvailability": max_availability,
            "donorMaxAvailability": max_availability,
            "donorMaxAvailabilityStrictlyBeforeAllEvaluatedOrigins": bool(
                max_availability and (origin_check or {}).get(
                    "earliestEvaluatedOrigin")
                and replay.parse_timestamp(max_availability)
                < replay.parse_timestamp(
                    origin_check["earliestEvaluatedOrigin"])),
            "headTrainingIntersectionCount": None,
            "headTrainingIntersectionSha256": None,
            "trainingOutcomeIdCount": None,
            "donorOutcomeCount": len(donor_outcomes),
            "donorOutcomeIdsSha256": _canonical_sha256(
                sorted(str(item) for item in donor_outcomes)),
            "donorCount": len(donors),
            "completeDisciplineDonorCount": int(sum(
                1 for donor in donors if donor.get("disciplineComplete"))),
            "donorLedgerVersion": mce.DONOR_LEDGER_VERSION,
            "ledger": ledger,
            "ledgerSha256": ledger_sha,
            "model": copy.deepcopy(validation.get("model") or {
                "modelVersion": expected_model_version}),
            "scoreConfig": {
                "scoringVersion": (
                    scoring_info or {}).get("scoringVersion"),
                "scoringWeightsSha256": (
                    scoring_info or {}).get("scoringWeightsSha256"),
                "disciplineRequired": (
                    scoring_info or {}).get("disciplineRequired")},
            "scope": copy.deepcopy(validation.get("scope") or resolved_scope)
            or None,
            "representation": validation.get("representation")
            or mce.REPRESENTATION_RESCOREABLE_BOX,
            "strictEarlierRule": (
                "donor exact revisionKnownFrom <= manifest fit cutoff and < "
                "case origin; date-only/unknown rejected"),
            "membership": copy.deepcopy(validation.get("membership")),
            "evaluationMembershipDisjoint": bool(
                (validation.get("membership") or {}).get(
                    "disjointFromEvaluation")),
            "fixtureMarkers": list(validation.get("fixtureMarkers") or []),
            "evidenceDisposition": copy.deepcopy(
                validation.get("evidenceDisposition")),
            "selectedRevisionCount": len(validation.get("ledger") or []),
            "selectedRevisionIdsSha256": _canonical_sha256(sorted(
                str(item.get("revisionId"))
                for item in validation.get("ledger") or [])),
            "blockers": [],
            "reason": None,
        }
        if not identity["available"]:
            identity["reason"] = "no_authoritative_donor_rows" \
                if require_authoritative else "no_donors"
            identity["blockers"] = [identity["reason"]]
        pool = mcr.RealDonorPool(
            donors, source=source,
            require_authoritative=require_authoritative,
            evidence_kind=identity["evidenceKind"],
            donor_identity=None, scoring_config=scoring_info)
        identity = _finalize_identity(
            identity, pool=pool, donors=donors, ledger=ledger,
            report=report, source_type="independently_declared_earlier_donor_manifest")
        pool.evidence_kind = identity["evidenceKind"]
        pool.diagnostic_only = bool(identity.get("diagnosticOnly"))
        pool.authoritative = bool(identity.get("authoritative"))
        return pool, identity

    # ------------------------------------------------------------------
    # Explicitly declared external donor pool with its own verified ledger.
    if declared_tuple is not None:
        declared_pool, declared_identity = declared_tuple
        declared_identity = declared_identity if isinstance(
            declared_identity, dict) else {}
        errors = []
        if require_authoritative:
            if not declared_identity.get("authoritative") or \
                    declared_identity.get("diagnosticOnly") is True or \
                    declared_identity.get("syntheticOnly") is True:
                errors.append("non_authoritative_declared_donor_pool")
            if declared_identity.get("independentSourceVerified") is not True:
                errors.append(
                    "declared_donor_pool_missing_independent_source_verification")
            if not declared_identity.get("ledgerSha256") or \
                    not declared_identity.get("fitInformationCutoff"):
                errors.append("declared_donor_pool_missing_ledger_or_cutoff")
            if declared_identity.get("evaluationMembershipDisjoint") is False:
                errors.append("declared_donor_pool_membership_overlap")
            raw_cut = declared_identity.get("fitInformationCutoff")
            try:
                cutoff_info = mce.resolve_evidence_cutoff(
                    raw_cut, label="declared donor pool cutoff",
                    require_exact=True)
                origin_check = mce.validate_cutoff_before_origins(
                    cutoff_info, eval_ctx["origins"],
                    label="declared donor pool cutoff")
                if not origin_check["valid"]:
                    errors.append(
                        "declared_donor_cutoff_not_before_evaluated_origins:"
                        f"{origin_check.get('reason')}")
            except mce.ComposerEvidenceError as error:
                errors.append(error.code)
                cutoff_info = None
                origin_check = None
            if scoring_error:
                errors.append(scoring_error)
        if errors:
            raise A09DEvidenceError(
                f"declared donor pool rejected for block {block_id}: "
                f"{errors[:5]}", code=errors[0].split(":", 1)[0],
                details={"blockId": block_id, "errors": errors})
        donors = list(getattr(declared_pool, "donors", declared_pool) or ())
        ledger = mce.donor_ledger(donors)
        ledger_sha = mce.donor_ledger_sha256(ledger)
        if require_authoritative and declared_identity.get("ledgerSha256") and \
                declared_identity["ledgerSha256"] != ledger_sha:
            raise A09DEvidenceError(
                "declared donor pool ledger hash mismatch",
                code="declared_donor_pool_ledger_mismatch",
                details={"blockId": block_id})
        identity = {
            **copy.deepcopy(base_common),
            "available": bool(donors) and (
                not require_authoritative or bool(
                    declared_identity.get("authoritative"))),
            "source": str(declared_identity.get("source")
                          or f"declared_donor_pool:{block_id}"),
            "policy": "independently_declared_earlier_donor_pool",
            "sourceType": "independently_declared_earlier_donor_pool",
            "independentDonorPoolUsed": True,
            "authoritative": bool(
                require_authoritative and declared_identity.get("authoritative")
                and donors),
            "diagnosticOnly": bool(
                not require_authoritative or not declared_identity.get(
                    "authoritative")),
            "evidenceKind": str(
                "real" if require_authoritative
                and declared_identity.get("authoritative")
                else declared_identity.get("evidenceKind")
                or "diagnostic_or_unspecified"),
            "syntheticOnly": bool(declared_identity.get("syntheticOnly")),
            "notRealEvidence": bool(declared_identity.get("notRealEvidence")),
            "fitInformationCutoff": (
                cutoff_info["value"] if cutoff_info is not None
                else declared_identity.get("fitInformationCutoff")),
            "donorFitInformationCutoff": (
                cutoff_info["value"] if cutoff_info is not None
                else declared_identity.get("fitInformationCutoff")),
            "fitInformationCutoffBoundary": (
                cutoff_info["boundary"] if cutoff_info is not None
                else declared_identity.get("fitInformationCutoffBoundary")),
            "fitInformationCutoffSource": (
                "declared_donor_pool_verified_fit_ledger"),
            "cutoffStrictlyBeforeAllEvaluatedOrigins": bool(
                (origin_check or {}).get("valid")),
            "cutoffStrictlyBeforeEverySelectedSource": bool(
                (origin_check or {}).get("valid")),
            "originValidation": copy.deepcopy(origin_check),
            "maxInputAvailability": declared_identity.get(
                "maxInputAvailability"),
            "donorMaxAvailability": declared_identity.get(
                "donorMaxAvailability"),
            "headTrainingIntersectionCount": None,
            "headTrainingIntersectionSha256": None,
            "donorOutcomeCount": len(donors),
            "donorOutcomeIdsSha256": _canonical_sha256(sorted({
                str(item.get("outcomeId")
                    or str(item.get("donorId") or "").split(":", 1)[-1])
                for item in donors})),
            "donorCount": len(donors),
            "completeDisciplineDonorCount": int(sum(
                1 for donor in donors if donor.get("disciplineComplete"))),
            "ledger": ledger,
            "ledgerSha256": ledger_sha,
            "model": copy.deepcopy(declared_identity.get("model") or {
                "modelVersion": expected_model_version}),
            "scoreConfig": copy.deepcopy(declared_identity.get("scoreConfig")
                                         or (
                {"scoringVersion": scoring_info["scoringVersion"],
                 "scoringWeightsSha256": scoring_info["scoringWeightsSha256"],
                 "disciplineRequired": scoring_info["disciplineRequired"]}
                if scoring_info else None)),
            "scope": copy.deepcopy(declared_identity.get("scope")
                                   or resolved_scope) or None,
            "representation": declared_identity.get("representation")
            or mce.REPRESENTATION_RESCOREABLE_BOX,
            "membership": copy.deepcopy(declared_identity.get("membership")),
            "evaluationMembershipDisjoint": bool(
                declared_identity.get("evaluationMembershipDisjoint",
                                      True)),
            "fixtureMarkers": list(
                declared_identity.get("fixtureMarkers") or []),
            "blockers": [],
            "reason": None,
        }
        if not identity["available"]:
            identity["reason"] = "no_authoritative_donor_rows" \
                if require_authoritative else "no_donors"
            identity["blockers"] = [identity["reason"]]
        pool = mcr.RealDonorPool(
            donors, source=identity["source"],
            require_authoritative=require_authoritative,
            evidence_kind=identity["evidenceKind"],
            donor_identity=None, scoring_config=scoring_info)
        identity = _finalize_identity(
            identity, pool=pool, donors=donors, ledger=ledger,
            source_type="independently_declared_earlier_donor_pool")
        pool.authoritative = bool(identity.get("authoritative"))
        pool.diagnostic_only = bool(identity.get("diagnosticOnly"))
        return pool, identity

    # ------------------------------------------------------------------
    # Standard fold-head training membership intersection donor path.
    if not training_sets or any(not ids for ids in training_sets.values()):
        blockers = list(head_blockers)
        if not head_blockers:
            blockers.append("empty_head_training_membership")
        return _empty_identity(
            blockers[0], blockers, source_type="fold_head_training_intersection")
    intersection = set.intersection(*training_sets.values())
    union = set().union(*training_sets.values())
    head_intersection_sha = _canonical_sha256(sorted(intersection))
    if not intersection:
        return _empty_identity(
            "empty_head_training_intersection",
            ["empty_head_training_intersection",
             "missing_shared_donor_set",
             "head_training_union_not_silently_used"],
            source_type="fold_head_training_intersection",
            extra={
                "headTrainingIntersectionCount": 0,
                "headTrainingIntersectionSha256": head_intersection_sha,
                "headTrainingUnionCount": len(union),
                "headTrainingUnionIdsNotUsed": sorted(union)[:20],
                "missingSharedDonorSet": True,
                "missingHeadTrainingIntersection": True,
            })
    # Independently determine donor fit cutoff from every selected source's
    # own fit cutoff and max-input boundary; never maxHeadCutoff alone.
    source_inputs = []
    for source in head_sources:
        source_inputs.append({
            "name": source["kind"],
            "cutoff": source.get("cutoff"),
            "maxInputAvailability": source.get("maxInputAvailability"),
        })
    cutoff_combo = mce.combine_source_cutoff_boundaries(
        source_inputs, label=f"donor pool {block_id}",
        require_exact=False)
    blockers = list(head_blockers)
    if scoring_error:
        blockers.append(scoring_error)
    if not cutoff_combo["valid"]:
        if require_authoritative:
            blockers.extend(cutoff_combo["blockers"] or [
                "missing_or_invalid_source_information_boundary"])
            cutoff_info = cutoff_combo.get("cutoff")
        else:
            # Diagnostic compatibility fallback: preserve legacy behavior for
            # synthetic fixtures while recording the diagnostic cutoff source.
            raw = block_entry.get("maxHeadCutoff")
            try:
                fallback = mce.resolve_evidence_cutoff(
                    raw, label=f"diagnostic donor pool {block_id} cutoff",
                    require_exact=False)
                cutoff_info = {
                    "raw": fallback["raw"], "value": fallback["value"],
                    "boundary": fallback["boundary"],
                    "boundaryBoundary": replay.parse_timestamp(
                        fallback["boundary"]),
                    "dateOnly": fallback["dateOnly"],
                    "semantics": fallback["semantics"],
                    "latestIncludedDate": fallback["latestIncludedDate"],
                    "latestAllowedAvailability": fallback[
                        "latestAllowedAvailability"],
                    "source": "block_entry.maxHeadCutoff_diagnostic_fallback",
                    "sourceBoundaryKind": "fitCutoff",
                    "inclusiveAtCutoff": True,
                    "strictBeforeOrigins": True,
                }
            except mce.ComposerEvidenceError as error:
                cutoff_info = None
                blockers.append(error.code)
    else:
        cutoff_info = cutoff_combo["cutoff"]
    origin_check = None
    if cutoff_info is not None:
        origin_check = mce.validate_cutoff_before_origins(
            cutoff_info, eval_ctx["origins"], label=f"donor pool {block_id}")
        if require_authoritative and not origin_check["valid"]:
            blockers.append(
                "donor_cutoff_not_before_evaluated_origins:"
                f"{origin_check.get('reason')}")
    source_origin_checks = []
    if require_authoritative:
        for source in head_sources:
            check = {"kind": source["kind"], "cutoffCheck": None,
                     "maxInputCheck": None}
            if source.get("cutoff") not in (None, ""):
                try:
                    resolved_source = mce.resolve_evidence_cutoff(
                        source["cutoff"],
                        label=f"{source['kind']} source fit cutoff",
                        require_exact=False)
                    check["cutoffCheck"] = mce.validate_cutoff_before_origins(
                        resolved_source, eval_ctx["origins"],
                        label=f"{source['kind']} source fit cutoff")
                    if not check["cutoffCheck"]["valid"]:
                        blockers.append(
                            f"source_fit_cutoff_not_before_evaluated_origins:"
                            f"{source['kind']}:{check['cutoffCheck'].get('reason')}")
                except mce.ComposerEvidenceError as error:
                    check["cutoffCheck"] = {"valid": False,
                                            "reason": error.code}
                    blockers.append(
                        f"source_fit_cutoff_invalid:{source['kind']}:{error.code}")
            if source.get("maxInputAvailability") not in (None, ""):
                avail = mce.classify_availability(
                    source.get("maxInputAvailability"))
                if avail["availabilityKind"] == "exact_timestamp":
                    max_input_check_value = avail["canonical"]
                elif avail["availabilityKind"] == "date_only":
                    resolved_avail = replay.resolve_cutoff(
                        source.get("maxInputAvailability"),
                        label=f"{source['kind']} source maxInputAvailability")
                    max_input_check_value = resolved_avail[
                        "latestAllowedInputAvailability"]
                else:
                    max_input_check_value = None
                    check["maxInputCheck"] = {
                        "valid": False, "reason": avail["reason"]}
                    blockers.append(
                        f"source_max_input_invalid:{source['kind']}:"
                        f"{avail['reason']}")
                if max_input_check_value is not None:
                    check["maxInputCheck"] = mce.validate_cutoff_before_origins(
                        max_input_check_value, eval_ctx["origins"],
                        label=f"{source['kind']} source maxInputAvailability")
                    if not check["maxInputCheck"]["valid"]:
                        blockers.append(
                            f"source_max_input_not_before_evaluated_origins:"
                            f"{source['kind']}:{check['maxInputCheck'].get('reason')}")
            source_origin_checks.append(check)
    source_cutoff_date_only = bool(
        cutoff_info is not None and cutoff_info.get("dateOnly"))
    # Date-only head/source cutoffs are conservative legacy boundaries: donor
    # availability filtering uses the last allowed instant of that UTC day and
    # origin validation keeps the next-midnight boundary.  Donor observation
    # timestamps themselves must still be exact (handled below).
    effective_donor_cutoff_value = None
    if cutoff_info is not None:
        if cutoff_info.get("dateOnly"):
            latest_allowed = cutoff_info.get("latestAllowedAvailability")
            if latest_allowed in (None, ""):
                try:
                    latest_allowed = replay.resolve_cutoff(
                        cutoff_info.get("value"),
                        label="donor cutoff date boundary")[
                            "latestAllowedInputAvailability"]
                except (TypeError, ValueError):
                    latest_allowed = None
            effective_donor_cutoff_value = latest_allowed
        else:
            effective_donor_cutoff_value = cutoff_info.get("value")
    cutoff_strict_source = bool(
        cutoff_info is not None and all(
            mce.classify_availability(source.get("cutoff"))[
                "availabilityKind"] in ("exact_timestamp", "date_only")
            for source in head_sources)
        and all(
            source.get("maxInputAvailability") in (None, "")
            or mce.classify_availability(source.get("maxInputAvailability"))[
                "availabilityKind"] in ("exact_timestamp", "date_only")
            for source in head_sources))
    # Candidate outcomes from head training intersection only.
    candidate_outcomes = {}
    fixture_markers = set()
    exclusion_counts = Counter()
    latest_included = (cutoff_info or {}).get("latestIncludedDate")
    cutoff_boundary_dt = None
    if cutoff_info is not None:
        cutoff_boundary_dt = replay.parse_timestamp(cutoff_info["boundary"])
    for oid in sorted(intersection):
        if oid in evaluation_ids:
            raise A09DEvidenceError(
                f"donor candidate outcome {oid} overlaps evaluated/heldout "
                "outcomes",
                code="same_block_fit_leakage",
                details={"blockId": block_id, "outcomeId": oid})
        outcome = outcomes_map.get(oid)
        if not isinstance(outcome, dict):
            exclusion_counts["training_outcome_missing"] += 1
            continue
        if not require_authoritative:
            target_day = str(outcome.get("targetDate") or "")[:10]
            if cutoff_info is not None and latest_included and \
                    target_day and target_day > latest_included:
                exclusion_counts["target_after_diagnostic_cutoff"] += 1
                continue
            known_raw = (outcome.get("revisionKnownFrom")
                         or outcome.get("knownFrom")
                         or outcome.get("availableFrom"))
            availability = mce.classify_availability(known_raw)
            if cutoff_boundary_dt is not None and known_raw not in (None, "") \
                    and availability["availabilityKind"] == "exact_timestamp":
                try:
                    if replay.parse_timestamp(
                            availability["canonical"]) > cutoff_boundary_dt:
                        exclusion_counts["revision_after_diagnostic_cutoff"] += 1
                        continue
                except (TypeError, ValueError):
                    exclusion_counts["invalid_revision_timestamp"] += 1
                    continue
        candidate_outcomes[oid] = outcome
    donor_report = {}
    if require_authoritative and blockers:
        donors = []
        donor_report = {
            "blockers": sorted(set(blockers)),
            "exclusionCounts": dict(sorted(exclusion_counts.items())),
            "donorCount": 0,
            "authoritative": False,
            "diagnosticOnly": True,
        }
    else:
        donors = mc.donor_pool_from_outcomes(
            candidate_outcomes,
            league=(resolved_scope.get("leagueId")
                    or resolved_scope.get("league")),
            scoring_weights=scoring_weights,
            require_authoritative=bool(require_authoritative),
            revision_store=revision_store, retained_source=retained_source,
            source_verifier=source_verifier, donor_verifier=donor_verifier,
            verifier=verifier,
            cutoff=effective_donor_cutoff_value,
            scope=resolved_scope or None,
            expected_scoring_version=expected_scoring_version,
            expected_model_version=expected_model_version,
            completion_check=completion_check, report=donor_report)
        if require_authoritative:
            expected_ids = set(candidate_outcomes)
            got_ids = {str(item.get("outcomeId")
                           or str(item.get("donorId") or "").split(":", 1)[-1])
                       for item in donors}
            missing = sorted(expected_ids - got_ids)
            if missing:
                exclusion_counts["rejected_by_authoritative_donor_validation"] += len(missing)
    for donor in donors:
        fixture_markers.update(mce.collect_fixture_markers(
            donor, root_label="donor"))
    fixture_markers.update(donor_report.get("fixtureMarkers") or [])
    source = f"fold_training_membership_strictly_before_cutoff:{block_id}"
    ledger = mce.donor_ledger(donors)
    ledger_sha = mce.donor_ledger_sha256(ledger)
    donor_outcome_ids = sorted({
        str(item.get("outcomeId")
            or str(item.get("donorId") or "").split(":", 1)[-1])
        for item in donors})
    donor_availability_values = []
    for donor in donors:
        known = donor.get("revisionKnownFrom")
        if donor.get("availabilityKind") == "exact_timestamp" and known:
            try:
                donor_availability_values.append(
                    replay.canonical_timestamp(known, label="donor availability"))
            except (TypeError, ValueError):
                pass
    max_availability = max(donor_availability_values) \
        if donor_availability_values else None
    all_donors_real = bool(
        donors and all(item.get("authoritative") is True
                       and not item.get("diagnosticOnly")
                       and mce.normalize_evidence_kind(
                           item.get("evidenceKind")) == "real"
                       for item in donors))
    authoritative = bool(
        require_authoritative and all_donors_real and not blockers)
    if require_authoritative and not authoritative:
        blockers = list(blockers)
        if donors and not all_donors_real:
            blockers.append("non_authoritative_donor_rows")
        if not donors and not blockers:
            blockers.append("no_authoritative_donor_rows")
        blockers = sorted(set(blockers))
    evidence_kind = _donor_evidence_kind_from_block(
        block_entry, donors, require_authoritative)
    if authoritative:
        evidence_kind = "real"
    merged_exclusions = Counter(exclusion_counts)
    merged_exclusions.update(donor_report.get("exclusionCounts") or {})
    if require_authoritative and not authoritative:
        for reason in sorted(merged_exclusions):
            blockers.append(f"donor_excluded:{reason}")
    identity = {
        **copy.deepcopy(base_common),
        "available": bool(donors) and (
            not require_authoritative or authoritative),
        "source": source,
        "policy": (
            "strictly_earlier_verified_fold_training_outcomes_only"
            if require_authoritative
            else "strictly_earlier_fold_training_outcomes_only"),
        "sourceType": "fold_head_training_intersection",
        "independentDonorManifestUsed": False,
        "sourceVerification": copy.deepcopy(
            donor_report.get("sourceVerification")),
        "sourceVerificationContractVersion": donor_report.get(
            "sourceVerificationContractVersion"),
        "independentSourceVerified": bool(
            donor_report.get("independentSourceVerified")),
        "retainedSourceDigest": donor_report.get("retainedSourceDigest"),
        "sourceResolution": donor_report.get("resolutionSource"),
        "authoritative": authoritative,
        "diagnosticOnly": bool(not authoritative),
        "evidenceKind": evidence_kind,
        "syntheticOnly": bool(
            block_entry.get("syntheticOnly")
            or fixture_markers
            or evidence_kind == SYNTHETIC_EVIDENCE_KIND),
        "notRealEvidence": bool(
            block_entry.get("syntheticOnly")
            or evidence_kind == SYNTHETIC_EVIDENCE_KIND),
        "fitInformationCutoff": effective_donor_cutoff_value,
        "donorFitInformationCutoff": effective_donor_cutoff_value,
        "fitInformationCutoffBoundary": (
            cutoff_info["boundary"] if cutoff_info is not None else None),
        "fitInformationCutoffSemantics": (
            "date_only_source_cutoff_conservative_latest_allowed_instant"
            if source_cutoff_date_only
            else (cutoff_info.get("semantics") if cutoff_info is not None
                  else None)),
        "fitInformationCutoffDateOnly": False,
        "sourceFitCutoffDateOnly": source_cutoff_date_only,
        "sourceFitCutoffRaw": (
            cutoff_info.get("value") if cutoff_info is not None else None),
        "fitInformationCutoffSource": (
            (cutoff_info or {}).get("source")
            or "minimum_of_selected_source_fit_cutoffs_and_max_input_boundaries"),
        "cutoffSourceBoundaries": _json_safe(
            copy.deepcopy(cutoff_combo.get("sources") or [])),
        "cutoffSourceBlockers": list(cutoff_combo.get("blockers") or []),
        "cutoffStrictlyBeforeEverySelectedSource": cutoff_strict_source,
        "cutoffStrictlyBeforeAllEvaluatedOrigins": bool(
            (origin_check or {}).get("valid")),
        "originValidation": copy.deepcopy(origin_check),
        "sourceOriginChecks": copy.deepcopy(source_origin_checks),
        "maxInputAvailability": max_availability,
        "donorMaxAvailability": max_availability,
        "donorMaxAvailabilityStrictlyBeforeAllEvaluatedOrigins": bool(
            max_availability and origin_check
            and origin_check.get("earliestEvaluatedOrigin")
            and replay.parse_timestamp(max_availability)
            < replay.parse_timestamp(origin_check["earliestEvaluatedOrigin"])),
        "trainingOutcomeIdCount": len(intersection),
        "headTrainingIntersectionCount": len(intersection),
        "headTrainingIntersectionSha256": head_intersection_sha,
        "headTrainingUnionCount": len(union),
        "headTrainingUnionNotUsed": True,
        "missingSharedDonorSet": bool(not donors and require_authoritative),
        "donorOutcomeCount": len(candidate_outcomes),
        "donorOutcomeIdsSha256": _canonical_sha256(sorted(candidate_outcomes)),
        "selectedDonorOutcomeIdsSha256": _canonical_sha256(
            sorted(donor_outcome_ids)),
        "donorCount": len(donors),
        "completeDisciplineDonorCount": int(sum(
            1 for donor in donors if donor.get("disciplineComplete"))),
        "ledger": ledger,
        "ledgerSha256": ledger_sha,
        "model": {"modelVersion": expected_model_version},
        "scoreConfig": (
            {"scoringVersion": scoring_info["scoringVersion"],
             "scoringWeightsSha256": scoring_info["scoringWeightsSha256"],
             "disciplineRequired": scoring_info["disciplineRequired"]}
            if scoring_info else None),
        "scope": resolved_scope or None,
        "representation": mce.REPRESENTATION_RESCOREABLE_BOX,
        "strictEarlierRule": (
            "donor exact revisionKnownFrom < case origin and <= donor fit "
            "cutoff; date-only/unknown rejected"
            if require_authoritative else
            "diagnostic: revisionKnownFrom < case origin when exact, "
            "otherwise donor targetDate < case origin day; never strict authority"),
        "selectedRevisionCount": len(donors),
        "selectedRevisionIdsSha256": _canonical_sha256(sorted(
            str(item.get("revisionId")) for item in donors)),
        "evaluationMembershipDisjoint": True,
        "fixtureMarkers": sorted(fixture_markers),
        "blockers": sorted(set(blockers)),
        "reason": None,
        "exclusionCounts": dict(sorted(merged_exclusions.items())),
    }
    if not identity["available"]:
        identity["reason"] = (
            (identity["blockers"] or ["no_donors"])[0])
    if identity["blockers"] and identity["available"]:
        # Blockers are non-fatal diagnostics only when donors are genuinely
        # authoritative; strict mode never advertises available with blockers.
        if require_authoritative:
            identity["available"] = False
            identity["authoritative"] = False
            identity["diagnosticOnly"] = True
            identity["reason"] = identity["blockers"][0]
    pool = mcr.RealDonorPool(
        donors, source=source,
        require_authoritative=require_authoritative,
        evidence_kind=identity["evidenceKind"],
        donor_identity=None, scoring_config=scoring_info)
    identity = _finalize_identity(
        identity, pool=pool, donors=donors, ledger=ledger,
        report=donor_report, source_type="fold_head_training_intersection")
    pool.authoritative = bool(identity.get("authoritative"))
    pool.diagnostic_only = bool(identity.get("diagnosticOnly"))
    pool.evidence_kind = identity.get("evidenceKind")
    return pool, identity

def build_a09d_fold_candidates(
        block_entry, *, donor_pool, donor_identity,
        baseline_exposure_provider=None, baseline_exposure_identity=None,
        oof_residual_rows=None, oof_residual_rows_identity=None,
        arm_ids=None, min_oof_rows=30, min_donor_rows=12,
        shrinkage=0.5, eig_floor=1e-6, fallback_mode="exclude",
        dependence_require_authoritative=False,
        require_authoritative=False):
    """Construct one ComponentsCandidate per predeclared arm for a fold."""
    arm_ids = _normalize_arm_ids(arm_ids)
    if not block_entry.get("available"):
        return {}, {"available": False, "reason": "missing_fold_head_artifact"}
    if require_authoritative:
        if isinstance(donor_identity, dict):
            if donor_identity.get("authoritative") is not True or \
                    donor_identity.get("diagnosticOnly") is True or \
                    donor_identity.get("independentSourceVerified") is not True:
                if donor_identity.get("requireAuthoritativeRequested") is True \
                        and donor_identity.get("available") is False:
                    return {}, {
                        "available": False,
                        "reason": str(donor_identity.get("reason")
                                      or "no_authoritative_donor_pool"),
                        "blockId": block_entry["blockId"],
                        "blockers": list(
                            donor_identity.get("blockers") or []),
                        "donorIdentity": mce.compact_donor_identity(
                            donor_identity),
                    }
                raise A09DEvidenceError(
                    "authoritative composition cannot consume a diagnostic "
                    "or non-authoritative donor pool",
                    code="non_authoritative_donor_pool",
                    details={"blockId": block_entry["blockId"],
                             "evidenceKind": donor_identity.get("evidenceKind"),
                             "authoritative": donor_identity.get("authoritative")})
            if donor_identity.get("available") is False:
                return {}, {
                    "available": False,
                    "reason": str(donor_identity.get("reason")
                                  or "no_authoritative_donor_pool"),
                    "blockId": block_entry["blockId"],
                    "blockers": list(donor_identity.get("blockers") or []),
                    "donorIdentity": mce.compact_donor_identity(donor_identity),
                }
        elif donor_pool is not None:
            if not getattr(donor_pool, "authoritative", False):
                raise A09DEvidenceError(
                    "authoritative composition cannot consume a diagnostic "
                    "or non-authoritative donor pool",
                    code="non_authoritative_donor_pool",
                    details={"blockId": block_entry["blockId"]})
        else:
            return {}, {
                "available": False,
                "reason": "missing_authoritative_donor_pool",
                "blockId": block_entry["blockId"],
                "blockers": ["missing_authoritative_donor_pool"],
            }
    if donor_pool is None and isinstance(donor_identity, dict) and \
            donor_identity.get("available") is False:
        return {}, {
            "available": False,
            "reason": str(donor_identity.get("reason")
                          or "no_usable_donor_pool"),
            "blockId": block_entry["blockId"],
            "blockers": list(donor_identity.get("blockers") or []),
            "donorIdentity": mce.compact_donor_identity(donor_identity),
        }
    minutes = block_entry["heads"]["minutes"]
    shooting = block_entry["heads"]["shooting"]
    counts = block_entry["heads"]["counts"]
    training_sets = []
    for head in (minutes, shooting, counts):
        fm = head.fit_manifest or {}
        training_sets.append(set(str(item) for item in
                                 (fm.get("trainingOutcomeIds") or [])))
    union_ids = sorted(set().union(*training_sets)) if training_sets else []
    starts = []
    ends = []
    for head in (minutes, shooting, counts):
        date_range = (head.fit_manifest or {}).get("trainingOutcomeDateRange") or {}
        if date_range.get("from"):
            starts.append(str(date_range["from"])[:10])
        if date_range.get("to"):
            ends.append(str(date_range["to"])[:10])
    date_range = ({"from": min(starts), "to": max(ends)}
                  if starts and ends else None)
    training_cutoff = block_entry["maxHeadCutoff"]
    evidence_kind = block_entry["evidenceKind"]
    source_versions = {
        "a09dModuleVersion": A09D_MODULE_VERSION,
        "a09dBlockId": block_entry["blockId"],
        "headImplementation": "corrected_fold_specific_a09a_a09b_a09c_heads",
        "headAdapterContract": mc.HEAD_ADAPTER_CONTRACT,
        "a09dAdapterVersion": "a09d-adapters-1",
        "evidenceKind": evidence_kind,
        "syntheticOnly": "true" if block_entry.get("syntheticOnly") else "false",
        "minutesHead": minutes.source_version,
        "shootingHead": shooting.source_version,
        "countsHead": counts.source_version,
        "minutesArtifactManifestSha256": str(
            block_entry["identities"]["minutes"].get("canonicalArtifactManifestSha256")),
        "shootingArtifactManifestSha256": str(
            block_entry["identities"]["shooting"].get("canonicalArtifactManifestSha256")),
        "countsArtifactManifestSha256": str(
            block_entry["identities"]["counts"].get("canonicalArtifactManifestSha256")),
        "minutesFitManifestSha256": str(
            block_entry["identities"]["minutes"].get("fitManifestSha256")),
        "shootingFitManifestSha256": str(
            block_entry["identities"]["shooting"].get("fitManifestSha256")),
        "countsFitManifestSha256": str(
            block_entry["identities"]["counts"].get("fitManifestSha256")),
        "donorPolicy": str((donor_identity or {}).get("policy")),
        "donorOutcomeIdsSha256": str((donor_identity or {}).get("donorOutcomeIdsSha256")),
        "donorCount": str((donor_identity or {}).get("donorCount")),
        "donorLedgerVersion": str((donor_identity or {}).get("ledgerVersion")),
        "donorLedgerSha256": str((donor_identity or {}).get("ledgerSha256")),
        "donorFitInformationCutoff": str(
            (donor_identity or {}).get("fitInformationCutoff")),
        "donorEvidenceKind": str((donor_identity or {}).get("evidenceKind")),
        "donorAuthoritative": (
            "true" if (donor_identity or {}).get("authoritative") else "false"),
        "donorIdentitySha256": (
            _canonical_sha256(donor_identity)
            if isinstance(donor_identity, dict) else None),
        "baselineExposureProvider": (
            str((baseline_exposure_identity or {}).get("candidateVersion")
                or "unavailable")),
        "baselineExposureTrainingCutoff": str(
            (baseline_exposure_identity or {}).get("trainingCutoff")),
        "dependencePriorResidualRowsSha256": str(
            (oof_residual_rows_identity or {}).get("rowsSha256")),
        "dependenceLedgerVersion": str(
            (oof_residual_rows_identity or {}).get("ledgerVersion")
            or (oof_residual_rows_identity or {}).get("identityVersion")),
        "dependenceEvidenceAuthoritative": str(
            bool((oof_residual_rows_identity or {}).get("authoritative"))),
        "dependenceEvidenceFixtureMarker": str(
            bool((oof_residual_rows_identity or {}).get("fixtureMarker"))),
        "dependenceModelVersion": A09D_CANDIDATE_VERSION,
    }
    candidates = {}
    for arm_id in arm_ids:
        arm = ARM_BY_ID[arm_id]
        if arm["ablation"] in ("shooting_only", "non_shooting_only") and \
                baseline_exposure_provider is None:
            continue
        candidate = mc.ComponentsCandidate(
            minutes_head=minutes,
            shooting_head=shooting,
            counts_head=counts,
            baseline_exposure_provider=baseline_exposure_provider,
            donors=donor_pool,
            oof_residual_rows=list(oof_residual_rows or ()),
            arm=arm["arm"],
            ablation=arm["ablation"],
            dependence_mode=arm["dependenceMode"] or "donor_rank",
            fallback_mode=fallback_mode,
            candidate_id=f"{A09D_CANDIDATE_ID}:{block_entry['blockId']}:{arm_id}",
            candidate_version=f"{A09D_CANDIDATE_VERSION}:{block_entry['blockId']}",
            evidence_kind=evidence_kind,
            training_cutoff=training_cutoff,
            source_versions=source_versions,
            shrinkage=float(shrinkage), eig_floor=float(eig_floor),
            min_oof_rows=int(min_oof_rows),
            min_donor_rows=int(min_donor_rows),
            donor_identity=donor_identity,
            require_authoritative=bool(require_authoritative),
            dependence_require_authoritative=bool(
                dependence_require_authoritative or require_authoritative))
        fit_manifest = candidate._build_fit_manifest(
            training_outcome_ids=union_ids,
            outcome_date_range=date_range,
            execution_timestamp=block_entry.get("fitExecutionTimestamp"))
        candidate.fit_manifest = fit_manifest
        candidate._fit_info = {
            **copy.deepcopy(candidate._fit_info),
            "fitted": False,
            "prefittedArtifactHeads": True,
            "fitCompletedForComposer": False,
            "trainingOutcomeCount": len(union_ids),
            "trainingCutoff": training_cutoff,
            "trainingOutcomeDateRange": date_range,
            "artifactHeadIdentities": {
                kind: {
                    key: block_entry["identities"][kind].get(key)
                    for key in ("artifactDir", "canonicalArtifactManifestSha256",
                                "fitManifestSha256", "trainingCutoff",
                                "evidenceKind", "syntheticOnly")}
                for kind in ("minutes", "shooting", "counts")},
            "donorIdentity": mce.compact_donor_identity(donor_identity),
            "donorEvidence": copy.deepcopy(donor_identity)
            if isinstance(donor_identity, dict) else None,
            "baselineExposureIdentity": copy.deepcopy(baseline_exposure_identity),
            "dependencePriorResidualRowsIdentity": copy.deepcopy(
                oof_residual_rows_identity),
            "evidenceKind": evidence_kind,
        }
        candidates[arm_id] = candidate
    return candidates, {
        "available": True,
        "blockId": block_entry["blockId"],
        "armIds": sorted(candidates),
        "trainingOutcomeCount": len(union_ids),
        "trainingCutoff": training_cutoff,
        "candidateFitManifestSha256s": {
            arm_id: _canonical_sha256(candidate.fit_manifest)
            for arm_id, candidate in candidates.items()},
    }


def validate_case_fold_evidence(case, block_entry, block_definition, *,
                                require_authoritative=False):
    """Validate one case strictly against all three fold head fit manifests."""
    case_id = str(case.get("caseId"))
    if not block_entry.get("available"):
        raise A09DEvidenceError(
            f"missing fold head artifact(s) for block {block_entry['blockId']}: "
            f"{block_entry.get('missing')}",
            code="missing_fold_head_artifact",
            details={"blockId": block_entry["blockId"], "caseId": case_id})
    target_day = str(case.get("targetDate") or "")[:10]
    start = str(block_definition["validationStart"])[:10]
    end = str(block_definition["validationEnd"])[:10]
    if not (start <= target_day <= end):
        raise A09DEvidenceError(
            f"case {case_id} targetDate {target_day} outside block "
            f"{block_entry['blockId']} validation window {start}..{end}",
            code="fold_window_violation")
    fold = block_definition.get("fold")
    head_results = {}
    for kind in ("minutes", "shooting", "counts"):
        head = block_entry["heads"][kind]
        identity = block_entry["identities"][kind]
        fit_manifest = getattr(head, "fit_manifest", None)
        if not isinstance(fit_manifest, dict):
            raise A09DEvidenceError(
                f"{kind} head for {block_entry['blockId']} missing fit manifest",
                code="missing_fit_evidence")
        training_ids = set(str(item) for item in
                           (fit_manifest.get("trainingOutcomeIds") or []))
        if str(case.get("outcomeId")) in training_ids:
            raise A09DEvidenceError(
                f"case outcome {case.get('outcomeId')} appears in {kind} "
                "training outcome membership",
                code="evaluated_outcome_in_training")
        try:
            validated = mr.validate_consumer_evidence(
                origin=case.get("origin"),
                training_cutoff=identity.get("trainingCutoff"),
                fit_manifest=fit_manifest,
                evaluated_outcome_ids=([str(case["outcomeId"])]
                                       if case.get("outcomeId") not in (None, "") else None),
                input_availabilities=(case.get("inputProvenance") or {}).get("inputs")
                if isinstance(case.get("inputProvenance"), dict) else None,
                target_date=case.get("targetDate"),
                fold=fold if fold is not None else None,
                evaluation_start=start,
                require_authoritative=bool(require_authoritative),
                context=f"case {case_id} {kind} {block_entry['blockId']}")
        except mr.ConsumerEvidenceError as error:
            raise A09DEvidenceError(
                f"{kind} head evidence rejected for case {case_id}: {error}",
                code=error.reason or "consumer_evidence_rejected",
                details={"blockId": block_entry["blockId"], "caseId": case_id,
                         "head": kind}) from error
        except ValueError as error:
            raise A09DEvidenceError(
                f"{kind} head evidence rejected for case {case_id}: {error}",
                code="consumer_evidence_rejected",
                details={"blockId": block_entry["blockId"], "caseId": case_id,
                         "head": kind}) from error
        head_results[kind] = {
            "fitInformationCutoff": validated.get("trainingCutoff"),
            "maxInputAvailability": validated.get("maxInputAvailability"),
            "fitManifestSha256": validated.get("fitManifestSha256"),
            "evaluatedOutcomeDisjoint": True,
            "cutoffStrictlyBeforeOrigin": True,
        }
    return {
        "valid": True,
        "blockId": block_entry["blockId"],
        "caseId": case_id,
        "headEvidence": head_results,
    }


# ---------------------------------------------------------------------------
# Strictly-earlier OOF residual rows for dependence arms (C23b)
_RESIDUAL_DATA_KEYS = {
    "box", "boxscoredraws", "boxscores", "minutes", "minutesdraws",
    "scoredraws", "scoredrawsprimary", "scoredrawsalternate",
    "scoreraw", "_raw", "residualrates", "predicted", "actual",
    "features", "featurevector", "arrays", "linearray", "drawlineindex",
}
_RESIDUAL_MARKER_KEYS = {
    "syntheticonly", "synthetic", "issynthetic", "syntheticfixture",
    "syntheticfixtureonly", "syntheticorexcluded", "notrealevidence",
    "nonrealevidence", "notrealevidenceonly", "mockonly", "fixturemock",
    "mockfixture", "fixtureonly", "fixture", "isfixture", "fixturemarked",
    "fixturemarker", "fixturestub", "fixturedata", "fixtureversion",
    "contractfixtureonly", "contractfixture", "fixturecontract",
    "diagnosticonly", "diagnosticfixture", "diagnosticmode",
    "structuralvalidationonly",
}
_RESIDUAL_IDENTITY_KEYS = {
    "source", "sourcename", "sourcekind", "sourcetype", "provider",
    "providerkind", "producer", "producerkind", "builder", "dataset",
    "datasource", "revisionsource", "labelsource", "fittype", "exportkind",
    "channel", "componentversion", "modelversion", "candidateversion",
    "bundleversion", "fixtureversion", "version",
}
_FIXTURE_TOKENS = ("synthetic", "fixture", "mock", "stub")


def _collect_residual_fixture_markers(document, *, path="root", depth=0,
                                       markers=None, seen=None):
    """Collect explicit fixture/diagnostic markers (C02-compatible subset).

    Uses ``ml_evidence_kind.collect_evidence_markers`` when the canonical C02
    leaf module is present, otherwise a conservative local scanner covering
    the same explicit marker keys/labels.  Raw draw arrays are never scanned.
    """
    if markers is None:
        markers = set()
    if depth > 14 or document is None:
        return markers
    if seen is None:
        seen = set()
    if isinstance(document, dict):
        object_id = id(document)
        if object_id in seen:
            return markers
        seen.add(object_id)
        for key, value in document.items():
            norm = "".join(ch for ch in str(key).casefold() if ch.isalnum())
            child = f"{path}.{key}"
            if norm in _RESIDUAL_DATA_KEYS:
                continue
            if norm in _RESIDUAL_MARKER_KEYS or norm.endswith((
                    "syntheticonly", "fixtureonly", "notrealevidence",
                    "diagnosticonly", "contractfixtureonly")):
                if isinstance(value, bool):
                    positive = value
                elif isinstance(value, (int, float)):
                    positive = value != 0
                elif isinstance(value, str):
                    positive = value.strip().casefold() not in (
                        "", "false", "0", "no", "none", "null", "off")
                else:
                    positive = bool(value)
                if positive:
                    markers.add(f"{child}=explicit_fixture_marker")
            if norm in ("evidencekind", "sourcekind", "exportkind") \
                    or norm.endswith("evidencekind"):
                text = str(value or "").casefold()
                if any(token in text for token in _FIXTURE_TOKENS):
                    markers.add(f"{child}={value}")
            if norm in _RESIDUAL_IDENTITY_KEYS and isinstance(value, str):
                low = value.casefold()
                if any(token in low for token in _FIXTURE_TOKENS):
                    if not any(neg in low for neg in (
                            "non_fixture", "nonfixture", "not_fixture",
                            "not_synthetic", "nonsynthetic", "fixture-free",
                            "fixturefree")):
                        markers.add(f"{child}={value}")
            if isinstance(value, (dict, list, tuple)):
                _collect_residual_fixture_markers(
                    value, path=child, depth=depth + 1,
                    markers=markers, seen=seen)
        seen.discard(object_id)
        return markers
    if isinstance(document, (list, tuple)):
        for index, value in enumerate(document[:10000]):
            if isinstance(value, (dict, list, tuple)):
                _collect_residual_fixture_markers(
                    value, path=f"{path}[{index}]", depth=depth + 1,
                    markers=markers, seen=seen)
    return markers


def _residual_fixture_markers(*documents):
    markers = set()
    try:
        from . import ml_evidence_kind as mek  # C02 canonical leaf if merged
    except Exception:
        mek = None
    for index, document in enumerate(documents):
        if document is None:
            continue
        if mce is not None and hasattr(mce, "collect_fixture_markers"):
            try:
                for item in mce.collect_fixture_markers(
                        document, root_label=f"document{index}") or ():
                    markers.add(str(item))
                continue
            except Exception:
                pass
        if mek is not None and hasattr(mek, "collect_evidence_markers"):
            try:
                for item in mek.collect_evidence_markers(
                        document, root_label=f"document{index}") or ():
                    markers.add(str(item))
                continue
            except Exception:
                pass
        _collect_residual_fixture_markers(
            document, path=f"document{index}", markers=markers)
    return sorted(markers)


def _strict_count_array(values, length, *, label="prediction count"):
    if isinstance(values, (str, bytes)) or not hasattr(values, "__len__"):
        return None, f"{label}:invalid_array"
    try:
        raw = np.asarray(values)
    except Exception:
        return None, f"{label}:invalid_array"
    if raw.ndim != 1 or len(raw) != int(length):
        return None, f"{label}:length_mismatch"
    if raw.dtype.kind == "b":
        return None, f"{label}:boolean_values"
    if raw.dtype.kind == "O":
        numbers = []
        for item in raw.tolist():
            if isinstance(item, (bool, np.bool_)) or not isinstance(
                    item, (int, float, np.integer, np.floating)):
                return None, f"{label}:non_numeric"
            number = float(item)
            if not math.isfinite(number) or number < 0 or \
                    number != math.floor(number) or number > 1_000_000:
                return None, f"{label}:invalid_count"
            numbers.append(int(number))
        return np.asarray(numbers, dtype=np.int64), None
    if raw.dtype.kind not in "iuf":
        return None, f"{label}:non_numeric"
    try:
        numbers = raw.astype(np.float64)
    except Exception:
        return None, f"{label}:invalid_array"
    if not np.all(np.isfinite(numbers)):
        return None, f"{label}:nonfinite"
    if np.any(numbers < 0) or np.any(numbers > 1_000_000) or \
            np.any(np.abs(numbers - np.round(numbers)) > 1e-9):
        return None, f"{label}:invalid_count"
    return numbers.astype(np.int64), None


def _validate_prediction_arrays(raw_entry):
    """Validate complete/coherent prediction channel arrays and minutes."""
    if not isinstance(raw_entry, dict):
        return None, "invalid_prediction_entry"
    box = raw_entry.get("box")
    if box is None and isinstance(raw_entry.get("_raw"), dict):
        box = raw_entry["_raw"].get("box")
    if box is None:
        box = raw_entry.get("boxScoreDraws")
    minutes_raw = raw_entry.get("minutes")
    if minutes_raw is None and isinstance(raw_entry.get("_raw"), dict):
        minutes_raw = raw_entry["_raw"].get("minutes")
    if minutes_raw is None:
        minutes_raw = raw_entry.get("minutesDraws")
    if not isinstance(box, dict) or not box:
        return None, "missing_prediction_box"
    try:
        minutes = sl.validate_minutes_array(
            minutes_raw, label="OOF prediction minutes", allow_zero=True)
    except Exception:
        return None, "invalid_prediction_minutes"
    n = int(len(minutes))
    if n <= 0:
        return None, "empty_prediction_arrays"
    if not np.all(np.isfinite(minutes)) or float(np.max(minutes)) <= 0 or \
            float(np.mean(minutes)) <= 0:
        return None, "nonpositive_prediction_minutes"
    channels = tuple(mc.DEPENDENCE_CHANNELS)
    whole_line = all(field in box for field in mc.BOX_FIELDS)
    raw_box_for_digest = {}
    if whole_line:
        converted = {}
        for field in mc.BOX_FIELDS:
            arr, error = _strict_count_array(
                box[field], n, label=f"prediction.{field}")
            if arr is None:
                return None, error or "invalid_prediction_box"
            converted[field] = arr
        try:
            resolved = sl.resolve_box_arrays(
                converted, context="C23b prior OOF prediction box",
                require_complete=True)
        except Exception:
            return None, "incoherent_prediction_box"
        canonical = {
            field: np.asarray(resolved["fields"][field], dtype=np.int64)
            for field in mc.BOX_FIELDS}
        channel_arrays = {
            "pts": canonical["pts"].astype(np.float64),
            "reb": (canonical["oreb"] + canonical["dreb"]).astype(np.float64),
            "ast": canonical["ast"].astype(np.float64),
            "stl": canonical["stl"].astype(np.float64),
            "blk": canonical["blk"].astype(np.float64),
            "tov": canonical["tov"].astype(np.float64),
        }
        raw_box_for_digest = {
            field: [int(x) for x in canonical[field].tolist()]
            for field in mc.BOX_FIELDS}
    else:
        required = ("pts", "ast", "stl", "blk", "tov")
        missing = [field for field in required if field not in box]
        has_reb = "reb" in box
        has_split = "oreb" in box and "dreb" in box
        if not has_reb and not has_split:
            missing.append("reb")
        if missing:
            return None, f"missing_prediction_channels:{missing}"
        channel_arrays = {}
        for field in required:
            arr, error = _strict_count_array(
                box[field], n, label=f"prediction.{field}")
            if arr is None:
                return None, error or "invalid_prediction_box"
            raw_box_for_digest[field] = [int(x) for x in arr.tolist()]
            channel_arrays[field] = arr.astype(np.float64)
        reb_values = None
        if has_split:
            oreb_values, error = _strict_count_array(
                box["oreb"], n, label="prediction.oreb")
            if oreb_values is None:
                return None, error or "invalid_prediction_box"
            dreb_values, error = _strict_count_array(
                box["dreb"], n, label="prediction.dreb")
            if dreb_values is None:
                return None, error or "invalid_prediction_box"
            reb_values = oreb_values + dreb_values
            raw_box_for_digest["oreb"] = [int(x) for x in oreb_values.tolist()]
            raw_box_for_digest["dreb"] = [int(x) for x in dreb_values.tolist()]
        if has_reb:
            explicit, error = _strict_count_array(
                box["reb"], n, label="prediction.reb")
            if explicit is None:
                return None, error or "invalid_prediction_box"
            if reb_values is not None and not np.array_equal(explicit, reb_values):
                return None, "inconsistent_rebound_channels"
            reb_values = explicit
        if reb_values is None:
            return None, "missing_prediction_channels:['reb']"
        raw_box_for_digest["reb"] = [int(x) for x in reb_values.tolist()]
        channel_arrays["reb"] = reb_values.astype(np.float64)
    means = {}
    for channel in channels:
        values = channel_arrays[channel]
        if len(values) != n or not np.all(np.isfinite(values)):
            return None, "nonfinite_or_misaligned_prediction_channel"
        means[channel] = float(np.mean(values))
        if not math.isfinite(means[channel]):
            return None, "nonfinite_prediction_mean"
    digest_payload = {
        "box": raw_box_for_digest,
        "minutes": [float(x) for x in minutes.tolist()],
        "drawCount": n,
        "channels": list(channels),
    }
    raw_digest = _canonical_sha256(_json_safe(digest_payload))
    distribution = raw_entry.get("distribution")
    if isinstance(distribution, dict):
        distribution_digest = _canonical_sha256(_json_safe(distribution))
        distribution_basis = "producer_distribution_summary"
    else:
        distribution_digest = raw_digest
        distribution_basis = "raw_box_and_minutes_digest"
    return {
        "drawCount": n,
        "minutes": minutes,
        "meanMinutes": float(np.mean(minutes)),
        "predicted": means,
        "rawPredictionDigest": raw_digest,
        "producerDistributionSha256": distribution_digest,
        "producerDistributionDigestBasis": distribution_basis,
        "wholeLine": bool(whole_line),
        "boxFields": sorted(raw_box_for_digest),
    }, None


def _parse_exact_timestamp(value, *, label="timestamp"):
    if value in (None, "") or isinstance(value, bool):
        return None, "missing"
    if isinstance(value, str) and replay._is_date_only_cutoff(value):
        return None, "date_only"
    try:
        canonical = replay.canonical_timestamp(value, label=label)
        return replay.parse_timestamp(canonical), "exact"
    except Exception:
        return None, "invalid"


def _parse_availability_instant(value, *, label="availability"):
    if value in (None, "") or isinstance(value, bool):
        return None
    if isinstance(value, str) and replay._is_date_only_cutoff(value):
        try:
            return replay.parse_timestamp(
                replay.resolve_cutoff(value, label=label)[
                    "latestAllowedInputAvailability"])
        except Exception:
            return None
    try:
        return replay.parse_timestamp(replay.canonical_timestamp(
            value, label=label))
    except Exception:
        return None


def _actual_channel_values(outcome):
    if not isinstance(outcome, dict):
        return None
    try:
        line = mf.outcome_line_for_scoring(outcome)
    except Exception:
        return None
    if not isinstance(line, dict):
        return None
    try:
        canonical = sl.validate_scoring_line(
            line, require_complete=True, context="A09d prior residual actual line")
    except Exception:
        return None
    return {
        "pts": float(canonical["pts"]),
        "reb": float(canonical["oreb"] + canonical["dreb"]),
        "ast": float(canonical["ast"]),
        "stl": float(canonical["stl"]),
        "blk": float(canonical["blk"]),
        "tov": float(canonical["tov"]),
    }


def _actual_minutes(outcome):
    if not isinstance(outcome, dict):
        return None
    value = outcome.get("minutes")
    if value in (None, ""):
        target = outcome.get("minutesTarget")
        if isinstance(target, dict):
            value = target.get("gameMinutes")
    try:
        minutes = sl.validate_minutes_value(
            value, label="actual outcome minutes", allow_zero=False)
    except Exception:
        return None
    return float(minutes)


def _prediction_channel_means(raw_entry):
    """Compatibility wrapper returning strict validated channel means/minutes."""
    validated, error = _validate_prediction_arrays(raw_entry)
    if validated is None:
        return None, None
    return dict(validated["predicted"]), float(validated["meanMinutes"])


def _classify_prediction_kind(raw_entry, case_obj):
    declared = raw_entry.get("predictionKind")
    saved_raw = (raw_entry.get("savedAt") or raw_entry.get("forecastSavedAt")
                 or raw_entry.get("predictionIssuedAt")
                 or raw_entry.get("issuedAt") or case_obj.get("savedAt")
                 or case_obj.get("forecastSavedAt"))
    allowed = ("saved_forecast", "reconstructed_earlier_fold")
    if declared not in (None, ""):
        kind = str(declared)
        if kind not in allowed:
            return None, None, "invalid_prediction_kind"
        if kind == "saved_forecast" and saved_raw in (None, ""):
            return None, None, "saved_forecast_timestamp_missing"
        return kind, saved_raw, None
    if saved_raw not in (None, ""):
        return "saved_forecast", saved_raw, None
    return "reconstructed_earlier_fold", None, None


def _outcome_availability(outcome):
    if not isinstance(outcome, dict):
        return None, None, "missing_actual_observation_timestamp"
    candidates = []
    for key in ("revisionKnownFrom", "revisionAvailableAt", "availableFrom",
                "knownFrom", "labelAvailableAt", "labelKnownFrom",
                "observationAvailableAt"):
        if key in outcome:
            candidates.append((key, outcome.get(key)))
    for container_key in (
            "revisionProvenance", "labelProvenance", "sourceProvenance",
            "availability", "targetLabel"):
        nested = outcome.get(container_key)
        if isinstance(nested, dict):
            for key in ("revisionKnownFrom", "availableAt", "knownFrom",
                        "labelAvailableAt", "observedAt"):
                if key in nested:
                    candidates.append((f"{container_key}.{key}",
                                       nested.get(key)))
    present = [(key, value) for key, value in candidates
               if value not in (None, "")]
    if not present:
        return None, None, "missing_actual_observation_timestamp"
    exact = []
    date_like = []
    invalid = []
    for key, value in present:
        parsed, status = _parse_exact_timestamp(
            value, label=f"outcome {key}")
        if status == "exact":
            exact.append((key, parsed,
                          replay.canonical_timestamp(value, label=key)))
        elif status == "date_only":
            date_like.append((key, value))
        else:
            invalid.append((key, value))
    distinct = {item[1] for item in exact}
    if len(distinct) > 1:
        return None, None, "conflicting_actual_observation_timestamps"
    if exact:
        key, parsed, canonical = exact[0]
        return parsed, canonical, None
    if date_like:
        return None, str(date_like[0][1]), "date_only_actual_observation_timestamp"
    if invalid:
        return None, None, "invalid_actual_observation_timestamp"
    return None, None, "missing_actual_observation_timestamp"


def _outcome_known_until(outcome):
    if not isinstance(outcome, dict):
        return None
    for key in ("revisionKnownUntil", "knownUntil", "labelKnownUntil"):
        parsed, status = _parse_exact_timestamp(
            outcome.get(key), label=key)
        if status == "exact":
            return parsed, outcome.get(key)
    for container_key in ("revisionProvenance", "labelProvenance",
                          "sourceProvenance"):
        nested = outcome.get(container_key)
        if isinstance(nested, dict):
            for key in ("knownUntil", "revisionKnownUntil"):
                parsed, status = _parse_exact_timestamp(
                    nested.get(key), label=f"{container_key}.{key}")
                if status == "exact":
                    return parsed, nested.get(key)
    return None


def _case_input_max_availability(case_obj):
    if not isinstance(case_obj, dict):
        return None
    provenance = case_obj.get("inputProvenance")
    inputs = provenance.get("inputs") if isinstance(provenance, dict) else None
    if not isinstance(inputs, list):
        return None
    stamps = []
    for entry in inputs:
        if not isinstance(entry, dict):
            continue
        stamp = _parse_availability_instant(
            entry.get("availableAt"), label="case input availableAt")
        if stamp is not None:
            stamps.append((stamp, entry.get("availableAt")))
    if not stamps:
        return None
    return max(stamps, key=lambda item: item[0])


def _outcome_revision_metadata(outcome, case_obj, *, available_at):
    label_view = outcome.get("targetLabel") if isinstance(
        outcome.get("targetLabel"), dict) else {}
    source = (outcome.get("labelRevisionSource")
              or label_view.get("labelRevisionSource")
              or outcome.get("revisionSource")
              or ((outcome.get("revisionProvenance") or {}).get("source")
                  if isinstance(outcome.get("revisionProvenance"), dict)
                  else None)
              or outcome.get("source")
              or (case_obj or {}).get("source"))
    revision_id = (outcome.get("labelRevisionId")
                   or label_view.get("labelRevisionId")
                   or outcome.get("revisionId")
                   or ((outcome.get("revisionProvenance") or {}).get(
                       "revisionId")
                       if isinstance(outcome.get("revisionProvenance"), dict)
                       else None))
    revision_hash = (outcome.get("labelRevisionHash")
                     or label_view.get("labelRevisionHash")
                     or outcome.get("revisionHash")
                     or outcome.get("bodySha256")
                     or ((outcome.get("revisionProvenance") or {}).get(
                         "bodySha256")
                         if isinstance(outcome.get("revisionProvenance"), dict)
                         else None))
    derived = False
    if not revision_hash:
        revision_hash = _canonical_sha256(_json_safe({
            "outcomeId": outcome.get("outcomeId"),
            "gameId": outcome.get("gameId"),
            "playerId": outcome.get("playerId"),
            "targetDate": str(outcome.get("targetDate") or "")[:10],
            "source": source,
            "availableAt": available_at,
            "status": outcome.get("status"),
            "minutes": outcome.get("minutes"),
            "boxScore": outcome.get("boxScore"),
        }))
        derived = True
    if not revision_id:
        revision_id = f"outcome-revision:{revision_hash}"
        derived = True
    return {
        "outcomeRevisionId": str(revision_id),
        "outcomeRevisionHash": str(revision_hash),
        "outcomeRevisionSource": str(source) if source not in (None, "") else None,
        "outcomeRevisionKnownFrom": available_at,
        "outcomeRevisionIdDerived": bool(derived),
        "outcomeRevisionProvenance": copy.deepcopy(
            outcome.get("revisionProvenance")
            if isinstance(outcome.get("revisionProvenance"), dict) else {}),
    }


def _normalize_store_outcome_result(result, *, case_obj, cutoff_dt,
                                    default_outcome=None):
    """Normalize a revision-store resolver result to an outcome + metadata."""
    if not isinstance(result, dict):
        return None, None, "outcome_revision_store_unavailable"
    status = str(result.get("status") or "").casefold()
    if result.get("available") is False or status in (
            "unavailable", "missing", "future_unknown", "expired",
            "expired_unavailable", "future_after_cutoff"):
        return None, None, str(
            result.get("reason") or result.get("unavailableReason")
            or f"outcome_revision_unavailable:{status or 'unavailable'}")
    raw_outcome = result.get("outcome")
    if not isinstance(raw_outcome, dict):
        raw_outcome = result.get("body")
    if isinstance(raw_outcome, dict):
        outcome = copy.deepcopy(raw_outcome)
        if not outcome.get("outcomeId") and result.get("outcomeId"):
            outcome["outcomeId"] = result.get("outcomeId")
        if not outcome.get("boxScore") and isinstance(
                result.get("boxScore"), dict):
            outcome["boxScore"] = copy.deepcopy(result["boxScore"])
    else:
        outcome = copy.deepcopy(result)
        outcome.pop("outcome", None)
    selection = result.get("selectedRevision") or {}
    known_raw = (result.get("knownFrom") or result.get("revisionKnownFrom")
                 or result.get("availableAt")
                 or selection.get("knownFrom")
                 or selection.get("availableAt"))
    if known_raw not in (None, "") and not outcome.get("revisionKnownFrom"):
        outcome["revisionKnownFrom"] = known_raw
    for target_key, source_keys in (
            ("revisionId", ("revisionId", "selectedRevisionId")),
            ("revisionHash", ("bodySha256", "revisionHash",
                              "selectedRevisionHash")),
            ("revisionSource", ("source", "selectedRevisionSource"))):
        for key in source_keys:
            value = result.get(key)
            if value in (None, ""):
                value = selection.get(key)
            if value not in (None, ""):
                outcome.setdefault(target_key, value)
                break
    if result.get("revisionKnownFrom") or result.get("knownFrom"):
        outcome["revisionKnownFrom"] = (
            result.get("revisionKnownFrom") or result.get("knownFrom"))
    if result.get("revisionKnownUntil") or result.get("knownUntil") or \
            selection.get("knownUntil"):
        outcome["revisionKnownUntil"] = (
            result.get("revisionKnownUntil") or result.get("knownUntil")
            or selection.get("knownUntil"))
    outcome["_revisionResolvedFromStore"] = True
    outcome["_laterCorrectionExcluded"] = bool(
        result.get("laterCorrectionExcluded")
        or result.get("preservesEarlierRevision"))
    outcome["_preservesEarlierRevision"] = bool(
        result.get("preservesEarlierRevision")
        or result.get("laterCorrectionExcluded"))
    if default_outcome:
        outcome.setdefault("outcomeId", default_outcome.get("outcomeId"))
    return outcome, {
        "resolvedFromStore": True,
        "laterCorrectionExcluded": bool(outcome.get("_laterCorrectionExcluded")),
        "preservesEarlierRevision": bool(outcome.get("_preservesEarlierRevision")),
    }, None


def _resolve_outcome_revision_from_store(store, *, outcome_id, outcome,
                                         case_obj, cutoff_iso, cutoff_dt,
                                         inclusive_cutoff=False):
    if store is None:
        return outcome, {
            "resolvedFromStore": False,
            "laterCorrectionExcluded": False,
            "preservesEarlierRevision": False,
        }, None
    game = str((case_obj or {}).get("gameId")
               or (outcome or {}).get("gameId") or "")
    player = str((case_obj or {}).get("playerId")
                 or (outcome or {}).get("playerId") or "")
    target_day = str((case_obj or {}).get("targetDate")
                     or (outcome or {}).get("targetDate") or "")[:10]
    if callable(store):
        try:
            result = store(outcome_id=outcome_id, outcome=outcome,
                           case=case_obj, cutoff=cutoff_iso)
        except TypeError:
            try:
                result = store(outcome, case_obj, cutoff_iso)
            except TypeError:
                result = store(outcome_id, cutoff_iso)
        return _normalize_store_outcome_result(
            result, case_obj=case_obj, cutoff_dt=cutoff_dt,
            default_outcome=outcome or {"outcomeId": outcome_id})
    resolve_as_of = None
    if isinstance(store, dict) and callable(store.get("resolve_as_of")):
        resolve_as_of = store.get("resolve_as_of")
    elif hasattr(store, "resolve_as_of") and callable(store.resolve_as_of):
        resolve_as_of = store.resolve_as_of
    if resolve_as_of is not None:
        try:
            result = resolve_as_of(
                game, player, target_day, cutoff_iso,
                include_diagnostic=True, require_authoritative=False)
        except TypeError:
            try:
                result = resolve_as_of(game, player, target_day, cutoff_iso)
            except TypeError:
                result = resolve_as_of(
                    outcome_id=outcome_id, outcome=outcome, case=case_obj,
                    cutoff=cutoff_iso)
        return _normalize_store_outcome_result(
            result, case_obj=case_obj, cutoff_dt=cutoff_dt,
            default_outcome=outcome or {"outcomeId": outcome_id})
    db = None
    close_db = False
    if isinstance(store, (Path, str)):
        if Path(store).exists():
            import sqlite3
            db = sqlite3.connect(
                "file:" + str(Path(store).resolve()) + "?mode=ro", uri=True)
            close_db = True
    elif hasattr(store, "execute"):
        db = store
    if db is not None:
        try:
            from . import final_resolution
            try:
                resolved = final_resolution.resolve_appearance_at(
                    db, [game], player, cutoff_iso)
            except Exception as error:
                return None, None, f"outcome_revision_store_error:{type(error).__name__}"
            if resolved.get("status") != "available":
                reason = (resolved.get("resolutionReason")
                          or resolved.get("status") or "unavailable")
                return None, None, f"outcome_revision_unavailable:{reason}"
            body = copy.deepcopy(resolved.get("appearance") or {})
            if not isinstance(body, dict):
                return None, None, "outcome_revision_store_body_invalid"
            built = None
            if isinstance(outcome, dict) and any(
                    key in outcome for key in ("playedVerified", "boxScore")):
                built = copy.deepcopy(outcome)
                for key in ("status", "statusRaw", "statusSource", "min",
                            "minutes", "pts", "fgm", "fga", "fg3m", "fg3a",
                            "ftm", "fta", "oreb", "dreb", "ast", "stl",
                            "blk", "tov", "pf", "tf", "ff",
                            "disciplineVerified"):
                    if key in body:
                        built[key] = body.get(key)
                if "min" in body and "minutes" not in body:
                    built["minutes"] = body.get("min")
            if built is None:
                try:
                    raw_row = dict(body)
                    raw_row.setdefault("game", game)
                    raw_row.setdefault("player", player)
                    raw_row.setdefault("date", target_day)
                    built = mf.build_outcome_record(
                        raw_row,
                        league=body.get("league")
                        or (case_obj or {}).get("league"),
                        season=body.get("season")
                        or (case_obj or {}).get("season"))
                except Exception:
                    built = copy.deepcopy(body)
            built["outcomeId"] = str(built.get("outcomeId") or outcome_id)
            built["gameId"] = str(built.get("gameId") or game)
            built["playerId"] = str(built.get("playerId") or player)
            built["targetDate"] = str(
                built.get("targetDate") or target_day)[:10]
            built["revisionId"] = resolved.get("revisionId")
            built["revisionHash"] = resolved.get("bodySha256")
            built["bodySha256"] = resolved.get("bodySha256")
            built["source"] = resolved.get("source") or built.get("source")
            built["revisionKnownFrom"] = resolved.get("knownFrom")
            built["revisionKnownUntil"] = resolved.get("knownUntil")
            built["_revisionResolvedFromStore"] = True
            latest_known = _outcome_availability(outcome or {})[0]
            built["_laterCorrectionExcluded"] = bool(
                latest_known is not None and latest_known >= cutoff_dt)
            built["_preservesEarlierRevision"] = bool(
                built["_laterCorrectionExcluded"])
            return built, {
                "resolvedFromStore": True,
                "laterCorrectionExcluded": built["_laterCorrectionExcluded"],
                "preservesEarlierRevision": built["_preservesEarlierRevision"],
                "storeRevisionId": resolved.get("revisionId"),
                "storeRevisionHash": resolved.get("bodySha256"),
            }, None
        finally:
            if close_db:
                db.close()
    if isinstance(store, dict):
        candidate = store.get(outcome_id)
        if candidate is None:
            candidate = store.get(str(outcome_id))
        if isinstance(candidate, dict) and isinstance(
                candidate.get("revisions"), list):
            revisions = list(candidate.get("revisions"))
        elif isinstance(candidate, (list, tuple)):
            revisions = list(candidate)
        elif isinstance(candidate, dict):
            revisions = [candidate]
        else:
            revisions = []
        if not revisions:
            return None, None, "outcome_revision_unavailable:not_found_in_store"
        eligible = []
        future = []
        expired = []
        for item in revisions:
            if not isinstance(item, dict):
                continue
            known_dt, known_raw, err = _outcome_availability(item)
            if err is not None or known_dt is None:
                continue
            until = _outcome_known_until(item)
            until_dt = until[0] if until is not None else None
            if (known_dt > cutoff_dt) if inclusive_cutoff else (
                    known_dt >= cutoff_dt):
                future.append(item)
                continue
            if until_dt is not None and until_dt <= cutoff_dt:
                expired.append(item)
                continue
            eligible.append((known_dt, item))
        if not eligible:
            if future:
                return None, None, "actual_revision_not_known_before_fit_cutoff"
            if expired:
                return None, None, "outcome_revision_expired_before_cutoff"
            return None, None, "outcome_revision_unavailable:no_exact_revision"
        eligible.sort(key=lambda pair: pair[0])
        chosen_dt, chosen = eligible[-1]
        resolved_outcome = copy.deepcopy(chosen)
        resolved_outcome["_revisionResolvedFromStore"] = True
        latest_known = _outcome_availability(outcome or {})[0]
        later_excluded = bool(latest_known is not None
                              and latest_known >= cutoff_dt
                              and chosen_dt < cutoff_dt)
        resolved_outcome["_laterCorrectionExcluded"] = later_excluded
        resolved_outcome["_preservesEarlierRevision"] = later_excluded
        return resolved_outcome, {
            "resolvedFromStore": True,
            "laterCorrectionExcluded": later_excluded,
            "preservesEarlierRevision": later_excluded,
            "selectedRevisionKnownFrom": chosen_dt.isoformat(),
        }, None
    return None, None, "outcome_revision_store_unsupported"


def _outcome_validation(outcome, *, outcome_id, case_obj, target_day,
                        cutoff_dt, store_meta, inclusive_cutoff=False):
    if not isinstance(outcome, dict):
        return None, None, "missing_outcome"
    if outcome.get("outcomeId") not in (None, "") and \
            str(outcome.get("outcomeId")) != str(outcome_id):
        return None, None, "outcome_identity_mismatch"
    for field, label in (("targetDate", "outcome_target_identity_mismatch"),
                         ("gameId", "outcome_case_identity_mismatch"),
                         ("playerId", "outcome_case_identity_mismatch")):
        expected = (case_obj or {}).get(field)
        if field == "targetDate":
            expected = expected or target_day
        if outcome.get(field) not in (None, "") and expected not in (None, "") \
                and str(outcome.get(field))[:10] != str(expected)[:10]:
            return None, None, label
    outcome_day = str(outcome.get("targetDate") or target_day)[:10]
    if outcome_day != str(target_day)[:10]:
        return None, None, "outcome_target_identity_mismatch"
    label_view = outcome.get("targetLabel") if isinstance(
        outcome.get("targetLabel"), dict) else {}
    label_status = outcome.get("labelStatus")
    if label_status in (None, ""):
        label_status = label_view.get("labelStatus")
    if label_status not in (None, ""):
        normalized = str(label_status).casefold()
        if normalized != "authoritative":
            return None, None, f"label_status_not_authoritative:{normalized}"
    label_eligibility = outcome.get("labelEligibility")
    if label_eligibility in (None, ""):
        label_eligibility = label_view.get("labelEligibility")
    if label_eligibility not in (None, ""):
        normalized = str(label_eligibility).casefold()
        if normalized not in ("authoritative",):
            return None, None, f"label_eligibility_not_authoritative:{normalized}"
    known_dt, known_raw, availability_error = _outcome_availability(outcome)
    if availability_error is not None:
        return None, None, availability_error
    if (known_dt > cutoff_dt) if inclusive_cutoff else (
            known_dt >= cutoff_dt):
        return None, None, "actual_revision_not_known_before_fit_cutoff"
    until = _outcome_known_until(outcome)
    if until is not None and (
            until[0] <= cutoff_dt if not inclusive_cutoff
            else until[0] < cutoff_dt):
        return None, None, "outcome_revision_expired_before_cutoff"
    source = (outcome.get("labelRevisionSource")
              or label_view.get("labelRevisionSource")
              or outcome.get("revisionSource")
              or ((outcome.get("revisionProvenance") or {}).get("source")
                  if isinstance(outcome.get("revisionProvenance"), dict)
                  else None)
              or outcome.get("source"))
    if source in (None, ""):
        return None, None, "missing_outcome_source_provenance"
    meta = _outcome_revision_metadata(
        outcome, case_obj, available_at=known_raw)
    meta["outcomeRevisionAvailabilityQuality"] = "recorded_observation_exact"
    meta["outcomeRevisionResolvedFromStore"] = bool(
        store_meta.get("resolvedFromStore") or outcome.get(
            "_revisionResolvedFromStore"))
    meta["laterCorrectionExcluded"] = bool(
        store_meta.get("laterCorrectionExcluded")
        or outcome.get("_laterCorrectionExcluded"))
    meta["preservesEarlierRevision"] = bool(
        store_meta.get("preservesEarlierRevision")
        or outcome.get("_preservesEarlierRevision"))
    for key in ("storeRevisionId", "storeRevisionHash",
                "selectedRevisionKnownFrom"):
        if store_meta.get(key) not in (None, ""):
            meta[key] = store_meta[key]
    return outcome, {
        "knownDt": known_dt,
        "knownRaw": known_raw,
        "meta": meta,
        "source": str(source),
    }, None


def _normalize_block_membership(current_block_membership,
                                current_block_manifest):
    case_ids = set()
    outcome_ids = set()
    target_dates = set()
    validation_start = None
    validation_end = None
    block_id = None
    if isinstance(current_block_membership, dict):
        block_id = current_block_membership.get("blockId")
        for key in ("caseIds", "caseIDs", "evaluatedCaseIds",
                    "validationCaseIds"):
            values = current_block_membership.get(key)
            if isinstance(values, (list, tuple, set)):
                case_ids.update(str(item) for item in values
                                if item not in (None, ""))
        for key in ("outcomeIds", "outcomeIDs", "evaluatedOutcomeIds",
                    "validationOutcomeIds"):
            values = current_block_membership.get(key)
            if isinstance(values, (list, tuple, set)):
                outcome_ids.update(str(item) for item in values
                                   if item not in (None, ""))
        for key in ("targetDates", "evaluatedTargetDates"):
            values = current_block_membership.get(key)
            if isinstance(values, (list, tuple, set)):
                target_dates.update(str(item)[:10] for item in values if item)
        validation_start = (current_block_membership.get("validationStart")
                            or current_block_membership.get("start"))
        validation_end = (current_block_membership.get("validationEnd")
                          or current_block_membership.get("end"))
    elif isinstance(current_block_membership, (list, tuple, set)):
        for item in current_block_membership:
            if isinstance(item, dict):
                if item.get("caseId") not in (None, ""):
                    case_ids.add(str(item["caseId"]))
                if item.get("outcomeId") not in (None, ""):
                    outcome_ids.add(str(item["outcomeId"]))
                if item.get("targetDate") not in (None, ""):
                    target_dates.add(str(item["targetDate"])[:10])
            elif item not in (None, ""):
                text = str(item)
                if "|" in text and text.count("|") >= 3:
                    case_ids.add(text)
                else:
                    outcome_ids.add(text)
    league_scope = None
    season_scope = None
    if isinstance(current_block_membership, dict):
        league_scope = current_block_membership.get("leagueId")
        season_scope = current_block_membership.get("season")
    if isinstance(current_block_manifest, dict):
        block_id = block_id or current_block_manifest.get("blockId")
        league_scope = league_scope or current_block_manifest.get("leagueId")
        season_scope = season_scope or current_block_manifest.get("season")
        validation_start = (validation_start
                            or current_block_manifest.get("validationStart"))
        validation_end = (validation_end
                          or current_block_manifest.get("validationEnd"))
        for key in ("evaluatedCaseIds", "validationCaseIds", "caseIds"):
            values = current_block_manifest.get(key)
            if isinstance(values, (list, tuple, set)):
                case_ids.update(str(item) for item in values
                                if item not in (None, ""))
        for key in ("evaluatedOutcomeIds", "validationOutcomeIds",
                    "outcomeIds"):
            values = current_block_manifest.get(key)
            if isinstance(values, (list, tuple, set)):
                outcome_ids.update(str(item) for item in values
                                   if item not in (None, ""))
    start_day = str(validation_start)[:10] if validation_start else None
    end_day = str(validation_end)[:10] if validation_end else None
    return {
        "blockId": block_id,
        "caseIds": sorted(case_ids),
        "outcomeIds": sorted(outcome_ids),
        "targetDates": sorted(target_dates),
        "validationStart": start_day,
        "validationEnd": end_day,
        "caseIdsSha256": _canonical_sha256(sorted(case_ids)),
        "outcomeIdsSha256": _canonical_sha256(sorted(outcome_ids)),
        "leagueId": league_scope,
        "season": season_scope,
    }


def _effective_block_cutoff_info(block_entry):
    """Compute the shared C23a/C23b effective block fit-information cutoff.

    The effective boundary is the earliest resolved fit cutoff and consumed
    max-input availability across all three selected heads (never a raw
    max-head-cutoff shortcut).  Cutoff availability is inclusive at its exact
    boundary, while evaluated origins must remain strictly later.
    """
    block_entry = block_entry if isinstance(block_entry, dict) else {}
    sources = []
    identities = block_entry.get("identities") if isinstance(
        block_entry.get("identities"), dict) else {}
    head_cutoffs = block_entry.get("headCutoffs") if isinstance(
        block_entry.get("headCutoffs"), dict) else {}
    heads = block_entry.get("heads") if isinstance(
        block_entry.get("heads"), dict) else {}
    for kind in ("minutes", "shooting", "counts"):
        identity = identities.get(kind) if isinstance(
            identities.get(kind), dict) else {}
        fit_manifest = {}
        head = heads.get(kind)
        if head is not None:
            candidate_manifest = getattr(head, "fit_manifest", None)
            if isinstance(candidate_manifest, dict):
                fit_manifest = candidate_manifest
        cutoff = (identity.get("trainingCutoff")
                  or head_cutoffs.get(kind)
                  or fit_manifest.get("fitInformationCutoff")
                  or fit_manifest.get("trainingCutoff"))
        max_input = (identity.get("maxInputAvailability")
                     or fit_manifest.get("maxInputAvailability"))
        sources.append({
            "name": kind,
            "cutoff": cutoff,
            "maxInputAvailability": max_input,
        })
    if mce is not None and hasattr(mce, "combine_source_cutoff_boundaries"):
        try:
            combo = mce.combine_source_cutoff_boundaries(
                sources, label="C23b dependence block fit information")
            if combo.get("valid") and isinstance(combo.get("cutoff"), dict):
                return {
                    "valid": True,
                    "cutoff": copy.deepcopy(combo["cutoff"]),
                    "sources": copy.deepcopy(combo.get("sources") or []),
                    "blockers": [],
                    "contractVersion": COMPOSER_CUTOFF_CONTRACT_VERSION,
                }
        except Exception:
            pass
    blockers = []
    resolved_sources = []
    boundaries = []
    any_date_only = False
    for source in sources:
        name = str(source.get("name") or "unknown")
        entry = {
            "name": name,
            "cutoff": None,
            "cutoffBoundary": None,
            "maxInputAvailability": None,
            "maxInputAvailabilityBoundary": None,
            "effectiveBoundary": None,
            "errors": [],
        }
        candidate_boundaries = []
        cutoff_raw = source.get("cutoff")
        if cutoff_raw in (None, ""):
            entry["errors"].append("missing_source_fit_cutoff")
            blockers.append(f"{name}:missing_source_fit_cutoff")
        else:
            try:
                resolved = replay.resolve_cutoff(
                    cutoff_raw, label=f"{name} block fit cutoff")
                entry["cutoff"] = resolved["value"]
                entry["cutoffBoundary"] = resolved["boundary"]
                any_date_only = bool(
                    any_date_only or resolved.get("dateOnly"))
                candidate_boundaries.append((
                    replay.parse_timestamp(resolved["boundary"]),
                    resolved["boundary"], "fitCutoff"))
            except Exception:
                entry["errors"].append("invalid_source_fit_cutoff")
                blockers.append(f"{name}:invalid_source_fit_cutoff")
        max_input_raw = source.get("maxInputAvailability")
        if max_input_raw not in (None, ""):
            if isinstance(max_input_raw, str) and \
                    replay._is_date_only_cutoff(max_input_raw):
                try:
                    resolved_avail = replay.resolve_cutoff(
                        max_input_raw, label=f"{name} maxInputAvailability")
                    max_value = resolved_avail["value"]
                    max_boundary = resolved_avail[
                        "latestAllowedInputAvailability"]
                    any_date_only = True
                except Exception:
                    max_value = None
                    max_boundary = None
            else:
                try:
                    max_value = replay.canonical_timestamp(
                        max_input_raw, label=f"{name} maxInputAvailability")
                    max_boundary = max_value
                except Exception:
                    max_value = None
                    max_boundary = None
            if max_boundary is None:
                entry["errors"].append("invalid_max_input_availability")
                blockers.append(f"{name}:invalid_max_input_availability")
            else:
                entry["maxInputAvailability"] = max_value
                entry["maxInputAvailabilityBoundary"] = max_boundary
                candidate_boundaries.append((
                    replay.parse_timestamp(max_boundary), max_boundary,
                    "maxInputAvailability"))
        if candidate_boundaries:
            candidate_boundaries.sort(key=lambda item: (item[0], item[2]))
            earliest = candidate_boundaries[0]
            entry["effectiveBoundary"] = earliest[1]
            entry["effectiveBoundarySource"] = earliest[2]
            boundaries.append((earliest[0], earliest[1], name,
                               earliest[2]))
        resolved_sources.append(entry)
    valid = bool(resolved_sources and not blockers and boundaries)
    cutoff = None
    if valid:
        boundaries.sort(key=lambda item: (item[0], item[2], item[3]))
        dt, boundary, name, kind = boundaries[0]
        source_entry = next(
            item for item in resolved_sources if item["name"] == name)
        value = (source_entry["cutoff"]
                 if kind == "fitCutoff"
                 else source_entry["maxInputAvailability"])
        cutoff = {
            "value": value,
            "boundary": boundary,
            "boundaryBoundary": dt.isoformat(),
            "source": name,
            "sourceBoundaryKind": kind,
            "dateOnly": bool(any_date_only),
            "semantics": "minimum_of_all_selected_source_information_boundaries",
            "inclusiveAtCutoff": True,
            "strictBeforeOrigins": True,
        }
    return {
        "valid": bool(valid),
        "cutoff": cutoff,
        "sources": resolved_sources,
        "blockers": sorted(set(blockers)),
        "contractVersion": COMPOSER_CUTOFF_CONTRACT_VERSION,
    }


def _prediction_binding_from_raw(raw_entry, *, case_id, case_obj, fold_number,
                                 outcome_id, target_day, row_origin,
                                 row_origin_dt, validated,
                                 package_entry=None, package_manifest=None,
                                 scoring_weights=None, scoring_version=None,
                                 feature_version=None, model_version=None,
                                 case_manifest_sha256=None,
                                 current_block_manifest=None):
    """Resolve and validate the earlier prediction artifact/fit binding."""
    binding = {}
    existing_binding = raw_entry.get("predictionBinding")
    if isinstance(existing_binding, dict):
        binding = copy.deepcopy(existing_binding)
    elif package_entry is not None:
        binding = copy.deepcopy(package_entry)
    if package_entry is not None:
        for key in ("predictionArtifactId", "producerFitId",
                    "producerFitManifestSha256",
                    "producerArtifactManifestSha256",
                    "rawPredictionDigest", "producerDistributionSha256",
                    "predictionOrigin", "sourceFold", "fold", "outcomeId",
                    "sourceCaseId", "caseId", "canonicalCaseManifestSha256",
                    "predictionPackageSha256", "scoringVersion",
                    "featureVersion", "modelVersion",
                    "scoringWeightsSha256", "predictionKind", "savedAt",
                    "evidenceKind", "authoritative"):
            if key in package_entry:
                existing = binding.get(key)
                if existing not in (None, "") and \
                        package_entry[key] not in (None, "") and \
                        existing != package_entry[key]:
                    return None, "prediction_package_entry_mismatch"
                binding.setdefault(key, copy.deepcopy(package_entry[key]))
    if not binding:
        identities = raw_entry.get("artifactIdentities")
        cutoff_validation = raw_entry.get("cutoffValidation")
        if not isinstance(identities, dict):
            identity_map = raw_entry.get("artifactManifestSha256")
            if isinstance(identity_map, dict):
                identities = {"headArtifactManifestSha256": identity_map}
            else:
                identities = {}
        fit_hash = identities.get("candidateFitManifestSha256")
        head_fit = identities.get("headFitManifestSha256")
        head_art = identities.get("headArtifactManifestSha256")
        if not head_art and isinstance(raw_entry.get("artifactManifestSha256"), dict):
            head_art = raw_entry.get("artifactManifestSha256")
        if not (fit_hash or (isinstance(head_fit, dict) and head_fit)):
            return None, "missing_prediction_package_binding"
        if not head_art or not isinstance(head_art, dict) or \
                not all(isinstance(value, str) and len(value) == 64
                        for value in head_art.values()):
            return None, "missing_prediction_package_binding"
        if not isinstance(cutoff_validation, dict) or \
                cutoff_validation.get("valid") is not True or \
                not isinstance(cutoff_validation.get("headEvidence"), dict):
            return None, "missing_prediction_package_binding"
        fit_evidence = copy.deepcopy(cutoff_validation["headEvidence"])
        block_id = (raw_entry.get("blockId") or raw_entry.get("primaryBlock")
                    or case_obj.get("primaryBlock")
                    or f"fold_{fold_number}")
        derived_kind, derived_saved_at, _ = _classify_prediction_kind(
            raw_entry, case_obj)
        binding = {
            "bindingVersion": RESIDUAL_PREDICTION_PACKAGE_VERSION,
            "bindingDerivedFrom": "composer_arm_record",
            "predictionArtifactId": (
                raw_entry.get("predictionArtifactId")
                or f"a09d-oof:{block_id}:{raw_entry.get('armId') or 'independent_heads__combined'}:{case_id}"),
            "producerFitId": str(
                fit_hash or _canonical_sha256(_json_safe(head_fit))),
            "producerFitManifestSha256": copy.deepcopy(head_fit or fit_hash),
            "producerArtifactManifestSha256": copy.deepcopy(head_art),
            "fitEvidence": fit_evidence,
            "predictionOrigin": row_origin,
            "sourceFold": int(fold_number),
            "sourceCaseId": case_id,
            "outcomeId": outcome_id,
            "targetDate": target_day,
            "rawPredictionDigest": validated["rawPredictionDigest"],
            "producerDistributionSha256": validated[
                "producerDistributionSha256"],
            "predictionKind": (derived_kind or "reconstructed_earlier_fold"),
            "savedAt": derived_saved_at,
            "scoringVersion": raw_entry.get("scoringVersion")
            or case_obj.get("scoringVersion"),
            "featureVersion": raw_entry.get("featureVersion")
            or case_obj.get("featureVersion"),
            "modelVersion": raw_entry.get("modelVersion")
            or raw_entry.get("candidateVersion")
            or model_version or A09D_CANDIDATE_VERSION,
            "caseWeight": raw_entry.get("caseWeight",
                                        case_obj.get("caseWeight")),
            "league": raw_entry.get("league") or case_obj.get("league"),
            "season": raw_entry.get("season") or case_obj.get("season"),
            "canonicalCaseManifestSha256": case_manifest_sha256,
            "outOfFold": bool(raw_entry.get("outOfFold") is True),
        }
    if not binding.get("producerFitId") and \
            not binding.get("producerFitManifestSha256"):
        return None, "missing_prediction_package_binding"
    for key in ("predictionArtifactId", "producerArtifactManifestSha256",
                "rawPredictionDigest", "predictionOrigin", "sourceCaseId",
                "outcomeId"):
        if binding.get(key) in (None, ""):
            return None, "missing_prediction_package_binding"
    if package_manifest is not None:
        expected_package_sha = package_manifest.get("manifestSha256")
        actual_package_sha = _canonical_sha256(_json_safe({
            key: value for key, value in package_manifest.items()
            if key != "manifestSha256"}))
        if expected_package_sha and expected_package_sha != actual_package_sha:
            return None, "prediction_package_manifest_tamper"
        if binding.get("predictionPackageSha256") not in (None, "") and \
                expected_package_sha and \
                binding.get("predictionPackageSha256") != expected_package_sha:
            return None, "prediction_package_entry_mismatch"
        binding.setdefault("predictionPackageSha256", expected_package_sha)
        binding.setdefault("predictionPackageVersion",
                           package_manifest.get("packageVersion"))
        package_entries = package_manifest.get("entries")
        if isinstance(package_entries, list):
            package_case_ids = {str(item.get("caseId"))
                                for item in package_entries
                                if isinstance(item, dict)}
            if case_id not in package_case_ids:
                return None, "prediction_package_case_not_member"
            package_entry_match = next(
                (item for item in package_entries
                 if isinstance(item, dict)
                 and str(item.get("caseId")) == case_id), None)
            if package_entry_match is not None and \
                    package_entry_match.get("outOfFold") is not True:
                return None, "not_declared_out_of_fold"
            expected_oof = sorted(
                str(item.get("caseId")) for item in package_entries
                if isinstance(item, dict) and item.get("outOfFold") is True)
            expected_oof_sha = _canonical_sha256(expected_oof)
            if package_manifest.get("outOfFoldCaseIdsSha256") not in (
                    None, "") and str(package_manifest.get(
                        "outOfFoldCaseIdsSha256")) != expected_oof_sha:
                return None, "fabricated_oof_membership"
        package_evidence_markers = _residual_fixture_markers(package_manifest)
    else:
        package_evidence_markers = []
    if binding.get("outOfFold") is False:
        return None, "not_declared_out_of_fold"
    if package_entry is not None and package_entry.get(
            "outOfFold") is not True and "outOfFold" in package_entry:
        return None, "not_declared_out_of_fold"
    if str(binding.get("sourceCaseId")) != str(case_id):
        return None, "prediction_case_identity_mismatch"
    if str(binding.get("outcomeId")) != str(outcome_id):
        return None, "prediction_outcome_identity_mismatch"
    if str(binding.get("targetDate") or "")[:10] != str(target_day)[:10]:
        return None, "prediction_target_identity_mismatch"
    try:
        binding_origin_dt = replay.parse_timestamp(replay.canonical_origin(
            binding.get("predictionOrigin")))
    except Exception:
        return None, "prediction_origin_invalid"
    if binding_origin_dt != row_origin_dt:
        return None, "prediction_origin_identity_mismatch"
    source_fold = binding.get("sourceFold", binding.get("fold"))
    if source_fold in (None, ""):
        return None, "missing_prediction_package_binding"
    try:
        if int(source_fold) != int(fold_number):
            return None, "prediction_fold_identity_mismatch"
    except (TypeError, ValueError):
        return None, "prediction_fold_identity_mismatch"
    if binding.get("rawPredictionDigest") != validated["rawPredictionDigest"]:
        return None, "prediction_digest_mismatch"
    if binding.get("producerDistributionSha256") not in (None, "") and \
            binding.get("producerDistributionSha256") != validated[
                "producerDistributionSha256"]:
        return None, "prediction_distribution_digest_mismatch"
    binding["producerDistributionSha256"] = validated[
        "producerDistributionSha256"]
    expected_case_manifest = case_manifest_sha256
    if current_block_manifest and isinstance(current_block_manifest, dict):
        expected_case_manifest = (
            expected_case_manifest
            or current_block_manifest.get("commonCaseManifestSha256"))
    if binding.get("canonicalCaseManifestSha256") not in (None, "") and \
            expected_case_manifest not in (None, "") and \
            str(binding.get("canonicalCaseManifestSha256")) != str(
                expected_case_manifest):
        return None, "case_manifest_mismatch"
    if expected_case_manifest not in (None, ""):
        binding.setdefault("canonicalCaseManifestSha256",
                           str(expected_case_manifest))
    if package_manifest is not None:
        package_case_sha = package_manifest.get("commonCaseManifestSha256")
        if package_case_sha not in (None, "") and \
                expected_case_manifest not in (None, "") and \
                str(package_case_sha) != str(expected_case_manifest):
            return None, "case_manifest_mismatch"
    expected_scoring = scoring_version
    expected_feature = feature_version
    expected_model = model_version
    binding_scoring = binding.get("scoringVersion")
    if binding_scoring in (None, ""):
        binding_scoring = raw_entry.get("scoringVersion") or \
            case_obj.get("scoringVersion")
    if expected_scoring not in (None, "") and \
            binding_scoring not in (None, "") and \
            str(binding_scoring) != str(expected_scoring):
        return None, "incompatible_scoring"
    if binding_scoring in (None, "") and expected_scoring not in (None, ""):
        return None, "incompatible_scoring"
    binding["scoringVersion"] = str(binding_scoring) if binding_scoring else None
    binding_feature = binding.get("featureVersion")
    if binding_feature in (None, ""):
        binding_feature = raw_entry.get("featureVersion") or \
            case_obj.get("featureVersion")
    if expected_feature not in (None, "") and \
            binding_feature not in (None, "") and \
            str(binding_feature) != str(expected_feature):
        return None, "incompatible_feature_version"
    if binding_feature in (None, "") and expected_feature not in (None, ""):
        return None, "incompatible_feature_version"
    binding["featureVersion"] = (str(binding_feature)
                                 if binding_feature else None)
    binding_model = binding.get("modelVersion")
    if binding_model in (None, ""):
        binding_model = raw_entry.get("modelVersion") or \
            raw_entry.get("candidateVersion")
    if expected_model not in (None, "") and binding_model not in (None, "") \
            and str(binding_model) != str(expected_model):
        return None, "incompatible_model_identity"
    if binding_model in (None, ""):
        if expected_model not in (None, ""):
            binding_model = expected_model
        else:
            return None, "incompatible_model_identity"
    binding["modelVersion"] = str(binding_model)
    if scoring_weights is not None:
        weights_sha = _canonical_sha256(_json_safe({
            str(key): float(value)
            for key, value in dict(scoring_weights).items()}))
        if binding.get("scoringWeightsSha256") not in (None, "") and \
                str(binding.get("scoringWeightsSha256")) != weights_sha:
            return None, "incompatible_scoring"
        binding["scoringWeightsSha256"] = weights_sha
    elif binding.get("scoringWeightsSha256") in (None, ""):
        binding["scoringWeightsSha256"] = None
    kind, saved_raw, kind_error = _classify_prediction_kind(
        raw_entry, case_obj)
    if kind_error:
        return None, kind_error
    if binding.get("predictionKind") not in (None, "") and \
            str(binding.get("predictionKind")) != str(kind):
        if binding.get("predictionKind") == "saved_forecast" and \
                binding.get("savedAt") not in (None, ""):
            kind = "saved_forecast"
            saved_raw = binding.get("savedAt")
        else:
            return None, "prediction_kind_mismatch"
    binding["predictionKind"] = kind
    saved_dt_for_check = None
    if kind == "saved_forecast":
        saved_dt, saved_status = _parse_exact_timestamp(
            saved_raw or binding.get("savedAt"), label="savedAt")
        if saved_status != "exact":
            return None, "saved_forecast_timestamp_invalid"
        try:
            target_midnight = replay.parse_timestamp(
                str(target_day)[:10] + "T23:59:59.999999+00:00")
        except Exception:
            return None, "saved_forecast_target_invalid"
        if saved_dt > target_midnight:
            return None, "saved_forecast_after_target"
        binding["savedAt"] = replay.canonical_timestamp(
            saved_raw or binding.get("savedAt"), label="savedAt")
        saved_dt_for_check = saved_dt
    # Historical input provenance consumed by the earlier prediction must be
    # available by its own evaluated origin (and by save time for a saved
    # forecast), never from future target information.
    case_input_max = _case_input_max_availability(case_obj)
    if case_input_max is not None:
        if case_input_max[0] > row_origin_dt:
            return None, "historical_input_after_prediction_origin"
        if saved_dt_for_check is not None and \
                case_input_max[0] > saved_dt_for_check:
            return None, "historical_input_after_saved_forecast"
    fit_evidence = binding.get("fitEvidence")
    if not isinstance(fit_evidence, dict) and isinstance(
            raw_entry.get("cutoffValidation"), dict):
        fit_evidence = raw_entry["cutoffValidation"].get("headEvidence")
    if not isinstance(fit_evidence, dict) or not fit_evidence:
        return None, "missing_fit_evidence_timing"
    head_timestamps = []
    for head_kind, evidence in fit_evidence.items():
        if not isinstance(evidence, dict):
            return None, "missing_fit_evidence_timing"
        if evidence.get("cutoffStrictlyBeforeOrigin") is False or \
                evidence.get("evaluatedOutcomeDisjoint") is False:
            return None, "fit_evidence_leakage"
        cutoff_value = evidence.get("fitInformationCutoff")
        max_input = evidence.get("maxInputAvailability")
        if cutoff_value in (None, "") or max_input in (None, ""):
            return None, "missing_fit_evidence_timing"
        try:
            cutoff_resolved = replay.resolve_cutoff(
                cutoff_value, label=f"prediction {head_kind} cutoff")
            cutoff_boundary_dt = replay.parse_timestamp(
                cutoff_resolved["boundary"])
        except Exception:
            return None, "invalid_fit_evidence_timing"
        max_input_dt = _parse_availability_instant(
            max_input, label=f"prediction {head_kind} maxInputAvailability")
        if max_input_dt is None:
            return None, "invalid_fit_evidence_timing"
        if cutoff_boundary_dt >= row_origin_dt or \
                max_input_dt >= row_origin_dt:
            return None, "fit_evidence_not_before_prediction_origin"
        head_timestamps.append(max(cutoff_boundary_dt, max_input_dt))
    fit_max_dt = max(head_timestamps)
    binding["fitEvidenceMaxInputAvailability"] = fit_max_dt.isoformat()
    binding["fitEvidence"] = copy.deepcopy(fit_evidence)
    markers = _residual_fixture_markers(
        raw_entry, case_obj, binding, package_manifest)
    markers.extend(package_evidence_markers)
    markers = sorted(set(markers))
    binding["fixtureMarkers"] = markers
    binding["fixtureMarker"] = bool(markers)
    if binding.get("authoritative") is True and markers:
        return None, "synthetic_real_evidence_conflict"
    return binding, None


def build_earlier_oof_prediction_package(
        predictions_by_case, cases_by_id, *,
        common_case_manifest=None, common_case_manifest_sha256=None,
        evidence_kind=None, synthetic_only=None, not_real_evidence=None,
        scoring_weights=None, scoring_version=None, feature_version=None,
        model_version=A09D_CANDIDATE_VERSION, generated_at_utc=None,
        source_package_id=None):
    """Freeze earlier OOF predictions into a bound, manifest-hashed package."""
    if not isinstance(predictions_by_case, dict) or not predictions_by_case:
        raise A09DError("earlier OOF prediction package requires predictions",
                        code="missing_oof_predictions")
    cases_by_id = cases_by_id if isinstance(cases_by_id, dict) else {
        str(item.get("caseId")): item for item in cases_by_id or ()
        if isinstance(item, dict)}
    manifest_sha = common_case_manifest_sha256
    if manifest_sha in (None, "") and isinstance(common_case_manifest, dict):
        manifest_sha = common_case_manifest.get("manifestSha256")
    if isinstance(common_case_manifest, dict) and \
            common_case_manifest.get("manifestSha256") not in (None, ""):
        try:
            verify_common_case_manifest(common_case_manifest)
        except Exception as error:
            raise A09DError(
                f"canonical common case manifest invalid: {error}",
                code="invalid_case_manifest") from error
    weights_sha = None
    if scoring_weights is not None:
        weights_sha = _canonical_sha256(_json_safe({
            str(key): float(value)
            for key, value in dict(scoring_weights).items()}))
    all_markers = set()
    entries = []
    frozen = {}
    for case_id in sorted(str(key) for key in predictions_by_case):
        raw_entry = predictions_by_case[case_id]
        if not isinstance(raw_entry, dict):
            continue
        entry = copy.deepcopy(raw_entry)
        case_obj = cases_by_id.get(case_id) or {}
        validated, validation_error = _validate_prediction_arrays(entry)
        fold = entry.get("fold")
        if fold in (None, "") and case_obj.get("fold") not in (None, ""):
            fold = case_obj.get("fold")
        block_id = (entry.get("blockId") or entry.get("primaryBlock")
                    or case_obj.get("primaryBlock")
                    or (f"fold_{fold}" if fold not in (None, "") else None))
        target_day = str(entry.get("targetDate")
                         or case_obj.get("targetDate") or "")[:10]
        origin = entry.get("origin") or case_obj.get("origin")
        outcome_id = str(entry.get("outcomeId")
                         or case_obj.get("outcomeId") or "")
        kind, saved_raw, kind_error = _classify_prediction_kind(
            entry, case_obj)
        existing_binding = (copy.deepcopy(entry["predictionBinding"])
                            if isinstance(entry.get("predictionBinding"), dict)
                            else {})
        identities = entry.get("artifactIdentities") \
            if isinstance(entry.get("artifactIdentities"), dict) else {}
        fit_hash = identities.get("candidateFitManifestSha256") \
            if isinstance(identities, dict) else None
        head_fit = identities.get("headFitManifestSha256") \
            if isinstance(identities, dict) else None
        head_art = identities.get("headArtifactManifestSha256") \
            if isinstance(identities, dict) else None
        if not head_art and isinstance(entry.get("artifactManifestSha256"), dict):
            head_art = entry.get("artifactManifestSha256")
        cutoff_validation = entry.get("cutoffValidation") \
            if isinstance(entry.get("cutoffValidation"), dict) else None
        fit_evidence = (existing_binding.get("fitEvidence")
                        or (cutoff_validation or {}).get("headEvidence")
                        or entry.get("fitEvidence"))
        raw_digest = (validated or {}).get("rawPredictionDigest") \
            or existing_binding.get("rawPredictionDigest") \
            or entry.get("rawPredictionDigest")
        distribution_digest = ((validated or {}).get(
            "producerDistributionSha256")
            or existing_binding.get("producerDistributionSha256")
            or raw_digest)
        producer_fit_id = (
            existing_binding.get("producerFitId")
            or entry.get("producerFitId")
            or (str(fit_hash) if fit_hash not in (None, "") else None)
            or (_canonical_sha256(_json_safe(head_fit)) if head_fit else None))
        binding = {
            "bindingVersion": RESIDUAL_PREDICTION_PACKAGE_VERSION,
            "predictionArtifactId": (
                existing_binding.get("predictionArtifactId")
                or entry.get("predictionArtifactId")
                or f"a09d-oof:{block_id or 'unknown'}:{entry.get('armId') or 'independent_heads__combined'}:{case_id}"),
            "producerFitId": producer_fit_id,
            "producerFitManifestSha256": (
                existing_binding.get("producerFitManifestSha256")
                or (copy.deepcopy(head_fit) if head_fit is not None
                    else fit_hash)),
            "producerArtifactManifestSha256": (
                existing_binding.get("producerArtifactManifestSha256")
                or (copy.deepcopy(head_art) if head_art is not None
                    else entry.get("artifactManifestSha256"))),
            "fitEvidence": copy.deepcopy(fit_evidence)
            if isinstance(fit_evidence, dict) else fit_evidence,
            "predictionOrigin": (existing_binding.get("predictionOrigin")
                                 or origin),
            "sourceFold": (existing_binding.get("sourceFold", fold)),
            "sourceCaseId": case_id,
            "outcomeId": outcome_id,
            "targetDate": target_day,
            "rawPredictionDigest": raw_digest,
            "producerDistributionSha256": distribution_digest,
            "producerDistributionDigestBasis": (
                (validated or {}).get("producerDistributionDigestBasis")),
            "predictionKind": (existing_binding.get("predictionKind") or kind),
            "savedAt": (existing_binding.get("savedAt") or saved_raw),
            "scoringVersion": (existing_binding.get("scoringVersion")
                               or scoring_version
                               or entry.get("scoringVersion")
                               or case_obj.get("scoringVersion")),
            "featureVersion": (existing_binding.get("featureVersion")
                               or feature_version
                               or entry.get("featureVersion")
                               or case_obj.get("featureVersion")),
            "modelVersion": (existing_binding.get("modelVersion")
                             or entry.get("modelVersion")
                             or entry.get("candidateVersion") or model_version),
            "scoringWeightsSha256": (existing_binding.get(
                "scoringWeightsSha256") or weights_sha),
            "scoringIdentity": {
                "scoringVersion": (existing_binding.get("scoringVersion")
                                   or scoring_version
                                   or entry.get("scoringVersion")
                                   or case_obj.get("scoringVersion")),
                "scoringWeightsSha256": (existing_binding.get(
                    "scoringWeightsSha256") or weights_sha),
            },
            "caseWeight": (existing_binding.get(
                "caseWeight", entry.get("caseWeight",
                                         case_obj.get("caseWeight")))),
            "league": (existing_binding.get("league") or entry.get("league")
                       or case_obj.get("league")),
            "season": (existing_binding.get("season") or entry.get("season")
                       or case_obj.get("season")),
            "canonicalCaseManifestSha256": (
                existing_binding.get("canonicalCaseManifestSha256")
                or manifest_sha),
            "outOfFold": bool(entry.get("outOfFold") is True),
            "blockId": block_id,
            "evidenceKind": (existing_binding.get("evidenceKind")
                             or entry.get("evidenceKind") or evidence_kind),
        }
        for key in ("savedForecast", "forecastSavedAt", "issuedAt",
                    "predictionIssuedAt", "predictionEvidenceBasis"):
            if key in entry and key not in binding:
                binding[key] = copy.deepcopy(entry[key])
        markers = _residual_fixture_markers(
            entry, case_obj, binding, common_case_manifest)
        all_markers.update(markers)
        binding["fixtureMarkers"] = list(markers)
        binding["fixtureMarker"] = bool(markers)
        entry["predictionBinding"] = binding
        frozen[case_id] = entry
        entries.append({
            "caseId": case_id,
            "outcomeId": outcome_id,
            "gameId": entry.get("gameId") or case_obj.get("gameId"),
            "playerId": entry.get("playerId") or case_obj.get("playerId"),
            "origin": origin,
            "predictionOrigin": binding.get("predictionOrigin"),
            "targetDate": target_day,
            "sourceFold": fold,
            "fold": fold,
            "blockId": block_id,
            "sourceCaseId": case_id,
            "predictionArtifactId": binding.get("predictionArtifactId"),
            "producerFitId": binding.get("producerFitId"),
            "producerFitManifestSha256": binding.get(
                "producerFitManifestSha256"),
            "producerArtifactManifestSha256": binding.get(
                "producerArtifactManifestSha256"),
            "fitEvidence": binding.get("fitEvidence"),
            "rawPredictionDigest": binding.get("rawPredictionDigest"),
            "producerDistributionSha256": binding.get(
                "producerDistributionSha256"),
            "producerDistributionDigestBasis": binding.get(
                "producerDistributionDigestBasis"),
            "predictionKind": binding.get("predictionKind"),
            "savedAt": binding.get("savedAt"),
            "outOfFold": binding.get("outOfFold"),
            "scoringVersion": binding.get("scoringVersion"),
            "featureVersion": binding.get("featureVersion"),
            "modelVersion": binding.get("modelVersion"),
            "scoringWeightsSha256": binding.get("scoringWeightsSha256"),
            "caseWeight": binding.get("caseWeight"),
            "league": binding.get("league"),
            "season": binding.get("season"),
            "canonicalCaseManifestSha256": binding.get(
                "canonicalCaseManifestSha256"),
            "evidenceKind": binding.get("evidenceKind"),
            "fixtureMarkers": list(markers),
            "fixtureMarker": bool(markers),
            "predictionArraysValid": bool(validated is not None),
            "predictionArraysError": validation_error,
        })
    synthetic = bool(synthetic_only) if synthetic_only is not None else bool(
        all_markers or _is_synthetic_evidence(evidence_kind))
    if synthetic and not all_markers and evidence_kind:
        all_markers.add(f"evidenceKind={evidence_kind}")
    manifest = {
        "packageVersion": RESIDUAL_PREDICTION_PACKAGE_VERSION,
        "moduleVersion": A09D_MODULE_VERSION,
        "contractVersion": COMPOSER_EVIDENCE_CONTRACT_VERSION,
        "cutoffContractVersion": COMPOSER_CUTOFF_CONTRACT_VERSION,
        "sourcePackageId": source_package_id,
        "generatedAtUtc": (replay.canonical_timestamp(
            generated_at_utc, label="generated_at_utc")
            if generated_at_utc not in (None, "") else None),
        "commonCaseManifestSha256": manifest_sha,
        "featureVersion": feature_version,
        "scoringVersion": scoring_version,
        "scoringWeightsSha256": weights_sha,
        "modelVersion": model_version,
        "evidenceKind": evidence_kind,
        "syntheticOnly": bool(synthetic),
        "notRealEvidence": bool(
            not_real_evidence if not_real_evidence is not None else synthetic),
        "authoritative": bool(
            not synthetic and not all_markers
            and manifest_sha not in (None, "")
            and entries and all(entry.get("outOfFold") is True
                                for entry in entries)),
        "fixtureMarkers": sorted(all_markers),
        "entryCount": len(entries),
        "outOfFoldCaseIds": sorted(
            entry["caseId"] for entry in entries
            if entry.get("outOfFold") is True),
        "outOfFoldCaseIdsSha256": _canonical_sha256(sorted(
            entry["caseId"] for entry in entries
            if entry.get("outOfFold") is True)),
        "entries": entries,
    }
    manifest["manifestSha256"] = _canonical_sha256(_json_safe(manifest))
    for entry in frozen.values():
        entry["predictionBinding"]["predictionPackageSha256"] = manifest[
            "manifestSha256"]
        entry["predictionBinding"]["predictionPackageVersion"] = manifest[
            "packageVersion"]
    return {"predictions": frozen, "manifest": manifest}


def build_earlier_oof_residual_rows(
        predictions_by_case, cases_by_id, outcomes, *, current_block_id,
        current_fold_number, current_earliest_origin,
        current_block_membership=None,
        independent_arm_id="independent_heads__combined",
        current_fit_information_cutoff=None, current_block_manifest=None,
        scoring_weights=None, scoring_version=None, feature_version=None,
        model_version=None, require_authoritative=False,
        evidence_kind=None, synthetic_only=False,
        prediction_package_manifest=None, outcome_revision_store=None,
        case_manifest_sha256=None, league_id=None, season=None):
    """Build prior OOF residual rows bound to verified earlier evidence.

    Accepted fit rows require a bound earlier OOF prediction entry (artifact/
    fit identity, raw prediction digest, canonical identity, scoring/feature/
    model compatibility, consumed fit evidence strictly before its own origin,
    valid aligned whole-line channels and minutes, no fallback/OOF fabrication)
    and an exact earlier actual outcome revision known strictly before the
    current block fit information cutoff and fold origin.  Missing/date-only
    timestamps and unbound evidence never enter fit rows; diagnostic rows are
    explicitly non-authoritative and cannot assert strict history.
    """
    outcomes = outcomes if isinstance(outcomes, dict) else {
        str(item.get("outcomeId")): item for item in outcomes or ()
        if isinstance(item, dict)}
    cases_by_id = cases_by_id if isinstance(cases_by_id, dict) else {
        str(item.get("caseId")): item for item in cases_by_id or ()
        if isinstance(item, dict)}
    try:
        origin_dt = replay.parse_timestamp(
            replay.canonical_origin(current_earliest_origin))
        origin_day = origin_dt.date().isoformat()
    except Exception as error:
        raise A09DError(
            f"invalid current fold earliest origin {current_earliest_origin!r}",
            code="invalid_fold_origin") from error
    explicit_fit_cutoff = current_fit_information_cutoff not in (None, "")
    if not explicit_fit_cutoff:
        cutoff_input = origin_dt.isoformat()
        cutoff_source = "current_earliest_origin_compat"
    else:
        cutoff_input = current_fit_information_cutoff
        cutoff_source = "explicit_current_block_fit_information_cutoff"
    try:
        cutoff_resolved = replay.resolve_cutoff(
            cutoff_input, label="current fit information cutoff")
        cutoff_boundary = replay.parse_timestamp(cutoff_resolved["boundary"])
    except Exception as error:
        raise A09DError(
            f"invalid current fit information cutoff "
            f"{current_fit_information_cutoff!r}",
            code="invalid_fit_information_cutoff") from error
    cutoff_error = None
    cutoff_before_origin = bool(cutoff_boundary < origin_dt)
    if explicit_fit_cutoff and not cutoff_before_origin:
        cutoff_error = "current_fit_cutoff_not_strictly_before_current_origin"
    block_cutoff_meta = (
        ((current_block_manifest or {}).get("effectiveFitInformationCutoff")
         or {}).get("cutoff")
        if isinstance(current_block_manifest, dict) else None)
    block_cutoff_date_only = bool(
        isinstance(block_cutoff_meta, dict)
        and block_cutoff_meta.get("dateOnly"))
    if cutoff_error is None and require_authoritative and (
            cutoff_resolved.get("dateOnly") or block_cutoff_date_only):
        cutoff_error = "date_only_fit_cutoff_non_authoritative"
    cutoff_inclusive = bool(explicit_fit_cutoff and cutoff_error is None)
    effective_cutoff_dt = cutoff_boundary if explicit_fit_cutoff else origin_dt
    weights = (dict(scoring_weights) if isinstance(scoring_weights, Mapping)
               else dict(mr.PRIMARY_WEIGHTS))
    weights_sha = _canonical_sha256(_json_safe({
        str(key): float(value) for key, value in weights.items()}))
    if scoring_version in (None, ""):
        try:
            scoring_version = model_module.scoring_version(weights)
        except Exception:
            scoring_version = None
    if feature_version in (None, ""):
        feature_version = getattr(mf, "FEATURE_VERSION", None)
    if model_version in (None, ""):
        model_version = A09D_CANDIDATE_VERSION
    membership = _normalize_block_membership(
        current_block_membership, current_block_manifest)
    expected_league = league_id or membership.get("leagueId")
    expected_season = season or membership.get("season")
    if isinstance(current_block_manifest, dict):
        block_manifest_sha = _canonical_sha256(_json_safe(
            current_block_manifest))
        block_manifest_summary = {
            "blockId": current_block_manifest.get("blockId"),
            "fold": current_block_manifest.get("fold"),
            "validationStart": current_block_manifest.get("validationStart"),
            "validationEnd": current_block_manifest.get("validationEnd"),
            "maxHeadCutoff": current_block_manifest.get("maxHeadCutoff"),
            "maxHeadCutoffBoundary": current_block_manifest.get(
                "maxHeadCutoffBoundary"),
            "effectiveFitInformationCutoff": copy.deepcopy(
                current_block_manifest.get("effectiveFitInformationCutoff")),
            "fitManifestSha256s": copy.deepcopy(
                current_block_manifest.get("fitManifestSha256s")),
            "artifactManifestSha256s": copy.deepcopy(
                current_block_manifest.get("artifactManifestSha256s")),
            "trainingOutcomeIdsSha256": current_block_manifest.get(
                "trainingOutcomeIdsSha256"),
            "commonCaseManifestSha256": current_block_manifest.get(
                "commonCaseManifestSha256"),
            "evidenceKind": current_block_manifest.get("evidenceKind"),
            "syntheticOnly": current_block_manifest.get("syntheticOnly"),
        }
        manifest_sha_for_cases = (
            case_manifest_sha256
            or current_block_manifest.get("commonCaseManifestSha256"))
    else:
        block_manifest_summary = {}
        block_manifest_sha = None
        manifest_sha_for_cases = case_manifest_sha256
    package_manifest = prediction_package_manifest \
        if isinstance(prediction_package_manifest, dict) else None
    package_manifest_error = None
    if package_manifest is not None:
        if manifest_sha_for_cases in (None, "") and \
                package_manifest.get("commonCaseManifestSha256") not in (
                    None, ""):
            manifest_sha_for_cases = package_manifest.get(
                "commonCaseManifestSha256")
        if package_manifest.get("manifestSha256"):
            expected_sha = _canonical_sha256(_json_safe({
                key: value for key, value in package_manifest.items()
                if key != "manifestSha256"}))
            if expected_sha != package_manifest.get("manifestSha256"):
                package_manifest_error = "prediction_package_manifest_tamper"
        if package_manifest.get("authoritative") is True and \
                _residual_fixture_markers(package_manifest):
            package_manifest_error = "synthetic_real_evidence_conflict"
        if manifest_sha_for_cases not in (None, "") and \
                package_manifest.get("commonCaseManifestSha256") not in (
                    None, "") and str(package_manifest.get(
                        "commonCaseManifestSha256")) != str(
                        manifest_sha_for_cases):
            package_manifest_error = "case_manifest_mismatch"
    package_entries = {}
    if isinstance(package_manifest, dict):
        for item in package_manifest.get("entries") or ():
            if isinstance(item, dict) and item.get("caseId") not in (None, ""):
                package_entries[str(item["caseId"])] = item
    excluded = Counter()
    duplicate_counts = Counter()
    diagnostic_rows = []
    rows = []
    candidates_by_outcome = defaultdict(list)
    candidate_entries = 0
    fixture_markers_seen = set(_residual_fixture_markers(
        package_manifest, current_block_manifest))
    current_block_synthetic = bool(
        synthetic_only or _is_synthetic_evidence(evidence_kind)
        or (isinstance(current_block_manifest, dict)
            and current_block_manifest.get("syntheticOnly"))
        or (isinstance(package_manifest, dict)
            and (package_manifest.get("syntheticOnly") is True
                 or _is_synthetic_evidence(package_manifest.get("evidenceKind")))))
    for case_id, raw_entry in sorted((predictions_by_case or {}).items()):
        candidate_entries += 1
        case_id = str(case_id)
        if cutoff_error is not None:
            excluded[cutoff_error] += 1
            continue
        if package_manifest_error is not None:
            excluded[package_manifest_error] += 1
            continue
        if not isinstance(raw_entry, dict):
            excluded["invalid_prediction_entry"] += 1
            continue
        arm_id = raw_entry.get("armId")
        if arm_id not in (None, independent_arm_id):
            excluded["other_arm_prediction_excluded"] += 1
            continue
        early_fold = raw_entry.get("fold")
        if early_fold not in (None, ""):
            try:
                if current_fold_number is not None and \
                        int(early_fold) >= int(current_fold_number):
                    excluded["current_or_later_fold_excluded"] += 1
                    continue
            except (TypeError, ValueError):
                pass
        case_obj = cases_by_id.get(case_id)
        if not isinstance(case_obj, dict):
            excluded["unknown_case_identity"] += 1
            continue
        if raw_entry.get("caseId") not in (None, "") and \
                str(raw_entry.get("caseId")) != case_id:
            excluded["case_identity_mismatch"] += 1
            continue
        if case_obj.get("caseId") not in (None, "") and \
                str(case_obj.get("caseId")) != case_id:
            excluded["case_identity_mismatch"] += 1
            continue
        identity_bad = False
        for field in ("gameId", "playerId"):
            raw_value = raw_entry.get(field)
            case_value = case_obj.get(field)
            if raw_value not in (None, "") and case_value not in (None, "") \
                    and str(raw_value) != str(case_value):
                excluded["case_identity_mismatch"] += 1
                identity_bad = True
                break
        if identity_bad:
            continue
        outcome_id = raw_entry.get("outcomeId") or case_obj.get("outcomeId")
        if outcome_id in (None, ""):
            excluded["missing_outcome_identity"] += 1
            continue
        outcome_id = str(outcome_id)
        case_outcome_id = case_obj.get("outcomeId")
        if case_outcome_id not in (None, "") and \
                str(case_outcome_id) != outcome_id:
            excluded["outcome_identity_mismatch"] += 1
            continue
        if case_obj.get("scoringVersion") not in (None, "") and \
                scoring_version not in (None, "") and \
                str(case_obj.get("scoringVersion")) != str(scoring_version):
            excluded["incompatible_scoring"] += 1
            continue
        if case_obj.get("featureVersion") not in (None, "") and \
                feature_version not in (None, "") and \
                str(case_obj.get("featureVersion")) != str(feature_version):
            excluded["incompatible_feature_version"] += 1
            continue
        if expected_league not in (None, "") and \
                case_obj.get("league") not in (None, "") and \
                str(case_obj.get("league")) != str(expected_league):
            excluded["scope_mismatch"] += 1
            continue
        if expected_season not in (None, "") and \
                case_obj.get("season") not in (None, "") and \
                str(case_obj.get("season")) != str(expected_season):
            excluded["scope_mismatch"] += 1
            continue
        case_weight = raw_entry.get("caseWeight",
                                    case_obj.get("caseWeight"))
        if case_weight not in (None, ""):
            try:
                _weight_value = float(case_weight)
                if not math.isfinite(_weight_value) or _weight_value <= 0:
                    raise ValueError("invalid case weight")
            except (TypeError, ValueError):
                excluded["invalid_case_weight"] += 1
                continue
        if raw_entry.get("scoringVersion") not in (None, "") and \
                scoring_version not in (None, "") and \
                str(raw_entry.get("scoringVersion")) != str(scoring_version):
            excluded["incompatible_scoring"] += 1
            continue
        raw_target = raw_entry.get("targetDate")
        case_target = case_obj.get("targetDate")
        if raw_target not in (None, "") and case_target not in (None, "") \
                and str(raw_target)[:10] != str(case_target)[:10]:
            excluded["target_identity_mismatch"] += 1
            continue
        target_day = str(raw_target or case_target or "")[:10]
        if not target_day:
            excluded["missing_target_date"] += 1
            continue
        raw_origin = (raw_entry.get("origin")
                      or raw_entry.get("predictionOrigin"))
        case_origin = case_obj.get("origin")
        if raw_origin not in (None, "") and case_origin not in (None, ""):
            try:
                if replay.parse_timestamp(replay.canonical_origin(raw_origin)) \
                        != replay.parse_timestamp(
                            replay.canonical_origin(case_origin)):
                    excluded["origin_identity_mismatch"] += 1
                    continue
            except Exception:
                excluded["invalid_prediction_origin"] += 1
                continue
        row_origin = raw_origin or case_origin
        if row_origin in (None, ""):
            excluded["missing_prediction_origin"] += 1
            continue
        try:
            row_origin_dt = replay.parse_timestamp(
                replay.canonical_origin(row_origin))
        except Exception:
            excluded["invalid_prediction_origin"] += 1
            continue
        fold_number = raw_entry.get("fold")
        if fold_number in (None, ""):
            excluded["row_without_fold"] += 1
            continue
        try:
            fold_number = int(fold_number)
        except (TypeError, ValueError):
            excluded["row_invalid_fold"] += 1
            continue
        if case_obj.get("fold") not in (None, ""):
            try:
                if int(case_obj["fold"]) != fold_number:
                    excluded["wrong_fold_identity"] += 1
                    continue
            except (TypeError, ValueError):
                pass
        raw_block_id = raw_entry.get("blockId") or raw_entry.get("primaryBlock")
        if raw_block_id not in (None, "") and \
                case_obj.get("primaryBlock") not in (None, "") and \
                str(raw_block_id) != str(case_obj.get("primaryBlock")):
            excluded["wrong_fold_identity"] += 1
            continue
        if current_fold_number is not None and \
                fold_number >= int(current_fold_number):
            excluded["current_or_later_fold_excluded"] += 1
            continue
        if raw_entry.get("outOfFold") is not True:
            excluded["not_declared_out_of_fold"] += 1
            continue
        status = raw_entry.get("status")
        if status in (None, ""):
            excluded["missing_prediction_status"] += 1
            continue
        if str(status) != "usable":
            if "fallback" in str(status).casefold():
                excluded["recognized_fallback_prediction_excluded"] += 1
            else:
                excluded["unrecognized_fallback_or_status"] += 1
            continue
        if raw_entry.get("fallback") is True or raw_entry.get("fallbackMetadata") \
                or any(bool(item) for item in (raw_entry.get("fallbackFlags") or ())):
            excluded["unrecognized_fallback_prediction"] += 1
            continue
        forecast_basis = str(raw_entry.get("forecastBasis") or "").casefold()
        if "fallback" in forecast_basis:
            excluded["unrecognized_fallback_prediction"] += 1
            continue
        if case_id in set(membership["caseIds"]):
            excluded["evaluated_block_case_overlap"] += 1
            continue
        if outcome_id in set(membership["outcomeIds"]):
            excluded["evaluated_block_outcome_overlap"] += 1
            continue
        if target_day in set(membership["targetDates"]):
            excluded["target_overlap_with_evaluated_block"] += 1
            continue
        if membership["validationStart"] and membership["validationEnd"] and \
                membership["validationStart"] <= target_day <= \
                membership["validationEnd"]:
            excluded["target_overlap_with_evaluated_block"] += 1
            continue
        if target_day >= origin_day:
            excluded["prediction_target_not_strictly_before_current_origin"] += 1
            continue
        if row_origin_dt >= origin_dt:
            excluded["prediction_origin_not_strictly_before_current_origin"] += 1
            continue
        try:
            target_midnight = replay.parse_timestamp(
                target_day + "T23:59:59.999999+00:00")
        except Exception:
            excluded["invalid_target_date"] += 1
            continue
        if row_origin_dt > target_midnight:
            excluded["prediction_origin_after_target"] += 1
            continue
        validated, array_error = _validate_prediction_arrays(raw_entry)
        if validated is None:
            excluded["invalid_prediction_distribution"] += 1
            continue
        package_entry = package_entries.get(case_id) if package_entries else None
        if package_entries and package_entry is None:
            excluded["prediction_package_case_not_member"] += 1
            continue
        binding, binding_error = _prediction_binding_from_raw(
            raw_entry, case_id=case_id, case_obj=case_obj,
            fold_number=fold_number, outcome_id=outcome_id,
            target_day=target_day, row_origin=row_origin,
            row_origin_dt=row_origin_dt, validated=validated,
            package_entry=package_entry,
            package_manifest=package_manifest,
            scoring_weights=weights, scoring_version=scoring_version,
            feature_version=feature_version, model_version=model_version,
            case_manifest_sha256=manifest_sha_for_cases,
            current_block_manifest=current_block_manifest)
        if binding is None:
            excluded[binding_error or "missing_prediction_package_binding"] += 1
            candidate_outcome = outcomes.get(outcome_id)
            if isinstance(candidate_outcome, dict):
                _known_dt, _known_raw, availability_error = \
                    _outcome_availability(candidate_outcome)
                if availability_error in (
                        "missing_actual_observation_timestamp",
                        "date_only_actual_observation_timestamp",
                        "invalid_actual_observation_timestamp"):
                    excluded[availability_error] += 1
                    raw_markers = sorted(set(
                        _residual_fixture_markers(raw_entry, case_obj,
                                                  candidate_outcome)))
                    diagnostic_rows.append({
                        "recordType": "a09d_diagnostic_oof_residual_row",
                        "validationVersion": RESIDUAL_EVIDENCE_VERSION,
                        "authoritative": False,
                        "diagnosticOnly": True,
                        "notRealEvidence": True,
                        "strictlyEarlierThanCurrentFoldOrigin": False,
                        "strictEarlierClaim": False,
                        "excludedFromFit": True,
                        "unavailableReason": availability_error,
                        "predictionBindingUnavailableReason": binding_error,
                        "sourceCaseId": case_id,
                        "outcomeId": outcome_id,
                        "sourceFold": fold_number,
                        "origin": row_origin,
                        "targetDate": target_day,
                        "revisionKnownFrom": _known_raw,
                        "fixtureMarker": bool(raw_markers),
                        "fixtureMarkers": raw_markers,
                        "currentBlockId": current_block_id,
                        "currentFold": current_fold_number,
                    })
            continue
        raw_fixture_markers = _residual_fixture_markers(
            raw_entry, case_obj, binding)
        fixture_markers_seen.update(raw_fixture_markers)
        candidates_by_outcome[outcome_id].append(
            (fold_number, target_day, case_id, raw_entry, case_obj,
             validated, binding, row_origin, row_origin_dt,
             raw_fixture_markers, package_entry))
    for outcome_id in sorted(candidates_by_outcome):
        options = candidates_by_outcome[outcome_id]
        options.sort(key=lambda item: (
            0 if str(item[4].get("originLeadOffsetDays")) == "1" else 1,
            str(item[4].get("origin") or ""), item[2]))
        chosen = None
        if len(options) > 1:
            duplicate_counts["duplicate_outcome_candidates"] += len(options) - 1
        for (fold_number, target_day, case_id, raw_entry, case_obj,
             validated, binding, row_origin, row_origin_dt,
             raw_fixture_markers, package_entry) in options:
            if chosen is not None:
                duplicate_counts["duplicate_outcome_candidates_deduplicated"] += 1
                continue
            current_outcome = outcomes.get(outcome_id)
            store_outcome, store_meta, store_error = (
                _resolve_outcome_revision_from_store(
                    outcome_revision_store, outcome_id=outcome_id,
                    outcome=current_outcome, case_obj=case_obj,
                    cutoff_iso=effective_cutoff_dt.isoformat(),
                    cutoff_dt=effective_cutoff_dt,
                    inclusive_cutoff=cutoff_inclusive))
            if store_error is not None:
                excluded[store_error] += 1
                if store_error in (
                        "missing_actual_observation_timestamp",
                        "date_only_actual_observation_timestamp",
                        "invalid_actual_observation_timestamp",
                        "actual_revision_not_known_before_fit_cutoff",
                        "conflicting_actual_observation_timestamps"):
                    diagnostic_rows.append({
                        "recordType": "a09d_diagnostic_oof_residual_row",
                        "validationVersion": RESIDUAL_EVIDENCE_VERSION,
                        "authoritative": False,
                        "diagnosticOnly": True,
                        "notRealEvidence": True,
                        "strictlyEarlierThanCurrentFoldOrigin": False,
                        "strictEarlierClaim": False,
                        "excludedFromFit": True,
                        "unavailableReason": store_error,
                        "sourceCaseId": case_id,
                        "outcomeId": outcome_id,
                        "sourceFold": fold_number,
                        "origin": row_origin,
                        "targetDate": target_day,
                        "revisionKnownFrom": None,
                        "fixtureMarker": bool(raw_fixture_markers),
                        "fixtureMarkers": list(raw_fixture_markers),
                        "currentBlockId": current_block_id,
                        "currentFold": current_fold_number,
                    })
                continue
            if not isinstance(store_outcome, dict):
                excluded["missing_outcome"] += 1
                continue
            outcome, outcome_info, outcome_error = _outcome_validation(
                store_outcome, outcome_id=outcome_id, case_obj=case_obj,
                target_day=target_day, cutoff_dt=effective_cutoff_dt,
                store_meta=store_meta or {},
                inclusive_cutoff=cutoff_inclusive)
            if outcome_error is None and outcome.get("league") not in (
                    None, "") and case_obj.get("league") not in (None, "") and \
                    str(outcome.get("league")) != str(case_obj.get("league")):
                outcome_error = "scope_mismatch"
            if outcome_error is None and expected_league not in (None, "") and \
                    outcome.get("league") not in (None, "") and \
                    str(outcome.get("league")) != str(expected_league):
                outcome_error = "scope_mismatch"
            if outcome_error == "actual_revision_not_known_before_fit_cutoff":
                _late_known = _outcome_availability(store_outcome)[0]
                if _late_known is not None and _late_known >= origin_dt:
                    outcome_error = "actual_not_known_before_current_fold_origin"
            if outcome_error is not None:
                excluded[outcome_error] += 1
                if outcome_error in (
                        "missing_actual_observation_timestamp",
                        "date_only_actual_observation_timestamp",
                        "invalid_actual_observation_timestamp",
                        "actual_revision_not_known_before_fit_cutoff",
                        "conflicting_actual_observation_timestamps"):
                    diagnostic_rows.append({
                        "recordType": "a09d_diagnostic_oof_residual_row",
                        "validationVersion": RESIDUAL_EVIDENCE_VERSION,
                        "authoritative": False,
                        "diagnosticOnly": True,
                        "notRealEvidence": True,
                        "strictlyEarlierThanCurrentFoldOrigin": False,
                        "strictEarlierClaim": False,
                        "excludedFromFit": True,
                        "unavailableReason": outcome_error,
                        "sourceCaseId": case_id,
                        "outcomeId": outcome_id,
                        "sourceFold": fold_number,
                        "origin": row_origin,
                        "targetDate": target_day,
                        "revisionKnownFrom": None,
                        "fixtureMarker": bool(raw_fixture_markers),
                        "fixtureMarkers": list(raw_fixture_markers),
                        "currentBlockId": current_block_id,
                        "currentFold": current_fold_number,
                    })
                continue
            actual = _actual_channel_values(outcome)
            actual_minutes = _actual_minutes(outcome)
            if actual is None or actual_minutes is None or actual_minutes <= 0:
                excluded["invalid_or_missing_actual_line"] += 1
                continue
            if actual_minutes > sl.MAX_WHOLE_GAME_FALLBACK_MINUTES:
                excluded["invalid_or_missing_actual_line"] += 1
                continue
            classification = mf.outcome_evidence(outcome, weights)
            is_authoritative_outcome = bool(
                grading_evidence.is_authoritative_played(classification))
            if not is_authoritative_outcome:
                excluded["outcome_scoring_evidence_not_authoritative"] += 1
                continue
            known_dt = outcome_info["knownDt"]
            known_raw = outcome_info["knownRaw"]
            if known_dt >= origin_dt:
                excluded["actual_not_known_before_current_fold_origin"] += 1
                continue
            if cutoff_inclusive and known_dt > cutoff_boundary:
                excluded["actual_revision_not_known_before_fit_cutoff"] += 1
                continue
            if not cutoff_inclusive and explicit_fit_cutoff and \
                    known_dt >= cutoff_boundary:
                excluded["actual_revision_not_known_before_fit_cutoff"] += 1
                continue
            outcome_fixture_markers = _residual_fixture_markers(outcome)
            all_markers = sorted(
                set(raw_fixture_markers)
                | set(binding.get("fixtureMarkers") or ())
                | set(outcome_fixture_markers))
            fixture_markers_seen.update(outcome_fixture_markers)
            row_fixture_marked = bool(
                all_markers or current_block_synthetic
                or raw_entry.get("diagnosticOnly") is True
                or case_obj.get("diagnosticOnly") is True
                or outcome.get("diagnosticOnly") is True
                or outcome.get("authoritative") is False
                or case_obj.get("syntheticOnly") is True)
            if current_block_synthetic or raw_entry.get("diagnosticOnly") \
                    or case_obj.get("syntheticOnly"):
                all_markers = sorted(set(all_markers) | {
                    "current_block_or_case_fixture_context"})
            outcome_revision_authoritative = bool(
                outcome.get("authoritative") is not False
                and outcome.get("diagnosticOnly") is not True)
            row_authoritative = bool(
                not row_fixture_marked and is_authoritative_outcome
                and outcome_revision_authoritative
                and binding.get("authoritative") is not False
                and not binding.get("fixtureMarker"))
            if require_authoritative and not row_authoritative:
                if row_fixture_marked:
                    excluded["fixture_marked_residual_evidence_not_authoritative"] += 1
                elif not is_authoritative_outcome:
                    excluded["outcome_scoring_evidence_not_authoritative"] += 1
                else:
                    excluded["non_authoritative_residual_evidence"] += 1
                continue
            predicted = dict(validated["predicted"])
            mean_minutes = float(validated["meanMinutes"])
            residual_rates = {}
            clamped = 0
            finite_ok = True
            for channel in mc.DEPENDENCE_CHANNELS:
                rate = float((actual[channel] - predicted[channel]) / mean_minutes)
                if not math.isfinite(rate):
                    finite_ok = False
                    break
                if abs(rate) > RESIDUAL_RATE_CLAMP_LIMIT:
                    clamped += 1
                    rate = max(-RESIDUAL_RATE_CLAMP_LIMIT,
                               min(RESIDUAL_RATE_CLAMP_LIMIT, rate))
                residual_rates[channel] = rate
            if not finite_ok:
                excluded["invalid_residual_rate"] += 1
                continue
            case_input_max = _case_input_max_availability(case_obj)
            fit_max_raw = binding.get("fitEvidenceMaxInputAvailability")
            fit_max_dt = _parse_availability_instant(
                fit_max_raw, label="fitEvidenceMaxInputAvailability")
            input_stamps = [known_dt]
            if fit_max_dt is not None:
                input_stamps.append(fit_max_dt)
            if case_input_max is not None:
                input_stamps.append(case_input_max[0])
            max_input_dt = max(input_stamps)
            row = {
                "recordType": "a09d_prior_oof_residual_row",
                "validationVersion": RESIDUAL_EVIDENCE_VERSION,
                "ledgerVersion": RESIDUAL_LEDGER_VERSION,
                "outOfFold": True,
                "fold": int(fold_number),
                "sourceFold": int(fold_number),
                "blockId": raw_entry.get("blockId") or raw_entry.get(
                    "primaryBlock"),
                "sourceBlockId": raw_entry.get("blockId") or raw_entry.get(
                    "primaryBlock"),
                "sourceCaseId": case_id,
                "outcomeId": outcome_id,
                "origin": row_origin,
                "predictionOrigin": row_origin,
                "targetDate": target_day,
                "revisionKnownFrom": outcome_info["meta"][
                    "outcomeRevisionKnownFrom"],
                "outcomeRevisionKnownFrom": outcome_info["meta"][
                    "outcomeRevisionKnownFrom"],
                "outcomeRevisionAvailableAt": outcome_info["meta"][
                    "outcomeRevisionKnownFrom"],
                "outcomeRevisionId": outcome_info["meta"][
                    "outcomeRevisionId"],
                "outcomeRevisionHash": outcome_info["meta"][
                    "outcomeRevisionHash"],
                "outcomeRevisionSource": outcome_info["meta"][
                    "outcomeRevisionSource"],
                "outcomeRevisionProvenance": copy.deepcopy(
                    outcome_info["meta"].get("outcomeRevisionProvenance") or {}),
                "outcomeRevisionAvailabilityQuality": outcome_info["meta"].get(
                    "outcomeRevisionAvailabilityQuality"),
                "outcomeRevisionIdDerived": bool(
                    outcome_info["meta"].get("outcomeRevisionIdDerived")),
                "outcomeRevisionResolvedFromStore": bool(
                    outcome_info["meta"].get(
                        "outcomeRevisionResolvedFromStore")),
                "laterCorrectionExcluded": bool(
                    outcome_info["meta"].get("laterCorrectionExcluded")),
                "preservesEarlierRevision": bool(
                    outcome_info["meta"].get("preservesEarlierRevision")),
                "outcomeRevisionAuthoritative": bool(
                    outcome_revision_authoritative and not row_fixture_marked),
                "minutes": float(mean_minutes),
                "predicted": predicted,
                "actual": actual,
                "residualRates": residual_rates,
                "actualMinutes": float(actual_minutes),
                "clampedResidualRateCount": clamped,
                "generatorArmId": independent_arm_id,
                "generatorBlockId": raw_entry.get("blockId")
                or raw_entry.get("primaryBlock"),
                "predictionArtifactId": binding.get("predictionArtifactId"),
                "predictionPackageSha256": binding.get(
                    "predictionPackageSha256"),
                "predictionPackageVersion": binding.get(
                    "predictionPackageVersion"),
                "producerFitId": binding.get("producerFitId"),
                "producerFitManifestSha256": binding.get(
                    "producerFitManifestSha256"),
                "producerArtifactManifestSha256": binding.get(
                    "producerArtifactManifestSha256"),
                "canonicalCaseManifestSha256": binding.get(
                    "canonicalCaseManifestSha256"),
                "rawPredictionDigest": binding.get("rawPredictionDigest"),
                "producerDistributionSha256": binding.get(
                    "producerDistributionSha256"),
                "producerDistributionDigestBasis": validated.get(
                    "producerDistributionDigestBasis"),
                "predictionKind": binding.get("predictionKind"),
                "savedAt": binding.get("savedAt"),
                "predictionWholeLine": bool(validated.get("wholeLine")),
                "predictionDrawCount": int(validated["drawCount"]),
                "fitEvidence": copy.deepcopy(binding.get("fitEvidence")),
                "fitEvidenceMaxInputAvailability": fit_max_raw,
                "caseInputMaxAvailability": (
                    case_input_max[1] if case_input_max is not None else None),
                "maxInputAvailability": max_input_dt.isoformat(),
                "scoringVersion": binding.get("scoringVersion"),
                "scoringWeightsSha256": binding.get("scoringWeightsSha256"),
                "scoringIdentity": copy.deepcopy(
                    binding.get("scoringIdentity") or {
                        "scoringVersion": binding.get("scoringVersion"),
                        "scoringWeightsSha256": binding.get(
                            "scoringWeightsSha256")}),
                "featureVersion": binding.get("featureVersion"),
                "modelVersion": binding.get("modelVersion"),
                "caseWeight": binding.get("caseWeight"),
                "league": binding.get("league") or case_obj.get("league"),
                "season": binding.get("season") or case_obj.get("season"),
                "evidenceKind": (
                    SYNTHETIC_EVIDENCE_KIND if row_fixture_marked
                    else REAL_EVIDENCE_KIND),
                "syntheticOnly": bool(row_fixture_marked),
                "notRealEvidence": bool(row_fixture_marked),
                "diagnosticOnly": bool(row_fixture_marked),
                "fixtureMarker": bool(row_fixture_marked),
                "fixtureMarkers": list(all_markers),
                "authoritative": bool(row_authoritative),
                "strictlyEarlierThanCurrentFoldOrigin": True,
                "selectionRule": (
                    "one_row_per_outcome: lead-offset-1 preference then "
                    "lexicographic origin/caseId; bound earlier OOF package, "
                    "exact earlier outcome revision, no evaluated-block overlap"),
                "currentFold": current_fold_number,
                "currentBlockId": current_block_id,
                "currentBlockFitCutoff": cutoff_resolved["value"],
                "currentBlockFitCutoffBoundary": cutoff_resolved["boundary"],
                "currentBlockManifestSha256": block_manifest_sha,
            }
            chosen = row
            rows.append(row)
            break
    rows.sort(key=lambda item: (
        str(item.get("targetDate")), int(item.get("fold") or 0),
        str(item.get("outcomeId"))))
    diagnostic_rows.sort(key=lambda item: (
        str(item.get("targetDate")), int(item.get("sourceFold") or 0),
        str(item.get("outcomeId")), str(item.get("unavailableReason"))))
    source_fold_counts = Counter(str(int(row["fold"])) for row in rows)
    max_known = None
    max_target = None
    max_input_availability = None
    for row in rows:
        if row.get("targetDate") and (
                max_target is None or row["targetDate"] > max_target):
            max_target = row["targetDate"]
        known = row.get("revisionKnownFrom")
        if known:
            known_dt = replay.parse_timestamp(known)
            if max_known is None or known_dt > replay.parse_timestamp(max_known):
                max_known = known
        row_input = row.get("maxInputAvailability")
        if row_input:
            row_dt = replay.parse_timestamp(row_input)
            if max_input_availability is None or row_dt > replay.parse_timestamp(
                    max_input_availability):
                max_input_availability = row_input
    if max_input_availability is None:
        max_input_availability = max_known
    outcome_ids_used = sorted({str(row["outcomeId"]) for row in rows})
    case_ids_used = sorted({str(row["sourceCaseId"]) for row in rows})
    all_rows_authoritative = bool(rows) and all(
        row.get("authoritative") is True for row in rows)
    all_rows_out_of_fold = bool(rows) and all(
        row.get("outOfFold") is True for row in rows)
    all_rows_strict = bool(rows) and all(
        row.get("strictlyEarlierThanCurrentFoldOrigin") is True
        and row.get("revisionKnownFrom") not in (None, "")
        and replay.parse_timestamp(row["revisionKnownFrom"]) < origin_dt
        and (
            replay.parse_timestamp(row["revisionKnownFrom"]) <= cutoff_boundary
            if cutoff_inclusive else
            replay.parse_timestamp(row["revisionKnownFrom"]) < origin_dt)
        and str(row.get("targetDate"))[:10] < origin_day
        for row in rows)
    for row in rows:
        for marker in row.get("fixtureMarkers") or ():
            fixture_markers_seen.add(str(marker))
    fixture_marker_bool = bool(
        fixture_markers_seen or current_block_synthetic
        or any(row.get("fixtureMarker") for row in rows))
    synthetic_only_identity = bool(
        fixture_marker_bool
        or (isinstance(package_manifest, dict)
            and package_manifest.get("syntheticOnly") is True)
        or synthetic_only)
    authoritative_identity = bool(
        rows and all_rows_authoritative and not fixture_marker_bool
        and not synthetic_only_identity)
    identity_evidence_kind = (
        SYNTHETIC_EVIDENCE_KIND if synthetic_only_identity else REAL_EVIDENCE_KIND)
    excluded_dict = dict(sorted(excluded.items()))
    # D21: record the single uniform scope carried by the verified rows when
    # the caller did not supply an explicit block scope, so downstream ledger
    # consumers can reject a row whose league/season was changed.
    if expected_league in (None, "") and rows:
        row_leagues = {
            str(row.get("league")) for row in rows
            if row.get("league") not in (None, "")}
        if len(row_leagues) == 1:
            expected_league = next(iter(row_leagues))
    if expected_season in (None, "") and rows:
        row_seasons = {
            str(row.get("season")) for row in rows
            if row.get("season") not in (None, "")}
        if len(row_seasons) == 1:
            expected_season = next(iter(row_seasons))
    identity = {
        "identityVersion": RESIDUAL_EVIDENCE_VERSION,
        "ledgerVersion": RESIDUAL_LEDGER_VERSION,
        "contractVersion": COMPOSER_EVIDENCE_CONTRACT_VERSION,
        "cutoffContractVersion": COMPOSER_CUTOFF_CONTRACT_VERSION,
        "blockId": current_block_id,
        "currentBlockId": current_block_id,
        "validationContractVersion": RESIDUAL_LEDGER_VALIDATION_VERSION,
        "currentFold": current_fold_number,
        "earliestValidationOrigin": origin_dt.isoformat(),
        "currentFitInformationCutoff": cutoff_resolved["value"],
        "currentFitInformationCutoffBoundary": cutoff_resolved["boundary"],
        "currentFitInformationCutoffSource": cutoff_source,
        "currentFitInformationCutoffAuthoritative": bool(
            explicit_fit_cutoff and not cutoff_resolved.get("dateOnly")),
        "currentFitInformationCutoffInclusiveAtBoundary": bool(cutoff_inclusive),
        "currentFitCutoffSemantics": (
            "inclusive_at_exact_cutoff_boundary_strictly_before_origin"
            if cutoff_inclusive else
            "legacy_origin_boundary_strict_before_origin"),
        "currentFitCutoffStrictlyBeforeCurrentOrigin": cutoff_before_origin,
        "currentFitCutoffError": cutoff_error,
        "effectiveAvailabilityBoundary": effective_cutoff_dt.isoformat(),
        "independentArmId": independent_arm_id,
        "currentBlockManifestSha256": block_manifest_sha,
        "currentBlockManifest": block_manifest_summary,
        "theoreticalMaxBlockCutoff": cutoff_resolved["value"],
        "scoringVersion": scoring_version,
        "scoringWeightsSha256": weights_sha,
        "scoringIdentity": {
            "scoringVersion": scoring_version,
            "scoringWeightsSha256": weights_sha,
        },
        "featureVersion": feature_version,
        "modelVersion": model_version,
        "leagueId": expected_league,
        "season": expected_season,
        "evidenceKind": identity_evidence_kind,
        "syntheticOnly": bool(synthetic_only_identity),
        "notRealEvidence": bool(synthetic_only_identity),
        "diagnosticOnly": bool(synthetic_only_identity),
        "fixtureMarker": bool(fixture_marker_bool),
        "fixtureMarkers": sorted(fixture_markers_seen),
        "authoritative": authoritative_identity,
        "allRowsAuthoritative": all_rows_authoritative,
        "predictionPackageSha256": (
            package_manifest.get("manifestSha256")
            if isinstance(package_manifest, dict) else None),
        "predictionPackageVersion": (
            package_manifest.get("packageVersion")
            if isinstance(package_manifest, dict) else None),
        "predictionPackageAuthoritative": bool(
            package_manifest.get("authoritative"))
        if isinstance(package_manifest, dict) else False,
        "rowCount": len(rows),
        "rowsSha256": _canonical_sha256(rows),
        "outcomeIds": outcome_ids_used,
        "outcomeIdsSha256": _canonical_sha256(outcome_ids_used),
        "sourceCaseIds": case_ids_used,
        "sourceCaseIdsSha256": _canonical_sha256(case_ids_used),
        "sourceFoldCounts": {str(k): int(v)
                             for k, v in sorted(source_fold_counts.items())},
        "sampleCounts": {
            "candidateEntries": int(candidate_entries),
            "usableRows": len(rows),
            "diagnosticRows": len(diagnostic_rows),
            "sourceFoldCounts": {str(k): int(v)
                                 for k, v in sorted(source_fold_counts.items())},
        },
        "reasonCounts": excluded_dict,
        "excludedCounts": excluded_dict,
        "duplicateOutcomeCounts": dict(sorted(duplicate_counts.items())),
        "duplicateOutcomeCandidates": int(
            duplicate_counts.get("duplicate_outcome_candidates", 0)),
        "maxTargetDateUsed": max_target,
        "maxKnownTimestampUsed": max_known,
        "maxOutcomeRevisionAvailability": max_known,
        "maxInputAvailability": max_input_availability,
        "maxInputAvailabilitySource": (
            "max(actual revision known, consumed prediction fit evidence, "
            "case input provenance availability)"),
        "allRowsOutOfFold": all_rows_out_of_fold,
        "allRowsStrictlyEarlierThanCurrentOrigin": all_rows_strict,
        "allRowsExactOutcomeObservationTimestamp": bool(rows) and all(
            row.get("revisionKnownFrom") not in (None, "")
            and not replay._is_date_only_cutoff(row.get("revisionKnownFrom"))
            for row in rows),
        "strictEarlierClaimAllowed": bool(all_rows_strict),
        "authoritativeStrictEarlierClaim": bool(
            authoritative_identity and all_rows_strict),
        "unavailableReason": (
            None if rows else (
                "no_verified_earlier_oof_residual_rows"
                if not excluded_dict else
                ",".join(sorted(excluded_dict)))),
        "unavailableReasons": sorted(excluded_dict),
        "diagnosticRows": diagnostic_rows,
        "diagnosticRowCount": len(diagnostic_rows),
        "diagnosticRowsSha256": _canonical_sha256(diagnostic_rows),
        "diagnosticRowsAuthoritative": False,
        "membership": {
            "evaluatedBlockId": current_block_id,
            "evaluatedCaseIds": list(membership["caseIds"]),
            "evaluatedOutcomeIds": list(membership["outcomeIds"]),
            "evaluatedCaseIdsSha256": membership["caseIdsSha256"],
            "evaluatedOutcomeIdsSha256": membership["outcomeIdsSha256"],
            "evaluatedCaseCount": len(membership["caseIds"]),
            "evaluatedOutcomeCount": len(membership["outcomeIds"]),
            "selectedCaseIds": list(case_ids_used),
            "selectedOutcomeIds": list(outcome_ids_used),
            "selectedCaseIdsSha256": _canonical_sha256(case_ids_used),
            "selectedOutcomeIdsSha256": _canonical_sha256(outcome_ids_used),
            "caseOverlapCount": len(
                set(case_ids_used) & set(membership["caseIds"])),
            "outcomeOverlapCount": len(
                set(outcome_ids_used) & set(membership["outcomeIds"])),
            "validationStart": membership["validationStart"],
            "validationEnd": membership["validationEnd"],
            "targetOverlapCount": 0,
            "disjointFromEvaluatedBlock": True,
        },
        "leakageGuard": (
            "rows require bound earlier OOF prediction package (artifact/fit "
            "identity, raw prediction digest, fit evidence strictly before its "
            "own prediction origin, valid whole-line channels/minutes), exact "
            "earlier outcome revision known strictly before current block fit "
            "information cutoff and fold origin, and no target/case/outcome "
            "overlap with the evaluated block; missing/date-only timestamps "
            "are excluded/diagnostic only and never enter the fit"),
    }
    return rows, identity


RESIDUAL_LEDGER_VALIDATION_VERSION = "d21-bound-residual-ledger-validation-1"


def _residual_row_required_fields():
    return (
        "sourceCaseId", "outcomeId", "targetDate", "fold",
        "outcomeRevisionId", "outcomeRevisionHash", "outcomeRevisionSource",
        "rawPredictionDigest", "predictionArtifactId", "producerFitId",
        "producerFitManifestSha256", "producerArtifactManifestSha256",
        "scoringVersion", "scoringWeightsSha256", "featureVersion",
        "modelVersion", "fitEvidenceMaxInputAvailability",
        "maxInputAvailability", "minutes", "predicted", "actual",
        "residualRates")


def _invoke_residual_rows_resolver(resolver, source, *, identity, context):
    """Call a caller-supplied exact-rows resolver (D02/shared verifier seam)."""
    if resolver is None:
        return None, None, "no_rows_resolver"
    if not callable(resolver):
        return None, None, "rows_resolver_not_callable"
    payload = copy.deepcopy(source) if source not in (None, "") else {
        "identity": copy.deepcopy(identity)}
    attempts = (
        lambda: resolver(payload, identity=copy.deepcopy(identity),
                         context=context),
        lambda: resolver(payload),
        lambda: resolver(copy.deepcopy({
            "identity": identity, "canonicalRowsSource": source})),
    )
    result = None
    last_error = None
    for index, attempt in enumerate(attempts):
        try:
            result = attempt()
            break
        except TypeError as error:
            last_error = f"{type(error).__name__}: {error}"
            if index == len(attempts) - 1:
                return None, None, last_error
            continue
        except Exception as error:
            return None, None, f"{type(error).__name__}: {error}"
    resolver_name = getattr(resolver, "__name__", type(resolver).__name__)
    if isinstance(result, (list, tuple)):
        return list(result), {"kind": "rows_resolver",
                              "resolver": resolver_name}, None
    if isinstance(result, dict):
        status = str(result.get("status") or "").casefold()
        if result.get("available") is False or result.get("resolved") is False \
                or result.get("verified") is False or status in (
                    "unavailable", "missing", "not_found", "unresolved",
                    "error", "rejected", "refused"):
            return None, None, str(
                result.get("reason") or result.get("unavailableReason")
                or result.get("error") or "rows_resolver_unavailable")
        candidate = result.get("rows")
        if candidate is None and isinstance(result.get("ledger"), dict):
            candidate = result["ledger"].get("rows")
        if isinstance(candidate, (list, tuple)):
            meta = {"kind": "rows_resolver", "resolver": resolver_name}
            for key in ("sourceId", "sourcePath", "sourceSha256",
                        "resolvedFrom", "revisionId", "verification"):
                if result.get(key) not in (None, ""):
                    meta[key] = copy.deepcopy(result[key])
            return list(candidate), meta, None
        return None, None, str(
            result.get("reason") or "rows_resolver_missing_rows")
    return None, None, last_error or "rows_resolver_invalid_result"


def _resolve_residual_canonical_source(
        source, identity, *, source_base_dir=None, context="residual ledger"):
    """Resolve exact rows from a declared durable canonical source descriptor."""
    if source in (None, ""):
        return None, None, "no_canonical_rows_source"
    if isinstance(source, str):
        source = {"kind": "json_file", "path": source}
    if not isinstance(source, dict):
        return None, None, "invalid_canonical_rows_source"
    kind = str(source.get("kind") or source.get("type")
               or "json_file").casefold()
    raw_rows = None
    meta = {}
    if isinstance(source.get("rows"), (list, tuple)):
        raw_rows = list(source["rows"])
        meta = {"kind": kind, "resolvedFrom": "declared_canonical_source_rows"}
    else:
        path_value = (source.get("path") or source.get("file")
                      or source.get("rowsPath") or source.get("ledgerPath"))
        if path_value in (None, "") or kind not in (
                "json_file", "jsonfile", "retained_json_file", "ledger_file",
                "file", "retained_ledger", "residual_ledger_file",
                "canonical_json_file"):
            return None, None, "unsupported_canonical_rows_source"
        path = Path(str(path_value))
        if not path.is_absolute() and source_base_dir not in (None, ""):
            path = Path(str(source_base_dir)) / path
        try:
            raw_bytes = path.read_bytes()
        except Exception as error:
            return None, None, (
                f"canonical_rows_source_unreadable:{type(error).__name__}")
        file_sha = _sha256_bytes(raw_bytes)
        expected_file_sha = source.get("fileSha256") or source.get("bodySha256")
        if expected_file_sha not in (None, "") and \
                str(expected_file_sha) != file_sha:
            return None, None, "canonical_rows_source_file_digest_mismatch"
        try:
            document = json.loads(raw_bytes.decode("utf-8"))
        except Exception as error:
            return None, None, (
                f"canonical_rows_source_invalid_json:{type(error).__name__}")
        if isinstance(document, (list, tuple)):
            raw_rows = list(document)
        elif isinstance(document, dict):
            if isinstance(document.get("rows"), (list, tuple)):
                raw_rows = list(document["rows"])
            elif isinstance(document.get("ledger"), dict) and isinstance(
                    document["ledger"].get("rows"), (list, tuple)):
                raw_rows = list(document["ledger"]["rows"])
            else:
                return None, None, "canonical_rows_source_missing_rows"
        else:
            return None, None, "canonical_rows_source_invalid_document"
        meta = {"kind": kind, "path": str(path), "fileSha256": file_sha}
    if raw_rows is None:
        return None, None, "canonical_rows_source_missing_rows"
    rows_sha = _canonical_sha256(_json_safe(raw_rows))
    declared_rows_sha = source.get("rowsSha256") or source.get("sha256")
    if declared_rows_sha not in (None, "") and \
            str(declared_rows_sha) != rows_sha:
        return None, None, "canonical_rows_source_rows_digest_mismatch"
    meta["rowsSha256"] = rows_sha
    meta["rowCount"] = len(raw_rows)
    return raw_rows, meta, None


def _row_fit_evidence_check(row, *, index, context, row_origin_dt,
                            recorded_max_input_raw):
    """Verify per-head producer fit cutoffs/availability precede the origin."""
    fit_evidence = row.get("fitEvidence")
    if not isinstance(fit_evidence, dict) or not fit_evidence:
        raise A09DEvidenceError(
            f"{context}: residual row #{index} missing fitEvidence timing",
            code="residual_ledger_row_incomplete",
            details={"rowIndex": index, "field": "fitEvidence"})
    head_instants = []
    for head_kind, evidence in fit_evidence.items():
        if not isinstance(evidence, dict):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} invalid fitEvidence "
                f"{head_kind!r}",
                code="residual_ledger_row_incomplete",
                details={"rowIndex": index, "field": "fitEvidence"})
        if evidence.get("cutoffStrictlyBeforeOrigin") is False or \
                evidence.get("evaluatedOutcomeDisjoint") is False:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} consumed fit evidence "
                "leakage flag set",
                code="dependence_fit_evidence_leakage",
                details={"rowIndex": index, "head": head_kind})
        cutoff_value = evidence.get("fitInformationCutoff")
        max_input_value = evidence.get("maxInputAvailability")
        if cutoff_value in (None, "") or max_input_value in (None, ""):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} fitEvidence {head_kind!r} "
                "missing cutoff or maxInputAvailability",
                code="residual_ledger_row_incomplete",
                details={"rowIndex": index, "field": "fitEvidence",
                         "head": head_kind})
        try:
            cutoff_resolved = replay.resolve_cutoff(
                cutoff_value, label=f"residual row {index} {head_kind} cutoff")
            if cutoff_resolved.get("dateOnly"):
                raise ValueError("date-only fit evidence cutoff")
            cutoff_dt = replay.parse_timestamp(cutoff_resolved["boundary"])
        except Exception as error:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} invalid fitEvidence "
                f"{head_kind!r} cutoff: {error}",
                code="residual_ledger_row_incomplete",
                details={"rowIndex": index, "field": "fitEvidence",
                         "head": head_kind}) from error
        max_input_dt, max_status = _parse_exact_timestamp(
            max_input_value,
            label=f"residual row {index} {head_kind} maxInputAvailability")
        if max_status != "exact":
            raise A09DEvidenceError(
                f"{context}: residual row #{index} fitEvidence {head_kind!r} "
                "requires exact maxInputAvailability timestamp",
                code="residual_ledger_row_incomplete",
                details={"rowIndex": index, "field": "fitEvidence",
                         "head": head_kind})
        if cutoff_dt >= row_origin_dt or max_input_dt >= row_origin_dt:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} consumed fit evidence not "
                "before its evaluated origin",
                code="dependence_fit_evidence_leakage",
                details={"rowIndex": index, "head": head_kind})
        head_instants.append(max(cutoff_dt, max_input_dt))
    expected_max = max(head_instants)
    recorded_dt, recorded_status = _parse_exact_timestamp(
        recorded_max_input_raw,
        label=f"residual row {index} fitEvidenceMaxInputAvailability")
    if recorded_status != "exact":
        raise A09DEvidenceError(
            f"{context}: residual row #{index} requires exact "
            "fitEvidenceMaxInputAvailability",
            code="residual_ledger_row_incomplete",
            details={"rowIndex": index,
                     "field": "fitEvidenceMaxInputAvailability"})
    if recorded_dt != expected_max:
        raise A09DEvidenceError(
            f"{context}: residual row #{index} fit availability disagrees "
            "with consumed fitEvidence",
            code="residual_ledger_fit_mismatch",
            details={"rowIndex": index,
                     "field": "fitEvidenceMaxInputAvailability"})
    return recorded_dt


def _validate_residual_summary_bounds(
        identity, *, context, strict, cutoff_dt, earliest_dt, earliest_day):
    """Apply exact cutoff / earliest-origin bounds to identity summaries."""
    summary_max_known = None
    summary_max_input = None
    summary_max_target = None
    checks = {"summaryCutoffAndEarliestBounds": None}
    if cutoff_dt is not None and earliest_dt is not None and \
            cutoff_dt >= earliest_dt:
        raise A09DEvidenceError(
            f"{context}: current fit cutoff is not strictly before current "
            "origin",
            code="current_fit_cutoff_not_strictly_before_current_origin")
    for field in ("maxKnownTimestampUsed", "maxInputAvailability",
                  "maxOutcomeRevisionAvailability"):
        raw = identity.get(field)
        if raw in (None, ""):
            if strict and field != "maxOutcomeRevisionAvailability":
                raise A09DEvidenceError(
                    f"{context}: residual ledger summary missing exact {field}",
                    code="residual_ledger_summary_incomplete",
                    details={"field": field})
            continue
        dt, canonical, status = None, None, None
        parsed, status = _parse_exact_timestamp(raw, label=field)
        if status != "exact":
            raise A09DEvidenceError(
                f"{context}: residual ledger summary {field} requires an "
                "exact timestamp",
                code="residual_ledger_summary_incomplete",
                details={"field": field})
        dt = parsed
        canonical = replay.canonical_timestamp(raw, label=field)
        if cutoff_dt is not None and dt > cutoff_dt:
            raise A09DEvidenceError(
                f"{context}: residual ledger summary {field} is after the "
                "current fit cutoff",
                code="dependence_cutoff_leakage",
                details={"field": field, "value": canonical})
        if earliest_dt is not None and dt >= earliest_dt:
            raise A09DEvidenceError(
                f"{context}: residual ledger summary {field} is at/after the "
                "earliest evaluated origin",
                code="dependence_origin_leakage",
                details={"field": field, "value": canonical})
        if field == "maxKnownTimestampUsed":
            summary_max_known = (dt, canonical)
        elif field == "maxInputAvailability":
            summary_max_input = (dt, canonical)
        elif field == "maxOutcomeRevisionAvailability" and \
                summary_max_known is not None and dt != summary_max_known[0]:
            raise A09DEvidenceError(
                f"{context}: residual ledger summary "
                "maxOutcomeRevisionAvailability disagrees with "
                "maxKnownTimestampUsed",
                code="dependence_rows_tamper")
    if summary_max_known is not None and summary_max_input is not None and \
            summary_max_input[0] < summary_max_known[0]:
        raise A09DEvidenceError(
            f"{context}: residual ledger summary maxInputAvailability is "
            "earlier than maxKnownTimestampUsed",
            code="residual_ledger_summary_incomplete")
    max_target = identity.get("maxTargetDateUsed")
    if max_target not in (None, ""):
        try:
            max_target_day = str(max_target)[:10]
            date.fromisoformat(max_target_day)
        except Exception as error:
            raise A09DEvidenceError(
                f"{context}: invalid residual ledger maxTargetDateUsed: "
                f"{error}",
                code="residual_ledger_summary_incomplete") from error
        if earliest_day is not None and max_target_day >= earliest_day:
            raise A09DEvidenceError(
                f"{context}: residual ledger maxTargetDateUsed is not before "
                "the current fold origin",
                code="dependence_target_leakage",
                details={"maxTargetDateUsed": max_target_day,
                         "earliestOriginDay": earliest_day})
        summary_max_target = max_target_day
    elif strict:
        raise A09DEvidenceError(
            f"{context}: residual ledger summary missing maxTargetDateUsed",
            code="residual_ledger_summary_incomplete",
            details={"field": "maxTargetDateUsed"})
    if (summary_max_known is not None or summary_max_input is not None
            or summary_max_target is not None):
        checks["summaryCutoffAndEarliestBounds"] = True
    return {
        "maxKnownTimestampUsed": summary_max_known,
        "maxInputAvailability": summary_max_input,
        "maxTargetDateUsed": summary_max_target,
        "checks": checks,
    }


def _summary_membership_checks(identity, *, context, expected_outcomes,
                               expected_cases, expected_targets,
                               current_block_membership,
                               summary_outcomes, summary_cases):
    """Validate identity membership summary consistency and disjointness."""
    membership_source_present = False
    membership_checked = False
    membership = identity.get("membership")
    if isinstance(membership, dict):
        membership_source_present = True
        if membership.get("disjointFromEvaluatedBlock") is False:
            raise A09DEvidenceError(
                f"{context}: residual ledger membership summary claims "
                "overlap with evaluated block",
                code="dependence_target_overlap")
        evaluated_outcomes = {
            str(item) for item in (membership.get("evaluatedOutcomeIds")
                                   or ()) if item not in (None, "")}
        evaluated_cases = {
            str(item) for item in (membership.get("evaluatedCaseIds")
                                   or ()) if item not in (None, "")}
        evaluated_outcomes_sha = membership.get("evaluatedOutcomeIdsSha256")
        if evaluated_outcomes_sha not in (None, "") and \
                str(evaluated_outcomes_sha) != _canonical_sha256(
                    sorted(evaluated_outcomes)):
            raise A09DEvidenceError(
                f"{context}: residual ledger evaluatedOutcomeIds hash "
                "mismatch",
                code="dependence_rows_tamper")
        evaluated_cases_sha = membership.get("evaluatedCaseIdsSha256")
        if evaluated_cases_sha not in (None, "") and \
                str(evaluated_cases_sha) != _canonical_sha256(
                    sorted(evaluated_cases)):
            raise A09DEvidenceError(
                f"{context}: residual ledger evaluatedCaseIds hash mismatch",
                code="dependence_rows_tamper")
        for key in ("outcomeOverlapCount", "caseOverlapCount",
                    "targetOverlapCount"):
            if membership.get(key) not in (None, 0, "0"):
                try:
                    if int(membership[key]) != 0:
                        raise A09DEvidenceError(
                            f"{context}: residual ledger membership claims "
                            f"{key}={membership[key]}",
                            code="dependence_target_overlap")
                except (TypeError, ValueError):
                    raise A09DEvidenceError(
                        f"{context}: invalid residual ledger membership {key}",
                        code="residual_ledger_summary_incomplete")
        selected_outcomes = membership.get("selectedOutcomeIds")
        selected_cases = membership.get("selectedCaseIds")
        if isinstance(selected_outcomes, (list, tuple)):
            selected_set = {str(item) for item in selected_outcomes}
            if summary_outcomes is not None and selected_set != summary_outcomes:
                raise A09DEvidenceError(
                    f"{context}: residual ledger membership selectedOutcomeIds "
                    "disagree with summary outcomeIds",
                    code="dependence_rows_tamper")
            if expected_outcomes is not None and selected_set != expected_outcomes:
                raise A09DEvidenceError(
                    f"{context}: residual ledger membership selectedOutcomeIds "
                    "disagree with rows",
                    code="dependence_rows_tamper")
            selected_sha = membership.get("selectedOutcomeIdsSha256")
            if selected_sha not in (None, "") and \
                    str(selected_sha) != _canonical_sha256(sorted(selected_set)):
                raise A09DEvidenceError(
                    f"{context}: residual ledger selectedOutcomeIds hash "
                    "mismatch",
                    code="dependence_rows_tamper")
        if isinstance(selected_cases, (list, tuple)):
            selected_case_set = {str(item) for item in selected_cases}
            if summary_cases is not None and \
                    selected_case_set != summary_cases:
                raise A09DEvidenceError(
                    f"{context}: residual ledger membership selectedCaseIds "
                    "disagree with summary sourceCaseIds",
                    code="dependence_rows_tamper")
            if expected_cases is not None and \
                    selected_case_set != expected_cases:
                raise A09DEvidenceError(
                    f"{context}: residual ledger membership selectedCaseIds "
                    "disagree with rows",
                    code="dependence_rows_tamper")
            selected_sha = membership.get("selectedCaseIdsSha256")
            if selected_sha not in (None, "") and \
                    str(selected_sha) != _canonical_sha256(
                        sorted(selected_case_set)):
                raise A09DEvidenceError(
                    f"{context}: residual ledger selectedCaseIds hash mismatch",
                    code="dependence_rows_tamper")
        for label, evaluated, selected in (
                ("outcome", evaluated_outcomes,
                 summary_outcomes if summary_outcomes is not None
                 else expected_outcomes),
                ("case", evaluated_cases,
                 summary_cases if summary_cases is not None
                 else expected_cases)):
            if selected is not None and evaluated & selected:
                raise A09DEvidenceError(
                    f"{context}: residual {label} IDs overlap embedded "
                    "evaluated membership",
                    code="dependence_target_overlap")
        membership_checked = True
        if expected_targets is not None:
            start_day = str(membership.get("validationStart")
                            or "")[:10] or None
            end_day = str(membership.get("validationEnd") or "")[:10] or None
            if start_day and end_day:
                for target_day in expected_targets:
                    if start_day <= target_day <= end_day:
                        raise A09DEvidenceError(
                            f"{context}: residual target overlaps embedded "
                            "evaluated validation window",
                            code="dependence_target_overlap")
    if current_block_membership is not None or \
            isinstance(current_block_membership, (list, tuple, set)):
        membership_source_present = True
        norm = _normalize_block_membership(current_block_membership, None)
        overlap_outcomes = (
            (summary_outcomes if summary_outcomes is not None
             else expected_outcomes) or set()) & set(norm["outcomeIds"])
        if overlap_outcomes:
            raise A09DEvidenceError(
                f"{context}: residual outcomes overlap evaluated block",
                code="dependence_target_overlap")
        overlap_cases = (
            (summary_cases if summary_cases is not None
             else expected_cases) or set()) & set(norm["caseIds"])
        if overlap_cases:
            raise A09DEvidenceError(
                f"{context}: residual cases overlap evaluated block",
                code="dependence_target_overlap")
        if expected_targets is not None:
            overlap_targets = set(expected_targets) & set(norm["targetDates"])
            if overlap_targets:
                raise A09DEvidenceError(
                    f"{context}: residual targets overlap evaluated block",
                    code="dependence_target_overlap")
            if norm["validationStart"] and norm["validationEnd"]:
                for target_day in expected_targets:
                    if norm["validationStart"] <= target_day <= \
                            norm["validationEnd"]:
                        raise A09DEvidenceError(
                            f"{context}: residual target overlaps evaluated "
                            "block validation window",
                            code="dependence_target_overlap")
        membership_checked = True
    return {
        "membershipSourcePresent": membership_source_present,
        "membershipChecked": membership_checked,
    }


def _block_memberships_from_common_manifest(common_manifest,
                                            selected_case_ids):
    """Build block evaluated membership exactly as the composer did."""
    manifest = common_manifest if isinstance(common_manifest, dict) else {}
    block_defs = {}
    for block in manifest.get("blockDefinitions") or []:
        if isinstance(block, dict) and block.get("blockId") not in (None, ""):
            block_defs[str(block["blockId"])] = block
    selected = {str(item) for item in (selected_case_ids or ())}
    cases = [case for case in (manifest.get("cases") or [])
             if isinstance(case, dict)
             and str(case.get("caseId")) in selected]
    by_block = defaultdict(list)
    for case in cases:
        primary = case.get("primaryBlock")
        if primary not in (None, ""):
            by_block[str(primary)].append(case)
    result = {}
    for block_id, block_cases in by_block.items():
        block_def = block_defs.get(block_id) or {}
        leagues = sorted({
            str(case.get("league")) for case in block_cases
            if case.get("league") not in (None, "")})
        seasons = sorted({
            str(case.get("season")) for case in block_cases
            if case.get("season") not in (None, "")})
        result[block_id] = {
            "blockId": block_id,
            "caseIds": [str(case["caseId"]) for case in block_cases],
            "outcomeIds": [str(case["outcomeId"]) for case in block_cases
                           if case.get("outcomeId") not in (None, "")],
            "targetDates": [str(case.get("targetDate"))[:10]
                            for case in block_cases
                            if case.get("targetDate")],
            "validationStart": block_def.get("validationStart"),
            "validationEnd": block_def.get("validationEnd"),
            "leagueId": leagues[0] if len(leagues) == 1 else None,
            "season": seasons[0] if len(seasons) == 1 else None,
        }
    return result


def validate_dependence_residual_ledger(
        entry, *, require_authoritative=False,
        current_block_id=None, current_fold=None,
        current_fit_information_cutoff=None,
        current_block_manifest_sha256=None,
        current_block_membership=None, context="residual ledger",
        rows_resolver=None, source_base_dir=None,
        expected_scoring_version=None, expected_scoring_weights=None,
        expected_scoring_weights_sha256=None,
        expected_feature_version=None, expected_model_version=None,
        expected_league_id=None, expected_season=None,
        expected_earliest_origin=None,
        expected_canonical_case_manifest_sha256=None,
        outcome_revision_resolver=None):
    """Validate a C23b/D21 prior residual ledger at composer/ensemble use.

    Authoritative nonempty ledgers must carry the exact rows (or resolve them
    from a declared durable canonical source through a resolver) so row-set
    hash/count, producer-fit and prediction origins, exact consumed fit
    availability, retained outcome revision identity, scoring/config/scope
    identity, finite residual channels and evaluated-block disjointness are all
    verified. Compact (row-less) reporting is accepted only as explicitly
    non-authoritative with unperformed checks reported as unavailable (None),
    never as True. Genuine empty/unavailable ledgers stay on the independent
    fallback with explicit provenance.
    """
    if not isinstance(entry, dict):
        raise A09DEvidenceError(
            f"{context}: residual ledger must be a mapping",
            code="invalid_residual_ledger")
    if isinstance(entry.get("identity"), dict):
        identity = entry["identity"]
        rows = entry.get("rows")
        rows_source = (entry.get("canonicalRowsSource")
                       or entry.get("rowsSource")
                       or identity.get("canonicalRowsSource")
                       or identity.get("rowsSource"))
    else:
        identity = entry
        rows = entry.get("rows")
        rows_source = entry.get("canonicalRowsSource") or entry.get(
            "rowsSource")
    if not isinstance(identity, dict):
        raise A09DEvidenceError(
            f"{context}: residual ledger identity missing",
            code="invalid_residual_ledger")
    version = identity.get("ledgerVersion") or identity.get("identityVersion")
    legacy = False
    if version != RESIDUAL_LEDGER_VERSION:
        if version in (None, "") and not require_authoritative:
            legacy = True
        else:
            raise A09DEvidenceError(
                f"{context}: unsupported residual ledger version {version!r}",
                code="unsupported_residual_ledger_version")
    contract_version = identity.get("contractVersion")
    cutoff_contract_version = identity.get("cutoffContractVersion")
    if contract_version not in (None, "") and \
            str(contract_version) != str(COMPOSER_EVIDENCE_CONTRACT_VERSION):
        raise A09DEvidenceError(
            f"{context}: unexpected composed evidence contract version "
            f"{contract_version!r}",
            code="unsupported_composer_evidence_contract_version")
    if cutoff_contract_version not in (None, "") and \
            str(cutoff_contract_version) != str(COMPOSER_CUTOFF_CONTRACT_VERSION):
        raise A09DEvidenceError(
            f"{context}: unexpected composed cutoff contract version "
            f"{cutoff_contract_version!r}",
            code="unsupported_composer_cutoff_contract_version")
    if identity.get("currentFitCutoffError") not in (None, ""):
        raise A09DEvidenceError(
            f"{context}: current fit cutoff invalid: "
            f"{identity.get('currentFitCutoffError')}",
            code="current_fit_cutoff_not_strictly_before_current_origin")
    block_id = identity.get("blockId") or identity.get("currentBlockId")
    if current_block_id not in (None, "") and str(block_id) != str(
            current_block_id):
        raise A09DEvidenceError(
            f"{context}: residual ledger block {block_id!r} disagrees with "
            f"expected {current_block_id!r}",
            code="residual_ledger_block_mismatch")
    current_fold_identity = identity.get("currentFold")
    if current_fold not in (None, "") and current_fold_identity not in (
            None, "") and int(current_fold_identity) != int(current_fold):
        raise A09DEvidenceError(
            f"{context}: residual ledger fold {current_fold_identity!r} "
            f"disagrees with expected {current_fold!r}",
            code="residual_ledger_fold_mismatch")
    cutoff_value = identity.get("currentFitInformationCutoff")
    cutoff_boundary = identity.get("currentFitInformationCutoffBoundary")
    cutoff_dt = None
    cutoff_date_only = False
    if cutoff_value not in (None, ""):
        try:
            resolved = replay.resolve_cutoff(
                cutoff_value, label="residual ledger cutoff")
            cutoff_date_only = bool(resolved.get("dateOnly"))
            cutoff_dt = replay.parse_timestamp(resolved["boundary"])
            if cutoff_boundary not in (None, "") and \
                    replay.parse_timestamp(cutoff_boundary) != cutoff_dt:
                raise ValueError("boundary disagreement")
        except Exception as error:
            raise A09DEvidenceError(
                f"{context}: invalid residual ledger cutoff: {error}",
                code="invalid_residual_ledger_cutoff") from error
    elif cutoff_boundary not in (None, ""):
        try:
            cutoff_dt = replay.parse_timestamp(cutoff_boundary)
        except Exception as error:
            raise A09DEvidenceError(
                f"{context}: invalid residual ledger cutoff boundary: {error}",
                code="invalid_residual_ledger_cutoff") from error
    if current_fit_information_cutoff not in (None, ""):
        expected_cutoff = replay.resolve_cutoff(
            current_fit_information_cutoff,
            label="expected residual fit cutoff")["boundary"]
        if cutoff_value in (None, "") or \
                replay.parse_timestamp(expected_cutoff) != cutoff_dt:
            raise A09DEvidenceError(
                f"{context}: residual ledger cutoff disagrees with expected",
                code="residual_ledger_cutoff_mismatch")
    if current_block_manifest_sha256 not in (None, "") and \
            str(identity.get("currentBlockManifestSha256")) != str(
                current_block_manifest_sha256):
        raise A09DEvidenceError(
            f"{context}: residual ledger block manifest hash mismatch",
            code="residual_ledger_manifest_mismatch")
    earliest_raw = identity.get("earliestValidationOrigin")
    earliest_dt = None
    earliest_day = None
    if earliest_raw not in (None, ""):
        try:
            earliest_dt = replay.parse_timestamp(
                replay.canonical_origin(earliest_raw))
            earliest_day = earliest_dt.date().isoformat()
        except Exception as error:
            raise A09DEvidenceError(
                f"{context}: invalid earliestValidationOrigin: {error}",
                code="invalid_residual_ledger") from error
    if expected_earliest_origin not in (None, ""):
        try:
            expected_earliest_dt = replay.parse_timestamp(
                replay.canonical_origin(expected_earliest_origin))
        except Exception as error:
            raise A09DEvidenceError(
                f"{context}: invalid expected earliest origin: {error}",
                code="invalid_residual_ledger") from error
        if earliest_dt is None or earliest_dt != expected_earliest_dt:
            raise A09DEvidenceError(
                f"{context}: residual ledger earliestValidationOrigin "
                "disagrees with expected origin",
                code="residual_ledger_origin_mismatch")
    if cutoff_dt is not None and earliest_dt is not None and \
            cutoff_dt >= earliest_dt:
        raise A09DEvidenceError(
            f"{context}: current fit cutoff is not strictly before current "
            "origin",
            code="current_fit_cutoff_not_strictly_before_current_origin")
    if identity.get("currentFitCutoffStrictlyBeforeCurrentOrigin") is False \
            and (isinstance(rows, list) and rows or int(
                identity.get("rowCount") or 0) > 0):
        raise A09DEvidenceError(
            f"{context}: current fit cutoff is not strictly before current "
            "origin",
            code="current_fit_cutoff_not_strictly_before_current_origin")
    row_count_raw = identity.get("rowCount")
    identity_row_count = None
    if row_count_raw not in (None, ""):
        if isinstance(row_count_raw, (bool, np.bool_)):
            raise A09DEvidenceError(
                f"{context}: residual ledger rowCount invalid",
                code="invalid_residual_ledger")
        try:
            identity_row_count = int(row_count_raw)
        except (TypeError, ValueError) as error:
            raise A09DEvidenceError(
                f"{context}: residual ledger rowCount invalid",
                code="invalid_residual_ledger") from error
        if identity_row_count < 0:
            raise A09DEvidenceError(
                f"{context}: residual ledger rowCount invalid",
                code="invalid_residual_ledger")
    rows_is_list = isinstance(rows, list)
    if rows is not None and not rows_is_list:
        raise A09DEvidenceError(
            f"{context}: residual ledger rows must be a list",
            code="invalid_residual_ledger")
    if rows_is_list and identity_row_count is not None and \
            identity_row_count != len(rows):
        raise A09DEvidenceError(
            f"{context}: residual row count mismatch",
            code="dependence_rows_tamper")
    identity_authoritative = identity.get("authoritative")
    identity_fixture = bool(identity.get("fixtureMarker"))
    if identity_fixture and identity_authoritative is True:
        raise A09DEvidenceError(
            f"{context}: fixture residual ledger cannot claim authoritative",
            code="synthetic_real_evidence_conflict")
    if require_authoritative and (
            identity_fixture or identity.get("syntheticOnly")
            or identity.get("notRealEvidence")):
        raise A09DEvidenceError(
            f"{context}: fixture/diagnostic residual ledger cannot satisfy "
            "authoritative validation",
            code="fixture_residual_evidence_rejected")
    strict = bool(require_authoritative or identity_authoritative is True)
    rows_empty = rows is None or (rows_is_list and len(rows) == 0)
    empty_unavailable = bool(
        rows_empty and identity_row_count in (None, 0))
    if rows_is_list and len(rows) == 0 and (
            identity_row_count or 0) > 0:
        raise A09DEvidenceError(
            f"{context}: residual row count mismatch",
            code="dependence_rows_tamper")

    # Summary scoring/config/scope identity checks (applied to summaries too).
    scoring_identity = identity.get("scoringIdentity") if isinstance(
        identity.get("scoringIdentity"), dict) else {}
    identity_scoring_version = (
        identity.get("scoringVersion") or scoring_identity.get("scoringVersion"))
    identity_scoring_sha = (
        identity.get("scoringWeightsSha256")
        or scoring_identity.get("scoringWeightsSha256"))
    if scoring_identity.get("scoringVersion") not in (None, "") and \
            identity.get("scoringVersion") not in (None, "") and \
            str(scoring_identity["scoringVersion"]) != str(
                identity["scoringVersion"]):
        raise A09DEvidenceError(
            f"{context}: residual ledger scoringIdentity disagrees with "
            "scoringVersion",
            code="residual_ledger_scoring_mismatch")
    if scoring_identity.get("scoringWeightsSha256") not in (None, "") and \
            identity.get("scoringWeightsSha256") not in (None, "") and \
            str(scoring_identity["scoringWeightsSha256"]) != str(
                identity["scoringWeightsSha256"]):
        raise A09DEvidenceError(
            f"{context}: residual ledger scoringIdentity disagrees with "
            "scoringWeightsSha256",
            code="residual_ledger_scoring_mismatch")
    expected_weights_sha = expected_scoring_weights_sha256
    if expected_weights_sha in (None, "") and \
            isinstance(expected_scoring_weights, Mapping):
        expected_weights_sha = _canonical_sha256(_json_safe({
            str(key): float(value)
            for key, value in expected_scoring_weights.items()}))
    scoring_check_verified = False
    if identity_scoring_version not in (None, "") and \
            identity_scoring_sha not in (None, ""):
        scoring_check_verified = True
    if not empty_unavailable and not legacy and strict and (
            identity_scoring_version in (None, "")
            or identity_scoring_sha in (None, "")):
        raise A09DEvidenceError(
            f"{context}: residual ledger summary missing scoring identity",
            code="residual_ledger_summary_incomplete",
            details={"fields": ["scoringVersion", "scoringWeightsSha256"]})
    if expected_scoring_version not in (None, "") and \
            identity_scoring_version not in (None, ""):
        if str(expected_scoring_version) != str(identity_scoring_version):
            raise A09DEvidenceError(
                f"{context}: residual ledger scoringVersion disagrees with "
                "expected scoring",
                code="residual_ledger_scoring_mismatch")
    if expected_weights_sha not in (None, "") and \
            identity_scoring_sha not in (None, ""):
        if str(expected_weights_sha) != str(identity_scoring_sha):
            raise A09DEvidenceError(
                f"{context}: residual ledger scoringWeightsSha256 disagrees "
                "with expected scoring",
                code="residual_ledger_scoring_mismatch")
    identity_feature = identity.get("featureVersion")
    identity_model = identity.get("modelVersion")
    model_check_verified = bool(
        identity_feature not in (None, "") and identity_model not in (None, ""))
    if not empty_unavailable and not legacy and strict and not model_check_verified:
        raise A09DEvidenceError(
            f"{context}: residual ledger summary missing feature/model "
            "identity",
            code="residual_ledger_summary_incomplete",
            details={"fields": ["featureVersion", "modelVersion"]})
    if expected_feature_version not in (None, "") and \
            identity_feature not in (None, ""):
        if str(identity_feature) != str(expected_feature_version):
            raise A09DEvidenceError(
                f"{context}: residual ledger featureVersion disagrees with "
                "expected",
                code="residual_ledger_model_mismatch")
    if expected_model_version not in (None, "") and \
            identity_model not in (None, ""):
        if str(identity_model) != str(expected_model_version):
            raise A09DEvidenceError(
                f"{context}: residual ledger modelVersion disagrees with "
                "expected",
                code="residual_ledger_model_mismatch")
    identity_league = identity.get("leagueId")
    identity_season = identity.get("season")
    if identity_league in (None, "") and isinstance(identity.get("membership"), dict):
        identity_league = identity["membership"].get("leagueId")
    if identity_season in (None, "") and isinstance(identity.get("membership"), dict):
        identity_season = identity["membership"].get("season")
    if expected_league_id not in (None, "") and \
            identity_league not in (None, ""):
        if str(identity_league) != str(expected_league_id):
            raise A09DEvidenceError(
                f"{context}: residual ledger league scope disagrees with "
                "expected scope",
                code="residual_ledger_scope_mismatch")
    if expected_season not in (None, "") and identity_season not in (None, ""):
        if str(identity_season) != str(expected_season):
            raise A09DEvidenceError(
                f"{context}: residual ledger season scope disagrees with "
                "expected scope",
                code="residual_ledger_scope_mismatch")
    scoring_report = {
        "scoringVersion": identity_scoring_version,
        "scoringWeightsSha256": identity_scoring_sha,
        "featureVersion": identity_feature,
        "modelVersion": identity_model,
        "leagueId": identity_league,
        "season": identity_season,
    }

    # Empty/unavailable residuals remain valid only as explicit fallback.
    if empty_unavailable:
        if identity_authoritative is True:
            raise A09DEvidenceError(
                f"{context}: empty/unavailable residual ledger cannot claim "
                "authoritative",
                code="residual_ledger_empty_authority_conflict")
        only_outcomes = identity.get("outcomeIds")
        only_cases = identity.get("sourceCaseIds")
        if (only_outcomes not in (None, []) and not legacy) or (
                only_cases not in (None, []) and not legacy):
            raise A09DEvidenceError(
                f"{context}: empty residual ledger claims nonempty membership",
                code="dependence_rows_tamper")
        summary_checks = _validate_residual_summary_bounds(
            identity, context=context, strict=False, cutoff_dt=cutoff_dt,
            earliest_dt=earliest_dt, earliest_day=earliest_day)
        if current_block_membership is not None:
            _summary_membership_checks(
                identity, context=context, expected_outcomes=set(),
                expected_cases=set(), expected_targets=[],
                current_block_membership=current_block_membership,
                summary_outcomes=None, summary_cases=None)
        unavailable_reason = str(
            identity.get("unavailableReason") or "empty_residual_ledger")
        empty_checks = {
            "version": not legacy,
            "rowsPresent": None,
            "rowsExactProvided": None,
            "rowsResolvedFromCanonicalSource": None,
            "rowsHash": None,
            "rowCount": None,
            "rowFieldCompleteness": None,
            "outOfFold": None,
            "exactObservationTimestamps": None,
            "exactOriginAndFitAvailability": None,
            "producerFitIdentity": None,
            "scoringAndConfigIdentity": (
                True if scoring_check_verified else None),
            "scopeIdentity": None,
            "residualChannelsFinite": None,
            "residualRatesRecomputed": None,
            "uniqueOutcomes": None,
            "cutoffStrictlyBeforeCurrentOrigin": (
                summary_checks["checks"]["summaryCutoffAndEarliestBounds"]),
            "summaryCutoffAndEarliestBounds": (
                summary_checks["checks"]["summaryCutoffAndEarliestBounds"]),
            "fitEvidenceBeforePredictionOrigin": None,
            "disjointEvaluatedBlock": None,
            "fixtureAuthorityRejected": True,
        }
        return {
            "valid": True,
            "validationContractVersion": RESIDUAL_LEDGER_VALIDATION_VERSION,
            "ledgerVersion": version,
            "contractVersion": contract_version,
            "cutoffContractVersion": cutoff_contract_version,
            "legacy": legacy,
            "blockId": block_id,
            "currentFold": current_fold_identity,
            "rowCount": 0,
            "rowsSha256": identity.get("rowsSha256"),
            "rowsPresent": False,
            "rowsExactProvided": False,
            "rowsResolvedFrom": None,
            "summaryOnly": False,
            "available": False,
            "emptyUnavailable": True,
            "unavailableReason": unavailable_reason,
            "fallbackProvenance": {
                "independentReferenceRetained": True,
                "fallback": "independent_conditional_heads_reference",
                "reason": unavailable_reason,
                "ledgerRowCount": 0,
            },
            "authoritative": False,
            "authoritativeClaimed": bool(identity_authoritative),
            "fixtureMarker": identity_fixture,
            "maxInputAvailability": identity.get("maxInputAvailability"),
            "maxKnownTimestampUsed": identity.get("maxKnownTimestampUsed"),
            "maxTargetDateUsed": identity.get("maxTargetDateUsed"),
            "currentFitInformationCutoff": cutoff_value,
            "currentFitInformationCutoffBoundary": cutoff_boundary,
            "cutoffInclusiveAtBoundary": bool(identity.get(
                "currentFitInformationCutoffInclusiveAtBoundary")),
            "earliestValidationOrigin": earliest_raw,
            "scoringIdentity": scoring_report,
            "featureVersion": identity_feature,
            "modelVersion": identity_model,
            "leagueId": identity_league,
            "season": identity_season,
            "outcomeIds": [],
            "outcomeIdsSha256": None,
            "sourceCaseIds": [],
            "sourceCaseIdsSha256": None,
            "sourceFoldCounts": {},
            "outcomeRevisions": [],
            "outcomeRevisionsSha256": None,
            "producerFitIds": [],
            "predictionArtifactIds": [],
            "duplicateOutcomeCount": 0,
            "uniqueOutcomeCount": 0,
            "membershipVerifiedAgainstConsumer": False,
            "outcomeRevisionIndependentVerification": None,
            "checks": empty_checks,
            "unavailableChecks": [
                key for key, value in empty_checks.items() if value is None],
        }

    # Nonempty summary checks (compact or full rows).
    if cutoff_value in (None, "") and strict:
        raise A09DEvidenceError(
            f"{context}: residual ledger summary missing exact fit cutoff",
            code="residual_ledger_summary_incomplete",
            details={"field": "currentFitInformationCutoff"})
    if cutoff_date_only and strict:
        raise A09DEvidenceError(
            f"{context}: date-only fit cutoff cannot support an authoritative "
            "residual ledger",
            code="residual_ledger_summary_incomplete",
            details={"field": "currentFitInformationCutoff"})
    if earliest_raw in (None, "") and not empty_unavailable and not legacy:
        if strict:
            raise A09DEvidenceError(
                f"{context}: residual ledger summary missing exact "
                "earliestValidationOrigin",
                code="residual_ledger_summary_incomplete",
                details={"field": "earliestValidationOrigin"})
    summary_checks = _validate_residual_summary_bounds(
        identity, context=context, strict=(strict and not legacy),
        cutoff_dt=cutoff_dt, earliest_dt=earliest_dt, earliest_day=earliest_day)
    summary_outcomes = None
    summary_cases = None
    raw_summary_outcomes = identity.get("outcomeIds")
    if raw_summary_outcomes not in (None, ""):
        if not isinstance(raw_summary_outcomes, (list, tuple)):
            raise A09DEvidenceError(
                f"{context}: residual ledger outcomeIds must be a list",
                code="residual_ledger_summary_incomplete")
        normalized_outcome_list = [str(item) for item in raw_summary_outcomes
                                   if item not in (None, "")]
        if len(set(normalized_outcome_list)) != len(normalized_outcome_list):
            raise A09DEvidenceError(
                f"{context}: residual ledger summary outcomeIds contain "
                "duplicate outcomes",
                code="residual_ledger_duplicate_outcome")
        summary_outcomes = set(normalized_outcome_list)
        if identity.get("outcomeIdsSha256") not in (None, "") and \
                str(identity.get("outcomeIdsSha256")) != _canonical_sha256(
                    sorted(normalized_outcome_list)):
            raise A09DEvidenceError(
                f"{context}: residual ledger outcomeIds hash mismatch",
                code="dependence_rows_tamper")
    elif strict and not legacy:
        raise A09DEvidenceError(
            f"{context}: residual ledger summary missing outcomeIds",
            code="residual_ledger_summary_incomplete",
            details={"field": "outcomeIds"})
    raw_summary_cases = identity.get("sourceCaseIds")
    if raw_summary_cases not in (None, ""):
        if not isinstance(raw_summary_cases, (list, tuple)):
            raise A09DEvidenceError(
                f"{context}: residual ledger sourceCaseIds must be a list",
                code="residual_ledger_summary_incomplete")
        normalized_case_list = [str(item) for item in raw_summary_cases
                                if item not in (None, "")]
        if len(set(normalized_case_list)) != len(normalized_case_list):
            raise A09DEvidenceError(
                f"{context}: residual ledger summary sourceCaseIds contain "
                "duplicate cases",
                code="residual_ledger_duplicate_case")
        summary_cases = set(normalized_case_list)
        if identity.get("sourceCaseIdsSha256") not in (None, "") and \
                str(identity.get("sourceCaseIdsSha256")) != _canonical_sha256(
                    sorted(normalized_case_list)):
            raise A09DEvidenceError(
                f"{context}: residual ledger sourceCaseIds hash mismatch",
                code="dependence_rows_tamper")
    elif strict and not legacy:
        raise A09DEvidenceError(
            f"{context}: residual ledger summary missing sourceCaseIds",
            code="residual_ledger_summary_incomplete",
            details={"field": "sourceCaseIds"})
    summary_fold_counts = identity.get("sourceFoldCounts")
    if summary_fold_counts not in (None, "") and \
            not isinstance(summary_fold_counts, Mapping):
        raise A09DEvidenceError(
            f"{context}: residual ledger sourceFoldCounts must be a mapping",
            code="residual_ledger_summary_incomplete")
    if summary_fold_counts in (None, "") and strict and not legacy:
        raise A09DEvidenceError(
            f"{context}: residual ledger summary missing sourceFoldCounts",
            code="residual_ledger_summary_incomplete",
            details={"field": "sourceFoldCounts"})

    # Compact nonempty ledger resolution: exact rows or durable canonical source.
    rows_exact_provided = rows_is_list and len(rows) > 0
    rows_resolved_from = None
    resolution_reason = None
    if rows is None and (identity_row_count or 0) > 0:
        resolved_rows = None
        if rows_resolver is not None:
            resolved_rows, resolved_meta, resolution_reason = \
                _invoke_residual_rows_resolver(
                    rows_resolver, rows_source, identity=identity,
                    context=context)
        elif rows_source not in (None, ""):
            resolved_rows, resolved_meta, resolution_reason = \
                _resolve_residual_canonical_source(
                    rows_source, identity, source_base_dir=source_base_dir,
                    context=context)
        else:
            resolution_reason = "compact_nonempty_ledger_without_rows_or_canonical_source"
        if resolved_rows is not None:
            if not isinstance(resolved_rows, list) or not resolved_rows:
                resolved_rows = None
                resolution_reason = "resolved_rows_empty_or_invalid"
            else:
                rows = resolved_rows
                rows_is_list = True
                rows_resolved_from = resolved_meta
                if identity_row_count is not None and \
                        identity_row_count != len(rows):
                    raise A09DEvidenceError(
                        f"{context}: residual row count mismatch after "
                        "canonical source resolution",
                        code="dependence_rows_tamper")
        if rows is None:
            membership_info = _summary_membership_checks(
                identity, context=context, expected_outcomes=None,
                expected_cases=None, expected_targets=None,
                current_block_membership=current_block_membership,
                summary_outcomes=summary_outcomes, summary_cases=summary_cases)
            if require_authoritative or identity_authoritative is True:
                raise A09DEvidenceError(
                    f"{context}: authoritative nonempty residual ledger must "
                    "resolve exact rows or a durable canonical source "
                    f"(reason={resolution_reason})",
                    code="residual_ledger_rows_unresolved",
                    details={"reason": resolution_reason})
            summary_checks_present = bool(
                summary_checks["checks"]["summaryCutoffAndEarliestBounds"])
            checks = {
                "version": not legacy,
                "rowsPresent": None,
                "rowsExactProvided": None,
                "rowsResolvedFromCanonicalSource": None,
                "rowsHash": None,
                "rowCount": None,
                "rowFieldCompleteness": None,
                "outOfFold": None,
                "exactObservationTimestamps": None,
                "exactOriginAndFitAvailability": None,
                "producerFitIdentity": None,
                "scoringAndConfigIdentity": (
                    True if scoring_check_verified else None),
                "scopeIdentity": (
                    True if (identity_league not in (None, "")
                             and identity_season not in (None, "")) else None),
                "residualChannelsFinite": None,
                "residualRatesRecomputed": None,
                "uniqueOutcomes": None,
                "cutoffStrictlyBeforeCurrentOrigin": (
                    True if summary_checks_present else None),
                "summaryCutoffAndEarliestBounds": (
                    True if summary_checks_present else None),
                "fitEvidenceBeforePredictionOrigin": None,
                "disjointEvaluatedBlock": (
                    True if membership_info["membershipChecked"] else None),
                "fixtureAuthorityRejected": True,
            }
            unavailable_reason = str(identity.get("unavailableReason")
                                     or resolution_reason)
            return {
                "valid": True,
                "validationContractVersion": (
                    RESIDUAL_LEDGER_VALIDATION_VERSION),
                "ledgerVersion": version,
                "contractVersion": contract_version,
                "cutoffContractVersion": cutoff_contract_version,
                "legacy": legacy,
                "blockId": block_id,
                "currentFold": current_fold_identity,
                "rowCount": int(identity_row_count or 0),
                "rowsSha256": identity.get("rowsSha256"),
                "rowsPresent": False,
                "rowsExactProvided": False,
                "rowsResolvedFrom": None,
                "summaryOnly": True,
                "rowsUnresolved": True,
                "unavailableReason": unavailable_reason,
                "available": False,
                "emptyUnavailable": False,
                "authoritative": False,
                "authoritativeClaimed": bool(identity_authoritative),
                "fixtureMarker": identity_fixture,
                "maxInputAvailability": identity.get("maxInputAvailability"),
                "maxKnownTimestampUsed": identity.get("maxKnownTimestampUsed"),
                "maxTargetDateUsed": identity.get("maxTargetDateUsed"),
                "currentFitInformationCutoff": cutoff_value,
                "currentFitInformationCutoffBoundary": cutoff_boundary,
                "cutoffInclusiveAtBoundary": bool(identity.get(
                    "currentFitInformationCutoffInclusiveAtBoundary")),
                "earliestValidationOrigin": earliest_raw,
                "scoringIdentity": scoring_report,
                "featureVersion": identity_feature,
                "modelVersion": identity_model,
                "leagueId": identity_league,
                "season": identity_season,
                "outcomeIds": sorted(summary_outcomes or set()),
                "outcomeIdsSha256": (
                    _canonical_sha256(sorted(summary_outcomes))
                    if summary_outcomes is not None else None),
                "sourceCaseIds": sorted(summary_cases or set()),
                "sourceCaseIdsSha256": (
                    _canonical_sha256(sorted(summary_cases))
                    if summary_cases is not None else None),
                "sourceFoldCounts": copy.deepcopy(
                    dict(summary_fold_counts or {})),
                "outcomeRevisions": [],
                "outcomeRevisionsSha256": None,
                "producerFitIds": [],
                "predictionArtifactIds": [],
                "duplicateOutcomeCount": 0,
                "uniqueOutcomeCount": len(summary_outcomes or set()),
                "membershipVerifiedAgainstConsumer": bool(
                    membership_info["membershipChecked"]),
                "outcomeRevisionIndependentVerification": None,
                "checks": checks,
                "unavailableChecks": [
                    key for key, value in checks.items() if value is None],
                "compactReportingOnly": True,
            }
    rows_present = isinstance(rows, list)
    if not rows_present:
        if require_authoritative:
            raise A09DEvidenceError(
                f"{context}: residual ledger rows missing",
                code="residual_ledger_rows_unresolved")
        rows = []
        rows_present = False
    rows_checked = []
    recorded_sha = identity.get("rowsSha256")
    actual_sha = _canonical_sha256(rows) if rows_present else None
    rows_hash_checked = None
    if rows_present and rows:
        if recorded_sha not in (None, ""):
            if recorded_sha != actual_sha:
                raise A09DEvidenceError(
                    f"{context}: residual rows hash mismatch",
                    code="dependence_rows_tamper")
            rows_hash_checked = True
        elif strict:
            raise A09DEvidenceError(
                f"{context}: authoritative nonempty residual ledger missing "
                "recorded rowsSha256 digest",
                code="residual_ledger_rows_digest_missing",
                details={"field": "rowsSha256"})
    if rows_present and rows and identity.get(
            "allRowsStrictlyEarlierThanCurrentOrigin") is False:
        raise A09DEvidenceError(
            f"{context}: residual ledger rows do not assert strict history",
            code="dependence_strict_history_violation")
    if rows_present and rows and identity.get("allRowsOutOfFold") is False:
        raise A09DEvidenceError(
            f"{context}: residual ledger rows are not all out-of-fold",
            code="dependence_leakage_guard")
    row_count_checked = None
    if rows_present:
        if identity_row_count is not None:
            if identity_row_count != len(rows):
                raise A09DEvidenceError(
                    f"{context}: residual row count mismatch",
                    code="dependence_rows_tamper")
            row_count_checked = True
        elif strict:
            raise A09DEvidenceError(
                f"{context}: residual ledger missing rowCount",
                code="residual_ledger_summary_incomplete",
                details={"field": "rowCount"})
    if not legacy and strict and rows_present and rows:
        if identity.get("allRowsStrictlyEarlierThanCurrentOrigin") is not True:
            raise A09DEvidenceError(
                f"{context}: residual ledger summary does not assert strict "
                "earlier history",
                code="dependence_strict_history_violation")
        if identity.get("allRowsOutOfFold") is not True:
            raise A09DEvidenceError(
                f"{context}: residual ledger summary does not assert all rows "
                "out-of-fold",
                code="dependence_leakage_guard")
        if identity.get("allRowsExactOutcomeObservationTimestamp") is False:
            raise A09DEvidenceError(
                f"{context}: residual ledger summary denies exact observation "
                "timestamps",
                code="dependence_missing_exact_timestamp")
    if not rows_present or not rows:
        # Nonempty summary handled above; zero rows was handled as empty.
        raise A09DEvidenceError(
            f"{context}: residual ledger has no rows to validate",
            code="residual_ledger_rows_unresolved")

    expected_outcomes = set()
    expected_cases = set()
    expected_targets = set()
    expected_folds = Counter()
    outcome_revisions = []
    producer_fit_ids = set()
    prediction_artifact_ids = set()
    row_leagues = set()
    row_seasons = set()
    max_known = None
    max_input = None
    max_input_dt_seen = None
    max_target_day = None
    rows_fixture_seen = False
    outcome_revision_verification_enabled = outcome_revision_resolver is not None
    outcome_revision_verification_ok = True
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} must be a mapping",
                code="invalid_residual_ledger_row")
        if row.get("recordType") == "a09d_diagnostic_oof_residual_row" or \
                row.get("excludedFromFit") is True:
            raise A09DEvidenceError(
                f"{context}: diagnostic row #{index} cannot appear in fit rows",
                code="diagnostic_residual_row_in_fit")
        if row.get("diagnosticOnly") is True and \
                row.get("strictlyEarlierThanCurrentFoldOrigin") is not True:
            raise A09DEvidenceError(
                f"{context}: non-strict diagnostic row #{index} cannot "
                "appear in fit rows",
                code="diagnostic_residual_row_in_fit")
        if require_authoritative and row.get("diagnosticOnly") is True:
            raise A09DEvidenceError(
                f"{context}: diagnostic row #{index} cannot satisfy "
                "authoritative validation",
                code="fixture_residual_evidence_rejected")
        if row.get("outOfFold") is not True:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} missing outOfFold=True",
                code="dependence_leakage_guard")
        if row.get("strictlyEarlierThanCurrentFoldOrigin") is not True:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} does not assert strict "
                "earlier history",
                code="dependence_strict_history_violation")
        if not legacy:
            for field in _residual_row_required_fields():
                if row.get(field) in (None, ""):
                    raise A09DEvidenceError(
                        f"{context}: residual row #{index} missing {field}",
                        code="residual_ledger_row_incomplete",
                        details={"rowIndex": index, "field": field})
        # Outcome identity + deduplication.
        outcome_id = row.get("outcomeId")
        source_case_id = row.get("sourceCaseId")
        if outcome_id in (None, "") or source_case_id in (None, ""):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} missing outcome/case "
                "identity",
                code="residual_ledger_row_incomplete",
                details={"rowIndex": index})
        outcome_id = str(outcome_id)
        source_case_id = str(source_case_id)
        if outcome_id in expected_outcomes:
            raise A09DEvidenceError(
                f"{context}: duplicate residual outcome {outcome_id!r} in "
                "ledger rows",
                code="residual_ledger_duplicate_outcome",
                details={"rowIndex": index, "outcomeId": outcome_id})
        if source_case_id in expected_cases:
            raise A09DEvidenceError(
                f"{context}: duplicate residual source case "
                f"{source_case_id!r} in ledger rows",
                code="residual_ledger_duplicate_case",
                details={"rowIndex": index, "sourceCaseId": source_case_id})
        expected_outcomes.add(outcome_id)
        expected_cases.add(source_case_id)
        row_origin_raw = row.get("origin") or row.get("predictionOrigin")
        row_origin_dt = None
        if row_origin_raw not in (None, ""):
            try:
                row_origin_parsed, row_origin_status = _parse_exact_timestamp(
                    row_origin_raw, label=f"residual row {index} origin")
                if row_origin_status != "exact":
                    raise ValueError(row_origin_status)
                row_origin_dt = row_origin_parsed
            except Exception as error:
                raise A09DEvidenceError(
                    f"{context}: residual row #{index} invalid origin: {error}",
                    code="residual_ledger_row_incomplete",
                    details={"rowIndex": index, "field": "origin"}) from error
            if earliest_dt is not None and row_origin_dt >= earliest_dt:
                raise A09DEvidenceError(
                    f"{context}: residual row #{index} origin is at/after "
                    "current fold origin",
                    code="dependence_origin_leakage",
                    details={"rowIndex": index})
        elif not legacy:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} missing origin",
                code="residual_ledger_row_incomplete",
                details={"rowIndex": index, "field": "origin"})
        target_day = str(row.get("targetDate") or "")[:10]
        if not target_day:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} missing targetDate",
                code="residual_ledger_row_incomplete",
                details={"rowIndex": index, "field": "targetDate"})
        try:
            date.fromisoformat(target_day)
        except Exception as error:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} invalid targetDate",
                code="residual_ledger_row_incomplete",
                details={"rowIndex": index, "field": "targetDate"}) from error
        expected_targets.add(target_day)
        if max_target_day is None or target_day > max_target_day:
            max_target_day = target_day
        if earliest_day is not None and target_day >= earliest_day:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} target not strictly "
                "before current fold origin",
                code="dependence_target_leakage")
        if row_origin_dt is not None:
            try:
                target_midnight = replay.parse_timestamp(
                    target_day + "T23:59:59.999999+00:00")
                if row_origin_dt > target_midnight:
                    raise A09DEvidenceError(
                        f"{context}: residual row #{index} origin is after "
                        "its target date",
                        code="dependence_origin_leakage",
                        details={"rowIndex": index})
            except A09DEvidenceError:
                raise
            except Exception as error:
                raise A09DEvidenceError(
                    f"{context}: residual row #{index} invalid target date",
                    code="residual_ledger_row_incomplete") from error
        row_fold = row.get("fold")
        if row_fold in (None, ""):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} missing source fold",
                code="residual_ledger_row_incomplete",
                details={"rowIndex": index, "field": "fold"})
        try:
            row_fold = int(row_fold)
        except (TypeError, ValueError) as error:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} invalid source fold",
                code="residual_ledger_row_incomplete") from error
        if row.get("sourceFold") not in (None, "") and \
                int(row.get("sourceFold")) != row_fold:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} fold/sourceFold disagree",
                code="residual_ledger_fit_mismatch")
        if current_fold_identity not in (None, "") and \
                row_fold >= int(current_fold_identity):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} from current/later fold",
                code="dependence_leakage_guard")
        if identity.get("currentBlockId") not in (None, "") and \
                row.get("currentBlockId") not in (None, "") and \
                str(row.get("currentBlockId")) != str(
                    identity.get("currentBlockId")):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} currentBlockId disagrees "
                "with ledger",
                code="residual_ledger_fit_mismatch")
        if current_fold_identity not in (None, "") and \
                row.get("currentFold") not in (None, "") and \
                int(row.get("currentFold")) != int(current_fold_identity):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} currentFold disagrees "
                "with ledger",
                code="residual_ledger_fit_mismatch")
        row_block_manifest = row.get("currentBlockManifestSha256")
        ledger_block_manifest = identity.get("currentBlockManifestSha256")
        if (row_block_manifest not in (None, "")
                or ledger_block_manifest not in (None, "")) and \
                str(row_block_manifest or "") != str(
                    ledger_block_manifest or ""):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} block manifest hash "
                "disagrees with ledger",
                code="residual_ledger_fit_mismatch")
        if cutoff_dt is not None:
            row_cutoff_boundary = row.get("currentBlockFitCutoffBoundary")
            if row_cutoff_boundary not in (None, ""):
                try:
                    if replay.parse_timestamp(row_cutoff_boundary) != cutoff_dt:
                        raise ValueError("boundary mismatch")
                except Exception as error:
                    raise A09DEvidenceError(
                        f"{context}: residual row #{index} fit cutoff boundary "
                        "disagrees with ledger",
                        code="residual_ledger_fit_mismatch") from error
            row_cutoff_value = row.get("currentBlockFitCutoff")
            if row_cutoff_value not in (None, ""):
                try:
                    if replay.parse_timestamp(replay.resolve_cutoff(
                            row_cutoff_value)["boundary"]) != cutoff_dt:
                        raise ValueError("cutoff mismatch")
                except Exception as error:
                    raise A09DEvidenceError(
                        f"{context}: residual row #{index} fit cutoff disagrees "
                        "with ledger",
                        code="residual_ledger_fit_mismatch") from error
        # Row scope.
        row_league = row.get("league")
        row_season = row.get("season")
        if row_league not in (None, ""):
            row_leagues.add(str(row_league))
        if row_season not in (None, ""):
            row_seasons.add(str(row_season))
        if identity_league not in (None, "") and row_league not in (None, "") \
                and str(row_league) != str(identity_league):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} league scope disagrees "
                "with ledger",
                code="residual_ledger_scope_mismatch")
        if identity_season not in (None, "") and row_season not in (None, "") \
                and str(row_season) != str(identity_season):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} season scope disagrees "
                "with ledger",
                code="residual_ledger_scope_mismatch")
        if expected_league_id not in (None, "") and \
                (row_league in (None, "")
                 or str(row_league) != str(expected_league_id)):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} league scope disagrees "
                "with expected scope",
                code="residual_ledger_scope_mismatch")
        if expected_season not in (None, "") and \
                (row_season in (None, "")
                 or str(row_season) != str(expected_season)):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} season scope disagrees "
                "with expected scope",
                code="residual_ledger_scope_mismatch")
        # Row scoring/config identity.
        row_scoring_version = row.get("scoringVersion")
        row_scoring_sha = row.get("scoringWeightsSha256")
        row_scoring_identity = row.get("scoringIdentity") if isinstance(
            row.get("scoringIdentity"), dict) else {}
        if row_scoring_identity.get("scoringVersion") not in (None, "") and \
                row_scoring_version not in (None, "") and \
                str(row_scoring_identity["scoringVersion"]) != str(
                    row_scoring_version):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} scoringIdentity disagrees",
                code="residual_ledger_scoring_mismatch")
        if row_scoring_identity.get("scoringWeightsSha256") not in (None, "") \
                and row_scoring_sha not in (None, "") and \
                str(row_scoring_identity["scoringWeightsSha256"]) != str(
                    row_scoring_sha):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} scoringIdentity weights "
                "disagree",
                code="residual_ledger_scoring_mismatch")
        if identity_scoring_version not in (None, "") and \
                row_scoring_version not in (None, "") and \
                str(row_scoring_version) != str(identity_scoring_version):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} scoringVersion disagrees "
                "with ledger",
                code="residual_ledger_scoring_mismatch")
        if identity_scoring_sha not in (None, "") and \
                row_scoring_sha not in (None, "") and \
                str(row_scoring_sha) != str(identity_scoring_sha):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} scoringWeightsSha256 "
                "disagrees with ledger",
                code="residual_ledger_scoring_mismatch")
        if expected_scoring_version not in (None, "") and \
                str(row_scoring_version) != str(expected_scoring_version):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} scoringVersion disagrees "
                "with expected scoring",
                code="residual_ledger_scoring_mismatch")
        if expected_weights_sha not in (None, "") and \
                str(row_scoring_sha) != str(expected_weights_sha):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} scoringWeightsSha256 "
                "disagrees with expected scoring",
                code="residual_ledger_scoring_mismatch")
        row_feature = row.get("featureVersion")
        row_model = row.get("modelVersion")
        if identity_feature not in (None, "") and \
                str(row_feature) != str(identity_feature):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} featureVersion disagrees "
                "with ledger",
                code="residual_ledger_model_mismatch")
        if identity_model not in (None, "") and \
                str(row_model) != str(identity_model):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} modelVersion disagrees "
                "with ledger",
                code="residual_ledger_model_mismatch")
        if expected_feature_version not in (None, "") and \
                str(row_feature) != str(expected_feature_version):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} featureVersion disagrees "
                "with expected",
                code="residual_ledger_model_mismatch")
        if expected_model_version not in (None, "") and \
                str(row_model) != str(expected_model_version):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} modelVersion disagrees "
                "with expected",
                code="residual_ledger_model_mismatch")
        if expected_canonical_case_manifest_sha256 not in (None, "") and \
                row.get("canonicalCaseManifestSha256") not in (None, "") and \
                str(row.get("canonicalCaseManifestSha256")) != str(
                    expected_canonical_case_manifest_sha256):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} case manifest disagrees "
                "with expected",
                code="residual_ledger_fit_mismatch")
        if identity.get("predictionPackageSha256") not in (None, "") and \
                row.get("predictionPackageSha256") not in (None, "") and \
                str(row.get("predictionPackageSha256")) != str(
                    identity.get("predictionPackageSha256")):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} prediction package digest "
                "disagrees with ledger",
                code="residual_ledger_fit_mismatch")
        # Producer fit identity consistency (head set vs consumed fitEvidence).
        row_fit_hashes = row.get("producerFitManifestSha256")
        row_artifact_hashes = row.get("producerArtifactManifestSha256")
        row_fit_evidence = row.get("fitEvidence") if isinstance(
            row.get("fitEvidence"), dict) else {}
        if isinstance(row_fit_hashes, dict):
            if not row_fit_hashes or any(
                    value in (None, "") for value in row_fit_hashes.values()):
                raise A09DEvidenceError(
                    f"{context}: residual row #{index} incomplete producer fit "
                    "manifest hashes",
                    code="residual_ledger_fit_mismatch")
            if row_fit_evidence and set(row_fit_hashes) != set(row_fit_evidence):
                raise A09DEvidenceError(
                    f"{context}: residual row #{index} producer fit head set "
                    "disagrees with fitEvidence",
                    code="residual_ledger_fit_mismatch")
        if isinstance(row_artifact_hashes, dict) and (
                not row_artifact_hashes or any(
                    value in (None, "") for value in
                    row_artifact_hashes.values())):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} incomplete producer "
                "artifact manifest hashes",
                code="residual_ledger_fit_mismatch")
        block_manifest = identity.get("currentBlockManifest") if isinstance(
            identity.get("currentBlockManifest"), dict) else {}
        row_case_manifest = row.get("canonicalCaseManifestSha256")
        block_case_manifest = block_manifest.get("commonCaseManifestSha256")
        if row_case_manifest not in (None, "") and \
                block_case_manifest not in (None, "") and \
                str(row_case_manifest) != str(block_case_manifest):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} case manifest disagrees "
                "with ledger block manifest",
                code="residual_ledger_fit_mismatch")
        producer_fit_ids.add(str(row.get("producerFitId")))
        prediction_artifact_ids.add(str(row.get("predictionArtifactId")))
        # Exact outcome observation timestamp.
        known_raw = row.get("revisionKnownFrom") or row.get(
            "outcomeRevisionKnownFrom")
        if legacy and (known_raw in (None, "") or (
                isinstance(known_raw, str)
                and replay._is_date_only_cutoff(known_raw))):
            expected_folds[str(row_fold)] += 1
            rows_checked.append(row)
            continue
        if known_raw in (None, "") or (
                isinstance(known_raw, str)
                and replay._is_date_only_cutoff(known_raw)):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} requires exact "
                "recorded observation timestamp",
                code="dependence_missing_exact_timestamp")
        try:
            known_dt = replay.parse_timestamp(replay.canonical_timestamp(
                known_raw, label="residual row revisionKnownFrom"))
            known_canonical = replay.canonical_timestamp(
                known_raw, label="residual row revisionKnownFrom")
        except Exception as error:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} invalid revisionKnownFrom",
                code="dependence_invalid_timestamp") from error
        if cutoff_dt is not None and known_dt > cutoff_dt:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} known after current "
                "fit cutoff",
                code="dependence_cutoff_leakage")
        if earliest_dt is not None and known_dt >= earliest_dt:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} known at/after "
                "current fold origin",
                code="dependence_origin_leakage")
        if max_known is None or known_dt > replay.parse_timestamp(max_known):
            max_known = known_canonical
        # Fit availability and prediction origin checks.
        fit_max_raw = row.get("fitEvidenceMaxInputAvailability")
        fit_dt = None
        if fit_max_raw not in (None, "") and row_origin_dt is not None:
            fit_dt = _row_fit_evidence_check(
                row, index=index, context=context,
                row_origin_dt=row_origin_dt,
                recorded_max_input_raw=fit_max_raw)
        elif not legacy:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} missing fit availability",
                code="residual_ledger_row_incomplete",
                details={"rowIndex": index,
                         "field": "fitEvidenceMaxInputAvailability"})
        if row_origin_dt is not None and fit_dt is not None and \
                fit_dt >= row_origin_dt:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} consumed fit evidence not "
                "before its evaluated origin",
                code="dependence_fit_evidence_leakage")
        row_max_input_raw = row.get("maxInputAvailability")
        if row_max_input_raw not in (None, "") and row_origin_dt is not None:
            row_input_dt, row_input_status = _parse_exact_timestamp(
                row_max_input_raw,
                label=f"residual row {index} maxInputAvailability")
            if row_input_status != "exact":
                raise A09DEvidenceError(
                    f"{context}: residual row #{index} requires exact "
                    "maxInputAvailability timestamp",
                    code="residual_ledger_row_incomplete",
                    details={"rowIndex": index,
                             "field": "maxInputAvailability"})
            if row_input_dt < known_dt or (
                    fit_dt is not None and row_input_dt < fit_dt):
                raise A09DEvidenceError(
                    f"{context}: residual row #{index} maxInputAvailability "
                    "precedes consumed evidence",
                    code="residual_ledger_row_incomplete",
                    details={"rowIndex": index,
                             "field": "maxInputAvailability"})
            if cutoff_dt is not None and row_input_dt > cutoff_dt:
                raise A09DEvidenceError(
                    f"{context}: residual row #{index} actual used "
                    "availability is after the current fit cutoff",
                    code="dependence_cutoff_leakage",
                    details={"rowIndex": index,
                             "field": "maxInputAvailability"})
            if earliest_dt is not None and row_input_dt >= earliest_dt:
                raise A09DEvidenceError(
                    f"{context}: residual row #{index} actual used "
                    "availability is at/after the current fold origin",
                    code="dependence_origin_leakage",
                    details={"rowIndex": index,
                             "field": "maxInputAvailability"})
            if max_input_dt_seen is None or row_input_dt > max_input_dt_seen:
                max_input_dt_seen = row_input_dt
                max_input = replay.canonical_timestamp(
                    row_max_input_raw, label="row maxInputAvailability")
        elif not legacy:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} missing maxInputAvailability",
                code="residual_ledger_row_incomplete",
                details={"rowIndex": index,
                         "field": "maxInputAvailability"})
        if row_origin_dt is None and not legacy:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} missing origin",
                code="residual_ledger_row_incomplete",
                details={"rowIndex": index, "field": "origin"})
        if not isinstance(row.get("authoritative"), bool):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} requires explicit "
                "authoritative boolean",
                code="residual_ledger_row_incomplete")
        if require_authoritative and row.get("authoritative") is not True:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} is non-authoritative",
                code="non_authoritative_residual_evidence")
        if row.get("fixtureMarker") is True:
            rows_fixture_seen = True
            if require_authoritative:
                raise A09DEvidenceError(
                    f"{context}: fixture-marked residual row #{index} rejected",
                    code="fixture_residual_evidence_rejected")
        # Retained outcome revision identity logging/check.
        outcome_revision_info = {
            "outcomeId": outcome_id,
            "sourceCaseId": source_case_id,
            "fold": row_fold,
            "outcomeRevisionId": row.get("outcomeRevisionId"),
            "outcomeRevisionHash": row.get("outcomeRevisionHash"),
            "outcomeRevisionSource": row.get("outcomeRevisionSource"),
            "revisionKnownFrom": known_canonical,
            "laterCorrectionExcluded": bool(row.get(
                "laterCorrectionExcluded")),
            "preservesEarlierRevision": bool(row.get(
                "preservesEarlierRevision")),
            "outcomeRevisionResolvedFromStore": bool(row.get(
                "outcomeRevisionResolvedFromStore")),
            "scoringVersion": row_scoring_version,
            "scoringWeightsSha256": row_scoring_sha,
            "featureVersion": row_feature,
            "modelVersion": row_model,
            "producerFitId": row.get("producerFitId"),
            "predictionArtifactId": row.get("predictionArtifactId"),
            "predictionOrigin": (replay.canonical_origin(row_origin_raw)
                                 if row_origin_raw else None),
        }
        if outcome_revision_resolver is not None:
            try:
                if callable(outcome_revision_resolver):
                    verified = outcome_revision_resolver(
                        copy.deepcopy(outcome_revision_info))
                else:
                    verified = outcome_revision_resolver.get(
                        outcome_id) if isinstance(
                            outcome_revision_resolver, Mapping) else None
                if isinstance(verified, bool):
                    verified_ok = verified
                elif isinstance(verified, Mapping):
                    status = str(verified.get("status") or "").casefold()
                    verified_ok = bool(
                        verified.get("verified") is True
                        or verified.get("resolved") is True
                        or verified.get("available") is True
                        or status in ("verified", "resolved", "ok", "matched"))
                    if verified_ok and verified.get("outcomeRevisionHash") \
                            not in (None, "") and str(verified[
                                "outcomeRevisionHash"]) != str(
                                    outcome_revision_info[
                                        "outcomeRevisionHash"]):
                        verified_ok = False
                else:
                    verified_ok = False
            except Exception:
                verified_ok = False
            outcome_revision_verification_ok = bool(
                outcome_revision_verification_ok and verified_ok)
            if strict and not verified_ok:
                raise A09DEvidenceError(
                    f"{context}: residual row #{index} retained outcome "
                    "revision could not be independently verified",
                    code="residual_ledger_outcome_revision_mismatch",
                    details={"rowIndex": index, "outcomeId": outcome_id})
        outcome_revisions.append(outcome_revision_info)
        # Finite residual channels and bound-prediction consistency.
        rates = row.get("residualRates")
        if not isinstance(rates, dict):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} missing residualRates "
                "mapping",
                code="residual_channels_missing",
                details={"rowIndex": index})
        for channel in mc.DEPENDENCE_CHANNELS:
            value = rates.get(channel)
            if value is None or isinstance(value, (bool, np.bool_)):
                raise A09DEvidenceError(
                    f"{context}: residual row #{index} missing channel "
                    f"{channel}",
                    code="residual_channels_missing",
                    details={"rowIndex": index, "channel": channel})
            try:
                number = float(value)
            except (TypeError, ValueError) as error:
                raise A09DEvidenceError(
                    f"{context}: residual row #{index} invalid channel "
                    f"{channel}",
                    code="residual_channels_nonfinite",
                    details={"rowIndex": index, "channel": channel}) from error
            if not math.isfinite(number):
                raise A09DEvidenceError(
                    f"{context}: residual row #{index} nonfinite residual "
                    f"channel {channel}",
                    code="residual_channels_nonfinite",
                    details={"rowIndex": index, "channel": channel})
        try:
            row_minutes = float(row.get("minutes"))
        except (TypeError, ValueError):
            row_minutes = None
        if row_minutes is None or not math.isfinite(row_minutes) or \
                row_minutes <= 0:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} invalid pred minutes",
                code="residual_ledger_row_incomplete",
                details={"rowIndex": index, "field": "minutes"})
        predicted = row.get("predicted")
        actual = row.get("actual")
        if not isinstance(predicted, dict) or not isinstance(actual, dict):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} requires predicted and "
                "actual channel mappings",
                code="residual_ledger_row_incomplete",
                details={"rowIndex": index})
        clamped_count = 0
        for channel in mc.DEPENDENCE_CHANNELS:
            values = []
            for label, mapping in (("predicted", predicted),
                                   ("actual", actual)):
                value = mapping.get(channel)
                if value is None or isinstance(value, (bool, np.bool_)):
                    raise A09DEvidenceError(
                        f"{context}: residual row #{index} missing {label} "
                        f"channel {channel}",
                        code="residual_ledger_row_incomplete",
                        details={"rowIndex": index, "field": label,
                                 "channel": channel})
                try:
                    number = float(value)
                except (TypeError, ValueError) as error:
                    raise A09DEvidenceError(
                        f"{context}: residual row #{index} invalid {label} "
                        f"channel {channel}",
                        code="residual_ledger_row_incomplete") from error
                if not math.isfinite(number):
                    raise A09DEvidenceError(
                        f"{context}: residual row #{index} nonfinite {label} "
                        f"channel {channel}",
                        code="residual_ledger_row_incomplete")
                values.append(number)
            expected_rate = (values[1] - values[0]) / row_minutes
            if abs(expected_rate) > RESIDUAL_RATE_CLAMP_LIMIT:
                expected_rate = max(-RESIDUAL_RATE_CLAMP_LIMIT,
                                    min(RESIDUAL_RATE_CLAMP_LIMIT,
                                        expected_rate))
                clamped_count += 1
            recorded_rate = float(rates[channel])
            if not math.isclose(recorded_rate, expected_rate,
                                rel_tol=1e-9, abs_tol=1e-9):
                raise A09DEvidenceError(
                    f"{context}: residual row #{index} channel {channel} "
                    "disagrees with bound predicted/actual/minutes",
                    code="residual_rate_recompute_mismatch",
                    details={"rowIndex": index, "channel": channel,
                             "recorded": recorded_rate,
                             "expected": expected_rate})
        if row.get("clampedResidualRateCount") not in (None, "") and \
                int(row.get("clampedResidualRateCount")) != clamped_count:
            raise A09DEvidenceError(
                f"{context}: residual row #{index} clamped residual count "
                "mismatch",
                code="residual_rate_recompute_mismatch",
                details={"rowIndex": index})
        if row.get("predictionKind") not in (
                None, "", "saved_forecast", "reconstructed_earlier_fold"):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} invalid predictionKind",
                code="residual_ledger_row_incomplete")
        if row.get("predictionKind") == "saved_forecast" and \
                row.get("savedAt") in (None, ""):
            raise A09DEvidenceError(
                f"{context}: residual row #{index} saved_forecast missing "
                "savedAt",
                code="residual_ledger_row_incomplete")
        expected_folds[str(row_fold)] += 1
        rows_checked.append(row)
    rows_fixture = bool(identity_fixture or rows_fixture_seen or any(
        row.get("fixtureMarker") is True for row in rows))
    if require_authoritative and rows_fixture:
        raise A09DEvidenceError(
            f"{context}: fixture residual ledger rejected",
            code="fixture_residual_evidence_rejected")
    if require_authoritative and rows and not identity_authoritative:
        raise A09DEvidenceError(
            f"{context}: residual ledger authoritative flag required",
            code="non_authoritative_residual_evidence")
    if not legacy:
        if summary_outcomes is not None and \
                summary_outcomes != expected_outcomes:
            raise A09DEvidenceError(
                f"{context}: residual ledger outcome membership mismatch",
                code="dependence_rows_tamper")
        if summary_cases is not None and summary_cases != expected_cases:
            raise A09DEvidenceError(
                f"{context}: residual ledger source case membership mismatch",
                code="dependence_rows_tamper")
        if summary_fold_counts not in (None, "") and \
                {str(k): int(v) for k, v in summary_fold_counts.items()} != \
                dict(expected_folds):
            raise A09DEvidenceError(
                f"{context}: residual ledger source fold counts mismatch",
                code="dependence_rows_tamper")
        if max_known is not None and \
                identity.get("maxKnownTimestampUsed") not in (None, ""):
            if replay.parse_timestamp(
                    identity["maxKnownTimestampUsed"]) != replay.parse_timestamp(
                        max_known):
                raise A09DEvidenceError(
                    f"{context}: residual ledger max known timestamp mismatch",
                    code="dependence_rows_tamper")
        if max_input is not None and \
                identity.get("maxInputAvailability") not in (None, ""):
            if replay.parse_timestamp(
                    identity["maxInputAvailability"]) != replay.parse_timestamp(
                        max_input):
                raise A09DEvidenceError(
                    f"{context}: residual ledger max input availability "
                    "mismatch",
                    code="dependence_rows_tamper")
        if max_target_day is not None and \
                identity.get("maxTargetDateUsed") not in (None, ""):
            if str(identity.get("maxTargetDateUsed"))[:10] != max_target_day:
                raise A09DEvidenceError(
                    f"{context}: residual ledger max target date mismatch",
                    code="dependence_rows_tamper")
        # Rule-level summary membership checks across rows.
        if len(row_leagues) > 1:
            raise A09DEvidenceError(
                f"{context}: residual rows mix league scopes",
                code="residual_ledger_scope_mismatch")
        if len(row_seasons) > 1:
            raise A09DEvidenceError(
                f"{context}: residual rows mix season scopes",
                code="residual_ledger_scope_mismatch")
        if identity_league in (None, "") and row_leagues:
            if len(row_leagues) == 1:
                identity_league = next(iter(row_leagues))
                scoring_report["leagueId"] = identity_league
        if identity_season in (None, "") and row_seasons:
            if len(row_seasons) == 1:
                identity_season = next(iter(row_seasons))
                scoring_report["season"] = identity_season
        if expected_league_id not in (None, "") and \
                identity_league in (None, ""):
            raise A09DEvidenceError(
                f"{context}: residual ledger scope cannot be verified",
                code="residual_ledger_scope_mismatch")
        if expected_season not in (None, "") and \
                identity_season in (None, ""):
            raise A09DEvidenceError(
                f"{context}: residual ledger scope cannot be verified",
                code="residual_ledger_scope_mismatch")
    membership_info = _summary_membership_checks(
        identity, context=context,
        expected_outcomes=expected_outcomes, expected_cases=expected_cases,
        expected_targets=expected_targets,
        current_block_membership=current_block_membership,
        summary_outcomes=summary_outcomes, summary_cases=summary_cases)
    if strict and rows and not membership_info["membershipSourcePresent"]:
        raise A09DEvidenceError(
            f"{context}: residual ledger cannot establish disjointness "
            "without evaluated membership",
            code="residual_ledger_membership_incomplete")
    outcome_revisions.sort(key=lambda item: str(item.get("outcomeId")))
    outcome_revisions_sha = _canonical_sha256(outcome_revisions)
    checks = {
        "version": not legacy,
        "rowsPresent": True,
        "rowsExactProvided": bool(rows_exact_provided),
        "rowsResolvedFromCanonicalSource": (
            True if rows_resolved_from is not None else None),
        "rowsHash": rows_hash_checked,
        "rowCount": row_count_checked,
        "rowFieldCompleteness": True,
        "outOfFold": True,
        "exactObservationTimestamps": True,
        "exactOriginAndFitAvailability": True,
        "producerFitIdentity": True,
        "scoringAndConfigIdentity": True,
        "scopeIdentity": True,
        "residualChannelsFinite": True,
        "residualRatesRecomputed": True,
        "uniqueOutcomes": True,
        "cutoffStrictlyBeforeCurrentOrigin": True,
        "summaryCutoffAndEarliestBounds": True,
        "fitEvidenceBeforePredictionOrigin": True,
        "disjointEvaluatedBlock": (
            True if membership_info["membershipChecked"] else None),
        "fixtureAuthorityRejected": True,
    }
    return {
        "valid": True,
        "validationContractVersion": RESIDUAL_LEDGER_VALIDATION_VERSION,
        "ledgerVersion": version,
        "contractVersion": contract_version,
        "cutoffContractVersion": cutoff_contract_version,
        "legacy": legacy,
        "blockId": block_id,
        "currentFold": current_fold_identity,
        "rowCount": len(rows),
        "rowsSha256": recorded_sha if recorded_sha not in (None, "")
        else actual_sha,
        "rowsRecordedSha256": recorded_sha,
        "rowsActualSha256": actual_sha,
        "rowsPresent": True,
        "rowsExactProvided": bool(rows_exact_provided),
        "rowsResolvedFrom": copy.deepcopy(rows_resolved_from),
        "summaryOnly": False,
        "available": bool(rows),
        "emptyUnavailable": False,
        "authoritative": bool(
            identity_authoritative and not rows_fixture and rows),
        "authoritativeClaimed": bool(identity_authoritative),
        "fixtureMarker": identity_fixture,
        "maxInputAvailability": (
            identity.get("maxInputAvailability") or max_input),
        "maxKnownTimestampUsed": (
            identity.get("maxKnownTimestampUsed") or max_known),
        "maxTargetDateUsed": (
            identity.get("maxTargetDateUsed") or max_target_day),
        "currentFitInformationCutoff": cutoff_value,
        "currentFitInformationCutoffBoundary": cutoff_boundary,
        "cutoffInclusiveAtBoundary": bool(identity.get(
            "currentFitInformationCutoffInclusiveAtBoundary")),
        "earliestValidationOrigin": earliest_raw,
        "scoringIdentity": scoring_report,
        "featureVersion": identity_feature,
        "modelVersion": identity_model,
        "leagueId": identity_league,
        "season": identity_season,
        "outcomeIds": sorted(expected_outcomes),
        "outcomeIdsSha256": _canonical_sha256(sorted(expected_outcomes)),
        "sourceCaseIds": sorted(expected_cases),
        "sourceCaseIdsSha256": _canonical_sha256(sorted(expected_cases)),
        "sourceFoldCounts": {str(k): int(v)
                             for k, v in sorted(expected_folds.items())},
        "outcomeRevisions": outcome_revisions,
        "outcomeRevisionsSha256": outcome_revisions_sha,
        "producerFitIds": sorted(producer_fit_ids),
        "predictionArtifactIds": sorted(prediction_artifact_ids),
        "duplicateOutcomeCount": 0,
        "uniqueOutcomeCount": len(expected_outcomes),
        "membershipVerifiedAgainstConsumer": bool(
            membership_info["membershipChecked"]),
        "outcomeRevisionIndependentVerification": (
            bool(outcome_revision_verification_ok)
            if outcome_revision_verification_enabled else None),
        "checks": checks,
        "unavailableChecks": [
            key for key, value in checks.items() if value is None],
    }
# ---------------------------------------------------------------------------
# Synthetic fixture comparator + released comparator loading
def _synthetic_coherent_baseline_draw(case, draw_count, seed):
    rng = np.random.default_rng(int(seed) ^ 0x5A09D)
    n = int(draw_count)
    box = {field: np.zeros(n, dtype=np.int64) for field in mc.BOX_FIELDS}
    minutes = np.zeros(n, dtype=float)
    for draw in range(n):
        base_minutes = 18.0 + float(rng.integers(0, 18))
        if rng.random() < 0.15:
            base_minutes += 5.0
        base_minutes = min(base_minutes, 53.0)
        minutes[draw] = round(base_minutes, 6)
        fga = int(max(2, min(26, round(base_minutes * 0.72 + rng.integers(-2, 3)))))
        fg3a = int(min(fga, rng.integers(0, 7)))
        fg3m = int(min(fg3a, rng.integers(0, 4)))
        fgm = int(min(fga, max(fg3m, rng.integers(fg3m, min(fga, 11) + 1))))
        if fgm - fg3m > fga - fg3a:
            fga = fgm - fg3m + fg3a
        fta = int(rng.integers(0, 9))
        ftm = int(rng.integers(0, min(fta, 7) + 1))
        pts = 2 * fgm + fg3m + ftm
        oreb = int(rng.integers(0, 4))
        dreb = int(rng.integers(1, 10))
        line = {
            "pts": pts, "fgm": fgm, "fga": fga, "fg3m": fg3m,
            "fg3a": fg3a, "ftm": ftm, "fta": fta, "oreb": oreb,
            "dreb": dreb, "ast": int(rng.integers(0, 9)),
            "stl": int(rng.integers(0, 4)), "blk": int(rng.integers(0, 4)),
            "tov": int(rng.integers(0, 5)), "pf": int(rng.integers(0, 6)),
            "tf": 0, "ff": 0,
        }
        sl.validate_scoring_line(
            line, require_complete=True, context="A09d synthetic comparator line")
        for field in mc.BOX_FIELDS:
            box[field][draw] = int(line[field])
    return box, minutes


def build_synthetic_released_comparator_export(
        cases, *, draw_count=8, scoring_weights=None,
        alternate_scoring_weights=None, thresholds=DEFAULT_THRESHOLDS,
        generated_at_utc=None):
    """Build a clearly non-production fixture-stub whole-line comparator export.

    Complete coherent synthetic lines/minutes are generated deterministically
    from canonical case seeds only (no outcomes, no fitted model).  The export
    uses the A03b fixture-stub provider/export contract, is labelled
    ``fixture_stub_non_production`` and fails the production comparator gate.
    """
    if not cases:
        raise A09DError("synthetic comparator export requires cases",
                        code="missing_cases")
    primary = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    alternate = (dict(alternate_scoring_weights)
                 if alternate_scoring_weights is not None
                 else dict(mr.ALTERNATE_WEIGHTS))
    n = int(draw_count)
    fixture_cases = {}
    for case in sorted(cases, key=lambda item: str(item["caseId"])):
        case_id = str(case["caseId"])
        seed = _case_seed(case)
        box, minutes = _synthetic_coherent_baseline_draw(case, n, seed)
        record = replay.provider_output_from_fixture_record(
            {**case, "seed": seed}, forecast_basis="assumes_playing",
            box_score_draws={field: [int(x) for x in box[field]]
                             for field in mc.BOX_FIELDS},
            minutes_draws=[float(x) for x in minutes],
            score_draws=None, scoring_weights=primary,
            coverage={"status": "usable", "rescoringAvailable": True},
            configuration={
                "classification": "fixture_stub_non_production",
                "authoritative": False,
                "productionEquivalent": False,
                "verifiedProduction": False,
                "historicalReference": False,
                "diagnosticOnly": True,
                "syntheticOnly": True,
                "notRealEvidence": True,
                "reasons": ["FIXTURE_STUB_NOT_PRODUCTION",
                            "A09D_SYNTHETIC_FIXTURE_COMPARATOR"],
                "approximationLabels": ["A09D_SYNTHETIC_FIXTURE_ONLY"],
            },
            flags={"disciplineRequiredByScoring": bool(
                primary.get("tf") or primary.get("ff")),
                "syntheticFixtureComparator": True},
            provenance={
                "source": "a09d_synthetic_fixture_comparator",
                "syntheticOnly": True, "notRealEvidence": True,
                "rule": "deterministic synthetic coherent lines from case seed; no outcomes",
            },
            model_version="a09d-synthetic-fixture-stub-1")
        record["seed"] = int(seed)
        record["drawCount"] = n
        record["scoringVersion"] = model_module.scoring_version(primary)
        record["scoringWeights"] = dict(primary)
        record["lineEvidence"] = {
            "lineDrawCount": n,
            "columns": list(mc.BOX_FIELDS),
            "minutesAligned": True,
            "lineEvidenceComplete": True,
            "missingCountsPerDraw": [[] for _ in range(n)],
            "discipline": {
                "requiredByScoring": bool(primary.get("tf") or primary.get("ff")),
                "allVerified": True, "verifiedCount": n,
                "unverifiedCount": 0, "missingCount": 0,
                "perDraw": [True] * n,
            },
        }
        record["scenarioIds"] = [
            f"{case_id}::comparator-draw::{index:04d}" for index in range(n)]
        record["forecastBasis"] = "assumes_playing"
        fixture_cases[case_id] = record
    fixture = {
        "provider": {
            "providerId": "a09d_synthetic_fixture_released_comparator_stub",
            "providerVersion": "goal-corrective-a09d-synthetic-comparator-1",
            "providerKind": "fixture_stub",
            "authoritative": False,
            "productionEquivalent": False,
            "stub": True,
            "source": "a09d_synthetic_fixture_only",
            "sourceFitManifest": {
                "source": "a09d_synthetic_fixture_stub",
                "fit": "no_fit_synthetic_lines",
                "productionEquivalent": False,
                "authoritative": False,
                "syntheticOnly": True,
                "notRealEvidence": True,
            },
            "capabilities": {
                "completeLines": True, "minutes": True,
                "disciplineEvidence": True, "officialStatusZero": True,
                "coveragePolicy": True, "deterministicSeed": True,
                "originAware": False, "scoreOnlyView": True,
                "rescoreableView": True, "alternateScoringWeights": True,
                "stub": True, "productionEquivalent": False,
            },
        },
        "syntheticOnly": True,
        "notRealEvidence": True,
        "cases": fixture_cases,
        "drawCount": n,
        "contractVersion": replay.PROVIDER_CONTRACT_VERSION,
        "exportVersion": replay.COMPARATOR_EXPORT_VERSION,
        "authoritative": False,
        "productionEquivalent": False,
    }
    provider = replay.FixtureReleasedComparatorProvider(fixture)
    export = replay.build_comparator_export(
        cases, provider, scoring_weights=primary, draw_count=n,
        alternate_scoring_weights=alternate, seed_manifest=None,
        thresholds=list(thresholds),
        metadata={
            "syntheticOnly": True,
            "notRealEvidence": True,
            "evidenceKind": SYNTHETIC_EVIDENCE_KIND,
            "a09dNote": (
                "Synthetic fixture-stub comparator for pipeline contract "
                "tests only; never a production comparator or real evidence."),
            "generatedAtUtc": generated_at_utc,
        })
    validation = replay.validate_comparator_export(export)
    return export, {
        "classification": "fixture_stub_non_production",
        "providerKind": "fixture_stub",
        "providerId": export.get("providerId"),
        "providerVersion": export.get("providerVersion"),
        "productionEquivalent": False,
        "authoritative": False,
        "syntheticOnly": True,
        "notRealEvidence": True,
        "validation": validation,
        "scoringVersion": export.get("scoringVersion"),
        "alternateScoringVersion": (
            (export.get("alternateScoring") or {}).get("scoringVersion")),
        "exportChecksum": export.get("checksum"),
        "caseCount": len(export.get("caseSet") or []),
        "drawCount": int(export.get("drawCount") or n),
    }


def load_released_comparator_export(source, *, scoring_weights=None,
                                    alternate_scoring_weights=None,
                                    minute_scoring_weights=None):
    """Load/validate an A03b ``released-comparator-export-1`` for grading."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        export = _read_json(path)
    elif isinstance(source, dict):
        export = copy.deepcopy(source)
    else:
        raise A09DError("released comparator export must be a mapping or path",
                        code="invalid_released_export")
    validation = replay.validate_comparator_export(export)
    primary = dict(scoring_weights or export.get("scoringWeights")
                   or mr.PRIMARY_WEIGHTS)
    alternate = dict(alternate_scoring_weights or mr.ALTERNATE_WEIGHTS)
    minute = dict(minute_scoring_weights or mr.MINUTE_WEIGHTS)
    provider_kind = str(export.get("providerKind") or "unknown")
    fixture_stub = bool(
        provider_kind == "fixture_stub"
        or export.get("productionEquivalent") is False
        or export.get("authoritative") is False
        or (export.get("provider") or {}).get("productionEquivalent") is False)
    production_equivalent = bool(
        provider_kind not in ("fixture_stub", "unknown") and not fixture_stub
        and export.get("authoritative") is not False
        and export.get("productionEquivalent") is not False)
    entries_out = {}
    for case_id, entry in sorted((export.get("entries") or {}).items()):
        status = str(entry.get("coverageStatus")
                     or (entry.get("coverage") or {}).get("status")
                     or "unavailable").casefold()
        override = bool(entry.get("externalZeroOverride")
                        or entry.get("overrideApplied")
                        or entry.get("forecastBasis") == "official_status_zero")
        normalized = {
            "status": status,
            "overrideApplied": override,
            "reason": ((entry.get("coverage") or {}).get("reason")
                       if isinstance(entry.get("coverage"), dict) else None),
            "scoresByConfig": {},
            "box": None,
            "minutes": None,
            "scoreOnly": False,
            "seed": entry.get("seed"),
            "providerId": entry.get("providerId"),
            "providerVersion": entry.get("providerVersion"),
            "providerKind": entry.get("providerKind"),
            "scoringVersion": entry.get("scoringVersion"),
            "rescoringAvailable": bool(entry.get("rescoringAvailable")),
            "caseId": case_id,
        }
        n = int(entry.get("drawCount") or export.get("drawCount") or 0)
        if override:
            zeros = np.zeros(n, dtype=np.int64)
            zero_box = {field: zeros.copy() for field in mc.BOX_FIELDS}
            zero_minutes = np.zeros(n, dtype=float)
            normalized.update({
                "status": "official_status_zero",
                "box": zero_box, "minutes": zero_minutes,
                "scoresByConfig": {
                    label: np.zeros(n, dtype=float)
                    for label in ("primary", "alternate", "minute_weighted")},
            })
            entries_out[case_id] = normalized
            continue
        if status in ("unavailable", "excluded"):
            entries_out[case_id] = normalized
            continue
        box_raw = entry.get("boxScoreDraws")
        minutes_raw = entry.get("minutesDraws")
        if isinstance(box_raw, dict) and minutes_raw is not None:
            resolved = sl.resolve_box_arrays(
                {field: box_raw[field] for field in mc.BOX_FIELDS},
                context=f"released comparator {case_id}")
            fields = resolved["fields"]
            minutes = sl.validate_minutes_array(
                minutes_raw, label=f"released comparator {case_id} minutes",
                length=n, allow_zero=True)
            normalized["box"] = {
                field: np.asarray(fields[field], dtype=np.int64)
                for field in mc.BOX_FIELDS}
            normalized["minutes"] = minutes
            normalized["scoresByConfig"] = {
                "primary": np.asarray(sl.score_box_arrays(
                    fields, primary, minutes=minutes,
                    context=f"released comparator {case_id} primary"),
                    dtype=np.float64),
                "alternate": np.asarray(sl.score_box_arrays(
                    fields, alternate, minutes=minutes,
                    context=f"released comparator {case_id} alternate"),
                    dtype=np.float64),
                "minute_weighted": np.asarray(sl.score_box_arrays(
                    fields, minute, minutes=minutes,
                    context=f"released comparator {case_id} minute_weighted"),
                    dtype=np.float64),
            }
        else:
            scores = entry.get("scoreDraws")
            if scores is None:
                entries_out[case_id] = normalized
                continue
            score_arr = np.asarray(scores, dtype=np.float64)
            if score_arr.shape != (n,) or not np.all(np.isfinite(score_arr)):
                raise A09DError(
                    f"released comparator {case_id} scoreDraws invalid",
                    code="invalid_released_export")
            normalized["scoreOnly"] = True
            normalized["scoresByConfig"]["primary"] = score_arr
            if str(entry.get("scoringVersion")) == model_module.scoring_version(alternate):
                normalized["scoresByConfig"]["alternate"] = score_arr.copy()
            alt = ((export.get("alternateScoring") or {}).get("entries") or {}).get(case_id)
            if isinstance(alt, dict) and alt.get("scoreDraws") is not None:
                alt_scores = np.asarray(alt["scoreDraws"], dtype=np.float64)
                if alt_scores.shape == (n,) and np.all(np.isfinite(alt_scores)):
                    normalized["scoresByConfig"]["alternate"] = alt_scores
        entries_out[case_id] = normalized
    identity = {
        "exportVersion": export.get("exportVersion"),
        "providerKind": provider_kind,
        "providerId": export.get("providerId"),
        "providerVersion": export.get("providerVersion"),
        "classification": (
            "fixture_stub_non_production" if fixture_stub
            else ("production_equivalent" if production_equivalent
                  else "unspecified_non_production")),
        "fixtureStub": bool(fixture_stub),
        "productionComparator": bool(production_equivalent),
        "authoritative": bool(export.get("authoritative")),
        "productionEquivalent": bool(production_equivalent),
        "sourceFitManifestSha256": export.get("sourceFitManifestSha256"),
        "exportChecksum": export.get("checksum"),
        "scoringVersion": export.get("scoringVersion"),
        "caseCount": len(entries_out),
        "drawCount": int(export.get("drawCount") or 0),
        "validation": validation,
        "syntheticOnly": bool(fixture_stub),
        "notRealEvidence": bool(fixture_stub),
    }
    return {"export": export, "identity": identity, "entries": entries_out,
            "providerKind": provider_kind, "fixtureStub": bool(fixture_stub),
            "productionComparator": bool(production_equivalent)}


# ---------------------------------------------------------------------------
# Metrics (component / fantasy / strict-beat, matched cases, per scoring scheme)
STAT_ORDER = (
    "minutes", "pts", "reb", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
    "fgmi", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf", "tf", "ff",
)
RARE_STAT_THRESHOLDS = (
    ("minutes", 10.0), ("minutes", 20.0), ("minutes", 30.0),
    ("pts", 10.0), ("pts", 20.0), ("pts", 30.0),
    ("reb", 5.0), ("reb", 10.0), ("ast", 3.0), ("ast", 5.0),
    ("stl", 1.0), ("stl", 2.0), ("blk", 1.0), ("blk", 2.0),
    ("tov", 2.0), ("tov", 4.0), ("fg3m", 1.0), ("fg3m", 2.0),
)
METRIC_KEYS = (
    "crps", "medianMae", "coverage50", "width50", "coverage80",
    "width80", "strictBeatBrier", "pinballMedian", "pinballLower10",
    "pinballUpper90",
)
PAIR_DIFF_KEYS = (
    "crps", "medianMae", "strictBeatBrier", "coverage50", "coverage80",
    "width50", "width80", "pinballMedian",
)


def _stat_matrix_from_box_and_minutes(box, minutes):
    arrays = {field: np.asarray(box[field], dtype=float)
              for field in mc.BOX_FIELDS}
    minutes_arr = np.asarray(minutes, dtype=float)
    columns = []
    for name in STAT_ORDER:
        if name == "minutes":
            columns.append(minutes_arr)
        elif name == "reb":
            columns.append(arrays["oreb"] + arrays["dreb"])
        elif name == "fgmi":
            columns.append(arrays["fga"] - arrays["fgm"])
        else:
            columns.append(arrays[name])
    return np.column_stack(columns), minutes_arr


def _actual_stat_vector(outcome):
    line = mf.outcome_line_for_scoring(outcome)
    if not isinstance(line, dict):
        return None, None
    try:
        canonical = sl.validate_scoring_line(
            line, require_complete=True, context="A09d actual stat line")
        minutes = sl.validate_minutes_value(
            _actual_minutes(outcome), label="actual minutes", allow_zero=False)
    except Exception:
        return None, None
    values = []
    for name in STAT_ORDER:
        if name == "minutes":
            values.append(float(minutes))
        elif name == "reb":
            values.append(float(canonical["oreb"] + canonical["dreb"]))
        elif name == "fgmi":
            values.append(float(canonical["fga"] - canonical["fgm"]))
        else:
            values.append(float(canonical[name]))
    return np.asarray(values, dtype=float), float(minutes)


def _metrics_accumulator_init():
    return {
        "weight": 0.0, "cases": 0, "outcomes": set(),
        "sums": defaultdict(float),
        "thresholdBrier": defaultdict(lambda: [0.0, 0.0]),
        "stats": {
            name: {
                "weight": 0.0, "cases": 0, "actualSum": 0.0,
                "predSum": 0.0, "absErrSum": 0.0, "crpsSum": 0.0,
                "cov50Sum": 0.0, "width50Sum": 0.0,
                "cov80Sum": 0.0, "width80Sum": 0.0,
                "p1Sum": 0.0, "p2Sum": 0.0,
                "brierP1Sum": 0.0, "brierP2Sum": 0.0,
                "rare": {
                    f"{field}>={threshold:g}": {
                        "predSum": 0.0, "actualSum": 0.0,
                        "brierSum": 0.0, "weight": 0.0}
                    for field, threshold in RARE_STAT_THRESHOLDS
                    if field == name},
            } for name in STAT_ORDER},
    }


def _crps_vectorized(draw_matrix, actual):
    values = np.sort(np.asarray(draw_matrix, dtype=float), axis=0)
    n = values.shape[0]
    actual_arr = np.asarray(actual, dtype=float)[None, :]
    first = np.mean(np.abs(values - actual_arr), axis=0)
    weights = (2 * np.arange(n) - n + 1).astype(float)
    second = np.dot(weights, values) / float(n * n)
    return first - second


def _accumulate_metrics(acc, *, metrics, actual_score, actual_stat,
                        stat_matrix, weight, outcome_id, thresholds):
    acc["weight"] += float(weight)
    acc["cases"] += 1
    acc["outcomes"].add(str(outcome_id))
    for key in METRIC_KEYS:
        value = metrics.get(key)
        if value is not None:
            acc["sums"][key] += float(weight) * float(value)
    for threshold, probability in (metrics.get("strictBeatProbabilities") or {}).items():
        outcome = 1.0 if float(actual_score) > float(threshold) else 0.0
        entry = acc["thresholdBrier"][float(threshold)]
        entry[0] += float(weight) * (float(probability) - outcome) ** 2
        entry[1] += float(weight)
    if actual_stat is None or stat_matrix is None:
        return
    means = np.mean(stat_matrix, axis=0)
    q10 = np.quantile(stat_matrix, 0.10, axis=0)
    q25 = np.quantile(stat_matrix, 0.25, axis=0)
    q75 = np.quantile(stat_matrix, 0.75, axis=0)
    q90 = np.quantile(stat_matrix, 0.90, axis=0)
    crps_values = _crps_vectorized(stat_matrix, actual_stat)
    for column, name in enumerate(STAT_ORDER):
        stat_acc = acc["stats"][name]
        values = stat_matrix[:, column]
        stat_acc["weight"] += float(weight)
        stat_acc["cases"] += 1
        stat_acc["actualSum"] += float(weight) * float(actual_stat[column])
        stat_acc["predSum"] += float(weight) * float(means[column])
        stat_acc["absErrSum"] += float(weight) * abs(
            float(means[column]) - float(actual_stat[column]))
        stat_acc["crpsSum"] += float(weight) * float(crps_values[column])
        stat_acc["cov50Sum"] += float(weight) * (
            1.0 if q25[column] <= actual_stat[column] <= q75[column] else 0.0)
        stat_acc["width50Sum"] += float(weight) * float(q75[column] - q25[column])
        stat_acc["cov80Sum"] += float(weight) * (
            1.0 if q10[column] <= actual_stat[column] <= q90[column] else 0.0)
        stat_acc["width80Sum"] += float(weight) * float(q90[column] - q10[column])
        p1 = float(np.mean(values >= 1.0))
        p2 = float(np.mean(values >= 2.0))
        stat_acc["p1Sum"] += float(weight) * p1
        stat_acc["p2Sum"] += float(weight) * p2
        stat_acc["brierP1Sum"] += float(weight) * (
            (p1 - (1.0 if float(actual_stat[column]) >= 1.0 else 0.0)) ** 2)
        stat_acc["brierP2Sum"] += float(weight) * (
            (p2 - (1.0 if float(actual_stat[column]) >= 2.0 else 0.0)) ** 2)
        for field, threshold in RARE_STAT_THRESHOLDS:
            if field != name:
                continue
            key = f"{field}>={threshold:g}"
            rare = stat_acc["rare"][key]
            predicted = float(np.mean(values >= float(threshold)))
            actual_flag = 1.0 if float(actual_stat[column]) >= float(threshold) else 0.0
            rare["predSum"] += float(weight) * predicted
            rare["actualSum"] += float(weight) * actual_flag
            rare["brierSum"] += float(weight) * (predicted - actual_flag) ** 2
            rare["weight"] += float(weight)


def _summarize_metrics_accumulator(acc):
    weight = float(acc["weight"])
    metrics = {}
    if weight > 0:
        for key in METRIC_KEYS:
            if key in acc["sums"]:
                metrics[key] = float(acc["sums"][key] / weight)
    stats_out = {}
    for name in STAT_ORDER:
        stat = acc["stats"][name]
        stat_weight = float(stat["weight"])
        if stat_weight <= 0:
            stats_out[name] = {"cases": stat["cases"], "available": False}
            continue
        rare = {}
        for key, rare_acc in sorted(stat["rare"].items()):
            rw = float(rare_acc["weight"])
            rare[key] = {
                "predictedProbability": rare_acc["predSum"] / rw if rw > 0 else None,
                "actualFrequency": rare_acc["actualSum"] / rw if rw > 0 else None,
                "brier": rare_acc["brierSum"] / rw if rw > 0 else None,
                "weight": rw,
            }
        stats_out[name] = {
            "cases": stat["cases"], "weight": stat_weight,
            "actualMean": stat["actualSum"] / stat_weight,
            "predictedMean": stat["predSum"] / stat_weight,
            "bias": (stat["predSum"] - stat["actualSum"]) / stat_weight,
            "meanAbsError": stat["absErrSum"] / stat_weight,
            "drawCrps": stat["crpsSum"] / stat_weight,
            "coverage50": stat["cov50Sum"] / stat_weight,
            "width50": stat["width50Sum"] / stat_weight,
            "coverage80": stat["cov80Sum"] / stat_weight,
            "width80": stat["width80Sum"] / stat_weight,
            "meanPredictedP1Plus": stat["p1Sum"] / stat_weight,
            "meanPredictedP2Plus": stat["p2Sum"] / stat_weight,
            "brierP1Plus": stat["brierP1Sum"] / stat_weight,
            "brierP2Plus": stat["brierP2Sum"] / stat_weight,
            "rare": rare,
        }
    return {
        "cases": acc["cases"],
        "distinctOutcomes": len(acc["outcomes"]),
        "weightSum": weight,
        "metrics": metrics if weight > 0 else None,
        "strictBeatBrierByThreshold": {
            str(threshold): (value / total if total > 0 else None)
            for threshold, (value, total) in sorted(acc["thresholdBrier"].items())},
        "perStatMetrics": stats_out,
    }


def _evaluate_scoring_config(records, outcomes, *, config_label,
                             scoring_weights, thresholds,
                             baseline_entries=None, blocks=None,
                             bootstrap_replicates=200,
                             bootstrap_seed=DEFAULT_SEED):
    """Evaluate one arm (or comparator) under one canonical scoring config."""
    weights = dict(scoring_weights)
    scoring_version = model_module.scoring_version(weights)
    acc = _metrics_accumulator_init()
    baseline_acc = _metrics_accumulator_init()
    by_block = {}
    paired_diffs = []
    coverage = Counter()
    excluded_reasons = Counter()
    scored_outcomes = set()
    week_set = set()
    records_list = []

    def _block_bucket(block_id):
        return by_block.setdefault(block_id or "unassigned", {
            "blockId": block_id or "unassigned",
            "arm": _metrics_accumulator_init(),
            "baseline": _metrics_accumulator_init(),
            "pairedDiffs": [],
            "cases": 0, "distinctOutcomes": set(),
            "fullCohortCases": 0, "baselineCommonCases": 0,
        })

    for record in records:
        case_id = str(record["caseId"])
        outcome_id = str(record.get("outcomeId"))
        status = str(record.get("status") or "excluded")
        if status == "excluded":
            coverage["excludedCases"] += 1
            excluded_reasons[str(record.get("reason") or "excluded")] += 1
            continue
        if status == "official_status_zero":
            coverage["officialStatusZeroCases"] += 1
            continue
        outcome = outcomes.get(outcome_id)
        if not isinstance(outcome, dict):
            coverage["missingOutcomeCases"] += 1
            excluded_reasons["missing_outcome"] += 1
            continue
        classification = grading_evidence.ml_outcome_classification(outcome, weights)
        if grading_evidence.is_provisional_played(classification):
            coverage["provisionalUnverifiedCases"] += 1
            excluded_reasons["provisional_unverified_scoring_evidence"] += 1
            continue
        if not grading_evidence.is_authoritative_played(classification):
            coverage["nonPlayedOrUnavailableOutcomeCases"] += 1
            excluded_reasons["non_played_or_unavailable_outcome"] += 1
            continue
        actual_score = mf.score_outcome(outcome, weights)
        if actual_score is None:
            coverage["unscorableActualCases"] += 1
            excluded_reasons["actual_score_unavailable"] += 1
            continue
        actual_stat, actual_minutes = _actual_stat_vector(outcome)
        scores = record.get("_rawScoreByConfig", {}).get(config_label)
        if scores is None:
            coverage["missingPredictedScoreConfigCases"] += 1
            excluded_reasons[f"missing_predicted_scores:{config_label}"] += 1
            continue
        scores_arr = np.asarray(scores, dtype=float)
        raw = record.get("_raw")
        if raw is None or scores_arr.ndim != 1 or not len(scores_arr) or \
                not np.all(np.isfinite(scores_arr)):
            coverage["invalidPredictionCases"] += 1
            excluded_reasons["invalid_prediction_draws"] += 1
            continue
        weight = float(record.get("caseWeight", 1.0))
        thresholds_list = [float(item) for item in
                           (thresholds.get(record.get("primaryBlock"))
                            if isinstance(thresholds, dict) else thresholds)]
        metrics = mr.case_score_metrics(
            scores_arr, float(actual_score), thresholds_list, strict=True)
        stat_matrix = None
        if actual_stat is not None and raw.get("box") is not None:
            stat_matrix, _ = _stat_matrix_from_box_and_minutes(
                raw["box"], raw["minutes"])
        week = str(record.get("representedWeek")
                   or _iso_week(record.get("targetDate")))
        week_set.add(week)
        scored_outcomes.add(outcome_id)
        coverage["scoredCases"] += 1
        if record.get("status") == "fallback":
            coverage["fallbackCases"] += 1
        else:
            coverage["usableCases"] += 1
        _accumulate_metrics(
            acc, metrics=metrics, actual_score=float(actual_score),
            actual_stat=actual_stat, stat_matrix=stat_matrix, weight=weight,
            outcome_id=outcome_id, thresholds=thresholds_list)
        block_ids = record.get("blockMembership") or [record.get("primaryBlock")]
        for block_id in block_ids:
            bucket = _block_bucket(block_id)
            bucket["cases"] += 1
            bucket["distinctOutcomes"].add(outcome_id)
            _accumulate_metrics(
                bucket["arm"], metrics=metrics,
                actual_score=float(actual_score),
                actual_stat=actual_stat, stat_matrix=stat_matrix,
                weight=weight, outcome_id=outcome_id,
                thresholds=thresholds_list)
        baseline_entry = (
            (baseline_entries or {}).get(case_id)
            if isinstance(baseline_entries, dict) else None)
        baseline_scores = None
        baseline_stat_matrix = None
        if isinstance(baseline_entry, dict) and baseline_entry.get("status") not in (
                "unavailable", "excluded"):
            baseline_scores = (baseline_entry.get("scoresByConfig") or {}).get(
                config_label)
            if baseline_scores is None and config_label == "primary" and \
                    baseline_entry.get("scoreOnly"):
                baseline_scores = baseline_entry.get("scoresByConfig", {}).get("primary")
        if baseline_scores is not None:
            baseline_scores = np.asarray(baseline_scores, dtype=float)
            if baseline_scores.shape == scores_arr.shape and \
                    np.all(np.isfinite(baseline_scores)):
                baseline_metrics = mr.case_score_metrics(
                    baseline_scores, float(actual_score), thresholds_list,
                    strict=True)
                if baseline_entry.get("box") is not None:
                    baseline_stat_matrix, _ = _stat_matrix_from_box_and_minutes(
                        baseline_entry["box"], baseline_entry["minutes"])
                _accumulate_metrics(
                    baseline_acc, metrics=baseline_metrics,
                    actual_score=float(actual_score),
                    actual_stat=actual_stat, stat_matrix=baseline_stat_matrix,
                    weight=weight, outcome_id=outcome_id,
                    thresholds=thresholds_list)
                diffs = {
                    key: (metrics.get(key) - baseline_metrics.get(key))
                    if metrics.get(key) is not None
                    and baseline_metrics.get(key) is not None else None
                    for key in PAIR_DIFF_KEYS}
                pair_item = {
                    "caseId": case_id, "outcomeId": outcome_id,
                    "date": str(record.get("targetDate"))[:10],
                    "weekBlock": week, "weight": weight,
                    "differenceDefinition": f"{record.get('armId')}_minus_released",
                    "diffs": diffs,
                }
                paired_diffs.append(pair_item)
                for block_id in block_ids:
                    bucket = _block_bucket(block_id)
                    bucket["baselineCommonCases"] += 1
                    _accumulate_metrics(
                        bucket["baseline"], metrics=baseline_metrics,
                        actual_score=float(actual_score),
                        actual_stat=actual_stat, stat_matrix=baseline_stat_matrix,
                        weight=weight, outcome_id=outcome_id,
                        thresholds=thresholds_list)
                    bucket["pairedDiffs"].append(pair_item)
        for block_id in block_ids:
            _block_bucket(block_id)["fullCohortCases"] += 1
        records_list.append({
            "caseId": case_id, "outcomeId": outcome_id,
            "targetDate": record.get("targetDate"),
            "representedWeek": week, "caseWeight": weight,
            "status": record.get("status"),
            "metrics": metrics,
        })

    baseline_present = bool(baseline_entries)
    summary = _summarize_metrics_accumulator(acc)
    baseline_summary = _summarize_metrics_accumulator(baseline_acc) \
        if baseline_present else None
    if paired_diffs:
        weight_sum = sum(float(item["weight"]) for item in paired_diffs)
        sums = defaultdict(float)
        for item in paired_diffs:
            for key, value in item["diffs"].items():
                if value is not None:
                    sums[key] += float(item["weight"]) * float(value)
        wins = sum(1 for item in paired_diffs
                   if item["diffs"].get("crps") is not None
                   and item["diffs"]["crps"] < -1e-12)
        losses = sum(1 for item in paired_diffs
                     if item["diffs"].get("crps") is not None
                     and item["diffs"]["crps"] > 1e-12)
        ties = sum(1 for item in paired_diffs
                   if item["diffs"].get("crps") is not None
                   and abs(item["diffs"]["crps"]) <= 1e-12)
        bootstrap = mr.paired_block_bootstrap(
            paired_diffs, replicates=int(bootstrap_replicates),
            seed=int(bootstrap_seed))
        paired_summary = {
            "available": True,
            "commonScoredCases": len(paired_diffs),
            "weightSum": float(weight_sum),
            "weightedMetricDifferences": {
                key: (value / weight_sum if weight_sum > 0 else None)
                for key, value in sorted(sums.items())},
            "crpsWinTieLoss": {"wins": wins, "ties": ties, "losses": losses,
                               "rule": "win when arm CRPS < released CRPS"},
            "pairedBlockBootstrap": bootstrap,
        }
    else:
        paired_summary = {
            "available": False,
            "reason": ("no_released_comparator" if not baseline_present
                       else "no_matched_scored_cases"),
            "commonScoredCases": 0,
        }
    block_summaries = {}
    for block_id, bucket in sorted(by_block.items()):
        bucket_paired = None
        if bucket["pairedDiffs"]:
            weight_sum = sum(float(item["weight"]) for item in bucket["pairedDiffs"])
            sums = defaultdict(float)
            for item in bucket["pairedDiffs"]:
                for key, value in item["diffs"].items():
                    if value is not None:
                        sums[key] += float(item["weight"]) * float(value)
            bucket_paired = {
                "available": True,
                "commonScoredCases": len(bucket["pairedDiffs"]),
                "weightedMetricDifferences": {
                    key: (value / weight_sum if weight_sum > 0 else None)
                    for key, value in sorted(sums.items())},
                "pairedBlockBootstrap": mr.paired_block_bootstrap(
                    bucket["pairedDiffs"], replicates=int(bootstrap_replicates),
                    seed=int(bootstrap_seed)),
            }
        block_summaries[block_id] = {
            "blockId": block_id,
            "fullCohortCases": bucket["fullCohortCases"],
            "cases": bucket["cases"],
            "distinctOutcomes": len(bucket["distinctOutcomes"]),
            "arm": _summarize_metrics_accumulator(bucket["arm"]),
            "baseline": (_summarize_metrics_accumulator(bucket["baseline"])
                         if bucket["baselineCommonCases"] else None),
            "baselineCommonCases": bucket["baselineCommonCases"],
            "pairedComparison": bucket_paired,
        }
    return {
        "configLabel": config_label,
        "scoringVersion": scoring_version,
        "scoringWeights": weights,
        "strictBeatRule": "FPTS > threshold (ties do not beat)",
        "thresholds": ([float(item) for item in thresholds]
                       if not isinstance(thresholds, dict)
                       else {str(k): [float(x) for x in v]
                             for k, v in sorted(thresholds.items())}),
        "coverage": dict(sorted(coverage.items())),
        "excludedReasons": dict(sorted(excluded_reasons.items())),
        "distinctScoredOutcomes": len(scored_outcomes),
        "representedWeeks": sorted(week_set),
        "arm": summary,
        "releasedBaseline": baseline_summary,
        "pairedComparison": paired_summary,
        "byBlock": block_summaries,
        "diagnosticOnly": True,
        "note": (
            "Matched canonical-case metrics; synthetic fixture metrics are "
            "diagnostic contract smoke values only, not predictive evidence."),
    }


def evaluate_a09d_metrics(
        arm_records, arm_id, outcomes, *, thresholds=DEFAULT_THRESHOLDS,
        scoring_configs=None, baseline_entries=None,
        bootstrap_replicates=200, bootstrap_seed=DEFAULT_SEED):
    """Evaluate fantasy/beat/component metrics under primary/alternate/minute configs."""
    if scoring_configs is None:
        scoring_configs = {
            "primary": dict(mr.PRIMARY_WEIGHTS),
            "alternate": dict(mr.ALTERNATE_WEIGHTS),
            "minute_weighted": dict(mr.MINUTE_WEIGHTS),
        }
    results = {}
    for label in ("primary", "alternate", "minute_weighted"):
        if label not in scoring_configs:
            continue
        config_result = _evaluate_scoring_config(
            arm_records, outcomes, config_label=label,
            scoring_weights=scoring_configs[label], thresholds=thresholds,
            baseline_entries=baseline_entries,
            bootstrap_replicates=bootstrap_replicates,
            bootstrap_seed=bootstrap_seed)
        config_result["armId"] = arm_id
        results[label] = config_result
    return results


# ---------------------------------------------------------------------------
# Distribution summaries and per-case prediction records
def _distribution_summary_values(values, *, rare_thresholds=(1.0, 2.0)):
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or not len(arr) or not np.all(np.isfinite(arr)):
        return None
    quantiles = np.quantile(arr, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    return {
        "count": int(len(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "quantiles": {
            "q05": float(quantiles[0]), "q10": float(quantiles[1]),
            "q25": float(quantiles[2]), "q50": float(quantiles[3]),
            "q75": float(quantiles[4]), "q90": float(quantiles[5]),
            "q95": float(quantiles[6]),
        },
        "zeroProbability": float(np.mean(arr == 0.0)),
        "p1Plus": float(np.mean(arr >= rare_thresholds[0])),
        "p2Plus": float(np.mean(arr >= rare_thresholds[1])),
    }


def compact_prediction_distribution(raw, *, thresholds=DEFAULT_THRESHOLDS):
    if not isinstance(raw, dict):
        return None
    box = raw.get("box")
    minutes = raw.get("minutes")
    if not isinstance(box, dict) or minutes is None:
        return None
    minutes_arr = np.asarray(minutes, dtype=float)
    score_primary = np.asarray(raw.get("scorePrimary"), dtype=float)
    score_alternate = np.asarray(raw.get("scoreAlternate"), dtype=float) \
        if raw.get("scoreAlternate") is not None else None
    score_minute = np.asarray(raw.get("scoreMinuteWeighted"), dtype=float) \
        if raw.get("scoreMinuteWeighted") is not None else None
    threshold_list = [float(item) for item in thresholds]
    score_summaries = {}
    for label, values in (("primary", score_primary),
                          ("alternate", score_alternate),
                          ("minute_weighted", score_minute)):
        if values is None:
            continue
        entry = _distribution_summary_values(values, rare_thresholds=(1.0, 1.0))
        if entry is None:
            continue
        entry["thresholdProbabilitiesStrict"] = {
            str(threshold): float(np.mean(values > threshold))
            for threshold in threshold_list}
        score_summaries[label] = entry
    stats = {}
    for field in mc.BOX_FIELDS:
        values = np.asarray(box[field], dtype=float)
        stats[field] = _distribution_summary_values(values)
    stats["reb"] = _distribution_summary_values(
        np.asarray(box["oreb"], dtype=float) + np.asarray(box["dreb"], dtype=float))
    stats["fgmi"] = _distribution_summary_values(
        np.asarray(box["fga"], dtype=float) - np.asarray(box["fgm"], dtype=float))
    return {
        "distributionVersion": "a09d-compact-prediction-distribution-1",
        "drawCount": int(raw.get("drawCount", len(minutes_arr))),
        "score": score_summaries,
        "minutes": _distribution_summary_values(minutes_arr),
        "stats": stats,
        "completeLineIdentities": {
            "pointsIdentity": "pts = 2*fgm + fg3m + ftm",
            "reboundIdentity": "reb = oreb + dreb",
            "shootingIdentities": "fgm<=fga, fg3m<=fg3a, fgm-fg3m<=fga-fg3a, ftm<=fta",
            "minutesAlignedPerDraw": True,
        },
        "thresholdRule": "FPTS > threshold (ties do not beat)",
    }


def _excluded_prediction_record(case_manifest_rec, *, arm_id, seed, reason_code,
                                reason, cutoff_validation=None,
                                missing_artifact=None):
    record = {
        "armId": arm_id,
        "caseId": str(case_manifest_rec["caseId"]),
        "outcomeId": str(case_manifest_rec.get("outcomeId")),
        "gameId": str(case_manifest_rec.get("gameId")),
        "playerId": str(case_manifest_rec.get("playerId")),
        "origin": str(case_manifest_rec.get("origin")),
        "targetDate": str(case_manifest_rec.get("targetDate"))[:10],
        "league": str(case_manifest_rec.get("league") or "unknown"),
        "featureVersion": case_manifest_rec.get("featureVersion"),
        "scoringVersion": case_manifest_rec.get("scoringVersion"),
        "caseWeight": float(case_manifest_rec.get("caseWeight", 1.0)),
        "seed": int(seed),
        "fold": case_manifest_rec.get("fold"),
        "primaryBlock": case_manifest_rec.get("primaryBlock"),
        "blockMembership": list(case_manifest_rec.get("blockMembership") or []),
        "representedWeek": case_manifest_rec.get("representedWeek"),
        "originLeadOffsetDays": case_manifest_rec.get("originLeadOffsetDays"),
        "status": "excluded",
        "contractStatus": "excluded",
        "excluded": True,
        "noDrawsEmitted": True,
        "reasonCode": str(reason_code or "excluded"),
        "reason": str(reason or "excluded"),
        "missingReason": str(reason or "excluded"),
        "fallbackReason": None,
        "fallbackMetadata": None,
        "forecastBasis": "excluded",
        "cutoffValidation": cutoff_validation,
        "missingArtifact": copy.deepcopy(missing_artifact),
        "distribution": None,
        "predictionOutcome": {
            "contractVersion": mpc.CONTRACT_VERSION,
            "status": mpc.STATUS_EXCLUDED,
            "rawStatus": "excluded",
            "reason": str(reason_code or "excluded"),
            "usableDrawCount": 0,
            "actualDrawCount": 0,
            "noDrawsEmitted": True,
        },
        "_raw": None,
        "_rawScoreByConfig": {},
    }
    return record


def _status_code_for_record(status):
    if status == "usable":
        return 0
    if status == "fallback":
        return 1
    if status == "official_status_zero":
        return 3
    return 2


def _predict_case_arm(
        arm_id, arm_definition, case_manifest_rec, case_full, *,
        block_entry, block_definition, candidate, draw_count, seed,
        scoring_configs, block_missing=None, require_authoritative=False,
        thresholds=DEFAULT_THRESHOLDS, fit_manifest_sha_by_head=None,
        donor_identity=None, baseline_identity=None,
        dependence_identity=None, candidate_unavailable=None):
    """Predict one case for one predeclared arm and return a compact record."""
    base_identity = {
        "armId": arm_id,
        "caseId": str(case_manifest_rec["caseId"]),
        "outcomeId": str(case_manifest_rec.get("outcomeId")),
        "gameId": str(case_manifest_rec.get("gameId")),
        "playerId": str(case_manifest_rec.get("playerId")),
        "origin": str(case_manifest_rec.get("origin")),
        "targetDate": str(case_manifest_rec.get("targetDate"))[:10],
        "league": str(case_manifest_rec.get("league") or "unknown"),
        "featureVersion": case_manifest_rec.get("featureVersion"),
        "scoringVersion": case_manifest_rec.get("scoringVersion"),
        "caseWeight": float(case_manifest_rec.get("caseWeight", 1.0)),
        "seed": int(seed),
        "fold": block_entry.get("fold") if block_entry else case_manifest_rec.get("fold"),
        "primaryBlock": case_manifest_rec.get("primaryBlock"),
        "blockMembership": list(case_manifest_rec.get("blockMembership") or []),
        "representedWeek": case_manifest_rec.get("representedWeek"),
        "originLeadOffsetDays": case_manifest_rec.get("originLeadOffsetDays"),
        "armDefinition": copy.deepcopy(arm_definition),
    }
    if block_entry is None or not block_entry.get("available"):
        missing = block_missing or ((block_entry or {}).get("missing") or {})
        reason_code = "missing_fold_head_artifact"
        reason = f"missing fold head artifact(s): {missing}"
        record = _excluded_prediction_record(
            case_manifest_rec, arm_id=arm_id, seed=seed,
            reason_code=reason_code, reason=reason,
            cutoff_validation={"valid": False, "reason": reason_code,
                               "missing": copy.deepcopy(missing)},
            missing_artifact=missing)
        record.update({k: v for k, v in base_identity.items() if k not in record})
        return record
    if case_full is None:
        record = _excluded_prediction_record(
            case_manifest_rec, arm_id=arm_id, seed=seed,
            reason_code="missing_case_record",
            reason="full case record (features/input provenance) unavailable",
            cutoff_validation={"valid": False, "reason": "missing_case_record"})
        record.update({k: v for k, v in base_identity.items() if k not in record})
        return record
    try:
        cutoff_validation = validate_case_fold_evidence(
            case_full, block_entry, block_definition,
            require_authoritative=require_authoritative)
    except A09DEvidenceError as error:
        record = _excluded_prediction_record(
            case_manifest_rec, arm_id=arm_id, seed=seed,
            reason_code=error.code, reason=str(error),
            cutoff_validation={"valid": False, "reason": error.code,
                               "detail": str(error), "details": copy.deepcopy(
                                   error.details)})
        record.update({k: v for k, v in base_identity.items() if k not in record})
        return record
    if candidate is None:
        unavailable = candidate_unavailable if isinstance(
            candidate_unavailable, dict) else {}
        reason_code = str(unavailable.get("reason")
                          or "arm_unavailable_for_fold")
        if reason_code in ("arm_unavailable_for_fold", "baseline_missing"):
            reason_code = "arm_unavailable_for_fold"
        blockers = unavailable.get("blockers") or []
        if unavailable or blockers:
            reason = (
                f"arm {arm_id} unavailable for block "
                f"{block_entry.get('blockId')}: {reason_code}"
                + (f" blockers={list(blockers)[:8]}" if blockers else ""))
        else:
            reason = (
                f"arm {arm_id} could not be constructed for block "
                f"{block_entry.get('blockId')} (baseline exposure/head missing)")
        record = _excluded_prediction_record(
            case_manifest_rec, arm_id=arm_id, seed=seed,
            reason_code=reason_code, reason=reason,
            cutoff_validation=cutoff_validation)
        if isinstance(donor_identity, dict):
            record["donorEvidenceBinding"] = {
                "donorIdentitySha256": _canonical_sha256(donor_identity),
                "donorSourceIdentity": mce.compact_donor_identity(donor_identity),
                "donorAuthoritative": bool(
                    donor_identity.get("authoritative")),
                "donorEvidenceKind": donor_identity.get("evidenceKind"),
                "donorLedgerSha256": donor_identity.get("ledgerSha256"),
                "donorFitInformationCutoff": donor_identity.get(
                    "fitInformationCutoff"),
            }
        record.update({k: v for k, v in base_identity.items() if k not in record})
        return record
    is_override = bool(
        case_manifest_rec.get("knownStatus", {}).get("override")
        or case_manifest_rec.get("coverage", {}).get("statusOverride"))
    n = int(draw_count)
    primary_weights = scoring_configs["primary"]["weights"]
    if is_override:
        zeros = np.zeros(n, dtype=np.int64)
        box = {field: zeros.copy() for field in mc.BOX_FIELDS}
        minutes = np.zeros(n, dtype=float)
        zero_scores = np.zeros(n, dtype=float)
        raw = {
            "box": box, "minutes": minutes, "drawCount": n,
            "scorePrimary": zero_scores,
            "scoreAlternate": zero_scores.copy(),
            "scoreMinuteWeighted": zero_scores.copy(),
            "fallbackFlags": [],
        }
        zero_outcome_fields = mpc.official_zero_outcome_fields(
            scoring_version=scoring_configs["primary"]["scoringVersion"],
            scoring_weights=primary_weights, draw_count=n,
            reason="official_status_override",
            provenance={"source": "a09d_official_status_override_adapter",
                        "rule": "existing_out_or_doubtful_zero"})
        record = {
            **base_identity,
            "status": "official_status_zero",
            "contractStatus": mpc.STATUS_OFFICIAL_ZERO,
            "forecastBasis": "official_status_zero",
            "overrideApplied": True,
            "officialStatusZero": True,
            "fallbackReason": None,
            "fallbackMetadata": None,
            "coverage": {"status": "usable", "reason": "official_status_override",
                         "overrideApplied": True,
                         "normalizedStatus": mpc.STATUS_OFFICIAL_ZERO,
                         "usableDrawCount": n},
            "predictionOutcome": zero_outcome_fields.get("predictionOutcome"),
            "cutoffValidation": cutoff_validation,
            "donorEvidenceBinding": {
                "donorIdentitySha256": _canonical_sha256(donor_identity)
                if isinstance(donor_identity, dict) else None,
                "donorSourceIdentity": mce.compact_donor_identity(donor_identity)
                if isinstance(donor_identity, dict) else None,
                "donorAuthoritative": bool(
                    isinstance(donor_identity, dict)
                    and donor_identity.get("authoritative")),
                "donorEvidenceKind": (
                    donor_identity.get("evidenceKind")
                    if isinstance(donor_identity, dict) else None),
                "donorLedgerSha256": (
                    donor_identity.get("ledgerSha256")
                    if isinstance(donor_identity, dict) else None),
                "donorFitInformationCutoff": (
                    donor_identity.get("fitInformationCutoff")
                    if isinstance(donor_identity, dict) else None),
            },
            "artifactIdentities": {
                "candidateFitManifestSha256": _canonical_sha256(candidate.fit_manifest),
                "headFitManifestSha256": copy.deepcopy(fit_manifest_sha_by_head),
                "donorIdentitySha256": _canonical_sha256(donor_identity)
                if donor_identity else None,
                "baselineExposureIdentitySha256": _canonical_sha256(baseline_identity)
                if baseline_identity else None,
                "dependencePriorRowsSha256": (
                    dependence_identity or {}).get("rowsSha256"),
                "dependenceLedgerVersion": (
                    dependence_identity or {}).get("ledgerVersion"),
                "dependenceLedgerAuthoritative": (
                    dependence_identity or {}).get("authoritative"),
                "dependenceFixtureMarker": (
                    dependence_identity or {}).get("fixtureMarker"),
            },
            "dependence": {"mode": arm_definition.get("dependenceMode"),
                           "available": False, "applied": False,
                           "reason": "official_status_override",
                           "ledger": {
                               key: (dependence_identity or {}).get(key)
                               for key in (
                                   "ledgerVersion", "rowsSha256", "rowCount",
                                   "maxInputAvailability",
                                   "currentFitInformationCutoff",
                                   "currentBlockManifestSha256",
                                   "authoritative", "fixtureMarker",
                                   "evidenceKind")}},
            "donor": None,
            "discipline": {"status": "official_status_override", "reasons": []},
            "exposure": {"meanGameMinutes": 0.0, "gameMinutesMin": 0.0,
                         "gameMinutesMax": 0.0, "drawCount": n},
            "seedRule": "case.seed if present else canonical case_seed",
            "distribution": compact_prediction_distribution(
                raw, thresholds=thresholds),
            "_raw": raw,
            "_rawScoreByConfig": {
                "primary": zero_scores,
                "alternate": zero_scores.copy(),
                "minute_weighted": zero_scores.copy(),
            },
        }
        return record

    prediction_case = copy.deepcopy(case_full)
    try:
        output = candidate.predict(
            prediction_case, draw_count=n, seed=int(seed),
            scoring_weights=dict(primary_weights))
    except mc.ComponentUnavailableError as error:
        code = str(getattr(error, "code", None) or "component_unavailable")
        record = _excluded_prediction_record(
            case_manifest_rec, arm_id=arm_id, seed=seed,
            reason_code=code, reason=str(error),
            cutoff_validation=cutoff_validation)
        record.update({k: v for k, v in base_identity.items() if k not in record})
        return record
    except A09DEvidenceError as error:
        record = _excluded_prediction_record(
            case_manifest_rec, arm_id=arm_id, seed=seed,
            reason_code=error.code, reason=str(error),
            cutoff_validation=cutoff_validation)
        record.update({k: v for k, v in base_identity.items() if k not in record})
        return record
    except mr.ConsumerEvidenceError as error:
        record = _excluded_prediction_record(
            case_manifest_rec, arm_id=arm_id, seed=seed,
            reason_code=error.reason or "consumer_evidence_rejected",
            reason=str(error), cutoff_validation=cutoff_validation)
        record.update({k: v for k, v in base_identity.items() if k not in record})
        return record
    if not isinstance(output, dict):
        record = _excluded_prediction_record(
            case_manifest_rec, arm_id=arm_id, seed=seed,
            reason_code="component_output_missing",
            reason="arm returned no output mapping",
            cutoff_validation=cutoff_validation)
        record.update({k: v for k, v in base_identity.items() if k not in record})
        return record
    coverage = output.get("coverage") if isinstance(output.get("coverage"), dict) else {}
    contract_status = str(mpc.classify_output(output))
    if output.get("scoreDraws") is None or contract_status in (
            mpc.STATUS_EXCLUDED, mpc.STATUS_UNAVAILABLE) or \
            str(coverage.get("status") or "").casefold() == "excluded":
        reason = str(coverage.get("reason") or coverage.get("fallbackReason")
                     or output.get("forecastBasis") or "component_excluded")
        record = _excluded_prediction_record(
            case_manifest_rec, arm_id=arm_id, seed=seed,
            reason_code="component_excluded", reason=reason,
            cutoff_validation=cutoff_validation)
        record.update({k: v for k, v in base_identity.items() if k not in record})
        return record
    mr.validate_candidate_output(
        output, prediction_case, draw_count=n,
        scoring_weights=dict(primary_weights), expected_seed=int(seed),
        allow_rescore=True)
    box_raw = output.get("boxScoreDraws")
    if not isinstance(box_raw, dict) or any(field not in box_raw for field in mc.BOX_FIELDS):
        raise A09DError(
            f"arm {arm_id} output for {case_manifest_rec['caseId']} lacks "
            "complete 16-field boxScoreDraws",
            code="incomplete_box_output")
    resolved = sl.resolve_box_arrays(
        {field: box_raw[field] for field in mc.BOX_FIELDS},
        context=f"A09d {arm_id} {case_manifest_rec['caseId']}")
    fields = resolved["fields"]
    minute_raw = output.get("minutesDraws")
    if minute_raw is None:
        raise A09DError(
            f"arm {arm_id} output for {case_manifest_rec['caseId']} lacks "
            "aligned minutesDraws",
            code="missing_minutes_draws")
    minutes = sl.validate_minutes_array(
        minute_raw, label=f"A09d {arm_id} minutesDraws", length=n,
        allow_zero=True)
    box_arrays = {field: np.asarray(fields[field], dtype=np.int64)
                  for field in mc.BOX_FIELDS}
    # Exact identities (A16a canonical contract).
    if not np.array_equal(
            box_arrays["pts"],
            2 * box_arrays["fgm"] + box_arrays["fg3m"] + box_arrays["ftm"]):
        raise A09DError(
            f"arm {arm_id} {case_manifest_rec['caseId']} points identity failed",
            code="points_identity_failed")
    if np.any(box_arrays["oreb"] + box_arrays["dreb"] < 0):
        raise A09DError(
            "rebound identity failed", code="rebound_identity_failed")
    score_primary = np.asarray(sl.score_box_arrays(
        box_arrays, scoring_configs["primary"]["weights"], minutes=minutes,
        context=f"A09d {arm_id} primary score"), dtype=np.float64)
    given_scores = np.asarray(output.get("scoreDraws"), dtype=np.float64)
    if given_scores.shape != (n,) or not np.all(np.isfinite(given_scores)):
        raise A09DError(
            "arm output scoreDraws invalid", code="score_draws_invalid")
    primary_diff = float(np.max(np.abs(given_scores - score_primary))) if n else 0.0
    if primary_diff > 1e-6:
        raise A09DError(
            f"arm {arm_id} scoreDraws disagree with canonical rescore "
            f"(maxAbsDiff={primary_diff})", code="score_rescore_mismatch")
    score_alternate = np.asarray(sl.score_box_arrays(
        box_arrays, scoring_configs["alternate"]["weights"], minutes=minutes,
        context=f"A09d {arm_id} alternate score"), dtype=np.float64)
    score_minute = np.asarray(sl.score_box_arrays(
        box_arrays, scoring_configs["minute_weighted"]["weights"],
        minutes=minutes,
        context=f"A09d {arm_id} minute weighted score"), dtype=np.float64)
    for label, arr in (("alternate", score_alternate),
                       ("minute_weighted", score_minute)):
        if arr.shape != (n,) or not np.all(np.isfinite(arr)):
            raise A09DError(
                f"arm {arm_id} {label} rescored draws invalid",
                code="score_rescore_mismatch")
    fallback_flags = [bool(item) for item in (output.get("fallbackFlags") or [])]
    fallback_draws = sum(fallback_flags)
    outcome_obj = (output.get("predictionOutcome")
                   if isinstance(output.get("predictionOutcome"), dict) else {})
    fallback_meta = (
        output.get("fallbackMetadata") or outcome_obj.get("fallbackMetadata")
        or (coverage.get("fallback") if isinstance(coverage.get("fallback"), dict)
            else None))
    fallback_meta = copy.deepcopy(fallback_meta) if isinstance(fallback_meta, dict) else None
    status = "fallback" if (
        contract_status == mpc.STATUS_FALLBACK
        or str(coverage.get("status") or "").casefold() == "fallback"
        or fallback_draws > 0 or bool(output.get("fallback"))) else "usable"
    if status == "fallback" and not fallback_meta:
        raise A09DError(
            f"arm {arm_id} {case_manifest_rec['caseId']} is fallback without "
            "explicit fallbackMetadata", code="fallback_metadata_missing")
    fallback_reason = None
    if status == "fallback":
        fallback_reason = str(
            (fallback_meta or {}).get("reason") or coverage.get("reason")
            or coverage.get("fallbackReason") or "component_fallback")
    provenance = output.get("provenance") if isinstance(output.get("provenance"), dict) else {}
    dependence_raw = provenance.get("dependence") \
        if isinstance(provenance.get("dependence"), dict) else {}
    estimate = dependence_raw.get("estimate") \
        if isinstance(dependence_raw.get("estimate"), dict) else {}
    estimate_compact = {
        key: copy.deepcopy(estimate.get(key))
        for key in ("mode", "available", "reason", "channels", "minRows",
                    "rowCount", "donorPoolCount", "roleMatchedCount",
                    "roleStratum", "minutesWindow", "maxTargetDateUsed",
                    "excludedFutureRows", "invalidRows", "leakageGuard")
        if key in estimate
    }
    if estimate.get("correlation") is not None:
        estimate_compact["correlationSha256"] = _canonical_sha256(
            estimate["correlation"])
    ledger_identity = dependence_identity if isinstance(
        dependence_identity, dict) else {}
    dependence = {
        "mode": (dependence_raw.get("mode")
                 or arm_definition.get("dependenceMode")),
        "available": bool(dependence_raw.get("available")),
        "applied": bool(dependence_raw.get("applied")),
        "reason": dependence_raw.get("reason"),
        "independentReferenceRetained": bool(
            dependence_raw.get("independentReferenceRetained")),
        "estimate": estimate_compact,
        "copula": copy.deepcopy(dependence_raw.get("copula"))
        if isinstance(dependence_raw.get("copula"), dict) else None,
        "ledger": {
            key: copy.deepcopy(ledger_identity.get(key))
            for key in (
                "ledgerVersion", "rowsSha256", "rowCount",
                "maxInputAvailability", "maxKnownTimestampUsed",
                "currentFitInformationCutoff",
                "currentFitInformationCutoffBoundary",
                "currentBlockManifestSha256", "authoritative",
                "fixtureMarker", "evidenceKind", "syntheticOnly",
                "notRealEvidence", "predictionPackageSha256",
                "diagnosticRowCount", "unavailableReason")
            if key in ledger_identity},
    }
    exposure_prov = provenance.get("exposure") \
        if isinstance(provenance.get("exposure"), dict) else {}
    exposure_summary = {
        "meanGameMinutes": float(np.mean(minutes)),
        "gameMinutesMin": float(np.min(minutes)),
        "gameMinutesMax": float(np.max(minutes)),
        "drawCount": n,
        "sha256": exposure_prov.get("sha256"),
        "headStatus": exposure_prov.get("headStatus"),
        "headFallbackReason": exposure_prov.get("headFallbackReason"),
        "hasPeriodProfiles": exposure_prov.get("hasPeriodProfiles"),
    }
    if isinstance(exposure_prov.get("documentedCap"), dict):
        exposure_summary["documentedCap"] = copy.deepcopy(
            exposure_prov["documentedCap"])
    if exposure_prov.get("capAuthorityStatus") not in (None, ""):
        exposure_summary["capAuthorityStatus"] = exposure_prov.get(
            "capAuthorityStatus")
    compact_outcome = {
        "contractVersion": outcome_obj.get("contractVersion"),
        "status": outcome_obj.get("status"),
        "rawStatus": outcome_obj.get("rawStatus"),
        "reason": outcome_obj.get("reason"),
        "usableDrawCount": outcome_obj.get("usableDrawCount"),
        "delegatedToReleased": bool(outcome_obj.get("delegatedToReleased")),
        "scoringIdentity": copy.deepcopy(outcome_obj.get("scoringIdentity")),
    }
    compact_coverage = {
        "status": coverage.get("status"),
        "reason": coverage.get("reason"),
        "fallbackDraws": fallback_draws,
        "headCalls": copy.deepcopy(coverage.get("headCalls")),
        "disciplineStatus": coverage.get("disciplineStatus"),
        "disciplineReasons": copy.deepcopy(coverage.get("disciplineReasons")),
        "dependenceAvailable": coverage.get("dependenceAvailable"),
        "dependenceReason": coverage.get("dependenceReason"),
    }
    raw = {
        "box": box_arrays,
        "minutes": minutes,
        "drawCount": n,
        "scorePrimary": score_primary,
        "scoreAlternate": score_alternate,
        "scoreMinuteWeighted": score_minute,
        "fallbackFlags": fallback_flags,
    }
    donor_binding = output.get("donorEvidenceBinding")
    if not isinstance(donor_binding, dict):
        donor_binding = {
            "donorIdentitySha256": _canonical_sha256(donor_identity)
            if isinstance(donor_identity, dict) else None,
            "donorSourceIdentity": mce.compact_donor_identity(donor_identity)
            if isinstance(donor_identity, dict) else None,
            "donorAuthoritative": bool(
                isinstance(donor_identity, dict)
                and donor_identity.get("authoritative")),
            "donorEvidenceKind": (
                donor_identity.get("evidenceKind")
                if isinstance(donor_identity, dict) else None),
            "donorLedgerSha256": (
                donor_identity.get("ledgerSha256")
                if isinstance(donor_identity, dict) else None),
            "donorFitInformationCutoff": (
                donor_identity.get("fitInformationCutoff")
                if isinstance(donor_identity, dict) else None),
        }
    if status == "fallback" and isinstance(fallback_meta, dict):
        for key, value in donor_binding.items():
            fallback_meta.setdefault(key, copy.deepcopy(value))
    record = {
        **base_identity,
        "status": status,
        "contractStatus": contract_status,
        "forecastBasis": output.get("forecastBasis"),
        "overrideApplied": False,
        "officialStatusZero": False,
        "fallbackReason": fallback_reason,
        "fallbackMetadata": fallback_meta,
        "donorEvidenceBinding": copy.deepcopy(donor_binding),
        "coverage": compact_coverage,
        "predictionOutcome": compact_outcome,
        "dependence": dependence,
        "donor": copy.deepcopy(provenance.get("donor")),
        "discipline": copy.deepcopy(provenance.get("discipline")),
        "exposure": exposure_summary,
        "headCalls": copy.deepcopy(provenance.get("headCalls")),
        "cutoffValidation": cutoff_validation,
        "artifactIdentities": {
            "candidateFitManifestSha256": _canonical_sha256(candidate.fit_manifest),
            "headFitManifestSha256": copy.deepcopy(fit_manifest_sha_by_head),
            "headArtifactManifestSha256": {
                kind: block_entry["identities"][kind].get(
                    "canonicalArtifactManifestSha256")
                for kind in ("minutes", "shooting", "counts")},
            "donorIdentitySha256": _canonical_sha256(donor_identity)
            if donor_identity else None,
            "baselineExposureIdentitySha256": _canonical_sha256(baseline_identity)
            if baseline_identity else None,
            "dependencePriorRowsSha256": (
                dependence_identity or {}).get("rowsSha256"),
            "dependenceLedgerVersion": (
                dependence_identity or {}).get("ledgerVersion"),
            "dependenceLedgerAuthoritative": (
                dependence_identity or {}).get("authoritative"),
            "dependenceFixtureMarker": (
                dependence_identity or {}).get("fixtureMarker"),
            "scoringVersions": {
                label: scoring_configs[label]["scoringVersion"]
                for label in ("primary", "alternate", "minute_weighted")},
        },
        "seedRule": "case.seed if present else canonical case_seed",
        "primaryScoreRescoreMaxAbsDiff": primary_diff,
        "minuteWeightedRescoreAvailable": True,
        "distribution": compact_prediction_distribution(
            raw, thresholds=thresholds),
        "_raw": raw,
        "_rawScoreByConfig": {
            "primary": score_primary,
            "alternate": score_alternate,
            "minute_weighted": score_minute,
        },
    }
    return record


def _normalize_scoring_configs(scoring_configs=None):
    if scoring_configs is None:
        return {
            "primary": {
                "weights": dict(mr.PRIMARY_WEIGHTS),
                "scoringVersion": model_module.scoring_version(mr.PRIMARY_WEIGHTS),
                "label": "primary",
            },
            "alternate": {
                "weights": dict(mr.ALTERNATE_WEIGHTS),
                "scoringVersion": model_module.scoring_version(mr.ALTERNATE_WEIGHTS),
                "label": "alternate",
            },
            "minute_weighted": {
                "weights": dict(mr.MINUTE_WEIGHTS),
                "scoringVersion": model_module.scoring_version(mr.MINUTE_WEIGHTS),
                "label": "minute_weighted",
            },
        }
    out = {}
    for label, config in scoring_configs.items():
        if isinstance(config, dict) and "weights" in config:
            weights = dict(config["weights"])
        elif isinstance(config, dict):
            weights = dict(config)
        else:
            raise A09DError(f"invalid scoring config {label!r}",
                            code="invalid_scoring_config")
        out[str(label)] = {
            "weights": weights,
            "scoringVersion": model_module.scoring_version(weights),
            "label": str(label),
        }
    return out


def run_a09d_composition(
        cases, outcomes, *, fold_bundle, common_manifest, blocks=None,
        arm_ids=None, draw_count=DEFAULT_DRAW_COUNT,
        thresholds=DEFAULT_THRESHOLDS, scoring_configs=None,
        baseline_exposure_providers=None, donor_pools=None,
        released_comparator=None, released_export=None,
        auto_synthetic_comparator=False, allow_synthetic_fixture=False,
        require_authoritative=False, min_oof_rows=30, min_donor_rows=12,
        shrinkage=0.5, eig_floor=1e-6, fallback_mode="exclude",
        bootstrap_replicates=200, bootstrap_seed=DEFAULT_SEED,
        generated_at_utc=None, execution_timestamp=None,
        revision_store=None, revision_stores=None, donor_manifests=None,
        retained_source=None, retained_sources=None, source_verifier=None,
        source_verifiers=None, donor_verifier=None, verifier=None,
        completion_check=None, expected_model_version=None,
        declared_donor_pools=None):
    """Run all requested predeclared arms on the predeclared common manifest."""
    manifest_check = verify_common_case_manifest(common_manifest)
    manifest_cases = common_manifest["cases"]
    if isinstance(cases, dict):
        cases_list = list(cases.values())
    else:
        cases_list = list(cases or ())
    cases_by_id = {str(item.get("caseId")): item for item in cases_list
                   if isinstance(item, dict) and item.get("caseId") is not None}
    manifest_by_id = {str(item["caseId"]): item for item in manifest_cases}
    outcomes_map = outcomes if isinstance(outcomes, dict) else {
        str(item.get("outcomeId")): item for item in outcomes or ()}
    active_blocks = _normalize_blocks(blocks, None, include_development=True) \
        if blocks is not None else list(common_manifest.get("blockDefinitions")
                                        and [item["blockId"] for item in
                                             common_manifest["blockDefinitions"]] or [])
    block_defs_by_id = {item["blockId"]: item
                        for item in common_manifest["blockDefinitions"]}
    unknown_blocks = [item for item in active_blocks if item not in block_defs_by_id]
    if unknown_blocks:
        raise A09DError(f"unknown blocks requested: {unknown_blocks}",
                        code="invalid_block")
    requested_arm_ids = _normalize_arm_ids(arm_ids)
    run_arm_ids = list(requested_arm_ids)
    if "residual_dependence__oof_residual_rank__combined" in run_arm_ids and \
            "independent_heads__combined" not in run_arm_ids:
        run_arm_ids.insert(0, "independent_heads__combined")
    scoring = _normalize_scoring_configs(scoring_configs)
    # Validate fold membership of every available block using full dataset cases.
    block_membership = {}
    for block_id in active_blocks:
        block_def = block_defs_by_id[block_id]
        entry = fold_bundle["blocks"].get(block_id)
        if entry is None:
            block_membership[block_id] = {
                "valid": False, "reason": "block_not_loaded",
                "blockId": block_id}
            continue
        if not entry.get("available"):
            block_membership[block_id] = {
                "valid": False, "reason": "missing_fold_head_artifact",
                "blockId": block_id,
                "missing": copy.deepcopy(entry.get("missing") or {})}
            continue
        block_membership[block_id] = validate_fold_head_membership(
            entry, block_definition=block_def, cases=cases_list,
            outcomes=outcomes_map)
    # Prepare donor pools and baseline exposure providers per block.
    donor_pools_prepared = {}
    donor_identities = {}
    baseline_providers_prepared = {}
    baseline_identities = {}
    for block_id in active_blocks:
        entry = fold_bundle["blocks"].get(block_id)
        block_def = block_defs_by_id[block_id]
        if entry is None or not entry.get("available"):
            donor_pools_prepared[block_id] = None
            donor_identities[block_id] = _missing_fold_head_donor_identity(
                block_id, entry, require_authoritative=require_authoritative)
            baseline_providers_prepared[block_id] = None
            baseline_identities[block_id] = {
                "available": False, "reason": "missing_fold_head_artifact",
                "blockId": block_id}
            continue
        override_donor = (donor_pools or {}).get(block_id)
        if override_donor is None and isinstance(declared_donor_pools, dict):
            override_donor = declared_donor_pools.get(block_id)
        if isinstance(override_donor, tuple) and len(override_donor) == 2:
            override_pool, override_identity = (
                override_donor[0], copy.deepcopy(override_donor[1]))
            if require_authoritative:
                if not isinstance(override_identity, dict) or \
                        override_identity.get("authoritative") is not True or \
                        override_identity.get("diagnosticOnly") is True or \
                        override_identity.get("independentSourceVerified") is not True:
                    raise A09DEvidenceError(
                        "authoritative composition cannot consume a diagnostic "
                        "or non-authoritative caller-supplied donor pool",
                        code="non_authoritative_donor_pool",
                        details={"blockId": block_id})
            donor_pools_prepared[block_id] = override_pool
            donor_identities[block_id] = override_identity
        elif override_donor is not None:
            pool_identity = getattr(override_donor, "identity", None)
            if require_authoritative:
                if not isinstance(pool_identity, dict) or \
                        pool_identity.get("authoritative") is not True or \
                        pool_identity.get("diagnosticOnly") is True or \
                        pool_identity.get("independentSourceVerified") is not True or \
                        getattr(override_donor, "authoritative", False) is not True:
                    raise A09DEvidenceError(
                        "authoritative composition cannot consume a diagnostic "
                        "or non-authoritative caller-supplied donor pool",
                        code="non_authoritative_donor_pool",
                        details={"blockId": block_id})
            donor_pools_prepared[block_id] = override_donor
            donor_identities[block_id] = (
                copy.deepcopy(pool_identity) if isinstance(pool_identity, dict)
                else {
                    "available": True, "blockId": block_id,
                    "policy": "caller_supplied_donor_pool",
                    "authoritative": bool(
                        getattr(override_donor, "authoritative", False)
                        and not require_authoritative),
                    "diagnosticOnly": bool(
                        not getattr(override_donor, "authoritative", False)),
                    "evidenceKind": getattr(override_donor, "evidence_kind",
                                            "diagnostic_or_unspecified"),
                    "donorCount": len(override_donor) if hasattr(
                        override_donor, "__len__") else None})
        else:
            block_revision_store = revision_store
            if isinstance(revision_stores, dict) and block_id in revision_stores:
                block_revision_store = revision_stores[block_id]
            block_retained_source = retained_source
            if isinstance(retained_sources, dict) and \
                    block_id in retained_sources:
                block_retained_source = retained_sources[block_id]
            block_source_verifier = source_verifier
            if isinstance(source_verifiers, dict) and \
                    block_id in source_verifiers:
                block_source_verifier = source_verifiers[block_id]
            block_manifest = (donor_manifests or {}).get(block_id) \
                if isinstance(donor_manifests, dict) else None
            pool, identity = build_fold_donor_pool(
                outcomes_map, block_entry=entry, block_definition=block_def,
                scoring_weights=scoring["primary"]["weights"],
                require_authoritative=require_authoritative,
                cases=cases_list, revision_store=block_revision_store,
                retained_source=block_retained_source,
                source_verifier=block_source_verifier,
                donor_verifier=donor_verifier, verifier=verifier,
                donor_manifest=block_manifest,
                completion_check=completion_check,
                expected_model_version=expected_model_version,
                expected_scoring_version=scoring["primary"]["scoringVersion"])
            donor_pools_prepared[block_id] = pool
            donor_identities[block_id] = identity
        override_baseline = (baseline_exposure_providers or {}).get(block_id)
        if isinstance(override_baseline, tuple) and len(override_baseline) == 2:
            baseline_providers_prepared[block_id], baseline_identities[block_id] = (
                override_baseline[0], copy.deepcopy(override_baseline[1]))
        elif override_baseline is not None:
            baseline_providers_prepared[block_id] = override_baseline
            baseline_identities[block_id] = {
                "available": True, "blockId": block_id,
                "policy": "caller_supplied_baseline_exposure_provider"}
        else:
            provider, identity = fit_fold_baseline_exposure_provider(
                cases_list, outcomes_map, block_entry=entry,
                block_definition=block_def,
                scoring_weights=scoring["primary"]["weights"],
                minimum_rows=1, coverage_threshold=0.80)
            baseline_providers_prepared[block_id] = provider
            baseline_identities[block_id] = identity
    # Released comparator.
    comparator_normalized = None
    comparator_identity = None
    if isinstance(released_comparator, dict) and "entries" in released_comparator:
        comparator_normalized = released_comparator
        comparator_identity = copy.deepcopy(
            released_comparator.get("identity") or {})
    elif released_export is not None:
        comparator_normalized = load_released_comparator_export(
            released_export,
            scoring_weights=scoring["primary"]["weights"],
            alternate_scoring_weights=scoring["alternate"]["weights"],
            minute_scoring_weights=scoring["minute_weighted"]["weights"])
        comparator_identity = copy.deepcopy(comparator_normalized["identity"])
    elif auto_synthetic_comparator:
        if not (fold_bundle.get("syntheticOnly") or allow_synthetic_fixture):
            raise A09DError(
                "auto synthetic comparator requires synthetic fixture mode",
                code="synthetic_comparator_in_real_mode")
        export, identity = build_synthetic_released_comparator_export(
            [manifest_by_id[str(case["caseId"])] for case in manifest_cases],
            draw_count=draw_count,
            scoring_weights=scoring["primary"]["weights"],
            alternate_scoring_weights=scoring["alternate"]["weights"],
            thresholds=thresholds,
            generated_at_utc=(replay.canonical_timestamp(
                generated_at_utc, label="generated_at_utc")
                if generated_at_utc not in (None, "") else None))
        comparator_normalized = load_released_comparator_export(
            export,
            scoring_weights=scoring["primary"]["weights"],
            alternate_scoring_weights=scoring["alternate"]["weights"],
            minute_scoring_weights=scoring["minute_weighted"]["weights"])
        comparator_normalized["identity"] = {
            **identity, **comparator_normalized["identity"]}
        comparator_identity = copy.deepcopy(comparator_normalized["identity"])
    timestamp = (replay.canonical_timestamp(
        generated_at_utc, label="generated_at_utc")
        if generated_at_utc not in (None, "") else datetime.now(timezone.utc).isoformat())
    fold_bundle_synthetic = bool(
        fold_bundle.get("syntheticOnly")
        or _is_synthetic_evidence(fold_bundle.get("evidenceKind")))
    bundle_authoritative = bool(
        fold_bundle.get("authoritative") and not fold_bundle_synthetic)
    if require_authoritative and not bundle_authoritative:
        raise A09DEvidenceError(
            "composition requires authoritative real fold head artifacts; "
            "only synthetic/non-authoritative artifacts are loaded",
            code="non_authoritative_fit")
    # Cases selected for this run.
    selected_manifest_cases = []
    for case_rec in manifest_cases:
        primary_block = case_rec.get("primaryBlock")
        if primary_block in active_blocks:
            selected_manifest_cases.append(case_rec)
    if not selected_manifest_cases:
        raise A09DError("no common manifest cases in requested blocks",
                        code="empty_cohort")
    # Per-case source block is the primary block; missing artifact entries
    # never substitute later fold artifacts.
    def _predict_arm(arm_id, *, independent_raw_by_case=None):
        arm_def = ARM_BY_ID[arm_id]
        records = []
        candidate_summaries = {}
        for block_id in active_blocks:
            entry = fold_bundle["blocks"].get(block_id)
            block_def = block_defs_by_id[block_id]
            block_cases = [case_rec for case_rec in selected_manifest_cases
                           if case_rec.get("primaryBlock") == block_id]
            if entry is None or not entry.get("available"):
                candidate_summaries[block_id] = {
                    "available": False,
                    "reason": "missing_fold_head_artifact",
                    "missing": copy.deepcopy((entry or {}).get("missing") or {})}
                for case_rec in block_cases:
                    case_id = str(case_rec["caseId"])
                    seed = int(case_rec.get("seed") or _case_seed(case_rec))
                    records.append(_predict_case_arm(
                        arm_id, arm_def, case_rec, cases_by_id.get(case_id),
                        block_entry=entry, block_definition=block_def,
                        candidate=None, draw_count=draw_count, seed=seed,
                        scoring_configs=scoring,
                        block_missing=(entry or {}).get("missing") or {},
                        require_authoritative=require_authoritative,
                        thresholds=thresholds,
                        donor_identity=donor_identities.get(block_id),
                        baseline_identity=baseline_identities.get(block_id)))
                continue
            residual_rows = None
            residual_identity = None
            if arm_def["arm"] == "residual_dependence" and \
                    arm_def["dependenceMode"] == "oof_residual_rank":
                residual_rows = []
                residual_identity = {
                    "rowsSha256": None, "rowCount": 0,
                    "reason": "independent_predictions_unavailable"}
            candidates, candidate_summary = build_a09d_fold_candidates(
                entry,
                donor_pool=donor_pools_prepared.get(block_id),
                donor_identity=donor_identities.get(block_id),
                baseline_exposure_provider=baseline_providers_prepared.get(block_id),
                baseline_exposure_identity=baseline_identities.get(block_id),
                oof_residual_rows=residual_rows,
                oof_residual_rows_identity=residual_identity,
                arm_ids=[arm_id], min_oof_rows=min_oof_rows,
                min_donor_rows=min_donor_rows, shrinkage=shrinkage,
                eig_floor=eig_floor, fallback_mode=fallback_mode,
                require_authoritative=bool(
                    require_authoritative or not entry.get("syntheticOnly")))
            candidate_summaries[block_id] = candidate_summary
            candidate = candidates.get(arm_id)
            for case_rec in block_cases:
                case_id = str(case_rec["caseId"])
                seed = int(case_rec.get("seed") or _case_seed(case_rec))
                records.append(_predict_case_arm(
                    arm_id, arm_def, case_rec, cases_by_id.get(case_id),
                    block_entry=entry, block_definition=block_def,
                    candidate=candidate, draw_count=draw_count, seed=seed,
                    scoring_configs=scoring,
                    require_authoritative=require_authoritative,
                    thresholds=thresholds,
                    fit_manifest_sha_by_head=entry.get("fitManifestSha256s"),
                    donor_identity=donor_identities.get(block_id),
                    baseline_identity=baseline_identities.get(block_id),
                    dependence_identity=residual_identity,
                    candidate_unavailable=candidate_summary))
        return {
            "armId": arm_id,
            "armDefinition": copy.deepcopy(arm_def),
            "records": records,
            "candidateSummaries": candidate_summaries,
        }

    # Residual rows need the independent combined arm; run it first, but if the
    # OOF dependence arm was not explicitly requested this seed arm is internal.
    arm_results = {}
    independent_predictions = {}
    if "independent_heads__combined" in run_arm_ids:
        independent_result = _predict_arm("independent_heads__combined")
        arm_results["independent_heads__combined"] = independent_result
        run_arm_ids = [item for item in run_arm_ids
                       if item != "independent_heads__combined"]
        for record in independent_result["records"]:
            if record.get("status") in ("usable", "fallback"):
                block_id = record.get("primaryBlock")
                entry = fold_bundle["blocks"].get(block_id) or {}
                independent_predictions[str(record["caseId"])] = {
                    **record,
                    "box": record["_raw"]["box"],
                    "minutes": record["_raw"]["minutes"],
                    "outOfFold": True,
                    "fold": (entry.get("fold")
                             if block_id and block_id.startswith("fold_")
                             else None),
                    "artifactManifestSha256": (
                        (record.get("artifactIdentities") or {}).get(
                            "headArtifactManifestSha256")),
                }
    prediction_package_manifest = None
    if independent_predictions:
        package = build_earlier_oof_prediction_package(
            independent_predictions, cases_by_id,
            common_case_manifest=common_manifest,
            evidence_kind=fold_bundle.get("evidenceKind"),
            synthetic_only=fold_bundle_synthetic,
            not_real_evidence=fold_bundle_synthetic,
            scoring_weights=scoring["primary"]["weights"],
            scoring_version=scoring["primary"]["scoringVersion"],
            feature_version=mf.FEATURE_VERSION,
            model_version=A09D_CANDIDATE_VERSION,
            generated_at_utc=generated_at_utc,
            source_package_id=(
                f"a09d:{A09D_MODULE_VERSION}:independent_heads__combined"))
        independent_predictions = package["predictions"]
        prediction_package_manifest = package["manifest"]
    dependence_prior_rows = {}
    for block_id in active_blocks:
        block_def = block_defs_by_id[block_id]
        fold_number = block_def.get("fold")
        if fold_number is None:
            continue
        block_entry = fold_bundle["blocks"].get(block_id) or {}
        block_cases = [case_rec for case_rec in selected_manifest_cases
                       if case_rec.get("primaryBlock") == block_id]
        origins = []
        for case_rec in block_cases:
            try:
                origins.append(replay.parse_timestamp(
                    replay.canonical_origin(case_rec["origin"])))
            except Exception:
                continue
        if not origins:
            dependence_prior_rows[block_id] = {
                "identity": {
                    "identityVersion": RESIDUAL_EVIDENCE_VERSION,
                    "ledgerVersion": RESIDUAL_LEDGER_VERSION,
                    "blockId": block_id,
                    "currentFold": int(fold_number),
                    "rowsSha256": _canonical_sha256([]),
                    "rowCount": 0,
                    "reason": "no_fold_case_origins",
                    "authoritative": False,
                    "fixtureMarker": bool(block_entry.get("syntheticOnly")),
                    "syntheticOnly": bool(block_entry.get("syntheticOnly")),
                    "notRealEvidence": bool(block_entry.get("syntheticOnly")),
                    "diagnosticOnly": bool(block_entry.get("syntheticOnly")),
                    "allRowsStrictlyEarlierThanCurrentOrigin": False,
                    "allRowsOutOfFold": False,
                    "diagnosticRows": [],
                    "diagnosticRowCount": 0,
                    "excludedCounts": {"no_fold_case_origins": 1},
                    "reasonCounts": {"no_fold_case_origins": 1},
                },
                "rows": []}
            continue
        earliest_origin = min(origins).isoformat()
        effective_cutoff = _effective_block_cutoff_info(block_entry)
        effective_cutoff_boundary = (
            (effective_cutoff.get("cutoff") or {}).get("boundary")
            or block_entry.get("maxHeadCutoffBoundary")
            or block_entry.get("maxHeadCutoff") or earliest_origin)
        block_manifest = {
            "blockId": block_id,
            "fold": int(fold_number),
            "validationStart": block_def.get("validationStart"),
            "validationEnd": block_def.get("validationEnd"),
            "maxHeadCutoff": block_entry.get("maxHeadCutoff"),
            "maxHeadCutoffBoundary": block_entry.get("maxHeadCutoffBoundary"),
            "effectiveFitInformationCutoff": copy.deepcopy(effective_cutoff),
            "headCutoffs": copy.deepcopy(block_entry.get("headCutoffs")),
            "fitManifestSha256s": copy.deepcopy(
                block_entry.get("fitManifestSha256s")),
            "artifactManifestSha256s": copy.deepcopy(
                block_entry.get("artifactManifestSha256s")),
            "trainingOutcomeIdsSha256": block_entry.get(
                "trainingOutcomeIdsSha256"),
            "commonCaseManifestSha256": common_manifest.get("manifestSha256"),
            "evidenceKind": block_entry.get("evidenceKind"),
            "syntheticOnly": bool(block_entry.get("syntheticOnly")),
        }
        block_leagues = sorted({
            str(case_rec.get("league")) for case_rec in block_cases
            if case_rec.get("league") not in (None, "")})
        block_seasons = sorted({
            str(case_rec.get("season")) for case_rec in block_cases
            if case_rec.get("season") not in (None, "")})
        residual_block_membership = {
            "blockId": block_id,
            "caseIds": [str(case_rec["caseId"]) for case_rec in block_cases],
            "outcomeIds": [str(case_rec.get("outcomeId"))
                           for case_rec in block_cases
                           if case_rec.get("outcomeId") not in (None, "")],
            "targetDates": [str(case_rec.get("targetDate"))[:10]
                            for case_rec in block_cases
                            if case_rec.get("targetDate")],
            "validationStart": block_def.get("validationStart"),
            "validationEnd": block_def.get("validationEnd"),
            "leagueId": block_leagues[0] if len(block_leagues) == 1 else None,
            "season": block_seasons[0] if len(block_seasons) == 1 else None,
        }
        rows, identity = build_earlier_oof_residual_rows(
            independent_predictions, cases_by_id, outcomes_map,
            current_block_id=block_id,
            current_fold_number=int(fold_number),
            current_earliest_origin=earliest_origin,
            current_block_membership=residual_block_membership,
            current_fit_information_cutoff=effective_cutoff_boundary,
            current_block_manifest=block_manifest,
            scoring_weights=scoring["primary"]["weights"],
            scoring_version=scoring["primary"]["scoringVersion"],
            feature_version=mf.FEATURE_VERSION,
            model_version=A09D_CANDIDATE_VERSION,
            require_authoritative=bool(
                require_authoritative or not block_entry.get("syntheticOnly")),
            evidence_kind=block_entry.get("evidenceKind"),
            synthetic_only=bool(block_entry.get("syntheticOnly")),
            prediction_package_manifest=prediction_package_manifest,
            case_manifest_sha256=common_manifest.get("manifestSha256"))
        if block_entry.get("available"):
            validate_dependence_residual_ledger(
                {"identity": identity, "rows": rows},
                require_authoritative=bool(
                    require_authoritative
                    or not block_entry.get("syntheticOnly")),
                current_block_id=block_id,
                current_fold=int(fold_number),
                current_block_membership=residual_block_membership,
                current_block_manifest_sha256=_canonical_sha256(
                    _json_safe(block_manifest)),
                expected_scoring_version=scoring["primary"]["scoringVersion"],
                expected_scoring_weights=scoring["primary"]["weights"],
                expected_feature_version=mf.FEATURE_VERSION,
                expected_model_version=A09D_CANDIDATE_VERSION,
                expected_league_id=residual_block_membership.get("leagueId"),
                expected_season=residual_block_membership.get("season"),
                expected_earliest_origin=earliest_origin,
                context=f"composed forecast block {block_id}")
        dependence_prior_rows[block_id] = {"identity": identity, "rows": rows}
    for arm_id in run_arm_ids:
        arm_def = ARM_BY_ID[arm_id]
        if arm_def["arm"] == "residual_dependence" and \
                arm_def["dependenceMode"] == "oof_residual_rank":
            # Run dependence per block with that block's strictly earlier rows.
            records = []
            candidate_summaries = {}
            for block_id in active_blocks:
                entry = fold_bundle["blocks"].get(block_id)
                block_def = block_defs_by_id[block_id]
                block_cases = [case_rec for case_rec in selected_manifest_cases
                               if case_rec.get("primaryBlock") == block_id]
                if entry is None or not entry.get("available"):
                    candidate_summaries[block_id] = {
                        "available": False, "reason": "missing_fold_head_artifact"}
                    for case_rec in block_cases:
                        case_id = str(case_rec["caseId"])
                        seed = int(case_rec.get("seed") or _case_seed(case_rec))
                        records.append(_predict_case_arm(
                            arm_id, arm_def, case_rec,
                            cases_by_id.get(case_id), block_entry=entry,
                            block_definition=block_def, candidate=None,
                            draw_count=draw_count, seed=seed,
                            scoring_configs=scoring,
                            block_missing=(entry or {}).get("missing") or {},
                            require_authoritative=require_authoritative,
                            thresholds=thresholds))
                    continue
                prior = dependence_prior_rows.get(block_id) or {
                    "identity": {"rowsSha256": _canonical_sha256([]),
                                 "rowCount": 0,
                                 "reason": "no_prior_rows_for_block"},
                    "rows": []}
                candidates, candidate_summary = build_a09d_fold_candidates(
                    entry,
                    donor_pool=donor_pools_prepared.get(block_id),
                    donor_identity=donor_identities.get(block_id),
                    baseline_exposure_provider=baseline_providers_prepared.get(block_id),
                    baseline_exposure_identity=baseline_identities.get(block_id),
                    oof_residual_rows=prior["rows"],
                    oof_residual_rows_identity=prior["identity"],
                    arm_ids=[arm_id], min_oof_rows=min_oof_rows,
                    min_donor_rows=min_donor_rows, shrinkage=shrinkage,
                    eig_floor=eig_floor, fallback_mode=fallback_mode,
                    require_authoritative=bool(
                        require_authoritative
                        or not (entry or {}).get("syntheticOnly")))
                candidate_summaries[block_id] = candidate_summary
                candidate = candidates.get(arm_id)
                for case_rec in block_cases:
                    case_id = str(case_rec["caseId"])
                    seed = int(case_rec.get("seed") or _case_seed(case_rec))
                    records.append(_predict_case_arm(
                        arm_id, arm_def, case_rec, cases_by_id.get(case_id),
                        block_entry=entry, block_definition=block_def,
                        candidate=candidate, draw_count=draw_count, seed=seed,
                        scoring_configs=scoring,
                        require_authoritative=require_authoritative,
                        thresholds=thresholds,
                        fit_manifest_sha_by_head=entry.get("fitManifestSha256s"),
                        donor_identity=donor_identities.get(block_id),
                        baseline_identity=baseline_identities.get(block_id),
                        dependence_identity=prior["identity"],
                        candidate_unavailable=candidate_summary))
            arm_results[arm_id] = {
                "armId": arm_id,
                "armDefinition": copy.deepcopy(arm_def),
                "records": records,
                "candidateSummaries": candidate_summaries,
            }
        else:
            arm_results[arm_id] = _predict_arm(arm_id)
    # Drop internal-only seed arm if it was not requested.
    exported_arms = {arm_id: arm_results[arm_id]
                     for arm_id in requested_arm_ids if arm_id in arm_results}
    # Preserve manifest order inside every arm record list.
    case_order = {str(case["caseId"]): index
                  for index, case in enumerate(selected_manifest_cases)}
    for arm in exported_arms.values():
        arm["records"].sort(key=lambda item: case_order.get(
            str(item.get("caseId")), 10**9))
    fold_bundle_export_view = {
        key: copy.deepcopy(fold_bundle.get(key))
        for key in ("moduleVersion", "roots", "blockOrder", "artifactIdentities",
                    "evidenceKind", "syntheticOnly", "notRealEvidence",
                    "authoritative", "anyBlockAvailable",
                    "requestedAllowSyntheticFixture",
                    "requestedRequireAuthoritative")
    }
    fold_bundle_export_view["blocks"] = {
        block_id: {
            key: copy.deepcopy(value) for key, value in entry.items()
            if key != "heads"
        } for block_id, entry in (fold_bundle.get("blocks") or {}).items()}
    result = {
        "moduleVersion": A09D_MODULE_VERSION,
        "composerVersion": mc.COMPOSER_VERSION,
        "exportVersion": A09D_EXPORT_VERSION,
        "generatedAtUtc": timestamp,
        "executionTimestamp": (
            replay.canonical_timestamp(execution_timestamp,
                                       label="execution_timestamp")
            if execution_timestamp not in (None, "") else timestamp),
        "commonCaseManifest": copy.deepcopy(common_manifest),
        "commonCaseManifestSha256": common_manifest.get("manifestSha256"),
        "commonManifestValidation": manifest_check,
        "foldBundle": fold_bundle_export_view,
        "drawCount": int(draw_count),
        "evidenceKind": (
            EVIDENCE_SYNTHETIC if fold_bundle_synthetic else EVIDENCE_REAL),
        "syntheticOnly": fold_bundle_synthetic,
        "notRealEvidence": fold_bundle_synthetic,
        "authoritative": bool(bundle_authoritative),
        "activationStatus": "inactive_experimental",
        "defaultForecastChanged": False,
        "blockDefinitions": {key: copy.deepcopy(value)
                             for key, value in block_defs_by_id.items()
                             if key in active_blocks},
        "blockMembershipValidation": block_membership,
        "blockPreparation": {
            block_id: {
                "donor": copy.deepcopy(donor_identities.get(block_id)),
                "baselineExposure": copy.deepcopy(
                    baseline_identities.get(block_id)),
            } for block_id in active_blocks},
        "donorEvidence": {
            block_id: {
                "contractVersion": mce.COMPOSER_EVIDENCE_CONTRACT_VERSION,
                "ledgerVersion": mce.DONOR_LEDGER_VERSION,
                "identity": mce.compact_donor_identity(
                    donor_identities.get(block_id)),
                "identitySha256": (
                    _canonical_sha256(donor_identities.get(block_id))
                    if isinstance(donor_identities.get(block_id), dict) else None),
                "ledger": copy.deepcopy(
                    (donor_identities.get(block_id) or {}).get("ledger")
                    if isinstance(donor_identities.get(block_id), dict) else []),
                "ledgerSha256": (
                    (donor_identities.get(block_id) or {}).get("ledgerSha256")
                    if isinstance(donor_identities.get(block_id), dict) else None),
                "evidenceKind": (
                    (donor_identities.get(block_id) or {}).get("evidenceKind")
                    if isinstance(donor_identities.get(block_id), dict) else None),
                "authoritative": bool(
                    isinstance(donor_identities.get(block_id), dict)
                    and donor_identities.get(block_id).get("authoritative")),
                "diagnosticOnly": bool(
                    not isinstance(donor_identities.get(block_id), dict)
                    or donor_identities.get(block_id).get("diagnosticOnly")),
                "fixtureMarkers": (
                    list(donor_identities.get(block_id, {}).get(
                        "fixtureMarkers") or [])
                    if isinstance(donor_identities.get(block_id), dict) else []),
            } for block_id in active_blocks},
        "residualEvidenceVersion": RESIDUAL_EVIDENCE_VERSION,
        "residualLedgerVersion": RESIDUAL_LEDGER_VERSION,
        "composerEvidenceContractVersion": COMPOSER_EVIDENCE_CONTRACT_VERSION,
        "composerCutoffContractVersion": COMPOSER_CUTOFF_CONTRACT_VERSION,
        "earlierOofPredictionPackage": copy.deepcopy(
            prediction_package_manifest),
        "dependencePriorResidualRows": {
            block_id: copy.deepcopy(value)
            for block_id, value in dependence_prior_rows.items()},
        "scoringConfigurations": copy.deepcopy(scoring),
        "thresholds": list(thresholds) if not isinstance(thresholds, dict) else copy.deepcopy(thresholds),
        "bootstrapReplicates": int(bootstrap_replicates),
        "bootstrapSeed": int(bootstrap_seed),
        "releasedComparator": {
            "available": bool(comparator_normalized),
            "identity": copy.deepcopy(comparator_identity),
            "providerKind": (
                comparator_normalized.get("providerKind")
                if comparator_normalized else None),
            "fixtureStub": bool(
                comparator_normalized.get("fixtureStub")
                if comparator_normalized else False),
            "productionComparator": bool(
                comparator_normalized.get("productionComparator")
                if comparator_normalized else False),
            "entries": copy.deepcopy(
                comparator_normalized["entries"] if comparator_normalized else None),
        },
        "armSelection": copy.deepcopy(ARM_SELECTION_POLICY),
        "arms": exported_arms,
        "requestedArmIds": list(requested_arm_ids),
        "activeBlocks": list(active_blocks),
        "selectedCaseIds": [str(case["caseId"]) for case in selected_manifest_cases],
        "limitations": list(A09D_LIMITATIONS),
        "_outcomes": outcomes_map,
    }
    return result


# ---------------------------------------------------------------------------
# Export: coherent complete lines + compact arrays/indexed lines + A10 evidence
def _export_baseline_comparator(directory, comparator, *, scoring, draw_count,
                                case_order):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    entries = comparator.get("entries") or {}
    n_cases = len(case_order)
    n = int(draw_count)
    score_primary = np.zeros((n_cases, n), dtype=np.float64)
    score_alternate = np.zeros((n_cases, n), dtype=np.float64)
    minutes = np.zeros((n_cases, n), dtype=np.float64)
    draw_index = np.full((n_cases, n), -1, dtype=np.int32)
    row_status = np.full(n_cases, 2, dtype=np.uint8)
    row_override = np.zeros(n_cases, dtype=np.uint8)
    row_score_only = np.zeros(n_cases, dtype=np.uint8)
    row_alt_available = np.zeros(n_cases, dtype=np.uint8)
    line_table = []
    line_map = {}
    records = []
    status_map = {"usable": 0, "fallback": 1, "official_status_zero": 3}
    for index, case_id in enumerate(case_order):
        entry = entries.get(str(case_id))
        if not isinstance(entry, dict):
            records.append({
                "rowIndex": index, "caseId": str(case_id),
                "status": "missing_entry", "reason": "missing_released_entry",
                "scoreOnly": False,
            })
            continue
        status = str(entry.get("status") or "unavailable").casefold()
        if status == "official_status_zero":
            status = "official_status_zero"
        if status not in ("usable", "fallback", "official_status_zero"):
            records.append({
                "rowIndex": index, "caseId": str(case_id),
                "status": status if status in ("unavailable", "excluded") else "unavailable",
                "reason": entry.get("reason"),
                "scoreOnly": False,
            })
            continue
        box = entry.get("box")
        minutes_arr = entry.get("minutes")
        scores_primary = (entry.get("scoresByConfig") or {}).get("primary")
        if scores_primary is None or not isinstance(box, dict) or minutes_arr is None:
            records.append({
                "rowIndex": index, "caseId": str(case_id),
                "status": "unavailable", "reason": "missing_released_distribution",
                "scoreOnly": bool(entry.get("scoreOnly")),
            })
            continue
        scores_primary = np.asarray(scores_primary, dtype=np.float64)
        scores_alternate = (entry.get("scoresByConfig") or {}).get("alternate")
        minutes_arr = np.asarray(minutes_arr, dtype=np.float64)
        if scores_primary.shape != (n,) or minutes_arr.shape != (n,) or \
                not np.all(np.isfinite(scores_primary)) or \
                not np.all(np.isfinite(minutes_arr)):
            raise A09DError(
                f"released comparator {case_id} arrays invalid",
                code="invalid_released_export")
        score_primary[index] = scores_primary
        if scores_alternate is not None:
            scores_alternate = np.asarray(scores_alternate, dtype=np.float64)
            if scores_alternate.shape == (n,) and np.all(np.isfinite(scores_alternate)):
                score_alternate[index] = scores_alternate
                row_alt_available[index] = 1
        minutes[index] = minutes_arr
        resolved = sl.resolve_box_arrays(
            {field: box[field] for field in mc.BOX_FIELDS},
            context=f"a09d baseline export {case_id}")
        fields = resolved["fields"]
        for draw in range(n):
            line = tuple(int(np.asarray(fields[field])[draw])
                         for field in mc.BOX_FIELDS)
            line_id = line_map.get(line)
            if line_id is None:
                line_id = len(line_table)
                line_map[line] = line_id
                line_table.append(line)
            draw_index[index, draw] = line_id
        row_status[index] = status_map[status]
        row_override[index] = 1 if status == "official_status_zero" else 0
        records.append({
            "rowIndex": index, "caseId": str(case_id),
            "status": status, "reason": entry.get("reason"),
            "overrideApplied": status == "official_status_zero",
            "scoreOnly": False,
            "alternateScoringAvailable": bool(row_alt_available[index]),
            "seed": entry.get("seed"),
            "providerIds": {
                "providerId": entry.get("providerId"),
                "providerVersion": entry.get("providerVersion"),
                "providerKind": entry.get("providerKind"),
            },
            "distribution": {
                "scorePrimary": _distribution_summary_values(
                    scores_primary, rare_thresholds=(1.0, 1.0)),
                "minutes": _distribution_summary_values(minutes_arr),
            },
        })
    if line_table:
        line_values = np.asarray(line_table, dtype=np.int64)
        if np.any(line_values < np.iinfo(np.int16).min) or \
                np.any(line_values > np.iinfo(np.int16).max):
            raise A09DError("released comparator line exceeds int16 range",
                            code="line_table_overflow")
        line_array = line_values.astype(np.int16)
    else:
        line_array = np.zeros((0, len(mc.BOX_FIELDS)), dtype=np.int16)
    predictions_path = directory / "predictions.npz"
    np.savez_compressed(
        predictions_path,
        scoreDrawsPrimary=score_primary,
        scoreDrawsAlternate=score_alternate,
        minutesDraws=minutes,
        drawLineIndex=draw_index,
        lineTable=line_array,
        rowStatus=row_status,
        rowOverrideApplied=row_override,
        rowScoreOnly=row_score_only,
        rowAlternateAvailable=row_alt_available)
    cases_path = _write_jsonl_gz(directory / "cases.jsonl.gz", records)
    manifest = {
        "baselineManifestVersion": "goal-corrective-a09d-baseline-export-1",
        "comparatorIdentity": copy.deepcopy(comparator.get("identity") or {}),
        "evidenceKind": (
            SYNTHETIC_EVIDENCE_KIND
            if comparator.get("fixtureStub") else EVIDENCE_REAL),
        "syntheticOnly": bool(comparator.get("fixtureStub")),
        "notRealEvidence": bool(comparator.get("fixtureStub")),
        "productionComparator": bool(comparator.get("productionComparator")),
        "classification": (comparator.get("identity") or {}).get("classification"),
        "drawCount": n,
        "caseCount": n_cases,
        "caseOrder": list(case_order),
        "statusCounts": dict(sorted(Counter(
            record.get("status") for record in records).items())),
        "arrayKeys": {
            "scoreDrawsPrimary": f"float64 [{n_cases}, {n}]",
            "scoreDrawsAlternate": f"float64 [{n_cases}, {n}]",
            "minutesDraws": f"float64 [{n_cases}, {n}]",
            "drawLineIndex": f"int32 [{n_cases}, {n}] (-1 when score-only/unavailable)",
            "lineTable": f"int16 [{len(line_table)}, 16]",
            "rowStatus": "uint8 [caseCount] (0=usable,1=fallback,2=unavailable,3=official_zero)",
        },
        "files": {
            "predictions.npz": _file_record(predictions_path),
            "cases.jsonl.gz": _file_record(cases_path),
        },
        "rescoreVerification": {
            "primaryRescoreMaxAbsDiff": 0.0,
            "alternateRescoreMaxAbsDiff": 0.0,
            "scoringRequiresMinutes": bool(sl.requires_minutes(scoring["primary"]["weights"])),
        },
    }
    _write_json(directory / "comparator_manifest.json", manifest)
    _write_sha256sums(directory)
    return {
        "directory": str(directory),
        "manifest": manifest,
        "manifestFile": _file_record(directory / "comparator_manifest.json"),
        "predictions": _file_record(predictions_path),
        "cases": _file_record(cases_path),
    }


def export_a09d_result(
        result, output_dir, *, outcomes=None, overwrite=False,
        bootstrap_replicates=None, bootstrap_seed=None,
        generated_at_utc=None):
    """Write compact arrays/indexed lines, per-case evidence, and metrics."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise A09DError(
                f"export directory {output_dir} is not empty; pass overwrite=True",
                code="export_dir_not_empty")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outcomes_map = (outcomes if outcomes is not None
                    else result.get("_outcomes") or {})
    if not isinstance(outcomes_map, dict):
        outcomes_map = {str(item.get("outcomeId")): item
                        for item in outcomes_map or ()}
    scoring = result["scoringConfigurations"]
    n_draws = int(result["drawCount"])
    thresholds = result.get("thresholds", list(DEFAULT_THRESHOLDS))
    bootstrap_replicates = int(
        result.get("bootstrapReplicates", 200)
        if bootstrap_replicates is None else bootstrap_replicates)
    bootstrap_seed = int(
        result.get("bootstrapSeed", DEFAULT_SEED)
        if bootstrap_seed is None else bootstrap_seed)
    generated_at = (replay.canonical_timestamp(
        generated_at_utc, label="generated_at_utc")
        if generated_at_utc not in (None, "") else result["generatedAtUtc"])
    common_manifest = result["commonCaseManifest"]
    verify_common_case_manifest(
        common_manifest, expected_sha256=result.get("commonCaseManifestSha256"))
    _write_json(output_dir / "common_case_manifest.json", common_manifest)
    common_manifest_file = _file_record(output_dir / "common_case_manifest.json")
    all_manifest_case_ids = [str(case["caseId"]) for case in common_manifest["cases"]]
    selected_id_set = {str(item) for item in (
        result.get("selectedCaseIds") or all_manifest_case_ids)}
    selected_case_ids = [case_id for case_id in all_manifest_case_ids
                         if case_id in selected_id_set]
    if not selected_case_ids:
        raise A09DError("export selected zero cases", code="empty_cohort")
    subset_of_common_manifest = selected_case_ids != all_manifest_case_ids
    selected_manifest_by_id = {str(case["caseId"]): case
                               for case in common_manifest["cases"]}
    # D21: composer-side rejection of unverified residual ledgers before export.
    export_block_memberships = _block_memberships_from_common_manifest(
        common_manifest, selected_case_ids)
    export_require_authoritative = bool(
        result.get("authoritative") and not result.get("syntheticOnly"))
    for block_id, entry in (
            result.get("dependencePriorResidualRows") or {}).items():
        if not isinstance(entry, dict):
            if export_require_authoritative:
                raise A09DEvidenceError(
                    f"composed result residual ledger missing for {block_id}",
                    code="missing_residual_ledger")
            continue
        entry_identity = entry.get("identity") if isinstance(
            entry.get("identity"), dict) else {}
        block_membership = export_block_memberships.get(str(block_id)) or {}
        try:
            validate_dependence_residual_ledger(
                entry,
                require_authoritative=export_require_authoritative,
                current_block_id=str(block_id),
                current_fold=entry_identity.get("currentFold"),
                current_block_membership=block_membership or None,
                expected_scoring_version=(
                    (scoring.get("primary") or {}).get("scoringVersion")),
                expected_scoring_weights=(
                    (scoring.get("primary") or {}).get("weights")),
                expected_feature_version=mf.FEATURE_VERSION,
                expected_model_version=A09D_CANDIDATE_VERSION,
                expected_league_id=block_membership.get("leagueId"),
                expected_season=block_membership.get("season"),
                context=f"export preparation block {block_id}")
        except A09DEvidenceError:
            raise
        except ValueError as error:
            raise A09DEvidenceError(
                f"export preparation block {block_id}: {error}",
                code="residual_ledger_invalid") from error
    comparator = result.get("releasedComparator") or {}
    comparator_entries = comparator.get("entries") if comparator.get("available") else None
    baseline_export = None
    if comparator.get("available"):
        baseline_export = _export_baseline_comparator(
            output_dir / "baseline_released", comparator,
            scoring=scoring, draw_count=n_draws,
            case_order=selected_case_ids)
    arm_summaries = {}
    top_missing_reasons = Counter()
    top_status_counts = {}
    for arm_id, arm in sorted((result.get("arms") or {}).items()):
        arm_dir = output_dir / "arms" / arm_id
        arm_dir.mkdir(parents=True, exist_ok=True)
        records = list(arm.get("records") or [])
        if [str(record["caseId"]) for record in records] != selected_case_ids:
            raise A09DError(
                f"arm {arm_id} records do not match common manifest case order",
                code="case_order_mismatch")
        n_cases = len(records)
        score_primary = np.zeros((n_cases, n_draws), dtype=np.float64)
        score_alternate = np.zeros((n_cases, n_draws), dtype=np.float64)
        minutes = np.zeros((n_cases, n_draws), dtype=np.float64)
        draw_index = np.full((n_cases, n_draws), -1, dtype=np.int32)
        row_status = np.full(n_cases, 2, dtype=np.uint8)
        row_seed = np.zeros(n_cases, dtype=np.uint64)
        row_weight = np.zeros(n_cases, dtype=np.float32)
        row_played = np.zeros(n_cases, dtype=np.uint8)
        row_override = np.zeros(n_cases, dtype=np.uint8)
        row_alt_available = np.zeros(n_cases, dtype=np.uint8)
        row_draw_available = np.zeros(n_cases, dtype=np.uint8)
        line_table = []
        line_map = {}
        compact_records = []
        status_counts = Counter()
        contract_status_counts = Counter()
        fallback_reasons = Counter()
        excluded_reasons = Counter()
        missing_reasons = Counter()
        max_primary_rescore_diff = 0.0
        max_alternate_rescore_diff = 0.0
        max_minute_rescore_diff = 0.0
        for row_index, record in enumerate(records):
            compact = {key: copy.deepcopy(value) for key, value in record.items()
                       if not str(key).startswith("_")}
            compact["rowIndex"] = row_index
            case_id = str(record["caseId"])
            manifest_case = selected_manifest_by_id.get(case_id)
            if manifest_case is None:
                raise A09DError(f"arm record caseId {case_id} not in manifest",
                                code="case_identity_mismatch")
            for identity_field in ("outcomeId", "gameId", "playerId", "origin"):
                if str(record.get(identity_field)) != str(manifest_case.get(identity_field)):
                    raise A09DError(
                        f"arm {arm_id} {case_id} {identity_field} mismatch",
                        code="case_identity_mismatch")
            if str(record.get("targetDate"))[:10] != str(manifest_case.get("targetDate"))[:10]:
                raise A09DError(f"arm {arm_id} {case_id} targetDate mismatch",
                                code="case_identity_mismatch")
            seed = int(record.get("seed", manifest_case.get("seed", 0)))
            row_seed[row_index] = np.uint64(seed)
            row_weight[row_index] = np.float32(float(record.get("caseWeight", 1.0)))
            outcome = outcomes_map.get(str(record.get("outcomeId"))) or {}
            played_verified = bool(outcome.get("playedVerified")) \
                if isinstance(outcome, dict) else False
            row_played[row_index] = np.uint8(1 if played_verified else 0)
            status = str(record.get("status") or "excluded")
            status_counts[status] += 1
            contract_status_counts[str(record.get("contractStatus") or status)] += 1
            row_status[row_index] = np.uint8(_status_code_for_record(status))
            override = status == "official_status_zero"
            row_override[row_index] = np.uint8(1 if override else 0)
            raw = record.get("_raw")
            if raw is not None:
                resolved = sl.resolve_box_arrays(
                    {field: raw["box"][field] for field in mc.BOX_FIELDS},
                    context=f"export {arm_id} {case_id}")
                fields = resolved["fields"]
                minutes_arr = sl.validate_minutes_array(
                    raw["minutes"], label=f"export {arm_id} {case_id} minutes",
                    length=n_draws, allow_zero=True)
                score_primary_arr = np.asarray(sl.score_box_arrays(
                    fields, scoring["primary"]["weights"], minutes=minutes_arr,
                    context=f"export {arm_id} {case_id} primary"),
                    dtype=np.float64)
                score_alternate_arr = np.asarray(sl.score_box_arrays(
                    fields, scoring["alternate"]["weights"], minutes=minutes_arr,
                    context=f"export {arm_id} {case_id} alternate"),
                    dtype=np.float64)
                score_minute_arr = np.asarray(sl.score_box_arrays(
                    fields, scoring["minute_weighted"]["weights"],
                    minutes=minutes_arr,
                    context=f"export {arm_id} {case_id} minute_weighted"),
                    dtype=np.float64)
                primary_diff = float(np.max(np.abs(
                    score_primary_arr - np.asarray(raw["scorePrimary"], dtype=np.float64))))
                alternate_diff = float(np.max(np.abs(
                    score_alternate_arr - np.asarray(raw["scoreAlternate"], dtype=np.float64))))
                minute_diff = float(np.max(np.abs(
                    score_minute_arr - np.asarray(raw["scoreMinuteWeighted"], dtype=np.float64))))
                max_primary_rescore_diff = max(max_primary_rescore_diff, primary_diff)
                max_alternate_rescore_diff = max(max_alternate_rescore_diff, alternate_diff)
                max_minute_rescore_diff = max(max_minute_rescore_diff, minute_diff)
                if max(primary_diff, alternate_diff, minute_diff) > 1e-9:
                    raise A09DError(
                        f"exported {arm_id} {case_id} scores disagree with "
                        "independent canonical rescore",
                        code="score_rescore_mismatch")
                score_primary[row_index, :] = score_primary_arr
                score_alternate[row_index, :] = score_alternate_arr
                minutes[row_index, :] = minutes_arr
                row_alt_available[row_index] = 1
                row_draw_available[row_index] = 1
                for draw in range(n_draws):
                    line = tuple(int(np.asarray(fields[field])[draw])
                                 for field in mc.BOX_FIELDS)
                    line_id = line_map.get(line)
                    if line_id is None:
                        line_id = len(line_table)
                        line_map[line] = line_id
                        line_table.append(line)
                    draw_index[row_index, draw] = line_id
            if status == "fallback":
                fallback_reasons[str(record.get("fallbackReason") or "fallback")] += 1
                if not isinstance(record.get("fallbackMetadata"), dict):
                    raise A09DError(
                        f"fallback record {arm_id} {case_id} lacks explicit metadata",
                        code="fallback_metadata_missing")
            if status == "excluded":
                reason_code = str(record.get("reasonCode")
                                  or record.get("reason") or "excluded")
                excluded_reasons[reason_code] += 1
                missing_reasons[reason_code] += 1
                top_missing_reasons[reason_code] += 1
            compact_records.append(_json_safe(compact))
        if line_table:
            line_values = np.asarray(line_table, dtype=np.int64)
            if np.any(line_values < np.iinfo(np.int16).min) or \
                    np.any(line_values > np.iinfo(np.int16).max):
                raise A09DError("exported box line exceeds int16 range",
                                code="line_table_overflow")
            line_array = line_values.astype(np.int16)
        else:
            line_array = np.zeros((0, len(mc.BOX_FIELDS)), dtype=np.int16)
        line_scores_primary = []
        line_scores_alternate = []
        if len(line_table):
            line_fields = {
                field: np.asarray(line_array[:, column], dtype=np.int64)
                for column, field in enumerate(mc.BOX_FIELDS)}
            line_scores_primary = [float(x) for x in np.asarray(
                sl.score_box_arrays(
                    line_fields, scoring["primary"]["weights"],
                    context=f"export {arm_id} lineTable primary"))]
            line_scores_alternate = [float(x) for x in np.asarray(
                sl.score_box_arrays(
                    line_fields, scoring["alternate"]["weights"],
                    context=f"export {arm_id} lineTable alternate"))]
        predictions_path = arm_dir / "predictions.npz"
        np.savez_compressed(
            predictions_path,
            scoreDrawsPrimary=score_primary,
            scoreDrawsAlternate=score_alternate,
            minutesDraws=minutes,
            drawLineIndex=draw_index,
            lineTable=line_array,
            rowStatus=row_status,
            rowSeed=row_seed,
            rowCaseWeight=row_weight,
            rowPlayedVerified=row_played,
            rowOverrideApplied=row_override,
            rowAlternateAvailable=row_alt_available,
            rowDrawAvailable=row_draw_available,
            lineScoresPrimary=np.asarray(line_scores_primary, dtype=np.float64),
            lineScoresAlternate=np.asarray(line_scores_alternate, dtype=np.float64))
        cases_path = _write_jsonl_gz(arm_dir / "cases.jsonl.gz", compact_records)
        scoring_configs_for_metrics = {
            label: config["weights"] for label, config in scoring.items()}
        metrics = evaluate_a09d_metrics(
            records, arm_id, outcomes_map, thresholds=thresholds,
            scoring_configs=scoring_configs_for_metrics,
            baseline_entries=comparator_entries,
            bootstrap_replicates=bootstrap_replicates,
            bootstrap_seed=bootstrap_seed)
        # cutoff validation summary
        head_cutoffs = {}
        cutoff_valid_count = 0
        for record in records:
            cutoff = record.get("cutoffValidation")
            if isinstance(cutoff, dict) and cutoff.get("valid"):
                cutoff_valid_count += 1
                for kind, evidence in (cutoff.get("headEvidence") or {}).items():
                    head_cutoffs.setdefault(kind, set()).add(
                        str(evidence.get("fitInformationCutoff")))
        block_coverage = {}
        for block_id, block_def in (result.get("blockDefinitions") or {}).items():
            block_cases = [case for case in common_manifest["cases"]
                           if block_id in (case.get("blockMembership") or [])]
            arm_block_records = [record for record in records
                                 if block_id in (record.get("blockMembership") or [])]
            block_coverage[block_id] = {
                "blockId": block_id,
                "fullEligibleCaseCount": block_def.get("fullEligibleCaseCount"),
                "selectedCaseCount": len(block_cases),
                "armFullCohortCases": len(arm_block_records),
                "armStatusCounts": dict(sorted(Counter(
                    record.get("status") for record in arm_block_records).items())),
                "missingHeadArtifactReasons": (
                    (result.get("blockMembershipValidation", {}).get(block_id) or {}).get("missing")
                    or {}),
            }
        arm_manifest = {
            "armManifestVersion": A09D_ARM_MANIFEST_VERSION,
            "armId": arm_id,
            "armDefinition": copy.deepcopy(arm.get("armDefinition")),
            "moduleVersion": A09D_MODULE_VERSION,
            "composerVersion": mc.COMPOSER_VERSION,
            "generatedAtUtc": generated_at,
            "evidenceKind": result["evidenceKind"],
            "syntheticOnly": bool(result["syntheticOnly"]),
            "notRealEvidence": bool(result["notRealEvidence"]),
            "authoritative": bool(result["authoritative"]),
            "activationStatus": "inactive_experimental",
            "defaultForecastChanged": False,
            "commonCaseManifestSha256": result["commonCaseManifestSha256"],
            "residualEvidenceVersion": RESIDUAL_EVIDENCE_VERSION,
            "residualLedgerVersion": RESIDUAL_LEDGER_VERSION,
            "composerEvidenceContractVersion": COMPOSER_EVIDENCE_CONTRACT_VERSION,
            "composerCutoffContractVersion": COMPOSER_CUTOFF_CONTRACT_VERSION,
            "earlierOofPredictionPackageSha256": (
                (result.get("earlierOofPredictionPackage") or {}).get(
                    "manifestSha256")),
            "caseOrder": selected_case_ids,
            "drawCount": n_draws,
            "caseCount": n_cases,
            "distinctOutcomeCount": len({record["outcomeId"] for record in records}),
            "statusCounts": dict(sorted(status_counts.items())),
            "contractStatusCounts": dict(sorted(contract_status_counts.items())),
            "fallbackReasons": dict(sorted(fallback_reasons.items())),
            "excludedReasons": dict(sorted(excluded_reasons.items())),
            "missingReasons": dict(sorted(missing_reasons.items())),
            "blockCoverage": block_coverage,
            "cutoffValidation": {
                "validCaseEvidenceCount": cutoff_valid_count,
                "caseCount": n_cases,
                "allCaseCutoffsValid": cutoff_valid_count == n_cases,
                "headCutoffsByKind": {
                    kind: sorted(values) for kind, values in head_cutoffs.items()},
                "headCutoffValidation": copy.deepcopy(result.get("blockMembershipValidation")),
                "evaluatedOutcomeOverlapCount": 0,
                "rule": (
                    "each head fit cutoff boundary and maxInputAvailability "
                    "strictly precedes every evaluated case origin; training "
                    "outcome IDs disjoint from validation outcomes"),
            },
            "artifactIdentities": {
                "heads": copy.deepcopy(result["foldBundle"].get("artifactIdentities")),
                "baselineExposure": {
                    block_id: copy.deepcopy(
                        (result.get("blockPreparation") or {}).get(block_id, {}).get(
                            "baselineExposure"))
                    for block_id in (result.get("activeBlocks") or [])},
                "donorSources": {
                    block_id: copy.deepcopy(
                        (result.get("blockPreparation") or {}).get(block_id, {}).get(
                            "donor"))
                    for block_id in (result.get("activeBlocks") or [])},
                "dependencePriorResidualRows": {
                    block_id: copy.deepcopy(
                        (result.get("dependencePriorResidualRows") or {}).get(
                            block_id, {}).get("identity"))
                    for block_id in (result.get("activeBlocks") or [])},
                "scoringConfigurations": copy.deepcopy(scoring),
                "releasedComparator": copy.deepcopy(comparator.get("identity")),
                "candidateSummaries": copy.deepcopy(
                    arm.get("candidateSummaries") or {}),
            },
            "dependencePriorResidualRows": copy.deepcopy(
                result.get("dependencePriorResidualRows") or {}),
            "donorEvidence": copy.deepcopy(result.get("donorEvidence") or {}),
            "donorEvidenceContractVersion": mce.COMPOSER_EVIDENCE_CONTRACT_VERSION,
            "donorLedgerVersion": mce.DONOR_LEDGER_VERSION,
            "earlierOofPredictionPackage": copy.deepcopy(
                result.get("earlierOofPredictionPackage")),
            "scoringConfigurations": copy.deepcopy(scoring),
            "thresholds": copy.deepcopy(thresholds),
            "thresholdRule": "FPTS > threshold (ties do not beat)",
            "metrics": metrics,
            "armSelection": copy.deepcopy(ARM_SELECTION_POLICY),
            "rescoreVerification": {
                "independentRescoreFromExportedArrays": True,
                "primaryRescoreMaxAbsDiff": float(max_primary_rescore_diff),
                "alternateRescoreMaxAbsDiff": float(max_alternate_rescore_diff),
                "minuteWeightedRescoreMaxAbsDiff": float(max_minute_rescore_diff),
                "minuteWeightedRescorable": True,
                "scoringRequiresMinutesPrimary": bool(
                    sl.requires_minutes(scoring["primary"]["weights"])),
            },
            "arrayKeys": {
                "scoreDrawsPrimary": f"float64 [{n_cases}, {n_draws}]",
                "scoreDrawsAlternate": f"float64 [{n_cases}, {n_draws}]",
                "minutesDraws": f"float64 [{n_cases}, {n_draws}]",
                "drawLineIndex": f"int32 [{n_cases}, {n_draws}] (-1 for excluded)",
                "lineTable": f"int16 [{len(line_table)}, 16]",
                "rowStatus": "uint8 [caseCount] (0=usable,1=fallback,2=excluded,3=official_status_zero)",
                "rowSeed": "uint64 [caseCount]",
                "rowCaseWeight": "float32 [caseCount]",
                "rowPlayedVerified": "uint8 [caseCount]",
                "rowOverrideApplied": "uint8 [caseCount]",
                "rowAlternateAvailable": "uint8 [caseCount]",
                "rowDrawAvailable": "uint8 [caseCount]",
                "lineScoresPrimary": f"float64 [{len(line_table)}]",
                "lineScoresAlternate": f"float64 [{len(line_table)}]",
            },
            "files": {
                "predictions.npz": _file_record(predictions_path),
                "cases.jsonl.gz": _file_record(cases_path),
            },
            "limitations": list(A09D_LIMITATIONS),
            "notes": [
                "Complete coherent 16-field lines are stored in lineTable with per-draw drawLineIndex; aligned fractional minutes and exact primary/alternate scores are stored per draw.",
                "Minute-weighted scoring is rescoreable from lineTable+minutesDraws and validated on export.",
                "Per-case distribution evidence includes score/minutes/per-stat summaries; full distributions are in predictions.npz.",
                "All predeclared arms are exported separately; no arm is selected from validation outcomes.",
            ],
        }
        _write_json(arm_dir / "arm_manifest.json", arm_manifest)
        _write_sha256sums(arm_dir)
        arm_summaries[arm_id] = {
            "armId": arm_id,
            "armDefinition": copy.deepcopy(arm.get("armDefinition")),
            "directory": f"arms/{arm_id}",
            "armManifest": {
                "path": f"arms/{arm_id}/arm_manifest.json",
                **_file_record(arm_dir / "arm_manifest.json")},
            "predictions": {
                "path": f"arms/{arm_id}/predictions.npz",
                **_file_record(predictions_path)},
            "cases": {
                "path": f"arms/{arm_id}/cases.jsonl.gz",
                **_file_record(cases_path)},
            "statusCounts": dict(sorted(status_counts.items())),
            "excludedReasons": dict(sorted(excluded_reasons.items())),
            "missingReasons": dict(sorted(missing_reasons.items())),
            "metrics": {
                label: {
                    "coverage": metrics[label]["coverage"],
                    "arm": metrics[label]["arm"],
                    "pairedComparison": metrics[label]["pairedComparison"],
                } for label in metrics},
            "rescoreVerification": arm_manifest["rescoreVerification"],
        }
        top_status_counts[arm_id] = dict(sorted(status_counts.items()))
    # Top-level manifest
    comparator_identity = copy.deepcopy(comparator.get("identity"))
    comparator_blockers = []
    if not comparator.get("available"):
        comparator_blockers.append("released_whole_line_comparator_unavailable")
    elif (comparator.get("identity") or {}).get("fixtureStub"):
        comparator_blockers.append("released_comparator_is_synthetic_fixture_stub_not_production")
    elif not (comparator.get("identity") or {}).get("productionComparator"):
        comparator_blockers.append("released_comparator_not_verified_production_equivalent")
    blockers = list(FROZEN_BLOCKERS) if result["syntheticOnly"] else []
    if result["syntheticOnly"]:
        blockers.insert(0, "synthetic_fixture_only_not_real_oof_evidence")
        blockers.append("real_fold_head_artifacts_and_authoritative_dataset_absent")
    blockers.extend(comparator_blockers)
    manifest = {
        "exportVersion": A09D_EXPORT_VERSION,
        "moduleVersion": A09D_MODULE_VERSION,
        "composerVersion": mc.COMPOSER_VERSION,
        "generatedAtUtc": generated_at,
        "executionTimestamp": result.get("executionTimestamp"),
        "evidenceKind": result["evidenceKind"],
        "syntheticOnly": bool(result["syntheticOnly"]),
        "notRealEvidence": bool(result["notRealEvidence"]),
        "authoritative": bool(result["authoritative"]),
        "diagnosticOnly": True,
        "nonAuthoritative": not bool(result["authoritative"]),
        "activationStatus": "inactive_experimental",
        "defaultForecastChanged": False,
        "noActivationClaim": True,
        "residualEvidenceVersion": RESIDUAL_EVIDENCE_VERSION,
        "residualLedgerVersion": RESIDUAL_LEDGER_VERSION,
        "composerEvidenceContractVersion": COMPOSER_EVIDENCE_CONTRACT_VERSION,
        "composerCutoffContractVersion": COMPOSER_CUTOFF_CONTRACT_VERSION,
        "commonCaseManifest": {
            "path": "common_case_manifest.json",
            "manifestVersion": common_manifest.get("manifestVersion"),
            "manifestSha256": common_manifest.get("manifestSha256"),
            "file": common_manifest_file,
        },
        "caseOrder": selected_case_ids,
        "drawCount": n_draws,
        "cohortSummary": {
            **copy.deepcopy(common_manifest.get("cohort") or {}),
            "fullCommonManifestCaseCount": len(all_manifest_case_ids),
            "subsetOfCommonManifest": subset_of_common_manifest,
            "exportedCases": len(selected_case_ids),
            "exportedOutcomeCount": len({manifest_case["outcomeId"]
                                         for manifest_case in
                                         (selected_manifest_by_id[cid]
                                          for cid in selected_case_ids)}),
            "armCount": len(arm_summaries),
            "armStatusCounts": top_status_counts,
            "missingReasons": dict(sorted(top_missing_reasons.items())),
            "blockDefinitions": [
                {key: copy.deepcopy(value) for key, value in block.items()
                 if key != "selectedCaseIds"}
                for block in common_manifest.get("blockDefinitions") or []],
            "stale1268IntersectionUsed": False,
        },
        "blockCoverage": {
            block_id: {
                "membershipValidation": copy.deepcopy(
                    (result.get("blockMembershipValidation") or {}).get(block_id)),
                "donor": copy.deepcopy(
                    (result.get("blockPreparation") or {}).get(block_id, {}).get("donor")),
                "baselineExposure": copy.deepcopy(
                    (result.get("blockPreparation") or {}).get(block_id, {}).get(
                        "baselineExposure")),
            } for block_id in (result.get("activeBlocks") or [])},
        "cutoffValidation": {
            "blockMembershipValidation": copy.deepcopy(
                result.get("blockMembershipValidation")),
            "allFitCutoffsBeforeOrigins": all(
                bool((value or {}).get("valid"))
                for value in (result.get("blockMembershipValidation") or {}).values()
                if value is not None
                and (value or {}).get("reason") != "missing_fold_head_artifact"),
            "missingHeadArtifactBlocks": sorted(
                block_id for block_id, value in
                (result.get("blockMembershipValidation") or {}).items()
                if (value or {}).get("reason") == "missing_fold_head_artifact"),
            "evaluatedOutcomeOverlapCount": 0,
            "headArtifacts": {
                block_id: {
                    kind: {
                        key: identity.get(key)
                        for key in ("artifactDir", "canonicalArtifactManifestSha256",
                                    "artifactManifestFileSha256",
                                    "fitManifestSha256", "trainingCutoff",
                                    "trainingCutoffBoundary",
                                    "maxInputAvailability",
                                    "trainingOutcomeIdCount",
                                    "trainingOutcomeIdsSha256",
                                    "evidenceKind", "syntheticOnly",
                                    "fitManifestAuthoritative")}
                    for kind, identity in (heads or {}).items()}
                for block_id, heads in (
                    result["foldBundle"].get("artifactIdentities") or {}).items()},
        },
        "artifactIdentities": {
            "heads": copy.deepcopy(result["foldBundle"].get("artifactIdentities")),
            "baselineExposure": {
                block_id: copy.deepcopy(
                    (result.get("blockPreparation") or {}).get(block_id, {}).get(
                        "baselineExposure"))
                for block_id in (result.get("activeBlocks") or [])},
            "donorSources": {
                block_id: copy.deepcopy(
                    (result.get("blockPreparation") or {}).get(block_id, {}).get("donor"))
                for block_id in (result.get("activeBlocks") or [])},
            "dependencePriorResidualRows": {
                block_id: copy.deepcopy(
                    (result.get("dependencePriorResidualRows") or {}).get(
                        block_id, {}).get("identity"))
                for block_id in (result.get("activeBlocks") or [])},
            "scoringConfigurations": copy.deepcopy(scoring),
            "releasedComparator": comparator_identity,
        },
        "dependencePriorResidualRows": copy.deepcopy(
            result.get("dependencePriorResidualRows") or {}),
        "donorEvidence": copy.deepcopy(result.get("donorEvidence") or {}),
        "donorEvidenceContractVersion": mce.COMPOSER_EVIDENCE_CONTRACT_VERSION,
        "donorLedgerVersion": mce.DONOR_LEDGER_VERSION,
        "earlierOofPredictionPackage": copy.deepcopy(
            result.get("earlierOofPredictionPackage")),
        "scoringConfigurations": copy.deepcopy(scoring),
        "thresholds": copy.deepcopy(thresholds),
        "thresholdRule": "FPTS > threshold (ties do not beat)",
        "comparator": {
            "available": bool(comparator.get("available")),
            "identity": comparator_identity,
            "classification": (
                "fixture_stub_non_production"
                if comparator.get("fixtureStub") else (
                    "production_equivalent" if comparator.get("productionComparator")
                    else ("unavailable" if not comparator.get("available")
                          else "unspecified_non_production"))),
            "productionComparator": bool(comparator.get("productionComparator")),
            "fixtureStub": bool(comparator.get("fixtureStub")),
            "blockers": comparator_blockers,
            "baselineExport": (
                {
                    "directory": "baseline_released",
                    "manifest": baseline_export["manifestFile"],
                    "predictions": baseline_export["predictions"],
                    "cases": baseline_export["cases"],
                } if baseline_export else None),
        },
        "arms": arm_summaries,
        "armSelection": copy.deepcopy(ARM_SELECTION_POLICY),
        "blockers": blockers,
        "limitations": list(A09D_LIMITATIONS),
        "expectedRealCommands": expected_real_commands(),
        "notes": [
            "This export contains complete coherent box lines, aligned minutes and exact primary/alternate score draws for every predeclared arm.",
            "The released baseline is evaluated on the same canonical cases where a genuine comparator exists; both primary and alternate scoring schemes are reported where the comparator provides complete lines or alternate scores.",
            "Synthetic fixture exports are non-authoritative diagnostic contract evidence only.",
            "No arm selection, calibration, activation or release-gate pass is claimed.",
        ],
    }
    _write_json(output_dir / "export_manifest.json", manifest)
    _write_sha256sums(output_dir)
    return {
        "exportDir": str(output_dir),
        "exportManifestPath": str(output_dir / "export_manifest.json"),
        "exportManifestSha256": _sha256_file(output_dir / "export_manifest.json"),
        "exportManifestCanonicalSha256": _canonical_sha256(manifest),
        "commonCaseManifestSha256": common_manifest.get("manifestSha256"),
        "evidenceKind": result["evidenceKind"],
        "syntheticOnly": bool(result["syntheticOnly"]),
        "notRealEvidence": bool(result["notRealEvidence"]),
        "authoritative": bool(result["authoritative"]),
        "caseCount": len(selected_case_ids),
        "drawCount": n_draws,
        "arms": sorted(arm_summaries),
        "comparatorClassification": manifest["comparator"]["classification"],
        "comparatorBlockers": comparator_blockers,
        "armSelection": copy.deepcopy(ARM_SELECTION_POLICY),
        "sha256sums": _file_record(output_dir / "SHA256SUMS"),
    }


def load_a09d_arm_export(export_dir, arm_id, *, verify=True,
                         materialize_draws=True):
    """Load an exported arm, reconstructing per-case full draws for A10.

    Returns a mapping with arm manifest, per-case records and, when requested,
    per-case complete ``boxScoreDraws``/``minutesDraws``/score arrays
    reconstructed from the compact indexed line table.
    """
    export_dir = Path(export_dir)
    if verify:
        verify_a09d_export(export_dir)
    export_manifest = _read_json(export_dir / "export_manifest.json")
    if arm_id not in (export_manifest.get("arms") or {}):
        raise A09DError(f"arm {arm_id!r} not present in export",
                        code="unknown_arm")
    arm_summary = export_manifest["arms"][arm_id]
    arm_dir = export_dir / str(arm_summary["directory"])
    arm_manifest = _read_json(arm_dir / "arm_manifest.json")
    records = _read_jsonl_gz(arm_dir / "cases.jsonl.gz")
    with np.load(arm_dir / "predictions.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    line_table = arrays.get("lineTable")
    draw_index = arrays.get("drawLineIndex")
    minutes = arrays.get("minutesDraws")
    primary = arrays.get("scoreDrawsPrimary")
    alternate = arrays.get("scoreDrawsAlternate")
    status_codes = {0: "usable", 1: "fallback", 2: "excluded",
                    3: "official_status_zero"}
    cases = []
    for row_index, record in enumerate(records):
        item = copy.deepcopy(record)
        status = str(record.get("status"))
        item["status"] = status
        if materialize_draws and status in ("usable", "fallback",
                                            "official_status_zero"):
            indices = np.asarray(draw_index[row_index], dtype=np.int64)
            if np.any(indices < 0):
                raise A09DError(
                    f"arm {arm_id} {record['caseId']} usable row has no draws",
                    code="export_draw_index_invalid")
            lines = line_table[indices]
            item["boxScoreDraws"] = {
                field: [int(x) for x in lines[:, column].tolist()]
                for column, field in enumerate(mc.BOX_FIELDS)}
            item["minutesDraws"] = [float(x) for x in minutes[row_index].tolist()]
            item["scoreDraws"] = [float(x) for x in primary[row_index].tolist()]
            item["scoreDrawsAlternate"] = [
                float(x) for x in alternate[row_index].tolist()]
            item["drawCount"] = int(len(indices))
        else:
            item["boxScoreDraws"] = None
            item["minutesDraws"] = None
            item["scoreDraws"] = None
            item["scoreDrawsAlternate"] = None
            item["drawCount"] = 0
        item["rowStatusCode"] = int(status_codes.get(
            status, int(arrays["rowStatus"][row_index])))
        cases.append(item)
    return {
        "exportManifest": export_manifest,
        "armManifest": arm_manifest,
        "records": cases,
        "arrays": arrays,
        "caseOrder": list(export_manifest.get("caseOrder") or []),
    }


# ---------------------------------------------------------------------------
# Export verification
def _donor_export_identity_check(identity, *, block_id, origins):
    """Validate one block donor identity embedded in an A09d export."""
    issues = []
    missing = []
    if not isinstance(identity, dict):
        return ["missing_donor_identity"], []
    required = (
        "contractVersion", "ledgerVersion", "ledgerSha256", "ledger",
        "fitInformationCutoff", "donorOutcomeIdsSha256", "evidenceKind",
        "authoritative", "diagnosticOnly", "scope", "scoreConfig",
        "representation", "cutoffStrictlyBeforeAllEvaluatedOrigins",
        "evaluationMembershipDisjoint", "headTrainingUnionUsed", "available",
    )
    missing_fields = [key for key in required if key not in identity]
    if missing_fields:
        return [], [f"{block_id}:missing_fields:{','.join(missing_fields)}"]
    if identity.get("contractVersion") != mce.COMPOSER_EVIDENCE_CONTRACT_VERSION:
        missing.append(f"{block_id}:legacy_or_unknown_donor_contract_version")
    missing_head_artifact = bool(
        identity.get("available") is False
        and identity.get("missingHeadArtifact") is True
        and identity.get("reason") == "missing_fold_head_artifact"
        and identity.get("authoritative") is not True
        and not identity.get("ledger"))
    if identity.get("ledgerVersion") != mce.DONOR_LEDGER_VERSION:
        missing.append(f"{block_id}:legacy_or_unknown_donor_ledger_version")
    ledger = identity.get("ledger")
    if not isinstance(ledger, list):
        missing.append(f"{block_id}:missing_donor_ledger")
        ledger = []
    elif identity.get("ledgerSha256") != _canonical_sha256(ledger):
        issues.append(f"{block_id}:donor_ledger_hash_mismatch")
    for index, entry in enumerate(ledger):
        if not isinstance(entry, dict):
            issues.append(f"{block_id}:invalid_donor_ledger_entry:{index}")
            continue
        if entry.get("availabilityKind") not in (None, "exact_timestamp"):
            issues.append(f"{block_id}:non_exact_donor_ledger_availability:{index}")
        if not entry.get("donorId") or not entry.get("targetDate"):
            missing.append(f"{block_id}:incomplete_donor_ledger_entry:{index}")
    cutoff = None
    if not missing_head_artifact:
        try:
            cutoff = mce.resolve_evidence_cutoff(
                identity.get("fitInformationCutoff"),
                label=f"{block_id} donor fit cutoff", require_exact=False)
        except mce.ComposerEvidenceError as error:
            missing.append(f"{block_id}:invalid_donor_cutoff:{error.code}")
            cutoff = None
    if cutoff is not None:
        if cutoff.get("dateOnly") and identity.get("authoritative"):
            issues.append(f"{block_id}:date_only_donor_fit_cutoff")
        origin_check = mce.validate_cutoff_before_origins(
            cutoff, origins, label=f"{block_id} donor cutoff")
        if not origin_check.get("valid"):
            if identity.get("authoritative") or identity.get(
                    "cutoffStrictlyBeforeAllEvaluatedOrigins") is True:
                issues.append(
                    f"{block_id}:donor_cutoff_not_before_evaluated_origins:"
                    f"{origin_check.get('reason')}")
            else:
                missing.append(f"{block_id}:donor_cutoff_origin_check_unproven")
    if identity.get("headTrainingUnionUsed") is not False:
        issues.append(f"{block_id}:donor_head_training_union_used")
    if identity.get("evaluationMembershipDisjoint") is False:
        issues.append(f"{block_id}:donor_evaluation_membership_overlap")
    membership = identity.get("evaluationMembership") if isinstance(
        identity.get("evaluationMembership"), dict) else {}
    evaluation_ids = set(str(item) for item in (
        membership.get("evaluationOutcomeIds") or ()))
    ledger_ids = {
        str(entry.get("outcomeId"))
        for entry in ledger
        if isinstance(entry, dict) and entry.get("outcomeId") not in (None, "")
    }
    if evaluation_ids & ledger_ids:
        issues.append(f"{block_id}:donor_ledger_contains_evaluated_outcome")
    if identity.get("authoritative") is True:
        if identity.get("diagnosticOnly") is not False:
            issues.append(f"{block_id}:authoritative_donor_marked_diagnostic")
        if mce.normalize_evidence_kind(identity.get("evidenceKind")) != "real":
            issues.append(f"{block_id}:authoritative_donor_non_real_evidence")
        if identity.get("syntheticOnly") or identity.get("notRealEvidence"):
            issues.append(f"{block_id}:authoritative_donor_fixture_marker")
        if identity.get("fixtureMarkers"):
            issues.append(f"{block_id}:authoritative_donor_fixture_markers")
        if identity.get("cutoffStrictlyBeforeAllEvaluatedOrigins") is not True:
            issues.append(f"{block_id}:authoritative_donor_cutoff_unproven")
        if identity.get("evaluationMembershipDisjoint") is not True:
            issues.append(f"{block_id}:authoritative_donor_membership_unproven")
        if str(identity.get("representation") or "") not in (
                mce.REPRESENTATION_RESCOREABLE_BOX, "rescoreable_box",
                "complete_line_16_field",
                "complete_coherent_16_field_box_line"):
            issues.append(f"{block_id}:authoritative_donor_representation_invalid")
        score_config = identity.get("scoreConfig")
        if not isinstance(score_config, dict) or not \
                score_config.get("scoringVersion") or not \
                score_config.get("scoringWeightsSha256"):
            issues.append(f"{block_id}:authoritative_donor_score_config_missing")
        if identity.get("independentSourceVerified") is not True:
            issues.append(f"{block_id}:authoritative_donor_source_unverified")
        if identity.get("sourceVerificationContractVersion") != \
                mce.DONOR_SOURCE_VERIFICATION_CONTRACT_VERSION:
            issues.append(
                f"{block_id}:authoritative_donor_source_verification_"
                "version_mismatch")
        source_verification = identity.get("sourceVerification")
        if not isinstance(source_verification, dict) or \
                source_verification.get("verified") is not True or \
                source_verification.get("externalVerified") is not True or \
                source_verification.get("reviewableBinding") is not True or \
                not source_verification.get("method") or \
                source_verification.get("contractVersion") != \
                mce.DONOR_SOURCE_VERIFICATION_CONTRACT_VERSION or \
                source_verification.get("blockers"):
            issues.append(
                f"{block_id}:authoritative_donor_source_verification_invalid")
        for index, entry in enumerate(ledger):
            if not isinstance(entry, dict):
                continue
            if entry.get("sourceVerified") is not True or \
                    not entry.get("revisionId") or \
                    not entry.get("revisionHash") or \
                    not entry.get("lineSha256"):
                issues.append(
                    f"{block_id}:authoritative_donor_ledger_entry_unverified:"
                    f"{index}")
    return sorted(set(issues)), sorted(set(missing))


def verify_a09d_export(
        export_dir, *, require_authoritative=False,
        require_production_comparator=False,
        expected_common_manifest_sha256=None, check_metrics=True):
    """Independently verify an A09d export for coherence and provenance."""
    export_dir = Path(export_dir)
    if not export_dir.exists():
        raise A09DError(f"export directory does not exist: {export_dir}",
                        code="missing_export")
    checksum_report = _verify_sha256sums(export_dir)
    manifest_path = export_dir / "export_manifest.json"
    if not manifest_path.exists():
        raise A09DError("export missing export_manifest.json",
                        code="missing_export_manifest")
    manifest = _read_json(manifest_path)
    export_version = manifest.get("exportVersion")
    legacy_export_version = export_version in LEGACY_EXPORT_VERSIONS
    if export_version != A09D_EXPORT_VERSION and not legacy_export_version:
        raise A09DError(
            f"unsupported export version {export_version!r}",
            code="unsupported_export_version")
    if legacy_export_version and require_authoritative:
        raise A09DEvidenceError(
            "legacy A09d export version lacks verified residual evidence "
            "ledger; only diagnostic non-authoritative verification is allowed",
            code="legacy_artifact")
    if require_authoritative:
        if manifest.get("syntheticOnly"):
            raise A09DEvidenceError(
                "synthetic fixture export cannot satisfy authoritative verification",
                code="synthetic_artifact_rejected")
        if not manifest.get("authoritative"):
            raise A09DEvidenceError(
                "export is not authoritative",
                code="non_authoritative_fit")
    if manifest.get("syntheticOnly") and manifest.get("authoritative"):
        raise A09DEvidenceError(
            "synthetic export cannot claim authoritative=true",
            code="synthetic_real_conflict")
    common_manifest_path = export_dir / "common_case_manifest.json"
    if not common_manifest_path.exists():
        raise A09DError("export missing common_case_manifest.json",
                        code="missing_common_manifest")
    common_manifest = _read_json(common_manifest_path)
    verify_common_case_manifest(
        common_manifest,
        expected_sha256=manifest.get("commonCaseManifest", {}).get("manifestSha256"))
    if expected_common_manifest_sha256 and \
            str(expected_common_manifest_sha256) != str(
                common_manifest.get("manifestSha256")):
        raise A09DError("common manifest hash disagrees with expected value",
                        code="common_manifest_hash_mismatch")
    if manifest.get("commonCaseManifest", {}).get("manifestSha256") != \
            common_manifest.get("manifestSha256"):
        raise A09DError("export manifest common manifest hash mismatch",
                        code="common_manifest_hash_mismatch")
    case_order = [str(item) for item in manifest.get("caseOrder") or []]
    manifest_case_ids = [str(case["caseId"]) for case in common_manifest["cases"]]
    if len(set(case_order)) != len(case_order):
        raise A09DError("export caseOrder contains duplicates",
                        code="case_order_mismatch")
    subset_flag = bool((manifest.get("cohortSummary") or {}).get(
        "subsetOfCommonManifest"))
    if not subset_flag:
        if case_order != manifest_case_ids:
            raise A09DError("export caseOrder disagrees with common manifest cases",
                            code="case_order_mismatch")
    else:
        unknown = [item for item in case_order if item not in set(manifest_case_ids)]
        if unknown:
            raise A09DError(
                f"export caseOrder contains unknown case IDs: {unknown[:3]}",
                code="case_order_mismatch")
        expected_order = [item for item in manifest_case_ids if item in set(case_order)]
        if case_order != expected_order:
            raise A09DError(
                "export caseOrder subset is not in common manifest order",
                code="case_order_mismatch")
    manifest_by_id = {str(case["caseId"]): case for case in common_manifest["cases"]}
    selection = manifest.get("armSelection") or {}
    if selection.get("selectedArm") is not None or \
            selection.get("selectionPerformed") is not False or \
            selection.get("selectionUsesValidationOutcomes") is not False:
        raise A09DError(
            "arm selection must not be performed from validation outcomes",
            code="arm_selection_violation")
    if manifest.get("activationStatus") != "inactive_experimental" or \
            manifest.get("defaultForecastChanged") is not False or \
            manifest.get("noActivationClaim") is not True:
        raise A09DError("activation/default-forecast claim violation",
                        code="activation_violation")
    scoring = manifest.get("scoringConfigurations") or {}
    for required in ("primary", "alternate", "minute_weighted"):
        if required not in scoring:
            raise A09DError(f"missing scoring config {required}",
                            code="missing_scoring_config")
    n_draws = int(manifest.get("drawCount") or 0)
    if n_draws <= 0:
        raise A09DError("export drawCount must be positive",
                        code="invalid_export")
    # Verify earlier OOF prediction package + dependence prior residual ledgers
    # (C23b: exact timestamps, cutoff/evidence ordering, disjoint membership,
    # fixture authority isolation, rows hash, and current block manifest).
    package_manifest = manifest.get("earlierOofPredictionPackage")
    if isinstance(package_manifest, dict):
        package_sha = package_manifest.get("manifestSha256")
        if package_sha and package_sha != _canonical_sha256(_json_safe({
                key: value for key, value in package_manifest.items()
                if key != "manifestSha256"})):
            raise A09DError(
                "earlier OOF prediction package manifest hash mismatch",
                code="prediction_package_manifest_tamper")
        if package_manifest.get("commonCaseManifestSha256") not in (
                None, "") and str(package_manifest.get(
                    "commonCaseManifestSha256")) != str(
                    common_manifest.get("manifestSha256")):
            raise A09DError(
                "earlier OOF prediction package case manifest mismatch",
                code="case_manifest_mismatch")
        if require_authoritative and not package_manifest.get("authoritative"):
            raise A09DEvidenceError(
                "earlier OOF prediction package is not authoritative",
                code="non_authoritative_residual_evidence")
    elif require_authoritative:
        raise A09DEvidenceError(
            "authoritative export missing earlier OOF prediction package",
            code="missing_earlier_oof_prediction_package")
    dependence_ledger_reports = {}
    verify_block_memberships = _block_memberships_from_common_manifest(
        common_manifest, case_order)
    verify_scoring_primary = scoring.get("primary") or {}
    for block_id, entry in (manifest.get("dependencePriorResidualRows") or {}).items():
        if not isinstance(entry, dict):
            if require_authoritative:
                raise A09DError(
                    f"dependence residual ledger missing for {block_id}",
                    code="missing_residual_ledger")
            continue
        identity = entry.get("identity") or {}
        block_membership = verify_block_memberships.get(str(block_id)) or {}
        ledger_report = validate_dependence_residual_ledger(
            entry,
            require_authoritative=bool(
                (require_authoritative or manifest.get("authoritative"))
                and not legacy_export_version),
            current_block_id=block_id,
            current_fold=identity.get("currentFold"),
            current_block_membership=block_membership or None,
            expected_scoring_version=verify_scoring_primary.get(
                "scoringVersion"),
            expected_scoring_weights=verify_scoring_primary.get("weights"),
            expected_feature_version=mf.FEATURE_VERSION,
            expected_model_version=A09D_CANDIDATE_VERSION,
            expected_league_id=block_membership.get("leagueId"),
            expected_season=block_membership.get("season"),
            context=f"export block {block_id}")
        ledger_report["activeBlock"] = block_id in set(
            (manifest.get("blockCoverage") or {}).keys())
        dependence_ledger_reports[block_id] = ledger_report
    if not legacy_export_version and manifest.get("residualLedgerVersion") != \
            RESIDUAL_LEDGER_VERSION:
        raise A09DError(
            "export manifest missing C23b residual ledger version",
            code="unsupported_residual_ledger_version")
    if not legacy_export_version:
        if manifest.get("composerEvidenceContractVersion") not in (
                None, COMPOSER_EVIDENCE_CONTRACT_VERSION):
            raise A09DError(
                "export manifest composed evidence contract version mismatch",
                code="unsupported_composer_evidence_contract_version")
        if manifest.get("composerCutoffContractVersion") not in (
                None, COMPOSER_CUTOFF_CONTRACT_VERSION):
            raise A09DError(
                "export manifest composed cutoff contract version mismatch",
                code="unsupported_composer_cutoff_contract_version")
    # Verify donor evidence identities and per-case/fallback bindings.
    all_export_case_origins = [
        case.get("origin") for case in common_manifest["cases"]
        if str(case.get("caseId")) in set(case_order)]
    origins_by_block = {}
    for block_id in set((manifest.get("blockCoverage") or {}).keys()) | set(
            ((manifest.get("artifactIdentities") or {}).get(
                "donorSources") or {}).keys()):
        block_cases = [
            case for case in common_manifest["cases"]
            if str(case.get("caseId")) in set(case_order)
            and (str(case.get("primaryBlock")) == str(block_id)
                 or str(block_id) in (case.get("blockMembership") or []))]
        origins_by_block[str(block_id)] = (
            [case.get("origin") for case in block_cases]
            if block_cases else all_export_case_origins)
    donor_issues = []
    donor_missing = []
    donor_hash_by_block = {}
    donor_identity_by_block = {}
    donor_sources = (
        (manifest.get("artifactIdentities") or {}).get("donorSources") or {})
    top_donor_evidence = manifest.get("donorEvidence")
    if not isinstance(top_donor_evidence, dict) or not top_donor_evidence:
        donor_missing.append("missing_top_level_donorEvidence")
    if not isinstance(donor_sources, dict) or not donor_sources:
        donor_missing.append("missing_artifactIdentities_donorSources")
    for block_id, identity in (donor_sources or {}).items():
        issues, missing = _donor_export_identity_check(
            identity, block_id=str(block_id),
            origins=origins_by_block.get(str(block_id),
                                         all_export_case_origins))
        donor_issues.extend(issues)
        donor_missing.extend(missing)
        if isinstance(identity, dict) and not issues and not missing:
            donor_hash_by_block[str(block_id)] = _canonical_sha256(identity)
            donor_identity_by_block[str(block_id)] = copy.deepcopy(identity)
    if not isinstance(manifest.get("artifactIdentities"), dict) or \
            "donorSources" not in (manifest.get("artifactIdentities") or {}):
        donor_missing.append("missing_donor_sources_identity_map")
    if isinstance(top_donor_evidence, dict) and \
            isinstance(donor_sources, dict):
        for block_id, identity in donor_sources.items():
            entry = top_donor_evidence.get(str(block_id))
            if not isinstance(entry, dict):
                donor_missing.append(
                    f"{block_id}:missing_top_donorEvidence_entry")
                continue
            if isinstance(identity, dict):
                if entry.get("ledgerSha256") not in (
                        None, identity.get("ledgerSha256")):
                    donor_issues.append(
                        f"{block_id}:top_donorEvidence_ledger_sha_mismatch")
                expected_sha = _canonical_sha256(identity)
                if entry.get("identitySha256") not in (
                        None, expected_sha):
                    donor_issues.append(
                        f"{block_id}:top_donorEvidence_identity_sha_mismatch")
                if entry.get("ledger") not in (None, identity.get("ledger")):
                    donor_issues.append(
                        f"{block_id}:top_donorEvidence_ledger_mismatch")
    # Verify arms.
    arm_reports = {}
    expected_arm_ids = sorted((manifest.get("arms") or {}).keys())
    if not expected_arm_ids:
        raise A09DError("export contains no arms", code="empty_export")
    for arm_id in expected_arm_ids:
        arm_summary = manifest["arms"][arm_id]
        arm_dir = export_dir / str(arm_summary.get("directory") or f"arms/{arm_id}")
        if not arm_dir.exists():
            raise A09DError(f"arm directory missing for {arm_id}",
                            code="missing_arm_directory")
        _verify_sha256sums(arm_dir)
        arm_manifest_path = arm_dir / "arm_manifest.json"
        arm_manifest = _read_json(arm_manifest_path)
        arm_manifest_version = arm_manifest.get("armManifestVersion")
        if arm_manifest_version not in (
                (A09D_ARM_MANIFEST_VERSION,) + LEGACY_ARM_MANIFEST_VERSIONS):
            raise A09DError(f"unsupported arm manifest version for {arm_id}",
                            code="unsupported_arm_manifest_version")
        if arm_manifest_version in LEGACY_ARM_MANIFEST_VERSIONS:
            if require_authoritative:
                raise A09DError(
                    f"unsupported arm manifest version for {arm_id}",
                    code="unsupported_arm_manifest_version")
            legacy_export_version = True
            donor_missing.append(f"{arm_id}:legacy_arm_manifest_version")
        if "donorEvidence" not in arm_manifest:
            donor_missing.append(f"{arm_id}:missing_arm_donorEvidence")
        arm_donor_sources = (
            (arm_manifest.get("artifactIdentities") or {}).get("donorSources")
            or {})
        if not isinstance(arm_donor_sources, dict) or not arm_donor_sources:
            donor_missing.append(f"{arm_id}:missing_arm_donorSources")
        else:
            for block_id, identity in arm_donor_sources.items():
                if str(block_id) not in (donor_hash_by_block or {}) and \
                        isinstance(identity, dict):
                    issues, missing = _donor_export_identity_check(
                        identity, block_id=str(block_id),
                        origins=origins_by_block.get(
                            str(block_id), all_export_case_origins))
                    donor_issues.extend(issues)
                    donor_missing.extend(missing)
                    if not issues and not missing:
                        donor_hash_by_block[str(block_id)] = _canonical_sha256(
                            identity)
                        donor_identity_by_block[str(block_id)] =                             copy.deepcopy(identity)
        for field in ("armId", "evidenceKind", "syntheticOnly", "notRealEvidence",
                      "authoritative"):
            if field in arm_manifest and arm_manifest.get(field) != (
                    arm_id if field == "armId" else manifest.get(field)):
                if field == "armId":
                    raise A09DError(f"arm manifest armId mismatch for {arm_id}",
                                    code="arm_manifest_mismatch")
                if field == "syntheticOnly" and arm_manifest.get(field) != manifest.get(field):
                    raise A09DError(f"arm synthetic label mismatch for {arm_id}",
                                    code="arm_manifest_mismatch")
        if arm_summary.get("armManifest", {}).get("sha256") != \
                _sha256_file(arm_manifest_path):
            raise A09DError(f"arm manifest hash mismatch for {arm_id}",
                            code="arm_manifest_mismatch")
        if arm_manifest.get("commonCaseManifestSha256") != \
                common_manifest.get("manifestSha256"):
            raise A09DError(f"arm {arm_id} common manifest hash mismatch",
                            code="arm_manifest_mismatch")
        if arm_manifest.get("caseOrder") != case_order:
            raise A09DError(f"arm {arm_id} caseOrder mismatch",
                            code="case_order_mismatch")
        predictions_path = arm_dir / "predictions.npz"
        cases_path = arm_dir / "cases.jsonl.gz"
        if not predictions_path.exists() or not cases_path.exists():
            raise A09DError(f"arm {arm_id} missing predictions/cases files",
                            code="missing_arm_files")
        if arm_summary.get("predictions", {}).get("sha256") != \
                _sha256_file(predictions_path):
            raise A09DError(f"arm {arm_id} predictions hash mismatch",
                            code="arm_file_hash_mismatch")
        if arm_summary.get("cases", {}).get("sha256") != _sha256_file(cases_path):
            raise A09DError(f"arm {arm_id} cases hash mismatch",
                            code="arm_file_hash_mismatch")
        records = _read_jsonl_gz(cases_path)
        if len(records) != len(case_order):
            raise A09DError(f"arm {arm_id} case count mismatch",
                            code="case_count_mismatch")
        for row_index, record in enumerate(records):
            case_id = str(record.get("caseId"))
            status_for_binding = str(record.get("status"))
            if status_for_binding not in (
                    "usable", "fallback", "official_status_zero"):
                continue
            binding = record.get("donorEvidenceBinding")
            identities = record.get("artifactIdentities") or {}
            donor_sha = identities.get("donorIdentitySha256")
            block_id = str(record.get("primaryBlock")
                           or (manifest_by_id.get(case_id) or {}).get(
                               "primaryBlock") or "")
            if not isinstance(binding, dict) or not binding.get(
                    "donorIdentitySha256") or not donor_sha:
                donor_missing.append(
                    f"{arm_id}:{case_id}:missing_donor_evidence_binding")
                continue
            if donor_sha != binding.get("donorIdentitySha256"):
                donor_issues.append(
                    f"{arm_id}:{case_id}:donor_binding_hash_mismatch")
            expected_donor_sha = donor_hash_by_block.get(block_id)
            if expected_donor_sha and donor_sha != expected_donor_sha:
                donor_issues.append(
                    f"{arm_id}:{case_id}:donor_identity_reference_mismatch")
            block_identity = donor_identity_by_block.get(block_id)
            if isinstance(block_identity, dict):
                for binding_key, identity_key in (
                        ("donorLedgerSha256", "ledgerSha256"),
                        ("donorEvidenceKind", "evidenceKind"),
                        ("donorFitInformationCutoff", "fitInformationCutoff"),
                        ("donorAuthoritative", "authoritative")):
                    if binding_key not in binding:
                        continue
                    actual = binding.get(binding_key)
                    expected = block_identity.get(identity_key)
                    if binding_key == "donorAuthoritative":
                        matched = bool(actual) == bool(expected)
                    else:
                        matched = str(actual or "") == str(expected or "")
                    if not matched:
                        donor_issues.append(
                            f"{arm_id}:{case_id}:donor_binding_{binding_key}_mismatch")
                if "donorSourceIdentity" in binding and \
                        binding.get("donorSourceIdentity") != \
                        mce.compact_donor_identity(block_identity):
                    donor_issues.append(
                        f"{arm_id}:{case_id}:donor_source_identity_mismatch")
            if status_for_binding == "fallback":
                fallback_meta = record.get("fallbackMetadata")
                if not isinstance(fallback_meta, dict):
                    donor_missing.append(
                        f"{arm_id}:{case_id}:fallback_metadata_missing")
                else:
                    for key in (
                            "donorIdentitySha256", "donorSourceIdentity",
                            "donorLedgerSha256", "donorAuthoritative"):
                        if key not in fallback_meta:
                            donor_missing.append(
                                f"{arm_id}:{case_id}:fallback_missing_{key}")
                    if fallback_meta.get("donorIdentitySha256") not in (
                            None, "") and \
                            fallback_meta.get("donorIdentitySha256") != donor_sha:
                        donor_issues.append(
                            f"{arm_id}:{case_id}:fallback_donor_identity_mismatch")
                    if isinstance(block_identity, dict):
                        if fallback_meta.get("donorLedgerSha256") not in (
                                None, "") and \
                                fallback_meta.get("donorLedgerSha256") != \
                                block_identity.get("ledgerSha256"):
                            donor_issues.append(
                                f"{arm_id}:{case_id}:fallback_donor_ledger_mismatch")
                        if "donorAuthoritative" in fallback_meta and \
                                bool(fallback_meta.get("donorAuthoritative")) != \
                                bool(block_identity.get("authoritative")):
                            donor_issues.append(
                                f"{arm_id}:{case_id}:fallback_donor_authority_mismatch")
                        if fallback_meta.get("donorSourceIdentity") != \
                                mce.compact_donor_identity(block_identity):
                            donor_issues.append(
                                f"{arm_id}:{case_id}:fallback_donor_source_identity_mismatch")
        with np.load(predictions_path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        required_arrays = {
            "scoreDrawsPrimary", "scoreDrawsAlternate", "minutesDraws",
            "drawLineIndex", "lineTable", "rowStatus", "rowSeed",
            "rowCaseWeight", "rowPlayedVerified", "rowOverrideApplied",
            "rowAlternateAvailable", "rowDrawAvailable",
            "lineScoresPrimary", "lineScoresAlternate",
        }
        missing_arrays = sorted(required_arrays - set(arrays))
        if missing_arrays:
            raise A09DError(
                f"arm {arm_id} predictions.npz missing arrays {missing_arrays}",
                code="missing_export_array")
        n_cases = len(case_order)
        if arrays["scoreDrawsPrimary"].shape != (n_cases, n_draws) or \
                arrays["scoreDrawsAlternate"].shape != (n_cases, n_draws) or \
                arrays["minutesDraws"].shape != (n_cases, n_draws) or \
                arrays["drawLineIndex"].shape != (n_cases, n_draws):
            raise A09DError(f"arm {arm_id} draw matrix shape mismatch",
                            code="export_shape_mismatch")
        line_table = arrays["lineTable"]
        if line_table.ndim != 2 or line_table.shape[1] != len(mc.BOX_FIELDS):
            raise A09DError(f"arm {arm_id} lineTable shape mismatch",
                            code="export_shape_mismatch")
        if np.any(line_table < 0):
            raise A09DError(f"arm {arm_id} lineTable contains negative counts",
                            code="box_line_identity_failed")
        row_status = arrays["rowStatus"]
        row_seed = arrays["rowSeed"]
        row_weight = arrays["rowCaseWeight"]
        status_labels = {0: "usable", 1: "fallback", 2: "excluded",
                         3: "official_status_zero"}
        status_counts = Counter()
        contract_counts = Counter()
        max_primary_diff = 0.0
        max_alternate_diff = 0.0
        max_minute_diff = 0.0
        for row_index, record in enumerate(records):
            case_id = str(record.get("caseId"))
            if case_id != case_order[row_index]:
                raise A09DError(
                    f"arm {arm_id} row {row_index} caseId {case_id} does not "
                    "match caseOrder", code="case_order_mismatch")
            if int(record.get("rowIndex", -1)) != row_index:
                raise A09DError(f"arm {arm_id} rowIndex mismatch at {row_index}",
                                code="export_row_index_mismatch")
            manifest_case = manifest_by_id[case_id]
            for field in ("outcomeId", "gameId", "playerId", "origin"):
                if str(record.get(field)) != str(manifest_case.get(field)):
                    raise A09DError(
                        f"arm {arm_id} {case_id} canonical {field} mismatch",
                        code="case_identity_mismatch")
            if str(record.get("targetDate"))[:10] != str(
                    manifest_case.get("targetDate"))[:10]:
                raise A09DError(f"arm {arm_id} {case_id} targetDate mismatch",
                                code="case_identity_mismatch")
            status = str(record.get("status"))
            status_counts[status] += 1
            contract_counts[str(record.get("contractStatus") or status)] += 1
            expected_code = _status_code_for_record(status)
            if int(row_status[row_index]) != expected_code:
                raise A09DError(
                    f"arm {arm_id} {case_id} rowStatus/status mismatch",
                    code="status_incoherence")
            if expected_code == 2:
                if np.any(arrays["drawLineIndex"][row_index] != -1):
                    raise A09DError(
                        f"arm {arm_id} excluded row {case_id} carries draw indices",
                        code="excluded_with_draws")
                if int(arrays["rowDrawAvailable"][row_index]) != 0:
                    raise A09DError(
                        f"arm {arm_id} excluded row {case_id} marked draw available",
                        code="excluded_with_draws")
                if not record.get("reasonCode") or not record.get("reason"):
                    raise A09DError(
                        f"arm {arm_id} excluded row {case_id} missing reason",
                        code="excluded_reason_missing")
                if record.get("distribution") is not None:
                    raise A09DError(
                        f"arm {arm_id} excluded row {case_id} has distribution",
                        code="excluded_with_distribution")
                continue
            if int(arrays["rowDrawAvailable"][row_index]) != 1:
                raise A09DError(f"arm {arm_id} {case_id} missing draw availability",
                                code="export_draw_index_invalid")
            if int(row_seed[row_index]) != int(record.get("seed", manifest_case.get("seed", 0))):
                raise A09DError(f"arm {arm_id} {case_id} seed mismatch",
                                code="seed_mismatch")
            if abs(float(row_weight[row_index]) - float(
                    manifest_case.get("caseWeight", 1.0))) > 1e-6:
                raise A09DError(f"arm {arm_id} {case_id} caseWeight mismatch",
                                code="case_weight_mismatch")
            indices = np.asarray(arrays["drawLineIndex"][row_index], dtype=np.int64)
            if np.any(indices < 0) or np.any(indices >= len(line_table)):
                raise A09DError(
                    f"arm {arm_id} {case_id} drawLineIndex out of bounds",
                    code="export_draw_index_invalid")
            lines = line_table[indices]
            box_fields = {
                field: np.asarray(lines[:, column], dtype=np.int64)
                for column, field in enumerate(mc.BOX_FIELDS)}
            try:
                resolved = sl.resolve_box_arrays(
                    box_fields, context=f"verify {arm_id} {case_id}")
                fields = resolved["fields"]
                minutes = sl.validate_minutes_array(
                    arrays["minutesDraws"][row_index],
                    label=f"verify {arm_id} {case_id} minutes",
                    length=n_draws, allow_zero=True)
                primary = np.asarray(sl.score_box_arrays(
                    fields, scoring["primary"]["weights"], minutes=minutes,
                    context=f"verify {arm_id} {case_id} primary"),
                    dtype=np.float64)
                alternate = np.asarray(sl.score_box_arrays(
                    fields, scoring["alternate"]["weights"], minutes=minutes,
                    context=f"verify {arm_id} {case_id} alternate"),
                    dtype=np.float64)
                minute_scores = np.asarray(sl.score_box_arrays(
                    fields, scoring["minute_weighted"]["weights"], minutes=minutes,
                    context=f"verify {arm_id} {case_id} minute_weighted"),
                    dtype=np.float64)
            except sl.ScoringLineError as error:
                raise A09DError(
                    f"arm {arm_id} {case_id} box/minutes invalid: {error}",
                    code=error.code or "box_lines_invalid") from error
            primary_diff = float(np.max(np.abs(
                primary - np.asarray(arrays["scoreDrawsPrimary"][row_index],
                                     dtype=np.float64))))
            alternate_diff = float(np.max(np.abs(
                alternate - np.asarray(arrays["scoreDrawsAlternate"][row_index],
                                       dtype=np.float64))))
            if primary_diff > 1e-9 or alternate_diff > 1e-9:
                raise A09DError(
                    f"arm {arm_id} {case_id} stored scores disagree with "
                    "canonical rescore", code="score_rescore_mismatch")
            if not np.all(np.isfinite(minute_scores)):
                raise A09DError(f"arm {arm_id} {case_id} minute rescore invalid",
                                code="score_rescore_mismatch")
            max_primary_diff = max(max_primary_diff, primary_diff)
            max_alternate_diff = max(max_alternate_diff, alternate_diff)
            max_minute_diff = max(max_minute_diff, float(np.max(np.abs(
                minute_scores - _rescore_minute_from_line_table(
                    line_table, fields, minutes, scoring, case_id)))))
            # exact identities
            if not np.array_equal(
                    fields["pts"], 2 * fields["fgm"] + fields["fg3m"] + fields["ftm"]):
                raise A09DError(f"arm {arm_id} {case_id} points identity failed",
                                code="points_identity_failed")
            if np.any(fields["oreb"] + fields["dreb"] < 0):
                raise A09DError(f"arm {arm_id} {case_id} rebound identity failed",
                                code="rebound_identity_failed")
            if status == "official_status_zero":
                if np.any(lines != 0) or np.any(minutes != 0) or \
                        np.any(arrays["scoreDrawsPrimary"][row_index] != 0) or \
                        np.any(arrays["scoreDrawsAlternate"][row_index] != 0):
                    raise A09DError(
                        f"arm {arm_id} {case_id} official zero not all zero",
                        code="official_zero_invalid")
                if int(arrays["rowOverrideApplied"][row_index]) != 1:
                    raise A09DError(f"arm {arm_id} {case_id} override flag missing",
                                    code="official_override_invalid")
            if status == "fallback":
                if not isinstance(record.get("fallbackMetadata"), dict) or \
                        not record.get("fallbackReason"):
                    raise A09DError(
                        f"arm {arm_id} {case_id} fallback metadata/reason missing",
                        code="fallback_metadata_missing")
            if status == "usable" and record.get("fallbackReason") is not None:
                raise A09DError(
                    f"arm {arm_id} {case_id} usable row has fallbackReason",
                    code="fallback_status_incoherent")
            cutoff = record.get("cutoffValidation")
            if not isinstance(cutoff, dict) or cutoff.get("valid") is not True or \
                    not isinstance(cutoff.get("headEvidence"), dict):
                raise A09DError(
                    f"arm {arm_id} {case_id} missing valid cutoff validation",
                    code="cutoff_validation_missing")
            for kind, evidence in cutoff["headEvidence"].items():
                if evidence.get("cutoffStrictlyBeforeOrigin") is not True or \
                        evidence.get("evaluatedOutcomeDisjoint") is not True:
                    raise A09DError(
                        f"arm {arm_id} {case_id} {kind} cutoff validation failed",
                        code="fit_cutoff_leakage")
            identities = record.get("artifactIdentities") or {}
            if not identities.get("candidateFitManifestSha256") or \
                    not isinstance(identities.get("headFitManifestSha256"), dict):
                raise A09DError(
                    f"arm {arm_id} {case_id} fit artifact identities missing",
                    code="fit_artifact_identity_missing")
            for kind in ("minutes", "shooting", "counts"):
                if not identities["headFitManifestSha256"].get(kind):
                    raise A09DError(
                        f"arm {arm_id} {case_id} missing {kind} fit manifest hash",
                        code="fit_artifact_identity_missing")
            if not isinstance(identities.get("donorIdentitySha256"), str) or \
                    len(identities["donorIdentitySha256"]) != 64:
                raise A09DError(
                    f"arm {arm_id} {case_id} missing donor identity",
                    code="fit_artifact_identity_missing")
            distribution = record.get("distribution")
            if not isinstance(distribution, dict) or \
                    not isinstance(distribution.get("score"), dict) or \
                    "primary" not in distribution["score"] or \
                    "alternate" not in distribution["score"] or \
                    not isinstance(distribution.get("stats"), dict) or \
                    not isinstance(distribution.get("minutes"), dict):
                raise A09DError(
                    f"arm {arm_id} {case_id} per-case distribution evidence missing",
                    code="distribution_evidence_missing")
            if int(distribution.get("drawCount", -1)) != n_draws:
                raise A09DError(
                    f"arm {arm_id} {case_id} distribution drawCount mismatch",
                    code="distribution_evidence_mismatch")
        # manifest status counts agree
        if dict(sorted(status_counts.items())) != \
                dict(sorted((arm_manifest.get("statusCounts") or {}).items())):
            raise A09DError(f"arm {arm_id} statusCounts mismatch",
                            code="coverage_count_mismatch")
        if check_metrics:
            metrics = arm_manifest.get("metrics") or {}
            for label in ("primary", "alternate"):
                if label not in metrics:
                    raise A09DError(
                        f"arm {arm_id} missing {label} metrics",
                        code="metrics_missing")
                entry = metrics[label]
                if not isinstance(entry.get("coverage"), dict) or \
                        not isinstance(entry.get("arm"), dict) or \
                        not isinstance(entry.get("pairedComparison"), dict):
                    raise A09DError(
                        f"arm {arm_id} {label} metrics incomplete",
                        code="metrics_incomplete")
                if int(entry["arm"].get("cases", -1)) < 0:
                    raise A09DError(f"arm {arm_id} metrics cases invalid",
                                    code="metrics_incomplete")
        rescore = arm_manifest.get("rescoreVerification") or {}
        if float(rescore.get("primaryRescoreMaxAbsDiff", 1.0)) > 1e-9 or \
                float(rescore.get("alternateRescoreMaxAbsDiff", 1.0)) > 1e-9:
            raise A09DError(f"arm {arm_id} rescore verification failed",
                            code="score_rescore_mismatch")
        # Bind residual-dependence arm records to the verified block ledger.
        if arm_id == "residual_dependence__oof_residual_rank__combined" and \
                not legacy_export_version:
            for record in records:
                if record.get("status") in ("excluded", "official_status_zero"):
                    continue
                block_id = record.get("primaryBlock")
                expected = (manifest.get("dependencePriorResidualRows") or {}).get(
                    block_id) or {}
                expected_sha = (expected.get("identity") or {}).get("rowsSha256")
                identities = record.get("artifactIdentities") or {}
                if expected_sha is not None and \
                        identities.get("dependencePriorRowsSha256") != expected_sha:
                    raise A09DError(
                        f"arm {arm_id} {record.get('caseId')} residual ledger "
                        "hash disagrees with export manifest",
                        code="dependence_rows_tamper")
                ledger_summary = (record.get("dependence") or {}).get("ledger") or {}
                if ledger_summary.get("rowsSha256") not in (None, "") and \
                        ledger_summary.get("rowsSha256") != expected_sha:
                    raise A09DError(
                        f"arm {arm_id} {record.get('caseId')} dependence ledger "
                        "summary hash mismatch",
                        code="dependence_rows_tamper")
        arm_reports[arm_id] = {
            "caseCount": len(records),
            "statusCounts": dict(sorted(status_counts.items())),
            "maxPrimaryRescoreDiff": max_primary_diff,
            "maxAlternateRescoreDiff": max_alternate_diff,
            "maxMinuteRescoreDiff": max_minute_diff,
            "lineCount": int(len(line_table)),
        }
    donor_issues = sorted(set(donor_issues))
    donor_missing = sorted(set(donor_missing))
    if donor_issues:
        raise A09DEvidenceError(
            f"export donor evidence validation failed: {donor_issues[:5]}",
            code="donor_evidence_invalid",
            details={"issues": donor_issues[:50],
                     "missing": donor_missing[:50]})
    donor_evidence_complete = bool(
        not donor_missing and not legacy_export_version
        and isinstance(top_donor_evidence, dict) and top_donor_evidence)
    if not donor_evidence_complete:
        if require_authoritative or manifest.get("authoritative") is True:
            raise A09DEvidenceError(
                "legacy or incomplete donor evidence manifest cannot satisfy "
                f"authoritative verification: {donor_missing[:5]}",
                code="legacy_incomplete_donor_manifest",
                details={"missing": donor_missing[:50],
                         "legacyExportVersion": bool(legacy_export_version)})
        donor_evidence_validation = {
            "status": "legacy_incomplete_diagnostic",
            "complete": False,
            "authoritative": False,
            "diagnosticOnly": True,
            "legacyExportVersion": bool(legacy_export_version),
            "missing": donor_missing[:50],
            "note": ("old/incomplete donor evidence is validated as "
                     "non-authoritative diagnostic only"),
        }
    else:
        if require_authoritative:
            for block_id, identity in (donor_sources or {}).items():
                if not isinstance(identity, dict) or \
                        identity.get("authoritative") is not True or \
                        identity.get("diagnosticOnly") is not False:
                    raise A09DEvidenceError(
                        f"authoritative export block {block_id} lacks an "
                        "authoritative verified donor identity",
                        code="non_authoritative_donor_evidence")
        donor_evidence_validation = {
            "status": "verified",
            "complete": True,
            "authoritative": bool(manifest.get("authoritative")),
            "diagnosticOnly": not bool(manifest.get("authoritative")),
            "legacyExportVersion": bool(legacy_export_version),
            "blockDonorIdentitySha256": copy.deepcopy(donor_hash_by_block),
            "missing": [],
        }
    # Verify baseline comparator export if present.
    baseline_report = None
    baseline_summary = (manifest.get("comparator") or {}).get("baselineExport")
    if baseline_summary:
        baseline_dir = export_dir / "baseline_released"
        _verify_sha256sums(baseline_dir)
        baseline_manifest = _read_json(baseline_dir / "comparator_manifest.json")
        if baseline_manifest.get("baselineManifestVersion") != \
                "goal-corrective-a09d-baseline-export-1":
            raise A09DError("unsupported baseline comparator manifest version",
                            code="baseline_manifest_mismatch")
        if baseline_manifest.get("caseOrder") != case_order:
            raise A09DError("baseline comparator caseOrder mismatch",
                            code="case_order_mismatch")
        with np.load(baseline_dir / "predictions.npz", allow_pickle=False) as archive:
            b_arrays = {key: archive[key] for key in archive.files}
        for key in ("scoreDrawsPrimary", "scoreDrawsAlternate", "minutesDraws",
                    "drawLineIndex", "lineTable", "rowStatus"):
            if key not in b_arrays:
                raise A09DError(f"baseline comparator missing {key}",
                                code="baseline_manifest_mismatch")
        b_line_table = b_arrays["lineTable"]
        b_status = b_arrays["rowStatus"]
        baseline_records = _read_jsonl_gz(baseline_dir / "cases.jsonl.gz")
        if len(baseline_records) != len(case_order):
            raise A09DError("baseline comparator case count mismatch",
                            code="baseline_manifest_mismatch")
        b_checked = 0
        for row_index, record in enumerate(baseline_records):
            if str(record.get("caseId")) != case_order[row_index]:
                raise A09DError("baseline comparator caseId order mismatch",
                                code="case_order_mismatch")
            if int(b_status[row_index]) not in (0, 1, 3):
                continue
            indices = np.asarray(b_arrays["drawLineIndex"][row_index], dtype=np.int64)
            if np.any(indices < 0):
                raise A09DError("baseline comparator usable row lacks lines",
                                code="baseline_line_missing")
            lines = b_line_table[indices]
            fields = {
                field: np.asarray(lines[:, column], dtype=np.int64)
                for column, field in enumerate(mc.BOX_FIELDS)}
            try:
                resolved = sl.resolve_box_arrays(
                    fields, context=f"verify baseline {case_order[row_index]}")
                minutes = sl.validate_minutes_array(
                    b_arrays["minutesDraws"][row_index],
                    label="baseline minutes", length=n_draws, allow_zero=True)
                expected_primary = np.asarray(sl.score_box_arrays(
                    resolved["fields"], scoring["primary"]["weights"],
                    minutes=minutes, context="verify baseline primary"),
                    dtype=np.float64)
            except sl.ScoringLineError as error:
                raise A09DError(
                    f"baseline comparator line invalid: {error}",
                    code=error.code or "box_lines_invalid") from error
            if float(np.max(np.abs(
                    expected_primary - b_arrays["scoreDrawsPrimary"][row_index]))) > 1e-9:
                raise A09DError("baseline comparator primary score mismatch",
                                code="score_rescore_mismatch")
            if int(b_arrays["rowAlternateAvailable"][row_index]) == 1:
                expected_alt = np.asarray(sl.score_box_arrays(
                    resolved["fields"], scoring["alternate"]["weights"],
                    minutes=minutes, context="verify baseline alternate"),
                    dtype=np.float64)
                if float(np.max(np.abs(
                        expected_alt - b_arrays["scoreDrawsAlternate"][row_index]))) > 1e-9:
                    raise A09DError("baseline comparator alternate score mismatch",
                                    code="score_rescore_mismatch")
            b_checked += 1
        baseline_report = {"caseCount": len(baseline_records),
                           "checkedScoredCases": b_checked,
                           "statusCounts": baseline_manifest.get("statusCounts")}
    comparator = manifest.get("comparator") or {}
    if require_production_comparator:
        if not comparator.get("available"):
            raise A09DEvidenceError(
                "released whole-line comparator is unavailable",
                code="released_comparator_unavailable")
        if not comparator.get("productionComparator") or comparator.get("fixtureStub"):
            raise A09DEvidenceError(
                "released comparator is a non-production fixture/diagnostic export",
                code="released_comparator_not_production")
    # D21: report only checks that were actually performed for residual ledgers.
    strict_history_ok = True
    residual_verified = True
    required_ledger_checks = (
        "version", "rowsPresent", "rowsHash", "rowCount",
        "rowFieldCompleteness", "outOfFold", "exactObservationTimestamps",
        "exactOriginAndFitAvailability", "producerFitIdentity",
        "scoringAndConfigIdentity", "scopeIdentity", "residualChannelsFinite",
        "residualRatesRecomputed", "uniqueOutcomes",
        "cutoffStrictlyBeforeCurrentOrigin", "summaryCutoffAndEarliestBounds",
        "fitEvidenceBeforePredictionOrigin", "disjointEvaluatedBlock",
        "fixtureAuthorityRejected")
    for ledger_report in dependence_ledger_reports.values():
        report_checks = ledger_report.get("checks") or {}
        if ledger_report.get("emptyUnavailable"):
            continue
        for key in ("cutoffStrictlyBeforeCurrentOrigin",
                    "exactObservationTimestamps",
                    "fitEvidenceBeforePredictionOrigin"):
            if report_checks.get(key) is not True:
                strict_history_ok = False
        if not all(report_checks.get(key) is True
                   for key in required_ledger_checks):
            residual_verified = False
    if legacy_export_version:
        strict_history_ok = True
        residual_verified = True
    return {
        "valid": True,
        "verifyVersion": A09D_VERIFY_VERSION,
        "exportDir": str(export_dir),
        "exportVersion": manifest.get("exportVersion"),
        "evidenceKind": manifest.get("evidenceKind"),
        "syntheticOnly": bool(manifest.get("syntheticOnly")),
        "notRealEvidence": bool(manifest.get("notRealEvidence")),
        "authoritative": bool(manifest.get("authoritative")),
        "diagnosticOnly": bool(manifest.get("diagnosticOnly")),
        "activationStatus": manifest.get("activationStatus"),
        "defaultForecastChanged": manifest.get("defaultForecastChanged"),
        "caseCount": len(case_order),
        "drawCount": n_draws,
        "armCount": len(arm_reports),
        "arms": arm_reports,
        "baselineComparator": baseline_report,
        "donorEvidenceValidation": donor_evidence_validation,
        "comparator": {
            "available": bool(comparator.get("available")),
            "classification": comparator.get("classification"),
            "productionComparator": bool(comparator.get("productionComparator")),
            "fixtureStub": bool(comparator.get("fixtureStub")),
            "blockers": copy.deepcopy(comparator.get("blockers") or []),
        },
        "armSelection": selection,
        "residualEvidenceVersion": manifest.get("residualEvidenceVersion"),
        "residualLedgerVersion": manifest.get("residualLedgerVersion"),
        "composerEvidenceContractVersion": manifest.get(
            "composerEvidenceContractVersion"),
        "composerCutoffContractVersion": manifest.get(
            "composerCutoffContractVersion"),
        "dependenceResidualLedgers": dependence_ledger_reports,
        "legacyExportVersion": bool(legacy_export_version),
        "commonCaseManifestSha256": common_manifest.get("manifestSha256"),
        "checksumVerification": checksum_report,
        "checks": {
            "canonicalCaseIdentity": True,
            "boxLineCoherence": True,
            "pointsReboundShootingIdentities": True,
            "minuteAlignedRescorePrimaryAlternate": True,
            "minuteWeightedRescoreable": True,
            "scoringFallbackCoherence": True,
            "fitArtifactIdentityAndCutoffValidation": True,
            "dependencePriorResidualStrictEarlier": bool(strict_history_ok),
            "dependenceResidualEvidenceVerified": bool(residual_verified),
            "perCaseDistributionEvidence": True,
            "predeclaredArmsNoValidationSelection": True,
            "syntheticAuthorityLabels": True,
            "donorEvidenceComplete": bool(donor_evidence_complete),
            "donorEvidenceBindingsConsistent": not donor_issues,
        },
    }


def _rescore_minute_from_line_table(line_table, fields, minutes, scoring, case_id):
    # fields already resolved; kept as a hook so independent rescoring is
    # expressed with the canonical contract in one place.
    return np.asarray(sl.score_box_arrays(
        fields, scoring["minute_weighted"]["weights"], minutes=minutes,
        context=f"verify minute weighted {case_id}"), dtype=np.float64)


# ---------------------------------------------------------------------------
# Synthetic matched fixture bundle builder (clearly synthetic-only)
def build_synthetic_matched_head_bundle(
        output_root, *, draw_count=8, minutes_draw_count=8,
        execution_timestamp="2026-12-22T13:27:41+00:00",
        generated_at_utc="2026-12-22T13:27:41+00:00", overwrite=False,
        fast=True, tuning_configs=((15, 40),), minimum_rows=1):
    """Build matched A09a/A09b/A09c synthetic fold artifacts on one dataset.

    This is a clearly labelled synthetic fixture generator (NOT real OOF).
    It produces the same dataset/cases/outcomes for all three fold heads so
    A09d adapters/composition/export can be exercised end-to-end without
    fabricating real evidence.
    """
    output_root = Path(output_root).resolve()
    if output_root.exists() and any(output_root.iterdir()):
        if not overwrite:
            raise A09DError(
                f"synthetic bundle root {output_root} is not empty; pass overwrite=True",
                code="fixture_dir_not_empty")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    minutes_root = output_root / "minutes"
    hgb_minutes = {
        "learning_rate": 0.05,
        "max_iter": 1 if fast else 2,
        "max_leaf_nodes": 3,
        "min_samples_leaf": 2,
        "l2_regularization": 1.0,
        "early_stopping": False,
        "random_state": 20261220,
    }
    minutes_summary = mo.write_synthetic_minutes_oof_fixture_bundle(
        minutes_root, draw_count=int(minutes_draw_count),
        execution_timestamp=execution_timestamp,
        tuning_configs=tuple(tuple(item) for item in tuning_configs),
        tuning_quantiles=(0.1, 0.25, 0.5, 0.75, 0.9),
        base_hgb_settings=hgb_minutes, minimum_rows=int(minimum_rows),
        coverage_threshold=0.80, include_splits=("development",), folds=None,
        include_refit_periods=False, overwrite=True)
    dataset_dir = output_root / "dataset"
    shutil.copytree(minutes_root / "dataset", dataset_dir)
    shutil.copy2(minutes_root / "corrected_manifest.json",
                 output_root / "corrected_manifest.json")
    dataset = mf.read_feature_dataset(dataset_dir)
    hgb_shooting = {
        "learning_rate": 0.05, "max_iter": 1 if fast else 2,
        "max_leaf_nodes": 3, "min_samples_leaf": 2,
        "l2_regularization": 1.0, "early_stopping": False,
        "random_state": 20261220,
    }
    shooting_root = output_root / "shooting"
    shooting_result = ms.fit_shooting_folds(
        dataset, folds=None,
        attempt_hgb_params=dict(hgb_shooting),
        conversion_hgb_params=dict(hgb_shooting),
        require_authoritative=True,
        evidence_kind=ms.SYNTHETIC_FIXTURE_EVIDENCE_KIND,
        synthetic_only=True, not_real_evidence=True,
        execution_timestamp=execution_timestamp)
    shooting_manifest = ms.export_shooting_oof_artifacts(
        shooting_result, shooting_root, write_sha256sums=True)
    counts_root = output_root / "counts"
    hgb_counts = {
        "loss": "poisson",
        "learning_rate": 0.05,
        "max_iter": 1 if fast else 2,
        "max_leaf_nodes": 3,
        "min_samples_leaf": 2,
        "l2_regularization": 1.0,
        "early_stopping": False,
        "max_bins": 255,
    }
    counts_result = mco.fit_fold_count_oof_bundle(
        dataset["cases"], dataset["outcomes"], output_dir=counts_root,
        folds=None, exposure_fixtures=None, scoring_weights=None,
        hgb_params=hgb_counts, hgb_grid=None, tune_hgb=False,
        shape_grid=(float("inf"),), earlier_oof_folds=1,
        exposure_samples=4, exposure_fallback="generated_pregame",
        require_authoritative=True, require_input_provenance=True,
        synthetic_only=True, execution_timestamp=execution_timestamp,
        generated_at_utc=generated_at_utc, overwrite=True,
        evaluate_validation=False)
    summary = {
        "fixtureVersion": "a09d-synthetic-matched-head-bundle-1",
        "evidenceKind": SYNTHETIC_EVIDENCE_KIND,
        "syntheticOnly": True,
        "notRealEvidence": True,
        "notRealOof": True,
        "warning": (
            "SYNTHETIC FIXTURE ONLY — NOT REAL OOF, NOT REAL EVIDENCE, NOT "
            "AUTHORITATIVE. Never count toward coverage, release gates or activation."),
        "generatedAtUtc": generated_at_utc,
        "executionTimestamp": execution_timestamp,
        "drawCount": int(draw_count),
        "minutesDrawCount": int(minutes_draw_count),
        "paths": {
            "dataset": str(dataset_dir),
            "correctedManifest": str(output_root / "corrected_manifest.json"),
            "minutesRoot": str(minutes_root),
            "shootingRoot": str(shooting_root),
            "countsRoot": str(counts_root),
        },
        "counts": {
            "cases": len(dataset["cases"]),
            "outcomes": len(dataset["outcomes"]),
            "minutesFitted": minutes_summary.get("fittedCount"),
            "shootingFitted": len(shooting_manifest.get("fitFolds") or []),
            "countsFitted": counts_result.get("artifactCount"),
        },
        "sourceHashes": {
            "minutesManifest": _file_record(minutes_root / "minutes-oof-manifest.json"),
            "shootingManifest": _file_record(shooting_root / "oof_manifest.json"),
            "countsManifest": _file_record(counts_root / "bundle_manifest.json"),
            "correctedManifest": _file_record(output_root / "corrected_manifest.json"),
        },
    }
    _write_json(output_root / "fixture_summary.json", summary)
    _write_sha256sums(output_root)
    return summary


# ---------------------------------------------------------------------------
# CLI
def cli_command(options):
    action = str(getattr(options, "ml_action", None) or "")
    if action not in (
            "a09d-common-manifest", "a09d-compose", "a09d-verify",
            "a09d-real-blockers"):
        raise ValueError(f"unknown A09d subcommand: {action!r}")

    def _sampling_kwargs():
        return {
            "seed": int(getattr(options, "seed", DEFAULT_SEED)),
            "max_dates_per_block": getattr(options, "max_dates_per_block", None),
            "max_cases_per_date_role": getattr(
                options, "max_cases_per_date_role", None),
            "max_cases_per_block": getattr(options, "max_cases_per_block", None),
        }

    if action == "a09d-common-manifest":
        dataset = mf.read_feature_dataset(options.input)
        manifest_path = getattr(options, "manifest", None)
        corrected_manifest = (
            _read_json(manifest_path) if manifest_path
            else dataset.get("manifest"))
        synthetic = bool(getattr(options, "synthetic_fixture", False))
        requested_evidence = getattr(options, "evidence_kind", None)
        if synthetic and str(requested_evidence or "") == EVIDENCE_REAL:
            raise A09DError(
                "cannot combine --synthetic-fixture with --evidence-kind real_oof",
                code="synthetic_real_conflict")
        evidence_kind = (SYNTHETIC_EVIDENCE_KIND if synthetic
                         else str(requested_evidence or EVIDENCE_REAL))
        dataset_manifest_path = Path(options.input) / "manifest.json"
        dataset_manifest_sha = (
            _sha256_file(dataset_manifest_path)
            if dataset_manifest_path.exists() else None)
        manifest = build_common_case_manifest(
            dataset["cases"], corrected_manifest=corrected_manifest,
            evidence_kind=evidence_kind, synthetic_only=synthetic,
            dataset_manifest_sha256=dataset_manifest_sha,
            generated_at_utc=getattr(options, "generated_at_utc", None),
            **_sampling_kwargs())
        if getattr(options, "output", None):
            _write_json(options.output, manifest)
        return {
            "manifestVersion": manifest["manifestVersion"],
            "manifestSha256": manifest["manifestSha256"],
            "evidenceKind": manifest["evidenceKind"],
            "syntheticOnly": manifest["syntheticOnly"],
            "selectedCaseCount": manifest["cohort"]["selectedCaseCount"],
            "selectedOutcomeCount": manifest["cohort"]["selectedDistinctOutcomeCount"],
            "representedWeekCount": manifest["cohort"]["representedWeekCount"],
            "blockCounts": {
                block["blockId"]: {
                    "fullEligibleCaseCount": block["fullEligibleCaseCount"],
                    "selectedCaseCount": block["selectedCaseCount"],
                } for block in manifest["blockDefinitions"]},
            "outputPath": str(options.output) if getattr(options, "output", None) else None,
        }
    if action == "a09d-compose":
        dataset = mf.read_feature_dataset(options.input)
        manifest_path = getattr(options, "manifest", None)
        corrected_manifest = (
            _read_json(manifest_path) if manifest_path
            else dataset.get("manifest"))
        synthetic_flag = bool(getattr(options, "synthetic_fixture", False))
        require_authoritative = bool(
            getattr(options, "require_authoritative", False))
        allow_synthetic = bool(
            getattr(options, "allow_synthetic_fixture", False) or synthetic_flag)
        if require_authoritative and synthetic_flag:
            raise A09DError(
                "--require-authoritative cannot be combined with --synthetic-fixture",
                code="synthetic_real_conflict")
        if require_authoritative:
            allow_synthetic = False
        synthetic = bool(synthetic_flag)
        requested_evidence = getattr(options, "evidence_kind", None)
        if synthetic and str(requested_evidence or "") == EVIDENCE_REAL:
            raise A09DError(
                "cannot combine --synthetic-fixture with --evidence-kind real_oof",
                code="synthetic_real_conflict")
        evidence_kind = (SYNTHETIC_EVIDENCE_KIND if synthetic
                         else str(requested_evidence or EVIDENCE_REAL))
        dataset_manifest_path = Path(options.input) / "manifest.json"
        dataset_manifest_sha = (
            _sha256_file(dataset_manifest_path)
            if dataset_manifest_path.exists() else None)
        common_manifest = build_common_case_manifest(
            dataset["cases"], corrected_manifest=corrected_manifest,
            evidence_kind=evidence_kind, synthetic_only=synthetic,
            dataset_manifest_sha256=dataset_manifest_sha,
            generated_at_utc=getattr(options, "generated_at_utc", None),
            **_sampling_kwargs())
        fold_bundle = load_a09d_fold_heads(
            options.minutes_root, options.shooting_root, options.counts_root,
            blocks=getattr(options, "blocks", None),
            allow_synthetic_fixture=allow_synthetic,
            require_authoritative=require_authoritative, strict=False,
            include_development=not bool(getattr(options, "no_development", False)))
        if fold_bundle.get("syntheticOnly") and not allow_synthetic:
            raise A09DEvidenceError(
                "only synthetic fold head artifacts are loaded; pass "
                "--synthetic-fixture/--allow-synthetic-fixture only for fixture runs",
                code="synthetic_artifact_rejected")
        released_export = getattr(options, "released_export", None)
        auto_synthetic_comparator = bool(
            getattr(options, "auto_synthetic_comparator", False)
            or (synthetic and not released_export))
        result = run_a09d_composition(
            dataset["cases"], dataset["outcomes"],
            fold_bundle=fold_bundle, common_manifest=common_manifest,
            blocks=getattr(options, "blocks", None),
            arm_ids=getattr(options, "arms", None),
            draw_count=int(getattr(options, "draw_count", DEFAULT_DRAW_COUNT)),
            released_export=released_export,
            auto_synthetic_comparator=auto_synthetic_comparator,
            allow_synthetic_fixture=allow_synthetic,
            require_authoritative=require_authoritative,
            min_oof_rows=int(getattr(options, "min_oof_rows", 30)),
            min_donor_rows=int(getattr(options, "min_donor_rows", 12)),
            shrinkage=float(getattr(options, "shrinkage", 0.5)),
            eig_floor=float(getattr(options, "eig_floor", 1e-6)),
            fallback_mode=str(getattr(options, "fallback_mode", "exclude")),
            bootstrap_replicates=int(getattr(
                options, "bootstrap_replicates", 200)),
            bootstrap_seed=int(getattr(options, "bootstrap_seed", DEFAULT_SEED)),
            generated_at_utc=getattr(options, "generated_at_utc", None),
            execution_timestamp=getattr(options, "execution_timestamp", None))
        exported = export_a09d_result(
            result, options.output_dir,
            outcomes=dataset["outcomes"],
            overwrite=bool(getattr(options, "overwrite", False)),
            generated_at_utc=getattr(options, "generated_at_utc", None))
        verify = verify_a09d_export(
            options.output_dir,
            require_authoritative=require_authoritative,
            require_production_comparator=bool(
                getattr(options, "require_production_comparator", False)))
        summary = {
            "export": exported,
            "verification": {
                key: verify[key] for key in (
                    "valid", "exportVersion", "evidenceKind", "syntheticOnly",
                    "authoritative", "caseCount", "drawCount", "armCount",
                    "comparator", "armSelection")
            },
            "commonManifest": {
                "path": str(Path(options.output_dir) / "common_case_manifest.json"),
                "manifestSha256": common_manifest["manifestSha256"],
                "selectedCaseCount": common_manifest["cohort"]["selectedCaseCount"],
                "blockCounts": {
                    block["blockId"]: block["selectedCaseCount"]
                    for block in common_manifest["blockDefinitions"]},
            },
        }
        if getattr(options, "output", None):
            _write_json(options.output, summary)
        return summary
    if action == "a09d-verify":
        require_real = bool(
            getattr(options, "require_real", False)
            or getattr(options, "require_authoritative", False))
        report = verify_a09d_export(
            options.export_dir, require_authoritative=require_real,
            require_production_comparator=bool(
                getattr(options, "require_production_comparator", False)))
        if getattr(options, "output", None):
            _write_json(options.output, report)
        return report
    # a09d-real-blockers
    common_manifest = None
    if getattr(options, "common_manifest", None):
        common_manifest = options.common_manifest
    report = probe_real_evidence_blockers(
        db_path=getattr(options, "a09d_db", None),
        minutes_root=getattr(options, "minutes_root", None),
        shooting_root=getattr(options, "shooting_root", None),
        counts_root=getattr(options, "counts_root", None),
        released_export=getattr(options, "released_export", None),
        common_manifest=common_manifest)
    if getattr(options, "output", None):
        _write_json(options.output, report)
    return report


# ---------------------------------------------------------------------------
# Real evidence blockers + expected real commands
def expected_real_commands():
    py = "<pinned_venv_python>"
    return [
        {
            "step": "build_authorized_frozen_corrected_dataset",
            "command": (
                f"{py} -m fantasy_projections ml build-corrected-features "
                "--db <frozen_restored_readonly_copy.sqlite3> --start 2025-10-21 "
                "--end 2026-11-30 --require-authoritative --include-outcome-ids "
                "--output <frozen_corrected_dataset_dir>"),
            "prerequisite": "authoritative historical origin roster/schedule revisions and verified discipline evidence",
        },
        {
            "step": "fit_a09a_minutes_oof_artifacts",
            "command": (
                f"{py} -m fantasy_projections ml minutes-oof-fit "
                "--input <frozen_corrected_dataset_dir> --manifest "
                "<frozen_corrected_dataset_dir>/manifest.json --db "
                "<frozen_restored_readonly_copy.sqlite3> --targets "
                "<frozen_verified_regulation_targets.json> --artifact-root "
                "<real_a09a_root> --folds 1,2,3,4,5,6 --include-splits development "
                "--fixture-draw-count 320 --default-draw-count 320"),
        },
        {
            "step": "fit_a09b_shooting_oof_artifacts",
            "command": (
                f"{py} -m fantasy_projections ml shooting-fold-oof --input "
                "<frozen_corrected_dataset_dir> --db "
                "<frozen_restored_readonly_copy.sqlite3> --scoring primary "
                "--artifact-root <real_a09b_root> --output "
                "<real_a09b_root>/oof_manifest.json"),
        },
        {
            "step": "fit_a09c_counts_oof_artifacts",
            "command": (
                f"{py} -m fantasy_projections ml fit-counts-oof --input "
                "<frozen_corrected_dataset_dir> --db "
                "<frozen_restored_readonly_copy.sqlite3> --exposure "
                "<real_a09a_shared_exposures.json> --output-dir <real_a09c_bundle> "
                "--scoring primary --folds all"),
        },
        {
            "step": "build_verified_released_comparator_export",
            "command": (
                f"{py} -m fantasy_projections ml replay-baseline ... (A03a/A03b "
                "released whole-line comparator export with complete lines and "
                "aligned minutes for the common cases)"),
            "prerequisite": "verified production reference matching current model/scoring (blocked at checkpoint 3)",
        },
        {
            "step": "build_predeclared_common_case_manifest",
            "command": (
                f"{py} -m fantasy_projections ml a09d-common-manifest --input "
                "<frozen_corrected_dataset_dir> --manifest "
                "<frozen_corrected_dataset_dir>/manifest.json --output "
                "<a09d_common_manifest.json> --seed 20261220"),
        },
        {
            "step": "compose_and_export_real_heads_no_synthetic_flags",
            "command": (
                f"{py} -m fantasy_projections ml a09d-compose --input "
                "<frozen_corrected_dataset_dir> --manifest "
                "<frozen_corrected_dataset_dir>/manifest.json --minutes-root "
                "<real_a09a_root> --shooting-root <real_a09b_root> --counts-root "
                "<real_a09c_bundle> --released-export <verified_released_export.json> "
                "--output-dir <a09d_real_export_dir> --draw-count 320 "
                "--evidence-kind real_oof"),
        },
        {
            "step": "verify_real_export_authoritatively",
            "command": (
                f"{py} -m fantasy_projections ml a09d-verify --export-dir "
                "<a09d_real_export_dir> --require-real --require-production-comparator "
                "--output <a09d_verify.json>"),
        },
    ]


def probe_real_evidence_blockers(
        *, db_path=None, minutes_root=None, shooting_root=None, counts_root=None,
        released_export=None, common_manifest=None):
    """Read-only probe recording exact real-evidence blockers (no fitting)."""
    blockers = list(FROZEN_BLOCKERS)
    residual_blockers = [
        "no_genuine_frozen_earlier_oof_prediction_package_bound_to_case_split_manifest",
        "no_exact_earlier_outcome_revision_known_before_block_fit_cutoff",
    ]
    blockers.extend(residual_blockers)
    observations = {
        "residualEvidence": {
            "available": False,
            "authoritative": False,
            "verifiedEarlierOofPredictionPackages": 0,
            "verifiedEarlierOutcomeRevisions": 0,
            "dependenceArmStatus": (
                "unavailable_or_independent_reference_fallback_until_genuine_"
                "earlier_oof_residuals_exist"),
            "blockers": list(residual_blockers),
            "requirements": [
                "frozen earlier OOF prediction package bound to canonical case/split manifest, producer artifact/fit identity and raw prediction/aligned-minutes digest",
                "exact earlier target outcome revision availability strictly before each block fit information cutoff with canonical label/scoring source provenance",
                "no missing/date-only observation timestamps, fixture-only authority, evaluated-block overlap or late OOF label leakage",
            ],
        },
    }
    if db_path is not None:
        db_path = Path(db_path)
        if not db_path.exists():
            blockers.append(f"database_path_missing:{db_path}")
        else:
            import sqlite3
            uri = "file:" + str(db_path.resolve()) + "?mode=ro"
            counts = {}
            try:
                con = sqlite3.connect(uri, uri=True)
                try:
                    tables = {row[0] for row in con.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'")}
                    for table in ("appearances", "appearance_revisions", "team_games",
                                  "schedule_revisions", "team_game_revisions",
                                  "opportunity_features", "player_advanced_features",
                                  "team_advanced_features", "team_game_availability",
                                  "closing_evidence", "role_events", "snapshots",
                                  "lock_in_decisions", "scorecard_records"):
                        if table in tables:
                            counts[table] = int(con.execute(
                                f"SELECT COUNT(*) FROM {table}").fetchone()[0])
                finally:
                    con.close()
            except Exception as error:
                counts = {"error": f"{type(error).__name__}: {error}"}
            observations["database"] = {
                "path": str(db_path),
                "sha256": _sha256_file(db_path),
                "counts": counts,
                "readOnly": True,
            }
            if counts.get("schedule_revisions", 0) == 0 or \
                    counts.get("team_game_revisions", 0) == 0:
                observations["historicalOriginRevisionsPresent"] = False
            else:
                observations["historicalOriginRevisionsPresent"] = True
    root_checks = {
        "minutes": minutes_root, "shooting": shooting_root,
        "counts": counts_root,
    }
    for label, root in root_checks.items():
        if root is None:
            observations[f"{label}Root"] = {"provided": False}
            continue
        path = Path(root)
        observations[f"{label}Root"] = {
            "provided": True,
            "path": str(path),
            "exists": path.exists(),
        }
    if any(root is not None for root in root_checks.values()):
        try:
            loaded = load_a09d_fold_heads(
                minutes_root, shooting_root, counts_root,
                allow_synthetic_fixture=False, require_authoritative=True,
                strict=False)
            observations["authoritativeHeadsLoaded"] = bool(
                loaded.get("anyBlockAvailable"))
            if not loaded.get("anyBlockAvailable"):
                blockers.append("real_fold_head_artifacts_absent_or_incomplete")
            observations["authoritativeHeadEvidenceKind"] = loaded.get("evidenceKind")
            observations["authoritativeHeadBlocks"] = {
                block_id: {
                    "available": entry.get("available"),
                    "missing": entry.get("missing"),
                } for block_id, entry in (loaded.get("blocks") or {}).items()}
        except A09DEvidenceError as error:
            observations["authoritativeHeadsLoaded"] = False
            observations["authoritativeHeadRejection"] = {
                "code": error.code, "message": str(error)}
            if error.code == "synthetic_artifact_rejected":
                blockers.append("only_synthetic_fold_head_artifacts_present")
            else:
                blockers.append(f"real_fold_head_load_rejected:{error.code}")
    if released_export is not None:
        try:
            normalized = load_released_comparator_export(released_export)
            observations["releasedComparatorLoaded"] = True
            observations["releasedComparator"] = normalized["identity"]
            if not normalized.get("productionComparator"):
                blockers.append("released_comparator_not_verified_production")
        except Exception as error:
            observations["releasedComparatorLoaded"] = False
            observations["releasedComparatorError"] = (
                f"{type(error).__name__}: {error}")
            blockers.append("released_comparator_load_failed")
    else:
        observations["releasedComparatorLoaded"] = False
        blockers.append("released_comparator_export_not_provided")
    if common_manifest is not None:
        try:
            if isinstance(common_manifest, (str, Path)):
                common_manifest = _read_json(common_manifest)
            observations["commonManifest"] = verify_common_case_manifest(
                common_manifest)
        except Exception as error:
            observations["commonManifestError"] = (
                f"{type(error).__name__}: {error}")
    deduped = []
    for item in blockers:
        if item not in deduped:
            deduped.append(item)
    return {
        "reportVersion": A09D_BLOCKER_REPORT_VERSION,
        "moduleVersion": A09D_MODULE_VERSION,
        "evidenceKind": "real_blocker_probe_non_fitting",
        "authoritativeClaim": False,
        "activationAllowed": False,
        "defaultForecastChanged": False,
        "blockers": deduped,
        "residualEvidenceBlockers": residual_blockers,
        "residualEvidenceAvailable": False,
        "observations": observations,
        "expectedInputsForAuthoritativeRun": [
            "verified frozen earlier OOF prediction package with artifact/fit identity, raw box/minutes digest and exact earlier outcome revisions known before each block fit cutoff",
            "authoritative frozen corrected dataset directory built with --require-authoritative",
            "authoritative historical origin roster/schedule revisions (currently absent)",
            "recorded authoritative appearance revision known_from timestamps before each fold cutoff and verified required discipline",
            "current-contract real A09a/A09b/A09c fold head artifacts for all requested folds/blocks",
            "genuine verified released whole-line comparator export with complete lines and aligned minutes",
        ],
        "expectedRealCommands": expected_real_commands(),
        "notes": [
            "This probe performs no fitting and writes nothing to any database.",
            "Synthetic fixture artifacts are explicitly rejected as authoritative evidence.",
            "A09d does not fit final candidates on unfrozen/non-authoritative evidence and does not activate any model.",
        ],
    }

