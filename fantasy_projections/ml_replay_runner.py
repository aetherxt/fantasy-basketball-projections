"""Portable manifest and path preflight for Part II experimental replay runners.

This module is deliberately standard-library only.  Ordinary forecast/lookup and
``fantasy_projections`` imports never load it; the experimental ``ml`` CLI and
the two task 7/task 8 scripts import it lazily.  It resolves shared-dataset,
compact fitted-artifact, comparator, component-prediction, predeclaration,
scratch and output locations from explicit arguments or a versioned run
manifest, validates raw file hashes, canonical manifest hashes, versions and
cutoffs, and fails before any runner output is written.

Nothing here fits a model, selects a candidate, changes a default forecast or
reads/writes the production database.
"""
from __future__ import annotations

from datetime import date
import hashlib
import json
import os
from pathlib import Path

from . import ml_evidence_kind as mek

RUN_MANIFEST_VERSION = "part2-replay-run-manifest-1"
PREFLIGHT_VERSION = "part2-replay-preflight-1"
SUPPORTED_RUNNERS = ("task7-real-heads", "task8-real-components")
MANIFEST_KINDS = ("real", "fixture-placeholder")
EVIDENCE_KINDS = ("real", "fixture")
ARTIFACT_CONTRACT_VERSION = "part2-task1-artifact-2"
# Legacy Part II task 2-7 fixture/archive manifests remain readable for
# portable fixture preflight, while current candidate artifacts use v2
# (A01a/A16b).  Both are explicitly distinguished from unsupported versions.
LEGACY_ARTIFACT_CONTRACT_VERSIONS = ("part2-task1-artifact-1",)
SUPPORTED_ARTIFACT_CONTRACT_VERSIONS = (
    ARTIFACT_CONTRACT_VERSION, *LEGACY_ARTIFACT_CONTRACT_VERSIONS)
FROZEN_THRESHOLDS = (10.6, 16.5, 19.95, 22.35)
DEFAULT_COMPARATOR_DRAW_COUNT = 1000

RUNNER_OUTPUT_DIR = {
    "task7-real-heads": "task7-real-heads",
    "task8-real-components": "task8-real-diagnostic",
}
RUNNER_DEFAULTS = {
    "task7-real-heads": {
        "drawCount": 320,
        "bootstrapReplicates": 2000,
        "bootstrapSeed": 20261220,
        "limit": 0,
        "skipExport": False,
    },
    "task8-real-components": {
        "drawCount": 320,
    },
}
FIT_ARTIFACT_DIRS = {
    "task4Minutes": "task4-minutes/head_artifact",
    "task5Shooting": "task5-shooting/training_split",
    "task6Counts": "task6-counts/model",
    "task7CandidateFit": "task7-real-heads/candidate_fit",
}
FIT_REQUIRED_FILES = ("artifact_manifest.json", "payload.json")
SHARED_REQUIRED_FILES = (
    "manifest.json", "cases.jsonl.gz", "outcomes.jsonl.gz", "features.npz",
)
T3_FOLD_CUTOFFS = {5: "2026-09-30", 6: "2026-10-28"}
PATH_ROLES = {
    "sharedDatasetRoot", "sharedDatasetDir", "sharedReportsDir", "artifactRoot",
    "task2Reference", "task2DevDraws", "task3ForestExport",
    "task7RealHeads", "predeclaration", "predeclarationSidecar",
    "scratchDir", "outputRoot", "task7OutputDir", "task8OutputDir",
}
MANIFEST_TOP_KEYS = {
    "runManifestVersion", "manifestId", "manifestKind", "evidenceKind",
    "description", "createdAtUtc", "pathBase", "projectRoot",
    "supportedRunners", "paths", "runnerDefaults", "expected", "notes",
    "fixturePlaceholder", "checksumConvention", "checksumSemantics",
}
CHECKSUM_SEMANTICS_KEYS = {
    "raw-file-sha256", "canonical-json-sha256", "sidecarModeField", "note",
}
EXPECTED_TOP_KEYS = {
    "sharedDataset", "fitArtifacts", "comparator", "componentPredictions",
    "predeclaration",
}
_MISSING = object()


class ReplayPreflightError(ValueError):
    """Raised when replay inputs are missing, stale, conflicting or unsafe."""

    def __init__(self, report):
        self.report = report
        errors = list((report or {}).get("errors") or [])
        parts = [f"{item.get('code', 'error')}: {item.get('message', '')}"
                 for item in errors[:8]]
        suffix = "" if len(errors) <= 8 else f"; ... (+{len(errors) - 8} more)"
        super().__init__(
            f"replay preflight failed ({len(errors)} error(s)): "
            + "; ".join(parts) + suffix)


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def canonical_sha256(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_record(path):
    path = Path(path)
    if not path.is_file():
        return {"exists": False, "sha256": None, "bytes": None}
    return {
        "exists": True,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def _read_json(path, *, errors, code, label):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        errors.add(code, f"{label}: invalid JSON at {path}: {exc}",
                   path=str(path))
        return None


class _Errors:
    def __init__(self):
        self.items = []
        self.warnings = []

    def add(self, code, message, **extra):
        item = {"code": str(code), "message": str(message)}
        for key, value in extra.items():
            if value is not None:
                item[key] = value
        self.items.append(item)

    def warn(self, code, message, **extra):
        item = {"code": str(code), "message": str(message)}
        for key, value in extra.items():
            if value is not None:
                item[key] = value
        self.warnings.append(item)

    def extend(self, other):
        self.items.extend(other.items)
        self.warnings.extend(other.warnings)


def _resolve(base_dir, value):
    path = Path(value)
    if not path.is_absolute():
        path = Path(base_dir) / path
    return path.resolve()


def _path_relative(path, root):
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return None


def _identity_path(path, root):
    relative = _path_relative(path, root)
    if relative is not None:
        return relative
    return "external/" + Path(path).name


def _paths_overlap(left, right):
    left = Path(left).resolve()
    right = Path(right).resolve()
    return left == right or left.is_relative_to(right) or right.is_relative_to(left)


def _is_valid_date(value):
    if not isinstance(value, str):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return bool(len(value) == 10 and value[4] == "-" and value[7] == "-")


def _coerce_list(value):
    return list(value) if isinstance(value, (list, tuple)) else None


def _float_list_equal(left, right):
    try:
        return ([float(item) for item in left]
                == [float(item) for item in right])
    except (TypeError, ValueError):
        return False


def _extract_expected_file_spec(value):
    if isinstance(value, str):
        return value, None
    if isinstance(value, dict) and isinstance(value.get("sha256"), str):
        return value["sha256"], value.get("bytes")
    return None, None


def _verify_expected_files(base_dir, expected_files, label, errors, *,
                           display_prefix=None):
    """Verify a manifest ``files`` map of name -> sha256 or {sha256,bytes}."""
    out = {}
    if expected_files is None:
        return out
    if not isinstance(expected_files, dict):
        errors.add("invalid_expected_files",
                   f"{label}: expected files map must be an object")
        return out
    base_dir = Path(base_dir)
    for name, spec in expected_files.items():
        if not isinstance(name, str) or not name:
            errors.add("invalid_expected_files",
                       f"{label}: file entry name must be a non-empty string")
            continue
        sha, expected_bytes = _extract_expected_file_spec(spec)
        if sha is None:
            errors.add("invalid_expected_files",
                       f"{label}: file {name!r} must be sha256 or "
                       "{sha256, bytes}")
            continue
        target = base_dir / name
        record = _file_record(target)
        record.update({
            "expectedSha256": sha,
            "expectedBytes": expected_bytes,
            "shaMatch": bool(record["exists"] and record["sha256"] == sha),
            "bytesMatch": bool(
                expected_bytes is None
                or (record["exists"] and record["bytes"] == expected_bytes)),
        })
        display = (f"{display_prefix}/{name}" if display_prefix else name)
        record["name"] = display
        out[name] = record
        if not record["exists"]:
            errors.add("missing_file",
                       f"{label}: missing file {display}",
                       path=str(target), role=label)
        else:
            if not record["shaMatch"]:
                errors.add("hash_mismatch",
                           f"{label}: raw SHA-256 mismatch for {display}: "
                           f"expected {sha}, got {record['sha256']}",
                           path=str(target), role=label)
            if not record["bytesMatch"]:
                errors.add("bytes_mismatch",
                           f"{label}: byte-size mismatch for {display}: "
                           f"expected {expected_bytes}, got {record['bytes']}",
                           path=str(target), role=label)
    return out


def _check_required_files(base_dir, names, label, errors, *,
                          display_prefix=None):
    out = {}
    for name in names:
        target = Path(base_dir) / name
        record = _file_record(target)
        record["name"] = (f"{display_prefix}/{name}"
                          if display_prefix else name)
        out[name] = record
        if not record["exists"]:
            errors.add("missing_file",
                       f"{label}: missing required file {record['name']}",
                       path=str(target), role=label)
    return out


def _check_value(actual, expected, *, label, field, errors, code,
                 path=None, comparator=None):
    if actual is _MISSING:
        errors.add(code, f"{label}: missing field {field}",
                   field=field, path=path)
        return False
    if comparator is not None:
        matches = comparator(actual, expected)
    else:
        matches = actual == expected
    if not matches:
        errors.add(code,
                   f"{label}: {field} mismatch: expected "
                   f"{expected!r}, got {actual!r}",
                   field=field, path=path)
        return False
    return True


def _check_expected_fields(actual, expected_map, *, label, errors,
                           code="expected_field_mismatch", path=None,
                           fields_prefix=""):
    if expected_map is None:
        return
    if not isinstance(expected_map, dict):
        errors.add("invalid_expected_section",
                   f"{label}: expected payload checks must be an object")
        return
    if not isinstance(actual, dict):
        errors.add(code, f"{label}: actual payload is not an object",
                   path=path)
        return
    for key, expected in expected_map.items():
        field = f"{fields_prefix}.{key}" if fields_prefix else str(key)
        if key not in actual:
            errors.add(code, f"{label}: missing field {field}", field=field,
                       path=path)
            continue
        value = actual[key]
        if isinstance(expected, dict) and isinstance(value, dict):
            _check_expected_fields(
                value, expected, label=label, errors=errors, code=code,
                path=path, fields_prefix=field)
        elif (isinstance(expected, list) and isinstance(value, list)
              and field.endswith("Thresholds")):
            if not _float_list_equal(value, expected):
                errors.add(code,
                           f"{label}: {field} mismatch: expected "
                           f"{expected!r}, got {value!r}",
                           field=field, path=path)
        else:
            _check_value(value, expected, label=label, field=field,
                         errors=errors, code=code, path=path)


def _record_expected_file_alias(expected, key, actual_sha, actual_bytes,
                                errors, label):
    spec = expected.get(key)
    if spec is None:
        return
    if isinstance(spec, dict):
        sha, size = spec.get("sha256"), spec.get("bytes")
    else:
        errors.add("invalid_expected_section",
                   f"{label}: {key} must be an object with sha256/bytes")
        return
    if sha is not None and sha != actual_sha:
        errors.add("hash_mismatch",
                   f"{label}: {key}.sha256 mismatch: expected {sha}, got "
                   f"{actual_sha}", field=key)
    if size is not None and size != actual_bytes:
        errors.add("bytes_mismatch",
                   f"{label}: {key}.bytes mismatch: expected {size}, got "
                   f"{actual_bytes}", field=key)


# ---------------------------------------------------------------------------
# Shared dataset validation


def _frozen_thresholds_from_shared(manifest):
    frozen = manifest.get("frozenThresholds")
    if not isinstance(frozen, dict):
        return None
    if isinstance(frozen.get("values"), list):
        return list(frozen["values"])
    development = frozen.get("development")
    if isinstance(development, dict) and isinstance(
            development.get("thresholds"), list):
        return list(development["thresholds"])
    return None


def _cutoff_from_shared(manifest):
    source = manifest.get("source")
    if isinstance(source, dict) and source.get("requestedEnd") is not None:
        return str(source["requestedEnd"]), "source.requestedEnd"
    if manifest.get("sourceDbCutoff") is not None:
        return str(manifest["sourceDbCutoff"]), "sourceDbCutoff"
    if manifest.get("cutoff") is not None:
        return str(manifest["cutoff"]), "cutoff"
    return None, None


def _validate_shared_dataset(paths, expected_section, runner, errors):
    info = {
        "root": str(paths.get("sharedDatasetRoot")) if paths.get(
            "sharedDatasetRoot") else None,
        "directory": str(paths["sharedDatasetDir"]) if paths.get(
            "sharedDatasetDir") else None,
        "reportsDirectory": str(paths["sharedReportsDir"]) if paths.get(
            "sharedReportsDir") else None,
        "files": {},
        "reportFiles": {},
    }
    dataset_dir = paths.get("sharedDatasetDir")
    reports_dir = paths.get("sharedReportsDir")
    if dataset_dir is None:
        errors.add("missing_required_path",
                   "shared dataset directory could not be resolved",
                   role="sharedDatasetDir")
        return info
    exp = expected_section or {}
    if not isinstance(exp, dict):
        errors.add("invalid_expected_section",
                   "expected.sharedDataset must be an object")
        exp = {}
    allowed_keys = {
        "datasetVersion", "splitManifestVersion", "featureVersion",
        "scoringVersion", "cutoff", "frozenThresholds", "files", "reports",
    }
    for key in sorted(set(exp) - allowed_keys):
        errors.add("unknown_expected_field",
                   f"expected.sharedDataset has unsupported field {key}",
                   field=key)

    required_records = _check_required_files(
        dataset_dir, SHARED_REQUIRED_FILES, "shared dataset", errors)
    expected_files = _verify_expected_files(
        dataset_dir, exp.get("files"), "shared dataset", errors)
    files = {}
    for name in SHARED_REQUIRED_FILES:
        base = required_records.get(name) or {}
        override = expected_files.get(name)
        if override is not None:
            record = dict(override)
            record.setdefault("sha256", base.get("sha256"))
            record.setdefault("bytes", base.get("bytes"))
        else:
            record = dict(base)
        files[name] = {
            "exists": bool(record.get("exists")),
            "sha256": record.get("sha256"),
            "bytes": record.get("bytes"),
        }
    for name, record in expected_files.items():
        if name not in files:
            errors.add("unsupported_shared_file",
                       f"shared dataset expected.files contains unsupported "
                       f"file {name}", field=name)
        info.setdefault("expectedFileChecks", {})[name] = record
    info["files"] = files

    manifest_path = Path(dataset_dir) / "manifest.json"
    manifest = _read_json(
        manifest_path, errors=errors, code="invalid_shared_manifest",
        label="shared dataset") if manifest_path.is_file() else None
    if manifest is not None and not isinstance(manifest, dict):
        errors.add("invalid_shared_manifest",
                   "shared dataset manifest.json must be an object",
                   path=str(manifest_path))
        manifest = None
    if isinstance(manifest, dict):
        for field in ("datasetVersion", "splitManifestVersion",
                      "featureVersion", "scoringVersion"):
            value = manifest.get(field)
            if not isinstance(value, str) or not value:
                errors.add("invalid_shared_manifest",
                           f"shared dataset manifest missing {field}",
                           field=field, path=str(manifest_path))
            elif field in exp:
                _check_value(manifest.get(field), exp[field],
                             label="shared dataset", field=field,
                             errors=errors, code="version_mismatch",
                             path=str(manifest_path))
            info[field] = value
        cutoff, cutoff_source = _cutoff_from_shared(manifest)
        info["cutoff"] = cutoff
        info["cutoffSource"] = cutoff_source
        if not cutoff or not _is_valid_date(cutoff):
            errors.add("invalid_cutoff",
                       f"shared dataset manifest has missing/invalid cutoff "
                       f"({cutoff!r})", path=str(manifest_path))
        if "cutoff" in exp:
            _check_value(cutoff, exp["cutoff"], label="shared dataset",
                         field="cutoff", errors=errors, code="cutoff_mismatch",
                         path=str(manifest_path))
        thresholds = _frozen_thresholds_from_shared(manifest)
        info["frozenThresholds"] = thresholds
        if thresholds is None:
            errors.add("invalid_shared_manifest",
                       "shared dataset manifest missing frozenThresholds",
                       path=str(manifest_path))
        else:
            if not _float_list_equal(thresholds, FROZEN_THRESHOLDS):
                errors.add("frozen_threshold_mismatch",
                           "shared dataset frozen thresholds mismatch: "
                           f"expected {list(FROZEN_THRESHOLDS)}, got {thresholds}",
                           path=str(manifest_path))
            if "frozenThresholds" in exp and not _float_list_equal(
                    thresholds, exp["frozenThresholds"]):
                errors.add("frozen_threshold_mismatch",
                           "shared dataset frozen thresholds mismatch against "
                           f"manifest expected: expected {exp['frozenThresholds']}, "
                           f"got {thresholds}", path=str(manifest_path))
        # Keep only stable, hashed/version fields in the identity payload.
        scoring_weights = manifest.get("canonicalScoringWeights")
        if isinstance(scoring_weights, dict):
            info["canonicalScoringWeightsSha256"] = canonical_sha256(
                scoring_weights)

    expected_reports = exp.get("reports")
    report_records = {}
    required_report_names = []
    if runner == "task8-real-components":
        required_report_names.append("baseline_replay_reserved_diagnostic.json")
    if isinstance(expected_reports, dict):
        for name in expected_reports:
            if name not in required_report_names:
                required_report_names.append(name)
    elif expected_reports is not None:
        errors.add("invalid_expected_section",
                   "expected.sharedDataset.reports must be an object")
    if reports_dir is not None:
        for name in required_report_names:
            if name not in (expected_reports or {}):
                record = _file_record(Path(reports_dir) / name)
                report_records[name] = {
                    "exists": record["exists"],
                    "sha256": record["sha256"],
                    "bytes": record["bytes"],
                }
                if not record["exists"]:
                    errors.add("missing_file",
                               "shared reports: missing required report "
                               f"{name}", path=str(Path(reports_dir) / name),
                               role="sharedReports")
        expected_report_files = _verify_expected_files(
            reports_dir, expected_reports, "shared dataset reports", errors)
        for name, record in expected_report_files.items():
            report_records[name] = {
                "exists": record["exists"],
                "sha256": record["sha256"],
                "bytes": record["bytes"],
            }
    elif expected_reports or required_report_names:
        errors.add("missing_required_path",
                   "shared reports directory could not be resolved",
                   role="sharedReportsDir")
    info["reportFiles"] = report_records
    return info


# ---------------------------------------------------------------------------
# Fitted compact artifacts (task 4/5/6/7 candidate fit under artifactRoot)


def _validate_fit_artifacts(paths, expected_section, check_only,
                            real_required, errors):
    infos = {}
    artifact_root = paths.get("artifactRoot")
    expected = expected_section or {}
    if not isinstance(expected, dict):
        errors.add("invalid_expected_section",
                   "expected.fitArtifacts must be an object")
        expected = {}
    for role in sorted(set(expected) - set(FIT_ARTIFACT_DIRS)):
        errors.add("unknown_expected_field",
                   f"expected.fitArtifacts has unsupported role {role}",
                   field=role)
    if artifact_root is None:
        if expected:
            errors.add("missing_required_path",
                       "artifact root is required to validate fit artifacts",
                       role="artifactRoot")
        return infos
    for role, relative_dir in FIT_ARTIFACT_DIRS.items():
        directory = Path(artifact_root) / relative_dir
        exp = expected.get(role) or {}
        if not isinstance(exp, dict):
            errors.add("invalid_expected_section",
                       f"expected.fitArtifacts.{role} must be an object")
            exp = {}
        label = f"fit artifact {role}"
        info = {
            "role": role,
            "directory": str(directory),
            "directoryRelative": relative_dir,
            "manifestFile": {},
            "files": {},
            "payload": {},
        }
        infos[role] = info
        manifest_path = directory / "artifact_manifest.json"
        payload_path = directory / "payload.json"
        if not directory.is_dir():
            errors.add("missing_file",
                       f"{label}: missing artifact directory {directory}",
                       path=str(directory), role=role)
            continue
        manifest_record = _file_record(manifest_path)
        info["manifestFile"] = {
            "exists": manifest_record["exists"],
            "sha256": manifest_record["sha256"],
            "bytes": manifest_record["bytes"],
        }
        required = list(FIT_REQUIRED_FILES)
        if not manifest_path.is_file():
            errors.add("missing_file",
                       f"{label}: missing artifact_manifest.json",
                       path=str(manifest_path), role=role)
        if not payload_path.is_file():
            errors.add("missing_file",
                       f"{label}: missing payload.json",
                       path=str(payload_path), role=role)
        expected_files = _verify_expected_files(
            directory, exp.get("files"), label, errors)
        if expected_files:
            info["expectedFileChecks"] = expected_files
        manifest = _read_json(
            manifest_path, errors=errors, code="invalid_artifact_manifest",
            label=label) if manifest_path.is_file() else None
        if manifest is not None and not isinstance(manifest, dict):
            errors.add("invalid_artifact_manifest",
                       f"{label}: artifact_manifest.json must be an object",
                       path=str(manifest_path))
            manifest = None
        payload = None
        if manifest is not None:
            for field in ("artifactContractVersion", "candidateId",
                          "candidateVersion", "featureVersion",
                          "trainingCutoff", "sourceVersions", "files",
                          "payloadFile"):
                value = manifest.get(field)
                if value in (None, "") and field != "payloadFile":
                    errors.add("invalid_artifact_manifest",
                               f"{label}: manifest missing {field}",
                               field=field, path=str(manifest_path))
            for field in ("candidateId", "candidateVersion", "featureVersion",
                          "trainingCutoff"):
                if field in manifest:
                    info[field] = manifest.get(field)
            info["artifactContractVersion"] = manifest.get(
                "artifactContractVersion")
            if manifest.get("artifactContractVersion") not in SUPPORTED_ARTIFACT_CONTRACT_VERSIONS:
                errors.add("version_mismatch",
                           f"{label}: artifactContractVersion must be one of "
                           f"{SUPPORTED_ARTIFACT_CONTRACT_VERSIONS}, got "
                           f"{manifest.get('artifactContractVersion')}",
                           field="artifactContractVersion",
                           path=str(manifest_path))
            if not isinstance(manifest.get("sourceVersions"), dict):
                errors.add("invalid_artifact_manifest",
                           f"{label}: sourceVersions must be an object",
                           path=str(manifest_path))
            if isinstance(manifest.get("scoringVersion"), str):
                info["scoringVersion"] = manifest.get("scoringVersion")
            else:
                info["scoringVersion"] = manifest.get("scoringVersion")
                if role != "task7CandidateFit":
                    errors.add("invalid_artifact_manifest",
                               f"{label}: scoringVersion must be a string",
                               path=str(manifest_path))
            recorded_hash = manifest.get("manifestSha256")
            info["manifestSha256"] = recorded_hash
            unsigned = {key: value for key, value in manifest.items()
                        if key != "manifestSha256"}
            actual_canonical = canonical_sha256(unsigned)
            info["computedManifestSha256"] = actual_canonical
            if not isinstance(recorded_hash, str) or not recorded_hash:
                errors.add("invalid_artifact_manifest",
                           f"{label}: manifestSha256 missing",
                           path=str(manifest_path))
            elif recorded_hash != actual_canonical:
                errors.add("manifest_canonical_hash_mismatch",
                           f"{label}: canonical manifest self-hash mismatch: "
                           f"recorded {recorded_hash}, computed "
                           f"{actual_canonical}", path=str(manifest_path))
            files = manifest.get("files")
            if not isinstance(files, dict) or "payload.json" not in files:
                errors.add("invalid_artifact_manifest",
                           f"{label}: manifest files must include payload.json",
                           path=str(manifest_path))
                files = files if isinstance(files, dict) else {}
            array_file = manifest.get("arrayFile")
            if array_file is not None and not isinstance(array_file, str):
                errors.add("invalid_artifact_manifest",
                           f"{label}: arrayFile must be a string or null",
                           path=str(manifest_path))
            elif array_file and array_file not in files:
                errors.add("invalid_artifact_manifest",
                           f"{label}: arrayFile {array_file!r} is not listed "
                           "in manifest files", path=str(manifest_path))
            for name, expected_sha in files.items():
                if not isinstance(name, str) or Path(name).name != name:
                    errors.add("invalid_artifact_manifest",
                               f"{label}: file entry must be a basename: "
                               f"{name!r}", path=str(manifest_path))
                    continue
                target = directory / name
                record = _file_record(target)
                actual_sha = (expected_sha.get("sha256")
                              if isinstance(expected_sha, dict)
                              else expected_sha)
                info["files"][name] = {
                    "exists": record["exists"],
                    "sha256": record["sha256"],
                    "bytes": record["bytes"],
                }
                if not record["exists"]:
                    errors.add("missing_file",
                               f"{label}: missing listed artifact file {name}",
                               path=str(target), role=role)
                elif not isinstance(actual_sha, str) or (
                        record["sha256"] != actual_sha):
                    errors.add("hash_mismatch",
                               f"{label}: manifest listed raw hash mismatch "
                               f"for {name}: expected {actual_sha}, got "
                               f"{record['sha256']}", path=str(target),
                               role=role)
            # Always include the manifest's own file if not listed.
            info["files"].setdefault("artifact_manifest.json", {
                "exists": manifest_record["exists"],
                "sha256": manifest_record["sha256"],
                "bytes": manifest_record["bytes"],
            })
            for field in ("artifactContractVersion", "candidateId",
                          "candidateVersion", "featureVersion",
                          "scoringVersion", "trainingCutoff"):
                if field in exp:
                    _check_value(manifest.get(field, _MISSING), exp[field],
                                 label=label, field=field, errors=errors,
                                 code="version_mismatch",
                                 path=str(manifest_path))
            if "manifestFileSha256" in exp:
                _check_value(manifest_record["sha256"],
                             exp["manifestFileSha256"], label=label,
                             field="manifestFileSha256", errors=errors,
                             code="hash_mismatch", path=str(manifest_path))
            if "manifestFileBytes" in exp:
                _check_value(manifest_record["bytes"],
                             exp["manifestFileBytes"], label=label,
                             field="manifestFileBytes", errors=errors,
                             code="bytes_mismatch", path=str(manifest_path))
            if "manifestSha256" in exp:
                _check_value(recorded_hash, exp["manifestSha256"], label=label,
                             field="manifestSha256", errors=errors,
                             code="manifest_canonical_hash_mismatch",
                             path=str(manifest_path))
            payload = _read_json(
                payload_path, errors=errors, code="invalid_artifact_payload",
                label=label) if payload_path.is_file() else None
            if payload is not None and not isinstance(payload, dict):
                errors.add("invalid_artifact_payload",
                           f"{label}: payload.json must be an object",
                           path=str(payload_path))
                payload = None
        if isinstance(payload, dict):
            if payload.get("candidateId") != manifest.get("candidateId"):
                errors.add("version_mismatch",
                           f"{label}: payload candidateId mismatch",
                           field="candidateId", path=str(payload_path))
            if payload.get("candidateVersion") != manifest.get("candidateVersion"):
                errors.add("version_mismatch",
                           f"{label}: payload candidateVersion mismatch",
                           field="candidateVersion", path=str(payload_path))
            if "trainingCutoff" in payload and payload.get(
                    "trainingCutoff") != manifest.get("trainingCutoff"):
                errors.add("cutoff_mismatch",
                           f"{label}: payload trainingCutoff mismatch",
                           field="trainingCutoff", path=str(payload_path))
            if "scoringVersion" in payload and payload.get(
                    "scoringVersion") != manifest.get("scoringVersion"):
                errors.add("version_mismatch",
                           f"{label}: payload scoringVersion mismatch",
                           field="scoringVersion", path=str(payload_path))
            if "featureVersion" in payload and payload.get(
                    "featureVersion") != manifest.get("featureVersion"):
                errors.add("version_mismatch",
                           f"{label}: payload featureVersion mismatch",
                           field="featureVersion", path=str(payload_path))
            payload_summary = {
                "candidateId": payload.get("candidateId"),
                "candidateVersion": payload.get("candidateVersion"),
                "trainingCutoff": payload.get("trainingCutoff"),
                "evidenceKind": payload.get("evidenceKind"),
                "realHeadsPresent": payload.get("realHeadsPresent"),
                "headSourceVersions": payload.get("headSourceVersions"),
            }
            info["payload"] = payload_summary
            if role == "task7CandidateFit":
                evidence_kind = payload.get("evidenceKind")
                real_heads_present = payload.get("realHeadsPresent")
                if evidence_kind not in EVIDENCE_KINDS:
                    errors.add("invalid_artifact_payload",
                               f"{label}: payload evidenceKind must be one "
                               f"of {list(EVIDENCE_KINDS)}",
                               path=str(payload_path))
                if not isinstance(real_heads_present, bool):
                    errors.add("invalid_artifact_payload",
                               f"{label}: payload realHeadsPresent must be "
                               "boolean", path=str(payload_path))
                if real_required and (
                        evidence_kind != "real"
                        or real_heads_present is not True):
                    errors.add("evidence_kind_mismatch",
                               f"{label}: real runner requires evidenceKind="
                               "real and realHeadsPresent=true",
                               path=str(payload_path))
                if real_required:
                    payload_markers = mek.collect_evidence_markers(
                        payload, root_label="artifactPayload")
                    if payload_markers:
                        errors.add("synthetic_real_evidence_conflict",
                                   f"{label}: real runner rejected explicitly "
                                   "fixture/diagnostic-marked artifact payload "
                                   f"({', '.join(payload_markers[:6])})",
                                   path=str(payload_path))
            if "payload" in exp:
                _check_expected_fields(
                    payload, exp.get("payload"), label=label, errors=errors,
                    code="expected_field_mismatch", path=str(payload_path))
    # Cross-check task 7 candidate-fit head source versions against real heads.
    fit_info = infos.get("task7CandidateFit") or {}
    payload_info = fit_info.get("payload") or {}
    heads = payload_info.get("headSourceVersions")
    if isinstance(heads, dict):
        expected_map = {
            "minutes": (infos.get("task4Minutes") or {}).get("candidateVersion"),
            "shooting": (infos.get("task5Shooting") or {}).get("candidateVersion"),
            "counts": (infos.get("task6Counts") or {}).get("candidateVersion"),
        }
        for key, expected_version in expected_map.items():
            if expected_version is not None and heads.get(key) != expected_version:
                errors.add("version_mismatch",
                           "fit artifact task7CandidateFit: payload "
                           f"headSourceVersions.{key} mismatch: expected "
                           f"{expected_version}, got {heads.get(key)!r}",
                           field=f"headSourceVersions.{key}")
        baseline_exposure = heads.get("baselineExposure")
        if not isinstance(baseline_exposure, str) or not baseline_exposure:
            errors.add("invalid_artifact_payload",
                       "fit artifact task7CandidateFit: payload "
                       "headSourceVersions.baselineExposure missing")
    elif payload_info:
        # Only require headSourceVersions when the candidate-fit payload was
        # readable; a missing directory/payload is already reported above.
        errors.add("invalid_artifact_payload",
                   "fit artifact task7CandidateFit: payload "
                   "headSourceVersions missing")
    return infos


# ---------------------------------------------------------------------------
# Comparator and component prediction artifacts


def _validate_comparator(paths, expected_section, errors):
    info = {}
    path = paths.get("task2Reference")
    exp = expected_section or {}
    if not isinstance(exp, dict):
        errors.add("invalid_expected_section",
                   "expected.comparator.task2Reference must be an object")
        exp = {}
    if path is None:
        if exp:
            errors.add("missing_required_path",
                       "task2 comparator reference path is required",
                       role="task2Reference")
        return info
    allowed = {
        "sha256", "bytes", "comparisonVersion", "candidateVersion",
        "candidateId", "scoringVersion", "featureVersion", "drawCount",
        "thresholds", "file",
    }
    for key in sorted(set(exp) - allowed):
        errors.add("unknown_expected_field",
                   f"expected.comparator.task2Reference has unsupported field "
                   f"{key}", field=key)
    record = _file_record(path)
    info = {
        "path": str(path),
        "exists": record["exists"],
        "sha256": record["sha256"],
        "bytes": record["bytes"],
    }
    if not record["exists"]:
        errors.add("missing_file",
                   "comparator task2 reference file is missing",
                   path=str(path), role="task2Reference")
        return info
    if "file" in exp:
        expected_name = str(exp["file"])
        if Path(path).name != Path(expected_name).name:
            errors.add("conflicting_argument",
                       "comparator task2 reference filename conflicts with "
                       f"manifest expected file {expected_name!r}",
                       field="file")
    if "sha256" in exp:
        _check_value(record["sha256"], exp["sha256"],
                     label="task2 comparator reference", field="sha256",
                     errors=errors, code="hash_mismatch", path=str(path))
        info["expectedSha256"] = exp["sha256"]
    if "bytes" in exp:
        _check_value(record["bytes"], exp["bytes"],
                     label="task2 comparator reference", field="bytes",
                     errors=errors, code="bytes_mismatch", path=str(path))
        info["expectedBytes"] = exp["bytes"]
    payload = _read_json(path, errors=errors, code="invalid_json",
                         label="task2 comparator reference")
    if not isinstance(payload, dict):
        if payload is not None:
            errors.add("invalid_json",
                       "task2 comparator reference must be a JSON object",
                       path=str(path))
        return info
    for field in ("comparisonVersion", "candidateVersion", "scoringVersion",
                  "featureVersion"):
        value = payload.get(field)
        if not isinstance(value, str) or not value:
            errors.add("invalid_comparator",
                       f"task2 comparator reference missing {field}",
                       field=field, path=str(path))
        else:
            info[field] = value
            if field in exp:
                _check_value(value, exp[field], label="task2 comparator",
                             field=field, errors=errors,
                             code="version_mismatch", path=str(path))
    if "candidateId" in payload:
        info["candidateId"] = payload.get("candidateId")
    draw_count = payload.get("drawCount")
    info["drawCount"] = draw_count
    if not isinstance(draw_count, int) or isinstance(draw_count, bool) or (
            draw_count <= 0):
        errors.add("invalid_comparator",
                   "task2 comparator reference drawCount must be positive int",
                   field="drawCount", path=str(path))
    elif "drawCount" in exp:
        _check_value(draw_count, exp["drawCount"], label="task2 comparator",
                     field="drawCount", errors=errors,
                     code="version_mismatch", path=str(path))
    thresholds = payload.get("thresholds")
    if isinstance(thresholds, dict) and isinstance(
            thresholds.get("thresholds"), list):
        thresholds = thresholds["thresholds"]
    info["thresholds"] = thresholds
    if not isinstance(thresholds, list):
        errors.add("invalid_comparator",
                   "task2 comparator reference thresholds must be a list or "
                   "an object with a thresholds list",
                   field="thresholds", path=str(path))
    else:
        if not _float_list_equal(thresholds, FROZEN_THRESHOLDS):
            errors.add("frozen_threshold_mismatch",
                       "task2 comparator thresholds mismatch: expected "
                       f"{list(FROZEN_THRESHOLDS)}, got {thresholds}",
                       path=str(path))
        if "thresholds" in exp and not _float_list_equal(
                thresholds, exp["thresholds"]):
            errors.add("frozen_threshold_mismatch",
                       "task2 comparator thresholds mismatch against manifest "
                       f"expected: expected {exp['thresholds']}, got "
                       f"{thresholds}", path=str(path))
    if "candidateVersion" in exp:
        _check_value(payload.get("candidateVersion", _MISSING),
                     exp["candidateVersion"], label="task2 comparator",
                     field="candidateVersion", errors=errors,
                     code="version_mismatch", path=str(path))
    if "candidateId" in exp:
        _check_value(payload.get("candidateId", _MISSING),
                     exp["candidateId"], label="task2 comparator",
                     field="candidateId", errors=errors,
                     code="version_mismatch", path=str(path))
    return info


def _validate_self_hashed_manifest(manifest, manifest_path, label, errors):
    recorded = manifest.get("manifestSha256")
    unsigned = {key: value for key, value in manifest.items()
                if key != "manifestSha256"}
    computed = canonical_sha256(unsigned)
    if not isinstance(recorded, str) or not recorded:
        errors.add("invalid_artifact_manifest",
                   f"{label}: manifestSha256 missing",
                   path=str(manifest_path))
    elif recorded != computed:
        errors.add("manifest_canonical_hash_mismatch",
                   f"{label}: canonical manifest self-hash mismatch: "
                   f"recorded {recorded}, computed {computed}",
                   path=str(manifest_path))
    return recorded, computed


def _validate_internal_files(directory, manifest, label, errors, *,
                             require_bytes=True, allow_subdirs=False):
    files = manifest.get("files")
    out = {}
    if not isinstance(files, dict) or not files:
        errors.add("invalid_artifact_manifest",
                   f"{label}: manifest files map missing/empty",
                   path=str(directory))
        return out
    for name, spec in files.items():
        if not isinstance(name, str) or not name:
            errors.add("invalid_manifest_files",
                       f"{label}: manifest file entry must be a non-empty "
                       f"string: {name!r}")
            continue
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            errors.add("invalid_manifest_files",
                       f"{label}: manifest file entry must stay inside the "
                       f"artifact directory: {name!r}")
            continue
        if not allow_subdirs and len(relative.parts) != 1:
            errors.add("invalid_manifest_files",
                       f"{label}: manifest file entry must be a basename: "
                       f"{name!r}")
            continue
        target = Path(directory) / name
        record = _file_record(target)
        if isinstance(spec, dict):
            expected_sha = spec.get("sha256")
            expected_bytes = spec.get("bytes")
        elif isinstance(spec, str):
            expected_sha = spec
            expected_bytes = None
        else:
            errors.add("invalid_manifest_files",
                       f"{label}: invalid file spec for {name}")
            continue
        out[name] = {
            "exists": record["exists"],
            "sha256": record["sha256"],
            "bytes": record["bytes"],
            "expectedSha256": expected_sha,
            "expectedBytes": expected_bytes,
        }
        if not record["exists"]:
            errors.add("missing_file",
                       f"{label}: missing manifest-listed file {name}",
                       path=str(target), role=label)
            continue
        if not isinstance(expected_sha, str) or record["sha256"] != expected_sha:
            errors.add("hash_mismatch",
                       f"{label}: raw SHA-256 mismatch for {name}: expected "
                       f"{expected_sha}, got {record['sha256']}",
                       path=str(target), role=label)
        if require_bytes and expected_bytes is not None and (
                record["bytes"] != expected_bytes):
            errors.add("bytes_mismatch",
                       f"{label}: byte-size mismatch for {name}: expected "
                       f"{expected_bytes}, got {record['bytes']}",
                       path=str(target), role=label)
    return out


def _validate_task2_dev_draws(paths, expected_section, check_only,
                              real_required, errors):
    info = {}
    directory = paths.get("task2DevDraws")
    exp = expected_section or {}
    if not isinstance(exp, dict):
        errors.add("invalid_expected_section",
                   "expected.componentPredictions.task2DevDraws must be an "
                   "object")
        exp = {}
    if directory is None:
        return info
    label = "task2 dev-draws"
    allowed = {
        "files", "artifactContractVersion", "candidateId", "candidateVersion",
        "payloadCandidateVersion", "exportVersion", "featureVersion",
        "scoringVersion", "trainingCutoff", "drawCount", "manifestSha256",
        "manifestFileSha256", "payload",
    }
    for key in sorted(set(exp) - allowed):
        errors.add("unknown_expected_field",
                   f"expected.componentPredictions.task2DevDraws has "
                   f"unsupported field {key}", field=key)
    info = {"directory": str(directory), "files": {}}
    required = ("artifact_manifest.json", "payload.json", "arrays.npz")
    _check_required_files(directory, required, label, errors)
    manifest_path = Path(directory) / "artifact_manifest.json"
    payload_path = Path(directory) / "payload.json"
    expected_files = _verify_expected_files(
        directory, exp.get("files"), label, errors)
    if expected_files:
        info["expectedFileChecks"] = expected_files
    manifest_record = _file_record(manifest_path)
    info["manifestFileSha256"] = manifest_record["sha256"]
    info["manifestFileBytes"] = manifest_record["bytes"]
    for name in required:
        rec = _file_record(Path(directory) / name)
        info["files"][name] = {
            "exists": rec["exists"], "sha256": rec["sha256"],
            "bytes": rec["bytes"],
        }
    manifest = _read_json(
        manifest_path, errors=errors, code="invalid_artifact_manifest",
        label=label) if manifest_path.is_file() else None
    payload = None
    if isinstance(manifest, dict):
        for field in ("artifactContractVersion", "candidateId",
                      "candidateVersion", "featureVersion", "scoringVersion",
                      "trainingCutoff"):
            value = manifest.get(field)
            if not isinstance(value, str) or not value:
                errors.add("invalid_artifact_manifest",
                           f"{label}: manifest missing {field}", field=field,
                           path=str(manifest_path))
            else:
                info[field] = value
                if field in exp:
                    _check_value(value, exp[field], label=label, field=field,
                                 errors=errors, code="version_mismatch",
                                 path=str(manifest_path))
        if manifest.get("artifactContractVersion") not in SUPPORTED_ARTIFACT_CONTRACT_VERSIONS:
            errors.add("version_mismatch",
                       f"{label}: artifactContractVersion must be one of "
                       f"{SUPPORTED_ARTIFACT_CONTRACT_VERSIONS}, got "
                       f"{manifest.get('artifactContractVersion')}",
                       path=str(manifest_path))
        recorded, computed = _validate_self_hashed_manifest(
            manifest, manifest_path, label, errors)
        info["manifestSha256"] = recorded
        info["computedManifestSha256"] = computed
        if "manifestSha256" in exp:
            _check_value(recorded, exp["manifestSha256"], label=label,
                         field="manifestSha256", errors=errors,
                         code="manifest_canonical_hash_mismatch",
                         path=str(manifest_path))
        if "manifestFileSha256" in exp:
            _check_value(manifest_record["sha256"], exp["manifestFileSha256"],
                         label=label, field="manifestFileSha256",
                         errors=errors, code="hash_mismatch",
                         path=str(manifest_path))
        info["manifestFiles"] = _validate_internal_files(
            directory, manifest, label, errors)
        payload = _read_json(
            payload_path, errors=errors, code="invalid_artifact_payload",
            label=label) if payload_path.is_file() else None
        if isinstance(payload, dict):
            info["payloadCandidateVersion"] = payload.get("candidateVersion")
            info["exportVersion"] = payload.get("exportVersion")
            info["drawCount"] = payload.get("drawCount")
            info["payloadCandidateId"] = payload.get("candidateId")
            if payload.get("candidateId") != manifest.get("candidateId"):
                errors.add("version_mismatch",
                           f"{label}: payload candidateId mismatch",
                           path=str(payload_path))
            if payload.get("exportVersion") != manifest.get("candidateVersion"):
                errors.add("version_mismatch",
                           f"{label}: payload exportVersion must equal manifest "
                           "candidateVersion", path=str(payload_path))
            for field in ("featureVersion", "scoringVersion"):
                if payload.get(field) != manifest.get(field):
                    errors.add("version_mismatch",
                               f"{label}: payload {field} mismatch",
                               field=field, path=str(payload_path))
            if not isinstance(payload.get("candidateVersion"), str) or not (
                    payload.get("candidateVersion")):
                errors.add("invalid_artifact_payload",
                           f"{label}: payload candidateVersion missing",
                           path=str(payload_path))
            if not isinstance(payload.get("drawCount"), int) or isinstance(
                    payload.get("drawCount"), bool) or payload.get("drawCount") <= 0:
                errors.add("invalid_artifact_payload",
                           f"{label}: payload drawCount must be positive int",
                           path=str(payload_path))
            payload_checks = {}
            for exp_key, payload_key in (
                    ("candidateId", "candidateId"),
                    ("payloadCandidateVersion", "candidateVersion"),
                    ("exportVersion", "exportVersion"),
                    ("featureVersion", "featureVersion"),
                    ("scoringVersion", "scoringVersion"),
                    ("drawCount", "drawCount")):
                if exp_key in exp:
                    _check_value(payload.get(payload_key, _MISSING),
                                 exp[exp_key], label=label, field=exp_key,
                                 errors=errors, code="version_mismatch",
                                 path=str(payload_path))
                    payload_checks[exp_key] = True
            if "payload" in exp:
                _check_expected_fields(
                    payload, exp.get("payload"), label=label, errors=errors,
                    code="expected_field_mismatch", path=str(payload_path))
            if "trainingCutoff" in exp:
                _check_value(manifest.get("trainingCutoff", _MISSING),
                             exp["trainingCutoff"], label=label,
                             field="trainingCutoff", errors=errors,
                             code="cutoff_mismatch", path=str(manifest_path))
    return info


def _validate_task3_forest_export(paths, expected_section, check_only,
                                  real_required, errors):
    info = {}
    directory = paths.get("task3ForestExport")
    exp = expected_section or {}
    if not isinstance(exp, dict):
        errors.add("invalid_expected_section",
                   "expected.componentPredictions.task3ForestExport must be "
                   "an object")
        exp = {}
    if directory is None:
        return info
    label = "task3 task8-export"
    allowed = {
        "files", "artifactContractVersion", "candidateId", "candidateVersion",
        "exportVersion", "featureVersion", "scoringVersion", "drawCount",
        "caseCount", "foldCutoffs", "folds", "trainingCutoff",
        "manifestSha256", "manifestFileSha256",
    }
    for key in sorted(set(exp) - allowed):
        errors.add("unknown_expected_field",
                   f"expected.componentPredictions.task3ForestExport has "
                   f"unsupported field {key}", field=key)
    info = {"directory": str(directory), "files": {}}
    required = ("manifest.json", "cases.jsonl.gz", "development_lines.npz")
    _check_required_files(directory, required, label, errors)
    manifest_path = Path(directory) / "manifest.json"
    expected_files = _verify_expected_files(
        directory, exp.get("files"), label, errors)
    if expected_files:
        info["expectedFileChecks"] = expected_files
    manifest_record = _file_record(manifest_path)
    info["manifestFileSha256"] = manifest_record["sha256"]
    info["manifestFileBytes"] = manifest_record["bytes"]
    for name in required:
        rec = _file_record(Path(directory) / name)
        info["files"][name] = {
            "exists": rec["exists"], "sha256": rec["sha256"],
            "bytes": rec["bytes"],
        }
    manifest = _read_json(
        manifest_path, errors=errors, code="invalid_artifact_manifest",
        label=label) if manifest_path.is_file() else None
    if isinstance(manifest, dict):
        for field in ("artifactContractVersion", "candidateId",
                      "candidateVersion", "exportVersion", "featureVersion"):
            value = manifest.get(field)
            if not isinstance(value, str) or not value:
                errors.add("invalid_artifact_manifest",
                           f"{label}: manifest missing {field}", field=field,
                           path=str(manifest_path))
            else:
                info[field] = value
                if field in exp:
                    _check_value(value, exp[field], label=label, field=field,
                                 errors=errors, code="version_mismatch",
                                 path=str(manifest_path))
        if manifest.get("artifactContractVersion") not in SUPPORTED_ARTIFACT_CONTRACT_VERSIONS:
            errors.add("version_mismatch",
                       f"{label}: artifactContractVersion must be one of "
                       f"{SUPPORTED_ARTIFACT_CONTRACT_VERSIONS}, got "
                       f"{manifest.get('artifactContractVersion')}",
                       path=str(manifest_path))
        for field in ("drawCount", "caseCount"):
            value = manifest.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or (
                    value <= 0):
                errors.add("invalid_artifact_manifest",
                           f"{label}: manifest {field} must be positive int",
                           field=field, path=str(manifest_path))
            else:
                info[field] = value
                if field in exp:
                    _check_value(value, exp[field], label=label, field=field,
                                 errors=errors, code="version_mismatch",
                                 path=str(manifest_path))
        scoring_configs = manifest.get("scoringConfigs")
        primary = (scoring_configs or {}).get("primary") if isinstance(
            scoring_configs, dict) else None
        scoring_version = (primary or {}).get("scoringVersion") if isinstance(
            primary, dict) else None
        if not isinstance(scoring_version, str) or not scoring_version:
            errors.add("invalid_artifact_manifest",
                       f"{label}: manifest missing "
                       "scoringConfigs.primary.scoringVersion",
                       path=str(manifest_path))
        else:
            info["scoringVersion"] = scoring_version
            if "scoringVersion" in exp:
                _check_value(scoring_version, exp["scoringVersion"],
                             label=label, field="scoringVersion",
                             errors=errors, code="version_mismatch",
                             path=str(manifest_path))
        recorded, computed = _validate_self_hashed_manifest(
            manifest, manifest_path, label, errors)
        info["manifestSha256"] = recorded
        info["computedManifestSha256"] = computed
        if "manifestSha256" in exp:
            _check_value(recorded, exp["manifestSha256"], label=label,
                         field="manifestSha256", errors=errors,
                         code="manifest_canonical_hash_mismatch",
                         path=str(manifest_path))
        if "manifestFileSha256" in exp:
            _check_value(manifest_record["sha256"], exp["manifestFileSha256"],
                         label=label, field="manifestFileSha256",
                         errors=errors, code="hash_mismatch",
                         path=str(manifest_path))
        info["manifestFiles"] = _validate_internal_files(
            directory, manifest, label, errors)
        folds = manifest.get("folds")
        fold_cutoffs = {}
        if isinstance(folds, list):
            for entry in folds:
                if not isinstance(entry, dict):
                    continue
                fold = entry.get("fold")
                cutoff = entry.get("trainCutoff")
                if isinstance(fold, int) and isinstance(cutoff, str):
                    fold_cutoffs[fold] = cutoff
        info["foldCutoffs"] = {str(key): value for key, value in sorted(
            fold_cutoffs.items())}
        if not fold_cutoffs:
            errors.add("invalid_artifact_manifest",
                       f"{label}: manifest folds missing fold/trainCutoff",
                       path=str(manifest_path))
        for fold, expected_cutoff in T3_FOLD_CUTOFFS.items():
            if fold_cutoffs.get(fold) != expected_cutoff:
                errors.add("cutoff_mismatch",
                           f"{label}: fold {fold} trainCutoff mismatch: "
                           f"expected {expected_cutoff}, got "
                           f"{fold_cutoffs.get(fold)}",
                           path=str(manifest_path))
        max_cutoff = max(fold_cutoffs.values()) if fold_cutoffs else None
        info["trainingCutoff"] = max_cutoff
        expected_fold_cutoffs = exp.get("foldCutoffs", exp.get("folds"))
        if expected_fold_cutoffs is not None:
            if not isinstance(expected_fold_cutoffs, dict):
                errors.add("invalid_expected_section",
                           f"{label}: expected foldCutoffs must be object")
            else:
                actual_norm = {str(key): value for key, value in
                               fold_cutoffs.items()}
                expected_norm = {str(key): value for key, value in
                                 expected_fold_cutoffs.items()}
                if actual_norm != expected_norm:
                    errors.add("cutoff_mismatch",
                               f"{label}: fold cutoffs mismatch: expected "
                               f"{expected_norm}, got {actual_norm}",
                               field="foldCutoffs",
                               path=str(manifest_path))
        if "trainingCutoff" in exp:
            _check_value(max_cutoff, exp["trainingCutoff"], label=label,
                         field="trainingCutoff", errors=errors,
                         code="cutoff_mismatch", path=str(manifest_path))
    return info


def _validate_task7_real_heads(paths, expected_section, check_only,
                               real_required, errors):
    info = {}
    directory = paths.get("task7RealHeads")
    exp = expected_section or {}
    if not isinstance(exp, dict):
        errors.add("invalid_expected_section",
                   "expected.componentPredictions.task7RealHeads must be an "
                   "object")
        exp = {}
    if directory is None:
        return info
    label = "task7 real-head predictions"
    allowed = {
        "files", "predictionsContractVersion", "candidateId",
        "candidateVersion", "featureVersion", "scoringVersion", "drawCount",
        "caseCount", "evidenceKind", "realHeadsPresent", "trainingCutoff",
        "manifestFileSha256", "predictionsManifestSha256",
        "candidateFitArtifact", "exportedArm", "candidateFitPayload",
    }
    for key in sorted(set(exp) - allowed):
        errors.add("unknown_expected_field",
                   f"expected.componentPredictions.task7RealHeads has "
                   f"unsupported field {key}", field=key)
    info = {"directory": str(directory), "files": {}}
    required = ("predictions_manifest.json", "predictions.npz",
                "cases.jsonl.gz")
    _check_required_files(directory, required, label, errors)
    manifest_path = Path(directory) / "predictions_manifest.json"
    expected_files = _verify_expected_files(
        directory, exp.get("files"), label, errors)
    if expected_files:
        info["expectedFileChecks"] = expected_files
    manifest_record = _file_record(manifest_path)
    info["manifestFileSha256"] = manifest_record["sha256"]
    info["manifestFileBytes"] = manifest_record["bytes"]
    for name in required:
        rec = _file_record(Path(directory) / name)
        info["files"][name] = {
            "exists": rec["exists"], "sha256": rec["sha256"],
            "bytes": rec["bytes"],
        }
    manifest = _read_json(
        manifest_path, errors=errors, code="invalid_artifact_manifest",
        label=label) if manifest_path.is_file() else None
    if isinstance(manifest, dict):
        for field in ("predictionsContractVersion", "candidateId",
                      "candidateVersion", "featureVersion", "scoringVersion"):
            value = manifest.get(field)
            if not isinstance(value, str) or not value:
                errors.add("invalid_artifact_manifest",
                           f"{label}: manifest missing {field}", field=field,
                           path=str(manifest_path))
            else:
                info[field] = value
                if field in exp:
                    _check_value(value, exp[field], label=label, field=field,
                                 errors=errors, code="version_mismatch",
                                 path=str(manifest_path))
        for field in ("drawCount", "caseCount"):
            value = manifest.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or (
                    value <= 0):
                errors.add("invalid_artifact_manifest",
                           f"{label}: manifest {field} must be positive int",
                           field=field, path=str(manifest_path))
            else:
                info[field] = value
                if field in exp:
                    _check_value(value, exp[field], label=label, field=field,
                                 errors=errors, code="version_mismatch",
                                 path=str(manifest_path))
        evidence_kind = manifest.get("evidenceKind")
        real_heads_present = manifest.get("realHeadsPresent")
        info["evidenceKind"] = evidence_kind
        info["realHeadsPresent"] = real_heads_present
        if evidence_kind not in EVIDENCE_KINDS:
            errors.add("invalid_artifact_manifest",
                       f"{label}: evidenceKind must be one of "
                       f"{list(EVIDENCE_KINDS)}", path=str(manifest_path))
        if not isinstance(real_heads_present, bool):
            errors.add("invalid_artifact_manifest",
                       f"{label}: realHeadsPresent must be boolean",
                       path=str(manifest_path))
        if evidence_kind in EVIDENCE_KINDS:
            if "evidenceKind" in exp:
                _check_value(evidence_kind, exp["evidenceKind"], label=label,
                             field="evidenceKind", errors=errors,
                             code="evidence_kind_mismatch",
                             path=str(manifest_path))
            if real_required and (
                    evidence_kind != "real" or real_heads_present is not True):
                errors.add("evidence_kind_mismatch",
                           f"{label}: real runner requires evidenceKind=real "
                           "and realHeadsPresent=true",
                           path=str(manifest_path))
            if real_required:
                manifest_markers = mek.collect_evidence_markers(
                    manifest, root_label="artifactManifest")
                if manifest_markers:
                    errors.add("synthetic_real_evidence_conflict",
                               f"{label}: real runner rejected explicitly "
                               "fixture/diagnostic-marked artifact manifest "
                               f"({', '.join(manifest_markers[:6])})",
                               path=str(manifest_path))
        if "realHeadsPresent" in exp:
            _check_value(real_heads_present, exp["realHeadsPresent"],
                         label=label, field="realHeadsPresent",
                         errors=errors, code="expected_field_mismatch",
                         path=str(manifest_path))
        if "manifestFileSha256" in exp:
            _check_value(manifest_record["sha256"], exp["manifestFileSha256"],
                         label=label, field="manifestFileSha256",
                         errors=errors, code="hash_mismatch",
                         path=str(manifest_path))
        if "predictionsManifestSha256" in exp:
            _check_value(manifest_record["sha256"],
                         exp["predictionsManifestSha256"], label=label,
                         field="predictionsManifestSha256", errors=errors,
                         code="hash_mismatch", path=str(manifest_path))
        if "exportedArm" in exp:
            _check_value(manifest.get("exportedArm", _MISSING),
                         exp["exportedArm"], label=label, field="exportedArm",
                         errors=errors, code="version_mismatch",
                         path=str(manifest_path))
        internal = _validate_internal_files(
            directory, manifest, label, errors, require_bytes=False,
            allow_subdirs=True)
        info["manifestFiles"] = internal
        for name, record in internal.items():
            info["files"][name] = {
                "exists": record["exists"], "sha256": record["sha256"],
                "bytes": record["bytes"],
            }
        fit_ref = manifest.get("candidateFitArtifact")
        info["candidateFitArtifact"] = fit_ref
        if not isinstance(fit_ref, dict):
            errors.add("invalid_artifact_manifest",
                       f"{label}: candidateFitArtifact must be an object",
                       path=str(manifest_path))
        else:
            for field in ("artifactContractVersion", "directory",
                          "manifestFileSha256", "manifestSha256"):
                if field not in fit_ref:
                    errors.add("invalid_artifact_manifest",
                               f"{label}: candidateFitArtifact missing "
                               f"{field}", field=field,
                               path=str(manifest_path))
            if fit_ref.get("artifactContractVersion") not in SUPPORTED_ARTIFACT_CONTRACT_VERSIONS:
                errors.add("version_mismatch",
                           f"{label}: candidateFitArtifact contract version "
                           "mismatch", path=str(manifest_path))
            fit_directory = fit_ref.get("directory") or "candidate_fit"
            fit_directory_path = (Path(fit_directory)
                                  if isinstance(fit_directory, str)
                                  else None)
            if (fit_directory_path is None or not fit_directory
                    or fit_directory_path.is_absolute()
                    or ".." in fit_directory_path.parts):
                errors.add("invalid_artifact_manifest",
                           f"{label}: candidateFitArtifact.directory must be a "
                           "safe relative path inside the predictions directory",
                           field="candidateFitArtifact.directory",
                           path=str(manifest_path))
                fit_directory = None
            if fit_directory is not None:
                fit_dir = Path(directory) / fit_directory
                fit_manifest_path = fit_dir / "artifact_manifest.json"
                fit_manifest_record = _file_record(fit_manifest_path)
                info["candidateFitManifestFileSha256"] = fit_manifest_record["sha256"]
                info["candidateFitManifestSha256"] = fit_ref.get("manifestSha256")
                if not fit_manifest_record["exists"]:
                    errors.add("missing_file",
                               f"{label}: missing candidateFitArtifact manifest",
                               path=str(fit_manifest_path), role=label)
                else:
                    if fit_manifest_record["sha256"] != fit_ref.get(
                            "manifestFileSha256"):
                        errors.add("hash_mismatch",
                                   f"{label}: candidateFitArtifact "
                                   "manifestFileSha256 mismatch",
                                   path=str(fit_manifest_path))
                    # candidate_fit listed hashes in the predictions manifest are
                    # also verified by _validate_internal_files above.
                    fit_manifest = _read_json(
                        fit_manifest_path, errors=errors,
                        code="invalid_artifact_manifest", label=label + " candidate_fit")
                    if isinstance(fit_manifest, dict):
                        fit_recorded, fit_computed = _validate_self_hashed_manifest(
                            fit_manifest, fit_manifest_path,
                            label + " candidate_fit", errors)
                        info["candidateFitComputedManifestSha256"] = fit_computed
                        if fit_recorded != fit_ref.get("manifestSha256"):
                            errors.add("manifest_canonical_hash_mismatch",
                                       f"{label}: candidateFitArtifact "
                                       "manifestSha256 mismatch",
                                       path=str(fit_manifest_path))
                        cutoff = fit_manifest.get("trainingCutoff")
                        info["trainingCutoff"] = cutoff
                        if "trainingCutoff" in exp:
                            _check_value(cutoff, exp["trainingCutoff"], label=label,
                                         field="trainingCutoff", errors=errors,
                                         code="cutoff_mismatch",
                                         path=str(fit_manifest_path))
                        fit_payload_path = fit_dir / "payload.json"
                        fit_payload = _read_json(
                            fit_payload_path, errors=errors,
                            code="invalid_artifact_payload",
                            label=label + " candidate_fit"
                        ) if fit_payload_path.is_file() else None
                        if isinstance(fit_payload, dict):
                            info["candidateFitEvidenceKind"] = fit_payload.get(
                                "evidenceKind")
                            info["candidateFitRealHeadsPresent"] = fit_payload.get(
                                "realHeadsPresent")
                            info["candidateFitPayload"] = {
                                "candidateId": fit_payload.get("candidateId"),
                                "candidateVersion": fit_payload.get(
                                    "candidateVersion"),
                                "trainingCutoff": fit_payload.get("trainingCutoff"),
                                "evidenceKind": fit_payload.get("evidenceKind"),
                                "realHeadsPresent": fit_payload.get(
                                    "realHeadsPresent"),
                                "headSourceVersions": fit_payload.get(
                                    "headSourceVersions"),
                            }
                            if "candidateFitPayload" in exp:
                                _check_expected_fields(
                                    fit_payload, exp["candidateFitPayload"],
                                    label=label + " candidate_fit", errors=errors,
                                    code="expected_field_mismatch",
                                    path=str(fit_payload_path))
                            if real_required and (
                                    fit_payload.get("evidenceKind") != "real"
                                    or fit_payload.get("realHeadsPresent") is not True):
                                errors.add("evidence_kind_mismatch",
                                           f"{label}: candidate_fit payload must "
                                           "have evidenceKind=real and "
                                           "realHeadsPresent=true for real run",
                                           path=str(fit_payload_path))
                            if real_required:
                                fit_markers = mek.collect_evidence_markers(
                                    fit_payload, root_label="candidateFitPayload")
                                if fit_markers:
                                    errors.add("synthetic_real_evidence_conflict",
                                               f"{label}: real run rejected "
                                               "fixture/diagnostic-marked "
                                               "candidate_fit payload "
                                               f"({', '.join(fit_markers[:6])})",
                                               path=str(fit_payload_path))
            if "candidateFitArtifact" in exp:
                _check_expected_fields(
                    fit_ref, exp["candidateFitArtifact"], label=label,
                    errors=errors, code="expected_field_mismatch",
                    path=str(manifest_path), fields_prefix="candidateFitArtifact")
        fit_ref_dir = "candidate_fit"
        if isinstance(fit_ref, dict) and isinstance(
                fit_ref.get("directory"), str) and fit_ref.get("directory"):
            candidate = Path(fit_ref["directory"])
            if not candidate.is_absolute() and ".." not in candidate.parts:
                fit_ref_dir = fit_ref["directory"]
        payload_path = Path(directory) / fit_ref_dir / "payload.json"
        if "candidateFitPayload" in exp and not payload_path.is_file():
            errors.add("missing_file",
                       f"{label}: missing candidate_fit payload.json",
                       path=str(payload_path))
    return info


# ---------------------------------------------------------------------------
# Predeclaration validation


def _extract_predecl_fields(payload):
    if not isinstance(payload, dict):
        return {}
    frozen_inputs = payload.get("frozenInputs") if isinstance(
        payload.get("frozenInputs"), dict) else {}
    cutoff = frozen_inputs.get("sourceDbCutoff")
    if cutoff is None:
        cutoff = payload.get("cutoff", payload.get("sourceDbCutoff"))
    scoring_version = payload.get("scoringVersion")
    configs = frozen_inputs.get("scoringConfigurations")
    if not scoring_version and isinstance(configs, dict):
        primary = None
        for entry in configs.values():
            if isinstance(entry, dict) and entry.get("primary") is True:
                primary = entry
                break
        if primary is None:
            primary = configs.get("primary_sleeper")
        if primary is None:
            for entry in configs.values():
                if isinstance(entry, dict) and entry.get("scoringVersion"):
                    primary = entry
                    break
        if isinstance(primary, dict):
            scoring_version = primary.get("scoringVersion")
    thresholds = None
    threshold_block = payload.get("thresholds")
    if isinstance(threshold_block, dict):
        development = threshold_block.get("development")
        if isinstance(development, dict):
            thresholds = development.get("values")
        if thresholds is None and isinstance(threshold_block.get("values"), list):
            thresholds = threshold_block.get("values")
    if thresholds is None:
        frozen_thresholds = payload.get("frozenThresholds")
        if isinstance(frozen_thresholds, dict):
            thresholds = frozen_thresholds.get("values")
    feature_version = frozen_inputs.get("featureVersion")
    return {
        "predeclarationVersion": payload.get("predeclarationVersion"),
        "cutoff": cutoff,
        "scoringVersion": scoring_version,
        "frozenThresholds": thresholds,
        "featureVersion": feature_version,
    }


def _parse_sidecar_hash(text, mode):
    stripped = text.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        keys = (("rawSha256", "rawFileSha256", "sha256")
                if mode == "raw"
                else ("canonicalSha256", "canonicalJsonSha256", "sha256"))
        for key in keys:
            value = parsed.get(key)
            if isinstance(value, str) and value:
                return value
        return None
    if isinstance(parsed, str):
        return parsed.split()[0] if parsed.split() else None
    tokens = stripped.split()
    return tokens[0] if tokens else None


def _validate_predeclaration(paths, expected_section, check_only,
                             real_required, errors):
    info = {}
    predecl_path = paths.get("predeclaration")
    sidecar_path = paths.get("predeclarationSidecar")
    exp = expected_section or {}
    if not isinstance(exp, dict):
        errors.add("invalid_expected_section",
                   "expected.predeclaration must be an object")
        exp = {}
    if predecl_path is None:
        return info
    label = "predeclaration"
    allowed = {
        "sidecarFileName", "sidecarHashMode", "sidecarExpectedHash",
        "rawSha256", "canonicalSha256", "bytes", "sha256", "file",
        "sidecarFileSha256", "sidecarFileBytes", "sidecarFile",
        "predeclarationVersion", "cutoff", "scoringVersion",
        "frozenThresholds", "featureVersion",
    }
    for key in sorted(set(exp) - allowed):
        errors.add("unknown_expected_field",
                   f"expected.predeclaration has unsupported field {key}",
                   field=key)
    mode = exp.get("sidecarHashMode", "raw")
    info = {"path": str(predecl_path), "sidecarPath": str(sidecar_path),
            "sidecarHashMode": mode}
    if mode not in ("raw", "canonical"):
        errors.add("invalid_expected_section",
                   "expected.predeclaration.sidecarHashMode must be 'raw' or "
                   f"'canonical', got {mode!r}")
        mode = "raw"
    file_record = _file_record(predecl_path)
    info["file"] = file_record
    if not file_record["exists"]:
        errors.add("missing_file", "predeclaration file is missing",
                   path=str(predecl_path), role="predeclaration")
    payload = _read_json(
        predecl_path, errors=errors, code="invalid_predeclaration",
        label=label) if file_record["exists"] else None
    if payload is not None and not isinstance(payload, dict):
        errors.add("invalid_predeclaration",
                   "predeclaration file must be a JSON object",
                   path=str(predecl_path))
        payload = None
    raw_sha = file_record["sha256"]
    canonical_sha = canonical_sha256(payload) if payload is not None else None
    info["rawSha256"] = raw_sha
    info["canonicalSha256"] = canonical_sha
    if payload is not None:
        fields = _extract_predecl_fields(payload)
        info.update(fields)
        if not isinstance(fields.get("predeclarationVersion"), str) or not (
                fields.get("predeclarationVersion")):
            errors.add("invalid_predeclaration",
                       "predeclaration missing predeclarationVersion",
                       path=str(predecl_path))
        if not _is_valid_date(fields.get("cutoff")):
            errors.add("invalid_cutoff",
                       "predeclaration has missing/invalid cutoff "
                       f"({fields.get('cutoff')!r})", path=str(predecl_path))
        if not isinstance(fields.get("scoringVersion"), str) or not (
                fields.get("scoringVersion")):
            errors.add("invalid_predeclaration",
                       "predeclaration missing scoringVersion",
                       path=str(predecl_path))
        thresholds = fields.get("frozenThresholds")
        if thresholds is None or not _float_list_equal(
                thresholds, FROZEN_THRESHOLDS):
            errors.add("frozen_threshold_mismatch",
                       "predeclaration frozen thresholds mismatch: expected "
                       f"{list(FROZEN_THRESHOLDS)}, got {thresholds}",
                       path=str(predecl_path))
        for field in ("predeclarationVersion", "cutoff", "scoringVersion",
                      "featureVersion"):
            if field in exp:
                _check_value(fields.get(field, _MISSING), exp[field],
                             label=label, field=field, errors=errors,
                             code=("cutoff_mismatch" if field == "cutoff"
                                   else "version_mismatch"),
                             path=str(predecl_path))
        if "frozenThresholds" in exp and not (
                thresholds is not None and _float_list_equal(
                    thresholds, exp["frozenThresholds"])):
            errors.add("frozen_threshold_mismatch",
                       "predeclaration frozen thresholds mismatch against "
                       f"manifest expected: expected {exp['frozenThresholds']}, "
                       f"got {thresholds}", path=str(predecl_path))
    # File-level expected pins.
    if "rawSha256" in exp:
        _check_value(raw_sha, exp["rawSha256"], label=label,
                     field="rawSha256", errors=errors, code="hash_mismatch",
                     path=str(predecl_path))
    if "canonicalSha256" in exp:
        _check_value(canonical_sha, exp["canonicalSha256"], label=label,
                     field="canonicalSha256", errors=errors,
                     code="canonical_hash_mismatch", path=str(predecl_path))
    if "bytes" in exp:
        _check_value(file_record["bytes"], exp["bytes"], label=label,
                     field="bytes", errors=errors, code="bytes_mismatch",
                     path=str(predecl_path))
    if "file" in exp:
        if not isinstance(exp["file"], dict):
            errors.add("invalid_expected_section",
                       f"{label}: expected file must be object")
        else:
            if "sha256" in exp["file"]:
                _check_value(raw_sha, exp["file"]["sha256"], label=label,
                             field="file.sha256", errors=errors,
                             code="hash_mismatch", path=str(predecl_path))
            if "bytes" in exp["file"]:
                _check_value(file_record["bytes"], exp["file"]["bytes"],
                             label=label, field="file.bytes", errors=errors,
                             code="bytes_mismatch", path=str(predecl_path))

    if sidecar_path is None:
        errors.add("missing_required_path",
                   "predeclaration sidecar path could not be resolved",
                   role="predeclarationSidecar")
        return info
    if "sidecarFileName" in exp:
        expected_name = exp["sidecarFileName"]
        if isinstance(expected_name, str) and expected_name:
            if Path(sidecar_path).name != expected_name:
                errors.add("conflicting_argument",
                           f"{label}: sidecar filename {Path(sidecar_path).name} "
                           f"conflicts with expected sidecarFileName "
                           f"{expected_name}", field="sidecarFileName")
        else:
            errors.add("invalid_expected_section",
                       f"{label}: sidecarFileName must be non-empty string")
    sidecar_record = _file_record(sidecar_path)
    info["sidecarFile"] = sidecar_record
    if not sidecar_record["exists"]:
        errors.add("missing_file", "predeclaration sidecar is missing",
                   path=str(sidecar_path), role="predeclarationSidecar")
    sidecar_hash_value = None
    if sidecar_record["exists"]:
        try:
            sidecar_text = Path(sidecar_path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            errors.add("invalid_predeclaration",
                       f"{label}: unreadable sidecar: {exc}",
                       path=str(sidecar_path))
            sidecar_text = ""
        sidecar_hash_value = _parse_sidecar_hash(sidecar_text, mode)
        if not isinstance(sidecar_hash_value, str) or not sidecar_hash_value:
            errors.add("invalid_predeclaration",
                       f"{label}: sidecar does not contain a {mode} hash",
                       path=str(sidecar_path))
        else:
            expected_mode_hash = raw_sha if mode == "raw" else canonical_sha
            if sidecar_hash_value != expected_mode_hash:
                errors.add(
                    "sidecar_hash_mismatch",
                    f"{label}: sidecar {mode} hash mismatch: sidecar "
                    f"{sidecar_hash_value}, computed {expected_mode_hash}",
                    path=str(sidecar_path), field="sidecarExpectedHash")
    info["sidecarHashValue"] = sidecar_hash_value
    if "sidecarExpectedHash" in exp:
        expected_mode_hash = raw_sha if mode == "raw" else canonical_sha
        _check_value(sidecar_hash_value, exp["sidecarExpectedHash"],
                     label=label, field="sidecarExpectedHash", errors=errors,
                     code="sidecar_hash_mismatch", path=str(sidecar_path))
        if exp["sidecarExpectedHash"] != expected_mode_hash:
            errors.add("sidecar_hash_mismatch",
                       f"{label}: sidecarExpectedHash does not match computed "
                       f"{mode} hash {expected_mode_hash}",
                       path=str(sidecar_path), field="sidecarExpectedHash")
    if "sidecarFileSha256" in exp:
        _check_value(sidecar_record["sha256"], exp["sidecarFileSha256"],
                     label=label, field="sidecarFileSha256", errors=errors,
                     code="hash_mismatch", path=str(sidecar_path))
    if "sidecarFileBytes" in exp:
        _check_value(sidecar_record["bytes"], exp["sidecarFileBytes"],
                     label=label, field="sidecarFileBytes", errors=errors,
                     code="bytes_mismatch", path=str(sidecar_path))
    if "sidecarFile" in exp:
        if not isinstance(exp["sidecarFile"], dict):
            errors.add("invalid_expected_section",
                       f"{label}: expected sidecarFile must be object")
        else:
            if "sha256" in exp["sidecarFile"]:
                _check_value(sidecar_record["sha256"],
                             exp["sidecarFile"]["sha256"], label=label,
                             field="sidecarFile.sha256", errors=errors,
                             code="hash_mismatch", path=str(sidecar_path))
            if "bytes" in exp["sidecarFile"]:
                _check_value(sidecar_record["bytes"],
                             exp["sidecarFile"]["bytes"], label=label,
                             field="sidecarFile.bytes", errors=errors,
                             code="bytes_mismatch", path=str(sidecar_path))
    return info


# ---------------------------------------------------------------------------
# Preflight resolution / validation


def _manifest_paths(manifest, base_dir, errors):
    paths = {}
    raw_paths = manifest.get("paths")
    if not isinstance(raw_paths, dict):
        errors.add("invalid_manifest", "run manifest paths must be an object")
        return paths
    for role in sorted(set(raw_paths) - PATH_ROLES):
        errors.add("unknown_manifest_path_role",
                   f"run manifest paths has unsupported role {role}",
                   role=role)
    for role, value in raw_paths.items():
        if role not in PATH_ROLES:
            continue
        if not isinstance(value, str) or not value:
            errors.add("invalid_manifest_path",
                       f"run manifest path role {role} must be a non-empty "
                       "string", role=role)
            continue
        paths[role] = _resolve(base_dir, value)
    return paths


def _resolve_predecl_sidecar(paths, expected, overrides, base_dir, errors):
    exp = expected.get("predeclaration") if isinstance(
        expected.get("predeclaration"), dict) else {}
    if overrides.get("predeclaration_sidecar") is not None:
        sidecar = _resolve(base_dir, overrides["predeclaration_sidecar"])
    elif paths.get("predeclarationSidecar") is not None:
        sidecar = paths["predeclarationSidecar"]
    elif paths.get("predeclaration") is not None:
        name = exp.get("sidecarFileName") or (
            Path(paths["predeclaration"]).name + ".sha256")
        sidecar = Path(paths["predeclaration"]).parent / name
    else:
        sidecar = None
    return sidecar


def _resolve_overrides(base_dir, overrides, runner, errors):
    overrides = dict(overrides or {})
    # Shared dataset root / directory conflict handling.
    shared_root = (_resolve(base_dir, overrides["shared_dataset_root"])
                   if overrides.get("shared_dataset_root") is not None else None)
    shared_dir = (_resolve(base_dir, overrides["shared_dir"])
                  if overrides.get("shared_dir") is not None else None)
    if shared_root is not None and shared_dir is not None:
        default_dir = (shared_root / "dataset" / "full_prepared").resolve()
        if shared_dir.resolve() != default_dir:
            errors.add("conflicting_argument",
                       "--shared-dataset-root and --shared-dir conflict: "
                       f"{shared_root} implies {default_dir}, got {shared_dir}",
                       field="sharedDatasetDir")
    if shared_root is not None:
        shared_dir = (shared_root / "dataset" / "full_prepared").resolve()
    elif shared_dir is not None:
        if (shared_dir.name == "full_prepared"
                and shared_dir.parent.name == "dataset"):
            shared_root = shared_dir.parent.parent.resolve()
        else:
            errors.add("conflicting_argument",
                       "--shared-dir must be <root>/dataset/full_prepared "
                       "unless --shared-dataset-root is also supplied",
                       field="sharedDatasetRoot")
    result = {}
    if shared_root is not None:
        result["sharedDatasetRoot"] = shared_root
    if shared_dir is not None:
        result["sharedDatasetDir"] = shared_dir
    if overrides.get("shared_reports_dir") is not None:
        result["sharedReportsDir"] = _resolve(
            base_dir, overrides["shared_reports_dir"])
    elif shared_root is not None:
        result["sharedReportsDir"] = (shared_root / "reports").resolve()
    # Simple path overrides.
    simple = {
        "artifact_root": "artifactRoot",
        "task2_reference": "task2Reference",
        "task2_dir": "task2DevDraws",
        "task3_dir": "task3ForestExport",
        "task7_dir": "task7RealHeads",
        "predeclaration": "predeclaration",
    }
    for key, role in simple.items():
        if overrides.get(key) is not None:
            result[role] = _resolve(base_dir, overrides[key])
    # Scratch / temp alias conflict.
    scratch = overrides.get("scratch_dir")
    temp = overrides.get("temp_dir")
    scratch_path = _resolve(base_dir, scratch) if scratch is not None else None
    temp_path = _resolve(base_dir, temp) if temp is not None else None
    if scratch_path is not None and temp_path is not None and (
            scratch_path != temp_path):
        errors.add("conflicting_argument",
                   "--scratch-dir and --temp-dir conflict: "
                   f"{scratch_path} != {temp_path}", field="scratchDir")
    if scratch_path is not None:
        result["scratchDir"] = scratch_path
    elif temp_path is not None:
        result["scratchDir"] = temp_path
    # Output root / runner output directory conflict.
    output_root = (_resolve(base_dir, overrides["output_root"])
                   if overrides.get("output_root") is not None else None)
    output_dir = (_resolve(base_dir, overrides["output_dir"])
                  if overrides.get("output_dir") is not None else None)
    if output_root is not None and output_dir is not None:
        expected_dir = (output_root / RUNNER_OUTPUT_DIR[runner]).resolve()
        if output_dir.resolve() != expected_dir:
            errors.add("conflicting_argument",
                       "--output-root and --output-dir conflict: "
                       f"{output_root} implies {expected_dir}, got {output_dir}",
                       field="outputDir")
    if output_root is not None:
        result["outputRoot"] = output_root
        result["outputDir"] = (output_root / RUNNER_OUTPUT_DIR[runner]).resolve()
        result["outputDirExplicit"] = True
    elif output_dir is not None:
        result["outputDir"] = output_dir
        result["outputRoot"] = output_dir.parent.resolve()
        result["outputDirExplicit"] = True
    return result


def _effective_settings(runner, manifest, overrides, errors):
    settings = dict(RUNNER_DEFAULTS[runner])
    sources = {key: "built-in-default" for key in settings}
    defaults = (manifest or {}).get("runnerDefaults")
    if defaults is not None:
        if not isinstance(defaults, dict):
            errors.add("invalid_manifest",
                       "run manifest runnerDefaults must be an object")
        else:
            for runner_key, values in defaults.items():
                if runner_key not in SUPPORTED_RUNNERS:
                    errors.add("invalid_manifest",
                               f"runnerDefaults has unsupported runner "
                               f"{runner_key}")
                    continue
                if not isinstance(values, dict):
                    errors.add("invalid_manifest",
                               f"runnerDefaults.{runner_key} must be an object")
                    continue
                allowed_settings = set(RUNNER_DEFAULTS[runner_key])
                for key in sorted(set(values) - allowed_settings):
                    errors.add("invalid_manifest",
                               f"runnerDefaults.{runner_key} has unsupported "
                               f"setting {key}")
            if isinstance(defaults.get(runner), dict):
                for key, value in defaults[runner].items():
                    if key in settings:
                        settings[key] = value
                        sources[key] = "manifest.runnerDefaults"
    for key in list(settings):
        override_key = {
            "drawCount": "draw_count",
            "bootstrapReplicates": "bootstrap_replicates",
            "bootstrapSeed": "bootstrap_seed",
            "limit": "limit",
            "skipExport": "skip_export",
        }.get(key)
        if override_key and overrides.get(override_key) is not None:
            settings[key] = overrides[override_key]
            sources[key] = "cli"
    for key in ("drawCount", "bootstrapReplicates", "bootstrapSeed", "limit"):
        if key not in settings:
            continue
        value = settings[key]
        if key == "bootstrapSeed":
            if not isinstance(value, int) or isinstance(value, bool):
                errors.add("invalid_runner_setting",
                           f"runner setting {key} must be an integer")
        elif not isinstance(value, int) or isinstance(value, bool) or (
                value < 0):
            errors.add("invalid_runner_setting",
                       f"runner setting {key} must be a non-negative integer")
        elif key != "limit" and value <= 0:
            errors.add("invalid_runner_setting",
                       f"runner setting {key} must be positive")
    if "skipExport" in settings and not isinstance(settings["skipExport"], bool):
        errors.add("invalid_runner_setting",
                   "runner setting skipExport must be boolean")
    return settings, sources


def _identity_input_content(inputs, paths):
    shared = inputs.get("sharedDataset") or {}
    fit = inputs.get("fitArtifacts") or {}
    comparator = inputs.get("comparator") or {}
    components = inputs.get("componentPredictions") or {}
    predecl = inputs.get("predeclaration") or {}

    def file_hashes(records):
        out = {}
        if not isinstance(records, dict):
            return out
        for name in sorted(records):
            rec = records[name]
            if isinstance(rec, dict):
                out[name] = {
                    "exists": bool(rec.get("exists")),
                    "sha256": rec.get("sha256"),
                    "bytes": rec.get("bytes"),
                }
        return out

    fit_content = {}
    for role in sorted(fit):
        rec = fit[role]
        manifest_file = rec.get("manifestFile") or {}
        fit_content[role] = {
            "manifestFileSha256": manifest_file.get("sha256"),
            "manifestFileBytes": manifest_file.get("bytes"),
            "manifestSha256": rec.get("manifestSha256"),
            "artifactContractVersion": rec.get("artifactContractVersion"),
            "candidateId": rec.get("candidateId"),
            "candidateVersion": rec.get("candidateVersion"),
            "featureVersion": rec.get("featureVersion"),
            "scoringVersion": rec.get("scoringVersion"),
            "trainingCutoff": rec.get("trainingCutoff"),
            "files": file_hashes(rec.get("files")),
            "payload": rec.get("payload") or {},
        }
    task2 = components.get("task2DevDraws") or {}
    task3 = components.get("task3ForestExport") or {}
    task7 = components.get("task7RealHeads") or {}
    task7_files = dict(task7.get("files") or {})
    if task7.get("expectedFileChecks"):
        task7_files = {**task7_files, **file_hashes(
            {name: rec for name, rec in task7["expectedFileChecks"].items()
             if name not in task7_files})}
    content = {
        "sharedDataset": {
            "files": file_hashes(shared.get("files")),
            "reportFiles": file_hashes(shared.get("reportFiles")),
            "datasetVersion": shared.get("datasetVersion"),
            "splitManifestVersion": shared.get("splitManifestVersion"),
            "featureVersion": shared.get("featureVersion"),
            "scoringVersion": shared.get("scoringVersion"),
            "cutoff": shared.get("cutoff"),
            "frozenThresholds": shared.get("frozenThresholds"),
        },
        "fitArtifacts": fit_content,
        "comparator": {
            "sha256": comparator.get("sha256"),
            "bytes": comparator.get("bytes"),
            "comparisonVersion": comparator.get("comparisonVersion"),
            "candidateId": comparator.get("candidateId"),
            "candidateVersion": comparator.get("candidateVersion"),
            "scoringVersion": comparator.get("scoringVersion"),
            "featureVersion": comparator.get("featureVersion"),
            "drawCount": comparator.get("drawCount"),
            "thresholds": comparator.get("thresholds"),
        } if comparator else {},
        "componentPredictions": {
            "task2DevDraws": {
                "manifestFileSha256": task2.get("manifestFileSha256"),
                "manifestSha256": task2.get("manifestSha256"),
                "artifactContractVersion": task2.get("artifactContractVersion"),
                "candidateId": task2.get("candidateId"),
                "candidateVersion": task2.get("candidateVersion"),
                "payloadCandidateVersion": task2.get("payloadCandidateVersion"),
                "exportVersion": task2.get("exportVersion"),
                "featureVersion": task2.get("featureVersion"),
                "scoringVersion": task2.get("scoringVersion"),
                "trainingCutoff": task2.get("trainingCutoff"),
                "drawCount": task2.get("drawCount"),
                "files": file_hashes(task2.get("files")),
            } if task2 else {},
            "task3ForestExport": {
                "manifestFileSha256": task3.get("manifestFileSha256"),
                "manifestSha256": task3.get("manifestSha256"),
                "artifactContractVersion": task3.get("artifactContractVersion"),
                "candidateId": task3.get("candidateId"),
                "candidateVersion": task3.get("candidateVersion"),
                "exportVersion": task3.get("exportVersion"),
                "featureVersion": task3.get("featureVersion"),
                "scoringVersion": task3.get("scoringVersion"),
                "drawCount": task3.get("drawCount"),
                "caseCount": task3.get("caseCount"),
                "foldCutoffs": task3.get("foldCutoffs"),
                "trainingCutoff": task3.get("trainingCutoff"),
                "files": file_hashes(task3.get("files")),
            } if task3 else {},
            "task7RealHeads": {
                "manifestFileSha256": task7.get("manifestFileSha256"),
                "predictionsContractVersion": task7.get(
                    "predictionsContractVersion"),
                "candidateId": task7.get("candidateId"),
                "candidateVersion": task7.get("candidateVersion"),
                "featureVersion": task7.get("featureVersion"),
                "scoringVersion": task7.get("scoringVersion"),
                "drawCount": task7.get("drawCount"),
                "caseCount": task7.get("caseCount"),
                "evidenceKind": task7.get("evidenceKind"),
                "realHeadsPresent": task7.get("realHeadsPresent"),
                "trainingCutoff": task7.get("trainingCutoff"),
                "candidateFitArtifact": task7.get("candidateFitArtifact"),
                "candidateFitManifestFileSha256": task7.get(
                    "candidateFitManifestFileSha256"),
                "candidateFitManifestSha256": task7.get(
                    "candidateFitManifestSha256"),
                "files": file_hashes(task7_files),
            } if task7 else {},
        },
        "predeclaration": {
            "rawSha256": predecl.get("rawSha256"),
            "canonicalSha256": predecl.get("canonicalSha256"),
            "sidecarFile": file_hashes(
                {"sidecar": predecl.get("sidecarFile") or {}}).get("sidecar"),
            "sidecarHashMode": predecl.get("sidecarHashMode"),
            "sidecarHashValue": predecl.get("sidecarHashValue"),
            "predeclarationVersion": predecl.get("predeclarationVersion"),
            "cutoff": predecl.get("cutoff"),
            "scoringVersion": predecl.get("scoringVersion"),
            "featureVersion": predecl.get("featureVersion"),
            "frozenThresholds": predecl.get("frozenThresholds"),
        } if predecl else {},
    }
    return content


def _cross_validate(inputs, paths, settings, runner, errors):
    shared = inputs.get("sharedDataset") or {}
    shared_scoring = shared.get("scoringVersion")
    shared_feature = shared.get("featureVersion")
    shared_cutoff = shared.get("cutoff")
    fit = inputs.get("fitArtifacts") or {}
    comparator = inputs.get("comparator") or {}
    components = inputs.get("componentPredictions") or {}
    predecl = inputs.get("predeclaration") or {}
    task2 = components.get("task2DevDraws") or {}
    task3 = components.get("task3ForestExport") or {}
    task7 = components.get("task7RealHeads") or {}

    def version_check(label, info, *, check_scoring=True,
                      check_feature=True, cutoff_key="trainingCutoff"):
        if not info:
            return
        if check_scoring and info.get("scoringVersion") is not None and (
                shared_scoring and info.get("scoringVersion") != shared_scoring):
            errors.add("version_mismatch",
                       f"{label}: scoringVersion {info.get('scoringVersion')} "
                       f"disagrees with shared dataset {shared_scoring}")
        if check_feature and info.get("featureVersion") is not None and (
                shared_feature and info.get("featureVersion") != shared_feature):
            errors.add("version_mismatch",
                       f"{label}: featureVersion {info.get('featureVersion')} "
                       f"disagrees with shared dataset {shared_feature}")
        cutoff = info.get(cutoff_key)
        if cutoff is not None and shared_cutoff:
            if not _is_valid_date(cutoff):
                errors.add("invalid_cutoff",
                           f"{label}: invalid cutoff {cutoff!r}")
            elif cutoff > shared_cutoff:
                errors.add("cutoff_mismatch",
                           f"{label}: cutoff {cutoff} is after shared dataset "
                           f"cutoff {shared_cutoff}")

    for role, rec in sorted(fit.items()):
        version_check(f"fit artifact {role}", rec,
                      check_scoring=(role != "task7CandidateFit"),
                      cutoff_key="trainingCutoff")
        if role == "task7CandidateFit":
            payload_cutoff = (rec.get("payload") or {}).get("trainingCutoff")
            if payload_cutoff is not None and rec.get("trainingCutoff") is not None:
                if payload_cutoff != rec.get("trainingCutoff"):
                    errors.add("cutoff_mismatch",
                               "fit artifact task7CandidateFit payload cutoff "
                               "disagrees with manifest cutoff")
    if comparator:
        version_check("task2 comparator reference", comparator,
                      cutoff_key="cutoff")
    for label, rec in (("task2 dev-draws", task2),
                       ("task3 task8-export", task3),
                       ("task7 real-head predictions", task7)):
        if rec:
            version_check(label, rec, cutoff_key="trainingCutoff")
    if predecl:
        if predecl.get("scoringVersion") and shared_scoring and (
                predecl.get("scoringVersion") != shared_scoring):
            errors.add("version_mismatch",
                       "predeclaration scoringVersion disagrees with shared "
                       f"dataset ({predecl.get('scoringVersion')} != "
                       f"{shared_scoring})")
        if predecl.get("featureVersion") and shared_feature and (
                predecl.get("featureVersion") != shared_feature):
            errors.add("version_mismatch",
                       "predeclaration featureVersion disagrees with shared "
                       f"dataset ({predecl.get('featureVersion')} != "
                       f"{shared_feature})")
        if predecl.get("cutoff") and shared_cutoff and (
                predecl.get("cutoff") != shared_cutoff):
            errors.add("cutoff_mismatch",
                       "predeclaration cutoff disagrees with shared dataset "
                       f"cutoff ({predecl.get('cutoff')} != {shared_cutoff})")
    # Cross-check task7 predictions manifest candidateFitArtifact against the
    # artifactRoot candidate_fit artifact when both were validated.
    if task7 and fit.get("task7CandidateFit"):
        fit7 = fit["task7CandidateFit"]
        ref = task7.get("candidateFitArtifact") or {}
        fit_manifest_record = fit7.get("manifestFile") or {}
        if not fit_manifest_record.get("exists"):
            # Missing fit artifacts were already reported; do not cascade.
            ref = None
        if isinstance(ref, dict):
            if ref.get("manifestFileSha256") != (
                    fit7.get("manifestFile") or {}).get("sha256"):
                errors.add("hash_mismatch",
                           "task7 predictions candidateFitArtifact "
                           "manifestFileSha256 disagrees with artifactRoot "
                           "candidate_fit artifact_manifest.json")
            if ref.get("manifestSha256") != fit7.get("manifestSha256"):
                errors.add("manifest_canonical_hash_mismatch",
                           "task7 predictions candidateFitArtifact "
                           "manifestSha256 disagrees with artifactRoot "
                           "candidate_fit manifest")
            if task7.get("trainingCutoff") != fit7.get("trainingCutoff"):
                errors.add("cutoff_mismatch",
                           "task7 predictions candidate_fit cutoff disagrees "
                           "with artifactRoot candidate_fit cutoff")
    if task2 and task3 and task7:
        for label, rec in (("task2 dev-draws", task2),
                           ("task3 task8-export", task3)):
            if rec.get("drawCount") != shared_draw_count(settings, runner):
                errors.add("version_mismatch",
                           f"{label}: drawCount {rec.get('drawCount')} does "
                           "not match runner drawCount "
                           f"{shared_draw_count(settings, runner)}")
    if runner == "task8-real-components":
        draw_count = settings.get("drawCount")
        if task7 and task7.get("drawCount") != draw_count:
            errors.add("version_mismatch",
                       "task7 real-head predictions: drawCount "
                       f"{task7.get('drawCount')} does not match runner "
                       f"drawCount {draw_count}")


def shared_draw_count(settings, runner):
    # Helper kept separate so task7's draw count stays a replay setting, while
    # task8 component exports must all agree with its fixed comparison count.
    return settings.get("drawCount") if runner == "task8-real-components" else 320


def _validate_output_and_boundaries(paths, *, runner, check_only, overwrite,
                                    resume, allow_existing_output,
                                    report_output, errors):
    output_dir = paths.get("outputDir")
    scratch_dir = paths.get("scratchDir")
    info = {"output": {}, "scratch": {}}
    if output_dir is not None:
        output_dir = Path(output_dir)
        exists = output_dir.exists()
        is_dir = output_dir.is_dir() if exists else False
        non_empty = bool(is_dir and any(output_dir.iterdir()))
        collision = bool(exists and (not is_dir or non_empty))
        allowed_existing = bool(
            overwrite or (runner == "task7-real-heads" and resume)
            or (check_only and allow_existing_output))
        info["output"] = {
            "path": str(output_dir),
            "relativePath": _identity_path(output_dir,
                                           paths.get("_projectRoot")),
            "exists": exists,
            "isDirectory": is_dir,
            "nonEmpty": non_empty,
            "collision": collision,
            "collisionOverridden": bool(collision and allowed_existing),
        }
        if exists and not is_dir:
            errors.add("output_collision",
                       f"output path exists and is not a directory: "
                       f"{output_dir}", path=str(output_dir))
        elif collision and not allowed_existing:
            errors.add("output_collision",
                       f"output directory is non-empty: {output_dir}; pass "
                       "--overwrite"
                       + (" or --resume" if runner == "task7-real-heads" else "")
                       + " to replace/resume it, or --allow-existing-output "
                       "with --check-inputs", path=str(output_dir))
    if scratch_dir is not None:
        scratch_dir = Path(scratch_dir)
        exists = scratch_dir.exists()
        is_dir = scratch_dir.is_dir() if exists else False
        info["scratch"] = {
            "path": str(scratch_dir),
            "relativePath": _identity_path(scratch_dir,
                                           paths.get("_projectRoot")),
            "exists": exists,
            "isDirectory": is_dir,
        }
        if exists and not is_dir:
            errors.add("scratch_collision",
                       f"scratch path exists and is not a directory: "
                       f"{scratch_dir}", path=str(scratch_dir))
    if output_dir is not None and scratch_dir is not None and _paths_overlap(
            output_dir, scratch_dir):
        errors.add("write_path_overlap",
                   "output directory and scratch directory overlap: "
                   f"{output_dir} <-> {scratch_dir}")
    input_paths = []
    for role, value in sorted(paths.items()):
        if role.startswith("_") or value is None:
            continue
        if role in ("outputRoot", "outputDir", "scratchDir",
                    "task7OutputDir", "task8OutputDir"):
            continue
        input_paths.append((role, Path(value)))
    for write_role, write_path in (("outputDir", output_dir),
                                   ("scratchDir", scratch_dir)):
        if write_path is None:
            continue
        for input_role, input_path in input_paths:
            if _paths_overlap(write_path, input_path):
                errors.add("write_path_overlaps_input",
                           f"{write_role} {write_path} overlaps input role "
                           f"{input_role} {input_path}",
                           role=write_role, inputRole=input_role)
    report_record = None
    if report_output is not None:
        report_path = _resolve(paths.get("_projectRoot") or os.getcwd(),
                               report_output)
        allowed_roots = [p for p in (output_dir, scratch_dir) if p is not None]
        inside = any(
            report_path != Path(root).resolve()
            and report_path.is_relative_to(Path(root).resolve())
            for root in allowed_roots)
        report_record = {
            "path": str(report_path),
            "allowed": inside,
        }
        if not inside:
            errors.add("report_output_outside_designated_paths",
                       "--report-output must be inside the designated "
                       f"output or scratch directory; got {report_path}")
        info["reportOutput"] = report_record
    return info


def build_preflight(runner, *, manifest=None, project_root=None,
                    fallback_project_root=None, overrides=None,
                    check_only=True, overwrite=False, resume=False,
                    allow_existing_output=False,
                    require_evidence_kind=None, report_output=None):
    """Resolve and validate all runner inputs without writing any files."""
    if runner not in SUPPORTED_RUNNERS:
        raise ValueError(f"unsupported replay runner: {runner!r}")
    errors = _Errors()
    overrides = dict(overrides or {})
    manifest_path = None
    manifest_payload = None
    manifest_record = None
    base_dir = None
    manifest_meta = None
    path_base = None
    if manifest is not None:
        manifest_path = Path(manifest).resolve()
        manifest_record = _file_record(manifest_path)
        if not manifest_record["exists"]:
            errors.add("missing_manifest",
                       f"run manifest does not exist: {manifest_path}",
                       path=str(manifest_path))
        manifest_payload = _read_json(
            manifest_path, errors=errors, code="invalid_manifest",
            label="run manifest") if manifest_record["exists"] else None
        if manifest_payload is not None and not isinstance(manifest_payload, dict):
            errors.add("invalid_manifest",
                       "run manifest root must be a JSON object",
                       path=str(manifest_path))
            manifest_payload = None
        if isinstance(manifest_payload, dict):
            for key in sorted(set(manifest_payload) - MANIFEST_TOP_KEYS):
                errors.add("unknown_manifest_field",
                           f"run manifest has unsupported field {key}",
                           field=key)
            if manifest_payload.get("runManifestVersion") != RUN_MANIFEST_VERSION:
                errors.add("manifest_version_mismatch",
                           "run manifest version mismatch: expected "
                           f"{RUN_MANIFEST_VERSION}, got "
                           f"{manifest_payload.get('runManifestVersion')!r}",
                           field="runManifestVersion")
            manifest_id = manifest_payload.get("manifestId")
            if not isinstance(manifest_id, str) or not manifest_id:
                errors.add("invalid_manifest",
                           "run manifest manifestId must be a non-empty string",
                           field="manifestId")
            kind = manifest_payload.get("manifestKind")
            if kind not in MANIFEST_KINDS:
                errors.add("invalid_manifest",
                           "run manifest manifestKind must be one of "
                           f"{list(MANIFEST_KINDS)}, got {kind!r}",
                           field="manifestKind")
            evidence = manifest_payload.get("evidenceKind")
            if evidence not in EVIDENCE_KINDS:
                errors.add("invalid_manifest",
                           "run manifest evidenceKind must be one of "
                           f"{list(EVIDENCE_KINDS)}, got {evidence!r}",
                           field="evidenceKind")
            if kind == "fixture-placeholder":
                if evidence != "fixture":
                    errors.add("evidence_kind_mismatch",
                               "fixture-placeholder manifest must declare "
                               "evidenceKind='fixture'")
                if manifest_payload.get("fixturePlaceholder") is not True:
                    errors.add("invalid_manifest",
                               "fixture-placeholder manifest must set "
                               "fixturePlaceholder=true",
                               field="fixturePlaceholder")
            elif kind == "real":
                if evidence != "real":
                    errors.add("evidence_kind_mismatch",
                               "real manifest must declare evidenceKind='real'")
                if manifest_payload.get("fixturePlaceholder") not in (None, False):
                    errors.add("evidence_kind_mismatch",
                               "real manifest cannot set fixturePlaceholder=true")
                run_markers = mek.collect_evidence_markers(
                    manifest_payload, root_label="runManifest")
                if run_markers:
                    errors.add("synthetic_real_evidence_conflict",
                               "real run manifest rejected explicitly "
                               "fixture/diagnostic markers "
                               f"({', '.join(run_markers[:6])})",
                               field="evidenceKind")
            if not isinstance(manifest_payload.get("description"), str) or not (
                    manifest_payload.get("description")):
                errors.add("invalid_manifest",
                           "run manifest description must be a non-empty string",
                           field="description")
            if not isinstance(manifest_payload.get("createdAtUtc"), str) or not (
                    manifest_payload.get("createdAtUtc")):
                errors.add("invalid_manifest",
                           "run manifest createdAtUtc must be a non-empty string",
                           field="createdAtUtc")
            supported = manifest_payload.get("supportedRunners")
            if not isinstance(supported, list) or not supported or any(
                    item not in SUPPORTED_RUNNERS for item in supported):
                errors.add("invalid_manifest",
                           "run manifest supportedRunners must be a non-empty "
                           f"list drawn from {list(SUPPORTED_RUNNERS)}",
                           field="supportedRunners")
            elif len(set(supported)) != len(supported):
                errors.add("invalid_manifest",
                           "run manifest supportedRunners contains duplicates",
                           field="supportedRunners")
            elif runner not in supported:
                errors.add("runner_not_supported",
                           f"run manifest does not support runner {runner}; "
                           f"supported={supported}", field="supportedRunners")
            checksum_semantics = manifest_payload.get("checksumSemantics")
            if checksum_semantics is None:
                errors.add(
                    "missing_checksum_semantics",
                    "run manifest must label raw-file SHA-256 and "
                    "canonical-JSON SHA-256 fields via checksumSemantics",
                    field="checksumSemantics")
            elif not isinstance(checksum_semantics, dict):
                errors.add("invalid_checksum_semantics",
                           "run manifest checksumSemantics must be an object",
                           field="checksumSemantics")
            else:
                for key in sorted(set(checksum_semantics)
                                  - CHECKSUM_SEMANTICS_KEYS):
                    errors.add("invalid_checksum_semantics",
                               f"checksumSemantics has unsupported field {key}",
                               field=f"checksumSemantics.{key}")
                for key in ("raw-file-sha256", "canonical-json-sha256"):
                    items = checksum_semantics.get(key)
                    if not isinstance(items, list) or not items or any(
                            not isinstance(item, str) or not item
                            for item in items):
                        errors.add(
                            "invalid_checksum_semantics",
                            f"checksumSemantics.{key} must be a non-empty "
                            "list of field descriptions", field=key)
                sidecar_mode = checksum_semantics.get("sidecarModeField")
                if sidecar_mode != "expected.predeclaration.sidecarHashMode":
                    errors.add(
                        "invalid_checksum_semantics",
                        "checksumSemantics.sidecarModeField must be "
                        "'expected.predeclaration.sidecarHashMode'",
                        field="sidecarModeField")
                if "note" in checksum_semantics and (
                        not isinstance(checksum_semantics["note"], str)
                        or not checksum_semantics["note"]):
                    errors.add("invalid_checksum_semantics",
                               "checksumSemantics.note must be a non-empty "
                               "string", field="note")
            path_base = manifest_payload.get("pathBase")
            if path_base not in ("manifest", "projectRoot"):
                errors.add("invalid_manifest",
                           "run manifest pathBase must be 'manifest' or "
                           f"'projectRoot', got {path_base!r}",
                           field="pathBase")
            manifest_root_value = manifest_payload.get("projectRoot")
            manifest_root = None
            if manifest_root_value is not None:
                if not isinstance(manifest_root_value, str) or not (
                        manifest_root_value):
                    errors.add("invalid_manifest",
                               "run manifest projectRoot must be a non-empty "
                               "string", field="projectRoot")
                else:
                    manifest_root = _resolve(manifest_path.parent,
                                             manifest_root_value)
            explicit_project_root = None
            if project_root is not None:
                explicit_project_root = Path(project_root).resolve()
            if path_base == "manifest":
                base_dir = manifest_path.parent.resolve()
                if explicit_project_root is not None and (
                        explicit_project_root != base_dir):
                    errors.add("conflicting_argument",
                               "--project-root conflicts with a manifest using "
                               f"pathBase='manifest' (manifest root {base_dir}, "
                               f"requested {explicit_project_root})",
                               field="projectRoot")
            elif path_base == "projectRoot":
                base_dir = explicit_project_root or manifest_root or (
                    manifest_path.parent.resolve())
            else:
                base_dir = explicit_project_root or manifest_root or (
                    manifest_path.parent.resolve())
            if manifest_root is not None and path_base == "projectRoot" and (
                    explicit_project_root is None):
                base_dir = manifest_root
            manifest_meta = {
                "path": str(manifest_path),
                "rawFileSha256": manifest_record["sha256"],
                "bytes": manifest_record["bytes"],
                "runManifestVersion": manifest_payload.get("runManifestVersion"),
                "manifestId": manifest_payload.get("manifestId"),
                "manifestKind": manifest_payload.get("manifestKind"),
                "evidenceKind": manifest_payload.get("evidenceKind"),
                "description": manifest_payload.get("description"),
                "createdAtUtc": manifest_payload.get("createdAtUtc"),
                "pathBase": path_base,
                "projectRoot": (str(manifest_root)
                                if manifest_root is not None else None),
                "supportedRunners": supported if isinstance(supported, list)
                else None,
                "fixturePlaceholder": manifest_payload.get("fixturePlaceholder"),
                "checksumConvention": manifest_payload.get(
                    "checksumConvention"),
                "checksumSemantics": manifest_payload.get(
                    "checksumSemantics"),
            }
    else:
        if project_root is not None:
            base_dir = Path(project_root).resolve()
        elif fallback_project_root is not None:
            base_dir = Path(fallback_project_root).resolve()
        else:
            base_dir = Path(__file__).resolve().parent.parent

    if base_dir is None:
        base_dir = Path(manifest).resolve().parent if manifest is not None else (
            Path(fallback_project_root).resolve()
            if fallback_project_root is not None
            else Path(__file__).resolve().parent.parent)

    expected = {}
    if isinstance(manifest_payload, dict):
        raw_expected = manifest_payload.get("expected")
        if raw_expected is not None and not isinstance(raw_expected, dict):
            errors.add("invalid_manifest",
                       "run manifest expected must be an object")
        elif isinstance(raw_expected, dict):
            for key in sorted(set(raw_expected) - EXPECTED_TOP_KEYS):
                errors.add("unknown_expected_field",
                           f"run manifest expected has unsupported section "
                           f"{key}", field=key)
            expected = raw_expected

    # Resolve paths from manifest and explicit overrides.
    paths = {}
    manifest_paths = {}
    if isinstance(manifest_payload, dict):
        manifest_paths = _manifest_paths(manifest_payload, base_dir, errors)
        paths.update(manifest_paths)
    override_paths = _resolve_overrides(base_dir, overrides, runner, errors)
    override_output_dir = override_paths.pop("outputDir", None)
    output_dir_explicit = bool(override_paths.pop("outputDirExplicit", False))
    for role in PATH_ROLES:
        if role in override_paths:
            paths[role] = override_paths[role]
    if override_output_dir is not None:
        paths["outputDir"] = Path(override_output_dir).resolve()
    # Derived shared paths (manifest or explicit).
    shared_root = paths.get("sharedDatasetRoot")
    shared_dir = paths.get("sharedDatasetDir")
    if shared_root is not None and shared_dir is None:
        shared_dir = (Path(shared_root) / "dataset" / "full_prepared").resolve()
        paths["sharedDatasetDir"] = shared_dir
    elif shared_root is not None and shared_dir is not None:
        default_dir = (Path(shared_root) / "dataset" / "full_prepared").resolve()
        if Path(shared_dir).resolve() != default_dir:
            errors.add("conflicting_argument",
                       "manifest sharedDatasetDir conflicts with "
                       f"sharedDatasetRoot: {shared_root} implies {default_dir}, "
                       f"got {shared_dir}", field="sharedDatasetDir")
    if shared_root is None and shared_dir is not None:
        if (Path(shared_dir).name == "full_prepared"
                and Path(shared_dir).parent.name == "dataset"):
            shared_root = Path(shared_dir).parent.parent.resolve()
            paths["sharedDatasetRoot"] = shared_root
    if shared_root is not None and paths.get("sharedReportsDir") is None:
        paths["sharedReportsDir"] = (
            Path(shared_root) / "reports").resolve()

    # Output directory derivation: explicit-mode defaults first, then a
    # manifest's outputRoot / runner-specific output directory.
    if manifest is None:
        if runner == "task7-real-heads":
            for role, relative in (
                    ("artifactRoot", "implementation/artifacts/part2"),
                    ("task2Reference",
                     "implementation/artifacts/part2/task2-direct/summaries/"
                     "simulator-comparison.json")):
                if paths.get(role) is None:
                    paths[role] = _resolve(base_dir, relative)
        if runner == "task8-real-components":
            for role, relative in (
                    ("task2DevDraws",
                     "implementation/artifacts/part2/task2-direct/summaries"),
                    ("task3ForestExport",
                     "implementation/artifacts/part2/task3-forest/summaries"),
                    ("task7RealHeads",
                     "implementation/artifacts/part2/task7-real-heads")):
                if paths.get(role) is None:
                    paths[role] = _resolve(base_dir, relative)
        if paths.get("outputRoot") is None:
            paths["outputRoot"] = _resolve(
                base_dir, "implementation/artifacts/replay-runs")
        if paths.get("outputDir") is None:
            paths["outputDir"] = (
                Path(paths["outputRoot"]) / RUNNER_OUTPUT_DIR[runner]).resolve()
    else:
        if output_dir_explicit:
            # CLI --output-root/--output-dir replaces manifest output defaults.
            paths.pop("task7OutputDir", None)
            paths.pop("task8OutputDir", None)
        if paths.get("outputRoot") is not None:
            for specific_role, specific_runner in (
                    ("task7OutputDir", "task7-real-heads"),
                    ("task8OutputDir", "task8-real-components")):
                specific_value = paths.get(specific_role)
                if specific_value is None:
                    continue
                expected_value = (
                    Path(paths["outputRoot"])
                    / RUNNER_OUTPUT_DIR[specific_runner]).resolve()
                if Path(specific_value).resolve() != expected_value:
                    errors.add(
                        "conflicting_argument",
                        f"manifest {specific_role} conflicts with outputRoot: "
                        f"expected {expected_value}, got "
                        f"{Path(specific_value).resolve()}",
                        field=specific_role)
        if paths.get("outputDir") is None:
            specific_role = ("task7OutputDir" if runner == "task7-real-heads"
                             else "task8OutputDir")
            specific_value = paths.get(specific_role)
            if specific_value is not None:
                paths["outputDir"] = Path(specific_value).resolve()
            elif paths.get("outputRoot") is not None:
                paths["outputDir"] = (
                    Path(paths["outputRoot"]) / RUNNER_OUTPUT_DIR[runner]
                ).resolve()
        if paths.get("outputRoot") is None and paths.get("outputDir") is not None:
            paths["outputRoot"] = Path(paths["outputDir"]).parent.resolve()

    # Required roles per runner.
    required_roles = {
        "task7-real-heads": {
            "sharedDatasetRoot": "sharedDatasetRoot",
            "artifactRoot": "artifactRoot",
            "task2Reference": "task2Reference",
            "predeclaration": "predeclaration",
            "scratchDir": "scratchDir",
            "outputDir": "outputDir",
        },
        "task8-real-components": {
            "sharedDatasetRoot": "sharedDatasetRoot",
            "task2DevDraws": "task2DevDraws",
            "task3ForestExport": "task3ForestExport",
            "task7RealHeads": "task7RealHeads",
            "predeclaration": "predeclaration",
            "scratchDir": "scratchDir",
            "outputDir": "outputDir",
        },
    }[runner]
    for role, label in required_roles.items():
        if paths.get(role) is None:
            errors.add("missing_required_path",
                       f"missing required path role {label}", role=role)
    # Sidecar role resolution.
    paths["predeclarationSidecar"] = _resolve_predecl_sidecar(
        paths, expected, overrides, base_dir, errors)
    paths["_projectRoot"] = base_dir

    # Evidence-kind requirement.
    manifest_kind = (manifest_payload or {}).get("manifestKind")
    manifest_evidence = (manifest_payload or {}).get("evidenceKind")
    if require_evidence_kind is not None:
        if require_evidence_kind not in EVIDENCE_KINDS:
            errors.add("invalid_argument",
                       "--require-evidence-kind must be 'real' or 'fixture'")
        elif manifest_evidence is not None and (
                manifest_evidence != require_evidence_kind):
            errors.add("evidence_kind_mismatch",
                       f"run manifest evidenceKind {manifest_evidence!r} does "
                       f"not satisfy --require-evidence-kind "
                       f"{require_evidence_kind!r}")
        elif manifest is None:
            # Explicit-mode fixture paths have no manifest evidence kind;
            # callers must use a manifest for a declarative fixture check.
            pass
    check_only_effective = bool(check_only)
    real_required = bool(
        (not check_only_effective)
        or manifest_kind == "real"
        or require_evidence_kind == "real")
    if manifest_kind == "fixture-placeholder" and not check_only_effective:
        errors.add("fixture_manifest_not_runnable",
                   "fixture-placeholder run manifest is for preflight/tests "
                   "only; use a real manifest to execute a replay runner")

    settings, settings_sources = _effective_settings(
        runner, manifest_payload, overrides, errors)

    # Validate input roles.
    inputs = {}
    inputs["sharedDataset"] = _validate_shared_dataset(
        paths, expected.get("sharedDataset"), runner, errors)
    inputs["fitArtifacts"] = _validate_fit_artifacts(
        paths, expected.get("fitArtifacts"), check_only_effective,
        real_required, errors)
    if paths.get("task2Reference") is not None or (
            isinstance(expected.get("comparator"), dict)
            and expected["comparator"].get("task2Reference")):
        comparator_expected = None
        if "comparator" in expected:
            if isinstance(expected.get("comparator"), dict):
                comparator_expected = expected["comparator"].get(
                    "task2Reference")
            else:
                errors.add("invalid_expected_section",
                           "expected.comparator must be an object")
        if paths.get("task2Reference") is None:
            errors.add("missing_required_path",
                       "missing required task2 comparator reference",
                       role="task2Reference")
        else:
            inputs["comparator"] = _validate_comparator(
                paths, comparator_expected, errors)
    components_expected = expected.get("componentPredictions")
    if components_expected is not None and not isinstance(
            components_expected, dict):
        errors.add("invalid_expected_section",
                   "expected.componentPredictions must be an object")
        components_expected = {}
    elif components_expected is None:
        components_expected = {}
    for key in sorted(set(components_expected) - {
            "task2DevDraws", "task3ForestExport", "task7RealHeads"}):
        errors.add("unknown_expected_field",
                   f"expected.componentPredictions has unsupported field {key}",
                   field=key)
    component_infos = {}
    validate_task2 = bool(
        runner == "task8-real-components" or paths.get("task2DevDraws") is not None
        or "task2DevDraws" in components_expected)
    validate_task3 = bool(
        runner == "task8-real-components" or paths.get("task3ForestExport") is not None
        or "task3ForestExport" in components_expected)
    validate_task7 = bool(
        runner == "task8-real-components" or paths.get("task7RealHeads") is not None
        or "task7RealHeads" in components_expected)
    if validate_task2:
        component_infos["task2DevDraws"] = _validate_task2_dev_draws(
            paths, components_expected.get("task2DevDraws"),
            check_only_effective, real_required, errors)
    if validate_task3:
        component_infos["task3ForestExport"] = _validate_task3_forest_export(
            paths, components_expected.get("task3ForestExport"),
            check_only_effective, real_required, errors)
    if validate_task7:
        component_infos["task7RealHeads"] = _validate_task7_real_heads(
            paths, components_expected.get("task7RealHeads"),
            check_only_effective, real_required, errors)
    inputs["componentPredictions"] = component_infos
    inputs["predeclaration"] = _validate_predeclaration(
        paths, expected.get("predeclaration"), check_only_effective,
        real_required, errors)

    _cross_validate(inputs, paths, settings, runner, errors)

    boundary_info = _validate_output_and_boundaries(
        paths, runner=runner, check_only=check_only_effective,
        overwrite=bool(overwrite), resume=bool(resume),
        allow_existing_output=bool(allow_existing_output),
        report_output=report_output, errors=errors)

    # Build identity payload independent of the absolute root location.
    input_content = _identity_input_content(inputs, paths)
    input_digest = canonical_sha256(input_content)
    output_relative = None
    scratch_relative = None
    if paths.get("outputDir") is not None:
        output_relative = _identity_path(paths["outputDir"], base_dir)
    if paths.get("scratchDir") is not None:
        scratch_relative = _identity_path(paths["scratchDir"], base_dir)
    manifest_id = ((manifest_payload or {}).get("manifestId")
                   if isinstance(manifest_payload, dict)
                   else "explicit-arguments")
    manifest_version = ((manifest_payload or {}).get("runManifestVersion")
                        if isinstance(manifest_payload, dict)
                        else None)
    identity = {
        "runManifestVersion": manifest_version,
        "manifestId": manifest_id,
        "manifestKind": manifest_kind or "explicit-arguments",
        "evidenceKind": manifest_evidence or (
            require_evidence_kind or "unspecified"),
        "runner": runner,
        "runnerSettings": settings,
        "inputContent": input_content,
        "inputDigest": input_digest,
        "outputRelativePath": output_relative,
        "scratchRelativePath": scratch_relative,
    }
    identity["bundleIdentity"] = canonical_sha256({
        "runManifestVersion": identity["runManifestVersion"],
        "manifestId": identity["manifestId"],
        "manifestKind": identity["manifestKind"],
        "evidenceKind": identity["evidenceKind"],
        "runner": runner,
        "runnerSettings": settings,
        "inputDigest": input_digest,
        "outputRelativePath": output_relative,
        "scratchRelativePath": scratch_relative,
    })
    identity["identitySha256"] = canonical_sha256(identity)

    resolved_paths = {}
    for role in sorted(PATH_ROLES | {"outputDir"}):
        value = paths.get(role)
        if value is not None and isinstance(value, (str, Path)):
            resolved_paths[role] = str(value)
    # Include any custom manifest path roles already resolved above.
    report = {
        "preflightVersion": PREFLIGHT_VERSION,
        "ok": not errors.items,
        "runner": runner,
        "checkOnly": check_only_effective,
        "manifest": manifest_meta,
        "projectRoot": str(base_dir),
        "resolvedPaths": resolved_paths,
        "runnerSettings": settings,
        "runnerSettingsSources": settings_sources,
        "inputs": inputs,
        "identity": identity,
        "identitySha256": identity["identitySha256"],
        "output": boundary_info.get("output", {}),
        "scratch": boundary_info.get("scratch", {}),
        "reportOutput": boundary_info.get("reportOutput"),
        "errors": errors.items,
        "warnings": errors.warnings,
    }
    return report


# ---------------------------------------------------------------------------
# CLI/script helpers


def add_manifest_arguments(parser, *, runner=None, include_runner=False):
    """Add portable manifest/path/preflight flags to an argparse parser."""
    if include_runner:
        parser.add_argument(
            "--runner", choices=SUPPORTED_RUNNERS, required=True,
            help="Experimental replay runner to preflight")
    parser.add_argument(
        "--manifest", type=Path,
        help="Versioned run manifest JSON (" + RUN_MANIFEST_VERSION + ")")
    parser.add_argument(
        "--project-root", type=Path,
        help="Project root used to resolve relative paths (manifest "
             "pathBase='projectRoot' override, or explicit-args root)")
    parser.add_argument("--shared-dataset-root", dest="shared_dataset_root")
    parser.add_argument(
        "--shared-dir", "--shared-dataset-dir", dest="shared_dir",
        help="Shared dataset directory; must be "
             "<sharedDatasetRoot>/dataset/full_prepared")
    parser.add_argument("--shared-reports-dir", dest="shared_reports_dir")
    parser.add_argument("--artifact-root", dest="artifact_root")
    parser.add_argument("--task2-reference", dest="task2_reference")
    parser.add_argument("--task2-dir", dest="task2_dir")
    parser.add_argument("--task3-dir", dest="task3_dir")
    parser.add_argument("--task7-dir", dest="task7_dir")
    parser.add_argument("--predeclaration", dest="predeclaration")
    parser.add_argument("--predeclaration-sidecar",
                        dest="predeclaration_sidecar")
    parser.add_argument("--scratch-dir", dest="scratch_dir")
    parser.add_argument("--temp-dir", dest="temp_dir",
                        help="Alias for --scratch-dir (task 7 compatibility)")
    parser.add_argument("--output-root", dest="output_root")
    parser.add_argument("--output-dir", dest="output_dir")
    parser.add_argument(
        "--require-evidence-kind", choices=EVIDENCE_KINDS,
        dest="require_evidence_kind",
        help="Fail unless manifest evidenceKind matches")
    parser.add_argument(
        "--check-inputs", action="store_true",
        help="Resolve and validate all inputs without fitting or writing "
             "runner outputs")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Alias for --check-inputs")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow replacing/using a non-empty output dir")
    parser.add_argument(
        "--allow-existing-output", action="store_true",
        help="With --check-inputs, do not treat a non-empty output dir as a "
             "collision")
    parser.add_argument(
        "--report-output", type=Path,
        help="Optional path inside the designated output/scratch root for the "
             "preflight JSON report (written only on success)")
    return parser


def overrides_from_namespace(options):
    keys = (
        "shared_dataset_root", "shared_dir", "shared_reports_dir",
        "artifact_root", "task2_reference", "task2_dir", "task3_dir",
        "task7_dir", "predeclaration", "predeclaration_sidecar",
        "scratch_dir", "temp_dir", "output_root", "output_dir",
        "draw_count", "bootstrap_replicates", "bootstrap_seed", "limit",
        "skip_export",
    )
    out = {}
    for key in keys:
        value = getattr(options, key, None)
        if isinstance(value, Path):
            value = str(value)
        if value is not None:
            out[key] = value
    return out


def is_check_only(options):
    return bool(getattr(options, "check_inputs", False)
                or getattr(options, "dry_run", False))


def preflight_from_args(runner, options, *, fallback_project_root=None):
    return build_preflight(
        runner,
        manifest=getattr(options, "manifest", None),
        project_root=getattr(options, "project_root", None),
        fallback_project_root=fallback_project_root,
        overrides=overrides_from_namespace(options),
        check_only=is_check_only(options),
        overwrite=bool(getattr(options, "overwrite", False)),
        resume=bool(getattr(options, "resume", False)),
        allow_existing_output=bool(
            getattr(options, "allow_existing_output", False)),
        require_evidence_kind=getattr(options, "require_evidence_kind", None),
        report_output=getattr(options, "report_output", None),
    )


def write_preflight_report(report, report_output):
    """Write a preflight report only when valid and inside a designated root."""
    if not report.get("ok"):
        raise ReplayPreflightError(report)
    record = report.get("reportOutput")
    if report_output is None:
        return None
    if not isinstance(record, dict) or not record.get("allowed"):
        raise ValueError(
            "--report-output is not inside the designated output/scratch path")
    path = Path(record["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return {
        "path": str(path),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "bytes": len(text.encode("utf-8")),
    }


def raise_for_preflight(report):
    if not report.get("ok"):
        raise ReplayPreflightError(report)
    return report


def finish_check_inputs(report, report_output=None):
    """Check-only completion: write report on success, raise on errors."""
    if not report.get("ok"):
        raise ReplayPreflightError(report)
    report["reportWritten"] = write_preflight_report(report, report_output)
    return report


def cli_command(options):
    """Dispatch for ``ml replay-check-inputs``."""
    runner = getattr(options, "runner", None)
    report = build_preflight(
        runner,
        manifest=getattr(options, "manifest", None),
        project_root=getattr(options, "project_root", None),
        fallback_project_root=None,
        overrides=overrides_from_namespace(options),
        check_only=True,
        overwrite=bool(getattr(options, "overwrite", False)),
        resume=False,
        allow_existing_output=bool(
            getattr(options, "allow_existing_output", False)),
        require_evidence_kind=getattr(options, "require_evidence_kind", None),
        report_output=getattr(options, "report_output", None),
    )
    if not report.get("ok"):
        raise ReplayPreflightError(report)
    report["reportWritten"] = write_preflight_report(
        report, getattr(options, "report_output", None))
    return report
