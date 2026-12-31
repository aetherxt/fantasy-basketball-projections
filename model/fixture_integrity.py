"""Fixture and support-manifest integrity verification and A09c regeneration.

This module implements the C07 checksum policy:

* active fixture and support ``SHA256SUMS`` lists are verified with
  ``raw-file-sha256`` semantics from their documented root (local directory,
  except documented shared root-relative manifests such as the B03a fixture);
* a stale active checksum, missing listed file, malformed/duplicate entry or
  unlisted file in the A09c fixture package fails explicitly;
* the A09c synthetic contract fixture is validated against the deterministic
  builder in :mod:`model.ml_counts_oof` using frozen generator
  inputs (players_per_date=2, draw_count=8, include_opportunity=False,
  seed=9090) and explicit synthetic/non-real markers;
* ``regenerate-a09c --write`` regenerates the contract bytes from that builder
  and recomputes only the applicable contract entry in ``SHA256SUMS`` (after
  validating every other listed file), so a checksum is never edited to bless
  semantically stale fixture bytes;
* historical source/fixture manifests that intentionally record prior frozen
  bytes (integration source manifests, copy manifests, archived shared
  dependency digests) are excluded from live-source comparison only with
  documented archive context and immutable self-sidecar verification.  They
  are never rewritten.

Checksum semantics follow :mod:`model.checksums`: SHA256SUMS
entries and ordinary ``.sha256`` sidecars are raw-file digests, except the
explicitly documented canonical-JSON Part I task 5 predeclaration sidecar.

CLI (JSON output, read-only unless writing an explicit output/regeneration)::

    python -m model.fixture_integrity verify
    python -m model.fixture_integrity verify-a09c
    python -m model.fixture_integrity regenerate-a09c --check
    python -m model.fixture_integrity regenerate-a09c --write
    python -m model.fixture_integrity verify-source-manifest \
        MANIFEST.json --root PROJECT_ROOT
    python -m model.fixture_integrity manifest \
        --root PROJECT_ROOT --output MANIFEST.json

Exit codes: 0 success/all active manifests valid (or regeneration completed),
1 an active mismatch/stale fixture/blocker, 2 invalid input/usage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from . import checksums


A09C_REPORT_VERSION = "goal-corrective-c07-a09c-verification-1"
PROJECT_REPORT_VERSION = "goal-corrective-c07-fixture-integrity-report-1"
MANIFEST_VERSION = "goal-corrective-c07-fixture-integrity-manifest-1"

A09C_REL_DIR = "model/fixtures/a09c"
FIXTURE_ROOT_REL = "model/fixtures"
# Frozen fixture manifests written before the package rename record the
# historical fixture root.  Resolve that recorded prefix to the current
# fixture directory while verifying the recorded bytes and digests unchanged.
LEGACY_FIXTURE_ROOT_REL = "fantasy_projections/fixtures"
A09C_CONTRACT_NAME = "synthetic_fold_contract.json"
A09C_CHECKSUM_NAME = "SHA256SUMS"
A09C_README_NAME = "README.md"

# Frozen deterministic generator inputs from the A09c README/builder.
A09C_GENERATOR_PARAMS = {
    "players_per_date": 2,
    "draw_count": 8,
    "include_opportunity": False,
    "zero_stat": None,
    "seed": 9090,
}
A09C_EXPECTED_CONSTANTS = {
    "schemaVersion": "a09c-synthetic-fold-contract-1",
    "fixtureVersion": "a09c-synthetic-fold-fixture-1",
    "syntheticOnly": True,
    "notRealEvidence": True,
    "notRealOof": True,
    "evidenceKind": "synthetic_fixture_only_not_real_oof",
}
A09C_REQUIRED_FILE_SET = frozenset({
    A09C_README_NAME,
    A09C_CONTRACT_NAME,
})

_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")

# Root-relative support manifests with an explicitly documented root.
ROOT_RELATIVE_MANIFESTS = {
    "implementation/goal-corrective-b-shared-20261223-041941/fixtures/b03a/SHA256SUMS": {
        "root": "implementation/goal-corrective-b-shared-20261223-041941",
        "documentedIn": (
            "implementation/goal-corrective-b03a-case-provenance-membership-"
            "20261223-081019.md and implementation/followup-main-verification-"
            "20261223-094954/checksum-findings.txt (entries fixtures/b03a/... "
            "and manifest/... verified from the shared root)"),
    },
}

# Historical frozen source manifests: immutable records of prior source and
# fixture bytes.  Their own sidecars are verified, but they are intentionally
# excluded from live-source comparison; new manifests are published instead.
HISTORICAL_SOURCE_MANIFESTS = {
    "implementation/integration-source-manifest-git-20261227-093247.json": (
        "historical standalone repository snapshot; verify its archived "
        "checksum without comparing it to the current working tree"),
    "implementation/integration-source-manifest-scratch-20261227-085513.json": (
        "historical source manifest superseded by the standalone Git setup "
        "and runbook relocation"),
    "implementation/integration-source-manifest-layout-20261227-084233.json": (
        "historical layout manifest, superseded by the temporary-directory "
        "portability update"),
    "implementation/integration-source-manifest-20261222T132741Z.json": (
        "historical integration source manifest for the 20261222T132741Z "
        "snapshot; records prior frozen source/fixture hashes and is retained "
        "immutable (see implementation/merge-20261222-210553.md and the "
        "historical-work archive inventory); publish a new manifest for the "
        "current live tree instead of comparing or rewriting this record"),
    "implementation/integration-source-manifest-20261222T201006Z.json": (
        "historical integration source manifest for the 20261222T201006Z "
        "snapshot; records prior frozen source/fixture hashes and is retained "
        "immutable (see implementation/merge-20261222-210553.md and the "
        "historical-work archive inventory); publish a new manifest for the "
        "current live tree instead of comparing or rewriting this record"),
    "implementation/integration-source-manifest-followup-20261223T094346Z.json": (
        "historical follow-up integration source manifest for the "
        "20261223T094346Z snapshot; records prior frozen source/fixture hashes "
        "(including the pre-C07 A09c fixture/SHA256SUMS bytes) and is retained "
        "immutable (see implementation/merge-20261223-101609.md and the "
        "historical-work archive inventory); publish a new manifest for the "
        "current live tree instead of comparing or rewriting this record"),
    "implementation/integration-source-manifest-d51-20261227-083143.json": (
        "historical D51 source manifest, superseded by the project layout "
        "reorganization"),
    "implementation/integration-source-manifest-d-20261227-051122.json": (
        "historical D debug-batch source manifest; superseded by the D51 "
        "saved-snapshot performance merge"),
    "implementation/integration-source-manifest-c-20261224T182720Z.json": (
        "historical C-goal integration source manifest for the "
        "20261224T182720Z snapshot; records the pre-D live source/fixture "
        "hashes from implementation/merge-20261224-192318.md and is retained "
        "immutable after the corrective D promotion (see "
        "implementation/merge-20261226-163115.md and "
        "implementation/artifacts/main-promotion-d-20261226-163115/manifest.json, "
        "whose pre-promotion-source.tar.gz preserves the pre-D bytes of the "
        "changed files); publish a new manifest for the current live tree "
        "instead of comparing or rewriting this record"),
}

CANONICAL_SIDECARS = {
    "implementation/part-1-task-5-replay-audit-predeclaration-20261220-043607.json.sha256": (
        "Part I task 5 predeclaration sidecar is canonical-json-sha256 per "
        "replay_origin.load_predeclaration and README/usage checksum contract"),
}

HISTORICAL_ARCHIVE_INVENTORY = (
    "implementation/artifacts/historical-work-archive/inventory.json")
A03A_SHARED_DEPENDENCY_CONTEXT = (
    "historical sharedDependencies record prior frozen bytes from the retired "
    "A09c/A03b/A16a shared directory; B09 documented that exact archived bytes "
    "are recoverable by hash from "
    "implementation/artifacts/historical-work-archive/inventory.json "
    "(implementation/goal-corrective-b09-portable-fixtures-20261223-054233.md)")

# Directories/patterns scanned by verify_project.  All discovered SHA256SUMS
# are verified for integrity; classification distinguishes live fixtures,
# durable support artifacts, shared contract support and archived records.
_SHA_SCAN_ROOTS = (
    ("model/fixtures", "active_fixture"),
    ("implementation/fixtures", "active_support"),
    ("implementation/artifacts", "active_artifact_support"),
)
_SHARED_DIR_RE = re.compile(r"^implementation/goal-corrective-.*-shared-.*$")
_CHECKPOINT_DIR_RE = re.compile(
    r"^implementation/(goal-corrective-checkpoint.*|followup-main-verification-.*)$")


class FixtureIntegrityError(ValueError):
    """Raised for invalid verification/regeneration input."""


def _utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path):
    return checksums.raw_file_sha256(path)


def _normalize_relative_path(name):
    text = str(name).strip()
    if not text:
        raise ValueError("empty relative path")
    text = text.replace("\\", "/")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise ValueError(f"absolute path not allowed: {name!r}")
    while text.startswith("./"):
        text = text[2:]
    pure = PurePosixPath(text)
    if not pure.parts or any(part in ("..", "") for part in pure.parts):
        raise ValueError(f"path escapes manifest root: {name!r}")
    return pure.as_posix()


def _resolve_recorded_fixture_path(root, relative_path):
    """Resolve a manifest-recorded fixture path across the package rename.

    Frozen manifests (for example ``a03a/export_manifest.json``) keep their
    recorded ``fantasy_projections/fixtures/...`` prefix.  Map that prefix to
    the current ``model/fixtures/...`` directory for digest verification; the
    manifest bytes and listed digests are never rewritten.
    """
    if relative_path == LEGACY_FIXTURE_ROOT_REL or relative_path.startswith(
            LEGACY_FIXTURE_ROOT_REL + "/"):
        suffix = relative_path[len(LEGACY_FIXTURE_ROOT_REL):].lstrip("/")
        return root / FIXTURE_ROOT_REL / suffix
    return root / relative_path


def _problem(code, message, **details):
    item = {"code": str(code), "message": str(message)}
    for key, value in details.items():
        if value is not None:
            item[key] = value
    return item


def _code_list(problems):
    return [item["code"] for item in problems]


def parse_sha256sums(path):
    """Parse a sha256sum file into validated entries plus parse errors."""
    path = Path(path)
    result = {
        "path": str(path),
        "entries": [],
        "errors": [],
    }
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        result["errors"].append(_problem(
            "checksum_manifest_read_error", str(error)))
        return result
    seen = set()
    for line_number, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        line = raw.strip()
        parts = line.split(None, 1)
        if len(parts) != 2:
            result["errors"].append(_problem(
                "malformed_checksum_line",
                f"line {line_number} must be '<64-hex>  <relative-path>'",
                line=line_number))
            continue
        digest = parts[0].strip()
        if not _HEX64.match(digest):
            result["errors"].append(_problem(
                "invalid_checksum_digest",
                f"line {line_number} has invalid SHA-256 digest",
                line=line_number))
            continue
        listed = parts[1].strip()
        binary = False
        if listed.startswith("*"):
            binary = True
            listed = listed[1:].strip()
        try:
            normalized = _normalize_relative_path(listed)
        except ValueError as error:
            result["errors"].append(_problem(
                "invalid_checksum_path", str(error), line=line_number))
            continue
        if normalized in seen:
            result["errors"].append(_problem(
                "duplicate_checksum_entry",
                f"duplicate SHA256SUMS entry for {normalized}",
                line=line_number, path=normalized))
            continue
        seen.add(normalized)
        result["entries"].append({
            "line": line_number,
            "digest": digest.lower(),
            "path": normalized,
            "listedName": listed,
            "binary": binary,
        })
    return result


def resolve_manifest_root(checksum_path, project_root, entries=None):
    """Resolve the documented root for a SHA256SUMS file.

    Local manifests resolve to their own directory.  Explicit policy overrides
    handle documented root-relative manifests, and shared ``fixtures/<id>``
    manifests whose entries are ``fixtures/...``, ``manifest/...`` or
    ``contract/...`` resolve to the shared root (the grandparent of the
    fixtures package).  Returns ``(root, root_basis, root_relative)``.
    """
    path = Path(checksum_path).resolve()
    project_root = Path(project_root).resolve()
    try:
        relative = path.relative_to(project_root).as_posix()
    except ValueError:
        relative = None
    if relative in ROOT_RELATIVE_MANIFESTS:
        policy = ROOT_RELATIVE_MANIFESTS[relative]
        root = (project_root / policy["root"]).resolve()
        return root, {
            "kind": "documented_root_relative",
            "documentedRoot": policy["root"],
            "documentedIn": policy["documentedIn"],
        }, root != path.parent.resolve()
    if entries is None:
        entries = parse_sha256sums(path)["entries"]
    names = [entry["path"] for entry in entries]
    if path.parent.parent.name == "fixtures":
        shared_root = path.parents[2].resolve()
        if _is_relative_to(shared_root, project_root):
            shared_rel = shared_root.relative_to(project_root).as_posix()
            if _SHARED_DIR_RE.match(shared_rel) and names and all(
                    name.startswith(("fixtures/", "manifest/", "contract/"))
                    for name in names):
                return shared_root, {
                    "kind": "shared_root_relative_fixture_manifest",
                    "documentedRoot": shared_rel,
                    "documentedIn": (
                        "shared contract/fixture manifest entries are recorded "
                        "relative to the shared root (fixtures/..., manifest/..., "
                        "contract/...) and verified from that root"),
                }, True
    own_dir = path.parent.resolve()
    return own_dir, {
        "kind": "manifest_directory",
        "documentedRoot": own_dir.relative_to(project_root).as_posix()
        if _is_relative_to(own_dir, project_root) else str(own_dir),
    }, False


def _is_relative_to(path, base):
    try:
        Path(path).resolve().relative_to(Path(base).resolve())
        return True
    except ValueError:
        return False


def verify_sha256sums(checksum_path, *, root=None, root_basis=None,
                      require_complete_files=False,
                      extra_required_files=(),
                      classification="active_fixture"):
    """Verify every entry in a SHA256SUMS manifest from its root."""
    checksum_path = Path(checksum_path).resolve()
    parsed = parse_sha256sums(checksum_path)
    root = Path(root).resolve() if root is not None else checksum_path.parent.resolve()
    report = {
        "checksumPath": str(checksum_path),
        "classification": classification,
        "root": str(root),
        "rootRelative": root != checksum_path.parent.resolve(),
        "rootBasis": root_basis,
        "entryCount": len(parsed["entries"]),
        "verified": 0,
        "missing": [],
        "mismatched": [],
        "parseErrors": parsed["errors"],
        "unlisted": [],
        "entries": [],
        "problems": list(parsed["errors"]),
    }
    for entry in parsed["entries"]:
        target = root / entry["path"]
        row = {
            "line": entry["line"],
            "path": entry["path"],
            "listedDigest": entry["digest"],
        }
        if not target.is_file():
            row["status"] = "missing"
            report["missing"].append(entry["path"])
            report["problems"].append(_problem(
                "manifest_entry_missing",
                f"{entry['path']} listed in {checksum_path} is missing",
                path=entry["path"]))
        else:
            computed = _sha256_file(target)
            row["computedDigest"] = computed
            row["bytes"] = target.stat().st_size
            if computed == entry["digest"]:
                row["status"] = "ok"
                report["verified"] += 1
            else:
                row["status"] = "mismatch"
                report["mismatched"].append(entry["path"])
                report["problems"].append(_problem(
                    "manifest_entry_mismatch",
                    f"{entry['path']} checksum mismatch: listed "
                    f"{entry['digest']}, computed {computed}",
                    path=entry["path"], listed=entry["digest"],
                    computed=computed))
        report["entries"].append(row)
    listed = {entry["path"] for entry in parsed["entries"]}
    required = set(A09C_REQUIRED_FILE_SET if classification == "a09c_fixture"
                   else ()) | set(extra_required_files)
    for required_name in sorted(required - listed):
        report["problems"].append(_problem(
            "required_manifest_entry_absent",
            f"{checksum_path} does not list required file {required_name}",
            path=required_name))
    if require_complete_files:
        actual = sorted(
            path.relative_to(root).as_posix()
            for path in root.rglob("*")
            if path.is_file()
            and path.name != "SHA256SUMS"
            and "__pycache__" not in path.parts
            and not path.name.endswith(".pyc")
            and not path.name.startswith("."))
        report["unlisted"] = sorted(set(actual) - listed)
        for unlisted in report["unlisted"]:
            report["problems"].append(_problem(
                "unlisted_fixture_file",
                f"{unlisted} exists under {root} but is not listed in "
                f"{checksum_path}",
                path=unlisted))
    report["ok"] = not report["problems"]
    return report


def _fixture_contract_bytes(contract, mo):
    return (json.dumps(
        mo._json_clean(contract), ensure_ascii=False, allow_nan=False,
        sort_keys=True, indent=2) + "\n").encode("utf-8")


def _build_a09c_contract(mo):
    """Build the A09c fixture and contract with explicitly frozen inputs."""
    fixture = mo.build_synthetic_fold_fixture(**A09C_GENERATOR_PARAMS)
    contract = mo.build_synthetic_fold_contract(fixture)
    return fixture, contract


def _validate_a09c_builder_output(fixture, contract, mo, mf, model_module,
                                  mr):
    """Validate semantic markers/identity of freshly built synthetic data."""
    problems = []
    metadata = fixture.get("metadata") or {}
    for source, value in (
            ("fixture.metadata", metadata),
            ("contract", contract)):
        for field, expected in A09C_EXPECTED_CONSTANTS.items():
            # fixture metadata uses fixtureVersion="a09c-synthetic-fold-fixture-1"
            if source == "fixture.metadata" and field == "schemaVersion":
                continue
            if value.get(field) != expected:
                problems.append(_problem(
                    "builder_non_synthetic_identity",
                    f"{source}.{field}={value.get(field)!r} does not equal "
                    f"required {expected!r}",
                    field=field))
    if metadata.get("syntheticOnly") is not True or \
            metadata.get("notRealEvidence") is not True or \
            metadata.get("notRealOof") is not True:
        problems.append(_problem(
            "builder_synthetic_flags_missing",
            "builder metadata must explicitly set syntheticOnly/notRealEvidence/"
            "notRealOof true"))
    if metadata.get("seed") != A09C_GENERATOR_PARAMS["seed"]:
        problems.append(_problem(
            "builder_seed_mismatch",
            f"builder metadata seed {metadata.get('seed')!r} != frozen "
            f"{A09C_GENERATOR_PARAMS['seed']}"))
    if metadata.get("caseCount") != len(fixture.get("cases") or []):
        problems.append(_problem(
            "builder_case_count_inconsistent",
            "builder metadata caseCount disagrees with generated cases"))
    if contract.get("featureVersion") != mf.FEATURE_VERSION:
        problems.append(_problem(
            "builder_feature_version_mismatch",
            f"builder featureVersion {contract.get('featureVersion')!r} != "
            f"current ml_features.FEATURE_VERSION {mf.FEATURE_VERSION!r}"))
    if contract.get("featureContractVersion") != \
            mf.CORRECTED_FEATURE_CONTRACT_VERSION:
        problems.append(_problem(
            "builder_feature_contract_version_mismatch",
            f"builder featureContractVersion "
            f"{contract.get('featureContractVersion')!r} != current "
            f"{mf.CORRECTED_FEATURE_CONTRACT_VERSION!r}"))
    expected_scoring = model_module.scoring_version(mr.PRIMARY_WEIGHTS)
    if contract.get("scoringVersion") != expected_scoring:
        problems.append(_problem(
            "builder_scoring_version_mismatch",
            f"builder scoringVersion {contract.get('scoringVersion')!r} != "
            f"current primary scoring version {expected_scoring!r}"))
    recomputed_builder = mo.canonical_sha256({
        "cases": fixture["cases"],
        "outcomes": fixture["outcomes"],
        "revisionRows": fixture["revisionRows"],
    })
    recomputed_exposure = mo.canonical_sha256(fixture["exposureFixtures"])
    if contract.get("builderContentSha256") != recomputed_builder:
        problems.append(_problem(
            "builder_content_sha_mismatch",
            "contract builderContentSha256 disagrees with recomputed canonical "
            "content hash"))
    if contract.get("exposureFixturesContentSha256") != recomputed_exposure:
        problems.append(_problem(
            "builder_exposure_sha_mismatch",
            "contract exposureFixturesContentSha256 disagrees with recomputed "
            "canonical exposure hash"))
    return problems, {
        "recomputedBuilderContentSha256": recomputed_builder,
        "recomputedExposureFixturesContentSha256": recomputed_exposure,
        "fixtureMetadataSeed": metadata.get("seed"),
        "fixtureMetadataCaseCount": metadata.get("caseCount"),
        "fixtureMetadataOutcomeCount": metadata.get("outcomeCount"),
    }


def _validate_recorded_a09c_semantics(recorded):
    """Validate persisted fixture semantics/markers independent of builder."""
    problems = []
    if not isinstance(recorded, dict):
        return [_problem(
            "fixture_invalid_root", "A09c contract JSON must be an object")]
    for field, expected in A09C_EXPECTED_CONSTANTS.items():
        if recorded.get(field) != expected:
            problems.append(_problem(
                "fixture_semantic_mismatch",
                f"recorded {field}={recorded.get(field)!r} does not equal "
                f"required {expected!r}", field=field))
    warning = str(recorded.get("warning") or "")
    if "SYNTHETIC" not in warning.upper() or "NOT REAL" not in warning.upper():
        problems.append(_problem(
            "fixture_warning_missing",
            "recorded fixture warning must explicitly state synthetic "
            "contract data only and not real evidence"))
    counts = recorded.get("counts") or {}
    for field in ("caseCount", "outcomeCount", "revisionRowCount",
                  "exposureFixtureCount", "drawCount", "playersPerDate"):
        value = counts.get(field)
        if not isinstance(value, int) or value <= 0:
            problems.append(_problem(
                "fixture_counts_invalid",
                f"counts.{field}={value!r} must be a positive integer",
                field=field))
    if (counts.get("exposureFixtureCount") is not None
            and counts.get("caseCount") is not None
            and counts.get("exposureFixtureCount") != counts.get("caseCount")):
        problems.append(_problem(
            "fixture_exposure_count_mismatch",
            "exposureFixtureCount must equal caseCount for the synthetic "
            "fixture contract"))
    for field in ("builderContentSha256", "exposureFixturesContentSha256"):
        if not isinstance(recorded.get(field), str) or \
                not _HEX64.match(recorded[field]):
            problems.append(_problem(
                "fixture_content_hash_invalid",
                f"{field} must be a 64-hex canonical SHA-256", field=field))
    example = recorded.get("exampleSyntheticExposureFixture") or {}
    provenance = example.get("provenance") or {}
    if provenance.get("syntheticOnly") is not True or \
            provenance.get("notRealEvidence") is not True:
        problems.append(_problem(
            "fixture_exposure_not_marked_synthetic",
            "exampleSyntheticExposureFixture.provenance must explicitly mark "
            "syntheticOnly/notRealEvidence true"))
    if recorded.get("expectedFoldTrainingEligibility", {}).get(
            "validationOutcomesUsedForFit") is not False:
        problems.append(_problem(
            "fixture_validation_eligibility_invalid",
            "expectedFoldTrainingEligibility.validationOutcomesUsedForFit "
            "must be false"))
    return problems


def verify_a09c_fixture(project_root, *, validate_builder=True):
    """Verify the A09c fixture semantics, builder identity and SHA256SUMS."""
    root = Path(project_root).resolve()
    fixture_dir = root / A09C_REL_DIR
    contract_path = fixture_dir / A09C_CONTRACT_NAME
    checksum_path = fixture_dir / A09C_CHECKSUM_NAME
    readme_path = fixture_dir / A09C_README_NAME
    problems = []
    report = {
        "schemaVersion": A09C_REPORT_VERSION,
        "fixtureDir": str(fixture_dir),
        "contractPath": str(contract_path),
        "checksumPath": str(checksum_path),
        "ok": False,
        "problems": problems,
        "problemCodes": [],
        "checksumMatch": False,
        "listedSha256": None,
        "contractSha256": None,
        "contractBytes": None,
        "builder": None,
        "checksumManifest": None,
    }
    recorded = None
    raw = None
    if not fixture_dir.is_dir():
        problems.append(_problem(
            "fixture_dir_missing", f"A09c fixture directory missing: {fixture_dir}"))
    elif not contract_path.is_file():
        problems.append(_problem(
            "fixture_file_missing",
            f"A09c contract fixture missing: {contract_path}"))
    else:
        raw = contract_path.read_bytes()
        contract_sha = _sha256_bytes(raw)
        report["contractSha256"] = contract_sha
        report["contractBytes"] = len(raw)
        try:
            recorded = checksums.strict_json_loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, TypeError) as error:
            problems.append(_problem(
                "fixture_json_invalid", f"cannot parse A09c contract JSON: {error}"))
        else:
            problems.extend(_validate_recorded_a09c_semantics(recorded))
        if validate_builder:
            from . import ml_counts_oof as mo
            from . import ml_features as mf
            from . import model as model_module
            from . import ml_replay as mr
            fresh_fixture, built = _build_a09c_contract(mo)
            builder_problems, builder_evidence = _validate_a09c_builder_output(
                fresh_fixture, built, mo, mf, model_module, mr)
            problems.extend(builder_problems)
            expected_bytes = _fixture_contract_bytes(built, mo)
            expected_sha = _sha256_bytes(expected_bytes)
            builder_report = {
                "generatorParams": dict(A09C_GENERATOR_PARAMS),
                "expectedContractSha256": expected_sha,
                "expectedContractBytes": len(expected_bytes),
                "builderContentSha256": built.get("builderContentSha256"),
                "exposureFixturesContentSha256": built.get(
                    "exposureFixturesContentSha256"),
                "schemaVersion": built.get("schemaVersion"),
                "fixtureVersion": built.get("fixtureVersion"),
                "featureVersion": built.get("featureVersion"),
                "featureContractVersion": built.get("featureContractVersion"),
                "scoringVersion": built.get("scoringVersion"),
                "syntheticOnly": built.get("syntheticOnly"),
                "notRealEvidence": built.get("notRealEvidence"),
                "notRealOof": built.get("notRealOof"),
                "evidenceKind": built.get("evidenceKind"),
                "warning": built.get("warning"),
                "counts": built.get("counts"),
            }
            builder_report.update(builder_evidence)
            report["builder"] = builder_report
            if recorded is not None:
                if recorded != built:
                    differing = sorted(
                        key for key in set(recorded) | set(built)
                        if recorded.get(key) != built.get(key))
                    problems.append(_problem(
                        "fixture_builder_content_mismatch",
                        "recorded A09c fixture does not equal deterministic "
                        "builder output for frozen generator inputs; "
                        "differing fields: " + ", ".join(differing),
                        differingFields=differing,
                        recordedBuilderContentSha256=recorded.get(
                            "builderContentSha256"),
                        expectedBuilderContentSha256=built.get(
                            "builderContentSha256")))
                if raw != expected_bytes:
                    problems.append(_problem(
                        "fixture_bytes_not_canonical_builder_output",
                        "recorded A09c fixture bytes differ from the exact "
                        "deterministic builder JSON serialization",
                        recordedContractSha256=contract_sha,
                        expectedContractSha256=expected_sha))
    if not readme_path.is_file():
        problems.append(_problem(
            "fixture_readme_missing", f"A09c fixture README missing: {readme_path}"))
    if not checksum_path.is_file():
        problems.append(_problem(
            "checksum_manifest_missing",
            f"A09c SHA256SUMS manifest missing: {checksum_path}"))
    else:
        manifest_report = verify_sha256sums(
            checksum_path, root=fixture_dir,
            root_basis={
                "kind": "manifest_directory",
                "documentedRoot": A09C_REL_DIR,
            },
            require_complete_files=True,
            classification="a09c_fixture")
        # Avoid duplicate generic mismatch reporting in the summary: keep the
        # detailed manifest report and add a precise stale-fixture code.
        entry_map = {entry["path"]: entry for entry in manifest_report["entries"]}
        contract_entry = entry_map.get(A09C_CONTRACT_NAME)
        listed_sha = contract_entry["listedDigest"] if contract_entry else None
        report["listedSha256"] = listed_sha
        report["checksumMatch"] = bool(
            listed_sha is not None and raw is not None
            and listed_sha == report["contractSha256"])
        if contract_entry is None:
            problems.append(_problem(
                "fixture_not_in_checksum_manifest",
                f"{A09C_CONTRACT_NAME} is not listed in {checksum_path}"))
        elif raw is not None and listed_sha != report["contractSha256"]:
            problems.append(_problem(
                "stale_fixture_checksum",
                f"{A09C_CONTRACT_NAME} SHA256SUMS entry is stale: listed "
                f"{listed_sha}, computed {report['contractSha256']}",
                listed=listed_sha, computed=report["contractSha256"]))
        for item in manifest_report["problems"]:
            # The stale digest above and unlisted README/file-set issues are
            # reported explicitly; retain other manifest issues verbatim.
            if item["code"] == "manifest_entry_mismatch" and \
                    item.get("path") == A09C_CONTRACT_NAME:
                continue
            if item["code"] == "unlisted_fixture_file" and \
                    item.get("path") == A09C_CONTRACT_NAME:
                continue
            problems.append(item)
        report["checksumManifest"] = manifest_report
    unique_problems = []
    seen = set()
    for item in problems:
        key = (item["code"], item["message"])
        if key in seen:
            continue
        seen.add(key)
        unique_problems.append(item)
    report["problems"] = unique_problems
    report["problemCodes"] = _code_list(unique_problems)
    report["ok"] = not unique_problems
    return report


def _atomic_write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp",
        delete=False)
    try:
        with handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(handle.name, path)
    except Exception:
        try:
            os.unlink(handle.name)
        except OSError:
            pass
        raise


def _updated_checksum_manifest_bytes(checksum_path, contract_name, new_digest):
    """Return updated SHA256SUMS bytes replacing only contract_name entry."""
    text = Path(checksum_path).read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    newline = "\n"
    replaced = False
    updated = []
    seen = set()
    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            updated.append(raw if raw.endswith(("\n", "\r")) else raw + newline)
            continue
        parts = stripped.split(None, 1)
        if len(parts) != 2:
            raise FixtureIntegrityError(
                f"malformed SHA256SUMS line: {raw!r}")
        listed = parts[1].strip()
        if listed.startswith("*"):
            listed = listed[1:].strip()
        normalized = _normalize_relative_path(listed)
        if normalized in seen:
            raise FixtureIntegrityError(
                f"duplicate SHA256SUMS entry for {normalized}")
        seen.add(normalized)
        if normalized == contract_name:
            updated.append(f"{new_digest}  {contract_name}{newline}")
            replaced = True
        else:
            updated.append(raw if raw.endswith(("\n", "\r")) else raw + newline)
    if not replaced:
        if updated and not updated[-1].endswith(("\n", "\r")):
            updated[-1] += newline
        updated.append(f"{new_digest}  {contract_name}{newline}")
    return "".join(updated).encode("utf-8")


def regenerate_a09c_fixture(project_root, *, write=False):
    """Verify or deterministically regenerate the A09c fixture + checksum.

    ``write=False`` is a check/dry run.  ``write=True`` requires a valid
    current builder output with explicit synthetic identity, preserves every
    other SHA256SUMS entry after verifying those files, writes canonical
    builder bytes and updates only the synthetic_fold_contract.json digest.
    """
    root = Path(project_root).resolve()
    fixture_dir = root / A09C_REL_DIR
    contract_path = fixture_dir / A09C_CONTRACT_NAME
    checksum_path = fixture_dir / A09C_CHECKSUM_NAME
    from . import ml_counts_oof as mo
    from . import ml_features as mf
    from . import model as model_module
    from . import ml_replay as mr
    problems = []
    report = {
        "schemaVersion": "goal-corrective-c07-a09c-regeneration-1",
        "fixtureDir": str(fixture_dir),
        "writeRequested": bool(write),
        "ok": False,
        "needsRegeneration": False,
        "contractBytesChanged": False,
        "checksumChanged": False,
        "changedFiles": [],
        "oldContractSha256": None,
        "newContractSha256": None,
        "oldListedSha256": None,
        "newListedSha256": None,
        "oldBuilderContentSha256": None,
        "newBuilderContentSha256": None,
        "problems": problems,
        "problemCodes": [],
        "before": None,
        "after": None,
    }
    fresh_fixture, built = _build_a09c_contract(mo)
    builder_problems, builder_evidence = _validate_a09c_builder_output(
        fresh_fixture, built, mo, mf, model_module, mr)
    problems.extend(builder_problems)
    new_bytes = _fixture_contract_bytes(built, mo)
    new_contract_sha = _sha256_bytes(new_bytes)
    report["newContractSha256"] = new_contract_sha
    report["newBuilderContentSha256"] = built.get("builderContentSha256")
    report["builder"] = {
        "generatorParams": dict(A09C_GENERATOR_PARAMS),
        "builderContentSha256": built.get("builderContentSha256"),
        "exposureFixturesContentSha256": built.get(
            "exposureFixturesContentSha256"),
        "schemaVersion": built.get("schemaVersion"),
        "featureVersion": built.get("featureVersion"),
        "featureContractVersion": built.get("featureContractVersion"),
        "scoringVersion": built.get("scoringVersion"),
        "syntheticOnly": built.get("syntheticOnly"),
        "notRealEvidence": built.get("notRealEvidence"),
        "notRealOof": built.get("notRealOof"),
        "evidenceKind": built.get("evidenceKind"),
        "counts": built.get("counts"),
    }
    report["builder"].update(builder_evidence)

    if not fixture_dir.is_dir() or not contract_path.is_file() or \
            not checksum_path.is_file():
        problems.append(_problem(
            "required_fixture_package_missing",
            f"A09c fixture package is incomplete under {fixture_dir}"))
    if problems:
        report["problemCodes"] = _code_list(problems)
        return report

    old_bytes = contract_path.read_bytes()
    old_sha = _sha256_bytes(old_bytes)
    report["oldContractSha256"] = old_sha
    try:
        old_recorded = checksums.strict_json_loads(old_bytes.decode("utf-8"))
        if isinstance(old_recorded, dict):
            report["oldBuilderContentSha256"] = old_recorded.get(
                "builderContentSha256")
    except (UnicodeDecodeError, ValueError, TypeError):
        old_recorded = None
    parsed_manifest = parse_sha256sums(checksum_path)
    for item in parsed_manifest["errors"]:
        problems.append(item)
    entry_map = {
        entry["path"]: entry for entry in parsed_manifest["entries"]}
    old_listed = (entry_map.get(A09C_CONTRACT_NAME) or {}).get("digest")
    report["oldListedSha256"] = old_listed
    report["newListedSha256"] = new_contract_sha
    if A09C_README_NAME not in entry_map:
        problems.append(_problem(
            "manifest_missing_readme_entry",
            f"{checksum_path} must list {A09C_README_NAME}"))
    # Every other listed entry must be valid before we touch the manifest.
    for entry in parsed_manifest["entries"]:
        if entry["path"] == A09C_CONTRACT_NAME:
            continue
        target = fixture_dir / entry["path"]
        if not target.is_file():
            problems.append(_problem(
                "other_manifest_entry_missing",
                f"{entry['path']} listed in {checksum_path} is missing",
                path=entry["path"]))
            continue
        computed = _sha256_file(target)
        if computed != entry["digest"]:
            problems.append(_problem(
                "other_manifest_entry_mismatch",
                f"{entry['path']} checksum mismatch: listed "
                f"{entry['digest']}, computed {computed}",
                path=entry["path"], listed=entry["digest"], computed=computed))
    if problems:
        report["problemCodes"] = _code_list(problems)
        return report

    report["before"] = verify_a09c_fixture(root)
    report["contractBytesChanged"] = old_bytes != new_bytes
    report["checksumChanged"] = old_listed != new_contract_sha
    report["needsRegeneration"] = bool(
        report["contractBytesChanged"] or report["checksumChanged"])
    new_manifest_bytes = _updated_checksum_manifest_bytes(
        checksum_path, A09C_CONTRACT_NAME, new_contract_sha)
    report["checksumManifestChanged"] = (
        new_manifest_bytes != checksum_path.read_bytes())
    report["needsRegeneration"] = bool(
        report["needsRegeneration"] or report["checksumManifestChanged"])

    if write:
        if report["contractBytesChanged"]:
            _atomic_write_bytes(contract_path, new_bytes)
            report["changedFiles"].append(A09C_CONTRACT_NAME)
        if report["checksumManifestChanged"]:
            _atomic_write_bytes(checksum_path, new_manifest_bytes)
            report["changedFiles"].append(A09C_CHECKSUM_NAME)
        report["after"] = verify_a09c_fixture(root)
        if not report["after"]["ok"]:
            problems.append(_problem(
                "post_regeneration_verification_failed",
                "A09c verification still fails after regeneration",
                problemCodes=report["after"]["problemCodes"]))
    else:
        # Dry-run report shows whether current bytes already verify; the after
        # block is omitted because nothing is written.
        report["after"] = report["before"]
    report["problems"] = problems
    report["problemCodes"] = _code_list(problems)
    if write:
        report["ok"] = not problems and bool(report["after"]["ok"])
    else:
        report["ok"] = bool(report["before"]["ok"]) and not report["needsRegeneration"]
    return report


def _classify_sha256sums(relative_path):
    if relative_path.startswith(
            (FIXTURE_ROOT_REL + "/", LEGACY_FIXTURE_ROOT_REL + "/")):
        return "active_fixture"
    if relative_path.startswith("implementation/fixtures/"):
        return "active_support"
    if relative_path.startswith("implementation/artifacts/historical-work-archive/"):
        return "historical_archive_support"
    if relative_path.startswith("implementation/artifacts/"):
        return "active_artifact_support"
    if relative_path.startswith(
            ("implementation/goal-corrective-checkpoint",
             "implementation/followup-main-verification-")):
        return "historical_archive_support"
    parts = relative_path.split("/")
    if len(parts) >= 2 and parts[0] == "implementation" and \
            _SHARED_DIR_RE.match("implementation/" + parts[1]):
        return "shared_support"
    return "support_manifest"


def discover_sha256sums(project_root):
    """Return sorted active/discoverable SHA256SUMS paths under root."""
    root = Path(project_root).resolve()
    found = set()
    for relative, _classification in _SHA_SCAN_ROOTS:
        base = root / relative
        if base.is_dir():
            found.update(path.resolve() for path in base.rglob("SHA256SUMS")
                         if path.is_file())
    implementation = root / "implementation"
    if implementation.is_dir():
        for child in implementation.iterdir():
            if not child.is_dir():
                continue
            name = "implementation/" + child.name
            if _SHARED_DIR_RE.match(name) or _CHECKPOINT_DIR_RE.match(name):
                found.update(path.resolve()
                             for path in child.rglob("SHA256SUMS")
                             if path.is_file())
    return sorted(found)


def _verify_json_fixture_manifests(project_root):
    root = Path(project_root).resolve()
    results = []
    # Task 11a compact fixture manifest lists each file + raw sha256/bytes.
    task11a = root / "model/fixtures/task11a/manifest.json"
    if task11a.is_file():
        report = {
            "manifestPath": task11a.relative_to(root).as_posix(),
            "resolvedPath": str(task11a),
            "classification": "active_fixture_manifest",
            "ok": False,
            "entries": [],
            "problems": [],
        }
        try:
            manifest = checksums.strict_json_loads(
                task11a.read_text(encoding="utf-8"))
            base = task11a.parent
            for item in manifest.get("fixtures") or []:
                relative = _normalize_relative_path(item["file"])
                target = base / relative
                expected = str(item["sha256"]).lower()
                row = {"path": relative, "listedDigest": expected}
                if not target.is_file():
                    row["status"] = "missing"
                    report["problems"].append(_problem(
                        "json_manifest_entry_missing",
                        f"task11a fixture {relative} missing"))
                else:
                    computed = _sha256_file(target)
                    row["computedDigest"] = computed
                    row["status"] = "ok" if computed == expected else "mismatch"
                    if computed != expected:
                        report["problems"].append(_problem(
                            "json_manifest_entry_mismatch",
                            f"task11a fixture {relative} mismatch: listed "
                            f"{expected}, computed {computed}",
                            path=relative))
                report["entries"].append(row)
            report["entryCount"] = len(report["entries"])
            report["ok"] = not report["problems"]
        except (KeyError, ValueError, TypeError, OSError) as error:
            report["problems"].append(_problem(
                "json_manifest_invalid", f"task11a manifest invalid: {error}"))
        results.append(report)
    # A03a export manifest embeds its model fixture digest and historical
    # sharedDependencies digests from the retired shared directory.
    a03a = root / "model/fixtures/a03a/export_manifest.json"
    if a03a.is_file():
        report = {
            "manifestPath": a03a.relative_to(root).as_posix(),
            "resolvedPath": str(a03a),
            "classification": "active_fixture_manifest_with_historical_refs",
            "ok": False,
            "entries": [],
            "historicalReferences": [],
            "problems": [],
        }
        try:
            manifest = checksums.strict_json_loads(
                a03a.read_text(encoding="utf-8"))
            item = manifest.get("modelExportFixture") or {}
            relative = _normalize_relative_path(item["path"])
            target = _resolve_recorded_fixture_path(root, relative)
            expected = str(item["sha256"]).lower()
            row = {
                "path": relative,
                "resolvedRelativePath": target.relative_to(root).as_posix(),
                "listedDigest": expected,
            }
            if not target.is_file():
                row["status"] = "missing"
                report["problems"].append(_problem(
                    "json_manifest_entry_missing",
                    f"a03a model fixture {relative} missing"))
            else:
                computed = _sha256_file(target)
                row["computedDigest"] = computed
                row["status"] = "ok" if computed == expected else "mismatch"
                if computed != expected:
                    report["problems"].append(_problem(
                        "json_manifest_entry_mismatch",
                        f"a03a model fixture {relative} mismatch: listed "
                        f"{expected}, computed {computed}", path=relative))
            report["entries"].append(row)
            archive_hashes = None
            inventory_path = root / HISTORICAL_ARCHIVE_INVENTORY
            if inventory_path.is_file():
                try:
                    inventory = checksums.strict_json_loads(
                        inventory_path.read_text(encoding="utf-8"))
                    archive_hashes = {
                        str(value.get("sha256")).lower()
                        for value in (inventory.get("entries") or {}).values()
                        if isinstance(value, dict) and value.get("sha256")}
                    report["archiveInventory"] = {
                        "path": HISTORICAL_ARCHIVE_INVENTORY,
                        "present": True,
                        "entryCount": len(archive_hashes),
                    }
                except (ValueError, TypeError, OSError) as error:
                    report["problems"].append(_problem(
                        "archive_inventory_invalid",
                        f"historical archive inventory invalid: {error}"))
            else:
                report["archiveInventory"] = {
                    "path": HISTORICAL_ARCHIVE_INVENTORY,
                    "present": False,
                    "note": (
                        "partial track/baseline copy omits implementation/"
                        "artifacts; documented archive context still applies"),
                }
            for name, dependency in sorted(
                    (manifest.get("sharedDependencies") or {}).items()):
                listed = str(dependency.get("sha256") or "").lower()
                dep_path = str(dependency.get("path") or "")
                reference = {
                    "name": name,
                    "recordedPath": dep_path,
                    "listedDigest": listed,
                    "liveSourceComparison": "excluded_historical_archive_context",
                    "archiveContext": A03A_SHARED_DEPENDENCY_CONTEXT,
                }
                if archive_hashes is not None:
                    reference["foundInHistoricalArchiveInventory"] = (
                        listed in archive_hashes)
                    if listed not in archive_hashes:
                        report["problems"].append(_problem(
                            "historical_dependency_not_archived",
                            f"a03a historical dependency {name} digest "
                            f"{listed} not found in archive inventory"))
                else:
                    reference["foundInHistoricalArchiveInventory"] = None
                report["historicalReferences"].append(reference)
            report["entryCount"] = len(report["entries"])
            report["ok"] = not report["problems"]
        except (KeyError, ValueError, TypeError, OSError) as error:
            report["problems"].append(_problem(
                "json_manifest_invalid", f"a03a manifest invalid: {error}"))
        results.append(report)
    return results


def verify_sidecars(project_root):
    """Verify all implementation .sha256 sidecars under explicit semantics."""
    root = Path(project_root).resolve()
    implementation = root / "implementation"
    results = []
    if not implementation.is_dir():
        return results
    sidecars = sorted(
        path for path in implementation.rglob("*.sha256")
        if path.is_file()
        and "subagent_work" not in path.relative_to(root).parts)
    for sidecar in sidecars:
        relative = sidecar.relative_to(root).as_posix()
        report = {
            "sidecarPath": str(sidecar),
            "relativePath": relative,
            "classification": (
                "historical_archive_support"
                if relative.startswith(
                    "implementation/artifacts/historical-work-archive/")
                or relative.startswith(
                    "implementation/followup-main-verification-")
                or "integration-source-manifest" in relative
                or "candidate-artifact-copy-manifest" in relative
                or "handoff" in relative or "checkpoint" in relative
                else "active_support_record"),
            "semantics": (
                checksums.CANONICAL_JSON_SEMANTICS
                if relative in CANONICAL_SIDECARS
                else checksums.RAW_FILE_SEMANTICS),
            "ok": False,
            "problems": [],
        }
        try:
            parsed = checksums.parse_sidecar_file(sidecar)
            filename = parsed.get("filename")
            sibling = sidecar.with_suffix("")
            # Some frozen evaluation sidecars name the adjacent file from
            # the project root. Bind that exact spelling to the same file.
            if filename is None or filename == sibling.relative_to(root).as_posix():
                target = sibling
            else:
                target = sidecar.parent / filename
            target = target.resolve()
            report["targetPath"] = str(target)
            report["expected"] = parsed["digest"]
            report["mode"] = "canonical" if relative in CANONICAL_SIDECARS \
                else "raw"
            if not target.is_file():
                report["problems"].append(_problem(
                    "sidecar_target_missing",
                    f"sidecar {relative} target missing: {target}"))
            else:
                mode = "canonical" if relative in CANONICAL_SIDECARS else "raw"
                verification = checksums.verify_file_checksum(
                    target, mode=mode, expected=parsed["digest"])
                report["computed"] = verification["computed"]
                report["reason"] = verification["reason"]
                report["wrongSemanticsMatch"] = verification[
                    "wrongSemanticsMatch"]
                report["ok"] = bool(verification["ok"])
                if not verification["ok"]:
                    report["problems"].append(_problem(
                        "sidecar_checksum_mismatch",
                        f"sidecar {relative} ({mode}) mismatch: expected "
                        f"{parsed['digest']}, computed "
                        f"{verification['computed']}",
                        reason=verification["reason"]))
                if relative in CANONICAL_SIDECARS:
                    report["semanticsPolicy"] = CANONICAL_SIDECARS[relative]
        except (OSError, ValueError) as error:
            report["problems"].append(_problem(
                "sidecar_invalid", f"sidecar {relative} invalid: {error}"))
        results.append(report)
    return results


def verify_source_manifest(manifest, project_root, *, source_root=None,
                           support_root=None):
    """Verify a live integration source/support manifest against actual files."""
    root = Path(project_root).resolve()
    if isinstance(manifest, (str, Path)):
        manifest_path = Path(manifest)
        if not manifest_path.is_absolute():
            manifest_path = root / manifest_path
        manifest_path = manifest_path.resolve()
        manifest_value = checksums.strict_json_loads(
            manifest_path.read_text(encoding="utf-8"))
        report_manifest_path = str(manifest_path)
    else:
        manifest_value = manifest
        report_manifest_path = None
    source_root = Path(source_root).resolve() if source_root else root
    support_root = Path(support_root).resolve() if support_root else root
    integration = (manifest_value or {}).get("integration") or {}
    source_files = integration.get("sourceFiles") or {}
    support_files = integration.get("supportFiles") or {}
    report = {
        "schemaVersion": "goal-corrective-c07-source-manifest-verification-1",
        "manifestPath": report_manifest_path,
        "schema": (manifest_value or {}).get("schemaVersion"),
        "sourceRoot": str(source_root),
        "supportRoot": str(support_root),
        "sourceEntries": len(source_files),
        "supportEntries": len(support_files),
        "verified": 0,
        "mismatched": [],
        "missing": [],
        "problems": [],
        "ok": False,
    }
    for label, mapping, base in (
            ("source", source_files, source_root),
            ("support", support_files, support_root)):
        for relative, expected in sorted(mapping.items()):
            target = base / relative
            listed_sha = str((expected or {}).get("sha256") or "").lower()
            listed_bytes = (expected or {}).get("bytes")
            if not target.is_file():
                report["missing"].append(relative)
                report["problems"].append(_problem(
                    "source_manifest_entry_missing",
                    f"{label} file missing: {relative}", path=relative))
                continue
            actual = _sha256_file(target)
            actual_bytes = target.stat().st_size
            if actual != listed_sha or (
                    listed_bytes is not None and actual_bytes != listed_bytes):
                report["mismatched"].append(relative)
                report["problems"].append(_problem(
                    "source_manifest_entry_mismatch",
                    f"{label} file {relative} differs from manifest: listed "
                    f"{listed_sha}/{listed_bytes}, actual "
                    f"{actual}/{actual_bytes}",
                    path=relative, listed=listed_sha, computed=actual))
            else:
                report["verified"] += 1
    for label, mapping, hash_field, count_field in (
            ("source", source_files, "sourceTreeHash", "sourceFileCount"),
            ("support", support_files, "supportTreeHash", "supportFileCount")):
        expected_tree = integration.get(hash_field)
        if expected_tree is not None:
            actual_tree = checksums.canonical_json_sha256(mapping)
            report[label + "TreeHashComputed"] = actual_tree
            report[label + "TreeHashListed"] = expected_tree
            if actual_tree != expected_tree:
                report["problems"].append(_problem(
                    "source_manifest_tree_hash_mismatch",
                    f"{label}TreeHash {expected_tree} != computed {actual_tree}"))
        expected_count = integration.get(count_field)
        if expected_count is not None and expected_count != len(mapping):
            report["problems"].append(_problem(
                "source_manifest_count_mismatch",
                f"{label}FileCount {expected_count} != entries {len(mapping)}"))
    report["ok"] = not report["problems"]
    return report


def verify_live_source_manifests(project_root):
    """Verify non-historical integration source manifests against live files."""
    root = Path(project_root).resolve()
    implementation = root / "implementation"
    results = []
    if not implementation.is_dir():
        return results
    for path in sorted(implementation.glob(
            "integration-source-manifest*.json")):
        relative = path.relative_to(root).as_posix()
        if relative in HISTORICAL_SOURCE_MANIFESTS:
            continue
        report = {
            "manifestPath": relative,
            "resolvedPath": str(path),
            "ok": False,
            "problems": [],
        }
        try:
            report.update(verify_source_manifest(path, root))
            report["manifestPath"] = relative
            report["resolvedPath"] = str(path)
        except (OSError, ValueError, TypeError) as error:
            report["problems"].append(_problem(
                "source_manifest_invalid",
                f"live source manifest {relative} invalid: {error}"))
            report["ok"] = False
        results.append(report)
    return results


def _historical_source_manifest_reports(project_root):
    root = Path(project_root).resolve()
    reports = []
    for relative, context in HISTORICAL_SOURCE_MANIFESTS.items():
        path = root / relative
        if not path.is_file():
            continue
        sidecar = Path(str(path) + ".sha256")
        reports.append({
            "path": relative,
            "sha256": _sha256_file(path),
            "bytes": path.stat().st_size,
            "classification": "historical_frozen_source_manifest",
            "liveSourceComparison": "excluded",
            "immutable": True,
            "context": context,
            "sidecarPath": sidecar.relative_to(root).as_posix()
            if sidecar.is_file() else None,
        })
    return reports


def verify_project(project_root, *, validate_builder=True):
    """Run full active fixture/support-manifest and A09c integrity checks."""
    root = Path(project_root).resolve()
    a09c = verify_a09c_fixture(root, validate_builder=validate_builder)
    manifest_reports = []
    seen = set()
    for checksum_path in discover_sha256sums(root):
        if checksum_path in seen:
            continue
        seen.add(checksum_path)
        relative = checksum_path.relative_to(root).as_posix()
        parsed_entries = parse_sha256sums(checksum_path)["entries"]
        manifest_root, root_basis, root_relative = resolve_manifest_root(
            checksum_path, root, parsed_entries)
        classification = _classify_sha256sums(relative)
        require_complete = relative == (
            A09C_REL_DIR + "/" + A09C_CHECKSUM_NAME)
        report = verify_sha256sums(
            checksum_path, root=manifest_root, root_basis=root_basis,
            require_complete_files=require_complete,
            extra_required_files=(A09C_REQUIRED_FILE_SET
                                  if require_complete else ()),
            classification=classification)
        report["relativePath"] = relative
        report["manifestSha256"] = _sha256_file(checksum_path)
        report["rootRelative"] = root_relative
        manifest_reports.append(report)
    sidecars = verify_sidecars(root)
    json_manifests = _verify_json_fixture_manifests(root)
    live_source_manifests = verify_live_source_manifests(root)
    historical = _historical_source_manifest_reports(root)
    historical_excluded = []
    for report in historical:
        historical_excluded.append({
            "path": report["path"],
            "classification": report["classification"],
            "liveSourceComparison": report["liveSourceComparison"],
            "context": report["context"],
        })
    for report in json_manifests:
        for reference in report.get("historicalReferences") or []:
            historical_excluded.append({
                "path": report["manifestPath"],
                "reference": reference["name"],
                "classification": "historical_shared_dependency_reference",
                "liveSourceComparison": reference["liveSourceComparison"],
                "context": reference["archiveContext"],
                "listedDigest": reference["listedDigest"],
                "foundInHistoricalArchiveInventory": reference.get(
                    "foundInHistoricalArchiveInventory"),
            })
    problems = []
    if not a09c["ok"]:
        problems.append(_problem(
            "a09c_fixture_integrity_failed",
            "A09c fixture verification failed: " + ", ".join(
                a09c["problemCodes"]),
            problemCodes=a09c["problemCodes"]))
    for report in manifest_reports:
        if not report["ok"]:
            problems.append(_problem(
                "sha256sums_manifest_failed",
                f"SHA256SUMS verification failed: {report['relativePath']}",
                path=report["relativePath"],
                problemCodes=_code_list(report["problems"])))
    for report in sidecars:
        if not report["ok"]:
            problems.append(_problem(
                "sidecar_verification_failed",
                f"sidecar verification failed: {report['relativePath']}",
                path=report["relativePath"],
                problemCodes=_code_list(report["problems"])))
    for report in json_manifests:
        if not report["ok"]:
            problems.append(_problem(
                "json_manifest_failed",
                f"JSON fixture manifest verification failed: "
                f"{report['manifestPath']}",
                path=report["manifestPath"],
                problemCodes=_code_list(report["problems"])))
    for report in live_source_manifests:
        if not report["ok"]:
            problems.append(_problem(
                "source_manifest_failed",
                f"live source manifest verification failed: "
                f"{report['manifestPath']}",
                path=report["manifestPath"],
                problemCodes=_code_list(report["problems"])))
    report = {
        "schemaVersion": PROJECT_REPORT_VERSION,
        "root": str(root),
        "ok": not problems,
        "problems": problems,
        "problemCodes": _code_list(problems),
        "a09c": a09c,
        "sha256sumManifests": manifest_reports,
        "sidecars": sidecars,
        "jsonManifests": json_manifests,
        "liveSourceManifests": live_source_manifests,
        "historicalSourceManifests": historical,
        "historicalExclusions": historical_excluded,
        "counts": {
            "sha256sumManifests": len(manifest_reports),
            "sha256sumEntries": sum(
                item["entryCount"] for item in manifest_reports),
            "sha256sumVerified": sum(
                item["verified"] for item in manifest_reports),
            "rootRelativeManifests": sum(
                1 for item in manifest_reports if item["rootRelative"]),
            "sidecars": len(sidecars),
            "sidecarsVerified": sum(1 for item in sidecars if item["ok"]),
            "jsonManifests": len(json_manifests),
            "liveSourceManifests": len(live_source_manifests),
            "historicalExclusions": len(historical_excluded),
        },
    }
    return report


def build_c07_manifest(project_root, *, generated_at_utc=None,
                       changed_files=()):
    """Build a new live fixture-integrity manifest (never rewrites history)."""
    root = Path(project_root).resolve()
    verification = verify_project(root)
    changed = []
    for relative in changed_files:
        candidate = root / relative
        if candidate.is_file():
            changed.append({
                "path": relative,
                "bytes": candidate.stat().st_size,
                "sha256": _sha256_file(candidate),
            })
        else:
            changed.append({"path": relative, "missing": True})
    manifest = {
        "schemaVersion": MANIFEST_VERSION,
        "assignment": "C07",
        "goal": "second post-merge corrective goal",
        "generatedAtUtc": generated_at_utc or _utc_now(),
        "sourceAndFixtureManifestSemantics": {
            "entries": checksums.RAW_FILE_SEMANTICS,
            "canonicalSidecars": CANONICAL_SIDECARS,
        },
        "policy": {
            "activeFixtureManifestRoots": (
                "each model/fixtures/**/SHA256SUMS and "
                "implementation/fixtures/**/SHA256SUMS from its own directory; "
                "a09c enforces complete file listing"),
            "rootRelativeManifests": ROOT_RELATIVE_MANIFESTS,
            "historicalLiveSourceExclusions": HISTORICAL_SOURCE_MANIFESTS,
            "historicalSharedDependencyContext": A03A_SHARED_DEPENDENCY_CONTEXT,
            "regenerationRule": (
                "regenerate A09c fixture bytes only from the deterministic "
                "builder with frozen generatorParams and explicit synthetic "
                "markers; then recompute only the synthetic_fold_contract.json "
                "SHA256SUMS entry after validating every other entry; run after "
                "the last producer/fixture merge and again after cleanup"),
        },
        "changedFiles": changed,
        "verification": verification,
        "integrationHandoff": {
            "finalCoordinatorCommands": [
                "python -m model.fixture_integrity regenerate-a09c --check",
                "python -m model.fixture_integrity regenerate-a09c --write  # only if check reports stale builder content/checksum",
                "python -m model.fixture_integrity verify",
            ],
            "timing": (
                "Run after the last merge of producer/fixture changes (including "
                "C01/C02/C08/C10 edits that can change the deterministic A09c "
                "builder content) and again after cleanup in the final tree; "
                "publish a new manifest instead of rewriting historical manifests."),
            "note": (
                "Historical integration-source manifests remain immutable and "
                "are excluded from live-source comparison; verify a newly "
                "generated manifest with verify-source-manifest."),
        },
    }
    return manifest


def _write_json_with_sidecar(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False,
                      sort_keys=True, indent=2) + "\n"
    data = text.encode("utf-8")
    _atomic_write_bytes(path, data)
    digest = _sha256_bytes(data)
    sidecar_text = f"{digest}  {path.name}\n"
    _atomic_write_bytes(Path(str(path) + ".sha256"), sidecar_text.encode("utf-8"))
    return {
        "path": str(path),
        "bytes": len(data),
        "sha256": digest,
        "sidecarPath": str(path) + ".sha256",
        "sidecarSha256": _sha256_bytes(sidecar_text.encode("utf-8")),
    }


def _print_json(payload):
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False,
                     sort_keys=True, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m model.fixture_integrity",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    verify_parser = sub.add_parser(
        "verify", help="Verify active fixtures, support manifests and A09c")
    verify_parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1])
    verify_parser.add_argument(
        "--no-builder", action="store_true",
        help="Skip deterministic builder/version comparison for A09c")

    a09c_parser = sub.add_parser(
        "verify-a09c", help="Verify only the A09c fixture/builder/checksum")
    a09c_parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1])

    regen_parser = sub.add_parser(
        "regenerate-a09c",
        help="Check or deterministically regenerate A09c fixture + checksum")
    regen_parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1])
    mode = regen_parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true",
        help="Check only (default); exit 1 if regeneration is needed")
    mode.add_argument(
        "--write", action="store_true",
        help="Write canonical builder fixture bytes and the updated checksum entry")

    source_parser = sub.add_parser(
        "verify-source-manifest",
        help="Verify a live integration source/support manifest against files")
    source_parser.add_argument("manifest", type=Path)
    source_parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1])
    source_parser.add_argument("--source-root", type=Path, default=None)
    source_parser.add_argument("--support-root", type=Path, default=None)

    manifest_parser = sub.add_parser(
        "manifest",
        help="Publish a new C07 fixture-integrity manifest JSON + .sha256 sidecar")
    manifest_parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1])
    manifest_parser.add_argument("--output", type=Path, required=True)
    manifest_parser.add_argument("--generated-at", default=None)
    manifest_parser.add_argument(
        "--changed-file", action="append", default=[],
        help="Project-relative changed source/fixture file to record")

    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            report = verify_project(
                args.root, validate_builder=not args.no_builder)
            _print_json(report)
            return 0 if report["ok"] else 1
        if args.command == "verify-a09c":
            report = verify_a09c_fixture(args.root)
            _print_json(report)
            return 0 if report["ok"] else 1
        if args.command == "regenerate-a09c":
            report = regenerate_a09c_fixture(args.root, write=bool(args.write))
            _print_json(report)
            return 0 if report["ok"] else 1
        if args.command == "verify-source-manifest":
            report = verify_source_manifest(
                args.manifest, args.root, source_root=args.source_root,
                support_root=args.support_root)
            _print_json(report)
            return 0 if report["ok"] else 1
        if args.command == "manifest":
            manifest = build_c07_manifest(
                args.root, generated_at_utc=args.generated_at,
                changed_files=args.changed_file)
            written = _write_json_with_sidecar(args.output, manifest)
            summary = {
                "ok": manifest["verification"]["ok"],
                "manifest": written,
                "counts": manifest["verification"]["counts"],
            }
            _print_json(summary)
            return 0 if manifest["verification"]["ok"] else 1
        raise FixtureIntegrityError(f"unknown command: {args.command}")
    except Exception as error:  # CLI usage/input failure
        print(json.dumps({
            "ok": False,
            "command": args.command,
            "errorType": type(error).__name__,
            "error": str(error),
        }, indent=2, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
