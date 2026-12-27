#!/usr/bin/env python3
"""Paired retrospective scorecard: task7 real-head candidate vs released comparator.

This script is a read-only, retrospective diagnostic audit on the canonical
1,268-case task7 development cohort (7 ISO weeks).  It:

1. Verifies input hashes/manifests for the task7 candidate export and the
   released production-diagnostic comparator export.
2. Aligns both exports by exact canonical caseId and validates cases, outcomes,
   weeks, played status, weights, seeds and score-draw shape alignment.
3. Recomputes per-case score metrics with the shared metric implementation and
   canonical primary scoring weights; reproduces both stored metric sets.
4. Computes paired metric differences and a paired week-block bootstrap
   (2,000 replicates, seed 20261220).
5. Audits the frozen release-gate checks (primary, secondary, subgroup minima)
   for the development cohort, using the comparator as the baseline.
6. Writes a compact scorecard JSON plus SHA256SUMS and a Markdown report.

This is diagnostic evidence only.  The comparator is classified
``non_authoritative_uncalibrated_diagnostic`` and the candidate is an inactive
development export.  No release-gate pass, activation or default-model change is
claimed.  The main database is not opened or modified.  No existing output,
plan, default or shared source is modified.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fantasy_projections import ml_ensemble as me  # noqa: E402
from fantasy_projections import ml_replay as mr  # noqa: E402
from fantasy_projections import model as model_module  # noqa: E402
from fantasy_projections import replay_origin as ro  # noqa: E402
from fantasy_projections import scoring_line as sl  # noqa: E402

SCORECARD_SCHEMA = "cohort-1268-vs-released-comparator-scorecard-1"
THRESHOLDS = (10.6, 16.5, 19.95, 22.35)
BOOTSTRAP_SEED = 20261220
BOOTSTRAP_REPLICATES = 2000

TASK7_DIR = ROOT / "implementation/artifacts/part2/task7-real-heads"
TASK7_EVAL_DIR = TASK7_DIR / "evaluation"
COMPARATOR_DIR = ROOT / "data/eval/20261227/released-comparator"
DEFAULT_OUTPUT_DIR = ROOT / "data/eval/20261227/cohort-1268-scorecard"
DEFAULT_REPORT = (
    ROOT / "implementation/evaluation-run-20261227/cohort-1268-scorecard-report.md"
)

# Pinned input hashes (verified against the delivered SHA256SUMS files and the
# manifests' internal file maps).  Any drift causes this script to fail loudly.
EXPECTED_INPUT_SHA256 = {
    "implementation/artifacts/part2/task7-real-heads/predictions.npz":
        "cfeef074f2189a09ad0172028dbff3b2137ce0b571fe9dd0985b5fcb70ea86ac",
    "implementation/artifacts/part2/task7-real-heads/cases.jsonl.gz":
        "9389b27323568365dadd6c806c964bab6a68a004a00eebd61f35c3447208170e",
    "implementation/artifacts/part2/task7-real-heads/predictions_manifest.json":
        "b84715c6eba2962c25a224e5eae98ed893a60619fab5b8bc3626f095f4b45e09",
    "implementation/artifacts/part2/task7-real-heads/SHA256SUMS":
        "91f5b6cd28626b25d9e0f87780d1461d15f46125c5e260ea5953330a9814eea3",
    "implementation/artifacts/part2/task7-real-heads/evaluation/evaluation_summary.json":
        "2f31fae92ada638563025d7752f19b62a02f62d3e3e7d43bdbae05ca94b3bd69",
    "implementation/artifacts/part2/task7-real-heads/evaluation/SHA256SUMS":
        "7cb806c06ad75a6a609a2af0b5676e63581f5a5fdd1c6e0458f9f37935739722",
    "data/eval/20261227/released-comparator/cases.jsonl.gz":
        "13b42b38c9a28f3f5d877cac75f417839214115d2d8c78009a47bdede1748f0f",
    "data/eval/20261227/released-comparator/comparator_arrays.npz":
        "0ca093cc13556569589be23fdd9a2090fa9cc2ae470a51a0cae830509ba8a304",
    "data/eval/20261227/released-comparator/comparator_manifest.json":
        "cad0d440b091511ac15cb64adfe21bb39c5674d23b49f0d34377cd2ed1d28bf5",
    "data/eval/20261227/released-comparator/summary_metrics.json":
        "8d91be61682da918b25a585a705e8918d996b7f0c8ab2efdadfc8e6ab9c9048c",
    "data/eval/20261227/released-comparator/SHA256SUMS":
        "24eaf2d2d05df46eade77b78965af3469a2384dc914431c24c9541cf1df2c10d",
    "data/eval/20261227/released-comparator/provider_describe.json":
        "cf2cd60e69655f1b092d2f34b9c26c8c5d2a4ff9420e82a7e22cc900a19da29d",
    "data/eval/20261227/released-comparator/provider_source_fit_manifest.json":
        "ea4289b6de3654d6683eb07f586e5e749913f3a95f175f3a2909124680846629",
    "data/eval/20261227/released-comparator/progress.json":
        "5653b1b16aa603c7502e5eca36246026579e64070d09d415c224f1625bd267b3",
}

INPUT_LABELS = {
    "implementation/artifacts/part2/task7-real-heads/predictions.npz":
        "task7_candidate_score_draws_and_box_lines",
    "implementation/artifacts/part2/task7-real-heads/cases.jsonl.gz":
        "task7_candidate_cases",
    "implementation/artifacts/part2/task7-real-heads/predictions_manifest.json":
        "task7_candidate_predictions_manifest",
    "implementation/artifacts/part2/task7-real-heads/SHA256SUMS":
        "task7_candidate_sha256sums",
    "implementation/artifacts/part2/task7-real-heads/evaluation/evaluation_summary.json":
        "task7_stored_evaluation_summary",
    "implementation/artifacts/part2/task7-real-heads/evaluation/SHA256SUMS":
        "task7_stored_evaluation_sha256sums",
    "data/eval/20261227/released-comparator/cases.jsonl.gz":
        "comparator_cases",
    "data/eval/20261227/released-comparator/comparator_arrays.npz":
        "comparator_score_draws_lines_and_actuals",
    "data/eval/20261227/released-comparator/comparator_manifest.json":
        "comparator_manifest",
    "data/eval/20261227/released-comparator/summary_metrics.json":
        "comparator_stored_summary_metrics",
    "data/eval/20261227/released-comparator/SHA256SUMS":
        "comparator_sha256sums",
    "data/eval/20261227/released-comparator/provider_describe.json":
        "comparator_provider_describe",
    "data/eval/20261227/released-comparator/provider_source_fit_manifest.json":
        "comparator_source_fit_manifest",
    "data/eval/20261227/released-comparator/progress.json":
        "comparator_progress",
}

EXPECTED_COMPARATOR_MANIFEST_CHECKSUM = (
    "9684fb74b34fd94aec0c003db55eb3399cafb43f6167b79dffb192dcece49150"
)
EXPECTED_TASK7_EVALUATION_SUMMARY_SHA256 = (
    "2f31fae92ada638563025d7752f19b62a02f62d3e3e7d43bdbae05ca94b3bd69"
)


# ---------------------------------------------------------------------------
# Small helpers
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl_gz(path: Path):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def write_json(path: Path, payload) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        json_safe(payload), indent=2, sort_keys=True, allow_nan=False
    ) + "\n"
    path.write_text(text, encoding="utf-8")
    return {
        "path": str(path),
        "bytes": len(text.encode("utf-8")),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def week_block(day_value) -> str:
    parsed = date.fromisoformat(str(day_value)[:10])
    iso = parsed.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def verify_sha256sums(manifest_path: Path) -> dict:
    """Verify every entry in a SHA256SUMS file against the files on disk."""
    entries = []
    lines = manifest_path.read_text(encoding="utf-8").splitlines()
    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise RuntimeError(f"malformed SHA256SUMS line in {manifest_path}: {line!r}")
        expected, relative = parts[0], parts[1].strip()
        target = manifest_path.parent / relative
        actual = sha256_file(target) if target.is_file() else None
        entries.append({
            "file": relative,
            "expectedSha256": expected,
            "actualSha256": actual,
            "match": bool(actual == expected),
        })
    result = {
        "path": str(manifest_path.relative_to(ROOT)),
        "manifestSha256": sha256_file(manifest_path),
        "entries": entries,
        "allMatch": all(entry["match"] for entry in entries) if entries else False,
    }
    require(result["allMatch"], f"SHA256SUMS verification failed for {manifest_path}")
    return result


def weighted_mean_difference(left, right, key: str):
    total_weight = 0.0
    total = 0.0
    for left_record, right_record in zip(left, right):
        left_value = left_record["metrics"].get(key)
        right_value = right_record["metrics"].get(key)
        if left_value is None or right_value is None:
            continue
        weight = float(left_record["caseWeight"])
        total_weight += weight
        total += weight * (float(left_value) - float(right_value))
    return float(total / total_weight) if total_weight > 0 else None


def implied_odds(probabilities: dict) -> dict:
    result = {}
    for threshold, probability in probabilities.items():
        value = float(probability)
        result[str(threshold)] = (
            value / (1.0 - value) if 0.0 < value < 1.0 else None
        )
    return result


def fmt(value, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def pct(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.{digits}f}%"


def md_table(headers, rows) -> str:
    lines = [
        "| " + " | ".join(str(header) for header in headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def pass_label(value: bool) -> str:
    return "PASS" if value else "FAIL"


# ---------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for compact scorecard JSON.",
    )
    parser.add_argument(
        "--report", default=str(DEFAULT_REPORT),
        help="Markdown report path.",
    )
    parser.add_argument(
        "--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES,
        help="Week-block bootstrap replicates (frozen default 2000).",
    )
    parser.add_argument(
        "--bootstrap-seed", type=int, default=BOOTSTRAP_SEED,
        help="Week-block bootstrap seed (frozen default 20261220).",
    )
    return parser.parse_args(argv)


def main(argv=None):
    started = datetime.now(timezone.utc)
    start_time = __import__("time").time()
    args = parse_args(argv)
    output_dir = Path(args.output_dir).resolve()
    report_path = Path(args.report).resolve()

    require(
        args.bootstrap_replicates == BOOTSTRAP_REPLICATES,
        "the frozen gate requires 2,000 bootstrap replicates",
    )
    require(
        args.bootstrap_seed == BOOTSTRAP_SEED,
        "the frozen gate requires bootstrap seed 20261220",
    )

    # ------------------------------------------------------------------
    # 1. Input hash / manifest verification
    print("[cohort-1268] verifying input hashes and manifests", flush=True)
    input_records = []
    for relative, expected in EXPECTED_INPUT_SHA256.items():
        path = ROOT / relative
        require(path.is_file(), f"missing input file: {relative}")
        actual = sha256_file(path)
        input_records.append({
            "path": relative,
            "role": INPUT_LABELS.get(relative, ""),
            "bytes": path.stat().st_size,
            "sha256": actual,
            "expectedSha256": expected,
            "matchesExpected": bool(actual == expected),
        })
        require(actual == expected, f"input hash mismatch: {relative}")

    sha_checks = {
        "task7": verify_sha256sums(TASK7_DIR / "SHA256SUMS"),
        "task7Evaluation": verify_sha256sums(TASK7_EVAL_DIR / "SHA256SUMS"),
        "comparator": verify_sha256sums(COMPARATOR_DIR / "SHA256SUMS"),
    }

    t7_manifest = load_json(TASK7_DIR / "predictions_manifest.json")
    t7_eval = load_json(TASK7_EVAL_DIR / "evaluation_summary.json")
    comp_manifest = load_json(COMPARATOR_DIR / "comparator_manifest.json")
    comp_summary = load_json(COMPARATOR_DIR / "summary_metrics.json")

    # Internal manifest file maps.
    def manifest_file_checks(base: Path, mapping: dict) -> dict:
        checked = {}
        for relative, declared in mapping.items():
            expected = (
                declared.get("sha256")
                if isinstance(declared, dict) else declared
            )
            path = base / relative
            require(path.is_file(), f"manifest-declared file missing: {relative}")
            actual = sha256_file(path)
            checked[relative] = {
                "declaredSha256": expected,
                "actualSha256": actual,
                "match": bool(actual == expected),
            }
            require(actual == expected, f"manifest file hash mismatch: {relative}")
        return checked

    t7_manifest_files = manifest_file_checks(TASK7_DIR, t7_manifest["files"])
    comp_manifest_files = manifest_file_checks(
        COMPARATOR_DIR, comp_manifest["files"]
    )

    recomputed_manifest_checksum = ro.canonical_json_sha256({
        key: value
        for key, value in comp_manifest.items()
        if key != "manifestChecksum"
    })
    require(
        recomputed_manifest_checksum == EXPECTED_COMPARATOR_MANIFEST_CHECKSUM,
        "unexpected comparator manifestChecksum (pinned value mismatch)",
    )
    require(
        recomputed_manifest_checksum == comp_manifest["manifestChecksum"],
        "comparator manifestChecksum does not recompute",
    )
    require(
        ro.canonical_json_sha256(sorted(comp_manifest["caseSet"]))
        == comp_manifest["caseSetSha256"],
        "comparator caseSetSha256 does not recompute",
    )
    require(
        ro.canonical_json_sha256(comp_manifest["seedManifest"])
        == comp_manifest["seedManifestSha256"],
        "comparator seedManifestSha256 does not recompute",
    )
    require(
        ro.canonical_json_sha256(comp_manifest["scoringWeights"])
        == comp_manifest["scoringWeightsSha256"],
        "comparator scoringWeightsSha256 does not recompute",
    )
    require(
        ro.canonical_json_sha256(comp_manifest["thresholds"])
        == comp_manifest["thresholdsSha256"],
        "comparator thresholdsSha256 does not recompute",
    )
    canonical_weights = dict(mr.PRIMARY_WEIGHTS)
    canonical_scoring_version = model_module.scoring_version(canonical_weights)
    require(
        t7_manifest["scoringWeights"] == canonical_weights,
        "task7 manifest scoringWeights differ from canonical primary weights",
    )
    require(
        comp_manifest["scoringWeights"] == canonical_weights,
        "comparator manifest scoringWeights differ from canonical primary weights",
    )
    require(
        t7_manifest["scoringVersion"] == canonical_scoring_version,
        "task7 scoringVersion differs from canonical primary scoring version",
    )
    require(
        comp_manifest["scoringVersion"] == canonical_scoring_version,
        "comparator scoringVersion differs from canonical primary scoring version",
    )
    require(
        list(t7_eval["evaluationConfig"]["coldThresholds"]["values"])
        == list(THRESHOLDS),
        "task7 stored threshold grid differs from the frozen grid",
    )
    require(
        list(comp_manifest["thresholds"]) == list(THRESHOLDS),
        "comparator threshold grid differs from the frozen grid",
    )

    # ------------------------------------------------------------------
    # 2. Cohort identity / coverage
    print("[cohort-1268] loading cases and arrays", flush=True)
    t7_cases = read_jsonl_gz(TASK7_DIR / "cases.jsonl.gz")
    comp_cases = read_jsonl_gz(COMPARATOR_DIR / "cases.jsonl.gz")
    t7_arrays = np.load(TASK7_DIR / "predictions.npz", allow_pickle=False)
    comp_arrays = np.load(
        COMPARATOR_DIR / "comparator_arrays.npz", allow_pickle=False
    )

    t7_ids = [str(row["caseId"]) for row in t7_cases]
    comp_ids = [str(row["caseId"]) for row in comp_cases]
    require(len(set(t7_ids)) == len(t7_ids), "duplicate task7 caseId")
    require(len(set(comp_ids)) == len(comp_ids), "duplicate comparator caseId")
    t7_id_set = set(t7_ids)
    comp_id_set = set(comp_ids)
    intersection = t7_id_set & comp_id_set
    require(len(t7_cases) == 1268, f"expected 1268 task7 cases; got {len(t7_cases)}")
    require(
        len(comp_cases) == 1268,
        f"expected 1268 comparator cases; got {len(comp_cases)}",
    )
    require(
        len(intersection) == 1268,
        f"expected 1268 exact caseId matches; got {len(intersection)}",
    )

    def case_id_is_canonical(row) -> bool:
        canonical = "|".join(str(row[field]) for field in (
            "origin", "targetDate", "playerId", "gameId"
        ))
        return str(row["caseId"]) == canonical

    require(
        all(case_id_is_canonical(row) for row in t7_cases),
        "task7 caseId is not canonical",
    )
    require(
        all(case_id_is_canonical(row) for row in comp_cases),
        "comparator caseId is not canonical",
    )

    def cohort_facts(rows):
        return {
            "caseCount": len(rows),
            "distinctCaseIds": len({str(row["caseId"]) for row in rows}),
            "distinctOutcomes": len({str(row["outcomeId"]) for row in rows}),
            "distinctPlayers": len({str(row["playerId"]) for row in rows}),
            "distinctTargetDates": len({str(row["targetDate"]) for row in rows}),
            "distinctOrigins": len({str(row["origin"]) for row in rows}),
            "distinctWeeks": len({week_block(row["targetDate"]) for row in rows}),
        }

    t7_facts = cohort_facts(t7_cases)
    comp_facts = cohort_facts(comp_cases)
    require(t7_facts["distinctOutcomes"] == 1268, "task7 outcomes are not unique")
    require(
        comp_facts["distinctOutcomes"] == 1268,
        "comparator outcomes are not unique",
    )
    require(t7_facts["distinctWeeks"] == 7, "expected 7 ISO weeks in task7 cohort")
    require(
        comp_facts["distinctWeeks"] == 7,
        "expected 7 ISO weeks in comparator cohort",
    )
    t7_week_counts = Counter(week_block(row["targetDate"]) for row in t7_cases)
    require(
        comp_facts["distinctWeeks"] == t7_facts["distinctWeeks"],
        "week count mismatch between exports",
    )

    # Canonical task7 order is rowIndex order; arrays follow that order.
    t7_order = sorted(t7_cases, key=lambda row: int(row["rowIndex"]))
    require(
        all(int(row["rowIndex"]) == index for index, row in enumerate(t7_order)),
        "task7 rowIndex is not a unique 0..N-1 array order",
    )
    require(
        [str(row["caseId"]) for row in t7_order]
        == [str(case_id) for case_id in t7_manifest["caseOrder"]],
        "task7 manifest caseOrder does not match rowIndex order",
    )
    t7_id_to_row = {str(row["caseId"]): index for index, row in enumerate(t7_order)}

    # Comparator are sorted lexicographically by canonical caseId.
    require(
        comp_ids == sorted(comp_ids),
        "comparator cases are not in canonical sorted caseId order",
    )
    require(
        comp_ids == [str(case_id) for case_id in comp_manifest["caseSet"]],
        "comparator manifest caseSet does not match cases file order",
    )
    comp_id_to_row = {
        str(row["caseId"]): index for index, row in enumerate(comp_cases)
    }

    # Map each task7 row to its comparator row by exact canonical caseId.
    comp_rows_for_t7 = [comp_id_to_row[cid] for cid in
                        [str(row["caseId"]) for row in t7_order]]
    require(
        all(
            int(comp_arrays["rowTask7RowIndex"][comp_row])
            == t7_row
            for t7_row, comp_row in enumerate(comp_rows_for_t7)
        ),
        "comparator rowTask7RowIndex mapping does not agree with exact caseId match",
    )

    # Week blocks and seeds must agree for every matched case.
    for t7_row, comp_row in enumerate(comp_rows_for_t7):
        t7_row_data = t7_order[t7_row]
        comp_row_data = comp_cases[comp_row]
        require(
            week_block(t7_row_data["targetDate"])
            == str(comp_row_data["weekBlock"]),
            "ISO week mismatch between matched rows",
        )
        require(
            str(t7_row_data["caseId"]) == str(comp_row_data["caseId"]),
            "caseId mismatch during match",
        )
    require(
        np.array_equal(
            np.asarray(t7_arrays["rowSeed"]),
            np.asarray(comp_arrays["rowSeed"])[comp_rows_for_t7],
        ),
        "matched case seeds differ between exports",
    )
    require(
        np.all(np.asarray(comp_arrays["lineDrawCount"]) == 320),
        "comparator lineDrawCount is not 320 for every row",
    )
    require(
        np.all(np.asarray(comp_arrays["rowRescoringAvailable"]) == 1),
        "comparator rescoring is not available for every row",
    )

    # Status / classification / forecast basis array-code validation.
    reconstruction = comp_manifest["reconstruction"]
    status_map = {
        int(code): label
        for code, label in reconstruction["rowStatusCode"]["mapping"].items()
    }
    class_map = {
        int(code): label
        for code, label in reconstruction["rowClassificationCode"]["mapping"].items()
    }
    basis_map = {
        int(code): label
        for code, label in reconstruction["rowForecastBasisCode"]["mapping"].items()
    }
    array_status = Counter(
        status_map[int(code)] for code in comp_arrays["rowStatusCode"]
    )
    array_class = Counter(
        class_map[int(code)] for code in comp_arrays["rowClassificationCode"]
    )
    array_basis = Counter(
        basis_map[int(code)] for code in comp_arrays["rowForecastBasisCode"]
    )
    require(
        dict(array_status) == dict(comp_manifest["statusCounts"]),
        "comparator rowStatusCode counts do not match manifest statusCounts",
    )
    require(
        dict(array_class) == dict(comp_manifest["classificationCounts"]),
        "comparator rowClassificationCode counts do not match manifest",
    )
    require(
        set(array_class) == {"non_authoritative_uncalibrated_diagnostic"},
        "comparator rows are not all non_authoritative_uncalibrated_diagnostic",
    )
    require(
        comp_manifest["classification"]
        == "non_authoritative_uncalibrated_diagnostic",
        "comparator manifest classification is not the expected diagnostic class",
    )
    require(
        comp_manifest["coverage"]["excludedCases"] == 0,
        "comparator contains excluded cases",
    )
    require(
        comp_manifest["coverage"]["unavailableCases"] == 0,
        "comparator contains unavailable cases",
    )

    # Task7 played/status/override arrays.
    t7_played_cases = sum(1 for row in t7_cases if row.get("playedVerified") is True)
    require(t7_played_cases == 1268, "not all task7 cases are playedVerified")
    require(
        np.all(np.asarray(t7_arrays["rowPlayedVerified"]) == 1),
        "task7 rowPlayedVerified is not all 1",
    )
    require(
        np.all(np.asarray(t7_arrays["rowOverrideApplied"]) == 0),
        "task7 candidate unexpectedly has override rows",
    )
    require(
        all(str(row["status"]) == "usable" for row in t7_cases),
        "task7 candidate contains non-usable status rows",
    )

    # ------------------------------------------------------------------
    # 3. Weight / shape / actual validation
    t7_weights = np.asarray(t7_arrays["rowCaseWeight"], dtype=float)
    comp_weights = np.asarray(comp_arrays["rowCaseWeight"], dtype=float)[
        comp_rows_for_t7
    ]
    json_weights = np.asarray(
        [float(row["caseWeight"]) for row in t7_order], dtype=float
    )
    t7_score = np.asarray(t7_arrays["scoreDraws"], dtype=float)
    comp_score = np.asarray(comp_arrays["scoreDraws"], dtype=float)[
        comp_rows_for_t7
    ]
    actuals = np.asarray(comp_arrays["rowActual"], dtype=float)[comp_rows_for_t7]
    comp_actuals_cases = np.asarray(
        [float(row["actual"]) for row in comp_cases], dtype=float
    )
    require(
        t7_score.shape == (1268, 320),
        f"unexpected task7 scoreDraws shape {t7_score.shape}",
    )
    require(
        comp_score.shape == (1268, 320),
        f"unexpected comparator scoreDraws shape {comp_score.shape}",
    )
    require(
        np.isfinite(t7_score).all(),
        "task7 scoreDraws contain non-finite values",
    )
    require(
        np.isfinite(comp_score).all(),
        "comparator scoreDraws contain non-finite values",
    )
    require(
        np.isfinite(actuals).all(),
        "reconstructed actuals contain non-finite values",
    )
    require(
        np.isfinite(comp_actuals_cases).all(),
        "comparator cases actuals contain non-finite values",
    )
    actual_max_abs_diff = float(
        np.max(np.abs(actuals - comp_actuals_cases[comp_rows_for_t7]))
    )
    require(actual_max_abs_diff == 0.0, "rowActual differs from cases actual")
    weight_max_abs_diff_task7 = float(np.max(np.abs(t7_weights - json_weights)))
    weight_max_abs_diff_comp = float(np.max(np.abs(comp_weights - json_weights)))
    weight_max_abs_diff_draws = float(
        np.max(np.abs(comp_weights - t7_weights))
    )
    require(weight_max_abs_diff_task7 < 1e-7, "task7 weight array/JSON mismatch")
    require(weight_max_abs_diff_comp == 0.0, "comparator/task7 weight mismatch")
    require(
        weight_max_abs_diff_draws < 1e-7,
        "task7 npz/comparator weight mismatch",
    )
    weight_sum = float(np.sum(json_weights))
    require(
        abs(weight_sum - 422.66666666666663) < 1e-6,
        f"unexpected case weight sum {weight_sum}",
    )
    require(
        abs(float(comp_summary["pooled"]["weightSum"]) - weight_sum) < 1e-9,
        "comparator stored weightSum differs from candidate weightSum",
    )

    # Per-outcome selected-origin weights.  The task7 development selection
    # carries the lead-offset-1 origin only, so each selected outcome has one
    # case with weight 1/3.  Record this explicitly rather than silently
    # assuming selected-origin sums equal one.
    outcome_weight_sums = defaultdict(float)
    outcome_case_counts = Counter()
    for row, weight in zip(t7_order, json_weights):
        outcome_weight_sums[str(row["outcomeId"])] += float(weight)
        outcome_case_counts[str(row["outcomeId"])] += 1
    selected_outcome_weight_sums = list(outcome_weight_sums.values())
    weighting_note = {
        "caseWeightValues": sorted({round(float(value), 12)
                                    for value in json_weights}),
        "caseWeightSum": weight_sum,
        "perOutcomeCaseCounts": dict(sorted(Counter(
            outcome_case_counts.values()).items())),
        "perOutcomeSelectedOriginWeightSum": {
            "min": float(min(selected_outcome_weight_sums)),
            "max": float(max(selected_outcome_weight_sums)),
            "allEqualOne": all(
                abs(value - 1.0) < 1e-9
                for value in selected_outcome_weight_sums
            ),
        },
        "note": (
            "The selected development cohort contains exactly one origin per "
            "outcome and every case carries weight 1/3, so the selected-origin "
            "weight sum per outcome is 1/3 rather than 1.  This matches the "
            "task7 lead-offset-1 selection and a three-origin allocation; "
            "all selected weights are uniform, so every reported weighted mean "
            "and block-bootstrap ratio is identical to its unweighted "
            "counterpart.  The weights were used consistently and match "
            "between candidate and comparator."
        ),
    }

    # ------------------------------------------------------------------
    # 4. Exact score-draw coherence against coherent box lines
    print("[cohort-1268] rescoring coherent box lines", flush=True)
    t7_fields = list(t7_manifest["lineTableSchema"]["fields"])
    line_table = np.asarray(t7_arrays["lineTable"])
    line_scores_declared = np.asarray(t7_manifest["lineScoresPrimary"], dtype=float)
    rescored_lines = sl.score_box_arrays(
        {field: line_table[:, index] for index, field in enumerate(t7_fields)},
        canonical_weights,
    )
    line_score_max_abs_diff = float(
        np.max(np.abs(rescored_lines - line_scores_declared))
    )
    reconstructed_task7 = rescored_lines[
        np.asarray(t7_arrays["drawLineIndex"], dtype=np.int64)
    ]
    task7_rescore_max_abs_diff = float(
        np.max(np.abs(reconstructed_task7 - t7_score))
    )
    task7_rescore_exact = int(
        np.sum(reconstructed_task7 == t7_score)
    )
    require(
        line_score_max_abs_diff == 0.0,
        "task7 lineScoresPrimary does not match rescored lineTable",
    )
    require(
        task7_rescore_max_abs_diff == 0.0
        and task7_rescore_exact == t7_score.size,
        "task7 scoreDraws do not exactly match rescored coherent box lines",
    )

    comp_fields = list(comp_manifest["reconstruction"]["columns"])
    comp_counts = np.asarray(comp_arrays["counts"])
    comp_flat = comp_counts.reshape(-1, comp_counts.shape[2])
    comp_rescored = sl.score_box_arrays(
        {field: comp_flat[:, index] for index, field in enumerate(comp_fields)},
        canonical_weights,
    )
    # Use the natural comparator row order here (``comp_score`` below is the
    # task7-aligned reorder used for metrics).
    comp_score_flat = np.asarray(
        comp_arrays["scoreDraws"], dtype=float
    ).reshape(-1)
    comp_rescore_max_abs_diff = float(
        np.max(np.abs(comp_rescored - comp_score_flat))
    )
    comp_rescore_exact = int(np.sum(comp_rescored == comp_score_flat))
    require(
        comp_rescore_max_abs_diff == 0.0
        and comp_rescore_exact == comp_score_flat.size,
        "comparator scoreDraws do not exactly match rescored coherent box lines",
    )

    # ------------------------------------------------------------------
    # 5. Strict threshold / tie validation
    tie_counts = {
        str(threshold): int(np.sum(actuals == threshold))
        for threshold in THRESHOLDS
    }
    tie_threshold = float(THRESHOLDS[0])
    probe_draws = np.asarray(
        [tie_threshold, tie_threshold, tie_threshold + 0.1], dtype=float
    )
    probe_strict = mr.threshold_probabilities(
        probe_draws, (tie_threshold,), strict=True
    )[tie_threshold]
    probe_non_strict = mr.threshold_probabilities(
        probe_draws, (tie_threshold,), strict=False
    )[tie_threshold]
    probe_metrics = mr.case_score_metrics(
        probe_draws, tie_threshold, (tie_threshold,)
    )
    probe_expected_brier = (probe_strict - 0.0) ** 2
    strict_tie_validation = {
        "rule": "FPTS > threshold (strict; ties do not beat)",
        "actualsEqualToThreshold": tie_counts,
        "probeDraws": probe_draws.tolist(),
        "probeActual": tie_threshold,
        "strictProbability": float(probe_strict),
        "nonStrictProbability": float(probe_non_strict),
        "expectedStrictProbability": 1.0 / 3.0,
        "expectedNonStrictProbability": 1.0,
        "caseMetricStrictBrier": float(probe_metrics["strictBeatBrier"]),
        "expectedStrictBrier": float(probe_expected_brier),
        "passes": bool(
            abs(probe_strict - 1.0 / 3.0) < 1e-12
            and abs(probe_non_strict - 1.0) < 1e-12
            and abs(probe_strict - probe_non_strict) > 1e-12
            and abs(float(probe_metrics["strictBeatBrier"])
                    - probe_expected_brier) < 1e-12
        ),
    }
    require(strict_tie_validation["passes"], "strict threshold tie validation failed")

    # ------------------------------------------------------------------
    # 6. Per-case metrics (both models, same actuals and case weights)
    print("[cohort-1268] computing per-case metrics", flush=True)
    candidate_records = []
    comparator_records = []
    paired_cases = []
    for index, t7_row in enumerate(t7_order):
        comp_row = comp_rows_for_t7[index]
        comp_row_data = comp_cases[comp_row]
        case_id = str(t7_row["caseId"])
        actual = float(actuals[index])
        weight = float(json_weights[index])
        week = str(comp_row_data["weekBlock"])
        candidate_metrics = mr.case_score_metrics(
            t7_score[index], actual, THRESHOLDS
        )
        comparator_metrics = mr.case_score_metrics(
            comp_score[index], actual, THRESHOLDS
        )
        candidate_records.append({
            "caseId": case_id,
            "outcomeId": str(t7_row["outcomeId"]),
            "targetDate": str(t7_row["targetDate"]),
            "weekBlock": week,
            "actual": actual,
            "caseWeight": weight,
            "metrics": candidate_metrics,
        })
        comparator_records.append({
            "caseId": case_id,
            "outcomeId": str(t7_row["outcomeId"]),
            "targetDate": str(t7_row["targetDate"]),
            "weekBlock": week,
            "actual": actual,
            "caseWeight": weight,
            "metrics": comparator_metrics,
        })
        paired_cases.append({
            "caseId": case_id,
            "outcomeId": str(t7_row["outcomeId"]),
            "weekBlock": week,
            "strata": t7_row.get("strata") or {},
        })

    candidate_summary = mr.summarize_case_records(candidate_records)
    comparator_summary = mr.summarize_case_records(comparator_records)
    require(
        abs(float(candidate_summary["weightSum"]) - weight_sum) <= 1e-9
        and abs(float(comparator_summary["weightSum"]) - weight_sum) <= 1e-9,
        "computed weight sums disagree with export weights",
    )
    require(
        candidate_summary["cases"] == 1268
        and comparator_summary["cases"] == 1268,
        "unexpected metric case count",
    )
    require(
        candidate_summary["distinctOutcomes"] == 1268
        and comparator_summary["distinctOutcomes"] == 1268,
        "unexpected metric distinct outcome count",
    )

    # Reproduce both stored metric sets exactly.
    stored_gate = t7_eval["arms"]["independent_heads__combined"]["gate"]
    stored_candidate_metrics = stored_gate["metrics"]["candidate"]
    stored_candidate_thresholds = stored_gate["metrics"][
        "candidateStrictBeatBrierByThreshold"
    ]
    candidate_metric_max_abs_diff = max(
        abs(float(candidate_summary["metrics"][key]) - float(value))
        for key, value in stored_candidate_metrics.items()
    )
    candidate_threshold_max_abs_diff = max(
        abs(float(candidate_summary["strictBeatBrierByThreshold"][key])
            - float(value))
        for key, value in stored_candidate_thresholds.items()
    )
    require(
        candidate_metric_max_abs_diff <= 1e-12
        and candidate_threshold_max_abs_diff <= 1e-12,
        "recomputed task7 candidate metrics do not reproduce stored metrics",
    )
    stored_comparator_metrics = comp_summary["pooled"]["metrics"]
    stored_comparator_thresholds = comp_summary["pooled"][
        "strictBeatBrierByThreshold"
    ]
    comparator_metric_max_abs_diff = max(
        abs(float(comparator_summary["metrics"][key]) - float(value))
        for key, value in stored_comparator_metrics.items()
    )
    comparator_threshold_max_abs_diff = max(
        abs(float(comparator_summary["strictBeatBrierByThreshold"][key])
            - float(value))
        for key, value in stored_comparator_thresholds.items()
    )
    require(
        comparator_metric_max_abs_diff <= 1e-12
        and comparator_threshold_max_abs_diff <= 1e-12,
        "recomputed comparator metrics do not reproduce stored summary_metrics",
    )
    require(
        abs(float(comp_summary["pooled"]["weightSum"]) - weight_sum) <= 1e-9,
        "comparator stored weightSum does not reproduce",
    )

    # Paired weighted differences and bootstrap input.
    metric_keys = (
        "crps", "medianMae", "p10Error", "p90Error", "coverage50",
        "width50", "coverage80", "width80", "strictBeatBrier",
        "pinballLower10", "pinballMedian", "pinballUpper90", "median",
    )
    paired_differences = {
        key: weighted_mean_difference(
            candidate_records, comparator_records, key
        )
        for key in metric_keys
    }
    bootstrap_keys = (
        "crps", "strictBeatBrier", "medianMae", "pinballLower10",
        "pinballUpper90", "pinballMedian", "coverage50", "width50",
        "coverage80", "width80",
    )
    case_diffs = []
    for candidate_record, comparator_record, paired_case in zip(
        candidate_records, comparator_records, paired_cases
    ):
        diffs = {}
        for key in bootstrap_keys:
            left = candidate_record["metrics"].get(key)
            right = comparator_record["metrics"].get(key)
            if left is not None and right is not None:
                diffs[key] = float(left) - float(right)
        case_diffs.append({
            "caseId": paired_case["caseId"],
            "date": candidate_record["targetDate"],
            "weekBlock": paired_case["weekBlock"],
            "weight": float(candidate_record["caseWeight"]),
            "diffs": diffs,
        })
    require(
        len(case_diffs) == 1268,
        "bootstrap input does not cover 1,268 cases",
    )

    # ------------------------------------------------------------------
    # 7. Paired week-block bootstrap (run twice for determinism)
    print("[cohort-1268] running paired week-block bootstrap", flush=True)
    bootstrap = mr.paired_block_bootstrap(
        case_diffs,
        replicates=int(args.bootstrap_replicates),
        seed=int(args.bootstrap_seed),
    )
    bootstrap_repeat = mr.paired_block_bootstrap(
        case_diffs,
        replicates=int(args.bootstrap_replicates),
        seed=int(args.bootstrap_seed),
    )
    bootstrap_deterministic = (
        json.dumps(json_safe(bootstrap), sort_keys=True)
        == json.dumps(json_safe(bootstrap_repeat), sort_keys=True)
    )
    require(bootstrap_deterministic, "bootstrap is not deterministic")
    week_block_bootstrap = bootstrap.get("weekBlockBootstrap", {})
    date_bootstrap = bootstrap.get("dateBootstrap", {})
    week_bootstrap_crps = week_block_bootstrap.get("metrics", {}).get("crps", {})
    require(
        week_block_bootstrap.get("blocks") == 7,
        "week-block bootstrap did not use 7 blocks",
    )
    require(
        week_block_bootstrap.get("replicates") == args.bootstrap_replicates,
        "week-block bootstrap replicate count mismatch",
    )
    require(
        week_bootstrap_crps.get("replicates") == args.bootstrap_replicates,
        "finite week-block CRPS replicate count mismatch",
    )
    observed_bootstrap_crps = week_bootstrap_crps.get("observed")
    require(
        observed_bootstrap_crps is not None
        and abs(float(observed_bootstrap_crps) - paired_differences["crps"])
        <= 1e-12,
        "bootstrap observed CRPS difference disagrees with paired difference",
    )
    bootstrap_upper = week_bootstrap_crps.get("ciUpper95")

    # ------------------------------------------------------------------
    # 8. Lock-In odds/calibration and frozen gate checks
    print("[cohort-1268] computing Lock-In and frozen gate audit", flush=True)
    candidate_lock_in = me._lock_in_summary(candidate_records, THRESHOLDS)
    comparator_lock_in = me._lock_in_summary(comparator_records, THRESHOLDS)
    lock_in_brier_deterioration = (
        float(candidate_lock_in["meanStrictBeatBrier"])
        - float(comparator_lock_in["meanStrictBeatBrier"])
    )
    lock_in_calibration_deterioration = (
        float(candidate_lock_in["meanCalibrationError"])
        - float(comparator_lock_in["meanCalibrationError"])
    )

    criteria = mr.frozen_release_gate_criteria()
    criteria_sha256 = mr.frozen_release_gate_sha256()
    tolerances = criteria["secondaryTolerances"]
    candidate_metrics = candidate_summary["metrics"]
    comparator_metrics = comparator_summary["metrics"]
    paired_crps_diff = paired_differences["crps"]
    crps_improvement_relative = (
        -float(paired_crps_diff) / float(comparator_metrics["crps"])
    )
    brier_deterioration = (
        float(candidate_metrics["strictBeatBrier"])
        - float(comparator_metrics["strictBeatBrier"])
    )

    coverage_errors = {}
    for interval, nominal in (("50", 0.50), ("80", 0.80)):
        candidate_coverage = candidate_metrics[f"coverage{interval}"]
        comparator_coverage = comparator_metrics[f"coverage{interval}"]
        candidate_error = abs(float(candidate_coverage) - nominal)
        comparator_error = abs(float(comparator_coverage) - nominal)
        coverage_errors[interval] = {
            "nominal": nominal,
            "candidateCoverage": candidate_coverage,
            "comparatorCoverage": comparator_coverage,
            "candidateAbsError": candidate_error,
            "comparatorAbsError": comparator_error,
            "errorDeterioration": candidate_error - comparator_error,
            "widthCandidate": candidate_metrics[f"width{interval}"],
            "widthComparator": comparator_metrics[f"width{interval}"],
        }

    candidate_thresholds = candidate_summary["strictBeatBrierByThreshold"]
    comparator_thresholds = comparator_summary["strictBeatBrierByThreshold"]
    per_threshold_deterioration = {
        str(threshold): float(candidate_thresholds[str(threshold)])
        - float(comparator_thresholds[str(threshold)])
        for threshold in THRESHOLDS
    }
    candidate_pinball_mean = float(np.mean([
        candidate_metrics["pinballLower10"],
        candidate_metrics["pinballUpper90"],
        candidate_metrics["pinballMedian"],
    ]))
    comparator_pinball_mean = float(np.mean([
        comparator_metrics["pinballLower10"],
        comparator_metrics["pinballUpper90"],
        comparator_metrics["pinballMedian"],
    ]))
    pinball_mean_difference = candidate_pinball_mean - comparator_pinball_mean
    pinball_relative_deterioration = (
        pinball_mean_difference / comparator_pinball_mean
    )
    median_mae_deterioration = (
        float(candidate_metrics["medianMae"])
        - float(comparator_metrics["medianMae"])
    )

    distinct_outcomes = len({case["outcomeId"] for case in paired_cases})
    weeks = len({case["weekBlock"] for case in paired_cases})
    primary_checks = {
        "minDistinctOutcomes": {
            "pass": distinct_outcomes >= int(
                criteria["developmentMinDistinctOutcomes"]
            ),
            "observed": distinct_outcomes,
            "required": int(criteria["developmentMinDistinctOutcomes"]),
        },
        "minWeeks": {
            "pass": weeks >= int(criteria["developmentMinWeeks"]),
            "observed": weeks,
            "required": int(criteria["developmentMinWeeks"]),
        },
        "crpsImprovementAtLeast1pct": {
            "pass": (
                crps_improvement_relative is not None
                and crps_improvement_relative >= float(
                    criteria["minCrpsImprovementRelative"]
                )
            ),
            "observedRelativeImprovement": crps_improvement_relative,
            "requiredRelativeImprovement": criteria[
                "minCrpsImprovementRelative"
            ],
        },
        "strictBrierDeteriorationAtMost0.001": {
            "pass": (
                brier_deterioration is not None
                and brier_deterioration
                <= float(criteria["maxMeanStrictBrierDeterioration"])
            ),
            "observedDeterioration": brier_deterioration,
            "maxDeterioration": criteria["maxMeanStrictBrierDeterioration"],
        },
        "coverage50ErrorDeteriorationAtMost0.02": {
            "pass": (
                coverage_errors["50"]["errorDeterioration"] is not None
                and coverage_errors["50"]["errorDeterioration"]
                <= float(criteria["maxCoverageErrorWorseThanBaseline"])
            ),
            "observedDeterioration": coverage_errors["50"][
                "errorDeterioration"
            ],
            "maxDeterioration": criteria["maxCoverageErrorWorseThanBaseline"],
        },
        "coverage80ErrorDeteriorationAtMost0.02": {
            "pass": (
                coverage_errors["80"]["errorDeterioration"] is not None
                and coverage_errors["80"]["errorDeterioration"]
                <= float(criteria["maxCoverageErrorWorseThanBaseline"])
            ),
            "observedDeterioration": coverage_errors["80"][
                "errorDeterioration"
            ],
            "maxDeterioration": criteria["maxCoverageErrorWorseThanBaseline"],
        },
        "bootstrapWeekBlockCrpsUpper95BelowZero": {
            "pass": (
                bootstrap_upper is not None
                and float(bootstrap_upper)
                < float(criteria["bootstrapCrpsCiUpperMaxExclusive"])
            ),
            "observedUpper95": bootstrap_upper,
            "required": "< 0",
            "blocks": week_block_bootstrap.get("blocks", 0),
            "replicates": int(
                week_block_bootstrap.get("replicates", args.bootstrap_replicates)
            ),
        },
    }
    primary_gate_pass = all(check["pass"] for check in primary_checks.values())

    secondary_checks = {
        "medianMaeDeteriorationAtMostTolerance": {
            "pass": (
                median_mae_deterioration is not None
                and median_mae_deterioration
                <= float(tolerances["maxMedianMaeDeterioration"])
            ),
            "observedDeterioration": median_mae_deterioration,
            "maxDeterioration": tolerances["maxMedianMaeDeterioration"],
        },
        "pinballRelativeDeteriorationAtMostTolerance": {
            "pass": (
                pinball_relative_deterioration is not None
                and pinball_relative_deterioration
                <= float(tolerances["maxPinballRelativeDeterioration"])
            ),
            "observedRelativeDeterioration": pinball_relative_deterioration,
            "maxRelativeDeterioration": tolerances[
                "maxPinballRelativeDeterioration"
            ],
            "candidatePinballMean": candidate_pinball_mean,
            "comparatorPinballMean": comparator_pinball_mean,
        },
        "perThresholdStrictBrierDeterioration": {
            "pass": (
                bool(per_threshold_deterioration)
                and max(per_threshold_deterioration.values())
                <= float(tolerances["maxPerThresholdStrictBrierDeterioration"])
            ),
            "observedMaxDeterioration": (
                max(per_threshold_deterioration.values())
                if per_threshold_deterioration else None
            ),
            "maxDeterioration": tolerances[
                "maxPerThresholdStrictBrierDeterioration"
            ],
            "byThreshold": per_threshold_deterioration,
        },
        "lockInOddsBrierDeterioration": {
            "pass": (
                lock_in_brier_deterioration is not None
                and lock_in_brier_deterioration
                <= float(tolerances.get(
                    "maxLockInOddsBrierDeterioration", 0.001
                ))
            ),
            "observedDeterioration": lock_in_brier_deterioration,
            "maxDeterioration": tolerances.get(
                "maxLockInOddsBrierDeterioration", 0.001
            ),
        },
        "lockInOddsMeanCalibrationErrorDeterioration": {
            "pass": (
                lock_in_calibration_deterioration is not None
                and lock_in_calibration_deterioration
                <= float(tolerances.get(
                    "maxLockInOddsMeanCalibrationErrorDeterioration", 0.01
                ))
            ),
            "observedDeterioration": lock_in_calibration_deterioration,
            "maxDeterioration": tolerances.get(
                "maxLockInOddsMeanCalibrationErrorDeterioration", 0.01
            ),
        },
    }
    secondary_gate_pass = all(
        check["pass"] for check in secondary_checks.values()
    )
    development_launch_gate_pass = primary_gate_pass and secondary_gate_pass

    # Subgroups with frozen claim minima.
    subgroup_report = me._subgroup_report(
        paired_cases,
        candidate_records,
        comparator_records,
        [],
        thresholds=THRESHOLDS,
        min_outcomes=int(criteria["subgroupMinDistinctOutcomes"]),
        min_weeks=int(criteria["subgroupMinWeeks"]),
    )
    subgroup_groups = {}
    claim_ineligible = []
    for field, groups in subgroup_report["groups"].items():
        subgroup_groups[field] = {}
        for group, entry in groups.items():
            subgroup_groups[field][group] = {
                "field": field,
                "group": group,
                "cases": entry["cases"],
                "distinctOutcomes": entry["distinctOutcomes"],
                "weeks": entry["weeks"],
                "claimEligible": entry["claimEligible"],
                "reportingStatus": entry["reportingStatus"],
                "candidateCrps": (
                    entry["ensemble"].get("metrics") or {}
                ).get("crps"),
                "comparatorCrps": (
                    entry["baseline"].get("metrics") or {}
                ).get("crps"),
                "crpsDifference": entry["crpsDifference"],
                "crpsImprovementRelative": entry["crpsImprovementRelative"],
            }
            if not entry["claimEligible"]:
                claim_ineligible.append({
                    "field": field,
                    "group": group,
                    "distinctOutcomes": entry["distinctOutcomes"],
                    "weeks": entry["weeks"],
                    "reason": (
                        f"distinctOutcomes<{criteria['subgroupMinDistinctOutcomes']} "
                        f"or weeks<{criteria['subgroupMinWeeks']}"
                    ),
                })
    subgroups = {
        "fields": subgroup_report["fields"],
        "minimums": {
            "distinctOutcomes": int(criteria["subgroupMinDistinctOutcomes"]),
            "weeks": int(criteria["subgroupMinWeeks"]),
            "strata": list(criteria["subgroupStrata"]),
        },
        "groups": subgroup_groups,
        "worstSubgroup": subgroup_report.get("worstSubgroup"),
        "worstClaimEligibleSubgroup": subgroup_report.get(
            "worstClaimEligibleSubgroup"
        ),
        "claimIneligibleGroups": claim_ineligible,
    }

    blockers = []
    for name, check in primary_checks.items():
        if not check["pass"]:
            blockers.append(f"primary:{name}")
    for name, check in secondary_checks.items():
        if not check["pass"]:
            blockers.append(f"secondary:{name}")
    blockers.extend([
        "comparator:non_authoritative_uncalibrated_diagnostic",
        "evidence:development_only_7_iso_weeks",
        "evidence:confirmation_and_untouched_holdout_pending",
        "evidence:verified_prospective_saved_weekly_lock_in_absent",
        "subgroup:claim_minimum_unmet_for_historyBucket=sparse_1_4",
        "policy:no_release_gate_pass_or_activation_claim",
    ])

    # Stored task7 reference context (different baseline; not this audit).
    stored_primary_failures = [
        name for name, check in stored_gate.get("checks", {}).items()
        if not check.get("pass")
    ]
    stored_secondary_failures = [
        name for name, check in stored_gate.get("secondaryChecks", {}).items()
        if not check.get("pass")
    ]
    stored_context = {
        "source": str(
            (TASK7_EVAL_DIR / "evaluation_summary.json").relative_to(ROOT)
        ),
        "baseline": "recent_empirical_baseline",
        "primaryGatePass": stored_gate.get("primaryGatePass"),
        "secondaryGatePass": stored_gate.get("secondaryGatePass"),
        "developmentGatePass": stored_gate.get("developmentGatePass"),
        "activationStatus": stored_gate.get("activationStatus"),
        "activationAllowed": stored_gate.get("activationAllowed"),
        "primaryFailures": stored_primary_failures,
        "secondaryFailures": stored_secondary_failures,
        "checks": stored_gate.get("checks"),
        "secondaryChecks": stored_gate.get("secondaryChecks"),
        "note": (
            "Stored task7 development gate was measured against the "
            "recent-empirical baseline, not the released comparator.  It is "
            "reference context only and is not the audit result of this "
            "script."
        ),
    }

    # ------------------------------------------------------------------
    # 9. Evidence-classification validation (no production mislabelling)
    provider_flags = comp_manifest["providerFlags"]
    candidate_classification = {
        "evidenceKind": t7_manifest.get("evidenceKind"),
        "activationStatus": t7_manifest.get("activationStatus"),
        "defaultForecastChanged": t7_manifest.get("defaultForecastChanged"),
        "selectionStatus": t7_manifest.get("selectionStatus"),
        "realHeadsPresent": t7_manifest.get("realHeadsPresent"),
        "candidateIsProductionEvidence": False,
        "releaseGatePassClaim": False,
        "activationClaim": False,
        "note": (
            "Real fitted task4-6 heads, but a bounded development-only, "
            "inactive experimental export; never release-gate or production "
            "evidence."
        ),
    }
    comparator_classification = {
        "classification": comp_manifest.get("classification"),
        "evidenceKind": comp_manifest.get("evidenceKind"),
        "notReleaseGateEvidence": comp_manifest.get("notReleaseGateEvidence"),
        "noActivationClaim": comp_manifest.get("noActivationClaim"),
        "providerKind": comp_manifest.get("provider", {}).get("providerKind"),
        "providerFlags": {
            "authoritativeClassFlag": provider_flags.get(
                "authoritativeClassFlag"
            ),
            "productionEquivalentClassFlag": provider_flags.get(
                "productionEquivalentClassFlag"
            ),
            "verifiedProductionReference": provider_flags.get(
                "verifiedProductionReference"
            ),
            "qualifiedAsVerifiedProductionReference": provider_flags.get(
                "qualifiedAsVerifiedProductionReference"
            ),
            "productionComparatorAvailable": provider_flags.get(
                "productionComparatorAvailable"
            ),
        },
        "comparatorIsProductionEvidence": False,
        "note": (
            "The provider class advertises production/authoritative "
            "capabilities by contract, but all 1,268 frozen historical cases "
            "are classified non_authoritative_uncalibrated_diagnostic.  This "
            "export does not qualify as a verified production reference."
        ),
    }
    require(
        candidate_classification["evidenceKind"] == "real"
        and candidate_classification["activationStatus"]
        == "inactive_experimental"
        and candidate_classification["defaultForecastChanged"] is False,
        "candidate evidence classification changed unexpectedly",
    )
    require(
        comparator_classification["classification"]
        == "non_authoritative_uncalibrated_diagnostic"
        and comparator_classification["notReleaseGateEvidence"] is True
        and comparator_classification["noActivationClaim"] is True
        and comparator_classification["providerFlags"][
            "verifiedProductionReference"] is False
        and comparator_classification["providerFlags"][
            "qualifiedAsVerifiedProductionReference"] is False
        and comparator_classification["providerFlags"][
            "productionComparatorAvailable"] is False,
        "comparator evidence classification changed unexpectedly",
    )

    # ------------------------------------------------------------------
    # 10. Build scorecard payload
    script_path = Path(__file__).resolve()
    reproduce_command = (
        "cd /home/aether/Documents/fantasy/fantasy-projections && "
        "PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python "
        "implementation/scripts/eval_cohort_1268_vs_comparator.py"
    )
    t7_coverage = t7_manifest.get("cohort", {}).get("exclusionCounts", {})
    comp_coverage = comp_manifest.get("coverage", {})
    scorecard = {
        "schema": SCORECARD_SCHEMA,
        "generatedAtUtc": utc_now(),
        "evidenceClassification": {
            "purpose": "retrospective paired diagnostic scorecard",
            "comparatorClassification": (
                "non_authoritative_uncalibrated_diagnostic"
            ),
            "candidateIsProductionEvidence": False,
            "comparatorIsProductionEvidence": False,
            "releaseGatePassClaim": False,
            "activationClaim": False,
            "notReleaseGateEvidence": True,
            "noActivationClaim": True,
            "defaultForecastChanged": False,
        },
        "command": {
            "reproduceCommand": reproduce_command,
            "argv": sys.argv,
            "executable": sys.executable,
            "script": str(script_path.relative_to(ROOT)),
            "scriptSha256": sha256_file(script_path),
            "cwd": str(Path.cwd()),
            "pythonDontWriteBytecode": os.environ.get(
                "PYTHONDONTWRITEBYTECODE"
            ),
            "python": sys.version,
            "numpy": np.__version__,
            "startedAtUtc": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "inputs": input_records,
        "inputVerification": {
            "expectedHashesAllMatch": True,
            "sha256sums": sha_checks,
            "task7ManifestFileHashes": t7_manifest_files,
            "comparatorManifestFileHashes": comp_manifest_files,
            "comparatorManifestChecksum": {
                "declared": comp_manifest["manifestChecksum"],
                "recomputed": recomputed_manifest_checksum,
                "match": (
                    recomputed_manifest_checksum
                    == comp_manifest["manifestChecksum"]
                ),
            },
            "comparatorCaseSetSha256": comp_manifest["caseSetSha256"],
            "comparatorSeedManifestSha256": comp_manifest[
                "seedManifestSha256"
            ],
            "comparatorScoringWeightsSha256": comp_manifest[
                "scoringWeightsSha256"
            ],
            "comparatorThresholdsSha256": comp_manifest[
                "thresholdsSha256"
            ],
            "canonicalPrimaryWeights": canonical_weights,
            "canonicalPrimaryScoringVersion": canonical_scoring_version,
            "primaryScoringWeightsSha256": ro.canonical_json_sha256(
                canonical_weights
            ),
            "task7StoredEvaluationSummarySha256": (
                EXPECTED_TASK7_EVALUATION_SUMMARY_SHA256
            ),
            "comparatorManifestSourceEvaluationSummarySha256": (
                comp_manifest.get("metricReferenceValidation", {})
                .get("sourceEvaluationSummarySha256")
            ),
            "comparatorDbIntegrity": comp_manifest.get("dbIntegrity"),
        },
        "cohort": {
            "task7": t7_facts,
            "comparator": comp_facts,
            "intersectionCount": len(intersection),
            "task7OnlyCount": len(t7_id_set - comp_id_set),
            "comparatorOnlyCount": len(comp_id_set - t7_id_set),
            "distinctOutcomes": 1268,
            "verifiedPlayedCases": t7_played_cases,
            "weekBlockCount": 7,
            "weekBlocks": dict(sorted(t7_week_counts.items())),
            "weekBlockCountsComparator": dict(sorted(
                Counter(str(row["weekBlock"]) for row in comp_cases).items()
            )),
            "targetDates": sorted({str(row["targetDate"]) for row in t7_cases}),
            "foldCounts": dict(sorted(Counter(
                int(row["fold"]) for row in t7_cases
            ).items())),
            "task7SelectionExclusionCounts": t7_coverage,
            "comparatorCoverage": {
                "excludedCases": comp_coverage.get("excludedCases"),
                "unavailableCases": comp_coverage.get("unavailableCases"),
                "usableCases": comp_coverage.get("usableCases"),
                "fallbackCases": comp_coverage.get("fallbackCases"),
                "productionEquivalentCases": comp_coverage.get(
                    "productionEquivalentCases"
                ),
                "productionComparatorAvailable": comp_coverage.get(
                    "productionComparatorAvailable"
                ),
                "verifiedProductionReferenceCases": comp_coverage.get(
                    "verifiedProductionReferenceCases"
                ),
                "historicallyReconstructableReferenceCases": comp_coverage.get(
                    "historicallyReconstructableReferenceCases"
                ),
                "nonAuthoritativeUncalibratedDiagnosticCases": (
                    comp_coverage.get(
                        "nonAuthoritativeUncalibratedDiagnosticCases"
                    )
                ),
                "reasons": comp_coverage.get("reasons"),
            },
            "scoringCoverage": {
                "matchedCases": 1268,
                "metricCases": 1268,
                "excludedCases": 0,
                "unavailableCases": 0,
                "reason": (
                    "all 1,268 matched cases have finite score draws and a "
                    "finite comparator-reconstructed actual"
                ),
            },
            "weighting": weighting_note,
        },
        "metrics": {
            "candidate": {
                "label": "task7_real_head_development_candidate",
                "candidateId": t7_manifest.get("candidateId"),
                "candidateVersion": t7_manifest.get("candidateVersion"),
                "arm": t7_manifest.get("exportedArm"),
                "ablation": t7_manifest.get("exportedAblation"),
                "caseCount": candidate_summary["cases"],
                "distinctOutcomes": candidate_summary[
                    "distinctOutcomes"
                ],
                "weightSum": candidate_summary["weightSum"],
                "metrics": candidate_summary["metrics"],
                "strictBeatBrierByThreshold": candidate_thresholds,
            },
            "comparator": {
                "label": "released_production_diagnostic_comparator",
                "providerId": comp_manifest.get("provider", {}).get(
                    "providerId"
                ),
                "providerVersion": comp_manifest.get("provider", {}).get(
                    "providerVersion"
                ),
                "classification": comp_manifest.get("classification"),
                "caseCount": comparator_summary["cases"],
                "distinctOutcomes": comparator_summary[
                    "distinctOutcomes"
                ],
                "weightSum": comparator_summary["weightSum"],
                "metrics": comparator_summary["metrics"],
                "strictBeatBrierByThreshold": comparator_thresholds,
            },
            "pairedDifferencesCandidateMinusComparator": paired_differences,
            "relative": {
                "crpsImprovementRelative": crps_improvement_relative,
                "crpsDeteriorationRelative": -crps_improvement_relative,
                "strictBeatBrierDeterioration": brier_deterioration,
                "coverageErrorDeterioration": {
                    interval: coverage_errors[interval][
                        "errorDeterioration"
                    ]
                    for interval in ("50", "80")
                },
                "coverage": coverage_errors,
                "medianMaeDeterioration": median_mae_deterioration,
                "pinballMeanCandidate": candidate_pinball_mean,
                "pinballMeanComparator": comparator_pinball_mean,
                "pinballMeanDifference": pinball_mean_difference,
                "pinballRelativeDeterioration": (
                    pinball_relative_deterioration
                ),
                "perThresholdStrictBrierDeterioration": (
                    per_threshold_deterioration
                ),
                "lockInOddsBrierDeterioration": (
                    lock_in_brier_deterioration
                ),
                "lockInOddsMeanCalibrationErrorDeterioration": (
                    lock_in_calibration_deterioration
                ),
            },
        },
        "bootstrap": {
            "method": (
                "shared ml_replay.paired_block_bootstrap; paired weighted "
                "differences resampled by sorted ISO week blocks with "
                "replacement"
            ),
            "seed": int(args.bootstrap_seed),
            "replicates": int(args.bootstrap_replicates),
            "blocks": week_block_bootstrap.get("blocks"),
            "candidateMinusComparatorCrps": week_bootstrap_crps,
            "weekBlockBootstrap": week_block_bootstrap,
            "dateBootstrapCrps": date_bootstrap.get("metrics", {}).get(
                "crps"
            ),
            "deterministicAcrossTwoRuns": bootstrap_deterministic,
            "observedMatchesPairedDifference": True,
        },
        "lockIn": {
            "supportedByScoreDraws": True,
            "method": (
                "shared ml_ensemble._lock_in_summary over score draws; strict "
                "FPTS > threshold beat probabilities, probability Brier and "
                "absolute calibration error"
            ),
            "thresholds": list(THRESHOLDS),
            "candidate": candidate_lock_in,
            "comparator": comparator_lock_in,
            "candidateImpliedBeatOdds": implied_odds(
                candidate_lock_in["probabilities"]
            ),
            "comparatorImpliedBeatOdds": implied_odds(
                comparator_lock_in["probabilities"]
            ),
            "brierDeterioration": lock_in_brier_deterioration,
            "meanCalibrationErrorDeterioration": (
                lock_in_calibration_deterioration
            ),
            "note": (
                "This is score-draw threshold calibration.  The separately "
                "required contemporaneous prospective saved weekly Lock-In "
                "decisions were not supplied and cannot be constructed from "
                "these development draws."
            ),
        },
        "gateAudit": {
            "policyVersion": criteria["policyVersion"],
            "criteriaSha256": criteria_sha256,
            "criteria": criteria,
            "block": "development",
            "comparison": "candidate minus released comparator",
            "cohort": {
                "cases": 1268,
                "distinctOutcomes": distinct_outcomes,
                "weeks": weeks,
            },
            "primaryChecks": primary_checks,
            "primaryGatePass": primary_gate_pass,
            "secondaryChecks": secondary_checks,
            "secondaryGatePass": secondary_gate_pass,
            "developmentLaunchGatePass": development_launch_gate_pass,
            "subgroups": subgroups,
            "blockers": blockers,
            "activationAllowed": False,
            "activationClaim": False,
            "note": (
                "Development-block audit against the frozen release-gate "
                "policy only.  The comparator is non-authoritative and only "
                "seven weeks exist; no release-gate pass or activation may be "
                "claimed."
            ),
        },
        "context": {
            "storedTask7GateVsRecentEmpiricalBaseline": stored_context,
        },
        "validation": {
            "shapeAndAlignment": {
                "task7ScoreDrawsShape": list(t7_score.shape),
                "comparatorScoreDrawsShape": list(comp_score.shape),
                "caseIdIntersection": len(intersection),
                "caseIdUniqueTask7": len(t7_id_set) == 1268,
                "caseIdUniqueComparator": len(comp_id_set) == 1268,
                "exactCanonicalCaseIdMatch": True,
                "comparatorRowTask7RowIndexMatches": True,
                "seedsMatch": True,
                "weekBlocksMatch": True,
                "scoreDrawsAllFinite": True,
                "actualsAllFinite": True,
            },
            "weights": {
                "task7NpzVsJsonMaxAbsDiff": weight_max_abs_diff_task7,
                "comparatorVsJsonMaxAbsDiff": weight_max_abs_diff_comp,
                "comparatorVsTask7NpzMaxAbsDiff": weight_max_abs_diff_draws,
                "weightSum": weight_sum,
                "allWeightsUniform": len(weighting_note[
                    "caseWeightValues"
                ]) == 1,
                "perOutcomeSelectedOriginWeightSum": weighting_note[
                    "perOutcomeSelectedOriginWeightSum"
                ],
                "note": weighting_note["note"],
            },
            "strictTies": strict_tie_validation,
            "rescoring": {
                "task7LineScoresMaxAbsDiff": line_score_max_abs_diff,
                "task7ScoreDrawsMaxAbsDiff": task7_rescore_max_abs_diff,
                "task7ExactDraws": task7_rescore_exact,
                "task7TotalDraws": int(t7_score.size),
                "comparatorScoreDrawsMaxAbsDiff": comp_rescore_max_abs_diff,
                "comparatorExactDraws": comp_rescore_exact,
                "comparatorTotalDraws": int(comp_score_flat.size),
                "allScoreDrawsCoherent": True,
            },
            "metricReference": {
                "candidateMatchesStoredMetrics": True,
                "candidateMetricMaxAbsDiff": candidate_metric_max_abs_diff,
                "candidateThresholdMaxAbsDiff": (
                    candidate_threshold_max_abs_diff
                ),
                "comparatorMatchesStoredMetrics": True,
                "comparatorMetricMaxAbsDiff": comparator_metric_max_abs_diff,
                "comparatorThresholdMaxAbsDiff": (
                    comparator_threshold_max_abs_diff
                ),
                "task7StoredSource": str(
                    (TASK7_EVAL_DIR / "evaluation_summary.json").relative_to(
                        ROOT
                    )
                ),
                "comparatorStoredSource": str(
                    (COMPARATOR_DIR / "summary_metrics.json").relative_to(ROOT)
                ),
                "note": (
                    "Both stored metric sets use actual outcomes reconstructed "
                    "from the read-only main database; candidate reproduction "
                    "via the comparator rowActual and shared metric function "
                    "matches the stored task7 candidate metrics."
                ),
            },
            "bootstrapDeterminism": {
                "identicalAcrossTwoRuns": bootstrap_deterministic,
                "seed": int(args.bootstrap_seed),
                "replicates": int(args.bootstrap_replicates),
                "blocks": week_block_bootstrap.get("blocks"),
                "observedMatchesPairedDifference": True,
                "observedCrpsDifference": observed_bootstrap_crps,
                "pairedCrpsDifference": paired_crps_diff,
            },
            "evidenceClassification": {
                "candidate": candidate_classification,
                "comparator": comparator_classification,
                "candidateScoreNotProductionEvidence": True,
                "noReleaseGatePassClaim": True,
                "noActivationClaim": True,
            },
            "allValidationChecksPassed": True,
        },
        "limitations": [
            "Retrospective diagnostic only; not release-gate, activation or "
            "model-winner evidence.",
            "The comparator is classified non_authoritative_uncalibrated_"
            "diagnostic (all 1,268 cases); its provider class advertises "
            "production capabilities but no verified production reference is "
            "available.",
            "Development cohort covers only 7 ISO weeks, below the frozen "
            "8-week development minimum; confirmation (2026-12-16..2027-01-31) "
            "and untouched holdout (2027-02-01..2027-03-31) remain pending.",
            "The selected cohort contains one origin per outcome with uniform "
            "1/3 case weight (selected-origin weight sum 1/3 per outcome); "
            "all weighted metrics are equal to their unweighted counterparts.",
            "Score-draw Lock-In threshold calibration is computable, but the "
            "frozen weekly Lock-In requirement calls for independently "
            "verified contemporaneous prospective saved decisions, which "
            "were not provided.",
            "Comparator coverage is mostly fallback (1,265/1,268); its "
            "calibration and context are uncalibrated historical fallbacks.",
            "Subgroup historyBucket=sparse_1_4 has 45 distinct outcomes, below "
            "the 50-outcome subgroup claim minimum; it is descriptive only.",
            "Stored task7 reference-gate results used the recent-empirical "
            "baseline and are not a substitute for this comparator audit.",
        ],
        "outputs": {
            "scorecard": str(
                (output_dir / "scorecard.json").relative_to(ROOT)
            ),
            "report": str(report_path.relative_to(ROOT)),
            "sha256sums": str(
                (output_dir / "SHA256SUMS").relative_to(ROOT)
            ),
        },
    }

    # ------------------------------------------------------------------
    # 11. Finish timing, write scorecard and report
    elapsed = __import__("time").time() - start_time
    scorecard["command"]["finishedAtUtc"] = utc_now()
    scorecard["command"]["elapsedSeconds"] = round(elapsed, 3)

    # Compute report context before writing; it includes scorecard hash.
    report_title = (
        "# Cohort 1,268 scorecard: task7 real-head candidate vs released "
        "comparator"
    )
    # Compact helper tables for the report.
    metric_rows = []
    metric_specs = [
        ("CRPS", "crps", 9),
        ("Median MAE", "medianMae", 6),
        ("Pinball 0.10", "pinballLower10", 6),
        ("Pinball 0.50", "pinballMedian", 6),
        ("Pinball 0.90", "pinballUpper90", 6),
        ("Coverage 50", "coverage50", 6),
        ("Coverage 80", "coverage80", 6),
        ("Width 50", "width50", 6),
        ("Width 80", "width80", 6),
        ("Strict-threshold Brier", "strictBeatBrier", 6),
    ]
    for label, key, digits in metric_specs:
        metric_rows.append([
            label,
            fmt(candidate_metrics[key], digits),
            fmt(comparator_metrics[key], digits),
            fmt(paired_differences[key], digits),
        ])
    for threshold in THRESHOLDS:
        key = str(threshold)
        metric_rows.append([
            f"Strict Brier @ {threshold}",
            fmt(candidate_thresholds[key], 6),
            fmt(comparator_thresholds[key], 6),
            fmt(per_threshold_deterioration[key], 6),
        ])

    reliability_rows = []
    for threshold in THRESHOLDS:
        key = str(threshold)
        reliability_rows.append([
            key,
            fmt(candidate_lock_in["probabilities"][key], 6),
            fmt(comparator_lock_in["probabilities"][key], 6),
            fmt(candidate_lock_in["observedBeatRates"][key], 6),
            fmt(candidate_lock_in["calibrationErrorByThreshold"][key], 6),
            fmt(comparator_lock_in["calibrationErrorByThreshold"][key], 6),
            fmt(candidate_lock_in["strictBeatBrierByThreshold"][key], 6),
            fmt(comparator_lock_in["strictBeatBrierByThreshold"][key], 6),
        ])

    primary_rows = []
    for name, check in primary_checks.items():
        observed = check.get("observed", check.get(
            "observedRelativeImprovement", check.get(
                "observedDeterioration", check.get("observedUpper95")
            )
        ))
        required = check.get("required", check.get(
            "requiredRelativeImprovement", check.get(
                "maxDeterioration"
            )
        ))
        if required is None and "required" in check:
            required = check["required"]
        primary_rows.append([name, pass_label(check["pass"]),
                             fmt(observed, 9), str(required)])
    secondary_rows = []
    for name, check in secondary_checks.items():
        observed = check.get(
            "observedDeterioration",
            check.get("observedRelativeDeterioration",
                      check.get("observedMaxDeterioration")),
        )
        required = check.get(
            "maxDeterioration",
            check.get("maxRelativeDeterioration",
                      check.get("maxDeterioration")),
        )
        secondary_rows.append([name, pass_label(check["pass"]),
                               fmt(observed, 9), str(required)])

    subgroup_rows = []
    for field, groups in subgroup_groups.items():
        for group, entry in groups.items():
            subgroup_rows.append([
                field,
                group,
                entry["cases"],
                entry["distinctOutcomes"],
                entry["weeks"],
                pass_label(entry["claimEligible"]),
                fmt(entry["crpsDifference"], 9),
                fmt(entry["crpsImprovementRelative"], 9),
            ])

    input_rows = []
    for record in input_records:
        input_rows.append([
            record["role"],
            record["path"],
            record["sha256"],
            pass_label(record["matchesExpected"]),
        ])

    stored_primary_failed_text = ", ".join(stored_primary_failures) or "none"
    stored_secondary_failed_text = (
        ", ".join(stored_secondary_failures) or "none"
    )
    primary_failed = [
        name for name, check in primary_checks.items() if not check["pass"]
    ]
    secondary_failed = [
        name for name, check in secondary_checks.items() if not check["pass"]
    ]

    report_lines = []
    report_lines.append(report_title)
    report_lines.append("")
    report_lines.append(
        "**Classification:** retrospective paired diagnostic scorecard only. "
        "The comparator is `non_authoritative_uncalibrated_diagnostic` for all "
        "1,268 cases; the candidate is an inactive development export. No "
        "release-gate pass, activation or default-model change is claimed."
    )
    report_lines.append("")
    report_lines.append("## Executive summary")
    report_lines.append("")
    report_lines.append(
        f"- Intersection: **1,268 / 1,268** canonical caseIds; both exports "
        f"have 1,268 unique outcomes, 1,268 verified played cases and 7 ISO "
        f"weeks ({', '.join(sorted(t7_week_counts))})."
    )
    report_lines.append(
        f"- CRPS: candidate **{fmt(candidate_metrics['crps'], 9)}** vs "
        f"comparator **{fmt(comparator_metrics['crps'], 9)}**; paired "
        f"candidate-minus-comparator difference **{fmt(paired_differences['crps'], 9)}**."
    )
    report_lines.append(
        f"- Week-block bootstrap (7 blocks, 2,000 replicates, seed 20261220): "
        f"observed **{fmt(observed_bootstrap_crps, 9)}**, 95% interval "
        f"**[{fmt(week_bootstrap_crps.get('ciLower95'), 9)}, "
        f"{fmt(week_bootstrap_crps.get('ciUpper95'), 9)}]**, upper endpoint "
        f"**{fmt(week_bootstrap_crps.get('ciUpper95'), 9)}**."
    )
    report_lines.append(
        f"- Crude development-gate verdict: **{'PASS' if development_launch_gate_pass else 'FAIL'}** "
        f"(primary {'pass' if primary_gate_pass else 'fail'}; secondary "
        f"{'pass' if secondary_gate_pass else 'fail'}). Failed primary checks: "
        f"{', '.join(primary_failed) or 'none'}; failed secondary checks: "
        f"{', '.join(secondary_failed) or 'none'}."
    )
    report_lines.append(
        "- External blockers: only 7 of 8 required development weeks; "
        "comparator is not a verified production reference; confirmation and "
        "untouched holdout are pending; verified prospective weekly Lock-In "
        "evidence is absent."
    )
    report_lines.append("")
    report_lines.append("## Exact command")
    report_lines.append("")
    report_lines.append("```bash")
    report_lines.append(reproduce_command)
    report_lines.append("```")
    report_lines.append("")
    report_lines.append(
        "All hash/manifest verification, metric computation, bootstrap, "
        "rescoring and gate checks are performed inside this command. The "
        "script does not open the main database and writes only the scorecard "
        "directory and this report."
    )
    report_lines.append("")
    report_lines.append(
        f"Script SHA256: `{sha256_file(script_path)}`. Python "
        f"`{sys.version.split()[0]}`; numpy `{np.__version__}`; "
        f"PYTHONDONTWRITEBYTECODE=`{os.environ.get('PYTHONDONTWRITEBYTECODE')}`."
    )
    report_lines.append("")
    report_lines.append("## Inputs and hash verification")
    report_lines.append("")
    report_lines.append(md_table(
        ["Role", "Path", "SHA256", "Pinned match"], input_rows
    ))
    report_lines.append("")
    report_lines.append(
        "Every entry in the three delivered `SHA256SUMS` files also matched; "
        "both manifests' internal file-hash maps matched; the comparator "
        "`manifestChecksum` recomputed to "
        f"`{recomputed_manifest_checksum}` and matched the declared value; "
        "caseSet, seedManifest, scoringWeights and thresholds SHA256 values "
        "recomputed and matched. Canonical primary scoring weights and "
        f"scoring version `{canonical_scoring_version}` match both exports and "
        "the frozen threshold grid [10.6, 16.5, 19.95, 22.35]."
    )
    report_lines.append("")
    report_lines.append("## Cohort and coverage")
    report_lines.append("")
    report_lines.append(md_table(
        ["Fact", "Value"],
        [
            ["Task7 cases", "1,268"],
            ["Comparator cases", "1,268"],
            ["Exact canonical caseId intersection", "1,268"],
            ["Task7-only / comparator-only", "0 / 0"],
            ["Distinct outcomes (both)", "1,268"],
            ["Distinct players", str(t7_facts["distinctPlayers"])],
            ["Target dates", str(t7_facts["distinctTargetDates"])],
            ["ISO weeks", "7"],
            ["Week blocks and counts", ", ".join(
                f"{week}: {count}"
                for week, count in sorted(t7_week_counts.items())
            )],
            ["Verified played cases", "1,268"],
            ["Task7 status", "usable 1,268"],
            ["Comparator status", "usable 3; fallback 1,265; excluded 0; "
             "unavailable 0"],
            ["Comparator classification", "non_authoritative_uncalibrated_"
             "diagnostic 1,268"],
            ["Scoring exclusions", "0 (all 1,268 have finite draws and actuals)"],
        ],
    ))
    report_lines.append("")
    report_lines.append(
        "Task7 upstream cohort-selection exclusions (not scoring exclusions): "
        f"`{json.dumps(t7_coverage, sort_keys=True)}`. Comparator fallback "
        f"reasons: `{json.dumps(comp_coverage.get('reasons', {}), sort_keys=True)}`."
    )
    report_lines.append("")
    report_lines.append(
        "**Case weights.** Both exports carry uniform `caseWeight = 1/3` "
        f"(weightSum `{weight_sum:.6f}`). In the selected cohort each outcome "
        "appears once (the lead-offset-1 origin), so the selected-origin weight "
        "sum per outcome is 1/3, not 1; this is consistent with the task7 "
        "three-origin allocation and the selection. Because all selected weights are equal, "
        "all reported weighted means and block-bootstrap ratios equal their "
        "unweighted counterparts. Weights matched between candidate and "
        "comparator and were used consistently."
    )
    report_lines.append("")
    report_lines.append("## Paired score metrics")
    report_lines.append("")
    report_lines.append(md_table(
        ["Metric", "Candidate", "Comparator", "Paired diff (cand - comp)"],
        metric_rows,
    ))
    report_lines.append("")
    report_lines.append("### Reliability / Lock-In threshold calibration")
    report_lines.append("")
    report_lines.append(
        "Beat probability is P(FPTS > threshold) using the strict rule (ties "
        "do not beat). Calibration error is |mean predicted beat probability "
        "- observed strict beat rate|."
    )
    report_lines.append("")
    report_lines.append(md_table(
        ["Threshold", "Cand P(beat)", "Comp P(beat)", "Observed beat rate",
         "Cand calib err", "Comp calib err", "Cand Brier", "Comp Brier"],
        reliability_rows,
    ))
    report_lines.append("")
    report_lines.append(
        f"Lock-In mean Brier: candidate `{fmt(candidate_lock_in['meanStrictBeatBrier'], 9)}`, "
        f"comparator `{fmt(comparator_lock_in['meanStrictBeatBrier'], 9)}`, "
        f"deterioration `{fmt(lock_in_brier_deterioration, 9)}`. Mean calibration "
        f"error: candidate `{fmt(candidate_lock_in['meanCalibrationError'], 9)}`, "
        f"comparator `{fmt(comparator_lock_in['meanCalibrationError'], 9)}`, "
        f"deterioration `{fmt(lock_in_calibration_deterioration, 9)}`."
    )
    report_lines.append("")
    report_lines.append(
        "Score draws support Lock-In threshold probabilities/calibration for "
        "all four thresholds. The frozen weekly Lock-In requirement separately "
        "requires independently verified contemporaneous prospective saved "
        "decisions; those were not provided and cannot be built from this "
        "development cohort."
    )
    report_lines.append("")
    report_lines.append("## Paired differences and bootstrap")
    report_lines.append("")
    report_lines.append(
        f"- CRPS difference (candidate minus comparator): "
        f"**{fmt(paired_differences['crps'], 9)}**; relative CRPS improvement "
        f"(comparator-based): **{fmt(crps_improvement_relative, 9)}** "
        f"(**{pct(crps_improvement_relative)}**), i.e. a "
        f"**{pct(-crps_improvement_relative)}** deterioration. Gate requires "
        f"improvement >= {pct(criteria['minCrpsImprovementRelative'])}."
    )
    report_lines.append(
        f"- Week-block bootstrap CRPS difference: observed "
        f"**{fmt(observed_bootstrap_crps, 9)}**, bootstrap mean "
        f"`{fmt(week_bootstrap_crps.get('bootstrapMean'), 9)}`, 95% interval "
        f"**[{fmt(week_bootstrap_crps.get('ciLower95'), 9)}, "
        f"{fmt(week_bootstrap_crps.get('ciUpper95'), 9)}]**, upper endpoint "
        f"**{fmt(week_bootstrap_crps.get('ciUpper95'), 9)}** (required < 0). "
        f"Blocks=7, replicates=2,000, seed=20261220; two runs were identical."
    )
    report_lines.append(
        f"- Strict-threshold Brier deterioration: "
        f"**{fmt(brier_deterioration, 9)}** (limit <= 0.001). Per-threshold "
        f"maximum deterioration: **{fmt(max(per_threshold_deterioration.values()), 9)}** "
        f"at threshold "
        f"{max(per_threshold_deterioration, key=per_threshold_deterioration.get)} "
        f"(secondary limit <= 0.002)."
    )
    report_lines.append(
        f"- Coverage error (absolute error vs nominal): 50 -> deterioration "
        f"**{fmt(coverage_errors['50']['errorDeterioration'], 9)}**; 80 -> "
        f"**{fmt(coverage_errors['80']['errorDeterioration'], 9)}** (limit "
        f"<= 0.02 each; negative means improvement relative to comparator)."
    )
    report_lines.append(
        f"- Median MAE: candidate `{fmt(candidate_metrics['medianMae'], 6)}`, "
        f"comparator `{fmt(comparator_metrics['medianMae'], 6)}`, "
        f"deterioration **{fmt(median_mae_deterioration, 6)}** (secondary "
        f"limit <= 0.10)."
    )
    report_lines.append(
        f"- Pinball: lower10 diff `{fmt(paired_differences['pinballLower10'], 6)}`, "
        f"median diff `{fmt(paired_differences['pinballMedian'], 6)}`, upper90 "
        f"diff `{fmt(paired_differences['pinballUpper90'], 6)}`; mean pinball "
        f"candidate `{fmt(candidate_pinball_mean, 6)}` vs comparator "
        f"`{fmt(comparator_pinball_mean, 6)}`, relative deterioration "
        f"**{fmt(pinball_relative_deterioration, 6)}** "
        f"(secondary limit <= 0.005)."
    )
    report_lines.append(
        f"- Widths: width50 diff `{fmt(paired_differences['width50'], 6)}`; "
        f"width80 diff `{fmt(paired_differences['width80'], 6)}`."
    )
    report_lines.append("")
    report_lines.append("## Frozen development-gate audit (candidate vs comparator)")
    report_lines.append("")
    report_lines.append(
        f"Policy `{criteria['policyVersion']}`, criteria SHA256 "
        f"`{criteria_sha256}`. Block: development; comparison: candidate minus "
        "released comparator. The primary gate is "
        f"**{'PASS' if primary_gate_pass else 'FAIL'}** and the secondary gate "
        f"is **{'PASS' if secondary_gate_pass else 'FAIL'}**; the combined "
        f"development launch gate is **{'PASS' if development_launch_gate_pass else 'FAIL'}**. "
        "This is a crude development-block audit only; the frozen activation "
        "rule also requires confirmation, untouched holdout and verified "
        "prospective weekly Lock-In evidence, none of which is satisfied."
    )
    report_lines.append("")
    report_lines.append("### Primary checks")
    report_lines.append("")
    report_lines.append(md_table(
        ["Check", "Result", "Observed", "Required"], primary_rows
    ))
    report_lines.append("")
    report_lines.append("### Secondary checks")
    report_lines.append("")
    report_lines.append(md_table(
        ["Check", "Result", "Observed", "Maximum"], secondary_rows
    ))
    report_lines.append("")
    report_lines.append("### Subgroup reporting and claim minima")
    report_lines.append("")
    report_lines.append(
        f"Claim minimums: {criteria['subgroupMinDistinctOutcomes']} distinct "
        f"outcomes and {criteria['subgroupMinWeeks']} weeks per subgroup. "
        "Subgroups below the minimum are descriptive only; the frozen primary "
        "gate requires subgroup reporting, not a subgroup CRPS pass threshold."
    )
    report_lines.append("")
    report_lines.append(md_table(
        ["Field", "Group", "Cases", "Outcomes", "Weeks", "Claim eligible",
         "CRPS diff (cand - comp)", "Relative CRPS improvement"],
        subgroup_rows,
    ))
    report_lines.append("")
    if subgroup_report.get("worstClaimEligibleSubgroup"):
        worst = subgroup_report["worstClaimEligibleSubgroup"]
        report_lines.append(
            f"Worst claim-eligible subgroup: `{worst['field']}={worst['group']}` "
            f"(CRPS difference `{fmt(worst['crpsDifference'], 9)}`; "
            f"{worst['distinctOutcomes']} outcomes, {worst['weeks']} weeks)."
        )
    if claim_ineligible:
        report_lines.append(
            "Claim-ineligible subgroup(s): "
            + "; ".join(
                f"`{item['field']}={item['group']}` "
                f"({item['distinctOutcomes']} outcomes, {item['weeks']} weeks)"
                for item in claim_ineligible
            )
            + "."
        )
    report_lines.append("")
    report_lines.append("### Blockers")
    report_lines.append("")
    for blocker in blockers:
        report_lines.append(f"- `{blocker}`")
    report_lines.append("")
    report_lines.append("## Validation performed")
    report_lines.append("")
    report_lines.append(
        f"- **Hash/manifest validation:** all pinned input hashes matched; all "
        "three `SHA256SUMS` files verified; manifest file maps and comparator "
        "`manifestChecksum`/derived hashes recomputed and matched."
    )
    report_lines.append(
        "- **Identity/shape alignment:** 1,268 exact canonical caseId matches; "
        "every task7 row mapped to one comparator row (and `rowTask7RowIndex` "
        "agreed); both score arrays are `(1268, 320)`, all finite; all 1,268 "
        "actuals finite and identical between comparator arrays and cases; "
        "case weights, seeds and ISO weeks matched."
    )
    report_lines.append(
        f"- **Score-draw/box coherence:** task7 `scoreDraws` exactly equal "
        f"rescored coherent box lines ({task7_rescore_exact}/{t7_score.size} "
        f"draws, max abs diff `{task7_rescore_max_abs_diff}`); comparator "
        f"`scoreDraws` exactly equal rescored complete lines "
        f"({comp_rescore_exact}/{comp_score_flat.size} draws, max abs diff "
        f"`{comp_rescore_max_abs_diff}`)."
    )
    report_lines.append(
        f"- **Strict ties:** actual ties at thresholds "
        f"`{json.dumps(tie_counts, sort_keys=True)}`; synthetic probe shows "
        f"strict P(beat)={probe_strict:.6f} vs non-strict "
        f"{probe_non_strict:.6f}, confirming the `FPTS > threshold` rule."
    )
    report_lines.append(
        f"- **Metric reproduction:** candidate recomputation matches stored "
        f"task7 candidate metrics (max abs diff `{candidate_metric_max_abs_diff}`); "
        f"comparator recomputation matches stored comparator summary metrics "
        f"(max abs diff `{comparator_metric_max_abs_diff}`)."
    )
    report_lines.append(
        f"- **Bootstrap determinism:** two independent runs with seed "
        f"20261220 produced identical results; observed CRPS difference "
        f"`{fmt(observed_bootstrap_crps, 9)}` equals the paired weighted "
        f"difference `{fmt(paired_differences['crps'], 9)}`."
    )
    report_lines.append(
        "- **Evidence labelling:** candidate is `real` but "
        "`inactive_experimental` with `defaultForecastChanged=false`; "
        "comparator is all `non_authoritative_uncalibrated_diagnostic` with "
        "`notReleaseGateEvidence=true`, `noActivationClaim=true` and no "
        "verified production reference. No output claims a release-gate pass "
        "or activation."
    )
    report_lines.append("")
    report_lines.append("## Stored task7 reference context (different baseline)")
    report_lines.append("")
    report_lines.append(
        "The existing task7 evaluation summary's gate was measured against the "
        "recent-empirical baseline, not the released comparator. It is "
        f"context only. In that stored gate: primary "
        f"`{stored_gate.get('primaryGatePass')}` (failed checks: "
        f"{stored_primary_failed_text}); secondary "
        f"`{stored_gate.get('secondaryGatePass')}` (failed checks: "
        f"{stored_secondary_failed_text}); activation "
        f"`{stored_gate.get('activationStatus')}`, activationAllowed="
        f"`{stored_gate.get('activationAllowed')}`. This comparator audit is "
        "the requested result and is not interchangeable with that reference."
    )
    report_lines.append("")
    report_lines.append("## Limitations and non-claims")
    report_lines.append("")
    for limitation in scorecard["limitations"]:
        report_lines.append(f"- {limitation}")
    report_lines.append("")
    report_lines.append("## Outputs and hashes")
    report_lines.append("")
    report_lines.append(
        f"- Scorecard: `{scorecard['outputs']['scorecard']}`"
    )
    report_lines.append(f"- Report: `{report_path.relative_to(ROOT)}`")
    report_lines.append(
        f"- Output checksum file: `{scorecard['outputs']['sha256sums']}`"
    )
    report_lines.append("")

    # Write scorecard first, then compute its hash and embed in the report.
    scorecard_write = write_json(output_dir / "scorecard.json", scorecard)
    report_lines.append(
        f"- `scorecard.json` SHA256: `{scorecard_write['sha256']}` "
        f"({scorecard_write['bytes']} bytes)"
    )
    report_lines.append("")
    report_text = "\n".join(report_lines) + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    report_sha = sha256_file(report_path)

    checksum_text = (
        f"{scorecard_write['sha256']}  scorecard.json\n"
    )
    (output_dir / "SHA256SUMS").write_text(checksum_text, encoding="utf-8")

    print(json.dumps({
        "schema": SCORECARD_SCHEMA,
        "caseCount": 1268,
        "intersectionCount": len(intersection),
        "weekBlockCount": 7,
        "candidateCrps": candidate_metrics["crps"],
        "comparatorCrps": comparator_metrics["crps"],
        "pairedCrpsDifference": paired_differences["crps"],
        "bootstrapWeekBlockCrps": week_bootstrap_crps,
        "primaryGatePass": primary_gate_pass,
        "secondaryGatePass": secondary_gate_pass,
        "developmentLaunchGatePass": development_launch_gate_pass,
        "failedPrimaryChecks": primary_failed,
        "failedSecondaryChecks": secondary_failed,
        "outputs": {
            "scorecard": str(output_dir / "scorecard.json"),
            "report": str(report_path),
            "reportSha256": report_sha,
            "sha256sums": str(output_dir / "SHA256SUMS"),
        },
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
