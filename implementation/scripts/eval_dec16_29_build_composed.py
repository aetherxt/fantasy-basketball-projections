#!/usr/bin/env python3
"""Build the final Dec 16-29 composed candidate from frozen component heads.

The components are the final head artifacts under
``data/eval/20261229/dec16-29/final-fit``. The composed model is deterministic:
it reuses the existing real-head composition path and training-outcome donor
pool, with no December 16-29 outcomes loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fantasy_projections import ml_components_real as mcr  # noqa: E402
from fantasy_projections import ml_counts as mc  # noqa: E402
from fantasy_projections import ml_features as mf  # noqa: E402
from fantasy_projections import ml_minutes as mm  # noqa: E402
from fantasy_projections import ml_replay as mr  # noqa: E402
from fantasy_projections import ml_shooting as ms  # noqa: E402
from fantasy_projections import replay_origin as replay  # noqa: E402

DATASET = ROOT / "data/eval/20261227/v2-diagnostic-full"
FINAL_ROOT = ROOT / "data/eval/20261229/dec16-29/final-fit"
TRAIN_CUTOFF = "2026-12-16T11:59:59.999999+00:00"
TRAIN_TARGET_END = "2026-12-15"
COMPOSED_VERSION = "part2-task7-real-heads-dec16-29-1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def component_files(artifact_dir: Path) -> dict:
    files = {}
    for name in (
        "manifest.json",
        "artifact_manifest.json",
        "payload.json",
        "arrays.npz",
        "models.pkl",
    ):
        path = artifact_dir / name
        if path.exists():
            files[name] = {
                "path": str(path.relative_to(ROOT)),
                "bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }
    return files


def build_candidate():
    dataset = mf.read_feature_dataset(DATASET)
    outcomes = {
        str(outcome_id): outcome
        for outcome_id, outcome in dataset["outcomes"].items()
        if str(outcome.get("targetDate", ""))[:10] <= TRAIN_TARGET_END
    }
    cases = [
        case
        for case in dataset["cases"]
        if str(case.get("targetDate", ""))[:10] <= TRAIN_TARGET_END
    ]
    minutes_path = FINAL_ROOT / "minutes"
    shooting_path = FINAL_ROOT / "shooting"
    counts_path = FINAL_ROOT / "counts"
    minutes_candidate = mm.load_minutes_artifact(minutes_path)
    shooting_heads = ms.load_shooting_artifact(shooting_path)
    counts_model, _counts_manifest = mc.CountHeadModel.load_artifact(counts_path)
    minutes = mcr.RealMinutesHead(
        minutes_candidate, artifact_path=minutes_path,
        source_version=getattr(minutes_candidate, "candidateVersion", None),
    )
    shooting = mcr.RealShootingHead(
        shooting_heads, artifact_path=shooting_path,
        source_version=getattr(shooting_heads, "candidateVersion", None),
    )
    counts = mcr.RealCountsHead(
        counts_model, artifact_path=counts_path,
        source_version=getattr(counts_model, "candidateVersion", None),
    )
    heads = {
        "minutes": minutes,
        "shooting": shooting,
        "counts": counts,
        "training_cutoff": TRAIN_CUTOFF,
        "source_versions": {
            "minutesHead": getattr(minutes_candidate, "candidateVersion", None),
            "shootingHead": getattr(shooting_heads, "candidateVersion", None),
            "countsHead": getattr(counts_model, "candidateVersion", None),
        },
    }
    donor_pool = mcr.donor_pool_from_training_outcomes(
        outcomes,
        scoring_weights=dict(mr.PRIMARY_WEIGHTS),
        cutoff=TRAIN_CUTOFF,
        require_authoritative=False,
        evidence_kind="retrospective_diagnostic_v2",
    )
    baseline = mcr.fit_real_baseline_exposure_provider(
        cases,
        outcomes,
        scoring_weights=dict(mr.PRIMARY_WEIGHTS),
        training_cutoff=TRAIN_CUTOFF,
    )
    candidate = mcr.build_real_components_candidate(
        heads,
        baseline_exposure_provider=baseline,
        donors=donor_pool,
        arm="independent_heads",
        ablation="combined",
        dependence_mode="donor_rank",
        fallback_mode="exclude",
        candidate_version=COMPOSED_VERSION,
        training_cutoff=TRAIN_CUTOFF,
        require_authoritative=False,
    )
    return {
        "candidate": candidate,
        "donorPool": donor_pool,
        "baseline": baseline,
        "outcomes": outcomes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary", type=Path,
        default=FINAL_ROOT / "composed-fit-summary.json",
    )
    args = parser.parse_args(argv)
    built = build_candidate()
    candidate = built["candidate"]
    donor_pool = built["donorPool"]
    baseline = built["baseline"]
    donor_identity = getattr(donor_pool, "identity", None)
    compact_donor_identity = (
        {key: value for key, value in donor_identity.items() if key != "ledger"}
        if isinstance(donor_identity, dict) else None
    )
    fit_manifest = getattr(candidate, "fit_manifest", None)
    summary = {
        "arm": "composed",
        "candidateId": candidate.candidateId,
        "candidateVersion": candidate.candidateVersion,
        "trainingCutoff": TRAIN_CUTOFF,
        "trainingTargetDateEnd": TRAIN_TARGET_END,
        "composerVersion": getattr(candidate, "composer_version", None)
        or getattr(candidate, "composerVersion", None),
        "armConfig": {
            "arm": candidate.arm,
            "ablation": candidate.ablation,
            "dependenceMode": candidate.dependence_mode,
            "fallbackMode": candidate.fallback_mode,
        },
        "componentArtifacts": {
            "minutes": component_files(FINAL_ROOT / "minutes"),
            "shooting": component_files(FINAL_ROOT / "shooting"),
            "counts": component_files(FINAL_ROOT / "counts"),
        },
        "donorPool": {
            "count": len(donor_pool),
            "identity": compact_donor_identity,
            "identitySha256": (
                mr.canonical_sha256(donor_identity)
                if isinstance(donor_identity, dict) else None
            ),
        },
        "baselineExposureProvider": {
            "sourceVersion": getattr(baseline, "source_version", None),
            "donorRowCount": getattr(baseline, "donor_row_count", None),
            "trainingCutoff": getattr(baseline, "training_cutoff", None),
        },
        "fitManifestSha256": (
            mr.canonical_sha256(fit_manifest)
            if isinstance(fit_manifest, dict) else None
        ),
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(args.summary, summary)
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
