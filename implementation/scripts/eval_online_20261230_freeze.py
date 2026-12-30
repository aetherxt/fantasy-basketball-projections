#!/usr/bin/env python3
"""Write frozen Task 2 candidate settings and the freeze manifest."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import online_role_eval as oe  # noqa: E402

RUN_DIR = ROOT / "implementation/evaluation-run-20261230/online-role-updates"
DEFAULT_PLAN = RUN_DIR / "evaluation-plan.md"
DEFAULT_PARAMS = RUN_DIR / "tuning-params.json"
DEFAULT_DISPERSION = RUN_DIR / "tuning-dispersion.json"
DEFAULT_PRIORS = RUN_DIR / "prior-pools.json"
DEFAULT_TUNING = RUN_DIR / "tuning.json"
DEFAULT_FREEZE = RUN_DIR / "freeze.json"
DEFAULT_DB = ROOT / "data/eval/20261229/dec16-29/working/coverage.sqlite3"
DEFAULT_DATASET = ROOT / "data/eval/20261230/online-role-updates/dataset"
DEFAULT_BIOS = (
    ROOT / "data/eval/20261230/online-role-updates/player-bios/bios.jsonl.gz"
)
DEFAULT_CASES = ROOT / "data/eval/20261230/online-role-updates/cases"
DEFAULT_PREDICTIONS = (
    ROOT / "data/eval/20261230/online-role-updates/predictions/predictions.npz"
)


def file_info(path: Path) -> dict:
    if not path.exists():
        return {"path": str(path.relative_to(ROOT)), "exists": False}
    return {
        "path": str(path.relative_to(ROOT)), "exists": True,
        "bytes": int(path.stat().st_size), "sha256": oe.sha256_file(path),
    }


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS)
    parser.add_argument("--dispersion", type=Path, default=DEFAULT_DISPERSION)
    parser.add_argument("--priors", type=Path, default=DEFAULT_PRIORS)
    parser.add_argument("--tuning", type=Path, default=DEFAULT_TUNING)
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--bios", type=Path, default=DEFAULT_BIOS)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    args = parser.parse_args(argv)
    params = load_json(args.params)
    dispersion = load_json(args.dispersion)
    priors = load_json(args.priors)
    pooled = dict(params["pooled"])
    recent = dict(params["recent"])
    dispersion_selected = dict(dispersion["selected"])
    dispersion_payload = {
        "factor": float(dispersion_selected["factor"]),
        "selected": dispersion_selected,
        "selectionRule": dispersion.get("selectionRule"),
    }
    existing_tuning = load_json(args.tuning) if args.tuning.exists() else None
    if (isinstance(existing_tuning, dict)
            and existing_tuning.get("pooled") == pooled
            and existing_tuning.get("recent") == recent
            and float((existing_tuning.get("dispersion") or {}).get("factor", -1))
            == float(dispersion_selected["factor"])):
        tuning = existing_tuning
    else:
        tuning = {
            "schemaVersion": "online-role-tuning-1",
            "createdAtUtc": datetime.now(timezone.utc).isoformat(),
            "pooled": pooled,
            "recent": recent,
            "dispersion": dispersion_payload,
            "sources": {
                "params": file_info(args.params),
                "dispersion": file_info(args.dispersion),
                "priors": file_info(args.priors),
            },
            "labels": {
                "tunedOn": "development",
                "confirmationOutcomesOpened": False,
                "finalValidationOutcomesOpened": False,
            },
        }
    args.tuning.parent.mkdir(parents=True, exist_ok=True)
    if tuning is not existing_tuning:
        args.tuning.write_text(
            json.dumps(tuning, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8")
    freeze = {
        "schemaVersion": "online-role-freeze-1",
        "freezeId": "task2-online-role-20261230",
        "createdAtUtc": datetime.now(timezone.utc).isoformat(),
        "status": "frozen_before_confirmation_scoring",
        "confirmationOutcomesOpened": False,
        "finalValidationOutcomesOpened": False,
        "developmentOutcomesUsedForTuning": True,
        "labels": {
            "retrospective": True, "authoritative": False,
            "activationAllowed": False,
            "confirmationOutcomesOpened": False,
            "finalValidationOutcomesOpened": False,
        },
        "plan": file_info(args.plan),
        "blocks": [dict(block) for block in oe.BLOCKS],
        "arms": list(oe.ARMS),
        "candidateSettings": {"pooled": pooled, "recent": recent,
                              "dispersion": dispersion_payload},
        "sharedSimulationConfig": {
            "drawCount": oe.DRAW_COUNT,
            "armConfig": dict(oe.COMMON_ARM_CONFIG),
            "thresholds": list(oe.THRESHOLDS),
            "bootstrapReplicates": oe.BOOTSTRAP_REPLICATES,
            "bootstrapSeed": oe.BOOTSTRAP_SEED,
            "primaryLeague": oe.PRIMARY_LEAGUE,
            "scoringVersion": "37f110a6426b573b",
        },
        "tuning": file_info(args.tuning),
        "tuningParams": file_info(args.params),
        "tuningDispersion": file_info(args.dispersion),
        "priorPools": priors,
        "inputs": {
            "database": file_info(args.db),
            "dataset": {
                name: file_info(args.dataset / name)
                for name in ("manifest.json", "cases.jsonl.gz", "outcomes.jsonl.gz",
                             "features.npz")
            },
            "bios": file_info(args.bios),
            "preparedCases": {
                name: file_info(args.cases / name)
                for name in ("cases.jsonl.gz", "outcomes.jsonl.gz",
                             "episodes.jsonl.gz", "manifest.json")
            },
        },
        "scripts": {
            name: file_info(ROOT / "implementation/scripts" / name)
            for name in (
                "eval_online_20261230_fetch_bios.py",
                "eval_online_20261230_priors.py",
                "eval_online_20261230_prepare_cases.py",
                "eval_online_20261230_tune.py",
                "eval_online_20261230_tune_dispersion.py",
                "eval_online_20261230_predict.py",
                "eval_online_20261230_grade.py",
                "eval_online_20261230_freeze.py",
                "eval_online_20261230_verify.py",
                "eval_online_20261230_merge_predictions.py",
            )
        },
        "module": file_info(ROOT / "model/online_role_eval.py"),
        "cohortModule": file_info(ROOT / "model/online_cohorts.py"),
    }
    args.freeze.parent.mkdir(parents=True, exist_ok=True)
    args.freeze.write_text(
        json.dumps(freeze, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "freeze": file_info(args.freeze),
        "tuning": file_info(args.tuning),
        "selected": {"pooled": pooled, "recent": recent,
                     "dispersion": tuning["dispersion"]["factor"]},
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
