#!/usr/bin/env python3
"""Track-only synthetic recheck of former 27 exposure failure modes via A05 fixture.

Loads the durable synthetic A09d matched bundle and the published A16a/A05
canonical fixture; runs the shooting-only and non-shooting-only ablations on
27 synthetic fixture cases with A05-valid stress exposures.  This is synthetic
contract evidence only, not the real historical 27 cases and not real OOF.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from fantasy_projections import ml_components as mc
from fantasy_projections import ml_components_a09d as a09d
from fantasy_projections import ml_features as mf
from fantasy_projections import ml_minutes as mm
from fantasy_projections import ml_replay as mr
from fantasy_projections import scoring_line as sl

TRACK = Path(__file__).resolve().parent.parent
BUNDLE = TRACK / "implementation" / "fixtures" / "a09d_synthetic_bundle"
OUT = TRACK / "implementation" / "artifacts" / "a09d_former27_exposure_recheck.json"
FIXTURE = TRACK / "fantasy_projections" / "fixtures" / "a16a" / "canonical_scoring_line_fixture.json"
FIXED_TS = "2026-12-22T13:27:41+00:00"


def _profile(reg, ot, shape=(0.25, 0.25, 0.25, 0.25)):
    quarters = mm.rescale_regulation_quarters_batch(
        np.asarray([reg], dtype=float), list(shape))
    return {
        "regulation": float(reg), "overtime": float(ot),
        "game": float(reg + ot),
        "periods": [float(quarters[0, 0]), float(quarters[0, 1]),
                    float(quarters[0, 2]), float(quarters[0, 3]), float(ot)],
    }


def main():
    dataset = mf.read_feature_dataset(BUNDLE / "dataset")
    corrected = json.loads((BUNDLE / "corrected_manifest.json").read_text())
    manifest = a09d.build_common_case_manifest(
        dataset["cases"], corrected_manifest=corrected,
        evidence_kind=a09d.SYNTHETIC_EVIDENCE_KIND, synthetic_only=True,
        generated_at_utc=FIXED_TS, seed=20261220)
    fold_bundle = a09d.load_a09d_fold_heads(
        BUNDLE / "minutes", BUNDLE / "shooting", BUNDLE / "counts",
        allow_synthetic_fixture=True)
    block_defs = {item["blockId"]: item for item in manifest["blockDefinitions"]}
    cases_by_id = {str(case["caseId"]): case for case in dataset["cases"]}
    outcomes = dataset["outcomes"]
    a16a_fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    fixture_sha = a09d._sha256_file(FIXTURE)
    valid_profiles_checked = 0
    for item in a16a_fixture["exposureCases"]["valid"]:
        profiles = [[p["q1Minutes"], p["q2Minutes"], p["q3Minutes"],
                     p["q4Minutes"], p["overtimeMinutes"]]
                    for p in item["periodProfiles"]]
        sl.validate_exposure_arrays(
            np.asarray(item["gameMinutes"], dtype=float),
            np.asarray(item["regulationMinutes"], dtype=float),
            np.asarray(item["overtimeMinutes"], dtype=float),
            period_profiles=np.asarray(profiles, dtype=float))
        valid_profiles_checked += 1
    templates = [
        [_profile(32.5, 0.0), _profile(40.0, 0.0, (0.6, 0.0, 0.4, 0.0)),
         _profile(48.0, 0.0), _profile(45.0, 10.0, (0.2, 0.3, 0.2, 0.3)),
         _profile(48.0, 10.0), _profile(0.5, 0.0),
         _profile(0.001, 0.0), _profile(28.0, 5.0)],
        [_profile(24.0, 0.0, (0.6, 0.0, 0.4, 0.0)), _profile(48.0, 0.0),
         _profile(43.0, 10.0), _profile(38.0, 5.0), _profile(12.0, 0.0),
         _profile(0.001, 0.0), _profile(20.0, 0.0, (0.0, 0.5, 0.5, 0.0)),
         _profile(36.0, 0.0)],
        [_profile(48.0, 0.0), _profile(40.0, 0.0), _profile(44.0, 8.0),
         _profile(30.0, 0.0), _profile(18.0, 0.0), _profile(44.0, 5.0),
         _profile(35.0, 0.0, (0.1, 0.2, 0.3, 0.4)), _profile(27.0, 0.0)],
    ]
    fold1 = fold_bundle["blocks"]["fold_1"]
    fold2 = fold_bundle["blocks"]["fold_2"]
    fold1_cases = [rec for rec in manifest["cases"]
                   if rec["primaryBlock"] == "fold_1"]
    fold2_cases = [rec for rec in manifest["cases"]
                   if rec["primaryBlock"] == "fold_2"][:3]
    selected = (fold1_cases + fold2_cases)[:27]
    scoring = a09d._normalize_scoring_configs()
    exposures_by_case = {}
    for index, case_rec in enumerate(selected):
        template = templates[index % len(templates)]
        n = 8
        template_n = [template[i % len(template)] for i in range(n)]
        exposure = {
            "contractVersion": mr.EXPOSURE_CONTRACT_VERSION,
            "fixtureVersion": "a05-former27-recheck-synthetic-1",
            "caseId": case_rec["caseId"], "outcomeId": case_rec["outcomeId"],
            "playerId": case_rec["playerId"], "gameId": case_rec["gameId"],
            "origin": case_rec["origin"], "seed": int(case_rec["seed"]),
            "drawCount": n,
            "gameMinutes": [item["game"] for item in template_n],
            "regulationMinutes": [item["regulation"] for item in template_n],
            "overtimeMinutes": [item["overtime"] for item in template_n],
            "periodProfiles": [item["periods"] for item in template_n],
            "scenarioIds": [f"{case_rec['caseId']}::draw::{i:04d}" for i in range(n)],
            "fallbackFlags": [False] * n,
            "sourceFlags": ["a05_fixture_recheck_valid_profile"] * n,
            "rng": {"algorithm": "numpy.random.Generator(PCG64)",
                    "deterministic": True, "seed": int(case_rec["seed"]),
                    "stream": "a05-former27-recheck-synthetic-1"},
            "provenance": {"source": "a05_fixture_recheck_synthetic_only",
                           "fixtureVersion": "a05-former27-recheck-synthetic-1",
                           "fallbackUsed": False,
                           "rngSequence": ["a05_fixture_recheck"]},
        }
        mm.validate_minutes_exposure(
            exposure, expected_draw_count=n,
            expected_identity={
                "caseId": case_rec["caseId"], "outcomeId": case_rec["outcomeId"],
                "playerId": case_rec["playerId"], "gameId": case_rec["gameId"],
                "origin": case_rec["origin"]})
        exposures_by_case[case_rec["caseId"]] = exposure

    class _Provider:
        def __init__(self, exposures):
            self.exposures = exposures
        def predict_exposure(self, case, draw_count=8, seed=None, **kwargs):
            return copy.deepcopy(self.exposures[case["caseId"]])

    metrics = {"cases": 27, "arms": ["independent_heads__shooting_only",
                                     "independent_heads__non_shooting_only"],
               "predictionsChecked": 0, "invalidOutput": 0,
               "unableToRescale": 0, "excluded": 0, "statuses": {},
               "exposureBoundsValid": 0}
    for block_id, block_entry in (("fold_1", fold1), ("fold_2", fold2)):
        block_def = block_defs[block_id]
        pool, donor_id = a09d.build_fold_donor_pool(
            outcomes, block_entry=block_entry, block_definition=block_def)
        exposures = {cid: exp for cid, exp in exposures_by_case.items()
                     if next(rec for rec in selected if rec["caseId"] == cid)[
                         "primaryBlock"] == block_id}
        provider = _Provider(exposures)
        candidates, _ = a09d.build_a09d_fold_candidates(
            block_entry, donor_pool=pool, donor_identity=donor_id,
            baseline_exposure_provider=provider,
            baseline_exposure_identity={"available": True,
                                        "source": "a05_fixture_recheck"},
            arm_ids=metrics["arms"], min_oof_rows=30)
        for case_rec in selected:
            if case_rec["primaryBlock"] != block_id:
                continue
            case_full = copy.deepcopy(cases_by_id[case_rec["caseId"]])
            for arm_id in metrics["arms"]:
                record = a09d._predict_case_arm(
                    arm_id, a09d.ARM_BY_ID[arm_id], case_rec, case_full,
                    block_entry=block_entry, block_definition=block_def,
                    candidate=candidates[arm_id], draw_count=8,
                    seed=int(case_rec["seed"]), scoring_configs=scoring,
                    thresholds=a09d.DEFAULT_THRESHOLDS,
                    fit_manifest_sha_by_head=block_entry.get("fitManifestSha256s"),
                    donor_identity=donor_id,
                    baseline_identity={"source": "a05_fixture_recheck"})
                metrics["predictionsChecked"] += 1
                metrics["statuses"][record["status"]] = metrics["statuses"].get(
                    record["status"], 0) + 1
                if record["status"] == "excluded":
                    metrics["excluded"] += 1
                reason = str(record.get("reason") or "")
                if "invalid_output" in reason:
                    metrics["invalidOutput"] += 1
                if "unable to rescale" in reason:
                    metrics["unableToRescale"] += 1
                raw = record.get("_raw")
                if raw is not None:
                    resolved = sl.resolve_box_arrays(
                        {field: raw["box"][field] for field in mc.BOX_FIELDS},
                        context="a09d former27 recheck box")
                    minutes = sl.validate_minutes_array(
                        raw["minutes"], label="former27 minutes", length=8,
                        allow_zero=True)
                    assert np.array_equal(
                        resolved["fields"]["pts"],
                        2 * resolved["fields"]["fgm"]
                        + resolved["fields"]["fg3m"]
                        + resolved["fields"]["ftm"])
                    assert np.all(minutes > 0)
                    metrics["exposureBoundsValid"] += 1
    result = {
        "recheckVersion": "goal-corrective-a09d-former27-a05-fixture-1",
        "evidenceKind": a09d.SYNTHETIC_EVIDENCE_KIND,
        "syntheticOnly": True,
        "notRealEvidence": True,
        "diagnosticOnly": True,
        "realHistorical27CasesPresent": False,
        "note": ("Synthetic recheck of the former 27 exposure failure mode "
                 "(quarter rescale/whole-game bounds) using A05/A16a fixture-valid "
                 "exposures and synthetic fold artifacts; not real OOF evidence."),
        "a05A16aFixture": {
            "path": str(FIXTURE.relative_to(TRACK)),
            "sha256": fixture_sha,
            "validExposurePayloadsChecked": valid_profiles_checked,
        },
        "result": metrics,
        "allValid": bool(metrics["predictionsChecked"] == 54
                         and metrics["excluded"] == 0
                         and metrics["invalidOutput"] == 0
                         and metrics["unableToRescale"] == 0
                         and metrics["exposureBoundsValid"] == 54),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    assert result["allValid"]


if __name__ == "__main__":
    main()
