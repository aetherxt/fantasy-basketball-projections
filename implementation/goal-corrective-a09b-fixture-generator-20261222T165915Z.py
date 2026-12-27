#!/usr/bin/env python3
"""Deterministic synthetic fixture generator for corrective assignment A09b.

Creates ONLY synthetic contract fixtures (clearly labeled syntheticOnly /
notRealEvidence) under fantasy_projections/fixtures/a09b/ and optionally the
synthetic fold artifacts/prediction package under
implementation/artifacts/a09b/synthetic_fold_oof/.

Never run against real evidence, never touch the baseline DB, and never claim
these fixture rows are real point-in-time NBA outcomes.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from fantasy_projections import ml_features as mf
from fantasy_projections import ml_replay as mr
from fantasy_projections import ml_shooting as ms
from fantasy_projections import replay_origin as replay

STAMP = "2026-12-22T16:59:15+00:00"
FIXTURE_DIR = ROOT / "fantasy_projections" / "fixtures" / "a09b"
ARTIFACT_DIR = ROOT / "implementation" / "artifacts" / "a09b" / "synthetic_fold_oof"

FEATURE_SETS = {
    "train0": {
        "ew_minutes": 24.0, "ew_fga2_total": 4.4, "ew_fga3_total": 2.8,
        "ew_fta_total": 2.4, "ew_fga2_rate36": 6.6, "ew_fga3_rate36": 4.2,
        "ew_fta_rate36": 3.6, "ew_fg2_pct": 0.46, "ew_fg3_pct": 0.33,
        "ew_ft_pct": 0.73, "hist_minutes_total_l8": 72.0,
        "hist_attempts_fga2_l8": 13.2, "hist_attempts_fga3_l8": 8.4,
        "hist_attempts_fta_l8": 7.2, "hist_fg2_pct_l8": 0.45,
        "hist_fg3_pct_l8": 0.32, "hist_ft_pct_l8": 0.72,
        "quarter_games_available": 8.0, "quarter_q4_fga_per_min": 0.18,
    },
    "train1": {
        "ew_minutes": 30.0, "ew_fga2_total": 5.8, "ew_fga3_total": 3.6,
        "ew_fta_total": 3.0, "ew_fga2_rate36": 7.0, "ew_fga3_rate36": 4.4,
        "ew_fta_rate36": 3.8, "ew_fg2_pct": 0.50, "ew_fg3_pct": 0.36,
        "ew_ft_pct": 0.76, "hist_minutes_total_l8": 90.0,
        "hist_attempts_fga2_l8": 17.4, "hist_attempts_fga3_l8": 10.8,
        "hist_attempts_fta_l8": 9.0, "hist_fg2_pct_l8": 0.49,
        "hist_fg3_pct_l8": 0.35, "hist_ft_pct_l8": 0.75,
        "quarter_games_available": 9.0, "quarter_q4_fga_per_min": 0.20,
    },
    "train2": {
        "ew_minutes": 34.0, "ew_fga2_total": 6.4, "ew_fga3_total": 4.1,
        "ew_fta_total": 3.4, "ew_fga2_rate36": 6.8, "ew_fga3_rate36": 4.6,
        "ew_fta_rate36": 3.7, "ew_fg2_pct": 0.48, "ew_fg3_pct": 0.35,
        "ew_ft_pct": 0.74, "hist_minutes_total_l8": 102.0,
        "hist_attempts_fga2_l8": 19.8, "hist_attempts_fga3_l8": 12.6,
        "hist_attempts_fta_l8": 10.2, "hist_fg2_pct_l8": 0.47,
        "hist_fg3_pct_l8": 0.34, "hist_ft_pct_l8": 0.73,
        "quarter_games_available": 9.0, "quarter_q4_fga_per_min": 0.19,
    },
    "train3": {
        "ew_minutes": 28.0, "ew_fga2_total": 5.0, "ew_fga3_total": 3.4,
        "ew_fta_total": 2.8, "ew_fga2_rate36": 7.2, "ew_fga3_rate36": 4.3,
        "ew_fta_rate36": 3.9, "ew_fg2_pct": 0.47, "ew_fg3_pct": 0.34,
        "ew_ft_pct": 0.75, "hist_minutes_total_l8": 84.0,
        "hist_attempts_fga2_l8": 15.0, "hist_attempts_fga3_l8": 10.2,
        "hist_attempts_fta_l8": 8.4, "hist_fg2_pct_l8": 0.46,
        "hist_fg3_pct_l8": 0.33, "hist_ft_pct_l8": 0.74,
        "quarter_games_available": 8.0, "quarter_q4_fga_per_min": 0.17,
    },
    "over": {
        "ew_minutes": 30.0, "ew_fga2_total": 6.0, "ew_fga3_total": 4.0,
        "ew_fta_total": 4.0, "ew_fga2_rate36": 7.2, "ew_fga3_rate36": 4.8,
        "ew_fta_rate36": 4.8, "ew_fg2_pct": 0.50, "ew_fg3_pct": 0.35,
        "ew_ft_pct": 0.75, "hist_minutes_total_l8": 90.0,
        "hist_attempts_fga2_l8": 18.0, "hist_attempts_fga3_l8": 12.0,
        "hist_attempts_fta_l8": 12.0, "hist_fg2_pct_l8": 0.50,
        "hist_fg3_pct_l8": 0.35, "hist_ft_pct_l8": 0.75,
        "quarter_games_available": 9.0, "quarter_q4_fga_per_min": 0.20,
    },
}

FOLD_VALIDATION_DATES = {
    1: "2026-01-16",
    2: "2026-02-10",
    3: "2026-03-10",
    4: "2026-04-10",
    5: "2026-10-15",
    6: "2026-11-12",
}


def _box(index, kind="train", *, tf=0, ff=0):
    if kind == "zero":
        return {"pts": 0, "fgm": 0, "fga": 0, "fg3m": 0, "fg3a": 0,
                "ftm": 0, "fta": 0, "oreb": 0, "dreb": 0, "ast": 0,
                "stl": 0, "blk": 0, "tov": 0, "pf": 0, "tf": tf, "ff": ff}
    if kind == "over_hi":
        fg2a, fg3a, fta = 12, 8, 10
        fg2m, fg3m, ftm = 8, 5, 8
    elif kind == "over_zero":
        fg2a, fg3a, fta = 1, 1, 1
        fg2m, fg3m, ftm = 0, 0, 0
    else:
        fg2a = 6 + index % 3
        fg3a = 3 + index % 2
        fta = 3 + index % 2
        fg2m = min(fg2a, 2 + index % 4)
        fg3m = min(fg3a, index % 3)
        ftm = min(fta, 1 + index % 2)
    return {
        "pts": 2 * fg2m + 3 * fg3m + ftm,
        "fgm": fg2m + fg3m, "fga": fg2a + fg3a,
        "fg3m": fg3m, "fg3a": fg3a, "ftm": ftm, "fta": fta,
        "oreb": 1, "dreb": 3, "ast": 2, "stl": 1, "blk": 0,
        "tov": 1, "pf": 1, "tf": tf, "ff": ff,
    }


def _row(player, day, game, box, *, status="played", minutes=30.0,
         known_from, discipline_verified=True):
    return {
        "player": player, "game": game, "date": day,
        "team": "T1", "opponent": "T2", "status": status,
        "min": float(minutes),
        "fgm": box["fgm"], "fga": box["fga"], "fg3m": box["fg3m"],
        "fg3a": box["fg3a"], "ftm": box["ftm"], "fta": box["fta"],
        "pts": box["pts"], "oreb": box["oreb"], "dreb": box["dreb"],
        "ast": box["ast"], "stl": box["stl"], "blk": box["blk"],
        "tov": box["tov"], "pf": box["pf"], "tf": box["tf"], "ff": box["ff"],
        "starter": True, "disciplineVerified": bool(discipline_verified),
        "current": True, "known_from": known_from,
    }


def _lead_options(fold):
    return (3,) if fold == 1 else (1, 3, 7)


def generate_fixture():
    rows = []
    outcome_specs = {}
    case_specs = []

    # 48 pre-fold-1 training outcomes (Dec 2025), one lead origin each.
    for index in range(48):
        day = (date(2025, 12, 1) + timedelta(days=index % 18)).isoformat()
        game = f"002250{index:04d}"
        player = f"tp{index:03d}"
        known = (date.fromisoformat(day) + timedelta(days=1)).isoformat() + \
            "T06:00:00+00:00"
        kind = "zero" if index % 6 == 0 else "train"
        box = _box(index, kind)
        row = _row(player, day, game, box, known_from=known)
        rows.append(row)
        oid = mf.outcome_id(day, game, player)
        outcome_specs[oid] = {"kind": "training", "fold": 1}
        origin_dt = date.fromisoformat(day) - timedelta(days=3)
        origin = origin_dt.isoformat() + "T12:00:00+00:00"
        case_specs.append({
            "caseId": replay.case_id(origin, day, player, game),
            "outcomeId": oid, "origin": origin, "targetDate": day,
            "gameId": game, "playerId": player, "leadDays": 3,
            "roleBucket": "starter" if index % 2 == 0 else "bench",
            "historyBucket": "established_20_plus",
            "featureSet": f"train{index % 4}",
            "split": "training", "seed": 1000 + index,
            "caseWeight": 1.0, "records": "training_pool",
        })

    # Excluded diagnostic/provisional rows before fold 1 cutoff (no cases).
    extra_rows = [
        _row("excl_prov", "2025-12-10", "0022599901",
             _box(0, "train", tf=1, ff=0), minutes=27.0,
             known_from="2025-12-11T06:00:00+00:00",
             discipline_verified=False),
        _row("excl_dnp", "2025-12-11", "0022599902", _box(0, "zero"),
             status="dnp", minutes=0.0,
             known_from="2025-12-12T06:00:00+00:00"),
        _row("excl_nonreg", "2025-12-12", "0042599903", _box(1, "train"),
             minutes=25.0, known_from="2025-12-13T06:00:00+00:00"),
    ]
    rows.extend(extra_rows)
    for row in extra_rows:
        oid = mf.outcome_id(row["date"], row["game"], row["player"])
        outcome_specs[oid] = {"kind": "excluded", "fold": 1}

    # Validation outcomes per fold.
    validation_case_specs = {}
    for fold in range(1, 7):
        day = FOLD_VALIDATION_DATES[fold]
        known = (date.fromisoformat(day) + timedelta(days=1)).isoformat() + \
            "T06:00:00+00:00"
        count = 105 if fold == 1 else 6
        validation_case_specs[fold] = []
        for index in range(count):
            if fold == 1:
                game = f"00226010{index // 35:02d}"
                player = f"v1_{index:03d}"
                kind = "over_hi" if index % 2 == 0 else "over_zero"
                feature_set = "over"
            else:
                game = f"002260{fold}0{index:02d}"
                player = f"v{fold}_{index:02d}"
                kind = "train"
                feature_set = f"train{(fold + index) % 4}"
            box = _box(index + fold * 100, kind)
            row = _row(player, day, game, box, known_from=known)
            rows.append(row)
            oid = mf.outcome_id(day, game, player)
            outcome_specs[oid] = {"kind": "validation", "fold": fold}
            for lead in _lead_options(fold):
                origin_dt = date.fromisoformat(day) - timedelta(days=lead)
                origin = origin_dt.isoformat() + "T12:00:00+00:00"
                spec = {
                    "caseId": replay.case_id(origin, day, player, game),
                    "outcomeId": oid, "origin": origin, "targetDate": day,
                    "gameId": game, "playerId": player, "leadDays": lead,
                    "roleBucket": "starter" if index % 2 == 0 else "bench",
                    "historyBucket": "established_20_plus",
                    "featureSet": feature_set, "fold": fold,
                    "split": ("fold_validation" if fold <= 4
                              else "development"),
                    "seed": 4000 + fold * 1000 + index * 10 + lead,
                    "caseWeight": 1.0,
                    "records": "fold_validation_target",
                }
                case_specs.append(spec)
                validation_case_specs[fold].append(spec)

    fixture = {
        "fixtureVersion": "a09b-synthetic-fold-oof-fixture-1",
        "syntheticOnly": True,
        "notRealEvidence": True,
        "syntheticRecordsOnly": True,
        "evidenceKind": ms.SYNTHETIC_FIXTURE_EVIDENCE_KIND,
        "notice": (
            "SYNTHETIC CONTRACT FIXTURE ONLY — not real NBA/Sleeper evidence, "
            "not point-in-time real data, never count toward real OOF, "
            "release gates or model activation."),
        "scoring": {
            "label": "primary",
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "weights": dict(mr.PRIMARY_WEIGHTS),
        },
        "featureContract": {
            "featureVersion": mf.FEATURE_VERSION,
            "featureContractVersion": mf.FEATURE_CONTRACT_VERSION,
            "featureColumnsCount": len(mf.FEATURE_COLUMNS),
            "featureColumnsSha256": mf.feature_columns_sha256(),
        },
        "folds": [dict(item) for item in mf.ROLLING_FOLDS],
        "featureSets": FEATURE_SETS,
        "revisionRows": rows,
        "outcomeKinds": outcome_specs,
        "caseSpecs": case_specs,
        "expectations": {
            "trainingOutcomeCountBeforeFold1": 48,
            "fold1ValidationOutcomeCount": 105,
            "foldValidationOutcomes": {str(f): (105 if f == 1 else 6)
                                       for f in range(1, 7)},
            "fold1DispersionDefaults": True,
            "fold2CalibrationSourceFolds": [1],
            "fold2CalibrationValidationObservations": 105,
            "validationLeadOffsets": {str(f): list(_lead_options(f))
                                      for f in range(1, 7)},
            "selectedExposureCaseIds": {},
        },
    }

    # A09a-style shared exposure fixture package for selected validation cases.
    exposure_pattern_reg = [24.25, 36.5, 48.0, 48.0, 18.75, 30.5, 40.0, 42.75]
    exposure_pattern_ot = [0.0, 0.0, 0.0, 4.5, 0.0, 0.0, 2.5, 0.0]
    reg = exposure_pattern_reg * 2
    ot = exposure_pattern_ot * 2
    game = [round(a + b, 6) for a, b in zip(reg, ot)]
    draw_count = len(game)
    exposures = []
    by_case = {}
    scenarios = []
    for fold in range(1, 7):
        specs = validation_case_specs[fold]
        selected = []
        seen_outcomes = set()
        for spec in specs:
            if spec["leadDays"] != min(_lead_options(fold)):
                continue
            if spec["outcomeId"] in seen_outcomes:
                continue
            seen_outcomes.add(spec["outcomeId"])
            selected.append(spec)
            if len(selected) >= 2:
                break
        fixture["expectations"]["selectedExposureCaseIds"][str(fold)] = [
            item["caseId"] for item in selected]
        for index, spec in enumerate(selected):
            fallback_flags = [False] * draw_count
            source_flags = ["a09a_synthetic_shared_exposure"] * draw_count
            if index == 1:
                fallback_flags[-1] = True
                source_flags[-1] = "a09a_synthetic_exposure_fallback_draw"
            seed = 9000 + fold * 100 + index
            profiles = [
                [round(reg[i] / 4.0, 8), round(reg[i] / 4.0, 8),
                 round(reg[i] / 4.0, 8), round(reg[i] / 4.0, 8), ot[i]]
                for i in range(draw_count)]
            exposure = {
                "contractVersion": mr.EXPOSURE_CONTRACT_VERSION,
                "fixtureVersion": "a09a-synthetic-shared-exposure-1",
                "caseId": spec["caseId"],
                "outcomeId": spec["outcomeId"],
                "playerId": spec["playerId"],
                "gameId": spec["gameId"],
                "origin": spec["origin"],
                "seed": int(seed),
                "drawCount": int(draw_count),
                "gameMinutes": [float(value) for value in game],
                "regulationMinutes": [float(value) for value in reg],
                "overtimeMinutes": [float(value) for value in ot],
                "scenarioIds": [
                    f"{spec['caseId']}::draw::{i:04d}"
                    for i in range(draw_count)],
                "fallbackFlags": fallback_flags,
                "sourceFlags": source_flags,
                "periodProfiles": profiles,
                "rng": {
                    "algorithm": "synthetic_a09a_fixture",
                    "seed": int(seed),
                    "stream": "a09a-synthetic-shared-exposure-1",
                    "deterministic": True,
                },
                "provenance": {
                    "source": "a09a_synthetic_exposure_fixture",
                    "syntheticOnly": True,
                    "notRealEvidence": True,
                    "note": (
                        "Synthetic A09a-compatible shared exposure fixture used "
                        "to test the A09b shooting inference seam; minutes are "
                        "explicitly supplied arrays, never sampled by A09b."),
                },
            }
            exposures.append(exposure)
            by_case[spec["caseId"]] = exposure
            scenarios.append({
                "label": f"fold_{fold}_case_{index + 1}",
                "fold": fold,
                "caseId": spec["caseId"],
                "outcomeId": spec["outcomeId"],
                "exposure": exposure,
            })
    exposure_package = {
        "fixtureVersion": "a09a-synthetic-exposure-package-1",
        "contractVersion": mr.EXPOSURE_CONTRACT_VERSION,
        "exposureFixtureVersion": "a09a-synthetic-shared-exposure-1",
        "syntheticOnly": True,
        "notRealEvidence": True,
        "syntheticRecordsOnly": True,
        "evidenceKind": ms.SYNTHETIC_FIXTURE_EVIDENCE_KIND,
        "notice": (
            "SYNTHETIC A09a-compatible shared exposure package ONLY — not real "
            "minutes, not fitted minutes-head output and never real evidence."),
        "drawCount": draw_count,
        "exposureCount": len(exposures),
        "exposures": exposures,
        "byCaseId": by_case,
        "scenarios": scenarios,
        "minuteDrawsField": (
            "gameMinutes/regulationMinutes/overtimeMinutes align 1:1 with "
            "scenarioIds and shooting minutesDraws; A09b never resamples them."),
    }
    return fixture, exposure_package


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_fixture_files():
    fixture, exposure_package = generate_fixture()
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    fixture_path = FIXTURE_DIR / "synthetic_fold_oof_fixture.json"
    exposure_path = FIXTURE_DIR / "a09a_synthetic_exposure_package.json"
    _write(fixture_path, fixture)
    _write(exposure_path, exposure_package)
    readme = (
        "# A09b synthetic shooting fold OOF fixture\n\n"
        "**SYNTHETIC CONTRACT FIXTURES ONLY — NOT REAL EVIDENCE.**\n\n"
        "These files exercise the A09b fold-specific shooting head runner, "
        "strictly earlier fold membership/cutoffs, earlier out-of-fold "
        "Gamma/Beta dispersion calibration, deterministic draws, canonical "
        "scoring and the A09a shared-exposure inference seam. Every player, "
        "game, date, box line, outcome, minutes array and exposure is "
        "synthetic (`syntheticOnly: true`, `notRealEvidence: true`). They "
        "must never be imported into a production/real evidence database, "
        "counted toward coverage/OOF/release gates, or labeled real OOF.\n\n"
        "- `synthetic_fold_oof_fixture.json` — 48 pre-fold-1 training "
        "outcomes, 105 fold-1 validation outcomes (overdispersed to exercise "
        "earlier-OOF Gamma/Beta dispersion selection), 6 validation outcomes "
        "for each of folds 2-6 with repeated lead origins, excluded "
        "DNP/provisional/non-regular-season rows, sparse feature templates "
        "and case specifications. Fold membership and rolling fold windows "
        "follow the frozen `mf.ROLLING_FOLDS` contract.\n"
        "- `a09a_synthetic_exposure_package.json` — A09a-compatible "
        "`shared-exposure-1` exposure fixtures for two validation cases per "
        "fold (fractional minutes, regulated overtime <= 48 + OT, period "
        "profiles, one explicit exposure-fallback draw, unique scenario IDs). "
        "A09b only consumes these arrays; it never samples minutes.\n"
        "- `SHA256SUMS` — raw-file SHA-256 checksums.\n\n"
        "Verify with `cd fantasy_projections/fixtures/a09b && sha256sum -c "
        "SHA256SUMS`.\n")
    (FIXTURE_DIR / "README.md").write_text(readme, encoding="utf-8")
    lines = []
    for path in sorted(FIXTURE_DIR.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS":
            lines.append(f"{_sha256(path)}  {path.name}\n")
    (FIXTURE_DIR / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")
    return fixture_path, exposure_path


def build_synthetic_artifacts():
    """Optionally build synthetic fold artifacts + prediction package."""
    fixture_path, exposure_path = write_fixture_files()
    from fantasy_projections import test_ml_shooting_oof as tests
    dataset = tests.build_dataset_from_fixture(fixture_path)
    exposure_package = json.loads(exposure_path.read_text(encoding="utf-8"))
    if ARTIFACT_DIR.exists():
        shutil.rmtree(ARTIFACT_DIR)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    result = ms.fit_shooting_folds(
        dataset, folds=[1, 2, 3, 4, 5, 6],
        store=dataset["store"],
        scoring_weights=mr.PRIMARY_WEIGHTS,
        evidence_kind=ms.SYNTHETIC_FIXTURE_EVIDENCE_KIND,
        synthetic_only=True, not_real_evidence=True,
        execution_timestamp=STAMP)
    manifest = ms.export_shooting_oof_artifacts(result, ARTIFACT_DIR)
    predict_package = ms.export_fold_predictions_package(
        result, dataset, exposure_package=exposure_package,
        folds=[1, 2, 3, 4, 5, 6],
        scoring_weights=mr.PRIMARY_WEIGHTS,
        generated_at_utc=STAMP,
        include_draws_path=ARTIFACT_DIR / "predictions_draws.jsonl.gz")
    _write(ARTIFACT_DIR / "predictions_compact.json", predict_package)
    _write(ARTIFACT_DIR / "exposure_package.json", exposure_package)
    _write(ARTIFACT_DIR / "oof_manifest.json", manifest)
    readme = (
        "# A09b synthetic shooting fold OOF artifacts (NOT REAL EVIDENCE)\n\n"
        "Generated deterministically by "
        "`implementation/goal-corrective-a09b-fixture-generator-20261222T165915Z.py` "
        "from `fantasy_projections/fixtures/a09b/` synthetic fixtures with "
        "`syntheticOnly=true`, `notRealEvidence=true`, fixed execution "
        f"timestamp `{STAMP}` and fixed artifact seed inputs.\n\n"
        "- `fold_1`..`fold_6`: per-fold `artifact_manifest.json`, `payload.json` "
        "and `models.pkl` (A09b `a09b-shooting-fold-artifact-1`, fit cutoff "
        "strictly before each fold's earliest validation origin, earlier-OOF "
        "Gamma/Beta dispersion calibration, fold/tuning/evidence/provenance "
        "metadata, boosted Poisson attempts and logistic conversion heads).\n"
        "- `oof_manifest.json`: deterministic fold manifest (hashes, fit "
        "cutoffs, training/validation coverage, calibration summaries).\n"
        "- `exposure_package.json`: byte copy of the synthetic A09a-compatible "
        "shared exposure package consumed by the inference seam.\n"
        "- `predictions_compact.json`: compact per-case distributions for the "
        "12 selected fold validation cases (2 per fold; 6 usable, 6 explicit "
        "exposure-fallback).\n"
        "- `predictions_draws.jsonl.gz`: deterministic gzip JSON lines with "
        "aligned shooting draws/minutes/scores for A09d composition checks.\n"
        "- `SHA256SUMS`: raw-file SHA-256 checksums.\n\n"
        "These are synthetic contract artifacts only, not real point-in-time "
        "OOF evidence, not fitted minutes-head outputs, and never countable "
        "toward review gates or model activation.\n")
    (ARTIFACT_DIR / "README.md").write_text(readme, encoding="utf-8")
    lines = []
    for path in sorted(ARTIFACT_DIR.rglob("*")):
        if not path.is_file() or path.name in ("SHA256SUMS",):
            continue
        relative = path.relative_to(ARTIFACT_DIR).as_posix()
        lines.append(f"{_sha256(path)}  {relative}\n")
    (ARTIFACT_DIR / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")
    return {
        "manifestSha256": manifest.get("deterministicManifestSha256"),
        "packageSha256": predict_package.get("deterministicPackageSha256"),
        "fitFolds": result.get("fitFolds"),
        "blockedFolds": result.get("blockedFolds"),
    }


if __name__ == "__main__":
    paths = write_fixture_files()
    print("fixtures:", paths[0], paths[1])
    if "--with-artifacts" in sys.argv:
        print("artifacts:", build_synthetic_artifacts())
