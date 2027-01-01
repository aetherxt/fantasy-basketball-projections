#!/usr/bin/env python3
"""Regenerate the Part II.1 prior fixtures under model/fixtures/prospective-2027/prior/.

The fixture artifact is fitted on the deterministic synthetic bundle in
``tests/test_challenger_prior.py`` (26 synthetic 2025 rookies, 12 synthetic
veterans, static synthetic bios).  It is independent of the replay database and
contains no real player data.  Run from the project root:

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
        implementation/prospective-2027/part-2-task-1/build_fixtures.py
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TESTS = ROOT / "tests"
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from model import challenger_prior as cp  # noqa: E402
from model import online_role_eval as oe  # noqa: E402
import test_challenger_prior as t  # noqa: E402

FIXTURE_DIR = ROOT / "model/fixtures/prospective-2027/prior"
TARGET_DAY = t.TARGET_DAY
SHRINKAGE = dict(t.FIXTURE_SHRINKAGE)
PARAMS = dict(t.TEST_PARAMS)


def _compact_resolution(resolved: dict) -> dict:
    return {
        "parent": resolved["parent"],
        "stratum": resolved["stratum"],
        "usedFallback": resolved["usedFallback"],
        "fallbackReason": resolved["fallbackReason"],
        "ageBand": resolved["covariates"]["ageBand"],
        "draftBand": resolved["covariates"]["draftBand"],
        "position": resolved["covariates"]["position"],
        "minutes": {
            "mean": round(resolved["minutes"]["mean"], 8),
            "std": round(resolved["minutes"]["std"], 8),
        },
        "rates": {key: round(value, 10)
                  for key, value in resolved["rates"].items()},
        "conversion": {key: round(value, 10)
                       for key, value in resolved["conversion"].items()},
    }


def _row_rates(profile: dict) -> dict:
    """First-row per-minute rates for the three shooting-opportunity columns."""
    row = np.asarray(profile["rates"])[0]
    return {key: round(float(row[index]), 10)
            for index, key in enumerate(("fga2", "fga3", "fta"))}


def _row_conversion(profile: dict) -> dict:
    row = np.asarray(profile["conversion"])[0]
    return {key: round(float(row[index]), 10)
            for index, key in enumerate(("fg2", "fg3", "ft"))}


def _count_parameters(profile: dict) -> dict:
    return {stat: [round(float(value[0]), 10), round(float(value[1]), 10)]
            for stat, value in sorted(profile["countParameters"].items())}


def main() -> int:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    bundle = t.build_synthetic_bundle()
    base = bundle["base"]
    # Refit with a smaller donor-template budget so the checked-in fixture
    # stays compact; sufficient statistics and prior summaries are unchanged.
    artifact = cp.fit_challenger_prior(
        bundle["histories"], t.FOLD_CUTOFF, {}, base_prior=base,
        bios_evidence=bundle["rich_bios"],
        position_map=bundle["positions"], template_rows=8)
    artifact["shrinkage"] = dict(SHRINKAGE)
    artifact["fit"]["fixtureSource"] = ("synthetic bundle in "
                                        "tests/test_challenger_prior.py")
    artifact_sha = cp.write_prior_artifact(
        artifact, FIXTURE_DIR / "example-prior-artifact.json")

    histories = bundle["histories"]
    thin_rows = copy.deepcopy(histories["r05"][:2])
    return_rows = copy.deepcopy(histories["v01"][:10])
    missing_rows = copy.deepcopy(histories["v11"][:10])
    for row in missing_rows:
        row["player"] = "m01"
    return_cohort = oe.assign_case_cohort(return_rows, base, TARGET_DAY)
    cases = {
        "debut_zero_history": {
            "description": "verified debut with zero personal history; static "
                           "pre-tip age/draft covariates resolve a comparable "
                           "top-3 rookie stratum",
            "playerId": "n01", "team": "T1", "targetDay": TARGET_DAY,
            "gameId": "fixture-debut-1", "seed": 20251122,
            "rows": [], "useRookie": True, "returnCase": False,
            "cohort": None, "postOnline": 0, "position": None,
        },
        "thin_history_appearance_3": {
            "description": "thin-history second-season promotion: two prior "
                           "appearances blended with the comparable lottery "
                           "forward prior by the shared update rule",
            "playerId": "r05", "team": "T1", "targetDay": TARGET_DAY,
            "gameId": "fixture-thin-1", "seed": 20251123,
            "rows": thin_rows, "useRookie": True, "returnCase": False,
            "cohort": None, "postOnline": 0, "position": None,
        },
        "return_meaningful_history": {
            "description": "injury return with meaningful pre-injury history: "
                           "established per-minute rates kept with "
                           "exposure-based shrinkage and 3x return half-lives",
            "playerId": "v01", "team": "T2", "targetDay": TARGET_DAY,
            "gameId": "fixture-return-1", "seed": 20251124,
            "rows": return_rows, "useRookie": False, "returnCase": True,
            "cohort": return_cohort, "postOnline": 0, "position": None,
        },
        "missing_draft_data": {
            "description": "missing bio / missing draft covariates: no age or "
                           "draft stratum, broad parent fallback",
            "playerId": "m01", "team": "T2", "targetDay": TARGET_DAY,
            "gameId": "fixture-missing-1", "seed": 20251125,
            "rows": missing_rows, "useRookie": False, "returnCase": False,
            "cohort": None, "postOnline": 0, "position": None,
        },
    }
    expected = {
        "schemaVersion": "part-2-task-1-prior-fixture-expected-1",
        "labels": {
            "synthetic": True,
            "updateRule": oe.PRIOR_UPDATE_RULE,
            "evalVersion": oe.EVAL_VERSION,
            "archivedV1Note": (
                "per-case archivedV1 records reproduce the pre-Fix-5 "
                "online-role-eval-1 v1_double_empty rule (prior seeded twice "
                "for zero personal rows); populated-history cases are "
                "identical under both rules, debut_zero_history rates/count "
                "shapes are 2x under archivedV1"),
            "note": ("expected values are computed from the fixture artifact "
                     "with the fixture shrinkage/params; deterministic "
                     "synthetic data, no real player records"),
        },
        "artifactSha256": artifact_sha,
        "shrinkage": SHRINKAGE,
        "params": PARAMS,
        "cases": {},
    }
    for name, spec in cases.items():
        resolved = cp.resolve_prior(
            artifact, target_day=spec["targetDay"], player_id=spec["playerId"],
            position=spec["position"], use_rookie_pool=spec["useRookie"],
            return_case=spec["returnCase"], cohort=spec["cohort"],
            shrinkage=SHRINKAGE)
        profile = cp.build_challenger_profile(
            spec["rows"], spec["targetDay"], spec["team"], artifact, PARAMS,
            player_id=spec["playerId"], cohort=spec["cohort"],
            use_rookie_pool=spec["useRookie"],
            return_case=spec["returnCase"],
            post_return_appearances=spec["postOnline"],
            as_of_date=spec["targetDay"], arm_label="stratified_prior",
            shrinkage=SHRINKAGE)
        metadata = profile["onlineRoleMetadata"]
        result = cp.simulate_challenger_profile(
            profile, player_id=spec["playerId"], team=spec["team"],
            game={"gameId": spec["gameId"], "targetDate": spec["targetDay"]},
            seed=spec["seed"])
        fpts = np.asarray(result["_draws"], dtype=np.float64)
        minutes = np.asarray(result["_minutesDraws"], dtype=np.float64)
        legacy_profile = cp.build_challenger_profile(
            spec["rows"], spec["targetDay"], spec["team"], artifact, PARAMS,
            player_id=spec["playerId"], cohort=spec["cohort"],
            use_rookie_pool=spec["useRookie"],
            return_case=spec["returnCase"],
            post_return_appearances=spec["postOnline"],
            as_of_date=spec["targetDay"], arm_label="stratified_prior",
            shrinkage=SHRINKAGE,
            prior_update_rule=oe.LEGACY_PRIOR_UPDATE_RULE)
        legacy_metadata = legacy_profile["onlineRoleMetadata"]
        legacy_result = cp.simulate_challenger_profile(
            legacy_profile, player_id=spec["playerId"], team=spec["team"],
            game={"gameId": spec["gameId"], "targetDate": spec["targetDay"]},
            seed=spec["seed"])
        legacy_fpts = np.asarray(legacy_result["_draws"], dtype=np.float64)
        legacy_minutes = np.asarray(legacy_result["_minutesDraws"],
                                    dtype=np.float64)
        expected["cases"][name] = {
            "resolution": _compact_resolution(resolved),
            "parent": resolved["parent"],
            "stratum": resolved["stratum"],
            "usedFallback": resolved["usedFallback"],
            "fallbackReason": resolved["fallbackReason"],
            "ageBand": resolved["covariates"]["ageBand"],
            "draftBand": resolved["covariates"]["draftBand"],
            "minutes": {"mean": round(resolved["minutes"]["mean"], 8),
                        "std": round(resolved["minutes"]["std"], 8)},
            "rates": {key: round(value, 10)
                      for key, value in resolved["rates"].items()},
            "conversion": {key: round(value, 10)
                           for key, value in resolved["conversion"].items()},
            "profile": {
                "mHat": metadata["mHat"],
                "sigma": metadata["sigma"],
                "priorMinutesMean": metadata["priorMinutesMean"],
                "exposureWeight": metadata["exposureWeight"],
                "priorSource": metadata["priorSource"],
                "stratum": metadata["stratum"],
                "rowsUsed": metadata["rowsUsed"],
                "version": metadata["version"],
                "priorUpdateRule": metadata["priorUpdateRule"],
                "ratesRow0": _row_rates(profile),
                "conversionRow0": _row_conversion(profile),
                "countParameters": _count_parameters(profile),
            },
            "forecast": {
                "draws": len(fpts),
                "seed": spec["seed"],
                "fptsMedian": round(float(np.median(fpts)), 2),
                "minutesMedian": round(float(np.median(minutes)), 2),
                "fptsP10": round(float(np.quantile(fpts, 0.10)), 2),
                "fptsP90": round(float(np.quantile(fpts, 0.90)), 2),
                "minutesP10": round(float(np.quantile(minutes, 0.10)), 2),
                "minutesP90": round(float(np.quantile(minutes, 0.90)), 2),
            },
            "archivedV1": {
                "profile": {
                    "version": legacy_metadata["version"],
                    "priorUpdateRule": legacy_metadata["priorUpdateRule"],
                    "mHat": legacy_metadata["mHat"],
                    "sigma": legacy_metadata["sigma"],
                    "priorMinutesMean": legacy_metadata["priorMinutesMean"],
                    "exposureWeight": legacy_metadata["exposureWeight"],
                },
                "ratesRow0": _row_rates(legacy_profile),
                "conversionRow0": _row_conversion(legacy_profile),
                "countParameters": _count_parameters(legacy_profile),
                "forecast": {
                    "draws": len(legacy_fpts),
                    "seed": spec["seed"],
                    "fptsMedian": round(float(np.median(legacy_fpts)), 2),
                    "minutesMedian": round(float(np.median(legacy_minutes)), 2),
                },
            },
        }

    schema = build_schema()
    (FIXTURE_DIR / "prior-artifact.schema.json").write_text(
        json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (FIXTURE_DIR / "cases.json").write_text(
        json.dumps(cases, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (FIXTURE_DIR / "expected.json").write_text(
        json.dumps(expected, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (FIXTURE_DIR / "README.md").write_text(README, encoding="utf-8")
    print(json.dumps({
        "artifact": str((FIXTURE_DIR / "example-prior-artifact.json").relative_to(ROOT)),
        "artifactSha256": artifact_sha,
        "artifactBytes": (FIXTURE_DIR / "example-prior-artifact.json").stat().st_size,
        "cases": {name: {k: expected["cases"][name][k] for k in
                         ("parent", "stratum", "usedFallback")}
                  for name in cases},
    }, indent=2, sort_keys=True))
    return 0


def build_schema() -> dict:
    donor_row = {
        "type": "object",
        "required": ["player", "game", "date", "team", "min", "counts",
                     "quarterSeconds", "weight", "ageBand", "draftBand",
                     "position"],
        "additionalProperties": False,
        "properties": {
            "player": {"type": "string"},
            "game": {"type": "string"},
            "date": {"type": "string", "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}$"},
            "team": {"type": ["string", "null"]},
            "min": {"type": "number", "minimum": 0},
            "counts": {"type": "array", "minItems": 16, "maxItems": 16,
                       "items": {"type": "integer", "minimum": 0}},
            "quarterSeconds": {"type": "array", "minItems": 5, "maxItems": 5,
                               "items": {"type": "number", "minimum": 0}},
            "weight": {"type": "number", "minimum": 0},
            "ageBand": {"type": ["string", "null"],
                        "enum": ["<=20", "21-22", "23-24", "25-27", "28+", None]},
            "draftBand": {"type": ["string", "null"],
                          "enum": ["top3", "lottery", "late_first", "second",
                                   "undrafted", None]},
            "position": {"type": ["string", "null"],
                         "enum": ["G", "F", "C", None]},
        },
    }
    summary = {
        "type": "object",
        "required": ["mean", "std"],
        "additionalProperties": False,
        "properties": {
            "mean": {"type": "number"},
            "std": {"type": "number", "minimum": 0},
        },
    }
    rate_map = {
        "type": "object",
        "required": list(cp.RATE_STATS),
        "additionalProperties": False,
        "properties": {stat: {"type": "number", "minimum": 0}
                       for stat in cp.RATE_STATS},
    }
    conversion_map = {
        "type": "object",
        "required": list(cp.SHOT_TYPES),
        "additionalProperties": False,
        "properties": {shot: {"type": "number", "exclusiveMinimum": 0,
                              "exclusiveMaximum": 1}
                       for shot in cp.SHOT_TYPES},
    }
    parent = {
        "type": "object",
        "required": ["source", "minutes", "rates", "conversion", "rowCount",
                     "playerCount", "hasDonorRows", "donorRows"],
        "additionalProperties": False,
        "properties": {
            "source": {"type": "string"},
            "minutes": summary,
            "rates": rate_map,
            "conversion": conversion_map,
            "rowCount": {"type": "integer", "minimum": 0},
            "playerCount": {"type": "integer", "minimum": 0},
            "hasDonorRows": {"type": "boolean"},
            "donorRows": {"type": "array", "items": {"$ref": "#/$defs/donorRow"}},
        },
    }
    stats = {
        "type": "object",
        "required": ["weightedRows", "weightedMinutes", "weightedMinutesSq",
                     "exposureMinutes", "counts", "attempts", "makes",
                     "rowCount", "playerCount"],
        "additionalProperties": False,
        "properties": {
            "weightedRows": {"type": "number", "minimum": 0},
            "weightedMinutes": {"type": "number", "minimum": 0},
            "weightedMinutesSq": {"type": "number", "minimum": 0},
            "exposureMinutes": {"type": "number", "minimum": 0},
            "counts": rate_map,
            "attempts": {
                "type": "object", "required": list(cp.SHOT_TYPES),
                "additionalProperties": False,
                "properties": {shot: {"type": "number", "minimum": 0}
                               for shot in cp.SHOT_TYPES},
            },
            "makes": {
                "type": "object", "required": list(cp.SHOT_TYPES),
                "additionalProperties": False,
                "properties": {shot: {"type": "number", "minimum": 0}
                               for shot in cp.SHOT_TYPES},
            },
            "rowCount": {"type": "integer", "minimum": 0},
            "playerCount": {"type": "integer", "minimum": 0},
        },
    }
    stratum = {
        "type": "object",
        "required": ["stats", "donorRows"],
        "additionalProperties": False,
        "properties": {
            "stats": stats,
            "donorRows": {"type": "array", "items": {"$ref": "#/$defs/donorRow"}},
        },
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "opening-role-prior-1.schema.json",
        "title": "Comparable-player opening-role prior artifact (Part II.1)",
        "description": ("Compact JSON prior artifact produced by "
                        "model.challenger_prior.fit_challenger_prior. The "
                        "prior is fitted strictly before fitCutoff; donor rows "
                        "dated on/after fitCutoff, non-static bio fields, or "
                        "strata rows whose covariates do not match their key "
                        "are rejected by validate_prior_artifact."),
        "type": "object",
        "required": ["schemaVersion", "fitCutoff", "fit", "bios", "positions",
                     "parents", "strata", "shrinkage"],
        "additionalProperties": False,
        "properties": {
            "schemaVersion": {"const": cp.PRIOR_VERSION},
            "fitCutoff": {"type": "string",
                          "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}$"},
            "fit": {
                "type": "object",
                "required": ["method", "halfLifeDays", "templateRows",
                             "minStratumPlayers", "minStratumWeightedRows",
                             "minStratumExposureMinutes", "donorUniverses",
                             "covariates", "biosFields"],
                "additionalProperties": True,
                "properties": {
                    "method": {"type": "string"},
                    "halfLifeDays": {"type": "number", "exclusiveMinimum": 0},
                    "templateRows": {"type": "integer", "minimum": 1},
                    "minStratumPlayers": {"type": "integer", "minimum": 0},
                    "minStratumWeightedRows": {"type": "number", "minimum": 0},
                    "minStratumExposureMinutes": {"type": "number", "minimum": 0},
                    "donorUniverses": {"type": "array", "items": {"type": "string"}},
                    "covariates": {"type": "array", "items": {"type": "string"}},
                    "biosFields": {"type": "array", "items": {"type": "string"}},
                },
            },
            "bios": {
                "type": "object",
                "additionalProperties": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "birthdate": {"type": ["string", "null"]},
                        "draftYear": {"type": ["integer", "null"]},
                        "draftRound": {"type": ["integer", "null"]},
                        "draftNumber": {"type": ["integer", "null"]},
                        "draftStatus": {"type": ["string", "null"]},
                    },
                },
            },
            "positions": {
                "type": "object",
                "additionalProperties": {"enum": ["G", "F", "C"]},
            },
            "parents": {
                "type": "object",
                "minProperties": 1,
                "required": ["league_pool"],
                "additionalProperties": {"$ref": "#/$defs/parent"},
            },
            "strata": {
                "type": "object",
                "additionalProperties": {
                    "type": "object",
                    "propertyNames": {
                        "pattern": "^(G|F|C|\\*)\\|(<=20|21-22|23-24|25-27|28+|\\*)\\|(top3|lottery|late_first|second|undrafted|\\*)$"
                    },
                    "additionalProperties": {"$ref": "#/$defs/stratum"},
                },
            },
            "shrinkage": {
                "type": "object",
                "required": list(cp.SHRINKAGE_KEYS),
                "additionalProperties": False,
                "properties": {
                    "kappaMinutes": {"type": "number", "minimum": 0},
                    "kappaRateMinutes": {"type": "number", "minimum": 0},
                    "kappaConversionAttempts": {"type": "number", "minimum": 0},
                    "coldStartSigmaScale": {"type": "number", "minimum": 0},
                },
            },
        },
        "$defs": {
            "donorRow": donor_row,
            "parent": parent,
            "stratum": stratum,
        },
    }


README = """# Part II.1 opening-role prior fixtures

Synthetic, database-independent fixtures for `model/challenger_prior.py`
(comparable-player opening-role prior). They contain **no real player records**:
the demo artifact is fitted on the deterministic synthetic bundle defined in
`tests/test_challenger_prior.py` (26 synthetic 2025 rookies, 12 synthetic
veterans, static synthetic bios).

| File | Contents |
| --- | --- |
| `prior-artifact.schema.json` | JSON Schema (draft 2020-12) for the prior artifact |
| `example-prior-artifact.json` | Compact fitted prior artifact (`opening-role-prior-1`) |
| `cases.json` | Four audit-style cases: verified debut with zero history, thin-history appearance 3, injury return with meaningful history, missing bio/draft |
| `expected.json` | Expected resolved prior, corrected (`v2_single_empty`, `online-role-eval-2`) profile metadata/rates/count parameters and deterministic 320-draw medians for each case; plus an `archivedV1` block per case reproducing the pre-Fix-5 `v1_double_empty` (`online-role-eval-1`) rule (2x prior rates/count shapes only for `debut_zero_history`; populated-history fields identical) |

Regenerate with:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \\
  implementation/prospective-2027/part-2-task-1/build_fixtures.py
```

Real-data prior artifacts for the diagnostic cutoffs (2025-11-15, 2025-12-07,
2026-10-14, 2026-12-09) live under
`implementation/prospective-2027/part-2-task-1/priors/` and are fitted from the
read-only Task 2 replay database and archived static bio fields; they are not
part of the checked-in fixtures.

Fix 5 note: passing `prior_update_rule=oe.LEGACY_PRIOR_UPDATE_RULE` to
`build_challenger_profile` reproduces the archived v1 rule and the
`archivedV1` expected block; the default `v2_single_empty` contributes the
prior exposure exactly once for zero-history profiles.
"""


if __name__ == "__main__":
    raise SystemExit(main())
