#!/usr/bin/env python3
"""Deterministic fixture builder for the Part II Task 3 absence adapter.

Writes the synthetic fixture files under
``model/fixtures/prospective-2027/absence/`` and a ``SHA256SUMS`` manifest.
Run from the project root with the pinned interpreter:

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
      model/fixtures/prospective-2027/absence/build_fixtures.py

The fixture is synthetic (non-real) and is used only for code-behavior tests;
it is not a substitute for the retained-data diagnostic.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_absence as ca  # noqa: E402

HERE = Path(__file__).resolve().parent
TEAM = "1610612701"
OTHER_TEAM = "1610612799"
TARGET_DATE = "2026-03-20"
ORIGIN = "2026-03-19T12:00:00+00:00"
PRIOR_DAYS = [f"2026-03-{day:02d}" for day in range(1, 11)]
KNOWN_FIRST = "2026-03-18"


def _json_bytes(payload) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False,
                       allow_nan=False) + "\n").encode("utf-8")


def _history(player: str, minutes: list[float], *, team: str = TEAM,
             start_game: int = 1) -> list[dict]:
    rows = []
    for index, value in enumerate(minutes):
        rows.append({
            "recordType": "outcome",
            "targetDate": PRIOR_DAYS[index],
            "gameId": f"91000{start_game:04d}{index:02d}",
            "playerId": player,
            "team": team,
            "playedVerified": True,
            "positiveMinutes": True,
            "minutes": float(value),
            "resultState": "verified_played",
        })
    return rows


def _target_outcome(player: str, *, team: str = TEAM, minutes: float = 30.0,
                    verified: bool = True) -> dict:
    return {
        "recordType": "outcome",
        "targetDate": TARGET_DATE,
        "gameId": "9000000001",
        "playerId": player,
        "team": team,
        "playedVerified": bool(verified and minutes > 0),
        "positiveMinutes": bool(verified and minutes > 0),
        "minutes": float(minutes) if verified and minutes > 0 else None,
        "resultState": "verified_played" if verified and minutes > 0 else "verified_dnp",
        "boxScore": ({"fga": 10, "ast": 4, "fta": 3} if verified and minutes > 0 else None),
    }


def _episode(player: str, *, first: str, last: str, games: list[str],
             start_game: int, team: str = TEAM, return_date: str | None = None,
             return_game: str | None = None, episode_suffix: str = "") -> dict:
    return {
        "recordType": "absenceEpisode",
        "episodeId": f"abs|{player}|2025|{first}|{games[0]}{episode_suffix}",
        "playerId": player,
        "season": "2025",
        "team": team,
        "firstMissedDate": first,
        "lastMissedDate": last,
        "runGameIds": list(games),
        "runGames": [{"date": TARGET_DATE if game == "9000000001" else first,
                      "gameId": game} for game in games],
        "returnDate": return_date,
        "returnGameId": return_game,
        "included": return_game is not None,
    }


def _scenario(name: str, case: dict, episodes: list[dict], outcomes: list[dict],
              note: str) -> dict:
    index = ca.index_from_records(episodes, outcomes)
    selected = ca.select_case_absence(case, index)
    expected = {
        "group": selected["group"],
        "fallbackReason": selected["fallbackReason"],
        "recipientRole": selected["recipientRole"],
        "recipientRoleSource": selected["recipientRoleSource"],
        "episodeCoverage": selected["episodeCoverage"],
        "unknownRoleCount": selected["unknownRoleCount"],
        "shares": selected["shares"],
        "shareSum": selected["shareSum"],
        "absent": [
            {"playerId": item["playerId"], "role": item["role"],
             "priorGames": item["priorGames"],
             "priorMinutes": item["priorMinutes"],
             "share": item["share"],
             "firstMissedDate": item["firstMissedDate"]}
            for item in selected["absent"]
        ],
        "counts": selected["counts"],
    }
    return {"name": name, "note": note, "case": case, "episodes": episodes,
            "outcomes": outcomes, "expected": expected}


def build_cases() -> dict:
    def case(**overrides):
        base = {
            "playerId": "100001", "team": TEAM, "gameId": "9000000001",
            "targetDate": TARGET_DATE, "origin": ORIGIN, "baseMedian": 23.0,
        }
        base.update(overrides)
        return base

    scenarios = []

    # 1. Single high-role absent teammate -> adjusted, share 1.0.
    outcomes = [_target_outcome("100001", minutes=31.0)]
    outcomes += _history("200001", [30.0] * 10)
    episodes = [_episode("200001", first=KNOWN_FIRST, last=TARGET_DATE,
                         games=["9000000001"], start_game=1)]
    scenarios.append(_scenario(
        "single_high_absent", case(), episodes, outcomes,
        "single high-role absent teammate; recipient role from baseMedian 23 -> mid"))

    # 2. Multiple mixed-role absences with minute-weighted shares.
    outcomes = [_target_outcome("100001", minutes=31.0)]
    outcomes += _history("200001", [30.0] * 10) + _history("200002", [15.0] * 10)
    episodes = [
        _episode("200001", first=KNOWN_FIRST, last=TARGET_DATE,
                 games=["9000000001"], start_game=1),
        _episode("200002", first=KNOWN_FIRST, last=TARGET_DATE,
                 games=["9000000001"], start_game=1),
    ]
    scenarios.append(_scenario(
        "multiple_mixed_shares", case(), episodes, outcomes,
        "two absent teammates (30 min high, 15 min low) -> share-weighted, no double count"))

    # 3. Report starting on the target game date is late for these origins.
    outcomes = [_target_outcome("100001", minutes=31.0)]
    outcomes += _history("200003", [30.0] * 10)
    episodes = [_episode("200003", first=TARGET_DATE, last=TARGET_DATE,
                         games=["9000000001"], start_game=1)]
    scenarios.append(_scenario(
        "late_report_start_target", case(), episodes, outcomes,
        "firstMissedDate == targetDate is a late report at every R1/R3/R7 origin"))

    # 4. Return-to-lineup teammate (prior run returned on the target game).
    outcomes = [_target_outcome("100001", minutes=31.0),
                _target_outcome("200004", minutes=28.0)]
    outcomes += _history("200004", [28.0] * 10)
    episodes = [_episode("200004", first="2026-02-20", last="2026-02-28",
                         games=["9000000000"], start_game=1,
                         return_date=TARGET_DATE, return_game="9000000001")]
    scenarios.append(_scenario(
        "return_to_lineup_teammate", case(), episodes, outcomes,
        "prior absence run returned on target; teammate played and is not absent"))

    # 5. Trade / team change: episode team is the recipient team but the
    # target-game outcome row has another team.
    outcomes = [_target_outcome("100001", minutes=31.0),
                {**_target_outcome("200005", minutes=20.0, team=OTHER_TEAM),
                 "playedVerified": False, "positiveMinutes": False,
                 "minutes": None, "resultState": "verified_dnp", "boxScore": None}]
    outcomes += _history("200005", [28.0] * 10, team=TEAM)
    episodes = [_episode("200005", first=KNOWN_FIRST, last=TARGET_DATE,
                         games=["9000000001"], start_game=1)]
    scenarios.append(_scenario(
        "trade_team_change", case(), episodes, outcomes,
        "target outcome team differs from episode team -> team-change exclusion"))

    # 6. Played conflict: episode says absent but the target outcome is played.
    outcomes = [_target_outcome("100001", minutes=31.0),
                _target_outcome("200006", minutes=25.0)]
    outcomes += _history("200006", [28.0] * 10)
    episodes = [_episode("200006", first=KNOWN_FIRST, last=TARGET_DATE,
                         games=["9000000001"], start_game=1)]
    scenarios.append(_scenario(
        "played_conflict", case(), episodes, outcomes,
        "episode covers target but outcome is verified played -> excluded as returned participant"))

    # 7. Recipient's own episode is never an absent teammate.
    outcomes = [_target_outcome("100001", minutes=31.0)]
    episodes = [_episode("100001", first=KNOWN_FIRST, last=TARGET_DATE,
                         games=["9000000001"], start_game=1)]
    scenarios.append(_scenario(
        "recipient_episode_excluded", case(), episodes, outcomes,
        "recipient excluded from the absent teammate set"))

    # 8. Duplicate episode rows for one player contribute once.
    outcomes = [_target_outcome("100001", minutes=31.0)]
    outcomes += _history("200007", [30.0] * 10)
    episodes = [
        _episode("200007", first=KNOWN_FIRST, last=TARGET_DATE,
                 games=["9000000001"], start_game=1),
        _episode("200007", first=KNOWN_FIRST, last=TARGET_DATE,
                 games=["9000000001"], start_game=1, episode_suffix="|dup"),
    ]
    scenarios.append(_scenario(
        "duplicate_episode", case(), episodes, outcomes,
        "duplicate episode rows dedupe to one contribution"))

    # 9. All absent roles unknown (< 5 prior verified games).
    outcomes = [_target_outcome("100001", minutes=31.0)]
    outcomes += _history("200008", [12.0, 13.0, 11.0])
    episodes = [_episode("200008", first=KNOWN_FIRST, last=TARGET_DATE,
                         games=["9000000001"], start_game=1)]
    scenarios.append(_scenario(
        "all_roles_unknown", case(), episodes, outcomes,
        "fewer than 5 prior games -> role unknown -> fallback unadjusted"))

    # 10. Partial role evidence: one known high, one unknown.
    outcomes = [_target_outcome("100001", minutes=31.0)]
    outcomes += _history("200009", [30.0] * 10) + _history("200010", [10.0, 12.0])
    episodes = [
        _episode("200009", first=KNOWN_FIRST, last=TARGET_DATE,
                 games=["9000000001"], start_game=1),
        _episode("200010", first=KNOWN_FIRST, last=TARGET_DATE,
                 games=["9000000001"], start_game=1),
    ]
    scenarios.append(_scenario(
        "partial_unknown_role", case(), episodes, outcomes,
        "known-role teammate contributes share 1.0; unknown-role teammate ignored"))

    # 11. Target date outside the episode coverage window -> missing evidence.
    outcomes = [_target_outcome("100001", minutes=31.0)]
    outcomes += _history("200011", [30.0] * 10)
    episodes = [_episode("200011", first="2027-01-25", last="2027-02-05",
                         games=["9000000099"], start_game=1)]
    scenarios.append(_scenario(
        "missing_episode_coverage",
        case(targetDate="2027-02-01", origin="2027-01-31T12:00:00+00:00",
             gameId="9000000099"),
        episodes, outcomes,
        "target outside episode coverage -> fallback absence evidence missing"))

    # 12. Recipient role from trailing minutes when baseMedian is absent.
    outcomes = [_target_outcome("100001", minutes=31.0)]
    outcomes += _history("100001", [31.0] * 10)
    scenarios.append(_scenario(
        "recipient_role_from_trailing",
        case(baseMedian=None, gameId="9000000001"), [], outcomes,
        "baseMedian missing -> recipient role from trailing 10-game mean (30 -> high)"))

    # 13. Recipient role unknown -> fallback even with a known absent role.
    outcomes = [_target_outcome("100001", minutes=31.0)]
    outcomes += _history("200012", [30.0] * 10)
    episodes = [_episode("200012", first=KNOWN_FIRST, last=TARGET_DATE,
                         games=["9000000001"], start_game=1)]
    scenarios.append(_scenario(
        "recipient_role_unknown",
        case(baseMedian=None, playerId="100002"), episodes, outcomes,
        "no baseMedian and no recipient history -> recipient role unknown fallback"))

    # 14. Episode on another team is ignored.
    outcomes = [_target_outcome("100001", minutes=31.0)]
    episodes = [_episode("200013", first=KNOWN_FIRST, last=TARGET_DATE,
                         games=["9000000001"], start_game=1, team=OTHER_TEAM)]
    scenarios.append(_scenario(
        "other_team_episode", case(), episodes, outcomes,
        "episode team differs from recipient team -> excluded"))

    # 15. No episodes at all -> genuine no-absence control.
    outcomes = [_target_outcome("100001", minutes=31.0)]
    scenarios.append(_scenario(
        "no_absence_control", case(), [], outcomes,
        "no report-confirmed absence -> identity control"))

    # 16. Boundary role bins: exactly 20 -> mid; exactly 28 -> high; 19.99 -> low.
    outcomes = [_target_outcome("100001", minutes=31.0)]
    outcomes += _history("200014", [20.0] * 10) + _history("200015", [28.0] * 10) \
        + _history("200016", [19.99] * 10)
    episodes = [
        _episode("200014", first=KNOWN_FIRST, last=TARGET_DATE,
                 games=["9000000001"], start_game=1),
        _episode("200015", first=KNOWN_FIRST, last=TARGET_DATE,
                 games=["9000000001"], start_game=1),
        _episode("200016", first=KNOWN_FIRST, last=TARGET_DATE,
                 games=["9000000001"], start_game=1),
    ]
    scenarios.append(_scenario(
        "role_boundaries", case(baseMedian=20.0), episodes, outcomes,
        "role edges: 19.99 low, 20 mid, 28 high; recipient 20 -> mid"))

    return {
        "schemaVersion": ca.SCHEMA_VERSION + "-fixture-cases",
        "fixtureVersion": ca.FIXTURE_VERSION,
        "synthetic": True,
        "note": "Synthetic selection scenarios; not real NBA data.",
        "scenarios": scenarios,
    }


def _fit_record(case_key: str, outcome_id: str, target_date: str, role: str,
                shares: dict, weight: float, values: dict,
                group: str = "adjusted") -> dict:
    record = {
        "caseKey": case_key,
        "outcomeId": outcome_id,
        "targetDate": target_date,
        "recipientRole": role,
        "shares": {key: round(float(value), 6) for key, value in shares.items()},
        "weight": round(float(weight), 6),
        "w": round(float(weight), 6),
        "group": group,
    }
    for key in ca.RESIDUAL_KEYS:
        record[key] = round(float(values[key]), 6)
    return record


def build_fit_example() -> dict:
    """Small deterministic fit cohort with a known cell/shrinkage golden."""
    control_base = {
        "low": {"y_min": -0.10, "y_fga": -0.04, "y_ast": -0.02, "y_fta": -0.01},
        "mid": {"y_min": -0.05, "y_fga": -0.02, "y_ast": -0.01, "y_fta": 0.0},
        "high": {"y_min": 0.0, "y_fga": 0.0, "y_ast": 0.0, "y_fta": 0.0},
    }
    cell_effects = {
        "y_min": {
            "low": {"low": 0.02, "mid": 0.06, "high": 0.10},
            "mid": {"low": 0.04, "mid": 0.08, "high": 0.12},
            "high": {"low": 0.06, "mid": 0.10, "high": 0.14},
        },
        "y_fga": {
            "low": {"low": -0.02, "mid": 0.00, "high": 0.02},
            "mid": {"low": 0.00, "mid": 0.02, "high": 0.04},
            "high": {"low": 0.02, "mid": 0.04, "high": 0.06},
        },
        "y_ast": {
            "low": {"low": 0.00, "mid": -0.02, "high": -0.04},
            "mid": {"low": 0.02, "mid": 0.00, "high": -0.02},
            "high": {"low": 0.04, "mid": 0.02, "high": 0.00},
        },
        "y_fta": {
            "low": {"low": 0.01, "mid": 0.00, "high": -0.01},
            "mid": {"low": 0.01, "mid": 0.01, "high": 0.00},
            "high": {"low": 0.00, "mid": 0.01, "high": 0.01},
        },
    }
    noise = [0.0, 0.01, -0.01, 0.02, -0.02, 0.015]
    records = []
    for fold_index, (target_date, fold_tag) in enumerate(
            (("2026-03-21", "A"), ("2026-03-26", "B"))):
        for role in ca.ROLE_ORDER:
            for index in range(6):
                values = {key: control_base[role][key] + noise[(index + fold_index) % len(noise)]
                          for key in ca.RESIDUAL_KEYS}
                records.append(_fit_record(
                    f"ctrl-{fold_tag}-{role}-{index}",
                    f"out-ctrl-{fold_tag}-{role}-{index}", target_date, role,
                    {}, 1.0, values, group="control"))
            for absent_role in ca.ROLE_ORDER:
                for index in range(6):
                    values = {
                        key: control_base[role][key]
                        + cell_effects[key][role][absent_role]
                        + noise[(index * 2 + fold_index) % len(noise)]
                        for key in ca.RESIDUAL_KEYS
                    }
                    records.append(_fit_record(
                        f"abs-{fold_tag}-{role}-{absent_role}-{index}",
                        f"out-abs-{fold_tag}-{role}-{absent_role}-{index}",
                        target_date, role, {absent_role: 1.0}, 1.0, values))
        # Multi-absence share mix (exercises the WLS share design).
        for index in range(3):
            role = ca.ROLE_ORDER[index]
            values = {key: control_base[role][key] + 0.5 * cell_effects[key][role]["high"]
                      + 0.5 * cell_effects[key][role]["low"] + noise[index]
                      for key in ca.RESIDUAL_KEYS}
            records.append(_fit_record(
                f"mix-{fold_tag}-{role}-{index}", f"out-mix-{fold_tag}-{role}-{index}",
                target_date, role, {"high": 0.6, "low": 0.4}, 1.0, values))
        # Repeated origins: one outcome across three leads with weight 1/3.
        values = {key: control_base["mid"][key]
                  + 0.5 * cell_effects[key]["mid"]["high"]
                  + 0.5 * cell_effects[key]["mid"]["low"]
                  for key in ca.RESIDUAL_KEYS}
        for lead_index in range(3):
            records.append(_fit_record(
                f"lead-{fold_tag}-{lead_index}", f"out-lead-{fold_tag}",
                target_date, "mid", {"high": 0.5, "low": 0.5},
                0.3333333333333333, values))
    # Fallback records are ignored by the fit.
    records.append(_fit_record("fallback-1", "out-fallback-1", "2026-03-21", "mid",
                               {}, 1.0, {key: 9.0 for key in ca.RESIDUAL_KEYS},
                               group="fallback_no_known_absent_role"))
    fit = ca.fit_absence_model(records)
    return {
        "schemaVersion": ca.SCHEMA_VERSION + "-fixture-fit",
        "fixtureVersion": ca.FIXTURE_VERSION,
        "synthetic": True,
        "note": "Synthetic fit cohort: single-absence cells + multi-share mixes + "
                "repeated origins (weight 1/3) + ignored fallback rows.",
        "records": records,
        "expected": fit,
    }


def _params_pair() -> tuple[dict, dict, dict]:
    keys = list(ca.RESIDUAL_KEYS)
    base_raw = {
        "y_min": {"low": {"low": -0.02, "mid": 0.04, "high": 0.10},
                  "mid": {"low": 0.00, "mid": 0.06, "high": 0.12},
                  "high": {"low": 0.02, "mid": 0.08, "high": 0.16}},
        "y_fga": {"low": {"low": -0.04, "mid": 0.00, "high": 0.03},
                  "mid": {"low": -0.02, "mid": 0.05, "high": 0.09},
                  "high": {"low": 0.00, "mid": 0.04, "high": 0.08}},
        "y_ast": {"low": {"low": 0.02, "mid": -0.03, "high": -0.05},
                  "mid": {"low": 0.01, "mid": 0.02, "high": -0.01},
                  "high": {"low": 0.03, "mid": 0.01, "high": 0.00}},
        "y_fta": {"low": {"low": 0.01, "mid": 0.02, "high": 0.03},
                  "mid": {"low": 0.00, "mid": 0.01, "high": 0.02},
                  "high": {"low": -0.01, "mid": 0.00, "high": 0.01}},
    }
    effective = {key: {role: {"low": 60.0, "mid": 70.0, "high": 80.0}
                       for role in ca.ROLE_ORDER} for key in keys}
    base = {
        "schemaVersion": ca.SCHEMA_VERSION + "-fit",
        "modelVersion": ca.MODEL_VERSION,
        "status": "fitted",
        "keys": keys,
        "k": {"y_min": 20.0, "y_fga": 10.0, "y_ast": 40.0, "y_fta": 5.0},
        "pooled": {"y_min": 0.08, "y_fga": 0.04, "y_ast": -0.02, "y_fta": 0.03},
        "raw": base_raw,
        "effective": effective,
    }
    extreme_raw = {key: {role: {"low": 1.0, "mid": 1.0, "high": 1.0}
                         for role in ca.ROLE_ORDER} for key in keys}
    extreme_pooled = {"y_min": 0.9, "y_fga": 0.8, "y_ast": 1.0, "y_fta": 0.9}
    extreme = {
        **base,
        "k": {"y_min": 1.0, "y_fga": 1.0, "y_ast": 1.0, "y_fta": 1.0},
        "pooled": extreme_pooled,
        "raw": extreme_raw,
        "effective": {key: {role: {"low": 80.0, "mid": 80.0, "high": 80.0}
                            for role in ca.ROLE_ORDER} for key in keys},
    }
    zero = {
        **base,
        "pooled": {key: 0.0 for key in keys},
        "raw": {key: {role: {"low": 0.0, "mid": 0.0, "high": 0.0}
                      for role in ca.ROLE_ORDER} for key in keys},
    }
    return base, extreme, zero


def build_apply_example() -> dict:
    """Draw-transform golden: conversion preservation, identity, caps."""
    counts = [
        # fgm fga fg3m fg3a ftm fta oreb dreb ast stl blk tov pf tf ff pts
        [4, 8, 2, 5, 3, 4, 1, 4, 4, 1, 0, 2, 2, 0, 0, 13],
        [0, 1, 0, 1, 0, 0, 0, 1, 2, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [5, 10, 3, 7, 4, 6, 2, 5, 6, 2, 1, 3, 3, 0, 0, 17],
        [1, 4, 0, 3, 2, 2, 0, 2, 1, 0, 0, 1, 1, 0, 0, 4],
    ]
    minutes = [30.0, 24.0, 0.0, 36.0, 12.3]
    profile = {
        "conversion": [[0.50, 0.35, 0.75]] * 5,
        "rates": [[0.12, 0.24, 0.05]] * 5,
        "countParameters": {},
    }
    base_scores = ca.fast_scores_from_arrays(
        np.asarray(counts, dtype="int64"),
        np.asarray(minutes, dtype="float64")).tolist()
    base, extreme, zero = _params_pair()
    adjusted_absence = {
        "recipientRole": "mid",
        "shares": {"high": 0.6, "low": 0.4},
        "shareSum": 1.0,
        "group": "adjusted",
        "fallbackReason": None,
        "absent": [
            {"playerId": "200001", "role": "high", "priorMinutes": 30.0, "share": 0.6},
            {"playerId": "200002", "role": "low", "priorMinutes": 20.0, "share": 0.4},
        ],
        "unknownRoleCount": 0,
    }
    control_absence = {
        "recipientRole": "mid", "shares": {}, "shareSum": 0.0,
        "group": "no_absence_control", "fallbackReason": None,
        "absent": [], "unknownRoleCount": 0,
    }
    fallback_absence = {
        "recipientRole": "mid", "shares": {}, "shareSum": 0.0,
        "group": "fallback_no_known_absent_role",
        "fallbackReason": "no_known_absent_role",
        "absent": [], "unknownRoleCount": 2,
    }
    scenarios = []
    specs = [
        ("adjusted_all_arms", adjusted_absence, "base", ca.DEFAULT_ARMS),
        ("adjusted_extreme_caps", adjusted_absence, "extreme", ca.DEFAULT_ARMS),
        ("adjusted_zero_effect", adjusted_absence, "zero", ca.DEFAULT_ARMS),
        ("no_absence_identity", control_absence, "base", ca.PRIMARY_ARMS),
        ("fallback_identity", fallback_absence, "base", ca.PRIMARY_ARMS),
    ]
    params_by_name = {"base": base, "extreme": extreme, "zero": zero}
    for name, absence, params_name, arms in specs:
        params = params_by_name[params_name]
        results = {}
        for arm in arms:
            effect = ca.arm_effect(params, absence, arm)
            transformed = ca.transform_case_draws(
                np.asarray(counts, dtype="int64"),
                np.asarray(minutes, dtype="float64"),
                profile, effect["multipliers"],
                base_scores=np.asarray(base_scores, dtype="float64"))
            results[arm] = {
                "applied": effect["applied"],
                "identity": effect["identity"],
                "reason": effect["reason"],
                "multipliers": effect["multipliers"],
                "logEffects": effect["logEffects"],
                "capped": effect["capped"],
                "counts": transformed["counts"].tolist(),
                "minutes": transformed["minutes"].tolist(),
                "scores": transformed["scores"].tolist(),
                "identityFlag": transformed["identity"],
            }
        scenarios.append({
            "name": name,
            "absence": absence,
            "paramsKey": params_name,
            "arms": list(arms),
            "expected": results,
        })
    return {
        "schemaVersion": ca.SCHEMA_VERSION + "-fixture-apply",
        "fixtureVersion": ca.FIXTURE_VERSION,
        "synthetic": True,
        "note": "Synthetic draw-transform golden: conversion preservation, "
                "coherent lines, identity paths and multiplier caps.",
        "counts": counts,
        "minutes": minutes,
        "baseScores": base_scores,
        "profile": profile,
        "params": {"base": base, "extreme": extreme, "zero": zero},
        "scenarios": scenarios,
    }


README = """# Prospective-2027 absence redistribution fixture

Synthetic, deterministic fixture for the evaluation-only adapter
`model/challenger_absence.py` (Part II Task 3).  It is **not** real NBA data and
is used only for code-behavior tests; the retained-data diagnostic lives under
`implementation/prospective-2027/part-2-task-3-absence/`.

## Files

- `cases.json` — 16 selection scenarios: single/multiple absent teammates,
  late report starting on the target date, return-to-lineup, trade/team change,
  played conflict, recipient exclusion, duplicate episodes, unknown/partial
  roles, missing episode coverage, recipient role fallback, other-team episode,
  no-absence control and role-bin boundaries.  Each item carries its own
  episode/outcome rows and the expected `select_case_absence` result.
- `fit-example.json` — synthetic fit cohort (controls, single-absence cells,
  multi-role share mixes, repeated origins with weight 1/3, ignored fallback
  rows) plus the expected `fit_absence_model` result (control shrinkage,
  share-weighted cells, pooled effect, OOF shrinkage selection, shrunk cells).
- `apply-example.json` — five synthetic 320-draw-compatible cases (5 draws) and
  three parameter sets (base, extreme-cap, zero-effect) with expected
  `quiet` multipliers, identity flags, coherent counts, minutes and scores for
  each arm.
- `manifest.json` — fixture identity, versions and file hashes.
- `SHA256SUMS` — raw-file digests verified by `load_absence_fixture()` and
  `python -m model.fixture_integrity verify`.
- `build_fixtures.py` — deterministic builder.

## Reproduce

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \\
  model/fixtures/prospective-2027/absence/build_fixtures.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \\
  -m model.test_challenger_absence
```
"""


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    cases = build_cases()
    fit_example = build_fit_example()
    apply_example = build_apply_example()
    payloads = {
        "cases.json": _json_bytes(cases),
        "fit-example.json": _json_bytes(fit_example),
        "apply-example.json": _json_bytes(apply_example),
        "README.md": README.encode("utf-8"),
    }
    for name, payload in payloads.items():
        (HERE / name).write_bytes(payload)
    file_hashes = {name: hashlib.sha256(payload).hexdigest()
                   for name, payload in payloads.items()}
    manifest = {
        "fixtureId": ca.FIXTURE_ID,
        "fixtureVersion": ca.FIXTURE_VERSION,
        "modelVersion": ca.MODEL_VERSION,
        "schemaVersion": ca.SCHEMA_VERSION + "-fixture",
        "synthetic": True,
        "note": "Synthetic absence adapter fixture; not real NBA evidence.",
        "drawCount": 5,
        "scenarioCount": len(cases["scenarios"]),
        "fitRecordCount": len(fit_example["records"]),
        "files": dict(sorted(file_hashes.items())),
        "builder": "model/fixtures/prospective-2027/absence/build_fixtures.py",
    }
    manifest_bytes = _json_bytes(manifest)
    (HERE / "manifest.json").write_bytes(manifest_bytes)
    all_hashes = dict(file_hashes)
    all_hashes["manifest.json"] = hashlib.sha256(manifest_bytes).hexdigest()
    all_hashes["build_fixtures.py"] = ca.sha256_file(Path(__file__).resolve())
    lines = [f"{digest}  {name}" for name, digest in sorted(all_hashes.items())]
    (HERE / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "fixtureRoot": str(HERE),
        "scenarios": len(cases["scenarios"]),
        "fitRecords": len(fit_example["records"]),
        "applyScenarios": len(apply_example["scenarios"]),
        "manifestSha256": all_hashes["manifest.json"],
        "fitSelectedK": fit_example["expected"]["k"],
    }, indent=2))


if __name__ == "__main__":
    main()
