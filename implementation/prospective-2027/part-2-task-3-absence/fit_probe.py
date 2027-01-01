#!/usr/bin/env python3
"""Fit-slice-only probe for the Part II Task 3 absence diagnostic.

Reads only the retained `fit` base/case artifacts plus the Task 2 manifest
(episodes, outcomes) to establish the origin-known absence cohort, the role
definitions and the fitted cell/shrinkage design.  It never opens the
`confirmation_late` or `diagnostic_repeat` evaluation blocks; the evaluation
runs only after the predeclaration is frozen.

Run from the project root with the pinned interpreter:

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
      implementation/prospective-2027/part-2-task-3-absence/fit_probe.py
"""
from __future__ import annotations

import collections
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TASK4 = ROOT / "implementation/prospective-2027/part-2-task-4"
MANIFEST = ROOT / "implementation/evaluation-run-20261230/online-role-updates/case-manifest"
OUT = Path(__file__).resolve().parent / "fit-probe.json"

SMOOTH = 0.5
MIN_PRIOR_GAMES = 5
TRAILING_GAMES = 10
ROLE_BINS = (("low", 20.0), ("mid", 28.0))
CONTROL_SHRINK_K = 20.0
MIN_CELL_EFFECTIVE_OUTCOMES = 5.0
MIN_POOLED_EFFECTIVE_OUTCOMES = 30.0
K_GRID = (0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0)
FOLD_SPLIT_DATE = "2026-03-24"
FIELD_INDEX = {f: i for i, f in enumerate((
    "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "ast",
    "stl", "blk", "tov", "pf", "tf", "ff", "pts"))}


def role_bin(minutes):
    if minutes is None:
        return None
    if minutes < 20.0:
        return "low"
    if minutes < 28.0:
        return "mid"
    return "high"


def load_manifest():
    by_player = collections.defaultdict(list)
    by_game = collections.defaultdict(dict)
    with gzip.open(MANIFEST / "outcomes.jsonl.gz", "rt") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("playedVerified"):
                by_player[row["playerId"]].append(row)
            by_game[(row["targetDate"], row["gameId"])][row["playerId"]] = row
    episodes = []
    with gzip.open(MANIFEST / "episodes.jsonl.gz", "rt") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("recordType") == "absenceEpisode":
                episodes.append(row)
    ep_by_game = collections.defaultdict(list)
    for episode in episodes:
        for game_id in episode["runGameIds"]:
            ep_by_game[game_id].append(episode)
    return by_player, by_game, episodes, ep_by_game


def trailing(by_player, player_id, origin_day, n=TRAILING_GAMES):
    rows = [
        row for row in by_player.get(player_id, [])
        if row["targetDate"] < origin_day
        and row.get("positiveMinutes")
        and row.get("minutes")
        and float(row["minutes"]) > 0
    ]
    rows.sort(key=lambda row: (row["targetDate"], row["gameId"]))
    last = rows[-n:]
    if not last:
        return 0, None
    return len(last), float(sum(float(row["minutes"]) for row in last) / len(last))


def select_absence(by_player, by_game, ep_by_game, case):
    """Origin-known absent teammate selection for one case (fit-only probe)."""
    origin_day = case["origin"][:10]
    game_id = case["gameId"]
    team = str(case["team"])
    recipient = case["playerId"]
    outcome_rows = by_game.get((case["targetDate"], game_id), {})
    seen = set()
    absent = []
    audit = collections.Counter()
    for episode in ep_by_game.get(game_id, []):
        player_id = episode["playerId"]
        if player_id == recipient:
            audit["recipientEpisodeExcluded"] += 1
            continue
        if str(episode["team"]) != team:
            audit["otherTeamEpisodeExcluded"] += 1
            continue
        if player_id in seen:
            audit["duplicateEpisodeExcluded"] += 1
            continue
        seen.add(player_id)
        if episode["firstMissedDate"] > origin_day:
            audit["lateReportExcluded"] += 1
            continue
        outcome = outcome_rows.get(player_id)
        if (outcome is not None and outcome.get("playedVerified")
                and float(outcome.get("minutes") or 0.0) > 0):
            audit["returnedParticipantExcluded"] += 1
            continue
        if (outcome is not None and outcome.get("team")
                and str(outcome["team"]) != team):
            audit["teamChangeExcluded"] += 1
            continue
        prior_games, prior_minutes = trailing(by_player, player_id, origin_day)
        if prior_games < MIN_PRIOR_GAMES or prior_minutes is None:
            role = None
        else:
            role = role_bin(prior_minutes)
        absent.append({
            "playerId": player_id,
            "role": role,
            "priorGames": prior_games,
            "priorMinutes": prior_minutes,
            "episodeId": episode["episodeId"],
        })
    return absent, audit


def cell_weights(absent):
    known = [item for item in absent if item["role"]]
    if not known:
        return {}, 0.0, 0.0
    total = sum(item["priorMinutes"] for item in known)
    shares = collections.defaultdict(float)
    for item in known:
        shares[item["role"]] += item["priorMinutes"] / total
    return dict(shares), total, sum(
        1 for item in absent if not item["role"])


def weighted_mean(values, weights):
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    total = float(weights.sum())
    if total <= 0:
        return 0.0
    return float((values * weights).sum() / total)


def fit_parameters(records, k_by_key):
    """Fit control means, raw share-weighted cells and shrinkage on records.

    ``k_by_key`` maps each outcome key to its shrinkage constant; a scalar is
    broadcast to all three outcomes.
    """
    if not isinstance(k_by_key, dict):
        k_by_key = {key: float(k_by_key) for key in ("y_min", "y_fga", "y_ast")}
    controls = [r for r in records if r["group"] == "control"]
    adjusted = [r for r in records if r["group"] == "adjusted"
                and r["shares"]]
    if not controls or not adjusted:
        return None
    keys = ("y_min", "y_fga", "y_ast")
    c_pool = {
        key: weighted_mean([r[key] for r in controls],
                           [r["w"] for r in controls])
        for key in keys
    }
    c_role = {role: {} for role in ("low", "mid", "high")}
    for role in ("low", "mid", "high"):
        rows = [r for r in controls if r["recipientRole"] == role]
        for key in keys:
            if rows:
                w_sum = float(sum(r["w"] for r in rows))
                raw_value = weighted_mean([r[key] for r in rows],
                                          [r["w"] for r in rows])
                c_role[role][key] = (
                    w_sum * raw_value + CONTROL_SHRINK_K * c_pool[key]
                ) / (w_sum + CONTROL_SHRINK_K)
            else:
                c_role[role][key] = c_pool[key]
    params = {"controlPooled": c_pool, "controlByRole": c_role,
              "pooled": {}, "raw": {key: {} for key in keys},
              "effective": {key: {} for key in keys},
              "k": {key: float(k_by_key[key]) for key in keys}}
    for key in keys:
        z = [r[key] - c_role[r["recipientRole"]][key] for r in adjusted]
        w = [r["w"] for r in adjusted]
        pooled = weighted_mean(z, w)
        params["pooled"][key] = pooled
        for role in ("low", "mid", "high"):
            rows = [r for r in adjusted if r["recipientRole"] == role]
            if not rows:
                for absent_role in ("low", "mid", "high"):
                    params["raw"][key].setdefault(role, {})[absent_role] = pooled
                    params["effective"][key].setdefault(role, {})[absent_role] = 0.0
                continue
            design = np.array([[r["shares"].get(a, 0.0) for a in
                                ("low", "mid", "high")] for r in rows])
            target = np.array([r[key] - c_role[role][key] for r in rows])
            weights = np.array([r["w"] for r in rows])
            gram = design.T @ (design * weights[:, None])
            rhs = design.T @ (target * weights)
            try:
                raw_vec = np.linalg.solve(gram + 1e-9 * np.eye(3), rhs)
            except np.linalg.LinAlgError:
                raw_vec = np.linalg.lstsq(design * np.sqrt(weights)[:, None],
                                          target * np.sqrt(weights), rcond=None)[0]
            n_eff = weights @ design
            for j, absent_role in enumerate(("low", "mid", "high")):
                n = float(n_eff[j])
                params["effective"][key].setdefault(role, {})[absent_role] = n
                if n < MIN_CELL_EFFECTIVE_OUTCOMES:
                    raw_value = pooled
                else:
                    raw_value = float(raw_vec[j])
                params["raw"][key].setdefault(role, {})[absent_role] = raw_value
    return params


def shrunk_effect(params, recipient_role, shares, key):
    rule = params["k"][key]
    pooled = params["pooled"][key]
    value = 0.0
    for absent_role, share in shares.items():
        raw = params["raw"][key].get(recipient_role, {}).get(absent_role, pooled)
        n_eff = params["effective"][key].get(recipient_role, {}).get(absent_role, 0.0)
        cell = ((n_eff * raw + rule * pooled) / (n_eff + rule)) if n_eff + rule > 0 else pooled
        value += share * cell
    return value


def main():
    by_player, by_game, episodes, ep_by_game = load_manifest()
    cases = [json.loads(line) for line in open(TASK4 / "fit/cases.jsonl")]
    npz = np.load(TASK4 / "fit/base.npz")
    counts = npz["counts"]
    line_minutes = npz["lineMinutes"].astype(np.float64)
    usable = npz["usable"]

    records = []
    counts_audit = collections.Counter()
    for index, case in enumerate(cases):
        if case["status"] != "usable" or not usable[index]:
            counts_audit["unusableCases"] += 1
            continue
        outcome = by_game[(case["targetDate"], case["gameId"])].get(case["playerId"])
        if outcome is None or not outcome.get("playedVerified"):
            counts_audit["missingOutcome"] += 1
            continue
        absent, audit = select_absence(by_player, by_game, ep_by_game, case)
        for key, value in audit.items():
            counts_audit[key] += value
        recipient_role = role_bin(case.get("baseMedian"))
        if recipient_role is None:
            counts_audit["fallbackRecipientRoleUnknown"] += 1
            continue
        shares, total_minutes, unknown_count = cell_weights(absent)
        if not absent:
            group = "control"
        elif not shares:
            group = "fallbackNoKnownRole"
        else:
            group = "adjusted"
            if unknown_count:
                counts_audit["adjustedWithPartialUnknownRole"] += 1
        m0 = float(line_minutes[index].mean())
        fga0 = float(counts[index, :, FIELD_INDEX["fga"]].mean())
        ast0 = float(counts[index, :, FIELD_INDEX["ast"]].mean())
        actual_minutes = float(case["actualMinutes"])
        box = outcome["boxScore"]
        actual_fga = float(box["fga"])
        actual_ast = float(box["ast"])
        y_min = float(np.log((actual_minutes + SMOOTH) / (m0 + SMOOTH)))
        y_fga = float(np.log((actual_fga + SMOOTH) / (fga0 + SMOOTH))
                      - np.log((actual_minutes + SMOOTH) / (m0 + SMOOTH)))
        y_ast = float(np.log((actual_ast + SMOOTH) / (ast0 + SMOOTH))
                      - np.log((actual_minutes + SMOOTH) / (m0 + SMOOTH)))
        records.append({
            "caseKey": case["caseKey"],
            "outcomeId": f"{case['targetDate']}|{case['gameId']}|{case['playerId']}",
            "targetDate": case["targetDate"],
            "isoWeek": datetime.fromisoformat(case["targetDate"]).date().isocalendar(),
            "team": str(case["team"]),
            "recipientRole": recipient_role,
            "absent": absent,
            "shares": shares,
            "absentMinutes": total_minutes,
            "unknownAbsentRoles": unknown_count,
            "group": group,
            "w": float(case["weight"]),
            "y_min": y_min, "y_fga": y_fga, "y_ast": y_ast,
            "m0": m0, "actualMinutes": actual_minutes,
            "fga0": fga0, "actualFga": actual_fga,
            "ast0": ast0, "actualAst": actual_ast,
        })

    cohort = collections.Counter()
    cohort["usableCases"] = len(records)
    cohort["distinctOutcomes"] = len({r["outcomeId"] for r in records})
    for r in records:
        cohort["group:" + r["group"]] += 1
        if r["group"] == "adjusted":
            cohort["adjusted:" + ("multi" if len(r["absent"]) > 1 else "single")] += 1
            cohort["adjustedAbsentRoleMix:" + "+".join(sorted(r["shares"]))] += 1
    weeks = sorted({f"{r['isoWeek'][0]}-W{r['isoWeek'][1]:02d}" for r in records})
    cohort["isoWeeks"] = weeks
    cohort["leadCounts"] = dict(collections.Counter(
        r["caseKey"].split("|")[-1].split("@")[0] for r in records))
    cohort["recipientRoles"] = dict(collections.Counter(
        r["recipientRole"] for r in records))
    cohort["absentRoleInstances"] = dict(collections.Counter(
        item["role"] or "unknown" for r in records for item in r["absent"]))

    fold_a = [r for r in records if r["targetDate"] <= FOLD_SPLIT_DATE]
    fold_b = [r for r in records if r["targetDate"] > FOLD_SPLIT_DATE]
    cohort["foldA"] = dict(collections.Counter(r["group"] for r in fold_a))
    cohort["foldB"] = dict(collections.Counter(r["group"] for r in fold_b))

    # In-sample fit with the largest k for inspection, then OOF selection.
    oof_table = {}
    for key in ("y_min", "y_fga", "y_ast"):
        rows = []
        for k in K_GRID:
            total = 0.0
            weight_total = 0.0
            for train, test in ((fold_a, fold_b), (fold_b, fold_a)):
                params = fit_parameters(train, k)
                if params is None:
                    continue
                for r in test:
                    if r["group"] != "adjusted" or not r["shares"]:
                        continue
                    pred = shrunk_effect(params, r["recipientRole"], r["shares"], key)
                    target = r[key] - params["controlByRole"][r["recipientRole"]][key]
                    total += r["w"] * (target - pred) ** 2
                    weight_total += r["w"]
            rows.append({"k": k, "oofWeightedMse": total / weight_total if weight_total else None})
        best = min(rows, key=lambda row: (row["oofWeightedMse"], row["k"]))
        oof_table[key] = {"table": rows, "selectedK": best["k"],
                          "selectedOofWeightedMse": best["oofWeightedMse"]}

    selected = {key: oof_table[key]["selectedK"]
                for key in ("y_min", "y_fga", "y_ast")}
    full_params = fit_parameters(records, selected)

    def describe(key):
        return {
            "selectedK": selected[key],
            "controlPooled": full_params["controlPooled"][key],
            "controlByRole": {role: full_params["controlByRole"][role][key]
                              for role in ("low", "mid", "high")},
            "pooledEffect": full_params["pooled"][key],
            "rawCell": {role: full_params["raw"][key][role]
                        for role in ("low", "mid", "high")},
            "effectiveCells": {role: full_params["effective"][key][role]
                               for role in ("low", "mid", "high")},
            "shrunkCell": {
                role: {
                    absent_role: (
                        (full_params["effective"][key][role][absent_role]
                         * full_params["raw"][key][role][absent_role]
                         + selected[key] * full_params["pooled"][key])
                        / (full_params["effective"][key][role][absent_role]
                           + selected[key])
                    )
                    for absent_role in ("low", "mid", "high")
                }
                for role in ("low", "mid", "high")
            },
        }

    result = {
        "schemaVersion": "part-2-task-3-absence-fit-probe-1",
        "generatedAtUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evidenceRole": "retrospective_diagnostic_fit_only",
        "input": "implementation/prospective-2027/part-2-task-4/fit",
        "constants": {
            "smooth": SMOOTH, "trailingGames": TRAILING_GAMES,
            "minPriorGames": MIN_PRIOR_GAMES,
            "roleBinEdges": {"low": "<20", "mid": "20-28", "high": ">=28"},
            "controlShrinkK": CONTROL_SHRINK_K,
            "minCellEffectiveOutcomes": MIN_CELL_EFFECTIVE_OUTCOMES,
            "minPooledEffectiveOutcomes": MIN_POOLED_EFFECTIVE_OUTCOMES,
            "kGrid": list(K_GRID), "foldSplitDate": FOLD_SPLIT_DATE,
        },
        "cohort": dict(cohort),
        "audit": dict(counts_audit),
        "oof": oof_table,
        "fit": {key: describe(key) for key in ("y_min", "y_fga", "y_ast")},
        "sanity": {
            "adjustedCaseMeanShares": {
                role: float(np.mean([r["shares"].get(role, 0.0) for r in records
                                     if r["group"] == "adjusted"]))
                for role in ("low", "mid", "high")
            },
        },
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
