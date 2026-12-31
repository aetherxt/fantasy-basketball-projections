#!/usr/bin/env python3
"""Bounded retained-evidence diagnostic for the Part I.2 role-episode grader.

Runs from the project root:

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
      implementation/prospective-2027/part-1-task-2/run_episode_diagnostic.py

Reads only the frozen Task 2 evidence (case labels, outcomes manifest, merged
predictions, scorecard) and writes compact audit artifacts under
``implementation/prospective-2027/part-1-task-2/``:

* episode-metrics.json  -- parity, denominators, per-block/per-arm metrics,
                          sensitivities, hashes and commands;
* episode-tables.md     -- human-readable tables generated from the same data;
* episode-alerts.jsonl.gz   -- one row per episode x arm alert table;
* episode-labels.jsonl.gz   -- one follow-up persistence label per episode.

The retained evidence is retrospective, non-authoritative, and used only to
reproduce the original next-game metric and describe the separate
sustained-expansion endpoint; no activation claim follows from it.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from model import episode_grade as eg  # noqa: E402
from model import ml_features as mf  # noqa: E402
from model import ml_replay as mr  # noqa: E402
from model import model as mm  # noqa: E402

BLOCKS = ("development", "confirmation", "final_validation", "diagnostic_repeat")
BLOCK_WINDOWS = {
    "development": ("2025-11-22", "2026-01-15"),
    "confirmation": ("2026-01-16", "2026-04-15"),
    "final_validation": ("2026-10-21", "2026-12-15"),
    "diagnostic_repeat": ("2026-12-16", "2026-12-28"),
    "warmup": ("2025-10-21", "2025-11-21"),
}
CONTROL_EVENT_TYPES = (
    "oneGameSpike",
    "overtimeTrigger",
    "hotShootingTrigger",
    "teammateAbsenceOpening",
)
EXPECTED_ARMS = (
    "hmm_current",
    "hmm_role_off",
    "hmm_dispersion",
    "recent_workload",
    "pooled_fixed",
    "online_update",
)
CASE_LEVEL_COHORTS = (
    "roleExpansion",
    "oneGameSpike",
    "overtimeTrigger",
    "hotShootingTrigger",
    "teammateAbsenceOpening",
    "stableRole",
    "allEligible",
)

DEFAULT_CASE_LABELS = (
    "implementation/evaluation-run-20261230/online-role-updates/scorecard/case-labels.jsonl.gz"
)
DEFAULT_OUTCOMES = (
    "implementation/evaluation-run-20261230/online-role-updates/case-manifest/outcomes.jsonl.gz"
)
DEFAULT_EPISODES = (
    "implementation/evaluation-run-20261230/online-role-updates/case-manifest/episodes.jsonl.gz"
)
DEFAULT_PREDICTIONS = (
    "data/eval/20261230/online-role-updates/predictions/predictions-merged.npz"
)
DEFAULT_SCORECARD = (
    "implementation/evaluation-run-20261230/online-role-updates/scorecard/scorecard.json"
)
DEFAULT_OUTPUT = "implementation/prospective-2027/part-1-task-2"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def block_for(day_text: str) -> str:
    day = str(day_text)[:10]
    for block, (start, end) in BLOCK_WINDOWS.items():
        if start <= day <= end:
            return block
    return ""


def season_year(day_text: str) -> str:
    year = int(str(day_text)[:4])
    month = int(str(day_text)[5:7])
    return str(year if month >= 9 else year - 1)


def read_jsonl_gz(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return _jsonable(float(value))
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def write_jsonl_gz(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            for row in rows:
                gz.write(
                    (json.dumps(_jsonable(row), sort_keys=True) + "\n").encode("utf-8")
                )


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def fmt(value, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def pct(value, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{100.0 * value:.{digits}f}%"


def load_case_labels(path: Path) -> list[dict]:
    return list(read_jsonl_gz(path))


def load_outcome_labels(path: Path) -> tuple[list[dict], dict]:
    """Build grading-only outcome labels from the frozen outcomes manifest.

    State classification mirrors the original Task 2 grader: authoritative
    played iff ``score_outcome`` is numeric and minutes are present; provisional
    played iff the appearance is verified played but authoritative scoring is
    unavailable (unverified discipline evidence); verified DNP otherwise.
    FPTS is the reported box-score FPTS (identical to the authoritative score
    for all authoritative rows; a clearly labelled descriptive proxy for
    provisional rows where only discipline evidence is pending).
    """
    rows: list[dict] = []
    states = Counter()
    box_mismatch = 0
    for outcome in read_jsonl_gz(path):
        authoritative = mf.score_outcome(outcome, mr.PRIMARY_WEIGHTS)
        minutes = outcome.get("minutes")
        box = outcome.get("boxScore") or {}
        box_fpts = mm.score(box, mr.PRIMARY_WEIGHTS) if box else None
        if authoritative is not None and minutes is not None:
            state = "authoritative_played"
            if box_fpts is None or abs(float(authoritative) - float(box_fpts)) > 1e-9:
                box_mismatch += 1
            fpts = float(authoritative)
        elif outcome.get("resultState") == "verified_dnp":
            state = "verified_dnp"
            fpts = None
        elif outcome.get("resultState") == "verified_played":
            state = "provisional_played"
            fpts = float(box_fpts) if box_fpts is not None else None
        else:
            state = "missing"
            fpts = None
        fga = box.get("fga")
        fta = box.get("fta")
        ast = box.get("ast")
        opportunity = None
        if fga is not None and fta is not None and ast is not None:
            opportunity = float(fga + 0.44 * fta + ast)
        states[state] += 1
        rows.append(
            {
                "outcomeId": str(outcome.get("outcomeId")),
                "playerId": str(outcome.get("playerId")),
                "gameId": str(outcome.get("gameId")),
                "targetDate": str(outcome.get("targetDate")),
                "season": str(outcome.get("season") or season_year(outcome["targetDate"])),
                "state": state,
                "minutes": float(minutes) if minutes is not None else None,
                "opportunities": opportunity,
                "fpts": fpts,
                "labelRevisionId": str(outcome.get("outcomeVersion") or "base"),
                "labelKnownFrom": outcome.get("revisionKnownFrom"),
            }
        )
    info = {
        "outcomeRows": len(rows),
        "stateCounts": dict(sorted(states.items())),
        "authoritativeBoxFptsMismatches": box_mismatch,
        "fptsNote": (
            "FPTS uses reported box-score scoring; identical to authoritative "
            "score for all authoritative rows, descriptive proxy for provisional "
            "rows pending discipline evidence; not used by the primary binary "
            "sustained criterion."
        ),
    }
    return rows, info


def load_forecasts(
    path: Path, arms: tuple[str, ...], case_ids: list[str]
) -> tuple[dict[str, dict[str, dict]], dict]:
    """Summarise the merged predictions npz into per-arm case forecasts."""
    started = time.time()
    forecast_map: dict[str, dict[str, dict]] = {}
    arm_stats: dict[str, dict] = {}
    unavailable_tokens = eg.UNAVAILABLE_TOKENS
    with np.load(path, allow_pickle=False) as npz:
        pred_case_ids = [str(value) for value in npz["caseIds"]]
        if pred_case_ids != case_ids:
            raise RuntimeError("predictions caseIds order does not match cache")
        for arm in arms:
            minutes_draws = np.asarray(npz[f"{arm}_minutesDraws"], dtype=np.float64)
            minutes_finite = np.all(np.isfinite(minutes_draws), axis=1)
            minutes_median = np.median(minutes_draws, axis=1)
            del minutes_draws
            score_draws = np.asarray(npz[f"{arm}_scoreDraws"], dtype=np.float64)
            score_finite = np.all(np.isfinite(score_draws), axis=1)
            del score_draws
            present = np.asarray(npz[f"{arm}_present"], dtype=bool)
            status = np.asarray(npz[f"{arm}_status"]).astype(str)
            basis = np.asarray(npz[f"{arm}_forecastBasis"]).astype(str)
            text = np.array(
                [f"{s} {b}".casefold() for s, b in zip(status, basis)], dtype=object
            )
            fallback = np.array(["fallback" in value for value in text], dtype=bool)
            unavailable = np.array(
                [any(token in value for token in unavailable_tokens) for value in text],
                dtype=bool,
            )
            usable = present & minutes_finite & score_finite & ~fallback & ~unavailable
            fga = np.asarray(npz[f"{arm}_fgaMean"], dtype=np.float64)
            fta = np.asarray(npz[f"{arm}_ftaMean"], dtype=np.float64)
            ast = np.asarray(npz[f"{arm}_astMean"], dtype=np.float64)
            opportunity = fga + 0.44 * fta + ast
            records: dict[str, dict] = {}
            for index, case_id in enumerate(pred_case_ids):
                is_usable = bool(usable[index])
                records[case_id] = {
                    "usable": is_usable,
                    "minutesMedian": (
                        float(minutes_median[index]) if is_usable else None
                    ),
                    "meanOpportunity": (
                        float(opportunity[index]) if is_usable else None
                    ),
                }
            forecast_map[arm] = records
            arm_stats[arm] = {
                "rows": len(pred_case_ids),
                "present": int(present.sum()),
                "usable": int(usable.sum()),
                "fallback": int(fallback.sum()),
                "unavailable": int(unavailable.sum()),
                "invalidDraws": int((present & ~(minutes_finite & score_finite)).sum()),
            }
            print(
                f"[diag] summaries {arm}: usable={int(usable.sum())} "
                f"present={int(present.sum())} ({time.time() - started:.1f}s)",
                flush=True,
            )
    return forecast_map, {"arms": arm_stats, "elapsedSeconds": time.time() - started}


def compare_case_level(ours: dict, scorecard: dict) -> dict:
    expected = scorecard["falseBreakout"]["byBlock"]
    int_keys = (
        "eligibleCases",
        "usableCases",
        "upwardRevisionCases",
        "falseBreakoutCases",
        "minutesUpwardCases",
        "opportunityUpwardCases",
        "minutesBreakoutCases",
        "opportunityBreakoutCases",
    )
    float_keys = (
        "eligibleWeightSum",
        "usableWeightSum",
        "upwardRevisionWeightSum",
        "falseBreakoutWeightSum",
    )
    rate_keys = (
        "upwardRevisionRateAmongUsable",
        "falseBreakoutRateAmongUpward",
        "falseBreakoutRateAmongUsable",
        "falseBreakoutRatePerEligible",
        "unweightedUpwardRevisionRateAmongUsable",
        "unweightedFalseBreakoutRateAmongUpward",
        "unweightedFalseBreakoutRatePerEligible",
    )
    checks = 0
    int_mismatches: list[dict] = []
    weight_mismatches: list[dict] = []
    rate_mismatches: list[dict] = []
    max_rate_diff = 0.0
    for block in BLOCKS:
        for cohort in CASE_LEVEL_COHORTS:
            subsets = ["all"] if cohort == "roleExpansion" else ["all", "noRoleChange"]
            for subset in subsets:
                for arm in EXPECTED_ARMS:
                    checks += 1
                    exp = expected[block]["caseLevel"][cohort]["primaryLead"][subset]["arms"][arm]
                    got = ours["byBlock"][block]["caseLevel"][cohort]["primaryLead"][subset]["arms"][arm]
                    for key in int_keys:
                        if int(got[key]) != int(exp[key]):
                            int_mismatches.append(
                                {"block": block, "cohort": cohort, "subset": subset,
                                 "arm": arm, "field": key,
                                 "recomputed": int(got[key]), "scorecard": int(exp[key])}
                            )
                    for key in float_keys:
                        if abs(float(got[key]) - float(exp[key])) > 1e-9:
                            weight_mismatches.append(
                                {"block": block, "cohort": cohort, "subset": subset,
                                 "arm": arm, "field": key,
                                 "recomputed": got[key], "scorecard": exp[key]}
                            )
                    for key in rate_keys:
                        a, b = got[key], exp[key]
                        if a is None and b is None:
                            continue
                        if a is None or b is None:
                            rate_mismatches.append(
                                {"block": block, "cohort": cohort, "subset": subset,
                                 "arm": arm, "field": key,
                                 "recomputed": a, "scorecard": b}
                            )
                            continue
                        diff = abs(float(a) - float(b))
                        max_rate_diff = max(max_rate_diff, diff)
                        if diff > 1e-12:
                            rate_mismatches.append(
                                {"block": block, "cohort": cohort, "subset": subset,
                                 "arm": arm, "field": key,
                                 "recomputed": a, "scorecard": b, "absDiff": diff}
                            )
    return {
        "scope": (
            "All 4 Task 2 blocks x (roleExpansion + 4 control groups + stableRole + "
            "allEligible) x (all + noRoleChange where applicable) x 6 arms on the "
            "primary 1-day lead; development block has no retained prediction rows "
            "(usable=0 in scorecard) and matches on eligible counts and zero usable/"
            "upward/false counts."
        ),
        "cohortSubsetArms": checks,
        "integerFieldsCompared": len(int_keys),
        "integerMismatches": len(int_mismatches),
        "weightSumMismatches": len(weight_mismatches),
        "rateFieldsCompared": len(rate_keys),
        "rateMismatches": len(rate_mismatches),
        "maxAbsRateDifference": max_rate_diff,
        "exactMatch": not (int_mismatches or weight_mismatches or rate_mismatches),
        "examples": (int_mismatches + weight_mismatches + rate_mismatches)[:10],
    }


def compare_early_response(ours: dict, scorecard: dict) -> dict:
    expected = scorecard["earlyResponse"]["byBlock"]
    int_keys = (
        "episodesDefined",
        "episodesWithUsableForecast",
        "episodesMissingBaseline",
        "metWithin5",
        "censoredByH5",
        "censoredInsufficientForecasts",
    )
    float_keys = (
        "metWithin5Rate",
        "metWithin5RateAmongCompleteEpisodes",
        "medianUpdatesToCriterion",
        "medianElapsedDays",
    )
    checks = 0
    mismatches: list[dict] = []
    for block in BLOCKS:
        for direction in ("expansion", "contraction"):
            for arm in EXPECTED_ARMS:
                checks += 1
                exp = expected[block]["role"][direction]["arms"][arm]
                got = ours["byBlock"][block]["earlyResponse"]["role"][direction]["arms"][arm]
                for key in int_keys:
                    if int(got[key]) != int(exp[key]):
                        mismatches.append(
                            {"block": block, "direction": direction, "arm": arm,
                             "field": key, "recomputed": got[key], "scorecard": exp[key]}
                        )
                for key in float_keys:
                    a, b = got[key], exp[key]
                    if a is None and b is None:
                        continue
                    if a is None or b is None or abs(float(a) - float(b)) > 1e-12:
                        mismatches.append(
                            {"block": block, "direction": direction, "arm": arm,
                             "field": key, "recomputed": a, "scorecard": b}
                        )
                if got["updatesDistribution"] != exp["updatesDistribution"]:
                    mismatches.append(
                        {"block": block, "direction": direction, "arm": arm,
                         "field": "updatesDistribution",
                         "recomputed": got["updatesDistribution"],
                         "scorecard": exp["updatesDistribution"]}
                    )
    return {
        "scope": (
            "Role expansion + contraction early-response tables for all 4 blocks x "
            "6 arms (horizons 1..5, +2.0 movement criterion, original elapsed-days "
            "definition); development has no usable retained forecasts and matches "
            "the scorecard's zero-usable episode counts."
        ),
        "directionArmBlocks": checks,
        "mismatches": len(mismatches),
        "exactMatch": not mismatches,
        "examples": mismatches[:10],
    }


def build_event_episodes(
    primary_labels: list[dict],
    outcome_by_player: dict[str, list[dict]],
    *,
    included_blocks: tuple[str, ...],
) -> tuple[list[dict], dict]:
    """Build role, control and stable-role event episodes with frozen baselines.

    Baselines are recomputed from verified played appearances strictly before
    the trigger (prior-5 minutes, prior-8 opportunities, prior-8 FPTS) and
    cross-checked against the Task 2 frozen trigger baselines on the case
    labels.  Episodes are assigned to the block of the trigger date; episodes
    triggered outside the evaluated blocks are excluded and counted.
    """
    counter: Counter = Counter()
    verification: Counter = Counter()
    events: list[dict] = []

    def baseline_for(player: str, trigger_date: str, trigger_game: str) -> dict:
        rows = [
            row
            for row in outcome_by_player.get(player, [])
            if row["state"] in ("authoritative_played", "provisional_played")
            and row["minutes"] is not None
            and row["minutes"] > 0
        ]
        return eg.freeze_trailing_baseline(
            rows,
            trigger_date=trigger_date,
            trigger_game_id=trigger_game,
            policy=eg.DEFAULT_POLICY,
        )

    def check_baseline(
        kind: str,
        baseline: dict,
        label_minutes: float | None,
        label_opportunity: float | None,
    ) -> None:
        verification[f"{kind}_episodes"] += 1
        for name, recomputed, expected in (
            ("minutes", baseline["trailingMinutesMean"], label_minutes),
            ("opportunity", baseline["trailingOpportunityMean"], label_opportunity),
        ):
            if expected is None and recomputed is None:
                verification[f"{kind}_{name}_null_agree"] += 1
                continue
            if expected is None or recomputed is None:
                verification[f"{kind}_{name}_null_mismatch"] += 1
                continue
            diff = abs(float(recomputed) - float(expected))
            verification[f"{kind}_{name}_compared"] += 1
            if diff > 1e-9:
                verification[f"{kind}_{name}_mismatch"] += 1
            else:
                verification[f"{kind}_{name}_match"] += 1

    # ---- role episodes: canonical key = labels' roleEpisodeKey (player|date|direction)
    role_groups: dict[str, list[dict]] = defaultdict(list)
    for row in primary_labels:
        if row.get("roleChange") and row.get("roleEpisodeKey"):
            role_groups[str(row["roleEpisodeKey"])].append(row)
    for key in sorted(role_groups):
        rows = role_groups[key]
        first = rows[0]
        trigger_date = str(first["roleTriggerDate"])
        trigger_game = str(first["roleTriggerGameId"])
        direction = str(first["roleDirection"])
        player = str(first["playerId"])
        trigger_block = block_for(trigger_date) or "warmup/other"
        counter[f"role_{direction}_triggerBlock_{trigger_block}"] += 1
        if trigger_block not in included_blocks:
            counter["role_excluded_triggerBlock"] += 1
            counter[
                f"{'roleExpansion' if direction == 'expansion' else 'roleContraction'}"
                "_excluded_triggerBlock"
            ] += 1
            continue
        baseline = baseline_for(player, trigger_date, trigger_game)
        check_baseline(
            "role",
            baseline,
            first.get("roleTrailingMinutesMean"),
            first.get("roleTrailingOpportunityMean"),
        )
        events.append(
            {
                "episodeKey": key,
                "eventType": "roleExpansion" if direction == "expansion" else "roleContraction",
                "playerId": player,
                "triggerDate": trigger_date,
                "triggerGameId": trigger_game,
                "direction": direction,
                "triggerTypes": list(first.get("roleTriggerTypes") or []),
                "triggerVerified": True,
                "triggerKnownAt": None,
                "trailingMinutesMean": baseline["trailingMinutesMean"],
                "trailingOpportunityMean": baseline["trailingOpportunityMean"],
                "trailingFptsMean": baseline["trailingFptsMean"],
                "block": trigger_block,
                "season": season_year(trigger_date),
            }
        )

    # ---- control events: group primary flagged cases by (player, trigger game)
    for event_type in CONTROL_EVENT_TYPES:
        groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
        for row in primary_labels:
            if not row.get(event_type):
                continue
            trigger_date = row.get("controlTriggerDate")
            trigger_game = row.get("controlTriggerGameId")
            if not trigger_date or not trigger_game:
                continue
            groups[(str(row["playerId"]), str(trigger_date), str(trigger_game))].append(row)
        for (player, trigger_date, trigger_game), rows in sorted(groups.items()):
            trigger_block = block_for(trigger_date) or "warmup/other"
            counter[f"{event_type}_triggerBlock_{trigger_block}"] += 1
            if trigger_block not in included_blocks:
                counter[f"{event_type}_excluded_triggerBlock"] += 1
                continue
            baseline = baseline_for(player, trigger_date, trigger_game)
            first = rows[0]
            check_baseline(
                event_type,
                baseline,
                first.get("controlTrailingMinutesMean"),
                first.get("controlTrailingOpportunityMean"),
            )
            key = f"{event_type}|{player}|{trigger_date}|{trigger_game}"
            events.append(
                {
                    "episodeKey": key,
                    "eventType": event_type,
                    "playerId": player,
                    "triggerDate": trigger_date,
                    "triggerGameId": trigger_game,
                    "direction": "expansion",
                    "triggerTypes": [event_type],
                    "triggerVerified": True,
                    "triggerKnownAt": None,
                    "trailingMinutesMean": baseline["trailingMinutesMean"],
                    "trailingOpportunityMean": baseline["trailingOpportunityMean"],
                    "trailingFptsMean": baseline["trailingFptsMean"],
                    "block": trigger_block,
                    "season": season_year(trigger_date),
                }
            )

    # ---- stable-role events: stableRole cases with no control flag; trigger =
    # the most recent completed played game at origin (pseudo-event for a
    # no-change baseline).  Grouped by (player, last-played game).
    stable_groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in primary_labels:
        if not row.get("stableRole"):
            continue
        if any(row.get(event_type) for event_type in CONTROL_EVENT_TYPES):
            continue
        trigger_date = row.get("controlTriggerDate")
        trigger_game = row.get("controlTriggerGameId")
        if not trigger_date or not trigger_game:
            continue
        stable_groups[(str(row["playerId"]), str(trigger_date), str(trigger_game))].append(row)
    for (player, trigger_date, trigger_game), rows in sorted(stable_groups.items()):
        trigger_block = block_for(trigger_date) or "warmup/other"
        counter[f"stableRole_triggerBlock_{trigger_block}"] += 1
        if trigger_block not in included_blocks:
            counter["stableRole_excluded_triggerBlock"] += 1
            continue
        baseline = baseline_for(player, trigger_date, trigger_game)
        first = rows[0]
        check_baseline(
            "stableRole",
            baseline,
            first.get("controlTrailingMinutesMean"),
            first.get("controlTrailingOpportunityMean"),
        )
        key = f"stableRole|{player}|{trigger_date}|{trigger_game}"
        events.append(
            {
                "episodeKey": key,
                "eventType": "stableRole",
                "playerId": player,
                "triggerDate": trigger_date,
                "triggerGameId": trigger_game,
                "direction": "expansion",
                "triggerTypes": [],
                "triggerVerified": True,
                "triggerKnownAt": None,
                "trailingMinutesMean": baseline["trailingMinutesMean"],
                "trailingOpportunityMean": baseline["trailingOpportunityMean"],
                "trailingFptsMean": baseline["trailingFptsMean"],
                "block": trigger_block,
                "season": season_year(trigger_date),
            }
        )

    events.sort(key=lambda row: (row["block"], row["eventType"], row["episodeKey"]))
    return events, {
        "counts": dict(sorted(counter.items())),
        "baselineVerification": dict(sorted(verification.items())),
    }


def sensitivity_summary(
    alerts: list[dict],
    outcomes: list[dict],
    episodes: list[dict],
    policy: eg.EpisodePolicy,
    event_types: tuple[str, ...],
) -> dict:
    metrics = eg.grade_episode_alerts(
        alerts, outcomes, episodes=episodes, policy=policy, event_types=event_types
    )
    out: dict[str, dict] = {}
    for block in sorted(metrics["byBlock"]) + ["allBlocks"]:
        group = metrics["allBlocks"] if block == "allBlocks" else metrics["byBlock"][block]
        out[block] = {}
        for event_type in event_types:
            if event_type not in group:
                continue
            entry = group[event_type]
            arms_out = {}
            for arm, arm_metrics in entry["arms"].items():
                arms_out[arm] = {
                    "alerts": arm_metrics["alerts"]["alerts"],
                    "alertsEvaluable": arm_metrics["alerts"]["alertsWithEvaluableFollowup"],
                    "alertsCensored": arm_metrics["alerts"]["alertsOnCensoredFollowup"],
                    "falseAlerts": arm_metrics["falseAlerts"]["falseAlerts"],
                    "falseAlertRateAmongEvaluableAlerts": arm_metrics["falseAlerts"][
                        "falseAlertRateAmongEvaluableAlerts"
                    ],
                    "sustainedEpisodes": arm_metrics["sustainedDetection"]["sustainedEpisodes"],
                    "sustainedWithUsableForecast": arm_metrics["sustainedDetection"][
                        "sustainedEpisodesWithUsableForecast"
                    ],
                    "missedSustained": arm_metrics["sustainedDetection"]["missedSustained"],
                    "missedRateAmongSustained": arm_metrics["sustainedDetection"][
                        "missedRateAmongSustained"
                    ],
                    "episodesWithUsableForecast": arm_metrics["forecastCoverage"][
                        "episodesWithUsableForecast"
                    ],
                }
            out[block][event_type] = {
                "episodes": entry["episodes"]["episodes"],
                "followupObservedDistribution": entry["episodes"][
                    "followupObservedDistribution"
                ],
                "evaluable": entry["episodes"]["evaluable"],
                "sustained": entry["episodes"]["sustainedAll"]["sustained"],
                "arms": arms_out,
            }
    return {"policy": eg.policy_dict(policy), "byBlock": out}


def render_tables(payload: dict) -> str:
    lines: list[str] = []
    add = lines.append
    add("# Part I.2 role-episode grading — retained Task 2 diagnostic tables")
    add("")
    add(f"Generated {payload['generatedAtUtc']} from retained Task 2 evidence.")
    add("Retrospective, non-authoritative, diagnostic only; no activation claim.")
    add("")
    add("## Parity with frozen Task 2 scorecard")
    add("")
    parity = payload["caseLevelParity"]
    early = payload["earlyResponseParity"]
    add("| Endpoint | Checks | Mismatches | Exact match |")
    add("| --- | ---: | ---: | --- |")
    add(
        f"| Case-level false breakout (all blocks/cohorts/arms) | {parity['cohortSubsetArms']} "
        f"| {parity['integerMismatches'] + parity['weightSumMismatches'] + parity['rateMismatches']} "
        f"| {parity['exactMatch']} |"
    )
    add(
        f"| Early response role expansion/contraction | {early['directionArmBlocks']} "
        f"| {early['mismatches']} | {early['exactMatch']} |"
    )
    add("")
    add("## Cohort denominators")
    add("")
    coc = payload["cohortDenominators"]
    add("| Event / cohort | confirmation | final_validation | other/excluded |")
    add("| --- | ---: | ---: | ---: |")
    for name in ("roleExpansion", "roleContraction") + CONTROL_EVENT_TYPES + ("stableRole",):
        included = coc["episodesByBlock"].get(name, {})
        add(
            f"| {name} | {included.get('confirmation', 0)} | {included.get('final_validation', 0)} "
            f"| {coc['excluded'].get(name, 0)} |"
        )
    add("")
    add("## Episode/follow-up label denominators (primary first-targets policy)")
    add("")
    add(
        "| Event type | episodes | observed 0/1/2 | 3–4 partial | 5 complete | evaluable "
        "| censored <3 | sustained (primary) | sustained either |"
    )
    add("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    all_blocks = payload["episodeMetrics"]["allBlocks"]
    for event_type in sorted(all_blocks):
        ep = all_blocks[event_type]["episodes"]
        dist = ep["followupObservedDistribution"]
        low = dist.get("0", 0) + dist.get("1", 0) + dist.get("2", 0)
        add(
            f"| {event_type} | {ep['episodes']} | {low} | {ep['partial3to4']} | {ep['complete5']} "
            f"| {ep['evaluable']} | {ep['censoredLt3']} | {ep['sustainedAll']['sustained']} "
            f"| {ep['sustainedAll']['sustainedEither']} |"
        )
    add("")
    sc = payload.get("followupStateCounts", {})
    add(
        "Follow-up state counts across all evaluated episodes: "
        f"authoritative observed {sc.get('authoritativeObserved', 0)}, provisional observed "
        f"{sc.get('provisionalObserved', 0)}, DNP skipped {sc.get('dnpSkipped', 0)}, pending "
        f"skipped {sc.get('pendingSkipped', 0)}, missing skipped {sc.get('missingSkipped', 0)}."
    )
    add("")
    add("## Role-expansion episode metrics by block and arm")
    add("")
    for block in ("confirmation", "final_validation", "allBlocks"):
        group = (
            all_blocks["roleExpansion"]
            if block == "allBlocks"
            else payload["episodeMetrics"]["byBlock"].get(block, {}).get("roleExpansion")
        )
        if not group:
            continue
        ep = group["episodes"]
        add(f"### {block} (roleExpansion: {ep['episodes']} episodes, {ep['evaluable']} evaluable)")
        add("")
        add(
            "| Arm | usable fcst eps | alerts | evaluable alerts | false alerts | false rate "
            "(evaluable) | false rate (all alerts) | sustained eps | sustained w/ usable | "
            "missed | missed rate | median elapsed d | median target ordinal |"
        )
        add("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for arm in EXPECTED_ARMS:
            m = group["arms"][arm]
            d = m["responseDelay"]
            add(
                f"| {arm} | {m['forecastCoverage']['episodesWithUsableForecast']} "
                f"| {m['alerts']['alerts']} | {m['alerts']['alertsWithEvaluableFollowup']} "
                f"| {m['falseAlerts']['falseAlerts']} "
                f"| {pct(m['falseAlerts']['falseAlertRateAmongEvaluableAlerts'])} "
                f"| {pct(m['falseAlerts']['falseAlertRateAmongAllAlerts'])} "
                f"| {m['sustainedDetection']['sustainedEpisodes']} "
                f"| {m['sustainedDetection']['sustainedEpisodesWithUsableForecast']} "
                f"| {m['sustainedDetection']['missedSustained']} "
                f"| {pct(m['sustainedDetection']['missedRateAmongSustained'])} "
                f"| {fmt(d['elapsedDays']['median'], 1)} | {fmt(d['targetOrdinal']['median'], 1)} |"
            )
        add("")
    add("## Controls and stable-role comparison (all blocks)")
    add("")
    add(
        "| Event type | Arm | alerts | evaluable alerts | false alerts | false rate "
        "(evaluable) | false rate (either sensitivity) | sustained eps | missed | missed rate |"
    )
    add("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for event_type in CONTROL_EVENT_TYPES + ("stableRole", "roleContraction"):
        group = all_blocks.get(event_type)
        if not group:
            continue
        for arm in EXPECTED_ARMS:
            m = group["arms"][arm]
            add(
                f"| {event_type} | {arm} | {m['alerts']['alerts']} "
                f"| {m['alerts']['alertsWithEvaluableFollowup']} "
                f"| {m['falseAlerts']['falseAlerts']} "
                f"| {pct(m['falseAlerts']['falseAlertRateAmongEvaluableAlerts'])} "
                f"| {pct(m['falseAlerts']['sensitivityEitherChannel']['falseAlertRateAmongEvaluableAlerts'])} "
                f"| {m['sustainedDetection']['sustainedEpisodes']} "
                f"| {m['sustainedDetection']['missedSustained']} "
                f"| {pct(m['sustainedDetection']['missedRateAmongSustained'])} |"
            )
    add("")
    add("## Case-level original next-game metric (primary H24-equivalent lead)")
    add("")
    add(
        "Role-expansion case-level upward revision / false breakout (weighted rates identical "
        "to scorecard; unweighted counts shown):"
    )
    add("")
    add("| Block | Arm | eligible | usable | upward | false | false/upward |")
    add("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    orig = payload["originalNextGame"]["roleExpansion"]
    for block in ("confirmation", "final_validation", "diagnostic_repeat"):
        for arm in ("hmm_current", "online_update"):
            row = orig[block][arm]
            add(
                f"| {block} | {arm} | {row['eligibleCases']} | {row['usableCases']} "
                f"| {row['upwardRevisionCases']} | {row['falseBreakoutCases']} "
                f"| {pct(row['falseBreakoutRateAmongUpward'])} |"
            )
    add("")
    add("Controls (all primary-lead cases, `all` subset) false/upward per arm:")
    add("")
    add("| Cohort | Block | Arm | eligible | upward | false | false/upward |")
    add("| --- | --- | --- | ---: | ---: | ---: | ---: |")
    for cohort in ("oneGameSpike", "overtimeTrigger", "hotShootingTrigger",
                   "teammateAbsenceOpening", "stableRole", "allEligible"):
        for block in ("confirmation", "final_validation"):
            for arm in ("hmm_current", "online_update"):
                row = payload["originalNextGame"]["cohorts"][cohort][block][arm]
                add(
                    f"| {cohort} | {block} | {arm} | {row['eligibleCases']} "
                    f"| {row['upwardRevisionCases']} | {row['falseBreakoutCases']} "
                    f"| {pct(row['falseBreakoutRateAmongUpward'])} |"
                )
    add("")
    add("## Sensitivity analyses (role expansion)")
    add("")
    sens = payload["sensitivity"]
    add(
        "| Variant | Arm | alerts | evaluable alerts | false alerts | false rate "
        "(evaluable) | sustained ep | sustained w/ usable | missed | missed rate |"
    )
    add("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for variant, label in (
        ("forecastIndex", "first five role-index horizons (original eligible set)"),
        ("authoritativeFollowup", "authoritative-only follow-up (original Task 2 rule)"),
    ):
        group = (
            sens.get(variant, {})
            .get("byBlock", {})
            .get("allBlocks", {})
            .get("roleExpansion")
        )
        if not group:
            continue
        for arm in EXPECTED_ARMS:
            m = group["arms"][arm]
            add(
                f"| {label} | {arm} | {m['alerts']} | {m['alertsEvaluable']} "
                f"| {m['falseAlerts']} | {pct(m['falseAlertRateAmongEvaluableAlerts'])} "
                f"| {m['sustainedEpisodes']} | {m['sustainedWithUsableForecast']} "
                f"| {m['missedSustained']} | {pct(m['missedRateAmongSustained'])} |"
            )
    add("")
    add("## Reproduction")
    add("")
    for command in payload["commands"]:
        add(f"```sh\n{command}\n```")
    add("")
    add("## Input hashes")
    add("")
    add("| Input | SHA-256 |")
    add("| --- | --- |")
    for name, info in payload["inputs"].items():
        add(f"| {name} | `{info['sha256']}` |")
    add("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-labels", default=DEFAULT_CASE_LABELS)
    parser.add_argument("--outcomes", default=DEFAULT_OUTCOMES)
    parser.add_argument("--episodes-manifest", default=DEFAULT_EPISODES)
    parser.add_argument("--predictions", default=DEFAULT_PREDICTIONS)
    parser.add_argument("--scorecard", default=DEFAULT_SCORECARD)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--no-sensitivity", action="store_true")
    args = parser.parse_args()

    started = time.time()
    root = ROOT
    paths = {
        "caseLabels": root / args.case_labels,
        "outcomes": root / args.outcomes,
        "episodesManifest": root / args.episodes_manifest,
        "predictions": root / args.predictions,
        "scorecard": root / args.scorecard,
        "graderModule": root / "model" / "episode_grade.py",
        "diagnosticScript": Path(__file__).resolve(),
        "episodeFixture": root / "model" / "fixtures" / "part1_task2" / "episode_fixture.json",
        "caseLevelFixture": root / "model" / "fixtures" / "part1_task2" / "case_level_fixture.json",
    }
    outdir = root / args.output_dir
    outdir.mkdir(parents=True, exist_ok=True)

    print("[diag] loading case labels", flush=True)
    labels = load_case_labels(paths["caseLabels"])
    print(f"[diag] labels={len(labels)} ({time.time() - started:.1f}s)", flush=True)

    print("[diag] building outcome labels", flush=True)
    outcome_labels, outcome_info = load_outcome_labels(paths["outcomes"])
    print(f"[diag] outcomes={len(outcome_labels)} ({time.time() - started:.1f}s)", flush=True)

    npz_raw = np.load(paths["predictions"], allow_pickle=False)
    pred_case_ids = [str(value) for value in npz_raw["caseIds"]]
    npz_raw.close()
    print(f"[diag] prediction rows={len(pred_case_ids)}", flush=True)
    forecasts, forecast_info = load_forecasts(
        paths["predictions"], EXPECTED_ARMS, pred_case_ids
    )

    print("[diag] grading original next-game metric", flush=True)
    next_game = eg.grade_next_game_metric(
        labels,
        forecasts,
        blocks=list(BLOCKS),
        arms=list(EXPECTED_ARMS),
        policy=eg.DEFAULT_POLICY,
        include_early_response=True,
    )
    print(f"[diag] case-level done ({time.time() - started:.1f}s)", flush=True)
    scorecard = json.loads(paths["scorecard"].read_text(encoding="utf-8"))
    case_parity = compare_case_level(next_game, scorecard)
    early_parity = compare_early_response(next_game, scorecard)
    print(
        f"[diag] parity: case-level exact={case_parity['exactMatch']} "
        f"({case_parity['cohortSubsetArms']} checks), early exact={early_parity['exactMatch']} "
        f"({early_parity['directionArmBlocks']} checks)",
        flush=True,
    )

    primary_labels = [row for row in labels if int(row.get("leadOffsetDays", 0)) == 1]
    outcome_by_player: dict[str, list[dict]] = defaultdict(list)
    for row in outcome_labels:
        outcome_by_player[row["playerId"]].append(row)
    for rows in outcome_by_player.values():
        rows.sort(key=lambda item: (item["targetDate"], item["gameId"], item["outcomeId"]))
    episodes, episode_info = build_event_episodes(
        primary_labels,
        outcome_by_player,
        included_blocks=("confirmation", "final_validation", "diagnostic_repeat"),
    )
    print(
        f"[diag] episodes={len(episodes)} ({time.time() - started:.1f}s); "
        f"counts={episode_info['counts']}",
        flush=True,
    )

    manifest_followup: dict[tuple[str, str, str], int] = {}
    if paths["episodesManifest"].exists():
        for row in read_jsonl_gz(paths["episodesManifest"]):
            if row.get("recordType") == "roleEpisode":
                manifest_followup[
                    (str(row["playerId"]), str(row["triggerDate"]), str(row["triggerGameId"]))
                ] = int(row.get("followUpPlayedCount") or 0)
    manifest_check: Counter = Counter()

    case_rows = [
        {
            "caseId": row["caseId"],
            "playerId": row.get("playerId"),
            "targetDate": row.get("targetDate"),
            "origin": row.get("origin"),
            "originDate": row.get("originDate"),
            "leadOffsetDays": row.get("leadOffsetDays"),
            "roleForecastIndex": row.get("roleForecastIndex"),
            "block": row.get("block"),
            "season": row.get("season"),
        }
        for row in primary_labels
    ]
    print("[diag] building episode targets and alerts", flush=True)
    parent_policy = eg.DEFAULT_POLICY
    targets = eg.build_episode_targets(episodes, case_rows, policy=parent_policy)
    alerts = eg.build_alerts(
        episodes,
        targets,
        forecasts,
        policy=parent_policy,
        arms=list(EXPECTED_ARMS),
    )
    target_blocks = Counter(row.get("targetBlock") or "" for row in targets)
    print(
        f"[diag] targets={len(targets)} alerts={len(alerts)} targetBlocks={dict(target_blocks)} "
        f"({time.time() - started:.1f}s)",
        flush=True,
    )
    metrics = eg.grade_episode_alerts(
        alerts, outcome_labels, episodes=episodes, policy=parent_policy
    )
    print(f"[diag] episode metrics done ({time.time() - started:.1f}s)", flush=True)

    followup_labels = eg.label_followups(episodes, outcome_labels, policy=parent_policy)["labels"]
    for event in episodes:
        if event["eventType"] not in ("roleExpansion", "roleContraction"):
            continue
        key = (event["playerId"], event["triggerDate"], event["triggerGameId"])
        if key not in manifest_followup:
            manifest_check["missingInManifest"] += 1
            continue
        label = followup_labels[event["episodeKey"]]
        manifest_check["countCompared"] += 1
        if int(label["followupObserved"]) != int(manifest_followup[key]):
            manifest_check["countMismatches"] += 1
            if manifest_check["countMismatches"] <= 5:
                print(
                    f"[diag] follow-up count differs from manifest: {event['episodeKey']} "
                    f"ours={label['followupObserved']} manifest={manifest_followup[key]}",
                    flush=True,
                )
        else:
            manifest_check["countMatches"] += 1

    all_blocks = metrics["allBlocks"]
    state_counts: Counter = Counter()
    episodes_with_dnp = 0
    for label in followup_labels.values():
        counts = label.get("observedStateCounts") or {}
        for field in ("authoritativeObserved", "provisionalObserved", "dnpSkipped",
                      "pendingSkipped", "missingSkipped", "otherSkipped"):
            state_counts[field] += int(counts.get(field) or 0)
        if int(counts.get("dnpSkipped") or 0) > 0:
            episodes_with_dnp += 1

    episodes_by_block: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for event in episodes:
        episodes_by_block[event["eventType"]][event["block"]] += 1
    excluded: dict[str, int] = {}
    for event_type in ("roleExpansion", "roleContraction") + CONTROL_EVENT_TYPES + ("stableRole",):
        excluded[event_type] = int(
            episode_info["counts"].get(f"{event_type}_excluded_triggerBlock", 0)
        )
    cohort_denominators = {
        "episodesByBlock": {k: dict(v) for k, v in sorted(episodes_by_block.items())},
        "excluded": excluded,
        "excludedReason": (
            "Trigger date outside the confirmation/final-validation/diagnostic prediction "
            "blocks (development/warm-up triggers have no retained forecast rows; the "
            "diagnostic block has no origin-known triggers because replay rows dated "
            "2026-12-16+ are not origin-known)"
        ),
    }

    sensitivity: dict[str, dict] = {}
    if not args.no_sensitivity:
        print("[diag] sensitivity: forecast_index horizons", flush=True)
        fi_policy = parent_policy.with_overrides(horizon_mode="forecast_index")
        fi_targets = eg.build_episode_targets(episodes, case_rows, policy=fi_policy)
        fi_alerts = eg.build_alerts(
            episodes, fi_targets, forecasts, policy=fi_policy, arms=list(EXPECTED_ARMS)
        )
        sensitivity["forecastIndex"] = sensitivity_summary(
            fi_alerts, outcome_labels, episodes, fi_policy,
            ("roleExpansion", "roleContraction"),
        )
        print("[diag] sensitivity: authoritative-only follow-up", flush=True)
        auth_policy = parent_policy.with_overrides(
            followup_requires_authoritative=True
        )
        sensitivity["authoritativeFollowup"] = sensitivity_summary(
            alerts, outcome_labels, episodes, auth_policy,
            ("roleExpansion", "roleContraction"),
        )

    original_role: dict[str, dict[str, dict]] = defaultdict(dict)
    for block in ("confirmation", "final_validation", "diagnostic_repeat"):
        for arm in EXPECTED_ARMS:
            stats = next_game["byBlock"][block]["caseLevel"]["roleExpansion"][
                "primaryLead"
            ]["all"]["arms"][arm]
            original_role[block][arm] = {
                key: stats[key]
                for key in (
                    "eligibleCases",
                    "usableCases",
                    "upwardRevisionCases",
                    "falseBreakoutCases",
                    "falseBreakoutRateAmongUpward",
                    "falseBreakoutRateAmongUsable",
                    "falseBreakoutRatePerEligible",
                    "minutesUpwardCases",
                    "opportunityUpwardCases",
                    "minutesBreakoutCases",
                    "opportunityBreakoutCases",
                )
            }
    original_cohorts: dict[str, dict[str, dict]] = {}
    for cohort in (
        "oneGameSpike", "overtimeTrigger", "hotShootingTrigger",
        "teammateAbsenceOpening", "stableRole", "allEligible",
    ):
        original_cohorts[cohort] = {}
        for block in ("confirmation", "final_validation"):
            original_cohorts[cohort][block] = {}
            for arm in ("hmm_current", "online_update"):
                stats = next_game["byBlock"][block]["caseLevel"][cohort][
                    "primaryLead"
                ]["all"]["arms"][arm]
                original_cohorts[cohort][block][arm] = {
                    key: stats[key]
                    for key in (
                        "eligibleCases",
                        "usableCases",
                        "upwardRevisionCases",
                        "falseBreakoutCases",
                        "falseBreakoutRateAmongUpward",
                    )
                }

    episode_denominators = dict(metrics["labelDenominators"])
    episode_denominators.pop("effectiveRevisionIds", None)
    case_denominators = dict(next_game["labelDenominators"])
    case_denominators.pop("effectiveRevisionIds", None)
    metrics_payload = json.loads(json.dumps(_jsonable(metrics)))
    metrics_payload["labelDenominators"] = episode_denominators
    metrics_payload.pop("policy", None)
    metrics_payload.pop("schemaVersion", None)

    output_paths = {
        "episodeMetrics": outdir / "episode-metrics.json",
        "episodeTables": outdir / "episode-tables.md",
        "episodeAlerts": outdir / "episode-alerts.jsonl.gz",
        "episodeLabels": outdir / "episode-labels.jsonl.gz",
    }
    commands = [
        "PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python "
        "model/fixtures/part1_task2/build_fixtures.py",
        "PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m "
        "unittest model.test_episode_grade",
        "PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python "
        "implementation/prospective-2027/part-1-task-2/run_episode_diagnostic.py",
    ]
    inputs_payload = {
        name: {
            "path": str(path.relative_to(root)) if path.is_relative_to(root) else str(path),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for name, path in paths.items()
        if path.exists()
    }
    payload = {
        "schemaVersion": "part1-task2-episode-diagnostic-1",
        "generatedAtUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsedSeconds": time.time() - started,
        "labels": {
            "activationAllowed": False,
            "authoritative": False,
            "retrospective": True,
            "diagnosticOnly": True,
            "testOutcomesUsedForPrediction": False,
        },
        "commands": commands,
        "inputs": inputs_payload,
        "policy": {
            "primary": eg.policy_dict(parent_policy),
            "sensitivity": {
                "forecastIndex": eg.policy_dict(
                    parent_policy.with_overrides(horizon_mode="forecast_index")
                ),
                "authoritativeFollowup": eg.policy_dict(
                    parent_policy.with_overrides(followup_requires_authoritative=True)
                ),
            },
            "frozenTask2Thresholds": {
                "minutesForecastTrigger": 3.0,
                "opportunityForecastTrigger": 2.0,
                "minutesRealizedCutoff": 4.0,
                "opportunityRealizedCutoff": 2.0,
                "earlyMovementMinutes": 2.0,
                "earlyMovementOpportunity": 2.0,
                "sustainedMinutesDelta": 4.0,
                "sustainedOpportunityMultiplier": 1.15,
                "sustainedOpportunityDelta": 2.0,
                "followupWindow": 5,
                "minFollowupObserved": 3,
            },
        },
        "cohortDenominators": cohort_denominators,
        "episodeDenominatorsRaw": episode_info["counts"],
        "baselineVerification": episode_info["baselineVerification"],
        "followupStateCounts": dict(sorted(state_counts.items())),
        "episodesWithDnpSkips": episodes_with_dnp,
        "followupManifestCrossCheck": dict(sorted(manifest_check.items())),
        "outcomeLabels": outcome_info,
        "forecastSummaries": forecast_info,
        "labelDenominators": {
            "caseLabels": case_denominators,
            "forecastRows": next_game["forecastDenominators"],
            "episodeFollowup": episode_denominators,
            "outcomeLabels": outcome_info,
        },
        "caseLevelParity": case_parity,
        "earlyResponseParity": early_parity,
        "originalNextGame": {
            "roleExpansion": {k: dict(v) for k, v in original_role.items()},
            "cohorts": original_cohorts,
            "earlyResponseRole": {
                block: {
                    direction: {
                        arm: next_game["byBlock"][block]["earlyResponse"]["role"][direction][
                            "arms"
                        ][arm]
                        for arm in EXPECTED_ARMS
                    }
                    for direction in ("expansion", "contraction")
                }
                for block in ("confirmation", "final_validation", "diagnostic_repeat")
            },
        },
        "episodeMetrics": {
            "byBlock": metrics_payload["byBlock"],
            "allBlocks": metrics_payload["allBlocks"],
            "definitions": metrics["definitions"],
        },
        "sensitivity": sensitivity,
        "openIssues": [
            "Retained Task 2 predictions exclude the development block (no forecast rows); "
            "development role/control events are excluded from episode metrics and only "
            "their case-level eligible counts appear in the parity check.",
            "The replay database has no origin-known final rows dated 2026-12-16 or later "
            "(they are not origin-known before the 12-29 observation), so no role or "
            "control triggers are discovered with trigger dates inside the diagnostic "
            "block; diagnostic-block targets belong to earlier confirmation/final "
            "triggers.",
            "Cross-season episodes exist in the retained evidence: April 2026 triggers "
            "whose next eligible targets and follow-up appearances fall in the 2026-27 "
            "season (Oct-Dec 2026); they are labelled by the literal next-five-verified-"
            "played-appearances rule. The original Task 2 episode follow-up used the "
            "target-season string, and the authoritative-only follow-up sensitivity is "
            "reported for continuity.",
            "The retained case labels carry no frozen trailing FPTS baseline and no "
            "FPTS persistence threshold; the diagnostic freezes a descriptive prior-8 "
            "box-score FPTS baseline (authoritative rows exact; provisional rows pending "
            "discipline evidence) and keeps FPTS out of the binary sustained criterion.",
            "The sustained-expansion endpoint is descriptive on this retrospective "
            "evidence; no new activation threshold or candidate approval is derived.",
        ],
    }
    write_json(output_paths["episodeMetrics"], payload)
    output_paths["episodeTables"].write_text(render_tables(payload), encoding="utf-8")
    write_jsonl_gz(output_paths["episodeAlerts"], alerts)
    event_type_by_key = {e["episodeKey"]: e["eventType"] for e in episodes}
    label_rows = []
    for key in sorted(followup_labels):
        label = dict(followup_labels[key])
        label["eventType"] = event_type_by_key.get(key, "")
        label_rows.append(label)
    write_jsonl_gz(output_paths["episodeLabels"], label_rows)

    print(
        f"[diag] wrote {output_paths['episodeMetrics']} "
        f"({output_paths['episodeMetrics'].stat().st_size} bytes), "
        f"{output_paths['episodeTables']}, "
        f"{output_paths['episodeAlerts']} ({output_paths['episodeAlerts'].stat().st_size} bytes), "
        f"{output_paths['episodeLabels']} ({output_paths['episodeLabels'].stat().st_size} bytes)",
        flush=True,
    )
    print(f"[diag] total elapsed {time.time() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
