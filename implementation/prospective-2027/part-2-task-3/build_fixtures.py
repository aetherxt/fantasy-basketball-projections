#!/usr/bin/env python3
"""Build the Part II.3 audit fixtures and freeze the development hazard fit.

Outputs (all under ``model/fixtures/prospective-2027/duration/`` unless noted):

* ``hazard-params.json``     -- frozen constant/duration hazard parameters
                                fitted on development-block role episodes
                                (also written to the evidence directory);
* ``audit-cases.json``       -- four audit cases (short rotation with teammate
                                return, durable midseason increase, no teammate
                                evidence, season-end censoring) with synthetic
                                origin-known rows, future rows and realized
                                return dates that must not enter the origin;
* ``fit-episodes.json``      -- synthetic role episodes covering observed
                                reversions, window/season-end right-censoring,
                                no follow-up and verified teammate absence /
                                return for censoring and covariate tests;
* ``prior-pool.json``        -- minimal self-contained prior pool for the
                                fixed recent-workload adapter in tests;
* ``expected.json``          -- expected audit outcomes (weights, hazards,
                                no-leakage invariance, censoring counts).

Run:
    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
        model/.venv/bin/python \
        implementation/prospective-2027/part-2-task-3/build_fixtures.py
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_duration as cd  # noqa: E402
from model import online_role_eval as oe  # noqa: E402

EVIDENCE_DIR = ROOT / "implementation/prospective-2027/part-2-task-3"
FIXTURE_DIR = ROOT / "model/fixtures/prospective-2027/duration"
TEAM = "1610612701"


def _quarter(minutes: float) -> list[dict]:
    regulation = min(minutes, 48.0)
    overtime = max(0.0, minutes - 48.0)
    base = [12.0, 12.0, 12.0, 12.0]
    seconds = [
        round(regulation * share / 48.0 * 60.0, 3) for share in base
    ] + [round(overtime * 60.0, 3)]
    return [
        {"seconds": seconds[index], "attempts": [0, 0, 0], "makes": [0, 0, 0]}
        for index in range(5)
    ]


def make_row(
    player: str,
    day: str,
    game: str,
    minutes: float,
    *,
    team: str = TEAM,
    starter: bool = False,
    fga: int = 8,
    fg3a: int = 2,
    fta: int = 2,
    ast: int = 2,
    oreb: int = 1,
    dreb: int = 4,
    stl: int = 1,
    blk: int = 0,
    tov: int = 1,
) -> dict:
    """Synthetic replay-shaped played row with a verified quarter split."""
    fg3m = min(fg3a, max(0, int(round(fg3a * 0.36))))
    fgm = min(fga, max(fg3m, int(round(fga * 0.48))))
    ftm = min(fta, max(0, int(round(fta * 0.78))))
    return {
        "date": day,
        "game": game,
        "player": player,
        "team": team,
        "min": float(minutes),
        "fga": int(fga),
        "fgm": int(fgm),
        "fg3a": int(fg3a),
        "fg3m": int(fg3m),
        "fta": int(fta),
        "ftm": int(ftm),
        "oreb": int(oreb),
        "dreb": int(dreb),
        "ast": int(ast),
        "stl": int(stl),
        "blk": int(blk),
        "tov": int(tov),
        "pf": 2,
        "tf": 0,
        "ff": 0,
        "pts": 2 * (fgm - fg3m) + 3 * fg3m + ftm,
        "status": "played",
        "starter": bool(starter),
        "quarter": _quarter(float(minutes)),
    }


def _game_id(day: str, index: int) -> str:
    return "fixture" + day.replace("-", "") + f"{index:02d}"


def build_case(
    *,
    name: str,
    player: str,
    team: str,
    baseline: list[float],
    trigger_day: str,
    trigger_minutes: float,
    trigger_stats: dict,
    follow_ups: list[tuple[str, float, dict]],
    origin_day: str,
    target_day: str,
    teammate_evidence: dict,
    realized_note: str,
    target_row: dict | None = None,
    description: str,
) -> dict:
    """Assemble one audit case with origin-known rows plus future rows."""
    rows: list[dict] = []
    game_index = 1
    trigger_date = date.fromisoformat(trigger_day)
    for index, minutes in enumerate(baseline):
        day = trigger_date - timedelta(days=2 * (len(baseline) - index))
        rows.append(make_row(
            player, day.isoformat(),
            _game_id(day.isoformat(), game_index), minutes,
            team=team, fga=8, fg3a=2, fta=2, ast=2))
        game_index += 1
    rows.append(make_row(
        player, trigger_day, _game_id(trigger_day, game_index),
        trigger_minutes, team=team, **trigger_stats))
    game_index += 1
    follow_dates: list[str] = []
    for offset, (follow_day, minutes, stats) in enumerate(follow_ups):
        rows.append(make_row(
            player, follow_day, _game_id(follow_day, game_index), minutes,
            team=team, **stats))
        follow_dates.append(follow_day)
        game_index += 1
    # Realized target-game box (strictly after the origin; must be ignored).
    if target_row is not None:
        rows.append(make_row(
            player, target_day, _game_id(target_day, 90), target_row["min"],
            team=team, **{k: v for k, v in target_row.items() if k != "min"}))
    rows.sort(key=lambda row: (row["date"], row["game"]))
    origin_rows = [row for row in rows if row["date"] < origin_day]
    return {
        "name": name,
        "description": description,
        "case": {
            "season": "2026",
            "gameId": _game_id(target_day, 90),
            "playerId": player,
            "team": team,
            "targetDate": target_day,
            "origin": f"{origin_day}T12:00:00Z",
            "scheduledOriginUtc": f"{origin_day}T12:00:00+00:00",
            "scheduledTipoffUtc": f"{target_day}T23:00:00Z",
            "seed": 20261220,
            "leadOffsetDays": 1,
            "block": "fixture",
            "caseKey": f"2027|{_game_id(target_day, 90)}|{player}|fixture|R1@{origin_day}T12:00:00Z",
        },
        "originDay": origin_day,
        "triggerDate": trigger_day,
        "targetDate": target_day,
        "followUpDates": follow_dates,
        "teammateEvidence": teammate_evidence,
        "realizedFuture": {
            "note": realized_note,
            "targetGameMinutes": None if target_row is None else target_row["min"],
            "rowsAtOrAfterOrigin": [
                {"date": row["date"], "game": row["game"], "min": row["min"]}
                for row in rows if row["date"] >= origin_day
            ],
        },
        "rows": rows,
        "originKnownRows": len(origin_rows),
    }


def build_fit_episodes() -> dict:
    """Synthetic role episodes for censoring and teammate-covariate tests."""
    trigger = {
        "triggerMinutes": 30.0,
        "trailingMinutesMean": 15.0,
        "triggerOpportunity": 20.0,
        "trailingOpportunityMean": 10.0,
        "triggerOpportunityRate": 20.0 / 30.0,
    }
    shifted = {"minutes": 28.0, "opportunity": 17.0, "starter": False}
    reverted = {"minutes": 15.0, "opportunity": 10.0, "starter": False}
    contraction_trigger = {
        "triggerMinutes": 10.0,
        "trailingMinutesMean": 28.0,
        "triggerOpportunity": 5.0,
        "trailingOpportunityMean": 18.0,
        "triggerOpportunityRate": 0.5,
    }
    contraction_shifted = {"minutes": 11.0, "opportunity": 5.0, "starter": False}
    contraction_reverted = {"minutes": 27.0, "opportunity": 17.0, "starter": False}

    def episode(
        episode_id: str, direction: str, trigger_date: str,
        follow_ups: list[tuple[str, dict]], *, teammate_absent: bool = False,
        trigger_game: str | None = None,
    ) -> dict:
        return {
            "recordType": "roleEpisode",
            "episodeId": episode_id,
            "playerId": "fixture-" + episode_id,
            "season": "2026",
            "team": TEAM,
            "triggerDate": trigger_date,
            "triggerGameId": trigger_game or _game_id(trigger_date, 1),
            "triggerTypes": ["minutes_jump_up" if direction == "expansion"
                             else "minutes_jump_down"],
            "triggerType": "minutes_jump_up" if direction == "expansion"
            else "minutes_jump_down",
            "direction": direction,
            "triggerMinutes": (
                trigger["triggerMinutes"] if direction == "expansion"
                else contraction_trigger["triggerMinutes"]),
            "triggerOpportunity": (
                trigger["triggerOpportunity"] if direction == "expansion"
                else contraction_trigger["triggerOpportunity"]),
            "triggerOpportunityRate": (
                trigger["triggerOpportunityRate"] if direction == "expansion"
                else contraction_trigger["triggerOpportunityRate"]),
            "trailingMinutesMean": (
                trigger["trailingMinutesMean"] if direction == "expansion"
                else contraction_trigger["trailingMinutesMean"]),
            "trailingOpportunityMean": (
                trigger["trailingOpportunityMean"] if direction == "expansion"
                else contraction_trigger["trailingOpportunityMean"]),
            "flags": {"teammateAbsenceOpening": bool(teammate_absent)},
            "followUpPlayedGames": [
                {"date": day, "gameId": _game_id(day, 2 + index), **appearance}
                for index, (day, appearance) in enumerate(follow_ups)
            ],
            "followUpPlayedCount": len(follow_ups),
            "followUpWindow": 5,
            "followUpCensored": len(follow_ups) < 5,
            "blocks": ["development"],
            "observedForecastIndexes": [1],
            "caseCount": 1,
        }

    records = [
        # event at t=2 (expansion)
        episode("ep-event-t2", "expansion", "2025-12-01",
                [("2025-12-03", shifted), ("2025-12-05", reverted)]),
        # event at t=1 (contraction)
        episode("ep-event-t1", "contraction", "2025-12-02",
                [("2025-12-04", contraction_reverted)]),
        # right-censored at season/data end (3 shifted appearances)
        episode("ep-censored-season", "expansion", "2025-12-03",
                [("2025-12-05", shifted), ("2025-12-07", shifted),
                 ("2025-12-09", shifted)]),
        # right-censored at the five-appearance window end
        episode("ep-censored-window", "contraction", "2025-12-04",
                [("2025-12-06", contraction_shifted),
                 ("2025-12-08", contraction_shifted),
                 ("2025-12-10", contraction_shifted),
                 ("2025-12-12", contraction_shifted),
                 ("2025-12-14", contraction_shifted)]),
        # no follow-up appearance: no exposure, excluded from likelihood
        episode("ep-no-follow-up", "expansion", "2025-12-06", []),
        # teammate absent at trigger; teammate returns before t=2
        episode("ep-teammate-return", "expansion", "2025-12-07",
                [("2025-12-09", shifted), ("2025-12-11", reverted)],
                teammate_absent=True, trigger_game="fixture-teammate-trigger"),
    ]
    # Outcome rows for the teammate: prior-5 mean >= 28 minutes, DNP at the
    # trigger game, verified return on 2025-12-10 (between follow-up t=1 and
    # t=2).  Trigger game 2025-12-07; follow-ups 2025-12-09 and 2025-12-11.
    teammate_id = "fixture-teammate"
    outcomes = []
    for index, day in enumerate(
            ["2025-11-26", "2025-11-28", "2025-11-30", "2025-12-02",
             "2025-12-04"]):
        outcomes.append({
            "playerId": teammate_id, "gameId": f"fixture-tm-{index}",
            "targetDate": day, "team": TEAM, "minutes": 30.0,
            "positiveMinutes": True, "playedVerified": True,
        })
    outcomes.append({
        "playerId": teammate_id, "gameId": "fixture-teammate-trigger",
        "targetDate": "2025-12-07", "team": TEAM, "minutes": None,
        "positiveMinutes": False, "playedVerified": False,
    })
    outcomes.append({
        "playerId": teammate_id, "gameId": "fixture-tm-return",
        "targetDate": "2025-12-10", "team": TEAM, "minutes": 26.0,
        "positiveMinutes": True, "playedVerified": True,
    })
    return {
        "version": cd.AUDIT_FIXTURE_VERSION,
        "description": (
            "Synthetic role episodes for discrete-time censoring and "
            "teammate-return covariate tests; not real evidence."),
        "records": records,
        "outcomes": outcomes,
    }


def build_prior_pool() -> dict:
    """Minimal self-contained prior pool for the recent-workload adapter."""
    rows = []
    for index in range(12):
        minutes = 14.0 + (index % 4) * 2.0
        rows.append(make_row(
            f"fixture-prior-{index}", f"2025-10-{20 + index:02d}",
            f"fixture-prior-{index}", minutes, team="1610612799",
            fga=7, fg3a=2, fta=2, ast=2))
    return {
        "through": "2026-01-15",
        "version": "fixture-prior-pool-1",
        "priors": {
            "league": {
                "rates": {
                    "fga2": 0.22, "fga3": 0.055, "fta": 0.075, "ast": 0.10,
                    "oreb": 0.06, "dreb": 0.16, "stl": 0.04, "blk": 0.02,
                    "tov": 0.06, "pf": 0.09, "tf": 0.0, "ff": 0.0,
                },
                "conversion": {"fg2": 0.50, "fg3": 0.36, "ft": 0.78},
            },
        },
        "pools": {
            None: {
                "rows": rows,
                "weights": [1.0 / len(rows)] * len(rows),
                "minutesMean": 17.0,
                "minutesStd": 5.0,
                "trainingPlayers": 12,
            },
        },
    }


def main() -> int:
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 1. Freeze the development hazard fit ----------------------------
    episodes = []
    with gzip.open(cd.DEFAULT_EPISODES, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("recordType") == "roleEpisode" and \
                    "development" in (record.get("blocks") or []):
                episodes.append(record)
    outcome_index = cd.load_outcome_index()
    table = cd.build_role_episode_table(episodes)
    enriched = cd.attach_teammate_evidence(table, outcome_index)
    hazard_params = cd.select_and_fit_hazard(enriched)
    hazard_params["sources"] = {
        "episodes": {
            "path": str(cd.DEFAULT_EPISODES.relative_to(ROOT)),
            "sha256": cd.sha256_file(cd.DEFAULT_EPISODES),
        },
        "outcomes": {
            "path": str(cd.DEFAULT_OUTCOMES.relative_to(ROOT)),
            "sha256": cd.sha256_file(cd.DEFAULT_OUTCOMES),
        },
    }
    hazard_text = json.dumps(hazard_params, indent=2, sort_keys=True) + "\n"
    (EVIDENCE_DIR / "hazard-params.json").write_text(
        hazard_text, encoding="utf-8")
    (FIXTURE_DIR / "hazard-params.json").write_text(
        hazard_text, encoding="utf-8")

    # ---- 2. Audit cases ---------------------------------------------------
    baseline_stats = {"fga": 8, "fg3a": 2, "fta": 2, "ast": 2}
    expanded_stats = {"fga": 16, "fg3a": 4, "fta": 5, "ast": 5}
    shifted_stats = {"fga": 13, "fg3a": 3, "fta": 4, "ast": 4}
    durable_stats = {"fga": 14, "fg3a": 3, "fta": 4, "ast": 4}
    reverted_stats = {"fga": 7, "fg3a": 2, "fta": 2, "ast": 2}

    cases = []
    # A. Short rotation opportunity: trigger with verified high-minute teammate
    #    absent; the teammate returns before the origin; target is the next
    #    appearance (age 1).  Realized target box is 15 minutes (reverted) but
    #    must not influence the origin forecast.
    cases.append(build_case(
        name="short_rotation_teammate_return",
        player="fixture-short-rotation",
        team=TEAM,
        baseline=[16.0, 15.0, 16.0, 15.0, 16.0, 15.0, 16.0, 15.0],
        trigger_day="2026-03-24",
        trigger_minutes=32.0,
        trigger_stats=expanded_stats,
        follow_ups=[],
        origin_day="2026-03-27",
        target_day="2026-03-29",
        teammate_evidence={
            "triggerGameId": _game_id("2026-03-24", 9),
            "triggerDate": "2026-03-24",
            "absentAtTrigger": True,
            "returnedBeforeOrigin": True,
            "realizedTeammateReturnDate": "2026-03-26",
            "note": "high-minute teammate verified DNP at trigger and "
                    "verified played 2026-03-26, strictly before origin",
        },
        realized_note=(
            "teammate realized return 2026-03-26 (before origin); target "
            "game 2026-03-29 realized 15 minutes is future data"),
        target_row={"min": 15.0, **reverted_stats},
        description=(
            "Short rotation opportunity while a high-minute teammate is out; "
            "teammate has verifiably returned before the origin, so the "
            "active-role probability must fall; origin age 1 (early horizon)."),
    ))
    # B. Durable midseason increase: expansion trigger, four shifted
    #    follow-ups, no teammate evidence, age 5 (late horizon).
    durable_trigger_day = "2026-02-10"
    cases.append(build_case(
        name="durable_midseason_increase",
        player="fixture-durable-increase",
        team=TEAM,
        baseline=[14.0, 15.0, 14.0, 15.0, 14.0, 15.0, 14.0, 15.0],
        trigger_day="2026-02-10",
        trigger_minutes=29.0,
        trigger_stats=expanded_stats,
        follow_ups=[
            ("2026-02-12", 27.0, durable_stats),
            ("2026-02-14", 26.0, durable_stats),
            ("2026-02-17", 27.0, durable_stats),
            ("2026-02-19", 26.0, durable_stats),
        ],
        origin_day="2026-02-20",
        target_day="2026-02-22",
        teammate_evidence={
            "triggerGameId": _game_id("2026-02-10", 9),
            "triggerDate": durable_trigger_day,
            "absentAtTrigger": False,
            "returnedBeforeOrigin": False,
            "note": "no verified teammate absence; pooled duration curve",
        },
        realized_note=(
            "target game 2026-02-22 realized 27 minutes is future data"),
        target_row={"min": 27.0, **durable_stats},
        description=(
            "Durable midseason minutes/opportunity increase with four "
            "consecutive shifted follow-ups; origin age 5 (late horizon); "
            "duration hazard is below the constant hazard so the duration arm "
            "retains more of the shifted level."),
    ))
    # C. No teammate evidence: expansion trigger, one shifted follow-up,
    #    age 2, pooled duration curve.
    cases.append(build_case(
        name="no_teammate_evidence",
        player="fixture-no-teammate-evidence",
        team=TEAM,
        baseline=[15.0, 16.0, 15.0, 16.0, 15.0, 16.0, 15.0, 16.0],
        trigger_day="2026-02-03",
        trigger_minutes=30.0,
        trigger_stats=expanded_stats,
        follow_ups=[("2026-02-05", 26.0, shifted_stats)],
        origin_day="2026-02-06",
        target_day="2026-02-08",
        teammate_evidence={
            "triggerGameId": _game_id("2026-02-03", 9),
            "triggerDate": "2026-02-03",
            "absentAtTrigger": False,
            "returnedBeforeOrigin": False,
            "note": "no teammate evidence; pooled duration curve only",
        },
        realized_note=(
            "target game 2026-02-08 realized 26 minutes is future data"),
        target_row={"min": 26.0, **shifted_stats},
        description=(
            "Role shift with no verified teammate absence or return; both "
            "arms use the pooled duration curve and direction covariate."),
    ))
    # D. Season-end censoring: shift near the end of the season; origin before
    #    the final game, target is the last game; no realized return date.
    cases.append(build_case(
        name="season_end_censoring",
        player="fixture-season-end",
        team=TEAM,
        baseline=[15.0, 16.0, 15.0, 16.0, 15.0, 16.0, 15.0, 16.0],
        trigger_day="2026-04-01",
        trigger_minutes=31.0,
        trigger_stats=expanded_stats,
        follow_ups=[
            ("2026-04-03", 26.0, durable_stats),
            ("2026-04-05", 25.0, durable_stats),
            ("2026-04-07", 26.0, durable_stats),
        ],
        origin_day="2026-04-11",
        target_day="2026-04-12",
        teammate_evidence={
            "triggerGameId": _game_id("2026-04-01", 9),
            "triggerDate": "2026-04-01",
            "absentAtTrigger": False,
            "returnedBeforeOrigin": False,
            "note": "no teammate evidence; season-ending episode",
        },
        realized_note=(
            "target game 2026-04-12 is the final game; no realized return "
            "date exists in the fixture and future target box is ignored"),
        target_row={"min": 25.0, **durable_stats},
        description=(
            "Episode active at origin with the season about to end; the fit "
            "treats an unfinished episode as right-censored at season/data "
            "end, and the origin forecast must not read the realized target "
            "box or any post-origin return date."),
    ))
    (FIXTURE_DIR / "audit-cases.json").write_text(
        json.dumps({"version": cd.AUDIT_FIXTURE_VERSION, "cases": cases},
                   indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # ---- 3. Fit episodes and prior pool ----------------------------------
    fit_payload = build_fit_episodes()
    (FIXTURE_DIR / "fit-episodes.json").write_text(
        json.dumps(fit_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    prior_pool = build_prior_pool()
    (FIXTURE_DIR / "prior-pool.json").write_text(
        json.dumps(prior_pool, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")

    # ---- 4. Expected audit outcomes --------------------------------------
    recent_params = cd.load_recent_params()
    expected_cases: dict[str, dict] = {}
    for item in cases:
        case = item["case"]
        name = item["name"]
        evidence = dict(item["teammateEvidence"])
        rows = item["rows"]
        issued = cd.forecast_case(
            case, rows, prior_pool=prior_pool, recent_params=recent_params,
            hazard_params=hazard_params,
            arms=(cd.ARM_FIXED, cd.ARM_CONSTANT, cd.ARM_DURATION),
            origin_day=item["originDay"], teammate_evidence=evidence)
        arm_outputs = {
            arm: {
                "meta": issued[arm]["meta"],
                "mHat": issued[arm]["meta"]["emission"]["mHat"],
                "weight": issued[arm]["meta"]["transition"]["weight"],
                "hazard": issued[arm]["meta"]["transition"]["hazard"],
                "mode": issued[arm]["meta"]["transition"]["mode"],
            }
            for arm in (cd.ARM_FIXED, cd.ARM_CONSTANT, cd.ARM_DURATION)
        }
        leak = cd.audit_no_return_leakage(
            case, rows, prior_pool=prior_pool,
            recent_params=recent_params, hazard_params=hazard_params,
            arm=cd.ARM_DURATION, teammate_evidence=evidence,
            future_variants=[
                [row for row in rows
                 if row["date"] < item["originDay"]] + [
                    # A different realized target box and a realized teammate
                    # return date after the origin must not change the output.
                    make_row(case["playerId"], item["targetDate"],
                             "fixture-variant-target", 35.0, team=TEAM)
                ],
            ])
        expected_cases[name] = {
            "originDay": item["originDay"],
            "role": arm_outputs[cd.ARM_DURATION]["meta"]["role"],
            "transition": {
                arm: arm_outputs[arm]["meta"]["transition"]
                for arm in (cd.ARM_FIXED, cd.ARM_CONSTANT, cd.ARM_DURATION)
            },
            "emission": {
                arm: {
                    "mHat": arm_outputs[arm]["meta"]["emission"]["mHat"],
                    "preMHat": arm_outputs[arm]["meta"]["emission"]["preMHat"],
                    "allMHat": arm_outputs[arm]["meta"]["emission"]["allMHat"],
                    "weight": arm_outputs[arm]["meta"]["emission"]["weight"],
                }
                for arm in (cd.ARM_FIXED, cd.ARM_CONSTANT, cd.ARM_DURATION)
            },
            "forecast": {
                arm: arm_outputs[arm]["meta"]["forecast"]
                for arm in (cd.ARM_FIXED, cd.ARM_CONSTANT, cd.ARM_DURATION)
            },
            "noLeakage": {
                "identicalAcrossFutureVariants":
                    leak["identicalAcrossFutureVariants"],
                "maxKnownDate": leak["maxKnownDate"],
                "futureRowsDropped": leak["futureRowsDropped"],
                "realizedReturnDateUsed": leak["realizedReturnDateUsed"],
            },
        }

    # ---- 5. Expected censoring / teammate-return fit behavior -------------
    fit_table = cd.build_role_episode_table(fit_payload["records"])
    fit_outcome_index = cd.build_outcome_index_from_records(
        fit_payload["outcomes"])
    fit_enriched = cd.attach_teammate_evidence(fit_table, fit_outcome_index)
    fit_summary = cd.episode_table_summary(fit_table)
    teammate_expected = None
    for episode in fit_enriched:
        if episode["episodeId"] == "ep-teammate-return":
            teammate_expected = {
                "teammateAbsent": bool(episode["teammateAbsent"]),
                "teammateReturnedAt": list(episode["teammateReturnedAt"]),
                "highMinuteAbsentTeammateIds": list(
                    (episode.get("teammateEvidence") or {}).get(
                        "highMinuteAbsentTeammateIds") or []),
            }
    expected = {
        "version": cd.AUDIT_FIXTURE_VERSION,
        "generatedFrom": {
            "hazardParamsSha256": hashlib.sha256(
                hazard_text.encode("utf-8")).hexdigest(),
            "hazardConstantForm": hazard_params["constant"]["form"],
            "hazardDurationForm": hazard_params["duration"]["form"],
        },
        "cases": expected_cases,
        "fitEpisodes": {
            "summary": fit_summary,
            "teammateReturn": teammate_expected,
        },
        "assertions": {
            "shortRotationDurationWeightBelowConstant": (
                expected_cases["short_rotation_teammate_return"]["transition"][
                    cd.ARM_DURATION]["weight"]
                < expected_cases["short_rotation_teammate_return"]["transition"][
                    cd.ARM_CONSTANT]["weight"]),
            "shortRotationReturnedHazardAbovePooled": (
                expected_cases["short_rotation_teammate_return"]["transition"][
                    cd.ARM_DURATION]["hazard"]
                > hazard_params["duration"]["hazardCurve"]["default"][0]),
            "durableDurationWeightAboveConstant": (
                expected_cases["durable_midseason_increase"]["transition"][
                    cd.ARM_DURATION]["weight"]
                > expected_cases["durable_midseason_increase"]["transition"][
                    cd.ARM_CONSTANT]["weight"]),
            "noTeammateEvidenceUsesPooledDurationCurve": (
                expected_cases["no_teammate_evidence"]["transition"][
                    cd.ARM_DURATION]["hazard"]
                == hazard_params["duration"]["hazardCurve"]["default"][1]),
            "allFutureVariantsIdentical": all(
                item["noLeakage"]["identicalAcrossFutureVariants"]
                for item in expected_cases.values()),
            "seasonEndForecastIssued": (
                expected_cases["season_end_censoring"]["forecast"][
                    cd.ARM_DURATION]["status"] == "issued"),
        },
    }
    (FIXTURE_DIR / "expected.json").write_text(
        json.dumps(expected, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "humanReadable": {
            "cases": sorted(expected_cases),
            "assertions": expected["assertions"],
            "constant": {
                "form": hazard_params["constant"]["form"],
                "penalty": hazard_params["constant"]["penalty"],
                "curve": hazard_params["constant"]["hazardCurve"]["default"],
            },
            "duration": {
                "form": hazard_params["duration"]["form"],
                "penalty": hazard_params["duration"]["penalty"],
                "curve": hazard_params["duration"]["hazardCurve"]["default"],
                "curveReturned": hazard_params["duration"]["hazardCurve"][
                    "teammateReturned"],
            },
            "fitSummary": fit_summary,
            "teammateExpected": teammate_expected,
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
