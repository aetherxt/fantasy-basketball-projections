#!/usr/bin/env python3
"""Build the synthetic Part I.2 role-episode fixtures.

Run from the project root::

    PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python \
        model/fixtures/part1_task2/build_fixtures.py

The fixture is entirely synthetic.  It covers the scenarios required by
plan/tasks.md Part I.2: a durable expansion, an isolated spike (false alert),
repeated origins, a late/corrected final in both follow-up outcomes and case
labels, DNP vs pending vs missing follow-up rows, censored (<3) and partial
(3-4) follow-up, complete (5) follow-up, missed sustained changes, a
sustained episode with no usable forecast, opportunity-trigger channel
separation, contraction, and the one-game-spike / stable-role / hot-shooting /
overtime / teammate-absence controls.
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

OUT = Path(__file__).resolve().parent
BLOCK = "confirmation"
SEASON = "2025"
TRIGGER = "2026-01-10"
TARGET_DATES = ("2026-01-12", "2026-01-14", "2026-01-16", "2026-01-18", "2026-01-20")
ORIGIN = {
    "2026-01-12": "2026-01-11",
    "2026-01-14": "2026-01-13",
    "2026-01-16": "2026-01-15",
    "2026-01-18": "2026-01-17",
    "2026-01-20": "2026-01-19",
}
FOLLOW_DATES = ("2026-01-11", "2026-01-13", "2026-01-15", "2026-01-17", "2026-01-19")
ARMS = ["hmm_current", "online_update"]


# ---------------------------------------------------------------------------
# Episode fixture
# ---------------------------------------------------------------------------

episodes: list[dict] = []
targets: list[dict] = []
forecasts: dict[str, dict[str, dict]] = {}
outcomes: list[dict] = []


def episode(key, player, event_type, direction, trigger_types, tmin, topp):
    episodes.append(
        {
            "episodeKey": key,
            "eventType": event_type,
            "playerId": player,
            "triggerDate": TRIGGER,
            "triggerGameId": f"TG{player}",
            "direction": direction,
            "triggerTypes": list(trigger_types),
            "triggerVerified": True,
            "triggerKnownAt": None,
            "trailingMinutesMean": tmin,
            "trailingOpportunityMean": topp,
            "trailingFptsMean": None,
            "block": BLOCK,
            "season": SEASON,
        }
    )


def target_row(player, target_date, fc_idx=None, **extra):
    od = ORIGIN.get(
        target_date,
        (date.fromisoformat(target_date) - timedelta(days=1)).isoformat(),
    )
    gid = f"G{target_date.replace('-', '')}{player}"
    row = {
        "caseId": f"{od}T12:00:00+00:00|{target_date}|{player}|{gid}",
        "playerId": player,
        "targetDate": target_date,
        "origin": f"{od}T12:00:00+00:00",
        "originDate": od,
        "leadOffsetDays": 1,
        "isH24": True,
        "block": BLOCK,
        "season": SEASON,
    }
    if fc_idx is not None:
        row["roleForecastIndex"] = fc_idx
    row.update(extra)
    return row


def add_targets(player, extra_rows=()):
    for index, target_date in enumerate(TARGET_DATES, start=1):
        targets.append(target_row(player, target_date, fc_idx=index))
    targets.extend(extra_rows)


def fc(arm, case_id, minutes, opp, usable=True):
    forecasts.setdefault(arm, {})[case_id] = {
        "usable": usable,
        "minutesMedian": minutes,
        "meanOpportunity": opp,
    }


def outcome(player, day, state, minutes=None, opp=None, fpts=None, game=None,
            revision=None, known=None):
    gid = game or f"O{day.replace('-', '')}{player}"
    row = {
        "outcomeId": f"{day}|{gid}|{player}",
        "playerId": player,
        "gameId": gid,
        "targetDate": day,
        "season": SEASON,
        "state": state,
        "minutes": minutes,
        "opportunities": opp,
        "fpts": fpts,
    }
    if revision is not None:
        row["labelRevisionId"] = revision
    if known is not None:
        row["labelKnownFrom"] = known
    outcomes.append(row)


def add_role_episode(player, event_type="roleExpansion", direction="expansion",
                     types=("minutes_jump_up",), tmin=20.0, topp=8.0):
    key = f"role|{player}|{TRIGGER}|TG{player}|{direction}"
    episode(key, player, event_type, direction, types, tmin, topp)
    add_targets(player)
    return key


def target_case_id(player, target_date):
    od = ORIGIN[target_date]
    return f"{od}T12:00:00+00:00|{target_date}|{player}|G{target_date.replace('-', '')}{player}"


def add_followup(player, rows):
    """rows: list of (state, minutes, opportunities) on FOLLOW_DATES."""
    for day, (state, minutes, opp) in zip(FOLLOW_DATES, rows):
        if state == "authoritative_played":
            outcome(player, day, state, minutes, opp, 20.0 + minutes)
        else:
            outcome(player, day, state)


# P1: durable expansion; hmm_current alerts at ordinal 1 and sustains;
# online_update never alerts -> missed sustained change. DNP/pending skipped.
p = "900001"
add_role_episode(p)
for index, (target_date, minutes, opp) in enumerate(
    [("2026-01-12", 24, 9), ("2026-01-14", 26, 10.5), ("2026-01-16", 23, 9),
     ("2026-01-18", 22, 8.5), ("2026-01-20", 22, 8.5)]
):
    cid = target_case_id(p, target_date)
    fc("hmm_current", cid, minutes, opp)
    fc("online_update", cid, 21 + index * 0.4, 8.5 + index * 0.2)
targets.extend(
    [
        # origin date == trigger date: trigger not yet known -> ineligible
        target_row(p, "2026-01-11", origin="2026-01-10T12:00:00+00:00",
                   originDate="2026-01-10", caseId=f"2026-01-10T12:00:00+00:00|2026-01-11|{p}|G20260111{p}"),
        # lead-3 row: not primary H24 -> ineligible
        target_row(p, "2026-01-12", leadOffsetDays=3, isH24=False,
                   origin="2026-01-09T12:00:00+00:00", originDate="2026-01-09",
                   caseId=f"2026-01-09T12:00:00+00:00|2026-01-12|{p}|G3{p}"),
        # sixth target date: beyond the first five -> ineligible
        target_row(p, "2026-01-22", caseId=f"2026-01-21T12:00:00+00:00|2026-01-22|{p}|G20260122{p}"),
    ]
)
for day, state, minutes, opp in [
    ("2026-01-11", "authoritative_played", 26, 10),
    ("2026-01-13", "authoritative_played", 27, 11),
    ("2026-01-14", "verified_dnp", None, None),
    ("2026-01-15", "authoritative_played", 25, 9.5),
    ("2026-01-16", "pending", None, None),
    ("2026-01-17", "authoritative_played", 24, 10),
    ("2026-01-19", "authoritative_played", 26, 10.5),
]:
    outcome(p, day, state, minutes, opp, (20.0 + minutes) if minutes else None)

# P2: isolated spike -> hmm_current false alert; online_update does not alert.
p = "900002"
add_role_episode(p)
for target_date, minutes, opp in [
    ("2026-01-12", 25, 9), ("2026-01-14", 22, 8), ("2026-01-16", 22, 8),
    ("2026-01-18", 22, 8), ("2026-01-20", 22, 8),
]:
    cid = target_case_id(p, target_date)
    fc("hmm_current", cid, minutes, opp)
    fc("online_update", cid, 21, 8.5)
add_followup(p, [("authoritative_played", 15, 5), ("authoritative_played", 16, 5.5),
                 ("authoritative_played", 17, 5), ("authoritative_played", 18, 6),
                 ("authoritative_played", 19, 6)])

# P3: repeated origins for target 1 (latest origin 18:00Z has non-qualifying
# forecast); target 2 qualifies -> exactly one alert at ordinal 2.
p = "900003"
add_role_episode(p)
t1_early = f"2026-01-11T12:00:00+00:00|2026-01-12|{p}|G20260112{p}"
t1_late = f"2026-01-11T18:00:00+00:00|2026-01-12|{p}|G20260112{p}"
targets.extend(
    [
        {"caseId": t1_early, "playerId": p, "targetDate": "2026-01-12",
         "origin": "2026-01-11T12:00:00+00:00", "originDate": "2026-01-11",
         "leadOffsetDays": 1, "isH24": True, "roleForecastIndex": 1,
         "block": BLOCK, "season": SEASON},
        {"caseId": t1_late, "playerId": p, "targetDate": "2026-01-12",
         "origin": "2026-01-11T18:00:00+00:00", "originDate": "2026-01-11",
         "leadOffsetDays": 1, "isH24": True, "roleForecastIndex": 1,
         "block": BLOCK, "season": SEASON},
    ]
)
fc("hmm_current", t1_early, 27, 10)
fc("hmm_current", t1_late, 21, 8.5)
fc("online_update", t1_early, 27, 10)
fc("online_update", t1_late, 21, 8.5)
for target_date, online in [("2026-01-14", (24, 8)), ("2026-01-16", (22, 8)),
                            ("2026-01-18", (22, 8)), ("2026-01-20", (22, 8))]:
    cid = target_case_id(p, target_date)
    fc("hmm_current", cid, 26 if target_date == "2026-01-14" else 22,
       10 if target_date == "2026-01-14" else 8)
    fc("online_update", cid, online[0], online[1])
add_followup(p, [("authoritative_played", 25, 10), ("authoritative_played", 26, 10.5),
                 ("authoritative_played", 25, 9.5), ("authoritative_played", 26, 10),
                 ("authoritative_played", 27, 11)])

# P4: late/corrected final in follow-up. Third follow-up appearance is
# provisional at r1 (known 01-16) and corrected authoritative at r2 (known
# 01-20). Default latest -> 26,27,28 sustained; as_of 01-18 -> 26,27,18 not
# sustained; authoritative-only as_of 01-18 -> only 2 observed -> censored.
p = "900004"
add_role_episode(p)
for target_date in TARGET_DATES:
    cid = target_case_id(p, target_date)
    fc("hmm_current", cid, 25 if target_date == "2026-01-12" else 22,
       9 if target_date == "2026-01-12" else 8)
    fc("online_update", cid, 21, 8.5)
outcome(p, "2026-01-11", "authoritative_played", 26, 10, 26.0, game="O20260111",
        revision="r1", known="2026-01-12T00:00:00+00:00")
outcome(p, "2026-01-13", "authoritative_played", 27, 11, 28.0, game="O20260113",
        revision="r1", known="2026-01-14T00:00:00+00:00")
outcome(p, "2026-01-15", "provisional_played", 18, 5, None, game="O20260115",
        revision="r1", known="2026-01-16T00:00:00+00:00")
outcome(p, "2026-01-15", "authoritative_played", 28, 12, 30.0, game="O20260115",
        revision="r2", known="2026-01-20T00:00:00+00:00")
outcome(p, "2026-01-17", "pending")
outcome(p, "2026-01-19", "missing")

# P5: DNP rows + partial follow-up (3 observed, 3 DNP).
p = "900005"
add_role_episode(p)
for target_date in TARGET_DATES:
    cid = target_case_id(p, target_date)
    fc("hmm_current", cid, 25 if target_date == "2026-01-12" else 22,
       9 if target_date == "2026-01-12" else 8)
    fc("online_update", cid, 21, 8.5)
for day, state, minutes, opp in [
    ("2026-01-11", "verified_dnp", None, None),
    ("2026-01-13", "verified_dnp", None, None),
    ("2026-01-15", "authoritative_played", 25, 10),
    ("2026-01-17", "authoritative_played", 24, 9.5),
    ("2026-01-19", "authoritative_played", 26, 10),
    ("2026-01-21", "verified_dnp", None, None),
]:
    outcome(p, day, state, minutes, opp, (20.0 + minutes) if minutes else None)

# P6: censored follow-up (<3 observed) with an alert -> not counted false.
p = "900006"
add_role_episode(p)
for target_date in TARGET_DATES:
    cid = target_case_id(p, target_date)
    fc("hmm_current", cid, 25 if target_date == "2026-01-12" else 22,
       9 if target_date == "2026-01-12" else 8)
    fc("online_update", cid, 21, 8.5)
outcome(p, "2026-01-11", "authoritative_played", 25, 10, 25.0)
outcome(p, "2026-01-13", "verified_dnp")
outcome(p, "2026-01-15", "authoritative_played", 24, 9.5, 24.0)

# P7: sustained change missed by hmm_current (forecast 20/8, no alert) but
# detected by online_update (forecast 26/9).
p = "900007"
add_role_episode(p)
for target_date in TARGET_DATES:
    cid = target_case_id(p, target_date)
    fc("hmm_current", cid, 20, 8)
    fc("online_update", cid, 26, 9)
add_followup(p, [("authoritative_played", 25, 10), ("authoritative_played", 26, 10.5),
                 ("authoritative_played", 24, 9.5), ("authoritative_played", 25, 10),
                 ("authoritative_played", 26, 10.5)])

# P8: sustained change; hmm_current usable but no alert (missed);
# online_update has no usable forecast (coverage gap, not a missed change).
p = "900008"
add_role_episode(p)
for target_date in TARGET_DATES:
    cid = target_case_id(p, target_date)
    fc("hmm_current", cid, 20, 8)
    fc("online_update", cid, None, None, usable=False)
add_followup(p, [("authoritative_played", 25, 10), ("authoritative_played", 26, 10.5),
                 ("authoritative_played", 24, 9.5), ("authoritative_played", 25, 10),
                 ("authoritative_played", 26, 10.5)])

# P9: opportunity trigger. hmm_current alerts on the opportunity channel only;
# opportunity persists (mean 7.4 >= 5*1.15) but minutes do not (15.6 < 19) ->
# primary sustained False, sustainedEither True, alert-channel sensitivity True.
p = "900009"
add_role_episode(p, types=("opportunity_jump_up",), tmin=15.0, topp=5.0)
for target_date in TARGET_DATES:
    cid = target_case_id(p, target_date)
    fc("hmm_current", cid, 15.5, 8)
    fc("online_update", cid, 15.5, 6.0)
add_followup(p, [("authoritative_played", 15.5, 8), ("authoritative_played", 15, 7),
                 ("authoritative_played", 16, 7.5), ("authoritative_played", 15.5, 7),
                 ("authoritative_played", 16, 7.5)])

# P10: contraction episode; hmm_current alerts (26 <= 30-3) and sustains
# (26 <= 26; mean opp 6.6 <= 8/1.15), online_update does not alert (29 > 28).
p = "900010"
add_role_episode(p, event_type="roleContraction", direction="contraction",
                 types=("minutes_jump_down",), tmin=30.0, topp=8.0)
for target_date in TARGET_DATES:
    cid = target_case_id(p, target_date)
    fc("hmm_current", cid, 26 if target_date == "2026-01-12" else 27, 8)
    fc("online_update", cid, 29, 8)
add_followup(p, [("authoritative_played", 26, 6.5), ("authoritative_played", 27, 7),
                 ("authoritative_played", 26, 6), ("authoritative_played", 25, 6.5),
                 ("authoritative_played", 26, 7)])


def control(player, event_type, tmin, topp, hmm, online, follow):
    key = f"{event_type}|{player}|{TRIGGER}|TG{player}"
    episode(key, player, event_type, "expansion", [event_type], tmin, topp)
    add_targets(player)
    for index, target_date in enumerate(TARGET_DATES):
        cid = target_case_id(player, target_date)
        # Later targets do not qualify for either arm: 20/7 stays below both
        # the +3.0 minutes and +2.0 opportunity triggers for both baselines.
        fc("hmm_current", cid, hmm[0] if index == 0 else 20, hmm[1] if index == 0 else 7)
        fc("online_update", cid, online[0] if index == 0 else 20, online[1] if index == 0 else 7)
    add_followup(player, [("authoritative_played", m, o) for m, o in follow])


# C1: one-game-spike control: hmm_current alerts and is false; online no alert.
control("900011", "oneGameSpike", 18.0, 6.0, (24, 8), (20, 7),
        [(17, 5), (16, 5), (18, 5.5), (19, 6), (17, 5)])
# C2: stable-role control: hmm_current usable no alert but sustained -> missed;
# online_update alerts and sustains.
control("900012", "stableRole", 18.0, 6.0, (20, 7), (26, 9),
        [(25, 10), (26, 10.5), (24, 9.5), (25, 10), (26, 10.5)])
# C3: hot-shooting control: hmm_current alerts (minutes only) -> false.
control("900013", "hotShootingTrigger", 20.0, 8.0, (24, 9), (23, 8),
        [(20, 8), (21, 8), (19, 7.5), (20, 8), (21, 8)])
# C4: overtime control: both arms alert -> false.
control("900014", "overtimeTrigger", 20.0, 8.0, (25, 9), (23, 8),
        [(18, 7), (17, 6.5), (19, 7), (18, 7), (20, 8)])
# C5: teammate-absence control: hmm_current alerts -> false; online no alert.
control("900015", "teammateAbsenceOpening", 20.0, 8.0, (24, 9), (21, 9),
        [(21, 8), (20, 8), (22, 8), (21, 8), (20, 8)])

episode_fixture = {
    "description": (
        "Part I.2 synthetic role-episode fixture (confirmation block, H24-equivalent "
        "lead-1 targets, trigger 2026-01-10). Covers durable expansion, isolated "
        "spike, repeated origins, late/corrected final, DNP/pending/missing, "
        "censored and partial follow-up, missed sustained episodes, opportunity "
        "channel trigger, contraction, and all control event types."
    ),
    "arms": ARMS,
    "episodes": episodes,
    "targets": targets,
    "forecasts": forecasts,
    "outcomes": outcomes,
}


# ---------------------------------------------------------------------------
# Case-level fixture (original next-game metric + early response)
# ---------------------------------------------------------------------------

labels: list[dict] = []
case_forecasts: dict[str, dict[str, dict]] = {"hmm_current": {}, "online_update": {}}


def case(spec):
    row = {
        "caseId": spec["caseId"],
        "playerId": spec["player"],
        "targetDate": spec["target"],
        "origin": spec["origin"],
        "originDate": spec["origin"][:10],
        "block": BLOCK,
        "leadOffsetDays": spec.get("lead", 1),
        "outcomeId": f"{spec['target']}|G{spec['player']}|{spec['player']}",
        "gameId": f"G{spec['player']}",
        "season": SEASON,
        "outcomeState": spec.get("state", "authoritative_played"),
        "actualMinutes": spec.get("minutes"),
        "actualFga": spec.get("fga"),
        "actualFta": spec.get("fta"),
        "actualAst": spec.get("ast"),
        "actualFpts": spec.get("fpts"),
        "actualOpportunities": spec.get("opp"),
        "trailingMinutesMean": spec.get("tmin"),
        "trailingOpportunityMean": spec.get("topp"),
        "roleTrailingMinutesMean": spec.get("rtmin"),
        "roleTrailingOpportunityMean": spec.get("rtopp"),
        "controlTrailingMinutesMean": spec.get("ctmin"),
        "controlTrailingOpportunityMean": spec.get("ctopp"),
        "roleDirection": spec.get("direction"),
        "roleChange": spec.get("role_change", False),
        "roleForecastIndex": spec.get("fc_idx"),
        "roleTriggerDate": spec.get("trigger"),
        "roleTriggerGameId": spec.get("trigger_game"),
        "roleTriggerTypes": spec.get("trigger_types", []),
        "oneGameSpike": spec.get("one_game_spike", False),
        "overtimeTrigger": spec.get("overtime", False),
        "hotShootingTrigger": spec.get("hot", False),
        "teammateAbsenceOpening": spec.get("teammate", False),
        "stableRole": spec.get("stable", False),
        "earlyRookie": spec.get("early", False),
        "injuryReturn": False,
        "caseWeight": 1.0 / 3.0,
        "trueRookie": False,
        "earlyBucket": None,
        "priorVerifiedAppearances": 20,
    }
    if "revision" in spec:
        row["labelRevisionId"] = spec["revision"]["id"]
        row["labelKnownFrom"] = spec["revision"]["known"]
    labels.append(row)


def fcs(case_id, hmm=None, online=None):
    if hmm is not None:
        case_forecasts["hmm_current"][case_id] = {
            "usable": True, "minutesMedian": hmm[0], "meanOpportunity": hmm[1]}
    if online is not None:
        case_forecasts["online_update"][case_id] = {
            "usable": True, "minutesMedian": online[0], "meanOpportunity": online[1]}


def case_id(player, target_date, od=None):
    od = od or ORIGIN[target_date]
    return f"{od}T12:00:00+00:00|{target_date}|{player}|G{player}"


# E1: expansion episode, 5 horizons. hmm_current meets the +2.0 early
# movement criterion at horizon 1; online_update at horizon 2 (h5 forecast
# absent -> unusable). hmm_current has 5 upward revisions, 1 false breakout.
for index, target_date in enumerate(TARGET_DATES, start=1):
    cid = case_id("910001", target_date)
    case(
        {
            "caseId": cid, "player": "910001", "target": target_date,
            "origin": f"{ORIGIN[target_date]}T12:00:00+00:00",
            "minutes": 22 if index == 1 else (24 if index == 3 else 25),
            "fga": 8 if index == 1 else 9, "fta": 0,
            "ast": 2 if index == 1 else 1,
            "opp": 10 if index in (1, 3, 4, 5) else 11,
            "fpts": 25.0, "tmin": 20.0, "topp": 8.0, "rtmin": 20.0, "rtopp": 8.0,
            "direction": "expansion", "role_change": True, "fc_idx": index,
            "trigger": TRIGGER, "trigger_game": "TG910001",
            "trigger_types": ["minutes_jump_up"],
        }
    )
    fcs(
        cid,
        {1: (23, 9), 2: (24, 10), 3: (23.5, 10), 4: (23, 9), 5: (23, 9)}[index],
        {1: (21, 9), 2: (22, 9), 3: (22, 9), 4: (22, 9)}.get(index),
    )

# E2: contraction episode. hmm_current meets contraction movement at h1,
# online_update at h2.
for index, target_date in enumerate(TARGET_DATES, start=1):
    cid = case_id("910015", target_date)
    case(
        {
            "caseId": cid, "player": "910015", "target": target_date,
            "origin": f"{ORIGIN[target_date]}T12:00:00+00:00",
            "minutes": 25 if index == 1 else 26, "fga": 6, "fta": 0, "ast": 2,
            "opp": 8, "fpts": 18.0, "tmin": 30.0, "topp": 8.0,
            "rtmin": 30.0, "rtopp": 8.0, "direction": "contraction",
            "role_change": True, "fc_idx": index, "trigger": TRIGGER,
            "trigger_game": "TG910015", "trigger_types": ["minutes_jump_down"],
        }
    )
    fcs(
        cid,
        {1: (26, 8), 2: (27, 8), 3: (27, 8), 4: (27, 8), 5: (27, 8)}[index],
        {1: (29, 8), 2: (28, 8), 3: (28, 8), 4: (28, 8), 5: (28, 8)}[index],
    )

# R2: opportunity-trigger role case: upward via opportunity channel only;
# realized minutes and opportunities clear the cutoffs -> not false.
cid = case_id("910002", "2026-01-12")
case(
    {
        "caseId": cid, "player": "910002", "target": "2026-01-12",
        "origin": "2026-01-11T12:00:00+00:00", "minutes": 20, "fga": 6,
        "fta": 0, "ast": 1, "opp": 7, "fpts": 18.0, "tmin": 15.0, "topp": 5.0,
        "rtmin": 15.0, "rtopp": 5.0, "direction": "expansion",
        "role_change": True, "fc_idx": 1, "trigger": TRIGGER,
        "trigger_game": "TG910002", "trigger_types": ["opportunity_jump_up"],
    }
)
fcs(cid, (16, 8), (17, 8))

# E3: expansion episode that never meets the early-response criterion
# (forecast 20/8 vs baseline 20/8) -> censoredByH5 for both arms.
for index, target_date in enumerate(TARGET_DATES, start=1):
    cid = case_id("910019", target_date)
    case(
        {
            "caseId": cid, "player": "910019", "target": target_date,
            "origin": f"{ORIGIN[target_date]}T12:00:00+00:00",
            "minutes": 20, "fga": 7, "fta": 0, "ast": 2, "opp": 9,
            "fpts": 18.0, "tmin": 20.0, "topp": 8.0, "rtmin": 20.0,
            "rtopp": 8.0, "direction": "expansion", "role_change": True,
            "fc_idx": index, "trigger": TRIGGER, "trigger_game": "TG910019",
            "trigger_types": ["minutes_jump_up"],
        }
    )
    fcs(cid, (20, 8), (20, 8))

# R4: exact boundary: forecast 23.0 == trailing 20 + 3 and realized 24.0 ==
# 20 + 4, opportunities 10.0 == 8 + 2 -> upward but not false.
cid = case_id("910003", "2026-01-12")
case(
    {
        "caseId": cid, "player": "910003", "target": "2026-01-12",
        "origin": "2026-01-11T12:00:00+00:00", "minutes": 24, "fga": 9,
        "fta": 0, "ast": 1, "opp": 10, "fpts": 24.0, "tmin": 20.0,
        "topp": 8.0, "rtmin": 20.0, "rtopp": 8.0, "direction": "expansion",
        "role_change": True, "fc_idx": 1, "trigger": TRIGGER,
        "trigger_game": "TG910003", "trigger_types": ["minutes_jump_up"],
    }
)
fcs(cid, (23.0, 8), (22.9, 8))

# R5: corrected final for the same case label: r1 (18 min) is a false
# breakout; r2 (26 min) is not. Latest wins; label_as_of 2026-01-14 uses r1.
cid = case_id("910004", "2026-01-12")
base_r5 = {
    "caseId": cid, "player": "910004", "target": "2026-01-12",
    "origin": "2026-01-11T12:00:00+00:00", "tmin": 20.0, "topp": 8.0,
    "rtmin": 20.0, "rtopp": 8.0, "direction": "expansion",
    "role_change": True, "fc_idx": 1, "trigger": TRIGGER,
    "trigger_game": "TG910004", "trigger_types": ["minutes_jump_up"],
}
case({**base_r5, "minutes": 18, "fga": 8, "fta": 0, "ast": 0, "opp": 8,
      "fpts": 14.0, "revision": {"id": "r1", "known": "2026-01-13T12:00:00+00:00"}})
case({**base_r5, "minutes": 26, "fga": 9, "fta": 0, "ast": 1, "opp": 10,
      "fpts": 25.0, "revision": {"id": "r2", "known": "2026-01-15T12:00:00+00:00"}})
fcs(cid, (25, 9), (24, 9))

# D1: DNP role target case -> excluded from case-level eligible, included in
# early response (episode E-D1 with one usable horizon).
cid = case_id("910011", "2026-01-12")
case(
    {
        "caseId": cid, "player": "910011", "target": "2026-01-12",
        "origin": "2026-01-11T12:00:00+00:00", "state": "verified_dnp",
        "tmin": 20.0, "topp": 8.0, "rtmin": 20.0, "rtopp": 8.0,
        "direction": "expansion", "role_change": True, "fc_idx": 1,
        "trigger": TRIGGER, "trigger_game": "TG910011",
        "trigger_types": ["minutes_jump_up"],
    }
)
fcs(cid, (25, 9), (24, 9))

# P1: provisional-played role target case -> excluded from case-level
# eligible, included in early response.
cid = case_id("910012", "2026-01-12")
case(
    {
        "caseId": cid, "player": "910012", "target": "2026-01-12",
        "origin": "2026-01-11T12:00:00+00:00", "state": "provisional_played",
        "tmin": 20.0, "topp": 8.0, "rtmin": 20.0, "rtopp": 8.0,
        "direction": "expansion", "role_change": True, "fc_idx": 1,
        "trigger": TRIGGER, "trigger_game": "TG910012",
        "trigger_types": ["minutes_jump_up"],
    }
)
fcs(cid, (26, 9), (21, 9))

# T1: role case with no trailing baseline -> eligible count 0; early response
# episodesMissingBaseline increments for both arms.
cid = case_id("910013", "2026-01-12")
case(
    {
        "caseId": cid, "player": "910013", "target": "2026-01-12",
        "origin": "2026-01-11T12:00:00+00:00", "minutes": 25, "fga": 9,
        "fta": 0, "ast": 1, "opp": 10, "fpts": 25.0, "tmin": None,
        "topp": None, "rtmin": None, "rtopp": None, "direction": "expansion",
        "role_change": True, "fc_idx": 1, "trigger": TRIGGER,
        "trigger_game": "TG910013", "trigger_types": ["minutes_jump_up"],
    }
)
fcs(cid, (25, 9), (24, 9))

# W1: role case with empty trigger types -> channels None (either channel):
# hmm_current upward via opportunity (20, 10); online_update via minutes
# (23, 8); both false because realized minutes/opportunities miss cutoffs.
cid = case_id("910014", "2026-01-12")
case(
    {
        "caseId": cid, "player": "910014", "target": "2026-01-12",
        "origin": "2026-01-11T12:00:00+00:00", "minutes": 20, "fga": 7,
        "fta": 0, "ast": 2, "opp": 9, "fpts": 18.0, "tmin": 20.0,
        "topp": 8.0, "rtmin": 20.0, "rtopp": 8.0, "direction": "expansion",
        "role_change": True, "fc_idx": 1, "trigger": TRIGGER,
        "trigger_game": "TG910014", "trigger_types": [],
    }
)
fcs(cid, (20, 10), (23, 8))

# R3: lead-3 role case -> excluded from primary-lead case-level.
cid = case_id("910010", "2026-01-12", od="2026-01-09")
case(
    {
        "caseId": cid, "player": "910010", "target": "2026-01-12",
        "origin": "2026-01-09T12:00:00+00:00", "lead": 3, "minutes": 25,
        "fga": 9, "fta": 0, "ast": 1, "opp": 10, "fpts": 25.0, "tmin": 20.0,
        "topp": 8.0, "rtmin": 20.0, "rtopp": 8.0, "direction": "expansion",
        "role_change": True, "fc_idx": 1, "trigger": TRIGGER,
        "trigger_game": "TG910010", "trigger_types": ["minutes_jump_up"],
    }
)
fcs(cid, (25, 9), (24, 9))

# Controls.
cid = case_id("910005", "2026-01-12")  # C1 oneGameSpike only
case(
    {
        "caseId": cid, "player": "910005", "target": "2026-01-12",
        "origin": "2026-01-11T12:00:00+00:00", "minutes": 17, "fga": 5,
        "fta": 0, "ast": 1, "opp": 6, "fpts": 12.0, "tmin": 18.0,
        "topp": 6.0, "ctmin": 18.0, "ctopp": 6.0, "one_game_spike": True,
        "stable": False,
    }
)
fcs(cid, (24, 8), (20, 7))

cid = case_id("910006", "2026-01-12")  # O1 overtimeTrigger
case(
    {
        "caseId": cid, "player": "910006", "target": "2026-01-12",
        "origin": "2026-01-11T12:00:00+00:00", "minutes": 21, "fga": 7,
        "fta": 0, "ast": 2, "opp": 9, "fpts": 19.0, "tmin": 20.0,
        "topp": 8.0, "ctmin": 20.0, "ctopp": 8.0, "overtime": True,
        "stable": False,
    }
)
fcs(cid, (25, 9), (24, 9))

cid = case_id("910007", "2026-01-12")  # H1 hotShootingTrigger
case(
    {
        "caseId": cid, "player": "910007", "target": "2026-01-12",
        "origin": "2026-01-11T12:00:00+00:00", "minutes": 18, "fga": 7,
        "fta": 0, "ast": 2, "opp": 9, "fpts": 17.0, "tmin": 20.0,
        "topp": 8.0, "ctmin": 20.0, "ctopp": 8.0, "hot": True, "stable": False,
    }
)
fcs(cid, (22, 8), (23, 8))

cid = case_id("910008", "2026-01-12")  # TM1 teammateAbsenceOpening
case(
    {
        "caseId": cid, "player": "910008", "target": "2026-01-12",
        "origin": "2026-01-11T12:00:00+00:00", "minutes": 23, "fga": 7,
        "fta": 0, "ast": 2, "opp": 9, "fpts": 20.0, "tmin": 20.0,
        "topp": 8.0, "ctmin": 20.0, "ctopp": 8.0, "teammate": True,
        "stable": False,
    }
)
fcs(cid, (24, 9), (25, 10))

cid = case_id("910009", "2026-01-12")  # S1 stableRole
case(
    {
        "caseId": cid, "player": "910009", "target": "2026-01-12",
        "origin": "2026-01-11T12:00:00+00:00", "minutes": 25, "fga": 9,
        "fta": 0, "ast": 1, "opp": 10, "fpts": 25.0, "tmin": 18.0,
        "topp": 6.0, "ctmin": 18.0, "ctopp": 6.0, "stable": True,
    }
)
fcs(cid, (20, 7), (20, 7))

cid = case_id("910017", "2026-01-12")  # A1 allEligible only (early rookie)
case(
    {
        "caseId": cid, "player": "910017", "target": "2026-01-12",
        "origin": "2026-01-11T12:00:00+00:00", "minutes": 13, "fga": 5,
        "fta": 0, "ast": 0, "opp": 5, "fpts": 8.0, "tmin": 12.0,
        "topp": 4.0, "early": True, "stable": False,
    }
)
fcs(cid, (16, 6), (15, 5))

# X1: oneGameSpike AND role expansion: in oneGameSpike "all" and in
# roleExpansion; excluded from oneGameSpike "noRoleChange".
cid = case_id("910018", "2026-01-12")
case(
    {
        "caseId": cid, "player": "910018", "target": "2026-01-12",
        "origin": "2026-01-11T12:00:00+00:00", "minutes": 17, "fga": 5,
        "fta": 0, "ast": 1, "opp": 6, "fpts": 12.0, "tmin": 18.0,
        "topp": 6.0, "ctmin": 18.0, "ctopp": 6.0, "rtmin": 20.0,
        "rtopp": 8.0, "one_game_spike": True, "stable": False,
        "direction": "expansion", "role_change": True, "fc_idx": 1,
        "trigger": TRIGGER, "trigger_game": "TG910018",
        "trigger_types": ["minutes_jump_up"],
    }
)
fcs(cid, (24, 9), (25, 10))

case_fixture = {
    "description": (
        "Part I.2 synthetic case-level fixture: original Task 2 upward-revision / "
        "false-breakout metric on the primary H24-equivalent lead, early-response "
        "horizons for expansion and contraction, corrected-final label revision, "
        "DNP/provisional targets, controls and stable/all-eligible cohorts."
    ),
    "arms": ["hmm_current", "online_update"],
    "labels": labels,
    "forecasts": case_forecasts,
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, payload in (
        ("episode_fixture.json", episode_fixture),
        ("case_level_fixture.json", case_fixture),
    ):
        path = OUT / name
        path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {path} ({path.stat().st_size} bytes)")
    print(
        f"episodes={len(episodes)} targets={len(targets)} outcomes={len(outcomes)} "
        f"forecastCases={sum(len(v) for v in forecasts.values())} "
        f"labels={len(labels)}"
    )


if __name__ == "__main__":
    main()
