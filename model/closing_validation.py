"""Official-gamebook reconciliation helpers for closing evidence (A02b).

The compact fixture under ``fixtures/a02b/official_reconciliation_examples.json``
stores only official gamebook-derived final/Q4 box aggregates, period scoring,
window-start/end scores and the matching archive-extractor summary.  It never
stores raw play-by-play rows.  These helpers independently check that closing
evidence reconciles per-period, per-stint, per-closing-window and overtime
counts against those official totals.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import closing as closing_model

FIXTURE_VERSION = "official-reconciliation-1"
DEFAULT_FIXTURE = (Path(__file__).resolve().parent / "fixtures" / "a02b"
                   / "official_reconciliation_examples.json")
FINAL_BOX_FIELDS = (
    ("min", "min"), ("fg", "fgm"), ("fga", "fga"), ("fg3", "fg3m"),
    ("fg3a", "fg3a"), ("ft", "ftm"), ("fta", "fta"), ("oreb", "oreb"),
    ("dreb", "dreb"), ("ast", "ast"), ("stl", "stl"), ("tov", "tov"),
    ("blk", "blk"), ("pts", "pts"),
)


def load_official_examples(path=None):
    target = Path(path) if path is not None else DEFAULT_FIXTURE
    return json.loads(target.read_text())


def fixture_integrity_checks(example):
    """Check internal consistency of one compact official fixture example."""
    mismatches = []
    labels = example.get("scoreByPeriodLabels") or []
    scores = example.get("scoreByPeriod") or {}
    final_rows = example.get("finalBox") or []
    q4_rows = example.get("q4Box") or []
    start = example.get("q4WindowStartScore") or {}
    end = example.get("q4EndScore") or {}
    window = example.get("q4WindowPoints") or {}
    if window:
        if (window.get("home") != int(end.get("home", 0)) - int(start.get("home", 0))
                or window.get("away") != int(end.get("away", 0)) - int(start.get("away", 0))):
            mismatches.append("q4WindowPoints not equal to q4EndScore - q4WindowStartScore")
    # Sum player points per side from final box.
    by_side = {}
    for row in final_rows:
        side = row.get("team")
        by_side[side] = by_side.get(side, 0) + int(row.get("pts") or 0)
    if labels and scores:
        final_index = len(labels) - 1
        final_values = sorted(int(values[final_index]) for values in scores.values())
        if sorted(by_side.values()) != final_values:
            mismatches.append("finalBox player points do not sum to scoreByPeriod FINAL")
        # Q4 period index is the column labelled "4".
        if "4" in labels:
            q4_idx = labels.index("4")
            q4_values = sorted(int(values[q4_idx]) for values in scores.values())
            q4_by_side = {}
            for row in q4_rows:
                side = row.get("team")
                q4_by_side[side] = q4_by_side.get(side, 0) + int(row.get("pts") or 0)
            if sorted(q4_by_side.values()) != q4_values:
                mismatches.append("q4Box player points do not sum to scoreByPeriod Q4")
    for side in ("visitor", "home"):
        rows = [row for row in q4_rows if row.get("team") == side]
        minutes = sum(float(row.get("seconds") or 0) for row in rows) / 60.0
        if rows and abs(minutes - 60.0) > 0.1:
            mismatches.append(f"{side} Q4 minutes sum {minutes:.3f} != 60.0")
    placed_overtime = [index + 1 for index, label in enumerate(labels)
                       if str(label).startswith("OT")]
    if placed_overtime != list(example.get("overtimePeriods") or []):
        mismatches.append("overtimePeriods do not match scoreByPeriod OT labels")
    return {
        "game": example.get("game"),
        "ok": not mismatches,
        "mismatches": mismatches,
    }


def _q4_closing_checks(row, official_q4):
    mismatches = []
    if official_q4 is None:
        return mismatches
    q4_min = float(official_q4.get("min") or 0)
    quarter = row.get("quarter")
    if not isinstance(quarter, list) or len(quarter) < 4:
        if q4_min > 0 or int(official_q4.get("fga") or 0) or int(official_q4.get("fta") or 0):
            mismatches.append("missing_quarter")
        return mismatches
    cell = quarter[3]
    expected_attempts = [int(official_q4.get("fga") or 0) - int(official_q4.get("fg3a") or 0),
                         int(official_q4.get("fg3a") or 0),
                         int(official_q4.get("fta") or 0)]
    expected_makes = [int(official_q4.get("fg") or 0) - int(official_q4.get("fg3") or 0),
                      int(official_q4.get("fg3") or 0),
                      int(official_q4.get("ft") or 0)]
    if abs(float(cell.get("seconds") or 0) / 60.0 - q4_min) > 0.05:
        mismatches.append("q4_minutes")
    if list(cell.get("attempts") or []) != expected_attempts:
        mismatches.append("q4_attempts")
    if list(cell.get("makes") or []) != expected_makes:
        mismatches.append("q4_makes")
    feature = row.get("closing")
    if closing_model.is_usable_closing(feature):
        if float(feature.get("minutes") or 0) > q4_min + 0.05:
            mismatches.append("closing_minutes_exceed_q4")
        if (int(feature.get("fga") or 0) > int(official_q4.get("fga") or 0)
                or int(feature.get("fta") or 0) > int(official_q4.get("fta") or 0)
                or int(feature.get("pts") or 0) > int(official_q4.get("pts") or 0)):
            mismatches.append("closing_counts_exceed_q4")
        if (int(feature.get("fg2a") or 0) > int(official_q4.get("fga") or 0) - int(official_q4.get("fg3a") or 0)
                or int(feature.get("fg3a") or 0) > int(official_q4.get("fg3a") or 0)):
            mismatches.append("closing_shot_types_exceed_q4")
    return mismatches


def reconcile_official_example(example, rows, evidence):
    """Compare archive extractor rows/evidence with one official example."""
    rows_by_pid = {str(row.get("player")): row for row in rows or ()}
    final_rows = {str(row.get("playerId")): row for row in example.get("finalBox") or ()}
    q4_rows = {str(row.get("playerId")): row for row in example.get("q4Box") or ()}
    mismatches = []
    per_player = {}
    for pid, official in final_rows.items():
        row = rows_by_pid.get(pid)
        if row is None:
            mismatches.append(f"missing_archive_player:{pid}")
            continue
        player_mismatches = []
        for official_key, archive_key in FINAL_BOX_FIELDS:
            if official_key == "min":
                if abs(float(row.get("min") or 0) - float(official.get("min") or 0)) > 0.02:
                    player_mismatches.append("min")
            else:
                if int(row.get(archive_key) or 0) != int(official.get(official_key) or 0):
                    player_mismatches.append(official_key)
        player_mismatches.extend(_q4_closing_checks(row, q4_rows.get(pid)))
        if player_mismatches:
            per_player[pid] = sorted(set(player_mismatches))
            mismatches.append(f"player:{pid}:{','.join(per_player[pid])}")
    extra_played = sorted(pid for pid, row in rows_by_pid.items()
                          if float(row.get("min") or 0) > 0
                          and pid not in final_rows)
    if extra_played:
        mismatches.append("extra_archive_players:" + ",".join(extra_played))

    if not isinstance(evidence, dict) or not evidence:
        mismatches.append("missing_evidence")
        evidence = evidence if isinstance(evidence, dict) else {}
    if evidence.get("status") != example.get("archiveExtractorSummary", {}).get("status"):
        mismatches.append("evidence_status")
    start = example.get("q4WindowStartScore") or {}
    if (evidence.get("homeScoreAtWindowStart") != start.get("home")
            or evidence.get("awayScoreAtWindowStart") != start.get("away")):
        mismatches.append("window_start_score")
    if list(evidence.get("overtimePeriods") or []) != list(example.get("overtimePeriods") or []):
        mismatches.append("overtime_periods")
    if bool(evidence.get("overtime")) != bool(example.get("overtimePeriods")):
        mismatches.append("overtime_flag")
    margin = abs(int(start.get("home", 0)) - int(start.get("away", 0)))
    if evidence.get("marginAtWindowStart") != margin:
        mismatches.append("window_start_margin")
    if bool(evidence.get("close")) != (margin <= closing_model.CLOSE_MARGIN):
        mismatches.append("branch_close_flag")

    side_team = {
        "home": str(example.get("homeTeamId")),
        "visitor": str(example.get("awayTeamId")),
    }
    side_agg = {
        side: {"closingMinutes": 0.0, "closingPts": 0,
               "q4Minutes": 0.0, "q4Pts": 0, "finalPts": 0,
               "closingPlayers": 0, "zeroClosingPlayers": 0}
        for side in ("visitor", "home")
    }
    for pid, row in rows_by_pid.items():
        team = str(row.get("team"))
        side = next((name for name, team_id in side_team.items() if team_id == team), None)
        if side is None:
            mismatches.append(f"unknown_team:{pid}")
            continue
        bucket = side_agg[side]
        bucket["finalPts"] += int(row.get("pts") or 0)
        quarter = row.get("quarter")
        if isinstance(quarter, list) and len(quarter) >= 4:
            cell = quarter[3]
            bucket["q4Minutes"] += float(cell.get("seconds") or 0) / 60.0
            attempts = list(cell.get("attempts") or [0, 0, 0])
            makes = list(cell.get("makes") or [0, 0, 0])
            if len(makes) >= 3:
                bucket["q4Pts"] += 2 * makes[0] + 3 * makes[1] + makes[2]
        feature = row.get("closing")
        if closing_model.is_usable_closing(feature):
            bucket["closingMinutes"] += float(feature.get("minutes") or 0)
            bucket["closingPts"] += int(feature.get("pts") or 0)
            bucket["closingPlayers"] += 1
            if float(feature.get("minutes") or 0) <= 0:
                bucket["zeroClosingPlayers"] += 1

    side_summary = example.get("archiveExtractorSideSummary") or {}
    window = example.get("q4WindowPoints") or {}
    for side in ("visitor", "home"):
        bucket = side_agg[side]
        expected = side_summary.get(side) or {}
        if expected:
            if int(bucket["finalPts"]) != int(expected.get("finalPts", -1)):
                mismatches.append(f"{side}:finalPts")
            if abs(bucket["q4Minutes"] - float(expected.get("q4Minutes", 0))) > 0.1:
                mismatches.append(f"{side}:q4Minutes")
            if int(bucket["q4Pts"]) != int(expected.get("q4Pts", -1)):
                mismatches.append(f"{side}:q4Pts")
            if abs(bucket["closingMinutes"] - float(expected.get("closingMinutes", 0))) > 0.1:
                mismatches.append(f"{side}:closingMinutes")
            if int(bucket["closingPts"]) != int(expected.get("closingPts", -1)):
                mismatches.append(f"{side}:closingPts")
            if bucket["closingPlayers"] != int(expected.get("players", -1)):
                mismatches.append(f"{side}:closingPlayers")
        official_window_points = (window.get("home") if side == "home"
                                  else window.get("away"))
        if official_window_points is not None and int(bucket["closingPts"]) != int(official_window_points):
            mismatches.append(f"{side}:officialWindowPoints")
        if abs(bucket["closingMinutes"] - 25.0) > 0.1:
            mismatches.append(f"{side}:closingMinutesNotFivePlayerMinutes")

    # Ensure the closing feature sum matches the evidence summary.
    for key, field in (("closingPlayers", "closingPlayers"),
                       ("zeroMinutePlayers", "zeroClosingPlayers")):
        expected_total = sum(side_agg[side][field] for side in side_agg)
        if evidence.get(key) != expected_total:
            mismatches.append(f"evidence:{key}")
    total_closing_pts = sum(side_agg[side]["closingPts"] for side in side_agg)
    if evidence.get("totalPts") != total_closing_pts:
        mismatches.append("evidence:totalPts")
    if abs(float(evidence.get("totalClosingMinutes") or 0.0)
           - sum(side_agg[side]["closingMinutes"] for side in side_agg)) > 0.1:
        mismatches.append("evidence:totalClosingMinutes")
    return {
        "game": example.get("game"),
        "ok": not mismatches,
        "mismatches": sorted(set(mismatches)),
        "perPlayerMismatches": per_player,
        "sideSummary": side_agg,
    }


def reconcile_fixture_examples(fixture=None):
    """Internal consistency report for every example in the compact fixture."""
    fixture = fixture if fixture is not None else load_official_examples()
    results = []
    for example in fixture.get("examples") or []:
        integrity = fixture_integrity_checks(example)
        # The recorded archive-side summary must agree with official periods.
        summary = example.get("archiveExtractorSummary") or {}
        side = example.get("archiveExtractorSideSummary") or {}
        window = example.get("q4WindowPoints") or {}
        mismatches = list(integrity["mismatches"])
        if example.get("overtimePeriods") and summary.get("overtimePeriods") != example["overtimePeriods"]:
            mismatches.append("summary_overtimePeriods")
        for name in ("home", "away"):
            if side.get(name) and window.get(name) is not None:
                if int(side[name].get("closingPts", -1)) != int(window[name]):
                    mismatches.append(f"{name}_closing_pts_vs_official_window")
        start = example.get("q4WindowStartScore") or {}
        if (summary.get("homeScoreAtWindowStart") != start.get("home")
                or summary.get("awayScoreAtWindowStart") != start.get("away")):
            mismatches.append("summary_window_start_score")
        results.append({
            "game": example.get("game"),
            "ok": not mismatches,
            "mismatches": sorted(set(mismatches)),
        })
    return {
        "fixtureVersion": FIXTURE_VERSION,
        "examples": len(results),
        "allOk": all(item["ok"] for item in results),
        "results": results,
    }
