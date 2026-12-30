#!/usr/bin/env python3
"""Prepare origin-aware cases, outcomes and episodes for Task 2.

Reads the built case/outcome dataset, the NBA.com player-bio evidence and the
read-only replay database, assigns the frozen chronological blocks and writes
the prepared case manifest under
``data/eval/20261230/online-role-updates/cases/``:

* ``cases.jsonl.gz``    -- one scored case per (origin, target, game, player)
                           with origin-known cohort and anchor labels;
* ``outcomes.jsonl.gz`` -- dataset outcomes for target dates
                           2025-10-21..2026-12-28, copied byte-for-byte;
* ``episodes.jsonl.gz`` -- absence episodes and role-trigger episodes;
* ``manifest.json``     -- counts, cohort denominators, hashes and caveats.

Everything that feeds an arm's prior or anchor (prior appearance counts, role
triggers, block/career/role anchors and the origin-gated absence anchor) is
computed from origin-known evidence histories or from origin-known absence
state.  Final outcomes are used only for post-hoc grading labels
(``sustainedOpeningStart``, absence horizon membership, role-episode follow-up)
and for the teammate-DNP control on a trigger game that is strictly before
the origin.

See ``implementation/evaluation-run-20261230/online-role-updates/evaluation-plan.md``
for the frozen definitions.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model import ml_replay as mr  # noqa: E402
from model import online_cohorts as oc  # noqa: E402
from model import replay_origin as replay  # noqa: E402

DEFAULT_DB = (
    PROJECT_ROOT
    / "data"
    / "eval"
    / "20261229"
    / "dec16-29"
    / "working"
    / "coverage.sqlite3"
)
DEFAULT_DATASET = (
    PROJECT_ROOT / "data" / "eval" / "20261230" / "online-role-updates" / "dataset"
)
DEFAULT_BIOS = (
    PROJECT_ROOT
    / "data"
    / "eval"
    / "20261230"
    / "online-role-updates"
    / "player-bios"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data" / "eval" / "20261230" / "online-role-updates" / "cases"
)
DEFAULT_PLAN = (
    PROJECT_ROOT
    / "implementation"
    / "evaluation-run-20261230"
    / "online-role-updates"
    / "evaluation-plan.md"
)
MODULE_PATH = PROJECT_ROOT / "model" / "online_cohorts.py"
OUTCOME_DATE_MIN = "2025-10-21"
OUTCOME_DATE_MAX = "2026-12-28"
MANIFEST_VERSION = "online-role-updates-cases-1"

REQUIRED_CASE_FIELDS = (
    "caseId",
    "outcomeId",
    "origin",
    "targetDate",
    "gameId",
    "playerId",
    "team",
    "league",
    "season",
    "seed",
    "scoringWeights",
    "caseWeight",
    "leadOffsetDays",
    "block",
    "blockPriorFitOrigin",
    "fixedThroughDate",
    "anchorKind",
    "anchorEventDate",
    "trueRookie",
    "firstSeasonYear",
    "priorVerifiedAppearances",
    "debut",
    "earlyBucket",
    "injuryReturn",
    "absenceEpisodeId",
    "returnHorizon",
    "absenceLengthGames",
    "absenceLengthBucket",
    "roleChange",
    "roleDirection",
    "roleForecastIndex",
    "roleTriggerDate",
    "roleTriggerTypes",
    "trailingMinutesMean",
    "trailingOpportunityMean",
    "oneGameSpike",
    "overtimeTrigger",
    "hotShootingTrigger",
    "teammateAbsenceOpening",
    "stableRole",
    "sustainedOpeningStart",
    "starterEvidenceAvailable",
)

MAIN_COHORTS = (
    "trueRookie",
    "earlyRookie",
    "debut",
    "injuryReturn",
    "roleChange",
    "oneGameSpike",
    "overtimeTrigger",
    "hotShootingTrigger",
    "teammateAbsenceOpening",
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def rel(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def open_gzip_text(path: Path):
    raw = open(path, "wb")
    gz = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)
    text = io.TextIOWrapper(gz, encoding="utf-8", newline="\n")
    return raw, gz, text


def close_gzip_text(handles) -> None:
    raw, gz, text = handles
    try:
        text.flush()
    finally:
        try:
            text.close()
        finally:
            try:
                gz.close()
            finally:
                raw.close()


def open_gzip_bytes(path: Path):
    raw = open(path, "wb")
    gz = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)
    return raw, gz


def close_gzip_bytes(handles) -> None:
    raw, gz = handles
    try:
        gz.close()
    finally:
        raw.close()


def write_json_line(handle, record: Mapping[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    handle.write("\n")


def read_dataset_manifest(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------


def load_outcomes_and_copy(
    dataset_dir: Path,
    output_tmp: Path,
    *,
    compact_outcomes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Read dataset outcomes, copy raw qualifying lines, build compact rows."""
    source = dataset_dir / "outcomes.jsonl.gz"
    stats = Counter()
    handles = open_gzip_bytes(output_tmp)
    try:
        with gzip.open(source, "rb") as reader:
            for raw_line in reader:
                if not raw_line.strip():
                    continue
                stats["datasetOutcomesRead"] += 1
                record = json.loads(raw_line.decode("utf-8"))
                target = str(record.get("targetDate") or "")[:10]
                if not target or not (OUTCOME_DATE_MIN <= target <= OUTCOME_DATE_MAX):
                    stats["outcomesOutsideCopyWindow"] += 1
                    continue
                handles[1].write(raw_line)
                stats["outcomesCopied"] += 1
                box = record.get("boxScore") if isinstance(record.get("boxScore"), dict) else {}
                compact_outcomes.append(
                    {
                        "outcomeId": str(record.get("outcomeId")),
                        "gameId": str(record.get("gameId")),
                        "playerId": str(record.get("playerId")),
                        "targetDate": target,
                        "team": (
                            str(record.get("team"))
                            if record.get("team") is not None
                            else None
                        ),
                        "played": oc.outcome_is_played(record),
                        "positiveMinutes": record.get("positiveMinutes"),
                        "playedVerified": record.get("playedVerified"),
                        "starter": (
                            record.get("starter")
                            if isinstance(record.get("starter"), bool)
                            else None
                        ),
                        "minutes": record.get("minutes"),
                        "resultState": record.get("resultState"),
                        "boxScore": box,
                    }
                )
    finally:
        close_gzip_bytes(handles)
    return dict(stats)


def build_final_participation(
    outcomes: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build grouping structures from compact final outcomes."""
    outcomes_by_game: dict[str, list[dict[str, Any]]] = defaultdict(list)
    outcomes_by_game_player: dict[tuple[str, str], dict[str, Any]] = {}
    played_game_ids: dict[str, set[str]] = defaultdict(set)
    played_dates: dict[str, list[str]] = defaultdict(list)
    final_played_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for outcome in outcomes:
        game = outcome["gameId"]
        player = outcome["playerId"]
        outcomes_by_game[game].append(outcome)
        outcomes_by_game_player[(game, player)] = outcome
        if not outcome["played"]:
            continue
        played_game_ids[player].add(game)
        day = outcome["targetDate"]
        played_dates[player].append(day)
        box = outcome.get("boxScore") or {}
        fga = box.get("fga")
        fgm = box.get("fgm")
        fg3m = box.get("fg3m")
        fg3a = box.get("fg3a")
        fta = box.get("fta")
        ast = box.get("ast")
        opportunity = None
        if fga is not None and fta is not None and ast is not None:
            try:
                opportunity = float(fga) + 0.44 * float(fta) + float(ast)
            except (TypeError, ValueError):
                opportunity = None
        minutes = outcome.get("minutes")
        final_played_rows[player].append(
            {
                "playerId": player,
                "gameId": game,
                "date": day,
                "team": outcome.get("team"),
                "minutes": float(minutes) if minutes is not None else None,
                "opportunity": opportunity,
                "fga": fga,
                "fgm": fgm,
                "fg3m": fg3m,
                "fg3a": fg3a,
                "fta": fta,
                "ast": ast,
                "starter": outcome.get("starter"),
            }
        )
    for player, rows in final_played_rows.items():
        rows.sort(key=lambda row: (row["date"], row["gameId"]))
    for player, dates in played_dates.items():
        dates.sort()
    return {
        "outcomes_by_game": dict(outcomes_by_game),
        "outcomes_by_game_player": outcomes_by_game_player,
        "played_game_ids": {key: set(value) for key, value in played_game_ids.items()},
        "played_dates": {key: list(value) for key, value in played_dates.items()},
        "final_played_rows": {key: list(value) for key, value in final_played_rows.items()},
    }


def load_cases(
    dataset_dir: Path,
) -> dict[str, Any]:
    """Read dataset cases, keep scored eligible compact records by origin."""
    source = dataset_dir / "cases.jsonl.gz"
    by_origin: dict[str, list[dict[str, Any]]] = defaultdict(list)
    stats = Counter()
    with gzip.open(source, "rt", encoding="utf-8") as reader:
        for line in reader:
            if not line.strip():
                continue
            stats["datasetCasesRead"] += 1
            record = json.loads(line)
            target = str(record.get("targetDate") or "")[:10]
            block = oc.block_for_date(target)
            if block is None or block == "warmup":
                if block == "warmup":
                    stats["excludedWarmupCases"] += 1
                else:
                    stats["excludedOutsideBlockCases"] += 1
                continue
            origin = str(record.get("origin") or "")
            lead = record.get("originLeadOffsetDays")
            lead = int(lead) if isinstance(lead, (int, float)) and not isinstance(lead, bool) else None
            try:
                origin_dt = datetime.fromisoformat(origin.replace("Z", "+00:00"))
                target_day = date.fromisoformat(target)
            except (TypeError, ValueError):
                stats["excludedIneligibleOriginCases"] += 1
                continue
            if origin_dt.tzinfo is None or origin_dt.utcoffset() != timedelta(0):
                stats["excludedIneligibleOriginCases"] += 1
                continue
            if (
                lead not in (1, 3, 7)
                or origin_dt.hour != 12
                or origin_dt.minute != 0
                or origin_dt.second != 0
                or origin_dt.date() != target_day - timedelta(days=lead)
                or not (origin_dt.date().isoformat() < target)
            ):
                stats["excludedIneligibleOriginCases"] += 1
                continue
            compact = {
                "caseId": str(record.get("caseId")),
                "outcomeId": str(record.get("outcomeId")),
                "origin": origin,
                "targetDate": target,
                "gameId": str(record.get("gameId")),
                "playerId": str(record.get("playerId")),
                "team": (
                    str(record.get("team")) if record.get("team") is not None else None
                ),
                "league": str(record.get("league")),
                "season": str(record.get("season")),
                "seed": record.get("seed"),
                "scoringWeights": record.get("scoringWeights") or {},
                "caseWeight": record.get("caseWeight"),
                "leadOffsetDays": lead,
                "block": block,
            }
            by_origin[origin].append(compact)
            stats["scoredCasesRead"] += 1
            stats[f"scoredCasesRead:{block}"] += 1
    return {"byOrigin": dict(by_origin), "stats": dict(stats)}


# ---------------------------------------------------------------------------
# Lookup wrapper for lazy origin-known played histories
# ---------------------------------------------------------------------------


class _LazyPlayedLookup:
    """Mapping-like object exposing only ``get`` for teammate prior-5 lookups."""

    __slots__ = ("_getter",)

    def __init__(self, getter):
        self._getter = getter

    def get(self, key, default=None):
        return self._getter(key)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--bios", type=Path, default=DEFAULT_BIOS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument(
        "--wait-for-bios-seconds",
        type=int,
        default=0,
        help="poll for bios.jsonl.gz + manifest.json before degrading (default 0)",
    )
    parser.add_argument(
        "--max-origins",
        type=int,
        default=0,
        help="debug only: process only the first N scored origins (0 = all)",
    )
    args = parser.parse_args(argv)

    started = time.perf_counter()
    primary_weights = oc.primary_weights()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_cases = output_dir / "cases.jsonl.gz.tmp"
    tmp_outcomes = output_dir / "outcomes.jsonl.gz.tmp"
    tmp_episodes = output_dir / "episodes.jsonl.gz.tmp"
    tmp_manifest = output_dir / "manifest.json.tmp"

    # ---- bios (wait/poll then degrade gracefully) -------------------------
    deadline = time.time() + max(0, int(args.wait_for_bios_seconds))
    while True:
        bios, bios_manifest, bios_cov = oc.load_bios(args.bios)
        if (bios_cov["biosFound"] and bios_cov["manifestFound"]) or time.time() >= deadline:
            break
        time.sleep(2.0)
    bio_summary = oc.bios_coverage(bios, bios_manifest)

    # ---- load outcomes (and raw-copy) -------------------------------------
    compact_outcomes: list[dict[str, Any]] = []
    outcome_stats = load_outcomes_and_copy(
        args.dataset, tmp_outcomes, compact_outcomes=compact_outcomes
    )
    outcomes_by_block_cases = Counter()
    for outcome in compact_outcomes:
        block = oc.block_for_date(outcome["targetDate"])
        outcomes_by_block_cases[block or "outside_blocks"] += 1
    participation = build_final_participation(compact_outcomes)
    outcomes_by_game = participation["outcomes_by_game"]
    outcomes_by_game_player = participation["outcomes_by_game_player"]
    played_game_ids = participation["played_game_ids"]
    played_dates = participation["played_dates"]
    final_played_rows = participation["final_played_rows"]
    print(
        f"[prepare] outcomes loaded={len(compact_outcomes)} "
        f"played={sum(1 for item in compact_outcomes if item['played'])} "
        f"elapsed={time.perf_counter() - started:.1f}s",
        flush=True,
    )

    # ---- load cases -------------------------------------------------------
    cases_info = load_cases(args.dataset)
    cases_by_origin = cases_info["byOrigin"]
    case_stats = cases_info["stats"]
    all_origins = sorted(cases_by_origin)
    origins = all_origins[: args.max_origins] if args.max_origins > 0 else all_origins
    scored_cases = sum(len(cases_by_origin[origin]) for origin in origins)
    print(
        f"[prepare] cases read={case_stats['scoredCasesRead']} "
        f"scored origins={len(all_origins)} processing={len(origins)} "
        f"processing_cases={scored_cases} elapsed={time.perf_counter() - started:.1f}s",
        flush=True,
    )

    # ---- DB (read-only) ---------------------------------------------------
    db_path = args.db.expanduser().resolve()
    if not db_path.is_file():
        raise SystemExit(f"database not found: {db_path}")
    con = sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True, timeout=60.0)
    con.execute("PRAGMA query_only = ON")
    try:
        team_calendars = oc.load_db_team_calendars(con)
        overtime_games = oc.load_overtime_games(con)
        absence_report = oc.load_absence_report_rows(con)
        print(
            f"[prepare] db calendars={len(team_calendars)} overtime_games="
            f"{sum(1 for value in overtime_games.values() if value > 0)} "
            f"absence_report_rows={len(absence_report['rows'])} "
            f"elapsed={time.perf_counter() - started:.1f}s",
            flush=True,
        )

        # ---- absence episodes (include excluded runs for origin state) ----
        player_season_teams = oc.build_player_season_teams(compact_outcomes)
        absence_games_result = oc.build_absence_games(
            absence_report["rows"], played_game_ids
        )
        absence_games = absence_games_result["absenceGames"]
        episode_result = oc.build_absence_episodes(
            team_calendars,
            absence_games,
            played_game_ids,
            played_dates,
            player_season_teams,
        )
        absence_episodes = episode_result["episodes"]
        episodes_by_player: dict[str, list[dict[str, Any]]] = defaultdict(list)
        horizon_map: dict[tuple[str, str], dict[str, Any]] = {}
        linked_map: dict[tuple[str, str], dict[str, Any]] = {}
        horizon_conflicts = 0
        linked_conflicts = 0
        for episode in absence_episodes:
            episodes_by_player[episode["playerId"]].append(episode)
            if not episode["included"]:
                continue
            for horizon_index, game in enumerate(episode["horizonGames"]):
                key = (episode["playerId"], game["gameId"])
                if key in horizon_map:
                    horizon_conflicts += 1
                    continue
                horizon_map[key] = {
                    "episode": episode,
                    "returnHorizon": horizon_index,
                }
            for game_id in episode["linkedGameIds"]:
                key = (episode["playerId"], game_id)
                if key in horizon_map:
                    continue
                if key in linked_map:
                    linked_conflicts += 1
                    continue
                linked_map[key] = {"episode": episode}
        # Report-gap / team-change diagnostics.
        report_row_keys = {
            (row["playerId"], row["gameId"]) for row in absence_report["rows"]
        }
        unreported_dnp = 0
        unreported_dnp_adjacent = 0
        for (player_id, season), info in player_season_teams.items():
            calendar = team_calendars.get((info["team"], season), [])
            played = played_game_ids.get(player_id, set())
            absent = absence_games.get(player_id, set())
            for index, game in enumerate(calendar):
                game_id = game["gameId"]
                if game_id in played or game_id in absent:
                    continue
                unreported_dnp += 1
                previous_absent = (
                    index > 0 and calendar[index - 1]["gameId"] in absent
                )
                next_absent = (
                    index + 1 < len(calendar) and calendar[index + 1]["gameId"] in absent
                )
                if previous_absent or next_absent:
                    unreported_dnp_adjacent += 1
        report_rows_other_team = 0
        report_players_without_season_team = 0
        for row in absence_report["rows"]:
            season = oc.season_year_for_date(row["gameDate"])
            info = player_season_teams.get((row["playerId"], season))
            if info is None:
                report_players_without_season_team += 1
            elif row["team"] is not None and row["team"] != info["team"]:
                report_rows_other_team += 1
        multi_team_seasons = sum(
            1 for info in player_season_teams.values() if info.get("multiTeam")
        )
        absence_diag = {
            "reportLoader": absence_report["stats"],
            "reportToAbsenceGames": absence_games_result["stats"],
            "reportRowsForPlayedGames": absence_games_result["stats"].get(
                "reportRowsForPlayedGames", 0
            ),
            "unreportedDnpTeamGames": unreported_dnp,
            "unreportedDnpAdjacentToReportedRun": unreported_dnp_adjacent,
            "reportRowsForNonPrimaryTeam": report_rows_other_team,
            "reportPlayersWithoutSeasonTeam": report_players_without_season_team,
            "playerSeasons": len(player_season_teams),
            "multiTeamPlayerSeasons": multi_team_seasons,
            "horizonConflicts": horizon_conflicts,
            "linkedConflicts": linked_conflicts,
        }
        print(
            f"[prepare] absence episodes total={len(absence_episodes)} "
            f"included={sum(1 for ep in absence_episodes if ep['included'])} "
            f"multi_team_seasons={multi_team_seasons} "
            f"elapsed={time.perf_counter() - started:.1f}s",
            flush=True,
        )

        # ---- sustained start labels from final outcomes -------------------
        sustained_map: dict[str, bool | None] = {}
        for player_id, rows in final_played_rows.items():
            sustained_map[player_id] = oc.sustained_opening_start(rows)

        # ---- role episodes collector --------------------------------------
        role_episode_seen: dict[tuple[str, str, str], dict[str, Any]] = {}
        horizon_case_counts: Counter = Counter()
        episode_case_counts: Counter = Counter()

        # ---- manifest accumulators ----------------------------------------
        cases_by_block: Counter = Counter()
        outcomes_by_block: dict[str, set[str]] = defaultdict(set)
        cohort_cases: Counter = Counter()
        cohort_outcomes: dict[str, set[str]] = defaultdict(set)
        block_cohort_cases: Counter = Counter()
        block_cohort_outcomes: dict[tuple[str, str], set[str]] = defaultdict(set)
        overlap_cases: Counter = Counter()
        overlap_outcomes: dict[tuple[str, str], set[str]] = defaultdict(set)
        anchor_cases: Counter = Counter()
        anchor_outcomes: dict[str, set[str]] = defaultdict(set)
        bio_case_counts = Counter()
        leakage = Counter()
        starter_available_by_block = Counter()
        role_trigger_type_cases = Counter()
        block_prior_fit_dates = {
            name: oc.block_prior_fit_date(name) for name in oc.SCORED_BLOCKS
        }
        expected_block_start = {
            name: (date.fromisoformat(oc.block_prior_fit_date(name)) - timedelta(days=1)).isoformat()
            for name in oc.SCORED_BLOCKS
        }
        origin_mixed_seasons = 0
        origin_nonstandard_bounds = 0
        origin_known_row_total = 0
        origin_evidence_calls = 0

        # ---- open evidence index and process cases by origin --------------
        index = replay.EvidenceIndex(con)
        print(
            f"[prepare] EvidenceIndex built elapsed={time.perf_counter() - started:.1f}s",
            flush=True,
        )
        case_handles = open_gzip_text(tmp_cases)
        try:
            for origin_number, origin in enumerate(origins, start=1):
                origin_cases = cases_by_origin[origin]
                origin_cases.sort(
                    key=lambda item: (
                        item["targetDate"],
                        item["gameId"],
                        item["playerId"],
                        item["caseId"],
                    )
                )
                leagues = {item["league"] for item in origin_cases}
                seasons = {item["season"] for item in origin_cases}
                if len(seasons) > 1:
                    origin_mixed_seasons += 1
                league = origin_cases[0]["league"] if len(leagues) == 1 else None
                season = origin_cases[0]["season"] if len(seasons) == 1 else None
                origin_day = origin[:10]
                origin_bound = replay.known_date_bound(origin, origin_day, policy="strict")
                if origin_bound != origin_day:
                    origin_nonstandard_bounds += 1
                histories = oc.origin_histories(
                    index,
                    origin,
                    fallback_weights=primary_weights,
                    target_date=origin_day,
                    league=league,
                    season=season,
                )
                origin_evidence_calls += 1
                if hasattr(index, "cache"):
                    index.cache.clear()
                played_cache: dict[str, list[dict[str, Any]]] = {}

                def get_played(player_id: str) -> list[dict[str, Any]]:
                    rows = played_cache.get(player_id)
                    if rows is None:
                        rows = oc.normalize_played_rows(histories.get(player_id) or [])
                        played_cache[player_id] = rows
                        nonlocal origin_known_row_total
                        origin_known_row_total += len(rows)
                    return rows

                played_lookup = _LazyPlayedLookup(get_played)
                role_cache: dict[str, dict[str, Any]] = {}
                control_cache: dict[str, dict[str, Any]] = {}
                absence_state_cache: dict[str, dict[str, Any]] = {}
                teammate_game_cache: dict[tuple[str, str | None], bool] = {}

                for case in origin_cases:
                    player_id = case["playerId"]
                    target_date = case["targetDate"]
                    block = case["block"]
                    played = get_played(player_id)
                    prior_count = len(played)

                    role = role_cache.get(player_id)
                    if role is None:
                        role = oc.role_event_summary(played)
                        role_cache[player_id] = role
                    control = control_cache.get(player_id)
                    if control is None:
                        trigger_row = played[-1] if played else None
                        if trigger_row is not None:
                            trigger_key = (
                                trigger_row["gameId"],
                                trigger_row.get("team"),
                            )
                            teammate_absence = teammate_game_cache.get(trigger_key)
                            if teammate_absence is None:
                                teammate_absence = oc.teammate_absence_opening(
                                    trigger_row,
                                    outcomes_by_game.get(trigger_row["gameId"], []),
                                    played_lookup,
                                    trigger_team=trigger_row.get("team"),
                                )
                                teammate_game_cache[trigger_key] = teammate_absence
                        else:
                            teammate_absence = False
                        control = oc.control_event_summary(
                            played,
                            overtime_by_game=overtime_games,
                            teammate_absence_override=teammate_absence,
                        )
                        control_cache[player_id] = control
                    absence_state = absence_state_cache.get(player_id)
                    if absence_state is None:
                        absence_state = oc.absence_state_at_origin(
                            episodes_by_player.get(player_id, ()),
                            origin_bound,
                            played,
                        )
                        absence_state_cache[player_id] = absence_state

                    bio = oc.bio_labels(bios, player_id, target_date)
                    true_rookie = bool(bio["trueRookie"])
                    early_bucket = oc.early_bucket(true_rookie, prior_count)
                    debut = bool(true_rookie and prior_count == 0)
                    early_rookie = bool(true_rookie and prior_count <= oc.EARLY_ROOKIE_MAX_PRIOR)
                    sustained = sustained_map.get(player_id) if true_rookie else None

                    horizon = horizon_map.get((player_id, case["gameId"]))
                    linked = linked_map.get((player_id, case["gameId"]))
                    episode_info = horizon or linked
                    episode = episode_info["episode"] if episode_info else None
                    injury_return = horizon is not None
                    return_horizon = horizon["returnHorizon"] if horizon else None
                    absence_episode_id = episode["episodeId"] if episode else None
                    absence_length = episode["absenceLengthGames"] if episode else None
                    absence_bucket = episode["absenceLengthBucket"] if episode else None
                    absence_return_date = episode.get("returnDate") if episode else None
                    if episode is not None:
                        episode_case_counts[episode["episodeId"]] += 1
                        if injury_return:
                            horizon_case_counts[(episode["episodeId"], return_horizon)] += 1

                    role_trigger_date = role["roleTriggerDate"] if role["roleChange"] else None
                    absence_start = (
                        absence_state.get("absenceStartDate")
                        if absence_state.get("found")
                        else None
                    )
                    anchor = oc.select_anchor(
                        role_trigger_date=role_trigger_date,
                        absence_start_date=absence_start,
                        true_rookie=true_rookie,
                        prior_verified_appearances=prior_count,
                        block_prior_fit_date=oc.block_prior_fit_date(block),
                        played_dates=[row["date"] for row in played],
                    )
                    fixed_through = anchor["fixedThroughDate"]
                    anchor_kind = anchor["anchorKind"]
                    anchor_event_date = anchor["anchorEventDate"]
                    role_change = bool(role["roleChange"])
                    one_spike = bool(control.get("oneGameSpike"))
                    stable = oc.stable_role(
                        true_rookie=true_rookie,
                        prior_verified_appearances=prior_count,
                        injury_return=injury_return,
                        role_change=role_change,
                        one_game_spike=one_spike,
                    )
                    starter_available = bool(role.get("starterEvidenceAvailable"))

                    # Leakage / consistency checks.
                    if fixed_through is not None and not (fixed_through < origin_day):
                        leakage["fixedThroughDateNotBeforeOrigin"] += 1
                    if anchor_event_date is not None and not (anchor_event_date < origin_day):
                        leakage["anchorEventDateNotBeforeOrigin"] += 1
                    if role_trigger_date is not None and not (role_trigger_date < origin_day):
                        leakage["roleTriggerDateNotBeforeOrigin"] += 1
                    if role_change and prior_count < oc.ROLE_MIN_PRIOR_PLAYED:
                        leakage["roleChangeWithTooFewPrior"] += 1
                    if anchor_kind == "block_start" and fixed_through != expected_block_start[block]:
                        leakage["blockStartFixedThroughMismatch"] += 1
                    if anchor_kind == "career_start" and fixed_through is not None:
                        leakage["careerStartWithFixedThrough"] += 1
                    if anchor_kind == "injury_return" and not (absence_state.get("found")):
                        leakage["injuryReturnAnchorWithoutOriginState"] += 1
                    if anchor_kind == "role_change" and not role_change:
                        leakage["roleAnchorWithoutRoleChange"] += 1
                    if return_horizon is not None and not (0 <= return_horizon <= 5):
                        leakage["returnHorizonOutOfRange"] += 1
                    if control.get("controlTriggerDate") is not None and not (
                        control["controlTriggerDate"] < origin_day
                    ):
                        leakage["controlTriggerNotBeforeOrigin"] += 1
                    if origin_bound != origin_day and fixed_through is not None and not (
                        fixed_through < origin_bound
                    ):
                        leakage["fixedThroughNotBeforeKnownBound"] += 1

                    record = {
                        "recordType": "onlineCase",
                        "caseId": case["caseId"],
                        "outcomeId": case["outcomeId"],
                        "origin": case["origin"],
                        "targetDate": target_date,
                        "gameId": case["gameId"],
                        "playerId": player_id,
                        "team": case["team"],
                        "league": case["league"],
                        "season": case["season"],
                        "seed": case["seed"],
                        "scoringWeights": case["scoringWeights"],
                        "caseWeight": case["caseWeight"],
                        "leadOffsetDays": case["leadOffsetDays"],
                        "block": block,
                        "blockPriorFitOrigin": oc.BLOCKS[block]["priorFitOrigin"],
                        "fixedThroughDate": fixed_through,
                        "anchorKind": anchor_kind,
                        "anchorEventDate": anchor_event_date,
                        "originDate": origin_day,
                        "knownDateBound": origin_bound,
                        "trueRookie": true_rookie,
                        "bioAvailable": bool(bio["bioAvailable"]),
                        "firstSeasonYear": bio["firstSeasonYear"],
                        "firstSeasonYearSource": bio["firstSeasonYearSource"],
                        "priorVerifiedAppearances": prior_count,
                        "debut": debut,
                        "earlyBucket": early_bucket,
                        "earlyRookie": early_rookie,
                        "injuryReturn": injury_return,
                        "absenceEpisodeId": absence_episode_id,
                        "returnHorizon": return_horizon,
                        "absenceLengthGames": absence_length,
                        "absenceLengthBucket": absence_bucket,
                        "absenceReturnDate": absence_return_date,
                        "roleChange": role_change,
                        "roleDirection": role["roleDirection"],
                        "roleForecastIndex": role["roleForecastIndex"],
                        "roleTriggerDate": role_trigger_date,
                        "roleTriggerGameId": role["roleTriggerGameId"],
                        "roleTriggerTypes": list(role["roleTriggerTypes"]),
                        "roleTriggerType": role["roleTriggerType"],
                        "trailingMinutesMean": role["trailingMinutesMean"],
                        "trailingOpportunityMean": role["trailingOpportunityMean"],
                        "roleTrailingMinutesMean": role["roleTrailingMinutesMean"],
                        "roleTrailingOpportunityMean": role["roleTrailingOpportunityMean"],
                        "oneGameSpike": one_spike,
                        "overtimeTrigger": bool(control.get("overtimeTrigger")),
                        "hotShootingTrigger": bool(control.get("hotShootingTrigger")),
                        "teammateAbsenceOpening": bool(
                            control.get("teammateAbsenceOpening")
                        ),
                        "controlTriggerDate": control.get("controlTriggerDate"),
                        "controlTriggerGameId": control.get("controlTriggerGameId"),
                        "controlTriggerTypes": list(control.get("controlTriggerTypes") or []),
                        "controlTrailingMinutesMean": control.get(
                            "controlTrailingMinutesMean"
                        ),
                        "controlTrailingOpportunityMean": control.get(
                            "controlTrailingOpportunityMean"
                        ),
                        "stableRole": stable,
                        "sustainedOpeningStart": sustained,
                        "starterEvidenceAvailable": starter_available,
                        "absenceStateFound": bool(absence_state.get("found")),
                        "absenceStateActiveRun": bool(absence_state.get("activeRun")),
                        "absenceStateRecentReturn": bool(
                            absence_state.get("recentReturn")
                        ),
                        "absenceStateEpisodeId": absence_state.get("episodeId"),
                        "absenceStateAbsenceStartDate": absence_state.get(
                            "absenceStartDate"
                        ),
                        "absenceStateAppearancesSinceReturn": absence_state.get(
                            "appearancesSinceReturn"
                        ),
                    }
                    if anchor_kind == "injury_return":
                        record["anchorEventEpisodeId"] = absence_state.get("episodeId")
                    else:
                        record["anchorEventEpisodeId"] = None
                    write_json_line(case_handles[2], record)

                    # ---- manifest accumulation -------------------------
                    outcome_id = case["outcomeId"]
                    cases_by_block[block] += 1
                    outcomes_by_block[block].add(outcome_id)
                    labels = ["all", f"block:{block}"]
                    if true_rookie:
                        labels.append("trueRookie")
                    if early_rookie:
                        labels.append("earlyRookie")
                    if debut:
                        labels.append("debut")
                    if early_bucket is not None:
                        labels.append(f"earlyBucket:{early_bucket}")
                    if injury_return:
                        labels.append("injuryReturn")
                    if return_horizon is not None:
                        labels.append(f"returnHorizon:{return_horizon}")
                    if absence_bucket is not None:
                        labels.append(f"absenceLengthBucket:{absence_bucket}")
                    if role_change:
                        labels.append("roleChange")
                        labels.append(
                            "roleExpansion"
                            if role["roleDirection"] == "expansion"
                            else "roleContraction"
                        )
                        for trigger_type in role["roleTriggerTypes"]:
                            labels.append(f"roleTriggerType:{trigger_type}")
                            role_trigger_type_cases[trigger_type] += 1
                    if one_spike:
                        labels.append("oneGameSpike")
                    if control.get("overtimeTrigger"):
                        labels.append("overtimeTrigger")
                    if control.get("hotShootingTrigger"):
                        labels.append("hotShootingTrigger")
                    if control.get("teammateAbsenceOpening"):
                        labels.append("teammateAbsenceOpening")
                    if stable:
                        labels.append("stableRole")
                    if sustained is True:
                        labels.append("sustainedOpeningStart")
                    elif sustained is False:
                        labels.append("sustainedOpeningStart:false")
                    if starter_available:
                        labels.append("starterEvidenceAvailable")
                    labels.append(f"anchorKind:{anchor_kind}")
                    if bio["bioAvailable"]:
                        labels.append("bioAvailable")
                    for label in labels:
                        cohort_cases[label] += 1
                        cohort_outcomes[label].add(outcome_id)
                        block_cohort_cases[(block, label)] += 1
                        block_cohort_outcomes[(block, label)].add(outcome_id)
                    main_flags = {
                        "trueRookie": true_rookie,
                        "earlyRookie": early_rookie,
                        "debut": debut,
                        "injuryReturn": injury_return,
                        "roleChange": role_change,
                        "oneGameSpike": one_spike,
                        "overtimeTrigger": bool(control.get("overtimeTrigger")),
                        "hotShootingTrigger": bool(control.get("hotShootingTrigger")),
                        "teammateAbsenceOpening": bool(
                            control.get("teammateAbsenceOpening")
                        ),
                    }
                    true_main = [name for name in MAIN_COHORTS if main_flags.get(name)]
                    for left_index in range(len(true_main)):
                        for right_index in range(left_index + 1, len(true_main)):
                            pair = (true_main[left_index], true_main[right_index])
                            overlap_cases[pair] += 1
                            overlap_outcomes[pair].add(outcome_id)
                    anchor_cases[anchor_kind] += 1
                    anchor_outcomes[anchor_kind].add(outcome_id)
                    bio_case_counts[
                        "bioAvailable" if bio["bioAvailable"] else "bioUnavailable"
                    ] += 1
                    if bio["trueRookie"]:
                        bio_case_counts["trueRookie"] += 1
                    if bio["firstSeasonYearSource"] == "fromYear":
                        bio_case_counts["fromYearFallback"] += 1
                    if player_id == "1631131":
                        bio_case_counts["player1631131Cases"] += 1
                    if starter_available:
                        starter_available_by_block[block] += 1

                    # ---- role episode collection ----------------------
                    if role_change:
                        key = (
                            player_id,
                            role["roleTriggerDate"],
                            role["roleTriggerGameId"],
                        )
                        entry = role_episode_seen.get(key)
                        if entry is None:
                            latest = role["latestEvent"] or {}
                            entry = {
                                "playerId": player_id,
                                "triggerDate": role["roleTriggerDate"],
                                "triggerGameId": role["roleTriggerGameId"],
                                "triggerTypes": list(role["roleTriggerTypes"]),
                                "triggerType": role["roleTriggerType"],
                                "direction": role["roleDirection"],
                                "triggerMinutes": latest.get("minutes"),
                                "triggerOpportunity": latest.get("opportunity"),
                                "triggerOpportunityRate": latest.get(
                                    "opportunityRate"
                                ),
                                "trailingMinutesMean": role["trailingMinutesMean"],
                                "trailingOpportunityMean": role[
                                    "trailingOpportunityMean"
                                ],
                                "team": latest.get("team"),
                                "forecastIndexes": set(),
                                "blocks": set(),
                                "caseCount": 0,
                                "outcomeIds": set(),
                            }
                            role_episode_seen[key] = entry
                        entry["forecastIndexes"].add(role["roleForecastIndex"])
                        entry["blocks"].add(block)
                        entry["caseCount"] += 1
                        entry["outcomeIds"].add(outcome_id)

                if origin_number % 10 == 0 or origin_number == len(origins):
                    print(
                        f"[prepare] origins {origin_number}/{len(origins)} "
                        f"cases_written={sum(cases_by_block.values())} "
                        f"elapsed={time.perf_counter() - started:.1f}s",
                        flush=True,
                    )
        finally:
            close_gzip_text(case_handles)
        print(
            f"[prepare] cases written={sum(cases_by_block.values())} "
            f"elapsed={time.perf_counter() - started:.1f}s",
            flush=True,
        )

        # ---- enrich absence episodes with scored-case counts --------------
        for episode in absence_episodes:
            episode_id = episode["episodeId"]
            episode["scoredCaseCount"] = int(episode_case_counts.get(episode_id, 0))
            episode["scoredHorizonCaseCounts"] = [
                int(horizon_case_counts.get((episode_id, index), 0))
                for index in range(oc.HORIZON_GAME_COUNT)
            ]
            episode["scoredLinkedNonHorizonCaseCount"] = int(
                episode_case_counts.get(episode_id, 0)
                - sum(
                    horizon_case_counts.get((episode_id, index), 0)
                    for index in range(oc.HORIZON_GAME_COUNT)
                )
            )

        # ---- build role episodes from final outcomes ----------------------
        role_episodes: list[dict[str, Any]] = []
        for (player_id, trigger_date, trigger_game_id), entry in sorted(
            role_episode_seen.items()
        ):
            played_rows = final_played_rows.get(player_id, [])
            trigger_index = next(
                (
                    index
                    for index, row in enumerate(played_rows)
                    if row["gameId"] == trigger_game_id
                ),
                None,
            )
            trigger_row = (
                played_rows[trigger_index] if trigger_index is not None else None
            )
            follow_up = (
                played_rows[trigger_index + 1:trigger_index + 1 + 5]
                if trigger_index is not None
                else []
            )
            follow_up_rows = [
                {
                    "date": row["date"],
                    "gameId": row["gameId"],
                    "minutes": row["minutes"],
                    "opportunity": row["opportunity"],
                    "starter": row["starter"],
                }
                for row in follow_up
            ]
            prior_anchor_date = oc.last_played_before(
                [row["date"] for row in played_rows], trigger_date
            )
            final_outcome = outcomes_by_game_player.get((trigger_game_id, player_id))
            trigger_team = (
                trigger_row.get("team")
                if trigger_row is not None
                else (entry.get("team") or (final_outcome or {}).get("team"))
            )
            trigger_control_row = {
                "playerId": player_id,
                "team": trigger_team,
                "date": trigger_date,
                "gameId": trigger_game_id,
            }
            hot_shooting = oc.hot_shooting_trigger(trigger_row or {})
            overtime_periods = int(overtime_games.get(trigger_game_id, 0))
            teammate_absence = oc.teammate_absence_opening(
                trigger_control_row,
                outcomes_by_game.get(trigger_game_id, []),
                final_played_rows,
                trigger_team=trigger_team,
            )
            follow_up_minutes = [
                row["minutes"] for row in follow_up_rows if row["minutes"] is not None
            ]
            follow_up_rates = [
                row["opportunity"] / row["minutes"]
                for row in follow_up_rows
                if row["opportunity"] is not None
                and row["minutes"] is not None
                and row["minutes"] > 0
            ]
            role_episodes.append(
                {
                    "recordType": "roleEpisode",
                    "episodeId": f"role|{player_id}|{trigger_date}|{trigger_game_id}",
                    "playerId": player_id,
                    "season": oc.season_year_for_date(trigger_date),
                    "team": trigger_team,
                    "triggerDate": trigger_date,
                    "triggerGameId": trigger_game_id,
                    "triggerTypes": list(entry["triggerTypes"]),
                    "triggerType": entry["triggerType"],
                    "direction": entry["direction"],
                    "triggerMinutes": (
                        trigger_row["minutes"]
                        if trigger_row is not None
                        else entry.get("triggerMinutes")
                    ),
                    "triggerOpportunity": (
                        trigger_row["opportunity"]
                        if trigger_row is not None
                        else entry.get("triggerOpportunity")
                    ),
                    "triggerOpportunityRate": entry.get("triggerOpportunityRate"),
                    "trailingMinutesMean": entry["trailingMinutesMean"],
                    "trailingOpportunityMean": entry["trailingOpportunityMean"],
                    "priorAnchorDate": prior_anchor_date,
                    "followUpPlayedGames": follow_up_rows,
                    "followUpPlayedCount": len(follow_up_rows),
                    "followUpWindow": 5,
                    "followUpCensored": len(follow_up_rows) < 3,
                    "followUpMeanMinutes": (
                        sum(follow_up_minutes) / len(follow_up_minutes)
                        if follow_up_minutes
                        else None
                    ),
                    "followUpMeanOpportunityRate": (
                        sum(follow_up_rates) / len(follow_up_rates)
                        if follow_up_rates
                        else None
                    ),
                    "flags": {
                        "oneGameSpikeAtTrigger": "minutes_jump_up"
                        in entry["triggerTypes"],
                        "overtimeTrigger": overtime_periods > 0,
                        "hotShootingTrigger": bool(hot_shooting),
                        "teammateAbsenceOpening": bool(teammate_absence),
                    },
                    "overtimePeriods": overtime_periods,
                    "caseCount": entry["caseCount"],
                    "observedForecastIndexes": sorted(entry["forecastIndexes"]),
                    "blocks": sorted(entry["blocks"]),
                }
            )

        # ---- write episodes ----------------------------------------------
        episode_handles = open_gzip_text(tmp_episodes)
        try:
            for episode in absence_episodes:
                write_json_line(episode_handles[2], episode)
            for episode in role_episodes:
                write_json_line(episode_handles[2], episode)
        finally:
            close_gzip_text(episode_handles)
        print(
            f"[prepare] episodes written absence={len(absence_episodes)} "
            f"role={len(role_episodes)} elapsed={time.perf_counter() - started:.1f}s",
            flush=True,
        )

        # ---- close DB -----------------------------------------------------
    finally:
        con.close()

    # ---- validate outputs (read them back) ---------------------------------
    required_missing: Counter = Counter()
    case_count_check = 0
    first_case = None
    with gzip.open(tmp_cases, "rt", encoding="utf-8") as reader:
        for line in reader:
            record = json.loads(line)
            case_count_check += 1
            if first_case is None:
                first_case = record
            for field in REQUIRED_CASE_FIELDS:
                if field not in record:
                    required_missing[field] += 1
    episode_count_check = 0
    absence_count_check = 0
    role_count_check = 0
    with gzip.open(tmp_episodes, "rt", encoding="utf-8") as reader:
        for line in reader:
            record = json.loads(line)
            episode_count_check += 1
            if record.get("recordType") == "absenceEpisode":
                absence_count_check += 1
            elif record.get("recordType") == "roleEpisode":
                role_count_check += 1
    outcome_count_check = 0
    with gzip.open(tmp_outcomes, "rt", encoding="utf-8") as reader:
        for line in reader:
            json.loads(line)
            outcome_count_check += 1
    if required_missing:
        raise SystemExit(f"missing required case fields: {dict(required_missing)}")
    if case_count_check != sum(cases_by_block.values()):
        raise SystemExit(
            f"case count mismatch: read={case_count_check} expected={sum(cases_by_block.values())}"
        )
    if episode_count_check != absence_count_check + role_count_check:
        raise SystemExit("episode recordType count mismatch")
    if outcome_count_check != outcome_stats["outcomesCopied"]:
        raise SystemExit(
            f"outcome count mismatch: read={outcome_count_check} expected={outcome_stats['outcomesCopied']}"
        )

    # ---- output hashes before atomic rename --------------------------------
    output_files = {
        "cases": {
            "path": rel(output_dir / "cases.jsonl.gz"),
            "sha256": sha256_file(tmp_cases),
            "bytes": tmp_cases.stat().st_size,
            "records": case_count_check,
        },
        "outcomes": {
            "path": rel(output_dir / "outcomes.jsonl.gz"),
            "sha256": sha256_file(tmp_outcomes),
            "bytes": tmp_outcomes.stat().st_size,
            "records": outcome_count_check,
        },
        "episodes": {
            "path": rel(output_dir / "episodes.jsonl.gz"),
            "sha256": sha256_file(tmp_episodes),
            "bytes": tmp_episodes.stat().st_size,
            "records": episode_count_check,
        },
    }

    # ---- manifest -----------------------------------------------------------
    dataset_manifest_path = args.dataset / "manifest.json"
    dataset_manifest = read_dataset_manifest(dataset_manifest_path)
    input_hashes = {}
    for name, path in (
        ("database", db_path),
        ("datasetCases", args.dataset / "cases.jsonl.gz"),
        ("datasetOutcomes", args.dataset / "outcomes.jsonl.gz"),
        ("datasetManifest", dataset_manifest_path),
        ("evaluationPlan", args.plan),
        ("prepareScript", SCRIPT_PATH),
        ("onlineCohortsModule", MODULE_PATH),
    ):
        if path is not None and Path(path).is_file():
            input_hashes[name] = {
                "path": rel(Path(path)),
                "sha256": sha256_file(Path(path)),
                "bytes": Path(path).stat().st_size,
            }
        else:
            input_hashes[name] = {"path": rel(Path(path)) if path else None, "sha256": None}
    bios_files = {}
    bios_paths = oc._resolve_bios_paths(args.bios)
    for name, path in (
        ("bios", bios_paths[0]),
        ("biosManifest", bios_paths[1]),
    ):
        if path is not None and Path(path).is_file():
            bios_files[name] = {
                "path": rel(Path(path)),
                "sha256": sha256_file(Path(path)),
                "bytes": Path(path).stat().st_size,
            }
        else:
            bios_files[name] = {"path": rel(Path(path)) if path else None, "sha256": None}
    input_hashes.update(bios_files)

    cohort_payload = {
        label: {
            "cases": int(cohort_cases.get(label, 0)),
            "outcomes": len(cohort_outcomes.get(label, set())),
        }
        for label in sorted(cohort_cases)
    }
    cohorts_by_block = {}
    for block in oc.SCORED_BLOCKS:
        cohorts_by_block[block] = {
            label: {
                "cases": int(block_cohort_cases.get((block, label), 0)),
                "outcomes": len(block_cohort_outcomes.get((block, label), set())),
            }
            for label in sorted(
                label
                for (block_key, label) in block_cohort_cases
                if block_key == block
            )
        }
    overlaps = {
        f"{left}&{right}": {
            "cases": int(overlap_cases.get((left, right), 0)),
            "outcomes": len(overlap_outcomes.get((left, right), set())),
        }
        for (left, right) in sorted(overlap_cases)
    }
    episodes_by_block = defaultdict(Counter)
    for episode in absence_episodes:
        bucket = episode["absenceLengthBucket"]
        if bucket is not None:
            episodes_by_block["absenceLengthBucket"][bucket] += 1
        if episode["included"]:
            episodes_by_block["included"][str(episode["included"])] += 1
            if episode["censored"]:
                episodes_by_block["censorReason"][episode["censorReason"] or "unknown"] += 1
        else:
            episodes_by_block["exclusionReason"][
                episode["exclusionReason"] or "unknown"
            ] += 1
        if episode["included"]:
            for index in range(episode["horizonCount"]):
                episodes_by_block["horizonCount"][str(index)] += 1
    role_episode_summary = Counter()
    for episode in role_episodes:
        role_episode_summary[f"direction:{episode['direction']}"] += 1
        for trigger_type in episode["triggerTypes"]:
            role_episode_summary[f"type:{trigger_type}"] += 1
        if episode["followUpCensored"]:
            role_episode_summary["followUpCensored"] += 1

    manifest = {
        "schemaVersion": MANIFEST_VERSION,
        "generatedAtUtc": utc_now(),
        "runtimeSeconds": round(time.perf_counter() - started, 3),
        "command": [sys.executable, *sys.argv],
        "truncated": bool(args.max_origins > 0),
        "maxOrigins": args.max_origins or None,
        "inputs": input_hashes,
        "datasetManifestSummary": {
            "datasetVersion": dataset_manifest.get("datasetVersion"),
            "caseContractVersion": dataset_manifest.get("caseContractVersion"),
            "outcomeVersion": dataset_manifest.get("outcomeVersion"),
            "caseWeights": dataset_manifest.get("caseWeights"),
            "originRule": dataset_manifest.get("originRule"),
            "league": dataset_manifest.get("league"),
            "scoringVersion": dataset_manifest.get("scoringVersion"),
        },
        "settings": {
            "seasonYearRule": "model.ml_features.season_for_date (July 1 cutoff)",
            "blocks": oc.BLOCKS,
            "scoredBlocks": list(oc.SCORED_BLOCKS),
            "roleTriggerThresholds": {
                "minPriorPlayed": oc.ROLE_MIN_PRIOR_PLAYED,
                "forecastIndexRange": [
                    oc.ROLE_FORECAST_MIN_INDEX,
                    oc.ROLE_FORECAST_MAX_INDEX,
                ],
                "minutesJumpUp": {
                    "prior5MeanMinutesMin": oc.MINUTES_JUMP_UP_PRIOR5_MIN,
                    "minutesMin": oc.MINUTES_JUMP_UP_MINUTES,
                    "deltaOverPrior5": oc.MINUTES_JUMP_UP_DELTA,
                },
                "minutesJumpDown": {
                    "prior5MeanMinutesMin": oc.MINUTES_JUMP_DOWN_PRIOR5_MIN,
                    "minutesMax": oc.MINUTES_JUMP_DOWN_MINUTES,
                    "deltaBelowPrior5": oc.MINUTES_JUMP_DOWN_DELTA,
                },
                "opportunityJumpUp": {
                    "prior8MeanOpportunityMin": oc.OPPORTUNITY_JUMP_UP_PRIOR8_OPP_MIN,
                    "minutesMin": oc.OPPORTUNITY_JUMP_UP_MIN_MINUTES,
                    "rateMultiplierOverPrior8": oc.OPPORTUNITY_JUMP_UP_RATE_MULTIPLIER,
                    "absoluteGuardOpportunityOverPrior8": oc.OPPORTUNITY_JUMP_UP_ABS_GUARD,
                },
                "opportunityJumpDown": {
                    "prior8MeanOpportunityMin": oc.OPPORTUNITY_JUMP_DOWN_PRIOR8_OPP_MIN,
                    "minutesMin": oc.OPPORTUNITY_JUMP_DOWN_MIN_MINUTES,
                    "rateMultiplierOverPrior8": oc.OPPORTUNITY_JUMP_DOWN_RATE_MULTIPLIER,
                    "absoluteGuardOpportunityBelowPrior8": oc.OPPORTUNITY_JUMP_DOWN_ABS_GUARD,
                },
                "starterChange": {
                    "minPrior": oc.STARTER_CHANGE_MIN_PRIOR,
                    "priorStartRateMax": oc.STARTER_CHANGE_PRIOR_START_RATE_MAX,
                    "requiresBooleanStarterEverywhereUsed": True,
                },
                "opportunityDefinition": "fga + 0.44*fta + ast",
                "note": "Tightened thresholds: prior-5/prior-8 baseline floors, relative rate thresholds and absolute +/-3 opportunity guards are all applied (plan updated 2026-12-30, 10:11 local).",
            },
            "controlLabels": {
                "triggerGame": "most recent completed played game in the origin-known history",
                "oneGameSpike": "minutes >= 24 and >= prior-5 mean + 8",
                "overtimeTrigger": "final_game_coverage.evidence_summary.duration.overtimePeriods > 0",
                "hotShootingTrigger": "fg3m >= 4 or (fga >= 10 and fgm/fga >= 0.65)",
                "teammateAbsenceOpening": "a same-team teammate with prior-5 mean minutes >= 28 was DNP in the trigger game; final outcomes decide the DNP, origin-known histories decide the prior-5 mean",
            },
            "absenceRules": {
                "qualifyingStatuses": sorted(oc.ABSENT_STATUSES),
                "publicationRule": "edition published_at < game_date + 1 day UTC (publication-timed, non-strict archive evidence)",
                "runDefinition": "maximal consecutive completed team games on the player's season team calendar where each game is report-confirmed and the player did not play",
                "returnWindowTeamGames": oc.RETURN_WINDOW_TEAM_GAMES,
                "horizons": "h0 = return game, h1..h5 = next five verified positive-minute played appearances; stop at season end or new report-confirmed absence run",
                "buckets": ["1", "2-3", "4-7", "8+"],
                "teamAssociation": "primary team per (player, season) = most final appearance rows; tie-break later last appearance then smallest team ID",
            },
            "anchorRules": {
                "kinds": list(oc.ANCHOR_KINDS),
                "eventAnchor": "most recent of role-trigger date and origin-gated absence-start date",
                "absenceAnchorGate": "absence event used only when an absence run is active before the origin or the return is within the last five origin-known verified played appearances",
                "eventFixedThrough": "last played game strictly before the event (null if none)",
                "careerStart": "true rookie with prior verified appearances <= 5; fixedThroughDate null",
                "blockStart": "fixedThroughDate = block prior-fit origin date - 1 day",
            },
            "originEvidenceCall": "evidence(origin, target_date=origin_date, policy='strict', include_team=False, include_role_events=False, include_injuries=False, include_opportunity=False, include_schedule=False, calibration_mode='none', fallback_weights=PRIMARY)",
            "fallbackWeights": "model.ml_replay.PRIMARY_WEIGHTS",
            "evidenceIndexMode": "one immutable EvidenceIndex per DB connection; evidence called once per distinct origin; index cache cleared between origins",
        },
        "counts": {
            "datasetCasesRead": case_stats.get("datasetCasesRead", 0),
            "excludedWarmupCases": case_stats.get("excludedWarmupCases", 0),
            "excludedOutsideBlockCases": case_stats.get("excludedOutsideBlockCases", 0),
            "excludedIneligibleOriginCases": case_stats.get("excludedIneligibleOriginCases", 0),
            "scoredCasesWritten": case_count_check,
            "scoredDistinctOutcomes": len(
                {
                    case["outcomeId"]
                    for origin in origins
                    for case in cases_by_origin[origin]
                }
            ),
            "scoredOrigins": len(origins),
            "scoredOriginsAvailable": len(all_origins),
            "distinctLeadOffsets": sorted(
                {
                    case["leadOffsetDays"]
                    for origin in origins
                    for case in cases_by_origin[origin]
                }
            ),
            "casesByBlock": {
                block: int(cases_by_block.get(block, 0)) for block in oc.SCORED_BLOCKS
            },
            "distinctOutcomesByBlock": {
                block: len(outcomes_by_block.get(block, set()))
                for block in oc.SCORED_BLOCKS
            },
            "datasetOutcomesRead": outcome_stats.get("datasetOutcomesRead", 0),
            "outcomesCopied": outcome_count_check,
            "outcomesOutsideCopyWindow": outcome_stats.get(
                "outcomesOutsideCopyWindow", 0
            ),
            "outcomesByBlock": {
                block: int(outcomes_by_block_cases.get(block, 0))
                for block in (*oc.SCORED_BLOCKS, "outside_blocks")
            },
            "playedOutcomesCopied": sum(1 for item in compact_outcomes if item["played"]),
            "nonPlayedOutcomesCopied": sum(
                1 for item in compact_outcomes if not item["played"]
            ),
            "episodesWritten": episode_count_check,
            "absenceEpisodesWritten": absence_count_check,
            "roleEpisodesWritten": role_count_check,
        },
        "cohorts": {
            "definitions": {
                "trueRookie": "bio firstSeasonYear == seasonYear(target); fromYear fallback for empty SEASONS; 1631131 unavailable",
                "earlyRookie": "trueRookie and priorVerifiedAppearances <= 5",
                "debut": "trueRookie and priorVerifiedAppearances == 0",
                "earlyBucket": "0 = debut, 1..5 = prior verified appearances for true rookies",
                "injuryReturn": "target game is horizon h0..h5 of an included absence episode (post-hoc grading membership)",
                "roleChange": "origin-known history latest role event 1..5 player-games before target and >= 8 prior played",
                "roleExpansion": "roleChange with any expansion trigger (minutes_jump_up/opportunity_jump_up/starter_change)",
                "roleContraction": "roleChange with only contraction triggers",
                "oneGameSpike": "control trigger (most recent completed played game) is a minutes jump",
                "overtimeTrigger": "control trigger game had overtime",
                "hotShootingTrigger": "control trigger game hot shooting",
                "teammateAbsenceOpening": "same-team teammate with prior-5 mean minutes >= 28 was DNP in control trigger game",
                "stableRole": "not earlyRookie, not injuryReturn, not roleChange, not oneGameSpike",
                "sustainedOpeningStart": "analysis-only: true rookie with >= 3 starts in first 5 career verified played appearances (final outcomes); null if < 3 career rows",
            },
            "casesAndDistinctOutcomes": cohort_payload,
        },
        "cohortsByBlock": cohorts_by_block,
        "cohortOverlaps": overlaps,
        "anchors": {
            "casesAndDistinctOutcomes": {
                kind: {
                    "cases": int(anchor_cases.get(kind, 0)),
                    "outcomes": len(anchor_outcomes.get(kind, set())),
                }
                for kind in sorted(anchor_cases)
            },
            "blockStartFixedThroughDate": expected_block_start,
            "blockPriorFitDates": block_prior_fit_dates,
        },
        "bio": {
            "coverage": bio_summary,
            "caseCounts": dict(bio_case_counts),
            "unavailablePlayer1631131Cases": int(
                bio_case_counts.get("player1631131Cases", 0)
            ),
            "note": "NBA.com player bio evidence is post-hoc identity evidence used only for cohort labels; seasonExp is not used.",
        },
        "absence": {
            "episodeStats": episode_result["stats"],
            "diagnostics": absence_diag,
            "episodesByBucketAndCensor": {
                key: dict(value) for key, value in sorted(episodes_by_block.items())
            },
        },
        "role": {
            "roleEpisodes": len(role_episodes),
            "roleEpisodeStats": dict(sorted(role_episode_summary.items())),
            "roleTriggerTypeCases": dict(sorted(role_trigger_type_cases.items())),
            "episodeIdRule": "role|playerId|triggerDate|triggerGameId",
            "absenceEpisodeIdRule": "abs|playerId|season|firstMissedDate|firstMissedGameId",
        },
        "starterEvidence": {
            "starterEvidenceAvailableCasesByBlock": {
                block: int(starter_available_by_block.get(block, 0))
                for block in oc.SCORED_BLOCKS
            },
            "note": "starter booleans are absent from archived origins before 2026-12-16; starter_change is only detected when the origin-known played history used for the event window carries boolean starters.",
        },
        "leakageChecks": {
            "originEvidencePolicy": "strict noon-UTC date bound; appearances only; calibration none",
            "roleTriggerSource": "origin-known evidence histories only",
            "priorVerifiedAppearancesSource": "origin-known evidence histories only",
            "absenceAnchorGate": "origin-known absence state (active run before origin or return within last 5 origin-known verified played appearances)",
            "fixedThroughDateAlwaysBeforeOrigin": leakage.get(
                "fixedThroughDateNotBeforeOrigin", 0
            )
            == 0,
            "anchorEventDateAlwaysBeforeOrigin": leakage.get(
                "anchorEventDateNotBeforeOrigin", 0
            )
            == 0,
            "roleTriggerDateAlwaysBeforeOrigin": leakage.get(
                "roleTriggerDateNotBeforeOrigin", 0
            )
            == 0,
            "controlTriggerAlwaysBeforeOrigin": leakage.get(
                "controlTriggerNotBeforeOrigin", 0
            )
            == 0,
            "blockStartFixedThroughMatchesPlan": leakage.get(
                "blockStartFixedThroughMismatch", 0
            )
            == 0,
            "careerStartHasNoFixedThrough": leakage.get(
                "careerStartWithFixedThrough", 0
            )
            == 0,
            "violations": dict(sorted(leakage.items())),
            "evidenceCalls": origin_evidence_calls,
            "originKnownPlayedRowsNormalized": origin_known_row_total,
            "originMixedSeasons": origin_mixed_seasons,
            "originNonStandardBounds": origin_nonstandard_bounds,
            "postHocGradingOnlyLabels": [
                "sustainedOpeningStart (final outcomes)",
                "injuryReturn / returnHorizon / absenceEpisodeId / absenceLength* / absenceReturnDate (absence episode horizon membership; anchor event itself is origin-gated)",
                "teammateAbsenceOpening (final outcomes decide the DNP in the trigger game, which is strictly before the origin; prior-5 means are origin-known)",
                "role episode follow-up and flags (final outcomes, grading only)",
            ],
        },
        "outputs": output_files,
        "caveats": [
            "Role triggers use the tightened thresholds in the updated plan: minutes jumps require prior-5 mean floors (>=12 up, >=24 down) and +/-10 minute moves; opportunity jumps require prior-8 mean opportunity floors (>=6 up, >=8 down), relative rate thresholds (x1.50 up, x0.60 down) and the absolute +/-3 opportunity-count guard. Controls keep the original one-game-spike threshold (>=24 and >= prior-5 mean + 8).",
            "Role triggers, prior appearance counts and role/block/career anchors use origin-known evidence histories only; roleTriggerDate, anchorEventDate and fixedThroughDate are all strictly before the origin (verified counts in leakageChecks).",
            "Injury-return cohort membership is a post-hoc grading label (target game in h0..h5). The absence anchor event is gated on origin-known absence state, so h0 cases whose origin precedes the absence run fall back to career_start/block_start instead of using post-origin absence information.",
            "Archived injury reports are non-strict evidence: all editions were observed 2026-12-29; only original publication times are used and a report qualifies when published_at < game_date + 1 day UTC.",
            "Absence runs are built on one primary team per (player, season), chosen by most final appearance rows; multi-team player-seasons (92 in the dataset) and report rows for a non-primary team are counted in absence.diagnostics and may be missed or mis-calendared.",
            "Runs require a report-confirmed Out/Doubtful row for every missed game; unreported DNPs break runs and are counted separately as report gaps. Report rows for games the player ultimately played are counted separately (upgraded/played).",
            "starter booleans are absent from archived origins before 2026-12-16; starter_change triggers therefore appear only where the origin-known played history carries boolean starters, and starterEvidenceAvailable is exported per case.",
            "NBA.com bios are post-hoc identity evidence (fetched 2026-12-30); firstSeasonYear comes from the profile's SEASONS list with a fromYear fallback for five empty-SEASONS 2026 draftees; player 1631131 has no player.info (G League redirect) and is bioAvailable=false/trueRookie=false, reported separately; seasonExp is not used.",
            "sustainedOpeningStart uses final outcomes (analysis-only) and is null for non-true-rookies and true rookies with fewer than three career played rows in the dataset window.",
            "Control flags (oneGameSpike, overtimeTrigger, hotShootingTrigger, teammateAbsenceOpening) use the most recent completed played game in the origin-known history; role fields use the latest role trigger event. trailingMinutesMean/trailingOpportunityMean are role-trigger baselines (null unless roleChange); control* baselines are relative to the control trigger.",
            "Outcomes are copied byte-for-byte from the dataset for target dates 2025-10-21..2026-12-28; 103 outcomes outside the scored blocks are retained for follow-up/persistence.",
            "EvidenceIndex is built once per DB connection and evidence is called once per distinct origin with strict policy, appearances only, calibration_mode='none' and primary fallback weights; the index cache is cleared between origins.",
        ],
    }

    # ---- atomic publish -----------------------------------------------------
    os.replace(tmp_cases, output_dir / "cases.jsonl.gz")
    os.replace(tmp_outcomes, output_dir / "outcomes.jsonl.gz")
    os.replace(tmp_episodes, output_dir / "episodes.jsonl.gz")
    with open(tmp_manifest, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
    os.replace(tmp_manifest, output_dir / "manifest.json")

    print(
        f"[prepare] done cases={case_count_check} outcomes={outcome_count_check} "
        f"episodes={episode_count_check} runtime={time.perf_counter() - started:.1f}s",
        flush=True,
    )
    print(
        "[prepare] cases sha256="
        + output_files["cases"]["sha256"]
        + " outcomes sha256="
        + output_files["outcomes"]["sha256"]
        + " episodes sha256="
        + output_files["episodes"]["sha256"],
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
