"""Python CLI and localhost JSON API for the forecast store."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from contextlib import closing
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import schedule, service, sources, thresholds

LEAGUE = r"[0-9]{1,32}"
PID = r"[0-9]{1,16}"
ROSTER = r"[0-9]{1,5}"


def option(params, name):
    return params.get(name, [None])[0]


def threshold_option(params, name):
    values = params.get(name)
    if not values:
        return None
    return ",".join(str(value) for value in values)


def sleeper_player_ids(params):
    raw = option(params, "sleeperPlayerIds")
    if raw is None:
        return None
    ids = raw.split(",")
    if len(ids) > 100 or not all(re.fullmatch(PID, value) for value in ids):
        raise ValueError("sleeperPlayerIds must be a comma-separated list of up to 100 Sleeper player IDs")
    return list(dict.fromkeys(ids))


def date_range(start, end):
    start = date.fromisoformat(start).isoformat() if start else None
    end = date.fromisoformat(end).isoformat() if end else None
    if start and end and start > end:
        raise ValueError("from must be on or before to")
    return start, end


def read_options(params):
    score = option(params, "scoreToBeat")
    threshold = float(score) if score is not None else None
    if threshold is not None and not math.isfinite(threshold):
        raise ValueError("scoreToBeat must be a finite number")
    week = option(params, "week")
    start, end = date_range(option(params, "from"), option(params, "to"))
    games = option(params, "gameIds")
    selected_ids = None
    if games:
        raw_ids = games.split(",")
        if (len(raw_ids) > 15
                or not all(re.fullmatch(r"[0-9]{10}", g) for g in raw_ids)):
            raise ValueError("gameIds must be a comma-separated list of up to 15 NBA game IDs")
        # Preserve raw order and duplicate tokens so comparison responses can
        # report duplicates explicitly instead of silently deduplicating.
        selected_ids = raw_ids
    fpts_thresholds = thresholds.parse_fpts_thresholds(
        threshold_option(params, "fptsThresholds"))
    minutes_thresholds = thresholds.parse_minutes_thresholds(
        threshold_option(params, "minutesThresholds"))
    return {"threshold": threshold, "week": int(week) if week else None, "start": start, "end": end,
            "selected_ids": selected_ids,
            "fpts_thresholds": fpts_thresholds,
            "minutes_thresholds": minutes_thresholds}


def limit_n(value):
    n = int(value or 10)
    if not 1 <= n <= 100:
        raise ValueError("lastN must be between 1 and 100")
    return n


def history_window(value):
    result = value or "appearances"
    if result not in {"appearances", "teamGames"}:
        raise ValueError("window must be appearances or teamGames")
    return result


def lead_hours(value):
    result = float(value or 0)
    if not math.isfinite(result) or not 0 <= result <= 336:
        raise ValueError("Minimum lead time must be between 0 and 336 hours")
    return result


def aware_now(value):
    if value is None:
        return None
    text = str(value).strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        raise ValueError("--now must include a timezone offset")
    return parsed


def schedule_command(db, options):
    action = options.schedule_action
    if action == "migrate":
        schedule.migrate(db)
        return {"schemaVersion": 1, "tables": [row[0] for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN "
            "('schedule_revisions','matchup_week_boundaries') ORDER BY name")]}
    if action == "parse-nba":
        with options.file.open() as stream:
            parsed = schedule.parse_nba_schedule(json.load(stream))
        return {"season": parsed["season"], "games": len(parsed["games"]),
                "postponed": sum(game["postponed"] for game in parsed["games"]),
                "verifiedTipoffs": sum(bool(game["verifiedTipoff"])
                                       for game in parsed["games"]),
                "gameIds": [game["gameId"] for game in parsed["games"][:5]]}
    if action == "validate-boundaries":
        with options.file.open() as stream:
            payload = json.load(stream)
        return schedule.validate_boundary_payload(
            payload, league=options.league, season=options.season,
            timezone=options.timezone,
            allow_gaps=True if options.allow_gaps else None)
    if action == "import-nba":
        with options.file.open() as stream:
            raw = json.load(stream)
        result = schedule.store_schedule_revision(
            db, raw, source=options.source, known_from=options.known_from,
            season=options.season, revision_id=options.revision_id)
        result.pop("payload", None)
        return result
    if action == "import-boundaries":
        with options.file.open() as stream:
            payload = json.load(stream)
        return schedule.import_boundary_payload(
            db, payload, league=options.league, season=options.season,
            known_from=options.known_from, source=options.source,
            verified=True if options.verified else None,
            revision_id=options.revision_id, observed_at=options.observed_at,
            source_version=options.source_version, timezone=options.timezone,
            allow_gaps=True if options.allow_gaps else None)
    if action == "import-bka-week":
        observations = schedule.load_bka_league_week_observations(options.file)
        payload = schedule.bka_league_week_boundary_payload(
            observations, league=options.league, season=options.season,
            known_from=options.known_from, observed_at=options.observed_at,
            source_version=options.source_version)
        return schedule.import_boundary_payload(
            db, payload, revision_id=options.revision_id)
    if action == "import-fixture":
        return schedule.load_fixture(
            db, options.file, league=options.league, known_from=options.known_from)
    if action == "show":
        return schedule.schedule_state(
            db, league=options.league, season=options.season,
            cutoff=options.cutoff, game_id=options.game_id)
    raise ValueError("Unknown schedule command")


def handler(db_path):
    class API(BaseHTTPRequestHandler):
        def reply(self, data, status=200):
            body = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def reply_error(self, error, status):
            payload = {"error": str(error)}
            code = getattr(error, "code", None)
            if code:
                payload["code"] = str(code)
            details = getattr(error, "details", None)
            if getattr(error, "cli_details", False) and isinstance(details, dict) and details:
                payload["details"] = details
            return self.reply(payload, status)

        def handle_api(self):
            if self.headers.get("Host", "").split(":")[0] not in {"localhost", "127.0.0.1"}:
                return self.reply({"error": "Use a loopback hostname"}, 403)
            url = urlsplit(self.path)
            p = parse_qs(url.query)
            path = url.path.rstrip("/")
            if self.command == "POST":
                match = re.fullmatch(rf"/api/v1/leagues/({LEAGUE})/refresh", path)
                if not match:
                    return self.reply({"error": "Endpoint not found"}, 404)
                if self.headers.get("Origin") or self.headers.get_content_type() != "application/json":
                    return self.reply({"error": "Use a local JSON client for refresh"}, 403)
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096:
                    raise ValueError("Invalid refresh body size")
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict):
                    raise ValueError("Refresh request body must be a JSON object")
                username = request.get("username")
                if not isinstance(username, str) or not 1 <= len(username) <= 64:
                    raise ValueError("A Sleeper username is required")
                selected = request.get("rosterId")
                roster = str(selected) if selected is not None else None
                if roster is not None and not re.fullmatch(ROSTER, roster):
                    raise ValueError("Invalid rosterId")
                retention_days = request.get("retentionDays")
                if retention_days is not None:
                    if (isinstance(retention_days, bool)
                            or not isinstance(retention_days, (int, float))
                            or not math.isfinite(retention_days)
                            or retention_days < 0):
                        raise ValueError("retentionDays must be a non-negative finite number")
                from . import retention
                retention_days = retention.resolve_retention_days(retention_days)
                with closing(service.connect(db_path)) as db:
                    return self.reply(service.refresh(
                        db, match[1], username, roster=roster,
                        retention_days=retention_days))
            if path == "/api/health":
                return self.reply({"status": "ok", "schemaVersion": 1})
            if path == "/api/v1/openapi.json":
                return self.reply(sources.read_json(Path(__file__).with_name("openapi.json")))
            if path == "/api/v1/leagues":
                username = option(p, "username")
                if not username or len(username) > 64:
                    raise ValueError("A Sleeper username is required")
                season = option(p, "season")
                if season is not None and season != "":
                    if not re.fullmatch(r"[0-9]{4}", season):
                        raise ValueError("season must be a four-digit Sleeper season")
                else:
                    season = None
                return self.reply(sources.discover(username, season))
            match = re.fullmatch(rf"/api/v1/leagues/({LEAGUE})/(.+)", path)
            if not match:
                return self.reply({"error": "Endpoint not found"}, 404)
            league, rest = match.groups()
            if rest == "evaluation":
                from .evaluation import evaluate
                reference = option(p, "threshold")
                reference = float(reference) if reference is not None else 22.0
                if not math.isfinite(reference):
                    raise ValueError("threshold must be a finite number")
                with closing(service.connect_readonly(db_path)) as db:
                    return self.reply(evaluate(db, league, option(p, "rosterId"),
                                               lead_hours(option(p, "minimumLeadHours")), reference,
                                               as_of=option(p, "asOf")))
            if rest == "scorecard":
                from .scorecard import scorecard
                start, end = date_range(option(p, "from"), option(p, "to"))
                minimum = option(p, "minimumLeadHours")
                with closing(service.connect_readonly(db_path)) as db:
                    return self.reply(scorecard(
                        db, league, roster=option(p, "rosterId"), start=start, end=end,
                        model=option(p, "modelVersion"), scoring=option(p, "scoringVersion"),
                        min_lead_hours=lead_hours(minimum) if minimum is not None else None,
                        as_of=option(p, "asOf")))
            if rest == "schedule":
                with closing(service.connect_readonly(db_path)) as db:
                    return self.reply(schedule.schedule_state(
                        db, league=league, season=option(p, "season"),
                        cutoff=option(p, "cutoff"), game_id=option(p, "gameId")))
            if rest == "closing":
                with closing(service.connect_readonly(db_path)) as db:
                    return self.reply(service.closing_audit(
                        db, feature_version=option(p, "featureVersion"),
                        as_of=option(p, "asOf")))
            roster_path = re.fullmatch(rf"rosters/({ROSTER})/projections", rest)
            player_path = re.fullmatch(rf"players/({PID})/(projections|history)", rest)
            if not roster_path and not player_path and rest != "players/search":
                return self.reply({"error": "Endpoint not found"}, 404)
            with closing(service.connect_readonly(db_path)) as db:
                value = service.snapshot(db, league, roster_path[1] if roster_path else option(p, "rosterId"),
                                         option(p, "asOf"))
                if roster_path:
                    role_scenario = option(p, "includeRoleScenario")
                    if role_scenario not in (None, "true", "false"):
                        raise ValueError("includeRoleScenario must be true or false")
                    matchup_draws = option(p, "includeMatchupDraws")
                    if matchup_draws not in (None, "true", "false"):
                        raise ValueError("includeMatchupDraws must be true or false")
                    replay_start, _ = date_range(option(p, "matchupReplayStart"), None)
                    schedule_context = option(p, "includeScheduleContext")
                    if schedule_context not in (None, "true", "false"):
                        raise ValueError("includeScheduleContext must be true or false")
                    return self.reply(service.roster_view(
                        value, db=db, sleeper_ids=sleeper_player_ids(p),
                        include_role_scenario=role_scenario == "true",
                        include_matchup_draws=matchup_draws == "true",
                        include_schedule_context=schedule_context != "false",
                        matchup_replay_start=replay_start, **read_options(p)))
                if rest == "players/search":
                    return self.reply({**service.public_meta(value), "matches": service.search(value, option(p, "q") or "")})
                player, action = player_path.groups()
                if action == "history":
                    return self.reply(service.player_history(
                        db, value, player, limit_n(option(p, "lastN")),
                        history_window(option(p, "window")),
                        fpts_thresholds=threshold_option(p, "fptsThresholds"),
                        minutes_thresholds=threshold_option(p, "minutesThresholds")))
                response = {**service.public_meta(value), **service.player_view(
                    value, player, db=db, include_form=True, **read_options(p))}
                return self.reply(service.attach_advanced_context(db, value, player, response))

        def run_api(self):
            try:
                self.handle_api()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except LookupError as error:
                self.reply_error(error, 404)
            except (ValueError, TypeError) as error:
                self.reply_error(error, 400)
            except OSError as error:
                self.reply_error(error, 502)

        do_GET = run_api
        do_POST = run_api

    return API


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(os.getenv("FANTASY_PROJECTIONS_DB", service.DEFAULT_DB)))
    sub = parser.add_subparsers(dest="action", required=True)
    refresh = sub.add_parser("refresh", help="Request a new forecast revision")
    refresh.add_argument("--league", required=True)
    refresh.add_argument("--username", required=True)
    refresh.add_argument("--roster")
    refresh.add_argument("--offline", action="store_true")
    refresh.add_argument("--archive-dir", type=Path, help="Local fantasy-{table}-{season}.parquet files")
    refresh.add_argument("--injury-report", type=Path)
    refresh.add_argument("--reuse-calibration", action="store_true",
                         help="Use the existing eligible calibration or default fallback while refreshing game data and role models")
    refresh.add_argument("--retention-days", type=float,
                         help="Opt-in scorecard draw retention window in days after tipoff; "
                              "default off (env FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS)")
    maintenance = sub.add_parser(
        "maintenance", help="Expire old scorecard full draws and/or compact historical inputs (opt-in; pruning is off by default)")
    maintenance.add_argument("--league", required=True)
    maintenance.add_argument("--roster")
    maintenance.add_argument("--retention-days", type=float,
                             help="Explicit review window in days after tipoff "
                                  "(else FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS)")
    maintenance.add_argument("--input-retention-days", type=float,
                             help="Separate opt-in window in days for expiring historical "
                                  "compact input revisions after their validity end; default off "
                                  "(else FANTASY_PROJECTIONS_COMPACT_INPUT_RETENTION_DAYS)")
    maintenance.add_argument("--input-retention-manifest", type=Path, action="append",
                             help="Frozen training manifest JSON path whose dates pin required "
                                  "compact input revisions (repeatable)")
    maintenance.add_argument("--input-retention-kind", action="append",
                             help="Limit compact-input coverage/expiry to this kind/family "
                                  "(repeatable)")
    maintenance.add_argument("--input-retention-coverage", action="store_true",
                             help="Include compact-input coverage/expiry report (read-only)")
    maintenance.add_argument("--input-retention-as-of",
                             help="As-of timestamp for the compact-input coverage report")
    maintenance.add_argument("--dry-run", action="store_true",
                             help="Report what would expire without modifying the database")
    discover = sub.add_parser("leagues", help="Find NBA leagues by Sleeper username")
    discover.add_argument("--username", required=True)
    discover.add_argument(
        "--season", default=None,
        help="Sleeper season starting year (default: current resolved NBA/Sleeper season)")
    for action in ("projections", "player-lookup", "player-history"):
        command = sub.add_parser(action)
        command.add_argument("--league", required=True)
        command.add_argument("--roster", required=action == "projections")
        command.add_argument("--as-of")
        if action != "projections":
            command.add_argument("--player")
        if action == "player-lookup":
            command.add_argument("--name")
        if action == "player-history":
            command.add_argument("--last-n", default=10)
            command.add_argument("--window", choices=("appearances", "teamGames"), default="appearances")
        else:
            command.add_argument("--score-to-beat")
            command.add_argument("--week")
            command.add_argument("--from", dest="start")
            command.add_argument("--to", dest="end")
            command.add_argument("--game-ids", help="Limit the score comparison to these NBA game IDs")
        command.add_argument(
            "--fpts-thresholds",
            help="Comma-separated inclusive FPTS thresholds (default 20,22,25,30)")
        command.add_argument(
            "--minutes-thresholds",
            help="Comma-separated inclusive minutes thresholds (default 25,30)")
        command.add_argument("--json", action="store_true", help="Output JSON (default)")
    server = sub.add_parser("serve", help="Serve read and refresh APIs on 127.0.0.1")
    server.add_argument("--port", type=int, default=8791)
    backtest = sub.add_parser("backtest", help="Run a chronological played-game comparison")
    backtest.add_argument("--league", required=True)
    backtest.add_argument("--player", action="append", help="NBA ID; repeat to specify a group")
    backtest.add_argument("--games", type=int, default=16)
    backtest.add_argument("--lead-days", type=int, default=0,
                          help="Move the forecast origin back by this many calendar days (0–14)")
    eval_parser = sub.add_parser("evaluate", help="Grade issued forecasts against subsequently verified results")
    eval_parser.add_argument("--league", required=True)
    eval_parser.add_argument("--roster")
    eval_parser.add_argument("--minimum-lead-hours", type=float, default=0)
    eval_parser.add_argument("--as-of", dest="as_of",
                             help="Read-only historical cutoff (timezone-qualified ISO timestamp); defaults to actual evaluation time")
    eval_parser.add_argument("--threshold", type=float, default=22.0,
                             help="Reference scoreToBeat for the legacy thresholdBrier field")
    card = sub.add_parser("scorecard", help="Read the persistent prospective Lock-In scorecard")
    card.add_argument("--league", required=True)
    card.add_argument("--roster")
    card.add_argument("--from", dest="start")
    card.add_argument("--to", dest="end")
    card.add_argument("--model-version")
    card.add_argument("--scoring-version")
    card.add_argument("--minimum-lead-hours")
    card.add_argument("--as-of", dest="as_of",
                      help="Read-only historical cutoff (timezone-qualified ISO timestamp); defaults to actual evaluation time")
    closing_audit = sub.add_parser(
        "closing-audit", help="Audit closing-feature coverage, versions and rejections")
    closing_audit.add_argument("--feature-version")
    readiness_parser = sub.add_parser(
        "part-i-readiness",
        help="Read-only Part I replay evidence and prospective-readiness report")
    readiness_parser.add_argument("--league")
    readiness_parser.add_argument("--roster")
    readiness_parser.add_argument("--now")
    readiness_parser.add_argument("--archive-dir", type=Path)
    readiness_parser.add_argument("--shared-dir", type=Path)
    readiness_parser.add_argument("--classify-sample", type=int, default=0)
    readiness_parser.add_argument("--output", type=Path)
    final_coverage_audit = sub.add_parser(
        "final-coverage-audit",
        help="Audit final-game/player coverage, source provenance and retry backlog")
    final_coverage_audit.add_argument(
        "--game", help="Limit detailed output to one NBA game id")
    sub.add_parser(
        "period-audit",
        help="Audit quarter/period coverage across current, revision and archive data")
    period_backfill = sub.add_parser(
        "period-backfill",
        help="Append reconciled quarter/period evidence as observation-time revisions")
    period_backfill.add_argument(
        "--season", action="append", type=int, default=None,
        help="Archive season to backfill; repeatable (default: stored archive seasons)")
    period_backfill.add_argument(
        "--archive-dir", type=Path,
        help="Local fantasy-{table}-{season}.parquet files")
    period_backfill.add_argument(
        "--now", help="Observation timestamp with timezone (default: current UTC)")
    period_backfill.add_argument(
        "--offline", action="store_true",
        help="Do not fetch archive partitions; requires --archive-dir")
    period_backfill.add_argument(
        "--replace-period-fields", action="store_true",
        help="Drop existing period groups when incoming evidence is missing or unreconciled")
    period_backfill.add_argument(
        "--include-missing", action="store_true",
        help="Also record rows whose incoming period evidence is missing or rejected")
    period_backfill.add_argument(
        "--dry-run", action="store_true",
        help="Report would-patch counts without writing rows or revisions")
    event = sub.add_parser("role-event", help="Record a documented dated role change for future refreshes")
    event.add_argument("--player", required=True, help="NBA player ID")
    event.add_argument("--type", required=True, choices=sorted(service.ROLE_EVENT_TYPES))
    event.add_argument("--effective-date", required=True)
    event.add_argument("--known-from", required=True, help="ISO timestamp with timezone")
    event.add_argument("--end-date")
    event.add_argument("--team")
    event.add_argument("--note")
    event.add_argument(
        "--observed-at",
        help="Actual time this documented event was observed/imported (ISO "
             "timestamp with timezone). Corrections become available from this "
             "time unless --verified-backdated is supplied.")
    event.add_argument(
        "--recorded-at",
        help="Local recording timestamp for the role-event input (defaults to now)")
    event.add_argument(
        "--source",
        help="Source/provenance label (ordinary user input remains unverified)")
    event.add_argument(
        "--verified-backdated", action="store_true",
        help="Explicit independently verified earlier observation; permits an "
             "earlier availability interval following B01 semantics")
    lock = sub.add_parser("lock-in", help="Record, list and finalize local Lock-In decisions")
    lock_sub = lock.add_subparsers(dest="lock_action", required=True)
    lock_record = lock_sub.add_parser("record", help="Save one immutable Lock-In decision")
    lock_record.add_argument("--league", required=True)
    lock_record.add_argument("--roster", required=True)
    lock_record.add_argument("--player", required=True, help="NBA player ID")
    lock_record.add_argument("--week", required=True, help="Positive integer Sleeper week")
    lock_record.add_argument("--decision-at", required=True, help="Timezone-qualified ISO timestamp")
    lock_record.add_argument("--score-to-beat", required=True, help="Finite available score")
    lock_record.add_argument("--game-ids", required=True,
                             help="Comma-separated NBA game IDs preserving leading zeros")
    lock_record.add_argument("--deadline", help="Optional timezone-qualified ISO timestamp")
    lock_record.add_argument("--forecast-issued-at",
                             help="Exact saved snapshot issue time; timezone-qualified ISO")
    lock_record.add_argument("--action", dest="decision_action", choices=("lock", "pass"),
                             help="User action; omission is recorded as unknown")
    lock_record.add_argument("--score-source", choices=("user_entered", "sleeper_verified"),
                             default="user_entered")
    lock_record.add_argument("--eligibility-source", choices=("user_entered", "sleeper_verified"),
                             default="user_entered")
    lock_record.add_argument("--season",
                             help="Optional canonical season start year (e.g. 2026)")
    lock_record.add_argument("--matchup-id",
                             help="Optional explicit canonical matchup identifier")
    lock_record.add_argument("--case-kind", choices=("decision", "fixture", "scheduled_plan"),
                             default="decision",
                             help="Explicit case label; fixture/scheduled_plan are excluded")
    lock_record.add_argument("--case-label",
                             help="Required documenting label for fixture/scheduled_plan cases")
    lock_record.add_argument("--evidence-id", action="append",
                             help="Imported authoritative evidence ID (repeatable)")
    lock_record.add_argument("--revision-of",
                             help="Optional decision ID this record revises")
    lock_list = lock_sub.add_parser("list", help="List decisions, latest results and counts")
    lock_list.add_argument("--league", required=True)
    lock_list.add_argument("--roster")
    lock_list.add_argument("--week", help="Optional positive integer week filter")
    lock_list.add_argument("--decision-id")
    lock_list.add_argument(
        "--as-of",
        help="Optional timezone-qualified historical local cutoff; shows only "
             "decisions recorded by then, the evidence revision/history and "
             "linked source records available by then, and results whose "
             "finalization cutoff is known by then. Result recordedAt remains "
             "its actual execution time; stored results computed later are "
             "labelled reconstructed.")
    lock_finalize = lock_sub.add_parser("finalize", help="Grade one decision against official finals")
    lock_finalize.add_argument("--decision-id", required=True)
    lock_finalize.add_argument(
        "--as-of",
        help="Optional historical local evidence cutoff (default: current "
             "execution time). Selects only decisions recorded and evidence "
             "revisions/linked source records available by then; a decision "
             "recorded later fails explicitly.")
    lock_finalize.add_argument(
        "--persist-replay", action="store_true",
        help="Explicitly persist one distinct historical replay result row")
    lock_grade_as_of = lock_sub.add_parser(
        "grade-as-of",
        help="Read-only historical as-of decision grade with an explicit cutoff")
    lock_grade_as_of.add_argument("--decision-id", required=True)
    lock_grade_as_of.add_argument(
        "--as-of",
        help="Optional timezone-qualified historical local cutoff (default: "
             "execution time). Uses only decision evidence revisions and "
             "linked source records available by then; never synthesizes a "
             "later revision or decision existence.")
    lock_import_evidence = lock_sub.add_parser(
        "import-evidence",
        help="Import dated decision evidence; structurally validated inline/path "
             "records remain self-reported unless a configured capture registry "
             "or verifier independently establishes source provenance")
    lock_import_evidence.add_argument(
        "--file", type=Path, required=True,
        help="JSON evidence object, list, or {evidenceRecords:[...]} batch")
    lock_import_evidence.add_argument(
        "--artifact-root", action="append", default=None,
        help="Path constraint directory for retained-artifact evidence (repeatable; "
             "or set FANTASY_PROJECTIONS_EVIDENCE_ARTIFACT_ROOTS). A caller-chosen "
             "root plus digest does not establish independent verification.")
    lock_import_evidence.add_argument(
        "--capture-registry", type=Path, default=None,
        help="Operator-configured independent capture registry directory "
             "(or set FANTASY_PROJECTIONS_EVIDENCE_CAPTURE_REGISTRY); never "
             "configured by the evidence record")
    lock_list_evidence = lock_sub.add_parser(
        "list-evidence", help="List imported authoritative decision evidence records")
    lock_list_evidence.add_argument("--evidence-id")
    lock_list_evidence.add_argument("--source")
    lock_attach_evidence = lock_sub.add_parser(
        "attach-evidence",
        help="Append a new immutable evidence revision to an existing decision")
    lock_attach_evidence.add_argument("--decision-id", required=True)
    lock_attach_evidence.add_argument("--evidence-id", action="append", required=True)
    schedule_parser = sub.add_parser(
        "schedule", help="Store and inspect schedule revisions and matchup-week boundaries")
    schedule_sub = schedule_parser.add_subparsers(dest="schedule_action", required=True)
    schedule_sub.add_parser("migrate", help="Apply the idempotent schedule migration")
    schedule_show = schedule_sub.add_parser("show", help="Show stored schedule and boundaries")
    schedule_show.add_argument("--league")
    schedule_show.add_argument("--season")
    schedule_show.add_argument("--cutoff")
    schedule_show.add_argument("--game-id")
    schedule_nba = schedule_sub.add_parser("import-nba", help="Import an NBA schedule revision")
    schedule_nba.add_argument("--file", type=Path, required=True)
    schedule_nba.add_argument("--known-from", required=True)
    schedule_nba.add_argument("--source", default="nba_official_schedule")
    schedule_nba.add_argument("--season")
    schedule_nba.add_argument("--revision-id")
    schedule_bound = schedule_sub.add_parser(
        "import-boundaries", help="Import explicit Sleeper matchup-week boundaries")
    schedule_bound.add_argument("--file", type=Path, required=True)
    schedule_bound.add_argument("--league", help="League ID (else payload leagueId)")
    schedule_bound.add_argument("--season", help="Season (else payload season)")
    schedule_bound.add_argument("--known-from", help="Known-from timestamp (else payload knownFrom)")
    schedule_bound.add_argument("--source", help="Boundary source (else payload source)")
    schedule_bound.add_argument("--observed-at", help="Source observation timestamp")
    schedule_bound.add_argument("--source-version", help="Source calendar version")
    schedule_bound.add_argument("--timezone", help="Explicit source timezone (for example America/New_York)")
    schedule_bound.add_argument("--allow-gaps", action="store_true",
                                help="Explicitly allow intentional gaps between week intervals")
    schedule_bound.add_argument("--verified", action="store_true",
                                help="Mark rows verified (requires sleeper_matchup_calendar)")
    schedule_bound.add_argument("--revision-id")
    schedule_bka = schedule_sub.add_parser(
        "import-bka-week",
        help="Import provisional week spans from saved BKA /api/league-week observations")
    schedule_bka.add_argument("--file", type=Path, action="append", required=True,
                              help="Saved BKA league-week observation JSON (repeatable)")
    schedule_bka.add_argument("--league", help="League ID (else observation leagueId)")
    schedule_bka.add_argument("--season", help="Season (else observation season)")
    schedule_bka.add_argument("--known-from", help="Known-from timestamp (else observation as_of)")
    schedule_bka.add_argument("--observed-at", help="Explicit as_of override for all observations")
    schedule_bka.add_argument("--source-version", help="Explicit source version label")
    schedule_bka.add_argument("--revision-id")
    schedule_fixture = schedule_sub.add_parser(
        "import-fixture", help="Load a Task 6 contract-shaped schedule fixture")
    schedule_fixture.add_argument("--file", type=Path, required=True)
    schedule_fixture.add_argument("--league")
    schedule_fixture.add_argument("--known-from")
    schedule_parse = schedule_sub.add_parser("parse-nba", help="Parse an NBA schedule file")
    schedule_parse.add_argument("--file", type=Path, required=True)
    schedule_validate = schedule_sub.add_parser(
        "validate-boundaries", help="Validate boundary JSON without storing it")
    schedule_validate.add_argument("--file", type=Path, required=True)
    schedule_validate.add_argument("--league")
    schedule_validate.add_argument("--season")
    schedule_validate.add_argument("--timezone")
    schedule_validate.add_argument("--allow-gaps", action="store_true")
    ml_parser = sub.add_parser(
        "ml", help="Experimental Part II ML feature/replay contracts (summary output)")
    ml_sub = ml_parser.add_subparsers(dest="ml_action", required=True)
    ml_exposure = ml_sub.add_parser("validate-exposure", help="Validate a shared exposure fixture")
    ml_exposure.add_argument("--file", type=Path, required=True)
    ml_exposure.add_argument("--draw-count", type=int)
    ml_component = ml_sub.add_parser("validate-component", help="Validate a shared component output")
    ml_component.add_argument("--file", type=Path, required=True)
    ml_component.add_argument("--exposure", type=Path,
                              help="Optional exposure fixture for aligned scenario IDs")
    ml_component.add_argument("--draw-count", type=int)
    ml_fixture = ml_sub.add_parser("validate-fixture", help="Validate the versioned fixture package")
    ml_fixture.add_argument("--file", type=Path, required=True)
    ml_build = ml_sub.add_parser("build-features", help="Build a bounded point-in-time feature dataset")
    ml_build.add_argument("--db", dest="ml_db", type=Path, help="Read-only source database override")
    ml_build.add_argument("--start", required=True, help="Inclusive target date YYYY-MM-DD")
    ml_build.add_argument("--end", required=True, help="Inclusive target date YYYY-MM-DD")
    ml_build.add_argument("--league")
    ml_build.add_argument("--season")
    ml_build.add_argument("--roster")
    ml_build.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted",
                                                "snapshot_or_fallback"),
                          default="primary")
    ml_build.add_argument("--origins", type=int, choices=(1, 2, 3))
    ml_build.add_argument("--include-optional", action="store_true")
    ml_build.add_argument("--output", type=Path, required=True)
    ml_summary = ml_sub.add_parser("summarize-dataset", help="Summarize compact feature dataset metadata")
    ml_summary.add_argument("--input", type=Path, required=True)
    ml_summary.add_argument("--output", type=Path)
    ml_manifest = ml_sub.add_parser("build-manifest", help="Rebuild and write the split manifest")
    ml_manifest.add_argument("--input", type=Path, required=True)
    ml_manifest.add_argument("--output", type=Path)
    ml_manifest.add_argument("--fixture", type=Path)
    ml_manifest.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"),
                             default="primary")
    ml_manifest.add_argument("--include-outcome-ids", action="store_true")
    ml_replay_cmd = ml_sub.add_parser("replay-baseline", help="Run the empirical recent-scores diagnostic baseline replay (not a production comparator)")
    ml_replay_cmd.add_argument("--input", type=Path, required=True)
    ml_replay_cmd.add_argument("--split", default="reserved_diagnostic")
    ml_replay_cmd.add_argument("--training-split", default="training")
    ml_replay_cmd.add_argument("--draw-count", type=int, default=320)
    ml_replay_cmd.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"),
                               default="primary")
    ml_replay_cmd.add_argument("--bootstrap-replicates", type=int, default=1000)
    ml_replay_cmd.add_argument("--output", type=Path)
    ml_tune_direct = ml_sub.add_parser(
        "tune-direct",
        help="Experimental Part II task 2: tune shared HGB quantile settings on earlier folds")
    ml_tune_direct.add_argument("--input", type=Path, required=True)
    ml_tune_direct.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"), default="primary")
    ml_tune_direct.add_argument("--output", type=Path)
    ml_calibrate_direct = ml_sub.add_parser(
        "calibrate-direct",
        help="Experimental Part II task 2: fit earlier-block PIT calibration from OOF folds")
    ml_calibrate_direct.add_argument("--input", type=Path, required=True)
    ml_calibrate_direct.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"), default="primary")
    ml_calibrate_direct.add_argument("--config-json", type=Path,
                                     help="Optional tuning/config JSON selecting leaf/min-leaf settings")
    ml_calibrate_direct.add_argument("--output", type=Path)
    ml_fit_direct = ml_sub.add_parser(
        "fit-direct",
        help="Experimental Part II task 2: fit a direct score quantile artifact")
    ml_fit_direct.add_argument("--input", type=Path, required=True)
    ml_fit_direct.add_argument("--output", type=Path, required=True,
                               help="Artifact directory (payload/arrays/manifest)")
    ml_fit_direct.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"), default="primary")
    ml_fit_direct.add_argument("--config-json", type=Path)
    ml_fit_direct.add_argument("--calibration-json", type=Path)
    ml_fit_direct.add_argument("--max-leaf-nodes", type=int)
    ml_fit_direct.add_argument("--min-samples-leaf", type=int)
    ml_fit_direct.add_argument("--max-iter", type=int)
    ml_fit_direct.add_argument("--fold", type=int,
                               help="Optional rolling fold number (training rows through trainEnd)")
    ml_fit_direct.add_argument("--training-cutoff", help="Override training cutoff YYYY-MM-DD")
    ml_fit_direct.add_argument("--output-json", type=Path,
                               help="Optional compact fit summary JSON path")
    ml_replay_direct = ml_sub.add_parser(
        "replay-direct",
        help="Experimental Part II task 2: replay a fitted direct score artifact (summary only)")
    ml_replay_direct.add_argument("--input", type=Path, required=True)
    ml_replay_direct.add_argument("--artifact", type=Path, required=True)
    ml_replay_direct.add_argument("--calibration-json", type=Path,
                                  help="Optional earlier-block PIT calibration applied in memory")
    ml_replay_direct.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"), default="primary")
    ml_replay_direct.add_argument("--fold", type=int,
                                  help="Evaluate a rolling fold (1..6); else use --split")
    ml_replay_direct.add_argument("--split", default="development")
    ml_replay_direct.add_argument("--draw-count", type=int, default=320)
    ml_replay_direct.add_argument("--bootstrap-replicates", type=int, default=1000)
    ml_replay_direct.add_argument("--output", type=Path)
    ml_export_draws = ml_sub.add_parser(
        "export-dev-draws",
        help="Experimental Part II task 2: export compact development-fold score draws")
    ml_export_draws.add_argument("--input", type=Path, required=True)
    ml_export_draws.add_argument("--fold5-raw", type=Path, required=True,
                                 help="Raw fold-5 fitted artifact directory")
    ml_export_draws.add_argument("--fold6-raw", type=Path, required=True,
                                 help="Raw fold-6 fitted artifact directory")
    ml_export_draws.add_argument("--calibration-json", type=Path, required=True)
    ml_export_draws.add_argument("--output", type=Path, required=True,
                                 help="Output artifact directory")
    ml_export_draws.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"), default="primary")
    ml_export_draws.add_argument("--draw-count", type=int, default=320)
    ml_export_draws.add_argument("--output-json", type=Path)
    ml_direct_oof = ml_sub.add_parser(
        "direct-oof-export",
        help="Experimental A07: fit/export corrected fold-specific direct-score OOF draws")
    ml_direct_oof.add_argument("--input", type=Path, required=True,
                               help="Prepared corrected feature dataset directory")
    ml_direct_oof.add_argument("--corrected-manifest", type=Path,
                               help="Optional A01b corrected split manifest JSON")
    ml_direct_oof.add_argument("--revision-db", type=Path,
                               help="Optional read-only SQLite copy for as-of label snapshots")
    ml_direct_oof.add_argument("--output", type=Path, required=True,
                               help="Output artifact directory")
    ml_direct_oof.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"), default="primary")
    ml_direct_oof.add_argument("--draw-count", type=int, default=320)
    ml_direct_oof.add_argument("--evidence-kind", choices=("real", "synthetic_fixture"), default="real")
    ml_direct_oof.add_argument("--require-authoritative", action="store_true")
    ml_direct_oof.add_argument("--max-iter", type=int,
                               help="Optional bounded test override for HGB iterations")
    ml_direct_oof.add_argument("--execution-timestamp",
                               help="Optional fixed execution timestamp (fixture reproducibility)")
    ml_direct_oof.add_argument("--output-json", type=Path)
    ml_direct_oof_grade = ml_sub.add_parser(
        "direct-oof-grade",
        help="Experimental A07: grade corrected direct-score OOF export against comparator/reference")
    ml_direct_oof_grade.add_argument("--export", type=Path, required=True,
                                     help="Corrected direct OOF artifact directory")
    ml_direct_oof_grade.add_argument("--comparator-export", type=Path,
                                     help="A03b released comparator export JSON")
    ml_direct_oof_grade.add_argument("--input", type=Path,
                                     help="Optional prepared dataset for recent-score reference")
    ml_direct_oof_grade.add_argument("--allow-diagnostic-comparator", action="store_true",
                                     help="Compute labelled diagnostic metrics for non-production fixture comparator")
    ml_direct_oof_grade.add_argument("--allow-historical-reference", action="store_true",
                                     help="Allow labelled historical comparator reference in gate")
    ml_direct_oof_grade.add_argument("--skip-recent-reference", action="store_true")
    ml_direct_oof_grade.add_argument("--bootstrap-replicates", type=int, default=2000)
    ml_direct_oof_grade.add_argument("--bootstrap-seed", type=int, default=20261220)
    ml_direct_oof_grade.add_argument("--output", type=Path)
    ml_comp_fixture = ml_sub.add_parser(
        "components-fixture",
        help="Run experimental task 7 fixture/mock component arms and ablations")
    ml_comp_fixture.add_argument("--fixture", type=Path,
                                 help="Fixture package path (defaults to shared fixture)")
    ml_comp_fixture.add_argument("--draw-count", type=int, default=32)
    ml_comp_fixture.add_argument("--bootstrap-replicates", type=int, default=10)
    ml_comp_fixture.add_argument("--arms", help="Comma-separated arms")
    ml_comp_fixture.add_argument("--ablations", help="Comma-separated ablations")
    ml_comp_fixture.add_argument("--dependence-mode", choices=("donor_rank", "oof_residual_rank"),
                                 default="donor_rank")
    ml_comp_fixture.add_argument("--fallback-mode", choices=("exclude", "empirical_donor"),
                                 default="exclude")
    ml_comp_fixture.add_argument("--export-dir", type=Path,
                                 help="Write compact task 8 fixture/mock handoff artifacts")
    ml_comp_fixture.add_argument("--export-arm", default="independent_heads")
    ml_comp_fixture.add_argument("--export-ablation", default="combined")
    ml_comp_fixture.add_argument("--output", type=Path)
    ml_comp_compose = ml_sub.add_parser(
        "components-compose-fixture",
        help="Compose one fixture case with experimental task 7 fixture/mock heads")
    ml_comp_compose.add_argument("--fixture", type=Path,
                                 help="Fixture package path (defaults to shared fixture)")
    ml_comp_compose.add_argument("--league-key", choices=("fixture_primary", "fixture_alternate",
                                                        "fixture_minute"),
                                 default="fixture_primary")
    ml_comp_compose.add_argument("--case-index", type=int, default=0)
    ml_comp_compose.add_argument("--case-id")
    ml_comp_compose.add_argument("--draw-count", type=int, default=32)
    ml_comp_compose.add_argument("--arm", choices=("current_simulator", "independent_heads",
                                                   "residual_dependence"),
                                 default="independent_heads")
    ml_comp_compose.add_argument("--ablation", choices=("minutes_only", "shooting_only",
                                                        "non_shooting_only", "combined"),
                                 default="combined")
    ml_comp_compose.add_argument("--dependence-mode", choices=("donor_rank", "oof_residual_rank"),
                                 default="donor_rank")
    ml_comp_compose.add_argument("--fallback-mode", choices=("exclude", "empirical_donor"),
                                 default="exclude")
    ml_comp_compose.add_argument("--output", type=Path,
                                 help="Write the full single-case candidate JSON")
    ml_comp_compose.add_argument("--include-draws", action="store_true",
                                 help="Print the full candidate output including raw draws")
    # Additive experimental Part II task 3 forest commands (inactive default).
    def _add_forest_config(p):
        p.add_argument("--max-depth", type=int, default=10)
        p.add_argument("--min-samples-leaf", type=int, default=40)
        p.add_argument("--n-estimators", type=int, default=200)
        p.add_argument("--max-features", type=float, default=0.75)
        p.add_argument("--seed", type=int, default=20261220)
        p.add_argument("--n-jobs", type=int, default=2)
    ml_forest_audit = ml_sub.add_parser(
        "forest-synthetic-audit",
        help="Run deterministic synthetic forest donor/fallback audit scenarios")
    ml_forest_audit.add_argument("--output", type=Path)
    ml_forest_tune = ml_sub.add_parser(
        "forest-tune",
        help="Tune depth 8/12 x leaf 25/60 on development folds 5 and 6")
    ml_forest_tune.add_argument("--input", type=Path, required=True)
    ml_forest_tune.add_argument("--folds", default="5,6")
    ml_forest_tune.add_argument("--draw-count", type=int, default=160)
    ml_forest_tune.add_argument("--output", type=Path)
    _add_forest_config(ml_forest_tune)
    ml_forest_fit = ml_sub.add_parser(
        "forest-fit",
        help="Fit the honest forest donor candidate and save its artifact")
    ml_forest_fit.add_argument("--input", type=Path, required=True)
    ml_forest_fit.add_argument("--artifact-dir", type=Path, required=True)
    ml_forest_fit.add_argument("--fold", type=int)
    ml_forest_fit.add_argument("--train-end")
    ml_forest_fit.add_argument("--output", type=Path)
    _add_forest_config(ml_forest_fit)
    ml_forest_replay = ml_sub.add_parser(
        "forest-replay",
        help=("Run paired forest/recency-role/equal-blend development replay "
              "with optional compact task 8 export"))
    ml_forest_replay.add_argument("--input", type=Path, required=True)
    ml_forest_replay.add_argument("--folds", default="5,6")
    ml_forest_replay.add_argument("--draw-count", type=int, default=320)
    ml_forest_replay.add_argument("--bootstrap-replicates", type=int, default=1000)
    ml_forest_replay.add_argument("--artifact-dir", type=Path)
    ml_forest_replay.add_argument("--export-dir", type=Path)
    ml_forest_replay.add_argument("--export-draw-count", type=int, default=320)
    ml_forest_replay.add_argument("--verbose", action="store_true")
    ml_forest_replay.add_argument("--output", type=Path)
    _add_forest_config(ml_forest_replay)
    ml_forest_export = ml_sub.add_parser(
        "forest-export",
        help="Build compact development-fold line export from saved fold artifacts")
    ml_forest_export.add_argument("--input", type=Path, required=True)
    ml_forest_export.add_argument("--artifact-dir", type=Path, required=True)
    ml_forest_export.add_argument("--output-dir", type=Path, required=True)
    ml_forest_export.add_argument("--folds", default="5,6")
    ml_forest_export.add_argument("--draw-count", type=int, default=320)
    ml_forest_export.add_argument("--output", type=Path)
    ml_forest_oof = ml_sub.add_parser(
        "forest-oof",
        help=("Corrective A08 corrected-manifest forest OOF fitting, honest "
              "earlier-fold tuning, complete-line export and A10 handoff"))
    ml_forest_oof.add_argument("--input", type=Path, required=True)
    ml_forest_oof.add_argument("--corrected-manifest", type=Path, required=True)
    ml_forest_oof.add_argument("--revision-store-rows", type=Path)
    ml_forest_oof.add_argument("--revision-db", type=Path)
    ml_forest_oof.add_argument("--artifact-dir", type=Path, required=True)
    ml_forest_oof.add_argument("--output-dir", type=Path, required=True)
    ml_forest_oof.add_argument("--run-manifest", type=Path)
    ml_forest_oof.add_argument("--folds", default="1,2,3,4")
    ml_forest_oof.add_argument("--splits", default="development")
    ml_forest_oof.add_argument("--draw-count", type=int, default=320)
    ml_forest_oof.add_argument("--tuning-draw-count", type=int, default=160)
    ml_forest_oof.add_argument("--grid")
    ml_forest_oof.add_argument("--a10-output-dir", type=Path)
    ml_forest_oof.add_argument("--released-export", type=Path)
    ml_forest_oof.add_argument("--grade-output", type=Path)
    ml_forest_oof.add_argument("--expected-manifest-sha256")
    ml_forest_oof.add_argument("--evidence-kind", default="unspecified")
    ml_forest_oof.add_argument("--synthetic-only", action="store_true")
    ml_forest_oof.add_argument("--require-authoritative", action="store_true")
    ml_forest_oof.add_argument("--include-diagnostic", action="store_true")
    ml_forest_oof.add_argument("--execution-timestamp")
    ml_forest_oof.add_argument("--created-at-utc")
    ml_forest_oof.add_argument("--sample-limit-per-block", type=int, default=20)
    ml_forest_oof.add_argument("--no-verify-samples", action="store_true")
    ml_forest_oof.add_argument("--output", type=Path)
    _add_forest_config(ml_forest_oof)
    ml_forest_oof_grade = ml_sub.add_parser(
        "forest-oof-grade",
        help="Grade a corrected forest OOF export against a released comparator")
    ml_forest_oof_grade.add_argument("--input", type=Path, required=True)
    ml_forest_oof_grade.add_argument("--export-dir", type=Path, required=True)
    ml_forest_oof_grade.add_argument("--released-export", type=Path, required=True)
    ml_forest_oof_grade.add_argument("--grade-output", type=Path)
    ml_forest_oof_grade.add_argument("--evidence-kind")
    ml_forest_oof_package = ml_sub.add_parser(
        "forest-oof-package",
        help="Build A10 forest component bundle/package from an OOF export")
    ml_forest_oof_package.add_argument("--input", type=Path, required=True)
    ml_forest_oof_package.add_argument("--export-dir", type=Path, required=True)
    ml_forest_oof_package.add_argument("--output-dir", type=Path, required=True)
    ml_forest_oof_package.add_argument("--released-export", type=Path)
    ml_forest_oof_package.add_argument("--evidence-kind")
    ml_forest_oof_package.add_argument("--synthetic-only", action="store_true")
    ml_forest_oof_package.add_argument("--no-validate", action="store_true")
    ml_forest_oof_package.add_argument("--output", type=Path)
    # Part II task 4 additive experimental minutes-head commands (inactive).
    ml_minutes_extract = ml_sub.add_parser(
        "minutes-extract-targets",
        help="Extract regulation-minute targets from reconciled quarter stints (read-only)")
    ml_minutes_extract.add_argument("--db", dest="minutes_db", type=Path)
    ml_minutes_extract.add_argument("--targets-output", type=Path)
    ml_minutes_extract.add_argument("--output", type=Path)
    ml_minutes_tune = ml_sub.add_parser(
        "minutes-tune",
        help="Tune the experimental boosted minutes head on earlier rolling folds 1-4")
    ml_minutes_tune.add_argument("--input", type=Path, required=True)
    ml_minutes_tune.add_argument("--db", dest="minutes_db", type=Path)
    ml_minutes_tune.add_argument("--targets", type=Path)
    ml_minutes_tune.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"), default="primary")
    ml_minutes_tune.add_argument("--output", type=Path)
    ml_minutes_fit = ml_sub.add_parser(
        "minutes-fit", help="Fit and serialize the experimental boosted minutes head")
    ml_minutes_fit.add_argument("--input", type=Path, required=True)
    ml_minutes_fit.add_argument("--db", dest="minutes_db", type=Path)
    ml_minutes_fit.add_argument("--targets", type=Path)
    ml_minutes_fit.add_argument("--tuning", type=Path)
    ml_minutes_fit.add_argument("--artifact", type=Path, required=True)
    ml_minutes_fit.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"), default="primary")
    ml_minutes_fit.add_argument("--training-cutoff")
    ml_minutes_fit.add_argument("--summary-output", type=Path)
    ml_minutes_replay = ml_sub.add_parser(
        "minutes-replay",
        help="Replay the experimental boosted minutes head on a declared split")
    ml_minutes_replay.add_argument("--input", type=Path, required=True)
    ml_minutes_replay.add_argument("--artifact", type=Path, required=True)
    ml_minutes_replay.add_argument("--db", dest="minutes_db", type=Path)
    ml_minutes_replay.add_argument("--targets", type=Path)
    ml_minutes_replay.add_argument("--split", default="development")
    ml_minutes_replay.add_argument("--draw-count", type=int, default=320)
    ml_minutes_replay.add_argument("--bootstrap-replicates", type=int, default=1000)
    ml_minutes_replay.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"), default="primary")
    ml_minutes_replay.add_argument("--skip-comparators", action="store_true")
    ml_minutes_replay.add_argument("--skip-appearance-audit", action="store_true")
    ml_minutes_replay.add_argument("--include-period-profiles", action="store_true")
    ml_minutes_replay.add_argument("--include-case-records", action="store_true")
    ml_minutes_replay.add_argument("--max-cases", type=int)
    ml_minutes_replay.add_argument("--output", type=Path)
    ml_minutes_fixtures = ml_sub.add_parser(
        "minutes-export-fixtures",
        help="Export deterministic shared minute-exposure fixtures for tasks 5-6")
    ml_minutes_fixtures.add_argument("--artifact", type=Path, required=True)
    ml_minutes_fixtures.add_argument("--fixture-package", type=Path)
    ml_minutes_fixtures.add_argument("--draw-count", type=int, default=320)
    ml_minutes_fixtures.add_argument("--seed-offset", type=int, default=0)
    ml_minutes_fixtures.add_argument("--output", type=Path, required=True)
    ml_minutes_fixtures.add_argument("--summary-output", type=Path)
    ml_minutes_fixtures.add_argument("--manifest-output", type=Path)
    ml_minutes_audit = ml_sub.add_parser(
        "minutes-audit-cases",
        help="Run deterministic audit-case checks for the experimental minutes head")
    ml_minutes_audit.add_argument("--artifact", type=Path, required=True)
    ml_minutes_audit.add_argument("--db", dest="minutes_db", type=Path)
    ml_minutes_audit.add_argument("--targets", type=Path)
    ml_minutes_audit.add_argument("--input", type=Path)
    ml_minutes_audit.add_argument("--fixture-package", type=Path)
    ml_minutes_audit.add_argument("--output", type=Path)
    # A09a corrected fold-specific minutes/OOF artifact commands (inactive).
    ml_minutes_oof_fit = ml_sub.add_parser(
        "minutes-oof-fit",
        help="Fit earlier-only corrected fold minutes/OT artifacts and shared exposure fixtures")
    ml_minutes_oof_fit.add_argument("--input", type=Path, required=True)
    ml_minutes_oof_fit.add_argument("--manifest", type=Path)
    ml_minutes_oof_fit.add_argument("--db", dest="minutes_db", type=Path)
    ml_minutes_oof_fit.add_argument("--targets", type=Path)
    ml_minutes_oof_fit.add_argument("--artifact-root", type=Path, required=True)
    ml_minutes_oof_fit.add_argument("--folds")
    ml_minutes_oof_fit.add_argument("--include-splits", default="")
    ml_minutes_oof_fit.add_argument("--include-refit-periods", action="store_true")
    ml_minutes_oof_fit.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"), default="primary")
    ml_minutes_oof_fit.add_argument("--fixture-draw-count", type=int, default=16)
    ml_minutes_oof_fit.add_argument("--default-draw-count", type=int, default=320)
    ml_minutes_oof_fit.add_argument("--synthetic-fixture", action="store_true")
    ml_minutes_oof_fit.add_argument("--skip-fixtures", action="store_true")
    ml_minutes_oof_fit.add_argument("--execution-timestamp")
    ml_minutes_oof_fit.add_argument("--coverage-threshold", type=float, default=0.80)
    ml_minutes_oof_fit.add_argument("--minimum-rows", type=int, default=200)
    ml_minutes_oof_fit.add_argument("--tuning-max-iter", type=int)
    ml_minutes_oof_fit.add_argument("--tuning-configs")
    ml_minutes_oof_fit.add_argument("--tuning-quantiles")
    ml_minutes_oof_fit.add_argument("--allow-non-authoritative", action="store_true")
    ml_minutes_oof_fit.add_argument("--fail-fast", action="store_true")
    ml_minutes_oof_fit.add_argument("--output", type=Path)
    ml_minutes_oof_export = ml_sub.add_parser(
        "minutes-oof-export-fixtures",
        help="Export deterministic shared seeded exposure fixtures for corrected fold artifacts")
    ml_minutes_oof_export.add_argument("--artifact-root", type=Path, required=True)
    ml_minutes_oof_export.add_argument("--input", type=Path, required=True)
    ml_minutes_oof_export.add_argument("--manifest", type=Path)
    ml_minutes_oof_export.add_argument("--folds")
    ml_minutes_oof_export.add_argument("--include-splits", default="")
    ml_minutes_oof_export.add_argument("--fixture-draw-count", type=int, default=16)
    ml_minutes_oof_export.add_argument("--allow-synthetic-fixture", action="store_true")
    ml_minutes_oof_export.add_argument("--output", type=Path)
    ml_minutes_oof_verify = ml_sub.add_parser(
        "minutes-oof-verify",
        help="Verify corrected minutes/OOF artifact bundle, hashes, cutoffs and exposure fixtures")
    ml_minutes_oof_verify.add_argument("--artifact-root", type=Path, required=True)
    ml_minutes_oof_verify.add_argument("--require-real", action="store_true")
    ml_minutes_oof_verify.add_argument("--output", type=Path)
    ml_minutes_oof_synth = ml_sub.add_parser(
        "minutes-oof-build-synthetic-fixture",
        help="Build the clearly labeled synthetic-only corrected minutes/OOF fixture bundle")
    ml_minutes_oof_synth.add_argument("--output", type=Path, required=True)
    ml_minutes_oof_synth.add_argument("--fixture-draw-count", type=int, default=16)
    ml_minutes_oof_synth.add_argument("--folds")
    ml_minutes_oof_synth.add_argument("--include-splits", default="development")
    ml_minutes_oof_synth.add_argument("--execution-timestamp", default="2026-12-22T13:27:41+00:00")
    ml_minutes_oof_synth.add_argument("--minimum-rows", type=int, default=1)
    ml_minutes_oof_synth.add_argument("--coverage-threshold", type=float, default=0.80)
    ml_minutes_oof_synth.add_argument("--tuning-max-iter", type=int)
    ml_minutes_oof_synth.add_argument("--tuning-configs")
    ml_minutes_oof_synth.add_argument("--tuning-quantiles")
    ml_shoot_tune = ml_sub.add_parser(
        "shooting-tune", help="Tune boosted shooting heads and dispersion on shared development folds")
    ml_shoot_tune.add_argument("--input", type=Path, required=True)
    ml_shoot_tune.add_argument("--folds", type=int, nargs="+", default=[5, 6])
    ml_shoot_tune.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"), default="primary")
    ml_shoot_tune.add_argument("--output", type=Path)
    ml_shoot_fit = ml_sub.add_parser(
        "shooting-fit", help="Fit final boosted shooting heads on the training split")
    ml_shoot_fit.add_argument("--input", type=Path, required=True)
    ml_shoot_fit.add_argument("--artifact", type=Path, required=True)
    ml_shoot_fit.add_argument("--tuning", type=Path)
    ml_shoot_fit.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"), default="primary")
    ml_shoot_fit.add_argument("--output", type=Path)
    ml_shoot_eval = ml_sub.add_parser(
        "shooting-evaluate", help="Evaluate shooting heads and frozen baselines on matched cases")
    ml_shoot_eval.add_argument("--input", type=Path, required=True)
    ml_shoot_eval.add_argument("--artifact", type=Path, required=True)
    ml_shoot_eval.add_argument("--splits", nargs="+", default=["development", "reserved_diagnostic"])
    ml_shoot_eval.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"), default="primary")
    ml_shoot_eval.add_argument("--bootstrap-replicates", type=int, default=1000)
    ml_shoot_eval.add_argument("--output", type=Path)
    ml_shoot_fixture = ml_sub.add_parser(
        "shooting-fixture", help="Generate deterministic shooting fixture output from shared exposure")
    ml_shoot_fixture.add_argument("--input", type=Path, required=True)
    ml_shoot_fixture.add_argument("--artifact", type=Path, required=True)
    ml_shoot_fixture.add_argument("--case-id", required=True)
    ml_shoot_fixture.add_argument("--exposure", type=Path, required=True)
    ml_shoot_fixture.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"), default="primary")
    ml_shoot_fixture.add_argument("--output", type=Path, required=True)
    ml_shoot_fixture.add_argument("--summary-output", type=Path)
    ml_shoot_fold_oof = ml_sub.add_parser(
        "shooting-fold-oof",
        help="Fit and export fold-specific shooting OOF artifacts with earlier-only dispersion calibration")
    ml_shoot_fold_oof.add_argument("--input", type=Path, required=True)
    ml_shoot_fold_oof.add_argument("--db", dest="a09b_db", type=Path)
    ml_shoot_fold_oof.add_argument("--split-manifest", type=Path)
    ml_shoot_fold_oof.add_argument("--folds", type=int, nargs="+")
    ml_shoot_fold_oof.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"), default="primary")
    ml_shoot_fold_oof.add_argument("--artifact-root", type=Path, required=True)
    ml_shoot_fold_oof.add_argument("--evidence-kind", default="unspecified_not_claimed_real")
    ml_shoot_fold_oof.add_argument("--synthetic-only", action="store_true")
    ml_shoot_fold_oof.add_argument("--allow-non-authoritative", action="store_true")
    ml_shoot_fold_oof.add_argument("--execution-timestamp")
    ml_shoot_fold_oof.add_argument("--progress", action="store_true")
    ml_shoot_fold_oof.add_argument("--output", type=Path)
    ml_shoot_fold_predict = ml_sub.add_parser(
        "shooting-fold-predict",
        help="Consume A09a shared exposure artifacts and export compact fold predictions")
    ml_shoot_fold_predict.add_argument("--input", type=Path, required=True)
    ml_shoot_fold_predict.add_argument("--artifact-root", type=Path, required=True)
    ml_shoot_fold_predict.add_argument("--exposure-package", type=Path, required=True)
    ml_shoot_fold_predict.add_argument("--folds", type=int, nargs="+")
    ml_shoot_fold_predict.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"), default="primary")
    ml_shoot_fold_predict.add_argument("--draw-count", type=int)
    ml_shoot_fold_predict.add_argument("--thresholds", type=float, nargs="+")
    ml_shoot_fold_predict.add_argument("--seed-offset", type=int, default=0)
    ml_shoot_fold_predict.add_argument("--generated-at-utc")
    ml_shoot_fold_predict.add_argument("--draws-output", type=Path)
    ml_shoot_fold_predict.add_argument("--output", type=Path, required=True)
    ml_shoot_fold_predict.add_argument("--summary-output", type=Path)
    # Additive experimental Part II task 6 count-head commands.
    ml_tune_counts = ml_sub.add_parser(
        "tune-counts", help="Tune task 6 count heads and dispersion on shared folds")
    ml_tune_counts.add_argument("--input", type=Path, required=True)
    ml_tune_counts.add_argument("--output", type=Path)
    ml_tune_counts.add_argument("--feature-level", default="full")
    ml_tune_counts.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"),
                                default="primary")
    ml_tune_counts.add_argument("--seed", type=int, default=20261220)
    ml_tune_counts.add_argument("--tuning-folds", default="1,2,3,4")
    ml_tune_counts.add_argument("--dev-folds", default="5,6")
    ml_tune_counts.add_argument("--dev-exposure-samples", type=int, default=32)
    ml_tune_counts.add_argument("--hgb-grid")
    ml_tune_counts.add_argument("--max-iter", type=int)
    ml_tune_counts.add_argument("--max-leaf-nodes", type=int)
    ml_tune_counts.add_argument("--min-samples-leaf", type=int)
    ml_tune_counts.add_argument("--progress", action="store_true")
    ml_fit_counts = ml_sub.add_parser(
        "fit-counts", help="Fit task 6 count heads and export a compact artifact")
    ml_fit_counts.add_argument("--input", type=Path, required=True)
    ml_fit_counts.add_argument("--artifact-dir", type=Path, required=True)
    ml_fit_counts.add_argument("--output", type=Path)
    ml_fit_counts.add_argument("--training-split", default="training")
    ml_fit_counts.add_argument("--tuning", type=Path)
    ml_fit_counts.add_argument("--feature-level", default="full")
    ml_fit_counts.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"),
                               default="primary")
    ml_fit_counts.add_argument("--seed", type=int, default=20261220)
    ml_fit_counts.add_argument("--max-iter", type=int)
    ml_fit_counts.add_argument("--max-leaf-nodes", type=int)
    ml_fit_counts.add_argument("--min-samples-leaf", type=int)
    ml_fit_counts.add_argument("--progress", action="store_true")
    ml_eval_counts = ml_sub.add_parser(
        "evaluate-counts",
        help="Evaluate task 6 count heads vs role-pooled and historical baselines")
    ml_eval_counts.add_argument("--input", type=Path, required=True)
    ml_eval_counts.add_argument("--model-artifact", type=Path, required=True)
    ml_eval_counts.add_argument("--split", default="development")
    ml_eval_counts.add_argument("--training-split", default="training")
    ml_eval_counts.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"),
                                default="primary")
    ml_eval_counts.add_argument("--draw-count", type=int, default=320)
    ml_eval_counts.add_argument("--bootstrap-replicates", type=int, default=1000)
    ml_eval_counts.add_argument("--exposure", type=Path)
    ml_eval_counts.add_argument("--output", type=Path)
    ml_eval_counts.add_argument("--progress", action="store_true")
    ml_predict_counts_fixture = ml_sub.add_parser(
        "predict-counts-fixture",
        help="Write deterministic task 6 fixture count predictions")
    ml_predict_counts_fixture.add_argument("--input", type=Path, required=True)
    ml_predict_counts_fixture.add_argument("--model-artifact", type=Path,
                                           required=True)
    ml_predict_counts_fixture.add_argument("--exposure", type=Path)
    ml_predict_counts_fixture.add_argument("--draw-count", type=int, default=320)
    ml_predict_counts_fixture.add_argument(
        "--scoring", choices=("primary", "alternate", "minute", "minute_weighted"), default="primary")
    ml_predict_counts_fixture.add_argument("--output", type=Path)
    ml_predict_counts_fixture.add_argument("--summary-output", type=Path)
    ml_predict_counts_fixture.add_argument("--progress", action="store_true")
    # Additive experimental corrective A09c fold-specific count-head OOF
    # commands.  Existing ml commands and production entry points are unchanged.
    ml_fit_counts_oof = ml_sub.add_parser(
        "fit-counts-oof",
        help=("Fit corrected fold-specific non-shooting count OOF heads on "
              "strictly earlier point-in-time evidence"))
    ml_fit_counts_oof.add_argument("--input", type=Path, required=True)
    ml_fit_counts_oof.add_argument(
        "--db", dest="ml_db", type=Path,
        help="Optional read-only SQLite revision store database")
    ml_fit_counts_oof.add_argument("--output-dir", type=Path, required=True)
    ml_fit_counts_oof.add_argument("--exposure", type=Path)
    ml_fit_counts_oof.add_argument("--folds", default="all")
    ml_fit_counts_oof.add_argument(
        "--scoring",
        choices=("primary", "alternate", "minute", "minute_weighted"),
        default="primary")
    ml_fit_counts_oof.add_argument("--feature-level", default="full")
    ml_fit_counts_oof.add_argument("--seed", type=int, default=20261220)
    ml_fit_counts_oof.add_argument("--earlier-oof-folds", type=int, default=2)
    ml_fit_counts_oof.add_argument("--exposure-samples", type=int, default=32)
    ml_fit_counts_oof.add_argument(
        "--exposure-fallback", choices=("generated_pregame", "error"),
        default="generated_pregame")
    ml_fit_counts_oof.add_argument("--hgb-grid")
    ml_fit_counts_oof.add_argument("--shape-grid")
    ml_fit_counts_oof.add_argument("--max-iter", type=int)
    ml_fit_counts_oof.add_argument("--max-leaf-nodes", type=int)
    ml_fit_counts_oof.add_argument("--min-samples-leaf", type=int)
    ml_fit_counts_oof.add_argument("--no-tune-hgb", action="store_true")
    ml_fit_counts_oof.add_argument("--opportunity-min-rows", type=int,
                                   default=8)
    ml_fit_counts_oof.add_argument("--synthetic-fixture",
                                   action="store_true")
    ml_fit_counts_oof.add_argument("--allow-non-authoritative",
                                   action="store_true")
    ml_fit_counts_oof.add_argument("--include-provisional-diagnostic",
                                   action="store_true")
    ml_fit_counts_oof.add_argument("--overwrite", action="store_true")
    ml_fit_counts_oof.add_argument("--skip-validation-evaluation",
                                   action="store_true")
    ml_fit_counts_oof.add_argument("--allow-blocked", action="store_true")
    ml_fit_counts_oof.add_argument("--fixed-execution-timestamp")
    ml_fit_counts_oof.add_argument("--generated-at-utc")
    ml_fit_counts_oof.add_argument("--output", type=Path)
    ml_fit_counts_oof.add_argument("--progress", action="store_true")
    ml_verify_counts_oof = ml_sub.add_parser(
        "verify-counts-oof",
        help="Verify a fold-specific count OOF artifact or bundle")
    ml_verify_counts_oof.add_argument("--bundle", type=Path)
    ml_verify_counts_oof.add_argument("--artifact", type=Path)
    ml_verify_counts_oof.add_argument("--require-authoritative",
                                      action="store_true")
    ml_verify_counts_oof.add_argument("--output", type=Path)
    ml_predict_counts_oof = ml_sub.add_parser(
        "predict-counts-oof",
        help=("Predict fold-specific count heads using A09a shared sampled "
              "minutes exposure fixtures"))
    ml_predict_counts_oof.add_argument("--bundle", type=Path)
    ml_predict_counts_oof.add_argument("--artifact", type=Path)
    ml_predict_counts_oof.add_argument("--input", type=Path, required=True)
    ml_predict_counts_oof.add_argument("--exposure", type=Path, required=True)
    ml_predict_counts_oof.add_argument("--fold", type=int)
    ml_predict_counts_oof.add_argument("--draw-count", type=int)
    ml_predict_counts_oof.add_argument(
        "--scoring",
        choices=("primary", "alternate", "minute", "minute_weighted"),
        default="primary")
    ml_predict_counts_oof.add_argument("--output", type=Path)
    # Additive experimental Part II task 8 ensemble commands.  Existing ml
    # commands and production entry points are unchanged.
    ml_ens_pre = ml_sub.add_parser(
        "ensemble-predeclare",
        help="Freeze the experimental task 8 ensemble predeclaration JSON")
    ml_ens_pre.add_argument("--output", type=Path, required=True)
    ml_ens_pre.add_argument("--code", type=Path)
    ml_ens_audit = ml_sub.add_parser(
        "ensemble-fixture-audit",
        help="Run the synthetic task 8 fixture/audit checklist")
    ml_ens_audit.add_argument("--output", type=Path)
    ml_ens_fit = ml_sub.add_parser(
        "ensemble-fit",
        help="Fit experimental ensemble weights and write compact metadata")
    ml_ens_fit.add_argument("--input", type=Path, required=True)
    ml_ens_fit.add_argument("--output", type=Path)
    ml_ens_fit.add_argument("--scoring", choices=("primary", "alternate", "minute", "minute_weighted"))
    ml_ens_fit.add_argument("--kind", dest="ensemble_kind",
                            choices=("score_only", "rescoreable_box"))
    ml_ens_fit.add_argument("--fallback-policy", dest="fallback_policy",
                            choices=("renormalize", "baseline_fallback"))
    ml_ens_fit.add_argument("--evidence-kind", dest="evidence_kind")
    ml_ens_fit.add_argument("--method", dest="optimizer_method",
                            choices=("slsqp", "projected_simplex"), default="slsqp")
    ml_ens_fit.add_argument("--bootstrap-replicates", dest="bootstrap_replicates",
                            type=int, default=2000)
    ml_ens_fit.add_argument("--earlier-folds", dest="earlier_folds")
    ml_ens_fit.add_argument(
        "--weekly-lockin-references", type=Path,
        dest="weekly_lockin_references",
        help="Canonical weekly Lock-In reference manifest bound to a frozen "
             "read-only source store and immutable candidate forecast export")
    ml_ens_validate = ml_sub.add_parser(
        "ensemble-validate-metadata",
        help="Verify a versioned task 8 weight/calibration metadata artifact")
    ml_ens_validate.add_argument("--artifact", type=Path, required=True)
    ml_weekly_gate = ml_sub.add_parser(
        "weekly-lockin-evaluate",
        help="Resolve and evaluate a canonical weekly Lock-In reference "
             "manifest (C04 source binding)")
    ml_weekly_gate.add_argument("--input", type=Path, required=True)
    ml_weekly_gate.add_argument("--evidence-kind", dest="evidence_kind")
    ml_weekly_gate.add_argument("--output", type=Path)
    # Additive experimental portable replay preflight (task 7 / task 8).
    # Imported here (not at module import) so ordinary package/model imports
    # never load replay runner modules; ml_replay_runner is stdlib-only, so
    # ordinary CLI/forecast paths stay independent of optional ML packages.
    from . import ml_replay_runner as _ml_replay_runner
    ml_replay_check = ml_sub.add_parser(
        "replay-check-inputs",
        help="Resolve and validate portable task 7/task 8 replay inputs "
             "without fitting or writing outputs")
    _ml_replay_runner.add_manifest_arguments(
        ml_replay_check, runner=None, include_runner=True)
    ml_replay_check.add_argument("--draw-count", type=int)
    ml_replay_check.add_argument("--bootstrap-replicates", type=int)
    ml_replay_check.add_argument("--bootstrap-seed", type=int)
    ml_replay_check.add_argument("--limit", type=int)
    ml_replay_check.add_argument("--skip-export", action="store_true",
                                 default=None)
    closing_backfill = sub.add_parser(
        "closing-backfill",
        help="Append reconciled closing-feature/evidence revisions as observation-time updates")
    closing_backfill.add_argument(
        "--season", action="append", type=int, default=None,
        help="Archive season to backfill; repeatable (default: stored archive seasons)")
    closing_backfill.add_argument(
        "--archive-dir", type=Path,
        help="Local fantasy-{table}-{season}.parquet files")
    closing_backfill.add_argument(
        "--now", help="Observation timestamp with timezone (default: current UTC)")
    closing_backfill.add_argument(
        "--offline", action="store_true",
        help="Do not fetch archive partitions; requires --archive-dir")
    closing_backfill.add_argument(
        "--dry-run", action="store_true",
        help="Report would-patch counts without writing rows or revisions")
    closing_backfill.add_argument(
        "--replace-closing", action="store_true",
        help="Remove existing closing fields when incoming evidence has no usable closing feature")
    closing_backfill.add_argument(
        "--exclude-rejected-evidence", action="store_true",
        help="Only persist reconciled closing evidence (default includes rejected/incomplete)")
    closing_backfill.add_argument("--source", help="Explicit source label for provenance")
    closing_backfill.add_argument(
        "--verified-backdated", action="store_true",
        help="Treat an observation older than the current version as verified source vintage")
    closing_backfill.add_argument(
        "--label-unverified-backdated", action="store_true",
        help="Record unverified backdated rows as labelled rejections instead of failing the season")
    closing_backfill.add_argument(
        "--observation-type", choices=("observed", "observed_archive_import", "retrospective_proxy"),
        default="observed_archive_import")
    closing_backfill.add_argument(
        "--availability-assumption",
        help="Explicit availability assumption text stored in provenance")
    closing_evidence_at = sub.add_parser(
        "closing-evidence-at",
        help="Resolve closing evidence at an explicit UTC as-of cutoff")
    closing_evidence_at.add_argument("--as-of", required=True)
    closing_evidence_at.add_argument("--game")
    closing_evidence_at.add_argument("--feature-version")
    closing_evidence_at.add_argument("--status", choices=("reconciled", "rejected", "incomplete"))
    # Additive A01b revision-aware corrected dataset/split/audit commands.
    # Legacy defaults and production paths remain unchanged.
    ml_corr_snapshot = ml_sub.add_parser(
        "corrected-label-snapshot",
        help="Resolve training-label revisions as known at a fit cutoff (read-only)")
    ml_corr_snapshot.add_argument("--db", dest="ml_db", type=Path,
                                  help="Read-only restored DB path override")
    ml_corr_snapshot.add_argument("--fit-cutoff", required=True)
    ml_corr_snapshot.add_argument("--start")
    ml_corr_snapshot.add_argument("--end")
    ml_corr_snapshot.add_argument("--include-diagnostic-cohort", action="store_true")
    ml_corr_snapshot.add_argument("--require-authoritative", action="store_true")
    ml_corr_snapshot.add_argument("--output", type=Path)
    ml_corr_manifest = ml_sub.add_parser(
        "corrected-manifest",
        help="Build the corrected versioned chronological split manifest")
    ml_corr_manifest.add_argument("--input", type=Path, required=True)
    ml_corr_manifest.add_argument("--db", dest="ml_db", type=Path,
                                  help="Optional read-only DB for revision stubs")
    ml_corr_manifest.add_argument("--output", type=Path)
    ml_corr_manifest.add_argument("--scoring", choices=("primary", "alternate"),
                                  default="primary")
    ml_corr_manifest.add_argument("--include-outcome-ids", action="store_true")
    ml_corr_manifest.add_argument("--no-membership-entries", action="store_true")
    ml_corr_manifest.add_argument("--require-authoritative", action="store_true")
    ml_corr_manifest.add_argument("--include-diagnostic-cohort", action="store_true")
    ml_corr_build = ml_sub.add_parser(
        "build-corrected-features",
        help=("Extract the revision-aware point-in-time dataset and manifest "
              "(origin-universe opportunity enumeration by default; explicit "
              "--mode retrospective_diagnostic keeps the old outcome-selected "
              "diagnostic cohort)"))
    ml_corr_build.add_argument("--db", dest="ml_db", type=Path, required=True)
    ml_corr_build.add_argument("--start", required=True)
    ml_corr_build.add_argument("--end", required=True)
    ml_corr_build.add_argument("--fit-cutoff")
    ml_corr_build.add_argument("--league")
    ml_corr_build.add_argument("--season")
    ml_corr_build.add_argument("--roster")
    ml_corr_build.add_argument("--scoring",
                               choices=("primary", "alternate", "snapshot_or_fallback"),
                               default="primary")
    ml_corr_build.add_argument("--origins", type=int, choices=(1, 2, 3))
    ml_corr_build.add_argument("--include-optional", action="store_true")
    ml_corr_build.add_argument("--require-authoritative", action="store_true")
    ml_corr_build.add_argument("--include-diagnostic-cohort", action="store_true")
    ml_corr_build.add_argument("--include-outcome-ids", action="store_true")
    ml_corr_build.add_argument("--no-membership-entries", action="store_true")
    ml_corr_build.add_argument(
        "--mode", choices=("origin_universe", "retrospective_diagnostic"),
        default=None,
        help=("Case universe mode: origin_universe (default; origin-known "
              "schedule/roster opportunities only) or retrospective_diagnostic "
              "(explicit legacy outcome-selected diagnostic cohort)"))
    ml_corr_build.add_argument(
        "--retrospective-diagnostic", action="store_true",
        help=("Explicit alias for --mode retrospective_diagnostic: preserve "
              "the outcome-selected retrospective matched cohort diagnostic path"))
    ml_corr_build.add_argument("--output", type=Path, required=True)
    ml_corr_audit = ml_sub.add_parser(
        "corrected-audit",
        help="Run the real-data corrected leakage/coverage audit (read-only)")
    ml_corr_audit.add_argument("--db", dest="ml_db", type=Path, required=True)
    ml_corr_audit.add_argument("--start")
    ml_corr_audit.add_argument("--end")
    ml_corr_audit.add_argument("--league")
    ml_corr_audit.add_argument("--season")
    ml_corr_audit.add_argument("--roster")
    ml_corr_audit.add_argument("--allow-diagnostic-only", action="store_true")
    ml_corr_audit.add_argument("--output", type=Path)
    ml_corr_replay = ml_sub.add_parser(
        "corrected-replay",
        help="Replay a candidate through the corrected point-in-time dispatch")
    ml_corr_replay.add_argument("--input", type=Path, required=True)
    ml_corr_replay.add_argument("--db", dest="ml_db", type=Path)
    ml_corr_replay.add_argument("--fit-manifest", type=Path)
    ml_corr_replay.add_argument("--corrected-manifest", type=Path)
    ml_corr_replay.add_argument("--training-label-snapshot", type=Path)
    ml_corr_replay.add_argument("--fold", type=int)
    ml_corr_replay.add_argument("--split", default="development")
    ml_corr_replay.add_argument("--scoring", choices=("primary", "alternate"),
                                default="primary")
    ml_corr_replay.add_argument("--draw-count", type=int, default=320)
    ml_corr_replay.add_argument("--bootstrap-replicates", type=int, default=1000)
    ml_corr_replay.add_argument("--require-authoritative", action="store_true")
    ml_corr_replay.add_argument("--output", type=Path)
    # Additive experimental goal-corrective A09d composition/export commands
    # (inactive/default forecast unchanged; lazy dispatch through ml_components_a09d).
    ml_a09d_common = ml_sub.add_parser(
        "a09d-common-manifest",
        help="Build the predeclared A09d/A07/A08 common case manifest")
    ml_a09d_common.add_argument("--input", type=Path, required=True)
    ml_a09d_common.add_argument("--manifest", type=Path)
    ml_a09d_common.add_argument("--output", type=Path)
    ml_a09d_common.add_argument("--seed", type=int, default=20261220)
    ml_a09d_common.add_argument("--max-dates-per-block", type=int)
    ml_a09d_common.add_argument("--max-cases-per-date-role", type=int)
    ml_a09d_common.add_argument("--max-cases-per-block", type=int)
    ml_a09d_common.add_argument("--evidence-kind")
    ml_a09d_common.add_argument("--synthetic-fixture", action="store_true")
    ml_a09d_common.add_argument("--generated-at-utc")
    ml_a09d_compose = ml_sub.add_parser(
        "a09d-compose",
        help="Compose corrected A09a/A09b/A09c fold heads and export predeclared arms")
    ml_a09d_compose.add_argument("--input", type=Path, required=True)
    ml_a09d_compose.add_argument("--manifest", type=Path)
    ml_a09d_compose.add_argument("--minutes-root", type=Path)
    ml_a09d_compose.add_argument("--shooting-root", type=Path)
    ml_a09d_compose.add_argument("--counts-root", type=Path)
    ml_a09d_compose.add_argument("--released-export", type=Path)
    ml_a09d_compose.add_argument("--output-dir", type=Path, required=True)
    ml_a09d_compose.add_argument("--output", type=Path)
    ml_a09d_compose.add_argument("--blocks")
    ml_a09d_compose.add_argument("--arms")
    ml_a09d_compose.add_argument("--draw-count", type=int, default=320)
    ml_a09d_compose.add_argument("--seed", type=int, default=20261220)
    ml_a09d_compose.add_argument("--max-dates-per-block", type=int)
    ml_a09d_compose.add_argument("--max-cases-per-date-role", type=int)
    ml_a09d_compose.add_argument("--max-cases-per-block", type=int)
    ml_a09d_compose.add_argument("--min-oof-rows", type=int, default=30)
    ml_a09d_compose.add_argument("--min-donor-rows", type=int, default=12)
    ml_a09d_compose.add_argument("--shrinkage", type=float, default=0.5)
    ml_a09d_compose.add_argument("--eig-floor", type=float, default=1e-6)
    ml_a09d_compose.add_argument("--fallback-mode",
                                 choices=("exclude", "empirical_donor"),
                                 default="exclude")
    ml_a09d_compose.add_argument("--bootstrap-replicates", type=int, default=200)
    ml_a09d_compose.add_argument("--bootstrap-seed", type=int, default=20261220)
    ml_a09d_compose.add_argument("--evidence-kind")
    ml_a09d_compose.add_argument("--synthetic-fixture", action="store_true")
    ml_a09d_compose.add_argument("--allow-synthetic-fixture", action="store_true")
    ml_a09d_compose.add_argument("--require-authoritative", action="store_true")
    ml_a09d_compose.add_argument("--require-production-comparator", action="store_true")
    ml_a09d_compose.add_argument("--auto-synthetic-comparator", action="store_true")
    ml_a09d_compose.add_argument("--no-development", action="store_true")
    ml_a09d_compose.add_argument("--overwrite", action="store_true")
    ml_a09d_compose.add_argument("--generated-at-utc")
    ml_a09d_compose.add_argument("--execution-timestamp")
    ml_a09d_verify = ml_sub.add_parser(
        "a09d-verify",
        help="Verify A09d export coherence, cutoffs, scoring and provenance")
    ml_a09d_verify.add_argument("--export-dir", type=Path, required=True)
    ml_a09d_verify.add_argument("--require-real", action="store_true")
    ml_a09d_verify.add_argument("--require-authoritative", action="store_true")
    ml_a09d_verify.add_argument("--require-production-comparator", action="store_true")
    ml_a09d_verify.add_argument("--output", type=Path)
    ml_a09d_blockers = ml_sub.add_parser(
        "a09d-real-blockers",
        help="Read-only probe/report of exact real A09d evidence blockers")
    ml_a09d_blockers.add_argument("--db", dest="a09d_db", type=Path)
    ml_a09d_blockers.add_argument("--minutes-root", type=Path)
    ml_a09d_blockers.add_argument("--shooting-root", type=Path)
    ml_a09d_blockers.add_argument("--counts-root", type=Path)
    ml_a09d_blockers.add_argument("--released-export", type=Path)
    ml_a09d_blockers.add_argument("--common-manifest", type=Path)
    ml_a09d_blockers.add_argument("--output", type=Path)
    options = parser.parse_args()
    if options.action == "serve":
        httpd = ThreadingHTTPServer(("127.0.0.1", options.port), handler(options.db))
        print(f"Player projections API: http://127.0.0.1:{httpd.server_port}", file=sys.stderr)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            httpd.server_close()
        return
    if options.action == "leagues":
        result = sources.discover(options.username, options.season)
    elif options.action == "schedule":
        if options.schedule_action in ("parse-nba", "validate-boundaries"):
            result = schedule_command(None, options)
        else:
            connect_fn = (service.connect_readonly
                          if options.schedule_action == "show"
                          else service.connect)
            with closing(connect_fn(options.db)) as db:
                result = schedule_command(db, options)
    elif options.action == "closing-audit":
        with closing(service.connect_readonly(options.db)) as db:
            result = service.closing_audit(db, feature_version=options.feature_version)
    elif options.action == "part-i-readiness":
        from . import readiness
        result = readiness.build_readiness_report(
            options.db, league=options.league, roster=options.roster,
            now=options.now, archive_dir=options.archive_dir,
            shared_dir=options.shared_dir,
            classify_sample=options.classify_sample)
        if options.output:
            readiness._write_json(result, options.output)
            return
    elif options.action == "final-coverage-audit":
        with closing(service.connect_readonly(options.db)) as db:
            result = service.final_coverage_audit(db, game=options.game)
    elif options.action == "period-audit":
        with closing(service.connect_readonly(options.db)) as db:
            result = service.period_audit(db)
    elif options.action == "period-backfill":
        with closing(service.connect(options.db)) as db:
            result = service.backfill_period_evidence(
                db, seasons=options.season, archive_dir=options.archive_dir,
                now=aware_now(options.now), offline=options.offline,
                replace_period_fields=options.replace_period_fields,
                include_missing=options.include_missing, dry_run=options.dry_run)
    elif options.action == "role-event":
        with closing(service.connect(options.db)) as db:
            result = service.add_role_event(
                db, player=options.player, event_type=options.type,
                effective_date=options.effective_date, known_from=options.known_from,
                end_date=options.end_date, team=options.team, note=options.note,
                observed_at=getattr(options, "observed_at", None),
                recorded_at=getattr(options, "recorded_at", None),
                source=getattr(options, "source", None),
                verified_backdated=bool(getattr(options, "verified_backdated", False)))
    elif options.action == "closing-backfill":
        with closing(service.connect(options.db)) as db:
            result = service.backfill_closing_evidence(
                db, seasons=options.season, archive_dir=options.archive_dir,
                now=options.now, offline=options.offline, dry_run=options.dry_run,
                replace_closing=options.replace_closing,
                include_rejected_evidence=not options.exclude_rejected_evidence,
                source=options.source,
                verified_backdated=options.verified_backdated,
                label_unverified_backdated=options.label_unverified_backdated,
                observation_type=options.observation_type,
                availability_assumption=options.availability_assumption)
    elif options.action == "closing-evidence-at":
        with closing(service.connect_readonly(options.db)) as db:
            result = service.closing_evidence_at(
                db, as_of=options.as_of, game=options.game,
                feature_version=options.feature_version, status=options.status)
    elif options.action == "ml":
        ml_action = str(getattr(options, "ml_action", "") or "")
        if ml_action == "replay-check-inputs":
            from . import ml_replay_runner
            result = ml_replay_runner.cli_command(options)
        elif ml_action in ("direct-oof-export", "direct-oof-grade"):
            from . import ml_direct_oof
            result = ml_direct_oof.cli_command(options)
        elif ml_action in (
                "tune-direct", "calibrate-direct", "fit-direct", "replay-direct",
                "export-dev-draws"):
            from . import ml_direct
            result = ml_direct.cli_command(options)
        elif ml_action.startswith("forest-"):
            from . import ml_forest
            result = ml_forest.cli_command(options)
        elif ml_action.startswith("minutes-"):
            from . import ml_minutes
            result = ml_minutes.cli_command(options)
        elif ml_action in (
                "tune-counts", "fit-counts", "evaluate-counts",
                "predict-counts-fixture"):
            from . import ml_counts
            result = ml_counts.cli_command(options)
        elif ml_action in (
                "fit-counts-oof", "verify-counts-oof",
                "predict-counts-oof"):
            from . import ml_counts_oof
            result = ml_counts_oof.cli_command(options)
        elif ml_action in ("components-fixture", "components-compose-fixture"):
            from . import ml_components
            result = ml_components.cli_command(options)
        elif ml_action.startswith("a09d-"):
            from . import ml_components_a09d
            result = ml_components_a09d.cli_command(options)
        elif ml_action.startswith("ensemble-"):
            from . import ml_ensemble
            result = ml_ensemble.cli_command(options)
        elif ml_action == "weekly-lockin-evaluate":
            from . import weekly_gate
            result = weekly_gate.cli_command(options)
        else:
            from . import ml_replay
            if ml_action in (
                    "build-features", "build-corrected-features",
                    "corrected-manifest", "corrected-audit",
                    "corrected-replay", "corrected-label-snapshot"):
                if getattr(options, "ml_db", None) is not None:
                    options.db = options.ml_db
            result = ml_replay.cli_command(options)
    elif options.action == "lock-in":
        from . import lock_in
        lock_readonly = options.lock_action in {
            "list", "list-evidence", "grade-as-of"}
        lock_connect = service.connect_readonly if lock_readonly else service.connect
        with closing(lock_connect(options.db)) as db:
            if options.lock_action == "record":
                result = lock_in.record(
                    db, league=options.league, roster=options.roster,
                    player=options.player, week=options.week,
                    decision_at=options.decision_at, score_to_beat=options.score_to_beat,
                    game_ids=options.game_ids, deadline=options.deadline,
                    forecast_issued_at=options.forecast_issued_at,
                    action=options.decision_action, score_source=options.score_source,
                    eligibility_source=options.eligibility_source,
                    season=options.season, matchup_id=options.matchup_id,
                    case_kind=options.case_kind, case_label=options.case_label,
                    evidence_ids=options.evidence_id, revision_of=options.revision_of)
            elif options.lock_action == "list":
                result = lock_in.list_decisions(
                    db, league=options.league, roster=options.roster,
                    week=options.week, decision_id=options.decision_id,
                    as_of=getattr(options, "as_of", None))
            elif options.lock_action == "import-evidence":
                payload = json.loads(Path(options.file).read_text())
                if isinstance(payload, dict):
                    if "evidenceRecords" in payload:
                        records = payload["evidenceRecords"]
                    elif "records" in payload:
                        records = payload["records"]
                    else:
                        records = payload
                else:
                    records = payload
                imported = lock_in.import_evidence_batch(
                    db, records,
                    trusted_artifact_roots=options.artifact_root,
                    capture_registry=options.capture_registry)
                result = {
                    "count": len(imported),
                    "verifiedCount": sum(
                        1 for item in imported if item.get("verified")),
                    "unverifiedCount": sum(
                        1 for item in imported if not item.get("verified")),
                    "evidenceRecords": imported,
                }
            elif options.lock_action == "list-evidence":
                result = lock_in.list_evidence(
                    db, evidence_id=options.evidence_id, source=options.source)
            elif options.lock_action == "attach-evidence":
                result = lock_in.attach_evidence(
                    db, options.decision_id, evidence_ids=options.evidence_id)
            elif options.lock_action == "grade-as-of":
                result = lock_in.grade_as_of(
                    db, options.decision_id,
                    now=getattr(options, "as_of", None))
            else:
                result = lock_in.finalize(
                    db, options.decision_id,
                    now=getattr(options, "as_of", None),
                    persist_replay=bool(
                        getattr(options, "persist_replay", False)))
    else:
        if not re.fullmatch(LEAGUE, options.league):
            raise ValueError("Invalid league ID")
        if options.action == "maintenance":
            from . import input_retention, retention
            days = retention.resolve_retention_days(options.retention_days)
            input_days = input_retention.resolve_retention_days(
                options.input_retention_days)
            coverage_requested = bool(options.input_retention_coverage)
            if days is None and input_days is None and not coverage_requested:
                raise ValueError(
                    "maintenance requires --retention-days N or "
                    f"{retention.ENV_RETENTION_DAYS} (draw expiry), "
                    "--input-retention-days N or "
                    f"{input_retention.ENV_COMPACT_RETENTION_DAYS} (compact "
                    "historical input expiry), or --input-retention-coverage; "
                    "pruning is off by default")
            if not options.db.exists():
                raise LookupError(f"Database does not exist: {options.db}")
            manifests = tuple(options.input_retention_manifest or ())
            kinds = (tuple(options.input_retention_kind)
                     if options.input_retention_kind else None)
            write_requested = days is not None or input_days is not None
            dry_run = bool(options.dry_run or not write_requested)

            def run_compact(db):
                result = {}
                if coverage_requested:
                    result["compactInputCoverage"] = input_retention.compact_input_coverage(
                        db, as_of=options.input_retention_as_of, kind=kinds,
                        include_pins=True)
                if input_days is not None:
                    result["inputRetention"] = input_retention.expire_compact_inputs(
                        db, retention_days=input_days, dry_run=dry_run,
                        kinds=kinds, extra_manifests=manifests)
                return result

            if dry_run:
                with closing(service.connect_readonly(options.db)) as db:
                    if days is not None:
                        result = retention.run_maintenance(
                            db, retention_days=days, dry_run=True,
                            league=options.league, roster=options.roster)
                    else:
                        result = {"dryRun": bool(options.dry_run),
                                  "applied": False, "retentionDays": None,
                                  "readOnly": True}
                    result["inputRetentionDays"] = input_days
                    result.update(run_compact(db))
            else:
                with closing(service.connect(options.db)) as db:
                    if days is not None:
                        result = retention.run_maintenance(
                            db, retention_days=days, dry_run=False,
                            league=options.league, roster=options.roster)
                    else:
                        result = {"dryRun": False, "applied": True,
                                  "retentionDays": None}
                    result["inputRetentionDays"] = input_days
                    result.update(run_compact(db))
                    if write_requested:
                        db.commit()
        else:
            refresh_retention_days = None
            if options.action == "refresh":
                from . import retention
                refresh_retention_days = retention.resolve_retention_days(options.retention_days)
            read_actions = {
                "projections", "player-lookup", "player-history",
                "evaluate", "scorecard", "backtest"}
            connect_fn = (service.connect_readonly
                          if options.action in read_actions else service.connect)
            with closing(connect_fn(options.db)) as db:
                if options.action == "refresh":
                    result = service.refresh(db, options.league, options.username, offline=options.offline,
                                             archive_dir=options.archive_dir, pdf=options.injury_report,
                                             roster=options.roster, retention_days=refresh_retention_days,
                                             refit_calibration=not options.reuse_calibration)
                elif options.action == "backtest":
                    from .backtest import run
                    value = service.snapshot(db, options.league)
                    ids = options.player or [p["playerId"] for p in value["roster"] if p["playerId"]]
                    if not 0 <= options.lead_days <= 14:
                        raise ValueError("lead-days must be from 0 to 14")
                    result = run(db, value, ids, limit=limit_n(options.games),
                                 lead_days=options.lead_days, league=options.league)
                elif options.action == "evaluate":
                    from .evaluation import evaluate
                    if not math.isfinite(options.threshold):
                        raise ValueError("threshold must be a finite number")
                    result = evaluate(db, options.league, options.roster,
                                      lead_hours(options.minimum_lead_hours), options.threshold,
                                      as_of=options.as_of)
                elif options.action == "scorecard":
                    from .scorecard import scorecard
                    start, end = date_range(options.start, options.end)
                    result = scorecard(
                        db, options.league, roster=options.roster, start=start, end=end,
                        model=options.model_version, scoring=options.scoring_version,
                        min_lead_hours=(lead_hours(options.minimum_lead_hours)
                                        if options.minimum_lead_hours is not None else None),
                        as_of=options.as_of)
                else:
                    value = service.snapshot(db, options.league, options.roster, options.as_of)
                    if options.action == "player-history":
                        if not options.player:
                            raise ValueError("NBA player ID required")
                        result = service.player_history(
                            db, value, options.player, limit_n(options.last_n), options.window,
                            fpts_thresholds=thresholds.parse_fpts_thresholds(options.fpts_thresholds),
                            minutes_thresholds=thresholds.parse_minutes_thresholds(
                                options.minutes_thresholds))
                    else:
                        keys = {"scoreToBeat": options.score_to_beat, "week": options.week,
                                "from": options.start, "to": options.end,
                                "gameIds": options.game_ids,
                                "fptsThresholds": options.fpts_thresholds,
                                "minutesThresholds": options.minutes_thresholds}
                        params = read_options({k: [v] for k, v in keys.items() if v is not None})
                        include_form = options.action == "player-lookup"
                        if options.action == "projections":
                            result = service.roster_view(value, db=db, **params)
                        elif options.player:
                            result = {**service.public_meta(value), **service.player_view(
                                value, options.player, db=db, include_form=include_form, **params)}
                            if include_form:
                                result = service.attach_advanced_context(db, value, options.player, result)
                        else:
                            matches = service.search(value, options.name or "")
                            result = ({"matches": matches} if len(matches) != 1 else {
                                **service.public_meta(value), **service.player_view(
                                    value, matches[0]["id"], db=db,
                                    include_form=include_form, **params)})
                            if include_form and len(matches) == 1:
                                result = service.attach_advanced_context(db, value, matches[0]["id"], result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    try:
        cli()
    except (LookupError, TypeError, ValueError, OSError) as exc:
        payload = {"error": str(exc)}
        if getattr(exc, "code", None):
            payload["code"] = exc.code
        if getattr(exc, "cli_details", False) and isinstance(
                getattr(exc, "details", None), dict) and exc.details:
            payload["details"] = exc.details
        issued = getattr(exc, "issuedAt", None) or getattr(exc, "issued_at", None)
        if issued:
            payload["issuedAt"] = issued
        print(json.dumps(payload), file=sys.stderr)
        sys.exit(1)
