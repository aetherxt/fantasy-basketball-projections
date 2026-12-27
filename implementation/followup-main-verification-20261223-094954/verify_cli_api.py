#!/usr/bin/env python3
"""Verify normal production CLI/API routes and defaults/constraints on a TEMP migrated DB copy."""
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request

MAIN = os.path.abspath(sys.argv[1])
BACKUP = os.path.abspath(sys.argv[2])
TEMP_DIR = os.path.abspath(sys.argv[3])
OUT = os.path.abspath(sys.argv[4])
SCRATCH = os.path.abspath(sys.argv[5])

sys.path.insert(0, MAIN)
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import fantasy_projections.model as model  # noqa: E402
import fantasy_projections.lock_in as lock_in  # noqa: E402
import fantasy_projections.retention as retention  # noqa: E402
import fantasy_projections.service as service  # noqa: E402

LEAGUE = "1411448359499075584"
ROSTER = "7"
PLAYER = "1642846"
TEMP_DB = os.path.join(TEMP_DIR, "player-projections.sqlite3")
PY = sys.executable


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def base_env():
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": MAIN,
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
        "TMPDIR": os.path.join(SCRATCH, "tmp"),
    })
    for key in ("FANTASY_PROJECTIONS_BASELINE_DB", "FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS",
                "FANTASY_PROJECTIONS_DB"):
        env.pop(key, None)
    return env


def summarize(obj):
    if not isinstance(obj, dict):
        return {"type": type(obj).__name__, "len": len(obj) if isinstance(obj, (list, str)) else None}
    summary = {"keys": sorted(obj.keys())}
    for key in ("modelVersion", "scoringVersion", "issuedAt", "leagueId", "rosterId", "schemaVersion",
                "error", "status"):
        if key in obj:
            summary[key] = obj[key]
    for key in ("players", "matches", "decisions", "results", "revisionCounts", "schemaVersion"):
        if key in obj and isinstance(obj[key], (list, dict)):
            summary[f"{key}Count"] = len(obj[key])
    return summary


def run_cli(args):
    cmd = [PY, "-m", "fantasy_projections", "--db", TEMP_DB] + args
    proc = subprocess.run(cmd, cwd=MAIN, env=base_env(), capture_output=True, text=True, timeout=180)
    parsed = None
    err_parsed = None
    if proc.stdout.strip():
        try:
            parsed = json.loads(proc.stdout)
        except Exception:
            parsed = None
    if proc.stderr.strip():
        # CLI writes only JSON error to stderr on failure, but some modules log.
        for line in reversed(proc.stderr.strip().splitlines()):
            try:
                err_parsed = json.loads(line)
                break
            except Exception:
                continue
    return {
        "command": cmd,
        "returncode": proc.returncode,
        "stdout_summary": summarize(parsed) if parsed is not None else proc.stdout[:500],
        "stderr_tail": proc.stderr.strip()[-500:],
        "stderr_json": err_parsed,
    }


def http_request(url, method="GET", body=None, headers=None):
    data = body
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, raw


def main():
    os.makedirs(TEMP_DIR, exist_ok=True)
    if os.path.exists(TEMP_DB):
        raise SystemExit(f"refusing to overwrite existing temp DB {TEMP_DB}")
    shutil.copy2(BACKUP, TEMP_DB)
    result = {"backup": BACKUP, "backup_sha256": sha256_file(BACKUP), "temp_db": TEMP_DB,
              "service_module": service.__file__}
    main_db = os.path.join(MAIN, "data/player-projections.sqlite3")
    result["main_db_sha256_before"] = sha256_file(main_db)
    result["main_backup_sha256_before"] = sha256_file(BACKUP)

    # Migrate temp copy once via normal main service.connect().
    db = service.connect(TEMP_DB)
    db.close()
    con = sqlite3.connect(TEMP_DB)
    tables = [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    snapshots = con.execute("SELECT league, roster, issued FROM snapshots ORDER BY issued").fetchall()
    integrity = [r[0] for r in con.execute("PRAGMA integrity_check").fetchall()]
    fk = len(con.execute("PRAGMA foreign_key_check").fetchall())
    raw_pbp_table = con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='game_events'").fetchone()
    raw_pbp_rows = con.execute("SELECT COUNT(*) FROM game_events").fetchone()[0] if raw_pbp_table else 0
    con.close()
    temp_sha_migrated = sha256_file(TEMP_DB)
    result["temp_migration"] = {
        "tables": len(tables), "snapshots": len(snapshots), "integrity": integrity,
        "foreign_key_violations": fk, "sha256_after_migration": temp_sha_migrated,
        "size_after_migration": os.path.getsize(TEMP_DB),
        "raw_pbp_table": raw_pbp_table[0] if raw_pbp_table else None,
        "raw_pbp_rows": raw_pbp_rows,
    }

    # CLI routes (read paths; maintenance default refusal + read-only coverage).
    cli_commands = [
        ("projections", ["projections", "--league", LEAGUE, "--roster", ROSTER, "--json"]),
        ("player_lookup", ["player-lookup", "--league", LEAGUE, "--roster", ROSTER,
                           "--player", PLAYER, "--json"]),
        ("player_history", ["player-history", "--league", LEAGUE, "--roster", ROSTER,
                            "--player", PLAYER, "--last-n", "5", "--json"]),
        ("schedule_show", ["schedule", "show", "--league", LEAGUE]),
        ("evaluate", ["evaluate", "--league", LEAGUE, "--roster", ROSTER]),
        ("scorecard", ["scorecard", "--league", LEAGUE, "--roster", ROSTER]),
        ("closing_audit", ["closing-audit"]),
        ("lock_in_list", ["lock-in", "list", "--league", LEAGUE, "--roster", ROSTER]),
        ("maintenance_default_refusal", ["maintenance", "--league", LEAGUE, "--roster", ROSTER,
                                         "--dry-run"]),
        ("maintenance_coverage_readonly", ["maintenance", "--league", LEAGUE, "--roster", ROSTER,
                                           "--dry-run", "--input-retention-coverage"]),
    ]
    cli_results = {}
    for name, args in cli_commands:
        cli_results[name] = run_cli(args)
    result["cli"] = cli_results

    # API routes via normal `serve` entrypoint.
    server = subprocess.Popen(
        [PY, "-m", "fantasy_projections", "--db", TEMP_DB, "serve", "--port", "0"],
        cwd=MAIN, env=base_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    api_results = {}
    try:
        port = None
        deadline = time.time() + 30
        while time.time() < deadline:
            line = server.stderr.readline()
            if not line:
                if server.poll() is not None:
                    break
                time.sleep(0.05)
                continue
            if "127.0.0.1:" in line:
                port = int(line.strip().rsplit(":", 1)[1])
                break
        if port is None:
            raise RuntimeError(f"API server did not start: rc={server.poll()} stderr={server.stderr.read()[:1000]}")
        base = f"http://127.0.0.1:{port}"
        get_routes = {
            "health": "/api/health",
            "openapi": "/api/v1/openapi.json",
            "roster_projections": f"/api/v1/leagues/{LEAGUE}/rosters/{ROSTER}/projections",
            "player_projections": f"/api/v1/leagues/{LEAGUE}/players/{PLAYER}/projections?rosterId={ROSTER}",
            "player_history": (
                f"/api/v1/leagues/{LEAGUE}/players/{PLAYER}/history?rosterId={ROSTER}"
                "&lastN=5&window=teamGames"),
            "schedule": f"/api/v1/leagues/{LEAGUE}/schedule",
            "scorecard": f"/api/v1/leagues/{LEAGUE}/scorecard",
            "evaluation": f"/api/v1/leagues/{LEAGUE}/evaluation",
            "closing": f"/api/v1/leagues/{LEAGUE}/closing",
        }
        for name, path in get_routes.items():
            status, payload = http_request(base + path)
            api_results[name] = {
                "status": status,
                "summary": summarize(payload),
                "openapi_version": payload.get("openapi") if isinstance(payload, dict) else None,
                "openapi_paths": len(payload.get("paths", {})) if isinstance(payload, dict) else None,
            }
        # Refresh route exists on explicit POST request only; invalid empty body rejected before any network/refresh.
        status, payload = http_request(
            base + f"/api/v1/leagues/{LEAGUE}/refresh", method="POST", body=b"{}",
            headers={"Content-Type": "application/json"})
        api_results["refresh_post_invalid_body"] = {
            "status": status,
            "payload": payload if isinstance(payload, dict) else str(payload)[:200],
        }
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=10)
    result["api"] = api_results

    # Defaults/constraints probes on main source + temp migrated DB.
    game = {"id": "g-constraint-probe", "week": 9, "date": "2026-12-17", "home": "DEN",
            "away": "LAL", "tipoff": "2026-12-18T02:00:00Z"}
    player = {"id": "1627750", "team": "DEN"}
    out_forecast = model.forecast(player, game, [], {"pts": 1}, {"status": "Out"})
    doubtful_forecast = model.forecast(player, game, [], {"pts": 1}, {"status": "Doubtful"})
    bonus_line = {
        "pts": 51, "fgm": 18, "fga": 30, "fg3m": 5, "fg3a": 10, "ftm": 10, "fta": 10,
        "oreb": 4, "dreb": 8, "ast": 10, "stl": 1, "blk": 1, "tov": 2, "pf": 2, "tf": 0, "ff": 0,
    }
    bonus_score = model.score(bonus_line, {"pts": .5, "reb": 1, "dd": 1.25, "td": 2.5,
                                           "bonus_pt_40p": 2.5, "bonus_pt_50p": 5})
    # Check persisted implementation JSON for activation claims/statuses.
    active_true = []
    activation_statuses = {}
    implementation_root = os.path.join(MAIN, "implementation")
    json_checked = 0
    for dp, dns, fns in os.walk(implementation_root):
        dns[:] = [d for d in dns if d != "__pycache__"]
        for fn in fns:
            if not fn.endswith(".json"):
                continue
            fp = os.path.join(dp, fn)
            try:
                data = json.load(open(fp, encoding="utf-8"))
            except Exception:
                continue
            json_checked += 1
            stack = [data]
            while stack:
                node = stack.pop()
                if isinstance(node, dict):
                    if "activationAllowed" in node:
                        if node["activationAllowed"] is True:
                            active_true.append(os.path.relpath(fp, MAIN))
                    if isinstance(node.get("activationStatus"), str):
                        st = node["activationStatus"]
                        activation_statuses[st] = activation_statuses.get(st, 0) + 1
                    stack.extend(node.values())
                elif isinstance(node, list):
                    stack.extend(node)
    # Scan non-test source for literal active claim.
    source_active_literal = []
    pkg_root = os.path.join(MAIN, "fantasy_projections")
    for fn in sorted(os.listdir(pkg_root)):
        if not fn.endswith(".py") or fn.startswith("test_"):
            continue
        fp = os.path.join(pkg_root, fn)
        text = open(fp, encoding="utf-8", errors="ignore").read()
        if '"activationAllowed": True' in text or '"activationAllowed": true' in text:
            source_active_literal.append(fn)
    result["constraints"] = {
        "released_default_model": model.VERSION,
        "released_default_model_matches": model.VERSION == "quarter-role-closing-6",
        "lock_in_rule": lock_in.RULE,
        "lock_in_tie_rule": lock_in.TIE_RULE,
        "lock_in_strict_matches": (lock_in.RULE == "FPTS > scoreToBeat"
                                   and lock_in.TIE_RULE.startswith("strictly greater")),
        "official_out": {
            "forecastBasis": out_forecast.get("forecastBasis"),
            "projectedFpts": out_forecast.get("projectedFpts"),
            "zero": out_forecast.get("projectedFpts", {}).get("p50") == 0,
        },
        "official_doubtful": {
            "forecastBasis": doubtful_forecast.get("forecastBasis"),
            "projectedFpts": doubtful_forecast.get("projectedFpts"),
            "zero": doubtful_forecast.get("projectedFpts", {}).get("p50") == 0,
        },
        "sleeper_bonuses": {
            "model_bonuses": model.BONUSES,
            "stacked_bonus_score": bonus_score,
            "expected_stacked_bonus_score": 48.75,
            "matches": bonus_score == 48.75,
        },
        "retention_off_by_default": {
            "resolve_retention_days_none": retention.resolve_retention_days(),
            "env_var": retention.ENV_RETENTION_DAYS,
            "explicit_14_days": retention.resolve_retention_days(14),
            "off_by_default": retention.resolve_retention_days() is None,
        },
        "raw_pbp_temp_only": {
            "temp_db_game_events_table": raw_pbp_table[0] if raw_pbp_table else None,
            "temp_db_raw_pbp_rows": raw_pbp_rows,
            "temporary_only": raw_pbp_rows == 0,
        },
        "refresh_on_request": {
            "api_post_refresh_route_validates_request": api_results.get("refresh_post_invalid_body", {}).get("status") == 400,
            "cli_refresh_help_available": run_cli(["refresh", "--help"])["returncode"] == 0,
            "read_routes_do_not_refresh": None,
        },
        "no_auto_fit_on_reads": None,
        "candidates": {
            "implementation_json_checked": json_checked,
            "implementation_activation_allowed_true": sorted(set(active_true)),
            "implementation_activation_statuses": activation_statuses,
            "non_test_source_activation_allowed_true_literals": source_active_literal,
            "all_candidates_inactive": not active_true and not source_active_literal,
        },
    }

    # Ordinary import / lazy optional ML independence probes.
    pure_code = (
        "import sys; from fantasy_projections import ml_replay_runner; "
        "bad = [name for name in ('numpy', 'sklearn', 'pandas', 'scipy', "
        "'fantasy_projections.ml_replay', 'fantasy_projections.ml_features', "
        "'fantasy_projections.ml_components_real') if name in sys.modules]; "
        "assert not bad, bad; print('pure-stdlib')")
    lazy_code = (
        "import sys; from fantasy_projections import model, replay_origin, __main__; "
        "bad = [name for name in ('fantasy_projections.ml_replay_runner', "
        "'fantasy_projections.ml_replay', 'fantasy_projections.ml_features') "
        "if name in sys.modules]; assert not bad, bad; print('lazy')")
    imports = {}
    for label, code in (("stdlib_runner", pure_code), ("lazy_read_imports", lazy_code)):
        proc = subprocess.run([PY, "-c", code], cwd=MAIN, env=base_env(), capture_output=True, text=True, timeout=120)
        imports[label] = {"returncode": proc.returncode, "stdout": proc.stdout.strip(),
                          "stderr": proc.stderr.strip()[-500:]}
    result["ordinary_imports"] = imports

    # Temp DB state after read probes; ensure no refresh/snapshot/fit mutation.
    con = sqlite3.connect(TEMP_DB)
    temp_after_sha = sha256_file(TEMP_DB)
    snapshots_after = con.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
    decisions_after = con.execute("SELECT COUNT(*) FROM lock_in_decisions").fetchone()[0]
    scorecard_after = con.execute("SELECT COUNT(*) FROM scorecard_records").fetchone()[0]
    integrity_after = [r[0] for r in con.execute("PRAGMA integrity_check").fetchall()]
    fk_after = len(con.execute("PRAGMA foreign_key_check").fetchall())
    con.close()
    result["temp_after_reads"] = {
        "sha256": temp_after_sha,
        "raw_unchanged_by_reads": temp_after_sha == temp_sha_migrated,
        "snapshots": snapshots_after, "decisions": decisions_after,
        "scorecard_records": scorecard_after, "integrity": integrity_after,
        "foreign_key_violations": fk_after,
        "no_new_snapshots": snapshots_after == len(snapshots),
        "no_new_decisions": decisions_after == 0,
        "no_new_scorecard": scorecard_after == 0,
    }
    result["constraints"]["refresh_on_request"]["read_routes_do_not_refresh"] = (
        snapshots_after == len(snapshots) and decisions_after == 0 and scorecard_after == 0)
    result["constraints"]["no_auto_fit_on_reads"] = (
        imports["stdlib_runner"]["stdout"] == "pure-stdlib"
        and imports["lazy_read_imports"]["stdout"] == "lazy"
        and snapshots_after == len(snapshots))

    result["main_db_sha256_after"] = sha256_file(main_db)
    result["main_backup_sha256_after"] = sha256_file(BACKUP)
    result["main_db_unchanged"] = (result["main_db_sha256_before"] == result["main_db_sha256_after"]
                                   and result["main_backup_sha256_before"] == result["main_backup_sha256_after"])
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({
        "temp_migration": result["temp_migration"],
        "cli_rcs": {k: v["returncode"] for k, v in cli_results.items()},
        "cli_summaries": {k: v["stdout_summary"] for k, v in cli_results.items()},
        "cli_errors": {k: v["stderr_json"] or v["stderr_tail"] for k, v in cli_results.items() if v["returncode"] != 0},
        "api_statuses": {k: v.get("status", v) for k, v in api_results.items()},
        "api_summaries": {k: {kk: vv for kk, vv in v.items() if kk != "status"} if isinstance(v, dict) else v for k, v in api_results.items()},
        "constraints": result["constraints"],
        "ordinary_imports": imports,
        "temp_after_reads": result["temp_after_reads"],
        "main_db_unchanged": result["main_db_unchanged"],
    }, indent=2))


if __name__ == "__main__":
    main()
