#!/usr/bin/env python3
"""Part II.6 dependency recheck against the regenerated rotation v2 fixture.

The archived Part II.6 evidence (``ii5-feasible-real-games*.json``,
``fixture-evaluation.json``, ``fixture-summary.json``, ``task2-real-team-weeks*``,
``diagnostic-summary.json``) was produced with rotation fixture v1
(``7373bc82…``) and is left untouched.  This script runs the two scenarios
that do not require the missing Task 2 merged-prediction arrays:

* synthetic weekly-fixture evaluation, and
* ``ii5-feasible-real-games`` (the four real 2025-12-02 team-games from the
  active rotation fixture, using the tracked Task 2 outcome manifest);

against the active **v2** rotation fixture and writes the recheck outputs to
``rotation-v2-recheck/``.  Scenario A (``task2-real-team-weeks``) is reported
as not rerun because ``data/eval/20261230/online-role-updates/predictions/
predictions-merged.npz`` and the Dec 29 Sleeper run sources are absent.

Inputs used (all local/tracked except the live Sleeper player directory):
- active rotation fixture: ``model/fixtures/prospective-2027/rotation/`` (v2)
- tracked Task 2 outcomes:
  ``implementation/evaluation-run-20261230/online-role-updates/case-manifest/outcomes.jsonl.gz``
- league/roster settings: saved Sleeper inputs under
  ``/home/aether/Documents/data/sleeper/1411448359499075584/`` or live Sleeper
- players: live ``/v1/players/nba`` (or ``--players`` JSON file)
- NBA name mapping: ``model/nba-player-names.json``

Run from the project root with the pinned interpreter::

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\
      model/.venv/bin/python \\
      implementation/prospective-2027/part-2-task-6/rotation_v2_recheck.py
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_joint_weekly as cj  # noqa: E402
from model import prospective_contract as pc  # noqa: E402
from model import sources  # noqa: E402

HERE = Path(__file__).resolve().parent
ARCHIVED = HERE
RECHECK = HERE / "rotation-v2-recheck"
TASK2_OUTCOMES = (
    ROOT
    / "implementation/evaluation-run-20261230/online-role-updates/case-manifest/outcomes.jsonl.gz"
)
LEAGUE = "1411448359499075584"
SLEEPER_SAVED = Path("/home/aether/Documents/data/sleeper") / LEAGUE
PLAYER_NAMES = ROOT / "model" / "nba-player-names.json"


def _load_runner():
    spec = importlib.util.spec_from_file_location(
        "ii6_run_diagnostic_recheck", HERE / "run_diagnostic.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256_file(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _norm(name) -> str:
    return " ".join(str(name or "").lower().replace(".", "").replace("'", "").split())


def _load_outcomes() -> dict:
    outcomes = {}
    with gzip.open(TASK2_OUTCOMES, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            outcomes[(str(row["gameId"]), str(row["playerId"]))] = row
    return outcomes


def _load_league() -> dict:
    saved = SLEEPER_SAVED / "league-2026.json"
    if saved.exists():
        return json.loads(saved.read_text(encoding="utf-8"))
    return sources.http_json(f"{sources.SLEEPER}/league/{LEAGUE}")


def _load_players(path: Path | None) -> dict:
    if path is not None:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    return sources.http_json(f"{sources.SLEEPER}/players/nba")


def _identity_map(players: dict) -> tuple[dict, dict]:
    names = json.loads(PLAYER_NAMES.read_text(encoding="utf-8"))["players"]
    lookup = defaultdict(list)
    for nba_id, name in names.items():
        lookup[_norm(name)].append(str(nba_id))
    sleeper_to_nba = {}
    for sleeper_id, data in (players or {}).items():
        if not isinstance(data, dict):
            continue
        name = data.get("full_name") or " ".join(
            filter(None, [data.get("first_name"), data.get("last_name")]))
        matches = lookup[_norm(name)]
        if len(matches) == 1:
            sleeper_to_nba[str(sleeper_id)] = matches[0]
    return sleeper_to_nba, {v: k for k, v in sleeper_to_nba.items()}


def _changed_arm_paths(old: dict, new: dict) -> dict:
    """Report which arms changed and top-level numeric deltas."""
    old_rows = old.get("armRows") or {}
    new_rows = new.get("armRows") or {}
    changed = {}
    for arm in sorted(set(old_rows) | set(new_rows)):
        a, b = old_rows.get(arm), new_rows.get(arm)
        if a == b:
            continue
        entry = {"changed": True}
        wa = ((a or {}).get("weeklyHigh") or {}).get("all") or {}
        wb = ((b or {}).get("weeklyHigh") or {}).get("all") or {}
        for key in ("n", "meanBrier", "crps"):
            if wa.get(key) != wb.get(key):
                entry[f"weeklyHigh.{key}"] = {"archivedV1": wa.get(key),
                                              "recheckV2": wb.get(key)}
        ma = (a or {}).get("matchup") or {}
        mb = (b or {}).get("matchup") or {}
        for key in ("homeWinBrier", "meanPredictedHomeWin"):
            if ma.get(key) != mb.get(key):
                entry[f"matchup.{key}"] = {"archivedV1": ma.get(key),
                                           "recheckV2": mb.get(key)}
        changed[arm] = entry
    return changed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--players", type=Path, default=None,
                        help="Sleeper /players/nba JSON (default: fetch live)")
    parser.add_argument("--out", type=Path, default=RECHECK)
    args = parser.parse_args(argv)
    started = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rd = _load_runner()
    rotation = cj.load_rotation_package()
    rotation_manifest = json.loads(
        (cj.ROTATION_FIXTURE_DIR / "manifest.json").read_text(encoding="utf-8"))
    print(json.dumps({"rotationSource": rotation["source"],
                      "rotationFixtureId": rotation["fixtureId"],
                      "rotationManifestSha256": rotation["manifestSha256"],
                      "rotationPlayerGames": len(rotation["playerGames"])}),
          flush=True)

    # --- 1. synthetic weekly-fixture evaluation against v2 rotation fixture ---
    fixture_cases = cj.load_weekly_fixture()
    fixture_result = cj.evaluate_cases(fixture_cases, rotation=rotation)
    fixture_summary = rd._summary(
        "weekly-fixture-v2-recheck", fixture_result,
        "Synthetic complete-line weekly fixture; not real evidence. "
        "Recheck run on the regenerated v2 rotation fixture (2027-01-02).")
    (out / "fixture-evaluation.json").write_text(
        json.dumps(rd._compact(fixture_result), indent=1) + "\n", encoding="utf-8")
    (out / "fixture-summary.json").write_text(
        json.dumps(fixture_summary, indent=1) + "\n", encoding="utf-8")
    print("fixture evaluation done", round(time.time() - started, 1), "s",
          flush=True)

    # --- 2. ii5-feasible-real-games (scenario B) against v2 fixture ---
    outcomes = _load_outcomes()
    league = _load_league()
    players = _load_players(args.players)
    sleeper_to_nba, nba_to_sleeper = _identity_map(players)
    real_keys = [key for key, entry in rotation["playerGames"].items()
                 if entry.get("season") == "2025"]
    rosters_by_team = defaultdict(list)
    for key in real_keys:
        entry = rotation["playerGames"][key]
        rosters_by_team[entry["teamId"]].append(entry["playerId"])
    rotation_cases = rd._build_rotation_real_cases(
        rotation, rosters_by_team, league, players, nba_to_sleeper, outcomes)
    rotation_result = cj.evaluate_cases(rotation_cases, rotation=rotation)
    rotation_summary = rd._summary(
        "ii5-feasible-real-games-v2-recheck", rotation_result,
        "Real 2025-12-02 games from the regenerated v2 rotation fixture; "
        "complete feasible box lines exactly rescored; NBA teams as diagnostic "
        "rosters; tracked Task 2 outcome manifest; v2 recheck (2027-01-02). "
        "Scenario A (task2-real-team-weeks) not rerun: Task 2 merged "
        "predictions/Sleeper run sources are absent.")
    (out / "ii5-feasible-real-games.json").write_text(
        json.dumps(rd._compact(rotation_result), indent=1) + "\n", encoding="utf-8")
    (out / "ii5-feasible-real-games-summary.json").write_text(
        json.dumps(rotation_summary, indent=1) + "\n", encoding="utf-8")
    print("ii5 feasible real games done", round(time.time() - started, 1), "s",
          json.dumps(rotation_result["counts"]), flush=True)

    # --- 3. compare with archived v1 outputs and summarise ---
    archived_fixture = json.loads(
        (ARCHIVED / "fixture-summary.json").read_text(encoding="utf-8"))
    archived_real = json.loads(
        (ARCHIVED / "ii5-feasible-real-games-summary.json").read_text(encoding="utf-8"))
    comparison = {
        "fixtureEvaluation": {
            "archivedRotation": archived_fixture.get("rotation"),
            "recheckRotation": fixture_summary.get("rotation"),
            "countsEqual": archived_fixture.get("counts") == fixture_summary.get("counts"),
            "changedArms": _changed_arm_paths(archived_fixture, fixture_summary),
        },
        "ii5FeasibleRealGames": {
            "archivedRotation": archived_real.get("rotation"),
            "recheckRotation": rotation_summary.get("rotation"),
            "countsEqual": archived_real.get("counts") == rotation_summary.get("counts"),
            "changedArms": _changed_arm_paths(archived_real, rotation_summary),
        },
        "task2RealTeamWeeks": {
            "rerun": False,
            "blockedReason": (
                "data/eval/20261230/online-role-updates/predictions/"
                "predictions-merged.npz and data/eval/20261229/dec16-29/"
                "refresh-runs/20261229T070133610379Z/sources are absent; "
                "archived v1 outputs remain untouched"),
        },
    }
    recheck = {
        "schemaVersion": "part2-task6-rotation-v2-recheck-1",
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "evidenceRole": "diagnostic_recheck",
        "activationAllowed": False,
        "releaseEligible": False,
        "rotation": {
            "fixtureId": rotation["fixtureId"],
            "fixtureVersion": rotation.get("fixtureVersion"),
            "manifestSha256": rotation["manifestSha256"],
            "fixtureDataSha256": rotation_manifest.get("fixtureDataSha256"),
            "source": rotation["source"],
            "archivedV1ManifestSha256": "7373bc82dfa86a20d25bbdc4bc7ea28ef883b87be41a8b36f1d191d3173f1d62",
        },
        "inputs": {
            "outcomes": {"path": str(TASK2_OUTCOMES.relative_to(ROOT)),
                         "sha256": _sha256_file(TASK2_OUTCOMES)},
            "league": {"source": "saved Sleeper inputs" if (
                SLEEPER_SAVED / "league-2026.json").exists() else "live Sleeper",
                       "leagueId": league.get("league_id"),
                       "season": league.get("season")},
            "players": {"source": str(args.players) if args.players else "live Sleeper /players/nba",
                        "count": len(players or {})},
            "mainDbPresent": (ROOT / "data" / "player-projections.sqlite3").exists(),
            "archivedOutputsUntouched": True,
        },
        "scenarios": {
            "fixtureEvaluation": {"rerun": True,
                                  "counts": fixture_summary.get("counts")},
            "ii5FeasibleRealGames": {"rerun": True,
                                     "counts": rotation_summary.get("counts")},
            "task2RealTeamWeeks": comparison["task2RealTeamWeeks"],
        },
        "comparison": comparison,
        "note": (
            "Recheck of the Part II.6 diagnostic against the regenerated v2 "
            "rotation fixture. Scenarios fixtureEvaluation and "
            "ii5FeasibleRealGames ran; scenario task2RealTeamWeeks remains "
            "blocked and the archived v1 outputs were not modified. The v1 "
            "outputs remain valid for the archived v1 fixture only."),
    }
    (out / "recheck-summary.json").write_text(
        json.dumps(recheck, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8")
    print("recheck done", round(time.time() - started, 1), "s", flush=True)
    print(json.dumps({
        "fixtureCountsEqual": comparison["fixtureEvaluation"]["countsEqual"],
        "realCountsEqual": comparison["ii5FeasibleRealGames"]["countsEqual"],
        "fixtureChangedArms": sorted(comparison["fixtureEvaluation"]["changedArms"]),
        "realChangedArms": sorted(comparison["ii5FeasibleRealGames"]["changedArms"]),
    }, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
