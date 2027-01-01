#!/usr/bin/env python3
"""End-to-end Fix 5a rehearsal on the compact SYNTHETIC replay DB.

Runs, from the repository root with the pinned interpreter:

1. ``build_synthetic_replay_db.py`` -> deterministic synthetic DB
   (``rotation-synthetic/synthetic-coverage.sqlite3`` + ``build-summary.json``);
2. the fixed Part II.5 builder (version 2) into
   ``rotation-synthetic/rehearsal/{evidence,fixture}``;
3. the builder's ``--check`` reproducibility verifier (no writes);
4. fixture + Part II.6 joint-weekly loader verification on the version-2
   fixture;
5. a compact OT evidence summary (``rehearsal-summary.json``) and a
   deterministic archive of the generated evidence/fixture bytes
   (``rehearsal-outputs.tar.gz``; extracted rehearsal dirs are removed by
   default to keep the repo compact -- pass ``--keep`` to retain them).

Everything is diagnostic/synthetic; nothing here is real replay evidence, the
archived version-1 fixture/evidence is never touched, and the Part II.6
outputs are never rewritten.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_joint_weekly as cj  # noqa: E402
from model import challenger_rotation as cr  # noqa: E402

HERE = Path(__file__).resolve().parent
ARCHIVED_EVIDENCE = ROOT / "implementation/prospective-2027/part-2-task-5"
ARCHIVED_FIXTURE = ROOT / "model/fixtures/prospective-2027/rotation"
BUILDER = ARCHIVED_EVIDENCE / "build_diagnostic.py"
DB_GENERATOR = HERE / "build_synthetic_replay_db.py"
SCHEMA = "fix5-rotation-synthetic-rehearsal-1"


def _rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _env() -> dict:
    env = dict(os.environ)
    env.update({"PYTHONDONTWRITEBYTECODE": "1",
                "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    return env


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(args, cwd=str(ROOT), env=_env(),
                          capture_output=True, text=True)


def _parse_sha256sums(path: Path) -> dict[str, str]:
    entries = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.strip():
            digest, name = raw.split(None, 1)
            entries[name.strip()] = digest
    return entries


def _deterministic_tar_gz(archive: Path, members: list[tuple[str, Path]]) -> None:
    """Write a byte-deterministic .tar.gz (sorted, mtime=0, uid/gid=0)."""
    archive.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for name, path in sorted(members, key=lambda item: item[0]):
                data = path.read_bytes()
                info = tarfile.TarInfo(name=name)
                info.size = len(data)
                info.mtime = 0
                info.mode = 0o644
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                tar.addfile(info, io.BytesIO(data))
    archive.write_bytes(buffer.getvalue())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(HERE / "synthetic-coverage.sqlite3"))
    parser.add_argument("--build-summary", default=str(HERE / "build-summary.json"))
    parser.add_argument("--rehearsal-dir", default=str(HERE / "rehearsal"))
    parser.add_argument("--summary-out", default=str(HERE / "rehearsal-summary.json"))
    parser.add_argument("--archive", default=str(HERE / "rehearsal-outputs.tar.gz"))
    parser.add_argument("--keep", action="store_true",
                        help="keep the extracted rehearsal/{evidence,fixture} dirs")
    args = parser.parse_args(argv)
    started = time.time()
    db_path = Path(args.db).resolve()
    build_summary_path = Path(args.build_summary).resolve()
    rehearsal_dir = Path(args.rehearsal_dir).resolve()
    evidence_dir = rehearsal_dir / "evidence"
    fixture_dir = rehearsal_dir / "fixture"
    summary_out = Path(args.summary_out).resolve()
    archive = Path(args.archive).resolve()

    if rehearsal_dir.exists():
        shutil.rmtree(rehearsal_dir)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    fixture_dir.mkdir(parents=True, exist_ok=True)

    python = sys.executable
    commands: list[str] = []

    # 1) synthetic DB
    cmd = [python, _rel(DB_GENERATOR), "--db", _rel(db_path),
           "--summary", _rel(build_summary_path)]
    result = _run(cmd)
    if result.returncode != 0:
        sys.stderr.write(result.stdout + result.stderr)
        raise SystemExit("synthetic DB build failed")
    commands.append(" ".join(["PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 "
                              "OMP_NUM_THREADS=1", *_rel_shell(cmd)]))
    build_summary = json.loads(build_summary_path.read_text(encoding="utf-8"))

    # 2) fixed builder end-to-end (new version, temp/rehearsal paths only)
    cmd = [python, _rel(BUILDER), "--db", _rel(db_path),
           "--out", _rel(evidence_dir), "--fixture-root", _rel(fixture_dir)]
    result = _run(cmd)
    if result.returncode != 0:
        sys.stderr.write(result.stdout + result.stderr)
        raise SystemExit("version-2 builder rehearsal failed")
    commands.append(" ".join(["PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 "
                              "OMP_NUM_THREADS=1", *_rel_shell(cmd)]))
    marker = result.stdout.rfind("\n{")
    build_stdout = json.loads(result.stdout[marker + 1:] if marker >= 0
                              else result.stdout)

    # 3) reproducibility check (no writes)
    cmd = [python, _rel(BUILDER), "--check", "--db", _rel(db_path),
           "--out", _rel(evidence_dir), "--fixture-root", _rel(fixture_dir)]
    result = _run(cmd)
    if result.returncode != 0:
        sys.stderr.write(result.stdout + result.stderr)
        raise SystemExit("version-2 builder --check failed")
    marker = result.stdout.rfind("\n{")
    check = json.loads(result.stdout[marker + 1:] if marker >= 0
                       else result.stdout)
    if not check.get("reproducible"):
        raise SystemExit(f"rehearsal --check not reproducible: {check}")
    commands.append(" ".join(["PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 "
                              "OMP_NUM_THREADS=1", *_rel_shell(cmd)]))

    # 4) read back the version-2 fixture through both consumers
    fixture_manifest = json.loads((fixture_dir / "manifest.json").read_text(
        encoding="utf-8"))
    fixture_expected = json.loads((fixture_dir / "expected.json").read_text(
        encoding="utf-8"))
    loaded = cr.load_rotation_fixture(fixture_dir, verify=True)
    package = cj.load_rotation_package(fixture_dir)
    assert loaded["manifest"]["fixtureId"] == cr.FIXTURE_ID
    assert fixture_manifest["fixtureVersion"] == cr.FIXTURE_VERSION
    assert package["source"] == "real_rotation_fixture"
    assert package["fixtureId"] == cr.FIXTURE_ID
    assert package["manifestSha256"] == _sha256_file(fixture_dir / "manifest.json")
    assert set(package["playerGames"]) == set(fixture_manifest["playerGameKeys"])

    # 5) OT evidence excerpt
    diagnostics = json.loads((evidence_dir / "diagnostic-summary.json").read_text(
        encoding="utf-8"))
    fixture_team_games = json.loads((fixture_dir / "team-games.json").read_text(
        encoding="utf-8"))["teamGames"]
    ot_counts_by_team_game = {}
    for item in fixture_team_games:
        counts: dict[str, int] = {}
        for value in item["otPeriods"]:
            counts[str(value)] = counts.get(str(value), 0) + 1
        ot_counts_by_team_game[item["teamGameId"]] = {
            "otSource": item["otSource"], "otPeriodsCounts": counts,
            "budgetMean": item["budgetMean"]}
    realized = {
        item["teamGameId"]: {
            "realizedOtPeriods": item["realizedOtPeriods"],
            "realizedTotalMinutes": round(item["realizedTotalMinutes"], 6),
            "budget": item["budget"],
            "budgetResidual": round(item["budgetResidual"], 6),
            "fallbackProfilePlayers": item["fallbackProfilePlayers"],
            "officialZeroOverridePlayers": [
                override["playerId"]
                for override in item["officialZeroOverridePlayers"]],
        }
        for item in diagnostics["realizedLineupUpperBound"]["teamGames"]}
    target_game_ot = {
        game_id: {
            "otProbabilities": payload["otProbabilities"],
            "otPeriodsMean": payload["otPeriodsMean"],
            "otPeriodsCounts": payload["otPeriodsCounts"],
            "homeOtHistory": payload["homeOtHistory"],
            "awayOtHistory": payload["awayOtHistory"],
            "otInferenceVersion": payload["otInferenceVersion"],
        }
        for game_id, payload in diagnostics["gameOt"].items()}
    history_teams = [team for team, history
                     in build_summary["teamLastTenOtHistories"].items()]
    history_1ot = sum(1 for team in history_teams
                      if 1 in build_summary["teamLastTenOtHistories"][team])
    history_2ot = sum(1 for team in history_teams
                      if 2 in build_summary["teamLastTenOtHistories"][team])
    ot_evidence = {
        "legacyVsFixedInference": build_summary["legacyVsFixedInference"],
        "fallbackQuarterMissingGame": build_summary["fallbackQuarterMissingGame"],
        "targetActualOt": build_summary["targetActualOt"],
        "targetOtOverrides": build_summary["targetOtOverrides"],
        "priorOtDistribution": build_summary["priorOtDistribution"],
        "leagueOtDistributionFixed": build_summary["leagueOtDistributionFixed"],
        "historyCoverage": {
            "teams": len(history_teams),
            "teamsWith1OtInLast10": history_1ot,
            "teamsWith2OtInLast10": history_2ot,
        },
        "targetGameOt": target_game_ot,
        "realizedOt": realized,
        "fixtureOtCountsByTeamGame": ot_counts_by_team_game,
        "realFixtureGames": {
            team_game_id: ot_counts_by_team_game[team_game_id]
            for team_game_id in fixture_manifest["metadata"]["realTeamGameIds"]},
        "syntheticSharedOt": {
            team_game_id: ot_counts_by_team_game[team_game_id]
            for team_game_id in fixture_manifest["auditCaseTeamGames"]["shared_ot"]},
        "version1Contrast": {
            "archivedRealGameOt": {
                "0022500318": {"otPeriodsCounts": {"0": 294, "2": 26},
                               "otProbabilities": [0.8756569517439082, 0.0,
                                                   0.12434304825609174]},
                "0022500320": {"otPeriodsCounts": {"0": 318, "2": 2},
                               "otProbabilities": [0.9827998088867654, 0.0,
                                                   0.017200191113234592]},
            },
            "note": ("Archived version 1 had drawn OT {0,2} only and 1OT "
                     "probability 0 for both real fixture games.  In the "
                     "synthetic rehearsal the prior histories include 1OT and "
                     "2OT games, so the fixed inference yields nonzero 1OT "
                     "probability and 0/1/2 draws; prior histories are "
                     "synthetic, so probability values are not comparable to "
                     "the archived real numbers."),
        },
    }

    # 6) evidence/fixture manifests + archive
    evidence_sums = _parse_sha256sums(evidence_dir / "SHA256SUMS")
    fixture_sums = _parse_sha256sums(fixture_dir / "SHA256SUMS")
    hashes_payload = json.loads((evidence_dir / "hashes.json").read_text(
        encoding="utf-8"))
    members: list[tuple[str, Path]] = []
    for path in sorted(evidence_dir.rglob("*")):
        if path.is_file():
            members.append((f"evidence/{path.relative_to(evidence_dir).as_posix()}",
                            path))
    for path in sorted(fixture_dir.rglob("*")):
        if path.is_file():
            members.append((f"fixture/{path.relative_to(fixture_dir).as_posix()}",
                            path))
    _deterministic_tar_gz(archive, members)
    archive_sha = _sha256_file(archive)

    source_hashes = {
        relative: _sha256_file(ROOT / relative)
        for relative in (
            "model/challenger_rotation.py",
            "tests/test_challenger_rotation.py",
            "implementation/prospective-2027/part-2-task-5/build_diagnostic.py",
            "implementation/prospective-2027/part-1-fix-5/rotation-synthetic/"
            "build_synthetic_replay_db.py",
            "implementation/prospective-2027/part-1-fix-5/rotation-synthetic/"
            "run_synthetic_rehearsal.py",
        )}
    summary = {
        "schemaVersion": SCHEMA,
        "generatedAtUtc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "synthetic": True,
        "notRealReplayData": True,
        "note": ("End-to-end rehearsal of the Fix 5a version-2 builder on a "
                 "compact synthetic replay DB (NO real replay archive). Never "
                 "use for Part II.6 re-pinning, release or confirmation "
                 "evidence; the archived version-1 fixture/evidence and the "
                 "Part II.6 outputs were not modified."),
        "commands": commands,
        "db": {"path": _rel(db_path), "sha256": _sha256_file(db_path),
               "bytes": db_path.stat().st_size, "synthetic": True},
        "buildSummary": {"path": _rel(build_summary_path),
                         "sha256": _sha256_file(build_summary_path),
                         "synthetic": True},
        "builder": {
            "edition": diagnostics["edition"],
            "fixtureId": fixture_manifest["fixtureId"],
            "fixtureVersion": fixture_manifest["fixtureVersion"],
            "rotationVersion": fixture_manifest["rotationVersion"],
            "otInferenceVersion": diagnostics["otInference"]["version"],
            "otInferencePolicy": diagnostics["otInference"]["policy"],
        },
        "fixture": {
            "manifestSha256": _sha256_file(fixture_dir / "manifest.json"),
            "expectedManifestSha256": fixture_expected["manifestSha256"],
            "fixtureDataSha256": fixture_manifest["fixtureDataSha256"],
            "expectedFixtureDataSha256": fixture_expected["fixtureDataSha256"],
            "files": fixture_manifest["files"],
            "teamGameCount": len(fixture_manifest["teamGameIds"]),
            "playerGameCount": len(fixture_manifest["playerGameKeys"]),
            "drawCount": fixture_manifest["drawCount"],
            "teamGameIds": fixture_manifest["teamGameIds"],
            "sha256sums": fixture_sums,
            "sha256sumsSha256": _sha256_file(fixture_dir / "SHA256SUMS"),
        },
        "evidence": {
            "manifestSha256": _sha256_file(evidence_dir / "SHA256SUMS"),
            "hashesJsonSha256": _sha256_file(evidence_dir / "hashes.json"),
            "artifactDigest": hashes_payload["artifactDigest"],
            "files": evidence_sums,
        },
        "check": check,
        "jointWeeklyLoad": {
            "source": package["source"],
            "fixtureId": package["fixtureId"],
            "fixtureVersion": package["fixtureVersion"],
            "manifestSha256": package["manifestSha256"],
            "playerGames": len(package["playerGames"]),
            "teamGameIds": package["teamGameIds"],
            "note": ("model.challenger_joint_weekly.load_rotation_package reads "
                     "and hash-verifies the version-2 rehearsal fixture without "
                     "code changes; the actual Part II.6 rerun is blocked by "
                     "the missing Task 2 artifacts/main DB/Sleeper sources."),
        },
        "counts": diagnostics["counts"],
        "constraints": diagnostics["constraints"],
        "transfers": {key: diagnostics["transfers"][key] for key in (
            "playerGames", "teamGames", "meanAbsTransferPlayerGame",
            "meanSignedTransferPlayerGame", "meanResidualTeamMinutes",
            "meanBudgetTeamMinutes", "meanOtPeriods")},
        "lineAudit": {
            "feasibleRotation": diagnostics["lineAudit"]["feasibleRotation"],
            "independentExposure": diagnostics["lineAudit"]["independentExposure"],
            "breakdown": diagnostics["lineAudit"]["breakdown"],
        },
        "otEvidence": ot_evidence,
        "syntheticCohortNote": build_summary["syntheticCohortNote"],
        "buildSummaryTargetTeamGames": build_summary["targetTeamGames"],
        "archive": {
            "path": _rel(archive),
            "sha256": archive_sha,
            "bytes": archive.stat().st_size,
            "deterministic": True,
            "members": {
                **{f"evidence/{name}": digest
                   for name, digest in evidence_sums.items()},
                **{f"fixture/{name}": digest
                   for name, digest in fixture_sums.items()},
            },
            "extractCommand": (
                f"mkdir -p {_rel(rehearsal_dir)} && tar -xzf {_rel(archive)} "
                f"-C {_rel(rehearsal_dir)}"),
            "note": ("Archive is deterministic (sorted members, mtime=0, "
                     "uid/gid=0). The extracted evidence/fixture dirs are "
                     "removed after archiving by default; pass --keep to "
                     "retain them. The rehearsal was run before the Fix 5a "
                     "report existed, so hashes.json 'reports' covers the "
                     "archived version-1 report; code, evidence and fixture "
                     "entries are covered."),
        },
        "sourceHashes": source_hashes,
        "elapsedSeconds": round(time.time() - started, 2),
    }
    summary_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    if not args.keep:
        shutil.rmtree(rehearsal_dir)
    print(json.dumps({
        "rehearsal": "ok",
        "synthetic": True,
        "archive": summary["archive"]["path"],
        "archiveSha256": archive_sha,
        "archiveBytes": archive.stat().st_size,
        "summary": _rel(summary_out),
        "fixtureManifestSha256": summary["fixture"]["manifestSha256"],
        "fixtureDataSha256": summary["fixture"]["fixtureDataSha256"],
        "dbSha256": summary["db"]["sha256"],
        "edition": diagnostics["edition"],
        "fixtureId": fixture_manifest["fixtureId"],
        "fixtureVersion": fixture_manifest["fixtureVersion"],
        "reproducible": check["reproducible"],
        "playerGames": diagnostics["counts"]["playerGames"],
        "otTargetGames": {gid: payload["otPeriodsCounts"]
                          for gid, payload in target_game_ot.items()},
        "realizedOt": {team_game: payload["realizedOtPeriods"]
                       for team_game, payload in realized.items()},
        "elapsedSeconds": summary["elapsedSeconds"],
    }, indent=2))
    return 0


def _rel_shell(command: list[str]) -> list[str]:
    """Render command tokens with project-relative paths where applicable."""
    rendered = []
    for token in command:
        try:
            path = Path(token)
            if token != sys.executable and path.is_absolute():
                rendered.append(_rel(path))
                continue
        except OSError:
            pass
        rendered.append(token)
    return rendered


if __name__ == "__main__":
    raise SystemExit(main())
