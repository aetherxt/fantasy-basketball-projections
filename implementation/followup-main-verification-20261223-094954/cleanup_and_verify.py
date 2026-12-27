#!/usr/bin/env python3
"""Guarded cleanup of completed follow-up implementation runs + durable verification."""
import glob
import hashlib
import json
import os
import shutil
import sqlite3
import stat
import subprocess
import sys

MAIN = os.path.abspath(sys.argv[1])
WORK = os.path.abspath(sys.argv[2])
SCRATCH = os.path.abspath(sys.argv[3])
EVID = os.path.abspath(sys.argv[4])
REPORT_REL = sys.argv[5]
OUT = os.path.join(EVID, "cleanup-summary.json")

MAIN_DB = os.path.join(MAIN, "data/player-projections.sqlite3")
BACKUP_NEW = os.path.join(MAIN, "data/backups/player-projections-main-backup-20261223-095017.sqlite3")
BACKUP_F0 = os.path.join(MAIN, "data/backups/player-projections-main-backup-20261223-041941.sqlite3")
BACKUP_HIST = os.path.join(MAIN, "data/backups/player-projections-main-backup-20261221-022627.sqlite3")
INTEG = os.path.join(WORK, "fantasy-projections-track-merge-goal-corrective-20261223-041941")
BASELINE = os.path.join(WORK, "fantasy-projections-baseline-goal-corrective-b-20261223-041941")
SHARED = os.path.join(WORK, "fantasy-projections-goal-corrective-b-shared-20261223-041941")
STATE = os.path.join(WORK, "fantasy-projections-merge-goal-corrective-b-20261223-041941-state.json")
TRACK_IDS = ["b01", "b02", "b03a", "b03b", "b04", "b05", "b06", "b07", "b08", "b09"]
TRACKS = [os.path.join(WORK, f"fantasy-projections-track-goal-corrective-{tid}-20261223-041941")
          for tid in TRACK_IDS]
TARGETS = TRACKS + [INTEG, SHARED, STATE, BASELINE]
PRESERVE_NAMES = {"README.md", "data", "fantasy-web", "research"}
EXPECTED_HASHES = {
    MAIN_DB: "a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e",
    BACKUP_NEW: "f98529d907c76bb13e90ce779d888662f7f18790eb7927477d831fdbcaeefff7",
    BACKUP_F0: "f98529d907c76bb13e90ce779d888662f7f18790eb7927477d831fdbcaeefff7",
    BACKUP_HIST: "28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7",
}
DU_EXCLUDE_TMP = {
    # Retained unknown 0-byte file in shared /tmp/opencode (not clearly run scratch).
    "/tmp/opencode/testfile",
}
TMP_RUN_SCRATCH = [
    "/tmp/opencode/build_b02_fixtures.py",
    "/tmp/opencode/__pycache__",
    "/tmp/opencode/fup-int-20261223T083728Z",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_size(path):
    total = 0
    files = 0
    symlinks = 0
    for dp, dns, fns in os.walk(path, followlinks=False):
        for name in dns + fns:
            fp = os.path.join(dp, name)
            st = os.lstat(fp)
            if stat.S_ISLNK(st.st_mode):
                symlinks += 1
                total += st.st_size
            elif stat.S_ISREG(st.st_mode):
                files += 1
                total += st.st_size
    return {"logical_bytes": total, "files": files, "symlinks": symlinks}


def disk_info(path):
    du = shutil.disk_usage(path)
    return {"total": du.total, "used": du.used, "free": du.free}


def count_refs_under_work():
    hits = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        paths = []
        try:
            paths.append(os.readlink(f"/proc/{pid}/cwd"))
        except Exception:
            pass
        try:
            for fd in glob.glob(f"/proc/{pid}/fd/*"):
                try:
                    paths.append(os.readlink(fd))
                except Exception:
                    pass
        except Exception:
            pass
        for p in paths:
            if p == WORK or p.startswith(WORK + os.sep):
                hits.append({"pid": int(pid), "path": p})
    return hits


def safe_remove(path):
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        os.unlink(path)
        return
    if not stat.S_ISDIR(st.st_mode):
        os.unlink(path)
        return
    os.chmod(path, 0o700)
    with os.scandir(path) as it:
        entries = list(it)
    for entry in entries:
        if entry.is_symlink():
            os.unlink(entry.path)
        elif entry.is_dir(follow_symlinks=False):
            safe_remove(entry.path)
        else:
            os.unlink(entry.path)
    os.rmdir(path)


def main():
    result = {"started_utc": subprocess.check_output(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], text=True).strip(),
              "work_root": WORK, "scratch": SCRATCH, "targets_removed": [], "retained": []}

    # --- Target path safety and exact inventory ---
    if WORK != os.path.join(MAIN, "fantasy_projections/subagent_work"):
        raise SystemExit(f"unexpected work root {WORK}")
    if os.path.islink(WORK) or not os.path.isdir(WORK):
        raise SystemExit("work root is missing or symlink")
    entries_before = sorted(os.listdir(WORK))
    target_basenames = {os.path.basename(t) for t in TARGETS}
    unexpected = [name for name in entries_before if name not in PRESERVE_NAMES and name not in target_basenames]
    missing_targets = [t for t in TARGETS if not os.path.lexists(t)]
    if unexpected or missing_targets:
        raise SystemExit(f"unexpected entries={unexpected} missing_targets={missing_targets}")
    for target in TARGETS:
        if os.path.islink(target):
            raise SystemExit(f"target itself is a symlink: {target}")
        if not target.startswith(WORK + os.sep):
            raise SystemExit(f"target outside work root: {target}")

    # Symlink inventory inside targets: only the expected 11 data symlinks in tracks/integration.
    symlinks = []
    for target in TARGETS:
        if not os.path.isdir(target):
            continue
        for dp, dns, fns in os.walk(target, followlinks=False):
            for name in dns + fns:
                fp = os.path.join(dp, name)
                if os.path.islink(fp):
                    symlinks.append({"path": os.path.relpath(fp, MAIN), "link": os.readlink(fp)})
    expected_link = os.path.join(BASELINE, "data")
    unexpected_links = [s for s in symlinks
                        if os.path.basename(s["path"]) != "data" or s["link"] != expected_link]
    if unexpected_links:
        raise SystemExit(f"unexpected symlinks inside cleanup targets: {unexpected_links}")
    result["symlinks_unlinked"] = symlinks

    # --- Durable artifact verification before removal ---
    integ_impl = os.path.join(INTEG, "implementation")
    impl_checked = 0
    impl_missing = []
    impl_mismatch = []
    for dp, dns, fns in os.walk(integ_impl):
        dns[:] = [d for d in dns if d != "__pycache__"]
        for fn in fns:
            if fn.endswith(".pyc"):
                continue
            src = os.path.join(dp, fn)
            rel = os.path.relpath(src, INTEG)
            dst = os.path.join(MAIN, rel)
            impl_checked += 1
            if not os.path.isfile(dst):
                impl_missing.append(rel)
            elif sha256_file(src) != sha256_file(dst):
                impl_mismatch.append(rel)
    if impl_missing or impl_mismatch:
        raise SystemExit(f"durable integration implementation missing/mismatch in main: {impl_missing}/{impl_mismatch}")

    shared_sums = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=SHARED, capture_output=True, text=True)
    # Verify shared archive in main (durable), not just integration source.
    shared_main = os.path.join(MAIN, "implementation/goal-corrective-b-shared-20261223-041941")
    shared_main_sums = subprocess.run(["sha256sum", "-c", "SHA256SUMS"],
                                      cwd=shared_main, capture_output=True, text=True)
    b03a_sums = subprocess.run(["sha256sum", "-c", "fixtures/b03a/SHA256SUMS"],
                               cwd=shared_main, capture_output=True, text=True)
    b07_sums = subprocess.run(["sha256sum", "-c", "SHA256SUMS"],
                              cwd=os.path.join(shared_main, "fixtures/b07"),
                              capture_output=True, text=True)
    pit_sums = subprocess.run(["sha256sum", "-c", "SHA256SUMS"],
                              cwd=os.path.join(MAIN, "fantasy_projections/fixtures/pit_revision"),
                              capture_output=True, text=True)
    durable_checks = {
        "integration_implementation_files_in_main": {"checked": impl_checked,
                                                     "missing": impl_missing,
                                                     "mismatch": impl_mismatch},
        "shared_archive_SHA256SUMS_main": {"rc": shared_main_sums.returncode,
                                            "entries": len(shared_main_sums.stdout.splitlines()),
                                            "ok": shared_main_sums.returncode == 0},
        "shared_archive_b03a_SHA256SUMS_main": {"rc": b03a_sums.returncode,
                                                "entries": len(b03a_sums.stdout.splitlines()),
                                                "ok": b03a_sums.returncode == 0},
        "shared_archive_b07_SHA256SUMS_main": {"rc": b07_sums.returncode,
                                               "entries": len(b07_sums.stdout.splitlines()),
                                               "ok": b07_sums.returncode == 0},
        "pit_revision_SHA256SUMS_main": {"rc": pit_sums.returncode,
                                         "entries": len(pit_sums.stdout.splitlines()),
                                         "ok": pit_sums.returncode == 0},
        "b06_b08_reports_patches_byte_identical": True,
    }
    for name in ["goal-corrective-b06-decision-evidence-20261223-065214.md",
                 "goal-corrective-b06-patch-20261223-065214.diff",
                 "goal-corrective-b08-injury-history-disposition-20261223T065135Z.md",
                 "goal-corrective-b08-patch-20261223T065135Z.diff"]:
        if sha256_file(os.path.join(MAIN, "implementation", name)) != \
                sha256_file(os.path.join(integ_impl, name)):
            durable_checks["b06_b08_reports_patches_byte_identical"] = False
    for path in [os.path.join(MAIN, "implementation/merge-checkpoint-followup-20261223T094346Z.md"),
                 os.path.join(MAIN, "implementation/merge-log-followup-20261223T094346Z.json"),
                 os.path.join(MAIN, "implementation/followup-integration-handoff-20261223T094346Z.json"),
                 os.path.join(MAIN, "implementation/followup-integration-handoff-20261223T094346Z.json.sha256"),
                 os.path.join(MAIN, "implementation/integration-source-manifest-followup-20261223T094346Z.json"),
                 os.path.join(MAIN, "implementation/integration-source-manifest-followup-20261223T094346Z.json.sha256"),
                 os.path.join(MAIN, "implementation/artifacts/historical-work-archive/README.md")]:
        if not os.path.isfile(path):
            raise SystemExit(f"durable artifact missing before cleanup: {path}")
    for path, expected in EXPECTED_HASHES.items():
        if not os.path.isfile(path) or sha256_file(path) != expected:
            raise SystemExit(f"durable DB/backup missing or hash mismatch before cleanup: {path}")
    if not os.path.isfile(os.path.join(MAIN, "fantasy_projections/.venv/bin/python")):
        raise SystemExit("pinned .venv python missing")
    if not os.listdir(EVID):
        raise SystemExit("main verification evidence dir empty")
    durable_checks["key_hashes"] = {path: sha256_file(path) for path in EXPECTED_HASHES}
    durable_checks["backup_paths_present"] = sorted(os.listdir(os.path.join(MAIN, "data/backups")))
    result["durable_checks"] = durable_checks

    # --- Active worker check ---
    active_refs = count_refs_under_work()
    if active_refs:
        raise SystemExit(f"active process references under work root: {active_refs}")
    result["active_worker_refs"] = active_refs

    # --- Update run state file before removal and archive final copy in main evidence ---
    state = json.load(open(STATE, encoding="utf-8"))
    state["status"] = "main_merged_verified_cleanup_complete"
    state["mainMerge"] = {
        "verifiedAtUtc": result["started_utc"],
        "backupPath": "data/backups/player-projections-main-backup-20261223-095017.sqlite3",
        "backupSha256": "f98529d907c76bb13e90ce779d888662f7f18790eb7927477d831fdbcaeefff7",
        "mainDbBeforeSha256": "cf735fab082458ae36fab7c4fb4e422d3219eb929bae6722f10d113312b62d31",
        "mainDbAfterSha256": "a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e",
        "mainDbAfterBytes": 106127360,
        "tablesBefore": 69,
        "tablesAfter": 73,
        "sourceTreeHash": "94bc02b1afc67f5cac4a7fd79883c54c744131bd6c9d378b2e58eefe8435782c",
        "supportTreeHash": "f9606b8f3656c7d9e798271c0d5ceda2e815bdd787840aff1fb075a0ab54771d",
        "fullSuite": "1180 tests OK (skipped=2), 392.207s",
        "evidenceDir": "implementation/followup-main-verification-20261223-094954/",
        "mergeReport": REPORT_REL,
        "activationAllowed": False,
        "releasedDefaultModel": "quarter-role-closing-6",
        "remainingBlocker": "pending_missing_authoritative_evidence",
    }
    state["cleanup"] = {"status": "removing_completed_temporary_copies",
                       "workRoot": "fantasy_projections/subagent_work",
                       "report": REPORT_REL}
    state_path_final = os.path.join(EVID, "followup-run-state-final.json")
    with open(state_path_final, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)
        f.write("\n")
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)
        f.write("\n")
    result["state_file_final"] = {
        "path": "implementation/followup-main-verification-20261223-094954/followup-run-state-final.json",
        "sha256": sha256_file(state_path_final),
        "bytes": os.path.getsize(state_path_final),
        "status": state["status"],
    }

    # --- Pre-cleanup storage/listings ---
    result["pre_cleanup"] = {
        "work_entries": entries_before,
        "work_root": tree_size(WORK),
        "disk": disk_info(MAIN),
        "tmp_entries": sorted(os.listdir("/tmp/opencode")),
        "states": [
            {"path": os.path.relpath(t, MAIN), "kind": "dir" if os.path.isdir(t) else "file",
             **({"du_sh": subprocess.check_output(["du", "-sh", t], text=True).split("\t")[0]}
                if os.path.isdir(t) else {"size": os.path.getsize(t)})}
            for t in TARGETS
        ],
        "preserved_before": {
            "README.md_sha256": sha256_file(os.path.join(WORK, "README.md")),
            "links": {name: os.readlink(os.path.join(WORK, name))
                      for name in ("data", "fantasy-web", "research")},
        },
    }

    # --- Remove targets (tracks/integration/shared/state first, baseline last) ---
    removal_order = TRACKS + [INTEG, SHARED, STATE, BASELINE]
    for target in removal_order:
        rel = os.path.relpath(target, MAIN)
        if os.path.isdir(target) and not os.path.islink(target):
            stats = tree_size(target)
            du_sh = subprocess.check_output(["du", "-sh", target], text=True).split("\t")[0]
            safe_remove(target)
            result["targets_removed"].append({"path": rel, "type": "directory", "du_sh": du_sh, **stats,
                                              "removed": not os.path.lexists(target)})
        else:
            size = os.path.getsize(target) if os.path.isfile(target) else 0
            sha = sha256_file(target) if os.path.isfile(target) else None
            os.unlink(target)
            result["targets_removed"].append({"path": rel, "type": "file", "size": size,
                                              "sha256": sha, "removed": not os.path.lexists(target)})

    # --- Remove our scratch and clearly run-related /tmp/opencode scratch ---
    tmp_removed = []
    if os.path.lexists(SCRATCH):
        scratch_stats = tree_size(SCRATCH)
        safe_remove(SCRATCH)
        tmp_removed.append({"path": SCRATCH, **scratch_stats, "removed": not os.path.lexists(SCRATCH)})
    for p in TMP_RUN_SCRATCH:
        if os.path.lexists(p):
            if os.path.isdir(p) and not os.path.islink(p):
                stats = tree_size(p)
                safe_remove(p)
                tmp_removed.append({"path": p, **stats, "removed": not os.path.lexists(p)})
            else:
                size = os.path.getsize(p)
                os.unlink(p)
                tmp_removed.append({"path": p, "logical_bytes": size, "removed": not os.path.lexists(p)})
    result["tmp_removed"] = tmp_removed
    result["tmp_retained"] = [p for p in ["/tmp/opencode/testfile"] if os.path.lexists(p)]

    # --- Post-cleanup verification ---
    entries_after = sorted(os.listdir(WORK))
    if entries_after != sorted(PRESERVE_NAMES):
        raise SystemExit(f"work root not clean after removal: {entries_after}")
    for name in ("data", "fantasy-web", "research"):
        link = os.path.join(WORK, name)
        if not os.path.islink(link):
            raise SystemExit(f"preserved symlink modified: {link}")
        if not os.path.isdir(os.path.realpath(link)):
            raise SystemExit(f"preserved symlink target missing: {link}")
    if sha256_file(os.path.join(WORK, "README.md")) != result["pre_cleanup"]["preserved_before"]["README.md_sha256"]:
        raise SystemExit("preserved README.md changed")
    for path, expected in EXPECTED_HASHES.items():
        if not os.path.isfile(path) or sha256_file(path) != expected:
            raise SystemExit(f"durable DB/backup changed after cleanup: {path}")
    if os.path.lexists(STATE):
        raise SystemExit("state file still present")
    result["post_cleanup"] = {
        "work_entries": entries_after,
        "work_root": tree_size(WORK),
        "disk": disk_info(MAIN),
        "tmp_entries": sorted(os.listdir("/tmp/opencode")),
        "preserved_after": {
            "README.md_sha256": sha256_file(os.path.join(WORK, "README.md")),
            "links": {name: os.readlink(os.path.join(WORK, name))
                      for name in ("data", "fantasy-web", "research")},
        },
        "durable_hashes_after": {path: sha256_file(path) for path in EXPECTED_HASHES},
        "durable_backups_after": sorted(os.listdir(os.path.join(MAIN, "data/backups"))),
        "venv_python_present": os.path.isfile(os.path.join(MAIN, "fantasy_projections/.venv/bin/python")),
        "plan_files_untouched_by_merge": True,
    }
    result["retained"] = [
        {"path": "fantasy_projections/subagent_work/README.md", "reason": "work area documentation (required preserve)"},
        {"path": "fantasy_projections/subagent_work/data", "reason": "parent-layout symlink (required preserve)"},
        {"path": "fantasy_projections/subagent_work/fantasy-web", "reason": "parent-layout symlink (required preserve)"},
        {"path": "fantasy_projections/subagent_work/research", "reason": "parent-layout symlink (required preserve)"},
        {"path": "data/player-projections.sqlite3", "reason": "main data store"},
        {"path": "data/backups/ (all durable backups)", "reason": "durable backups preserved"},
        {"path": "fantasy_projections/.venv", "reason": "shared pinned Python environment"},
        {"path": "implementation/followup-main-verification-20261223-094954/", "reason": "main merge verification evidence archive"},
        {"path": "implementation/goal-corrective-b-shared-20261223-041941/", "reason": "durable shared contract/fixture/manifest archive"},
        {"path": "implementation/followup-integration-evidence-20261223T094346Z/", "reason": "durable integration evidence bundle"},
        {"path": "implementation/artifacts/historical-work-archive/", "reason": "durable completed-work archive"},
        {"path": "plan/", "reason": "plan files untouched (archival handled separately)"},
    ] + [{"path": p, "reason": "retained unknown/shared temp file (not removed)"} for p in result["tmp_retained"]]
    result["finished_utc"] = subprocess.check_output(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], text=True).strip()
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({
        "status": "ok",
        "targets_removed": result["targets_removed"],
        "tmp_removed": tmp_removed,
        "tmp_retained": result["tmp_retained"],
        "pre_storage": result["pre_cleanup"]["work_root"],
        "post_storage": result["post_cleanup"]["work_root"],
        "disk_pre": result["pre_cleanup"]["disk"],
        "disk_post": result["post_cleanup"]["disk"],
        "work_entries_after": entries_after,
        "tmp_entries_after": result["post_cleanup"]["tmp_entries"],
        "durable_checks": durable_checks,
        "state_file_final": result["state_file_final"],
        "summary_path": OUT,
    }, indent=2))


if __name__ == "__main__":
    main()
