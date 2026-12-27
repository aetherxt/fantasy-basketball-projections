#!/usr/bin/env python3
"""Merge verified integration source + additive durable implementation artifacts into main."""
import hashlib
import json
import os
import shutil
import sys

MAIN = os.path.abspath(sys.argv[1])
INTEG = os.path.abspath(sys.argv[2])
MANIFEST_PATH = os.path.join(INTEG, "implementation",
                             "integration-source-manifest-followup-20261223T094346Z.json")
OUT = os.path.abspath(sys.argv[3])

LAYOUT_METADATA = {"BASELINE_PATH.txt", "BASELINE_RUN_STAMP.txt"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def entry_ok(root, rel, meta):
    path = os.path.join(root, rel)
    if not os.path.isfile(path) or os.path.islink(path):
        return False, None
    size = os.path.getsize(path)
    sha = sha256_file(path)
    return (size == meta["bytes"] and sha == meta["sha256"]), {"size": size, "sha256": sha}


def main():
    manifest = json.load(open(MANIFEST_PATH, encoding="utf-8"))
    source_files = manifest["integration"]["sourceFiles"]
    support_files = manifest["integration"]["supportFiles"]

    # 0. Verify integration manifest against integration tree itself (except publication artifacts)
    source_mismatches = []
    for rel, meta in sorted(source_files.items()):
        ok, _ = entry_ok(INTEG, rel, meta)
        if not ok:
            source_mismatches.append(rel)
    support_mismatches = []
    for rel, meta in sorted(support_files.items()):
        ok, _ = entry_ok(INTEG, rel, meta)
        if not ok:
            support_mismatches.append(rel)
    if source_mismatches or support_mismatches:
        raise SystemExit(f"manifest mismatch in integration tree: source={source_mismatches} support={support_mismatches}")

    # 1. Merge source files listed in source manifest, excluding integration-only layout metadata.
    copied_source = []
    identical_source = []
    for rel, meta in sorted(source_files.items()):
        if rel in LAYOUT_METADATA:
            continue
        if rel.startswith("plan/") or rel == "plan":
            raise SystemExit(f"refusing to touch plan path from source manifest: {rel}")
        src = os.path.join(INTEG, rel)
        dst = os.path.join(MAIN, rel)
        if not os.path.isfile(src) or os.path.islink(src):
            raise SystemExit(f"integration source missing or symlink: {src}")
        src_sha = sha256_file(src)
        if os.path.isfile(dst) and not os.path.islink(dst):
            dst_sha = sha256_file(dst)
            if dst_sha == src_sha:
                identical_source.append(rel)
                continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        copied_source.append({"path": rel, "bytes": os.path.getsize(dst), "sha256": sha256_file(dst),
                              "previous": "existed" if os.path.isfile(dst) else "new"})

    # 2. Additively merge all integration implementation files (support manifest + publication artifacts),
    #    refusing to overwrite any differing existing main implementation file.
    integ_impl = os.path.join(INTEG, "implementation")
    impl_files = []
    for dp, dns, fns in os.walk(integ_impl):
        dns[:] = [d for d in dns if d != "__pycache__"]
        for fn in fns:
            if fn.endswith(".pyc"):
                continue
            fp = os.path.join(dp, fn)
            if os.path.islink(fp):
                raise SystemExit(f"unexpected symlink in integration implementation: {fp}")
            impl_files.append(os.path.relpath(fp, INTEG))
    copied_impl = []
    identical_impl = []
    for rel in sorted(impl_files):
        src = os.path.join(INTEG, rel)
        dst = os.path.join(MAIN, rel)
        src_sha = sha256_file(src)
        if os.path.isfile(dst) and not os.path.islink(dst):
            if sha256_file(dst) != src_sha:
                raise SystemExit(f"refusing to overwrite differing existing main implementation file: {rel}")
            identical_impl.append(rel)
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        copied_impl.append({"path": rel, "bytes": os.path.getsize(dst), "sha256": sha256_file(dst)})

    # 3. Verify post-copy main source/support entries against manifest.
    source_verify_missing = []
    source_verify_mismatch = []
    for rel, meta in sorted(source_files.items()):
        if rel in LAYOUT_METADATA:
            continue
        ok, info = entry_ok(MAIN, rel, meta)
        if info is None:
            source_verify_missing.append(rel)
        elif not ok:
            source_verify_mismatch.append(rel)
    support_verify_missing = []
    support_verify_mismatch = []
    for rel, meta in sorted(support_files.items()):
        ok, info = entry_ok(MAIN, rel, meta)
        if info is None:
            support_verify_missing.append(rel)
        elif not ok:
            support_verify_mismatch.append(rel)

    # Main implementation files before-copy count not available now; record main impl total count after copy.
    main_impl_files = []
    main_impl_root = os.path.join(MAIN, "implementation")
    for dp, dns, fns in os.walk(main_impl_root):
        dns[:] = [d for d in dns if d != "__pycache__"]
        for fn in fns:
            if fn.endswith(".pyc"):
                continue
            main_impl_files.append(os.path.relpath(os.path.join(dp, fn), MAIN))

    summary = {
        "manifest_path": MANIFEST_PATH,
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "source_tree_hash_expected": manifest["integration"]["sourceTreeHash"],
        "support_tree_hash_expected": manifest["integration"]["supportTreeHash"],
        "integration_manifest_self_check": {"source_ok": len(source_files), "support_ok": len(support_files)},
        "layout_metadata_excluded": sorted(LAYOUT_METADATA),
        "source_copied": copied_source,
        "source_copied_count": len(copied_source),
        "source_identical_count": len(identical_source),
        "source_manifest_entries_total": len(source_files),
        "implementation_copied": copied_impl,
        "implementation_copied_count": len(copied_impl),
        "implementation_identical_preserved_count": len(identical_impl),
        "implementation_integration_total": len(impl_files),
        "main_implementation_total_files_after": len(main_impl_files),
        "source_verification": {"missing": source_verify_missing, "mismatch": source_verify_mismatch},
        "support_verification": {"missing": support_verify_missing, "mismatch": support_verify_mismatch},
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({
        "source_copied_count": len(copied_source),
        "source_identical_count": len(identical_source),
        "source_copied_paths": [x["path"] for x in copied_source],
        "implementation_copied_count": len(copied_impl),
        "implementation_identical_preserved_count": len(identical_impl),
        "main_implementation_total_files_after": len(main_impl_files),
        "source_verify_missing": source_verify_missing,
        "source_verify_mismatch": source_verify_mismatch,
        "support_verify_missing": support_verify_missing,
        "support_verify_mismatch": support_verify_mismatch,
    }, indent=2))
    if source_verify_missing or source_verify_mismatch or support_verify_missing or support_verify_mismatch:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
