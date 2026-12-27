#!/usr/bin/env python3
"""Static validation for merged main: py_compile, strict JSON, OpenAPI, fixture checksums, manifest/plan checks."""
import hashlib
import json
import os
import py_compile
import subprocess
import sys

MAIN = os.path.abspath(sys.argv[1])
INTEG = os.path.abspath(sys.argv[2])
SCRATCH = os.path.abspath(sys.argv[3])
OUT = os.path.abspath(sys.argv[4])
PYCACHE = os.path.join(SCRATCH, "pycache-static")

EXCLUDE_DIRS = {".venv", "subagent_work", "__pycache__", "data"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def walk_files(root, exts=None, skip_top_plan=False):
    out = []
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in EXCLUDE_DIRS]
        for fn in fns:
            if exts is not None and not any(fn.endswith(e) for e in exts):
                continue
            fp = os.path.join(dp, fn)
            if os.path.islink(fp):
                continue
            out.append(os.path.relpath(fp, root))
    return sorted(out)


def strict_json_loads(text):
    def bad_constant(value):
        raise ValueError(f"non-standard JSON constant {value!r}")
    return json.loads(text, parse_constant=bad_constant)


def main():
    result = {}

    # 1. py_compile all source .py files under fantasy_projections (excluding .venv/subagent_work/__pycache__).
    py_files = []
    pkg_root = os.path.join(MAIN, "fantasy_projections")
    for dp, dns, fns in os.walk(pkg_root):
        dns[:] = [d for d in dns if d not in EXCLUDE_DIRS]
        for fn in sorted(fns):
            if fn.endswith(".py"):
                py_files.append(os.path.join(dp, fn))
    os.makedirs(PYCACHE, exist_ok=True)
    compiled = 0
    compile_errors = []
    for path in py_files:
        rel = os.path.relpath(path, MAIN)
        cfile = os.path.join(PYCACHE, rel.replace(os.sep, "__") + ".pyc")
        try:
            py_compile.compile(path, cfile=cfile, doraise=True)
            compiled += 1
        except Exception as exc:
            compile_errors.append({"path": rel, "error": str(exc)})
    result["py_compile"] = {"count": compiled, "total": len(py_files), "errors": compile_errors,
                            "result": "PY_COMPILE_OK" if not compile_errors else "FAIL"}

    # 2. strict JSON parse: all JSON under fantasy_projections source tree (matches integration scope)
    src_json_files = walk_files(pkg_root, exts=[".json"])
    src_json_errors = []
    for rel in src_json_files:
        path = os.path.join(pkg_root, rel)
        try:
            strict_json_loads(open(path, encoding="utf-8").read())
        except Exception as exc:
            src_json_errors.append({"path": os.path.join("fantasy_projections", rel), "error": str(exc)})
    # Also strict-parse all JSON outside excluded dirs (source + implementation/plan) for completeness.
    repo_json_files = []
    for top in ("fantasy_projections", "implementation", "plan"):
        root = os.path.join(MAIN, top)
        if os.path.isdir(root):
            repo_json_files.extend([os.path.join(top, rel) for rel in walk_files(root, exts=[".json"])])
    repo_json_files = sorted(set(repo_json_files))
    repo_json_errors = []
    for rel in repo_json_files:
        path = os.path.join(MAIN, rel)
        try:
            strict_json_loads(open(path, encoding="utf-8").read())
        except Exception as exc:
            repo_json_errors.append({"path": rel, "error": str(exc)})
    result["strict_json"] = {
        "source_count": len(src_json_files), "source_errors": src_json_errors,
        "source_result": "JSON_PARSE_OK" if not src_json_errors else "FAIL",
        "repo_count": len(repo_json_files), "repo_errors": repo_json_errors,
    }

    # 3. OpenAPI validation
    openapi_path = os.path.join(pkg_root, "openapi.json")
    doc = strict_json_loads(open(openapi_path, encoding="utf-8").read())
    refs = []
    def collect_refs(obj):
        if isinstance(obj, dict):
            if "$ref" in obj and isinstance(obj["$ref"], str):
                refs.append(obj["$ref"])
            for v in obj.values():
                collect_refs(v)
        elif isinstance(obj, list):
            for v in obj:
                collect_refs(v)
    collect_refs(doc)
    def resolve_pointer(pointer):
        cur = doc
        for part in pointer.lstrip("#/").split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            elif isinstance(cur, list):
                cur = cur[int(part)]
            else:
                return False
        return True
    unresolved = [r for r in refs if not (r.startswith("#/") and resolve_pointer(r))]
    operation_errors = []
    method_names = {"get", "put", "post", "delete", "options", "head", "patch", "trace"}
    operation_count = 0
    for path, item in (doc.get("paths") or {}).items():
        if not isinstance(item, dict):
            operation_errors.append(f"{path}: not object")
            continue
        for method, op in item.items():
            if method.lower() in method_names:
                operation_count += 1
                if not isinstance(op, dict) or "responses" not in op:
                    operation_errors.append(f"{method.upper()} {path}: missing responses")
    tokens = ["claimedSourcePublishedAt", "verifiedSourcePublishedAt", "verificationBlockers",
              "artifactDigest", "historyDisposition", "historyPersistenceStatus", "liveOnly"]
    text = open(openapi_path, encoding="utf-8").read()
    result["openapi"] = {
        "openapi": doc.get("openapi"),
        "paths": len(doc.get("paths") or {}),
        "operations": operation_count,
        "info": doc.get("info"),
        "refs": len(refs),
        "unresolved_refs": unresolved,
        "operation_errors": operation_errors,
        "tokens": {t: (t in text) for t in tokens},
        "valid": doc.get("openapi") == "3.1.0" and len(doc.get("paths") or {}) == 11
                 and not unresolved and not operation_errors,
    }

    # 4. Fixture/checksum checks: run sha256sum -c on every SHA256SUMS under main
    checksum_files = []
    for top in ("fantasy_projections", "implementation"):
        root = os.path.join(MAIN, top)
        if os.path.isdir(root):
            for rel in walk_files(root):
                if os.path.basename(rel) == "SHA256SUMS":
                    checksum_files.append(os.path.join(top, rel))
    checksum_files.sort()
    checksum_results = []
    for rel in checksum_files:
        path = os.path.join(MAIN, rel)
        proc = subprocess.run(["sha256sum", "-c", "SHA256SUMS"],
                              cwd=os.path.dirname(path), capture_output=True, text=True)
        out_lines = [line for line in proc.stdout.splitlines() if line.strip()]
        failed = [line for line in out_lines if not line.endswith(": OK")]
        checksum_results.append({
            "path": rel, "entries": len(out_lines), "exit_code": proc.returncode,
            "failed": failed, "stderr": proc.stderr.strip()[:500],
        })

    # Publication sidecar SHA-256 checks copied into main implementation.
    sidecars = [
        "implementation/integration-source-manifest-followup-20261223T094346Z.json.sha256",
        "implementation/followup-integration-handoff-20261223T094346Z.json.sha256",
    ]
    sidecar_results = []
    for rel in sidecars:
        path = os.path.join(MAIN, rel)
        if not os.path.isfile(path):
            sidecar_results.append({"path": rel, "error": "missing"})
            continue
        line = open(path, encoding="utf-8").read().strip()
        expected, name = line.split()[0], line.split()[-1]
        target = os.path.join(os.path.dirname(path), name)
        actual = sha256_file(target) if os.path.isfile(target) else None
        sidecar_results.append({"path": rel, "expected": expected, "actual": actual,
                                "ok": expected == actual})
    result["fixture_checksums"] = {
        "files": checksum_results,
        "all_ok": all(r["exit_code"] == 0 and not r["failed"] for r in checksum_results),
        "publication_sidecars": sidecar_results,
        "publication_sidecars_ok": all(r.get("ok") for r in sidecar_results),
    }

    # 5. Post-merge manifest verification against main
    manifest_path = os.path.join(MAIN, "implementation",
                                 "integration-source-manifest-followup-20261223T094346Z.json")
    manifest = strict_json_loads(open(manifest_path, encoding="utf-8").read())
    sf = manifest["integration"]["sourceFiles"]
    sup = manifest["integration"]["supportFiles"]
    layout = {"BASELINE_PATH.txt", "BASELINE_RUN_STAMP.txt"}
    def verify_entries(entries, root, skip=()):
        missing, mismatch = [], []
        for rel, meta in sorted(entries.items()):
            if rel in skip:
                continue
            path = os.path.join(root, rel)
            if not os.path.isfile(path):
                missing.append(rel)
                continue
            if os.path.getsize(path) != meta["bytes"] or sha256_file(path) != meta["sha256"]:
                mismatch.append(rel)
        return {"checked": len(entries) - len(skip), "missing": missing, "mismatch": mismatch}
    def canonical_tree_hash(entries):
        payload = json.dumps(entries, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
    result["post_merge_manifest"] = {
        "manifest_sha256": sha256_file(manifest_path),
        "source_tree_hash": manifest["integration"]["sourceTreeHash"],
        "source_tree_hash_recomputed": canonical_tree_hash(sf),
        "support_tree_hash": manifest["integration"]["supportTreeHash"],
        "support_tree_hash_recomputed": canonical_tree_hash(sup),
        "source_verify": verify_entries(sf, MAIN, skip=layout),
        "support_verify": verify_entries(sup, MAIN),
        "layout_metadata_excluded": sorted(layout),
    }

    # 6. Plan untouched check vs pre-merge integration baseline copy
    def tree_hash(root):
        entries = []
        for dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d != "__pycache__"]
            for fn in fns:
                fp = os.path.join(dp, fn)
                if os.path.islink(fp) or fp.endswith(".pyc"):
                    continue
                rel = os.path.relpath(fp, root)
                entries.append([rel, os.path.getsize(fp), sha256_file(fp)])
        entries.sort()
        return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest(), len(entries)
    main_plan_hash, main_plan_count = tree_hash(os.path.join(MAIN, "plan"))
    integ_plan_hash, integ_plan_count = tree_hash(os.path.join(INTEG, "plan"))
    result["plan_untouched"] = {
        "main_plan_tree_hash": main_plan_hash, "main_plan_files": main_plan_count,
        "integration_baseline_plan_tree_hash": integ_plan_hash,
        "integration_baseline_plan_files": integ_plan_count,
        "identical": main_plan_hash == integ_plan_hash and main_plan_count == integ_plan_count,
    }

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({
        "py_compile": f"{result['py_compile']['result']} {result['py_compile']['count']}",
        "strict_json_source": f"{result['strict_json']['source_result']} {result['strict_json']['source_count']}",
        "strict_json_repo": f"{result['strict_json']['repo_count']} errors={len(result['strict_json']['repo_errors'])}",
        "openapi": result["openapi"],
        "fixture_checksums": {
            "files": len(checksum_results),
            "all_ok": result["fixture_checksums"]["all_ok"],
            "entries": sum(r["entries"] for r in checksum_results),
            "failures": [r for r in checksum_results if r["exit_code"] != 0 or r["failed"]],
            "publication_sidecars_ok": result["fixture_checksums"]["publication_sidecars_ok"],
        },
        "post_merge_manifest": result["post_merge_manifest"],
        "plan_untouched": result["plan_untouched"],
    }, indent=2))
    bad = (compile_errors or src_json_errors or not result["openapi"]["valid"]
           or not result["fixture_checksums"]["all_ok"]
           or not result["fixture_checksums"]["publication_sidecars_ok"]
           or result["post_merge_manifest"]["source_verify"]["missing"]
           or result["post_merge_manifest"]["source_verify"]["mismatch"]
           or result["post_merge_manifest"]["support_verify"]["missing"]
           or result["post_merge_manifest"]["support_verify"]["mismatch"]
           or not result["plan_untouched"]["identical"])
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
