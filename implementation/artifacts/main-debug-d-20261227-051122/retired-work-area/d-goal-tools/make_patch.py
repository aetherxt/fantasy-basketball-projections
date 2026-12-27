#!/usr/bin/env python3
"""Generate a plain a/ b/ unified diff between the frozen baseline and one track.

Usage: make_patch.py <baseline_dir> <track_dir> <out.diff>

Compares only the `fantasy_projections/` source subtree (excluding __pycache__
and bytecode); new files are emitted relative to /dev/null and deleted files
as deletions. Output applies with `git apply -p1` from the project root.
"""
import difflib
import os
import sys
from pathlib import Path

SKIP_DIRS = {"__pycache__", ".venv", "subagent_work"}
SKIP_SUFFIXES = {".pyc", ".pyo"}


def walk(root: Path):
    out = {}
    if not root.exists():
        return out
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            if Path(name).suffix in SKIP_SUFFIXES:
                continue
            p = Path(dirpath) / name
            rel = p.relative_to(root).as_posix()
            out[rel] = p
    return out


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    base = Path(sys.argv[1]) / "fantasy_projections"
    track = Path(sys.argv[2]) / "fantasy_projections"
    out = Path(sys.argv[3])
    bmap, tmap = walk(base), walk(track)
    parts = []
    changed = []
    for rel in sorted(set(bmap) | set(tmap)):
        bp, tp = bmap.get(rel), tmap.get(rel)
        if bp is not None and tp is not None:
            b = bp.read_bytes()
            t = tp.read_bytes()
            if b == t:
                continue
            old = b.decode("utf-8", "surrogateescape").splitlines(keepends=True)
            new = t.decode("utf-8", "surrogateescape").splitlines(keepends=True)
            parts.extend(difflib.unified_diff(old, new, f"a/fantasy_projections/{rel}", f"b/fantasy_projections/{rel}"))
            changed.append(("M", rel))
        elif tp is not None:
            new = tp.read_bytes().decode("utf-8", "surrogateescape").splitlines(keepends=True)
            parts.extend(difflib.unified_diff([], new, "/dev/null", f"b/fantasy_projections/{rel}"))
            changed.append(("A", rel))
        else:
            old = bp.read_bytes().decode("utf-8", "surrogateescape").splitlines(keepends=True)
            parts.extend(difflib.unified_diff(old, [], f"a/fantasy_projections/{rel}", "/dev/null"))
            changed.append(("D", rel))
    # difflib lines may lack trailing newline on final line; normalise hunk endings
    text = "".join(line if line.endswith("\n") else line + "\n" for line in parts)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(text)} bytes); {len(changed)} changed files")
    for kind, rel in changed:
        print(f"  {kind} fantasy_projections/{rel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
