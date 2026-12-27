#!/usr/bin/env python3
"""C20 correction probe / contract-fixture self-check.

Usage (from a track/integrated repo root):
    python fantasy_projections/.../fixtures/c20/c20_repro_probe.py

Runs the exact audit reproduction for all opportunity heads and evaluates the
synthetic contract fixture cases.  Synthetic fixture data is structural-only
and never real evidence, model approval or activation authority.
"""
import copy
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve()
FIXTURE_PATH = ROOT.parent / "c20-opportunity-denominator-fixture.json"


def _load_od():
    # Allow running from an isolated track root (cwd on sys.path).
    sys.path.insert(0, os.getcwd())
    from fantasy_projections import opportunity_denominator as od
    return od


def _materialize(case):
    case = copy.deepcopy(case)
    spec = case.get("materialize")
    if not spec:
        return case
    node = case
    for key in spec["path"]:
        node = node[key]
    node_parent = case
    for key in spec["path"][:-1]:
        node_parent = node_parent[key]
    node_parent[spec["path"][-1]] = float(spec["floatToken"])
    return case


def main():
    od = _load_od()
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    print("audit regression (bare realized event field as denominator):")
    for stat in ("ast", "oreb", "dreb", "stl", "blk"):
        row = {stat: 4, "opportunityVerified": True,
               "opportunityAvailableAt": "2026-10-01T12:00:00Z"}
        value, reason = od.extract_opportunity_exposure(
            row, stat, cutoff="2026-10-02")
        print(f"  {stat}: value={value!r} reason={reason}")
        assert value is None
        assert reason == "opportunity_denominator_source_record_missing"
    failures = []
    for case in fixture["cases"]:
        case = _materialize(case)
        expected = case["expected"]
        result = od.inspect_opportunity_evidence(
            case["outcome"], case["stat"],
            cutoff=case.get("cutoff", fixture.get("cutoff")),
            allow_fixture=case.get("allowFixture", True),
            require_independent_source=case.get(
                "requireIndependentSource", False))
        ok = (result.get("eligible") == (expected.get("value") is not None)
              and result.get("reason") == expected.get("reason"))
        if expected.get("value") is not None:
            ok = ok and result.get("exposure") == expected["value"]
        if expected.get("informativeZero"):
            ok = ok and bool(result.get("informativeZero"))
        print(f"{'PASS' if ok else 'FAIL'} {case['name']}: "
              f"eligible={result.get('eligible')} reason={result.get('reason')} "
              f"exposure={result.get('exposure')}")
        if not ok:
            failures.append(case["name"])
    if failures:
        raise SystemExit(f"fixture case failures: {failures}")
    print(f"all {len(fixture['cases'])} synthetic contract fixture cases passed")
    print("syntheticOnly=true notRealEvidence=true activationAllowed=false")


if __name__ == "__main__":
    main()
