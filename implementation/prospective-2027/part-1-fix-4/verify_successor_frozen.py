"""Data-free frozen-v2 rehearsal for the Fix 4 successor protocol.

Reads the frozen v2 protocol artifact, validates it and the archived v1
artifact, rebuilds the deterministic synthetic successor fixture in a temporary
directory under the frozen v2 protocol, grades it with the real grader
(``model.pretip_grade.run_grade``) and prints a summary of the release
accounting, fit/timing denials, missed-slot accountancy and baseline component
fallbacks.

This is a synthetic rehearsal only: it reads no database, no live capture
store and no ``data/`` directory, and it is never prospective release evidence.

Run from the project root::

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
      model/.venv/bin/python \
      implementation/prospective-2027/part-1-fix-4/verify_successor_frozen.py \
      [--out implementation/prospective-2027/part-1-fix-4/frozen-rehearsal-summary.json]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
import sys  # noqa: E402

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import pretip_grade as g  # noqa: E402
from model import prospective_protocol as pp  # noqa: E402

PROTOCOL_DIR = ROOT / "implementation" / "prospective-2027" / "protocol"
SUCCESSOR_FIXTURE = ROOT / "model" / "fixtures" / "prospective-2027" / "successor"
ARCHIVED_V1 = PROTOCOL_DIR / "protocol.v1-frozen-20261230T220657Z.json"


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_builder():
    spec = importlib.util.spec_from_file_location(
        "successor_fixture_builder", SUCCESSOR_FIXTURE / "build_fixture.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _denied_records(scorecard):
    global_reasons = set(
        (scorecard.get("releaseEligibility") or {}).get("globalReasons") or [])
    out = {}
    for _slot, entries in (
            scorecard["releaseEligibility"]["denied"] or {}).items():
        for entry in entries:
            player_game, arm, reasons = entry.split(":", 2)
            out[f"{player_game.split('|')[-1]}:{arm}"] = [
                reason for reason in reasons.split(",")
                if reason and reason not in global_reasons]
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", default=str(PROTOCOL_DIR / "protocol.json"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    protocol_path = Path(args.protocol).resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol_sha = _sha(protocol_path)
    protocol_errors = pp.validate_protocol(protocol)
    if protocol_errors:
        raise SystemExit("invalid protocol: " + "; ".join(protocol_errors))
    if protocol["protocol"]["status"] != "frozen":
        raise SystemExit("protocol.json is not frozen; finish the v2 freeze first")
    if protocol["protocol"]["version"] != 2:
        raise SystemExit("protocol.json is not the successor v2 protocol")

    archived = json.loads(ARCHIVED_V1.read_text(encoding="utf-8"))
    archived_errors = pp.validate_protocol(archived)
    if archived_errors:
        raise SystemExit("archived v1 invalid: " + "; ".join(archived_errors))

    builder = _load_builder()
    with tempfile.TemporaryDirectory(prefix="fix4-frozen-rehearsal-") as tmp:
        package = Path(tmp) / "package"
        builder.build_package(
            package, protocol=protocol, protocol_sha256=protocol_sha,
            protocol_path=str(protocol_path), write_expected=False,
            write_readme=False, write_checksums=False)
        capture = g.load_capture_inputs(
            package / "store", universe_path=package / "universe.jsonl",
            capture_manifest_path=package / "capture-manifest.json")
        labels = g.load_final_package(package / "final-labels")
        cohorts = json.loads((package / "cohorts.json").read_text(
            encoding="utf-8"))
        scorecard = g.run_grade(
            protocol=protocol, capture_inputs=capture, label_package=labels,
            cohorts=cohorts, protocol_sha256=protocol_sha)

    denied = _denied_records(scorecard)
    checks = {name: item["status"]
              for name, item in scorecard["gates"]["checks"].items()}
    accountancy = scorecard["coverage"]["accountancy"]
    baseline = scorecard["baselineComponentFallbacks"]
    summary = {
        "rehearsal": "successor-v2-frozen-data-free-synthetic",
        "syntheticOnly": True,
        "notRealEvidence": True,
        "note": "synthetic fixture graded under the frozen v2 protocol; no "
                "database, live capture store or data/ directory was read",
        "runAtUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol": {
            "path": str(protocol_path.relative_to(ROOT)),
            "sha256": protocol_sha,
            "version": protocol["protocol"]["version"],
            "status": protocol["protocol"]["status"],
            "frozenAtUtc": protocol["protocol"]["frozenAtUtc"],
            "rulesSha256": protocol["rulesSha256"],
            "firstEligibleSlotUtc": protocol["firstEligibleSlotUtc"],
            "fitCutoffPolicy": {
                "mode": protocol["fitCutoffPolicy"]["mode"],
                "floorUtc": protocol["fitCutoffPolicy"]["floorUtc"],
                "perArmFloorUtc": protocol["fitCutoffPolicy"][
                    "perArmFloorUtc"],
            },
            "storeVersion": protocol["store"]["storeVersion"],
            "captureRoot": protocol["store"]["captureRoot"],
        },
        "archivedV1": {
            "path": str(ARCHIVED_V1.relative_to(ROOT)),
            "sha256": _sha(ARCHIVED_V1),
            "valid": True,
            "frozenAtUtc": archived["protocol"]["frozenAtUtc"],
        },
        "grade": {
            "gradeKey": None,
            "gradeKeyNote": "run_grade is pure computation and does not assign "
                            "a gradeKey; write_grade adds gradeKey/contentSha "
                            "for a stored grade directory",
            "contentSha256": scorecard.get("contentSha256"),
            "contentShaNote": "synthetic package lives in a temporary "
                              "directory, so inputs.labels.directory and the "
                              "content hash are rehearsal-local; gradeKey is "
                              "path-independent",
            "evidenceKind": scorecard["study"]["evidenceKind"],
            "protocolStatus": scorecard["study"]["protocolStatus"],
            "releaseConclusion": scorecard["study"]["releaseConclusion"],
            "releaseEligible": scorecard["study"]["releaseEligible"],
            "activationAllowed": scorecard["gates"]["activationAllowed"],
            "protocolCheckConsistent": scorecard["inputs"]["protocolCheck"][
                "consistent"],
            "packageReleaseEligible": scorecard["releaseEligibility"][
                "packageEligible"],
            "slots": {
                slot: {"eligible": block["eligible"],
                       "reasons": block["reasons"]}
                for slot, block in scorecard["releaseEligibility"]["slots"]
                .items()},
            "fullEligible": scorecard["cohort"]["fullEligible"][
                "distinctOutcomes"],
            "primaryEligible": scorecard["cohort"]["primaryEligible"][
                "distinctOutcomes"],
            "outcomeStates": scorecard["cohort"]["fullEligible"][
                "outcomeStates"],
            "matchedPairs": scorecard["matched"]["pairs"],
            "explicitPairs": scorecard["matched"]["explicitPairs"],
            "releaseEligiblePairs": scorecard["matched"][
                "releaseEligiblePairs"],
            "releaseExplicitPairs": scorecard["matched"][
                "releaseExplicitPairs"],
            "releaseDenials": {key: reasons for key, reasons in denied.items()
                               if reasons},
            "coverageReleaseEligibleCategories": {
                arm: payload["releaseEligibleCategories"]
                for arm, payload in scorecard["coverage"]["fullEligible"][
                    "perArm"].items()},
            "checks": checks,
            "failedChecks": scorecard["gates"]["failedChecks"],
            "pendingChecks": scorecard["gates"]["pendingChecks"],
        },
        "accountancy": {
            "basis": accountancy["basis"],
            "studyWindow": accountancy["studyWindow"],
            "capturedSlots": accountancy["missedSlots"]["counts"][
                "capturedSlots"],
            "capturedEligibleCases": accountancy["missedSlots"]["counts"][
                "capturedEligibleCases"],
            "missedSlots": accountancy["missedSlots"]["counts"][
                "totalMissedSlots"],
            "missedSlotOrigins": [row["originSlot"] for row in
                                  accountancy["missedSlots"]["all"]],
            "labelDerivedMissedSlots": accountancy["missedSlots"]["counts"][
                "labelDerivedMissedSlots"],
            "labelDerivedMissedCasesLowerBound": accountancy["missedSlots"][
                "counts"]["labelDerivedMissedCasesLowerBound"],
            "capturedSlotsWithoutUniverseEvidence": accountancy[
                "missedSlots"]["counts"]["capturedSlotsWithoutUniverseEvidence"],
            "missedCasesKnownLowerBound": accountancy["missedSlots"][
                "counts"]["missedCasesKnownLowerBound"],
            "predecessorGap": accountancy["predecessorGap"]["counts"],
            "coverageDenominators": accountancy["reconciliation"][
                "coverageDenominators"],
            "missedSlotsEnterCoverageDenominators": accountancy[
                "reconciliation"]["missedSlotsEnterCoverageDenominators"],
            "missedSlotsEnterGates": accountancy["reconciliation"][
                "missedSlotsEnterGates"],
        },
        "baselineComponentFallbacks": {
            "fallbackCount": baseline["reporting"]["fallbackCount"],
            "fallbackReasons": baseline["reporting"]["fallbackReasons"],
            "abstainedCount": baseline["reporting"]["abstainedCount"],
            "abstentionReasons": baseline["reporting"]["abstentionReasons"],
            "recordsWithComponentEvidence": baseline["reporting"][
                "recordsWithComponentEvidence"],
            "components": {
                name: {"applied": info["applied"],
                       "unavailable": info["unavailable"],
                       "notApplicable": info["notApplicable"],
                       "statuses": info["statuses"]}
                for name, info in baseline["reporting"]["components"].items()},
            "liveCountsStatus": baseline["liveCounts"]["status"],
            "historicalFirstPairFallbackCount": baseline[
                "historicalEvidence"]["knownFirstPairEvidence"][
                "baselineFallbackCount"],
            "historicalFirstPairAbstainedCount": baseline[
                "historicalEvidence"]["knownFirstPairEvidence"][
                "baselineAbstainedCount"],
        },
        "leakage": {
            "checked": scorecard["leakage"]["checked"],
            "findings": len(scorecard["leakage"]["findings"]),
            "gate": checks.get("leakageClean"),
        },
        "rehearsalAssertions": {
            "releasePairs": scorecard["matched"]["releaseEligiblePairs"] == 5,
            "explicitPairs": scorecard["matched"]["explicitPairs"] == 8,
            "denialFitOrigin": denied.get("960007:released_baseline") == [
                "fit_cutoff_not_before_record_origin"],
            "denialCommitWindow": denied.get("960009:released_baseline") == [
                "publication_commit_outside_origin_window"],
            "denialFitFloor": denied.get("960013:released_baseline") == [
                "fit_cutoff_before_declared_floor"],
            "missedSlotSeparate": (
                accountancy["missedSlots"]["counts"]["totalMissedSlots"] == 1
                and accountancy["missedSlots"]["counts"][
                    "capturedEligibleCases"] == 12
                and accountancy["reconciliation"][
                    "coverageDenominators"]["fullEligibleCases"] == 12),
            "baselineFallbacks": baseline["reporting"]["fallbackCount"] == 4,
            "checksPass": all(checks[name] == "pass" for name in (
                "releaseProvenanceConsistent", "leakageClean",
                "coverageAccountancy", "usableCoverageOverall",
                "validComparatorAndProvenance")),
            "pendingHeadlineMinimum": (
                scorecard["study"]["releaseConclusion"]
                == "pending_headline_minimum"),
        },
    }
    if not all(summary["rehearsalAssertions"].values()):
        print(json.dumps(summary, indent=2, sort_keys=True))
        raise SystemExit("rehearsal assertions failed")
    payload = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
