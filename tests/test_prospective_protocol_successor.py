"""Regression tests for the Part I Fix 4 successor H24 protocol (v2).

Covers: v2 protocol build/validate/freeze lifecycle (declared first eligible
slot, rolling fit-cutoff policy with per-arm floors, coverage/missed-slot
accountancy, baseline component fallbacks, v2 store declaration); v1 archive
integrity and v1 behaviour compatibility; the deterministic synthetic successor
fixture (two captured slots, one label-derived missed slot, fit/timing denial
cases, baseline component fallbacks) under a draft and a frozen v2 protocol;
grader enforcement of the rolling fit rule, commit evidence and the leakage
hard gate; and the data-free freeze flow from the successor dry-run.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import pretip_grade as g  # noqa: E402
from model import prospective_contract as pc  # noqa: E402
from model import prospective_protocol as pp  # noqa: E402

SUCCESSOR_FIXTURE = ROOT / "model" / "fixtures" / "prospective-2027" / "successor"
GRADING_FIXTURE = ROOT / "model" / "fixtures" / "prospective-2027" / "grading"
PROTOCOL_DIR = ROOT / "implementation" / "prospective-2027" / "protocol"
ARCHIVED_V1 = PROTOCOL_DIR / "protocol.v1-frozen-20261230T220657Z.json"
ARCHIVED_V1_MANIFEST = PROTOCOL_DIR / "manifest.v1-frozen-20261230T220657Z.json"
V2_DRAFT = PROTOCOL_DIR / "protocol.v2-draft.json"
FIRST_V2_SLOT = "2027-01-01T18:00:00Z"
V1_SHA = "41e92e5db1c17bbb05c3927880f9fcfb03ddf5005304593e969b6802645110cf"
V1_MANIFEST_SHA = (
    "57c2f70c40430aec552afd91d40785893e80eb47ecce6208ad1239ad924382e6")
V1_RULES_SHA = (
    "11f4fd7f5f4f8c8374b45d609a762bd4bec89c078add5da8a4db2ad7772265c5")
V1_DRAFT_SHA = (
    "4628d7ef777138d37c25a19b66c35453f9a5854baed52ce0af8fb4e00617efb0")


def _load_builder():
    spec = importlib.util.spec_from_file_location(
        "successor_fixture_builder", SUCCESSOR_FIXTURE / "build_fixture.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BUILDER = _load_builder()


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _dry_run(draft):
    return {
        "rulesSha256": draft["rulesSha256"],
        "command": "grade --fixture",
        "scorecardSha256": "f" * 64,
        "testResult": "tests ok",
        "fixtureStoreSha256": "0" * 64,
        "captureStoreAtFreeze": {
            "present": False, "h24RecordCount": 0,
            "earliestH24IssueUtc": None},
    }


def _source_hashes():
    return {
        "model/pretip_grade.py": "a" * 64,
        "model/prospective_protocol.py": "b" * 64,
        "model/pretip_capture.py": "c" * 64,
    }


def _frozen_v2(root, *, now="2027-01-01T15:40:00Z", mutate=None,
               source_hashes=None, first_eligible_publication_utc=None,
               dry_run_override=None):
    draft = pp.build_protocol(version=2)
    if mutate is not None:
        mutate(draft)
        draft["rulesSha256"] = pp.rules_sha256(draft)
    dry = _dry_run(draft)
    if dry_run_override:
        dry.update(dry_run_override)
    frozen = pp.freeze_protocol(
        draft, dry_run=dry,
        source_hashes=source_hashes or _source_hashes(),
        contract_hashes={"model/prospective_contract.py": "d" * 64},
        fixture_hashes={
            "model/fixtures/prospective-2027/successor/expected.json":
                "e" * 64},
        first_eligible_publication_utc=first_eligible_publication_utc,
        now=now)
    path = Path(root) / "protocol.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pp.protocol_file_bytes(frozen))
    return path, frozen, _sha(path)


def _build_pkg(root, *, protocol, protocol_sha, protocol_path,
               name="package", record_mutator=None):
    package = Path(root) / name
    BUILDER.build_package(
        package, protocol=protocol, protocol_sha256=protocol_sha,
        protocol_path=str(protocol_path), write_expected=False,
        write_readme=False, write_checksums=False,
        record_mutator=record_mutator)
    return package


def _grade_pkg(package, *, protocol, protocol_sha):
    capture = g.load_capture_inputs(
        package / "store", universe_path=package / "universe.jsonl",
        capture_manifest_path=package / "capture-manifest.json")
    labels = g.load_final_package(package / "final-labels")
    cohorts = json.loads((package / "cohorts.json").read_text(
        encoding="utf-8"))
    return g.run_grade(
        protocol=protocol, capture_inputs=capture, label_package=labels,
        cohorts=cohorts, protocol_sha256=protocol_sha)


def _denied_records(scorecard):
    """Map (playerId, arm) -> list of non-global denial reasons."""
    global_reasons = set(
        (scorecard["releaseEligibility"] or {}).get("globalReasons") or [])
    out = {}
    for slot, entries in (
            scorecard["releaseEligibility"]["denied"] or {}).items():
        for entry in entries:
            player_game, arm, reasons = entry.split(":", 2)
            player = player_game.split("|")[-1]
            out[(player, arm)] = [
                reason for reason in reasons.split(",")
                if reason and reason not in global_reasons]
    return out


def _mutate_pkg_json(package, relative, mutate):
    path = Path(package) / relative
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutate(payload)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


# ===========================================================================
# Protocol build / validate / freeze lifecycle
# ===========================================================================


class SuccessorProtocolTests(unittest.TestCase):
    def test_build_v2_declarations_and_v1_unchanged(self):
        v1 = pp.build_protocol()
        self.assertEqual(v1["rulesSha256"], V1_RULES_SHA)
        self.assertEqual(v1["protocol"]["version"], 1)
        self.assertEqual(v1["firstEligibleSlotUtc"], "2026-12-30T20:00:00Z")
        self.assertEqual(pp.validate_protocol(v1), [])
        self.assertNotIn("fitCutoffPolicy", v1)
        self.assertNotIn("coverageAccountancy", v1)
        self.assertNotIn("baselineComponentFallbacks", v1)

        v2 = pp.build_protocol(version=2)
        self.assertEqual(pp.validate_protocol(v2), [])
        self.assertEqual(v2["protocol"]["version"], 2)
        self.assertEqual(v2["protocol"]["id"], pp.PROTOCOL_ID)
        self.assertEqual(v2["firstEligibleSlotUtc"], FIRST_V2_SLOT)
        self.assertEqual(v2["eligibility"]["firstEligibleSlotUtc"],
                         FIRST_V2_SLOT)
        self.assertNotEqual(v2["rulesSha256"], v1["rulesSha256"])
        policy = v2["fitCutoffPolicy"]
        self.assertEqual(policy["mode"], "rolling")
        self.assertEqual(policy["floorUtc"], "2026-12-09T12:00:00Z")
        self.assertEqual(policy["perArmFloorUtc"], {
            "released_baseline": "2026-12-15T00:00:00Z",
            "recent_workload": "2026-12-09T12:00:00Z",
        })
        accountancy = v2["coverageAccountancy"]
        self.assertEqual(accountancy["basis"], "capture_conditional")
        self.assertEqual(
            accountancy["studyWindow"]["firstEligibleSlotUtc"], FIRST_V2_SLOT)
        gap = accountancy["predecessorGap"]
        self.assertEqual(len(gap["slots"]), 10)
        captured = [row for row in gap["slots"] if row["captured"]]
        self.assertEqual([row["originSlot"] for row in captured],
                         ["H24@2026-12-30T23:00:00Z"])
        self.assertEqual(gap["summary"]["v1EligibleCasesThrough2026-12-31T02:00:00Z"],
                         354)
        self.assertEqual(gap["summary"]["v1UncapturedCasesThrough2026-12-31T02:00:00Z"],
                         306)
        for row in gap["slots"]:
            if not row["captured"]:
                self.assertIn(row["originSlot"], [
                    "H24@2026-12-30T20:00:00Z", "H24@2026-12-30T21:00:00Z",
                    "H24@2026-12-31T01:00:00Z", "H24@2026-12-31T02:00:00Z",
                    "H24@2026-12-31T22:00:00Z", "H24@2027-01-01T00:30:00Z",
                    "H24@2027-01-01T01:00:00Z", "H24@2027-01-01T01:30:00Z",
                    "H24@2027-01-01T02:30:00Z"])
        self.assertEqual(accountancy["declaredMissedSlots"], [])
        bcf = v2["baselineComponentFallbacks"]
        self.assertEqual(bcf["arm"], "released_baseline")
        first_pair = bcf["knownFirstPairEvidence"]
        self.assertEqual(first_pair["caseCount"], 48)
        self.assertEqual(first_pair["baselineFallbackCount"], 47)
        self.assertEqual(first_pair["fallbackReasons"],
                         {"DISCIPLINE_PARTIALLY_VERIFIED": 47})
        self.assertEqual(first_pair["baselineAbstainedCount"], 1)
        self.assertEqual(first_pair["componentApplied"],
                         {"closing": 42, "role": 47, "matchup": 48})
        self.assertEqual(first_pair["componentUnavailable"],
                         {"closing": 6, "role": 1, "matchup": 0})
        self.assertEqual(bcf["scratchEvidence"]["baselineFallbackCount"], 43)
        self.assertEqual(bcf["scratchEvidence"]["fallbackReasons"], {
            "DISCIPLINE_PARTIALLY_VERIFIED": 42,
            "GAME_TOTALS_FALLBACK": 1})
        self.assertEqual(bcf["successorLiveCounts"]["status"],
                         "pending_data_restore")
        self.assertEqual(v2["store"]["storeVersion"],
                         "prospective-2027-h24-v2")
        self.assertEqual(v2["store"]["captureRoot"],
                         "data/eval/prospective-2027/capture-v2")

    def test_v2_validator_rejects_unsafe_mutations(self):
        cases = []

        def add(name, mutate, expected):
            cases.append((name, mutate, expected))

        add("first-slot", lambda p: p.update(
            firstEligibleSlotUtc="2027-01-02T00:00:00Z"),
            "firstEligibleSlotUtc")
        add("eligibility-first-slot", lambda p: p["eligibility"].update(
            firstEligibleSlotUtc="2027-01-02T00:00:00Z"),
            "eligibility.firstEligibleSlotUtc")
        add("fit-mode", lambda p: p["fitCutoffPolicy"].update(mode="fixed"),
            "mode must be 'rolling'")
        add("fit-floor", lambda p: p["fitCutoffPolicy"].update(
            floorUtc="2026-12-30T00:00:00Z"), "floorUtc")
        add("fit-per-arm", lambda p: p["fitCutoffPolicy"].update(
            perArmFloorUtc={"released_baseline": "2026-12-15T00:00:00Z"}),
            "perArmFloorUtc")
        add("study-window", lambda p: p["coverageAccountancy"][
            "studyWindow"].update(firstEligibleSlotUtc="2027-01-01T00:00:00Z"),
            "studyWindow.firstEligibleSlotUtc")
        add("gap-captured", lambda p: p["coverageAccountancy"][
            "predecessorGap"]["slots"][0].update(captured=True), "captured")
        add("gap-missing", lambda p: p["coverageAccountancy"][
            "predecessorGap"]["slots"].pop(), "missing declared slot")
        add("declared-before-start", lambda p: p["coverageAccountancy"][
            "declaredMissedSlots"].append({
                "originSlot": "H24@2026-12-31T22:00:00Z",
                "scheduledOriginUtc": "2026-12-31T22:00:00Z",
                "eligibleCases": 44, "reason": "declared_gap"}), "precedes")
        add("declared-negative-cases", lambda p: p["coverageAccountancy"][
            "declaredMissedSlots"].append({
                "originSlot": "H24@2027-01-02T06:00:00Z",
                "scheduledOriginUtc": "2027-01-02T06:00:00Z",
                "eligibleCases": -1, "reason": "declared_gap"}),
            "non-negative")
        add("first-pair-fallback-count", lambda p: p[
            "baselineComponentFallbacks"]["knownFirstPairEvidence"].update(
                baselineFallbackCount=46), "knownFirstPairEvidence")
        add("scratch-closing-count", lambda p: p[
            "baselineComponentFallbacks"]["scratchEvidence"].update(
                componentApplied={"closing": 34, "role": None,
                                  "matchup": None}), "scratchEvidence")
        add("store-version", lambda p: p["store"].update(
            storeVersion="prospective-2027-h24-v1"), "storeVersion")
        add("capture-root", lambda p: p["store"].update(
            captureRoot="data/eval/prospective-2027/capture"), "captureRoot")
        add("version-3", lambda p: p["protocol"].update(version=3),
            "protocol.version")
        add("missing-accountancy", lambda p: p.pop("coverageAccountancy"),
            "coverageAccountancy")
        add("missing-baseline-fallback", lambda p: p.pop(
            "baselineComponentFallbacks"), "baselineComponentFallbacks")
        add("missing-fit-policy", lambda p: p.pop("fitCutoffPolicy"),
            "fitCutoffPolicy")
        for name, mutate, expected in cases:
            with self.subTest(case=name):
                protocol = json.loads(json.dumps(pp.build_protocol(version=2)))
                mutate(protocol)
                protocol["rulesSha256"] = pp.rules_sha256(protocol)
                errors = pp.validate_protocol(protocol)
                self.assertTrue(
                    any(expected in error for error in errors),
                    f"{name}: expected {expected!r} in {errors}")
        # A declared missed slot inside the study window is valid.
        protocol = json.loads(json.dumps(pp.build_protocol(version=2)))
        protocol["coverageAccountancy"]["declaredMissedSlots"].append({
            "originSlot": "H24@2027-01-02T06:00:00Z",
            "scheduledOriginUtc": "2027-01-02T06:00:00Z",
            "targetDate": "2027-01-03", "gameIds": ["0022600499"],
            "eligibleCases": 7, "reason": "declared_gap_after_freeze"})
        protocol["rulesSha256"] = pp.rules_sha256(protocol)
        self.assertEqual(pp.validate_protocol(protocol), [])
        # v1 first slot stays pinned.
        v1 = json.loads(json.dumps(pp.build_protocol()))
        v1["firstEligibleSlotUtc"] = FIRST_V2_SLOT
        self.assertTrue(any("firstEligibleSlotUtc" in error
                            for error in pp.validate_protocol(v1)))

    def test_freeze_requires_before_first_slot_and_publishes_evidence(self):
        draft = pp.build_protocol(version=2)
        good = _dry_run(draft)
        hashes = _source_hashes()
        frozen = pp.freeze_protocol(
            draft, dry_run=good, source_hashes=hashes,
            contract_hashes={"model/prospective_contract.py": "d" * 64},
            fixture_hashes={"f": "e" * 64}, now="2027-01-01T15:40:00Z")
        self.assertEqual(pp.validate_protocol(frozen), [])
        self.assertEqual(frozen["protocol"]["status"], "frozen")
        self.assertEqual(frozen["protocol"]["frozenAtUtc"],
                         "2027-01-01T15:40:00Z")
        self.assertEqual(frozen["freeze"]["firstEligibleSlotUtc"],
                         FIRST_V2_SLOT)
        self.assertIsNone(frozen["freeze"]["firstEligiblePublicationUtc"])
        self.assertEqual(frozen["artifacts"]["protocol"]["version"], 2)
        # Freeze at/after the declared first eligible slot is rejected.
        for late in ("2027-01-01T18:00:00Z", "2027-01-01T18:30:00Z"):
            with self.assertRaises(ValueError) as ctx:
                pp.freeze_protocol(
                    draft, dry_run=good, source_hashes=hashes,
                    contract_hashes={"c": "d" * 64},
                    fixture_hashes={"f": "e" * 64}, now=late)
            self.assertIn("before the declared first eligible slot",
                          str(ctx.exception))
        # A publication before the freeze time is rejected.
        with self.assertRaises(ValueError) as ctx:
            pp.freeze_protocol(
                draft, dry_run=good, source_hashes=hashes,
                contract_hashes={"c": "d" * 64},
                fixture_hashes={"f": "e" * 64},
                first_eligible_publication_utc="2027-01-01T15:30:00Z",
                now="2027-01-01T15:40:00Z")
        self.assertIn("predates the freeze time", str(ctx.exception))
        # A publication after the freeze (for the first eligible slot) is valid.
        early_pub = pp.freeze_protocol(
            draft, dry_run=good, source_hashes=hashes,
            contract_hashes={"c": "d" * 64},
            fixture_hashes={"f": "e" * 64},
            first_eligible_publication_utc="2027-01-01T17:45:00Z",
            now="2027-01-01T15:40:00Z")
        self.assertEqual(pp.validate_protocol(early_pub), [])
        self.assertEqual(early_pub["freeze"]["firstEligiblePublicationUtc"],
                         "2027-01-01T17:45:00Z")
        # Missing capture/protocol source hashes are rejected at freeze.
        with self.assertRaises(ValueError):
            pp.freeze_protocol(
                draft, dry_run=good,
                source_hashes={
                    "model/pretip_grade.py": "a" * 64,
                    "model/prospective_protocol.py": "b" * 64},
                contract_hashes={"c": "d" * 64},
                fixture_hashes={"f": "e" * 64},
                now="2027-01-01T15:40:00Z")
        # Frozen validator rejects a post-slot freeze time and a mismatched
        # artifacts header even if the envelope was hand-edited.
        tampered = json.loads(json.dumps(frozen))
        tampered["protocol"]["frozenAtUtc"] = "2027-01-01T18:05:00Z"
        tampered["freeze"]["frozenAtUtc"] = "2027-01-01T18:05:00Z"
        self.assertTrue(any("before its declared first eligible slot" in error
                            for error in pp.validate_protocol(tampered)))
        tampered = json.loads(json.dumps(frozen))
        tampered["artifacts"]["protocol"]["version"] = 1
        self.assertTrue(any("artifacts.protocol" in error
                            for error in pp.validate_protocol(tampered)))

    def test_write_protocol_v2_artifacts_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, frozen, sha = _frozen_v2(root)
            written = pp.write_protocol(frozen, root)
            protocol_path = root / "protocol.json"
            manifest_path = root / "manifest.json"
            self.assertEqual(_sha(protocol_path), sha)
            self.assertEqual(written["protocolSha256"], sha)
            self.assertEqual(
                (root / "protocol.sha256").read_text().split()[0], sha)
            manifest_sha = _sha(manifest_path)
            self.assertEqual(
                (root / "manifest.sha256").read_text().split()[0], manifest_sha)
            manifest = json.loads(manifest_path.read_text())
            self.assertEqual(manifest["protocol"]["version"], 2)
            self.assertEqual(manifest["protocol"]["status"], "frozen")
            self.assertEqual(manifest["protocolSha256"], sha)
            self.assertEqual(manifest["rulesSha256"], frozen["rulesSha256"])
            self.assertEqual(manifest["firstEligibleSlotUtc"], FIRST_V2_SLOT)
            self.assertEqual(manifest["storeVersion"],
                             "prospective-2027-h24-v2")
            self.assertEqual(manifest["captureRoot"],
                             "data/eval/prospective-2027/capture-v2")
            self.assertEqual(manifest["fitCutoffPolicy"]["mode"], "rolling")
            self.assertEqual(manifest["coverageAccountancy"]["basis"],
                             "capture_conditional")
            self.assertEqual(
                manifest["coverageAccountancy"]["predecessorGapSummary"][
                    "v1UncapturedCasesThrough2026-12-31T02:00:00Z"], 306)
            self.assertEqual(
                manifest["baselineComponentFallbacks"][
                    "knownFirstPairEvidence"]["baselineFallbackCount"], 47)
            loaded = pp.load_protocol(protocol_path)
            self.assertEqual(loaded["protocol"]["version"], 2)

    def test_v1_archive_is_byte_identical_and_sidecars_valid(self):
        self.assertTrue(ARCHIVED_V1.exists())
        self.assertEqual(_sha(ARCHIVED_V1), V1_SHA)
        archived = json.loads(ARCHIVED_V1.read_text(encoding="utf-8"))
        self.assertEqual(archived["protocol"]["version"], 1)
        self.assertEqual(archived["protocol"]["frozenAtUtc"],
                         "2026-12-30T22:06:57Z")
        self.assertEqual(archived["rulesSha256"], V1_RULES_SHA)
        self.assertEqual(pp.validate_protocol(archived), [])
        loaded = pp.load_protocol(ARCHIVED_V1)
        self.assertEqual(loaded["firstEligibleSlotUtc"], "2026-12-30T20:00:00Z")
        # The old v1 protocol.sha256 content/digest remains valid for the
        # archived v1 file under its own sidecar.
        v1_sidecar = PROTOCOL_DIR / "protocol.v1-frozen-20261230T220657Z.json.sha256"
        self.assertTrue(v1_sidecar.exists())
        parts = v1_sidecar.read_text().split()
        self.assertEqual(parts[0], V1_SHA)
        self.assertEqual((PROTOCOL_DIR / parts[1]).resolve(),
                         ARCHIVED_V1.resolve())
        self.assertEqual(_sha(ARCHIVED_V1_MANIFEST), V1_MANIFEST_SHA)
        manifest = json.loads(ARCHIVED_V1_MANIFEST.read_text())
        self.assertEqual(manifest["protocolSha256"], V1_SHA)
        self.assertEqual(manifest["protocol"]["version"], 1)
        manifest_sidecar = PROTOCOL_DIR / (
            "manifest.v1-frozen-20261230T220657Z.json.sha256")
        parts = manifest_sidecar.read_text().split()
        self.assertEqual(parts[0], V1_MANIFEST_SHA)
        self.assertEqual((PROTOCOL_DIR / parts[1]).resolve(),
                         ARCHIVED_V1_MANIFEST.resolve())
        # v1 draft bytes are retained unchanged.
        self.assertEqual(_sha(PROTOCOL_DIR / "protocol.draft.json"), V1_DRAFT_SHA)
        self.assertEqual(pp.validate_protocol(json.loads(
            (PROTOCOL_DIR / "protocol.draft.json").read_text())), [])
        # Current protocol.json / protocol.sha256 agree (v1 before the freeze,
        # v2 after it).
        current = json.loads(
            (PROTOCOL_DIR / "protocol.json").read_text(encoding="utf-8"))
        self.assertEqual(pp.validate_protocol(current), [])
        current_sha = _sha(PROTOCOL_DIR / "protocol.json")
        self.assertEqual(
            (PROTOCOL_DIR / "protocol.sha256").read_text().split()[0],
            current_sha)
        if current["protocol"]["version"] == 2:
            self.assertEqual(
                (PROTOCOL_DIR / "manifest.sha256").read_text().split()[0],
                _sha(PROTOCOL_DIR / "manifest.json"))
        # The checked-in v2 draft matches the current builder output.
        if V2_DRAFT.exists():
            self.assertEqual(
                V2_DRAFT.read_bytes(),
                pp.protocol_file_bytes(pp.build_protocol(version=2)))


# ===========================================================================
# Synthetic successor fixture — draft dry-run
# ===========================================================================


class SuccessorFixtureDryRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.draft_path = cls.root / "protocol-v2-draft.json"
        cls.draft_path.write_bytes(
            pp.protocol_file_bytes(pp.build_protocol(version=2)))
        cls.draft_sha = _sha(cls.draft_path)
        cls.expected = json.loads(
            (SUCCESSOR_FIXTURE / "expected.json").read_text(encoding="utf-8"))
        cls.result = g.grade_fixture(
            SUCCESSOR_FIXTURE, protocol_path=cls.draft_path,
            grading_root=cls.root / "dry-run",
            command={"argv": ["test", "grade", "--fixture"]})
        cls.scorecard = cls.result["scorecard"]
        cls.manifest = cls.result["manifest"]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_expected_denominators_and_draft_state(self):
        expected = self.expected
        self.assertEqual(
            expected["protocolRulesSha256"],
            pp.build_protocol(version=2)["rulesSha256"])
        cohort = self.scorecard["cohort"]
        self.assertEqual(cohort["fullEligible"]["distinctOutcomes"],
                         expected["fullEligibleDistinctOutcomes"])
        self.assertEqual(cohort["primaryEligible"]["distinctOutcomes"],
                         expected["primaryEligibleDistinctOutcomes"])
        self.assertEqual(cohort["fullEligible"]["outcomeStates"],
                         expected["outcomeStates"])
        self.assertEqual(cohort["fullEligible"]["isoWeeks"],
                         len(expected["isoWeeks"]))
        self.assertEqual(cohort["excluded"]["count"], 0)
        self.assertEqual(cohort["outsideCohort"]["count"], 0)
        for cohort_key in ("coverageFullEligible",
                           "coveragePrimaryEligible"):
            bucket = ("fullEligible" if cohort_key == "coverageFullEligible"
                      else "primaryEligible")
            for arm in ("released_baseline", "recent_workload"):
                self.assertEqual(
                    self.scorecard["coverage"][bucket]["perArm"][arm][
                        "categories"],
                    expected[cohort_key][arm])
                self.assertEqual(
                    self.scorecard["coverage"][bucket]["perArm"][arm][
                        "fallbackReasons"],
                    expected["fallbackReasons"][arm])
        matched = self.scorecard["matched"]
        self.assertEqual(matched["pairs"], expected["matchedPairs"])
        self.assertEqual(matched["explicitPairs"], expected["explicitPairs"])
        self.assertEqual(matched["releaseEligiblePairs"],
                         expected["draftReleaseEligiblePairs"])
        study = self.scorecard["study"]
        self.assertEqual(study["protocolVersion"], 2)
        self.assertEqual(study["protocolStatus"], "draft")
        self.assertEqual(study["firstEligibleSlotUtc"], FIRST_V2_SLOT)
        self.assertEqual(study["coverageBasis"], "capture_conditional")
        self.assertEqual(study["evidenceKind"], "dry_run_draft_protocol")
        self.assertEqual(study["releaseConclusion"],
                         "pending_no_release_eligible_pairs")
        self.assertFalse(study["releaseEligible"])
        self.assertEqual(self.scorecard["episodes"]["status"], "no_episodes")
        self.assertTrue(self.scorecard["leakage"]["checked"])
        self.assertEqual(self.scorecard["leakage"]["findings"], [])
        self.assertTrue(
            self.scorecard["inputs"]["protocolCheck"]["consistent"])
        self.assertEqual(self.scorecard["inputs"]["store"]["recordCount"],
                         expected["recordCount"])

    def test_draft_release_denials_include_fit_and_timing_reasons(self):
        denied = self.scorecard["releaseEligibility"]["denied"]
        self.assertEqual(sum(len(rows) for rows in denied.values()), 24)
        reasons = _denied_records(self.scorecard)
        expected_denials = {
            ("960007", "released_baseline"):
                "fit_cutoff_not_before_record_origin",
            ("960009", "released_baseline"):
                "publication_commit_outside_origin_window",
            ("960013", "released_baseline"):
                "fit_cutoff_before_declared_floor",
        }
        for key, reason in expected_denials.items():
            self.assertIn(reason, reasons[key], f"{key}: {reasons.get(key)}")
        # The three denial cases are the only non-global denial reasons; every
        # other record is denied only by the draft/global protocol state.
        for key, value in reasons.items():
            value = [reason for reason in value
                     if reason != "protocol_freeze_time_missing"]
            if key not in expected_denials:
                self.assertEqual(value, [], f"{key}: {value}")
        self.assertIn("protocol_not_frozen",
                      self.scorecard["releaseEligibility"]["globalReasons"])
        slot_blocks = self.scorecard["releaseEligibility"]["slots"]
        for slot in ("H24@2027-01-01T18:00:00Z",
                     "H24@2027-01-02T00:00:00Z"):
            self.assertTrue(slot_blocks[slot]["eligible"],
                            slot_blocks[slot]["reasons"])
        self.assertEqual(
            self.scorecard["gates"]["checks"]["releaseProvenanceConsistent"][
                "status"], "fail")
        self.assertEqual(
            self.scorecard["gates"]["checks"]["leakageClean"]["status"],
            "pass")

    def test_missed_slots_reported_separately_from_capture_coverage(self):
        accountancy = self.scorecard["coverage"]["accountancy"]
        missed = accountancy["missedSlots"]
        counts = missed["counts"]
        self.assertEqual(accountancy["basis"], "capture_conditional")
        self.assertEqual(accountancy["studyWindow"]["firstEligibleSlotUtc"],
                         FIRST_V2_SLOT)
        self.assertEqual(len(accountancy["capturedSlots"]), 2)
        self.assertEqual(
            [row["scheduledOriginUtc"] for row in accountancy["capturedSlots"]],
            ["2027-01-01T18:00:00Z", "2027-01-02T00:00:00Z"])
        self.assertEqual(counts["capturedSlots"], 2)
        self.assertEqual(counts["capturedEligibleCases"], 12)
        self.assertEqual(counts["totalMissedSlots"], 1)
        self.assertEqual(counts["labelDerivedMissedSlots"], 1)
        self.assertEqual(counts["labelDerivedMissedCasesLowerBound"], 2)
        self.assertEqual(counts["declaredMissedSlots"], 0)
        self.assertEqual(counts["missedCasesKnownLowerBound"], 2)
        self.assertEqual(counts["capturedSlotsWithoutUniverseEvidence"], 0)
        rows = missed["all"]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["originSlot"], "H24@2027-01-01T22:00:00Z")
        self.assertEqual(row["scheduledOriginUtc"], "2027-01-01T22:00:00Z")
        self.assertEqual(row["gameIds"], ["0022600494"])
        self.assertEqual(row["sources"], ["final_label_evidence"])
        self.assertEqual(row["reasons"], ["no_capture_or_universe_evidence"])
        self.assertEqual(row["labelDerivedCases"], 2)
        self.assertEqual(row["labelDerivedCaseKeys"], [
            "2027|0022600494|960101", "2027|0022600494|960102"])
        self.assertEqual(row["eligibleCasesKnownLowerBound"], 2)
        self.assertTrue(row["inStudyWindow"])
        self.assertFalse(row["captureConditionalDenominatorEligible"])
        self.assertFalse(row["retroactivePublicationAllowed"])
        # Capture-conditional denominators count captured cases only.
        reconciliation = accountancy["reconciliation"]
        self.assertTrue(
            reconciliation["captureConditionalDenominatorsOnly"])
        self.assertFalse(
            reconciliation["missedSlotsEnterCoverageDenominators"])
        self.assertFalse(reconciliation["missedSlotsEnterMatchedPairs"])
        self.assertFalse(reconciliation["missedSlotsEnterGates"])
        self.assertFalse(reconciliation["retroactivePublicationAllowed"])
        self.assertEqual(
            reconciliation["coverageDenominators"]["fullEligibleCases"], 12)
        self.assertEqual(
            reconciliation["coverageDenominators"]["primaryEligibleCases"], 12)
        self.assertEqual(
            reconciliation["coverageDenominators"]["capturedUniverseCases"],
            12)
        self.assertEqual(
            reconciliation["expectedEligibleCasesKnownLowerBound"], 14)
        # The predecessor gap is declared historical evidence only: all 10 v1
        # slots are listed, 23:00Z is the captured v1 pair, and 9 slots are
        # uncaptured (306/354 cases through 2026-12-31T02:00:00Z plus the
        # known 44 at 22:00Z).
        gap = accountancy["predecessorGap"]
        self.assertFalse(gap["inV2StudyWindow"])
        self.assertEqual(gap["counts"]["slotsListed"], 10)
        self.assertEqual(gap["counts"]["capturedSlots"], 1)
        self.assertEqual(gap["counts"]["uncapturedSlots"], 9)
        self.assertEqual(gap["counts"]["capturedCases"], 48)
        self.assertEqual(gap["counts"]["uncapturedCasesKnown"], 350)
        self.assertEqual(gap["counts"]["declaredSummary"][
            "v1EligibleCasesThrough2026-12-31T02:00:00Z"], 354)
        self.assertEqual(gap["counts"]["declaredSummary"][
            "v1UncapturedCasesThrough2026-12-31T02:00:00Z"], 306)
        for row in gap["slots"]:
            self.assertTrue(row["beforeV2StudyStart"], row["originSlot"])
        # The v1 captured 23:00Z slot and the outside-window follow-up label
        # are not reported as v2 missed slots.
        missed_origins = {item["originSlot"] for item in missed["all"]}
        self.assertNotIn("H24@2026-12-30T23:00:00Z", missed_origins)
        self.assertNotIn("H24@2026-12-31T20:00:00Z", missed_origins)
        # Gate check is reporting-only (never a release gate failure).
        check = self.scorecard["gates"]["checks"]["coverageAccountancy"]
        self.assertEqual(check["status"], "pass")
        self.assertTrue(check["reportingOnly"])
        self.assertNotIn("coverageAccountancy",
                         self.scorecard["gates"]["failedChecks"])
        counts_manifest = self.manifest["counts"]["coverageAccountancy"]
        self.assertEqual(counts_manifest["capturedSlots"], 2)
        self.assertEqual(counts_manifest["totalMissedSlots"], 1)
        self.assertEqual(counts_manifest["labelDerivedMissedCasesLowerBound"],
                         2)
        self.assertFalse(
            counts_manifest["missedSlotsEnterCoverageDenominators"])
        self.assertEqual(self.manifest["coverageBasis"], "capture_conditional")

    def test_baseline_component_fallbacks_reported_from_store(self):
        baseline = self.scorecard["baselineComponentFallbacks"]
        self.assertEqual(baseline["arm"], "released_baseline")
        self.assertTrue(baseline["declared"])
        reporting = baseline["reporting"]
        expected = self.expected["baselineComponentFallbacks"]
        self.assertEqual(reporting["eligibleCases"], 12)
        self.assertEqual(reporting["fallbackCount"], expected["fallbackCount"])
        self.assertEqual(reporting["fallbackReasons"],
                         expected["fallbackReasons"])
        self.assertEqual(reporting["abstainedCount"],
                         expected["abstainedCount"])
        self.assertEqual(reporting["abstentionReasons"],
                         expected["abstentionReasons"])
        self.assertEqual(reporting["recordsWithComponentEvidence"], 12)
        self.assertTrue(reporting["componentEvidenceAvailable"])
        for name in ("closing", "role", "matchup"):
            for field in ("applied", "unavailable"):
                self.assertEqual(
                    reporting["components"][name][field],
                    expected["components"][name][field], (name, field))
        self.assertEqual(reporting["components"]["closing"]["statuses"], {
            "applied": 9, "unavailable_no_closing_windows": 3})
        self.assertEqual(reporting["components"]["role"]["statuses"], {
            "applied": 10, "unavailable_no_valid_minutes": 2})
        self.assertEqual(reporting["components"]["matchup"]["statuses"], {
            "applied": 12})
        self.assertEqual(reporting["components"]["injury"]["notApplicable"], 12)
        self.assertEqual(reporting["components"]["injury"]["unavailable"], 0)
        # Fallback reasons agree with coverage.
        coverage = self.scorecard["coverage"]["fullEligible"]["perArm"][
            "released_baseline"]
        self.assertEqual(coverage["fallbackReasons"],
                         expected["fallbackReasons"])
        self.assertEqual(coverage["categories"]["fallback"],
                         expected["fallbackCount"])
        self.assertEqual(coverage["categories"]["abstained"],
                         expected["abstainedCount"])
        # Historical evidence is declared and clearly labelled, not live v2.
        historical = baseline["historicalEvidence"]
        self.assertEqual(
            historical["label"],
            "declared_historical_evidence_not_live_v2_counts")
        self.assertEqual(
            historical["knownFirstPairEvidence"]["baselineFallbackCount"], 47)
        self.assertEqual(
            historical["knownFirstPairEvidence"]["componentApplied"],
            {"closing": 42, "role": 47, "matchup": 48})
        self.assertEqual(
            historical["scratchEvidence"]["fallbackReasons"],
            {"DISCIPLINE_PARTIALLY_VERIFIED": 42,
             "GAME_TOTALS_FALLBACK": 1})
        self.assertEqual(baseline["liveCounts"]["status"],
                         "pending_data_restore")
        self.assertIn("data-blocked", baseline["liveCounts"]["note"])
        manifest_bcf = self.manifest["counts"]["baselineComponentFallbacks"]
        self.assertEqual(manifest_bcf["fallbackCount"], 4)
        self.assertEqual(manifest_bcf["fallbackReasons"],
                         expected["fallbackReasons"])
        self.assertEqual(manifest_bcf["components"]["closing"],
                         {"applied": 9, "unavailable": 3,
                          "notApplicable": 0})
        self.assertEqual(manifest_bcf["liveCounts"]["status"],
                         "pending_data_restore")

    def test_tables_render_accountancy_and_fallbacks_sections(self):
        tables = self.result["tables"]
        self.assertIn("Coverage accountancy", tables)
        self.assertIn("H24@2027-01-01T22:00:00Z", tables)
        self.assertIn("Baseline component fallbacks", tables)
        self.assertIn("DISCIPLINE_PARTIALLY_VERIFIED", tables)
        self.assertIn("pending_data_restore", tables)

    def test_grade_fixture_cli_reports_successor_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = g.main([
                    "grade", "--fixture", str(SUCCESSOR_FIXTURE),
                    "--protocol", str(self.draft_path),
                    "--out-root", str(Path(tmp) / "dry")])
            self.assertEqual(code, 0)
            payload = json.loads(out.getvalue())
            self.assertEqual(payload["fullEligible"], 12)
            self.assertEqual(payload["primaryEligible"], 12)
            self.assertEqual(payload["matchedPairs"], 8)
            self.assertEqual(payload["releaseEligiblePairs"], 0)
            self.assertEqual(payload["releaseConclusion"],
                             "pending_no_release_eligible_pairs")
            self.assertEqual(
                payload["coverageAccountancy"]["counts"]["totalMissedSlots"],
                1)
            self.assertEqual(
                payload["coverageAccountancy"]["counts"][
                    "labelDerivedMissedCasesLowerBound"], 2)
            self.assertEqual(
                payload["baselineComponentFallbacks"]["fallbackCount"], 4)
            self.assertEqual(
                payload["baselineComponentFallbacks"]["liveCountsStatus"],
                "pending_data_restore")


# ===========================================================================
# Frozen v2 package — release eligibility, leakage, fit/timing, accountancy
# ===========================================================================


class SuccessorFrozenReleaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.protocol_path, self.protocol, self.protocol_sha = _frozen_v2(
            self.root / "protocol")
        self.package = _build_pkg(
            self.root, protocol=self.protocol,
            protocol_sha=self.protocol_sha,
            protocol_path=self.protocol_path)
        self.scorecard = _grade_pkg(
            self.package, protocol=self.protocol,
            protocol_sha=self.protocol_sha)

    def tearDown(self):
        self.tmp.cleanup()

    def test_frozen_two_slot_release_pairs_and_denials(self):
        scorecard = self.scorecard
        self.assertTrue(scorecard["inputs"]["protocolCheck"]["consistent"])
        self.assertEqual(scorecard["study"]["evidenceKind"], "prospective_h24")
        self.assertEqual(scorecard["study"]["releaseConclusion"],
                         "pending_headline_minimum")
        self.assertFalse(scorecard["study"]["releaseEligible"])
        release = scorecard["releaseEligibility"]
        self.assertTrue(release["packageEligible"])
        self.assertEqual(release["globalReasons"], [])
        for slot in ("H24@2027-01-01T18:00:00Z", "H24@2027-01-02T00:00:00Z"):
            self.assertTrue(release["slots"][slot]["eligible"],
                            release["slots"][slot]["reasons"])
        denied = release["denied"]
        self.assertEqual(
            denied["H24@2027-01-01T18:00:00Z"], [
                "2027|0022600492|960007:released_baseline:"
                "fit_cutoff_not_before_record_origin",
                "2027|0022600492|960009:released_baseline:"
                "publication_commit_outside_origin_window",
            ])
        self.assertEqual(
            denied["H24@2027-01-02T00:00:00Z"], [
                "2027|0022600493|960013:released_baseline:"
                "fit_cutoff_before_declared_floor",
            ])
        matched = scorecard["matched"]
        self.assertEqual(matched["pairs"], 8)
        self.assertEqual(matched["explicitPairs"], 8)
        self.assertEqual(matched["releaseEligiblePairs"], 5)
        self.assertEqual(matched["releaseExplicitPairs"], 5)
        self.assertTrue(matched["releaseEligible"])
        # Release-eligible coverage follows the denied baseline records.
        for arm, expected in (
                ("released_baseline",
                 {"issued": 4, "fallback": 4, "official_zero": 0,
                  "diagnostic": 0, "abstained": 0, "error": 0, "missing": 0,
                  "excluded": 0}),
                ("recent_workload",
                 {"issued": 12, "fallback": 0, "official_zero": 0,
                  "diagnostic": 0, "abstained": 0, "error": 0, "missing": 0,
                  "excluded": 0})):
            self.assertEqual(
                scorecard["coverage"]["fullEligible"]["perArm"][arm][
                    "releaseEligibleCategories"], expected)
        checks = {name: item["status"]
                  for name, item in scorecard["gates"]["checks"].items()}
        self.assertEqual(checks["releaseProvenanceConsistent"], "pass")
        self.assertEqual(checks["leakageClean"], "pass")
        self.assertEqual(checks["coverageAccountancy"], "pass")
        self.assertEqual(checks["usableCoverageOverall"], "pass")
        self.assertEqual(checks["validComparatorAndProvenance"], "pass")
        self.assertTrue(scorecard["gates"]["comparator"]["valid"])
        self.assertFalse(scorecard["gates"]["activationAllowed"])
        # Missed-slot accountancy is identical to the captured-universe basis;
        # neither the missed slot nor any predecessor gap enters denominators.
        accountancy = scorecard["coverage"]["accountancy"]
        self.assertEqual(
            accountancy["reconciliation"]["coverageDenominators"][
                "fullEligibleCases"], 12)
        self.assertEqual(
            accountancy["missedSlots"]["counts"]["totalMissedSlots"], 1)
        self.assertEqual(
            accountancy["predecessorGap"]["counts"]["uncapturedSlots"], 9)

    def test_leakage_hard_gate_nested_and_non_usable_records(self):
        leaker_token = "ev:final:0022600494:960101"

        def leak_nested(record):
            if (record["arm"] == "released_baseline"
                    and record["case"]["playerId"] == "960001"):
                mutated = json.loads(json.dumps(record))
                mutated["provenance"]["outcomeState"] = "verified_played"
                return mutated
            return None

        def leak_revision_text(record):
            if (record["arm"] == "recent_workload"
                    and record["case"]["playerId"] == "960001"):
                mutated = json.loads(json.dumps(record))
                mutated["provenance"]["note"] = (
                    "leaked label revision successor-fixture-rev-1")
                return mutated
            return None

        def leak_abstained(record):
            if (record["arm"] == "released_baseline"
                    and record["case"]["playerId"] == "960005"):
                mutated = json.loads(json.dumps(record))
                mutated["evidenceIds"] = list(mutated["evidenceIds"]) + [
                    leaker_token]
                return mutated
            return None

        def leak_top_level(record):
            if (record["arm"] == "released_baseline"
                    and record["case"]["playerId"] == "960001"):
                mutated = json.loads(json.dumps(record))
                mutated["finalEvidenceIds"] = [leaker_token]
                return mutated
            return None

        for name, mutator, expected_issue in (
                ("nested-outcome-field", leak_nested, "forbidden final/label"),
                ("revision-token", leak_revision_text, "label revisionId"),
                ("abstained-record", leak_abstained, "final evidence id"),
                ("top-level-field", leak_top_level, "forbidden final/label")):
            with self.subTest(case=name):
                package = _build_pkg(
                    self.root, protocol=self.protocol,
                    protocol_sha=self.protocol_sha,
                    protocol_path=self.protocol_path, name=f"leak-{name}",
                    record_mutator=mutator)
                scorecard = _grade_pkg(
                    package, protocol=self.protocol,
                    protocol_sha=self.protocol_sha)
                leakage = scorecard["leakage"]
                self.assertTrue(leakage["checked"])
                self.assertTrue(leakage["findings"], name)
                self.assertTrue(any(expected_issue in finding["issue"]
                                    for finding in leakage["findings"]),
                                leakage["findings"])
                self.assertEqual(
                    scorecard["gates"]["checks"]["leakageClean"]["status"],
                    "fail")
                global_reasons = scorecard["releaseEligibility"][
                    "globalReasons"]
                self.assertIn(
                    f"label_leakage_findings:{len(leakage['findings'])}",
                    global_reasons)
                self.assertEqual(
                    scorecard["matched"]["releaseEligiblePairs"], 0)
                # Diagnostic grading is preserved: the explicit pairs remain.
                self.assertEqual(scorecard["matched"]["explicitPairs"], 8)
                self.assertEqual(scorecard["gates"]["checks"][
                    "releaseProvenanceConsistent"]["status"], "fail")
                self.assertFalse(scorecard["study"]["releaseEligible"])

    def test_per_arm_rolling_floor_and_commit_enforcement(self):
        # Candidate cutoff below its own floor (2026-12-09T12:00:00Z).
        def below_candidate_floor(record):
            if (record["arm"] == "recent_workload"
                    and record["case"]["playerId"] == "960001"):
                mutated = json.loads(json.dumps(record))
                mutated["fitCutoffUtc"] = "2026-12-09T11:59:59Z"
                return mutated
            return None

        package = _build_pkg(
            self.root, protocol=self.protocol, protocol_sha=self.protocol_sha,
            protocol_path=self.protocol_path, name="floor-candidate",
            record_mutator=below_candidate_floor)
        scorecard = _grade_pkg(
            package, protocol=self.protocol, protocol_sha=self.protocol_sha)
        denied = _denied_records(scorecard)
        self.assertIn("fit_cutoff_before_declared_floor",
                      denied[("960001", "recent_workload")])
        self.assertEqual(scorecard["matched"]["releaseEligiblePairs"], 4)
        self.assertEqual(scorecard["matched"]["releaseExplicitPairs"], 4)

        # A record-level commit crossing the +/-30 min window is denied even
        # when the issue time is inside the window.
        def late_record_commit(record):
            if (record["arm"] == "released_baseline"
                    and record["case"]["playerId"] == "960001"):
                mutated = json.loads(json.dumps(record))
                mutated["provenance"]["consumedEvidence"]["publication"][
                    "actualCommitUtc"] = "2027-01-01T18:40:00Z"
                return mutated
            return None

        package = _build_pkg(
            self.root, protocol=self.protocol, protocol_sha=self.protocol_sha,
            protocol_path=self.protocol_path, name="late-commit",
            record_mutator=late_record_commit)
        scorecard = _grade_pkg(
            package, protocol=self.protocol, protocol_sha=self.protocol_sha)
        denied = _denied_records(scorecard)
        self.assertIn("publication_commit_outside_origin_window",
                      denied[("960001", "released_baseline")])
        self.assertEqual(scorecard["matched"]["releaseEligiblePairs"], 4)

        # Rolling policy without any floor is invalid; a global floor still
        # applies when no per-arm floor exists; fixed mode remains enforced.
        case = {"scheduledOriginUtc": "2027-01-02T00:00:00Z"}
        record = {"arm": "released_baseline", "fitCutoffUtc":
                  "2027-01-01T00:00:00Z", "actualIssueUtc":
                  "2027-01-02T00:01:00Z",
                  "provenance": {"consumedEvidence": {"publication": {
                      "actualCommitUtc": "2027-01-02T00:01:02Z"}}}}
        rolling_global = g._fit_cutoff_policy({"fitCutoffPolicy": {
            "mode": "rolling", "floorUtc": "2026-12-10T00:00:00Z"}})
        self.assertEqual(rolling_global["mode"], "rolling")
        self.assertFalse(rolling_global.get("invalid"))
        self.assertEqual(g._fit_cutoff_release_reasons(
            record, case, rolling_global), [])
        early = dict(record, fitCutoffUtc="2026-12-09T12:00:00Z")
        self.assertIn("fit_cutoff_before_declared_floor",
                      g._fit_cutoff_release_reasons(early, case, rolling_global))
        no_floor = g._fit_cutoff_policy({"fitCutoffPolicy": {
            "mode": "rolling"}})
        self.assertTrue(no_floor.get("invalid"))
        self.assertIn("fit_cutoff_policy_invalid",
                      g._fit_cutoff_release_reasons(record, case, no_floor))
        self.assertIn("fit_cutoff_floor_missing",
                      g._fit_cutoff_release_reasons(record, case, no_floor))
        fixed = g._fit_cutoff_policy({"fitCutoffPolicy": {
            "mode": "fixed", "cutoffUtc": "2027-01-01T12:00:00Z"}})
        self.assertEqual(fixed["mode"], "fixed")
        self.assertEqual(g._fit_cutoff_release_reasons(
            record, case, fixed), [])
        late_fit = dict(record, fitCutoffUtc="2027-01-01T12:00:01Z")
        self.assertIn("fit_cutoff_after_declared_fixed_cutoff",
                      g._fit_cutoff_release_reasons(late_fit, case, fixed))
        # Fit cutoff after the recorded commit time is denied (even though the
        # issue timestamp, measured pre-write, is later).
        commit_case = {"scheduledOriginUtc": "2027-01-02T01:00:00Z"}
        commit_record = {
            "arm": "released_baseline",
            "fitCutoffUtc": "2027-01-02T01:01:30Z",
            "actualIssueUtc": "2027-01-02T01:02:00Z",
            "provenance": {"consumedEvidence": {"publication": {
                "actualCommitUtc": "2027-01-02T01:01:00Z"}}},
        }
        reasons = g._fit_cutoff_release_reasons(
            commit_record, commit_case, rolling_global)
        self.assertIn("fit_cutoff_after_publication_commit", reasons)
        # The actual v2 protocol normalises to rolling with per-arm floors;
        # v1 still normalises to the strict-before-first-origin rule.
        policy = g._fit_cutoff_policy(self.protocol)
        self.assertEqual(policy["mode"], "rolling")
        self.assertEqual(policy["floorUtc"], "2026-12-09T12:00:00Z")
        self.assertEqual(policy["perArmFloorUtc"], {
            "released_baseline": "2026-12-15T00:00:00Z",
            "recent_workload": "2026-12-09T12:00:00Z"})
        v1_policy = g._fit_cutoff_policy(pp.build_protocol())
        self.assertEqual(v1_policy["mode"], "strict_before_first_origin")
        self.assertEqual(v1_policy["firstOriginUtc"],
                         "2026-12-30T20:00:00Z")

    def test_diagnostic_clock_contract_is_never_release_evidence(self):
        # Slot-level fixture/audited timing evidence denies the whole slot
        # even though its records still claim serving provenance.
        package = _build_pkg(
            self.root, protocol=self.protocol, protocol_sha=self.protocol_sha,
            protocol_path=self.protocol_path, name="slot-fixture-clock")

        def mark_slot_fixture(manifest):
            slot = manifest["slots"][0]
            slot["clockMode"] = "fixture"
            slot["diagnostic"] = True
            slot["auditedTimingOverride"] = True
            slot["publication"].update({
                "clockMode": "fixture",
                "diagnosticCapture": True,
                "auditedTimingOverride": True,
            })

        _mutate_pkg_json(package, "capture-manifest.json", mark_slot_fixture)
        scorecard = _grade_pkg(
            package, protocol=self.protocol, protocol_sha=self.protocol_sha)
        slot_block = scorecard["releaseEligibility"]["slots"][
            "H24@2027-01-01T18:00:00Z"]
        self.assertFalse(slot_block["eligible"])
        self.assertIn("capture_manifest_slot_non_live_clock:fixture",
                      slot_block["reasons"])
        self.assertIn("capture_manifest_slot_diagnostic_capture",
                      slot_block["reasons"])
        self.assertIn("capture_manifest_slot_audited_timing_override",
                      slot_block["reasons"])
        self.assertTrue(scorecard["releaseEligibility"]["slots"][
            "H24@2027-01-02T00:00:00Z"]["eligible"])
        self.assertEqual(scorecard["matched"]["releaseEligiblePairs"], 2)
        self.assertEqual(scorecard["matched"]["explicitPairs"], 8)

        # Record-level fixture/override flags are denied even when the slot
        # commit/issue evidence is valid.
        def mark_record_fixture(record):
            if (record["arm"] == "released_baseline"
                    and record["case"]["playerId"] == "960011"):
                mutated = json.loads(json.dumps(record))
                publication = mutated["provenance"]["consumedEvidence"][
                    "publication"]
                publication["clockMode"] = "fixture"
                publication["diagnosticCapture"] = True
                publication["auditedTimingOverride"] = True
                return mutated
            return None

        package = _build_pkg(
            self.root, protocol=self.protocol, protocol_sha=self.protocol_sha,
            protocol_path=self.protocol_path, name="record-fixture-clock",
            record_mutator=mark_record_fixture)
        scorecard = _grade_pkg(
            package, protocol=self.protocol, protocol_sha=self.protocol_sha)
        denied = _denied_records(scorecard)
        reasons = denied[("960011", "released_baseline")]
        self.assertIn("publication_non_live_clock:fixture", reasons)
        self.assertIn("publication_diagnostic_capture", reasons)
        self.assertIn("publication_audited_timing_override", reasons)
        self.assertEqual(scorecard["matched"]["releaseEligiblePairs"], 4)

    def test_first_eligible_slot_drives_cohort_eligibility(self):
        v2 = self.protocol
        v1 = pp.build_protocol()
        at_slot = pc.build_case(
            season="2027", gameId="0022600492", playerId="960001",
            slotName="H24", scheduledOriginUtc=FIRST_V2_SLOT,
            scheduledTipoffUtc="2027-01-02T18:00:00Z",
            targetDate="2027-01-02")
        before_slot = pc.build_case(
            season="2027", gameId="0022600491", playerId="960001",
            slotName="H24", scheduledOriginUtc="2027-01-01T17:59:59Z",
            scheduledTipoffUtc="2027-01-02T17:59:59Z",
            targetDate="2027-01-02")
        v1_era = pc.build_case(
            season="2027", gameId="0022600486", playerId="960001",
            slotName="H24", scheduledOriginUtc="2026-12-31T22:00:00Z",
            scheduledTipoffUtc="2027-01-01T22:00:00Z",
            targetDate="2027-01-01")
        tipoff = pc.parse_utc("2027-01-02T18:00:00Z")
        self.assertIsNone(g._case_fec_prefilter(at_slot, None, tipoff, v2))
        self.assertEqual(
            g._case_fec_prefilter(before_slot, None, tipoff, v2),
            "excluded_outside_study_start")
        self.assertEqual(
            g._case_fec_prefilter(v1_era, None,
                                  pc.parse_utc("2027-01-01T22:00:00Z"), v2),
            "excluded_outside_study_start")
        self.assertIsNone(g._case_fec_prefilter(
            v1_era, None, pc.parse_utc("2027-01-01T22:00:00Z"), v1))

    def test_grade_capture_cli_frozen_package_and_idempotency(self):
        cohorts_path = self.package / "cohorts.json"
        store_before = _sha(self.package / "store" / "forecast-records.jsonl")

        def run(out_name):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = g.main([
                    "grade", "--store", str(self.package / "store"),
                    "--universe", str(self.package / "universe.jsonl"),
                    "--capture-manifest",
                    str(self.package / "capture-manifest.json"),
                    "--labels-dir", str(self.package / "final-labels"),
                    "--protocol", str(self.protocol_path),
                    "--cohorts", str(cohorts_path),
                    "--out-root", str(self.root / out_name),
                    "--no-followup", "--no-episodes"])
            self.assertEqual(code, 0)
            return json.loads(out.getvalue())

        first = run("grades-first")
        self.assertEqual(first["releaseEligiblePairs"], 5)
        self.assertEqual(first["matchedPairs"], 8)
        self.assertEqual(first["releaseConclusion"],
                         "pending_headline_minimum")
        self.assertFalse(first["replayed"])
        self.assertEqual(first["coverageAccountancy"]["counts"][
            "capturedSlots"], 2)
        self.assertEqual(first["coverageAccountancy"]["counts"][
            "labelDerivedMissedCasesLowerBound"], 2)
        self.assertEqual(first["baselineComponentFallbacks"]["fallbackCount"],
                         4)
        self.assertEqual(first["baselineComponentFallbacks"][
            "fallbackReasons"],
            {"DISCIPLINE_PARTIALLY_VERIFIED": 3,
             "GAME_TOTALS_FALLBACK": 1})
        manifest = json.loads(Path(first["manifestPath"]).read_text())
        self.assertEqual(manifest["counts"]["coverageAccountancy"][
            "totalMissedSlots"], 1)
        self.assertEqual(manifest["counts"]["baselineComponentFallbacks"][
            "fallbackCount"], 4)
        self.assertEqual(manifest["firstEligibleSlotUtc"], FIRST_V2_SLOT)
        self.assertEqual(manifest["coverageBasis"], "capture_conditional")
        second = run("grades-first")
        self.assertTrue(second["replayed"])
        self.assertEqual(second["gradeKey"], first["gradeKey"])
        self.assertEqual(second["contentSha256"], first["contentSha256"])
        # The grader never writes the store or label package.
        self.assertEqual(
            _sha(self.package / "store" / "forecast-records.jsonl"),
            store_before)

    def test_missed_slot_variants_expected_manifest_declared(self):
        # (a) capture-manifest expectedSlots + a manifest slot with no
        # universe evidence, merged with a protocol-declared missed slot.
        def add_declared(protocol):
            protocol["coverageAccountancy"]["declaredMissedSlots"].append({
                "originSlot": "H24@2027-01-02T06:00:00Z",
                "scheduledOriginUtc": "2027-01-02T06:00:00Z",
                "targetDate": "2027-01-03", "gameIds": ["0022600499"],
                "eligibleCases": 7, "reason": "declared_gap_after_freeze"})

        path, protocol, sha = _frozen_v2(
            self.root / "protocol-declared", mutate=add_declared)
        package = _build_pkg(
            self.root, protocol=protocol, protocol_sha=sha,
            protocol_path=path, name="declared-package")

        def add_evidence(manifest):
            manifest["expectedSlots"] = [{
                "originSlot": "H24@2027-01-02T12:00:00Z",
                "scheduledOriginUtc": "2027-01-02T12:00:00Z",
                "scheduledTipoffUtc": "2027-01-03T12:00:00Z",
                "targetDate": "2027-01-03", "gameIds": ["0022600498"],
                "eligibleCaseCount": 5,
                "reason": "expected_slot_not_captured",
            }]
            manifest["slots"].append({
                "slotName": "H24",
                "scheduledOriginUtc": "2027-01-02T06:00:00Z",
                "originSlot": "H24@2027-01-02T06:00:00Z",
                "scheduledTipoffUtc": "2027-01-03T06:00:00Z",
                "targetDate": "2027-01-03", "gameIds": ["0022600499"],
                "eligibleCaseCount": 3, "caseKeys": [],
                "records": {"count": 0, "recordsSha256": "0" * 64},
                "actualIssueUtc": "2027-01-02T06:00:01Z",
                "publishedAtUtc": "2027-01-02T06:00:02Z",
                "actualCommitUtc": "2027-01-02T06:00:02Z",
                "publication": {
                    "withinWindow": True, "beforeTipoff": True,
                    "lateIssuance": False,
                    "wallClockUtc": "2027-01-02T06:00:01Z"},
            })

        _mutate_pkg_json(package, "capture-manifest.json", add_evidence)
        scorecard = _grade_pkg(package, protocol=protocol,
                               protocol_sha=sha)
        accountancy = scorecard["coverage"]["accountancy"]
        missed = accountancy["missedSlots"]
        counts = missed["counts"]
        self.assertEqual(counts["capturedSlots"], 2)
        self.assertEqual(counts["capturedEligibleCases"], 12)
        self.assertEqual(counts["declaredMissedSlots"], 1)
        self.assertEqual(counts["declaredMissedCases"], 7)
        self.assertEqual(counts["captureManifestExpectedMissedSlots"], 1)
        self.assertEqual(counts["capturedSlotsWithoutUniverseEvidence"], 1)
        self.assertEqual(counts["totalMissedSlots"], 3)
        # 2 label-derived (22:00Z) + 7 declared (06:00Z, merged with the
        # manifest-only entry and its 0/3 case count) + 5 expected (12:00Z).
        self.assertEqual(counts["missedCasesKnownLowerBound"], 14)
        by_slot = {row["originSlot"]: row for row in missed["all"]}
        self.assertEqual(set(by_slot), {
            "H24@2027-01-01T22:00:00Z", "H24@2027-01-02T06:00:00Z",
            "H24@2027-01-02T12:00:00Z"})
        declared_row = by_slot["H24@2027-01-02T06:00:00Z"]
        self.assertTrue(declared_row["declared"])
        self.assertEqual(declared_row["declaredEligibleCases"], 7)
        self.assertEqual(declared_row["sources"], [
            "protocol_declared_missed_slot",
            "capture_manifest_slot_without_universe_evidence"])
        self.assertIn("capture_manifest_slot_without_universe_evidence",
                      declared_row["reasons"])
        expected_row = by_slot["H24@2027-01-02T12:00:00Z"]
        self.assertEqual(expected_row["sources"],
                         ["capture_manifest_expected_slots"])
        self.assertEqual(expected_row["expectedEligibleCases"], 5)
        self.assertEqual(expected_row["eligibleCasesKnownLowerBound"], 5)
        # The manifest-only slot is surfaced, not silently dropped, and does
        # not enter captured coverage denominators.
        self.assertEqual(
            accountancy["capturedSlotsWithoutUniverseEvidence"][0][
                "originSlot"], "H24@2027-01-02T06:00:00Z")
        self.assertEqual(
            accountancy["reconciliation"]["coverageDenominators"][
                "fullEligibleCases"], 12)
        self.assertFalse(
            accountancy["reconciliation"]["missedSlotsEnterCoverageDenominators"])

        # (b) A declared missed slot that actually has capture evidence is
        # reported as declaredButCaptured, not as missed.
        def declare_captured(protocol):
            protocol["coverageAccountancy"]["declaredMissedSlots"].append({
                "originSlot": "H24@2027-01-01T18:00:00Z",
                "scheduledOriginUtc": "2027-01-01T18:00:00Z",
                "targetDate": "2027-01-02", "gameIds": ["0022600492"],
                "eligibleCases": 8, "reason": "declared_but_captured"})

        path2, protocol2, sha2 = _frozen_v2(
            self.root / "protocol-captured", mutate=declare_captured)
        package2 = _build_pkg(
            self.root, protocol=protocol2, protocol_sha=sha2,
            protocol_path=path2, name="declared-captured")
        scorecard2 = _grade_pkg(package2, protocol=protocol2,
                                protocol_sha=sha2)
        missed2 = scorecard2["coverage"]["accountancy"]["missedSlots"]
        self.assertEqual(missed2["counts"]["declaredMissedSlots"], 0)
        self.assertEqual(
            missed2["counts"]["declaredMissedSlotsWithCaptureEvidence"], 1)
        self.assertEqual(missed2["counts"]["totalMissedSlots"], 1)
        self.assertEqual(missed2["declaredButCaptured"][0]["originSlot"],
                         "H24@2027-01-01T18:00:00Z")

    def test_store_without_component_evidence_does_not_borrow_historical(self):
        def strip_components(record):
            if record["arm"] != "released_baseline":
                return None
            provenance = record.get("provenance") or {}
            if "fitComponents" not in provenance:
                return None
            mutated = json.loads(json.dumps(record))
            mutated["provenance"].pop("fitComponents", None)
            applied = (mutated["provenance"].get("configuration") or {}).get(
                "applied")
            if isinstance(applied, dict):
                for field in ("closingStatus", "roleStatus", "matchupStatus"):
                    applied.pop(field, None)
            return mutated

        package = _build_pkg(
            self.root, protocol=self.protocol, protocol_sha=self.protocol_sha,
            protocol_path=self.protocol_path, name="no-components",
            record_mutator=strip_components)
        scorecard = _grade_pkg(
            package, protocol=self.protocol, protocol_sha=self.protocol_sha)
        reporting = scorecard["baselineComponentFallbacks"]["reporting"]
        self.assertEqual(reporting["recordsWithComponentEvidence"], 0)
        self.assertFalse(reporting["componentEvidenceAvailable"])
        for name in ("closing", "role", "matchup", "injury"):
            self.assertEqual(reporting["components"][name]["evidenceRecords"],
                             0)
            self.assertFalse(
                reporting["components"][name]["evidenceAvailable"])
        # Declared fallback rows are still reported from record fallback
        # fields; historical first-pair evidence stays separately labelled.
        self.assertEqual(reporting["fallbackCount"], 4)
        self.assertEqual(reporting["fallbackReasons"], {
            "DISCIPLINE_PARTIALLY_VERIFIED": 3,
            "GAME_TOTALS_FALLBACK": 1})
        historical = scorecard["baselineComponentFallbacks"][
            "historicalEvidence"]
        self.assertEqual(
            historical["knownFirstPairEvidence"]["componentApplied"][
                "closing"], 42)
        self.assertEqual(scorecard["baselineComponentFallbacks"]["liveCounts"][
            "status"], "pending_data_restore")


# ===========================================================================
# End-to-end data-free freeze flow from the successor dry-run
# ===========================================================================


class SuccessorFreezeFlowTests(unittest.TestCase):
    def test_freeze_v2_from_successor_dry_run_and_regrade(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            draft_path = root / "protocol-v2-draft.json"
            draft_path.write_bytes(
                pp.protocol_file_bytes(pp.build_protocol(version=2)))
            # Dry-run the successor fixture through the CLI (no DB / data/).
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = g.main([
                    "grade", "--fixture", str(SUCCESSOR_FIXTURE),
                    "--protocol", str(draft_path),
                    "--out-root", str(root / "dry-run")])
            self.assertEqual(code, 0)
            dry_payload = json.loads(out.getvalue())
            manifest_path = Path(dry_payload["manifestPath"])
            dry_manifest = json.loads(manifest_path.read_text())
            self.assertEqual(dry_manifest["protocolStatus"], "draft")
            self.assertEqual(dry_manifest["rulesSha256"],
                             pp.build_protocol(version=2)["rulesSha256"])
            self.assertTrue(dry_manifest.get("fixture"))
            # Freeze at 15:40Z, before the first eligible slot 18:00Z, with
            # the v2 store absent (captureStoreAtFreeze.present=false).
            frozen = g.freeze_from_dry_run(
                protocol_path=draft_path,
                dry_run_manifest_path=manifest_path,
                out_dir=root / "protocol",
                fixture_dir=SUCCESSOR_FIXTURE,
                capture_store=root / "absent-capture-v2" / "store",
                test_result=("model.test_prospective_protocol_successor: "
                             "OK"),
                tests_command=(
                    "PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 "
                    "model/.venv/bin/python -m unittest "
                    "model.test_prospective_protocol_successor"),
                now="2027-01-01T15:40:00Z")
            protocol_path = Path(frozen["protocolPath"])
            protocol = pp.load_protocol(protocol_path)
            protocol_sha = _sha(protocol_path)
            self.assertEqual(protocol["protocol"]["status"], "frozen")
            self.assertEqual(protocol["protocol"]["version"], 2)
            self.assertEqual(protocol["protocol"]["frozenAtUtc"],
                             "2027-01-01T15:40:00Z")
            self.assertEqual(protocol["firstEligibleSlotUtc"], FIRST_V2_SLOT)
            self.assertEqual(protocol["freeze"]["firstEligibleSlotUtc"],
                             FIRST_V2_SLOT)
            self.assertIsNone(protocol["freeze"]["firstEligiblePublicationUtc"])
            self.assertFalse(
                protocol["freeze"]["captureStoreAtFreeze"]["present"])
            self.assertEqual(protocol["freeze"]["captureStoreAtFreeze"][
                "h24RecordCount"], 0)
            self.assertEqual(frozen["protocolSha256"], protocol_sha)
            dry_run = protocol["freeze"]["dryRun"]
            self.assertEqual(dry_run["rulesSha256"], protocol["rulesSha256"])
            self.assertEqual(dry_run["scorecardSha256"],
                             dry_payload["contentSha256"])
            self.assertEqual(dry_run["testResult"],
                             "model.test_prospective_protocol_successor: OK")
            self.assertIn("grade --fixture", dry_run["command"])
            self.assertTrue(dry_run["fixtureStoreSha256"])
            self.assertEqual(dry_run["gradeKey"], dry_payload["gradeKey"])
            self.assertEqual(
                dry_run["fixtureDirectory"], str(SUCCESSOR_FIXTURE))
            # Source hashes include the capture/producer and both test files.
            source_hashes = protocol["artifacts"]["sourceHashes"]
            self.assertEqual(set(source_hashes), {
                "model/pretip_grade.py", "model/prospective_protocol.py",
                "model/pretip_capture.py", "model/pretip_serving.py",
                "tests/test_pretip_grade.py",
                "tests/test_pretip_capture.py",
                "tests/test_prospective_protocol_successor.py"})
            self.assertEqual(
                source_hashes["model/pretip_capture.py"],
                _sha(ROOT / "model/pretip_capture.py"))
            self.assertEqual(
                source_hashes["tests/test_prospective_protocol_successor.py"],
                _sha(ROOT / "tests/test_prospective_protocol_successor.py"))
            # Fixture hashes pin the successor fixture, including its
            # expected.json, builder, README and SHA256SUMS.
            fixture_hashes = protocol["artifacts"]["fixtureHashes"]
            for relative in ("expected.json", "SHA256SUMS", "README.md",
                             "build_fixture.py", "store/manifest.json",
                             "store/forecast-records.jsonl",
                             "universe.jsonl", "capture-manifest.json",
                             "final-labels/final-manifest.json",
                             "final-labels/final-labels.jsonl",
                             "cohorts.json"):
                key = "model/fixtures/prospective-2027/successor/" + relative
                self.assertIn(key, fixture_hashes, relative)
                self.assertEqual(fixture_hashes[key],
                                 _sha(SUCCESSOR_FIXTURE / relative))
            self.assertEqual(pp.validate_protocol(protocol), [])
            # Manifest sidecars written.
            manifest = json.loads(
                (root / "protocol" / "manifest.json").read_text())
            self.assertEqual(manifest["protocolSha256"], protocol_sha)
            self.assertEqual(manifest["protocol"]["version"], 2)
            self.assertEqual(
                (root / "protocol" / "manifest.sha256").read_text().split()[0],
                _sha(root / "protocol" / "manifest.json"))
            # Freezing at/after the first eligible slot is rejected.
            for late in ("2027-01-01T18:00:00Z", "2027-01-01T19:00:00Z"):
                with self.assertRaises(ValueError):
                    g.freeze_from_dry_run(
                        protocol_path=draft_path,
                        dry_run_manifest_path=manifest_path,
                        out_dir=root / "protocol-late",
                        fixture_dir=SUCCESSOR_FIXTURE,
                        capture_store=root / "absent-capture-v2" / "store",
                        test_result="tests ok", now=late)
            # Rebuild the frozen package under the frozen v2 protocol and
            # confirm release-eligible pairs + denials data-free.
            package = _build_pkg(
                root, protocol=protocol, protocol_sha=protocol_sha,
                protocol_path=protocol_path, name="frozen-package")
            scorecard = _grade_pkg(
                package, protocol=protocol, protocol_sha=protocol_sha)
            self.assertEqual(scorecard["study"]["protocolStatus"], "frozen")
            self.assertEqual(scorecard["study"]["firstEligibleSlotUtc"],
                             FIRST_V2_SLOT)
            self.assertEqual(scorecard["matched"]["releaseEligiblePairs"], 5)
            self.assertEqual(scorecard["matched"]["explicitPairs"], 8)
            self.assertEqual(scorecard["study"]["releaseConclusion"],
                             "pending_headline_minimum")
            self.assertTrue(scorecard["inputs"]["protocolCheck"]["consistent"])
            self.assertEqual(
                scorecard["gates"]["checks"]["releaseProvenanceConsistent"][
                    "status"], "pass")
            self.assertEqual(
                scorecard["gates"]["checks"]["leakageClean"]["status"],
                "pass")
            self.assertEqual(
                scorecard["gates"]["checks"]["coverageAccountancy"]["status"],
                "pass")
            denied = _denied_records(scorecard)
            self.assertIn("fit_cutoff_not_before_record_origin",
                          denied[("960007", "released_baseline")])
            self.assertIn("publication_commit_outside_origin_window",
                          denied[("960009", "released_baseline")])
            self.assertIn("fit_cutoff_before_declared_floor",
                          denied[("960013", "released_baseline")])

    def test_v1_fixture_dry_run_unchanged_by_successor_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v1_draft = root / "v1-draft.json"
            v1_draft.write_bytes(
                pp.protocol_file_bytes(pp.build_protocol()))
            result = g.grade_fixture(
                GRADING_FIXTURE,
                protocol_path=v1_draft,
                grading_root=root / "v1-dry-run")
            scorecard = result["scorecard"]
            self.assertEqual(scorecard["study"]["protocolVersion"], 1)
            self.assertEqual(scorecard["study"]["protocolStatus"], "draft")
            self.assertEqual(scorecard["study"]["releaseConclusion"],
                             "invalid_comparator")
            self.assertEqual(scorecard["matched"]["releaseEligiblePairs"], 0)
            self.assertEqual(scorecard["matched"]["explicitPairs"], 1)
            # v1 scorecards keep the original shape: no successor-only blocks.
            self.assertNotIn("accountancy", scorecard["coverage"])
            self.assertNotIn("baselineComponentFallbacks", scorecard)
            self.assertNotIn("firstEligibleSlotUtc", scorecard["study"])
            self.assertNotIn("coverageAccountancy",
                             scorecard["gates"]["checks"])

    def test_v1_frozen_release_pair_still_works_with_strict_cutoff(self):
        # Existing v1 release behaviour is preserved: a frozen v1 package with
        # a valid fit-before-first-origin pair stays release-eligible.
        from tests import test_pretip_grade as legacy  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protocol_path, protocol, sha = legacy._frozen_protocol_file(
                root / "protocol")
            case = legacy._case("939001")
            labels = [{"player": "939001", "box": legacy.NORMAL_BOX,
                       "minutes": 24.0}]
            specs = [{"case": case, "arm": arm, "fpts": 12.0,
                      "minutes": 24.0} for arm in (
                          "released_baseline", "recent_workload")]
            package = legacy._build_release_package(
                root / "package", cases=[case], label_specs=labels,
                record_specs=specs, protocol_path=protocol_path,
                protocol=protocol, protocol_sha=sha)
            scorecard = legacy._grade_release_package(package)
            self.assertEqual(scorecard["matched"]["releaseEligiblePairs"], 1)
            self.assertNotIn("accountancy", scorecard["coverage"])
            self.assertNotIn("baselineComponentFallbacks", scorecard)

if __name__ == "__main__":
    unittest.main()
