"""Regression tests for the prospective-2027 producer/consumer contract.

Covers the versioned example (normal pair, official zero, abstention), exact
box-line rescoring and stat identities, canonical case and origin-slot rules,
manifest validation, immutable store replay/conflict/interruption semantics,
and the separate final-label package.
"""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "model" / "fixtures" / "prospective-2027" / "contract"

from model import model as model_module  # noqa: E402
from model import prospective_contract as pc  # noqa: E402
from model import scoring_line  # noqa: E402


def _example():
    return pc.build_example_bundle()


def _box_line(**overrides):
    line = {
        "pts": 20, "fgm": 7, "fga": 15, "fg3m": 2, "fg3a": 5, "ftm": 4,
        "fta": 4, "oreb": 1, "dreb": 4, "ast": 5, "stl": 1, "blk": 0,
        "tov": 2, "pf": 2, "tf": 0, "ff": 0,
    }
    line.update(overrides)
    return line


class OriginSlotAndCaseTest(unittest.TestCase):
    def test_h24_slot_is_24h_before_tipoff(self):
        slot = pc.h24_origin("2026-12-31T20:00:00Z")
        self.assertEqual(slot, "H24@2026-12-30T20:00:00Z")
        name, origin = pc.parse_origin_slot(slot)
        self.assertEqual(name, "H24")
        self.assertEqual(origin, "2026-12-30T20:00:00Z")

    def test_publication_window_is_thirty_minutes_by_default(self):
        slot = "2026-12-30T20:00:00Z"
        self.assertTrue(pc.within_publication_window("2026-12-30T19:30:00Z", slot))
        self.assertTrue(pc.within_publication_window("2026-12-30T20:30:00Z", slot))
        self.assertFalse(pc.within_publication_window("2026-12-30T19:29:59Z", slot))
        self.assertFalse(pc.within_publication_window("2026-12-30T20:30:01Z", slot))
        self.assertTrue(pc.within_publication_window(
            "2026-12-30T20:00:00Z", slot, tolerance_minutes=0))

    def test_case_binds_season_game_player_scoring_and_origin(self):
        case = pc.build_case(
            season="2027", gameId="0022600478", playerId="101108",
            slotName="H24", scheduledOriginUtc="2026-12-30T20:00:00Z",
            scheduledTipoffUtc="2026-12-31T20:00:00Z",
            targetDate="2026-12-31")
        self.assertEqual(case["caseKey"],
                         "2027|0022600478|101108|37f110a6426b573b|H24@2026-12-30T20:00:00Z")
        self.assertEqual(pc.validate_case(case), [])
        # Every identity component is part of the key.
        for field, value in (
            ("season", "2026"), ("gameId", "0022600479"),
            ("playerId", "101109"), ("scoringRevision", "0" * 16),
        ):
            tampered = copy.deepcopy(case)
            tampered[field] = value
            self.assertTrue(pc.validate_case(tampered),
                            f"tampered {field} should fail validation")
        tampered = copy.deepcopy(case)
        tampered["originSlot"] = "H24@2026-12-31T00:00:00Z"
        self.assertTrue(pc.validate_case(tampered))

    def test_target_date_may_differ_from_utc_tipoff_date(self):
        # NBA game date is US local; a late game can tip off after midnight UTC.
        case = pc.build_case(
            season="2027", gameId="0022600478", playerId="101108",
            slotName="H24", scheduledOriginUtc="2026-12-29T12:00:00Z",
            scheduledTipoffUtc="2026-12-30T02:00:00Z",
            targetDate="2026-12-29")
        self.assertEqual(pc.validate_case(case), [])

    def test_timestamps_normalize_to_canonical_utc(self):
        self.assertEqual(pc.iso_utc("2026-12-30T20:00:00+00:00"),
                         "2026-12-30T20:00:00Z")
        self.assertEqual(pc.iso_utc("2026-12-31T04:00:00+08:00"),
                         "2026-12-30T20:00:00Z")
        parsed = pc.parse_utc("2026-12-30T20:00:00.123456Z")
        self.assertEqual(parsed.microsecond, 123456)

    def test_scoring_revision_is_hash_of_weights(self):
        self.assertEqual(pc.scoring_revision(pc.PRIMARY_WEIGHTS),
                         "37f110a6426b573b")
        scoring = pc.scoring_block()
        self.assertEqual(scoring["scoringRevision"], "37f110a6426b573b")
        self.assertEqual(pc.validate_scoring_block(scoring), [])


class ExampleBundleTest(unittest.TestCase):
    def test_versioned_example_has_normal_pair_official_zero_abstention(self):
        bundle = _example()
        self.assertEqual(pc.validate_manifest(bundle["manifest"]), [])
        self.assertEqual(len(bundle["cases"]), 3)
        self.assertEqual(len(bundle["records"]), 6)
        self.assertEqual(
            pc.validate_forecast_package(bundle["records"], bundle["manifest"]),
            [])
        statuses = [record["status"] for record in bundle["records"]]
        self.assertEqual(statuses.count("issued"), 3)
        self.assertEqual(statuses.count("official_status_zero"), 2)
        self.assertEqual(statuses.count("abstained"), 1)
        by_arm = {}
        for record in bundle["records"]:
            by_arm.setdefault(record["arm"], []).append(record)
        self.assertEqual(sorted(by_arm), ["recent_workload", "released_baseline"])
        # Candidate-only debut: baseline abstains, candidate issues.
        abstain = [record for record in bundle["records"]
                   if record["status"] == "abstained"][0]
        self.assertEqual(abstain["arm"], "released_baseline")
        self.assertNotIn("result", abstain)
        self.assertEqual(abstain["reason"], pc.REASON_ABSTAINED_NO_HISTORY)
        debut_candidate = [record for record in bundle["records"]
                           if record["arm"] == "recent_workload"
                           and record["case"]["caseKey"] ==
                           abstain["case"]["caseKey"]][0]
        self.assertEqual(debut_candidate["status"], "issued")
        # Official zero carries aligned all-zero draws.
        for record in bundle["records"]:
            if record["status"] == "official_status_zero":
                self.assertEqual(record["reason"], pc.REASON_OFFICIAL_ZERO)
                self.assertEqual(set(record["result"]["fpts"]), {0.0})
                self.assertEqual(set(record["result"]["minutes"]), {0.0})
                self.assertEqual(record["result"]["drawIds"],
                                 list(range(pc.DRAW_COUNT)))
        # Normal pair shares the case and aligned draw IDs.
        normal = [record for record in bundle["records"]
                  if record["status"] == "issued"
                  and record["case"]["caseKey"] ==
                  bundle["cases"][0]["caseKey"]]
        self.assertEqual(len(normal), 2)
        for record in normal:
            self.assertEqual(record["result"]["drawIds"],
                             list(range(pc.DRAW_COUNT)))
        for record in bundle["records"]:
            self.assertFalse(record["diagnostic"])
            self.assertNotIn("lateIssuance", record)

    def test_example_final_labels_are_separate_and_rescore(self):
        bundle = _example()
        self.assertEqual(
            pc.validate_final_package(bundle["finalManifest"],
                                      bundle["finalLabels"]), [])
        labels = {label["playerGameKey"]: label for label in bundle["finalLabels"]}
        self.assertEqual(len(labels), 3)
        played = labels["2027|0022600478|101108"]
        self.assertEqual(played["outcomeState"], pc.OUTCOME_VERIFIED_PLAYED)
        canonical, resolved, errors = pc.validate_box_lines(
            [played["boxScore"]], weights=pc.PRIMARY_WEIGHTS)
        self.assertEqual(errors, [])
        self.assertEqual(canonical[0], {key: int(played["boxScore"][key])
                                        for key in scoring_line.COUNT_FIELDS})
        expected = model_module.score(canonical[0], pc.PRIMARY_WEIGHTS)
        self.assertAlmostEqual(resolved[0], expected, places=12)
        self.assertGreater(expected, 0.0)
        dnp = labels["2027|0022600478|1626156"]
        self.assertEqual(dnp["outcomeState"], pc.OUTCOME_VERIFIED_DNP)
        self.assertIsNone(dnp["minutes"])
        self.assertIsNone(dnp["boxScore"])
        self.assertIsNone(dnp["fpts"])

    def test_fixture_files_match_expected_hashes(self):
        expected = json.loads((FIXTURE / "expected.json").read_text())
        self.assertEqual(pc.sha256_file(FIXTURE / "cases.jsonl"),
                         expected["casesSha256"])
        self.assertEqual(pc.sha256_file(FIXTURE / "forecast-records.jsonl"),
                         expected["recordsSha256"])
        self.assertEqual(pc.sha256_file(FIXTURE / "final-labels.jsonl"),
                         expected["finalLabelsSha256"])
        manifest = json.loads((FIXTURE / "manifest.json").read_text())
        self.assertEqual(pc.manifest_sha256(manifest),
                         expected["manifestSha256"])
        records = [json.loads(line) for line in
                   (FIXTURE / "forecast-records.jsonl").read_text().splitlines()
                   if line.strip()]
        self.assertEqual(
            pc.validate_forecast_package(records, manifest), [])
        labels = [json.loads(line) for line in
                  (FIXTURE / "final-labels.jsonl").read_text().splitlines()
                  if line.strip()]
        final_manifest = json.loads(
            (FIXTURE / "final-manifest.json").read_text())
        self.assertEqual(
            pc.validate_final_package(final_manifest, labels), [])


class BoxLineAndResultTest(unittest.TestCase):
    def test_exact_rescoring_and_stat_identities(self):
        bundle = _example()
        manifest = bundle["manifest"]
        case = bundle["cases"][0]
        line = _box_line()
        score = model_module.score(
            scoring_line.validate_scoring_line(line), pc.PRIMARY_WEIGHTS)
        result = {
            "drawIds": list(range(pc.DRAW_COUNT)),
            "minutes": [30.0] * pc.DRAW_COUNT,
            "boxLines": [line] * pc.DRAW_COUNT,
            "fpts": [score] * pc.DRAW_COUNT,
        }
        record = pc.build_forecast_record(
            manifest=manifest, case=case, arm="released_baseline",
            actualIssueUtc="2026-12-30T20:01:00Z",
            verifiedTipoffUtc="2026-12-31T20:00:00Z",
            scheduleRevision="sched-x", fitCutoffUtc="2026-12-16T00:00:00Z",
            consumedSourceCutoffUtc="2026-12-30T19:58:00Z",
            evidenceIds=["ev:1"], provenance={
                "kind": "fixture", "source": "test", "modelVersion": "v",
                "calibration": {"applied": False, "reason": "test"},
                "consumedEvidence": {"evidenceIds": ["ev:1"]}},
            status="issued", reason=None, result=result)
        self.assertIn("contentSha256", record)
        # Mismatched fpts vs rescored box line is rejected.
        bad = copy.deepcopy(result)
        bad["fpts"][0] = score + 0.01
        with self.assertRaises(pc.ContractError):
            pc.build_forecast_record(
                manifest=manifest, case=case, arm="released_baseline",
                actualIssueUtc="2026-12-30T20:01:00Z",
                verifiedTipoffUtc="2026-12-31T20:00:00Z",
                scheduleRevision="sched-x", fitCutoffUtc=None,
                consumedSourceCutoffUtc="2026-12-30T19:58:00Z",
                evidenceIds=[], provenance={
                    "kind": "fixture", "source": "test",
                    "modelVersion": "v",
                    "calibration": {"applied": False, "reason": "test"},
                    "consumedEvidence": {}},
                status="issued", reason=None, result=bad)
        # Points identity failure is rejected.
        bad_line = _box_line(pts=21)
        with self.assertRaises(pc.ContractError):
            pc.build_forecast_record(
                manifest=manifest, case=case, arm="released_baseline",
                actualIssueUtc="2026-12-30T20:01:00Z",
                verifiedTipoffUtc="2026-12-31T20:00:00Z",
                scheduleRevision="sched-x", fitCutoffUtc=None,
                consumedSourceCutoffUtc="2026-12-30T19:58:00Z",
                evidenceIds=[], provenance={
                    "kind": "fixture", "source": "test",
                    "modelVersion": "v",
                    "calibration": {"applied": False, "reason": "test"},
                    "consumedEvidence": {}},
                status="issued", reason=None,
                result={"drawIds": list(range(pc.DRAW_COUNT)),
                        "minutes": [30.0] * pc.DRAW_COUNT,
                        "boxLines": [bad_line] * pc.DRAW_COUNT})
        # FGM > FGA is rejected by the identity validator.
        _, _, errors = pc.validate_box_lines(
            [_box_line(fgm=16, fga=15)], weights=pc.PRIMARY_WEIGHTS)
        self.assertTrue(errors)

    def test_malformed_draws_are_rejected(self):
        bundle = _example()
        manifest = bundle["manifest"]
        case = bundle["cases"][0]
        good = copy.deepcopy(bundle["records"][0])
        provenance = good["provenance"]
        common = dict(
            manifest=manifest, case=case, arm="released_baseline",
            actualIssueUtc="2026-12-30T20:01:00Z",
            verifiedTipoffUtc="2026-12-31T20:00:00Z",
            scheduleRevision="sched-x", fitCutoffUtc=None,
            consumedSourceCutoffUtc="2026-12-30T19:58:00Z",
            evidenceIds=["ev:1"], provenance=provenance, status="issued",
            reason=None)
        # Wrong draw IDs.
        result = copy.deepcopy(good["result"])
        result["drawIds"] = list(range(1, pc.DRAW_COUNT + 1))
        with self.assertRaises(pc.ContractError):
            pc.build_forecast_record(result=result, **common)
        # Non-finite FPTS.
        result = copy.deepcopy(good["result"])
        result["fpts"][5] = float("nan")
        with self.assertRaises(pc.ContractError):
            pc.build_forecast_record(result=result, **common)
        # Negative minutes.
        result = copy.deepcopy(good["result"])
        result["minutes"][5] = -0.1
        with self.assertRaises(pc.ContractError):
            pc.build_forecast_record(result=result, **common)
        # Short draw list.
        result = copy.deepcopy(good["result"])
        result["fpts"] = result["fpts"][:-1]
        with self.assertRaises(pc.ContractError):
            pc.build_forecast_record(result=result, **common)
        # Missing result for issued status.
        with self.assertRaises(pc.ContractError):
            pc.build_forecast_record(result=None, **common)
        # Abstention must not carry a result.
        with self.assertRaises(pc.ContractError):
            pc.build_forecast_record(
                result=copy.deepcopy(good["result"]), **{
                    **common, "status": "abstained",
                    "reason": "abstained_missing_evidence"})

    def test_cutoff_and_issue_timing_rules(self):
        bundle = _example()
        manifest = bundle["manifest"]
        case = bundle["cases"][0]
        base = dict(
            manifest=manifest, case=case, arm="released_baseline",
            verifiedTipoffUtc="2026-12-31T20:00:00Z",
            scheduleRevision="sched-x", evidenceIds=["ev:1"],
            provenance={"kind": "fixture", "source": "test",
                        "modelVersion": "v",
                        "calibration": {"applied": False, "reason": "test"},
                        "consumedEvidence": {}},
            status="abstained", reason=pc.REASON_ABSTAINED_MISSING_EVIDENCE,
            result=None)
        # Consumed evidence after the scheduled origin slot is rejected.
        with self.assertRaises(pc.ContractError):
            pc.build_forecast_record(
                actualIssueUtc="2026-12-30T20:05:00Z",
                consumedSourceCutoffUtc="2026-12-30T20:01:00Z",
                fitCutoffUtc="2026-12-16T00:00:00Z", **base)
        # Fit cutoff after the scheduled origin slot (origin-known fit) is
        # rejected even when it predates actual issue.
        with self.assertRaises(pc.ContractError):
            pc.build_forecast_record(
                actualIssueUtc="2026-12-30T20:25:00Z",
                consumedSourceCutoffUtc="2026-12-30T19:58:00Z",
                fitCutoffUtc="2026-12-30T20:04:00Z", **base)
        # Post-tip issuance requires the explicit lateIssuance flag.
        with self.assertRaises(pc.ContractError):
            pc.build_forecast_record(
                actualIssueUtc="2026-12-31T20:05:00Z",
                consumedSourceCutoffUtc="2026-12-30T19:58:00Z",
                fitCutoffUtc="2026-12-16T00:00:00Z", **base)
        record = pc.build_forecast_record(
            actualIssueUtc="2026-12-31T20:05:00Z",
            consumedSourceCutoffUtc="2026-12-30T19:58:00Z",
            fitCutoffUtc="2026-12-16T00:00:00Z",
            extra={"lateIssuance": True}, **base)
        self.assertEqual(pc.validate_forecast_record(record, manifest=manifest), [])
        self.assertTrue(record["lateIssuance"])

    def test_mismatched_scoring_revision_and_unknown_arm_rejected(self):
        bundle = _example()
        manifest = bundle["manifest"]
        good = copy.deepcopy(bundle["records"][0])
        bad = copy.deepcopy(good)
        bad["case"]["scoringRevision"] = "0" * 16
        bad["case"]["caseKey"] = pc.case_key(bad["case"])
        bad["contentSha256"] = pc.forecast_content_sha256(bad)
        errors = pc.validate_forecast_record(bad, manifest=manifest)
        self.assertTrue(any("scoring" in item.lower() for item in errors))
        bad = copy.deepcopy(good)
        bad["arm"] = "unknown_arm"
        bad["contentSha256"] = pc.forecast_content_sha256(bad)
        errors = pc.validate_forecast_record(bad, manifest=manifest)
        self.assertTrue(any("not declared" in item for item in errors))
        # Manifest scoring revision must match its weights.
        bad_manifest = copy.deepcopy(manifest)
        bad_manifest["scoring"]["scoringRevision"] = "f" * 16
        self.assertTrue(pc.validate_manifest(bad_manifest))
        bad_manifest = copy.deepcopy(manifest)
        bad_manifest["drawCount"] = 16
        self.assertTrue(pc.validate_manifest(bad_manifest))


class StoreTest(unittest.TestCase):
    def test_append_replay_and_conflict_are_idempotent_and_atomic(self):
        bundle = _example()
        manifest = bundle["manifest"]
        records = bundle["records"]
        with tempfile.TemporaryDirectory() as td:
            first = pc.append_forecast_records(
                td, records, manifest=manifest, now="2026-12-30T20:05:00Z")
            self.assertEqual(first["appended"], 6)
            self.assertEqual(first["replayed"], 0)
            self.assertEqual(first["recordCount"], 6)
            second = pc.append_forecast_records(
                td, records, manifest=manifest, now="2026-12-30T20:06:00Z")
            self.assertEqual(second["appended"], 0)
            self.assertEqual(second["replayed"], 6)
            self.assertEqual(second["recordCount"], 6)
            summary = pc.validate_store(td)
            self.assertEqual(summary["recordCount"], 6)
            self.assertEqual(summary["distinctRowKeys"], 6)
            self.assertEqual(summary["manifestSha256"],
                             pc.manifest_sha256(manifest))
            # Conflicting duplicate (same row key, different content) is
            # rejected and leaves the store untouched.
            bad = copy.deepcopy(records[0])
            bad["result"]["fpts"][0] = float(bad["result"]["fpts"][0]) + 1.0
            bad["contentSha256"] = pc.forecast_content_sha256(bad)
            before = pc.sha256_file(Path(td) / "forecast-records.jsonl")
            with self.assertRaises(pc.ConflictingDuplicateError) as ctx:
                pc.append_forecast_records(td, [bad], manifest=manifest)
            self.assertEqual(len(ctx.exception.conflicts), 1)
            after = pc.sha256_file(Path(td) / "forecast-records.jsonl")
            self.assertEqual(before, after)
            self.assertEqual(len(pc.read_forecast_records(td)), 6)
            # A batch with one valid new row and one conflicting row is
            # all-or-nothing.
            new_case = bundle["cases"][2]
            extra = copy.deepcopy(records[5])
            extra["forecastRevision"] = 2
            extra["contentSha256"] = pc.forecast_content_sha256(extra)
            with self.assertRaises(pc.ConflictingDuplicateError):
                pc.append_forecast_records(
                    td, [extra, bad], manifest=manifest)
            self.assertEqual(len(pc.read_forecast_records(td)), 6)
            # Batch containing a malformed record aborts before any write.
            malformed = copy.deepcopy(extra)
            malformed["case"] = new_case
            malformed["result"]["drawIds"] = [0, 1]
            malformed["contentSha256"] = pc.forecast_content_sha256(malformed)
            with self.assertRaises(pc.ContractError):
                pc.append_forecast_records(td, [extra, malformed],
                                           manifest=manifest)
            self.assertEqual(len(pc.read_forecast_records(td)), 6)

    def test_conflicting_duplicate_inside_one_batch_is_rejected(self):
        bundle = _example()
        manifest = bundle["manifest"]
        first = copy.deepcopy(bundle["records"][0])
        second = copy.deepcopy(first)
        second["result"]["fpts"][0] = 999.0
        second["contentSha256"] = pc.forecast_content_sha256(second)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(pc.ConflictingDuplicateError):
                pc.append_forecast_records(td, [first, second],
                                           manifest=manifest)
            self.assertFalse((Path(td) / "forecast-records.jsonl").exists())

    def test_store_manifest_mismatch_is_rejected(self):
        bundle = _example()
        manifest = bundle["manifest"]
        other = copy.deepcopy(manifest)
        other["protocol"]["id"] = "other-protocol"
        with tempfile.TemporaryDirectory() as td:
            pc.append_forecast_records(td, bundle["records"], manifest=manifest)
            with self.assertRaises(pc.ContractError):
                pc.append_forecast_records(
                    td, bundle["records"][:1], manifest=other)


class FinalLabelTest(unittest.TestCase):
    def test_final_label_rescoring_and_identity(self):
        label = pc.build_final_label(
            season="2027", gameId="0022600478", playerId="101108",
            targetDate="2026-12-31", outcomeState=pc.OUTCOME_VERIFIED_PLAYED,
            revisionId="final-rev-1", verifiedTipoffUtc="2026-12-31T20:00:00Z",
            scheduleRevision="sched-x",
            finalEvidenceIds=["ev:final:1"], minutes=31.0,
            boxScore=_box_line(), fpts=None,
            provenance={"source": "test"},
            reason=pc.REASON_VERIFIED_PLAYED)
        self.assertEqual(pc.validate_final_label(label), [])
        self.assertEqual(label["playerGameKey"], "2027|0022600478|101108")
        # Supplied fpts must match exact rescoring.
        score = model_module.score(
            scoring_line.validate_scoring_line(_box_line()),
            pc.PRIMARY_WEIGHTS)
        good = pc.build_final_label(
            season="2027", gameId="0022600478", playerId="101108",
            targetDate="2026-12-31", outcomeState=pc.OUTCOME_VERIFIED_PLAYED,
            revisionId="final-rev-1", verifiedTipoffUtc="2026-12-31T20:00:00Z",
            scheduleRevision="sched-x", finalEvidenceIds=["ev:final:1"],
            minutes=31.0, boxScore=_box_line(), fpts=score,
            provenance={"source": "test"}, reason=pc.REASON_VERIFIED_PLAYED)
        self.assertEqual(pc.validate_final_label(good), [])
        with self.assertRaises(pc.ContractError):
            pc.build_final_label(
                season="2027", gameId="0022600478", playerId="101108",
                targetDate="2026-12-31", outcomeState=pc.OUTCOME_VERIFIED_PLAYED,
                revisionId="final-rev-1",
                verifiedTipoffUtc="2026-12-31T20:00:00Z",
                scheduleRevision="sched-x", finalEvidenceIds=["ev:final:1"],
                minutes=31.0, boxScore=_box_line(), fpts=score + 0.01,
                provenance={"source": "test"}, reason=pc.REASON_VERIFIED_PLAYED)
        # Verified DNP must not carry playing stats.
        with self.assertRaises(pc.ContractError):
            pc.build_final_label(
                season="2027", gameId="0022600478", playerId="1626156",
                targetDate="2026-12-31", outcomeState=pc.OUTCOME_VERIFIED_DNP,
                revisionId="final-rev-1",
                verifiedTipoffUtc="2026-12-31T20:00:00Z",
                scheduleRevision="sched-x", finalEvidenceIds=["ev:final:2"],
                minutes=0.0, provenance={"source": "test"},
                reason=pc.REASON_VERIFIED_DNP)
        # Pending/missing labels require a distinct non-empty reason and no
        # playing stats.
        pending = pc.build_final_label(
            season="2027", gameId="0022600478", playerId="1626156",
            targetDate="2026-12-31", outcomeState=pc.OUTCOME_PENDING,
            revisionId="pending-1", verifiedTipoffUtc=None,
            scheduleRevision=None, finalEvidenceIds=[], minutes=None,
            boxScore=None, fpts=None, provenance={"source": "test"},
            reason=pc.REASON_PENDING_FINAL)
        self.assertFalse(pending["verified"])
        missing = pc.build_final_label(
            season="2027", gameId="0022600478", playerId="1626156",
            targetDate="2026-12-31", outcomeState=pc.OUTCOME_MISSING,
            revisionId="missing-1", verifiedTipoffUtc=None,
            scheduleRevision=None, finalEvidenceIds=[], minutes=None,
            boxScore=None, fpts=None, provenance={"source": "test"},
            reason=pc.REASON_MISSING_FINAL)
        self.assertNotEqual(pending["reason"], missing["reason"])
        with self.assertRaises(pc.ContractError):
            pc.build_final_label(
                season="2027", gameId="0022600478", playerId="1626156",
                targetDate="2026-12-31", outcomeState=pc.OUTCOME_PENDING,
                revisionId="pending-1", verifiedTipoffUtc=None,
                scheduleRevision=None, finalEvidenceIds=[], minutes=0.0,
                provenance={"source": "test"}, reason=pc.REASON_PENDING_FINAL)

    def test_final_package_rejects_duplicate_identity_conflict(self):
        bundle = _example()
        manifest = bundle["finalManifest"]
        labels = copy.deepcopy(bundle["finalLabels"])
        duplicate = copy.deepcopy(labels[0])
        duplicate["minutes"] = float(duplicate["minutes"]) + 1.0
        duplicate["contentSha256"] = pc.final_label_content_sha256(duplicate)
        labels.append(duplicate)
        errors = pc.validate_final_package(manifest, labels)
        self.assertTrue(any("duplicate playerGameKey" in item
                            for item in errors))
        # New revision for the same identity replaces the old revision only
        # via the grader; a package itself has one canonical row per identity.
        revised = copy.deepcopy(labels[0])
        revised["revisionId"] = "final-rev-2"
        revised["minutes"] = float(revised["minutes"]) + 1.0
        revised["contentSha256"] = pc.final_label_content_sha256(revised)
        errors = pc.validate_final_package(manifest, [labels[0], revised])
        self.assertTrue(any("duplicate playerGameKey" in item
                            for item in errors))


if __name__ == "__main__":
    unittest.main()
