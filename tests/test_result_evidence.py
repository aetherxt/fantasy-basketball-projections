"""Tests for the shared A17a result/status/scoring-evidence classifier."""
from __future__ import annotations

import copy
import unittest

from . import model
from . import result_evidence as re
from . import sources


def _record_without_discipline(record):
    result = copy.deepcopy(record)
    result.pop("tf", None)
    result.pop("ff", None)
    return result


class ResultEvidenceFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = re.load_fixture()
        cls.summary = re.validate_fixture(cls.fixture)
        cls.configs = {
            key: value["weights"]
            for key, value in cls.fixture["scoringConfigs"].items()
        }
        cls.cases = {case["caseId"]: case for case in cls.fixture["cases"]}

    def _classify_case(self, case):
        return re.classify_result(
            case["record"], scoring_weights=self.configs[case["weightsRef"]],
            source=case.get("source"), known_from=case.get("knownFrom"),
            decode_error=case.get("decodeError"),
            raw_body_invalid=case.get("rawBodyInvalid"))

    def test_fixture_metadata_and_validation(self):
        self.assertEqual(self.summary["fixtureVersion"],
                         re.FIXTURE_VERSION)
        self.assertEqual(self.summary["classifierVersion"],
                         re.CLASSIFIER_VERSION)
        self.assertGreaterEqual(self.summary["caseCount"], 30)
        self.assertTrue(self.fixture["syntheticOnly"])
        self.assertTrue(self.fixture["notRealEvidence"])
        self.assertTrue(self.fixture["syntheticRecordsOnly"])
        self.assertIn("Synthetic regression records only",
                      self.fixture["note"])
        self.assertEqual(self.summary["scoringConfigCount"], 4)
        self.assertEqual(self.summary["sourceMappingCount"], 18)
        self.assertEqual(self.summary["transitionCount"], 7)
        self.assertEqual(set(self.fixture["schema"]["resultStates"]),
                         set(re.RESULT_STATES))
        self.assertEqual(
            set(self.fixture["schema"]["scoringEvidenceStates"]),
            set(re.SCORING_EVIDENCE_STATES))
        self.assertEqual(
            set(self.fixture["schema"]["gradeAvailabilityStates"]),
            set(re.GRADE_AVAILABILITY_STATES))
        with self.assertRaises(ValueError):
            re.validate_fixture({"fixtureVersion": "wrong"})

    def test_all_fixture_cases_match_expected_classification(self):
        fields = (
            "resultState", "scoringStatus", "gradeAvailability", "gradeStatus",
            "authoritativeEligible", "provisionalSummaryEligible",
            "excludedNonappearance", "provisionalFpts", "computedFpts",
            "authoritativeFpts", "authoritativeFptsSource",
            "authoritativeGradeAvailable", "reason", "reasons",
            "requiredInputs", "disciplineRequired", "originalStatus", "source",
            "observationRevision", "observationHash", "observationDate",
        )
        for case in self.fixture["cases"]:
            with self.subTest(case=case["caseId"]):
                result = self._classify_case(case)
                expected = case["expected"]
                for field in fields:
                    if field in expected:
                        self.assertEqual(result["resultState"] if field == "resultState"
                                         else self._actual_field(result, field),
                                         expected[field],
                                         f"{case['caseId']} field {field}")
                if "legacyAppearanceStatus" in expected:
                    self.assertEqual(re.legacy_appearance_status(case["record"]),
                                     expected["legacyAppearanceStatus"])
                for check in expected.get("thresholdChecks", []):
                    beat = re.evaluate_beat_threshold(
                        result, check["scoreToBeat"])
                    for key in ("provisionalAvailable", "provisionalFpts",
                                "provisionalBeat", "authoritativeAvailable",
                                "authoritativeFpts", "authoritativeBeat",
                                "reason"):
                        self.assertEqual(beat[key], check[key],
                                         f"{case['caseId']} threshold {key}")

    @staticmethod
    def _actual_field(result, field):
        mapping = {
            "scoringStatus": result["scoring"]["status"],
            "gradeAvailability": result["grade"]["availability"],
            "gradeStatus": result["grade"]["status"],
            "authoritativeEligible": result["grade"]["authoritativeEligible"],
            "provisionalSummaryEligible":
                result["grade"]["provisionalSummaryEligible"],
            "excludedNonappearance": result["grade"]["excludedNonappearance"],
            "provisionalFpts": result["scoring"]["provisionalFpts"],
            "computedFpts": result["scoring"]["computedFpts"],
            "authoritativeFpts": result["scoring"]["authoritativeFpts"],
            "authoritativeFptsSource": result["scoring"][
                "authoritativeFptsSource"],
            "authoritativeGradeAvailable":
                re.authoritative_grade(result)["available"],
            "reason": (result["grade"]["reason"]
                       if result["grade"]["reason"] is not None
                       else result["scoring"]["reason"]),
            "reasons": result["reasons"],
            "requiredInputs": result["scoring"]["requiredInputs"],
            "disciplineRequired": result["scoring"]["disciplineRequired"],
            "originalStatus": result["originalStatus"],
            "source": result["source"],
            "observationRevision": result["observationRevision"],
            "observationHash": result["observation"]["hash"],
            "observationDate": result["observation"]["date"],
        }
        return mapping[field]

    def test_fixture_source_status_mappings(self):
        for mapping in self.fixture["sourceStatusMappings"]:
            with self.subTest(input=mapping["input"]):
                actual = re.map_source_status(**mapping["input"])
                for key, expected in mapping["expected"].items():
                    self.assertEqual(actual[key], expected, key)
                self.assertIn("rawSource", actual)
                self.assertIn("rawStatus", actual)

    def test_fixture_transitions(self):
        for transition in self.fixture["transitions"]:
            with self.subTest(transition=transition["transitionId"]):
                previous = self._classify_case(
                    self.cases[transition["fromCaseId"]])
                current = self._classify_case(
                    self.cases[transition["toCaseId"]])
                actual = re.classify_transition(previous, current)
                for key, expected in transition["expected"].items():
                    self.assertEqual(actual[key], expected, key)


class StatusAndEvidenceSemanticsTests(unittest.TestCase):
    def setUp(self):
        self.fixture = re.load_fixture()
        self.weights = self.fixture["scoringConfigs"][
            "selected_real_sleeper"]["weights"]
        self.zero_weights = self.fixture["scoringConfigs"][
            "selected_zero_discipline"]["weights"]
        self.base = next(
            case["record"] for case in self.fixture["cases"]
            if case["caseId"] == "late_correction_v1")

    def test_source_mapping_never_turns_unknown_into_dnp(self):
        for raw in ("", None, "unknown", "unrecognized", "mystery-status"):
            mapping = re.map_source_status(raw)
            self.assertEqual(mapping["canonicalStatus"], "unknown")
            self.assertFalse(mapping["documented"])
            self.assertFalse(mapping["documentedNonappearance"])
            self.assertEqual(mapping["rawStatus"], raw)
        self.assertEqual(re.map_source_status("0", source="nba_final_box")[
            "canonicalStatus"], "dnp")
        self.assertTrue(re.map_source_status(
            "0", source="nba_final_box")["documented"])
        self.assertEqual(re.map_source_status("1", source="nba_final_box")[
            "canonicalStatus"], "played")
        # A status table DNP requires in_box_score=True to be documented.
        self.assertEqual(re.map_source_status(
            "DNP", source="player_game_status", played=False,
            in_box_score=False)["canonicalStatus"], "unknown")
        self.assertFalse(re.map_source_status(
            "DNP", source="player_game_status", played=False,
            in_box_score=False)["documented"])
        mapping = re.map_source_status(
            "DNP", source="player_game_status", played=False,
            in_box_score=True, reason="coach decision")
        self.assertEqual(mapping["canonicalStatus"], "dnp")
        self.assertTrue(mapping["documentedNonappearance"])
        self.assertEqual(mapping["rawStatus"], "DNP")
        self.assertEqual(mapping["rawSource"], "player_game_status")
        self.assertEqual(mapping["reason"], "coach decision")

    def test_unrecognized_zero_minutes_is_unknown_not_dnp(self):
        result = re.classify_result(
            {"min": 0, "status": "unrecognized"},
            scoring_weights=self.weights)
        self.assertEqual(result["resultState"], "unknown_incomplete")
        self.assertEqual(result["grade"]["availability"],
                         "pending_unknown_incomplete")
        self.assertFalse(result["grade"]["excludedNonappearance"])
        self.assertEqual(result["grade"]["status"], "pending")
        self.assertEqual(result["scoring"]["status"],
                         "unavailable_incomplete")
        self.assertTrue(result["grade"]["pending"])
        self.assertEqual(re.legacy_appearance_status(
            {"min": 0, "status": "unrecognized"}), "unknown")

    def test_unknown_status_minutes_matrix(self):
        cases = [
            ({"status": "", "min": 0}, "unknown_incomplete",
             "MISSING_STATUS"),
            ({"min": 0}, "unknown_incomplete", "MISSING_STATUS"),
            ({"status": "unknown", "min": 0}, "unknown_incomplete",
             "UNRECOGNIZED_OR_UNKNOWN_STATUS"),
            ({"status": "unknown"}, "unknown_incomplete",
             "UNRECOGNIZED_OR_UNKNOWN_STATUS"),
            ({"status": "unknown", "min": "bad"}, "corrupt_contradictory",
             "INVALID_MINUTES"),
            ({"status": "unknown", "min": -1}, "corrupt_contradictory",
             "INVALID_MINUTES"),
            ({"status": "unknown", "min": float("nan")},
             "corrupt_contradictory", "INVALID_MINUTES"),
            ({"status": "unknown", "min": float("inf")},
             "corrupt_contradictory", "INVALID_MINUTES"),
            ({"status": "played", "min": 0}, "corrupt_contradictory",
             "PLAYED_STATUS_ZERO_MINUTES"),
            ({"status": "dnp", "min": 1}, "corrupt_contradictory",
             "NONAPPEARANCE_STATUS_POSITIVE_MINUTES"),
            ({"status": "inactive", "min": 0}, "verified_dnp",
             "DOCUMENTED_NONAPPEARANCE_STATUS"),
            ({"status": "nwt"}, "verified_dnp",
             "DOCUMENTED_NONAPPEARANCE_STATUS"),
        ]
        for record, state, reason in cases:
            with self.subTest(record=record):
                result = re.classify_result(
                    record, scoring_weights=self.weights)
                self.assertEqual(result["resultState"], state)
                self.assertEqual(result["reasons"][0], reason)
                self.assertNotEqual(result["grade"]["availability"],
                                    "authoritative")
                if state != "verified_dnp":
                    self.assertFalse(result["grade"]["excludedNonappearance"])
                else:
                    self.assertEqual(
                        result["grade"]["availability"],
                        "excluded_verified_nonappearance")

    def test_dnp_requires_documented_status_even_without_minutes(self):
        result = re.classify_result(
            {"status": "inactive", "game": "g", "player": "p"},
            scoring_weights=self.weights)
        self.assertEqual(result["resultState"], "verified_dnp")
        self.assertEqual(result["appearance"]["minutesEvidence"], "missing")
        self.assertEqual(result["grade"]["status"], "excluded")
        self.assertTrue(result["grade"]["provisionalSummaryEligible"])
        self.assertFalse(result["grade"]["authoritativeEligible"])
        self.assertIsNone(result["scoring"]["provisionalFpts"])

    def test_missing_corrupt_and_contradictory_evidence(self):
        missing = re.classify_result(None, scoring_weights=self.weights)
        self.assertEqual(missing["resultState"], "missing_final")
        self.assertEqual(missing["grade"]["availability"],
                         "pending_missing_final")
        corrupt = re.classify_result(
            None, scoring_weights=self.weights, decode_error=True)
        self.assertEqual(corrupt["resultState"], "corrupt_contradictory")
        self.assertEqual(corrupt["grade"]["availability"],
                         "unavailable_corrupt_contradictory")
        wrapper = re.classify_result(
            {"actual": None, "invalid": True,
             "knownFrom": "2026-12-11T10:00:00+00:00",
             "hash": "bad", "date": "2026-12-10"},
            scoring_weights=self.weights)
        self.assertEqual(wrapper["resultState"], "corrupt_contradictory")
        self.assertEqual(wrapper["observationRevision"],
                         "2026-12-11T10:00:00+00:00")
        self.assertEqual(wrapper["observation"]["hash"], "bad")
        contradictory = re.classify_result(
            dict(self.base, status="dnp"), scoring_weights=self.weights)
        self.assertEqual(contradictory["resultState"],
                         "corrupt_contradictory")
        self.assertEqual(contradictory["reasons"][0],
                         "NONAPPEARANCE_STATUS_POSITIVE_MINUTES")
        flag_contradiction = re.classify_result(
            dict(self.base, status="dnp", played=True, min=0),
            scoring_weights=self.weights)
        self.assertEqual(flag_contradiction["resultState"],
                         "corrupt_contradictory")
        self.assertEqual(
            flag_contradiction["reasons"][0],
            "CONTRADICTORY_PLAYED_FLAG_AND_NONAPPEARANCE_STATUS")

    def test_played_requires_complete_valid_count_evidence(self):
        missing = dict(self.base)
        missing.pop("ast")
        result = re.classify_result(missing, scoring_weights=self.weights)
        self.assertEqual(result["resultState"], "unknown_incomplete")
        self.assertIn("ast", result["countEvidence"]["missingFields"])
        self.assertEqual(result["scoring"]["status"],
                         "unavailable_incomplete")
        self.assertIsNone(result["scoring"]["provisionalFpts"])
        invalid_values = (-1, 24.5, "24", True, float("nan"))
        for bad in invalid_values:
            with self.subTest(bad=bad):
                record = dict(self.base, ast=bad)
                result = re.classify_result(
                    record, scoring_weights=self.weights)
                self.assertEqual(result["resultState"],
                                 "corrupt_contradictory")
                self.assertIn("ast", result["countEvidence"]["invalidFields"])
        # None is missing evidence, not corrupt evidence.
        missing_value = re.classify_result(
            dict(self.base, ast=None), scoring_weights=self.weights)
        self.assertEqual(missing_value["resultState"], "unknown_incomplete")
        self.assertIn("ast", missing_value["countEvidence"]["missingFields"])
        self.assertNotIn("ast", missing_value["countEvidence"]["invalidFields"])

    def test_scoring_config_dependency_closure_and_copy(self):
        original = copy.deepcopy(self.weights)
        config = re.scoring_config_evidence(self.weights)
        self.assertEqual(self.weights, original)
        self.assertIsNot(config["weights"], self.weights)
        self.assertTrue(config["valid"])
        self.assertEqual(config["weights"], original)
        self.assertEqual(config["scoringVersion"],
                         model.scoring_version(original))
        self.assertTrue(config["disciplineRequired"])
        self.assertEqual(config["disciplineWeights"],
                         {"tf": -0.5, "ff": -1.0})
        self.assertIn("tf", config["requiredInputs"])
        self.assertIn("ff", config["requiredInputs"])
        self.assertIn("tov", config["requiredInputs"])
        self.assertIn("fg3m", config["requiredInputs"])
        self.assertNotIn("pf", config["requiredInputs"])
        for bonus in ("bonus_pt_40p", "bonus_pt_50p",
                      "bonus_ast_15p", "bonus_reb_20p"):
            self.assertIn(bonus, config["bonuses"])
            self.assertIn(bonus, config["derivations"])
        for derived in ("fgmi", "dd", "td"):
            self.assertIn(derived, config["derivations"])
        self.assertEqual(config["inputDependencies"]["bonus_reb_20p"],
                         ["oreb", "dreb"])
        self.assertEqual(set(config["derivations"]["bonus_pt_50p"]),
                         {"kind", "stat", "threshold", "formula"})
        # Returned config can be edited without mutating caller weights.
        config["weights"]["pts"] = 99
        self.assertEqual(self.weights["pts"], 0.5)

        zero = re.scoring_config_evidence(self.zero_weights)
        self.assertTrue(zero["valid"])
        self.assertFalse(zero["disciplineRequired"])
        self.assertNotIn("tf", zero["requiredInputs"])
        self.assertNotIn("ff", zero["requiredInputs"])
        self.assertEqual(zero["disciplineWeights"], {"tf": 0.0, "ff": 0.0})

        minute_weights = self.fixture["scoringConfigs"][
            "alternate_minute_weighted"]["weights"]
        minute = re.scoring_config_evidence(minute_weights)
        self.assertIn("min", minute["requiredInputs"])
        self.assertIn("min", minute["weightedInputs"])

    def test_invalid_scoring_configs_are_explicit_unavailable(self):
        unsupported = re.scoring_config_evidence(
            self.fixture["scoringConfigs"]["invalid_unsupported"]["weights"])
        self.assertFalse(unsupported["valid"])
        self.assertEqual(unsupported["unsupportedNonzeroRules"],
                         ["mystery_bonus"])
        for bad_weights in ({"pts": "1"}, {"pts": True},
                            {"pts": float("nan")}, {"tf": "bad"},
                            ["not", "a", "mapping"]):
            with self.subTest(weights=bad_weights):
                config = re.scoring_config_evidence(bad_weights)
                self.assertFalse(config["valid"])
        result = re.classify_result(
            self.base,
            scoring_weights=self.fixture["scoringConfigs"][
                "invalid_unsupported"]["weights"])
        self.assertEqual(result["resultState"], "verified_played")
        self.assertEqual(result["scoring"]["status"], "unavailable_corrupt")
        self.assertEqual(result["grade"]["availability"],
                         "unavailable_scoring_evidence")
        self.assertFalse(result["grade"]["authoritativeEligible"])
        self.assertIsNone(result["scoring"]["authoritativeFpts"])
        self.assertIsNone(result["scoring"]["provisionalFpts"])

    def test_weighted_discipline_unverified_is_provisional_never_authoritative(self):
        verified = re.classify_result(
            dict(self.base, tf=1, ff=1, disciplineVerified=True),
            scoring_weights=self.weights)
        unverified_nonzero = re.classify_result(
            dict(self.base, tf=1, ff=1, disciplineVerified=False),
            scoring_weights=self.weights)
        unverified_zero = re.classify_result(
            dict(self.base, tf=0, ff=0, disciplineVerified=False),
            scoring_weights=self.weights)
        missing_flag = dict(self.base, tf=1, ff=1)
        missing_flag.pop("disciplineVerified", None)
        missing_flag_result = re.classify_result(
            missing_flag, scoring_weights=self.weights)
        self.assertEqual(verified["scoring"]["status"], "verified_complete")
        self.assertEqual(verified["grade"]["availability"], "authoritative")
        for result, expected_fpts in (
                (unverified_nonzero, verified["scoring"]["authoritativeFpts"]),
                (unverified_zero, unverified_zero["scoring"]["provisionalFpts"]),
                (missing_flag_result, verified["scoring"]["authoritativeFpts"])):
            self.assertEqual(result["resultState"], "verified_played")
            self.assertEqual(result["scoring"]["status"],
                             "provisional_unverified_discipline")
            self.assertEqual(result["grade"]["availability"],
                             "provisional_summary_only")
            self.assertEqual(result["grade"]["status"], "provisional")
            self.assertFalse(result["grade"]["authoritativeEligible"])
            self.assertTrue(result["grade"]["provisionalSummaryEligible"])
            self.assertIsNone(result["scoring"]["authoritativeFpts"])
            self.assertEqual(result["scoring"]["provisionalFpts"],
                             expected_fpts)
            self.assertTrue(result["scoring"]["disciplineUnverified"])
        # Unverified zero-filled values must not be assumed equal to verified
        # nonzero values for authoritative grading.
        self.assertNotEqual(
            unverified_zero["scoring"]["provisionalFpts"],
            verified["scoring"]["authoritativeFpts"])
        self.assertNotEqual(
            unverified_nonzero["scoring"]["provisionalFpts"],
            unverified_zero["scoring"]["provisionalFpts"])
        # Exact strict > tie and potential-unknown-penalty threshold behavior.
        tie = re.evaluate_beat_threshold(
            unverified_nonzero, unverified_nonzero["scoring"]["provisionalFpts"])
        self.assertTrue(tie["strictGreaterThan"])
        self.assertFalse(tie["provisionalBeat"])
        self.assertIsNone(tie["authoritativeBeat"])
        self.assertFalse(tie["authoritativeAvailable"])
        uncertain_win = re.evaluate_beat_threshold(
            unverified_zero, verified["scoring"]["authoritativeFpts"] + 0.2)
        self.assertTrue(uncertain_win["provisionalBeat"])
        self.assertIsNone(uncertain_win["authoritativeBeat"])
        self.assertEqual(uncertain_win["reason"],
                         "DISCIPLINE_UNVERIFIED_REQUIRED")
        exact_value = verified["scoring"]["authoritativeFpts"]
        exact = re.evaluate_beat_threshold(verified, exact_value)
        self.assertFalse(exact["authoritativeBeat"])
        strict_win = re.evaluate_beat_threshold(verified, exact_value - 0.1)
        self.assertTrue(strict_win["authoritativeBeat"])
        for bad_threshold in (True, float("nan"), float("inf"), "x"):
            with self.assertRaises(ValueError):
                re.evaluate_beat_threshold(verified, bad_threshold)

    def test_zero_discipline_weights_allow_complete_authoritative_evidence(self):
        present = re.classify_result(
            dict(self.base, tf=1, ff=1, disciplineVerified=False),
            scoring_weights=self.zero_weights)
        absent = re.classify_result(
            _record_without_discipline(
                dict(self.base, disciplineVerified=False)),
            scoring_weights=self.zero_weights)
        for result in (present, absent):
            self.assertEqual(result["resultState"], "verified_played")
            self.assertEqual(result["scoring"]["status"], "verified_complete")
            self.assertEqual(result["grade"]["availability"], "authoritative")
            self.assertTrue(result["grade"]["authoritativeEligible"])
            self.assertFalse(result["scoring"]["disciplineRequired"])
            self.assertEqual(result["scoring"]["authoritativeFpts"],
                             model.score(self.base, self.zero_weights))
        # Under the real nonzero discipline weights, missing discipline fields
        # are incomplete rather than silently zero-filled.
        weighted_missing = re.classify_result(
            _record_without_discipline(
                dict(self.base, disciplineVerified=False)),
            scoring_weights=self.weights)
        self.assertEqual(weighted_missing["resultState"], "unknown_incomplete")
        self.assertEqual(weighted_missing["scoring"]["status"],
                         "unavailable_incomplete")

    def test_bonus_derivations_minutes_and_model_score_parity(self):
        bonus_case = next(
            case for case in self.fixture["cases"]
            if case["caseId"] ==
            "verified_played_bonus_and_double_double_derivations")
        bonus_record = bonus_case["record"]
        bonus_result = re.classify_result(
            bonus_record, scoring_weights=self.weights)
        self.assertEqual(bonus_result["scoring"]["status"], "verified_complete")
        self.assertEqual(bonus_result["scoring"]["authoritativeFpts"],
                         model.score(bonus_record, self.weights))
        # Verify the fixture actually triggers the bonus/DD/TD rules.
        events = model.events(bonus_record)
        self.assertEqual(events["bonus_pt_40p"], 1)
        self.assertEqual(events["bonus_ast_15p"], 1)
        self.assertEqual(events["bonus_reb_20p"], 1)
        self.assertEqual(events["dd"], 1)
        self.assertEqual(events["td"], 1)

        minute_weights = self.fixture["scoringConfigs"][
            "alternate_minute_weighted"]["weights"]
        minute_result = re.classify_result(
            self.base, scoring_weights=minute_weights)
        self.assertEqual(minute_result["scoring"]["status"],
                         "verified_complete")
        self.assertEqual(minute_result["scoring"]["authoritativeFpts"],
                         model.score(self.base, minute_weights))
        # Changing minutes changes the minute-weighted score but not the
        # selected league score; missing minutes is incomplete for that config.
        shorter = dict(self.base, min=12.0)
        self.assertNotEqual(
            re.classify_result(shorter, scoring_weights=minute_weights)[
                "scoring"]["authoritativeFpts"],
            minute_result["scoring"]["authoritativeFpts"])
        no_minutes = dict(self.base)
        no_minutes.pop("min")
        missing = re.classify_result(
            no_minutes, scoring_weights=minute_weights)
        self.assertEqual(missing["resultState"], "unknown_incomplete")
        self.assertEqual(missing["grade"]["availability"],
                         "pending_unknown_incomplete")

    def test_posted_total_requires_verified_matching_scoring_version(self):
        weights = self.weights
        version = model.scoring_version(weights)
        verified_record = dict(self.base, tf=1, ff=1, disciplineVerified=True)
        computed = model.score(verified_record, weights)

        # Verified posted total under the exact league scoring version is used
        # as the authoritative actual; the computed line score is preserved.
        result = re.classify_result(
            verified_record, scoring_weights=weights,
            posted_total=computed, posted_scoring_version=version,
            posted_total_verified=True)
        self.assertEqual(result["scoring"]["status"], "verified_complete")
        self.assertEqual(result["scoring"]["authoritativeFpts"], computed)
        self.assertEqual(result["scoring"]["computedFpts"], computed)
        self.assertEqual(result["scoring"]["authoritativeFptsSource"],
                         "posted_total")
        posted = result["scoring"]["postedTotalEvidence"]
        self.assertTrue(posted["verified"])
        self.assertTrue(posted["comparable"])
        self.assertTrue(posted["authoritativeUsable"])
        self.assertTrue(posted["agreesWithComputed"])
        self.assertEqual(re.authoritative_grade(result)["fpts"], computed)

        # A verified posted total under the same scoring version can differ
        # from our recomputed box-line score; the posted actual wins while
        # the mismatch remains visible.
        differing = re.classify_result(
            verified_record, scoring_weights=weights,
            posted_total=computed + 1.5,
            posted_scoring_version=version, posted_total_verified=True)
        self.assertEqual(differing["scoring"]["authoritativeFpts"],
                         computed + 1.5)
        self.assertEqual(differing["scoring"]["computedFpts"], computed)
        self.assertEqual(differing["scoring"]["authoritativeFptsSource"],
                         "posted_total")
        self.assertFalse(
            differing["scoring"]["postedTotalEvidence"]["agreesWithComputed"])
        beat = re.evaluate_beat_threshold(differing, computed + 1.0)
        self.assertTrue(beat["authoritativeBeat"])

        # Version mismatch, missing verification, malformed value and record
        # fields are handled explicitly; unusable posted values never replace
        # the verified computed score.
        mismatch = re.classify_result(
            verified_record, scoring_weights=weights,
            posted_total=99.0, posted_scoring_version="other-version",
            posted_total_verified=True)
        self.assertEqual(mismatch["scoring"]["authoritativeFpts"], computed)
        self.assertEqual(mismatch["scoring"]["authoritativeFptsSource"],
                         "computed_box_line")
        self.assertFalse(mismatch["scoring"]["postedTotalEvidence"]["comparable"])
        self.assertEqual(mismatch["scoring"]["postedTotalEvidence"]["reason"],
                         "POSTED_TOTAL_SCORING_VERSION_MISMATCH")
        unverified_posted = re.classify_result(
            verified_record, scoring_weights=weights,
            posted_total=computed + 2.0, posted_scoring_version=version,
            posted_total_verified=False)
        self.assertEqual(unverified_posted["scoring"]["authoritativeFpts"],
                         computed)
        self.assertEqual(unverified_posted["scoring"]["authoritativeFptsSource"],
                         "computed_box_line")
        self.assertEqual(
            unverified_posted["scoring"]["postedTotalEvidence"]["reason"],
            "POSTED_TOTAL_UNVERIFIED")
        invalid_posted = re.classify_result(
            verified_record, scoring_weights=weights,
            posted_total="bad", posted_scoring_version=version,
            posted_total_verified=True)
        self.assertEqual(invalid_posted["scoring"]["authoritativeFpts"],
                         computed)
        self.assertEqual(
            invalid_posted["scoring"]["postedTotalEvidence"]["reason"],
            "INVALID_POSTED_TOTAL")

        # Unverified required discipline remains provisional even when a
        # matching posted total is present.
        unverified_discipline = dict(verified_record, disciplineVerified=False)
        provisional = re.classify_result(
            unverified_discipline, scoring_weights=weights,
            posted_total=computed, posted_scoring_version=version,
            posted_total_verified=True)
        self.assertEqual(provisional["scoring"]["status"],
                         "provisional_unverified_discipline")
        self.assertIsNone(provisional["scoring"]["authoritativeFpts"])
        self.assertIsNone(provisional["scoring"]["authoritativeFptsSource"])
        self.assertEqual(provisional["scoring"]["computedFpts"], computed)
        self.assertTrue(provisional["scoring"]["postedTotalEvidence"][
            "authoritativeUsable"])
        self.assertFalse(re.authoritative_grade(provisional)["available"])

        # Record-field form and zero-discipline config (posted total still
        # requires the exact zero-discipline version hash).
        record_form = dict(verified_record, postedTotal=computed,
                           postedScoringVersion=version,
                           postedTotalVerified=True)
        via_record = re.classify_result(
            record_form, scoring_weights=weights)
        self.assertEqual(via_record["scoring"]["authoritativeFptsSource"],
                         "posted_total")
        zero_version = model.scoring_version(self.zero_weights)
        zero_result = re.classify_result(
            dict(self.base, disciplineVerified=False),
            scoring_weights=self.zero_weights,
            posted_total=model.score(self.base, self.zero_weights) + 0.5,
            posted_scoring_version=zero_version,
            posted_total_verified=True)
        self.assertEqual(zero_result["scoring"]["authoritativeFptsSource"],
                         "posted_total")
        self.assertEqual(zero_result["grade"]["availability"], "authoritative")

    def test_provisional_summary_and_authoritative_grade_are_separate(self):
        unverified = re.classify_result(
            dict(self.base, tf=1, ff=1, disciplineVerified=False),
            scoring_weights=self.weights)
        summary = re.provisional_summary(unverified)
        self.assertEqual(summary["recordType"],
                         "provisional_historical_summary")
        self.assertFalse(summary["authoritative"])
        self.assertTrue(summary["diagnosticOnly"])
        self.assertFalse(summary["authoritativeGradeEligible"])
        self.assertEqual(summary["fpts"],
                         unverified["scoring"]["provisionalFpts"])
        self.assertIsNone(summary["authoritativeFpts"])
        self.assertEqual(summary["provenance"]["weights"], self.weights)
        self.assertEqual(summary["provenance"]["originalStatus"], "played")
        self.assertEqual(summary["provenance"]["disciplineVerified"], False)
        self.assertEqual(summary["provenance"]["observation"]["knownFrom"],
                         self.base.get("knownFrom"))
        grade = re.authoritative_grade(unverified)
        self.assertFalse(grade["available"])
        self.assertFalse(grade["authoritative"])
        self.assertIsNone(grade["fpts"])

        verified = re.classify_result(
            dict(self.base, tf=1, ff=1, disciplineVerified=True),
            scoring_weights=self.weights)
        grade = re.authoritative_grade(verified)
        self.assertTrue(grade["available"])
        self.assertTrue(grade["authoritative"])
        self.assertEqual(grade["fpts"],
                         verified["scoring"]["authoritativeFpts"])
        self.assertEqual(grade["observationRevision"],
                         verified["observationRevision"])
        self.assertEqual(grade["originalStatus"], "played")
        self.assertEqual(grade["source"], "appearance")
        summary = re.provisional_summary(verified)
        self.assertFalse(summary["authoritative"])
        self.assertTrue(summary["authoritativeGradeEligible"])

    def test_late_corrections_preserve_revisions_and_require_regrade(self):
        prev_record = dict(self.base, tf=1, ff=1, pts=26,
                           knownFrom="2026-12-11T08:00:00+00:00",
                           resultHash="v1")
        curr_record = dict(self.base, tf=1, ff=1, pts=27,
                           fgm=9, fga=18, fg3m=4, fg3a=8, ftm=5,
                           knownFrom="2026-12-12T09:00:00+00:00",
                           resultHash="v2")
        prev = re.classify_result(prev_record, scoring_weights=self.weights)
        curr = re.classify_result(curr_record, scoring_weights=self.weights)
        self.assertEqual(prev["observationRevision"],
                         "2026-12-11T08:00:00+00:00")
        self.assertEqual(curr["observationRevision"],
                         "2026-12-12T09:00:00+00:00")
        transition = re.classify_transition(prev, curr)
        self.assertEqual(transition["transitionKind"],
                         "played_evidence_corrected")
        self.assertTrue(transition["requiresRegrade"])
        self.assertTrue(transition["invalidateAuthoritative"])
        self.assertTrue(transition["appendOnlyHistoryRequired"])
        self.assertTrue(transition["observationRevisionChanged"])
        self.assertTrue(transition["evidenceChanged"])
        self.assertEqual(transition["direction"], "change")
        self.assertEqual(transition["fromObservation"]["knownFrom"],
                         "2026-12-11T08:00:00+00:00")
        self.assertEqual(transition["toObservation"]["knownFrom"],
                         "2026-12-12T09:00:00+00:00")

        # Scorecard-style wrappers for the same observation are unchanged.
        wrapper = {"actual": copy.deepcopy(curr_record),
                   "invalid": False,
                   "knownFrom": "2026-12-12T09:00:00+00:00",
                   "hash": "v2", "date": "2026-12-10"}
        wrapped = re.classify_result(
            wrapper, scoring_weights=self.weights)
        unchanged = re.classify_transition(curr, wrapped)
        self.assertEqual(unchanged["transitionKind"], "unchanged")
        self.assertFalse(unchanged["requiresRegrade"])

        # A revision-only update (same counts) still requires provenance
        # refresh rather than silently reusing stale grading provenance.
        revised = re.classify_result(
            dict(curr_record, knownFrom="2026-12-13T09:00:00+00:00",
                 resultHash="v3"), scoring_weights=self.weights)
        revised_transition = re.classify_transition(curr, revised)
        self.assertTrue(revised_transition["observationRevisionChanged"])
        self.assertTrue(revised_transition["requiresRegrade"])
        self.assertTrue(revised_transition["appendOnlyHistoryRequired"])
        self.assertEqual(revised_transition["direction"], "provenance_only")
        # Appearance-revision archive intervals preserve the knownUntil bound
        # separately from the knownFrom observation revision.
        interval = re.classify_result(
            curr_record, scoring_weights=self.weights,
            known_from="2026-12-11T08:00:00+00:00",
            known_until="2026-12-12T09:00:00+00:00")
        self.assertEqual(interval["observation"]["knownUntil"],
                         "2026-12-12T09:00:00+00:00")
        interval_changed = re.classify_transition(curr, interval)
        self.assertTrue(interval_changed["observationRevisionChanged"])
        self.assertTrue(interval_changed["requiresRegrade"])
        self.assertEqual(interval_changed["direction"], "provenance_only")
        self.assertIsNone(re.authoritative_grade(curr)[
            "observationKnownUntil"])
        self.assertEqual(re.authoritative_grade(interval)[
            "observationKnownUntil"], "2026-12-12T09:00:00+00:00")

    def test_late_correction_retained_and_expired_input_paths_agree(self):
        # Retained path: scorecard keeps draws/weights and exact final wrapper.
        # Expired path: draws are gone but the same final wrapper is still
        # classified; A17b must regrade only when distribution evidence is
        # retained and otherwise mark the correction unavailable while keeping
        # the prior append-only audit record. Both paths share this classifier
        # result and require regrade with the same observation provenance.
        record_v1 = dict(self.base, tf=1, ff=1, pts=26,
                         knownFrom="2026-12-11T08:00:00+00:00",
                         resultHash="retained-expired-v1")
        record_v2 = dict(self.base, tf=1, ff=1, pts=27,
                         fgm=9, fga=18, fg3m=4, fg3a=8, ftm=5,
                         knownFrom="2026-12-12T09:00:00+00:00",
                         resultHash="retained-expired-v2")

        def wrapper(record, revision, digest):
            return {"actual": copy.deepcopy(record), "invalid": False,
                    "knownFrom": revision, "hash": digest,
                    "date": record["date"]}

        retained_v1 = re.classify_result(
            wrapper(record_v1, record_v1["knownFrom"], "wrapper-v1"),
            scoring_weights=self.weights)
        retained_v2 = re.classify_result(
            wrapper(record_v2, record_v2["knownFrom"], "wrapper-v2"),
            scoring_weights=self.weights)
        expired_v1 = re.classify_result(
            wrapper(record_v1, record_v1["knownFrom"], "wrapper-v1"),
            scoring_weights=self.weights)
        expired_v2 = re.classify_result(
            wrapper(record_v2, record_v2["knownFrom"], "wrapper-v2"),
            scoring_weights=self.weights)

        # The classifier never mutates a previous classification, so prior
        # grades/summaries remain auditable on both paths.
        expired_v1_before = copy.deepcopy(expired_v1)
        retained_transition = re.classify_transition(
            retained_v1, retained_v2)
        expired_transition = re.classify_transition(
            expired_v1, expired_v2)
        for transition in (retained_transition, expired_transition):
            self.assertEqual(transition["transitionKind"],
                             "played_evidence_corrected")
            self.assertTrue(transition["requiresRegrade"])
            self.assertTrue(transition["invalidateAuthoritative"])
            self.assertTrue(transition["appendOnlyHistoryRequired"])
            self.assertTrue(transition["observationRevisionChanged"])
            self.assertTrue(transition["evidenceChanged"])
            self.assertEqual(transition["direction"], "change")
            self.assertEqual(
                transition["fromObservation"]["knownFrom"],
                "2026-12-11T08:00:00+00:00")
            self.assertEqual(
                transition["toObservation"]["knownFrom"],
                "2026-12-12T09:00:00+00:00")
        self.assertEqual(expired_v1, expired_v1_before)
        self.assertNotEqual(retained_v1["scoring"]["computedFpts"],
                            retained_v2["scoring"]["computedFpts"])
        self.assertEqual(retained_v1["observation"]["hash"], "wrapper-v1")
        self.assertEqual(expired_v2["observation"]["hash"], "wrapper-v2")
        self.assertEqual(retained_transition["fromAuthoritativeFpts"],
                         expired_transition["fromAuthoritativeFpts"])
        self.assertEqual(retained_transition["toAuthoritativeFpts"],
                         expired_transition["toAuthoritativeFpts"])
        self.assertEqual(retained_v1["scoring"]["computedFpts"],
                         expired_v1["scoring"]["computedFpts"])

        # If an expired revision also lost its compact scoring settings, the
        # same final wrapper remains a required correction/regrade but cannot
        # produce an authoritative score; prior append-only history is kept.
        expired_no_weights_v1 = re.classify_result(
            wrapper(record_v1, record_v1["knownFrom"], "wrapper-v1"),
            scoring_weights=None)
        expired_no_weights_v2 = re.classify_result(
            wrapper(record_v2, record_v2["knownFrom"], "wrapper-v2"),
            scoring_weights=None)
        self.assertEqual(expired_no_weights_v1["resultState"],
                         "verified_played")
        self.assertEqual(
            expired_no_weights_v1["grade"]["availability"],
            "unavailable_scoring_evidence")
        self.assertEqual(expired_no_weights_v1["scoring"]["reason"],
                         "SCORING_CONFIG_MISSING")
        no_weights_transition = re.classify_transition(
            expired_no_weights_v1, expired_no_weights_v2)
        self.assertTrue(no_weights_transition["requiresRegrade"])
        self.assertTrue(no_weights_transition["appendOnlyHistoryRequired"])
        self.assertFalse(no_weights_transition[
            "toAuthoritativeEligible"])
        self.assertFalse(re.authoritative_grade(
            expired_no_weights_v2)["available"])

    def test_scorecard_and_ml_wrapper_shapes_are_supported(self):
        wrapper = {"actual": copy.deepcopy(self.base), "invalid": False,
                   "knownFrom": "2026-12-11T11:00:00+00:00",
                   "hash": "wrapper-hash", "date": "2026-12-10"}
        result = re.classify_result(wrapper, scoring_weights=self.weights)
        self.assertEqual(result["resultState"], "verified_played")
        self.assertEqual(result["observationRevision"],
                         "2026-12-11T11:00:00+00:00")
        self.assertEqual(result["observation"]["hash"], "wrapper-hash")
        self.assertEqual(result["observation"]["date"], "2026-12-10")
        self.assertEqual(set(result["observation"]),
                         set(self.fixture["schema"]["observationKeys"]))

        outcome = {
            "gameId": "fixture-game", "playerId": "fixture-player",
            "targetDate": "2026-12-10", "status": "played",
            "playedVerified": True, "minutes": 32.5,
            "disciplineVerified": False,
            "source": "current_appearances_final_rows_grading_only",
            "revisionKnownFrom": "2026-12-11T12:00:00+00:00",
            "boxScore": {key: self.base[key] for key in model.COUNTS},
        }
        result = re.classify_result(outcome, scoring_weights=self.weights)
        self.assertEqual(result["resultState"], "verified_played")
        self.assertEqual(result["scoring"]["status"],
                         "provisional_unverified_discipline")
        self.assertEqual(result["source"],
                         "current_appearances_final_rows_grading_only")
        self.assertEqual(result["observationRevision"],
                         "2026-12-11T12:00:00+00:00")
        self.assertEqual(result["observation"]["game"], "fixture-game")
        self.assertEqual(result["observation"]["player"], "fixture-player")
        # ML outcome records without box counts for DNP stay excluded, not
        # scored as zero.
        dnp_outcome = {
            "gameId": "fixture-game", "playerId": "fixture-player",
            "targetDate": "2026-12-10", "status": "dnp",
            "playedVerified": False, "minutes": None, "boxScore": None,
            "source": "current_appearances_final_rows_grading_only",
        }
        result = re.classify_result(dnp_outcome, scoring_weights=self.weights)
        self.assertEqual(result["resultState"], "verified_dnp")
        self.assertIsNone(result["scoring"]["provisionalFpts"])


class IngestionSeamTests(unittest.TestCase):
    def setUp(self):
        self.fixture = re.load_fixture()
        self.weights = self.fixture["scoringConfigs"][
            "selected_real_sleeper"]["weights"]
        self.zero_weights = self.fixture["scoringConfigs"][
            "selected_zero_discipline"]["weights"]

    def test_final_box_records_use_shared_status_mapping_seam(self):
        stats = {
            "minutes": "PT31M18.00S", "points": 17,
            "fieldGoalsMade": 6, "fieldGoalsAttempted": 11,
            "threePointersMade": 1, "threePointersAttempted": 3,
            "freeThrowsMade": 4, "freeThrowsAttempted": 4,
            "reboundsOffensive": 1, "reboundsDefensive": 2,
            "assists": 5, "steals": 2, "blocks": 0, "turnovers": 1,
            "foulsPersonal": 2,
        }
        payload = {
            "game": {
                "gameId": "fixture-final-game", "gameStatus": 3,
                "homeTeam": {"teamId": "1", "players": [
                    {"personId": "2", "played": "1", "starter": "1",
                     "statistics": stats}]},
                "awayTeam": {"teamId": "3", "players": [
                    {"personId": "4", "played": "0",
                     "notPlayingDescription": "Coach's Decision"}]},
            }
        }
        rows = sources.final_box_records(
            payload, {"id": "fixture-final-game", "date": "2026-12-03"})
        played, dnp = rows
        self.assertEqual(played["status"], "played")
        self.assertEqual(played["statusSource"], "nba_final_box")
        self.assertEqual(played["statusRaw"], "1")
        self.assertTrue(played["statusDocumented"])
        self.assertEqual(dnp["status"], "dnp")
        self.assertEqual(dnp["statusRaw"], "0")
        self.assertTrue(dnp["statusDocumented"])
        self.assertEqual(dnp["reason"], "Coach's Decision")
        # Official final rows have disciplineVerified=False, so selected
        # weights make the played row provisional while DNP is excluded.
        played_class = re.classify_result(played, scoring_weights=self.weights)
        self.assertEqual(played_class["resultState"], "verified_played")
        self.assertEqual(played_class["scoring"]["status"],
                         "provisional_unverified_discipline")
        self.assertEqual(played_class["originalStatus"], "1")
        self.assertEqual(played_class["source"], "nba_final_box")
        self.assertTrue(played_class["observation"]["date"])
        zero_played = re.classify_result(
            played, scoring_weights=self.zero_weights)
        self.assertEqual(zero_played["grade"]["availability"], "authoritative")
        dnp_class = re.classify_result(dnp, scoring_weights=self.weights)
        self.assertEqual(dnp_class["resultState"], "verified_dnp")
        self.assertEqual(dnp_class["originalStatus"], "0")
        self.assertEqual(dnp_class["source"], "nba_final_box")
        self.assertTrue(dnp_class["status"]["documentedNonappearance"])

    def test_final_box_records_reject_unrecognized_played_flag(self):
        payload = {
            "game": {
                "gameId": "fixture-final-game", "gameStatus": 3,
                "homeTeam": {"teamId": "1", "players": [
                    {"personId": "2", "played": "unknown",
                     "statistics": {}}]},
                "awayTeam": {"teamId": "3", "players": []},
            }
        }
        with self.assertRaises(ValueError):
            sources.final_box_records(
                payload, {"id": "fixture-final-game",
                          "date": "2026-12-03"})

    def test_legacy_appearance_status_compatibility(self):
        base = next(
            case["record"] for case in self.fixture["cases"]
            if case["caseId"] == "late_correction_v1")
        self.assertEqual(re.legacy_appearance_status(base), "played")
        self.assertEqual(re.legacy_appearance_status(
            {"status": "dnp", "min": 0}), "dnp")
        for record in ({"status": "", "min": 0},
                       {"status": "unrecognized", "min": 0},
                       {"status": "played", "min": 0},
                       {"status": "dnp", "min": 10},
                       {"status": "unknown", "min": "bad"},
                       {"status": "played", "min": 10}):
            with self.subTest(record=record):
                self.assertEqual(
                    re.legacy_appearance_status(record), "unknown")


if __name__ == "__main__":
    unittest.main()
