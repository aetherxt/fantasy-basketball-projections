"""C10a target-label timing, evidence classification and source-count tests."""
from __future__ import annotations

import copy
import json
import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np

from . import calibration, replay_origin, service, sources
from .context import TeamHistory
from .model import score, scoring_version
from .test_replay_origin import (
    STANDARD_WEIGHTS, build_refresh_fixture, make_row, team_fixture_rows,
)


def _fixture(n=20, *, start=date(2026, 10, 1), daily=False, known=True,
             player="p0", discipline=None):
    rows = []
    team_rows = []
    for index in range(n):
        day = (start + timedelta(days=index * (1 if daily else 2)))
        game = f"g{index}"
        row = make_row(day.isoformat(), game=game, player=player,
                       team="DEN", opponent="LAL")
        if known:
            row["_known_from"] = (
                (day + timedelta(days=1)).isoformat() + "T05:00:00+00:00")
        if discipline is not None:
            row["disciplineVerified"] = discipline
        rows.append(row)
        team_rows.extend(team_fixture_rows(game, day.isoformat()))
    return {"p0": rows}, TeamHistory(team_rows), rows


def _fit_fixture(days=45, players=10, *, known=True):
    start = date(2026, 9, 1)
    histories = {f"p{i}": [] for i in range(players)}
    team_rows = []
    for day_index in range(days):
        day = start + timedelta(days=day_index)
        game = f"g{day_index}"
        team_rows.extend(team_fixture_rows(game, day.isoformat()))
        for player_index, pid in enumerate(histories):
            row = make_row(
                day.isoformat(), game=game, player=pid, team="DEN",
                opponent="LAL", fgm=6 + (player_index % 3), fga=15)
            if known:
                row["_known_from"] = (
                    (day + timedelta(days=1)).isoformat()
                    + "T05:00:00+00:00")
            histories[pid].append(row)
    return histories, TeamHistory(team_rows)


def _target_opportunities(start=date(2026, 10, 1), n=20, players=("p0",),
                          min_index=14, *, daily=False):
    opportunities = []
    for index in range(min_index, n):
        day = (start + timedelta(days=index * (1 if daily else 2))).isoformat()
        for pid in players:
            opportunities.append({
                "caseId": f"{day}|{pid}|g{index}",
                "gameId": f"g{index}", "playerId": pid, "targetDate": day,
                "predictionOrigin": day + "T12:00:00+00:00",
                "team": "DEN", "opponent": "LAL",
                "home": "DEN", "away": "LAL",
                "tipoff": day + "T23:00:00+00:00",
                "opportunitySource": "pregame_origin_schedule_roster_revision",
                "opportunityEvidence": {
                    "revisionId": f"schedule-{index}",
                    "availableAt": day + "T10:00:00+00:00",
                },
                "fixedPregame": True, "authoritative": True,
                "diagnosticOnly": False, "approximationLabels": [],
            })
    return opportunities


class TargetLabelTimingTest(unittest.TestCase):
    def test_reproduces_20_game_fixture_six_dated_targets_and_legacy_diagnostics(self):
        through = "2026-11-08"
        legacy_histories, legacy_team, _ = _fixture(20, known=False)
        legacy_cases = calibration.replay_cases(
            legacy_histories, legacy_team, STANDARD_WEIGHTS, through,
            max_cases=20, production=False)
        self.assertEqual(len(legacy_cases), 6)
        self.assertTrue(all(
            case.provenance["labelStatus"] == "legacy_diagnostic"
            and case.provenance["targetLabel"]["authoritative"] is False
            and "LEGACY_BLANK_KNOWN_FROM"
            in case.provenance["targetLabel"]["approximationLabels"]
            for case in legacy_cases))

        histories, team_history, rows = _fixture(20, known=True)
        cutoff = "2026-11-09T12:00:00+00:00"
        report = calibration.replay_cases_report(
            histories, team_history, STANDARD_WEIGHTS, through,
            max_cases=20, production=False,
            fit_information_cutoff=cutoff)
        self.assertEqual(
            report["counts"]["authoritative"], 6)
        self.assertEqual(
            report["counts"]["legacy_diagnostic"], 0)
        self.assertEqual(len(report["authoritativeCases"]), 6)
        self.assertEqual(
            [case.day for case in report["authoritativeCases"]],
            ["2026-10-29", "2026-10-31", "2026-11-02",
             "2026-11-04", "2026-11-06", "2026-11-08"])
        self.assertEqual(report["sourceCounts"]["rows"], 20)
        for case, row in zip(report["authoritativeCases"], rows[14:]):
            label = case.label
            self.assertEqual(label["labelStatus"], "authoritative")
            self.assertTrue(label["authoritative"])
            self.assertEqual(label["predictionOrigin"],
                             case.day + "T12:00:00+00:00")
            self.assertEqual(label["labelAvailableAt"], row["_known_from"])
            self.assertEqual(label["fitInformationCutoff"], cutoff)
            self.assertEqual(label["scoringVersion"],
                             scoring_version(STANDARD_WEIGHTS))
            self.assertTrue(label["labelRevisionId"])
            self.assertTrue(label["labelRevisionHash"])
            self.assertAlmostEqual(
                case.actual, score(row, STANDARD_WEIGHTS), places=6)
            self.assertEqual(case.provenance["labelStatus"], "authoritative")
            self.assertEqual(case.provenance["fitInformationCutoff"], cutoff)
            self.assertEqual(
                case.provenance["opportunitySource"],
                "legacy_outcome_row_retrospective")
        cases = calibration.replay_cases(
            histories, team_history, STANDARD_WEIGHTS, through,
            max_cases=20, production=False,
            fit_information_cutoff=cutoff)
        self.assertEqual(len(cases), 6)
        self.assertEqual(len(cases.authoritativeCases), 6)
        self.assertEqual(cases.counts["authoritative"], 6)

        # A prior row observed only after the target prediction origin never
        # enters its profile; mutating that future row's box score cannot change
        # any returned distribution.
        future_a = copy.deepcopy(rows)
        future_b = copy.deepcopy(rows)
        future_a[12]["_known_from"] = "2026-11-15T05:00:00+00:00"
        future_b[12]["_known_from"] = "2026-11-15T05:00:00+00:00"
        future_a[12].update({"fgm": 0, "fga": 1, "pts": 0})
        future_b[12].update({
            "fgm": 15, "fga": 30, "fg3m": 6, "fg3a": 12,
            "pts": 40, "ast": 12, "reb": 15,
        })
        report_a = calibration.replay_cases_report(
            {"p0": future_a}, team_history, STANDARD_WEIGHTS, through,
            max_cases=20, production=False,
            fit_information_cutoff=cutoff)
        report_b = calibration.replay_cases_report(
            {"p0": future_b}, team_history, STANDARD_WEIGHTS, through,
            max_cases=20, production=False,
            fit_information_cutoff=cutoff)
        self.assertEqual(
            [case.day for case in report_a["authoritativeCases"]],
            [case.day for case in report_b["authoritativeCases"]])
        self.assertTrue(report_a["authoritativeCases"])
        for left, right in zip(
                report_a["authoritativeCases"],
                report_b["authoritativeCases"]):
            self.assertEqual(list(left.base), list(right.base))
        self.assertGreater(
            report_a["sourceCounts"]["priorSlices"]["futureKnownRowsExcluded"],
            0)

    def test_label_and_feature_cutoff_equality_and_future_exclusion(self):
        histories, team_history, rows = _fixture(20, known=True)
        cutoff = "2026-11-09T12:00:00+00:00"
        equal_rows = copy.deepcopy(rows)
        equal_rows[-1]["_known_from"] = cutoff
        equal = calibration.replay_cases_report(
            {"p0": equal_rows}, team_history, STANDARD_WEIGHTS,
            "2026-11-08", max_cases=20, production=False,
            fit_information_cutoff=cutoff)
        self.assertEqual(equal["counts"]["authoritative"], 6)
        self.assertEqual(equal["counts"]["futureAfterFitCutoff"], 0)
        after_rows = copy.deepcopy(rows)
        after_rows[-1]["_known_from"] = "2026-11-09T12:00:00.000001+00:00"
        after = calibration.replay_cases_report(
            {"p0": after_rows}, team_history, STANDARD_WEIGHTS,
            "2026-11-08", max_cases=20, production=False,
            fit_information_cutoff=cutoff)
        self.assertEqual(after["counts"]["authoritative"], 5)
        self.assertEqual(after["counts"]["futureAfterFitCutoff"], 1)
        self.assertIn("future_after_fit_cutoff",
                      after["labelEligibilityCounts"])
        self.assertEqual(len(after["unavailableLabels"]), 1)
        self.assertEqual(
            after["unavailableLabels"][0]["reasons"],
            ["LABEL_KNOWN_AFTER_FIT_CUTOFF"])

        # Feature cutoff equality: a prior row known exactly at the target
        # prediction origin is eligible; one microsecond later is excluded.
        feature_histories, feature_team, feature_rows = _fixture(15)
        origin = "2026-10-29T12:00:00+00:00"
        exact_rows = copy.deepcopy(feature_rows)
        exact_rows[-2]["_known_from"] = origin
        exact = calibration.replay_cases_report(
            {"p0": exact_rows}, feature_team, STANDARD_WEIGHTS,
            "2026-10-29", max_cases=20, production=False,
            fit_information_cutoff=cutoff)
        self.assertEqual(exact["counts"]["authoritative"], 1)
        later_rows = copy.deepcopy(feature_rows)
        later_rows[-2]["_known_from"] = "2026-10-29T12:00:00.000001+00:00"
        later = calibration.replay_cases_report(
            {"p0": later_rows}, feature_team, STANDARD_WEIGHTS,
            "2026-10-29", max_cases=20, production=False,
            fit_information_cutoff=cutoff)
        self.assertEqual(later["counts"]["authoritative"], 0)
        self.assertEqual(later["counts"]["priorInsufficient"], 1)

    def test_target_correction_retains_earlier_revision_and_resolves_dnp_unknown(self):
        histories, team_history, rows = _fixture(20, known=True)
        through = "2026-11-08"
        earlier = copy.deepcopy(rows[-1])
        later = copy.deepcopy(rows[-1])
        # Complete box evidence must satisfy pts == 2*fgm + fg3m + ftm:
        # 2*14 + 2 + 3 = 33.  An inconsistent correction is corrupt evidence
        # under D33 and never becomes an authoritative label.
        later["pts"] = 33
        later["fgm"] = 14
        later["fga"] = 25
        later["_known_from"] = "2026-11-10T10:00:00+00:00"
        later["_known_until"] = None
        earlier["_known_from"] = "2026-11-09T05:00:00+00:00"
        earlier["_known_until"] = "2026-11-10T10:00:00+00:00"
        revised = copy.deepcopy(rows[:-1]) + [earlier, later]
        # Fit cutoff before the correction: the earlier actual revision wins.
        before = calibration.replay_cases_report(
            {"p0": revised}, team_history, STANDARD_WEIGHTS, through,
            max_cases=20, production=False,
            fit_information_cutoff="2026-11-09T12:00:00+00:00")
        self.assertEqual(before["counts"]["authoritative"], 6)
        last = before["authoritativeCases"][-1]
        self.assertAlmostEqual(
            last.actual, score(earlier, STANDARD_WEIGHTS), places=6)
        self.assertTrue(
            last.label["revisionResolution"]["laterCorrectionExcluded"])
        self.assertTrue(
            last.label["revisionResolution"]["preservesEarlierRevision"])
        self.assertEqual(
            last.label["labelRevisionId"],
            calibration._descriptor_from_row(earlier)["revisionId"])
        # Fit cutoff after the correction: the corrected revision is used.
        after = calibration.replay_cases_report(
            {"p0": revised}, team_history, STANDARD_WEIGHTS, through,
            max_cases=20, production=False,
            fit_information_cutoff="2026-11-10T12:00:00+00:00")
        last_after = after["authoritativeCases"][-1]
        self.assertAlmostEqual(
            last_after.actual, score(later, STANDARD_WEIGHTS), places=6)
        self.assertFalse(
            last_after.label["revisionResolution"]["laterCorrectionExcluded"])

        # Corrected DNP known by the cutoff is excluded, not scored as zero.
        dnp_later = copy.deepcopy(later)
        dnp_later.update({
            "status": "dnp", "min": 0, "pts": 0, "fgm": 0, "fga": 0,
            "fg3m": 0, "fg3a": 0, "ftm": 0, "fta": 0, "oreb": 0,
            "dreb": 0, "ast": 0, "stl": 0, "blk": 0, "tov": 0, "pf": 0,
        })
        dnp_revised = copy.deepcopy(rows[:-1]) + [earlier, dnp_later]
        dnp = calibration.replay_cases_report(
            {"p0": dnp_revised}, team_history, STANDARD_WEIGHTS, through,
            max_cases=20, production=False,
            fit_information_cutoff="2026-11-10T12:00:00+00:00")
        self.assertEqual(dnp["counts"]["authoritative"], 5)
        self.assertEqual(dnp["counts"]["excluded_nonappearance"], 1)
        self.assertEqual(
            dnp["excludedLabels"][0]["labelStatus"],
            "excluded_nonappearance")
        dnp_after = calibration.replay_cases_report(
            {"p0": dnp_revised}, team_history, STANDARD_WEIGHTS, through,
            max_cases=20, production=False,
            fit_information_cutoff="2026-11-09T12:00:00+00:00")
        self.assertEqual(dnp_after["counts"]["authoritative"], 6)
        self.assertAlmostEqual(
            dnp_after["authoritativeCases"][-1].actual,
            score(earlier, STANDARD_WEIGHTS), places=6)

        # Corrected unknown status known by the cutoff remains pending.
        unknown_later = copy.deepcopy(later)
        unknown_later["status"] = "unknown"
        unknown_revised = copy.deepcopy(rows[:-1]) + [earlier, unknown_later]
        unknown = calibration.replay_cases_report(
            {"p0": unknown_revised}, team_history, STANDARD_WEIGHTS, through,
            max_cases=20, production=False,
            fit_information_cutoff="2026-11-10T12:00:00+00:00")
        self.assertEqual(unknown["counts"]["authoritative"], 5)
        self.assertEqual(unknown["counts"]["pending"], 1)
        self.assertEqual(
            unknown["pendingLabels"][0]["labelStatus"], "pending")

        # Expired earlier revision is explicitly unavailable.
        expired_rows = copy.deepcopy(rows[:-1]) + [{
            **rows[-1],
            "_known_from": "2026-11-09T05:00:00+00:00",
            "_known_until": "2026-11-09T06:00:00+00:00",
        }]
        expired = calibration.replay_cases_report(
            {"p0": expired_rows}, team_history, STANDARD_WEIGHTS, through,
            max_cases=20, production=False,
            fit_information_cutoff="2026-11-09T12:00:00+00:00")
        self.assertEqual(expired["counts"]["authoritative"], 5)
        self.assertEqual(expired["counts"]["expiredRevisionUnavailable"], 1)
        self.assertEqual(
            expired["labelEligibilityCounts"]["unavailable_expired_revision"],
            1)


class TargetLabelEvidenceTest(unittest.TestCase):
    def test_missing_discipline_is_provisional_diagnostic_only(self):
        weights = {**STANDARD_WEIGHTS, "tf": -0.5, "ff": -1.0}
        through = "2026-11-08"
        cutoff = "2026-11-09T12:00:00+00:00"
        histories, team_history, rows = _fixture(
            20, known=False, discipline=False)
        report = calibration.replay_cases_report(
            histories, team_history, weights, through, max_cases=20,
            production=False, fit_information_cutoff=cutoff)
        self.assertEqual(report["counts"]["authoritative"], 0)
        self.assertEqual(report["counts"]["provisional"], 6)
        self.assertEqual(len(report["provisionalLabels"]), 6)
        self.assertTrue(all(
            label["labelStatus"] == "provisional"
            and label["provisional"] and not label["authoritative"]
            and label["labelValue"] is None
            and "PROVISIONAL_UNVERIFIED_DISCIPLINE_SCORING"
            in label["approximationLabels"]
            for label in report["provisionalLabels"]))
        # The six old provisional cases are not returned as usable cases.
        cases = calibration.replay_cases(
            histories, team_history, weights, through, max_cases=20,
            production=False, fit_information_cutoff=cutoff)
        self.assertEqual(len(cases), 0)
        diagnostics = {}
        fitted = calibration.fit_release(
            histories, team_history, weights, through, production=False,
            fit_information_cutoff=cutoff, diagnostics=diagnostics)
        self.assertIsNone(fitted)
        self.assertEqual(diagnostics["fitStatus"],
                         "UNAVAILABLE_NO_AUTHORITATIVE_VERIFIED_LABELS")
        self.assertEqual(diagnostics["counts"]["authoritative"], 0)
        self.assertEqual(diagnostics["counts"]["provisional"], 6)
        self.assertEqual(diagnostics["provisionalLabelsExcluded"], 6)
        self.assertTrue(diagnostics["releasedFallbackRetained"])

        # Verified discipline makes the same targets authoritative.
        verified_histories, verified_team, _ = _fixture(
            20, known=True, discipline=True)
        verified = calibration.replay_cases_report(
            verified_histories, verified_team, weights, through,
            max_cases=20, production=False,
            fit_information_cutoff=cutoff)
        self.assertEqual(verified["counts"]["authoritative"], 6)
        self.assertEqual(verified["counts"]["provisional"], 0)

        # Missing required discipline fields remain pending, not provisional.
        missing_histories, missing_team, missing_rows = _fixture(
            20, known=True, discipline=True)
        for row in missing_rows:
            row.pop("tf", None)
            row.pop("ff", None)
        missing = calibration.replay_cases_report(
            missing_histories, missing_team, weights, through,
            max_cases=20, production=False,
            fit_information_cutoff=cutoff)
        self.assertEqual(missing["counts"]["authoritative"], 0)
        self.assertEqual(missing["counts"]["pending"], 6)
        self.assertTrue(all(
            "tf" in label["missingInputs"]
            and "ff" in label["missingInputs"]
            for label in missing["pendingLabels"]))

    def test_zero_discipline_weights_and_multiple_scoring_versions(self):
        through = "2026-11-08"
        cutoff = "2026-11-09T12:00:00+00:00"
        zero_weights = {**STANDARD_WEIGHTS, "tf": 0.0, "ff": 0.0}
        histories, team_history, rows = _fixture(
            20, known=True, discipline=False)
        zero = calibration.replay_cases_report(
            histories, team_history, zero_weights, through,
            max_cases=20, production=False,
            fit_information_cutoff=cutoff)
        self.assertEqual(zero["counts"]["authoritative"], 6)
        self.assertFalse(
            zero["authoritativeCases"][0].label["disciplineRequired"])
        self.assertNotEqual(
            scoring_version(zero_weights),
            scoring_version(STANDARD_WEIGHTS))

        standard = calibration.replay_cases_report(
            histories, team_history, STANDARD_WEIGHTS, through,
            max_cases=20, production=False,
            fit_information_cutoff=cutoff)
        bonus_weights = {
            **STANDARD_WEIGHTS, "tf": -0.5, "ff": -1.0,
            "bonus_pt_40p": 3.0,
        }
        bonus_histories, bonus_team, bonus_rows = _fixture(
            20, known=True, discipline=True)

        def _apply_bonus_line(row):
            # C18 integration: keep reconciled quarter cells consistent with
            # the mutated whole-line box counts so both cohorts build the same
            # validated donors and differ only in scoring-evidence discipline.
            row.update({
                "pts": 41, "fgm": 14, "fga": 25, "fg3m": 4, "fg3a": 8,
                "ftm": 9, "fta": 10,
            })
            if row.get("quarter"):
                row["quarter"][3]["attempts"] = [17, 8, 10]
                row["quarter"][3]["makes"] = [10, 4, 9]

        for row in bonus_rows:
            _apply_bonus_line(row)
        bonus = calibration.replay_cases_report(
            bonus_histories, bonus_team, bonus_weights, through,
            max_cases=20, production=False,
            fit_information_cutoff=cutoff)
        self.assertEqual(bonus["counts"]["authoritative"], 6)
        self.assertNotEqual(
            bonus["authoritativeCases"][0].label["scoringVersion"],
            standard["authoritativeCases"][0].label["scoringVersion"])
        self.assertAlmostEqual(
            bonus["authoritativeCases"][-1].actual,
            score(bonus_rows[-1], bonus_weights), places=6)
        self.assertIn(
            "pts", bonus["authoritativeCases"][0].label[
                "evidence"]["requiredInputs"])
        self.assertTrue(
            bonus["authoritativeCases"][0].label["disciplineRequired"])
        self.assertAlmostEqual(
            bonus["authoritativeCases"][-1].actual,
            score(bonus_rows[-1], bonus_weights), places=6)
        self.assertNotAlmostEqual(
            score(bonus_rows[-1], bonus_weights),
            score(bonus_rows[-1], STANDARD_WEIGHTS), places=6)

        # Verified posted total evidence with matching scoring version is used.
        posted_histories, posted_team, posted_rows = _fixture(
            20, known=True, discipline=True)
        scoring = {str(key): float(value) for key, value in
                   bonus_weights.items()}
        posted_rows[-1].update({
            "postedTotal": 88.5,
            "postedScoringVersion": scoring_version(scoring),
            "postedTotalVerified": True,
        })
        posted = calibration.replay_cases_report(
            posted_histories, posted_team, bonus_weights, through,
            max_cases=20, production=False,
            fit_information_cutoff=cutoff)
        posted_last = posted["authoritativeCases"][-1]
        self.assertAlmostEqual(posted_last.actual, 88.5, places=6)
        self.assertEqual(
            posted_last.label["authoritativeFpts"], 88.5)
        self.assertTrue(
            posted_last.label["postedTotalEvidence"]["authoritativeUsable"])

        # Historical box counts remain valid forecast inputs even when earlier
        # rows are provisional under scoring; only target labels are filtered.
        mixed_histories, mixed_team, mixed_rows = _fixture(
            20, known=True, discipline=True)
        for row in mixed_rows:
            _apply_bonus_line(row)
        for row in mixed_rows[:14]:
            row["disciplineVerified"] = False
        mixed = calibration.replay_cases_report(
            mixed_histories, mixed_team, bonus_weights, through,
            max_cases=20, production=False,
            fit_information_cutoff=cutoff)
        self.assertEqual(mixed["counts"]["authoritative"], 6)
        for left, right in zip(
                bonus["authoritativeCases"], mixed["authoritativeCases"]):
            self.assertEqual(list(left.base), list(right.base))

    def test_legacy_blank_diagnostics_and_authoritative_fit_metadata(self):
        through = "2026-10-15"
        cutoff = "2026-10-17T12:00:00+00:00"
        legacy_histories, legacy_team = _fit_fixture(45, 10, known=False)
        legacy_report = calibration.replay_cases_report(
            legacy_histories, legacy_team, STANDARD_WEIGHTS, through,
            production=False, fit_information_cutoff=cutoff)
        self.assertEqual(legacy_report["counts"]["authoritative"], 0)
        self.assertEqual(
            legacy_report["counts"]["legacy_diagnostic"], 310)
        legacy_case = legacy_report["legacyDiagnosticCases"][0]
        self.assertEqual(legacy_case.label["labelStatus"],
                         "legacy_diagnostic")
        self.assertFalse(legacy_case.label["authoritative"])
        self.assertIn("LEGACY_BLANK_KNOWN_FROM",
                      legacy_case.label["approximationLabels"])
        explicit = {}
        fitted = calibration.fit_release(
            legacy_histories, legacy_team, STANDARD_WEIGHTS, through,
            production=False, fit_information_cutoff=cutoff,
            diagnostics=explicit)
        self.assertIsNone(fitted)
        self.assertEqual(explicit["counts"]["authoritative"], 0)
        self.assertEqual(explicit["counts"]["legacy_diagnostic"], 310)
        self.assertTrue(explicit["releasedFallbackRetained"])

        legacy_diag = {}
        legacy_fit = calibration.fit_release(
            legacy_histories, legacy_team, STANDARD_WEIGHTS, through,
            production=False, diagnostics=legacy_diag)
        self.assertIsNotNone(legacy_fit)
        metadata = legacy_fit["fitMetadata"]
        self.assertEqual(metadata["fitStatus"],
                         "diagnostic_date_only_cutoff")
        self.assertFalse(metadata["authoritativeFitEligible"])
        self.assertTrue(metadata["diagnosticOnly"])
        self.assertTrue(metadata["fitInformationCutoffDateOnly"])
        self.assertEqual(metadata["authoritativeFitLabelsUsed"], 0)
        self.assertEqual(metadata["legacyDiagnosticLabelsUsed"], 310)
        self.assertIn("LEGACY_DATE_ONLY_FIT_CUTOFF",
                      metadata["approximationLabels"])
        self.assertEqual(legacy_diag["fitStatus"],
                         "diagnostic_date_only_cutoff")
        json.dumps(metadata)
        json.dumps(legacy_diag)

        dated_histories, dated_team = _fit_fixture(45, 10, known=True)
        diagnostics = {}
        fitted = calibration.fit_release(
            dated_histories, dated_team, STANDARD_WEIGHTS, through,
            production=False, fit_information_cutoff=cutoff,
            diagnostics=diagnostics)
        self.assertIsNotNone(fitted)
        metadata = fitted["fitMetadata"]
        self.assertEqual(metadata["version"], calibration.FIT_METADATA_VERSION)
        self.assertEqual(metadata["fitStatus"], "fit_authoritative_labels")
        self.assertTrue(metadata["authoritativeFitEligible"])
        self.assertFalse(metadata["diagnosticOnly"])
        self.assertEqual(metadata["fitInformationCutoff"], cutoff)
        self.assertEqual(metadata["authoritativeFitLabelsUsed"], 310)
        self.assertEqual(metadata["counts"]["authoritative"], 310)
        self.assertEqual(metadata["sourceCounts"]["rows"], 450)
        # Direct legacy-row opportunities are labelled non-pregame evidence;
        # C10b can replace them with authoritative pregame opportunities.
        self.assertFalse(metadata["originEvidenceAuthoritative"])
        self.assertIn(
            "OPPORTUNITY_FROM_LEGACY_OUTCOME_ROW_RETROSPECTIVE",
            metadata["approximationLabels"])
        self.assertEqual(
            fitted["replayProvenance"]["fitInformationCutoff"], cutoff)
        self.assertEqual(
            fitted["replayProvenance"]["labelContractVersion"],
            calibration.CASE_LABEL_CONTRACT_VERSION)
        json.dumps(fitted["fitMetadata"])
        json.dumps(diagnostics)

        # C10b pregame opportunity seam: fixed opportunities make origin
        # evidence authoritative and leave prediction context unchanged.
        opportunities = []
        for pid, rows in dated_histories.items():
            for index in range(14, len(rows)):
                day = rows[index]["date"]
                opportunities.append({
                    "caseId": f"{day}|{pid}|g{index}",
                    "gameId": f"g{index}", "playerId": pid,
                    "targetDate": day,
                    "predictionOrigin": day + "T12:00:00+00:00",
                    "team": "DEN", "opponent": "LAL",
                    "home": "DEN", "away": "LAL",
                    "tipoff": day + "T23:00:00+00:00",
                    "opportunitySource": (
                        "pregame_origin_schedule_roster_revision"),
                    "fixedPregame": True, "authoritative": True,
                    "diagnosticOnly": False, "approximationLabels": [],
                })
        origin_diag = {}
        origin_fit = calibration.fit_release(
            dated_histories, dated_team, STANDARD_WEIGHTS, through,
            production=False, fit_information_cutoff=cutoff,
            opportunities=opportunities, diagnostics=origin_diag)
        self.assertIsNotNone(origin_fit)
        self.assertTrue(
            origin_fit["fitMetadata"]["originEvidenceAuthoritative"])
        self.assertEqual(
            origin_fit["fitMetadata"]["approximationLabels"], [])
        self.assertEqual(
            origin_fit["fitMetadata"]["originEvidenceCounts"][
                "pregame_origin_schedule_roster_revision"], 310)
        self.assertTrue(origin_diag["originEvidenceAuthoritative"])


class TargetLabelRevisionSourceTest(unittest.TestCase):
    def _seed_db(self, path):
        db = service.connect(path)
        start = date(2026, 10, 1)
        rows = []
        for index in range(20):
            day = start + timedelta(days=index * 2)
            row = make_row(day.isoformat(), game=f"g{index}", player="p0",
                           team="DEN", opponent="LAL")
            issued = ((day + timedelta(days=1)).isoformat()
                      + "T05:00:00+00:00")
            service._save_appearances(db, [row], issued)
            service._save_team_games(
                db, team_fixture_rows(f"g{index}", day.isoformat()), issued)
            row["_known_from"] = issued
            rows.append(row)
        db.commit()
        return db, rows

    def test_database_revision_correction_completion_and_prefix_counts(self):
        with TemporaryDirectory() as tmp:
            db, rows = self._seed_db(Path(tmp) / "labels.db")
            try:
                team_history = TeamHistory([
                    item for row in rows
                    for item in team_fixture_rows(row["game"], row["date"])])
                through = "2026-11-08"
                before = calibration.replay_cases_report(
                    {"p0": rows}, team_history, STANDARD_WEIGHTS, through,
                    max_cases=20, production=False,
                    fit_information_cutoff="2026-11-09T12:00:00+00:00",
                    label_source=db)
                self.assertEqual(before["counts"]["authoritative"], 6)
                self.assertTrue(all(
                    case.label["completionCheck"]["asOf"] ==
                    "2026-11-09T12:00:00+00:00"
                    for case in before["authoritativeCases"]))

                corrected = dict(rows[-1])
                # Complete box evidence must satisfy pts == 2*fgm + fg3m + ftm.
                corrected.update({"pts": 33, "fgm": 14, "fga": 25})
                service._save_appearances(
                    db, [corrected], "2026-11-10T10:00:00+00:00")
                db.commit()
                earlier = calibration.replay_cases_report(
                    {"p0": rows}, team_history, STANDARD_WEIGHTS, through,
                    max_cases=20, production=False,
                    fit_information_cutoff="2026-11-09T12:00:00+00:00",
                    label_source=db)
                last = earlier["authoritativeCases"][-1]
                self.assertAlmostEqual(
                    last.actual, score(rows[-1], STANDARD_WEIGHTS), places=6)
                self.assertTrue(
                    last.label["revisionResolution"]["laterCorrectionExcluded"])
                self.assertTrue(
                    last.label["revisionResolution"]["preservesEarlierRevision"])
                later = calibration.replay_cases_report(
                    {"p0": rows}, team_history, STANDARD_WEIGHTS, through,
                    max_cases=20, production=False,
                    fit_information_cutoff="2026-11-10T12:00:00+00:00",
                    label_source=db)
                last_later = later["authoritativeCases"][-1]
                self.assertAlmostEqual(
                    last_later.actual, score(corrected, STANDARD_WEIGHTS),
                    places=6)
                self.assertFalse(
                    last_later.label["revisionResolution"][
                        "laterCorrectionExcluded"])

                blocked = calibration.replay_cases_report(
                    {"p0": rows}, team_history, STANDARD_WEIGHTS, through,
                    max_cases=20, production=False,
                    fit_information_cutoff="2026-11-09T12:00:00+00:00",
                    label_source=db,
                    completion_check=lambda game, player, as_of: (
                        {"checked": True, "present": True,
                         "verifiedFinal": False, "blocksScoring": True,
                         "reason": "verified_final_missing_player_status"}
                        if game == "g19" else
                        {"checked": True, "present": True,
                         "verifiedFinal": True, "blocksScoring": False}))
                self.assertEqual(blocked["counts"]["authoritative"], 5)
                self.assertEqual(blocked["counts"]["pending"], 1)
                self.assertEqual(
                    blocked["labelEligibilityCounts"][
                        "pending_final_completion"], 1)

                index = replay_origin.EvidenceIndex(db)
                evidence = index.evidence(
                    "2026-11-10T12:00:00+00:00",
                    target_date="2026-11-11", policy="strict",
                    scoring_weights=STANDARD_WEIGHTS,
                    scoring_provenance="test", calibration_mode="prefix",
                    include_team=True, include_role_events=False,
                    include_injuries=False, include_schedule=False)
                self.assertEqual(
                    evidence["calibration"]["source"], "uncalibrated_fallback")
                attempt = evidence["calibrationSelection"]["fitAttempt"]
                # C10b integration: no origin schedule/roster revisions exist in
                # this legacy fixture, so the shared origin producer labels the
                # outcome-row fallback diagnostic-only (never authoritative).
                self.assertEqual(attempt["counts"]["authoritative"], 0)
                self.assertEqual(attempt["counts"]["legacy_diagnostic"], 6)
                self.assertEqual(attempt["labelStatusCounts"]["authoritative"], 0)
                self.assertEqual(attempt["labelStatusCounts"]["legacy_diagnostic"], 6)
                self.assertEqual(
                    attempt["fitInformationCutoffSource"], "replay_origin")
                self.assertEqual(
                    attempt["fitInformationCutoffValue"],
                    "2026-11-10T12:00:00+00:00")
                unavail = [item for item in evidence["unavailable"]
                           if item.get("evidence") == "calibration_artifact"]
                self.assertTrue(unavail)
                self.assertEqual(
                    unavail[0]["fitAttempt"]["counts"]["authoritative"], 0)
                self.assertEqual(
                    unavail[0]["fitAttempt"]["counts"]["legacy_diagnostic"], 6)
            finally:
                db.close()

    def test_normal_refresh_records_fit_attempt_source_counts(self):
        with TemporaryDirectory() as tmp:
            db = service.connect(Path(tmp) / "refresh.db")
            try:
                fixture = build_refresh_fixture(db)
                with mock.patch.object(
                        sources, "league_inputs",
                        return_value=(fixture["settings"], fixture["rosters"],
                                      fixture["directory"], "owner1")), \
                        mock.patch.object(
                            sources, "player_directory",
                            return_value={"12345": "Test Player"}), \
                        mock.patch.object(
                            sources, "build_identity",
                            return_value=(fixture["people"],
                                          fixture["bySleeper"])):
                    service._refresh(
                        db, "L", "tester", offline=True, archive_dir=None,
                        pdf=None, roster="7",
                        now=service.ts(fixture["issued"]),
                        retention_days=None)
                row = db.execute(
                    "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                    "AND issued=?", (fixture["issued"],)).fetchone()
                snapshot = service.unpack(row[0])
                validation = snapshot["validation"]
                self.assertEqual(validation["source"], "uncalibrated_fallback")
                attempt = validation["fitAttempt"]
                self.assertEqual(
                    attempt["fitInformationCutoffValue"], fixture["issued"])
                self.assertEqual(
                    attempt["fitInformationCutoffSource"], "refresh_issued")
                # C10b integration: this fixture has no origin schedule/roster
                # revisions, so the shared producer emits the labelled legacy
                # diagnostic fallback and keeps the released fallback active.
                self.assertEqual(attempt["counts"]["authoritative"], 0)
                self.assertEqual(attempt["counts"]["legacy_diagnostic"], 1)
                self.assertEqual(attempt["sourceCounts"]["rows"], 16)
                self.assertFalse(attempt["fitResultAvailable"])
                self.assertTrue(attempt["releasedFallbackRetained"])
                artifacts = [record for record in
                             replay_origin.list_artifact_records(db)
                             if record["kind"] == "calibration"]
                self.assertEqual(artifacts, [])
            finally:
                db.close()


class SharedOpportunityContractTest(unittest.TestCase):
    def test_pregame_opportunity_team_mutation_preserves_forecast(self):
        start = date(2026, 10, 1)
        through = "2026-11-08"
        cutoff = "2026-11-09T12:00:00+00:00"
        opportunities = _target_opportunities(start=start)

        def build(mutate_actual_team=False):
            histories = {}
            team_rows = []
            rows = []
            for index in range(20):
                day = start + timedelta(days=index * 2)
                mutate = mutate_actual_team and index == 19
                row = make_row(
                    day.isoformat(), game=f"g{index}", player="p0",
                    team="LAL" if mutate else "DEN",
                    opponent="DEN" if mutate else "LAL")
                row["_known_from"] = (
                    (day + timedelta(days=1)).isoformat()
                    + "T05:00:00+00:00")
                rows.append(row)
                team_rows.extend(
                    team_fixture_rows(f"g{index}", day.isoformat()))
            histories["p0"] = rows
            return histories, TeamHistory(team_rows)

        first = calibration.replay_cases_report(
            *build(False), STANDARD_WEIGHTS, through, max_cases=20,
            production=False, opportunities=opportunities,
            fit_information_cutoff=cutoff)
        second = calibration.replay_cases_report(
            *build(True), STANDARD_WEIGHTS, through, max_cases=20,
            production=False, opportunities=opportunities,
            fit_information_cutoff=cutoff)
        self.assertEqual(len(first["authoritativeCases"]), 6)
        # C10b integration: mutating the actual target team makes g19
        # out-of-universe diagnostic (prediction inputs/draws are unchanged).
        self.assertEqual(len(second["authoritativeCases"]), 5)
        self.assertEqual(second["counts"]["legacy_diagnostic"], 1)
        for left, right in zip(
                first["authoritativeCases"], second["authoritativeCases"]):
            self.assertEqual(list(left.base), list(right.base))
            self.assertEqual(left.label["labelStatus"], "authoritative")
            self.assertEqual(
                left.provenance["opportunitySource"],
                "pregame_origin_schedule_roster_revision")
            self.assertEqual(left.provenance["approximationLabels"], [])
        self.assertFalse(
            first["sourceCounts"].get("opportunityDiagnosticOnlyCount", 0))
        self.assertEqual(
            first["sourceCounts"]["opportunityFixedPregameCount"], 6)


if __name__ == "__main__":
    unittest.main()
