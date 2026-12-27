"""Offline tests for the Part II point-in-time feature builder and fixture."""
from __future__ import annotations

import copy
import json
import sqlite3
import unittest
from datetime import date
from pathlib import Path

import numpy as np

from . import ml_features as mf
from . import model
from . import replay_origin as replay

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "part2_task1" / "feature_fixture.json"


def load_fixture():
    return mf.load_fixture_package(FIXTURE_PATH)


def feature_index(column):
    return mf.FEATURE_INDEX[column]


def case_by(cases, player_id, origin_prefix=None):
    matches = [case for case in cases if str(case["playerId"]) == str(player_id)
               and (origin_prefix is None or case["origin"].startswith(origin_prefix))]
    if len(matches) != 1:
        raise AssertionError(f"expected one case for {player_id} {origin_prefix}, got {len(matches)}")
    return matches[0]


def played_row(pid, day, *, game="0022700013", team="1610612738", opponent="1610612747",
               minutes=20.0, fgm=4, fga=8, fg3m=1, fg3a=2, ftm=2, fta=2,
               starter=True, known_from=None, status="played", **extra):
    row = {
        "player": pid, "game": game, "date": day, "team": team, "opponent": opponent,
        "status": status, "min": minutes, "fgm": fgm, "fga": fga,
        "fg3m": fg3m, "fg3a": fg3a, "ftm": ftm, "fta": fta,
        "pts": 2 * fgm + fg3m + ftm,
        "oreb": 1, "dreb": 3, "ast": 2, "stl": 1, "blk": 0, "tov": 1,
        "pf": 2, "tf": 0, "ff": 0, "starter": starter,
        "known_from": known_from or "2027-01-01T12:00:00+00:00",
    }
    row.update(extra)
    return row


class FeatureSchemaAndContractTest(unittest.TestCase):
    def test_feature_schema_groups_levels_and_no_player_id(self):
        self.assertEqual(mf.FEATURE_VERSION, "pit-ml-features-2")
        self.assertEqual(mf.FEATURE_CONTRACT_VERSION,
                         "origin-only-feature-contract-1")
        self.assertEqual(len(mf.FEATURE_COLUMNS), len(set(mf.FEATURE_COLUMNS)))
        self.assertEqual(len(mf.FEATURE_COLUMNS), 283)
        for leaked in ("team_origin_confirmed", "team_identity_outcome_fallback"):
            self.assertNotIn(leaked, mf.FEATURE_COLUMNS)
            self.assertNotIn(leaked, mf.FEATURE_INDEX)
        for current in ("origin_schedule_matchup_confirmed",
                        "origin_team_membership_verified"):
            self.assertIn(current, mf.FEATURE_COLUMNS)
        self.assertEqual(mf.LEAKED_FEATURE_COLUMNS,
                         ("team_origin_confirmed",
                          "team_identity_outcome_fallback"))
        self.assertEqual(mf.LEGACY_LEAKED_FEATURE_VERSIONS,
                         ("pit-ml-features-1",))
        self.assertEqual(set(mf.FEATURE_GROUPS), {
            "core_history", "role_context", "game_state", "matchup_quarter",
            "advanced_opportunity"})
        self.assertEqual({key: len(value) for key, value in mf.FEATURE_GROUPS.items()}, {
            "core_history": 180, "role_context": 35, "game_state": 16,
            "matchup_quarter": 31, "advanced_opportunity": 21})
        self.assertEqual(len(mf.FEATURE_LEVELS["core_box_history"]), 180)
        self.assertEqual(len(mf.FEATURE_LEVELS["core_plus_matchup_role_quarter"]), 262)
        self.assertEqual(len(mf.FEATURE_LEVELS["optional_advanced_opportunity"]), 283)
        self.assertEqual(mf.feature_columns("core"), mf.feature_columns("core_box_history"))
        self.assertEqual(mf.feature_columns("core_plus"),
                         mf.feature_columns("core_plus_matchup_role_quarter"))
        self.assertEqual(mf.feature_columns("full"), mf.feature_columns())
        joined = " ".join(mf.FEATURE_COLUMNS).casefold()
        self.assertNotIn("player_id", joined)
        self.assertNotIn("one_hot", joined)
        # Feature levels are strictly nested ordered prefixes/subsets.
        specs = {spec["name"]: spec for spec in mf.feature_specs()}
        self.assertTrue(all(specs[column]["group"] in mf.FEATURE_GROUPS
                            for column in mf.FEATURE_COLUMNS))
        self.assertTrue(set(mf.FEATURE_LEVELS["core_box_history"]).issubset(
            mf.FEATURE_LEVELS["core_plus_matchup_role_quarter"]))
        self.assertTrue(set(mf.FEATURE_LEVELS["core_plus_matchup_role_quarter"]).issubset(
            mf.FEATURE_LEVELS["optional_advanced_opportunity"]))

    def test_default_league_and_season_labels(self):
        self.assertEqual(mf.season_for_date("2025-10-21"), "2025")
        self.assertEqual(mf.season_for_date("2026-04-12"), "2025")
        self.assertEqual(mf.season_for_date("2026-10-01"), "2026")
        self.assertEqual(mf.season_for_date("2026-12-15"), "2026")
        outcome = mf.build_outcome_record(played_row("900099", "2025-10-21"))
        self.assertEqual(outcome["league"], "1411448359499075584")
        self.assertEqual(outcome["season"], "2025")
        explicit = mf.build_outcome_record(
            played_row("900099", "2027-01-10"), league="fixture-league-primary",
            season="2027")
        self.assertEqual(explicit["league"], "fixture-league-primary")
        self.assertEqual(explicit["season"], "2027")

    def test_lead_buckets_boundaries(self):
        self.assertEqual(mf.lead_bucket(0), "lead_0_48h")
        self.assertEqual(mf.lead_bucket(47.999), "lead_0_48h")
        self.assertEqual(mf.lead_bucket(48), "lead_48_120h")
        self.assertEqual(mf.lead_bucket(119.999), "lead_48_120h")
        self.assertEqual(mf.lead_bucket(120), "lead_120h_plus")
        self.assertEqual(mf.lead_bucket(500), "lead_120h_plus")
        self.assertIsNone(mf.lead_bucket(-0.1))
        self.assertIsNone(mf.lead_bucket(None))
        self.assertIsNone(mf.lead_bucket(float("nan")))

    def test_split_dates_and_rolling_folds(self):
        self.assertEqual(mf.split_for_date("2025-10-21"), "training")
        self.assertEqual(mf.split_for_date("2026-09-30"), "training")
        self.assertEqual(mf.split_for_date("2026-10-01"), "development")
        self.assertEqual(mf.split_for_date("2026-11-30"), "development")
        self.assertEqual(mf.split_for_date("2026-12-01"), "reserved_diagnostic")
        self.assertEqual(mf.split_for_date("2026-12-15"), "reserved_diagnostic")
        self.assertEqual(mf.split_for_date("2026-12-16"), "outside_contract")
        # Rolling folds train strictly before validation and never overlap.
        previous_end = None
        for fold in mf.ROLLING_FOLDS:
            self.assertLess(fold["trainEnd"], fold["validationStart"])
            self.assertLessEqual(fold["validationStart"], fold["validationEnd"])
            if previous_end:
                self.assertLess(previous_end, fold["validationStart"])
            previous_end = fold["validationEnd"]


class FixturePackageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = load_fixture()
        cls.primary = mf.build_fixture_dataset(cls.package, "fixture_primary")
        cls.alternate = mf.build_fixture_dataset(cls.package, "fixture_alternate")

    def test_fixture_contract_required_scenarios(self):
        report = mf.validate_fixture_package(self.package)
        self.assertTrue(report["valid"])
        self.assertEqual(len(report["targetDates"]), 5)
        self.assertEqual(report["scenarioTypes"], sorted(mf.FIXTURE_SCENARIO_TYPES))
        self.assertEqual(len(report["leagueKeys"]), 3)
        self.assertEqual(len(set(report["scoringVersions"].values())), 3)
        self.assertEqual(report["minuteWeightedLeagueKeys"], ["fixture_minute"])
        self.assertEqual(report["fixtureSha256"],
                         replay.canonical_sha256(self.package))
        with self.assertRaises(ValueError):
            mf.validate_fixture_package({**self.package, "targetDates": ["2027-01-10"]})
        broken = copy.deepcopy(self.package)
        broken["scenarios"] = [item for item in broken["scenarios"]
                               if item["type"] != "dnp"]
        with self.assertRaises(ValueError):
            mf.validate_fixture_package(broken)

    def test_fixture_two_leagues_and_disjoint_dates(self):
        self.assertEqual(len(self.primary["cases"]), 15)
        self.assertEqual(len(self.primary["outcomes"]), 5)
        self.assertEqual(len(self.alternate["cases"]), 15)
        self.assertEqual(len(self.alternate["outcomes"]), 5)
        dates = sorted({case["targetDate"] for case in self.primary["cases"]})
        self.assertEqual(dates, self.package["targetDates"])
        self.assertEqual(len(dates), len(set(dates)))
        for case in self.primary["cases"]:
            self.assertEqual(case["scoringVersion"], "37f110a6426b573b")
            self.assertEqual(case["league"], "fixture-league-primary")
            self.assertEqual(case["split"], "fixture_validation")
            self.assertEqual(case["featureVectorLength"], 283)
            self.assertEqual(len(case["features"]), 283)
            self.assertEqual(len(case["missingness"]), 283)
            self.assertTrue(all(value is None or isinstance(value, (int, float))
                                for value in case["features"]))
        for case in self.alternate["cases"]:
            self.assertEqual(case["scoringVersion"], "4effbd2a355f2e82")
            self.assertEqual(case["league"], "fixture-league-alternate")
        json.dumps(self.primary["cases"], allow_nan=False)
        json.dumps(self.primary["outcomes"], allow_nan=False)

    def test_fixture_case_weights_sum_one_per_outcome_over_origins(self):
        weights = {}
        for case in self.primary["cases"]:
            self.assertAlmostEqual(case["caseWeight"], 1.0 / 3.0)
            self.assertEqual(case["outcomeWeight"], 1.0)
            weights[case["outcomeId"]] = weights.get(case["outcomeId"], 0.0) + case["caseWeight"]
        self.assertEqual(len(weights), 5)
        for total in weights.values():
            self.assertAlmostEqual(total, 1.0)
        lead_buckets = {case["leadBucket"] for case in self.primary["cases"]}
        self.assertEqual(lead_buckets, set(mf.LEAD_BUCKET_NAMES))

    def test_dnp_outcome_has_no_zero_playing_stats(self):
        dnp = [outcome for outcome in self.primary["outcomes"].values()
               if str(outcome["playerId"]) == "900004"][0]
        self.assertEqual(dnp["status"], "dnp")
        self.assertFalse(dnp["playedVerified"])
        self.assertIsNone(dnp["minutes"])
        self.assertIsNone(dnp["boxScore"])
        self.assertIsNone(mf.score_outcome(dnp, {"pts": 1.0}))
        self.assertIsNone(mf.outcome_line_for_scoring(dnp))
        # The pregame feature row still carries prior played-game history only.
        case = case_by(self.primary["cases"], "900004", "2027-01-10")
        self.assertEqual(case["coverage"]["historyGames"], 3)
        self.assertFalse(case["missingnessFlags"]["zero_history"])
        # DNP row is never treated as an observed zero-minute played game.
        for case in self.primary["cases"]:
            if str(case["playerId"]) == "900004":
                self.assertEqual(case["coverage"]["historyGames"], 3)

    def test_sparse_player_flags_and_observed_history(self):
        case = case_by(self.primary["cases"], "900001", "2027-01-09")
        self.assertEqual(case["coverage"]["historyGames"], 1)
        self.assertTrue(case["missingnessFlags"]["sparse_history_lt3"])
        self.assertTrue(case["coverage"]["missingnessFlags"]["sparse_history_lt3"])
        self.assertFalse(case["missingnessFlags"]["zero_history"])
        self.assertEqual(case["features"][feature_index("hist_games_l3")], 1.0)
        self.assertEqual(case["features"][feature_index("hist_games_l8")], 1.0)
        self.assertEqual(case["features"][feature_index("hist_games_l20")], 1.0)
        self.assertEqual(case["features"][feature_index("history_played_count")], 1.0)
        self.assertIn("sparse_history_lt3", case["coverage"]["reasons"])
        self.assertEqual(case["coverage"]["status"], "fallback")
        # Third-window std with one sample is an observed zero, not missing.
        self.assertEqual(case["features"][feature_index("hist_minutes_std_l3")], 0.0)
        self.assertEqual(case["missingness"][feature_index("hist_minutes_std_l3")], 0)

    def test_trade_known_at_origin_changes_origin_team_and_prior_history(self):
        late = case_by(self.primary["cases"], "900002", "2027-01-11")
        early = case_by(self.primary["cases"], "900002", "2027-01-05")
        self.assertEqual(late["team"], "1610612744")  # GSW after documented trade
        self.assertEqual(late["coverage"]["teamResolution"]["teamSource"], "origin_trade_event")
        self.assertTrue(late["coverage"]["teamResolution"]["confirmed"])
        self.assertEqual(late["coverage"]["status"], "usable")
        self.assertEqual(late["features"][feature_index("current_team_games")], 0.0)
        self.assertEqual(late["features"][feature_index("prior_team_games")], 6.0)
        self.assertEqual(late["features"][feature_index("prior_team_starts")], 6.0)
        self.assertEqual(late["features"][feature_index("team_change_count")], 0.0)
        self.assertEqual(late["features"][feature_index("role_event_trade_known_recent")], 1.0)
        self.assertEqual(late["features"][feature_index("has_prior_team_history")], 1.0)
        # Before the trade was known, the origin only knows LAL history and
        # the origin schedule places LAL in that game.  The later target team
        # is a grading concern, never a pregame coverage reason.
        self.assertEqual(early["team"], "1610612747")
        self.assertEqual(early["coverage"]["teamResolution"]["teamSource"], "origin_history")
        self.assertTrue(early["coverage"]["teamResolution"]["confirmed"])
        self.assertEqual(early["opponent"], "1610612744")
        self.assertEqual(early["homeAway"], 1.0)
        self.assertNotIn("TEAM_CHANGED_OR_ROSTER_UNAVAILABLE", early["coverage"]["reasons"])
        self.assertEqual(early["coverage"]["status"], "usable")
        self.assertEqual(early["features"][feature_index("target_team_known")], 1.0)
        self.assertEqual(
            early["features"][feature_index("origin_team_membership_verified")],
            1.0)
        self.assertEqual(
            early["features"][feature_index("origin_schedule_matchup_confirmed")],
            1.0)
        self.assertEqual(early["features"][feature_index("current_team_games")], 6.0)
        self.assertEqual(early["features"][feature_index("prior_team_games")], 0.0)
        self.assertEqual(early["features"][feature_index("role_event_trade_known_recent")], 0.0)

    def test_future_correction_only_changes_grading_outcome(self):
        origin_prefixes = ("2027-01-07", "2027-01-11", "2027-01-13")
        before_cases = [case_by(self.primary["cases"], "900003", prefix)
                        for prefix in origin_prefixes]
        outcome_before = self.primary["outcomes"]["2027-01-14|0022700103|900003"]
        self.assertEqual(outcome_before["minutes"], 33.0)
        self.assertEqual(outcome_before["boxScore"]["pts"], 23)
        self.assertEqual(mf.score_outcome(outcome_before, {"pts": 1.0}), 23.0)
        # Mutate the post-origin corrected target row to a wildly different box.
        mutated_pkg = copy.deepcopy(self.package)
        rows = [row for row in mutated_pkg["appearances"]
                if str(row["player"]) == "900003" and row["game"] == "0022700103"
                and row.get("current", True)]
        self.assertEqual(len(rows), 1)
        rows[0].update({"min": 41.0, "pts": 50, "fgm": 18, "fga": 30,
                        "fg3m": 8, "fg3a": 15, "ftm": 6, "fta": 7})
        mutated = mf.build_fixture_dataset(mutated_pkg, "fixture_primary")
        for before, prefix in zip(before_cases, origin_prefixes):
            after = case_by(mutated["cases"], "900003", prefix)
            self.assertEqual(before["features"], after["features"])
            self.assertEqual(before["missingness"], after["missingness"])
            self.assertEqual(before["seed"], after["seed"])
            self.assertEqual(before["caseId"], after["caseId"])
        outcome_after = mutated["outcomes"]["2027-01-14|0022700103|900003"]
        self.assertEqual(outcome_after["minutes"], 41.0)
        self.assertEqual(outcome_after["boxScore"]["pts"], 50)
        # Origin evidence before correction sees the initial revision; after
        # correction availability it sees only the corrected current row.
        idx = mf.fixture_index_for_league(self.package, "fixture_primary")
        ev_mid = idx.evidence("2027-01-16T12:00:00+00:00",
                              target_date="2027-01-16", policy="strict",
                              include_team=False, include_schedule=False,
                              include_role_events=False, include_injuries=False)
        mid_rows = ev_mid["histories"]["900003"]
        mid_target = [row for row in mid_rows if row["game"] == "0022700103"]
        self.assertEqual(len(mid_target), 1)
        self.assertEqual(mid_target[0]["pts"], 10)
        ev_late = idx.evidence("2027-01-20T12:00:00+00:00",
                               target_date="2027-01-20", policy="strict",
                               include_team=False, include_schedule=False,
                               include_role_events=False, include_injuries=False)
        late_target = [row for row in ev_late["histories"]["900003"]
                       if row["game"] == "0022700103"]
        self.assertEqual(len(late_target), 1)
        self.assertEqual(late_target[0]["pts"], 23)
        self.assertGreaterEqual(late_target[0]["_known_from"], "2027-01-20T12:00:00+00:00")

    def test_status_override_out_only_after_report_known(self):
        d1 = case_by(self.primary["cases"], "900005", "2027-01-14")
        d7 = case_by(self.primary["cases"], "900005", "2027-01-08")
        self.assertTrue(d1["coverage"]["statusOverride"])
        self.assertEqual(d1["knownStatus"]["category"], "out")
        self.assertEqual(d1["coverage"]["injuryStatus"]["publishedAt"],
                         "2027-01-14T08:00:00+00:00")
        self.assertEqual(d1["features"][feature_index("status_override")], 1.0)
        self.assertEqual(d1["features"][feature_index("known_status_out")], 1.0)
        self.assertFalse(d7["coverage"]["statusOverride"])
        self.assertFalse(d7["knownStatus"]["reported"])
        self.assertEqual(d7["features"][feature_index("status_reported")], 0.0)
        self.assertTrue(d7["missingnessFlags"]["status_unknown"])

    def test_origin_evidence_count_and_quarter_history(self):
        case = case_by(self.primary["cases"], "900003", "2027-01-13")
        self.assertEqual(case["coverage"]["historyGames"], 6)
        self.assertEqual(case["coverage"]["blockCoverage"]["quarter_closing"],
                         "available")
        self.assertEqual(case["features"][feature_index("quarter_games_available")], 6.0)
        self.assertGreater(case["features"][feature_index("quarter_q4_minutes_mean")], 0.0)
        # Closing table is absent: availability explicit zero and missing flag set.
        self.assertEqual(case["features"][feature_index("closing_available")], 0.0)
        self.assertTrue(case["missingnessFlags"]["closing_missing"])
        self.assertIsNone(case["features"][feature_index("closing_usage_rate")])
        self.assertEqual(case["missingness"][feature_index("closing_usage_rate")], 1)
        # Advanced/opportunity optional block is absent, never invented.
        self.assertEqual(case["features"][feature_index("advanced_available")], 0.0)
        self.assertEqual(case["features"][feature_index("opportunity_available")], 0.0)
        self.assertTrue(case["missingnessFlags"]["advanced_missing"])
        self.assertTrue(case["missingnessFlags"]["opportunity_missing"])

    def test_hmm_prefix_fit_is_strictly_before_origin(self):
        for case in self.primary["cases"]:
            fit = case["sourceVersions"].get("hmmFit") or {}
            self.assertEqual(fit.get("mode"), "calendarMonthPrefixFit")
            self.assertTrue(fit.get("strictlyEarlier"))
            fit_cutoff = date.fromisoformat(fit["fitCutoff"])
            self.assertLess(fit_cutoff, date.fromisoformat(case["origin"][:10]))
            self.assertIn("HMM_PREFIX_FIT_LABEL", case["approximations"])
        # Fixture histories have enough 5+ game sequences for a prefix HMM.
        late = case_by(self.primary["cases"], "900003", "2027-01-13")
        self.assertIsNotNone(late["features"][feature_index("hmm_expected_minutes")])
        self.assertAlmostEqual(
            sum(late["features"][feature_index(name)] for name in
                ("hmm_state_reduced", "hmm_state_typical", "hmm_state_expanded")),
            1.0, places=5)

    def test_future_game_mutation_does_not_change_earlier_pregame_rows(self):
        before = mf.build_fixture_dataset(self.package, "fixture_primary")
        mutated_pkg = copy.deepcopy(self.package)
        mutated_pkg["appearances"].append(played_row(
            "900001", "2027-01-16", game="0022700013", team="1610612738",
            minutes=44, fgm=15, fga=25, fg3m=5, fg3a=10, ftm=8, fta=9,
            known_from="2027-01-17T12:00:00+00:00"))
        after = mf.build_fixture_dataset(mutated_pkg, "fixture_primary")
        for case in before["cases"]:
            match = [item for item in after["cases"] if item["caseId"] == case["caseId"]]
            self.assertEqual(len(match), 1)
            self.assertEqual(case["features"], match[0]["features"])
            self.assertEqual(case["missingness"], match[0]["missingness"])
        # The extra future outcome does not alter earlier fixture outcomes.
        for oid, outcome in before["outcomes"].items():
            self.assertEqual(outcome, after["outcomes"][oid])

    def test_fixture_builder_matches_direct_origin_builder(self):
        # The fixture path and an ordinary direct origin-evidence + feature
        # builder call produce identical rows (no separate incompatible replay).
        index = mf.fixture_index_for_league(self.package, "fixture_primary")
        case = case_by(self.primary["cases"], "900003", "2027-01-13")
        builder = mf.FeatureDatasetBuilder(
            index=index, league="fixture-league-primary", season="2027",
            scoring_weights="origin_snapshot", include_optional=False)
        origin = "2027-01-13T12:00:00+00:00"
        evidence = builder.evidence_for_origin(origin, target_date="2027-01-13")
        hmm_record = builder.hmm_for_month(origin)
        hmm_fit = {key: value for key, value in hmm_record.items() if key != "params"}
        target_row = [row for row in mf.fixture_final_outcome_rows(self.package)
                      if str(row["player"]) == "900003"][0]
        direct = mf.build_pregame_case(
            evidence, target_row, league="fixture-league-primary", season="2027",
            scoring_version=case["scoringVersion"], scoring_weights=case["scoringWeights"],
            hmm_params=hmm_record.get("params"), hmm_fit=hmm_fit,
            db=None, include_optional=False)
        self.assertEqual(direct["features"], case["features"])
        self.assertEqual(direct["missingness"], case["missingness"])
        self.assertEqual(direct["caseId"], case["caseId"])
        self.assertEqual(direct["seed"], case["seed"])


class PregameMutationAndBoundaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = load_fixture()
        cls.league = cls.package["leagues"]["fixture_primary"]

    def evidence_for(self, histories, origin, origin_target_date, *,
                     team_rows=(), snapshots=None, role_events=(), injuries=()):
        index = replay.EvidenceIndex.from_data(
            histories, team_rows,
            role_events=list(role_events), snapshots=list(snapshots or self.league["snapshots"]),
            inputs=dict(self.package["inputs"]), injuries=list(injuries))
        index.db = sqlite3.connect(":memory:")
        try:
            return index.evidence(origin, target_date=origin_target_date, policy="strict",
                                  include_team=True, include_schedule=True,
                                  include_role_events=True, include_injuries=True)
        finally:
            index.db.close()

    def test_report_corrections_only_known_side_changes_pregame_status(self):
        history = {
            "900001": [played_row("900001", "2027-01-05", game="0022700015",
                                  team="1610612738", opponent="1610612745",
                                  minutes=26, fgm=5, fga=11, fg3m=1, fg3a=3,
                                  ftm=2, fta=2,
                                  known_from="2027-01-06T12:00:00+00:00")],
        }
        target = {"player": "900001", "game": "0022700100", "date": "2027-01-10",
                  "team": "1610612738", "opponent": "1610612747"}
        early_report = ["0022700100", "900001", {
            "status": "Doubtful",
            "statusPublishedAt": "2027-01-09T08:00:00+00:00"}]
        corrected_report = ["0022700100", "900001", {
            "status": "Available",
            "statusPublishedAt": "2027-01-09T18:00:00+00:00"}]
        # Origin at noon on Jan 9 knows only the earlier Doubtful report; the
        # later correction is future information and must not leak backwards.
        before = self.evidence_for(
            history, "2027-01-09T12:00:00+00:00", "2027-01-09",
            injuries=[early_report, corrected_report])
        before_without_correction = self.evidence_for(
            history, "2027-01-09T12:00:00+00:00", "2027-01-09",
            injuries=[early_report])
        case_before = mf.build_pregame_case(
            before, target, league="fixture-league-primary", season="2027",
            hmm_params=None, hmm_fit={"mode": "direct_test"}, include_optional=False)
        case_before_single = mf.build_pregame_case(
            before_without_correction, target, league="fixture-league-primary",
            season="2027", hmm_params=None, hmm_fit={"mode": "direct_test"},
            include_optional=False)
        self.assertTrue(case_before["coverage"]["statusOverride"])
        self.assertEqual(case_before["knownStatus"]["category"], "doubtful")
        self.assertEqual(case_before["features"][feature_index("status_override")], 1.0)
        self.assertEqual(case_before["features"][feature_index("known_status_doubtful")], 1.0)
        self.assertEqual(case_before["features"], case_before_single["features"])
        # After the correction publication time the origin sees Available and
        # the Doubtful/Out override no longer applies.
        after = self.evidence_for(
            history, "2027-01-09T20:00:00+00:00", "2027-01-09",
            injuries=[early_report, corrected_report])
        case_after = mf.build_pregame_case(
            after, target, league="fixture-league-primary", season="2027",
            hmm_params=None, hmm_fit={"mode": "direct_test"}, include_optional=False)
        self.assertFalse(case_after["coverage"]["statusOverride"])
        self.assertEqual(case_after["knownStatus"]["category"], "available")
        self.assertEqual(case_after["features"][feature_index("status_override")], 0.0)
        self.assertEqual(case_after["features"][feature_index("known_status_other")], 1.0)
        self.assertEqual(case_after["features"][feature_index("known_status_doubtful")], 0.0)

    def test_target_actual_mutations_cannot_change_pregame_case(self):
        history = {
            "900001": [played_row("900001", "2027-01-05", game="0022700015",
                                  team="1610612738", opponent="1610612745",
                                  minutes=26, fgm=5, fga=11, fg3m=1, fg3a=3,
                                  ftm=2, fta=2, known_from="2027-01-06T12:00:00+00:00")],
        }
        evidence = self.evidence_for(history, "2027-01-09T12:00:00+00:00", "2027-01-09")
        target = {"player": "900001", "game": "0022700100", "date": "2027-01-10",
                  "team": "1610612738", "opponent": "1610612747"}
        baseline = mf.build_pregame_case(
            evidence, target, league="fixture-league-primary", season="2027",
            hmm_params=None, hmm_fit={"mode": "direct_test"}, include_optional=False)
        variants = [
            {**target, "min": 48, "pts": 80, "fga": 40, "starter": False,
             "status": "played"},
            {**target, "min": 0, "status": "dnp", "reason": "Coaches Decision"},
            {**target, "min": 12, "starter": True, "status": "played"},
        ]
        for variant in variants:
            changed = mf.build_pregame_case(
                evidence, variant, league="fixture-league-primary", season="2027",
                hmm_params=None, hmm_fit={"mode": "direct_test"}, include_optional=False)
            self.assertEqual(baseline["features"], changed["features"])
            self.assertEqual(baseline["missingness"], changed["missingness"])
            self.assertEqual(baseline["seed"], changed["seed"])
            self.assertEqual(baseline["caseId"], changed["caseId"])
            self.assertNotIn("boxScore", changed)
            self.assertNotIn("targetOutcome", changed)

    def test_missing_target_team_and_zero_history_fallback(self):
        # Zero-history player with no origin-known identity: recorded target
        # team/opponent are ignored, TEAM_UNAVAILABLE is explicit, and no zero
        # playing stats are fabricated.
        history = {}
        team_rows = [row for row in self.package["teamGames"]]
        evidence = self.evidence_for(history, "2027-01-09T12:00:00+00:00",
                                     "2027-01-09", team_rows=team_rows)
        target = {"player": "999999", "game": "0022700100", "date": "2027-01-10",
                  "team": "1610612738", "opponent": "1610612747"}
        case = mf.build_pregame_case(
            evidence, target, league="fixture-league-primary", season="2027",
            hmm_params=None, hmm_fit={"mode": "direct_test"}, include_optional=False)
        self.assertIsNone(case["team"])
        self.assertIsNone(case["opponent"])
        self.assertIsNone(case["homeAway"])
        self.assertEqual(case["coverage"]["historyGames"], 0)
        resolution = case["coverage"]["teamResolution"]
        self.assertIsNone(resolution["teamSource"])
        self.assertEqual(resolution["membershipStatus"], "unavailable")
        self.assertFalse(resolution["confirmed"])
        self.assertIn("TEAM_UNAVAILABLE", case["coverage"]["reasons"])
        self.assertIn("zero_history", case["coverage"]["reasons"])
        self.assertIn("TEAM_UNAVAILABLE", resolution["reasons"])
        self.assertEqual(case["coverage"]["status"], "fallback")
        flags = case["missingnessFlags"]
        self.assertTrue(flags["zero_history"])
        self.assertTrue(flags["team_unknown"])
        self.assertTrue(flags["opponent_unknown"])
        self.assertEqual(case["features"][feature_index("history_zero")], 1.0)
        self.assertEqual(case["features"][feature_index("target_team_known")], 0.0)
        self.assertEqual(case["features"][feature_index("target_opponent_known")], 0.0)
        self.assertEqual(
            case["features"][feature_index("origin_team_membership_verified")],
            0.0)
        self.assertEqual(
            case["features"][feature_index("origin_schedule_matchup_confirmed")],
            0.0)
        self.assertNotIn("team_identity_outcome_fallback", mf.FEATURE_INDEX)
        self.assertNotIn("team_origin_confirmed", mf.FEATURE_INDEX)
        self.assertIsNone(case["features"][feature_index("hist_minutes_mean_l3")])
        self.assertEqual(case["missingness"][feature_index("hist_minutes_mean_l3")], 1)
        self.assertEqual(case["features"][feature_index("hist_games_l3")], 0.0)
        # Removing target identity keys cannot change the pregame case either.
        missing_target = {"player": "999999", "game": "0022700100", "date": "2027-01-10"}
        missing_case = mf.build_pregame_case(
            evidence, missing_target, league="fixture-league-primary", season="2027",
            hmm_params=None, hmm_fit={"mode": "direct_test"}, include_optional=False)
        self.assertEqual(case["features"], missing_case["features"])
        self.assertEqual(case["missingness"], missing_case["missingness"])
        self.assertIn("TEAM_UNAVAILABLE", missing_case["coverage"]["reasons"])
        self.assertFalse(missing_case["coverage"]["teamResolution"]["confirmed"])

    def test_zero_versus_missing_attempts_and_missingness_flags(self):
        base_kwargs = dict(game="0022700013", team="1610612738",
                           opponent="1610612747", minutes=24,
                           known_from="2027-01-06T12:00:00+00:00",
                           fgm=4, fga=8, ftm=2, fta=2)
        # Observed zero three-point attempts vs missing three-point attempts.
        observed_zero = played_row("900001", "2027-01-05", fg3m=0, fg3a=0,
                                   ast=0, **base_kwargs)
        missing_attempts = played_row("900001", "2027-01-05",
                                      **base_kwargs)
        missing_attempts.pop("fg3a")
        missing_attempts.pop("fg3m")
        missing_attempts.pop("ast")
        target = {"player": "900001", "game": "0022700100", "date": "2027-01-10",
                  "team": "1610612738", "opponent": "1610612747"}
        observed_evidence = self.evidence_for(
            {"900001": [observed_zero]}, "2027-01-09T12:00:00+00:00", "2027-01-09")
        missing_evidence = self.evidence_for(
            {"900001": [missing_attempts]}, "2027-01-09T12:00:00+00:00", "2027-01-09")
        zero_case = mf.build_pregame_case(
            observed_evidence, target, league="fixture-league-primary", season="2027",
            hmm_params=None, hmm_fit={"mode": "direct_test"}, include_optional=False)
        missing_case = mf.build_pregame_case(
            missing_evidence, target, league="fixture-league-primary", season="2027",
            hmm_params=None, hmm_fit={"mode": "direct_test"}, include_optional=False)
        # Observed zero attempts: attempts count is 0.0 observed, rate36 is 0,
        # while conversion pct is undefined/missing (no denominator).
        self.assertEqual(zero_case["features"][feature_index("hist_attempts_fga3_l3")], 0.0)
        self.assertEqual(zero_case["missingness"][feature_index("hist_attempts_fga3_l3")], 0)
        self.assertEqual(zero_case["features"][feature_index("hist_fga3_rate36_l3")], 0.0)
        self.assertEqual(zero_case["missingness"][feature_index("hist_fga3_rate36_l3")], 0)
        self.assertIsNone(zero_case["features"][feature_index("hist_fg3_pct_l3")])
        self.assertEqual(zero_case["missingness"][feature_index("hist_fg3_pct_l3")], 1)
        self.assertEqual(zero_case["features"][feature_index("hist_ast_mean_l3")], 0.0)
        self.assertEqual(zero_case["missingness"][feature_index("hist_ast_mean_l3")], 0)
        # Missing attempts: counts/rates are missing, never silently zero.
        self.assertIsNone(missing_case["features"][feature_index("hist_attempts_fga3_l3")])
        self.assertEqual(missing_case["missingness"][feature_index("hist_attempts_fga3_l3")], 1)
        self.assertIsNone(missing_case["features"][feature_index("hist_fga3_rate36_l3")])
        self.assertIsNone(missing_case["features"][feature_index("hist_ast_mean_l3")])
        self.assertEqual(missing_case["missingness"][feature_index("hist_ast_mean_l3")], 1)
        self.assertGreater(missing_case["missingFeatureCount"],
                           zero_case["missingFeatureCount"])
        self.assertTrue(missing_case["missingnessFlags"]["core_history_any_missing"])
        # An observed zero block is distinguishable via the aligned vector.
        self.assertEqual(len(zero_case["features"]), len(mf.FEATURE_COLUMNS))
        self.assertEqual(len(zero_case["missingness"]), len(mf.FEATURE_COLUMNS))

    def test_feature_denominators_windows_ew_and_trends(self):
        row1 = played_row("900001", "2027-01-03", game="0022700013",
                          team="1610612738", opponent="1610612747",
                          minutes=10, fgm=1, fga=4, fg3m=0, fg3a=0,
                          ftm=1, fta=2, ast=2, tov=1, blk=0,
                          starter=True, known_from="2027-01-04T12:00:00+00:00")
        row2 = played_row("900001", "2027-01-05", game="0022700015",
                          team="1610612738", opponent="1610612745",
                          minutes=30, fgm=6, fga=10, fg3m=2, fg3a=4,
                          ftm=2, fta=2, ast=4, tov=2, blk=0,
                          starter=False, known_from="2027-01-06T12:00:00+00:00")
        evidence = self.evidence_for(
            {"900001": [row2, row1]}, "2027-01-09T12:00:00+00:00", "2027-01-09")
        target = {"player": "900001", "game": "0022700100", "date": "2027-01-10",
                  "team": "1610612738", "opponent": "1610612747"}
        case = mf.build_pregame_case(
            evidence, target, league="fixture-league-primary", season="2027",
            hmm_params=None, hmm_fit={"mode": "direct_test"}, include_optional=False)
        f = lambda name: case["features"][feature_index(name)]
        self.assertEqual(f("hist_games_l3"), 2.0)
        self.assertEqual(f("hist_minutes_mean_l3"), 20.0)
        self.assertEqual(f("hist_minutes_std_l3"), 10.0)
        self.assertEqual(f("hist_ast_mean_l3"), 3.0)
        self.assertEqual(f("hist_starts_l3"), 1.0)
        self.assertEqual(f("hist_starts_rate_l3"), 0.5)
        self.assertEqual(f("hist_attempts_fga2_l3"), 10.0)
        self.assertEqual(f("hist_attempts_fga3_l3"), 4.0)
        # Aggregated conversion denominators: 5 makes / 10 fg2 attempts = 0.5,
        # not the unweighted mean of per-game ratios (0.25 and 4/6).
        self.assertAlmostEqual(f("hist_fg2_pct_l3"), 0.5)
        self.assertAlmostEqual(f("hist_fg3_pct_l3"), 0.5)
        self.assertAlmostEqual(f("hist_ft_pct_l3"), 0.75)
        # Per-36 rates use total counts over total minutes.
        self.assertAlmostEqual(f("hist_ast_rate36_l3"), 6.0 * 36.0 / 40.0)
        self.assertAlmostEqual(f("hist_fga2_rate36_l3"), 10.0 * 36.0 / 40.0)
        # EW half-life 5 played games, most recent weight 1.
        w_old = 2.0 ** (-1.0 / 5.0)
        self.assertAlmostEqual(f("ew_games"), 1.0 + w_old)
        self.assertAlmostEqual(f("ew_minutes_mean"),
                               (w_old * 10.0 + 1.0 * 30.0) / (1.0 + w_old))
        self.assertAlmostEqual(f("ew_minutes"), w_old * 10.0 + 30.0)
        self.assertAlmostEqual(f("ew_ast_mean"),
                               (w_old * 2.0 + 4.0) / (1.0 + w_old))
        self.assertAlmostEqual(f("ew_ast_rate36"),
                               (w_old * 2.0 + 4.0) * 36.0 / (w_old * 10.0 + 30.0))
        self.assertAlmostEqual(f("ew_starts_rate"), w_old / (1.0 + w_old))
        self.assertEqual(f("trend_minutes_l3_minus_l8"), 0.0)
        self.assertEqual(f("trend_ast_l8_minus_l20"), 0.0)
        # Older games fill l8/l20; l3 remains the most recent three.
        self.assertEqual(f("hist_games_l8"), 2.0)
        self.assertEqual(f("hist_games_l20"), 2.0)

    def test_tipoff_and_same_day_final_boundaries(self):
        same_day_early = played_row("900001", "2027-01-10", game="0022700100",
                                    team="1610612738", opponent="1610612747",
                                    minutes=24, known_from="2027-01-10T11:00:00+00:00")
        same_day_at_tipoff = played_row("900001", "2027-01-10", game="0022700103",
                                        team="1610612738", opponent="1610612747",
                                        minutes=28, known_from="2027-01-10T23:00:00+00:00")
        same_day_late = played_row("900001", "2027-01-10", game="0022700104",
                                   team="1610612738", opponent="1610612747",
                                   minutes=31, known_from="2027-01-11T02:00:00+00:00")
        prior_late_known = played_row("900001", "2027-01-09", game="0022700015",
                                      team="1610612738", opponent="1610612745",
                                      minutes=20, known_from="2027-01-10T18:00:00+00:00")
        index = replay.EvidenceIndex.from_data(
            {"900001": [same_day_early, same_day_at_tipoff, same_day_late,
                        prior_late_known]}, (),
            snapshots=list(self.league["snapshots"]))
        # At noon on the game date the strict rule excludes same-day rows even
        # if their known_from timestamp is earlier than the origin, and also
        # excludes a prior-date final whose timestamp is later than the origin.
        noon = index.evidence("2027-01-10T12:00:00+00:00", target_date="2027-01-10",
                              include_team=False, include_schedule=False,
                              include_role_events=False, include_injuries=False)
        self.assertEqual(noon["histories"].get("900001", []), [])
        # Exactly at tipoff (still same UTC date): all Jan 10 finals stay
        # excluded by the strict date bound; the Jan 9 final known at 18:00
        # UTC is now legitimately known and included.
        tipoff = index.evidence("2027-01-10T23:00:00+00:00", target_date="2027-01-10",
                                include_team=False, include_schedule=False,
                                include_role_events=False, include_injuries=False)
        tipoff_games = {row["game"] for row in tipoff["histories"].get("900001", [])}
        self.assertEqual(tipoff_games, {"0022700015"})
        # At 01:00 UTC on Jan 11 the pre-noon conservative rule still uses
        # the previous UTC day (Jan 10) as its exclusive date bound, so all
        # Jan 10 finals remain excluded.
        after_midnight = index.evidence("2027-01-11T01:00:00+00:00",
                                        target_date="2027-01-11",
                                        include_team=False, include_schedule=False,
                                        include_role_events=False, include_injuries=False)
        early_games = {row["game"] for row in after_midnight["histories"]["900001"]}
        self.assertEqual(early_games, {"0022700015"})
        # At noon UTC on Jan 11 the bound moves to Jan 11; all Jan 10 finals
        # (11:00 early, exact tipoff 23:00, and the 02:00 late correction) are
        # known by then and included, plus the Jan 9 final.
        later = index.evidence("2027-01-11T12:00:00+00:00",
                               target_date="2027-01-11",
                               include_team=False, include_schedule=False,
                               include_role_events=False, include_injuries=False)
        late_games = {row["game"] for row in later["histories"]["900001"]}
        self.assertEqual(late_games, {"0022700015", "0022700100", "0022700103",
                                      "0022700104"})
        # A prior-ET-date final whose known_from arrives later in the UTC day
        # is admitted only with the explicit same-day audit opt-in, only for
        # allowed game IDs, and only once its timestamp is <= the origin.
        common = dict(target_date="2027-01-10", date_bound_inclusive="2027-01-09",
                      include_same_day_finals=True, same_day_date="2027-01-09",
                      include_team=False, include_schedule=False,
                      include_role_events=False, include_injuries=False)
        filtered = index.evidence(
            "2027-01-10T18:00:00+00:00", allowed_same_day_games=(), **common)
        self.assertEqual(filtered["histories"].get("900001", []), [])
        explicit = index.evidence(
            "2027-01-10T18:00:00+00:00",
            allowed_same_day_games=("0022700015",), **common)
        games = {row["game"] for row in explicit["histories"]["900001"]}
        self.assertEqual(games, {"0022700015"})
        too_early = index.evidence(
            "2027-01-10T17:59:59+00:00",
            allowed_same_day_games=("0022700015",), **common)
        self.assertEqual(too_early["histories"].get("900001", []), [])


if __name__ == "__main__":
    unittest.main()
