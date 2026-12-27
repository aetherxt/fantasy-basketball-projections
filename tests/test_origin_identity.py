"""A12a pregame-only origin team/opponent identity regression tests.

Fixtures are synthetic contract data only.  Every scenario asserts that
pregame identity comes exclusively from origin-known roster/transaction and
origin-known schedule evidence, while actual target outcome identity is
graded separately and can never mutate pregame features or metadata.
"""
from __future__ import annotations

import copy
import json
import sqlite3
import unittest
from collections import defaultdict
from pathlib import Path

from . import ml_features as mf
from . import replay_origin as replay
from . import schedule

FIXTURE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "goal_corrective_a12a"
    / "origin_identity_fixture.json"
)
LEAGUE = "fixture-origin-identity"
SEASON = "2027"
EXPECTED_REVISIONS = {
    "2027-01-15T00:00:00+00:00": "sched-2027-8c264f3ce5a268ee",
    "2027-02-08T12:00:00+00:00": "sched-2027-626af1ab36a9fd85",
}
FIXTURE_CASE_KEYS = (
    "team", "opponent", "homeAway", "scheduledTipoff",
)


def load_fixture():
    with open(FIXTURE_PATH) as handle:
        return json.load(handle)


class OriginIdentityFixtureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = load_fixture()
        cls.scenarios = {item["id"]: item for item in cls.fixture["scenarios"]}
        cls.histories = defaultdict(list)
        for row in cls.fixture["appearances"]:
            cls.histories[str(row["player"])].append(dict(row))
        cls.histories = dict(cls.histories)
        cls.snapshots = [
            {"league": item["league"], "roster": item["roster"],
             "issued": item["issued"], "body": copy.deepcopy(item["body"])}
            for item in cls.fixture["snapshots"]
        ]

    def _make_index(self, *, revisions=False, schedule_time=None, histories=None):
        index = replay.EvidenceIndex.from_data(
            copy.deepcopy(histories if histories is not None else self.histories),
            copy.deepcopy(self.fixture["teamGames"]),
            role_events=copy.deepcopy(self.fixture["roleEvents"]),
            snapshots=copy.deepcopy(self.snapshots),
            inputs=copy.deepcopy(self.fixture["inputs"]),
            injuries=[],
        )
        if schedule_time is not None:
            index.inputs["schedule"]["meta"]["time"] = schedule_time
        db = sqlite3.connect(":memory:")
        if revisions:
            for revision in self.fixture["scheduleRevisions"]:
                schedule.store_schedule_revision(
                    db,
                    {"games": copy.deepcopy(revision["games"]),
                     "teams": copy.deepcopy(revision["teams"]),
                     "season": revision["season"],
                     "source": revision["source"]},
                    source=revision["source"], known_from=revision["knownFrom"],
                    season=revision["season"], recorded_at=revision["knownFrom"],
                )
        index.db = db
        return index, db

    def _evidence(self, index, origin, target_date):
        return index.evidence(
            origin, target_date=target_date, policy="strict",
            include_team=True, include_schedule=True,
            include_role_events=True, include_injuries=True,
            scoring_weights=dict(self.fixture["scoringWeights"]),
            scoring_provenance="fixture_origin_identity",
            league=LEAGUE, season=SEASON,
        )

    def _identity(self, index, scenario, origin=None):
        origin = origin or scenario["origin"]
        evidence = self._evidence(index, origin, scenario["targetDate"])
        identity = replay.resolve_origin_identity(
            evidence, player_id=scenario["playerId"], game_id=scenario["gameId"],
            target_date=scenario["targetDate"])
        return evidence, identity

    def _case(self, evidence, scenario, target=None):
        target = target or {
            "player": scenario["playerId"], "game": scenario["gameId"],
            "date": scenario["targetDate"],
        }
        return mf.build_pregame_case(
            evidence, target, league=LEAGUE, season=SEASON,
            hmm_params=None, hmm_fit={"mode": "direct_test"},
            include_optional=False,
        )

    def _assert_expected(self, identity, expected, *, case=None, label=""):
        def fail(message):
            self.fail(f"{label}: {message}")

        self.assertEqual(identity.get("version"), replay.ORIGIN_IDENTITY_VERSION)
        for key, want in expected.items():
            if key in {"reasonsContains", "latestRevision",
                       "gradingTeamChanged", "gradingReasons"}:
                continue
            if identity.get(key) != want:
                fail(f"{key} got {identity.get(key)!r}, expected {want!r}")
        for reason in expected.get("reasonsContains", ()):
            if reason not in (identity.get("reasons") or []):
                fail(f"reason {reason!r} missing from {identity.get('reasons')!r}")
        json.dumps(identity, sort_keys=True)
        if case is None:
            return
        for key in FIXTURE_CASE_KEYS:
            if key not in expected:
                continue
            case_key = "targetScheduledTipoff" if key == "scheduledTipoff" else key
            if case.get(case_key) != expected[key]:
                fail(f"case {case_key} got {case.get(case_key)!r}, "
                     f"expected {expected[key]!r}")
        resolution = case["coverage"]["teamResolution"]
        for key in ("teamSource", "teamBasis", "membershipStatus",
                    "membershipVerified", "teamAvailability", "confirmed",
                    "scheduleReason"):
            if key not in expected:
                continue
            if resolution.get(key) != expected[key]:
                fail(f"coverage.teamResolution.{key} got "
                     f"{resolution.get(key)!r}, expected {expected[key]!r}")
        if "scheduleAuthoritative" in expected:
            self.assertEqual(case["coverage"]["schedule"]["authoritative"],
                             expected["scheduleAuthoritative"], label)
            self.assertEqual(resolution.get("scheduleAuthoritative"),
                             expected["scheduleAuthoritative"], label)
        if "scheduleReason" in expected:
            self.assertEqual(case["coverage"]["schedule"]["reason"],
                             expected["scheduleReason"], label)
        for reason in expected.get("reasonsContains", ()):
            if reason not in (case["coverage"]["reasons"] or []):
                fail(f"coverage reason {reason!r} missing from "
                     f"{case['coverage']['reasons']!r}")
        self.assertEqual(
            case["features"][mf.FEATURE_INDEX["origin_team_membership_verified"]],
            1.0 if (
                expected.get("membershipStatus") == "verified"
                if "membershipStatus" in expected
                else expected.get("team") is not None) else 0.0,
            label)
        self.assertNotIn("team_identity_outcome_fallback", mf.FEATURE_INDEX)
        self.assertNotIn("team_origin_confirmed", mf.FEATURE_INDEX)
        self.assertEqual(
            resolution.get("identityVersion"), replay.ORIGIN_IDENTITY_VERSION,
            label)

    def test_all_fixture_scenarios_resolve_expected_origin_identity(self):
        for scenario in self.fixture["scenarios"]:
            use_revisions = scenario["id"] in {
                "schedule_corrected_after_origin", "rescheduled_opponent"}
            index, db = self._make_index(
                revisions=use_revisions,
                schedule_time=scenario.get("scheduleKnownFrom"))
            try:
                evidence, identity = self._identity(index, scenario)
                case = self._case(evidence, scenario)
                self._assert_expected(identity, scenario["expected"],
                                      case=case, label=scenario["id"])
                if scenario["id"] == "schedule_after_origin_approximation":
                    self.assertFalse(identity["scheduleAuthoritative"])
                    self.assertIn("SCHEDULE_AFTER_ORIGIN_APPROXIMATION",
                                  case["approximations"])
                    for field in ("opponent", "homeAway", "scheduledTipoff"):
                        self.assertIsNone(identity[field])
                if "laterOrigin" in scenario:
                    later_evidence, later_identity = self._identity(
                        index, scenario, origin=scenario["laterOrigin"])
                    later_case = self._case(later_evidence, scenario)
                    self._assert_expected(
                        later_identity, scenario["laterExpected"], case=later_case,
                        label=scenario["id"] + "@later")
                    base_revision = EXPECTED_REVISIONS[
                        "2027-01-15T00:00:00+00:00"]
                    later_revision = EXPECTED_REVISIONS[
                        "2027-02-08T12:00:00+00:00"]
                    self.assertEqual(identity["scheduleRevisionId"],
                                     base_revision, scenario["id"])
                    self.assertEqual(later_identity["scheduleRevisionId"],
                                     later_revision, scenario["id"] + "@later")
                    if scenario["expected"].get("latestRevision") is False:
                        self.assertNotEqual(identity["scheduleRevisionId"],
                                            later_revision, scenario["id"])
                if "outcome" in scenario:
                    outcome = {
                        "player": scenario["playerId"],
                        "game": scenario["gameId"],
                        "date": scenario["targetDate"],
                        **scenario["outcome"],
                    }
                    grading = replay.resolve_grading_target(
                        evidence, outcome, player_id=scenario["playerId"])
                    self.assertEqual(
                        grading["teamChanged"],
                        scenario["expected"]["gradingTeamChanged"],
                        scenario["id"])
                    self.assertEqual(grading["actualTeam"],
                                     scenario["outcome"]["team"], scenario["id"])
                    self.assertEqual(grading["actualOpponent"],
                                     scenario["outcome"]["opponent"], scenario["id"])
                    self.assertEqual(grading["forecastTeam"], identity["team"],
                                     scenario["id"])
                    self.assertEqual(grading["forecastOpponent"],
                                     identity["opponent"], scenario["id"])
                    for reason in scenario["expected"].get("gradingReasons", ()):
                        self.assertIn(reason, grading["exclusionReasons"],
                                      scenario["id"])
                    self.assertEqual(grading["usable"],
                                     not grading["exclusionReasons"],
                                     scenario["id"])
            finally:
                db.close()

    def test_schedule_revisions_and_team_absence_never_leak_tipoff(self):
        scenario = self.scenarios["schedule_corrected_after_origin"]
        index, db = self._make_index(revisions=True)
        try:
            _, early = self._identity(index, scenario)
            self.assertEqual(early["scheduleRevisionId"],
                             EXPECTED_REVISIONS["2027-01-15T00:00:00+00:00"])
            self.assertEqual(early["opponent"], "1610612747")
            self.assertEqual(early["homeAway"], 1.0)
            self.assertEqual(early["scheduledTipoff"],
                             "2027-02-10T00:30:00+00:00")
            self.assertTrue(early["confirmed"])

            _, late = self._identity(index, scenario,
                                     origin=scenario["laterOrigin"])
            self.assertEqual(late["scheduleRevisionId"],
                             EXPECTED_REVISIONS["2027-02-08T12:00:00+00:00"])
            self.assertEqual(late["team"], "1610612738")
            self.assertIsNone(late["opponent"])
            self.assertIsNone(late["homeAway"])
            self.assertIsNone(late["scheduledTipoff"])
            self.assertEqual(late["matchupStatus"], "unavailable")
            self.assertFalse(late["confirmed"])
            self.assertTrue(late["scheduleGameFound"])
            self.assertIn("ORIGIN_TEAM_ABSENT_FROM_SCHEDULED_MATCHUP",
                          late["reasons"])
            self.assertEqual(late["scheduleGame"]["gameId"], "0022700200")
        finally:
            db.close()

        rescheduled = self.scenarios["rescheduled_opponent"]
        index, db = self._make_index(revisions=True)
        try:
            _, early = self._identity(index, rescheduled)
            self.assertEqual(early["scheduleRevisionId"],
                             EXPECTED_REVISIONS["2027-01-15T00:00:00+00:00"])
            self.assertEqual(early["team"], "1610612747")
            self.assertEqual(early["opponent"], "1610612744")
            self.assertEqual(early["homeAway"], 1.0)
            self.assertEqual(early["scheduledTipoff"],
                             "2027-02-11T00:30:00+00:00")
            _, late = self._identity(index, rescheduled,
                                     origin=rescheduled["laterOrigin"])
            self.assertEqual(late["scheduleRevisionId"],
                             EXPECTED_REVISIONS["2027-02-08T12:00:00+00:00"])
            self.assertEqual(late["team"], "1610612747")
            self.assertEqual(late["opponent"], "1610612745")
            self.assertEqual(late["homeAway"], 1.0)
            self.assertEqual(late["scheduledTipoff"],
                             "2027-02-12T23:00:00+00:00")
            self.assertTrue(late["confirmed"])
        finally:
            db.close()

    def test_grading_exclusions_are_separate_from_origin_forecast_identity(self):
        scenario = self.scenarios["trade_reported_after_origin"]
        index, db = self._make_index()
        try:
            evidence, identity = self._identity(index, scenario)
            outcome = {
                "player": scenario["playerId"], "game": scenario["gameId"],
                "date": scenario["targetDate"], **scenario["outcome"],
            }
            grading = replay.resolve_grading_target(evidence, outcome)
            self.assertEqual(identity["team"], "1610612747")
            self.assertEqual(grading["forecastTeam"], "1610612747")
            self.assertEqual(grading["forecastOpponent"], "1610612744")
            self.assertEqual(grading["actualTeam"], "1610612744")
            self.assertEqual(grading["actualOpponent"], "1610612747")
            self.assertTrue(grading["teamChanged"])
            self.assertTrue(grading["teamMismatch"])
            self.assertTrue(grading["opponentMismatch"])
            self.assertFalse(grading["usable"])
            self.assertEqual(grading["exclusionReasons"],
                             ["TEAM_CHANGED_OR_ROSTER_UNAVAILABLE"])
            self.assertNotIn("TEAM_CHANGED_OR_ROSTER_UNAVAILABLE",
                             identity["reasons"])
            case = self._case(evidence, scenario)
            self.assertEqual(case["team"], "1610612747")
            self.assertNotIn("TEAM_CHANGED_OR_ROSTER_UNAVAILABLE",
                             case["coverage"]["reasons"])
        finally:
            db.close()

        ambiguous = self.scenarios["ambiguous_roster_snapshot_conflict"]
        index, db = self._make_index()
        try:
            evidence, _ = self._identity(index, ambiguous)
            grading = replay.resolve_grading_target(
                evidence, {"player": ambiguous["playerId"],
                           "game": ambiguous["gameId"],
                           "date": ambiguous["targetDate"],
                           "team": "1610612744", "opponent": "1610612747"})
            self.assertFalse(grading["usable"])
            self.assertIsNone(grading["forecastTeam"])
            self.assertIsNone(grading["forecastOpponent"])
            self.assertIn("ORIGIN_ROSTER_AMBIGUOUS", grading["exclusionReasons"])
            self.assertIn("TEAM_UNAVAILABLE", grading["exclusionReasons"])
        finally:
            db.close()

    def test_target_outcome_mutations_leave_pregame_case_unchanged(self):
        mutations = [
            {"team": "1610612744", "opponent": "1610612747"},
            {"team": "1610612738", "opponent": "1610612745"},
            {"team": None, "opponent": None},
            {"starter": True, "min": 48.0, "status": "played", "pts": 99,
             "fgm": 30, "fga": 50, "fg3m": 10, "fg3a": 20, "ftm": 19,
             "fta": 20, "oreb": 5, "dreb": 12, "ast": 14, "stl": 5,
             "blk": 4, "tov": 9, "pf": 0},
            {"starter": False, "min": 0.0, "status": "dnp", "pts": 0,
             "fgm": 0, "fga": 0, "fg3m": 0, "fg3a": 0, "ftm": 0, "fta": 0,
             "reason": "Coaches Decision"},
            {"boxScore": {"pts": 55, "min": 41}, "targetOutcome": {"status": "out"},
             "outcomeStatus": "final", "disciplineVerified": False},
        ]
        for scenario in self.fixture["scenarios"]:
            use_revisions = scenario["id"] in {
                "schedule_corrected_after_origin", "rescheduled_opponent"}
            index, db = self._make_index(
                revisions=use_revisions,
                schedule_time=scenario.get("scheduleKnownFrom"))
            try:
                origins = [scenario["origin"]]
                if "laterOrigin" in scenario:
                    origins.append(scenario["laterOrigin"])
                for origin in origins:
                    evidence = self._evidence(index, origin, scenario["targetDate"])
                    base_target = {
                        "player": scenario["playerId"],
                        "game": scenario["gameId"],
                        "date": scenario["targetDate"],
                    }
                    baseline = self._case(evidence, scenario, base_target)
                    for mutation in mutations:
                        target = {**base_target, **mutation}
                        mutated = self._case(evidence, scenario, target)
                        self.assertEqual(
                            baseline, mutated,
                            f"{scenario['id']}@{origin} mutation {mutation!r}")
                        self.assertEqual(baseline["features"],
                                         mutated["features"], scenario["id"])
                        self.assertEqual(baseline["missingness"],
                                         mutated["missingness"], scenario["id"])
                        self.assertEqual(baseline["seed"], mutated["seed"],
                                         scenario["id"])
                        self.assertEqual(baseline["caseId"], mutated["caseId"],
                                         scenario["id"])
                        self.assertEqual(baseline["coverage"],
                                         mutated["coverage"], scenario["id"])
                        self.assertEqual(baseline["approximations"],
                                         mutated["approximations"], scenario["id"])
                        self.assertEqual(baseline["unavailable"],
                                         mutated["unavailable"], scenario["id"])
            finally:
                db.close()

    def test_late_final_box_row_correction_cannot_change_origin_case(self):
        scenario = self.scenarios["genuine_origin_known_matchup"]
        base_index, base_db = self._make_index()
        mutated_histories = copy.deepcopy(self.histories)
        # Add a final target row whose identity/box/status contradict origin
        # evidence; it is published after the origin and must be excluded.
        mutated_histories.setdefault(scenario["playerId"], []).append({
            "player": scenario["playerId"], "game": scenario["gameId"],
            "date": scenario["targetDate"], "team": "1610612744",
            "opponent": "1610612745", "status": "dnp", "min": 0.0,
            "starter": False, "known_from": "2027-02-11T12:00:00+00:00",
            "current": True,
        })
        mutated_index, mutated_db = self._make_index(histories=mutated_histories)
        try:
            base_evidence = self._evidence(base_index, scenario["origin"],
                                           scenario["targetDate"])
            mutated_evidence = self._evidence(mutated_index, scenario["origin"],
                                              scenario["targetDate"])
            base_case = self._case(base_evidence, scenario)
            mutated_case = self._case(mutated_evidence, scenario)
            self.assertEqual(base_case, mutated_case)
            self.assertEqual(mutated_case["team"], "1610612738")
            self.assertEqual(mutated_case["opponent"], "1610612747")
        finally:
            base_db.close()
            mutated_db.close()

    def test_forecast_emission_and_fallback_are_invariant_to_target_outcome(self):
        mutations = [
            {"team": "1610612744", "opponent": "1610612747"},
            {"team": "1610612738", "opponent": "1610612745"},
            {"team": None, "opponent": None},
            {"starter": True, "min": 42.0, "status": "played", "pts": 70,
             "fgm": 25, "fga": 45, "fg3m": 9, "fg3a": 18, "ftm": 11,
             "fta": 12, "oreb": 4, "dreb": 10, "ast": 12, "stl": 4,
             "blk": 3, "tov": 8, "pf": 1},
        ]
        for scenario_id in (
                "genuine_origin_known_matchup",
                "trade_reported_after_origin",
                "schedule_after_origin_approximation",
                "zero_history_rookie_snapshot_identity",
                "unknown_identity_unavailable",
                "no_prior_scheduled_game"):
            scenario = self.scenarios[scenario_id]
            index, db = self._make_index(
                revisions=False,
                schedule_time=scenario.get("scheduleKnownFrom"))
            try:
                evidence = self._evidence(index, scenario["origin"],
                                          scenario["targetDate"])
                baseline = None
                for mutation in ([{}] + mutations):
                    target = {
                        "player": scenario["playerId"], "game": scenario["gameId"],
                        "date": scenario["targetDate"], **mutation,
                    }
                    identity = replay.resolve_origin_identity(
                        evidence, player_id=target["player"],
                        game_id=target["game"], target_date=target["date"])
                    game = replay.forecast_game_from_identity(
                        identity, game_id=target["game"],
                        target_date=target["date"])
                    player = replay.forecast_player_from_identity(
                        identity, target["player"])
                    seed = replay.deployment_seed(target["player"])
                    trace = {}
                    result = replay.production_forecast(
                        evidence, player_id=target["player"], game=game,
                        team=identity.get("team"),
                        opponent=identity.get("opponent"), player=player,
                        target_date=target["date"], n=24, seed=seed,
                        profile_cache={}, trace=trace)
                    snapshot = {
                        "game": game,
                        "player": player,
                        "seed": seed,
                        "forecastBasis": result.get("forecastBasis"),
                        "reasonCodes": result.get("reasonCodes"),
                        "projectedFpts": result.get("projectedFpts"),
                        "draws": list(result.get("_draws") or []),
                        "resultOpponent": result.get("opponent"),
                        "traceOpponentId": trace.get("opponentId"),
                        "traceContext": trace.get("context"),
                        "traceMatchup": trace.get("matchupApplied"),
                        "traceSeed": trace.get("seed"),
                    }
                    if baseline is None:
                        baseline = snapshot
                        if scenario_id == "genuine_origin_known_matchup":
                            self.assertEqual(game["home"], "1610612738")
                            self.assertEqual(game["away"], "1610612747")
                            self.assertEqual(game["tipoff"],
                                             "2027-02-10T00:30:00+00:00")
                            self.assertEqual(result["forecastBasis"],
                                             "assumes_playing")
                            self.assertEqual(trace["opponentId"], "1610612747")
                        elif scenario_id == "schedule_after_origin_approximation":
                            self.assertIsNone(game["home"])
                            self.assertIsNone(game["away"])
                            self.assertIsNone(game["tipoff"])
                            self.assertIsNone(result.get("opponent"))
                            self.assertIsNone(trace["opponentId"])
                            self.assertEqual(result["forecastBasis"],
                                             "assumes_playing")
                        elif scenario_id == "zero_history_rookie_snapshot_identity":
                            self.assertEqual(result["forecastBasis"],
                                             "unavailable")
                            self.assertIn("NO_PLAYED_HISTORY",
                                          result.get("reasonCodes") or [])
                        elif scenario_id == "unknown_identity_unavailable":
                            self.assertEqual(result["forecastBasis"],
                                             "unavailable")
                            self.assertIsNone(trace["opponentId"])
                    else:
                        self.assertEqual(
                            snapshot, baseline,
                            f"{scenario_id} mutation {mutation!r}")
            finally:
                db.close()

    def test_identity_api_accepts_only_origin_identity_inputs(self):
        scenario = self.scenarios["genuine_origin_known_matchup"]
        index, db = self._make_index()
        try:
            evidence = self._evidence(index, scenario["origin"],
                                      scenario["targetDate"])
            with self.assertRaises(TypeError):
                replay.resolve_origin_identity(
                    evidence, player_id=scenario["playerId"],
                    game_id=scenario["gameId"],
                    target_date=scenario["targetDate"],
                    outcome={"team": "1610612744"})
            identity = replay.resolve_origin_identity(
                evidence, player_id=scenario["playerId"],
                game_id=scenario["gameId"], target_date=scenario["targetDate"])
            required = {
                "version", "playerId", "gameId", "targetDate", "origin",
                "team", "teamAbbr", "teamSource", "teamBasis",
                "membershipStatus", "membershipVerified", "teamAvailability",
                "rosterTeamAtOrigin", "rosterSnapshotIssuedAt", "teamProvenance",
                "opponent", "opponentAbbr", "opponentSource", "homeAway",
                "homeAwaySource", "scheduledTipoff", "scheduleSource",
                "scheduleKnownFrom", "scheduleRevisionId",
                "scheduleStrictProspective", "scheduleAuthoritative",
                "scheduleReason", "scheduleEvidenceReason",
                "scheduleApproximations", "scheduleGameFound", "scheduleGame",
                "confirmed", "teamConfirmedBySchedule", "matchupStatus",
                "reasons", "provisional", "provenance",
            }
            self.assertTrue(required.issubset(identity.keys()))
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
