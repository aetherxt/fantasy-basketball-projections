"""Regression tests for origin identity."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import copy
import json
import sqlite3
import tempfile
import unittest

from . import ml_components as mc
from . import ml_features as mf
from . import ml_forest as ff
from . import ml_replay as mr
from . import replay_origin as replay
from . import schedule


# Origin identity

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


# Origin feature audit

A12A_FIXTURE = (
    Path(__file__).resolve().parent / "fixtures" / "goal_corrective_a12a"
    / "origin_identity_fixture.json"
)
PART2_FIXTURE = (
    Path(__file__).resolve().parent / "fixtures" / "part2_task1"
    / "feature_fixture.json"
)


def load_a12a_fixture():
    return json.loads(A12A_FIXTURE.read_text(encoding="utf-8"))


class _A12aFixtureHarness:
    def __init__(self):
        self.fixture = load_a12a_fixture()
        histories = defaultdict(list)
        for row in self.fixture["appearances"]:
            histories[str(row["player"])].append(dict(row))
        self.histories = dict(histories)
        self.snapshots = [
            {"league": item["league"], "roster": item["roster"],
             "issued": item["issued"], "body": copy.deepcopy(item["body"])}
            for item in self.fixture["snapshots"]
        ]
        self.scenarios = {item["id"]: item for item in self.fixture["scenarios"]}

    def make_index(self, scenario=None, *, revisions=False, schedule_time=None):
        index = replay.EvidenceIndex.from_data(
            copy.deepcopy(self.histories),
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
                    season=revision["season"], recorded_at=revision["knownFrom"])
        index.db = db
        return index, db

    def evidence(self, index, scenario, origin=None):
        origin = origin or scenario["origin"]
        return index.evidence(
            origin, target_date=scenario["targetDate"], policy="strict",
            include_team=True, include_schedule=True, include_role_events=True,
            include_injuries=True,
            scoring_weights=dict(self.fixture["scoringWeights"]),
            scoring_provenance="origin_known_scoring_identity",
            league="fixture-origin-identity", season="2027")

    def case(self, evidence, scenario, target=None, **kwargs):
        target = target or {
            "player": scenario["playerId"], "game": scenario["gameId"],
            "date": scenario["targetDate"],
        }
        return mf.build_pregame_case(
            evidence, target, league="fixture-origin-identity", season="2027",
            hmm_params=None, hmm_fit={"mode": "direct_test"},
            include_optional=False, **kwargs)


class FeatureSchemaLeakAuditTest(unittest.TestCase):
    def test_leak_audit_fixture_contract_matches_schema(self):
        path = (
            Path(__file__).resolve().parent / "fixtures"
            / "goal_corrective_a12b" / "leak_audit_fixture.json")
        fixture = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(fixture["fixtureVersion"],
                         "goal-corrective-a12b-leak-audit-fixture-1")
        self.assertEqual(fixture["contractVersion"],
                         mf.FEATURE_CONTRACT_VERSION)
        contract = fixture["featureContract"]
        self.assertEqual(contract["featureVersion"], mf.FEATURE_VERSION)
        self.assertEqual(contract["featureColumnsSha256"],
                         mf.feature_columns_sha256())
        self.assertEqual(contract["featureVectorLength"],
                         len(mf.FEATURE_COLUMNS))
        self.assertEqual(contract["retiredLeakedColumns"],
                         list(mf.LEAKED_FEATURE_COLUMNS))
        self.assertTrue(all(
            name not in mf.FEATURE_INDEX
            for name in fixture["retiredLeakFlagAudit"]["leakedFeatureColumns"]))
        self.assertEqual(
            fixture["cohortScenarioExpectations"][
                "schedule_after_origin_approximation"]["cohort"],
            "diagnostic_retrospective_schedule_unavailable")
        self.assertTrue(fixture["outcomeMutationInvariants"][
            "invariantPregameFields"])

    def test_schema_retires_leaked_columns_and_versions_contract(self):
        self.assertEqual(mf.FEATURE_VERSION, "pit-ml-features-2")
        self.assertEqual(mf.DATASET_VERSION, "part2-task1-feature-dataset-2")
        self.assertEqual(mf.FEATURE_CONTRACT_VERSION,
                         "origin-only-feature-contract-1")
        self.assertEqual(mf.LEAKED_FEATURE_COLUMNS,
                         ("team_origin_confirmed",
                          "team_identity_outcome_fallback"))
        self.assertEqual(mf.LEGACY_LEAKED_FEATURE_VERSIONS,
                         ("pit-ml-features-1",))
        self.assertEqual(len(mf.FEATURE_COLUMNS), 283)
        self.assertEqual(len(set(mf.FEATURE_COLUMNS)), 283)
        for leaked in mf.LEAKED_FEATURE_COLUMNS:
            self.assertNotIn(leaked, mf.FEATURE_INDEX)
        for column in mf.ORIGIN_ONLY_CONFIDENCE_COLUMNS:
            self.assertIn(column, mf.FEATURE_INDEX)
        descriptor = mf.feature_contract_descriptor()
        self.assertEqual(descriptor["featureVersion"], mf.FEATURE_VERSION)
        self.assertEqual(descriptor["featureColumnsSha256"],
                         mf.feature_columns_sha256())
        self.assertEqual(mf.FEATURE_GROUPS["game_state"], (
            "forecast_lead_hours", "target_scheduled_tipoff_known",
            "rest_days_gap", "back_to_back", "home_away", "home_away_known",
            "target_team_known", "target_opponent_known",
            "origin_schedule_matchup_confirmed",
            "origin_team_membership_verified", "status_reported",
            "known_status_out", "known_status_doubtful",
            "known_status_questionable", "known_status_other",
            "status_override",
        ))

    def test_fixture_dataset_column_source_and_missingness_audit(self):
        package = mf.load_fixture_package(PART2_FIXTURE)
        dataset = mf.build_fixture_dataset(package, "fixture_primary")
        audit = mf.audit_feature_dataset(dataset)
        self.assertEqual(audit["featureVersion"], "pit-ml-features-2")
        self.assertEqual(audit["caseCount"], 15)
        self.assertTrue(audit["columnsMatchCurrentSchema"])
        leak = audit["columnLeakAudit"]
        self.assertEqual(leak["leakedFeatureColumnsPresent"], [])
        self.assertEqual(leak["teamSourceOutcomeIdentityFallbackCases"], 0)
        self.assertEqual(leak["opponentSourceOutcomeIdentityFallbackCases"], 0)
        self.assertEqual(leak["casesWithForbiddenOutcomeKeys"], {})
        self.assertEqual(leak["coverageTeamResolutionOutcomeKeysCases"], 0)
        self.assertEqual(leak["coverageTeamResolutionActualIdentityKeysCases"], 0)
        self.assertEqual(audit["sourceCounts"]["teamSource"], {
            "origin_history": 13, "origin_trade_event": 2})
        self.assertEqual(audit["sourceCounts"]["opponentSource"], {
            "origin_schedule": 15})
        self.assertEqual(audit["sourceCounts"]["originScheduleConfirmed"],
                         {"true": 15})
        self.assertIn("lead_0_48h", audit["strataCounts"]["leadBucket"])
        self.assertTrue(audit["strataCounts"]["restBucket"])
        self.assertLessEqual(
            set(audit["strataCounts"]["restBucket"]),
            {"back_to_back", "short_rest_2_3", "normal_rest_4_plus",
             "unknown_rest"})
        self.assertIn("no_known_recent_trade",
                      audit["strataCounts"]["tradeBucket"])
        self.assertIn("rookie_1_4_games",
                      audit["strataCounts"]["rookieBucket"])
        self.assertIn("experienced_5_plus_games",
                      audit["strataCounts"]["rookieBucket"])
        self.assertGreater(audit["grading"]["gradingRecords"], 0)
        self.assertEqual(audit["identityFlags"].get("forecastOpportunity", 0), 0)
        # Structured outcome/grading identity is separate from pregame cases.
        for case in dataset["cases"]:
            self.assertNotIn("grading", case)
            self.assertNotIn("actualTeam", case)
            self.assertNotIn("outcomeTeam", case)
            self.assertFalse(case["caseUniverse"]["forecastOpportunity"])
            self.assertIs(case["caseUniverse"]["retrospectiveMatchedCohort"], True)
            mf.validate_feature_case(case)
        self.assertGreater(audit["grading"]["gradingExcludedCases"], 0)
        self.assertIn("TEAM_CHANGED_OR_ROSTER_UNAVAILABLE",
                      audit["grading"]["gradingExclusionReasons"])


class OriginOnlyScenarioCohortTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.harness = _A12aFixtureHarness()

    def _scenario_case(self, scenario_id, origin=None):
        scenario = self.harness.scenarios[scenario_id]
        revisions = scenario_id in {
            "schedule_corrected_after_origin", "rescheduled_opponent"}
        index, db = self.harness.make_index(
            revisions=revisions,
            schedule_time=scenario.get("scheduleKnownFrom"))
        try:
            evidence = self.harness.evidence(index, scenario, origin=origin)
            case = self.harness.case(evidence, scenario)
            return case, evidence
        finally:
            db.close()

    def test_genuine_origin_matchup_provides_team_context(self):
        case, _ = self._scenario_case("genuine_origin_known_matchup")
        self.assertEqual(case["team"], "1610612738")
        self.assertEqual(case["opponent"], "1610612747")
        self.assertEqual(case["homeAway"], 1.0)
        self.assertEqual(case["targetScheduledTipoff"],
                         "2027-02-10T00:30:00+00:00")
        f = lambda name: case["features"][mf.FEATURE_INDEX[name]]
        self.assertEqual(f("target_team_known"), 1.0)
        self.assertEqual(f("target_opponent_known"), 1.0)
        self.assertEqual(f("home_away_known"), 1.0)
        self.assertEqual(f("origin_schedule_matchup_confirmed"), 1.0)
        self.assertEqual(f("origin_team_membership_verified"), 1.0)
        self.assertEqual(f("context_available"), 1.0)
        self.assertEqual(f("context_sample_games_team"), 6.0)
        self.assertEqual(f("context_sample_games_opponent"), 6.0)
        self.assertIsNotNone(f("team_pace"))
        self.assertIsNotNone(f("opponent_pace"))
        self.assertIsNotNone(f("context_estimated_pace"))
        self.assertEqual(case["coverage"]["teamResolution"]["teamSource"],
                         "origin_history")
        self.assertTrue(case["coverage"]["teamResolution"][
            "originScheduleConfirmed"])
        self.assertEqual(case["caseUniverse"]["cohort"],
                         "origin_known_authoritative_matchup")
        self.assertFalse(case["caseUniverse"]["diagnosticRetrospective"])
        # Historical final outcomes selected the retrospective target; they
        # cannot manufacture a forecast opportunity or authoritative claim.
        self.assertFalse(case["caseUniverse"]["forecastOpportunity"])
        self.assertTrue(case["caseUniverse"]["retrospectiveMatchedCohort"])
        self.assertFalse(case["caseUniverse"]["authoritativeTeamClaimEligible"])
        self.assertFalse(case["caseUniverse"]["authoritativeMatchupClaimEligible"])

    def test_schedule_after_origin_approximation_is_not_authoritative(self):
        case, _ = self._scenario_case("schedule_after_origin_approximation")
        self.assertEqual(case["team"], "1610612747")
        self.assertIsNone(case["opponent"])
        self.assertIsNone(case["homeAway"])
        self.assertIsNone(case["targetScheduledTipoff"])
        f = lambda name: case["features"][mf.FEATURE_INDEX[name]]
        self.assertEqual(f("target_team_known"), 1.0)
        self.assertEqual(f("target_opponent_known"), 0.0)
        self.assertEqual(f("home_away_known"), 0.0)
        self.assertEqual(f("origin_schedule_matchup_confirmed"), 0.0)
        self.assertEqual(f("origin_team_membership_verified"), 1.0)
        self.assertEqual(f("context_available"), 0.0)
        self.assertIsNone(f("context_estimated_pace"))
        self.assertIsNone(f("opponent_pace"))
        self.assertEqual(f("forecast_lead_hours"), None)
        self.assertIn("SCHEDULE_AFTER_ORIGIN_APPROXIMATION",
                      case["approximations"])
        self.assertEqual(case["coverage"]["schedule"]["reason"],
                         "SCHEDULE_AFTER_ORIGIN_PROVISIONAL")
        self.assertFalse(case["coverage"]["schedule"]["authoritative"])
        self.assertEqual(case["caseUniverse"]["cohort"],
                         "diagnostic_retrospective_schedule_unavailable")
        self.assertTrue(case["caseUniverse"]["diagnosticRetrospective"])
        self.assertFalse(case["caseUniverse"]["originMatchupCertified"])
        self.assertFalse(case["caseUniverse"]["authoritativeTeamClaimEligible"])
        self.assertFalse(case["caseUniverse"]["authoritativeMatchupClaimEligible"])
        self.assertFalse(case["caseUniverse"]["authoritativeActivationEligible"])
        flags = case["missingnessFlags"]
        self.assertTrue(flags["schedule_non_authoritative"])
        self.assertTrue(flags["opponent_unknown"])
        self.assertTrue(flags["home_away_missing"])
        self.assertTrue(flags["scheduled_tipoff_missing"])
        self.assertTrue(flags["context_missing"])
        self.assertTrue(flags["diagnostic_retrospective"])

    def test_rescheduled_and_corrected_schedule_use_origin_revision(self):
        rescheduled = self.harness.scenarios["rescheduled_opponent"]
        early, _ = self._scenario_case("rescheduled_opponent")
        later, _ = self._scenario_case(
            "rescheduled_opponent", origin=rescheduled["laterOrigin"])
        self.assertEqual(early["opponent"], "1610612744")
        self.assertEqual(later["opponent"], "1610612745")
        self.assertNotEqual(early["targetScheduledTipoff"],
                            later["targetScheduledTipoff"])
        self.assertEqual(
            early["features"][mf.FEATURE_INDEX["origin_schedule_matchup_confirmed"]],
            1.0)
        self.assertEqual(
            later["features"][mf.FEATURE_INDEX["origin_schedule_matchup_confirmed"]],
            1.0)
        corrected = self.harness.scenarios["schedule_corrected_after_origin"]
        early_c, _ = self._scenario_case("schedule_corrected_after_origin")
        later_c, _ = self._scenario_case(
            "schedule_corrected_after_origin",
            origin=corrected["laterOrigin"])
        self.assertEqual(early_c["opponent"], "1610612747")
        self.assertIsNone(later_c["opponent"])
        self.assertIsNone(later_c["targetScheduledTipoff"])
        self.assertIn("ORIGIN_TEAM_ABSENT_FROM_SCHEDULED_MATCHUP",
                      later_c["coverage"]["reasons"])
        self.assertEqual(later_c["caseUniverse"]["cohort"],
                         "diagnostic_retrospective_matchup_unavailable")
        self.assertFalse(
            later_c["features"][
                mf.FEATURE_INDEX["origin_schedule_matchup_confirmed"]])
        self.assertEqual(
            later_c["features"][mf.FEATURE_INDEX["context_available"]], 0.0)

    def test_trade_before_and_after_origin_and_grading_separation(self):
        known, evidence = self._scenario_case(
            "trade_known_before_origin_after_effective")
        self.assertEqual(known["coverage"]["teamResolution"]["teamSource"],
                         "origin_trade_event")
        self.assertEqual(
            known["features"][mf.FEATURE_INDEX["origin_team_membership_verified"]],
            1.0)
        after_scenario = self.harness.scenarios["trade_reported_after_origin"]
        after_case, after_evidence = self._scenario_case(
            "trade_reported_after_origin")
        self.assertEqual(after_case["team"], "1610612747")
        self.assertNotIn("TEAM_CHANGED_OR_ROSTER_UNAVAILABLE",
                         after_case["coverage"]["reasons"])
        outcome = {
            "player": after_scenario["playerId"],
            "game": after_scenario["gameId"],
            "date": after_scenario["targetDate"],
            **after_scenario["outcome"],
        }
        grading = mf.build_grading_record(
            after_evidence, outcome, player_id=outcome["player"])
        self.assertEqual(grading["forecastTeam"], "1610612747")
        self.assertEqual(grading["actualTeam"], "1610612744")
        self.assertTrue(grading["teamChanged"])
        self.assertTrue(grading["teamMismatch"])
        self.assertFalse(grading["usable"])
        self.assertEqual(grading["exclusionReasons"],
                         ["TEAM_CHANGED_OR_ROSTER_UNAVAILABLE"])
        precomputed = mf.build_grading_record(
            after_evidence, outcome, player_id=outcome["player"],
            precomputed_case=after_case)
        for key in ("actualTeam", "actualOpponent", "forecastTeam",
                    "forecastOpponent", "teamChanged", "teamMismatch",
                    "opponentMismatch", "exclusionReasons", "usable"):
            self.assertEqual(grading[key], precomputed[key], key)

    def test_ambiguous_roster_zero_history_rookie_and_no_scheduled_game(self):
        ambiguous, evidence_a = self._scenario_case(
            "ambiguous_roster_snapshot_conflict")
        self.assertIsNone(ambiguous["team"])
        self.assertEqual(ambiguous["coverage"]["teamResolution"]
                         ["membershipStatus"], "ambiguous")
        self.assertEqual(ambiguous["caseUniverse"]["cohort"],
                         "diagnostic_retrospective_ambiguous_identity")
        self.assertTrue(ambiguous["caseUniverse"]["diagnosticRetrospective"])
        self.assertEqual(
            ambiguous["features"][
                mf.FEATURE_INDEX["origin_team_membership_verified"]], 0.0)
        self.assertTrue(ambiguous["missingnessFlags"]["team_membership_ambiguous"])
        self.assertFalse(ambiguous["caseUniverse"]["authoritativeTeamClaimEligible"])
        grading = mf.build_grading_record(
            evidence_a, {"player": "unused", "game": "0022700200",
                         "date": "2027-02-10", "team": "1610612744",
                         "opponent": "1610612747"},
            player_id=self.harness.scenarios[
                "ambiguous_roster_snapshot_conflict"]["playerId"])
        self.assertFalse(grading["usable"])
        self.assertIn("ORIGIN_ROSTER_AMBIGUOUS", grading["exclusionReasons"])

        rookie, _ = self._scenario_case("zero_history_rookie_snapshot_identity")
        self.assertIsNotNone(rookie["team"])
        self.assertEqual(rookie["coverage"]["teamResolution"]
                         ["membershipStatus"], "provisional")
        self.assertEqual(rookie["caseUniverse"]["cohort"],
                         "diagnostic_retrospective_provisional_identity")
        self.assertTrue(rookie["caseUniverse"]["diagnosticRetrospective"])
        self.assertEqual(rookie["features"][mf.FEATURE_INDEX["history_zero"]], 1.0)
        self.assertEqual(
            rookie["features"][mf.FEATURE_INDEX["origin_team_membership_verified"]],
            0.0)
        self.assertTrue(rookie["missingnessFlags"]["team_membership_provisional"])
        self.assertTrue(rookie["missingnessFlags"]["zero_history"])

        no_game, _ = self._scenario_case("no_prior_scheduled_game")
        self.assertIsNotNone(no_game["team"])
        self.assertIsNone(no_game["opponent"])
        self.assertIsNone(no_game["targetScheduledTipoff"])
        self.assertIn("NO_SCHEDULED_GAME_AT_ORIGIN",
                      no_game["coverage"]["reasons"])
        self.assertEqual(no_game["caseUniverse"]["cohort"],
                         "diagnostic_retrospective_matchup_unavailable")
        self.assertEqual(
            no_game["features"][mf.FEATURE_INDEX["origin_team_membership_verified"]],
            1.0)
        self.assertEqual(
            no_game["features"][mf.FEATURE_INDEX["origin_schedule_matchup_confirmed"]],
            0.0)
        self.assertEqual(
            no_game["features"][mf.FEATURE_INDEX["context_available"]], 0.0)
        self.assertFalse(no_game["caseUniverse"]["authoritativeMatchupClaimEligible"])

    def test_case_classification_applies_origin_universe_and_provenance(self):
        scenario = self.harness.scenarios["genuine_origin_known_matchup"]
        index, db = self.harness.make_index(
            schedule_time=scenario.get("scheduleKnownFrom"))
        try:
            evidence = self.harness.evidence(index, scenario)
            targets = mf.origin_known_player_game_targets(
                evidence, target_date=scenario["targetDate"])
            self.assertTrue(targets)
            origin = replay.canonical_origin(scenario["origin"])
            target = targets[0]
            case = mf.build_pregame_case(
                evidence, target, league="fixture-origin-identity",
                season="2027", hmm_params=None,
                hmm_fit={"mode": "direct_test"}, include_optional=False,
                candidate_source="origin_known_player_game_universe",
                revision_aware=True, allow_diagnostic_inputs=True)
            # Revision-aware builder produces authoritative provenance when
            # fixture evidence has recorded origin timestamps; if any fixture
            # input is date-only, keep it diagnostic but still require the
            # independent universe component.
            universe = mf.validate_case_universe(
                case, origin=origin, player_id=target["player"],
                game_id=target["game"], target_date=target["date"])
            self.assertTrue(universe["eligibleAuthoritative"])
            # C01: a scoring/appearances-only replacement is not authoritative
            # for a case whose features consume schedule, identity and context
            # evidence.  Build a structurally source-complete provenance for
            # the scenario feature row (the fixture harness's default scoring
            # snapshot has no dated origin snapshot and is deliberately
            # non-authoritative) to exercise authoritative classification.
            incomplete = mf.make_case_input_provenance(
                [{"source": "appearances",
                  "revisionId": f"origin-universe:{target['player']}:{origin}",
                  "availableAt": "2027-01-14T12:00:00+00:00",
                  "evidenceQuality": "recorded_observation"}],
                origin=origin, player_id=target["player"],
                game_id=target["game"], target_date=target["date"])
            incomplete_case = copy.deepcopy(case)
            incomplete_case["inputProvenance"] = incomplete
            incomplete_result = mr._classify_case_input(incomplete_case)
            self.assertNotEqual(incomplete_result["category"], "authoritative")
            self.assertFalse(incomplete_result["eligibleAuthoritative"])
            self.assertTrue(
                any("missing_required_input_source" in str(reason)
                    or "required_input_sources_incomplete" in str(reason)
                    or "missing_source_availability_record" in str(reason)
                    for reason in incomplete_result["inputReasons"]))
            from .test_ml_counts_oof import (
                source_complete_provenance_for_case)
            case = copy.deepcopy(case)
            case["inputProvenance"] = source_complete_provenance_for_case(case)
            classification = mr._classify_case_input(case)
            self.assertEqual(classification["category"], "authoritative",
                             (classification["inputReasons"],
                              classification["universeReasons"]))
            self.assertTrue(classification["eligibleAuthoritative"])
            self.assertEqual(classification["inputReasons"], [])
            self.assertEqual(classification["universeReasons"], [])
            # Flipping only the aggregate provenance authority flag fails.
            tampered = copy.deepcopy(case)
            tampered["inputProvenance"]["authoritative"] = False
            tampered["inputProvenance"]["diagnosticOnly"] = True
            tampered["inputProvenance"]["cohortTag"] = (
                "diagnostic_non_authoritative")
            tampered_result = mr._classify_case_input(tampered)
            self.assertNotEqual(tampered_result["category"], "authoritative")
            self.assertFalse(tampered_result["eligibleAuthoritative"])
            self.assertIn("inconsistent_authoritative_flag",
                          tampered_result["inputReasons"])
            # An outcome-derived retrospective target is conditional
            # diagnostic only even with authoritative input timestamps.
            retro = copy.deepcopy(case)
            retro_universe = mf.make_origin_universe_record(
                target_identification_source="historical_final_outcome_target")
            retro["caseUniverse"] = retro_universe
            retro["coverage"] = mf.make_origin_universe_coverage(
                retro_universe, team=case["team"],
                opponent=case["opponent"])
            retro["inputProvenance"] = source_complete_provenance_for_case(
                retro)
            retro_result = mr._classify_case_input(retro)
            self.assertEqual(retro_result["category"],
                             "diagnostic_non_authoritative")
            self.assertFalse(retro_result["eligibleAuthoritative"])
            self.assertTrue(retro_result["eligibleDiagnostic"])
            self.assertTrue(retro_result["inputEligibleAuthoritative"])
            self.assertFalse(retro_result["universeEligibleAuthoritative"])
            # Explicit forecastOpportunity=False/activation=False fail gate.
            ineligible = copy.deepcopy(case)
            ineligible["caseUniverse"]["forecastOpportunity"] = False
            ineligible["caseUniverse"][
                "authoritativeActivationEligible"] = False
            ineligible["coverage"]["caseUniverse"] = copy.deepcopy(
                ineligible["caseUniverse"])
            ineligible["inputProvenance"] = source_complete_provenance_for_case(
                ineligible)
            ineligible_result = mr._classify_case_input(ineligible)
            self.assertFalse(ineligible_result["eligibleAuthoritative"])
            self.assertNotEqual(ineligible_result["category"], "authoritative")
            self.assertTrue(ineligible_result["inputEligibleAuthoritative"])
            self.assertFalse(ineligible_result["universeEligibleAuthoritative"])
        finally:
            db.close()

    def test_origin_universe_candidate_requires_authoritative_roster_and_schedule(self):
        origin = "2027-01-15T12:00:00+00:00"
        histories = {"900900": [{
            "player": "900900", "game": "0022700001", "date": "2027-01-10",
            "team": "1610612738", "opponent": "1610612745",
            "status": "played", "min": 24.0, "starter": True,
            "fgm": 4, "fga": 8, "fg3m": 1, "fg3a": 2, "ftm": 2, "fta": 2,
            "oreb": 1, "dreb": 3, "ast": 2, "stl": 1, "blk": 0, "tov": 1,
            "pf": 2, "tf": 0, "ff": 0,
            "known_from": "2027-01-11T12:00:00+00:00"}]}
        schedule_payload = {
            "available": True, "source": "synthetic_origin_schedule",
            "knownFrom": "2027-01-15T00:00:00+00:00", "revisionId": "sched-1",
            "strictProspective": True, "approximations": [],
            "games": [{
                "gameId": "0022700100", "id": "0022700100",
                "date": "2027-01-16", "home": "1610612738",
                "away": "1610612747", "tipoff": "2027-01-16T00:30:00+00:00",
            }],
            "teams": {},
        }

        def evidence_for(schedule_known):
            payload = copy.deepcopy(schedule_payload)
            payload["knownFrom"] = schedule_known
            return {
                "origin": origin, "informationCutoff": origin,
                "knownDateBound": "2027-01-15",
                "histories": copy.deepcopy(histories),
                "teamRows": [], "teamHistory": None, "roleEvents": {},
                "injuries": {}, "opportunityFeatures": [],
                "schedule": payload,
                "scoring": {"pts": 1.0}, "scoringVersion": "score-test",
                "scoringProvenance": {"source": "synthetic"},
                "approximations": [], "unavailable": [],
                "peopleAtOrigin": {"900900": {"nbaTeamId": "1610612738"}},
                "teamIdByAbbr": {"BOS": "1610612738", "LAL": "1610612747"},
                "teamAbbrById": {"1610612738": "BOS", "1610612747": "LAL"},
                "teamDomain": ["1610612738", "1610612747"],
                "sources": {"identity": {"snapshotIssuedAt": "2027-01-14T00:00:00+00:00"}},
            }

        authoritative = evidence_for("2027-01-15T00:00:00+00:00")
        targets = mf.origin_known_player_game_targets(
            authoritative, target_date="2027-01-16")
        self.assertEqual(len(targets), 1)
        self.assertEqual(targets[0]["player"], "900900")
        case = mf.build_pregame_case(
            authoritative, targets[0], league="fixture-league", season="2027",
            scoring_version="score-test", scoring_weights={"pts": 1.0},
            hmm_params=None, hmm_fit={"mode": "direct_test"},
            include_optional=False,
            candidate_source="origin_known_player_game_universe")
        self.assertEqual(case["team"], "1610612738")
        self.assertEqual(case["opponent"], "1610612747")
        self.assertTrue(case["caseUniverse"]["forecastOpportunity"])
        self.assertTrue(case["caseUniverse"]["authoritativeTeamClaimEligible"])
        self.assertTrue(case["caseUniverse"]["authoritativeMatchupClaimEligible"])
        self.assertTrue(case["caseUniverse"]["authoritativeActivationEligible"])
        self.assertEqual(
            case["features"][mf.FEATURE_INDEX["origin_schedule_matchup_confirmed"]],
            1.0)
        self.assertEqual(
            case["features"][mf.FEATURE_INDEX["target_opponent_known"]], 1.0)

        # Schedule fetched after origin is non-authoritative and cannot create
        # an origin-universe opportunity or authoritative matchup claim.
        late_schedule = evidence_for("2027-01-16T00:00:00+00:00")
        self.assertEqual(mf.origin_known_player_game_targets(
            late_schedule, target_date="2027-01-16"), [])
        late_case = mf.build_pregame_case(
            late_schedule, {
                "player": "900900", "game": "0022700100",
                "date": "2027-01-16"},
            league="fixture-league", season="2027",
            scoring_version="score-test", scoring_weights={"pts": 1.0},
            hmm_params=None, hmm_fit={"mode": "direct_test"},
            include_optional=False,
            candidate_source="origin_known_player_game_universe")
        self.assertIsNone(late_case["opponent"])
        self.assertFalse(late_case["caseUniverse"]["forecastOpportunity"])
        self.assertFalse(late_case["caseUniverse"]["originMatchupCertified"])
        self.assertFalse(
            late_case["caseUniverse"]["authoritativeMatchupClaimEligible"])
        self.assertEqual(
            late_case["features"][
                mf.FEATURE_INDEX["origin_schedule_matchup_confirmed"]], 0.0)
        self.assertIn("SCHEDULE_AFTER_ORIGIN_APPROXIMATION",
                      late_case["approximations"])


class OutcomeMutationAndGradingInvariantTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.harness = _A12aFixtureHarness()

    def test_mutating_target_outcome_leaves_only_grading_record_changed(self):
        mutations = [
            {"team": "1610612744", "opponent": "1610612745"},
            {"team": None, "opponent": None},
            {"starter": False, "min": 0.0, "status": "dnp", "pts": 0,
             "fgm": 0, "fga": 0, "fg3m": 0, "fg3a": 0, "ftm": 0, "fta": 0},
            {"starter": True, "min": 44.0, "status": "played", "pts": 61,
             "fgm": 22, "fga": 35, "fg3m": 8, "fg3a": 15, "ftm": 9,
             "fta": 10, "oreb": 4, "dreb": 11, "ast": 13, "stl": 4,
             "blk": 3, "tov": 7, "pf": 1,
             "boxScore": {"pts": 61, "min": 44}},
        ]
        for scenario_id in (
                "genuine_origin_known_matchup",
                "trade_reported_after_origin",
                "ambiguous_roster_snapshot_conflict",
                "zero_history_rookie_snapshot_identity",
                "schedule_after_origin_approximation",
                "no_prior_scheduled_game"):
            scenario = self.harness.scenarios[scenario_id]
            index, db = self.harness.make_index(
                schedule_time=scenario.get("scheduleKnownFrom"))
            try:
                evidence = self.harness.evidence(index, scenario)
                base_target = {
                    "player": scenario["playerId"],
                    "game": scenario["gameId"],
                    "date": scenario["targetDate"],
                }
                baseline = self.harness.case(evidence, scenario, base_target)
                base_outcome = {
                    **base_target, "team": "1610612738",
                    "opponent": "1610612747", "status": "played",
                    "min": 30.0, "_known_from": "2027-02-11T00:00:00+00:00",
                }
                for mutation in mutations:
                    mutated = self.harness.case(
                        evidence, scenario, {**base_target, **mutation})
                    self.assertEqual(baseline, mutated, scenario_id)
                    self.assertEqual(baseline["features"], mutated["features"])
                    self.assertEqual(baseline["missingness"],
                                     mutated["missingness"])
                    self.assertEqual(baseline["seed"], mutated["seed"])
                    self.assertEqual(baseline["caseId"], mutated["caseId"])
                    self.assertEqual(baseline["coverage"],
                                     mutated["coverage"])
                    self.assertEqual(baseline["caseUniverse"],
                                     mutated["caseUniverse"])
                    self.assertEqual(baseline["approximations"],
                                     mutated["approximations"])
                    grading_before = mf.build_grading_record(
                        evidence, base_outcome, player_id=base_target["player"])
                    grading_after = mf.build_grading_record(
                        evidence, {**base_outcome, **mutation},
                        player_id=base_target["player"])
                    if baseline["team"] is not None and mutation.get("team"):
                        self.assertNotEqual(
                            grading_before["actualTeam"],
                            grading_after["actualTeam"])
            finally:
                db.close()

    def test_fixture_dataset_mutation_only_changes_outcome_grading_labels(self):
        package = mf.load_fixture_package(PART2_FIXTURE)
        before = mf.build_fixture_dataset(package, "fixture_primary")
        mutated_package = copy.deepcopy(package)
        changed = 0
        for row in mutated_package["appearances"]:
            if (str(row.get("player")) == "900002"
                    and str(row.get("date"))[:10] == "2027-01-12"
                    and row.get("current", row.get("_current", True))):
                row.update({
                    "team": "1610612747", "opponent": "1610612744",
                    "starter": False, "min": 41.0, "status": "played",
                    "pts": 57, "fgm": 21, "fga": 32, "fg3m": 7, "fg3a": 14,
                    "ftm": 8, "fta": 9,
                })
                changed += 1
        self.assertGreaterEqual(changed, 1)
        after = mf.build_fixture_dataset(mutated_package, "fixture_primary")
        self.assertEqual(before["cases"], after["cases"])
        before_outcome = before["outcomes"]["2027-01-12|0022700102|900002"]
        after_outcome = after["outcomes"]["2027-01-12|0022700102|900002"]
        self.assertEqual(before_outcome["team"], "1610612744")
        self.assertEqual(after_outcome["team"], "1610612747")
        before_grading = before_outcome["gradingByCase"]
        after_grading = after_outcome["gradingByCase"]
        self.assertEqual(set(before_grading), set(after_grading))
        changed_grading = 0
        for case_id, record in before_grading.items():
            updated = after_grading[case_id]
            if record["forecastTeam"] != record["actualTeam"]:
                self.assertIn("TEAM_CHANGED_OR_ROSTER_UNAVAILABLE",
                              record["exclusionReasons"])
            if record != updated:
                changed_grading += 1
        self.assertGreater(changed_grading, 0)
        # Pregame case content is untouched, and no outcome labels live there.
        for before_case, after_case in zip(before["cases"], after["cases"]):
            self.assertNotIn("grading", before_case)
            self.assertNotIn("gradingByCase", before_case)
            self.assertEqual(before_case["features"], after_case["features"])
            self.assertEqual(before_case["missingness"],
                             after_case["missingness"])
            self.assertEqual(before_case["seed"], after_case["seed"])
            self.assertEqual(before_case["coverage"], after_case["coverage"])

    def test_predict_case_sanitizers_remove_grading_and_actual_labels(self):
        case = {
            "caseId": "c", "outcomeId": "o", "playerId": "p", "gameId": "g",
            "origin": "2027-01-09T12:00:00+00:00", "targetDate": "2027-01-10",
            "featureVersion": mf.FEATURE_VERSION,
            "features": [0.0] * len(mf.FEATURE_COLUMNS),
            "missingness": [0] * len(mf.FEATURE_COLUMNS),
            "grading": {"actualTeam": "1610612747"},
            "actualTeam": "1610612747",
            "boxScore": {"pts": 99},
            "coverage": {"status": "usable"},
        }
        sanitized = mr._sanitize_predict_case(case)
        for forbidden in ("grading", "actualTeam", "boxScore"):
            self.assertNotIn(forbidden, sanitized)
        cleaned = mc._sanitize_case(
            {**case, "knownStatus": {"reported": False}})
        for forbidden in ("grading", "actualTeam", "boxScore"):
            self.assertNotIn(forbidden, cleaned)
        context = mc.build_feature_context(
            {**case, "league": "fixture-league", "season": "2027"})
        self.assertNotIn("grading", context)
        self.assertNotIn("actualTeam", context)


class StaleModelAndDatasetRejectionTest(unittest.TestCase):
    def test_stale_leaked_artifacts_cases_and_datasets_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix="a12b-stale-") as tmp:
            tmp = Path(tmp)
            legacy = tmp / "legacy_version"
            mr.save_artifact(
                legacy, {"weights": [1.0]}, candidate_id="stale-model",
                candidate_version="v1", training_cutoff="2027-01-01",
                feature_version="pit-ml-features-1",
                source_versions={"featureVersion": "pit-ml-features-1"})
            with self.assertRaisesRegex(ValueError, "stale leaked featureVersion"):
                mr.load_artifact(legacy, read_only=True)
            leaked_columns = tmp / "leaked_columns"
            mr.save_artifact(
                leaked_columns,
                {"weights": [1.0],
                 "featureColumns": ["team_origin_confirmed",
                                    "team_identity_outcome_fallback"]},
                candidate_id="stale-model", candidate_version="v1",
                training_cutoff="2027-01-01")
            with self.assertRaisesRegex(ValueError, "stale leaked feature columns"):
                mr.load_artifact(leaked_columns, read_only=True)
            future_model = tmp / "future_model"
            mr.save_artifact(
                future_model,
                {"featureVersion": "future-features-9",
                 "selectedColumns": ["hist_games_l3"]},
                candidate_id="future-model", candidate_version="v9",
                training_cutoff="2027-01-01")
            loaded = mr.load_artifact(future_model, read_only=True)
            with self.assertRaisesRegex(ValueError, "featureVersion"):
                ff.ForestDonorCandidate._candidate_from_loaded_artifact(loaded)

            package = mf.load_fixture_package(PART2_FIXTURE)
            dataset = mf.build_fixture_dataset(package, "fixture_primary")
            dataset_dir = tmp / "dataset"
            manifest = mr.build_split_manifest(
                dataset["cases"], dataset["outcomes"],
                splits={"fixture_validation": {"start": "2027-01-10",
                                               "end": "2027-01-15"}},
                folds=[], scoring_weights=package["leagues"][
                    "fixture_primary"]["weights"],
                league="fixture-league-primary", season="2027",
                include_outcome_ids=False, fixture=dataset["metadata"])
            mf.write_feature_dataset(dataset_dir, dataset["cases"],
                                     dataset["outcomes"], manifest=manifest)
            manifest_path = dataset_dir / "manifest.json"
            bad_manifest = json.loads(manifest_path.read_text())
            bad_manifest["featureVersion"] = "pit-ml-features-1"
            manifest_path.write_text(json.dumps(bad_manifest))
            with self.assertRaisesRegex(ValueError, "stale leaked featureVersion"):
                mf.read_feature_dataset(dataset_dir)

        stale_case = copy.deepcopy(dataset["cases"][0])
        stale_case["featureVersion"] = "pit-ml-features-1"
        with self.assertRaisesRegex(ValueError, "stale leaked featureVersion"):
            mf.validate_feature_case(stale_case)
        output = {
            "candidateId": "c", "candidateVersion": "v",
            "league": "fixture-league-primary",
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "featureVersion": "pit-ml-features-1",
            "origin": stale_case["origin"], "gameId": stale_case["gameId"],
            "playerId": stale_case["playerId"],
            "forecastBasis": "synthetic", "coverage": {"status": "usable"},
            "trainingCutoff": "2027-01-01",
            "sourceVersions": {"candidate": "v"}, "seed": stale_case["seed"],
            "scoreDraws": [1.0] * 8,
        }
        with self.assertRaisesRegex(ValueError, "retired leaked schema|"
                                                 "featureVersion"):
            mr.validate_candidate_output(
                output, stale_case, draw_count=8,
                scoring_weights=mr.PRIMARY_WEIGHTS)
        # A manifest that carries an old fit-manifest featureVersion is also
        # rejected at the shared artifact boundary.
        with tempfile.TemporaryDirectory(prefix="a12b-fit-") as tmp:
            path = Path(tmp) / "fit"
            fit = replay.make_fit_manifest(
                fit_information_cutoff="2026-10-28",
                training_outcome_ids=["2026-10-27|g1|p1"],
                training_outcome_date_range={"from": "2026-10-01",
                                             "to": "2026-10-27"},
                model_version="m", calibration_version="c",
                preprocessing_version="p",
                feature_version="pit-ml-features-1",
                fit_type="retrospective_reconstruction",
                execution_timestamp="2026-12-20T12:00:00+00:00")
            mr.save_artifact(
                path, {"a": 1}, candidate_id="c", candidate_version="v",
                training_cutoff="2026-10-28", fit_manifest=fit)
            with self.assertRaisesRegex(ValueError, "stale leaked featureVersion"):
                mr.load_artifact(path, read_only=True)


if __name__ == "__main__":
    unittest.main()
