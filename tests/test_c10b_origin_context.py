"""C10b released calibration origin opportunities/context regression tests.

All fixtures are synthetic contract-only data; no real model comparison,
candidate activation or authoritative release-gate claim is made.
"""
from __future__ import annotations

import copy
import inspect
import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np

from . import calibration
from . import calibration_origin
from . import replay_origin
from . import schedule
from . import service
from . import sources
from .context import TeamHistory
from .model import VERSION, score, scoring_version
from .test_injury_report_history import make_edition
from .test_replay_origin import STANDARD_WEIGHTS, make_row, team_fixture_rows

TEAM_DEN = "1610612743"
TEAM_LAL = "1610612747"
WEIGHTS = {str(key): float(value) for key, value in STANDARD_WEIGHTS.items()}
START = date(2026, 10, 1)
FIT_CUTOFF = "2026-11-10T12:00:00+00:00"


def _day(offset):
    return (START + timedelta(days=offset)).isoformat()


def _game_entry(index, *, home_id=TEAM_DEN, away_id=TEAM_LAL, day=None,
                tipoff=None, week=None):
    day = day or _day(index * 2)
    game_id = f"g{index}"
    tricode = {TEAM_DEN: "DEN", TEAM_LAL: "LAL"}
    return {
        "gameId": game_id,
        "date": day,
        "tipoff": tipoff or (day + "T23:00:00Z"),
        "home": tricode[home_id],
        "away": tricode[away_id],
        "homeTeamId": home_id,
        "awayTeamId": away_id,
        "week": week if week is not None else 1 + index // 7,
        "status": 1,
        "source": "fixture_origin_schedule",
    }


def _team_rows(game, day, *, pace=100.0, home_id=TEAM_DEN,
               away_id=TEAM_LAL):
    rows = []
    for own, opponent in ((home_id, away_id), (away_id, home_id)):
        rows.append({
            "game": game, "date": day, "team": own, "opponent": opponent,
            "pace": pace, "off_rating": 114.0, "def_rating": 108.0,
            "opp_tov_per100": 14.0, "opp_misses_per100": 45.0,
            "opp_fta_per100": 20.0,
        })
    return rows


def _snapshot_body(issued, people, *, weights=None):
    weights = WEIGHTS if weights is None else weights
    return {
        "issuedAt": issued,
        "season": "2026",
        "leagueId": "L",
        "rosterId": "7",
        "scoringWeights": dict(weights),
        "scoringVersion": scoring_version(weights),
        "people": copy.deepcopy(people),
        "forecasts": {},
        "results": {},
    }


def _build_origin_db(
        path, *, schedule_games, appearance_entries, team_game_entries,
        snapshots, schedule_known="2026-09-30T00:00:00+00:00",
        boundaries=None, boundary_known="2026-09-30T00:00:00+00:00",
        league="L", season="2026", roster="7", raw_extra_rows=None):
    db = service.connect(path)
    schedule.migrate(db)
    payload = {
        "season": season,
        "source": "fixture_origin_schedule",
        "games": copy.deepcopy(schedule_games),
        "teams": {TEAM_DEN: "DEN", TEAM_LAL: "LAL"},
    }
    schedule.store_schedule_revision(
        db, payload, source="fixture_origin_schedule",
        known_from=schedule_known, season=season)
    if boundaries:
        schedule.import_boundaries(
            db, league=league, season=season, boundaries=boundaries,
            known_from=boundary_known, source="sleeper_matchup_calendar",
            verified=True)
    for snap in snapshots:
        db.execute(
            "INSERT INTO snapshots(league, roster, issued, body) "
            "VALUES (?,?,?,?)",
            (snap.get("league", league), snap.get("roster", roster),
             snap["issued"], replay_origin.pack(snap["body"])))
    for row, known_from in appearance_entries:
        service._save_appearances(
            db, [copy.deepcopy(row)], known_from, source="fixture")
    for rows, known_from in team_game_entries:
        service._save_team_games(
            db, copy.deepcopy(rows), known_from, source="fixture")
    for sql, params in raw_extra_rows or ():
        db.execute(sql, params)
    db.commit()
    return db


def _twenty_game_fixture(path, *, g19_team=TEAM_DEN, g19_opp=TEAM_LAL,
                         save_g19=True, include_snapshot=True,
                         schedule_games=None):
    rows = []
    generate_schedule = schedule_games is None
    schedule_games = list(schedule_games) if schedule_games is not None else []
    appearance_entries = []
    team_entries = []
    for index in range(20):
        day = _day(index * 2)
        game = f"g{index}"
        if index < 10:
            team, opponent = TEAM_DEN, TEAM_LAL
            home_id, away_id = TEAM_DEN, TEAM_LAL
            minutes, fgm, fga = 20.0, 3, 8
        elif index < 19:
            team, opponent = TEAM_LAL, TEAM_DEN
            home_id, away_id = TEAM_LAL, TEAM_DEN
            minutes, fgm, fga = 40.0, 12, 25
        else:
            team, opponent = g19_team, g19_opp
            home_id, away_id = TEAM_DEN, TEAM_LAL
            minutes, fgm, fga = 40.0, 12, 25
        row = make_row(
            day, game=game, player="1627750", team=team, opponent=opponent,
            minutes=minutes, fgm=fgm, fga=fga, fg3a=3, fg3m=1, fta=2, ftm=2)
        rows.append(row)
        if generate_schedule:
            schedule_games.append(_game_entry(
                index, home_id=home_id, away_id=away_id))
        known = (START + timedelta(days=index * 2 + 1)).isoformat() + \
            "T05:00:00+00:00"
        if index != 19 or save_g19:
            appearance_entries.append((row, known))
        team_entries.append(
            (_team_rows(game, day, home_id=home_id, away_id=away_id), known))
    snapshots = []
    if include_snapshot:
        issued = "2026-09-30T12:00:00+00:00"
        snapshots.append({
            "issued": issued,
            "body": _snapshot_body(issued, {
                "1627750": {"id": "1627750", "team": "DEN",
                       "nbaTeamId": TEAM_DEN}}),
        })
    db = _build_origin_db(
        path, schedule_games=schedule_games,
        appearance_entries=appearance_entries,
        team_game_entries=team_entries, snapshots=snapshots)
    return db, rows


def _outcome_rows(rows, *, overrides=None):
    out = []
    for index, row in enumerate(rows):
        item = copy.deepcopy(row)
        known_day = date.fromisoformat(str(row["date"])[:10]) + timedelta(
            days=1)
        item["_known_from"] = known_day.isoformat() + "T05:00:00+00:00"
        item["_current"] = True
        if overrides:
            item.update(overrides.get(index, {}))
        out.append(item)
    return out


def _row_copy_with_known(row, known_from):
    item = copy.deepcopy(row)
    item["_known_from"] = known_from
    item["_current"] = True
    return item


class C10bOriginOpportunityTestBase(unittest.TestCase):
    def _opportunities(self, index, dates, *, origins=None, **kwargs):
        return calibration_origin.build_pregame_opportunities(
            index, target_dates=dates, origins=origins, league="L",
            season="2026", roster="7", fallback_weights=WEIGHTS,
            **kwargs)


class C10bTargetIdentityTest(C10bOriginOpportunityTestBase):
    def test_legacy_actual_identity_mutation_labelled_diagnostic(self):
        rows_den = []
        for index in range(20):
            day = _day(index * 2)
            if index < 10:
                team, opponent, minutes, fgm, fga = (
                    "DEN", "LAL", 20.0, 3, 8)
            elif index < 19:
                team, opponent, minutes, fgm, fga = (
                    "LAL", "DEN", 40.0, 12, 25)
            else:
                team, opponent, minutes, fgm, fga = (
                    "DEN", "LAL", 40.0, 12, 25)
            rows_den.append(make_row(
                day, game=f"g{index}", player="1627750", team=team,
                opponent=opponent, minutes=minutes, fgm=fgm, fga=fga,
                fg3a=3, fg3m=1, fta=2, ftm=2))
        rows_lal = [dict(row) for row in rows_den]
        rows_lal[-1]["team"] = "LAL"
        rows_lal[-1]["opponent"] = "DEN"
        team_rows = []
        for row in rows_den:
            team_rows.extend(team_fixture_rows(row["game"], row["date"]))
        team_history = TeamHistory(team_rows)
        through = rows_den[-1]["date"]
        means = {}
        for label, rows in (("DEN", rows_den), ("LAL", rows_lal)):
            cases = calibration.replay_cases(
                {"1627750": rows}, team_history, STANDARD_WEIGHTS, through,
                max_cases=20, production=False)
            target = [case for case in cases if case.game == "g19"]
            self.assertEqual(len(target), 1)
            means[label] = float(target[0].base.mean())
            provenance = target[0].provenance
            self.assertEqual(
                provenance["opportunitySource"],
                "legacy_outcome_row_retrospective")
            self.assertFalse(provenance["opportunityFixedPregame"])
            self.assertTrue(provenance["opportunityDiagnosticOnly"])
            self.assertFalse(provenance["opportunityAuthoritative"])
            self.assertIn(
                "OPPORTUNITY_FROM_LEGACY_OUTCOME_ROW_RETROSPECTIVE",
                provenance["opportunityApproximationLabels"])
            self.assertEqual(provenance["labelStatus"],
                             "legacy_diagnostic")
        self.assertAlmostEqual(means["DEN"], 26.382291666666664, places=7)
        self.assertAlmostEqual(means["LAL"], 39.189583333333324, places=7)
        self.assertAlmostEqual(
            score(rows_den[-1], STANDARD_WEIGHTS), 41.7, places=6)
        self.assertAlmostEqual(
            score(rows_lal[-1], STANDARD_WEIGHTS), 41.7, places=6)

    def test_fixed_origin_opportunity_identity_and_draws_are_mutation_invariant(self):
        with TemporaryDirectory(prefix="c10b-target-") as tmp:
            db, rows = _twenty_game_fixture(Path(tmp) / "target.sqlite3")
            try:
                index = replay_origin.EvidenceIndex(db)
                dates = [_day(i * 2) for i in range(20)]
                opportunity_report = self._opportunities(index, dates)
                self.assertEqual(
                    opportunity_report["contractVersion"],
                    calibration_origin.ORIGIN_OPPORTUNITY_VERSION)
                self.assertEqual(
                    len(opportunity_report["opportunities"]), 19)
                self.assertEqual(
                    opportunity_report["diagnosticCandidates"][0]["gameId"],
                    "g0")
                for item in opportunity_report["opportunities"]:
                    self.assertEqual(
                        item["opportunitySource"],
                        calibration_origin.ORIGIN_OPPORTUNITY_SOURCE)
                    self.assertTrue(item["fixedPregame"])
                    self.assertTrue(item["authoritative"])
                    self.assertFalse(item["diagnosticOnly"])
                    self.assertLess(
                        replay_origin.parse_timestamp(
                            item["predictionOrigin"]),
                        replay_origin.parse_timestamp(item["tipoff"]))
                    self.assertIn(item["team"], {TEAM_DEN, TEAM_LAL})
                    self.assertIn(item["opponent"], {TEAM_DEN, TEAM_LAL})
                    self.assertNotEqual(item["team"], item["opponent"])
                g19_opportunity = next(
                    item for item in opportunity_report["opportunities"]
                    if item["gameId"] == "g19")
                self.assertEqual(g19_opportunity["targetDate"], "2026-11-08")
                self.assertEqual(g19_opportunity["predictionOrigin"],
                                 "2026-11-08T12:00:00+00:00")
                self.assertEqual(g19_opportunity["team"], TEAM_LAL)
                self.assertEqual(g19_opportunity["opponent"], TEAM_DEN)
                self.assertEqual(g19_opportunity["home"], TEAM_DEN)
                self.assertEqual(g19_opportunity["away"], TEAM_LAL)
                self.assertEqual(
                    g19_opportunity["opportunityEvidence"]["revisionId"],
                    opportunity_report["origins"][-1]["schedule"][
                        "revisionId"])
                # Repeated builds are deterministic and outcome-independent.
                again = self._opportunities(index, dates)
                self.assertEqual(
                    again["opportunitySetDigest"],
                    opportunity_report["opportunitySetDigest"])
                original_outcomes = _outcome_rows(rows)
                mutated_outcomes = _outcome_rows(rows, overrides={
                    19: {"team": TEAM_LAL, "opponent": TEAM_DEN}})
                reports = {}
                for label, outcome_rows in (
                        ("original", original_outcomes),
                        ("mutated", mutated_outcomes)):
                    report = calibration_origin.replay_cases_origin_report(
                        index=index, outcome_rows=outcome_rows,
                        through="2026-11-08", max_cases=20,
                        production=False, fit_information_cutoff=FIT_CUTOFF,
                        target_dates=dates, league="L", season="2026",
                        fallback_weights=WEIGHTS)
                    reports[label] = report
                    self.assertEqual(
                        report["provenance"]["opportunityReport"][
                            "opportunitySetDigest"],
                        opportunity_report["opportunitySetDigest"])
                    self.assertEqual(
                        report["counts"]["candidateOpportunities"], 19)
                    self.assertEqual(
                        [case.game for case in report["cases"]],
                        ["g14", "g15", "g16", "g17", "g18", "g19"])
                original_g19 = next(
                    case for case in reports["original"]["cases"]
                    if case.game == "g19")
                mutated_g19 = next(
                    case for case in reports["mutated"]["cases"]
                    if case.game == "g19")
                for key in ("team", "opponent", "home", "away", "origin",
                            "predictionOrigin", "caseId"):
                    self.assertEqual(
                        original_g19.provenance.get("originIdentity", {}).get(
                            key) if key in (
                                "team", "opponent", "home", "away")
                        else original_g19.provenance.get(key),
                        mutated_g19.provenance.get("originIdentity", {}).get(
                            key) if key in (
                                "team", "opponent", "home", "away")
                        else mutated_g19.provenance.get(key))
                self.assertEqual(
                    original_g19.provenance["seed"],
                    mutated_g19.provenance["seed"])
                self.assertEqual(
                    original_g19.provenance["profileSourceDigest"],
                    mutated_g19.provenance["profileSourceDigest"])
                self.assertTrue(np.array_equal(
                    original_g19.base, mutated_g19.base))
                self.assertTrue(np.array_equal(
                    original_g19.empirical, mutated_g19.empirical))
                self.assertEqual(
                    original_g19.provenance["outcomeAttachment"]["status"],
                    "out_of_universe")
                self.assertEqual(
                    mutated_g19.provenance["outcomeAttachment"]["status"],
                    "matched")
                self.assertEqual(
                    original_g19.provenance["labelStatus"],
                    "legacy_diagnostic")
                self.assertEqual(
                    mutated_g19.provenance["labelStatus"], "authoritative")
                self.assertEqual(
                    reports["original"]["counts"]["authoritativeCases"], 5)
                self.assertEqual(
                    reports["mutated"]["counts"]["authoritativeCases"], 6)
                # Removed or corrected outcome: universe/prediction inputs are
                # unchanged; only label attachment differs.
                no_g19 = _outcome_rows(
                    [row for index, row in enumerate(rows) if index != 19])
                removed_report = calibration_origin.replay_cases_origin_report(
                    index=index, outcome_rows=no_g19, through="2026-11-08",
                    max_cases=20, production=False,
                    fit_information_cutoff=FIT_CUTOFF, target_dates=dates,
                    league="L", season="2026", fallback_weights=WEIGHTS)
                self.assertEqual(
                    removed_report["provenance"]["opportunityReport"][
                        "opportunitySetDigest"],
                    opportunity_report["opportunitySetDigest"])
                self.assertEqual(
                    removed_report["counts"]["candidateOpportunities"], 19)
                self.assertEqual(removed_report["counts"]["pending"], 1)
                self.assertNotIn(
                    "g19", [case.game for case in removed_report["cases"]])
                # A valid corrected box keeps the D33 points identity:
                # 2*2 + 1 (three-pointer) + 2 (free throws) = 7.
                corrected = _outcome_rows(rows, overrides={
                    19: {"fgm": 2, "fga": 8, "pts": 7}})
                corrected_report = calibration_origin.replay_cases_origin_report(
                    index=index, outcome_rows=corrected, through="2026-11-08",
                    max_cases=20, production=False,
                    fit_information_cutoff=FIT_CUTOFF, target_dates=dates,
                    league="L", season="2026", fallback_weights=WEIGHTS)
                corrected_g19 = next(
                    case for case in corrected_report["cases"]
                    if case.game == "g19")
                self.assertTrue(np.array_equal(
                    original_g19.base, corrected_g19.base))
                self.assertEqual(
                    original_g19.provenance["profileSourceDigest"],
                    corrected_g19.provenance["profileSourceDigest"])
                self.assertNotEqual(original_g19.actual, corrected_g19.actual)
                # Direct pregame forecast is identical with no outcome row and
                # matches the released simulator under the same pregame inputs.
                direct_a = calibration_origin.forecast_opportunity(
                    index, g19_opportunity, league="L", season="2026",
                    fallback_weights=WEIGHTS, production=False)
                direct_b = calibration_origin.forecast_opportunity(
                    index, g19_opportunity, league="L", season="2026",
                    fallback_weights=WEIGHTS, production=False)
                self.assertEqual(
                    direct_a["profileSourceDigest"],
                    direct_b["profileSourceDigest"])
                self.assertEqual(direct_a["base"], direct_b["base"])
                self.assertEqual(
                    direct_a["profileSourceDigest"],
                    original_g19.provenance["profileSourceDigest"])
                self.assertEqual(direct_a["team"], TEAM_LAL)
                self.assertEqual(direct_a["opponent"], TEAM_DEN)
                evidence = index.evidence(
                    g19_opportunity["predictionOrigin"],
                    target_date="2026-11-08", policy="strict",
                    calibration_mode="none", include_team=True,
                    include_role_events=True, include_injuries=True,
                    include_schedule=True, league="L", season="2026",
                    scoring_weights=WEIGHTS,
                    scoring_provenance="test_explicit")
                released = replay_origin.production_forecast(
                    evidence, player_id="1627750",
                    game={"id": "g19", "gameId": "g19",
                          "date": "2026-11-08", "week": 3,
                          "home": g19_opportunity["home"],
                          "away": g19_opportunity["away"],
                          "tipoff": g19_opportunity["tipoff"]},
                    team=TEAM_LAL, opponent=TEAM_DEN,
                    target_date="2026-11-08", n=96,
                    seed=original_g19.provenance["seed"],
                    include_calibration=False)
                self.assertEqual(released["forecastBasis"],
                                 "assumes_playing")
                base_values = list(original_g19.base)
                self.assertAlmostEqual(
                    float(released["projectedFpts"]["p50"]),
                    float(np.quantile(base_values, .50)), places=2)
                self.assertAlmostEqual(
                    float(released["projectedFpts"]["p25"]),
                    float(np.quantile(base_values, .25)), places=2)
                self.assertEqual(released["opponent"], TEAM_DEN)
                # Public calibration.replay_cases dispatch uses the same
                # corrected origin producer.
                replay_list = calibration.replay_cases(
                    None, None, WEIGHTS, "2026-11-08", max_cases=20,
                    production=False, evidence_index=index,
                    outcome_rows=mutated_outcomes,
                    fit_information_cutoff=FIT_CUTOFF,
                    target_dates=dates, league="L", season="2026",
                    fallback_weights=WEIGHTS)
                replay_g19 = next(
                    case for case in replay_list if case.game == "g19")
                self.assertEqual(
                    replay_g19.provenance["opportunitySource"],
                    calibration_origin.ORIGIN_OPPORTUNITY_SOURCE)
                self.assertTrue(
                    replay_g19.provenance["opportunityFixedPregame"])
                self.assertTrue(
                    replay_g19.provenance["opportunityAuthoritative"])
                self.assertTrue(np.array_equal(
                    replay_g19.base, mutated_g19.base))
                self.assertEqual(len(replay_list.report["cases"]), 6)
            finally:
                db.close()

    def test_in_memory_fixed_opportunity_ignores_outcome_team_mutation(self):
        rows = []
        for index in range(20):
            day = _day(index * 2)
            if index < 10:
                team, opponent, minutes, fgm, fga = (
                    "DEN", "LAL", 20.0, 3, 8)
            elif index < 19:
                team, opponent, minutes, fgm, fga = (
                    "LAL", "DEN", 40.0, 12, 25)
            else:
                team, opponent, minutes, fgm, fga = (
                    "DEN", "LAL", 40.0, 12, 25)
            rows.append(make_row(
                day, game=f"g{index}", player="1627750", team=team,
                opponent=opponent, minutes=minutes, fgm=fgm, fga=fga,
                fg3a=3, fg3m=1, fta=2, ftm=2))
        team_rows = []
        for row in rows:
            team_rows.extend(team_fixture_rows(row["game"], row["date"]))
        team_history = TeamHistory(team_rows)
        through = rows[-1]["date"]
        opportunity = {
            "caseId": replay_origin.case_id(
                "2026-11-08T12:00:00+00:00", through, "1627750", "g19"),
            "gameId": "g19", "playerId": "1627750", "targetDate": through,
            "predictionOrigin": "2026-11-08T12:00:00+00:00",
            "team": "LAL", "opponent": "DEN",
            "home": "DEN", "away": "LAL",
            "tipoff": "2026-11-08T23:00:00+00:00",
            "opportunitySource": calibration_origin.ORIGIN_OPPORTUNITY_SOURCE,
            "opportunityEvidence": {
                "revisionId": "fixture-fixed",
                "availableAt": "2026-11-08T10:00:00+00:00"},
            "fixedPregame": True, "authoritative": True,
            "diagnosticOnly": False, "approximationLabels": [],
        }
        variants = {}
        for label in ("original", "mutated"):
            history = [dict(row) for row in rows]
            if label == "mutated":
                history[-1]["team"] = "LAL"
                history[-1]["opponent"] = "DEN"
            cases = calibration.replay_cases(
                {"1627750": history}, team_history, STANDARD_WEIGHTS, through,
                max_cases=20, production=False,
                opportunities=[copy.deepcopy(opportunity)],
                fit_information_cutoff=FIT_CUTOFF,
                allow_legacy_diagnostic=False)
            self.assertEqual(len(cases), 1)
            variants[label] = cases[0]
        self.assertTrue(np.array_equal(
            variants["original"].base, variants["mutated"].base))
        self.assertEqual(
            variants["original"].provenance["profileSourceDigest"],
            variants["mutated"].provenance["profileSourceDigest"])
        self.assertEqual(
            variants["original"].provenance["originIdentity"]["team"], "LAL")
        self.assertEqual(
            variants["mutated"].provenance["originIdentity"]["team"], "LAL")
        self.assertEqual(
            variants["original"].provenance["outcomeAttachment"]["status"],
            "out_of_universe")
        self.assertEqual(
            variants["mutated"].provenance["outcomeAttachment"]["status"],
            "matched")


class C10bScheduleAndIdentityTest(C10bOriginOpportunityTestBase):
    def test_missing_schedule_yields_no_authoritative_opportunity(self):
        with TemporaryDirectory(prefix="c10b-nosched-") as tmp:
            db, rows = _twenty_game_fixture(
                Path(tmp) / "nosched.sqlite3")
            try:
                db.execute("DELETE FROM schedule_revisions")
                db.commit()
                index = replay_origin.EvidenceIndex(db)
                dates = [_day(i * 2) for i in range(20)]
                report = self._opportunities(index, dates)
                self.assertEqual(report["opportunities"], [])
                self.assertEqual(
                    report["coverage"]["authoritativeOriginCount"], 0)
                self.assertTrue(all(
                    not origin["authoritative"]
                    for origin in report["origins"]))
                self.assertTrue(report["origins"][0]["reasons"])
                no_fallback = calibration_origin.replay_cases_origin_report(
                    index=index, histories={"1627750": rows},
                    through="2026-11-08", max_cases=20,
                    production=False, fit_information_cutoff=FIT_CUTOFF,
                    target_dates=dates, league="L", season="2026",
                    fallback_weights=WEIGHTS,
                    allow_legacy_diagnostic=False)
                self.assertEqual(no_fallback["cases"], [])
                self.assertEqual(
                    no_fallback["counts"]["candidateOpportunities"], 0)
                self.assertFalse(
                    no_fallback["fitMetadata"]["authoritativeFitEligible"])
                fallback = calibration_origin.replay_cases_origin_report(
                    index=index, histories={"1627750": rows},
                    through="2026-11-08", max_cases=20,
                    production=False, fit_information_cutoff=FIT_CUTOFF,
                    target_dates=dates, league="L", season="2026",
                    fallback_weights=WEIGHTS,
                    allow_legacy_diagnostic=True)
                self.assertTrue(
                    fallback["provenance"]["legacyDiagnosticFallback"])
                self.assertTrue(fallback["cases"])
                for case in fallback["cases"]:
                    self.assertEqual(
                        case.provenance["opportunitySource"],
                        "legacy_outcome_row_retrospective")
                    self.assertTrue(
                        case.provenance["opportunityDiagnosticOnly"])
                    self.assertFalse(
                        case.provenance["opportunityFixedPregame"])
                    self.assertEqual(case.provenance["labelStatus"],
                                     "legacy_diagnostic")
                self.assertFalse(
                    fallback["fitMetadata"]["authoritativeFitEligible"])
            finally:
                db.close()

    def test_trade_after_origin_call_up_and_one_game_week(self):
        with TemporaryDirectory(prefix="c10b-trade-") as tmp:
            # Early target date sees the pre-trade roster/schedule membership;
            # a first LAL row is only observed after the early origin.
            schedule_games = []
            appearance_entries = []
            team_entries = []
            for index in range(16):
                day = _day(index * 2)
                game = f"g{index}"
                if index < 10:
                    home_id, away_id = TEAM_DEN, TEAM_LAL
                    team, opponent = TEAM_DEN, TEAM_LAL
                else:
                    home_id, away_id = TEAM_LAL, TEAM_DEN
                    team, opponent = TEAM_LAL, TEAM_DEN
                schedule_games.append(_game_entry(
                    index, home_id=home_id, away_id=away_id))
                row = make_row(
                    day, game=game, player="1627750", team=team,
                    opponent=opponent, minutes=30, fgm=7, fga=16,
                    fg3a=5, fg3m=2, fta=4, ftm=3)
                known = (START + timedelta(days=index * 2 + 1)).isoformat() + \
                    "T05:00:00+00:00"
                appearance_entries.append((row, known))
                team_entries.append(
                    (_team_rows(game, day, home_id=home_id,
                                away_id=away_id), known))
                if index >= 10:
                    callup = make_row(
                        day, game=game, player="p_call", team=team,
                        opponent=opponent, minutes=25, fgm=5, fga=12,
                        fg3a=3, fg3m=1, fta=2, ftm=1)
                    appearance_entries.append((callup, known))
            issued = "2026-09-30T12:00:00+00:00"
            db = _build_origin_db(
                Path(tmp) / "trade.sqlite3",
                schedule_games=schedule_games,
                appearance_entries=appearance_entries,
                team_game_entries=team_entries,
                snapshots=[{
                    "issued": issued,
                    "body": _snapshot_body(issued, {
                        "1627750": {"id": "1627750", "team": "DEN",
                               "nbaTeamId": TEAM_DEN}}),
                }],
                boundaries=[
                    {"week": 1, "startAt": "2026-09-24T00:00:00+00:00",
                     "endAt": "2026-10-01T00:00:00+00:00"},
                    {"week": 2, "startAt": "2026-10-01T00:00:00+00:00",
                     "endAt": "2026-10-08T00:00:00+00:00"},
                    {"week": 3, "startAt": "2026-10-08T00:00:00+00:00",
                     "endAt": "2026-10-15T00:00:00+00:00"},
                    {"week": 4, "startAt": "2026-10-15T00:00:00+00:00",
                     "endAt": "2026-10-22T00:00:00+00:00"},
                    {"week": 5, "startAt": "2026-10-22T00:00:00+00:00",
                     "endAt": "2026-10-29T00:00:00+00:00"},
                    {"week": 6, "startAt": "2026-10-29T00:00:00+00:00",
                     "endAt": "2026-11-05T00:00:00+00:00"},
                ])
            try:
                index = replay_origin.EvidenceIndex(db)
                # Early target g10 (2026-10-21) before row/derived trade known.
                early = self._opportunities(
                    index, ["2026-10-21", "2026-10-25"])
                early_opps = {
                    (item["targetDate"], item["playerId"]): item
                    for item in early["opportunities"]}
                self.assertIn(("2026-10-21", "1627750"), early_opps)
                self.assertEqual(
                    early_opps[("2026-10-21", "1627750")]["team"], TEAM_DEN)
                self.assertIn(("2026-10-25", "1627750"), early_opps)
                self.assertEqual(
                    early_opps[("2026-10-25", "1627750")]["team"], TEAM_LAL)
                # Call-up absent from early origin universe (no snapshot row
                # and no history known by origin), present later once observed
                # team rows are origin-known.
                self.assertNotIn(("2026-10-21", "p_call"), early_opps)
                self.assertIn(("2026-10-25", "p_call"), early_opps)
                late_opp = early_opps[("2026-10-25", "p_call")]
                self.assertEqual(late_opp["team"], TEAM_LAL)
                self.assertEqual(late_opp["week"], 5)
                self.assertEqual(
                    late_opp["contextRow"]["weekAssignmentSource"],
                    "sleeper_matchup_boundaries")
                # One-game week calendar: week 5 has only g12/g13 games? The
                # week boundary is preserved in evidence and opportunity.
                self.assertEqual(late_opp["contextRow"]["week"], 5)
                self.assertTrue(
                    early["origins"][1]["schedule"]["boundaryRevisionId"])
            finally:
                db.close()

    def test_same_day_tipoff_restriction_and_one_game_week(self):
        with TemporaryDirectory(prefix="c10b-sameday-") as tmp:
            schedule_games = []
            appearance_entries = []
            team_entries = []
            for index in range(16):
                day = _day(index * 2)
                game = f"g{index}"
                # g15 target date 2026-11-01? START Oct1 + 30 = Oct31.
                schedule_games.append(_game_entry(
                    index, home_id=TEAM_DEN, away_id=TEAM_LAL))
                row = make_row(
                    day, game=game, player="1627750", team=TEAM_DEN,
                    opponent=TEAM_LAL)
                known = (START + timedelta(days=index * 2 + 1)).isoformat() + \
                    "T05:00:00+00:00"
                appearance_entries.append((row, known))
                team_entries.append(
                    (_team_rows(game, day), known))
            target_day = _day(15 * 2)  # 2026-10-31
            # Early UTC tipoff on target date: noon origin would be after it.
            schedule_games[-1]["tipoff"] = target_day + "T00:30:00Z"
            issued = "2026-09-30T12:00:00+00:00"
            db = _build_origin_db(
                Path(tmp) / "sameday.sqlite3",
                schedule_games=schedule_games,
                appearance_entries=appearance_entries,
                team_game_entries=team_entries,
                snapshots=[{
                    "issued": issued,
                    "body": _snapshot_body(issued, {
                        "1627750": {"id": "1627750", "team": "DEN",
                               "nbaTeamId": TEAM_DEN}}),
                }],
                boundaries=[
                    {"week": 1, "startAt": "2026-09-24T00:00:00+00:00",
                     "endAt": "2026-10-01T00:00:00+00:00"},
                    {"week": 2, "startAt": "2026-10-01T00:00:00+00:00",
                     "endAt": "2026-10-08T00:00:00+00:00"},
                    {"week": 3, "startAt": "2026-10-08T00:00:00+00:00",
                     "endAt": "2026-10-15T00:00:00+00:00"},
                    {"week": 4, "startAt": "2026-10-15T00:00:00+00:00",
                     "endAt": "2026-10-22T00:00:00+00:00"},
                    {"week": 5, "startAt": "2026-10-22T00:00:00+00:00",
                     "endAt": "2026-10-29T00:00:00+00:00"},
                    {"week": 6, "startAt": "2026-10-29T00:00:00+00:00",
                     "endAt": "2026-11-05T00:00:00+00:00"},
                ])
            try:
                index = replay_origin.EvidenceIndex(db)
                rejected = self._opportunities(index, [target_day])
                self.assertEqual(rejected["opportunities"], [])
                self.assertEqual(
                    rejected["opportunityErrors"].get(
                        calibration_origin.
                        OPPORTUNITY_ERROR_ORIGIN_NOT_BEFORE_TIPOFF), 1)
                valid_origin = (
                    date.fromisoformat(target_day) - timedelta(days=1)
                ).isoformat() + "T12:00:00+00:00"
                valid = self._opportunities(
                    index, [target_day],
                    origins={target_day: valid_origin})
                self.assertEqual(len(valid["opportunities"]), 1)
                item = valid["opportunities"][0]
                self.assertTrue(item["authoritative"])
                self.assertLess(
                    replay_origin.parse_timestamp(item["predictionOrigin"]),
                    replay_origin.parse_timestamp(item["tipoff"]))
                self.assertEqual(item["contextRow"]["week"], 6)
                self.assertEqual(
                    item["contextRow"]["weekAssignmentSource"],
                    "sleeper_matchup_boundaries")
                # Add a same-day final appearance row known before noon; it
                # remains excluded from origin priors/forecast inputs.
                same_day_row = make_row(
                    target_day, game="g-same-day", player="p_same",
                    team=TEAM_DEN, opponent=TEAM_LAL, minutes=35)
                service._save_appearances(
                    db, [same_day_row], target_day + "T06:00:00+00:00",
                    source="fixture")
                db.commit()
                index2 = replay_origin.EvidenceIndex(db)
                before = calibration_origin.forecast_opportunity(
                    index, valid["opportunities"][0], league="L",
                    season="2026", fallback_weights=WEIGHTS,
                    production=False)
                after = calibration_origin.forecast_opportunity(
                    index2, valid["opportunities"][0], league="L",
                    season="2026", fallback_weights=WEIGHTS,
                    production=False)
                self.assertEqual(before["profileSourceDigest"],
                                 after["profileSourceDigest"])
                self.assertEqual(before["base"], after["base"])
                context = after["context"]
                self.assertEqual(context["provenance"]["coverage"][
                    "sameDayTargetRowsExcluded"], 0)
                self.assertTrue(all(
                    str(row.get("date", ""))[:10] < target_day
                    for row in context["priorRows"]))
                self.assertNotIn(
                    "p_same", [row.get("player")
                               for row in context["priorRows"]])
            finally:
                db.close()


class C10bHistoricalRevisionTest(C10bOriginOpportunityTestBase):
    def test_later_appearance_and_team_pace_correction_preserves_earlier_revision(self):
        with TemporaryDirectory(prefix="c10b-revision-") as tmp:
            schedule_games = []
            appearance_entries = []
            team_entries = []
            for index in range(18):
                day = _day(index * 2)
                game = f"g{index}"
                schedule_games.append(_game_entry(
                    index, home_id=TEAM_DEN, away_id=TEAM_LAL))
                row = make_row(
                    day, game=game, player="1627750", team=TEAM_DEN,
                    opponent=TEAM_LAL, minutes=30, fgm=7, fga=16,
                    fg3a=5, fg3m=2, fta=4, ftm=3)
                known = (START + timedelta(days=index * 2 + 1)).isoformat() + \
                    "T05:00:00+00:00"
                appearance_entries.append((row, known))
                team_entries.append(
                    (_team_rows(game, day), known))
            issued = "2026-09-30T12:00:00+00:00"
            db = _build_origin_db(
                Path(tmp) / "revision.sqlite3",
                schedule_games=schedule_games,
                appearance_entries=appearance_entries,
                team_game_entries=team_entries,
                snapshots=[{
                    "issued": issued,
                    "body": _snapshot_body(issued, {
                        "1627750": {"id": "1627750", "team": "DEN",
                               "nbaTeamId": TEAM_DEN}}),
                }])
            try:
                index = replay_origin.EvidenceIndex(db)
                early_day = _day(15 * 2)  # Oct 31
                late_day = _day(16 * 2)   # Nov 2
                early_opps = self._opportunities(index, [early_day, late_day])
                by_day = {item["targetDate"]: item
                          for item in early_opps["opportunities"]}
                early_before = calibration_origin.forecast_opportunity(
                    index, by_day[early_day], league="L", season="2026",
                    fallback_weights=WEIGHTS, production=False)
                # Later correction to prior game g14 (Oct 29): box/period row
                # and team pace 100 -> 115, first observed Nov 1 12:00.
                corrected_row = make_row(
                    _day(14 * 2), game="g14", player="1627750", team=TEAM_DEN,
                    opponent=TEAM_LAL, minutes=40, fgm=12, fga=25,
                    fg3a=3, fg3m=1, fta=2, ftm=2)
                service._save_appearances(
                    db, [corrected_row], "2026-11-01T12:00:00+00:00",
                    source="verified_correction")
                corrected_team_rows = _team_rows(
                    "g14", _day(14 * 2), pace=115.0)
                service._save_team_games(
                    db, corrected_team_rows, "2026-11-01T12:00:00+00:00",
                    source="verified_correction")
                db.commit()
                index2 = replay_origin.EvidenceIndex(db)
                early_after = calibration_origin.forecast_opportunity(
                    index2, by_day[early_day], league="L", season="2026",
                    fallback_weights=WEIGHTS, production=False)
                late_after = calibration_origin.forecast_opportunity(
                    index2, by_day[late_day], league="L", season="2026",
                    fallback_weights=WEIGHTS, production=False)
                self.assertEqual(early_before["base"], early_after["base"])
                self.assertEqual(
                    early_before["matchupValues"],
                    early_after["matchupValues"])
                self.assertNotEqual(early_after["base"], late_after["base"])
                early_ctx = early_after["context"]
                late_ctx = late_after["context"]
                early_g14 = next(
                    row for row in early_ctx["priorRows"]
                    if row.get("game") == "g14")
                late_g14 = next(
                    row for row in late_ctx["priorRows"]
                    if row.get("game") == "g14")
                self.assertEqual(early_g14["fgm"], 7)
                self.assertEqual(late_g14["fgm"], 12)
                self.assertEqual(early_g14["min"], 30.0)
                self.assertEqual(late_g14["min"], 40.0)
                early_team = early_ctx["teamHistory"].by_team[TEAM_DEN]
                late_team = late_ctx["teamHistory"].by_team[TEAM_DEN]
                early_pace = next(
                    row["pace"] for row in early_team
                    if row.get("game") == "g14")
                late_pace = next(
                    row["pace"] for row in late_team
                    if row.get("game") == "g14")
                self.assertEqual(early_pace, 100.0)
                self.assertEqual(late_pace, 115.0)
                self.assertGreater(
                    early_ctx["provenance"]["coverage"][
                        "revisionRowsSelected"], 0)
                self.assertGreater(
                    early_ctx["provenance"]["coverage"][
                        "appearanceRevisionRowsSelected"], 0)
                self.assertGreater(
                    early_ctx["provenance"]["coverage"][
                        "teamRevisionRowsSelected"], 0)
                self.assertEqual(early_ctx["paceByGame"][("g14", TEAM_DEN)],
                                 100.0)
                self.assertEqual(late_ctx["paceByGame"][("g14", TEAM_DEN)],
                                 115.0)
            finally:
                db.close()

    def test_role_event_revision_resolved_per_origin(self):
        with TemporaryDirectory(prefix="c10b-role-") as tmp:
            db, rows = _twenty_game_fixture(
                Path(tmp) / "role.sqlite3")
            try:
                initial_known = "2026-10-27T12:00:00+00:00"
                correction_known = "2026-11-01T12:00:00+00:00"
                initial = {
                    "player": "1627750", "event_type": "minutes_restriction",
                    "effective_date": "2026-10-28",
                    "known_from": initial_known,
                    "end_date": "2026-10-30", "note": "one day",
                    "observed_at": initial_known,
                }
                correction = {
                    "player": "1627750", "event_type": "minutes_restriction",
                    "effective_date": "2026-10-28",
                    "known_from": initial_known,
                    "end_date": "2026-11-10", "note": "extended",
                    "observed_at": correction_known,
                }
                try:
                    from . import role_events as role_store
                except Exception:
                    role_store = None
                if role_store is not None and hasattr(
                        role_store, "record_event"):
                    for event in (initial, correction):
                        role_store.record_event(
                            db, player=event["player"],
                            event_type=event["event_type"],
                            effective_date=event["effective_date"],
                            known_from=event["known_from"],
                            end_date=event["end_date"], note=event["note"],
                            observed_at=event["observed_at"],
                            recorded_at=event["observed_at"],
                            source="fixture_documented")
                else:
                    for event in (initial, correction):
                        body = {
                            "player": event["player"],
                            "type": event["event_type"],
                            "effectiveDate": event["effective_date"],
                            "knownFrom": event["known_from"],
                            "endDate": event["end_date"],
                            "note": event["note"],
                            "team": None,
                            "source": "documented_role_event",
                        }
                        db.execute(
                            "INSERT OR REPLACE INTO role_events "
                            "(player,effective_date,event_type,known_from,body) "
                            "VALUES (?,?,?,?,?)",
                            (event["player"], event["effective_date"],
                             event["event_type"], event["known_from"],
                             replay_origin.pack(body)))
                db.commit()
                index = replay_origin.EvidenceIndex(db)
                early_day = "2026-10-29"
                late_day = "2026-11-02"
                report = self._opportunities(index, [early_day, late_day])
                by_day = {item["targetDate"]: item
                          for item in report["opportunities"]}
                early_origin = replay_origin.parse_timestamp(
                    by_day[early_day]["predictionOrigin"])
                late_origin = replay_origin.parse_timestamp(
                    by_day[late_day]["predictionOrigin"])
                early_events, early_prov = (
                    calibration_origin.resolve_role_events_at(
                        index, early_origin))
                late_events, late_prov = (
                    calibration_origin.resolve_role_events_at(
                        index, late_origin))
                early_event = early_events["1627750"][0]
                late_event = late_events["1627750"][0]
                self.assertEqual(early_event["note"], "one day")
                self.assertEqual(early_event["endDate"], "2026-10-30")
                self.assertEqual(late_event["note"], "extended")
                self.assertEqual(late_event["endDate"], "2026-11-10")
                self.assertNotEqual(
                    early_prov["selectedEventVersionDigest"],
                    late_prov["selectedEventVersionDigest"])
                self.assertNotEqual(
                    by_day[early_day]["opportunityEvidence"][
                        "roleEventVersionDigest"],
                    by_day[late_day]["opportunityEvidence"][
                        "roleEventVersionDigest"])
                self.assertEqual(
                    early_origin.isoformat(),
                    by_day[early_day]["predictionOrigin"])
            finally:
                db.close()

    def test_injury_report_and_clear_are_origin_known(self):
        with TemporaryDirectory(prefix="c10b-injury-") as tmp:
            schedule_games = []
            appearance_entries = []
            team_entries = []
            for index in range(16):
                day = _day(index * 2)
                game = f"g{index}"
                schedule_games.append(_game_entry(
                    index, home_id=TEAM_DEN, away_id=TEAM_LAL))
                row = make_row(
                    day, game=game, player="1627750", team=TEAM_DEN,
                    opponent=TEAM_LAL, minutes=30)
                known = (START + timedelta(days=index * 2 + 1)).isoformat() + \
                    "T05:00:00+00:00"
                appearance_entries.append((row, known))
                team_entries.append((_team_rows(game, day), known))
            target_day = _day(15 * 2)  # 2026-10-31
            target_game = "g15"
            # Set tipoff late enough for evening clear qualification.
            schedule_games[-1]["tipoff"] = target_day + "T23:00:00Z"
            issued = "2026-09-30T12:00:00+00:00"
            db = _build_origin_db(
                Path(tmp) / "injury.sqlite3",
                schedule_games=schedule_games,
                appearance_entries=appearance_entries,
                team_game_entries=team_entries,
                snapshots=[{
                    "issued": issued,
                    "body": _snapshot_body(issued, {
                        "1627750": {"id": "1627750", "team": "DEN",
                               "nbaTeamId": TEAM_DEN}}),
                }])
            try:
                from . import injury_report_history as history
                out_edition = make_edition(
                    "2026-10-30T18:00:00+00:00",
                    observed="2026-10-30T18:05:00+00:00",
                    game_id=target_game, date=target_day,
                    home="DEN", away="LAL", matchup="LAL@DEN",
                    home_name="Denver Nuggets",
                    away_name="Los Angeles Lakers",
                    tipoff=target_day + "T23:00:00Z",
                    statuses=[(target_game, "1627750", "Out", "DEN")],
                    slots={"DEN": "submitted", "LAL": "submitted"},
                    source="NBA_INJURY_REPORT")
                history.ingest_edition(
                    db, out_edition, source="NBA_INJURY_REPORT",
                    observed_at="2026-10-30T18:05:00+00:00",
                    recorded_at="2026-10-30T18:05:00+00:00")
                clear_edition = make_edition(
                    "2026-10-31T08:00:00+00:00",
                    observed="2026-10-31T08:01:00+00:00",
                    game_id=target_game, date=target_day,
                    home="DEN", away="LAL", matchup="LAL@DEN",
                    home_name="Denver Nuggets",
                    away_name="Los Angeles Lakers",
                    tipoff=target_day + "T23:00:00Z",
                    statuses=[], slots={"DEN": "submitted", "LAL": "submitted"},
                    source="NBA_INJURY_REPORT")
                history.ingest_edition(
                    db, clear_edition, source="NBA_INJURY_REPORT",
                    observed_at="2026-10-31T08:01:00+00:00",
                    recorded_at="2026-10-31T08:01:00+00:00")
                db.commit()
                index = replay_origin.EvidenceIndex(db)
                cases = {}
                for label, origin in (
                        ("before_report", "2026-10-30T12:00:00+00:00"),
                        ("out", "2026-10-31T06:00:00+00:00"),
                        ("cleared", "2026-10-31T10:00:00+00:00")):
                    report = self._opportunities(
                        index, [target_day], origins={target_day: origin})
                    self.assertEqual(len(report["opportunities"]), 1)
                    self.assertEqual(
                        report["origins"][0]["injuryProvenance"]["mode"],
                        "durable_strict")
                    forecast = calibration_origin.forecast_opportunity(
                        index, report["opportunities"][0], league="L",
                        season="2026", fallback_weights=WEIGHTS,
                        production=False)
                    cases[label] = forecast
                self.assertEqual(
                    cases["before_report"]["injuryStatus"], "unknown")
                self.assertEqual(
                    cases["before_report"]["injuryForecastBasis"],
                    "assumes_playing")
                self.assertGreater(
                    float(np.mean(cases["before_report"]["base"])), 0.0)
                self.assertEqual(cases["out"]["injuryStatus"], "out")
                self.assertEqual(cases["out"]["injuryForecastBasis"],
                                 "official_status_zero")
                self.assertTrue(all(
                    value == 0.0 for value in cases["out"]["base"]))
                self.assertEqual(cases["cleared"]["injuryStatus"],
                                 "not_listed")
                self.assertEqual(cases["cleared"]["injuryForecastBasis"],
                                 "assumes_playing")
                self.assertEqual(cases["before_report"]["base"],
                                 cases["cleared"]["base"])
                self.assertGreater(
                    float(np.mean(cases["cleared"]["base"])), 0.0)
            finally:
                db.close()

    def test_long_history_and_missing_older_revision_coverage(self):
        with TemporaryDirectory(prefix="c10b-long-") as tmp:
            schedule_games = []
            appearance_entries = []
            team_entries = []
            total_games = 120
            for index in range(total_games):
                day = (START + timedelta(days=index * 2)).isoformat()
                game = f"g{index}"
                schedule_games.append(_game_entry(
                    index, home_id=TEAM_DEN, away_id=TEAM_LAL))
                row = make_row(
                    day, game=game, player="1627750", team=TEAM_DEN,
                    opponent=TEAM_LAL, minutes=30)
                known = (START + timedelta(days=index * 2 + 1)).isoformat() + \
                    "T05:00:00+00:00"
                appearance_entries.append((row, known))
                team_entries.append((_team_rows(game, day), known))
            issued = "2026-09-30T12:00:00+00:00"
            # Seed an expired historical frame: coverage says it existed
            # earlier, current row only known after the target origin.
            old_day = (START - timedelta(days=5)).isoformat()
            old_row = make_row(
                old_day, game="old-g", player="p_old", team=TEAM_DEN,
                opponent=TEAM_LAL)
            db = _build_origin_db(
                Path(tmp) / "long.sqlite3",
                schedule_games=schedule_games,
                appearance_entries=appearance_entries,
                team_game_entries=team_entries,
                snapshots=[{
                    "issued": issued,
                    "body": _snapshot_body(issued, {
                        "1627750": {"id": "1627750", "team": "DEN",
                               "nbaTeamId": TEAM_DEN},
                        "p_old": {"id": "p_old", "team": "DEN",
                                  "nbaTeamId": TEAM_DEN}}),
                }],
                raw_extra_rows=[
                    ("INSERT OR REPLACE INTO appearances "
                     "(game,player,date,body,known_from) VALUES (?,?,?,?,?)",
                     ("old-g", "p_old", old_day, replay_origin.pack(old_row),
                      "2028-01-01T00:00:00+00:00")),
                    ("INSERT OR REPLACE INTO appearance_coverage "
                     "(game,player,first_known_from) VALUES (?,?,?)",
                     ("old-g", "p_old", "2026-01-01T00:00:00+00:00")),
                ])
            try:
                index = replay_origin.EvidenceIndex(db)
                target_dates = [
                    (START + timedelta(days=index_ * 2)).isoformat()
                    for index_ in (total_games - 3, total_games - 2,
                                   total_games - 1)]
                through = target_dates[-1]
                report = calibration_origin.replay_cases_origin_report(
                    index=index, outcome_rows=_outcome_rows([
                        row for row, _ in appearance_entries[-3:]]),
                    through=through, max_cases=10, production=False,
                    fit_information_cutoff="2027-06-01T12:00:00+00:00",
                    target_dates=target_dates, league="L", season="2026",
                    fallback_weights=WEIGHTS)
                self.assertEqual(len(report["cases"]), 3)
                for case in report["cases"]:
                    self.assertGreater(
                        len(case.provenance["profileIdentity"].get(
                            "sourceDigest", "")), 10)
                    self.assertGreaterEqual(len(case.base), 96)
                report_long = calibration_origin.replay_cases_origin_report(
                    index=index, outcome_rows=_outcome_rows([
                        row for row, _ in appearance_entries[-3:]]),
                    through=through, max_cases=10, production=False,
                    fit_information_cutoff="2027-06-01T12:00:00+00:00",
                    target_dates=target_dates, league="L", season="2026",
                    fallback_weights=WEIGHTS)
                self.assertEqual(len(report_long["cases"]), 3)
                self.assertTrue(
                    report_long["provenance"]["missingOlderRevisions"])
                self.assertGreaterEqual(
                    report_long["sourceCounts"][
                        "missingOlderRevisionsCases"], 1)
                self.assertTrue(any(
                    case.provenance["coverage"]["missingOlderRevisions"]
                    for case in report_long["cases"]))
            finally:
                db.close()


class C10bCallSiteIntegrationTest(C10bOriginOpportunityTestBase):
    def _refresh_fixture_db(self, path):
        db, rows = _twenty_game_fixture(
            path, g19_team=TEAM_LAL, g19_opp=TEAM_DEN)
        # Add raw NBA schedule + boundaries inputs needed by service refresh.
        nba_schedule = {
            "leagueSchedule": {
                "seasonYear": "2026-27",
                "gameDates": [{
                    "gameDate": "2026-12-05",
                    "games": [{
                        "gameId": "0022600901",
                        "gameDateEst": "2026-12-05T00:00:00",
                        "gameDateTimeUTC": "2026-12-05T00:30:00Z",
                        "gameStatus": 1, "weekNumber": 8,
                        "homeTeam": {
                            "teamId": int(TEAM_DEN), "teamTricode": "DEN",
                            "teamCity": "Denver", "teamName": "Nuggets"},
                        "awayTeam": {
                            "teamId": int(TEAM_LAL), "teamTricode": "LAL",
                            "teamCity": "Los Angeles",
                            "teamName": "Lakers"},
                    }],
                }],
            },
        }
        service._put(
            db, "schedule",
            [nba_schedule, "2026-11-10T12:00:00+00:00"])
        import datetime as dt
        start = dt.datetime(2026, 9, 30, tzinfo=dt.timezone.utc)
        boundaries = []
        for week in range(1, 20):
            start_at = start + dt.timedelta(days=7 * (week - 1))
            end_at = start_at + dt.timedelta(days=7)
            boundaries.append({
                "week": week, "startAt": start_at.isoformat(),
                "endAt": end_at.isoformat()})
        schedule.import_boundaries(
            db, league="L", season="2026", boundaries=boundaries,
            known_from="2026-09-30T00:00:00+00:00",
            source="sleeper_matchup_calendar", verified=True)
        db.commit()
        return db, rows

    def test_refresh_and_prefix_fit_use_shared_corrected_producer(self):
        with TemporaryDirectory(prefix="c10b-callsite-") as tmp:
            db, rows = self._refresh_fixture_db(
                Path(tmp) / "callsite.sqlite3")
            try:
                issued = "2026-11-10T12:00:00+00:00"
                settings = {
                    "season": "2026", "name": "Frozen League",
                    "scoring_settings": dict(STANDARD_WEIGHTS),
                }
                rosters = [{
                    "roster_id": "7", "owner_id": "owner1",
                    "players": ["sleeper1"], "starters": ["sleeper1"],
                }]
                directory = {"sleeper1": {
                    "full_name": "Test Player", "team": "DEN",
                    "active": True}}
                people = {"1627750": {"id": "1627750", "name": "Test Player",
                                 "team": "DEN",
                                 "nbaTeamId": TEAM_DEN}}
                by_sleeper = {"sleeper1": "1627750"}
                with mock.patch.object(
                        sources, "league_inputs",
                        return_value=(settings, rosters, directory,
                                      "owner1")), \
                        mock.patch.object(
                            sources, "player_directory",
                            return_value={"1627750": "Test Player"}), \
                        mock.patch.object(
                            sources, "build_identity",
                            return_value=(people, by_sleeper)), \
                        mock.patch.object(
                            sources, "latest_injuries",
                            return_value=(
                                replay_origin.parse_timestamp(issued), {}, set())), \
                        mock.patch.object(
                            sources, "http_json",
                            side_effect=AssertionError("network")), \
                        mock.patch.object(
                            calibration_origin,
                            "replay_cases_origin_report",
                            wraps=calibration_origin.
                            replay_cases_origin_report) as refresh_spy:
                    service.refresh(
                        db, "L", "tester", offline=True, archive_dir=None,
                        roster="7",
                        now=replay_origin.parse_timestamp(issued))
                    self.assertEqual(refresh_spy.call_count, 1)
                snapshot_row = db.execute(
                    "SELECT body FROM snapshots WHERE league='L' "
                    "AND roster='7' AND issued=?", (issued,)).fetchone()
                snapshot = replay_origin.unpack(snapshot_row[0])
                validation = snapshot["validation"]
                self.assertEqual(validation["source"],
                                 "uncalibrated_fallback")
                self.assertTrue(validation["refitPending"])
                attempt = validation["fitAttempt"]
                self.assertEqual(attempt["fitStatus"],
                                 "UNAVAILABLE_INSUFFICIENT_LABEL_DATE_BLOCKS")
                self.assertEqual(
                    attempt["counts"]["candidateOpportunities"], 19)
                self.assertEqual(
                    attempt["counts"]["authoritativeCases"], 6)
                self.assertTrue(attempt["originEvidenceAuthoritative"])
                self.assertEqual(
                    attempt["opportunitySourceCounts"],
                    {calibration_origin.ORIGIN_OPPORTUNITY_SOURCE: 6})
                self.assertEqual(
                    attempt["outcomeAttachmentCounts"],
                    {"matched": 6})
                # No calibration artifact is fabricated when the authoritative
                # fit is unavailable.
                self.assertEqual([
                    record for record in
                    replay_origin.list_artifact_records(db)
                    if record["kind"] == "calibration"
                    and not record["legacy"]], [])
                # EvidenceIndex prefix fit calls the same corrected producer.
                index = replay_origin.EvidenceIndex(db)
                with mock.patch.object(
                        calibration_origin,
                        "replay_cases_origin_report",
                        wraps=calibration_origin.
                        replay_cases_origin_report) as prefix_spy:
                    evidence = index.evidence(
                        issued, target_date="2026-11-09", policy="strict",
                        calibration_mode="prefix", include_team=True,
                        include_role_events=True, include_injuries=True,
                        include_schedule=True, league="L", season="2026",
                        scoring_weights=WEIGHTS,
                        scoring_provenance="test_explicit",
                        fallback_weights=WEIGHTS)
                    self.assertEqual(prefix_spy.call_count, 1)
                selection = evidence["calibrationSelection"]
                self.assertEqual(selection["reason"],
                                 "PREFIX_FIT_UNAVAILABLE")
                prefix_attempt = selection["fitAttempt"]
                self.assertEqual(
                    prefix_attempt["fitStatus"],
                    "UNAVAILABLE_INSUFFICIENT_LABEL_DATE_BLOCKS")
                self.assertEqual(
                    prefix_attempt["fitInformationCutoffSource"],
                    "replay_origin")
                self.assertEqual(
                    prefix_attempt["counts"]["candidateOpportunities"], 19)
                self.assertEqual(
                    prefix_attempt["counts"]["authoritativeCases"], 6)
                self.assertTrue(
                    prefix_attempt["originEvidenceAuthoritative"])
                self.assertEqual(
                    evidence["calibration"]["source"],
                    "uncalibrated_fallback")
                unavailable_entry = next(
                    item for item in evidence["unavailable"]
                    if item["evidence"] == "calibration_artifact")
                self.assertIn("fitAttempt", unavailable_entry)
                self.assertEqual(
                    unavailable_entry["fitAttempt"]["counts"][
                        "authoritativeCases"], 6)
            finally:
                db.close()

    def test_successful_fit_metadata_assembly_uses_origin_context(self):
        with TemporaryDirectory(prefix="c10b-fitmeta-") as tmp:
            db, rows = _twenty_game_fixture(
                Path(tmp) / "fitmeta.sqlite3",
                g19_team=TEAM_LAL, g19_opp=TEAM_DEN)
            try:
                index = replay_origin.EvidenceIndex(db)
                dates = [_day(i * 2) for i in range(20)]
                diagnostics = {}
                real_prepare = calibration._prepare_release_selection

                def small_split_prepare(cases, **kwargs):
                    # The C10a timing fixture has six authoritative cases,
                    # below the C12 release sample minima.  Keep the real
                    # origin cases/context but give a bounded diagnostic split
                    # so metadata assembly through the C12 path can be
                    # inspected (the gate itself fails closed on sample size).
                    prepared = real_prepare(cases, **kwargs)
                    allowed = list(prepared["allowed"])
                    pre = calibration.predeclare_selection(
                        allowed, through=kwargs.get("through"),
                        scoring=kwargs.get("scoring"),
                        development_start=allowed[2].day,
                        release_check_start=allowed[4].day,
                        source="derived_within_call",
                        frozen_before_outcomes=False)
                    train, development, release = \
                        calibration._partition_cases(allowed, pre)
                    prepared.update({
                        "reason": None,
                        "predeclaration": pre,
                        "train": train,
                        "development": development,
                        "release": release,
                    })
                    return prepared

                with mock.patch.object(
                        calibration, "_prepare_release_selection",
                        side_effect=small_split_prepare):
                    result = calibration.fit_release(
                        None, None, WEIGHTS, "2026-11-08",
                        evidence_index=index, target_dates=dates,
                        fit_information_cutoff=FIT_CUTOFF,
                        fit_cutoff_source="refresh_issued",
                        league="L", season="2026", roster="7",
                        fallback_weights=WEIGHTS,
                        diagnostics=diagnostics)
                self.assertIsNotNone(result)
                metadata = result["fitMetadata"]
                self.assertEqual(metadata["fitStatus"],
                                 "fit_authoritative_labels")
                self.assertTrue(metadata["authoritativeFitEligible"])
                self.assertFalse(metadata["diagnosticOnly"])
                self.assertTrue(metadata["originEvidenceAuthoritative"])
                self.assertEqual(metadata["fitCasesUsed"], 6)
                self.assertEqual(metadata["authoritativeFitLabelsUsed"], 6)
                self.assertEqual(
                    result["replayProvenance"]["mode"],
                    "chronological_origin_known_opportunities")
                self.assertEqual(
                    result["replayProvenance"]["originContextVersion"],
                    "c10b-origin-context-1")
                self.assertTrue(diagnostics["fitResultAvailable"])
                self.assertTrue(diagnostics["originEvidenceAuthoritative"])
                self.assertEqual(
                    diagnostics["opportunitySourceCounts"],
                    {calibration_origin.ORIGIN_OPPORTUNITY_SOURCE: 6})
                self.assertFalse(result["releaseCheck"]["gatePassed"])
                self.assertTrue(result["releaseCheck"]["retainedDefault"])
                self.assertTrue(diagnostics["releasedFallbackRetained"])
            finally:
                db.close()


if __name__ == "__main__":
    import unittest
    unittest.main()
