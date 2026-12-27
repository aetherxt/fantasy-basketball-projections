import copy
import json
import math
import unittest
from collections import defaultdict
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from fantasy_projections import (absence_pilot, closing, form, role_validation,
                                 schedule, service, short_game, sources,
                                 thin_history, weekly)
from fantasy_projections.context import TeamHistory
from fantasy_projections.model import forecast, make_profile, score
from fantasy_projections.service import add_role_event, connect, pack, player_view, unpack


def make_row(i, *, day=None, minutes=30.0, regulation=None, starter=True, team="DEN",
             opponent="LAL", game=None, player="p1", fga=16, fgm=7, fg3a=5, fg3m=2, fta=4, ftm=3,
             oreb=1, dreb=5, ast=4, stl=1, blk=0, tov=2, pf=2, status="played",
             quarter=True, overtime=False, pace=None):
    day = day or (date(2026, 1, 1) + timedelta(days=i * 2)).isoformat()
    row = {
        "game": game or f"g{i}", "date": day, "player": player, "team": team,
        "opponent": opponent, "min": minutes, "starter": starter, "status": status,
        "fga": fga, "fgm": fgm, "fg3a": fg3a, "fg3m": fg3m, "fta": fta, "ftm": ftm,
        "oreb": oreb, "dreb": dreb, "ast": ast, "stl": stl, "blk": blk,
        "tov": tov, "pf": pf, "tf": 0, "ff": 0,
        "pts": 2 * (fgm - fg3m) + 3 * fg3m + ftm,
    }
    if quarter:
        reg = minutes if regulation is None else regulation
        cells = [{"seconds": reg * 60 / 4, "attempts": [0, 0, 0], "makes": [0, 0, 0]}
                 for _ in range(4)]
        cells.append({"seconds": 300.0 if overtime else 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]})
        row["quarter"] = cells
        fill_quarter_counts(row)
    return row


def dnp_row(i, day=None, team="DEN"):
    return {"game": f"dnp{i}", "date": day or (date(2026, 1, 1) + timedelta(days=i * 2)).isoformat(),
            "player": "p1", "team": team, "opponent": "LAL", "min": 0, "status": "dnp"}


def fill_quarter_counts(row, period=3):
    """Put the row's complete shot totals in one quarter cell."""
    row["quarter"][period]["attempts"] = [row["fga"] - row["fg3a"], row["fg3a"], row["fta"]]
    row["quarter"][period]["makes"] = [row["fgm"] - row["fg3m"], row["fg3m"], row["ftm"]]


def synthetic_histories():
    histories = defaultdict(list)
    for p in range(8):
        for i in range(16):
            role = 34 if p % 2 == 0 else 22
            jitter = (i % 3 - 1) * 2
            row = make_row(p * 20 + i, minutes=role + jitter, starter=p % 2 == 0,
                           fga=12 + p, fgm=5 + (p % 3), fg3a=4 + (p % 2), fg3m=1 + (p % 2),
                           fta=3, ftm=2 + (p % 2), ast=3 + (p % 4), oreb=1, dreb=4,
                           stl=1, blk=p % 2)
            row["player"] = f"p{p}"
            histories[f"p{p}"].append(row)
    return histories


class FormModelTest(unittest.TestCase):
    def test_regulation_minutes_and_overtime(self):
        row = make_row(0, minutes=38, regulation=36, overtime=True)
        self.assertAlmostEqual(form.regulation_minutes(row), 36.0)
        self.assertTrue(form.overtime(row))
        row["quarter"][0]["seconds"] = 0
        row["quarter"][1]["seconds"] = 0
        row["quarter"][2]["seconds"] = 0
        row["quarter"][3]["seconds"] = 480
        self.assertAlmostEqual(form.regulation_minutes(row), 8.0)
        ded = make_row(1, minutes=20, quarter=False)
        self.assertIsNone(form.regulation_minutes(ded))
        self.assertFalse(form.overtime(ded))

    def test_observations_skip_dnp_exposure_and_use_pace(self):
        rows = [
            make_row(0, minutes=30, day="2026-01-01"),
            dnp_row(1, day="2026-01-03"),
            make_row(2, minutes=4, day="2026-01-05"),
        ]
        pace = {("g0", "DEN"): 110.0, ("g2", "DEN"): 90.0}
        obs = form.prepare_observations(rows, pace, cutoff=date(2026, 1, 5))
        self.assertEqual([o["played"] for o in obs], [True, False, True])
        self.assertAlmostEqual(obs[0]["exposure"], 33.0)
        self.assertAlmostEqual(obs[2]["exposure"], 3.6)
        self.assertFalse(obs[1]["played"])
        # Short game contributes only its four minutes of rate exposure.
        played = [o for o in obs if o["played"]]
        a, b = form.gamma_posterior(played, "fga2", (10.0, 20.0), 60.0)
        decay = .5 ** (4 / 60.0)
        self.assertAlmostEqual(b, 20.0 + decay * 33.0 + 3.6, places=6)

    def test_verified_possessions_take_precedence(self):
        row = make_row(0, minutes=30, day="2026-01-01")
        row["possessionsVerified"] = True
        row["onCourtPossessions"] = 64.5
        obs = form.prepare_observations([row], cutoff=date(2026, 1, 1))
        self.assertAlmostEqual(obs[0]["exposure"], 64.5)
        self.assertTrue(obs[0]["verifiedPossessions"])
        self.assertEqual(form._exposure_basis(obs), "per_possession")

    def test_discounted_updates_use_elapsed_days_and_exposure(self):
        obs = form.prepare_observations([
            make_row(0, day="2026-01-01", minutes=20, fta=4),
            make_row(1, day="2026-01-11", minutes=10, fta=4),
        ])
        gamma = form.gamma_posterior(obs, "fta", (10.0, 100.0), 10.0, through=date(2026, 1, 11))
        # Before game 2 the posterior decays halfway to the prior, then exposure is added.
        expected_a = 10.0 + .5 * 4.0 + 4.0
        expected_b = 100.0 + .5 * (20.0 + 100.0 - 100.0) + 10.0
        self.assertAlmostEqual(gamma[0], expected_a, places=6)
        self.assertAlmostEqual(gamma[1], expected_b, places=6)
        beta = form.beta_posterior(obs, "ft", (3.0, 1.0), 10.0, through=date(2026, 1, 11))
        self.assertAlmostEqual(beta[0], 3.0 + .5 * 3.0 + 3.0)
        self.assertAlmostEqual(beta[1], 1.0 + .5 * 1.0 + 1.0)

    def test_gamma_beta_prior_kept_when_no_observations(self):
        a, b = form.gamma_posterior([], "ast", (5.0, 10.0), 30.0, through=date(2026, 1, 1))
        self.assertEqual((a, b), (5.0, 10.0))
        a, b = form.beta_posterior([], "fg3", (30.0, 70.0), 30.0, through=date(2026, 1, 1))
        self.assertEqual((a, b), (30.0, 70.0))

    def test_hmm_fit_filter_ordering_dnp_and_ot(self):
        histories = synthetic_histories()
        hmm = form.fit_hmm(histories, date(2026, 3, 1))
        self.assertEqual(hmm["states"], ["reduced", "typical", "expanded"])
        self.assertLess(hmm["mu"][0], hmm["mu"][1])
        self.assertLess(hmm["mu"][1], hmm["mu"][2])
        self.assertAlmostEqual(sum(hmm["initial"]), 1.0, places=6)
        for row in hmm["transition"]:
            self.assertAlmostEqual(sum(row), 1.0, places=5)
        obs = form.prepare_observations(histories["p0"], cutoff=date(2026, 3, 1))
        seq = [o for o in obs if o["played"] and o["regulationMinutes"]]
        # A DNP row between played appearances is not a state transition.
        with_dnp = sorted(seq + [form.prepare_observations([dnp_row(0)], cutoff=date(2026, 3, 1))[0]],
                          key=lambda o: (o["date"], o["game"]))
        valid = [o for o in with_dnp if o["played"] and o["regulationMinutes"]]
        alpha = form.filter_hmm(valid, hmm)
        self.assertEqual(len(alpha), len(seq))
        for probs in alpha:
            self.assertAlmostEqual(float(probs.sum()), 1.0, places=6)
        # Missing regulation minutes cannot inform the minutes HMM.
        missing = make_row(100, minutes=20, quarter=False)
        obs_missing = form.prepare_observations([missing], cutoff=date(2026, 12, 31))
        self.assertEqual([o for o in obs_missing if o["regulationMinutes"]], [])

    def test_hmm_anchors_and_known_from(self):
        histories = synthetic_histories()
        hmm = form.fit_hmm(histories, date(2026, 3, 1))
        events = [{"type": "bench", "effectiveDate": "2026-01-15", "knownFrom": "2026-01-14T12:00:00+00:00"}]
        obs = [o for o in form.prepare_observations(histories["p1"], cutoff=date(2026, 3, 1))
               if o["played"] and o["regulationMinutes"]]
        center = form._player_center(obs, hmm)
        anchored = form.filter_hmm(obs, hmm, events, as_of="2026-01-14T12:00:00+00:00", center=center)
        late_known = form.filter_hmm(obs, hmm, events, as_of="2026-01-13T12:00:00+00:00", center=center)
        after = form._anchors_by_observation(obs, events, as_of="2026-01-16T00:00:00")
        first = min(after)
        self.assertGreaterEqual(obs[first]["date"], date(2026, 1, 15))
        # The anchor is visible at its effective appearance and is ignored until known.
        self.assertFalse(np.allclose(anchored[first], late_known[first]))
        self.assertGreater(anchored[first][1], .5)

    def test_role_priors_and_cohort_fallback(self):
        histories = synthetic_histories()
        priors = form.fit_role_priors(histories, date(2026, 3, 1))
        self.assertEqual(priors["version"], form.COHORT_VERSION)
        self.assertGreaterEqual(len(priors["cohorts"]), 1)
        for cohort in priors["cohorts"]:
            self.assertTrue(cohort["rates"]["fga2"] > 0)
        played = [o for o in form.prepare_observations(histories["p0"], cutoff=date(2026, 3, 1))
                  if o["played"]]
        cohort = form.assign_cohort(played, priors)
        self.assertIsInstance(cohort, int)
        # Fewer than eight games falls back to the league prior.
        self.assertIsNone(form.assign_cohort(played[:5], priors))
        league_prior = form._prior_for(priors, None, "rates")
        self.assertIn("fga3", league_prior)

    def test_exact_beta_binomial_and_negative_binomial_tails(self):
        # P(>=7 makes in 9 attempts) under Beta(36, 64).
        def direct(attempts, observed, a, b):
            total = 0.0
            for m in range(observed, attempts + 1):
                logp = (math.lgamma(attempts + 1) - math.lgamma(m + 1) - math.lgamma(attempts - m + 1)
                        + math.lgamma(m + a) + math.lgamma(attempts - m + b)
                        - math.lgamma(attempts + a + b)
                        - math.lgamma(a) - math.lgamma(b) + math.lgamma(a + b))
                total += math.exp(logp)
            return total
        for args in [(9, 7, 36, 64), (9, 9, 10, 10), (20, 15, 8, 20), (5, 3, 2, 2)]:
            self.assertAlmostEqual(form._beta_binomial_tail(*args), direct(*args), places=9)
        self.assertEqual(form._beta_binomial_tail(9, 0, 10, 10), 1.0)
        self.assertIsNone(form._beta_binomial_tail(0, 0, 10, 10))
        # Negative-binomial P(Y >= 3) for Gamma-Poisson with shape 4.2, rate 10, exposure 25.
        def pmf(k):
            shape, rate, exposure = 4.2, 10.0, 25.0
            p = rate / (rate + exposure)
            return math.exp(math.lgamma(k + shape) - math.lgamma(shape) - math.lgamma(k + 1)
                            + shape * math.log(p) + k * math.log(1 - p))
        expected = 1 - sum(pmf(k) for k in range(3))
        self.assertAlmostEqual(form._nb_tail(3, 25.0, 4.2, 10.0), expected, places=9)
        self.assertEqual(form._nb_tail(0, 25.0, 4.2, 10.0), 1.0)

    def test_build_form_periods_scenarios_gate_and_determinism(self):
        histories = synthetic_histories()
        # Give p0 a clear 3P efficiency jump with enough attempts.
        rows = histories["p0"]
        for row in rows[-8:]:
            row.update(fg3a=10, fg3m=7)
        hmm = form.fit_hmm(histories, date(2026, 3, 1))
        priors = form.fit_role_priors(histories, date(2026, 3, 1))
        player = {"id": "p0", "name": "Player Zero", "team": "DEN"}
        weights = {"pts": 1, "reb": 1.2, "ast": 1.5, "blk": 2, "stl": 2, "to": -1, "fg3m": .5}
        upcoming = [{
            "gameId": "u1", "date": "2026-03-02", "week": 1, "opponent": "LAL",
            "tipoff": "2026-03-02T00:00:00Z", "forecastBasis": "assumes_playing",
            "availability": {"status": "not_listed"}, "forecastId": "f1", "paceFactor": 1.05,
        }]
        kwargs = dict(hmm_params=hmm, role_priors=priors, as_of="2026-03-01T12:00:00+00:00",
                      data_through="2026-03-01", cutoff_date=date(2026, 3, 1),
                      scenario_draws=160, interval_draws=240)
        first = form.build_form(rows, player, weights, upcoming, **kwargs)
        second = form.build_form(rows, player, weights, upcoming, **kwargs)
        self.assertEqual(first, second)
        self.assertEqual(first["periods"]["evidence"]["playedGames"], 8)
        self.assertEqual(first["periods"]["baseline"]["playedGames"], 8)
        self.assertEqual(first["periods"]["evidence"]["starts"], 8)
        for group in first["role"]["opportunities"].values():
            for signal in group["signals"].values():
                self.assertIn("baseline", signal)
                self.assertIn("current", signal)
                self.assertIn("change", signal)
                self.assertIn("interval80", signal["change"])
                self.assertIn("exposureBasis", signal)
        self.assertIn("fg3", first["efficiency"])
        self.assertTrue(first["coverage"]["updatedEfficiencyScenario"])
        scenario = first["scenarios"][0]
        names = ("priorRoleBaselineConversion", "currentRoleBaselineConversion",
                 "currentRoleUpdatedEfficiency")
        for name in names:
            self.assertIn(name, scenario["scenarios"])
            self.assertIn("projectedFpts", scenario["scenarios"][name])
            self.assertIn("p25", scenario["scenarios"][name]["projectedFpts"])
            self.assertIn("p75", scenario["scenarios"][name]["projectedFpts"])
        self.assertEqual(scenario["unchangedContext"],
                         ["pace", "overtime_probability", "opponent_identity", "status_rule"])
        # League scoring applied per draw: changing a weight changes scenario FPTS.
        heavier = {**weights, "fg3m": 4.0}
        changed = form.build_form(rows, player, heavier, upcoming, **kwargs)
        self.assertNotEqual(
            changed["scenarios"][0]["scenarios"]["currentRoleBaselineConversion"]["projectedFpts"],
            scenario["scenarios"]["currentRoleBaselineConversion"]["projectedFpts"])
        # Official Doubtful/Out zero rule is inherited.
        zero_upcoming = [{**upcoming[0], "forecastBasis": "official_status_zero",
                          "availability": {"status": "Doubtful"}}]
        zero = form.build_form(rows, player, weights, zero_upcoming, **kwargs)
        self.assertEqual(zero["scenarios"][0]["scenarios"]["priorRoleBaselineConversion"]
                         ["projectedFpts"]["p90"], 0)
        self.assertFalse(zero["scenarios"][0]["updatedEfficiencyGate"]["included"])
        # Latest game surprise measures against pregame baseline posteriors.
        latest = first["latestGame"]
        self.assertEqual(latest["gameId"], rows[-1]["game"])
        self.assertIn("upperTailProbability", latest["minutes"])
        self.assertIn("pAtLeastObserved", latest["conversion"]["fg3"])
        self.assertIn("pAtLeastObserved", latest["counts"]["ast"])
        self.assertGreaterEqual(latest["fpts"]["expectedMedian"], 0)

    def test_latest_game_surprise_is_pregame_and_conversion_uses_realized_attempts(self):
        histories = synthetic_histories()
        rows = copy.deepcopy(histories["p0"])
        target = rows[-1]
        hmm = form.fit_hmm(histories, date(2026, 3, 1))
        priors = form.fit_role_priors(histories, date(2026, 3, 1))
        player = {"id": "p0", "name": "Player Zero", "team": "DEN"}
        weights = {"pts": 1, "reb": 1.2, "ast": 1.5, "blk": 2, "stl": 2, "to": -1, "fg3m": .5}
        upcoming = [{
            "gameId": "u1", "date": "2026-03-02", "week": 1, "opponent": "LAL",
            "tipoff": "2026-03-02T00:00:00Z", "forecastBasis": "assumes_playing",
            "availability": None, "paceFactor": 1.0,
        }]
        def build(use_rows, pace, **overrides):
            kwargs = dict(
                hmm_params=hmm, role_priors=priors, pace_by_game=pace,
                as_of="2026-03-01T12:00:00+00:00", cutoff_date=date(2026, 3, 1),
                scenario_draws=120, interval_draws=200)
            kwargs.update(overrides)
            return form.build_form(use_rows, player, weights, upcoming, **kwargs)["latestGame"]

        pace_base = {(row["game"], "DEN"): 100.0 for row in rows}
        baseline = build(rows, pace_base)

        # Target game's realized pace must not move pregame minutes/attempts/FPTS.
        pace_target = dict(pace_base)
        pace_target[(target["game"], "DEN")] = 155.0
        paced = build(rows, pace_target)
        self.assertNotEqual(baseline["exposure"], paced["exposure"])
        for key in ("minutes", "attempts", "fpts"):
            self.assertEqual(baseline[key], paced[key])

        # Later played games (and refresh-time pooled fits fitted after them)
        # must not leak backward into the target game's pregame distributions.
        later = copy.deepcopy(rows)
        later.append(make_row(100, day=(date.fromisoformat(target["date"])
                                        + timedelta(days=3)).isoformat(),
                              minutes=41, fg3a=12, fg3m=8, fga=20, fgm=12))
        later.append(make_row(101, day=(date.fromisoformat(target["date"])
                                        + timedelta(days=5)).isoformat(),
                              minutes=39, fg3a=11, fg3m=7, fga=19, fgm=11))
        extended_histories = dict(histories)
        extended_histories["p0"] = later
        extended_hmm = form.fit_hmm(extended_histories, date(2026, 3, 15))
        extended_priors = form.fit_role_priors(extended_histories, date(2026, 3, 15))
        before_later = build(
            rows, pace_base, cutoff_date=date.fromisoformat(target["date"]),
            as_of=target["date"] + "T12:00:00+00:00",
            surprise_hmm_params=hmm, surprise_role_priors=priors)
        after_later = build(
            later, pace_base, cutoff_date=date.fromisoformat(target["date"]),
            as_of=target["date"] + "T12:00:00+00:00",
            surprise_hmm_params=extended_hmm, surprise_role_priors=extended_priors)
        for key in ("minutes", "attempts", "fpts", "conversion"):
            self.assertEqual(before_later[key], after_later[key])

        # Realized attempts still change the explicitly conditional conversion
        # check, while the pregame predictive distribution stays fixed.
        changed_rows = copy.deepcopy(rows)
        changed_rows[-1].update(fg3a=14, fg3m=9, fga=26, fgm=16)
        changed = build(changed_rows, pace_base)
        self.assertNotEqual(changed["attempts"], baseline["attempts"])
        self.assertEqual(changed["attempts"]["fga3"]["expectedMedian"],
                         baseline["attempts"]["fga3"]["expectedMedian"])
        self.assertEqual(changed["attempts"]["fga3"]["expectedInterval80"],
                         baseline["attempts"]["fga3"]["expectedInterval80"])
        self.assertEqual(changed["fpts"]["expectedMedian"], baseline["fpts"]["expectedMedian"])
        self.assertEqual(changed["fpts"]["expectedInterval80"],
                         baseline["fpts"]["expectedInterval80"])
        self.assertEqual(changed["conversion"]["fg3"]["baselineRate"],
                         baseline["conversion"]["fg3"]["baselineRate"])
        self.assertNotEqual(changed["conversion"]["fg3"]["pAtLeastObserved"],
                            baseline["conversion"]["fg3"]["pAtLeastObserved"])

    def test_form_scenarios_and_predictive_minutes_honor_upcoming_role_events(self):
        histories = synthetic_histories()
        rows = histories["p0"]
        hmm = form.fit_hmm(histories, date(2026, 3, 1))
        priors = form.fit_role_priors(histories, date(2026, 3, 1))
        player = {"id": "p0", "name": "Player Zero", "team": "DEN"}
        weights = {"pts": 1, "reb": 1.2, "ast": 1.5, "blk": 2, "stl": 2, "to": -1}
        upcoming = [{
            "gameId": "u1", "date": "2026-03-02", "week": 1, "opponent": "LAL",
            "tipoff": "2026-03-02T00:00:00Z", "forecastBasis": "assumes_playing",
            "availability": {"status": "not_listed"}, "forecastId": "f1", "paceFactor": 1.0,
        }]
        kwargs = dict(hmm_params=hmm, role_priors=priors, as_of="2026-03-01T12:00:00+00:00",
                      cutoff_date=date(2026, 3, 1), scenario_draws=240, interval_draws=300)
        plain = form.build_form(rows, player, weights, upcoming, **kwargs)
        cap = [{"type": "minutes_cap", "effectiveDate": "2026-03-02",
                "knownFrom": "2026-02-28T12:00:00+00:00"}]
        with_event = form.build_form(rows, player, weights, upcoming, events=cap, **kwargs)
        late = [{"type": "minutes_cap", "effectiveDate": "2026-03-02",
                 "knownFrom": "2026-03-02T12:00:00+00:00"}]
        hidden = form.build_form(rows, player, weights, upcoming, events=late, **kwargs)
        self.assertEqual(plain, hidden)
        self.assertLess(with_event["role"]["minutes"]["current"]["predictiveMinutes"]["p50"],
                        plain["role"]["minutes"]["current"]["predictiveMinutes"]["p50"])
        for name in ("priorRoleBaselineConversion", "currentRoleBaselineConversion"):
            self.assertLess(
                with_event["scenarios"][0]["scenarios"][name]["projectedFpts"]["p50"],
                plain["scenarios"][0]["scenarios"][name]["projectedFpts"]["p50"])

    def test_efficiency_gate_withheld_for_thin_or_inconclusive_change(self):
        histories = synthetic_histories()
        hmm = form.fit_hmm(histories, date(2026, 3, 1))
        priors = form.fit_role_priors(histories, date(2026, 3, 1))
        player = {"id": "p0", "name": "Player Zero", "team": "DEN"}
        weights = {"pts": 1, "reb": 1, "ast": 1}
        upcoming = [{"gameId": "u1", "date": "2026-03-02", "week": 1, "opponent": "LAL",
                     "forecastBasis": "assumes_playing", "availability": None, "paceFactor": 1.0}]
        summary = form.build_form(
            histories["p0"], player, weights, upcoming, hmm_params=hmm, role_priors=priors,
            as_of="2026-03-01T12:00:00+00:00", cutoff_date=date(2026, 3, 1),
            scenario_draws=120, interval_draws=200)
        self.assertFalse(summary["coverage"]["updatedEfficiencyScenario"])
        self.assertIsNone(summary["scenarios"][0]["scenarios"]["currentRoleUpdatedEfficiency"])
        self.assertIn("UPDATED_EFFICIENCY_SCENARIO_WITHHELD", summary["coverage"]["reasons"])

    def test_updated_efficiency_gate_changes_only_passing_shot_type(self):
        histories = synthetic_histories()
        rows = histories["p0"]
        # 3P clears its gate (80 attempts, ~70%); 2P (16 attempts) and FT
        # (24 attempts) remain thin and must keep baseline conversion.
        for row in rows[-8:]:
            row.update(fg3a=10, fg3m=7, fga=12, fgm=7, fta=3, ftm=0)
        hmm = form.fit_hmm(histories, date(2026, 3, 1))
        priors = form.fit_role_priors(histories, date(2026, 3, 1))
        player = {"id": "p0", "name": "Player Zero", "team": "DEN"}
        weights = {"pts": 1, "reb": 1.2, "ast": 1.5, "blk": 2, "stl": 2, "to": -1, "fg3m": .5}
        upcoming = [{
            "gameId": "u1", "date": "2026-03-02", "week": 1, "opponent": "LAL",
            "tipoff": "2026-03-02T00:00:00Z", "forecastBasis": "assumes_playing",
            "availability": None, "paceFactor": 1.0,
        }]
        captured = []
        original = form._simulate_box_scores
        def spy(*args, **kwargs):
            captured.append(args[2])
            return original(*args, **kwargs)
        with mock.patch.object(form, "_simulate_box_scores", side_effect=spy):
            summary = form.build_form(
                rows, player, weights, upcoming, hmm_params=hmm, role_priors=priors,
                as_of="2026-03-01T12:00:00+00:00", cutoff_date=date(2026, 3, 1),
                scenario_draws=120, interval_draws=200)
        gate = summary["scenarios"][0]["updatedEfficiencyGate"]
        self.assertTrue(gate["included"])
        self.assertFalse(gate["shotTypes"]["fg2"]["included"])
        self.assertTrue(gate["shotTypes"]["fg3"]["included"])
        self.assertFalse(gate["shotTypes"]["ft"]["included"])
        self.assertEqual(gate["updatedShotTypes"], ["fg3"])
        self.assertEqual(gate["changedShotTypes"], ["fg3"])
        # Last three simulator calls: prior-role baseline, current-role baseline,
        # updated-efficiency scenario. The first call is latest-game surprise.
        prior_posts, current_base_posts, updated_posts = captured[-3:]
        def same(left, right):
            return all(np.allclose(a, b) for a, b in zip(left, right))
        for shot in form.SHOT_STATS:
            self.assertTrue(same(prior_posts[shot], current_base_posts[shot]))
        self.assertTrue(same(updated_posts["fg2"], prior_posts["fg2"]))
        self.assertTrue(same(updated_posts["ft"], prior_posts["ft"]))
        self.assertFalse(same(updated_posts["fg3"], prior_posts["fg3"]))

    def test_player_view_embeds_form_only_when_requested(self):
        snapshot = {
            "people": {"p0": {"id": "p0", "name": "Player Zero"}},
            "forecasts": {"p0": []}, "results": {"p0": []},
            "forms": {"p0": {"formVersion": form.FORM_VERSION}},
        }
        self.assertNotIn("form", player_view(snapshot, "p0"))
        self.assertEqual(player_view(snapshot, "p0", include_form=True)["form"]["formVersion"],
                         form.FORM_VERSION)
        old = {k: v for k, v in snapshot.items() if k != "forms"}
        self.assertNotIn("form", player_view(old, "p0", include_form=True))

    def test_player_view_form_scenarios_follow_date_filter_without_mutating_snapshot(self):
        games = [{"gameId": f"g{day}", "date": f"2026-12-{day:02d}"} for day in range(1, 7)]
        scenarios = [{"gameId": f"g{day}", "date": f"2026-12-{day:02d}"}
                     for day in range(1, 7)]
        saved_form = {
            "formVersion": form.FORM_VERSION,
            "periods": {"baseline": {"playedGames": 10}},
            "scenarios": scenarios,
        }
        snapshot = {
            "people": {"p0": {"id": "p0", "name": "Player Zero"}},
            "forecasts": {"p0": games}, "results": {"p0": []},
            "forms": {"p0": saved_form},
        }
        single = player_view(snapshot, "p0", start="2026-12-03", end="2026-12-03",
                             include_form=True)
        self.assertEqual([game["gameId"] for game in single["games"]], ["g3"])
        self.assertEqual([item["gameId"] for item in single["form"]["scenarios"]], ["g3"])
        self.assertEqual(single["form"]["periods"], saved_form["periods"])
        # Saved snapshot remains untouched.
        self.assertEqual(len(snapshot["forms"]["p0"]["scenarios"]), 6)
        self.assertEqual([item["gameId"] for item in snapshot["forms"]["p0"]["scenarios"]],
                         [f"g{day}" for day in range(1, 7)])
        empty = player_view(snapshot, "p0", start="2027-01-01", end="2027-01-02",
                            include_form=True)
        self.assertEqual(empty["games"], [])
        self.assertEqual(empty["form"]["scenarios"], [])
        full = player_view(snapshot, "p0", include_form=True)
        self.assertEqual(len(full["form"]["scenarios"]), 6)

    def test_state_version_changes_when_prior_appearance_changes(self):
        rows = [make_row(i) for i in range(5)]
        cutoff = date(2026, 1, 20)
        before = form._state_hash("p1", rows, cutoff)
        modified = copy.deepcopy(rows)
        modified[1]["fta"] += 1
        after = form._state_hash("p1", modified, cutoff)
        self.assertNotEqual(before, after)
        self.assertEqual(before, form._state_hash("p1", list(reversed(rows)), cutoff))


    def test_elapsed_day_transitions_and_short_game_reliability(self):
        histories = synthetic_histories()
        hmm = form.fit_hmm(histories, date(2026, 3, 1))
        self.assertEqual(len(hmm["transitionDaily"]), 3)
        for row in hmm["transitionDaily"]:
            self.assertAlmostEqual(sum(row), 1.0, places=6)
            self.assertTrue(all(x >= 0 for x in row))
        short = form._transition_for_gap(hmm, date(2026, 1, 1), date(2026, 1, 2))
        long = form._transition_for_gap(hmm, date(2026, 1, 1), date(2026, 1, 30))
        self.assertFalse(np.allclose(short, long))
        obs = [o for o in form.prepare_observations(histories["p0"], cutoff=date(2026, 3, 1))
               if o["played"] and o["regulationMinutes"]]
        center = form._player_center(obs, hmm)
        weights = form._observation_reliability(obs, center)
        self.assertTrue(all(form.SHORT_GAME_RELIABILITY_FLOOR <= w <= 1 for w in weights))
        tiny = dict(obs[-1], regulationMinutes=3.0)
        tempered = form._weighted_log_emissions([tiny], hmm, center)
        raw = form._log_emissions([tiny], hmm, center)
        self.assertTrue(np.all(np.abs(tempered) <= np.abs(raw) + 1e-12))

    def test_role_forecast_context_honors_event_times_and_starts(self):
        histories = synthetic_histories()
        hmm = form.fit_hmm(histories, date(2026, 3, 1))
        rows = histories["p0"]
        player = {"id": "p0", "team": "DEN"}
        kwargs = dict(hmm_params=hmm, cutoff_date=date(2026, 3, 1),
                      target_date=date(2026, 3, 2))
        before = form.role_forecast_context(
            rows, player, as_of="2026-03-01T00:00:00+00:00", **kwargs)
        known = [{"type": "bench", "effectiveDate": "2026-03-02",
                  "knownFrom": "2026-02-28T12:00:00+00:00"}]
        hidden = [{"type": "bench", "effectiveDate": "2026-03-02",
                   "knownFrom": "2026-03-01T12:00:00+00:00"}]
        with_event = form.role_forecast_context(
            rows, player, as_of="2026-03-01T00:00:00+00:00", events=known, **kwargs)
        without_event = form.role_forecast_context(
            rows, player, as_of="2026-03-01T00:00:00+00:00", events=hidden, **kwargs)
        self.assertEqual(len(before["stateProbabilities"]), 3)
        self.assertAlmostEqual(sum(before["stateProbabilities"]), 1.0, places=4)
        self.assertLess(with_event["startProbability"], without_event["startProbability"])
        self.assertFalse(np.allclose(with_event["stateProbabilities"],
                                     without_event["stateProbabilities"]))
        self.assertEqual(with_event["appliedEvents"][0]["type"], "bench")
        self.assertEqual(without_event["appliedEvents"], [])
        # A time-bounded note applies only through its end date.
        bounded = [{"type": "minutes_cap", "effectiveDate": "2026-03-02",
                    "endDate": "2026-03-02", "knownFrom": "2026-02-28T12:00:00+00:00"}]
        active = form._active_events(bounded, "2026-03-01T00:00:00+00:00", date(2026, 3, 2))
        expired = form._active_events(bounded, "2026-03-01T00:00:00+00:00", date(2026, 3, 3))
        self.assertEqual(len(active), 1)
        self.assertEqual(expired, [])

    def test_closing_features_use_reconciled_stints_and_separate_overtime(self):
        accumulator = closing.ClosingAccumulator()
        base = {"game_id": "g-close", "home_score": 90, "away_score": 88,
                "action_number": 1, "matches_box_score": True}
        accumulator.add({**base, "person_id": None, "period": 4, "time": 2580.0,
                         "action_type": "period", "shot_value": None, "shot_result": None, "pts": 0})
        accumulator.add({**base, "person_id": "p1", "period": 4, "time": 2600.0,
                         "action_number": 2, "home_score": 93, "action_type": "Made Shot",
                         "shot_value": 3, "shot_result": "Made", "pts": 3})
        accumulator.add({**base, "person_id": "p1", "period": 5, "time": 2920.0,
                         "action_number": 3, "home_score": 95, "action_type": "Made Shot",
                         "shot_value": 2, "shot_result": "Made", "pts": 2})
        row = make_row(0, game="g-close", minutes=53, regulation=48, overtime=True)
        row.update(player="p1", game="g-close")
        row["quarter"][3]["attempts"] = [0, 3, 0]
        row["quarter"][3]["makes"] = [0, 1, 0]
        feature = accumulator.feature(row, [(0, 2880, True), (2880, 3180, True)])
        self.assertTrue(feature["close"])
        self.assertTrue(feature["overtime"])
        self.assertAlmostEqual(feature["minutes"], 5.0)
        self.assertEqual((feature["fga"], feature["fg3a"], feature["pts"]), (1, 1, 3))
        # A claimed shot beyond the verified Q4 totals invalidates the feature.
        bad = copy.deepcopy(row)
        bad["quarter"][3]["attempts"] = [0, 0, 0]
        self.assertIsNone(accumulator.feature(bad, [(0, 2880, True)]))
        # Lopsided games remain a usable branch but are not labeled close.
        lopsided = closing.ClosingAccumulator()
        lopsided.add({**base, "game_id": "g-blow", "home_score": 110, "away_score": 80,
                      "person_id": None, "period": 4, "time": 2580.0,
                      "action_type": "period", "shot_value": None, "shot_result": None, "pts": 0})
        info = lopsided.timeline("g-blow")
        self.assertFalse(info["close"])
        self.assertEqual(info["marginAtWindowStart"], 30)
        # Reconciliation requires an explicit true flag, not an absent value.
        unreconciled = closing.ClosingAccumulator()
        unreconciled.add({**base, "game_id": "g-unverified", "person_id": None,
                          "period": 4, "time": 2580.0, "action_type": "period",
                          "shot_value": None, "shot_result": None, "pts": 0,
                          "matches_box_score": None})
        self.assertIsNone(unreconciled.timeline("g-unverified"))

    def test_closing_model_and_cohort_are_strictly_pregame(self):
        histories = defaultdict(list)
        team_rows = []
        for game in range(60):
            day = (date(2026, 1, 1) + timedelta(days=game)).isoformat()
            close = game % 2 == 0
            for pid in ("p1", "p2"):
                row = make_row(game, day=day, game=f"g{game}", player=pid, team="DEN")
                row.update(player=pid, closing={
                    "version": closing.CLOSING_VERSION, "featureVersion": closing.CLOSING_FEATURE_VERSION, "reconciled": True,
                    "close": close, "overtime": game % 9 == 0, "minutes": 4.0 if close else 1.0,
                    "fga": 3 if close and pid == "p1" else 0,
                    "fta": 1 if close and pid == "p1" else 0,
                    "pts": 5 if close and pid == "p1" else 0,
                    "branch": "close" if close else "lopsided"})
                histories[pid].append(row)
            strength = 0.0 if game % 2 == 0 else 8.0
            team_rows.extend([
                {"game": f"g{game}", "date": day, "team": "DEN", "off_rating": 114 + strength,
                 "def_rating": 108 + strength, "pace": 100},
                {"game": f"g{game}", "date": day, "team": "LAL", "off_rating": 114,
                 "def_rating": 108, "pace": 100},
            ])
        cutoff = date(2026, 2, 20)
        team_history = TeamHistory(team_rows)
        model = closing.fit_close_model(histories, team_history, cutoff)
        self.assertIsNotNone(model)
        p_before = closing.pregame_close_probability(model, team_history, "DEN", "LAL", "2026-02-20")
        extra = {"game": "future", "date": "2026-02-19", "team": "DEN", "off_rating": 200,
                 "def_rating": 80, "pace": 130}
        team_history.by_team["DEN"].append(extra)
        team_history.dates["DEN"].append(extra["date"])
        # A row dated on the forecast day is not part of the pregame estimate.
        p_after = closing.pregame_close_probability(model, team_history, "DEN", "LAL", "2026-02-20")
        self.assertEqual(p_before, p_after)
        self.assertTrue(0.03 <= p_before <= 0.97)
        cohort = closing.late_usage_cohort(histories, cutoff)
        self.assertEqual(cohort, ["p1"])
        summary = closing.closing_summary(histories, "p1", cutoff=cutoff)
        self.assertGreater(summary["all"]["close"]["pointsPerGame"],
                           summary["all"]["lopsided"]["pointsPerGame"])
        self.assertEqual(summary["usageEstimate"]["halfLifeDays"],
                         closing.CLOSING_USAGE_HALF_LIFE)

    def test_closing_fit_training_uses_only_strictly_prior_team_rows(self):
        histories = defaultdict(list)
        team_rows = []
        for game in range(70):
            day = (date(2026, 1, 1) + timedelta(days=game)).isoformat()
            close = game % 2 == 0
            row = make_row(game, day=day, game=f"fit-{game}", player="p1", team="DEN")
            row["closing"] = {
                "version": closing.CLOSING_VERSION, "featureVersion": closing.CLOSING_FEATURE_VERSION, "reconciled": True,
                "close": close, "overtime": False, "minutes": 4.0 if close else 1.0,
                "fga": 2 if close else 0, "fta": 1 if close else 0,
                "pts": 4 if close else 0,
                "branch": "close" if close else "lopsided",
            }
            histories["p1"].append(row)
            team_rows.extend([
                {"game": f"fit-{game}", "date": day, "team": "DEN",
                 "off_rating": 116 if game % 3 else 108, "def_rating": 108, "pace": 100},
                {"game": f"fit-{game}", "date": day, "team": "LAL",
                 "off_rating": 112, "def_rating": 112 if game % 3 else 118, "pace": 101},
            ])
        cutoff = date(2026, 3, 15)
        history = TeamHistory(team_rows)
        model = closing.fit_close_model(histories, history, cutoff)
        self.assertIsNotNone(model)
        self.assertGreaterEqual(model["trainingGames"], closing.MIN_CLOSE_FIT_GAMES)
        # Alter only the final game's own rows. No future game can use them,
        # and the final game itself must use strictly earlier rows, so the
        # fitted model must be byte-for-byte identical.
        altered = [dict(row) for row in team_rows]
        for row in altered:
            if row["date"] == team_rows[-1]["date"]:
                row.update(off_rating=160, def_rating=70, pace=140)
        model_after = closing.fit_close_model(
            histories, TeamHistory(altered), cutoff)
        self.assertEqual(model, model_after)

    def test_closing_fit_strength_uses_prior_ratings_not_mirrored_game_rows(self):
        histories = defaultdict(list)
        team_rows = []
        # Games before day 60 have evenly matched pregame ratings and are
        # close; later games have a large prior net-rating edge and are not.
        # Mirrored own-game rows cannot produce that separation by themselves.
        for game in range(120):
            day = (date(2026, 1, 1) + timedelta(days=game)).isoformat()
            close = game < 60
            row = make_row(game, day=day, game=f"edge-{game}", player="p1", team="DEN")
            row["closing"] = {
                "version": closing.CLOSING_VERSION, "featureVersion": closing.CLOSING_FEATURE_VERSION, "reconciled": True,
                "close": close, "overtime": False, "minutes": 4.0,
                "fga": 1, "fta": 0, "pts": 2,
                "branch": "close" if close else "lopsided",
            }
            histories["p1"].append(row)
            edge = game >= 60
            den_off, den_def = (122, 104) if edge else (110, 110)
            lal_off, lal_def = (den_def, den_off) if edge else (110, 110)
            team_rows.extend([
                {"game": f"edge-{game}", "date": day, "team": "DEN",
                 "off_rating": den_off, "def_rating": den_def, "pace": 100},
                {"game": f"edge-{game}", "date": day, "team": "LAL",
                 "off_rating": lal_off, "def_rating": lal_def, "pace": 100},
            ])
        model = closing.fit_close_model(
            histories, TeamHistory(team_rows), date(2026, 5, 15))
        self.assertIsNotNone(model)
        self.assertNotEqual(model["coefficients"][1], 0.0)
        self.assertGreater(model["trainingGames"], closing.MIN_CLOSE_FIT_GAMES)

    def test_closing_usage_estimate_has_separate_decay_and_reconciliation(self):
        def row(day, game, close=True, minutes=4.0, fga=2, fta=1, reconciled=True, og_min=30):
            value = make_row(0, day=day, game=game, minutes=og_min)
            value["closing"] = {
                "version": closing.CLOSING_VERSION, "featureVersion": closing.CLOSING_FEATURE_VERSION, "reconciled": reconciled,
                "close": close, "overtime": False, "minutes": minutes,
                "fga": fga, "fta": fta, "pts": 2 * fga + fta,
                "branch": "close" if close else "lopsided",
            }
            return value

        rows = [
            row("2026-01-01", "old", fga=4, fta=2, minutes=4.0),
            row("2026-01-25", "recent", fga=1, fta=0, minutes=5.0),
            row("2026-01-26", "lop", close=False, fga=0, fta=0, minutes=2.0),
            row("2026-02-01", "unreconciled", fga=9, fta=9, reconciled=False),
            row("2026-02-10", "cutoff-day", fga=9, fta=9),
        ]
        day = date(2026, 2, 10)
        estimate = closing.closing_usage_estimate(rows, day)
        self.assertEqual(estimate["halfLifeDays"], closing.CLOSING_USAGE_HALF_LIFE)
        self.assertEqual(estimate["close"]["games"], 2)
        self.assertEqual(estimate["lopsided"]["games"], 1)
        self.assertEqual(estimate["all"]["games"], 3)
        # Old evidence is decayed but retained; the cutoff day and unreconciled
        # rows are excluded. Shorter half-life moves weight toward the recent row.
        old_weight = 2 ** (-40 / closing.CLOSING_USAGE_HALF_LIFE)
        recent_weight = 2 ** (-16 / closing.CLOSING_USAGE_HALF_LIFE)
        self.assertAlmostEqual(
            estimate["all"]["weightedAttempts"],
            round(old_weight * (4 + .44 * 2) + recent_weight * 1.0, 3))
        short = closing.closing_usage_estimate(rows, day, half_life=5.0)
        self.assertNotAlmostEqual(short["close"]["ratePerMinute"],
                                  estimate["close"]["ratePerMinute"])
        self.assertGreater(estimate["close"]["ratePerMinute"],
                           estimate["lopsided"]["ratePerMinute"])
        self.assertEqual(
            closing.closing_usage_similarity(rows[0]["closing"], 1.0),
            closing.closing_usage_similarity(rows[0]["closing"], 1.0))
        self.assertGreater(
            closing.closing_usage_similarity(rows[0]["closing"], 1.1),
            closing.closing_usage_similarity(rows[0]["closing"], 2.0))
        self.assertEqual(closing.closing_usage_similarity(
            {"reconciled": True, "minutes": 0, "fga": 3, "fta": 0}, 1.0), 1.0)

    def test_closing_branch_weights_use_closing_usage_decay(self):
        rows = []
        # Four old low-usage close games and four recent high-usage close games.
        old_days = ("2026-01-01", "2026-01-03", "2026-01-05", "2026-01-07")
        new_days = ("2026-03-01", "2026-03-02", "2026-03-03", "2026-03-04")
        for i, day in enumerate(old_days):
            value = make_row(0, day=day, game=f"old-close-{i}", player="p1", minutes=30)
            value["closing"] = {
                "version": closing.CLOSING_VERSION, "featureVersion": closing.CLOSING_FEATURE_VERSION, "reconciled": True,
                "close": True, "overtime": False, "minutes": 4.0,
                "fga": 0, "fta": 0, "pts": 0, "branch": "close",
            }
            rows.append(value)
        for i, day in enumerate(new_days):
            value = make_row(0, day=day, game=f"new-close-{i}", player="p1", minutes=30)
            value["closing"] = {
                "version": closing.CLOSING_VERSION, "featureVersion": closing.CLOSING_FEATURE_VERSION, "reconciled": True,
                "close": True, "overtime": False, "minutes": 4.0,
                "fga": 4, "fta": 2, "pts": 10, "branch": "close",
            }
            rows.append(value)
        for i, day in enumerate(("2026-03-01", "2026-03-02", "2026-03-03")):
            value = make_row(0, day=day, game=f"new-lop-{i}", player="p1", minutes=30)
            value["closing"] = {
                "version": closing.CLOSING_VERSION, "featureVersion": closing.CLOSING_FEATURE_VERSION, "reconciled": True,
                "close": False, "overtime": False, "minutes": 1.0,
                "fga": 0, "fta": 0, "pts": 0, "branch": "lopsided",
            }
            rows.append(value)
        # A complete quarter row without reconciled closing evidence must not
        # break the closing donor weights; it simply cannot be a branch donor.
        rows.append(make_row(0, day="2026-03-01", game="no-closing", player="p1", minutes=25))
        profile = make_profile(rows, "DEN", date(2026, 3, 10))
        model = profile["closingModel"]
        self.assertEqual(model["version"], closing.CLOSING_VERSION)
        self.assertEqual(model["usageHalfLifeDays"], closing.CLOSING_USAGE_HALF_LIFE)
        self.assertEqual(model["branchRecencyHalfLifeDays"], closing.CLOSING_USAGE_HALF_LIFE)
        self.assertGreater(model["usageEstimate"]["close"]["ratePerMinute"], .8)
        # Old low-usage close rows lose share relative to the generic recency weights.
        quarter = profile["quarterRows"]
        old_indices = [i for i, r in enumerate(quarter) if r["game"].startswith("old-close")]
        close_indices = [i for i, r in enumerate(quarter)
                         if (r.get("closing") or {}).get("close")]
        base_share = sum(profile["quarterWeights"][i] for i in old_indices) / sum(
            profile["quarterWeights"][i] for i in close_indices)
        branch_share = sum(model["closeWeights"][i] for i in old_indices) / sum(
            model["closeWeights"][i] for i in close_indices)
        self.assertLess(branch_share, base_share)

    def test_replay_case_selection_reserves_focus_player_and_dates(self):
        candidates = []
        for day_index in range(5):
            day = f"2026-01-0{day_index + 1}"
            for player in ("p0", "p1", "p2", "p3", "p4"):
                candidates.append((player, {"date": day, "game": f"g{day_index}-{player}"}, 10))
        selected = role_validation._select_cases(candidates, 7, focus="p4")
        self.assertEqual(len(selected), 7)
        self.assertTrue(any(item[0] == "p4" for item in selected))
        self.assertEqual(sum(item[0] == "p4" for item in selected), 5)
        # A cap smaller than the focus sample still stays bounded and sorted.
        capped = role_validation._select_cases(candidates, 3, focus="p4")
        self.assertEqual(len(capped), 3)
        self.assertTrue(all(item[0] == "p4" for item in capped))
        self.assertEqual(capped, sorted(capped, key=lambda item: (
            item[1]["date"], item[1]["game"], item[0])))

    def test_forecast_accepts_role_state_and_closing_probability(self):
        histories = synthetic_histories()
        rows = histories["p0"]
        for i, row in enumerate(rows):
            row["closing"] = {
                "version": closing.CLOSING_VERSION, "featureVersion": closing.CLOSING_FEATURE_VERSION, "reconciled": True,
                "close": i % 2 == 0, "overtime": i % 6 == 0,
                "minutes": 4.0 if i % 2 == 0 else 1.0,
                "fga": 3 if i % 2 == 0 else 0, "fta": 1, "pts": 4 if i % 2 == 0 else 0,
                "branch": "close" if i % 2 == 0 else "lopsided"}
        hmm = form.fit_hmm(histories, date(2026, 3, 1))
        context = form.role_forecast_context(
            rows, {"id": "p0", "team": "DEN"}, as_of="2026-03-01T00:00:00+00:00",
            hmm_params=hmm, cutoff_date=date(2026, 3, 1), target_date=date(2026, 3, 2))
        plain = make_profile(rows, "DEN", date(2026, 3, 2))
        role = make_profile(rows, "DEN", date(2026, 3, 2), role_context=context)
        self.assertIn("roleContext", role)
        self.assertFalse(np.allclose(plain["weights"], role["weights"]))
        game = {"id": "u1", "week": 1, "date": "2026-03-02", "home": "DEN", "away": "LAL",
                "tipoff": "2026-03-02T00:00:00Z"}
        player = {"id": "p0", "team": "DEN", "nbaTeamId": "DEN"}
        result = forecast(player, game, rows, {"pts": 1}, None, n=120, profile=role,
                          closing_probability=.65)
        again = forecast(player, game, rows, {"pts": 1}, None, n=120, profile=role,
                         closing_probability=.65)
        self.assertEqual(result, again)
        self.assertTrue(result["roleModel"]["appliedToProjection"])
        self.assertTrue(result["closingScenarios"]["appliedToProjection"])
        self.assertEqual(result["closingScenarios"]["probabilityClose"], .65)
        self.assertIn("CLOSING_SCENARIOS_APPLIED", result["reasonCodes"])
        self.assertIn("FAST_ROLE_STATE_APPLIED", result["reasonCodes"])
        self.assertEqual(len(role["closingModel"]["closeWeights"]), len(role["quarterRows"]))
        self.assertEqual(len(role["closingModel"]["lopsidedWeights"]), len(role["quarterRows"]))
        self.assertEqual(role["closingModel"]["usageHalfLifeDays"],
                         closing.CLOSING_USAGE_HALF_LIFE)
        self.assertEqual(result["closingScenarios"]["closingUsage"]["halfLifeDays"],
                         closing.CLOSING_USAGE_HALF_LIFE)
        self.assertLessEqual(role["closingModel"]["overtimeProbabilityIfClose"], 1.0)
        self.assertLessEqual(role["closingModel"]["overtimeProbabilityIfLopsided"], 1.0)
        with_extra = rows + [dict(rows[-1], game="no-quarter", quarter=None, closing={
            "version": closing.CLOSING_VERSION, "featureVersion": closing.CLOSING_FEATURE_VERSION, "reconciled": True, "close": True,
            "overtime": True, "minutes": 5.0, "fga": 0, "fta": 0, "pts": 0, "branch": "close"})]
        aligned = make_profile(with_extra, "DEN", date(2026, 3, 2))
        self.assertEqual(len(aligned["closingModel"]["closeWeights"]), len(aligned["quarterRows"]))
        fallback = forecast(player, game, rows, {"pts": 1}, None, n=80, profile=plain,
                            closing_probability=None)
        self.assertIsNotNone(fallback["closingScenarios"])
        self.assertTrue(fallback["closingScenarios"]["available"])
        self.assertFalse(fallback["closingScenarios"]["appliedToProjection"])
        self.assertIsNone(fallback["closingScenarios"]["probabilityClose"])
        self.assertIn("CLOSING_PROBABILITY_UNAVAILABLE", fallback["reasonCodes"])
        bare = make_profile([dict(row, closing=None) for row in rows], "DEN", date(2026, 3, 2))
        no_history = forecast(player, game, rows, {"pts": 1}, None, n=80, profile=bare,
                              closing_probability=None)
        self.assertIsNone(no_history["closingScenarios"])
        self.assertIn("CLOSING_HISTORY_UNAVAILABLE", no_history["reasonCodes"])
        self.assertIn("FAST_ROLE_STATE_NOT_SUPPLIED", no_history["reasonCodes"])

    def test_vectorized_scoring_matches_canonical_score(self):
        rng = np.random.default_rng(7)
        n = 250
        minutes = rng.uniform(0, 48, n)
        arrays = {key: rng.integers(0, 16, n) for key in (
            "fgm", "fga", "fg3a", "fg3m", "fta", "ftm", "oreb", "dreb",
            "ast", "stl", "blk", "tov", "pf", "tf", "ff")}
        arrays["fgm"] = np.minimum(arrays["fgm"], arrays["fga"])
        arrays["fg3m"] = np.minimum(arrays["fg3m"], arrays["fg3a"])
        arrays["ftm"] = np.minimum(arrays["ftm"], arrays["fta"])
        arrays["pts"] = np.maximum(0, 2 * arrays["fgm"] + arrays["fg3m"] + arrays["ftm"])
        arrays["reb"] = arrays["oreb"] + arrays["dreb"]
        arrays["fgmi"] = arrays["fga"] - arrays["fgm"]
        arrays["ftmi"] = arrays["fta"] - arrays["ftm"]
        arrays["tpm"] = arrays["fg3m"]
        arrays["tpa"] = arrays["fg3a"]
        arrays["to"] = arrays["tov"]
        arrays["trb"] = arrays["reb"]
        doubles = sum((arrays[key] >= 10).astype(int) for key in ("pts", "reb", "ast", "stl", "blk"))
        arrays["dd"] = (doubles >= 2).astype(int)
        arrays["td"] = (doubles >= 3).astype(int)
        for key, (stat, threshold) in {"bonus_pt_40p": ("pts", 40), "bonus_pt_50p": ("pts", 50),
                                       "bonus_ast_15p": ("ast", 15), "bonus_reb_20p": ("reb", 20)}.items():
            arrays[key] = (arrays[stat] >= threshold).astype(int)
        for weights in (
            {"pts": 1.0, "reb": 1.2, "ast": 1.5, "stl": 2.0, "blk": 2.0, "to": -1.0,
             "tpm": 0.5, "fga": -0.5, "fgmi": -0.5, "ftmi": -0.5, "dd": 2.0, "td": 5.0,
             "bonus_pt_40p": 3.0, "bonus_pt_50p": 5.0, "bonus_ast_15p": 2.0,
             "bonus_reb_20p": 2.0},
            {"pts": 1.005, "ast": 0.333, "min": 0.01},
        ):
            expected = np.asarray([
                score({"min": round(float(minutes[i]), 2),
                       **{key: int(arrays[key][i]) for key in (
                           "pts", "fgm", "fga", "fg3a", "fg3m", "fta", "ftm", "oreb", "dreb",
                           "ast", "stl", "blk", "tov", "pf", "tf", "ff")}}, weights)
                for i in range(n)])
            actual = form._score_box_arrays(arrays, minutes, weights)
            self.assertTrue(np.allclose(actual, expected, atol=1e-9))

    def test_closing_scenarios_update_sampled_minutes_and_respect_blend_scope(self):
        rows = []
        for i in range(16):
            close = i % 2 == 0
            row = make_row(
                i, day=(date(2026, 1, 1) + timedelta(days=i * 2)).isoformat(),
                game=f"c{i}", player="p1", minutes=35 if close else 30,
                regulation=30, overtime=close)
            fill_quarter_counts(row)
            row["closing"] = {
                "version": closing.CLOSING_VERSION, "featureVersion": closing.CLOSING_FEATURE_VERSION, "reconciled": True,
                "close": close, "overtime": close,
                "minutes": 4.0 if close else 1.0,
                "fga": 2 if close else 0, "fta": 1 if close else 0,
                "pts": 4 if close else 0, "branch": "close" if close else "lopsided",
            }
            rows.append(row)
        profile = make_profile(rows, "DEN", date(2026, 3, 2))
        self.assertTrue(profile["closingModel"]["available"])
        self.assertAlmostEqual(profile["closingModel"]["overtimeProbabilityIfClose"], 1.0)
        self.assertAlmostEqual(profile["closingModel"]["overtimeProbabilityIfLopsided"], 0.0)
        game = {"id": "u-close", "week": 1, "date": "2026-03-02", "home": "DEN",
                "away": "LAL", "tipoff": "2026-03-02T00:00:00Z"}
        player = {"id": "p1", "team": "DEN", "nbaTeamId": "DEN"}
        no_overtime = copy.deepcopy(profile)
        no_overtime["closingModel"]["overtimeProbabilityIfClose"] = 0.0
        regulation_only = forecast(player, game, rows, {"pts": 1}, None, n=200,
                                   profile=no_overtime, closing_probability=1.0)
        self.assertEqual(regulation_only["minutesIfPlays"]["p50"], 30.0)
        self.assertEqual(regulation_only["closingScenarios"]["structuredDrawShare"], 1.0)
        self.assertIn("CLOSING_SCENARIOS_APPLIED", regulation_only["reasonCodes"])
        with_overtime = forecast(player, game, rows, {"pts": 1}, None, n=200,
                                 profile=profile, closing_probability=1.0)
        # The donor rows include 5:00 of overtime, but only the independently
        # drawn overtime exposure enters the simulated minutes.
        self.assertEqual(with_overtime["minutesIfPlays"]["p50"], 35.0)
        self.assertNotEqual(regulation_only["minutesIfPlays"], with_overtime["minutesIfPlays"])
        # An all-empirical calibrated blend is not changed by closing scenarios.
        calibration = {"historicalWeight": 1.0}
        empirical = forecast(player, game, rows, {"pts": 1}, None, n=120, profile=profile,
                             calibration=calibration, closing_probability=1.0)
        empirical_plain = forecast(player, game, rows, {"pts": 1}, None, n=120, profile=profile,
                                   calibration=calibration, closing_probability=None)
        self.assertFalse(empirical["closingScenarios"]["appliedToProjection"])
        self.assertEqual(empirical["closingScenarios"]["structuredDrawShare"], 0.0)
        self.assertIn("CLOSING_EMPIRICAL_BLEND_ONLY", empirical["reasonCodes"])
        self.assertEqual(empirical["projectedFpts"], empirical_plain["projectedFpts"])
        self.assertEqual(empirical["minutesIfPlays"], empirical_plain["minutesIfPlays"])
        ensemble = forecast(player, game, rows, {"pts": 1}, None, n=160, profile=profile,
                            calibration={"historicalWeight": .5}, closing_probability=1.0)
        self.assertTrue(ensemble["closingScenarios"]["appliedToProjection"])
        self.assertEqual(ensemble["closingScenarios"]["structuredDrawShare"], .5)
        self.assertIn("structured quarter simulator", ensemble["closingScenarios"]["applicationScope"])

    def test_role_validation_replay_exercises_fast_role_and_closing(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "replay.db")
            try:
                for gi in range(70):
                    day = (date(2026, 1, 1) + timedelta(days=gi * 2)).isoformat()
                    game = f"g{gi}"
                    close = gi % 2 == 0
                    edge = 0.0 if close else 25.0
                    for team, opp, off in (("DEN", "LAL", 114 + edge), ("LAL", "DEN", 114)):
                        tr = {"game": game, "date": day, "team": team, "pace": 100,
                              "off_rating": off, "def_rating": 108, "opp_tov_per100": 14,
                              "opp_misses_per100": 45, "opp_fta_per100": 20}
                        db.execute("INSERT OR REPLACE INTO team_games VALUES (?,?,?)",
                                   (game, team, pack(tr)))
                    for team, base in (("DEN", 0), ("LAL", 2)):
                        for pi in range(2):
                            pid = f"p{base + pi}"
                            if pid == "p0":
                                minutes = 32 if gi < 50 else 20
                                starter = gi < 50
                            else:
                                minutes = 28 + (2 if close else 0)
                                starter = True
                            row = make_row(0, day=day, game=game, minutes=minutes,
                                           starter=starter, team=team,
                                           opponent="LAL" if team == "DEN" else "DEN",
                                           fga=15, fgm=6, fg3a=5, fg3m=2, fta=4, ftm=3)
                            fill_quarter_counts(row, period=3)
                            row["player"] = pid
                            row["closing"] = {
                                "version": closing.CLOSING_VERSION, "featureVersion": closing.CLOSING_FEATURE_VERSION, "reconciled": True,
                                "close": close, "overtime": False,
                                "minutes": 4.0 if close else 1.0,
                                "fga": 2 if close else 0, "fta": 1 if close else 0,
                                "pts": 4 if close else 0,
                                "branch": "close" if close else "lopsided",
                            }
                            db.execute("INSERT OR REPLACE INTO appearances VALUES (?,?,?,?,?)",
                                       (game, pid, day, pack(row), "2026-01-01T00:00:00+00:00"))
                # Origin-known schedule revision so the replay can resolve the
                # target matchup without reading target outcome rows.
                schedule.store_schedule_revision(
                    db,
                    {"season": "2026", "source": "synthetic_role_replay_schedule",
                     "teams": {"DEN": "DEN", "LAL": "LAL"},
                     "games": [
                         {"gameId": f"g{gi}", "week": 1,
                          "date": (date(2026, 1, 1) + timedelta(days=gi * 2)).isoformat(),
                          "tipoff": (date(2026, 1, 1) + timedelta(days=gi * 2)).isoformat()
                          + "T19:00:00+00:00",
                          "home": "DEN", "away": "LAL"}
                         for gi in range(70)]},
                    source="synthetic_role_replay_schedule",
                    known_from="2026-01-01T00:00:00+00:00",
                    season="2026", recorded_at="2026-01-01T00:00:00+00:00")
                db.commit()
                start = date(2026, 1, 1) + timedelta(days=54 * 2)
                end = start + timedelta(days=10)
                report = role_validation.replay(
                    db, start=start.isoformat(), end=end.isoformat(),
                    max_cases=24, draws=40, focus="p0")
                self.assertGreater(report["sample"]["closingFeatureAppearancesInHistory"], 0)
                self.assertTrue(report["sample"]["closingFitAvailable"])
                self.assertGreaterEqual(report["sample"]["closingFitGames"], closing.MIN_CLOSE_FIT_GAMES)
                self.assertEqual(report["all"]["models"]["currentModel"]["n"], 24)
                self.assertIn("p0", report["cohortPlayers"])
                self.assertNotEqual(
                    report["all"]["pairedChangeVsCurrent"]["closingScenarios"]["crps"], 0.0)
                self.assertNotEqual(
                    report["all"]["pairedChangeVsCurrent"]["fastRole"]["crps"], 0.0)
                self.assertGreater(
                    report["focusPlayer"]["summary"]["models"]["currentModel"]["n"], 0)
                self.assertEqual(report["closingDecomposition"]["focus"]["availableGames"], 60)
                gate = report["releaseGate"]
                self.assertEqual(gate["candidate"], "closingScenarios")
                self.assertEqual(gate["baseline"], "currentModel")
                self.assertFalse(gate["defaultModelChangedByReplay"])
                self.assertEqual(set(gate["checks"]), {"all", "cohort"})
                self.assertIn("crpsDeltaVsCurrent", gate["checks"]["all"])
                self.assertIn("beatBrierDeltaVsCurrent", gate["checks"]["all"])
            finally:
                db.close()

    def test_closing_release_gate_requires_strict_all_and_cohort_improvement(self):
        def report(crps_all, brier_all, crps_cohort, brier_cohort):
            return {
                "all": {"pairedChangeVsCurrent": {"closingScenarios": {
                    "n": 100, "crps": crps_all, "beatBrier": brier_all}}},
                "cohort": {"pairedChangeVsCurrent": {"closingScenarios": {
                    "n": 30, "crps": crps_cohort, "beatBrier": brier_cohort}}},
            }

        passed = role_validation.release_gate(report(-.01, -.0001, -.02, -.0002))
        self.assertTrue(passed["passed"])
        self.assertEqual(passed["promotedCandidate"], "closingScenarios")
        self.assertEqual(passed["decision"], "PROMOTE_CANDIDATE")
        tied = role_validation.release_gate(report(0.0, -.0001, -.02, -.0002))
        self.assertFalse(tied["passed"])
        self.assertEqual(tied["reason"], "CANDIDATE_DOES_NOT_IMPROVE_CURRENT_RELEASE_GATE")
        mixed = role_validation.release_gate(report(-.01, .0, -.02, -.0002))
        self.assertFalse(mixed["passed"])
        self.assertEqual(mixed["decision"], "KEEP_DEFAULT_MODEL")
        empty = role_validation.release_gate(report(-.01, -.0001, None, -.0002))
        self.assertFalse(empty["passed"])

    def test_strict_known_from_timestamp_filtering(self):
        known = "2026-03-01T12:00:00+00:00"
        # The boundary is inclusive, but one second later is hidden.
        self.assertTrue(form._known_by(known, "2026-03-01T12:00:00+00:00"))
        self.assertFalse(form._known_by(known, "2026-03-01T11:59:59+00:00"))
        # Offset-aware timestamps are compared in UTC, and a date-only cutoff
        # covers the whole calendar day for backward compatibility.
        self.assertTrue(form._known_by("2026-03-01T07:00:00-05:00",
                                       "2026-03-01T12:00:00Z"))
        self.assertFalse(form._known_by("2026-03-01T07:00:01-05:00",
                                        "2026-03-01T12:00:00Z"))
        self.assertTrue(form._known_by("2026-03-01T23:30:00+00:00", "2026-03-01"))
        self.assertFalse(form._known_by("2026-03-02T00:00:00+00:00", "2026-03-01"))
        # Both effectiveDate and knownFrom are required to apply an event.
        self.assertFalse(form._known_by(None, "2026-03-01"))
        missing_known = [{"type": "bench", "effectiveDate": "2026-03-01"}]
        self.assertEqual(form._active_events(missing_known, "2026-03-02", date(2026, 3, 2)), [])
        missing_effective = [{"type": "bench", "knownFrom": "2026-02-28T12:00:00+00:00"}]
        self.assertEqual(form._active_events(missing_effective, "2026-03-02", date(2026, 3, 2)), [])

    def test_derived_trade_events_require_date_before_cutoff(self):
        histories = {"p1": [
            make_row(0, day="2026-01-01", game="t1", team="DEN"),
            make_row(1, day="2026-01-03", game="t2", team="DEN"),
            make_row(2, day="2026-01-05", game="t3", team="LAL"),
        ]}
        events = service._derived_trade_events(histories, date(2026, 1, 6))["p1"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["effectiveDate"], "2026-01-05")
        # Conservative post-game timestamp: hidden through late West Coast
        # finishes and date-level origins the next day, visible at noon UTC.
        self.assertEqual(events[0]["knownFrom"], "2026-01-06T12:00:00+00:00")
        self.assertFalse(form._known_by(events[0]["knownFrom"], "2026-01-06T06:30:00+00:00"))
        self.assertFalse(form._known_by(events[0]["knownFrom"], "2026-01-06T00:00:00+00:00"))
        self.assertTrue(form._known_by(events[0]["knownFrom"], "2026-01-06T12:00:00+00:00"))
        replay_trade = role_validation._trade_events("p1", histories["p1"])
        self.assertEqual(replay_trade[0]["knownFrom"], events[0]["knownFrom"])
        self.assertEqual(service._derived_trade_known_from(date(2026, 1, 5)),
                         "2026-01-06T12:00:00+00:00")
        self.assertNotIn("p1", service._derived_trade_events(histories, date(2026, 1, 5)))

    def test_role_event_storage_validates_dates_and_times(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "roles.db")
            try:
                saved = add_role_event(
                    db, player="1627750", event_type="minutes_cap",
                    effective_date="2026-12-18", known_from="2026-12-17T12:00:00Z",
                    end_date="2026-12-20", note="documented cap")
                body, = db.execute("SELECT body FROM role_events").fetchone()
                self.assertEqual(unpack(body)["type"], "minutes_cap")
                self.assertEqual(saved["endDate"], "2026-12-20")
                with self.assertRaises(ValueError):
                    add_role_event(db, player="1627750", event_type="unknown",
                                   effective_date="2026-12-18", known_from="2026-12-17T12:00:00Z")
                with self.assertRaises(ValueError):
                    add_role_event(db, player="1627750", event_type="starter",
                                   effective_date="2026-12-18", known_from="2026-12-19T12:00:00Z")
                with self.assertRaises(ValueError):
                    add_role_event(db, player="1627750", event_type="starter",
                                   effective_date="2026-12-18", known_from="2026-12-17T12:00:00")
            finally:
                db.close()


def _filled_row(*args, **kwargs):
    row = make_row(*args, **kwargs)
    fill_quarter_counts(row, period=3)
    return row


def _filled_synthetic_histories():
    histories = synthetic_histories()
    for rows in histories.values():
        for row in rows:
            fill_quarter_counts(row, period=3)
    return histories


class Task8ThinHistoryExperimentTest(unittest.TestCase):
    def test_thin_history_cohorts_and_chronological_leakage(self):
        rows = [make_row(i, day=f"2026-10-{i + 1:02d}", team="AAA", game=f"a{i}")
                for i in range(14)]
        target = make_row(20, day="2026-12-02", team="BBB", game="target")
        cohorts, transition = thin_history._cohorts_for(rows, target, rows)
        self.assertEqual(cohorts, ["newTeam"])
        self.assertTrue(transition)
        cohorts, transition = thin_history._cohorts_for(rows[:3], rows[3], rows)
        self.assertEqual(cohorts, ["oneToSeven"])
        self.assertFalse(transition)
        cohorts, _ = thin_history._cohorts_for([], target, [target])
        self.assertEqual(cohorts, ["zeroHistory"])
        # Eight prior appearances with the target team excludes newTeam even
        # after a long career elsewhere.
        mixed = [make_row(i, day=f"2026-09-{i + 1:02d}", team="OLD", game=f"old{i}")
                 for i in range(10)]
        mixed += [make_row(i, day=f"2026-10-{i + 1:02d}", team="BBB", game=f"new{i}")
                  for i in range(8)]
        cohorts, transition = thin_history._cohorts_for(mixed, target, mixed)
        self.assertNotIn("newTeam", cohorts)
        self.assertFalse(transition)

        # Selection hides the target and every later row from its own forecast.
        history = {
            "p1": rows[:3] + [
                make_row(30, day="2026-12-02", team="BBB", game="target"),
                make_row(31, day="2026-12-20", team="BBB", game="future"),
            ],
        }
        cases = thin_history._select_cases(history, "2026-12-01", "2026-12-15")
        self.assertEqual(len(cases), 1)
        case = cases[0]
        self.assertEqual(case["target"]["game"], "target")
        self.assertEqual(len(case["priorPlayed"]), 3)
        self.assertTrue(all(str(r["date"]) < "2026-12-02" for r in case["rowsBefore"]))
        self.assertFalse(any(r["game"] in {"target", "future"} for r in case["rowsBefore"]))

        # Role priors and donor pools ignore rows on/after cutoff, and frozen
        # thresholds ignore future scores.
        histories = _filled_synthetic_histories()
        baseline_histories = copy.deepcopy(histories)
        histories["future"] = [_filled_row(0, day="2026-12-02", game="future-game",
                                           minutes=40, fga=40, fgm=30, fg3a=10,
                                           fg3m=8, fta=20, ftm=18)]
        pool = thin_history.fit_prior_pool(histories, "2026-12-01", {})
        self.assertEqual(pool["through"], "2026-12-01")
        for info in pool["pools"].values():
            self.assertTrue(all(str(r["date"]) < "2026-12-01" for r in info["rows"]))
        base_thresholds, meta = thin_history.frozen_thresholds(
            histories, thin_history.DEFAULT_WEIGHTS, "2026-12-01")
        clean_thresholds, clean_meta = thin_history.frozen_thresholds(
            baseline_histories, thin_history.DEFAULT_WEIGHTS, "2026-12-01")
        self.assertEqual(meta["trainingGames"], 8 * 16)
        self.assertEqual(clean_meta["trainingGames"], meta["trainingGames"])
        self.assertEqual(base_thresholds, clean_thresholds)
        self.assertGreater(len(base_thresholds), 0)

    def test_thin_history_shrinkage_and_trade_conversion_retention(self):
        histories = _filled_synthetic_histories()
        # A 2-game same-team player: usage shrinks 20% toward the role prior.
        thin_rows = [_filled_row(i, day=f"2026-11-0{i + 1}", game=f"thin{i}",
                                 player="thin", team="DEN", minutes=30,
                                 fga=20, fgm=8, fg3a=6, fg3m=2, fta=8, ftm=6)
                     for i in range(2)]
        histories["thin"] = thin_rows
        pool = thin_history.fit_prior_pool(histories, "2026-12-01", {})
        target = {"date": "2026-12-02", "game": "target", "team": "DEN"}
        profile = thin_history.build_candidate_profile(thin_rows, target, pool, {})
        self.assertIsNotNone(profile)
        meta = profile["rolePriorMetadata"]
        self.assertAlmostEqual(meta["personalExposureWeight"], 2 / 10, places=5)
        self.assertFalse(meta["relearnedAfterTeamChange"])
        prior = form._prior_for(pool["priors"], meta["cohort"] if isinstance(meta["cohort"], int) else None,
                                "rates")
        # Expected Gamma-Poisson posterior for two 30-minute games.
        expected_rates = [
            (2 * (20 - 6) + 120 * prior["fga2"]) / (60 + 120),
            (2 * 6 + 120 * prior["fga3"]) / (60 + 120),
            (2 * 8 + 120 * prior["fta"]) / (60 + 120),
        ]
        np.testing.assert_allclose(profile["rates"][0], expected_rates, atol=1e-9)

        # Trade: no target-team rows means usage is pure role/league prior,
        # while prior-team shooting attempts still inform conversion.
        old_rows = [_filled_row(i, day=f"2026-11-0{i + 1}", game=f"old{i}",
                                player="traded", team="AAA", minutes=30,
                                fga=20, fgm=3, fg3a=8, fg3m=0, fta=6, ftm=1)
                    for i in range(4)]
        # Opponent team rows keep the target team change explicit.
        histories["traded"] = old_rows
        pool = thin_history.fit_prior_pool(histories, "2026-12-01", {})
        traded_target = {"date": "2026-12-02", "game": "trade-target", "team": "BBB"}
        traded = thin_history.build_candidate_profile(old_rows, traded_target, pool, {})
        meta = traded["rolePriorMetadata"]
        self.assertTrue(meta["relearnedAfterTeamChange"])
        self.assertEqual(meta["personalUsageGames"], 0)
        self.assertEqual(meta["personalExposureWeight"], 0.0)
        self.assertEqual(meta["priorTeamConversionAttempts"], 4 * (20 + 6))
        prior_rates = form._prior_for(
            pool["priors"], meta["cohort"] if isinstance(meta["cohort"], int) else None, "rates")
        expected_prior = [prior_rates["fga2"], prior_rates["fga3"], prior_rates["fta"]]
        np.testing.assert_allclose(traded["rates"][0], expected_prior, atol=1e-9)
        prior_conv = form._prior_for(
            pool["priors"], meta["cohort"] if isinstance(meta["cohort"], int) else None,
            "conversion")
        self.assertNotAlmostEqual(traded["conversion"][0][0], prior_conv["fg2"], places=4)
        self.assertNotAlmostEqual(traded["conversion"][0][1], prior_conv["fg3"], places=4)

    def test_thin_history_replay_block_smoke(self):
        histories = _filled_synthetic_histories()
        histories["thin"] = [
            _filled_row(i, day=f"2026-11-2{i}", game=f"thin{i}", player="thin",
                        team="DEN", minutes=30, fga=12, fgm=5, fg3a=4, fg3m=1,
                        fta=4, ftm=3)
            for i in range(3)
        ]
        histories["thin"].append(_filled_row(10, day="2026-12-02", game="thin-target",
                                             player="thin", team="DEN", minutes=28,
                                             fga=11, fgm=5, fg3a=4, fg3m=1,
                                             fta=4, ftm=3))
        scoring = dict(thin_history.DEFAULT_WEIGHTS)
        report = thin_history.replay_block(
            (histories, {}, scoring, []), "2026-12-02", "2026-12-02",
            draws=12, max_cases=6)
        self.assertGreaterEqual(report["sample"]["cases"], 1)
        self.assertEqual(report["sample"]["drawsPerForecast"], 12)
        self.assertGreaterEqual(report["overall"]["models"]["roleAverageBaseline"]["n"], 1)
        self.assertGreaterEqual(report["overall"]["models"]["rolePriorCandidate"]["n"], 1)
        repeated = thin_history.replay_block(
            (histories, {}, scoring, []), "2026-12-02", "2026-12-02",
            draws=12, max_cases=6)
        self.assertEqual(report["overall"]["models"]["rolePriorCandidate"]["fptsCrps"],
                         repeated["overall"]["models"]["rolePriorCandidate"]["fptsCrps"])


class Task8AbsencePilotExperimentTest(unittest.TestCase):
    WEIGHTS = {
        "pts": 0.5, "reb": 0.0, "ast": 0.75, "blk": 1.5, "stl": 1.5,
        "to": -0.5, "fg3m": 0.4, "fga": 0.15, "fgmi": -0.2, "oreb": 0.7,
        "dreb": 0.5, "pf": -0.5, "tf": -0.5, "ff": -1.0, "dd": 1.25,
        "td": 2.5, "bonus_pt_40p": 2.5, "bonus_pt_50p": 5.0,
        "bonus_ast_15p": 3.0, "bonus_reb_20p": 3.0,
    }

    def _rows(self, player, *, team="T1", n=5, minutes=28, fga=14, fgm=6,
              fg3a=4, fg3m=2, fta=5, ftm=4, ast=5, starter=True):
        rows = []
        for i in range(n):
            day = f"2026-11-{i + 1:02d}"
            row = _filled_row(
                i, day=day, game=f"{player}-p{i}",
                player=player, team=team, opponent="T2", minutes=minutes,
                fga=fga, fgm=fgm, fg3a=fg3a, fg3m=fg3m, fta=fta, ftm=ftm,
                ast=ast, oreb=1, dreb=4, stl=1, blk=1, tov=2, pf=2,
                starter=starter)
            row["disciplineVerified"] = True
            row["known_from"] = (
                date.fromisoformat(day) + timedelta(days=1)).isoformat() + \
                "T12:00:00+00:00"
            rows.append(row)
        return rows

    def _game(self, gid="g1", day="2026-12-10", tipoff=None):
        return {"id": gid, "date": day,
                "tipoff": tipoff or f"{day}T03:00:00+00:00",
                "home": "T1", "away": "T2"}

    def _store(self, games, histories, appearance_index=None, versions=None):
        team_rows = []
        for game in games:
            for team in (game.get("home"), game.get("away")):
                if team:
                    team_rows.append({"game": game["id"], "team": team})
        return {
            "histories": {k: list(v) for k, v in histories.items()},
            "appearanceIndex": dict(appearance_index or {}),
            "appearanceVersions": versions or {},
            "games": list(games), "teamRows": team_rows, "pace": {},
            "scoring": dict(self.WEIGHTS), "snapshotIssued": None,
        }

    def _report(self, game, player, team, status, report_time,
                reason="Injury/Illness", detail="Ankle"):
        return {"game_id": game, "player_id": player, "team_id": team,
                "status": status, "report_time": report_time,
                "reason": reason, "detail": detail}

    def _status(self, game, player, team, *, played, in_box=True,
                starter=False, status=None, reason=None, comment=None):
        return {"game_id": game, "player_id": player, "team_id": team,
                "played": played, "in_box_score": in_box, "starter": starter,
                "status": status, "reason": reason, "comment": comment}

    def _make_outcome(self, game, player, team, day, minutes=30.0, *, status="played"):
        known_from = (
            date.fromisoformat(day) + timedelta(days=1)).isoformat() + \
            "T12:00:00+00:00"
        if float(minutes) <= 0:
            return {"game": game, "date": day, "player": player,
                    "team": team, "min": 0, "status": "dnp",
                    "known_from": known_from}
        row = _filled_row(
            0, day=day, game=game, player=player, team=team,
            opponent="T2", minutes=minutes, status=status)
        row["disciplineVerified"] = True
        row["known_from"] = known_from
        return row

    def _report_provider(self, rows):
        def provider(game, origin):
            return [dict(row) for row in rows
                    if str(row.get("game_id")) == str(game.get("id"))]
        return provider

    def _status_provider(self, rows):
        def provider(game):
            return [dict(row) for row in rows
                    if str(row.get("game_id")) == str(game.get("id"))]
        return provider

    def _starters(self, game, team="T1", *, count=5):
        return [self._status(game, f"starter{i}", team, played=True,
                             in_box=True, starter=True, status="played")
                for i in range(count)]

    def test_absence_high_usage_screen_boundaries(self):
        rows = [make_row(i, day=f"2026-11-{i + 1:02d}", game=f"g{i}", team="T1",
                         minutes=30, fga=12, fta=4) for i in range(5)]
        result = absence_pilot.high_usage_screen(rows)
        self.assertTrue(result["eligible"])
        self.assertAlmostEqual(result["medianMinutes"], 30.0)
        self.assertGreater(result["usagePer36"], 15.0)
        self.assertFalse(absence_pilot.high_usage_screen(rows[:3])["eligible"])
        low_minutes = [make_row(i, day=f"2026-11-{i + 1:02d}", game=f"m{i}", team="T1",
                                minutes=20, fga=12, fta=4) for i in range(5)]
        self.assertEqual(absence_pilot.high_usage_screen(low_minutes)["reason"],
                         "MEDIAN_MINUTES_BELOW")
        low_usage = [make_row(i, day=f"2026-11-{i + 1:02d}", game=f"u{i}", team="T1",
                              minutes=30, fga=5, fta=1) for i in range(5)]
        self.assertEqual(absence_pilot.high_usage_screen(low_usage)["reason"],
                         "USAGE_PER36_BELOW")
        mixed = [make_row(i, day=f"2026-09-{i + 1:02d}", game=f"old{i}", team="T1",
                          minutes=10, fga=1, fta=0) for i in range(2)]
        mixed += [make_row(10 + i, day=f"2026-11-{i + 1:02d}", game=f"new{i}",
                           team="T1", minutes=30, fga=12, fta=4) for i in range(10)]
        self.assertTrue(absence_pilot.high_usage_screen(mixed)["eligible"])

    def test_absence_pregame_join_origin_status_membership_and_coverage(self):
        histories = {}
        for player in ("high1", "high2", "p_after_return", "p_withdraw",
                       "p_late_out", "p_not_reported", "p_ambig", "r1", "r2"):
            histories[player] = self._rows(player, team="T1")
        histories["p_few"] = self._rows("p_few", team="T1", n=3)
        histories["p_low"] = self._rows("p_low", team="T1", minutes=20)
        histories["p_low_usage"] = self._rows(
            "p_low_usage", team="T1", minutes=30, fga=5, fgm=2,
            fg3a=1, fg3m=0, fta=1, ftm=1, ast=2)
        histories["p_zero_out"] = [{
            "game": "zero0", "date": "2026-11-01", "player": "p_zero_out",
            "team": "T1", "min": 0, "status": "dnp"}]
        histories["p_team_mismatch"] = self._rows("p_team_mismatch", team="T9")
        histories["p_trade"] = self._rows("p_trade", team="T9")
        histories["p_t2"] = self._rows("p_t2", team="T2", minutes=20)
        game = self._game()
        no_report_game = self._game("g2", "2026-12-12")
        reports = [
            self._report("g1", "high1", "T1", "Out", "2026-12-09T18:00:00+00:00"),
            self._report("g1", "high2", "T1", "Out", "2026-12-09T18:00:00+00:00"),
            self._report("g1", "p_after_return", "T1", "Out", "2026-12-09T18:00:00+00:00"),
            self._report("g1", "p_after_return", "T1", "Available", "2026-12-10T01:00:00+00:00"),
            self._report("g1", "p_withdraw", "T1", "Out", "2026-12-09T17:00:00+00:00"),
            self._report("g1", "p_withdraw", "T1", "Available", "2026-12-09T20:00:00+00:00"),
            self._report("g1", "p_late_out", "T1", "Questionable", "2026-12-09T18:00:00+00:00"),
            self._report("g1", "p_late_out", "T1", "Out", "2026-12-10T01:00:00+00:00"),
            self._report("g1", "p_team_mismatch", "T1", "Out", "2026-12-09T18:00:00+00:00"),
            self._report("g1", "p_trade", "T1", "Out", "2026-12-09T18:00:00+00:00"),
            self._report("g1", "p_no_prior", "T1", "Out", "2026-12-09T18:00:00+00:00"),
            self._report("g1", "p_zero_out", "T1", "Out", "2026-12-09T18:00:00+00:00"),
            self._report("g1", "p_few", "T1", "Out", "2026-12-09T18:00:00+00:00"),
            self._report("g1", "p_low", "T1", "Out", "2026-12-09T18:00:00+00:00"),
            self._report("g1", "p_low_usage", "T1", "Out", "2026-12-09T18:00:00+00:00"),
            self._report("g1", "p_ambig", "T1", "Out", "2026-12-09T18:00:00+00:00"),
            self._report("g1", "p_ambig", "T1", "Available", "2026-12-09T18:00:00+00:00"),
            self._report("g1", "p_t2", "T2", "Questionable", "2026-12-09T18:00:00+00:00"),
            self._report("g1", None, "T1", "Out", "2026-12-09T18:00:00+00:00"),
            self._report("g1", "p_bad_team", "T9", "Out", "2026-12-09T18:00:00+00:00"),
            self._report("g1", "p_missing_time", "T1", "Out", None),
            self._report("g2", "high1", "T1", "Out", "2026-12-12T01:00:00+00:00"),
        ]
        store = self._store([game, no_report_game], histories)
        provider = self._report_provider(reports)
        pregame = absence_pilot.collect_pregame_absence_cases(
            store, report_provider=provider)
        selection = pregame["pregameSelection"]
        self.assertEqual(selection["completedGames"], 2)
        self.assertEqual(selection["gamesWithReportBeforeOrigin"], 1)
        self.assertEqual(selection["gamesWithoutReportBeforeOrigin"], 1)
        self.assertEqual(selection["teamGamesInEvaluationFrame"], 4)
        self.assertEqual(selection["teamGamesWithReportBeforeOrigin"], 2)
        self.assertEqual(selection["teamGamesWithoutReportBeforeOrigin"], 2)
        self.assertEqual(selection["unknownSourceCoverageTeamGames"], 2)
        self.assertEqual(pregame["unknownSourceCoverageTeamGames"],
                         ["g2:T1", "g2:T2"])
        self.assertEqual(pregame["coveredTeamGameKeys"], ["g1:T1", "g1:T2"])
        self.assertEqual(selection["reportRowsAfterOrigin"], 3)
        self.assertEqual(selection["missingReportTimeRows"], 1)
        self.assertEqual(selection["eligibleRowsWithoutIdentity"], 1)
        self.assertEqual(selection["eligibleRowsTeamNotInGame"], 1)
        self.assertEqual(selection["unknownIdentityReports"], 2)
        self.assertEqual(selection["ambiguousSameTimeReports"], 1)
        self.assertEqual(selection["reportedOutDesignationsAllMemberships"], 10)
        self.assertEqual(selection["reportedOutKnownMembers"], 7)
        self.assertEqual(selection["reportedOutNoPriorHistory"], 1)
        self.assertEqual(selection["reportedOutTeamMismatch"], 2)
        self.assertEqual(selection["reportWithdrawnCount"], 1)
        self.assertEqual(selection["reportWithdrawnKnownMembers"], 1)
        self.assertEqual(selection["reportedNotOut"], 2)
        self.assertEqual(selection["notReportedKnownMembers"], 3)
        self.assertEqual(selection["unknownStatus"], 1)
        self.assertEqual(pregame["classificationCounts"], {
            "reportedOut": 10, "reportWithdrawn": 1, "reportedNotOut": 2,
            "unknownStatus": 1, "notReported": 3})
        self.assertEqual(pregame["screenReasons"], {
            "ELIGIBLE": 3, "TOO_FEW_SAME_TEAM_APPEARANCES": 2,
            "MEDIAN_MINUTES_BELOW": 1, "USAGE_PER36_BELOW": 1})
        self.assertEqual(selection["pregameDesignatedAbsenceCases"], 3)
        self.assertEqual(selection["pregameDesignatedAbsenceGames"], 1)
        self.assertEqual(selection["pregameDesignatedTeamGames"], 1)
        self.assertEqual(selection["multiHighUsageAbsentTeamGames"], 1)
        self.assertEqual(sorted(c["player"] for c in pregame["highUsageCases"]),
                         ["high1", "high2", "p_after_return"])
        context = pregame["contexts"][("g1", "T1")]
        self.assertEqual(context["reportedOutCount"], 7)
        self.assertEqual(context["highUsageAbsentCount"], 3)
        self.assertEqual(context["otherReportedOutCount"], 4)
        self.assertEqual(context["unknownMembershipReportedOutCount"], 3)
        self.assertEqual(context["withdrawnCount"], 1)
        self.assertEqual(context["notReportedKnownMemberCount"], 3)
        self.assertEqual(context["absentPlayers"],
                         ["high1", "high2", "p_after_return"])
        withdrawn = pregame["withdrawnCases"][0]
        self.assertEqual(withdrawn["player"], "p_withdraw")
        self.assertEqual(withdrawn["classification"], "reportWithdrawn")
        self.assertTrue(withdrawn["priorOutTime"].startswith("2026-12-09T17:00:00"))
        self.assertEqual(pregame["latestStatusCounts"]["Out"], 10)
        self.assertEqual(absence_pilot.pregame_fingerprint(pregame),
                         absence_pilot.pregame_fingerprint(
                             absence_pilot.collect_pregame_absence_cases(
                                 store, report_provider=provider)))
        json.dumps(pregame["pregameSelection"], allow_nan=False)

        # Same rows streamed from an archived injury_report Parquet table.
        with TemporaryDirectory() as tmp:
            inj_path = Path(tmp) / "injury.parquet"
            pq.write_table(pa.Table.from_pylist(reports), inj_path)

            @contextmanager
            def fake_archive(season, supplied):
                yield {"injury_report": inj_path}

            with patch.object(absence_pilot.sources, "archive_files", fake_archive):
                archived = absence_pilot.collect_pregame_absence_cases(store)
        self.assertEqual(absence_pilot.pregame_fingerprint(pregame),
                         absence_pilot.pregame_fingerprint(archived))
        self.assertEqual(archived["reportSource"], "archive_injury_report")

    def test_absence_pregame_artifacts_point_in_time_and_hook_invariance(self):
        game = self._game()
        histories = {}
        for player in ("high1", "high2", "r1", "r2", "p_withdraw"):
            histories[player] = self._rows(player, team="T1")
        histories["p_few_recipient"] = self._rows(
            "p_few_recipient", team="T1", n=2)
        histories["p_zero_prior"] = [{
            "game": "zero0", "date": "2026-11-01",
            "player": "p_zero_prior", "team": "T1", "min": 0,
            "status": "dnp"}]
        reports = [
            self._report("g1", "high1", "T1", "Out", "2026-12-09T18:00:00+00:00"),
            self._report("g1", "high2", "T1", "Out", "2026-12-09T18:00:00+00:00"),
            self._report("g1", "p_withdraw", "T1", "Out", "2026-12-09T17:00:00+00:00"),
            self._report("g1", "p_withdraw", "T1", "Available", "2026-12-09T19:00:00+00:00"),
        ]
        store = self._store([game], histories)
        provider = self._report_provider(reports)
        pregame = absence_pilot.collect_pregame_absence_cases(
            store, report_provider=provider)
        self.assertEqual(pregame["pregameSelection"]["pregameDesignatedAbsenceCases"], 2)
        self.assertEqual(len(pregame["withdrawnCases"]), 1)
        artifacts = absence_pilot.build_pregame_teammate_artifacts(
            store, pregame, draws=8)
        self.assertEqual(artifacts["summary"]["pregameRecipientRows"], 4)
        self.assertEqual(artifacts["summary"]["pregameRecipientTeamGames"], 1)
        self.assertEqual(artifacts["summary"]["skipped"], {
            "reportedOutAbsent": 2, "noPriorPlayed": 1})
        self.assertEqual({row["playerId"] for row in artifacts["artifacts"]},
                         {"r1", "r2", "p_withdraw", "p_few_recipient"})
        for row in artifacts["artifacts"]:
            self.assertEqual(row["contextKey"], ("g1", "T1"))
            self.assertEqual(len(row["lines"]), 8)
            self.assertEqual(row["features"]["highUsageAbsentCount"], 2.0)
            self.assertEqual(row["features"]["reportedOutCount"], 2.0)
            self.assertEqual(row["features"]["otherReportedOutCount"], 0.0)
            self.assertGreaterEqual(row["features"]["baselineMinutes"], 0.5)
        few = next(r for r in artifacts["artifacts"]
                   if r["playerId"] == "p_few_recipient")
        self.assertEqual(few["priorPlayedCount"], 2)
        self.assertEqual(few["features"]["lastStarter"], 1.0)
        self.assertTrue(few["lastStarterKnown"])
        fp_pregame = absence_pilot.pregame_fingerprint(pregame)
        fp_artifact = absence_pilot.artifact_fingerprint(artifacts)
        repeated = absence_pilot.build_pregame_teammate_artifacts(
            store, absence_pilot.collect_pregame_absence_cases(
                store, report_provider=provider), draws=8)
        self.assertEqual(fp_artifact, absence_pilot.artifact_fingerprint(repeated))
        json.dumps(artifacts["summary"], allow_nan=False)

        # Mutating target outcome, later status/starters, and a post-origin
        # report cannot alter pregame selection, features, seeds or draws.
        mutated = copy.deepcopy(store)
        mutated["histories"]["r1"].append({
            "game": "g1", "date": "2026-12-10", "player": "r1",
            "team": "T1", "min": 44, "starter": True, "status": "played",
            "fga": 30, "fgm": 15, "fg3a": 12, "fg3m": 8, "fta": 12,
            "ftm": 10, "ast": 12, "oreb": 3, "dreb": 9, "stl": 4,
            "blk": 3, "tov": 6, "pf": 5, "tf": 1, "ff": 1, "pts": 48})
        mutated["appearanceIndex"][("g1", "r1")] = {
            "game": "g1", "date": "2026-12-10", "player": "r1",
            "team": "T1", "min": 44, "starter": True, "status": "played"}
        mutated_reports = reports + [
            self._report("g1", "r1", "T1", "Out", "2026-12-10T01:00:00+00:00")]
        mutated_pregame = absence_pilot.collect_pregame_absence_cases(
            mutated, report_provider=self._report_provider(mutated_reports))
        mutated_artifacts = absence_pilot.build_pregame_teammate_artifacts(
            mutated, mutated_pregame, draws=8)
        self.assertEqual(fp_pregame, absence_pilot.pregame_fingerprint(mutated_pregame))
        self.assertEqual(fp_artifact,
                         absence_pilot.artifact_fingerprint(mutated_artifacts))
        self.assertEqual(
            [row["lines"] for row in artifacts["artifacts"]],
            [row["lines"] for row in mutated_artifacts["artifacts"]])

        # A later correction retained in appearance_revisions is invisible at
        # the pre-tip origin; mutating that correction changes nothing.
        versioned = copy.deepcopy(store)
        entries = []
        for row in histories["r1"]:
            entries.append({
                "game": row["game"], "date": row["date"],
                "row": copy.deepcopy(row),
                "knownFrom": "2026-10-01T00:00:00+00:00",
                "knownUntil": "2026-12-16T00:00:00+00:00",
                "source": "current", "player": "r1"})
            revised = copy.deepcopy(row)
            revised.update({"min": 42.0, "fga": 26, "fgm": 14, "fg3m": 7,
                            "fg3a": 12, "fta": 9, "ftm": 8, "ast": 11})
            entries.append({
                "game": row["game"], "date": row["date"], "row": revised,
                "knownFrom": "2026-12-16T00:00:00+00:00",
                "knownUntil": None, "source": "revision", "player": "r1"})
        versioned["appearanceVersions"] = {"r1": entries}
        versioned_pregame = absence_pilot.collect_pregame_absence_cases(
            versioned, report_provider=provider)
        versioned_artifacts = absence_pilot.build_pregame_teammate_artifacts(
            versioned, versioned_pregame, draws=8)
        self.assertEqual(fp_artifact,
                         absence_pilot.artifact_fingerprint(versioned_artifacts))
        for entry in entries:
            if entry["source"] == "revision":
                entry["row"].update({"min": 18.0, "fga": 4, "fgm": 1,
                                     "fg3a": 1, "fg3m": 0, "fta": 0, "ftm": 0,
                                     "ast": 0})
        revised_artifacts = absence_pilot.build_pregame_teammate_artifacts(
            versioned, absence_pilot.collect_pregame_absence_cases(
                versioned, report_provider=provider), draws=8)
        self.assertEqual(fp_artifact,
                         absence_pilot.artifact_fingerprint(revised_artifacts))

        # History hook rows on/after the target date are discarded defensively.
        provider_calls = []

        def history_provider(pid, origin, target_date, target_game):
            provider_calls.append((pid, target_game))
            rows = [dict(r) for r in histories.get(pid, [])]
            if pid == "high1":
                rows.append(_filled_row(
                    0, day=target_date, game=target_game, player=pid,
                    team="T1", minutes=40, fga=30, fta=12))
                rows.append(_filled_row(
                    0, day="2026-12-18", game="future", player=pid,
                    team="T1", minutes=40, fga=30, fta=12))
            return rows

        hook_pregame = absence_pilot.collect_pregame_absence_cases(
            store, report_provider=provider, history_provider=history_provider)
        hook_artifacts = absence_pilot.build_pregame_teammate_artifacts(
            store, hook_pregame, draws=8, history_provider=history_provider)
        self.assertTrue(provider_calls)
        self.assertEqual(fp_pregame, absence_pilot.pregame_fingerprint(hook_pregame))
        self.assertEqual(fp_artifact,
                         absence_pilot.artifact_fingerprint(hook_artifacts))

        # Frozen history artifacts can be injected for thresholds/role priors.
        cutoff_seen = []
        frozen_rows = [copy.deepcopy(r) for r in histories["r1"]]

        def histories_at_cutoff(cutoff, before):
            cutoff_seen.append((cutoff.isoformat(), before))
            return {"r1": [copy.deepcopy(r) for r in frozen_rows]}

        frozen_store = dict(store, historiesAtCutoff=histories_at_cutoff)
        frozen = absence_pilot.histories_as_of(
            frozen_store, "2026-12-01T00:00:00+00:00", "2026-12-01")
        self.assertEqual(set(frozen), {"r1"})
        self.assertEqual(len(frozen["r1"]), 5)
        self.assertEqual(cutoff_seen,
                         [("2026-12-01T00:00:00+00:00", "2026-12-01")])
        for_cutoff_calls = []

        def histories_for_cutoff(provider, cutoff, before):
            for_cutoff_calls.append((provider is history_provider, before))
            return {"r1": frozen_rows}

        for_cutoff_store = dict(store, historiesForCutoff=histories_for_cutoff)
        supplied = absence_pilot.histories_as_of(
            for_cutoff_store, "2026-12-01T00:00:00+00:00", "2026-12-01",
            history_provider=history_provider)
        self.assertEqual(set(supplied), {"r1"})
        self.assertEqual(for_cutoff_calls, [(True, "2026-12-01")])

        # Task 5 production baseline forecast hook supplies paired draws.
        baseline_calls = []

        def baseline_forecast(prior_rows, target, team, draws, seed):
            baseline_calls.append((target["game"], team, draws, seed))
            default_profile, default_lines = absence_pilot._default_baseline_lines(
                prior_rows, target, team, draws, seed)
            custom = [dict(line, min=20.0) for line in default_lines]
            return default_profile, custom

        hooked = absence_pilot.build_pregame_teammate_artifacts(
            store, pregame, draws=8, baseline_forecast=baseline_forecast)
        self.assertEqual(len(baseline_calls), 4)
        self.assertTrue(all(call[0] == "g1" and call[2] == 8
                            for call in baseline_calls))
        self.assertTrue(all(line["min"] == 20.0
                            for row in hooked["artifacts"]
                            for line in row["lines"]))

        # Schedule provider shifts the origin; a report at 02:00Z becomes
        # eligible only when the revised tipoff moves the origin to 03:00Z.
        late_history = {"p_late": self._rows("p_late", team="T1")}
        late_store = self._store([game], late_history)
        late_reports = [self._report(
            "g1", "p_late", "T1", "Out", "2026-12-10T02:00:00+00:00")]
        late_provider = self._report_provider(late_reports)
        default_late = absence_pilot.collect_pregame_absence_cases(
            late_store, report_provider=late_provider)
        self.assertEqual(default_late["pregameSelection"][
            "gamesWithoutReportBeforeOrigin"], 1)
        self.assertEqual(default_late["pregameSelection"][
            "pregameDesignatedAbsenceCases"], 0)
        schedule_seen = []

        def schedule_provider(saved_game, origin):
            schedule_seen.append((saved_game["id"], origin.isoformat()))
            revised = dict(saved_game)
            revised["tipoff"] = "2026-12-10T06:00:00+00:00"
            return revised

        revised_late = absence_pilot.collect_pregame_absence_cases(
            late_store, report_provider=late_provider,
            schedule_provider=schedule_provider)
        self.assertEqual(schedule_seen,
                         [("g1", "2026-12-10T00:00:00+00:00")])
        self.assertEqual(revised_late["scheduleMeta"]["omittedGames"], 0)
        self.assertEqual(revised_late["pregameSelection"][
            "pregameDesignatedAbsenceCases"], 1)
        case = revised_late["highUsageCases"][0]
        self.assertEqual(case["origin"], "2026-12-10T03:00:00+00:00")
        with self.assertRaises(ValueError):
            absence_pilot.collect_pregame_absence_cases(
                late_store, report_provider=late_provider,
                schedule_provider=lambda saved_game, origin: None)

    def test_absence_verification_grading_and_mutation_invariance(self):
        game = self._game()
        no_status_game = self._game("g2", "2026-12-12")
        high_players = [
            "v_dnp", "v_dnp2", "v_appeared", "v_missing_status",
            "v_dnp_not_box", "v_missing_local", "v_contradiction",
            "v_local_team", "v_status_team", "v_ambiguous",
            "v_unknown_played"]
        recipients = ["r_play1", "r_play2", "r_teammate_dnp",
                      "r_missing", "r_wrongteam"]
        histories = {pid: self._rows(pid, team="T1")
                     for pid in [*high_players, "low_out", *recipients]}
        histories["low_out"] = self._rows("low_out", team="T1", minutes=20)
        reports = [self._report(
            "g1", pid, "T1", "Out", "2026-12-09T18:00:00+00:00")
            for pid in [*high_players, "low_out"]]
        statuses = [
            self._status("g1", "v_dnp", "T1", played=False, in_box=True),
            self._status("g1", "v_dnp2", "T1", played=False, in_box=True),
            self._status("g1", "v_appeared", "T1", played=True, in_box=True),
            self._status("g1", "v_dnp_not_box", "T1", played=False, in_box=False),
            self._status("g1", "v_missing_local", "T1", played=False, in_box=True),
            self._status("g1", "v_contradiction", "T1", played=False, in_box=True),
            self._status("g1", "v_local_team", "T1", played=False, in_box=True),
            self._status("g1", "v_status_team", "T2", played=False, in_box=True),
            self._status("g1", "v_ambiguous", "T1", played=True, in_box=True),
            self._status("g1", "v_ambiguous", "T1", played=False, in_box=True),
            self._status("g1", "v_unknown_played", "T1", played=None, in_box=True),
            self._status("g1", "low_out", "T1", played=True, in_box=True),
            *self._starters("g1", "T1"),
        ]
        outcomes = {
            ("g1", "v_dnp"): self._make_outcome("g1", "v_dnp", "T1", "2026-12-10", 0),
            ("g1", "v_dnp2"): self._make_outcome("g1", "v_dnp2", "T1", "2026-12-10", 0),
            ("g1", "v_dnp_not_box"): self._make_outcome(
                "g1", "v_dnp_not_box", "T1", "2026-12-10", 0),
            ("g1", "v_contradiction"): self._make_outcome(
                "g1", "v_contradiction", "T1", "2026-12-10", 10),
            ("g1", "v_local_team"): self._make_outcome(
                "g1", "v_local_team", "T2", "2026-12-10", 0),
            ("g1", "v_status_team"): self._make_outcome(
                "g1", "v_status_team", "T1", "2026-12-10", 0),
            ("g1", "v_appeared"): self._make_outcome(
                "g1", "v_appeared", "T1", "2026-12-10", 28),
            ("g1", "low_out"): self._make_outcome(
                "g1", "low_out", "T1", "2026-12-10", 20),
            ("g1", "v_unknown_played"): self._make_outcome(
                "g1", "v_unknown_played", "T1", "2026-12-10", 20),
            ("g1", "r_play1"): self._make_outcome("g1", "r_play1", "T1", "2026-12-10", 30),
            ("g1", "r_play2"): self._make_outcome("g1", "r_play2", "T1", "2026-12-10", 28),
            ("g1", "r_teammate_dnp"): self._make_outcome(
                "g1", "r_teammate_dnp", "T1", "2026-12-10", 0),
            ("g1", "r_wrongteam"): self._make_outcome(
                "g1", "r_wrongteam", "T2", "2026-12-10", 20),
        }
        store = self._store([game, no_status_game], histories, outcomes)
        pregame = absence_pilot.collect_pregame_absence_cases(
            store, report_provider=self._report_provider(reports))
        self.assertEqual(pregame["pregameSelection"]["pregameDesignatedAbsenceCases"], 11)
        self.assertEqual(pregame["contexts"][("g1", "T1")]["reportedOutCount"], 12)
        self.assertEqual(pregame["contexts"][("g1", "T1")]["highUsageAbsentCount"], 11)
        verification = absence_pilot.verify_absence_cases(
            store, pregame,
            verification_provider=self._status_provider(statuses))
        summary = verification["summary"]
        self.assertEqual(summary["reportedOutKnownMemberDesignations"], 12)
        self.assertEqual(summary["highUsageDesignatedCases"], 11)
        self.assertEqual(summary["allReportedOutVerificationCounts"], {
            "ambiguousStatus": 1, "dnpNotInBoxScore": 1,
            "localOutcomeTeamMismatch": 1, "missingLocalAppearanceOutcome": 1,
            "missingStatus": 1, "reportedOutAppeared": 2,
            "statusOutcomeContradiction": 1, "teamMismatch": 1,
            "unknownPlayedStatus": 1, "verifiedDnp": 2})
        self.assertEqual(summary["highUsageVerificationCounts"], {
            "ambiguousStatus": 1, "dnpNotInBoxScore": 1,
            "localOutcomeTeamMismatch": 1, "missingLocalAppearanceOutcome": 1,
            "missingStatus": 1, "reportedOutAppeared": 1,
            "statusOutcomeContradiction": 1, "teamMismatch": 1,
            "unknownPlayedStatus": 1, "verifiedDnp": 2})
        self.assertEqual(summary["highUsageVerifiedDnpCases"], 2)
        self.assertEqual(summary["highUsageVerifiedDnpAndFiveStartersCases"], 2)
        self.assertEqual(summary["highUsageReportedOutAppearedFalsePositiveCases"], 1)
        self.assertEqual(summary["contextsWithVerifiedDnpConfirmedAnyHighUsage"], 1)
        self.assertEqual(summary["contextsWithVerifiedDnpConfirmedAllHighUsage"], 0)
        self.assertEqual(summary["contextsWithHighUsageReportedOutAppeared"], 1)
        self.assertEqual(summary["contextsWithAnyReportedOutAppeared"], 1)
        self.assertEqual(summary["contextsWithFiveVerifiedStarters"], 1)
        self.assertEqual(summary["teamGamesInEvaluationFrame"], 4)
        self.assertEqual(summary["teamGamesWithAnyStatusRows"], 2)
        self.assertEqual(summary["teamGamesMissingStatusCoverage"], 2)
        context = verification["contexts"][("g1", "T1")]
        self.assertTrue(context["verifiedDnpConfirmed"])
        self.assertTrue(context["verifiedDnpConfirmedAny"])
        self.assertFalse(context["verifiedDnpConfirmedAll"])
        self.assertFalse(context["allHighUsageCasesVerifiedDnp"])
        self.assertTrue(context["highUsageReportedOutAppeared"])
        self.assertTrue(context["reportedOutAppeared"])
        self.assertEqual(context["teamVerifiedStarters"], 5)
        self.assertEqual(context["highUsageCaseVerificationCounts"], {
            "ambiguousStatus": 1, "dnpNotInBoxScore": 1,
            "localOutcomeTeamMismatch": 1, "missingLocalAppearanceOutcome": 1,
            "missingStatus": 1, "reportedOutAppeared": 1,
            "statusOutcomeContradiction": 1, "teamMismatch": 1,
            "unknownPlayedStatus": 1, "verifiedDnp": 2})

        artifacts = absence_pilot.build_pregame_teammate_artifacts(
            store, pregame, draws=8)
        self.assertEqual(artifacts["summary"]["pregameRecipientRows"], 5)
        graded = absence_pilot.grade_absence_outcomes(
            store, pregame, artifacts, verification)
        self.assertEqual(graded["summary"]["gradeablePlayedTeammateRows"], 2)
        self.assertEqual(graded["summary"]["gradeableTeamGames"], 1)
        self.assertEqual(graded["skipped"], {
            "teammateDidNotPlay": 1, "missingLocalAppearanceOutcome": 1,
            "outcomeTeamMismatch": 1})
        tag_counts = graded["summary"]["taggedRows"]
        self.assertEqual(tag_counts["verifiedDnpConfirmedAnyHighUsage"], 2)
        self.assertEqual(tag_counts["verifiedDnpConfirmedAllHighUsage"], 0)
        self.assertEqual(tag_counts["reportedOutAppeared"], 2)
        self.assertEqual(tag_counts["highUsageReportedOutAppeared"], 2)
        self.assertEqual(tag_counts["multiHighUsageAbsent"], 2)
        self.assertEqual(tag_counts["unverifiedCoverage"], 0)
        self.assertTrue(all(row["verifiedDnpConfirmed"] for row in graded["rows"]))
        self.assertTrue(all(row["multiHighUsageAbsent"] for row in graded["rows"]))
        fp_pregame = absence_pilot.pregame_fingerprint(pregame)
        fp_artifact = absence_pilot.artifact_fingerprint(artifacts)

        fixed_train = [{
            "features": row["features"],
            "prediction": {"deltaMinutes": 1.25, "deltaUsage": 0.01,
                           "deltaAssist": -0.005}}
            for row in graded["rows"]]
        models = absence_pilot._fit_models(fixed_train, alpha=5.0)
        before_pred = [absence_pilot.candidate_lines_for_artifact(row, models)
                       for row in artifacts["artifacts"]]

        # Flip verified DNPs to played and drop one final starter: verification
        # and tags change, but pregame artifacts and predictions do not.
        mutated_statuses = copy.deepcopy(statuses)
        mutated_outcomes = copy.deepcopy(outcomes)
        for row in mutated_statuses:
            if row["player_id"] in {"v_dnp", "v_dnp2"}:
                row["played"] = True
                row["status"] = "played"
            if row["player_id"] == "starter4":
                row["starter"] = False
        mutated_outcomes[("g1", "v_dnp")] = self._make_outcome(
            "g1", "v_dnp", "T1", "2026-12-10", 31)
        mutated_outcomes[("g1", "v_dnp2")] = self._make_outcome(
            "g1", "v_dnp2", "T1", "2026-12-10", 24)
        mutated_store = copy.deepcopy(store)
        mutated_store["appearanceIndex"] = mutated_outcomes
        mutated_pregame = absence_pilot.collect_pregame_absence_cases(
            mutated_store, report_provider=self._report_provider(reports))
        mutated_verification = absence_pilot.verify_absence_cases(
            mutated_store, mutated_pregame,
            verification_provider=self._status_provider(mutated_statuses))
        mutated_context = mutated_verification["contexts"][("g1", "T1")]
        self.assertFalse(mutated_context["verifiedDnpConfirmedAny"])
        self.assertFalse(mutated_context["verifiedDnpConfirmedAll"])
        self.assertFalse(mutated_context["teamHasFiveStarters"])
        self.assertEqual(mutated_context["teamVerifiedStarters"], 4)
        mutated_artifacts = absence_pilot.build_pregame_teammate_artifacts(
            mutated_store, mutated_pregame, draws=8)
        self.assertEqual(fp_pregame,
                         absence_pilot.pregame_fingerprint(mutated_pregame))
        self.assertEqual(fp_artifact,
                         absence_pilot.artifact_fingerprint(mutated_artifacts))
        after_pred = [absence_pilot.candidate_lines_for_artifact(row, models)
                      for row in mutated_artifacts["artifacts"]]
        self.assertEqual(before_pred, after_pred)
        mutated_graded = absence_pilot.grade_absence_outcomes(
            mutated_store, mutated_pregame, mutated_artifacts,
            mutated_verification)
        # Recipient actual outcomes are unchanged; tags reflect verification.
        self.assertEqual([row["actualRow"] for row in graded["rows"]],
                         [row["actualRow"] for row in mutated_graded["rows"]])
        self.assertFalse(mutated_graded["summary"]["taggedRows"][
            "verifiedDnpConfirmedAnyHighUsage"])
        self.assertEqual(mutated_graded["summary"]["taggedRows"][
            "reportedOutAppeared"], 2)
        self.assertEqual(mutated_graded["skipped"], graded["skipped"])

    def test_absence_replay_hooks_role_average_gate_and_json(self):
        g0 = self._game("g0", "2026-11-15")
        g1 = self._game("g1", "2026-12-10")
        g2 = self._game("g2", "2026-12-12")
        histories = {pid: self._rows(pid, team="T1")
                     for pid in ("high1", "high2", "p_appeared", "r1", "r2")}
        g0_played = {
            "high1": 0, "high2": 30, "p_appeared": 26, "r1": 34, "r2": 28}
        g1_played = {"high1": 0, "high2": 0, "p_appeared": 25, "r1": 32, "r2": 26}
        outcomes = {}
        for game, day, played in ((g0, "2026-11-15", g0_played),
                                  (g1, "2026-12-10", g1_played)):
            gid = game["id"]
            for pid, minutes in played.items():
                outcome = self._make_outcome(gid, pid, "T1", day, minutes)
                outcomes[(gid, pid)] = outcome
                histories[pid].append(copy.deepcopy(outcome))
        reports = [
            self._report("g0", "high1", "T1", "Out", "2026-11-14T18:00:00+00:00"),
            self._report("g1", "high1", "T1", "Out", "2026-12-09T18:00:00+00:00"),
            self._report("g1", "high2", "T1", "Out", "2026-12-09T18:00:00+00:00"),
            self._report("g1", "p_appeared", "T1", "Out", "2026-12-09T18:00:00+00:00"),
        ]
        statuses = []
        for game, verified in ((g0, {"high1"}), (g1, {"high1", "high2"})):
            gid = game["id"]
            for pid in verified:
                statuses.append(self._status(
                    gid, pid, "T1", played=False, in_box=True))
            statuses.extend(self._starters(gid, "T1"))
            for pid in ("r1", "r2", "p_appeared", "high2"):
                statuses.append(self._status(
                    gid, pid, "T1", played=(pid not in verified
                                            and not (gid == "g1" and pid == "high2")),
                    in_box=True, starter=False))
        # Remove duplicate contradictory high2 row on g1 from the simple loop.
        statuses = [row for row in statuses
                    if not (row["game_id"] == "g1"
                            and row["player_id"] == "high2"
                            and row["played"] is True)]
        store = self._store([g0, g1, g2], histories, outcomes)
        report_provider = self._report_provider(reports)
        status_provider = self._status_provider(statuses)
        report = absence_pilot.replay(
            store, draws=8, max_overall_cases=10,
            report_provider=report_provider,
            verification_provider=status_provider)
        self.assertEqual(report["sample"]["pregameDesignatedAbsenceCases"], 4)
        self.assertEqual(report["sample"]["pregameDesignatedAbsenceGames"], 2)
        self.assertEqual(report["sample"]["pregameDesignatedAbsenceTeamGames"], 2)
        self.assertEqual(report["sample"]["pregameRecipientRows"], 6)
        self.assertEqual(report["sample"]["pregameRecipientTeamGames"], 2)
        self.assertEqual(report["sample"]["gradeablePlayedTeammateRows"], 6)
        self.assertEqual(report["sample"]["developmentGradedRows"], 4)
        self.assertEqual(report["sample"]["holdoutGradedRows"], 2)
        self.assertEqual(report["sample"]["holdoutTeamGames"], 1)
        self.assertEqual(report["sample"]["holdoutVerifiedDnpConfirmedAnyHighUsageRows"], 2)
        self.assertEqual(report["sample"]["holdoutVerifiedDnpConfirmedAllHighUsageRows"], 0)
        self.assertEqual(report["sample"]["holdoutReportedOutAppearedRows"], 2)
        self.assertEqual(report["sample"]["holdoutHighUsageReportedOutAppearedRows"], 2)
        self.assertEqual(report["sample"]["overallHoldoutRows"], 3)
        self.assertEqual(report["sample"]["overallAdjustedRows"], 2)
        self.assertEqual(report["sample"]["drawsPerForecast"], 8)
        holdout = report["holdoutSubsets"]
        self.assertEqual(holdout["allPregameDesignated"]["rows"], 2)
        self.assertEqual(holdout["allPregameDesignated"]["teamGames"], 1)
        self.assertEqual(holdout["allPregameDesignated"]["paired"][
            "candidateMinusCurrentBaseline"]["n"], 2)
        self.assertEqual(holdout["allPregameDesignated"]["paired"][
            "candidateMinusRoleAverageBaseline"]["n"], 2)
        self.assertEqual(holdout["allPregameDesignated"]["rowsWithRoleAverageComparator"], 2)
        self.assertGreater(holdout["allPregameDesignated"]["arms"][
            "roleAverageBaseline"]["n"], 0)
        bootstrap = holdout["allPregameDesignated"]["pairedBootstrap95Primary"][
            "candidateMinusCurrentBaseline"]
        self.assertEqual(bootstrap["n"], 2)
        self.assertEqual(bootstrap["clusters"], 1)
        self.assertEqual(bootstrap["resamples"], 400)
        for field in absence_pilot.PRIMARY_FIELDS:
            self.assertIn(field, bootstrap["point"])
            low, high = bootstrap["ci95"][field]
            self.assertLessEqual(low, high)
            self.assertGreaterEqual(bootstrap["probabilityLessThanZero"][field], 0.0)
            self.assertLessEqual(bootstrap["probabilityLessThanZero"][field], 1.0)
        self.assertEqual(holdout["verifiedDnpConfirmedAnyHighUsage"]["rows"], 2)
        self.assertEqual(holdout["verifiedDnpConfirmedAllHighUsage"]["rows"], 0)
        self.assertEqual(holdout["reportedOutAppearedFalsePositive"]["rows"], 2)
        self.assertEqual(holdout["highUsageReportedOutAppearedFalsePositive"]["rows"], 2)
        self.assertEqual(holdout["multiHighUsageAbsent"]["rows"], 2)
        self.assertEqual(holdout["unverifiedCoverage"]["rows"], 0)
        gate = report["gateDecision"]
        self.assertFalse(gate["passed"])
        self.assertFalse(gate["candidateActive"])
        self.assertIsNone(gate["promotedCandidate"])
        self.assertFalse(gate["defaultModelChangedByReplay"])
        self.assertEqual(gate["reason"], "INSUFFICIENT_HOLDOUT_SAMPLE")
        self.assertEqual(gate["holdoutVerifiedDnpConfirmedTeamGames"], 1)
        self.assertEqual(gate["holdoutVerifiedDnpConfirmedAnyHighUsageTeamGames"], 1)
        self.assertEqual(gate["holdoutVerifiedDnpConfirmedAllHighUsageTeamGames"], 0)
        self.assertEqual(gate["holdoutAllPregameDesignatedTeamGames"], 1)
        self.assertEqual(gate["minHoldoutTeamGamesRequired"], 30)
        self.assertEqual(gate["holdoutDeltasCandidateMinusBaseline"], {})
        coverage = report["holdoutCoverage"]
        self.assertEqual(coverage["holdoutGamesInFrame"], 2)
        self.assertEqual(coverage["holdoutTeamGamesInFrame"], 4)
        self.assertEqual(coverage["holdoutTeamGamesWithReportBeforeOrigin"], 1)
        self.assertEqual(coverage["holdoutTeamGamesWithoutReportBeforeOrigin"], 3)
        self.assertEqual(coverage["holdoutGamesWithAtLeastOneCoveredTeamReport"], 1)
        self.assertEqual(coverage["holdoutGamesWithNoCoveredTeamReport"], 1)
        self.assertEqual(coverage["holdoutUnknownSourceCoverageTeamGames"], 3)
        self.assertEqual(coverage["holdoutPregameDesignatedCases"], 3)
        self.assertEqual(coverage["holdoutPregameDesignatedTeamGames"], 1)
        self.assertEqual(coverage["holdoutVerifiedDnpConfirmedCases"], 2)
        self.assertEqual(coverage["holdoutReportedOutAppearedFalsePositiveCases"], 1)
        self.assertEqual(coverage["holdoutContextsMissingAnyStatusRows"], 0)
        self.assertEqual(coverage["holdoutContextsMissingFiveVerifiedStarters"], 0)
        loo = report["allSeasonChronologicalLeaveOneTeamGameOut"]
        self.assertEqual(loo["allPregameDesignated"]["rows"], 6)
        self.assertEqual(loo["developmentBeforeHoldout"]["rows"], 4)
        self.assertEqual(loo["holdoutDiagnostic"]["rows"], 2)
        self.assertEqual(loo["verifiedDnpConfirmedAllHighUsage"]["rows"], 4)
        overall = report["overallHoldout"]["allPlayedWithPriorHistory"]
        self.assertEqual(overall["rows"], 3)
        self.assertEqual(overall["arms"]["currentAbsenceBaseline"]["n"], 3)
        self.assertEqual(overall["arms"]["roleAverageBaseline"]["n"], 3)
        self.assertEqual(overall["arms"]["pooledAbsenceCandidate"]["n"], 3)
        self.assertEqual(report["overallHoldout"]["candidateAdjustedRows"]["rows"], 2)
        self.assertEqual(report["provenance"]["rolePriorPool"]["development"][
            "source"], "thin_history.fit_prior_pool_before_block")
        self.assertEqual(report["provenance"]["rolePriorPool"]["holdout"][
            "source"], "thin_history.fit_prior_pool_before_block")
        self.assertEqual(report["provenance"]["task5Handoff"]["status"],
                         "AVAILABLE_DATA_AUDIT_WITH_TASK5_HANDOFF_HOOKS")
        self.assertIn("report_provider", report["provenance"]["task5Handoff"]["hooks"])
        self.assertEqual(report["provenance"]["reportSource"], "injected_report_provider")
        self.assertEqual(report["provenance"]["verificationSource"],
                         "injected_verification_provider")
        self.assertIn(22.0, report["thresholds"]["holdout"]["values"])
        self.assertGreater(report["thresholds"]["holdout"]["trainingGames"], 0)
        self.assertTrue(report["pregameFingerprint"])
        self.assertTrue(report["artifactFingerprint"])
        json.dumps(report, allow_nan=False)

        # Hook replay: production baseline hook is used for artifacts and
        # overall rows; unavailable role priors produce null role metrics
        # instead of zeros or crashes.
        hook_calls = []

        def baseline_forecast(prior_rows, target, team, draws, seed):
            hook_calls.append((target["game"], team, draws, seed))
            return absence_pilot._default_baseline_lines(
                prior_rows, target, team, draws, seed)

        hooked = absence_pilot.replay(
            store, draws=8, max_overall_cases=10,
            report_provider=report_provider,
            verification_provider=status_provider,
            baseline_forecast=baseline_forecast,
            role_prior_provider=lambda cutoff, before: (
                None, {"source": "test_unavailable"}))
        self.assertTrue(hook_calls)
        self.assertIn("g1", {call[0] for call in hook_calls})
        self.assertEqual(hooked["artifactFingerprint"],
                         report["artifactFingerprint"])
        self.assertEqual(hooked["provenance"]["rolePriorPool"]["holdout"][
            "source"], "injected_role_prior_provider")
        self.assertEqual(hooked["holdoutSubsets"]["allPregameDesignated"]["arms"][
            "roleAverageBaseline"], {"n": 0})
        self.assertEqual(hooked["holdoutSubsets"]["allPregameDesignated"]["paired"][
            "candidateMinusRoleAverageBaseline"], {"n": 0})
        self.assertFalse(hooked["holdoutSubsets"]["allPregameDesignated"][
            "pairedBootstrap95Primary"]["candidateMinusRoleAverageBaseline"]["n"])
        self.assertIn("False", hooked["gateDecision"]["roleAverageGateDiagnostic"])
        json.dumps(hooked, allow_nan=False)

        # Mutating a holdout outcome changes grading only; pregame/artifact
        # fingerprints and candidate predictions remain fixed.
        mutated = copy.deepcopy(store)
        mutated["appearanceIndex"][("g1", "r1")] = self._make_outcome(
            "g1", "r1", "T1", "2026-12-10", 44)
        mutated["histories"]["r1"] = [
            row if not (row["game"] == "g1" and row["date"] == "2026-12-10")
            else mutated["appearanceIndex"][("g1", "r1")]
            for row in mutated["histories"]["r1"]]
        pg = absence_pilot.collect_pregame_absence_cases(
            mutated, report_provider=report_provider)
        ar = absence_pilot.build_pregame_teammate_artifacts(
            mutated, pg, draws=8)
        self.assertEqual(report["pregameFingerprint"],
                         absence_pilot.pregame_fingerprint(pg))
        self.assertEqual(report["artifactFingerprint"],
                         absence_pilot.artifact_fingerprint(ar))
        verdict = absence_pilot.verify_absence_cases(
            mutated, pg, verification_provider=status_provider)
        graded = absence_pilot.grade_absence_outcomes(mutated, pg, ar, verdict)
        base_rows = [row for row in graded["rows"] if row["game"] == "g1"]
        self.assertEqual(len(base_rows), 2)
        models = absence_pilot._fit_models([
            {"features": row["features"],
             "prediction": {"deltaMinutes": 1.0, "deltaUsage": 0.01,
                            "deltaAssist": -0.01}}
            for row in graded["rows"]])
        predicted = [absence_pilot.candidate_lines_for_artifact(row, models)
                     for row in ar["artifacts"]]
        self.assertTrue(all(len(lines) == 8 for lines in predicted))

    def test_absence_line_adjustment_ridge_and_gate_decision(self):
        line = {"min": 30.0, "fga": 15, "fg3a": 5, "fta": 4, "fgm": 7, "fg3m": 2,
                "ftm": 3, "pts": 19, "ast": 5, "oreb": 1, "dreb": 5, "stl": 1,
                "blk": 0, "tov": 2, "pf": 2, "tf": 0, "ff": 0}
        adjusted = absence_pilot.adjust_absence_line(line, 4.0, -0.05, 0.02)
        self.assertAlmostEqual(adjusted["min"], 34.0)
        usage = (adjusted["fga"] + 0.44 * adjusted["fta"]) / adjusted["min"]
        self.assertAlmostEqual(usage, (15 + 0.44 * 4) / 30.0 - 0.05, delta=0.04)
        self.assertAlmostEqual(adjusted["ast"] / adjusted["min"],
                               5 / 30.0 + 0.02, delta=0.02)
        self.assertEqual(adjusted["pts"],
                         2 * (adjusted["fgm"] - adjusted["fg3m"])
                         + 3 * adjusted["fg3m"] + adjusted["ftm"])
        clipped = absence_pilot.adjust_absence_line(line, -50.0, -9.0, -9.0)
        self.assertEqual(clipped["min"], 0.5)
        self.assertGreaterEqual(clipped["fga"], 0)
        self.assertGreaterEqual(clipped["ast"], 0)
        capped = absence_pilot.adjust_absence_line(line, 8.0, 0.0, 0.0, minutes_cap=25.0)
        self.assertEqual(capped["min"], 25.0)
        extreme = absence_pilot.adjust_absence_line(
            line, 1000.0, 1000.0, 1000.0)
        self.assertEqual(extreme["min"], absence_pilot.MAX_ADJUSTED_MINUTES)
        self.assertLessEqual(extreme["ast"], absence_pilot.MAX_ADJUSTED_COUNTS["ast"])
        self.assertLessEqual(extreme["fga"], absence_pilot.MAX_ADJUSTED_COUNTS["fga"])
        self.assertLessEqual(extreme["fg3a"], extreme["fga"])
        self.assertLessEqual(extreme["fg3a"], absence_pilot.MAX_ADJUSTED_COUNTS["fg3a"])
        self.assertLessEqual(extreme["fta"], absence_pilot.MAX_ADJUSTED_COUNTS["fta"])
        self.assertLessEqual(extreme["fgm"], extreme["fga"])
        self.assertLessEqual(extreme["fg3m"], min(extreme["fgm"], extreme["fg3a"]))
        self.assertLessEqual(extreme["ftm"], extreme["fta"])
        self.assertGreaterEqual(extreme["pts"], 0)
        self.assertTrue(math.isfinite(score(extreme, self.WEIGHTS)))
        self.assertEqual(extreme["pts"],
                         2 * (extreme["fgm"] - extreme["fg3m"])
                         + 3 * extreme["fg3m"] + extreme["ftm"])
        nonfinite = absence_pilot.adjust_absence_line(
            line, float("nan"), float("inf"), float("-inf"))
        self.assertTrue(math.isfinite(score(nonfinite, self.WEIGHTS)))

        train_rows = [
            {"features": {"baselineMinutes": 28.0, "baselineUsage": 0.35,
                          "lastStarter": 1.0, "otherAbsentCount": 0.0,
                          "highUsageAbsentCount": 1.0},
             "prediction": {"deltaMinutes": 1.5, "deltaUsage": 0.02, "deltaAssist": 0.01}},
            {"features": {"baselineMinutes": 24.0, "baselineUsage": 0.30,
                          "lastStarter": 0.0, "otherAbsentCount": 1.0,
                          "highUsageAbsentCount": 1.0},
             "prediction": {"deltaMinutes": 0.5, "deltaUsage": 0.0, "deltaAssist": -0.01}},
            {"features": {"baselineMinutes": 32.0, "baselineUsage": 0.40,
                          "lastStarter": 1.0, "otherAbsentCount": 0.0,
                          "highUsageAbsentCount": 2.0},
             "prediction": {"deltaMinutes": 2.0, "deltaUsage": 0.03, "deltaAssist": 0.02}},
        ]
        models = absence_pilot._fit_models(train_rows, alpha=1.0)
        for model in models.values():
            self.assertIsNotNone(model)
            pred = absence_pilot._ridge_predict(model, [train_rows[0]])
            self.assertTrue(np.isfinite(pred[0]))

        def gate_record(index, base, candidate, role=2.0, *, strict=True):
            return {
                "contextKey": (f"g{index}", "T1"),
                "verifiedDnpConfirmedAll": strict,
                "metrics": {
                    "currentAbsenceBaseline": {
                        field: base for field in absence_pilot.METRIC_FIELDS},
                    "pooledAbsenceCandidate": {
                        field: candidate for field in absence_pilot.METRIC_FIELDS},
                    "roleAverageBaseline": {
                        field: role for field in absence_pilot.METRIC_FIELDS},
                },
            }

        def overall_report(candidate_crps=2.0, candidate_brier=0.10):
            return {"allPlayedWithPriorHistory": {"arms": {
                "currentAbsenceBaseline": {
                    "n": 10, "fptsCrps": 2.0, "meanStrictBeatBrier": 0.10},
                "pooledAbsenceCandidate": {
                    "n": 10, "fptsCrps": candidate_crps,
                    "meanStrictBeatBrier": candidate_brier},
            }}}

        insufficient = absence_pilot._decide_gate(
            [gate_record(i, 1.0, 0.5) for i in range(29)], overall_report())
        self.assertFalse(insufficient["passed"])
        self.assertEqual(insufficient["reason"], "INSUFFICIENT_HOLDOUT_SAMPLE")
        self.assertEqual(insufficient["holdoutVerifiedDnpConfirmedTeamGames"], 29)
        self.assertEqual(insufficient["holdoutDeltasCandidateMinusBaseline"], {})
        passed = absence_pilot._decide_gate(
            [gate_record(i, 1.0, 0.5, strict=(i < 5)) for i in range(30)],
            overall_report())
        self.assertTrue(passed["passed"])
        self.assertTrue(passed["candidateActive"])
        self.assertEqual(passed["promotedCandidate"], "pooledAbsenceCandidate")
        self.assertEqual(passed["reason"],
                         "CANDIDATE_PASSED_PREDECLARED_ABSENCE_GATE")
        self.assertEqual(passed["holdoutVerifiedDnpConfirmedTeamGames"], 30)
        self.assertEqual(passed["holdoutVerifiedDnpConfirmedAllHighUsageTeamGames"], 5)
        self.assertTrue(all(v == -0.5 for v in
                            passed["holdoutDeltasCandidateMinusBaseline"].values()))
        self.assertTrue(all(v == -1.5 for v in
                            passed["holdoutDeltasCandidateMinusRoleAverage"].values()))
        self.assertIn("True", passed["roleAverageGateDiagnostic"])
        self.assertFalse(passed["defaultModelChangedByReplay"])
        worse = absence_pilot._decide_gate(
            [gate_record(i, 1.0, 1.1) for i in range(30)], overall_report())
        self.assertFalse(worse["passed"])
        self.assertEqual(worse["reason"],
                         "CANDIDATE_DOES_NOT_STRICTLY_IMPROVE_ALL_PRIMARY_METRICS")
        overall_regression = absence_pilot._decide_gate(
            [gate_record(i, 1.0, 0.5) for i in range(30)],
            overall_report(candidate_crps=2.1))
        self.assertFalse(overall_regression["passed"])
        no_role_records = [gate_record(i, 1.0, 0.5) for i in range(30)]
        for record in no_role_records:
            record["metrics"]["roleAverageBaseline"] = None
        no_role = absence_pilot._decide_gate(no_role_records, overall_report())
        self.assertTrue(no_role["passed"])
        self.assertEqual(no_role["holdoutDeltasCandidateMinusRoleAverage"], {})
        self.assertIn("False", no_role["roleAverageGateDiagnostic"])


class Task8ShortGameExperimentTest(unittest.TestCase):
    def test_short_game_screen_pooled_fit_and_probability(self):
        prior = [make_row(i, day=f"2026-01-{i + 1:02d}", game=f"s{i}", team="T1",
                          minutes=30) for i in range(8)]
        target = make_row(10, day="2026-02-01", game="target", team="T1", minutes=18)
        result = short_game.screen_appearance(target, prior)
        self.assertTrue(result["eligible"])
        self.assertTrue(result["short"])  # 18 <= .6 * 30
        ordinary = make_row(11, day="2026-02-01", game="ordinary", team="T1", minutes=19)
        self.assertTrue(short_game.screen_appearance(ordinary, prior)["eligible"])
        self.assertFalse(short_game.screen_appearance(ordinary, prior)["short"])
        self.assertFalse(short_game.screen_appearance(target, prior[:7])["eligible"])
        low_median = [make_row(i, day=f"2026-01-{i + 1:02d}", game=f"l{i}", team="T1",
                               minutes=20) for i in range(8)]
        self.assertFalse(short_game.screen_appearance(target, low_median)["eligible"])
        # Older games outside the ten-game lookback do not determine the median.
        lookback = [make_row(i, day=f"2025-12-{i + 1:02d}", game=f"old{i}", team="T1",
                             minutes=36) for i in range(2)]
        lookback += [make_row(i, day=f"2026-01-{i + 1:02d}", game=f"new{i}", team="T1",
                              minutes=20) for i in range(10)]
        self.assertFalse(short_game.screen_appearance(target, lookback)["eligible"])

        p_none = short_game.short_probability(0, 0, 0.04)
        self.assertAlmostEqual(p_none, 0.04)
        p_high = short_game.short_probability(3, 10, 0.04)
        self.assertGreater(p_high, 0.04)
        self.assertLess(p_high, 0.30)
        self.assertAlmostEqual(
            p_high, (6 * 0.04 + 3) / (6 + 10), places=9)

        histories = {
            "p": [_filled_row(i, day=f"2026-01-{i * 2 + 1:02d}", game=f"p{i}",
                              player="p", team="T1", minutes=30) for i in range(8)],
        }
        histories["p"].append(_filled_row(20, day="2026-01-17", game="short",
                                          player="p", team="T1", minutes=10,
                                          fga=3, fgm=1, fg3a=1, fg3m=0, fta=0, ftm=0))
        histories["p"].append(_filled_row(21, day="2026-01-19", game="post",
                                          player="p", team="T1", minutes=30))
        pooled_before = short_game.fit_pooled_short(histories, "2026-01-17")
        self.assertEqual(pooled_before["shortAppearances"], 0)
        self.assertTrue(all(str(r["date"]) < "2026-01-17"
                            for r in pooled_before["shortPoolRows"]))
        pooled_after = short_game.fit_pooled_short(histories, "2026-01-20")
        self.assertEqual(pooled_after["shortAppearances"], 1)
        self.assertGreater(pooled_after["pooledShortRate"], 0.0)
        self.assertTrue(all(str(r["date"]) < "2026-01-20"
                            for r in pooled_after["shortPoolRows"]))
        self.assertEqual(len(pooled_after["shortPoolRows"]), 1)

        classified, short_keys = short_game.classify_prior_short_rows(
            histories["p"], "T1")
        self.assertEqual(short_keys, {("2026-01-17", "short")})
        self.assertEqual(sum(1 for x in classified if x["eligible"]), 2)

    def test_short_game_two_component_pregame_cap_and_gate(self):
        histories = {
            "p": [_filled_row(i, day=f"2026-01-{i * 2 + 1:02d}", game=f"p{i}",
                              player="p", team="T1", minutes=30) for i in range(8)],
            "q": [_filled_row(i, day=f"2026-01-{i * 2 + 2:02d}", game=f"q{i}",
                              player="q", team="T1", minutes=30) for i in range(9)],
        }
        histories["p"] += [
            _filled_row(20, day="2026-01-18", game="shortP", player="p",
                        team="T1", minutes=10, fga=3, fgm=1, fg3a=1, fg3m=0,
                        fta=0, ftm=0),
            _filled_row(21, day="2026-01-20", game="postP", player="p",
                        team="T1", minutes=30),
        ]
        histories["q"] += [
            _filled_row(30, day="2026-01-21", game="shortQ", player="q",
                        team="T1", minutes=10, fga=3, fgm=1, fg3a=1, fg3m=0,
                        fta=0, ftm=0),
        ]
        pooled = short_game.fit_pooled_short(histories, "2026-01-22")
        self.assertGreater(pooled["shortAppearances"], 0)
        target_day = date(2026, 2, 1)
        rows_before = histories["p"][:9]  # hide postP; include shortP
        base = make_profile(rows_before, "T1", target_day)
        ordinary = make_profile([r for r in rows_before if r["game"] != "shortP"],
                                "T1", target_day)
        self.assertIsNotNone(base)
        self.assertIsNotNone(ordinary)
        short_rows = [r for r in rows_before if r["game"] == "shortP"]
        short_profile = short_game.build_short_component_profile(
            ordinary, short_rows, pooled, target_day, "T1")
        self.assertIsNotNone(short_profile)
        np.testing.assert_allclose(short_profile["rates"], ordinary["rates"])
        np.testing.assert_allclose(short_profile["conversion"], ordinary["conversion"])
        self.assertAlmostEqual(float(short_profile["quarterWeights"].sum()), 1.0, places=9)
        self.assertEqual(short_profile["shortComponentMetadata"]["personalShortRows"], 1)
        self.assertEqual(short_profile["shortComponentMetadata"]["pooledShortRows"],
                         len(pooled["shortPoolRows"]))

        ordinary_only = short_game.mixture_lines(
            seed=1001, draws=100, p_short=0.0, ordinary_profile=ordinary,
            short_profile=short_profile)
        short_only = short_game.mixture_lines(
            seed=1001, draws=100, p_short=1.0, ordinary_profile=ordinary,
            short_profile=short_profile)
        mixed = short_game.mixture_lines(
            seed=1001, draws=200, p_short=0.5, ordinary_profile=ordinary,
            short_profile=short_profile)
        repeated = short_game.mixture_lines(
            seed=1001, draws=200, p_short=0.5, ordinary_profile=ordinary,
            short_profile=short_profile)
        self.assertEqual(len(ordinary_only), 100)
        self.assertEqual(len(short_only), 100)
        self.assertEqual([l["min"] for l in mixed], [l["min"] for l in repeated])
        mixed_minutes = [float(l["min"]) for l in mixed]
        self.assertTrue(any(m <= 15 for m in mixed_minutes))
        self.assertTrue(any(m >= 25 for m in mixed_minutes))
        self.assertTrue(all(float(l["min"]) <= 15 for l in short_only))

        cap_lines = short_game.apply_minutes_cap_to_lines(mixed[:40], 20.0)
        self.assertTrue(all(float(l["min"]) <= 20.0 for l in cap_lines))
        saw_unchanged = False
        saw_capped = False
        for original, capped in zip(mixed[:40], cap_lines):
            if float(original["min"]) <= 20.0:
                saw_unchanged = True
                self.assertEqual(capped, original)
            else:
                saw_capped = True
                self.assertEqual(capped["min"], 20.0)
                self.assertLessEqual(capped["fga"], original["fga"])
                self.assertEqual(capped["pts"],
                                 2 * (capped["fgm"] - capped["fg3m"])
                                 + 3 * capped["fg3m"] + capped["ftm"])
        self.assertTrue(saw_unchanged)
        self.assertTrue(saw_capped)

        # Target outcome does not enter its own pregame probability/classification.
        case_a = histories["p"][:9] + [_filled_row(40, day="2026-02-02",
                                                   game="ta", player="p", team="T1",
                                                   minutes=10)]
        case_b = copy.deepcopy(case_a)
        case_b[-1] = _filled_row(40, day="2026-02-02", game="tb", player="p",
                                 team="T1", minutes=30)
        pool_fixed = short_game.fit_pooled_short({"p": histories["p"]}, "2026-01-25")
        cases_a = short_game._select_cases({"p": case_a}, "2026-02-02", "2026-02-02")
        cases_b = short_game._select_cases({"p": case_b}, "2026-02-02", "2026-02-02")
        self.assertEqual(len(cases_a), 1)
        self.assertEqual(len(cases_b), 1)
        self.assertEqual(cases_a[0]["priorShort"], cases_b[0]["priorShort"])
        self.assertEqual(cases_a[0]["priorEligible"], cases_b[0]["priorEligible"])
        self.assertNotEqual(cases_a[0]["actualShort"], cases_b[0]["actualShort"])
        for case in (cases_a[0], cases_b[0]):
            self.assertTrue(all(str(r["date"]) < "2026-02-02"
                                for r in case["rowsBefore"]))
        self.assertGreaterEqual(pool_fixed["eligibleAppearances"], 1)

        # Gate decisions: insufficient sample, passing candidate, and tie.
        base_metrics = {
            "n": 250, "minutesMedianMae": 3.0, "fptsCrps": 3.2,
            "meanStrictBeatBrier": 0.12, "fptsP10Pinball": 1.0,
            "minutesP10Pinball": 0.8,
        }
        improved = {**base_metrics, "minutesMedianMae": 3.02, "fptsCrps": 3.1,
                    "meanStrictBeatBrier": 0.11, "fptsP10Pinball": 0.9,
                    "minutesP10Pinball": 0.7}
        holdout = {
            "sample": {"eligible": 250, "short": 30},
            "all": {"models": {"current": base_metrics,
                               "twoComponent": improved}},
        }
        decision = short_game.gate_decision(holdout)
        self.assertTrue(decision["passed"])
        tie = copy.deepcopy(holdout)
        tie["all"]["models"]["twoComponent"]["fptsCrps"] = 3.2
        self.assertFalse(short_game.gate_decision(tie)["passed"])
        small = copy.deepcopy(holdout)
        small["sample"] = {"eligible": 100, "short": 10}
        decision_small = short_game.gate_decision(small)
        self.assertFalse(decision_small["passed"])
        self.assertEqual(decision_small["reason"], "INSUFFICIENT_HOLDOUT_SAMPLE")
        # A tie in any required primary metric fails.
        mixed_arm = copy.deepcopy(holdout)
        mixed_arm["all"]["models"]["twoComponent"]["minutesP10Pinball"] = 0.8
        self.assertFalse(short_game.gate_decision(mixed_arm)["passed"])






class Task6ServiceHistoryTest(unittest.TestCase):
    def test_player_history_schedule_restrictions_role_comparison_and_revisions(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "task6.db")
            try:
                pid = "1627750"
                team_id = "1610612743"
                dates = [
                    "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04",
                    "2026-12-05", "2026-12-07", "2026-12-08", "2026-12-09",
                    "2026-12-10", "2026-12-11", "2026-12-14", "2026-12-17",
                ]
                rows = []
                for index, day in enumerate(dates):
                    game_id = ("0022600901" if index == 10 else
                               "0022600902" if index == 11 else f"hist-{index}")
                    row = make_row(index, day=day, game=game_id, player=pid,
                                   team=team_id, opponent="1610612747", minutes=30.0,
                                   starter=True)
                    from .test_projections import consistent_shooting_counts
                    pts = {"2026-12-14": 22, "2026-12-17": 40}.get(day, 10 + index)
                    fgm, fga, fg3m, fg3a, ftm, fta = consistent_shooting_counts(
                        pts, fgm=row["fgm"], fg3m=row["fg3m"], ftm=row["ftm"],
                        fga=row["fga"], fg3a=row["fg3a"], fta=row["fta"])
                    row.update(pts=pts, fgm=fgm, fga=fga, fg3m=fg3m,
                               fg3a=fg3a, ftm=ftm, fta=fta)
                    fill_quarter_counts(row)
                    rows.append(row)
                service._save_appearances(db, rows, "2026-12-16T00:00:00+00:00")
                db.commit()
                add_role_event(
                    db, player=pid, event_type="minutes_cap",
                    effective_date="2026-12-17",
                    known_from="2026-12-16T12:00:00+00:00", end_date="2026-12-17",
                    note="documented cap")
                draws_a = [round(18 + i * .05, 2) for i in range(320)]
                draws_b = [round(20 + i * .05, 2) for i in range(320)]
                snapshot = {
                    "schemaVersion": 1, "modelVersion": "quarter-role-closing-6",
                    "scoringVersion": "s1", "issuedAt": "2026-12-19T10:27:02+00:00",
                    "dataThrough": "2026-12-17", "leagueId": "1", "leagueName": "L",
                    "rosterId": "7", "username": "u", "currentWeek": 10,
                    "sources": {}, "state": "complete", "validation": None,
                    "scoringWeights": {"pts": 1.0},
                    "scheduleWeeksByDate": {
                        "2026-12-07": 8, "2026-12-08": 8, "2026-12-09": 8,
                        "2026-12-10": 8, "2026-12-11": 8,
                        "2026-12-14": 9, "2026-12-15": 9, "2026-12-17": 9,
                    },
                    "people": {pid: {"id": pid, "name": "Test Player", "team": "DEN",
                                     "nbaTeamId": team_id}},
                    "forecasts": {pid: [
                        {"gameId": "0022600901", "date": "2026-12-15", "week": 9,
                         "tipoff": "2026-12-15T00:00:00+00:00",
                         "forecastBasis": "assumes_playing", "_draws": draws_a,
                         "projectedFpts": {"p10": 18, "p25": 19, "p50": 20,
                                           "p75": 21, "p90": 22}},
                        {"gameId": "0022600902", "date": "2026-12-18", "week": 9,
                         "tipoff": "2026-12-18T02:00:00+00:00",
                         "forecastBasis": "assumes_playing", "_draws": draws_b,
                         "projectedFpts": {"p10": 20, "p25": 21, "p50": 22,
                                           "p75": 23, "p90": 24}},
                    ]},
                    "results": {}, "forms": {},
                    "roster": [{"playerId": pid, "sleeperId": "1", "name": "Test Player"}],
                }
                fixture = Path(__file__).parent / "fixtures" / "task6" / "schedule.json"
                result = service.player_history(
                    db, snapshot, pid, 10, "appearances", schedule=fixture)
                self.assertEqual(result["player"]["id"], pid)
                self.assertEqual(result["issuedAt"], "2026-12-19T10:27:02+00:00")
                highs = result["weeklyHighs"]
                # The five early-December rows fall into the default Monday
                # week bucket, followed by week 8 (five games) and week 9
                # (two games, one excluded by a documented restriction).
                self.assertEqual(highs["median"], 19.0)
                self.assertEqual(highs["medianTwoPlus"], 16.5)
                self.assertEqual(highs["weeks"], 3)
                self.assertEqual(highs["tentativeWeeks"], 1)
                self.assertEqual(highs["twoPlusWeeks"], 2)
                self.assertEqual(highs["byQualifyingGames"]["one"],
                                 {"median": 22.0, "weeks": 1})
                self.assertEqual(highs["byQualifyingGames"]["two"],
                                 {"median": None, "weeks": 0})
                self.assertEqual(highs["byQualifyingGames"]["threePlus"],
                                 {"median": 16.5, "weeks": 2})
                self.assertEqual(highs["restrictionExclusions"], 1)
                self.assertTrue(highs["scheduleCoverage"]["available"])
                by_week = {row["week"]: row for row in highs["highs"]}
                self.assertEqual(by_week["9"]["scheduledGames"], 2)
                self.assertTrue(by_week["9"]["scheduleVerified"])
                self.assertEqual(by_week["9"]["playedGames"], 2)
                self.assertEqual(by_week["9"]["qualifyingGames"], 1)
                self.assertEqual(by_week["9"]["high"], 22.0)
                self.assertEqual(by_week["8"]["playedGames"], 5)
                self.assertEqual(by_week["8"]["high"], 19.0)
                self.assertIsNone(by_week["8"]["scheduledGames"])
                self.assertEqual(by_week["2026-11-30"]["high"], 14.0)
                self.assertEqual(result["summary"]["restrictedAppearances"], 1)
                restricted_game = next(row for row in result["games"]
                                       if row["date"] == "2026-12-17")
                self.assertTrue(restricted_game["minutesRestricted"])
                self.assertEqual(restricted_game["restriction"]["types"], ["minutes_cap"])

                role = result["roleComparison"]
                self.assertEqual(role["recent"]["playedGames"], 8)
                self.assertEqual(role["prior"]["playedGames"], 4)
                self.assertEqual(role["totalPlayedGames"], 12)
                self.assertLess(role["prior"]["to"], role["recent"]["from"])
                self.assertEqual(role["recent"]["restrictedGames"], 1)
                self.assertEqual(role["recent"]["restrictionTypes"], {"minutes_cap": 1})
                self.assertEqual(role["prior"]["coverageStatus"], "partial")
                self.assertIn("FEWER_THAN_TARGET_PLAYED_GAMES",
                              role["prior"]["missingCoverage"])
                pooled = role["pooledPrior"]
                self.assertTrue(pooled["available"])
                self.assertEqual(pooled["priorSource"], "league")
                self.assertEqual(pooled["cohortFallbackReason"],
                                 "FEWER_THAN_8_PRIOR_PLAYED_GAMES")
                self.assertEqual(pooled["observedGamesForCohort"], 4)
                self.assertIn("fga2", pooled["rates"])
                observed = role["observedVersusPooled"]["recent"]
                self.assertEqual(observed["observedGames"], 8)
                self.assertAlmostEqual(observed["observedRateShare"]
                                       + observed["pooledRateShare"], 1.0, places=4)

                # The saved catalog is used when present; legacy snapshots
                # reconstruct the same read-only pre-cutoff catalog.
                saved_priors = {
                    "version": "saved-priors-test", "through": "2026-12-16",
                    "featureMean": [0.0] * 5, "featureScale": [1.0] * 5,
                    "cohorts": [],
                    "league": {
                        "rates": {"fga2": 0.21, "fga3": 0.1, "fta": 0.15,
                                  "ast": 0.12, "oreb": 0.04, "dreb": 0.13,
                                  "stl": 0.02, "blk": 0.01, "tov": 0.03,
                                  "pf": 0.05, "tf": 0.0, "ff": 0.0},
                        "conversion": {"fg2": 0.5, "fg3": 0.35, "ft": 0.78},
                    },
                }
                saved_result = service.player_history(
                    db, dict(snapshot, rolePriors=saved_priors), pid, 10, "appearances")
                self.assertEqual(saved_result["roleComparison"]["pooledPrior"]["version"],
                                 "saved-priors-test")
                self.assertEqual(saved_result["roleComparison"]["pooledPrior"]["through"],
                                 "2026-12-16")
                self.assertAlmostEqual(
                    saved_result["roleComparison"]["pooledPrior"]["rates"]["fga2"], 0.21)

                view = player_view(snapshot, pid, threshold=22)
                self.assertIn("lockInComparisons", view)
                comparison = view["lockInComparisons"][0]
                self.assertEqual(comparison["dependence"], "independent_played_game_draws")
                self.assertEqual(comparison["pathModelVersion"],
                                 weekly.INDEPENDENT_PATH_VERSION)
                self.assertEqual(set(comparison["weeklyBestIfPlays"]),
                                 {"p10", "p25", "p50", "p75", "p90"})
                self.assertEqual(comparison["selectedGameIds"],
                                 ["0022600901", "0022600902"])
                shared_view = service.player_view(snapshot, pid, threshold=22,
                                                  path_model="shared_role")
                shared_comparison = shared_view["lockInComparisons"][0]
                self.assertEqual(shared_comparison["dependence"],
                                 "shared_role_weekly_paths")
                self.assertEqual(shared_comparison["pathModelVersion"],
                                 weekly.SHARED_ROLE_PATH_VERSION)
                single_view = service.player_view(
                    snapshot, pid, threshold=22, week=9,
                    selected_ids=["0022600901"])
                single = single_view["lockInComparisons"][0]
                self.assertEqual(single["selectedGameIds"], ["0022600901"])
                self.assertEqual(single["weeklyBestIfPlays"], weekly.quantiles(draws_a))
                self.assertAlmostEqual(
                    single["pBeatsScoreIfPlaysSelectedGames"],
                    round(float(np.mean(np.asarray(draws_a) > 22)), 5))

                # A later correction is withheld from the earlier snapshot and
                # visible to the later snapshot revision.
                base_row = next(row for row in rows if row["date"] == "2026-12-14")
                from .test_projections import consistent_shooting_counts
                fgm, fga, fg3m, fg3a, ftm, fta = consistent_shooting_counts(
                    60, fgm=base_row["fgm"], fg3m=base_row["fg3m"],
                    ftm=base_row["ftm"], fga=base_row["fga"],
                    fg3a=base_row["fg3a"], fta=base_row["fta"])
                corrected = dict(base_row, pts=60, fgm=fgm, fga=fga,
                                 fg3m=fg3m, fg3a=fg3a, ftm=ftm, fta=fta)
                fill_quarter_counts(corrected)
                service._save_appearances(db, [corrected], "2026-12-20T12:00:00+00:00")
                db.commit()
                old_again = service.player_history(db, snapshot, pid, 10, "appearances")
                self.assertEqual(
                    next(row for row in old_again["weeklyHighs"]["highs"]
                         if row["week"] == "9")["high"], 22.0)
                later = dict(snapshot, issuedAt="2026-12-20T13:00:00+00:00",
                             dataThrough="2026-12-20")
                later_result = service.player_history(db, later, pid, 10, "appearances")
                self.assertEqual(
                    next(row for row in later_result["weeklyHighs"]["highs"]
                         if row["week"] == "9")["high"], 60.0)
            finally:
                db.close()



class ClosingBackfillTest(unittest.TestCase):
    @staticmethod
    def _event(game, period, time, home, away, *, action="period", action_id=1,
               action_number=1, person=None, result=None, shot_value=None, pts=0,
               description="", matches=True, home_team="1", away_team="2"):
        return {
            "game_id": game, "action_id": action_id, "action_number": action_number,
            "period": period, "time": time, "home_score": home, "away_score": away,
            "action_type": action, "sub_type": None, "shot_result": result,
            "shot_value": shot_value, "pts": pts, "person_id": person,
            "description": description, "matches_box_score": matches,
            "home_team_id": home_team, "away_team_id": away_team,
        }

    @staticmethod
    def _row(game, player, minutes, attempts=None, makes=None, *, date_value="2026-01-01"):
        quarter = [{"seconds": 720.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}
                   for _ in range(4)]
        quarter[3]["attempts"] = list(attempts or [0, 0, 0])
        quarter[3]["makes"] = list(makes or [0, 0, 0])
        return {"game": game, "player": player, "date": date_value, "min": minutes,
                "team": "1", "opponent": "2", "quarter": quarter}

    def test_closing_window_boundaries_never_closes_and_fractional_clock(self):
        acc = closing.ClosingAccumulator()
        game = "g-boundary"
        events = [
            self._event(game, 4, 2580.0, 50, 48, action="period", action_id=1),
            self._event(game, 4, 2600.0, 52, 48, action="Made Shot", action_id=2,
                        person="enter", result="Made", shot_value=2, pts=2),
            self._event(game, 4, 2879.5, 52, 48, action="Missed Shot", action_id=3,
                        person="frac", result="Missed", shot_value=3, pts=0),
            self._event(game, 4, 2880.0, 52, 48, action="Free Throw", action_id=4,
                        person="enter", result="Missed", shot_value=None, pts=0),
        ]
        for event in events:
            acc.add(event)
        enter_row = self._row(game, "enter", 5.0, [1, 0, 1], [1, 0, 0])
        entered = acc.feature(enter_row, [(2580.0, 2880.0, True)])
        self.assertIsNotNone(entered)
        self.assertTrue(entered["close"])
        self.assertEqual(entered["marginAtWindowStart"], 2)
        self.assertAlmostEqual(entered["minutes"], 5.0)
        self.assertEqual((entered["fga"], entered["fta"], entered["pts"]), (1, 1, 2))
        self.assertEqual(entered["featureVersion"], closing.CLOSING_FEATURE_VERSION)

        # Exiting exactly at 5:00 leaves zero closing minutes but a complete
        # game still has a reconciled zero-minute feature, not missing coverage.
        bench_row = self._row(game, "bench", 43.0)
        benched = acc.feature(bench_row, [(0.0, 2580.0, True)])
        self.assertIsNotNone(benched)
        self.assertEqual(benched["minutes"], 0)
        self.assertEqual((benched["fga"], benched["fta"], benched["pts"]), (0, 0, 0))

        # A zero-length stint at the Q4 buzzer also has zero closing exposure.
        end_row = self._row(game, "q4end", 100.0 / 60.0)
        ended = acc.feature(end_row, [(0.0, 100.0, True), (2880.0, 2880.0, True)])
        self.assertIsNotNone(ended)
        self.assertEqual(ended["minutes"], 0)
        self.assertEqual((ended["fga"], ended["fta"], ended["pts"]), (0, 0, 0))

        frac_row = self._row(game, "frac", 299.5 / 60.0, [0, 1, 0], [0, 0, 0])
        fractional = acc.feature(frac_row, [(2580.25, 2879.75, True)])
        self.assertIsNotNone(fractional)
        self.assertAlmostEqual(fractional["minutes"], round(299.5 / 60.0, 4))
        self.assertEqual((fractional["fg3a"], fractional["fg3m"]), (1, 0))

        evidence = acc.evidence(game, date="2026-01-01",
                                observed_at="2026-01-01T12:00:00+00:00")
        self.assertEqual(evidence["status"], "reconciled")
        self.assertTrue(evidence["close"])
        self.assertEqual(evidence["closingPlayers"], 4)
        self.assertEqual(evidence["zeroMinutePlayers"], 2)
        self.assertEqual(evidence["marginAtWindowStart"], 2)
        coverage = closing.coverage_summary([evidence])
        self.assertEqual(coverage["reconciledGames"], 1)
        self.assertEqual(coverage["zeroMinuteRows"], 2)
        self.assertTrue(coverage["complete"])

        # Stint validation reasons and non-mutating rejection.
        self.assertEqual(closing.validate_stints([], 0)[1], "missing_rotation_stints")
        self.assertEqual(closing.validate_stints([(0, 100, False)], 0)[1],
                         "rotation_not_box_reconciled")
        self.assertEqual(closing.validate_stints([(0, 100, True), (50, 150, True)], 0)[1],
                         "overlapping_stints")
        self.assertEqual(closing.validate_stints([(0, 100, True)], 5)[1],
                         "stint_duration_mismatch")
        self.assertEqual(closing.validate_stints([(100, 50, True)], 0)[1],
                         "invalid_stint_bounds")
        self.assertEqual(closing.validate_stints([(None, 100, True)], 0)[1],
                         "missing_stint_bounds")
        bad_row = self._row(game, "bad", 48.0)
        before = copy.deepcopy(bad_row)
        self.assertIsNone(acc.feature(bad_row, [(0, 2880, True), (100, 200, True)]))
        self.assertEqual(bad_row, before)
        self.assertEqual(acc.rejection_reason(game, "bad"), "overlapping_stints")

    def test_closing_margin_is_reconstructed_at_window_start(self):
        # Close at 5:00 (90-88) becomes a 13-point final margin (105-92).
        close = closing.ClosingAccumulator()
        game = "g-close-run"
        close.add(self._event(game, 4, 2580.0, 90, 88, action="period", action_id=1))
        close.add(self._event(game, 4, 2600.0, 93, 88, action="Made Shot", action_id=2,
                              person="p1", result="Made", shot_value=3, pts=3))
        home, away = 93, 88
        action_id = 3
        for i in range(6):
            home += 2
            close.add(self._event(game, 4, 2610.0 + i, home, away, action="Made Shot",
                                  action_id=action_id, person="p2", result="Made",
                                  shot_value=2, pts=2))
            action_id += 1
        for i in range(1):
            away += 2
            close.add(self._event(game, 4, 2700.0 + i, home, away, action="Made Shot",
                                  action_id=action_id, person="p3", result="Made",
                                  shot_value=2, pts=2))
        row = self._row(game, "p1", 48.0, [0, 1, 0], [0, 1, 0])
        feature = close.feature(row, [(0, 2880, True)])
        self.assertIsNotNone(feature)
        self.assertTrue(feature["close"])
        self.assertEqual(feature["marginAtWindowStart"], 2)
        self.assertEqual((feature["homeScoreAtWindowStart"],
                          feature["awayScoreAtWindowStart"]), (90, 88))
        self.assertGreater(abs(home - away), closing.CLOSE_MARGIN)

        # Trailing 100-80 at 5:00 becomes a close final (100-102), and must
        # remain lopsided because only the start-of-window margin is used.
        lopsided = closing.ClosingAccumulator()
        game2 = "g-lop-run"
        lopsided.add(self._event(game2, 4, 2580.0, 100, 80, action="period",
                                 action_id=1))
        away = 80
        for i in range(7):
            away += 3
            lopsided.add(self._event(game2, 4, 2600.0 + i, 100, away,
                                     action="Made Shot", action_id=2 + i,
                                     person="p1", result="Made", shot_value=3, pts=3))
        row2 = self._row(game2, "p1", 48.0, [0, 7, 0], [0, 7, 0])
        feature2 = lopsided.feature(row2, [(0, 2880, True)])
        self.assertIsNotNone(feature2)
        self.assertFalse(feature2["close"])
        self.assertEqual(feature2["marginAtWindowStart"], 20)
        self.assertEqual(feature2["branch"], "lopsided")
        self.assertLessEqual(abs(100 - away), closing.CLOSE_MARGIN)

        # A Q4 shot stamped at exactly 2580 must not move the start score,
        # while it still counts inside the closing window.
        edge = closing.ClosingAccumulator()
        edge.add(self._event("g-edge", 4, 2580.0, 90, 88, action="period",
                             action_id=1))
        edge.add(self._event("g-edge", 4, 2580.0, 92, 88, action="Made Shot",
                             action_id=2, person="p1", result="Made",
                             shot_value=2, pts=2))
        edge_feature = edge.feature(
            self._row("g-edge", "p1", 48.0, [1, 0, 0], [1, 0, 0]),
            [(0, 2880, True)])
        self.assertIsNotNone(edge_feature)
        self.assertEqual((edge_feature["homeScoreAtWindowStart"],
                          edge_feature["awayScoreAtWindowStart"]), (90, 88))
        self.assertEqual(edge_feature["marginAtWindowStart"], 2)
        self.assertEqual((edge_feature["fga"], edge_feature["pts"]), (1, 2))

    def test_closing_overtime_periods_are_kept_separate(self):
        acc = closing.ClosingAccumulator()
        game = "g-multi-ot"
        acc.add(self._event(game, 4, 2580.0, 90, 88, action="period", action_id=1))
        acc.add(self._event(game, 4, 2600.0, 92, 88, action="Made Shot", action_id=2,
                            person="p1", result="Made", shot_value=2, pts=2))
        acc.add(self._event(game, 5, 2920.0, 95, 88, action="Made Shot", action_id=3,
                            person="p1", result="Made", shot_value=3, pts=3))
        acc.add(self._event(game, 6, 3200.0, 97, 88, action="Made Shot", action_id=4,
                            person="p1", result="Made", shot_value=2, pts=2))
        row = self._row(game, "p1", 58.0, [1, 0, 0], [1, 0, 0])
        feature = acc.feature(row, [(0, 2880, True), (2880, 3480, True)])
        self.assertIsNotNone(feature)
        self.assertTrue(feature["overtime"])
        self.assertEqual(feature["overtimePeriods"], [5, 6])
        self.assertEqual(feature["periods"], 6)
        # Overtime shots do not enter the closing Q4 feature.
        self.assertAlmostEqual(feature["minutes"], 5.0)
        self.assertEqual((feature["fga"], feature["fg3a"], feature["pts"]), (1, 0, 2))
        evidence = acc.evidence(game, date="2026-01-01")
        self.assertTrue(evidence["overtime"])
        self.assertEqual(evidence["overtimePeriods"], [5, 6])
        coverage = closing.coverage_summary([evidence])
        self.assertEqual(coverage["overtimeGames"], 1)
        self.assertEqual(coverage["overtimePeriods"], {"2": 1})

    def test_closing_rejects_bad_scores_makes_order_and_duplicates(self):
        def timeline_for(events, game="g-bad"):
            acc = closing.ClosingAccumulator()
            for index, event in enumerate(events, start=1):
                event = dict(event)
                event["game_id"] = game
                if event.get("action_id") is None:
                    event["action_id"] = index
                acc.add(event)
            return acc

        base = self._event("g", 4, 2580.0, 90, 88, action="period", action_id=None)
        # Incorrect score delta for a made three.
        bad_delta = timeline_for([
            base,
            {**base, "time": 2600.0, "home_score": 92, "action_type": "Made Shot",
             "person_id": "p1", "shot_result": "Made", "shot_value": 3, "pts": 3},
        ])
        row = self._row("g-bad", "p1", 48.0, [0, 1, 0], [0, 1, 0])
        self.assertIsNone(bad_delta.feature(row, [(0, 2880, True)]))
        evidence = bad_delta.evidence("g-bad", date="2026-01-01")
        self.assertEqual(evidence["status"], "rejected")
        self.assertIn("score_delta_mismatch", evidence["gameReasons"])
        self.assertEqual(bad_delta.rejection_reason("g-bad", "p1"), "score_delta_mismatch")

        # Incorrect points metadata and inconsistent make result.
        bad_points = timeline_for([
            base,
            {**base, "time": 2600.0, "home_score": 92, "action_type": "Made Shot",
             "person_id": "p1", "shot_result": "Made", "shot_value": 2, "pts": 3},
        ])
        self.assertIsNone(bad_points.feature(self._row("g-bad", "p1", 48.0, [1, 0, 0], [1, 0, 0]),
                                             [(0, 2880, True)]))
        self.assertEqual(bad_points.rejection_reason("g-bad", "p1"), "made_points_mismatch")

        bad_result = timeline_for([
            base,
            {**base, "time": 2600.0, "home_score": 90, "action_type": "Made Shot",
             "person_id": "p1", "shot_result": "Missed", "shot_value": 2, "pts": 0},
        ])
        self.assertIsNone(bad_result.feature(self._row("g-bad", "p1", 48.0), [(0, 2880, True)]))
        self.assertEqual(bad_result.rejection_reason("g-bad", "p1"), "make_result_mismatch")

        # Duplicate action id.
        shot = {**base, "time": 2600.0, "home_score": 92, "action_type": "Made Shot",
                "person_id": "p1", "shot_result": "Made", "shot_value": 2, "pts": 2}
        duplicate = timeline_for([
            base, {**shot, "action_id": 5}, {**shot, "action_id": 5},
        ])
        self.assertIn("duplicate_events", duplicate._game_reasons(duplicate.games["g-bad"]))
        self.assertIsNone(duplicate.feature(self._row("g-bad", "p1", 48.0, [1, 0, 0], [1, 0, 0]),
                                            [(0, 2880, True)]))

        # Out-of-order timestamps.
        out_of_order = timeline_for([
            base, shot,
            {**base, "time": 2500.0, "action_type": "Foul", "action_id": 3},
        ])
        self.assertIn("out_of_order_events", out_of_order._game_reasons(out_of_order.games["g-bad"]))
        self.assertIsNone(out_of_order.feature(self._row("g-bad", "p1", 48.0, [1, 0, 0], [1, 0, 0]),
                                               [(0, 2880, True)]))

        # Missing score, player and window-start events.
        missing_score = timeline_for([
            base,
            {**base, "time": 2600.0, "home_score": None, "action_type": "Made Shot",
             "person_id": "p1", "shot_result": "Made", "shot_value": 2, "pts": 2},
        ])
        self.assertIn("missing_score", missing_score._game_reasons(missing_score.games["g-bad"]))
        missing_player = timeline_for([
            base,
            {**base, "time": 2600.0, "home_score": 92, "action_type": "Made Shot",
             "person_id": None, "shot_result": "Made", "shot_value": 2, "pts": 2},
        ])
        self.assertIn("missing_player_on_shot",
                      missing_player._game_reasons(missing_player.games["g-bad"]))
        team_mismatch = timeline_for([
            base,
            {**base, "time": 2600.0, "home_score": 92, "action_type": "Made Shot",
             "person_id": "p1", "shot_result": "Made", "shot_value": 2, "pts": 2,
             "home_team_id": "9"},
        ])
        self.assertIn("event_team_mismatch",
                      team_mismatch._game_reasons(team_mismatch.games["g-bad"]))
        self.assertIsNone(team_mismatch.feature(
            self._row("g-bad", "p1", 48.0, [1, 0, 0], [1, 0, 0]), [(0, 2880, True)]))
        bad_miss_points = timeline_for([
            base,
            {**base, "time": 2600.0, "home_score": 90, "action_type": "Missed Shot",
             "person_id": "p1", "shot_result": "Missed", "shot_value": 3, "pts": 2},
        ])
        self.assertIsNone(bad_miss_points.feature(
            self._row("g-bad", "p1", 48.0), [(0, 2880, True)]))
        self.assertEqual(bad_miss_points.rejection_reason("g-bad", "p1"), "points_mismatch")
        incomplete = timeline_for([{**base, "time": 2700.0}])
        self.assertEqual(incomplete.evidence("g-bad")["status"], "incomplete")
        unreconciled = timeline_for([{**base, "matches_box_score": None}])
        self.assertEqual(unreconciled.evidence("g-bad")["status"], "rejected")
        self.assertIsNone(unreconciled.timeline("g-bad"))

        # Closing counts cannot exceed the verified Q4 totals.
        good = timeline_for([
            base,
            {**base, "time": 2600.0, "home_score": 92, "action_type": "Made Shot",
             "person_id": "p1", "shot_result": "Made", "shot_value": 2, "pts": 2},
        ])
        self.assertIsNone(good.feature(self._row("g-bad", "p1", 48.0, [0, 0, 0]),
                                       [(0, 2880, True)]))
        self.assertEqual(good.rejection_reason("g-bad", "p1"), "closing_attempts_exceed_q4")
        exceed_makes = timeline_for([
            base,
            {**base, "time": 2600.0, "home_score": 92, "action_type": "Made Shot",
             "person_id": "p1", "shot_result": "Made", "shot_value": 2, "pts": 2},
        ])
        self.assertIsNone(exceed_makes.feature(
            self._row("g-bad", "p1", 48.0, [1, 0, 0], [0, 0, 0]), [(0, 2880, True)]))
        self.assertEqual(exceed_makes.rejection_reason("g-bad", "p1"),
                         "closing_makes_exceed_q4")
        # Missing game evidence is explicitly incomplete, never reconciled.
        empty = closing.ClosingAccumulator().evidence("g-missing")
        self.assertEqual(empty["status"], "incomplete")
        self.assertEqual(empty["reason"], "missing_events")

    def _write_archive(self, directory, season, game_id, day, *, home_score=2,
                       rotations=None, team_logs=True, complete_team=True):
        from fantasy_projections import sources as archive_sources
        directory.mkdir(parents=True, exist_ok=True)
        date_value = date.fromisoformat(day)
        box = {
            "tov": 0, "pts": 2, "fgm": 1, "fga": 1, "fg3m": 0, "fg3a": 0,
            "ftm": 0, "fta": 0, "oreb": 1, "dreb": 0, "ast": 0, "stl": 0,
            "blk": 0, "pf": 0,
        }
        zero_box = {key: 0 for key in box}
        player_rows = [
            {"game_id": game_id, "player_id": "p1", "team_id": "1",
             "game_date": date_value, "opp_team_id": "2", "min": 48.0, **box},
            {"game_id": game_id, "player_id": "p2", "team_id": "2",
             "game_date": date_value, "opp_team_id": "1", "min": 43.0,
             **zero_box},
        ]
        # D31 physically plausible participation: complete regulation box
        # (5+ played players and 240 team minutes per side).  The direct
        # closing-mechanic diagnostics pass complete_team=False to keep their
        # two-player closing evidence counts unchanged.
        if complete_team:
            for index in range(1, 5):
                player_rows.append({
                    "game_id": game_id, "player_id": f"home_fill_{index}",
                    "team_id": "1", "game_date": date_value,
                    "opp_team_id": "2", "min": 48.0, **zero_box})
            for index in range(1, 5):
                player_rows.append({
                    "game_id": game_id, "player_id": f"away_fill_{index}",
                    "team_id": "2", "game_date": date_value,
                    "opp_team_id": "1", "min": 48.0, **zero_box})
            player_rows.append({
                "game_id": game_id, "player_id": "away_fill_5", "team_id": "2",
                "game_date": date_value, "opp_team_id": "1", "min": 5.0,
                **zero_box})
        pq.write_table(pa.Table.from_pylist(player_rows),
                       directory / f"fantasy-player_game_logs-{season}.parquet")
        common = {"game_id": game_id, "home_team_id": "1", "away_team_id": "2",
                  "matches_box_score": True, "description": "", "sub_type": None,
                  "is_field_goal": False, "shot_value": None, "person_id": None,
                  "shot_result": None, "pts": 0}
        events = [
            {**common, "action_id": 1, "action_number": 1, "period": 1, "time": 0.0,
             "home_score": 0, "away_score": 0, "action_type": "period"},
            {**common, "action_id": 2, "action_number": 2, "period": 1, "time": 10.0,
             "home_score": 0, "away_score": 0, "action_type": "Rebound",
             "person_id": "p1", "description": "REBOUND (Off:1 Def:0)"},
            {**common, "action_id": 3, "action_number": 3, "period": 2, "time": 720.0,
             "home_score": 0, "away_score": 0, "action_type": "period"},
            {**common, "action_id": 4, "action_number": 4, "period": 3, "time": 1440.0,
             "home_score": 0, "away_score": 0, "action_type": "period"},
            {**common, "action_id": 5, "action_number": 5, "period": 4, "time": 2160.0,
             "home_score": 0, "away_score": 0, "action_type": "period"},
            {**common, "action_id": 6, "action_number": 6, "period": 4, "time": 2600.0,
             "home_score": home_score, "away_score": 0, "action_type": "Made Shot",
             "person_id": "p1", "shot_result": "Made", "shot_value": 2, "pts": 2,
             "is_field_goal": True},
            {**common, "action_id": 7, "action_number": 7, "period": 4, "time": 2880.0,
             "home_score": home_score, "away_score": 0, "action_type": "period"},
        ]
        pq.write_table(pa.Table.from_pylist(events),
                       directory / f"fantasy-game_events-{season}.parquet")
        if rotations is None:
            rotations = {
                "p1": [(0.0, 2880.0, True)],
                "p2": [(0.0, 2580.0, True)],
            }
        rotation_rows = [
            {"game_id": game_id, "player_id": pid, "in_time": start,
             "out_time": end, "matches_box_score": ok}
            for pid, values in rotations.items() for start, end, ok in values
        ]
        if complete_team:
            for index in range(1, 5):
                rotation_rows.append({
                    "game_id": game_id, "player_id": f"home_fill_{index}",
                    "in_time": 0.0, "out_time": 2880.0,
                    "matches_box_score": True})
            for index in range(1, 5):
                rotation_rows.append({
                    "game_id": game_id, "player_id": f"away_fill_{index}",
                    "in_time": 0.0, "out_time": 2880.0,
                    "matches_box_score": True})
            rotation_rows.append({
                "game_id": game_id, "player_id": "away_fill_5",
                "in_time": 0.0, "out_time": 300.0,
                "matches_box_score": True})
        pq.write_table(pa.Table.from_pylist(rotation_rows),
                       directory / f"fantasy-game_rotations-{season}.parquet")
        if team_logs:
            team_rows = []
            for team, opponent, off, dfn in (("1", "2", 110.0, 108.0),
                                             ("2", "1", 108.0, 110.0)):
                team_rows.append({
                    "game_id": game_id, "team_id": team, "opp_team_id": opponent,
                    "game_date": date_value, "pace": 100.0, "off_rating": off,
                    "def_rating": dfn, "poss": 100.0, "fga": 45.0, "fgm": 20.0,
                    "fta": 10.0, "tov": 12.0,
                })
            pq.write_table(pa.Table.from_pylist(team_rows),
                           directory / f"fantasy-team_game_logs-{season}.parquet")
        return directory

    def test_archive_backfill_metadata_evidence_correction_and_cutoff(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            game = "0022600001"
            self._write_archive(archive, 2027, game, "2026-12-01")
            db = connect(tmp / "import.sqlite3")
            try:
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                reports, states = service._import_archive(
                    db, (2027,), now, archive, False, set())
                state = states[0]
                self.assertEqual(state["status"], "ok")
                self.assertEqual(state["closingRows"], 11)
                self.assertEqual(state["closingVersion"], closing.CLOSING_VERSION)
                self.assertEqual(state["closingFeatureVersion"],
                                 closing.CLOSING_FEATURE_VERSION)
                coverage = state["closingCoverage"]
                self.assertEqual(coverage["reconciledGames"], 1)
                self.assertEqual(coverage["rejectedGames"], 0)
                self.assertTrue(coverage["complete"])
                self.assertEqual(coverage["zeroMinuteRows"], 2)
                self.assertEqual(coverage["closingRows"], 11)
                self.assertEqual(coverage["source"], closing.CLOSING_SOURCE)
                self.assertEqual(coverage["window"]["startGameSeconds"], 2580.0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM closing_evidence").fetchone()[0], 1)
                evidence = unpack(db.execute(
                    "SELECT body FROM closing_evidence WHERE game=?", (game,)).fetchone()[0])
                self.assertEqual(evidence["status"], "reconciled")
                self.assertEqual(evidence["featureVersion"],
                                 closing.CLOSING_FEATURE_VERSION)
                self.assertEqual(evidence["closingPlayers"], 11)
                self.assertEqual(evidence["zeroMinutePlayers"], 2)
                p1 = unpack(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0])
                self.assertTrue(p1["closing"]["close"])
                self.assertEqual(p1["closing"]["pts"], 2)
                self.assertAlmostEqual(p1["closing"]["minutes"], 5.0)
                self.assertIn("quarter", p1)
                audit = service.closing_audit(db)
                self.assertEqual(audit["appearances"]["closingRows"], 11)
                self.assertEqual(audit["evidence"]["statusCounts"], {"reconciled": 1})
                self.assertEqual(audit["archives"][0]["closingArchiveComplete"], True)

                # A later archive correction with an incorrect event score
                # rejects closing data but preserves the reconciled quarter.
                self._write_archive(archive, 2027, game, "2026-12-01", home_score=3)
                later = now + timedelta(minutes=10)
                _, states = service._import_archive(db, (2027,), later, archive, False, set())
                self.assertEqual(states[0]["closingRows"], 0)
                evidence = unpack(db.execute(
                    "SELECT body FROM closing_evidence WHERE game=?", (game,)).fetchone()[0])
                self.assertEqual(evidence["status"], "rejected")
                self.assertIn("event_box_score_mismatch", evidence["gameReasons"])
                current = unpack(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0])
                self.assertNotIn("closing", current)
                self.assertIn("quarter", current)
                history = [unpack(body) for (body,) in db.execute(
                    "SELECT body FROM appearance_revisions WHERE game=? AND player='p1'",
                    (game,))]
                self.assertTrue(history)
                self.assertTrue(any("closing" in row for row in history))

                # A subsequent correction restores the verified feature and
                # keeps a new revision chain point in time.
                self._write_archive(archive, 2027, game, "2026-12-01")
                newest = later + timedelta(minutes=10)
                _, states = service._import_archive(db, (2027,), newest, archive, False, set())
                self.assertEqual(states[0]["closingRows"], 11)
                current = unpack(db.execute(
                    "SELECT body FROM appearances WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0])
                self.assertIn("closing", current)
                self.assertIn("quarter", current)
                self.assertGreaterEqual(db.execute(
                    "SELECT COUNT(*) FROM appearance_revisions WHERE game=? AND player='p1'",
                    (game,)).fetchone()[0], 2)

                # Cutoff invariance: a later-dated game and its evidence do not
                # appear in an earlier archive extraction.
                second = "0022600002"
                first_dir = tmp / "first"
                second_dir = tmp / "second"
                self._write_archive(first_dir, 2027, game, "2026-12-01")
                self._write_archive(second_dir, 2027, second, "2026-12-05")
                combined = tmp / "combined"
                combined.mkdir()
                for table in sources.TABLES:
                    name = f"fantasy-{table}-2027.parquet"
                    parts = [directory / name for directory in (first_dir, second_dir)
                             if (directory / name).is_file()]
                    if parts:
                        tables = [pq.read_table(part) for part in parts]
                        merged = tables[0] if len(tables) == 1 else pa.concat_tables(tables)
                        pq.write_table(merged, combined / name)
                paths = {table: combined / f"fantasy-{table}-2027.parquet"
                         for table in sources.TABLES}
                paths = {table: path for table, path in paths.items() if path.is_file()}
                cutoff = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
                rows, _, _, evidence_rows = sources.load_archive(
                    paths, cutoff, set(), return_evidence=True)
                self.assertEqual({row["game"] for row in rows}, {game})
                self.assertEqual({item["game"] for item in evidence_rows}, {game})
                self.assertEqual(evidence_rows[0]["status"], "reconciled")
                late_rows, _, _, late_evidence = sources.load_archive(
                    paths, datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc),
                    set(), return_evidence=True)
                self.assertEqual({row["game"] for row in late_rows}, {game, second})
                self.assertEqual({item["game"] for item in late_evidence}, {game, second})
                self.assertTrue(all(item["status"] == "reconciled" for item in late_evidence))
            finally:
                db.close()

    def test_historical_metadata_staleness_and_refresh_catch_up(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            self._write_archive(archive, 2026, "0022500001", "2026-01-01")
            self._write_archive(archive, 2027, "0022600001", "2026-12-01")
            db = connect(tmp / "historical.sqlite3")
            try:
                now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
                service._import_archive(db, (2026, 2027), now, archive, False, set())
                meta = service._get(db, "archive:2026")
                self.assertTrue(service._closing_archive_complete(meta))
                # Historical metadata missing closingRows, zero closingRows,
                # stale feature version, and incomplete coverage are all
                # eligible for reimport rather than skipped as saved.
                missing = {k: v for k, v in meta.items() if k != "closingRows"}
                self.assertFalse(service._closing_archive_complete(missing))
                self.assertFalse(service._closing_archive_complete({**meta, "closingRows": 0}))
                self.assertFalse(service._closing_archive_complete(
                    {**meta, "closingFeatureVersion": "old-version"}))
                self.assertFalse(service._closing_archive_complete(
                    {**meta, "closingCoverage": {**meta["closingCoverage"],
                                                 "incompleteGames": 1}}))

                # Stored metadata with closingRows omitted is reimported by a
                # requested refresh from the archive source.
                legacy = {k: v for k, v in meta.items()
                          if k not in {"closingRows", "closingCoverage", "closingFeatureVersion",
                                       "closingVersion", "closingSource"}}
                service._put(db, "archive:2026", legacy)
                db.commit()
                calls = []

                @contextmanager
                def fake_archive_files(season, supplied):
                    calls.append(season)
                    paths = {table: archive / f"fantasy-{table}-{season}.parquet"
                             for table in sources.TABLES}
                    yield {table: path for table, path in paths.items() if path.is_file()}

                with patch.object(service.sources, "archive_files", fake_archive_files):
                    _, states = service._import_archive(
                        db, (2026, 2027), now + timedelta(minutes=5), None, False, set())
                self.assertIn(2026, calls)
                self.assertEqual(states[0]["status"], "ok")
                self.assertGreater(states[0]["closingRows"], 0)
                self.assertTrue(service._closing_archive_complete(
                    service._get(db, "archive:2026")))
                # Once the historical partition has current complete coverage,
                # a later refresh skips it as saved while still reimporting the
                # current season.
                calls.clear()
                with patch.object(service.sources, "archive_files", fake_archive_files):
                    _, states = service._import_archive(
                        db, (2026, 2027), now + timedelta(minutes=10), None, False, set())
                self.assertEqual(calls, [2027])
                self.assertEqual(states[0]["status"], "saved")
                self.assertEqual(states[1]["status"], "ok")
                # Historical zero closingRows is also reimported.
                service._put(db, "archive:2026", {**service._get(db, "archive:2026"),
                                                  "closingRows": 0})
                db.commit()
                calls.clear()
                with patch.object(service.sources, "archive_files", fake_archive_files):
                    _, states = service._import_archive(
                        db, (2026, 2027), now + timedelta(minutes=15), None, False, set())
                self.assertIn(2026, calls)
                self.assertGreater(states[0]["closingRows"], 0)
            finally:
                db.close()

    def test_unreconciled_stint_is_excluded_without_dropping_other_players(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            game = "0022600001"
            self._write_archive(
                archive, 2027, game, "2026-12-01", complete_team=False,
                rotations={"p1": [(0.0, 2880.0, True), (100.0, 200.0, True)],
                           "p2": [(0.0, 2580.0, True)]})
            paths = {table: archive / f"fantasy-{table}-2027.parquet"
                     for table in sources.TABLES}
            paths = {table: path for table, path in paths.items() if path.is_file()}
            rows, _, _, evidence = sources.load_archive(
                paths, datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc),
                set(), return_evidence=True)
            by_player = {row["player"]: row for row in rows}
            self.assertNotIn("quarter", by_player["p1"])
            self.assertNotIn("closing", by_player["p1"])
            self.assertIn("quarter", by_player["p2"])
            self.assertIn("closing", by_player["p2"])
            self.assertEqual(evidence[0]["status"], "reconciled")
            self.assertEqual(evidence[0]["rejectionReasons"],
                             {"overlapping_stints": 1})
            self.assertEqual(evidence[0]["rejectedPlayers"], {"p1": "overlapping_stints"})
            self.assertEqual(evidence[0]["closingPlayers"], 1)

    def test_closing_failure_preserves_reconciled_quarter_and_box_data(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / "archive"
            game = "0022600001"
            # Structurally valid rotation minutes and box-matching shots survive,
            # but the archive's reconciliation flag fails the closing gate.
            self._write_archive(
                archive, 2027, game, "2026-12-01", complete_team=False,
                rotations={"p1": [(0.0, 2880.0, False)],
                           "p2": [(0.0, 2580.0, False)]})
            paths = {table: archive / f"fantasy-{table}-2027.parquet"
                     for table in sources.TABLES}
            paths = {table: path for table, path in paths.items() if path.is_file()}
            rows, _, _, evidence = sources.load_archive(
                paths, datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc),
                set(), return_evidence=True)
            by_player = {row["player"]: row for row in rows}
            for pid in ("p1", "p2"):
                self.assertIn("quarter", by_player[pid])
                self.assertEqual(len(by_player[pid]["quarter"]), 5)
                self.assertNotIn("closing", by_player[pid])
            self.assertEqual(evidence[0]["status"], "rejected")
            self.assertEqual(evidence[0]["rejectedPlayers"],
                             {"p1": "rotation_not_box_reconciled",
                              "p2": "rotation_not_box_reconciled"})
            self.assertEqual(evidence[0]["closingPlayers"], 0)

    def test_closing_feature_version_is_enforced_for_model_inputs(self):
        rows = []
        for i in range(50):
            day = (date(2026, 1, 1) + timedelta(days=i)).isoformat()
            row = make_row(0, day=day, game=f"v{i}", player="p1")
            close = i % 2 == 0
            row["closing"] = {
                "version": closing.CLOSING_VERSION,
                "featureVersion": "old-version" if i == 0 else closing.CLOSING_FEATURE_VERSION,
                "reconciled": True, "close": close, "overtime": False,
                "minutes": 4.0, "fga": 2, "fta": 1, "pts": 5,
                "branch": "close" if close else "lopsided",
            }
            rows.append(row)
        self.assertFalse(closing.is_usable_closing(rows[0]["closing"]))
        self.assertFalse(closing.is_usable_closing({
            "version": closing.CLOSING_VERSION, "reconciled": True,
            "close": True, "minutes": 4.0, "fga": 2, "fta": 1, "pts": 5}))
        self.assertTrue(closing.is_usable_closing(rows[1]["closing"]))
        summary = closing.closing_summary({"p1": rows}, "p1",
                                          cutoff="2026-03-01")
        self.assertEqual(summary["availableGames"], 49)
        estimate = closing.closing_usage_estimate(rows, "2026-03-01")
        self.assertEqual(estimate["all"]["games"], 49)
        profile = make_profile(rows, "DEN", date(2026, 3, 1))
        self.assertTrue(profile["closingModel"]["available"])
        self.assertEqual(
            profile["closingModel"]["closeGames"] + profile["closingModel"]["lopsidedGames"], 49)
        # Diagnostics separate usable current-version rows from stale versions
        # and report whether closing scenarios actually affected saved forecasts.
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "audit.sqlite3")
            try:
                for row in rows[:2]:
                    db.execute("INSERT INTO appearances VALUES (?,?,?,?,?)",
                               (row["game"], row["player"], row["date"], pack(row),
                                "2026-03-01T00:00:00+00:00"))
                snapshot = {"forecasts": {"p1": [
                    {"closingScenarios": {"available": True, "appliedToProjection": True,
                                          "structuredDrawShare": 1.0,
                                          "probabilityClose": 0.4,
                                          "closingUsage": {"halfLifeDays": 21.0}},
                     "reasonCodes": ["CLOSING_SCENARIOS_APPLIED"]},
                    {"closingScenarios": {"available": True, "appliedToProjection": False,
                                          "structuredDrawShare": 0.0,
                                          "probabilityClose": 0.4},
                     "reasonCodes": ["CLOSING_EMPIRICAL_BLEND_ONLY"]},
                    {"closingScenarios": None,
                     "reasonCodes": ["CLOSING_HISTORY_UNAVAILABLE"]},
                ]}}
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                           ("1", "1", "2026-03-01T00:00:00+00:00", pack(snapshot)))
                db.commit()
                audit = service.closing_audit(db)
                self.assertEqual(audit["appearances"]["closingRows"], 1)
                self.assertEqual(audit["appearances"]["staleClosingRows"], 1)
                self.assertEqual(audit["appearances"]["closingByVersion"],
                                 {"closing-features-3": 1, "old-version": 1})
                self.assertEqual(audit["evidence"]["reasonCounts"], {})
                application = audit["forecastApplication"]
                self.assertEqual(application["forecastRows"], 3)
                self.assertEqual(application["closingOutputRows"], 2)
                self.assertEqual(application["noClosingOutputRows"], 1)
                self.assertEqual(application["closingUnavailableRows"], 1)
                self.assertEqual(application["appliedRows"], 1)
                self.assertEqual(application["notAppliedRows"], 1)
                self.assertEqual(application["usageEstimateRows"], 1)
                self.assertEqual(application["structuredDrawShare"],
                                 {"0.0": 1, "1.0": 1})
                self.assertEqual(application["closingReasonCodes"],
                                 {"CLOSING_EMPIRICAL_BLEND_ONLY": 1,
                                  "CLOSING_HISTORY_UNAVAILABLE": 1,
                                  "CLOSING_SCENARIOS_APPLIED": 1})
            finally:
                db.close()



    def test_player_history_uses_snapshot_boundary_revision_from_stored_calendar(self):
        from fantasy_projections import schedule as schedule_model

        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "task10-history.db")
            try:
                pid = "1627750"
                team_id = "1610612743"
                dates = ["2026-12-08", "2026-12-10", "2026-12-15"]
                game_ids = ["0022600801", "0022600802", "0022600901"]
                rows = []
                for index, (day, game_id) in enumerate(zip(dates, game_ids)):
                    rows.append(make_row(
                        index, day=day, game=game_id, player=pid,
                        team=team_id, opponent="1610612747", minutes=30.0,
                        starter=True))
                service._save_appearances(db, rows, "2026-12-16T00:00:00+00:00")
                db.commit()
                schedule_revision = schedule_model.store_schedule_revision(
                    db, {"season": "2026", "games": [
                        {"gameId": "0022600801", "week": 8,
                         "date": "2026-12-08", "tipoff": "2026-12-08T00:30:00Z",
                         "home": "DEN", "away": "LAL",
                         "homeTeamId": team_id, "awayTeamId": "1610612747"},
                        {"gameId": "0022600802", "week": 8,
                         "date": "2026-12-10", "tipoff": "2026-12-10T00:30:00Z",
                         "home": "DEN", "away": "LAL",
                         "homeTeamId": team_id, "awayTeamId": "1610612747"},
                        {"gameId": "0022600901", "week": 9,
                         "date": "2026-12-15", "tipoff": "2026-12-15T00:30:00Z",
                         "home": "DEN", "away": "LAL",
                         "homeTeamId": team_id, "awayTeamId": "1610612747"},
                        {"gameId": "0022601001", "week": 10,
                         "date": "2026-12-22", "tipoff": "2026-12-22T00:30:00Z",
                         "home": "DEN", "away": "LAL",
                         "homeTeamId": team_id, "awayTeamId": "1610612747"},
                    ]}, source="nba_official_schedule",
                    known_from="2026-12-01T00:00:00Z", season="2026")
                old_boundary = schedule_model.import_boundaries(
                    db, league="1", season="2026",
                    boundaries=[
                        {"week": 8, "startAt": "2026-12-07T00:00:00Z",
                         "endAt": "2026-12-14T00:00:00Z"},
                        {"week": 9, "startAt": "2026-12-14T00:00:00Z",
                         "endAt": "2026-12-21T00:00:00Z"},
                        {"week": 10, "startAt": "2026-12-21T00:00:00Z",
                         "endAt": "2026-12-28T00:00:00Z"},
                    ],
                    known_from="2026-12-01T00:00:00Z",
                    observed_at="2026-12-01T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    source_version="cal-v1")

                def snapshot_for(stamp, boundary_id, calendar_state):
                    calendar = dict(calendar_state)
                    context = calendar["weekContext"]
                    return {
                        "schemaVersion": 1, "modelVersion": "m1",
                        "scoringVersion": "s1", "issuedAt": stamp,
                        "dataThrough": "2026-12-16", "leagueId": "1",
                        "leagueName": "L", "rosterId": "7", "username": "u",
                        "currentWeek": context["currentWeek"],
                        "nextWeek": context["nextWeek"],
                        "forecastWeeks": context["forecastWeeks"],
                        "weekOrder": context["weekOrder"],
                        "currentWeekSource": context["currentWeekSource"],
                        "currentWeekVerified": context["currentWeekVerified"],
                        "scheduleVersion": schedule_revision["revisionId"],
                        "boundaryRevisionId": boundary_id,
                        "scheduleCalendar": calendar,
                        "sources": {"schedule": {
                            "scheduleVersion": schedule_revision["revisionId"],
                            "boundaryRevisionId": boundary_id,
                            "boundariesVerified": bool(calendar.get("verified")),
                        }},
                        "state": "complete", "validation": None,
                        "scoringWeights": {"pts": 1.0},
                        "scheduleWeeksByDate": {
                            "2026-12-08": 8, "2026-12-10": 8, "2026-12-15": 9,
                            "2026-12-22": 10,
                        },
                        "people": {pid: {
                            "id": pid, "name": "Test Player", "team": "DEN",
                            "nbaTeamId": team_id}},
                        "forecasts": {pid: []}, "results": {},
                        "forms": {}, "roster": [],
                    }

                first_stamp = "2026-12-17T10:27:02+00:00"
                first_state = schedule_model.schedule_state(
                    db, league="1", season="2026", cutoff=first_stamp)
                first_snapshot = snapshot_for(
                    first_stamp, old_boundary["revisionId"],
                    first_state["calendar"])
                result = service.player_history(
                    db, first_snapshot, pid, 10, "appearances")
                self.assertEqual(
                    result["scheduleCalendar"]["revisionId"],
                    old_boundary["revisionId"])
                self.assertTrue(result["scheduleCalendar"]["verified"])
                self.assertEqual(result["scheduleCalendar"]["weekOrder"], [8, 9, 10])
                context = result["scheduleCalendar"]["weekContext"]
                self.assertEqual(context["currentWeek"], 9)
                self.assertEqual(context["nextWeek"], 10)
                self.assertEqual(context["forecastWeeks"], [9, 10])
                self.assertTrue(context["orderedCalendar"])
                self.assertTrue(context["currentWeekVerified"])
                highs = result["weeklyHighs"]
                by_week = {row["week"]: row for row in highs["highs"]}
                self.assertEqual(by_week["8"]["scheduledGames"], 2)
                self.assertTrue(by_week["8"]["scheduleVerified"])
                self.assertTrue(highs["scheduleCoverage"]["available"])
                self.assertEqual(highs["scheduleCoverage"]["scheduleVersion"],
                                 schedule_revision["revisionId"])

                # A later calendar revision is not applied to the earlier
                # snapshot: player history keeps using the stored exact revision.
                new_boundary = schedule_model.import_boundaries(
                    db, league="1", season="2026",
                    boundaries=[
                        {"week": 8, "startAt": "2026-12-07T00:00:00Z",
                         "endAt": "2026-12-16T00:00:00Z"},
                        {"week": 9, "startAt": "2026-12-16T00:00:00Z",
                         "endAt": "2026-12-22T00:00:00Z"},
                        {"week": 10, "startAt": "2026-12-22T00:00:00Z",
                         "endAt": "2026-12-29T00:00:00Z"},
                    ],
                    known_from="2026-12-18T00:00:00Z",
                    observed_at="2026-12-18T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    source_version="cal-v2")
                old_again = service.player_history(
                    db, first_snapshot, pid, 10, "appearances")
                self.assertEqual(
                    old_again["scheduleCalendar"]["revisionId"],
                    old_boundary["revisionId"])
                old_by_week = {row["week"]: row
                               for row in old_again["weeklyHighs"]["highs"]}
                self.assertEqual(old_by_week["8"]["scheduledGames"], 2)
                second_stamp = "2026-12-19T10:27:02+00:00"
                second_state = schedule_model.schedule_state(
                    db, league="1", season="2026", cutoff=second_stamp)
                second_snapshot = snapshot_for(
                    second_stamp, new_boundary["revisionId"],
                    second_state["calendar"])
                later = service.player_history(
                    db, second_snapshot, pid, 10, "appearances")
                self.assertEqual(
                    later["scheduleCalendar"]["revisionId"],
                    new_boundary["revisionId"])
                self.assertEqual(later["scheduleCalendar"]["sourceVersion"],
                                 "cal-v2")
                later_by_week = {row["week"]: row
                                 for row in later["weeklyHighs"]["highs"]}
                self.assertEqual(later_by_week["8"]["scheduledGames"], 3)
                self.assertTrue(later_by_week["8"]["scheduleVerified"])
            finally:
                db.close()


    def test_refresh_week_window_uses_ordered_boundary_calendar_with_provisional_fallback(self):
        from fantasy_projections import schedule as schedule_model
        from datetime import date as date_cls, datetime as datetime_cls, timezone as tz

        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "task10-refresh-window.db")
            try:
                boundary = schedule_model.import_boundaries(
                    db, league="1", season="2026",
                    boundaries=[
                        {"week": 8, "startAt": "2026-12-07T05:00:00Z",
                         "endAt": "2026-12-14T05:00:00Z"},
                        {"week": 9, "startAt": "2026-12-14T05:00:00Z",
                         "endAt": "2026-12-21T05:00:00Z"},
                        {"week": 10, "startAt": "2026-12-21T05:00:00Z",
                         "endAt": "2026-12-28T05:00:00Z"},
                    ],
                    known_from="2026-12-01T00:00:00Z",
                    observed_at="2026-12-01T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    source_version="cal-v1")
                issued = "2026-12-17T10:27:02+00:00"
                revision = schedule_model.boundary_revision_for_cutoff(
                    db, league="1", season="2026", cutoff=issued)
                games = [
                    {"id": "g8", "date": "2026-12-08", "week": 8},
                    {"id": "g9", "date": "2026-12-15", "week": 9},
                    {"id": "g10", "date": "2026-12-22", "week": 10},
                ]
                window = service.refresh_week_window(
                    league="1", season="2026",
                    boundaries=revision["boundaries"],
                    boundary_revision=revision, issued=issued,
                    et_day=date_cls(2026, 12, 17), games=games)
                self.assertEqual(window["currentWeek"], 9)
                self.assertEqual(window["nextWeek"], 10)
                self.assertEqual(window["forecastWeeks"], [9, 10])
                self.assertEqual(window["calendar"]["revisionId"],
                                 boundary["revisionId"])
                self.assertTrue(window["calendar"]["verified"])
                self.assertEqual(window["calendar"]["weekOrder"], [8, 9, 10])
                # Final week has no next week, unlike numeric current+1.
                final_revision = schedule_model.boundary_revision_for_cutoff(
                    db, league="1", season="2026", cutoff=issued)
                final_rows = [row for row in final_revision["boundaries"]
                              if row["week"] in (8, 9)]
                final_window = service.refresh_week_window(
                    league="1", season="2026", boundaries=final_rows,
                    boundary_revision={**final_revision,
                                       "boundaries": final_rows},
                    issued=issued, et_day=date_cls(2026, 12, 17), games=games)
                self.assertEqual(final_window["currentWeek"], 9)
                self.assertIsNone(final_window["nextWeek"])
                self.assertEqual(final_window["forecastWeeks"], [9])
                # Without boundaries, provisional numeric fallback stays active.
                fallback = service.refresh_week_window(
                    league="1", season="2026", boundaries=[],
                    boundary_revision=None, issued=issued,
                    et_day=date_cls(2026, 12, 17),
                    games=[{"id": "g24", "date": "2026-12-15", "week": 24}])
                self.assertEqual(fallback["currentWeek"], 24)
                self.assertEqual(fallback["nextWeek"], 25)
                self.assertEqual(fallback["forecastWeeks"], [24, 25])
                self.assertFalse(fallback["calendar"]["available"])
                self.assertFalse(fallback["weekContext"]["orderedCalendar"])
                self.assertFalse(fallback["weekContext"]["currentWeekVerified"])
                self.assertEqual(fallback["weekContext"]["currentWeekSource"],
                                 "numerical_nba_week_fallback")
                self.assertEqual(fallback["currentWeekSource"],
                                 "numerical_nba_week_fallback")
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
