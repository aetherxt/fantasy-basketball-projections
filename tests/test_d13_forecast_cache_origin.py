"""D13 — production-equivalent forecast cache keys bound to origin/context.

All fixtures in this module are synthetic contract-only data: in-memory rows,
team ratings and a hand-built closing model.  They are not real evidence,
calibration or release-gate coverage.
"""
from __future__ import annotations

import copy
import unittest
from datetime import date, timedelta
from unittest import mock

from . import (closing, form, form_validation, profile_donors,
               replay_origin as ro)
from .context import TeamHistory

TARGET_DAY = "2026-12-01"
ORIGIN_A = "2026-12-01T12:00:00+00:00"
ORIGIN_B = "2026-12-01T18:00:00+00:00"
WEIGHTS = {"pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0,
           "to": -1.0, "fg3m": 0.5}
GAME = {"id": "target", "gameId": "target", "week": 10,
        "date": TARGET_DAY, "home": "DEN", "away": "LAL",
        "tipoff": "2026-12-01T23:00:00+00:00"}
PLAYER = {"id": "p1", "team": "DEN", "nbaTeamId": "DEN"}


def _make_row(index, day, *, player="p1", team="DEN", opponent="LAL",
              minutes=30.0, starter=True, close=True, closing_reconciled=True):
    fgm, fga, fg3m, fg3a, ftm, fta = 7, 16, 2, 5, 3, 4
    row = {
        "game": f"g{index}", "date": day, "player": player, "team": team,
        "opponent": opponent, "min": minutes, "starter": starter,
        "status": "played", "fga": fga, "fgm": fgm, "fg3a": fg3a,
        "fg3m": fg3m, "fta": fta, "ftm": ftm, "oreb": 1, "dreb": 5,
        "ast": 4, "stl": 1, "blk": 0, "tov": 2, "pf": 2, "tf": 0,
        "ff": 0, "pts": 2 * (fgm - fg3m) + 3 * fg3m + ftm,
    }
    cells = [{"seconds": minutes * 60 / 4, "attempts": [0, 0, 0],
              "makes": [0, 0, 0]} for _ in range(4)]
    cells.append({"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]})
    cells[3]["attempts"] = [fga - fg3a, fg3a, fta]
    cells[3]["makes"] = [fgm - fg3m, fg3m, ftm]
    row["quarter"] = cells
    if closing_reconciled:
        row["closing"] = {
            "version": closing.CLOSING_VERSION,
            "featureVersion": closing.CLOSING_FEATURE_VERSION,
            "reconciled": True,
            "close": bool(close),
            "overtime": False,
            "minutes": 4.0 if close else 1.0,
            "fga": 3 if close else 0,
            "fta": 1 if close else 0,
            "pts": 5 if close else 0,
            "branch": "close" if close else "lopsided",
        }
    return row


def _dates(count=28, start=date(2026, 10, 1), step=2):
    return [(start + timedelta(days=step * index)).isoformat()
            for index in range(count)]


ROWS = [_make_row(index, day, minutes=24.0 + 8.0 * (index % 2),
                  starter=(index % 2 == 0), close=(index % 2 == 0))
        for index, day in enumerate(_dates())]


def _team_rows(days, *, def_rating=108.0, team_pace=100.0, edge=0.0,
               extra=None):
    rows = []
    for index, day in enumerate(days):
        game = f"g{index}"
        for team, opponent, rating in (("DEN", "LAL", def_rating + edge),
                                       ("LAL", "DEN", def_rating + 1.0)):
            rows.append({
                "game": game, "date": day, "team": team, "opponent": opponent,
                "pace": team_pace, "off_rating": 114.0, "def_rating": rating,
                "opp_tov_per100": 14.0, "opp_misses_per100": 45.0,
                "opp_fta_per100": 20.0,
            })
    if extra:
        rows.extend(copy.deepcopy(extra))
    return rows


_DATES = _dates()
_BASE_TEAM_ROWS = _team_rows(_DATES)
_BASE_PACE = {}
for _index in range(len(_DATES)):
    _BASE_PACE[(f"g{_index}", "DEN")] = 100.0 + (_index % 3) * 0.5
    _BASE_PACE[(f"g{_index}", "LAL")] = 100.0
_BASE_HMM = form.fit_hmm(
    {"p1": copy.deepcopy(ROWS)}, date(2026, 11, 27), dict(_BASE_PACE))
if _BASE_HMM is None:  # pragma: no cover - deterministic fixture guard
    _BASE_HMM = {
        "version": form.HMM_VERSION,
        "states": ["reduced", "typical", "expanded"],
        "initial": [0.15, 0.60, 0.25],
        "transition": [[0.9, 0.08, 0.02], [0.08, 0.88, 0.04],
                       [0.03, 0.12, 0.85]],
        "transitionDaily": [[0.98, 0.015, 0.005], [0.015, 0.97, 0.015],
                            [0.01, 0.02, 0.97]],
        "typicalGapDays": 2.0, "mu": [2.6, 3.35, 3.8],
        "sigma": [0.25, 0.2, 0.25], "defaultCenter": 3.35,
        "overtimeRate": 0.07, "trainingPlayers": 1, "trainingGames": 28,
        "through": "2026-11-27",
    }
_HMM_JSON = copy.deepcopy(_BASE_HMM)


def _closing_model(coefficients=(0.15, 0.25, 0.10), through="2026-11-26"):
    return {
        "version": closing.CLOSING_VERSION,
        "featureNames": ["intercept", "absRatingEdgePer10", "paceMinus100"],
        "coefficients": list(coefficients),
        "trainingGames": 28, "trainingCloseRate": 0.5, "ridge": 2.0,
        "through": through,
    }


_DEFAULT_HMM = object()


def _evidence(*, origin=ORIGIN_A, player_id="p1", rows=None, team_rows=None,
              team_def=108.0, team_pace=100.0, team_edge=0.0,
              pace_shift=0.0, hmm=_DEFAULT_HMM, role_events=None,
              role_digest="role-digest-a", closing_coeff=(0.15, 0.25, 0.10),
              closing_payload=None, weights=None, scoring_version="d13-score-v1",
              scope=None, evidence_ablations=(), sources_extra=None):
    rows = copy.deepcopy(ROWS if rows is None else rows)
    team_rows = _team_rows(_DATES, def_rating=team_def, team_pace=team_pace,
                           edge=team_edge) if team_rows is None else team_rows
    pace = {key: value + pace_shift for key, value in _BASE_PACE.items()}
    if role_events is None:
        role_events = {player_id: [{
            "player": player_id, "type": "starter",
            "effectiveDate": "2026-11-27",
            "knownFrom": "2026-11-27T00:00:00+00:00",
            "note": "synthetic-role-event",
        }]}
    if hmm is _DEFAULT_HMM:
        hmm_value = copy.deepcopy(_HMM_JSON)
    else:
        hmm_value = hmm
    scope = scope if scope is not None else {
        "contractVersion": "c24-league-season-scope-1",
        "requestedLeague": "L1", "requestedSeason": "2026",
        "requestedRoster": "R1", "leagueId": "L1", "season": "2026",
        "rosterId": "R1",
    }
    sources = {
        "roleEvents": {
            "contractVersion": "c17-role-events-1",
            "selectedEventVersionDigest": role_digest,
            "strictPointInTime": True,
        },
    }
    if sources_extra:
        sources.update(sources_extra)
    return {
        "origin": origin,
        "informationCutoff": origin,
        "knownDateBound": str(origin)[:10],
        "policy": "strict",
        "modelVersion": ro.VERSION,
        "scoringVersion": scoring_version,
        "scoring": dict(WEIGHTS if weights is None else weights),
        "evidenceScope": copy.deepcopy(scope),
        "histories": {player_id: rows},
        "teamHistory": TeamHistory([copy.deepcopy(row) for row in team_rows]),
        "paceByGame": pace,
        "roleEvents": copy.deepcopy(role_events),
        "sources": sources,
        "hmm": hmm_value,
        "closing": (_closing_model(closing_coeff)
                    if closing_payload is None else closing_payload),
        "ablations": list(evidence_ablations),
    }


def _run(evidence, cache=None, *, seed=7, n=32, **overrides):
    internal = {}
    trace = {}
    kwargs = dict(
        player_id="p1", game=dict(GAME), team="DEN", opponent="LAL",
        player=dict(PLAYER), target_date=TARGET_DAY, n=n, seed=seed,
        include_calibration=False, profile_cache=cache,
        internal=internal, trace=trace)
    kwargs.update(overrides)
    result = ro.production_forecast(evidence, **kwargs)
    return result, internal, trace


def _digest(value):
    return ro.canonical_json_sha256(value)


def _summary(evidence, cache=None, **kwargs):
    result, internal, trace = _run(evidence, cache, **kwargs)
    return {
        "digest": _digest(result),
        "draws": list(result.get("_draws") or []),
        "basis": result.get("forecastBasis"),
        "reasonCodes": list(result.get("reasonCodes") or []),
        "projectedFpts": result.get("projectedFpts"),
        "roleModelApplied": bool(result.get("roleModel")),
        "matchupApplied": bool((result.get("matchup") or {}).get(
            "appliedToProjection")),
        "closingApplied": bool(
            (result.get("closingScenarios") or {}).get(
                "appliedToProjection")),
        "role": trace.get("role"),
        "context": trace.get("context"),
        "closing": trace.get("closing"),
        "profileRoleContext": bool(
            (internal.get("profile") or {}).get("roleContext")),
        "closingProbability": internal.get("closingProbability"),
        "matchup": internal.get("matchup"),
    }


def _cache_entries(cache, kind):
    return [key for key in cache
            if isinstance(key, tuple) and len(key) == 3
            and key[0] == ro.PRODUCTION_FORECAST_CACHE_VERSION
            and key[1] == kind]


class D13ForecastCacheIdentityTest(unittest.TestCase):
    def test_shared_cache_matches_fresh_cache_across_origins_both_directions(self):
        base = _evidence()
        revised = _evidence(
            origin=ORIGIN_B, team_def=101.0, team_pace=108.0, pace_shift=2.0,
            role_events={"p1": [{
                "player": "p1", "type": "bench",
                "effectiveDate": "2026-11-27",
                "knownFrom": "2026-11-27T00:00:00+00:00",
                "note": "synthetic-corrected-role",
            }]},
            role_digest="role-digest-b",
            closing_coeff=(0.03, -0.4, -0.15))
        base_fresh = _summary(base)
        revised_fresh = _summary(revised)
        self.assertEqual(base_fresh["basis"], "assumes_playing")
        self.assertEqual(revised_fresh["basis"], "assumes_playing")
        self.assertEqual(base_fresh["role"], "applied")
        self.assertEqual(revised_fresh["role"], "applied")
        self.assertEqual(base_fresh["context"], "applied")
        self.assertEqual(revised_fresh["context"], "applied")
        self.assertEqual(base_fresh["closing"], "applied")
        self.assertEqual(revised_fresh["closing"], "applied")
        # The fixture differing in role/team/closing evidence really changes
        # the fresh forecast in every cached channel.
        self.assertNotEqual(base_fresh["draws"], revised_fresh["draws"])
        self.assertNotEqual(base_fresh["matchup"], revised_fresh["matchup"])
        self.assertNotEqual(base_fresh["closingProbability"],
                            revised_fresh["closingProbability"])

        shared = {}
        self.assertEqual(_summary(base, shared)["digest"],
                         base_fresh["digest"])
        self.assertEqual(_summary(revised, shared)["digest"],
                         revised_fresh["digest"])
        self.assertEqual(len(_cache_entries(shared, "profile")), 2)
        self.assertEqual(len(_cache_entries(shared, "context")), 2)
        self.assertEqual(len(_cache_entries(shared, "closing")), 2)

        reverse = {}
        self.assertEqual(_summary(revised, reverse)["digest"],
                         revised_fresh["digest"])
        self.assertEqual(_summary(base, reverse)["digest"],
                         base_fresh["digest"])
        self.assertEqual(len(_cache_entries(reverse, "profile")), 2)

        # A pure origin change (identical consumed evidence) still cannot
        # retrieve the earlier origin's cached profile/context/closing.
        same_content_later = _evidence(origin=ORIGIN_B)
        shared_origin = {}
        earlier = _summary(base, shared_origin)
        _summary(same_content_later, shared_origin)
        later = _summary(_evidence(origin=ORIGIN_B), {})
        self.assertEqual(
            _summary(_evidence(origin=ORIGIN_B), shared_origin)["digest"],
            later["digest"])
        self.assertEqual(later["basis"], earlier["basis"])
        self.assertEqual(len(_cache_entries(shared_origin, "profile")), 2)

    def test_later_closing_revision_and_same_origin_payload_change(self):
        base = _evidence()
        revised = _evidence(origin=ORIGIN_B,
                            closing_coeff=(0.02, -0.45, -0.2))
        base_fresh = _summary(base)
        revised_fresh = _summary(revised)
        self.assertNotEqual(base_fresh["closingProbability"],
                            revised_fresh["closingProbability"])
        shared = {}
        _summary(base, shared)
        self.assertEqual(_summary(revised, shared)["digest"],
                         revised_fresh["digest"])
        self.assertEqual(len(_cache_entries(shared, "closing")), 2)

        # A revised closing payload for the same origin/rows/team evidence
        # must also bypass the prior closing cache entry.
        same_origin_base = _evidence()
        same_origin_revised = _evidence(
            closing_payload=_closing_model((0.04, -0.35, -0.12), through="2026-11-30"))
        fresh_base = _summary(same_origin_base)
        fresh_revised = _summary(same_origin_revised)
        self.assertNotEqual(fresh_base["closingProbability"],
                            fresh_revised["closingProbability"])
        same_cache = {}
        _summary(same_origin_base, same_cache)
        self.assertEqual(_summary(same_origin_revised, same_cache)["digest"],
                         fresh_revised["digest"])
        self.assertEqual(len(_cache_entries(same_cache, "closing")), 2)

    def test_team_defense_hmm_and_pace_inputs_bind_cache_identities(self):
        origin = ORIGIN_A
        base = _evidence(origin=origin)
        cases = {
            "team_defense": _evidence(origin=origin, team_def=97.0),
            "team_pace": _evidence(origin=origin, team_pace=106.0),
            "pace_map": _evidence(origin=origin, pace_shift=4.0),
            "hmm": _evidence(origin=origin, hmm={
                **_HMM_JSON,
                "mu": [float(v) * 1.12 for v in _HMM_JSON["mu"]],
            }),
        }
        base_fresh = _summary(base)
        shared = {}
        _summary(base, shared)
        baseline_profile_key = ro.forecast_profile_cache_identity(
            base, player_id="p1", target_day=date(2026, 12, 1),
            profile_team="DEN", display_team="DEN", player_team="DEN",
            source_rows=profile_donors.source_rows_digest(
                base["histories"]["p1"], date(2026, 12, 1)),
            include_role=True, role_ablated=False, role_mode="active",
        )["cacheKey"]
        baseline_context_key = ro.forecast_context_cache_identity(
            base, profile_team="DEN", opponent_team="LAL",
            cutoff_day=TARGET_DAY)["cacheKey"]
        for label, evidence in cases.items():
            with self.subTest(label=label):
                fresh = _summary(evidence)
                self.assertEqual(_summary(evidence, shared)["digest"],
                                 fresh["digest"])
                self.assertEqual(fresh["basis"], "assumes_playing")
                profile_identity = ro.forecast_profile_cache_identity(
                    evidence, player_id="p1", target_day=date(2026, 12, 1),
                    profile_team="DEN", display_team="DEN",
                    player_team="DEN",
                    source_rows=profile_donors.source_rows_digest(
                        evidence["histories"]["p1"], date(2026, 12, 1)),
                    include_role=True, role_ablated=False,
                    role_mode="active",
                )
                context_identity = ro.forecast_context_cache_identity(
                    evidence, profile_team="DEN", opponent_team="LAL",
                    cutoff_day=TARGET_DAY)
                if label in {"pace_map", "hmm"}:
                    self.assertNotEqual(profile_identity["cacheKey"],
                                        baseline_profile_key)
                if label in {"team_defense", "team_pace"}:
                    self.assertNotEqual(context_identity["cacheKey"],
                                        baseline_context_key)
                if label == "team_defense":
                    self.assertNotEqual(fresh["matchup"],
                                        base_fresh["matchup"])
                if label in {"pace_map", "hmm"}:
                    _, base_internal, _ = _run(base, {})
                    _, case_internal, _ = _run(evidence, {})
                    base_context = base_internal["roleContext"]
                    case_context = case_internal["roleContext"]
                    if label == "hmm":
                        self.assertNotEqual(
                            base_context["expectedMinutes"],
                            case_context["expectedMinutes"])
                        self.assertNotEqual(
                            base_context["stateProbabilities"],
                            case_context["stateProbabilities"])

    def test_role_event_correction_tombstone_and_lost_hmm_never_reuse(self):
        active = _evidence(role_digest="role-a")
        active_fresh = _summary(active)
        cache = {}
        self.assertEqual(_summary(active, cache)["digest"],
                         active_fresh["digest"])

        corrected_events = {"p1": [{
            "player": "p1", "type": "bench",
            "effectiveDate": "2026-11-27",
            "knownFrom": "2026-11-27T00:00:00+00:00",
            "note": "corrected",
        }]}
        corrected = _evidence(role_events=corrected_events,
                              role_digest="role-b")
        corrected_fresh = _summary(corrected)
        self.assertEqual(_summary(corrected, cache)["digest"],
                         corrected_fresh["digest"])
        self.assertNotEqual(corrected_fresh["draws"], active_fresh["draws"])

        tombstoned = _evidence(role_events={"p1": []},
                               role_digest="role-tombstone")
        tombstone_fresh = _summary(tombstoned)
        self.assertEqual(_summary(tombstoned, cache)["digest"],
                         tombstone_fresh["digest"])
        self.assertNotEqual(tombstone_fresh["digest"], active_fresh["digest"])

        # Losing the HMM must never retrieve the warm role-adjusted profile.
        no_hmm = _evidence(hmm=None)
        no_hmm_fresh = _summary(no_hmm)
        no_hmm_shared = _summary(no_hmm, cache)
        self.assertEqual(no_hmm_shared["digest"], no_hmm_fresh["digest"])
        self.assertEqual(no_hmm_fresh["role"], "unavailable")
        self.assertFalse(no_hmm_fresh["roleModelApplied"])
        self.assertFalse(no_hmm_fresh["profileRoleContext"])

        # Disabling/ablating the role signal behaves like a fresh cache.
        for overrides, expected_status in (
                ({"include_role": False}, "not_requested"),
                ({"ablations": ("role",)}, "ablated"),
                ({"include_role": False, "ablations": ("role",)}, "ablated")):
            with self.subTest(overrides=overrides):
                fresh = _summary(active, **overrides)
                shared = _summary(active, cache, **overrides)
                self.assertEqual(shared["digest"], fresh["digest"])
                self.assertEqual(fresh["role"], expected_status)
                self.assertFalse(fresh["roleModelApplied"])
                self.assertFalse(fresh["profileRoleContext"])

    def test_disabling_or_losing_context_and_closing_never_reuse_cache(self):
        active = _evidence()
        cache = {}
        active_fresh = _summary(active, cache)
        self.assertTrue(active_fresh["context"] == "applied")
        self.assertTrue(active_fresh["closing"] == "applied")

        team_history_missing = _evidence()
        team_history_missing["teamHistory"] = None
        closing_missing = _evidence()
        closing_missing["closing"] = None
        variants = [
            ("context_not_requested", active,
             {"include_context": False}, "not_requested", "applied"),
            ("context_ablated", active,
             {"ablations": ("context",)}, "ablated", "applied"),
            ("closing_not_requested", active,
             {"include_closing": False}, "applied", "not_requested"),
            ("closing_ablated", active,
             {"ablations": ("closing",)}, "applied", "ablated"),
            ("team_history_missing", team_history_missing,
             {}, "unavailable", "unavailable_probability"),
            ("closing_evidence_none", closing_missing, {},
             "applied", "unavailable"),
            ("context_insufficient",
             _evidence(team_rows=_team_rows(_DATES[:2])), {},
             "unavailable_insufficient_games", "unavailable_probability"),
        ]
        for label, evidence, overrides, context_status, closing_status in variants:
            with self.subTest(label=label):
                fresh = _summary(evidence, **overrides)
                shared = _summary(evidence, cache, **overrides)
                self.assertEqual(shared["digest"], fresh["digest"])
                self.assertEqual(fresh["context"], context_status)
                self.assertEqual(fresh["closing"], closing_status)
                if context_status != "applied":
                    self.assertFalse(fresh["matchupApplied"])
                    self.assertIsNone(fresh["matchup"])
                if closing_status != "applied":
                    self.assertFalse(fresh["closingApplied"])

    def test_scoring_scope_ablations_and_canonical_origin_identity(self):
        base = _evidence()
        scope_identity = ro.production_forecast_scope_identity(base)
        self.assertEqual(scope_identity["origin"], ORIGIN_A)
        self.assertEqual(scope_identity["cacheVersion"],
                         ro.PRODUCTION_FORECAST_CACHE_VERSION)
        # Equivalent canonical origin spellings map to one scope identity.
        z_origin = _evidence(origin="2026-12-01T12:00:00Z")
        z_identity = ro.production_forecast_scope_identity(z_origin)
        self.assertEqual(z_identity["identityDigest"],
                         scope_identity["identityDigest"])
        self.assertEqual(z_identity["origin"], ORIGIN_A)
        z_summary_direct = _summary(z_origin)
        z_summary_shared = _summary(z_origin, {})
        self.assertEqual(z_summary_direct["digest"],
                         z_summary_shared["digest"])
        shared_origin = {}
        _summary(base, shared_origin)
        z_fresh = _summary(z_origin)
        z_shared = _summary(z_origin, shared_origin)
        self.assertEqual(z_shared["digest"], z_fresh["digest"])

        # Different league scope and different scoring weights bind keys even
        # when the evidence rows and scoringVersion string match.
        other_scope = _evidence(scope={
            "contractVersion": "c24-league-season-scope-1",
            "requestedLeague": "L2", "requestedSeason": "2026",
            "requestedRoster": "R1", "leagueId": "L2", "season": "2026",
            "rosterId": "R1",
        })
        other_weights = _evidence(weights={**WEIGHTS, "pts": 2.5},
                                  scoring_version="d13-score-v1")
        other_ablations = _evidence(evidence_ablations=("closing_model",))
        for label, evidence in (("scope", other_scope),
                                ("weights", other_weights),
                                ("ablations", other_ablations)):
            with self.subTest(label=label):
                identity = ro.production_forecast_scope_identity(evidence)
                self.assertNotEqual(identity["identityDigest"],
                                    scope_identity["identityDigest"])
                if label == "scope":
                    self.assertNotEqual(identity["scopeDigest"],
                                        scope_identity["scopeDigest"])
                if label == "weights":
                    self.assertNotEqual(identity["scoringWeightsDigest"],
                                        scope_identity["scoringWeightsDigest"])
                fresh = _summary(evidence)
                shared = _summary(evidence, shared_origin)
                self.assertEqual(shared["digest"], fresh["digest"])
        self.assertNotEqual(_summary(other_weights)["projectedFpts"],
                            _summary(base)["projectedFpts"])

        # Equal scope/content across distinct evidence objects reuses one
        # key and returns the identical cached profile object.
        twin = _evidence()
        cache = {}
        first_result, first_internal, _ = _run(base, cache)
        second_result, second_internal, _ = _run(twin, cache)
        self.assertEqual(_digest(first_result), _digest(second_result))
        self.assertIs(second_internal["profile"], first_internal["profile"])
        self.assertEqual(len(_cache_entries(cache, "profile")), 1)

    def test_role_cutoff_matchup_day_and_option_normalization(self):
        target_day = date(2026, 12, 1)
        evidence = _evidence()
        source_rows = profile_donors.source_rows_digest(
            evidence["histories"]["p1"], target_day)
        common = dict(
            evidence=evidence, player_id="p1", target_day=target_day,
            profile_team="DEN", display_team="DEN", player_team="DEN",
            source_rows=source_rows, include_role=True, role_ablated=False,
            role_mode="active")
        implicit = ro.forecast_profile_cache_identity(**common)
        explicit_default = ro.forecast_profile_cache_identity(
            role_cutoff_date=TARGET_DAY, **dict(common))
        explicit_date = ro.forecast_profile_cache_identity(
            role_cutoff_date=target_day, **dict(common))
        self.assertEqual(implicit["cacheKey"], explicit_default["cacheKey"])
        self.assertEqual(implicit["cacheKey"], explicit_date["cacheKey"])
        earlier = ro.forecast_profile_cache_identity(
            role_cutoff_date="2026-11-30", **dict(common))
        self.assertNotEqual(implicit["cacheKey"], earlier["cacheKey"])
        non_active = ro.forecast_profile_cache_identity(
            role_cutoff_date="2026-11-30",
            **{**common, "role_mode": "not_requested"})
        non_active_default = ro.forecast_profile_cache_identity(
            **{**common, "role_mode": "not_requested"})
        self.assertEqual(non_active["cacheKey"],
                         non_active_default["cacheKey"])
        self.assertIsNone(non_active["roleCutoffDate"])

        # Changing role_cutoff_date or matchup_day misses the cache and
        # matches a fresh forecast.
        cache = {}
        _summary(evidence, cache)
        fresh_cutoff = _summary(evidence, {}, role_cutoff_date="2026-11-30")
        shared_cutoff = _summary(evidence, cache, role_cutoff_date="2026-11-30")
        self.assertEqual(shared_cutoff["digest"], fresh_cutoff["digest"])
        fresh_matchup = _summary(evidence, {}, matchup_day="2026-11-30")
        shared_matchup = _summary(evidence, cache, matchup_day="2026-11-30")
        self.assertEqual(shared_matchup["digest"], fresh_matchup["digest"])
        self.assertEqual(
            ro.forecast_context_cache_identity(
                evidence, profile_team="DEN", opponent_team="LAL",
                cutoff_day="2026-11-30")["cacheKey"]
            != ro.forecast_context_cache_identity(
                evidence, profile_team="DEN", opponent_team="LAL",
                cutoff_day=TARGET_DAY)["cacheKey"],
            True)

    def test_legacy_cache_entries_ignored_and_within_origin_reuse(self):
        evidence = _evidence()
        fresh = _summary(evidence)
        source = profile_donors.source_rows_digest(
            evidence["histories"]["p1"], date(2026, 12, 1))
        legacy_cache_base = (
            "p1", TARGET_DAY, "DEN", "DEN", "DEN", True, False, None,
            source["digest"])
        cache = {
            (legacy_cache_base, "profile"): ("stale-role", {"stale": True}),
            ("DEN", "LAL", TARGET_DAY, "context"): {"stale": True},
            ("DEN", "LAL", TARGET_DAY, "closing"): 0.999,
        }
        shared = _summary(evidence, cache)
        self.assertEqual(shared["digest"], fresh["digest"])
        self.assertIn((legacy_cache_base, "profile"), cache)
        self.assertEqual(cache[(legacy_cache_base, "profile")],
                         ("stale-role", {"stale": True}))
        self.assertEqual(len(_cache_entries(cache, "profile")), 1)
        self.assertEqual(len(_cache_entries(cache, "context")), 1)
        self.assertEqual(len(_cache_entries(cache, "closing")), 1)

        # Fixed-seed repeatability and within-origin reuse (profile object
        # reused on a cache hit; a new explicit seed still changes draws).
        result_a, internal_a, _ = _run(evidence, cache)
        result_b, internal_b, _ = _run(evidence, cache)
        self.assertEqual(list(result_a["_draws"]), list(result_b["_draws"]))
        self.assertIs(internal_b["profile"], internal_a["profile"])
        self.assertEqual(len(_cache_entries(cache, "profile")), 1)
        result_seed, internal_seed, _ = _run(evidence, cache, seed=99)
        self.assertIs(internal_seed["profile"], internal_a["profile"])
        self.assertNotEqual(list(result_seed["_draws"]),
                            list(result_a["_draws"]))
        fresh_again = _summary(evidence, {})
        self.assertEqual(fresh_again["digest"], fresh["digest"])

        # Two players on the same team/game/origin share one context and one
        # closing entry while keeping distinct profile entries.
        rows_p2 = copy.deepcopy(ROWS)
        for index, row in enumerate(rows_p2):
            row["player"] = "p2"
            row["game"] = f"p2-g{index}"
        team_rows_p2 = _team_rows(_DATES)
        evidence_p2 = _evidence(player_id="p2", rows=rows_p2,
                                team_rows=team_rows_p2, role_events={})
        shared_pairs = {}
        p1_result, p1_internal, _ = _run(evidence, shared_pairs)
        p2_result, p2_internal, _ = _run(
            evidence_p2, shared_pairs, player_id="p2")
        self.assertEqual(p1_result["forecastBasis"], "assumes_playing")
        self.assertEqual(p2_result["forecastBasis"], "assumes_playing")
        self.assertEqual(len(_cache_entries(shared_pairs, "profile")), 2)
        self.assertEqual(len(_cache_entries(shared_pairs, "context")), 1)
        self.assertEqual(len(_cache_entries(shared_pairs, "closing")), 1)
        self.assertIs(p2_internal["matchup"], p1_internal["matchup"])

    def test_missing_optional_evidence_fields_are_cache_safe(self):
        minimal = {
            "origin": ORIGIN_A,
            "histories": {"p1": copy.deepcopy(ROWS)},
            "teamHistory": None,
            "paceByGame": {},
            "roleEvents": {},
            "hmm": None,
            "closing": None,
            "scoring": WEIGHTS,
        }
        fresh = _summary(minimal)
        cache = {}
        shared = _summary(minimal, cache)
        self.assertEqual(shared["digest"], fresh["digest"])
        identity = ro.production_forecast_scope_identity(minimal)
        self.assertEqual(identity["origin"], ORIGIN_A)
        self.assertEqual(identity["informationCutoff"], ORIGIN_A)
        self.assertEqual(identity["cacheVersion"],
                         ro.PRODUCTION_FORECAST_CACHE_CONTRACT_VERSION)
        self.assertIsNone(identity["scoringVersion"])
        self.assertTrue(identity["scoringWeightsDigest"])
        self.assertEqual(len(_cache_entries(cache, "profile")), 1)
        self.assertEqual(len(_cache_entries(cache, "context")), 0)
        self.assertEqual(len(_cache_entries(cache, "closing")), 0)

    def test_origin_calibration_and_c11_prefix_identity_coordination(self):
        base = _evidence()
        later = _evidence(origin=ORIGIN_B, team_def=104.0)
        # C11 prefix-fit identity is already bound to origin and consumed
        # content: a changed origin cannot reuse a stale fit identity.
        prefix_kwargs = dict(
            through="2026-11-26", bound=TARGET_DAY, policy="strict",
            scoring=WEIGHTS, model_version=ro.VERSION,
            histories=base["histories"], team_history=base["teamHistory"],
            pace_by_game=base["paceByGame"], role_events=base["roleEvents"],
            role_provenance=base["sources"]["roleEvents"],
            scope={"league": "L1", "season": "2026"})
        prefix_a = ro.prefix_calibration_cache_identity(
            origin=ORIGIN_A, **prefix_kwargs)
        prefix_b = ro.prefix_calibration_cache_identity(
            origin=ORIGIN_B, **prefix_kwargs)
        self.assertNotEqual(prefix_a["cacheKey"], prefix_b["cacheKey"])
        self.assertEqual(prefix_a["fitCutoff"], ORIGIN_A)
        self.assertEqual(prefix_b["fitCutoff"], ORIGIN_B)

        # D01a selection/calibration configuration is consumed from the
        # current call's evidence/arm_config and is never cached in the
        # profile/context/closing cache.  Swapping configuration on a warm
        # shared cache must match a fresh forecast with the swapped config.
        configured_a = _evidence()
        configured_a["calibration"] = {
            "source": "configured", "historicalWeight": 0.0,
            "modelVersion": ro.VERSION,
        }
        configured_b = _evidence()
        configured_b["calibration"] = {
            "source": "configured", "historicalWeight": 0.35,
            "modelVersion": ro.VERSION,
        }
        fresh_a, _, trace_a = _run(configured_a, {}, include_calibration=True)
        fresh_b, _, trace_b = _run(configured_b, {}, include_calibration=True)
        self.assertNotEqual(_digest(fresh_a), _digest(fresh_b))
        self.assertEqual(trace_a["calibration"]["status"], "configured")
        self.assertEqual(trace_b["calibration"]["status"], "configured")
        shared = {}
        _run(configured_a, shared, include_calibration=True)
        shared_b, _, trace_shared_b = _run(
            configured_b, shared, include_calibration=True)
        self.assertEqual(_digest(shared_b), _digest(fresh_b))
        self.assertEqual(trace_shared_b["calibration"], trace_b["calibration"])
        # An explicit arm_config override likewise wins over cached state.
        override = {"source": "configured", "historicalWeight": 0.0,
                    "modelVersion": ro.VERSION}
        override_fresh, _, _ = _run(configured_b, {},
                                    include_calibration=True,
                                    arm_config=override)
        override_shared, _, _ = _run(configured_b, shared,
                                     include_calibration=True,
                                     arm_config=override)
        self.assertEqual(_digest(override_shared), _digest(override_fresh))
        self.assertNotEqual(_digest(override_shared), _digest(fresh_b))

    def test_form_comparison_game_day_and_weekly_origin_cache_parity(self):
        # Synthetic form-validation fixture: 24 prior rows plus two games in
        # one week (Monday 2026-12-07 and Wednesday 2026-12-09).  The game-day
        # and rest-of-week origins carry different team rows and closing
        # revisions, sharing one profile_cache inside fantasy_comparison.
        prior_days = _dates(24, start=date(2026, 10, 5), step=2)
        history_rows = [
            _make_row(index, day, minutes=28.0, starter=True,
                      close=(index % 2 == 0))
            for index, day in enumerate(prior_days)
        ]
        history_rows.append(_make_row(
            90, "2026-12-07", minutes=30.0, close=True))
        # game id matches the schedule entries used by the evidence callback.
        history_rows[-1]["game"] = "week-g1"
        history_rows.append(_make_row(
            91, "2026-12-09", minutes=32.0, close=False))
        history_rows[-1]["game"] = "week-g2"
        week_map = {row["date"]: 50 for row in history_rows}
        week_map.update({day: 1 + index
                         for index, day in enumerate(prior_days)})
        pace = {}
        for index, day in enumerate(prior_days):
            pace[(f"g{index}", "DEN")] = 100.0
            pace[(f"g{index}", "LAL")] = 100.0
        pace[("week-g1", "DEN")] = 102.0
        pace[("week-g1", "LAL")] = 102.0

        def team_rows_until(day_text):
            rows = []
            for index, day in enumerate(prior_days):
                if day >= day_text:
                    continue
                rows.extend(_team_rows([day], def_rating=108.0,
                                       team_pace=100.0, edge=0.5)
                            [0:2])
                for row in rows[-2:]:
                    row["game"] = f"g{index}"
            if day_text > "2026-12-07":
                extra = _team_rows(["2026-12-07"], def_rating=86.0,
                                   team_pace=118.0)
                for row in extra:
                    row["game"] = "week-g1"
                rows.extend(extra)
            return rows

        schedule = {
            "available": True, "source": "synthetic_d13_schedule",
            "knownFrom": "2026-11-30T00:00:00+00:00",
            "revisionId": "synthetic-d13-sched-1",
            "strictProspective": True, "approximations": [],
            "games": [
                {"id": "week-g1", "date": "2026-12-07", "week": 50,
                 "home": "DEN", "away": "LAL",
                 "tipoff": "2026-12-08T00:30:00+00:00"},
                {"id": "week-g2", "date": "2026-12-09", "week": 50,
                 "home": "DEN", "away": "LAL",
                 "tipoff": "2026-12-10T00:30:00+00:00"},
            ],
        }

        evidence_by_day = {}

        def evidence_for(day_text):
            day_text = str(day_text)[:10]
            if day_text in evidence_by_day:
                return evidence_by_day[day_text]
            origin = ro.origin_for_day(day_text)
            rows = [copy.deepcopy(row) for row in history_rows
                    if row["date"] < day_text]
            closing_coeff = ((0.15, 0.25, 0.10) if day_text <= "2026-12-07"
                             else (0.04, -0.4, -0.15))
            evidence = {
                "origin": origin,
                "informationCutoff": origin,
                "knownDateBound": day_text,
                "policy": "strict",
                "modelVersion": ro.VERSION,
                "scoringVersion": "d13-form-score-v1",
                "scoring": dict(WEIGHTS),
                "evidenceScope": {
                    "contractVersion": "c24-league-season-scope-1",
                    "requestedLeague": "L1", "requestedSeason": "2026",
                    "requestedRoster": "R1", "leagueId": "L1",
                    "season": "2026", "rosterId": "R1",
                },
                "histories": {"p1": rows},
                "teamHistory": TeamHistory(team_rows_until(day_text)),
                "paceByGame": dict(pace),
                "roleEvents": {"p1": [{
                    "player": "p1", "type": "starter",
                    "effectiveDate": "2026-12-01",
                    "knownFrom": "2026-12-01T00:00:00+00:00",
                    "note": "synthetic-week-role",
                }]},
                "sources": {
                    "roleEvents": {
                        "contractVersion": "c17-role-events-1",
                        "selectedEventVersionDigest": f"role-{day_text}",
                        "strictPointInTime": True,
                    },
                    "identity": {
                        "snapshotIssuedAt": "2026-11-30T00:00:00+00:00",
                    },
                },
                "hmm": copy.deepcopy(_HMM_JSON),
                "closing": _closing_model(
                    closing_coeff, through="2026-12-01"),
                "peopleAtOrigin": {
                    "p1": {"id": "p1", "team": "DEN",
                           "nbaTeamId": "DEN"},
                },
                "teamAbbrById": {"DEN": "DEN", "LAL": "LAL"},
                "teamIdByAbbr": {"DEN": "DEN", "LAL": "LAL"},
                "teamDomain": ["DEN", "LAL"],
                "teamsByGame": {"week-g1": ["DEN", "LAL"],
                                "week-g2": ["DEN", "LAL"]},
                "opponentByGameTeam": {
                    ("week-g1", "DEN"): "LAL",
                    ("week-g1", "LAL"): "DEN",
                    ("week-g2", "DEN"): "LAL",
                    ("week-g2", "LAL"): "DEN",
                },
                "schedule": copy.deepcopy(schedule),
                "ablations": [],
            }
            evidence_by_day[day_text] = evidence
            return evidence

        def run_comparison(fresh_each_call=False):
            original = ro.production_forecast
            records = []

            def wrapper(evidence, **kwargs):
                if fresh_each_call:
                    kwargs["profile_cache"] = {}
                result = original(evidence, **kwargs)
                records.append((
                    evidence.get("origin"), kwargs.get("target_date"),
                    str((kwargs.get("game") or {}).get("id")),
                    _digest(result)))
                return result

            kwargs = dict(
                histories={"p1": history_rows}, pace=pace, weights=dict(WEIGHTS),
                week_map=week_map, blocks={"confirm": ("2026-12-07",
                                                       "2026-12-09")},
                priors_by_block={"confirm": None},
                hmm_by_block={"confirm": None},
                sample_games=80, sample_weeks=40, threshold=22.0,
                scenario_draws=24, interval_draws=24,
                evidence_for=evidence_for, week_map_for=lambda _day: week_map,
                profile_cache={})
            with mock.patch.object(ro, "production_forecast",
                                   side_effect=wrapper):
                report = form_validation.fantasy_comparison(**kwargs)
            return report, records

        shared, shared_records = run_comparison(fresh_each_call=False)
        fresh, fresh_records = run_comparison(fresh_each_call=True)
        confirm = shared["confirm"]
        self.assertGreaterEqual(confirm["nextGame"]["targets"], 2)
        self.assertGreaterEqual(confirm["restOfWeek"]["targets"], 1)
        self.assertEqual(_digest(shared), _digest(fresh))
        self.assertGreaterEqual(len(shared_records), 3)
        # Every per-forecast result (game-day and weekly-origin) matches the
        # fresh-cache computation for the same call.
        self.assertEqual(shared_records, fresh_records)
        self.assertEqual(confirm["restOfWeek"]["production"]["cases"],
                         fresh["confirm"]["restOfWeek"]["production"]["cases"])
        self.assertGreaterEqual(
            confirm["restOfWeek"]["production"]["cases"], 1)
        self.assertGreaterEqual(confirm["nextGame"]["production"]["cases"], 2)
