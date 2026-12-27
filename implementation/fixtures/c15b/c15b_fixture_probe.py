"""Generate/verify the synthetic C15b history-aggregate contract fixture.

Run with the pinned venv and the C15b track root on PYTHONPATH.  All rows are
synthetic contract fixtures; no real evidence or baseline DB write occurs.
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

from fantasy_projections import form, history_aggregates, model, service

WEIGHTS = {"pts": 1, "tf": -0.5, "ff": -1}


def base_row(day, game, pts, *, discipline=True, player="p1"):
    return {
        "game": game, "date": day, "player": player, "team": "DEN",
        "opponent": "OPP", "min": 32.5, "pts": pts, "fgm": 8, "fga": 17,
        "fg3m": 3, "fg3a": 8, "ftm": 5, "fta": 6, "oreb": 2, "dreb": 6,
        "ast": 7, "stl": 2, "blk": 1, "tov": 3, "pf": 2, "tf": 0, "ff": 0,
        "status": "played", "disciplineVerified": bool(discipline),
    }


def history(rows, *, n=10, today=date(2026, 12, 10), week_by_date=None,
            current_week=12, cutoff="2026-12-09",
            as_of="2026-12-09T12:00:00+00:00", **kwargs):
    return model.history(
        rows, WEIGHTS, n, "appearances", today, week_by_date or {},
        current_week=current_week, cutoff_date=cutoff, as_of=as_of, **kwargs)


def weekly_subset(result, record_keys):
    highs = result["weeklyHighs"]
    out = {
        "median": highs["median"],
        "medianTwoPlus": highs["medianTwoPlus"],
        "weeks": highs["weeks"],
        "tentativeWeeks": highs["tentativeWeeks"],
        "twoPlusWeeks": highs["twoPlusWeeks"],
        "byQualifyingGames": highs["byQualifyingGames"],
        "authoritativeAvailable": highs["authoritativeAvailable"],
        "authoritativeUnavailableReason": highs["authoritativeUnavailableReason"],
        "diagnosticMedian": highs["diagnosticMedian"],
        "diagnosticWeeks": highs["diagnosticWeeks"],
        "diagnosticByQualifyingGames": highs["diagnosticByQualifyingGames"],
        "version": highs["version"],
        "evidenceContractVersion": highs["evidenceContractVersion"],
        "floorSensitivityDefaultMedian": highs["floorSensitivity"]["default"]["median"],
        "floorSensitivityDefaultDiagnosticMedian": highs["floorSensitivity"]["default"]["diagnosticMedian"],
        "records": [{key: row.get(key) for key in record_keys}
                    for row in highs["highs"]],
        "incompleteEvidenceWeeks": highs.get("incompleteEvidenceWeeks"),
        "scoreEvidence": highs.get("scoreEvidence"),
    }
    return out


def role_subset(result):
    role = result["roleComparison"]
    keys = (
        "playedGames", "totalMinutes", "fptsTotal", "fptsPerGame", "fptsPer36",
        "minutesWeightedFptsPer36", "authoritativeGames", "authoritativeMinutes",
        "authoritativeFptsTotal", "authoritativeFptsPer36",
        "authoritativeFptsSources", "provisionalGames", "provisionalMinutes",
        "provisionalFptsTotal", "provisionalFptsPer36", "provisionalGameIds",
        "unavailableScoreGames", "unavailableScoreMinutes",
        "unavailableScoreGameIds", "observedExposure", "observedAttempts",
        "restrictedGames", "restrictionTypes", "restrictionExclusionPolicy",
    )
    out = {}
    for window in ("recent", "prior"):
        source = role[window]
        out[window] = {key: source.get(key) for key in keys if key in source}
        out[window]["scoreCohorts"] = source["scoreCohorts"]
        out[window]["perStat"] = {
            field: source["perStat"][field]
            for field in ("pts", "fgm", "fga", "ftm", "fta", "ast")
        }
        out[window]["conversion"] = source["conversion"]
    out["totalPlayedGames"] = role["totalPlayedGames"]
    out["scoreEvidence"] = role["scoreEvidence"]
    return out


def build_fixture():
    week_by_date = {
        "2026-11-30": 10, "2026-12-02": 10, "2026-12-04": 10,
        "2026-12-07": 11, "2026-12-09": 11,
    }
    cases = {}
    audit_rows = [
        base_row("2026-11-30", "g1", 24),
        base_row("2026-12-02", "g2", 40, discipline=False),
        base_row("2026-12-04", "g3", 24),
    ]
    audit = history(audit_rows, week_by_date={
        "2026-11-30": 10, "2026-12-02": 10, "2026-12-04": 10})
    cases["auditProvisionalWeek"] = {
        "description": ("Nov30/Dec2/Dec4: 24 authoritative, 40 provisional "
                        "(discipline unverified), 24 authoritative under "
                        "pts=1/tf=-0.5/ff=-1."),
        "inputRows": audit_rows,
        "weights": WEIGHTS,
        "expected": {
            "weeklyHighs": weekly_subset(audit, (
                "week", "high", "qualifyingGames", "tentative", "playedGames",
                "weeklyHighComplete", "weeklyHighReason", "weeklyHighReasons",
                "diagnosticHigh", "provisionalHigh",
                "authoritativeObservedLowerBound", "authoritativeQualifyingGames",
                "provisionalQualifyingGames", "provisionalGameIds",
                "unavailableScoreGames", "unavailableScoreGameIds",
                "pendingScoreGames", "pendingScoreGameIds",
                "missingOrProvisionalCount", "missingOrProvisionalGameIds",
                "scoreEvidenceStatus", "authoritativeScoreSources",
                "scoreCohorts")),
            "roleComparison": role_subset(audit),
        },
    }

    all_rows = [
        base_row("2026-11-30", "g1", 24),
        base_row("2026-12-02", "g2", 30),
        base_row("2026-12-07", "g3", 20),
    ]
    all_verified = history(all_rows, n=2, week_by_date={
        "2026-11-30": 10, "2026-12-02": 10, "2026-12-07": 11})
    cases["allVerifiedAndRequestedLastN"] = {
        "description": ("All authoritative; requested n=2 narrows the last-N "
                        "window only, wider weekly/role scope remains complete."),
        "inputRows": all_rows,
        "expected": {
            "requestedAppearances": all_verified["summary"]["appearances"],
            "weeklyHighs": weekly_subset(all_verified, (
                "week", "high", "qualifyingGames", "tentative", "playedGames",
                "weeklyHighComplete", "diagnosticHigh",
                "authoritativeObservedLowerBound", "authoritativeScoreSources")),
            "roleComparison": role_subset(all_verified),
        },
    }

    one_rows = [base_row("2026-12-02", "w91", 20)]
    one_game = history(
        one_rows, week_by_date={"2026-12-02": 9}, current_week=10,
        as_of="2026-12-01T12:00:00+00:00",
        resolver_schedule={"9": {
            "scheduledGames": 1, "verified": True, "source": "fixture",
            "teamScheduledOneGame": True, "scheduledGameIds": ["w91"],
            "completedGameIds": ["w91"],
            "missingCompletedOutcomeGameIds": [],
            "scheduledFutureGameIds": []}},
        resolver_coverage={"available": True, "source": "fixture"})
    short_rows = one_rows + [{
        "game": "w92", "date": "2026-12-04", "player": "p1", "team": "DEN",
        "min": 0, "status": "dnp", "reason": "injury",
    }]
    short_week = history(
        short_rows, week_by_date={"2026-12-02": 9, "2026-12-04": 9},
        current_week=10, as_of="2026-12-01T12:00:00+00:00",
        resolver_schedule={"9": {
            "scheduledGames": 2, "verified": True, "source": "fixture",
            "teamScheduledOneGame": False,
            "scheduledGameIds": ["w91", "w92"],
            "completedGameIds": ["w91", "w92"],
            "missingCompletedOutcomeGameIds": [],
            "scheduledFutureGameIds": []}},
        resolver_coverage={"available": True, "source": "fixture"})
    schedule_keys = (
        "week", "high", "tentative", "scheduledGames", "teamScheduledOneGame",
        "scheduleVerified", "playedGames", "verifiedPlayedGames",
        "verifiedDnpGames", "verifiedDnpGameIds", "qualifyingGames",
        "weeklyHighComplete")
    cases["trueOneGameVsInjuryShortWeek"] = {
        "description": ("One-game team week has teamScheduledOneGame=true and "
                        "scheduledGames=1; injury-short week has scheduledGames=2, "
                        "verifiedDnpGames=1 and still one qualifying appearance."),
        "oneGameRows": one_rows,
        "injuryShortRows": short_rows,
        "expected": {
            "oneGameWeek": {key: one_game["weeklyHighs"]["highs"][0].get(key)
                            for key in schedule_keys},
            "injuryShortWeek": {key: short_week["weeklyHighs"]["highs"][0].get(key)
                                for key in schedule_keys},
        },
    }

    single_rows = [base_row("2026-12-02", "g1", 24)]
    excluded = history(
        single_rows, week_by_date={"2026-12-02": 10}, week_info={
            "10": {"weekComplete": False, "finalHighMayChange": True,
                   "incompleteReasons": ["MISSING_COMPLETED_PLAYER_OUTCOMES"]}})
    incomplete = history(
        single_rows, week_by_date={"2026-12-02": 10}, week_info={
            "10": {"weekComplete": False,
                   "incompleteReasons": ["MISSING_COMPLETED_PLAYER_OUTCOMES"]}})
    pending = history(
        single_rows + [base_row("2026-12-04", "g2", 40)],
        week_by_date={"2026-12-02": 10, "2026-12-04": 10},
        final_coverage={"g2": {
            "knownAtCutoff": True, "completionPending": True,
            "completionReason": "verified_completion_not_yet_observed",
            "verifiedFinal": True, "coverageStatus": "incomplete"}})
    cases["missingFinalAndIncompleteWeek"] = {
        "description": ("finalHighMayChange excludes the week; non-current "
                        "incomplete week reports high=null + reasons; C09 "
                        "pending final blocks a potentially qualifying game."),
        "expected": {
            "excludedHighs": excluded["weeklyHighs"]["highs"],
            "excludedMedian": excluded["weeklyHighs"]["median"],
            "excludedIncompleteWeeks": excluded["weeklyHighs"]["excludedIncompleteWeeks"],
            "incompleteRecord": {key: incomplete["weeklyHighs"]["highs"][0].get(key)
                                 for key in ("week", "high", "weeklyHighComplete",
                                             "weeklyHighReasons", "diagnosticHigh",
                                             "authoritativeObservedLowerBound")},
            "pendingFinalRecord": {key: pending["weeklyHighs"]["highs"][0].get(key)
                                   for key in ("week", "high", "weeklyHighComplete",
                                               "weeklyHighReasons", "diagnosticHigh",
                                               "pendingScoreGames",
                                               "pendingScoreGameIds",
                                               "qualifyingGames", "scoreCohorts")},
            "pendingFinalMedian": pending["weeklyHighs"]["median"],
        },
    }

    missing_row = base_row("2026-12-02", "g2", 40)
    del missing_row["fgm"]
    zero_row = base_row("2026-12-04", "g_zero", 0)
    for field in ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
                  "oreb", "dreb", "ast", "stl", "blk", "tov"):
        zero_row[field] = 0
    missing_rows = [base_row("2026-11-30", "g1", 24), missing_row, zero_row]
    missing_result = history(missing_rows, week_by_date={
        "2026-11-30": 10, "2026-12-02": 10, "2026-12-04": 10})
    zero_result = history([zero_row], week_by_date={"2026-12-04": 10})
    negative_row = base_row("2026-12-02", "g_neg", 30)
    negative_row["ast"] = -2
    negative_result = history(
        [base_row("2026-11-30", "g1", 24), negative_row],
        week_by_date={"2026-11-30": 10, "2026-12-02": 10})
    cases["missingFgmNegativeStatAndZeroFpts"] = {
        "description": ("Missing fgm and negative stat field never raise; "
                        "participation and known minutes remain visible with "
                        "unavailable score; a verified played zero is 0.0."),
        "inputRows": missing_rows,
        "expected": {
            "weeklyHighs": weekly_subset(missing_result, (
                "week", "high", "weeklyHighComplete", "weeklyHighReasons",
                "diagnosticHigh", "authoritativeObservedLowerBound",
                "qualifyingGames", "unavailableScoreGames",
                "unavailableScoreGameIds", "missingOrProvisionalCount",
                "scoreCohorts")),
            "roleComparison": role_subset(missing_result),
            "zeroWeeklyMedian": zero_result["weeklyHighs"]["median"],
            "zeroHigh": zero_result["weeklyHighs"]["highs"][0]["high"],
            "zeroRoleFptsTotal": zero_result["roleComparison"]["recent"]["fptsTotal"],
            "zeroRoleFptsPer36": zero_result["roleComparison"]["recent"]["fptsPer36"],
            "negativeReasons": negative_result["weeklyHighs"]["highs"][0]["weeklyHighReasons"],
            "negativeRole": role_subset(negative_result)["recent"],
        },
    }

    restriction_rows = [
        base_row("2026-11-30", "g1", 20),
        base_row("2026-12-02", "g2", 40),
        base_row("2026-12-04", "g3", 30),
    ]
    early = {
        "player": "p1", "type": "minutes_cap",
        "effectiveDate": "2026-12-02", "endDate": "2026-12-02",
        "knownFrom": "2026-12-01T12:00:00+00:00",
        "claimedKnownFrom": "2026-12-01T12:00:00+00:00",
        "availableFrom": "2026-12-01T12:00:00+00:00",
        "availableUntil": "2026-12-03T12:00:00+00:00",
        "revisionId": "rev1",
        "provenanceStatus": "recorded_observation",
        "verified": False, "note": "one-day cap",
    }
    correction = {
        **early, "endDate": "2026-12-04",
        "availableFrom": "2026-12-03T12:00:00+00:00",
        "availableUntil": None, "revisionId": "rev2", "note": "extended",
    }
    before = history(
        restriction_rows, week_by_date={
            "2026-11-30": 10, "2026-12-02": 10, "2026-12-04": 10},
        as_of="2026-12-02T12:00:00+00:00", restrictions=[early, correction])
    after = history(
        restriction_rows, week_by_date={
            "2026-11-30": 10, "2026-12-02": 10, "2026-12-04": 10},
        as_of="2026-12-04T12:00:00+00:00", restrictions=[early, correction])
    cases["minutesRestrictionAsOfRevision"] = {
        "description": ("C17-style availability metadata: later correction "
                        "extends restriction from Dec2 to Dec4; earlier as-of "
                        "keeps the prior version, later as-of uses correction."),
        "inputRows": restriction_rows,
        "restrictionVersions": [early, correction],
        "expected": {
            "earlyAsOf": {
                "selected": history_aggregates.select_restrictions_at(
                    [early, correction], "2026-12-02T12:00:00+00:00"),
                "median": before["weeklyHighs"]["median"],
                "restrictionExclusions": before["weeklyHighs"]["restrictionExclusions"],
                "restrictedGameIds": before["weeklyHighs"]["highs"][0].get("restrictedGameIds"),
                "roleRestrictedGames": before["roleComparison"]["recent"]["restrictedGames"],
            },
            "lateAsOf": {
                "selected": history_aggregates.select_restrictions_at(
                    [early, correction], "2026-12-04T12:00:00+00:00"),
                "median": after["weeklyHighs"]["median"],
                "restrictionExclusions": after["weeklyHighs"]["restrictionExclusions"],
                "restrictedGameIds": after["weeklyHighs"]["highs"][0].get("restrictedGameIds"),
                "roleRestrictedGames": after["roleComparison"]["recent"]["restrictedGames"],
            },
            "unknownTimeLegacySelected": history_aggregates.select_restrictions_at(
                [dict(early, provenanceStatus="legacy_unknown_time",
                      knownFrom=None, availableFrom=None)],
                "2026-12-04T12:00:00+00:00"),
        },
    }

    role_rows = []
    for index in range(35):
        day = (date(2026, 1, 1) + timedelta(days=index)).isoformat()
        row = base_row(day, f"r{index:02d}", 10 + index)
        row["min"] = 24 + index % 5
        row["fga"], row["fta"], row["fgm"] = 12, 2, 5
        row["fg3m"], row["fg3a"], row["ftm"] = 2, 4, 2
        role_rows.append(row)
    recent = role_rows[-8:]
    recent[1]["disciplineVerified"] = False
    recent[3]["disciplineVerified"] = False
    recent[6]["disciplineVerified"] = False
    del recent[4]["fgm"]
    observations = [o for o in form.prepare_observations(role_rows[:-8])
                    if o["played"]]
    features = form._profile_features(observations)
    priors = {
        "version": "role-cohorts-1", "through": "2026-02-05",
        "featureMean": features, "featureScale": [1.0] * 5,
        "cohorts": [{
            "centroid": [0.0] * 5,
            "rates": {"fga2": 0.11, "fga3": 0.09, "fta": 0.07, "ast": 0.08,
                      "oreb": 0.04, "dreb": 0.12, "stl": 0.02, "blk": 0.015,
                      "tov": 0.03, "pf": 0.05, "tf": 0.0, "ff": 0.0},
            "conversion": {"fg2": 0.51, "fg3": 0.36, "ft": 0.81},
        }],
        "league": {
            "rates": {"fga2": 0.20, "fga3": 0.20, "fta": 0.20, "ast": 0.20,
                      "oreb": 0.20, "dreb": 0.20, "stl": 0.20, "blk": 0.20,
                      "tov": 0.20, "pf": 0.20, "tf": 0.20, "ff": 0.20},
            "conversion": {"fg2": 0.50, "fg3": 0.35, "ft": 0.78},
        },
    }
    role_result = model.history(
        role_rows, WEIGHTS, 10, "appearances", date(2026, 3, 1), {},
        current_week="2026-03-01", cutoff_date="2026-02-10",
        as_of="2026-02-10T00:00:00+00:00", role_priors=priors)
    cases["roleMixedRecentPrior"] = {
        "description": ("35 verified appearances; recent 8 has 4 authoritative, "
                        "3 provisional and 1 missing-fgm unavailable score; "
                        "prior 20 authoritative. Matched minutes denominators "
                        "and valid per-stat/conversion samples are explicit."),
        "rowGenerator": ("base_row for 35 consecutive dates from 2026-01-01 "
                         "(min=24+index%5, fga=12, fta=2, fgm=5, fg3m=2, "
                         "fg3a=4, ftm=2); recent indices 29,31,34 discipline "
                         "false; recent index 32 fgm removed."),
        "expected": role_subset(role_result),
    }

    # Form latest-game scoring evidence contract.
    def form_row(index, *, player="p0", minutes=30.0):
        day = (date(2026, 1, 1) + timedelta(days=index * 2)).isoformat()
        row = {
            "game": f"g{index}", "date": day, "player": player,
            "team": "DEN", "opponent": "LAL", "min": minutes,
            "starter": True, "status": "played", "fga": 16, "fgm": 7,
            "fg3a": 5, "fg3m": 2, "fta": 4, "ftm": 3, "oreb": 1, "dreb": 5,
            "ast": 4, "stl": 1, "blk": 0, "tov": 2, "pf": 2, "tf": 0,
            "ff": 0, "pts": 2 * (7 - 2) + 3 * 2 + 3,
            "disciplineVerified": True,
        }
        row["quarter"] = [
            {"seconds": minutes * 60 / 4, "attempts": [0, 0, 0],
             "makes": [0, 0, 0]}
            for _ in range(4)
        ] + [{"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}]
        return row

    histories = {}
    for player_index in range(8):
        histories[f"p{player_index}"] = [
            form_row(player_index * 20 + index, player=f"p{player_index}",
                     minutes=(34 if player_index % 2 == 0 else 22)
                     + (index % 3 - 1) * 2)
            for index in range(16)
        ]
    hmm = form.fit_hmm(histories, date(2026, 3, 1))
    form_priors = form.fit_role_priors(histories, date(2026, 3, 1))
    player = {"id": "p0", "name": "Player Zero", "team": "DEN"}
    form_weights = {"pts": 1, "reb": 1.2, "ast": 1.5, "blk": 2, "stl": 2,
                    "to": -1, "fg3m": 0.5, "tf": -0.5, "ff": -1}
    form_kwargs = dict(
        hmm_params=hmm, role_priors=form_priors,
        as_of="2026-03-01T12:00:00+00:00", data_through="2026-03-01",
        cutoff_date=date(2026, 3, 1), scenario_draws=64, interval_draws=64)
    verified_form = form.build_form(
        histories["p0"], player, form_weights, [], **form_kwargs)
    provisional_rows = [dict(row) for row in histories["p0"]]
    provisional_rows[-1]["disciplineVerified"] = False
    provisional_form = form.build_form(
        provisional_rows, player, form_weights, [], **form_kwargs)
    missing_rows_form = [dict(row) for row in histories["p0"]]
    del missing_rows_form[-1]["fgm"]
    missing_form = form.build_form(
        missing_rows_form, player, form_weights, [], **form_kwargs)

    def fpts_subset(built):
        fpts = built["latestGame"]["fpts"]
        return {key: fpts.get(key) for key in (
            "actual", "provisionalActual", "expectedMedian",
            "expectedInterval80", "upperTailProbability", "percentile",
            "provisionalUpperTailProbability", "provisionalPercentile",
            "fptsSource", "scoringEvidenceStatus", "authoritativeAvailable",
            "provisionalAvailable", "diagnosticOnly", "reason",
            "missingInputs", "invalidInputs")} | {
            "scoreEvidence": {
                key: fpts["scoreEvidence"].get(key) for key in (
                    "resultState", "scoringEvidenceStatus", "gradingAvailability",
                    "authoritativeFpts", "provisionalFpts", "computedFpts",
                    "authoritativeEligible", "provisionalSummaryEligible",
                    "disciplineRequired", "disciplineVerified")
                if key in fpts["scoreEvidence"]}
        }

    legacy_form = {
        "formVersion": form.FORM_VERSION,
        "latestGame": {"gameId": "g-last",
                       "fpts": {"actual": 40.0, "expectedMedian": 20.0}},
        "scenarios": [],
    }
    legacy_view = service.player_view(
        {"people": {"p0": player}, "forecasts": {"p0": []},
         "results": {"p0": []}, "forms": {"p0": legacy_form}},
        "p0", include_form=True)
    cases["formLatestGameScoringEvidence"] = {
        "description": ("latestGame.fpts uses shared result evidence; "
                        "provisional score keeps actual null; missing fgm "
                        "does not crash; legacy saved form payload is labelled "
                        "unavailable instead of silently certified."),
        "formRowGenerator": ("16 rows per player for 8 players on dates "
                             "2026-01-01 + 2*i days; p0 minutes 34+(i%3-1)*2; "
                             "disciplineVerified true; missing fgm row removes "
                             "latest fgm; provisional row flips latest "
                             "disciplineVerified false."),
        "expected": {
            "verified": fpts_subset(verified_form),
            "provisional": fpts_subset(provisional_form),
            "missingFgm": fpts_subset(missing_form),
            "legacySavedFpts": {
                key: legacy_view["form"]["latestGame"]["fpts"].get(key)
                for key in ("actual", "scoringEvidenceStatus",
                            "legacySavedSummary", "evidenceUnavailable",
                            "authoritativeAvailable", "provisionalAvailable",
                            "reason")},
        },
    }

    return {
        "schemaVersion": "goal-corrective-c15b-history-aggregates-fixture-1",
        "assignment": "C15b",
        "contractVersion": history_aggregates.HISTORY_AGGREGATES_VERSION,
        "fixtureClassification": {
            "evidenceKind": "synthetic_fixture_contract_only",
            "fixtureOnly": True,
            "realEvidence": False,
        },
        "noActivation": {
            "activationAllowed": False,
            "defaultModelVersion": "quarter-role-closing-6",
            "selectedArm": None,
        },
        "weights": WEIGHTS,
        "cases": cases,
    }


if __name__ == "__main__":
    target = Path(__file__).with_name("history_aggregates_fixture.json")
    payload = build_fixture()
    target.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(str(target))
