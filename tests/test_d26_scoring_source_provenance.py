"""Focused D26 regression tests: scoring configuration source provenance.

All fixtures here are synthetic/contract-only temporary SQLite databases and
local saved/mocked Sleeper inputs.  They verify engineering behaviour, not
real predictive or authoritative historical evidence.
"""
from __future__ import annotations

import contextlib
import copy
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from . import calibration, replay_origin, service, sources, thresholds
from .model import VERSION, scoring_version
from .service import _save_appearances, connect, pack
from .test_replay_origin import STANDARD_WEIGHTS, build_refresh_fixture
from .test_thresholds import (appearance_row, insert_snapshot, saved_forecast,
                              test_snapshot)
from .scorecard import scorecard, update_scorecard

SAVED_LABEL = (
    "SCORING_FROM_SAVED_OFFLINE_LEAGUE_SETTINGS_UNVERIFIED_AT_REFRESH")
SAVED_FALLBACK_LABEL = (
    "SCORING_FROM_SAVED_OFFLINE_LEAGUE_SETTINGS_FALLBACK")
CACHED_LABEL = "SCORING_FROM_STALE_CACHED_LEAGUE_SETTINGS_FALLBACK"


def _normalized(weights):
    return {str(key): float(value) for key, value in weights.items()}


def _settings(weights=None, *, name="Synthetic League", season="2026"):
    return {
        "season": season,
        "name": name,
        "scoring_settings": dict(weights or STANDARD_WEIGHTS),
    }


@contextlib.contextmanager
def _capture_refresh_evidence():
    captured = []
    original = replay_origin.EvidenceIndex.evidence

    def spy(index, *args, **kwargs):
        result = original(index, *args, **kwargs)
        supplied = kwargs.get("scoring_provenance")
        if (kwargs.get("policy") == "refresh"
                and isinstance(supplied, dict)
                and supplied.get("contractVersion")
                == replay_origin.SCORING_SOURCE_PROVENANCE_VERSION):
            captured.append(copy.deepcopy(
                result.get("scoringProvenance")))
        return result

    with mock.patch.object(replay_origin.EvidenceIndex, "evidence", spy):
        yield captured


def _run_refresh(db, fixture, now, *, offline, league_inputs, archive_dir,
                 http_json=None, latest_injuries=None, clock=None):
    simulated_now = replay_origin.parse_timestamp(clock or now)
    patch_list = [
        mock.patch.object(sources, "league_inputs", league_inputs),
        mock.patch.object(sources, "player_directory",
                          return_value={"12345": "Test Player"}),
        mock.patch.object(
            sources, "build_identity",
            return_value=(fixture["people"], fixture["bySleeper"])),
        mock.patch.object(calibration, "fit_release", return_value=None),
        # D26/D12: a live refresh observes sources and publishes against the
        # request/publication clock, which is distinct from the requested
        # model/data cutoff.  Synthetic online refreshes use a deterministic
        # clock instead of the wall clock.
        mock.patch.object(service, "clock_now", return_value=simulated_now),
    ]
    if http_json is not None:
        patch_list.append(mock.patch.object(sources, "http_json", http_json))
    if latest_injuries is not None:
        patch_list.append(
            mock.patch.object(sources, "latest_injuries", latest_injuries))
    with contextlib.ExitStack() as stack:
        for patcher in patch_list:
            stack.enter_context(patcher)
        return service.refresh(
            db, "L", "tester", offline=offline, archive_dir=archive_dir,
            pdf=None, roster="7",
            now=replay_origin.parse_timestamp(now), retention_days=None)


def _online_seams(db):
    raw_schedule = service._get(db, "schedule")[0]

    def http_json(url):
        if url.endswith("scheduleLeagueV2_1.json"):
            return raw_schedule
        raise OSError("unexpected synthetic URL: " + url)

    def latest_injuries(*args, **kwargs):
        raise OSError("synthetic injury report unavailable")

    return http_json, latest_injuries


def _provenance_record(league, roster, season, weights, issued, *,
                       source_class="saved_offline_settings", **overrides):
    params = dict(
        weights=_normalized(weights),
        source_class=source_class,
        observed_at=None,
        observed_at_source="unavailable_saved_offline_file",
        available_at=issued,
        fresh_at_refresh=False,
        official_league_api_observed=False,
        verified_at_observation=False,
        verified_at_refresh=False,
        strict_point_in_time=False,
        league_id=league,
        season=season,
        roster_id=roster,
        requested_league=league,
        requested_season=season,
        requested_roster=roster,
        source_identity={
            "provider": "sleeper",
            "leagueId": league,
            "settingsSeason": season,
        },
        fallback=False,
    )
    params.update(overrides)
    return replay_origin.build_scoring_source_provenance(**params)


def _insert_scoring_snapshot(db, league, roster, issued, weights, season, *,
                             record=None, include_provenance=True,
                             body_overrides=None):
    weights = _normalized(weights)
    body = {
        "schemaVersion": 1,
        "modelVersion": VERSION,
        "scoringVersion": scoring_version(weights),
        "issuedAt": issued,
        "leagueId": league,
        "rosterId": roster,
        "season": season,
        "scoringWeights": weights,
        "people": {},
        "forecasts": {},
        "results": {},
        "forms": {},
        "roster": [],
        "sources": {},
        "state": "partial",
        "dataThrough": issued[:10],
        "validation": None,
        "scheduleWeeksByDate": {},
    }
    if include_provenance:
        record = record or _provenance_record(
            league, roster, season, weights, issued)
        body["scoringProvenance"] = copy.deepcopy(record)
        body["sources"]["scoring"] = copy.deepcopy(record)
    if body_overrides:
        body.update(body_overrides)
    db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
               (league, roster, issued, pack(body)))
    db.commit()
    return body


def _scorecard_snapshot(db, league, season, weights, issued, *, legacy=False):
    weights = _normalized(weights)
    score_version = scoring_version(weights)
    game = f"g-{league}"
    player = f"p-{league}"
    day = "2026-12-03"
    draws = [20.0, 22.0, 22.0, 25.0]
    minutes_draws = [10.0, 25.0, 30.0, 25.0]
    stats = thresholds.forecast_statistics(
        draws, minutes_draws, scoring_version=score_version,
        model_version="m1", issued_at=issued)
    snapshot = test_snapshot(
        league=league, roster="7", issued=issued, weights=weights,
        scoring=score_version, model="m1",
        people={player: {"id": player, "name": f"Player {player}",
                         "team": "DEN"}},
        forecasts={player: [saved_forecast(
            game, day, draws=draws, minutes_draws=minutes_draws,
            issued_at=issued, scoring_version_value=score_version,
            model_version="m1", threshold_stats=stats,
            projected={"p10": 20.0, "p25": 21.0, "p50": 22.0,
                       "p75": 23.5, "p90": 25.0},
            tipoff=f"{day}T12:00:00+00:00")]},
        roster_rows=[{"playerId": player, "sleeperId": f"s-{player}",
                      "name": f"Player {player}"}])
    snapshot["season"] = season
    if not legacy:
        record = _provenance_record(
            league, "7", season, weights, issued)
        snapshot["scoringProvenance"] = copy.deepcopy(record)
        snapshot["sources"] = {"scoring": copy.deepcopy(record)}
    insert_snapshot(db, snapshot, league=league, roster="7")
    return game, player, score_version


class OfflineAndOnlineRefreshProvenanceTest(unittest.TestCase):
    def test_offline_refresh_labels_saved_in_forecast_and_origin_scoring(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "offline.db")
            try:
                fixture = build_refresh_fixture(db)
                weights = _normalized(fixture["settings"]["scoring_settings"])
                weights_hash = replay_origin.scoring_weights_sha256(weights)
                with _capture_refresh_evidence() as captured:
                    response = _run_refresh(
                        db, fixture, fixture["issued"], offline=True,
                        league_inputs=mock.Mock(return_value=(
                            fixture["settings"], fixture["rosters"],
                            fixture["directory"], "owner1")),
                        archive_dir=None)
                snapshot = service.snapshot(db, "L", "7")
                self.assertEqual(
                    snapshot["sources"]["sleeper"],
                    {"status": "saved", "fetchedAt": None})
                self.assertEqual(snapshot["sources"]["scoring"]["status"],
                                 "saved")
                self.assertEqual(snapshot["sources"]["scoring"]["fetchedAt"],
                                 None)
                provenance = snapshot["scoringProvenance"]
                self.assertEqual(
                    provenance["contractVersion"],
                    replay_origin.SCORING_SOURCE_PROVENANCE_VERSION)
                self.assertEqual(provenance["sourceClass"],
                                 "saved_offline_settings")
                self.assertEqual(
                    provenance["source"],
                    "saved_offline_league_settings")
                self.assertEqual(provenance["availability"], "saved_offline")
                self.assertEqual(provenance["observedAt"], None)
                self.assertEqual(provenance["observedAtSource"],
                                 "unavailable_saved_offline_file")
                self.assertEqual(provenance["availableAt"], fixture["issued"])
                self.assertFalse(provenance["officialLeagueApiObserved"])
                self.assertFalse(provenance["freshAtRefresh"])
                self.assertFalse(provenance["verifiedAtObservation"])
                self.assertFalse(provenance["verifiedAtRefresh"])
                self.assertFalse(provenance["strictPointInTime"])
                self.assertFalse(provenance["scoringSourceVerified"])
                self.assertEqual(provenance["scoringWeightsSha256"],
                                 weights_hash)
                self.assertEqual(provenance["scoringVersion"],
                                 scoring_version(weights))
                self.assertEqual(provenance["leagueId"], "L")
                self.assertEqual(provenance["season"], "2026")
                self.assertEqual(provenance["rosterId"], "7")
                self.assertEqual(
                    provenance["sourceIdentity"]["savedSettings"],
                    "data/sleeper/L/league-*.json")
                self.assertEqual(
                    provenance["sourceIdentity"]["settingsSeason"], "2026")
                self.assertIn(SAVED_LABEL,
                              provenance["approximationLabels"])
                # Forecast evidence emitted by refresh carries the same saved
                # classification instead of inventing a live observation.
                self.assertEqual(len(captured), 1)
                forecast_prov = captured[0]
                self.assertEqual(forecast_prov["sourceClass"],
                                 "saved_offline_settings")
                self.assertFalse(forecast_prov["strictPointInTime"])
                self.assertFalse(forecast_prov["scoringSourceVerified"])
                self.assertIsNone(forecast_prov["observedAt"])
                self.assertNotIn("liveLeagueApiObservation", forecast_prov)
                self.assertEqual(
                    forecast_prov["configurationClass"],
                    "saved_offline_league_scoring_at_refresh")
                self.assertEqual(forecast_prov["approximation"], SAVED_LABEL)
                self.assertEqual(
                    response["sources"]["scoring"]["status"], "saved")
                self.assertEqual(
                    service.public_meta(snapshot)["scoringProvenance"]
                    ["sourceClass"], "saved_offline_settings")
                # Later origin scoring metadata keeps the saved source and
                # original lack of observation time while weights stay usable.
                index = replay_origin.EvidenceIndex(db)
                resolved, meta = index.scoring_at(
                    "2026-12-11T12:00:00+00:00", league="L",
                    season="2026", roster="7")
                self.assertEqual(resolved, weights)
                self.assertEqual(meta["source"], "origin_snapshot")
                self.assertEqual(meta["scoringSourceClass"],
                                 "saved_offline_settings")
                self.assertEqual(meta["configurationClass"],
                                 "saved_offline_league_scoring_at_refresh")
                self.assertEqual(meta["resolutionClass"],
                                 "historical_origin_snapshot")
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertIsNone(meta["observedAt"])
                self.assertEqual(meta["observedAtSource"],
                                 "unavailable_saved_offline_file")
                self.assertEqual(meta["availability"], "saved_offline")
                self.assertEqual(meta["availableAt"], fixture["issued"])
                self.assertEqual(meta["scoringWeightsSha256"], weights_hash)
                self.assertEqual(meta["scoringVersion"],
                                 scoring_version(weights))
                self.assertTrue(meta["provenanceAvailable"])
                self.assertEqual(meta["provenanceConflicts"], [])
                self.assertIn(SAVED_LABEL, meta["approximationLabels"])
                self.assertEqual(
                    meta["snapshotScoringProvenance"]["sourceClass"],
                    "saved_offline_settings")
            finally:
                db.close()

    def test_fresh_online_refresh_records_true_observation_and_verification(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db = connect(tmp / "online.db")
            try:
                fixture = build_refresh_fixture(db)
                archive_dir = tmp / "empty-archive"
                archive_dir.mkdir()
                http_json, latest_injuries = _online_seams(db)
                weights = _normalized(fixture["settings"]["scoring_settings"])
                weights_hash = replay_origin.scoring_weights_sha256(weights)
                with _capture_refresh_evidence() as captured:
                    _run_refresh(
                        db, fixture, fixture["issued"], offline=False,
                        league_inputs=mock.Mock(return_value=(
                            fixture["settings"], fixture["rosters"],
                            fixture["directory"], "owner1")),
                        archive_dir=archive_dir, http_json=http_json,
                        latest_injuries=latest_injuries)
                snapshot = service.snapshot(db, "L", "7")
                sleeper_source = snapshot["sources"]["sleeper"]
                self.assertEqual(sleeper_source["status"], "ok")
                self.assertEqual(sleeper_source["fetchedAt"],
                                 fixture["issued"])
                self.assertEqual(sleeper_source["observedAt"],
                                 fixture["issued"])
                self.assertEqual(snapshot["sources"]["scoring"]["status"],
                                 "ok")
                self.assertEqual(
                    snapshot["sources"]["scoring"]["fetchedAt"],
                    fixture["issued"])
                provenance = snapshot["scoringProvenance"]
                self.assertEqual(provenance["sourceClass"],
                                 "fresh_official_league_api")
                self.assertEqual(provenance["source"],
                                 "sleeper_league_api_league_settings")
                self.assertEqual(provenance["availability"],
                                 "fresh_official_observation")
                self.assertEqual(provenance["observedAt"],
                                 fixture["issued"])
                self.assertEqual(provenance["observedAtSource"],
                                 "refresh_issue_timestamp")
                self.assertEqual(provenance["availableAt"],
                                 fixture["issued"])
                self.assertTrue(provenance["freshAtRefresh"])
                self.assertTrue(provenance["officialLeagueApiObserved"])
                self.assertTrue(provenance["verifiedAtObservation"])
                self.assertTrue(provenance["verifiedAtRefresh"])
                self.assertTrue(provenance["strictPointInTime"])
                self.assertTrue(provenance["scoringSourceVerified"])
                self.assertEqual(provenance["scoringWeightsSha256"],
                                 weights_hash)
                self.assertEqual(provenance["scoringVersion"],
                                 scoring_version(weights))
                self.assertEqual(provenance["leagueId"], "L")
                self.assertEqual(provenance["season"], "2026")
                self.assertEqual(provenance["rosterId"], "7")
                self.assertIn("/league/L",
                              provenance["sourceIdentity"]["endpoint"])
                self.assertEqual(provenance["sourceIdentity"]["provider"],
                                 "sleeper")
                self.assertEqual(provenance["approximationLabels"], [])
                self.assertEqual(len(captured), 1)
                forecast_prov = captured[0]
                self.assertEqual(forecast_prov["sourceClass"],
                                 "fresh_official_league_api")
                self.assertTrue(forecast_prov["strictPointInTime"])
                self.assertTrue(forecast_prov["scoringSourceVerified"])
                self.assertEqual(forecast_prov["observedAt"],
                                 fixture["issued"])
                self.assertEqual(
                    forecast_prov["liveLeagueApiObservation"]["observedAt"],
                    fixture["issued"])
                self.assertTrue(
                    forecast_prov["liveLeagueApiObservation"]["freshAtRefresh"])
                self.assertFalse(
                    forecast_prov["liveLeagueApiObservation"]["staleFallback"])
                self.assertTrue(
                    forecast_prov["liveLeagueApiObservation"]
                    ["strictPointInTime"])
                self.assertNotIn("approximation", forecast_prov)
                # Later origin metadata keeps the fresh observed timestamp,
                # exact hash and strict verification status.
                resolved, meta = replay_origin.EvidenceIndex(db).scoring_at(
                    "2026-12-11T12:00:00+00:00", league="L",
                    season="2026", roster="7")
                self.assertEqual(resolved, weights)
                self.assertEqual(meta["scoringSourceClass"],
                                 "fresh_official_league_api")
                self.assertEqual(meta["configurationClass"],
                                 "live_league_api_fixed_scoring_at_refresh")
                self.assertTrue(meta["strictPointInTime"])
                self.assertTrue(meta["scoringSourceVerified"])
                self.assertEqual(meta["observedAt"], fixture["issued"])
                self.assertEqual(meta["availability"],
                                 "fresh_official_observation")
                self.assertEqual(meta["scoringWeightsSha256"], weights_hash)
                self.assertEqual(meta["provenanceConflicts"], [])
            finally:
                db.close()

    def test_stale_cached_settings_preserve_original_observation_and_are_not_fresh(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db = connect(tmp / "cached.db")
            try:
                fixture = build_refresh_fixture(db)
                archive_dir = tmp / "empty-archive"
                archive_dir.mkdir()
                http_json, latest_injuries = _online_seams(db)
                weights = _normalized(fixture["settings"]["scoring_settings"])
                weights_hash = replay_origin.scoring_weights_sha256(weights)
                first_issued = fixture["issued"]
                with _capture_refresh_evidence():
                    _run_refresh(
                        db, fixture, first_issued, offline=False,
                        league_inputs=mock.Mock(return_value=(
                            fixture["settings"], fixture["rosters"],
                            fixture["directory"], "owner1")),
                        archive_dir=archive_dir, http_json=http_json,
                        latest_injuries=latest_injuries)
                later_issued = (
                    replay_origin.parse_timestamp(first_issued)
                    + timedelta(hours=6)).isoformat()
                with _capture_refresh_evidence() as captured:
                    _run_refresh(
                        db, fixture, later_issued, offline=False,
                        league_inputs=mock.Mock(
                            side_effect=OSError("network down")),
                        archive_dir=archive_dir,
                        http_json=mock.Mock(
                            side_effect=OSError("network down")),
                        latest_injuries=latest_injuries)
                snapshot = service.snapshot(db, "L", "7")
                self.assertEqual(snapshot["issuedAt"], later_issued)
                sleeper_source = snapshot["sources"]["sleeper"]
                self.assertEqual(sleeper_source["status"], "stale")
                self.assertEqual(sleeper_source["fetchedAt"], first_issued)
                self.assertEqual(sleeper_source["error"], "network down")
                self.assertEqual(snapshot["sources"]["scoring"]["status"],
                                 "stale")
                self.assertEqual(
                    snapshot["sources"]["scoring"]["fetchedAt"],
                    first_issued)
                provenance = snapshot["scoringProvenance"]
                self.assertEqual(provenance["sourceClass"],
                                 "dated_cached_fallback_settings")
                self.assertEqual(provenance["source"],
                                 "cached_previous_league_api_settings")
                self.assertEqual(provenance["availability"],
                                 "stale_cached_fallback")
                self.assertEqual(provenance["observedAt"], first_issued)
                self.assertNotEqual(provenance["observedAt"], later_issued)
                self.assertEqual(
                    provenance["observedAtSource"],
                    "cached_previous_refresh_issue_timestamp")
                self.assertEqual(provenance["availableAt"], later_issued)
                self.assertFalse(provenance["freshAtRefresh"])
                self.assertTrue(provenance["officialLeagueApiObserved"])
                self.assertTrue(provenance["verifiedAtObservation"])
                self.assertFalse(provenance["verifiedAtRefresh"])
                self.assertFalse(provenance["strictPointInTime"])
                self.assertFalse(provenance["scoringSourceVerified"])
                self.assertTrue(provenance["fallback"])
                self.assertEqual(provenance["scoringWeightsSha256"],
                                 weights_hash)
                self.assertEqual(provenance["scoringVersion"],
                                 scoring_version(weights))
                self.assertEqual(provenance["leagueId"], "L")
                self.assertEqual(provenance["season"], "2026")
                self.assertEqual(provenance["rosterId"], "7")
                self.assertEqual(
                    provenance["sourceIdentity"]["cachedObservedAt"],
                    first_issued)
                self.assertIn(CACHED_LABEL,
                              provenance["approximationLabels"])
                self.assertEqual(len(captured), 1)
                forecast_prov = captured[0]
                self.assertEqual(forecast_prov["sourceClass"],
                                 "dated_cached_fallback_settings")
                self.assertFalse(forecast_prov["strictPointInTime"])
                self.assertFalse(forecast_prov["freshAtRefresh"])
                self.assertEqual(forecast_prov["observedAt"], first_issued)
                self.assertEqual(
                    forecast_prov["liveLeagueApiObservation"]["observedAt"],
                    first_issued)
                self.assertTrue(
                    forecast_prov["liveLeagueApiObservation"]["staleFallback"])
                self.assertEqual(forecast_prov["approximation"], CACHED_LABEL)
                resolved, meta = replay_origin.EvidenceIndex(db).scoring_at(
                    "2026-12-12T12:00:00+00:00", league="L",
                    season="2026", roster="7")
                self.assertEqual(resolved, weights)
                self.assertEqual(meta["scoringSourceClass"],
                                 "dated_cached_fallback_settings")
                self.assertEqual(
                    meta["configurationClass"],
                    "cached_previous_online_scoring_fallback")
                self.assertEqual(meta["observedAt"], first_issued)
                self.assertEqual(meta["availability"],
                                 "stale_cached_fallback")
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertTrue(meta["officialLeagueApiObserved"])
                self.assertTrue(meta["verifiedAtObservation"])
                self.assertFalse(meta["verifiedAtRefresh"])
                self.assertEqual(meta["scoringWeightsSha256"], weights_hash)
                self.assertEqual(meta["provenanceConflicts"], [])
            finally:
                db.close()

    def test_later_online_fetch_and_publication_are_visible_only_at_publication(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db = connect(tmp / "later-online.db")
            try:
                fixture = build_refresh_fixture(db)
                archive_dir = tmp / "empty-archive"
                archive_dir.mkdir()
                http_json, latest_injuries = _online_seams(db)
                weights = _normalized(fixture["settings"]["scoring_settings"])
                model_cutoff = fixture["issued"]
                observed_and_published = "2026-12-11T12:00:00+00:00"
                with _capture_refresh_evidence() as captured:
                    _run_refresh(
                        db, fixture, model_cutoff, offline=False,
                        league_inputs=mock.Mock(return_value=(
                            fixture["settings"], fixture["rosters"],
                            fixture["directory"], "owner1")),
                        archive_dir=archive_dir, http_json=http_json,
                        latest_injuries=latest_injuries,
                        clock=observed_and_published)
                snapshot = service.snapshot(db, "L", "7")
                self.assertEqual(snapshot["issuedAt"], model_cutoff)
                publication = snapshot["publication"]
                self.assertEqual(publication["modelCutoffAt"], model_cutoff)
                self.assertEqual(publication["requestStartedAt"],
                                 observed_and_published)
                self.assertEqual(publication["computedAt"],
                                 observed_and_published)
                self.assertEqual(publication["publishedAt"],
                                 observed_and_published)
                self.assertTrue(publication["availabilityVerified"])
                sleeper_source = snapshot["sources"]["sleeper"]
                self.assertEqual(sleeper_source["status"], "ok")
                self.assertEqual(sleeper_source["fetchedAt"],
                                 observed_and_published)
                self.assertEqual(sleeper_source["observedAt"],
                                 observed_and_published)
                provenance = snapshot["scoringProvenance"]
                self.assertEqual(provenance["sourceClass"],
                                 "fresh_official_league_api")
                self.assertEqual(provenance["observedAt"],
                                 observed_and_published)
                self.assertNotEqual(provenance["observedAt"], model_cutoff)
                self.assertTrue(provenance["strictPointInTime"])
                self.assertTrue(provenance["scoringSourceVerified"])
                self.assertEqual(len(captured), 1)
                self.assertEqual(captured[0]["observedAt"],
                                 observed_and_published)
                index = replay_origin.EvidenceIndex(db)
                # The later observation and its durable publication are not
                # visible to an origin even after the model cutoff but before
                # actual publication.
                resolved, meta = index.scoring_at(
                    "2026-12-11T11:59:59+00:00", league="L",
                    season="2026", roster="7")
                self.assertIsNone(resolved)
                self.assertEqual(meta["source"], "unavailable")
                self.assertEqual(meta["selectionReason"],
                                 "NO_SNAPSHOT_PUBLISHED_AT_ORIGIN")
                resolved, meta = index.scoring_at(
                    observed_and_published, league="L", season="2026",
                    roster="7")
                self.assertEqual(resolved, weights)
                self.assertEqual(meta["snapshotIssuedAt"], model_cutoff)
                self.assertEqual(meta["observedAt"], observed_and_published)
            finally:
                db.close()

    def test_saved_fallback_after_online_failure_is_labeled_saved(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db = connect(tmp / "saved-fallback.db")
            try:
                fixture = build_refresh_fixture(db)
                archive_dir = tmp / "empty-archive"
                archive_dir.mkdir()
                http_json, latest_injuries = _online_seams(db)
                saved = (fixture["settings"], fixture["rosters"],
                         fixture["directory"], "owner1")
                publication_time = "2026-12-10T18:30:00+00:00"
                with _capture_refresh_evidence() as captured, \
                        mock.patch.object(sources, "saved_inputs",
                                          return_value=saved):
                    _run_refresh(
                        db, fixture, fixture["issued"], offline=False,
                        league_inputs=mock.Mock(
                            side_effect=OSError("network down")),
                        archive_dir=archive_dir,
                        http_json=mock.Mock(
                            side_effect=OSError("network down")),
                        latest_injuries=latest_injuries,
                        clock=publication_time)
                snapshot = service.snapshot(db, "L", "7")
                publication = snapshot["publication"]
                self.assertEqual(publication["modelCutoffAt"],
                                 fixture["issued"])
                self.assertEqual(publication["publishedAt"],
                                 publication_time)
                self.assertTrue(publication["availabilityVerified"])
                self.assertEqual(snapshot["sources"]["sleeper"]["status"],
                                 "saved")
                self.assertIsNone(snapshot["sources"]["sleeper"]["fetchedAt"])
                provenance = snapshot["scoringProvenance"]
                self.assertEqual(provenance["sourceClass"],
                                 "saved_offline_settings")
                self.assertEqual(
                    provenance["source"],
                    "saved_offline_league_settings_fallback")
                self.assertEqual(provenance["availability"],
                                 "saved_offline_fallback")
                self.assertIsNone(provenance["observedAt"])
                self.assertFalse(provenance["freshAtRefresh"])
                self.assertFalse(provenance["officialLeagueApiObserved"])
                self.assertFalse(provenance["strictPointInTime"])
                self.assertTrue(provenance["fallback"])
                self.assertIn(SAVED_LABEL,
                              provenance["approximationLabels"])
                self.assertIn(SAVED_FALLBACK_LABEL,
                              provenance["approximationLabels"])
                self.assertEqual(len(captured), 1)
                self.assertEqual(captured[0]["sourceClass"],
                                 "saved_offline_settings")
                self.assertFalse(captured[0]["strictPointInTime"])
                index = replay_origin.EvidenceIndex(db)
                # Undated saved settings stay unavailable to an origin after
                # the model cutoff but before the snapshot's actual durable
                # publication.
                resolved, meta = index.scoring_at(
                    "2026-12-10T18:15:00+00:00", league="L",
                    season="2026", roster="7")
                self.assertIsNone(resolved)
                self.assertEqual(meta["source"], "unavailable")
                self.assertEqual(meta["selectionReason"],
                                 "NO_SNAPSHOT_PUBLISHED_AT_ORIGIN")
                resolved, meta = index.scoring_at(
                    "2026-12-11T12:00:00+00:00", league="L",
                    season="2026", roster="7")
                self.assertEqual(
                    resolved, _normalized(fixture["settings"]["scoring_settings"]))
                self.assertEqual(meta["scoringSourceClass"],
                                 "saved_offline_settings")
                self.assertEqual(meta["availability"],
                                 "saved_offline_fallback")
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
            finally:
                db.close()


class OriginScoringResolutionTest(unittest.TestCase):
    def test_future_known_scoring_change_and_scoped_league_season_configs(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "scope.db")
            try:
                weights_a = {"pts": 1.0, "ast": 1.0}
                weights_b = {"pts": 2.5, "ast": 0.5}
                weights_c = {"pts": 1.5, "ast": 2.0}
                t1 = "2026-12-02T12:00:00+00:00"
                t2 = "2026-12-06T12:00:00+00:00"
                _insert_scoring_snapshot(
                    db, "league-1", "R1", t1, weights_a, "2026")
                _insert_scoring_snapshot(
                    db, "league-1", "R1", t2, weights_b, "2026")
                _insert_scoring_snapshot(
                    db, "league-2", "R2", t2, weights_c, "2027")
                index = replay_origin.EvidenceIndex(db)
                before_weights, before = index.scoring_at(
                    "2026-12-04T12:00:00+00:00", league="league-1",
                    season="2026", roster="R1")
                self.assertEqual(before_weights, weights_a)
                self.assertEqual(before["snapshotIssuedAt"], t1)
                self.assertEqual(before["scoringWeightsSha256"],
                                 replay_origin.scoring_weights_sha256(
                                     weights_a))
                self.assertEqual(before["scoringSourceClass"],
                                 "saved_offline_settings")
                self.assertFalse(before["strictPointInTime"])
                self.assertIsNone(before["observedAt"])
                after_weights, after = index.scoring_at(
                    "2026-12-08T12:00:00+00:00", league="league-1",
                    season="2026", roster="R1")
                self.assertEqual(after_weights, weights_b)
                self.assertEqual(after["snapshotIssuedAt"], t2)
                self.assertEqual(after["scoringWeightsSha256"],
                                 replay_origin.scoring_weights_sha256(
                                     weights_b))
                self.assertNotEqual(
                    before["scoringWeightsSha256"],
                    after["scoringWeightsSha256"])
                self.assertFalse(after["strictPointInTime"])
                self.assertIsNone(after["observedAt"])
                other_weights, other = index.scoring_at(
                    "2026-12-08T12:00:00+00:00", league="league-2",
                    season="2027", roster="R2")
                self.assertEqual(other_weights, weights_c)
                self.assertEqual(other["leagueId"], "league-2")
                self.assertEqual(other["season"], "2027")
                self.assertEqual(other["rosterId"], "R2")
                self.assertEqual(other["scoringSourceClass"],
                                 "saved_offline_settings")
                self.assertEqual(other["scoringWeightsSha256"],
                                 replay_origin.scoring_weights_sha256(
                                     weights_c))
                self.assertFalse(other["strictPointInTime"])
                fallback, fallback_meta = index.scoring_at(
                    "2026-12-08T12:00:00+00:00", league="league-1",
                    season="2027", roster="R1",
                    fallback_weights={"pts": 9.0})
                self.assertEqual(fallback, {"pts": 9.0})
                self.assertEqual(fallback_meta["scoringSourceClass"],
                                 "predeclared_fallback_weights")
                self.assertFalse(fallback_meta["strictPointInTime"])
                self.assertFalse(fallback_meta["scoringSourceVerified"])
                self.assertEqual(
                    fallback_meta["selectionReason"],
                    "NO_SNAPSHOT_FOR_REQUESTED_SEASON")
            finally:
                db.close()

    def test_fixed_alternate_scoring_and_untrusted_refresh_claim_rejected(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "alternate.db")
            try:
                index = replay_origin.EvidenceIndex(db)
                alternate = {"pts": 4.0, "ast": 2.0, "stl": 1.5}
                weights_hash = replay_origin.scoring_weights_sha256(alternate)
                evidence = index.evidence(
                    "2026-12-02T12:00:00+00:00",
                    target_date="2026-12-02",
                    scoring_weights=alternate,
                    scoring_provenance={
                        "source": "fixed_alternate_scoring",
                        "mode": "fixed_alternate_scoring",
                        "userAuthorized": True,
                        "authorizedBy": "user",
                        "authorization": "explicit_fixed_alternate",
                    },
                    league="L", season="2026", roster="7",
                    calibration_mode="none", include_team=False,
                    include_role_events=False, include_injuries=False,
                    include_schedule=False)
                self.assertEqual(evidence["scoring"], alternate)
                meta = evidence["scoringProvenance"]
                self.assertEqual(meta["sourceClass"],
                                 "fixed_alternate_scoring")
                self.assertEqual(meta["scoringSourceClass"],
                                 "fixed_alternate_scoring")
                self.assertEqual(meta["source"], "fixed_alternate_scoring")
                self.assertEqual(meta["configurationClass"],
                                 "explicit_alternate_scoring")
                self.assertEqual(meta["availability"],
                                 "fixed_alternate_scoring")
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertFalse(meta["officialLeagueApiObserved"])
                self.assertFalse(meta["freshAtRefresh"])
                self.assertFalse(meta["verifiedAtObservation"])
                self.assertFalse(meta["verifiedAtRefresh"])
                self.assertIsNone(meta["observedAt"])
                self.assertIsNone(meta["availableAt"])
                self.assertFalse(meta["provenanceAvailable"])
                self.assertEqual(meta["requestedLeague"], "L")
                self.assertEqual(meta["requestedSeason"], "2026")
                self.assertEqual(meta["requestedRoster"], "7")
                self.assertEqual(meta["scoringWeightsSha256"], weights_hash)
                self.assertEqual(meta["scoringVersion"],
                                 scoring_version(alternate))
                self.assertTrue(
                    meta["scoringSourceIdentity"]["userAuthorized"])
                self.assertTrue(meta["scoringSourceIdentity"]["fixedAlternate"])
                self.assertEqual(
                    meta["suppliedProvenance"]["authorizedBy"], "user")
                self.assertEqual(meta["approximation"],
                                 "EXPLICIT_ALTERNATE_SCORING_CONFIGURATION")
                self.assertFalse(meta["strictClaimRejected"])
                # A caller-supplied record claiming fresh official observation
                # is not trusted outside the refresh builder.
                forged = _provenance_record(
                    "L", "7", "2026", alternate,
                    "2026-12-02T12:00:00+00:00",
                    source_class="fresh_official_league_api",
                    observed_at="2026-12-02T12:00:00+00:00",
                    observed_at_source="refresh_issue_timestamp",
                    fresh_at_refresh=True,
                    official_league_api_observed=True,
                    verified_at_observation=True,
                    verified_at_refresh=True,
                    strict_point_in_time=True)
                forged_evidence = index.evidence(
                    "2026-12-02T12:00:00+00:00",
                    target_date="2026-12-02",
                    scoring_weights=alternate,
                    scoring_provenance=forged,
                    league="L", season="2026", roster="7",
                    calibration_mode="none", include_team=False,
                    include_role_events=False, include_injuries=False,
                    include_schedule=False)
                forged_meta = forged_evidence["scoringProvenance"]
                self.assertEqual(forged_evidence["scoring"], alternate)
                self.assertEqual(forged_meta["sourceClass"],
                                 "fixed_alternate_scoring")
                self.assertFalse(forged_meta["strictPointInTime"])
                self.assertFalse(forged_meta["scoringSourceVerified"])
                self.assertFalse(forged_meta["provenanceAvailable"])
                self.assertFalse(forged_meta["officialLeagueApiObserved"])
                self.assertTrue(forged_meta["strictClaimRejected"])
                self.assertEqual(
                    forged_meta["approximation"],
                    "EXPLICIT_SCORING_STRICT_CLAIM_UNVERIFIED")
                self.assertFalse(forged_evidence["strictProspective"])
            finally:
                db.close()

    def test_legacy_snapshot_weights_reproducible_but_provenance_unverified(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "legacy.db")
            try:
                weights = {"pts": 1.0, "reb": 1.2}
                issued = "2026-12-02T12:00:00+00:00"
                _insert_scoring_snapshot(
                    db, "L", "7", issued, weights, "2026",
                    include_provenance=False)
                index = replay_origin.EvidenceIndex(db)
                resolved, meta = index.scoring_at(
                    "2026-12-04T12:00:00+00:00", league="L",
                    season="2026", roster="7")
                self.assertEqual(resolved, weights)
                self.assertEqual(meta["scoringWeightsSha256"],
                                 replay_origin.scoring_weights_sha256(weights))
                self.assertEqual(meta["scoringVersion"],
                                 scoring_version(weights))
                self.assertEqual(meta["source"], "origin_snapshot")
                self.assertEqual(meta["scoringMode"], "origin_snapshot")
                self.assertEqual(meta["configurationClass"],
                                 "historical_origin_snapshot")
                # Legacy C24 compatibility: snapshot selection strictness is
                # unchanged, while D26 verification metadata makes clear that
                # the scoring source itself was not preserved/verified.
                self.assertTrue(meta["strictPointInTime"])
                self.assertFalse(meta["provenanceAvailable"])
                self.assertIsNone(meta["scoringSource"])
                self.assertEqual(meta["scoringSourceClass"],
                                 "legacy_snapshot_unverified")
                self.assertEqual(meta["availability"],
                                 "legacy_snapshot_unverified")
                self.assertEqual(meta["scoringProvenanceStatus"],
                                 "legacy_snapshot_missing_scoring_provenance")
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertIsNone(meta["observedAt"])
                self.assertEqual(meta["provenanceConflicts"], [])
                evidence = index.evidence(
                    "2026-12-04T12:00:00+00:00",
                    target_date="2026-12-04", league="L",
                    season="2026", roster="7", calibration_mode="none",
                    include_team=False, include_role_events=False,
                    include_injuries=False, include_schedule=False)
                self.assertEqual(evidence["scoring"], weights)
                self.assertEqual(
                    evidence["scoringProvenance"]["scoringSourceClass"],
                    "legacy_snapshot_unverified")
                self.assertFalse(
                    evidence["scoringProvenance"]["scoringSourceVerified"])
                # Weights remain usable for threshold/grade replay regardless
                # of the missing source verification.
                result = thresholds.forecast_statistics(
                    [10.0, 12.0, 14.0], [20.0, 25.0, 30.0],
                    scoring_version=scoring_version(weights),
                    model_version="m1", issued_at=issued)
                self.assertEqual(result["coverage"], "available")
                self.assertEqual(result["scoringVersion"],
                                 scoring_version(weights))
            finally:
                db.close()

    def test_legacy_snapshot_sleeper_status_inferred_conservatively(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "legacy-inferred.db")
            try:
                issued = "2026-12-02T12:00:00+00:00"
                earlier = "2026-12-01T12:00:00+00:00"
                weights = {"pts": 1.0}
                _insert_scoring_snapshot(
                    db, "L-saved", "R", issued, weights, "2026",
                    include_provenance=False,
                    body_overrides={"sources": {
                        "sleeper": {"status": "saved", "fetchedAt": None}},
                        "issuedAt": issued})
                _insert_scoring_snapshot(
                    db, "L-online", "R", issued, weights, "2026",
                    include_provenance=False,
                    body_overrides={"sources": {
                        "sleeper": {"status": "ok",
                                    "fetchedAt": issued}},
                        "issuedAt": issued})
                _insert_scoring_snapshot(
                    db, "L-stale", "R", issued, weights, "2026",
                    include_provenance=False,
                    body_overrides={"sources": {
                        "sleeper": {"status": "stale",
                                    "fetchedAt": earlier}},
                        "issuedAt": issued})
                _insert_scoring_snapshot(
                    db, "L-ok-no-time", "R", issued, weights, "2026",
                    include_provenance=False,
                    body_overrides={"sources": {
                        "sleeper": {"status": "ok", "fetchedAt": None}},
                        "issuedAt": issued})
                index = replay_origin.EvidenceIndex(db)
                origin = "2026-12-03T12:00:00+00:00"
                resolved, meta = index.scoring_at(
                    origin, league="L-saved", season="2026", roster="R")
                self.assertEqual(resolved, weights)
                self.assertFalse(meta["provenanceAvailable"])
                self.assertTrue(meta["provenanceInferred"])
                self.assertEqual(meta["scoringSourceClass"],
                                 "saved_offline_settings")
                self.assertEqual(meta["availability"], "saved_offline")
                self.assertIsNone(meta["observedAt"])
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertIn(SAVED_LABEL, meta["approximationLabels"])
                resolved, meta = index.scoring_at(
                    origin, league="L-online", season="2026", roster="R")
                self.assertEqual(resolved, weights)
                self.assertFalse(meta["provenanceAvailable"])
                self.assertTrue(meta["provenanceInferred"])
                self.assertEqual(meta["scoringSourceClass"],
                                 "fresh_official_league_api")
                self.assertEqual(meta["observedAt"], issued)
                self.assertEqual(meta["availability"],
                                 "fresh_official_observation")
                self.assertTrue(meta["strictPointInTime"])
                self.assertTrue(meta["scoringSourceVerified"])
                self.assertEqual(meta["provenanceConflicts"], [])
                resolved, meta = index.scoring_at(
                    origin, league="L-stale", season="2026", roster="R")
                self.assertEqual(resolved, weights)
                self.assertTrue(meta["provenanceInferred"])
                self.assertEqual(meta["scoringSourceClass"],
                                 "dated_cached_fallback_settings")
                self.assertEqual(meta["observedAt"], earlier)
                self.assertEqual(meta["availability"],
                                 "stale_cached_fallback")
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertTrue(meta["officialLeagueApiObserved"])
                self.assertTrue(meta["verifiedAtObservation"])
                self.assertIn(CACHED_LABEL, meta["approximationLabels"])
                resolved, meta = index.scoring_at(
                    origin, league="L-ok-no-time", season="2026",
                    roster="R")
                self.assertEqual(resolved, weights)
                self.assertTrue(meta["provenanceInferred"])
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertIn("LEGACY_SLEEPER_STATUS_OK_WITHOUT_FETCHED_AT",
                              meta["provenanceConflicts"])
            finally:
                db.close()

    def test_conflicting_or_tampered_snapshot_scoring_provenance_stays_reproducible(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "conflicts.db")
            try:
                issued = "2026-12-02T12:00:00+00:00"
                weights = {"pts": 1.0}
                weights_hash = replay_origin.scoring_weights_sha256(weights)
                record = _provenance_record(
                    "L-hash", "R-hash", "2026", weights, issued)
                record["scoringWeightsSha256"] = "0" * 64
                _insert_scoring_snapshot(
                    db, "L-hash", "R-hash", issued, weights, "2026",
                    record=record)
                index = replay_origin.EvidenceIndex(db)
                resolved, meta = index.scoring_at(
                    "2026-12-03T12:00:00+00:00", league="L-hash",
                    season="2026", roster="R-hash")
                self.assertEqual(resolved, weights)
                self.assertEqual(meta["scoringWeightsSha256"], weights_hash)
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertIn("SCORING_WEIGHTS_SHA256_MISMATCH",
                              meta["provenanceConflicts"])
                self.assertEqual(meta["scoringProvenanceStatus"],
                                 "provenance_conflict_unverified")
                self.assertIn("SNAPSHOT_SCORING_PROVENANCE_CONFLICT",
                              meta["approximationLabels"])

                strict_claim = _provenance_record(
                    "L-strict", "R-strict", "2026", weights, issued)
                strict_claim["strictPointInTime"] = True
                _insert_scoring_snapshot(
                    db, "L-strict", "R-strict", issued, weights, "2026",
                    record=strict_claim)
                resolved, meta = replay_origin.EvidenceIndex(db).scoring_at(
                    "2026-12-03T12:00:00+00:00", league="L-strict",
                    season="2026", roster="R-strict")
                self.assertEqual(resolved, weights)
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertIn("SCORING_PROVENANCE_STRICT_CLAIM_UNVERIFIED",
                              meta["provenanceConflicts"])
                self.assertIn("SCORING_PROVENANCE_STRICT_CLAIM_UNVERIFIED",
                              meta["approximationLabels"])

                incomplete = _provenance_record(
                    "L-fresh", "R-fresh", "2026", weights, issued,
                    source_class="fresh_official_league_api",
                    observed_at=issued,
                    observed_at_source="refresh_issue_timestamp",
                    fresh_at_refresh=True,
                    official_league_api_observed=True,
                    verified_at_observation=True,
                    verified_at_refresh=True,
                    strict_point_in_time=True)
                incomplete["observedAt"] = None
                _insert_scoring_snapshot(
                    db, "L-fresh", "R-fresh", issued, weights, "2026",
                    record=incomplete)
                resolved, meta = replay_origin.EvidenceIndex(db).scoring_at(
                    "2026-12-03T12:00:00+00:00", league="L-fresh",
                    season="2026", roster="R-fresh")
                self.assertEqual(resolved, weights)
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertIn("FRESH_SCORING_PROVENANCE_INCOMPLETE",
                              meta["provenanceConflicts"])

                scope_conflict = _provenance_record(
                    "L-scope", "R-scope", "2026", weights, issued)
                scope_conflict["leagueId"] = "OTHER"
                scope_conflict["season"] = "2025"
                scope_conflict["rosterId"] = "OTHER-ROSTER"
                _insert_scoring_snapshot(
                    db, "L-scope", "R-scope", issued, weights, "2026",
                    record=scope_conflict)
                resolved, meta = replay_origin.EvidenceIndex(db).scoring_at(
                    "2026-12-03T12:00:00+00:00", league="L-scope",
                    season="2026", roster="R-scope")
                self.assertEqual(resolved, weights)
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                for code in ("SCORING_LEAGUE_SCOPE_MISMATCH",
                             "SCORING_SEASON_SCOPE_MISMATCH",
                             "SCORING_ROSTER_SCOPE_MISMATCH"):
                    self.assertIn(code, meta["provenanceConflicts"])
            finally:
                db.close()

    def test_saved_snapshots_are_scorable_with_stable_scorecard_grouping(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "scorecard.db")
            try:
                issued = "2026-12-02T12:00:00+00:00"
                game_a, player_a, version_a = _scorecard_snapshot(
                    db, "score-a", "2026", {"pts": 1.0}, issued)
                game_b, player_b, version_b = _scorecard_snapshot(
                    db, "score-b", "2027", {"pts": 2.0}, issued)
                game_c, player_c, version_c = _scorecard_snapshot(
                    db, "score-legacy", "2026", {"pts": 3.0}, issued,
                    legacy=True)
                self.assertNotEqual(version_a, version_b)
                self.assertNotEqual(version_a, version_c)
                self.assertNotEqual(version_b, version_c)
                _save_appearances(
                    db, [
                        appearance_row(game_a, "2026-12-03",
                                       player=player_a, pts=22),
                        appearance_row(game_b, "2026-12-03",
                                       player=player_b, pts=22),
                        appearance_row(game_c, "2026-12-03",
                                       player=player_c, pts=22),
                    ],
                    "2026-12-04T12:00:00+00:00")
                db.commit()
                stamp = "2026-12-06T00:00:00+00:00"
                for league in ("score-a", "score-b", "score-legacy"):
                    written = update_scorecard(db, league, now=stamp)
                    self.assertEqual(written["written"], 1)
                card_a = scorecard(db, "score-a", as_of=stamp)
                card_b = scorecard(db, "score-b", as_of=stamp)
                card_c = scorecard(db, "score-legacy", as_of=stamp)
                for card, version, league in (
                        (card_a, version_a, "score-a"),
                        (card_b, version_b, "score-b"),
                        (card_c, version_c, "score-legacy")):
                    self.assertEqual(card["recordCount"], 1)
                    self.assertEqual(len(card["models"]), 1)
                    model = card["models"][0]
                    self.assertEqual(model["scoringVersion"], version)
                    self.assertEqual(model["modelVersion"], "m1")
                # Repeated reads are stable and group by the distinct scoring
                # configuration identity of each saved snapshot.
                self.assertEqual(
                    scorecard(db, "score-a", as_of=stamp)["models"],
                    card_a["models"])
                self.assertEqual(
                    scorecard(db, "score-b", as_of=stamp)["models"],
                    card_b["models"])
                self.assertNotEqual(
                    card_a["models"][0]["scoringVersion"],
                    card_b["models"][0]["scoringVersion"])
                # The saved offline snapshot still resolves its exact weights
                # for later threshold replay, labelled saved and unverified.
                resolved, meta = replay_origin.EvidenceIndex(db).scoring_at(
                    "2026-12-06T00:00:00+00:00", league="score-a",
                    season="2026", roster="7")
                self.assertEqual(resolved, {"pts": 1.0})
                self.assertEqual(meta["scoringSourceClass"],
                                 "saved_offline_settings")
                self.assertFalse(meta["strictPointInTime"])
                self.assertFalse(meta["scoringSourceVerified"])
                self.assertEqual(meta["scoringWeightsSha256"],
                                 replay_origin.scoring_weights_sha256(
                                     {"pts": 1.0}))
                # Legacy snapshot weights remain scorable as well.
                legacy_weights, legacy_meta = (
                    replay_origin.EvidenceIndex(db).scoring_at(
                        "2026-12-06T00:00:00+00:00", league="score-legacy",
                        season="2026", roster="7"))
                self.assertEqual(legacy_weights, {"pts": 3.0})
                self.assertEqual(legacy_meta["scoringSourceClass"],
                                 "legacy_snapshot_unverified")
                self.assertFalse(legacy_meta["scoringSourceVerified"])
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
