"""Shared point-in-time origin evidence, versioned artifacts and replay path.

A forecast origin is the instant at which all forecast inputs are frozen.  This
module turns an origin into the evidence a forecast may consume and is shared
by the live refresh path and every replay/validation surface:

* player appearances, resolving ``appearance_revisions`` known by the origin,
* team-game context rows, resolving ``team_game_revisions`` and availability
  times known by the origin,
* role events, injury reports, opportunity features, schedule and boundary
  revisions, league scoring weights and fitted artifacts (calibration map, role
  HMM, role priors, closing model).

Every fitted artifact carries its model/scoring version, its training-data
cutoff and its availability time.  An origin may only consume an artifact whose
inclusive training cutoff is strictly before the origin's information cutoff
(the known-date bound below) and whose availability time is not after the
origin.  If no archived vintage exists, the caller either fits an explicitly
labelled retrospective prefix model on earlier known rows or receives an
explicitly labelled uncalibrated fallback.  Missing evidence and deliberate
ablations are reported in separate fields and are never silently filled with
later vintages.

The conservative date-level rule (``NOON_UTC_RULE``) is:

* origins at/after 12:00 UTC may use completed games dated strictly before the
  UTC date;
* earlier origins may only use games dated strictly before the UTC date minus
  one day.

This excludes same-day games that finish after an issue time, including games
that cross ET/UTC midnight.  Outcomes are loaded separately by
:func:`load_outcomes` for grading only and never enter origin evidence.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import sqlite3
from bisect import bisect_left
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import closing as closing_model
from . import form as form_model
from . import player_schedule as player_schedule_model
from . import revision_store
from . import role_events as role_event_store
from . import schedule as schedule_model
from . import sources as sources_model
from .context import TeamHistory
from .model import (SIMULATION_SEED_VERSION, VERSION, forecast as _model_forecast,
                    make_profile, scoring_version)

ORIGIN_VERSION = "origin-evidence-1"
ORIGIN_IDENTITY_VERSION = "origin-identity-1"
INJURY_REPLAY_POLICY_VERSION = "pit-injury-replay-1"
INJURY_REPLAY_MODES = ("durable_strict", "legacy_retrospective_diagnostic")
ARTIFACT_SCHEMA_VERSION = 1
KNOWN_FIT_KINDS = ("calibration", "form_hmm", "role_priors", "closing_model")
# Shared point-in-time cutoff and fit-manifest contracts (assignment A01a).
# ORIGIN_VERSION above is the existing evidence-builder version number and is
# intentionally kept stable so published component bundles/fixtures remain
# readable; the cutoff semantics below are versioned separately.
CUTOFF_CONTRACT_VERSION = "pit-cutoff-1"
FIT_MANIFEST_VERSION = "pit-fit-manifest-1"
FIT_MANIFEST_PLACEHOLDER_STATUS = "placeholder_non_point_in_time"
FIT_TYPES = ("retrospective_reconstruction", "contemporaneous_saved_artifact")
FIT_ARTIFACT_ROLES = (
    "component", "calibration_transform", "threshold_grid",
    "feature_imputer", "dispersion_reference", "donor_reference",
    "ensemble_weights", "preprocessing",
)
PLACEHOLDER_FIT_CUTOFF_SENTINELS = (
    "unspecified", "unfitted", "fixture_mock_no_training_split",
)
AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES = (
    "recorded_observation", "verified_publication", "verified_source_artifact",
)
INPUT_EVIDENCE_QUALITIES = AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES + (
    "derived_conservative_bound", "date_level_approximation", "unknown",
)
NOON_UTC_RULE = (
    "at origins >=12:00 UTC games dated strictly before the UTC date are known; "
    "earlier origins only know games dated strictly before UTC date minus one day"
)
# Default frozen league weights used only when no origin snapshot exists; any
# fallback use is labelled as an approximation by the evidence builder.
PRELIMINARY_WEIGHTS = {
    "pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0,
    "to": -1.0, "fg3m": 0.5, "oreb": 0.2, "dreb": 0.8,
}
DEFAULT_DECLARED_METRICS = (
    "crps", "medianMae", "coverage50", "width50", "coverage80", "width80",
    "meanStrictBeatBrier", "referenceStrictBeatBrier",
)


# ---------------------------------------------------------------------------
# Serialization and time helpers

def pack(value):
    return gzip.compress(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                                    allow_nan=False).encode(), compresslevel=4, mtime=0)


def unpack(value):
    return json.loads(gzip.decompress(value))


def parse_timestamp(value):
    """Parse an explicit timestamp/date into an aware UTC datetime."""
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if not text:
            raise ValueError("empty timestamp")
        if len(text) == 10:
            dt = datetime.fromisoformat(text + "T00:00:00+00:00")
        else:
            if text.endswith(("Z", "z")):
                text = text[:-1] + "+00:00"
            dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def iso_timestamp(value):
    return parse_timestamp(value).isoformat()


def _date(value):
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _optional_timestamp(value):
    if value is None or str(value).strip() == "":
        return None
    try:
        return parse_timestamp(value)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# C24: league/season/roster scoped origin snapshot and calendar selection

SNAPSHOT_SCOPE_CONTRACT_VERSION = "c24-league-season-scope-1"


def _scope_text(value):
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _scope_season(value):
    """Normalize a requested/snapshot season; return (value, error)."""
    if value is None or str(value).strip() == "":
        return None, None
    try:
        return schedule_model.normalize_season(value), None
    except (TypeError, ValueError) as error:
        return None, str(error)


def nba_season_for_day(day):
    """Return the NBA season start-year label for a calendar date."""
    try:
        parsed = _date(day)
    except (TypeError, ValueError):
        return None
    return str(parsed.year if parsed.month >= 7 else parsed.year - 1)


def _scope_digest(value):
    try:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError):
        text = json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# D26: scoring configuration source provenance (refresh -> snapshot -> origin)

SCORING_SOURCE_PROVENANCE_VERSION = "d26-scoring-source-provenance-1"
SCORING_REFRESH_SOURCE_CLASSES = (
    "fresh_official_league_api",
    "saved_offline_settings",
    "dated_cached_fallback_settings",
)
SCORING_SOURCE_CLASSES = (
    *SCORING_REFRESH_SOURCE_CLASSES,
    "fixed_alternate_scoring",
    "legacy_snapshot_unverified",
    "predeclared_fallback_weights",
    "unavailable",
)
# Internal in-memory sentinel used by the refresh builder to declare that a
# structured scoring provenance record was produced from its own input
# resolution rather than supplied by an arbitrary caller.  Explicit caller
# weights/provenance remain non-strict (C24).
_SCORING_PROVENANCE_TRUST = object()
SCORING_SOURCE_APPROXIMATION_LABELS = {
    "saved_offline_settings":
        "SCORING_FROM_SAVED_OFFLINE_LEAGUE_SETTINGS_UNVERIFIED_AT_REFRESH",
    "dated_cached_fallback_settings":
        "SCORING_FROM_STALE_CACHED_LEAGUE_SETTINGS_FALLBACK",
    "fixed_alternate_scoring": "EXPLICIT_ALTERNATE_SCORING_CONFIGURATION",
    "predeclared_fallback_weights":
        "NO_ORIGIN_SNAPSHOT_FALLBACK_LEAGUE_WEIGHTS",
}
SAVED_SCORING_LABEL = SCORING_SOURCE_APPROXIMATION_LABELS[
    "saved_offline_settings"]
CACHED_SCORING_LABEL = SCORING_SOURCE_APPROXIMATION_LABELS[
    "dated_cached_fallback_settings"]


def scoring_weights_sha256(weights):
    """Canonical SHA-256 of normalized scoring weights (sorted keys)."""
    normalized = {}
    for key, value in (weights or {}).items():
        normalized[str(key)] = float(value)
    return _scope_digest({key: normalized[key] for key in sorted(normalized)})


def _canonical_optional_timestamp(value):
    parsed = _optional_timestamp(value)
    return parsed.isoformat() if parsed is not None else None


def _scoring_source_class_defaults(source_class):
    if source_class == "fresh_official_league_api":
        return {
            "source": "sleeper_league_api_league_settings",
            "mode": "live_league_api_scoring_observed_at_refresh",
            "configurationClass": "live_league_api_fixed_scoring_at_refresh",
            "availability": "fresh_official_observation",
            "strictEvidenceBasis": "fresh_official_league_api_observation",
        }
    if source_class == "saved_offline_settings":
        return {
            "source": "saved_offline_league_settings",
            "mode": "saved_offline_league_scoring",
            "configurationClass": "saved_offline_league_scoring_at_refresh",
            "availability": "saved_offline",
            "strictEvidenceBasis": "saved_offline_settings_not_observed_at_refresh",
        }
    if source_class == "dated_cached_fallback_settings":
        return {
            "source": "cached_previous_league_api_settings",
            "mode": "cached_previous_online_league_scoring_fallback",
            "configurationClass": "cached_previous_online_scoring_fallback",
            "availability": "stale_cached_fallback",
            "strictEvidenceBasis": "stale_cached_previous_observation_not_fresh",
        }
    if source_class == "fixed_alternate_scoring":
        return {
            "source": "fixed_alternate_scoring",
            "mode": "fixed_alternate_scoring",
            "configurationClass": "explicit_alternate_scoring",
            "availability": "fixed_alternate_scoring",
            "strictEvidenceBasis": "explicit_fixed_scoring_not_origin_snapshot",
        }
    if source_class == "predeclared_fallback_weights":
        return {
            "source": "predeclared_default_fallback",
            "mode": "predeclared_fallback",
            "configurationClass": "predeclared_fallback_weights",
            "availability": "predeclared_fallback",
            "strictEvidenceBasis": "predeclared_fallback_weights",
        }
    if source_class == "unavailable":
        return {
            "source": "unavailable",
            "mode": "unavailable",
            "configurationClass": "unavailable",
            "availability": "unavailable",
            "strictEvidenceBasis": "unavailable",
        }
    return {
        "source": None,
        "mode": None,
        "configurationClass": "historical_origin_snapshot",
        "availability": "legacy_snapshot_unverified",
        "strictEvidenceBasis": "legacy_snapshot_missing_scoring_provenance",
    }


def build_scoring_source_provenance(
        *, weights, source=None, source_class, mode=None,
        configuration_class=None, availability=None, observed_at=None,
        observed_at_source=None, available_at=None, fresh_at_refresh=False,
        official_league_api_observed=False, verified_at_observation=False,
        verified_at_refresh=False, strict_point_in_time=False,
        league_id=None, season=None, roster_id=None, requested_league=None,
        requested_season=None, requested_roster=None, source_identity=None,
        approximation_labels=(), fallback=False, extra=None):
    """Build a canonical D26 scoring source provenance record.

    The record carries the actual source category, original observation
    timestamp (when one exists), exact scoring weights hash/version, scope,
    source identity and availability.  It never promotes an offline/saved or
    stale record to a verified official league API observation.
    """
    defaults = _scoring_source_class_defaults(source_class)
    normalized_weights = {}
    for key, value in (weights or {}).items():
        normalized_weights[str(key)] = float(value)
    computed_version = (scoring_version(normalized_weights)
                        if normalized_weights else None)
    selected_season, season_error = _scope_season(season)
    if season_error:
        selected_season = None
    requested_season_value, _requested_error = _scope_season(requested_season)
    labels = []
    for label in list(approximation_labels or ()) + [
            SCORING_SOURCE_APPROXIMATION_LABELS.get(source_class)]:
        if label and str(label) not in labels:
            labels.append(str(label))
    if strict_point_in_time and not source_class == "fresh_official_league_api":
        strict_point_in_time = False
    record = {
        "contractVersion": SCORING_SOURCE_PROVENANCE_VERSION,
        "source": source if source is not None else defaults["source"],
        "sourceClass": source_class,
        "mode": mode if mode is not None else defaults["mode"],
        "configurationClass": (
            configuration_class if configuration_class is not None
            else defaults["configurationClass"]),
        "availability": (availability if availability is not None
                         else defaults["availability"]),
        "observedAt": _canonical_optional_timestamp(observed_at),
        "observedAtSource": observed_at_source,
        "availableAt": _canonical_optional_timestamp(available_at),
        "freshAtRefresh": bool(fresh_at_refresh),
        "officialLeagueApiObserved": bool(official_league_api_observed),
        "verifiedAtObservation": bool(verified_at_observation),
        "verifiedAtRefresh": bool(verified_at_refresh),
        "strictPointInTime": bool(strict_point_in_time),
        "strictEvidenceBasis": defaults["strictEvidenceBasis"],
        "scoringVersion": computed_version,
        "scoringWeightsSha256": scoring_weights_sha256(normalized_weights),
        "leagueId": _scope_text(league_id),
        "season": selected_season,
        "rosterId": _scope_text(roster_id),
        "requestedLeague": _scope_text(requested_league),
        "requestedSeason": requested_season_value,
        "requestedRoster": _scope_text(requested_roster),
        "sourceIdentity": (copy.deepcopy(source_identity)
                           if isinstance(source_identity, dict) else None),
        "approximationLabels": labels,
        "fallback": bool(fallback),
        "scoringSourceVerified": bool(
            strict_point_in_time
            and source_class == "fresh_official_league_api"
            and verified_at_observation and fresh_at_refresh),
    }
    if isinstance(extra, dict):
        for key, value in extra.items():
            if value is not None and key not in record:
                record[key] = copy.deepcopy(value)
    return record


def _embedded_scoring_raw(body):
    if not isinstance(body, dict):
        return None
    raw = body.get("scoringProvenance")
    if isinstance(raw, dict):
        return raw
    sources = body.get("sources")
    if isinstance(sources, dict):
        candidate = sources.get("scoring")
        if isinstance(candidate, dict):
            return candidate
    return None


def _normalize_embedded_scoring_provenance(
        body, *, weights, weights_hash, computed_version, league_id, season,
        roster_id, issued=None):
    """Validate and classify scoring provenance stored in a snapshot body."""
    raw = _embedded_scoring_raw(body)
    base = {
        "provenanceContractVersion": SCORING_SOURCE_PROVENANCE_VERSION,
        "provenanceAvailable": bool(raw),
        "provenanceInferred": False,
        "source": None,
        "sourceClass": "legacy_snapshot_unverified",
        "mode": None,
        "configurationClass": "historical_origin_snapshot",
        "availability": "legacy_snapshot_unverified",
        "observedAt": None,
        "observedAtSource": None,
        "availableAt": None,
        "freshAtRefresh": False,
        "officialLeagueApiObserved": False,
        "verifiedAtObservation": False,
        "verifiedAtRefresh": False,
        "scoringSourceVerified": False,
        "strictPointInTime": raw is None,
        "strictEvidenceBasis": "legacy_snapshot_missing_scoring_provenance",
        "scoringProvenanceStatus": (
            "legacy_snapshot_missing_scoring_provenance"
            if raw is None else "unknown"),
        "provenanceConflicts": [],
        "sourceIdentity": None,
        "approximationLabels": [],
        "embeddedScoringProvenance": (
            copy.deepcopy(raw) if raw is not None else None),
    }
    if raw is None:
        # Older snapshots have no scoring provenance record, but the same
        # snapshot already recorded its Sleeper input freshness in
        # sources.sleeper.  Use that stored evidence conservatively for old
        # artifacts (a saved/offline body is never certified as a live
        # official observation merely because the snapshot was published).
        sources = body.get("sources") if isinstance(body, dict) else None
        sleeper = sources.get("sleeper") if isinstance(sources, dict) else None
        if isinstance(sleeper, dict) and sleeper.get("status") is not None:
            status_text = str(sleeper.get("status") or "").strip().casefold()
            fetched_at = _canonical_optional_timestamp(
                sleeper.get("fetchedAt"))
            issued_at = _canonical_optional_timestamp(issued)
            if status_text == "saved":
                labels = [SAVED_SCORING_LABEL]
                return {
                    **base,
                    "provenanceInferred": True,
                    "source": "saved_offline_league_settings",
                    "sourceClass": "saved_offline_settings",
                    "mode": "saved_offline_league_scoring",
                    "configurationClass":
                        "saved_offline_league_scoring_inferred",
                    "availability": "saved_offline",
                    "observedAt": None,
                    "observedAtSource": "unavailable_saved_offline_file",
                    "availableAt": issued_at,
                    "strictPointInTime": False,
                    "strictEvidenceBasis":
                        "saved_offline_settings_not_observed_at_refresh",
                    "scoringProvenanceStatus": (
                        "saved_offline_inferred_from_snapshot_sleeper_source_status"),
                    "approximationLabels": labels,
                }
            if status_text == "stale":
                labels = [CACHED_SCORING_LABEL]
                return {
                    **base,
                    "provenanceInferred": True,
                    "source": "cached_previous_league_api_settings",
                    "sourceClass": "dated_cached_fallback_settings",
                    "mode": "cached_previous_online_league_scoring_fallback",
                    "configurationClass":
                        "cached_previous_online_scoring_fallback",
                    "availability": "stale_cached_fallback",
                    "observedAt": fetched_at,
                    "observedAtSource":
                        "snapshot_sleeper_source_fetchedAt",
                    "availableAt": issued_at,
                    "officialLeagueApiObserved": fetched_at is not None,
                    "verifiedAtObservation": fetched_at is not None,
                    "strictPointInTime": False,
                    "strictEvidenceBasis":
                        "stale_cached_previous_observation_not_fresh",
                    "scoringProvenanceStatus": (
                        "stale_cached_fallback_inferred_from_snapshot_sleeper_source_status"),
                    "approximationLabels": labels,
                }
            if status_text == "ok":
                if fetched_at is not None:
                    return {
                        **base,
                        "provenanceInferred": True,
                        "source": "sleeper_league_api_league_settings",
                        "sourceClass": "fresh_official_league_api",
                        "mode": "live_league_api_scoring_observed_at_refresh",
                        "configurationClass":
                            "live_league_api_fixed_scoring_at_refresh",
                        "availability": "fresh_official_observation",
                        "observedAt": fetched_at,
                        "observedAtSource":
                            "snapshot_sleeper_source_fetchedAt",
                        "availableAt": issued_at or fetched_at,
                        "freshAtRefresh": True,
                        "officialLeagueApiObserved": True,
                        "verifiedAtObservation": True,
                        "verifiedAtRefresh": True,
                        "strictPointInTime": True,
                        "scoringSourceVerified": True,
                        "strictEvidenceBasis":
                            "fresh_official_league_api_observation",
                        "scoringProvenanceStatus": (
                            "fresh_observation_inferred_from_snapshot_sleeper_source_status"),
                        "approximationLabels": [],
                    }
                return {
                    **base,
                    "provenanceInferred": True,
                    "sourceClass": "legacy_snapshot_unverified",
                    "strictPointInTime": False,
                    "scoringProvenanceStatus": (
                        "inferred_fresh_source_without_observation_timestamp_unverified"),
                    "provenanceConflicts": [
                        "LEGACY_SLEEPER_STATUS_OK_WITHOUT_FETCHED_AT"],
                }
        return base
    conflicts = base["provenanceConflicts"]

    def conflict(code):
        if code not in conflicts:
            conflicts.append(code)

    source_class = raw.get("sourceClass")
    if source_class not in SCORING_SOURCE_CLASSES:
        conflict("UNRECOGNIZED_SCORING_SOURCE_CLASS")
        source_class = "fixed_alternate_scoring" if (
            str(raw.get("configurationClass") or "")
            in {"explicit_alternate_scoring"}
            or str(raw.get("mode") or "") == "fixed_alternate_scoring") \
            else "legacy_snapshot_unverified"
    defaults = _scoring_source_class_defaults(source_class)
    raw_hash = raw.get("scoringWeightsSha256") or raw.get("weightsHash")
    if raw_hash not in (None, "") and str(raw_hash) != str(weights_hash):
        conflict("SCORING_WEIGHTS_SHA256_MISMATCH")
    raw_version = raw.get("scoringVersion")
    if (raw_version not in (None, "") and computed_version
            and str(raw_version) != str(computed_version)):
        conflict("SCORING_VERSION_MISMATCH")
    raw_league = _scope_text(raw.get("leagueId"))
    if (raw_league is not None and league_id is not None
            and raw_league != str(league_id)):
        conflict("SCORING_LEAGUE_SCOPE_MISMATCH")
    raw_season, _raw_season_error = _scope_season(raw.get("season"))
    if (raw_season is not None and season is not None
            and str(raw_season) != str(season)):
        conflict("SCORING_SEASON_SCOPE_MISMATCH")
    raw_roster = _scope_text(raw.get("rosterId"))
    if (raw_roster is not None and roster_id is not None
            and raw_roster != str(roster_id)):
        conflict("SCORING_ROSTER_SCOPE_MISMATCH")
    observed_raw = raw.get("observedAt")
    observed_at = _canonical_optional_timestamp(observed_raw)
    if observed_raw not in (None, "") and observed_at is None:
        conflict("SCORING_OBSERVED_AT_INVALID")
    observed_source = raw.get("observedAtSource")
    available_at = _canonical_optional_timestamp(raw.get("availableAt"))
    labels = []
    for label in raw.get("approximationLabels") or ():
        if label and str(label) not in labels:
            labels.append(str(label))
    class_label = SCORING_SOURCE_APPROXIMATION_LABELS.get(source_class)
    if class_label and class_label not in labels:
        labels.append(class_label)
    official = bool(raw.get("officialLeagueApiObserved"))
    verified_obs = bool(raw.get("verifiedAtObservation"))
    fresh_at_refresh = bool(raw.get("freshAtRefresh"))
    strict_derived = False
    status = "unverified"
    if source_class == "fresh_official_league_api":
        if (observed_at is not None and official and verified_obs
                and fresh_at_refresh):
            strict_derived = True
            status = "verified_official_league_api_observation"
        else:
            conflict("FRESH_SCORING_PROVENANCE_INCOMPLETE")
            status = "fresh_provenance_incomplete_unverified"
    elif source_class == "saved_offline_settings":
        strict_derived = False
        status = "saved_offline_unverified"
    elif source_class == "dated_cached_fallback_settings":
        strict_derived = False
        status = ("stale_cached_fallback_unverified"
                  if observed_at is not None
                  else "stale_cached_fallback_no_observation_time_unverified")
    elif source_class == "fixed_alternate_scoring":
        strict_derived = False
        status = "fixed_alternate_unverified"
    elif source_class == "legacy_snapshot_unverified":
        strict_derived = False
        status = "legacy_snapshot_unverified_provenance"
    else:
        strict_derived = False
        status = "unverified"
    declared_strict = bool(raw.get("strictPointInTime"))
    if declared_strict and not strict_derived:
        conflict("SCORING_PROVENANCE_STRICT_CLAIM_UNVERIFIED")
        if "SCORING_PROVENANCE_STRICT_CLAIM_UNVERIFIED" not in labels:
            labels.append("SCORING_PROVENANCE_STRICT_CLAIM_UNVERIFIED")
    if conflicts:
        strict_derived = False
        status = "provenance_conflict_unverified"
        if "SNAPSHOT_SCORING_PROVENANCE_CONFLICT" not in labels:
            labels.append("SNAPSHOT_SCORING_PROVENANCE_CONFLICT")
    source = raw.get("source")
    identity = raw.get("sourceIdentity")
    if not isinstance(identity, dict):
        identity = None
    return {
        **base,
        "source": str(source) if source not in (None, "") else None,
        "sourceClass": source_class,
        "mode": raw.get("mode") or raw.get("sourceMode") or defaults["mode"],
        "sourceMode": raw.get("sourceMode") or raw.get("mode") or defaults["mode"],
        "configurationClass": (
            raw.get("configurationClass") or defaults["configurationClass"]),
        "availability": raw.get("availability") or defaults["availability"],
        "observedAt": observed_at,
        "observedAtSource": (str(observed_source)
                             if observed_source not in (None, "") else None),
        "availableAt": available_at,
        "freshAtRefresh": fresh_at_refresh,
        "officialLeagueApiObserved": official,
        "verifiedAtObservation": verified_obs,
        "verifiedAtRefresh": bool(raw.get("verifiedAtRefresh")),
        "scoringSourceVerified": bool(strict_derived and not conflicts),
        "strictPointInTime": bool(strict_derived and not conflicts),
        "strictEvidenceBasis": defaults["strictEvidenceBasis"],
        "scoringProvenanceStatus": status,
        "provenanceConflicts": conflicts,
        "sourceIdentity": copy.deepcopy(identity) if identity else None,
        "approximationLabels": labels,
        "embeddedScoringProvenance": copy.deepcopy(raw),
    }


def _adjacent_season(left, right):
    """Return True when two season labels differ by at most one year."""
    try:
        return abs(int(left) - int(right)) <= 1
    except (TypeError, ValueError):
        return False


def _snapshot_digest(item):
    digest = item.get("digest") if isinstance(item, dict) else None
    if digest:
        return str(digest)
    body = item.get("body") if isinstance(item, dict) else item
    return _scope_digest(body)


def _snapshot_content_season(body):
    """Infer one season from validated stored snapshot content dates."""
    if not isinstance(body, dict):
        return None, []
    days = []
    week_map = body.get("scheduleWeeksByDate")
    if isinstance(week_map, dict):
        days.extend(str(key)[:10] for key in week_map)
    elif isinstance(week_map, list):
        for entry in week_map:
            if isinstance(entry, dict) and entry.get("date"):
                days.append(str(entry["date"])[:10])
    for key in ("forecasts", "results"):
        mapping = body.get(key)
        if isinstance(mapping, dict):
            for rows in mapping.values():
                if not isinstance(rows, (list, tuple)):
                    continue
                for row in rows:
                    if isinstance(row, dict) and row.get("date"):
                        days.append(str(row["date"])[:10])
    data_through = body.get("dataThrough")
    if isinstance(data_through, str) and len(data_through.strip()) >= 10:
        days.append(data_through.strip()[:10])
    seasons = []
    valid_days = []
    for day in days:
        season = nba_season_for_day(day)
        if season is None:
            continue
        valid_days.append(day)
        if season not in seasons:
            seasons.append(season)
    if len(seasons) == 1:
        return seasons[0], valid_days
    if len(seasons) > 1:
        return "__AMBIGUOUS__:" + ",".join(sorted(seasons)), valid_days
    return None, valid_days


def _snapshot_publication_availability(item, body, issued):
    publication = item.get("publication") if isinstance(item, dict) else None
    if not isinstance(publication, dict):
        embedded = (body.get("publication")
                    if isinstance(body, dict) else None)
        if isinstance(embedded, dict):
            publication = embedded
    if isinstance(publication, dict) and publication.get("contractVersion"):
        return publication
    if isinstance(publication, dict):
        return revision_store.normalize_publication_metadata(
            publication, issued=issued,
            default_basis=revision_store.AVAILABILITY_LEGACY_FALLBACK,
            source="snapshot_publication")
    return revision_store.legacy_availability_metadata(
        issued, basis=revision_store.AVAILABILITY_LEGACY_FALLBACK,
        source="legacy_snapshot_row")


def _snapshot_scope_record(item, *, requested_league, requested_season,
                           requested_roster):
    """Resolve one snapshot's explicit/inferred scope without certification."""
    body = item.get("body") if isinstance(item.get("body"), dict) else {}
    row_league = _scope_text(item.get("league"))
    body_league = _scope_text(body.get("leagueId"))
    league_conflict = bool(row_league and body_league
                           and row_league != body_league)
    league = row_league or body_league
    row_roster = _scope_text(item.get("roster"))
    body_roster = _scope_text(body.get("rosterId"))
    roster_conflict = bool(row_roster and body_roster
                           and row_roster != body_roster)
    roster = row_roster or body_roster
    issued_raw = item.get("issued") or body.get("issuedAt")
    issued_dt = _optional_timestamp(issued_raw)
    declared_raw = body.get("season", body.get("leagueSeason"))
    declared, declared_error = _scope_season(declared_raw)
    content_season, content_days = _snapshot_content_season(body)
    content_ambiguous = bool(content_season
                             and content_season.startswith("__AMBIGUOUS__:"))
    content_season_value = None if content_ambiguous else content_season
    issued_season = (nba_season_for_day(issued_dt.date())
                     if issued_dt is not None else None)
    publication = _snapshot_publication_availability(item, body, issued_raw)
    publication_available_dt = revision_store.optional_timestamp(
        publication.get("availableAt") or publication.get("publishedAt"))
    record = {
        "snapshot": item,
        "publicationAvailability": publication,
        "publicationAvailableDt": publication_available_dt,
        "publicationAvailableAt": publication.get("availableAt"),
        "publicationPublishedAt": publication.get("publishedAt"),
        "availabilityVerified": bool(publication.get("availabilityVerified")),
        "availabilityBasis": publication.get("availabilityBasis"),
        "availabilityLegacy": bool(publication.get("legacy")),
        "strictProspectiveAvailabilityEligible": bool(
            publication.get("strictProspectiveEligible")),
        "leagueId": league,
        "rowLeague": row_league,
        "bodyLeagueId": body_league,
        "leagueConflict": league_conflict,
        "rosterId": roster,
        "rowRoster": row_roster,
        "bodyRosterId": body_roster,
        "rosterConflict": roster_conflict,
        "issued": issued_raw,
        "issuedDt": issued_dt,
        "declaredSeason": declared,
        "declaredSeasonRaw": declared_raw,
        "declaredSeasonError": declared_error,
        "contentSeason": content_season_value,
        "contentSeasonRaw": content_season,
        "contentSeasonDates": sorted(set(content_days))[:8],
        "contentSeasonAmbiguous": content_ambiguous,
        "issuedSeason": issued_season,
        "season": declared or content_season_value or issued_season,
        "seasonBasis": ("declared" if declared else
                        ("inferred_content_dates" if content_season_value
                         else ("inferred_issued_timestamp" if issued_season
                               else "unknown"))),
        "seasonInferred": not bool(declared),
        "seasonProvisional": False,
        "seasonMatchedBy": None,
        "digest": _snapshot_digest(item),
        "body": body,
    }
    # Determine season applicability against an explicitly requested season.
    if requested_season is not None:
        provisional_window = False
        try:
            start_year = int(requested_season)
            if issued_dt is not None:
                issued_day = issued_dt.date()
                lower = date(start_year - 1, 7, 1)
                upper = date(start_year + 1, 6, 30)
                provisional_window = lower <= issued_day <= upper
        except (TypeError, ValueError) as error:
            record["seasonRejection"] = "SNAPSHOT_SEASON_INVALID"
        if declared is not None:
            if declared != requested_season:
                record["seasonRejection"] = "SNAPSHOT_SEASON_MISMATCH"
            else:
                record["seasonMatchedBy"] = "declared"
        elif content_season_value is not None:
            if content_season_value == requested_season:
                record["seasonMatchedBy"] = "inferred_content_dates"
            elif provisional_window and _adjacent_season(
                    requested_season, content_season_value):
                # Legacy snapshot missing a declared season whose stored
                # content dates use an adjacent season label: admit only as
                # an explicitly provisional same-league fallback and retain
                # the inferred content season in provenance.
                record["seasonProvisional"] = True
                record["seasonMatchedBy"] = (
                    "provisional_requested_season_legacy_content_season_adjacent")
                record["season"] = requested_season
                record["seasonBasis"] = (
                    "provisional_same_league_legacy_missing_season_content_adjacent")
                record["seasonInferred"] = True
            else:
                record["seasonRejection"] = "SNAPSHOT_INFERRED_SEASON_MISMATCH"
        elif content_ambiguous:
            record["seasonRejection"] = "SNAPSHOT_SEASON_AMBIGUOUS"
        elif issued_season == requested_season:
            record["seasonMatchedBy"] = "inferred_issued_timestamp"
        else:
            # Legacy snapshot without any stored season metadata: only admit
            # same-league snapshots whose issue date plausibly belongs to the
            # requested season window, explicitly labelled provisional.
            if provisional_window:
                record["seasonProvisional"] = True
                record["seasonMatchedBy"] = (
                    "provisional_requested_season_legacy_missing_season")
                record["season"] = requested_season
                record["seasonBasis"] = (
                    "provisional_same_league_legacy_missing_season")
                record["seasonInferred"] = True
            else:
                record["seasonRejection"] = (
                    "SNAPSHOT_SEASON_UNVERIFIABLE_OR_OUTSIDE_REQUESTED_WINDOW")
    else:
        if content_ambiguous:
            record["seasonRejection"] = "SNAPSHOT_SEASON_AMBIGUOUS"
        elif declared is not None:
            record["seasonMatchedBy"] = "declared"
        elif content_season_value is not None:
            record["seasonMatchedBy"] = "inferred_content_dates"
        elif issued_season is not None:
            record["seasonMatchedBy"] = "inferred_issued_timestamp"
        else:
            record["seasonMatchedBy"] = "unknown"
    if requested_league is not None and league != requested_league:
        record["leagueRejection"] = ("SNAPSHOT_LEAGUE_UNKNOWN"
                                     if league is None
                                     else "SNAPSHOT_LEAGUE_MISMATCH")
    if league_conflict:
        record["leagueRejection"] = "SNAPSHOT_LEAGUE_ID_CONFLICT"
    if declared_error:
        record["seasonRejection"] = "SNAPSHOT_SEASON_INVALID"
    if requested_roster is not None and roster is not None \
            and roster == requested_roster:
        record["rosterMatch"] = True
    elif requested_roster is not None:
        record["rosterMatch"] = False
    else:
        record["rosterMatch"] = None
    return record


def _scope_provenance_from_record(record, *, requested_league, requested_season,
                                  requested_roster, purpose):
    body = record.get("body") or {}
    publication = record.get("publicationAvailability") or {}
    observation = {
        "leagueId": record.get("leagueId"),
        "rosterId": record.get("rosterId"),
        "issued": record.get("issued"),
        "snapshotDigest": record.get("digest"),
        "scoringVersion": body.get("scoringVersion"),
        "season": record.get("season"),
        "seasonBasis": record.get("seasonBasis"),
        "publishedAt": publication.get("publishedAt"),
        "availableAt": publication.get("availableAt"),
        "availabilityBasis": publication.get("availabilityBasis"),
        "availabilityVerified": bool(publication.get("availabilityVerified")),
    }
    raw_scoring = _embedded_scoring_raw(body)
    if raw_scoring is not None:
        # D26: new refresh snapshots bind their embedded scoring source into
        # the observation identity.  Legacy snapshots without embedded
        # provenance keep the original observation digest unchanged.
        observation["scoringSourceClass"] = raw_scoring.get("sourceClass")
        observation["scoringObservedAt"] = raw_scoring.get("observedAt")
        observation["scoringWeightsSha256"] = raw_scoring.get(
            "scoringWeightsSha256")
    labels = []
    if record.get("seasonProvisional"):
        labels.append("LEGACY_SNAPSHOT_SEASON_PROVISIONAL_SAME_LEAGUE")
    if requested_roster is not None and record.get("rosterMatch") is False:
        labels.append("LEAGUE_SNAPSHOT_FROM_ANOTHER_ROSTER_SAME_LEAGUE")
    if record.get("seasonInferred"):
        labels.append("SNAPSHOT_SEASON_INFERRED")
    if not publication.get("availabilityVerified"):
        labels.append("SNAPSHOT_AVAILABILITY_LEGACY_ISSUED_FALLBACK")
    return {
        "contractVersion": SNAPSHOT_SCOPE_CONTRACT_VERSION,
        "purpose": purpose,
        "source": "origin_snapshot",
        "snapshotIssuedAt": record.get("issued"),
        "snapshotModelCutoffAt": publication.get("modelCutoffAt"),
        "snapshotRequestStartedAt": publication.get("requestStartedAt"),
        "snapshotComputedAt": publication.get("computedAt"),
        "snapshotObservedAt": publication.get("observedAt"),
        "snapshotPublishedAt": publication.get("publishedAt"),
        "snapshotAvailableAt": publication.get("availableAt"),
        "snapshotAvailabilityBasis": publication.get("availabilityBasis"),
        "snapshotAvailabilityVerified": bool(
            publication.get("availabilityVerified")),
        "snapshotAvailabilityLegacy": bool(publication.get("legacy")),
        "strictProspectiveAvailabilityEligible": bool(
            publication.get("strictProspectiveEligible")),
        "publicationAvailability": dict(publication),
        "snapshotModelVersion": body.get("modelVersion"),
        "snapshotScoringVersion": body.get("scoringVersion"),
        "snapshotSeason": record.get("declaredSeason"),
        "snapshotContentSeason": record.get("contentSeason"),
        "snapshotIssuedSeason": record.get("issuedSeason"),
        "season": record.get("season"),
        "seasonBasis": record.get("seasonBasis"),
        "seasonMatchedBy": record.get("seasonMatchedBy"),
        "seasonInferred": bool(record.get("seasonInferred")),
        "seasonProvisional": bool(record.get("seasonProvisional")),
        "leagueId": record.get("leagueId"),
        "snapshotLeagueId": record.get("leagueId"),
        "snapshotRosterId": record.get("rosterId"),
        "rosterId": record.get("rosterId"),
        "requestedLeague": requested_league,
        "requestedSeason": requested_season,
        "requestedRoster": requested_roster,
        "rosterMatch": record.get("rosterMatch"),
        "snapshotDigest": record.get("digest"),
        "snapshotRevision": "snap:" + str(record.get("digest") or "")[:16],
        "observationDigest": _scope_digest(observation),
        "approximationLabels": labels,
        "strictPointInTime": True,
    }


# ---------------------------------------------------------------------------
# Shared UTC origin, cutoff, availability and identity primitives

def canonical_timestamp(value, *, label="timestamp", required=True):
    """Return a canonical UTC ISO timestamp for an explicit time value."""
    if value is None or (isinstance(value, str) and not value.strip()):
        if required:
            raise ValueError(f"{label} is required")
        return None
    try:
        return parse_timestamp(value).isoformat()
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{label} must be an ISO timestamp or date: {value!r}") from error


def canonical_origin(origin, *, context="origin"):
    """Canonicalize a forecast origin to its UTC pregame information cutoff."""
    if origin is None or (isinstance(origin, str) and not origin.strip()):
        raise ValueError(f"{context}: origin is required")
    try:
        return parse_timestamp(origin).isoformat()
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{context}: origin must be an ISO timestamp or date: {origin!r}"
        ) from error


def _is_date_only_cutoff(value):
    if isinstance(value, datetime):
        return False
    if isinstance(value, date):
        return True
    if isinstance(value, str):
        text = value.strip()
        if len(text) != 10 or text[4] != "-" or text[7] != "-":
            return False
        try:
            date.fromisoformat(text)
        except ValueError:
            return False
        return True
    return False


def resolve_cutoff(cutoff, *, label="cutoff"):
    """Resolve a fit/training cutoff to conservative UTC boundary semantics.

    A date-only ``YYYY-MM-DD`` inclusive cutoff covers that whole UTC day and
    therefore resolves to the next UTC midnight as its *exclusive* upper
    boundary.  A full timestamp (with or without an explicit UTC offset)
    resolves to its exact UTC instant.  In both cases eligibility requires
    ``boundary < origin`` (strictly before), so an instant equal to the origin
    is ineligible and a same-date date-only cutoff cannot qualify for a noon
    (or midnight) origin on that date.
    """
    if cutoff is None or (isinstance(cutoff, str) and not cutoff.strip()):
        raise ValueError(f"{label} is required")
    if _is_date_only_cutoff(cutoff):
        day = cutoff if isinstance(cutoff, date) and not isinstance(cutoff, datetime) \
            else date.fromisoformat(str(cutoff).strip())
        boundary = datetime.combine(day + timedelta(days=1),
                                    datetime.min.time(), tzinfo=timezone.utc)
        return {
            "raw": cutoff if isinstance(cutoff, str) else day.isoformat(),
            "value": day.isoformat(),
            "dateOnly": True,
            "semantics": "date_only_inclusive_end_of_utc_day",
            "boundary": boundary.isoformat(),
            "boundaryDate": boundary.date().isoformat(),
            "latestIncludedDate": day.isoformat(),
            # The latest representable instant on the inclusive UTC day.
            "latestAllowedInputAvailability": (
                boundary - timedelta(microseconds=1)).isoformat(),
        }
    try:
        dt = parse_timestamp(cutoff)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{label} must be an ISO date YYYY-MM-DD or timestamp: {cutoff!r}"
        ) from error
    return {
        "raw": cutoff if isinstance(cutoff, str) else dt.isoformat(),
        "value": dt.isoformat(),
        "dateOnly": False,
        "semantics": "exact_timestamp_strictly_before_origin",
        "boundary": dt.isoformat(),
        "boundaryDate": dt.date().isoformat(),
        "latestIncludedDate": dt.date().isoformat(),
        "latestAllowedInputAvailability": dt.isoformat(),
    }


def normalize_cutoff(cutoff, *, label="cutoff"):
    """Return the canonical representation of a cutoff (date or UTC instant)."""
    return resolve_cutoff(cutoff, label=label)["value"]


def is_placeholder_cutoff(value):
    """Return True for explicit non-point-in-time fixture/fallback sentinels.

    Non-fitted fixture mocks and fallback artifacts historically used labels
    such as ``unspecified`` or ``fixture_mock_no_training_split``.  They may be
    saved/verified as hash-checked payloads, but their fit manifest is marked
    as a non-point-in-time placeholder and origin-aware validation rejects it.
    """
    if value is None:
        return True
    text = str(value).strip()
    return not text or text.casefold() in PLACEHOLDER_FIT_CUTOFF_SENTINELS


def cutoff_precedes_origin(cutoff, origin, *, label="cutoff"):
    """Return True only when the resolved cutoff boundary is strictly < origin."""
    resolved = resolve_cutoff(cutoff, label=label)
    origin_iso = canonical_origin(origin)
    return parse_timestamp(resolved["boundary"]) < parse_timestamp(origin_iso)


def validate_available_by_origin(available_at, *, origin, label="availableAt",
                                 context="artifact", allow_unknown=True):
    """Validate that an artifact/input availability time is not after origin.

    A date-only availability is conservatively treated as the last
    representable instant of that UTC day, matching the date-level
    approximation rule for inputs.
    """
    if available_at is None or (isinstance(available_at, str)
                                and not available_at.strip()):
        if allow_unknown:
            return None
        raise ValueError(f"{context}: {label} is required")
    if _is_date_only_cutoff(available_at):
        available = resolve_cutoff(
            available_at, label=f"{context}: {label}"
        )["latestAllowedInputAvailability"]
    else:
        available = canonical_timestamp(available_at, label=f"{context}: {label}")
    origin_iso = canonical_origin(origin, context=context)
    if parse_timestamp(available) > parse_timestamp(origin_iso):
        raise ValueError(
            f"{context}: {label} {available} is after origin {origin_iso}")
    return available


def case_id(origin, target_date, player_id, game_id):
    return "|".join((canonical_origin(origin), _date(target_date).isoformat(),
                     str(player_id), str(game_id)))


def canonical_identity(*, origin, target_date, game_id, player_id):
    """Build canonical origin/case/outcome identity fields shared by tracks."""
    origin_iso = canonical_origin(origin)
    target_day = _date(target_date).isoformat()
    game_id = str(game_id)
    player_id = str(player_id)
    if not game_id or not player_id:
        raise ValueError("canonical identity requires gameId and playerId")
    return {
        "origin": origin_iso,
        "informationCutoff": origin_iso,
        "targetDate": target_day,
        "gameId": game_id,
        "playerId": player_id,
        "caseId": case_id(origin_iso, target_day, player_id, game_id),
        "outcomeId": "|".join((target_day, game_id, player_id)),
    }


def normalize_input_provenance(entry, *, context="input"):
    """Normalize one source input's identity, availability and evidence quality.

    Authoritative point-in-time evidence requires a recorded observation or
    independently verified publication/source artifact with an explicit
    timestamp.  Date-only availability is conservatively treated as known
    only at the end of that UTC day, marked as a diagnostic approximation, and
    never counted as authoritative.  Unknown evidence remains explicitly
    labelled and is rejected from authoritative gates.
    """
    if not isinstance(entry, dict):
        raise ValueError(f"{context} must be a mapping")
    source = str(entry.get("source") or entry.get("sourceName") or "").strip()
    if not source:
        raise ValueError(f"{context} requires source identity")
    revision = entry.get(
        "revisionId", entry.get("sourceRevision", entry.get("revision")))
    if revision in (None, ""):
        raise ValueError(f"{context} requires revisionId")
    revision = str(revision)
    raw_available = entry.get("availableAt")
    if raw_available in (None, ""):
        raw_available = entry.get("knownFrom", entry.get("known_from"))
    quality = str(
        entry.get("evidenceQuality") or entry.get("quality") or "").strip()
    if quality and quality not in INPUT_EVIDENCE_QUALITIES:
        raise ValueError(f"{context}: invalid evidenceQuality {quality!r}")
    date_only = False
    labels = []
    available = None
    declared_date_only = entry.get("dateOnly") is True
    if raw_available in (None, ""):
        quality = quality or "unknown"
        if quality in AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES:
            raise ValueError(
                f"{context}: authoritative evidence requires availableAt/knownFrom")
        authoritative = False
        if quality == "date_level_approximation" or declared_date_only:
            quality = "date_level_approximation"
            labels.extend(("DATE_LEVEL_AVAILABILITY_APPROXIMATION",
                           "DIAGNOSTIC_COHORT_ONLY"))
        else:
            labels.append("AVAILABILITY_UNKNOWN")
    elif _is_date_only_cutoff(raw_available) or declared_date_only:
        date_arg = raw_available
        if not _is_date_only_cutoff(raw_available):
            # Re-normalizing an already normalized date-level provenance entry
            # must preserve its conservative end-of-day approximation.  A
            # caller-supplied timestamp with dateOnly=True is treated the same
            # conservative way.
            date_arg = _date(raw_available).isoformat()
        resolved = resolve_cutoff(date_arg, label=f"{context}.availableAt")
        date_only = True
        # Conservative: a date-only observation is not known until the last
        # representable instant of that UTC day (the exclusive next-midnight
        # boundary minus one microsecond).
        available = resolved["latestAllowedInputAvailability"]
        if quality and quality not in (
                "date_level_approximation", "unknown",
                "derived_conservative_bound"):
            raise ValueError(
                f"{context}: date-only availability cannot claim authoritative "
                f"evidenceQuality {quality!r}")
        quality = "date_level_approximation"
        authoritative = False
        labels.extend(("DATE_LEVEL_AVAILABILITY_APPROXIMATION",
                       "DIAGNOSTIC_COHORT_ONLY"))
    else:
        available = canonical_timestamp(
            raw_available, label=f"{context}.availableAt")
        quality = quality or "unknown"
        authoritative = quality in AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES
        if not authoritative:
            labels.append("NON_AUTHORITATIVE_INPUT_EVIDENCE")
        if quality == "date_level_approximation":
            labels.append("DATE_LEVEL_AVAILABILITY_APPROXIMATION")
    result = {
        "source": source,
        "revisionId": revision,
        "availableAt": available,
        "knownFrom": available,
        "dateOnly": date_only,
        "evidenceQuality": quality,
        "authoritative": bool(authoritative),
        "diagnosticOnly": bool(date_only or not authoritative),
        "approximationLabels": list(dict.fromkeys(labels)),
    }
    for key in ("subject", "role", "gameId", "playerId", "sourceUrl",
                "note", "cohortTag"):
        if entry.get(key) not in (None, ""):
            result[key] = entry[key]
    if date_only and result.get("cohortTag") in (None, ""):
        result["cohortTag"] = "diagnostic_date_level_approximation"
    return result


def _normalize_fold_spec_for_cutoff(fold, context="case"):
    if fold is None:
        return None
    if isinstance(fold, dict):
        spec = dict(fold)
    else:
        try:
            number = int(fold)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{context}: invalid fold: {fold!r}") from error
        try:
            from . import ml_features as _mf
        except Exception as error:  # pragma: no cover - import safety
            raise ValueError(
                f"{context}: cannot resolve numeric fold without ml_features"
            ) from error
        spec = next((dict(item) for item in _mf.ROLLING_FOLDS
                     if int(item["fold"]) == number), None)
        if spec is None:
            raise ValueError(f"{context}: unknown rolling fold: {fold!r}")
    for required in ("fold", "trainEnd", "validationStart", "validationEnd"):
        if spec.get(required) in (None, ""):
            raise ValueError(f"{context}: fold missing {required}")
    spec["fold"] = int(spec["fold"])
    for key in ("trainEnd", "validationStart", "validationEnd"):
        try:
            spec[key] = _date(spec[key]).isoformat()
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{context}: fold {key} must be a date") from error
    if not (spec["trainEnd"] < spec["validationStart"]
            <= spec["validationEnd"]):
        raise ValueError(f"{context}: fold has invalid chronological bounds")
    return spec


def validate_information_cutoff(cutoff, *, origin=None, label="cutoff",
                                target_date=None, fold=None,
                                evaluation_start=None, context="case",
                                calibration_cutoff=None,
                                calibration_label="calibrationCutoff"):
    """Single shared validator for all fitted-artifact information cutoffs.

    The resolved cutoff boundary must be strictly before ``origin`` (UTC).
    Optional target-date, evaluation-start and fold constraints are checked as
    additional constraints.  When ``origin`` is omitted the caller must supply
    an explicit earliest evaluation time (``evaluation_start``) or a fold
    validation window; otherwise the chronology check cannot be performed and
    the validator fails closed.  When ``calibration_cutoff`` is supplied both
    the estimator cutoff and the calibration cutoff must pass every check.
    """
    origin_iso = None
    origin_dt = None
    if origin is not None:
        origin_iso = canonical_origin(origin, context=context)
        origin_dt = parse_timestamp(origin_iso)
    resolved = resolve_cutoff(cutoff, label=f"{context}: {label}")
    spec = _normalize_fold_spec_for_cutoff(fold, f"{context}: fold")
    eval_start = None
    if evaluation_start is not None:
        try:
            eval_start = _date(evaluation_start).isoformat()
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{context}: invalid evaluation_start: {evaluation_start!r}"
            ) from error
    if origin is None and eval_start is None and spec is None:
        raise ValueError(
            f"{context}: explicit origin or evaluation_start (earliest "
            "evaluation time) is required for cutoff validation when no fold "
            "window is supplied")
    if origin_dt is not None:
        boundary_dt = parse_timestamp(resolved["boundary"])
        if boundary_dt >= origin_dt:
            raise ValueError(
                f"{context}: fit cutoff leakage: {label} {resolved['value']} "
                f"({resolved['semantics']}, boundary {resolved['boundary']}) "
                f"is not strictly before origin {origin_iso}")
    target_day = None
    if target_date is not None:
        try:
            target_day = _date(target_date).isoformat()
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{context}: invalid targetDate: {target_date!r}") from error
        if resolved["latestIncludedDate"] >= target_day:
            raise ValueError(
                f"{context}: fit cutoff leakage: {label} {resolved['value']} "
                f"is not strictly before targetDate {target_day}")
    if eval_start is not None:
        if resolved["latestIncludedDate"] >= eval_start:
            raise ValueError(
                f"{context}: fit cutoff leakage: {label} {resolved['value']} "
                f"must be strictly before evaluation block start {eval_start}")
    if spec is not None:
        if resolved["latestIncludedDate"] > spec["trainEnd"]:
            raise ValueError(
                f"{context}: fit cutoff leakage: {label} {resolved['value']} "
                f"exceeds fold {spec['fold']} trainEnd {spec['trainEnd']}")
        if resolved["latestIncludedDate"] >= spec["validationStart"]:
            raise ValueError(
                f"{context}: fit cutoff leakage: {label} {resolved['value']} "
                f"is not strictly before fold {spec['fold']} validationStart "
                f"{spec['validationStart']}")
        if target_day is not None and not (
                spec["validationStart"] <= target_day <= spec["validationEnd"]):
            raise ValueError(
                f"{context}: targetDate {target_day} is outside fold "
                f"{spec['fold']} validation window {spec['validationStart']}.."
                f"{spec['validationEnd']}")
    if calibration_cutoff is not None:
        validate_information_cutoff(
            calibration_cutoff, origin=origin_iso, label=calibration_label,
            target_date=target_day, fold=spec,
            evaluation_start=evaluation_start, context=context)
    return resolved["value"]


def validate_artifact_cutoffs(cutoffs, *, origin=None, target_date=None,
                              fold=None, evaluation_start=None,
                              context="fit artifact"):
    """Validate a role->cutoff mapping (thresholds, imputers, references, ...)."""
    if not isinstance(cutoffs, dict):
        raise ValueError(f"{context}: artifact cutoffs must be a mapping")
    normalized = {}
    for role, cutoff in sorted(cutoffs.items()):
        role_name = str(role)
        if not role_name:
            raise ValueError(f"{context}: artifact cutoff role is required")
        if role_name not in FIT_ARTIFACT_ROLES:
            raise ValueError(
                f"{context}: unknown artifactCutoffs role {role_name!r}; "
                f"allowed={list(FIT_ARTIFACT_ROLES)}")
        normalized[role_name] = validate_information_cutoff(
            cutoff, origin=origin, label=f"artifactCutoffs[{role_name}]",
            target_date=target_date, fold=fold,
            evaluation_start=evaluation_start, context=context)
    return normalized


def _normalize_training_date_range(value, cutoff_resolved, *, context):
    if value is None:
        return {"from": None, "to": cutoff_resolved["latestIncludedDate"]}
    if isinstance(value, dict):
        start = value.get("from", value.get("start"))
        end = value.get("to", value.get("end"))
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        start, end = value
    else:
        raise ValueError(
            f"{context}: trainingOutcomeDateRange must be a mapping with "
            "from/to dates or a [from, to] pair")
    try:
        start_day = _date(start).isoformat() if start not in (None, "") else None
        end_day = _date(end).isoformat() if end not in (None, "") else None
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{context}: trainingOutcomeDateRange contains an invalid date"
        ) from error
    if start_day and end_day and start_day > end_day:
        raise ValueError(
            f"{context}: trainingOutcomeDateRange from exceeds to")
    return {"from": start_day, "to": end_day}


def make_fit_manifest(*, fit_information_cutoff=None, training_cutoff=None,
                      max_input_availability=None, training_outcome_ids=None,
                      training_outcome_date_range=None, training_date_range=None,
                      model_version=None, calibration_version=None,
                      preprocessing_version=None, feature_version=None,
                      fit_type=None, retrospective=None, execution_timestamp=None,
                      inputs=None, artifact_cutoffs=None,
                      calibration_information_cutoff=None,
                      max_input_availability_quality=None,
                      max_input_availability_source=None, extra=None):
    """Build a versioned fit manifest with explicit point-in-time evidence."""
    cutoff_raw = fit_information_cutoff
    if cutoff_raw is None:
        cutoff_raw = training_cutoff
    if cutoff_raw is None:
        raise ValueError("fit manifest requires fitInformationCutoff/trainingCutoff")
    cutoff_res = resolve_cutoff(cutoff_raw, label="fitInformationCutoff")
    normalized_inputs = []
    if inputs is not None:
        if not isinstance(inputs, (list, tuple)):
            raise ValueError("fit manifest inputs must be a list")
        for index, entry in enumerate(inputs):
            normalized_inputs.append(normalize_input_provenance(
                entry, context=f"fit manifest inputs[{index}]"))
    input_availabilities = [
        item["availableAt"] for item in normalized_inputs
        if item.get("availableAt") is not None]
    computed_max_input = (
        max(input_availabilities,
            key=lambda value: parse_timestamp(value))
        if input_availabilities else None)
    allowed_input = cutoff_res["latestAllowedInputAvailability"]
    allowed_dt = parse_timestamp(allowed_input)
    if max_input_availability_quality not in (None, ""):
        if max_input_availability_quality not in INPUT_EVIDENCE_QUALITIES:
            raise ValueError(
                "fit manifest: invalid maxInputAvailabilityEvidenceQuality "
                f"{max_input_availability_quality!r}")
    if max_input_availability in (None, ""):
        if computed_max_input is not None:
            max_input_iso = computed_max_input
            max_source = max_input_availability_source or "computed_from_inputs"
            max_item = max(
                (item for item in normalized_inputs
                 if item.get("availableAt") is not None),
                key=lambda item: parse_timestamp(item["availableAt"]))
            max_quality = (
                max_input_availability_quality or max_item["evidenceQuality"])
        else:
            max_input_iso = allowed_input
            max_source = (max_input_availability_source
                          or "derived_conservative_bound_from_fit_cutoff")
            max_quality = (max_input_availability_quality
                           or "derived_conservative_bound")
    else:
        if _is_date_only_cutoff(max_input_availability):
            if max_input_availability_quality in (
                    AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES):
                raise ValueError(
                    "fit manifest: date-only maxInputAvailability cannot claim "
                    "authoritative evidence quality")
            if max_input_availability_quality not in (None, "") and \
                    max_input_availability_quality not in (
                        "date_level_approximation", "unknown",
                        "derived_conservative_bound"):
                raise ValueError(
                    "fit manifest: invalid date-only maxInputAvailability "
                    f"evidence quality {max_input_availability_quality!r}")
            max_input_iso = resolve_cutoff(
                max_input_availability,
                label="fit manifest maxInputAvailability"
            )["latestAllowedInputAvailability"]
            max_source = (max_input_availability_source
                          or "supplied_date_only_conservative_bound")
            # Date-only availability is always labelled as a conservative
            # date-level approximation (even when the caller passed a weaker
            # non-authoritative quality such as "unknown").
            max_quality = "date_level_approximation"
        else:
            max_input_iso = canonical_timestamp(
                max_input_availability, label="fit manifest maxInputAvailability")
            max_source = max_input_availability_source or "supplied"
            max_quality = max_input_availability_quality or "unknown"
        if computed_max_input is not None and (
                parse_timestamp(max_input_iso) < parse_timestamp(computed_max_input)):
            raise ValueError(
                "fit manifest: maxInputAvailability precedes an input "
                f"availability timestamp {computed_max_input}")
    if parse_timestamp(max_input_iso) > allowed_dt:
        raise ValueError(
            f"fit manifest: maxInputAvailability {max_input_iso} exceeds "
            f"fitInformationCutoff {cutoff_res['value']} allowed availability "
            f"{allowed_input}")
    for item in normalized_inputs:
        if item.get("availableAt") is None:
            continue
        if parse_timestamp(item["availableAt"]) > parse_timestamp(max_input_iso):
            raise ValueError(
                "fit manifest: input availability "
                f"{item['availableAt']} exceeds maxInputAvailability "
                f"{max_input_iso}")
        if parse_timestamp(item["availableAt"]) > allowed_dt:
            raise ValueError(
                "fit manifest: input availability "
                f"{item['availableAt']} exceeds fitInformationCutoff "
                f"{cutoff_res['value']}")
    ids = []
    if training_outcome_ids is not None:
        if not isinstance(training_outcome_ids, (list, tuple, set)):
            raise ValueError("fit manifest trainingOutcomeIds must be a list")
        for item in training_outcome_ids:
            text = str(item).strip()
            if not text:
                raise ValueError("fit manifest trainingOutcomeIds contains empty id")
            ids.append(text)
    date_range_raw = training_outcome_date_range
    if date_range_raw is None:
        date_range_raw = training_date_range
    date_range = _normalize_training_date_range(
        date_range_raw, cutoff_res, context="fit manifest")
    if fit_type is None:
        fit_type = "retrospective_reconstruction"
    if fit_type not in FIT_TYPES:
        raise ValueError(f"fit manifest: invalid fitType {fit_type!r}")
    if retrospective is None:
        retrospective = fit_type == "retrospective_reconstruction"
    if bool(retrospective) != (fit_type == "retrospective_reconstruction"):
        raise ValueError("fit manifest: retrospective flag disagrees with fitType")
    execution_iso = canonical_timestamp(
        execution_timestamp if execution_timestamp is not None
        else datetime.now(timezone.utc).isoformat(),
        label="fit manifest executionTimestamp")
    if model_version is not None:
        model_version = str(model_version)
    if calibration_version is not None:
        calibration_version = str(calibration_version)
    if preprocessing_version is not None:
        preprocessing_version = str(preprocessing_version)
    if feature_version is not None:
        feature_version = str(feature_version)
    manifest = {
        "fitManifestVersion": FIT_MANIFEST_VERSION,
        "cutoffContractVersion": CUTOFF_CONTRACT_VERSION,
        "fitInformationCutoff": cutoff_res["value"],
        "fitInformationCutoffBoundary": cutoff_res["boundary"],
        "fitInformationCutoffSemantics": cutoff_res["semantics"],
        "fitInformationCutoffDateOnly": cutoff_res["dateOnly"],
        "fitInformationCutoffLatestIncludedDate": cutoff_res["latestIncludedDate"],
        "maxInputAvailability": max_input_iso,
        "maxInputAvailabilitySource": max_source,
        "maxInputAvailabilityEvidenceQuality": max_quality,
        "trainingOutcomeIds": ids,
        "trainingOutcomeDateRange": date_range,
        "modelVersion": model_version,
        "calibrationVersion": calibration_version,
        "preprocessingVersion": preprocessing_version,
        "fitType": fit_type,
        "retrospective": bool(retrospective),
        "executionTimestamp": execution_iso,
        "inputs": normalized_inputs,
        "authoritative": bool(
            normalized_inputs
            and all(item.get("authoritative") for item in normalized_inputs)
            and max_quality in AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES),
    }
    if feature_version is not None:
        manifest["featureVersion"] = feature_version
    if calibration_information_cutoff is not None:
        calibration_res = resolve_cutoff(
            calibration_information_cutoff,
            label="fit manifest calibrationInformationCutoff")
        manifest["calibrationInformationCutoff"] = calibration_res["value"]
        manifest["calibrationInformationCutoffBoundary"] = calibration_res["boundary"]
        manifest["calibrationInformationCutoffSemantics"] = calibration_res["semantics"]
    if artifact_cutoffs is not None:
        if not isinstance(artifact_cutoffs, dict):
            raise ValueError("fit manifest artifactCutoffs must be a mapping")
        resolved_cutoffs = {}
        for role, value in sorted(artifact_cutoffs.items()):
            role_name = str(role)
            if role_name not in FIT_ARTIFACT_ROLES:
                raise ValueError(
                    "fit manifest: unknown artifactCutoffs role "
                    f"{role_name!r}; allowed={list(FIT_ARTIFACT_ROLES)}")
            resolved_cutoffs[role_name] = resolve_cutoff(
                value, label=f"artifactCutoffs[{role_name}]")["value"]
        manifest["artifactCutoffs"] = resolved_cutoffs
    if extra:
        manifest.update(extra)
    return manifest


def make_placeholder_fit_manifest(raw_cutoff, *, reason=None, model_version=None,
                                  calibration_version=None,
                                  preprocessing_version=None,
                                  feature_version=None,
                                  execution_timestamp=None):
    """Build an explicitly non-point-in-time manifest for mock/unfitted artifacts.

    The placeholder preserves hash-verified loadability of historical fixture
    mocks and fallback model files while making them ineligible for any
    origin/cutoff validation.  Real fitted artifacts must use
    :func:`make_fit_manifest` with a valid ISO date/timestamp cutoff.
    """
    raw_value = "unspecified" if raw_cutoff in (None, "") else str(raw_cutoff)
    execution_iso = canonical_timestamp(
        execution_timestamp if execution_timestamp is not None
        else datetime.now(timezone.utc).isoformat(),
        label="fit manifest executionTimestamp")
    manifest = {
        "fitManifestVersion": FIT_MANIFEST_VERSION,
        "cutoffContractVersion": CUTOFF_CONTRACT_VERSION,
        "fitManifestStatus": FIT_MANIFEST_PLACEHOLDER_STATUS,
        "fitManifestPlaceholderReason": (
            str(reason) if reason else
            "unspecified/fixture-mock artifact has no point-in-time fit split"),
        "fitInformationCutoff": raw_value,
        "fitInformationCutoffBoundary": None,
        "fitInformationCutoffSemantics": (
            "unspecified_non_point_in_time_placeholder"),
        "fitInformationCutoffDateOnly": None,
        "fitInformationCutoffLatestIncludedDate": None,
        "maxInputAvailability": None,
        "maxInputAvailabilitySource": "unavailable",
        "maxInputAvailabilityEvidenceQuality": "unknown",
        "trainingOutcomeIds": [],
        "trainingOutcomeDateRange": {"from": None, "to": None},
        "modelVersion": (str(model_version)
                         if model_version not in (None, "") else None),
        "calibrationVersion": (str(calibration_version)
                               if calibration_version not in (None, "") else None),
        "preprocessingVersion": (str(preprocessing_version)
                                 if preprocessing_version not in (None, "") else None),
        "fitType": None,
        "retrospective": None,
        "executionTimestamp": execution_iso,
        "inputs": [],
        "authoritative": False,
    }
    if feature_version not in (None, ""):
        manifest["featureVersion"] = str(feature_version)
    return manifest


def _validate_placeholder_fit_manifest(manifest, *, context):
    required = (
        "fitManifestVersion", "cutoffContractVersion", "fitManifestStatus",
        "fitManifestPlaceholderReason", "fitInformationCutoff",
        "fitInformationCutoffBoundary", "fitInformationCutoffSemantics",
        "fitInformationCutoffDateOnly",
        "fitInformationCutoffLatestIncludedDate", "maxInputAvailability",
        "maxInputAvailabilitySource", "maxInputAvailabilityEvidenceQuality",
        "trainingOutcomeIds", "trainingOutcomeDateRange", "modelVersion",
        "calibrationVersion", "preprocessingVersion", "fitType",
        "retrospective", "executionTimestamp", "inputs", "authoritative",
    )
    for field in required:
        if field not in manifest:
            raise ValueError(
                f"{context}: placeholder fit manifest missing required field {field}")
    if manifest.get("fitManifestVersion") != FIT_MANIFEST_VERSION:
        raise ValueError(
            f"{context}: unsupported fitManifestVersion "
            f"{manifest.get('fitManifestVersion')!r}")
    if manifest.get("cutoffContractVersion") != CUTOFF_CONTRACT_VERSION:
        raise ValueError(
            f"{context}: unsupported cutoffContractVersion "
            f"{manifest.get('cutoffContractVersion')!r}")
    raw_cutoff = manifest.get("fitInformationCutoff")
    if raw_cutoff in (None, "") or str(raw_cutoff).strip().casefold() not in (
            PLACEHOLDER_FIT_CUTOFF_SENTINELS):
        raise ValueError(
            f"{context}: placeholder fit manifest requires a non-point-in-time "
            f"cutoff sentinel; got {raw_cutoff!r}")
    if manifest.get("fitInformationCutoffSemantics") != (
            "unspecified_non_point_in_time_placeholder"):
        raise ValueError(
            f"{context}: placeholder fit manifest has invalid cutoff semantics")
    if manifest.get("fitInformationCutoffBoundary") is not None or \
            manifest.get("fitInformationCutoffDateOnly") is not None or \
            manifest.get("fitInformationCutoffLatestIncludedDate") is not None:
        raise ValueError(
            f"{context}: placeholder fit manifest must not claim resolved cutoff bounds")
    if manifest.get("maxInputAvailability") is not None:
        raise ValueError(
            f"{context}: placeholder fit manifest must not claim input availability")
    if manifest.get("maxInputAvailabilitySource") not in (None, "", "unavailable"):
        raise ValueError(
            f"{context}: placeholder fit manifest must not claim input availability")
    if manifest.get("maxInputAvailabilityEvidenceQuality") not in (
            None, "", "unknown"):
        raise ValueError(
            f"{context}: placeholder fit manifest must not claim input evidence quality")
    if manifest.get("trainingOutcomeIds"):
        raise ValueError(
            f"{context}: placeholder fit manifest must not list training outcomes")
    date_range = manifest.get("trainingOutcomeDateRange")
    if isinstance(date_range, dict) and any(
            value not in (None, "") for value in date_range.values()):
        raise ValueError(
            f"{context}: placeholder fit manifest must not claim outcome dates")
    if manifest.get("inputs"):
        raise ValueError(
            f"{context}: placeholder fit manifest must not include inputs")
    if manifest.get("fitType") is not None or manifest.get("retrospective") is not None:
        raise ValueError(
            f"{context}: placeholder fit manifest must not claim a fit type")
    if manifest.get("calibrationInformationCutoff") not in (None, ""):
        raise ValueError(
            f"{context}: placeholder fit manifest must not claim calibration cutoff")
    if manifest.get("artifactCutoffs"):
        raise ValueError(
            f"{context}: placeholder fit manifest must not claim artifact cutoffs")
    if manifest.get("authoritative"):
        raise ValueError(
            f"{context}: placeholder fit manifest cannot be authoritative")
    canonical_timestamp(
        manifest.get("executionTimestamp"),
        label=f"{context}: executionTimestamp")
    return dict(manifest)


def validate_fit_manifest(manifest, *, origin=None, target_date=None, fold=None,
                          evaluation_start=None, evaluated_outcome_ids=None,
                          context="fit manifest", require_authoritative=False,
                          allow_placeholder=False):
    """Validate a fit manifest's schema, cutoffs, inputs and outcome identity."""
    if not isinstance(manifest, dict):
        raise ValueError(f"{context}: must be a mapping")
    if manifest.get("fitManifestStatus") == FIT_MANIFEST_PLACEHOLDER_STATUS:
        if not allow_placeholder:
            raise ValueError(
                f"{context}: placeholder fit manifest for cutoff "
                f"{manifest.get('fitInformationCutoff')!r} is not valid "
                "point-in-time fit evidence")
        if (origin is not None or target_date is not None or fold is not None
                or evaluation_start is not None
                or evaluated_outcome_ids is not None or require_authoritative):
            raise ValueError(
                f"{context}: placeholder fit manifest cannot be validated for "
                "point-in-time use")
        return _validate_placeholder_fit_manifest(manifest, context=context)
    if manifest.get("fitManifestVersion") != FIT_MANIFEST_VERSION:
        raise ValueError(
            f"{context}: unsupported fitManifestVersion "
            f"{manifest.get('fitManifestVersion')!r}")
    if manifest.get("cutoffContractVersion") != CUTOFF_CONTRACT_VERSION:
        raise ValueError(
            f"{context}: unsupported cutoffContractVersion "
            f"{manifest.get('cutoffContractVersion')!r}")
    required = ("fitInformationCutoff", "fitInformationCutoffBoundary",
                "fitInformationCutoffSemantics", "fitInformationCutoffDateOnly",
                "fitInformationCutoffLatestIncludedDate",
                "maxInputAvailability", "maxInputAvailabilitySource",
                "maxInputAvailabilityEvidenceQuality",
                "trainingOutcomeIds", "trainingOutcomeDateRange",
                "modelVersion", "calibrationVersion", "preprocessingVersion",
                "fitType", "retrospective", "executionTimestamp", "inputs",
                "authoritative")
    for field in required:
        if field not in manifest:
            raise ValueError(f"{context}: missing required field {field}")
    cutoff_res = resolve_cutoff(
        manifest["fitInformationCutoff"], label=f"{context}: fitInformationCutoff")
    recorded_boundary = manifest.get("fitInformationCutoffBoundary")
    if recorded_boundary in (None, ""):
        raise ValueError(f"{context}: fitInformationCutoffBoundary is required")
    if parse_timestamp(recorded_boundary) != parse_timestamp(cutoff_res["boundary"]):
        raise ValueError(
            f"{context}: fitInformationCutoffBoundary disagrees with cutoff")
    recorded_semantics = manifest.get("fitInformationCutoffSemantics")
    if recorded_semantics != cutoff_res["semantics"]:
        raise ValueError(
            f"{context}: fitInformationCutoffSemantics disagrees with cutoff")
    recorded_date_only = manifest.get("fitInformationCutoffDateOnly")
    if not isinstance(recorded_date_only, bool) or \
            recorded_date_only != cutoff_res["dateOnly"]:
        raise ValueError(
            f"{context}: fitInformationCutoffDateOnly disagrees with cutoff")
    recorded_latest_date = manifest.get(
        "fitInformationCutoffLatestIncludedDate")
    if recorded_latest_date in (None, ""):
        raise ValueError(
            f"{context}: fitInformationCutoffLatestIncludedDate is required")
    try:
        recorded_latest_iso = _date(recorded_latest_date).isoformat()
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{context}: fitInformationCutoffLatestIncludedDate must be a date"
        ) from error
    if recorded_latest_iso != cutoff_res["latestIncludedDate"]:
        raise ValueError(
            f"{context}: fitInformationCutoffLatestIncludedDate disagrees "
            "with cutoff")
    max_input_raw = manifest["maxInputAvailability"]
    if _is_date_only_cutoff(max_input_raw):
        max_input = resolve_cutoff(
            max_input_raw, label=f"{context}: maxInputAvailability"
        )["latestAllowedInputAvailability"]
        if manifest.get("maxInputAvailabilityEvidenceQuality") in (
                AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES):
            raise ValueError(
                f"{context}: date-only maxInputAvailability cannot claim "
                "authoritative evidence quality")
    else:
        max_input = canonical_timestamp(
            max_input_raw, label=f"{context}: maxInputAvailability")
    allowed_input = cutoff_res["latestAllowedInputAvailability"]
    if parse_timestamp(max_input) > parse_timestamp(allowed_input):
        raise ValueError(
            f"{context}: maxInputAvailability {max_input} exceeds "
            f"fitInformationCutoff {cutoff_res['value']} allowed availability "
            f"{allowed_input}")
    max_source = manifest.get("maxInputAvailabilitySource")
    if not isinstance(max_source, str) or not max_source.strip():
        raise ValueError(
            f"{context}: maxInputAvailabilitySource must be a nonempty string")
    max_quality = manifest.get("maxInputAvailabilityEvidenceQuality")
    if max_quality not in INPUT_EVIDENCE_QUALITIES:
        raise ValueError(
            f"{context}: invalid maxInputAvailabilityEvidenceQuality "
            f"{max_quality!r}")
    if _is_date_only_cutoff(max_input_raw):
        max_quality = "date_level_approximation"
    ids = manifest.get("trainingOutcomeIds")
    if not isinstance(ids, list) or any(not isinstance(item, str) or not item.strip()
                                        for item in ids):
        raise ValueError(
            f"{context}: trainingOutcomeIds must be a list of nonempty strings")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{context}: trainingOutcomeIds contains duplicates")
    date_range = manifest.get("trainingOutcomeDateRange")
    if not isinstance(date_range, dict) or "from" not in date_range or "to" not in date_range:
        raise ValueError(
            f"{context}: trainingOutcomeDateRange must contain from/to")
    normalized_range = _normalize_training_date_range(
        date_range, cutoff_res, context=context)
    if (normalized_range["to"] is not None
            and normalized_range["to"] > cutoff_res["latestIncludedDate"]):
        raise ValueError(
            f"{context}: trainingOutcomeDateRange.to "
            f"{normalized_range['to']} exceeds fitInformationCutoff "
            f"{cutoff_res['value']}")
    if (normalized_range["from"] is not None
            and normalized_range["from"] > cutoff_res["latestIncludedDate"]):
        raise ValueError(
            f"{context}: trainingOutcomeDateRange.from exceeds "
            "fitInformationCutoff")
    for field in ("modelVersion", "calibrationVersion", "preprocessingVersion"):
        value = manifest.get(field)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{context}: {field} must be a nonempty string or null")
    if not manifest.get("modelVersion"):
        raise ValueError(f"{context}: modelVersion is required")
    if not manifest.get("preprocessingVersion"):
        raise ValueError(f"{context}: preprocessingVersion is required")
    fit_type = manifest.get("fitType")
    if fit_type not in FIT_TYPES:
        raise ValueError(f"{context}: invalid fitType {fit_type!r}")
    retrospective = manifest.get("retrospective")
    if not isinstance(retrospective, bool) or retrospective != (
            fit_type == "retrospective_reconstruction"):
        raise ValueError(f"{context}: retrospective flag disagrees with fitType")
    execution = canonical_timestamp(
        manifest["executionTimestamp"], label=f"{context}: executionTimestamp")
    inputs = manifest["inputs"]
    if not isinstance(inputs, list):
        raise ValueError(f"{context}: inputs must be a list")
    normalized_inputs = []
    for index, entry in enumerate(inputs):
        normalized = normalize_input_provenance(entry, context=f"{context} inputs[{index}]")
        if normalized.get("availableAt") is not None:
            if parse_timestamp(normalized["availableAt"]) > parse_timestamp(max_input):
                raise ValueError(
                    f"{context}: input availability {normalized['availableAt']} "
                    f"exceeds maxInputAvailability {max_input}")
            if parse_timestamp(normalized["availableAt"]) > parse_timestamp(allowed_input):
                raise ValueError(
                    f"{context}: input availability {normalized['availableAt']} "
                    f"exceeds fitInformationCutoff {cutoff_res['value']}")
        normalized_inputs.append(normalized)
    if normalized_inputs:
        computed_max = max(
            (item["availableAt"] for item in normalized_inputs
             if item.get("availableAt") is not None),
            key=lambda value: parse_timestamp(value), default=None)
        if computed_max is not None and max_source == "computed_from_inputs":
            if parse_timestamp(computed_max) != parse_timestamp(max_input):
                raise ValueError(
                    f"{context}: maxInputAvailability disagrees with "
                    "computed input availabilities")
    authoritative_claim = manifest.get("authoritative")
    if not isinstance(authoritative_claim, bool):
        raise ValueError(f"{context}: authoritative must be a boolean")
    computed_authoritative = bool(
        normalized_inputs
        and all(item.get("authoritative") for item in normalized_inputs)
        and max_quality in AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES)
    if authoritative_claim != computed_authoritative:
        raise ValueError(
            f"{context}: authoritative flag disagrees with input provenance")
    if require_authoritative:
        if not authoritative_claim:
            raise ValueError(
                f"{context}: non-authoritative fit evidence cannot qualify for "
                "an authoritative point-in-time gate")
        if not normalized_inputs:
            raise ValueError(
                f"{context}: authoritative fit manifest requires input provenance")
        if any(not item.get("authoritative") for item in normalized_inputs):
            raise ValueError(
                f"{context}: non-authoritative input evidence cannot qualify for "
                "an authoritative point-in-time gate")
        if max_quality not in AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES:
            raise ValueError(
                f"{context}: non-authoritative maxInputAvailability evidence")
    cal_raw = manifest.get("calibrationInformationCutoff")
    if cal_raw not in (None, ""):
        cal_res = resolve_cutoff(
            cal_raw, label=f"{context}: calibrationInformationCutoff")
        for key, expected in (
                ("calibrationInformationCutoffBoundary", cal_res["boundary"]),
                ("calibrationInformationCutoffSemantics", cal_res["semantics"])):
            recorded = manifest.get(key)
            if recorded in (None, ""):
                continue
            if key.endswith("Boundary"):
                matches = parse_timestamp(recorded) == parse_timestamp(expected)
            else:
                matches = recorded == expected
            if not matches:
                raise ValueError(f"{context}: {key} disagrees with cutoff")
    case_constraints = any(
        value is not None for value in (target_date, fold, evaluation_start))
    cutoff_origin = None
    if origin is not None:
        cutoff_origin = canonical_origin(origin, context=context)
    if cutoff_origin is not None or case_constraints:
        # Even without a prediction origin, supplied target-date,
        # evaluation-start and fold constraints are validated through the
        # shared cutoff validator.  A targetDate alone (or any case-time
        # constraint without a fold window) requires an explicit origin or
        # earliest evaluation time and fails closed inside the validator.
        validate_information_cutoff(
            manifest["fitInformationCutoff"], origin=cutoff_origin,
            label="fitInformationCutoff", target_date=target_date, fold=fold,
            evaluation_start=evaluation_start, context=context)
        if cutoff_origin is not None:
            if parse_timestamp(max_input) >= parse_timestamp(cutoff_origin):
                raise ValueError(
                    f"{context}: fit cutoff leakage: maxInputAvailability "
                    f"{max_input} is not strictly before origin {cutoff_origin}")
        if cal_raw not in (None, ""):
            validate_information_cutoff(
                cal_raw, origin=cutoff_origin,
                label="calibrationInformationCutoff", target_date=target_date,
                fold=fold, evaluation_start=evaluation_start, context=context)
        if manifest.get("artifactCutoffs") is not None:
            validate_artifact_cutoffs(
                manifest["artifactCutoffs"], origin=cutoff_origin,
                target_date=target_date, fold=fold,
                evaluation_start=evaluation_start, context=context)
    elif manifest.get("artifactCutoffs") is not None:
        if not isinstance(manifest["artifactCutoffs"], dict):
            raise ValueError(f"{context}: artifactCutoffs must be a mapping")
        for role, cutoff in manifest["artifactCutoffs"].items():
            role_name = str(role)
            if role_name not in FIT_ARTIFACT_ROLES:
                raise ValueError(
                    f"{context}: unknown artifactCutoffs role {role_name!r}; "
                    f"allowed={list(FIT_ARTIFACT_ROLES)}")
            resolve_cutoff(
                cutoff, label=f"{context}: artifactCutoffs[{role_name}]")
    if evaluated_outcome_ids is not None:
        evaluated = {str(item) for item in evaluated_outcome_ids}
        overlap = sorted(set(ids) & evaluated)
        if overlap:
            raise ValueError(
                f"{context}: evaluated outcome(s) appear in fit trainingOutcomeIds: "
                f"{overlap[:3]}")
    result = dict(manifest)
    result["trainingOutcomeDateRange"] = normalized_range
    result["executionTimestamp"] = execution
    result["maxInputAvailability"] = max_input
    result["maxInputAvailabilityEvidenceQuality"] = max_quality
    if inputs:
        result["inputs"] = normalized_inputs
    return result


def origin_for_day(day, utc_hour=12):
    """Default date-level replay origin for a US-local target date.

    12:00 UTC (07:00 ET) is after every prior-day NBA game and before any
    target-day game, so games dated before the target date are known while the
    target date itself is never used.
    """
    hour = max(0, min(23, int(utc_hour)))
    return _date(day).isoformat() + f"T{hour:02d}:00:00+00:00"


def origin_midnight(day):
    return _date(day).isoformat() + "T00:00:00+00:00"


def known_date_bound(origin, target_date=None, *, policy="strict",
                     date_bound_inclusive=None):
    """Return the exclusive date bound for completed rows usable at ``origin``.

    ``strict`` implements the conservative noon-UTC rule.  ``refresh`` is used
    by the live refresh path where the caller separately identifies same-day
    finals; without an explicit inclusive bound it admits rows through the UTC
    date (exclusive bound next day).
    """
    dt = parse_timestamp(origin)
    if date_bound_inclusive is not None:
        bound = _date(date_bound_inclusive) + timedelta(days=1)
    elif policy == "refresh":
        bound = dt.date() + timedelta(days=1)
    elif policy == "strict":
        bound = dt.date() if dt.hour >= 12 else dt.date() - timedelta(days=1)
    else:
        raise ValueError(f"unknown origin policy: {policy!r}")
    if target_date is not None:
        cap = _date(target_date)
        if bound > cap:
            bound = cap
    return bound.isoformat()


def information_cutoff(origin):
    return canonical_origin(origin)


def deployment_seed(player_id):
    """The seed used by the published forecast path for a player."""
    return int(hashlib.sha256(
        f"{player_id}:{SIMULATION_SEED_VERSION}".encode()).hexdigest()[:16], 16)


def paired_seed(*parts):
    return int(hashlib.sha256("|".join(str(part) for part in parts).encode()).hexdigest()[:16], 16)


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_sha256(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Versioned fitted artifacts

def _latest_included_date(kind, payload, explicit=None):
    """Resolve an inclusive latest-training-date cutoff for fitted artifacts."""
    if explicit is not None:
        text = str(explicit)
        try:
            return parse_timestamp(text).date().isoformat()
        except (TypeError, ValueError):
            return None
    through = None
    if isinstance(payload, dict):
        through = payload.get("fitCutoff") or payload.get("through")
        if through is None and isinstance(payload.get("model"), dict):
            through = payload["model"].get("through")
    if through is None:
        return None
    text = str(through)
    inclusive_fit = kind in {"form_hmm", "role_priors", "closing_model"}
    if inclusive_fit:
        # HMM/priors/closing fits receive an explicit strict-before cutoff date
        # (or a refresh cutoff at midnight after the last included date), so
        # the latest included game date is the prior calendar day.
        try:
            return (parse_timestamp(text).date() - timedelta(days=1)).isoformat()
        except (TypeError, ValueError):
            return None
    try:
        return parse_timestamp(text).date().isoformat()
    except (TypeError, ValueError):
        return None


def make_artifact(kind, payload, *, fit_cutoff, available_at=None, model_version=None,
                  scoring_version_value=None, version=None, source="refresh",
                  strict_prospective=True, extra=None, fit_manifest=None,
                  max_input_availability=None, training_outcome_ids=None,
                  training_outcome_date_range=None, training_date_range=None,
                  calibration_version=None, preprocessing_version=None,
                  feature_version=None, fit_type=None, retrospective=None,
                  execution_timestamp=None, inputs=None, artifact_cutoffs=None,
                  calibration_information_cutoff=None,
                  max_input_availability_quality=None,
                  max_input_availability_source=None):
    """Build a self-describing artifact envelope with a versioned fit manifest.

    ``fit_cutoff`` may be a date-only inclusive cutoff (conservatively treated
    as the end of that UTC day) or an exact UTC timestamp.  Eligibility requires
    the resolved cutoff boundary strictly before the forecast origin (and the
    artifact's own ``available_at <= origin``).  Legacy top-level ``fitCutoff``
    fields remain present for older readers while ``fitManifest`` carries the
    complete point-in-time fit manifest.
    """
    if kind not in KNOWN_FIT_KINDS:
        raise ValueError(f"unknown artifact kind: {kind!r}")
    available = canonical_timestamp(
        available_at, label="available_at", required=False)
    point_in_time_args = {
        "max_input_availability": max_input_availability,
        "training_outcome_ids": training_outcome_ids,
        "training_outcome_date_range": training_outcome_date_range,
        "training_date_range": training_date_range,
        "calibration_version": calibration_version,
        "preprocessing_version": preprocessing_version,
        "feature_version": feature_version,
        "fit_type": fit_type,
        "retrospective": retrospective,
        "execution_timestamp": execution_timestamp,
        "inputs": inputs,
        "artifact_cutoffs": artifact_cutoffs,
        "calibration_information_cutoff": calibration_information_cutoff,
        "max_input_availability_quality": max_input_availability_quality,
        "max_input_availability_source": max_input_availability_source,
    }
    if is_placeholder_cutoff(fit_cutoff):
        if fit_manifest is not None:
            conflicting = [key for key, value in point_in_time_args.items()
                           if value is not None]
            if conflicting:
                raise ValueError(
                    "fit_manifest cannot be combined with fit metadata "
                    f"arguments: {conflicting}")
            if fit_manifest.get("fitManifestStatus") != FIT_MANIFEST_PLACEHOLDER_STATUS:
                raise ValueError(
                    "placeholder fit_cutoff requires a placeholder fitManifest")
            manifest = validate_fit_manifest(
                fit_manifest, context=f"{kind} artifact fit manifest",
                allow_placeholder=True)
            raw_value = ("unspecified" if fit_cutoff in (None, "")
                         else str(fit_cutoff))
            if manifest.get("fitInformationCutoff") != raw_value:
                raise ValueError(
                    "fit manifest cutoff disagrees with artifact fit_cutoff")
            if model_version is not None and str(model_version) != str(
                    manifest.get("modelVersion")):
                raise ValueError(
                    "artifact model_version disagrees with fitManifest")
            model_version_value = (
                str(model_version) if model_version is not None
                else manifest.get("modelVersion"))
        else:
            if any(value is not None for value in (
                    max_input_availability, training_outcome_ids,
                    training_outcome_date_range, training_date_range,
                    inputs, artifact_cutoffs, calibration_information_cutoff,
                    fit_type, retrospective, max_input_availability_quality,
                    max_input_availability_source)):
                raise ValueError(
                    "placeholder fit_cutoff cannot carry point-in-time fit evidence")
            raw_value = ("unspecified" if fit_cutoff in (None, "")
                         else str(fit_cutoff))
            model_version_value = (
                str(model_version) if model_version is not None
                else (str(version) if version is not None else "unspecified"))
            manifest = make_placeholder_fit_manifest(
                raw_value, model_version=model_version_value,
                calibration_version=calibration_version,
                preprocessing_version=(
                    str(preprocessing_version)
                    if preprocessing_version not in (None, "")
                    else model_version_value),
                feature_version=feature_version,
                execution_timestamp=execution_timestamp)
        cutoff_value = manifest["fitInformationCutoff"]
        cutoff_semantics = manifest["fitInformationCutoffSemantics"]
        cutoff_boundary = None
    else:
        cutoff_res = resolve_cutoff(fit_cutoff, label="fit_cutoff")
        cutoff_value = cutoff_res["value"]
        cutoff_semantics = cutoff_res["semantics"]
        cutoff_boundary = cutoff_res["boundary"]
        if fit_manifest is not None:
            conflicting = [key for key, value in point_in_time_args.items()
                           if value is not None]
            if conflicting:
                raise ValueError(
                    "fit_manifest cannot be combined with fit metadata "
                    f"arguments: {conflicting}")
            validated_manifest = validate_fit_manifest(
                fit_manifest, context=f"{kind} artifact fit manifest")
            if validated_manifest["fitInformationCutoff"] != cutoff_value:
                raise ValueError(
                    "fit manifest cutoff disagrees with artifact fit_cutoff")
            if model_version is not None and str(model_version) != str(
                    validated_manifest.get("modelVersion")):
                raise ValueError(
                    "artifact model_version disagrees with fitManifest")
            model_version_value = (
                str(model_version) if model_version is not None
                else validated_manifest.get("modelVersion"))
            manifest = validated_manifest
        else:
            model_version_value = (
                str(model_version) if model_version is not None
                else (str(version) if version is not None else "unspecified"))
            preprocessing_version_value = (
                str(preprocessing_version)
                if preprocessing_version is not None
                else model_version_value)
            if fit_type is None:
                fit_type = ("contemporaneous_saved_artifact"
                            if source == "refresh"
                            else "retrospective_reconstruction")
            manifest = make_fit_manifest(
                fit_information_cutoff=cutoff_value,
                max_input_availability=max_input_availability,
                training_outcome_ids=training_outcome_ids,
                training_outcome_date_range=(
                    training_outcome_date_range
                    if training_outcome_date_range is not None
                    else training_date_range),
                model_version=model_version_value,
                calibration_version=calibration_version,
                preprocessing_version=preprocessing_version_value,
                feature_version=feature_version,
                fit_type=fit_type, retrospective=retrospective,
                execution_timestamp=execution_timestamp, inputs=inputs,
                artifact_cutoffs=artifact_cutoffs,
                calibration_information_cutoff=calibration_information_cutoff,
                max_input_availability_quality=max_input_availability_quality,
                max_input_availability_source=max_input_availability_source)
    envelope = {
        "artifactSchema": ARTIFACT_SCHEMA_VERSION,
        "kind": kind,
        "version": version or model_version_value,
        "modelVersion": model_version_value,
        "scoringVersion": scoring_version_value,
        "fitCutoff": cutoff_value,
        "fitCutoffSemantics": cutoff_semantics,
        "fitCutoffBoundary": cutoff_boundary,
        "fitManifest": manifest,
        "availableAt": available,
        "source": source,
        "strictProspective": bool(strict_prospective),
        "payload": payload,
    }
    if extra:
        envelope.update(extra)
    return envelope


def artifact_key(envelope):
    fit_raw = str(envelope.get("fitCutoff") or "na")
    try:
        fit_res = resolve_cutoff(fit_raw)
        fit = (fit_res["value"].replace("-", "") if fit_res["dateOnly"]
               else parse_timestamp(fit_res["boundary"]).strftime("%Y%m%dT%H%M%SZ"))
    except (TypeError, ValueError):
        fit = fit_raw.replace("-", "")
    available = envelope.get("availableAt")
    if available:
        try:
            parsed = parse_timestamp(available)
            # Keep the historical whole-second key format, but retain
            # fractional seconds so two immutable publications in the same
            # second cannot collide on one versioned artifact key.
            stamp = (parsed.strftime("%Y%m%dT%H%M%S.%fZ")
                     if parsed.microsecond else
                     parsed.strftime("%Y%m%dT%H%M%SZ"))
        except (TypeError, ValueError):
            stamp = str(available).replace(":", "").replace("-", "").replace("+", "p")
    else:
        stamp = "unknown"
    version = str(envelope.get("version") or envelope.get("modelVersion") or "na")
    score = str(envelope.get("scoringVersion") or "na")
    return ":".join(("artifact", str(envelope["kind"]), version, score, fit, stamp))


def store_artifact(db, kind, payload, *, fit_cutoff, available_at=None, model_version=None,
                   scoring_version_value=None, version=None, source="refresh",
                   strict_prospective=True, extra=None, legacy_key=None,
                   legacy_payload=None, fit_manifest=None, **fit_kwargs):
    """Persist a versioned artifact envelope and optionally its legacy key."""
    envelope = make_artifact(
        kind, payload, fit_cutoff=fit_cutoff, available_at=available_at,
        model_version=model_version, scoring_version_value=scoring_version_value,
        version=version, source=source, strict_prospective=strict_prospective,
        extra=extra, fit_manifest=fit_manifest, **fit_kwargs)
    key = artifact_key(envelope)
    db.execute("INSERT OR REPLACE INTO inputs(name, body) VALUES (?,?)",
               (key, pack(envelope)))
    if legacy_key is not None:
        db.execute("INSERT OR REPLACE INTO inputs(name, body) VALUES (?,?)",
                   (legacy_key, pack(legacy_payload if legacy_payload is not None else payload)))
    return {"key": key, "envelope": envelope, "legacyKey": legacy_key}


def parse_artifact_record(name, body):
    """Normalize a versioned or legacy fitted-artifact input row.

    Returns ``None`` for unrelated inputs.  Legacy rows are parsed so they can
    be audited, but are labelled as unversioned approximations when selected.
    """
    key = str(name)
    try:
        raw = unpack(body)
    except Exception:
        return None
    kind = version = model_version = score_version = None
    fit_cutoff = available_at = None
    fit_manifest = None
    payload = None
    legacy = False
    strict_prospective = True
    stored_approximation_labels = None
    if key.startswith("artifact:"):
        parts = key.split(":")
        if len(parts) < 6 or parts[1] not in KNOWN_FIT_KINDS:
            return None
        if not isinstance(raw, dict) or raw.get("artifactSchema") != ARTIFACT_SCHEMA_VERSION:
            return None
        kind = raw.get("kind")
        if kind != parts[1]:
            return None
        version = raw.get("version")
        model_version = raw.get("modelVersion")
        score_version = raw.get("scoringVersion")
        fit_cutoff = raw.get("fitCutoff")
        fit_manifest = raw.get("fitManifest")
        if fit_manifest is not None and not isinstance(fit_manifest, dict):
            return None
        available_at = raw.get("availableAt")
        payload = raw.get("payload")
        strict_prospective = bool(raw.get("strictProspective", True))
        raw_labels = raw.get("approximationLabels")
        if isinstance(raw_labels, (list, tuple)):
            stored_approximation_labels = [
                str(item).strip() for item in raw_labels
                if isinstance(item, str) and item.strip()]
    elif key.startswith("validation:"):
        parts = key.split(":")
        if len(parts) < 3 or not isinstance(raw, dict):
            return None
        legacy = True
        kind = "calibration"
        score_version = parts[1]
        version = parts[2]
        model_version = raw.get("modelVersion") or version
        payload = raw
        fit_cutoff = raw.get("fitCutoff") or raw.get("through")
        available_at = raw.get("availableAt")
        strict_prospective = bool(raw.get("strictProspective", False))
    elif key.startswith("form_hmm:"):
        if not isinstance(raw, dict):
            return None
        legacy = True
        kind = "form_hmm"
        version = key.split(":", 1)[1]
        model_version = version
        payload = raw
        fit_cutoff = raw.get("fitCutoff")
        if fit_cutoff is None:
            fit_cutoff = _latest_included_date(kind, raw)
        available_at = raw.get("availableAt")
        strict_prospective = bool(raw.get("strictProspective", False))
    elif key.startswith("closing_model:"):
        if not isinstance(raw, dict):
            return None
        legacy = True
        kind = "closing_model"
        version = key.split(":", 1)[1]
        model_version = version
        fit_cutoff = raw.get("fitCutoff")
        if fit_cutoff is None:
            fit_cutoff = _latest_included_date(kind, raw)
        payload = raw.get("model") if isinstance(raw.get("model"), dict) else raw
        available_at = raw.get("availableAt")
        strict_prospective = bool(raw.get("strictProspective", False))
    elif key.startswith("role_priors:"):
        if not isinstance(raw, dict):
            return None
        legacy = True
        kind = "role_priors"
        version = key.split(":", 1)[1]
        model_version = version
        payload = raw.get("payload", raw)
        fit_cutoff = raw.get("fitCutoff") or _latest_included_date(kind, raw)
        available_at = raw.get("availableAt")
        strict_prospective = bool(raw.get("strictProspective", False))
    else:
        return None
    fit_boundary = fit_semantics = fit_date_only = None
    if fit_cutoff is not None:
        try:
            fit_resolved = resolve_cutoff(fit_cutoff)
            fit_cutoff = fit_resolved["value"]
            fit_boundary = fit_resolved["boundary"]
            fit_semantics = fit_resolved["semantics"]
            fit_date_only = fit_resolved["dateOnly"]
        except (TypeError, ValueError):
            # Preserve the raw invalid value so eligibility reports
            # ARTIFACT_INVALID_FIT_CUTOFF instead of treating it as missing.
            fit_cutoff = str(fit_cutoff)
    return {
        "key": key,
        "kind": kind,
        "version": version,
        "modelVersion": model_version,
        "scoringVersion": score_version,
        "fitCutoff": fit_cutoff,
        "fitCutoffBoundary": fit_boundary,
        "fitCutoffSemantics": fit_semantics,
        "fitCutoffDateOnly": fit_date_only,
        "fitManifest": fit_manifest,
        "availableAt": iso_timestamp(available_at) if available_at else None,
        "legacy": legacy,
        "strictProspectiveFlag": strict_prospective,
        # D50: provenance labels persisted on a versioned artifact (for
        # example a legacy cache row converted during refresh) are
        # reconstructed by eligibility so retries keep the same labels.
        "approximationLabels": stored_approximation_labels,
        "payload": payload,
        "envelope": raw if not legacy else None,
    }


def list_artifact_records(db):
    try:
        rows = list(db.execute("SELECT name, body FROM inputs"))
    except sqlite3.Error:
        return []
    records = []
    for name, body in rows:
        record = parse_artifact_record(name, body)
        if record is not None:
            records.append(record)
    return records


# D01b calibration serving disposition contract.  A fitted calibration result
# may only be installed into serving artifacts or selected for a forecast when
# its producer explicitly declares it deployable, the applicable release gate
# passed on real evidence, provenance/scope/model/scoring match the current
# request, and no top-level/nested disposition contradicts another.  A bare
# truthy payload, authoritative labels or strictness flag alone never
# authorises deployment.  D01a owns the producer fields; this consumer
# normalises the documented top-level/nested fields and fails closed on
# missing, malformed, contradictory or non-deployable claims.
CALIBRATION_SERVING_CONTRACT_VERSION = (
    "d01b-calibration-serving-disposition-1")
CALIBRATION_DISPOSITION_KEYS = (
    "deploymentDisposition", "releaseDisposition", "calibrationDisposition",
    "servingDisposition", "calibrationServingDisposition",
    "calibrationReleaseDisposition", "fitDisposition", "disposition")
CALIBRATION_DEPLOYABLE_KEYS = (
    "deployable", "deployableForServing", "deploymentEligible",
    "servingEligible", "servingAllowed", "releaseEligible",
    "productionEligible", "eligibleForServing", "calibrationDeployable",
    "calibrationServingEligible", "eligible")
CALIBRATION_STATUS_POSITIVE = {
    "deployable", "deployed", "deployment_eligible", "eligible",
    "eligible_for_serving", "serving_eligible", "released",
    "released_for_serving", "pass", "passed", "approved"}
CALIBRATION_STATUS_NEGATIVE = {
    "diagnostic", "diagnostic_only", "diagnostic-only", "failed",
    "failed_gate", "fallback", "released_fallback_retained",
    "retained_default", "legacy_unverified", "legacy-unverified",
    "unavailable", "malformed", "rejected", "not_deployable",
    "not_deployable_diagnostic", "historical_only", "retrospective"}
_CALIBRATION_NEGATIVE_BOOL_RULES = (
    ("diagnosticOnly", True, "CALIBRATION_DIAGNOSTIC_ONLY"),
    ("releasedFallbackRetained", True, "CALIBRATION_RELEASED_FALLBACK_RETAINED"),
    ("retainedDefault", True, "CALIBRATION_RETAINED_DEFAULT"),
    ("gatePassed", False, "CALIBRATION_GATE_FAILED"),
    ("authoritativeFitEligible", False, "CALIBRATION_NOT_AUTHORITATIVE_FIT"),
    ("originEvidenceAuthoritative", False,
     "CALIBRATION_ORIGIN_EVIDENCE_NOT_AUTHORITATIVE"),
    ("legacyDiagnosticFallback", True, "CALIBRATION_LEGACY_UNVERIFIED"),
    ("historicalRetrospective", True, "CALIBRATION_DIAGNOSTIC_ONLY"),
    ("syntheticFixture", True, "CALIBRATION_SYNTHETIC_NOT_DEPLOYABLE"),
    ("untouchedReleaseCheck", False, "CALIBRATION_EVIDENCE_NOT_REAL"),
    ("realEvidence", False, "CALIBRATION_EVIDENCE_NOT_REAL"),
    ("independentPerformanceEstimate", False,
     "CALIBRATION_NOT_INDEPENDENT_ESTIMATE"),
    ("frozenPredictionsPreserved", False, "CALIBRATION_GATE_FAILED"),
    ("selectionUsesReleaseCheckOutcomes", True,
     "CALIBRATION_SELECTION_LEAKAGE"),
    ("releaseCheckOutcomesUsedInSelection", True,
     "CALIBRATION_SELECTION_LEAKAGE"),
    ("releaseCheckOutcomesUsedInFrozenPredictions", True,
     "CALIBRATION_SELECTION_LEAKAGE"),
    ("candidateSelectionCompletedBeforeReleaseCheck", False,
     "CALIBRATION_SELECTION_LEAKAGE"),
    ("fallback", True, "CALIBRATION_DIAGNOSTIC_ONLY"),
    ("fitResultAvailable", False, "CALIBRATION_RESULT_UNAVAILABLE"),
)


def _calibration_disposition_entries(payload):
    """Return ``[(path, mapping)]`` for disposition-bearing containers."""
    entries = []
    seen = set()

    def add(mapping, path, depth=0):
        if not isinstance(mapping, dict) or id(mapping) in seen:
            return
        seen.add(id(mapping))
        entries.append((path, mapping))
        if depth >= 2:
            return
        for key in CALIBRATION_DISPOSITION_KEYS:
            value = mapping.get(key)
            if isinstance(value, dict):
                add(value, f"{path}.{key}", depth + 1)

    add(payload, "result")
    for key in ("fitMetadata", "replayProvenance", "releaseCheck",
                "selectionGate", "artifact"):
        value = payload.get(key)
        if isinstance(value, dict):
            add(value, key, 0)
    return entries


def _calibration_scope_records(entries, record=None):
    scopes = []
    seen = set()
    for path, mapping in entries:
        for key in ("evidenceScope", "scope", "requestedScope"):
            value = mapping.get(key)
            if isinstance(value, dict) and id(value) not in seen:
                seen.add(id(value))
                scopes.append((f"{path}.{key}", value))
        if any(key in mapping for key in (
                "requestedLeague", "requestedSeason", "requestedRoster")):
            scopes.append((f"{path}.fields", mapping))
    if isinstance(record, dict):
        envelope = record.get("envelope")
        if isinstance(envelope, dict):
            for key in ("evidenceScope", "scope"):
                value = envelope.get(key)
                if isinstance(value, dict) and id(value) not in seen:
                    seen.add(id(value))
                    scopes.append((f"envelope.{key}", value))
    return scopes


def _calibration_scope_values(scope_record):
    values = {}
    field_keys = {
        "league": ("requestedLeague", "leagueId", "league"),
        "season": ("requestedSeason", "season"),
        "roster": ("requestedRoster", "rosterId", "roster"),
    }
    conflicts = []
    for field, keys in field_keys.items():
        found = []
        for key in keys:
            raw = scope_record.get(key)
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                continue
            if field == "season":
                normalized, error = _scope_season(raw)
                if error is not None:
                    conflicts.append(f"{field}:invalid")
                    continue
            else:
                normalized = _scope_text(raw)
            if normalized is not None:
                found.append(str(normalized))
        unique = sorted(set(found))
        if len(unique) > 1:
            conflicts.append(f"{field}:internal")
        elif unique:
            values[field] = unique[0]
    client_sha = None
    for key in ("scoringWeightsSha256", "scoring_weights_sha256"):
        raw = scope_record.get(key)
        if isinstance(raw, str) and raw.strip():
            client_sha = raw.strip()
            break
    if client_sha is not None:
        values["scoring_weights_sha256"] = client_sha
    return values, conflicts


def calibration_result_disposition(payload, *, model_version=None,
                                   scoring_version_value=None, scope=None,
                                   record=None, context="calibration"):
    """Validate deployability of a fitted calibration result or stored artifact.

    This is the D01b consumer of D01a's release/diagnostic/fallback
    disposition.  A result is deployable only when the D01a C12 single release
    gate explicitly passed on real predeclared evidence (or an explicit
    deployable/positive disposition claim is present), the frozen manifest,
    predeclaration, fit identity, model/scoring versions and requested
    league/season/roster/scoring-weights scope all match, the provenance
    fields agree and no top-level/nested disposition contradicts another.
    Truthy payloads, authoritative labels or a strictness flag alone never
    authorize deployment.  Historical reporting can inspect the same payload
    through ``calibration_result_disposition`` without treating it as
    serving-eligible.
    """
    reasons = []
    conflicts = []
    checks = {}
    if not isinstance(payload, dict) or not payload:
        return {
            "contractVersion": CALIBRATION_SERVING_CONTRACT_VERSION,
            "deployable": False,
            "reason": "CALIBRATION_RESULT_MISSING_OR_MALFORMED",
            "reasons": ["CALIBRATION_RESULT_MISSING_OR_MALFORMED"],
            "conflicts": [], "checks": {},
            "context": context,
        }
    entries = _calibration_disposition_entries(payload)
    malformed = []
    bool_claims = defaultdict(list)
    deployable_claims = []
    status_claims = []
    evidence_classes = []
    gate_statuses = []
    accuracy_statuses = []
    for path, mapping in entries:
        for attr in [rule[0] for rule in _CALIBRATION_NEGATIVE_BOOL_RULES] + [
                "fitInformationCutoffAuthoritative"]:
            if attr not in mapping:
                continue
            value = mapping[attr]
            if value is None:
                continue
            if isinstance(value, bool):
                bool_claims[attr].append((path, value))
            else:
                malformed.append(f"{path}.{attr}")
        for key in CALIBRATION_DEPLOYABLE_KEYS:
            if key not in mapping:
                continue
            value = mapping[key]
            if value is None:
                continue
            if isinstance(value, bool):
                deployable_claims.append((f"{path}.{key}", value))
            else:
                malformed.append(f"{path}.{key}")
        for key in ("status", "releaseStatus", "dispositionStatus"):
            value = mapping.get(key)
            if value is None:
                continue
            if not isinstance(value, str):
                malformed.append(f"{path}.{key}")
                continue
            normalized = value.strip().casefold().replace(" ", "_")
            status_claims.append((f"{path}.{key}", normalized))
        if "evidenceClass" in mapping:
            value = mapping.get("evidenceClass")
            if value is None or (isinstance(value, str) and not value.strip()):
                malformed.append(f"{path}.evidenceClass")
            elif not isinstance(value, str):
                malformed.append(f"{path}.evidenceClass")
            else:
                evidence_classes.append((f"{path}.evidenceClass", value.strip()))
        if "gateStatus" in mapping:
            value = mapping.get("gateStatus")
            if value is None:
                continue
            if not isinstance(value, str) or not value.strip():
                malformed.append(f"{path}.gateStatus")
            else:
                gate_statuses.append((f"{path}.gateStatus", value.strip()))
        if "accuracyClaimStatus" in mapping:
            value = mapping.get("accuracyClaimStatus")
            if value is None:
                continue
            if not isinstance(value, str) or not value.strip():
                malformed.append(f"{path}.accuracyClaimStatus")
            else:
                accuracy_statuses.append(
                    (f"{path}.accuracyClaimStatus", value.strip()))
    for key in CALIBRATION_DISPOSITION_KEYS:
        if key not in payload:
            continue
        value = payload.get(key)
        if isinstance(value, str):
            normalized = value.strip().casefold().replace(" ", "_")
            if normalized:
                status_claims.append((f"result.{key}", normalized))

    # Cross-check duplicate boolean claims.  Conflicting top-level and nested
    # dispositions fail closed with an explicit conflict reason.
    for attr, values in sorted(bool_claims.items()):
        unique = {value for _, value in values}
        if len(unique) > 1:
            conflicts.append(attr)
            reasons.append(f"CALIBRATION_DISPOSITION_CONFLICT:{attr}")
    for attr, negative_value, code in _CALIBRATION_NEGATIVE_BOOL_RULES:
        values = [value for _, value in bool_claims.get(attr, ())]
        if any(value is negative_value for value in values):
            reasons.append(code)
    if bool_claims.get("fitInformationCutoffAuthoritative"):
        if any(value is False for _, value in bool_claims[
                "fitInformationCutoffAuthoritative"]):
            reasons.append("CALIBRATION_CUTOFF_NOT_AUTHORITATIVE")

    if malformed:
        reasons.append("CALIBRATION_DISPOSITION_MALFORMED")
        checks["malformedFields"] = sorted(set(malformed))

    # Explicit deployable claim and labelled status (optional wrapper fields;
    # D01a producer results carry the explicit C12 release-gate fields below).
    deployable_false = [path for path, value in deployable_claims if value is False]
    deployable_true = [path for path, value in deployable_claims if value is True]
    if deployable_true and deployable_false:
        conflicts.append("deployable")
        reasons.append("CALIBRATION_DISPOSITION_CONFLICT:deployable")
    positive_status = []
    negative_status = []
    for path, status in status_claims:
        if status in CALIBRATION_STATUS_POSITIVE:
            positive_status.append((path, status))
        elif status in CALIBRATION_STATUS_NEGATIVE:
            negative_status.append((path, status))
        else:
            reasons.append("CALIBRATION_DISPOSITION_INVALID_STATUS")
            checks.setdefault("invalidStatuses", []).append(f"{path}={status}")
    if positive_status and negative_status:
        conflicts.append("status")
        reasons.append("CALIBRATION_DISPOSITION_CONFLICT:status")
    if (deployable_true and negative_status) or (
            deployable_false and positive_status):
        conflicts.append("deployableStatus")
        reasons.append("CALIBRATION_DISPOSITION_CONFLICT:deployableStatus")
    if negative_status and not deployable_true and not positive_status:
        reasons.append("CALIBRATION_DISPOSITION_NOT_DEPLOYABLE")
    if deployable_false:
        reasons.append("CALIBRATION_DISPOSITION_NOT_DEPLOYABLE")

    d01a_failures = []

    def d01a_require(condition, code):
        if condition:
            return True
        reasons.append(code)
        d01a_failures.append(code)
        return False

    # Evidence class consistency and C12 real predeclared release gate.
    evidence_class = None
    class_values = sorted({value for _, value in evidence_classes})
    if len(class_values) > 1:
        conflicts.append("evidenceClass")
        reasons.append("CALIBRATION_DISPOSITION_CONFLICT:evidenceClass")
        d01a_failures.append("CALIBRATION_DISPOSITION_CONFLICT:evidenceClass")
    elif class_values:
        evidence_class = class_values[0]
    release_check = payload.get("releaseCheck")
    if not isinstance(release_check, dict):
        reasons.append("CALIBRATION_GATE_MISSING")
        d01a_failures.append("CALIBRATION_GATE_MISSING")
        checks["gatePassed"] = False
        release_check = {}
    gate_passed = release_check.get("gatePassed")
    if not isinstance(gate_passed, bool):
        reasons.append("CALIBRATION_GATE_MISSING")
        d01a_failures.append("CALIBRATION_GATE_MISSING")
    elif not gate_passed:
        reasons.append("CALIBRATION_GATE_FAILED")
        d01a_failures.append("CALIBRATION_GATE_FAILED")
    else:
        checks["gatePassed"] = True
    retained = release_check.get("retainedDefault")
    if retained is True:
        reasons.append("CALIBRATION_RETAINED_DEFAULT")
        d01a_failures.append("CALIBRATION_RETAINED_DEFAULT")
    elif retained is not False:
        reasons.append("CALIBRATION_GATE_MISSING")
        d01a_failures.append("CALIBRATION_GATE_MISSING")
    gate_status = release_check.get("gateStatus")
    if not isinstance(gate_status, str) or not gate_status.strip():
        reasons.append("CALIBRATION_GATE_MISSING")
        d01a_failures.append("CALIBRATION_GATE_MISSING")
    elif gate_status != "CANDIDATE_PASSED_RELEASE_GATE":
        reasons.append("CALIBRATION_GATE_FAILED")
        d01a_failures.append("CALIBRATION_GATE_FAILED")
    if release_check.get("evidenceClass") != "predeclared_release_check":
        reasons.append("CALIBRATION_EVIDENCE_CLASS_NOT_DEPLOYABLE")
        d01a_failures.append("CALIBRATION_EVIDENCE_CLASS_NOT_DEPLOYABLE")
    if release_check.get("realEvidence") is not True:
        reasons.append("CALIBRATION_EVIDENCE_NOT_REAL")
        d01a_failures.append("CALIBRATION_EVIDENCE_NOT_REAL")
    if release_check.get("syntheticFixture") is not False:
        reasons.append("CALIBRATION_SYNTHETIC_NOT_DEPLOYABLE")
        d01a_failures.append("CALIBRATION_SYNTHETIC_NOT_DEPLOYABLE")
    if release_check.get("historicalRetrospective") is not False:
        reasons.append("CALIBRATION_DIAGNOSTIC_ONLY")
        d01a_failures.append("CALIBRATION_DIAGNOSTIC_ONLY")
    if release_check.get("untouchedReleaseCheck") is not True:
        reasons.append("CALIBRATION_EVIDENCE_NOT_REAL")
        d01a_failures.append("CALIBRATION_EVIDENCE_NOT_REAL")
    accuracy_claim = release_check.get("accuracyClaimStatus")
    if accuracy_claim != "predeclared_release_check_real_evidence_declared":
        reasons.append("CALIBRATION_ACCURACY_CLAIM_NOT_DEPLOYABLE")
        d01a_failures.append("CALIBRATION_ACCURACY_CLAIM_NOT_DEPLOYABLE")
    if release_check.get("independentPerformanceEstimate") is not True:
        reasons.append("CALIBRATION_NOT_INDEPENDENT_ESTIMATE")
        d01a_failures.append("CALIBRATION_NOT_INDEPENDENT_ESTIMATE")
    failed_reasons = release_check.get("failedReasons")
    if not isinstance(failed_reasons, list) or failed_reasons:
        reasons.append("CALIBRATION_GATE_FAILED")
        d01a_failures.append("CALIBRATION_GATE_FAILED")
    rules = release_check.get("rules")
    applicable = 0
    if not isinstance(rules, list) or not rules:
        reasons.append("CALIBRATION_GATE_MISSING")
        d01a_failures.append("CALIBRATION_GATE_MISSING")
    else:
        for rule in rules:
            if not isinstance(rule, dict):
                reasons.append("CALIBRATION_GATE_MISSING")
                d01a_failures.append("CALIBRATION_GATE_MISSING")
                continue
            rule_applicable = rule.get("applicable", True)
            if not isinstance(rule_applicable, bool):
                reasons.append("CALIBRATION_GATE_MISSING")
                d01a_failures.append("CALIBRATION_GATE_MISSING")
                continue
            if not rule_applicable:
                continue
            applicable += 1
            if rule.get("passed") is not True:
                reasons.append("CALIBRATION_GATE_FAILED")
                d01a_failures.append("CALIBRATION_GATE_FAILED")
        if applicable == 0:
            reasons.append("CALIBRATION_GATE_MISSING")
            d01a_failures.append("CALIBRATION_GATE_MISSING")
    if release_check.get("frozenPredictionsPreserved") is not True:
        reasons.append("CALIBRATION_GATE_FAILED")
        d01a_failures.append("CALIBRATION_GATE_FAILED")
    for flag in ("releaseCheckOutcomesUsedInSelection",
                 "releaseCheckOutcomesUsedInFrozenPredictions"):
        if release_check.get(flag) is not False:
            reasons.append("CALIBRATION_SELECTION_LEAKAGE")
            d01a_failures.append("CALIBRATION_SELECTION_LEAKAGE")
    candidate_config = release_check.get("candidateConfig")
    released_config = release_check.get("releasedConfig")
    reference_config = release_check.get("referenceConfig")
    if not isinstance(released_config, dict):
        reasons.append("CALIBRATION_RELEASED_CONFIG_INCONSISTENT")
        d01a_failures.append("CALIBRATION_RELEASED_CONFIG_INCONSISTENT")
    elif gate_passed is True and retained is False:
        if not isinstance(candidate_config, dict) or released_config != candidate_config:
            conflicts.append("releasedConfig")
            reasons.append("CALIBRATION_RELEASED_CONFIG_INCONSISTENT")
            d01a_failures.append("CALIBRATION_RELEASED_CONFIG_INCONSISTENT")
        if not isinstance(reference_config, dict):
            reasons.append("CALIBRATION_RELEASED_CONFIG_INCONSISTENT")
            d01a_failures.append("CALIBRATION_RELEASED_CONFIG_INCONSISTENT")
    selection_gate = payload.get("selectionGate")
    if isinstance(selection_gate, dict):
        if selection_gate.get("selectionUsesReleaseCheckOutcomes") is True:
            reasons.append("CALIBRATION_SELECTION_LEAKAGE")
            d01a_failures.append("CALIBRATION_SELECTION_LEAKAGE")
        if selection_gate.get(
                "candidateSelectionCompletedBeforeReleaseCheck") is False:
            reasons.append("CALIBRATION_SELECTION_LEAKAGE")
            d01a_failures.append("CALIBRATION_SELECTION_LEAKAGE")
    elif release_check:
        reasons.append("CALIBRATION_PROVENANCE_MISSING")
        d01a_failures.append("CALIBRATION_PROVENANCE_MISSING")
    if evidence_class != "predeclared_release_check":
        reasons.append("CALIBRATION_EVIDENCE_CLASS_NOT_DEPLOYABLE")
        d01a_failures.append("CALIBRATION_EVIDENCE_CLASS_NOT_DEPLOYABLE")
    if len({value for _, value in gate_statuses}) > 1:
        conflicts.append("gateStatus")
        reasons.append("CALIBRATION_DISPOSITION_CONFLICT:gateStatus")
        d01a_failures.append("CALIBRATION_DISPOSITION_CONFLICT:gateStatus")
    if len({value for _, value in accuracy_statuses}) > 1:
        conflicts.append("accuracyClaimStatus")
        reasons.append("CALIBRATION_DISPOSITION_CONFLICT:accuracyClaimStatus")
        d01a_failures.append("CALIBRATION_DISPOSITION_CONFLICT:accuracyClaimStatus")

    # Provenance hashes (no digest copied from a caller-only label).
    manifest_values = set()
    predecl_values = set()
    for path, mapping in entries:
        for key in ("manifestSha256", "fitManifestSha256"):
            value = mapping.get(key)
            if isinstance(value, str) and value.strip():
                manifest_values.add(value.strip())
        fit_manifest = mapping.get("fitManifest")
        if isinstance(fit_manifest, dict):
            value = fit_manifest.get("manifestSha256")
            if isinstance(value, str) and value.strip():
                manifest_values.add(value.strip())
            value = fit_manifest.get("predeclarationSha256")
            if isinstance(value, str) and value.strip():
                predecl_values.add(value.strip())
        value = mapping.get("predeclarationSha256")
        if isinstance(value, str) and value.strip():
            predecl_values.add(value.strip())
        predecl = mapping.get("predeclaration")
        if isinstance(predecl, dict):
            value = predecl.get("predeclarationSha256")
            if isinstance(value, str) and value.strip():
                predecl_values.add(value.strip())
    fit_manifest = payload.get("fitManifest")
    if not isinstance(fit_manifest, dict):
        reasons.append("CALIBRATION_PROVENANCE_MISSING")
        d01a_failures.append("CALIBRATION_PROVENANCE_MISSING")
        fit_manifest = {}
    else:
        for key, target in (("manifestSha256", manifest_values),
                            ("predeclarationSha256", predecl_values)):
            value = fit_manifest.get(key)
            if isinstance(value, str) and value.strip():
                target.add(value.strip())
    if isinstance(selection_gate, dict):
        gate_manifest = selection_gate.get("fitManifest")
        if isinstance(gate_manifest, dict):
            value = gate_manifest.get("manifestSha256")
            if isinstance(value, str) and value.strip():
                manifest_values.add(value.strip())
            value = gate_manifest.get("predeclarationSha256")
            if isinstance(value, str) and value.strip():
                predecl_values.add(value.strip())
        predecl = selection_gate.get("predeclaration")
        if isinstance(predecl, dict):
            value = predecl.get("predeclarationSha256")
            if isinstance(value, str) and value.strip():
                predecl_values.add(value.strip())
    if len(manifest_values) > 1:
        conflicts.append("manifestSha256")
        reasons.append("CALIBRATION_DISPOSITION_CONFLICT:manifestSha256")
        d01a_failures.append("CALIBRATION_DISPOSITION_CONFLICT:manifestSha256")
    if not manifest_values:
        reasons.append("CALIBRATION_PROVENANCE_MISSING")
        d01a_failures.append("CALIBRATION_PROVENANCE_MISSING")
    if len(predecl_values) > 1:
        conflicts.append("predeclarationSha256")
        reasons.append("CALIBRATION_DISPOSITION_CONFLICT:predeclarationSha256")
        d01a_failures.append("CALIBRATION_DISPOSITION_CONFLICT:predeclarationSha256")
    if not predecl_values:
        reasons.append("CALIBRATION_PROVENANCE_MISSING")
        d01a_failures.append("CALIBRATION_PROVENANCE_MISSING")

    # Fit provenance metadata and cutoff consistency.
    fit_metadata = payload.get("fitMetadata")
    if not isinstance(fit_metadata, dict):
        reasons.append("CALIBRATION_PROVENANCE_MISSING")
        d01a_failures.append("CALIBRATION_PROVENANCE_MISSING")
        fit_metadata = {}
    else:
        if fit_metadata.get("authoritativeFitEligible") is not True:
            reasons.append("CALIBRATION_NOT_AUTHORITATIVE_FIT")
            d01a_failures.append("CALIBRATION_NOT_AUTHORITATIVE_FIT")
        if fit_metadata.get("diagnosticOnly") is not False:
            if fit_metadata.get("diagnosticOnly") is True:
                reasons.append("CALIBRATION_DIAGNOSTIC_ONLY")
                d01a_failures.append("CALIBRATION_DIAGNOSTIC_ONLY")
            else:
                reasons.append("CALIBRATION_PROVENANCE_MISSING")
                d01a_failures.append("CALIBRATION_PROVENANCE_MISSING")
        if fit_metadata.get("gatePassed") is not True:
            reasons.append("CALIBRATION_GATE_FAILED"
                           if fit_metadata.get("gatePassed") is False
                           else "CALIBRATION_GATE_MISSING")
            d01a_failures.append("CALIBRATION_GATE_FAILED")
        if fit_metadata.get("gateStatus") != "CANDIDATE_PASSED_RELEASE_GATE":
            reasons.append("CALIBRATION_GATE_FAILED"
                           if fit_metadata.get("gateStatus") is not None
                           else "CALIBRATION_GATE_MISSING")
            d01a_failures.append("CALIBRATION_GATE_FAILED")
        if fit_metadata.get("retainedDefault") is not False:
            reasons.append("CALIBRATION_RETAINED_DEFAULT"
                           if fit_metadata.get("retainedDefault") is True
                           else "CALIBRATION_GATE_MISSING")
            d01a_failures.append("CALIBRATION_RETAINED_DEFAULT")
        if fit_metadata.get("releasedFallbackRetained") is not False:
            reasons.append("CALIBRATION_RELEASED_FALLBACK_RETAINED"
                           if fit_metadata.get("releasedFallbackRetained") is True
                           else "CALIBRATION_PROVENANCE_MISSING")
            d01a_failures.append("CALIBRATION_RELEASED_FALLBACK_RETAINED")
        if fit_metadata.get("evidenceClass") != "predeclared_release_check":
            reasons.append("CALIBRATION_EVIDENCE_CLASS_NOT_DEPLOYABLE")
            d01a_failures.append("CALIBRATION_EVIDENCE_CLASS_NOT_DEPLOYABLE")
        if fit_metadata.get("accuracyClaimStatus") != (
                "predeclared_release_check_real_evidence_declared"):
            reasons.append("CALIBRATION_ACCURACY_CLAIM_NOT_DEPLOYABLE")
            d01a_failures.append("CALIBRATION_ACCURACY_CLAIM_NOT_DEPLOYABLE")
    cutoff_values = set()
    for path, mapping in entries:
        value = mapping.get("fitInformationCutoff")
        if isinstance(value, str) and value.strip():
            cutoff_values.add(value.strip())
        elif value is not None and not isinstance(value, str):
            malformed.append(f"{path}.fitInformationCutoff")
    if len(cutoff_values) > 1:
        conflicts.append("fitInformationCutoff")
        reasons.append("CALIBRATION_DISPOSITION_CONFLICT:fitInformationCutoff")
        d01a_failures.append("CALIBRATION_DISPOSITION_CONFLICT:fitInformationCutoff")
    if not cutoff_values:
        reasons.append("CALIBRATION_PROVENANCE_MISSING")
        d01a_failures.append("CALIBRATION_PROVENANCE_MISSING")

    replay_provenance = payload.get("replayProvenance")
    if not isinstance(replay_provenance, dict):
        reasons.append("CALIBRATION_PROVENANCE_MISSING")
        d01a_failures.append("CALIBRATION_PROVENANCE_MISSING")
        replay_provenance = {}
    else:
        if replay_provenance.get("evidenceClass") != "predeclared_release_check":
            reasons.append("CALIBRATION_EVIDENCE_CLASS_NOT_DEPLOYABLE")
            d01a_failures.append("CALIBRATION_EVIDENCE_CLASS_NOT_DEPLOYABLE")
        if replay_provenance.get("untouchedReleaseCheck") is not True:
            reasons.append("CALIBRATION_EVIDENCE_NOT_REAL")
            d01a_failures.append("CALIBRATION_EVIDENCE_NOT_REAL")
        if replay_provenance.get("historicalRetrospective") is not False:
            reasons.append("CALIBRATION_DIAGNOSTIC_ONLY")
            d01a_failures.append("CALIBRATION_DIAGNOSTIC_ONLY")
        if replay_provenance.get("syntheticFixture") is not False:
            reasons.append("CALIBRATION_SYNTHETIC_NOT_DEPLOYABLE")
            d01a_failures.append("CALIBRATION_SYNTHETIC_NOT_DEPLOYABLE")
        if replay_provenance.get("accuracyClaimStatus") != (
                "predeclared_release_check_real_evidence_declared"):
            reasons.append("CALIBRATION_ACCURACY_CLAIM_NOT_DEPLOYABLE")
            d01a_failures.append("CALIBRATION_ACCURACY_CLAIM_NOT_DEPLOYABLE")
        if replay_provenance.get("fitInformationCutoffAuthoritative") is not True:
            reasons.append("CALIBRATION_CUTOFF_NOT_AUTHORITATIVE"
                           if replay_provenance.get(
                               "fitInformationCutoffAuthoritative") is False
                           else "CALIBRATION_PROVENANCE_MISSING")
            d01a_failures.append("CALIBRATION_CUTOFF_NOT_AUTHORITATIVE")

    approximation_labels = []
    for path, mapping in entries:
        for key in ("approximationLabels", "originApproximationLabels"):
            if key not in mapping or mapping.get(key) is None:
                continue
            value = mapping.get(key)
            if not isinstance(value, (list, tuple)):
                malformed.append(f"{path}.{key}")
                continue
            for item in value:
                if item not in (None, ""):
                    approximation_labels.append(str(item))
    checks["approximationLabels"] = sorted(set(approximation_labels))
    fit_status = fit_metadata.get("fitStatus") if isinstance(
        fit_metadata, dict) else None
    if isinstance(fit_status, str):
        lowered = fit_status.casefold()
        if any(token in lowered for token in (
                "diagnostic", "unavailable", "fallback", "pending",
                "retrospective", "synthetic", "fixture", "legacy", "failed")):
            reasons.append("CALIBRATION_DIAGNOSTIC_ONLY")
            d01a_failures.append("CALIBRATION_DIAGNOSTIC_ONLY")
    elif fit_status is not None:
        malformed.append("fitMetadata.fitStatus")
        d01a_failures.append("CALIBRATION_DISPOSITION_MALFORMED")
    else:
        reasons.append("CALIBRATION_PROVENANCE_MISSING")
        d01a_failures.append("CALIBRATION_PROVENANCE_MISSING")

    # Model and scoring version compatibility.
    def collect_versions(keys):
        found = set()
        for _, mapping in entries:
            for key in keys:
                value = mapping.get(key)
                if isinstance(value, (str, int, float)) and str(value).strip():
                    found.add(str(value).strip())
        if isinstance(payload.get("scoringVersion"), (str, int, float)) and str(
                payload.get("scoringVersion")).strip():
            if "scoringVersion" in keys:
                found.add(str(payload.get("scoringVersion")).strip())
        if isinstance(fit_manifest, dict):
            for key in keys:
                value = fit_manifest.get(key)
                if isinstance(value, (str, int, float)) and str(value).strip():
                    found.add(str(value).strip())
        if isinstance(record, dict):
            for key in keys:
                value = record.get(key)
                if isinstance(value, (str, int, float)) and str(value).strip():
                    found.add(str(value).strip())
            record_manifest = record.get("fitManifest")
            if isinstance(record_manifest, dict):
                for key in keys:
                    value = record_manifest.get(key)
                    if isinstance(value, (str, int, float)) and str(value).strip():
                        found.add(str(value).strip())
        return found

    model_versions = collect_versions(("modelVersion",))
    scoring_versions = collect_versions(("scoringVersion",))
    if "modelVersion" in payload and str(payload.get("modelVersion") or "").strip():
        model_versions.add(str(payload.get("modelVersion")).strip())
    if not model_versions:
        reasons.append("CALIBRATION_PROVENANCE_MISSING")
        d01a_failures.append("CALIBRATION_PROVENANCE_MISSING")
    elif len(model_versions) > 1:
        conflicts.append("modelVersion")
        reasons.append("CALIBRATION_DISPOSITION_CONFLICT:modelVersion")
        d01a_failures.append("CALIBRATION_DISPOSITION_CONFLICT:modelVersion")
    if model_version is not None:
        if not model_versions or any(value != str(model_version)
                                     for value in model_versions):
            reasons.append("CALIBRATION_MODEL_VERSION_MISMATCH")
    if not scoring_versions:
        reasons.append("CALIBRATION_PROVENANCE_MISSING")
        d01a_failures.append("CALIBRATION_PROVENANCE_MISSING")
    elif len(scoring_versions) > 1:
        conflicts.append("scoringVersion")
        reasons.append("CALIBRATION_DISPOSITION_CONFLICT:scoringVersion")
        d01a_failures.append("CALIBRATION_DISPOSITION_CONFLICT:scoringVersion")
    if scoring_version_value is not None:
        if not scoring_versions or any(
                value != str(scoring_version_value)
                for value in scoring_versions):
            reasons.append("CALIBRATION_SCORING_VERSION_MISMATCH")
    checks["modelVersion"] = sorted(model_versions)
    checks["scoringVersion"] = sorted(scoring_versions)

    # Current scope compatibility (league/season/roster + scoring weights digest).
    requested = {}
    if isinstance(scope, dict):
        requested = {
            "league": _scope_text(scope.get("league", scope.get(
                "requestedLeague", scope.get("leagueId")))),
            "season": _scope_season(scope.get("season", scope.get(
                "requestedSeason")))[0],
            "roster": _scope_text(scope.get("roster", scope.get(
                "requestedRoster", scope.get("rosterId")))),
            "scoring_weights_sha256": _scope_text(
                scope.get("scoring_weights_sha256")
                or scope.get("scoringWeightsSha256")),
        }
        if scope.get("season") is not None and requested["season"] is None:
            reasons.append("CALIBRATION_SCOPE_MISMATCH")
    scopes = _calibration_scope_records(entries, record=record)
    if not scopes:
        reasons.append("CALIBRATION_SCOPE_MISSING")
        scope_values = {}
    else:
        combined = defaultdict(set)
        for path, scope_record in scopes:
            values, scope_conflicts = _calibration_scope_values(scope_record)
            for conflict in scope_conflicts:
                conflicts.append(f"scope.{conflict}")
                reasons.append("CALIBRATION_SCOPE_CONFLICT")
            for key, value in values.items():
                combined[key].add(value)
        scope_values = {}
        for key, values in combined.items():
            if len(values) > 1:
                conflicts.append(f"scope.{key}")
                reasons.append("CALIBRATION_SCOPE_CONFLICT")
            elif values:
                scope_values[key] = next(iter(values))
        if not any(scope_values.get(field) is not None
                   for field in ("league", "season")):
            reasons.append("CALIBRATION_SCOPE_MISSING")
        for field in ("league", "season", "roster", "scoring_weights_sha256"):
            want = requested.get(field)
            if want is None:
                continue
            have = scope_values.get(field)
            if have is None:
                reasons.append("CALIBRATION_SCOPE_MISSING")
            elif have != want:
                reasons.append("CALIBRATION_SCOPE_MISMATCH")
    checks["scope"] = scope_values
    checks["requestedScope"] = requested

    # C11 fit identity: model, scoring weights/version, scope and cutoff match.
    identity_sources = []
    for path, mapping in entries:
        value = mapping.get("fitIdentity")
        if isinstance(value, dict):
            identity_sources.append((f"{path}.fitIdentity", value))
    for path, value in (("result.fitIdentity", payload.get("fitIdentity")),
                        ("fitMetadata.fitIdentity", fit_metadata.get("fitIdentity")),
                        ("replayProvenance.fitIdentity",
                         replay_provenance.get("fitIdentity"))):
        if isinstance(value, dict):
            identity_sources.append((path, value))
    identity_keys = set()
    for path, identity in identity_sources:
        cache_key = identity.get("cacheKey")
        if isinstance(cache_key, str) and cache_key.strip():
            identity_keys.add(cache_key.strip())
        else:
            reasons.append("CALIBRATION_PROVENANCE_MISSING")
            d01a_failures.append("CALIBRATION_PROVENANCE_MISSING")
    if not identity_sources:
        reasons.append("CALIBRATION_PROVENANCE_MISSING")
        d01a_failures.append("CALIBRATION_PROVENANCE_MISSING")
    elif len(identity_keys) > 1:
        conflicts.append("fitIdentity")
        reasons.append("CALIBRATION_DISPOSITION_CONFLICT:fitIdentity")
        d01a_failures.append("CALIBRATION_DISPOSITION_CONFLICT:fitIdentity")
    identity = identity_sources[0][1] if identity_sources else {}
    identity_config = identity.get("config") if isinstance(
        identity.get("config"), dict) else {}
    if identity_sources:
        identity_model = identity_config.get("modelVersion")
        if identity_model is not None and str(identity_model).strip():
            if model_version is not None and str(identity_model) != str(model_version):
                reasons.append("CALIBRATION_MODEL_VERSION_MISMATCH")
                d01a_failures.append("CALIBRATION_MODEL_VERSION_MISMATCH")
            elif model_versions and str(identity_model) not in model_versions:
                conflicts.append("fitIdentity.modelVersion")
                reasons.append("CALIBRATION_DISPOSITION_CONFLICT:modelVersion")
                d01a_failures.append("CALIBRATION_DISPOSITION_CONFLICT:modelVersion")
        elif identity_sources:
            reasons.append("CALIBRATION_PROVENANCE_MISSING")
            d01a_failures.append("CALIBRATION_PROVENANCE_MISSING")
        identity_scoring_digest = _scope_text(
            identity_config.get("scoringWeightsDigest"))
        identity_scoring_versions = {
            str(value).strip()
            for value in (identity_config.get("scoringVersion"),
                          identity_config.get("computedScoringVersion"))
            if isinstance(value, (str, int, float)) and str(value).strip()}
        if requested.get("scoring_weights_sha256"):
            if identity_scoring_digest is not None:
                if identity_scoring_digest != requested["scoring_weights_sha256"]:
                    reasons.append("CALIBRATION_SCOPE_MISMATCH")
                    d01a_failures.append("CALIBRATION_SCOPE_MISMATCH")
            elif scoring_version_value is not None and identity_scoring_versions:
                if any(value != str(scoring_version_value)
                       for value in identity_scoring_versions):
                    reasons.append("CALIBRATION_SCORING_VERSION_MISMATCH")
                    d01a_failures.append("CALIBRATION_SCORING_VERSION_MISMATCH")
            else:
                reasons.append("CALIBRATION_PROVENANCE_MISSING")
                d01a_failures.append("CALIBRATION_PROVENANCE_MISSING")
        elif scoring_version_value is not None and identity_scoring_versions:
            if any(value != str(scoring_version_value)
                   for value in identity_scoring_versions):
                reasons.append("CALIBRATION_SCORING_VERSION_MISMATCH")
                d01a_failures.append("CALIBRATION_SCORING_VERSION_MISMATCH")
        identity_scope = identity_config.get("scope")
        if not isinstance(identity_scope, dict):
            reasons.append("CALIBRATION_SCOPE_MISSING")
            d01a_failures.append("CALIBRATION_SCOPE_MISSING")
        else:
            identity_values, identity_conflicts = _calibration_scope_values(
                identity_scope)
            for conflict in identity_conflicts:
                conflicts.append(f"fitIdentity.scope.{conflict}")
                reasons.append("CALIBRATION_SCOPE_CONFLICT")
            for field in ("league", "season", "roster"):
                want = requested.get(field)
                have = identity_values.get(field)
                if want is None:
                    continue
                if have is None:
                    reasons.append("CALIBRATION_SCOPE_MISSING")
                    d01a_failures.append("CALIBRATION_SCOPE_MISSING")
                elif have != want:
                    reasons.append("CALIBRATION_SCOPE_MISMATCH")
                    d01a_failures.append("CALIBRATION_SCOPE_MISMATCH")
        identity_cutoff = identity.get("fitCutoff") or identity_config.get(
            "fitCutoff")
        if isinstance(identity_cutoff, str) and identity_cutoff.strip():
            def normalize_cutoff_text(value):
                text = str(value).strip()
                try:
                    return iso_timestamp(text)
                except Exception:
                    return text
            normalized_identity_cutoff = normalize_cutoff_text(identity_cutoff)
            cutoff_match = any(
                normalize_cutoff_text(value) == normalized_identity_cutoff
                for value in cutoff_values)
            if not cutoff_match:
                conflicts.append("fitInformationCutoff")
                reasons.append("CALIBRATION_DISPOSITION_CONFLICT:fitInformationCutoff")
                d01a_failures.append("CALIBRATION_DISPOSITION_CONFLICT:fitInformationCutoff")
        else:
            reasons.append("CALIBRATION_PROVENANCE_MISSING")
            d01a_failures.append("CALIBRATION_PROVENANCE_MISSING")

    explicit_positive = bool(deployable_true or positive_status)
    d01a_ok = not d01a_failures
    if not explicit_positive and not d01a_ok:
        if "CALIBRATION_DISPOSITION_NOT_DEPLOYABLE" not in reasons:
            reasons.append("CALIBRATION_DISPOSITION_NOT_EXPLICITLY_DEPLOYABLE")
    checks["explicitDeployable"] = bool(explicit_positive or d01a_ok)
    checks["d01aContractSatisfied"] = d01a_ok

    # Deduplicate preserving order; explicit conflicts and diagnostic/gate
    # failures remain ahead of generic missing-provenance reasons.
    ordered_reasons = []
    for reason in reasons:
        if reason and reason not in ordered_reasons:
            ordered_reasons.append(reason)
    deployable = not ordered_reasons
    reason = ordered_reasons[0] if ordered_reasons else "DEPLOYABLE_RELEASE_GATE_PASSED"
    diagnostic_claims = [value for _, value in bool_claims.get("diagnosticOnly", ())]
    fallback_claims = [value for _, value in bool_claims.get(
        "releasedFallbackRetained", ())]
    gate_claims = [value for _, value in bool_claims.get("gatePassed", ())]
    retained_claims = [value for _, value in bool_claims.get("retainedDefault", ())]
    return {
        "contractVersion": CALIBRATION_SERVING_CONTRACT_VERSION,
        "deployable": deployable,
        "reason": reason,
        "reasons": ordered_reasons,
        "conflicts": sorted(set(conflicts)),
        "checks": checks,
        "context": context,
        "evidenceClass": evidence_class,
        "diagnosticOnly": (any(value is True for value in diagnostic_claims)
                           if diagnostic_claims else None),
        "releasedFallbackRetained": (
            any(value is True for value in fallback_claims)
            if fallback_claims else None),
        "gatePassed": (any(value is True for value in gate_claims)
                       if gate_claims else None),
        "retainedDefault": (any(value is True for value in retained_claims)
                            if retained_claims else None),
        "modelVersion": next(iter(model_versions)) if len(
            model_versions) == 1 else None,
        "scoringVersion": next(iter(scoring_versions)) if len(
            scoring_versions) == 1 else None,
        "scope": scope_values,
        "manifestSha256": next(iter(manifest_values)) if len(
            manifest_values) == 1 else None,
        "predeclarationSha256": next(iter(predecl_values)) if len(
            predecl_values) == 1 else None,
        "source": payload.get("source"),
    }


def store_calibration_diagnostic_attempt(db, attempt, *, origin=None,
                                         league=None, season=None, roster=None,
                                         model_version=None,
                                         scoring_version_value=None):
    """Persist a non-deployable fit attempt outside serving/cache keys.

    Diagnostic attempts are stored under a distinct ``calibration_diagnostic:``
    namespace that :func:`list_artifact_records` intentionally ignores, so a
    failed/diagnostic/malformed fit can never alias legacy or versioned
    serving/cache selection.
    """
    payload = {
        "schemaVersion": "d01b-calibration-diagnostic-attempt-1",
        "kind": "calibration_diagnostic_attempt",
        "origin": iso_timestamp(origin) if origin is not None else None,
        "league": _scope_text(league),
        "season": _scope_season(season)[0],
        "roster": _scope_text(roster),
        "modelVersion": (str(model_version) if model_version is not None
                         else None),
        "scoringVersion": (str(scoring_version_value)
                           if scoring_version_value is not None else None),
        "attempt": _to_builtin(attempt or {}),
    }
    key = "calibration_diagnostic:" + canonical_json_sha256(payload)
    db.execute("INSERT OR IGNORE INTO inputs(name,body) VALUES (?,?)",
               (key, pack(payload)))
    return key


def evaluate_artifact_eligibility(record, *, origin, target_date=None, policy="strict",
                                  model_version=None, scoring_version_value=None,
                                  version=None, allow_legacy=True,
                                  allow_availability_unknown=True, known_bound=None,
                                  scope=None,
                                  require_deployable_calibration=False):
    """Return ``(eligible, reason, approximation_labels)`` for one artifact.

    The shared UTC origin rule is authoritative for eligibility: the resolved
    fit cutoff boundary (end of the inclusive UTC day for date-only cutoffs or
    the exact timestamp) must be strictly before ``origin`` and inside the same
    rule for the fit manifest's maximum input availability, calibration cutoff
    and role cutoffs.  ``policy`` and ``known_bound`` are accepted for existing
    callers but do not relax this origin check.
    """
    labels = []
    if record.get("legacy") and not allow_legacy:
        return False, "LEGACY_ARTIFACT_DISALLOWED", labels
    if version is not None and record.get("version") != version:
        return False, "ARTIFACT_VERSION_MISMATCH", labels
    if (model_version is not None and record.get("modelVersion") is not None
            and record["modelVersion"] != model_version):
        return False, "ARTIFACT_MODEL_VERSION_MISMATCH", labels
    if (scoring_version_value is not None and record.get("scoringVersion") is not None
            and record["scoringVersion"] != scoring_version_value):
        return False, "ARTIFACT_SCORING_VERSION_MISMATCH", labels
    if scoring_version_value is not None and record.get("scoringVersion") is None:
        return False, "ARTIFACT_SCORING_VERSION_UNKNOWN", labels
    fit = record.get("fitCutoff")
    if not fit:
        return False, "ARTIFACT_MISSING_FIT_CUTOFF", labels
    try:
        origin_iso = canonical_origin(origin)
        origin_dt = parse_timestamp(origin_iso)
    except (TypeError, ValueError):
        return False, "ARTIFACT_INVALID_ORIGIN", labels
    try:
        fit_resolved = resolve_cutoff(fit, label="fit cutoff")
    except (TypeError, ValueError):
        return False, "ARTIFACT_INVALID_FIT_CUTOFF", labels
    # Date-only inclusive cutoffs are conservatively treated as the end of
    # that UTC day; timestamps equal to the origin are ineligible.
    if parse_timestamp(fit_resolved["boundary"]) >= origin_dt:
        return False, "ARTIFACT_FIT_CUTOFF_NOT_BEFORE_ORIGIN", labels
    if target_date is not None:
        try:
            target_day = _date(target_date).isoformat()
        except (TypeError, ValueError):
            return False, "ARTIFACT_INVALID_TARGET_DATE", labels
        if fit_resolved["latestIncludedDate"] >= target_day:
            return False, "ARTIFACT_FIT_CUTOFF_NOT_BEFORE_ORIGIN", labels
    fit_manifest = record.get("fitManifest")
    if fit_manifest is not None:
        try:
            validated_manifest = validate_fit_manifest(
                fit_manifest, origin=origin_iso, target_date=target_date,
                context="artifact fit manifest")
        except ValueError as error:
            message = str(error)
            if "evaluated outcome" in message:
                return False, "ARTIFACT_TRAINING_OUTCOME_LEAKAGE", labels
            if "fit cutoff leakage" in message and "maxInputAvailability" in message:
                return False, "ARTIFACT_INPUT_AVAILABILITY_NOT_BEFORE_ORIGIN", labels
            if "fit cutoff leakage" in message:
                return False, "ARTIFACT_FIT_CUTOFF_NOT_BEFORE_ORIGIN", labels
            if "maxInputAvailability" in message:
                return False, "ARTIFACT_INPUT_AVAILABILITY_NOT_BEFORE_ORIGIN", labels
            return False, "ARTIFACT_INVALID_FIT_MANIFEST", labels
        if validated_manifest["fitInformationCutoff"] != fit_resolved["value"]:
            return False, "ARTIFACT_INVALID_FIT_MANIFEST", labels
        if (manifest_model := fit_manifest.get("modelVersion")) not in (None, "") \
                and record.get("modelVersion") not in (None, "") \
                and str(manifest_model) != str(record.get("modelVersion")):
            return False, "ARTIFACT_INVALID_FIT_MANIFEST", labels
        if fit_manifest.get("inputs") and not validated_manifest.get("authoritative"):
            labels.append("NON_AUTHORITATIVE_FIT_EVIDENCE")
    available = record.get("availableAt")
    if available:
        try:
            if parse_timestamp(available) > origin_dt:
                return False, "ARTIFACT_AVAILABLE_AFTER_ORIGIN", labels
        except (TypeError, ValueError):
            return False, "ARTIFACT_INVALID_AVAILABILITY", labels
    else:
        if not allow_availability_unknown:
            return False, "ARTIFACT_AVAILABILITY_UNKNOWN", labels
        labels.append("ARTIFACT_AVAILABILITY_UNKNOWN")
    if record.get("legacy"):
        labels.append("LEGACY_UNVERSIONED_ARTIFACT")
    if not record.get("strictProspectiveFlag", True):
        labels.append("RETROSPECTIVE_ARTIFACT_NOT_STRICT_PROSPECTIVE")
    # D50: a versioned artifact may carry explicit provenance labels (for
    # example a converted legacy calibration cache row).  Reconstruct those
    # first so a same-origin retry computes the same ``_artifact`` labels as
    # the conversion snapshot and stays idempotent.
    stored_labels = record.get("approximationLabels")
    if isinstance(stored_labels, (list, tuple)):
        merged_labels = []
        for label in list(stored_labels) + list(labels):
            if isinstance(label, str) and label and label not in merged_labels:
                merged_labels.append(label)
        labels = merged_labels
    if require_deployable_calibration and record.get("kind") == "calibration":
        disposition = calibration_result_disposition(
            record.get("payload"), model_version=model_version,
            scoring_version_value=scoring_version_value, scope=scope,
            record=record, context="stored_artifact")
        if not disposition.get("deployable"):
            return False, disposition.get("reason") or (
                "CALIBRATION_NOT_DEPLOYABLE"), labels
    return True, "ELIGIBLE", labels


def select_artifact_from_records(records, *, kind, origin, target_date=None,
                                 policy="strict", model_version=None,
                                 scoring_version_value=None, version=None,
                                 allow_legacy=True, allow_availability_unknown=True,
                                 known_bound=None, scope=None,
                                 require_deployable_calibration=None):
    if require_deployable_calibration is None:
        require_deployable_calibration = (kind == "calibration")
    candidates = []
    eligible = []
    for record in records:
        if record.get("kind") != kind:
            continue
        ok, reason, labels = evaluate_artifact_eligibility(
            record, origin=origin, target_date=target_date, policy=policy,
            model_version=model_version, scoring_version_value=scoring_version_value,
            version=version, allow_legacy=allow_legacy,
            allow_availability_unknown=allow_availability_unknown,
            known_bound=known_bound, scope=scope,
            require_deployable_calibration=require_deployable_calibration)
        disposition = None
        if kind == "calibration" and require_deployable_calibration:
            disposition = calibration_result_disposition(
                record.get("payload"), model_version=model_version,
                scoring_version_value=scoring_version_value, scope=scope,
                record=record, context="stored_artifact")
        entry = {
            "key": record.get("key"), "fitCutoff": record.get("fitCutoff"),
            "fitCutoffBoundary": record.get("fitCutoffBoundary"),
            "fitCutoffSemantics": record.get("fitCutoffSemantics"),
            "fitManifest": record.get("fitManifest"),
            "availableAt": record.get("availableAt"), "legacy": record.get("legacy"),
            "eligible": ok, "reason": reason, "labels": labels,
            "selected": False,
        }
        if disposition is not None:
            entry["deploymentDisposition"] = {
                key: disposition.get(key) for key in (
                    "contractVersion", "deployable", "reason", "reasons",
                    "conflicts", "context")}
        candidates.append(entry)
        if ok:
            eligible.append((record, labels, entry))
    if not eligible:
        return {
            "available": False, "kind": kind, "reason": "NO_ELIGIBLE_ARTIFACT",
            "candidates": candidates, "origin": iso_timestamp(origin),
        }

    def sort_key(item):
        record, labels, _ = item
        strict = 1 if not labels else 0
        legacy = 0 if record.get("legacy") else 1
        return (strict, legacy, record.get("fitCutoff") or "",
                record.get("availableAt") or "", record.get("key") or "")

    record, labels, entry = max(eligible, key=sort_key)
    entry["selected"] = True
    result = {
        "available": True,
        "kind": kind,
        "key": record.get("key"),
        "record": record,
        "payload": record.get("payload"),
        "fitCutoff": record.get("fitCutoff"),
        "fitCutoffBoundary": record.get("fitCutoffBoundary"),
        "fitCutoffSemantics": record.get("fitCutoffSemantics"),
        "fitManifest": record.get("fitManifest"),
        "availableAt": record.get("availableAt"),
        "modelVersion": record.get("modelVersion"),
        "version": record.get("version"),
        "scoringVersion": record.get("scoringVersion"),
        "legacy": bool(record.get("legacy")),
        "approximation": bool(labels),
        "approximationLabels": labels,
        "strictProspective": bool(
            not labels and not record.get("legacy")
            and record.get("strictProspectiveFlag", True)),
        "candidates": candidates,
        "origin": iso_timestamp(origin),
    }
    if kind == "calibration" and require_deployable_calibration:
        result["deployable"] = True
        result["deploymentDisposition"] = calibration_result_disposition(
            record.get("payload"), model_version=model_version,
            scoring_version_value=scoring_version_value, scope=scope,
            record=record, context="stored_artifact")
    return result


def select_artifact(db, *, kind, origin, target_date=None, policy="strict",
                    model_version=None, scoring_version_value=None, version=None,
                    allow_legacy=True, allow_availability_unknown=True, records=None,
                    known_bound=None, scope=None,
                    require_deployable_calibration=None):
    if records is None:
        records = list_artifact_records(db)
    return select_artifact_from_records(
        records, kind=kind, origin=origin, target_date=target_date, policy=policy,
        model_version=model_version, scoring_version_value=scoring_version_value,
        version=version, allow_legacy=allow_legacy,
        allow_availability_unknown=allow_availability_unknown,
        known_bound=known_bound, scope=scope,
        require_deployable_calibration=require_deployable_calibration)


def uncalibrated_config(*, model_version=None, scoring_version_value=None,
                        selection=None, reason="NO_ELIGIBLE_CALIBRATION_ARTIFACT"):
    payload = {
        "modelVersion": model_version,
        "calibrated": False,
        "matchupEnabled": False,
        "historicalWeight": 0.0,
        "cdf": None,
        "countStats": [],
        "boxScoreCountStats": [],
        "source": "uncalibrated_fallback",
        "replayBaselineOnly": True,
        "artifact": {
            "available": False,
            "kind": "calibration",
            "reason": reason,
            "selection": selection,
        },
    }
    if scoring_version_value is not None:
        payload["scoringVersion"] = scoring_version_value
    return payload


# ---------------------------------------------------------------------------
# Predeclaration helpers

def validate_predeclaration(manifest, *, sidecar_path=None):
    """Validate the frozen split/origin/sampling/metric declaration."""
    if not isinstance(manifest, dict):
        raise ValueError("predeclaration must be an object")
    required = ("criteriaVersion", "frozenAt", "splits", "sampling",
                "leadOrigins", "seed", "metrics", "gate")
    missing = [key for key in required if key not in manifest]
    if missing:
        raise ValueError(f"predeclaration missing fields: {missing}")
    splits = manifest["splits"]
    if not all(key in splits for key in ("train", "development", "holdout")):
        raise ValueError("predeclaration needs train, development and holdout splits")
    blocks = [splits[key] for key in ("train", "development", "holdout")]
    for block in blocks:
        if not (isinstance(block, dict) and block.get("from") and block.get("to")):
            raise ValueError("each split needs from/to dates")
        _date(block["from"]), _date(block["to"])
        if block["from"] > block["to"]:
            raise ValueError("split from must not exceed to")
    for earlier, later in zip(blocks, blocks[1:]):
        if not earlier["to"] < later["from"]:
            raise ValueError("splits must be disjoint and chronological")
    if not isinstance(manifest["seed"], int) or isinstance(manifest["seed"], bool):
        raise ValueError("seed must be an integer")
    if not manifest["metrics"]:
        raise ValueError("metrics must be predeclared")
    if not manifest.get("leadOrigins"):
        raise ValueError("lead origins must be predeclared")
    if not manifest.get("sampling"):
        raise ValueError("sampling rule and case IDs must be predeclared")
    if not manifest.get("gate"):
        raise ValueError("eligibility gate must be predeclared")
    try:
        _date_value = parse_timestamp(manifest["frozenAt"])
    except (TypeError, ValueError):
        raise ValueError("frozenAt must be a timestamp")
    if sidecar_path is not None:
        try:
            with open(sidecar_path, encoding="utf-8") as handle:
                expected = handle.read().strip()
        except OSError:
            raise ValueError("predeclaration sha256 sidecar missing")
        if not expected or expected != canonical_sha256(manifest):
            raise ValueError("predeclaration sha256 sidecar mismatch")
    return manifest


def load_predeclaration(path):
    path = str(path)
    with open(path, encoding="utf-8") as handle:
        manifest = json.loads(handle.read())
    return validate_predeclaration(manifest, sidecar_path=path + ".sha256")


# ---------------------------------------------------------------------------
# C11 — content-state cache identity for origin-dependent prefix fits
#
# Prefix calibration and prefix role/closing caches must never alias a fit
# produced from a different revision vintage, evidence set, scoring config or
# fit configuration.  Keys are built from deterministic digests of the exact
# consumed state (normalised/sorted rows including availability metadata,
# team rows, pace map, role events and injury provenance, such as the C08/C17
# handoff digests) plus canonical cutoffs/config.  Object ids and latest dates
# alone are never part of a key.  Identity payloads contain digests and tiny
# metadata only — never a second copy of the training rows.

PREFIX_FIT_CACHE_IDENTITY_VERSION = "c11-prefix-fit-cache-1"
PREFIX_FIT_CACHE_CONTRACT_VERSION = "c11-prefix-fit-cache-1"

_ROLE_PROVENANCE_IDENTITY_KEYS = (
    "contractVersion", "source", "policyVersion", "mode", "availability",
    "asOf", "selectedEventVersionDigest", "selectedEventRevisionIds",
    "derivedTradeEventsKnown", "manualEventsMissingKnownFrom",
    "strictPointInTime", "knowledgeStatus", "reason", "eventsFutureExcluded",
    "eventsSupersededVersions", "eventsSelected", "eventsVerified",
    "eventsLegacyUncertain", "eventsDerived", "eventsUnknown",
)
_INJURY_PROVENANCE_IDENTITY_KEYS = (
    "policyVersion", "policy", "mode", "origin", "availability",
    "availabilityBasis", "revisionDigest", "status", "strictPointInTime",
    "authoritative", "diagnosticOnly", "rowsKnown", "selectedAvailability",
    "editionsKnown", "editionsAvailable", "legacyRowsUsed", "liveStatusUsed",
    "unknownRows", "conflictRows", "clearedRows", "legacy",
)


def _cache_row_sort_payload(row):
    payload = canonical_json_bytes(row)
    if isinstance(row, dict):
        key = (str(row.get("date", "") or ""), str(row.get("game", "") or ""),
               str(row.get("player", "") or ""), str(row.get("team", "") or ""),
               payload)
    else:
        key = ("", "", "", "", payload)
    return key, payload


def _canonical_row_payloads(rows):
    entries = []
    for row in rows or ():
        key, payload = _cache_row_sort_payload(row)
        entries.append((key, payload))
    entries.sort(key=lambda item: item[0])
    return [payload for _, payload in entries]


def _hash_payload(digest, payload):
    digest.update(len(payload).to_bytes(8, "big"))
    digest.update(payload)


def _provenance_identity_material(provenance, keys):
    if not isinstance(provenance, dict):
        return None
    material = {}
    for key in keys:
        if key in provenance and provenance.get(key) is not None:
            material[key] = _to_builtin(provenance[key])
    return material or None


def consumed_histories_identity(histories):
    """Stable identity of sorted player histories and availability metadata."""
    mapping = histories if isinstance(histories, dict) else {}
    player_ids = sorted((str(pid) for pid in mapping), key=str)
    digest = hashlib.sha256()
    digest.update(canonical_json_bytes({
        "contractVersion": "c11-consumed-histories-1",
        "players": player_ids,
    }))
    row_count = 0
    for pid in player_ids:
        rows = mapping.get(pid)
        if rows is None:
            rows = ()
        payloads = _canonical_row_payloads(rows)
        digest.update(canonical_json_bytes({
            "player": pid, "rowCount": len(payloads),
        }))
        for payload in payloads:
            _hash_payload(digest, payload)
        row_count += len(payloads)

    closing_entries = []
    for pid in player_ids:
        rows = mapping.get(pid)
        if not isinstance(rows, (list, tuple)):
            continue
        for row in rows:
            if not isinstance(row, dict) or row.get("closing") is None:
                continue
            closing_entries.append((
                (str(row.get("date", "") or ""),
                 str(row.get("game", "") or ""), pid,
                 canonical_json_bytes(row.get("closing"))),
            ))
    closing_entries.sort(key=lambda item: item[0][:3] + (item[0][3],))
    closing_digest = hashlib.sha256()
    closing_digest.update(canonical_json_bytes({
        "contractVersion": "c11-consumed-closing-1",
        "rows": len(closing_entries),
    }))
    for (date_text, game, pid, payload), in closing_entries:
        closing_digest.update(canonical_json_bytes({
            "date": date_text, "game": game, "player": pid,
        }))
        _hash_payload(closing_digest, payload)
    return {
        "contractVersion": "c11-consumed-histories-1",
        "digest": digest.hexdigest(),
        "playerCount": len(player_ids),
        "rowCount": row_count,
        "closingDigest": closing_digest.hexdigest(),
        "closingRowCount": len(closing_entries),
    }


def _cache_team_rows(team_history):
    if team_history is None:
        return []
    by_team = getattr(team_history, "by_team", None)
    if by_team is not None:
        rows = []
        try:
            teams = sorted(by_team, key=lambda item: str(item))
        except Exception:
            teams = list(by_team)
        for team in teams:
            for row in by_team.get(team) or ():
                rows.append(row)
        return rows
    if isinstance(team_history, (list, tuple)):
        return list(team_history)
    if isinstance(team_history, dict):
        inner = team_history.get("by_team")
        if inner is not None:
            return _cache_team_rows(inner)
        rows = []
        for value in team_history.values():
            if isinstance(value, (list, tuple)):
                rows.extend(value)
            else:
                rows.append(value)
        return rows
    return []


def consumed_team_rows_identity(team_history):
    """Stable identity of sorted team rows (includes pace/rating fields)."""
    payloads = _canonical_row_payloads(_cache_team_rows(team_history))
    digest = hashlib.sha256()
    digest.update(canonical_json_bytes({
        "contractVersion": "c11-consumed-team-rows-1",
        "rowCount": len(payloads),
    }))
    for payload in payloads:
        _hash_payload(digest, payload)
    return {
        "contractVersion": "c11-consumed-team-rows-1",
        "digest": digest.hexdigest(),
        "rowCount": len(payloads),
    }


def consumed_pace_identity(pace_by_game):
    """Stable identity of the normalised (game, team) pace map."""
    entries = []
    mapping = pace_by_game if isinstance(pace_by_game, dict) else {}
    for key, value in mapping.items():
        if isinstance(key, (tuple, list)) and len(key) == 2:
            normalized_key = (str(key[0]), str(key[1]))
        else:
            normalized_key = (str(key),)
        payload = canonical_json_bytes({
            "key": list(normalized_key), "value": _to_builtin(value),
        })
        entries.append((normalized_key, payload))
    entries.sort(key=lambda item: (item[0], item[1]))
    digest = hashlib.sha256()
    digest.update(canonical_json_bytes({
        "contractVersion": "c11-consumed-pace-1",
        "entryCount": len(entries),
    }))
    for _, payload in entries:
        _hash_payload(digest, payload)
    return {
        "contractVersion": "c11-consumed-pace-1",
        "digest": digest.hexdigest(),
        "entryCount": len(entries),
    }


def consumed_role_events_identity(role_events, provenance=None):
    """Stable identity for selected role events and C17 provenance digest."""
    mapping = role_events if isinstance(role_events, dict) else {}
    players = sorted((str(pid) for pid in mapping), key=str)
    digest = hashlib.sha256()
    digest.update(canonical_json_bytes({
        "contractVersion": "c11-consumed-role-events-1",
        "players": players,
    }))
    event_count = 0
    for pid in players:
        events = mapping.get(pid)
        payloads = _canonical_row_payloads(events)
        digest.update(canonical_json_bytes({
            "player": pid, "eventCount": len(payloads),
        }))
        for payload in payloads:
            _hash_payload(digest, payload)
        event_count += len(payloads)
    provenance_material = _provenance_identity_material(
        provenance, _ROLE_PROVENANCE_IDENTITY_KEYS)
    if provenance_material is not None:
        digest.update(canonical_json_bytes({
            "provenance": provenance_material,
        }))
    return {
        "contractVersion": "c11-consumed-role-events-1",
        "digest": digest.hexdigest(),
        "playerCount": len(players),
        "eventCount": event_count,
        "provenanceDigest": (canonical_json_sha256(provenance_material)
                             if provenance_material is not None else None),
        "selectedEventVersionDigest": (
            provenance.get("selectedEventVersionDigest")
            if isinstance(provenance, dict) else None),
    }


def consumed_injury_identity(injuries, provenance=None):
    """Stable identity for selected injury evidence and C08 provenance."""
    mapping = injuries if isinstance(injuries, dict) else {}
    entries = []
    for key, entry in mapping.items():
        if isinstance(key, (tuple, list)) and len(key) >= 2:
            normalized_key = (str(key[0]), str(key[1]))
        else:
            normalized_key = (str(key),)
        payload = canonical_json_bytes(_to_builtin(entry))
        entries.append((normalized_key, payload))
    entries.sort(key=lambda item: (item[0], item[1]))
    digest = hashlib.sha256()
    digest.update(canonical_json_bytes({
        "contractVersion": "c11-consumed-injuries-1",
        "entryCount": len(entries),
    }))
    for key, payload in entries:
        digest.update(canonical_json_bytes({"key": list(key)}))
        _hash_payload(digest, payload)
    provenance_material = _provenance_identity_material(
        provenance, _INJURY_PROVENANCE_IDENTITY_KEYS)
    if provenance_material is not None:
        digest.update(canonical_json_bytes({
            "provenance": provenance_material,
        }))
    return {
        "contractVersion": "c11-consumed-injuries-1",
        "digest": digest.hexdigest(),
        "entryCount": len(entries),
        "provenanceDigest": (canonical_json_sha256(provenance_material)
                             if provenance_material is not None else None),
        "revisionDigest": (provenance.get("revisionDigest")
                           if isinstance(provenance, dict) else None),
    }


def consumed_schedule_identity(schedule):
    """Stable identity for the applicable schedule/boundary revision."""
    if not isinstance(schedule, dict):
        material = {"available": False}
        return {
            "contractVersion": "c11-consumed-schedule-1",
            "digest": canonical_json_sha256(material),
            "available": False, "revisionId": None, "knownFrom": None,
            "boundaryRevisionId": None, "source": None,
        }
    material = {
        "contractVersion": "c11-consumed-schedule-1",
        "available": bool(schedule.get("available")),
        "source": schedule.get("source"),
        "revisionId": schedule.get("revisionId")
        or schedule.get("scheduleVersion"),
        "knownFrom": schedule.get("knownFrom"),
        "season": schedule.get("season"),
        "leagueId": schedule.get("leagueId"),
        "boundaryRevisionId": schedule.get("boundaryRevisionId"),
        "strictProspective": bool(schedule.get("strictProspective")),
        "approximations": sorted(str(item) for item in
                                 (schedule.get("approximations") or ())),
        "reason": schedule.get("reason"),
        "boundariesDigest": canonical_json_sha256(_to_builtin(
            schedule.get("boundaries") or [])),
    }
    if not material["revisionId"]:
        material["gamesDigest"] = canonical_json_sha256(_to_builtin(
            schedule.get("games") or []))
        material["teamsDigest"] = canonical_json_sha256(_to_builtin(
            schedule.get("teams") or {}))
    else:
        material["gamesCount"] = len(schedule.get("games") or ())
    return {
        "contractVersion": "c11-consumed-schedule-1",
        "digest": canonical_json_sha256(material),
        "available": material["available"],
        "revisionId": material["revisionId"],
        "knownFrom": material["knownFrom"],
        "boundaryRevisionId": material["boundaryRevisionId"],
        "source": material["source"],
    }


def consumed_opportunities_identity(opportunities, provenance=None):
    """Stable identity for C10b pregame opportunities when consumed."""
    entries = []
    items = opportunities if isinstance(opportunities, (list, tuple)) else []
    for item in items:
        payload = canonical_json_bytes(_to_builtin(item))
        key = (str(item.get("caseId") or "") if isinstance(item, dict) else "",
               str(item.get("gameId") or item.get("game") or "")
               if isinstance(item, dict) else "",
               str(item.get("playerId") or item.get("player") or "")
               if isinstance(item, dict) else "", payload)
        entries.append((key, payload))
    entries.sort(key=lambda item: item[0])
    digest = hashlib.sha256()
    digest.update(canonical_json_bytes({
        "contractVersion": "c11-consumed-opportunities-1",
        "entryCount": len(entries),
    }))
    for _, payload in entries:
        _hash_payload(digest, payload)
    provenance_material = (_to_builtin(provenance)
                           if isinstance(provenance, dict) else None)
    if provenance_material:
        digest.update(canonical_json_bytes({
            "provenance": provenance_material,
        }))
    return {
        "contractVersion": "c11-consumed-opportunities-1",
        "digest": digest.hexdigest(),
        "entryCount": len(entries),
        "provenanceDigest": (canonical_json_sha256(provenance_material)
                             if provenance_material else None),
    }


def build_fit_cache_identity(fit_kind, *, config=None, histories=None,
                             team_history=None, pace_by_game=None,
                             role_events=None, role_provenance=None,
                             injuries=None, injury_provenance=None,
                             schedule=None, opportunities=None,
                             opportunity_provenance=None, components=None):
    """Build deterministic content-state identity for a prefix-fit cache.

    ``components`` may supply digests already computed once for a shared input
    slice; otherwise the consumed inputs are digested here.  The returned
    mapping contains only digests/counts/config (no training rows).
    """
    config_payload = _to_builtin(dict(config or {}))
    if components is None:
        content = {
            "histories": consumed_histories_identity(histories or {}),
            "teamRows": consumed_team_rows_identity(team_history),
            "pace": consumed_pace_identity(pace_by_game),
            "roleEvents": consumed_role_events_identity(
                role_events or {}, role_provenance),
            "injuries": consumed_injury_identity(
                injuries or {}, injury_provenance),
            "schedule": consumed_schedule_identity(schedule),
            "opportunities": consumed_opportunities_identity(
                opportunities or [], opportunity_provenance),
        }
    else:
        content = _to_builtin(dict(components))
    material = {
        "identityVersion": PREFIX_FIT_CACHE_IDENTITY_VERSION,
        "contractVersion": PREFIX_FIT_CACHE_CONTRACT_VERSION,
        "fitKind": str(fit_kind),
        "config": config_payload,
        "content": content,
    }
    cache_key = canonical_json_sha256(material)
    return {
        "identityVersion": PREFIX_FIT_CACHE_IDENTITY_VERSION,
        "contractVersion": PREFIX_FIT_CACHE_CONTRACT_VERSION,
        "fitKind": str(fit_kind),
        "cacheKey": cache_key,
        "configDigest": canonical_json_sha256(config_payload),
        "fitCutoff": config_payload.get("fitCutoff"),
        "through": config_payload.get("through"),
        "contentDigest": canonical_json_sha256(content),
        "content": content,
        "config": config_payload,
    }


def _compact_manifest_identity(value):
    """Compact C12/predeclaration/fit-manifest identity for cache keys.

    Binds the full supplied value by digest while retaining only small scalar
    provenance fields in diagnostics; large nested fitManifest/frozen
    prediction payloads are never copied into cache identity/config.
    """
    if value is None:
        return None
    material = _to_builtin(dict(value) if isinstance(value, dict) else value)
    result = {"digest": canonical_json_sha256(material)}
    if isinstance(value, dict):
        scalar_keys = (
            "manifestVersion", "manifestSha256", "fitManifestVersion",
            "fitManifestSha256", "predeclarationVersion",
            "predeclarationSha256", "selectionGateVersion", "gateVersion",
            "scoringVersion", "modelVersion", "through",
        )
        for key in scalar_keys:
            if key in value and value.get(key) is not None:
                result[key] = _to_builtin(value[key])
        compact_config_keys = (
            "candidateConfig", "referenceConfig", "selectedConfig",
            "selectionPolicy",
        )
        for key in compact_config_keys:
            if key in value and value.get(key) is not None:
                result[key] = _to_builtin(value[key])
        for nested in ("predeclaration", "fitManifest", "manifest",
                       "frozenPredictions", "selectionFrozenPredictions",
                       "releaseCheckFrozenPredictions"):
            if nested in value and value.get(nested) is not None:
                result[nested + "Digest"] = canonical_json_sha256(
                    _to_builtin(value[nested]))
                if isinstance(value[nested], dict):
                    for key in ("manifestSha256", "predeclarationSha256",
                                "version"):
                        if value[nested].get(key) is not None:
                            result.setdefault(key, _to_builtin(
                                value[nested][key]))
        if "caseIdentity" in value or "caseIds" in value:
            result["caseIdentityDigest"] = canonical_json_sha256(_to_builtin({
                "caseIdentity": value.get("caseIdentity"),
                "caseIds": value.get("caseIds"),
            }))
    return result


def _normalized_scoring_weights(scoring):
    return {str(key): float(value)
            for key, value in (scoring or {}).items()}


def calibration_fit_cache_identity(
        fit_kind, *, histories, team_history, scoring, through, origin=None,
        bound=None, policy=None, bound_basis=None, score_version=None,
        computed_score_version=None, model_version=None, pace_by_game=None,
        role_events=None, role_provenance=None, injuries=None,
        injury_provenance=None, schedule=None, opportunities=None,
        opportunity_provenance=None, ablations=(), include=None,
        calibration_contract_version=None, target_label_contract_version=None,
        fit_metadata_version=None, label_source=None, index_revision_token=None,
        production=True, fit_mode=None, fit_information_cutoff=None,
        fit_cutoff_source=None, fit_config=None, components=None,
        component_factory=None, scope=None, scoring_provenance=None,
        retrospective=None, manifest_identity=None):
    """Shared identity builder for prefix calibration and release fits.

    ``component_factory`` may be used by callers that already filtered the
    consumed histories/team rows to avoid re-filtering.  Only compact digests
    and config are returned.
    """
    weights = _normalized_scoring_weights(scoring)
    weights_digest = canonical_json_sha256(weights)
    fit_cutoff_value = (origin if origin is not None
                        else (fit_information_cutoff if fit_information_cutoff is not None
                              else str(through)))
    if origin is not None:
        try:
            fit_cutoff_value = parse_timestamp(origin).astimezone(
                timezone.utc).isoformat()
        except (TypeError, ValueError):
            fit_cutoff_value = str(origin)
    resolved_fit_mode = fit_mode or (
        "retrospective_prefix_fit"
        if origin is not None else "legacy_through_date_fit")
    if retrospective is None:
        source_text = str(fit_cutoff_source or "")
        if "refresh_issued" in source_text or "live_refresh" in source_text:
            retrospective_value = False
        elif "replay_origin" in source_text or origin is not None:
            retrospective_value = True
        else:
            retrospective_value = bool(
                fit_information_cutoff is not None
                and "refresh" not in source_text)
    else:
        retrospective_value = bool(retrospective)
    config = {
        "cacheIdentityVersion": PREFIX_FIT_CACHE_IDENTITY_VERSION,
        "cacheContractVersion": PREFIX_FIT_CACHE_CONTRACT_VERSION,
        "fitKind": str(fit_kind),
        "fitMode": resolved_fit_mode,
        "retrospective": retrospective_value,
        "strictProspective": False,
        "fitExecution": "computed_during_call_not_an_archived_artifact",
        "artifactAvailability": None,
        "production": bool(production),
        "fitCutoff": fit_cutoff_value,
        "origin": fit_cutoff_value if origin is not None else None,
        "through": str(through),
        "knownDateBound": str(bound) if bound is not None else None,
        "boundBasis": bound_basis,
        "policy": policy,
        "fitCutoffSource": fit_cutoff_source or (
            "replay_origin" if origin is not None else "legacy_through_date"),
        "labelSource": label_source,
        "scoringVersion": (score_version if score_version is not None
                           else (computed_score_version
                                 if computed_score_version is not None else None)),
        "computedScoringVersion": computed_score_version,
        "scoringWeights": weights,
        "scoringWeightsDigest": weights_digest,
        "scoringProvenance": (_to_builtin(dict(scoring_provenance))
                              if isinstance(scoring_provenance, dict) else None),
        "modelVersion": model_version or VERSION,
        "runtimeModelVersion": VERSION,
        "ablations": sorted({str(item) for item in (ablations or ())}),
        "include": _to_builtin(dict(include or {})),
        "scope": _to_builtin(dict(scope or {})),
        "manifestIdentity": _compact_manifest_identity(manifest_identity),
        "featureConfig": {
            "originVersion": ORIGIN_VERSION,
            "originIdentityVersion": ORIGIN_IDENTITY_VERSION,
            "cutoffContractVersion": CUTOFF_CONTRACT_VERSION,
        },
        "calibrationContractVersion": calibration_contract_version,
        "targetLabelContractVersion": target_label_contract_version,
        "fitMetadataVersion": fit_metadata_version,
        "indexRevisionToken": index_revision_token,
        "fitConfig": _to_builtin(fit_config or {}),
    }
    if components is None:
        if component_factory is not None:
            components = component_factory()
        else:
            components = {
                "histories": consumed_histories_identity(histories or {}),
                "teamRows": consumed_team_rows_identity(team_history),
                "pace": consumed_pace_identity(pace_by_game),
                "roleEvents": consumed_role_events_identity(
                    role_events or {}, role_provenance),
                "injuries": consumed_injury_identity(
                    injuries or {}, injury_provenance),
                "schedule": consumed_schedule_identity(schedule),
                "opportunities": consumed_opportunities_identity(
                    opportunities or [], opportunity_provenance),
            }
    return build_fit_cache_identity(
        fit_kind, config=config, components=components)


def prefix_calibration_cache_identity(
        *, origin, through, bound, policy, scoring, score_version=None,
        model_version=None, histories, team_history, pace_by_game=None,
        role_events=None, role_provenance=None, injuries=None,
        injury_provenance=None, schedule=None, opportunities=None,
        opportunity_provenance=None, ablations=(), include=None,
        calibration_contract_version=None, target_label_contract_version=None,
        fit_metadata_version=None, label_source=None, index_revision_token=None,
        bound_basis=None, components=None, scope=None, scoring_provenance=None,
        manifest_identity=None):
    """Identity for ``EvidenceIndex.evidence(calibration_mode='prefix')``."""
    computed = None
    if scoring:
        try:
            computed = scoring_version(scoring)
        except Exception:
            computed = None
    return calibration_fit_cache_identity(
        "prefix_calibration",
        histories=histories, team_history=team_history, scoring=scoring,
        through=through, origin=origin, bound=bound, policy=policy,
        bound_basis=bound_basis, score_version=score_version,
        computed_score_version=computed, model_version=model_version,
        pace_by_game=pace_by_game, role_events=role_events,
        role_provenance=role_provenance, injuries=injuries,
        injury_provenance=injury_provenance, schedule=schedule,
        opportunities=opportunities,
        opportunity_provenance=opportunity_provenance, ablations=ablations,
        include=include,
        calibration_contract_version=calibration_contract_version,
        target_label_contract_version=target_label_contract_version,
        fit_metadata_version=fit_metadata_version, label_source=label_source,
        index_revision_token=index_revision_token, production=True,
        fit_mode="retrospective_prefix_fit", fit_cutoff_source="replay_origin",
        fit_config={
            "maxCases": 720,
            "blockDays": 30,
        },
        components=components, scope=scope,
        scoring_provenance=scoring_provenance, retrospective=True,
        manifest_identity=manifest_identity)


def released_calibration_cache_identity(
        histories, team_history, scoring, through, *, role_events=None,
        pace_by_game=None, production=True, fit_information_cutoff=None,
        fit_cutoff_source=None, label_source=None, injuries=None,
        injury_provenance=None, opportunities=None, opportunity_provenance=None,
        schedule=None, ablations=(), model_version=None,
        calibration_contract_version=None, target_label_contract_version=None,
        fit_metadata_version=None, index_revision_token=None,
        fit_config=None, include=None, components=None, scope=None,
        manifest_identity=None):
    """Identity for direct ``calibration.fit_release`` calls/artifacts."""
    source_text = str(fit_cutoff_source or "")
    if production:
        if "refresh_issued" in source_text or "live_refresh" in source_text:
            resolved_mode = "contemporaneous_fit_at_issued_cutoff"
        elif fit_information_cutoff is not None or source_text:
            resolved_mode = "retrospective_prefix_fit"
        else:
            resolved_mode = "legacy_through_date_fit"
    else:
        resolved_mode = "ablated_deliberate"
    retrospective_value = bool(
        production and resolved_mode != "contemporaneous_fit_at_issued_cutoff")
    return calibration_fit_cache_identity(
        "released_calibration_fit",
        histories=histories, team_history=team_history, scoring=scoring,
        through=through, origin=fit_information_cutoff, bound=None,
        policy=None, score_version=None, computed_score_version=None,
        model_version=model_version, pace_by_game=pace_by_game,
        role_events=role_events, role_provenance=None, injuries=injuries,
        injury_provenance=injury_provenance, schedule=schedule,
        opportunities=opportunities,
        opportunity_provenance=opportunity_provenance, ablations=ablations,
        include=include,
        calibration_contract_version=calibration_contract_version,
        target_label_contract_version=target_label_contract_version,
        fit_metadata_version=fit_metadata_version, label_source=label_source,
        index_revision_token=index_revision_token, production=production,
        fit_mode=resolved_mode,
        fit_information_cutoff=fit_information_cutoff,
        fit_cutoff_source=fit_cutoff_source, fit_config=fit_config,
        components=components, scope=scope,
        retrospective=retrospective_value,
        manifest_identity=manifest_identity)


# ---------------------------------------------------------------------------
# Point-in-time index

def _row_sort_key(row):
    return (str(row.get("date", "")), str(row.get("game", "")),
            str(row.get("player", "")))


def _injury_selected_availability(entry):
    """Return the canonical required-observation availability for one entry."""
    if not isinstance(entry, dict):
        return None
    selected = entry.get("selectedAvailability")
    if selected not in (None, ""):
        parsed = _optional_timestamp(selected)
        if parsed is not None:
            return parsed.astimezone(timezone.utc).isoformat()
    published = _optional_timestamp(
        entry.get("publishedAt") or entry.get("statusPublishedAt"))
    observed = _optional_timestamp(entry.get("observedAt"))
    if entry.get("legacy"):
        return None
    if published is None or observed is None:
        return None
    return max(published, observed).astimezone(timezone.utc).isoformat()


def injury_replay_revision_digest(injuries, provenance=None):
    """Stable content identity for consumed injury evidence (C11 handoff).

    Deterministic over the policy/mode, origin and every selected injury
    entry's durable edition/clear identity, publication/observation/selected
    availability, source/content hash, ambiguity and clear proof.  Consumers
    such as prefix-fit caches include this digest in their fit dependency key
    so changed injury vintages cannot alias an earlier fit.
    """
    provenance = provenance if isinstance(provenance, dict) else {}
    rows = []
    for key in sorted(injuries or {}, key=lambda item: (str(item[0]), str(item[1]))):
        entry = (injuries or {}).get(key)
        if not isinstance(entry, dict):
            continue
        rows.append({
            "gameId": str(key[0]), "playerId": str(key[1]),
            "status": entry.get("status"),
            "rawStatus": entry.get("rawStatus"),
            "provenance": entry.get("provenance"),
            "editionId": entry.get("editionId"),
            "editionIds": list(entry.get("editionIds") or []),
            "clearingEditionId": entry.get("clearingEditionId"),
            "priorEditionId": entry.get("priorEditionId"),
            "publishedAt": entry.get("publishedAt")
            or entry.get("statusPublishedAt"),
            "observedAt": entry.get("observedAt"),
            "selectedAvailability": _injury_selected_availability(entry),
            "source": entry.get("source"),
            "sourceEditionId": entry.get("sourceEditionId") or "",
            "contentSha256": entry.get("contentSha256"),
            "candidateContentSha256s": list(
                entry.get("candidateContentSha256s") or []),
            "ambiguous": bool(entry.get("ambiguous")),
            "ambiguousStatuses": list(entry.get("ambiguousStatuses") or []),
            "sameTimeConflict": bool(entry.get("sameTimeConflict")),
            "cleared": bool(entry.get("cleared")),
            "derived": bool(entry.get("derived")),
            "derivedFrom": entry.get("derivedFrom"),
            "submissionStatus": entry.get("submissionStatus"),
            "clearingEligibleSubmission": bool(
                entry.get("clearingEligibleSubmission")),
            "priorStatus": entry.get("priorStatus"),
            "priorPublishedAt": entry.get("priorPublishedAt"),
            "priorContentSha256": entry.get("priorContentSha256"),
            "legacy": bool(entry.get("legacy")),
        })
    return canonical_sha256({
        "policyVersion": provenance.get("policyVersion")
        or INJURY_REPLAY_POLICY_VERSION,
        "mode": provenance.get("policy") or provenance.get("mode"),
        "availability": provenance.get("availability"),
        "rows": rows,
    })


def injury_cache_identity(evidence):
    """Return the canonical injury input identity for fit/result caches."""
    provenance = (evidence or {}).get("injuryProvenance") or {}
    return {
        "policyVersion": provenance.get("policyVersion"),
        "policy": provenance.get("policy"),
        "origin": provenance.get("origin"),
        "availability": provenance.get("availability"),
        "strictPointInTime": bool(provenance.get("strictPointInTime")),
        "rowsKnown": int(provenance.get("rowsKnown") or 0),
        "revisionDigest": provenance.get("revisionDigest"),
    }


class EvidenceIndex:
    """Pre-unpacked appearance/team/artifact index supporting origin slices."""

    def __init__(self, db):
        self.db = db
        self._from_data = False
        self.cache = {}
        self.durable_injury_history = True
        self._load_revision_sidecars()
        self._load_appearances()
        self._load_team_games()
        self._load_inputs()
        self.artifact_records = list_artifact_records(db)
        self.revision_token = self._compute_revision_token()

    def _compute_revision_token(self):
        snapshots = []
        for item in (self.snapshots or []):
            publication = item.get("publication") or {}
            snapshots.append({
                "league": item.get("league"), "roster": item.get("roster"),
                "issued": item.get("issued"), "digest": _snapshot_digest(item),
                "publishedAt": publication.get("publishedAt"),
                "availableAt": publication.get("availableAt"),
                "availabilityBasis": publication.get("availabilityBasis"),
                "availabilityVerified": bool(
                    publication.get("availabilityVerified")),
            })
        artifacts = sorted(str(record.get("key")) for record in
                           (self.artifact_records or []))
        inputs = sorted(str(name) for name in (self.inputs or {}))
        return _scope_digest({
            "contract": SNAPSHOT_SCOPE_CONTRACT_VERSION,
            "snapshots": sorted(snapshots,
                                key=lambda row: (str(row.get("issued")),
                                                 str(row.get("league")),
                                                 str(row.get("roster")))),
            "artifacts": artifacts, "inputs": inputs,
        })

    def _load_revision_sidecars(self):
        self.appearance_coverage = {}
        self.team_coverage = {}
        self.revision_expirations = {revision_store.APPEARANCE: {},
                                     revision_store.TEAM_GAME: {}}
        try:
            for game, player, first in self.db.execute(
                    "SELECT game,player,first_known_from FROM appearance_coverage"):
                self.appearance_coverage[(str(game), str(player))] = first or ""
        except sqlite3.Error:
            pass
        try:
            for game, team, first in self.db.execute(
                    "SELECT game,team,first_known_from FROM team_game_coverage"):
                self.team_coverage[(str(game), str(team))] = first or ""
        except sqlite3.Error:
            pass
        try:
            for kind, game, subject, day, known_from, known_until, digest, source, reason, pruned_at in self.db.execute(
                    """SELECT kind,game,subject,date,known_from,known_until,
                              body_sha256,source,reason,pruned_at
                       FROM source_revision_expirations ORDER BY id"""):
                self.revision_expirations.setdefault(str(kind), {}).setdefault(
                    (str(game), str(subject)), []).append({
                        "date": day, "knownFrom": known_from,
                        "knownUntil": known_until, "bodySha256": digest,
                        "source": source, "reason": reason,
                        "prunedAt": pruned_at})
        except sqlite3.Error:
            pass

    def _first_known_value(self, kind, key, record_list):
        coverage = (self.appearance_coverage
                    if kind == revision_store.APPEARANCE
                    else self.team_coverage)
        candidates = []
        if key in coverage:
            value = coverage[key]
            if not value:
                return ""
            candidates.append(value)
        for record in record_list:
            raw = record.get("knownFromRaw", "")
            if raw == "":
                return ""
            candidates.append(raw)
        if not candidates:
            return None
        try:
            return min(candidates, key=revision_store._epoch_key)
        except (TypeError, ValueError):
            return None

    def _classify_missing_frame(self, kind, key, frame_records, origin_dt):
        """Return expired-evidence entry dict when no version is eligible."""
        first = self._first_known_value(kind, key, frame_records)
        if first is None:
            status = revision_store.STATUS_MISSING
        else:
            status = revision_store.classify_missing(
                origin_dt,
                first_known=(first if first != "__absent__" else "__absent__"),
                records_present=bool(frame_records))
        if status != revision_store.STATUS_EXPIRED:
            return None
        return {
            "kind": kind, "game": key[0],
            "subject": key[1],
            "player": key[1] if kind == revision_store.APPEARANCE else None,
            "team": key[1] if kind == revision_store.TEAM_GAME else None,
            "date": frame_records[0].get("date") if frame_records else None,
            "firstKnownFrom": first,
            "first_known_from": first,
            "reason": revision_store.REASON_HISTORICAL_REVISION_EXPIRED,
            "status": status,
        }

    @classmethod
    def from_data(cls, histories, team_rows=(), *, role_events=None, snapshots=None,
                  artifact_records=None, inputs=None, injuries=None):
        """Build an in-memory index from already-unpacked fixture rows.

        Rows without explicit ``known_from`` timestamps are treated as legacy
        rows whose availability is approximated by their game date under the
        ordinary date cutoff.  This mode is for bounded tests and pure-data
        replay helpers; production paths use a database.
        """
        obj = cls.__new__(cls)
        obj.db = None
        obj._from_data = True
        obj.cache = {}
        obj.durable_injury_history = False
        obj.appearance_coverage = {}
        obj.team_coverage = {}
        obj.revision_expirations = {revision_store.APPEARANCE: {},
                                    revision_store.TEAM_GAME: {}}
        obj.appearance_records = []
        for pid, rows in (histories or {}).items():
            for row in rows or ():
                if "player" not in row:
                    row = {**row, "player": str(pid)}
                known_from = row.get("known_from", row.get("knownFrom"))
                known_until = row.get("known_until", row.get("knownUntil"))
                current = row.get("_current", row.get("current", True))
                obj.appearance_records.append({
                    "game": str(row.get("game")), "player": str(row.get("player", pid)),
                    "date": str(row.get("date", ""))[:10], "row": row,
                    "knownFrom": _optional_timestamp(known_from),
                    "knownUntil": _optional_timestamp(known_until),
                    "knownFromRaw": "" if known_from is None else str(known_from),
                    "current": bool(current),
                    "legacyKnownFromBlank": not bool(known_from),
                    "digest": revision_store.body_digest(row),
                    "bodySha256": revision_store.body_digest(row),
                })
        obj.team_records = []
        for row in team_rows or ():
            known_from = row.get("known_from", row.get("knownFrom"))
            known_until = row.get("known_until", row.get("knownUntil"))
            current = row.get("_current", row.get("current", True))
            obj.team_records.append({
                "game": str(row.get("game")), "team": str(row.get("team")),
                "date": str(row.get("date", ""))[:10], "row": row,
                "knownFrom": _optional_timestamp(known_from),
                "knownUntil": _optional_timestamp(known_until),
                "knownFromRaw": "" if known_from is None else str(known_from),
                "current": bool(current),
                "legacyKnownFromBlank": not bool(known_from),
                "digest": revision_store.body_digest(row),
                "bodySha256": revision_store.body_digest(row),
            })
        obj._sort_records()
        obj.inputs = dict(inputs or {})
        if role_events is not None:
            if isinstance(role_events, dict):
                obj.role_event_rows = [event for rows in role_events.values()
                                       for event in (rows or ())]
            else:
                obj.role_event_rows = list(role_events)
        else:
            obj.role_event_rows = []
        obj.injury_rows = list(injuries or [])
        obj.snapshots = []
        for item in snapshots or []:
            body = item.get("body", item)
            issued_value = item.get("issued") or item.get("issuedAt")
            if not issued_value and isinstance(body, dict):
                issued_value = body.get("issuedAt")
            publication = _snapshot_publication_availability(
                item, body if isinstance(body, dict) else {}, issued_value)
            obj.snapshots.append({
                "league": str(item.get("league", "")),
                "roster": str(item.get("roster", "")),
                "issued": issued_value,
                "body": body,
                "digest": _scope_digest(body),
                "publication": publication,
            })
        obj.snapshots.sort(key=lambda item: parse_timestamp(item["issued"]))
        obj.artifact_records = list(artifact_records or [])
        obj.revision_token = obj._compute_revision_token()
        return obj

    # -- loading ---------------------------------------------------------
    def _sort_records(self):
        self.appearance_records.sort(key=lambda record: (record["date"],
                                                         record["game"], record["player"]))
        self._appearance_dates = [record["date"] for record in self.appearance_records]
        self.team_records.sort(key=lambda record: (record["date"],
                                                   record["game"], record["team"]))
        self._team_dates = [record["date"] for record in self.team_records]

    def _load_appearances(self):
        records = []
        try:
            rows = list(self.db.execute(
                "SELECT game,player,date,body,known_from FROM appearances"))
        except sqlite3.Error:
            rows = []
        for game, player, date_text, body, known_from in rows:
            try:
                row = unpack(body)
            except Exception:
                continue
            row["player"] = str(row.get("player", player))
            digest = revision_store.body_digest(body)
            records.append({
                "game": str(game), "player": str(player), "date": str(date_text)[:10],
                "row": row, "knownFrom": _optional_timestamp(known_from),
                "knownUntil": None, "current": True,
                "knownFromRaw": "" if known_from is None else str(known_from),
                "legacyKnownFromBlank": not bool(known_from),
                "digest": digest, "bodySha256": digest,
            })
        try:
            rows = list(self.db.execute(
                "SELECT game,player,date,known_from,known_until,body FROM appearance_revisions"))
        except sqlite3.Error:
            rows = []
        for game, player, date_text, known_from, known_until, body in rows:
            try:
                row = unpack(body)
            except Exception:
                continue
            row["player"] = str(row.get("player", player))
            digest = revision_store.body_digest(body)
            records.append({
                "game": str(game), "player": str(player), "date": str(date_text)[:10],
                "row": row, "knownFrom": _optional_timestamp(known_from),
                "knownUntil": _optional_timestamp(known_until), "current": False,
                "knownFromRaw": "" if known_from is None else str(known_from),
                "legacyKnownFromBlank": not bool(known_from),
                "digest": digest, "bodySha256": digest,
            })
        self.appearance_records = records
        self._appearance_dates = None

    def _load_team_games(self):
        records = []
        availability = {}
        try:
            for game, team, known_from in self.db.execute(
                    "SELECT game,team,known_from FROM team_game_availability"):
                availability[(str(game), str(team))] = known_from or ""
        except sqlite3.Error:
            availability = {}
        try:
            rows = list(self.db.execute("SELECT game,team,body FROM team_games"))
        except sqlite3.Error:
            rows = []
        for game, team, body in rows:
            try:
                row = unpack(body)
            except Exception:
                continue
            key = (str(game), str(team))
            known_raw = availability.get(key, "")
            digest = revision_store.body_digest(body)
            records.append({
                "game": key[0], "team": key[1],
                "date": str(row.get("date", ""))[:10], "row": row,
                "knownFrom": _optional_timestamp(known_raw), "knownUntil": None,
                "knownFromRaw": known_raw,
                "current": True,
                "legacyKnownFromBlank": not bool(known_raw and str(known_raw).strip()),
                "digest": digest, "bodySha256": digest,
            })
        try:
            rows = list(self.db.execute(
                "SELECT game,team,known_from,known_until,body FROM team_game_revisions"))
        except sqlite3.Error:
            rows = []
        for game, team, known_from, known_until, body in rows:
            try:
                row = unpack(body)
            except Exception:
                continue
            digest = revision_store.body_digest(body)
            records.append({
                "game": str(game), "team": str(team),
                "date": str(row.get("date", ""))[:10], "row": row,
                "knownFrom": _optional_timestamp(known_from),
                "knownUntil": _optional_timestamp(known_until), "current": False,
                "knownFromRaw": "" if known_from is None else str(known_from),
                "legacyKnownFromBlank": not bool(known_from),
                "digest": digest, "bodySha256": digest,
            })
        self.team_records = records
        self._team_dates = None

    def _load_inputs(self):
        self.inputs = {}
        try:
            for name, body in self.db.execute("SELECT name, body FROM inputs"):
                self.inputs[str(name)] = body
        except sqlite3.Error:
            self.inputs = {}
        self.role_event_rows = []
        try:
            self.role_event_rows = role_event_store.load_version_rows(self.db)
        except Exception:
            self.role_event_rows = []
        self.injury_rows = []
        if "future_injuries" in self.inputs:
            try:
                saved = unpack(self.inputs["future_injuries"])
                if isinstance(saved, list):
                    self.injury_rows.extend(saved)
            except Exception:
                pass
        if "injuries" in self.inputs:
            try:
                saved = unpack(self.inputs["injuries"])
                if isinstance(saved, list):
                    self.injury_rows.extend(saved)
            except Exception:
                pass
        for name, body in self.inputs.items():
            if name.startswith("injuries:") or name.startswith("injury_reports:"):
                try:
                    payload = unpack(body)
                except Exception:
                    continue
                if isinstance(payload, list):
                    self.injury_rows.extend(payload)
                elif isinstance(payload, dict) and isinstance(payload.get("rows"), list):
                    self.injury_rows.extend(payload["rows"])
        self.snapshots = []
        try:
            rows = list(self.db.execute(
                "SELECT league,roster,issued,body FROM snapshots ORDER BY issued"))
        except sqlite3.Error:
            rows = []
        availability_index = revision_store.snapshot_availability_index(self.db)
        for league, roster, issued, body in rows:
            try:
                payload = unpack(body)
            except Exception:
                continue
            try:
                digest = hashlib.sha256(bytes(body)).hexdigest()
            except (TypeError, ValueError):
                digest = _scope_digest(payload)
            availability = availability_index.resolve(
                league, roster, issued, payload=payload)
            self.snapshots.append({"league": str(league), "roster": str(roster),
                                   "issued": issued, "body": payload,
                                   "digest": digest,
                                   "publication": availability})
        self.snapshots.sort(key=lambda item: parse_timestamp(item["issued"]))

    def source_revision_token(self):
        """Digest of loaded source-revision identities for this index snapshot.

        Computed lazily once per EvidenceIndex instance from the stored
        revision body hashes and availability metadata (no body rehash and no
        raw rows retained).  A new index after a source write gets a new token;
        callers must use a new index rather than mutating an existing snapshot.
        """
        cached = getattr(self, "_source_revision_token_cache", None)
        if cached is not None:
            return cached

        def known_until_text(record):
            raw = record.get("knownUntilRaw")
            if raw not in (None, ""):
                return str(raw)
            value = record.get("knownUntil")
            if hasattr(value, "isoformat"):
                return value.isoformat()
            return "" if value in (None, "") else str(value)

        lines = []
        for record in getattr(self, "appearance_records", []) or ():
            lines.append("\x1f".join((
                "appearance", str(record.get("game", "")),
                str(record.get("player", "")), str(record.get("date", "")),
                str(record.get("knownFromRaw", "") or ""),
                known_until_text(record),
                str(record.get("bodySha256") or record.get("digest") or ""),
                "1" if record.get("current") else "0",
                "1" if record.get("legacyKnownFromBlank") else "0",
            )))
        for record in getattr(self, "team_records", []) or ():
            lines.append("\x1f".join((
                "team", str(record.get("game", "")),
                str(record.get("team", "")), str(record.get("date", "")),
                str(record.get("knownFromRaw", "") or ""),
                known_until_text(record),
                str(record.get("bodySha256") or record.get("digest") or ""),
                "1" if record.get("current") else "0",
                "1" if record.get("legacyKnownFromBlank") else "0",
            )))
        lines.sort()
        digest = hashlib.sha256()
        digest.update(b"c11-index-source-revisions-1")
        digest.update(str(len(lines)).encode())
        for line in lines:
            encoded = line.encode("utf-8")
            digest.update(len(encoded).to_bytes(4, "big"))
            digest.update(encoded)
        self._source_revision_token_cache = digest.hexdigest()
        return self._source_revision_token_cache

    # -- origin slicing --------------------------------------------------
    def _active_appearance_rows(self, origin_dt, bound, *, same_day_date=None,
                                allowed_same_day_games=()):
        meta = {
            "recordsLoaded": len(self.appearance_records),
            "selectedRows": 0, "revisionRowsSelected": 0, "currentRowsSelected": 0,
            "futureKnownRowsExcluded": 0, "futureDatedRowsExcluded": 0,
            "sameDayRowsExcluded": 0, "legacyBlankKnownFromRows": 0,
            "expiredEvidenceCount": 0, "expiredEvidence": [],
        }
        if self._appearance_dates is None:
            self._sort_records()
        end = bisect_left(self._appearance_dates, bound)
        meta["futureDatedRowsExcluded"] = len(self.appearance_records) - end
        allowed = {str(game) for game in allowed_same_day_games}
        frame = defaultdict(list)
        for record in self.appearance_records[:end]:
            if same_day_date and record["date"] == same_day_date:
                if record["game"] not in allowed:
                    meta["sameDayRowsExcluded"] += 1
                    continue
            key = (record["game"], record["player"])
            frame[key].append(record)
        selected = {}
        for key, records_for_key in frame.items():
            eligible = []
            for record in records_for_key:
                if not revision_store.version_eligible(record, origin_dt):
                    meta["futureKnownRowsExcluded"] += 1
                    continue
                eligible.append(record)
            chosen = (revision_store.select_version(eligible, origin_dt)
                      if eligible else None)
            if chosen is not None:
                selected[key] = chosen
            else:
                expired = self._classify_missing_frame(
                    revision_store.APPEARANCE, key, records_for_key, origin_dt)
                if expired is not None:
                    meta["expiredEvidence"].append(expired)
        meta["expiredEvidenceCount"] = len(meta["expiredEvidence"])
        rows = {}
        for key, record in selected.items():
            row = dict(record["row"])
            # Private per-revision metadata for nested chronological replay
            # helpers (for example calibration block-prefix fits).  Forecast
            # feature builders ignore keys they do not recognise.
            row["_known_from"] = (record["knownFrom"].isoformat()
                                  if record["knownFrom"] is not None else None)
            row["_known_until"] = (record["knownUntil"].isoformat()
                                   if record["knownUntil"] is not None else None)
            row["_revision_id"] = revision_store.revision_identity(
                revision_store.APPEARANCE, record["game"], record["player"],
                record.get("knownFromRaw", ""), record.get("bodySha256")
                or record.get("digest"))
            rows[key] = row
            if record["current"]:
                meta["currentRowsSelected"] += 1
            else:
                meta["revisionRowsSelected"] += 1
            if record["legacyKnownFromBlank"]:
                meta["legacyBlankKnownFromRows"] += 1
        meta["selectedRows"] = len(rows)
        return rows, meta

    def _active_team_rows(self, origin_dt, bound):
        meta = {
            "recordsLoaded": len(self.team_records), "selectedRows": 0,
            "revisionRowsSelected": 0, "currentRowsSelected": 0,
            "futureKnownRowsExcluded": 0,
            "futureDatedRowsExcluded": 0, "legacyBlankKnownFromRows": 0,
            "expiredEvidenceCount": 0, "expiredEvidence": [],
        }
        if self._team_dates is None:
            self._sort_records()
        end = bisect_left(self._team_dates, bound)
        meta["futureDatedRowsExcluded"] = len(self.team_records) - end
        frame = defaultdict(list)
        for record in self.team_records[:end]:
            key = (record["game"], record["team"])
            frame[key].append(record)
        selected = {}
        for key, records_for_key in frame.items():
            eligible = []
            for record in records_for_key:
                if not revision_store.version_eligible(record, origin_dt):
                    meta["futureKnownRowsExcluded"] += 1
                    continue
                eligible.append(record)
            chosen = (revision_store.select_version(eligible, origin_dt)
                      if eligible else None)
            if chosen is not None:
                selected[key] = chosen
            else:
                expired = self._classify_missing_frame(
                    revision_store.TEAM_GAME, key, records_for_key, origin_dt)
                if expired is not None:
                    meta["expiredEvidence"].append(expired)
        meta["expiredEvidenceCount"] = len(meta["expiredEvidence"])
        rows = []
        for _, record in selected.items():
            row = dict(record["row"])
            # Private revision metadata used by replay helpers to apply
            # per-case origins to team context; ignored by team feature fields.
            row["_known_from"] = (record["knownFrom"].isoformat()
                                  if record["knownFrom"] is not None else None)
            row["_known_until"] = (record["knownUntil"].isoformat()
                                   if record["knownUntil"] is not None else None)
            rows.append(row)
            if record["current"]:
                meta["currentRowsSelected"] += 1
            else:
                meta["revisionRowsSelected"] += 1
            if record["legacyKnownFromBlank"]:
                meta["legacyBlankKnownFromRows"] += 1
        rows.sort(key=lambda row: (str(row.get("date", "")), str(row.get("game", "")),
                                   str(row.get("team", ""))))
        meta["selectedRows"] = len(rows)
        return rows, meta

    def _validate_snapshot_scoring(self, record):
        body = record.get("body") if isinstance(record.get("body"), dict) else {}
        raw = body.get("scoringWeights")
        if not isinstance(raw, dict) or not raw:
            return None, "SNAPSHOT_NO_SCORING_WEIGHTS"
        try:
            weights = {str(key): float(value) for key, value in raw.items()}
        except (TypeError, ValueError):
            return None, "SNAPSHOT_SCORING_WEIGHTS_INVALID"
        if not weights or any(not math.isfinite(value)
                              for value in weights.values()):
            return None, "SNAPSHOT_SCORING_WEIGHTS_INVALID"
        try:
            computed_version = scoring_version(weights)
        except Exception:
            return None, "SNAPSHOT_SCORING_WEIGHTS_INVALID"
        declared = body.get("scoringVersion")
        version_matches = (True if declared in (None, "")
                           else str(declared) == str(computed_version))
        weights_hash = _scope_digest(
            {key: weights[key] for key in sorted(weights)})
        provenance = _normalize_embedded_scoring_provenance(
            body, weights=weights, weights_hash=weights_hash,
            computed_version=computed_version,
            league_id=record.get("leagueId"), season=record.get("season"),
            roster_id=record.get("rosterId"),
            issued=record.get("issued"))
        return {
            "weights": weights,
            "weightsHash": weights_hash,
            "computedVersion": computed_version,
            "declaredVersion": declared,
            "versionMatchesWeights": version_matches,
            "provenance": provenance,
        }, None

    def select_snapshot_at(self, origin, *, league=None, season=None, roster=None,
                           purpose="general", require_scoring=False,
                           allow_future=False, ignore_season=False):
        """Resolve one origin-eligible snapshot scoped by league/season/roster.

        This is the canonical C24 selector shared by scoring, identity, week
        maps, ML origin-universe enumeration and replay callers.  It never
        selects another league because it is newer, never picks an arbitrary
        newest league when the league request is absent and multiple leagues
        are eligible, filters explicit/declared season conflicts before choosing
        the latest revision, and labels legacy snapshots without stored season
        metadata explicitly instead of certifying a conflicting season.
        """
        origin_iso = iso_timestamp(origin) if origin is not None else None
        origin_dt = parse_timestamp(origin_iso) if origin_iso is not None else None
        requested_league = _scope_text(league)
        requested_roster = _scope_text(roster)
        requested_season, season_error = _scope_season(season)
        cache_key = (
            "snapshot_selection", SNAPSHOT_SCOPE_CONTRACT_VERSION,
            self.revision_token, origin_iso, requested_league,
            requested_season, requested_roster, str(purpose),
            bool(require_scoring), bool(allow_future), bool(ignore_season),
        )
        cached = self.cache.get(cache_key)
        if cached is not None:
            return copy.deepcopy(cached)
        scope = {
            "requestedLeague": requested_league,
            "requestedSeason": requested_season,
            "requestedRoster": requested_roster,
        }

        def unavailable(reason, rejection_counts, *, candidate_count=0,
                        considered_leagues=()):
            result = {
                "available": False, "snapshot": None, "reason": reason,
                "scope": scope, "purpose": str(purpose),
                "candidateCount": int(candidate_count),
                "candidateRejections": dict(sorted(rejection_counts.items())),
                "consideredLeagues": sorted(
                    str(item) for item in considered_leagues),
                "strictPointInTime": False,
                "provenance": {
                    "contractVersion": SNAPSHOT_SCOPE_CONTRACT_VERSION,
                    "purpose": str(purpose),
                    "source": "unavailable",
                    "requestedLeague": requested_league,
                    "requestedSeason": requested_season,
                    "requestedRoster": requested_roster,
                    "reason": reason,
                    "strictPointInTime": False,
                    "candidateRejections": dict(sorted(rejection_counts.items())),
                },
            }
            self.cache[cache_key] = copy.deepcopy(result)
            return result

        if season_error:
            return unavailable("INVALID_REQUESTED_SEASON",
                               {"INVALID_REQUESTED_SEASON": 1})
        if not self.snapshots:
            return unavailable("NO_SNAPSHOT_AVAILABLE", {})
        rejection_counts = defaultdict(int)
        eligible = []
        for item in self.snapshots:
            record = _snapshot_scope_record(
                item, requested_league=requested_league,
                requested_season=requested_season, requested_roster=requested_roster)
            if record.get("leagueRejection"):
                rejection_counts[record["leagueRejection"]] += 1
                continue
            if not ignore_season and record.get("seasonRejection"):
                rejection_counts[record["seasonRejection"]] += 1
                continue
            issued_dt = record.get("issuedDt")
            if issued_dt is None:
                rejection_counts["SNAPSHOT_ISSUED_TIMESTAMP_UNPARSEABLE"] += 1
                continue
            if (not allow_future and origin_dt is not None
                    and issued_dt > origin_dt):
                rejection_counts["SNAPSHOT_AFTER_ORIGIN"] += 1
                continue
            # D12: a snapshot whose model cutoff preceded the origin may still
            # have been durably published after it (or only legacy-issued
            # fallback availability); it is not consumable at that origin.
            publication_dt = record.get("publicationAvailableDt")
            if (origin_dt is not None and publication_dt is not None
                    and publication_dt > origin_dt):
                rejection_counts[
                    ("SNAPSHOT_NOT_YET_PUBLISHED_AT_ORIGIN"
                     if record.get("availabilityVerified")
                     else "SNAPSHOT_AFTER_ORIGIN")] += 1
                continue
            if require_scoring:
                scoring_info, scoring_error = self._validate_snapshot_scoring(record)
                if scoring_error:
                    rejection_counts[scoring_error] += 1
                    continue
                record["scoring"] = scoring_info
            eligible.append(record)
        if not eligible:
            if not self.snapshots:
                reason = "NO_SNAPSHOT_AVAILABLE"
            elif set(rejection_counts) == {"SNAPSHOT_AFTER_ORIGIN"}:
                reason = "NO_SNAPSHOT_KNOWN_AT_ORIGIN"
            elif ("SNAPSHOT_NOT_YET_PUBLISHED_AT_ORIGIN" in rejection_counts
                  and set(rejection_counts) <= {
                      "SNAPSHOT_AFTER_ORIGIN",
                      "SNAPSHOT_NOT_YET_PUBLISHED_AT_ORIGIN"}):
                reason = "NO_SNAPSHOT_PUBLISHED_AT_ORIGIN"
            elif requested_league is not None and set(rejection_counts) <= {
                    "SNAPSHOT_LEAGUE_MISMATCH", "SNAPSHOT_LEAGUE_UNKNOWN",
                    "SNAPSHOT_LEAGUE_ID_CONFLICT"}:
                reason = "NO_SNAPSHOT_FOR_REQUESTED_LEAGUE"
            elif requested_season is not None and any(
                    key.startswith("SNAPSHOT_") and "SEASON" in key
                    for key in rejection_counts):
                reason = "NO_SNAPSHOT_FOR_REQUESTED_SEASON"
            else:
                reason = "NO_ELIGIBLE_SNAPSHOT_FOR_REQUESTED_SCOPE"
            return unavailable(reason, rejection_counts,
                               candidate_count=len(self.snapshots))
        # A missing requested league leaves multiple eligible leagues ambiguous.
        leagues = {record.get("leagueId") for record in eligible}
        if requested_league is None and len(leagues) > 1:
            return unavailable("AMBIGUOUS_LEAGUE_SNAPSHOTS_NO_REQUESTED_LEAGUE",
                               {**rejection_counts,
                                "AMBIGUOUS_ELIGIBLE_LEAGUES": len(leagues)},
                               candidate_count=len(eligible),
                               considered_leagues=leagues)
        if any(record.get("leagueId") is None for record in eligible) \
                and len(leagues) == 1:
            return unavailable("SNAPSHOT_LEAGUE_UNKNOWN",
                               {**rejection_counts, "SNAPSHOT_LEAGUE_UNKNOWN": 1},
                               candidate_count=len(eligible))
        latest_issued = max(record["issuedDt"] for record in eligible)
        top = [record for record in eligible
               if record["issuedDt"] == latest_issued]
        selection_basis = "latest_origin_eligible_issuance"
        if requested_roster is not None:
            requested_matches = [record for record in top
                                 if record.get("rosterMatch") is True]
            if requested_matches:
                top = requested_matches
                selection_basis = ("latest_origin_eligible_issuance_requested_roster"
                                   if len(requested_matches) == 1
                                   else "deterministic_requested_roster_tie_break")
            else:
                selection_basis = "latest_league_snapshot_other_roster_same_league"
        if require_scoring and len(top) > 1:
            weight_hashes = {record["scoring"]["weightsHash"]
                             for record in top}
            if len(weight_hashes) > 1:
                return unavailable(
                    "SNAPSHOT_SCORING_CONFLICT_AT_ORIGIN",
                    {**rejection_counts,
                     "SNAPSHOT_SCORING_CONFLICT_AT_ORIGIN": 1},
                    candidate_count=len(eligible),
                    considered_leagues=leagues)
        chosen = max(
            top,
            key=lambda record: (
                record["issuedDt"],
                1 if record.get("rosterMatch") is True else 0,
                str(record.get("rosterId") or ""),
                str(record.get("leagueId") or ""),
                str(record.get("digest") or ""),
            ))
        provenance = _scope_provenance_from_record(
            chosen, requested_league=requested_league,
            requested_season=requested_season, requested_roster=requested_roster,
            purpose=purpose)
        provenance["selectionBasis"] = selection_basis
        provenance["candidateCount"] = len(eligible)
        provenance["candidateRejections"] = dict(sorted(rejection_counts.items()))
        provenance["consideredLeagues"] = sorted(str(item) for item in leagues)
        if chosen.get("scoring"):
            scoring_info = chosen["scoring"]
            scoring_prov = scoring_info.get("provenance") or {}
            provenance["scoringVersion"] = scoring_info["computedVersion"]
            provenance["scoringWeightsSha256"] = scoring_info["weightsHash"]
            provenance["snapshotScoringVersionMatchesWeights"] = bool(
                scoring_info.get("versionMatchesWeights"))
            provenance["scoringSource"] = scoring_prov.get("source")
            provenance["scoringSourceClass"] = scoring_prov.get("sourceClass")
            provenance["scoringProvenanceInferred"] = bool(
                scoring_prov.get("provenanceInferred"))
            provenance["scoringAvailability"] = scoring_prov.get("availability")
            provenance["scoringObservedAt"] = scoring_prov.get("observedAt")
            provenance["scoringSourceVerified"] = bool(
                scoring_prov.get("scoringSourceVerified"))
            provenance["scoringProvenanceStatus"] = scoring_prov.get(
                "scoringProvenanceStatus")
            provenance["configurationClass"] = scoring_prov.get(
                "configurationClass") or "historical_origin_snapshot"
            provenance["strictPointInTime"] = bool(
                scoring_prov.get("strictPointInTime", True))
            labels = list(provenance.get("approximationLabels") or [])
            for label in scoring_prov.get("approximationLabels") or ():
                if label not in labels:
                    labels.append(label)
            if not scoring_info.get("versionMatchesWeights"):
                label = "SNAPSHOT_SCORING_VERSION_MISMATCH_USING_COMPUTED_VERSION"
                if label not in labels:
                    labels.append(label)
            provenance["approximationLabels"] = labels
        result = {
            "available": True, "snapshot": chosen["snapshot"],
            "record": chosen, "reason": None, "scope": scope,
            "purpose": str(purpose), "candidateCount": len(eligible),
            "candidateRejections": dict(sorted(rejection_counts.items())),
            "strictPointInTime": True, "provenance": provenance,
        }
        self.cache[cache_key] = copy.deepcopy(result)
        return result

    def scoring_at(self, origin, *, fallback_weights=None, provenance=None,
                   target_date=None, league=None, season=None, roster=None):
        selection = self.select_snapshot_at(
            origin, league=league, season=season, roster=roster,
            purpose="scoring", require_scoring=True)
        if selection.get("available"):
            record = selection["record"]
            scoring = record["scoring"]
            scoring_prov = scoring.get("provenance") or {}
            labels = list((selection.get("provenance") or {}).get(
                "approximationLabels") or [])
            for label in scoring_prov.get("approximationLabels") or ():
                if label not in labels:
                    labels.append(label)
            meta = {
                **selection["provenance"],
                "source": "origin_snapshot",
                "scoringVersion": scoring["computedVersion"],
                "snapshotScoringVersion": (scoring["declaredVersion"]
                                           or scoring["computedVersion"]),
                "scoringWeightsSha256": scoring["weightsHash"],
                "scoringMode": "origin_snapshot",
                "configurationClass": (scoring_prov.get("configurationClass")
                                       or "historical_origin_snapshot"),
                "resolutionClass": "historical_origin_snapshot",
                "strictPointInTime": bool(
                    scoring_prov.get("strictPointInTime", True)),
                "provenanceContractVersion":
                    SCORING_SOURCE_PROVENANCE_VERSION,
                "provenanceAvailable": bool(
                    scoring_prov.get("provenanceAvailable")),
                "provenanceInferred": bool(
                    scoring_prov.get("provenanceInferred")),
                "scoringSource": scoring_prov.get("source"),
                "scoringSourceClass": scoring_prov.get("sourceClass"),
                "scoringSourceIdentity": copy.deepcopy(
                    scoring_prov.get("sourceIdentity")),
                "scoringAvailability": scoring_prov.get("availability"),
                "availability": scoring_prov.get("availability"),
                "observedAt": scoring_prov.get("observedAt"),
                "observedAtSource": scoring_prov.get("observedAtSource"),
                "availableAt": (scoring_prov.get("availableAt")
                                or record.get("issued")),
                "freshAtRefresh": bool(scoring_prov.get("freshAtRefresh")),
                "officialLeagueApiObserved": bool(
                    scoring_prov.get("officialLeagueApiObserved")),
                "verifiedAtObservation": bool(
                    scoring_prov.get("verifiedAtObservation")),
                "verifiedAtRefresh": bool(
                    scoring_prov.get("verifiedAtRefresh")),
                "scoringSourceVerified": bool(
                    scoring_prov.get("scoringSourceVerified")),
                "scoringProvenanceStatus": scoring_prov.get(
                    "scoringProvenanceStatus"),
                "provenanceConflicts": list(
                    scoring_prov.get("provenanceConflicts") or []),
                "sourceMode": scoring_prov.get("mode"),
                "sourceConfigurationClass": scoring_prov.get(
                    "configurationClass"),
                "approximationLabels": labels,
                "snapshotScoringProvenance": copy.deepcopy(
                    scoring_prov.get("embeddedScoringProvenance")),
            }
            return dict(scoring["weights"]), meta
        requested_league = _scope_text(league)
        requested_roster = _scope_text(roster)
        requested_season, _error = _scope_season(season)
        scope_fields = {
            "requestedLeague": requested_league,
            "requestedSeason": requested_season,
            "requestedRoster": requested_roster,
            "leagueId": None, "season": requested_season, "rosterId": None,
            "seasonProvisional": False,
            "selectionReason": selection.get("reason"),
            "candidateRejections": selection.get("candidateRejections") or {},
        }
        if fallback_weights is not None:
            weights = {str(k): float(v) for k, v in fallback_weights.items()}
            try:
                computed_version = scoring_version(weights)
            except Exception:
                computed_version = None
            weights_hash = scoring_weights_sha256(weights)
            fallback_source = (provenance
                               or "predeclared_default_fallback_no_origin_snapshot")
            meta = {
                "source": fallback_source,
                "snapshotIssuedAt": None, "strictPointInTime": False,
                "approximation": "NO_ORIGIN_SNAPSHOT_FALLBACK_LEAGUE_WEIGHTS",
                "scoringVersion": computed_version,
                "scoringWeightsSha256": weights_hash,
                "scoringMode": "predeclared_fallback",
                "configurationClass": "predeclared_fallback_weights",
                "fallback": True,
                "provenanceContractVersion":
                    SCORING_SOURCE_PROVENANCE_VERSION,
                "provenanceAvailable": False,
                "scoringSource": fallback_source,
                "scoringSourceClass": "predeclared_fallback_weights",
                "scoringSourceIdentity": None,
                "scoringAvailability": "predeclared_fallback",
                "availability": "predeclared_fallback",
                "observedAt": None,
                "observedAtSource": None,
                "availableAt": None,
                "freshAtRefresh": False,
                "officialLeagueApiObserved": False,
                "verifiedAtObservation": False,
                "verifiedAtRefresh": False,
                "scoringSourceVerified": False,
                "scoringProvenanceStatus": "predeclared_fallback_unverified",
                "provenanceConflicts": [],
                "sourceMode": "predeclared_fallback",
                "sourceConfigurationClass": "predeclared_fallback_weights",
                **scope_fields,
            }
            return weights, meta
        return None, {
            "source": "unavailable", "snapshotIssuedAt": None,
            "strictPointInTime": False,
            "reason": selection.get("reason")
            or "NO_SNAPSHOT_SCORING_OR_FALLBACK",
            "scoringMode": "unavailable",
            "configurationClass": "unavailable",
            "provenanceContractVersion": SCORING_SOURCE_PROVENANCE_VERSION,
            "provenanceAvailable": False,
            "scoringSource": "unavailable",
            "scoringSourceClass": "unavailable",
            "scoringSourceIdentity": None,
            "scoringAvailability": "unavailable",
            "availability": "unavailable",
            "observedAt": None,
            "observedAtSource": None,
            "availableAt": None,
            "freshAtRefresh": False,
            "officialLeagueApiObserved": False,
            "verifiedAtObservation": False,
            "verifiedAtRefresh": False,
            "scoringSourceVerified": False,
            "scoringProvenanceStatus": "unavailable",
            "provenanceConflicts": [],
            "sourceMode": "unavailable",
            "sourceConfigurationClass": "unavailable",
            **scope_fields,
        }

    def resolve_weeks_at(self, origin, *, league=None, season=None, roster=None):
        """Resolve scoped snapshot week metadata with explicit provenance."""
        selection = self.select_snapshot_at(
            origin, league=league, season=season, roster=roster,
            purpose="weeks", require_scoring=False)
        if not selection.get("available"):
            return {
                "available": False, "weekByDate": {},
                "reason": selection.get("reason"),
                "provenance": selection.get("provenance") or {},
                "candidateRejections": selection.get("candidateRejections") or {},
            }
        body = selection["snapshot"].get("body") or {}
        return {
            "available": True,
            "weekByDate": dict(body.get("scheduleWeeksByDate") or {}),
            "provenance": selection.get("provenance") or {},
            "reason": None,
        }

    def _schedule_revisions_exist(self):
        try:
            return bool(self.db.execute(
                "SELECT 1 FROM schedule_revisions WHERE kind='nba_schedule' LIMIT 1").fetchone())
        except sqlite3.Error:
            return False

    def _boundary_at_origin(self, origin_iso, league, season):
        """Resolve scoped matchup boundaries via the canonical schedule API.

        League and season are filtered before the latest-revision choice so an
        older requested season is preserved even when a newer season revision
        exists for the same league.
        """
        if not league or self.db is None:
            return None
        origin_dt = _optional_timestamp(origin_iso)
        if origin_dt is None:
            return None
        requested_league = _scope_text(league)
        requested_season, season_error = _scope_season(season)
        if requested_league is None or season_error:
            return None
        if requested_season is None:
            # A scoped calendar cannot be inferred from another season: only
            # resolve when exactly one season has an observation-eligible
            # revision at this origin.  Ineligible backdated revisions do not
            # make the scope ambiguous.
            try:
                seasons = set(schedule_model.boundary_seasons_for_cutoff(
                    self.db, league=requested_league,
                    cutoff=origin_dt.isoformat()))
            except (sqlite3.Error, ValueError, TypeError):
                return None
            if len(seasons) != 1:
                return None
            requested_season = next(iter(seasons))
        try:
            revision = schedule_model.boundary_revision_for_cutoff(
                self.db, league=requested_league, season=requested_season,
                cutoff=origin_dt.isoformat())
        except (sqlite3.Error, ValueError, TypeError):
            return None
        if not revision:
            return None
        selected = []
        for row in revision.get("boundaries") or []:
            if (str(row.get("leagueId")) != requested_league
                    or str(row.get("season")) != requested_season):
                continue
            selected.append({
                "week": int(row["week"]), "startAt": row["startAt"],
                "endAt": row["endAt"], "source": row["source"],
                "verified": bool(row["verified"]),
                "leagueId": str(row["leagueId"]), "season": row["season"],
                "revisionId": row["revisionId"],
                "knownFrom": row["knownFrom"],
                "recordedAt": row.get("recordedAt"),
                "timezone": row.get("timezone"),
                "observedAt": row.get("observedAt",
                                      revision.get("observedAt")),
                "observedAtExplicit": bool(row.get(
                    "observedAtExplicit",
                    revision.get("observedAtExplicit"))),
                "effectiveAvailableAt": row.get(
                    "effectiveAvailableAt",
                    revision.get("effectiveAvailableAt")),
                "availabilityBasis": row.get(
                    "availabilityBasis",
                    revision.get("availabilityBasis")),
                "availabilityReason": row.get(
                    "availabilityReason",
                    revision.get("availabilityReason")),
            })
        if not selected:
            return None
        return {
            "revisionId": revision["revisionId"],
            "leagueId": str(revision.get("leagueId") or requested_league),
            "season": revision.get("season") or requested_season,
            "knownFrom": revision.get("knownFrom"),
            "recordedAt": revision.get("recordedAt"),
            "payloadHash": revision.get("payloadHash"),
            "sourceHash": revision.get("sourceHash"),
            "source": revision.get("source") or selected[0]["source"],
            "sourceVersion": revision.get("sourceVersion"),
            "observedAt": revision.get("observedAt"),
            "observedAtExplicit": bool(revision.get("observedAtExplicit")),
            "observationMissing": bool(revision.get("observationMissing")),
            "effectiveAvailableAt": revision.get("effectiveAvailableAt"),
            "availabilityBasis": revision.get("availabilityBasis"),
            "availabilityReason": revision.get("availabilityReason"),
            "availabilityBackdatedClaim": bool(
                revision.get("availabilityBackdatedClaim")),
            "earlierPublicationVerified": bool(
                revision.get("earlierPublicationVerified")),
            "publicationVerificationStatus": revision.get(
                "publicationVerificationStatus"),
            "availabilityContractVersion": revision.get(
                "availabilityContractVersion"),
            "timezone": revision.get("timezone"),
            "allowGaps": bool(revision.get("allowGaps")),
            "gaps": list(revision.get("gaps") or []),
            "sourceObservation": revision.get("sourceObservation"),
            "verified": bool(revision.get("verified")
                             and all(row["verified"] for row in selected)),
            "provisional": bool(revision.get("provisional")
                                or not all(row["verified"] for row in selected)),
            "boundaries": sorted(selected, key=lambda row: row["startAt"]),
            "selectionContract": SNAPSHOT_SCOPE_CONTRACT_VERSION,
            "selection": revision.get("selection"),
            "requestedLeague": requested_league,
            "requestedSeason": requested_season,
        }

    def _calendar_revision_token(self, *, league=None, season=None):
        requested_league = _scope_text(league)
        requested_season, _error = _scope_season(season)
        if self.db is None:
            raw = self.inputs.get("schedule")
            try:
                raw_digest = (hashlib.sha256(bytes(raw)).hexdigest()
                              if isinstance(raw, (bytes, bytearray))
                              else _scope_digest(raw))
            except Exception:
                raw_digest = _scope_digest(str(raw))
            return _scope_digest({
                "contract": schedule_model.BOUNDARY_AVAILABILITY_CONTRACT_VERSION,
                "savedSchedule": raw_digest})
        schedule_rows = []
        boundary_rows = []
        boundary_inventory = []
        try:
            query = ("SELECT revision_id,kind,source,known_from,season,payload_hash "
                     "FROM schedule_revisions")
            clauses = []
            args = []
            if requested_season is not None:
                clauses.append("season=?")
                args.append(requested_season)
            if clauses:
                query += " WHERE " + " AND ".join(clauses)
            schedule_rows = sorted(
                [list(row) for row in self.db.execute(query, args).fetchall()],
                key=lambda row: [str(item) for item in row])
        except sqlite3.Error:
            schedule_rows = []
        try:
            query = ("SELECT revision_id,league,season,week,start_at,end_at,source,"
                     "verified FROM matchup_week_boundaries")
            clauses = []
            args = []
            if requested_league is not None:
                clauses.append("league=?")
                args.append(requested_league)
            if requested_season is not None:
                clauses.append("season=?")
                args.append(requested_season)
            if clauses:
                query += " WHERE " + " AND ".join(clauses)
            boundary_rows = sorted(
                [list(row) for row in self.db.execute(query, args).fetchall()],
                key=lambda row: [str(item) for item in row])
        except sqlite3.Error:
            boundary_rows = []
        try:
            boundary_inventory = (
                schedule_model.boundary_revision_availability_inventory(
                    self.db, league=requested_league, season=requested_season))
        except (sqlite3.Error, ValueError, TypeError):
            boundary_inventory = []
        return _scope_digest({
            "contract": SNAPSHOT_SCOPE_CONTRACT_VERSION,
            "boundaryAvailabilityContract":
                schedule_model.BOUNDARY_AVAILABILITY_CONTRACT_VERSION,
            "league": requested_league, "season": requested_season,
            "scheduleRevisions": schedule_rows,
            "boundaries": boundary_rows,
            "boundaryAvailabilityInventory": boundary_inventory,
        })

    @staticmethod
    def _apply_boundary_metadata(result, boundary, *, league, season):
        result["calendarScope"] = {
            "requestedLeague": _scope_text(league),
            "requestedSeason": _scope_season(season)[0],
            "resolvedLeagueId": (boundary or {}).get("leagueId"),
            "resolvedSeason": (boundary or {}).get("season"),
        }
        if boundary:
            result.update({
                "boundaryRevisionId": boundary["revisionId"],
                "boundarySource": boundary.get("source"),
                "boundarySourceVersion": boundary.get("sourceVersion"),
                "boundarySourceHash": boundary.get("sourceHash"),
                "boundaryObservedAt": boundary.get("observedAt"),
                "boundaryObservedAtExplicit": bool(
                    boundary.get("observedAtExplicit")),
                "boundaryObservationMissing": bool(
                    boundary.get("observationMissing")),
                "boundaryKnownFrom": boundary.get("knownFrom"),
                "boundaryRecordedAt": boundary.get("recordedAt"),
                "boundaryEffectiveAvailableAt": boundary.get(
                    "effectiveAvailableAt"),
                "boundaryAvailabilityBasis": boundary.get("availabilityBasis"),
                "boundaryAvailabilityReason": boundary.get("availabilityReason"),
                "boundaryAvailabilityBackdatedClaim": bool(
                    boundary.get("availabilityBackdatedClaim")),
                "boundaryEarlierPublicationVerified": bool(
                    boundary.get("earlierPublicationVerified")),
                "boundaryPublicationVerificationStatus": boundary.get(
                    "publicationVerificationStatus"),
                "boundaryAvailabilityContractVersion": boundary.get(
                    "availabilityContractVersion"),
                "boundarySelection": boundary.get("selection"),
                "boundaryPayloadHash": boundary.get("payloadHash"),
                "boundaryTimezone": boundary.get("timezone"),
                "boundaryGaps": list(boundary.get("gaps") or []),
                "boundaryAllowGaps": bool(boundary.get("allowGaps")),
                "boundaryVerified": bool(boundary.get("verified")),
                "boundaryProvisional": bool(boundary.get("provisional")),
                "boundaryStrictProspective": bool(
                    boundary.get("verified") and not boundary.get("provisional")),
                "boundaryReason": None,
            })
        else:
            if _scope_text(league) is None:
                reason = "LEAGUE_REQUIRED_FOR_BOUNDARY_SELECTION"
            elif _scope_season(season)[0] is None:
                reason = "SEASON_REQUIRED_FOR_BOUNDARY_SELECTION"
            else:
                reason = "NO_MATCHUP_BOUNDARY_REVISION_FOR_REQUESTED_SCOPE"
            result.update({
                "boundaryRevisionId": None,
                "boundarySource": None,
                "boundarySourceVersion": None,
                "boundarySourceHash": None,
                "boundaryObservedAt": None,
                "boundaryObservedAtExplicit": False,
                "boundaryObservationMissing": None,
                "boundaryKnownFrom": None,
                "boundaryRecordedAt": None,
                "boundaryEffectiveAvailableAt": None,
                "boundaryAvailabilityBasis": None,
                "boundaryAvailabilityReason": None,
                "boundaryAvailabilityBackdatedClaim": False,
                "boundaryEarlierPublicationVerified": False,
                "boundaryPublicationVerificationStatus": None,
                "boundaryAvailabilityContractVersion":
                    schedule_model.BOUNDARY_AVAILABILITY_CONTRACT_VERSION,
                "boundarySelection": None,
                "boundaryPayloadHash": None,
                "boundaryTimezone": None,
                "boundaryGaps": [],
                "boundaryAllowGaps": False,
                "boundaryVerified": False,
                "boundaryProvisional": True,
                "boundaryStrictProspective": False,
                "boundaryReason": reason,
            })
        return result

    def schedule_at(self, origin, *, league=None, season=None):
        """Resolve schedule/boundary revisions known at origin without writes."""
        origin_dt = parse_timestamp(origin)
        origin_iso = origin_dt.isoformat()
        requested_league = _scope_text(league)
        requested_season, _error = _scope_season(season)
        cache_key = ("schedule_at", SNAPSHOT_SCOPE_CONTRACT_VERSION,
                     schedule_model.BOUNDARY_AVAILABILITY_CONTRACT_VERSION,
                     origin_iso, requested_league, requested_season,
                     self._calendar_revision_token(league=requested_league,
                                                   season=requested_season))
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached
        result = self._schedule_at_uncached(origin_dt, origin_iso,
                                            league=requested_league,
                                            season=requested_season)
        self.cache[cache_key] = result
        return result

    def _schedule_at_uncached(self, origin_dt, origin_iso, *, league=None, season=None):
        result = {"available": False, "origin": origin_iso,
                  "strictProspective": False, "approximations": [],
                  "source": None, "games": [], "teams": {}, "boundaries": [],
                  "requestedLeague": _scope_text(league),
                  "requestedSeason": _scope_season(season)[0]}
        revision = None
        if self.db is not None and self._schedule_revisions_exist():
            # Reuse the canonical NBA schedule selector so weekday/offset
            # spellings and recurring A -> B -> A content observations resolve
            # to the same edition as refresh, history and Lock-In readers.
            try:
                revision = schedule_model.latest_schedule_revision(
                    self.db, season=season, cutoff=origin_iso)
            except (sqlite3.Error, ValueError, TypeError):
                revision = None
            if revision is None:
                result["reason"] = "NO_ELIGIBLE_SCHEDULE_REVISION_KNOWN_AT_ORIGIN"
                result["approximations"].append(
                    "SCHEDULE_REVISION_AFTER_ORIGIN_EXCLUDED_NO_ARCHIVED_VINTAGE")
                return self._apply_boundary_metadata(
                    result, None, league=league, season=season)
        if revision is not None:
            season_value = season or revision["season"]
            boundary = self._boundary_at_origin(origin_iso, league, season_value)
            boundaries = boundary["boundaries"] if boundary else []
            games = []
            for raw_game in revision["payload"].get("games") or []:
                assignment = schedule_model.assign_game_week(raw_game, boundaries)
                game = dict(raw_game)
                game["week"] = (assignment["week"] if assignment["week"] is not None
                                else raw_game.get("week"))
                game["weekAssignmentSource"] = assignment["weekAssignmentSource"]
                game["weekAssignmentVerified"] = assignment["weekAssignmentVerified"]
                game["timingVerified"] = bool(raw_game.get("verifiedTipoff"))
                game["effectiveTipoff"] = raw_game.get("verifiedTipoff") or raw_game.get("tipoff")
                games.append(game)
            teams = {}
            source_teams = revision["payload"].get("teams")
            if isinstance(source_teams, dict):
                teams = {str(k): v for k, v in source_teams.items()}
            result.update({
                "available": True, "source": "task5_schedule_revisions",
                "scheduleVersion": revision["revisionId"],
                "scheduleSource": revision["source"],
                "revisionId": revision["revisionId"], "knownFrom": revision["knownFrom"],
                "payloadHash": revision.get("payloadHash"),
                "season": revision["season"],
                "games": games, "boundaries": boundaries, "teams": teams,
                "strictProspective": True,
            })
            return self._apply_boundary_metadata(
                result, boundary, league=league, season=season_value)
        # No versioned schedule revisions exist: fall back to the saved
        # schedule input and label whether its fetch time is known by origin.
        raw_body = self.inputs.get("schedule")
        if raw_body is None:
            result["reason"] = "NO_SCHEDULE_INPUT"
            return self._apply_boundary_metadata(
                result, None, league=league, season=season)
        try:
            raw = raw_body if isinstance(raw_body, (dict, list)) else unpack(raw_body)
        except Exception:
            result["reason"] = "SCHEDULE_INPUT_UNREADABLE"
            return self._apply_boundary_metadata(
                result, None, league=league, season=season)
        payload, known_from = raw, None
        if isinstance(raw, list):
            payload = raw[0] if raw else None
            known_from = raw[1] if len(raw) > 1 else None
        elif isinstance(raw, dict):
            known_from = (raw.get("meta") or {}).get("time")
        games, teams = [], {}
        if isinstance(payload, dict):
            try:
                parsed_games, parsed_teams = sources_model.timetable(payload)
                games, teams = parsed_games, parsed_teams
            except Exception:
                games = list(payload.get("games") or [])
                teams = payload.get("teams") or {}
        boundary = self._boundary_at_origin(origin_iso, league, season)
        boundaries = boundary["boundaries"] if boundary else []
        for game in games:
            if boundaries:
                assignment = schedule_model.assign_game_week(game, boundaries)
                if assignment.get("week") is not None:
                    game["week"] = int(assignment["week"])
                game["weekAssignmentSource"] = assignment["weekAssignmentSource"]
                game["weekAssignmentVerified"] = assignment["weekAssignmentVerified"]
        result.update({
            "available": payload is not None, "source": "legacy_saved_schedule",
            "knownFrom": known_from, "games": games, "teams": teams,
            "boundaries": boundaries,
            "strictProspective": False,
        })
        self._apply_boundary_metadata(result, boundary, league=league, season=season)
        if known_from:
            parsed = _optional_timestamp(known_from)
            if parsed is None:
                result["approximations"].append("SAVED_SCHEDULE_KNOWN_FROM_UNPARSEABLE")
            elif parsed > origin_dt:
                result["approximations"].append(
                    "SAVED_SCHEDULE_FETCHED_AFTER_ORIGIN_NO_DATED_VINTAGE")
            else:
                result["strictProspective"] = True
        else:
            result["approximations"].append("SAVED_SCHEDULE_KNOWN_FROM_UNKNOWN")
        return result

    def _role_events_at(self, origin_dt):
        if self.db is not None and not getattr(self, "_from_data", False):
            resolved = role_event_store.resolve_model(self.db, origin_dt)
        else:
            resolved = role_event_store.resolve_records(
                self.role_event_rows, origin_dt)
        events = defaultdict(list)
        for event in resolved.get("events") or ():
            events[str(event.get("player"))].append(event)
        provenance = dict(resolved.get("provenance") or {})
        provenance.setdefault("manualEventsKnown", len(resolved.get("events") or ()))
        provenance.setdefault("manualEventsMissingKnownFrom", 0)
        provenance.setdefault("strictPointInTime", True)
        return events, provenance

    def _injuries_at(self, origin_dt, *, injury_mode=None):
        """Resolve injuries using the explicit C08 replay policy.

        DB-backed indices default to ``durable_strict``: only durable report
        editions whose publication *and* earliest recorded observation are at
        or before ``origin_dt`` (inclusive equality) may enter origin
        evidence.  Latest-only/legacy input rows are never strict evidence and
        are not consulted in this mode.

        Pure in-memory ``from_data`` fixture indices have no durable edition
        store; when they were handed legacy injury arrays those arrays are used
        only in the separately labelled ``legacy_retrospective_diagnostic``
        mode (publication-only, no observation history, never authoritative).
        """
        origin_iso = origin_dt.astimezone(timezone.utc).isoformat()
        if injury_mode is None:
            if not getattr(self, "durable_injury_history", False) and self.injury_rows:
                injury_mode = "legacy_retrospective_diagnostic"
            else:
                injury_mode = "durable_strict"
        if injury_mode not in INJURY_REPLAY_MODES:
            raise ValueError(f"unknown injury replay mode: {injury_mode!r}")
        if injury_mode == "legacy_retrospective_diagnostic":
            injuries = {}
            filtered = future = missing = invalid = 0
            for entry in self.injury_rows:
                if not (isinstance(entry, (list, tuple)) and len(entry) >= 3):
                    invalid += 1
                    continue
                game, pid, injury = entry[0], entry[1], entry[2]
                if not isinstance(injury, dict):
                    invalid += 1
                    continue
                published = (injury.get("statusPublishedAt")
                             or injury.get("publishedAt"))
                if not published:
                    missing += 1
                    continue
                parsed = _optional_timestamp(published)
                if parsed is None:
                    invalid += 1
                    continue
                if parsed > origin_dt:
                    future += 1
                    continue
                key = (str(game), str(pid))
                annotated = dict(injury)
                annotated.setdefault("legacy", True)
                annotated.setdefault("derived", False)
                annotated.setdefault("cleared", False)
                annotated.setdefault("ambiguous", False)
                annotated.setdefault("editionId", None)
                annotated.setdefault("observedAt", None)
                annotated.setdefault("selectedAvailability", None)
                annotated.setdefault("provenance",
                                     "legacy_input_status_no_observation_history")
                annotated["diagnosticOnly"] = True
                annotated["strictPointInTime"] = False
                current = injuries.get(key)
                if current is None or parsed >= (_optional_timestamp(
                        current.get("statusPublishedAt")
                        or current.get("publishedAt"))
                        or datetime.min.replace(tzinfo=timezone.utc)):
                    injuries[key] = annotated
            have_rows = bool(self.injury_rows)
            provenance = {
                "policyVersion": INJURY_REPLAY_POLICY_VERSION,
                "policy": injury_mode,
                "mode": injury_mode,
                "origin": origin_iso,
                "availability": "published_only",
                "availabilityBasis":
                    "published_only_legacy_rows_no_observation_history",
                "status": ("available" if have_rows
                           else "unavailable_no_dated_archive"),
                "source": "legacy_injury_arrays",
                "rowsKnown": len(injuries),
                "futureRowsExcluded": future,
                "undatedRowsExcluded": missing,
                "invalidRowsExcluded": invalid,
                "legacyRowsUsed": len(injuries),
                "strictPointInTime": False,
                "authoritative": False,
                "diagnosticOnly": True,
                "selectedAvailability": None,
                "revisionDigest": None,
                "note": ("legacy injury arrays used only in separately labelled "
                         "retrospective diagnostic mode; no durable edition or "
                         "observation history exists and these rows are never "
                         "strict or authoritative evidence"),
            }
            provenance["revisionDigest"] = injury_replay_revision_digest(
                injuries, provenance)
            return injuries, provenance
        # Durable strict origin replay through the canonical adapter.
        if self.db is not None and getattr(self, "durable_injury_history", False):
            try:
                from . import injury_report_history
                injuries, adapter_prov = injury_report_history.replay_injuries_at(
                    self.db, origin_iso, availability="strict",
                    include_legacy=False)
            except Exception as error:
                injuries = {}
                adapter_prov = {
                    "status": "unavailable_replay_error",
                    "origin": origin_iso,
                    "availability": "strict",
                    "availabilityBasis":
                        "published_and_observed_at_or_before_origin",
                    "strictPointInTime": False,
                    "error": str(error),
                    "errorType": type(error).__name__,
                }
            # Defensive normalization: never let a legacy/diagnostic row claim
            # durable strict provenance through this adapter.
            normalized = {}
            for key, entry in (injuries or {}).items():
                if not isinstance(entry, dict):
                    continue
                if entry.get("legacy"):
                    continue
                normalized[key] = entry
            injuries = normalized
            selected_values = [
                _injury_selected_availability(entry)
                for entry in injuries.values()
                if _injury_selected_availability(entry) is not None]
            selected_max = (
                max(selected_values, key=lambda value: parse_timestamp(value))
                if selected_values else None)
            have_rows = bool(injuries)
            status = adapter_prov.get("status")
            available = bool(status == "available" and have_rows)
            meta = dict(adapter_prov)
            meta.update({
                "policyVersion": INJURY_REPLAY_POLICY_VERSION,
                "policy": "durable_strict",
                "mode": "durable_strict",
                "origin": origin_iso,
                "availability": "strict",
                "availabilityBasis":
                    "durable_origin_editions_published_and_observed_at_or_before_origin",
                "source": "injury_report_history.replay_injuries_at",
                "sourceAdapter": "injury_report_history.replay_injuries_at",
                "status": status or ("available" if available
                                     else "unavailable_no_report_editions"),
                "rowsKnown": len(injuries),
                "selectedRows": len(injuries),
                "usableStatusRows": sum(
                    1 for entry in injuries.values()
                    if entry.get("status") not in (None, "")
                    and not entry.get("ambiguous")),
                "ambiguousRows": sum(
                    1 for entry in injuries.values()
                    if entry.get("ambiguous")),
                "clearRows": sum(
                    1 for entry in injuries.values()
                    if entry.get("cleared")),
                "legacyInputsIgnored": True,
                "latestOnlyInputsUsed": False,
                "liveStatusUsed": False,
                "strictPointInTime": bool(adapter_prov.get("strictPointInTime")),
                "authoritative": bool(
                    adapter_prov.get("strictPointInTime")
                    and status == "available"),
                "selectedAvailability": selected_max,
                "revisionDigest": None,
                "note": ("durable origin report-edition history (strict: "
                         "publishedAt <= origin and earliest observedAt <= "
                         "origin); legacy/latest-only inputs excluded"),
            })
            if status == "unavailable_no_report_editions":
                meta["note"] = ("no durable report editions known at origin; "
                                "status remains unknown and live/legacy inputs "
                                "are not strict evidence")
            meta["revisionDigest"] = injury_replay_revision_digest(
                injuries, meta)
            return injuries, meta
        # In-memory index with no legacy rows: durable strict has no archive.
        provenance = {
            "policyVersion": INJURY_REPLAY_POLICY_VERSION,
            "policy": "durable_strict",
            "mode": "durable_strict",
            "origin": origin_iso,
            "availability": "strict",
            "availabilityBasis":
                "durable_origin_editions_published_and_observed_at_or_before_origin",
            "status": "unavailable_no_report_editions",
            "source": "injury_report_history.replay_injuries_at",
            "rowsKnown": 0,
            "selectedRows": 0,
            "usableStatusRows": 0,
            "ambiguousRows": 0,
            "clearRows": 0,
            "legacyInputsIgnored": True,
            "latestOnlyInputsUsed": False,
            "liveStatusUsed": False,
            "strictPointInTime": False,
            "authoritative": False,
            "diagnosticOnly": True,
            "selectedAvailability": None,
            "revisionDigest": None,
            "note": ("no durable report editions available in this index; "
                     "status remains unknown and conditional forecast assumes play"),
        }
        provenance["revisionDigest"] = injury_replay_revision_digest(
            {}, provenance)
        return {}, provenance

    def opportunity_features_at(self, origin_dt):
        if self.db is None:
            return [], {"status": "unavailable_no_database", "rowsKnown": 0,
                        "strictPointInTime": False}
        try:
            from . import opportunities
            from . import feature_revisions
            features = opportunities.load_features(self.db, as_of=origin_dt.isoformat())
            proxy_rows = sum(1 for feature in features
                             if feature.get("retrospectiveApproximation"))
            legacy_rows = sum(1 for feature in features
                              if feature.get("legacyEvidence"))
            authoritative_rows = sum(
                1 for feature in features
                if feature.get("evidenceQuality") in
                feature_revisions.AUTHORITATIVE_EVIDENCE_QUALITIES)
            strict = (not features or (
                proxy_rows == 0 and legacy_rows == 0
                and authoritative_rows == len(features)))
            status = ("empty_or_unavailable" if not features else
                      ("available_authoritative" if strict else
                       ("available_retrospective_proxy"
                        if proxy_rows or legacy_rows else
                        "available_non_authoritative")))
            return features, {
                "status": status,
                "rowsKnown": len(features), "strictPointInTime": strict,
                "authoritativeRows": authoritative_rows,
                "retrospectiveApproximationRows": proxy_rows,
                "legacyRows": legacy_rows,
                "source": ("feature_revisions resolver (nonoverlapping UTC "
                           "availability intervals)"),
            }
        except Exception as error:
            return [], {"status": "unavailable", "rowsKnown": 0,
                        "error": str(error), "strictPointInTime": False,
                        "authoritativeRows": 0,
                        "retrospectiveApproximationRows": 0,
                        "legacyRows": 0}

    def _derived_trade_events(self, histories, bound, origin_dt):
        events = defaultdict(list)
        for pid, rows in (histories or {}).items():
            played = sorted(
                (row for row in rows
                 if float(row.get("min", 0) or 0) > 0
                 and str(row.get("date", ""))[:10] < bound),
                key=lambda row: (str(row.get("date", "")), str(row.get("game", ""))))
            previous = None
            for row in played:
                team = row.get("team")
                if previous is not None and team and str(previous) != str(team):
                    source_available = (row.get("_known_from")
                                        or row.get("known_from")
                                        or row.get("knownFrom"))
                    known = role_event_store.derived_trade_available_from(
                        row["date"], source_available)
                    if parse_timestamp(known) <= origin_dt:
                        event = role_event_store.decorate_derived_trade({
                            "player": str(pid), "type": "trade",
                            "effectiveDate": row["date"], "knownFrom": known,
                            "endDate": None, "fromTeam": str(previous),
                            "toTeam": str(team), "team": str(team),
                            "source": "derived_from_team_change",
                        }, source_available_from=source_available,
                           source_revision_id=row.get("_revision_id"))
                        events[str(pid)].append(event)
                if team:
                    previous = team
        return events

    def _identity_maps(self, origin_dt, team_rows, schedule_info, *, league=None,
                       season=None, roster=None):
        requested_league = _scope_text(league)
        requested_season, _season_error = _scope_season(season)
        requested_roster = _scope_text(roster)
        selection = self.select_snapshot_at(
            origin_dt, league=requested_league, season=requested_season,
            roster=requested_roster, purpose="identity", require_scoring=False)
        people = {}
        snapshot_at_origin = None
        team_map_snapshot = None
        if selection.get("available"):
            snapshot_at_origin = selection["snapshot"]
            # Only origin-known scoped roster/identity rows may enter
            # point-in-time evidence; no other league/season snapshot may
            # change an earlier forecast or contribute identity claims.
            body = snapshot_at_origin.get("body")
            people = dict((body.get("people") if isinstance(body, dict) else {}) or {})
            prov = selection.get("provenance") or {}
            people_meta = {
                "source": "origin_snapshot",
                "snapshotIssuedAt": snapshot_at_origin.get("issued"),
                "knownAtOrigin": True,
                "peopleCount": len(people),
                "strictPointInTime": bool(prov.get("strictPointInTime", True)),
                "leagueId": prov.get("leagueId"),
                "season": prov.get("season"),
                "snapshotSeason": prov.get("snapshotSeason"),
                "seasonBasis": prov.get("seasonBasis"),
                "seasonMatchedBy": prov.get("seasonMatchedBy"),
                "seasonInferred": bool(prov.get("seasonInferred")),
                "seasonProvisional": bool(prov.get("seasonProvisional")),
                "snapshotRosterId": prov.get("snapshotRosterId"),
                "snapshotDigest": prov.get("snapshotDigest"),
                "snapshotRevision": prov.get("snapshotRevision"),
                "observationDigest": prov.get("observationDigest"),
                "requestedLeague": requested_league,
                "requestedSeason": requested_season,
                "requestedRoster": requested_roster,
                "rosterMatch": prov.get("rosterMatch"),
                "approximationLabels": list(prov.get("approximationLabels") or []),
                "teamIdMapSource": "origin_snapshot_or_schedule",
            }
        else:
            people_meta = {
                "source": "unavailable",
                "snapshotIssuedAt": None,
                "knownAtOrigin": False,
                "peopleCount": 0,
                "strictPointInTime": False,
                "leagueId": None,
                "season": requested_season,
                "snapshotSeason": None,
                "seasonBasis": None,
                "seasonInferred": False,
                "seasonProvisional": False,
                "requestedLeague": requested_league,
                "requestedSeason": requested_season,
                "requestedRoster": requested_roster,
                "rosterMatch": None,
                "teamIdMapSource": "origin_snapshot_or_schedule",
                "approximation": "ROSTER_AT_ORIGIN_UNAVAILABLE",
                "status": "unavailable_no_origin_snapshot",
                "selectionReason": selection.get("reason"),
                "candidateRejections": selection.get("candidateRejections") or {},
            }
        team_id_by_abbr = {}
        team_abbr_by_id = {}
        schedule_map_used = False
        for team_id, abbr in ((schedule_info or {}).get("teams") or {}).items():
            if abbr:
                team_id_by_abbr[str(abbr)] = str(team_id)
                team_abbr_by_id[str(team_id)] = str(abbr)
                schedule_map_used = True
        schedule_after_origin = False
        if schedule_info:
            for label in schedule_info.get("approximations") or ():
                if "AFTER_ORIGIN" in str(label) or "UNKNOWN" in str(label):
                    schedule_after_origin = True
                    break
            if not schedule_info.get("strictProspective", False) and (
                    schedule_info.get("knownFrom") is not None
                    or schedule_info.get("source") == "legacy_saved_schedule"):
                parsed_known = _optional_timestamp(schedule_info.get("knownFrom"))
                if parsed_known is None or parsed_known > origin_dt:
                    schedule_after_origin = True
        for pid, person in people.items():
            if isinstance(person, dict) and person.get("team") and person.get("nbaTeamId"):
                team_id_by_abbr.setdefault(str(person["team"]), str(person["nbaTeamId"]))
                team_abbr_by_id.setdefault(str(person["nbaTeamId"]), str(person["team"]))
        # Stable team-ID/abbreviation mapping may fall back to a later snapshot
        # in the same requested/effective league only (franchise abbreviations
        # do not encode roster membership); it is recorded as an approximation
        # separately from roster evidence and never crosses leagues.
        used_later_identity_map = False
        if not team_id_by_abbr and self.snapshots:
            target_league = (requested_league
                             or (people_meta.get("leagueId")
                                 if selection.get("available") else None))
            if target_league is not None:
                later_records = []
                for item in self.snapshots:
                    record = _snapshot_scope_record(
                        item, requested_league=target_league,
                        requested_season=(requested_season
                                          if requested_season is not None else None),
                        requested_roster=None)
                    if record.get("issuedDt") is None:
                        continue
                    if record.get("leagueRejection"):
                        continue
                    if requested_season is not None \
                            and record.get("seasonRejection"):
                        continue
                    later_records.append(record)
                if later_records:
                    team_map_snapshot = max(
                        later_records,
                        key=lambda record: (
                            record["issuedDt"],
                            str(record.get("rosterId") or ""),
                            str(record.get("digest") or "")))
                    map_body = team_map_snapshot.get("body") or {}
                    for pid, person in (map_body.get("people") or {}).items():
                        if (isinstance(person, dict) and person.get("team")
                                and person.get("nbaTeamId")):
                            team_id_by_abbr.setdefault(str(person["team"]),
                                                       str(person["nbaTeamId"]))
                            team_abbr_by_id.setdefault(str(person["nbaTeamId"]),
                                                       str(person["team"]))
                            used_later_identity_map = True
                    if used_later_identity_map:
                        people_meta["teamIdMapSource"] = (
                            "later_snapshot_identity_map_approximation")
                        people_meta["teamIdMapSnapshotIssuedAt"] = (
                            team_map_snapshot.get("issued"))
                        people_meta["teamIdMapSnapshotLeagueId"] = (
                            team_map_snapshot.get("leagueId"))
                        people_meta["teamIdMapSnapshotRosterId"] = (
                            team_map_snapshot.get("rosterId"))
                        people_meta["teamIdMapSnapshotDigest"] = (
                            team_map_snapshot.get("digest"))
        teams_by_game = defaultdict(list)
        for row in team_rows:
            game, team = str(row.get("game")), str(row.get("team"))
            if team not in teams_by_game[game]:
                teams_by_game[game].append(team)
        opponent_by_game_team = {}
        for game, teams in teams_by_game.items():
            if len(teams) >= 2:
                for team in teams:
                    other = next((candidate for candidate in teams if candidate != team), None)
                    if other is not None:
                        opponent_by_game_team[(game, team)] = other
        if used_later_identity_map:
            people_meta["teamIdMapApproximation"] = "TEAM_ID_MAP_FROM_LATER_SNAPSHOT"
        elif schedule_map_used and schedule_after_origin:
            people_meta["teamIdMapApproximation"] = "TEAM_ID_MAP_FROM_AFTER_ORIGIN_SCHEDULE"
        return (people, team_id_by_abbr, teams_by_game, opponent_by_game_team,
                people_meta, team_abbr_by_id)

    def evidence(self, origin, *, target_date=None, policy="strict",
                 scoring_weights=None, scoring_provenance=None, model_version=None,
                 scoring_version_value=None, calibration_mode="artifact_then_uncalibrated",
                 calibration_artifact=None, include_team=True, include_role_events=True,
                 include_injuries=True, include_opportunity=False,
                 include_schedule=False, league=None, season=None, roster=None,
                 date_bound_inclusive=None, same_day_date=None,
                 allowed_same_day_games=(), include_same_day_finals=False,
                 fallback_weights=None, fallback_scoring_provenance=None,
                 ablations=(), schedule_info=None, injury_mode=None,
                 manifest_identity=None, _trusted_scoring_source=None):
        origin_iso = iso_timestamp(origin)
        origin_dt = parse_timestamp(origin_iso)
        requested_league = _scope_text(league)
        requested_season, _season_error = _scope_season(season)
        requested_roster = _scope_text(roster)
        if date_bound_inclusive is not None:
            bound = (_date(date_bound_inclusive) + timedelta(days=1)).isoformat()
            bound_basis = "caller_inclusive_et_date_with_same_day_filter"
        else:
            bound = known_date_bound(origin_iso, target_date, policy=policy)
            bound_basis = ("strict_noon_utc_rule" if policy == "strict" else "refresh_policy")
        appearance_rows, appearance_meta = self._active_appearance_rows(
            origin_dt, bound,
            same_day_date=same_day_date if include_same_day_finals else None,
            allowed_same_day_games=allowed_same_day_games if include_same_day_finals else ())
        histories = defaultdict(list)
        for (game, pid), row in appearance_rows.items():
            histories[str(pid)].append(row)
        for rows in histories.values():
            rows.sort(key=_row_sort_key)
        histories = dict(histories)
        team_rows, team_meta = (
            self._active_team_rows(origin_dt, bound) if include_team
            else ([], {"selectedRows": 0, "disabled": True}))
        team_history = TeamHistory(team_rows) if include_team else None
        pace_by_game = {}
        for row in team_rows:
            if row.get("pace") is not None:
                pace_by_game[(str(row.get("game")), str(row.get("team")))] = float(row["pace"])
        # Resolve schedule before identity maps so schedule teams can supply an
        # abbreviation -> team-id map when no snapshot exists.  The schedule
        # teams map is identity metadata only; it is not exposed as forecast
        # evidence unless include_schedule is requested.
        schedule_result = schedule_info
        if schedule_result is None and (include_schedule or team_rows):
            schedule_result = self.schedule_at(
                origin_iso, league=requested_league, season=requested_season)
        (people, team_id_by_abbr, teams_by_game, opponent_by_game_team,
         people_meta, team_abbr_by_id) = self._identity_maps(
            origin_dt, team_rows, schedule_result, league=requested_league,
            season=requested_season, roster=requested_roster)
        exposed_schedule = schedule_result if include_schedule else None
        if scoring_weights is None:
            scoring, scoring_meta = self.scoring_at(
                origin_iso, fallback_weights=fallback_weights,
                provenance=fallback_scoring_provenance, target_date=target_date,
                league=requested_league, season=requested_season,
                roster=requested_roster)
        else:
            scoring = {str(k): float(v) for k, v in scoring_weights.items()}
            if isinstance(scoring_provenance, dict):
                supplied_provenance = copy.deepcopy(scoring_provenance)
                supplied_source = (scoring_provenance.get("source")
                                   or "explicit_scoring_weights")
            else:
                supplied_provenance = scoring_provenance
                supplied_source = scoring_provenance or "explicit_scoring_weights"
            source_text = str(supplied_source)
            source_lower = source_text.casefold()
            claimed_strict = bool(
                any(token in source_lower for token in (
                    "origin_snapshot", "strict", "verified"))
                or (isinstance(scoring_provenance, dict)
                    and scoring_provenance.get("strictPointInTime")))
            try:
                computed_explicit_version = scoring_version(scoring)
            except Exception:
                computed_explicit_version = None
            computed_explicit_hash = scoring_weights_sha256(scoring)
            prior_conflicts = []
            trusted_built = False
            if (isinstance(scoring_provenance, dict)
                    and _trusted_scoring_source is _SCORING_PROVENANCE_TRUST
                    and scoring_provenance.get("contractVersion")
                    == SCORING_SOURCE_PROVENANCE_VERSION):
                record = scoring_provenance
                record_hash = record.get("scoringWeightsSha256")
                if (record_hash not in (None, "")
                        and str(record_hash) != computed_explicit_hash):
                    prior_conflicts.append("SCORING_WEIGHTS_SHA256_MISMATCH")
                record_version = record.get("scoringVersion")
                if (record_version not in (None, "") and computed_explicit_version
                        and str(record_version) != str(
                            computed_explicit_version)):
                    prior_conflicts.append("SCORING_VERSION_MISMATCH")
                record_league = _scope_text(record.get("leagueId"))
                if (record_league is not None and requested_league is not None
                        and record_league != requested_league):
                    prior_conflicts.append("SCORING_LEAGUE_SCOPE_MISMATCH")
                record_season, _ = _scope_season(record.get("season"))
                if (record_season is not None and requested_season is not None
                        and str(record_season) != str(requested_season)):
                    prior_conflicts.append("SCORING_SEASON_SCOPE_MISMATCH")
                record_roster = _scope_text(record.get("rosterId"))
                if (record_roster is not None and requested_roster is not None
                        and record_roster != requested_roster):
                    prior_conflicts.append("SCORING_ROSTER_SCOPE_MISMATCH")
                record_class = record.get("sourceClass")
                if record_class not in SCORING_REFRESH_SOURCE_CLASSES:
                    prior_conflicts.append("UNRECOGNIZED_SCORING_SOURCE_CLASS")
                observed_raw = record.get("observedAt")
                observed_at = _canonical_optional_timestamp(observed_raw)
                if (observed_raw not in (None, "") and observed_at is None):
                    prior_conflicts.append("SCORING_OBSERVED_AT_INVALID")
                if not prior_conflicts:
                    defaults = _scoring_source_class_defaults(record_class)
                    official = bool(record.get("officialLeagueApiObserved"))
                    verified_obs = bool(record.get("verifiedAtObservation"))
                    fresh_at_refresh = bool(record.get("freshAtRefresh"))
                    verified_refresh = bool(record.get("verifiedAtRefresh"))
                    strict = False
                    status = "unverified"
                    if record_class == "fresh_official_league_api":
                        if (observed_at is not None and official
                                and verified_obs and fresh_at_refresh):
                            strict = True
                            status = "verified_official_league_api_observation"
                        else:
                            prior_conflicts.append(
                                "FRESH_SCORING_PROVENANCE_INCOMPLETE")
                            status = "fresh_provenance_incomplete_unverified"
                    elif record_class == "saved_offline_settings":
                        status = "saved_offline_unverified"
                    elif record_class == "dated_cached_fallback_settings":
                        status = ("stale_cached_fallback_unverified"
                                  if observed_at is not None else
                                  "stale_cached_fallback_no_observation_time_unverified")
                    if prior_conflicts:
                        strict = False
                        status = "provenance_conflict_unverified"
                    labels = []
                    for label in record.get("approximationLabels") or ():
                        if label and str(label) not in labels:
                            labels.append(str(label))
                    class_label = SCORING_SOURCE_APPROXIMATION_LABELS.get(
                        record_class)
                    if class_label and class_label not in labels:
                        labels.append(class_label)
                    if prior_conflicts:
                        for code in prior_conflicts:
                            if code not in labels:
                                labels.append(code)
                        if "SNAPSHOT_SCORING_PROVENANCE_CONFLICT" not in labels:
                            labels.append(
                                "SNAPSHOT_SCORING_PROVENANCE_CONFLICT")
                    source_mode = record.get("mode") or defaults["mode"]
                    config_class = (record.get("configurationClass")
                                    or defaults["configurationClass"])
                    availability = (record.get("availability")
                                    or defaults["availability"])
                    identity = record.get("sourceIdentity")
                    scoring_meta = {
                        "contractVersion": SNAPSHOT_SCOPE_CONTRACT_VERSION,
                        "provenanceContractVersion":
                            SCORING_SOURCE_PROVENANCE_VERSION,
                        "provenanceAvailable": True,
                        "source": str(record.get("source")
                                      or defaults["source"]),
                        "sourceClass": record_class,
                        "scoringSourceClass": record_class,
                        "mode": source_mode,
                        "sourceMode": source_mode,
                        "configurationClass": config_class,
                        "sourceConfigurationClass": config_class,
                        "availability": availability,
                        "scoringAvailability": availability,
                        "observedAt": observed_at,
                        "observedAtSource": record.get("observedAtSource"),
                        "availableAt": _canonical_optional_timestamp(
                            record.get("availableAt")),
                        "freshAtRefresh": fresh_at_refresh,
                        "officialLeagueApiObserved": official,
                        "verifiedAtObservation": verified_obs,
                        "verifiedAtRefresh": verified_refresh,
                        "strictPointInTime": strict,
                        "scoringSourceVerified": bool(strict),
                        "strictEvidenceBasis": defaults["strictEvidenceBasis"],
                        "strictClaimRejected": bool(
                            record.get("strictPointInTime")) and not strict,
                        "scoringProvenanceStatus": status,
                        "provenanceConflicts": list(prior_conflicts),
                        "scoringSourceIdentity": (
                            copy.deepcopy(identity)
                            if isinstance(identity, dict) else None),
                        "approximationLabels": labels,
                        "scoringMode": "explicit_override",
                        "snapshotIssuedAt": None,
                        "requestedLeague": requested_league,
                        "requestedSeason": requested_season,
                        "requestedRoster": requested_roster,
                        "leagueId": (record_league or requested_league),
                        "season": (record_season or requested_season),
                        "rosterId": (record_roster or requested_roster),
                        "seasonProvisional": False,
                        "scoringVersion": computed_explicit_version,
                        "scoringWeightsSha256": computed_explicit_hash,
                        "suppliedProvenance": supplied_provenance,
                    }
                    if record_class in (
                            "fresh_official_league_api",
                            "dated_cached_fallback_settings"):
                        scoring_meta["liveLeagueApiObservation"] = {
                            "observedAt": observed_at,
                            "observedLeagueId": scoring_meta["leagueId"],
                            "observedSeason": scoring_meta["season"],
                            "observedRosterId": scoring_meta["rosterId"],
                            "persistedByRefreshSnapshot": True,
                            "freshAtRefresh": fresh_at_refresh,
                            "staleFallback": record_class ==
                                "dated_cached_fallback_settings",
                            "strictPointInTime": strict,
                        }
                        if (requested_league is not None
                                and scoring_meta["leagueId"] is not None
                                and scoring_meta["leagueId"] != requested_league):
                            scoring_meta["liveLeagueApiObservation"][
                                "scopeMismatch"] = True
                    if labels:
                        scoring_meta["approximation"] = labels[0]
                    trusted_built = True
            if not trusted_built:
                # Only the refresh builder's trusted structured observation
                # may claim a live official league API source.  A caller
                # supplied D26-format record claiming live/offline API source
                # is treated as an unverified fixed alternate input.
                live_refresh = bool(
                    isinstance(scoring_provenance, dict)
                    and str(scoring_provenance.get("mode") or "")
                    == "live_league_api_scoring_observed_at_refresh"
                    and scoring_provenance.get("contractVersion")
                    != SCORING_SOURCE_PROVENANCE_VERSION)
                untrusted_refresh_claim = bool(
                    isinstance(scoring_provenance, dict)
                    and scoring_provenance.get("contractVersion")
                    == SCORING_SOURCE_PROVENANCE_VERSION)
                fixed_alternate = bool(
                    isinstance(scoring_provenance, dict)
                    and (str(scoring_provenance.get("sourceClass") or "")
                         == "fixed_alternate_scoring"
                         or str(scoring_provenance.get("mode") or "") in {
                             "fixed_alternate_scoring", "fixed_alternate"}
                         or str(scoring_provenance.get("source") or "") in {
                             "fixed_alternate_scoring",
                             "user_authorized_fixed_alternate_scoring"}
                         or scoring_provenance.get("userAuthorized") is True))
                scoring_meta = {
                    "contractVersion": SNAPSHOT_SCOPE_CONTRACT_VERSION,
                    "provenanceContractVersion":
                        SCORING_SOURCE_PROVENANCE_VERSION,
                    "provenanceAvailable": False,
                    "source": source_text,
                    "sourceClass": "fixed_alternate_scoring",
                    "scoringSourceClass": "fixed_alternate_scoring",
                    "sourceMode": (
                        str(scoring_provenance.get("mode"))
                        if isinstance(scoring_provenance, dict)
                        and scoring_provenance.get("mode") not in (None, "")
                        else "explicit_scoring_weights"),
                    "strictPointInTime": False,
                    "snapshotIssuedAt": None,
                    "requestedLeague": requested_league,
                    "requestedSeason": requested_season,
                    "requestedRoster": requested_roster,
                    "leagueId": None,
                    "season": requested_season,
                    "rosterId": None,
                    "seasonProvisional": False,
                    "scoringVersion": computed_explicit_version,
                    "scoringWeightsSha256": computed_explicit_hash,
                    "scoringMode": "explicit_override",
                    "configurationClass": "explicit_alternate_scoring",
                    "sourceConfigurationClass": (
                        "live_league_api_fixed_scoring_at_refresh"
                        if live_refresh else "explicit_alternate_scoring"),
                    "strictEvidenceBasis": (
                        "explicit_fixed_scoring_not_origin_snapshot"),
                    "strictClaimRejected": claimed_strict,
                    "availability": "fixed_alternate_scoring",
                    "scoringAvailability": "fixed_alternate_scoring",
                    "observedAt": None,
                    "observedAtSource": (
                        "unverified_caller_supplied"
                        if isinstance(scoring_provenance, dict)
                        and scoring_provenance.get("observedAt") not in (None, "")
                        else None),
                    "availableAt": None,
                    "freshAtRefresh": False,
                    "officialLeagueApiObserved": False,
                    "verifiedAtObservation": False,
                    "verifiedAtRefresh": False,
                    "scoringSourceVerified": False,
                    "scoringProvenanceStatus": (
                        "untrusted_caller_refresh_claim_rejected"
                        if untrusted_refresh_claim
                        else ("explicit_strict_claim_rejected"
                              if claimed_strict
                              else "fixed_alternate_unverified")),
                    "provenanceConflicts": list(prior_conflicts),
                    "scoringSourceIdentity": {
                        "source": source_text,
                        "weightsSha256": computed_explicit_hash,
                        "fixedAlternate": True,
                        "userAuthorized": bool(fixed_alternate),
                        "untrustedRefreshClaimRejected": bool(
                            untrusted_refresh_claim),
                    },
                    "approximationLabels": list(dict.fromkeys(
                        list(prior_conflicts)
                        + (["SNAPSHOT_SCORING_PROVENANCE_CONFLICT"]
                           if prior_conflicts else [])
                        + (["UNTRUSTED_CALLER_SCORING_PROVENANCE_CLAIM"]
                           if untrusted_refresh_claim else []))),
                }
                if untrusted_refresh_claim and not claimed_strict:
                    claimed_strict = True
                    scoring_meta["strictClaimRejected"] = True
                if live_refresh:
                    scoring_meta["configurationClass"] = (
                        "live_league_api_fixed_scoring_at_refresh")
                    scoring_meta["liveLeagueApiObservation"] = {
                        "observedAt": scoring_provenance.get("observedAt"),
                        "observedLeagueId": scoring_provenance.get(
                            "observedLeagueId"),
                        "observedSeason": scoring_provenance.get("observedSeason"),
                        "observedRosterId": scoring_provenance.get(
                            "observedRosterId"),
                        "persistedByRefreshSnapshot": True,
                        "strictPointInTime": False,
                    }
                    if (requested_league is not None
                            and scoring_provenance.get("observedLeagueId")
                            not in (None, "")
                            and str(scoring_provenance.get(
                                "observedLeagueId")) != requested_league):
                        scoring_meta["liveLeagueApiObservation"][
                            "scopeMismatch"] = True
                if supplied_provenance is not None:
                    try:
                        json.dumps(supplied_provenance, allow_nan=False)
                        scoring_meta["suppliedProvenance"] = supplied_provenance
                    except (TypeError, ValueError):
                        scoring_meta["suppliedProvenance"] = str(supplied_provenance)
                if live_refresh:
                    scoring_meta["approximation"] = (
                        "EXPLICIT_LIVE_LEAGUE_API_SCORING_INPUT")
                elif scoring_provenance is None or "fallback" in source_lower:
                    scoring_meta["approximation"] = (
                        "EXPLICIT_OR_FALLBACK_SCORING_WEIGHTS")
                elif claimed_strict:
                    scoring_meta["approximation"] = (
                        "EXPLICIT_SCORING_STRICT_CLAIM_UNVERIFIED")
                else:
                    scoring_meta["approximation"] = (
                        "EXPLICIT_ALTERNATE_SCORING_CONFIGURATION")
        score_version = scoring_version_value
        if score_version is None and scoring:
            score_version = (scoring_meta.get("scoringVersion")
                             or scoring_version(scoring))
        if model_version is None:
            model_version = VERSION
        proof_ablations = list(dict.fromkeys(ablations or ()))
        approximations = []
        unavailable = []
        if include_team:
            team_source = {
                "status": "available" if team_rows else "empty_or_unavailable",
                **team_meta,
                "strictPointInTime": not bool(team_meta.get("expiredEvidenceCount")),
                "revisionTableCovered": True,
            }
        else:
            team_source = {"status": "disabled_deliberate_ablation",
                           "disabled": True, "strictPointInTime": True}
            proof_ablations.append("teamGames")
        role_events, role_meta = ({}, {"manualEventsKnown": 0, "disabled": True})
        if include_role_events:
            role_events, role_meta = self._role_events_at(origin_dt)
        else:
            proof_ablations.append("role_events")
            role_meta = {"manualEventsKnown": 0, "disabled": True,
                         "status": "disabled_deliberate_ablation"}
        derived_events = self._derived_trade_events(histories, bound, origin_dt)
        for pid, events in derived_events.items():
            role_events.setdefault(pid, []).extend(events)
        role_meta = role_event_store.provenance_with_extra_events(
            role_meta, [event for events in derived_events.values()
                        for event in events],
            derived_trade_count=sum(len(v) for v in derived_events.values()))
        if include_injuries:
            injuries, injury_meta = self._injuries_at(
                origin_dt, injury_mode=injury_mode)
            if (injury_meta.get("mode") == "legacy_retrospective_diagnostic"
                    and "INJURY_LEGACY_RETROSPECTIVE_DIAGNOSTIC_ONLY"
                    not in approximations):
                approximations.append(
                    "INJURY_LEGACY_RETROSPECTIVE_DIAGNOSTIC_ONLY")
        else:
            injuries = {}
            injury_meta = {"status": "disabled_deliberate_ablation",
                           "disabled": True,
                           "policyVersion": INJURY_REPLAY_POLICY_VERSION,
                           "policy": "disabled_deliberate_ablation"}
            proof_ablations.append("injuries")
        if include_opportunity:
            opportunity_features, opportunity_meta = self.opportunity_features_at(origin_dt)
        else:
            opportunity_features, opportunity_meta = (
                [], {"status": "disabled_deliberate_ablation", "disabled": True})
        # A13c: surface expired historical compact inputs outside the A13a
        # appearance/team sidecars.  A replay must not claim point-in-time
        # fidelity when required evidence was expired by opt-in maintenance.
        compact_expiry = None
        schedule_lost = []
        if self.db is not None:
            try:
                from . import input_retention
                if input_retention.has_expiry_audit(self.db):
                    requested_kinds = []
                    for descriptor in input_retention.input_kinds(self.db):
                        if not descriptor.get("expirable"):
                            continue
                        base_kind = (descriptor.get("baseKind")
                                     or descriptor.get("kind"))
                        if base_kind in ("appearance", "team_game"):
                            continue
                        if base_kind == "role_events" and not include_role_events:
                            continue
                        if (base_kind == "opportunity_features"
                                and not include_opportunity):
                            continue
                        if (base_kind == "schedule_revisions"
                                and not (include_schedule or team_rows)):
                            continue
                        requested_kinds.append(descriptor["kind"])
                    if requested_kinds:
                        cache_key = ("compact_expiry", origin_iso, bound,
                                     tuple(sorted(requested_kinds)))
                        compact_expiry = self.cache.get(cache_key)
                        if compact_expiry is None:
                            compact_expiry = input_retention.expired_evidence_at(
                                self.db, origin_dt, bound_date=bound,
                                kinds=requested_kinds,
                                exclude_kinds=("appearance", "team_game"))
                            self.cache[cache_key] = compact_expiry
            except Exception as error:
                compact_expiry = {
                    "expired": False, "expiredEvidence": [],
                    "expiredCount": 0, "approximations": [], "kinds": {},
                    "strictPointInTime": True,
                    "warnings": [str(error)],
                }
        if compact_expiry and compact_expiry.get("expired"):
            lost_entries = compact_expiry.get("expiredEvidence") or []
            opportunity_lost = [
                entry for entry in lost_entries
                if entry.get("baseKind") == "opportunity_features"]
            if include_opportunity and opportunity_lost:
                opportunity_meta = {
                    **opportunity_meta,
                    "strictPointInTime": False,
                    "expiredEvidenceCount": len(opportunity_lost),
                    "expiredEvidence": opportunity_lost[:10],
                    "approximation":
                        "OPPORTUNITY_FEATURES_HISTORICAL_REVISION_EXPIRED",
                }
            role_lost = [
                entry for entry in lost_entries
                if entry.get("baseKind") == "role_events"]
            if include_role_events and role_lost:
                role_meta = {
                    **role_meta,
                    "strictPointInTime": False,
                    "expiredEvidenceCount": len(role_lost),
                    "expiredEvidence": role_lost[:10],
                }
            schedule_lost = [
                entry for entry in lost_entries
                if entry.get("baseKind") == "schedule_revisions"]
            approximations.extend(compact_expiry.get("approximations") or [])
        # Calibration artifact selection / fallback.
        calibration_selection = None
        calibration = None
        if calibration_mode not in {"none", "artifact_then_uncalibrated", "prefix"}:
            raise ValueError(f"unknown calibration_mode: {calibration_mode!r}")
        if calibration_mode == "none":
            proof_ablations.append("calibration")
        else:
            calibration_scope = {
                "league": requested_league, "season": requested_season,
                "roster": requested_roster,
                "scoring_weights_sha256": (
                    (scoring_meta or {}).get("scoringWeightsSha256")
                    if isinstance(scoring_meta, dict) else None),
            }
            if (calibration_scope["scoring_weights_sha256"] is None
                    and isinstance(scoring, dict) and scoring):
                calibration_scope["scoring_weights_sha256"] = _scope_digest(
                    {key: scoring[key] for key in sorted(scoring)})
            if calibration_artifact is not None:
                calibration_selection = calibration_artifact
                if (isinstance(calibration_selection, dict)
                        and calibration_selection.get("available")):
                    provided_disposition = calibration_result_disposition(
                        calibration_selection.get("payload"),
                        model_version=model_version,
                        scoring_version_value=score_version,
                        scope=calibration_scope,
                        context="provided_calibration_artifact")
                    if not provided_disposition.get("deployable"):
                        calibration_selection = {
                            **calibration_selection, "available": False,
                            "reason": provided_disposition.get("reason"),
                            "deploymentDisposition": provided_disposition,
                        }
            else:
                calibration_selection = select_artifact_from_records(
                    self.artifact_records, kind="calibration", origin=origin_iso,
                    target_date=target_date, policy=policy, model_version=model_version,
                    scoring_version_value=score_version, version=model_version,
                    known_bound=bound, scope=calibration_scope)
            if calibration_selection and calibration_selection.get("available"):
                payload = calibration_selection.get("payload") or {}
                calibration = dict(payload)
                calibration["_artifact"] = {
                    "key": calibration_selection.get("key"),
                    "fitCutoff": calibration_selection.get("fitCutoff"),
                    "availableAt": calibration_selection.get("availableAt"),
                    "legacy": calibration_selection.get("legacy"),
                    "strictProspective": calibration_selection.get("strictProspective"),
                    "approximationLabels": calibration_selection.get("approximationLabels"),
                }
                approximations.extend(calibration_selection.get("approximationLabels") or [])
            elif calibration_mode == "prefix":
                through = max((str(row.get("date", ""))[:10]
                               for rows in histories.values() for row in rows), default=None)
                fitted = None
                prefix_identity = None
                prefix_cache_key = None
                prefix_cache_hit = False
                prefix_attempt = {}
                if through and scoring:
                    import inspect
                    from . import calibration as calibration_module
                    from .calibration import fit_release
                    calibration_contract_version = getattr(
                        calibration_module, "CASE_LABEL_CONTRACT_VERSION", None)
                    target_label_contract_version = getattr(
                        calibration_module, "TARGET_LABEL_CONTRACT_VERSION", None)
                    fit_metadata_version = getattr(
                        calibration_module, "FIT_METADATA_VERSION", None)
                    prefix_identity = prefix_calibration_cache_identity(
                        origin=origin_iso, through=through, bound=bound,
                        bound_basis=bound_basis, policy=policy,
                        scoring=scoring, score_version=score_version,
                        model_version=model_version,
                        histories=histories, team_history=team_history,
                        pace_by_game=pace_by_game,
                        role_events=role_events, role_provenance=role_meta,
                        injuries=injuries, injury_provenance=injury_meta,
                        schedule=schedule_result,
                        opportunities=(opportunity_features
                                       if include_opportunity else None),
                        opportunity_provenance=(
                            opportunity_meta if include_opportunity else None),
                        ablations=proof_ablations,
                        include={
                            "team": bool(include_team),
                            "roleEvents": bool(include_role_events),
                            "injuries": bool(include_injuries),
                            "opportunity": bool(include_opportunity),
                            "schedule": bool(include_schedule),
                        },
                        calibration_contract_version=calibration_contract_version,
                        target_label_contract_version=target_label_contract_version,
                        fit_metadata_version=fit_metadata_version,
                        label_source=("db" if self.db is not None else None),
                        index_revision_token=self.source_revision_token(),
                        scope={"league": league, "season": season},
                        scoring_provenance=scoring_meta,
                        manifest_identity=manifest_identity)
                    prefix_cache_key = (
                        "prefix_calibration", PREFIX_FIT_CACHE_IDENTITY_VERSION,
                        score_version, model_version, through,
                        scoring_version(scoring), prefix_identity["cacheKey"])
                    diagnostics_cache_key = (
                        "prefix_calibration_diagnostics", prefix_cache_key)
                    prefix_cache_hit = prefix_cache_key in self.cache
                    if not prefix_cache_hit:
                        fit_diagnostics = {}
                        fit_kwargs = {
                            "role_events": role_events,
                            "pace_by_game": (pace_by_game or None),
                            "evidence_index": self,
                            "league": requested_league,
                            "season": requested_season,
                            "roster": requested_roster,
                            "scoring_provenance": scoring_meta,
                            "manifest_identity": manifest_identity,
                        }
                        try:
                            fit_params = inspect.signature(fit_release).parameters
                        except (TypeError, ValueError):
                            fit_params = {}
                        supports_c10a = (
                            "fit_information_cutoff" in fit_params
                            or hasattr(calibration_module,
                                       "CASE_LABEL_CONTRACT_VERSION"))
                        if supports_c10a:
                            fit_kwargs.update({
                                "fit_information_cutoff": origin_iso,
                                "fit_cutoff_source": "replay_origin",
                                "label_source": self.db,
                                "diagnostics": fit_diagnostics,
                            })
                        try:
                            self.cache[prefix_cache_key] = fit_release(
                                histories, team_history, scoring, through,
                                **fit_kwargs)
                            diagnostics_payload = (
                                fit_diagnostics if isinstance(fit_diagnostics, dict)
                                else {})
                            if not diagnostics_payload:
                                diagnostics_payload = {
                                    "fitStatus": ("fit_available"
                                                  if self.cache[prefix_cache_key]
                                                  else "UNAVAILABLE_PREFIX_FIT"),
                                    "fitResultAvailable": bool(
                                        self.cache[prefix_cache_key]),
                                    "fitReasons": ([] if self.cache[prefix_cache_key]
                                                   else ["PREFIX_FIT_UNAVAILABLE"]),
                                    "fitInformationCutoffValue": origin_iso,
                                    "fitInformationCutoffSource": "replay_origin",
                                    "scoringVersion": score_version,
                                    "modelVersion": model_version,
                                }
                            self.cache[diagnostics_cache_key] = diagnostics_payload
                        except Exception as error:
                            self.cache[prefix_cache_key] = None
                            diagnostics_payload = {
                                "fitStatus": "UNAVAILABLE_PREFIX_FIT_ERROR",
                                "fitResultAvailable": False,
                                "fitReasons": [str(error)],
                                "originEvidenceAuthoritative": False,
                                "fitInformationCutoffValue": origin_iso,
                                "fitInformationCutoffSource": "replay_origin",
                                "scoringVersion": score_version,
                                "modelVersion": model_version,
                            }
                            self.cache[diagnostics_cache_key] = diagnostics_payload
                            prefix_attempt = {
                                **diagnostics_payload,
                                "fitIdentity": prefix_identity,
                                "fitIdentityVersion": PREFIX_FIT_CACHE_IDENTITY_VERSION,
                                "cacheHit": False, "cacheStatus": "miss",
                            }
                            unavailable.append({
                                "evidence": "calibration_prefix_fit",
                                "reason": str(error),
                                "fitAttempt": dict(prefix_attempt),
                                "fitIdentity": prefix_identity,
                                "cacheHit": False, "cacheStatus": "miss",
                            })
                    else:
                        diagnostics_payload = self.cache.get(diagnostics_cache_key)
                        if not isinstance(diagnostics_payload, dict):
                            diagnostics_payload = {
                                "fitStatus": ("fit_available"
                                              if self.cache.get(prefix_cache_key)
                                              else "UNAVAILABLE_PREFIX_FIT"),
                                "fitResultAvailable": bool(
                                    self.cache.get(prefix_cache_key)),
                                "fitReasons": ([] if self.cache.get(prefix_cache_key)
                                               else ["PREFIX_FIT_UNAVAILABLE"]),
                                "fitInformationCutoffValue": origin_iso,
                                "fitInformationCutoffSource": "replay_origin",
                                "scoringVersion": score_version,
                                "modelVersion": model_version,
                            }
                    fitted = self.cache.get(prefix_cache_key)
                    if not prefix_attempt:
                        prefix_attempt = {
                            **dict(diagnostics_payload or {}),
                            "fitIdentity": prefix_identity,
                            "fitIdentityVersion": PREFIX_FIT_CACHE_IDENTITY_VERSION,
                            "cacheHit": prefix_cache_hit,
                            "cacheStatus": "hit" if prefix_cache_hit else "miss",
                        }
                    prefix_attempt.setdefault(
                        "fitInformationCutoffValue", origin_iso)
                    prefix_attempt.setdefault(
                        "fitInformationCutoffSource", "replay_origin")
                    prefix_attempt.setdefault(
                        "fitInformationCutoffAuthoritative", True)
                    prefix_attempt.setdefault("scoringVersion", score_version)
                    prefix_attempt.setdefault("modelVersion", model_version)
                if fitted:
                    calibration = dict(fitted)
                    fit_metadata = calibration.get("fitMetadata")
                    fit_labels = (list(fit_metadata.get("approximationLabels") or [])
                                  if isinstance(fit_metadata, dict) else [])
                    calibration["_artifact"] = {
                        "key": None, "fitCutoff": through, "availableAt": None,
                        "source": "retrospective_prefix_fit",
                        "strictProspective": False, "retrospective": True,
                        "approximationLabels": list(dict.fromkeys(
                            ["RETROSPECTIVE_PREFIX_FIT"] + fit_labels)),
                        "fitIdentity": prefix_identity,
                        "fitIdentityVersion": PREFIX_FIT_CACHE_IDENTITY_VERSION,
                        "cacheHit": prefix_cache_hit,
                        "cacheStatus": "hit" if prefix_cache_hit else "miss",
                    }
                    calibration["source"] = "retrospective_prefix_fit"
                    calibration["fitIdentity"] = prefix_identity
                    calibration["fitAttempt"] = dict(prefix_attempt)
                    calibration_selection = {
                        **(calibration_selection or {}),
                        "fitIdentity": prefix_identity,
                        "fitIdentityVersion": PREFIX_FIT_CACHE_IDENTITY_VERSION,
                        "fitAttempt": dict(prefix_attempt),
                        "cacheHit": prefix_cache_hit,
                        "cacheStatus": "hit" if prefix_cache_hit else "miss",
                        "fitCutoff": through,
                        "source": "retrospective_prefix_fit",
                        "retrospective": True,
                        "strictProspective": False,
                    }
                    approximations.append("RETROSPECTIVE_PREFIX_FIT_CALIBRATION")
                else:
                    calibration_selection = {
                        **(calibration_selection or {}), "available": False,
                        "reason": "PREFIX_FIT_UNAVAILABLE",
                        "fitAttempt": dict(prefix_attempt),
                        "fitIdentity": prefix_identity,
                        "fitIdentityVersion": PREFIX_FIT_CACHE_IDENTITY_VERSION,
                        "cacheHit": prefix_cache_hit,
                        "cacheStatus": ("hit" if prefix_cache_hit else "miss")
                        if prefix_cache_key is not None else None,
                    }
                    calibration = uncalibrated_config(
                        model_version=model_version,
                        scoring_version_value=score_version,
                        selection=calibration_selection)
                    approximations.append("UNCALIBRATED_FALLBACK")
                    unavailable.append({
                        "evidence": "calibration_artifact",
                        "reason": "NO_ELIGIBLE_ARTIFACT_AND_PREFIX_FIT_UNAVAILABLE",
                        "fitAttempt": dict(prefix_attempt),
                        "fitIdentity": prefix_identity,
                        "fitIdentityVersion": PREFIX_FIT_CACHE_IDENTITY_VERSION,
                        "cacheHit": prefix_cache_hit,
                        "cacheStatus": ("hit" if prefix_cache_hit else "miss")
                        if prefix_cache_key is not None else None,
                    })
            else:
                calibration = uncalibrated_config(
                    model_version=model_version, scoring_version_value=score_version,
                    selection=calibration_selection)
                approximations.append("UNCALIBRATED_FALLBACK_MISSING_ARTIFACT")
                unavailable.append({"evidence": "calibration_artifact",
                                    "reason": "NO_ELIGIBLE_CALIBRATION_ARTIFACT"})
        if appearance_meta.get("legacyBlankKnownFromRows"):
            approximations.append("APPEARANCE_ROWS_WITH_BLANK_KNOWN_FROM_LEGACY")
        if team_meta.get("legacyBlankKnownFromRows"):
            approximations.append("TEAM_ROWS_WITH_BLANK_AVAILABILITY_LEGACY")
        if appearance_meta.get("expiredEvidenceCount"):
            approximations.append("APPEARANCE_HISTORICAL_REVISION_EXPIRED")
        if team_meta.get("expiredEvidenceCount"):
            approximations.append("TEAM_HISTORICAL_REVISION_EXPIRED")
        if people_meta.get("approximation"):
            approximations.append(people_meta["approximation"])
        if people_meta.get("teamIdMapApproximation"):
            approximations.append(people_meta["teamIdMapApproximation"])
        if not scoring:
            unavailable.append({"evidence": "league_scoring",
                                "reason": "NO_ORIGIN_SNAPSHOT_OR_FALLBACK_WEIGHTS"})
        scoring_labels = []
        if isinstance(scoring_meta.get("approximation"), str):
            scoring_labels.append(scoring_meta["approximation"])
        elif isinstance(scoring_meta.get("approximation"), (list, tuple)):
            scoring_labels.extend(scoring_meta["approximation"])
        scoring_labels.extend(scoring_meta.get("approximationLabels") or ())
        for label in scoring_labels:
            if label and str(label) not in approximations:
                approximations.append(str(label))
        if not include_role_events:
            source_role = {**role_meta, "strictPointInTime": True}
        else:
            source_role = {**role_meta, "status": "available",
                           "strictPointInTime": bool(
                               role_meta.get("strictPointInTime", True)
                               and not role_meta.get("expiredEvidenceCount"))}
        if include_role_events and role_meta.get("manualEventsMissingKnownFrom"):
            if "ROLE_EVENT_KNOWN_FROM_UNKNOWN_LEGACY" not in approximations:
                approximations.append("ROLE_EVENT_KNOWN_FROM_UNKNOWN_LEGACY")
        sources = {
            "appearances": {
                "status": "available" if appearance_rows else "empty_or_unavailable",
                **appearance_meta,
                "strictPointInTime": not bool(appearance_meta.get("expiredEvidenceCount")),
                "revisionTableCovered": True,
            },
            "teamGames": team_source,
            "roleEvents": source_role,
            "injuries": injury_meta,
            "opportunityFeatures": opportunity_meta,
            "calendarScoring": scoring_meta,
            "scoring": scoring_meta,
            "identity": people_meta,
        }
        if include_schedule:
            info = exposed_schedule or {}
            approximations.extend(info.get("approximations") or [])
            if not info.get("available"):
                unavailable.append({"evidence": "schedule",
                                    "reason": info.get("reason", "SCHEDULE_UNAVAILABLE")})
            schedule_source = {
                "status": "available" if info.get("available") else "unavailable",
                "source": info.get("source"), "knownFrom": info.get("knownFrom"),
                "revisionId": info.get("revisionId"),
                "boundaryRevisionId": info.get("boundaryRevisionId"),
                "boundarySource": info.get("boundarySource"),
                "boundarySourceVersion": info.get("boundarySourceVersion"),
                "boundarySourceHash": info.get("boundarySourceHash"),
                "boundaryObservedAt": info.get("boundaryObservedAt"),
                "boundaryObservedAtExplicit": info.get("boundaryObservedAtExplicit"),
                "boundaryObservationMissing": info.get(
                    "boundaryObservationMissing"),
                "boundaryKnownFrom": info.get("boundaryKnownFrom"),
                "boundaryRecordedAt": info.get("boundaryRecordedAt"),
                "boundaryEffectiveAvailableAt": info.get(
                    "boundaryEffectiveAvailableAt"),
                "boundaryAvailabilityBasis": info.get(
                    "boundaryAvailabilityBasis"),
                "boundaryAvailabilityReason": info.get(
                    "boundaryAvailabilityReason"),
                "boundaryAvailabilityBackdatedClaim": info.get(
                    "boundaryAvailabilityBackdatedClaim"),
                "boundaryEarlierPublicationVerified": info.get(
                    "boundaryEarlierPublicationVerified"),
                "boundaryPublicationVerificationStatus": info.get(
                    "boundaryPublicationVerificationStatus"),
                "boundaryAvailabilityContractVersion": info.get(
                    "boundaryAvailabilityContractVersion"),
                "boundaryVerified": info.get("boundaryVerified"),
                "boundaryProvisional": info.get("boundaryProvisional"),
                "boundaryStrictProspective": info.get(
                    "boundaryStrictProspective"),
                "boundaryReason": info.get("boundaryReason"),
                "calendarScope": info.get("calendarScope"),
                "strictPointInTime": bool(info.get("strictProspective")),
                "reason": info.get("reason"),
                "approximations": info.get("approximations") or [],
            }
            if schedule_lost:
                schedule_source.update({
                    "strictPointInTime": False,
                    "expiredEvidenceCount": len(schedule_lost),
                    "expiredEvidence": schedule_lost[:10],
                    "approximation":
                        "SCHEDULE_REVISIONS_HISTORICAL_REVISION_EXPIRED",
                })
            sources["schedule"] = schedule_source
        if compact_expiry and compact_expiry.get("expired"):
            lost_entries = compact_expiry.get("expiredEvidence") or []
            sources["compactInputs"] = {
                "status": "expired_evidence",
                "strictPointInTime": False,
                "expired": True,
                "expiredCount": len(lost_entries),
                "expiredEvidenceCount": len(lost_entries),
                "expiredEvidence": lost_entries[:50],
                "kinds": {
                    name: {
                        "kind": entry.get("kind"),
                        "baseKind": entry.get("baseKind"),
                        "expired": True,
                        "expiredCount": entry.get("expiredCount", 0),
                        "strictPointInTime": False,
                        "approximationLabel": entry.get("approximationLabel"),
                    } for name, entry in (compact_expiry.get("kinds") or {}).items()},
                "firstKnownIndicators": compact_expiry.get("firstKnownIndicators") or {},
                "approximations": compact_expiry.get("approximations") or [],
                "note": compact_expiry.get("note"),
            }
        team_domain = set()
        for row in team_rows:
            if row.get("team") is not None:
                team_domain.add(str(row["team"]))
        for rows in histories.values():
            for row in rows:
                if row.get("team") is not None:
                    team_domain.add(str(row["team"]))
        for teams in teams_by_game.values():
            team_domain.update(str(team) for team in teams)
        return {
            "builderVersion": ORIGIN_VERSION,
            "origin": origin_iso,
            "informationCutoff": origin_iso,
            "knownDateBound": bound,
            "boundBasis": bound_basis,
            "policy": policy,
            "evidenceScope": {
                "contractVersion": SNAPSHOT_SCOPE_CONTRACT_VERSION,
                "requestedLeague": requested_league,
                "requestedSeason": requested_season,
                "requestedRoster": requested_roster,
                "leagueId": (scoring_meta.get("leagueId")
                             or people_meta.get("leagueId")),
                "season": (requested_season
                           or scoring_meta.get("season")
                           or people_meta.get("season")),
                "rosterId": (scoring_meta.get("rosterId")
                             if scoring_meta.get("rosterId") is not None
                             else people_meta.get("snapshotRosterId")),
                "scoringSource": scoring_meta.get("source"),
                "scoringStrictPointInTime": bool(
                    scoring_meta.get("strictPointInTime")),
                "identitySource": people_meta.get("source"),
                "identityStrictPointInTime": bool(
                    people_meta.get("strictPointInTime")),
            },
            "targetDate": _date(target_date).isoformat() if target_date else None,
            "dateLevelOrigin": origin_iso.endswith("T00:00:00+00:00"),
            "noonUtcRule": NOON_UTC_RULE,
            "histories": histories,
            "appearanceRows": appearance_rows,
            "appearanceProvenance": appearance_meta,
            "teamRows": team_rows,
            "teamHistory": team_history,
            "paceByGame": pace_by_game,
            "roleEvents": role_events,
            "injuries": injuries,
            "injuryProvenance": injury_meta,
            "opportunityFeatures": opportunity_features,
            "opportunityProvenance": opportunity_meta,
            "schedule": exposed_schedule,
            "scoring": scoring,
            "scoringProvenance": scoring_meta,
            "scoringVersion": score_version,
            "modelVersion": model_version,
            "calibration": calibration,
            "calibrationSelection": calibration_selection,
            "calibrationMode": calibration_mode,
            "hmm": None,
            "rolePriors": None,
            "closing": None,
            "modelProvenance": {},
            "peopleAtOrigin": people,
            "teamIdByAbbr": team_id_by_abbr,
            "teamAbbrById": team_abbr_by_id,
            "teamDomain": sorted(team_domain),
            "teamsByGame": dict(teams_by_game),
            "opponentByGameTeam": opponent_by_game_team,
            "sources": sources,
            "ablations": proof_ablations,
            "approximations": list(dict.fromkeys(approximations)),
            "unavailable": unavailable,
            **({"compactInputProvenance": compact_expiry}
               if compact_expiry and compact_expiry.get("expired") else {}),
            "strictProspective": not bool(approximations or unavailable or proof_ablations),
        }

    # -- model fitting / artifact attachment ----------------------------
    def fit_prefix_models(self, histories, team_history, pace_by_game, cutoff_exclusive,
                          *, include_hmm=True, include_priors=True,
                          include_closing=True):
        cutoff_day = _date(cutoff_exclusive)
        result = {"hmm": None, "rolePriors": None, "closing": None,
                  "provenance": {}, "unavailable": [],
                  "fitIdentity": {}, "cacheStatus": {}}
        need_histories = bool(
            include_hmm or include_priors
            or (include_closing and team_history is not None))
        histories_identity = (
            consumed_histories_identity(histories or {})
            if need_histories else None)
        pace_identity = (
            consumed_pace_identity(pace_by_game)
            if (include_hmm or include_priors) else None)
        team_identity = (
            consumed_team_rows_identity(team_history)
            if (include_closing and team_history is not None) else None)
        base_config = {
            "fitMode": "retrospective_prefix_fit",
            "fitCutoff": (cutoff_day - timedelta(days=1)).isoformat(),
            "exclusiveCutoff": cutoff_day.isoformat(),
            "availableAt": None,
            "strictProspective": False,
            "retrospective": True,
            "fitExecution": "computed_during_call_not_an_archived_artifact",
            "artifactAvailability": None,
            "production": True,
        }

        def fit_one(kind, fitter, identity_config, components):
            identity = build_fit_cache_identity(
                "prefix_fit_%s" % kind,
                config={**base_config, **identity_config},
                components=components)
            key = ("prefix_fit", PREFIX_FIT_CACHE_IDENTITY_VERSION, kind,
                   cutoff_day.isoformat(), identity["cacheKey"])
            cache_hit = key in self.cache
            if not cache_hit:
                try:
                    payload = fitter()
                    if payload is None:
                        self.cache[key] = ("empty", "FIT_UNAVAILABLE_INSUFFICIENT_OR_DEGENERATE_DATA")
                    else:
                        self.cache[key] = ("ok", payload)
                except Exception as error:
                    self.cache[key] = ("error", f"{type(error).__name__}: {error}")
            status, payload = self.cache[key]
            result["fitIdentity"][kind] = identity
            result["cacheStatus"][kind] = "hit" if cache_hit else "miss"
            if status != "ok":
                result["unavailable"].append({
                    "evidence": kind, "reason": payload,
                    "fitIdentity": identity,
                    "fitStatus": status,
                    "availability": "unavailable",
                    "cacheStatus": "hit" if cache_hit else "miss",
                })
                return None
            result["provenance"][kind] = {
                "fitMode": "retrospective_prefix_fit",
                "fitCutoff": (cutoff_day - timedelta(days=1)).isoformat(),
                "exclusiveCutoff": cutoff_day.isoformat(),
                "availableAt": None, "strictProspective": False,
                "retrospective": True,
                "approximationLabels": ["RETROSPECTIVE_PREFIX_FIT"],
                "fitIdentity": identity,
                "fitIdentityVersion": PREFIX_FIT_CACHE_IDENTITY_VERSION,
                "fitStatus": "available",
                "cacheStatus": "hit" if cache_hit else "miss",
            }
            return payload

        if include_hmm:
            result["hmm"] = fit_one(
                "form_hmm",
                lambda: form_model.fit_hmm(histories, cutoff_day, pace_by_game),
                {
                    "modelVersions": {
                        "formVersion": form_model.FORM_VERSION,
                        "hmmVersion": form_model.HMM_VERSION,
                    },
                },
                {"histories": histories_identity, "pace": pace_identity})
        if include_priors:
            result["rolePriors"] = fit_one(
                "role_priors",
                lambda: form_model.fit_role_priors(histories, cutoff_day, pace_by_game),
                {
                    "modelVersions": {
                        "formVersion": form_model.FORM_VERSION,
                        "cohortVersion": form_model.COHORT_VERSION,
                    },
                },
                {"histories": histories_identity, "pace": pace_identity})
        if include_closing and team_history is not None:
            result["closing"] = fit_one(
                "closing_model",
                lambda: closing_model.fit_close_model(histories, team_history, cutoff_day),
                {
                    "modelVersions": {
                        "closingVersion": closing_model.CLOSING_VERSION,
                        "closingFeatureVersion": closing_model.CLOSING_FEATURE_VERSION,
                    },
                },
                {"histories": histories_identity, "teamRows": team_identity})
        return result

    def fit_block_prefit(self, origin, *, target_dates=(), include_hmm=True,
                         include_priors=True, include_closing=True, league=None,
                         season=None, roster=None,
                         fallback_weights=PRELIMINARY_WEIGHTS):
        """Fit retrospective block-start models using only rows known at origin.

        The fit cutoff is the origin's exclusive known-date bound, hence strictly
        earlier than every target in a block starting at/after ``origin``.
        """
        block_evidence = self.evidence(
            origin, policy="strict", fallback_weights=fallback_weights,
            fallback_scoring_provenance="predeclared_default_fallback",
            model_version=VERSION, calibration_mode="none",
            include_team=True, include_role_events=True, include_injuries=True,
            include_schedule=False, league=league, season=season, roster=roster,
            ablations=("calibration",))
        fitted = self.fit_prefix_models(
            block_evidence["histories"], block_evidence["teamHistory"],
            block_evidence["paceByGame"], block_evidence["knownDateBound"],
            include_hmm=include_hmm, include_priors=include_priors,
            include_closing=include_closing)
        fit_cutoff = (parse_timestamp(origin).date() - timedelta(days=1)).isoformat()
        if block_evidence["knownDateBound"]:
            fit_cutoff = (_date(block_evidence["knownDateBound"]) - timedelta(days=1)).isoformat()
        for provenance in fitted["provenance"].values():
            provenance["fitMode"] = "retrospective_block_start_prefix_fit"
            provenance["blockOrigin"] = iso_timestamp(origin)
            provenance["fitCutoff"] = fit_cutoff
        return fitted


def attach_production_models(index, evidence, *, fit_models=True, artifacts_only=False,
                             prefit=None, include_hmm=True, include_priors=True,
                             include_closing=True, allow_legacy=True,
                             fit_mode="retrospective_prefix_fit"):
    """Attach point-in-time HMM, role priors and closing model to evidence.

    Archived versioned artifacts eligible at the origin are preferred.  When
    absent, models are fitted on the origin's known histories (strictly before
    the origin's known-date bound) and labelled retrospective prefix fits.
    ``prefit`` reuses a block-start prefix fit whose provenance records its
    earlier fit cutoff.
    """
    origin = evidence["origin"]
    target_date = evidence.get("targetDate")
    policy = evidence.get("policy", "strict")
    records = index.artifact_records if index is not None else []
    known_bound = evidence.get("knownDateBound")
    for kind, version, include in (
            ("form_hmm", form_model.HMM_VERSION, include_hmm),
            ("role_priors", form_model.COHORT_VERSION, include_priors),
            ("closing_model", closing_model.CLOSING_VERSION, include_closing)):
        if not include:
            evidence["modelProvenance"][kind] = {
                "fitMode": "explicitly_ablated", "strictProspective": True,
                "approximationLabels": [],
            }
            if kind not in evidence["ablations"]:
                evidence["ablations"].append(kind)
            continue
        selection = select_artifact_from_records(
            records, kind=kind, origin=origin, target_date=target_date,
            policy=policy, version=version, allow_legacy=allow_legacy,
            known_bound=known_bound)
        payload = None
        provenance = None
        if selection.get("available"):
            payload = selection.get("payload")
            if kind == "closing_model" and isinstance(payload, dict) and "model" in payload:
                payload = payload.get("model")
            provenance = {
                "fitMode": "archived_artifact",
                "artifactKey": selection.get("key"),
                "fitCutoff": selection.get("fitCutoff"),
                "availableAt": selection.get("availableAt"),
                "legacy": selection.get("legacy"),
                "strictProspective": selection.get("strictProspective"),
                "approximationLabels": selection.get("approximationLabels") or [],
                "selection": selection,
            }
        prefit_payload = None
        prefit_provenance = None
        if prefit is not None:
            prefit_payload = (prefit.get("hmm") if kind == "form_hmm" else
                              prefit.get("rolePriors") if kind == "role_priors" else
                              prefit.get("closing"))
            prefit_provenance = (prefit.get("provenance") or {}).get(kind)
        if payload is None and prefit_payload is not None and not artifacts_only:
            payload = prefit_payload
            provenance = dict(prefit_provenance or {})
            for label in provenance.get("approximationLabels") or []:
                if label not in evidence["approximations"]:
                    evidence["approximations"].append(label)
        if (payload is None and prefit is not None and prefit_provenance is not None
                and not artifacts_only):
            provenance = dict(prefit_provenance or {})
            provenance["available"] = False
            provenance.setdefault("status", "fit_unavailable_prefix_data")
            prefit_unavailable = [
                dict(item) for item in (prefit.get("unavailable") or [])
                if item.get("evidence") == kind]
            for item in prefit_unavailable:
                evidence["unavailable"].append(item)
            for label in provenance.get("approximationLabels") or []:
                if label not in evidence["approximations"]:
                    evidence["approximations"].append(label)
        if payload is None and fit_models and not artifacts_only:
            fitted = index.fit_prefix_models(
                evidence["histories"], evidence.get("teamHistory"),
                evidence.get("paceByGame") or {}, evidence["knownDateBound"],
                include_hmm=(kind == "form_hmm"),
                include_priors=(kind == "role_priors"),
                include_closing=(kind == "closing_model"))
            payload = (fitted.get("hmm") if kind == "form_hmm" else
                       fitted.get("rolePriors") if kind == "role_priors" else
                       fitted.get("closing"))
            provenance = fitted["provenance"].get(kind)
            if provenance is not None:
                provenance = dict(provenance)
                provenance["fitMode"] = fit_mode
                provenance["blockOrigin"] = origin
            if provenance is None:
                if prefit is not None:
                    for item in prefit.get("unavailable") or []:
                        if item.get("evidence") == kind:
                            evidence["unavailable"].append(item)
                            break
                else:
                    for item in fitted.get("unavailable") or []:
                        if item.get("evidence") == kind:
                            evidence["unavailable"].append(item)
                            break
        if kind == "form_hmm":
            evidence["hmm"] = payload
        elif kind == "role_priors":
            evidence["rolePriors"] = payload
        else:
            evidence["closing"] = payload
        if provenance is not None:
            evidence["modelProvenance"][kind] = provenance
            for label in provenance.get("approximationLabels") or []:
                if label not in evidence["approximations"]:
                    evidence["approximations"].append(label)
        elif payload is None:
            evidence["unavailable"].append({
                "evidence": kind,
                "reason": (selection or {}).get("reason", "UNAVAILABLE"),
            })
    evidence["strictProspective"] = not bool(
        evidence.get("approximations") or evidence.get("unavailable")
        or evidence.get("ablations"))
    return evidence


def build_origin_evidence(db, *, origin, target_date=None, policy="strict",
                          scoring_weights=None, scoring_provenance=None,
                          model_version=None, scoring_version_value=None,
                          calibration_mode="artifact_then_uncalibrated",
                          calibration_artifact=None, include_team=True,
                          include_role_events=True, include_injuries=True,
                          include_opportunity=False, include_schedule=False,
                          league=None, season=None, roster=None,
                          date_bound_inclusive=None,
                          same_day_date=None, allowed_same_day_games=(),
                          include_same_day_finals=False, index=None,
                          fallback_weights=None, fallback_scoring_provenance=None,
                          ablations=(), schedule_info=None, manifest_identity=None):
    index = index or EvidenceIndex(db)
    return index.evidence(
        origin, target_date=target_date, policy=policy,
        scoring_weights=scoring_weights, scoring_provenance=scoring_provenance,
        model_version=model_version, scoring_version_value=scoring_version_value,
        calibration_mode=calibration_mode, calibration_artifact=calibration_artifact,
        include_team=include_team, include_role_events=include_role_events,
        include_injuries=include_injuries, include_opportunity=include_opportunity,
        include_schedule=include_schedule, league=league, season=season,
        roster=roster,
        date_bound_inclusive=date_bound_inclusive, same_day_date=same_day_date,
        allowed_same_day_games=allowed_same_day_games,
        include_same_day_finals=include_same_day_finals,
        fallback_weights=fallback_weights,
        fallback_scoring_provenance=fallback_scoring_provenance,
        ablations=ablations, schedule_info=schedule_info,
        manifest_identity=manifest_identity)


def events_for_origin(evidence, player_id):
    return list((evidence.get("roleEvents") or {}).get(str(player_id), []))


def _is_team_id(value, evidence):
    if value is None:
        return False
    text = str(value)
    domain = evidence.get("teamDomain") or ()
    if text in domain:
        return True
    if text in (evidence.get("teamIdByAbbr") or {}).values():
        return True
    for teams in (evidence.get("teamsByGame") or {}).values():
        if text in teams:
            return True
    return False


def resolve_team_id(evidence, value):
    """Resolve a team abbreviation/ID to the representation used by evidence.

    Histories/team rows may use numeric NBA IDs in production stores while
    bounded fixtures use abbreviations (or vice versa).  Prefer a value in
    the evidence's observed team domain so profile/context comparisons match.
    """
    if value is None:
        return None
    text = str(value)
    domain = set(str(item) for item in (evidence.get("teamDomain") or ()))
    if text in domain:
        return text
    mapping = evidence.get("teamIdByAbbr") or {}
    if text in mapping:
        mapped = str(mapping[text])
        if not domain or mapped in domain:
            return mapped
    reverse = evidence.get("teamAbbrById") or {}
    if text in reverse:
        mapped = str(reverse[text])
        if not domain or mapped in domain:
            return mapped
    return text



# ---------------------------------------------------------------------------
# Origin-only roster/team/opponent identity resolution (A12a)

def _origin_team_aliases(evidence):
    """Build canonical team aliases targeting the evidence team domain.

    ``teamIdByAbbr`` and ``teamAbbrById`` are directional maps in evidence;
    combining them naively in one dictionary can create cycles.  This helper
    resolves every known alias to one representation, preferring teams that
    actually appear in ``teamDomain`` (numeric IDs in production stores,
    abbreviations in some bounded fixtures).
    """
    domain = {str(item) for item in (evidence.get("teamDomain") or ())
              if item is not None}
    pairs = []

    def add_pair(left, right):
        if left is None or right is None:
            return
        a, b = str(left).strip(), str(right).strip()
        if not a or not b:
            return
        if a.isdigit() and not b.isdigit():
            pairs.append((b.upper(), a))
        elif b.isdigit() and not a.isdigit():
            pairs.append((a.upper(), b))
        else:
            pairs.append((a, b))

    abbr_to_id = evidence.get("teamIdByAbbr") or {}
    id_to_abbr = evidence.get("teamAbbrById") or {}
    for key, value in abbr_to_id.items():
        add_pair(key, value)
    for key, value in id_to_abbr.items():
        add_pair(key, value)
    schedule = evidence.get("schedule")
    if isinstance(schedule, dict) and isinstance(schedule.get("teams"), dict):
        for key, value in schedule["teams"].items():
            add_pair(key, value)

    aliases = {}

    def canonical_for(abbr, tid):
        # Prefer the numeric NBA team ID when it is usable in the evidence
        # domain (production stores and the canonical fixture both use numeric
        # team IDs in histories/team rows), otherwise the domain abbreviation.
        if tid.isdigit():
            if not domain or tid in domain or abbr not in domain:
                return tid
        if abbr in domain:
            return abbr
        if tid in domain:
            return tid
        return tid if tid.isdigit() else abbr.upper()

    for abbr, tid in pairs:
        canonical = canonical_for(abbr, tid)
        aliases[canonical] = canonical
        if not abbr.isdigit():
            aliases[abbr] = canonical
            aliases[abbr.upper()] = canonical
            aliases[abbr.lower()] = canonical
            aliases[abbr.capitalize()] = canonical
        aliases[tid] = canonical
    for token in domain:
        aliases.setdefault(token, token)
        if not token.isdigit():
            aliases.setdefault(token.upper(), token)
            aliases.setdefault(token.lower(), token)
            aliases.setdefault(token.capitalize(), token)
    return aliases


def _extract_team_token(value):
    if isinstance(value, dict):
        for key in ("teamId", "nbaTeamId", "id", "teamTricode", "abbreviation",
                    "tricode", "team"):
            if value.get(key) is not None:
                return value[key]
        return None
    return value


def _canonical_origin_team(evidence, value, aliases=None):
    token = _extract_team_token(value)
    if token is None:
        return None
    text = str(token).strip()
    if not text:
        return None
    aliases = aliases if aliases is not None else _origin_team_aliases(evidence)
    if text in aliases:
        return aliases[text]
    for variant in (text.upper(), text.lower(), text.capitalize()):
        if variant in aliases:
            return aliases[variant]
    return text


def _origin_team_abbr(evidence, team):
    if team is None:
        return None
    text = str(team)
    reverse = evidence.get("teamAbbrById") or {}
    if text in reverse:
        return str(reverse[text])
    mapping = evidence.get("teamIdByAbbr") or {}
    for abbr, team_id in mapping.items():
        if str(team_id) == text and not str(abbr).isdigit():
            return str(abbr)
    if not text.isdigit():
        return text
    return None


def _parse_optional_origin_timestamp(value):
    if value is None or value == "":
        return None, True
    try:
        return parse_timestamp(value), False
    except (TypeError, ValueError):
        return None, True


def resolve_origin_schedule(evidence):
    """Return the origin schedule authority and normalized schedule metadata.

    Only a schedule revision/snapshot that was known by the origin is
    authoritative for forecast matchup fields.  A legacy saved schedule whose
    fetch time is unknown or after the origin is reported as an approximation
    and never contributes opponent/home/away/tipoff values.
    """
    evidence = evidence if isinstance(evidence, dict) else {}
    schedule = evidence.get("schedule")
    source_meta = ((evidence.get("sources") or {}).get("schedule")
                   if isinstance(evidence.get("sources"), dict) else None) or {}
    origin_raw = evidence.get("origin") or evidence.get("informationCutoff")
    origin_dt = None
    if origin_raw is not None:
        try:
            origin_dt = parse_timestamp(origin_raw)
        except (TypeError, ValueError):
            origin_dt = None
    result = {
        "authoritative": False,
        "available": False,
        "source": None,
        "knownFrom": None,
        "revisionId": None,
        "strictProspective": False,
        "approximations": [],
        "games": [],
        "reason": "SCHEDULE_EVIDENCE_NOT_INCLUDED",
        "evidenceReason": None,
    }
    if not isinstance(schedule, dict):
        reason = source_meta.get("reason")
        result.update({
            "source": source_meta.get("source"),
            "knownFrom": source_meta.get("knownFrom"),
            "strictProspective": bool(source_meta.get("strictPointInTime")),
            "approximations": list(source_meta.get("approximations") or []),
            "reason": "SCHEDULE_UNAVAILABLE_AT_ORIGIN",
            "evidenceReason": reason or (
                "SCHEDULE_EVIDENCE_NOT_INCLUDED" if source_meta else None),
        })
        return result
    approximations = [str(item) for item in (schedule.get("approximations") or ())
                      if item is not None]
    known_raw = schedule.get("knownFrom")
    parsed_known, known_parse_error = _parse_optional_origin_timestamp(known_raw)
    source = schedule.get("source")
    revision_id = schedule.get("revisionId")
    strict = bool(schedule.get("strictProspective"))
    result.update({
        "available": bool(schedule.get("available")),
        "source": source,
        "knownFrom": known_raw,
        "revisionId": revision_id,
        "strictProspective": strict,
        "approximations": approximations,
    })
    if not schedule.get("available"):
        result.update({
            "reason": "SCHEDULE_UNAVAILABLE_AT_ORIGIN",
            "evidenceReason": schedule.get("reason") or "SCHEDULE_UNAVAILABLE",
        })
        return result
    # Any approximation label attached to the schedule payload means it is not
    # an authoritative origin-known schedule vintage.  Classification keeps
    # after-origin, unparseable and unknown-fetch cases distinct for coverage.
    if approximations:
        after_origin = any("AFTER_ORIGIN" in label.upper() for label in approximations)
        unparseable = any("UNPARSEABLE" in label.upper() for label in approximations)
        unknown = any("UNKNOWN" in label.upper() for label in approximations)
        if after_origin:
            reason = "SCHEDULE_AFTER_ORIGIN_PROVISIONAL"
        elif unparseable:
            reason = "SCHEDULE_KNOWNFROM_UNPARSEABLE"
        elif unknown:
            reason = "SCHEDULE_PROVISIONAL_NOT_AUTHORITATIVE"
        else:
            reason = "SCHEDULE_PROVISIONAL_NOT_AUTHORITATIVE"
        result.update({"reason": reason, "evidenceReason": approximations[0]})
        return result
    if strict:
        if known_raw is None or str(known_raw).strip() == "":
            result.update({
                "reason": "SCHEDULE_PROVISIONAL_NOT_AUTHORITATIVE",
                "evidenceReason": "SCHEDULE_KNOWNFROM_UNKNOWN",
            })
            return result
        if known_parse_error or parsed_known is None:
            result.update({
                "reason": "SCHEDULE_KNOWNFROM_UNPARSEABLE",
                "evidenceReason": "SCHEDULE_KNOWNFROM_UNPARSEABLE",
            })
            return result
        if origin_dt is None:
            result.update({
                "reason": "ORIGIN_TIMESTAMP_UNAVAILABLE",
                "evidenceReason": "ORIGIN_TIMESTAMP_UNAVAILABLE",
            })
            return result
        if parsed_known > origin_dt:
            result.update({
                "reason": "SCHEDULE_AFTER_ORIGIN_PROVISIONAL",
                "evidenceReason": "SCHEDULE_FETCHED_AFTER_ORIGIN",
            })
            return result
        result.update({
            "authoritative": True,
            "games": list(schedule.get("games") or []),
            "reason": None,
            "evidenceReason": None,
        })
        return result
    # Non-strict schedules are never authoritative, even when knownFrom looks
    # plausible; callers may still inspect the evidence approximation label.
    if known_raw is None or str(known_raw).strip() == "":
        normalized = "SCHEDULE_PROVISIONAL_NOT_AUTHORITATIVE"
        evidence_reason = "SCHEDULE_KNOWNFROM_UNKNOWN"
    elif known_parse_error or parsed_known is None:
        normalized = "SCHEDULE_KNOWNFROM_UNPARSEABLE"
        evidence_reason = "SCHEDULE_KNOWNFROM_UNPARSEABLE"
    elif origin_dt is None:
        normalized = "ORIGIN_TIMESTAMP_UNAVAILABLE"
        evidence_reason = "ORIGIN_TIMESTAMP_UNAVAILABLE"
    elif parsed_known > origin_dt:
        normalized = "SCHEDULE_AFTER_ORIGIN_PROVISIONAL"
        evidence_reason = "SCHEDULE_FETCHED_AFTER_ORIGIN"
    else:
        normalized = "SCHEDULE_PROVISIONAL_NOT_AUTHORITATIVE"
        evidence_reason = "SCHEDULE_NOT_STRICT_PROSPECTIVE"
    result.update({"reason": normalized, "evidenceReason": evidence_reason})
    return result


def resolve_origin_membership(evidence, *, player_id, target_date):
    """Resolve origin-known team membership for one player and target date.

    Membership comes only from the origin teammate history/team spells,
    dated transactions known by the origin, and the origin roster snapshot.
    A conflicting roster snapshot without a reconciling dated transaction or
    later observed team spell is reported as ``ORIGIN_ROSTER_AMBIGUOUS``.
    """
    evidence = evidence if isinstance(evidence, dict) else {}
    pid = str(player_id)
    day = _date(target_date).isoformat()
    origin_iso = iso_timestamp(evidence.get("origin") or evidence.get("informationCutoff"))
    origin_dt = parse_timestamp(origin_iso)
    aliases = _origin_team_aliases(evidence)
    person = (evidence.get("peopleAtOrigin") or {}).get(pid)
    if not isinstance(person, dict):
        person = None
    snapshot_token = None
    if isinstance(person, dict):
        snapshot_token = (person.get("nbaTeamId") or person.get("teamId")
                          or person.get("team"))
    snapshot_team = _canonical_origin_team(evidence, snapshot_token, aliases)
    identity_meta = ((evidence.get("sources") or {}).get("identity")
                     if isinstance(evidence.get("sources"), dict) else None) or {}
    snapshot_issued_raw = identity_meta.get("snapshotIssuedAt")
    snapshot_issued_dt, _ = _parse_optional_origin_timestamp(snapshot_issued_raw)

    rows = []
    for raw in (evidence.get("histories") or {}).get(pid, ()) or ():
        if not isinstance(raw, dict):
            continue
        if str(raw.get("date", ""))[:10] >= day:
            continue
        known_raw = (raw.get("known_from") or raw.get("knownFrom")
                     or raw.get("_known_from"))
        if known_raw:
            try:
                if parse_timestamp(known_raw) > origin_dt:
                    continue
            except (TypeError, ValueError):
                continue
        rows.append(dict(raw))
    events = []
    for raw_event in (evidence.get("roleEvents") or {}).get(pid, ()) or ():
        if not isinstance(raw_event, dict):
            continue
        if not role_event_store.event_is_available(raw_event, origin_dt):
            continue
        events.append(dict(raw_event))
    spells, normalized_rows, trade_events, meta = (
        player_schedule_model.derive_team_spells(
            pid, person, rows, events, {"teamAliases": aliases}, as_of=origin_iso))
    covering = [spell for spell in spells
                if spell.get("verified")
                and player_schedule_model._spell_covers(spell, day)]
    verified_teams = list(dict.fromkeys(str(spell.get("teamId")) for spell in covering
                                        if spell.get("teamId") is not None))
    result = {
        "team": None,
        "teamAbbr": None,
        "teamSource": None,
        "teamBasis": None,
        "membershipStatus": "unavailable",
        "membershipVerified": False,
        "teamAvailability": "unavailable",
        "rosterTeamAtOrigin": snapshot_team,
        "rosterSnapshotIssuedAt": snapshot_issued_raw,
        "reasons": [],
        "provenance": {
            "basis": None,
            "spells": spells,
            "tradeEvents": trade_events,
            "normalizedRowCount": len(normalized_rows),
            "snapshotIssuedAt": snapshot_issued_raw,
            "lastPlayedTeam": meta.get("lastPlayedTeam"),
            "snapshotTeam": meta.get("snapshotTeam"),
            "proxyTeam": meta.get("proxyTeam"),
            "proxyBasis": meta.get("proxyBasis"),
        },
    }
    if len(verified_teams) > 1:
        result.update({
            "membershipStatus": "ambiguous",
            "reasons": ["ORIGIN_ROSTER_AMBIGUOUS"],
            "provenance": {**result["provenance"],
                           "conflictTeams": verified_teams},
        })
        return result
    if verified_teams:
        team = verified_teams[0]
        # Prefer a documented-trade covering spell, then observed spells.
        priorities = {"documented_trade": 0, "observed_team_rows": 1}
        matching = [spell for spell in covering
                    if str(spell.get("teamId")) == team]
        matching.sort(key=lambda spell: priorities.get(spell.get("basis"), 2))
        spell = matching[0]
        basis = spell.get("basis")
        trade_match = any(
            str(trade.get("toTeam")) == team
            and str(trade.get("effectiveDate") or "")[:10] <= day
            for trade in trade_events)
        if basis == "documented_trade" and trade_match:
            source = "origin_trade_event"
        else:
            source = "origin_history"
        # Reconcile an older roster snapshot only when a known trade or later
        # observed team spell explains the change.  Otherwise the two
        # origin-known roster sources conflict.
        if snapshot_team is not None and str(snapshot_team) != str(team):
            # Reconcile only when the snapshot is strictly older than the
            # transition that explains the difference.  A snapshot issued on
            # the same calendar day as a spell start/trade could have been
            # fetched before or after the transaction and is ambiguous.
            reconciled = False
            spell_start = spell.get("from")
            if snapshot_issued_dt is not None and spell_start:
                if snapshot_issued_dt.date().isoformat() < str(spell_start)[:10]:
                    reconciled = True
            if not reconciled:
                for trade in trade_events:
                    if str(trade.get("toTeam")) != str(team):
                        continue
                    if str(trade.get("effectiveDate") or "")[:10] > day:
                        continue
                    if snapshot_issued_dt is None:
                        continue
                    if (snapshot_issued_dt.date().isoformat()
                            < str(trade.get("effectiveDate"))[:10]):
                        reconciled = True
                        break
            if not reconciled:
                result.update({
                    "membershipStatus": "ambiguous",
                    "reasons": ["ORIGIN_ROSTER_AMBIGUOUS"],
                    "provenance": {**result["provenance"],
                                   "conflictTeams": [snapshot_team, team],
                                   "conflictReason": "roster_snapshot_vs_team_spell"},
                })
                return result
        result.update({
            "team": team,
            "teamAbbr": _origin_team_abbr(evidence, team),
            "teamSource": source,
            "teamBasis": basis,
            "membershipStatus": "verified",
            "membershipVerified": True,
            "teamAvailability": "available",
            "provenance": {**result["provenance"], "selectedSpell": spell,
                           "tradeMatched": trade_match},
        })
        return result
    # No verified covering spell: a snapshot or last-played proxy is retained
    # explicitly as provisional, never as an observed team spell.
    proxies = [spell for spell in spells
               if not spell.get("verified")
               and player_schedule_model._spell_covers(spell, day)]
    proxy_team = None
    for spell in proxies:
        if spell.get("teamId") is not None:
            proxy_team = str(spell.get("teamId"))
            proxy_basis = spell.get("basis")
            break
    else:
        proxy_basis = None
    if proxy_team is None:
        result["reasons"] = ["TEAM_UNAVAILABLE"]
        return result
    if snapshot_team is not None and str(snapshot_team) == str(proxy_team):
        source = "origin_roster"
    elif proxy_basis == "snapshot_team_proxy":
        source = "origin_roster"
    else:
        source = "origin_last_appearance_proxy"
    result.update({
        "team": proxy_team,
        "teamAbbr": _origin_team_abbr(evidence, proxy_team),
        "teamSource": source,
        "teamBasis": proxy_basis,
        "membershipStatus": "provisional",
        "membershipVerified": False,
        "teamAvailability": "provisional",
        "reasons": ["ORIGIN_ROSTER_PROVISIONAL"],
        "provenance": {**result["provenance"], "selectedProxyBasis": proxy_basis},
    })
    return result


def _schedule_game_side(game, side, evidence, aliases):
    candidates = []
    for key in (f"{side}TeamId", f"{side}_team_id", f"{side}Team",
                side, f"{side}Tricode", f"{side}Abbreviation"):
        if isinstance(game, dict) and game.get(key) is not None:
            candidates.append(game.get(key))
    for candidate in candidates:
        team = _canonical_origin_team(evidence, candidate, aliases)
        if team is not None:
            return team
    return None


def resolve_origin_matchup(evidence, *, team, game_id, target_date=None,
                           schedule=None, aliases=None):
    """Resolve an origin-scheduled opponent/home-away/tipoff for a team.

    Only an authoritative origin-known schedule contributes values.  When the
    origin team is absent from the scheduled game, or the game is not present
    at the origin, matchup fields remain unavailable with explicit reasons.
    """
    evidence = evidence if isinstance(evidence, dict) else {}
    aliases = aliases if aliases is not None else _origin_team_aliases(evidence)
    schedule = schedule if schedule is not None else resolve_origin_schedule(evidence)
    result = {
        "opponent": None,
        "opponentAbbr": None,
        "opponentSource": None,
        "homeAway": None,
        "homeAwaySource": "unavailable",
        "scheduledTipoff": None,
        "scheduleSource": schedule.get("source"),
        "scheduleKnownFrom": schedule.get("knownFrom"),
        "scheduleRevisionId": schedule.get("revisionId"),
        "scheduleStrictProspective": bool(schedule.get("strictProspective")),
        "scheduleAuthoritative": bool(schedule.get("authoritative")),
        "scheduleReason": schedule.get("reason"),
        "scheduleEvidenceReason": schedule.get("evidenceReason"),
        "scheduleApproximations": list(schedule.get("approximations") or []),
        "scheduleGameFound": False,
        "scheduleGame": None,
        "confirmed": False,
        "matchupStatus": "unavailable",
        "reasons": [],
    }
    if not schedule.get("authoritative"):
        reason = schedule.get("reason") or "SCHEDULE_UNAVAILABLE_AT_ORIGIN"
        result["reasons"] = [reason]
        return result
    game = None
    for candidate in schedule.get("games") or ():
        if not isinstance(candidate, dict):
            continue
        candidate_id = candidate.get("id", candidate.get("gameId",
                                                           candidate.get("game_id")))
        if candidate_id is not None and str(candidate_id) == str(game_id):
            game = candidate
            break
    if game is None:
        result["reasons"] = ["NO_SCHEDULED_GAME_AT_ORIGIN"]
        return result
    result["scheduleGameFound"] = True
    result["scheduleGame"] = dict(game)
    home = _schedule_game_side(game, "home", evidence, aliases)
    away = _schedule_game_side(game, "away", evidence, aliases)
    if home is None or away is None or str(home) == str(away):
        result["reasons"] = ["SCHEDULED_MATCHUP_UNRESOLVED"]
        return result
    if team is None:
        result["reasons"] = ["TEAM_UNAVAILABLE"]
        return result
    canonical_team = _canonical_origin_team(evidence, team, aliases)
    if str(canonical_team) == str(home):
        opponent = away
        home_away = 1.0
    elif str(canonical_team) == str(away):
        opponent = home
        home_away = 0.0
    else:
        result["reasons"] = ["ORIGIN_TEAM_ABSENT_FROM_SCHEDULED_MATCHUP"]
        return result
    tipoff = (game.get("effectiveTipoff") or game.get("tipoff")
              or game.get("verifiedTipoff") or game.get("scheduledTipoff"))
    if tipoff is not None:
        # Origin identity emits canonical UTC timestamps independent of the
        # saved schedule spelling (``Z`` vs ``+00:00``).
        try:
            result["scheduledTipoff"] = parse_timestamp(tipoff).isoformat()
        except (TypeError, ValueError):
            result["scheduledTipoff"] = str(tipoff)
    result.update({
        "opponent": opponent,
        "opponentAbbr": _origin_team_abbr(evidence, opponent),
        "opponentSource": "origin_schedule",
        "homeAway": home_away,
        "homeAwaySource": "origin_schedule",
        "confirmed": True,
        "matchupStatus": "confirmed",
    })
    return result


def resolve_origin_identity(evidence, *, player_id, game_id, target_date):
    """Resolve a pregame target's team, opponent and schedule context.

    Only origin-known evidence is read; target outcome team/opponent, minutes,
    status, starter designation and box rows are not accepted by this API.
    The returned mapping is JSON-compatible and carries explicit provenance,
    availability status and reason codes for membership and schedule sources.
    """
    if not isinstance(evidence, dict):
        raise ValueError("evidence must be a mapping")
    pid = str(player_id)
    gid = str(game_id)
    day = _date(target_date).isoformat()
    origin_raw = evidence.get("origin") or evidence.get("informationCutoff")
    if origin_raw is None:
        raise ValueError("evidence origin is required")
    origin_iso = iso_timestamp(origin_raw)
    aliases = _origin_team_aliases(evidence)
    membership = resolve_origin_membership(
        evidence, player_id=pid, target_date=day)
    team = membership.get("team")
    schedule = resolve_origin_schedule(evidence)
    matchup = resolve_origin_matchup(
        evidence, team=team, game_id=gid, target_date=day,
        schedule=schedule, aliases=aliases)
    reasons = list(dict.fromkeys(
        list(membership.get("reasons") or []) + list(matchup.get("reasons") or [])))
    provisional = []
    if membership.get("membershipStatus") == "provisional":
        provisional.append("ORIGIN_ROSTER_PROVISIONAL")
    if not matchup.get("scheduleAuthoritative"):
        provisional.append(matchup.get("scheduleReason")
                           or "SCHEDULE_PROVISIONAL_NOT_AUTHORITATIVE")
    identity = {
        "version": ORIGIN_IDENTITY_VERSION,
        "playerId": pid,
        "gameId": gid,
        "targetDate": day,
        "origin": origin_iso,
        "team": team,
        "teamAbbr": membership.get("teamAbbr"),
        "teamSource": membership.get("teamSource"),
        "teamBasis": membership.get("teamBasis"),
        "membershipStatus": membership.get("membershipStatus"),
        "membershipVerified": bool(membership.get("membershipVerified")),
        "teamAvailability": membership.get("teamAvailability"),
        "rosterTeamAtOrigin": membership.get("rosterTeamAtOrigin"),
        "rosterSnapshotIssuedAt": membership.get("rosterSnapshotIssuedAt"),
        "teamProvenance": membership.get("provenance") or {},
        "opponent": matchup.get("opponent"),
        "opponentAbbr": matchup.get("opponentAbbr"),
        "opponentSource": matchup.get("opponentSource"),
        "homeAway": matchup.get("homeAway"),
        "homeAwaySource": matchup.get("homeAwaySource"),
        "scheduledTipoff": matchup.get("scheduledTipoff"),
        "scheduleSource": matchup.get("scheduleSource"),
        "scheduleKnownFrom": matchup.get("scheduleKnownFrom"),
        "scheduleRevisionId": matchup.get("scheduleRevisionId"),
        "scheduleStrictProspective": bool(matchup.get("scheduleStrictProspective")),
        "scheduleAuthoritative": bool(matchup.get("scheduleAuthoritative")),
        "scheduleReason": matchup.get("scheduleReason"),
        "scheduleEvidenceReason": matchup.get("scheduleEvidenceReason"),
        "scheduleApproximations": list(matchup.get("scheduleApproximations") or []),
        "scheduleGameFound": bool(matchup.get("scheduleGameFound")),
        "scheduleGame": matchup.get("scheduleGame"),
        "confirmed": bool(matchup.get("confirmed")),
        "teamConfirmedBySchedule": bool(matchup.get("confirmed")),
        "matchupStatus": matchup.get("matchupStatus") or "unavailable",
        "reasons": reasons,
        "provisional": list(dict.fromkeys(provisional)),
        "provenance": {
            "identityVersion": ORIGIN_IDENTITY_VERSION,
            "membership": membership.get("provenance") or {},
            "schedule": {
                "authoritative": bool(schedule.get("authoritative")),
                "source": schedule.get("source"),
                "knownFrom": schedule.get("knownFrom"),
                "revisionId": schedule.get("revisionId"),
                "strictProspective": bool(schedule.get("strictProspective")),
                "reason": schedule.get("reason"),
                "evidenceReason": schedule.get("evidenceReason"),
                "approximations": list(schedule.get("approximations") or []),
                "gameFound": bool(matchup.get("scheduleGameFound")),
            },
        },
    }
    return identity


def forecast_game_from_identity(identity, *, game_id=None, target_date=None,
                                week=None):
    """Build a forecast game mapping from origin identity fields only.

    Home/away sides and tipoff are populated only when the origin resolver
    confirmed the scheduled matchup.  When membership or the scheduled matchup
    is unavailable/provisional, those fields stay ``None`` rather than being
    filled from a target outcome row, a raw schedule payload or a midnight
    approximation.
    """
    identity = identity if isinstance(identity, dict) else {}
    team = identity.get("team")
    opponent = identity.get("opponent")
    home_away = identity.get("homeAway")
    home = away = None
    confirmed = bool(identity.get("confirmed"))
    if (confirmed and team is not None and opponent is not None
            and home_away in (0, 1, 0.0, 1.0)):
        if float(home_away) >= 0.5:
            home, away = team, opponent
        else:
            home, away = opponent, team
    if week is None and confirmed and identity.get("scheduleAuthoritative"):
        schedule_game = identity.get("scheduleGame")
        if isinstance(schedule_game, dict):
            week = schedule_game.get("week")
    week_value = (int(week) if isinstance(week, int)
                  or (isinstance(week, str) and week.isdigit()) else 0)
    gid = str(game_id if game_id is not None else identity.get("gameId") or "")
    day = str(target_date if target_date is not None
              else identity.get("targetDate") or "")[:10]
    authoritative = bool(identity.get("scheduleAuthoritative"))
    return {
        "id": gid,
        "gameId": gid,
        "week": week_value,
        "date": day,
        "home": home,
        "away": away,
        "tipoff": identity.get("scheduledTipoff") if confirmed else None,
        "homeAway": home_away if confirmed else None,
        "weekAssignmentSource": ("origin_schedule_authoritative" if authoritative
                                 else "origin_schedule_unavailable"),
        "weekAssignmentVerified": bool(authoritative and confirmed),
        "identityVersion": identity.get("version"),
        "scheduleSource": identity.get("scheduleSource"),
        "opponentSource": identity.get("opponentSource"),
    }


def forecast_player_from_identity(identity, player_id):
    """Build the forecast player mapping from origin identity only."""
    identity = identity if isinstance(identity, dict) else {}
    player = {"id": str(player_id)}
    team = identity.get("team")
    if team is not None:
        player["team"] = team
        player["nbaTeamId"] = team
    return player


# ---------------------------------------------------------------------------
# D13 — production forecast cache identity bound to origin and consumed state

PRODUCTION_FORECAST_CACHE_VERSION = "d13-production-forecast-cache-1"
PRODUCTION_FORECAST_CACHE_CONTRACT_VERSION = "d13-production-forecast-cache-1"

# Team histories are immutable per origin snapshot and are reused across many
# production_forecast calls (players and games).  The bounded memo keeps the
# C11 consumed-team-row digest reusable within an origin without hashing the
# whole league history on every forecast call; strong references prevent any
# object-id reuse aliasing.
_TEAM_ROWS_IDENTITY_CACHE = {}
_TEAM_ROWS_IDENTITY_CACHE_LIMIT = 16


def _forecast_team_rows_identity(team_history):
    if team_history is None:
        return consumed_team_rows_identity(team_history)
    cache_key = id(team_history)
    cached = _TEAM_ROWS_IDENTITY_CACHE.get(cache_key)
    if cached is not None and cached[0] is team_history:
        return cached[1]
    result = consumed_team_rows_identity(team_history)
    _TEAM_ROWS_IDENTITY_CACHE[cache_key] = (team_history, result)
    while len(_TEAM_ROWS_IDENTITY_CACHE) > _TEAM_ROWS_IDENTITY_CACHE_LIMIT:
        _TEAM_ROWS_IDENTITY_CACHE.pop(next(iter(_TEAM_ROWS_IDENTITY_CACHE)))
    return result


def production_forecast_scope_identity(evidence):
    """Canonical origin/mode/scoring/scope identity for forecast caches."""
    evidence = evidence if isinstance(evidence, dict) else {}
    raw_origin = evidence.get("origin")
    try:
        canonical = canonical_origin(raw_origin)
    except Exception:
        canonical = str(raw_origin) if raw_origin is not None else None
    raw_cutoff = evidence.get("informationCutoff")
    if raw_cutoff is None:
        cutoff = canonical
    else:
        try:
            cutoff = canonical_origin(raw_cutoff)
        except Exception:
            cutoff = str(raw_cutoff)
    scope = evidence.get("evidenceScope")
    scope_material = _to_builtin(scope) if isinstance(scope, dict) else {}
    scoring = evidence.get("scoring")
    try:
        weights = {str(key): float(value)
                   for key, value in (scoring or {}).items()}
    except Exception:
        weights = _to_builtin(scoring or {})
    evidence_ablations = sorted(
        {str(item) for item in (evidence.get("ablations") or ())})
    known_bound = evidence.get("knownDateBound")
    if hasattr(known_bound, "isoformat"):
        known_bound = known_bound.isoformat()
    else:
        known_bound = _to_builtin(known_bound)
    scope_fields = {
        "contractVersion": scope_material.get("contractVersion"),
        "requestedLeague": scope_material.get("requestedLeague"),
        "requestedSeason": scope_material.get("requestedSeason"),
        "requestedRoster": scope_material.get("requestedRoster"),
        "leagueId": scope_material.get("leagueId"),
        "season": scope_material.get("season"),
        "rosterId": scope_material.get("rosterId"),
    }
    material = {
        "cacheVersion": PRODUCTION_FORECAST_CACHE_CONTRACT_VERSION,
        "origin": canonical,
        "informationCutoff": cutoff,
        "knownDateBound": known_bound,
        "policy": evidence.get("policy"),
        "modelVersion": evidence.get("modelVersion") or VERSION,
        "scoringVersion": evidence.get("scoringVersion"),
        "scoringWeightsDigest": canonical_json_sha256(weights),
        "scopeDigest": canonical_json_sha256(scope_material),
        "scope": scope_fields,
        "evidenceAblations": evidence_ablations,
    }
    return {
        **material,
        "identityDigest": canonical_json_sha256(material),
    }


def _forecast_role_evidence_identity(evidence, player_id):
    role_events = list((evidence.get("roleEvents") or {}).get(str(player_id), []) or ())
    sources = evidence.get("sources")
    role_source = sources.get("roleEvents") if isinstance(sources, dict) else None
    role_provenance = role_source if isinstance(role_source, dict) else None
    return consumed_role_events_identity(
        {str(player_id): role_events}, role_provenance)


def forecast_profile_cache_identity(
        evidence, *, player_id, target_day, profile_team, display_team,
        player_team, source_rows, include_role, role_ablated,
        role_cutoff_date=None, role_mode=None, scope_identity=None):
    """Identity for a cached production profile/role-context entry."""
    scope_identity = scope_identity or production_forecast_scope_identity(evidence)
    hmm = evidence.get("hmm")
    role_consumed = bool(role_mode == "active" and hmm is not None)
    if role_mode == "active":
        if role_cutoff_date is None:
            normalized_role_cutoff = target_day.isoformat()
        else:
            try:
                normalized_role_cutoff = _date(role_cutoff_date).isoformat()
            except Exception:
                normalized_role_cutoff = str(role_cutoff_date)
    else:
        normalized_role_cutoff = None
    if role_consumed:
        role_identity = _forecast_role_evidence_identity(evidence, player_id)
        pace_identity = consumed_pace_identity(evidence.get("paceByGame") or {})
        hmm_digest = canonical_json_sha256(hmm)
    else:
        role_identity = None
        pace_identity = None
        hmm_digest = None
    source_rows = source_rows if isinstance(source_rows, dict) else {}
    material = {
        "cacheVersion": PRODUCTION_FORECAST_CACHE_CONTRACT_VERSION,
        "cacheKind": "profile",
        "origin": scope_identity.get("origin"),
        "informationCutoff": scope_identity.get("informationCutoff"),
        "knownDateBound": scope_identity.get("knownDateBound"),
        "policy": scope_identity.get("policy"),
        "modelVersion": scope_identity.get("modelVersion"),
        "scoringVersion": scope_identity.get("scoringVersion"),
        "scoringWeightsDigest": scope_identity.get("scoringWeightsDigest"),
        "scopeDigest": scope_identity.get("scopeDigest"),
        "evidenceAblations": scope_identity.get("evidenceAblations"),
        "playerId": str(player_id),
        "targetDate": target_day.isoformat(),
        "profileTeam": str(profile_team),
        "displayTeam": str(display_team or ""),
        "playerTeam": str(player_team or ""),
        "includeRole": bool(include_role),
        "roleAblated": bool(role_ablated),
        "roleMode": role_mode,
        "roleCutoffDate": normalized_role_cutoff,
        "sourceRowsDigest": source_rows.get("digest"),
        "sourceRowsContract": source_rows.get("contractVersion"),
        "sourceRowsCount": source_rows.get("rowCount"),
        "roleConsumed": role_consumed,
        "hmmDigest": hmm_digest,
        "roleEventsDigest": (role_identity or {}).get("digest"),
        "roleEventsProvenanceDigest": (role_identity or {}).get("provenanceDigest"),
        "roleEventsSelectedVersionDigest": (
            (role_identity or {}).get("selectedEventVersionDigest")),
        "paceDigest": (pace_identity or {}).get("digest"),
    }
    return {
        "cacheVersion": PRODUCTION_FORECAST_CACHE_CONTRACT_VERSION,
        "cacheKind": "profile",
        "cacheKey": canonical_json_sha256(material),
        "origin": material["origin"],
        "informationCutoff": material["informationCutoff"],
        "scopeDigest": material["scopeDigest"],
        "scoringWeightsDigest": material["scoringWeightsDigest"],
        "sourceRowsDigest": material["sourceRowsDigest"],
        "roleEventsDigest": material["roleEventsDigest"],
        "hmmDigest": material["hmmDigest"],
        "paceDigest": material["paceDigest"],
        "roleMode": role_mode,
        "roleCutoffDate": normalized_role_cutoff,
        "material": material,
    }


def forecast_context_cache_identity(
        evidence, *, profile_team, opponent_team, cutoff_day,
        team_identity=None, scope_identity=None):
    """Identity for a cached origin team match-up context entry."""
    scope_identity = scope_identity or production_forecast_scope_identity(evidence)
    if team_identity is None:
        team_identity = _forecast_team_rows_identity(evidence.get("teamHistory"))
    team_identity = team_identity if isinstance(team_identity, dict) else {}
    material = {
        "cacheVersion": PRODUCTION_FORECAST_CACHE_CONTRACT_VERSION,
        "cacheKind": "context",
        "origin": scope_identity.get("origin"),
        "informationCutoff": scope_identity.get("informationCutoff"),
        "knownDateBound": scope_identity.get("knownDateBound"),
        "policy": scope_identity.get("policy"),
        "modelVersion": scope_identity.get("modelVersion"),
        "scoringVersion": scope_identity.get("scoringVersion"),
        "scoringWeightsDigest": scope_identity.get("scoringWeightsDigest"),
        "scopeDigest": scope_identity.get("scopeDigest"),
        "evidenceAblations": scope_identity.get("evidenceAblations"),
        "profileTeam": str(profile_team),
        "opponentTeam": str(opponent_team),
        "cutoffDay": str(cutoff_day),
        "teamRowsDigest": team_identity.get("digest"),
        "teamRowsContract": team_identity.get("contractVersion"),
        "teamRowsCount": team_identity.get("rowCount"),
    }
    return {
        "cacheVersion": PRODUCTION_FORECAST_CACHE_CONTRACT_VERSION,
        "cacheKind": "context",
        "cacheKey": canonical_json_sha256(material),
        "origin": material["origin"],
        "informationCutoff": material["informationCutoff"],
        "scopeDigest": material["scopeDigest"],
        "scoringWeightsDigest": material["scoringWeightsDigest"],
        "teamRowsDigest": material["teamRowsDigest"],
        "material": material,
    }


def forecast_closing_cache_identity(
        evidence, *, home_id, away_id, target_day,
        team_identity=None, scope_identity=None):
    """Identity for a cached origin closing-probability entry."""
    scope_identity = scope_identity or production_forecast_scope_identity(evidence)
    if team_identity is None:
        team_identity = _forecast_team_rows_identity(evidence.get("teamHistory"))
    team_identity = team_identity if isinstance(team_identity, dict) else {}
    closing_model_payload = evidence.get("closing")
    closing_digest = (canonical_json_sha256(closing_model_payload)
                      if closing_model_payload is not None else None)
    material = {
        "cacheVersion": PRODUCTION_FORECAST_CACHE_CONTRACT_VERSION,
        "cacheKind": "closing",
        "origin": scope_identity.get("origin"),
        "informationCutoff": scope_identity.get("informationCutoff"),
        "knownDateBound": scope_identity.get("knownDateBound"),
        "policy": scope_identity.get("policy"),
        "modelVersion": scope_identity.get("modelVersion"),
        "scoringVersion": scope_identity.get("scoringVersion"),
        "scoringWeightsDigest": scope_identity.get("scoringWeightsDigest"),
        "scopeDigest": scope_identity.get("scopeDigest"),
        "evidenceAblations": scope_identity.get("evidenceAblations"),
        "homeTeamId": str(home_id),
        "awayTeamId": str(away_id),
        "targetDate": target_day.isoformat(),
        "closingModelDigest": closing_digest,
        "teamRowsDigest": team_identity.get("digest"),
        "teamRowsContract": team_identity.get("contractVersion"),
        "teamRowsCount": team_identity.get("rowCount"),
    }
    return {
        "cacheVersion": PRODUCTION_FORECAST_CACHE_CONTRACT_VERSION,
        "cacheKind": "closing",
        "cacheKey": canonical_json_sha256(material),
        "origin": material["origin"],
        "informationCutoff": material["informationCutoff"],
        "scopeDigest": material["scopeDigest"],
        "scoringWeightsDigest": material["scoringWeightsDigest"],
        "closingModelDigest": closing_digest,
        "teamRowsDigest": material["teamRowsDigest"],
        "material": material,
    }


def _forecast_cache_key(kind, identity):
    return (
        PRODUCTION_FORECAST_CACHE_VERSION,
        str(kind),
        identity.get("cacheKey"),
    )


def production_forecast(evidence, *, player_id, game, team=None, opponent=None,
                        team_id=None, opponent_id=None, player=None,
                        target_date=None, injury=None, n=320, seed=None,
                        calibration_config=None, arm_config=None,
                        include_role=True, include_closing=True,
                        include_context=True, include_calibration=True,
                        ablations=(), use_evidence_injury=True, trace=None,
                        internal=None, matchup_day=None, role_cutoff_date=None,
                        profile_cache=None, issued_at=None, lead_calibration=None,
                        lead_timing=None, research_export=False):
    """Shared deployment-equivalent forecast from origin evidence.

    Uses the same profile builder, role-HMM role context, closing probability,
    matchup context, league scoring and forecast configuration as live refresh.
    Deliberate ablations are recorded separately from unavailable evidence.
    """
    origin = evidence["origin"]
    target_day = _date(target_date or game["date"])
    pid = str(player_id)
    ablation_set = set(ablations or ())
    domain = set(str(item) for item in (evidence.get("teamDomain") or ()))
    team_by_id = {str(k): str(v) for k, v in (evidence.get("teamAbbrById") or {}).items()}

    team_arg = team if team is not None else team_id
    if team_arg is None and player:
        team_arg = player.get("nbaTeamId") or player.get("team")
    nba_team = resolve_team_id(evidence, team_arg)
    opponent_arg = opponent if opponent is not None else opponent_id
    if opponent_arg is None and player:
        pteam_raw = str(player.get("team")) if player.get("team") is not None else None
        if pteam_raw and game.get("home") is not None and game.get("away") is not None:
            home_text, away_text = str(game.get("home")), str(game.get("away"))
            if pteam_raw == home_text or resolve_team_id(evidence, home_text) == nba_team:
                opponent_arg = away_text
            elif pteam_raw == away_text or resolve_team_id(evidence, away_text) == nba_team:
                opponent_arg = home_text
    if opponent_arg is None and game.get("home") is not None and game.get("away") is not None:
        home_text, away_text = str(game.get("home")), str(game.get("away"))
        if nba_team == resolve_team_id(evidence, home_text):
            opponent_arg = away_text
        elif nba_team == resolve_team_id(evidence, away_text):
            opponent_arg = home_text
    if opponent_arg is None and nba_team is not None:
        opponent_arg = (evidence.get("opponentByGameTeam") or {}).get(
            (str(game.get("id")), str(nba_team)))
    opp_team = resolve_team_id(evidence, opponent_arg)

    if player is not None:
        display_team = player.get("team")
        if display_team is None:
            display_team = team if team is not None else (team_by_id.get(str(nba_team))
                                                           if str(nba_team) in team_by_id
                                                           else nba_team)
    elif team is not None:
        display_team = team
    elif str(nba_team) in team_by_id:
        display_team = team_by_id[str(nba_team)]
    else:
        display_team = nba_team

    # Determine numeric/domain team IDs on the home and away sides.  Schedule
    # inputs usually use abbreviations while team history uses NBA team IDs;
    # both representations are resolved through the origin-known mapping.
    home_raw, away_raw = game.get("home"), game.get("away")
    profile_team = nba_team if nba_team is not None else display_team
    home_id = resolve_team_id(evidence, home_raw) if home_raw is not None else None
    away_id = resolve_team_id(evidence, away_raw) if away_raw is not None else None
    team_side = None
    if home_id is not None and str(home_id) == str(profile_team):
        team_side = "home"
    elif away_id is not None and str(away_id) == str(profile_team):
        team_side = "away"
    elif home_raw is not None and away_raw is not None:
        display_text = str(display_team)
        if display_text == str(home_raw):
            team_side = "home"
        elif display_text == str(away_raw):
            team_side = "away"
        elif str(profile_team) == team_by_id.get(str(home_raw), str(profile_team)):
            team_side = "home"
    if team_side == "home":
        if opp_team is None:
            opp_team = away_id
        home_id, away_id = profile_team, opp_team
    elif team_side == "away":
        if opp_team is None:
            opp_team = home_id
        home_id, away_id = opp_team, profile_team
    else:
        # Unknown side: if home/away resolve into the evidence team domain use
        # them directly, otherwise use the player's team/opponent pair.
        if home_id is None or (domain and str(home_id) not in domain):
            home_id = profile_team
        if away_id is None or (domain and str(away_id) not in domain):
            away_id = opp_team
        if opp_team is None:
            opp_team = away_id if str(home_id) == str(profile_team) else home_id

    # Choose representations for the forecast result that agree on which side
    # the player is on (model.forecast compares player team to game home).
    game_home_value = home_raw if home_raw is not None else home_id
    game_away_value = away_raw if away_raw is not None else away_id
    values_are_ids = all(
        value is not None and (_is_team_id(value, evidence) or str(value) in team_by_id)
        for value in (game_home_value, game_away_value)
    ) and not all(value is not None and not str(value).isdigit()
                  and str(value) not in team_by_id for value in (game_home_value, game_away_value))
    if team_side == "home":
        model_team = game_home_value
        model_opponent = game_away_value
    elif team_side == "away":
        model_team = game_away_value
        model_opponent = game_home_value
    else:
        model_team = display_team
        model_opponent = opp_team
    if values_are_ids:
        player_obj = {**(player or {}), "id": str((player or {}).get("id", pid)),
                      "team": (str(profile_team) if team_side else str(display_team)),
                      "nbaTeamId": str(profile_team) if profile_team is not None else None}
        if str(profile_team) in team_by_id:
            # Keep player team consistent with numeric home/away game fields.
            player_obj["team"] = str(profile_team)
    else:
        abbr_team = (team_by_id.get(str(profile_team)) if team_by_id else None) \
            or (str(display_team) if display_team is not None and not str(display_team).isdigit()
                else None)
        if team_side in ("home", "away") and game_home_value is not None:
            # Resolve picked side value to an abbreviation when possible.
            side_value = game_home_value if team_side == "home" else game_away_value
            if side_value is not None and not str(side_value).isdigit():
                abbr_team = str(side_value)
        if abbr_team is None and str(profile_team) in team_by_id:
            abbr_team = team_by_id[str(profile_team)]
        player_obj = {**(player or {}), "id": str((player or {}).get("id", pid)),
                      "team": abbr_team if abbr_team is not None else str(display_team),
                      "nbaTeamId": str(profile_team) if profile_team is not None else None}
        if player and player.get("nbaTeamId") is not None:
            player_obj["nbaTeamId"] = str(player["nbaTeamId"])
    if not player_obj.get("nbaTeamId") and profile_team is not None:
        player_obj["nbaTeamId"] = str(profile_team)
    if "team" not in player_obj or player_obj.get("team") is None:
        player_obj["team"] = display_team

    rows = [row for row in (evidence.get("histories") or {}).get(pid, [])
            if str(row.get("date", ""))[:10] < target_day.isoformat()]
    provenance = {
        "builderVersion": ORIGIN_VERSION,
        "origin": origin,
        "informationCutoff": evidence.get("informationCutoff", origin),
        "knownDateBound": evidence.get("knownDateBound"),
        "policy": evidence.get("policy"),
        "targetDate": target_day.isoformat(),
        "caseId": case_id(origin, target_day, pid, game.get("id", game.get("gameId"))),
        "playerId": pid,
        "gameId": str(game.get("id", game.get("gameId"))),
        "teamId": str(profile_team) if profile_team is not None else None,
        "opponentId": str(opp_team) if opp_team is not None else None,
        "scoringVersion": evidence.get("scoringVersion"),
        "modelVersion": evidence.get("modelVersion") or VERSION,
        "ablations": sorted(ablation_set),
        "evidenceAblations": list(evidence.get("ablations") or []),
        "role": "not_requested",
        "closing": "not_requested",
        "context": "not_requested",
        "injury": "unknown",
        "calibration": "not_requested",
        "approximations": list(evidence.get("approximations") or []),
        "unavailable": list(evidence.get("unavailable") or []),
        "sources": evidence.get("sources"),
    }
    explicit_seed = seed is not None
    if seed is None:
        seed = deployment_seed(pid)
    provenance["seed"] = int(seed)
    provenance["seedRule"] = ("explicit" if explicit_seed else "deployment_default_player_seed")
    if evidence.get("modelProvenance"):
        provenance["modelProvenance"] = {
            kind: {key: value for key, value in item.items() if key != "selection"}
            for kind, item in evidence["modelProvenance"].items() if isinstance(item, dict)
        }
    calibration = evidence.get("calibration")
    if arm_config is not None:
        calibration = arm_config
    elif calibration_config is not None:
        calibration = calibration_config
    if not include_calibration or "calibration" in ablation_set:
        calibration = None
        provenance["calibration"] = "ablated" if not include_calibration or "calibration" in ablation_set else "unavailable"
    elif calibration is not None:
        artifact = calibration.get("_artifact") if isinstance(calibration, dict) else None
        provenance["calibration"] = {
            "status": ("uncalibrated_fallback" if isinstance(calibration, dict)
                       and calibration.get("source") == "uncalibrated_fallback"
                       else "retrospective_prefix_fit" if isinstance(calibration, dict)
                       and calibration.get("source") == "retrospective_prefix_fit"
                       else "configured"),
            "artifactKey": artifact.get("key") if isinstance(artifact, dict) else None,
            "fitCutoff": artifact.get("fitCutoff") if isinstance(artifact, dict) else None,
            "availableAt": artifact.get("availableAt") if isinstance(artifact, dict) else None,
            "legacy": artifact.get("legacy") if isinstance(artifact, dict) else None,
            "strictProspective": (artifact.get("strictProspective")
                                  if isinstance(artifact, dict) else None),
            "approximationLabels": (artifact.get("approximationLabels")
                                    if isinstance(artifact, dict) else []),
        }
    else:
        provenance["calibration"] = "unavailable"
    role_context = None
    role_status = "unavailable"
    role_cutoff = (target_day if role_cutoff_date is None else _date(role_cutoff_date))
    cache = profile_cache
    from . import profile_donors
    source_identity = profile_donors.source_rows_digest(rows, target_day)
    scope_identity = production_forecast_scope_identity(evidence)
    try:
        role_origin = canonical_origin(origin)
    except Exception:
        role_origin = origin
    if "role" in ablation_set:
        role_mode = "ablated"
    elif not include_role:
        role_mode = "not_requested"
    elif evidence.get("hmm") is not None:
        role_mode = "active"
    else:
        role_mode = "unavailable"
    profile_role_cutoff = (role_cutoff.isoformat()
                           if role_mode == "active" else None)
    profile_identity = None
    profile_cache_key = None
    try:
        profile_identity = forecast_profile_cache_identity(
            evidence, player_id=pid, target_day=target_day,
            profile_team=profile_team, display_team=display_team,
            player_team=player_obj.get("team"), source_rows=source_identity,
            include_role=bool(include_role),
            role_ablated=("role" in ablation_set),
            role_cutoff_date=profile_role_cutoff, role_mode=role_mode,
            scope_identity=scope_identity)
        profile_cache_key = _forecast_cache_key("profile", profile_identity)
    except Exception:
        profile_identity = None
        profile_cache_key = None
    cached_profile = None
    if cache is not None and profile_cache_key is not None:
        candidate = cache.get(profile_cache_key)
        if (isinstance(candidate, dict)
                and candidate.get("cacheVersion")
                == PRODUCTION_FORECAST_CACHE_VERSION
                and candidate.get("cacheKind") == "profile"
                and candidate.get("roleMode") == role_mode):
            cached_profile = candidate
    if role_mode == "ablated":
        role_status = "ablated"
    elif role_mode == "not_requested":
        role_status = "not_requested"
    elif role_mode == "active":
        if cached_profile is not None:
            role_context = cached_profile.get("roleContext")
            role_status = (cached_profile.get("roleStatus")
                           or ("applied" if role_context is not None
                               else "unavailable_no_valid_minutes"))
        else:
            try:
                events = events_for_origin(evidence, pid)
                role_context = form_model.role_forecast_context(
                    rows, player_obj, as_of=role_origin,
                    hmm_params=evidence["hmm"],
                    cutoff_date=role_cutoff, target_date=target_day,
                    pace_by_game=evidence.get("paceByGame") or {}, events=events)
                role_status = "applied" if role_context is not None else "unavailable_no_valid_minutes"
            except Exception as error:
                role_status = f"unavailable:{type(error).__name__}"
    # A cached role context/profile may only be reused when the current call
    # still requests and qualifies for role evidence; losing the HMM, role
    # events or disabling the signal must never retrieve a prior value.
    if role_mode != "active":
        role_context = None
        role_status = ("ablated" if role_mode == "ablated" else
                       "not_requested" if role_mode == "not_requested" else
                       "unavailable")
    provenance["role"] = role_status
    if cached_profile is not None:
        profile = cached_profile.get("profile")
    else:
        profile = make_profile(rows, profile_team, target_day,
                               role_context=role_context if role_status == "applied" else None)
        if cache is not None and profile_cache_key is not None:
            cache[profile_cache_key] = {
                "cacheVersion": PRODUCTION_FORECAST_CACHE_VERSION,
                "cacheKind": "profile",
                "roleMode": role_mode,
                "roleStatus": role_status,
                "roleContext": role_context,
                "profile": profile,
                "identity": {
                    "cacheKey": profile_identity.get("cacheKey"),
                    "origin": profile_identity.get("origin"),
                    "scopeDigest": profile_identity.get("scopeDigest"),
                    "sourceRowsDigest": profile_identity.get("sourceRowsDigest"),
                    "roleEventsDigest": profile_identity.get("roleEventsDigest"),
                    "hmmDigest": profile_identity.get("hmmDigest"),
                    "paceDigest": profile_identity.get("paceDigest"),
                },
            }
    matchup = None
    context_status = "unavailable"
    cutoff_day = matchup_day or target_day.isoformat()
    team_rows_identity = None
    if "context" in ablation_set:
        context_status = "ablated"
    elif (include_context and evidence.get("teamHistory") is not None
          and profile_team and opp_team):
        try:
            context_identity = None
            context_key = None
            try:
                team_rows_identity = _forecast_team_rows_identity(
                    evidence.get("teamHistory"))
                context_identity = forecast_context_cache_identity(
                    evidence, profile_team=profile_team, opponent_team=opp_team,
                    cutoff_day=cutoff_day, team_identity=team_rows_identity,
                    scope_identity=scope_identity)
                context_key = _forecast_cache_key("context", context_identity)
            except Exception:
                context_identity = None
                context_key = None
            cached_context = (cache.get(context_key)
                              if cache is not None and context_key is not None
                              else None)
            if (isinstance(cached_context, dict)
                    and cached_context.get("cacheVersion")
                    == PRODUCTION_FORECAST_CACHE_VERSION
                    and cached_context.get("cacheKind") == "context"):
                matchup = cached_context.get("matchup")
            else:
                matchup = evidence["teamHistory"].context(
                    str(profile_team), str(opp_team), str(cutoff_day))
                if cache is not None and context_key is not None:
                    cache[context_key] = {
                        "cacheVersion": PRODUCTION_FORECAST_CACHE_VERSION,
                        "cacheKind": "context",
                        "matchup": matchup,
                        "identity": {
                            "cacheKey": context_identity.get("cacheKey"),
                            "origin": context_identity.get("origin"),
                            "scopeDigest": context_identity.get("scopeDigest"),
                            "teamRowsDigest": context_identity.get("teamRowsDigest"),
                        },
                    }
            context_status = "applied" if matchup is not None else "unavailable_insufficient_games"
        except Exception as error:
            context_status = f"unavailable:{type(error).__name__}"
    elif not include_context:
        context_status = "not_requested"
    provenance["context"] = context_status
    closing_probability = None
    closing_status = "unavailable"
    if "closing" in ablation_set:
        closing_status = "ablated"
    elif not include_closing:
        closing_status = "not_requested"
    elif (evidence.get("closing") is not None and profile is not None
          and profile.get("closingModel", {}).get("available")):
        try:
            closing_identity = None
            closing_key = None
            try:
                if team_rows_identity is None:
                    team_rows_identity = _forecast_team_rows_identity(
                        evidence.get("teamHistory"))
                closing_identity = forecast_closing_cache_identity(
                    evidence, home_id=home_id, away_id=away_id,
                    target_day=target_day, team_identity=team_rows_identity,
                    scope_identity=scope_identity)
                closing_key = _forecast_cache_key("closing", closing_identity)
            except Exception:
                closing_identity = None
                closing_key = None
            cached_closing = (cache.get(closing_key)
                              if cache is not None and closing_key is not None
                              else None)
            if (isinstance(cached_closing, dict)
                    and cached_closing.get("cacheVersion")
                    == PRODUCTION_FORECAST_CACHE_VERSION
                    and cached_closing.get("cacheKind") == "closing"):
                closing_probability = cached_closing.get("closingProbability")
            else:
                closing_probability = closing_model.pregame_close_probability(
                    evidence["closing"], evidence["teamHistory"],
                    str(home_id), str(away_id), target_day.isoformat())
                if cache is not None and closing_key is not None:
                    cache[closing_key] = {
                        "cacheVersion": PRODUCTION_FORECAST_CACHE_VERSION,
                        "cacheKind": "closing",
                        "closingProbability": closing_probability,
                        "identity": {
                            "cacheKey": closing_identity.get("cacheKey"),
                            "origin": closing_identity.get("origin"),
                            "scopeDigest": closing_identity.get("scopeDigest"),
                            "closingModelDigest": closing_identity.get("closingModelDigest"),
                            "teamRowsDigest": closing_identity.get("teamRowsDigest"),
                        },
                    }
            closing_status = ("applied" if closing_probability is not None
                              else "unavailable_probability")
        except Exception as error:
            closing_status = f"unavailable:{type(error).__name__}"
    provenance["closing"] = closing_status
    if injury is None and use_evidence_injury:
        injury = (evidence.get("injuries") or {}).get((str(game.get("id")), pid))
        if injury is None:
            provenance["injury"] = (
                "unavailable_no_report" if not (evidence.get("injuries") or {})
                else "unknown_not_listed")
        elif not isinstance(injury, dict):
            injury = None
            provenance["injury"] = "unknown"
        else:
            raw_injury_status = injury.get("status")
            if raw_injury_status in (None, "") or not str(raw_injury_status).strip():
                provenance["injury"] = "unknown"
            else:
                provenance["injury"] = str(raw_injury_status).strip()
            provenance["injuryAmbiguous"] = bool(injury.get("ambiguous"))
            provenance["injuryCleared"] = bool(injury.get("cleared"))
    elif injury is not None:
        if isinstance(injury, dict):
            raw_injury_status = injury.get("status")
            provenance["injury"] = (
                str(raw_injury_status).strip()
                if raw_injury_status not in (None, "")
                and str(raw_injury_status).strip() else "unknown")
            provenance["injuryAmbiguous"] = bool(injury.get("ambiguous"))
            provenance["injuryCleared"] = bool(injury.get("cleared"))
        else:
            provenance["injury"] = "unknown"
    if isinstance(injury, dict):
        provenance["injurySource"] = (
            injury.get("statusSource") or injury.get("source") or "UNKNOWN")
        provenance["injuryAuthority"] = (
            injury.get("sourceAuthority") or provenance["injurySource"])
        provenance["injuryRawStatus"] = (
            injury.get("statusRaw", injury.get("rawStatus",
                                               injury.get("status"))))
        provenance["injuryObservedAt"] = (
            injury.get("observedAt") or injury.get("statusPublishedAt")
            or injury.get("publishedAt"))
        provenance["injuryConflict"] = bool(injury.get("conflict"))
        if "pdfComparison" in injury:
            provenance["injuryPdfComparison"] = injury.get("pdfComparison")
        if injury.get("ambiguous"):
            provenance["injuryAmbiguous"] = True
        if injury.get("cleared"):
            provenance["injuryCleared"] = True
    else:
        provenance["injurySource"] = "UNKNOWN"
        provenance["injuryAuthority"] = None
        provenance["injuryRawStatus"] = None
        provenance["injuryObservedAt"] = None
        provenance["injuryConflict"] = False
    if trace is not None:
        trace.update(provenance)
    if internal is not None:
        internal.update({"profile": profile, "roleContext": role_context,
                         "rows": rows, "matchup": matchup,
                         "closingProbability": closing_probability,
                         "scoreVersion": evidence.get("scoringVersion"),
                         "forecastConfig": calibration,
                         "eligibleCalibration": evidence.get("calibration"),
                         "homeTeamId": home_id, "awayTeamId": away_id,
                         "player": player_obj})
    game_obj = dict(game)
    game_obj.setdefault("id", game.get("gameId"))
    game_obj.setdefault("gameId", game_obj.get("id"))
    game_obj["date"] = target_day.isoformat()
    game_obj["week"] = int(game_obj.get("week") or 0)
    if game_obj.get("home") is None:
        game_obj["home"] = game_home_value
    if game_obj.get("away") is None:
        game_obj["away"] = game_away_value
    # Ensure the model's opponent field identifies the player's opponent.
    if player_obj.get("team") == game_obj.get("home") and game_obj.get("away") is None:
        game_obj["away"] = model_opponent
    if opp_team is None:
        # No origin-known opponent: keep the model's base opponent context
        # explicitly unavailable instead of letting representation mismatches
        # (abbreviation vs numeric team id) surface the player's own team as
        # the opponent.
        game_obj["home"] = player_obj.get("team")
        game_obj["away"] = None
    result = _model_forecast(
        player_obj, game_obj, rows, evidence.get("scoring") or {}, injury, n=n,
        profile=profile, matchup=matchup, calibration=calibration,
        closing_probability=closing_probability, seed=int(seed),
        issued_at=issued_at if issued_at is not None else origin,
        lead_calibration=lead_calibration, lead_timing=lead_timing,
        research_export=research_export)
    if trace is not None:
        trace["forecastBasis"] = result.get("forecastBasis")
        trace["reasonCodes"] = result.get("reasonCodes")
        trace["calibrationStatus"] = result.get("calibrationStatus")
        trace["roleModelApplied"] = bool(result.get("roleModel"))
        trace["matchupApplied"] = bool((result.get("matchup") or {}).get("appliedToProjection"))
        trace["closingApplied"] = bool(
            (result.get("closingScenarios") or {}).get("appliedToProjection"))
    return result


def resolve_target_team(evidence, outcome_row, *, player_id=None):
    """Grading-only target resolution: actual final team vs origin identity.

    Forecast identity is produced exclusively by :func:`resolve_origin_identity`.
    This helper is retained for grading callers and now separates the actual
    target team/opponent from the origin-known forecast identity.  Exclusion
    reasons returned here apply only to retrospective grading eligibility and
    must never be copied into a pregame case's coverage or features.
    """
    pid = str(player_id or outcome_row.get("player"))
    target_day = str(outcome_row.get("date", ""))[:10]
    game_id = str(outcome_row.get("game"))
    aliases = _origin_team_aliases(evidence if isinstance(evidence, dict) else {})
    target_team_raw = outcome_row.get("team")
    target_team = _canonical_origin_team(
        evidence if isinstance(evidence, dict) else {}, target_team_raw, aliases
    ) if target_team_raw is not None else None
    target_opponent_raw = outcome_row.get("opponent")
    target_opponent = _canonical_origin_team(
        evidence if isinstance(evidence, dict) else {}, target_opponent_raw, aliases
    ) if target_opponent_raw is not None else None
    try:
        identity = resolve_origin_identity(
            evidence, player_id=pid, game_id=game_id, target_date=target_day)
    except Exception as error:
        # Preserve a structured grading result even for malformed evidence.
        reasons = ["TEAM_UNAVAILABLE"]
        if target_team is None:
            reasons.append("TEAM_UNAVAILABLE")
        return {
            "playerId": pid, "gameId": game_id, "date": target_day,
            "team": target_team, "actualTeam": target_team,
            "actualOpponent": target_opponent,
            "originKnownTeam": None, "rosterTeamAtOrigin": None,
            "forecastTeam": None, "forecastOpponent": None,
            "forecastHomeAway": None, "forecastScheduledTipoff": None,
            "forecastScheduleSource": None, "forecastScheduleAuthoritative": False,
            "teamChanged": False, "teamMismatch": False,
            "opponentMismatch": False, "originIdentity": None,
            "identityReasons": [], "identityError": f"{type(error).__name__}: {error}",
            "exclusionReasons": list(dict.fromkeys(reasons)), "usable": False,
            "version": ORIGIN_IDENTITY_VERSION,
        }
    origin_team = identity.get("team")
    roster_team = identity.get("rosterTeamAtOrigin")
    reasons = []
    for reason in identity.get("reasons") or ():
        if reason in {"ORIGIN_ROSTER_AMBIGUOUS", "TEAM_UNAVAILABLE"}:
            reasons.append(reason)
    if target_team is None:
        reasons.append("TEAM_UNAVAILABLE")
    if origin_team is None:
        reasons.append("TEAM_UNAVAILABLE")
    elif target_team is not None and str(target_team) != str(origin_team):
        reasons.append("TEAM_CHANGED_OR_ROSTER_UNAVAILABLE")
    forecast_opponent = identity.get("opponent")
    opponent_mismatch = bool(
        target_opponent is not None and forecast_opponent is not None
        and str(target_opponent) != str(forecast_opponent))
    reasons = list(dict.fromkeys(reasons))
    return {
        "version": ORIGIN_IDENTITY_VERSION,
        "playerId": pid,
        "gameId": game_id,
        "date": target_day,
        "team": target_team,
        "actualTeam": target_team,
        "actualOpponent": target_opponent,
        "originKnownTeam": origin_team,
        "rosterTeamAtOrigin": roster_team,
        "forecastTeam": origin_team,
        "forecastOpponent": forecast_opponent,
        "forecastHomeAway": identity.get("homeAway"),
        "forecastScheduledTipoff": identity.get("scheduledTipoff"),
        "forecastScheduleSource": identity.get("scheduleSource"),
        "forecastScheduleAuthoritative": bool(identity.get("scheduleAuthoritative")),
        "teamChanged": bool(target_team is not None and origin_team is not None
                            and str(target_team) != str(origin_team)),
        "teamMismatch": bool(target_team is not None and origin_team is not None
                             and str(target_team) != str(origin_team)),
        "opponentMismatch": opponent_mismatch,
        "originIdentity": identity,
        "identityReasons": list(identity.get("reasons") or []),
        "exclusionReasons": reasons,
        "usable": not reasons,
    }


def resolve_grading_target(evidence, outcome_row, *, player_id=None):
    """Explicit alias for the grading-only target identity resolver."""
    return resolve_target_team(evidence, outcome_row, player_id=player_id)


def load_outcomes(db, *, start=None, end=None):
    """Load final appearance rows separately for grading/outcome analysis.

    Current ``appearances`` rows are the newest verified finals.  They never
    enter origin evidence; callers use them only for actual FPTS, cohort
    verification and diagnostics.
    """
    rows = {}
    try:
        source = list(db.execute(
            "SELECT game,player,date,body FROM appearances ORDER BY date,game"))
    except sqlite3.Error:
        source = []
    for game, player, date_text, body in source:
        day = str(date_text)[:10]
        if start and day < str(start)[:10]:
            continue
        if end and day > str(end)[:10]:
            continue
        try:
            row = unpack(body)
        except Exception:
            continue
        row["player"] = str(row.get("player", player))
        rows[(str(game), str(player))] = row
    return {
        "rows": rows,
        "byPlayer": _group_rows(rows.values()),
        "provenance": {
            "source": "current_appearances_final_rows",
            "count": len(rows), "use": "grading_only_not_origin_evidence",
            "strictPointInTime": False,
        },
    }


def _group_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row.get("player"))].append(row)
    for items in grouped.values():
        items.sort(key=_row_sort_key)
    return dict(grouped)


def weights_and_meta_from_snapshot(db, origin, *, fallback_weights,
                                   fallback_provenance="predeclared_default_fallback",
                                   league=None, season=None, roster=None):
    """Resolve league scoring weights known at origin (or explicit fallback).

    C24: league/season/roster scope is threaded to the canonical scoped
    snapshot selector; legacy callers keep the original keyword arguments.
    """
    index = EvidenceIndex(db)
    return index.scoring_at(
        origin, fallback_weights=fallback_weights,
        provenance=fallback_provenance, league=league, season=season,
        roster=roster)

# ---------------------------------------------------------------------------
# A03b released comparator provider API, provenance, shared export/cache

from .model import (COUNTS as MODEL_COUNTS, score as model_score)

PROVIDER_CONTRACT_VERSION = "released-comparator-provider-1"
COMPARATOR_EXPORT_VERSION = "released-comparator-export-1"
# B05 corrected split binding for comparator artifacts (kept local to this
# shared stdlib-ish module to avoid an import cycle with ml_replay).
CORRECTED_SPLIT_MANIFEST_VERSION = "pit-ml-split-manifest-3"
INCOMPATIBLE_CORRECTED_SPLIT_MANIFEST_VERSIONS = (
    "pit-ml-split-manifest-1",
    "pit-ml-split-manifest-2",
    "part2-task1-split-manifest-2",
)
RELEASED_SCORE_LINES_VERSION = "released-score-lines-1"
A03A_RESEARCH_EXPORT_SCHEMA_VERSION = "a03a-released-score-export-2"
PROVIDER_OUTPUT_KINDS = ("rescoreable_complete_lines", "official_status_zero",
                         "unavailable")
COMPARATOR_CONFIGURATION_CLASSES = (
    "verified_production_reference",
    "historically_reconstructable_reference",
    "non_authoritative_uncalibrated_diagnostic",
)

PROVIDER_REQUIRED_CAPABILITIES = (
    "completeLines", "minutes", "disciplineEvidence", "officialStatusZero",
    "coveragePolicy", "scoreOnlyView", "rescoreableView",
    "alternateScoringWeights", "deterministicSeed", "originAware",
)


def _to_builtin(value):
    """Convert numpy scalars/arrays and tuples into JSON-friendly values."""
    if isinstance(value, dict):
        return {str(key): _to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_to_builtin(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def canonical_json_bytes(value):
    return json.dumps(_to_builtin(value), sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def canonical_json_sha256(value):
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def raw_bytes_sha256(data):
    return hashlib.sha256(data).hexdigest()


def _scoring_line_module():
    """Lazily import the A16a canonical scoring-line validator.

    Provider/export helpers are experimental and never imported by the normal
    released forecast path; a lazy import keeps that isolation explicit while
    making A16a the single validator/scorer for all complete-line adapters.
    """
    from . import scoring_line as scoring_line_module
    return scoring_line_module


def _normalize_pe_complete_fields(box_score_draws):
    """Validate a complete 16-count integer line mapping via A16a.

    Delegates to :func:`scoring_line.resolve_box_arrays`, so aliases resolve
    once, conflicting aliases reject, fractional/non-finite/negative counts
    reject, ``min`` is rejected inside integer counts, and every physical and
    derived identity (including the two-point inequality
    ``FGM-3PM <= FGA-3PA``, points/rebound/miss identities and supplied
    derived fields) is centrally validated on export/rescore/load paths.
    """
    if not isinstance(box_score_draws, dict) or not box_score_draws:
        raise ValueError("complete lines require a nonempty boxScoreDraws mapping")
    sl = _scoring_line_module()
    try:
        resolved = sl.resolve_box_arrays(
            box_score_draws, context="complete-line export/rescore",
            require_complete=True)["fields"]
    except sl.ScoringLineError as error:
        raise ValueError(str(error)) from error
    missing = [field for field in MODEL_COUNTS if field not in resolved]
    if missing:
        raise ValueError(
            f"complete line missing required count fields: {missing}")
    return {field: [int(value) for value in resolved[field]]
            for field in MODEL_COUNTS}


def _normalize_minutes(minutes_draws, draw_count, *, required=False):
    sl = _scoring_line_module()
    if minutes_draws is None:
        if required:
            raise sl.ScoringLineError(
                "complete lines require aligned minutesDraws for "
                "minute-weighted scoring", code="missing_minutes")
        return None
    arr = sl.validate_minutes_array(
        minutes_draws, label="minutesDraws", length=int(draw_count),
        allow_zero=True)
    return [float(value) for value in arr]


def rescore_complete_lines(box_score_draws, minutes_draws, scoring_weights):
    """Rescore exact exported complete lines via the A16a canonical scorer.

    Each draw's integer count row is paired with that draw's own aligned
    floating-point minutes value.  A minute-weighted configuration with
    missing/invalid minutes raises a typed ``ScoringLineError`` (``ValueError``)
    instead of silently scoring zero minutes; non-minute configurations ignore
    minutes only at scoring time while still validating supplied exposure.
    """
    sl = _scoring_line_module()
    fields = _normalize_pe_complete_fields(box_score_draws)
    n = len(fields[MODEL_COUNTS[0]])
    minutes = _normalize_minutes(
        minutes_draws, n, required=sl.requires_minutes(scoring_weights))
    resolved = sl.resolve_box_arrays(
        {field: np.asarray(fields[field], dtype=np.int64)
         for field in MODEL_COUNTS},
        context="complete-line rescore", require_complete=True)
    scores = sl.score_box_arrays(
        resolved["fields"], scoring_weights,
        minutes=(np.asarray(minutes, dtype=np.float64)
                 if minutes is not None else None),
        context="complete-line rescore")
    return [float(value) for value in scores]


def rescore_provider_output(output, scoring_weights):
    """Return score draws for a provider output under ``scoring_weights``.

    Complete rescoreable lines are always validated/rescored centrally with
    their aligned minutes (including minute-dependent rules).  Official
    Out/Doubtful external-zero outputs stay zero only with no invented
    boxes/minutes; score-only output never invents minutes and is reusable
    only when its declared scoring version matches the requested weights.
    """
    if not isinstance(output, dict):
        raise ValueError("provider output must be a dict")
    requested_version = scoring_version(dict(scoring_weights))
    if output.get("externalZeroOverride") or output.get("forecastBasis") == "official_status_zero":
        if output.get("boxScoreDraws") is not None or \
                output.get("minutesDraws") is not None:
            raise ValueError(
                "official zero provider output must not invent box/minutes lines")
        n = int(output.get("drawCount", 0))
        zeros = output.get("scoreDraws")
        if isinstance(zeros, (list, tuple, np.ndarray)) and len(zeros) == n:
            if any(float(value) != 0.0 for value in zeros):
                raise ValueError("official zero provider scoreDraws must be zero")
        elif zeros is not None:
            raise ValueError("official zero provider scoreDraws length mismatch")
        return [0.0] * n
    box = output.get("boxScoreDraws")
    if box is not None:
        minutes = output.get("minutesDraws")
        if minutes is None:
            minutes = output.get("minutes")
        return rescore_complete_lines(box, minutes, scoring_weights)
    if output.get("minutesDraws") is not None:
        raise ValueError(
            "score-only provider output must not invent minutesDraws")
    scores = output.get("scoreDraws")
    if scores is None:
        raise ValueError("provider output has no scoreDraws or complete lines")
    if str(output.get("scoringVersion")) != requested_version:
        raise ValueError(
            "score-only provider output cannot be rescored under different "
            "scoring weights")
    return [float(x) for x in scores]


def _provider_capabilities(production=True, *, stub=False):
    return {
        "completeLines": True,
        "minutes": True,
        "disciplineEvidence": True,
        "officialStatusZero": True,
        "coveragePolicy": True,
        "scoreOnlyView": True,
        "rescoreableView": True,
        "alternateScoringWeights": True,
        "deterministicSeed": True,
        "originAware": bool(production),
        "productionEquivalent": bool(production),
        "stub": bool(stub),
    }


def provider_interface_signature():
    """Published checkpoint-0 provider interface/signature for A03a/A07-A10."""
    return {
        "contractVersion": PROVIDER_CONTRACT_VERSION,
        "exportVersion": COMPARATOR_EXPORT_VERSION,
        "scoreLineContractVersion": RELEASED_SCORE_LINES_VERSION,
        "requiredAttributes": {
            "providerId": "nonempty string",
            "providerVersion": "nonempty string",
            "providerKind": ["production", "fixture_stub"],
            "authoritative": "boolean (provider-level production authority)",
            "productionEquivalent": "boolean",
            "capabilities": list(PROVIDER_REQUIRED_CAPABILITIES),
        },
        "requiredMethods": {
            "describe()": "provider identity/capabilities signature dict",
            "source_fit_manifest()": "canonical source/fit manifest dict",
            "predict(case, draw_count=320, seed=None, scoring_weights=None, metadata=None)":
                "case-keyed provider output dict",
        },
        "request": {
            "caseFields": ["caseId", "outcomeId", "origin", "targetDate",
                           "gameId", "playerId", "team", "opponent",
                           "homeAway", "league", "featureVersion",
                           "scoringVersion", "seed"],
            "scoringWeights": "dict; active league scoring configuration",
            "seed": "int; shared per-case replay seed",
        },
        "responseRequiredFields": [
            "contractVersion", "providerId", "providerVersion",
            "providerKind", "caseId", "playerId", "gameId", "origin",
            "scoringVersion", "forecastBasis", "coverage", "seed",
            "drawCount", "scenarioIds", "trainingCutoff", "sourceVersions",
            "configuration", "flags", "provenance",
        ],
        "responseOptionalFields": [
            "boxScoreDraws", "minutesDraws", "scoreDraws", "lineEvidence",
            "externalZeroOverride", "overrideApplied", "scoringWeights",
            "lineDrawCount", "rescoreVerification", "modelVersion",
        ],
        "completeLineContract": {
            "countColumns": list(MODEL_COUNTS),
            "minutesField": "minutesDraws aligned by draw index; rescore adds min",
            "disciplineMetadata": "per-draw disciplineVerified preserved; never fabricated",
            "order": "final calibrated draw order (same as model forecast draws)",
        },
        "coverageStatuses": ["usable", "fallback", "unavailable", "excluded"],
        "configurationClasses": list(COMPARATOR_CONFIGURATION_CLASSES),
        "views": {
            "score_only": "scoreDraws + metadata only; no line arrays",
            "rescoreable": "complete boxScoreDraws/minutesDraws + metadata",
        },
        "exportKeyFields": ["caseId", "scoringVersion", "drawCount",
                            "sourceFitManifestSha256", "seedManifest"],
    }


def validate_provider_interface(provider):
    errors = []
    for attribute in ("providerId", "providerVersion"):
        value = getattr(provider, attribute, None)
        if not isinstance(value, str) or not value:
            errors.append(f"provider missing nonempty {attribute}")
    kind = getattr(provider, "providerKind", None)
    if kind not in ("production", "fixture_stub"):
        errors.append("providerKind must be production or fixture_stub")
    for attribute in ("authoritative", "productionEquivalent"):
        if not isinstance(getattr(provider, attribute, None), bool):
            errors.append(f"provider {attribute} must be boolean")
    if kind == "fixture_stub" and (
            getattr(provider, "authoritative", False)
            or getattr(provider, "productionEquivalent", False)):
        errors.append("fixture_stub provider must not claim production authority")
    capabilities = getattr(provider, "capabilities", None)
    if not isinstance(capabilities, dict):
        errors.append("provider capabilities must be a dict")
    else:
        missing_caps = [key for key in PROVIDER_REQUIRED_CAPABILITIES
                        if key not in capabilities]
        if missing_caps:
            errors.append(f"provider capabilities missing: {missing_caps}")
    for method_name in ("describe", "predict", "source_fit_manifest"):
        if not callable(getattr(provider, method_name, None)):
            errors.append(f"provider missing callable {method_name}")
    if errors:
        raise ValueError("invalid comparator provider interface: " + "; ".join(errors))
    signature = inspect_signature_provider_predict(provider)
    describe = provider.describe()
    if not isinstance(describe, dict):
        raise ValueError("provider describe() must return a dict")
    if describe.get("contractVersion") != PROVIDER_CONTRACT_VERSION:
        raise ValueError("provider describe contractVersion mismatch")
    for attribute in ("providerId", "providerVersion", "providerKind"):
        if describe.get(attribute) != getattr(provider, attribute):
            raise ValueError(f"provider describe {attribute} mismatch")
    manifest = provider.source_fit_manifest()
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("provider source_fit_manifest() must return a nonempty dict")
    return {
        "valid": True,
        "contractVersion": PROVIDER_CONTRACT_VERSION,
        "providerId": provider.providerId,
        "providerVersion": provider.providerVersion,
        "providerKind": provider.providerKind,
        "authoritative": bool(provider.authoritative),
        "productionEquivalent": bool(provider.productionEquivalent),
        "capabilities": dict(capabilities),
        "predictSignature": signature,
        "sourceFitManifestSha256": canonical_json_sha256(manifest),
    }


def inspect_signature_provider_predict(provider):
    import inspect
    method = provider.predict
    signature = inspect.signature(method)
    params = list(signature.parameters.values())
    allowed = {"case", "case_record", "row", "draw_count", "drawCount", "seed",
               "scoring_weights", "metadata"}
    required = [p for p in params if p.default is p.empty and p.kind in
                (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    if not any(p.name in ("case", "case_record", "row") for p in params) and not required:
        raise ValueError("provider predict must accept a case record")
    extra = [p.name for p in required if p.name not in allowed]
    if extra:
        raise ValueError(f"provider predict has unsupported required arguments: {extra}")
    return str(signature)


def validate_provider_output(output, case=None, *, provider=None,
                             expected_draw_count=None, expected_seed=None,
                             scoring_weights=None):
    if not isinstance(output, dict):
        raise ValueError("provider output must be a dict")
    required = (
        "contractVersion", "providerId", "providerVersion", "providerKind",
        "caseId", "playerId", "gameId", "origin", "scoringVersion",
        "forecastBasis", "coverage", "seed", "drawCount", "scenarioIds",
        "trainingCutoff", "sourceVersions", "configuration", "flags",
        "provenance",
    )
    missing = [field for field in required if field not in output]
    if missing:
        raise ValueError(f"provider output missing required fields: {missing}")
    if output["contractVersion"] != PROVIDER_CONTRACT_VERSION:
        raise ValueError("provider output contractVersion mismatch")
    if provider is not None:
        for field in ("providerId", "providerVersion", "providerKind"):
            if output.get(field) != getattr(provider, field):
                raise ValueError(f"provider output {field} mismatch")
    if case is not None:
        for field in ("caseId", "playerId", "gameId", "origin"):
            if str(output.get(field)) != str(case.get(field)):
                raise ValueError(f"provider output {field} mismatch")
        if case.get("outcomeId") is not None and output.get("outcomeId") is not None \
                and str(output["outcomeId"]) != str(case["outcomeId"]):
            raise ValueError("provider output outcomeId mismatch")
    if not isinstance(output["scoringVersion"], str) or not output["scoringVersion"]:
        raise ValueError("provider output scoringVersion must be nonempty string")
    if not isinstance(output["configuration"], dict) or not output["configuration"]:
        raise ValueError("provider output configuration must be a nonempty dict")
    classification = output["configuration"].get("classification")
    if output.get("providerKind") == "fixture_stub":
        if classification in COMPARATOR_CONFIGURATION_CLASSES:
            raise ValueError(
                "fixture stub output cannot use a production configuration class")
        if classification != "fixture_stub_non_production":
            raise ValueError(
                "fixture stub output must use fixture_stub_non_production")
    elif classification not in COMPARATOR_CONFIGURATION_CLASSES:
        raise ValueError(
            f"unsupported configuration classification: {classification!r}")
    if not isinstance(output["flags"], dict):
        raise ValueError("provider output flags must be a dict")
    if output["flags"].get("canonicalValidationValid") is False:
        raise ValueError("provider output failed canonical scoring-line validation")
    declared_schema = output["flags"].get("exportSchemaVersion")
    if declared_schema is not None and \
            str(declared_schema) != A03A_RESEARCH_EXPORT_SCHEMA_VERSION:
        raise ValueError(
            f"provider output exportSchemaVersion {declared_schema!r} is not "
            f"{A03A_RESEARCH_EXPORT_SCHEMA_VERSION!r}")
    if not isinstance(output["provenance"], dict) or not output["provenance"]:
        raise ValueError("provider output provenance must be a nonempty dict")
    if not isinstance(output["sourceVersions"], dict):
        raise ValueError("provider output sourceVersions must be a dict")
    coverage = output["coverage"]
    if isinstance(coverage, str):
        coverage_dict = {"status": coverage}
    elif isinstance(coverage, dict):
        coverage_dict = coverage
    else:
        raise ValueError("provider coverage must be a dict or string")
    status = str(coverage_dict.get("status", "")).casefold()
    if status not in {"usable", "fallback", "unavailable", "excluded"}:
        raise ValueError(f"unsupported provider coverage status: {status!r}")
    seed = output["seed"]
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("provider output seed must be an integer")
    if expected_seed is not None and int(seed) != int(expected_seed):
        raise ValueError("provider output seed mismatch")
    n = int(output["drawCount"])
    if expected_draw_count is not None and n != int(expected_draw_count):
        raise ValueError("provider output draw count mismatch")
    scenario_ids = output["scenarioIds"]
    if not isinstance(scenario_ids, (list, tuple, np.ndarray)):
        raise ValueError("provider scenarioIds must be an array")
    scenario_ids = [str(item) for item in scenario_ids]
    has_box = output.get("boxScoreDraws") is not None
    has_scores = output.get("scoreDraws") is not None
    override = bool(output.get("externalZeroOverride")
                    or output.get("overrideApplied")
                    or output.get("forecastBasis") == "official_status_zero")
    complete_fields = None
    line_count = 0
    if override:
        if status != "usable":
            raise ValueError("official status override must have usable coverage")
        if n < 0:
            raise ValueError("provider draw count must be nonnegative")
        if len(scenario_ids) != n or len(set(scenario_ids)) != n or any(
                not item for item in scenario_ids):
            raise ValueError("official status scenarioIds must align with draw count")
        if n:
            scores = output.get("scoreDraws")
            if not isinstance(scores, (list, tuple, np.ndarray)) or len(scores) != n:
                raise ValueError("official status override requires zero scoreDraws")
            arr = np.asarray(scores, dtype=float)
            if not np.all(np.isfinite(arr)) or np.any(arr != 0):
                raise ValueError("official status override scoreDraws must be zero")
        if has_box or output.get("minutesDraws") is not None:
            raise ValueError("official status override must not invent played-game lines")
    elif status in {"usable", "fallback"}:
        if output.get("forecastBasis") == "unavailable":
            raise ValueError("unavailable forecastBasis cannot have usable coverage")
        if len(scenario_ids) != n or len(set(scenario_ids)) != n or any(
                not item for item in scenario_ids):
            raise ValueError("provider scenarioIds must align with draw count")
        if not has_scores:
            raise ValueError("usable/fallback provider output requires scoreDraws")
        scores = np.asarray(output["scoreDraws"], dtype=float)
        if scores.ndim != 1 or len(scores) != n or not np.all(np.isfinite(scores)):
            raise ValueError("provider scoreDraws must be finite length N")
        if not has_box:
            # Score-only output is valid but not rescoreable; it never invents
            # minutes and validating identity requires matching scoring version.
            if output.get("minutesDraws") is not None:
                raise ValueError(
                    "score-only provider output must not invent minutesDraws")
            if scoring_weights is not None and \
                    str(output["scoringVersion"]) != scoring_version(dict(scoring_weights)):
                raise ValueError("score-only output scoringVersion mismatch")
        else:
            complete_fields = _normalize_pe_complete_fields(output["boxScoreDraws"])
            line_count = n
            minutes = _normalize_minutes(output.get("minutesDraws"), n,
                                         required=True)
            produced_weights = output.get("scoringWeights")
            verify_weights = produced_weights
            if not verify_weights and scoring_weights is not None and \
                    str(output["scoringVersion"]) == scoring_version(
                        dict(scoring_weights)):
                verify_weights = dict(scoring_weights)
            if verify_weights:
                rescored = rescore_complete_lines(
                    complete_fields, minutes, verify_weights)
                if max(abs(a - b) for a, b in zip(rescored, scores)) > 1e-7:
                    raise ValueError(
                        "provider scoreDraws disagree with exported complete lines")
    elif status in {"unavailable", "excluded"}:
        if has_box or output.get("minutesDraws") is not None:
            raise ValueError("unavailable/excluded output must not carry lines")
        if output.get("scoreDraws") is not None and n:
            if len(output["scoreDraws"]) != n:
                raise ValueError("unavailable scoreDraws length mismatch")
        if scenario_ids and len(scenario_ids) not in {n, 0}:
            raise ValueError("unavailable scenarioIds length mismatch")
    return {
        "valid": True,
        "contractVersion": PROVIDER_CONTRACT_VERSION,
        "drawCount": n,
        "lineDrawCount": line_count,
        "hasCompleteLines": bool(complete_fields is not None),
        "rescoringAvailable": bool(complete_fields is not None),
        "coverageStatus": status,
        "forecastBasis": output.get("forecastBasis"),
        "configurationClassification": classification,
        "productionComparatorEligible": classification in {
            "verified_production_reference",
            "historically_reconstructable_reference"},
        "externalZeroOverride": override,
        "canonicalFields": list(MODEL_COUNTS) if complete_fields else [],
        "scenarioIds": scenario_ids,
    }


def select_historical_calibration_reference(records, *, origin, target_date=None,
                                            known_bound=None, scoring_version_value=None,
                                            policy="strict", model_version=None,
                                            allow_legacy=True,
                                            allow_availability_unknown=True,
                                            lineage_prefixes=(
                                                "quarter-role-closing-",
                                                "quarter-conditional-",
                                            )):
    """Find an A01-eligible older released calibration artifact as a reference.

    This is deliberately separate from current released selection: it may only
    be used when explicitly labelled as a historically reconstructed reference,
    and every artifact still passes the same fit-cutoff/availability/scoring
    eligibility rules.  Uncalibrated fallback remains non-authoritative.
    """
    origin_iso = iso_timestamp(origin)
    candidates = []
    eligible = []
    for record in records or ():
        if record.get("kind") != "calibration":
            continue
        record_model = str(record.get("modelVersion") or record.get("version") or "")
        if model_version is not None and record_model == str(model_version):
            continue
        if not any(record_model.startswith(prefix) for prefix in lineage_prefixes):
            continue
        ok, reason, labels = evaluate_artifact_eligibility(
            record, origin=origin_iso, target_date=target_date, policy=policy,
            model_version=None, scoring_version_value=scoring_version_value,
            version=None, allow_legacy=allow_legacy,
            allow_availability_unknown=allow_availability_unknown,
            known_bound=known_bound)
        candidates.append({
            "key": record.get("key"), "kind": "calibration",
            "modelVersion": record.get("modelVersion"),
            "version": record.get("version"),
            "fitCutoff": record.get("fitCutoff"),
            "availableAt": record.get("availableAt"),
            "legacy": record.get("legacy"), "eligible": ok,
            "reason": reason, "labels": list(labels), "selected": False,
        })
        if ok and record.get("payload") is not None:
            eligible.append((record, list(labels), candidates[-1]))
    if not eligible:
        return {
            "available": False, "kind": "calibration",
            "reason": "NO_ELIGIBLE_HISTORICAL_CALIBRATION_ARTIFACT",
            "candidates": candidates, "origin": origin_iso,
            "historicalReference": True,
        }

    def release_suffix(record):
        text = str(record.get("modelVersion") or record.get("version") or "")
        digits = ""
        for char in reversed(text):
            if char.isdigit():
                digits = char + digits
            elif digits:
                break
        return int(digits) if digits else 0

    def sort_key(item):
        record, labels, _ = item
        record_model = str(record.get("modelVersion") or "")
        family = 2 if record_model.startswith("quarter-role-closing-") else 1
        return (family, release_suffix(record),
                record.get("fitCutoff") or "", record.get("availableAt") or "",
                record.get("key") or "")

    record, labels, entry = max(eligible, key=sort_key)
    entry["selected"] = True
    record_model = str(record.get("modelVersion") or record.get("version") or "")
    labels = list(labels) + [
        "HISTORICAL_RELEASED_ARTIFACT_REFERENCE",
        f"HISTORICAL_ARTIFACT_MODEL_VERSION_MISMATCH:{record_model}",
    ]
    return {
        "available": True,
        "kind": "calibration",
        "key": record.get("key"),
        "record": record,
        "payload": record.get("payload"),
        "fitCutoff": record.get("fitCutoff"),
        "availableAt": record.get("availableAt"),
        "modelVersion": record.get("modelVersion"),
        "version": record.get("version"),
        "scoringVersion": record.get("scoringVersion"),
        "legacy": bool(record.get("legacy")),
        "approximation": True,
        "approximationLabels": list(dict.fromkeys(labels)),
        "strictProspective": False,
        "historicalReference": True,
        "candidates": candidates,
        "origin": origin_iso,
    }


def _summarize_model_provenance(provenance):
    result = {}
    for kind, item in (provenance or {}).items():
        if not isinstance(item, dict):
            continue
        summary = {}
        for key in ("fitMode", "artifactKey", "fitCutoff", "availableAt",
                    "legacy", "strictProspective", "approximationLabels",
                    "available", "status", "blockOrigin", "retrospective"):
            if key in item:
                summary[key] = copy.deepcopy(item[key])
        result[str(kind)] = summary
    return result


def _summarize_sources(evidence):
    sources = evidence.get("sources") or {}
    output = {}
    for key, value in sources.items():
        if not isinstance(value, dict):
            output[str(key)] = _to_builtin(value)
            continue
        keep = {}
        for field in ("status", "selectedRows", "revisionRowsSelected",
                      "currentRowsSelected", "futureKnownRowsExcluded",
                      "futureDatedRowsExcluded", "sameDayRowsExcluded",
                      "legacyBlankKnownFromRows", "source", "strictPointInTime",
                      "reason", "approximation", "manualEventsKnown",
                      "derivedTradeEventsKnown", "disabled"):
            if field in value:
                keep[field] = copy.deepcopy(value[field])
        if keep:
            output[str(key)] = keep
    return output


def classify_released_configuration(evidence, *, trace=None, result=None,
                                    historical_selection=None):
    """Classify applied/available configuration and provenance honestly.

    The three production-side classes are:
    * verified_production_reference: strict eligible released artifacts/inputs;
    * historically_reconstructable_reference: production mechanics using
      A01-eligible legacy/historical artifacts or prefix fits, explicitly
      labelled;
    * non_authoritative_uncalibrated_diagnostic: missing/ablated calibration;
      usable only as an explicitly non-authoritative diagnostic.
    """
    trace = trace or {}
    result = result or {}
    calibration = evidence.get("calibration")
    artifact = {}
    source = None
    uncalibrated = False
    if isinstance(calibration, dict):
        source = calibration.get("source")
        artifact = (calibration.get("_artifact")
                    if isinstance(calibration.get("_artifact"), dict) else {})
        uncalibrated = bool(
            source == "uncalibrated_fallback"
            or artifact.get("source") == "uncalibrated_fallback"
            or calibration.get("calibrated") is False)
    else:
        uncalibrated = True
    historical = bool(
        (isinstance(calibration, dict)
         and (calibration.get("historicalReference")
              or source in {"retrospective_prefix_fit",
                            "historical_released_artifact_reference"}))
        or artifact.get("source") == "retrospective_prefix_fit"
        or (historical_selection and historical_selection.get("available")))
    artifact_labels = list(dict.fromkeys(
        list(artifact.get("approximationLabels") or [])
        + (list(historical_selection.get("approximationLabels") or [])
           if isinstance(historical_selection, dict) else [])))
    input_approximations = list(dict.fromkeys(evidence.get("approximations") or []))
    reasons = []
    if uncalibrated:
        classification = "non_authoritative_uncalibrated_diagnostic"
        reasons.append("UNCALIBRATED_FALLBACK")
        if "calibration" in (evidence.get("ablations") or []) or not evidence.get(
                "calibration") and trace.get("calibration") == "ablated":
            reasons.append("CALIBRATION_ABLATED")
        else:
            reasons.append("NO_ELIGIBLE_RELEASED_CALIBRATION")
    elif historical:
        classification = "historically_reconstructable_reference"
        reasons.append("HISTORICAL_RECONSTRUCTABLE_REFERENCE")
    else:
        artifact_strict = bool(
            artifact.get("strictProspective") is True
            and not artifact.get("legacy")
            and not artifact_labels)
        evidence_strict = bool(evidence.get("strictProspective"))
        if artifact_strict and evidence_strict:
            classification = "verified_production_reference"
            reasons.append("STRICT_ELIGIBLE_RELEASED_CONFIGURATION")
        else:
            classification = "historically_reconstructable_reference"
            reasons.append("ELIGIBLE_RELEASED_ARTIFACT_WITH_APPROXIMATION_LABELS")
            if not artifact_strict:
                reasons.append("ARTIFACT_NOT_STRICT_PROSPECTIVE")
            if not evidence_strict:
                reasons.append("INPUTS_HAVE_APPROXIMATION_OR_UNAVAILABLE_LABELS")
    model_provenance = _summarize_model_provenance(
        evidence.get("modelProvenance") or {})
    applied = {
        "calibration": bool(isinstance(calibration, dict) and not uncalibrated),
        "calibrationStatus": result.get("calibrationStatus"),
        "calibrationVersion": (
            (trace.get("calibration") or {}).get("artifactKey")
            if isinstance(trace.get("calibration"), dict)
            else artifact.get("key") or artifact.get("version")),
        "role": bool(result.get("roleModel") or trace.get("roleModelApplied")),
        "roleStatus": trace.get("role") or evidence.get("role"),
        "matchup": bool((result.get("matchup") or {}).get("appliedToProjection")
                        or trace.get("matchupApplied")),
        "matchupStatus": trace.get("context"),
        "closing": bool((result.get("closingScenarios") or {}).get(
            "appliedToProjection") or trace.get("closingApplied")),
        "closingStatus": trace.get("closing"),
        "injury": trace.get("injury"),
        "joint": bool((result.get("jointSimulator") or {}).get("applied")),
        "historicalBlendWeight": result.get("historicalBlendWeight"),
        "ablations": list(evidence.get("ablations") or []),
    }
    available = {
        "scoring": bool(evidence.get("scoring")),
        "scoringSource": (evidence.get("scoringProvenance") or {}).get("source"),
        "calibrationArtifact": bool(
            isinstance(calibration, dict) and not uncalibrated),
        "historicalCalibrationArtifact": bool(
            isinstance(historical_selection, dict)
            and historical_selection.get("available")),
        "roleHmm": evidence.get("hmm") is not None,
        "rolePriors": evidence.get("rolePriors") is not None,
        "closingModel": evidence.get("closing") is not None,
        "teamHistory": evidence.get("teamHistory") is not None,
        "injuryEvidenceCount": len(evidence.get("injuries") or {}),
        "appearanceRows": len(evidence.get("appearanceRows") or {}),
        "sources": _summarize_sources(evidence),
    }
    calibration_summary = {
        "source": source,
        "artifactKey": artifact.get("key"),
        "fitCutoff": artifact.get("fitCutoff"),
        "availableAt": artifact.get("availableAt"),
        "legacy": artifact.get("legacy"),
        "strictProspective": artifact.get("strictProspective"),
        "modelVersion": artifact.get("modelVersion"),
        "version": artifact.get("version"),
        "scoringVersion": artifact.get("scoringVersion", evidence.get("scoringVersion")),
        "historicalReference": historical,
        "artifactReasons": list(evidence.get("ablation") or []),
    }
    if isinstance(historical_selection, dict) and historical_selection.get("available"):
        calibration_summary["historicalSelection"] = {
            "key": historical_selection.get("key"),
            "fitCutoff": historical_selection.get("fitCutoff"),
            "availableAt": historical_selection.get("availableAt"),
            "modelVersion": historical_selection.get("modelVersion"),
            "version": historical_selection.get("version"),
            "legacy": historical_selection.get("legacy"),
            "approximationLabels": historical_selection.get(
                "approximationLabels") or [],
        }
    return _to_builtin({
        "classification": classification,
        "authoritative": classification != "non_authoritative_uncalibrated_diagnostic",
        "productionEquivalent": classification in {
            "verified_production_reference",
            "historically_reconstructable_reference"},
        "verifiedProduction": classification == "verified_production_reference",
        "historicalReference": classification == "historically_reconstructable_reference",
        "diagnosticOnly": classification == "non_authoritative_uncalibrated_diagnostic",
        "reasons": reasons,
        "approximationLabels": list(dict.fromkeys(
            artifact_labels + input_approximations)),
        "artifactApproximationLabels": artifact_labels,
        "inputApproximations": input_approximations,
        "calibration": calibration_summary,
        "applied": applied,
        "available": available,
        "modelProvenance": model_provenance,
        "modelVersion": evidence.get("modelVersion") or VERSION,
        "scoringVersion": evidence.get("scoringVersion"),
        "unavailable": copy.deepcopy(evidence.get("unavailable") or []),
    })


class ReleasedProductionComparatorProvider:
    """Production-equivalent released-model comparator provider.

    Builds normal origin-aware evidence through :class:`EvidenceIndex`,
    attaches eligible archived/prefix role, closing and calibration models and
    calls :func:`production_forecast` with the opt-in research export.  Only
    the private ``_research`` payload is consumed; the normal forecast response
    is unchanged.  Configuration provenance distinguishes a verified
    production reference from a historically reconstructed reference and from
    an explicitly non-authoritative uncalibrated diagnostic.
    """

    providerId = "released_production_comparator"
    providerVersion = "a03b-released-comparator-1"
    providerKind = "production"
    authoritative = True
    productionEquivalent = True
    capabilities = _provider_capabilities(True, stub=False)

    def __init__(self, evidence_source, *, index=None, policy="strict",
                 model_version=None, scoring_mode="origin_snapshot",
                 calibration_mode="artifact_then_uncalibrated",
                 historical_reference=True, fit_models=True,
                 artifacts_only=False, include_role=True,
                 include_closing=True, include_context=True,
                 include_team=True, include_role_events=True,
                 include_injuries=True, include_schedule=False,
                 include_calibration=True, allow_legacy=True,
                 fit_mode="retrospective_prefix_fit",
                 lead_calibration=None, lead_timing=None,
                 source_fit_manifest_extra=None):
        if scoring_mode not in {"origin_snapshot", "explicit"}:
            raise ValueError("scoring_mode must be origin_snapshot or explicit")
        if calibration_mode not in {"artifact_then_uncalibrated", "prefix", "none"}:
            raise ValueError("unsupported calibration_mode")
        self.policy = policy
        self.model_version = model_version or VERSION
        self.scoring_mode = scoring_mode
        self.calibration_mode = calibration_mode
        self.historical_reference = bool(historical_reference)
        self.fit_models = bool(fit_models)
        self.artifacts_only = bool(artifacts_only)
        self.include_role = bool(include_role)
        self.include_closing = bool(include_closing)
        self.include_context = bool(include_context)
        self.include_team = bool(include_team)
        self.include_role_events = bool(include_role_events)
        self.include_injuries = bool(include_injuries)
        self.include_schedule = bool(include_schedule)
        self.include_calibration = bool(include_calibration)
        self.allow_legacy = bool(allow_legacy)
        self.fit_mode = fit_mode
        self.lead_calibration = lead_calibration
        self.lead_timing = lead_timing
        self.source_fit_manifest_extra = dict(source_fit_manifest_extra or {})
        self._owned_connection = None
        self._evidence_builder = None
        self._evidence_cache = {}
        self._manifest_cache = None
        if callable(evidence_source) and not isinstance(evidence_source, (str, Path)):
            self._evidence_builder = evidence_source
            self._index = index
            self._source_kind = "callable"
        else:
            if isinstance(evidence_source, EvidenceIndex):
                self._index = evidence_source
                self._source_kind = "evidence_index"
            elif isinstance(evidence_source, (str, Path)):
                path = Path(evidence_source).resolve()
                uri = "file:" + str(path) + "?mode=ro"
                self._owned_connection = sqlite3.connect(uri, uri=True)
                self._index = EvidenceIndex(self._owned_connection)
                self._source_kind = "sqlite_read_only"
            else:
                self._index = EvidenceIndex(evidence_source)
                self._source_kind = "sqlite_connection"

    def close(self):
        if self._owned_connection is not None:
            self._owned_connection.close()
            self._owned_connection = None

    def _artifact_manifest(self):
        if self._index is None:
            return []
        records = []
        for record in self._index.artifact_records:
            entry = {
                "key": record.get("key"), "kind": record.get("kind"),
                "modelVersion": record.get("modelVersion"),
                "version": record.get("version"),
                "scoringVersion": record.get("scoringVersion"),
                "fitCutoff": record.get("fitCutoff"),
                "availableAt": record.get("availableAt"),
                "legacy": bool(record.get("legacy")),
                "strictProspectiveFlag": record.get("strictProspectiveFlag"),
            }
            try:
                entry["payloadSha256"] = canonical_json_sha256(
                    record.get("payload"))
            except Exception:
                entry["payloadSha256"] = None
            records.append(entry)
        return sorted(records, key=lambda item: str(item.get("key") or ""))

    def source_fit_manifest(self):
        if self._manifest_cache is not None:
            return copy.deepcopy(self._manifest_cache)
        source_counts = {}
        input_names = []
        if self._index is not None:
            source_counts = {
                "appearanceRecords": len(self._index.appearance_records),
                "teamGameRecords": len(self._index.team_records),
                "snapshots": len(self._index.snapshots),
                "artifactRecords": len(self._index.artifact_records),
            }
            input_names = sorted(str(name) for name in (self._index.inputs or {}))
        manifest = {
            "contractVersion": PROVIDER_CONTRACT_VERSION,
            "providerId": self.providerId,
            "providerVersion": self.providerVersion,
            "providerKind": self.providerKind,
            "modelVersion": self.model_version,
            "policy": self.policy,
            "scoringMode": self.scoring_mode,
            "calibrationMode": self.calibration_mode,
            "historicalReference": self.historical_reference,
            "fitMode": self.fit_mode,
            "fitModels": self.fit_models,
            "artifactsOnly": self.artifacts_only,
            "include": {
                "role": self.include_role,
                "closing": self.include_closing,
                "context": self.include_context,
                "team": self.include_team,
                "roleEvents": self.include_role_events,
                "injuries": self.include_injuries,
                "schedule": self.include_schedule,
                "calibration": self.include_calibration,
            },
            "sourceKind": self._source_kind,
            "sourceCounts": source_counts,
            "inputNames": input_names,
            "artifactManifest": self._artifact_manifest(),
            "extra": copy.deepcopy(self.source_fit_manifest_extra),
        }
        manifest["sourceFingerprint"] = canonical_json_sha256(manifest)
        self._manifest_cache = manifest
        return copy.deepcopy(manifest)

    def describe(self):
        manifest = self.source_fit_manifest()
        return _to_builtin({
            "contractVersion": PROVIDER_CONTRACT_VERSION,
            "providerId": self.providerId,
            "providerVersion": self.providerVersion,
            "providerKind": self.providerKind,
            "authoritative": self.authoritative,
            "productionEquivalent": self.productionEquivalent,
            "stub": False,
            "capabilities": dict(self.capabilities),
            "modelVersion": self.model_version,
            "scoringMode": self.scoring_mode,
            "calibrationMode": self.calibration_mode,
            "historicalReference": self.historical_reference,
            "sourceFitManifestSha256": canonical_json_sha256(manifest),
            "sourceFingerprint": manifest.get("sourceFingerprint"),
        })

    def _evidence_key(self, case, requested_weights):
        return (
            SNAPSHOT_SCOPE_CONTRACT_VERSION,
            getattr(self._index, "revision_token", None),
            str(case.get("origin")), str(case.get("targetDate"))[:10],
            str(case.get("league")), str(case.get("season")),
            str(case.get("roster") or case.get("rosterId") or ""),
            self.policy, self.scoring_mode, self.calibration_mode,
            canonical_json_sha256(requested_weights or {}),
        )

    def _evidence_for_case(self, case, requested_weights):
        key = self._evidence_key(case, requested_weights)
        if key in self._evidence_cache:
            return self._evidence_cache[key]
        origin = iso_timestamp(case["origin"])
        target_date = str(case["targetDate"])[:10]
        case_roster = case.get("roster") or case.get("rosterId")
        if self._evidence_builder is not None:
            built = self._evidence_builder(case)
            if not isinstance(built, dict):
                raise ValueError("evidence builder must return a dict")
            evidence = copy.copy(built)
            evidence["modelProvenance"] = dict(evidence.get("modelProvenance") or {})
            evidence["approximations"] = list(evidence.get("approximations") or [])
            evidence["unavailable"] = list(evidence.get("unavailable") or [])
            evidence["ablations"] = list(evidence.get("ablations") or [])
        else:
            if self._index is None:
                raise ValueError("production provider requires evidence source or index")
            if requested_weights is None:
                raise ValueError(f"case {case.get('caseId')} has no scoring weights")
            kwargs = {
                "target_date": target_date, "policy": self.policy,
                "model_version": self.model_version,
                "calibration_mode": (self.calibration_mode
                                     if self.include_calibration else "none"),
                "include_team": self.include_team,
                "include_role_events": self.include_role_events,
                "include_injuries": self.include_injuries,
                "include_opportunity": False,
                "include_schedule": self.include_schedule,
                "league": case.get("league"), "season": case.get("season"),
                "roster": case_roster,
            }
            if self.scoring_mode == "origin_snapshot":
                kwargs["fallback_weights"] = dict(requested_weights)
                kwargs["fallback_scoring_provenance"] = (
                    "provider_requested_scoring_weights_fallback")
            else:
                kwargs["scoring_weights"] = dict(requested_weights)
                kwargs["scoring_provenance"] = "provider_explicit_scoring_weights"
            evidence = self._index.evidence(origin, **kwargs)
            if not evidence.get("scoring") and requested_weights:
                evidence["scoring"] = dict(requested_weights)
                evidence["scoringVersion"] = scoring_version(dict(requested_weights))
                evidence["scoringProvenance"] = {
                    "contractVersion": SNAPSHOT_SCOPE_CONTRACT_VERSION,
                    "source": "provider_requested_scoring_weights_fallback",
                    "strictPointInTime": False,
                    "approximation": "NO_ORIGIN_SNAPSHOT_FALLBACK_LEAGUE_WEIGHTS",
                    "requestedLeague": _scope_text(case.get("league")),
                    "requestedSeason": _scope_season(case.get("season"))[0],
                    "requestedRoster": _scope_text(case_roster),
                    "scoringWeightsSha256": _scope_digest(dict(requested_weights)),
                }
                if "NO_ORIGIN_SNAPSHOT_FALLBACK_LEAGUE_WEIGHTS" not in evidence["approximations"]:
                    evidence["approximations"].append(
                        "NO_ORIGIN_SNAPSHOT_FALLBACK_LEAGUE_WEIGHTS")
        if not evidence.get("scoring") and requested_weights:
            evidence["scoring"] = dict(requested_weights)
            evidence["scoringVersion"] = scoring_version(dict(requested_weights))
            evidence["scoringProvenance"] = {
                "contractVersion": SNAPSHOT_SCOPE_CONTRACT_VERSION,
                "source": "provider_requested_scoring_weights_fallback",
                "strictPointInTime": False,
                "approximation": "NO_ORIGIN_SNAPSHOT_FALLBACK_LEAGUE_WEIGHTS",
                "requestedLeague": _scope_text(case.get("league")),
                "requestedSeason": _scope_season(case.get("season"))[0],
                "requestedRoster": _scope_text(case_roster),
                "scoringWeightsSha256": _scope_digest(dict(requested_weights)),
            }
            if "NO_ORIGIN_SNAPSHOT_FALLBACK_LEAGUE_WEIGHTS" not in evidence[
                    "approximations"]:
                evidence["approximations"].append(
                    "NO_ORIGIN_SNAPSHOT_FALLBACK_LEAGUE_WEIGHTS")
        evidence.setdefault("modelProvenance", {})
        historical_selection = None
        if self._index is not None:
            attach_production_models(
                self._index, evidence, fit_models=self.fit_models,
                artifacts_only=self.artifacts_only,
                include_hmm=self.include_role, include_priors=self.include_role,
                include_closing=self.include_closing, allow_legacy=self.allow_legacy,
                fit_mode=self.fit_mode)
            if self.include_calibration and self.historical_reference:
                calibration = evidence.get("calibration")
                uncalibrated = bool(
                    not isinstance(calibration, dict)
                    or calibration.get("source") == "uncalibrated_fallback")
                if uncalibrated:
                    historical_selection = select_historical_calibration_reference(
                        self._index.artifact_records, origin=origin,
                        target_date=target_date,
                        policy=evidence.get("policy", self.policy),
                        scoring_version_value=evidence.get("scoringVersion"),
                        known_bound=evidence.get("knownDateBound"),
                        model_version=self.model_version,
                        allow_legacy=self.allow_legacy)
                    if historical_selection.get("available"):
                        payload = copy.deepcopy(historical_selection.get("payload") or {})
                        if not isinstance(payload, dict):
                            payload = {}
                        payload["source"] = "historical_released_artifact_reference"
                        payload["historicalReference"] = True
                        payload["modelVersion"] = (
                            payload.get("modelVersion")
                            or historical_selection.get("modelVersion"))
                        payload["_artifact"] = {
                            "key": historical_selection.get("key"),
                            "fitCutoff": historical_selection.get("fitCutoff"),
                            "availableAt": historical_selection.get("availableAt"),
                            "legacy": historical_selection.get("legacy"),
                            "strictProspective": False,
                            "approximationLabels": list(
                                historical_selection.get("approximationLabels") or []),
                            "modelVersion": historical_selection.get("modelVersion"),
                            "version": historical_selection.get("version"),
                            "scoringVersion": historical_selection.get("scoringVersion"),
                            "selectedBy": "historical_reference_selection",
                        }
                        evidence["calibration"] = payload
                        evidence["calibrationSelection"] = historical_selection
                        for label in historical_selection.get("approximationLabels") or []:
                            if label not in evidence["approximations"]:
                                evidence["approximations"].append(label)
                        evidence["historicalCalibrationReference"] = True
        evidence["_resolvedRequestedScoringVersion"] = scoring_version(
            dict(requested_weights or {}))
        evidence["_historicalCalibrationSelection"] = historical_selection
        self._evidence_cache[key] = evidence
        return evidence

    def predict(self, case, draw_count=320, seed=None, scoring_weights=None,
                metadata=None):
        if not isinstance(case, dict):
            raise ValueError("case must be a dict")
        for field in ("caseId", "origin", "targetDate", "gameId", "playerId"):
            if case.get(field) is None or str(case.get(field)) == "":
                raise ValueError(f"case missing required field: {field}")
        n = int(draw_count)
        if n < 1:
            raise ValueError("draw_count must be positive")
        requested_weights = (dict(scoring_weights) if scoring_weights is not None
                             else dict(case.get("scoringWeights") or {}) or None)
        if not requested_weights:
            raise ValueError("scoring weights are required for production comparator")
        pid = str(case["playerId"])
        if seed is None:
            seed = int(case["seed"]) if case.get("seed") is not None else deployment_seed(pid)
        else:
            if isinstance(seed, bool):
                raise ValueError("seed must be an integer")
            seed = int(seed)
        evidence = self._evidence_for_case(case, requested_weights)
        historical_selection = evidence.get("_historicalCalibrationSelection")
        target_date = str(case["targetDate"])[:10]
        team = case.get("team")
        opponent = case.get("opponent")
        home_away = case.get("homeAway")
        if home_away in (1, 1.0, True, "1", "home", "Home"):
            home, away = team, opponent
        elif home_away in (0, 0.0, False, "0", "away", "Away"):
            home, away = opponent, team
        else:
            home, away = team, opponent
        game = {
            "id": str(case["gameId"]), "gameId": str(case["gameId"]),
            "date": target_date, "home": home, "away": away,
            "week": int(case.get("week") or 0),
            "tipoff": case.get("targetScheduledTipoff"),
        }
        override = bool((case.get("coverage") or {}).get("statusOverride"))
        known_status = case.get("knownStatus") or {}
        known_category = str(known_status.get("category") or "").casefold()
        injury = None
        # External zero override is reserved for official Out/Doubtful only;
        # non-official or missing categories must never be coerced to zero.
        if override and known_category in {"out", "doubtful"}:
            injury = {
                "status": known_category,
                "statusPublishedAt": known_status.get("publishedAt"),
                "source": "case_known_status_contract",
                "provenance": known_status.get(
                    "provenance", "case_known_status"),
                "note": "Official Out/Doubtful external zero override",
            }
        person = (evidence.get("peopleAtOrigin") or {}).get(pid)
        player_obj = {"id": pid, "team": team}
        if isinstance(person, dict):
            for key in ("name", "team", "nbaTeamId", "position"):
                if person.get(key) is not None:
                    player_obj[key] = person[key]
        if player_obj.get("nbaTeamId") is None and isinstance(team, str) and team.isdigit():
            player_obj["nbaTeamId"] = team
        trace = {}
        internal = {}
        result = production_forecast(
            evidence, player_id=pid, game=game, team=team, opponent=opponent,
            player=player_obj, target_date=target_date, injury=injury, n=n,
            seed=seed, include_role=self.include_role,
            include_closing=self.include_closing,
            include_context=self.include_context,
            include_calibration=self.include_calibration,
            use_evidence_injury=True, trace=trace, internal=internal,
            issued_at=case["origin"], lead_calibration=self.lead_calibration,
            lead_timing=self.lead_timing,
            research_export={"caseId": case["caseId"]})
        configuration = classify_released_configuration(
            evidence, trace=trace, result=result,
            historical_selection=historical_selection)
        research = result.get("_research") or {}
        used_weights = dict(evidence.get("scoring") or requested_weights)
        out_scoring_version = (research.get("scoringVersion")
                               or evidence.get("scoringVersion")
                               or scoring_version(used_weights))
        model_version = research.get("modelVersion") or evidence.get(
            "modelVersion") or self.model_version
        base_output = {
            "contractVersion": PROVIDER_CONTRACT_VERSION,
            "providerId": self.providerId,
            "providerVersion": self.providerVersion,
            "providerKind": self.providerKind,
            "caseId": case["caseId"],
            "outcomeId": case.get("outcomeId"),
            "playerId": pid, "gameId": str(case["gameId"]),
            "origin": iso_timestamp(case["origin"]),
            "targetDate": target_date,
            "league": case.get("league") or "unknown",
            "featureVersion": case.get("featureVersion"),
            "scoringVersion": out_scoring_version,
            "scoringWeights": _to_builtin(used_weights),
            "modelVersion": model_version,
            "seed": int(seed), "drawCount": int(n),
            "trainingCutoff": (
                configuration.get("calibration", {}).get("fitCutoff")
                or evidence.get("knownDateBound")),
            "sourceVersions": {
                "provider": self.providerVersion,
                "contract": PROVIDER_CONTRACT_VERSION,
                "model": model_version,
                "scoring": out_scoring_version,
                "forecastModelVersion": VERSION,
                "configurationClass": configuration.get("classification"),
            },
            "configuration": configuration,
            "provenance": {
                "provider": {
                    "providerId": self.providerId,
                    "providerVersion": self.providerVersion,
                    "providerKind": self.providerKind,
                    "nonProductiveStub": False,
                },
                "originProvenance": _to_builtin(trace),
                "modelProvenance": configuration.get("modelProvenance"),
                "sources": configuration.get("available", {}).get("sources"),
                "approximations": list(evidence.get("approximations") or []),
                "unavailable": copy.deepcopy(evidence.get("unavailable") or []),
                "scoringProvenance": _to_builtin(
                    evidence.get("scoringProvenance") or {}),
                "evidenceScope": _to_builtin(
                    evidence.get("evidenceScope") or {}),
                "identityProvenance": _to_builtin(
                    (evidence.get("sources") or {}).get("identity") or {}),
                "requestedScoringVersion": scoring_version(requested_weights),
                "requestedScoringVersionMatched": bool(
                    scoring_version(requested_weights) == out_scoring_version),
                "note": (
                    "Released production model forecast with opt-in research "
                    "complete-line export; configuration classification is "
                    "reported explicitly."),
            },
            "metadata": copy.deepcopy(metadata) if metadata is not None else None,
        }
        forecast_basis = result.get("forecastBasis")
        if forecast_basis == "official_status_zero":
            scenario_ids = [
                f"{case['caseId']}::official-zero::{index:04d}"
                for index in range(n)]
            base_output.update({
                "forecastBasis": "official_status_zero",
                "coverage": {
                    "status": "usable", "reason": "official_status_override",
                    "overrideApplied": True, "externalZeroOverride": True,
                    "rescoringAvailable": False,
                    "configurationClassification": configuration.get("classification"),
                    "productionComparatorEligible": configuration.get(
                        "productionEquivalent", False),
                },
                "drawCount": n, "lineDrawCount": 0,
                "scenarioIds": scenario_ids,
                "scoreDraws": [0.0] * n,
                "boxScoreDraws": None, "minutesDraws": None,
                "externalZeroOverride": True, "overrideApplied": True,
                "flags": {
                    "externalZeroOverride": True,
                    "statusOverride": ((injury or {}).get("status")
                                       or (result.get("reasonCodes") or ["out"])[0].lower()),
                },
                "lineEvidence": {
                    "lineDrawCount": 0,
                    "note": "official Out/Doubtful external zero override; no played-game line invented",
                },
            })
            return _to_builtin(base_output)
        if forecast_basis != "assumes_playing":
            reason = ((result.get("reasonCodes") or ["UNAVAILABLE"])[0])
            unavailable_coverage = {
                "status": "unavailable", "reason": reason,
                "rescoringAvailable": False,
                "configurationClassification": configuration.get("classification"),
                "productionComparatorEligible": configuration.get(
                    "productionEquivalent", False),
            }
            donor_coverage = result.get("donorCoverage")
            if isinstance(donor_coverage, dict) and donor_coverage.get("missingScoreFields"):
                unavailable_coverage["missingCounts"] = list(
                    donor_coverage.get("missingScoreFields") or [])
            base_output.update({
                "forecastBasis": forecast_basis or "unavailable",
                "coverage": unavailable_coverage,
                "drawCount": n, "lineDrawCount": 0, "scenarioIds": [],
                "scoreDraws": None, "boxScoreDraws": None,
                "minutesDraws": None,
                "externalZeroOverride": False, "overrideApplied": False,
                "flags": {"unavailableReason": reason},
                "lineEvidence": {"lineDrawCount": 0, "missingReason": reason},
            })
            if isinstance(donor_coverage, dict):
                base_output["donorCoverage"] = donor_coverage
            return _to_builtin(base_output)
        research_lines = research.get("lines") or []
        missing_per_draw = research.get("missingCountsPerDraw") or [
            [field for field in MODEL_COUNTS if line.get(field) is None]
            for line in research_lines]
        missing_any = [item for item in missing_per_draw if item]
        discipline = research.get("discipline") or {}
        discipline_required = bool(used_weights.get("tf") or used_weights.get("ff"))
        discipline_ok = bool(discipline.get("allVerified")) or not discipline_required
        coverage_status = "usable"
        coverage_reason = None
        box_fields = None
        minutes = None
        line_errors = []
        research_flags = research.get("flags") or {}
        line_validation = research.get("lineValidation") or {}
        if missing_any or not research_lines:
            line_errors.append("MISSING_REQUIRED_COUNT_EVIDENCE")
        else:
            if research.get("exportSchemaVersion") != \
                    A03A_RESEARCH_EXPORT_SCHEMA_VERSION:
                line_errors.append("UNSUPPORTED_RESEARCH_EXPORT_SCHEMA_VERSION")
            if line_validation.get("available") is not True or \
                    line_validation.get("valid") is not True:
                line_errors.append(
                    "CANONICAL_LINE_VALIDATION_FAILED:"
                    + str(line_validation.get("status") or "unavailable"))
            if research_flags.get("canonicalValidationValid") is False:
                line_errors.append("CANONICAL_LINE_VALIDATION_FLAG_FALSE")
            box_candidate = {
                field: [line.get(field) for line in research_lines]
                for field in MODEL_COUNTS}
            try:
                box_fields = _normalize_pe_complete_fields(box_candidate)
                minutes = _normalize_minutes(
                    research.get("minutes"), len(research_lines), required=True)
            except Exception as error:
                box_fields = None
                line_errors.append(f"INVALID_COMPLETE_LINE_EVIDENCE:{error}")
        rescore_max_diff = None
        if box_fields is not None:
            try:
                rescored = rescore_complete_lines(
                    box_fields, minutes, used_weights)
            except Exception as error:
                box_fields = None
                line_errors.append(
                    f"INVALID_COMPLETE_LINE_RESCORE:{error}")
                rescored = []
            stored_scores = [float(x) for x in (research.get("scoreDraws") or [])]
            if box_fields is None:
                pass
            elif len(stored_scores) != len(rescored):
                line_errors.append("SCORE_LINE_LENGTH_MISMATCH")
            else:
                rescore_max_diff = max(
                    (abs(a - b) for a, b in zip(rescored, stored_scores)),
                    default=0.0)
                if rescore_max_diff > 1e-7:
                    line_errors.append("INCONSISTENT_LINE_RESCORING")
        if line_errors:
            reason = line_errors[0]
            base_output.update({
                "forecastBasis": "unavailable",
                "coverage": {
                    "status": "unavailable", "reason": reason,
                    "errors": line_errors,
                    "missingCounts": sorted({field for item in missing_any for field in item}),
                    "rescoringAvailable": False,
                    "configurationClassification": configuration.get("classification"),
                    "productionComparatorEligible": False,
                },
                "drawCount": n, "lineDrawCount": 0, "scenarioIds": [],
                "scoreDraws": None, "boxScoreDraws": None,
                "minutesDraws": None,
                "externalZeroOverride": False, "overrideApplied": False,
                "flags": research.get("flags") or {},
                "lineEvidence": {
                    "lineDrawCount": 0,
                    "missingCountsPerDraw": missing_per_draw,
                    "discipline": discipline,
                    "lineValidation": copy.deepcopy(line_validation),
                    "exportSchemaVersion": research.get("exportSchemaVersion"),
                    "errors": line_errors,
                },
            })
            return _to_builtin(base_output)
        if not discipline_ok:
            coverage_status = "fallback"
            coverage_reason = "DISCIPLINE_PARTIALLY_VERIFIED"
        elif "GAME_TOTALS_FALLBACK" in (result.get("reasonCodes") or []):
            coverage_status = "fallback"
            coverage_reason = "GAME_TOTALS_FALLBACK"
        coverage = {
            "status": coverage_status,
            "reason": coverage_reason,
            "rescoringAvailable": True,
            "lineEvidenceComplete": True,
            "disciplinePartiallyVerified": bool(
                discipline_required and not discipline_ok),
            "canonicalValidationApplied": bool(
                research_flags.get("canonicalValidationApplied")),
            "canonicalValidationValid": research_flags.get(
                "canonicalValidationValid"),
            "exportSchemaVersion": research.get("exportSchemaVersion"),
            "configurationClassification": configuration.get("classification"),
            "productionComparatorEligible": bool(
                configuration.get("productionEquivalent")),
            "authoritative": bool(configuration.get("authoritative")),
            "verifiedProduction": bool(configuration.get("verifiedProduction")),
            "diagnosticOnly": bool(configuration.get("diagnosticOnly")),
        }
        research_calibration = research.get("calibration") or {}
        research_calibration_applied = bool(research_calibration.get("applied"))
        flags = dict(research.get("flags") or {})
        flags.update({
            "calibrationVersion": (
                research_calibration.get("version")
                if research_calibration_applied else None),
            "calibrationApplied": research_calibration_applied,
            "disciplineRequiredByScoring": discipline_required,
            "disciplinePartiallyVerified": bool(
                discipline_required and not discipline_ok),
            "lineEvidenceComplete": True,
            "standaloneStatsArmDiffersFromScoreArm": bool(
                flags.get("statsArmDiffersFromScoreArm")),
        })
        scenario_ids = list(research.get("scenarioIds") or [
            f"{case['caseId']}::draw::{index:04d}" for index in range(n)])
        base_output.update({
            "forecastBasis": "assumes_playing",
            "coverage": coverage,
            "drawCount": n, "lineDrawCount": len(research_lines),
            "scenarioIds": scenario_ids,
            "scoreDraws": [float(x) for x in research.get("scoreDraws") or []],
            "boxScoreDraws": box_fields,
            "minutesDraws": minutes,
            "lineEvidence": {
                "lineDrawCount": len(research_lines),
                "columns": list(MODEL_COUNTS),
                "minutesAligned": True,
                "discipline": discipline,
                "missingCountsPerDraw": missing_per_draw,
                "lineEvidenceComplete": True,
                "lineValidation": copy.deepcopy(line_validation),
                "exportSchemaVersion": research.get("exportSchemaVersion"),
                "standaloneStatsArm": flags.get("statsArm"),
                "standaloneStatsArmDiffersFromScoreArm": bool(
                    flags.get("statsArmDiffersFromScoreArm")),
            },
            "rescoreVerification": {
                "scoringVersion": out_scoring_version,
                "maxAbsDiff": rescore_max_diff,
                "exact": bool((rescore_max_diff or 0.0) <= 1e-9),
            },
            "externalZeroOverride": False,
            "overrideApplied": False,
            "flags": flags,
        })
        return _to_builtin(base_output)


class FixtureReleasedComparatorProvider:
    """Checkpoint-0 explicit stub/fixture provider (never production authority).

    The fixture JSON carries a published provider signature plus case-keyed
    complete-line outputs.  This provider exercises the provider API and
    shared export/cache end to end before A03a/real comparator artifacts exist;
    it is always labelled ``fixture_stub`` and is rejected by the production
    comparator gate unless explicitly allowed for tests.
    """

    providerId = "fixture_released_comparator_stub"
    providerVersion = "a03b-fixture-provider-1"
    providerKind = "fixture_stub"
    authoritative = False
    productionEquivalent = False
    capabilities = _provider_capabilities(False, stub=True)

    def __init__(self, fixture):
        if isinstance(fixture, (str, Path)):
            path = Path(fixture)
            raw = path.read_text(encoding="utf-8")
            fixture = json.loads(raw)
        if not isinstance(fixture, dict):
            raise ValueError("fixture provider requires a mapping or JSON path")
        self.fixture = copy.deepcopy(fixture)
        self.fixtureSha256 = canonical_json_sha256(self.fixture)
        metadata = dict(self.fixture.get("provider") or {})
        self._fixture_metadata = metadata
        if metadata.get("providerId"):
            self.providerId = str(metadata["providerId"])
        if metadata.get("providerVersion"):
            self.providerVersion = str(metadata["providerVersion"])
        if metadata.get("providerKind") and metadata["providerKind"] != "fixture_stub":
            raise ValueError("fixture provider must declare providerKind fixture_stub")
        # Never let fixture metadata elevate itself to production authority.
        self.providerKind = "fixture_stub"
        self.authoritative = False
        self.productionEquivalent = False
        self.capabilities = {
            **self.capabilities,
            **{key: bool(value) for key, value in
               (metadata.get("capabilities") or {}).items()},
            "stub": True, "productionEquivalent": False,
        }
        cases = self.fixture.get("cases") or {}
        if isinstance(cases, list):
            cases = {str(item["caseId"]): item for item in cases}
        self._cases = {str(key): dict(value) for key, value in cases.items()}
        self._source_manifest = {
            "contractVersion": PROVIDER_CONTRACT_VERSION,
            "providerId": self.providerId,
            "providerVersion": self.providerVersion,
            "providerKind": "fixture_stub",
            "stub": True,
            "productionEquivalent": False,
            "authoritative": False,
            "fixtureSha256": self.fixtureSha256,
            "fixtureSource": metadata.get("source", "checkpoint0_fixture"),
            "sourceFitManifest": metadata.get("sourceFitManifest") or {
                "source": "fixture_stub", "fit": "checkpoint0_signature_only",
            },
            "note": ("Checkpoint-0 fixture/stub provider for interface and "
                     "export/cache tests; not a released production comparator."),
        }
        self._source_manifest["sourceFingerprint"] = canonical_json_sha256(
            self._source_manifest)

    def source_fit_manifest(self):
        return copy.deepcopy(self._source_manifest)

    def describe(self):
        manifest = self.source_fit_manifest()
        return _to_builtin({
            "contractVersion": PROVIDER_CONTRACT_VERSION,
            "providerId": self.providerId,
            "providerVersion": self.providerVersion,
            "providerKind": "fixture_stub",
            "authoritative": False,
            "productionEquivalent": False,
            "stub": True,
            "capabilities": dict(self.capabilities),
            "fixtureSha256": self.fixtureSha256,
            "sourceFitManifestSha256": canonical_json_sha256(manifest),
            "sourceFingerprint": manifest.get("sourceFingerprint"),
            "note": ("Stub/fixture provider published at checkpoint 0; "
                     "not production authority."),
        })

    def case_ids(self):
        return sorted(self._cases)

    def _default_configuration(self):
        return {
            "classification": "fixture_stub_non_production",
            "authoritative": False,
            "productionEquivalent": False,
            "verifiedProduction": False,
            "historicalReference": False,
            "diagnosticOnly": True,
            "reasons": ["FIXTURE_STUB_NOT_PRODUCTION"],
            "approximationLabels": ["FIXTURE_STUB_PROVIDER"],
            "applied": {}, "available": {}, "modelProvenance": {},
            "modelVersion": "fixture-stub-1", "scoringVersion": None,
            "unavailable": [],
        }

    def predict(self, case, draw_count=320, seed=None, scoring_weights=None,
                metadata=None):
        if not isinstance(case, dict):
            raise ValueError("case must be a dict")
        case_id = str(case.get("caseId"))
        if case_id not in self._cases:
            raise ValueError(f"fixture provider has no case: {case_id!r}")
        source = copy.deepcopy(self._cases[case_id])
        if source.get("forecastBasis") is None:
            source["forecastBasis"] = "assumes_playing"
        for field in ("playerId", "gameId", "origin"):
            if source.get(field) is not None and case.get(field) is not None \
                    and str(source[field]) != str(case[field]):
                raise ValueError(f"fixture case {field} identity mismatch")
        expected_draws = int(source.get("drawCount", draw_count))
        if int(draw_count) != expected_draws:
            raise ValueError(
                f"fixture case drawCount mismatch: fixture {expected_draws} "
                f"vs requested {int(draw_count)}")
        fixture_seed = source.get("seed")
        if seed is not None and fixture_seed is not None \
                and int(seed) != int(fixture_seed):
            raise ValueError("fixture case seed mismatch")
        out_seed = int(fixture_seed if fixture_seed is not None else (seed or 0))
        n = expected_draws
        requested_version = (scoring_version(dict(scoring_weights))
                             if scoring_weights else None)
        source_scoring_version = source.get("scoringVersion")
        if source_scoring_version is None:
            source_scoring_version = requested_version or "fixture-scoring-unknown"
        fixture_scoring_version = source_scoring_version
        source_scoring_weights = source.get("scoringWeights")
        if source_scoring_weights is None and requested_version == source_scoring_version:
            source_scoring_weights = dict(scoring_weights or {})
        source["scoringVersion"] = source_scoring_version
        if source_scoring_weights is not None:
            source["scoringWeights"] = dict(source_scoring_weights)
        declared_configuration = copy.deepcopy(source.get("configuration") or {})
        declared_classification = declared_configuration.get(
            "classification", "fixture_stub_non_production")
        configuration = {**self._default_configuration(),
                         **declared_configuration,
                         "declaredClassification": declared_classification,
                         "classification": "fixture_stub_non_production",
                         "productionEquivalent": False,
                         "authoritative": False,
                         "verifiedProduction": False,
                         "historicalReference": False,
                         "diagnosticOnly": True}
        source.setdefault("modelVersion", "fixture-stub-1")
        source.setdefault("trainingCutoff", "fixture_checkpoint_0")
        source.setdefault("featureVersion", case.get("featureVersion"))
        source.setdefault("league", case.get("league") or "unknown")
        source.setdefault("outcomeId", case.get("outcomeId"))
        source.setdefault("playerId", case.get("playerId"))
        source.setdefault("gameId", case.get("gameId"))
        source.setdefault("origin", case.get("origin"))
        source["caseId"] = case_id
        source["seed"] = out_seed
        source["drawCount"] = n
        forecast_basis = source.get("forecastBasis")
        override = bool(source.get("externalZeroOverride")
                        or source.get("overrideApplied")
                        or forecast_basis == "official_status_zero")
        if override:
            source["forecastBasis"] = "official_status_zero"
            source["scoreDraws"] = source.get("scoreDraws") or [0.0] * n
            source["boxScoreDraws"] = None
            source["minutesDraws"] = None
            source["scenarioIds"] = source.get("scenarioIds") or [
                f"{case_id}::official-zero::{index:04d}" for index in range(n)]
            source["externalZeroOverride"] = True
            source["overrideApplied"] = True
            source["lineDrawCount"] = 0
            source.setdefault("coverage", {
                "status": "usable", "reason": "official_status_override",
                "overrideApplied": True, "externalZeroOverride": True,
                "rescoringAvailable": False})
            source.setdefault("flags", {"externalZeroOverride": True})
            source.setdefault("lineEvidence", {"lineDrawCount": 0})
        elif forecast_basis == "unavailable":
            source.setdefault("coverage", {
                "status": "unavailable", "reason": "UNAVAILABLE_FIXTURE_CASE",
                "rescoringAvailable": False})
            source.setdefault("scoreDraws", None)
            source["boxScoreDraws"] = None
            source["minutesDraws"] = None
            source.setdefault("scenarioIds", [])
            source["lineDrawCount"] = 0
            source.setdefault("flags", {})
            source.setdefault("lineEvidence", {"lineDrawCount": 0})
        else:
            source["forecastBasis"] = "assumes_playing"
            source.setdefault("coverage", {"status": "usable"})
            coverage = dict(source["coverage"]) if isinstance(
                source["coverage"], dict) else {"status": str(source["coverage"])}
            coverage["configurationClassification"] = configuration["classification"]
            coverage["productionComparatorEligible"] = False
            coverage["authoritative"] = False
            source["coverage"] = coverage
            scenario_ids = source.get("scenarioIds") or [
                f"{case_id}::draw::{index:04d}" for index in range(n)]
            source["scenarioIds"] = [str(item) for item in scenario_ids]
            if source.get("boxScoreDraws") is not None:
                source["boxScoreDraws"] = _normalize_pe_complete_fields(
                    source["boxScoreDraws"])
                source["minutesDraws"] = _normalize_minutes(
                    source.get("minutesDraws"), n, required=True)
                source["lineDrawCount"] = n
                fixture_weights = source.get("scoringWeights")
                fixture_scores = source.get("scoreDraws")
                if fixture_weights:
                    fixture_rescored = rescore_complete_lines(
                        source["boxScoreDraws"], source["minutesDraws"],
                        fixture_weights)
                    if fixture_scores is not None:
                        stored = [float(x) for x in fixture_scores]
                        if (len(stored) != len(fixture_rescored)
                                or max((abs(a - b) for a, b in zip(
                                    stored, fixture_rescored)), default=0.0) > 1e-6):
                            raise ValueError(
                                "fixture scoreDraws disagree with complete lines")
                    fixture_scores = fixture_rescored
                if scoring_weights is not None and fixture_weights:
                    requested_rescored = rescore_complete_lines(
                        source["boxScoreDraws"], source["minutesDraws"],
                        scoring_weights)
                    source["scoreDraws"] = [float(x) for x in requested_rescored]
                    source["scoringVersion"] = requested_version
                    source["scoringWeights"] = dict(scoring_weights)
                else:
                    source["scoreDraws"] = ([float(x) for x in fixture_scores]
                                            if fixture_scores is not None
                                            else None)
                if source.get("scoreDraws") is None:
                    raise ValueError(
                        "fixture complete lines need scoring weights or scoreDraws")
                existing_line_evidence = (source.get("lineEvidence")
                                          if isinstance(source.get("lineEvidence"), dict)
                                          else {})
                discipline = existing_line_evidence.get("discipline")
                if not isinstance(discipline, dict):
                    discipline = source.get("discipline")
                if not isinstance(discipline, dict):
                    discipline = {
                        "requiredByScoring": bool(
                            (source.get("scoringWeights") or {}).get("tf")
                            or (source.get("scoringWeights") or {}).get("ff")),
                        "allVerified": True, "verifiedCount": n,
                        "unverifiedCount": 0, "missingCount": 0,
                        "perDraw": [None] * n,
                    }
                source["lineEvidence"] = {
                    **existing_line_evidence,
                    "lineDrawCount": n,
                    "columns": list(MODEL_COUNTS),
                    "minutesAligned": True,
                    "discipline": discipline,
                    "missingCountsPerDraw": existing_line_evidence.get(
                        "missingCountsPerDraw") or [[] for _ in range(n)],
                    "lineEvidenceComplete": bool(
                        existing_line_evidence.get("lineEvidenceComplete", True)),
                }
                flags = dict(source.get("flags") or {})
                flags["disciplineRequiredByScoring"] = bool(
                    (source.get("scoringWeights") or {}).get("tf")
                    or (source.get("scoringWeights") or {}).get("ff"))
                source["flags"] = flags
                if (flags["disciplineRequiredByScoring"]
                        and discipline.get("allVerified") is False):
                    coverage["status"] = "fallback"
                    coverage["reason"] = "DISCIPLINE_PARTIALLY_VERIFIED"
                    source["coverage"] = coverage
            elif source.get("scoreDraws") is not None:
                if (scoring_weights is not None
                        and requested_version != fixture_scoring_version):
                    raise ValueError(
                        "fixture score-only output cannot be rescored under "
                        "different scoring weights")
                source["lineDrawCount"] = 0
                source["boxScoreDraws"] = None
                source["minutesDraws"] = None
                source.setdefault("flags", {})
                source.setdefault("lineEvidence", {"lineDrawCount": 0})
            else:
                raise ValueError(
                    "fixture assumes_playing output needs scoreDraws or complete lines")
        source.setdefault("scenarioIds", [])
        source.setdefault("sourceVersions", {})
        source["sourceVersions"] = {
            **source["sourceVersions"],
            "provider": self.providerVersion,
            "fixture": self.providerVersion,
            "nonProductionStub": True,
        }
        source["configuration"] = configuration
        provenance = dict(source.get("provenance") or {})
        provenance.update({
            "provider": {
                "providerId": self.providerId,
                "providerVersion": self.providerVersion,
                "providerKind": "fixture_stub",
                "nonProductiveStub": True,
            },
            "fixtureSha256": self.fixtureSha256,
            "fixtureScoringVersion": fixture_scoring_version,
            "fixtureScoringWeights": copy.deepcopy(source_scoring_weights),
            "requestedScoringVersion": requested_version,
            "requestedScoringVersionMatched": (
                None if requested_version is None
                else requested_version == source.get("scoringVersion")),
            "rescoredToRequestedScoringWeights": bool(
                requested_version is not None
                and requested_version != fixture_scoring_version
                and source.get("boxScoreDraws") is not None),
            "note": ("Checkpoint-0 fixture/stub provider output; explicitly "
                     "non-production and non-authoritative."),
        })
        source["provenance"] = provenance
        source["contractVersion"] = PROVIDER_CONTRACT_VERSION
        source["providerId"] = self.providerId
        source["providerVersion"] = self.providerVersion
        source["providerKind"] = "fixture_stub"
        if metadata is not None:
            source["metadata"] = copy.deepcopy(metadata)
        return _to_builtin(source)


def provider_output_from_fixture_record(case, *, forecast_basis="assumes_playing",
                                        box_score_draws=None, minutes_draws=None,
                                        score_draws=None, scoring_weights=None,
                                        coverage=None, configuration=None,
                                        flags=None, provenance=None,
                                        model_version="fixture-stub-1"):
    """Helper to build a complete-line fixture record for provider tests."""
    payload = {
        "caseId": case["caseId"], "outcomeId": case.get("outcomeId"),
        "playerId": case["playerId"], "gameId": case["gameId"],
        "origin": case["origin"], "featureVersion": case.get("featureVersion"),
        "league": case.get("league") or "unknown",
        "scoringVersion": scoring_version(dict(scoring_weights or {})),
        "scoringWeights": dict(scoring_weights or {}),
        "seed": int(case.get("seed", 0)),
        "drawCount": (len(score_draws) if score_draws is not None else
                      len(minutes_draws or next(iter(
                          (box_score_draws or {"x": []}).values()), []))),
        "forecastBasis": forecast_basis,
        "modelVersion": model_version,
        "boxScoreDraws": box_score_draws,
        "minutesDraws": minutes_draws,
        "scoreDraws": score_draws,
        "coverage": coverage or {"status": "usable"},
        "configuration": configuration or {
            "classification": "fixture_stub_non_production",
            "authoritative": False, "productionEquivalent": False,
            "verifiedProduction": False, "diagnosticOnly": True,
            "historicalReference": False,
            "reasons": ["FIXTURE_STUB_NOT_PRODUCTION"],
            "approximationLabels": ["FIXTURE_STUB_PROVIDER"],
        },
        "flags": flags or {}, "provenance": provenance or {
            "source": "checkpoint0_fixture_record"},
        "sourceVersions": {"fixture": "a03b-fixture-provider-1"},
    }
    return payload


# ---------------------------------------------------------------------------
# Shared comparator cache/export, views and rescoring

def default_case_seed(case):
    if case.get("seed") is not None:
        return int(case["seed"]), "case_record_seed"
    return int(deployment_seed(str(case["playerId"]))), (
        "provider_deployment_default_player_seed")


def _normalize_seed_manifest(cases, seed_manifest):
    entries = {}
    for case in cases:
        case_id = str(case["caseId"])
        if callable(seed_manifest):
            value = seed_manifest(case)
        elif isinstance(seed_manifest, dict):
            value = seed_manifest.get(case_id)
            if value is None:
                value = seed_manifest.get(case)
        else:
            value = None
        if value is None:
            seed, rule = default_case_seed(case)
        elif isinstance(value, dict):
            seed = int(value["seed"])
            rule = str(value.get("seedRule") or value.get("rule")
                       or "explicit_seed_manifest")
        else:
            seed = int(value)
            rule = "explicit_seed_manifest"
        entries[case_id] = {"caseId": case_id, "seed": int(seed),
                            "seedRule": rule}
    return {key: entries[key] for key in sorted(entries)}


def comparator_cache_key(case_or_id, *, scoring_version, source_fit_manifest_sha256,
                         seed_entry, draw_count):
    case_id = (str(case_or_id["caseId"]) if isinstance(case_or_id, dict)
               else str(case_or_id))
    return canonical_json_sha256({
        "caseId": case_id,
        "scoringVersion": str(scoring_version),
        "drawCount": int(draw_count),
        "sourceFitManifestSha256": str(source_fit_manifest_sha256),
        "seedManifest": seed_entry,
    })


def _coverage_summary(entries):
    statuses = {}
    forecast_bases = {}
    configurations = {}
    reasons = {}
    for entry in entries.values():
        coverage = entry.get("coverage") or {}
        status = str(coverage.get("status") if isinstance(coverage, dict)
                     else coverage or "unknown")
        statuses[status] = statuses.get(status, 0) + 1
        basis = str(entry.get("forecastBasis") or "unknown")
        forecast_bases[basis] = forecast_bases.get(basis, 0) + 1
        classification = str(
            (entry.get("configuration") or {}).get("classification")
            or "unknown")
        configurations[classification] = configurations.get(classification, 0) + 1
        if isinstance(coverage, dict) and coverage.get("reason"):
            reason = str(coverage["reason"])
            reasons[reason] = reasons.get(reason, 0) + 1
    production_usable = sum(
        1 for entry in entries.values()
        if entry.get("coverageStatus") in {"usable", "fallback"}
        and entry.get("configuration", {}).get("productionEquivalent"))
    return {
        "byStatus": statuses,
        "byForecastBasis": forecast_bases,
        "byConfigurationClass": configurations,
        "reasons": reasons,
        "rescoringAvailableCases": sum(
            1 for entry in entries.values()
            if entry.get("rescoringAvailable")),
        "externalZeroOverrideCases": sum(
            1 for entry in entries.values()
            if entry.get("externalZeroOverride")),
        "unavailableCases": statuses.get("unavailable", 0),
        "excludedCases": statuses.get("excluded", 0),
        "fallbackCases": statuses.get("fallback", 0),
        "usableCases": statuses.get("usable", 0),
        "verifiedProductionReferenceCases": configurations.get(
            "verified_production_reference", 0),
        "historicallyReconstructableReferenceCases": configurations.get(
            "historically_reconstructable_reference", 0),
        "nonAuthoritativeUncalibratedDiagnosticCases": configurations.get(
            "non_authoritative_uncalibrated_diagnostic", 0),
        "fixtureStubCases": configurations.get(
            "fixture_stub_non_production", 0),
        "productionEquivalentCases": (
            configurations.get("verified_production_reference", 0)
            + configurations.get("historically_reconstructable_reference", 0)),
        "productionEquivalentUsableCases": production_usable,
        "productionComparatorAvailable": production_usable > 0,
    }


def _export_checksum(export):
    payload = {key: value for key, value in export.items() if key != "checksum"}
    return canonical_json_sha256(payload)


def _prepare_export_context(cases, provider, *, scoring_weights,
                            draw_count, alternate_scoring_weights,
                            seed_manifest, thresholds):
    interface = validate_provider_interface(provider)
    descriptor = _to_builtin(provider.describe())
    source_manifest = _to_builtin(provider.source_fit_manifest())
    source_fit_manifest_sha256 = canonical_json_sha256({
        "provider": {
            "providerId": provider.providerId,
            "providerVersion": provider.providerVersion,
            "providerKind": provider.providerKind,
            "authoritative": provider.authoritative,
            "productionEquivalent": provider.productionEquivalent,
            "capabilities": dict(provider.capabilities),
        },
        "sourceFitManifest": source_manifest,
    })
    scoring_weights = dict(scoring_weights)
    requested_scoring_version = scoring_version(scoring_weights)
    alternate_weights = (dict(alternate_scoring_weights)
                         if alternate_scoring_weights is not None else None)
    alternate_scoring_version = (scoring_version(alternate_weights)
                                 if alternate_weights is not None else None)
    n = int(draw_count)
    if n < 1:
        raise ValueError("draw_count must be positive")
    ordered_cases = sorted(copy.deepcopy(list(cases)),
                           key=lambda item: str(item["caseId"]))
    case_ids = [str(case["caseId"]) for case in ordered_cases]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("cases contain duplicate canonical caseId values")
    if not case_ids:
        raise ValueError("comparator export requires at least one case")
    seeds = _normalize_seed_manifest(ordered_cases, seed_manifest)
    seed_manifest_sha256 = canonical_json_sha256(seeds)
    case_set_sha256 = canonical_json_sha256(case_ids)
    case_origin_manifest = {
        str(case["caseId"]): {
            "caseId": str(case["caseId"]),
            "outcomeId": case.get("outcomeId"),
            "origin": str(case.get("origin")),
            "targetDate": str(case.get("targetDate"))[:10]
            if case.get("targetDate") is not None else None,
            "playerId": str(case.get("playerId")),
            "gameId": str(case.get("gameId")),
        }
        for case in ordered_cases
    }
    case_origin_sha256 = canonical_json_sha256(case_origin_manifest)
    normalized_thresholds = _to_builtin(thresholds) if thresholds is not None else None
    thresholds_sha256 = canonical_json_sha256(normalized_thresholds)
    alternate_weights_sha256 = (canonical_json_sha256(alternate_weights)
                                if alternate_weights is not None else None)
    cache_key = canonical_json_sha256({
        "cacheVersion": "released-comparator-cache-1",
        "caseSet": case_ids,
        "caseSetSha256": case_set_sha256,
        "caseOriginSha256": case_origin_sha256,
        "scoringVersion": requested_scoring_version,
        "scoringWeightsSha256": canonical_json_sha256(scoring_weights),
        "drawCount": n,
        "sourceFitManifestSha256": source_fit_manifest_sha256,
        "seedManifest": seeds,
        "seedManifestSha256": seed_manifest_sha256,
        "alternateScoringVersion": alternate_scoring_version,
        "alternateScoringWeightsSha256": alternate_weights_sha256,
        "thresholds": normalized_thresholds,
        "thresholdsSha256": thresholds_sha256,
        "providerId": provider.providerId,
        "providerVersion": provider.providerVersion,
        "providerKind": provider.providerKind,
    })
    return {
        "interface": interface,
        "descriptor": descriptor,
        "sourceManifest": source_manifest,
        "sourceFitManifestSha256": source_fit_manifest_sha256,
        "scoringWeights": scoring_weights,
        "requestedScoringVersion": requested_scoring_version,
        "alternateWeights": alternate_weights,
        "alternateScoringVersion": alternate_scoring_version,
        "drawCount": n,
        "orderedCases": ordered_cases,
        "caseIds": case_ids,
        "caseSetSha256": case_set_sha256,
        "caseOriginManifest": case_origin_manifest,
        "caseOriginSha256": case_origin_sha256,
        "seeds": seeds,
        "seedManifestSha256": seed_manifest_sha256,
        "thresholds": normalized_thresholds,
        "thresholdsSha256": thresholds_sha256,
        "cacheKey": cache_key,
    }


def _error_export_entry(case, context, seed_entry, error, cache_key):
    message = f"{type(error).__name__}: {error}"
    configuration = {
        "classification": "provider_error_unavailable",
        "authoritative": False,
        "productionEquivalent": False,
        "verifiedProduction": False,
        "historicalReference": False,
        "diagnosticOnly": True,
        "reasons": ["PROVIDER_PREDICT_OR_VALIDATION_ERROR"],
        "approximationLabels": [],
        "modelVersion": None,
        "scoringVersion": context["requestedScoringVersion"],
        "unavailable": [{"evidence": "provider_output", "reason": message}],
    }
    return {
        "caseId": str(case["caseId"]),
        "outcomeId": case.get("outcomeId"),
        "playerId": str(case.get("playerId")),
        "gameId": str(case.get("gameId")),
        "origin": str(case.get("origin")),
        "targetDate": str(case.get("targetDate"))[:10]
        if case.get("targetDate") is not None else None,
        "league": case.get("league") or "unknown",
        "featureVersion": case.get("featureVersion"),
        "cacheKey": cache_key,
        "scoringVersion": context["requestedScoringVersion"],
        "scoringWeights": copy.deepcopy(context["scoringWeights"]),
        "scoringWeightsSha256": canonical_json_sha256(
            context["scoringWeights"]),
        "drawCount": context["drawCount"],
        "lineDrawCount": 0,
        "seed": int(seed_entry["seed"]),
        "seedRule": seed_entry["seedRule"],
        "seedManifestEntry": copy.deepcopy(seed_entry),
        "sourceFitManifestSha256": context["sourceFitManifestSha256"],
        "providerId": context["descriptor"].get("providerId"),
        "providerVersion": context["descriptor"].get("providerVersion"),
        "providerKind": context["descriptor"].get("providerKind"),
        "providerScoringVersion": None,
        "forecastBasis": "unavailable",
        "trainingCutoff": None,
        "sourceVersions": {},
        "configuration": configuration,
        "flags": {},
        "provenance": {
            "providerError": message,
            "provider": copy.deepcopy(context["descriptor"]),
        },
        "coverage": {
            "status": "unavailable",
            "reason": f"PROVIDER_ERROR: {message}",
            "rescoringAvailable": False,
            "productionComparatorEligible": False,
        },
        "coverageStatus": "unavailable",
        "externalZeroOverride": False,
        "overrideApplied": False,
        "rescoringAvailable": False,
        "lineEvidence": {"lineDrawCount": 0,
                         "missingReason": f"PROVIDER_ERROR: {message}"},
        "scoreDraws": None,
        "boxScoreDraws": None,
        "minutesDraws": None,
        "scenarioIds": [],
        "rescoreVerification": None,
        "providerOutputValidation": None,
        "providerError": message,
    }


def _rescore_entries(entries, scoring_weights, *, source_scoring_version=None):
    target_version = scoring_version(dict(scoring_weights))
    source_version = source_scoring_version
    output_entries = {}
    statuses = {}
    for case_id in sorted(entries):
        entry = entries[case_id]
        status = str(entry.get("coverageStatus")
                     or (entry.get("coverage") or {}).get("status")
                     or "unavailable").casefold()
        base = {
            "caseId": case_id,
            "outcomeId": entry.get("outcomeId"),
            "origin": entry.get("origin"),
            "targetDate": entry.get("targetDate"),
            "configuration": copy.deepcopy(entry.get("configuration")),
            "sourceCoverageStatus": status,
            "sourceForecastBasis": entry.get("forecastBasis"),
            "scoringVersion": target_version,
            "drawCount": int(entry.get("drawCount") or 0),
        }
        if bool(entry.get("externalZeroOverride")) or entry.get(
                "forecastBasis") == "official_status_zero":
            n = int(entry.get("drawCount") or 0)
            base.update({
                "scoreDraws": [0.0] * n,
                "forecastBasis": "official_status_zero",
                "externalZeroOverride": True,
                "rescoredFromCompleteLines": False,
                "rescoringAvailable": False,
                "rescoreSource": "official_status_zero",
                "coverage": {"status": "usable",
                             "reason": "official_status_zero",
                             "overrideApplied": True,
                             "externalZeroOverride": True},
                "reason": None,
            })
            statuses["usable"] = statuses.get("usable", 0) + 1
            output_entries[case_id] = base
            continue
        if status not in {"usable", "fallback"}:
            reason = ((entry.get("coverage") or {}).get("reason")
                      if isinstance(entry.get("coverage"), dict) else None)
            base.update({
                "scoreDraws": None,
                "forecastBasis": entry.get("forecastBasis") or "unavailable",
                "externalZeroOverride": False,
                "rescoredFromCompleteLines": False,
                "rescoringAvailable": False,
                "rescoreSource": None,
                "coverage": {"status": "unavailable",
                             "reason": reason or "NOT_RESCORABLE_UNAVAILABLE"},
                "reason": reason or "NOT_RESCORABLE_UNAVAILABLE",
            })
            statuses["unavailable"] = statuses.get("unavailable", 0) + 1
            output_entries[case_id] = base
            continue
        box = entry.get("boxScoreDraws")
        if box is not None:
            rescored = rescore_complete_lines(
                box, entry.get("minutesDraws"), scoring_weights)
            base.update({
                "scoreDraws": rescored,
                "forecastBasis": entry.get("forecastBasis") or "assumes_playing",
                "externalZeroOverride": False,
                "rescoredFromCompleteLines": True,
                "rescoringAvailable": False,
                "rescoreSource": "complete_lines_with_minutes",
                "coverage": copy.deepcopy(entry.get("coverage")),
                "reason": (entry.get("coverage") or {}).get("reason")
                if isinstance(entry.get("coverage"), dict) else None,
            })
            statuses[status] = statuses.get(status, 0) + 1
            output_entries[case_id] = base
        else:
            if source_version is not None and source_version != target_version:
                base.update({
                    "scoreDraws": None,
                    "forecastBasis": entry.get("forecastBasis") or "unavailable",
                    "externalZeroOverride": False,
                    "rescoredFromCompleteLines": False,
                    "rescoringAvailable": False,
                    "rescoreSource": None,
                    "coverage": {
                        "status": "unavailable",
                        "reason": "SCORE_ONLY_SCORING_VERSION_MISMATCH",
                    },
                    "reason": "SCORE_ONLY_SCORING_VERSION_MISMATCH",
                })
                statuses["unavailable"] = statuses.get("unavailable", 0) + 1
                output_entries[case_id] = base
            else:
                scores = entry.get("scoreDraws")
                if scores is None:
                    base.update({
                        "scoreDraws": None,
                        "forecastBasis": entry.get("forecastBasis") or "unavailable",
                        "externalZeroOverride": False,
                        "rescoredFromCompleteLines": False,
                        "rescoringAvailable": False,
                        "rescoreSource": None,
                        "coverage": {
                            "status": "unavailable",
                            "reason": "SCORE_ONLY_OUTPUT_UNAVAILABLE",
                        },
                        "reason": "SCORE_ONLY_OUTPUT_UNAVAILABLE",
                    })
                    statuses["unavailable"] = statuses.get("unavailable", 0) + 1
                else:
                    base.update({
                        "scoreDraws": [float(x) for x in scores],
                        "forecastBasis": entry.get("forecastBasis"),
                        "externalZeroOverride": False,
                        "rescoredFromCompleteLines": False,
                        "rescoringAvailable": False,
                        "rescoreSource": "score_only_same_scoring_version",
                        "coverage": copy.deepcopy(entry.get("coverage")),
                        "reason": None,
                    })
                    statuses[status] = statuses.get(status, 0) + 1
                output_entries[case_id] = base
    return {
        "scoringVersion": target_version,
        "scoringWeights": dict(scoring_weights),
        "scoringWeightsSha256": canonical_json_sha256(dict(scoring_weights)),
        "sourceScoringVersion": source_version,
        "entries": output_entries,
        "caseSet": sorted(output_entries),
        "caseSetSha256": canonical_json_sha256(sorted(output_entries)),
        "byStatus": statuses,
        "rescoredFromCompleteLinesCases": sum(
            1 for item in output_entries.values()
            if item.get("rescoredFromCompleteLines")),
        "externalZeroOverrideCases": sum(
            1 for item in output_entries.values()
            if item.get("externalZeroOverride")),
        "unavailableCases": sum(
            1 for item in output_entries.values()
            if item.get("scoreDraws") is None),
        "identicalCaseSet": sorted(output_entries) == sorted(entries),
    }


def _base_export_metadata(context, provider, metadata):
    return {
        "exportVersion": COMPARATOR_EXPORT_VERSION,
        "providerContractVersion": PROVIDER_CONTRACT_VERSION,
        "providerInterface": context["interface"],
        "provider": copy.deepcopy(context["descriptor"]),
        "providerId": provider.providerId,
        "providerVersion": provider.providerVersion,
        "providerKind": provider.providerKind,
        "authoritative": bool(provider.authoritative),
        "productionEquivalent": bool(provider.productionEquivalent),
        "sourceFitManifest": copy.deepcopy(context["sourceManifest"]),
        "sourceFitManifestSha256": context["sourceFitManifestSha256"],
        "seedManifest": copy.deepcopy(context["seeds"]),
        "seedManifestSha256": context["seedManifestSha256"],
        "scoringVersion": context["requestedScoringVersion"],
        "scoringWeights": copy.deepcopy(context["scoringWeights"]),
        "scoringWeightsSha256": canonical_json_sha256(
            context["scoringWeights"]),
        "alternateScoringVersion": context["alternateScoringVersion"],
        "alternateScoringWeights": copy.deepcopy(context["alternateWeights"]),
        "alternateScoringWeightsSha256": (
            canonical_json_sha256(context["alternateWeights"])
            if context["alternateWeights"] is not None else None),
        "drawCount": context["drawCount"],
        "thresholds": copy.deepcopy(context["thresholds"]),
        "thresholdsSha256": context["thresholdsSha256"],
        "caseSet": list(context["caseIds"]),
        "caseSetSha256": context["caseSetSha256"],
        "caseOriginManifest": copy.deepcopy(context["caseOriginManifest"]),
        "caseOriginSha256": context["caseOriginSha256"],
        "cacheKey": context["cacheKey"],
        "metadata": copy.deepcopy(_to_builtin(metadata))
        if metadata is not None else None,
    }


def build_comparator_export(cases, provider, *, scoring_weights,
                            draw_count=320, alternate_scoring_weights=None,
                            seed_manifest=None, thresholds=None,
                            metadata=None, on_error="record",
                            split_manifest_version=None,
                            split_manifest_sha256=None):
    """Build one case-keyed score/rescoreable comparator export.

    Every entry is keyed by the canonical case ID plus scoring version, draw
    count, source/fit manifest hash and shared seed manifest entry.  Unavailable
    and fallback cases and official status overrides retain explicit coverage
    flags instead of inventing lines.
    """
    if on_error not in {"record", "raise"}:
        raise ValueError("on_error must be record or raise")
    context = _prepare_export_context(
        cases, provider, scoring_weights=scoring_weights,
        draw_count=draw_count,
        alternate_scoring_weights=alternate_scoring_weights,
        seed_manifest=seed_manifest, thresholds=thresholds)
    requested_scoring_version = context["requestedScoringVersion"]
    n = context["drawCount"]
    entries = {}
    for case in context["orderedCases"]:
        case_id = str(case["caseId"])
        seed_entry = context["seeds"][case_id]
        cache_key = comparator_cache_key(
            case, scoring_version=requested_scoring_version,
            source_fit_manifest_sha256=context["sourceFitManifestSha256"],
            seed_entry=seed_entry, draw_count=n)
        try:
            output = provider.predict(
                copy.deepcopy(case), draw_count=n,
                seed=int(seed_entry["seed"]),
                scoring_weights=dict(context["scoringWeights"]),
                metadata=copy.deepcopy(metadata))
            validation = validate_provider_output(
                output, case, provider=provider, expected_draw_count=n,
                expected_seed=int(seed_entry["seed"]),
                scoring_weights=context["scoringWeights"])
            coverage = (dict(output["coverage"])
                        if isinstance(output["coverage"], dict)
                        else {"status": str(output["coverage"])})
            status = str(coverage.get("status", "usable")).casefold()
            override = bool(
                output.get("externalZeroOverride")
                or output.get("overrideApplied")
                or output.get("forecastBasis") == "official_status_zero")
            has_lines = output.get("boxScoreDraws") is not None
            line_evidence = copy.deepcopy(output.get("lineEvidence") or {})
            discipline = (line_evidence.get("discipline")
                          if isinstance(line_evidence, dict) else None) or {}
            used_weights = (output.get("scoringWeights")
                            if output.get("scoringWeights") is not None
                            else context["scoringWeights"])
            discipline_required = bool(
                (output.get("flags") or {}).get("disciplineRequiredByScoring")
                or used_weights.get("tf") or used_weights.get("ff"))
            missing_count_evidence = (
                isinstance(line_evidence, dict)
                and any(bool(item) for item in
                        (line_evidence.get("missingCountsPerDraw") or [])))
            if (has_lines and not override
                    and isinstance(discipline, dict)
                    and discipline.get("allVerified") is False
                    and discipline_required
                    and status == "usable"):
                status = "fallback"
                coverage["status"] = "fallback"
                coverage["reason"] = "DISCIPLINE_PARTIALLY_VERIFIED"
                coverage["disciplinePartiallyVerified"] = True
            if (has_lines and not override
                    and (missing_count_evidence
                         or (isinstance(line_evidence, dict)
                             and line_evidence.get("lineEvidenceComplete") is False))):
                status = "unavailable"
                coverage["status"] = "unavailable"
                coverage["reason"] = "MISSING_REQUIRED_COUNT_EVIDENCE"
                coverage["rescoringAvailable"] = False
            active_scores = None
            rescoring_available = bool(has_lines and not override
                                       and status in {"usable", "fallback"})
            rescore_verification = None
            if override:
                active_scores = [0.0] * n
            elif status in {"usable", "fallback"}:
                if has_lines:
                    active_scores = rescore_provider_output(
                        output, context["scoringWeights"])
                    stored = [float(x) for x in output.get("scoreDraws") or []]
                    output_scoring_version = str(output.get("scoringVersion"))
                    output_weights = output.get("scoringWeights")
                    direct_match = bool(
                        output_scoring_version == requested_scoring_version
                        or (output_weights is not None
                            and canonical_json_sha256(dict(output_weights))
                            == canonical_json_sha256(context["scoringWeights"])))
                    stored_diff = (
                        max((abs(a - b)
                             for a, b in zip(active_scores, stored)), default=0.0)
                        if len(stored) == len(active_scores) else None)
                    rescore_verification = {
                        "outputScoringVersion": output.get("scoringVersion"),
                        "requestedScoringVersion": requested_scoring_version,
                        "providerScoreDrawsMatchRequestedScoring": direct_match,
                        "providerScoreDrawsMaxAbsDiffFromRequested":
                            stored_diff if direct_match else None,
                        "maxAbsDiff": stored_diff,
                        "exact": bool(direct_match and stored_diff is not None
                                      and stored_diff <= 1e-9),
                        "rescoredFromCompleteLines": bool(
                            not direct_match
                            or output_scoring_version != requested_scoring_version),
                    }
                else:
                    if str(output.get("scoringVersion")) != requested_scoring_version:
                        raise ValueError(
                            "score-only provider output cannot be rescored "
                            "under different scoring weights")
                    active_scores = [float(x) for x in output["scoreDraws"]]
            output_configuration = copy.deepcopy(output.get("configuration") or {})
            output_configuration["classification"] = (
                output_configuration.get("classification")
                or context["descriptor"].get("configurationClass")
                or "non_authoritative_uncalibrated_diagnostic")
            if provider.providerKind == "fixture_stub":
                output_configuration["productionEquivalent"] = False
                output_configuration["authoritative"] = False
            entry = {
                "caseId": case_id,
                "outcomeId": case.get("outcomeId"),
                "playerId": str(case.get("playerId")),
                "gameId": str(case.get("gameId")),
                "origin": str(case.get("origin")),
                "targetDate": str(case.get("targetDate"))[:10]
                if case.get("targetDate") is not None else None,
                "league": case.get("league") or output.get("league") or "unknown",
                "featureVersion": case.get("featureVersion"),
                "cacheKey": cache_key,
                "scoringVersion": requested_scoring_version,
                "scoringWeights": copy.deepcopy(context["scoringWeights"]),
                "scoringWeightsSha256": canonical_json_sha256(
                    context["scoringWeights"]),
                "drawCount": n,
                "lineDrawCount": int(output.get("lineDrawCount") or 0),
                "seed": int(output["seed"]),
                "seedRule": seed_entry["seedRule"],
                "seedManifestEntry": copy.deepcopy(seed_entry),
                "sourceFitManifestSha256": context["sourceFitManifestSha256"],
                "providerId": output.get("providerId"),
                "providerVersion": output.get("providerVersion"),
                "providerKind": output.get("providerKind"),
                "modelVersion": output.get("modelVersion"),
                "providerScoringVersion": output.get("scoringVersion"),
                "providerScoringWeights": copy.deepcopy(
                    output.get("scoringWeights")),
                "forecastBasis": output.get("forecastBasis"),
                "trainingCutoff": output.get("trainingCutoff"),
                "sourceVersions": copy.deepcopy(output.get("sourceVersions")),
                "configuration": output_configuration,
                "flags": copy.deepcopy(output.get("flags") or {}),
                "provenance": copy.deepcopy(output.get("provenance")),
                "coverage": copy.deepcopy(coverage),
                "coverageStatus": status,
                "externalZeroOverride": override,
                "overrideApplied": bool(
                    output.get("overrideApplied") or override),
                "rescoringAvailable": rescoring_available,
                "lineEvidence": line_evidence,
                "disciplineRequiredByScoring": discipline_required,
                "disciplinePartiallyVerified": bool(
                    discipline_required and has_lines and not override
                    and isinstance(discipline, dict)
                    and discipline.get("allVerified") is False),
                "scoreDraws": ([float(x) for x in active_scores]
                               if active_scores is not None else None),
                "boxScoreDraws": (copy.deepcopy(output.get("boxScoreDraws"))
                                  if has_lines and not override else None),
                "minutesDraws": (copy.deepcopy(output.get("minutesDraws"))
                                 if has_lines and not override else None),
                "scenarioIds": list(output.get("scenarioIds") or []),
                "rescoreVerification": rescore_verification,
                "providerOutputValidation": validation,
                "providerError": None,
            }
            entries[case_id] = _to_builtin(entry)
        except Exception as error:
            if on_error == "raise":
                raise
            entries[case_id] = _error_export_entry(
                case, context, seed_entry, error, cache_key)
    coverage_summary = _coverage_summary(entries)
    export = _base_export_metadata(context, provider, metadata)
    export["entries"] = entries
    export["coverage"] = coverage_summary
    export["views"] = {
        "scoreOnly": "released-comparator-score-only-1",
        "rescoreable": "released-comparator-rescoreable-1",
        "identicalCaseSet": True,
    }
    if context["alternateWeights"] is not None:
        rescored = _rescore_entries(
            entries, context["alternateWeights"],
            source_scoring_version=requested_scoring_version)
        export["alternateScoring"] = rescored
    if split_manifest_version not in (None, ""):
        export["splitManifestVersion"] = str(split_manifest_version)
    if split_manifest_sha256 not in (None, ""):
        export["splitManifestSha256"] = str(split_manifest_sha256)
    export["checksum"] = _export_checksum(export)
    return _to_builtin(export)


def rescore_comparator_export(export, scoring_weights):
    """Rescore a stored comparator export via complete lines (minutes included)."""
    validation = validate_comparator_export(export, verify_checksum=True)
    if not isinstance(scoring_weights, dict) or not scoring_weights:
        raise ValueError("rescore requires nonempty scoring weights")
    entries = export["entries"]
    result = _rescore_entries(
        entries, scoring_weights, source_scoring_version=export["scoringVersion"])
    result.update({
        "rescoreVersion": "released-comparator-rescore-1",
        "sourceExportChecksum": export.get("checksum"),
        "sourceCacheKey": export.get("cacheKey"),
        "sourceScoringVersion": export.get("scoringVersion"),
        "providerId": export.get("providerId"),
        "providerVersion": export.get("providerVersion"),
        "providerKind": export.get("providerKind"),
        "drawCount": export.get("drawCount"),
        "thresholds": copy.deepcopy(export.get("thresholds")),
        "seedManifest": copy.deepcopy(export.get("seedManifest")),
        "seedManifestSha256": export.get("seedManifestSha256"),
        "sourceFitManifestSha256": export.get("sourceFitManifestSha256"),
        "sourceValidation": {
            "caseCount": validation["caseCount"],
            "checksum": validation["checksum"],
        },
    })
    result["checksum"] = _export_checksum(result)
    return _to_builtin(result)


def _strip_entry_for_score_only(entry):
    allowed = (
        "caseId", "outcomeId", "playerId", "gameId", "origin", "targetDate",
        "league", "featureVersion", "cacheKey", "scoringVersion",
        "scoringWeights", "scoringWeightsSha256", "drawCount", "lineDrawCount",
        "seed", "seedRule", "seedManifestEntry", "sourceFitManifestSha256",
        "providerId", "providerVersion", "providerKind", "modelVersion",
        "providerScoringVersion", "providerScoringWeights", "forecastBasis",
        "trainingCutoff", "sourceVersions", "configuration", "flags",
        "provenance", "coverage", "coverageStatus", "externalZeroOverride",
        "overrideApplied", "disciplineRequiredByScoring",
        "disciplinePartiallyVerified", "scoreDraws", "scenarioIds",
        "rescoreVerification", "providerOutputValidation", "providerError",
    )
    result = {key: copy.deepcopy(entry.get(key))
              for key in allowed if key in entry}
    result["rescoringAvailable"] = False
    result["hasCompleteLines"] = False
    result["lineEvidence"] = {
        "lineDrawCount": entry.get("lineDrawCount", 0),
        "columns": list(MODEL_COUNTS),
        "note": "score-only view omits complete-line and minutes arrays",
        **({"linesOmitted": True}
           if entry.get("boxScoreDraws") is not None else {}),
    }
    return result


def _strip_entry_for_rescoreable(entry):
    allowed = (
        "caseId", "outcomeId", "playerId", "gameId", "origin", "targetDate",
        "league", "featureVersion", "cacheKey", "scoringVersion",
        "scoringWeights", "scoringWeightsSha256", "drawCount", "lineDrawCount",
        "seed", "seedRule", "seedManifestEntry", "sourceFitManifestSha256",
        "providerId", "providerVersion", "providerKind", "modelVersion",
        "providerScoringVersion", "providerScoringWeights", "forecastBasis",
        "trainingCutoff", "sourceVersions", "configuration", "flags",
        "provenance", "coverage", "coverageStatus", "externalZeroOverride",
        "overrideApplied", "rescoringAvailable",
        "disciplineRequiredByScoring", "disciplinePartiallyVerified",
        "scoreDraws", "boxScoreDraws", "minutesDraws", "lineEvidence",
        "scenarioIds", "rescoreVerification", "providerOutputValidation",
        "providerError",
    )
    result = {key: copy.deepcopy(entry.get(key))
              for key in allowed if key in entry}
    result["hasCompleteLines"] = bool(entry.get("boxScoreDraws") is not None)
    result["rescoringAvailable"] = bool(
        entry.get("rescoringAvailable")
        and entry.get("boxScoreDraws") is not None)
    return result


def comparator_export_view(export, view="score_only"):
    """Return score-only or rescoreable view of the same cases/lines/metadata."""
    if view not in {"score_only", "rescoreable"}:
        raise ValueError("view must be score_only or rescoreable")
    validate_comparator_export(export, verify_checksum=True)
    entries = {}
    source_entries = export["entries"]
    for case_id in export["caseSet"]:
        entry = source_entries[case_id]
        entries[case_id] = (
            _strip_entry_for_score_only(entry) if view == "score_only"
            else _strip_entry_for_rescoreable(entry))
    result = {
        "exportVersion": export["exportVersion"],
        "viewVersion": ("released-comparator-score-only-1"
                        if view == "score_only"
                        else "released-comparator-rescoreable-1"),
        "view": view,
        "sourceExportChecksum": export["checksum"],
        "sourceCacheKey": export["cacheKey"],
        "providerContractVersion": export["providerContractVersion"],
        "provider": copy.deepcopy(export["provider"]),
        "providerId": export["providerId"],
        "providerVersion": export["providerVersion"],
        "providerKind": export["providerKind"],
        "authoritative": export["authoritative"],
        "productionEquivalent": export["productionEquivalent"],
        "sourceFitManifest": copy.deepcopy(export["sourceFitManifest"]),
        "sourceFitManifestSha256": export["sourceFitManifestSha256"],
        "seedManifest": copy.deepcopy(export["seedManifest"]),
        "seedManifestSha256": export["seedManifestSha256"],
        "scoringVersion": export["scoringVersion"],
        "scoringWeights": copy.deepcopy(export["scoringWeights"]),
        "scoringWeightsSha256": export["scoringWeightsSha256"],
        "alternateScoringVersion": export.get("alternateScoringVersion"),
        "alternateScoringWeights": copy.deepcopy(
            export.get("alternateScoringWeights")),
        "alternateScoringWeightsSha256": export.get(
            "alternateScoringWeightsSha256"),
        "drawCount": export["drawCount"],
        "thresholds": copy.deepcopy(export["thresholds"]),
        "thresholdsSha256": export["thresholdsSha256"],
        "caseSet": list(export["caseSet"]),
        "caseSetSha256": export["caseSetSha256"],
        "caseOriginManifest": copy.deepcopy(export["caseOriginManifest"]),
        "caseOriginSha256": export["caseOriginSha256"],
        "entries": entries,
        "coverage": copy.deepcopy(export["coverage"]),
        "metadata": copy.deepcopy(export.get("metadata")),
        "views": {
            "identicalCaseSet": True,
            "identicalOriginScoringDrawsThresholdsCoverageWeights": True,
            "omitsCompleteLines": view == "score_only",
        },
    }
    if "alternateScoring" in export:
        alt = export["alternateScoring"]
        result["alternateScoring"] = {
            key: copy.deepcopy(alt.get(key))
            for key in ("scoringVersion", "scoringWeights",
                        "scoringWeightsSha256", "byStatus",
                        "rescoredFromCompleteLinesCases",
                        "externalZeroOverrideCases", "unavailableCases",
                        "identicalCaseSet", "caseSetSha256")
        }
        result["alternateScoring"]["entries"] = {
            case_id: {
                "scoreDraws": copy.deepcopy(
                    alt["entries"].get(case_id, {}).get("scoreDraws")),
                "coverage": copy.deepcopy(
                    alt["entries"].get(case_id, {}).get("coverage")),
                "externalZeroOverride": alt["entries"].get(
                    case_id, {}).get("externalZeroOverride"),
                "rescoredFromCompleteLines": alt["entries"].get(
                    case_id, {}).get("rescoredFromCompleteLines"),
                "reason": alt["entries"].get(case_id, {}).get("reason"),
            }
            for case_id in export["caseSet"]
        }
        result["alternateScoring"]["caseSet"] = list(export["caseSet"])
    result["checksum"] = _export_checksum(result)
    return _to_builtin(result)


def build_comparator_views(export):
    score_only = comparator_export_view(export, "score_only")
    rescoreable = comparator_export_view(export, "rescoreable")
    identity_fields = (
        "caseSet", "caseSetSha256", "caseOriginSha256",
        "scoringVersion", "scoringWeightsSha256", "drawCount",
        "thresholdsSha256", "seedManifestSha256", "sourceFitManifestSha256",
        "coverage",
    )
    for field in identity_fields:
        if score_only.get(field) != rescoreable.get(field):
            raise ValueError(f"comparator view mismatch for {field}")
    if sorted(score_only["entries"]) != sorted(rescoreable["entries"]):
        raise ValueError("comparator view case-key mismatch")
    return {"scoreOnly": score_only, "rescoreable": rescoreable}


def validate_comparator_export(export, *, verify_checksum=True):
    if not isinstance(export, dict):
        raise ValueError("comparator export must be a dict")
    required = (
        "exportVersion", "providerContractVersion", "provider",
        "providerId", "providerVersion", "providerKind",
        "sourceFitManifestSha256", "seedManifest", "seedManifestSha256",
        "scoringVersion", "scoringWeights", "scoringWeightsSha256",
        "drawCount", "thresholds", "caseSet", "caseSetSha256", "entries",
        "coverage", "cacheKey",
    )
    missing = [field for field in required if field not in export]
    if missing:
        raise ValueError(f"comparator export missing required fields: {missing}")
    if export["exportVersion"] != COMPARATOR_EXPORT_VERSION:
        raise ValueError("comparator exportVersion mismatch")
    split_bound_version = export.get("splitManifestVersion")
    if split_bound_version not in (None, ""):
        if str(split_bound_version) in INCOMPATIBLE_CORRECTED_SPLIT_MANIFEST_VERSIONS:
            raise ValueError(
                f"comparator splitManifestVersion {split_bound_version!r} is "
                "incompatible/rejected; requires corrected B05 version "
                f"{CORRECTED_SPLIT_MANIFEST_VERSION!r} (historical Oct 1-Nov 30 "
                "declaration preserved for old reports only)")
        if str(split_bound_version) != CORRECTED_SPLIT_MANIFEST_VERSION:
            raise ValueError(
                f"comparator splitManifestVersion {split_bound_version!r} is "
                f"unsupported; requires {CORRECTED_SPLIT_MANIFEST_VERSION!r}")
    split_bound_sha = export.get("splitManifestSha256")
    if split_bound_sha not in (None, ""):
        text = str(split_bound_sha).strip().lower()
        if not (len(text) == 64 and all(ch in "0123456789abcdef" for ch in text)):
            raise ValueError("comparator splitManifestSha256 must be 64 hex")
    if verify_checksum:
        checksum = export.get("checksum")
        if not isinstance(checksum, str) or checksum != _export_checksum(export):
            raise ValueError("comparator export checksum mismatch")
    case_set = [str(item) for item in export["caseSet"]]
    if len(set(case_set)) != len(case_set):
        raise ValueError("comparator export caseSet contains duplicates")
    if case_set != sorted(case_set):
        raise ValueError("comparator export caseSet must be sorted")
    if export["caseSetSha256"] != canonical_json_sha256(case_set):
        raise ValueError("comparator export caseSetSha256 mismatch")
    if export["seedManifestSha256"] != canonical_json_sha256(
            export["seedManifest"]):
        raise ValueError("comparator export seedManifestSha256 mismatch")
    if export["scoringWeightsSha256"] != canonical_json_sha256(
            export["scoringWeights"]):
        raise ValueError("comparator export scoringWeightsSha256 mismatch")
    if scoring_version(dict(export["scoringWeights"])) != export["scoringVersion"]:
        raise ValueError("comparator export scoringVersion/weights mismatch")
    entries = export["entries"]
    if not isinstance(entries, dict):
        raise ValueError("comparator export entries must be a dict")
    if sorted(entries) != case_set:
        raise ValueError("comparator export entries do not match caseSet")
    n = int(export["drawCount"])
    if n < 1:
        raise ValueError("comparator export drawCount must be positive")
    fixture_provider = export.get("providerKind") == "fixture_stub"
    if fixture_provider:
        if export.get("authoritative") or export.get("productionEquivalent"):
            raise ValueError("fixture stub export cannot claim production authority")
    for case_id in case_set:
        entry = entries[case_id]
        if str(entry.get("caseId")) != case_id:
            raise ValueError("comparator entry caseId mismatch")
        if str(entry.get("scoringVersion")) != str(export["scoringVersion"]):
            raise ValueError(f"{case_id}: entry scoringVersion mismatch")
        if int(entry.get("drawCount", -1)) != n:
            raise ValueError(f"{case_id}: entry drawCount mismatch")
        if int(entry.get("seed")) != int(
                (export["seedManifest"].get(case_id) or {}).get("seed")):
            raise ValueError(f"{case_id}: entry seed does not match seed manifest")
        expected_cache_key = comparator_cache_key(
            case_id, scoring_version=export["scoringVersion"],
            source_fit_manifest_sha256=export["sourceFitManifestSha256"],
            seed_entry=export["seedManifest"][case_id], draw_count=n)
        if entry.get("cacheKey") != expected_cache_key:
            raise ValueError(f"{case_id}: cacheKey mismatch")
        if entry.get("sourceFitManifestSha256") != export[
                "sourceFitManifestSha256"]:
            raise ValueError(f"{case_id}: sourceFitManifestSha256 mismatch")
        configuration = entry.get("configuration") or {}
        classification = configuration.get("classification")
        if fixture_provider and classification != "fixture_stub_non_production":
            raise ValueError("fixture stub entry must be labelled non-production")
        if classification in COMPARATOR_CONFIGURATION_CLASSES and (
                fixture_provider or entry.get("providerKind") == "fixture_stub"):
            raise ValueError("fixture stub cannot use a production configuration class")
        coverage = entry.get("coverage") or {}
        status = str(entry.get("coverageStatus")
                     or coverage.get("status") or "").casefold()
        if status not in {"usable", "fallback", "unavailable", "excluded"}:
            raise ValueError(f"{case_id}: invalid coverage status {status!r}")
        if status not in {"usable", "fallback"} and entry.get(
                "scoringVersion") != export["scoringVersion"]:
            raise ValueError(f"{case_id}: unavailable entry scoring mismatch")
        if entry.get("externalZeroOverride") and (
                entry.get("boxScoreDraws") is not None
                or entry.get("minutesDraws") is not None):
            raise ValueError(
                f"{case_id}: official zero override contains invented lines")
        if entry.get("externalZeroOverride") and entry.get("scoreDraws") is not None:
            if len(entry["scoreDraws"]) != n or any(
                    float(value) != 0.0 for value in entry["scoreDraws"]):
                raise ValueError(
                    f"{case_id}: official zero override requires zero scoreDraws")
        if entry.get("scoreDraws") is not None and len(entry["scoreDraws"]) != n:
            raise ValueError(f"{case_id}: entry scoreDraws length mismatch")
        if entry.get("boxScoreDraws") is not None:
            normalized_box = _normalize_pe_complete_fields(entry["boxScoreDraws"])
            normalized_minutes = _normalize_minutes(
                entry.get("minutesDraws"), n, required=True)
            if entry.get("scoreDraws") is not None and not entry.get(
                    "externalZeroOverride"):
                rescored = rescore_complete_lines(
                    normalized_box, normalized_minutes,
                    export["scoringWeights"])
                if len(rescored) != len(entry["scoreDraws"]) or max(
                        (abs(float(a) - float(b)) for a, b in zip(
                            rescored, entry["scoreDraws"])), default=0.0) > 1e-7:
                    raise ValueError(
                        f"{case_id}: stored scoreDraws disagree with canonical "
                        "complete-line rescore")
        elif entry.get("minutesDraws") is not None:
            raise ValueError(
                f"{case_id}: score-only entry must not carry minutesDraws")
        if entry.get("rescoringAvailable") and entry.get("boxScoreDraws") is None:
            raise ValueError(f"{case_id}: rescoringAvailable without complete lines")
    expected_coverage = _coverage_summary(entries)
    if _to_builtin(expected_coverage) != _to_builtin(export["coverage"]):
        raise ValueError("comparator export coverage summary mismatch")
    if "alternateScoring" in export:
        alt = export["alternateScoring"]
        if sorted(alt.get("entries", {})) != case_set:
            raise ValueError("alternateScoring case set mismatch")
        alt_weights = dict(alt.get("scoringWeights") or {})
        if str(alt.get("scoringVersion")) != scoring_version(alt_weights):
            raise ValueError("alternateScoring scoring version mismatch")
        if canonical_json_sha256(alt_weights) != \
                alt.get("scoringWeightsSha256"):
            raise ValueError("alternateScoring weights hash mismatch")
        expected_alt = _rescore_entries(
            entries, alt_weights,
            source_scoring_version=export["scoringVersion"])
        for case_id in case_set:
            alt_entry = alt["entries"][case_id]
            expected = expected_alt["entries"][case_id]
            alt_scores = alt_entry.get("scoreDraws")
            expected_scores = expected.get("scoreDraws")
            if expected_scores is None:
                if alt_scores is not None:
                    raise ValueError(
                        f"{case_id}: alternateScoring unexpected scoreDraws")
                continue
            if alt_scores is None or len(alt_scores) != len(expected_scores) \
                    or max((abs(float(a) - float(b))
                            for a, b in zip(expected_scores, alt_scores)),
                           default=0.0) > 1e-7:
                raise ValueError(
                    f"{case_id}: alternateScoring scoreDraws disagree with "
                    "canonical complete-line rescore")
    return {
        "valid": True,
        "checksum": export.get("checksum"),
        "caseCount": len(case_set),
        "drawCount": n,
        "coverage": copy.deepcopy(export["coverage"]),
        "fixtureStub": fixture_provider,
    }


def export_cache_key(export):
    return export.get("cacheKey") or canonical_json_sha256({
        "caseSet": export.get("caseSet"),
        "scoringVersion": export.get("scoringVersion"),
        "scoringWeightsSha256": export.get("scoringWeightsSha256"),
        "drawCount": export.get("drawCount"),
        "thresholdsSha256": export.get("thresholdsSha256"),
        "seedManifestSha256": export.get("seedManifestSha256"),
        "sourceFitManifestSha256": export.get("sourceFitManifestSha256"),
        "caseOriginSha256": export.get("caseOriginSha256"),
        "providerId": export.get("providerId"),
        "providerVersion": export.get("providerVersion"),
        "providerKind": export.get("providerKind"),
    })


def _export_json_bytes(value, *, pretty=False):
    value = _to_builtin(value)
    if pretty:
        return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)
                + "\n").encode("utf-8")
    return canonical_json_bytes(value) + b"\n"


def _write_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)
    return path


def save_comparator_export(export, path, *, pretty=True):
    """Persist a comparator export with embedded and sidecar SHA-256 checks."""
    validation = validate_comparator_export(export, verify_checksum=True)
    path = Path(path)
    data = _export_json_bytes(export, pretty=pretty)
    _write_atomic(path, data)
    file_sha = raw_bytes_sha256(data)
    sidecar = path.with_name(path.name + ".sha256")
    _write_atomic(sidecar, f"{file_sha}  {path.name}\n".encode("utf-8"))
    return {
        "path": str(path),
        "sidecar": str(sidecar),
        "fileSha256": file_sha,
        "checksum": export["checksum"],
        "cacheKey": export_cache_key(export),
        "validated": validation["valid"],
        "caseCount": validation["caseCount"],
    }


def load_comparator_export(path, *, verify_checksum=True, verify_sidecar=True):
    path = Path(path)
    data = path.read_bytes()
    sidecar = path.with_name(path.name + ".sha256")
    if verify_sidecar and sidecar.exists():
        tokens = sidecar.read_text(encoding="utf-8").strip().split()
        if not tokens or tokens[0] != raw_bytes_sha256(data):
            raise ValueError("comparator export sidecar sha256 mismatch")
    export = json.loads(data.decode("utf-8"))
    validate_comparator_export(export, verify_checksum=verify_checksum)
    return export


def save_comparator_view(view, path, *, pretty=True):
    if not isinstance(view, dict) or view.get("view") not in {
            "score_only", "rescoreable"}:
        raise ValueError("not a comparator view")
    checksum = _export_checksum(view)
    if view.get("checksum") is not None and view.get("checksum") != checksum:
        raise ValueError("comparator view checksum mismatch")
    view = _to_builtin(dict(view))
    view["checksum"] = checksum
    data = _export_json_bytes(view, pretty=pretty)
    path = Path(path)
    _write_atomic(path, data)
    file_sha = raw_bytes_sha256(data)
    sidecar = path.with_name(path.name + ".sha256")
    _write_atomic(sidecar, f"{file_sha}  {path.name}\n".encode("utf-8"))
    return {"path": str(path), "sidecar": str(sidecar),
            "fileSha256": file_sha, "checksum": checksum}


def load_comparator_view(path, *, verify_checksum=True):
    path = Path(path)
    data = path.read_bytes()
    sidecar = path.with_name(path.name + ".sha256")
    if sidecar.exists():
        tokens = sidecar.read_text(encoding="utf-8").strip().split()
        if not tokens or tokens[0] != raw_bytes_sha256(data):
            raise ValueError("comparator view sidecar sha256 mismatch")
    view = json.loads(data.decode("utf-8"))
    if view.get("view") not in {"score_only", "rescoreable"}:
        raise ValueError("not a comparator view")
    if verify_checksum and view.get("checksum") != _export_checksum(view):
        raise ValueError("comparator view checksum mismatch")
    return view


class ComparatorExportCache:
    """Shared case-keyed comparator export/view cache on disk."""

    CACHE_VERSION = "released-comparator-cache-1"

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.views_dir = self.root / "views"
        self.views_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "manifest.json"

    def _read_manifest(self):
        if not self.manifest_path.exists():
            return {"cacheVersion": self.CACHE_VERSION, "entries": {}}
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if manifest.get("cacheVersion") != self.CACHE_VERSION:
            raise ValueError("comparator cache manifest version mismatch")
        manifest.setdefault("entries", {})
        return manifest

    def _write_manifest(self, manifest):
        _write_atomic(self.manifest_path,
                      _export_json_bytes(manifest, pretty=True))

    def export_path(self, key):
        return self.root / f"export-{key}.json"

    def view_path(self, key, view):
        if view not in {"score_only", "rescoreable"}:
            raise ValueError("view must be score_only or rescoreable")
        label = "score-only" if view == "score_only" else "rescoreable"
        return self.views_dir / f"export-{key}-{label}.json"

    def has(self, key):
        return self.export_path(key).exists()

    def save(self, export, *, write_views=True):
        validate_comparator_export(export, verify_checksum=True)
        key = export_cache_key(export)
        if key != export.get("cacheKey"):
            raise ValueError("comparator export cacheKey mismatch")
        saved = save_comparator_export(export, self.export_path(key), pretty=True)
        manifest = self._read_manifest()
        manifest_entry = {
            "cacheKey": key,
            "exportPath": str(self.export_path(key).relative_to(self.root)),
            "fileSha256": saved["fileSha256"],
            "checksum": saved["checksum"],
            "caseSetSha256": export["caseSetSha256"],
            "seedManifestSha256": export["seedManifestSha256"],
            "sourceFitManifestSha256": export["sourceFitManifestSha256"],
            "scoringVersion": export["scoringVersion"],
            "scoringWeightsSha256": export["scoringWeightsSha256"],
            "drawCount": export["drawCount"],
            "thresholdsSha256": export["thresholdsSha256"],
            "coverageStatusCounts": copy.deepcopy(
                export["coverage"].get("byStatus")),
            "views": {},
        }
        if write_views:
            views = build_comparator_views(export)
            for view_name, view_key in (("score_only", "scoreOnly"),
                                        ("rescoreable", "rescoreable")):
                path = self.view_path(key, view_name)
                saved_view = save_comparator_view(views[view_key], path,
                                                  pretty=True)
                manifest_entry["views"][view_name] = {
                    "path": str(path.relative_to(self.root)),
                    "fileSha256": saved_view["fileSha256"],
                    "checksum": saved_view["checksum"],
                    "viewVersion": views[view_key]["viewVersion"],
                    "sourceExportChecksum": export["checksum"],
                }
        manifest["entries"][key] = manifest_entry
        self._write_manifest(manifest)
        return manifest_entry

    def load(self, key):
        export = load_comparator_export(self.export_path(key),
                                        verify_checksum=True,
                                        verify_sidecar=True)
        if export_cache_key(export) != key:
            raise ValueError("comparator cache key mismatch")
        manifest = self._read_manifest()
        entry = manifest["entries"].get(key)
        if entry is not None:
            data = self.export_path(key).read_bytes()
            if entry.get("fileSha256") != raw_bytes_sha256(data):
                raise ValueError("comparator cache manifest sha256 mismatch")
        return export

    def load_view(self, key, view):
        path = self.view_path(key, view)
        loaded = load_comparator_view(path, verify_checksum=True)
        source = self.load(key)
        if loaded.get("sourceExportChecksum") != source.get("checksum"):
            raise ValueError("comparator view source export checksum mismatch")
        if loaded.get("caseSet") != source.get("caseSet"):
            raise ValueError("comparator view case set mismatch")
        return loaded

    def entries(self):
        return copy.deepcopy(self._read_manifest().get("entries", {}))


def build_or_load_comparator_export(cache, cases, provider, *, scoring_weights,
                                    draw_count=320,
                                    alternate_scoring_weights=None,
                                    seed_manifest=None, thresholds=None,
                                    metadata=None, on_error="record"):
    """Load an existing shared cache entry or build and persist it once."""
    if not isinstance(cache, ComparatorExportCache):
        cache = ComparatorExportCache(cache)
    context = _prepare_export_context(
        cases, provider, scoring_weights=scoring_weights,
        draw_count=draw_count,
        alternate_scoring_weights=alternate_scoring_weights,
        seed_manifest=seed_manifest, thresholds=thresholds)
    key = context["cacheKey"]
    if cache.has(key):
        return cache.load(key)
    export = build_comparator_export(
        cases, provider, scoring_weights=scoring_weights,
        draw_count=draw_count,
        alternate_scoring_weights=alternate_scoring_weights,
        seed_manifest=seed_manifest, thresholds=thresholds,
        metadata=metadata, on_error=on_error)
    if export["cacheKey"] != key:
        raise ValueError("comparator export cache key changed during build")
    cache.save(export)
    return export


def comparator_gate_status(export, *, require_production_reference=True,
                           allow_historical_reference=True,
                           require_rescoreable=False,
                           require_complete_discipline=False,
                           min_eligible_cases=1,
                           max_unavailable_cases=None):
    """Evaluate whether an export provides a verified production comparator.

    Fixture stubs, recent-score diagnostics and uncalibrated/ablated fallbacks
    never satisfy the gate.  Historical references can satisfy it only when
    explicitly allowed and explicitly labelled by the export configuration.
    """
    validation = validate_comparator_export(export, verify_checksum=True)
    entries = export["entries"]
    allowed_classes = set()
    if require_production_reference:
        allowed_classes.add("verified_production_reference")
    if allow_historical_reference:
        allowed_classes.add("historically_reconstructable_reference")
    eligible_ids = []
    rejected = []
    if export.get("providerKind") == "fixture_stub" or validation["fixtureStub"]:
        reasons = ["FIXTURE_STUB_NOT_PRODUCTION_COMPARATOR"]
        eligible_ids = []
    else:
        for case_id in export["caseSet"]:
            entry = entries[case_id]
            configuration = entry.get("configuration") or {}
            classification = configuration.get("classification")
            status = entry.get("coverageStatus")
            reasons = []
            if classification not in allowed_classes:
                reasons.append(f"CONFIGURATION_{classification}")
            if not configuration.get("productionEquivalent"):
                reasons.append("CONFIGURATION_NOT_PRODUCTION_EQUIVALENT")
            if status not in {"usable", "fallback"}:
                reasons.append(f"COVERAGE_{status}")
            if require_rescoreable and not entry.get("rescoringAvailable"):
                reasons.append("NOT_RESCORABLE")
            if require_complete_discipline and entry.get(
                    "disciplinePartiallyVerified"):
                reasons.append("DISCIPLINE_PARTIALLY_VERIFIED")
            if require_complete_discipline and status == "fallback":
                reasons.append("COVERAGE_FALLBACK_NOT_ALLOWED")
            if reasons:
                rejected.append({"caseId": case_id, "reasons": reasons})
            else:
                eligible_ids.append(case_id)
        reasons = []
        if len(eligible_ids) < int(min_eligible_cases):
            reasons.append("INSUFFICIENT_PRODUCTION_EQUIVALENT_CASES")
        if not eligible_ids:
            reasons.append("NO_VERIFIED_PRODUCTION_COMPARATOR")
        coverage = export["coverage"]
        if max_unavailable_cases is not None and coverage.get(
                "unavailableCases", 0) > int(max_unavailable_cases):
            reasons.append("UNAVAILABLE_CASES_EXCEED_LIMIT")
        if export.get("providerKind") == "production" and not eligible_ids:
            reasons.append("PRODUCTION_PROVIDER_WITHOUT_ELIGIBLE_REFERENCE")
    coverage = copy.deepcopy(export["coverage"])
    return _to_builtin({
        "pass": not reasons,
        "reasons": reasons,
        "eligibleCaseIds": eligible_ids,
        "rejectedCases": rejected[:100],
        "eligibleCaseCount": len(eligible_ids),
        "caseCount": len(export["caseSet"]),
        "requireProductionReference": bool(require_production_reference),
        "allowHistoricalReference": bool(allow_historical_reference),
        "requireRescoreable": bool(require_rescoreable),
        "requireCompleteDiscipline": bool(require_complete_discipline),
        "coverage": coverage,
        "providerKind": export.get("providerKind"),
        "providerId": export.get("providerId"),
        "providerVersion": export.get("providerVersion"),
        "exportChecksum": export.get("checksum"),
        "exportCacheKey": export.get("cacheKey"),
        "verifiedProductionReferenceCases": coverage.get(
            "verifiedProductionReferenceCases", 0),
        "historicallyReconstructableReferenceCases": coverage.get(
            "historicallyReconstructableReferenceCases", 0),
        "nonAuthoritativeUncalibratedDiagnosticCases": coverage.get(
            "nonAuthoritativeUncalibratedDiagnosticCases", 0),
        "fixtureStubCases": coverage.get("fixtureStubCases", 0),
        "productionEquivalentUsableCases": coverage.get(
            "productionEquivalentUsableCases", 0),
    })


class ComparatorGateError(ValueError):
    """Raised when a required production comparator gate fails."""

    def __init__(self, message, *, coverage=None, reasons=None):
        super().__init__(message)
        self.coverage = coverage or {}
        self.reasons = list(reasons or [])


def assert_comparator_gate(export, **kwargs):
    gate = comparator_gate_status(export, **kwargs)
    if not gate["pass"]:
        raise ComparatorGateError(
            "production comparator gate failed: "
            + ", ".join(gate["reasons"]),
            coverage=gate["coverage"], reasons=gate["reasons"])
    return gate
