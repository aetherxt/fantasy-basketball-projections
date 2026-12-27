"""C10b origin-known pregame opportunities and historical calibration inputs.

The released calibration replay historically built each target identity from
the realized outcome row and accepted only the fit-time current histories.
That let a later team change, opponent correction, role/injury update or
superseded appearance/team revision change an earlier forecast.

This module is the shared C10b prediction/context producer:

* :func:`build_pregame_opportunities` builds a deterministic retrospective
  pregame opportunity list from origin-known schedule revisions, origin roster
  snapshots and the shared origin team-spell/trade resolver (via the corrected
  B03b universe enumerator).  Realized outcomes never contribute team,
  opponent, home/away, game, date, tipoff or origin fields.
* :class:`OriginContextProducer` resolves every case origin from the shared
  revision-aware ``EvidenceIndex``: active earlier appearance/team revisions
  (including reconstructed superseded rows), per-origin role-event versions
  (C17 seam), durable origin injury editions (C08 seam), scoped scoring (C24
  seam), block-prefix role/closing models cached by consumed evidence digest,
  and the released model helpers for profile/matchup/closing/conditional play.
* :func:`replay_cases_origin` / :func:`fit_release_origin` generate calibration
  cases/reports using those fixed pregame contexts and attach outcomes
  separately (C10a label seam).  A legacy outcome-row identity fallback remains
  available only as an explicitly labelled retrospective diagnostic.

All fixtures in this slice are synthetic contract-only.  Real authoritative
schedule/roster revisions and verified historical outcome evidence remain an
explicit external blocker; no candidate activation or scoring/default change is
made here.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone

import numpy as np

from . import replay_origin
from . import revision_store
from .context import TeamHistory

ORIGIN_CONTEXT_VERSION = "c10b-origin-context-1"
ORIGIN_OPPORTUNITY_VERSION = "c10b-pregame-opportunity-1"
ORIGIN_OPPORTUNITY_SOURCE = "pregame_origin_schedule_roster_revision"
LEGACY_OPPORTUNITY_SOURCE = "legacy_outcome_row_retrospective"
DEFAULT_PREDICTION_ORIGIN_HOUR = 12
RETROSPECTIVE_WINDOW_DAYS = 155
OPPORTUNITY_ERROR_ORIGIN_NOT_BEFORE_TIPOFF = (
    "PREDICTION_ORIGIN_NOT_BEFORE_TIPOFF")
OPPORTUNITY_ERROR_TIPOFF_UNAVAILABLE = "SCHEDULE_TIPOFF_UNAVAILABLE"
OPPORTUNITY_ERROR_INVALID_TIPOFF = "SCHEDULE_TIPOFF_UNPARSEABLE"
OPPORTUNITY_ERROR_INVALID_ORIGIN = "PREDICTION_ORIGIN_UNPARSEABLE"
OUTCOME_IDENTITY_OUT_OF_UNIVERSE = "OUTCOME_IDENTITY_OUTSIDE_ORIGIN_OPPORTUNITY"
LEGACY_OPPORTUNITY_APPROXIMATION = (
    "OPPORTUNITY_FROM_LEGACY_OUTCOME_ROW_RETROSPECTIVE")
MISSING_OLDER_REVISION_LABELS = (
    "APPEARANCE_HISTORICAL_REVISION_EXPIRED",
    "TEAM_HISTORICAL_REVISION_EXPIRED",
)


# ---------------------------------------------------------------------------
# Small deterministic/JSON helpers


def _canonical_sha256(value):
    return replay_origin.canonical_sha256(value)


def _safe_json(value):
    if isinstance(value, dict):
        return {str(key): _safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_safe_json(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def _parse_optional_ts(value):
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        return replay_origin.parse_timestamp(value)
    except (TypeError, ValueError):
        return None


def _canonical_iso(value):
    parsed = _parse_optional_ts(value)
    if parsed is None:
        raise ValueError(f"invalid timestamp: {value!r}")
    return parsed.isoformat()


def _date_text(value):
    return replay_origin._date(value).isoformat()


def _seed_for(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def _body_digest(row):
    try:
        return revision_store.body_digest(row)
    except Exception:
        return _canonical_sha256(_safe_json(row))


def _known_from_of(row):
    if not isinstance(row, dict):
        return None
    return _parse_optional_ts(
        row.get("_known_from", row.get("known_from", row.get("knownFrom"))))


def _known_until_of(row):
    if not isinstance(row, dict):
        return None
    return _parse_optional_ts(
        row.get("_known_until", row.get("known_until", row.get("knownUntil"))))


def _row_known_at(row, origin_dt):
    start = _known_from_of(row)
    if start is not None and start > origin_dt:
        return False
    stop = _known_until_of(row)
    if stop is not None and stop <= origin_dt:
        return False
    return True


def _row_digest_material(row):
    return {
        "body": _body_digest(row),
        "knownFrom": _canonical_iso(_known_from_of(row))
        if _known_from_of(row) is not None else None,
        "knownUntil": _canonical_iso(_known_until_of(row))
        if _known_until_of(row) is not None else None,
        "current": bool(row.get("_current", row.get("current", False))),
    }


def _rows_digest(rows):
    material = sorted(
        (_row_digest_material(row) for row in rows or () if isinstance(row, dict)),
        key=lambda item: (str(item["knownFrom"] or ""), item["body"],
                          str(item["knownUntil"] or "")))
    return _canonical_sha256(material)


def _profile_source_rows_digest(rows, day, team=None, model_version=None):
    evaluated = []
    day_text = _date_text(day)
    for row in rows or ():
        if not isinstance(row, dict):
            continue
        row_day = str(row.get("date", ""))[:10]
        if not row_day or row_day >= day_text:
            continue
        try:
            played_minutes = float(row.get("min", 0) or 0)
        except (TypeError, ValueError):
            played_minutes = 0.0
        if played_minutes <= 0:
            continue
        evaluated.append((row_day, str(row.get("game", "")), row))
    evaluated.sort(key=lambda item: (item[0], item[1]))
    material = {
        "contractVersion": "validated-profile-donors-1",
        "team": str(team) if team is not None else None,
        "targetDate": day_text,
        "modelVersion": model_version,
        "rows": [
            {
                "date": row_day,
                "game": str(row.get("game", "")),
                "body": _body_digest(row),
                "knownFrom": _canonical_iso(_known_from_of(row))
                if _known_from_of(row) is not None else None,
                "knownUntil": _canonical_iso(_known_until_of(row))
                if _known_until_of(row) is not None else None,
            }
            for row_day, _, row in evaluated
        ],
    }
    return _canonical_sha256(_safe_json(material))


def _opportunity_digest(opportunity):
    keys = (
        "caseId", "gameId", "playerId", "targetDate", "predictionOrigin",
        "team", "opponent", "home", "away", "tipoff", "opportunitySource",
        "fixedPregame", "authoritative", "diagnosticOnly",
    )
    payload = {key: opportunity.get(key) for key in keys}
    evidence = opportunity.get("opportunityEvidence")
    if isinstance(evidence, dict):
        payload["opportunityEvidence"] = {
            key: evidence.get(key)
            for key in sorted(evidence)
            if key in {
                "revisionId", "availableAt", "scheduleRevisionId",
                "scheduleKnownFrom", "rosterSnapshotIssuedAt",
                "universeRevisionId", "teamSource", "teamBasis",
                "membershipStatus",
            }
        }
    payload["approximationLabels"] = sorted(
        str(label) for label in (opportunity.get("approximationLabels") or ()))
    return _canonical_sha256(_safe_json(payload))


def _opportunity_set_digest(opportunities):
    material = sorted(
        (_opportunity_digest(item) for item in opportunities or ()
         if isinstance(item, dict)))
    return _canonical_sha256(material)


# ---------------------------------------------------------------------------
# Source/index adapters


def _as_index(source):
    if source is None:
        return None
    if hasattr(source, "evidence") and hasattr(source, "appearance_records"):
        return source
    if hasattr(source, "execute"):
        return replay_origin.EvidenceIndex(source)
    if isinstance(source, (str, bytes)):
        raise ValueError(
            "pass an open sqlite connection, EvidenceIndex or None source")
    if hasattr(source, "db"):
        return source
    raise TypeError("unsupported calibration origin source")


def _supports_kwarg(func, name):
    try:
        import inspect
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return False
    if name in signature.parameters:
        return True
    return any(parameter.kind == parameter.VAR_KEYWORD
               for parameter in signature.parameters.values())


def _evidence_kwargs(index, *, origin, target_date, policy, model_version,
                     scoring_weights, scoring_provenance, fallback_weights,
                     fallback_scoring_provenance, league, season, roster,
                     include_team, include_role_events, include_injuries,
                     include_schedule, calibration_mode, ablations):
    kwargs = {
        "target_date": target_date,
        "policy": policy,
        "model_version": model_version,
        "calibration_mode": calibration_mode,
        "include_team": include_team,
        "include_role_events": include_role_events,
        "include_injuries": include_injuries,
        "include_opportunity": False,
        "include_schedule": include_schedule,
        "league": league,
        "season": season,
        "ablations": tuple(ablations or ()),
    }
    if scoring_weights is not None:
        kwargs["scoring_weights"] = scoring_weights
        if scoring_provenance is not None:
            kwargs["scoring_provenance"] = scoring_provenance
    else:
        if fallback_weights is not None:
            kwargs["fallback_weights"] = fallback_weights
        if fallback_scoring_provenance is not None:
            kwargs["fallback_scoring_provenance"] = (
                fallback_scoring_provenance)
    method = index.evidence
    if _supports_kwarg(method, "roster"):
        kwargs["roster"] = roster
    # Pass only keyword arguments that this baseline/merged signature accepts.
    try:
        import inspect
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        return kwargs
    if any(parameter.kind == parameter.VAR_KEYWORD
           for parameter in signature.parameters.values()):
        return kwargs
    return {key: value for key, value in kwargs.items()
            if key in signature.parameters}


def _normalize_scoring_provenance(evidence, *, explicit_weights=False,
                                  explicit_provenance=None):
    scoring = {str(key): float(value)
               for key, value in (evidence.get("scoring") or {}).items()
               if value is not None}
    provenance = copy.deepcopy(evidence.get("scoringProvenance") or {})
    if not isinstance(provenance, dict):
        provenance = {"source": str(provenance)}
    if explicit_weights:
        # Caller-supplied weights cannot certify historical league scoring.
        provenance.update({
            "source": "explicit_override",
            "strictPointInTime": False,
            "scoringMode": "explicit_override",
            "configurationClass": "explicit_alternate_scoring",
            "requestedProvenance": explicit_provenance,
        })
        if "EXPLICIT_ALTERNATE_SCORING_CONFIGURATION" not in (
                provenance.get("approximationLabels") or []):
            provenance.setdefault("approximationLabels", []).append(
                "EXPLICIT_ALTERNATE_SCORING_CONFIGURATION")
    elif not scoring:
        provenance.update({
            "source": "unavailable",
            "strictPointInTime": False,
        })
    return scoring, provenance


# ---------------------------------------------------------------------------
# Origin role-event/injury adapters (C17 / C08 contracts with baseline-safe
# fallbacks for isolated tracks)


def _select_role_event_versions(rows, origin_dt):
    selected_by_key = {}
    stats = {
        "receivedRows": 0,
        "futureKnownRowsExcluded": 0,
        "supersededRowsExcluded": 0,
        "missingKnownFromExcluded": 0,
        "legacyBlankKnownFromRows": 0,
        "selectedVersions": 0,
    }
    for raw in rows or ():
        if not isinstance(raw, dict):
            continue
        stats["receivedRows"] += 1
        event = dict(raw)
        player = str(event.get("player") or "")
        if not player:
            continue
        event_type = str(event.get("event_type") or event.get("type") or "")
        effective = str(
            event.get("effective_date") or event.get("effectiveDate")
            or event.get("effective") or "")[:10]
        known_raw = (event.get("knownFrom") or event.get("known_from")
                     or event.get("availableFrom") or event.get("available_from"))
        known_dt = _parse_optional_ts(known_raw)
        if known_dt is None:
            stats["missingKnownFromExcluded"] += 1
            continue
        if known_dt > origin_dt:
            stats["futureKnownRowsExcluded"] += 1
            continue
        until_raw = (event.get("knownUntil") or event.get("known_until")
                     or event.get("availableUntil") or event.get("available_until"))
        until_dt = _parse_optional_ts(until_raw)
        if until_dt is not None and until_dt <= origin_dt:
            stats["supersededRowsExcluded"] += 1
            continue
        key = (player, effective, event_type)
        previous = selected_by_key.get(key)
        newest = (known_dt,
                  _parse_optional_ts(event.get("observedAt")
                                     or event.get("observed_at"))
                  or datetime.min.replace(tzinfo=timezone.utc),
                  _body_digest(event))
        if previous is None or newest > previous[0]:
            selected_by_key[key] = (newest, event)
    selected = {}
    revision_rows = []
    for key in sorted(selected_by_key):
        _, event = selected_by_key[key]
        event = dict(event)
        known_raw = (event.get("knownFrom") or event.get("known_from")
                     or event.get("availableFrom")
                     or event.get("available_from"))
        known_iso = _canonical_iso(known_raw)
        digest = _body_digest(event)
        event.setdefault("knownFrom", known_iso)
        event.setdefault("availableFrom", known_iso)
        event["availableFrom"] = known_iso
        event["knownFrom"] = known_iso
        event.setdefault("bodySha256", digest)
        event.setdefault("revisionId", "legacy-role-" + digest[:24])
        event.setdefault("provenanceStatus", "documented_claim_unverified")
        event.setdefault("evidenceQuality", "documented_claim_unverified")
        event.setdefault("verified", False)
        event.setdefault("legacy", True)
        player = str(event.get("player") or key[0])
        selected.setdefault(player, []).append(event)
        revision_rows.append({
            "revisionId": event.get("revisionId"),
            "bodySha256": event.get("bodySha256"),
            "availableFrom": event.get("availableFrom"),
        })
        stats["selectedVersions"] += 1
    for events in selected.values():
        events.sort(key=lambda item: (
            str(item.get("effectiveDate")
                or item.get("effective_date") or ""),
            str(item.get("type") or item.get("event_type") or ""),
            str(item.get("revisionId") or "")))
    digest_payload = {
        "contractVersion": "c17-role-event-revisions-1",
        "revisions": sorted(
            revision_rows,
            key=lambda item: (str(item.get("revisionId")),
                              str(item.get("availableFrom")))),
    }
    provenance = {
        "contractVersion": "c17-role-event-revisions-1",
        "source": "legacy_role_event_rows_asof_fallback",
        "resolutionMode": "known_from_interval_selection_fallback",
        "asOf": origin_dt.isoformat(),
        "manualEventsKnown": stats["selectedVersions"],
        "manualEventsMissingKnownFrom": stats["missingKnownFromExcluded"],
        "eventsFutureExcluded": stats["futureKnownRowsExcluded"],
        "eventsSupersededVersions": stats["supersededRowsExcluded"],
        "eventsSelected": stats["selectedVersions"],
        "selectedEventRevisionIds": sorted(
            str(item["revisionId"]) for item in revision_rows),
        "selectedEventVersionDigest":
            _canonical_sha256(_safe_json(digest_payload)),
        "strictPointInTime": stats["missingKnownFromExcluded"] == 0,
        "hasUnknownTimeEvents": stats["missingKnownFromExcluded"] > 0,
        "reason": ("ROLE_EVENT_KNOWN_FROM_UNKNOWN_LEGACY"
                   if stats["missingKnownFromExcluded"] else None),
        "raw": stats,
    }
    return selected, provenance


def resolve_role_events_at(index, origin_dt, evidence=None):
    """Resolve recorded role/restriction event versions at an exact origin.

    Uses the shared C17 resolver when present; otherwise performs equivalent
    known-from/half-open interval selection over revision-store/legacy rows.
    """
    if index is not None and getattr(index, "db", None) is not None:
        try:
            from . import role_events as role_store
            resolver = getattr(role_store, "resolve_model", None)
            if resolver is not None:
                model = resolver(index.db, origin_dt.isoformat())
                events_by_player = model.get("eventsByPlayer")
                if events_by_player is None:
                    events_by_player = defaultdict(list)
                    for event in model.get("events") or ():
                        if isinstance(event, dict):
                            events_by_player[str(event.get("player"))].append(
                                event)
                provenance = dict(model.get("provenance") or {})
                provenance["resolutionMode"] = "c17_role_event_versions_asof"
                provenance["source"] = "role_event_versions_asof"
                return dict(events_by_player), provenance
        except Exception:
            pass
    rows = []
    if index is not None:
        rows = list(getattr(index, "role_event_rows", []) or [])
    if not rows and evidence is not None:
        for events in (evidence.get("roleEvents") or {}).values():
            rows.extend(events or ())
    return _select_role_event_versions(rows, origin_dt)


def resolve_injuries_at(index, origin_dt, evidence=None):
    """Resolve durable origin-known injury evidence through the C08 adapter."""
    if index is not None and getattr(index, "db", None) is not None:
        try:
            from . import injury_report_history as injury_history
            replay = getattr(injury_history, "replay_injuries_at", None)
            if replay is not None:
                injuries, provenance = replay(
                    index.db, origin_dt.isoformat(),
                    availability="strict", include_legacy=False)
                provenance = dict(provenance or {})
                provenance.setdefault("mode", "durable_strict")
                provenance.setdefault("policyVersion", "pit-injury-replay-1")
                provenance.setdefault(
                    "strictPointInTime",
                    provenance.get("availability") == "strict"
                    and not provenance.get("unavailable"))
                if not provenance.get("rowsKnown") and (
                        provenance.get("status") in {
                            "unavailable_no_report_editions",
                            "unavailable_no_dated_archive"}):
                    provenance["strictPointInTime"] = False
                provenance["authoritative"] = bool(
                    provenance.get("strictPointInTime"))
                provenance["diagnosticOnly"] = not bool(
                    provenance.get("authoritative"))
                provenance["sourceAdapter"] = (
                    "injury_report_history.replay_injuries_at")
                return dict(injuries or {}), provenance
        except Exception as error:
            fallback_error = f"{type(error).__name__}: {error}"
        else:
            fallback_error = None
    else:
        fallback_error = None
    if evidence is not None:
        injuries = dict(evidence.get("injuries") or {})
        provenance = dict(evidence.get("injuryProvenance") or {})
        provenance.setdefault("mode", "legacy_retrospective_diagnostic")
        provenance["strictPointInTime"] = False
        provenance["authoritative"] = False
        provenance["diagnosticOnly"] = True
        provenance["sourceAdapter"] = "evidence_injuries_legacy_fixture"
        labels = list(provenance.get("approximationLabels") or [])
        if injuries and "INJURY_LEGACY_RETROSPECTIVE_DIAGNOSTIC_ONLY" not in labels:
            labels.append("INJURY_LEGACY_RETROSPECTIVE_DIAGNOSTIC_ONLY")
        provenance["approximationLabels"] = labels
        if fallback_error:
            provenance["fallbackReason"] = fallback_error
        return injuries, provenance
    return {}, {
        "mode": "durable_strict",
        "policyVersion": "pit-injury-replay-1",
        "status": "unavailable_no_report_editions",
        "strictPointInTime": False,
        "authoritative": False,
        "diagnosticOnly": True,
        "rowsKnown": 0,
    }


# ---------------------------------------------------------------------------
# Opportunity producer


class OriginContextProducer:
    """Origin-known pregame opportunity and context builder."""

    def __init__(self, source=None, *, policy="strict", model_version=None,
                 league=None, season=None, roster=None,
                 scoring_weights=None, scoring_provenance=None,
                 fallback_weights=None, fallback_scoring_provenance=None,
                 production=True, block_days=30, draws=96,
                 min_prior_games=14, oldest=None, through=None,
                 model_cache=None, opportunity_cache=None):
        self.index = _as_index(source)
        self.policy = policy
        self.model_version = model_version or replay_origin.VERSION
        self.league = str(league) if league is not None else None
        self.season = str(season) if season is not None else None
        self.roster = str(roster) if roster is not None else None
        self.scoring_weights = (
            {str(key): float(value)
             for key, value in scoring_weights.items()}
            if scoring_weights is not None else None)
        self.scoring_provenance = scoring_provenance
        self.fallback_weights = (
            {str(key): float(value)
             for key, value in fallback_weights.items()}
            if fallback_weights is not None else None)
        self.fallback_scoring_provenance = fallback_scoring_provenance
        self.production = bool(production)
        self.block_days = max(1, int(block_days or 30))
        self.draws = int(draws or 96)
        self.min_prior_games = int(min_prior_games)
        self.through = _date_text(through) if through is not None else None
        if oldest is not None:
            self.oldest = _date_text(oldest)
        elif self.through is not None:
            self.oldest = (
                date.fromisoformat(self.through)
                - timedelta(days=RETROSPECTIVE_WINDOW_DAYS)).isoformat()
        else:
            self.oldest = None
        self._evidence_cache = {}
        self._block_cache = (
            model_cache if isinstance(model_cache, dict) else {})
        self._block_short_cache = {}
        self._opportunity_cache = opportunity_cache
        self._role_cache = {}
        self._injury_cache = {}

    # -- evidence --------------------------------------------------------
    def evidence_at(self, origin, *, target_date=None, policy=None,
                    include_team=True, include_role_events=True,
                    include_injuries=True, include_schedule=True,
                    ablations=(), scoring_weights=None,
                    scoring_provenance=None, calibration_mode="none"):
        if self.index is None:
            raise ValueError("origin evidence requires an EvidenceIndex/db")
        origin_iso = _canonical_iso(origin)
        policy_value = policy or self.policy
        day_text = _date_text(target_date) if target_date else None
        key = (origin_iso, day_text, policy_value, bool(include_team),
               bool(include_role_events), bool(include_injuries),
               bool(include_schedule), tuple(ablations or ()),
               bool(scoring_weights is not None),
               calibration_mode)
        if key in self._evidence_cache:
            return self._evidence_cache[key]
        explicit_weights = scoring_weights is not None
        if scoring_weights is None:
            scoring_weights = self.scoring_weights
            scoring_provenance = self.scoring_provenance
        kwargs = _evidence_kwargs(
            self.index, origin=origin_iso, target_date=day_text,
            policy=policy_value, model_version=self.model_version,
            scoring_weights=scoring_weights,
            scoring_provenance=scoring_provenance,
            fallback_weights=self.fallback_weights,
            fallback_scoring_provenance=self.fallback_scoring_provenance,
            league=self.league, season=self.season, roster=self.roster,
            include_team=include_team,
            include_role_events=include_role_events,
            include_injuries=include_injuries,
            include_schedule=include_schedule,
            calibration_mode=calibration_mode, ablations=ablations)
        evidence = self.index.evidence(origin_iso, **kwargs)
        # Make explicit vs origin-snapshot scoring provenance truthful even on
        # the baseline before C24's scoped resolver is merged.
        if explicit_weights:
            scoring, prov = _normalize_scoring_provenance(
                evidence, explicit_weights=True,
                explicit_provenance=scoring_provenance)
            evidence = dict(evidence)
            evidence["scoring"] = scoring
            evidence["scoringProvenance"] = prov
        self._evidence_cache[key] = evidence
        return evidence

    def _scoring_at_origin(self, origin, *, evidence=None):
        if evidence is None:
            evidence = self.evidence_at(origin, include_schedule=False)
        explicit = self.scoring_weights is not None
        scoring, provenance = _normalize_scoring_provenance(
            evidence, explicit_weights=explicit,
            explicit_provenance=self.scoring_provenance)
        if scoring:
            try:
                version = replay_origin.scoring_version(scoring)
            except Exception:
                version = None
        else:
            version = evidence.get("scoringVersion")
        return scoring, provenance, version

    def _role_events_at(self, origin_dt, evidence=None):
        key = origin_dt.isoformat()
        if key in self._role_cache:
            return self._role_cache[key]
        result = resolve_role_events_at(self.index, origin_dt, evidence)
        self._role_cache[key] = result
        return result

    def _injuries_at(self, origin_dt, evidence=None):
        key = origin_dt.isoformat()
        if key in self._injury_cache:
            return self._injury_cache[key]
        result = resolve_injuries_at(self.index, origin_dt, evidence)
        self._injury_cache[key] = result
        return result

    # -- date discovery --------------------------------------------------
    def _schedule_game_dates(self):
        dates = set()
        index = self.index
        if index is None:
            return sorted(dates)
        db = getattr(index, "db", None)
        if db is not None:
            try:
                rows = db.execute(
                    "SELECT payload FROM schedule_revisions "
                    "WHERE kind='nba_schedule'").fetchall()
            except sqlite3.Error:
                rows = []
            for (body,) in rows:
                try:
                    payload = replay_origin.unpack(body)
                except Exception:
                    continue
                for game in (payload or {}).get("games") or ():
                    if not isinstance(game, dict):
                        continue
                    day = str(
                        game.get("date") or game.get("gameDate")
                        or game.get("effectiveTipoff") or game.get("tipoff")
                        or "")[:10]
                    if day:
                        dates.add(day)
        if not dates and getattr(index, "snapshots", None):
            for item in index.snapshots:
                for day in ((item.get("body") or {}).get("scheduleWeeksByDate")
                            or {}):
                    if isinstance(day, str) and len(day) >= 10:
                        dates.add(day[:10])
        return sorted(dates)

    def _resolve_target_dates(self, target_dates=None, *, start=None,
                              end=None, through=None):
        if target_dates is not None:
            if isinstance(target_dates, (str, date, datetime)):
                target_dates = [target_dates]
            return sorted({_date_text(day) for day in target_dates})
        start_day = _date_text(start) if start is not None else None
        end_day = _date_text(end) if end is not None else (
            _date_text(through) if through is not None else self.through)
        if start_day is not None or end_day is not None:
            schedule_dates = self._schedule_game_dates()
            if schedule_dates:
                return sorted(
                    day for day in schedule_dates
                    if (start_day is None or day >= start_day)
                    and (end_day is None or day <= end_day))
            if start_day is None or end_day is None:
                raise ValueError(
                    "start and end are both required without schedule dates")
            cursor = date.fromisoformat(start_day)
            stop = date.fromisoformat(end_day)
            return [
                (cursor + timedelta(days=offset)).isoformat()
                for offset in range((stop - cursor).days + 1)]
        schedule_dates = self._schedule_game_dates()
        if through is not None:
            through_day = _date_text(through)
            window_start = (
                date.fromisoformat(through_day)
                - timedelta(days=RETROSPECTIVE_WINDOW_DAYS)).isoformat()
            schedule_dates = [
                day for day in schedule_dates
                if window_start <= day <= through_day]
        if schedule_dates:
            return sorted(schedule_dates)
        raise ValueError(
            "target_dates or a start/end range with schedule evidence is "
            "required for pregame opportunity enumeration")

    # -- opportunities ---------------------------------------------------
    def build_opportunities(self, target_dates=None, *, start=None, end=None,
                            through=None, origins=None,
                            include_nonauthoritative=False):
        if self.index is None:
            raise ValueError("pregame opportunities require an EvidenceIndex")
        dates = self._resolve_target_dates(
            target_dates, start=start, end=end, through=through)
        from . import ml_features
        opportunities = []
        diagnostic_candidates = []
        opportunity_errors = Counter()
        origin_records = []
        for day in dates:
            origin = (origins.get(day) if isinstance(origins, dict)
                      else origins(day) if callable(origins) else None)
            origin = _canonical_iso(
                origin if origin is not None
                else replay_origin.origin_for_day(day))
            origin_dt = replay_origin.parse_timestamp(origin)
            evidence = self.evidence_at(
                origin, target_date=day, include_team=True,
                include_role_events=True, include_injuries=True,
                include_schedule=True)
            enumeration = ml_features.enumerate_origin_universe(
                evidence, target_date=day)
            scoring, scoring_prov, scoring_version_value = (
                self._scoring_at_origin(origin, evidence=evidence))
            _, role_prov = self._role_events_at(origin_dt, evidence)
            injuries_map, injury_prov = self._injuries_at(origin_dt, evidence)
            record = {
                "targetDate": day,
                "predictionOrigin": origin,
                "status": enumeration.get("status"),
                "authoritative": bool(enumeration.get("authoritative")),
                "reasons": list(enumeration.get("reasons") or []),
                "approximations": list(
                    enumeration.get("approximations") or []),
                "schedule": copy.deepcopy(enumeration.get("schedule") or {}),
                "identity": copy.deepcopy(enumeration.get("identity") or {}),
                "universeRevision": enumeration.get("universeRevision"),
                "candidatePlayerCount": enumeration.get(
                    "candidatePlayerCount", 0),
                "opportunityCount": len(enumeration.get("opportunities") or []),
                "authoritativeOpportunityCount": 0,
                "nonAuthoritativeCandidateCount": 0,
                "diagnosticCandidateCount": 0,
                "errorCounts": {},
                "scoring": copy.deepcopy(scoring_prov),
                "scoringVersion": scoring_version_value,
                "roleEventProvenance": {
                    "resolutionMode": role_prov.get("resolutionMode"),
                    "source": role_prov.get("source"),
                    "selectedEventVersionDigest": role_prov.get(
                        "selectedEventVersionDigest"),
                    "eventsSelected": role_prov.get("eventsSelected"),
                    "strictPointInTime": role_prov.get("strictPointInTime"),
                },
                "injuryProvenance": {
                    "mode": injury_prov.get("mode"),
                    "policyVersion": injury_prov.get("policyVersion"),
                    "status": injury_prov.get("status"),
                    "strictPointInTime": injury_prov.get("strictPointInTime"),
                    "authoritative": injury_prov.get("authoritative"),
                    "revisionDigest": injury_prov.get("revisionDigest"),
                    "rowsKnown": injury_prov.get("rowsKnown"),
                },
                "sameDayRestriction": (
                    "strict_noon_utc_origin_excludes_same_day_finals_and_"
                    "requires_origin_strictly_before_tipoff"),
                "roleAvailabilityCandidates": len(role_prov.get(
                    "selectedEventRevisionIds") or []),
                "injuryRowsKnownAtOrigin": len(injuries_map),
            }
            raw_evidence_schedule = evidence.get("schedule") or {}
            for schedule_key in (
                    "boundaryRevisionId", "boundarySource",
                    "boundarySourceVersion", "boundarySourceHash",
                    "boundaryObservedAt", "boundaryObservedAtExplicit",
                    "boundaryKnownFrom", "boundaryRecordedAt",
                    "boundaryEffectiveAvailableAt", "boundaryAvailabilityBasis",
                    "boundaryAvailabilityReason",
                    "boundaryAvailabilityBackdatedClaim",
                    "boundaryEarlierPublicationVerified",
                    "boundaryObservationMissing",
                    "boundaryAvailabilityContractVersion",
                    "boundaryVerified", "boundaryProvisional",
                    "boundaryStrictProspective", "boundaryReason",
                    "calendarScope"):
                if schedule_key in raw_evidence_schedule:
                    record["schedule"][schedule_key] = copy.deepcopy(
                        raw_evidence_schedule.get(schedule_key))
            errors = Counter()
            raw_schedule_games = {}
            for raw_game in (
                    (evidence.get("schedule") or {}).get("games") or ()):
                if isinstance(raw_game, dict):
                    raw_id = raw_game.get(
                        "id", raw_game.get("gameId",
                                           raw_game.get("game_id")))
                    if raw_id is not None:
                        raw_schedule_games[str(raw_id)] = raw_game
            if enumeration.get("authoritative"):
                for item in enumeration.get("opportunities") or ():
                    pid = str(item.get("player"))
                    gid = str(item.get("game"))
                    scheduled_game = item.get("scheduledGame") or {}
                    tipoff_raw = (
                        item.get("scheduledTipoff")
                        or scheduled_game.get("effectiveTipoff")
                        or scheduled_game.get("verifiedTipoff")
                        or scheduled_game.get("tipoff")
                        or scheduled_game.get("scheduledTipoff"))
                    tipoff_dt = _parse_optional_ts(tipoff_raw)
                    labels = []
                    errors_local = []
                    if tipoff_dt is None:
                        errors_local.append(OPPORTUNITY_ERROR_TIPOFF_UNAVAILABLE)
                    elif origin_dt >= tipoff_dt:
                        errors_local.append(
                            OPPORTUNITY_ERROR_ORIGIN_NOT_BEFORE_TIPOFF)
                    membership_verified = bool(item.get("membershipVerified"))
                    membership_status = str(
                        item.get("membershipStatus") or "unavailable")
                    authoritative = bool(
                        membership_verified
                        and item.get("scheduleAuthoritative", True)
                        and not errors_local)
                    if not membership_verified:
                        labels.append(
                            f"ORIGIN_MEMBERSHIP_{membership_status.upper()}_"
                            "NON_AUTHORITATIVE")
                    if not item.get("scheduleAuthoritative", True):
                        labels.append("ORIGIN_SCHEDULE_NON_AUTHORITATIVE")
                    if errors_local:
                        for label in errors_local:
                            opportunity_errors[label] += 1
                            errors[label] += 1
                    team = str(item.get("team"))
                    opponent = str(item.get("opponent"))
                    home_away = item.get("homeAway")
                    if home_away in (1, 1.0, True):
                        home, away = team, opponent
                    elif home_away in (0, 0.0, False):
                        home, away = opponent, team
                    else:
                        home = (str(scheduled_game.get("home"))
                                if scheduled_game.get("home") is not None
                                else None)
                        away = (str(scheduled_game.get("away"))
                                if scheduled_game.get("away") is not None
                                else None)
                        if not home or not away:
                            authoritative = False
                            labels.append("ORIGIN_HOME_AWAY_UNRESOLVED")
                    schedule_meta = record["schedule"]
                    available_candidates = [
                        value for value in (
                            schedule_meta.get("knownFrom"),
                            record["identity"].get("rosterSnapshotIssuedAt"))
                        if _parse_optional_ts(value) is not None]
                    available_at = (
                        max(available_candidates, key=replay_origin.parse_timestamp)
                        if available_candidates else None)
                    raw_game = raw_schedule_games.get(gid) or {}
                    week = scheduled_game.get("week")
                    if week is None:
                        week = raw_game.get("week", item.get("week"))
                    week_source = (
                        scheduled_game.get("weekAssignmentSource")
                        or raw_game.get("weekAssignmentSource"))
                    week_verified = scheduled_game.get(
                        "weekAssignmentVerified")
                    if week_verified is None:
                        week_verified = raw_game.get(
                            "weekAssignmentVerified")
                    opportunity = {
                        "caseId": replay_origin.case_id(
                            origin, day, pid, gid),
                        "gameId": gid,
                        "playerId": pid,
                        "targetDate": day,
                        "predictionOrigin": origin,
                        "team": team,
                        "opponent": opponent,
                        "home": home,
                        "away": away,
                        "tipoff": (tipoff_dt.isoformat()
                                   if tipoff_dt is not None else None),
                        "opportunitySource": ORIGIN_OPPORTUNITY_SOURCE,
                        "opportunityEvidence": {
                            "revisionId": (
                                schedule_meta.get("revisionId")
                                or record.get("universeRevision")),
                            "availableAt": available_at,
                            "scheduleRevisionId": schedule_meta.get(
                                "revisionId"),
                            "scheduleKnownFrom": schedule_meta.get(
                                "knownFrom"),
                            "scheduleSource": schedule_meta.get("source"),
                            "scheduleBoundaryRevisionId": schedule_meta.get(
                                "boundaryRevisionId"),
                            "rosterSnapshotIssuedAt": record["identity"].get(
                                "rosterSnapshotIssuedAt"),
                            "universeRevisionId": item.get(
                                "universeRevisionId"),
                            "universeStatus": item.get("universeStatus"),
                            "universeSource": item.get("universeSource"),
                            "teamSource": item.get("teamSource"),
                            "teamBasis": item.get("teamBasis"),
                            "membershipStatus": membership_status,
                            "membershipVerified": membership_verified,
                            "rosterTeamAtOrigin": item.get(
                                "rosterTeamAtOrigin"),
                            "scheduleGameId": gid,
                            "scheduledTipoff": (
                                tipoff_dt.isoformat()
                                if tipoff_dt is not None else None),
                            "roleEventVersionDigest": role_prov.get(
                                "selectedEventVersionDigest"),
                            "injuryMode": injury_prov.get("mode"),
                            "injuryRevisionDigest": injury_prov.get(
                                "revisionDigest"),
                            "scoringVersion": scoring_version_value,
                            "scoringSource": scoring_prov.get("source"),
                            "sameDayCutoffRule": (
                                "predictionOrigin_strictly_before_tipoff"),
                            "evidenceOrigin": origin,
                            "weekAssignmentSource": week_source,
                            "weekAssignmentVerified": week_verified,
                        },
                        "fixedPregame": True,
                        "authoritative": bool(authoritative),
                        "diagnosticOnly": not bool(authoritative),
                        "approximationLabels": list(dict.fromkeys(labels)),
                        "week": week,
                        "homeAway": home_away,
                        "contextRow": {
                            "date": day,
                            "game": gid,
                            "player": pid,
                            "team": team,
                            "opponent": opponent,
                            "home": home,
                            "away": away,
                            "tipoff": (tipoff_dt.isoformat()
                                       if tipoff_dt is not None else None),
                            "week": week,
                            "weekAssignmentSource": week_source,
                            "weekAssignmentVerified": week_verified,
                            "origin": origin,
                            "opportunitySource": ORIGIN_OPPORTUNITY_SOURCE,
                        },
                    }
                    if authoritative:
                        record["authoritativeOpportunityCount"] += 1
                        opportunities.append(opportunity)
                    else:
                        record["nonAuthoritativeCandidateCount"] += 1
                        record["diagnosticCandidateCount"] += 1
                        diagnostic_candidates.append(opportunity)
                        if include_nonauthoritative:
                            opportunities.append(opportunity)
            elif enumeration.get("opportunities"):
                # Defensive: non-authoritative enumeration never yields
                # authoritative opportunities.
                for item in enumeration.get("opportunities") or ():
                    record["diagnosticCandidateCount"] += 1
            record["errorCounts"] = dict(errors)
            origin_records.append(record)
        opportunities.sort(key=lambda item: (
            item["targetDate"], item["gameId"], item["playerId"],
            item["predictionOrigin"]))
        diagnostic_candidates.sort(key=lambda item: (
            item["targetDate"], item["gameId"], item["playerId"],
            item["predictionOrigin"]))
        coverage = {
            "targetDateCount": len(origin_records),
            "originEnumerationCount": len(origin_records),
            "authoritativeOriginCount": sum(
                1 for record in origin_records if record["authoritative"]),
            "unknownOrNonAuthoritativeOriginCount": sum(
                1 for record in origin_records if not record["authoritative"]),
            "statusCounts": dict(Counter(
                str(record["status"]) for record in origin_records)),
            "reasonCounts": dict(Counter(
                reason for record in origin_records
                for reason in (record["reasons"] or []))),
            "candidateOpportunities": len(opportunities),
            "nonAuthoritativeCandidates": len(diagnostic_candidates),
            "opportunityErrors": dict(opportunity_errors),
            "scheduleStatusCounts": dict(Counter(
                str(record["schedule"].get("status")
                    or record["schedule"].get("authoritative"))
                for record in origin_records)),
            "ranking": "deterministic sorted by targetDate, gameId, playerId",
        }
        report = {
            "contractVersion": ORIGIN_OPPORTUNITY_VERSION,
            "originContextVersion": ORIGIN_CONTEXT_VERSION,
            "source": ORIGIN_OPPORTUNITY_SOURCE,
            "opportunities": opportunities,
            "diagnosticCandidates": diagnostic_candidates,
            "opportunityErrors": dict(opportunity_errors),
            "origins": origin_records,
            "coverage": coverage,
            "opportunitySetDigest": _opportunity_set_digest(opportunities),
            "diagnosticCandidateSetDigest": _opportunity_set_digest(
                diagnostic_candidates),
            "provenance": {
                "builtFrom": (
                    "origin-known schedule revisions, origin roster snapshots "
                    "and origin team spells/trades; realized outcomes are "
                    "never consulted"),
                "targetDates": list(dates),
                "policy": self.policy,
                "scope": {
                    "league": self.league, "season": self.season,
                    "roster": self.roster,
                },
                "originRule": (
                    "target date 12:00 UTC unless explicit per-date origin; "
                    "prediction origin must be strictly before tipoff"),
                "sameDayRule": (
                    "strict origin evidence excludes same-day game finals and "
                    "target-day outcome rows from forecast priors"),
                "authoritativeRule": (
                    "verified origin roster/team-spell membership + "
                    "authoritative origin schedule revision + pregame tipoff "
                    "strictly after origin"),
                "classification": (
                    "synthetic contract-only fixtures are never real evidence"),
            },
        }
        return report

    # -- block-prefix models --------------------------------------------
    def _block_models_at(self, block_origin, block_day):
        origin_iso = _canonical_iso(block_origin)
        day_text = _date_text(block_day)
        short_key = (origin_iso, day_text)
        if short_key in self._block_short_cache:
            return self._block_short_cache[short_key]
        if not self.production:
            ablated = {
                "hmm": None, "rolePriors": None, "closing": None,
                "unavailable": [{"evidence": "role_closing_matchup",
                                 "reason": "FIT_ABLATED_DELIBERATE"}],
                "provenance": {
                    "fitMode": "ablated_deliberate",
                    "blockOrigin": origin_iso,
                    "blockStart": day_text,
                    "fitCutoff": (
                        date.fromisoformat(day_text)
                        - timedelta(days=1)).isoformat(),
                    "exclusiveCutoff": day_text,
                    "strictProspective": False,
                    "retrospective": True,
                    "approximationLabels": [
                        "RETROSPECTIVE_BLOCK_START_PREFIX_FIT"],
                    "contractVersion": ORIGIN_CONTEXT_VERSION,
                    "originContextProducer": True,
                    "ablated": True,
                },
            }
            self._block_short_cache[short_key] = ablated
            return ablated
        block_evidence = self.evidence_at(
            origin_iso, target_date=day_text, policy="strict",
            include_team=True, include_role_events=True,
            include_injuries=False, include_schedule=False,
            ablations=("calibration", "injuries", "schedule"))
        histories = block_evidence.get("histories") or {}
        team_rows = block_evidence.get("teamRows") or []
        team_history = block_evidence.get("teamHistory") or TeamHistory(
            team_rows)
        pace_by_game = {
            (str(game), str(team)): float(value)
            for (game, team), value in (
                block_evidence.get("paceByGame") or {}).items()}
        origin_dt = replay_origin.parse_timestamp(origin_iso)
        role_events_map, role_prov = self._role_events_at(
            origin_dt, block_evidence)
        scoring, scoring_prov, scoring_version_value = (
            self._scoring_at_origin(origin_iso, evidence=block_evidence))
        consumed_material = {
            "contractVersion": ORIGIN_CONTEXT_VERSION,
            "modelVersion": self.model_version,
            "blockDay": day_text,
            "blockOrigin": origin_iso,
            "scoringVersion": scoring_version_value,
            "scoringProvenance": {
                "source": scoring_prov.get("source"),
                "snapshotIssuedAt": scoring_prov.get("snapshotIssuedAt"),
                "strictPointInTime": scoring_prov.get("strictPointInTime"),
            },
            "histories": {
                str(pid): sorted(
                    (_row_digest_material(row) for row in rows or ()
                     if isinstance(row, dict)),
                    key=lambda item: (
                        str(item["knownFrom"] or ""), item["body"],
                        str(item["knownUntil"] or "")))
                for pid, rows in sorted(histories.items(),
                                        key=lambda item: str(item[0]))
            },
            "teamRows": sorted(
                (_row_digest_material(row) for row in team_rows
                 if isinstance(row, dict)),
                key=lambda item: (
                    str(item["knownFrom"] or ""), item["body"],
                    str(item["knownUntil"] or ""))),
            "paceByGame": sorted(
                [str(game), str(team), float(value)]
                for (game, team), value in pace_by_game.items()),
            "roleEvents": {
                "selectedEventVersionDigest": role_prov.get(
                    "selectedEventVersionDigest"),
                "selectedEventRevisionIds": list(role_prov.get(
                    "selectedEventRevisionIds") or []),
            },
        }
        cache_key = "c10b-block:" + _canonical_sha256(
            _safe_json(consumed_material))
        if cache_key in self._block_cache:
            cached = self._block_cache[cache_key]
            self._block_short_cache[short_key] = cached
            return cached
        from . import closing as closing_features
        from . import form as form_features
        provenance = {
            "fitMode": "retrospective_block_start_prefix_fit",
            "blockOrigin": origin_iso,
            "blockStart": day_text,
            "fitCutoff": (
                date.fromisoformat(day_text) - timedelta(days=1)).isoformat(),
            "exclusiveCutoff": day_text,
            "strictProspective": False,
            "retrospective": True,
            "approximationLabels": [
                "RETROSPECTIVE_BLOCK_START_PREFIX_FIT"],
            "contractVersion": ORIGIN_CONTEXT_VERSION,
            "originContextProducer": True,
            "consumedEvidenceDigest": cache_key.split(":", 1)[1],
            "cacheKey": cache_key,
            "scoringVersion": scoring_version_value,
            "scoringSource": scoring_prov.get("source"),
            "scoringStrictPointInTime": scoring_prov.get(
                "strictPointInTime"),
            "roleEventVersionDigest": role_prov.get(
                "selectedEventVersionDigest"),
        }
        result = {
            "hmm": None, "rolePriors": None, "closing": None,
            "unavailable": [], "provenance": provenance,
        }
        try:
            result["hmm"] = form_features.fit_hmm(
                histories, date.fromisoformat(day_text), pace_by_game)
        except Exception as error:
            result["unavailable"].append({
                "evidence": "form_hmm",
                "reason": (
                    f"FIT_UNAVAILABLE:{type(error).__name__}: {error}")})
        try:
            result["rolePriors"] = form_features.fit_role_priors(
                histories, date.fromisoformat(day_text), pace_by_game)
        except Exception as error:
            result["unavailable"].append({
                "evidence": "role_priors",
                "reason": (
                    f"FIT_UNAVAILABLE:{type(error).__name__}: {error}")})
        try:
            result["closing"] = closing_features.fit_close_model(
                histories, team_history, date.fromisoformat(day_text))
            if result["closing"] is None:
                result["unavailable"].append({
                    "evidence": "closing_model",
                    "reason": (
                        "FIT_UNAVAILABLE_INSUFFICIENT_OR_DEGENERATE_DATA")})
        except Exception as error:
            result["unavailable"].append({
                "evidence": "closing_model",
                "reason": (
                    f"FIT_UNAVAILABLE:{type(error).__name__}: {error}")})
        self._block_cache[cache_key] = result
        self._block_short_cache[short_key] = result
        return result

    def _block_schedule_for(self, target_day, case_origin_dt):
        if self.oldest is not None and self.through is not None:
            # Same chronological block cadence as released replay_cases.
            block_index = max(
                0, (target_day - date.fromisoformat(self.oldest)).days
                // self.block_days)
            block_day = (
                date.fromisoformat(self.oldest)
                + timedelta(days=block_index * self.block_days))
            if block_day > target_day:
                block_day = target_day
            block_origin = replay_origin.origin_for_day(block_day)
        else:
            block_day = replay_origin._date(replay_origin.known_date_bound(
                case_origin_dt, target_day, policy="strict"))
            if block_day > target_day:
                block_day = target_day
            block_origin = replay_origin.origin_for_day(block_day)
        return _canonical_iso(block_origin), block_day

    # -- per-opportunity context ----------------------------------------
    def build_case_context(self, opportunity, *, production=None,
                           count_stats=None, block_origin=None,
                           block_day=None):
        if self.index is None:
            raise ValueError("origin context requires an EvidenceIndex")
        production_value = (
            self.production if production is None else bool(production))
        origin = _canonical_iso(
            opportunity.get("predictionOrigin")
            or replay_origin.origin_for_day(opportunity["targetDate"]))
        origin_dt = replay_origin.parse_timestamp(origin)
        target_day_text = _date_text(opportunity["targetDate"])
        target_day = date.fromisoformat(target_day_text)
        pid = str(opportunity["playerId"])
        gid = str(opportunity["gameId"])
        evidence = self.evidence_at(
            origin, target_date=target_day_text, include_team=True,
            include_role_events=True, include_injuries=True,
            include_schedule=True)
        team = replay_origin.resolve_team_id(
            evidence, opportunity.get("team"))
        opponent = replay_origin.resolve_team_id(
            evidence, opportunity.get("opponent"))
        home = (replay_origin.resolve_team_id(
            evidence, opportunity.get("home"))
            if opportunity.get("home") is not None else None)
        away = (replay_origin.resolve_team_id(
            evidence, opportunity.get("away"))
            if opportunity.get("away") is not None else None)
        if block_origin is None or block_day is None:
            block_origin, block_day = self._block_schedule_for(
                target_day, origin_dt)
        else:
            block_day = date.fromisoformat(_date_text(block_day))
            block_origin = _canonical_iso(block_origin)
        block = self._block_models_at(block_origin, block_day)
        role_events_map, role_prov = self._role_events_at(
            origin_dt, evidence)
        events_for_player = (
            role_events_map.get(pid) or role_events_map.get(str(pid)) or [])
        injuries_map, injury_prov = self._injuries_at(origin_dt, evidence)
        injury_entry = (injuries_map.get((gid, pid))
                        or injuries_map.get((str(gid), str(pid))))
        raw_status = (injury_entry.get("status")
                      if isinstance(injury_entry, dict) else None)
        normalized_status = (str(raw_status).strip().casefold()
                             if raw_status not in (None, "")
                             else "unknown")
        injury_zero = normalized_status in {"out", "doubtful"}
        scoring, scoring_prov, scoring_version_value = (
            self._scoring_at_origin(origin, evidence=evidence))
        if not scoring:
            # Preserve caller fallback semantics when no origin snapshot is
            # available and no fallback was configured.
            if self.scoring_weights:
                scoring = dict(self.scoring_weights)
                scoring_prov = {
                    **scoring_prov,
                    "source": "explicit_fallback_scoring_weights",
                    "strictPointInTime": False,
                }
            elif evidence.get("scoring"):
                scoring = {str(key): float(value)
                           for key, value in evidence["scoring"].items()}
            if scoring:
                try:
                    scoring_version_value = replay_origin.scoring_version(
                        scoring)
                except Exception:
                    pass
        histories = evidence.get("histories") or {}
        all_player_rows = list(histories.get(pid)
                               or histories.get(str(pid)) or ())
        prior_rows = [
            dict(row) for row in all_player_rows
            if isinstance(row, dict)
            and str(row.get("date", ""))[:10] < target_day_text]
        prior_rows.sort(key=lambda row: (
            str(row.get("date", "")), str(row.get("game", ""))))
        played_prior = [
            row for row in prior_rows
            if float(row.get("min", 0) or 0) > 0]
        origin_pace = {
            (str(game), str(team_key)): float(value)
            for (game, team_key), value in (
                evidence.get("paceByGame") or {}).items()}
        team_history = evidence.get("teamHistory")
        if team_history is None:
            team_history = TeamHistory(evidence.get("teamRows") or [])
        role_context = None
        role_status = "unavailable"
        if not production_value:
            role_status = "ablated"
        elif block.get("hmm") is None:
            role_status = "unavailable_prefix_fit"
        else:
            from . import form as form_features
            player_obj = {
                "id": pid,
                "team": team,
                "nbaTeamId": team,
            }
            try:
                role_context = form_features.role_forecast_context(
                    prior_rows, player_obj, as_of=origin,
                    hmm_params=block["hmm"], cutoff_date=target_day,
                    target_date=target_day, pace_by_game=origin_pace,
                    events=events_for_player)
                role_status = ("applied" if role_context is not None
                               else "unavailable_no_valid_minutes")
            except Exception as error:
                role_context = None
                role_status = f"unavailable:{type(error).__name__}"
        profile = None
        profile_error = None
        if prior_rows:
            from . import model as model_features
            try:
                profile = model_features.make_profile(
                    prior_rows, team, target_day,
                    role_context=(role_context
                                  if role_status == "applied" else None))
            except Exception as error:
                profile_error = f"{type(error).__name__}: {error}"
        profile_identity = None
        if isinstance(profile, dict):
            declared = profile.get("profileIdentity")
            if isinstance(declared, dict):
                profile_identity = copy.deepcopy(declared)
        profile_source_digest = (
            profile_identity.get("sourceDigest")
            if isinstance(profile_identity, dict) else None)
        if not profile_source_digest:
            profile_source_digest = _profile_source_rows_digest(
                prior_rows, target_day, team, self.model_version)
        if not isinstance(profile_identity, dict):
            profile_identity = {
                "contractVersion": "validated-profile-donors-1",
                "sourceDigest": profile_source_digest,
                "evaluatedRows": len(played_prior),
                "computedBy": "calibration_origin._profile_source_rows_digest",
            }
        donor_coverage = (copy.deepcopy(profile.get("donorCoverage"))
                          if isinstance(profile, dict) else None)
        matchup_context = None
        matchup_status = "unavailable"
        if team is not None and opponent is not None:
            try:
                matchup_context = team_history.context(
                    str(team), str(opponent), target_day_text)
                matchup_status = (
                    "applied" if matchup_context is not None
                    else "unavailable_insufficient_games")
            except Exception as error:
                matchup_status = f"unavailable:{type(error).__name__}"
        closing_probability = None
        closing_status = "unavailable"
        if not production_value:
            closing_status = "ablated"
        elif block.get("closing") is None:
            closing_status = "unavailable_prefix_fit"
        elif not (isinstance(profile, dict)
                  and profile.get("closingModel", {}).get("available")):
            closing_status = "unavailable_no_closing_model"
        elif home is None or away is None:
            closing_status = "unavailable_home_away_identity"
        else:
            from . import closing as closing_features
            try:
                closing_probability = (
                    closing_features.pregame_close_probability(
                        block["closing"], team_history,
                        str(home), str(away), target_day_text))
                closing_status = (
                    "applied" if closing_probability is not None
                    else "unavailable_probability")
            except Exception as error:
                closing_probability = None
                closing_status = f"unavailable:{type(error).__name__}"
        seed = _seed_for(pid + ":" + gid)
        base = matchup = empirical = None
        if isinstance(profile, dict) and scoring:
            from . import model as model_features
            if injury_zero:
                zeros = np.zeros(self.draws, dtype=float)
                base = zeros
                matchup = zeros
                empirical = zeros
            else:
                baseline_lines = model_features.samples(
                    profile, seed, self.draws, mode="quarter",
                    count_stats=count_stats or (),
                    closing_probability=closing_probability)
                base = np.sort([
                    model_features.score(draw, scoring)
                    for draw in baseline_lines])
                matchup = (
                    np.sort([
                        model_features.score(draw, scoring)
                        for draw in model_features.samples(
                            profile, seed, self.draws, mode="quarter",
                            matchup=matchup_context,
                            count_stats=count_stats or (),
                            closing_probability=closing_probability)])
                    if matchup_context is not None else None)
                empirical = np.sort([
                    model_features.score(draw, scoring)
                    for draw in model_features.samples(
                        profile, seed, self.draws, mode="empirical")])
        appearance_meta = (
            (evidence.get("sources") or {}).get("appearances") or {})
        team_meta = (
            (evidence.get("sources") or {}).get("teamGames") or {})
        expired_count = int(appearance_meta.get("expiredEvidenceCount") or 0) \
            + int(team_meta.get("expiredEvidenceCount") or 0)
        legacy_blank_rows = int(
            appearance_meta.get("legacyBlankKnownFromRows") or 0) \
            + int(team_meta.get("legacyBlankKnownFromRows") or 0)
        revision_rows_selected = int(
            appearance_meta.get("revisionRowsSelected") or 0) \
            + int(team_meta.get("revisionRowsSelected") or 0)
        evidence_approximations = list(
            evidence.get("approximations") or [])
        missing_older_revisions = bool(
            expired_count
            or any(label in evidence_approximations
                   for label in MISSING_OLDER_REVISION_LABELS))
        context_provenance = {
            "contractVersion": ORIGIN_CONTEXT_VERSION,
            "producer": "calibration_origin.OriginContextProducer",
            "origin": origin,
            "targetDate": target_day_text,
            "playerId": pid,
            "gameId": gid,
            "opportunity": {
                key: copy.deepcopy(opportunity.get(key))
                for key in (
                    "caseId", "gameId", "playerId", "targetDate",
                    "predictionOrigin", "team", "opponent", "home", "away",
                    "tipoff", "opportunitySource", "opportunityEvidence",
                    "fixedPregame", "authoritative", "diagnosticOnly",
                    "approximationLabels", "week", "homeAway")
            },
            "opportunitySource": opportunity.get("opportunitySource"),
            "opportunityFixedPregame": bool(
                opportunity.get("fixedPregame")),
            "opportunityDiagnosticOnly": bool(
                opportunity.get("diagnosticOnly")),
            "opportunityAuthoritative": bool(
                opportunity.get("authoritative")),
            "opportunityApproximationLabels": list(
                opportunity.get("approximationLabels") or []),
            "originIdentity": {
                "team": team,
                "opponent": opponent,
                "home": home,
                "away": away,
                "source": "pregame_opportunity",
                "outcomeIdentityUsed": False,
            },
            "evidenceOrigin": origin,
            "knownDateBound": evidence.get("knownDateBound"),
            "policy": evidence.get("policy"),
            "scoring": copy.deepcopy(scoring_prov),
            "scoringVersion": scoring_version_value,
            "roleEventProvenance": copy.deepcopy(role_prov),
            "injuryProvenance": copy.deepcopy(injury_prov),
            "injuryStatus": normalized_status,
            "injuryForecastBasis": (
                "official_status_zero" if injury_zero
                else "assumes_playing"),
            "blockModels": copy.deepcopy(block.get("provenance") or {}),
            "blockModelsUnavailable": copy.deepcopy(
                block.get("unavailable") or []),
            "profileSourceDigest": profile_source_digest,
            "profileIdentity": copy.deepcopy(profile_identity),
            "donorCoverage": donor_coverage,
            "roleContextStatus": role_status,
            "matchupContextStatus": matchup_status,
            "closingStatus": closing_status,
            "closingProbability": closing_probability,
            "coverage": {
                "appearanceRowsSelected": appearance_meta.get(
                    "selectedRows", len(all_player_rows)),
                "appearanceRevisionRowsSelected": appearance_meta.get(
                    "revisionRowsSelected", 0),
                "appearanceCurrentRowsSelected": appearance_meta.get(
                    "currentRowsSelected", 0),
                "appearanceFutureKnownRowsExcluded": appearance_meta.get(
                    "futureKnownRowsExcluded", 0),
                "appearanceFutureDatedRowsExcluded": appearance_meta.get(
                    "futureDatedRowsExcluded", 0),
                "appearanceLegacyBlankKnownFromRows": appearance_meta.get(
                    "legacyBlankKnownFromRows", 0),
                "appearanceExpiredEvidenceCount": appearance_meta.get(
                    "expiredEvidenceCount", 0),
                "teamRowsSelected": team_meta.get("selectedRows", 0),
                "teamRevisionRowsSelected": team_meta.get(
                    "revisionRowsSelected", 0),
                "teamLegacyBlankKnownFromRows": team_meta.get(
                    "legacyBlankKnownFromRows", 0),
                "teamExpiredEvidenceCount": team_meta.get(
                    "expiredEvidenceCount", 0),
                "revisionRowsSelected": revision_rows_selected,
                "legacyBlankRowsSelected": legacy_blank_rows,
                "expiredEvidenceCount": expired_count,
                "missingOlderRevisions": missing_older_revisions,
                "evidenceApproximations": evidence_approximations,
                "priorRowsReceived": len(all_player_rows),
                "priorRowsUsed": len(prior_rows),
                "playedPriorRowsUsed": len(played_prior),
                "sameDayTargetRowsExcluded": sum(
                    1 for row in all_player_rows
                    if str(row.get("date", ""))[:10]
                    == target_day_text),
                "roleEventsSelected": role_prov.get("eventsSelected", 0),
                "injuryRowsKnown": len(injuries_map),
                "injuryMode": injury_prov.get("mode"),
                "scoringSource": scoring_prov.get("source"),
                "scoringStrictPointInTime": scoring_prov.get(
                    "strictPointInTime"),
                "diagnosticActualTargetMatched": bool(
                    opportunity.get("opportunitySource")
                    == LEGACY_OPPORTUNITY_SOURCE),
            },
        }
        return {
            "origin": origin,
            "originDt": origin_dt,
            "targetDate": target_day_text,
            "targetDay": target_day,
            "playerId": pid,
            "gameId": gid,
            "opportunity": copy.deepcopy(opportunity),
            "evidence": evidence,
            "team": team,
            "opponent": opponent,
            "home": home,
            "away": away,
            "priorRows": prior_rows,
            "playedPriorRows": played_prior,
            "profile": profile,
            "profileError": profile_error,
            "profileTeam": team,
            "profileOpponent": opponent,
            "profileIdentity": profile_identity,
            "profileSourceDigest": profile_source_digest,
            "donorCoverage": donor_coverage,
            "teamHistory": team_history,
            "paceByGame": origin_pace,
            "roleEvents": events_for_player,
            "roleEventProvenance": role_prov,
            "roleContext": role_context,
            "roleContextStatus": role_status,
            "matchup": matchup_context,
            "matchupContextStatus": matchup_status,
            "closingProbability": closing_probability,
            "closingStatus": closing_status,
            "scoring": scoring,
            "scoringProvenance": scoring_prov,
            "scoringVersion": scoring_version_value,
            "injuries": injuries_map,
            "injuryProvenance": injury_prov,
            "injury": copy.deepcopy(injury_entry),
            "injuryStatus": normalized_status,
            "injuryForecastBasis": (
                "official_status_zero" if injury_zero
                else "assumes_playing"),
            "blockModels": block,
            "seed": seed,
            "base": base,
            "matchupValues": matchup,
            "empirical": empirical,
            "provenance": context_provenance,
        }

    def forecast_opportunity(self, opportunity, *, production=None,
                             count_stats=None, block_origin=None,
                             block_day=None):
        """Forecast one fixed pregame opportunity without any outcome row."""
        context = self.build_case_context(
            opportunity, production=production, count_stats=count_stats,
            block_origin=block_origin, block_day=block_day)
        provenance = dict(context["provenance"])
        provenance["productionEquivalent"] = bool(
            self.production if production is None else production)
        provenance["calibrationConfig"] = {
            "source": "uncalibrated_during_fit",
            "matchupEnabledInFit": bool(
                context["matchup"] is not None),
        }
        return {
            "caseId": provenance.get("opportunity", {}).get("caseId"),
            "gameId": context["gameId"],
            "playerId": context["playerId"],
            "targetDate": context["targetDate"],
            "predictionOrigin": context["origin"],
            "team": context["team"],
            "opponent": context["opponent"],
            "home": context["home"],
            "away": context["away"],
            "seed": context["seed"],
            "profile": context["profile"],
            "profileSourceDigest": context["profileSourceDigest"],
            "profileIdentity": copy.deepcopy(context["profileIdentity"]),
            "donorCoverage": copy.deepcopy(context["donorCoverage"]),
            "roleContext": context["roleContext"],
            "roleContextStatus": context["roleContextStatus"],
            "matchup": context["matchup"],
            "matchupContextStatus": context["matchupContextStatus"],
            "closingProbability": context["closingProbability"],
            "closingStatus": context["closingStatus"],
            "scoringProvenance": copy.deepcopy(context["scoringProvenance"]),
            "scoringVersion": context["scoringVersion"],
            "injuryStatus": context["injuryStatus"],
            "injuryForecastBasis": context["injuryForecastBasis"],
            "injuryProvenance": copy.deepcopy(context["injuryProvenance"]),
            "roleEventProvenance": copy.deepcopy(
                context["roleEventProvenance"]),
            "blockModels": copy.deepcopy(
                context["blockModels"].get("provenance") or {}),
            "base": None if context["base"] is None else list(
                float(value) for value in context["base"]),
            "matchupValues": (None if context["matchupValues"] is None
                              else list(float(value)
                                        for value in context["matchupValues"])),
            "empirical": None if context["empirical"] is None else list(
                float(value) for value in context["empirical"]),
            "provenance": provenance,
            "context": context,
        }


# ---------------------------------------------------------------------------
# Legacy diagnostic opportunities and outcome attachment


def build_legacy_diagnostic_opportunities(histories, *, min_prior_games=14,
                                          origin=None, through=None,
                                          focus=None):
    """Build the explicitly labelled retrospective actual-matched fallback."""
    cutoff = _date_text(through) if through is not None else None
    focus_set = {str(pid) for pid in focus} if focus else None
    minimum = int(min_prior_games)
    opportunities = []
    for pid, history in (histories or {}).items():
        pid = str(pid)
        if focus_set and pid not in focus_set:
            continue
        played = sorted(
            (row for row in history or ()
             if isinstance(row, dict)
             and float(row.get("min", 0) or 0) > 0
             and (cutoff is None
                  or str(row.get("date", ""))[:10] <= cutoff)),
            key=lambda row: (
                str(row.get("date", ""))[:10], str(row.get("game", ""))))
        for index in range(minimum, len(played)):
            row = played[index]
            day = str(row.get("date", ""))[:10]
            game = str(row.get("game", ""))
            team = row.get("team")
            opponent = row.get("opponent")
            case_origin = _canonical_iso(
                origin if origin is not None
                else replay_origin.origin_for_day(day))
            home = row.get("home") or team
            away = row.get("away") or opponent
            opportunities.append({
                "caseId": replay_origin.case_id(
                    case_origin, day, pid, game),
                "gameId": game,
                "playerId": pid,
                "targetDate": day,
                "predictionOrigin": case_origin,
                "team": str(team) if team is not None else None,
                "opponent": (str(opponent)
                             if opponent is not None else None),
                "home": str(home) if home is not None else None,
                "away": str(away) if away is not None else None,
                "tipoff": row.get("tipoff"),
                "opportunitySource": LEGACY_OPPORTUNITY_SOURCE,
                "opportunityEvidence": {
                    "reason": (
                        "actual outcome row identity used only as labelled "
                        "retrospective diagnostic; never independent gate "
                        "evidence"),
                    "actualOutcomeRow": True,
                    "diagnosticActualTargetMatched": True,
                    "rowKnownFrom": _canonical_iso(_known_from_of(row))
                    if _known_from_of(row) is not None else None,
                },
                "fixedPregame": False,
                "authoritative": False,
                "diagnosticOnly": True,
                "approximationLabels": [LEGACY_OPPORTUNITY_APPROXIMATION],
                "contextRow": {
                    "date": day, "game": game, "player": pid,
                    "team": row.get("team"),
                    "opponent": row.get("opponent"),
                    "home": row.get("home"), "away": row.get("away"),
                    "origin": case_origin,
                    "opportunitySource": LEGACY_OPPORTUNITY_SOURCE,
                },
            })
    opportunities.sort(key=lambda item: (
        item["targetDate"], item["gameId"], item["playerId"],
        item["predictionOrigin"]))
    return opportunities


def _build_outcome_index(index, *, histories=None, outcome_rows=None,
                         fit_cutoff=None):
    rows_by_key = {}
    cutoff_dt = _parse_optional_ts(fit_cutoff)
    if fit_cutoff is not None:
        try:
            resolved_cutoff = replay_origin.resolve_cutoff(
                fit_cutoff, label="fit_information_cutoff")
            boundary_dt = _parse_optional_ts(
                resolved_cutoff.get("latestAllowedInputAvailability"))
            if boundary_dt is not None:
                cutoff_dt = boundary_dt
        except Exception:
            pass

    def add_row(pid_hint, row):
        if not isinstance(row, dict):
            return
        pid = str(row.get("player", pid_hint))
        game = str(row.get("game", row.get("gameId", "")))
        day = str(row.get("date", ""))[:10]
        if not game or not pid:
            return
        copy_row = dict(row)
        copy_row.setdefault("player", pid)
        copy_row.setdefault("game", game)
        if day:
            copy_row.setdefault("date", day)
        key = (game, pid)
        current = rows_by_key.get(key)
        if current is None:
            rows_by_key[key] = copy_row
            return
        # Prefer the version active at the fit cutoff; otherwise the newest
        # explicit availability time.
        candidates = [current, copy_row]
        eligible = [row for row in candidates
                    if cutoff_dt is None or _row_known_at(row, cutoff_dt)]
        pool = eligible or candidates

        def rank(row):
            known = _known_from_of(row)
            return (
                known or datetime.min.replace(tzinfo=timezone.utc),
                1 if row.get("_current", row.get("current", False)) else 0,
                _body_digest(row))
        rows_by_key[key] = max(pool, key=rank)

    if outcome_rows is not None:
        if isinstance(outcome_rows, dict):
            for pid, value in outcome_rows.items():
                if isinstance(value, dict):
                    add_row(pid, value)
                else:
                    for row in value or ():
                        add_row(pid, row)
        else:
            for row in outcome_rows or ():
                add_row(None, row)
        load_index_records = False
    elif histories and any(
            isinstance(row, dict) and any(
                key in row for key in (
                    "_known_from", "known_from", "knownFrom",
                    "_known_until", "known_until", "knownUntil"))
            for rows in histories.values() for row in rows or ()):
        for pid, history in histories.items():
            for row in history or ():
                add_row(pid, row)
        load_index_records = False
    elif index is not None and getattr(index, "db", None) is not None:
        load_index_records = True
    else:
        for pid, history in (histories or {}).items():
            for row in history or ():
                add_row(pid, row)
        load_index_records = False
    if load_index_records and index is not None:
        records = list(getattr(index, "appearance_records", []) or [])
        grouped = defaultdict(list)
        for record in records:
            grouped[(record.get("game"), record.get("player"))].append(record)
        for key, items in grouped.items():
            eligible = [record for record in items
                        if cutoff_dt is None
                        or revision_store.version_eligible(record, cutoff_dt)]
            if cutoff_dt is not None:
                chosen = (revision_store.select_version(eligible, cutoff_dt)
                          if eligible else None)
            else:
                current = [record for record in items if record.get("current")]
                pool = current or items
                chosen = max(
                    pool,
                    key=lambda record: (
                        record.get("knownFrom")
                        or datetime.min.replace(tzinfo=timezone.utc),
                        1 if record.get("current") else 0,
                        str(record.get("bodySha256") or "")))
            if chosen is None:
                continue
            row = dict(chosen.get("row") or {})
            row.setdefault("player", str(chosen.get("player")))
            row.setdefault("game", str(chosen.get("game")))
            row.setdefault("date", str(chosen.get("date", ""))[:10])
            row["_known_from"] = (
                chosen.get("knownFrom").isoformat()
                if chosen.get("knownFrom") is not None else None)
            row["_known_until"] = (
                chosen.get("knownUntil").isoformat()
                if chosen.get("knownUntil") is not None else None)
            row["_current"] = bool(chosen.get("current"))
            add_row(str(chosen.get("player")), row)
    return rows_by_key


def _outcome_identity_attachment(context, outcome_row):
    if outcome_row is None:
        return {
            "status": "missing_outcome",
            "identityMatch": None,
            "outOfUniverse": False,
            "diagnosticOnly": False,
            "approximationLabels": [],
            "outcomeTeam": None,
            "outcomeOpponent": None,
        }
    evidence = context["evidence"]
    actual_team = outcome_row.get("team")
    actual_opponent = outcome_row.get("opponent")
    opportunity = context["opportunity"]
    if actual_team is None and actual_opponent is None:
        return {
            "status": "outcome_identity_unavailable",
            "identityMatch": None,
            "outOfUniverse": False,
            "diagnosticOnly": False,
            "approximationLabels": [],
            "outcomeTeam": actual_team,
            "outcomeOpponent": actual_opponent,
        }
    canonical_actual_team = (
        replay_origin.resolve_team_id(evidence, actual_team)
        if actual_team is not None else None)
    canonical_actual_opponent = (
        replay_origin.resolve_team_id(evidence, actual_opponent)
        if actual_opponent is not None else None)
    team_matches = (
        canonical_actual_team is None
        or str(canonical_actual_team) == str(context["team"]))
    opponent_matches = (
        canonical_actual_opponent is None
        or str(canonical_actual_opponent) == str(context["opponent"]))
    matches = bool(team_matches and opponent_matches)
    labels = [] if matches else [OUTCOME_IDENTITY_OUT_OF_UNIVERSE]
    return {
        "status": "matched" if matches else "out_of_universe",
        "identityMatch": matches,
        "outOfUniverse": not matches,
        "diagnosticOnly": not matches,
        "approximationLabels": labels,
        "outcomeTeam": actual_team,
        "outcomeOpponent": actual_opponent,
        "canonicalOutcomeTeam": canonical_actual_team,
        "canonicalOutcomeOpponent": canonical_actual_opponent,
        "forecastIdentityUnchanged": True,
    }


def _classify_legacy_label(outcome_row, *, scoring, fit_information_cutoff,
                           context):
    """Attach an outcome label independently of pregame identity (C10a seam)."""
    from . import grading_evidence
    if outcome_row is None:
        return {
            "labelStatus": "pending",
            "labelEligibility": "pending_missing_final",
            "labelAuthority": "diagnostic_only",
            "diagnosticOnly": True,
            "labelAvailableAt": None,
            "labelRevisionId": None,
            "labelRevisionHash": None,
            "labelRevisionSource": "missing_outcome",
            "labelValue": None,
            "approximationLabels": [],
            "targetLabel": None,
        }
    known_from = _known_from_of(outcome_row)
    label_available_at = (_canonical_iso(known_from)
                          if known_from is not None else None)
    revision_hash = _body_digest(outcome_row)
    revision_id = "appearances:" + revision_hash
    try:
        classification = grading_evidence.classify(
            outcome_row, scoring_weights=scoring,
            source=outcome_row.get("statusSource")
            or outcome_row.get("boxSource") or "appearance")
    except Exception as error:
        classification = {
            "resultState": "unknown_incomplete",
            "scoring": {},
            "grade": {"availability": "unavailable_scoring_evidence"},
            "reasons": [f"CLASSIFIER_ERROR:{type(error).__name__}: {error}"],
        }
    summary = grading_evidence.evidence_summary(classification)
    result_state = summary.get("resultState")
    scoring_status = summary.get("scoringEvidenceStatus")
    authoritative_played = bool(
        result_state == "verified_played"
        and scoring_status == "verified_complete"
        and summary.get("gradeAvailability") == "authoritative"
        and summary.get("authoritativeFpts") is not None)
    provisional_played = bool(
        result_state == "verified_played"
        and scoring_status == "provisional_unverified_discipline")
    labels = []
    if result_state == "verified_dnp":
        status = "excluded_nonappearance"
        eligibility = "excluded_nonappearance"
        authority = "excluded"
        diagnostic_only = False
        value = None
    elif authoritative_played or provisional_played:
        if provisional_played:
            status = "provisional"
            eligibility = "provisional_diagnostic"
            authority = "provisional_diagnostic"
            diagnostic_only = True
            value = summary.get("provisionalFpts")
            labels.append("PROVISIONAL_UNVERIFIED_DISCIPLINE")
        elif known_from is None:
            status = "legacy_diagnostic"
            eligibility = "legacy_diagnostic"
            authority = "diagnostic_only"
            diagnostic_only = True
            value = summary.get("authoritativeFpts")
            labels.append("LEGACY_BLANK_AVAILABILITY_DIAGNOSTIC_ONLY")
        else:
            status = "authoritative"
            eligibility = "authoritative"
            authority = "authoritative"
            diagnostic_only = False
            value = summary.get("authoritativeFpts")
    elif result_state == "corrupt_contradictory":
        status = "unavailable"
        eligibility = "unavailable_corrupt"
        authority = "unavailable"
        diagnostic_only = True
        value = None
        labels.append("CORRUPT_CONTRADICTORY_OUTCOME")
    else:
        status = "pending"
        eligibility = (
            "pending_final_completion"
            if result_state == "missing_final"
            else "pending_unknown_incomplete")
        authority = "pending"
        diagnostic_only = True
        value = None
        labels.append("OUTCOME_PENDING_OR_UNAVAILABLE")
    if fit_information_cutoff is not None:
        cutoff_dt = _parse_optional_ts(fit_information_cutoff)
        try:
            resolved_cutoff = replay_origin.resolve_cutoff(
                fit_information_cutoff, label="fit_information_cutoff")
            boundary_dt = _parse_optional_ts(
                resolved_cutoff.get("latestAllowedInputAvailability"))
            if boundary_dt is not None:
                cutoff_dt = boundary_dt
        except Exception:
            pass
        if cutoff_dt is not None and known_from is not None \
                and known_from > cutoff_dt:
            status = "unavailable"
            eligibility = "future_after_fit_cutoff"
            authority = "unavailable"
            diagnostic_only = True
            value = None
            labels.append("LABEL_KNOWN_AFTER_FIT_CUTOFF")
    label = {
        "caseId": context["provenance"].get("opportunity", {}).get("caseId"),
        "gameId": context["gameId"],
        "playerId": context["playerId"],
        "targetDate": context["targetDate"],
        "predictionOrigin": context["origin"],
        "fitInformationCutoff": fit_information_cutoff,
        "scoringVersion": context["scoringVersion"],
        "modelVersion": context["provenance"].get(
            "modelVersion", replay_origin.VERSION),
        "labelAvailableAt": label_available_at,
        "labelKnownUntil": (
            _canonical_iso(_known_until_of(outcome_row))
            if _known_until_of(outcome_row) is not None else None),
        "labelRevisionId": revision_id,
        "labelRevisionHash": revision_hash,
        "labelRevisionSource": "appearances",
        "labelStatus": status,
        "labelEligibility": eligibility,
        "labelAuthority": authority,
        "diagnosticOnly": bool(diagnostic_only),
        "labelValue": value,
        "authoritativeFpts": summary.get("authoritativeFpts"),
        "provisionalFpts": summary.get("provisionalFpts"),
        "computedFpts": summary.get("computedFpts"),
        "resultState": result_state,
        "gradeAvailability": summary.get("gradeAvailability"),
        "gradeStatus": summary.get("gradeStatus"),
        "scoringEvidenceStatus": scoring_status,
        "scoringReason": summary.get("scoringReason"),
        "reasons": list(summary.get("reasons") or []),
        "evidenceKey": summary.get("evidenceKey"),
        "evidenceFingerprint": summary.get("evidenceFingerprint"),
        "evidence": summary,
        "approximationLabels": list(dict.fromkeys(labels)),
    }
    return label


# ---------------------------------------------------------------------------
# Origin replay and fit


def _empty_origin_report(*, cutoff_value, scoring_version_value,
                         model_version_value):
    counts = Counter({
        "candidateOpportunities": 0,
        "possibleDates": 0,
        "selectedCandidates": 0,
        "inputEligibleCandidates": 0,
        "priorInsufficient": 0,
        "profileUnavailable": 0,
        "opportunityErrors": 0,
        "authoritative": 0,
        "legacy_diagnostic": 0,
        "provisional": 0,
        "pending": 0,
        "excluded_nonappearance": 0,
        "unavailable": 0,
        "authoritativeCases": 0,
        "legacyDiagnosticCases": 0,
        "provisionalCases": 0,
        "casesReturned": 0,
    })
    report = {
        "contractVersion": ORIGIN_CONTEXT_VERSION,
        "originOpportunityVersion": ORIGIN_OPPORTUNITY_VERSION,
        "cases": [],
        "authoritativeCases": [],
        "legacyDiagnosticCases": [],
        "provisionalCases": [],
        "provisionalLabels": [],
        "pendingLabels": [],
        "excludedLabels": [],
        "unavailableLabels": [],
        "counts": counts,
        "labelCounts": counts,
        "labelStatusCounts": Counter({
            "authoritative": 0,
            "provisional": 0,
            "legacy_diagnostic": 0,
            "pending": 0,
            "excluded_nonappearance": 0,
            "unavailable": 0,
        }),
        "labelEligibilityCounts": Counter(),
        "sourceCounts": {
            "opportunitySourceCounts": Counter(),
            "opportunityApproximationLabels": Counter(),
            "scoringSourceCounts": Counter(),
            "injuryModeCounts": Counter(),
            "scheduleStatusCounts": Counter(),
            "outcomeAttachmentCounts": Counter(),
            "roleEventResolutionCounts": Counter(),
        },
        "originEvidenceCounts": {},
        "fitInformationCutoff": {
            "value": cutoff_value,
            "authoritativeCutoff": cutoff_value is not None,
        },
        "scoringVersion": scoring_version_value,
        "modelVersion": model_version_value,
        "provenance": {
            "contractVersion": ORIGIN_CONTEXT_VERSION,
            "producer": "calibration_origin.replay_cases_origin",
            "mode": "origin_known_pregame_opportunities",
            "originEvidenceAuthoritative": False,
            "legacyDiagnosticFallback": False,
            "diagnosticActualTargetMatching": False,
            "noOutcomeIdentityInForecast": True,
        },
    }
    return report


def _bump_origin_counts(report, label, opportunity):
    counts = report["counts"]
    status = label.get("labelStatus") or "unavailable"
    counts[status] = counts.get(status, 0) + 1
    label_counts = report["labelStatusCounts"]
    label_counts[status] = label_counts.get(status, 0) + 1
    eligibility = label.get("labelEligibility") or "unknown"
    elig_counts = report["labelEligibilityCounts"]
    elig_counts[eligibility] = elig_counts.get(eligibility, 0) + 1
    source_counts = report["sourceCounts"]
    opp_source = str(opportunity.get("opportunitySource") or "unknown")
    source_counts["opportunitySourceCounts"][opp_source] += 1
    if opportunity.get("fixedPregame"):
        counts["opportunityFixedPregameCount"] = (
            counts.get("opportunityFixedPregameCount", 0) + 1)
        source_counts["opportunityFixedPregameCount"] = (
            source_counts.get("opportunityFixedPregameCount", 0) + 1)
    if opportunity.get("diagnosticOnly"):
        counts["opportunityDiagnosticOnlyCount"] = (
            counts.get("opportunityDiagnosticOnlyCount", 0) + 1)
        source_counts["opportunityDiagnosticOnlyCount"] = (
            source_counts.get("opportunityDiagnosticOnlyCount", 0) + 1)
    if opportunity.get("authoritative"):
        counts["opportunityAuthoritativeCount"] = (
            counts.get("opportunityAuthoritativeCount", 0) + 1)
        source_counts["opportunityAuthoritativeCount"] = (
            source_counts.get("opportunityAuthoritativeCount", 0) + 1)
    for label_value in (opportunity.get("approximationLabels") or ()):
        source_counts["opportunityApproximationLabels"][
            str(label_value)] += 1


def replay_cases_origin_report(
        *, index=None, histories=None, team_history=None, scoring=None,
        through=None, max_cases=720, focus=None, count_stats=None,
        origin=None, production=True, block_days=30, role_events=None,
        pace_by_game=None, model_cache=None,
        fit_information_cutoff=None, fit_cutoff_source=None,
        label_source=None, completion_check=None, opportunities=None,
        opportunity_report=None, opportunity_diagnostics=None,
        target_dates=None, start=None, end=None, origins=None,
        min_prior_games=14, model_version=None, league=None, season=None,
        roster=None, fallback_weights=None,
        fallback_scoring_provenance=None, allow_legacy_diagnostic=True,
        include_legacy_diagnostic=True, outcome_rows=None,
        include_provisional_cases=False, diagnostics=None,
        scoring_provenance=None, label_hook=None):
    """Generate released-compatible calibration cases from origin contexts.

    Returns the full report dictionary.  Pregame candidate membership and
    prediction inputs are built exclusively from origin-known evidence; the
    outcome row is attached afterwards for label/actual values and count-trial
    evaluation only.  With no index (or when authoritative opportunities are
    absent) an explicitly labelled legacy outcome-row diagnostic fallback is
    used when allowed.
    """
    model_version_value = model_version or replay_origin.VERSION
    try:
        score_version_value = (
            replay_origin.scoring_version(scoring) if scoring else None)
    except Exception:
        score_version_value = None
    cutoff_value = (fit_information_cutoff if fit_information_cutoff is not None
                    else None)
    report = _empty_origin_report(
        cutoff_value=cutoff_value,
        scoring_version_value=score_version_value,
        model_version_value=model_version_value)
    if diagnostics is not None:
        diagnostics.clear()
    producer = None
    if index is not None:
        producer_fallback_weights = (
            fallback_weights if fallback_weights is not None else scoring)
        producer = OriginContextProducer(
            index, model_version=model_version_value, league=league,
            season=season, roster=roster,
            scoring_weights=None, scoring_provenance=scoring_provenance,
            fallback_weights=producer_fallback_weights,
            fallback_scoring_provenance=(
                fallback_scoring_provenance
                or ("caller_supplied_fit_scoring_fallback"
                    if producer_fallback_weights else None)),
            production=production, block_days=block_days,
            min_prior_games=min_prior_games, through=through,
            model_cache=model_cache)
        if opportunity_report is None and opportunities is None:
            try:
                opportunity_report = producer.build_opportunities(
                    target_dates, start=start, end=end, through=through,
                    origins=origins)
            except ValueError as error:
                opportunity_report = {
                    "contractVersion": ORIGIN_OPPORTUNITY_VERSION,
                    "opportunities": [], "diagnosticCandidates": [],
                    "opportunityErrors": {},
                    "origins": [],
                    "coverage": {
                        "targetDateCount": 0,
                        "candidateOpportunities": 0,
                        "opportunityErrors": {},
                        "error": str(error),
                    },
                    "opportunitySetDigest": _opportunity_set_digest([]),
                    "diagnosticCandidateSetDigest": _opportunity_set_digest([]),
                    "provenance": {"error": str(error)},
                }
        if opportunities is None:
            opportunities = list(
                (opportunity_report or {}).get("opportunities") or [])
        else:
            opportunities = [dict(item) for item in opportunities]
            if opportunity_report is None:
                opportunity_report = {
                    "contractVersion": ORIGIN_OPPORTUNITY_VERSION,
                    "opportunities": opportunities,
                    "diagnosticCandidates": [],
                    "opportunityErrors": {},
                    "origins": [],
                    "coverage": {
                        "targetDateCount": len({
                            str(item.get("targetDate"))[:10]
                            for item in opportunities}),
                        "candidateOpportunities": len(opportunities),
                        "opportunityErrors": {},
                    },
                    "opportunitySetDigest": _opportunity_set_digest(
                        opportunities),
                    "diagnosticCandidateSetDigest": _opportunity_set_digest(
                        []),
                    "provenance": {
                        "source": "caller_supplied_opportunities",
                    },
                }
    else:
        opportunities = list(opportunities or [])
        if opportunities and opportunity_report is None:
            opportunity_report = {
                "contractVersion": ORIGIN_OPPORTUNITY_VERSION,
                "opportunities": opportunities,
                "diagnosticCandidates": [],
                "opportunityErrors": {},
                "origins": [],
                "coverage": {
                    "targetDateCount": len({
                        str(item.get("targetDate"))[:10]
                        for item in opportunities
                        if isinstance(item, dict)}),
                    "candidateOpportunities": len(opportunities),
                    "opportunityErrors": {},
                },
                "opportunitySetDigest": _opportunity_set_digest(
                    opportunities),
                "diagnosticCandidateSetDigest": _opportunity_set_digest([]),
                "provenance": {
                    "source": "caller_supplied_opportunities",
                },
            }
    # Window/focus filtering.
    if through is not None and opportunities:
        through_day = _date_text(through)
        oldest_day = (
            date.fromisoformat(through_day)
            - timedelta(days=RETROSPECTIVE_WINDOW_DAYS)).isoformat()
        opportunities = [
            item for item in opportunities
            if oldest_day <= str(item.get("targetDate", ""))[:10] <= through_day]
    if focus:
        focus_set = {str(pid) for pid in focus}
        opportunities = [
            item for item in opportunities
            if str(item.get("playerId")) in focus_set]
    # Validate caller-supplied opportunities per the C10a contract.
    opportunity_errors = Counter()
    valid_opportunities = []
    for item in opportunities:
        if not isinstance(item, dict):
            opportunity_errors["INVALID_OPPORTUNITY"] += 1
            continue
        origin_raw = item.get("predictionOrigin") or origin
        if origin_raw is None and item.get("targetDate"):
            origin_raw = replay_origin.origin_for_day(item["targetDate"])
        origin_dt = _parse_optional_ts(origin_raw)
        if origin_dt is None:
            opportunity_errors[OPPORTUNITY_ERROR_INVALID_ORIGIN] += 1
            continue
        tipoff_raw = item.get("tipoff")
        if tipoff_raw not in (None, ""):
            tipoff_dt = _parse_optional_ts(tipoff_raw)
            if tipoff_dt is None:
                opportunity_errors[OPPORTUNITY_ERROR_INVALID_TIPOFF] += 1
                continue
            if origin_dt >= tipoff_dt:
                opportunity_errors[OPPORTUNITY_ERROR_ORIGIN_NOT_BEFORE_TIPOFF] += 1
                continue
        normalized = dict(item)
        normalized["predictionOrigin"] = origin_dt.isoformat()
        if not normalized.get("caseId"):
            normalized["caseId"] = replay_origin.case_id(
                normalized["predictionOrigin"],
                normalized.get("targetDate"), normalized.get("playerId"),
                normalized.get("gameId"))
        valid_opportunities.append(normalized)
    opportunities = valid_opportunities
    report["counts"]["opportunityErrors"] += sum(opportunity_errors.values())
    report["sourceCounts"]["opportunityErrors"] = dict(opportunity_errors)
    if isinstance(histories, dict):
        report["sourceCounts"]["rows"] = sum(
            len(rows or ()) for rows in histories.values())
    report["opportunityReport"] = (
        {key: copy.deepcopy(value)
         for key, value in (opportunity_report or {}).items()
         if key not in {"opportunities", "diagnosticCandidates"}}
        if opportunity_report is not None else None)
    # Legacy diagnostic fallback when no authoritative opportunities exist.
    legacy_fallback = False
    legacy_diagnostic_opportunities = []
    if not opportunities and allow_legacy_diagnostic:
        legacy_diagnostic_opportunities = (
            build_legacy_diagnostic_opportunities(
                histories, min_prior_games=min_prior_games,
                origin=origin, through=through, focus=focus))
        if legacy_diagnostic_opportunities:
            legacy_fallback = True
            opportunities = legacy_diagnostic_opportunities
    report["provenance"]["legacyDiagnosticFallback"] = bool(legacy_fallback)
    report["provenance"]["opportunityReport"] = {
        "contractVersion": (opportunity_report or {}).get(
            "contractVersion"),
        "opportunitySetDigest": (opportunity_report or {}).get(
            "opportunitySetDigest"),
        "coverage": copy.deepcopy(
            (opportunity_report or {}).get("coverage") or {}),
        "provenance": copy.deepcopy(
            (opportunity_report or {}).get("provenance") or {}),
    }
    possible = defaultdict(list)
    for item in opportunities:
        day = str(item.get("targetDate", ""))[:10]
        if not day:
            continue
        seed = _seed_for(
            str(item.get("playerId")) + ":" + str(item.get("gameId")))
        possible[day].append({
            "seed": seed,
            "opportunity": item,
            "pid": str(item.get("playerId")),
            "game": str(item.get("gameId")),
            "target_day": day,
        })
    report["counts"]["candidateOpportunities"] = sum(
        len(items) for items in possible.values())
    report["counts"]["possibleDates"] = len(possible)
    per_day = max(2, int(max_cases) // len(possible)) if possible else 0
    ordered_days = sorted(possible)
    selected = [
        entry for day in ordered_days
        for entry in sorted(possible[day],
                            key=lambda item: item["seed"])[:per_day]
    ]
    report["counts"]["selectedCandidates"] = len(selected)
    report["provenance"]["selection"] = {
        "candidateOpportunities": report["counts"]["candidateOpportunities"],
        "possibleDates": len(possible),
        "perDayCap": per_day,
        "selectedCandidates": len(selected),
        "maxCases": int(max_cases),
        "minPriorGames": int(min_prior_games),
    }
    outcome_index = _build_outcome_index(
        producer.index if producer is not None else None,
        histories=histories, outcome_rows=outcome_rows,
        fit_cutoff=cutoff_value)
    for entry in selected:
        opportunity = entry["opportunity"]
        if producer is None:
            # Caller-supplied opportunities without an EvidenceIndex: use the
            # historical in-memory context path with fixed pregame identity.
            result = _in_memory_fixed_opportunity_context(
                opportunity, histories=histories, team_history=team_history,
                scoring=scoring, role_events=role_events,
                pace_by_game=pace_by_game, production=production,
                min_prior_games=min_prior_games,
                block_days=block_days, origin=origin,
                model_version=model_version_value)
        else:
            try:
                result = producer.build_case_context(
                    opportunity, production=production,
                    count_stats=count_stats)
            except Exception as error:
                report["counts"]["profileUnavailable"] += 1
                report["provenance"].setdefault(
                    "contextErrors", []).append({
                        "caseId": opportunity.get("caseId"),
                        "error": f"{type(error).__name__}: {error}"})
                continue
        if result is None:
            report["counts"]["priorInsufficient"] += 1
            continue
        if len(result["playedPriorRows"]) < int(min_prior_games):
            report["counts"]["priorInsufficient"] += 1
            continue
        report["counts"]["inputEligibleCandidates"] += 1
        if result.get("profile") is None:
            report["counts"]["profileUnavailable"] += 1
            continue
        if result.get("base") is None or not result["scoring"]:
            report["counts"]["profileUnavailable"] += 1
            continue
        pid = str(opportunity.get("playerId"))
        gid = str(opportunity.get("gameId"))
        outcome_row = None
        outcome_key = (str(opportunity.get("gameId")),
                       str(opportunity.get("playerId")))
        candidate = outcome_index.get(outcome_key)
        if candidate is not None:
            target_day = str(opportunity.get("targetDate", ""))[:10]
            row_day = str(candidate.get("date", ""))[:10]
            if not row_day or row_day == target_day:
                outcome_row = candidate
        identity_attachment = _outcome_identity_attachment(
            result, outcome_row)
        if callable(label_hook):
            try:
                hooked = label_hook(
                    opportunity=opportunity, context=result,
                    outcome_row=outcome_row,
                    fit_information_cutoff=cutoff_value,
                    scoring=result["scoring"])
            except Exception as error:
                hooked = None
                report["provenance"].setdefault(
                    "labelHookErrors", []).append({
                        "caseId": opportunity.get("caseId"),
                        "error": f"{type(error).__name__}: {error}"})
            if isinstance(hooked, dict):
                label = copy.deepcopy(hooked)
                label.setdefault("labelStatus", "unavailable")
                label.setdefault("labelEligibility", "unknown")
                label.setdefault("labelAuthority", "unavailable")
                label.setdefault("diagnosticOnly", True)
            else:
                label = _classify_legacy_label(
                    outcome_row, scoring=result["scoring"],
                    fit_information_cutoff=cutoff_value, context=result)
        else:
            label = _classify_legacy_label(
                outcome_row, scoring=result["scoring"],
                fit_information_cutoff=cutoff_value, context=result)
        label.setdefault("approximationLabels", [])
        label["approximationLabels"] = list(dict.fromkeys(
            list(label.get("approximationLabels") or [])
            + list(identity_attachment.get("approximationLabels") or [])))
        if (not opportunity.get("authoritative")
                or not opportunity.get("fixedPregame")
                or opportunity.get("diagnosticOnly")):
            # Actual-matched or otherwise non-authoritative opportunities can
            # never become independent authoritative calibration evidence.
            if label.get("labelStatus") == "authoritative":
                label["labelStatus"] = "legacy_diagnostic"
                label["labelEligibility"] = "legacy_opportunity_diagnostic"
                label["labelAuthority"] = "diagnostic_only"
                label["diagnosticOnly"] = True
                label["approximationLabels"] = list(dict.fromkeys(
                    list(label.get("approximationLabels") or [])
                    + [LEGACY_OPPORTUNITY_APPROXIMATION]))
        if identity_attachment.get("outOfUniverse"):
            # Actual identity disagrees with the fixed origin opportunity:
            # keep the pregame prediction identical but never treat the
            # mismatched outcome as authoritative calibration authority.
            if label.get("labelStatus") == "authoritative":
                label["labelStatus"] = "legacy_diagnostic"
                label["labelEligibility"] = "out_of_universe_diagnostic"
                label["labelAuthority"] = "diagnostic_only"
                label["diagnosticOnly"] = True
        if identity_attachment.get("status") == "missing_outcome":
            label["labelStatus"] = "pending"
            label["labelEligibility"] = "pending_missing_final"
            label["labelAuthority"] = "pending"
            label["diagnosticOnly"] = True
            label["labelValue"] = None
        if label.get("labelStatus") == "provisional":
            report["provisionalLabels"].append(label)
        elif label.get("labelStatus") == "pending":
            report["pendingLabels"].append(label)
        elif label.get("labelStatus") == "excluded_nonappearance":
            report["excludedLabels"].append(label)
        elif label.get("labelStatus") == "unavailable":
            report["unavailableLabels"].append(label)
        _bump_origin_counts(report, label, opportunity)
        status = label.get("labelStatus")
        if status in {"pending", "excluded_nonappearance", "unavailable"}:
            continue
        if status == "provisional" and not include_provisional_cases:
            continue
        actual_value = label.get("labelValue")
        if actual_value is None or not math.isfinite(float(actual_value)):
            report["unavailableLabels"].append(label)
            continue
        # Count trial evaluation uses the actual outcome counts only for
        # metric computation; it never feeds prediction context.
        trials = {}
        profile = result["profile"]
        if (count_stats is None
                and result["injuryForecastBasis"] == "assumes_playing"
                and (available := profile.get("countParameters"))):
            from . import model as model_features
            from . import calibration as calibration_module
            baseline_lines = model_features.samples(
                profile, result["seed"], producer.draws if producer else 96,
                mode="quarter", count_stats=(),
                closing_probability=result["closingProbability"])
            trial_lines = model_features.samples(
                profile, result["seed"], producer.draws if producer else 96,
                mode="quarter", count_stats=available,
                closing_probability=result["closingProbability"])
            for stat in available:
                actual_count = (
                    outcome_row.get(stat, 0)
                    if isinstance(outcome_row, dict) else 0)
                trials[stat] = [
                    calibration_module.count_quality(lines, stat, actual_count)
                    for lines in (baseline_lines, trial_lines)]
        provenance = dict(result["provenance"])
        if isinstance(result.get("scoringProvenance"), dict):
            provenance["scoringProvenance"] = {
                key: result["scoringProvenance"].get(key)
                for key in (
                    "source", "strictPointInTime", "leagueId", "season",
                    "rosterId", "scoringVersion", "scoringWeightsSha256",
                    "snapshotDigest", "snapshotIssuedAt",
                    "seasonProvisional", "seasonBasis",
                    "configurationClass", "scoringMode")}
        provenance.update({
            "origin": result["origin"],
            "predictionOrigin": result["origin"],
            "knownDateBound": result["provenance"].get("knownDateBound"),
            "productionEquivalent": bool(
                producer.production if producer is not None
                else production),
            "roleContextApplied": bool(
                result.get("roleContext") is not None),
            "matchupContextApplied": bool(
                result.get("matchup") is not None),
            "closingProbabilityApplied": bool(
                result.get("closingProbability") is not None
                and isinstance(profile, dict)
                and profile.get("closingModel", {}).get("available")),
            "closingProbability": result.get("closingProbability"),
            "calibrationConfig": {
                "source": "uncalibrated_during_fit",
                "matchupEnabledInFit": bool(result.get("matchup") is not None),
            },
            "caseId": opportunity.get("caseId") or replay_origin.case_id(
                result["origin"], result["targetDate"], pid, gid),
            "gameId": gid,
            "playerId": pid,
            "targetDate": result["targetDate"],
            "team": result.get("team"),
            "opponent": result.get("opponent"),
            "home": result.get("home"),
            "away": result.get("away"),
            "scoringVersion": result.get("scoringVersion"),
            "modelVersion": model_version_value,
            "fitInformationCutoff": cutoff_value,
            "fitInformationCutoffSource": fit_cutoff_source,
            "evidenceScope": {
                "contractVersion": getattr(
                    replay_origin, "SNAPSHOT_SCOPE_CONTRACT_VERSION",
                    "c24-league-season-scope-1"),
                "requestedLeague": (
                    str(league) if league is not None else None),
                "requestedSeason": (
                    str(season) if season is not None else None),
                "requestedRoster": (
                    str(roster) if roster is not None else None),
                "scoringSource": (
                    result["scoringProvenance"].get("source")
                    if isinstance(result.get("scoringProvenance"), dict)
                    else None),
                "scoringStrictPointInTime": bool(
                    result["scoringProvenance"].get("strictPointInTime")
                    if isinstance(result.get("scoringProvenance"), dict)
                    else False),
                "scoringWeightsSha256": (
                    result["scoringProvenance"].get("scoringWeightsSha256")
                    if isinstance(result.get("scoringProvenance"), dict)
                    else None),
                "scoringSnapshotDigest": (
                    result["scoringProvenance"].get("snapshotDigest")
                    if isinstance(result.get("scoringProvenance"), dict)
                    else None),
                "requestedScoringSource": (
                    scoring_provenance.get("source")
                    if isinstance(scoring_provenance, dict) else
                    (str(scoring_provenance)
                     if scoring_provenance is not None else None)),
            },
            "labelAvailableAt": label.get("labelAvailableAt"),
            "labelRevisionId": label.get("labelRevisionId"),
            "labelRevisionHash": label.get("labelRevisionHash"),
            "labelStatus": status,
            "labelEligibility": label.get("labelEligibility"),
            "labelAuthority": label.get("labelAuthority"),
            "seed": result["seed"],
            "targetLabel": label,
            "opportunity": copy.deepcopy(provenance.get("opportunity")),
            "outcomeAttachment": dict(identity_attachment, **{
                "usedForPrediction": False,
                "usedForLabelActual": True,
            }),
            "diagnosticActualTargetMatched": bool(
                identity_attachment.get("status") == "matched"
                and opportunity.get("opportunitySource")
                == LEGACY_OPPORTUNITY_SOURCE),
            "approximationLabels": list(dict.fromkeys(
                list(label.get("approximationLabels") or [])
                + list(opportunity.get("approximationLabels") or [])
                + list((result.get("provenance") or {}).get(
                    "opportunityApproximationLabels") or []))),
        })
        source_counts = report["sourceCounts"]
        source_counts["outcomeAttachmentCounts"][
            str(identity_attachment.get("status"))] += 1
        source_counts["scoringSourceCounts"][
            str(result["scoringProvenance"].get("source"))] += 1
        source_counts["injuryModeCounts"][
            str(result["injuryProvenance"].get("mode"))] += 1
        source_counts["roleEventResolutionCounts"][
            str(result["roleEventProvenance"].get("resolutionMode"))] += 1
        evidence_cov = (result.get("provenance") or {}).get("coverage") or {}
        source_counts["revisionRowsSelected"] = (
            source_counts.get("revisionRowsSelected", 0)
            + int(evidence_cov.get("revisionRowsSelected") or 0))
        source_counts["legacyBlankKnownFromRows"] = (
            source_counts.get("legacyBlankKnownFromRows", 0)
            + int(evidence_cov.get("legacyBlankRowsSelected") or 0))
        source_counts["missingOlderRevisionsCases"] = (
            source_counts.get("missingOlderRevisionsCases", 0)
            + (1 if evidence_cov.get("missingOlderRevisions") else 0))
        case = None
        try:
            from . import calibration as calibration_module
            case_kwargs = {
                "day": result["targetDate"],
                "pid": pid,
                "game": gid,
                "actual": float(actual_value),
                "base": np.asarray(result["base"], dtype=float),
                "matchup": (None if result.get("matchupValues") is None
                            else np.asarray(result["matchupValues"],
                                            dtype=float)),
                "empirical": np.asarray(result["empirical"], dtype=float),
                "pit_jitter": float(
                    np.random.default_rng(result["seed"]).random()),
                "count_trials": trials,
                "provenance": provenance,
            }
            # C10a's Case accepts an optional label field; baseline does not.
            try:
                case = calibration_module.Case(**case_kwargs, label=label)
            except TypeError:
                case = calibration_module.Case(**case_kwargs)
        except Exception as error:
            report["provenance"].setdefault(
                "caseConstructionErrors", []).append({
                    "caseId": opportunity.get("caseId"),
                    "error": f"{type(error).__name__}: {error}"})
            continue
        if status == "authoritative":
            report["authoritativeCases"].append(case)
            report["counts"]["authoritativeCases"] += 1
            report["cases"].append(case)
            report["counts"]["casesReturned"] += 1
        elif status == "legacy_diagnostic":
            report["legacyDiagnosticCases"].append(case)
            report["counts"]["legacyDiagnosticCases"] += 1
            if include_legacy_diagnostic:
                report["cases"].append(case)
                report["counts"]["casesReturned"] += 1
        elif status == "provisional":
            report["provisionalCases"].append(case)
            report["counts"]["provisionalCases"] += 1
            if include_provisional_cases:
                report["cases"].append(case)
                report["counts"]["casesReturned"] += 1
    # JSON-safe counters and origin evidence summary.
    report["counts"] = {
        str(key): int(value) for key, value in report["counts"].items()}
    report["labelCounts"] = dict(report["counts"])
    report["sourceCounts"] = {
        key: (dict(value) if isinstance(value, Counter) else value)
        for key, value in report["sourceCounts"].items()}
    report["labelStatusCounts"] = dict(report["labelStatusCounts"])
    report["labelEligibilityCounts"] = dict(report["labelEligibilityCounts"])
    report["originEvidenceCounts"] = copy.deepcopy(report["sourceCounts"])
    source_counts = report["sourceCounts"]
    opportunity_source_counts = source_counts.get(
        "opportunitySourceCounts") or {}
    approximation_labels = sorted(
        (source_counts.get("opportunityApproximationLabels") or {}).keys())
    authoritative_sources = {
        str(opportunity.get("opportunitySource"))
        for opportunity in opportunities
        if opportunity.get("opportunitySource")}
    origin_evidence_authoritative = bool(
        authoritative_sources == {ORIGIN_OPPORTUNITY_SOURCE}
        and counts_are_zero(report["counts"], "opportunityDiagnosticOnlyCount")
        and not approximation_labels
        and report["counts"].get("opportunityFixedPregameCount", 0) > 0
        and not legacy_fallback)
    report["provenance"].update({
        "originEvidenceAuthoritative": origin_evidence_authoritative,
        "originEvidenceCounts": copy.deepcopy(opportunity_source_counts),
        "originApproximationLabels": approximation_labels,
        "opportunitySourceCounts": opportunity_source_counts,
        "requestedScoringProvenance": _safe_json(scoring_provenance),
        "schemaVersion": ORIGIN_OPPORTUNITY_VERSION,
        "missingOlderRevisions": bool(
            source_counts.get("missingOlderRevisionsCases", 0) > 0),
        "diagnosticActualTargetMatching": bool(
            opportunity_source_counts.get(LEGACY_OPPORTUNITY_SOURCE, 0) > 0),
        "outcomeAttachmentCounts": copy.deepcopy(
            source_counts.get("outcomeAttachmentCounts") or {}),
        "revisionRowsSelected": int(
            source_counts.get("revisionRowsSelected", 0)),
        "legacyBlankKnownFromRows": int(
            source_counts.get("legacyBlankKnownFromRows", 0)),
    })
    report["provenance"]["selection"] = report["provenance"].get(
        "selection")
    report["fitMetadata"] = {
        "version": "c10a-fit-metadata-1",
        "originContextVersion": ORIGIN_CONTEXT_VERSION,
        "fitInformationCutoff": cutoff_value,
        "fitInformationCutoffSource": fit_cutoff_source,
        "scoringVersion": report.get("scoringVersion"),
        "modelVersion": model_version_value,
        "counts": dict(report["counts"]),
        "labelStatusCounts": dict(report["labelStatusCounts"]),
        "labelEligibilityCounts": dict(report["labelEligibilityCounts"]),
        "sourceCounts": copy.deepcopy(report["sourceCounts"]),
        "originEvidenceAuthoritative": origin_evidence_authoritative,
        "originEvidenceCounts": copy.deepcopy(opportunity_source_counts),
        "originApproximationLabels": approximation_labels,
        "diagnosticOnly": bool(legacy_fallback
                               or not origin_evidence_authoritative),
        "authoritativeFitEligible": bool(
            origin_evidence_authoritative
            and report["counts"].get("authoritativeCases", 0) > 0),
        "diagnosticActualTargetMatching": bool(
            source_counts.get("opportunitySourceCounts", {}).get(
                LEGACY_OPPORTUNITY_SOURCE, 0) > 0),
        "legacyDiagnosticFallback": bool(legacy_fallback),
        "missingOlderRevisions": report["provenance"][
            "missingOlderRevisions"],
    }
    if not possible:
        report["fitMetadata"]["diagnosticOnly"] = True
        report["fitMetadata"]["authoritativeFitEligible"] = False
        report["fitMetadata"]["fitStatus"] = (
            "UNAVAILABLE_NO_PREGAME_OPPORTUNITIES")
        report["provenance"]["fitMetadata"] = copy.deepcopy(
            report["fitMetadata"])
        if diagnostics is not None:
            diagnostics.update({
                "fitMetadataVersion": report["fitMetadata"]["version"],
                "originContextVersion": ORIGIN_CONTEXT_VERSION,
                "contractVersion": ORIGIN_CONTEXT_VERSION,
                "fitInformationCutoffValue": cutoff_value,
                "fitInformationCutoffSource": fit_cutoff_source,
                "fitInformationCutoffAuthoritative": bool(
                    fit_information_cutoff is not None),
                "fitInformationCutoffDateOnly": bool(
                    fit_information_cutoff is None),
                "fitStatus": "UNAVAILABLE_NO_PREGAME_OPPORTUNITIES",
                "fitResultAvailable": False,
                "authoritativeFitEligible": False,
                "diagnosticOnly": True,
                "fitCasesUsed": 0,
                "counts": dict(report["counts"]),
                "labelStatusCounts": dict(report["labelStatusCounts"]),
                "sourceCounts": copy.deepcopy(report["sourceCounts"]),
                "originEvidenceAuthoritative": False,
                "originApproximationLabels": [],
                "opportunitySourceCounts": {},
                "outcomeAttachmentCounts": {},
                "missingOlderRevisions": False,
                "diagnosticActualTargetMatching": False,
                "originCoverage": copy.deepcopy(
                    (opportunity_report or {}).get("coverage") or {}),
                "legacyDiagnosticFallback": False,
                "releasedFallbackRetained": True,
                "fitReasons": ["NO_ORIGIN_KNOWN_OPPORTUNITIES"],
            })
        return report
    report["provenance"]["fitMetadata"] = copy.deepcopy(
        report["fitMetadata"])
    if diagnostics is not None:
        diagnostics.update({
            "fitMetadataVersion": report["fitMetadata"]["version"],
            "originContextVersion": ORIGIN_CONTEXT_VERSION,
            "contractVersion": ORIGIN_CONTEXT_VERSION,
            "fitInformationCutoffValue": cutoff_value,
            "fitInformationCutoffSource": fit_cutoff_source,
            "fitInformationCutoffAuthoritative": bool(
                fit_information_cutoff is not None),
            "fitInformationCutoffDateOnly": bool(
                fit_information_cutoff is None),
            "fitStatus": (
                "fit_authoritative_labels"
                if report["fitMetadata"]["authoritativeFitEligible"]
                else "diagnostic_origin_fallback"
                if legacy_fallback else "UNAVAILABLE_ORIGIN_EVIDENCE"),
            "fitResultAvailable": False,
            "authoritativeFitEligible": report["fitMetadata"][
                "authoritativeFitEligible"],
            "diagnosticOnly": report["fitMetadata"]["diagnosticOnly"],
            "fitCasesUsed": report["counts"].get("casesReturned", 0),
            "counts": dict(report["counts"]),
            "labelStatusCounts": dict(report["labelStatusCounts"]),
            "sourceCounts": copy.deepcopy(report["sourceCounts"]),
            "originEvidenceAuthoritative": origin_evidence_authoritative,
            "originApproximationLabels": approximation_labels,
            "opportunitySourceCounts": copy.deepcopy(
                opportunity_source_counts),
            "outcomeAttachmentCounts": copy.deepcopy(
                report["provenance"]["outcomeAttachmentCounts"]),
            "missingOlderRevisions": report["provenance"][
                "missingOlderRevisions"],
            "diagnosticActualTargetMatching": report["provenance"][
                "diagnosticActualTargetMatching"],
            "originCoverage": copy.deepcopy(
                (opportunity_report or {}).get("coverage") or {}),
            "legacyDiagnosticFallback": bool(legacy_fallback),
            "releasedFallbackRetained": bool(
                not report["fitMetadata"]["authoritativeFitEligible"]),
        })
    return report


def counts_are_zero(counts, key):
    return int(counts.get(key, 0) or 0) == 0


def _in_memory_fixed_opportunity_context(
        opportunity, *, histories, team_history, scoring, role_events,
        pace_by_game, production, min_prior_games, block_days, origin,
        model_version):
    """Fixed pregame identity using caller-supplied histories (no DB index).

    Inputs are filtered by each case's origin using row availability metadata;
    legacy rows without availability stay governed by the date cutoff.  This is
    retained for bounded/in-memory callers and is labelled diagnostic unless
    the opportunity itself is a verified pregame record.
    """
    origin_iso = _canonical_iso(
        opportunity.get("predictionOrigin") or origin
        or replay_origin.origin_for_day(opportunity["targetDate"]))
    origin_dt = replay_origin.parse_timestamp(origin_iso)
    target_day_text = _date_text(opportunity["targetDate"])
    target_day = date.fromisoformat(target_day_text)
    pid = str(opportunity["playerId"])
    gid = str(opportunity["gameId"])
    all_rows = list((histories or {}).get(pid)
                    or (histories or {}).get(str(pid)) or ())
    prior_rows = []
    for row in all_rows:
        if not isinstance(row, dict):
            continue
        day = str(row.get("date", ""))[:10]
        if not day or day >= target_day_text:
            continue
        if not _row_known_at(row, origin_dt):
            continue
        prior_rows.append(dict(row))
    prior_rows.sort(key=lambda row: (
        str(row.get("date", "")), str(row.get("game", ""))))
    played_prior = [
        row for row in prior_rows if float(row.get("min", 0) or 0) > 0]
    if len(played_prior) < int(min_prior_games):
        return None
    team = str(opportunity.get("team"))
    opponent = str(opportunity.get("opponent"))
    team_rows = []
    by_team = getattr(team_history, "by_team", None)
    if by_team:
        for items in by_team.values():
            for row in items:
                day = str(row.get("date", ""))[:10]
                if day and day < target_day_text and _row_known_at(
                        row, origin_dt):
                    team_rows.append(dict(row))
    else:
        team_rows = list(getattr(team_history, "rows", []) or [])
    ctx_history = TeamHistory(team_rows)
    origin_pace = {}
    if pace_by_game:
        allowed = {(str(row.get("game")), str(row.get("team")))
                   for row in prior_rows}
        for (game, team_key), value in pace_by_game.items():
            if (str(game), str(team_key)) in allowed:
                origin_pace[(str(game), str(team_key))] = float(value)
    else:
        for row in team_rows:
            if row.get("pace") is not None:
                origin_pace[(str(row.get("game")), str(row.get("team")))] = float(
                    row["pace"])
    events_map = role_events or {}
    events = []
    raw_events = (events_map.get(pid) or events_map.get(str(pid))
                  if isinstance(events_map, dict) else [])
    for event in raw_events or ():
        if isinstance(event, dict) and _row_known_at(event, origin_dt):
            events.append(dict(event))
    role_context = None
    role_status = "ablated" if not production else "unavailable_block_prefix"
    # Fit block prefix from origin-known histories only; never from fit-time
    # pace/role maps.
    block_origin = replay_origin.origin_for_day(target_day_text)
    if production:
        oldest = replay_origin._date(
            replay_origin.known_date_bound(origin_dt, target_day,
                                           policy="strict"))
        if oldest > target_day:
            oldest = target_day
        block_origin = replay_origin.origin_for_day(oldest)
        block_dt = replay_origin.parse_timestamp(block_origin)
        prefix_histories = {}
        for pkey, rows in (histories or {}).items():
            kept = [
                dict(row) for row in rows or ()
                if isinstance(row, dict)
                and str(row.get("date", ""))[:10] < oldest.isoformat()
                and _row_known_at(row, block_dt)]
            if kept:
                prefix_histories[str(pkey)] = kept
        prefix_team_rows = [
            row for row in (team_rows or ())
            if str(row.get("date", ""))[:10] < oldest.isoformat()
            and _row_known_at(row, block_dt)]
        prefix_team_history = TeamHistory(prefix_team_rows)
        prefix_pace = {}
        if pace_by_game:
            allowed = {(str(row.get("game")), str(row.get("team")))
                       for rows in prefix_histories.values() for row in rows}
            for (game, team_key), value in pace_by_game.items():
                if (str(game), str(team_key)) in allowed:
                    prefix_pace[(str(game), str(team_key))] = float(value)
        else:
            for row in prefix_team_rows:
                if row.get("pace") is not None:
                    prefix_pace[(str(row.get("game")), str(row.get("team")))] = float(
                        row["pace"])
        from . import closing as closing_features
        from . import form as form_features
        try:
            hmm = form_features.fit_hmm(
                prefix_histories, oldest, prefix_pace)
        except Exception:
            hmm = None
        if hmm is not None:
            try:
                role_context = form_features.role_forecast_context(
                    prior_rows, {"id": pid, "team": team,
                                 "nbaTeamId": team},
                    as_of=origin_iso, hmm_params=hmm,
                    cutoff_date=target_day, target_date=target_day,
                    pace_by_game=origin_pace, events=events)
                role_status = ("applied" if role_context is not None
                               else "unavailable_no_valid_minutes")
            except Exception:
                role_context = None
    from . import model as model_features
    profile = model_features.make_profile(
        prior_rows, team, target_day,
        role_context=(role_context if role_status == "applied" else None))
    if profile is None:
        return None
    matchup_context = ctx_history.context(
        team, opponent, target_day_text)
    closing_probability = None
    if production:
        # Closing prefix fit from origin-known block rows only.
        prefix_histories = {}
        block_dt = replay_origin.parse_timestamp(block_origin)
        for pkey, rows in (histories or {}).items():
            kept = [
                dict(row) for row in rows or ()
                if isinstance(row, dict)
                and str(row.get("date", ""))[:10] < _date_text(
                    replay_origin._date(replay_origin.known_date_bound(
                        origin_dt, target_day, policy="strict")))
                and _row_known_at(row, block_dt)]
            if kept:
                prefix_histories[str(pkey)] = kept
        block_day = replay_origin._date(replay_origin.known_date_bound(
            origin_dt, target_day, policy="strict"))
        if block_day > target_day:
            block_day = target_day
        prefix_team_rows = [
            row for row in (team_rows or ())
            if str(row.get("date", ""))[:10] < block_day.isoformat()]
        try:
            from . import closing as closing_features
            closing_fit = closing_features.fit_close_model(
                prefix_histories, TeamHistory(prefix_team_rows), block_day)
        except Exception:
            closing_fit = None
        if (closing_fit is not None
                and profile.get("closingModel", {}).get("available")):
            home = opportunity.get("home") or team
            away = opportunity.get("away") or opponent
            try:
                closing_probability = (
                    closing_features.pregame_close_probability(
                        closing_fit, ctx_history, str(home), str(away),
                        target_day_text))
            except Exception:
                closing_probability = None
    seed = _seed_for(pid + ":" + gid)
    from . import model as model_features
    baseline_lines = model_features.samples(
        profile, seed, 96, mode="quarter",
        closing_probability=closing_probability)
    base = np.sort([model_features.score(draw, scoring)
                    for draw in baseline_lines])
    matchup_values = (
        np.sort([model_features.score(draw, scoring)
                 for draw in model_features.samples(
                     profile, seed, 96, mode="quarter",
                     matchup=matchup_context,
                     closing_probability=closing_probability)])
        if matchup_context is not None else None)
    empirical = np.sort([model_features.score(draw, scoring)
                         for draw in model_features.samples(
                             profile, seed, 96, mode="empirical")])
    profile_digest = _profile_source_rows_digest(
        prior_rows, target_day, team, model_version)
    provenance = {
        "contractVersion": ORIGIN_CONTEXT_VERSION,
        "producer": "calibration_origin._in_memory_fixed_opportunity_context",
        "origin": origin_iso,
        "targetDate": target_day_text,
        "playerId": pid,
        "gameId": gid,
        "opportunity": {key: copy.deepcopy(opportunity.get(key))
                        for key in (
                            "caseId", "gameId", "playerId", "targetDate",
                            "predictionOrigin", "team", "opponent", "home",
                            "away", "tipoff", "opportunitySource",
                            "opportunityEvidence", "fixedPregame",
                            "authoritative", "diagnosticOnly",
                            "approximationLabels", "week", "homeAway")},
        "opportunitySource": opportunity.get("opportunitySource"),
        "opportunityFixedPregame": bool(opportunity.get("fixedPregame")),
        "opportunityDiagnosticOnly": bool(opportunity.get("diagnosticOnly")),
        "opportunityAuthoritative": bool(opportunity.get("authoritative")),
        "opportunityApproximationLabels": list(
            opportunity.get("approximationLabels") or []),
        "originIdentity": {
            "team": team,
            "opponent": opponent,
            "home": opportunity.get("home"),
            "away": opportunity.get("away"),
            "source": "pregame_opportunity",
            "outcomeIdentityUsed": False,
        },
        "profileSourceDigest": profile_digest,
        "scoring": {"source": "caller_supplied_in_memory_scoring",
                    "strictPointInTime": False},
        "scoringVersion": (replay_origin.scoring_version(scoring)
                           if scoring else None),
        "roleContextStatus": role_status,
        "matchupContextStatus": ("applied" if matchup_context is not None
                                 else "unavailable_insufficient_games"),
        "closingStatus": ("applied" if closing_probability is not None
                          else "unavailable"),
        "closingProbability": closing_probability,
        "injuryProvenance": {
            "mode": "not_supplied_in_memory_origin_replay",
            "strictPointInTime": False,
            "authoritative": False,
            "diagnosticOnly": True,
        },
        "injuryStatus": "unknown",
        "injuryForecastBasis": "assumes_playing",
        "roleEventProvenance": {
            "resolutionMode": "in_memory_availability_filter",
            "eventsSelected": len(events),
            "strictPointInTime": True,
        },
        "blockModels": {
            "fitMode": "retrospective_block_start_prefix_fit",
            "blockOrigin": block_origin,
            "fitCutoff": (
                date.fromisoformat(target_day_text)
                - timedelta(days=1)).isoformat(),
            "exclusiveCutoff": target_day_text,
            "approximationLabels": [
                "RETROSPECTIVE_BLOCK_START_PREFIX_FIT"],
            "contractVersion": ORIGIN_CONTEXT_VERSION,
        },
        "coverage": {
            "priorRowsReceived": len(all_rows),
            "priorRowsUsed": len(prior_rows),
            "playedPriorRowsUsed": len(played_prior),
            "missingOlderRevisions": False,
            "diagnosticActualTargetMatched": bool(
                opportunity.get("opportunitySource")
                == LEGACY_OPPORTUNITY_SOURCE),
        },
    }
    return {
        "origin": origin_iso,
        "originDt": origin_dt,
        "targetDate": target_day_text,
        "targetDay": target_day,
        "playerId": pid,
        "gameId": gid,
        "opportunity": copy.deepcopy(opportunity),
        "evidence": {},
        "team": team,
        "opponent": opponent,
        "home": opportunity.get("home"),
        "away": opportunity.get("away"),
        "priorRows": prior_rows,
        "playedPriorRows": played_prior,
        "profile": profile,
        "profileError": None,
        "profileIdentity": {
            "contractVersion": "validated-profile-donors-1",
            "sourceDigest": profile_digest,
            "evaluatedRows": len(played_prior),
            "computedBy": (
                "calibration_origin._profile_source_rows_digest"),
        },
        "profileSourceDigest": profile_digest,
        "donorCoverage": (copy.deepcopy(profile.get("donorCoverage"))
                          if isinstance(profile, dict) else None),
        "teamHistory": ctx_history,
        "paceByGame": origin_pace,
        "roleEvents": events,
        "roleEventProvenance": provenance["roleEventProvenance"],
        "roleContext": role_context,
        "roleContextStatus": role_status,
        "matchup": matchup_context,
        "matchupContextStatus": provenance["matchupContextStatus"],
        "closingProbability": closing_probability,
        "closingStatus": provenance["closingStatus"],
        "scoring": scoring,
        "scoringProvenance": provenance["scoring"],
        "scoringVersion": provenance["scoringVersion"],
        "injuries": {},
        "injuryProvenance": provenance["injuryProvenance"],
        "injury": None,
        "injuryStatus": "unknown",
        "injuryForecastBasis": "assumes_playing",
        "blockModels": {"hmm": None, "rolePriors": None, "closing": None,
                        "unavailable": [], "provenance": provenance[
                            "blockModels"]},
        "seed": seed,
        "base": base,
        "matchupValues": matchup_values,
        "empirical": empirical,
        "provenance": provenance,
    }


def replay_cases_origin(*args, **kwargs):
    """C10a-style CaseList wrapper around :func:`replay_cases_origin_report`."""
    diagnostics = kwargs.get("diagnostics")
    report = replay_cases_origin_report(*args, **kwargs)
    try:
        from . import calibration as calibration_module
        case_list_class = getattr(calibration_module, "CaseList", None)
    except Exception:
        case_list_class = None
    if case_list_class is None:
        class CaseList(list):
            def __init__(self, iterable=(), **attributes):
                super().__init__(iterable)
                self.__dict__.update(attributes)
        case_list_class = CaseList
    return case_list_class(
        report["cases"],
        report=report,
        authoritativeCases=report["authoritativeCases"],
        legacyDiagnosticCases=report["legacyDiagnosticCases"],
        provisionalCases=report["provisionalCases"],
        provisionalLabels=report["provisionalLabels"],
        pendingLabels=report["pendingLabels"],
        excludedLabels=report["excludedLabels"],
        unavailableLabels=report["unavailableLabels"],
        counts=report["counts"],
        labelCounts=report["labelCounts"],
        labelStatusCounts=report["labelStatusCounts"],
        labelEligibilityCounts=report["labelEligibilityCounts"],
        sourceCounts=report["sourceCounts"],
        originEvidenceCounts=report["originEvidenceCounts"],
        fitInformationCutoff=report["fitInformationCutoff"],
        fitMetadata=report["fitMetadata"],
        provenance=report["provenance"],
    )


def _origin_evidence_scope(*, league, season, roster, scoring_provenance,
                           report_source_counts, cases):
    """Requested vs actually resolved scoring/scope provenance for origin fits.

    Caller-supplied scoring provenance is retained as requested provenance; the
    authoritative fields describe the scoring actually resolved for each
    origin case so an explicit/fallback strict claim or a foreign-scope
    snapshot cannot be reported as strict origin-snapshot certification.
    """
    from . import calibration as calibration_module
    scope = calibration_module._evidence_scope_contract(
        league, season, roster, scoring_provenance)
    requested_source = scope.get("scoringSource")
    requested_strict = scope.get("scoringStrictPointInTime")
    source_counts = Counter()
    strict_flags = set()
    weights_shas = set()
    snapshot_digests = set()
    for case in cases or ():
        provenance = getattr(case, "provenance", None)
        provenance = provenance if isinstance(provenance, dict) else {}
        scoring = provenance.get("scoringProvenance")
        if not isinstance(scoring, dict):
            scoring = provenance.get("evidenceScope")
            scoring = scoring if isinstance(scoring, dict) else {}
        source = scoring.get("source")
        if source:
            source_counts[str(source)] += 1
        if "strictPointInTime" in scoring:
            strict_flags.add(bool(scoring.get("strictPointInTime")))
        if scoring.get("scoringWeightsSha256"):
            weights_shas.add(str(scoring["scoringWeightsSha256"]))
        if scoring.get("snapshotDigest"):
            snapshot_digests.add(str(scoring["snapshotDigest"]))
    if not source_counts and isinstance(report_source_counts, dict):
        counted = report_source_counts.get("scoringSourceCounts") or {}
        if isinstance(counted, dict):
            for key, value in counted.items():
                source_counts[str(key)] += int(value or 0)
    actual_sources = dict(sorted(source_counts.items()))
    if len(actual_sources) == 1:
        actual_source = next(iter(actual_sources))
    elif actual_sources:
        actual_source = "mixed"
    else:
        actual_source = None
    scope.update({
        "scoringSource": (
            actual_source if actual_source is not None else requested_source),
        "scoringStrictPointInTime": bool(strict_flags == {True}),
        "scoringWeightsSha256": (
            next(iter(weights_shas)) if len(weights_shas) == 1
            else (None if not weights_shas else "mixed")),
        "scoringSnapshotDigest": (
            next(iter(snapshot_digests)) if len(snapshot_digests) == 1
            else (None if not snapshot_digests else "mixed")),
        "requestedScoringSource": requested_source,
        "requestedScoringStrictPointInTime": bool(requested_strict),
        "actualScoringSourceCounts": actual_sources,
        "actualScoringStrictPointInTime": {
            "any": bool(True in strict_flags),
            "all": bool(strict_flags == {True}),
        },
    })
    return scope


def fit_release_origin(
        histories=None, team_history=None, scoring=None, through=None, *,
        index=None, role_events=None, pace_by_game=None, production=True,
        opportunities=None, opportunity_report=None, target_dates=None,
        start=None, end=None, origins=None, focus=None, max_cases=720,
        count_stats=None, min_prior_games=14, block_days=30,
        model_cache=None, model_version=None, league=None, season=None,
        roster=None, fallback_weights=None, fallback_scoring_provenance=None,
        fit_information_cutoff=None, fit_cutoff=None, fit_cutoff_source=None,
        label_source=None, completion_check=None, outcome_rows=None,
        diagnostics=None, predeclaration=None, allow_diagnostic=False,
        synthetic_fixture=False, real_evidence=False,
        scoring_provenance=None, manifest_identity=None,
        allow_legacy_diagnostic=True, include_legacy_diagnostic=True,
        label_hook=None):
    """Fit the released calibration using the shared origin-context producer.

    Applies the common C12 chronological selection/freeze/single-gate policy
    to origin-known opportunities and C10a correction-aware labels.  Selection
    of count channels, the combined count arm and configuration uses only
    training+development origins; the frozen candidate/reference predictions
    are gated once on matched later release-check cases and a failed gate
    retains the documented default reference configuration.
    """
    from . import calibration as calibration_module
    model_version_value = model_version or replay_origin.VERSION
    try:
        scoring_value = (calibration_module.scoring_version(scoring)
                         if scoring is not None else None)
    except Exception:
        scoring_value = None
    raw_cutoff = (
        fit_information_cutoff if fit_information_cutoff is not None
        else fit_cutoff)
    cutoff_meta = calibration_module._normalize_fit_cutoff(
        through, raw_cutoff, fit_cutoff_source)
    authoritative_cutoff = bool(cutoff_meta["authoritativeCutoff"])
    replay_cutoff = (
        cutoff_meta["value"] if cutoff_meta.get("explicit") else None)
    effective_allow_diagnostic = bool(
        allow_diagnostic
        or (predeclaration is None and not authoritative_cutoff
            and not synthetic_fixture and not real_evidence))
    shared_model_cache = (
        model_cache if isinstance(model_cache, dict) else {})
    replay_kwargs = {
        "index": index,
        "histories": histories,
        "team_history": team_history,
        "scoring": scoring,
        "through": through,
        "max_cases": max_cases,
        "focus": focus,
        "count_stats": count_stats,
        "origin": origins if isinstance(origins, str) else None,
        "production": production,
        "block_days": block_days,
        "role_events": role_events,
        "pace_by_game": pace_by_game,
        "model_cache": shared_model_cache,
        "fit_information_cutoff": replay_cutoff,
        "fit_cutoff_source": cutoff_meta["source"],
        "label_source": label_source,
        "completion_check": completion_check,
        "opportunities": opportunities,
        "opportunity_report": opportunity_report,
        "target_dates": target_dates,
        "start": start,
        "end": end,
        "origins": origins if isinstance(origins, dict) else None,
        "min_prior_games": min_prior_games,
        "model_version": model_version_value,
        "league": league,
        "season": season,
        "roster": roster,
        "fallback_weights": fallback_weights,
        "fallback_scoring_provenance": fallback_scoring_provenance,
        "allow_legacy_diagnostic": allow_legacy_diagnostic,
        "include_legacy_diagnostic": include_legacy_diagnostic,
        "outcome_rows": outcome_rows,
        "scoring_provenance": scoring_provenance,
        "label_hook": label_hook,
    }
    report = replay_cases_origin_report(**replay_kwargs)
    report_fit_metadata = copy.deepcopy(report.get("fitMetadata") or {})
    report_provenance = copy.deepcopy(report.get("provenance") or {})
    report_counts = copy.deepcopy(report.get("counts") or {})
    report_label_status = copy.deepcopy(
        report.get("labelStatusCounts") or {})
    report_label_elig = copy.deepcopy(
        report.get("labelEligibilityCounts") or {})
    report_source_counts = copy.deepcopy(report.get("sourceCounts") or {})
    report_scoring_version = (
        report.get("scoringVersion")
        if report.get("scoringVersion") is not None else scoring_value)
    # C10a/C10b cohort surfaces: report cases plus provisional cohort for
    # excluded-cohort accounting, respecting include_legacy_diagnostic.
    raw_cases = list(report.get("cases") or [])
    seen_case_objects = {id(case) for case in raw_cases}
    for case in report.get("provisionalCases") or []:
        if id(case) not in seen_case_objects:
            raw_cases.append(case)
            seen_case_objects.add(id(case))
    if include_legacy_diagnostic:
        for case in report.get("legacyDiagnosticCases") or []:
            if id(case) not in seen_case_objects:
                raw_cases.append(case)
                seen_case_objects.add(id(case))
    prepared = calibration_module._prepare_release_selection(
        raw_cases, through=through, scoring=scoring,
        scoring_value=report_scoring_version,
        predeclaration=predeclaration,
        allow_diagnostic=effective_allow_diagnostic,
        synthetic_fixture=synthetic_fixture,
        real_evidence=real_evidence)
    allowed = prepared["allowed"]
    cohorts = prepared["cohorts"]
    pre_value = prepared["predeclaration"]
    reason = prepared["reason"]
    train = prepared["train"]
    development = prepared["development"]
    release = prepared["release"]
    opportunity_report_info = (
        report_provenance.get("opportunityReport") or {})
    origin_approx_labels = list(
        report_fit_metadata.get("originApproximationLabels") or [])
    fit_approximation_labels = list(dict.fromkeys(
        list(cutoff_meta.get("approximationLabels") or [])
        + origin_approx_labels
        + (["RETROSPECTIVE_BLOCK_START_PREFIX_FIT"]
           if production else [])
        + (["LEGACY_OUTCOME_ROW_OPPORTUNITY_DIAGNOSTIC"]
           if report_fit_metadata.get("legacyDiagnosticFallback") else [])))
    # C11/C24 consumed-state identity; binds scope, cutoff, scoring
    # provenance, caller manifest identity and the frozen origin opportunity
    # set/provenance digest.
    fit_identity = None
    try:
        opportunity_provenance = {
            "originContextVersion": ORIGIN_CONTEXT_VERSION,
            "originOpportunityVersion": ORIGIN_OPPORTUNITY_VERSION,
            "frozenPregameOpportunityDigest": opportunity_report_info.get(
                "opportunitySetDigest"),
            "opportunitySourceCounts": copy.deepcopy(
                report_provenance.get("opportunitySourceCounts") or {}),
            "originEvidenceAuthoritative": bool(
                report_fit_metadata.get("originEvidenceAuthoritative")),
            "originApproximationLabels": origin_approx_labels,
        }
        fit_identity = calibration_module.released_fit_identity(
            histories, team_history, scoring, through,
            role_events=role_events, pace_by_game=pace_by_game,
            production=production,
            fit_information_cutoff=raw_cutoff,
            fit_cutoff_source=fit_cutoff_source, label_source=label_source,
            opportunities=(
                opportunities if opportunities is not None else []),
            opportunity_provenance=opportunity_provenance,
            scope=({"league": league, "season": season, "roster": roster}
                   if (league is not None or season is not None
                       or roster is not None) else None),
            manifest_identity=manifest_identity)
    except Exception:
        fit_identity = None
    evidence_scope = _origin_evidence_scope(
        league=league, season=season, roster=roster,
        scoring_provenance=scoring_provenance,
        report_source_counts=report_source_counts, cases=allowed)
    fit_metadata = copy.deepcopy(report_fit_metadata)
    origin_coverage = copy.deepcopy(
        opportunity_report_info.get("coverage") or {})
    diagnostic_base = {
        **copy.deepcopy(fit_metadata),
        "version": fit_metadata.get(
            "version", calibration_module.FIT_METADATA_VERSION),
        "caseLabelContractVersion": (
            calibration_module.CASE_LABEL_CONTRACT_VERSION),
        "targetLabelContractVersion": (
            calibration_module.TARGET_LABEL_CONTRACT_VERSION),
        "selectionGateVersion": calibration_module.SELECTION_GATE_VERSION,
        "predeclarationVersion": (
            calibration_module.SELECTION_PRECLARATION_VERSION),
        "fitManifestVersion": calibration_module.FIT_MANIFEST_VERSION,
        "gateVersion": calibration_module.GATE_VERSION,
        "fitInformationCutoff": cutoff_meta["value"],
        "fitInformationCutoffBoundary": cutoff_meta["boundary"],
        "fitInformationCutoffSemantics": cutoff_meta["semantics"],
        "fitInformationCutoffDateOnly": bool(cutoff_meta["dateOnly"]),
        "fitInformationCutoffSource": cutoff_meta["source"],
        "latestAllowedInputAvailability": cutoff_meta[
            "latestAllowedInputAvailability"],
        "fitInformationCutoffValue": cutoff_meta["value"],
        "fitInformationCutoffAuthoritative": authoritative_cutoff,
        "through": through,
        "scoringVersion": report_scoring_version,
        "modelVersion": model_version_value,
        "labelCohorts": cohorts,
        "counts": copy.deepcopy(report_counts),
        "labelCounts": copy.deepcopy(report_counts),
        "labelStatusCounts": copy.deepcopy(report_label_status),
        "labelEligibilityCounts": copy.deepcopy(report_label_elig),
        "sourceCounts": copy.deepcopy(report_source_counts),
        "fitIdentity": fit_identity,
        "evidenceScope": evidence_scope,
        "originCoverage": origin_coverage,
        "opportunitySourceCounts": copy.deepcopy(
            report_provenance.get("opportunitySourceCounts") or {}),
        "outcomeAttachmentCounts": copy.deepcopy(
            report_provenance.get("outcomeAttachmentCounts") or {}),
        "missingOlderRevisions": bool(
            fit_metadata.get("missingOlderRevisions")),
        "diagnosticActualTargetMatching": bool(
            fit_metadata.get("diagnosticActualTargetMatching")),
        "legacyDiagnosticFallback": bool(
            fit_metadata.get("legacyDiagnosticFallback")),
        "originEvidenceAuthoritative": bool(
            fit_metadata.get("originEvidenceAuthoritative")),
        "originApproximationLabels": origin_approx_labels,
        "approximationLabels": fit_approximation_labels,
        "provisionalLabelsExcluded": len(
            report.get("provisionalLabels") or []),
        "fitResultAvailable": False,
        "releasedFallbackRetained": True,
    }

    def finish_failure(status_reason, *, failure_reason=None,
                       predeclaration_payload=None, train_cases=(),
                       development_cases=(), release_cases=()):
        authoritative_labels_used_fail = sum(
            1 for case in allowed
            if calibration_module._case_label_status(case) in (
                None, "authoritative"))
        reason_value = failure_reason or status_reason
        payload = copy.deepcopy(diagnostic_base)
        payload["fitMetadata"] = copy.deepcopy(fit_metadata)
        payload.update({
            "fitStatus": status_reason,
            "fitResultAvailable": False,
            "authoritativeFitEligible": False,
            "diagnosticOnly": True,
            "gatePassed": False,
            "gateStatus": "NOT_EVALUATED_FIT_UNAVAILABLE",
            "failedReasons": [reason_value],
            "retainedDefault": True,
            "fitCasesUsed": len(allowed),
            "authoritativeCasesUsed": (
                len(report.get("authoritativeCases") or [])
                if authoritative_cutoff else 0),
            "authoritativeFitLabelsUsed": authoritative_labels_used_fail,
            "legacyDiagnosticLabelsUsed": (
                len(allowed) - authoritative_labels_used_fail),
            "legacyDiagnosticCasesUsed": 0,
            "fitReasons": [status_reason],
            "reason": reason_value,
            "releasedFallbackRetained": True,
            "predeclaration": predeclaration_payload,
        })
        if predeclaration_payload is not None or reason_value in (
                "INSUFFICIENT_LABEL_DATE_BLOCKS",
                "INSUFFICIENT_TRAINING_SAMPLE",
                "INSUFFICIENT_DEVELOPMENT_SAMPLE",
                "INSUFFICIENT_RELEASE_CHECK_SAMPLE"):
            payload.update(calibration_module._predeclaration_diagnostics(
                predeclaration_payload, cohorts, list(train_cases),
                list(development_cases), list(release_cases),
                status_reason=reason_value))
        if diagnostics is not None:
            diagnostics.clear()
            diagnostics.update(_safe_json(payload))
        return None

    if reason is not None:
        if reason == "INSUFFICIENT_LABEL_DATE_BLOCKS":
            if not allowed:
                status_failure = (
                    "UNAVAILABLE_NO_AUTHORITATIVE_VERIFIED_LABELS"
                    if authoritative_cutoff else
                    "UNAVAILABLE_NO_RELEASED_COMPATIBLE_LABELS")
            else:
                status_failure = "UNAVAILABLE_INSUFFICIENT_LABEL_DATE_BLOCKS"
        else:
            status_failure = reason
        fit_metadata.update({
            "fitStatus": status_failure,
            "authoritativeFitEligible": False,
            "diagnosticOnly": True,
            "fitInformationCutoff": cutoff_meta["value"],
            "fitInformationCutoffBoundary": cutoff_meta["boundary"],
            "fitInformationCutoffSemantics": cutoff_meta["semantics"],
            "fitInformationCutoffDateOnly": bool(cutoff_meta["dateOnly"]),
            "fitInformationCutoffSource": cutoff_meta["source"],
            "latestAllowedInputAvailability": cutoff_meta[
                "latestAllowedInputAvailability"],
            "through": through,
            "scoringVersion": report_scoring_version,
            "modelVersion": model_version_value,
            "fitCasesUsed": len(allowed),
            "countStats": [],
            "boxScoreCountStats": [],
            "approximationLabels": fit_approximation_labels,
            "fitIdentity": fit_identity,
        })
        diagnostic_base["fitMetadata"] = copy.deepcopy(fit_metadata)
        return finish_failure(
            status_failure, failure_reason=reason,
            predeclaration_payload=pre_value,
            train_cases=train, development_cases=development,
            release_cases=release)

    def trial_provider(selected_stats):
        trial_kwargs = dict(replay_kwargs)
        trial_kwargs["count_stats"] = list(selected_stats)
        trial_report = replay_cases_origin_report(**trial_kwargs)
        trial_cases = list(trial_report.get("cases") or [])
        seen_objects = {id(case) for case in trial_cases}
        for case in trial_report.get("provisionalCases") or []:
            if id(case) not in seen_objects:
                trial_cases.append(case)
                seen_objects.add(id(case))
        if include_legacy_diagnostic:
            for case in trial_report.get("legacyDiagnosticCases") or []:
                if id(case) not in seen_objects:
                    trial_cases.append(case)
                    seen_objects.add(id(case))
        return trial_cases

    selected = calibration_module._select_release_candidate(
        allowed, train, development, pre_value, release=release,
        scoring_value=report_scoring_version,
        allow_diagnostic=effective_allow_diagnostic,
        trial_cases_provider=trial_provider)
    thresholds = selected["thresholds"]
    stat_selection = selected["stat_selection"]
    count_trials = selected["count_trials"]
    baseline_selection = selected["baseline_selection"]
    trial_selection = selected["trial_selection"]
    combined_selection = selected["combined_selection"]
    candidate_config = selected["candidate_config"]
    reference_config = selected["reference_config"]
    candidate_cases_by_id = selected["candidate_cases_by_id"]
    selection_summary = selected["selection_summary"]
    selection_digest_value = selected["selection_digest_value"]
    deployment_cases = selected["deployment_cases"]
    records, unmatched_release = (
        calibration_module._build_frozen_release_records(
            release, candidate_cases_by_id, candidate_config,
            reference_config, scoring_version_value=report_scoring_version))
    source_provenance = calibration_module._release_source_provenance(
        kind="origin_aware_opportunities_release",
        league=league, season=season, roster=roster,
        scoring_provenance=scoring_provenance, cutoff_meta=cutoff_meta,
        extra={
            "labelSource": ("db" if label_source is not None else None),
            "production": bool(production),
            "originContextVersion": ORIGIN_CONTEXT_VERSION,
            "originOpportunityVersion": ORIGIN_OPPORTUNITY_VERSION,
            "frozenPregameOpportunityDigest": opportunity_report_info.get(
                "opportunitySetDigest"),
            "opportunitySourceCounts": copy.deepcopy(
                report_provenance.get("opportunitySourceCounts") or {}),
            "originEvidenceAuthoritative": bool(
                fit_metadata.get("originEvidenceAuthoritative")),
            "originApproximationLabels": origin_approx_labels,
            "missingOlderRevisions": bool(
                fit_metadata.get("missingOlderRevisions")),
            "revisionRowsSelected": int(
                report_provenance.get("revisionRowsSelected") or 0),
            "legacyBlankKnownFromRows": int(
                report_provenance.get("legacyBlankKnownFromRows") or 0),
            "actualScoringSourceCounts": copy.deepcopy(
                evidence_scope.get("actualScoringSourceCounts") or {}),
            "actualScoringStrictPointInTime": copy.deepcopy(
                evidence_scope.get("actualScoringStrictPointInTime") or {}),
            "fallbackScoringProvenanceSha256": (
                replay_origin.canonical_sha256(
                    _safe_json(fallback_scoring_provenance))
                if fallback_scoring_provenance is not None else None),
        })
    manifest = calibration_module._build_fit_manifest(
        pre_value, selection_summary, candidate_config, reference_config,
        thresholds, records, selection_digest_value, through,
        report_scoring_version, source_provenance=source_provenance)
    gate_result = calibration_module._evaluate_release_gate(
        records, release, candidate_config, reference_config, thresholds,
        pre_value, manifest, unmatched_release,
        scoring_version_value=report_scoring_version)
    released_config = gate_result["releasedConfig"]
    deployment_map, deployment_info = calibration_module._deployment_refit(
        deployment_cases, released_config, through, manifest, pre_value,
        len(train), len(development), len(release))
    released_metrics = gate_result["releasedMetrics"]
    validation_detail = baseline_selection.get("selectionDetail") or {}
    proposed_detail = dict(validation_detail.get("proposed") or {})
    proposed_detail["calibrationSelected"] = bool(
        baseline_selection.get("calibrated"))
    proposed_detail["releaseCheckRawCandidate"] = gate_result[
        "candidateRawMetrics"]
    diagnostic_only_cutoff = not authoritative_cutoff
    if not authoritative_cutoff:
        fit_status = "diagnostic_date_only_cutoff"
    elif fit_metadata.get("authoritativeFitEligible"):
        fit_status = "fit_authoritative_labels"
    else:
        fit_status = "fit_origin_context"
    authoritative_labels_used = sum(
        1 for case in allowed
        if calibration_module._case_label_status(case) in (
            None, "authoritative"))
    legacy_labels_used = len(allowed) - authoritative_labels_used
    slice_counts = selection_summary["selectionSampleCounts"]
    fit_metadata.update({
        "fitStatus": fit_status,
        "authoritativeFitEligible": bool(
            fit_metadata.get("authoritativeFitEligible")
            and not diagnostic_only_cutoff),
        "diagnosticOnly": bool(diagnostic_only_cutoff),
        "fitInformationCutoff": cutoff_meta["value"],
        "fitInformationCutoffBoundary": cutoff_meta["boundary"],
        "fitInformationCutoffSemantics": cutoff_meta["semantics"],
        "fitInformationCutoffDateOnly": bool(cutoff_meta["dateOnly"]),
        "fitInformationCutoffSource": cutoff_meta["source"],
        "latestAllowedInputAvailability": cutoff_meta[
            "latestAllowedInputAvailability"],
        "through": through,
        "scoringVersion": report_scoring_version,
        "modelVersion": model_version_value,
        "fitCasesUsed": len(allowed),
        "authoritativeFitLabelsUsed": authoritative_labels_used,
        "legacyDiagnosticLabelsUsed": legacy_labels_used,
        "countStats": list(released_config.get("countStats") or []),
        "boxScoreCountStats": list(
            released_config.get("boxScoreCountStats") or []),
        "approximationLabels": fit_approximation_labels,
        "fitIdentity": fit_identity,
        "fitManifestSha256": manifest["manifestSha256"],
        "predeclarationSha256": pre_value.get("predeclarationSha256"),
        "gatePassed": gate_result["gatePassed"],
        "gateStatus": gate_result["gateStatus"],
        "retainedDefault": bool(gate_result["retainedDefault"]),
        "releasedFallbackRetained": not bool(
            gate_result["gatePassed"]
            and not gate_result["retainedDefault"]),
        "evidenceClass": gate_result["releaseCheck"]["evidenceClass"],
        "accuracyClaimStatus": gate_result["releaseCheck"][
            "accuracyClaimStatus"],
    })
    replay_approximation_labels = list(dict.fromkeys(
        origin_approx_labels
        + (["RETROSPECTIVE_BLOCK_START_PREFIX_FIT"]
           if production else [])
        + (["RETROSPECTIVE_RELEASE_CHECK_DIAGNOSTIC"]
           if gate_result["releaseCheck"]["historicalRetrospective"] else [])
        + (["SYNTHETIC_FIXTURE_CONTRACT_ONLY"]
           if gate_result["releaseCheck"]["syntheticFixture"] else [])
        + (["LEGACY_OUTCOME_ROW_OPPORTUNITY_DIAGNOSTIC"]
           if fit_metadata.get("legacyDiagnosticFallback") else [])))
    result = {
        "modelVersion": calibration_module.VERSION,
        "through": through,
        "method": "shrunk_empirical_rank_pool",
        "calibrated": bool(released_config.get("calibrated")),
        "matchupEnabled": bool(released_config.get("matchupEnabled")),
        "historicalWeight": float(
            released_config.get("historicalWeight") or 0.0),
        "scoreThresholds": [float(value) for value in thresholds],
        "scoreThresholdSource": (
            "played-game actual FPTS quantiles .50/.75/.85/.90 from "
            "training dates only"),
        "cdf": deployment_map,
        "proposed": proposed_detail,
        "trainCases": len(train),
        "validationCases": len(development),
        "holdoutCases": len(release),
        "holdoutFrom": pre_value["splits"]["releaseCheckStart"],
        "validation": {
            "role": "development_selection",
            "base": validation_detail.get("baseMetrics"),
            "matchup": validation_detail.get("matchupMetrics"),
            "rawSelected": validation_detail.get(
                "rawDevelopmentMetrics"),
            "calibratedCandidate": validation_detail.get(
                "calibratedDevelopmentMetrics"),
            "selected": baseline_selection.get(
                "selectionDevelopmentMetrics"),
        },
        "holdout": {
            "role": "release_check_frozen_selection_model",
            "untouchedReleaseCheck": gate_result["releaseCheck"][
                "untouchedReleaseCheck"],
            "historicalRetrospective": gate_result["releaseCheck"][
                "historicalRetrospective"],
            "syntheticFixture": gate_result["releaseCheck"][
                "syntheticFixture"],
            "gatePassed": gate_result["gatePassed"],
            "base": gate_result["referenceMetrics"],
            "matchupCandidate": gate_result["candidateRawMetrics"],
            "uncalibratedSelected": gate_result["candidateRawMetrics"],
            "calibratedCandidate": gate_result["candidateMetrics"],
            "reference": gate_result["referenceMetrics"],
            "candidate": gate_result["candidateMetrics"],
            "released": released_metrics,
        },
        "countStats": list(released_config.get("countStats") or []),
        "boxScoreCountStats": list(
            released_config.get("boxScoreCountStats") or []),
        "countTrials": count_trials,
        "combinedCountSelection": combined_selection,
        "combinedCountReleaseCheck": (
            {
                key: [
                    gate_result["referenceMetrics"].get(key),
                    gate_result["candidateMetrics"].get(key),
                ]
                for key in ("crps", "thresholdBrier", "iqrCoverage")
            }
            if stat_selection else None),
        "combinedCountHoldout": (
            {
                key: [
                    gate_result["referenceMetrics"].get(key),
                    gate_result["candidateMetrics"].get(key),
                ]
                for key in ("crps", "thresholdBrier", "iqrCoverage")
            }
            if stat_selection else None),
        "selectionGate": {
            "version": calibration_module.SELECTION_GATE_VERSION,
            "predeclarationVersion": (
                calibration_module.SELECTION_PRECLARATION_VERSION),
            "selectionGateVersion": calibration_module.SELECTION_GATE_VERSION,
            "gateVersion": calibration_module.GATE_VERSION,
            "predeclaration": pre_value,
            "fitManifest": manifest,
            "selection": selection_summary,
            "candidateConfig": calibration_module._config_manifest(
                candidate_config),
            "referenceConfig": calibration_module._config_manifest(
                reference_config),
            "releasedConfig": calibration_module._config_manifest(
                released_config),
            "selectionUsesReleaseCheckOutcomes": False,
            "candidateSelectionCompletedBeforeReleaseCheck": True,
            "diagnosticCohorts": cohorts,
        },
        "fitManifest": manifest,
        "releaseCheck": gate_result["releaseCheck"],
        "deploymentRefit": deployment_info,
        "legacyDiagnostics": {
            "holdoutFieldRole": (
                "labelled release-check diagnostics for the frozen "
                "selection model; historical calls are retrospective "
                "diagnostics and cannot be relabelled untouched"),
            "deploymentRefitPerformanceClaimed": False,
        },
        "fitMetadata": copy.deepcopy(fit_metadata),
        "fitIdentity": fit_identity,
        "replayProvenance": {
            "mode": "chronological_origin_known_opportunities",
            "originContextVersion": ORIGIN_CONTEXT_VERSION,
            "originOpportunityVersion": ORIGIN_OPPORTUNITY_VERSION,
            "originRule": (
                "per-origin 12:00 UTC pregame opportunity strictly "
                "before tipoff; explicit origins supported"),
            "originEvidenceAuthoritative": fit_metadata.get(
                "originEvidenceAuthoritative", False),
            "originApproximationLabels": origin_approx_labels,
            "opportunitySourceCounts": copy.deepcopy(
                report_provenance.get("opportunitySourceCounts") or {}),
            "diagnosticActualTargetMatching": bool(fit_metadata.get(
                "diagnosticActualTargetMatching")),
            "legacyDiagnosticFallback": bool(fit_metadata.get(
                "legacyDiagnosticFallback")),
            "missingOlderRevisions": bool(fit_metadata.get(
                "missingOlderRevisions")),
            "productionEquivalentPath": bool(production),
            "roleContext": (
                "origin-known block-start prefix HMM fit from "
                "revision-store selected rows; role state applied via "
                "production make_profile" if production
                else "ablated_deliberate"),
            "closingProbability": (
                "origin-known block-start prefix closing model from "
                "revision-store rows; unavailable when not reconciled"
                if production else "ablated_deliberate"),
            "matchupContext": (
                "origin-known team history strictly before target "
                "from the fixed pregame opportunity identity"),
            "injuryEvidence": (
                "durable strict origin edition history via C08 adapter; "
                "official Out/Doubtful zero preserved"),
            "scoringEvidence": (
                "per-origin scoped scoring snapshot resolution; explicit "
                "overrides labelled non-strict"),
            "approximationLabels": replay_approximation_labels,
            "fitCutoff": through,
            "fitInformationCutoff": cutoff_meta["value"],
            "fitInformationCutoffBoundary": cutoff_meta["boundary"],
            "fitInformationCutoffDateOnly": bool(cutoff_meta["dateOnly"]),
            "fitInformationCutoffSource": cutoff_meta["source"],
            "fitInformationCutoffAuthoritative": authoritative_cutoff,
            "labelContractVersion": (
                calibration_module.CASE_LABEL_CONTRACT_VERSION),
            "targetLabelContractVersion": (
                calibration_module.TARGET_LABEL_CONTRACT_VERSION),
            "fitMetadataVersion": calibration_module.FIT_METADATA_VERSION,
            "originContextContractVersion": ORIGIN_CONTEXT_VERSION,
            "frozenPregameOpportunityDigest": opportunity_report_info.get(
                "opportunitySetDigest"),
            "coverage": copy.deepcopy(report_provenance),
            "selectionGateVersion": calibration_module.SELECTION_GATE_VERSION,
            "predeclarationVersion": (
                calibration_module.SELECTION_PRECLARATION_VERSION),
            "fitManifestVersion": calibration_module.FIT_MANIFEST_VERSION,
            "gateVersion": calibration_module.GATE_VERSION,
            "selectionCutoff": pre_value["splits"]["releaseCheckStart"],
            "releaseCheckStart": pre_value["splits"]["releaseCheckStart"],
            "deploymentRefitCutoff": through,
            "releaseCheckRole": gate_result["releaseCheck"]["role"],
            "evidenceClass": gate_result["releaseCheck"]["evidenceClass"],
            "untouchedReleaseCheck": gate_result["releaseCheck"][
                "untouchedReleaseCheck"],
            "historicalRetrospective": gate_result["releaseCheck"][
                "historicalRetrospective"],
            "syntheticFixture": gate_result["releaseCheck"][
                "syntheticFixture"],
            "accuracyClaimStatus": gate_result["releaseCheck"][
                "accuracyClaimStatus"],
            "selectionUsesReleaseCheckOutcomes": False,
            "deploymentRefitUsesReleaseCheckOutcomes": bool(
                deployment_info.get("usesReleaseCheckOutcomes")),
            "fitManifestSha256": manifest["manifestSha256"],
            "predeclarationSha256": pre_value.get("predeclarationSha256"),
            "fitIdentity": fit_identity,
            "evidenceScope": evidence_scope,
            "labelsUsedAuthoritative": authoritative_labels_used,
            "labelsUsedLegacyDiagnostic": legacy_labels_used,
            "provisionalLabelsExcluded": int(
                report_counts.get("provisional", 0) or 0),
        },
    }
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update(_safe_json({
            **copy.deepcopy(diagnostic_base),
            **copy.deepcopy(fit_metadata),
            "labelCohorts": cohorts,
            "fitMetadata": copy.deepcopy(fit_metadata),
            "fitInformationCutoffValue": cutoff_meta["value"],
            "fitInformationCutoffSource": cutoff_meta["source"],
            "fitInformationCutoffAuthoritative": authoritative_cutoff,
            "fitInformationCutoffDateOnly": bool(cutoff_meta["dateOnly"]),
            "fitResultAvailable": True,
            "fitReasons": [],
            "releasedFallbackRetained": not bool(
                gate_result["gatePassed"]
                and not gate_result["retainedDefault"]),
            "predeclaration": pre_value,
            "fitManifestSha256": manifest["manifestSha256"],
            "gatePassed": gate_result["gatePassed"],
            "gateStatus": gate_result["gateStatus"],
            "failedReasons": gate_result["releaseCheck"]["failedReasons"],
            "retainedDefault": gate_result["retainedDefault"],
            "evidenceClass": gate_result["releaseCheck"]["evidenceClass"],
            "accuracyClaimStatus": gate_result["releaseCheck"][
                "accuracyClaimStatus"],
            "untouchedReleaseCheck": gate_result["releaseCheck"][
                "untouchedReleaseCheck"],
            "historicalRetrospective": gate_result["releaseCheck"][
                "historicalRetrospective"],
            "syntheticFixture": gate_result["releaseCheck"][
                "syntheticFixture"],
            "selectionSampleCounts": slice_counts,
            "releasedConfiguration": calibration_module._config_manifest(
                released_config),
            "diagnosticOnly": bool(
                gate_result["releaseCheck"]["historicalRetrospective"]
                or gate_result["releaseCheck"]["syntheticFixture"]),
            "reason": None,
            "originCoverage": origin_coverage,
            "opportunitySourceCounts": copy.deepcopy(
                report_provenance.get("opportunitySourceCounts") or {}),
            "outcomeAttachmentCounts": copy.deepcopy(
                report_provenance.get("outcomeAttachmentCounts") or {}),
            "missingOlderRevisions": bool(fit_metadata.get(
                "missingOlderRevisions")),
            "diagnosticActualTargetMatching": bool(fit_metadata.get(
                "diagnosticActualTargetMatching")),
            "legacyDiagnosticFallback": bool(fit_metadata.get(
                "legacyDiagnosticFallback")),
            "sourceCounts": copy.deepcopy(report_source_counts),
            "counts": copy.deepcopy(report_counts),
        }))
    return _safe_json(result)


# ---------------------------------------------------------------------------
# Convenience module-level wrappers


def build_pregame_opportunities(source, *, target_dates=None, start=None,
                                end=None, through=None, origins=None,
                                policy="strict", model_version=None,
                                league=None, season=None, roster=None,
                                scoring_weights=None, scoring_provenance=None,
                                fallback_weights=None,
                                fallback_scoring_provenance=None,
                                production=True, block_days=30,
                                include_nonauthoritative=False,
                                model_cache=None):
    producer = OriginContextProducer(
        source, policy=policy, model_version=model_version, league=league,
        season=season, roster=roster, scoring_weights=scoring_weights,
        scoring_provenance=scoring_provenance,
        fallback_weights=fallback_weights,
        fallback_scoring_provenance=fallback_scoring_provenance,
        production=production, block_days=block_days, through=through,
        model_cache=model_cache)
    return producer.build_opportunities(
        target_dates, start=start, end=end, through=through, origins=origins,
        include_nonauthoritative=include_nonauthoritative)


def forecast_opportunity(source, opportunity, *, policy="strict",
                         model_version=None, league=None, season=None,
                         roster=None, scoring_weights=None,
                         scoring_provenance=None, fallback_weights=None,
                         fallback_scoring_provenance=None, production=True,
                         block_days=30, count_stats=None,
                         block_origin=None, block_day=None,
                         origin=None, through=None, model_cache=None):
    producer = OriginContextProducer(
        source, policy=policy, model_version=model_version, league=league,
        season=season, roster=roster, scoring_weights=scoring_weights,
        scoring_provenance=scoring_provenance,
        fallback_weights=fallback_weights,
        fallback_scoring_provenance=fallback_scoring_provenance,
        production=production, block_days=block_days, through=through,
        model_cache=model_cache)
    return producer.forecast_opportunity(
        opportunity, production=production, count_stats=count_stats,
        block_origin=block_origin, block_day=block_day)


def origin_context_contract():
    """Return the machine-readable C10b opportunity/context contract."""
    return {
        "contractVersion": ORIGIN_CONTEXT_VERSION,
        "opportunityContractVersion": ORIGIN_OPPORTUNITY_VERSION,
        "producer": "calibration_origin",
        "opportunitySource": ORIGIN_OPPORTUNITY_SOURCE,
        "legacyDiagnosticSource": LEGACY_OPPORTUNITY_SOURCE,
        "opportunityFields": [
            "caseId", "gameId", "playerId", "targetDate",
            "predictionOrigin", "team", "opponent", "home", "away",
            "tipoff", "opportunitySource", "opportunityEvidence",
            "fixedPregame", "authoritative", "diagnosticOnly",
            "approximationLabels", "week", "homeAway", "contextRow",
        ],
        "originRules": {
            "defaultOrigin": "target date 12:00 UTC",
            "explicitOrigins": "per-date origins mapping or explicit origin",
            "tipoffRule": (
                "predictionOrigin must be strictly before origin-known "
                "schedule tipoff; invalid candidates are opportunityErrors"),
            "authoritativeIdentity": (
                "verified origin roster snapshot/team spell membership + "
                "authoritative origin schedule revision + resolved pregame "
                "tipoff/home/away; otherwise no authoritative opportunity"),
            "sameDayRule": (
                "strict origin evidence excludes same-day finals and "
                "target-day outcome rows from forecast priors"),
        },
        "predictionInputs": {
            "appearanceRows": (
                "EvidenceIndex selected revision at each case prediction "
                "origin; superseded earlier revisions reconstructed, later "
                "revisions excluded"),
            "teamRowsAndPace": (
                "EvidenceIndex origin-selected team rows; block-prefix and "
                "matchup/closing maps never use fit-time current pace"),
            "roleEvents": (
                "C17 role_events.resolve_model or equivalent half-open "
                "known_from/known_until version selection per origin"),
            "injuries": (
                "C08 durable strict replay_injuries_at(origin); Out/Doubtful "
                "official zero retained, clear/unknown assumes play"),
            "scoring": (
                "C24 scoped origin snapshot resolution; explicit caller "
                "overrides are labelled non-strict"),
            "profileDonors": (
                "model.make_profile on origin-known rows; C18 validated "
                "donor profile identity/coverage carried additively"),
            "blockModels": (
                "role HMM, role priors and closing model fitted at block "
                "origin from origin-known rows; cached by consumed evidence "
                "digest (C11 replaces prefix cache with full content key)"),
        },
        "outcomeAttachment": {
            "separateFromPrediction": True,
            "labelFields": (
                "predictionOrigin, fitInformationCutoff, labelAvailableAt, "
                "labelRevisionId, labelRevisionHash, labelStatus, "
                "labelEligibility, labelAuthority, targetLabel"),
            "outOfUniverse": (
                "actual outcome team/opponent differing from the fixed "
                "pregame opportunity is marked out_of_universe diagnostic; "
                "forecast inputs and draws stay identical"),
            "legacyDiagnostic": {
                "source": LEGACY_OPPORTUNITY_SOURCE,
                "fixedPregame": False,
                "authoritative": False,
                "diagnosticOnly": True,
                "approximation": LEGACY_OPPORTUNITY_APPROXIMATION,
            },
        },
        "coverageFields": [
            "candidateOpportunities", "possibleDates", "selectedCandidates",
            "inputEligibleCandidates", "priorInsufficient",
            "profileUnavailable", "opportunityErrors", "authoritative",
            "legacy_diagnostic", "provisional", "pending",
            "excluded_nonappearance", "unavailable", "casesReturned",
            "opportunitySourceCounts", "opportunityApproximationLabels",
            "outcomeAttachmentCounts", "missingOlderRevisions",
            "revisionRowsSelected", "legacyBlankKnownFromRows",
            "diagnosticActualTargetMatching",
        ],
        "cacheIdentity": {
            "blockModelCacheKey": "c10b-block:<sha256 consumed evidence>",
            "bindings": [
                "contractVersion", "modelVersion", "blockDay", "blockOrigin",
                "scoringVersion", "history row body digests and "
                "knownFrom/knownUntil", "team row body digests and "
                "availability", "paceByGame", "selected role event revision "
                "IDs/digest",
            ],
        },
        "consumers": {
            "C10a": (
                "consume opportunities=...; attach labels as-of "
                "fitInformationCutoff independently; previews use fixed "
                "pregame context"),
            "C11": (
                "include consumed opportunity context digest / block cache "
                "key inputs in prefix calibration cache key"),
            "C12": (
                "freeze authoritative opportunity membership and separate "
                "selection from untouched holdout"),
            "C16a/b/c": (
                "consume pregame opportunity identity and origin context "
                "coverage for historical replay labels/diagnostics"),
        },
        "preservedConstraints": {
            "defaultModelVersion": "quarter-role-closing-6",
            "activationAllowed": False,
            "selectedArm": None,
            "lockInStrictGreater": True,
            "officialDoubtfulOutZero": True,
            "sleeperBonuses": True,
            "refreshOnRequest": True,
            "pruningOffByDefault": True,
            "rawPlayByPlayTemporaryOnly": True,
            "noAutoFit": True,
        },
        "realEvidenceBlocker": (
            "The frozen main database has zero authoritative "
            "schedule_revisions/matchup_week_boundaries and no historical "
            "origin roster snapshots; synthetic fixtures verify contract "
            "behavior only and never count as real coverage, OOF folds or "
            "release gates."),
    }
