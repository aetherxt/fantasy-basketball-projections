"""Pre-tip serving adapters for the prospective-2027 H24 comparison.

Part I.3 producer layer.  Produces both study arms from the *same* origin-known
inputs at a scheduled pre-tip slot:

* ``released_baseline`` -- the deployed ``quarter-role-closing-6`` forecast
  through the ordinary released settings and calibration path
  (``ReleasedProductionComparatorProvider`` + ``production_forecast`` with the
  production-equivalent provider configuration, strict origin evidence,
  origin-snapshot scoring and the released artifact/calibration selection).
  The actual calibration provenance is recorded on every record: whether a
  strict released calibration artifact or the historical released reference was
  applied, the configuration classification (``verified_production_reference``,
  ``historically_reconstructable_reference`` or
  ``non_authoritative_uncalibrated_diagnostic``), approximation labels and
  consumed evidence.
* ``recent_workload`` -- the Task 2 pinned reference: retained tuning
  ``recent`` parameters, the retained Task 2 ``diagnostic`` prior pool
  (fit cutoff ``2026-12-09T12:00:00Z``, strictly before the first origin),
  ``model.online_role_eval.build_recent_profile`` and the same
  ``model.online_role_eval.simulate_profile`` simulator/fallback.  No refit is
  performed for the prospective collection, so the fit identity is the pinned
  Task 2 artifact identity.

Both arms share the canonical case, the deterministic case seed rule
(``model.ml_features.case_seed`` applied to the canonical case fields, the same
rule retained from Task 2), the scoring weights/revision
(``37f110a6426b573b``), paired draw ids ``0..319`` and the official
Doubtful/Out rule: when the origin-known durable injury replay reports an
official ``Out`` or ``Doubtful`` status for the target game/player, both arms
emit an ``official_status_zero`` result (320 all-zero minutes and FPTS draws).
No post-origin final or target outcome is ever read by this module: the
candidate rows come from the strict origin evidence histories and the baseline
from ``production_forecast`` over the same strict origin evidence.

This module is deterministic; it performs no network or database writes.  The
capture/publication layer lives in ``model.pretip_capture``.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from . import ml_features as mf
from . import online_role_eval as oe
from . import prospective_contract as pc
from . import replay_origin as ro

ROOT = Path(__file__).resolve().parents[1]

ARMS = ("released_baseline", "recent_workload")
BASELINE_ARM = "released_baseline"
CANDIDATE_ARM = "recent_workload"

DRAW_COUNT = pc.DRAW_COUNT
LEAGUE = pc.PRIMARY_LEAGUE
SCORING_REVISION = pc.SCORING_REVISION
SCORING_WEIGHTS = dict(pc.PRIMARY_WEIGHTS)
#: Canonical study season label used in the contract case.
CASE_SEASON = "2027"
#: NBA season start-year label used for origin evidence/database scoping.
NBA_SEASON = "2026"

BASELINE_MODEL_VERSION = "quarter-role-closing-6"
BASELINE_ARTIFACT_VERSION = "quarter-role-closing-6"
RECENT_ARTIFACT_VERSION = "recent-workload-task2-diagnostic-prior-1"
RECENT_ARM_LABEL = "recent_workload"
RECENT_PRIOR_BLOCK = "diagnostic"
RECENT_SIMULATOR = "model.online_role_eval.simulate_profile"

#: Default slot offsets in hours (scheduled origin = origin-known tipoff - offset).
SLOT_DEFAULT_OFFSETS = {"H24": 24.0, "H3": 3.0, "H48": 48.0}
PRIMARY_SLOT = "H24"

DEFAULT_TUNING = (
    ROOT / "implementation/evaluation-run-20261230/online-role-updates/tuning.json"
)
DEFAULT_PRIOR_POOL = (
    ROOT / "data/eval/20261230/online-role-updates/priors/diagnostic.pkl"
)
DEFAULT_PRIOR_POOL_META = (
    ROOT / "implementation/evaluation-run-20261230/online-role-updates/prior-pools.json"
)

#: Production-equivalent released provider configuration (same settings as the
#: stage-2 serving adapter / live capture path: strict origin evidence,
#: origin-snapshot scoring, released artifact selection with the historical
#: released reference enabled, prefix-fitted role/closing/prior models).
PROVIDER_CONFIG = {
    "policy": "strict",
    "model_version": None,
    "scoring_mode": "origin_snapshot",
    "calibration_mode": "artifact_then_uncalibrated",
    "historical_reference": True,
    "fit_models": True,
    "artifacts_only": False,
    "include_role": True,
    "include_closing": True,
    "include_context": True,
    "include_team": True,
    "include_role_events": True,
    "include_injuries": True,
    "include_schedule": False,
    "include_calibration": True,
    "allow_legacy": True,
    "fit_mode": "retrospective_prefix_fit",
}
PROVIDER_CONFIG_SHA256 = pc.sha256_canonical(PROVIDER_CONFIG)

OFFICIAL_OVERRIDE_STATUSES = ("out", "doubtful")


class PretipServingError(RuntimeError):
    """Raised when the pre-tip producer cannot build origin-known inputs."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def utc_now(now=None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    return pc.parse_utc(now)


def iso_now(now=None) -> str:
    return pc.iso_utc(utc_now(now))


def slot_offset_hours(slot_name: str, override=None) -> float:
    if override is not None:
        value = float(override)
    else:
        if slot_name not in SLOT_DEFAULT_OFFSETS:
            raise PretipServingError(
                f"unknown slot {slot_name!r}; pass an explicit offset hours "
                f"(known defaults: {sorted(SLOT_DEFAULT_OFFSETS)})")
        value = float(SLOT_DEFAULT_OFFSETS[slot_name])
    if value <= 0:
        raise PretipServingError("slot offset hours must be positive")
    return value


def case_seed(case: dict) -> int:
    """Deterministic Task 2 case-seed rule applied to the canonical case.

    ``model.ml_features.case_seed(origin=scheduledOriginUtc,
    target_date=targetDate, game_id=gameId, player_id=playerId,
    scoring_version=scoringRevision)`` -- the exact rule retained from Task 2
    and shared by both arms.
    """
    return int(mf.case_seed(
        case["scheduledOriginUtc"], case["targetDate"], case["gameId"],
        case["playerId"], case["scoringRevision"]))


def case_from_universe_row(row: dict) -> dict:
    """Build the canonical contract case for one universe row."""
    return pc.build_case(
        season=row.get("season", CASE_SEASON),
        gameId=row["gameId"],
        playerId=row["playerId"],
        league=row.get("league", LEAGUE),
        scoringRevision=row.get("scoringRevision", SCORING_REVISION),
        slotName=row["slotName"],
        scheduledOriginUtc=row["scheduledOriginUtc"],
        scheduledTipoffUtc=row.get("scheduledTipoffUtc"),
        targetDate=row.get("targetDate"),
    )


def _date_start_utc(day_text) -> str:
    """Canonical UTC midnight for a ``YYYY-MM-DD`` date or UTC timestamp."""
    if day_text is None:
        return None
    text = str(day_text).strip()
    if not text:
        return None
    if len(text) == 10:
        return text + "T00:00:00Z"
    return pc.iso_utc(text)


# ---------------------------------------------------------------------------
# Pinned Task 2 recent-workload artifacts
# ---------------------------------------------------------------------------


def load_recent_artifacts(*, tuning_path=DEFAULT_TUNING,
                          prior_pool_path=DEFAULT_PRIOR_POOL,
                          prior_pool_meta_path=DEFAULT_PRIOR_POOL_META) -> dict:
    """Load and hash the retained Task 2 artifacts for the candidate arm."""
    tuning_path = Path(tuning_path)
    prior_pool_path = Path(prior_pool_path)
    prior_pool_meta_path = Path(prior_pool_meta_path)
    for path, label in (
            (tuning_path, "tuning"),
            (prior_pool_path, "prior pool"),
            (prior_pool_meta_path, "prior pool metadata")):
        if not path.exists():
            raise PretipServingError(f"missing retained Task 2 {label}: {path}")
    tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
    params = dict(tuning.get("recent") or {})
    if not params:
        raise PretipServingError("tuning.json has no 'recent' parameters")
    with prior_pool_path.open("rb") as handle:
        prior_pool = pickle.load(handle)
    meta = json.loads(prior_pool_meta_path.read_text(encoding="utf-8"))
    block_meta = dict((meta.get("blocks") or {}).get(RECENT_PRIOR_BLOCK) or {})
    prior_fit_origin = block_meta.get("priorFitOrigin")
    if not prior_fit_origin:
        raise PretipServingError(
            f"prior-pools.json has no priorFitOrigin for block {RECENT_PRIOR_BLOCK!r}")
    fit_cutoff = pc.iso_utc(prior_fit_origin)
    prior_pool_sha = pc.sha256_file(prior_pool_path)
    expected_sha = block_meta.get("sha256")
    if expected_sha and expected_sha != prior_pool_sha:
        raise PretipServingError(
            "retained prior pool hash does not match prior-pools.json "
            f"({prior_pool_sha} != {expected_sha})")
    tuning_sha = pc.sha256_file(tuning_path)
    meta_sha = pc.sha256_file(prior_pool_meta_path)
    identity = recent_fit_identity({
        "params": params,
        "tuningSha256": tuning_sha,
        "priorPoolSha256": prior_pool_sha,
        "priorFitCutoffUtc": fit_cutoff,
        "priorThrough": block_meta.get("priorThrough"),
        "priorPoolBlock": RECENT_PRIOR_BLOCK,
    })
    return {
        "params": params,
        "priorPool": prior_pool,
        "priorFitCutoffUtc": fit_cutoff,
        "priorThrough": block_meta.get("priorThrough"),
        "priorPoolBlock": RECENT_PRIOR_BLOCK,
        "tuningPath": str(tuning_path),
        "priorPoolPath": str(prior_pool_path),
        "tuningSha256": tuning_sha,
        "priorPoolSha256": prior_pool_sha,
        "priorPoolMetaSha256": meta_sha,
        "fitIdentity": identity,
        "fitSha256": pc.sha256_canonical(identity),
        "tuningLabels": dict(tuning.get("labels") or {}),
    }


def recent_fit_identity(info: dict) -> dict:
    """Pinned fit identity for the candidate arm."""
    return {
        "arm": CANDIDATE_ARM,
        "artifactVersion": RECENT_ARTIFACT_VERSION,
        "priorPoolBlock": info["priorPoolBlock"],
        "priorPoolSha256": info["priorPoolSha256"],
        "tuningSha256": info["tuningSha256"],
        "priorFitCutoffUtc": info["priorFitCutoffUtc"],
        "priorThrough": info.get("priorThrough"),
        "recentParamsSha256": pc.sha256_canonical(dict(info["params"])),
        "simulator": RECENT_SIMULATOR,
        "armLabel": RECENT_ARM_LABEL,
        "drawCount": DRAW_COUNT,
        "scoringWeightsSha256": pc.sha256_canonical(SCORING_WEIGHTS),
        "refit": False,
        "note": (
            "No prospective refit: retained Task 2 diagnostic-block prior pool "
            "(priorFitOrigin strictly before the first origin) and retained "
            "recent_workload tuning parameters, simulated with the same "
            "oe.simulate_profile simulator and fallback."),
    }


# ---------------------------------------------------------------------------
# Official Doubtful/Out rule and outcome mapping
# ---------------------------------------------------------------------------


def official_status_from_entry(entry) -> dict | None:
    """Apply the existing official Doubtful/Out rule to one injury entry.

    Mirrors ``model.model.forecast``: a non-empty raw status whose normalized
    form is ``out`` or ``doubtful`` triggers the official zero override;
    ambiguity alone (status null/empty) never does.  Returns a provenance
    summary when the rule applies, else ``None``.
    """
    if not isinstance(entry, dict) or not entry:
        return None
    raw = entry.get("status")
    if raw is None or not str(raw).strip():
        return None
    status = str(raw).strip().casefold()
    if status not in OFFICIAL_OVERRIDE_STATUSES:
        return None
    return {
        "status": status,
        "rawStatus": raw,
        "rule": "official_doubtful_or_out",
        "source": entry.get("statusSource") or entry.get("source"),
        "provenance": entry.get("provenance"),
        "publishedAt": entry.get("statusPublishedAt") or entry.get("publishedAt"),
        "observedAt": entry.get("observedAt"),
        "editionId": entry.get("editionId"),
        "ambiguous": bool(entry.get("ambiguous")),
        "cleared": bool(entry.get("cleared")),
        "selectedAvailability": entry.get("selectedAvailability"),
    }


def official_status(evidence, game_id, player_id) -> dict | None:
    """Origin-known official Out/Doubtful status for one target player-game.

    Reads only the strict origin-known durable injury replay already attached
    to ``evidence``; target outcomes are never consulted.
    """
    injuries = (evidence.get("injuries") if isinstance(evidence, dict) else None) or {}
    entry = injuries.get((str(game_id), str(player_id)))
    override = official_status_from_entry(entry)
    if override is None:
        return None
    info = mf._injury_status(evidence, str(game_id), str(player_id))
    override["strictPointInTime"] = bool(info.get("strictPointInTime"))
    override["category"] = info.get("category")
    override["evidenceProvenance"] = info.get("provenance")
    return override


def _zero_result(draw_count: int) -> dict:
    return {
        "drawIds": list(range(int(draw_count))),
        "minutes": [0.0] * int(draw_count),
        "fpts": [0.0] * int(draw_count),
    }


def _draw_result(fpts, minutes, draw_count: int) -> dict | None:
    """Validate and canonicalize 320 paired draws; returns None if unusable."""
    try:
        fpts_arr = np.asarray(fpts, dtype=np.float64).reshape(-1)
        minutes_arr = np.asarray(minutes, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if fpts_arr.shape != (int(draw_count),) or minutes_arr.shape != (int(draw_count),):
        return None
    if not np.all(np.isfinite(fpts_arr)) or not np.all(np.isfinite(minutes_arr)):
        return None
    if float(minutes_arr.min()) < 0.0 or float(minutes_arr.max()) > pc.MAX_PLAYER_MINUTES:
        return None
    return {
        "drawIds": list(range(int(draw_count))),
        "minutes": [round(float(value), 6) for value in minutes_arr],
        "fpts": [round(float(value), 6) for value in fpts_arr],
    }


def _baseline_reason(status: str, coverage_reason, flags) -> str:
    code = str(coverage_reason or (flags or {}).get("unavailableReason")
               or "UNAVAILABLE").strip()
    if code == "NO_PLAYED_HISTORY":
        return pc.REASON_ABSTAINED_NO_HISTORY
    if code in ("MISSING_REQUIRED_COUNT_EVIDENCE", "INVALID_DONOR_HISTORY"):
        return pc.REASON_ABSTAINED_MISSING_EVIDENCE
    return "abstained_" + code.lower()


# ---------------------------------------------------------------------------
# Server: origin evidence, universe enumeration, arm predictions
# ---------------------------------------------------------------------------


class PretipServer:
    """Read-only pre-tip producer over one consistent SQLite database copy."""

    def __init__(self, database_path, *, tuning_path=DEFAULT_TUNING,
                 prior_pool_path=DEFAULT_PRIOR_POOL,
                 prior_pool_meta_path=DEFAULT_PRIOR_POOL_META,
                 provider_config=None, draw_count=DRAW_COUNT):
        self.database_path = Path(database_path).resolve()
        if not self.database_path.exists():
            raise FileNotFoundError(self.database_path)
        self.database_sha256 = pc.sha256_file(self.database_path)
        self.connection = sqlite3.connect(
            "file:" + str(self.database_path) + "?mode=ro", uri=True)
        self.connection.execute("PRAGMA query_only = ON")
        self.index = ro.EvidenceIndex(self.connection)
        self.provider_config = dict(provider_config or PROVIDER_CONFIG)
        self.provider = ro.ReleasedProductionComparatorProvider(
            self.index, **self.provider_config)
        self.provider_descriptor = ro._to_builtin(self.provider.describe())
        self.provider_source_fit_manifest_sha256 = ro.canonical_json_sha256(
            ro._to_builtin(self.provider.source_fit_manifest()))
        self.draw_count = int(draw_count)
        self.recent = load_recent_artifacts(
            tuning_path=tuning_path, prior_pool_path=prior_pool_path,
            prior_pool_meta_path=prior_pool_meta_path)
        self._evidence = {}
        self._contexts = {}

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        try:
            self.provider.close()
        finally:
            self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    # -- identities --------------------------------------------------------

    def baseline_fit_identity(self) -> dict:
        return {
            "arm": BASELINE_ARM,
            "modelVersion": BASELINE_MODEL_VERSION,
            "artifactVersion": BASELINE_ARTIFACT_VERSION,
            "providerId": self.provider_descriptor.get("providerId"),
            "providerVersion": self.provider_descriptor.get("providerVersion"),
            "providerKind": self.provider_descriptor.get("providerKind"),
            "providerConfig": self.provider_config,
            "providerConfigSha256": pc.sha256_canonical(self.provider_config),
            "sourceFitManifestSha256": self.provider_source_fit_manifest_sha256,
            "scoringRevision": SCORING_REVISION,
            "scoringWeightsSha256": pc.sha256_canonical(SCORING_WEIGHTS),
            "drawCount": self.draw_count,
            "fitMode": "released_model_with_prefix_fitted_components",
            "note": (
                "Deployed quarter-role-closing-6 forecast through the ordinary "
                "released settings/calibration path (ReleasedProductionComparator"
                "Provider + production_forecast); calibration selection and "
                "prefix-fit provenance are logged per record."),
        }

    def baseline_fit_sha256(self) -> str:
        return pc.sha256_canonical(self.baseline_fit_identity())

    # -- origin evidence ---------------------------------------------------

    def origin_evidence(self, origin) -> dict:
        """Strict origin-known evidence shared by universe and candidate arm.

        One build per origin day; the baseline provider performs its own
        ordinary-path build over the same read-only database with the same
        strict policy, origin snapshot and origin-known injury replay.
        """
        origin_iso = pc.iso_utc(origin)
        day = origin_iso[:10]
        cached = self._evidence.get(day)
        if cached is not None:
            return cached
        evidence = self.index.evidence(
            origin_iso,
            target_date=day,
            policy="strict",
            calibration_mode="none",
            include_team=True,
            include_role_events=True,
            include_injuries=True,
            include_opportunity=True,
            include_schedule=True,
            league=LEAGUE,
            season=NBA_SEASON,
            roster=None,
            fallback_weights=SCORING_WEIGHTS,
            fallback_scoring_provenance="online_role_eval_primary_fallback",
        )
        self._evidence[day] = evidence
        return evidence

    def origin_context(self, origin) -> dict:
        """Origin-known source identities, cutoffs and evidence IDs."""
        origin_iso = pc.iso_utc(origin)
        cached = self._contexts.get(origin_iso)
        if cached is not None:
            return cached
        evidence = self.origin_evidence(origin_iso)
        sources = evidence.get("sources") or {}
        identity = sources.get("identity") or {}
        injuries = sources.get("injuries") or {}
        schedule = ro.resolve_origin_schedule(evidence)
        if not schedule.get("authoritative"):
            raise PretipServingError(
                f"origin schedule is not authoritative at {origin_iso}: "
                f"{schedule.get('reason')}")
        schedule_meta = evidence.get("schedule") or {}
        weights = dict(evidence.get("scoring") or {})
        scoring_version = evidence.get("scoringVersion")
        if not weights:
            raise PretipServingError(
                f"origin evidence has no origin-snapshot scoring weights at {origin_iso}")
        if scoring_version != SCORING_REVISION or \
                pc.scoring_revision(weights) != SCORING_REVISION:
            raise PretipServingError(
                "origin scoring revision mismatch: "
                f"evidence {scoring_version!r} / weights hash "
                f"{pc.scoring_revision(weights)!r} != {SCORING_REVISION!r}")
        snapshot_issued = identity.get("snapshotIssuedAt")
        schedule_known = schedule.get("knownFrom")
        injury_available = injuries.get("selectedAvailability")
        observed = []
        for value in (snapshot_issued, schedule_known, injury_available):
            if value:
                try:
                    observed.append(pc.parse_utc(value))
                except ValueError:
                    pass
        origin_dt = pc.parse_utc(origin_iso)
        observed_cutoff = max(observed) if observed else origin_dt
        if observed_cutoff > origin_dt:
            observed_cutoff = origin_dt
        observed_iso = pc.iso_utc(observed_cutoff)
        known_bound = evidence.get("knownDateBound")
        revision_id = schedule.get("revisionId")
        snapshot_revision = identity.get("snapshotRevision")
        injury_digest = injuries.get("revisionDigest")
        snapshot_id = str(snapshot_revision or "unknown")
        if snapshot_id.startswith("snap:"):
            snapshot_id = snapshot_id[len("snap:"):]
        evidence_ids = [
            f"schedule:{revision_id}",
            f"snapshot:{snapshot_id}",
            f"injury-replay:{injury_digest}",
            f"scoring:{SCORING_REVISION}",
        ]
        context = {
            "origin": origin_iso,
            "informationCutoff": pc.iso_utc(evidence.get("informationCutoff", origin_iso)),
            "knownDateBound": known_bound,
            "weights": weights,
            "scoringVersion": scoring_version,
            "scoringProvenance": ro._to_builtin(evidence.get("scoringProvenance") or {}),
            "schedule": {
                "revisionId": revision_id,
                "knownFrom": schedule_known,
                "source": schedule.get("source"),
                "payloadHash": schedule.get("payloadHash"),
                "strictProspective": bool(schedule.get("strictProspective")),
                "approximations": list(schedule.get("approximations") or []),
            },
            "snapshot": {
                "revision": snapshot_revision,
                "issuedAt": snapshot_issued,
                "digest": identity.get("snapshotDigest"),
                "peopleCount": len(evidence.get("peopleAtOrigin") or {}),
                "source": identity.get("source"),
                "knownAtOrigin": bool(identity.get("knownAtOrigin")),
            },
            "injuries": {
                "mode": injuries.get("mode"),
                "policy": injuries.get("policy"),
                "selectedAvailability": injury_available,
                "revisionDigest": injury_digest,
                "authoritative": injuries.get("authoritative"),
                "strictPointInTime": injuries.get("strictPointInTime"),
                "editionsUsed": injuries.get("editionsUsed"),
                "selectedRows": injuries.get("selectedRows"),
                "usableStatusRows": injuries.get("usableStatusRows"),
            },
            "evidenceIds": evidence_ids,
            "observedSourceCutoffUtc": observed_iso,
            "databaseSha256": self.database_sha256,
        }
        self._contexts[origin_iso] = context
        return context

    # -- slots and universe ------------------------------------------------

    def slot_games(self, origin, slot_name=PRIMARY_SLOT, offset_hours=None) -> dict:
        """Origin-known scheduled games whose origin-known tipoff implies ``origin``."""
        origin_iso = pc.iso_utc(origin)
        offset = slot_offset_hours(slot_name, offset_hours)
        evidence = self.origin_evidence(origin_iso)
        context = self.origin_context(origin_iso)
        schedule = ro.resolve_origin_schedule(evidence)
        target_tipoff = pc.parse_utc(origin_iso) + timedelta(hours=offset)
        games = []
        for raw in schedule.get("games") or []:
            if not isinstance(raw, dict):
                continue
            tip = (raw.get("effectiveTipoff") or raw.get("verifiedTipoff")
                   or raw.get("tipoff") or raw.get("scheduledTipoff"))
            if not tip:
                continue
            try:
                tip_dt = ro.parse_timestamp(tip)
            except (TypeError, ValueError):
                continue
            if abs((tip_dt - target_tipoff).total_seconds()) > 1e-6:
                continue
            game_id = str(raw.get("gameId") or raw.get("id") or "")
            target_date = str(raw.get("date") or raw.get("gameDate") or "")[:10]
            if len(target_date) != 10:
                try:
                    target_date = tip_dt.astimezone(
                        ZoneInfo("America/New_York")).date().isoformat()
                except Exception:  # pragma: no cover - defensive
                    target_date = tip_dt.date().isoformat()
            games.append({
                "gameId": game_id,
                "scheduledTipoffUtc": pc.iso_utc(tip_dt),
                "targetDate": target_date,
                "home": raw.get("home"),
                "away": raw.get("away"),
                "homeTeamId": raw.get("homeTeamId"),
                "awayTeamId": raw.get("awayTeamId"),
                "week": raw.get("week"),
                "postponed": bool(raw.get("postponed")),
                "rescheduled": bool(raw.get("rescheduled")),
                "cancelled": bool(raw.get("cancelled") or raw.get("canceled")),
                "status": raw.get("status"),
                "statusText": raw.get("statusText"),
            })
        games.sort(key=lambda item: item["gameId"])
        eligible = [g for g in games if not (g["postponed"] or g["cancelled"])]
        excluded = [g for g in games if g["postponed"] or g["cancelled"]]
        return {
            "origin": origin_iso,
            "originSlot": f"{slot_name}@{origin_iso}",
            "slotName": slot_name,
            "offsetHours": offset,
            "targetTipoffUtc": pc.iso_utc(target_tipoff),
            "scheduleRevision": context["schedule"]["revisionId"],
            "scheduleKnownFrom": context["schedule"]["knownFrom"],
            "games": games,
            "eligibleGames": eligible,
            "excludedGames": excluded,
            "targetDates": sorted({g["targetDate"] for g in eligible}),
        }

    def enumerate_universe(self, origin, slot_name=PRIMARY_SLOT,
                           offset_hours=None) -> dict:
        """Enumerate the eligible origin-known player-games for one slot.

        Universe rule: every player-game on the slot's origin-known schedule
        for games whose origin-known tipoff implies the scheduled origin
        (``tipoff - offset == scheduled origin``), enumerated from the origin
        roster snapshot plus origin-known team spells/transactions and the
        origin-known schedule revision by ``ml_features.enumerate_origin_universe``
        -- independently of whether either arm can forecast the player.
        Postponed/cancelled games are excluded; rescheduled games use the
        origin-known tipoff from the origin schedule revision and are flagged.
        """
        origin_iso = pc.iso_utc(origin)
        offset = slot_offset_hours(slot_name, offset_hours)
        evidence = self.origin_evidence(origin_iso)
        context = self.origin_context(origin_iso)
        slot = self.slot_games(origin_iso, slot_name=slot_name,
                               offset_hours=offset)
        eligible_games = slot["eligibleGames"]
        excluded_games = list(slot["excludedGames"])
        rows = []
        unknown_candidates = []
        universe_statuses = []
        universe_revisions = []
        if eligible_games:
            for target_date in sorted({g["targetDate"] for g in eligible_games}):
                enumeration = mf.enumerate_origin_universe(
                    evidence, target_date=target_date)
                universe_statuses.append(enumeration.get("status"))
                if enumeration.get("universeRevisionId"):
                    universe_revisions.append(enumeration["universeRevisionId"])
                if not enumeration.get("authoritative"):
                    raise PretipServingError(
                        "origin universe is not authoritative at "
                        f"{origin_iso} for {target_date}: "
                        f"{enumeration.get('status')} {enumeration.get('reasons')}")
                for item in enumeration.get("unknownCandidates") or []:
                    unknown_candidates.append(dict(item, targetDate=target_date))
                game_by_id = {
                    g["gameId"]: g for g in eligible_games
                    if g["targetDate"] == target_date}
                for opportunity in enumeration.get("opportunities") or []:
                    game = game_by_id.get(str(opportunity.get("game")))
                    if game is None:
                        continue
                    tip = opportunity.get("scheduledTipoff")
                    if tip is not None:
                        try:
                            if pc.parse_utc(tip) != pc.parse_utc(
                                    game["scheduledTipoffUtc"]):
                                continue
                        except ValueError:
                            continue
                    case_payload = {
                        "season": CASE_SEASON,
                        "gameId": str(game["gameId"]),
                        "playerId": str(opportunity["player"]),
                        "league": LEAGUE,
                        "scoringRevision": SCORING_REVISION,
                        "slotName": slot_name,
                        "scheduledOriginUtc": origin_iso,
                        "scheduledTipoffUtc": game["scheduledTipoffUtc"],
                        "targetDate": target_date,
                    }
                    case = pc.build_case(**case_payload)
                    rows.append({
                        "caseKey": case["caseKey"],
                        "season": case["season"],
                        "gameId": case["gameId"],
                        "playerId": case["playerId"],
                        "league": case["league"],
                        "scoringRevision": case["scoringRevision"],
                        "slotName": case["slotName"],
                        "scheduledOriginUtc": case["scheduledOriginUtc"],
                        "scheduledTipoffUtc": case["scheduledTipoffUtc"],
                        "targetDate": case["targetDate"],
                        "originSlot": case["originSlot"],
                        "scheduleRevision": context["schedule"]["revisionId"],
                        "scheduleKnownFrom": context["schedule"]["knownFrom"],
                        "team": opportunity.get("team"),
                        "teamAbbr": opportunity.get("teamAbbr"),
                        "opponent": opportunity.get("opponent"),
                        "opponentAbbr": opportunity.get("opponentAbbr"),
                        "homeAway": opportunity.get("homeAway"),
                        "week": game.get("week"),
                        "membershipStatus": opportunity.get("membershipStatus"),
                        "membershipVerified": opportunity.get("membershipVerified"),
                        "teamSource": opportunity.get("teamSource"),
                        "scheduleStatus": opportunity.get("scheduleStatus"),
                        "scheduledGameRescheduled": bool(game.get("rescheduled")),
                        "universeVersion": enumeration.get("universeVersion"),
                        "universeRevisionId": enumeration.get("universeRevisionId"),
                        "source": "origin_known_roster_snapshot_x_schedule_revision",
                    })
        rows.sort(key=lambda item: (item["gameId"], item["playerId"]))
        return {
            "origin": origin_iso,
            "originSlot": slot["originSlot"],
            "slotName": slot_name,
            "offsetHours": offset,
            "scheduledOriginUtc": origin_iso,
            "scheduledTipoffUtc": slot["targetTipoffUtc"],
            "targetDates": slot["targetDates"],
            "scheduleRevision": context["schedule"]["revisionId"],
            "scheduleKnownFrom": context["schedule"]["knownFrom"],
            "scheduleSource": context["schedule"]["source"],
            "schedulePayloadHash": context["schedule"]["payloadHash"],
            "games": eligible_games,
            "excludedGames": excluded_games,
            "universe": rows,
            "eligibleCaseCount": len(rows),
            "unknownCandidates": unknown_candidates,
            "universeStatuses": universe_statuses,
            "universeRevisions": universe_revisions,
            "sourceCutoffUtc": context["observedSourceCutoffUtc"],
            "knownDateBound": context["knownDateBound"],
            "evidenceIds": list(context["evidenceIds"]),
            "originContext": context,
        }


# ---------------------------------------------------------------------------
# Arm mapping and predictions
# ---------------------------------------------------------------------------


def _baseline_provider_case(row: dict, case: dict, origin_iso: str,
                            weights: dict) -> dict:
    return {
        "caseId": case["caseKey"],
        "origin": origin_iso,
        "targetDate": case["targetDate"],
        "gameId": case["gameId"],
        "playerId": case["playerId"],
        "team": row.get("team"),
        "opponent": row.get("opponent"),
        "homeAway": row.get("homeAway"),
        "league": LEAGUE,
        "season": NBA_SEASON,
        "roster": None,
        "scoringWeights": dict(weights),
        "targetScheduledTipoff": case.get("scheduledTipoffUtc"),
        "week": row.get("week") or 0,
        "outcomeId": pc.outcome_id(
            case["targetDate"], case["gameId"], case["playerId"]),
    }


def _calibration_fit_cutoff(raw: dict) -> str | None:
    configuration = raw.get("configuration") or {}
    calibration = configuration.get("calibration") or {}
    value = calibration.get("fitCutoff")
    if value is None:
        value = raw.get("trainingCutoff")
    return _date_start_utc(value) if value is not None else None


def map_baseline_raw(raw: dict, *, case: dict, official: dict | None,
                     origin_context: dict, seed: int, draw_count: int,
                     baseline_fit_identity: dict) -> dict:
    """Map one ``provider.predict`` output to a serving-arm prediction."""
    configuration = dict(raw.get("configuration") or {})
    calibration = dict(configuration.get("calibration") or {})
    applied = dict(configuration.get("applied") or {})
    provenance_raw = dict(raw.get("provenance") or {})
    model_version = str(raw.get("modelVersion") or BASELINE_MODEL_VERSION)
    classification = configuration.get("classification")
    diagnostic_only = bool(configuration.get("diagnosticOnly"))
    calibration_fit = _calibration_fit_cutoff(raw)
    known_bound_cutoff = _date_start_utc(origin_context.get("knownDateBound"))
    effective_fit = max(
        [value for value in (calibration_fit, known_bound_cutoff) if value]
        or [origin_context["origin"]])
    approximations = list(provenance_raw.get("approximations") or [])
    unavailable = list(provenance_raw.get("unavailable") or [])
    calibration_block = {
        "applied": bool(calibration.get("applied", applied.get("calibration", False))),
        "version": (calibration.get("version") or calibration.get("artifactKey")
                    or applied.get("calibrationVersion")),
        "artifactKey": calibration.get("artifactKey"),
        "fitCutoffUtc": calibration_fit,
        "source": calibration.get("source"),
        "classification": classification,
        "historicalReference": bool(calibration.get("historicalReference")),
        "diagnosticOnly": diagnostic_only,
        "approximationLabels": list(calibration.get("approximationLabels") or []),
        "approximations": approximations,
        "available": calibration.get("available"),
        "configured": calibration.get("configured"),
        "calibrationStatus": applied.get("calibrationStatus")
        or raw.get("calibrationStatus"),
        "modelVersion": model_version,
        "requestedScoringVersion": (provenance_raw.get("requestedScoringVersion")),
        "requestedScoringVersionMatched": provenance_raw.get(
            "requestedScoringVersionMatched"),
    }
    consumed_evidence = {
        "originSlot": case["originSlot"],
        "knownDateBound": origin_context.get("knownDateBound"),
        "scheduleRevision": origin_context["schedule"]["revisionId"],
        "scheduleKnownFrom": origin_context["schedule"]["knownFrom"],
        "snapshotRevision": origin_context["snapshot"]["revision"],
        "snapshotIssuedAt": origin_context["snapshot"]["issuedAt"],
        "injuryReplayDigest": origin_context["injuries"]["revisionDigest"],
        "injurySelectedAvailability": origin_context["injuries"]["selectedAvailability"],
        "scoringVersion": raw.get("scoringVersion"),
        "scoringProvenance": provenance_raw.get("scoringProvenance"),
        "databaseSha256": origin_context.get("databaseSha256"),
        "evidenceIds": list(origin_context["evidenceIds"]),
    }
    model_components = {
        "calibrationArtifact": {
            "applied": calibration_block["applied"],
            "version": calibration_block["version"],
            "fitCutoff": calibration_fit,
            "source": calibration_block["source"],
        },
        "prefixFits": {
            "fitMode": "retrospective_prefix_fit",
            "knownDateBound": origin_context.get("knownDateBound"),
            "effectiveFitCutoffUtc": known_bound_cutoff,
            "modelProvenance": ro._to_builtin(provenance_raw.get("modelProvenance") or {}),
        },
        "role": applied.get("roleStatus"),
        "matchup": applied.get("matchupStatus"),
        "closing": applied.get("closingStatus"),
        "injury": applied.get("injury"),
    }
    consumed = {
        "originSlot": case["originSlot"],
        "knownDateBound": origin_context.get("knownDateBound"),
        "scheduleRevision": origin_context["schedule"]["revisionId"],
        "scheduleKnownFrom": origin_context["schedule"]["knownFrom"],
        "snapshotRevision": origin_context["snapshot"]["revision"],
        "snapshotIssuedAt": origin_context["snapshot"]["issuedAt"],
        "injuryReplayDigest": origin_context["injuries"]["revisionDigest"],
        "injurySelectedAvailability": origin_context["injuries"]["selectedAvailability"],
        "scoringVersion": raw.get("scoringVersion"),
        "databaseSha256": origin_context.get("databaseSha256"),
        "evidenceIds": list(origin_context["evidenceIds"]),
    }
    base_provenance = {
        "kind": "serving",
        "source": (
            "model.pretip_serving.released_baseline:"
            "ReleasedProductionComparatorProvider+production_forecast"),
        "modelVersion": model_version,
        "calibration": calibration_block,
        "consumedEvidence": consumed,
        "provider": {
            "providerId": raw.get("providerId"),
            "providerVersion": raw.get("providerVersion"),
            "providerKind": raw.get("providerKind"),
            "modelVersion": model_version,
            "sourceFitManifestSha256": baseline_fit_identity.get(
                "sourceFitManifestSha256"),
            "providerDescriptorSha256": pc.sha256_canonical(ro._to_builtin(
                {key: self_value for key, self_value in (
                    ("providerId", raw.get("providerId")),
                    ("providerVersion", raw.get("providerVersion")),
                    ("providerKind", raw.get("providerKind")),
                    ("modelVersion", model_version),
                    ("calibrationMode", calibration_block.get("source")),
                )})),
            "servingMode": "production_equivalent_provider",
        },
        "configuration": {
            "classification": classification,
            "reasons": list(configuration.get("reasons") or []),
            "authoritative": configuration.get("authoritative"),
            "productionEquivalent": configuration.get("productionEquivalent"),
            "diagnosticOnly": diagnostic_only,
            "applied": applied,
            "approximations": approximations,
            "unavailable": unavailable,
        },
        "fitComponents": model_components,
        "originKnown": {
            "officialStatus": official,
            "officialRuleApplied": bool(official),
            "source": "origin_known_durable_injury_replay+schedule_revision+roster_snapshot",
        },
        "caseSeed": int(seed),
        "drawCount": int(draw_count),
        "universeVersion": "origin-universe-1",
    }
    evidence_ids = list(origin_context["evidenceIds"]) + [
        f"artifact:released_baseline:{baseline_fit_identity.get('modelVersion')}",
    ]
    fit_cutoff = effective_fit
    fallback = None
    if official:
        return {
            "status": pc.FORECAST_STATUS_OFFICIAL_ZERO,
            "reason": pc.REASON_OFFICIAL_ZERO,
            "fallback": None,
            "result": _zero_result(draw_count),
            "provenance": {**base_provenance,
                           "officialOverride": {
                               "rule": "official_doubtful_or_out",
                               "applied": True,
                               "officialStatus": official,
                               "providerForecastBasis": raw.get("forecastBasis"),
                           }},
            "fitCutoffUtc": fit_cutoff,
            "evidenceIds": evidence_ids,
            "baselineProviderBasis": raw.get("forecastBasis"),
            "calibrationFitCutoff": calibration_fit,
        }
    basis = raw.get("forecastBasis")
    if basis == "official_status_zero":
        return {
            "status": pc.FORECAST_STATUS_OFFICIAL_ZERO,
            "reason": pc.REASON_OFFICIAL_ZERO,
            "fallback": None,
            "result": _zero_result(draw_count),
            "provenance": {**base_provenance,
                           "officialOverride": {
                               "rule": "official_doubtful_or_out",
                               "applied": False,
                               "officialStatus": official,
                               "providerForecastBasis": basis,
                               "providerExternalZeroOverride": bool(
                                   raw.get("externalZeroOverride")
                                   or raw.get("overrideApplied")),
                           }},
            "fitCutoffUtc": fit_cutoff,
            "evidenceIds": evidence_ids,
            "baselineProviderBasis": basis,
            "calibrationFitCutoff": calibration_fit,
        }
    if basis == "assumes_playing":
        result = _draw_result(raw.get("scoreDraws"), raw.get("minutesDraws"),
                              draw_count)
        coverage = dict(raw.get("coverage") or {})
        coverage_status = str(coverage.get("status") or "usable")
        coverage_reason = coverage.get("reason")
        if result is None:
            return {
                "status": pc.FORECAST_STATUS_ERROR,
                "reason": "error_released_baseline_nonfinite_draws",
                "fallback": None,
                "result": None,
                "provenance": base_provenance,
                "fitCutoffUtc": fit_cutoff,
                "evidenceIds": evidence_ids,
                "calibrationFitCutoff": calibration_fit,
            }
        if coverage_status == "fallback":
            fallback = {
                "source": "released_production_comparator",
                "reason": str(coverage_reason or "DISCIPLINE_PARTIALLY_VERIFIED"),
                "version": model_version,
            }
            return {
                "status": pc.FORECAST_STATUS_FALLBACK,
                "reason": str(coverage_reason or "DISCIPLINE_PARTIALLY_VERIFIED"),
                "fallback": fallback,
                "result": result,
                "provenance": {**base_provenance,
                               "providerCoverage": ro._to_builtin(coverage)},
                "fitCutoffUtc": fit_cutoff,
                "evidenceIds": evidence_ids,
                "calibrationFitCutoff": calibration_fit,
            }
        if coverage_status not in ("usable", None, ""):
            return {
                "status": pc.FORECAST_STATUS_FALLBACK,
                "reason": str(coverage_reason or coverage_status),
                "fallback": {
                    "source": "released_production_comparator",
                    "reason": str(coverage_reason or coverage_status),
                    "version": model_version,
                },
                "result": result,
                "provenance": {**base_provenance,
                               "providerCoverage": ro._to_builtin(coverage)},
                "fitCutoffUtc": fit_cutoff,
                "evidenceIds": evidence_ids,
                "calibrationFitCutoff": calibration_fit,
            }
        return {
            "status": pc.FORECAST_STATUS_ISSUED,
            "reason": None,
            "fallback": None,
            "result": result,
            "provenance": {**base_provenance,
                           "providerCoverage": ro._to_builtin(coverage)},
            "fitCutoffUtc": fit_cutoff,
            "evidenceIds": evidence_ids,
            "calibrationFitCutoff": calibration_fit,
        }
    # Ordinary unavailable outcome: baseline abstains with a distinct reason.
    coverage = dict(raw.get("coverage") or {})
    flags = dict(raw.get("flags") or {})
    reason = _baseline_reason("unavailable", coverage.get("reason"), flags)
    return {
        "status": pc.FORECAST_STATUS_ABSTAINED,
        "reason": reason,
        "fallback": None,
        "result": None,
        "provenance": {**base_provenance,
                       "providerCoverage": ro._to_builtin(coverage),
                       "unavailableReason": (
                           coverage.get("reason") or flags.get("unavailableReason")
                           or "UNAVAILABLE")},
        "fitCutoffUtc": fit_cutoff,
        "evidenceIds": evidence_ids,
        "calibrationFitCutoff": calibration_fit,
    }


def map_candidate_result(result, *, case: dict, official: dict | None,
                         origin_context: dict, recent: dict, seed: int,
                         draw_count: int, rows_used: int,
                         profile: dict | None) -> dict:
    """Map one ``oe.simulate_profile`` result (or official override) to a prediction."""
    profile_payload = profile or {}
    metadata = dict(profile_payload.get("onlineRoleMetadata")
                    or profile_payload.get("metadata") or {})
    calibration = {
        "applied": False,
        "reason": "pinned Task 2 artifact, uncalibrated",
        "source": "none",
        "version": None,
        "fitCutoffUtc": recent["priorFitCutoffUtc"],
        "artifactVersion": RECENT_ARTIFACT_VERSION,
        "priorPoolBlock": RECENT_PRIOR_BLOCK,
        "priorPoolSha256": recent["priorPoolSha256"],
        "tuningSha256": recent["tuningSha256"],
        "note": (
            "recent_workload is the uncalibrated Task 2 reference arm; no "
            "prospective refit and no post-hoc calibration are applied."),
    }
    consumed = {
        "originSlot": case["originSlot"],
        "knownDateBound": origin_context.get("knownDateBound"),
        "scheduleRevision": origin_context["schedule"]["revisionId"],
        "scheduleKnownFrom": origin_context["schedule"]["knownFrom"],
        "snapshotRevision": origin_context["snapshot"]["revision"],
        "snapshotIssuedAt": origin_context["snapshot"]["issuedAt"],
        "injuryReplayDigest": origin_context["injuries"]["revisionDigest"],
        "injurySelectedAvailability": origin_context["injuries"]["selectedAvailability"],
        "scoringVersion": SCORING_REVISION,
        "databaseSha256": origin_context.get("databaseSha256"),
        "evidenceIds": list(origin_context["evidenceIds"]),
    }
    fit_components = {
        "recent": {
            "artifactVersion": RECENT_ARTIFACT_VERSION,
            "armLabel": RECENT_ARM_LABEL,
            "priorPoolBlock": RECENT_PRIOR_BLOCK,
            "priorPoolSha256": recent["priorPoolSha256"],
            "priorFitCutoffUtc": recent["priorFitCutoffUtc"],
            "priorThrough": recent["priorThrough"],
            "tuningSha256": recent["tuningSha256"],
            "recentParamsSha256": pc.sha256_canonical(recent["params"]),
            "simulator": RECENT_SIMULATOR,
            "refit": False,
        },
        "fallback": {
            "priorSource": metadata.get("priorSource"),
            "rowsUsed": rows_used,
            "leaguePoolFallback": bool(rows_used == 0),
            "fallbackPolicy": (
                "No personal played history: build_recent_profile falls back "
                "to the retained prior pool's league/rookie donor templates; "
                "profile is None only when no donor templates exist (abstained)."),
        },
    }
    base_provenance = {
        "kind": "serving",
        "source": (
            "model.pretip_serving.recent_workload:Task 2 pinned "
            "build_recent_profile + simulate_profile"),
        "modelVersion": RECENT_ARTIFACT_VERSION,
        "calibration": calibration,
        "consumedEvidence": consumed,
        "fitComponents": fit_components,
        "profile": {
            "rowsUsed": rows_used,
            "priorSource": metadata.get("priorSource"),
            "mHat": metadata.get("mHat"),
            "sigma": metadata.get("sigma"),
            "priorMinutesMean": metadata.get("priorMinutesMean"),
            "exposureWeight": metadata.get("exposureWeight"),
            "rateExposureMinutes": metadata.get("rateExposureMinutes"),
            "returnCase": metadata.get("returnCase"),
            "fallbackUsed": bool(rows_used == 0),
        },
        "originKnown": {
            "officialStatus": official,
            "officialRuleApplied": bool(official),
            "source": "origin_known_durable_injury_replay+schedule_revision+roster_snapshot",
        },
        "caseSeed": int(seed),
        "drawCount": int(draw_count),
        "universeVersion": "origin-universe-1",
    }
    evidence_ids = list(origin_context["evidenceIds"]) + [
        f"artifact:recent_workload:{RECENT_ARTIFACT_VERSION}",
    ]
    fit_cutoff = recent["priorFitCutoffUtc"]
    if official:
        return {
            "status": pc.FORECAST_STATUS_OFFICIAL_ZERO,
            "reason": pc.REASON_OFFICIAL_ZERO,
            "fallback": None,
            "result": _zero_result(draw_count),
            "provenance": {**base_provenance,
                           "officialOverride": {
                               "rule": "official_doubtful_or_out",
                               "applied": True,
                               "officialStatus": official,
                               "profileComputed": profile is not None,
                           }},
            "fitCutoffUtc": fit_cutoff,
            "evidenceIds": evidence_ids,
        }
    if result is None:
        return {
            "status": pc.FORECAST_STATUS_ABSTAINED,
            "reason": "abstained_no_profile_templates",
            "fallback": None,
            "result": None,
            "provenance": base_provenance,
            "fitCutoffUtc": fit_cutoff,
            "evidenceIds": evidence_ids,
        }
    basis = str(result.get("forecastBasis") or "unavailable")
    if basis == "assumes_playing":
        draws = _draw_result(result.get("_draws"), result.get("_minutesDraws"),
                             draw_count)
        if draws is None:
            return {
                "status": pc.FORECAST_STATUS_ERROR,
                "reason": "error_recent_workload_nonfinite_draws",
                "fallback": None,
                "result": None,
                "provenance": base_provenance,
                "fitCutoffUtc": fit_cutoff,
                "evidenceIds": evidence_ids,
            }
        return {
            "status": pc.FORECAST_STATUS_ISSUED,
            "reason": None,
            "fallback": None,
            "result": draws,
            "provenance": {**base_provenance,
                           "reasonCodes": list(result.get("reasonCodes") or [])},
            "fitCutoffUtc": fit_cutoff,
            "evidenceIds": evidence_ids,
        }
    codes = [str(code) for code in (result.get("reasonCodes") or [])]
    reason = "abstained_" + (codes[0].lower() if codes else "unavailable")
    return {
        "status": pc.FORECAST_STATUS_ABSTAINED,
        "reason": reason,
        "fallback": None,
        "result": None,
        "provenance": {**base_provenance, "reasonCodes": codes},
        "fitCutoffUtc": fit_cutoff,
        "evidenceIds": evidence_ids,
    }


def predict_case(server: PretipServer, row: dict, *, origin_context: dict,
                 baseline_fit_identity: dict) -> dict:
    """Run both arms for one eligible universe row from the same origin inputs."""
    origin_iso = origin_context["origin"]
    case = case_from_universe_row(row)
    seed = case_seed(case)
    weights = dict(origin_context["weights"])
    evidence = server.origin_evidence(origin_iso)
    official = official_status(evidence, case["gameId"], case["playerId"])
    target_day = case["targetDate"]
    team = row.get("team")

    # -- released_baseline -------------------------------------------------
    try:
        provider_case = _baseline_provider_case(row, case, origin_iso, weights)
        raw = server.provider.predict(
            provider_case, draw_count=server.draw_count, seed=seed,
            scoring_weights=weights)
        baseline = map_baseline_raw(
            raw, case=case, official=official, origin_context=origin_context,
            seed=seed, draw_count=server.draw_count,
            baseline_fit_identity=baseline_fit_identity)
    except Exception as error:  # noqa: BLE001 - explicit per-case failure row
        if official is not None:
            fallback_prov = {
                "kind": "serving",
                "source": "model.pretip_serving.released_baseline:official_rule",
                "modelVersion": BASELINE_MODEL_VERSION,
                "calibration": {
                    "applied": False,
                    "reason": "official_status_zero_short_circuit",
                    "fitCutoffUtc": None,
                    "classification": None,
                    "historicalReference": False,
                    "diagnosticOnly": False,
                    "approximations": [],
                },
                "consumedEvidence": {
                    "originSlot": case["originSlot"],
                    "evidenceIds": list(origin_context["evidenceIds"]),
                },
                "originKnown": {"officialStatus": official,
                                "officialRuleApplied": True},
                "providerError": f"{type(error).__name__}: {error}",
            }
            baseline = {
                "status": pc.FORECAST_STATUS_OFFICIAL_ZERO,
                "reason": pc.REASON_OFFICIAL_ZERO,
                "fallback": None,
                "result": _zero_result(server.draw_count),
                "provenance": fallback_prov,
                "fitCutoffUtc": _date_start_utc(
                    origin_context.get("knownDateBound")),
                "evidenceIds": list(origin_context["evidenceIds"]) + [
                    f"artifact:released_baseline:{BASELINE_MODEL_VERSION}"],
            }
        else:
            baseline = {
                "status": pc.FORECAST_STATUS_ERROR,
                "reason": f"error_released_baseline:{type(error).__name__}",
                "fallback": None,
                "result": None,
                "provenance": {
                    "kind": "serving",
                    "source": "model.pretip_serving.released_baseline",
                    "modelVersion": BASELINE_MODEL_VERSION,
                    "calibration": {
                        "applied": False,
                        "reason": "provider_exception",
                        "fitCutoffUtc": None,
                        "classification": None,
                        "historicalReference": False,
                        "diagnosticOnly": False,
                        "approximations": [],
                    },
                    "consumedEvidence": {
                        "originSlot": case["originSlot"],
                        "evidenceIds": list(origin_context["evidenceIds"]),
                    },
                    "error": f"{type(error).__name__}: {error}",
                },
                "fitCutoffUtc": _date_start_utc(
                    origin_context.get("knownDateBound")),
                "evidenceIds": list(origin_context["evidenceIds"]) + [
                    f"artifact:released_baseline:{BASELINE_MODEL_VERSION}"],
            }

    # -- recent_workload ---------------------------------------------------
    rows_used = 0
    profile = None
    try:
        if official is None:
            histories = evidence.get("histories") or {}
            rows_all = oe._played_rows(histories.get(str(case["playerId"]), []),
                                       target_day)
            rows_used = len(rows_all)
            profile = oe.build_recent_profile(
                rows_all, target_day, team, server.recent["priorPool"],
                server.recent["params"], arm_label=RECENT_ARM_LABEL)
        result = None
        if official is None and profile is not None:
            result = oe.simulate_profile(
                profile, player_id=str(case["playerId"]), team=team,
                game={"gameId": case["gameId"], "targetDate": target_day},
                weights=weights, seed=seed)
        candidate = map_candidate_result(
            result, case=case, official=official, origin_context=origin_context,
            recent=server.recent, seed=seed, draw_count=server.draw_count,
            rows_used=rows_used, profile=profile)
    except Exception as error:  # noqa: BLE001 - explicit per-case failure row
        if official is not None:
            candidate = {
                "status": pc.FORECAST_STATUS_OFFICIAL_ZERO,
                "reason": pc.REASON_OFFICIAL_ZERO,
                "fallback": None,
                "result": _zero_result(server.draw_count),
                "provenance": {
                    "kind": "serving",
                    "source": "model.pretip_serving.recent_workload:official_rule",
                    "modelVersion": RECENT_ARTIFACT_VERSION,
                    "calibration": {
                        "applied": False,
                        "reason": "official_status_zero_short_circuit",
                        "source": "none",
                        "version": None,
                        "fitCutoffUtc": server.recent["priorFitCutoffUtc"],
                    },
                    "consumedEvidence": {
                        "originSlot": case["originSlot"],
                        "evidenceIds": list(origin_context["evidenceIds"]),
                    },
                    "originKnown": {"officialStatus": official,
                                    "officialRuleApplied": True},
                    "error": f"{type(error).__name__}: {error}",
                },
                "fitCutoffUtc": server.recent["priorFitCutoffUtc"],
                "evidenceIds": list(origin_context["evidenceIds"]) + [
                    f"artifact:recent_workload:{RECENT_ARTIFACT_VERSION}"],
            }
        else:
            candidate = {
                "status": pc.FORECAST_STATUS_ERROR,
                "reason": f"error_recent_workload:{type(error).__name__}",
                "fallback": None,
                "result": None,
                "provenance": {
                    "kind": "serving",
                    "source": "model.pretip_serving.recent_workload",
                    "modelVersion": RECENT_ARTIFACT_VERSION,
                    "calibration": {
                        "applied": False,
                        "reason": "candidate_exception",
                        "source": "none",
                        "version": None,
                        "fitCutoffUtc": server.recent["priorFitCutoffUtc"],
                    },
                    "consumedEvidence": {
                        "originSlot": case["originSlot"],
                        "evidenceIds": list(origin_context["evidenceIds"]),
                    },
                    "error": f"{type(error).__name__}: {error}",
                },
                "fitCutoffUtc": server.recent["priorFitCutoffUtc"],
                "evidenceIds": list(origin_context["evidenceIds"]) + [
                    f"artifact:recent_workload:{RECENT_ARTIFACT_VERSION}"],
            }

    return {
        "case": case,
        "caseKey": case["caseKey"],
        "seed": seed,
        "officialStatus": official,
        "arms": {
            BASELINE_ARM: baseline,
            CANDIDATE_ARM: candidate,
        },
    }


def build_slot_predictions(server: PretipServer, *, origin,
                           slot_name=PRIMARY_SLOT, offset_hours=None,
                           universe=None) -> dict:
    """Enumerate (or accept) a slot universe and predict both arms for every case.

    ``universe`` may be supplied for tests/fixtures; when omitted the
    origin-known universe is enumerated from the server evidence.  Every
    eligible case receives an explicit prediction for both arms (issued,
    fallback, official zero, abstained or error); no case is silently skipped.
    """
    origin_iso = pc.iso_utc(origin)
    slot = server.enumerate_universe(origin_iso, slot_name=slot_name,
                                     offset_hours=offset_hours)
    context = server.origin_context(origin_iso)
    baseline_identity = server.baseline_fit_identity()
    rows = list(universe) if universe is not None else list(slot["universe"])
    predictions = {arm: {} for arm in ARMS}
    case_meta = {}
    for row in rows:
        case = case_from_universe_row(row)
        case_key = case["caseKey"]
        case_meta[case_key] = {
            "caseKey": case_key,
            "gameId": case["gameId"],
            "playerId": case["playerId"],
            "targetDate": case["targetDate"],
            "scheduledOriginUtc": case["scheduledOriginUtc"],
            "scheduledTipoffUtc": case.get("scheduledTipoffUtc"),
            "team": row.get("team"),
            "teamAbbr": row.get("teamAbbr"),
            "opponent": row.get("opponent"),
            "opponentAbbr": row.get("opponentAbbr"),
            "homeAway": row.get("homeAway"),
        }
        outcome = predict_case(server, row, origin_context=context,
                               baseline_fit_identity=baseline_identity)
        for arm in ARMS:
            predictions[arm][case_key] = outcome["arms"][arm]
    return {
        "schemaVersion": "prospective-2027-slot-predictions-1",
        "origin": origin_iso,
        "originSlot": slot["originSlot"],
        "slotName": slot_name,
        "offsetHours": slot["offsetHours"],
        "scheduledOriginUtc": origin_iso,
        "scheduledTipoffUtc": slot["scheduledTipoffUtc"],
        "targetDates": slot["targetDates"],
        "scheduleRevision": slot["scheduleRevision"],
        "scheduleKnownFrom": slot["scheduleKnownFrom"],
        "schedulePayloadHash": slot["schedulePayloadHash"],
        "games": slot["games"],
        "excludedGames": slot["excludedGames"],
        "unknownCandidates": slot["unknownCandidates"],
        "universe": rows,
        "universeStatuses": slot["universeStatuses"],
        "universeRevisions": slot["universeRevisions"],
        "eligibleCaseCount": len(rows),
        "caseMeta": case_meta,
        "arms": list(ARMS),
        "predictions": predictions,
        "evidenceIds": list(slot["evidenceIds"]),
        "originContext": context,
        "baselineFitIdentity": baseline_identity,
        "baselineFitSha256": pc.sha256_canonical(baseline_identity),
        "recentFitIdentity": server.recent["fitIdentity"],
        "recentFitSha256": server.recent["fitSha256"],
        "recentFitCutoffUtc": server.recent["priorFitCutoffUtc"],
        "recentArtifacts": {
            "tuningSha256": server.recent["tuningSha256"],
            "priorPoolSha256": server.recent["priorPoolSha256"],
            "priorPoolMetaSha256": server.recent["priorPoolMetaSha256"],
            "priorPoolBlock": server.recent["priorPoolBlock"],
            "priorFitCutoffUtc": server.recent["priorFitCutoffUtc"],
        },
        "sourceCutoffUtc": slot["sourceCutoffUtc"],
        "knownDateBound": slot["knownDateBound"],
        "databaseSha256": server.database_sha256,
        "scoringWeights": dict(context["weights"]),
        "scoringRevision": SCORING_REVISION,
        "drawCount": server.draw_count,
        "caseSeedRule": (
            "Task 2 rule: model.ml_features.case_seed(origin="
            "scheduledOriginUtc, target_date=targetDate, game_id=gameId, "
            "player_id=playerId, scoring_version=scoringRevision); identical "
            "seed for both arms; aligned drawIds 0..319"),
    }


def records_from_predictions(slot_predictions: dict, manifest: dict, *,
                             actual_issue_utc, consumed_source_cutoff_utc=None,
                             monotonic_started=None, monotonic_ended=None,
                             extra_slot_provenance=None,
                             diagnostic_capture=False, clock_mode="live",
                             audited_timing_override=False,
                             issue_source=None) -> list[dict]:
    """Build immutable contract records for one slot from slot predictions.

    All records in one slot publication share the actual wall-clock issue time
    supplied here; when it postdates the origin-known tipoff each record is
    explicitly flagged ``lateIssuance: true`` (never retro-edited).

    Fix 1 evidence contract:

    * ``actual_issue_utc`` is the pre-write issue evidence.  Live publication
      always supplies a real wall-clock value; fixture-clock/audited-override
      captures are diagnostic (``diagnostic=True``,
      ``provenance.kind='retrospective_diagnostic'``) and never release-eligible.
    * The real post-append commit time is measured after these immutable rows
      are appended and is recorded separately in the capture-manifest slot and
      staging publication (the grader's ``_record_commit_evidence`` fallback);
      records never carry pre-append commit keys.
    * Strict pre-tip cutoff: issue at or after the origin-known tipoff is
      flagged ``lateIssuance=true`` (the grader excludes ``>= tipoff``).
    """
    actual_iso = pc.iso_utc(actual_issue_utc)
    actual_dt = pc.parse_utc(actual_iso)
    origin_slot = slot_predictions["originSlot"]
    diagnostic_capture = bool(diagnostic_capture)
    clock_mode = str(clock_mode or "live")
    issue_source = issue_source or (
        "fixture_clock" if clock_mode == "fixture" else "live_wall_clock")
    records = []
    for row in slot_predictions["universe"]:
        case = case_from_universe_row(row)
        case_key = case["caseKey"]
        tipoff_iso = case.get("scheduledTipoffUtc")
        if not tipoff_iso:
            raise PretipServingError(
                f"universe row {case_key!r} has no origin-known tipoff")
        # Strict pre-tip cutoff: issue at or after the tipoff is late.
        late = actual_dt >= pc.parse_utc(tipoff_iso)
        for arm in ARMS:
            prediction = slot_predictions["predictions"][arm].get(case_key)
            if prediction is None:
                prediction = {
                    "status": pc.FORECAST_STATUS_ERROR,
                    "reason": f"error_missing_prediction_{arm}",
                    "fallback": None,
                    "result": None,
                    "provenance": {
                        "kind": "serving",
                        "source": "model.pretip_serving",
                        "modelVersion": "unknown",
                        "calibration": {"applied": False,
                                        "reason": "missing_prediction"},
                        "consumedEvidence": {"originSlot": origin_slot},
                    },
                    "fitCutoffUtc": None,
                    "evidenceIds": list(slot_predictions["evidenceIds"]),
                }
            provenance = dict(prediction.get("provenance") or {})
            if diagnostic_capture:
                provenance["kind"] = "retrospective_diagnostic"
                provenance["captureClockMode"] = clock_mode
                provenance["auditedTimingOverride"] = bool(
                    audited_timing_override)
                provenance["diagnosticCapture"] = True
            consumed = dict(provenance.get("consumedEvidence") or {})
            consumed["publication"] = {
                "actualIssueUtc": actual_iso,
                "originSlot": origin_slot,
                "scheduledOriginUtc": case["scheduledOriginUtc"],
                "slotOffsetHours": slot_predictions["offsetHours"],
                "withinPublicationWindow": pc.within_publication_window(
                    actual_iso, case["scheduledOriginUtc"]),
                "beforeVerifiedTipoff": not late,
                "lateIssuance": bool(late),
                "clockMode": clock_mode,
                "diagnosticCapture": diagnostic_capture,
                "auditedTimingOverride": bool(audited_timing_override),
                "consumedSourceCutoffUtc": (
                    pc.iso_utc(consumed_source_cutoff_utc)
                    if consumed_source_cutoff_utc is not None else None),
                "wallClockUtc": actual_iso,
                "monotonicStartedSeconds": monotonic_started,
                "monotonicEndedSeconds": monotonic_ended,
                "elapsedMonotonicSeconds": (
                    round(float(monotonic_ended - monotonic_started), 6)
                    if monotonic_started is not None
                    and monotonic_ended is not None else None),
            }
            provenance["consumedEvidence"] = consumed
            provenance["timing"] = {
                "actualIssueUtc": actual_iso,
                "clockMode": clock_mode,
                "issueSource": issue_source,
                "diagnosticCapture": diagnostic_capture,
                "auditedTimingOverride": bool(audited_timing_override),
                "commitEvidence": "capture-manifest.slot.actualCommitUtc",
                "note": (
                    "pre-write issue evidence only; the post-append commit is "
                    "recorded in the capture-manifest slot and staging "
                    "publication after the atomic store append"),
            }
            if extra_slot_provenance:
                for key, value in extra_slot_provenance.items():
                    if key not in provenance:
                        provenance[key] = value
            consumed_cutoff = consumed_source_cutoff_utc
            if consumed_cutoff is None:
                consumed_cutoff = slot_predictions.get("sourceCutoffUtc")
            if consumed_cutoff is None:
                consumed_cutoff = case["scheduledOriginUtc"]
            consumed_cutoff = pc.iso_utc(consumed_cutoff)
            cutoff_dt = pc.parse_utc(consumed_cutoff)
            origin_dt = pc.parse_utc(case["scheduledOriginUtc"])
            if cutoff_dt > origin_dt:
                raise PretipServingError(
                    f"consumed source cutoff {consumed_cutoff} postdates the "
                    f"scheduled origin {case['scheduledOriginUtc']}")
            if cutoff_dt > actual_dt:
                raise PretipServingError(
                    f"consumed source cutoff {consumed_cutoff} postdates the "
                    f"actual issue time {actual_iso}")
            extra = {"lateIssuance": True} if late else None
            record = pc.build_forecast_record(
                manifest=manifest,
                case=case,
                arm=arm,
                forecastRevision=1,
                actualIssueUtc=actual_iso,
                verifiedTipoffUtc=tipoff_iso,
                scheduleRevision=slot_predictions["scheduleRevision"],
                fitCutoffUtc=prediction.get("fitCutoffUtc"),
                consumedSourceCutoffUtc=consumed_cutoff,
                evidenceIds=list(prediction.get("evidenceIds")
                                 or slot_predictions["evidenceIds"]),
                provenance=provenance,
                status=prediction["status"],
                reason=prediction.get("reason"),
                result=prediction.get("result"),
                fallback=prediction.get("fallback"),
                diagnostic=diagnostic_capture,
                extra=extra,
            )
            records.append(record)
    records.sort(key=lambda item: (item["case"]["gameId"],
                                   item["case"]["playerId"], item["arm"]))
    return records


def summarize_records(records) -> dict:
    """Compact per-arm status counts for one published slot."""
    counts: dict[str, dict[str, int]] = {}
    for record in records:
        arm = str(record.get("arm"))
        status = str(record.get("status"))
        counts.setdefault(arm, {})
        counts[arm][status] = counts[arm].get(status, 0) + 1
    return {arm: dict(sorted(values.items())) for arm, values in sorted(counts.items())}
