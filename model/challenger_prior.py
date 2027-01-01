"""Comparable-player opening-role prior adapter (Part II.1 challenger).

This module implements a **partially pooled opening-role prior** for the
prospective-2027 Part II.1 experiment and compares it with the current broad
rookie/return/league prior in :mod:`model.online_role_eval` (``oe``).

What it does
------------

* :func:`fit_challenger_prior` fits a self-contained, JSON-serialisable prior
  artifact on data strictly before a cutoff day.  It reuses ``oe.fit_prior_pool``
  for the broad parent pools so the donor universe is identical to the broad
  arm, and additionally records per-stratum sufficient statistics for
  comparable-player strata keyed by origin-known **position**, **age band** and
  **verified draft band**.
* :func:`resolve_prior` applies effective sample-size shrinkage (learned on
  earlier development folds) to produce the prior mean/std minutes, per-minute
  opportunity rates and shooting conversion for a case.  Missing covariates or
  unsupported strata fall back through a documented chain to the broad
  rookie / role / league parent prior.
* :func:`build_challenger_profile` converts a resolved prior back into the
  exact ``oe`` prior-pool shape and calls ``oe.build_pooled_profile`` so the
  challenge arm uses the **same update rule** as the broad arm.  Only the prior
  source differs and a cold-start dispersion adjustment may be applied through
  the ``sigma`` parameters (see below).
* :func:`simulate_challenger_profile` is a thin wrapper around
  ``oe.simulate_profile``; the diagnostic driver calls ``oe.simulate_profile``
  for both arms with the same case seed and 320 aligned draws.

Covariate provenance and no-look-ahead
--------------------------------------

The archived bio file (``player-bios/bios.jsonl.gz``) was fetched after the
Task 2 replay window.  Only **static, pre-tip-valid** fields are stored in the
artifact and read for a forecast case:

* ``birthdate`` -> age at target date (used only if the birthdate precedes the
  target date);
* ``draftYear`` / ``draftRound`` / ``draftNumber`` / ``draftStatus`` -> draft
  band, used only if the draft is verified to have occurred before the origin
  (``draftYear`` draft completed by June 30 strictly before the target day) or
  the player is recorded as undrafted.

The artifact never stores or reads ``seasons``, ``toYear``, ``teamId``,
``firstSeasonYear`` or the fetch timestamps for a case covariate.  The broad
rookie donor pool (identical to Task 2) is built from final rows strictly
before the cutoff; ``firstSeasonYear`` is used only there to identify which
historical donor players were true rookies, exactly as ``oe.fit_prior_pool``
does for the broad arm.

Position is accepted through an explicit origin-known ``position_map`` (or per
case argument).  No origin-known position source exists in the Task 2 replay
data, so retrospective diagnostics report 0% position coverage and fall back to
position-agnostic (age, draft) strata; unit tests exercise the position path.

Shrinkage parameterisation
--------------------------

For a stratum with raw donor weights ``w_i = 0.5 ** (age_days / half_life)``:

* minutes mean: ``(sum w_i m_i + kappaMinutes * parent_mean) /
  (sum w_i + kappaMinutes)``; variance is the matching two-component mixture
  variance around the shrunk mean;
* per-minute opportunity rates: exposure-weighted stratum rate shrunk to the
  parent rate with ``kappaRateMinutes`` minutes of parent exposure;
* shooting conversion: attempt-weighted stratum percentage shrunk to the
  parent percentage with ``kappaConversionAttempts`` parent attempts;
* ``coldStartSigmaScale`` adds prior-dispersion uncertainty for cold starts:
  ``sigma^2 += (coldStartSigmaScale * prior_std * cold_fraction)^2`` where
  ``cold_fraction = n_min / (exposure + n_min)`` and ``n_min`` is the update
  rule's prior-games weight.  With the default ``0.0`` the sigma is identical
  to the broad arm.

All four values are learned on earlier development folds by the diagnostic
driver; defaults here are neutral fallbacks for unit tests and callers that do
not tune.

Update-rule versioning (Fix 5)
------------------------------

The shared update rule in :func:`model.online_role_eval.build_pooled_profile`
now contributes the prior pseudo-exposure exactly once for zero-history
profiles (``online-role-eval-2``, rule ``v2_single_empty``).  This adapter
inherits that corrected rule by default; ``build_challenger_profile`` accepts
``prior_update_rule`` and forwards it unchanged to ``oe`` for explicit
legacy reproduction of the archived ``online-role-eval-1`` predictions
(``v1_double_empty``).  The prior artifact schema/fit is unaffected, so
``PRIOR_VERSION`` stays ``opening-role-prior-1`` and the fitted artifacts are
byte-identical under both rules; only zero-history profile rates/counts change.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import tempfile
from datetime import date
from pathlib import Path

import numpy as np

from . import form, online_role_eval as oe

PRIOR_VERSION = "opening-role-prior-1"
DEFAULT_HALF_LIFE_DAYS = 45.0
DEFAULT_TEMPLATE_ROWS = 24
DEFAULT_MIN_STRATUM_PLAYERS = 2
DEFAULT_MIN_STRATUM_WEIGHTED_ROWS = 2.0
DEFAULT_MIN_STRATUM_EXPOSURE_MINUTES = 30.0
# Neutral defaults; the diagnostic driver tunes these on development folds.
DEFAULT_SHRINKAGE = {
    "kappaMinutes": 5.0,
    "kappaRateMinutes": 180.0,
    "kappaConversionAttempts": 100.0,
    "coldStartSigmaScale": 0.0,
}
SHRINKAGE_KEYS = tuple(DEFAULT_SHRINKAGE)

AGE_BANDS = ("<=20", "21-22", "23-24", "25-27", "28+")
DRAFT_BANDS = ("top3", "lottery", "late_first", "second", "undrafted")
POSITIONS = ("G", "F", "C")
RATE_STATS = ("fga2", "fga3", "fta", "ast", "oreb", "dreb", "stl", "blk", "tov")
SHOT_TYPES = ("fg2", "fg3", "ft")
_ROW_COUNT_KEYS = (
    "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
    "ast", "stl", "blk", "tov", "pf", "tf", "ff",
)
_ATTEMPT_KEY = {"fg2": "fga2", "fg3": "fga3", "ft": "fta"}
_MAKE_KEY = {"fg2": "fg2m", "fg3": "fg3m", "ft": "ftm"}
_STATIC_BIO_FIELDS = ("birthdate", "draftYear", "draftRound", "draftNumber",
                      "draftStatus")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _date(value) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _round(value, digits=8):
    if value is None:
        return None
    return round(float(value), digits)


def _normalize_position(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip().upper()
    if not text:
        return None
    if text in ("G", "PG", "SG", "GUARD"):
        return "G"
    if text in ("F", "SF", "PF", "FORWARD"):
        return "F"
    if text in ("C", "CENTER"):
        return "C"
    # Sleeper-style "G-F"/"F-C" hybrids map to their first listed position.
    for part in text.replace("/", "-").split("-"):
        part = part.strip()
        if part in ("G", "PG", "SG"):
            return "G"
        if part in ("F", "SF", "PF"):
            return "F"
        if part in ("C",):
            return "C"
    return None


def age_band(age_years) -> str | None:
    """Band fractional age in years: <=20 means under 21, 21-22 means 21-22.99, etc."""
    if age_years is None:
        return None
    age = float(age_years)
    if age < 21.0:
        return "<=20"
    if age < 23.0:
        return "21-22"
    if age < 25.0:
        return "23-24"
    if age < 28.0:
        return "25-27"
    return "28+"


def draft_completed_before(draft_year, day) -> bool:
    """True when a draft in ``draft_year`` is known to precede ``day``.

    The NBA draft is held in June.  Requiring June 30 strictly before the
    target/origin day is a conservative pre-tip verification: a draft class
    that ends after the forecast day can never enter a forecast covariate.
    """
    day = _date(day)
    try:
        year = int(draft_year)
    except (TypeError, ValueError):
        return False
    try:
        completed = date(year, 6, 30)
    except ValueError:
        return False
    return completed < day


def draft_band_from_bio(bio, as_of_day) -> tuple[str | None, bool]:
    """Return ``(draft_band, verified_pre_tip)`` from static bio fields.

    ``undrafted`` is a static known band (no draft occurred); missing draft
    data returns ``(None, False)`` and the caller falls back to age-only or
    broad strata.  Drafted players are only banded when the draft completed
    strictly before ``as_of_day``.
    """
    bio = bio or {}
    status = bio.get("draftStatus")
    draft_year = bio.get("draftYear")
    draft_round = bio.get("draftRound")
    draft_number = bio.get("draftNumber")
    if str(status or "").strip().lower() == "undrafted":
        return "undrafted", True
    if draft_year is None or draft_round is None or draft_number is None:
        return None, False
    if not draft_completed_before(draft_year, as_of_day):
        return None, False
    try:
        round_number = int(draft_round)
        pick_number = int(draft_number)
    except (TypeError, ValueError):
        return None, False
    if round_number == 1:
        if pick_number <= 3:
            return "top3", True
        if pick_number <= 14:
            return "lottery", True
        if pick_number <= 30:
            return "late_first", True
        return "second", True
    if round_number >= 2 or pick_number > 30:
        return "second", True
    return None, False


def load_bios_evidence(path) -> dict[str, dict]:
    """Load static pre-tip bio fields from the archived bio JSONL.

    Returns ``{playerId: {birthdate, draftYear, draftRound, draftNumber,
    draftStatus}}``.  Career-range fields (``seasons``, ``toYear``,
    ``firstSeasonYear``, ``teamId``, fetch metadata) are deliberately dropped
    and never enter a case forecast covariate.
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    result: dict[str, dict] = {}
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            pid = str(row.get("playerId"))
            result[pid] = {key: row.get(key) for key in _STATIC_BIO_FIELDS}
    return result


def _load_positions(position_map) -> dict[str, str]:
    if position_map is None:
        return {}
    if isinstance(position_map, (str, Path)):
        payload = json.loads(Path(position_map).read_text(encoding="utf-8"))
    else:
        payload = dict(position_map)
    # Accept either {playerId: position} or {"players": {...}}.
    if "players" in payload and isinstance(payload["players"], dict):
        payload = payload["players"]
    result = {}
    for pid, value in payload.items():
        normalized = _normalize_position(value)
        if normalized:
            result[str(pid)] = normalized
    return result


def case_covariates(prior, player_id, target_day, position=None) -> dict:
    """Resolve pre-tip covariates for one case from static artifact fields.

    Only ``birthdate`` and static draft fields are read; the stored
    ``firstSeasonYear``/career-range fields do not exist in the artifact and
    are ignored even if a caller injects them.
    """
    target_day = _date(target_day)
    pid = None if player_id is None else str(player_id)
    bios = prior.get("bios") or {}
    bio = bios.get(pid) or {}
    stored_positions = prior.get("positions") or {}
    raw_position = position if position is not None else stored_positions.get(pid)
    normalized_position = _normalize_position(raw_position)
    if normalized_position is None:
        position_source = None
    elif position is not None:
        position_source = "case_position_argument"
    else:
        position_source = "artifact_origin_known_positions"

    age_years = None
    age_source = None
    birthdate = bio.get("birthdate")
    if birthdate:
        try:
            born = date.fromisoformat(str(birthdate)[:10])
        except ValueError:
            born = None
        if born is not None and born < target_day:
            age_years = (target_day - born).days / 365.25
            age_source = "bio_birthdate_static"

    draft_band, draft_verified = draft_band_from_bio(bio, target_day)
    draft_source = None
    if draft_band is not None:
        draft_source = "bio_draft_static_pretip"
    fields_used = []
    if age_source:
        fields_used.append("birthdate")
    if draft_source:
        fields_used.extend(["draftStatus"] if draft_band == "undrafted" else [
            "draftYear", "draftRound", "draftNumber", "draftStatus"])
    return {
        "playerId": pid,
        "targetDate": target_day.isoformat(),
        "position": normalized_position,
        "positionSource": position_source,
        "positionCoverage": normalized_position is not None,
        "ageYears": _round(age_years, 4),
        "ageBand": age_band(age_years),
        "ageSource": age_source,
        "draftBand": draft_band,
        "draftVerifiedPreTip": bool(draft_verified),
        "draftSource": draft_source,
        "fieldsUsed": fields_used,
    }


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


def _raw_recency_weights(rows, cutoff_day, half_life_days):
    cutoff = _date(cutoff_day)
    weights = []
    for row in rows:
        age_days = max(0, (cutoff - _date(row.get("date"))).days)
        weights.append(0.5 ** (age_days / max(float(half_life_days), 1e-6)))
    return np.asarray(weights, dtype=float)


def _compact_donor_row(row, weight, age, draft, position) -> dict:
    quarter = row.get("quarter")
    shape = [0.0, 0.0, 0.0, 0.0, 0.0]
    if isinstance(quarter, list):
        for index in range(min(5, len(quarter))):
            shape[index] = round(float((quarter[index] or {}).get("seconds", 0)
                                       or 0), 3)
    return {
        "player": str(row.get("player")),
        "game": str(row.get("game") or ""),
        "date": str(row.get("date"))[:10],
        "team": None if row.get("team") is None else str(row.get("team")),
        "min": round(float(row.get("min", 0) or 0), 3),
        "counts": [int(row.get(key, 0) or 0) for key in _ROW_COUNT_KEYS],
        "quarterSeconds": shape,
        "weight": round(float(weight), 8),
        "ageBand": age,
        "draftBand": draft,
        "position": position,
    }


def reconstruct_donor_rows(compact_rows) -> list[dict]:
    """Expand compact artifact donor rows into ``oe`` template rows."""
    rows = []
    for compact in compact_rows or []:
        row = {
            "player": str(compact.get("player")),
            "game": str(compact.get("game") or ""),
            "date": str(compact.get("date"))[:10],
            "team": compact.get("team"),
            "min": float(compact.get("min", 0) or 0),
            "status": "played",
        }
        for key, value in zip(_ROW_COUNT_KEYS, compact.get("counts") or []):
            row[key] = int(value or 0)
        shape = list(compact.get("quarterSeconds") or [])
        row["quarter"] = [
            {"seconds": float(shape[index]) if index < len(shape) else 0.0,
             "attempts": [0, 0, 0], "makes": [0, 0, 0]}
            for index in range(5)
        ]
        rows.append(row)
    return rows


def _empty_stats() -> dict:
    return {
        "weightedRows": 0.0,
        "weightedMinutes": 0.0,
        "weightedMinutesSq": 0.0,
        "exposureMinutes": 0.0,
        "counts": {stat: 0.0 for stat in RATE_STATS},
        "attempts": {shot: 0.0 for shot in SHOT_TYPES},
        "makes": {shot: 0.0 for shot in SHOT_TYPES},
        "rowCount": 0,
        "_players": set(),
    }


def _accumulate_stats(stats: dict, row: dict, weight: float) -> None:
    minutes = float(row.get("min", 0) or 0)
    counts = form._counts(row)
    stats["weightedRows"] += weight
    stats["weightedMinutes"] += weight * minutes
    stats["weightedMinutesSq"] += weight * minutes * minutes
    stats["exposureMinutes"] += weight * minutes
    for stat in RATE_STATS:
        stats["counts"][stat] += weight * float(counts.get(stat, 0) or 0)
    for shot in SHOT_TYPES:
        stats["attempts"][shot] += weight * float(counts.get(_ATTEMPT_KEY[shot], 0) or 0)
        stats["makes"][shot] += weight * float(counts.get(_MAKE_KEY[shot], 0) or 0)
    stats["rowCount"] += 1
    stats["_players"].add(str(row.get("player")))


def _serialize_stats(stats: dict) -> dict:
    return {
        "weightedRows": _round(stats["weightedRows"], 6),
        "weightedMinutes": _round(stats["weightedMinutes"], 6),
        "weightedMinutesSq": _round(stats["weightedMinutesSq"], 6),
        "exposureMinutes": _round(stats["exposureMinutes"], 6),
        "counts": {key: _round(value, 6) for key, value in stats["counts"].items()},
        "attempts": {key: _round(value, 6) for key, value in stats["attempts"].items()},
        "makes": {key: _round(value, 6) for key, value in stats["makes"].items()},
        "rowCount": int(stats["rowCount"]),
        "playerCount": len(stats["_players"]),
    }


def _stratified_keys(position, age, draft) -> list[tuple]:
    """Keys a donor row or case belongs to, most specific first.

    ``None`` means the covariate is unconstrained in that key.  A donor with a
    missing covariate contributes only to keys that do not require it.
    """
    keys: list[tuple] = []
    if position and age and draft:
        keys.append((position, age, draft))
    if position and draft:
        keys.append((position, None, draft))
    if position and age:
        keys.append((position, age, None))
    if age and draft:
        keys.append((None, age, draft))
    if draft:
        keys.append((None, None, draft))
    if age:
        keys.append((None, age, None))
    if position:
        keys.append((position, None, None))
    return keys


def _stratified_key_text(key: tuple) -> str:
    position, age, draft = key
    return f"{position or '*'}|{age or '*'}|{draft or '*'}"


def _case_key_chain(covariates: dict) -> list[tuple]:
    position = covariates.get("position")
    age = covariates.get("ageBand")
    draft = covariates.get("draftBand")
    if draft == "missing":
        draft = None
    keys: list[tuple] = []
    if position:
        if age and draft:
            keys.append((position, age, draft))
        if draft:
            keys.append((position, None, draft))
        if age:
            keys.append((position, age, None))
    if age and draft:
        keys.append((None, age, draft))
    if draft:
        keys.append((None, None, draft))
    if age:
        keys.append((None, age, None))
    if position:
        keys.append((position, None, None))
    return keys


def fit_challenger_prior(histories, cutoff_day, pace, *,
                         bios=None, bios_evidence=None, final_rows=None,
                         position_map=None, base_prior=None,
                         half_life_days=DEFAULT_HALF_LIFE_DAYS,
                         template_rows=DEFAULT_TEMPLATE_ROWS,
                         min_stratum_players=DEFAULT_MIN_STRATUM_PLAYERS,
                         min_stratum_weighted_rows=DEFAULT_MIN_STRATUM_WEIGHTED_ROWS,
                         min_stratum_exposure_minutes=DEFAULT_MIN_STRATUM_EXPOSURE_MINUTES,
                         source_hashes=None, validate=True) -> dict:
    """Fit a comparable-player prior artifact strictly before ``cutoff_day``.

    ``histories`` / ``pace`` / ``final_rows`` follow ``oe.fit_prior_pool``:
    origin-known histories at ``cutoff_day`` and grading-only final rows
    strictly before the cutoff, used only to construct the broad parent pools.
    ``bios`` is the simple ``{playerId: firstSeasonYear}`` mapping used by the
    broad rookie pool (same as the broad arm); ``bios_evidence`` is the static
    bio mapping from :func:`load_bios_evidence`.
    """
    cutoff = _date(cutoff_day)
    if base_prior is None:
        base_prior = oe.fit_prior_pool(
            histories, cutoff, pace or {}, bios=bios, final_rows=final_rows)
    rich_bios = dict(bios_evidence or {})
    positions = _load_positions(position_map)
    parents: dict[str, dict] = {}
    strata: dict[str, dict] = {}

    def donor_covariates(pid: str, row_day: date):
        bio = rich_bios.get(pid) or {}
        born = bio.get("birthdate")
        age_years = None
        if born:
            try:
                born_day = date.fromisoformat(str(born)[:10])
            except ValueError:
                born_day = None
            if born_day is not None and born_day < row_day:
                age_years = (row_day - born_day).days / 365.25
        band = age_band(age_years)
        draft, _verified = draft_band_from_bio(bio, row_day)
        return positions.get(pid), band, draft

    def add_parent(name: str, rows: list[dict], minutes_mean: float,
                   minutes_std: float, rates: dict, conversion: dict,
                   players: int, parent_has_rows: bool) -> None:
        raw_weights = _raw_recency_weights(rows, cutoff, half_life_days) \
            if rows else np.zeros(0)
        compact_parent_rows: list[dict] = []
        parent_strata: dict[str, dict] = {}
        for index, row in enumerate(rows or []):
            row_day = _date(row.get("date"))
            weight = float(raw_weights[index])
            pid = str(row.get("player"))
            position, age, draft = donor_covariates(pid, row_day)
            compact = _compact_donor_row(row, weight, age, draft, position)
            compact_parent_rows.append(compact)
            if len(compact_parent_rows) > int(template_rows):
                compact_parent_rows.pop(0)
            for key in _stratified_keys(position, age, draft):
                text = _stratified_key_text(key)
                bucket = parent_strata.get(text)
                if bucket is None:
                    bucket = {"stats": _empty_stats(), "donorRows": []}
                    parent_strata[text] = bucket
                _accumulate_stats(bucket["stats"], row, weight)
                bucket["donorRows"].append(compact)
                if len(bucket["donorRows"]) > int(template_rows):
                    bucket["donorRows"].pop(0)
        parents[name] = {
            "source": name,
            "minutes": {"mean": _round(minutes_mean, 8),
                        "std": _round(minutes_std, 8)},
            "rates": {key: _round(float(rates.get(key, 0.0) or 0.0), 10)
                      for key in RATE_STATS},
            "conversion": {key: _round(float(conversion.get(key, 0.45) or 0.45), 10)
                           for key in SHOT_TYPES},
            "rowCount": len(rows or []),
            "playerCount": int(players or 0),
            "hasDonorRows": bool(parent_has_rows and rows),
            "donorRows": compact_parent_rows,
        }
        strata[name] = {
            text: {
                "stats": _serialize_stats(bucket["stats"]),
                "donorRows": bucket["donorRows"],
            }
            for text, bucket in sorted(parent_strata.items())
        }

    priors = base_prior.get("priors") or {}
    pools = base_prior.get("pools") or {}
    rookie_pool = base_prior.get("rookiePool")
    if rookie_pool:
        add_parent(
            "rookie_pool", list(rookie_pool.get("rows") or []),
            float(rookie_pool.get("minutesMean", 14.0)),
            float(rookie_pool.get("minutesStd", 10.0)),
            dict(rookie_pool.get("rates") or {}),
            dict(rookie_pool.get("conversion") or {}),
            int(rookie_pool.get("trainingPlayers") or 0),
            True)
    for key in sorted((k for k in pools if k is not None), key=str):
        info = pools.get(key) or {}
        rows = list(info.get("rows") or [])
        if not rows:
            continue
        name = f"role_pool:{key}"
        add_parent(
            name, rows,
            float(info.get("minutesMean", 23.0)),
            float(info.get("minutesStd", 9.0)),
            form._prior_for(priors, key, "rates"),
            form._prior_for(priors, key, "conversion"),
            int(info.get("trainingPlayers") or 0),
            True)
    league_info = pools.get(None) or {}
    league_rows = list(league_info.get("rows") or [])
    add_parent(
        "league_pool", league_rows,
        float(league_info.get("minutesMean", 23.0)
              if league_rows else 23.0),
        float(league_info.get("minutesStd", 9.0) if league_rows else 9.0),
        form._prior_for(priors, None, "rates"),
        form._prior_for(priors, None, "conversion"),
        int(league_info.get("trainingPlayers") or 0),
        bool(league_rows))

    artifact = {
        "schemaVersion": PRIOR_VERSION,
        "fitCutoff": cutoff.isoformat(),
        "fit": {
            "method": "partially-pooled opening-role prior fitted strictly "
                      "before fitCutoff",
            "halfLifeDays": float(half_life_days),
            "templateRows": int(template_rows),
            "minStratumPlayers": int(min_stratum_players),
            "minStratumWeightedRows": float(min_stratum_weighted_rows),
            "minStratumExposureMinutes": float(min_stratum_exposure_minutes),
            "rookiePoolStatus": base_prior.get("rookiePoolStatus"),
            "rookiePriorGames": int(oe.POOLED_TUNING["rookiePriorGames"]),
            "donorUniverses": sorted(parents),
            "covariates": ["position(origin-known)", "ageBand(birthdate)",
                           "draftBand(static draft verified pre-tip)"],
            "biosFields": list(_STATIC_BIO_FIELDS),
            "positionCoverage": {
                "playersWithPosition": len(positions),
                "note": ("origin-known position map supplied at fit; empty in "
                         "the Task 2 retrospective replay (0% coverage)"),
            },
            "sourceHashes": dict(source_hashes or {}),
        },
        "bios": rich_bios,
        "positions": positions,
        "parents": parents,
        "strata": strata,
        "shrinkage": dict(DEFAULT_SHRINKAGE),
    }
    if validate:
        errors = validate_prior_artifact(artifact)
        if errors:
            raise ValueError("invalid prior artifact: " + "; ".join(errors[:10]))
    return artifact


# ---------------------------------------------------------------------------
# Resolution / shrinkage
# ---------------------------------------------------------------------------


def _shrinkage(prior, override=None) -> dict:
    values = dict(DEFAULT_SHRINKAGE)
    values.update({key: float(value) for key, value in
                   (prior.get("shrinkage") or {}).items() if key in SHRINKAGE_KEYS})
    for key, value in (override or {}).items():
        if key not in SHRINKAGE_KEYS:
            raise KeyError(f"unknown shrinkage parameter: {key}")
        values[key] = float(value)
    for key, value in values.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid shrinkage parameter {key}={value!r}")
    return values


def select_parent_source(prior, *, cohort=None, use_rookie_pool=False,
                         return_case=False) -> str:
    """Choose the broad parent prior exactly as ``oe._pool_prior_means`` does."""
    parents = prior.get("parents") or {}
    if use_rookie_pool and "rookie_pool" in parents:
        return "rookie_pool"
    if cohort is not None and f"role_pool:{cohort}" in parents:
        return f"role_pool:{cohort}"
    if "league_pool" in parents:
        return "league_pool"
    if parents:
        return sorted(parents)[0]
    raise ValueError("prior artifact has no parent pools")


def _supported(stats: dict, prior: dict) -> bool:
    fit = prior.get("fit") or {}
    return (
        int(stats.get("playerCount", 0)) >= int(
            fit.get("minStratumPlayers", DEFAULT_MIN_STRATUM_PLAYERS))
        and float(stats.get("weightedRows", 0.0)) >= float(
            fit.get("minStratumWeightedRows", DEFAULT_MIN_STRATUM_WEIGHTED_ROWS))
        and float(stats.get("exposureMinutes", 0.0)) >= float(
            fit.get("minStratumExposureMinutes",
                    DEFAULT_MIN_STRATUM_EXPOSURE_MINUTES))
    )


def _summarize(stats: dict, parent: dict, shrinkage: dict) -> dict:
    """Apply effective sample-size shrinkage to sufficient statistics."""
    parent_minutes = parent.get("minutes") or {}
    parent_mean = float(parent_minutes.get("mean", 23.0))
    parent_std = float(parent_minutes.get("std", 9.0))
    parent_var = parent_std * parent_std
    sw = float(stats.get("weightedRows", 0.0))
    k_min = float(shrinkage["kappaMinutes"])
    mean = (float(stats.get("weightedMinutes", 0.0)) + k_min * parent_mean) \
        / max(sw + k_min, 1e-9)
    second = (float(stats.get("weightedMinutesSq", 0.0))
              + k_min * (parent_var + parent_mean * parent_mean)) \
        / max(sw + k_min, 1e-9)
    variance = max(0.0, second - mean * mean)
    rates = {}
    k_rate = float(shrinkage["kappaRateMinutes"])
    exposure = float(stats.get("exposureMinutes", 0.0))
    parent_rates = parent.get("rates") or {}
    for stat in RATE_STATS:
        parent_rate = float(parent_rates.get(stat, 0.0) or 0.0)
        count = float((stats.get("counts") or {}).get(stat, 0.0) or 0.0)
        rates[stat] = max(0.0, (count + k_rate * parent_rate)
                          / max(exposure + k_rate, 1e-9))
    conversion = {}
    k_conv = float(shrinkage["kappaConversionAttempts"])
    parent_conv = parent.get("conversion") or {}
    for shot in SHOT_TYPES:
        parent_pct = float(parent_conv.get(shot, 0.45) or 0.45)
        attempts = float((stats.get("attempts") or {}).get(shot, 0.0) or 0.0)
        makes = float((stats.get("makes") or {}).get(shot, 0.0) or 0.0)
        pct = (makes + k_conv * parent_pct) / max(attempts + k_conv, 1e-9)
        conversion[shot] = min(0.99, max(0.01, pct))
    return {
        "minutes": {"mean": float(mean), "std": float(math.sqrt(variance))},
        "rates": rates,
        "conversion": conversion,
    }


def resolve_prior(prior, *, target_day, player_id=None, position=None,
                  role_class=None, cohort=None, use_rookie_pool=False,
                  return_case=False, parent_source=None,
                  shrinkage=None) -> dict:
    """Resolve the prior for one case, with documented fallback chain.

    Returns ``{parent, roleClass, stratum, usedFallback, fallbackReason,
    covariates, shrinkage, minutes, rates, conversion, donorRows,
    stratumPlayers, stratumWeightedRows}``.  ``donorRows`` are compact rows
    ready for :func:`reconstruct_donor_rows`.
    """
    parents = prior.get("parents") or {}
    strata = prior.get("strata") or {}
    if parent_source is None:
        parent_source = select_parent_source(
            prior, cohort=cohort, use_rookie_pool=use_rookie_pool,
            return_case=return_case)
    if parent_source not in parents:
        raise KeyError(f"unknown parent source {parent_source!r}")
    parent = parents[parent_source]
    shrinkage = _shrinkage(prior, shrinkage)
    covariates = case_covariates(prior, player_id, target_day,
                                 position=position)
    if role_class is None:
        if parent_source == "rookie_pool":
            role_class = "rookie"
        elif return_case:
            role_class = "return"
        else:
            role_class = "established"
    chain = _case_key_chain(covariates)
    parent_strata = strata.get(parent_source) or {}
    fallback_reason = "no_covariates" if not chain else "no_supported_stratum"
    for key in chain:
        text = _stratified_key_text(key)
        bucket = parent_strata.get(text)
        if not bucket:
            fallback_reason = "no_donors_in_stratum"
            continue
        stats = bucket.get("stats") or {}
        if not _supported(stats, prior):
            fallback_reason = "insufficient_stratum_donors"
            continue
        summary = _summarize(stats, parent, shrinkage)
        return {
            "parent": parent_source,
            "roleClass": role_class,
            "stratum": text,
            "usedFallback": False,
            "fallbackReason": None,
            "covariates": covariates,
            "shrinkage": shrinkage,
            "minutes": summary["minutes"],
            "rates": summary["rates"],
            "conversion": summary["conversion"],
            "donorRows": list(bucket.get("donorRows") or []),
            "stratumPlayers": int(stats.get("playerCount", 0)),
            "stratumWeightedRows": float(stats.get("weightedRows", 0.0)),
            "stratumExposureMinutes": float(stats.get("exposureMinutes", 0.0)),
            "parentMinutes": dict(parent.get("minutes") or {}),
        }
    summary = _summarize({}, parent, shrinkage)
    return {
        "parent": parent_source,
        "roleClass": role_class,
        "stratum": None,
        "usedFallback": True,
        "fallbackReason": fallback_reason,
        "covariates": covariates,
        "shrinkage": shrinkage,
        "minutes": summary["minutes"],
        "rates": summary["rates"],
        "conversion": summary["conversion"],
        "donorRows": list(parent.get("donorRows") or []),
        "stratumPlayers": 0,
        "stratumWeightedRows": 0.0,
        "stratumExposureMinutes": 0.0,
        "parentMinutes": dict(parent.get("minutes") or {}),
    }


# ---------------------------------------------------------------------------
# Profile builder and simulator adapter
# ---------------------------------------------------------------------------


def profile_prior_pool(resolved: dict) -> dict:
    """Re-shape a resolved prior into the ``oe._pool_prior_means`` contract."""
    stats = resolved.get("shrinkage") or {}
    return {
        "version": PRIOR_VERSION,
        "priors": {},
        "pools": {},
        "rookiePool": {
            "rows": reconstruct_donor_rows(resolved.get("donorRows") or []),
            "weights": None,
            "minutesMean": float(resolved["minutes"]["mean"]),
            "minutesStd": float(resolved["minutes"]["std"]),
            "rates": dict(resolved["rates"]),
            "conversion": dict(resolved["conversion"]),
            "trainingPlayers": int(resolved.get("stratumPlayers", 0)),
            "rowCount": len(resolved.get("donorRows") or []),
            "through": None,
            "shrinkage": stats,
        },
        "rookiePoolStatus": "available",
    }


def build_challenger_profile(rows_used, target_day, team, prior, params, *,
                             player_id=None, cohort=None, use_rookie_pool=False,
                             return_case=False, post_return_appearances=None,
                             as_of_date=None, arm_label="challenger_prior",
                             position=None, shrinkage=None,
                             prior_update_rule=None):
    """Build a challenger profile through the exact broad-arm update rule.

    The prior summary, per-minute rates, conversion and donor templates come
    from :func:`resolve_prior`; the profile is then built by
    ``oe.build_pooled_profile`` so recency weighting, exposure shrinkage,
    injury-return half-life multipliers and return dispersion are identical to
    the broad arm.  ``coldStartSigmaScale`` adds prior-dispersion uncertainty
    for cold starts after the broad-arm profile is built (no-op at 0.0).
    ``prior_update_rule`` is forwarded to ``oe.build_pooled_profile``: the
    default is the corrected ``oe.PRIOR_UPDATE_RULE``; pass
    ``oe.LEGACY_PRIOR_UPDATE_RULE`` only to reproduce archived v1 artifacts.
    """
    rows_used = list(rows_used or [])
    if player_id is None:
        for row in rows_used:
            if row.get("player") is not None:
                player_id = str(row.get("player"))
                break
    resolved = resolve_prior(
        prior, target_day=target_day, player_id=player_id, position=position,
        cohort=cohort, use_rookie_pool=use_rookie_pool,
        return_case=return_case, shrinkage=shrinkage)
    pool = profile_prior_pool(resolved)
    pool_rows = pool["rookiePool"]["rows"]
    templates = oe._templates(rows_used, pool_rows)
    profile = oe.build_pooled_profile(
        rows_used, target_day, team, pool, params, cohort=cohort,
        use_rookie_pool=True, return_case=return_case,
        post_return_appearances=post_return_appearances,
        as_of_date=as_of_date, arm_label=arm_label,
        prior_update_rule=prior_update_rule)
    if profile is None:
        return None
    metadata = profile.setdefault("onlineRoleMetadata", {})
    metadata.update({
        "priorVersion": prior.get("schemaVersion"),
        "priorSource": resolved["parent"],
        "stratum": resolved["stratum"],
        "usedFallback": resolved["usedFallback"],
        "fallbackReason": resolved["fallbackReason"],
        "roleClass": resolved["roleClass"],
        "covariates": resolved["covariates"],
        "shrinkage": resolved["shrinkage"],
        "fitCutoff": prior.get("fitCutoff"),
        "challenger": True,
    })
    cold_scale = float(resolved["shrinkage"].get("coldStartSigmaScale", 0.0))
    if cold_scale > 0.0:
        _apply_cold_start_sigma(
            profile, resolved, params, cold_scale, templates=templates,
            target_day=target_day, team=team)
    profile["priorResolution"] = {
        "parent": resolved["parent"],
        "stratum": resolved["stratum"],
        "usedFallback": resolved["usedFallback"],
        "fallbackReason": resolved["fallbackReason"],
        "covariates": resolved["covariates"],
        "shrinkage": resolved["shrinkage"],
    }
    return profile


def _apply_cold_start_sigma(profile, resolved, params, cold_scale, *,
                            templates, target_day, team) -> None:
    """Increase minutes dispersion for cold starts by prior dispersion.

    Mirrors the broad-arm sigma formula: ``sigma^2 = S0^2 + S1^2 /
    max(1, exposure + n_min)``; the prior fraction of ``m_hat`` is
    ``cold = n_min / max(1, exposure + n_min)`` and the extra term is
    ``(cold_scale * prior_std * cold)^2``.  Return-case dispersion already in
    the profile is retained (variances add).  The minute grid is rebuilt with
    the same ``oe._minute_grid`` helper and templates so only dispersion moves.
    """
    metadata = profile.get("onlineRoleMetadata") or {}
    exposure = float(metadata.get("exposureWeight", 0.0) or 0.0)
    n_min = float(params.get("minutesPriorGames", 2.0))
    denominator = max(1.0, exposure + n_min)
    cold_fraction = n_min / denominator
    prior_std = float(resolved["minutes"]["std"])
    extra = cold_scale * prior_std * cold_fraction
    if extra <= 0.0 or not templates:
        return
    base_sigma = float(metadata.get("sigma", 0.0) or 0.0)
    new_sigma = math.sqrt(base_sigma * base_sigma + extra * extra)
    quarter_rows, quarter_weights = oe._minute_grid(
        float(metadata.get("mHat", 0.0)), new_sigma, templates=templates,
        target_day=_date(target_day), team=team)
    if not quarter_rows:
        return
    metadata["sigma"] = round(new_sigma, 4)
    metadata["coldStartSigmaExtra"] = round(extra, 4)
    metadata["coldStartSigmaScale"] = float(cold_scale)
    profile["quarterRows"] = quarter_rows
    profile["quarterWeights"] = quarter_weights
    profile["quarterGames"] = len(quarter_rows)
    profile["quarterMinutes"] = round(float(np.sum(
        [sum(cell.get("seconds", 0) for cell in row["quarter"]) / 60.0
         for row in quarter_rows])), 1)


def simulate_challenger_profile(profile, *, player_id, team, game, seed,
                                weights=None, n=oe.DRAW_COUNT):
    """Simulator adapter: calls the same ``oe.simulate_profile`` as the broad arm."""
    return oe.simulate_profile(
        profile, player_id=player_id, team=team, game=game,
        weights=dict(weights or oe.PRIMARY_WEIGHTS), seed=seed, n=n)


# The simulator adapter is ``oe.simulate_profile`` for both arms; exported
# under an explicit name so callers/tests do not depend on internals.
simulate_profile = oe.simulate_profile


# ---------------------------------------------------------------------------
# Serialisation / validation
# ---------------------------------------------------------------------------


def write_prior_artifact(artifact: dict, path) -> str:
    """Atomically write a compact prior artifact and return its SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = validate_prior_artifact(artifact)
    if errors:
        raise ValueError("invalid prior artifact: " + "; ".join(errors[:10]))
    payload = json.dumps(artifact, sort_keys=True, separators=(",", ":"),
                         default=str) + "\n"
    descriptor, temp_name = tempfile.mkstemp(
        prefix=".prior.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
    return sha256_file(path)


def load_prior_artifact(path, *, validate=True) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if validate:
        errors = validate_prior_artifact(payload)
        if errors:
            raise ValueError(f"invalid prior artifact {path}: "
                             + "; ".join(errors[:10]))
    return payload


def validate_prior_artifact(artifact) -> list[str]:
    """Return a list of schema/consistency errors (empty means valid)."""
    errors: list[str] = []
    if not isinstance(artifact, dict):
        return ["artifact must be a JSON object"]
    if artifact.get("schemaVersion") != PRIOR_VERSION:
        errors.append(f"schemaVersion must be {PRIOR_VERSION!r}")
    cutoff_text = artifact.get("fitCutoff")
    try:
        cutoff = date.fromisoformat(str(cutoff_text)[:10])
    except (TypeError, ValueError):
        cutoff = None
        errors.append("fitCutoff must be an ISO date")
    fit = artifact.get("fit")
    if not isinstance(fit, dict):
        errors.append("fit must be an object")
        fit = {}
    for key in ("halfLifeDays", "minStratumPlayers",
                "minStratumWeightedRows", "minStratumExposureMinutes"):
        if key not in fit:
            errors.append(f"fit.{key} missing")
    parents = artifact.get("parents")
    strata = artifact.get("strata")
    if not isinstance(parents, dict) or not parents:
        errors.append("parents must be a non-empty object")
        parents = {}
    if not isinstance(strata, dict):
        errors.append("strata must be an object")
        strata = {}
    required_parents = ("league_pool",)
    for name in required_parents:
        if name not in parents:
            errors.append(f"parent {name!r} missing")
    for name, parent in parents.items():
        if not isinstance(parent, dict):
            errors.append(f"parent {name!r} must be an object")
            continue
        minutes = parent.get("minutes") or {}
        for field in ("mean", "std"):
            value = minutes.get(field)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                errors.append(f"parent {name!r} minutes.{field} invalid")
        if float(minutes.get("std", 0.0) or 0.0) < 0:
            errors.append(f"parent {name!r} minutes.std negative")
        rates = parent.get("rates") or {}
        for stat in RATE_STATS:
            value = rates.get(stat)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)) \
                    or float(value) < 0:
                errors.append(f"parent {name!r} rate {stat} invalid")
        conversion = parent.get("conversion") or {}
        for shot in SHOT_TYPES:
            value = conversion.get(shot)
            if not isinstance(value, (int, float)) or not (0.0 < float(value) < 1.0):
                errors.append(f"parent {name!r} conversion {shot} invalid")
        for compact in parent.get("donorRows") or []:
            _validate_donor_row(compact, cutoff, f"parent {name!r}", errors)
    for name, parent_strata in strata.items():
        if name not in parents:
            errors.append(f"strata reference unknown parent {name!r}")
            continue
        if not isinstance(parent_strata, dict):
            errors.append(f"strata[{name!r}] must be an object")
            continue
        for key, bucket in parent_strata.items():
            parts = str(key).split("|")
            if len(parts) != 3:
                errors.append(f"strata[{name!r}][{key!r}] key must be position|age|draft")
                continue
            for part, allowed in zip(parts, (POSITIONS + ("*",),
                                             AGE_BANDS + ("*",),
                                             DRAFT_BANDS + ("*",))):
                if part != "*" and part not in allowed:
                    errors.append(f"strata[{name!r}][{key!r}] bad component {part!r}")
            if not isinstance(bucket, dict):
                errors.append(f"strata[{name!r}][{key!r}] must be an object")
                continue
            stats = bucket.get("stats") or {}
            for field in ("weightedRows", "weightedMinutes",
                          "weightedMinutesSq", "exposureMinutes",
                          "rowCount", "playerCount"):
                value = stats.get(field)
                if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                    errors.append(f"strata[{name!r}][{key!r}] stats.{field} invalid")
            if float(stats.get("weightedRows", 0.0) or 0.0) < 0:
                errors.append(f"strata[{name!r}][{key!r}] weightedRows negative")
            for compact in bucket.get("donorRows") or []:
                _validate_donor_row(compact, cutoff, f"strata[{name!r}][{key!r}]",
                                    errors)
            # Every row in a stratum must actually match the key's fixed
            # components (no cross-contamination between strata).
            pos, age, draft = parts
            for compact in bucket.get("donorRows") or []:
                if pos != "*" and compact.get("position") != pos:
                    errors.append(f"strata[{name!r}][{key!r}] donor position mismatch")
                if age != "*" and compact.get("ageBand") != age:
                    errors.append(f"strata[{name!r}][{key!r}] donor age mismatch")
                if draft != "*" and compact.get("draftBand") != draft:
                    errors.append(f"strata[{name!r}][{key!r}] donor draft mismatch")
    shrinkage = artifact.get("shrinkage") or {}
    for key in SHRINKAGE_KEYS:
        value = shrinkage.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)) \
                or float(value) < 0:
            errors.append(f"shrinkage.{key} invalid")
    bios = artifact.get("bios")
    if not isinstance(bios, dict):
        errors.append("bios must be an object")
    else:
        for pid, bio in bios.items():
            if not isinstance(bio, dict):
                errors.append(f"bios[{pid!r}] must be an object")
                continue
            extra = set(bio) - set(_STATIC_BIO_FIELDS)
            if extra:
                errors.append(f"bios[{pid!r}] carries non-static fields: "
                              f"{sorted(extra)}")
    positions = artifact.get("positions")
    if not isinstance(positions, dict):
        errors.append("positions must be an object")
    else:
        for pid, value in positions.items():
            if _normalize_position(value) is None:
                errors.append(f"positions[{pid!r}] invalid")
    return errors


def _validate_donor_row(compact, cutoff, where: str, errors: list[str]) -> None:
    if not isinstance(compact, dict):
        errors.append(f"{where}: donor row must be an object")
        return
    for field in ("player", "date", "team", "min", "counts", "quarterSeconds",
                  "weight"):
        if field not in compact:
            errors.append(f"{where}: donor row missing {field}")
            return
    try:
        row_day = date.fromisoformat(str(compact.get("date"))[:10])
    except ValueError:
        errors.append(f"{where}: donor row bad date")
        return
    if cutoff is not None and row_day >= cutoff:
        errors.append(f"{where}: donor row date {row_day} not before fitCutoff {cutoff}")
    if len(compact.get("counts") or []) != len(_ROW_COUNT_KEYS):
        errors.append(f"{where}: donor row counts length")
    if len(compact.get("quarterSeconds") or []) != 5:
        errors.append(f"{where}: donor row quarterSeconds length")
    if not (float(compact.get("weight", 0.0) or 0.0) >= 0.0):
        errors.append(f"{where}: donor row weight invalid")
    for field, allowed in (("ageBand", AGE_BANDS), ("draftBand", DRAFT_BANDS),
                           ("position", POSITIONS)):
        value = compact.get(field)
        if value is not None and value not in allowed:
            errors.append(f"{where}: donor row bad {field} {value!r}")


__all__ = [
    "PRIOR_VERSION", "DEFAULT_SHRINKAGE", "SHRINKAGE_KEYS", "AGE_BANDS",
    "DRAFT_BANDS", "POSITIONS", "RATE_STATS", "SHOT_TYPES",
    "load_bios_evidence", "case_covariates", "age_band", "draft_band_from_bio",
    "draft_completed_before", "fit_challenger_prior", "resolve_prior",
    "select_parent_source", "profile_prior_pool", "reconstruct_donor_rows",
    "build_challenger_profile", "simulate_challenger_profile",
    "simulate_profile", "write_prior_artifact", "load_prior_artifact",
    "validate_prior_artifact", "sha256_file",
]
