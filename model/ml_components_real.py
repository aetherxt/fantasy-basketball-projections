"""Integration-only real-head wiring for the Part II task 7 composer.

Task 7 was developed against fixture/mock heads while tasks 4-6 were still in
separate tracks.  This module is the integration handoff that loads the fitted
task 4 minutes/exposure head, task 5 shooting heads and task 6 count heads,
wraps them into the task 7 head adapter contract, provides an indexed
strictly-earlier historical donor pool for bounded real-head evaluation, and
exports real-head development predictions for task 8.

The real heads are loaded read-only from the compact fitted artifacts copied
under ``implementation/artifacts/part2/``.  Nothing here changes the default
forecast path, production service/API behaviour, migrations or model
selection; every candidate remains experimental and inactive.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from bisect import bisect_left
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from . import ml_components as mc
from . import ml_composer_evidence as mce
from . import ml_counts
from . import ml_features as mf
from . import ml_minutes
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import ml_shooting
from . import model as model_module
from . import scoring_line as sl

# A16a compatibility bump: exported scored draws, aligned minutes arrays and
# line scores are now validated/rescored through the canonical scoring-line
# contract.  Exports produced under real-head-predictions-1 (which stored
# float32 minutes and primary-only count scoring) are invalidated.
REAL_HEADS_MODULE_VERSION = "part2-task7-real-heads-2"
REAL_HEADS_CANDIDATE_ID = mc.CANDIDATE_ID
REAL_HEADS_CANDIDATE_VERSION = "part2-task7-real-heads-2"
REAL_HEADS_DEV_CANDIDATE_VERSION = "part2-task7-real-heads-dev-2"
REAL_EXPORT_VERSION = "part2-task7-real-head-predictions-2"
REAL_EVIDENCE_KIND = "real"
DEFAULT_DONOR_POLICY = (
    "training_split_played_outcomes_strictly_before_origin_donor_pool")
REAL_HEAD_ADAPTER_VERSION = mc.HEAD_ADAPTER_CONTRACT


def default_artifact_root():
    """Return the integration copy's compact Part II artifact directory."""
    return (Path(__file__).resolve().parent.parent / "implementation" /
            "artifacts" / "part2")


DEFAULT_ARTIFACT_PATHS = {
    "task4_minutes": ("task4-minutes", "head_artifact"),
    "task5_shooting": ("task5-shooting", "training_split"),
    "task6_counts": ("task6-counts", "model"),
}


# ---------------------------------------------------------------------------
# Aligned physical exposure validation seam for the real minutes adapters
def validate_real_exposure(exposure, case, *, label="minutes",
                           draw_count=None, seed=None):
    """Validate a real-head exposure against the shared physical contract.

    Both the fitted task 4 minutes head and the current-minutes baseline
    provider pass through this seam before any shooting/count downstream head
    consumes the exposure.  Validation covers the shared exposure contract
    plus ``0 < regulation <= 48``, nonnegative overtime, exact total identity,
    ``overtime >= total - 48`` for totals above 48 and bounded quarter profiles
    when present.  The exposure object is returned unmodified so paired
    scenario streams and digests are preserved.
    """
    if isinstance(exposure, dict) and "exposure" in exposure and \
            "contractVersion" not in exposure:
        exposure = exposure["exposure"]
    expected_identity = {}
    if isinstance(case, dict):
        for field in ("caseId", "outcomeId", "playerId", "gameId", "origin"):
            if field in case and case.get(field) not in (None, ""):
                expected_identity[field] = case.get(field)
    report = ml_minutes.validate_minutes_exposure(
        exposure, expected_draw_count=(int(draw_count)
                                       if draw_count is not None else None),
        expected_identity=expected_identity or None)
    if seed is not None and int(exposure.get("seed", -1)) != int(seed):
        raise ValueError(
            f"{label} exposure seed must equal the requested shared seed")
    validated = dict(report)
    validated["adapterLabel"] = str(label)
    return exposure, validated


# ---------------------------------------------------------------------------
# Load and wrap fitted task 4-6 heads
class RealMinutesHead:
    """Task 7 minutes/exposure adapter wrapping task 4's fitted head."""

    evidenceKind = REAL_EVIDENCE_KIND

    def __init__(self, candidate, *, artifact_path=None, source_version=None):
        self.candidate = candidate
        self.artifact_path = str(artifact_path) if artifact_path else None
        self.source_version = str(
            source_version or getattr(candidate, "candidateVersion", None)
            or "part2-task4-minutes-1")
        self.candidateVersion = self.source_version
        self.training_cutoff = getattr(candidate, "training_cutoff", None)

    def predict_exposure(self, case, draw_count=320, seed=None, *,
                         cap_events=None, known_caps=None,
                         include_period_profiles=True, metadata=None):
        result = self.candidate.predict_exposure(
            case, draw_count=int(draw_count), seed=seed,
            cap_events=cap_events, known_caps=known_caps,
            include_period_profiles=bool(include_period_profiles),
            metadata=metadata)
        if isinstance(result, dict) and "exposure" in result and \
                "contractVersion" not in result:
            result = result["exposure"]
        validated_exposure, _report = validate_real_exposure(
            result, case, label="real_minutes_head",
            draw_count=int(draw_count), seed=seed)
        return validated_exposure


class RealBaselineExposureProvider:
    """Baseline exposure comparator for shooting/non-shooting ablations.

    Wraps task 4's comparator ``CurrentMinutesDonorCandidate`` fitted on the
    training split only (recency-weighted strictly-earlier minutes donors).
    """

    evidenceKind = REAL_EVIDENCE_KIND

    def __init__(self, candidate, *, source_version=None, training_cutoff=None,
                 donor_row_count=None):
        self.candidate = candidate
        self.source_version = str(
            source_version or getattr(candidate, "candidateVersion", None)
            or "part2-task4-minutes-comparator-1")
        self.candidateVersion = self.source_version
        self.training_cutoff = training_cutoff
        self.donor_row_count = donor_row_count

    def predict_exposure(self, case, draw_count=320, seed=None, *,
                         cap_events=None, known_caps=None,
                         include_period_profiles=True, metadata=None):
        result = self.candidate.predict_exposure(
            case, draw_count=int(draw_count), seed=seed,
            cap_events=cap_events, known_caps=known_caps,
            include_period_profiles=bool(include_period_profiles),
            metadata=metadata)
        if isinstance(result, dict) and "exposure" in result and \
                "contractVersion" not in result:
            result = result["exposure"]
        validated_exposure, _report = validate_real_exposure(
            result, case, label="real_baseline_exposure_provider",
            draw_count=int(draw_count), seed=seed)
        return validated_exposure


class RealShootingHead:
    """Task 7 shooting adapter wrapping task 5's fitted shooting heads."""

    evidenceKind = REAL_EVIDENCE_KIND

    def __init__(self, heads, *, artifact_path=None, source_version=None):
        self.heads = heads
        self.artifact_path = str(artifact_path) if artifact_path else None
        self.source_version = str(
            source_version or getattr(heads, "candidateVersion", None)
            or "part2-task5-shooting-1")
        self.candidateVersion = self.source_version
        self.training_cutoff = getattr(heads, "training_cutoff", None)

    def predict_fragment(self, case, exposure, *, draw_count=None, seed=None,
                         scoring_weights=None, feature_context=None,
                         feature_context_sha256=None, metadata=None):
        # Physical exposure validation runs before the fitted shooting heads;
        # an impossible regulation/overtime profile must never reach them.
        checked_exposure, _report = validate_real_exposure(
            exposure, case, label="real_shooting_head_input",
            draw_count=draw_count, seed=seed)
        n = int(draw_count) if draw_count is not None else int(
            checked_exposure.get("drawCount"))
        call_metadata = copy.deepcopy(metadata) if isinstance(metadata, dict) else {}
        call_metadata["exposure"] = checked_exposure
        output = self.heads.predict(
            case, draw_count=n, seed=seed, scoring_weights=scoring_weights,
            metadata=call_metadata)
        if not isinstance(output, dict):
            raise mc.ComponentUnavailableError(
                "task 5 shooting head returned no output",
                code="SHOOTING_UNAVAILABLE")
        info = mc._head_contract_info(
            output, label="shooting", draw_count=n)
        if info["status"] == mpc.STATUS_EXCLUDED:
            detail = f": {info.get('reason')}" if info.get("reason") else ""
            raise mc.ComponentUnavailableError(
                f"task 5 shooting head unavailable{detail}",
                code="SHOOTING_UNAVAILABLE")
        box = output.get("boxScoreDraws")
        if not isinstance(box, dict):
            raise mc.ComponentUnavailableError(
                "task 5 shooting output missing boxScoreDraws",
                code="SHOOTING_UNAVAILABLE")
        fragment = {field: box[field] for field in mc.SHOOTING_REQUIRED}
        for field, values in fragment.items():
            if len(values) != n:
                raise ValueError(
                    f"real shooting head output {field} does not align with "
                    f"exposure drawCount={n}")
        return {
            "shooting": fragment,
            "coverage": copy.deepcopy(output.get("coverage")),
            "fallbackMetadata": copy.deepcopy(output.get("fallbackMetadata")),
            "predictionOutcome": copy.deepcopy(output.get("predictionOutcome")),
            "delegatedToReleased": bool(info.get("delegatedToReleased")),
            "forecastBasis": output.get("forecastBasis"),
            "provenance": copy.deepcopy(output.get("provenance") or {}),
        }


class RealCountsHead:
    """Task 7 non-shooting count adapter wrapping task 6's fitted count heads."""

    evidenceKind = REAL_EVIDENCE_KIND

    def __init__(self, model, *, artifact_path=None, source_version=None):
        self.model = model
        self.artifact_path = str(artifact_path) if artifact_path else None
        self.source_version = str(
            source_version or getattr(model, "candidateVersion", None)
            or "part2-task6-counts-1")
        self.candidateVersion = self.source_version
        self.training_cutoff = getattr(model, "training_cutoff", None)

    def predict_fragment(self, case, exposure, *, draw_count=None, seed=None,
                         scoring_weights=None, feature_context=None,
                         feature_context_sha256=None, metadata=None):
        # Physical exposure validation runs before the fitted count heads; an
        # impossible regulation/overtime profile must never reach them.
        checked_exposure, _report = validate_real_exposure(
            exposure, case, label="real_counts_head_input",
            draw_count=draw_count, seed=seed)
        n = int(draw_count) if draw_count is not None else int(
            checked_exposure.get("drawCount"))
        result = self.model.predict_counts(
            case, checked_exposure, seed=seed,
            scoring_weights=scoring_weights)
        if not isinstance(result, dict) or "counts" not in result:
            raise mc.ComponentUnavailableError(
                "task 6 counts head returned no count mapping",
                code="COUNTS_UNAVAILABLE")
        source = (result.get("componentOutput")
                  if isinstance(result.get("componentOutput"), dict) else result)
        info = mc._head_contract_info(
            source, label="counts", draw_count=n)
        metadata = (result.get("metadata")
                    if isinstance(result.get("metadata"), dict) else {})
        if info["status"] == mpc.STATUS_USABLE and \
                isinstance(metadata.get("coverage"), dict):
            info = mc._head_contract_info(
                {**source, "coverage": metadata["coverage"]},
                label="counts", draw_count=n)
        if result.get("excluded") or result["counts"].get("oreb") is None:
            reason = str(result.get("reasonCode") or "COUNTS_EXCLUDED")
            raise mc.ComponentUnavailableError(
                f"task 6 counts head excluded: {reason}",
                code="COUNTS_EXCLUDED")
        if info["status"] == mpc.STATUS_EXCLUDED:
            detail = f": {info.get('reason')}" if info.get("reason") else ""
            raise mc.ComponentUnavailableError(
                f"task 6 counts head unavailable{detail}",
                code="COUNTS_UNAVAILABLE")
        counts = result["counts"]
        fragment = {field: counts[field] for field in mc.COUNT_FIELDS}
        for field, values in fragment.items():
            if len(values) != n:
                raise ValueError(
                    f"real counts head output {field} does not align with "
                    f"exposure drawCount={n}")
        return {
            "counts": fragment,
            "coverage": copy.deepcopy(source.get("coverage")),
            "fallbackMetadata": copy.deepcopy(source.get("fallbackMetadata")),
            "predictionOutcome": copy.deepcopy(source.get("predictionOutcome")),
            "delegatedToReleased": bool(info.get("delegatedToReleased")),
            "forecastBasis": source.get("forecastBasis"),
            "provenance": copy.deepcopy(source.get("provenance") or {}),
        }


class RealHeadsBundle:
    """Container for the loaded read-only real heads and provenance."""

    def __init__(self, *, minutes, shooting, counts, training_cutoff,
                 source_versions, artifact_paths):
        self.minutes = minutes
        self.shooting = shooting
        self.counts = counts
        self.training_cutoff = training_cutoff
        self.source_versions = dict(source_versions)
        self.artifact_paths = dict(artifact_paths)

    def __iter__(self):
        # Convenience unpacking: minutes, shooting, counts
        yield self.minutes
        yield self.shooting
        yield self.counts


def load_real_heads(artifact_root=None, *, read_only=True, origin=None,
                    target_date=None, fold=None, evaluation_start=None,
                    evaluated_outcome_ids=None, require_authoritative=False):
    """Load compact fitted task 4-6 artifacts and return wrapped real heads."""
    root = Path(artifact_root) if artifact_root is not None else default_artifact_root()
    paths = {
        key: root.joinpath(*parts) for key, parts in DEFAULT_ARTIFACT_PATHS.items()
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "missing copied Part II fitted head artifact(s): " + ", ".join(missing))

    validation_kwargs = {
        "origin": origin, "target_date": target_date, "fold": fold,
        "evaluation_start": evaluation_start,
        "evaluated_outcome_ids": evaluated_outcome_ids,
        "require_authoritative": require_authoritative,
    }
    minutes_candidate = ml_minutes.load_minutes_artifact(
        paths["task4_minutes"], read_only=read_only, **validation_kwargs)
    shooting_heads = ml_shooting.load_shooting_artifact(
        paths["task5_shooting"], **validation_kwargs)
    counts_model, counts_manifest = ml_counts.CountHeadModel.load_artifact(
        paths["task6_counts"], read_only=read_only, **validation_kwargs)

    minutes = RealMinutesHead(minutes_candidate, artifact_path=paths["task4_minutes"])
    shooting = RealShootingHead(shooting_heads, artifact_path=paths["task5_shooting"])
    counts = RealCountsHead(counts_model, artifact_path=paths["task6_counts"])
    cutoffs = [
        value for value in (
            getattr(minutes, "training_cutoff", None),
            getattr(shooting, "training_cutoff", None),
            getattr(counts, "training_cutoff", None))
        if value not in (None, "")
    ]
    if not cutoffs:
        raise ValueError("real head bundle requires fitted head cutoffs")
    resolved_cutoffs = []
    for raw_cutoff in cutoffs:
        if mr.replay.is_placeholder_cutoff(raw_cutoff):
            raise ValueError(
                f"placeholder head trainingCutoff {raw_cutoff!r} is not valid "
                "real-head fit evidence")
        resolved = mr.replay.resolve_cutoff(
            raw_cutoff, label="real head trainingCutoff")
        resolved_cutoffs.append((mr.replay.parse_timestamp(resolved["boundary"]),
                                 resolved["value"]))
    resolved_cutoffs.sort(key=lambda item: item[0])
    training_cutoff = resolved_cutoffs[-1][1]
    head_fit_manifests = {
        "minutes": getattr(minutes_candidate, "fit_manifest", None),
        "shooting": getattr(shooting_heads, "fit_manifest", None),
        "counts": getattr(counts_model, "fit_manifest", None),
    }
    head_fit_manifest_hashes = {
        key: (mr.canonical_sha256(value) if isinstance(value, dict) else None)
        for key, value in head_fit_manifests.items()
    }
    source_versions = {
        "headImplementation": "task4_task5_task6_real_fitted_heads",
        "headAdapterContract": REAL_HEAD_ADAPTER_VERSION,
        "minutesHead": minutes.source_version,
        "shootingHead": shooting.source_version,
        "countsHead": counts.source_version,
        "minutesTrainingCutoff": str(minutes.training_cutoff),
        "shootingTrainingCutoff": str(shooting.training_cutoff),
        "countsTrainingCutoff": str(counts.training_cutoff),
        "countsArtifactManifestSha256": str(
            counts_manifest.get("manifestSha256") if isinstance(counts_manifest, dict)
            else getattr(counts_manifest, "get", lambda *_: None)("manifestSha256")),
        "minutesFitManifestSha256": str(head_fit_manifest_hashes.get("minutes")),
        "shootingFitManifestSha256": str(head_fit_manifest_hashes.get("shooting")),
        "countsFitManifestSha256": str(head_fit_manifest_hashes.get("counts")),
        "evidenceKind": REAL_EVIDENCE_KIND,
        "realHeadsPresent": "true",
    }
    return RealHeadsBundle(
        minutes=minutes, shooting=shooting, counts=counts,
        training_cutoff=training_cutoff, source_versions=source_versions,
        artifact_paths={key: str(value) for key, value in paths.items()})


def fit_real_baseline_exposure_provider(training_cases, training_outcomes, *,
                                        scoring_weights=None,
                                        training_cutoff=None):
    """Fit task 4's current-minutes donor comparator on training-split data."""
    candidate = ml_minutes.CurrentMinutesDonorCandidate()
    candidate.fit(
        list(training_cases or ()), training_outcomes or {},
        scoring_weights=dict(scoring_weights or mr.PRIMARY_WEIGHTS),
        training_cutoff=training_cutoff)
    donor_count = None
    try:
        donor_count = int((candidate.donor_arrays or {}).get("rowCount", 0))
    except Exception:
        donor_count = None
    return RealBaselineExposureProvider(
        candidate, source_version=getattr(
            candidate, "candidateVersion", "part2-task4-minutes-comparator-1"),
        training_cutoff=training_cutoff, donor_row_count=donor_count)


# ---------------------------------------------------------------------------
# Indexed strictly-earlier donor pool with fast equivalence-preserving sampling
class _RealDonorView:
    """List-like strictly-earlier view into a RealDonorPool."""

    def __init__(self, pool, *, prefix_end=None, indices=None, key=None):
        self.pool = pool
        self.prefix_end = int(prefix_end) if prefix_end is not None else None
        self.indices = tuple(indices) if indices is not None else None
        self.key = key
        self._complete_count = None

    def __len__(self):
        if self.prefix_end is not None:
            return self.prefix_end
        return len(self.indices or ())

    def __bool__(self):
        return len(self) > 0

    def __iter__(self):
        donors = self.pool.donors
        if self.prefix_end is not None:
            for index in range(self.prefix_end):
                yield donors[index]
        else:
            for index in self.indices or ():
                yield donors[index]

    def __getitem__(self, item):
        donors = self.pool.donors
        if self.prefix_end is not None:
            if isinstance(item, slice):
                return donors[slice(0, self.prefix_end)][item]
            index = int(item)
            if index < 0:
                index += self.prefix_end
            if index < 0 or index >= self.prefix_end:
                raise IndexError(item)
            return donors[index]
        indices = self.indices or ()
        if isinstance(item, slice):
            return [donors[i] for i in indices[item]]
        return donors[indices[int(item)]]

    def complete_discipline_count(self):
        if self._complete_count is None:
            if self.prefix_end is not None:
                self._complete_count = int(
                    self.pool.complete_prefix[self.prefix_end])
            else:
                flags = self.pool.complete_flags
                self._complete_count = int(sum(
                    1 for i in self.indices or () if flags[i]))
        return self._complete_count

    def sample_donors(self, minutes_array, case, rng):
        if len(self) == 0:
            raise mc.ComponentUnavailableError(
                "no eligible historical donors", code="NO_ELIGIBLE_DONORS")
        target_role = mc._case_role_target(case)
        groups = self.pool._group_structure(self.key, self, target_role)
        uniforms = rng.random(len(minutes_array))
        return self.pool._sample_grouped(groups, self, minutes_array, uniforms,
                                         target_role)


class RealDonorPool:
    """Strictly-earlier donor pool built from played outcomes.

    All donor entries come from ``ml_components.donor_pool_from_outcomes`` so
    strict availability rules are unchanged.  For the real training-split
    pool (no revision timestamps, all core-complete, sorted by target date)
    eligibility is an O(log N) prefix view and weighted donor sampling uses a
    grouped exponential-kernel categorical sampler that consumes one uniform
    draw per sample (same stream as the original per-donor scan).  Arbitrary
    pools fall back to the original donor_available scan but retain the fast
    grouped sampler where possible.
    """

    def __init__(self, donors, *, source="played_outcomes",
                 require_authoritative=False, evidence_kind=None,
                 donor_identity=None, scoring_config=None):
        self.donors = list(donors or ())
        self.source = str(source)
        self.require_authoritative = bool(require_authoritative)
        self.evidence_kind = (
            str(evidence_kind) if evidence_kind not in (None, "")
            else ("real" if self.require_authoritative and self.donors
                  and all(item.get("authoritative") is True
                          and not item.get("diagnosticOnly")
                          for item in self.donors)
                  else "diagnostic_or_unspecified"))
        self.diagnostic_only = bool(
            self.require_authoritative is False
            or self.evidence_kind != "real"
            or any(item.get("diagnosticOnly") is True
                   for item in self.donors))
        self.authoritative = bool(
            self.require_authoritative and self.donors
            and not self.diagnostic_only
            and all(item.get("authoritative") is True
                    and item.get("sourceVerified") is True
                    and item.get("availabilityKind") == "exact_timestamp"
                    and not item.get("diagnosticOnly")
                    for item in self.donors))
        self.scoring_config = copy.deepcopy(scoring_config) if isinstance(
            scoring_config, dict) else None
        self.identity = copy.deepcopy(donor_identity) if isinstance(
            donor_identity, dict) else None
        if self.identity is None:
            self.identity = self._build_identity()
        self._dates = [str(d.get("targetDate") or "") for d in self.donors]
        self._sorted = all(
            self._dates[i] <= self._dates[i + 1]
            for i in range(len(self._dates) - 1))
        self._all_core = all(bool(d.get("coreComplete")) for d in self.donors)
        self._has_known = any(bool(d.get("revisionKnownFrom")) for d in self.donors)
        # Strict authoritative pools always use per-case exact timestamp
        # eligibility; date-only/no-timestamp fast-prefix is diagnostic only.
        self._fast_prefix = bool(
            not self.require_authoritative and self._sorted
            and self._all_core and not self._has_known)
        self.complete_flags = [bool(d.get("disciplineComplete")) for d in self.donors]
        self.complete_prefix = np.zeros(len(self.donors) + 1, dtype=np.int64)
        if self.complete_flags:
            self.complete_prefix[1:] = np.cumsum(
                np.asarray(self.complete_flags, dtype=np.int64))
        self._view_cache = {}
        self._group_cache = {}

    def _build_identity(self):
        ledger = mce.donor_ledger(self.donors)
        cutoff = None
        max_availability = None
        for donor in self.donors:
            known = donor.get("revisionKnownFrom")
            if donor.get("availabilityKind") == "exact_timestamp" and known:
                try:
                    canonical = mr.replay.canonical_timestamp(
                        known, label="donor availability")
                except Exception:
                    continue
                if max_availability is None or canonical > max_availability:
                    max_availability = canonical
        if self.donors:
            cutoff = max_availability
        identity = {
            "available": bool(self.donors) and (
                not self.require_authoritative or self.authoritative),
            "contractVersion": mce.COMPOSER_EVIDENCE_CONTRACT_VERSION,
            "ledgerVersion": mce.DONOR_LEDGER_VERSION,
            "sourceType": ("verified_outcome_revision_rows"
                           if self.require_authoritative
                           else "diagnostic_outcome_rows"),
            "source": self.source,
            "policy": ("strictly_earlier_verified_revision_donors"
                       if self.require_authoritative
                       else "diagnostic_donors_strict_timestamp_when_known"),
            "authoritative": bool(self.authoritative),
            "diagnosticOnly": bool(not self.authoritative),
            "requireAuthoritativeRequested": bool(self.require_authoritative),
            "evidenceKind": self.evidence_kind,
            "syntheticOnly": bool(
                self.evidence_kind != "real"
                and mce.is_fixture_or_diagnostic_kind(self.evidence_kind)),
            "notRealEvidence": bool(
                self.require_authoritative and not self.authoritative),
            "fitInformationCutoff": cutoff,
            "donorFitInformationCutoff": cutoff,
            "maxInputAvailability": max_availability,
            "donorCount": len(self.donors),
            "completeDisciplineDonorCount": int(sum(
                1 for donor in self.donors
                if donor.get("disciplineComplete"))),
            "donorOutcomeIdsSha256": mce.canonical_sha256(sorted({
                str(item.get("outcomeId")
                    or str(item.get("donorId") or "").split(":", 1)[-1])
                for item in self.donors})),
            "ledger": ledger,
            "ledgerSha256": mce.donor_ledger_sha256(ledger),
            "scope": None,
            "scoreConfig": (
                {key: self.scoring_config.get(key)
                 for key in ("scoringVersion", "scoringWeightsSha256",
                             "disciplineRequired")}
                if isinstance(self.scoring_config, dict) else None),
            "representation": mce.REPRESENTATION_RESCOREABLE_BOX,
            "cutoffStrictlyBeforeAllEvaluatedOrigins": None,
            "evaluationMembershipDisjoint": None,
            "headTrainingIntersectionCount": None,
            "headTrainingUnionUsed": False,
            "missingSharedDonorSet": bool(not self.donors and self.require_authoritative),
            "strictEarlierRule": (
                "donor exact revisionKnownFrom < case origin and <= donor fit "
                "cutoff; date-only/unknown rejected"
                if self.require_authoritative else
                "diagnostic: exact revisionKnownFrom < origin when known, "
                "otherwise targetDate < origin day; never strict authority"),
            "blockers": ([
                "no_authoritative_donor_rows"] if not self.authoritative else []),
            "reason": (None if self.authoritative else
                       ("no_authoritative_donor_rows"
                        if not self.donors else "non_authoritative_donor_rows")),
        }
        return identity

    def summary(self):
        return mce.compact_donor_identity(self.identity)

    @classmethod
    def from_outcomes(cls, outcomes, *, source="played_outcomes",
                      scoring_weights=None, require_authoritative=False,
                      revision_store=None, retained_source=None, cutoff=None,
                      scope=None,
                      expected_scoring_version=None,
                      expected_model_version=None,
                      completion_check=None, evidence_kind=None,
                      donor_identity=None, store=None, outcome_store=None,
                      source_verifier=None, donor_verifier=None,
                      verifier=None):
        if retained_source is not None and revision_store is None:
            revision_store = retained_source
        if revision_store is None:
            revision_store = store or outcome_store
        report = {}
        scoring_config = None
        if scoring_weights is not None:
            try:
                scoring_config = mce.scoring_config_metadata(scoring_weights)
            except mce.ComposerEvidenceError:
                scoring_config = None
        donors = mc.donor_pool_from_outcomes(
            outcomes, scoring_weights=scoring_weights,
            require_authoritative=require_authoritative,
            revision_store=revision_store, retained_source=retained_source,
            cutoff=cutoff, scope=scope,
            expected_scoring_version=expected_scoring_version,
            expected_model_version=expected_model_version,
            completion_check=completion_check,
            evidence_kind=evidence_kind, report=report,
            source_verifier=source_verifier, donor_verifier=donor_verifier,
            verifier=verifier)
        if require_authoritative:
            if not report.get("independentSourceVerified"):
                donors = []
            # Defense in depth: enforce strict fields on every donor even if a
            # caller produced entries through another path.
            strict = []
            for donor in donors:
                if not isinstance(donor, dict):
                    continue
                if donor.get("authoritative") is not True or                         donor.get("diagnosticOnly") is True:
                    continue
                if donor.get("sourceVerified") is not True:
                    continue
                if donor.get("availabilityKind") != "exact_timestamp":
                    continue
                if not donor.get("revisionId") or not donor.get("revisionHash"):
                    continue
                if not mce.classify_availability(
                        donor.get("revisionKnownFrom"))["strictEarlierEligible"]:
                    continue
                if scoring_weights is not None and not donor.get("evidence"):
                    continue
                strict.append(donor)
            donors = strict
        identity = copy.deepcopy(donor_identity) if isinstance(
            donor_identity, dict) else None
        pool_evidence_kind = (
            "real" if require_authoritative and donors and all(
                item.get("authoritative") is True for item in donors)
            else (str(evidence_kind) if evidence_kind not in (None, "")
                  else report.get("evidenceKind")
                  or ("diagnostic_fixture" if report.get("fixtureMarkers")
                      else "diagnostic_or_unspecified")))
        pool = cls(
            donors, source=source,
            require_authoritative=require_authoritative,
            evidence_kind=pool_evidence_kind,
            donor_identity=identity, scoring_config=scoring_config)
        # Fold the filtering report into the pool identity without weakening
        # explicitly supplied provenance.
        base = pool.identity
        for key in (
                "blockId", "flow", "fitInformationCutoff",
                "fitInformationCutoffBoundary", "fitInformationCutoffSource",
                "maxInputAvailability", "donorOutcomeIdsSha256",
                "evaluationOutcomeIdsSha256", "scope", "manifestSha256",
                "sourceType", "donorManifestVersion", "ledgerSha256",
                "headTrainingIntersectionCount", "headTrainingUnionUsed",
                "missingSharedDonorSet", "cutoffStrictlyBeforeAllEvaluatedOrigins",
                "evaluationMembershipDisjoint", "evidenceDisposition",
                "fixtureMarkers", "sourceVerification",
                "sourceVerificationContractVersion",
                "independentSourceVerified", "retainedSourceDigest",
                "resolutionSource"):
            if key in report and report[key] not in (None, ""):
                base[key] = copy.deepcopy(report[key])
        base.setdefault("exclusionCounts", copy.deepcopy(
            report.get("exclusionCounts") or {}))
        base["blockers"] = sorted(set(
            list(base.get("blockers") or [])
            + list(report.get("blockers") or [])))
        if require_authoritative:
            if not base.get("authoritative"):
                base["diagnosticOnly"] = True
                base["available"] = False
            else:
                base["diagnosticOnly"] = False
                base["available"] = bool(pool.donors)
        else:
            base["diagnosticOnly"] = True
            base["available"] = bool(pool.donors)
        if require_authoritative and not report.get(
                "independentSourceVerified"):
            base["sourceType"] = "unverified_outcomes_diagnostic_only"
            base["policy"] = "diagnostic_unverified_outcomes_only"
            base["sourceResolution"] = report.get("resolutionSource")
        base["authoritative"] = bool(base.get("authoritative")
                                     and not base.get("diagnosticOnly"))
        pool.identity = base
        return pool

    def __len__(self):
        return len(self.donors)

    def __iter__(self):
        return iter(self.donors)

    def __getitem__(self, item):
        return self.donors[item]

    def eligible_for(self, case):
        target_day = mc._day(case.get("targetDate"))
        origin = case.get("origin")
        origin_day = mc._day(origin)
        if not target_day or not origin or not origin_day:
            return _RealDonorView(self, prefix_end=0, key=("empty",))
        if self._fast_prefix and not self.require_authoritative:
            threshold = min(target_day, origin_day)
            bound = bisect_left(self._dates, threshold)
            key = ("prefix", bound)
            cached = self._view_cache.get(key)
            if cached is None:
                cached = _RealDonorView(self, prefix_end=bound, key=key)
                if len(self._view_cache) > 512:
                    self._view_cache.clear()
                self._view_cache[key] = cached
            return cached
        key = ("scan", target_day, origin_day,
               origin if (self._has_known or self.require_authoritative) else None,
               bool(self.require_authoritative))
        cached = self._view_cache.get(key)
        if cached is not None:
            return cached
        scoring_version = (
            self.scoring_config.get("scoringVersion")
            if isinstance(self.scoring_config, dict) else None)
        indices = []
        for index, donor in enumerate(self.donors):
            if not donor.get("coreComplete"):
                continue
            if not mc.donor_available(
                    donor, case,
                    require_authoritative=self.require_authoritative):
                continue
            if self.require_authoritative and scoring_version and \
                    donor.get("scoringVersion") not in (None, "") and \
                    str(donor.get("scoringVersion")) != str(scoring_version):
                continue
            indices.append(index)
        view = _RealDonorView(self, indices=indices, key=key)
        if len(self._view_cache) > 512:
            self._view_cache.clear()
        self._view_cache[key] = view
        return view

    def _group_structure(self, view_key, view, target_role):
        cache_key = (view_key, target_role)
        cached = self._group_cache.get(cache_key)
        if cached is not None:
            return cached
        grouped = {}
        order = []
        for donor in view:
            role_weight = float(mc._donor_role_weight(donor, target_role))
            key = (float(donor["minutes"]), role_weight)
            bucket = grouped.get(key)
            if bucket is None:
                bucket = []
                grouped[key] = bucket
                order.append(key)
            bucket.append(donor)
        # Sort groups by donor minutes (ascending) then role weight so the
        # split at target minutes is contiguous.  Within-group selection stays
        # uniform because every member has identical sampling weight.
        order.sort(key=lambda item: (item[0], item[1]))
        minutes = np.asarray([item[0] for item in order], dtype=float)
        role_weights = np.asarray([item[1] for item in order], dtype=float)
        counts = np.asarray([len(grouped[item]) for item in order], dtype=np.int64)
        members = [grouped[item] for item in order]
        if not order:
            structure = {
                "minutes": minutes, "roleWeights": role_weights,
                "counts": counts, "members": members,
                "alphaPrefix": np.zeros(0, dtype=float),
                "betaPrefix": np.zeros(0, dtype=float),
                "alphaCum": np.zeros(0, dtype=float),
                "betaCum": np.zeros(0, dtype=float),
            }
        else:
            alpha = counts.astype(float) * role_weights * np.exp(minutes / 6.0)
            beta = counts.astype(float) * role_weights * np.exp(-minutes / 6.0)
            # *_prefix has length G+1; *_cum has length G for searchsorted over
            # per-group cumulative totals.
            structure = {
                "minutes": minutes, "roleWeights": role_weights,
                "counts": counts, "members": members,
                "alphaPrefix": np.concatenate(([0.0], np.cumsum(alpha))),
                "betaPrefix": np.concatenate(([0.0], np.cumsum(beta))),
                "alphaCum": np.cumsum(alpha),
                "betaCum": np.cumsum(beta),
            }
        if len(self._group_cache) > 256:
            self._group_cache.clear()
        self._group_cache[cache_key] = structure
        return structure

    def _sample_grouped(self, groups, view, minutes_array, uniforms, target_role):
        minutes_target = np.asarray(minutes_array, dtype=float)
        n = len(minutes_target)
        if n == 0:
            return []
        group_minutes = groups["minutes"]
        group_count = len(group_minutes)
        if group_count == 0:
            raise mc.ComponentUnavailableError(
                "no eligible historical donors", code="NO_ELIGIBLE_DONORS")
        counts = groups["counts"]
        members = groups["members"]
        alpha_prefix = groups["alphaPrefix"]
        beta_prefix = groups["betaPrefix"]
        alpha_cum = groups["alphaCum"]
        beta_cum = groups["betaCum"]
        total_beta = float(beta_prefix[-1])
        selected = []
        for index in range(n):
            m = float(minutes_target[index])
            u = float(uniforms[index])
            if not math.isfinite(m):
                m = 0.0
            if not (0.0 <= u < 1.0):
                u = min(max(u, 0.0), np.nextafter(1.0, 0.0))
            exp_neg = math.exp(-m / 6.0)
            exp_pos = math.exp(m / 6.0)
            split = int(np.searchsorted(group_minutes, m, side="right"))
            left_alpha = float(alpha_prefix[split])
            right_beta = total_beta - float(beta_prefix[split])
            left_total = exp_neg * left_alpha
            right_total = exp_pos * right_beta
            total = left_total + right_total
            if not math.isfinite(total) or total <= 0:
                # Degenerate fallback matching uniform probability branch.
                donor_index = min(int(u * len(view)), len(view) - 1)
                selected.append(view[donor_index])
                continue
            target = u * total
            if target < left_total and split > 0:
                scaled = target * exp_pos  # target / exp(-m/6)
                group_index = int(np.searchsorted(alpha_cum, scaled, side="right"))
                if group_index >= split:
                    group_index = split - 1
                before = exp_neg * float(
                    alpha_prefix[group_index])
                group_weight = exp_neg * float(
                    alpha_prefix[group_index + 1] - alpha_prefix[group_index])
                offset = (target - before) / group_weight if group_weight > 0 else 0.0
            else:
                target2 = max(0.0, target - left_total)
                scaled = target2 * exp_neg  # target2 / exp(m/6)
                baseline_beta = float(beta_prefix[split])
                group_index = int(np.searchsorted(
                    beta_cum, baseline_beta + scaled, side="right"))
                if group_index < split:
                    group_index = split
                if group_index >= group_count:
                    group_index = group_count - 1
                before_beta = float(beta_prefix[group_index]) - baseline_beta
                before = exp_pos * before_beta
                group_weight = exp_pos * float(
                    beta_prefix[group_index + 1] - beta_prefix[group_index])
                offset = (target2 - before) / group_weight if group_weight > 0 else 0.0
            offset = min(max(offset, 0.0), np.nextafter(1.0, 0.0))
            member_count = int(counts[group_index])
            member_index = min(int(offset * member_count), member_count - 1)
            selected.append(members[group_index][member_index])
        return selected


def donor_pool_from_training_outcomes(outcomes, *, source=DEFAULT_DONOR_POLICY,
                                      scoring_weights=None,
                                      require_authoritative=False,
                                      revision_store=None, retained_source=None,
                                      cutoff=None, scope=None,
                                      expected_scoring_version=None,
                                      expected_model_version=None,
                                      completion_check=None,
                                      evidence_kind=None,
                                      donor_identity=None,
                                      store=None, outcome_store=None,
                                      source_verifier=None,
                                      donor_verifier=None, verifier=None):
    """Build the real evaluation donor pool from training-split outcomes only.

    ``require_authoritative=True`` enforces exact observation timestamps,
    revision identity/hash, completion/scoring discipline and real (non-
    fixture) evidence end-to-end; missing/date-only/unverified rows never
    enter the authoritative pool.  D23: strict authority also requires an
    independently verified retained revision source/verifier; a raw outcomes
    map alone is diagnostic only.
    """
    return RealDonorPool.from_outcomes(
        outcomes, source=source, scoring_weights=scoring_weights,
        require_authoritative=require_authoritative,
        revision_store=revision_store, retained_source=retained_source,
        cutoff=cutoff, scope=scope,
        expected_scoring_version=expected_scoring_version,
        expected_model_version=expected_model_version,
        completion_check=completion_check, evidence_kind=evidence_kind,
        donor_identity=donor_identity, store=store,
        outcome_store=outcome_store, source_verifier=source_verifier,
        donor_verifier=donor_verifier, verifier=verifier)


# ---------------------------------------------------------------------------
# Real-head candidate construction and artifact export
def build_real_components_candidate(
        heads, *, baseline_exposure_provider=None, donors=None, arm=None,
        ablation="combined", dependence_mode="donor_rank",
        fallback_mode="exclude", candidate_version=REAL_HEADS_CANDIDATE_VERSION,
        candidate_id=REAL_HEADS_CANDIDATE_ID, training_cutoff=None,
        shrinkage=0.5, eig_floor=1e-6, min_donor_rows=12,
        min_oof_rows=30, donor_identity=None,
        require_authoritative=False):
    """Build a task 7 ``ComponentsCandidate`` wired to the real task 4-6 heads."""
    if isinstance(heads, dict):
        minutes = heads.get("minutes")
        shooting = heads.get("shooting")
        counts = heads.get("counts")
        bundle_versions = heads.get("source_versions") or {}
        bundle_cutoff = heads.get("training_cutoff")
    else:
        minutes = heads.minutes
        shooting = heads.shooting
        counts = heads.counts
        bundle_versions = getattr(heads, "source_versions", {}) or {}
        bundle_cutoff = getattr(heads, "training_cutoff", None)
    if minutes is None or shooting is None or counts is None:
        raise ValueError("real head bundle requires minutes, shooting and counts heads")
    if arm is None:
        arm = "independent_heads"
    raw_cutoff = training_cutoff if training_cutoff not in (None, "") else bundle_cutoff
    if raw_cutoff in (None, ""):
        head_cutoffs = [getattr(head, "training_cutoff", None)
                        for head in (minutes, shooting, counts)
                        if getattr(head, "training_cutoff", None) not in (None, "")]
        if head_cutoffs:
            resolved = []
            for value in head_cutoffs:
                cutoff_info = mr.replay.resolve_cutoff(
                    value, label="head trainingCutoff")
                resolved.append((mr.replay.parse_timestamp(
                    cutoff_info["boundary"]), cutoff_info["value"]))
            resolved.sort(key=lambda item: item[0])
            raw_cutoff = resolved[-1][1]
    if raw_cutoff in (None, "") or mr.replay.is_placeholder_cutoff(raw_cutoff):
        raise ValueError(
            "real components candidate requires a resolvable non-placeholder "
            "training cutoff from heads or caller")
    try:
        cutoff = mr.replay.resolve_cutoff(
            raw_cutoff, label="real components trainingCutoff")["value"]
    except ValueError as error:
        raise ValueError(str(error)) from error
    if baseline_exposure_provider is None:
        raise ValueError(
            "real ablation builds between shooting/non-shooting ablations and "
            "baseline exposure require an explicit baseline_exposure_provider")
    source_versions = {
        "headImplementation": "task4_task5_task6_real_fitted_heads",
        "headAdapterContract": REAL_HEAD_ADAPTER_VERSION,
        "evidenceKind": REAL_EVIDENCE_KIND,
        "realHeadsPresent": "true",
        "realHeadsPendingIntegration": "false",
        "minutesHead": mc._head_source_version(minutes),
        "shootingHead": mc._head_source_version(shooting),
        "countsHead": mc._head_source_version(counts),
        "baselineExposureProvider": mc._head_source_version(
            baseline_exposure_provider),
        "donorPolicy": (donors.source if isinstance(donors, RealDonorPool)
                        else "explicit_or_outcome_donors"),
        "integrationModuleVersion": REAL_HEADS_MODULE_VERSION,
    }
    resolved_donor_identity = donor_identity
    if resolved_donor_identity is None and isinstance(donors, RealDonorPool):
        resolved_donor_identity = donors.identity
    if isinstance(resolved_donor_identity, dict):
        source_versions["donorIdentitySha256"] = mce.canonical_sha256(
            resolved_donor_identity)
        source_versions["donorAuthoritative"] = (
            "true" if resolved_donor_identity.get("authoritative") else "false")
        source_versions["donorEvidenceKind"] = str(
            resolved_donor_identity.get("evidenceKind") or "unspecified")
        if resolved_donor_identity.get("ledgerSha256"):
            source_versions["donorLedgerSha256"] = str(
                resolved_donor_identity["ledgerSha256"])
        if resolved_donor_identity.get("fitInformationCutoff") not in (None, ""):
            source_versions["donorFitInformationCutoff"] = str(
                resolved_donor_identity["fitInformationCutoff"])
    if require_authoritative and isinstance(donors, RealDonorPool) and             not donors.authoritative:
        raise mc.ComponentUnavailableError(
            "authoritative real components candidate cannot consume a "
            "diagnostic donor pool",
            code="NON_AUTHORITATIVE_DONOR_POOL")
    for key, value in bundle_versions.items():
        source_versions.setdefault(str(key), str(value))
    for label, head in (("minutes", minutes), ("shooting", shooting),
                        ("counts", counts)):
        head_cutoff = getattr(head, "training_cutoff", None)
        if head_cutoff in (None, ""):
            continue
        try:
            head_boundary = mr.replay.parse_timestamp(
                mr.replay.resolve_cutoff(
                    head_cutoff, label=f"{label} head training cutoff")["boundary"])
            combined_boundary = mr.replay.parse_timestamp(
                mr.replay.resolve_cutoff(
                    cutoff, label="components training cutoff")["boundary"])
        except ValueError as error:
            raise ValueError(str(error)) from error
        if head_boundary > combined_boundary:
            raise ValueError(
                f"components trainingCutoff {cutoff!r} precedes {label} head "
                f"trainingCutoff {head_cutoff!r}")
    candidate = mc.ComponentsCandidate(
        minutes_head=minutes, shooting_head=shooting, counts_head=counts,
        baseline_exposure_provider=baseline_exposure_provider,
        donors=donors, arm=arm, ablation=ablation,
        dependence_mode=dependence_mode, fallback_mode=fallback_mode,
        candidate_id=candidate_id, candidate_version=candidate_version,
        evidence_kind=REAL_EVIDENCE_KIND, training_cutoff=cutoff,
        source_versions=source_versions, shrinkage=shrinkage,
        eig_floor=eig_floor, min_donor_rows=min_donor_rows,
        min_oof_rows=min_oof_rows, donor_identity=resolved_donor_identity,
        require_authoritative=require_authoritative)
    # Aggregate head fit-artifact outcome IDs into the composer manifest so
    # cross-lead/cross-fold evaluated outcomes cannot hide in any head fit.
    head_manifest_candidates = []
    for head in (minutes, shooting, counts):
        inner = (getattr(head, "candidate", None)
                 or getattr(head, "heads", None)
                 or getattr(head, "model", None) or head)
        manifest = getattr(inner, "fit_manifest", None)
        if isinstance(manifest, dict):
            head_manifest_candidates.append(manifest)
    if head_manifest_candidates:
        outcome_ids = sorted({
            str(item) for manifest in head_manifest_candidates
            for item in (manifest.get("trainingOutcomeIds") or [])})
        starts = [str((manifest.get("trainingOutcomeDateRange") or {}).get("from"))
                  for manifest in head_manifest_candidates
                  if (manifest.get("trainingOutcomeDateRange") or {}).get("from")]
        ends = [str((manifest.get("trainingOutcomeDateRange") or {}).get("to"))
                for manifest in head_manifest_candidates
                if (manifest.get("trainingOutcomeDateRange") or {}).get("to")]
        date_range = ({"from": min(starts), "to": max(ends)}
                      if starts and ends else None)
        candidate.fit_manifest = candidate._build_fit_manifest(
            training_outcome_ids=outcome_ids,
            outcome_date_range=date_range,
            execution_timestamp=candidate._fit_execution_timestamp)
    return candidate


def _iso_week(day_value):
    day = str(day_value)[:10]
    parsed = date.fromisoformat(day)
    iso = parsed.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def select_chronological_cohort(cases, outcomes, *, split="development",
                                lead_offsets=(1,), date_count=14,
                                cap_per_date=100, scoring_weights=None):
    """Deterministic bounded chronological development cohort.

    Evenly spaced target dates across the frozen split's observed dates,
    lead-offset-1 played verified complete usable outcomes, uniform stride cap
    per date.  Mirrors the task 2 descriptive simulator-comparison cohort
    definition (14 dates, cap 100/date -> 1,268 cases over 7 NBA weeks).

    Outcomes carrying status/box evidence are classified with the shared A17a
    evidence rules under ``scoring_weights`` (default: canonical primary league
    weights); unverified required discipline and unknown/corrupt outcomes are
    excluded from the authoritative cohort and preserved in a separately
    labelled diagnostic cohort summary.
    """
    from . import grading_evidence
    effective_weights = (dict(scoring_weights) if scoring_weights is not None
                         else dict(mr.PRIMARY_WEIGHTS))
    split_cases = [case for case in cases
                   if case.get("split") == split]
    all_dates = sorted({str(case["targetDate"])[:10] for case in split_cases})
    if date_count and len(all_dates) > int(date_count):
        indices = np.linspace(0, len(all_dates) - 1,
                              int(date_count)).round().astype(int).tolist()
        selected_dates = [all_dates[i] for i in sorted(set(indices))]
    else:
        selected_dates = list(all_dates)
    selected_set = set(selected_dates)
    lead_set = {str(item) for item in lead_offsets}
    eligible_by_date = {day: [] for day in selected_dates}
    exclusions = Counter()
    provisional_outcomes = {}
    outcome_evidence = {}
    for case in split_cases:
        day = str(case.get("targetDate") or "")[:10]
        if day not in selected_set:
            continue
        outcome = outcomes.get(case.get("outcomeId"))
        coverage = case.get("coverage") or {}
        if str(case.get("originLeadOffsetDays")) not in lead_set:
            exclusions["non_lead_offset_origin"] += 1
            continue
        if not outcome or not outcome.get("playedVerified"):
            exclusions["not_played_or_missing_outcome"] += 1
            continue
        has_evidence_fields = isinstance(outcome, dict) and (
            "status" in outcome or "boxScore" in outcome)
        if has_evidence_fields:
            classification = mf.outcome_evidence(outcome, effective_weights)
            evidence = grading_evidence.evidence_summary(classification)
            oid = str(case.get("outcomeId"))
            outcome_evidence[oid] = evidence
            if grading_evidence.is_provisional_played(classification):
                exclusions["unverified_required_discipline"] += 1
                provisional_outcomes[oid] = {
                    "outcomeId": oid,
                    "provisionalActual": mf.outcome_diagnostic_score(
                        outcome, effective_weights),
                    "evidence": evidence,
                    "cohortTag": "diagnostic_provisional_unverified_scoring_evidence",
                    "authoritative": False,
                    "diagnosticOnly": True,
                }
                continue
            if not grading_evidence.is_authoritative_played(classification):
                exclusions["outcome_evidence_" + str(
                    evidence.get("scoringReason") or evidence.get("resultState")
                    or "unavailable")] += 1
                continue
        if not coverage.get("usableForPlayedModeling"):
            exclusions["coverage_unusable_for_played_modeling"] += 1
            continue
        if coverage.get("statusOverride"):
            exclusions["official_status_override"] += 1
            continue
        eligible_by_date[day].append(case)
    selected = []
    per_date = {}
    for day in selected_dates:
        pool = sorted(eligible_by_date[day], key=lambda item: (
            str(item.get("caseId")), str(item.get("gameId")),
            str(item.get("playerId"))))
        if not pool:
            continue
        cap = int(cap_per_date) if cap_per_date else len(pool)
        if len(pool) <= cap:
            chosen = list(pool)
        else:
            positions = sorted(set(
                int(round(value)) for value in np.linspace(0, len(pool) - 1, cap)))
            chosen = [pool[position] for position in positions]
        for case in chosen:
            selected.append(case)
        origins = sorted({str(case.get("origin")) for case in chosen})
        per_date[day] = {
            "eligibleCases": len(pool),
            "selectedCases": len(chosen),
            "distinctSelectedOutcomes": len({case.get("outcomeId") for case in chosen}),
            "origins": origins,
        }
    selected.sort(key=lambda item: (
        str(item.get("targetDate")), str(item.get("origin")),
        str(item.get("gameId")), str(item.get("playerId"))))
    weeks = sorted({_iso_week(case.get("targetDate")) for case in selected})
    return {
        "cases": selected,
        "meta": {
            "definition": (
                "Deterministic stratified chronological cohort: evenly spaced "
                "target dates across frozen split dates, lead-offset-1 origin "
                "per played verified outcome, uniform-stride cap per date, "
                "excluding official status override and coverage-unusable cases."),
            "split": split,
            "requestedDateCount": int(date_count) if date_count else None,
            "capPerDate": int(cap_per_date) if cap_per_date else None,
            "selectedDates": selected_dates,
            "selectedCases": len(selected),
            "selectedDistinctOutcomes": len({c.get("outcomeId") for c in selected}),
            "weekBlocks": weeks,
            "weekBlockCount": len(weeks),
            "weightSum": round(float(sum(
                float(case.get("caseWeight", 1.0)) for case in selected)), 6),
            "perDate": per_date,
            "exclusionCounts": dict(sorted(exclusions.items())),
            "scoringWeights": effective_weights,
            "selectionStrideRule": (
                "sort eligible cases per date by (caseId, gameId, playerId); if "
                "eligibleCases > capPerDate choose unique sorted rounded "
                "linspace(0, eligibleCases-1, capPerDate) positions"),
            "provisionalScoringCohort": {
                "recordType": "provisional_historical_summary",
                "cohortTag": "diagnostic_provisional_unverified_scoring_evidence",
                "authoritative": False,
                "diagnosticOnly": True,
                "excludedFromPrimary": True,
                "reason": "DISCIPLINE_UNVERIFIED_REQUIRED",
                "outcomeCount": len(provisional_outcomes),
                "outcomeIds": sorted(provisional_outcomes),
                "outcomes": provisional_outcomes,
            },
        },
    }


def export_real_predictions_artifacts(
        directory, candidate, cases, outcomes, *, scoring_weights=None,
        league_id=None, scoring_version=None, draw_count=320,
        cohort_meta=None, export_arm=None, export_ablation=None,
        dependence_mode="donor_rank", fallback_mode="exclude",
        evaluation_split="development"):
    """Export compact real-head box predictions + fit manifest for task 8.

    Stores complete coherent box lines via a unique-line table plus per-case
    draw indices (similar to task 3's compact export), float64 per-draw
    aligned minutes and the exact centrally rescored draws under the active
    (possibly minute-weighted) scoring configuration, plus canonical case
    identities/statuses.  Every exported box/minutes/score draw is validated
    and independently rescored from the exported arrays before writing.  This
    replaces task 7's fixture/mock placeholder with explicitly labelled
    real-head development predictions on the bounded chronological cohort.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
    scoring_version = scoring_version or model_module.scoring_version(weights)
    n = int(draw_count)
    ordered_cases = sorted(cases, key=lambda item: (
        str(item.get("targetDate")), str(item.get("origin")),
        str(item.get("gameId")), str(item.get("playerId"))))
    if not ordered_cases:
        raise ValueError("real export requires at least one case")
    box_fields = list(mc.BOX_FIELDS)
    line_index_by_line = {}
    line_table = []
    score_matrix = np.zeros((len(ordered_cases), n), dtype=np.float64)
    minutes_matrix = np.zeros((len(ordered_cases), n), dtype=np.float64)
    draw_indices = np.zeros((len(ordered_cases), n), dtype=np.int32)
    case_weights = np.zeros(len(ordered_cases), dtype=np.float32)
    row_seed = np.zeros(len(ordered_cases), dtype=np.uint64)
    row_played = np.zeros(len(ordered_cases), dtype=np.uint8)
    row_override = np.zeros(len(ordered_cases), dtype=np.uint8)
    row_status = np.zeros(len(ordered_cases), dtype=np.uint8)
    status_labels = {0: "usable", 1: "fallback", 2: "excluded"}
    records = []
    status_counts = Counter()
    fallback_reason_counts = Counter()
    contract_status_counts = Counter()
    fallback_source_version_counts = Counter()
    max_output_score_rescore_diff = 0.0
    for index, case in enumerate(ordered_cases):
        outcome = outcomes.get(case.get("outcomeId")) or {}
        seed = int(case.get("seed", mf.case_seed(
            case["origin"], case["targetDate"], case["gameId"],
            case["playerId"], scoring_version, case["featureVersion"])))
        row_seed[index] = np.uint64(seed)
        case_weights[index] = np.float32(float(case.get("caseWeight", 1.0)))
        played = bool(outcome.get("playedVerified"))
        override = bool((case.get("coverage") or {}).get("statusOverride"))
        row_played[index] = np.uint8(1 if played else 0)
        row_override[index] = np.uint8(1 if override else 0)
        if override:
            output = _status_override_output(candidate, case, n, seed, weights)
        else:
            output = candidate.predict(
                case, draw_count=n, seed=seed, scoring_weights=weights)
        if output.get("scoreDraws") is None or str(
                (output.get("coverage") or {}).get("status") or "").casefold() == "excluded":
            raise ValueError(
                f"cannot export excluded/evidence-invalid case {case.get('caseId')}: "
                f"{(output.get('coverage') or {}).get('reason')}")
        if output.get("scoringVersion") != scoring_version:
            raise ValueError(
                "candidate output scoringVersion mismatch for case "
                f"{case['caseId']}")
        box = output.get("boxScoreDraws")
        if not isinstance(box, dict) or any(
                field not in box or len(box[field]) != n for field in box_fields):
            raise ValueError("candidate output must contain complete boxScoreDraws")
        minutes_draws = output.get("minutesDraws")
        if minutes_draws is None:
            raise ValueError(
                "candidate output must contain aligned minutesDraws for export")
        try:
            resolved_box = sl.resolve_box_arrays(
                {field: box[field] for field in box_fields},
                context=f"real export case {case['caseId']}")
            box_arrays = resolved_box["fields"]
            minutes = sl.validate_minutes_array(
                minutes_draws, label="real export minutesDraws", length=n,
                allow_zero=True)
            score_draws = np.asarray(sl.score_box_arrays(
                box_arrays, weights, minutes=minutes,
                context=f"real export case {case['caseId']}"), dtype=np.float64)
        except sl.ScoringLineError as error:
            raise ValueError(str(error)) from error
        if score_draws.shape != (n,) or not np.all(np.isfinite(score_draws)):
            raise ValueError("canonical rescored draws are misaligned/non-finite")
        given_scores = output.get("scoreDraws")
        if given_scores is None:
            raise ValueError("candidate output must contain scoreDraws")
        given = np.asarray(given_scores, dtype=np.float64)
        if given.shape != (n,) or not np.all(np.isfinite(given)):
            raise ValueError("candidate scoreDraws length mismatch")
        output_diff = float(np.max(np.abs(given - score_draws))) if n else 0.0
        if output_diff > 0.011:
            raise ValueError(
                "candidate scoreDraws disagree with canonical box/minutes rescore")
        max_output_score_rescore_diff = max(
            max_output_score_rescore_diff, output_diff)
        score_matrix[index, :] = score_draws
        minutes_matrix[index, :] = minutes
        resolved_box_lists = {
            field: [int(value) for value in np.asarray(box_arrays[field]).tolist()]
            for field in box_fields
        }
        for draw_index in range(n):
            line = tuple(resolved_box_lists[field][draw_index]
                         for field in box_fields)
            line_id = line_index_by_line.get(line)
            if line_id is None:
                line_id = len(line_table)
                line_index_by_line[line] = line_id
                line_table.append(line)
            draw_indices[index, draw_index] = line_id
        coverage = output.get("coverage") or {}
        status = str(coverage.get("status") or "usable")
        fallback_draws = sum(
            1 for flag in output.get("fallbackFlags") or [] if bool(flag))
        contract_status = mpc.classify_output(output)
        contract_status_counts[str(contract_status)] += 1
        outcome = (output.get("predictionOutcome")
                   if isinstance(output.get("predictionOutcome"), dict) else {})
        fallback_meta = (
            output.get("fallbackMetadata")
            or outcome.get("fallbackMetadata")
            or (coverage.get("fallback") if isinstance(coverage, dict) else None))
        fallback_meta = (copy.deepcopy(fallback_meta)
                         if isinstance(fallback_meta, dict) else None)
        if status == "usable" and fallback_draws:
            status_for_row = "fallback"
        elif contract_status == mpc.STATUS_FALLBACK:
            status_for_row = "fallback"
        elif status in ("usable", "fallback", "excluded"):
            status_for_row = status
        else:
            status_for_row = "usable"
        status_counts[status_for_row] += 1
        status_code = {"usable": 0, "fallback": 1, "excluded": 2}[status_for_row]
        row_status[index] = np.uint8(status_code)
        fallback_reason = None
        if status_for_row == "fallback":
            fallback_reason = str(
                (fallback_meta or {}).get("reason")
                or coverage.get("reason") or "fallback")
            fallback_reason_counts[fallback_reason] += 1
            if isinstance(fallback_meta, dict):
                fallback_source_version_counts[
                    f"{fallback_meta.get('source')}@{fallback_meta.get('version')}"
                ] += 1
        provenance = output.get("provenance") or {}
        case_input_provenance = (
            case.get("inputProvenance")
            if isinstance(case.get("inputProvenance"), dict) else None)
        case_authority = None
        if case_input_provenance is not None:
            try:
                classification = mr._classify_case_input(case)
                case_authority = {
                    "eligibleAuthoritative": bool(
                        classification.get("eligibleAuthoritative")),
                    "inputCategory": classification.get("inputCategory"),
                    "inputReasons": list(
                        classification.get("inputReasons") or []),
                    "universeCategory": classification.get("universeCategory"),
                    "universeReasons": list(
                        classification.get("universeReasons") or []),
                }
            except Exception as error:
                case_authority = {
                    "eligibleAuthoritative": False,
                    "inputCategory": "classification_error",
                    "inputReasons": [str(error)],
                }
        donor_binding = output.get("donorEvidenceBinding")
        if not isinstance(donor_binding, dict):
            donor_binding = {
                "donorIdentitySha256": provenance.get("donorIdentitySha256"),
                "donorSourceIdentity": copy.deepcopy(
                    provenance.get("donorSourceIdentity")),
                "donorAuthoritative": bool(
                    provenance.get("donorAuthoritative")),
                "donorEvidenceKind": provenance.get("donorEvidenceKind"),
                "donorLedgerSha256": provenance.get("donorLedgerSha256"),
                "donorFitInformationCutoff": provenance.get(
                    "donorFitInformationCutoff"),
            }
        if status_for_row == "fallback" and isinstance(fallback_meta, dict):
            fallback_meta = copy.deepcopy(fallback_meta)
            for key, value in donor_binding.items():
                fallback_meta.setdefault(key, copy.deepcopy(value))
        records.append({
            "rowIndex": index,
            "caseId": case["caseId"],
            "outcomeId": case["outcomeId"],
            "gameId": str(case["gameId"]),
            "playerId": str(case["playerId"]),
            "origin": case["origin"],
            "targetDate": str(case["targetDate"])[:10],
            "inputProvenanceVersion": (
                case_input_provenance.get("inputProvenanceVersion")
                if case_input_provenance is not None else None),
            "sourceRequirementContractVersion": (
                case_input_provenance.get(
                    "sourceRequirementContractVersion")
                if case_input_provenance is not None else None),
            "sourceCompletenessDigest": (
                case_input_provenance.get("sourceCompletenessDigest")
                if case_input_provenance is not None else None),
            "featureRowDigest": mf.canonical_case_feature_row_digest(case)
                if case.get("features") is not None else None,
            "caseAuthority": case_authority,
            "authoritativeEligible": (
                bool(case_authority.get("eligibleAuthoritative"))
                if case_authority is not None else None),
            "league": case.get("league") or "unknown",
            "scoringVersion": scoring_version,
            "featureVersion": case["featureVersion"],
            "caseWeight": float(case.get("caseWeight", 1.0)),
            "split": case.get("split", evaluation_split),
            "fold": int(case.get("fold") or (5 if str(case["targetDate"])[:10] <= "2026-10-28" else 6)),
            "knownDateBound": case.get("knownDateBound"),
            "seed": seed,
            "strata": case.get("strata") or {},
            "playedVerified": played,
            "overrideApplied": override,
            "officialStatusZero": bool(
                override or contract_status == mpc.STATUS_OFFICIAL_ZERO),
            "status": status_for_row,
            "contractStatus": str(contract_status),
            "forecastBasis": output.get("forecastBasis"),
            "coverage": {
                "status": coverage.get("status"),
                "reason": coverage.get("reason"),
                "fallbackDraws": fallback_draws,
            },
            "fallbackReason": fallback_reason,
            "fallbackMetadata": copy.deepcopy(fallback_meta),
            "donorEvidenceBinding": copy.deepcopy(donor_binding),
            "donor": copy.deepcopy(provenance.get("donor")),
            "predictionOutcome": {
                "contractVersion": outcome.get("contractVersion"),
                "status": outcome.get("status"),
                "rawStatus": outcome.get("rawStatus"),
                "reason": outcome.get("reason"),
                "usableDrawCount": outcome.get("usableDrawCount"),
                "scoringIdentity": copy.deepcopy(outcome.get("scoringIdentity")),
                "delegatedToReleased": bool(outcome.get("delegatedToReleased")),
            } if outcome else None,
            "arm": output.get("arm"),
            "ablation": output.get("ablation"),
            "dependence": {
                "available": bool(((provenance.get("dependence") or {}).get(
                    "available"))),
                "applied": bool(((provenance.get("dependence") or {}).get("applied"))),
                "mode": (provenance.get("dependence") or {}).get("mode"),
                "reason": (provenance.get("dependence") or {}).get("reason"),
            },
            "boxScoreDrawsSha256": mr.canonical_sha256(resolved_box_lists),
        })
    if line_table:
        line_values = np.asarray(line_table, dtype=np.int64)
        if np.any(line_values < np.iinfo(np.int16).min) or \
                np.any(line_values > np.iinfo(np.int16).max):
            raise ValueError("exported box line exceeds int16 lineTable range")
        line_array = line_values.astype(np.int16)
    else:
        line_array = np.zeros((0, len(box_fields)), dtype=np.int16)
    # Independent rescore verification from the exact arrays about to be
    # exported: every case row is reconstructed from lineTable/drawLineIndex
    # and paired with that row's aligned floating-point minutes.
    rescore_max_abs_diff = 0.0
    for index in range(len(ordered_cases)):
        row_line_ids = draw_indices[index].astype(np.int64)
        row_lines = line_array[row_line_ids]
        row_fields = {
            field: np.asarray(row_lines[:, column], dtype=np.int64)
            for column, field in enumerate(box_fields)
        }
        try:
            rescored_row = sl.score_box_arrays(
                row_fields, weights, minutes=minutes_matrix[index],
                context=f"exported arrays case row {index}")
        except sl.ScoringLineError as error:
            raise ValueError(str(error)) from error
        row_diff = float(np.max(np.abs(
            np.asarray(rescored_row, dtype=np.float64) - score_matrix[index])))
        rescore_max_abs_diff = max(rescore_max_abs_diff, row_diff)
        if row_diff > 1e-9:
            raise ValueError(
                "exported scoreDraws disagree with independent rescore from "
                "lineTable/drawLineIndex/minutesDraws")
    predictions_path = directory / "predictions.npz"
    np.savez_compressed(
        predictions_path,
        scoreDraws=score_matrix, minutesDraws=minutes_matrix,
        drawLineIndex=draw_indices, lineTable=line_array,
        rowCaseWeight=case_weights, rowSeed=row_seed,
        rowPlayedVerified=row_played, rowOverrideApplied=row_override,
        rowStatus=row_status)
    predictions_sha = _sha256_file(predictions_path)
    cases_path = directory / "cases.jsonl.gz"
    import gzip
    with gzip.open(cases_path, "wt", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    cases_sha = _sha256_file(cases_path)
    candidate_fit_manifest = getattr(candidate, "fit_manifest", None)
    if not isinstance(candidate_fit_manifest, dict):
        raise mr.ConsumerEvidenceError(
            "missing_fit_evidence",
            "real-head export requires candidate point-in-time fit manifest")
    candidate_donor_identity = getattr(candidate, "donor_identity", None)
    if not isinstance(candidate_donor_identity, dict) and hasattr(
            candidate, "donors"):
        candidate_donor_identity = getattr(candidate.donors, "identity", None)
    fit_payload = {
        "moduleVersion": REAL_HEADS_MODULE_VERSION,
        "composerVersion": mc.COMPOSER_VERSION,
        "candidateId": candidate.candidateId,
        "candidateVersion": candidate.candidateVersion,
        "evidenceKind": REAL_EVIDENCE_KIND,
        "realHeadsPresent": True,
        "realHeadsPendingIntegration": False,
        "exportedArm": export_arm or candidate.arm,
        "exportedAblation": export_ablation or candidate.ablation,
        "dependenceMode": dependence_mode,
        "fallbackMode": fallback_mode,
        "headAdapterContract": mc.HEAD_ADAPTER_CONTRACT,
        "dependenceContract": mc.DEPENDENCE_CONTRACT,
        "trainingCutoff": candidate.training_cutoff,
        "fitManifest": copy.deepcopy(candidate_fit_manifest),
        "fitManifestSha256": mr.canonical_sha256(candidate_fit_manifest),
        "headSourceVersions": {
            "minutes": mc._head_source_version(candidate.minutes_head),
            "shooting": mc._head_source_version(candidate.shooting_head),
            "counts": mc._head_source_version(candidate.counts_head),
            "baselineExposure": mc._head_source_version(
                candidate.baseline_exposure_provider),
        },
        "sourceVersions": candidate._source_versions_for(ordered_cases[0]),
        "fitInfo": {
            "fitted": False,
            "prefittedArtifactHeads": True,
            "fitCompletedForComposer": False,
            "fitNote": (
                "task 4-6 heads loaded from compact fitted artifacts; no new "
                "head training occurred during task 7 integration replay"),
            "donorPolicy": candidate.source_versions.get("donorPolicy"),
            "donorPoolCount": len(candidate.donors) if hasattr(
                candidate.donors, "__len__") else None,
            "donorIdentitySha256": mce.canonical_sha256(
                candidate_donor_identity)
            if isinstance(candidate_donor_identity, dict) else None,
        },
        "task8Usage": {
            "status": "real_head_development_export_bounded_chronological_cohort",
            "replacesFixtureMockPlaceholder": True,
            "noActivationClaim": True,
            "selectionPendingFrozenTask8Gate": True,
        },
    }
    donor_evidence_payload = None
    if isinstance(candidate_donor_identity, dict):
        donor_evidence_payload = {
            "contractVersion": mce.COMPOSER_EVIDENCE_CONTRACT_VERSION,
            "ledgerVersion": mce.DONOR_LEDGER_VERSION,
            "identity": copy.deepcopy(candidate_donor_identity),
            "compactIdentity": mce.compact_donor_identity(
                candidate_donor_identity),
            "identitySha256": mce.canonical_sha256(candidate_donor_identity),
            "ledgerSha256": candidate_donor_identity.get("ledgerSha256"),
            "evidenceKind": candidate_donor_identity.get("evidenceKind"),
            "authoritative": bool(candidate_donor_identity.get(
                "authoritative")),
            "diagnosticOnly": bool(candidate_donor_identity.get(
                "diagnosticOnly")),
            "fixtureMarkers": list(candidate_donor_identity.get(
                "fixtureMarkers") or []),
        }
    fit_payload["donorEvidence"] = copy.deepcopy(donor_evidence_payload)
    fit_dir = directory / "candidate_fit"
    fit_manifest = mr.save_artifact(
        fit_dir, fit_payload, candidate_id=candidate.candidateId,
        candidate_version=candidate.candidateVersion,
        training_cutoff=str(candidate.training_cutoff),
        fit_manifest=copy.deepcopy(candidate_fit_manifest),
        source_versions=dict(candidate.source_versions))
    fit_manifest_sha = _sha256_file(fit_dir / "artifact_manifest.json")
    if line_table:
        line_fields = {
            field: np.asarray(line_array[:, column], dtype=np.int64)
            for column, field in enumerate(box_fields)
        }
        try:
            line_scores_primary = [
                float(value) for value in sl.score_box_arrays(
                    line_fields, mr.PRIMARY_WEIGHTS,
                    context="exported lineTable primary line scores")
            ]
        except sl.ScoringLineError as error:
            raise ValueError(str(error)) from error
    else:
        line_scores_primary = []
    manifest = {
        "predictionsContractVersion": REAL_EXPORT_VERSION,
        "moduleVersion": REAL_HEADS_MODULE_VERSION,
        "composerVersion": mc.COMPOSER_VERSION,
        "candidateId": candidate.candidateId,
        "candidateVersion": candidate.candidateVersion,
        "evidenceKind": REAL_EVIDENCE_KIND,
        "realHeadsPresent": True,
        "realHeadsPendingIntegration": False,
        "replacesFixturePlaceholder": True,
        "selectionStatus": (
            "real task 4-6 heads composed; bounded development export for "
            "task 8 diagnostic evaluation; activation pending frozen gate"),
        "activationStatus": "inactive_experimental",
        "defaultForecastChanged": False,
        "exportedArm": export_arm or candidate.arm,
        "exportedAblation": export_ablation or candidate.ablation,
        "dependenceMode": dependence_mode,
        "fallbackMode": fallback_mode,
        "drawCount": n,
        "featureVersion": mf.FEATURE_VERSION,
        "scoringVersion": scoring_version,
        "scoringWeights": weights,
        "leagueId": league_id or "unknown",
        "caseCount": len(ordered_cases),
        "distinctOutcomeCount": len({r["outcomeId"] for r in records}),
        "playedVerifiedCaseCount": int(np.count_nonzero(row_played)),
        "statusCounts": dict(status_counts),
        "contractStatusCounts": dict(contract_status_counts),
        "fallbackReasons": dict(fallback_reason_counts),
        "fallbackSourcesVersions": dict(fallback_source_version_counts),
        "caseOrder": [record["caseId"] for record in records],
        "lineCount": len(line_table),
        "lineTableSchema": {
            "fields": box_fields,
            "lineTable": f"int16 [{len(line_table)}, {len(box_fields)}]",
            "drawLineIndex": f"int32 [{len(ordered_cases)}, {n}]",
            "lineScoresPrimary": "float64 [lineCount]",
            "note": ("complete coherent 16-field box lines; scoreDraws are the "
                     "exact case-weighted scoringVersion draws under scoringWeights "
                     "with per-draw minutesDraws; rescore scoreDraws from "
                     "lineTable[drawLineIndex] plus aligned minutesDraws"),
        },
        "cohort": cohort_meta,
        "arrayKeys": {
            "scoreDraws": f"float64 [{len(ordered_cases)}, {n}]",
            "minutesDraws": f"float64 [{len(ordered_cases)}, {n}]",
            "drawLineIndex": f"int32 [{len(ordered_cases)}, {n}]",
            "lineTable": f"int16 [{len(line_table)}, 16]",
            "rowCaseWeight": "float32 [caseCount]",
            "rowSeed": "uint64 [caseCount]",
            "rowPlayedVerified": "uint8 [caseCount]",
            "rowOverrideApplied": "uint8 [caseCount]",
            "rowStatus": "uint8 [caseCount] (0=usable,1=fallback,2=excluded)",
        },
        "lineScoresPrimary": line_scores_primary,
        "rescoreVerification": {
            "independentRescoreFromExportedArrays": True,
            "weightsRescoreMaxAbsDiff": float(rescore_max_abs_diff),
            "outputScoreRescoreMaxAbsDiff": float(max_output_score_rescore_diff),
            "scoringRequiresMinutes": bool(sl.requires_minutes(weights)),
            "minutesDrawsDtype": "float64",
            "primaryLineScoresRescoredCentrally": True,
            "supportedRescoreConfigurations": ["primary", "alternate",
                                               "minute_weighted"],
            "cachedScoredArrayInvalidation": (
                "version-1 real-head exports used float32 minutes and "
                "count-only primary scoring; regenerate with "
                "real-head-predictions-2"),
        },
        "files": {
            "predictions.npz": predictions_sha,
            "cases.jsonl.gz": cases_sha,
            "candidate_fit/payload.json": fit_manifest["files"]["payload.json"],
            "candidate_fit/artifact_manifest.json": fit_manifest_sha,
        },
        "candidateFitArtifact": {
            "directory": "candidate_fit",
            "artifactContractVersion": fit_manifest["artifactContractVersion"],
            "manifestSha256": fit_manifest["manifestSha256"],
            "manifestFileSha256": fit_manifest_sha,
        },
        "donorEvidence": copy.deepcopy(donor_evidence_payload),
        "notes": [
            "Real task 4-6 fitted heads were loaded read-only and composed through the task 7 adapter.",
            "Bounded chronological development cohort only; earlier folds 1-4 and future confirmation/holdout remain unavailable.",
            "Fallback/missing-component policies are explicit; no component distribution is fabricated.",
            "Default forecast remains unchanged; candidate remains experimental/inactive.",
            "A16a: per-draw minutes are stored as float64 and paired with complete coherent box lines; scoreDraws match canonical rescoring under the active scoring configuration.",
        ],
    }
    manifest_path = directory / "predictions_manifest.json"
    manifest_path.write_text(json.dumps(
        manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    manifest_sha = _sha256_file(manifest_path)
    readme = (
        "# Task 7 real-head development predictions for task 8\n\n"
        f"Evidence kind: `{REAL_EVIDENCE_KIND}` (real fitted task 4-6 heads loaded "
        "from integration compact artifacts; replaces the task 7 fixture/mock "
        "placeholder).\n\n"
        f"- Candidate: `{candidate.candidateId}` version "
        f"`{candidate.candidateVersion}`, arm `{manifest['exportedArm']}`, "
        f"ablation `{manifest['exportedAblation']}`, dependence "
        f"`{dependence_mode}`.\n"
        f"- Cases: {manifest['caseCount']} ({manifest['distinctOutcomeCount']} "
        f"distinct outcomes) across {len((cohort_meta or {}).get('weekBlocks') or [])} "
        "week blocks on the bounded chronological development cohort; "
        f"{n} draws per case.\n"
        "- `predictions.npz`: exact centrally rescored draws, float64 aligned "
        "minutes draws, compact complete coherent box-line table plus draw "
        "indices and row metadata arrays (independently rescoreable under "
        "non-minute and minute-weighted configurations).\n"
        "- `cases.jsonl.gz`: canonical identity, fold/strata, status and provenance "
        "per exported case.\n"
        f"- `candidate_fit/`: hashed `{mr.ARTIFACT_CONTRACT_VERSION}` candidate/fit "
        "manifest with real-head version and cutoff provenance.\n\n"
        "This export is development diagnostic evidence only. Earlier folds 1-4 "
        "component distributions, a future untouched confirmation block and the "
        "future untouched holdout are unavailable; no task 8 gate is satisfied "
        "and the default forecast/model selection is unchanged.\n"
    )
    (directory / "README.md").write_text(readme, encoding="utf-8")
    checksum_lines = []
    for relative in ("predictions.npz", "cases.jsonl.gz", "predictions_manifest.json",
                     "candidate_fit/payload.json",
                     "candidate_fit/artifact_manifest.json", "README.md"):
        target = directory / relative
        checksum_lines.append(f"{_sha256_file(target)}  {relative}")
    (directory / "SHA256SUMS").write_text("\n".join(checksum_lines) + "\n",
                                          encoding="utf-8")
    return {
        "directory": str(directory),
        "predictionsPath": str(predictions_path),
        "predictionsManifestPath": str(manifest_path),
        "predictionsSha256": predictions_sha,
        "predictionsManifestSha256": manifest_sha,
        "casesPath": str(cases_path),
        "casesSha256": cases_sha,
        "caseCount": len(ordered_cases),
        "distinctOutcomeCount": manifest["distinctOutcomeCount"],
        "drawCount": n,
        "lineCount": len(line_table),
        "exportedArm": manifest["exportedArm"],
        "exportedAblation": manifest["exportedAblation"],
        "evidenceKind": REAL_EVIDENCE_KIND,
        "realHeadsPresent": True,
        "replacesFixturePlaceholder": True,
        "candidateFitManifestSha256": fit_manifest["manifestSha256"],
    }


def _status_override_output(candidate, case, draw_count, seed, weights):
    n = int(draw_count)
    zeros = [0] * n
    box = {field: list(zeros) for field in mc.BOX_FIELDS}
    scoring_version = model_module.scoring_version(weights)
    reason = "official_status_override"
    provenance = {
        "source": "task7_status_override_adapter",
        "version": mc.COMPOSER_VERSION,
        "candidateId": candidate.candidateId,
        "candidateVersion": candidate.candidateVersion,
        "rule": "existing_out_or_doubtful_zero",
        "overrideRule": "existing_out_or_doubtful_zero_rule",
        "reason": reason,
        "usableDrawCount": n,
        "scoringIdentity": mpc.scoring_identity(scoring_version, weights),
        "boxLinePolicy": "coherent_all_zero_official_override_box_lines",
    }
    output = {
        "candidateId": candidate.candidateId,
        "candidateVersion": candidate.candidateVersion,
        "league": case.get("league") or "unknown",
        "scoringVersion": scoring_version,
        "featureVersion": case["featureVersion"],
        "origin": case["origin"],
        "gameId": str(case["gameId"]),
        "playerId": str(case["playerId"]),
        "outputKind": candidate.outputKind,
        "forecastBasis": "official_status_zero",
        "coverage": {
            "status": "usable", "reason": reason,
            "overrideApplied": True,
            "normalizedStatus": mpc.STATUS_OFFICIAL_ZERO,
            "usableDrawCount": n,
        },
        "trainingCutoff": candidate.training_cutoff or "unspecified",
        "sourceVersions": {"candidateVersion": candidate.candidateVersion,
                           "rule": "official_out_or_doubtful_zero"},
        "seed": int(seed),
        "scenarioIds": [f"{case['caseId']}::override::{i:04d}"
                        for i in range(n)],
        "minutesDraws": [0.0] * n,
        "boxScoreDraws": box,
        "scoreDraws": [0.0] * n,
        "fallbackFlags": [False] * n,
        "sourceFlags": ["official_status_zero"] * n,
        "fallback": False,
        "overrideApplied": True,
        "arm": candidate.arm,
        "ablation": candidate.ablation,
        "provenance": provenance,
    }
    output.update(mpc.official_zero_outcome_fields(
        scoring_version=scoring_version, scoring_weights=weights,
        draw_count=n, reason=reason, provenance=provenance))
    mpc.validate_prediction_outcome(
        output["predictionOutcome"], output=output, expected_draw_count=n)
    return output


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
