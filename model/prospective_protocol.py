"""Frozen prospective protocol for Part I.4 (prospective workload comparison).

This module owns the *study design* for the pre-tip prospective comparison of
the released baseline (``released_baseline`` / ``quarter-role-closing-6``)
against the pinned recent-workload reference (``recent_workload``).  It is
deliberately data-free: building, validating, hashing and freezing the
protocol must not read the capture store, the final-label package or the
database, so that the frozen bytes can be audited independently of grading.

Lifecycle (see :func:`freeze_protocol`):

1. ``build_protocol()`` returns a ``draft`` protocol: the rules block plus
   ``rulesSha256`` computed over everything except the envelope keys
   ``protocol`` (id/version/status/frozenAtUtc), ``artifacts``, ``freeze`` and
   ``rulesSha256`` itself.
2. The grader dry-runs against the contract-shaped fixture (and, when
   available, a real capture slot) and emits a dry-run verification entry
   recording ``rulesSha256``, the grader command, test results, input hashes
   and the dry-run scorecard digest.
3. :func:`freeze_protocol` validates the draft, verifies the dry-run entry
   matches ``rulesSha256``, verifies the freeze happens before the first
   eligible publication, sets ``protocol.status = "frozen"`` with
   ``protocol.frozenAtUtc``, pins ``artifacts`` (source / contract / fixture
   hashes) and ``freeze`` (dry-run evidence and capture-store state), and
   returns the frozen protocol.  The caller writes the canonical bytes plus
   ``protocol.sha256`` and ``manifest.json``; the SHA-256 of the frozen
   ``protocol.json`` file is what capture manifests and forecast records embed.

Rules are frozen once: after the first eligible publication any rule change
requires a new protocol version and a new manifest, never a silent edit of
the frozen file.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from . import prospective_contract as pc

PROTOCOL_SCHEMA_VERSION = "prospective-protocol-1"
PROTOCOL_ID = "prospective-workload-2027"
PROTOCOL_VERSION = 1
SUCCESSOR_PROTOCOL_VERSION = 2
SUPPORTED_PROTOCOL_VERSIONS = (PROTOCOL_VERSION, SUCCESSOR_PROTOCOL_VERSION)
PROTOCOL_PART = "I.4"
PROTOCOL_NAME = (
    "Prospective workload comparison: released_baseline vs recent_workload "
    "(H24 primary)"
)
PROTOCOL_NAME_V2 = (
    "Prospective workload comparison: released_baseline vs recent_workload "
    "(H24 primary, successor v2)"
)
DEFAULT_PROTOCOL_PATH = (
    Path(__file__).resolve().parents[1]
    / "implementation"
    / "prospective-2027"
    / "protocol"
)

# Identity and study window -------------------------------------------------
SEASON = "2027"
SEASON_TYPE = "regular"
SEASON_TYPE_RULE = "NBA regular-season games: 10-digit game id starting '002'"
FIRST_ELIGIBLE_SLOT_UTC = "2026-12-30T20:00:00Z"
# Successor (v2) study start: the first H24 origin after the v2 freeze that
# can still be captured cleanly.  All earlier H24 slots are recorded
# separately as the declared predecessor gap under ``coverageAccountancy`` and
# are never retro-published.
SUCCESSOR_FIRST_ELIGIBLE_SLOT_UTC = "2027-01-01T18:00:00Z"
SUCCESSOR_FIRST_ELIGIBLE_SLOT_RULE = (
    "First H24 origin at/after the successor freeze that can be captured "
    "cleanly: H24@2027-01-01T18:00:00Z (game 0022600492, origin-known tipoff "
    "2027-01-02T18:00:00Z, target date 2027-01-02), derived from the pinned "
    "schedule revision sched-2026-310cc487147829e0 (review-i3-i4.md section "
    "7.2). Earlier slots are predecessor-gap evidence, not v2 eligible "
    "denominators: 2026-12-30T20:00Z/21:00Z were held for the v1 freeze, "
    "2026-12-30T23:00Z is the captured v1 first pair, 2026-12-31T01:00Z/02:00Z "
    "were missed under v1, and 2026-12-31T22:00Z plus 2027-01-01T00:30Z, "
    "01:00Z, 01:30Z and 02:30Z fell before the successor freeze."
)
STOP_DATE = "2027-04-11"
STOP_DATE_RULE = (
    "include targetDate <= stopDate; 2027-04-11 is the last NBA regular-season "
    "game date in schedule revision sched-2026-310cc487147829e0"
)

# Successor v2 store / capture root (no data/ directory is committed in the
# repository; these are the expected live paths once data is restored).
SUCCESSOR_STORE_VERSION = "prospective-2027-h24-v2"
SUCCESSOR_CAPTURE_ROOT = "data/eval/prospective-2027/capture-v2"
SUCCESSOR_STORE_PATH = SUCCESSOR_CAPTURE_ROOT + "/store"
SUCCESSOR_UNIVERSE_PATH = SUCCESSOR_CAPTURE_ROOT + "/universe.jsonl"
SUCCESSOR_CAPTURE_MANIFEST_PATH = (
    SUCCESSOR_CAPTURE_ROOT + "/capture-manifest.json")

# Successor v2 rolling fit-cutoff policy (Fix 4 / review D2).  The floor is the
# candidate's pinned Task 2 artifact cutoff so it is never denied; the
# baseline prefix fits use the origin's known-date bound (>= 2026-12-15).
FIT_CUTOFF_FLOOR_UTC = "2026-12-09T12:00:00Z"
BASELINE_FIT_FLOOR_UTC = "2026-12-15T00:00:00Z"

# Declared H24 slots before the successor study start (review-i3-i4.md
# section 7.2, pinned schedule sched-2026-310cc487147829e0).  The captured v1
# first-pair slot is retained as historical evidence and is NOT a v2 missed
# slot or a v2 coverage denominator.
PREDECESSOR_GAP_SLOTS = (
    {
        "originSlot": "H24@2026-12-30T20:00:00Z",
        "scheduledOriginUtc": "2026-12-30T20:00:00Z",
        "slotName": "H24",
        "targetDate": "2026-12-31",
        "gameIds": ["0022600478", "0022600479", "0022600480"],
        "eligibleCases": 134,
        "captured": False,
        "captureVersion": None,
        "reason": "held_for_protocol_freeze_uncaptured",
    },
    {
        "originSlot": "H24@2026-12-30T21:00:00Z",
        "scheduledOriginUtc": "2026-12-30T21:00:00Z",
        "slotName": "H24",
        "targetDate": "2026-12-31",
        "gameIds": ["0022600481"],
        "eligibleCases": 45,
        "captured": False,
        "captureVersion": None,
        "reason": "held_for_protocol_freeze_uncaptured",
    },
    {
        "originSlot": "H24@2026-12-30T23:00:00Z",
        "scheduledOriginUtc": "2026-12-30T23:00:00Z",
        "slotName": "H24",
        "targetDate": "2026-12-31",
        "gameIds": ["0022600482"],
        "eligibleCases": 48,
        "captured": True,
        "captureVersion": "v1",
        "reason": "captured_v1_first_pair_retained_immutable",
    },
    {
        "originSlot": "H24@2026-12-31T01:00:00Z",
        "scheduledOriginUtc": "2026-12-31T01:00:00Z",
        "slotName": "H24",
        "targetDate": "2026-12-31",
        "gameIds": ["0022600483", "0022600484"],
        "eligibleCases": 84,
        "captured": False,
        "captureVersion": None,
        "reason": "publication_window_closed_uncaptured",
    },
    {
        "originSlot": "H24@2026-12-31T02:00:00Z",
        "scheduledOriginUtc": "2026-12-31T02:00:00Z",
        "slotName": "H24",
        "targetDate": "2026-12-31",
        "gameIds": ["0022600485"],
        "eligibleCases": 43,
        "captured": False,
        "captureVersion": None,
        "reason": "publication_window_closed_uncaptured",
    },
    {
        "originSlot": "H24@2026-12-31T22:00:00Z",
        "scheduledOriginUtc": "2026-12-31T22:00:00Z",
        "slotName": "H24",
        "targetDate": "2027-01-01",
        "gameIds": ["0022600486"],
        "eligibleCases": 44,
        "captured": False,
        "captureVersion": None,
        "reason": "v1_continuation_slot_not_captured_before_v2_freeze",
    },
    {
        "originSlot": "H24@2027-01-01T00:30:00Z",
        "scheduledOriginUtc": "2027-01-01T00:30:00Z",
        "slotName": "H24",
        "targetDate": "2027-01-01",
        "gameIds": ["0022600487", "0022600488"],
        "eligibleCases": None,
        "captured": False,
        "captureVersion": None,
        "reason": "v1_continuation_slot_not_captured_before_v2_freeze",
    },
    {
        "originSlot": "H24@2027-01-01T01:00:00Z",
        "scheduledOriginUtc": "2027-01-01T01:00:00Z",
        "slotName": "H24",
        "targetDate": "2027-01-01",
        "gameIds": ["0022600489"],
        "eligibleCases": None,
        "captured": False,
        "captureVersion": None,
        "reason": "v1_continuation_slot_not_captured_before_v2_freeze",
    },
    {
        "originSlot": "H24@2027-01-01T01:30:00Z",
        "scheduledOriginUtc": "2027-01-01T01:30:00Z",
        "slotName": "H24",
        "targetDate": "2027-01-01",
        "gameIds": ["0022600490"],
        "eligibleCases": None,
        "captured": False,
        "captureVersion": None,
        "reason": "v1_continuation_slot_not_captured_before_v2_freeze",
    },
    {
        "originSlot": "H24@2027-01-01T02:30:00Z",
        "scheduledOriginUtc": "2027-01-01T02:30:00Z",
        "slotName": "H24",
        "targetDate": "2027-01-01",
        "gameIds": ["0022600491"],
        "eligibleCases": None,
        "captured": False,
        "captureVersion": None,
        "reason": "v1_continuation_slot_not_captured_before_v2_freeze",
    },
)
PREDECESSOR_GAP_SUMMARY = {
    "v1StudyWindowFirstSlotUtc": FIRST_ELIGIBLE_SLOT_UTC,
    "v2StudyWindowFirstSlotUtc": SUCCESSOR_FIRST_ELIGIBLE_SLOT_UTC,
    "slotsListed": 10,
    "uncapturedSlots": 9,
    "capturedSlots": 1,
    "v1EligibleCasesThrough2026-12-31T02:00:00Z": 354,
    "v1UncapturedCasesThrough2026-12-31T02:00:00Z": 306,
    "capturedFirstPairCases": 48,
    "capturedFirstPairOriginSlot": "H24@2026-12-30T23:00:00Z",
    "v1ContinuationUncapturedCasesKnown": 44,
    "v1ContinuationUncapturedSlotsWithCountKnown": ["2026-12-31T22:00:00Z"],
    "v1ContinuationUncapturedSlotsWithCountNotPinned": [
        "2027-01-01T00:30:00Z", "2027-01-01T01:00:00Z",
        "2027-01-01T01:30:00Z", "2027-01-01T02:30:00Z"],
    "preStudyStartSlot": {
        "originSlot": "H24@2026-12-30T18:00:00Z",
        "scheduledOriginUtc": "2026-12-30T18:00:00Z",
        "gameIds": ["0022600477"],
        "reason": "before_v1_first_eligible_slot_not_eligible",
    },
    "note": (
        "Counts through 2026-12-31T02:00:00Z (354 eligible cases, 306 "
        "uncaptured) and the per-slot counts/games are from the pinned "
        "schedule evidence in review-i3-i4.md section 7.2; 2026-12-31T22:00Z "
        "(game 0022600486, 44 cases) is from the scratch-capture evidence in "
        "section 7.3. Counts for the four 2027-01-01 early slots were not "
        "pinned in that review and are recorded as null rather than guessed. "
        "None of these slots enter v2 capture-conditional denominators; the "
        "captured 23:00Z v1 first pair stays in the immutable v1 store."),
}

PREDECESSOR_GAP_REASONS = (
    "held_for_protocol_freeze_uncaptured",
    "captured_v1_first_pair_retained_immutable",
    "publication_window_closed_uncaptured",
    "v1_continuation_slot_not_captured_before_v2_freeze",
)

# H24 primary rule ----------------------------------------------------------
SLOT_NAME = "H24"
SLOT_OFFSET_HOURS = 24.0
PUBLICATION_TOLERANCE_MINUTES = 30.0
COMMON_ORIGIN_TOLERANCE_MINUTES = 30.0
TIPOFF_CHANGE_TOLERANCE_MINUTES = 30.0
SECONDARY_LEAD_WINDOWS = {"H3": 3.0, "H48": 48.0}
SECONDARY_WINDOWS_OUTSIDE_PRIMARY = (
    "H3 and H48 (and any slotName other than H24) are captured/reported only "
    "in separate secondary summaries; they never enter H24 primary coverage, "
    "matched performance, contrasts or gates"
)

# Arms ----------------------------------------------------------------------
CONTROL_ARM = "released_baseline"
CANDIDATE_ARM = "recent_workload"
PRIMARY_ARMS = (CONTROL_ARM, CANDIDATE_ARM)
ARM_DEFINITIONS = {
    CONTROL_ARM: {
        "role": "control",
        "label": "Released baseline quarter-role-closing-6 through the ordinary "
                 "settings and calibration path",
        "modelVersion": "quarter-role-closing-6",
        "artifact": "released production comparator (ordinary serving path)",
        "fitArtifactNote": "effective fit cutoff must be strictly before the "
                          "first origin; calibration provenance classification "
                          "must be production-equivalent",
        "requiresCalibrationProvenance": True,
        "calibrationClassificationsAllowed": [
            "verified_production_reference",
            "historically_reconstructable_reference",
        ],
    },
    CANDIDATE_ARM: {
        "role": "candidate",
        "label": "Pinned Task 2 recent-workload reference parameters, prior, "
                 "simulator and fallback",
        "modelVersion": "recent-workload-ref-1",
        "artifact": "pinned Task 2 recent-workload artifact",
        "fitArtifactNote": "prior-pool fit cutoff strictly before the first "
                          "origin; uncalibrated pinned artifact",
        "requiresCalibrationProvenance": True,
        "calibrationClassificationsAllowed": [
            "verified_production_reference",
            "historically_reconstructable_reference",
        ],
        "uncalibratedAllowed": True,
    },
}

# Gates / margins -----------------------------------------------------------
HEADLINE_MINIMUM = {
    "distinctVerifiedPlayedOutcomes": 500,
    "isoWeeks": 8,
}
FOCAL_MINIMA = {
    "debut": {
        "distinctVerifiedPlayedOutcomes": 20,
        "isoWeeks": 2,
        "claimLevel": "descriptive",
        "note": "verified true-rookie debuts; single-season prospective study "
                "retains the original 20-outcome floor but is descriptive only "
                "(the original 2-rookie-season requirement cannot be met in a "
                "single season)",
    },
    "firstAppearances": {
        "distinctVerifiedPlayedOutcomes": 20,
        "isoWeeks": 2,
        "claimLevel": "descriptive",
        "note": "verified true-rookie career appearances 2-5; descriptive only",
    },
    "injuryReturn": {
        "distinctVerifiedPlayedOutcomes": 50,
        "isoWeeks": 4,
        "claimLevel": "inferential",
    },
    "sustainedExpansion": {
        "distinctVerifiedPlayedOutcomes": 50,
        "isoWeeks": 4,
        "claimLevel": "inferential",
    },
    "sustainedContraction": {
        "distinctVerifiedPlayedOutcomes": 50,
        "isoWeeks": 4,
        "claimLevel": "inferential",
    },
}
SUBGROUP_MINIMUM = {
    "distinctVerifiedPlayedOutcomes": 50,
    "isoWeeks": 4,
    "smallCohortsDescriptive": True,
}
FOCAL_COHORTS = tuple(FOCAL_MINIMA)

EFFECT_MARGINS = {
    "fptsCrps": {
        "minRelativeImprovement": 0.01,
        "relativeImprovementFormula": "(crps_baseline - crps_candidate) / "
                                      "crps_baseline",
        "pairedUpperBoundBelowZero": True,
        "interval": "95% week-block bootstrap (2,000 replicates, seed 20261220)",
        "direction": "candidate minus baseline; negative is better",
    },
    "meanBrier": {
        "maxAbsoluteDeterioration": 0.001,
        "direction": "candidate minus baseline; positive is worse",
        "thresholds": list(pc.THRESHOLDS),
        "strictRule": "FPTS > threshold",
    },
    "minutesMedianMae": {
        "maxRelativeDeterioration": 0.005,
        "relativeDeteriorationFormula": "(mae_candidate - mae_baseline) / "
                                        "mae_baseline",
    },
    "coverage": {
        "intervals": [0.50, 0.80],
        "maxAbsoluteErrorWorseThanBaselinePp": 2.0,
        "rule": "|coverage_arm - nominal| <= |coverage_baseline - nominal| + "
                "0.02 for both FPTS and minutes at both 50% and 80% intervals; "
                "widths reported",
    },
    "usableCoverage": {
        "overallMinimum": 0.90,
        "overallBasis": "primary eligible cohort (full eligible H24 cohort "
                        "minus revised-identity / unverified-tipoff exclusions)",
        "overallRule": "eligible covered rate = (issued + fallback + "
                       "official_zero) / primary eligible cohort >= 0.90; "
                       "official zeros are policy-covered, while diagnostic, "
                       "abstained, error, missing and excluded are not "
                       "covered",
        "usableDefinition": "structurally H24-eligible, release-eligible "
                            "(serving provenance, non-diagnostic) forecasts "
                            "with status issued or fallback",
        "focalCohortRule": "candidate usable coverage (issued + fallback) >= "
                           "baseline usable coverage (issued + fallback) in "
                           "each focal cohort whose predeclared minimum is "
                           "met; otherwise descriptive/inconclusive",
    },
}

PAIRED_UNCERTAINTY = {
    "method": "week-block bootstrap",
    "block": "ISO week of targetDate",
    "replicates": pc.BOOTSTRAP_REPLICATES,
    "seed": pc.BOOTSTRAP_SEED,
    "point": "case-weighted mean paired difference (candidate minus baseline; "
             "negative is better)",
    "interval": "95% percentile interval",
    "playerClusterSensitivity": {
        "enabled": True,
        "method": "player-cluster bootstrap over distinct player ids",
        "replicates": pc.BOOTSTRAP_REPLICATES,
        "seed": pc.BOOTSTRAP_SEED,
        "reported": "sensitivity check only; not a gate",
    },
}

GATES = {
    "activationAllowed": False,
    "batchEvidenceStatus": "prospective_collection",
    "releaseDecisionOwner": "reviewer; activation is separate and never "
                            "implied by this protocol or grader",
    "diagnosticComparatorRule": (
        "A diagnostic comparator cannot qualify an arm for release. The "
        "primary contrast is valid for a release recommendation only when the "
        "baseline comparator's provenance is serving, non-diagnostic and "
        "production-equivalent, and the candidate is serving, non-diagnostic. "
        "Fixture or retrospective_diagnostic provenance is reported as a "
        "dry-run/diagnostic result and never qualifies release."
    ),
    "candidateReleaseGates": [
        {
            "id": "headlineSampleMinimum",
            "rule": "at least 500 distinct verified played outcomes over at "
                    "least 8 ISO weeks in the primary eligible cohort",
        },
        {
            "id": "fptsCrpsImprovement",
            "rule": "mean FPTS CRPS relative improvement >= 1.0% AND paired "
                    "95% week-block bootstrap upper bound of the CRPS "
                    "difference (candidate minus baseline) < 0",
        },
        {
            "id": "meanBrierTolerance",
            "rule": "mean strict-threshold Brier deterioration <= +0.001 "
                    "absolute",
        },
        {
            "id": "minutesMedianMaeTolerance",
            "rule": "minutes median MAE relative deterioration <= 0.5%",
        },
        {
            "id": "intervalCoverageTolerance",
            "rule": "50% and 80% coverage error versus nominal no more than 2 "
                    "percentage points worse than baseline for both FPTS and "
                    "minutes (widths reported)",
        },
        {
            "id": "usableCoverage",
            "rule": "usable-forecast coverage >= 90% of the primary eligible "
                    "cohort overall and at least baseline's in each focal "
                    "cohort with an adequate sample",
        },
        {
            "id": "episodeEndpoint",
            "rule": "episode endpoint is secondary and descriptive-only; no "
                    "episode-based activation threshold is justified by the "
                    "retained Task 2 evidence (original 25% false-breakout "
                    "gate failed for all arms); carried forward as issued",
        },
        {
            "id": "validComparatorAndProvenance",
            "rule": "baseline comparator production-equivalent and valid; "
                    "both arms serving, non-diagnostic, matching scoring "
                    "revision and draw representation; no diagnostic arm may "
                    "qualify an arm for release",
        },
    ],
    "inconclusiveRule": (
        "Below the headline sample minimum or with an invalid comparator the "
        "result is pending/inconclusive: no candidate release conclusion is "
        "recorded and the serving model is unchanged."
    ),
    "descriptiveOnly": [
        "all strata below their predeclared minima",
        "episode endpoint metrics (secondary/descriptive)",
        "origin counts, coverage composition, secondary lead windows",
    ],
}

# Cohort / strata definitions ----------------------------------------------
STRATA_DEFINITIONS = {
    "debut": {
        "definition": "verified career debut: zero prior verified played NBA "
                      "appearances known before the origin slot AND bio "
                      "firstSeasonYear == 2026-27 season year (trueRookie)",
        "originKnown": True,
        "focal": True,
    },
    "firstAppearances": {
        "definition": "verified true-rookie career appearances 2-5: bio "
                      "trueRookie and 1..4 prior verified played appearances "
                      "known before the origin slot",
        "originKnown": True,
        "focal": True,
    },
    "debutOrNoPriorPlayed": {
        "definition": "audit cohort: zero prior verified played appearances "
                      "known before origin regardless of bio availability",
        "originKnown": True,
        "focal": False,
    },
    "injuryReturn": {
        "definition": "verified return from absence: >= 3 prior verified played "
                      "appearances known before origin, the player's "
                      "immediately preceding team game before the target was "
                      "a verified DNP, and the target outcome is verified "
                      "played (first game back)",
        "originKnown": True,
        "focal": True,
    },
    "roleExpansion": {
        "definition": "origin-known role trigger with expansion direction: "
                      "latest role trigger from model.online_cohorts "
                      "role_event_summary on origin-known verified played rows "
                      "with roleChange and direction expansion "
                      "(roleForecastIndex 1..5, >= 8 prior played rows)",
        "originKnown": True,
        "focal": False,
    },
    "roleContraction": {
        "definition": "origin-known role trigger with contraction direction "
                      "(same source/rule as roleExpansion)",
        "originKnown": True,
        "focal": False,
    },
    "sustainedExpansion": {
        "definition": "eligible H24 target cases of role-expansion episodes "
                      "whose I.2 follow-up label is sustained (primary "
                      "sustained = minutes and opportunity persistence, "
                      "follow-up >= 3 observed appearances)",
        "originKnown": True,
        "focal": True,
    },
    "sustainedContraction": {
        "definition": "eligible H24 target cases of role-contraction episodes "
                      "whose I.2 follow-up label is sustained",
        "originKnown": True,
        "focal": True,
    },
    "stableRole": {
        "definition": "no role trigger / roleChange in origin-known history",
        "originKnown": True,
        "focal": False,
    },
    "controls": {
        "oneGameSpike": "most recent origin-known played game isolated minutes "
                        "spike (model.online_cohorts.one_game_spike)",
        "overtimeTrigger": "most recent origin-known played game went to "
                           "overtime (model.online_cohorts.overtime_trigger)",
        "hotShootingTrigger": "most recent origin-known played game hot "
                              "shooting (model.online_cohorts."
                              "hot_shooting_trigger)",
        "teammateAbsenceOpening": "teammate-absence opening control "
                                  "(model.online_cohorts."
                                  "teammate_absence_opening when available)",
        "focal": False,
        "descriptive": True,
    },
}

# Episode endpoint (frozen separately from I.2; adapter to model.episode_grade)
EPISODE_RULE = {
    "module": "model.episode_grade",
    "schemaVersion": "role-episode-grade-1",
    "role": "secondary and descriptive-only; never qualifies an arm for "
            "release by itself; carried forward original decision as issued",
    "policy": {
        "primary_lead_offset_days": 1,
        "max_targets": 5,
        "horizon_mode": "first_targets",
        "minutes_forecast_trigger": 3.0,
        "opportunity_forecast_trigger": 2.0,
        "minutes_realized_cutoff": 4.0,
        "opportunity_realized_cutoff": 2.0,
        "minutes_early_movement": 2.0,
        "opportunity_early_movement": 2.0,
        "sustained_minutes_delta": 4.0,
        "sustained_opportunity_multiplier": 1.15,
        "sustained_opportunity_delta": 2.0,
        "followup_window": 5,
        "min_followup_observed": 3,
        "followup_requires_authoritative": False,
        "followup_season_scope": "any",
        "fpts_sustain_min_delta": None,
        "trigger_known_rule": "timestamp",
        "require_trigger_verified": True,
    },
    "h24Mapping": {
        "targets": "H24 primary cases; isH24=true; origin = case."
                   "scheduledOriginUtc (common input origin); targetDate > "
                   "triggerDate; origin >= triggerKnownAt",
        "triggerKnownAt": "verified final knownFrom of the trigger game "
                          "(DB final coverage / appearance evidence known "
                          "before the origin slot)",
        "forecasts": "arm -> caseKey -> {usable, minutesMedian, "
                     "meanOpportunity}; usable = eligible release-eligible "
                     "result-bearing forecast (issued/fallback), not "
                     "diagnostic/abstained/error/official_zero",
        "outcomes": "final labels; authoritative_played for verified_played, "
                    "verified_dnp for verified_dnp, pending/missing passed "
                    "through",
    },
    "decisionRule": {
        "descriptiveOnly": True,
        "carriedForwardOriginalDecision": "original role-expansion "
            "false-breakout gate (<=25%) failed for all arms (60.9-67.0%); no "
            "candidate earned a prospective test; serving unchanged",
        "suggestedConsistencyGateIfReviewerRequires": {
            "falseAlertRateAmongEvaluableAlertsMax": 0.25,
            "missedRateAmongSustained": "not worse than baseline (no absolute "
                                        "threshold justified by earlier data)",
            "minEvaluableAlerts": 50,
            "minSustainedEvaluableEpisodes": 50,
        },
    },
    "threats": "sample minima are likely binding; endpoint cannot by itself "
               "qualify or disqualify a candidate",
}

# Label / grading semantics -------------------------------------------------
LABEL_POLICY = {
    "finalLabelPackage": "separate from the forecast store; built under "
                         "data/eval/prospective-2027/grading/",
    "packageVersion": pc.FINAL_PACKAGE_VERSION,
    "revisionSemantics": "one canonical label per playerGameKey per package "
                         "snapshot; corrected final = new label revision "
                         "(new package, new revisionId); original forecasts "
                         "are retained unchanged",
    "identity": "labels keyed by canonical playerGameKey; join to H24 cases "
                "after schedule-change resolution",
    "scheduleChangeResolution": "resolve schedule changes before choosing "
                                "eligible revisions: revised game identity "
                                "(rescheduled/postponed/tipoff changed beyond "
                                "30 min) is excluded from the primary score "
                                "with reason excluded_revised_game_identity; "
                                "unverified tipoff is excluded with "
                                "excluded_unverified_tipoff",
    "idempotentGrading": "grade manifests are revision-keyed (label "
                         "revision set + label content hash) and content "
                         "hashed; repeating the same grade for the same label "
                         "revision returns the stored manifest unchanged; a "
                         "corrected final produces a new revision-keyed grade "
                         "while original forecasts and earlier grade "
                         "manifests are preserved",
    "evidenceSource": "DB verified finals/scoring resolvers: "
                      "model.final_resolution.resolve_grading_evidence_at "
                      "with result_evidence/grading_evidence classification; "
                      "schedule revisions and verified tipoff from final "
                      "coverage and the schedule payload",
    "releaseEligibleProvenance": {
        "provenanceKind": "serving",
        "diagnostic": False,
        "fallbackAllowed": True,
        "fixtureOrDiagnosticNeverQualifies": True,
    },
    "coverageCategories": [
        "issued", "fallback", "official_zero", "diagnostic", "abstained",
        "error", "missing",
    ],
    "outcomeStates": list(pc.OUTCOME_STATES),
}

# Successor v2 declarations -------------------------------------------------
FIT_CUTOFF_POLICY_V2 = {
    "mode": "rolling",
    "floorUtc": FIT_CUTOFF_FLOOR_UTC,
    "perArmFloorUtc": {
        CONTROL_ARM: BASELINE_FIT_FLOOR_UTC,
        CANDIDATE_ARM: FIT_CUTOFF_FLOOR_UTC,
    },
    "requireStrictlyBeforeOrigin": True,
    "requireNotAfterIssue": True,
    "requireNotAfterCommit": True,
    "rule": (
        "Rolling per-origin fit cutoff: every record's fitCutoffUtc must be "
        "strictly before its own scheduledOriginUtc, not before the arm's "
        "declared fit floor, and not after the record's actualIssueUtc or "
        "the publication commit time. Baseline: released calibration artifact "
        "fit cutoff 2026-12-15T00:00:00Z plus prefix-fitted role/closing/prior "
        "components at the origin's known-date bound; effective fitCutoffUtc "
        "= max(component cutoffs), recorded per record (for example "
        "2026-12-31T00:00:00Z for a 2027-01-01 origin and 2027-01-01T00:00:00Z "
        "for a 2027-01-02 origin). Candidate: pinned Task 2 recent-workload "
        "artifact fit cutoff 2026-12-09T12:00:00Z; no prospective refit."),
    "justification": (
        "A fixed cutoff is rejected for the successor: continuing capture "
        "needs each origin's fit to use the latest origin-known data before "
        "that origin, and baseline prefix-fitted components legitimately "
        "advance with the known-date bound. The rolling rule forbids "
        "look-ahead per record (cutoff strictly before its own origin and not "
        "after issue/commit) and pins a declared floor so stale fits older "
        "than the released calibration artifact / pinned Task 2 artifact are "
        "denied."),
    "v1Compatibility": (
        "v1's prose 'strictly before the first origin' is unchanged for "
        "protocol.version=1 records; v2 replaces it with this structured "
        "rolling policy. The v1 first pair remains graded only under the "
        "archived v1 protocol."),
}

STORE_V2 = {
    "storeVersion": SUCCESSOR_STORE_VERSION,
    "captureRoot": SUCCESSOR_CAPTURE_ROOT,
    "paths": {
        "store": SUCCESSOR_STORE_PATH,
        "universe": SUCCESSOR_UNIVERSE_PATH,
        "captureManifest": SUCCESSOR_CAPTURE_MANIFEST_PATH,
    },
    "freshOriginKnownSnapshot": True,
    "snapshotPolicy": (
        "The successor collection uses a fresh consistent origin-known DB "
        "snapshot and a new store version. The v1 store "
        "(data/eval/prospective-2027/capture/, snapshot a5ec3230... as of "
        "2026-12-30T14:16Z) is retained immutable for the v1 first pair and "
        "must not be appended under v2: capture refuses to mix snapshots, and "
        "the store/capture manifests pin the protocol identity and sha256. "
        "Capture commands must pass --capture-root "
        "data/eval/prospective-2027/capture-v2 and --protocol-file "
        "implementation/prospective-2027/protocol/protocol.json."),
    "protocolArtifact": "implementation/prospective-2027/protocol/protocol.json",
    "note": (
        "No data/ directory or DB snapshot is present in this checkout; the "
        "live v2 store is created at capture time once a fresh snapshot is "
        "restored. The v2 freeze records captureStoreAtFreeze.present=false."),
}

COVERAGE_ACCOUNTANCY_V2 = {
    "schemaVersion": "prospective-coverage-accountancy-1",
    "basis": "capture_conditional",
    "statement": (
        "Capture-conditional coverage: coverage rates, matched pairs, "
        "standouts and release gates are computed only over the captured "
        "origin-known universe (cases with universe/record evidence in the "
        "v2 store). Eligible H24 slots in the declared study window with no "
        "capture or universe evidence are recorded separately as missed "
        "slots, never retro-published, and never added to capture-conditional "
        "coverage denominators, matched pairs or gates. Every manifest slot, "
        "universe slot, label-derived slot and declared gap is reported "
        "explicitly with a reason."),
    "studyWindow": {
        "firstEligibleSlotUtc": SUCCESSOR_FIRST_ELIGIBLE_SLOT_UTC,
        "stopDate": STOP_DATE,
        "inclusive": True,
        "eligibleSlotRule": (
            "regular-season 2027 H24 slots (slotName H24; |scheduledOriginUtc "
            "- (origin-known tipoff - 24 h)| <= 30 min) with scheduledOriginUtc "
            ">= firstEligibleSlotUtc and targetDate <= stopDate"),
        "firstSlotRule": SUCCESSOR_FIRST_ELIGIBLE_SLOT_RULE,
    },
    "missedSlotDefinition": (
        "an eligible H24 slot in the declared v2 study window with no capture "
        "or universe evidence (no universe rows, records or cases for that "
        "originSlot); derived from final-label evidence (label tipoff - 24 h "
        "origin in the study window) and/or listed in declaredMissedSlots or "
        "capture-manifest expectedSlots; a manifest slot entry with no "
        "universe rows is reported as capturedSlotsWithoutUniverseEvidence "
        "and is not treated as captured evidence"),
    "evidenceSources": {
        "capturedSlots": (
            "originSlot values with universe rows or forecast records/cases; "
            "reported with per-slot eligible case counts and manifest status"),
        "labelDerivedSlots": (
            "final-label package entries for regular-season 2027 games in the "
            "study window: slot origin = verifiedTipoffUtc - 24 h (H24 rule); "
            "revised-schedule labels are excluded; labels cover captured cases "
            "plus case-player follow-ups only, so label-derived missed slots "
            "and case counts are lower bounds on the true schedule enumeration"),
        "captureManifestExpectedSlots": (
            "optional capture-manifest expectedSlots/scheduleSlots entries "
            "listing eligible slots expected in the study window; any entry "
            "without capture/universe evidence is reported as missed"),
        "declaredPredecessorGap": (
            "protocol-declared H24 slots before firstEligibleSlotUtc; reported "
            "for accountancy only and never treated as v2 missed slots or v2 "
            "denominators"),
        "declaredMissedSlots": (
            "protocol-declared missed slots inside the v2 study window "
            "(empty at freeze; later missed slots are derived by the grader "
            "from label/expected-slot evidence)"),
    },
    "predecessorGap": {
        "scope": "predecessor_gap_before_v2_study_start",
        "note": (
            "V1-era H24 slots before 2027-01-01T18:00:00Z, declared at the "
            "successor freeze. 2026-12-30T23:00:00Z (game 0022600482, 48 "
            "cases) is the captured v1 first pair retained immutably in the v1 "
            "store; the other nine slots are uncaptured and cannot be "
            "retro-published. 306 of 354 v1-eligible cases through "
            "2026-12-31T02:00:00Z were uncaptured; counts for 2026-12-31T22:00Z "
            "and the four 2027-01-01 early slots were not all pinned in the "
            "review and are recorded as published."),
        "slots": list(PREDECESSOR_GAP_SLOTS),
        "summary": copy.deepcopy(PREDECESSOR_GAP_SUMMARY),
    },
    "declaredMissedSlots": [],
    "reconciliation": {
        "captureConditionalDenominatorsOnly": True,
        "missedSlotsEnterCoverageDenominators": False,
        "missedSlotsEnterMatchedPairs": False,
        "missedSlotsEnterGates": False,
        "retroactivePublicationAllowed": False,
        "formula": (
            "expected eligible slots/cases (captured + missed) are reported "
            "side by side; capture-conditional coverage rates, matched pairs "
            "and gates use captured universe cases only"),
        "noSilentDrop": (
            "every manifest slot, universe slot, label-derived slot and "
            "declared gap is reported explicitly with a reason"),
        "missingUniverseEvidence": (
            "a capture-manifest slot with no universe rows is reported under "
            "missedSlots.capturedSlotsWithoutUniverseEvidence and is not "
            "silently counted as captured coverage"),
    },
    "reporting": {
        "scorecardPath": "coverage.accountancy",
        "manifestCountsPath": "counts.coverageAccountancy",
        "requiredSections": [
            "capturedSlots", "missedSlots", "predecessorGap",
            "reconciliation"],
    },
}

BASELINE_COMPONENT_FALLBACKS_V2 = {
    "schemaVersion": "prospective-baseline-component-fallbacks-1",
    "arm": CONTROL_ARM,
    "declaredAt": "successor-v2-freeze",
    "policy": {
        "fallbackAllowed": True,
        "fallbackReleaseEligible": True,
        "fallbackIsDeclaredForecast": True,
        "abstentionSeparate": True,
        "fallbackRowCovered": True,
        "rule": (
            "A baseline fallback row is a declared forecast (status=fallback "
            "with fallback.reason/source recorded); it remains covered and "
            "release-eligible when provenance is serving/non-diagnostic, "
            "calibration is production-equivalent (or a declared uncalibrated "
            "candidate artifact for the candidate arm) and timing/fit rules "
            "pass. It is reported in coverage.fallback/fallbackReasons and in "
            "scorecard.baselineComponentFallbacks; it is never silently "
            "treated as issued or dropped. An abstention/error row is not a "
            "forecast and is not covered; it is reported separately "
            "(abstained/error) and never zero-filled."),
        "disclosure": (
            "Baseline component application is disclosed per component "
            "(closing, role, matchup, injury) from record provenance."
            "fitComponents and fallback.reason. Component unavailability is "
            "not a release exclusion; it is disclosed with counts and "
            "reasons."),
    },
    "components": {
        "closing": {
            "description": "closing-game tendency component of the released "
                           "quarter-role-closing baseline",
            "evidenceFields": ["provenance.fitComponents.closing",
                               "provenance.configuration.applied.closingStatus",
                               "closingStatus"],
            "appliedStatusValues": ["applied"],
            "knownUnavailableReasons": [
                "unavailable_no_closing_windows",
                "unavailable_no_valid_closing_evidence",
            ],
        },
        "role": {
            "description": "role/quarter distribution component of the "
                           "released baseline",
            "evidenceFields": ["provenance.fitComponents.role",
                               "provenance.configuration.applied.roleStatus",
                               "roleStatus"],
            "appliedStatusValues": ["applied"],
            "knownUnavailableReasons": ["unavailable_no_valid_minutes"],
        },
        "matchup": {
            "description": "matchup/opponent adjustment component of the "
                           "released baseline",
            "evidenceFields": ["provenance.fitComponents.matchup",
                               "provenance.configuration.applied.matchupStatus",
                               "matchupStatus"],
            "appliedStatusValues": ["applied"],
            "knownUnavailableReasons": [
                "unavailable_no_matchup_history",
                "unavailable_no_valid_matchup",
            ],
        },
        "injury": {
            "description": "origin-known injury/availability adjustment "
                           "component of the released baseline",
            "evidenceFields": ["provenance.fitComponents.injury"],
            "appliedStatusValues": ["applied"],
            "knownUnavailableReasons": ["unavailable"],
        },
    },
    "reporting": {
        "scorecardPath": "baselineComponentFallbacks",
        "basis": (
            "selected baseline records on the full eligible cohort; counts are "
            "extracted from each graded store's records (provenance."
            "fitComponents and fallback/status fields) and never inferred from "
            "the historical evidence below"),
        "fallbackCountsFromCoverage": (
            "fallbackCount/fallbackReasons must agree with coverage."
            "fullEligible.perArm.<baseline>.categories.fallback and "
            "fallbackReasons"),
    },
    "knownFirstPairEvidence": {
        "label": "historical_v1_first_pair_evidence_not_v2_live_counts",
        "originSlot": "H24@2026-12-30T23:00:00Z",
        "gameId": "0022600482",
        "caseCount": 48,
        "baselineFallbackCount": 47,
        "fallbackReasons": {"DISCIPLINE_PARTIALLY_VERIFIED": 47},
        "baselineAbstainedCount": 1,
        "abstainedReason": "abstained_no_personal_history",
        "abstainedPlayerIds": ["1627732"],
        "componentApplied": {"closing": 42, "role": 47, "matchup": 48},
        "componentUnavailable": {"closing": 6, "role": 1, "matchup": 0},
        "componentUnavailablePlayers": {
            "closing": ["1627732", "1629610", "1641815", "1642284",
                        "1642951", "203967"],
            "role": ["1627732"],
            "matchup": [],
        },
        "candidateIssuedCount": 48,
        "gradeKey": "grade-d0dd6f6d3bf03bd3",
        "evidence": (
            "implementation/prospective-2027/part-1-task-4/first-pair-summary.json; "
            "implementation/prospective-2027/coordinator/review-i3-i4.md D3"),
        "note": (
            "Historical v1 first-pair record; not v2 live counts and not a v2 "
            "study denominator."),
    },
    "scratchEvidence": {
        "label": "historical_scratch_capture_evidence_not_protocol_eligible",
        "originSlot": "H24@2026-12-31T22:00:00Z",
        "gameId": "0022600486",
        "caseCount": 44,
        "baselineFallbackCount": 43,
        "fallbackReasons": {
            "DISCIPLINE_PARTIALLY_VERIFIED": 42,
            "GAME_TOTALS_FALLBACK": 1,
        },
        "baselineAbstainedCount": 1,
        "abstainedPlayerIds": ["1643519"],
        "gameTotalsFallbackPlayerIds": ["1641736"],
        "componentApplied": {"closing": 35, "role": None, "matchup": None},
        "componentUnavailable": {"closing": 9, "role": None, "matchup": None},
        "evidence": (
            "implementation/prospective-2027/coordinator/review-i3-i4.md "
            "section 7.3 (scratch /tmp capture; outside the live root, not "
            "release-eligible evidence)"),
        "note": (
            "Recorded to show component fallback rates vary by origin "
            "(closing applied 35/44, unavailable 9/44; one GAME_TOTALS_FALLBACK "
            "vs zero in the first pair); not v2 evidence."),
    },
    "successorLiveCounts": {
        "status": "pending_data_restore",
        "note": (
            "v2 live capture/preflight/grade are data-blocked in this "
            "checkout: no data/ directory, no DB snapshot and no v2 capture "
            "store exist. No live v2 fallback counts are claimed here; the "
            "grader reports the actual counts for each graded v2 store in "
            "scorecard.baselineComponentFallbacks from provenance."
            "fitComponents and fallback fields."),
        "expectedReporting": "scorecard.baselineComponentFallbacks",
    },
}

GATES_V2 = copy.deepcopy(GATES)
GATES_V2["coverageAccountancyRule"] = (
    "Missed H24 slots/cases are reported separately in coverage.accountancy "
    "and never enter capture-conditional coverage denominators, matched pairs "
    "or release gates. The grader records a coverageAccountancy check as pass "
    "when the declared accountancy is computed and reported; it is reporting "
    "accountability, not a release gate.")

SUCCESSOR_ARM_DEFINITIONS = copy.deepcopy(ARM_DEFINITIONS)
SUCCESSOR_ARM_DEFINITIONS[CONTROL_ARM]["fitArtifactNote"] = (
    "rolling per-origin fitCutoffPolicy (v2): effective fitCutoffUtc = max("
    "released calibration artifact cutoff 2026-12-15T00:00:00Z, prefix-fitted "
    "component cutoffs at the origin's known-date bound) must be strictly "
    "before each origin's scheduledOriginUtc, not before the arm floor "
    "2026-12-15T00:00:00Z and not after actualIssueUtc/commit; calibration "
    "provenance classification must be production-equivalent")
SUCCESSOR_ARM_DEFINITIONS[CANDIDATE_ARM]["fitArtifactNote"] = (
    "pinned Task 2 recent-workload artifacts fit cutoff 2026-12-09T12:00:00Z "
    "(strictly before the first v2 origin, equals the arm floor "
    "2026-12-09T12:00:00Z); no prospective refit; uncalibrated pinned artifact")

# Rule sections excluded from rulesSha256 -----------------------------------
_ENVELOPE_KEYS = ("protocol", "artifacts", "freeze", "rulesSha256")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_canonical(value) -> str:
    return _sha256_text(_canonical(value))


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def protocol_file_bytes(protocol) -> bytes:
    """Canonical on-disk bytes of the protocol artifact (pretty JSON)."""
    return (json.dumps(protocol, sort_keys=True, indent=2, ensure_ascii=True)
            + "\n").encode("utf-8")


def rules_payload(protocol) -> dict:
    """The rule content that must not change after freeze."""
    return {key: copy.deepcopy(value) for key, value in protocol.items()
            if key not in _ENVELOPE_KEYS}


def rules_sha256(protocol) -> str:
    return _sha256_canonical(rules_payload(protocol))


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def build_protocol(*, version=PROTOCOL_VERSION, status="draft",
                   frozen_at_utc=None, artifacts=None, freeze=None) -> dict:
    """Return the protocol document (draft by default).

    ``version=1`` reproduces the original v1 protocol (rules unchanged; the
    archived v1 artifact stays valid and byte-identical).  ``version=2``
    builds the successor: successor study start, rolling fit-cutoff policy,
    coverage/missed-slot accountancy, baseline component-fallback disclosure
    and the v2 store declaration.
    """
    if version not in SUPPORTED_PROTOCOL_VERSIONS:
        raise ValueError(
            "protocol version must be one of "
            f"{SUPPORTED_PROTOCOL_VERSIONS}, got {version!r}")
    protocol = {
        "schemaVersion": PROTOCOL_SCHEMA_VERSION,
        "protocol": {
            "id": PROTOCOL_ID,
            "version": PROTOCOL_VERSION,
            "part": PROTOCOL_PART,
            "name": PROTOCOL_NAME,
            "status": status,
        },
        "season": SEASON,
        "seasonType": SEASON_TYPE,
        "seasonTypeRule": SEASON_TYPE_RULE,
        "firstEligibleSlotUtc": FIRST_ELIGIBLE_SLOT_UTC,
        "stopDate": STOP_DATE,
        "stopDateRule": STOP_DATE_RULE,
        "arms": {
            "control": CONTROL_ARM,
            "candidate": CANDIDATE_ARM,
            "primary": list(PRIMARY_ARMS),
            "definitions": copy.deepcopy(ARM_DEFINITIONS),
            "releaseEligibility": {
                "provenanceKind": "serving",
                "diagnostic": False,
                "fallbackEligible": True,
                "requiresCalibrationProvenance": True,
                "baselineCalibrationClassificationsAllowed":
                    list(ARM_DEFINITIONS[CONTROL_ARM][
                        "calibrationClassificationsAllowed"]),
                "candidateUncalibratedAllowed": True,
                "fixtureOrDiagnosticNeverQualifies": True,
                "nonProtocolArms": "any arm other than the primary arms is "
                                   "reported as diagnostic/extra only and "
                                   "never enters the primary contrast or a "
                                   "release decision",
            },
        },
        "scoring": pc.scoring_block(),
        "representation": {
            "version": "aligned-draws-1",
            "drawCount": pc.DRAW_COUNT,
            "drawIds": "0..319",
            "fields": ["minutes", "fpts"],
            "alignedAcrossArms": True,
            "pairedSeeds": True,
            "caseSeedPolicy": "deterministic per canonical case; identical "
                              "aligned draw ids across arms",
        },
        "seed": {
            "bootstrapSeed": pc.BOOTSTRAP_SEED,
            "bootstrapReplicates": pc.BOOTSTRAP_REPLICATES,
            "caseSeedPolicy": "deterministic per canonical case; identical "
                              "aligned draw ids across arms",
        },
        "h24": {
            "slotName": SLOT_NAME,
            "slotOffsetHours": SLOT_OFFSET_HOURS,
            "definition": "H24 scheduled origin = origin-known tipoff - 24 h; "
                          "the origin-known tipoff is the verified/scheduled "
                          "tipoff from the resolved schedule revision recorded "
                          "on the forecast at capture",
            "publicationToleranceMinutes": PUBLICATION_TOLERANCE_MINUTES,
            "commonOriginToleranceMinutes": COMMON_ORIGIN_TOLERANCE_MINUTES,
            "requireCommonInputOriginInSlot": True,
            "requirePublicationWithinTolerance": True,
            "requirePublicationBeforeFinalTipoff": True,
            "requirePublicationBeforeOriginKnownTipoff": True,
            "tipoffChangeToleranceMinutes": TIPOFF_CHANGE_TOLERANCE_MINUTES,
            "commonInputOrigin": "case.scheduledOriginUtc / originSlot shared "
                                 "by both arms; |scheduledOriginUtc - "
                                 "(originKnownTipoff - 24 h)| <= 30 min and "
                                 "slotName == 'H24'",
            "actualPublication": "record.actualIssueUtc; |actualIssueUtc - "
                                 "scheduledOriginUtc| <= 30 min and "
                                 "actualIssueUtc <= final tipoff; lateIssuance "
                                 "flag or publication after tipoff is "
                                 "excluded_late_issuance",
            "latestCommonEligibleOrigin": (
                "Within one playerGameKey: candidate origins are H24 origin "
                "slots in the slot window at which every primary arm has a "
                "structurally eligible record (result-bearing or explicit "
                "abstention/error, not missing and not structurally "
                "excluded). Select the latest scheduledOriginUtc; within it "
                "each arm's primary record is its latest eligible revision "
                "(max actualIssueUtc, then forecastRevision, then "
                "contentSha256). If no common origin exists, the selected "
                "origin is the latest origin at which any primary arm has a "
                "structurally eligible record and absent arms are reported "
                "missing."),
            "excludeRevisedGameIdentity": True,
            "excludeUnverifiedTipoff": True,
            "exclusionReasons": {
                "excluded_revised_game_identity": "schedule identity revised "
                    "(rescheduled/postponed/replaced) or final verified "
                    "tipoff differs from the origin-known tipoff by more "
                    "than 30 min",
                "excluded_unverified_tipoff": "origin-known or final tipoff "
                    "missing/unverified for a resolved final",
                "excluded_late_issuance": "actual publication after the "
                    "origin-known or final tipoff, or lateIssuance=true",
                "excluded_publication_outside_window": "actual publication "
                    "more than 30 min from the H24 slot",
                "excluded_non_h24_slot": "slotName other than H24 or common "
                    "origin more than 30 min from origin-known tipoff - 24 h",
                "excluded_secondary_lead_window": "H3/H48 or other secondary "
                    "lead window kept outside H24 primary aggregates",
                "excluded_scoring_revision_mismatch": "record scoring "
                    "revision differs from the frozen scoring revision",
                "excluded_non_primary_arm": "arm is not a primary protocol "
                    "arm (diagnostic/extra only)",
                "excluded_after_stop_date": "targetDate after stopDate",
                "excluded_non_regular_season": "not an NBA regular-season "
                    "game id",
                "excluded_outside_study_start": "target game's H24 origin "
                    "slot predates the first eligible slot",
                "excluded_unknown_game": "game/tipoff not in the origin-known "
                    "schedule",
            },
            "secondaryLeadWindows": copy.deepcopy(SECONDARY_LEAD_WINDOWS),
            "secondaryWindowsOutsidePrimary": SECONDARY_WINDOWS_OUTSIDE_PRIMARY,
        },
        "eligibility": {
            "season": SEASON,
            "seasonType": SEASON_TYPE,
            "regularSeasonOnly": True,
            "stopDate": STOP_DATE,
            "firstEligibleSlotUtc": FIRST_ELIGIBLE_SLOT_UTC,
            "headlineMinimum": copy.deepcopy(HEADLINE_MINIMUM),
            "focalMinima": copy.deepcopy(FOCAL_MINIMA),
            "subgroupMinimum": copy.deepcopy(SUBGROUP_MINIMUM),
            "smallCohortsDescriptive": True,
            "fullEligibleCohort": "one row per distinct canonical "
                                  "playerGameKey H24 outcome in the origin-known "
                                  "universe (regular season, first eligible "
                                  "slot .. stopDate), independent of whether "
                                  "an arm forecasts",
            "primaryEligibleCohort": "full eligible cohort minus cases excluded "
                                     "for revised game identity or unverified "
                                     "tipoff",
            "accuracyBasis": "verified_played outcomes only; verified DNP is "
                             "excluded from conditional-on-playing accuracy "
                             "and never zero-filled; pending/missing/unverified "
                             "outcomes are reported in coverage and excluded "
                             "from accuracy",
            "pairMinimum": "a matched pair requires a verified_played outcome "
                           "and structurally eligible H24 results for both "
                           "primary arms; official zeros are policy results "
                           "and are reported separately (matched performance "
                           "includes issued and fallback usable forecasts; "
                           "official-zero and diagnostic pairs are excluded "
                           "from primary matched performance and reported "
                           "separately)",
            "caseWeight": "1.0 per distinct verified played outcome (H24 "
                          "selects one origin per playerGameKey; repeated "
                          "origins are never treated as independent "
                          "outcomes)",
        },
        "metrics": {
            "primary": "fptsCrps",
            "thresholds": list(pc.THRESHOLDS),
            "strictThresholdRule": "FPTS > threshold",
            "meanBrier": "mean over the four frozen thresholds of "
                         "(P(FPTS > t) - 1[actual > t])^2",
            "crps": "E|X - y| - 0.5 * E|X - X'| (sorted-draw identity)",
            "medianMae": "|median(draws) - actual|",
            "intervalCoverage": "central 50% (q25..q75) and 80% (q10..q90) "
                                "empirical coverage; widths reported",
            "reportedMetrics": [
                "fptsCrps", "fptsMedianMae", "fptsCoverage50",
                "fptsCoverage80", "fptsWidth50", "fptsWidth80", "meanBrier",
                "minutesMedianMae", "minutesCoverage50", "minutesCoverage80",
                "minutesWidth50", "minutesWidth80",
            ],
            "pairedUncertainty": copy.deepcopy(PAIRED_UNCERTAINTY),
            "effectMargins": copy.deepcopy(EFFECT_MARGINS),
            "originCounts": "report per-origin eligibility, selected origin, "
                            "superseded origins/revisions and exclusion "
                            "reasons",
        },
        "gates": copy.deepcopy(GATES),
        "strata": {
            "focalCohorts": list(FOCAL_COHORTS),
            "definitions": copy.deepcopy(STRATA_DEFINITIONS),
            "reporting": "report matched performance and coverage by stratum "
                         "with distinct verified played outcome and ISO week "
                         "counts; strata below their predeclared minima are "
                         "descriptive only, never a release gate",
        },
        "episodeRule": copy.deepcopy(EPISODE_RULE),
        "labels": copy.deepcopy(LABEL_POLICY),
    }
    if version == SUCCESSOR_PROTOCOL_VERSION:
        protocol["protocol"]["version"] = SUCCESSOR_PROTOCOL_VERSION
        protocol["protocol"]["name"] = PROTOCOL_NAME_V2
        protocol["firstEligibleSlotUtc"] = SUCCESSOR_FIRST_ELIGIBLE_SLOT_UTC
        protocol["arms"]["definitions"] = copy.deepcopy(
            SUCCESSOR_ARM_DEFINITIONS)
        protocol["gates"] = copy.deepcopy(GATES_V2)
        protocol["eligibility"].update({
            "firstEligibleSlotUtc": SUCCESSOR_FIRST_ELIGIBLE_SLOT_UTC,
            "studyStartRule": SUCCESSOR_FIRST_ELIGIBLE_SLOT_RULE,
            "coverageBasis": "capture_conditional",
            "missedSlotsPolicy": (
                "eligible H24 slots in the declared study window with no "
                "capture/universe evidence are reported separately under "
                "coverage.accountancy as missed slots; they never enter "
                "capture-conditional coverage denominators, matched pairs or "
                "gates and are never retro-published"),
            "fullEligibleCohort": (
                "one row per distinct canonical playerGameKey H24 outcome in "
                "the captured origin-known universe (regular season, first "
                "eligible slot .. stopDate), independent of whether an arm "
                "forecasts. Capture-conditional: eligible H24 slots with no "
                "capture/universe evidence (missed slots) are reported "
                "separately under coverage.accountancy and are not part of "
                "this denominator"),
            "primaryEligibleCohort": (
                "capture-conditional full eligible cohort minus cases excluded "
                "for revised game identity or unverified tipoff; missed slots "
                "are reported separately and never enter this denominator"),
        })
        protocol["fitCutoffPolicy"] = copy.deepcopy(FIT_CUTOFF_POLICY_V2)
        protocol["coverageAccountancy"] = copy.deepcopy(
            COVERAGE_ACCOUNTANCY_V2)
        protocol["baselineComponentFallbacks"] = copy.deepcopy(
            BASELINE_COMPONENT_FALLBACKS_V2)
        protocol["store"] = copy.deepcopy(STORE_V2)
    if status == "frozen":
        protocol["protocol"]["frozenAtUtc"] = (
            frozen_at_utc or pc.utc_now())
    else:
        protocol["protocol"]["frozenAtUtc"] = None
    protocol["rulesSha256"] = rules_sha256(protocol)
    if artifacts is not None:
        protocol["artifacts"] = copy.deepcopy(artifacts)
    if freeze is not None:
        protocol["freeze"] = copy.deepcopy(freeze)
    return protocol


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _is_utc(value) -> bool:
    if not isinstance(value, str):
        return False
    try:
        pc.parse_utc(value)
    except Exception:  # noqa: BLE001
        return False
    return True


def _close(first, second, tolerance=1e-9) -> bool:
    try:
        return abs(float(first) - float(second)) <= tolerance
    except (TypeError, ValueError):
        return False


def validate_protocol(protocol) -> list[str]:
    """Validate a draft or frozen protocol document; returns error strings."""
    errors: list[str] = []
    if not isinstance(protocol, dict):
        return ["protocol must be an object"]
    if protocol.get("schemaVersion") != PROTOCOL_SCHEMA_VERSION:
        errors.append(
            f"schemaVersion must be {PROTOCOL_SCHEMA_VERSION!r}")
    header = protocol.get("protocol")
    if not isinstance(header, dict):
        return errors + ["protocol header must be an object"]
    if header.get("id") != PROTOCOL_ID:
        errors.append(f"protocol.id must be {PROTOCOL_ID!r}")
    version = header.get("version")
    if version not in SUPPORTED_PROTOCOL_VERSIONS:
        errors.append(
            "protocol.version must be one of "
            f"{list(SUPPORTED_PROTOCOL_VERSIONS)}")
        version = None
    if header.get("part") != PROTOCOL_PART:
        errors.append(f"protocol.part must be {PROTOCOL_PART!r}")
    status = header.get("status")
    if status not in ("draft", "frozen"):
        errors.append("protocol.status must be 'draft' or 'frozen'")
    frozen_at = header.get("frozenAtUtc")
    if status == "frozen":
        if not _is_utc(frozen_at):
            errors.append("frozen protocol requires canonical frozenAtUtc")
        if "artifacts" not in protocol or not isinstance(
                protocol.get("artifacts"), dict):
            errors.append("frozen protocol requires an artifacts object")
        if "freeze" not in protocol or not isinstance(
                protocol.get("freeze"), dict):
            errors.append("frozen protocol requires a freeze object")
    else:
        if frozen_at is not None:
            errors.append("draft protocol must have frozenAtUtc=null")
        if protocol.get("artifacts") is not None:
            errors.append("draft protocol must not carry artifacts")
        if protocol.get("freeze") is not None:
            errors.append("draft protocol must not carry freeze evidence")
    if protocol.get("rulesSha256") != rules_sha256(protocol):
        errors.append("rulesSha256 does not match the rule content")
    if protocol.get("season") != SEASON or protocol.get("seasonType") != SEASON_TYPE:
        errors.append("season/seasonType must be 2027 regular season")
    if protocol.get("stopDate") != STOP_DATE:
        errors.append(f"stopDate must be {STOP_DATE!r}")
    expected_first = (SUCCESSOR_FIRST_ELIGIBLE_SLOT_UTC
                      if version == SUCCESSOR_PROTOCOL_VERSION
                      else FIRST_ELIGIBLE_SLOT_UTC)
    if version is not None and \
            protocol.get("firstEligibleSlotUtc") != expected_first:
        errors.append(
            f"protocol.version={version} requires firstEligibleSlotUtc="
            f"{expected_first!r}")

    # Arms.
    arms = protocol.get("arms") or {}
    if arms.get("control") != CONTROL_ARM or arms.get("candidate") != CANDIDATE_ARM:
        errors.append("arms.control/arms.candidate must be the frozen arms")
    if list(arms.get("primary") or []) != list(PRIMARY_ARMS):
        errors.append("arms.primary must list the two primary arms")
    definitions = arms.get("definitions") or {}
    for arm in PRIMARY_ARMS:
        info = definitions.get(arm)
        if not isinstance(info, dict):
            errors.append(f"arms.definitions[{arm!r}] missing")
            continue
        if not str(info.get("modelVersion") or "").strip():
            errors.append(f"arms.definitions[{arm!r}].modelVersion missing")
    if isinstance(definitions.get(CONTROL_ARM), dict):
        allowed = definitions[CONTROL_ARM].get(
            "calibrationClassificationsAllowed") or []
        if set(allowed) != {
                "verified_production_reference",
                "historically_reconstructable_reference"}:
            errors.append("baseline calibration classifications must allow "
                          "both production-equivalent classes")
    release = arms.get("releaseEligibility") or {}
    if release.get("provenanceKind") != "serving":
        errors.append("release eligibility requires serving provenance")
    if release.get("diagnostic") is not False:
        errors.append("release eligibility requires diagnostic=false")
    if release.get("fallbackEligible") is not True:
        errors.append("declared fallback must be release-eligible")
    if release.get("fixtureOrDiagnosticNeverQualifies") is not True:
        errors.append("fixture/diagnostic must never qualify release")

    # Scoring / representation / seed.
    scoring = protocol.get("scoring") or {}
    errors.extend(f"scoring: {item}" for item in pc.validate_scoring_block(scoring))
    if scoring.get("scoringRevision") != pc.SCORING_REVISION:
        errors.append(
            f"scoring.scoringRevision must be {pc.SCORING_REVISION!r}")
    if scoring.get("league") != pc.PRIMARY_LEAGUE:
        errors.append(f"scoring.league must be {pc.PRIMARY_LEAGUE!r}")
    rep = protocol.get("representation") or {}
    if rep.get("drawCount") != pc.DRAW_COUNT:
        errors.append(f"representation.drawCount must be {pc.DRAW_COUNT}")
    if rep.get("drawIds") != f"0..{pc.DRAW_COUNT - 1}":
        errors.append("representation.drawIds must be 0..319")
    if set(rep.get("fields") or []) != {"minutes", "fpts"}:
        errors.append("representation.fields must be minutes and fpts")
    if rep.get("alignedAcrossArms") is not True or rep.get("pairedSeeds") is not True:
        errors.append("representation must be aligned and paired across arms")
    seed = protocol.get("seed") or {}
    if seed.get("bootstrapSeed") != pc.BOOTSTRAP_SEED:
        errors.append(f"seed.bootstrapSeed must be {pc.BOOTSTRAP_SEED}")
    if seed.get("bootstrapReplicates") != pc.BOOTSTRAP_REPLICATES:
        errors.append(
            f"seed.bootstrapReplicates must be {pc.BOOTSTRAP_REPLICATES}")

    # H24 rule.
    h24 = protocol.get("h24") or {}
    required_true = (
        "requireCommonInputOriginInSlot", "requirePublicationWithinTolerance",
        "requirePublicationBeforeFinalTipoff",
        "requirePublicationBeforeOriginKnownTipoff",
        "excludeRevisedGameIdentity", "excludeUnverifiedTipoff",
    )
    if h24.get("slotName") != SLOT_NAME:
        errors.append("h24.slotName must be 'H24'")
    if not _close(h24.get("slotOffsetHours"), SLOT_OFFSET_HOURS):
        errors.append("h24.slotOffsetHours must be 24")
    if not _close(h24.get("publicationToleranceMinutes"),
                  PUBLICATION_TOLERANCE_MINUTES):
        errors.append("h24.publicationToleranceMinutes must be 30")
    if not _close(h24.get("commonOriginToleranceMinutes"),
                  COMMON_ORIGIN_TOLERANCE_MINUTES):
        errors.append("h24.commonOriginToleranceMinutes must be 30")
    if not _close(h24.get("tipoffChangeToleranceMinutes"),
                  TIPOFF_CHANGE_TOLERANCE_MINUTES):
        errors.append("h24.tipoffChangeToleranceMinutes must be 30")
    for name in required_true:
        if h24.get(name) is not True:
            errors.append(f"h24.{name} must be true")
    if not str(h24.get("definition") or "").strip():
        errors.append("h24.definition must be present")
    reasons = h24.get("exclusionReasons") or {}
    for code in ("excluded_revised_game_identity", "excluded_unverified_tipoff",
                 "excluded_late_issuance",
                 "excluded_publication_outside_window",
                 "excluded_secondary_lead_window"):
        if code not in reasons:
            errors.append(f"h24.exclusionReasons missing {code!r}")
    if set((h24.get("secondaryLeadWindows") or {})) != {"H3", "H48"}:
        errors.append("h24.secondaryLeadWindows must contain H3 and H48")
    if not str(h24.get("latestCommonEligibleOrigin") or "").strip():
        errors.append("h24.latestCommonEligibleOrigin rule must be present")

    # Eligibility and sample minima.
    eligibility = protocol.get("eligibility") or {}
    if eligibility.get("headlineMinimum") != HEADLINE_MINIMUM:
        errors.append("eligibility.headlineMinimum must be 500 outcomes / 8 "
                      "ISO weeks")
    if eligibility.get("focalMinima") != FOCAL_MINIMA:
        errors.append("eligibility.focalMinima must equal the predeclared "
                      "focal minima")
    if eligibility.get("smallCohortsDescriptive") is not True:
        errors.append("eligibility.smallCohortsDescriptive must be true")
    if eligibility.get("regularSeasonOnly") is not True:
        errors.append("eligibility.regularSeasonOnly must be true")
    if eligibility.get("season") != SEASON:
        errors.append("eligibility.season must be 2027")
    if version is not None and \
            eligibility.get("firstEligibleSlotUtc") != expected_first:
        errors.append(
            f"eligibility.firstEligibleSlotUtc must equal the top-level "
            f"firstEligibleSlotUtc {expected_first!r}")

    # Metrics, thresholds and margins.
    metrics = protocol.get("metrics") or {}
    if list(metrics.get("thresholds") or []) != list(pc.THRESHOLDS):
        errors.append("metrics.thresholds must be the frozen four thresholds")
    if metrics.get("strictThresholdRule") != "FPTS > threshold":
        errors.append("metrics.strictThresholdRule must be 'FPTS > threshold'")
    margins = metrics.get("effectMargins") or {}
    crps = margins.get("fptsCrps") or {}
    if not _close(crps.get("minRelativeImprovement"), 0.01):
        errors.append("fptsCrps margin must be 0.01 relative improvement")
    if crps.get("pairedUpperBoundBelowZero") is not True:
        errors.append("fptsCrps gate requires paired 95% upper bound < 0")
    if not _close((margins.get("meanBrier") or {}).get(
            "maxAbsoluteDeterioration"), 0.001):
        errors.append("meanBrier tolerance must be +0.001")
    if not _close((margins.get("minutesMedianMae") or {}).get(
            "maxRelativeDeterioration"), 0.005):
        errors.append("minutes median MAE tolerance must be 0.5%")
    coverage = margins.get("coverage") or {}
    if not _close(coverage.get("maxAbsoluteErrorWorseThanBaselinePp"), 2.0):
        errors.append("coverage tolerance must be 2 percentage points")
    if list(coverage.get("intervals") or []) != [0.50, 0.80]:
        errors.append("coverage intervals must be 50% and 80%")
    usable_cov = margins.get("usableCoverage") or {}
    if not _close(usable_cov.get("overallMinimum"), 0.90):
        errors.append("usable coverage overall minimum must be 0.90")
    if not str(usable_cov.get("focalCohortRule") or "").strip():
        errors.append("usable coverage focal cohort rule must be present")
    paired = metrics.get("pairedUncertainty") or {}
    if paired.get("replicates") != pc.BOOTSTRAP_REPLICATES or \
            paired.get("seed") != pc.BOOTSTRAP_SEED:
        errors.append("paired uncertainty must use 2,000 replicates and seed "
                      "20261220")
    if (paired.get("playerClusterSensitivity") or {}).get("enabled") is not True:
        errors.append("player-cluster sensitivity must be enabled")

    # Gates.
    gates = protocol.get("gates") or {}
    if gates.get("activationAllowed") is not False:
        errors.append("gates.activationAllowed must be false")
    gate_ids = [item.get("id") for item in gates.get("candidateReleaseGates") or []
                if isinstance(item, dict)]
    for required in ("headlineSampleMinimum", "fptsCrpsImprovement",
                     "meanBrierTolerance", "minutesMedianMaeTolerance",
                     "intervalCoverageTolerance", "usableCoverage",
                     "episodeEndpoint", "validComparatorAndProvenance"):
        if required not in gate_ids:
            errors.append(f"gates.candidateReleaseGates missing {required!r}")
    if "diagnostic comparator" not in str(
            gates.get("diagnosticComparatorRule") or "").lower():
        errors.append("gates.diagnosticComparatorRule must state that a "
                      "diagnostic comparator cannot qualify an arm for release")
    if version == SUCCESSOR_PROTOCOL_VERSION and not str(
            gates.get("coverageAccountancyRule") or "").strip():
        errors.append("v2 gates.coverageAccountancyRule must declare that "
                      "missed slots stay outside capture-conditional "
                      "denominators and gates")

    # Strata.
    strata = protocol.get("strata") or {}
    if list(strata.get("focalCohorts") or []) != list(FOCAL_COHORTS):
        errors.append("strata.focalCohorts must equal the predeclared focal "
                      "cohorts")
    definitions = strata.get("definitions") or {}
    for name in ("debut", "firstAppearances", "injuryReturn", "roleExpansion",
                 "roleContraction", "sustainedExpansion",
                 "sustainedContraction", "controls"):
        if name not in definitions:
            errors.append(f"strata.definitions missing {name!r}")

    # Episode rule.
    episode = protocol.get("episodeRule") or {}
    if episode.get("module") != "model.episode_grade":
        errors.append("episodeRule.module must be model.episode_grade")
    try:  # soft import: protocol validation must work without the I.2 module
        from . import episode_grade as _eg
        if episode.get("schemaVersion") != _eg.SCHEMA_VERSION:
            errors.append("episodeRule.schemaVersion does not match "
                          "model.episode_grade.SCHEMA_VERSION")
    except Exception:  # noqa: BLE001 - missing module is reported by grader
        pass
    policy = episode.get("policy") or {}
    expected_policy = {
        "primary_lead_offset_days": 1,
        "max_targets": 5,
        "horizon_mode": "first_targets",
        "minutes_forecast_trigger": 3.0,
        "opportunity_forecast_trigger": 2.0,
        "minutes_realized_cutoff": 4.0,
        "opportunity_realized_cutoff": 2.0,
        "minutes_early_movement": 2.0,
        "opportunity_early_movement": 2.0,
        "sustained_minutes_delta": 4.0,
        "sustained_opportunity_multiplier": 1.15,
        "sustained_opportunity_delta": 2.0,
        "followup_window": 5,
        "min_followup_observed": 3,
        "followup_requires_authoritative": False,
        "followup_season_scope": "any",
        "fpts_sustain_min_delta": None,
        "trigger_known_rule": "timestamp",
        "require_trigger_verified": True,
    }
    for key, value in expected_policy.items():
        if policy.get(key) != value:
            errors.append(
                f"episodeRule.policy.{key} must be {value!r} (frozen I.2 rule)")
    if "descriptive" not in str(
            (episode.get("decisionRule") or {}).get("descriptiveOnly", "")).lower() \
            and (episode.get("decisionRule") or {}).get(
                "descriptiveOnly") is not True:
        errors.append("episodeRule.decisionRule must mark the endpoint "
                      "descriptive-only")

    # Labels.
    labels = protocol.get("labels") or {}
    if labels.get("finalLabelPackage") != "separate from the forecast store; " \
            "built under data/eval/prospective-2027/grading/":
        errors.append("labels.finalLabelPackage must document the separate "
                      "package")
    if "diagnostic" not in str(
            (labels.get("releaseEligibleProvenance") or {}).get(
                "fixtureOrDiagnosticNeverQualifies", "")).lower() and \
            (labels.get("releaseEligibleProvenance") or {}).get(
                "fixtureOrDiagnosticNeverQualifies") is not True:
        errors.append("labels release eligibility must exclude diagnostics")

    if version == SUCCESSOR_PROTOCOL_VERSION:
        errors.extend(_validate_successor_blocks(protocol))

    # Frozen envelope.
    if status == "frozen":
        errors.extend(_validate_frozen_envelope(protocol, version=version))
    return errors


def _validate_successor_fit_cutoff(protocol) -> list[str]:
    errors: list[str] = []
    policy = protocol.get("fitCutoffPolicy")
    if not isinstance(policy, dict):
        return ["v2 requires a structured top-level fitCutoffPolicy object"]
    if policy.get("mode") != "rolling":
        errors.append("v2 fitCutoffPolicy.mode must be 'rolling'")
    if policy.get("floorUtc") != FIT_CUTOFF_FLOOR_UTC:
        errors.append(
            f"v2 fitCutoffPolicy.floorUtc must be {FIT_CUTOFF_FLOOR_UTC!r}")
    expected_floors = {
        CONTROL_ARM: BASELINE_FIT_FLOOR_UTC,
        CANDIDATE_ARM: FIT_CUTOFF_FLOOR_UTC,
    }
    if policy.get("perArmFloorUtc") != expected_floors:
        errors.append(
            "v2 fitCutoffPolicy.perArmFloorUtc must be "
            f"{expected_floors!r}")
    for flag in ("requireStrictlyBeforeOrigin", "requireNotAfterIssue",
                 "requireNotAfterCommit"):
        if policy.get(flag) is not True:
            errors.append(f"v2 fitCutoffPolicy.{flag} must be true")
    for key in ("rule", "justification"):
        if not str(policy.get(key) or "").strip():
            errors.append(f"v2 fitCutoffPolicy.{key} must be present")
    return errors


def _validate_successor_store(protocol) -> list[str]:
    errors: list[str] = []
    store = protocol.get("store")
    if not isinstance(store, dict):
        return ["v2 requires a top-level store declaration"]
    if store.get("storeVersion") != SUCCESSOR_STORE_VERSION:
        errors.append(
            f"v2 store.storeVersion must be {SUCCESSOR_STORE_VERSION!r}")
    if store.get("captureRoot") != SUCCESSOR_CAPTURE_ROOT:
        errors.append(
            f"v2 store.captureRoot must be {SUCCESSOR_CAPTURE_ROOT!r}")
    expected_paths = {
        "store": SUCCESSOR_STORE_PATH,
        "universe": SUCCESSOR_UNIVERSE_PATH,
        "captureManifest": SUCCESSOR_CAPTURE_MANIFEST_PATH,
    }
    if store.get("paths") != expected_paths:
        errors.append(f"v2 store.paths must be {expected_paths!r}")
    if store.get("freshOriginKnownSnapshot") is not True:
        errors.append("v2 store.freshOriginKnownSnapshot must be true")
    if str(store.get("protocolArtifact") or "") != (
            "implementation/prospective-2027/protocol/protocol.json"):
        errors.append("v2 store.protocolArtifact must name the frozen v2 "
                      "protocol.json")
    for key in ("snapshotPolicy", "note"):
        if not str(store.get(key) or "").strip():
            errors.append(f"v2 store.{key} must be present")
    return errors


def _validate_successor_coverage_accountancy(protocol) -> list[str]:
    errors: list[str] = []
    block = protocol.get("coverageAccountancy")
    if not isinstance(block, dict):
        return ["v2 requires a top-level coverageAccountancy object"]
    if block.get("schemaVersion") != "prospective-coverage-accountancy-1":
        errors.append("v2 coverageAccountancy.schemaVersion must be "
                      "'prospective-coverage-accountancy-1'")
    if block.get("basis") != "capture_conditional":
        errors.append("v2 coverageAccountancy.basis must be "
                      "'capture_conditional'")
    if not str(block.get("statement") or "").strip():
        errors.append("v2 coverageAccountancy.statement must be present")
    window = block.get("studyWindow") or {}
    if window.get("firstEligibleSlotUtc") != \
            SUCCESSOR_FIRST_ELIGIBLE_SLOT_UTC:
        errors.append(
            "v2 coverageAccountancy.studyWindow.firstEligibleSlotUtc must be "
            f"{SUCCESSOR_FIRST_ELIGIBLE_SLOT_UTC!r}")
    if window.get("stopDate") != STOP_DATE:
        errors.append(
            f"v2 coverageAccountancy.studyWindow.stopDate must be "
            f"{STOP_DATE!r}")
    if window.get("inclusive") is not True:
        errors.append(
            "v2 coverageAccountancy.studyWindow.inclusive must be true")
    for key in ("eligibleSlotRule", "firstSlotRule"):
        if not str(window.get(key) or "").strip():
            errors.append(
                f"v2 coverageAccountancy.studyWindow.{key} must be present")
    if not str(block.get("missedSlotDefinition") or "").strip():
        errors.append(
            "v2 coverageAccountancy.missedSlotDefinition must be present")
    sources = block.get("evidenceSources") or {}
    for key in ("capturedSlots", "labelDerivedSlots",
                "captureManifestExpectedSlots", "declaredPredecessorGap",
                "declaredMissedSlots"):
        if not str(sources.get(key) or "").strip():
            errors.append(
                f"v2 coverageAccountancy.evidenceSources.{key} must be "
                "present")
    gap = block.get("predecessorGap") or {}
    if gap.get("scope") != "predecessor_gap_before_v2_study_start":
        errors.append(
            "v2 coverageAccountancy.predecessorGap.scope must be "
            "'predecessor_gap_before_v2_study_start'")
    if not str(gap.get("note") or "").strip():
        errors.append(
            "v2 coverageAccountancy.predecessorGap.note must be present")
    gap_slots = gap.get("slots")
    expected_slots = {row["originSlot"]: row for row in PREDECESSOR_GAP_SLOTS}
    if not isinstance(gap_slots, list):
        errors.append(
            "v2 coverageAccountancy.predecessorGap.slots must be a list")
    else:
        seen: dict[str, dict] = {}
        first_dt = pc.parse_utc(SUCCESSOR_FIRST_ELIGIBLE_SLOT_UTC)
        for index, row in enumerate(gap_slots):
            if not isinstance(row, dict):
                errors.append(
                    f"predecessorGap.slots[{index}] must be an object")
                continue
            slot = row.get("originSlot")
            if not slot:
                errors.append(
                    f"predecessorGap.slots[{index}].originSlot missing")
                continue
            if slot in seen:
                errors.append(f"predecessorGap slot {slot!r} duplicated")
                continue
            seen[slot] = row
            expected = expected_slots.get(slot)
            if expected is None:
                errors.append(
                    f"predecessorGap slot {slot!r} is not a declared v1-era "
                    "gap slot")
                continue
            for field in ("scheduledOriginUtc", "slotName", "targetDate",
                          "gameIds", "eligibleCases", "captured",
                          "captureVersion", "reason"):
                if row.get(field) != expected[field]:
                    errors.append(
                        f"predecessorGap slot {slot} field {field!r} must be "
                        f"{expected[field]!r}")
            try:
                if pc.parse_utc(row.get("scheduledOriginUtc")) >= first_dt:
                    errors.append(
                        f"predecessorGap slot {slot} must precede the v2 "
                        "first eligible slot")
            except Exception:  # noqa: BLE001
                errors.append(
                    f"predecessorGap slot {slot} scheduledOriginUtc invalid")
        for missing in sorted(set(expected_slots) - set(seen)):
            errors.append(
                f"predecessorGap missing declared slot {missing!r}")
        captured = [slot for slot, row in seen.items()
                    if row.get("captured") is True]
        if captured != ["H24@2026-12-30T23:00:00Z"]:
            errors.append(
                "predecessorGap must mark only H24@2026-12-30T23:00:00Z as "
                "captured (v1 first pair)")
    summary = gap.get("summary") or {}
    for key, value in PREDECESSOR_GAP_SUMMARY.items():
        if summary.get(key) != value:
            errors.append(
                f"predecessorGap.summary.{key} must be {value!r}")
    declared = block.get("declaredMissedSlots")
    if not isinstance(declared, list):
        errors.append(
            "v2 coverageAccountancy.declaredMissedSlots must be a list")
    else:
        first_dt = pc.parse_utc(SUCCESSOR_FIRST_ELIGIBLE_SLOT_UTC)
        seen_declared: set[str] = set()
        for index, row in enumerate(declared):
            if not isinstance(row, dict):
                errors.append(
                    f"declaredMissedSlots[{index}] must be an object")
                continue
            origin_raw = (row.get("scheduledOriginUtc")
                          or row.get("originSlot"))
            if not origin_raw:
                errors.append(
                    f"declaredMissedSlots[{index}] missing originSlot/"
                    "scheduledOriginUtc")
                continue
            try:
                origin_dt = pc.parse_utc(origin_raw)
            except Exception:  # noqa: BLE001
                errors.append(
                    f"declaredMissedSlots[{index}] origin invalid")
                continue
            slot = row.get("originSlot") or f"H24@{pc.iso_utc(origin_dt)}"
            if slot in seen_declared:
                errors.append(f"declaredMissedSlots slot {slot!r} duplicated")
                continue
            seen_declared.add(slot)
            if origin_dt < first_dt:
                errors.append(
                    f"declaredMissedSlots slot {slot} precedes the v2 first "
                    "eligible slot; predecessor-gap slots belong under "
                    "predecessorGap, not declaredMissedSlots")
            cases = row.get("eligibleCases")
            if isinstance(cases, bool) or not isinstance(cases, int) or \
                    cases < 0:
                errors.append(
                    f"declaredMissedSlots slot {slot} requires a non-negative "
                    "integer eligibleCases")
            if not str(row.get("reason") or "").strip():
                errors.append(
                    f"declaredMissedSlots slot {slot} requires a reason")
    reconciliation = block.get("reconciliation") or {}
    if reconciliation.get("captureConditionalDenominatorsOnly") is not True:
        errors.append(
            "coverageAccountancy.reconciliation."
            "captureConditionalDenominatorsOnly must be true")
    for key in ("missedSlotsEnterCoverageDenominators",
                "missedSlotsEnterMatchedPairs", "missedSlotsEnterGates",
                "retroactivePublicationAllowed"):
        if reconciliation.get(key) is not False:
            errors.append(
                f"coverageAccountancy.reconciliation.{key} must be false")
    for key in ("formula", "noSilentDrop", "missingUniverseEvidence"):
        if not str(reconciliation.get(key) or "").strip():
            errors.append(
                f"coverageAccountancy.reconciliation.{key} must be present")
    reporting = block.get("reporting") or {}
    if reporting.get("scorecardPath") != "coverage.accountancy":
        errors.append(
            "coverageAccountancy.reporting.scorecardPath must be "
            "'coverage.accountancy'")
    if reporting.get("manifestCountsPath") != "counts.coverageAccountancy":
        errors.append(
            "coverageAccountancy.reporting.manifestCountsPath must be "
            "'counts.coverageAccountancy'")
    required_sections = reporting.get("requiredSections") or []
    for section in ("capturedSlots", "missedSlots", "predecessorGap",
                    "reconciliation"):
        if section not in required_sections:
            errors.append(
                f"coverageAccountancy.reporting.requiredSections missing "
                f"{section!r}")
    return errors


def _validate_successor_baseline_fallbacks(protocol) -> list[str]:
    errors: list[str] = []
    block = protocol.get("baselineComponentFallbacks")
    if not isinstance(block, dict):
        return ["v2 requires a top-level baselineComponentFallbacks object"]
    if block.get("schemaVersion") != \
            "prospective-baseline-component-fallbacks-1":
        errors.append(
            "baselineComponentFallbacks.schemaVersion must be "
            "'prospective-baseline-component-fallbacks-1'")
    if block.get("arm") != CONTROL_ARM:
        errors.append(
            f"baselineComponentFallbacks.arm must be {CONTROL_ARM!r}")
    policy = block.get("policy") or {}
    for flag in ("fallbackAllowed", "fallbackReleaseEligible",
                 "fallbackIsDeclaredForecast", "abstentionSeparate",
                 "fallbackRowCovered"):
        if policy.get(flag) is not True:
            errors.append(
                f"baselineComponentFallbacks.policy.{flag} must be true")
    for key in ("rule", "disclosure"):
        if not str(policy.get(key) or "").strip():
            errors.append(
                f"baselineComponentFallbacks.policy.{key} must be present")
    components = block.get("components") or {}
    for name in ("closing", "role", "matchup", "injury"):
        info = components.get(name)
        if not isinstance(info, dict):
            errors.append(
                f"baselineComponentFallbacks.components.{name} missing")
        elif not str(info.get("description") or "").strip():
            errors.append(
                f"baselineComponentFallbacks.components.{name}.description "
                "must be present")
    evidence = block.get("knownFirstPairEvidence") or {}
    expected_first = {
        "label": "historical_v1_first_pair_evidence_not_v2_live_counts",
        "originSlot": "H24@2026-12-30T23:00:00Z",
        "gameId": "0022600482",
        "caseCount": 48,
        "baselineFallbackCount": 47,
        "fallbackReasons": {"DISCIPLINE_PARTIALLY_VERIFIED": 47},
        "baselineAbstainedCount": 1,
        "abstainedReason": "abstained_no_personal_history",
        "componentApplied": {"closing": 42, "role": 47, "matchup": 48},
        "componentUnavailable": {"closing": 6, "role": 1, "matchup": 0},
        "candidateIssuedCount": 48,
        "gradeKey": "grade-d0dd6f6d3bf03bd3",
    }
    for key, value in expected_first.items():
        if evidence.get(key) != value:
            errors.append(
                f"baselineComponentFallbacks.knownFirstPairEvidence.{key} "
                f"must be {value!r}")
    scratch = block.get("scratchEvidence") or {}
    expected_scratch = {
        "label": "historical_scratch_capture_evidence_not_protocol_eligible",
        "originSlot": "H24@2026-12-31T22:00:00Z",
        "gameId": "0022600486",
        "caseCount": 44,
        "baselineFallbackCount": 43,
        "fallbackReasons": {
            "DISCIPLINE_PARTIALLY_VERIFIED": 42,
            "GAME_TOTALS_FALLBACK": 1,
        },
        "baselineAbstainedCount": 1,
        "componentApplied": {"closing": 35, "role": None, "matchup": None},
        "componentUnavailable": {"closing": 9, "role": None,
                                 "matchup": None},
    }
    for key, value in expected_scratch.items():
        if scratch.get(key) != value:
            errors.append(
                f"baselineComponentFallbacks.scratchEvidence.{key} must be "
                f"{value!r}")
    live = block.get("successorLiveCounts") or {}
    if live.get("status") != "pending_data_restore":
        errors.append(
            "baselineComponentFallbacks.successorLiveCounts.status must be "
            "'pending_data_restore' until a live v2 store is captured")
    if not str(live.get("note") or "").strip():
        errors.append(
            "baselineComponentFallbacks.successorLiveCounts.note must be "
            "present")
    return errors


def _validate_successor_blocks(protocol) -> list[str]:
    errors: list[str] = []
    errors.extend(_validate_successor_fit_cutoff(protocol))
    errors.extend(_validate_successor_store(protocol))
    errors.extend(_validate_successor_coverage_accountancy(protocol))
    errors.extend(_validate_successor_baseline_fallbacks(protocol))
    return errors


def _validate_frozen_envelope(protocol, *, version=None) -> list[str]:
    errors: list[str] = []
    header = protocol.get("protocol") or {}
    frozen_at = header.get("frozenAtUtc")
    artifacts = protocol.get("artifacts") or {}
    freeze = protocol.get("freeze") or {}
    if not _is_utc(frozen_at):
        return ["frozenAtUtc invalid"]
    frozen_dt = pc.parse_utc(frozen_at)
    if version is None:
        version = header.get("version")
    successor = version == SUCCESSOR_PROTOCOL_VERSION
    first_slot = pc.parse_utc(protocol.get("firstEligibleSlotUtc")
                              or FIRST_ELIGIBLE_SLOT_UTC)
    source_hashes = artifacts.get("sourceHashes") or {}
    if not source_hashes:
        errors.append("artifacts.sourceHashes must be non-empty")
    for name, digest in source_hashes.items():
        if not isinstance(digest, str) or len(digest) != 64:
            errors.append(f"artifacts.sourceHashes[{name!r}] must be 64-hex")
    if successor:
        for required_source in ("model/pretip_grade.py",
                                "model/prospective_protocol.py",
                                "model/pretip_capture.py"):
            if required_source not in source_hashes:
                errors.append(
                    f"v2 artifacts.sourceHashes must pin {required_source!r}")
    for required in ("protocol", "sourceHashes", "contractHashes",
                     "fixtureHashes"):
        if required not in artifacts:
            errors.append(f"artifacts.{required} missing")
    protocol_block = artifacts.get("protocol") or {}
    if isinstance(protocol_block, dict):
        if protocol_block.get("id") != header.get("id") or \
                protocol_block.get("version") != header.get("version"):
            errors.append("artifacts.protocol id/version must match the "
                          "protocol header")
        if protocol_block.get("rulesSha256") != protocol.get("rulesSha256"):
            errors.append("artifacts.protocol.rulesSha256 must match "
                          "rulesSha256")
    if not _is_utc(freeze.get("dryRunUtc")):
        errors.append("freeze.dryRunUtc must be canonical UTC")
    if freeze.get("firstEligibleSlotUtc") != protocol.get(
            "firstEligibleSlotUtc"):
        errors.append("freeze.firstEligibleSlotUtc must match the protocol's "
                      "firstEligibleSlotUtc")
    if successor and not frozen_dt < first_slot:
        errors.append(
            "successor protocol must be frozen strictly before its declared "
            "first eligible slot")
    dry_run = freeze.get("dryRun") or {}
    if dry_run.get("rulesSha256") != protocol.get("rulesSha256"):
        errors.append("freeze.dryRun.rulesSha256 must match rulesSha256")
    for field in ("command", "scorecardSha256", "testResult",
                  "fixtureStoreSha256"):
        if not dry_run.get(field):
            errors.append(f"freeze.dryRun.{field} must be present")
    first_publication = freeze.get("firstEligiblePublicationUtc")
    if first_publication is not None:
        if not _is_utc(first_publication):
            errors.append("freeze.firstEligiblePublicationUtc invalid")
        elif not frozen_dt < pc.parse_utc(first_publication):
            errors.append("protocol must be frozen before the first eligible "
                          "publication")
    else:
        capture_state = freeze.get("captureStoreAtFreeze")
        if not isinstance(capture_state, dict):
            if frozen_dt > first_slot:
                errors.append(
                    "protocol frozen after the first eligible slot without "
                    "capture-store evidence that no eligible publication "
                    "preceded the freeze")
        elif capture_state.get("present") and int(
                capture_state.get("h24RecordCount") or 0) > 0:
            earliest = capture_state.get("earliestH24IssueUtc")
            if not earliest or not _is_utc(earliest):
                errors.append("freeze records H24 capture records without an "
                              "earliest publication time")
            elif not frozen_dt < pc.parse_utc(earliest):
                errors.append("protocol must be frozen before the first "
                              "eligible publication")
        elif capture_state.get("present") and int(
                capture_state.get("h24RecordCount") or 0) == 0:
            # Store existed at freeze time with no H24 publication: valid.
            pass
        elif not capture_state.get("present"):
            # No capture store / no eligible publication existed at freeze
            # time; the first eligible publication will follow the freeze.
            pass
        elif frozen_dt > first_slot:
            errors.append(
                "protocol frozen after the first eligible slot with no "
                "capture-store evidence that no eligible publication "
                "preceded the freeze")
    return errors


# ---------------------------------------------------------------------------
# Load / freeze
# ---------------------------------------------------------------------------


def load_protocol(path=None) -> dict:
    path = Path(path or DEFAULT_PROTOCOL_PATH / "protocol.json")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    errors = validate_protocol(protocol)
    if errors:
        raise ValueError("invalid protocol: " + "; ".join(errors))
    return protocol


def freeze_protocol(protocol, *, dry_run, source_hashes, contract_hashes,
                    fixture_hashes, first_eligible_publication_utc=None,
                    now=None, conditional_hashes=None) -> dict:
    """Return the frozen protocol after validating the dry-run evidence.

    ``protocol`` must be the draft produced by :func:`build_protocol`.
    ``dry_run`` records the dry-run verification: ``rulesSha256``,
    ``command``, ``scorecardSha256``, ``testResult``, ``fixtureStoreSha256``
    and optional extra evidence.  ``first_eligible_publication_utc`` is the
    earliest eligible H24 publication found in the capture store at freeze
    time (``None`` when no eligible publication exists yet).
    """
    if not isinstance(protocol, dict):
        raise TypeError("protocol must be a dict")
    draft = copy.deepcopy(protocol)
    if (draft.get("protocol") or {}).get("status") != "draft":
        raise ValueError("only a draft protocol can be frozen")
    draft_errors = validate_protocol(draft)
    if draft_errors:
        raise ValueError("invalid draft protocol: " + "; ".join(draft_errors))
    if not isinstance(dry_run, dict):
        raise ValueError("dry_run evidence is required before freeze")
    for field in ("command", "scorecardSha256", "testResult",
                  "fixtureStoreSha256"):
        if not dry_run.get(field):
            raise ValueError(f"dry_run.{field} is required before freeze")
    if dry_run.get("rulesSha256") != draft.get("rulesSha256"):
        raise ValueError(
            "dry-run rulesSha256 does not match the protocol rules; rerun the "
            "dry-run grade before freezing")
    now_dt = pc.parse_utc(now or pc.utc_now())
    first_slot = pc.parse_utc(draft.get("firstEligibleSlotUtc")
                              or FIRST_ELIGIBLE_SLOT_UTC)
    version = (draft.get("protocol") or {}).get("version")
    if version == SUCCESSOR_PROTOCOL_VERSION and not now_dt < first_slot:
        raise ValueError(
            "cannot freeze successor protocol: freeze time "
            f"{pc.iso_utc(now_dt)} must be strictly before the declared first "
            f"eligible slot {pc.iso_utc(first_slot)}; bump firstEligibleSlotUtc "
            "to a later capturable slot before freezing")
    if first_eligible_publication_utc is not None:
        first_pub_dt = pc.parse_utc(first_eligible_publication_utc)
        if not now_dt < first_pub_dt:
            raise ValueError(
                "cannot freeze: an eligible H24 publication at "
                f"{pc.iso_utc(first_pub_dt)} predates the freeze time")
    else:
        # No eligible publication found in the capture store at freeze time.
        # Require explicit capture-store evidence for the freeze record; the
        # frozen validator re-checks that no eligible publication preceded
        # the freeze.
        capture_state = dry_run.get("captureStoreAtFreeze")
        if not isinstance(capture_state, dict):
            raise ValueError(
                "freeze requires captureStoreAtFreeze evidence (present=false "
                "or h24RecordCount=0) when no eligible publication exists")
        if capture_state.get("present") and int(
                capture_state.get("h24RecordCount") or 0) > 0:
            earliest = capture_state.get("earliestH24IssueUtc")
            if not earliest or not now_dt < pc.parse_utc(earliest):
                raise ValueError(
                    "cannot freeze: H24 capture records at "
                    f"{earliest!r} precede the freeze time")
    for label, block in (("source_hashes", source_hashes),
                         ("contract_hashes", contract_hashes),
                         ("fixture_hashes", fixture_hashes)):
        if not isinstance(block, dict) or not block:
            raise ValueError(f"{label} must be a non-empty object")
        for key, value in block.items():
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError(f"{label}[{key!r}] must be a 64-hex sha256")
    frozen = copy.deepcopy(draft)
    frozen_at = pc.iso_utc(now_dt)
    frozen["protocol"]["status"] = "frozen"
    frozen["protocol"]["frozenAtUtc"] = frozen_at
    frozen_header = frozen["protocol"]
    frozen["artifacts"] = {
        "protocol": {
            "id": frozen_header["id"],
            "version": frozen_header["version"],
            "part": frozen_header.get("part"),
            "name": frozen_header.get("name"),
            "rulesSha256": frozen["rulesSha256"],
            "sourceFile": "implementation/prospective-2027/protocol/"
                          "protocol.json",
        },
        "sourceHashes": dict(sorted(source_hashes.items())),
        "contractHashes": dict(sorted(contract_hashes.items())),
        "fixtureHashes": dict(sorted(fixture_hashes.items())),
    }
    if conditional_hashes:
        frozen["artifacts"]["conditionalHashes"] = dict(
            sorted(conditional_hashes.items()))
    frozen["freeze"] = {
        "frozenAtUtc": frozen_at,
        "firstEligibleSlotUtc": frozen.get("firstEligibleSlotUtc")
        or FIRST_ELIGIBLE_SLOT_UTC,
        "firstEligiblePublicationUtc": (
            pc.iso_utc(first_eligible_publication_utc)
            if first_eligible_publication_utc is not None else None),
        "dryRunUtc": now_dt and pc.iso_utc(dry_run.get("runAtUtc") or now_dt),
        "dryRun": copy.deepcopy(dry_run),
        "captureStoreAtFreeze": copy.deepcopy(
            dry_run.get("captureStoreAtFreeze")),
    }
    frozen["rulesSha256"] = rules_sha256(frozen)
    errors = validate_protocol(frozen)
    if errors:
        raise ValueError("frozen protocol failed validation: "
                         + "; ".join(errors))
    return frozen


def write_protocol(protocol, directory=None, *, write_manifest=True) -> dict:
    """Atomically write ``protocol.json``, ``protocol.sha256`` and manifest."""
    errors = validate_protocol(protocol)
    if errors:
        raise ValueError("invalid protocol: " + "; ".join(errors))
    directory = Path(directory or DEFAULT_PROTOCOL_PATH)
    directory.mkdir(parents=True, exist_ok=True)
    payload = protocol_file_bytes(protocol)
    digest = hashlib.sha256(payload).hexdigest()
    targets = {
        directory / "protocol.json": payload,
        directory / "protocol.sha256": f"{digest}  protocol.json\n".encode(),
    }
    for path, data in targets.items():
        handle, temp_name = tempfile.mkstemp(
            dir=str(directory), prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(handle, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, path)
        except BaseException:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise
    result = {"protocolPath": str(directory / "protocol.json"),
              "protocolSha256": digest,
              "protocolFileBytes": len(payload)}
    if write_manifest:
        header = protocol["protocol"]
        manifest = {
            "schemaVersion": "prospective-protocol-manifest-1",
            "protocol": {
                "id": header["id"],
                "version": header["version"],
                "part": header.get("part"),
                "name": header.get("name"),
                "status": header["status"],
                "frozenAtUtc": header.get("frozenAtUtc"),
            },
            "protocolFile": "protocol.json",
            "protocolSha256": digest,
            "protocolFileBytes": len(payload),
            "rulesSha256": protocol["rulesSha256"],
            "firstEligibleSlotUtc": protocol.get("firstEligibleSlotUtc"),
            "artifacts": copy.deepcopy(protocol.get("artifacts")),
            "freeze": copy.deepcopy(protocol.get("freeze")),
            "writtenAtUtc": pc.utc_now(),
        }
        if header.get("version") == SUCCESSOR_PROTOCOL_VERSION:
            manifest["storeVersion"] = (protocol.get("store") or {}).get(
                "storeVersion")
            manifest["captureRoot"] = (protocol.get("store") or {}).get(
                "captureRoot")
            manifest["fitCutoffPolicy"] = copy.deepcopy(
                protocol.get("fitCutoffPolicy"))
            manifest["baselineComponentFallbacks"] = {
                "policy": copy.deepcopy(
                    (protocol.get("baselineComponentFallbacks") or {}).get(
                        "policy")),
                "knownFirstPairEvidence": copy.deepcopy(
                    (protocol.get("baselineComponentFallbacks") or {}).get(
                        "knownFirstPairEvidence")),
                "successorLiveCounts": copy.deepcopy(
                    (protocol.get("baselineComponentFallbacks") or {}).get(
                        "successorLiveCounts")),
            }
            manifest["coverageAccountancy"] = {
                "basis": (protocol.get("coverageAccountancy") or {}).get(
                    "basis"),
                "studyWindow": copy.deepcopy(
                    (protocol.get("coverageAccountancy") or {}).get(
                        "studyWindow")),
                "predecessorGapSummary": copy.deepcopy(
                    ((protocol.get("coverageAccountancy") or {}).get(
                        "predecessorGap") or {}).get("summary")),
                "declaredMissedSlots": copy.deepcopy(
                    (protocol.get("coverageAccountancy") or {}).get(
                        "declaredMissedSlots")),
            }
        manifest_payload = protocol_file_bytes(manifest)
        manifest_digest = hashlib.sha256(manifest_payload).hexdigest()
        manifest_path = directory / "manifest.json"
        handle, temp_name = tempfile.mkstemp(
            dir=str(directory), prefix=".manifest.", suffix=".tmp")
        with os.fdopen(handle, "wb") as stream:
            stream.write(manifest_payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, manifest_path)
        for path, data in (
            (directory / "manifest.sha256",
             f"{manifest_digest}  manifest.json\n".encode()),
        ):
            handle, temp_name = tempfile.mkstemp(
                dir=str(directory), prefix=f".{path.name}.", suffix=".tmp")
            with os.fdopen(handle, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, path)
        result["manifestPath"] = str(manifest_path)
        result["manifestSha256"] = manifest_digest
    return result


def protocol_identity(protocol, protocol_sha256=None) -> dict:
    """Compact identity block embedded by capture manifests and records."""
    header = protocol["protocol"]
    identity = {
        "id": header["id"],
        "version": header["version"],
        "part": header["part"],
        "status": header["status"],
        "frozenAtUtc": header.get("frozenAtUtc"),
        "rulesSha256": protocol["rulesSha256"],
    }
    if protocol_sha256 is not None:
        identity["sha256"] = protocol_sha256
    return identity


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Prospective protocol builder/validator (Part I.4)")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="write a draft protocol")
    build.add_argument("--out", default=str(DEFAULT_PROTOCOL_PATH))
    build.add_argument("--version", type=int, default=PROTOCOL_VERSION,
                       choices=list(SUPPORTED_PROTOCOL_VERSIONS),
                       help="protocol version (1 = original v1, 2 = successor)")
    build.add_argument("--file", default=None,
                       help="write canonical draft bytes to this file (and "
                            "a matching .sha256 sidecar) instead of a "
                            "directory")
    build.add_argument("--stdout", action="store_true")
    validate = sub.add_parser("validate", help="validate a protocol file")
    validate.add_argument("--protocol", default=str(
        DEFAULT_PROTOCOL_PATH / "protocol.json"))
    sub.add_parser("show", help="print protocol identity and rules hash")
    args = parser.parse_args(argv)
    if args.command == "build":
        protocol = build_protocol(version=args.version)
        if args.stdout:
            print(protocol_file_bytes(protocol).decode("utf-8"), end="")
            return 0
        if args.file:
            target = Path(args.file)
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = protocol_file_bytes(protocol)
            digest = hashlib.sha256(payload).hexdigest()
            target.write_bytes(payload)
            sidecar = Path(str(target) + ".sha256")
            sidecar.write_text(f"{digest}  {target.name}\n", encoding="utf-8")
            print(json.dumps({
                "protocol": protocol["protocol"],
                "file": str(target),
                "sha256": digest,
                "sidecar": str(sidecar),
                "rulesSha256": protocol["rulesSha256"],
                "firstEligibleSlotUtc": protocol.get("firstEligibleSlotUtc"),
                "protocolFileBytes": len(payload),
            }, indent=2, sort_keys=True))
            return 0
        result = write_protocol(protocol, args.out)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if args.command == "validate":
        protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
        errors = validate_protocol(protocol)
        print(json.dumps({
            "protocol": args.protocol,
            "sha256": sha256_file(args.protocol),
            "protocolVersion": (protocol.get("protocol") or {}).get("version"),
            "status": (protocol.get("protocol") or {}).get("status"),
            "firstEligibleSlotUtc": protocol.get("firstEligibleSlotUtc"),
            "rulesSha256": protocol.get("rulesSha256"),
            "valid": not errors,
            "errors": errors,
        }, indent=2, sort_keys=True))
        return 0 if not errors else 1
    if args.command == "show":
        protocol = load_protocol()
        path = DEFAULT_PROTOCOL_PATH / "protocol.json"
        payload = {
            "identity": protocol_identity(
                protocol, sha256_file(path) if path.exists() else None),
            "firstEligibleSlotUtc": protocol.get("firstEligibleSlotUtc"),
            "dryRun": (protocol.get("freeze") or {}).get("dryRun"),
        }
        if (protocol.get("protocol") or {}).get("version") == \
                SUCCESSOR_PROTOCOL_VERSION:
            payload["store"] = copy.deepcopy(protocol.get("store"))
            payload["fitCutoffPolicy"] = copy.deepcopy(
                protocol.get("fitCutoffPolicy"))
            payload["coverageAccountancy"] = {
                "basis": (protocol.get("coverageAccountancy") or {}).get(
                    "basis"),
                "studyWindow": copy.deepcopy(
                    (protocol.get("coverageAccountancy") or {}).get(
                        "studyWindow")),
                "predecessorGapSummary": copy.deepcopy(
                    ((protocol.get("coverageAccountancy") or {}).get(
                        "predecessorGap") or {}).get("summary")),
                "declaredMissedSlots": copy.deepcopy(
                    (protocol.get("coverageAccountancy") or {}).get(
                        "declaredMissedSlots")),
            }
            payload["baselineComponentFallbacks"] = {
                "policy": copy.deepcopy(
                    (protocol.get("baselineComponentFallbacks") or {}).get(
                        "policy")),
                "knownFirstPairEvidence": copy.deepcopy(
                    (protocol.get("baselineComponentFallbacks") or {}).get(
                        "knownFirstPairEvidence")),
                "successorLiveCounts": copy.deepcopy(
                    (protocol.get("baselineComponentFallbacks") or {}).get(
                        "successorLiveCounts")),
            }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
