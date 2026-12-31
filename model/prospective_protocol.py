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
PROTOCOL_PART = "I.4"
PROTOCOL_NAME = (
    "Prospective workload comparison: released_baseline vs recent_workload "
    "(H24 primary)"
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
STOP_DATE = "2027-04-11"
STOP_DATE_RULE = (
    "include targetDate <= stopDate; 2027-04-11 is the last NBA regular-season "
    "game date in schedule revision sched-2026-310cc487147829e0"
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


def build_protocol(*, status="draft", frozen_at_utc=None, artifacts=None,
                   freeze=None) -> dict:
    """Return the protocol document (draft by default)."""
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
    if header.get("version") != PROTOCOL_VERSION:
        errors.append(f"protocol.version must be {PROTOCOL_VERSION}")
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
    if protocol.get("firstEligibleSlotUtc") != FIRST_ELIGIBLE_SLOT_UTC:
        errors.append(
            f"firstEligibleSlotUtc must be {FIRST_ELIGIBLE_SLOT_UTC!r}")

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

    # Frozen envelope.
    if status == "frozen":
        errors.extend(_validate_frozen_envelope(protocol))
    return errors


def _validate_frozen_envelope(protocol) -> list[str]:
    errors: list[str] = []
    header = protocol.get("protocol") or {}
    frozen_at = header.get("frozenAtUtc")
    artifacts = protocol.get("artifacts") or {}
    freeze = protocol.get("freeze") or {}
    if not _is_utc(frozen_at):
        return ["frozenAtUtc invalid"]
    frozen_dt = pc.parse_utc(frozen_at)
    first_slot = pc.parse_utc(protocol.get("firstEligibleSlotUtc")
                              or FIRST_ELIGIBLE_SLOT_UTC)
    source_hashes = artifacts.get("sourceHashes") or {}
    if not source_hashes:
        errors.append("artifacts.sourceHashes must be non-empty")
    for name, digest in source_hashes.items():
        if not isinstance(digest, str) or len(digest) != 64:
            errors.append(f"artifacts.sourceHashes[{name!r}] must be 64-hex")
    for required in ("protocol", "sourceHashes", "contractHashes",
                     "fixtureHashes"):
        if required not in artifacts:
            errors.append(f"artifacts.{required} missing")
    if not _is_utc(freeze.get("dryRunUtc")):
        errors.append("freeze.dryRunUtc must be canonical UTC")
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
    frozen["artifacts"] = {
        "protocol": {
            "id": PROTOCOL_ID,
            "version": PROTOCOL_VERSION,
            "part": PROTOCOL_PART,
            "name": PROTOCOL_NAME,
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
        "firstEligibleSlotUtc": FIRST_ELIGIBLE_SLOT_UTC,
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
        manifest = {
            "schemaVersion": "prospective-protocol-manifest-1",
            "protocol": {
                "id": PROTOCOL_ID,
                "version": PROTOCOL_VERSION,
                "part": PROTOCOL_PART,
                "status": protocol["protocol"]["status"],
                "frozenAtUtc": protocol["protocol"].get("frozenAtUtc"),
            },
            "protocolFile": "protocol.json",
            "protocolSha256": digest,
            "protocolFileBytes": len(payload),
            "rulesSha256": protocol["rulesSha256"],
            "artifacts": copy.deepcopy(protocol.get("artifacts")),
            "freeze": copy.deepcopy(protocol.get("freeze")),
            "writtenAtUtc": pc.utc_now(),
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
    build.add_argument("--stdout", action="store_true")
    validate = sub.add_parser("validate", help="validate a protocol file")
    validate.add_argument("--protocol", default=str(
        DEFAULT_PROTOCOL_PATH / "protocol.json"))
    sub.add_parser("show", help="print protocol identity and rules hash")
    args = parser.parse_args(argv)
    if args.command == "build":
        protocol = build_protocol()
        if args.stdout:
            print(protocol_file_bytes(protocol).decode("utf-8"), end="")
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
            "status": (protocol.get("protocol") or {}).get("status"),
            "rulesSha256": protocol.get("rulesSha256"),
            "valid": not errors,
            "errors": errors,
        }, indent=2, sort_keys=True))
        return 0 if not errors else 1
    if args.command == "show":
        protocol = load_protocol()
        path = DEFAULT_PROTOCOL_PATH / "protocol.json"
        print(json.dumps({
            "identity": protocol_identity(
                protocol, sha256_file(path) if path.exists() else None),
            "dryRun": (protocol.get("freeze") or {}).get("dryRun"),
        }, indent=2, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
