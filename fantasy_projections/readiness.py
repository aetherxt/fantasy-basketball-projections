"""Part I replay and prospective-readiness adapters (A11c).

This module is an additive, read-only readiness layer over the existing Part I
implementation.  It answers three separate questions without fitting models,
activating candidates, refreshing forecasts, changing defaults or writing to
the inspected database:

* which real evidence exists in a restored store for each pending Part I item;
* which shared corrective contracts are integrated in the running codebase
  (A01a PIT cutoff, A02a periods/closing, A03b comparator provider, A11a
  calendar/timing, A11b advanced/report coverage, A13a revisions, A14 report
  editions, A17a result evidence, A18a decision evidence, A19a game-set
  coverage), and how each adapter consumes them;
* which missing external evidence blocks each item's next eligible validation.

Fixture/engineering verification and genuine real evidence are deliberately
kept separate: every item reports ``engineeringVerified`` (fixture tests),
``realEvidenceReady``, ``evidenceKind``, ``evidenceBlockers`` and
``integrationBlockers``.  Synthetic test fixtures are never counted as real
evidence and retrospective replay blocks are never labelled untouched.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import json
import math
import sqlite3
import sys
import zlib
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

SCHEMA_VERSION = "part-i-readiness-1"
REPORT_VERSION = "a11c-part-i-readiness-report-1"
CONTRACT_VERSION = "a11c-readiness-contract-1"
FIXTURE_VERSION = "a11c-readiness-fixture-1"
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "a11c"

STATUS_READY = "READY_REAL_EVIDENCE"
STATUS_PARTIAL = "PARTIAL_REAL_EVIDENCE"
STATUS_ENGINEERING = "ENGINEERING_VERIFIED_EVIDENCE_PENDING"
STATUS_BLOCKED_SOURCE = "BLOCKED_MISSING_SOURCE_EVIDENCE"
STATUS_BLOCKED_CONTRACT = "BLOCKED_MISSING_CONTRACT"

# Predeclared Part I requirements mirrored from the immutable implementations.
FORM_HOLDOUT = ("2026-12-16", "2026-12-31")
FORM_REQUIREMENTS = {
    "holdoutWindow": list(FORM_HOLDOUT),
    "minGameCases": 200,
    "minDistinctGamePlayers": 30,
    "minGameBlocks": 2,
    "minGameCasesPerBlock": 40,
    "minBlocksWithAtLeast40Cases": 2,
    "minUpdatedCases": 50,
    "minUpdatedPlayers": 10,
    "minUpdatedBlocks": 2,
    "minWeeklyCases": 100,
    "minWeeklyPlayers": 30,
    "minWeeklyBlocks": 2,
    "minSingleGameCases": 25,
    "prospectiveWeeklyEvents": 100,
    "prospectiveDistinctPlayers": 30,
    "prospectiveIndependentWeeks": 2,
    "prospectiveSingleGameGraded": 25,
    "forecastDraws": 200,
    "scenarioDraws": 200,
    "intervalDraws": 250,
    "weeklyPathDraws": 5000,
    "bootstrapResamples": 2000,
    "bootstrapSeed": 20261219,
    "strictRule": "FPTS > scoreToBeat; ties lose",
}
ABSENCE_REQUIREMENTS = {
    "version": "pooled-absence-pregame-2",
    "archiveSeason": 2027,
    "holdoutBlock": ["2026-12-01", "2026-12-15"],
    "drawsPerForecast": 96,
    "minHoldoutTeamGamesForGate": 30,
    "gateSubset": "holdout verified-DNP confirmed high-usage absence team-games (any high-usage absence, five final starters)",
    "originRule": "scheduled tipoff - 3 hours; report rows report_time <= origin only",
    "requiredHandoffs": [
        "A14 report-edition snapshots with published/observed timestamps",
        "production-equivalent forecast artifact injection (baseline_forecast hook)",
        ">=30 verified holdout team-games",
    ],
}
LEAD_REQUIREMENTS = {
    "minHoldoutCases": 150,
    "minHoldoutBucketCases": 40,
    "buckets": ["nearTip", "twoToFourDays", "fivePlusDays"],
    "minHoldoutWeekBlocks": 4,
    "minHoldoutDateBlocks": 6,
    "minVerifiedTimingCoverage": 0.80,
    "minBucketVerifiedCases": 30,
    "minBucketEvidence": 40,
    "minBucketBlocks": 4,
    "productionCandidateActivated": False,
    "pooledBaselineActive": True,
}
THRESHOLD_REQUIREMENTS = {
    "operator": ">=",
    "fptsThresholds": [20.0, 22.0, 25.0, 30.0],
    "minutesThresholds": [25.0, 30.0],
    "minimumReliableSample": 30,
    "savedForecastMinutesDrawsRequired": True,
    "separateFromStrictLockIn": "attainment FPTS/minutes >= threshold; Lock-In FPTS > scoreToBeat",
}
SCORECARD_REQUIREMENTS = {
    "proposedLiveRetentionDays": 14,
    "pruningDefault": "off",
    "expiryRequiresExplicitOptIn": True,
    "correctionAuditAppendOnly": True,
    "thresholdReconstructionFromCompactEvidence": True,
}
TASK11_REQUIREMENTS = {
    "defaultFeatureVersion": "advanced-box-pbp-1",
    "explanatoryFeatureVersion": "advanced-pbpstats-cache-1",
    "defaultForecastAffected": False,
    "trackingFields": "unavailable_from_provider",
    "rawPbpPolicy": "temporary_only",
}
TASK12_REQUIREMENTS = {
    "closingFeatureVersion": "closing-features-3",
    "closingModelVersion": "closing-scenario-2",
    "periodFeatureVersion": "quarter-period-1",
    "defaultModelChangedByReplay": False,
}
DECISION_REQUIREMENTS = {
    "authoritativeSources": [
        "sleeper_verified", "sleeper_matchup_calendar", "sleeper_official_export",
        "sleeper_api_archive", "nba_official_record", "nba_official_schedule",
        "nba_official_final",
    ],
    "authoritativeProspectiveGate": "authoritativeProspectiveEligible == true and not synthetic/fixture",
    "selfReportedLabelOnly": True,
    "fixtureExcluded": True,
    "selectionRule": "earliest_non_excluded_claimed_decision_at_then_actual_recorded_at_then_decision_id",
    "formProspectiveSample": {
        "matchedWeeklyEvents": 100,
        "distinctPlayers": 30,
        "independentWeeks": 2,
        "singleGameGraded": 25,
    },
}

CONTRACT_SPECS = {
    "A01a": {
        "title": "UTC point-in-time cutoff, availability and artifact primitives",
        "module": "replay_origin",
        "versionAttr": "CUTOFF_CONTRACT_VERSION",
        "version": "pit-cutoff-1",
        "required": [
            "validate_information_cutoff", "validate_artifact_cutoffs",
            "normalize_input_provenance", "resolve_cutoff",
        ],
        "requiredFor": ["task1Form", "task6AbsencePilot", "task7JointSimulator",
                        "task14LeadTimeCalibration", "prospectiveDecisionEvidence"],
    },
    "A02a": {
        "title": "Quarter/period evidence, closing a reconciliation seam",
        "module": "periods",
        "versionAttr": "PERIOD_FEATURE_VERSION",
        "version": "quarter-period-1",
        "required": ["period_coverage_summary", "period_audit", "merge_archive_row"],
        "requiredFor": ["task7JointSimulator", "task12Closing"],
    },
    "A03b": {
        "title": "Released comparator provider API and export helpers",
        "module": "replay_origin",
        "version": None,
        "required": [
            "ReleasedProductionComparatorProvider",
            "FixtureReleasedComparatorProvider",
            "validate_provider_interface",
            "build_comparator_views",
        ],
        "requiredFor": ["replayReadiness.releasedComparator"],
    },
    "A11a": {
        "title": "Sleeper calendar and verified timing sources",
        "module": "schedule",
        "version": None,
        "required": [
            "BKA_WEEK_SPAN_SOURCE", "boundary_assignment_source",
            "bka_league_week_boundary_payload",
        ],
        "requiredFor": ["task7JointSimulator", "task14LeadTimeCalibration"],
    },
    "A11b": {
        "title": "PBP Stats explanatory features and report-edition coverage adapter",
        "module": "source_coverage",
        "version": None,
        "required": [
            "build_coverage_manifest", "import_pbpstats_cache",
            "store_report_edition",
        ],
        "requiredFor": ["task11Advanced", "task6AbsencePilot"],
    },
    "A13a": {
        "title": "Durable appearance/team revision store and as-of resolver",
        "module": "revision_store",
        "versionAttr": "CONTRACT_VERSION",
        "version": "a13a-revision-store-1",
        "required": ["RevisionResolver", "resolve_at", "revision_history"],
        "requiredFor": ["task7JointSimulator", "task14LeadTimeCalibration"],
    },
    "A14": {
        "title": "Injury-report edition history and as-of readers",
        "module": "injury_report_history",
        "versionAttr": "CONTRACT_VERSION",
        "version": "a14b-injury-report-history-1",
        "required": ["coverage_report", "status_as_of", "report_rows_as_of"],
        "requiredFor": ["task6AbsencePilot"],
    },
    "A17a": {
        "title": "Final result and scoring-evidence classifier",
        "module": "result_evidence",
        "versionAttr": "CLASSIFIER_VERSION",
        "version": "result-evidence-1",
        "required": ["classify_result", "map_source_status", "authoritative_grade"],
        "requiredFor": ["task1Form", "task4Scorecard", "task13Thresholds",
                        "prospectiveDecisionEvidence"],
    },
    "A18a": {
        "title": "Lock-In decision evidence shape and immutable revisions",
        "module": "lock_in",
        "versionAttr": "EVIDENCE_VERSION",
        "version": "lock-in-decision-evidence-3",
        "required": [
            "EVIDENCE_VERSION", "import_evidence_batch", "attach_evidence",
            "decision_selection_report", "PROSPECTIVE_ELIGIBILITY_VERSION",
        ],
        "requiredFor": ["prospectiveDecisionEvidence", "task1Form"],
    },
    "A19a": {
        "title": "Lock-In game-set coverage contract",
        "module": "game_sets",
        "versionAttr": "COVERAGE_SCHEMA_VERSION",
        "version": "lockin-game-set-coverage-1",
        "required": ["resolve_game_set", "coverage_from_odds", "coverage_from_entries"],
        "requiredFor": ["prospectiveDecisionEvidence", "replayReadiness.weeklyValidation"],
    },
}

KNOWN_TABLES = (
    "appearances", "appearance_revisions", "appearance_coverage", "team_games",
    "team_game_revisions", "snapshots", "form_states", "inputs",
    "closing_evidence", "player_advanced_features", "team_advanced_features",
    "opportunity_features", "role_events", "schedule_revisions",
    "matchup_week_boundaries", "scorecard_records", "scorecard_inputs",
    "scorecard_grade_audit", "scorecard_grid_evidence",
    "scorecard_distribution_evidence", "scorecard_thresholds",
    "lock_in_decisions", "lock_in_decision_results",
    "lock_in_decision_evidence", "lock_in_evidence_records",
    "injury_report_editions", "injury_report_edition_observations",
    "injury_report_player_statuses", "injury_report_clears",
    "source_revision_meta", "source_revision_conflicts",
    "source_revision_rejections", "source_revision_expirations",
    "publication_identity", "game_events", "raw_play_by_play",
)


# ---------------------------------------------------------------------------
# Time, hashing and SQLite helpers


def utc_now_text(value=None):
    if value is None:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    parsed = parse_timestamp(value, "now")
    return parsed.isoformat()


def parse_timestamp(value, label="timestamp"):
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"{label} is required")
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip()
        if len(text) == 10 and text[4] == "-" and text[7] == "-":
            parsed = datetime.combine(date.fromisoformat(text), time.min,
                                      tzinfo=timezone.utc)
        else:
            try:
                parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            except ValueError as error:
                raise ValueError(f"{label} must be an ISO timestamp: {value!r}") from error
    if parsed.tzinfo is None:
        raise ValueError(f"{label} needs an explicit timezone")
    return parsed.astimezone(timezone.utc)


def _local_resolve_cutoff(cutoff):
    """Conservative A01a-equivalent fallback used only when A01a is absent."""
    if isinstance(cutoff, str) and len(cutoff.strip()) == 10 and cutoff.strip()[4] == "-":
        day = date.fromisoformat(cutoff.strip())
        boundary = datetime.combine(day + timedelta(days=1), time.min,
                                    tzinfo=timezone.utc)
        return {
            "value": day.isoformat(), "dateOnly": True,
            "semantics": "date_only_inclusive_end_of_utc_day",
            "boundary": boundary.isoformat(),
            "latestIncludedDate": day.isoformat(),
        }
    instant = parse_timestamp(cutoff, "cutoff")
    return {
        "value": instant.isoformat(), "dateOnly": False,
        "semantics": "exact_timestamp_strictly_before_origin",
        "boundary": instant.isoformat(),
        "latestIncludedDate": instant.date().isoformat(),
    }


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    return value


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def connect_readonly(path):
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(str(resolved))
    uri = "file:" + quote(str(resolved)) + "?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True)
        connection.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        return connection
    except sqlite3.OperationalError:
        connection = sqlite3.connect(
            "file:" + quote(str(resolved)) + "?mode=ro&immutable=1", uri=True)
        return connection


def _database_path(db):
    try:
        for _seq, name, filename in db.execute("PRAGMA database_list"):
            if name == "main" and filename:
                return str(Path(filename).resolve())
    except sqlite3.Error:
        pass
    return None


def _table_exists(db, table):
    try:
        return bool(db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (str(table),)).fetchone())
    except sqlite3.Error:
        return False


def _table_columns(db, table):
    try:
        return [row[1] for row in db.execute(f'PRAGMA table_info("{table}")')]
    except sqlite3.Error:
        return []


def _table_count(db, table):
    if not _table_exists(db, table):
        return None
    try:
        return int(db.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
    except sqlite3.Error:
        return None


def _table_counts(db, tables=KNOWN_TABLES):
    return {table: _table_count(db, table) for table in tables}


def _unpack_body(value):
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return None
    raw = bytes(value)
    for decoder in (gzip.decompress, lambda item: zlib.decompress(item, -15)):
        try:
            return json.loads(decoder(raw))
        except Exception:
            continue
    try:
        return json.loads(raw)
    except Exception:
        return None


def _input_names(db):
    if not _table_exists(db, "inputs"):
        return []
    columns = _table_columns(db, "inputs")
    name_col = "name" if "name" in columns else ("key" if "key" in columns else None)
    if not name_col:
        return []
    try:
        return [str(row[0]) for row in db.execute(
            f'SELECT "{name_col}" FROM inputs ORDER BY 1')]
    except sqlite3.Error:
        return []


def _input_value(db, name):
    if not _table_exists(db, "inputs"):
        return None
    columns = _table_columns(db, "inputs")
    name_col = "name" if "name" in columns else ("key" if "key" in columns else None)
    body_col = "body" if "body" in columns else ("value" if "value" in columns else None)
    if not name_col or not body_col:
        return None
    try:
        row = db.execute(
            f'SELECT "{body_col}" FROM inputs WHERE "{name_col}"=?', (str(name),)
        ).fetchone()
    except sqlite3.Error:
        return None
    return _unpack_body(row[0]) if row else None


def _provider_attr(provider, name, default=None):
    if provider is None:
        return default
    if isinstance(provider, dict):
        return provider.get(name, default)
    return getattr(provider, name, default)


def _provider_callable(provider, name):
    value = _provider_attr(provider, name)
    return value if callable(value) else None


def _auto_provider(module_name):
    try:
        return importlib.import_module(f"fantasy_projections.{module_name}")
    except Exception:
        return None


def _resolve_provider(providers, key, module_name=None):
    if providers is not None and key in providers:
        return providers.get(key)
    spec = CONTRACT_SPECS.get(key) or {}
    return _auto_provider(module_name or spec.get("module"))


# ---------------------------------------------------------------------------
# Shared contract detection and fixture verification


def _contract_entry(key, db=None, providers=None):
    spec = CONTRACT_SPECS[key]
    module_name = spec["module"]
    explicit = providers is not None and key in providers
    provider = providers.get(key) if explicit else _auto_provider(module_name)
    present = provider is not None
    missing = []
    if present:
        for attr in spec["required"]:
            if _provider_attr(provider, attr) is None:
                missing.append(attr)
    available = bool(present and not missing)
    version_attr = spec.get("versionAttr")
    version = (_provider_attr(provider, version_attr)
               if present and version_attr else None)
    entry = {
        "contract": key,
        "title": spec["title"],
        "module": f"fantasy_projections.{module_name}",
        "integrated": available,
        "modulePresent": present,
        "detectedVersion": version,
        "expectedVersion": spec.get("version"),
        "requiredCapabilities": list(spec["required"]),
        "missingCapabilities": missing,
        "requiredFor": list(spec["requiredFor"]),
        "reason": None if available else (
            f"{key.upper().replace('A', 'A', 1)}_CONTRACT_NOT_INTEGRATED"),
    }
    if key == "A14" and db is not None and not available:
        payloads = [name for name in _input_names(db)
                    if name.startswith("source_coverage:a11b:report_edition:")]
        entry["storedReportEditionPayloads"] = len(payloads)
        if payloads:
            entry["reason"] = "A14_READER_NOT_INTEGRATED_STORED_PAYLOADS_ONLY"
    if key == "A11b" and db is not None and not available:
        names = _input_names(db)
        entry["storedAdvancedMetadataKeys"] = len(
            [n for n in names if n.startswith("advanced_features:")])
        entry["storedReportEditionPayloads"] = len(
            [n for n in names if n.startswith("source_coverage:a11b:report_edition:")])
    return entry


def verify_shared_fixtures(shared_dir):
    root = Path(shared_dir).resolve()
    result = {
        "sharedDir": str(root),
        "checked": False,
        "checksumFile": None,
        "entries": 0,
        "verified": 0,
        "missing": [],
        "mismatched": [],
        "packages": {},
    }
    if not root.exists():
        result["error"] = "SHARED_DIR_NOT_FOUND"
        return result
    checksum_path = root / "SHA256SUMS"
    if not checksum_path.exists():
        result["error"] = "SHARED_SHA256SUMS_NOT_FOUND"
        return result
    result["checksumFile"] = str(checksum_path)
    result["checked"] = True
    for line in checksum_path.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        expected, relative = parts[0], parts[1].strip().lstrip("*")
        path = root / relative
        result["entries"] += 1
        package = relative.split("/")[1] if relative.startswith("fixtures/") and "/" in relative[9:] else relative.split("/")[0]
        result["packages"].setdefault(package, {"files": 0, "verified": 0})
        result["packages"][package]["files"] += 1
        if not path.exists():
            result["missing"].append(relative)
            continue
        if _sha256_file(path) == expected:
            result["verified"] += 1
            result["packages"][package]["verified"] += 1
        else:
            result["mismatched"].append(relative)
    result["ok"] = not result["missing"] and not result["mismatched"]
    return result


def contract_matrix(db=None, *, shared_dir=None, providers=None):
    contracts = {
        key: _contract_entry(key, db=db, providers=providers)
        for key in CONTRACT_SPECS
    }
    matrix = {
        "contractVersion": CONTRACT_VERSION,
        "schemaVersion": SCHEMA_VERSION,
        "contracts": contracts,
        "integrated": [key for key, value in contracts.items() if value["integrated"]],
        "missing": [key for key, value in contracts.items() if not value["integrated"]],
    }
    if shared_dir is not None:
        matrix["sharedFixtures"] = verify_shared_fixtures(shared_dir)
    else:
        matrix["sharedFixtures"] = {
            "checked": False, "reason": "SHARED_DIR_NOT_SUPPLIED",
        }
    return matrix


# ---------------------------------------------------------------------------
# Shared contract consumers


def consume_pit_cutoff(cutoff, origin, *, target_date=None, provider=None):
    """Validate a fit cutoff against an origin using A01a when integrated."""
    if provider is None:
        provider = _auto_provider("replay_origin")
    validator = _provider_callable(provider, "validate_information_cutoff")
    integrated = validator is not None
    try:
        if integrated:
            resolved = None
            resolver = _provider_callable(provider, "resolve_cutoff")
            if resolver is not None:
                try:
                    resolved = resolver(cutoff)
                except Exception:
                    resolved = None
            value = validator(
                cutoff, origin=origin, target_date=target_date,
                context="readiness", label="cutoff")
            return {
                "available": True, "contract": "A01a", "integrated": True,
                "valid": True, "resolvedValue": value,
                "resolved": resolved, "error": None,
            }
        resolved = _local_resolve_cutoff(cutoff)
        origin_dt = parse_timestamp(origin, "origin")
        boundary = parse_timestamp(resolved["boundary"], "boundary")
        error = None
        if boundary >= origin_dt:
            error = (
                f"fit cutoff leakage: {resolved['value']} "
                f"({resolved['semantics']}, boundary {resolved['boundary']}) "
                f"is not strictly before origin {origin_dt.isoformat()}")
        elif target_date is not None:
            target_day = str(target_date)[:10]
            if resolved["latestIncludedDate"] >= target_day:
                error = (
                    f"fit cutoff leakage: {resolved['value']} is not strictly "
                    f"before targetDate {target_day}")
        return {
            "available": False, "contract": "A01a", "integrated": False,
            "fallback": "local_conservative_cutoff_check",
            "valid": error is None, "resolved": resolved,
            "error": error,
        }
    except ValueError as error:
        return {
            "available": True, "contract": "A01a", "integrated": integrated,
            "valid": False, "resolved": None, "error": str(error),
        }


def consume_result_evidence(record=None, *, scoring_weights=None,
                            source=None, provider=None):
    """Classify one record through the A17a classifier when integrated."""
    if provider is None:
        provider = _auto_provider("result_evidence")
    classifier = _provider_callable(provider, "classify_result")
    base = {
        "contract": "A17a",
        "classifierVersion": _provider_attr(provider, "CLASSIFIER_VERSION"),
        "integrated": classifier is not None,
    }
    if classifier is None:
        return {
            **base, "available": False,
            "reason": "A17A_RESULT_EVIDENCE_MODULE_NOT_INTEGRATED",
            "resultState": "unknown_contract_unavailable",
            "authoritative": False,
        }
    try:
        try:
            raw = classifier(record or {}, scoring_weights=scoring_weights,
                             source=source)
        except TypeError:
            raw = classifier(record or {})
    except Exception as error:
        return {
            **base, "available": True, "classified": False,
            "resultState": "corrupt_contradictory", "authoritative": False,
            "error": f"{type(error).__name__}: {error}", "reasons": [],
        }
    if not isinstance(raw, dict):
        return {
            **base, "available": True, "classified": False,
            "resultState": "corrupt_contradictory", "authoritative": False,
            "error": "classifier returned a non-mapping",
        }
    grade = None
    grade_fn = _provider_callable(provider, "authoritative_grade")
    if grade_fn is not None:
        try:
            grade = grade_fn(raw)
        except Exception:
            grade = None
    return {
        **base,
        "available": True,
        "classified": True,
        "resultState": raw.get("resultState"),
        "scoringStatus": raw.get("scoringStatus") or raw.get("scoringEvidenceState"),
        "gradeAvailability": raw.get("gradeAvailability"),
        "gradeStatus": raw.get("gradeStatus"),
        "authoritative": bool(
            raw.get("authoritativeGradeAvailable")
            and raw.get("gradeAvailability") == "authoritative"),
        "authoritativeEligible": bool(raw.get("authoritativeEligible")),
        "provisionalSummaryEligible": bool(raw.get("provisionalSummaryEligible")),
        "excludedNonappearance": bool(raw.get("excludedNonappearance")),
        "reasons": list(raw.get("reasons") or []),
        "authoritativeGrade": grade,
    }


def summarize_result_evidence(records, *, scoring_weights=None, provider=None):
    counts = Counter()
    reasons = Counter()
    authoritative = 0
    for record in records:
        result = consume_result_evidence(
            record, scoring_weights=scoring_weights, provider=provider)
        counts[result.get("resultState") or "unclassified"] += 1
        if result.get("authoritative"):
            authoritative += 1
        for reason in result.get("reasons") or []:
            reasons[str(reason)] += 1
    return {
        "records": len(records),
        "resultStateCounts": dict(sorted(counts.items())),
        "reasonCounts": dict(sorted(reasons.items())),
        "authoritativeCount": authoritative,
        "contractIntegrated": consume_result_evidence(
            None, provider=provider).get("integrated", False),
    }


def consume_decision_evidence(decision, *, provider=None):
    """Normalize A18a decision evidence fields from one decision mapping."""
    if provider is None:
        provider = _auto_provider("lock_in")
    integrated = _provider_callable(provider, "decision_selection_report") is not None
    decision = dict(decision or {})
    required = ("evidenceClass", "timingClass", "verificationStatus",
                "authoritativeVerified", "prospectiveEligible",
                "authoritativeProspectiveEligible", "prospectiveBlockers")
    present = [field for field in required if field in decision]
    evidence_class = decision.get("evidenceClass")
    verification = decision.get("verificationStatus")
    evidence_payload = decision.get("evidence")
    evidence_payload = evidence_payload if isinstance(evidence_payload, dict) else {}
    verification_payload = evidence_payload.get("verification")
    verification_payload = (
        verification_payload if isinstance(verification_payload, dict) else {})
    verification_method = (
        decision.get("evidenceVerificationMethod")
        or verification_payload.get("verificationMethod")
        or verification_payload.get("method"))
    source_identity = (
        decision.get("evidenceSourceIdentity")
        or verification_payload.get("sourceIdentity"))
    artifact_digest = (
        decision.get("evidenceArtifactDigest")
        or verification_payload.get("artifactDigest"))
    verification_blockers = list(
        decision.get("evidenceVerificationBlockers")
        or verification_payload.get("verificationBlockers")
        or [])
    excluded = bool(
        decision.get("excludedFromEvidence")
        or str(evidence_class or "").startswith("excluded_")
        or str(decision.get("caseKind") or "") in {"fixture", "scheduled_plan"}
        or bool((decision.get("detail") or {}).get("fixture"))
        or bool(decision.get("syntheticOnly")))
    explicit_verification_invalid = bool(
        verification_blockers
        or decision.get("independentSourceVerified") is False)
    return {
        "contract": "A18a",
        "version": _provider_attr(provider, "EVIDENCE_VERSION"),
        "integrated": integrated,
        "available": integrated,
        "reason": None if integrated else "A18A_DECISION_EVIDENCE_NOT_INTEGRATED",
        "decisionId": decision.get("decisionId") or decision.get("decision_id"),
        "hasEvidenceFields": len(present) == len(required),
        "missingEvidenceFields": [field for field in required if field not in decision],
        "evidenceClass": evidence_class,
        "timingClass": decision.get("timingClass"),
        "verificationStatus": verification,
        "authoritativeVerified": bool(decision.get("authoritativeVerified")),
        "independentSourceVerified": decision.get("independentSourceVerified"),
        "evidenceVerificationContractVersion": (
            decision.get("evidenceVerificationContractVersion")
            or verification_payload.get("contractVersion")),
        "evidenceVerificationMethod": verification_method,
        "evidenceSourceIdentity": source_identity,
        "evidenceArtifactDigest": artifact_digest,
        "evidenceVerificationBlockers": verification_blockers,
        "prospectiveEligible": bool(decision.get("prospectiveEligible")),
        "authoritativeProspectiveEligible": bool(
            decision.get("authoritativeProspectiveEligible")
            and not explicit_verification_invalid),
        "prospectiveBlockers": list(decision.get("prospectiveBlockers") or []),
        "evidenceRevision": decision.get("evidenceRevision"),
        "evidenceRevisionCount": decision.get("evidenceRevisionCount"),
        "evidenceRecordIds": list(decision.get("evidenceRecordIds") or []),
        "excludedFromEvidence": excluded,
        "syntheticOrExcluded": bool(
            excluded or str(evidence_class or "").startswith("excluded_")
            or bool(decision.get("syntheticOnly"))),
        "selfReportedUnverified": verification == "self_reported_unverified",
        "genuineAuthoritativeProspective": bool(
            integrated and not excluded
            and decision.get("authoritativeProspectiveEligible")
            and verification == "independently_verified"
            and decision.get("authoritativeVerified")
            and not explicit_verification_invalid),
    }


def consume_game_set_coverage(record=None, *, provider=None):
    """Read A19a coverage fields and optionally resolve via game_sets."""
    if provider is None:
        provider = _auto_provider("game_sets")
    integrated = _provider_callable(provider, "coverage_from_odds") is not None
    base = {
        "contract": "A19a",
        "schemaVersion": _provider_attr(provider, "COVERAGE_SCHEMA_VERSION"),
        "semanticsVersion": _provider_attr(provider, "SEMANTICS_VERSION"),
        "integrated": integrated,
    }
    if record is None:
        return {
            **base, "available": False,
            "reason": None if integrated else "A19A_GAME_SET_COVERAGE_NOT_INTEGRATED",
        }
    record = dict(record)
    used_provider = False
    if integrated and "odds" in record:
        resolver = _provider_callable(provider, "coverage_from_odds")
        try:
            derived = resolver(record.get("odds") or {}, record)
            if isinstance(derived, dict):
                record = {**derived, **record}
                used_provider = True
        except Exception:
            pass
    coverage = record.get("gameSetCoverage") if isinstance(
        record.get("gameSetCoverage"), dict) else {}
    flat_keys = (
        "requestedGameIds", "requestedGameIdsRaw", "requestedGameSetSource",
        "duplicateGameIds", "usableGameIds", "officialStatusZeroGameIds",
        "ineligibleGameIds", "unavailableGameIds", "absentDrawGameIds",
        "invalidDrawGameIds", "wrongWeekGameIds", "dateFilteredGameIds",
        "notApplicableGameIds", "unrecognizedGameIds",
        "playerForecastUnavailableGameIds", "omittedGameIds", "omittedByReason",
        "coverageStatus", "complete", "partial", "probabilityStatus",
        "probabilityGameIds", "missingGameIds", "selectedGameIds",
        "eligibleGameIds", "distributionGameIds",
    )
    extracted = {key: record.get(key) for key in flat_keys if key in record}
    status = extracted.get("coverageStatus") or coverage.get("status")
    missing_contract = []
    if integrated:
        for key in ("coverageStatus", "usableGameIds", "omittedGameIds",
                    "probabilityStatus"):
            if key not in extracted and key not in ("coverageStatus",):
                missing_contract.append(key)
    return {
        **base,
        "available": True,
        "usedProviderResolver": used_provider,
        "reason": None if integrated else "A19A_GAME_SET_COVERAGE_NOT_INTEGRATED",
        "coverageStatus": status,
        "complete": bool(extracted.get("complete", status == "complete")),
        "partial": bool(extracted.get("partial", status == "partial")),
        "probabilityStatus": extracted.get("probabilityStatus"),
        "schemaVersionObserved": coverage.get("schemaVersion"),
        "fields": extracted,
        "omitted": record.get("omitted") if isinstance(record.get("omitted"), list) else [],
        "omittedByReason": extracted.get("omittedByReason") or {},
        "missingCoverageFields": missing_contract,
        "contractComplete": bool(integrated and not missing_contract),
    }


def consume_calendar_assignment(source, verified=False, *, provider=None):
    """Normalize calendar assignment source labels through A11a when present."""
    if provider is None:
        provider = _auto_provider("schedule")
    label_fn = _provider_callable(provider, "boundary_assignment_source")
    integrated = label_fn is not None
    if integrated:
        try:
            label = label_fn(source, verified=bool(verified))
        except TypeError:
            label = label_fn(source, bool(verified))
        resolved_verified = bool(verified and source == "sleeper_matchup_calendar")
        return {
            "contract": "A11a", "integrated": True,
            "label": label, "verified": resolved_verified,
            "provisional": not resolved_verified,
        }
    if verified:
        label = "sleeper_matchup_boundaries"
        resolved_verified = True
    elif str(source or "").strip() == "bka_league_week_span":
        label = "bka_league_week_span_provisional"
        resolved_verified = False
    else:
        label = "sleeper_matchup_boundaries_provisional"
        resolved_verified = False
    return {
        "contract": "A11a", "integrated": False,
        "fallback": "local_calendar_label_mapping",
        "label": label, "verified": resolved_verified,
        "provisional": not resolved_verified,
    }


def consume_revisions(db, origin, *, provider=None):
    """Origin-known appearance body counts through A13a when integrated."""
    if provider is None:
        provider = _auto_provider("revision_store")
    resolver_cls = _provider_attr(provider, "RevisionResolver")
    rows_at = _provider_callable(provider, "appearance_rows_at")
    integrated = callable(resolver_cls) and rows_at is not None
    origin_dt = origin if isinstance(origin, datetime) else parse_timestamp(origin)
    if integrated:
        try:
            rows = rows_at(db, origin_dt)
            summary = _summarize_origin_rows(
                rows, integrated=True, origin=origin_dt,
                version=_provider_attr(provider, "CONTRACT_VERSION"))
            summary["fallback"] = None
            return summary
        except Exception as error:
            summary = _local_origin_resolution(db, [origin_dt])[origin_dt.isoformat()]
            summary = dict(summary)
            summary.update({
                "contract": "A13a", "integrated": False,
                "version": _provider_attr(provider, "CONTRACT_VERSION"),
                "fallback": "local_interval_resolver",
                "error": f"{type(error).__name__}: {error}",
                "origin": origin_dt.isoformat(),
            })
            return summary
    resolutions = _local_origin_resolution(db, [origin_dt])
    summary = resolutions[origin_dt.isoformat()]
    summary = dict(summary)
    summary.update({
        "contract": "A13a",
        "integrated": False,
        "version": _provider_attr(provider, "CONTRACT_VERSION") if provider else None,
        "fallback": "local_interval_resolver",
        "origin": origin_dt.isoformat(),
    })
    return summary


def _summarize_origin_rows(rows, *, integrated, origin, version=None):
    played = quarter = counts = evidence = closing = 0
    items = rows.values() if isinstance(rows, dict) else rows
    for item in items or ():
        body = item.get("row") if isinstance(item, dict) else None
        if body is None and isinstance(item, dict):
            body = item.get("body") or item
        if not isinstance(body, dict):
            continue
        if float(body.get("min", 0) or 0) > 0:
            played += 1
            quarter += int(bool(body.get("quarter")))
            counts += int(bool(body.get("periodCounts")))
            evidence += int(bool(body.get("periodEvidence")))
            closing += int(bool(body.get("closing")))
    return {
        "contract": "A13a", "integrated": integrated, "version": version,
        "origin": origin.isoformat() if hasattr(origin, "isoformat") else str(origin),
        "rows": len(rows) if hasattr(rows, "__len__") else None,
        "playedRows": played, "quarterRows": quarter,
        "periodCountRows": counts, "periodEvidenceRows": evidence,
        "closingRows": closing,
    }


# ---------------------------------------------------------------------------
# Database probes


def _scan_appearances(db):
    current = []
    revisions = []
    counts = {
        "rows": 0, "playedRows": 0, "quarterRows": 0, "periodCountRows": 0,
        "periodEvidenceRows": 0, "closingRows": 0, "closingReconciledRows": 0,
        "quarterStatusCounts": {}, "periodCountStatusCounts": {},
        "revisionRows": 0, "revisionPlayedRows": 0,
        "revisionQuarterRows": 0, "revisionPeriodCountRows": 0,
        "revisionPeriodEvidenceRows": 0, "revisionClosingRows": 0,
        "dateRange": [None, None], "knownFromRange": [None, None],
        "revisionKnownFromRange": [None, None],
    }
    quarter_status = Counter()
    count_status = Counter()

    def update_range(pair, value):
        if not value:
            return
        text = str(value)
        if pair[0] is None or text < pair[0]:
            pair[0] = text
        if pair[1] is None or text > pair[1]:
            pair[1] = text

    def flags(row):
        evidence = row.get("periodEvidence") if isinstance(
            row.get("periodEvidence"), dict) else None
        closing = row.get("closing") if isinstance(row.get("closing"), dict) else None
        quarter = row.get("quarter")
        period_counts = row.get("periodCounts")
        q_status = None
        pc_status = None
        if evidence:
            q_group = evidence.get("quarter") if isinstance(
                evidence.get("quarter"), dict) else {}
            q_status = q_group.get("status") or "missing"
            pc_group = evidence.get("periodCounts") if isinstance(
                evidence.get("periodCounts"), dict) else {}
            pc_status = pc_group.get("status") or "missing"
        return {
            "played": float(row.get("min", 0) or 0) > 0,
            "quarter": bool(quarter),
            "periodCounts": bool(period_counts),
            "periodEvidence": bool(evidence),
            "closing": bool(closing),
            "closingReconciled": bool(closing and closing.get("reconciled")),
            "quarterStatus": q_status,
            "periodCountStatus": pc_status,
        }

    try:
        rows = db.execute(
            "SELECT game,player,date,body,known_from FROM appearances").fetchall()
    except sqlite3.Error:
        rows = []
    for game, player, day, body, known_from in rows:
        row = _unpack_body(body)
        if not isinstance(row, dict):
            continue
        counts["rows"] += 1
        update_range(counts["dateRange"], day)
        update_range(counts["knownFromRange"], known_from)
        info = flags(row)
        if info["played"]:
            counts["playedRows"] += 1
        if info["quarter"]:
            counts["quarterRows"] += 1
        if info["periodCounts"]:
            counts["periodCountRows"] += 1
        if info["periodEvidence"]:
            counts["periodEvidenceRows"] += 1
        if info["closing"]:
            counts["closingRows"] += 1
        if info["closingReconciled"]:
            counts["closingReconciledRows"] += 1
        if info["played"] and info["quarterStatus"]:
            quarter_status[info["quarterStatus"]] += 1
        if info["played"] and info["periodCountStatus"]:
            count_status[info["periodCountStatus"]] += 1
        current.append({
            "game": str(game), "player": str(player),
            "date": str(day or "")[:10],
            "knownFrom": _optional_ts(known_from), "knownFromRaw": known_from or "",
            "flags": info,
        })
    rev_columns = set(_table_columns(db, "appearance_revisions"))
    if {"body", "known_from", "known_until"} <= rev_columns:
        try:
            rev_rows = db.execute(
                "SELECT game,player,date,known_from,known_until,body "
                "FROM appearance_revisions").fetchall()
        except sqlite3.Error:
            rev_rows = []
        for game, player, day, known_from, known_until, body in rev_rows:
            row = _unpack_body(body)
            if not isinstance(row, dict):
                continue
            counts["revisionRows"] += 1
            update_range(counts["revisionKnownFromRange"], known_from)
            info = flags(row)
            if info["played"]:
                counts["revisionPlayedRows"] += 1
            if info["quarter"]:
                counts["revisionQuarterRows"] += 1
            if info["periodCounts"]:
                counts["revisionPeriodCountRows"] += 1
            if info["periodEvidence"]:
                counts["revisionPeriodEvidenceRows"] += 1
            if info["closing"]:
                counts["revisionClosingRows"] += 1
            revisions.append({
                "game": str(game), "player": str(player),
                "date": str(day or "")[:10],
                "knownFrom": _optional_ts(known_from),
                "knownUntil": _optional_ts(known_until),
                "flags": info,
            })
    counts["quarterStatusCounts"] = dict(sorted(quarter_status.items()))
    counts["periodCountStatusCounts"] = dict(sorted(count_status.items()))
    return counts, current, revisions


def _optional_ts(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return parse_timestamp(text)
    except ValueError:
        return None


def _resolve_at_origin(current, revisions, origin):
    origin_dt = origin if isinstance(origin, datetime) else parse_timestamp(origin)
    selected = {}
    for item in current:
        known = item["knownFrom"]
        if known is None or known <= origin_dt:
            selected[(item["game"], item["player"])] = (item, "current")
    for item in revisions:
        known = item["knownFrom"]
        until = item["knownUntil"]
        if known is not None and known > origin_dt:
            continue
        if until is not None and until <= origin_dt:
            continue
        key = (item["game"], item["player"])
        previous = selected.get(key)
        if previous is None:
            selected[key] = (item, "revision")
            continue
        prev_item = previous[0]
        prev_known = prev_item["knownFrom"]
        if prev_known is None or (known is not None and known >= prev_known):
            selected[key] = (item, "revision")
    played = quarter = counts = evidence = closing = 0
    current_rows = revision_rows = 0
    for item, source in selected.values():
        current_rows += int(source == "current")
        revision_rows += int(source == "revision")
        info = item["flags"]
        if info["played"]:
            played += 1
            quarter += int(info["quarter"])
            counts += int(info["periodCounts"])
            evidence += int(info["periodEvidence"])
            closing += int(info["closing"])
    return {
        "rows": len(selected), "playedRows": played, "quarterRows": quarter,
        "periodCountRows": counts, "periodEvidenceRows": evidence,
        "closingRows": closing, "currentRows": current_rows,
        "revisionRows": revision_rows,
    }


def _local_origin_resolution(db, origins, current=None, revisions=None):
    if current is None or revisions is None:
        _counts, current, revisions = _scan_appearances(db)
    output = {}
    for origin in origins:
        dt = origin if isinstance(origin, datetime) else parse_timestamp(origin)
        output[dt.isoformat()] = _resolve_at_origin(current, revisions, dt)
    return output


def _scan_snapshots(db):
    snapshots = []
    if not _table_exists(db, "snapshots"):
        return snapshots
    columns = set(_table_columns(db, "snapshots"))
    if not {"league", "roster", "issued", "body"} <= columns:
        return snapshots
    try:
        rows = db.execute(
            "SELECT league,roster,issued,body FROM snapshots "
            "ORDER BY issued, league, roster").fetchall()
    except sqlite3.Error:
        return snapshots
    for league, roster, issued, body in rows:
        parsed = _unpack_body(body)
        if not isinstance(parsed, dict):
            continue
        forecast_rows = 0
        assumes = 0
        status_zero = 0
        draws_present = 0
        minutes_present = 0
        threshold_present = 0
        for games in (parsed.get("forecasts") or {}).values():
            if not isinstance(games, list):
                continue
            for game in games:
                if not isinstance(game, dict):
                    continue
                forecast_rows += 1
                basis = game.get("forecastBasis")
                assumes += int(basis == "assumes_playing")
                status_zero += int(basis == "official_status_zero")
                draws_present += int(bool(game.get("_draws")))
                minutes_present += int(bool(game.get("_minutesDraws")))
                threshold_present += int(bool(game.get("thresholdStats")))
        snapshots.append({
            "league": str(league), "roster": str(roster),
            "issued": str(issued),
            "modelVersion": parsed.get("modelVersion"),
            "scoringVersion": parsed.get("scoringVersion"),
            "dataThrough": parsed.get("dataThrough"),
            "currentWeek": parsed.get("currentWeek"),
            "forecastRows": forecast_rows,
            "assumesPlayingRows": assumes,
            "officialStatusZeroRows": status_zero,
            "rowsWithDraws": draws_present,
            "rowsWithMinutesDraws": minutes_present,
            "rowsWithThresholdStats": threshold_present,
        })
    return snapshots


def _saved_revision_probe(db, league, roster=None, snapshots=None):
    result = {
        "revisions": 0, "models": {}, "forecastBasisCounts": {},
        "rowsWithDraws": 0, "rowsWithMinutesDraws": 0,
        "rowsWithThresholdStats": 0, "timingVerifiedRows": 0,
        "weekAssignmentVerifiedRows": 0, "dates": [None, None],
        "outcomeMatchedRows": 0, "playedOutcomeMatchedRows": 0,
    }
    if not league:
        return result
    try:
        from . import scorecard
    except Exception:
        return result
    try:
        revisions = scorecard._all_revisions(db, str(league), roster)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        return result
    models = Counter()
    basis = Counter()
    dates = []
    for revision in revisions:
        result["revisions"] += 1
        models[str(revision.get("modelVersion"))] += 1
        basis[str(revision.get("forecastBasis"))] += 1
        if revision.get("draws"):
            result["rowsWithDraws"] += 1
        if revision.get("minutesDraws"):
            result["rowsWithMinutesDraws"] += 1
        if revision.get("thresholdStats"):
            result["rowsWithThresholdStats"] += 1
        if revision.get("timingVerified"):
            result["timingVerifiedRows"] += 1
        if revision.get("weekAssignmentVerified"):
            result["weekAssignmentVerifiedRows"] += 1
        if revision.get("date"):
            dates.append(str(revision["date"])[:10])
    result["models"] = dict(sorted(models.items()))
    result["forecastBasisCounts"] = dict(sorted(basis.items()))
    result["dates"] = [min(dates), max(dates)] if dates else [None, None]
    # Match outcomes without assembling full result rows.
    try:
        game_players = {(str(r["game"]), str(r["player"]))
                        for r in revisions}
        for game, player, body in db.execute(
                "SELECT game,player,body FROM appearances"):
            if (str(game), str(player)) not in game_players:
                continue
            row = _unpack_body(body)
            if not isinstance(row, dict):
                continue
            result["outcomeMatchedRows"] += 1
            if float(row.get("min", 0) or 0) > 0:
                result["playedOutcomeMatchedRows"] += 1
    except Exception:
        pass
    return result


# ---------------------------------------------------------------------------
# Item readiness assessments


def form_holdout_evidence(db, weights=None, *, league=None, season=None,
                          roster=None):
    try:
        from . import form_replay
        if weights is None:
            try:
                config = form_replay.load_snapshot_config(
                    db, league=league, season=season, roster=roster) or {}
                weights = config.get("scoringWeights")
            except Exception:
                weights = None
        return form_replay._holdout_outcome_evidence(db, weights or {})
    except Exception as error:
        # Minimal direct fallback.
        played = 0
        players = set()
        dates = set()
        max_date = None
        for day, body in db.execute("SELECT date,body FROM appearances"):
            day_text = str(day or "")[:10]
            if day_text and (max_date is None or day_text > max_date):
                max_date = day_text
            if FORM_HOLDOUT[0] <= day_text <= FORM_HOLDOUT[1]:
                row = _unpack_body(body) or {}
                if float(row.get("min", 0) or 0) > 0:
                    played += 1
                    players.add(str(row.get("player")))
                    dates.add(day_text)
        return {
            "window": list(FORM_HOLDOUT), "playedOutcomeRows": played,
            "distinctPlayers": len(players), "distinctDates": sorted(dates),
            "maxStoredAppearanceDate": max_date,
            "available": bool(played),
            "reason": None if played else "NO_VERIFIED_OUTCOMES_IN_PRIMARY_HOLDOUT_WINDOW",
            "error": f"{type(error).__name__}: {error}",
        }


def _form_readiness(db, decisions, *, providers=None, integration,
                    league=None, season=None, roster=None):
    evidence = form_holdout_evidence(
        db, league=league, season=season, roster=roster)
    blockers = []
    if not evidence.get("available"):
        blockers.append(
            evidence.get("reason") or "NO_VERIFIED_OUTCOMES_IN_PRIMARY_HOLDOUT_WINDOW")
        blockers.append("PRIMARY_UNTOUCHED_HOLDOUT_UNAVAILABLE")
    if not decisions.get("decisionCount"):
        blockers.append("NO_REAL_RECORDED_DECISIONS")
    sample = decisions.get("sample") or {}
    graded_weekly = int(decisions.get("gradedWeeklyCount") or 0)
    distinct_players = int(decisions.get("gradedWeeklyDistinctPlayers") or 0)
    weeks = int(decisions.get("gradedWeeklyWeekCount") or 0)
    single_game = int(decisions.get("singleGameGradedCount") or 0)
    if graded_weekly < FORM_REQUIREMENTS["prospectiveWeeklyEvents"]:
        blockers.append("INSUFFICIENT_PROSPECTIVE_WEEKLY_EVENTS")
    if distinct_players < FORM_REQUIREMENTS["prospectiveDistinctPlayers"]:
        blockers.append("INSUFFICIENT_PROSPECTIVE_DISTINCT_PLAYERS")
    if weeks < FORM_REQUIREMENTS["prospectiveIndependentWeeks"]:
        blockers.append("INSUFFICIENT_PROSPECTIVE_INDEPENDENT_WEEKS")
    if single_game < FORM_REQUIREMENTS["prospectiveSingleGameGraded"]:
        blockers.append("INSUFFICIENT_PROSPECTIVE_SINGLE_GAME")
    if not sample.get("sufficient"):
        blockers.append("INSUFFICIENT_PROSPECTIVE_EVIDENCE")
    for code in sample.get("blockers") or []:
        blockers.append(code)
    if decisions.get("decisionCount") and not decisions.get(
            "authoritativeProspectiveEligibleCount"):
        blockers.append("NO_INDEPENDENTLY_VERIFIED_CONTEMPORANEOUS_DECISIONS")
    blockers = list(dict.fromkeys(blockers))
    engineering = True
    real_ready = bool(evidence.get("available") and sample.get("sufficient"))
    return _item(
        task="Part I task 1",
        title="Production-equivalent form replay and untouched holdout",
        engineering_verified=engineering,
        real_evidence_ready=real_ready,
        evidence_kind="real_restored_db",
        counts={
            "holdout": evidence,
            "decisions": {
                "decisionCount": decisions.get("decisionCount"),
                "independentDecisionCount": decisions.get("independentDecisionCount"),
                "gradedWeeklyCount": graded_weekly,
                "authoritativeGradedWeeklyCount": graded_weekly,
                "reportedGradedWeeklyCount": decisions.get(
                    "reportedGradedWeeklyCount", 0),
                "gradedWeeklyDistinctPlayers": distinct_players,
                "gradedWeeklyWeeks": decisions.get("gradedWeeklyWeeks"),
                "singleGameGradedCount": single_game,
                "authoritativeProspectiveEligibleCount": decisions.get(
                    "authoritativeProspectiveEligibleCount", 0),
                "prospectiveSampleVersion": decisions.get(
                    "prospectiveSampleVersion"),
                "prospectiveCategoryCounts": decisions.get(
                    "prospectiveCategoryCounts") or {},
                "assertionOnlyCount": decisions.get("assertionOnlyCount", 0),
                "sampleSufficient": bool(sample.get("sufficient")),
                "sampleBlocker": sample.get("blocker"),
                "sampleBlockers": sample.get("blockers") or [],
                "authoritativeSample": decisions.get("authoritativeSample"),
            },
            "historicalGateOutcome": (
                "INSUFFICIENT_SAMPLE_OR_UNTOUCHED_HOLDOUT_UNAVAILABLE"
                if not (evidence.get("available") and sample.get("sufficient"))
                else "GATE_EVALUATION_REQUIRES_REPLAY_RUN"),
            "retrospectiveBlockLabelledUntouched": False,
        },
        requirements=FORM_REQUIREMENTS,
        evidence_blockers=blockers,
        integration_blockers=integration,
        next_eligible_validation=(
            "After genuine finals for the untouched 2026-12-16..2026-12-31 "
            "window and >=100 graded weekly verified Lock-In decisions "
            "(>=30 players, >=2 independent weeks, >=25 single-game graded) "
            "accumulate, rerun form_replay on a restored copy. Never relabel "
            "retrospective_audit/development blocks as untouched."),
        replay_commands=FORM_COMMANDS,
    )


def _item(*, task, title, engineering_verified, real_evidence_ready,
          evidence_kind, counts, requirements, evidence_blockers,
          integration_blockers, next_eligible_validation,
          warnings=None, replay_commands=None):
    evidence_blockers = list(dict.fromkeys(evidence_blockers or []))
    integration_blockers = list(dict.fromkeys(integration_blockers or []))
    if real_evidence_ready and not evidence_blockers:
        status = STATUS_READY if not integration_blockers else STATUS_PARTIAL
    elif real_evidence_ready:
        status = STATUS_PARTIAL
    elif evidence_blockers:
        status = STATUS_BLOCKED_SOURCE
    elif integration_blockers:
        status = STATUS_BLOCKED_CONTRACT
    else:
        status = STATUS_ENGINEERING
    return {
        "task": task,
        "title": title,
        "status": status,
        "engineeringVerified": bool(engineering_verified),
        "realEvidenceReady": bool(real_evidence_ready),
        "evidenceKind": evidence_kind,
        "counts": counts,
        "requirements": requirements,
        "evidenceBlockers": evidence_blockers,
        "integrationBlockers": integration_blockers,
        "warnings": list(warnings or []),
        "nextEligibleValidation": next_eligible_validation,
        "replayCommands": list(replay_commands or []),
    }


def _threshold_probe(db, revision_probe, scorecard_probe):
    tables = {
        "scorecardRecords": _table_count(db, "scorecard_records"),
        "scorecardInputs": _table_count(db, "scorecard_inputs"),
        "scorecardInputsWithThresholdStats": None,
        "scorecardInputsWithExpiredDraws": None,
        "scorecardGradeAudit": _table_count(db, "scorecard_grade_audit"),
        "scorecardDistributionEvidence": _table_count(db, "scorecard_distribution_evidence"),
        "scorecardGridEvidence": _table_count(db, "scorecard_grid_evidence"),
        "scorecardThresholds": _table_count(db, "scorecard_thresholds"),
    }
    if _table_exists(db, "scorecard_inputs"):
        columns = set(_table_columns(db, "scorecard_inputs"))
        if "threshold_stats" in columns:
            try:
                tables["scorecardInputsWithThresholdStats"] = int(db.execute(
                    "SELECT COUNT(*) FROM scorecard_inputs "
                    "WHERE threshold_stats IS NOT NULL").fetchone()[0])
            except sqlite3.Error:
                pass
        if "draws_expired_at" in columns:
            try:
                tables["scorecardInputsWithExpiredDraws"] = int(db.execute(
                    "SELECT COUNT(*) FROM scorecard_inputs "
                    "WHERE draws_expired_at IS NOT NULL").fetchone()[0])
            except sqlite3.Error:
                pass
    try:
        from . import thresholds
        defaults = {
            "fpts": list(thresholds.DEFAULT_FPTS_THRESHOLDS),
            "minutes": list(thresholds.DEFAULT_MINUTES_THRESHOLDS),
            "minimumReliableSample": thresholds.MIN_RELIABILITY_SAMPLE,
            "operator": thresholds.OPERATOR,
        }
    except Exception:
        defaults = {}
    records = int((scorecard_probe or {}).get("recordCount") or 0)
    return {
        "tables": tables,
        "defaults": defaults,
        "savedRevisions": {
            "revisions": revision_probe.get("revisions"),
            "rowsWithDraws": revision_probe.get("rowsWithDraws"),
            "rowsWithMinutesDraws": revision_probe.get("rowsWithMinutesDraws"),
            "rowsWithThresholdStats": revision_probe.get("rowsWithThresholdStats"),
            "forecastBasisCounts": revision_probe.get("forecastBasisCounts"),
        },
        "gradedRecords": records,
        "reliabilityStatus": (
            "available" if records >= (defaults.get("minimumReliableSample") or 30)
            else ("insufficient_observations" if records == 0 else "sparse")),
        "historicalAttainmentAvailable": bool(_table_count(db, "appearances")),
        "savedForecastFptsAttainmentAvailable": bool(
            (revision_probe.get("rowsWithDraws") or 0) > 0),
        "savedForecastMinutesAttainmentAvailable": bool(
            (revision_probe.get("rowsWithMinutesDraws") or 0) > 0),
        "scorecardProbe": scorecard_probe,
    }


def _task13_readiness(threshold_probe, integration):
    saved = threshold_probe["savedRevisions"]
    blockers = []
    if not threshold_probe["gradedRecords"]:
        blockers.append("NO_GRADED_SCORECARD_RECORDS")
    if (threshold_probe["tables"].get("scorecardInputs") or 0) == 0:
        blockers.append("NO_SCORECARD_INPUTS")
    if not threshold_probe["savedForecastMinutesAttainmentAvailable"]:
        blockers.append("SAVED_FORECAST_MINUTES_DRAWS_MISSING")
    if not threshold_probe["savedForecastFptsAttainmentAvailable"]:
        blockers.append("SAVED_FORECAST_FPTS_DRAWS_MISSING")
    if not threshold_probe["tables"].get("scorecardInputsWithThresholdStats"):
        blockers.append("NO_PERSISTED_THRESHOLD_EVIDENCE")
    if threshold_probe["gradedRecords"] < THRESHOLD_REQUIREMENTS["minimumReliableSample"]:
        blockers.append("RELIABILITY_BELOW_MINIMUM_30")
    real_ready = bool(
        threshold_probe["gradedRecords"] >= THRESHOLD_REQUIREMENTS["minimumReliableSample"]
        and threshold_probe["savedForecastMinutesAttainmentAvailable"]
        and threshold_probe["tables"].get("scorecardInputsWithThresholdStats"))
    return _item(
        task="Part I task 13",
        title="Threshold attainment and prospective reliability (minutes/FPTS)",
        engineering_verified=True,
        real_evidence_ready=real_ready,
        evidence_kind="real_restored_db",
        counts=threshold_probe,
        requirements=THRESHOLD_REQUIREMENTS,
        evidence_blockers=blockers,
        integration_blockers=integration,
        next_eligible_validation=(
            "A future user-requested refresh persists _minutesDraws alongside "
            "_draws; once saved revisions receive verified finals, run "
            "update_scorecard/evaluate and require >=30 graded observations "
            "per threshold for available reliability. Verify expiry and "
            "threshold reconstruction only on restored copies with opt-in "
            "--retention-days; pruning stays off by default."),
        replay_commands=SCORECARD_COMMANDS,
    )


def _scorecard_readiness(db, league, scorecard_probe, revision_probe,
                        threshold_probe, integration):
    blockers = []
    record_count = int(scorecard_probe.get("recordCount") or 0)
    if record_count == 0:
        blockers.append("NO_SCORECARD_RECORDS")
    if not revision_probe.get("playedOutcomeMatchedRows"):
        blockers.append("NO_SAVED_REVISION_FINAL_OUTCOMES")
    if scorecard_probe.get("error"):
        blockers.append("SCORECARD_READ_ERROR")
    try:
        from . import retention
        pruning_default_off = retention.resolve_retention_days(env={}) is None
        pruning_effective = retention.resolve_retention_days()
    except Exception:
        pruning_default_off = False
        pruning_effective = None
    counts = {
        "records": record_count,
        "tables": threshold_probe["tables"],
        "scorecard": scorecard_probe,
        "expiredDraws": scorecard_probe.get("expiredDraws", 0),
        "expiredDrawInputs": scorecard_probe.get("expiredDrawInputs", 0),
        "pendingFinalsExcluded": scorecard_probe.get("pendingFinalsExcluded"),
        "unmatchedFinals": scorecard_probe.get("unmatchedFinals"),
        "statusZeroExcluded": scorecard_probe.get("statusZeroExcluded"),
        "pruningDefaultOff": pruning_default_off,
        "pruningEffectiveDays": pruning_effective,
        "savedRevisions": revision_probe["revisions"],
        "savedRevisionDates": revision_probe.get("dates"),
    }
    warnings = []
    if pruning_effective is not None:
        warnings.append(
            "SCORECARD_RETENTION_ENV_SET_EXPLICITLY: pruning is explicitly "
            f"enabled with {pruning_effective} days")
    real_ready = bool(
        record_count > 0
        and revision_probe.get("playedOutcomeMatchedRows", 0) > 0
        and pruning_default_off)
    return _item(
        task="Part I task 4",
        title="Scorecard grade consistency across forecast-draw expiry and correction",
        engineering_verified=True,
        real_evidence_ready=real_ready,
        evidence_kind="real_restored_db",
        counts=counts,
        requirements=SCORECARD_REQUIREMENTS,
        evidence_blockers=blockers,
        integration_blockers=integration,
        warnings=warnings,
        next_eligible_validation=(
            "After verified finals arrive for saved revisions, run "
            "update_scorecard/evaluate without pruning and confirm consistent "
            "current/historical grades. On a restored copy only, opt in to "
            "--retention-days 14 research --dry-run then apply and verify exact "
            "histogram/correction regrade and threshold_stats reconstruction; "
            "pruning remains off by default."),
        replay_commands=SCORECARD_COMMANDS,
    )


def _lead_assessment(saved):
    cases = list(saved.get("selectedCases") or [])
    buckets = {key: 0 for key in LEAD_REQUIREMENTS["buckets"]}
    weeks = set()
    dates = set()
    verified = 0
    availability_verified = 0
    for case in cases:
        bucket = case.get("bucket")
        if bucket in buckets:
            buckets[bucket] += 1
        if case.get("week") is not None:
            weeks.add(str(case.get("week")))
        if case.get("date"):
            dates.add(str(case.get("date"))[:10])
        # D12 strict prospective claims require proven durable publication
        # availability; legacy/migrated rows without it stay readable and
        # counted, but never inflate strict verified timing coverage.
        publication_ok = case.get("publicationAvailabilityVerified") is not False
        if publication_ok:
            availability_verified += 1
        if publication_ok and (
                case.get("timingVerified")
                or case.get("timingStatus") == "verified_actual"):
            verified += 1
    total = len(cases)
    timing_coverage = (verified / total) if total else 0.0
    blockers = []
    if saved.get("counts", {}).get("unmatchedFinals"):
        blockers.append("NO_SAVED_PROSPECTIVE_OUTCOMES")
    if total < LEAD_REQUIREMENTS["minHoldoutCases"]:
        blockers.append("INSUFFICIENT_HOLDOUT_CASES")
    for bucket, count in buckets.items():
        if count < LEAD_REQUIREMENTS["minHoldoutBucketCases"]:
            blockers.append(f"INSUFFICIENT_HOLDOUT_BUCKET_{bucket}")
    if len(weeks) < LEAD_REQUIREMENTS["minHoldoutWeekBlocks"] and \
            len(dates) < LEAD_REQUIREMENTS["minHoldoutDateBlocks"]:
        blockers.append("INSUFFICIENT_HOLDOUT_BLOCKS")
    if timing_coverage < LEAD_REQUIREMENTS["minVerifiedTimingCoverage"]:
        blockers.append("VERIFIED_TIMING_COVERAGE_BELOW_80_PERCENT")
    ready = bool(not blockers)
    return {
        "selectedCases": total,
        "buckets": buckets,
        "weekBlocks": len(weeks),
        "dateBlocks": len(dates),
        "verifiedTimingCases": verified,
        "verifiedTimingCoverage": round(timing_coverage, 6),
        "publicationAvailabilityVerifiedCases": availability_verified,
        "counts": dict(saved.get("counts") or {}),
        "timingCoverage": saved.get("timingCoverage"),
        "blockers": blockers,
        "ready": ready,
    }


def _lead_probe(db, league, roster=None, providers=None):
    result = {
        "available": False, "contractIntegrated": None,
        "counts": {}, "selectedCases": [], "buckets": {},
        "timingCoverage": {}, "artifactStored": None,
        "artifact": None, "error": None,
    }
    # Lead calibration replay is baseline implementation; use it directly.
    try:
        from . import lead_calibration_replay
        if league:
            collected = lead_calibration_replay.collect_saved_revisions(
                db, str(league), roster=roster)
            result.update({
                "available": True,
                "contractIntegrated": True,
                "counts": collected.get("counts") or {},
                "selectedCases": collected.get("selectedCases") or [],
                "buckets": collected.get("buckets") or {},
                "timingCoverage": collected.get("timingCoverage") or {},
                "selectedRowCount": len(collected.get("selectedCases") or []),
            })
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    try:
        from . import lead_calibration, model
        scoring = None
        try:
            snapshots = _scan_snapshots(db)
            if snapshots:
                scoring = snapshots[-1].get("scoringVersion")
        except Exception:
            scoring = None
        if scoring:
            artifact = lead_calibration.load_artifact(
                db, scoring, model.VERSION)
            result["artifactStored"] = artifact is not None
            if artifact is not None:
                result["artifact"] = {
                    "calibrationVersion": artifact.get("calibrationVersion"),
                    "active": artifact.get("active"),
                    "fitCutoff": artifact.get("fitCutoff"),
                    "availableAt": artifact.get("availableAt"),
                }
        else:
            result["artifactStored"] = False
    except Exception as error:
        result["artifactError"] = f"{type(error).__name__}: {error}"
    assessment = _lead_assessment(result)
    result["assessment"] = assessment
    return result


def _task14_readiness(lead_probe, calendar, integration):
    assessment = lead_probe["assessment"]
    blockers = list(assessment["blockers"])
    if not (lead_probe.get("artifactStored")):
        blockers.append("POOLED_BASELINE_ACTIVE_CANDIDATE_INACTIVE")
    if not calendar.get("verifiedActualTimingAvailable"):
        if "VERIFIED_TIMING_COVERAGE_BELOW_80_PERCENT" not in blockers:
            blockers.append("NO_VERIFIED_ACTUAL_TIMING")
    counts = {
        "savedRevision": lead_probe.get("counts"),
        "selectedCases": assessment["selectedCases"],
        "buckets": assessment["buckets"],
        "weekBlocks": assessment["weekBlocks"],
        "dateBlocks": assessment["dateBlocks"],
        "verifiedTimingCases": assessment["verifiedTimingCases"],
        "verifiedTimingCoverage": assessment["verifiedTimingCoverage"],
        "timingCoverage": lead_probe.get("timingCoverage"),
        "artifactStored": lead_probe.get("artifactStored"),
        "artifact": lead_probe.get("artifact"),
        "productionCandidateActivated": False,
        "diagnosticHistoricalReplayAuthoritative": False,
    }
    return _item(
        task="Part I task 14",
        title="Lead-time calibration prospective saved-revision holdout",
        engineering_verified=True,
        real_evidence_ready=False,
        evidence_kind="real_restored_db",
        counts=counts,
        requirements=LEAD_REQUIREMENTS,
        evidence_blockers=blockers,
        integration_blockers=integration,
        next_eligible_validation=(
            "Wait for actual outcomes matching saved snapshot revisions, collect "
            "one eligible saved revision per (player, game, scoring, model, "
            "bucket), and require >=150 holdout cases, >=40 per supported "
            "bucket, >=4 holdout weeks (or 6 dates if weeks unavailable) and "
            ">=80% verified actual timing overall/per bucket before running "
            "the predeclared release gate. The diagnostic retrospective replay "
            "is non-authoritative and never activates the candidate."),
        replay_commands=LEAD_COMMANDS,
    )


def _absence_scan(db, archive_dir=None, *, report_provider=None):
    """Run pregame+verification-only absence scan when archive/evidence exists."""
    result = {
        "scanPerformed": False, "reason": None,
        "archiveDir": str(archive_dir) if archive_dir else None,
        "reportProvider": "injected" if report_provider is not None else "archive_injury_report_rows",
        "predeclaredMinimumTeamGames": 30,
    }
    if archive_dir is None and report_provider is None:
        result["reason"] = "NO_LOCAL_ARCHIVE_DIR_OR_REPORT_PROVIDER"
        return result
    try:
        from . import absence_pilot
        archive_path = Path(archive_dir) if archive_dir is not None else None
        if archive_path is not None and not archive_path.exists():
            result["reason"] = "ARCHIVE_DIR_NOT_FOUND"
            return result
        store = absence_pilot.load_store(db)
        pregame = absence_pilot.collect_pregame_absence_cases(
            store, archive_season=absence_pilot.ABSENCE_PILOT["archiveSeason"],
            archive_dir=archive_path, report_provider=report_provider)
        verification = absence_pilot.verify_absence_cases(
            store, pregame,
            archive_season=absence_pilot.ABSENCE_PILOT["archiveSeason"],
            archive_dir=archive_path)
        holdout_start, holdout_end = absence_pilot.ABSENCE_PILOT["holdoutBlock"][
            "start"], absence_pilot.ABSENCE_PILOT["holdoutBlock"]["end"]
        holdout_high = [
            rec for rec in verification.get("highUsageCases") or []
            if holdout_start <= str(rec.get("gameDate")) <= holdout_end]
        by_context = defaultdict(list)
        for rec in holdout_high:
            by_context[(str(rec.get("game")), str(rec.get("team")))].append(rec)
        any_team_games = sorted({
            key for key, rows in by_context.items()
            if any(row.get("verifiedDnpAndFiveStarters") for row in rows)})
        all_team_games = sorted({
            key for key, rows in by_context.items()
            if rows and all(row.get("verifiedDnpAndFiveStarters") for row in rows)})
        holdout_game_ids = {
            gid for gid, game in (pregame.get("games") or {}).items()
            if holdout_start <= str(game.get("date")) <= holdout_end}
        unknown_holdout = [
            entry for entry in pregame.get("unknownSourceCoverageTeamGames") or []
            if str(entry).split(":", 1)[0] in holdout_game_ids]
        result.update({
            "scanPerformed": True,
            "reason": "SCAN_COMPLETED",
            "reportSource": pregame.get("reportSource"),
            "verificationSource": (verification.get("summary") or {}).get(
                "verificationSource"),
            "pregameSelection": pregame.get("pregameSelection"),
            "pregameCounts": pregame.get("counts"),
            "pregameClassificationCounts": pregame.get("classificationCounts"),
            "verificationSummary": verification.get("summary"),
            "holdoutHighUsageCases": len(holdout_high),
            "holdoutVerifiedDnpConfirmedAnyHighUsageTeamGames": len(any_team_games),
            "holdoutVerifiedDnpConfirmedAllHighUsageTeamGames": len(all_team_games),
            "holdoutAnyTeamGameKeys": [list(key) for key in any_team_games[:20]],
            "holdoutUnknownSourceCoverageTeamGames": len(unknown_holdout),
            "holdoutUnknownSourceCoverageSamples": unknown_holdout[:20],
            "task5Handoff": pregame.get("scheduleMeta"),
        })
        team_games = len(any_team_games)
        result["gateReason"] = (
            "INSUFFICIENT_HOLDOUT_SAMPLE"
            if team_games < absence_pilot.ABSENCE_PILOT["minHoldoutTeamGamesForGate"]
            else "FULL_PREDECLARED_REPLAY_GATE_REQUIRED")
        result["candidateActive"] = False
    except Exception as error:
        result["reason"] = f"ABSENCE_SCAN_FAILED:{type(error).__name__}"
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def _task6_readiness(db, archive_dir, report_editions, integration,
                     report_provider=None):
    scan = _absence_scan(db, archive_dir, report_provider=report_provider)
    blockers = []
    if not scan.get("scanPerformed"):
        blockers.append(scan.get("reason") or "NO_ABSENCE_EVIDENCE_SCAN")
        blockers.append("INSUFFICIENT_HOLDOUT_SAMPLE")
    else:
        team_games = scan.get("holdoutVerifiedDnpConfirmedAnyHighUsageTeamGames", 0)
        if team_games < ABSENCE_REQUIREMENTS["minHoldoutTeamGamesForGate"]:
            blockers.append("INSUFFICIENT_HOLDOUT_SAMPLE")
        if scan.get("gateReason") == "FULL_PREDECLARED_REPLAY_GATE_REQUIRED":
            blockers.append("FULL_PREDECLARED_REPLAY_GATE_PENDING")
    if (report_editions.get("editionsStored") or 0) == 0 or \
            (report_editions.get("missingReportDates") or 0) > 0:
        blockers.append("MISSING_HISTORICAL_REPORT_EDITION_SERIES")
    blockers.append("REQUIRES_REPORT_EDITION_SNAPSHOTS_AND_FORECAST_ARTIFACT_INJECTION")
    blockers = list(dict.fromkeys(blockers))
    real_ready = False
    return _item(
        task="Part I task 6",
        title="Pregame teammate absence pilot with point-in-time separation",
        engineering_verified=True,
        real_evidence_ready=real_ready,
        evidence_kind="real_restored_db" if scan.get("scanPerformed") else "real_restored_db",
        counts={
            "absenceScan": scan,
            "reportEditions": {
                "editionsStored": report_editions.get("editionsStored"),
                "reportDatesCovered": report_editions.get("reportDatesCovered"),
                "scheduleGameDates": report_editions.get("scheduleGameDates"),
                "missingReportDates": report_editions.get("missingReportDates"),
                "historicalSeriesAvailable": report_editions.get(
                    "historicalSeriesAvailable"),
            },
            "holdoutVerifiedDnpConfirmedTeamGames": scan.get(
                "holdoutVerifiedDnpConfirmedAnyHighUsageTeamGames"),
            "minHoldoutTeamGamesRequired": ABSENCE_REQUIREMENTS[
                "minHoldoutTeamGamesForGate"],
            "gateReason": scan.get("gateReason", "INSUFFICIENT_HOLDOUT_SAMPLE"),
            "candidateActive": False,
            "defaultModelChangedByReplay": False,
        },
        requirements=ABSENCE_REQUIREMENTS,
        evidence_blockers=blockers,
        integration_blockers=integration,
        next_eligible_validation=(
            "Inject origin-known historical report-edition snapshots (e.g. "
            "A14b absence_report_provider once >=162-date history exists), "
            "production-equivalent baseline forecasts through the existing "
            "baseline_forecast hook, origin-known schedule/history hooks, and "
            "accumulate >=30 verified holdout team-games for the predeclared "
            "2026-12-01..2026-12-15 (or later untouched) block before rerunning "
            "absence_pilot with full predeclared draws."),
        replay_commands=ABSENCE_COMMANDS,
    )


def _task7_readiness(appearance_counts, origin_resolution, closing_probe,
                     advanced_probe, calendar, integration):
    replay_origins = {
        origin: values for origin, values in origin_resolution.items()
        if origin <= "2026-12-16T23:59:59+00:00"
    }
    origin_counts = {
        origin: values.get("periodCountRows", 0)
        for origin, values in replay_origins.items()
    }
    max_origin_known = max(origin_counts.values()) if origin_counts else 0
    blockers = []
    if max_origin_known == 0:
        blockers.append("NO_ORIGIN_KNOWN_PERIOD_COUNTS_AT_REPLAY_ORIGINS")
    if (closing_probe.get("closingEvidenceRows") or 0) == 0:
        blockers.append("NO_CLOSING_EVIDENCE")
    if not calendar.get("verifiedCalendarAvailable"):
        blockers.append("NO_VERIFIED_SLEEPER_MATCHUP_CALENDAR")
    blockers.append("CORRECTED_REPLAY_REQUIRES_ORIGIN_KNOWN_PERIOD_BACKFILL")
    blockers = list(dict.fromkeys(blockers))
    counts = {
        "appearances": {
            "current": {
                key: appearance_counts.get(key) for key in (
                    "rows", "playedRows", "quarterRows", "periodCountRows",
                    "periodEvidenceRows", "closingRows",
                    "quarterStatusCounts", "periodCountStatusCounts")
            },
            "revisions": {
                key: appearance_counts.get(key) for key in (
                    "revisionRows", "revisionPlayedRows",
                    "revisionQuarterRows", "revisionPeriodCountRows",
                    "revisionPeriodEvidenceRows", "revisionClosingRows")
            },
        },
        "originKnown": origin_resolution,
        "replayOriginKnownPeriodCounts": origin_counts,
        "closingEvidenceRows": closing_probe.get("closingEvidenceRows"),
        "closing": closing_probe,
        "defaultEnabled": False,
        "jointCandidateActive": False,
        "periodFeatureVersionExpected": "quarter-period-1",
    }
    real_ready = bool(max_origin_known > 0 and (closing_probe.get("closingEvidenceRows") or 0) > 0)
    return _item(
        task="Part I task 7",
        title="Configurable joint simulator replay with origin-known periodCounts",
        engineering_verified=True,
        real_evidence_ready=real_ready,
        evidence_kind="real_restored_db",
        counts=counts,
        requirements={
            "evaluationWindow": ["2026-12-02", "2026-12-15"],
            "drawsPerForecast": 96,
            "maxSelectionCases": 720,
            "requiresOriginKnownPeriodCounts": True,
            "requiresOriginKnownRevisions": True,
            "jointDefaultEnabled": False,
            "periodFeatureVersion": "quarter-period-1",
        },
        evidence_blockers=blockers,
        integration_blockers=integration,
        next_eligible_validation=(
            "Obtain verified origin-known period evidence/revisions (known_from "
            "<= each replay origin; the 2026-12-21 archive observation is not "
            "visible at 2026-12-02..15 origins) or version a later replay cohort "
            "with strict PIT origins on/after the observation timestamp. Then "
            "rerun joint_validation with periodCounts consumed by the candidate "
            "arms; joint remains inactive."),
        replay_commands=JOINT_COMMANDS,
    )


def _task11_readiness(advanced_probe, integration):
    blockers = []
    if not advanced_probe.get("playerAdvancedRows"):
        blockers.append("PLAYER_ADVANCED_FEATURES_EMPTY")
    if not advanced_probe.get("defaultFeatureVersionRows"):
        blockers.append("DEFAULT_ADVANCED_FEATURE_VERSION_EMPTY")
    if not advanced_probe.get("teamAdvancedRows"):
        blockers.append("TEAM_ADVANCED_FEATURES_EMPTY")
    if not advanced_probe.get("opportunityRows"):
        blockers.append("OPPORTUNITY_FEATURES_EMPTY")
    blockers.append("TRACKING_FIELDS_UNAVAILABLE_FROM_PROVIDER")
    if advanced_probe.get("rawPbpRows"):
        blockers.append("RAW_PBP_RETAINED_IN_DATABASE")
    real_ready = bool(
        advanced_probe.get("playerAdvancedRows")
        and advanced_probe.get("teamAdvancedRows")
        and advanced_probe.get("opportunityRows")
        and not advanced_probe.get("rawPbpRows"))
    return _item(
        task="Part I task 11",
        title="Advanced basketball statistics (compact explanatory features)",
        engineering_verified=True,
        real_evidence_ready=real_ready,
        evidence_kind="real_restored_db",
        counts=advanced_probe,
        requirements=TASK11_REQUIREMENTS,
        evidence_blockers=list(dict.fromkeys(blockers)),
        integration_blockers=integration,
        next_eligible_validation=(
            "Import verified team-level/advanced/opportunity sources under "
            "distinct feature versions and preserve observed availability; "
            "retrospective PBP cache rows are explanatory only and never "
            "activate the default forecast. Tracking fields need an NBA Stats "
            "or equivalent verified feed."),
    )


def _task12_readiness(appearance_counts, closing_probe, integration):
    blockers = []
    if (closing_probe.get("closingEvidenceRows") or 0) == 0:
        blockers.append("NO_CLOSING_EVIDENCE")
    if (appearance_counts.get("closingRows") or 0) == 0:
        blockers.append("NO_CLOSING_ROWS_ON_APPEARANCES")
    if (appearance_counts.get("periodEvidenceRows") or 0) == 0:
        blockers.append("NO_PERIOD_EVIDENCE_ROWS")
    if (appearance_counts.get("revisionPeriodCountRows") or 0) == 0:
        blockers.append("NO_PERIOD_COUNTS_ON_REVISIONS")
    real_ready = bool(
        (closing_probe.get("closingEvidenceRows") or 0) > 0
        and (appearance_counts.get("closingRows") or 0) > 0)
    return _item(
        task="Part I task 12",
        title="Reconciled closing-stint evidence and quarter/period coverage",
        engineering_verified=True,
        real_evidence_ready=real_ready,
        evidence_kind="real_restored_db",
        counts={
            "closing": closing_probe,
            "appearances": {
                "closingRows": appearance_counts.get("closingRows"),
                "closingReconciledRows": appearance_counts.get("closingReconciledRows"),
                "periodEvidenceRows": appearance_counts.get("periodEvidenceRows"),
                "periodCountRows": appearance_counts.get("periodCountRows"),
                "quarterStatusCounts": appearance_counts.get("quarterStatusCounts"),
                "periodCountStatusCounts": appearance_counts.get(
                    "periodCountStatusCounts"),
                "revisionPeriodCountRows": appearance_counts.get(
                    "revisionPeriodCountRows"),
                "revisionClosingRows": appearance_counts.get("revisionClosingRows"),
            },
            "candidateDefaultChangedByReplay": False,
        },
        requirements=TASK12_REQUIREMENTS,
        evidence_blockers=blockers,
        integration_blockers=integration,
        next_eligible_validation=(
            "Run the normal user-requested archive import/refresh with a local "
            "archive-dir on a restored copy to persist closing_evidence, "
            "periodEvidence and periodCounts; then verify profile/forecast "
            "closure consumption and rerun role_validation (default unchanged, "
            "candidate inactive). Keep raw PBP temporary only."),
        replay_commands=ROLE_COMMANDS,
    )


def _advanced_table_probe(db, inputs_names):
    result = {
        "playerAdvancedRows": _table_count(db, "player_advanced_features"),
        "teamAdvancedRows": _table_count(db, "team_advanced_features"),
        "opportunityRows": _table_count(db, "opportunity_features"),
        "defaultFeatureVersionRows": None,
        "featureVersionCounts": {},
        "advancedMetadataKeys": sorted(
            name for name in inputs_names if name.startswith("advanced_features:")),
        "reportEditionPayloadKeys": sorted(
            name for name in inputs_names
            if name.startswith("source_coverage:a11b:report_edition:")),
        "rawPbpTableRows": _table_count(db, "game_events"),
        "rawPbpRows": _table_count(db, "game_events"),
    }
    if _table_exists(db, "player_advanced_features"):
        columns = set(_table_columns(db, "player_advanced_features"))
        if "feature_version" in columns:
            try:
                counts = {
                    str(row[0]): int(row[1]) for row in db.execute(
                        "SELECT feature_version, COUNT(*) FROM "
                        "player_advanced_features GROUP BY feature_version")
                }
                result["featureVersionCounts"] = counts
                result["defaultFeatureVersionRows"] = int(
                    counts.get("advanced-box-pbp-1", 0))
            except sqlite3.Error:
                pass
    if result["rawPbpRows"] is None:
        result["rawPbpTableAvailable"] = False
        result["rawPbpRows"] = 0
    else:
        result["rawPbpTableAvailable"] = True
    return result


def _closing_probe(db, appearance_counts):
    evidence_rows = _table_count(db, "closing_evidence")
    status_counts = {}
    if _table_exists(db, "closing_evidence"):
        columns = set(_table_columns(db, "closing_evidence"))
        if "status" in columns:
            try:
                status_counts = {
                    str(row[0]): int(row[1]) for row in db.execute(
                        "SELECT status, COUNT(*) FROM closing_evidence "
                        "GROUP BY status")
                }
            except sqlite3.Error:
                pass
    try:
        from . import closing
        closing_version = getattr(closing, "CLOSING_VERSION", None)
        feature_version = getattr(closing, "CLOSING_FEATURE_VERSION", None)
    except Exception:
        closing_version = feature_version = None
    input_names = _input_names(db)
    return {
        "closingEvidenceRows": evidence_rows,
        "closingEvidenceStatusCounts": status_counts,
        "closingVersion": closing_version,
        "closingFeatureVersion": feature_version,
        "closingModelInputs": sorted(
            name for name in input_names if name.startswith("closing_model:")),
        "closingRowsOnAppearances": appearance_counts.get("closingRows"),
        "closingReconciledRowsOnAppearances": appearance_counts.get(
            "closingReconciledRows"),
        "periodFeatureVersionDetected": None,
    }


def _calendar_probe(db, provider=None):
    input_names = _input_names(db)
    schedule_input = _input_value(db, "schedule")
    regular_games = 0
    week_numbers = set()
    if isinstance(schedule_input, list) and schedule_input:
        raw = schedule_input[0]
    elif isinstance(schedule_input, dict):
        raw = schedule_input
    else:
        raw = None
    if isinstance(raw, dict):
        for group in ((raw.get("leagueSchedule") or {}).get("gameDates") or []):
            for game in group.get("games") or []:
                if str(game.get("gameId", "")).startswith("002"):
                    regular_games += 1
                    if game.get("weekNumber") is not None:
                        week_numbers.add(int(game["weekNumber"]))
    schedule_revisions = _table_count(db, "schedule_revisions")
    boundary_rows = _table_count(db, "matchup_week_boundaries")
    verified_boundaries = None
    provisional_boundaries = None
    bka_boundaries = None
    if _table_exists(db, "matchup_week_boundaries"):
        columns = set(_table_columns(db, "matchup_week_boundaries"))
        try:
            if "verified" in columns:
                verified_boundaries = int(db.execute(
                    "SELECT COUNT(*) FROM matchup_week_boundaries WHERE verified=1"
                ).fetchone()[0])
            if "source" in columns:
                bka_boundaries = int(db.execute(
                    "SELECT COUNT(*) FROM matchup_week_boundaries "
                    "WHERE source='bka_league_week_span'").fetchone()[0])
            if "verified" in columns:
                provisional_boundaries = int(db.execute(
                    "SELECT COUNT(*) FROM matchup_week_boundaries "
                    "WHERE COALESCE(verified, 0)=0").fetchone()[0])
        except sqlite3.Error:
            pass
    provider = provider if provider is not None else _auto_provider("schedule")
    bka_label = consume_calendar_assignment(
        "bka_league_week_span", False, provider=provider).get("label")
    verified_actual_timing_available = bool(
        schedule_revisions and False)  # revisions do not imply actual tipoffs
    return {
        "contract": "A11a",
        "integrated": any(
            _provider_attr(provider, attr) is not None for attr in (
                "BKA_WEEK_SPAN_SOURCE", "boundary_assignment_source")),
        "scheduleInputAvailable": raw is not None,
        "savedScheduleRegularSeasonGames": regular_games,
        "savedScheduleUniqueWeeks": len(week_numbers),
        "maxSavedScheduleWeek": max(week_numbers) if week_numbers else None,
        "scheduleRevisions": schedule_revisions,
        "matchupBoundaryRows": boundary_rows,
        "verifiedBoundaryRows": verified_boundaries or 0,
        "provisionalBoundaryRows": provisional_boundaries or 0,
        "bkaProvisionalBoundaryRows": bka_boundaries or 0,
        "bkaAssignmentLabel": bka_label,
        "verifiedCalendarAvailable": bool(verified_boundaries),
        "verifiedActualTimingAvailable": verified_actual_timing_available,
        "authoritativeSleeperCalendarAvailable": bool(verified_boundaries),
        "actualTipoffVerifiedRows": 0,
        "requiredCalendarEvidence": (
            "dated Sleeper matchup-week boundaries for the selected league; "
            "BKA week_span observations are provisional-only third-party "
            "timing, and scheduled NBA gameDateTimeUTC is not actual tipoff"),
    }


def _report_editions_probe(db, provider=None):
    input_names = _input_names(db)
    payload_keys = sorted(
        name for name in input_names
        if name.startswith("source_coverage:a11b:report_edition:"))
    editions_stored = 0
    report_dates = set()
    issue_dates = set()
    games = 0
    for key in payload_keys:
        payload = _input_value(db, key)
        if not isinstance(payload, dict):
            continue
        editions_stored += 1
        dates = payload.get("reportDates")
        if isinstance(dates, list):
            report_dates.update(str(d)[:10] for d in dates)
        elif payload.get("reportDate"):
            report_dates.add(str(payload["reportDate"])[:10])
        issued_raw = payload.get("issuedUtc") or payload.get("issued")
        if issued_raw:
            try:
                issue_dates.add(parse_timestamp(issued_raw, "issued").date().isoformat())
            except ValueError:
                pass
        if not issue_dates and payload.get("reportDate"):
            issue_dates.add(str(payload["reportDate"])[:10])
        game_rows = payload.get("games")
        if isinstance(game_rows, (list, dict)):
            games += len(game_rows)
    schedule_game_dates = set()
    schedule_games = 0
    raw = None
    try:
        schedule_input = _input_value(db, "schedule")
        raw = schedule_input[0] if isinstance(schedule_input, list) and schedule_input else schedule_input
        if isinstance(raw, dict):
            for group in ((raw.get("leagueSchedule") or {}).get("gameDates") or []):
                for game in group.get("games") or []:
                    if str(game.get("gameId", "")).startswith("002"):
                        schedule_games += 1
                        day = str(game.get("gameDateEst") or "")[:10]
                        if day:
                            schedule_game_dates.add(day)
    except Exception:
        pass
    covered_schedule_dates = schedule_game_dates & issue_dates if schedule_game_dates else issue_dates
    missing_dates = (
        len(schedule_game_dates - covered_schedule_dates) if schedule_game_dates
        else max(0, 0))
    provider = provider if provider is not None else _auto_provider(
        "injury_report_history")
    coverage = None
    provider_error = None
    coverage_fn = _provider_callable(provider, "coverage_report")
    if coverage_fn is not None:
        try:
            coverage = coverage_fn(db)
        except Exception as error:
            provider_error = f"{type(error).__name__}: {error}"
    result = {
        "contract": "A14",
        "integrated": coverage_fn is not None,
        "storedEditionPayloads": len(payload_keys),
        "editionsStored": editions_stored,
        "editionIssueDates": sorted(issue_dates),
        "reportDatesInPayloads": sorted(report_dates),
        "reportDatesInPayloadCount": len(report_dates),
        "reportDatesCovered": len(covered_schedule_dates),
        "coveredReportDates": sorted(covered_schedule_dates),
        "scheduleGameDates": len(schedule_game_dates),
        "scheduleGames": schedule_games,
        "missingReportDates": missing_dates,
        "historicalSeriesAvailable": bool(
            schedule_game_dates and not missing_dates and editions_stored),
        "providerCoverage": coverage if isinstance(coverage, dict) else None,
        "providerError": provider_error,
        "note": ("edition coverage counts schedule game dates with an edition "
                 "issued that date; reportDates listed in the payload are "
                 "reported separately and one stored pregame edition is not a "
                 "historical series"),
    }
    if isinstance(coverage, dict):
        # Normalize common A14b coverage keys without duplicating its logic.
        summary = coverage.get("summary") if isinstance(
            coverage.get("summary"), dict) else coverage
        for source_key, target in (
                ("editions", "providerEditions"),
                ("editionCount", "providerEditions"),
                ("reportDatesCovered", "providerReportDatesCovered")):
            if source_key in summary and summary[source_key] is not None:
                result[target] = summary[source_key]
        if "missingReportDates" in summary and isinstance(
                summary["missingReportDates"], (list, int)):
            value = summary["missingReportDates"]
            result["providerMissingReportDates"] = (
                len(value) if isinstance(value, list) else int(value))
    return result


def _prospective_decision_readiness(db, *, league=None, roster=None,
                                    providers=None):
    provider = _resolve_provider(providers, "A18a", "lock_in")
    integrated = _provider_callable(provider, "decision_selection_report") is not None
    counts = {
        "lockInDecisionRows": _table_count(db, "lock_in_decisions"),
        "lockInDecisionResultRows": _table_count(db, "lock_in_decision_results"),
        "decisionEvidenceRows": _table_count(db, "lock_in_decision_evidence"),
        "evidenceRecordRows": _table_count(db, "lock_in_evidence_records"),
        "verifiedEvidenceRecordRows": None,
        "unverifiedEvidenceRecordRows": None,
    }
    if _table_exists(db, "lock_in_evidence_records"):
        try:
            rows = db.execute(
                "SELECT verified, verification_status FROM lock_in_evidence_records"
            ).fetchall()
        except sqlite3.OperationalError:
            rows = []
        counts["verifiedEvidenceRecordRows"] = sum(
            1 for row in rows
            if row[0] and row[1] == "independently_verified")
        counts["unverifiedEvidenceRecordRows"] = len(rows) - (
            counts["verifiedEvidenceRecordRows"] or 0)
    decisions = []
    list_error = None
    list_fn = _provider_callable(provider, "list_decisions")
    if _table_exists(db, "lock_in_decisions") and list_fn is not None:
        try:
            listed = list_fn(db, league=league, roster=roster)
            decisions = list(listed.get("decisions") or [])
        except Exception as error:
            list_error = f"{type(error).__name__}: {error}"
    elif _table_exists(db, "lock_in_decisions"):
        try:
            rows = db.execute(
                "SELECT decision_id, league_id, roster_id, player_id, week, "
                "decision_at, score_to_beat, score_source, eligibility_source "
                "FROM lock_in_decisions ORDER BY decision_at, decision_id").fetchall()
            decisions = [{
                "decisionId": str(row[0]), "leagueId": str(row[1]),
                "rosterId": str(row[2]), "playerId": str(row[3]),
                "week": row[4], "decisionAt": row[5],
                "scoreToBeat": row[6], "scoreSource": row[7],
                "eligibilitySource": row[8],
            } for row in rows]
        except sqlite3.Error as error:
            list_error = f"{type(error).__name__}: {error}"
    normalized = []
    class_counts = Counter()
    verification_counts = Counter()
    game_set_probe = _resolve_provider(providers, "A19a", "game_sets")
    game_set_counts = Counter()
    for decision in decisions:
        item = consume_decision_evidence(decision, provider=provider)
        normalized.append(item)
        class_counts[str(item.get("evidenceClass") or "legacy_unverified")] += 1
        verification_counts[str(item.get("verificationStatus") or "legacy_unverified")] += 1
        if item.get("missingEvidenceFields") and integrated:
            pass
        if game_set_probe is not None:
            coverage = consume_game_set_coverage(decision, provider=game_set_probe)
            game_set_counts[str(coverage.get("coverageStatus") or "unavailable")] += 1
    prospective_eligible = sum(1 for item in normalized
                               if item.get("prospectiveEligible"))
    excluded = sum(1 for item in normalized if item.get("syntheticOrExcluded"))
    authoritative_eligible = sum(
        1 for item in normalized
        if item.get("genuineAuthoritativeProspective"))
    selection = None
    selection_fn = _provider_callable(provider, "decision_selection_report")
    if integrated and decisions and selection_fn is not None:
        try:
            selection = selection_fn(decisions)
        except Exception:
            selection = None
    reason_counts = Counter()
    for decision in decisions:
        latest = decision.get("latestResult")
        if isinstance(latest, dict) and latest.get("reason"):
            reason_counts[str(latest.get("reason"))] += 1
    # A18c authoritative prospective sample analysis (consumes A18a evidence,
    # A18b outcomes and A19a coverage; excludes retrospective/self-reported/
    # fixture/synthetic/legacy rows and deduplicates repeated/roster outcomes).
    try:
        from . import prospective_sample as _prospective_sample
        analysis = _prospective_sample.analyze_decisions(
            decisions, db=db,
            requirements=DECISION_REQUIREMENTS["formProspectiveSample"])
        prospect = analysis["summary"]
    except Exception as error:  # noqa: BLE001 - explicit integration blocker
        prospect = {
            "version": "a18c-prospective-sample-unavailable",
            "error": f"{type(error).__name__}: {error}",
            "totalDecisions": len(decisions),
            "preOutcomeEligibility": {
                "authoritativePreOutcomeEligibleDecisions": 0},
            "authoritativeSample": {
                "distinctWeeklyEvents": 0, "distinctPlayers": 0,
                "distinctWeeks": [], "distinctWeekCount": 0,
                "distinctSingleGameCases": 0, "sufficient": False,
            },
            "sample": {
                "sufficient": False,
                "blocker": "INSUFFICIENT_PROSPECTIVE_EVIDENCE",
                "required": DECISION_REQUIREMENTS["formProspectiveSample"],
                "blockers": ["PROSPECTIVE_SAMPLE_ANALYSIS_UNAVAILABLE",
                             "INSUFFICIENT_PROSPECTIVE_EVIDENCE"],
            },
            "blockers": ["PROSPECTIVE_SAMPLE_ANALYSIS_UNAVAILABLE",
                         "INSUFFICIENT_PROSPECTIVE_EVIDENCE"],
            "provenanceCounts": {},
            "sampleGroups": {},
            "verifiedCoverage": {},
        }
    authoritative = int(prospect.get("preOutcomeEligibility", {}).get(
        "authoritativePreOutcomeEligibleDecisions", 0))
    auth_sample = prospect.get("authoritativeSample") or {}
    graded_weekly = int(auth_sample.get("distinctWeeklyEvents") or 0)
    distinct_players = {
        str(item.get("playerId"))
        for item in auth_sample.get("gradedWeeklyEvents") or []
        if isinstance(item, dict) and item.get("playerId") is not None}
    weeks = set(str(week) for week in (auth_sample.get("distinctWeeks") or []))
    single_game = int(auth_sample.get("distinctSingleGameCases") or 0)
    sufficient = bool((prospect.get("sample") or {}).get("sufficient"))
    blockers = list(prospect.get("blockers") or [])
    if counts["lockInDecisionRows"] == 0 and not decisions:
        blockers.extend(["NO_REAL_RECORDED_DECISIONS",
                         "INSUFFICIENT_PROSPECTIVE_EVIDENCE"])
    if decisions and authoritative == 0:
        blockers.append("NO_INDEPENDENTLY_VERIFIED_CONTEMPORANEOUS_DECISIONS")
    if not sufficient:
        blockers.append("INSUFFICIENT_PROSPECTIVE_EVIDENCE")
    blockers = list(dict.fromkeys(blockers))
    sample = dict(prospect.get("sample") or {})
    sample.setdefault("sufficient", sufficient)
    sample.setdefault(
        "blocker", None if sufficient else "INSUFFICIENT_PROSPECTIVE_EVIDENCE")
    sample.setdefault("required", DECISION_REQUIREMENTS["formProspectiveSample"])
    sample["blockers"] = blockers
    return {
        "contractIntegrated": integrated,
        "decisionEvidenceVersion": _provider_attr(provider, "EVIDENCE_VERSION"),
        "prospectiveSampleVersion": prospect.get("version"),
        "listError": list_error,
        "tables": counts,
        "decisionCount": len(decisions),
        "authoritativeProspectiveEligibleCount": authoritative,
        "preOutcomeAuthoritativeEligibleCount": authoritative,
        "reportedAuthoritativeProspectiveEligibleCount": authoritative_eligible,
        "prospectiveEligibleCount": prospective_eligible,
        "excludedCount": excluded,
        "assertionOnlyCount": (prospect.get("assertionOnly") or {}).get(
            "totalDecisions", 0),
        "evidenceClassCounts": dict(sorted(class_counts.items())),
        "verificationStatusCounts": dict(sorted(verification_counts.items())),
        "prospectiveCategoryCounts": prospect.get("provenanceCounts") or {},
        "sampleGroups": prospect.get("sampleGroups") or {},
        "verifiedCoverage": prospect.get("verifiedCoverage") or {},
        "decisionSelection": selection,
        "gameSetCoverageCounts": dict(sorted(game_set_counts.items())),
        "gradedWeeklyCount": graded_weekly,
        "authoritativeGradedWeeklyCount": graded_weekly,
        "reportedGradedWeeklyCount": int((prospect.get("reportedSample") or {}).get(
            "distinctWeeklyEvents", 0) or 0),
        "gradedWeeklyDistinctPlayers": len(distinct_players),
        "gradedWeeklyWeeks": sorted(weeks),
        "gradedWeeklyWeekCount": len(weeks),
        "singleGameGradedCount": single_game,
        "authoritativeSingleGameGradedCount": single_game,
        "reasonCounts": dict(sorted(reason_counts.items())),
        "sample": sample,
        "authoritativeSample": auth_sample,
        "prospectiveSample": prospect,
        "blockers": blockers,
        "decisions": normalized[:50],
    }


def _task_prospective_decisions(decisions_probe, integration):
    return _item(
        task="Part I prospective decision evidence",
        title="Genuine Lock-In decisions with independently verified evidence",
        engineering_verified=True,
        real_evidence_ready=bool(
            decisions_probe["authoritativeProspectiveEligibleCount"] > 0
            and decisions_probe["sample"]["sufficient"]),
        evidence_kind="real_restored_db",
        counts={
            "tables": decisions_probe["tables"],
            "decisionCount": decisions_probe["decisionCount"],
            "authoritativeProspectiveEligibleCount":
                decisions_probe["authoritativeProspectiveEligibleCount"],
            "prospectiveEligibleCount": decisions_probe["prospectiveEligibleCount"],
            "excludedCount": decisions_probe["excludedCount"],
            "assertionOnlyCount": decisions_probe.get(
                "assertionOnlyCount", 0),
            "prospectiveSampleVersion": decisions_probe.get(
                "prospectiveSampleVersion"),
            "prospectiveCategoryCounts": decisions_probe.get(
                "prospectiveCategoryCounts") or {},
            "sampleGroups": decisions_probe.get("sampleGroups") or {},
            "verifiedCoverage": decisions_probe.get("verifiedCoverage") or {},
            "reportedGradedWeeklyCount": decisions_probe.get(
                "reportedGradedWeeklyCount", 0),
            "evidenceClassCounts": decisions_probe["evidenceClassCounts"],
            "verificationStatusCounts": decisions_probe["verificationStatusCounts"],
            "gameSetCoverageCounts": decisions_probe["gameSetCoverageCounts"],
            "gradedWeeklyCount": decisions_probe["gradedWeeklyCount"],
            "gradedWeeklyDistinctPlayers":
                decisions_probe["gradedWeeklyDistinctPlayers"],
            "gradedWeeklyWeekCount": decisions_probe["gradedWeeklyWeekCount"],
            "singleGameGradedCount": decisions_probe["singleGameGradedCount"],
            "sample": decisions_probe["sample"],
            "decisionSelection": decisions_probe["decisionSelection"],
            "fixtureRecordsCountedAsEvidence": False,
        },
        requirements=DECISION_REQUIREMENTS,
        evidence_blockers=decisions_probe["blockers"],
        integration_blockers=integration,
        next_eligible_validation=(
            "Keep recording genuine decisions with honest claimed and actual "
            "record times; attach only independently dated authoritative "
            "evidence observed before the relevant cutoff via "
            "lock-in import-evidence/attach-evidence. Never import shared "
            "fixtures or self-asserted source labels as authoritative evidence. "
            "Require the predeclared prospective sample before any form gate."),
    )


def _scorecard_probe(db, league, roster=None):
    result = {"recordCount": 0, "expiredDraws": 0, "expiredDrawInputs": 0,
              "metricsStatus": None, "drawsStatus": None, "models": 0,
              "attainmentCoverage": None, "customThresholdStatus": None,
              "pendingFinalsExcluded": None, "unmatchedFinals": None,
              "statusZeroExcluded": None, "nonAppearancesExcluded": None,
              "distributionEvidenceComplete": None, "error": None}
    if not league:
        result["error"] = "NO_LEAGUE_AVAILABLE"
        return result
    try:
        from . import scorecard, evaluation
        report = scorecard.scorecard(db, str(league), roster=roster)
        result.update({
            "recordCount": report.get("recordCount", 0),
            "expiredDraws": report.get("expiredDraws", 0),
            "expiredDrawInputs": report.get("expiredDrawInputs", 0),
            "metricsStatus": report.get("metricsStatus"),
            "drawsStatus": report.get("drawsStatus"),
            "models": len(report.get("models") or []),
            "pendingFinalsExcluded": report.get("pendingFinalsExcluded"),
            "unmatchedFinals": report.get("unmatchedFinals"),
            "statusZeroExcluded": report.get("statusZeroExcluded"),
            "nonAppearancesExcluded": report.get("nonAppearancesExcluded"),
            "distributionEvidenceComplete": report.get("distributionEvidenceComplete"),
            "thresholds": len(report.get("thresholds") or []),
        })
        evaluation_report = evaluation.evaluate(
            db, str(league), roster=roster)
        result["evaluation"] = {
            "metricsStatus": evaluation_report.get("metricsStatus"),
            "records": sum(
                int((model or {}).get("playedGames") or
                    (model or {}).get("recordCount") or 0)
                for model in evaluation_report.get("models") or []),
            "models": len(evaluation_report.get("models") or []),
            "expiredDraws": evaluation_report.get("expiredDraws", 0),
            "drawsComplete": evaluation_report.get("drawsComplete"),
            "fullDrawsRetained": evaluation_report.get("fullDrawsRetained"),
            "pendingFinalsExcluded": evaluation_report.get("pendingFinalsExcluded"),
            "unmatchedFinals": evaluation_report.get("unmatchedFinals"),
            "statusZeroExcluded": evaluation_report.get("statusZeroExcluded"),
            "customThresholdStatus": (
                (evaluation_report.get("customThreshold") or {}).get("status")),
        }
        result["customThresholdStatus"] = result["evaluation"]["customThresholdStatus"]
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def _invariants(db, tables, snapshots):
    warnings = []
    try:
        from . import model
        default_model = model.VERSION
    except Exception:
        default_model = None
    try:
        from . import joint
        joint_enabled = bool(getattr(joint, "DEFAULT_ENABLED", False))
    except Exception:
        joint_enabled = None
    try:
        from . import retention
        pruning_default_off = retention.resolve_retention_days(env={}) is None
        try:
            pruning_effective = retention.resolve_retention_days()
        except Exception as error:
            pruning_effective = None
            warnings.append(f"RETENTION_ENV_INVALID: {error}")
    except Exception:
        pruning_default_off = None
        pruning_effective = None
    try:
        from . import lock_in, thresholds
        rule = getattr(lock_in, "RULE", None)
        tie_rule = getattr(lock_in, "TIE_RULE", None)
        operator = getattr(thresholds, "OPERATOR", None)
    except Exception:
        rule = tie_rule = operator = None
    latest = snapshots[-1] if snapshots else {}
    scoring = latest.get("scoringVersion")
    raw_pbp = tables.get("game_events")
    return {
        "defaultModelVersion": default_model,
        "defaultModelUnchanged": default_model == "quarter-role-closing-6",
        "jointDefaultEnabled": joint_enabled,
        "jointCandidateInactive": joint_enabled is False,
        "pruningDefaultOff": bool(pruning_default_off),
        "pruningEffectiveDays": pruning_effective,
        "refreshPolicy": "user_requested_only",
        "refreshPerformedByReadiness": False,
        "strictLockInRule": rule,
        "strictLockInTieRule": tie_rule,
        "strictLockInRuleUnchanged": rule == "FPTS > scoreToBeat",
        "attainmentOperator": operator,
        "attainmentInclusive": operator == ">=",
        "officialStatusZeroRule": (
            "Doubtful/Out remain official status-zero with zero draws and are "
            "never selected as played-game eligible draws"),
        "scoringVersionLatestSnapshot": scoring,
        "scoringVersionUnchanged": (scoring == "37f110a6426b573b")
        if scoring else None,
        "rawPbpRowsInDatabase": raw_pbp or 0,
        "rawPbpRetainedInDatabase": bool(raw_pbp),
        "rawPbpPolicy": "temporary_only",
        "noActivationPerformed": True,
        "noDefaultsChanged": True,
        "warnings": warnings,
    }


def _integration_blockers(contracts, keys):
    output = []
    for key in keys:
        entry = contracts.get(key) or {}
        if not entry.get("integrated"):
            output.append(entry.get("reason") or f"{key}_CONTRACT_NOT_INTEGRATED")
    return list(dict.fromkeys(output))


def build_readiness_report(db_or_path, *, league=None, roster=None, now=None,
                           archive_dir=None, shared_dir=None, providers=None,
                           classify_sample=0,
                           evidence_label="real_restored_db_readiness_summary"):
    """Build the complete JSON-safe Part I readiness report (read-only).

    ``evidence_label`` must be changed for synthetic/test fixture databases so
    engineering verification is never mislabeled as a genuine restored store.
    """
    close_db = False
    if isinstance(db_or_path, sqlite3.Connection):
        db = db_or_path
    else:
        db = connect_readonly(db_or_path)
        close_db = True
    try:
        db_path = _database_path(db)
        db_hash = _sha256_file(db_path) if db_path and Path(db_path).exists() else None
        db_size = Path(db_path).stat().st_size if db_path and Path(db_path).exists() else None
        generated_at = utc_now_text(now)
        tables = _table_counts(db)
        inputs_names = _input_names(db)
        snapshots = _scan_snapshots(db)
        if league is None and snapshots:
            stored_leagues = sorted({
                str(item.get("league")) for item in snapshots
                if item.get("league") not in (None, "")})
            league = stored_leagues[0] if len(stored_leagues) == 1 else None
        if roster is None and snapshots and league is not None:
            league_snapshots = [item for item in snapshots
                                if str(item.get("league")) == str(league)]
            if league_snapshots:
                roster = league_snapshots[-1].get("roster")
        contracts = contract_matrix(db, shared_dir=shared_dir, providers=providers)
        contract_map = contracts["contracts"]
        calendar = _calendar_probe(
            db, provider=_resolve_provider(providers, "A11a", "schedule"))
        appearance_counts, current_rows, revision_rows = _scan_appearances(db)
        origins = [
            "2026-11-30T00:00:00+00:00",
            "2026-12-01T00:00:00+00:00",
            "2026-12-02T00:00:00+00:00",
            "2026-12-15T00:00:00+00:00",
            "2026-12-17T10:27:02+00:00",
        ]
        if generated_at not in origins:
            origins.append(generated_at)
        origin_resolution = {}
        for origin in origins:
            try:
                summary = _resolve_at_origin(current_rows, revision_rows, origin)
            except Exception as error:
                summary = {"error": f"{type(error).__name__}: {error}"}
            origin_resolution[origin] = summary
        # Consume A13a resolver for a representative origin when integrated.
        revision_provider = _resolve_provider(providers, "A13a", "revision_store")
        revision_api = {
            "contract": "A13a",
            "integrated": _provider_callable(
                revision_provider, "resolve_at") is not None,
            "version": _provider_attr(revision_provider, "CONTRACT_VERSION"),
            "sampleOrigin": origins[-2],
        }
        if revision_api["integrated"]:
            try:
                consumed = consume_revisions(
                    db, parse_timestamp(origins[-2]),
                    provider=revision_provider)
                revision_api["sampleResolution"] = {
                    key: consumed.get(key) for key in (
                        "rows", "playedRows", "quarterRows", "periodCountRows",
                        "closingRows", "origin")
                }
            except Exception as error:
                revision_api["error"] = f"{type(error).__name__}: {error}"
        report_editions = _report_editions_probe(
            db, provider=_resolve_provider(
                providers, "A14", "injury_report_history"))
        advanced_probe = _advanced_table_probe(db, inputs_names)
        closing_probe = _closing_probe(db, appearance_counts)
        revision_probe = _saved_revision_probe(db, league, roster, snapshots)
        scorecard_probe = _scorecard_probe(db, league, roster)
        threshold_probe = _threshold_probe(db, revision_probe, scorecard_probe)
        lead_probe = _lead_probe(db, league, roster, providers=providers)
        decisions_probe = _prospective_decision_readiness(
            db, league=league, roster=roster, providers=providers)
        # Optional real-data sample through the A17a classifier.
        result_evidence_probe = {
            "contractIntegrated": _contract_callable(
                providers, "A17a", "result_evidence", "classify_result") is not None,
            "classifierVersion": _provider_attr(
                _resolve_provider(providers, "A17a", "result_evidence"),
                "CLASSIFIER_VERSION"),
            "sampleClassified": 0,
            "sampleResultStateCounts": {},
            "sampleAuthoritativeCount": 0,
            "sampleKind": "real_restored_db_appearance_sample" if classify_sample else "not_run",
        }
        if classify_sample and result_evidence_probe["contractIntegrated"]:
            weights = None
            try:
                from . import form_replay
                config = form_replay.load_snapshot_config(
                    db, league=league, roster=roster) or {}
                weights = config.get("scoringWeights")
            except Exception:
                weights = None
            sample_records = []
            for game, player, body, known_from in db.execute(
                    "SELECT game,player,body,known_from FROM appearances LIMIT ?",
                    (int(classify_sample),)):
                row = _unpack_body(body)
                if isinstance(row, dict):
                    sample_records.append({**row, "observedAt": known_from})
            summary = summarize_result_evidence(
                sample_records, scoring_weights=weights,
                provider=_resolve_provider(providers, "A17a", "result_evidence"))
            result_evidence_probe.update({
                "sampleClassified": summary["records"],
                "sampleResultStateCounts": summary["resultStateCounts"],
                "sampleReasonCounts": summary["reasonCounts"],
                "sampleAuthoritativeCount": summary["authoritativeCount"],
            })

        # Active contract-consumption probes (synthetic canonical inputs only;
        # never counted as real evidence).
        contract_probes = {}
        if contract_map["A01a"]["integrated"]:
            contract_probes["A01a_cutoff_valid"] = consume_pit_cutoff(
                "2026-11-15", "2026-12-01T00:00:00+00:00",
                target_date="2026-12-01",
                provider=_resolve_provider(providers, "A01a", "replay_origin"))
        else:
            contract_probes["A01a_cutoff_valid"] = {
                "integrated": False,
                "valid": None,
                "reason": "A01A_CONTRACT_NOT_INTEGRATED",
            }
        if contract_map["A11a"]["integrated"]:
            contract_probes["A11a_bka_provisional_label"] = (
                consume_calendar_assignment(
                    "bka_league_week_span", False,
                    provider=_resolve_provider(providers, "A11a", "schedule")))
        else:
            contract_probes["A11a_bka_provisional_label"] = {
                "integrated": False,
                "reason": "A11A_CONTRACT_NOT_INTEGRATED",
            }
        if contract_map["A18a"]["integrated"]:
            selection_fn = _provider_callable(
                _resolve_provider(providers, "A18a", "lock_in"),
                "decision_selection_report")
            try:
                selection_probe = selection_fn([]) if selection_fn else None
                contract_probes["A18a_empty_selection"] = {
                    "integrated": True, "available": True,
                    "summary": selection_probe,
                }
            except Exception as error:
                contract_probes["A18a_empty_selection"] = {
                    "integrated": True, "available": False,
                    "error": f"{type(error).__name__}: {error}",
                }
        else:
            contract_probes["A18a_empty_selection"] = {
                "integrated": False,
                "reason": "A18A_CONTRACT_NOT_INTEGRATED",
            }
        if contract_map["A19a"]["integrated"]:
            contract_probes["A19a_contract_capabilities"] = {
                "integrated": True,
                "schemaVersion": contract_map["A19a"].get("detectedVersion"),
                "available": consume_game_set_coverage(
                    None, provider=_resolve_provider(
                        providers, "A19a", "game_sets")).get("integrated"),
            }
        else:
            contract_probes["A19a_contract_capabilities"] = {
                "integrated": False,
                "reason": "A19A_CONTRACT_NOT_INTEGRATED",
            }
        if contract_map["A17a"]["integrated"]:
            contract_probes["A17a_contract_capabilities"] = {
                "integrated": True,
                "classifierVersion": contract_map["A17a"].get("detectedVersion"),
                "sampleClassified": result_evidence_probe.get(
                    "sampleClassified", 0),
            }
        else:
            contract_probes["A17a_contract_capabilities"] = {
                "integrated": False,
                "reason": "A17A_CONTRACT_NOT_INTEGRATED",
            }
        if contract_map["A02a"]["integrated"]:
            coverage_fn = _provider_callable(
                _resolve_provider(providers, "A02a", "periods"),
                "period_coverage_summary")
            try:
                contract_probes["A02a_period_coverage_summary"] = {
                    "integrated": True,
                    "available": True,
                    "summary": coverage_fn([]) if coverage_fn else None,
                }
            except Exception as error:
                contract_probes["A02a_period_coverage_summary"] = {
                    "integrated": True, "available": False,
                    "error": f"{type(error).__name__}: {error}",
                }
        else:
            contract_probes["A02a_period_coverage_summary"] = {
                "integrated": False,
                "reason": "A02A_CONTRACT_NOT_INTEGRATED",
            }
        if contract_map["A14"]["integrated"]:
            contract_probes["A14_coverage_report"] = {
                "integrated": True,
                "providerCoverageAvailable": (
                    report_editions.get("providerCoverage") is not None),
                "providerError": report_editions.get("providerError"),
            }
        else:
            contract_probes["A14_coverage_report"] = {
                "integrated": False,
                "reason": "A14_CONTRACT_NOT_INTEGRATED",
            }
        if contract_map["A13a"]["integrated"]:
            contract_probes["A13a_revision_sample"] = revision_api
        else:
            contract_probes["A13a_revision_sample"] = {
                "integrated": False,
                "reason": "A13A_CONTRACT_NOT_INTEGRATED",
            }
        if contract_map["A11b"]["integrated"]:
            contract_probes["A11b_module_capabilities"] = {
                "integrated": True,
                "advancedFeatureRows": advanced_probe.get("playerAdvancedRows"),
                "reportEditionPayloads": len(
                    advanced_probe.get("reportEditionPayloadKeys") or []),
            }
        else:
            contract_probes["A11b_module_capabilities"] = {
                "integrated": False,
                "reason": "A11B_CONTRACT_NOT_INTEGRATED",
            }
        if contract_map["A03b"]["integrated"]:
            contract_probes["A03b_provider_classes"] = {
                "integrated": True,
                "productionProvider": _provider_attr(
                    _resolve_provider(providers, "A03b", "replay_origin"),
                    "ReleasedProductionComparatorProvider") is not None,
                "fixtureProvider": _provider_attr(
                    _resolve_provider(providers, "A03b", "replay_origin"),
                    "FixtureReleasedComparatorProvider") is not None,
            }
        else:
            contract_probes["A03b_provider_classes"] = {
                "integrated": False,
                "reason": "A03B_CONTRACT_NOT_INTEGRATED",
            }

        # Item integration blockers derived from absent shared contracts.
        items = {}
        form_integration = _integration_blockers(contract_map, [
            "A01a", "A17a", "A18a", "A19a"])
        items["task1Form"] = _form_readiness(
            db, decisions_probe, providers=providers,
            integration=form_integration, league=league, roster=roster)
        items["task4Scorecard"] = _scorecard_readiness(
            db, league, scorecard_probe, revision_probe, threshold_probe,
            _integration_blockers(contract_map, ["A17a", "A13a"]))
        items["task6AbsencePilot"] = _task6_readiness(
            db, archive_dir, report_editions,
            _integration_blockers(contract_map, ["A14", "A11b", "A01a"]),
            report_provider=None)
        items["task7JointSimulator"] = _task7_readiness(
            appearance_counts, origin_resolution, closing_probe,
            advanced_probe, calendar,
            _integration_blockers(contract_map, ["A01a", "A02a", "A13a", "A11a"]))
        items["task11Advanced"] = _task11_readiness(
            advanced_probe,
            _integration_blockers(contract_map, ["A11b", "A01a"]))
        items["task12Closing"] = _task12_readiness(
            appearance_counts, closing_probe,
            _integration_blockers(contract_map, ["A02a", "A13a"]))
        items["task13Thresholds"] = _task13_readiness(
            threshold_probe,
            _integration_blockers(contract_map, ["A17a", "A13a"]))
        items["task14LeadTimeCalibration"] = _task14_readiness(
            lead_probe, calendar,
            _integration_blockers(contract_map, ["A01a", "A13a", "A11a"]))
        items["prospectiveDecisionEvidence"] = _task_prospective_decisions(
            decisions_probe,
            _integration_blockers(contract_map, ["A18a", "A19a", "A17a"]))

        replay_readiness = {
            "formReplay": {
                "module": "fantasy_projections.form_replay",
                "entrypoint": "python -m fantasy_projections.form_replay --db <restored.db> --blocks primary_untouched_holdout retrospective_audit --output <report.json>",
                "predeclaration": _predeclaration_status(),
                "primaryHoldoutBlock": list(FORM_HOLDOUT),
                "genuineDecisionCount": decisions_probe["decisionCount"],
                "holdoutOutcomeRows": form_holdout_evidence(
                    db, league=league, roster=roster).get(
                    "playedOutcomeRows"),
                "expectedGateOutcome": (
                    "INSUFFICIENT_SAMPLE_OR_UNTOUCHED_HOLDOUT_UNAVAILABLE"
                    if not decisions_probe["sample"]["sufficient"]
                    else "GATE_RUN_REQUIRED"),
                "replayCommand": FORM_COMMANDS[0],
            },
            "absencePilot": {
                "module": "fantasy_projections.absence_pilot",
                "entrypoint": "python -m fantasy_projections.absence_pilot --db <restored.db> --archive-dir <parquet-dir>",
                "predeclaredVersion": ABSENCE_REQUIREMENTS["version"],
                "handoffHooksAvailable": [
                    "report_provider", "verification_provider",
                    "schedule_provider", "history_provider",
                    "baseline_forecast", "role_prior_provider",
                ],
                "status": items["task6AbsencePilot"]["counts"]["gateReason"],
                "replayCommand": ABSENCE_COMMANDS[0],
            },
            "leadCalibrationReplay": {
                "module": "fantasy_projections.lead_calibration_replay",
                "entrypoint": "python -m fantasy_projections.lead_calibration_replay --db <restored.db>",
                "authoritative": False,
                "savedRevisionCases": lead_probe.get("selectedRowCount", 0),
                "task5CorrectedReplayHarnessIntegrated": contract_map["A01a"]["integrated"],
                "status": "diagnostic_non_authoritative_evidence_pending",
                "replayCommand": LEAD_COMMANDS[0],
            },
            "jointValidation": {
                "module": "fantasy_projections.joint_validation",
                "entrypoint": "python -m fantasy_projections.joint_validation --db <restored.db>",
                "defaultEnabled": False,
                "originKnownPeriodCountsAtReplayOrigins": items[
                    "task7JointSimulator"]["counts"].get(
                        "replayOriginKnownPeriodCounts"),
                "status": "candidate_inactive_evidence_pending",
                "replayCommand": JOINT_COMMANDS[0],
            },
            "roleValidation": {
                "module": "fantasy_projections.role_validation",
                "entrypoint": "python -m fantasy_projections.role_validation --db <restored.db>",
                "closingEvidenceRows": closing_probe["closingEvidenceRows"],
                "status": "candidate_inactive_evidence_pending",
                "replayCommand": ROLE_COMMANDS[0],
            },
            "opportunityValidation": {
                "module": "fantasy_projections.opportunity_validation",
                "entrypoint": "python -m fantasy_projections.opportunity_validation --db <restored.db>",
                "opportunityFeatureRows": advanced_probe["opportunityRows"],
                "status": "unavailable_empty_feature_table",
                "replayCommand": OPPORTUNITY_COMMANDS[0],
            },
            "weeklyValidation": {
                "module": "fantasy_projections.weekly_validation",
                "entrypoint": "python -m fantasy_projections.weekly_validation --db <restored.db>",
                "verifiedCalendarAvailable": calendar["verifiedCalendarAvailable"],
                "status": "schedule_grouping_provisional_evidence_pending",
                "replayCommand": WEEKLY_COMMANDS[0],
            },
            "releasedComparator": {
                "contractIntegrated": contract_map["A03b"]["integrated"],
                "providerClasses": ["ReleasedProductionComparatorProvider",
                                    "FixtureReleasedComparatorProvider"],
                "note": "A03b provider interface is additive; fixture stub is non-production and never passes the real comparator gate.",
            },
        }

        item_statuses = {}
        all_evidence_blockers = []
        all_integration_blockers = []
        for name, item in items.items():
            item_statuses[name] = {
                "status": item["status"],
                "engineeringVerified": item["engineeringVerified"],
                "realEvidenceReady": item["realEvidenceReady"],
                "evidenceBlockers": item["evidenceBlockers"],
                "integrationBlockers": item["integrationBlockers"],
            }
            all_evidence_blockers.extend(item["evidenceBlockers"])
            all_integration_blockers.extend(item["integrationBlockers"])
        invariants = _invariants(db, tables, snapshots)
        if evidence_label != "real_restored_db_readiness_summary":
            for item in items.values():
                item["evidenceKind"] = evidence_label
        report = {
            "schemaVersion": SCHEMA_VERSION,
            "reportVersion": REPORT_VERSION,
            "contractVersion": CONTRACT_VERSION,
            "fixtureVersion": FIXTURE_VERSION,
            "generatedAt": generated_at,
            "evidenceKind": evidence_label,
            "notFixtureEvidence": evidence_label == "real_restored_db_readiness_summary",
            "database": {
                "path": db_path,
                "sizeBytes": db_size,
                "sha256": db_hash,
                "readOnlyProbe": True,
                "leagueId": league,
                "rosterId": roster,
                "tables": tables,
                "inputNames": inputs_names,
                "snapshotCount": len(snapshots),
                "snapshots": snapshots,
            },
            "contracts": contracts,
            "invariants": invariants,
            "items": items,
            "itemStatuses": item_statuses,
            "replayReadiness": replay_readiness,
            "revisionResolver": revision_api,
            "resultEvidenceProbe": result_evidence_probe,
            "contractProbes": contract_probes,
            "summary": {
                "itemCount": len(items),
                "realEvidenceReadyItems": [
                    name for name, item in items.items()
                    if item["realEvidenceReady"]],
                "engineeringVerifiedItems": [
                    name for name, item in items.items()
                    if item["engineeringVerified"]],
                "pendingItems": [
                    name for name, item in items.items()
                    if not item["realEvidenceReady"]],
                "evidenceBlockers": sorted(set(all_evidence_blockers)),
                "integrationBlockers": sorted(set(all_integration_blockers)),
                "contractsIntegrated": contracts["integrated"],
                "contractsMissing": contracts["missing"],
                "pruningDefaultOff": invariants["pruningDefaultOff"],
                "refreshPerformed": False,
                "noActivation": True,
                "noDefaultsChanged": True,
                "rawPbpRetainedInDatabase": invariants[
                    "rawPbpRetainedInDatabase"],
                "retrospectiveReplayLabeledUntouched": False,
                "fixtureEvidenceCountedAsReal": False,
            },
            "reproductionCommands": {
                "readiness": (
                    "python -m fantasy_projections --db <restored.db> "
                    "part-i-readiness --league 1411448359499075584 --roster 7 "
                    "--shared-dir <shared-contract-dir> --output <summary.json>"),
                "standaloneReadiness": (
                    "python -m fantasy_projections.readiness --db <restored.db> "
                    "--league 1411448359499075584 --roster 7 --output <summary.json>"),
                "scorecardLookupRoutes": SCORECARD_COMMANDS,
                "replays": {
                    "form": FORM_COMMANDS,
                    "absence": ABSENCE_COMMANDS,
                    "lead": LEAD_COMMANDS,
                    "joint": JOINT_COMMANDS,
                    "role": ROLE_COMMANDS,
                    "opportunity": OPPORTUNITY_COMMANDS,
                    "weekly": WEEKLY_COMMANDS,
                },
            },
        }
        return _jsonable(report)
    finally:
        if close_db:
            db.close()


def _contract_callable(providers, key, module_name, attr):
    provider = _resolve_provider(providers, key, module_name)
    return _provider_callable(provider, attr)


def _predeclaration_status():
    try:
        from . import form_replay
        path = Path(__file__).resolve().parent.parent / form_replay.PREDECLARATION_PATH
        exists = path.exists()
        observed = _sha256_file(path) if exists else None
        return {
            "path": form_replay.PREDECLARATION_PATH,
            "resolvedPath": str(path),
            "exists": exists,
            "expectedSha256": form_replay.PREDECLARATION_SHA256,
            "observedSha256": observed,
            "sha256Matches": observed == form_replay.PREDECLARATION_SHA256,
        }
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}


FORM_COMMANDS = [
    "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 "
    "python -m fantasy_projections.form_replay --db <restored.db> "
    "--league 1411448359499075584 --blocks primary_untouched_holdout "
    "--output <form-replay.json>",
    "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 "
    "python -m fantasy_projections.form_replay --db <restored.db> "
    "--league 1411448359499075584 --blocks retrospective_audit development "
    "--output <diagnostic-form-replay.json>  # diagnostic only; never untouched",
]
ABSENCE_COMMANDS = [
    "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 "
    "python -m fantasy_projections.absence_pilot --db <restored.db> "
    "--archive-dir <parquet-archive-dir> > <absence-pilot.json>",
]
LEAD_COMMANDS = [
    "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 "
    "python -m fantasy_projections.lead_calibration_replay --db <restored.db> "
    "--max-per-date 8 --draws 96 --bootstrap-resamples 1000 > <lead-replay.json>",
]
JOINT_COMMANDS = [
    "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 "
    "python -m fantasy_projections.joint_validation --db <restored.db>",
]
ROLE_COMMANDS = [
    "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 "
    "python -m fantasy_projections.role_validation --db <restored.db> "
    "--start 2026-12-01 --end 2026-12-15",
]
OPPORTUNITY_COMMANDS = [
    "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 "
    "python -m fantasy_projections.opportunity_validation --db <restored.db>",
]
WEEKLY_COMMANDS = [
    "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 "
    "python -m fantasy_projections.weekly_validation --db <restored.db>",
]
SCORECARD_COMMANDS = [
    "python -m fantasy_projections --db <restored.db> scorecard --league 1411448359499075584 --roster 7",
    "python -m fantasy_projections --db <restored.db> evaluate --league 1411448359499075584 --roster 7 --threshold 22",
    "python -m fantasy_projections --db <restored.db> player-lookup --league 1411448359499075584 --roster 7 --player 1630700 --as-of 2026-12-17T10:27:02+00:00",
    "# opt-in expiry verification on a restored copy only (pruning off by default):",
    "python -m fantasy_projections --db <restored-copy.db> maintenance --league 1411448359499075584 --roster 7 --retention-days 14 --dry-run",
    "python -m fantasy_projections --db <restored-copy.db> maintenance --league 1411448359499075584 --roster 7 --retention-days 14",
]


def load_contract_fixture(path=None):
    target = Path(path) if path else FIXTURE_DIR / "readiness_contract.json"
    return json.loads(Path(target).read_text())


def load_summary_fixture(path=None):
    target = Path(path) if path else FIXTURE_DIR / "readiness_summary.json"
    return json.loads(Path(target).read_text())


def _write_json(value, path):
    payload = json.dumps(_jsonable(value), ensure_ascii=False, indent=2,
                         allow_nan=False)
    if str(path) == "-":
        print(payload)
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(payload + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--league")
    parser.add_argument("--roster")
    parser.add_argument("--now", help="UTC timestamp for report metadata")
    parser.add_argument("--archive-dir", type=Path)
    parser.add_argument("--shared-dir", type=Path)
    parser.add_argument("--classify-sample", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = build_readiness_report(
        args.db, league=args.league, roster=args.roster, now=args.now,
        archive_dir=args.archive_dir, shared_dir=args.shared_dir,
        classify_sample=args.classify_sample)
    if args.output:
        _write_json(report, args.output)
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
