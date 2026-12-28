#!/usr/bin/env python3
"""Stage 2 runnable serving adapters for the three-arm live-capture lineup.

Fixture/pre-capture preparation only.  No production default, shared package
source or main database is modified.  The released comparator adapter opens
only an explicitly supplied read-only database copy (or creates a temporary
copy of the source database); the direct and forest adapters read frozen fold-6
artifacts and prepared case bundles with features.

Adapters:
  * released_comparator: ReleasedProductionComparatorProvider, the ordinary
    production-equivalent path (quarter-role-closing-6).
  * direct: fold-6 direct score-quantile artifact plus the retained fold-6
    earlier-block PIT calibration block.
  * forest: fold-6 forest complete-line artifact.

Each adapter accepts prepared cases with a `features` vector and returns a
standardized outcome with score draws, optional complete box lines/minutes,
seed, 320 draw count, scoring identity, coverage/fallback status and
model/artifact/source provenance.  Direct and forest are served as frozen
models (fit-cutoff and feature validation); prepared OOF fold-membership
fields are ignored and recorded, because live 2027 origins are outside the
fold-6 OOF validation window.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gzip
import hashlib
import json
import math
import shutil
import sqlite3
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = Path(__file__).resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fantasy_projections import ml_direct as md  # noqa: E402
from fantasy_projections import ml_forest as ff  # noqa: E402
from fantasy_projections import ml_replay as mr  # noqa: E402
from fantasy_projections import model as model_module  # noqa: E402
from fantasy_projections import replay_origin as ro  # noqa: E402

SCORING_VERSION = "37f110a6426b573b"
DRAW_COUNT = 320
SOURCE_EVAL = ROOT / "data/eval/20261227"
DIRECT_FOLD6_DIR = SOURCE_EVAL / "direct-oof/folds/fold6"
DIRECT_CALIBRATION_FOLD6 = SOURCE_EVAL / "direct-oof/calibration/fold6.json"
FOREST_FOLD6_DIR = SOURCE_EVAL / "forest-oof/artifacts/fold6"
MAIN_DATABASE = ROOT / "data/player-projections.sqlite3"
LINEUP = ("released_comparator", "direct", "forest")
EXCLUDED_LIVE_ARMS = (
    "composed",
    "base_3arm_score_mixture",
    "extended_4arm_score_mixture",
    "box_line_mixture_forest_composed",
    "recent",
)

SERVING_PROVIDER_CONFIG = {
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


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_info(path: Path) -> dict:
    return {
        "path": _relpath(path),
        "bytes": int(Path(path).stat().st_size),
        "sha256": sha256_file(path),
    }


def _relpath(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def canonical_json_sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()


def _load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_cases_file(path: Path) -> Iterator[tuple[int, dict]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if line.strip():
                yield index, json.loads(line)


def _case_file(bundle: Path) -> Path:
    for name in ("cases.jsonl.gz", "cases.jsonl"):
        candidate = bundle / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"case bundle has no cases.jsonl.gz/cases.jsonl: {bundle}")


def _load_case_ids_file(path: Path) -> set[str]:
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return set()
    if text.startswith("["):
        return {str(item) for item in json.loads(text)}
    return {line.strip() for line in text.splitlines() if line.strip()}


def load_prepared_case_bundle(
    bundle_path: Path,
    *,
    origin: str | None = None,
    target_date: str | None = None,
    case_ids: set[str] | list[str] | None = None,
    limit: int | None = None,
    require_features: bool = True,
) -> list[dict]:
    """Load prepared case records (with feature vectors) from a bundle.

    A directory bundle uses `cases.jsonl.gz`/`cases.jsonl` plus `features.npz`
    (`features` array aligned by case file row index).  A standalone cases file
    must either carry per-case `features` or have a sibling `features.npz`.
    """
    bundle = Path(bundle_path)
    if bundle.is_dir():
        cases_path = _case_file(bundle)
        features_path = bundle / "features.npz"
    elif bundle.is_file():
        cases_path = bundle
        features_path = bundle.parent / "features.npz"
    else:
        raise FileNotFoundError(bundle)
    wanted = {str(item) for item in case_ids} if case_ids else None
    features = None
    if features_path.exists():
        with np.load(features_path, allow_pickle=False) as archive:
            if "features" not in archive.files:
                raise ValueError(f"features.npz has no 'features' array: {features_path}")
            features = np.asarray(archive["features"])
    if features is None and require_features:
        # Inline features remain acceptable for standalone JSONL bundles.
        pass
    cases: list[dict] = []
    for row_index, record in _read_cases_file(cases_path):
        case_id = str(record.get("caseId"))
        if wanted is not None and case_id not in wanted:
            continue
        if origin is not None and str(record.get("origin")) != str(origin):
            continue
        if target_date is not None and str(record.get("targetDate"))[:10] != str(target_date)[:10]:
            continue
        if features is not None:
            if row_index >= len(features):
                raise ValueError(f"features row {row_index} missing for case {case_id}")
            record = dict(record)
            record["features"] = np.asarray(features[row_index], dtype=np.float32)
        elif require_features and record.get("features") is None:
            raise ValueError(f"case {case_id} has no feature vector and no features.npz")
        cases.append(record)
        if limit is not None and len(cases) >= int(limit):
            break
    if not cases:
        raise ValueError("prepared case bundle selected zero cases")
    return cases


def _serving_case(case: dict) -> tuple[dict, dict]:
    """Copy a case for frozen-model serving without OOF fold membership."""
    prepared = copy.deepcopy(case)
    ignored = {}
    for key in ("fold", "foldInfo", "evaluationStart"):
        if key in prepared:
            ignored[key] = prepared[key]
            prepared.pop(key, None)
    return prepared, ignored


def _standardize_output(
    arm: str,
    case: dict,
    raw: dict,
    *,
    seed: int,
    draw_count: int,
    scoring_weights: dict,
    model_version: str,
    model_hash: str,
    source_artifact: str,
    source_manifest: str | None,
    extra_metadata: dict | None = None,
) -> dict:
    coverage = dict(raw.get("coverage") or {})
    if not coverage:
        coverage = {"status": str(raw.get("status") or "unknown")}
    status = str(coverage.get("status") or raw.get("status") or "unknown")
    score_draws = raw.get("scoreDraws")
    score_array = (
        np.asarray(score_draws, dtype=np.float64)
        if score_draws is not None and not isinstance(score_draws, (str, bytes))
        else None
    )
    minutes = raw.get("minutesDraws")
    minutes_array = (
        np.asarray(minutes, dtype=np.float64)
        if minutes is not None and not isinstance(minutes, (str, bytes))
        else None
    )
    box = raw.get("boxScoreDraws")
    box_fields = None
    if isinstance(box, dict):
        box_fields = {
            str(field): np.asarray(values, dtype=np.float64)
            for field, values in box.items()
        }
    metadata = {
        "scoringVersion": str(raw.get("scoringVersion") or SCORING_VERSION),
        "scoringWeights": dict(scoring_weights),
        "trainingCutoff": raw.get("trainingCutoff"),
        "featureVersion": raw.get("featureVersion"),
        "sourceVersions": ro._to_builtin(raw.get("sourceVersions") or {}),
        "configurationClassification": (
            (raw.get("configuration") or {}).get("classification")
            if isinstance(raw.get("configuration"), dict)
            else None
        ),
        "configuration": ro._to_builtin(raw.get("configuration"))
        if isinstance(raw.get("configuration"), dict)
        else None,
        "lineDrawCount": raw.get("lineDrawCount"),
        "lineEvidenceComplete": (
            (raw.get("lineEvidence") or {}).get("lineEvidenceComplete")
            if isinstance(raw.get("lineEvidence"), dict)
            else None
        ),
        "rescoreVerification": ro._to_builtin(raw.get("rescoreVerification")),
        "predictionOutcome": ro._to_builtin(raw.get("predictionOutcome")),
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    return {
        "arm": arm,
        "caseId": str(case["caseId"]),
        "outcomeId": case.get("outcomeId"),
        "origin": str(case["origin"]),
        "targetDate": str(case["targetDate"])[:10],
        "gameId": str(case["gameId"]),
        "playerId": str(case["playerId"]),
        "caseWeight": float(case.get("caseWeight", 1.0)),
        "seed": int(seed),
        "drawCount": int(draw_count),
        "scoringVersion": str(raw.get("scoringVersion") or SCORING_VERSION),
        "scoringWeights": dict(scoring_weights),
        "status": status,
        "fallback": status == "fallback",
        "forecastBasis": raw.get("forecastBasis"),
        "coverage": ro._to_builtin(coverage),
        "scoreDraws": score_array,
        "boxScoreDraws": box_fields,
        "minutesDraws": minutes_array,
        "modelVersion": str(model_version),
        "modelHash": str(model_hash),
        "sourceArtifact": str(source_artifact),
        "sourceManifest": str(source_manifest) if source_manifest else None,
        "metadata": metadata,
    }


def _provider_game_inputs(provider, case: dict, evidence: dict) -> dict:
    pid = str(case["playerId"])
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
        "id": str(case["gameId"]),
        "gameId": str(case["gameId"]),
        "date": target_date,
        "home": home,
        "away": away,
        "week": int(case.get("week") or 0),
        "tipoff": case.get("targetScheduledTipoff"),
    }
    override = bool((case.get("coverage") or {}).get("statusOverride"))
    known_status = case.get("knownStatus") or {}
    known_category = str(known_status.get("category") or "").casefold()
    injury = None
    if override and known_category in {"out", "doubtful"}:
        injury = {
            "status": known_category,
            "statusPublishedAt": known_status.get("publishedAt"),
            "source": "case_known_status_contract",
            "provenance": known_status.get("provenance", "case_known_status"),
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
    return {
        "player_id": pid,
        "team": team,
        "opponent": opponent,
        "player": player_obj,
        "target_date": target_date,
        "game": game,
        "injury": injury,
    }


class ReleasedComparatorAdapter:
    """Production-equivalent released comparator adapter over a read-only DB copy."""

    arm = "released_comparator"

    def __init__(
        self,
        database_path: Path,
        *,
        provider_config: dict | None = None,
        scoring_weights: dict | None = None,
        draw_count: int = DRAW_COUNT,
    ):
        self.database_path = Path(database_path).resolve()
        if not self.database_path.exists():
            raise FileNotFoundError(self.database_path)
        self.database_sha256 = sha256_file(self.database_path)
        self.provider_config = dict(provider_config or SERVING_PROVIDER_CONFIG)
        self.scoring_weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
        self.draw_count = int(draw_count)
        self.connection = sqlite3.connect(
            "file:" + str(self.database_path) + "?mode=ro", uri=True
        )
        self.connection.execute("PRAGMA query_only = ON")
        self.index = ro.EvidenceIndex(self.connection)
        self.provider = ro.ReleasedProductionComparatorProvider(
            self.index, **self.provider_config
        )
        self.descriptor = ro._to_builtin(self.provider.describe())
        self.source_fit_manifest = ro._to_builtin(self.provider.source_fit_manifest())
        self.source_fit_manifest_sha256 = ro.canonical_json_sha256(
            self.source_fit_manifest
        )
        self.descriptor_sha256 = ro.canonical_json_sha256(self.descriptor)

    def close(self) -> None:
        try:
            self.provider.close()
        finally:
            self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _direct_production_forecast(
        self,
        case: dict,
        scoring_weights: dict,
        draw_count: int,
        seed: int,
    ) -> dict:
        evidence = self.provider._evidence_for_case(case, dict(scoring_weights))
        historical = evidence.get("_historicalCalibrationSelection")
        inputs = _provider_game_inputs(self.provider, case, evidence)
        trace: dict = {}
        internal: dict = {}
        result = ro.production_forecast(
            evidence,
            player_id=inputs["player_id"],
            game=inputs["game"],
            team=inputs["team"],
            opponent=inputs["opponent"],
            player=inputs["player"],
            target_date=inputs["target_date"],
            injury=inputs["injury"],
            n=int(draw_count),
            seed=int(seed),
            include_role=self.provider.include_role,
            include_closing=self.provider.include_closing,
            include_context=self.provider.include_context,
            include_calibration=self.provider.include_calibration,
            use_evidence_injury=True,
            trace=trace,
            internal=internal,
            issued_at=case["origin"],
            lead_calibration=self.provider.lead_calibration,
            lead_timing=self.provider.lead_timing,
            research_export={"caseId": case["caseId"]},
        )
        configuration = ro.classify_released_configuration(
            evidence, trace=trace, result=result, historical_selection=historical
        )
        return {
            "result": result,
            "research": result.get("_research") or {},
            "configuration": configuration,
            "evidence": evidence,
            "trace": trace,
        }

    def verify_direct_production_path(
        self,
        case: dict,
        provider_output: dict,
        scoring_weights: dict,
        draw_count: int,
        seed: int,
        *,
        tolerance: float = 1e-12,
    ) -> dict:
        direct = self._direct_production_forecast(
            case, scoring_weights, draw_count, seed
        )
        research = direct["research"]
        provider_draws = provider_output.get("scoreDraws")
        direct_draws = research.get("scoreDraws")
        score_max_abs = None
        if provider_draws is not None and direct_draws is not None:
            left = np.asarray(provider_draws, dtype=np.float64)
            right = np.asarray(direct_draws, dtype=np.float64)
            if left.shape == right.shape:
                score_max_abs = float(np.max(np.abs(left - right))) if left.size else 0.0
        provider_model = str(provider_output.get("modelVersion"))
        direct_model = str(
            research.get("modelVersion")
            or direct["evidence"].get("modelVersion")
            or self.provider.model_version
        )
        provider_scoring = str(provider_output.get("scoringVersion"))
        direct_scoring = str(
            research.get("scoringVersion")
            or direct["evidence"].get("scoringVersion")
            or provider_scoring
        )
        provider_classification = str(
            (provider_output.get("configuration") or {}).get("classification")
        )
        direct_classification = str(
            (direct["configuration"] or {}).get("classification")
        )
        provider_basis = str(provider_output.get("forecastBasis"))
        direct_basis = str(direct["result"].get("forecastBasis"))
        box_max_abs = None
        provider_box = provider_output.get("boxScoreDraws")
        lines = research.get("lines") or []
        if isinstance(provider_box, dict) and lines:
            differences = []
            for field in model_module.COUNTS:
                if field not in provider_box:
                    continue
                right = np.asarray(
                    [line.get(field) for line in lines], dtype=np.float64
                )
                left = np.asarray(provider_box[field], dtype=np.float64)
                if left.shape == right.shape:
                    differences.append(
                        float(np.max(np.abs(left - right))) if left.size else 0.0
                    )
            box_max_abs = max(differences) if differences else None
        checks = {
            "scoreDrawsMatch": score_max_abs is not None
            and score_max_abs <= float(tolerance),
            "boxLinesMatch": box_max_abs is not None
            and box_max_abs <= float(tolerance),
            "modelVersionMatch": provider_model == direct_model,
            "scoringVersionMatch": provider_scoring == direct_scoring,
            "configurationClassificationMatch": provider_classification
            == direct_classification,
            "forecastBasisMatch": provider_basis == direct_basis,
        }
        return {
            "verified": all(checks.values()),
            "tolerance": float(tolerance),
            "checks": checks,
            "scoreDrawsMaxAbsDiff": score_max_abs,
            "boxLinesMaxAbsDiff": box_max_abs,
            "providerModelVersion": provider_model,
            "directModelVersion": direct_model,
            "providerScoringVersion": provider_scoring,
            "directScoringVersion": direct_scoring,
            "providerClassification": provider_classification,
            "directClassification": direct_classification,
            "providerForecastBasis": provider_basis,
            "directForecastBasis": direct_basis,
            "evidenceOrigin": direct["evidence"].get("origin"),
            "evidenceInformationCutoff": direct["evidence"].get("informationCutoff"),
            "note": (
                "Independent direct production_forecast invocation using the "
                "same evidence/case and research export."
            ),
        }

    def predict_case(
        self,
        case: dict,
        *,
        draw_count: int | None = None,
        seed: int | None = None,
        scoring_weights: dict | None = None,
        verify_direct_production_path: bool = True,
    ) -> dict:
        weights = dict(
            scoring_weights
            or case.get("scoringWeights")
            or self.scoring_weights
        )
        n = int(draw_count if draw_count is not None else self.draw_count)
        seed_value = int(seed if seed is not None else case.get("seed", 0))
        raw = self.provider.predict(
            case,
            draw_count=n,
            seed=seed_value,
            scoring_weights=weights,
        )
        ro.validate_provider_output(
            raw,
            case,
            provider=self.provider,
            expected_draw_count=n,
            expected_seed=seed_value,
            scoring_weights=weights,
        )
        verification = None
        if verify_direct_production_path:
            verification = self.verify_direct_production_path(
                case, raw, weights, n, seed_value
            )
        extra = {
            "providerId": self.descriptor.get("providerId"),
            "providerVersion": self.descriptor.get("providerVersion"),
            "providerKind": self.descriptor.get("providerKind"),
            "providerDescriptor": self.descriptor,
            "providerDescriptorSha256": self.descriptor_sha256,
            "providerSourceFitManifestSha256": self.source_fit_manifest_sha256,
            "databasePath": _relpath(self.database_path),
            "databaseSha256": self.database_sha256,
            "isolation": "read-only database copy",
            "directProductionPathVerification": verification,
            "servingMode": "production_equivalent_provider",
        }
        return _standardize_output(
            self.arm,
            case,
            raw,
            seed=seed_value,
            draw_count=n,
            scoring_weights=weights,
            model_version=str(raw.get("modelVersion")),
            model_hash=self.source_fit_manifest_sha256,
            source_artifact=_relpath(self.database_path) + " (read-only copy)",
            source_manifest=(
                "provider sourceFitManifest canonical sha256 "
                + self.source_fit_manifest_sha256
            ),
            extra_metadata=extra,
        )


class DirectFold6Adapter:
    arm = "direct"

    def __init__(
        self,
        artifact_dir: Path = DIRECT_FOLD6_DIR,
        calibration_path: Path = DIRECT_CALIBRATION_FOLD6,
        *,
        scoring_weights: dict | None = None,
        draw_count: int = DRAW_COUNT,
    ):
        self.artifact_dir = Path(artifact_dir)
        self.calibration_path = Path(calibration_path)
        self.scoring_weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
        self.draw_count = int(draw_count)
        self.artifact_manifest = _load_json(self.artifact_dir / "artifact_manifest.json")
        self.payload = _load_json(self.artifact_dir / "payload.json")
        self.calibration_block = md._validate_calibration_block(
            _load_json(self.calibration_path)
        )
        self.candidate = md.load_candidate(self.artifact_dir, fold=6)
        self.candidate.calibration = self.calibration_block
        self.model_hash = sha256_file(self.artifact_dir / "artifact_manifest.json")
        self.source_manifest = _relpath(self.artifact_dir / "artifact_manifest.json")
        self.source_artifact = _relpath(self.artifact_dir)

    def predict_case(
        self,
        case: dict,
        *,
        draw_count: int | None = None,
        seed: int | None = None,
        scoring_weights: dict | None = None,
    ) -> dict:
        weights = dict(
            scoring_weights
            or case.get("scoringWeights")
            or self.scoring_weights
        )
        n = int(draw_count if draw_count is not None else self.draw_count)
        seed_value = int(seed if seed is not None else case.get("seed", 0))
        serving_case, ignored = _serving_case(case)
        raw = self.candidate.predict(
            serving_case,
            draw_count=n,
            seed=seed_value,
            scoring_weights=weights,
        )
        extra = {
            "candidateId": self.artifact_manifest.get("candidateId"),
            "candidateVersion": self.artifact_manifest.get("candidateVersion"),
            "calibrationMode": self.calibration_block.get("mode"),
            "calibrationVersion": self.calibration_block.get("calibrationVersion"),
            "calibrationInformationCutoff": self.calibration_block.get(
                "calibrationInformationCutoff"
            ),
            "calibrationArtifact": _relpath(self.calibration_path),
            "calibrationArtifactSha256": sha256_file(self.calibration_path),
            "artifactManifestSha256": self.model_hash,
            "artifactFiles": {
                name: sha256_file(self.artifact_dir / name)
                for name in ("artifact_manifest.json", "payload.json", "arrays.npz")
                if (self.artifact_dir / name).exists()
            },
            "modelConfig": ro._to_builtin(self.payload.get("modelConfig") or {}),
            "servingMode": "frozen_fold6_artifact_plus_fold6_pit_calibration",
            "ignoredFoldMembershipMetadata": ignored,
        }
        return _standardize_output(
            self.arm,
            case,
            raw,
            seed=seed_value,
            draw_count=n,
            scoring_weights=weights,
            model_version=str(self.artifact_manifest.get("candidateVersion")),
            model_hash=self.model_hash,
            source_artifact=self.source_artifact,
            source_manifest=self.source_manifest,
            extra_metadata=extra,
        )


class ForestFold6Adapter:
    arm = "forest"

    def __init__(
        self,
        artifact_dir: Path = FOREST_FOLD6_DIR,
        *,
        scoring_weights: dict | None = None,
        draw_count: int = DRAW_COUNT,
    ):
        self.artifact_dir = Path(artifact_dir)
        self.scoring_weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
        self.draw_count = int(draw_count)
        self.artifact_manifest = _load_json(self.artifact_dir / "artifact_manifest.json")
        self.payload = _load_json(self.artifact_dir / "payload.json")
        self.candidate = ff.ForestDonorCandidate().load(self.artifact_dir, fold=6)
        self.model_hash = sha256_file(self.artifact_dir / "artifact_manifest.json")
        self.source_manifest = _relpath(self.artifact_dir / "artifact_manifest.json")
        self.source_artifact = _relpath(self.artifact_dir)

    def predict_case(
        self,
        case: dict,
        *,
        draw_count: int | None = None,
        seed: int | None = None,
        scoring_weights: dict | None = None,
    ) -> dict:
        weights = dict(
            scoring_weights
            or case.get("scoringWeights")
            or self.scoring_weights
        )
        n = int(draw_count if draw_count is not None else self.draw_count)
        seed_value = int(seed if seed is not None else case.get("seed", 0))
        serving_case, ignored = _serving_case(case)
        raw = self.candidate.predict(
            serving_case,
            draw_count=n,
            seed=seed_value,
            scoring_weights=weights,
        )
        extra = {
            "candidateId": self.artifact_manifest.get("candidateId"),
            "candidateVersion": self.artifact_manifest.get("candidateVersion"),
            "artifactManifestSha256": self.model_hash,
            "artifactFiles": {
                name: sha256_file(self.artifact_dir / name)
                for name in ("artifact_manifest.json", "payload.json", "arrays.npz")
                if (self.artifact_dir / name).exists()
            },
            "modelConfig": ro._to_builtin(self.payload.get("config") or {}),
            "servingMode": "frozen_fold6_artifact",
            "ignoredFoldMembershipMetadata": ignored,
        }
        return _standardize_output(
            self.arm,
            case,
            raw,
            seed=seed_value,
            draw_count=n,
            scoring_weights=weights,
            model_version=str(self.artifact_manifest.get("candidateVersion")),
            model_hash=self.model_hash,
            source_artifact=self.source_artifact,
            source_manifest=self.source_manifest,
            extra_metadata=extra,
        )


@contextlib.contextmanager
def open_isolated_released_adapter(
    source_database: Path = MAIN_DATABASE,
    *,
    database_copy: Path | None = None,
    provider_config: dict | None = None,
    scoring_weights: dict | None = None,
    draw_count: int = DRAW_COUNT,
) -> Iterator[ReleasedComparatorAdapter]:
    """Yield a released adapter over an explicit copy or a temporary DB copy."""
    if database_copy is not None:
        adapter = ReleasedComparatorAdapter(
            database_copy,
            provider_config=provider_config,
            scoring_weights=scoring_weights,
            draw_count=draw_count,
        )
        try:
            yield adapter
        finally:
            adapter.close()
        return
    with tempfile.TemporaryDirectory(prefix="stage2-serving-db-") as tmp:
        copy_path = Path(tmp) / "player-projections.sqlite3"
        shutil.copy2(source_database, copy_path)
        adapter = ReleasedComparatorAdapter(
            copy_path,
            provider_config=provider_config,
            scoring_weights=scoring_weights,
            draw_count=draw_count,
        )
        try:
            yield adapter
        finally:
            adapter.close()


def _write_cli_outputs(
    output_dir: Path,
    cases: list[dict],
    outputs_by_arm: dict[str, list[dict]],
    *,
    bundle_path: Path,
    draw_count: int,
    command: list[str],
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    case_ids = [str(case["caseId"]) for case in cases]
    arm_names = list(outputs_by_arm)
    arrays: dict[str, np.ndarray] = {
        "caseIds": np.asarray(case_ids, dtype=object).astype(str),
        "armNames": np.asarray(arm_names, dtype=object).astype(str),
        "boxFieldOrder": np.asarray(list(model_module.COUNTS), dtype=object).astype(str),
    }
    metadata_records = []
    for arm in arm_names:
        arm_outputs = outputs_by_arm[arm]
        score = np.full((len(cases), draw_count), np.nan, dtype=np.float64)
        score_available = np.zeros((len(cases),), dtype=np.uint8)
        minutes = np.full((len(cases), draw_count), np.nan, dtype=np.float64)
        minutes_available = np.zeros((len(cases),), dtype=np.uint8)
        box = np.zeros((len(cases), draw_count, len(model_module.COUNTS)), dtype=np.int16)
        box_available = np.zeros((len(cases),), dtype=np.uint8)
        for index, output in enumerate(arm_outputs):
            if output.get("scoreDraws") is not None:
                score[index] = np.asarray(output["scoreDraws"], dtype=np.float64)
                score_available[index] = 1
            if output.get("minutesDraws") is not None:
                minutes[index] = np.asarray(output["minutesDraws"], dtype=np.float64)
                minutes_available[index] = 1
            if output.get("boxScoreDraws") is not None:
                for field_index, field in enumerate(model_module.COUNTS):
                    box[index, :, field_index] = np.asarray(
                        output["boxScoreDraws"][field], dtype=np.int16
                    )
                box_available[index] = 1
            metadata_records.append({
                key: value
                for key, value in output.items()
                if key not in ("scoreDraws", "boxScoreDraws", "minutesDraws")
            })
        arrays[f"{arm}__scoreDraws"] = score
        arrays[f"{arm}__scoreAvailable"] = score_available
        arrays[f"{arm}__minutesDraws"] = minutes
        arrays[f"{arm}__minutesAvailable"] = minutes_available
        arrays[f"{arm}__boxCounts"] = box
        arrays[f"{arm}__boxAvailable"] = box_available
    npz_path = output_dir / "predictions.npz"
    np.savez_compressed(npz_path, **arrays)
    metadata = {
        "artifactKind": "stage2_serving_adapter_cli_output_fixture_only",
        "fixtureOnly": True,
        "dryRun": True,
        "liveCapture": False,
        "scoredEvidence": False,
        "generatedAtUtc": utc_now(),
        "command": command,
        "bundle": str(bundle_path),
        "caseIds": case_ids,
        "arms": arm_names,
        "drawCount": int(draw_count),
        "scoringVersion": SCORING_VERSION,
        "lineup": list(LINEUP),
        "excludedLiveArms": list(EXCLUDED_LIVE_ARMS),
        "metadataRecords": metadata_records,
        "arraysFile": {
            "path": "predictions.npz",
            "sha256": sha256_file(npz_path),
            "keys": sorted(arrays),
        },
        "script": file_info(SCRIPT_PATH),
    }
    metadata_path = output_dir / "predictions.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {
        "outputDir": _relpath(output_dir),
        "predictionsNpz": _relpath(npz_path),
        "predictionsNpzSha256": sha256_file(npz_path),
        "metadataJson": _relpath(metadata_path),
        "metadataJsonSha256": sha256_file(metadata_path),
        "caseCount": len(cases),
        "arms": arm_names,
    }


def _parse_arm_list(value: str) -> list[str]:
    if value == "all":
        return list(LINEUP)
    return [value]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    predict_parser = sub.add_parser(
        "predict", help="run serving adapters on a prepared case bundle"
    )
    predict_parser.add_argument(
        "--arm",
        choices=list(LINEUP) + ["all"],
        default="all",
        help="serving arm or all three",
    )
    predict_parser.add_argument("--case-bundle", type=Path, required=True)
    predict_parser.add_argument("--origin")
    predict_parser.add_argument("--target-date")
    predict_parser.add_argument("--case-ids-file", type=Path)
    predict_parser.add_argument("--limit", type=int)
    predict_parser.add_argument("--output-dir", type=Path, required=True)
    predict_parser.add_argument("--draw-count", type=int, default=DRAW_COUNT)
    predict_parser.add_argument(
        "--db-copy",
        type=Path,
        help="explicit isolated read-only database copy for released_comparator",
    )
    predict_parser.add_argument(
        "--no-direct-production-verification",
        action="store_true",
        help="skip the independent direct production_forecast comparison",
    )
    args = parser.parse_args(argv)
    if args.command != "predict":  # pragma: no cover
        parser.error(f"unsupported command: {args.command}")
    case_ids = _load_case_ids_file(args.case_ids_file) if args.case_ids_file else None
    started = utc_now()
    cases = load_prepared_case_bundle(
        args.case_bundle,
        origin=args.origin,
        target_date=args.target_date,
        case_ids=case_ids,
        limit=args.limit,
    )
    arms = _parse_arm_list(args.arm)
    outputs_by_arm: dict[str, list[dict]] = {arm: [] for arm in arms}
    for arm in arms:
        if arm == "released_comparator":
            with open_isolated_released_adapter(
                MAIN_DATABASE,
                database_copy=args.db_copy,
                draw_count=args.draw_count,
            ) as adapter:
                for case in cases:
                    outputs_by_arm[arm].append(
                        adapter.predict_case(
                            case,
                            draw_count=args.draw_count,
                            verify_direct_production_path=not args.no_direct_production_verification,
                        )
                    )
        elif arm == "direct":
            adapter = DirectFold6Adapter(draw_count=args.draw_count)
            for case in cases:
                outputs_by_arm[arm].append(
                    adapter.predict_case(case, draw_count=args.draw_count)
                )
        else:
            adapter = ForestFold6Adapter(draw_count=args.draw_count)
            for case in cases:
                outputs_by_arm[arm].append(
                    adapter.predict_case(case, draw_count=args.draw_count)
                )
    summary = _write_cli_outputs(
        args.output_dir,
        cases,
        outputs_by_arm,
        bundle_path=args.case_bundle,
        draw_count=args.draw_count,
        command=["stage2_serving_adapters_20261228.py", *sys.argv[1:]],
    )
    summary.update({
        "fixtureOnly": True,
        "dryRun": True,
        "liveCapture": False,
        "startedAt": started,
        "finishedAt": utc_now(),
    })
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
