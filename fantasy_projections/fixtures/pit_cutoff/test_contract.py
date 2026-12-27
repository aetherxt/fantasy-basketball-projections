"""Producer/consumer tests for the A01a shared point-in-time cutoff fixtures.

These tests are intentionally self-contained against ``contract.json`` and
``fixtures.json`` in this directory and the public helper APIs in
``replay_origin``, ``ml_replay`` and ``ml_ensemble``.  They use only synthetic
fixture values and never touch a database or real evidence source.

Run from the track root:

    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    NUMEXPR_NUM_THREADS=2 \
    /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
      -m unittest fantasy_projections.fixtures.pit_cutoff.test_contract
"""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from fantasy_projections import ml_ensemble as me
from fantasy_projections import ml_features as mf
from fantasy_projections import ml_replay as mr
from fantasy_projections import replay_origin as replay

HERE = Path(__file__).resolve().parent
CONTRACT_PATH = HERE / "contract.json"
FIXTURES_PATH = HERE / "fixtures.json"


def load_contract():
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


def load_fixtures():
    return json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))


def _path_parts(path):
    return [part for part in path]


def _parent_for(target, path):
    cursor = target
    for index, key in enumerate(path[:-1]):
        if isinstance(cursor, list):
            cursor = cursor[int(key)]
        else:
            if key not in cursor:
                raise KeyError(
                    f"mutation path {path!r} missing {key!r} at index {index}")
            cursor = cursor[key]
    return cursor


def apply_mutation(target, operation):
    """Apply a declarative ``set``/``delete`` mutation to nested data."""
    kind = operation[0]
    path = operation[1]
    if isinstance(path, str):
        path = [path]
    if not path:
        raise ValueError("mutation path must be nonempty")
    parent = _parent_for(target, path)
    last = path[-1]
    if kind == "set":
        value = copy.deepcopy(operation[2])
        if isinstance(parent, list):
            parent[int(last)] = value
        else:
            parent[last] = value
    elif kind == "delete":
        if isinstance(parent, list):
            del parent[int(last)]
        else:
            del parent[last]
    else:
        raise ValueError(f"unknown mutation kind {kind!r}")
    return target


def assert_values_equal(testcase, expected, actual, context=""):
    if isinstance(expected, dict):
        testcase.assertIsInstance(actual, dict, context)
        for key, value in expected.items():
            testcase.assertIn(key, actual, f"{context}: missing {key}")
            assert_values_equal(testcase, value, actual[key],
                                f"{context}.{key}")
    else:
        testcase.assertEqual(actual, expected, context)


class PitCutoffContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = load_contract()
        cls.fixtures = load_fixtures()

    def assert_raises_or_returns(self, case, function, error_key="errorContains"):
        expect_valid = case.get("expectValid", True)
        if expect_valid:
            try:
                return function()
            except Exception as error:  # pragma: no cover - failure detail
                self.fail(f"{case['id']}: expected success, raised {error!r}")
        with self.assertRaises(ValueError, msg=case["id"]) as ctx:
            function()
        message = str(ctx.exception)
        for fragment in case.get(error_key, []):
            self.assertIn(fragment, message,
                          f"{case['id']}: {fragment!r} not in {message!r}")
        return None

    # -- contract metadata -------------------------------------------------
    def test_contract_constants_and_schema_match_modules(self):
        constants = self.contract["constants"]
        self.assertEqual(constants["ORIGIN_VERSION"], replay.ORIGIN_VERSION)
        self.assertEqual(constants["ARTIFACT_SCHEMA_VERSION"],
                         replay.ARTIFACT_SCHEMA_VERSION)
        self.assertEqual(constants["KNOWN_FIT_KINDS"],
                         list(replay.KNOWN_FIT_KINDS))
        self.assertEqual(constants["CUTOFF_CONTRACT_VERSION"],
                         replay.CUTOFF_CONTRACT_VERSION)
        self.assertEqual(constants["FIT_MANIFEST_VERSION"],
                         replay.FIT_MANIFEST_VERSION)
        self.assertEqual(constants["FIT_MANIFEST_PLACEHOLDER_STATUS"],
                         replay.FIT_MANIFEST_PLACEHOLDER_STATUS)
        self.assertEqual(constants["FIT_TYPES"], list(replay.FIT_TYPES))
        self.assertEqual(constants["FIT_ARTIFACT_ROLES"],
                         list(replay.FIT_ARTIFACT_ROLES))
        self.assertEqual(constants["PLACEHOLDER_FIT_CUTOFF_SENTINELS"],
                         list(replay.PLACEHOLDER_FIT_CUTOFF_SENTINELS))
        self.assertEqual(constants["AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES"],
                         list(replay.AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES))
        self.assertEqual(constants["INPUT_EVIDENCE_QUALITIES"],
                         list(replay.INPUT_EVIDENCE_QUALITIES))
        self.assertEqual(constants["ARTIFACT_CONTRACT_VERSION"],
                         mr.ARTIFACT_CONTRACT_VERSION)
        self.assertEqual(constants["LEGACY_ARTIFACT_CONTRACT_VERSIONS"],
                         list(mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS))
        self.assertEqual(self.contract["contractVersion"],
                         replay.CUTOFF_CONTRACT_VERSION)
        self.assertEqual(self.fixtures["contractVersion"],
                         replay.CUTOFF_CONTRACT_VERSION)
        self.assertEqual(self.fixtures["fixtureVersion"],
                         self.contract["fixtureVersion"])
        # Every documented required fit-manifest field is emitted by the
        # producer; optional fields are a subset of contracts consumers know.
        produced = replay.make_fit_manifest(
            fit_information_cutoff="2026-10-28",
            max_input_availability="2026-10-28T01:30:00+00:00",
            training_outcome_ids=["2026-10-27|g1|p1"],
            training_outcome_date_range={"from": "2026-10-01", "to": "2026-10-27"},
            model_version="pit-model-1", preprocessing_version="pit-prep-1",
            execution_timestamp="2026-12-20T12:00:00+00:00",
            artifact_cutoffs={"threshold_grid": "2026-10-28"},
            calibration_information_cutoff="2026-10-28",
        )
        for field in self.contract["schemas"]["fitManifestRequiredFields"]:
            self.assertIn(field, produced, field)
        required_fields = set(
            self.contract["schemas"]["fitManifestRequiredFields"])
        optional_fields = set(
            self.contract["schemas"]["fitManifestOptionalFields"])
        self.assertLessEqual(set(produced), required_fields | optional_fields)

    def test_sha256sums_match_package_files_and_synthetic_flags(self):
        self.assertTrue(self.contract["syntheticOnly"])
        self.assertTrue(self.contract["notRealEvidence"])
        self.assertTrue(self.fixtures["syntheticOnly"])
        self.assertTrue(self.fixtures["notRealEvidence"])
        checksum_path = HERE / "SHA256SUMS"
        self.assertTrue(checksum_path.exists())
        recorded = {}
        for line in checksum_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, name = line.split(None, 1)
            self.assertNotIn(name.strip(), recorded)
            recorded[name.strip()] = digest
        actual = {
            item.name for item in HERE.iterdir()
            if item.is_file() and item.name != "SHA256SUMS"
            and not item.name.startswith(".") and item.suffix != ".pyc"
        }
        self.assertEqual(set(recorded), actual)
        self.assertIn("contract.json", recorded)
        self.assertIn("fixtures.json", recorded)
        self.assertIn("README.md", recorded)
        self.assertIn("test_contract.py", recorded)
        for name, digest in recorded.items():
            computed = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
            self.assertEqual(computed, digest, name)

    # -- producers and consumers ------------------------------------------
    def test_resolve_cutoff_cases(self):
        for case in self.fixtures["resolveCutoffCases"]:
            resolved = replay.resolve_cutoff(case["cutoff"])
            assert_values_equal(self, case["expected"], resolved, case["id"])
            self.assertEqual(resolved["boundaryDate"],
                             resolved["boundary"][:10])

    def test_information_cutoff_cases(self):
        for case in self.fixtures["informationCutoffCases"]:
            kwargs = {"context": case["id"], "label": "cutoff"}
            if "targetDate" in case:
                kwargs["target_date"] = case["targetDate"]
            if "fold" in case:
                kwargs["fold"] = case["fold"]
            if "evaluationStart" in case:
                kwargs["evaluation_start"] = case["evaluationStart"]
            if "calibrationCutoff" in case:
                kwargs["calibration_cutoff"] = case["calibrationCutoff"]
            result = self.assert_raises_or_returns(
                case,
                lambda c=case, k=kwargs: replay.validate_information_cutoff(
                    c["cutoff"], origin=c["origin"], **k))
            if case.get("expectValid"):
                self.assertEqual(result, case.get("expectedValue"),
                                 case["id"])

    def test_ensemble_cutoff_cases_origin_required_and_constraints(self):
        for case in self.fixtures["ensembleCutoffCases"]:
            kwargs = {
                "origin": case.get("origin"),
                "fold": case.get("fold"),
                "evaluation_start": case.get("evaluationStart"),
                "calibration_cutoff": case.get("calibrationCutoff"),
                "context": case["id"],
            }
            result = self.assert_raises_or_returns(
                case,
                lambda c=case, k=kwargs: me.validate_cutoff(
                    c["trainingCutoff"], c["targetDate"], **k))
            if case.get("expectValid"):
                self.assertEqual(result, case.get("expectedValue"),
                                 case["id"])

    def test_input_provenance_cases_and_later_correction_consumer(self):
        for case in self.fixtures["inputProvenanceCases"]:
            result = self.assert_raises_or_returns(
                case,
                lambda c=case: replay.normalize_input_provenance(
                    c["input"], context=c["id"]))
            if not case.get("expectValid"):
                continue
            expected = case.get("expected", {})
            for key, value in expected.items():
                self.assertEqual(result[key], value,
                                 f"{case['id']}.{key}")
            labels = result["approximationLabels"]
            for label in case.get("labelsContains", []):
                self.assertIn(label, labels, case["id"])
            consumer = case.get("consumerCheck")
            if consumer:
                # A later corrected appearance revision cannot be used by an
                # earlier fit cutoff/origin even though it is authoritative.
                with self.assertRaises(ValueError) as ctx:
                    replay.make_fit_manifest(
                        fit_information_cutoff=consumer["fitCutoff"],
                        model_version="pit-model-1",
                        preprocessing_version="pit-prep-1",
                        execution_timestamp="2026-12-20T12:00:00+00:00",
                        inputs=[result],
                    )
                for fragment in consumer["expectErrorContains"]:
                    self.assertIn(fragment, str(ctx.exception), case["id"])

    def test_fit_manifest_producer_and_validation_cases(self):
        for case in self.fixtures["fitManifestProducerCases"]:
            producer = case["producer"]
            manifest = replay.make_fit_manifest(**producer["args"])
            for key, value in case.get("expect", {}).items():
                self.assertEqual(manifest[key], value,
                                 f"{case['id']}.{key}")
            self.assertEqual(replay.validate_fit_manifest(
                manifest, context=f"{case['id']} schema"), manifest)
            for validation in case.get("validations", []):
                kwargs = self._validate_kwargs(validation)
                kwargs["context"] = f"{case['id']}:{validation['id']}"
                result = self.assert_raises_or_returns(
                    validation,
                    lambda m=manifest, k=kwargs: replay.validate_fit_manifest(
                        m, **k))
                if validation.get("expectValid"):
                    self.assertIsInstance(result, dict)

    def _validate_kwargs(self, spec):
        mapping = {
            "origin": "origin",
            "targetDate": "target_date",
            "fold": "fold",
            "evaluationStart": "evaluation_start",
            "evaluatedOutcomeIds": "evaluated_outcome_ids",
            "requireAuthoritative": "require_authoritative",
            "allowPlaceholder": "allow_placeholder",
        }
        kwargs = {}
        for source, target in mapping.items():
            if source in spec:
                kwargs[target] = spec[source]
        return kwargs

    def test_fit_manifest_mutations_rejected(self):
        producers = {case["id"]: case for case in
                     self.fixtures["fitManifestProducerCases"]}
        for case in self.fixtures["fitManifestMutationCases"]:
            base_case = producers[case["base"]]
            manifest = replay.make_fit_manifest(**base_case["producer"]["args"])
            mutated = copy.deepcopy(manifest)
            for operation in case["mutations"]:
                apply_mutation(mutated, operation)
            validation = dict(case["validate"], id=case["id"])
            kwargs = self._validate_kwargs(validation)
            kwargs["context"] = case["id"]
            self.assert_raises_or_returns(
                validation,
                lambda m=mutated, k=kwargs: replay.validate_fit_manifest(
                    m, **k))

    def test_producer_error_cases(self):
        for case in self.fixtures["producerErrorCases"]:
            if case["call"] == "make_fit_manifest":
                function = lambda c=case: replay.make_fit_manifest(**c["args"])
            elif case["call"] == "make_artifact":
                envelope = case["envelope"]
                function = lambda e=envelope: replay.make_artifact(
                    e["kind"], e["payload"], **e["args"])
            else:  # pragma: no cover - fixture guard
                self.fail(f"unknown producer call {case['call']!r}")
            with self.assertRaises(ValueError, msg=case["id"]) as ctx:
                function()
            for fragment in case["errorContains"]:
                self.assertIn(fragment, str(ctx.exception), case["id"])

    def test_placeholder_manifest_cases_and_mutations(self):
        for case in self.fixtures["placeholderManifestCases"]:
            manifest = replay.make_placeholder_fit_manifest(
                **case["producer"])
            for key, value in case["expect"].items():
                self.assertEqual(manifest[key], value,
                                 f"{case['id']}.{key}")
            for validation in case["validations"]:
                self.assertIn("allowPlaceholder", validation)
                kwargs = self._validate_kwargs(validation)
                kwargs["context"] = f"{case['id']}:{validation['id']}"
                self.assert_raises_or_returns(
                    validation,
                    lambda m=manifest, k=kwargs: replay.validate_fit_manifest(
                        m, **k))
            for mutation in case["mutations"]:
                mutated = copy.deepcopy(manifest)
                for operation in mutation["mutations"]:
                    apply_mutation(mutated, operation)
                spec = {
                    "id": f"{case['id']}:{mutation['id']}",
                    "expectValid": False,
                    "errorContains": mutation["errorContains"],
                }
                self.assert_raises_or_returns(
                    spec,
                    lambda m=mutated: replay.validate_fit_manifest(
                        m, allow_placeholder=True, context=spec["id"]))

    def _resolved_artifact_case(self, case_id, cache):
        if case_id in cache:
            return copy.deepcopy(cache[case_id])
        raw = next(case for case in self.fixtures["artifactEligibilityCases"]
                   if case["id"] == case_id)
        if "base" in raw:
            resolved = self._resolved_artifact_case(raw["base"], cache)
        elif "legacy" in raw:
            resolved = {
                "legacy": copy.deepcopy(raw["legacy"]),
                "envelope": None,
                "evaluate": {},
                "envelopeMutations": [],
            }
        else:
            resolved = {
                "legacy": None,
                "envelope": copy.deepcopy(raw["envelope"]),
                "evaluate": {},
                "envelopeMutations": [],
            }
        if resolved["envelope"] is not None:
            for entry in raw.get("argsSet", []):
                if len(entry) == 2:
                    path, value = entry
                else:
                    path, value = entry[:-1], entry[-1]
                apply_mutation(resolved["envelope"]["args"],
                               ["set", path, value])
            for entry in raw.get("argsDelete", []):
                path = entry[0] if len(entry) == 1 else entry
                apply_mutation(resolved["envelope"]["args"],
                               ["delete", path])
        resolved["envelopeMutations"].extend(
            copy.deepcopy(raw.get("envelopeMutations", [])))
        resolved["evaluate"].update(copy.deepcopy(raw.get("evaluate", {})))
        resolved["expect"] = copy.deepcopy(raw["expect"])
        resolved["id"] = case_id
        cache[case_id] = resolved
        return copy.deepcopy(resolved)

    def test_artifact_eligibility_cases(self):
        cache = {}
        for raw in self.fixtures["artifactEligibilityCases"]:
            case = self._resolved_artifact_case(raw["id"], cache)
            evaluate = case["evaluate"]
            if case["legacy"] is not None:
                record = replay.parse_artifact_record(
                    case["legacy"]["name"],
                    replay.pack(case["legacy"]["body"]))
            else:
                envelope_spec = case["envelope"]
                envelope = replay.make_artifact(
                    envelope_spec["kind"], envelope_spec["payload"],
                    **envelope_spec["args"])
                for operation in case["envelopeMutations"]:
                    apply_mutation(envelope, operation)
                record = replay.parse_artifact_record(
                    replay.artifact_key(envelope), replay.pack(envelope))
            self.assertIsNotNone(record, case["id"])
            eligible, reason, labels = replay.evaluate_artifact_eligibility(
                record,
                origin=evaluate["origin"],
                target_date=evaluate.get("targetDate"),
                model_version=evaluate.get("modelVersion"),
                scoring_version_value=evaluate.get("scoringVersion"),
                version=evaluate.get("version"),
            )
            expected = case["expect"]
            self.assertEqual(eligible, expected["eligible"],
                             f"{case['id']}: {reason} {labels}")
            self.assertEqual(reason, expected["reason"],
                             f"{case['id']}: {reason} {labels}")
            for label in expected.get("labelsContains", []):
                self.assertIn(label, labels, case["id"])

    def test_availability_known_bound_and_identity_cases(self):
        for case in self.fixtures["availabilityCases"]:
            function = lambda c=case: replay.validate_available_by_origin(
                c["availableAt"], origin=c["origin"],
                allow_unknown=c.get("allowUnknown", True),
                context=c["id"])
            result = self.assert_raises_or_returns(case, function)
            if case.get("expectValid"):
                self.assertEqual(result, case["expected"], case["id"])
        for case in self.fixtures["knownDateBoundCases"]:
            value = replay.known_date_bound(
                case["origin"], case.get("targetDate"), policy=case["policy"])
            self.assertEqual(value, case["expected"], case["id"])
        for case in self.fixtures["canonicalIdentityCases"]:
            identity = replay.canonical_identity(
                origin=case["origin"], target_date=case["targetDate"],
                game_id=case["gameId"], player_id=case["playerId"])
            assert_values_equal(self, case["expected"], identity, case["id"])

    def test_repeated_lead_origins_checked_per_origin(self):
        spec = self.fixtures["repeatedLeadOriginCases"]
        case_ids = set()
        outcome_ids = set()
        for lead in spec["leads"]:
            identity = replay.canonical_identity(
                origin=lead["origin"], target_date=spec["targetDate"],
                game_id=spec["gameId"], player_id=spec["playerId"])
            case_ids.add(identity["caseId"])
            outcome_ids.add(identity["outcomeId"])
            validation = {
                "id": f"lead_{lead['leadDays']}",
                "expectValid": lead["expectValid"],
                "errorContains": lead.get("errorContains", []),
            }
            result = self.assert_raises_or_returns(
                validation,
                lambda l=lead: replay.validate_information_cutoff(
                    spec["cutoff"], origin=l["origin"],
                    target_date=spec["targetDate"],
                    context=f"lead {l['leadDays']}"))
            if lead["expectValid"]:
                self.assertEqual(result, lead.get("expectedValue"))
        self.assertEqual(len(case_ids), len(spec["leads"]))
        self.assertEqual(len(outcome_ids), 1)
        fold_leads = spec["foldLeads"]
        for entry in fold_leads["entries"]:
            validation = {
                "id": f"fold_lead_{entry['leadDays']}",
                "expectValid": entry["expectValid"],
                "errorContains": entry.get("errorContains", []),
            }
            result = self.assert_raises_or_returns(
                validation,
                lambda e=entry: replay.validate_information_cutoff(
                    fold_leads["cutoff"], origin=e["origin"],
                    target_date=spec["targetDate"], fold=fold_leads["fold"],
                    context=f"fold lead {e['leadDays']}"))
            if entry["expectValid"]:
                self.assertEqual(result, entry.get("expectedValue"))

    def test_artifact_v2_producer_consumer_origin_and_placeholder(self):
        producers = {case["id"]: case for case in
                     self.fixtures["fitManifestProducerCases"]}
        manifest = replay.make_fit_manifest(
            **producers["valid_authoritative_retrospective"]["producer"]["args"])
        with tempfile.TemporaryDirectory(prefix="pit-cutoff-fixture-") as tmp:
            artifact_dir = Path(tmp) / "artifact"
            saved = mr.save_artifact(
                artifact_dir, {"weights": [0.5, 0.5]},
                candidate_id="pit-fixture-candidate",
                candidate_version="pit-fixture-1",
                training_cutoff="2026-10-28",
                scoring_version=mr.PRIMARY_SCORING_VERSION,
                source_versions={"source": "synthetic_pit_cutoff_fixture"},
                fit_manifest=manifest,
            )
            self.assertEqual(saved["artifactContractVersion"],
                             mr.ARTIFACT_CONTRACT_VERSION)
            self.assertEqual(saved["fitManifestVersion"],
                             replay.FIT_MANIFEST_VERSION)
            self.assertEqual(saved["cutoffContractVersion"],
                             replay.CUTOFF_CONTRACT_VERSION)
            self.assertEqual(saved["fitManifest"], manifest)
            loaded = mr.load_artifact(artifact_dir)
            self.assertEqual(loaded["manifest"]["fitManifest"], manifest)
            # Origin validation rejects an origin before the measurable cutoff.
            with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
                mr.load_artifact(
                    artifact_dir, origin="2026-10-24T12:00:00+00:00",
                    target_date="2026-10-29")
            # Origin validation accepts a later origin when every input and
            # artifact role cutoff strictly precedes it.
            validated = mr.load_artifact(
                artifact_dir, origin="2026-10-29T12:00:00+00:00",
                target_date="2026-10-29", require_authoritative=True)
            self.assertEqual(
                validated["manifest"]["fitManifest"]["fitInformationCutoff"],
                "2026-10-28")
            # Evaluated outcome overlap is rejected by the shared seam.
            with self.assertRaisesRegex(ValueError, "evaluated outcome"):
                mr.load_artifact(
                    artifact_dir, origin="2026-10-29T12:00:00+00:00",
                    target_date="2026-10-29",
                    evaluated_outcome_ids=["2026-10-27|g1|p1"])
            # Placeholder fixture mock: loadable and hash-verifiable without
            # origin, but never valid point-in-time evidence.
            placeholder_dir = Path(tmp) / "placeholder"
            placeholder_saved = mr.save_artifact(
                placeholder_dir, {"mock": True},
                candidate_id="fixture-mock",
                candidate_version="fixture-mock-v1",
                training_cutoff="fixture_mock_no_training_split",
            )
            self.assertEqual(
                placeholder_saved["fitManifest"]["fitManifestStatus"],
                replay.FIT_MANIFEST_PLACEHOLDER_STATUS)
            mr.load_artifact(placeholder_dir)
            with self.assertRaisesRegex(ValueError, "not valid point-in-time"):
                mr.load_artifact(
                    placeholder_dir, origin="2026-10-29T12:00:00+00:00",
                    target_date="2026-10-29")
            # Legacy v1 manifests are rejected on load.
            v1_dir = Path(tmp) / "legacy-v1"
            mr.save_artifact(
                v1_dir, {"weights": [1.0]}, candidate_id="legacy",
                candidate_version="legacy-v1", training_cutoff="2026-10-28")
            manifest_path = v1_dir / "artifact_manifest.json"
            legacy_body = json.loads(manifest_path.read_text())
            legacy_body["artifactContractVersion"] = \
                mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS[0]
            manifest_path.write_text(json.dumps(legacy_body))
            with self.assertRaisesRegex(
                    ValueError, "legacy artifact contract version"):
                mr.load_artifact(v1_dir)
        self.assertEqual(mr.load_artifact, mr.load_artifact)
        self.assertIsNotNone(mf.FEATURE_VERSION)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
