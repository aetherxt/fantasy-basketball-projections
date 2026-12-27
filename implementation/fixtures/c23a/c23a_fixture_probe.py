"""Generate/verify the synthetic C23a composed-head donor evidence fixture.

Synthetic contract-only; uses the C23a track source on PYTHONPATH and never
writes real evidence, databases or main/shared existing files.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from fantasy_projections import ml_components as mc
from fantasy_projections import ml_components_a09d as a09d
from fantasy_projections import ml_components_real as mcr
from fantasy_projections import ml_composer_evidence as mce
from fantasy_projections import ml_counts_oof as mco
from fantasy_projections import ml_features as mf
from fantasy_projections import ml_replay as mr


def _canonical_sha256(value):
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()


def _clean_outcome(fixture, oid):
    outcome = copy.deepcopy(fixture["outcomes"][oid])
    outcome.pop("gradingFinal", None)
    outcome["source"] = "appearance_revisions_as_of_fit_cutoff"
    known = outcome.get("revisionKnownFrom")
    outcome["revisionKnownFrom"] = known
    outcome["revisionAvailableAt"] = known
    outcome["revisionId"] = (
        "appearance_revisions:" + _canonical_sha256({"oid": oid})[:32])
    outcome["revisionProvenance"] = {
        "source": "appearance_revisions",
        "revisionId": outcome["revisionId"],
        "bodySha256": _canonical_sha256(outcome.get("boxScore") or {}),
        "knownFrom": known,
        "availableAt": known,
        "authoritative": True,
        "diagnosticOnly": False,
    }
    outcome["authoritative"] = True
    outcome["diagnosticOnly"] = False
    outcome["notRealEvidence"] = False
    outcome["syntheticOnly"] = False
    outcome["league"] = mr.PRIMARY_LEAGUE["leagueId"]
    return outcome


def _mock_block(training_sets):
    heads = {}
    identities = {}
    for kind in ("minutes", "shooting", "counts"):
        fit_manifest = {
            "trainingOutcomeIds": list(training_sets.get(kind, [])),
            "fitInformationCutoff": "2025-12-20T23:59:59+00:00",
            "maxInputAvailability": "2025-12-19T12:00:00+00:00",
            "modelVersion": f"{kind}-model-1",
            "evidenceKind": "real",
        }
        heads[kind] = SimpleNamespace(
            fit_manifest=fit_manifest,
            candidateVersion=f"{kind}-model-1",
            source_version=f"{kind}-source-1",
            synthetic_only=False, not_real_evidence=False)
        identities[kind] = {
            "trainingCutoff": "2025-12-20T23:59:59+00:00",
            "maxInputAvailability": "2025-12-19T12:00:00+00:00",
            "fitManifestSha256": _canonical_sha256(fit_manifest),
            "evidenceKind": "real",
            "syntheticOnly": False,
            "fitManifestAuthoritative": True,
        }
    block_entry = {
        "available": True, "blockId": "probe", "fold": 1,
        "syntheticOnly": False, "evidenceKind": "real",
        "maxHeadCutoff": "2025-12-20T23:59:59+00:00",
        "heads": heads, "identities": identities,
    }
    block_def = {
        "blockId": "probe", "fold": 1,
        "validationStart": "2026-01-01", "validationEnd": "2026-01-28",
    }
    return block_entry, block_def


def build_fixture():
    fixture = mco.build_synthetic_fold_fixture(players_per_date=1)
    oids = sorted(fixture["outcomes"])
    first, second = oids[0], oids[1]
    audit_outcome = copy.deepcopy(fixture["outcomes"][first])
    for key in ("revisionKnownFrom", "knownFrom", "revisionAvailableAt"):
        audit_outcome.pop(key, None)
    audit_outcome["disciplineVerified"] = False
    audit_block, audit_def = _mock_block({
        kind: [first] for kind in ("minutes", "shooting", "counts")})
    audit_pool, audit_identity = a09d.build_fold_donor_pool(
        {first: audit_outcome}, block_entry=audit_block,
        block_definition=audit_def,
        scoring_weights=dict(mr.PRIMARY_WEIGHTS),
        require_authoritative=True)

    clean_first = _clean_outcome(fixture, first)
    clean_second = _clean_outcome(fixture, second)
    clean_block, clean_def = _mock_block({
        kind: [first] for kind in ("minutes", "shooting", "counts")})
    strict_pool, strict_identity = a09d.build_fold_donor_pool(
        {first: clean_first}, block_entry=clean_block,
        block_definition=clean_def,
        scoring_weights=dict(mr.PRIMARY_WEIGHTS),
        require_authoritative=True)

    missing = copy.deepcopy(clean_first)
    missing.pop("disciplineVerified", None)
    for field in ("pf", "tf", "ff"):
        missing["boxScore"].pop(field, None)
    active_report = {}
    active_donors = mc.donor_pool_from_outcomes(
        {first: missing}, scoring_weights=dict(mr.PRIMARY_WEIGHTS),
        require_authoritative=True, report=active_report)
    zero_weights = dict(mr.PRIMARY_WEIGHTS)
    zero_weights["tf"] = 0.0
    zero_weights["ff"] = 0.0
    zero_donors = mc.donor_pool_from_outcomes(
        {first: missing}, scoring_weights=zero_weights,
        require_authoritative=True)
    dated = _clean_outcome(fixture, first)
    dated["revisionKnownFrom"] = "2025-10-28"
    dated["revisionAvailableAt"] = "2025-10-28"
    dated["revisionProvenance"]["knownFrom"] = "2025-10-28"
    dated["revisionProvenance"]["availableAt"] = "2025-10-28"
    dated_strict = mc.donor_pool_from_outcomes(
        {first: dated}, scoring_weights=dict(mr.PRIMARY_WEIGHTS),
        require_authoritative=True)
    dated_diagnostic = mc.donor_pool_from_outcomes(
        {first: dated}, scoring_weights=dict(mr.PRIMARY_WEIGHTS))

    # Earlier verified revision vs later corrected current outcome map.
    day = str(fixture["outcomes"][first]["targetDate"])[:10]
    game = str(fixture["outcomes"][first]["gameId"])
    player = str(fixture["outcomes"][first]["playerId"])
    early_row = {
        "player": player, "game": game, "date": day,
        "team": "1610612738", "opponent": "1610612747",
        "status": "played", "min": 32.0,
        **copy.deepcopy(fixture["outcomes"][first]["boxScore"]),
        "disciplineVerified": True, "starter": True,
        "known_from": "2025-10-28T12:00:00+00:00",
    }
    late_row = copy.deepcopy(early_row)
    late_row.update({"fgm": 8, "fg3m": 3, "ftm": 2, "pts": 21,
                     "known_from": "2025-12-28T12:00:00+00:00"})
    store = mf.OutcomeRevisionStore({
        "appearance_revisions": [dict(
            early_row, current=False, sourceTable="appearance_revisions")],
        "appearances": [dict(late_row, current=True)],
    })
    current_late = _clean_outcome(fixture, first)
    current_late["revisionKnownFrom"] = "2025-12-28T12:00:00+00:00"
    current_late["revisionAvailableAt"] = "2025-12-28T12:00:00+00:00"
    current_late["revisionId"] = "appearances:current-late"
    current_late["revisionProvenance"].update({
        "knownFrom": "2025-12-28T12:00:00+00:00",
        "availableAt": "2025-12-28T12:00:00+00:00",
        "revisionId": "appearances:current-late"})
    current_late["boxScore"].update({
        "fgm": 8, "fg3m": 3, "ftm": 2, "pts": 21, "fga": 12, "fg3a": 5})
    store_pool, store_identity = a09d.build_fold_donor_pool(
        {first: current_late}, block_entry=clean_block,
        block_definition=clean_def,
        scoring_weights=dict(mr.PRIMARY_WEIGHTS),
        require_authoritative=True, revision_store=store)
    earlier_revision = (store_pool.donors[0]["revisionId"]
                        if len(store_pool) else None)
    earlier_pts = store_pool.donors[0]["line"]["pts"] if len(store_pool) else None

    # Independent donor manifest is the only supported union path.
    disjoint_block, disjoint_def = _mock_block({
        "minutes": [first], "shooting": [second],
        "counts": [first, second]})
    union_pool, union_identity = a09d.build_fold_donor_pool(
        {first: clean_first, second: clean_second},
        block_entry=disjoint_block, block_definition=disjoint_def,
        scoring_weights=dict(mr.PRIMARY_WEIGHTS),
        require_authoritative=True)
    manifest = mce.build_donor_evidence_manifest(
        {first: clean_first, second: clean_second},
        fit_information_cutoff="2025-12-20T23:59:59+00:00",
        scoring_weights=dict(mr.PRIMARY_WEIGHTS),
        membership={"fitOutcomeIds": [first, second],
                    "evaluationOutcomeIds": ["2099-01-01|GX|PX"]},
        scope={"leagueId": mr.PRIMARY_LEAGUE["leagueId"],
               "season": clean_first["season"]},
        model_version="manifest-model-1", embed_outcomes=True)
    manifest_pool, manifest_identity = a09d.build_fold_donor_pool(
        {first: clean_first, second: clean_second},
        block_entry=disjoint_block, block_definition=disjoint_def,
        scoring_weights=dict(mr.PRIMARY_WEIGHTS),
        require_authoritative=True, donor_manifest=manifest,
        expected_model_version="manifest-model-1")
    return {
        "fixtureVersion": "c23a-composer-donor-evidence-fixture-1",
        "contractVersion": mce.COMPOSER_EVIDENCE_CONTRACT_VERSION,
        "cutoffContractVersion": mce.COMPOSER_CUTOFF_CONTRACT_VERSION,
        "donorManifestVersion": mce.DONOR_MANIFEST_VERSION,
        "donorLedgerVersion": mce.DONOR_LEDGER_VERSION,
        "syntheticOnly": True,
        "notRealEvidence": True,
        "authoritative": False,
        "fixtureClassification": "contract_fixture",
        "warning": (
            "Synthetic contract fixture only; not real OOF/donor evidence, "
            "never count toward coverage/pairing/gates or activation."),
        "scoringWeights": {
            "primary": mr.PRIMARY_WEIGHTS,
            "zeroDiscipline": zero_weights,
        },
        "inputs": {
            "auditUnknownTimeOutcome": audit_outcome,
            "genuineStructureOutcome": clean_first,
            "missingDisciplineOutcome": missing,
            "dateOnlyOutcome": dated,
            "revisionStore": {
                "appearanceRevisions": [dict(
                    early_row, current=False,
                    sourceTable="appearance_revisions")],
                "appearances": [dict(late_row, current=True)],
                "currentLatestCorrectedOutcome": current_late,
            },
            "independentDonorManifest": manifest,
        },
        "expected": {
            "auditUnknownTimeDonor": {
                "strictDonorCount": len(audit_pool),
                "available": audit_identity["available"],
                "authoritative": audit_identity["authoritative"],
                "blockers": audit_identity["blockers"],
                "ledgerCount": len(audit_identity["ledger"]),
            },
            "genuineStructureDonor": {
                "strictDonorCount": len(strict_pool),
                "available": strict_identity["available"],
                "authoritative": strict_identity["authoritative"],
                "fitInformationCutoff": strict_identity["fitInformationCutoff"],
                "fitInformationCutoffSource": strict_identity[
                    "fitInformationCutoffSource"],
                "cutoffStrictlyBeforeAllEvaluatedOrigins": strict_identity[
                    "cutoffStrictlyBeforeAllEvaluatedOrigins"],
                "donorLinePts": strict_pool.donors[0]["line"]["pts"],
                "donorRevisionKnownFrom": strict_pool.donors[0][
                    "revisionKnownFrom"],
            },
            "missingDiscipline": {
                "activeStrictDonorCount": len(active_donors),
                "activeBlockers": active_report.get("blockers"),
                "zeroDisciplineStrictDonorCount": len(zero_donors),
                "zeroDisciplineRequired": (
                    zero_donors[0]["disciplineRequired"]
                    if zero_donors else None),
                "zeroDisciplineComplete": (
                    zero_donors[0]["disciplineComplete"]
                    if zero_donors else None),
                "zeroDisciplineMissingFields": (
                    zero_donors[0]["disciplineMissingFields"]
                    if zero_donors else []),
            },
            "dateOnlyObservation": {
                "strictDonorCount": len(dated_strict),
                "diagnosticDonorCount": len(dated_diagnostic),
                "diagnosticAvailabilityKind": (
                    dated_diagnostic[0]["availabilityKind"]
                    if dated_diagnostic else None),
                "diagnosticStrictEarlierEligible": (
                    dated_diagnostic[0]["strictEarlierEligible"]
                    if dated_diagnostic else None),
                "diagnosticAuthoritative": (
                    dated_diagnostic[0]["authoritative"]
                    if dated_diagnostic else None),
            },
            "laterCorrectionEarlierRevision": {
                "donorCount": len(store_pool),
                "selectedRevisionId": earlier_revision,
                "selectedLinePts": earlier_pts,
                "currentLatestLinePts": 21,
                "revisionKnownFrom": (
                    store_pool.donors[0]["revisionKnownFrom"]
                    if len(store_pool) else None),
                "resolutionSource": (
                    store_pool.donors[0]["resolutionSource"]
                    if len(store_pool) else None),
            },
            "independentDonorManifest": {
                "withoutManifestDonorCount": len(union_pool),
                "withoutManifestAvailable": union_identity["available"],
                "withoutManifestReason": union_identity["reason"],
                "withManifestDonorCount": len(manifest_pool),
                "withManifestAuthoritative": manifest_identity["authoritative"],
                "withManifestSourceType": manifest_identity["sourceType"],
                "withManifestLedgerCount": len(manifest_identity["ledger"]),
                "manifestSha256": manifest_identity["manifestSha256"],
            },
        },
        "exportBindingExpectations": {
            "exportVersion": a09d.A09D_EXPORT_VERSION,
            "legacyExportVersion": "goal-corrective-a09d-export-1",
            "armManifestVersion": a09d.A09D_ARM_MANIFEST_VERSION,
            "legacyArmManifestVersion": "goal-corrective-a09d-arm-manifest-1",
            "fallbackRequiredKeys": [
                "donorIdentitySha256", "donorSourceIdentity",
                "donorLedgerSha256", "donorAuthoritative",
            ],
            "legacyIncompleteDiagnosticStatus": "legacy_incomplete_diagnostic",
            "legacyAuthoritativeRejectCode": "legacy_incomplete_donor_manifest",
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--output", default=str(
        Path(__file__).resolve().parent /
        "c23a-composer-donor-evidence-fixture.json"))
    args = parser.parse_args()
    fixture = build_fixture()
    payload = json.dumps(fixture, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.write:
        Path(args.output).write_text(payload, encoding="utf-8")
        print(json.dumps({"written": args.output,
                          "sha256": hashlib.sha256(
                              payload.encode()).hexdigest()}, sort_keys=True))
    else:
        print(payload)


if __name__ == "__main__":
    main()
