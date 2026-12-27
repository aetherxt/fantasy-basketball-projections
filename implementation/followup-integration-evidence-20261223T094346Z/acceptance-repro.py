"""Integrated follow-up goal acceptance reproductions (temporary DBs only)."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, ".")
W = Path("/tmp/opencode/fup-int-20261223T083728Z")

from fantasy_projections import (
    final_coverage as fc,
    final_resolution,
    lock_in,
    ml_ensemble as me,
    ml_ensemble_a10b as a10b,
    ml_ensemble_evidence as mee,
    ml_features as mf,
    ml_replay as mr,
    replay_origin,
    revision_store,
    service,
)
from fantasy_projections.service import _save_appearances, connect
import fantasy_projections.test_revision_store as trs
import fantasy_projections.test_final_coverage as tfc
import fantasy_projections.test_lock_in_evidence as tle
import fantasy_projections.test_ml_origin_universe as b03b
import fantasy_projections.test_ml_ensemble_evidence as tmee

out = {}


def emit(name, value):
    out[name] = value
    print(f"[{name}] {json.dumps(value, sort_keys=True, default=str)}")


with tempfile.TemporaryDirectory(prefix="fup-int-repro-", dir=str(W / "tmp")) as tmp:
    tmp = Path(tmp)

    # B01: backdated 19/17 and identical earlier verified revision.
    db = connect(tmp / "b01.db")
    try:
        later = trs.period_fields(
            dict(trs.app_row(19), disciplineVerified=True, tf=0, ff=0),
            include_closing=True)
        _save_appearances(db, [later], trs.T3)
        earlier = dict(trs.app_row(17), fgm=6, disciplineVerified=False,
                       tf=0, ff=0)
        earlier.pop("starter", None)
        summary = _save_appearances(
            db, [earlier], trs.T2, verified_backdated=True)
        at_t2 = revision_store.resolve_at(
            db, revision_store.APPEARANCE, "g1", "p1",
            "2026-12-12T12:00:00+00:00")
        at_t3 = revision_store.resolve_at(
            db, revision_store.APPEARANCE, "g1", "p1",
            "2026-12-13T12:00:00+00:00")
        # identical coherent row at T3 then T2 (new game/player)
        coherent = trs.app_row(21, game="g2", player="p2")
        _save_appearances(db, [coherent], trs.T3)
        identical_summary = _save_appearances(
            db, [dict(coherent)], trs.T2, verified_backdated=True,
            merge_periods=False)
        identical_t2 = revision_store.resolve_at(
            db, revision_store.APPEARANCE, "g2", "p2",
            "2026-12-12T12:00:00+00:00")
        emit("B01", {
            "backdatedSummary": {
                "backdated": summary.get("backdated"),
                "corrected": summary.get("corrected")},
            "resolveT2": {
                "status": at_t2["status"],
                "pts": at_t2["body"]["pts"],
                "fgm": at_t2["body"]["fgm"],
                "disciplineVerified": at_t2["body"].get("disciplineVerified"),
                "starterPresent": "starter" in at_t2["body"],
                "quarterPresent": "quarter" in at_t2["body"],
                "closingPresent": "closing" in at_t2["body"],
                "interval": at_t2["interval"],
                "provenanceStatus": at_t2.get("provenanceStatus")},
            "resolveT3": {
                "pts": at_t3["body"]["pts"],
                "disciplineVerified": at_t3["body"].get("disciplineVerified"),
                "starter": at_t3["body"].get("starter"),
                "current": at_t3["current"]},
            "identicalEarlier": {
                "summary": identical_summary,
                "resolveT2Status": identical_t2["status"],
                "interval": identical_t2.get("interval")},
        })
    finally:
        db.close()

    # B02: identical Dec 4 refetch, Dec 5 correction.
    db = service.connect(tmp / "b02.db")
    try:
        tfc._seed_appearance(db, known="2026-12-02T10:00:00+00:00")
        games = [tfc._schedule_game()]
        t2 = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
        t4 = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
        t5 = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
        first = fc.catch_up_finals(
            db, games, t2, fetch=lambda game: tfc._payload())
        dec3_before = final_resolution.final_completion_at(
            db, "g1", "p1", "2026-12-03T12:00:00+00:00")
        cov_before = fc.load_coverage(db, "g1")
        again = fc.catch_up_finals(
            db, games, t4, fetch=lambda game: tfc._payload())
        dec3_after = final_resolution.final_completion_at(
            db, "g1", "p1", "2026-12-03T12:00:00+00:00")
        cov_after_refetch = fc.load_coverage(db, "g1")
        corrected_payload = tfc._payload(
            "g1",
            home_players=[tfc._dnp_player("p1", "Coach's Decision")],
            away_players=[tfc._played_player("p2")])
        change = fc.catch_up_finals(
            db, games, t5, fetch=lambda game: corrected_payload)
        dec3_after_correction = final_resolution.final_completion_at(
            db, "g1", "p1", "2026-12-03T12:00:00+00:00")
        dec6 = final_resolution.final_completion_at(
            db, "g1", "p1", "2026-12-06T12:00:00+00:00")
        dec1_before = final_resolution.final_completion_at(
            db, "g1", "p1", "2026-12-01T12:00:00+00:00")
        emit("B02", {
            "dec2Apply": {"status": first["status"],
                          "corrections": first["corrections"]},
            "dec3Before": {
                "blocksScoring": dec3_before["blocksScoring"],
                "finalKnownFrom": dec3_before["finalKnownFrom"],
                "stateRevision": dec3_before.get("stateRevision")},
            "dec4Refetch": {
                "status": again["status"],
                "rechecked": again["rechecked"],
                "corrections": again["corrections"],
                "finalKnownFrom": cov_after_refetch["final_known_from"],
                "revisionSame": (cov_after_refetch["final_revision"]
                                 == cov_before["final_revision"])},
            "dec3AfterRefetch": {
                "blocksScoring": dec3_after["blocksScoring"],
                "finalKnownFrom": dec3_after["finalKnownFrom"],
                "stateRevisionSame": (dec3_after.get("stateRevision")
                                      == dec3_before.get("stateRevision"))},
            "dec5Correction": {
                "status": change["status"],
                "corrections": change["corrections"]},
            "dec3AfterCorrection": {
                "blocksScoring": dec3_after_correction["blocksScoring"],
                "finalKnownFrom": dec3_after_correction["finalKnownFrom"],
                "playerStatus": dec3_after_correction.get(
                    "playerCoverage", {}).get("status")},
            "dec6AfterCorrection": {
                "blocksScoring": dec6["blocksScoring"],
                "finalKnownFrom": dec6["finalKnownFrom"],
                "playerStatus": dec6.get("playerCoverage", {}).get("status"),
                "stateRevisionDiffers": (dec6.get("stateRevision")
                                         != dec3_after_correction.get("stateRevision"))},
            "dec1Before": {
                "blocksScoring": dec1_before["blocksScoring"],
                "reason": dec1_before.get("reason")},
        })
    finally:
        db.close()

    # B03a: date-only tampered aggregate flag; tampered manifest membership.
    prior_day = "2026-12-01"
    origin = "2026-12-02T12:00:00+00:00"
    prov = mf.make_case_input_provenance(
        [{"source": "appearances", "revisionId": "date-only-rev",
          "availableAt": prior_day,
          "evidenceQuality": "date_level_approximation"}],
        origin=origin, player_id="p1", game_id="g1", target_date="2026-12-03")
    prov["authoritative"] = True
    prov["diagnosticOnly"] = False
    prov["cohortTag"] = None
    try:
        validated = mf.validate_case_input_provenance(
            prov, origin=origin, require_authoritative=True,
            allow_diagnostic=False)
        rejected = {"raised": False, "authoritative": validated.get(
            "authoritative"), "status": validated.get("status"),
            "rejectionReasons": validated.get("rejectionReasons")}
    except Exception as error:
        rejected = {"raised": True, "error": str(error)[:180]}
    package = tmee.build_real_contract_package()
    tampered = copy.deepcopy(package)
    cm = tampered["caseManifest"]
    cm["cases"].append(copy.deepcopy(cm["cases"][0]))
    tmee._rehash_case_manifest(cm)
    try:
        mee.validate_ensemble_package(tampered, min_draw_count=4)
        manifest_rejection = {"raised": False}
    except Exception as error:
        manifest_rejection = {"raised": True,
                              "code": getattr(error, "code", None),
                              "message": str(error)[:160]}
    emit("B03a", {"tamperedDateOnly": rejected,
                  "duplicateManifestCase": manifest_rejection})

    # B03b: fixture CLI origin-universe and outcome-mutation invariance.
    fixture = b03b.load_fixture()
    fixture_db = b03b.build_fixture_db(tmp / "b03b-fixture.sqlite3", fixture)
    summary, dataset, manifest = b03b.build_cli_dataset(
        fixture_db, tmp / "b03b-out")
    base_pm = dataset["caseManifest"]["pregameOpportunityMembership"]
    mutated_db = tmp / "b03b-fixture-remove.sqlite3"
    import shutil
    shutil.copyfile(fixture_db, mutated_db)
    b03b._rewrite_outcomes(mutated_db, "remove")
    m_summary, m_dataset, m_manifest = b03b.build_cli_dataset(
        mutated_db, tmp / "b03b-out-remove")
    mutated_pm = m_dataset["caseManifest"]["pregameOpportunityMembership"]
    emit("B03bFixture", {
        "datasetMode": summary.get("datasetMode"),
        "authoritativeCaseCount": summary.get("authoritativeCaseCount"),
        "diagnosticCaseCount": summary.get("diagnosticCaseCount"),
        "caseCount": summary.get("caseCount"),
        "pregameMembershipUnchangedOnRemoval": (
            mutated_pm["membershipSha256"] == base_pm["membershipSha256"]
            and mutated_pm["caseIdsSha256"] == base_pm["caseIdsSha256"]
            and mutated_pm["entries"] == base_pm["entries"]),
        "mutatedAttachmentCounts": m_dataset[
            "outcomeAttachmentManifest"]["counts"][
                "byAttachmentStatus"],
    })

    # B04: real-labeled synthetic pipeline refusal + direct fitter refusal.
    synth_pkg = mee.build_synthetic_evidence_package(ensemble_kind="score_only")
    try:
        me.run_package_pipeline(
            synth_pkg, evidence_kind="real", bootstrap_replicates=2000,
            created_utc="2026-12-22T00:00:00Z")
        pipeline_refusal = {"raised": False}
    except Exception as error:
        pipeline_refusal = {
            "raised": True, "type": type(error).__name__,
            "code": getattr(error, "code", None),
            "message": str(error)[:180]}
    # Direct fitter probe with synthetic fixture cases asked as real.
    synth_pkg2 = mee.build_synthetic_evidence_package(ensemble_kind="score_only")
    validated = mee.validate_ensemble_package(
        synth_pkg2, evidence_kind="synthetic_fixture")
    cases = validated["cohort"]["cases"]
    folds = {str(f): [c for c in cases
                      if c.get("fold") is not None and int(c["fold"]) == f]
             for f in (1, 2, 3, 4)}
    dev = [c for c in cases if c["split"] == "development"]
    try:
        a10b.fit_weights_on_earlier_folds(
            folds, component_ids=validated["componentIds"],
            baseline_component_id="released_baseline",
            development_cases_for_boundary=dev,
            earliest_evaluated_origin=min(
                (c["origin"] for c in dev), key=replay_origin.parse_timestamp),
            earliest_evaluated_target=min(c["targetDate"] for c in dev),
            scoring_weights=validated["scoringWeights"],
            scoring_version=validated["scoringVersion"],
            league_id=validated["leagueId"], ensemble_kind="score_only",
            evidence_kind="real", package=synth_pkg2,
            created_utc="2026-12-22T00:00:00Z",
            evaluated_outcome_ids=sorted({c["outcomeId"] for c in dev}))
        fitter_refusal = {"raised": False}
    except Exception as error:
        fitter_refusal = {
            "raised": True, "type": type(error).__name__,
            "code": getattr(error, "code", None),
            "message": str(error)[:180]}
    # CLI real-mode refusal on synthetic package JSON.
    pkg_path = tmp / "b04-synthetic.json"
    pkg_path.write_text(json.dumps(synth_pkg), encoding="utf-8")
    cli = subprocess.run(
        [sys.executable, "-m", "fantasy_projections", "ml", "ensemble-fit",
         "--input", str(pkg_path), "--evidence-kind", "real",
         "--bootstrap-replicates", "2000"],
        capture_output=True, text=True, timeout=120)
    emit("B04", {
        "pipelineRefusal": pipeline_refusal,
        "directFitterRefusal": fitter_refusal,
        "cliRefusal": {
            "returncode": cli.returncode,
            "stdout": (cli.stdout or "")[:200],
            "stderr": (cli.stderr or "")[:200]},
    })

    # B05: boundaries, Dec1 accepted development, frozen parameters rejected.
    boundary_dates = ["2026-11-30", "2026-12-01", "2026-12-15",
                      "2026-12-16", "2027-01-31", "2027-02-01",
                      "2027-03-31", "2027-04-01"]
    try:
        me._validate_activation_block_dates(
            "development", [{"caseId": "dec1",
                             "targetDate": "2026-12-01"}])
        dec1_accepted = True
    except Exception as error:
        dec1_accepted = f"rejected: {error}"
    rejections = {}
    for label, kwargs in (
            ("bootstrap1", {"evidence_kind": "real",
                            "bootstrap_replicates": 1,
                            "bootstrap_seed": 20261220,
                            "grids": {"development": list(me.DEVELOPMENT_THRESHOLDS)},
                            "subgroup_min_outcomes": 50,
                            "subgroup_min_weeks": 4}),
            ("seed1", {"evidence_kind": "real",
                       "bootstrap_replicates": 2000,
                       "bootstrap_seed": 1,
                       "grids": {"development": list(me.DEVELOPMENT_THRESHOLDS)},
                       "subgroup_min_outcomes": 50,
                       "subgroup_min_weeks": 4}),
            ("grid", {"evidence_kind": "real",
                      "bootstrap_replicates": 2000,
                      "bootstrap_seed": 20261220,
                      "grids": {"development": [10.0, 15.0, 20.0, 25.0]},
                      "thresholds": (10.0, 15.0, 20.0, 25.0),
                      "subgroup_min_outcomes": 50,
                      "subgroup_min_weeks": 4})):
        try:
            me.validate_real_gate_parameters(**kwargs)
            rejections[label] = "accepted"
        except Exception as error:
            rejections[label] = str(error)[:120]
    fake_case = {"caseId": "c1", "components": {
        "released_baseline": {"scoreDraws": [1.0] * 319,
                              "drawCount": 319}}}
    try:
        me.validate_real_draw_counts([fake_case], minimum=320)
        draw_rejection = "accepted"
    except Exception as error:
        draw_rejection = str(error)[:120]
    emit("B05", {
        "boundaries": {day: mf.split_for_corrected_date(day)
                       for day in boundary_dates},
        "dec1DevelopmentAccepted": dec1_accepted,
        "paramRejections": rejections,
        "draw319Rejected": draw_rejection,
    })

    # B06: manual claim import and decision classification.
    db = connect(tmp / "b06.db")
    try:
        tle.standard_snapshot(db)
        imported = lock_in.import_evidence(
            db,
            tle.evidence_payload(
                sourceEvidenceId="unverified-manual-claim", detail=None),
            now="2026-12-20T12:05:00+00:00")
        decision = tle.record_decision(
            db, now="2026-12-20T12:10:00+00:00",
            evidence_id=imported["evidenceId"])
        emit("B06", {
            "imported": {
                "verified": imported["verified"],
                "verificationStatus": imported["verificationStatus"],
                "verificationMethod": imported["verificationMethod"],
                "verificationBlockers": imported["verificationBlockers"]},
            "decision": {
                "evidenceClass": decision["evidenceClass"],
                "verificationStatus": decision["verificationStatus"],
                "authoritativeVerified": decision["authoritativeVerified"],
                "authoritativeProspectiveEligible": decision[
                    "authoritativeProspectiveEligible"],
                "prospectiveBlockers": decision["prospectiveBlockers"]},
        })
    finally:
        db.close()

print("ACCEPTANCE_RESULT", json.dumps(out, sort_keys=True, default=str))
