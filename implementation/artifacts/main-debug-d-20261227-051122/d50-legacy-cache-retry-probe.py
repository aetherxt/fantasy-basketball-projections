"""D50 evidence: identical same-origin refresh retry after legacy calibration
cache conversion must stay idempotent.

Run from the project root:
  OPENBLAS_NUM_THREADS=2 PYTHONPATH=. fantasy_projections/.venv/bin/python /tmp/opencode/d50_legacy_cache_retry_defect.py

A legacy unversioned ``validation:<scoring>:<version>`` cache row is eligible
under D01b, so the first refresh converts it to a versioned artifact
(``source="refresh_cached_legacy"``) without refitting.  The first snapshot's
``_artifact.approximationLabels`` comes from the legacy selection
(``ARTIFACT_AVAILABILITY_UNKNOWN``, ``LEGACY_UNVERSIONED_ARTIFACT``,
``RETROSPECTIVE_ARTIFACT_NOT_STRICT_PROSPECTIVE``).  Under D12/A13a an
identical same-origin retry must keep one snapshot at ``stamp`` and record no
publication conflict; selection of the converted non-strict artifact must
reconstruct the same labels.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from fantasy_projections import revision_store
from fantasy_projections.model import VERSION, scoring_version
from fantasy_projections.service import connect, pack, unpack
from fantasy_projections.test_replay_origin import (
    STANDARD_WEIGHTS, _refresh_scope, build_refresh_fixture,
    deployable_calibration_payload, run_refresh)


def main():
    weights = {str(key): float(value)
               for key, value in STANDARD_WEIGHTS.items()}
    score_version = scoring_version(weights)
    with TemporaryDirectory() as tmp:
        db = connect(Path(tmp) / "legacy-retry.db")
        try:
            fixture = build_refresh_fixture(db)
            legacy = deployable_calibration_payload(
                fixture["coverage"], scope=_refresh_scope(),
                fit_information_cutoff=fixture["issued"],
                source="legacy_calibration")
            legacy_key = f"validation:{score_version}:{VERSION}"
            db.execute("INSERT OR REPLACE INTO inputs VALUES (?,?)",
                       (legacy_key, pack(legacy)))
            db.commit()
            no_fit = mock.Mock(side_effect=AssertionError("unexpected refit"))
            first = run_refresh(db, fixture, no_fit)
            stamp = fixture["issued"]
            print("first issuedAt:", first["issuedAt"])
            rows0 = db.execute(
                "SELECT issued,body FROM snapshots ORDER BY issued").fetchall()
            first_artifact = unpack(rows0[0][1])["validation"]["_artifact"]
            print("first snapshot _artifact:", first_artifact)

            retry = run_refresh(db, fixture, no_fit)
            rows = db.execute(
                "SELECT issued,body FROM snapshots ORDER BY issued").fetchall()
            conflicts = revision_store.publication_conflicts(db)
            print("identical retry issuedAt:", retry["issuedAt"])
            print("snapshot issueds:", [row[0] for row in rows])
            print("conflicts:",
                  [(c["candidateIssued"], c["allocatedIssued"],
                    c["resolution"]) for c in conflicts])
            if len(rows) > 1:
                retry_artifact = unpack(rows[1][1])["validation"]["_artifact"]
                print("retry snapshot _artifact:", retry_artifact)
            print("EXPECTED: retry issuedAt == stamp ==", stamp,
                  "| one snapshot | 0 conflicts")
        finally:
            db.close()


if __name__ == "__main__":
    main()
