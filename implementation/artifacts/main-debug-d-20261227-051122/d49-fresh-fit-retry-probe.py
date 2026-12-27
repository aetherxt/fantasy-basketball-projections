"""D44 evidence: identical same-origin refresh retry is not idempotent after a
fresh deployable calibration fit-install.

Run from the project root:
  OPENBLAS_NUM_THREADS=2 fantasy_projections/.venv/bin/python /tmp/opencode/d44_fresh_fit_retry_defect.py

Expected under D12/A13a idempotent-retry semantics: an identical second refresh
at the same issue timestamp keeps one snapshot at ``stamp`` and records no
publication conflict.  Observed: the first snapshot carries
``validation.deploymentValidation`` (set only on the fresh-fit snapshot) while
the stored calibration artifact selected on retry lacks it, so the rebuilt
body differs by that one key, ``_refresh`` records a same-publication conflict,
and a duplicate snapshot is allocated at ``...000001``.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from fantasy_projections import revision_store
from fantasy_projections.service import connect, unpack
from fantasy_projections.test_replay_origin import (
    _refresh_scope, build_refresh_fixture, deployable_calibration_payload,
    run_refresh)


def main():
    with TemporaryDirectory() as tmp:
        db = connect(Path(tmp) / "publication.db")
        try:
            fixture = build_refresh_fixture(db)
            fitted = deployable_calibration_payload(
                fixture["coverage"], scope=_refresh_scope(),
                fit_information_cutoff=fixture["issued"])
            first = run_refresh(db, fixture, mock.Mock(return_value=fitted))
            stamp = fixture["issued"]
            print("first issuedAt:", first["issuedAt"])
            # Re-running at the same origin must consume the installed artifact
            # without refitting.
            retry = run_refresh(
                db, fixture,
                mock.Mock(side_effect=AssertionError("unexpected refit")))
            rows = db.execute(
                "SELECT issued,body FROM snapshots ORDER BY issued").fetchall()
            conflicts = revision_store.publication_conflicts(db)
            print("identical retry issuedAt:", retry["issuedAt"])
            print("snapshot issueds:", [row[0] for row in rows])
            print("conflicts:",
                  [(c["candidateIssued"], c["allocatedIssued"],
                    c["resolution"]) for c in conflicts])
            first_validation = unpack(rows[0][1])["validation"]
            print("first snapshot validation keys:",
                  sorted(first_validation))
            if len(rows) > 1:
                retry_validation = unpack(rows[1][1])["validation"]
                print("retry snapshot validation keys:",
                      sorted(retry_validation))
                print("first-only keys:",
                      sorted(set(first_validation) - set(retry_validation)))
            print("EXPECTED: retry issuedAt == stamp ==", stamp,
                  "| one snapshot | 0 conflicts")
        finally:
            db.close()


if __name__ == "__main__":
    main()
