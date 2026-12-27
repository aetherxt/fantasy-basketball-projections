# Corrective goal — checkpoint 3 freeze evidence (`20261222T132741Z`)

Status: **frozen available evidence with explicit authoritative blockers**.

This directory contains the machine-readable checkpoint-3 freeze metadata and raw evidence used by the integration coordinator. It does **not** contain a frozen authoritative real dataset or a real released comparator package, because those authoritative inputs are unavailable (see `freeze-manifest.json` → `evidenceBlockers`). The retained real 127,638-case A12b matrix is diagnostic retrospective fallback only (not point-in-time authoritative) and its full files are not present in integration; only the hashed audit summary and reproducible build command are preserved.

- `freeze-manifest.json` — frozen code/data/score/threshold/cutoff/seed contract metadata, released-comparator blocker status, authorizations, reproducibility commands and artifact hashes.
- `membership.json` — fixture case/outcome membership, rolling fold contract, real diagnostic reference and actual restored-baseline evidence coverage.
- `fixture_primary_manifest.json` — byte copy of the frozen synthetic fixture manifest.
- `a12b_real_audit_summary.json` — byte copy of the A12b real retrospective diagnostic audit summary (non-authoritative).
- `a17b_restored_db_coverage.json` — byte copy of the A17b read-only restored-baseline grade-evidence coverage probe.
- `source-revision-coverage.json` — exact restored-baseline source cutoff, row counts, snapshot/input inventory, actual grade-eligibility coverage and unresolved inputs.
- `db-migration-evidence.json` — fresh baseline-copy migration verification (twice, integrity/FK, preserved counts/snapshot/decision rows, ledger rows).
- `production-defaults-verification.json` — restored-copy production CLI/default checks (strict Lock-In, retention off, no `_research`, read-only after migration).
- `validation-results.json` — full merged regression, compile, strict JSON/OpenAPI, fixture checksum, DB and preservation verification results.
- `merge-log.json` — ordered per-assignment patch/report hashes, resolution notes and state snapshot (A17b completed/integrated; A07/A08/A09a-d pending).
- `full-regression-test.log` — full merged test log.
- `SHA256SUMS` — checksums of all files in this directory (verify with `sha256sum -c SHA256SUMS`).

Source manifest: `../integration-source-manifest-20261222T132741Z.json` (raw SHA-256 `c38fded880a34820906b9a3c1630a084a5ade4e8cb433bd927fd28e8f41902f4`).
