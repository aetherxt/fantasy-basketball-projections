# Stage 2 prospective storage, capacity and retention record (2026-12-28)

**Status:** capacity/retention and restore/rollback record prepared before live
capture. No official capture has been published and neither official store has
been created yet.

## Paths and ownership

| Path | Role | Mutability |
|---|---|---|
| `data/player-projections.sqlite3` | Main historical DB, read-only source | Never written by the live runner; hash checked before/after |
| `data/eval/prospective-2027/working/coverage.sqlite3` | Private lineage/working DB | Mutable only via isolated refresh + atomic promotion; not a capture store |
| `data/eval/prospective-2027/confirmation/` | Official append-only confirmation store | Immutable files + append-only `index.jsonl` |
| `data/eval/prospective-2027/holdout/` | Official append-only holdout store | Immutable files + append-only `index.jsonl` |
| `data/eval/prospective-2027/runs/<window>/...` | Per-capture audit/run summaries and staging paths | Retained for audit; not evidence of publication by itself |
| `data/eval/prospective-2027/working/refresh-runs/...` | Private preparation source fetch logs/projections | Private lineage evidence; not official captures |

Main DB SHA-256 used for preparation:
`3b8ae1819d50515bc90b14da9da36d4eda9c64871c50eab850010fc5bb916693` (data
through 2026-12-15).

## Store layout

Each official window directory is its own `CaptureStore`:

- `index.jsonl` — append-only published/idempotent/rejected event index;
- `captures/<captureId>.json` — immutable manifests;
- `blobs/<sha256>.npy` — content-addressed score draws (3 arms x 320 float64
  draws per case);
- `sources/<sha256>.gz` — content-addressed retained metadata projections and
  non-outcome raw sources;
- `artifacts/<sha256>.<ext>` — content-addressed prepared feature bundles.

Existing files are never overwritten. Reusing identical content is idempotent;
conflicting content at the same origin or a second batch for the same target
date is rejected. Source and artifact files are content-addressed; only
published index events are captures.

## Capacity measurement and estimate

- Filesystem: `/dev/nvme0n1p6`, 117 GiB total, **5.4 GiB available** after the
  final rehearsal smoke on 2026-12-28 (96% used). The main DB is 102 MiB; the
  working DB is **372 MiB** (SHA-256
  `9cbb3e3239270f58c96d3c2c006c20af9fbf873ab60c6a46db22fbfc66815971`),
  with both archive seasons, 13 snapshots, 3 schedule revisions, 44,971
  appearances through 2026-12-27 and 2,460 final-coverage games. A temporary
  isolated copy plus WAL peaked at about 0.65-0.9 GiB during refresh and was
  removed after promotion. The working DB grew from 337 MiB after the initial
  preparation to 372 MiB after the final smoke refresh.
- The working DB build used a temporary isolated copy and temporary WAL; the
  temporary copy was deleted after promotion. The runner's capacity check
  happens after the refresh has finished, while the temporary copy is still
  present, so its free-space number already accounts for the refresh peak.
- Measured rehearsal store: the final smoke's 137-case/3-game capture used
  **5.6 MiB in the store** (capture manifest 3.1 MiB including 1,250 injury
  report edition metadata entries, 137 case records and 132 verification
  records; score draws 1.0 MiB; prepared artifacts 824 KiB including the
  704 KiB prepared manifest; sources 688 KiB; index 4 KiB) plus a 2.3 MiB run
  directory, for 7.9 MiB total output. The 3.1 MiB manifest is larger than a
  simple case list because of the retained injury-edition metadata and
  production-path verification records.
- Per-capture estimate:
  - score draws: `3 * 320 * 8 * N` bytes; 100 cases ≈ 0.8 MiB, 300 ≈ 2.3 MiB,
    700 ≈ 5.2 MiB;
  - sources, prepared bundle and manifests: roughly 4-6 MiB at the observed
    137-case scale and increasing with case count;
  - run-directory staging/audit: roughly 2-5 MiB.
  - Conservative planning bound: about **20 MiB per daily batch** at up to
    roughly 700 cases, covering both store and run directory.
- Window bound: 87 capture dates (28 confirmation + 59 holdout) at the
  conservative 20 MiB/day would be under 1.8 GiB. With the 372 MiB working DB,
  the roughly 0.9 GiB temporary refresh peak and the 1 GiB publication
  reserve, the current 5.4 GiB free provides margin. The audited slate averages
  only a few games per day, so actual usage should be below this bound. The
  filesystem is nevertheless at 96% usage; monitor free space before each
  batch.
- **Guard:** the runner refuses publication when free space is below
  `--min-free-bytes` (default 1 GiB). The current capacity check passes with
  substantial margin.

The worker/operator should re-run `df -h` before the first live origin and
record the values in the final live-start confirmation. The capacity guard
remains active at capture time.

## Retention policy

- **Official stores:** retain every published capture, manifest, content-
  addressed blob, source snapshot and prepared artifact. No automatic pruning,
  rewriting or deletion. Retain at least through the confirmation review, any
  holdout review and the final model-evaluation report; any later deletion
  requires a documented retention decision. Holdout records are retained even
  while holdout outcomes are sealed.
- **Run/audit directories:** retain for the same period. They contain fetch
  logs, generated summaries and source staging copies. Raw outcome-bearing
  bodies are not retained in either the official store or the official run
  sources.
- **Working DB:** private, mutable lineage state. It may be replaced after a
  successful refresh. It is not the official evidence source; captures carry
  their own manifests and source files.
- **Main DB:** remains the immutable historical baseline and rollback source.

## Restore and rollback record

- **Main DB:** pinned hash above. Preparation and capture open it only through
  a read-only SQLite backup and re-check its hash before/after each run. No
  live capture writes it.
- **Working DB rollback:** if the working DB is corrupt, lost or a refresh is
  suspect, remove/ignore it and rerun
  `stage2_live_capture_20261228.py --mode prepare`; it copies the unchanged main
  DB, runs the live refresh in a temporary isolated DB, verifies
  `PRAGMA quick_check`, and atomically promotes the new copy. Temporary failed
  copies are discarded.
- **Working DB restore verification:** before the first capture, record its
  SHA-256 and open it read-only to verify `PRAGMA quick_check` and expected
  schema/snapshot/schedule presence. This is a read-only verification; no
  production serving defaults change.
- **Initial preparation PII purge:** the initial preparation run started before
  the user-projection hardening and saved one raw Sleeper user payload with
  account fields. That single private file was removed after the run; the
  run's `PII-PURGE-NOTE.md` documents it. No official capture store existed at
  that time, and the live runner/final smoke retain only the sanitized identity
  projection. The preparation fetch log is otherwise unchanged.
- **Official stores:** integrity is verified from the append-only index,
  manifest content hashes, blob hashes and per-case row hashes using
  `eval_capture_dryrun_20261228.load_capture_store_for_grading` and the capture
  runner's input verification. A backup copy of the official stores should be
  made before final grading/review; content-addressed hashes make any copy
  verifiable. No deletion or rewriting is part of normal operation.
- **Failed publications:** content-addressed source/artifact files written
  before a rejected manifest are harmless orphans and are not listed as
  published captures. No bit of the capture index is modified by a failure.

## Open checks before the first official capture

- Fill in the measured free-space values and prepared working-DB hash after
  the live preparation step.
- Confirm the first official store has no published captures and the rehearsal
  store is separate (under `data/eval/20261228/`, not under
  `data/eval/prospective-2027/`).
- Record the live-capture start confirmation with the exact first origin and
  storage state.
