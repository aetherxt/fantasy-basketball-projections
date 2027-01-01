# Runbook v2 — successor H24 capture, preflight, grading and v1 regrade commands

All commands run from the project root with the pinned interpreter and
deterministic threading:

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=model/.venv/bin/python
```

**Data-blocked in this checkout.** There is no `data/` directory here: no
`data/player-projections.sqlite3`, no fresh origin-known snapshot, no v1
capture store (`data/eval/prospective-2027/capture/`), no original first-pair
grade (`data/eval/prospective-2027/grading/grades/grade-d0dd6f6d3bf03bd3/`),
no original label package (`lbl-53f1c103da8754a4`), no verified finals and no
v2 capture store (`data/eval/prospective-2027/capture-v2/`). None of the live
commands below was executed in this checkout and no live artifact was
fabricated. They are ready to run once the data is restored. Protocol v2 is
frozen (`5fd85b11…`, `frozenAtUtc=2027-01-01T16:19:58Z`,
`firstEligibleSlotUtc=2027-01-01T18:00:00Z`); do not edit the frozen protocol
or the archived v1 artifact.

Paths used below:

| Item | Path |
| --- | --- |
| Frozen v2 protocol | `implementation/prospective-2027/protocol/protocol.json` (sha `5fd85b11…`) |
| Archived v1 protocol (immutable) | `implementation/prospective-2027/protocol/protocol.v1-frozen-20261230T220657Z.json` (sha `41e92e5d…`) |
| v1 capture store / universe / manifest | `data/eval/prospective-2027/capture/{store,universe.jsonl,capture-manifest.json}` |
| v2 capture root / store / universe / manifest | `data/eval/prospective-2027/capture-v2/{store,universe.jsonl,capture-manifest.json}` |
| Grading root (labels + grades) | `data/eval/prospective-2027/grading/` |
| Fresh origin-known DB snapshot (v2) | `<SNAPSHOT_V2>` (store pins its sha; suggested `data/eval/prospective-2027/working/pretip-v2-<UTC>.sqlite3`) |
| v1 DB snapshot for regrade | `<SNAPSHOT_V1>` covering verified 12/31 finals for `0022600482` |

---

## 0. Prerequisites when data is restored

1. A **fresh consistent origin-known DB snapshot** that contains verified
   finals through the latest completed game and the origin-known schedule /
   roster / injury replay evidence for the next slot. The v1 snapshot
   (`a5ec3230…`, `2026-12-30T16:16Z` as-of; no 12/30–12/31 finals) must not be
   reused for v2: capture refuses to mix snapshots across stores, and a v2
   store pins its own snapshot sha.
2. `data/eval/prospective-2027/capture/` (v1 store, universe, capture
   manifest) and the original first-pair pending grade/label package, for the
   v1 regrade.
3. A verified-finals DB snapshot for the original pair (`0022600482`, target
   `2026-12-31`), for the v1 regrade.
4. `data/eval/prospective-2027/capture-v2/` **absent** before the first v2
   capture (the v2 freeze records `captureStoreAtFreeze.present=false`).
5. Read-only access only: never run a writable DB path, never hand-edit the
   store, capture manifest, protocol, label package or grade directory.

Refresh (if a newer snapshot is needed) is a DB-pipeline operation outside
Fix 4; the review's noted path on a scratch copy is
`$PY -m model --db <scratch-copy.sqlite3> refresh --league 1411448359499075584 --username aetherxt`
(~26 min; the 12/30 live attempt failed). Fix 4 does not rebuild the DB
pipeline. After refresh/restore, verify verified finals/coverage and take a
consistent snapshot (e.g. `sqlite3 <db> ".backup '<SNAPSHOT>'"` or a
consistent copy while idle), then compute `sha256sum <SNAPSHOT>`.

---

## 1. Regrade the original v1 pair under its ORIGINAL v1 protocol (data-blocked)

Run only when `<SNAPSHOT_V1>` has verified finals for `0022600482` and the v1
capture store exists. Use the **archived v1 protocol** and the **v1 store**
paths; the pending grade (`grade-d0dd6f6d3bf03bd3`), original forecasts and
earlier label packages stay intact. A new DB state produces a new label
revision → new `lbl-…` package → new revision-keyed `grade-…` directory; old
directories are retained. `--labels-dir` pins the package produced by step 1;
`--as-of` pins a reproducible evidence cutoff on both commands.

```sh
V1_PROTOCOL=implementation/prospective-2027/protocol/protocol.v1-frozen-20261230T220657Z.json
SNAPSHOT_V1=<snapshot-with-verified-2026-12-31-finals.sqlite3>
AS_OF=2027-01-01T12:00:00Z   # a cutoff after the verified finals were known

# 1a. Ingest verified finals into a separate final-label package (read-only DB)
$PY -m model.pretip_grade ingest-labels \
  --store data/eval/prospective-2027/capture/store \
  --universe data/eval/prospective-2027/capture/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/capture/capture-manifest.json \
  --db "$SNAPSHOT_V1" --as-of "$AS_OF" \
  --protocol "$V1_PROTOCOL"

# 1b. Grade the v1 store against the new label package (v1 protocol)
$PY -m model.pretip_grade grade \
  --store data/eval/prospective-2027/capture/store \
  --universe data/eval/prospective-2027/capture/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/capture/capture-manifest.json \
  --db "$SNAPSHOT_V1" --as-of "$AS_OF" \
  --labels-dir data/eval/prospective-2027/grading/final-labels/<new-lbl-key> \
  --protocol "$V1_PROTOCOL"

# 1c. Inspect and replay
$PY -m model.pretip_grade show
$PY -m model.pretip_grade show-labels
# repeat 1a-1b: ingest-labels replayed=true, grade replayed=true, same bytes
```

Expected when all 48 targets are verified played (review §7.4): 48
`verified_played`, matched pairs = 47, release-eligible pairs = 47
(`1627732` baseline abstained → candidate-only standalone), comparator valid,
`releaseConclusion="pending_headline_minimum"` (47 < 500; 1 ISO week < 8),
`releaseEligible=false`, `activationAllowed=false`; any verified DNP is
excluded from accuracy and never zero-filled. The v1 path's fit rule is the
v1 strict-before-first-origin rule and its scorecard has no v2-only
`coverage.accountancy` / `baselineComponentFallbacks` blocks. Passing the
archived v1 protocol keeps the embedded sha `41e92e5d…` matching the v1 store
and capture manifest. **Do not** use the v2 `protocol.json` for the v1 pair.

---

## 2. Preflight the next eligible v2 slot (data-blocked; read-only, ~45 s)

Frozen v2 study start: `2027-01-01T18:00:00Z` (`H24@2027-01-01T18:00:00Z`;
review §7.2 expects game `0022600492`, tipoff `2027-01-02T18:00:00Z`, target
`2027-01-02`). Run preflight with the fresh snapshot and the frozen v2
protocol; do not pass `--now`, `--allow-draft`, `--allow-outside-window` or
fixture-clock flags on the live area. `--require-frozen` enforces the frozen
artifact explicitly.

```sh
SNAPSHOT_V2=<fresh-origin-known-snapshot.sqlite3>   # e.g. data/eval/prospective-2027/working/pretip-v2-<UTC>.sqlite3
$PY -m model.pretip_capture preflight \
  --origin 2027-01-01T18:00:00Z --slot H24 \
  --db "$SNAPSHOT_V2" \
  --protocol-file implementation/prospective-2027/protocol/protocol.json \
  --capture-root data/eval/prospective-2027/capture-v2 \
  --require-frozen \
  --json-out implementation/prospective-2027/part-1-fix-4/live-preflight-next-slot.json
```

Before capturing, verify in the JSON report:

- `ok=true`, `errors=[]`, `readOnlyProof.ok=true`, no watched file changed.
- `checks.protocol`: `version=2`, `status="frozen"`, `sha256=5fd85b11…`,
  `frozenAtUtc=2027-01-01T16:19:58Z`.
- `checks.origin`: `origin=2027-01-01T18:00:00Z`, `originSlot` matches,
  `scheduledTipoffUtc=2027-01-02T18:00:00Z`, `targetDates=["2027-01-02"]`,
  `gameIds=["0022600492"]` (or the actual schedule-derived games), non-zero
  `eligibleCaseCount`, `existingRows=0`, `expectedRows = 2 ×
  eligibleCaseCount`, `missingRows=expectedRows`.
- `checks.origin` is at/after the declared study start (`origin >=
  firstEligibleSlotUtc`); the live preflight uses the real wall clock and
  reports errors for `now <= frozenAtUtc` or `origin < firstEligibleSlotUtc`,
  and warnings outside the publication window / after tipoff.
- `checks.store`: `exists=false` (or `ok=true` with `protocolMatches=true`,
  `databasePinned=true` if the store already exists for a later slot; the
  snapshot sha must equal the store's pinned `sourceHashes.database`).
- `checks.storage.ok=true` (headroom) and capture root writable.
- `checks.origin.publication.withinWindow=true` at run time (window is
  `[17:30Z, 18:30Z]`; publish promptly after 18:00Z).

If the restored schedule has no game at `18:00:00Z`, choose the next H24 slot
with `origin >= 2027-01-01T18:00:00Z` from the pinned schedule
`sched-2026-310cc487147829e0` and re-run preflight for that origin. Any H24
slot at/after the declared first eligible slot is eligible; **no re-freeze is
needed** as long as `scheduledOriginUtc >= 2027-01-01T18:00:00Z`. Do not
change `firstEligibleSlotUtc` in the frozen file. Do not capture a slot before
the study start or after its window (no retro-publish); record any skipped
slot as missed (see §4).

---

## 3. Capture the v2 slot and replay-check (data-blocked; live wall clock only)

Run at/after the origin, inside the ±30 min window, aiming for about +1 min
(the first v1 pair published at +1.05 min; a capture took ~55–90 s). Do not
pass `--now`, `--fixture-clock`, `--clock-mode`, `--allow-outside-window` or
`--allow-draft` on the live path. Every capture path is live under Fix 1;
fixture/override clocks are refused on the live prospective area and would be
diagnostic/ineligible anyway.

```sh
$PY -m model.pretip_capture capture \
  --origin 2027-01-01T18:00:00Z --slot H24 \
  --db "$SNAPSHOT_V2" \
  --protocol-file implementation/prospective-2027/protocol/protocol.json \
  --capture-root data/eval/prospective-2027/capture-v2 \
  --json-out implementation/prospective-2027/part-1-fix-4/live-capture-first-v2-slot.json

# Read-only replay/idempotence check (must leave store/universe/manifest bytes unchanged)
$PY -m model.pretip_capture resume \
  --origin 2027-01-01T18:00:00Z --slot H24 \
  --db "$SNAPSHOT_V2" \
  --protocol-file implementation/prospective-2027/protocol/protocol.json \
  --capture-root data/eval/prospective-2027/capture-v2
```

Verify in the capture report and the new store files:

- `action="published"`; both arms × all eligible cases appended;
  `actualIssueUtc` and the distinct `actualCommitUtc` are real wall-clock times
  inside the window and before tipoff; `lateIssuance=false`;
  `timing.qualifiesForRelease=true` / `timingViolations=[]`;
  `clockMode="live"`, `diagnosticCapture=false`, `auditedTimingOverride=false`.
- The new store's `manifest.json` embeds protocol id/version=2/sha
  `5fd85b11…`, `storeVersion=prospective-2027-h24-v2` declaration context, the
  snapshot sha (`sourceHashes.database`), and the protocol-aware rolling
  `cutoffPolicy.fitCutoffPolicy` (Fix 1). `capture-manifest.json` carries
  `protocolSha256=5fd85b11…`, `storeManifestSha256`, `universe.sha256`/
  `rowCount`, slot `actualCommitUtc`/`publishedAtUtc`/`publication.*` and
  `records.recordsSha256`.
- Baseline fit cutoff recorded per record: `2026-12-31T00:00:00Z` (or the
  origin's known-date bound; must be `>= 2026-12-15T00:00:00Z` and
  `< 2027-01-01T18:00:00Z`); candidate `2026-12-09T12:00:00Z`; both strictly
  before the origin and not after issue/commit. Baseline fallbacks may occur
  (e.g. `DISCIPLINE_PARTIALLY_VERIFIED`, `GAME_TOTALS_FALLBACK`); they are
  declared forecasts and release-eligible. Note actual fallback/component
  counts from the live records for the report.
- A replay must report `replayed`/`ok=true` with unchanged bytes and the same
  original issue/commit evidence.

If publication fails or is rejected, the store must remain unchanged; do not
retry outside the window or retro-publish. Record the slot as missed (§4) and
capture the next eligible slot with `origin >= 2027-01-01T18:00:00Z`. For a
later slot, the same store/capture root and pinned snapshot continue (the
store manifest pins the snapshot); a newer snapshot requires a new store
version/protocol version (not this frozen v2 artifact).

---

## 4. Grade v2 and account for missed slots (data-blocked)

Label ingestion is read-only on the DB (`mode=ro`, `query_only=ON`) and writes
only a separate label package under the grading root. `grade` auto-ingests
when `--labels-dir` is omitted; pin `--labels-dir` for a reproducible run (or
reuse the package from `ingest-labels`). Default paths now point at v2, but
pass them explicitly for audit. Use the frozen v2 protocol (`protocol.json`).

```sh
# 4a. Ingest verified finals (as-of cutoff optional but recommended for reproducibility)
$PY -m model.pretip_grade ingest-labels \
  --store data/eval/prospective-2027/capture-v2/store \
  --universe data/eval/prospective-2027/capture-v2/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/capture-v2/capture-manifest.json \
  --db "$SNAPSHOT_V2" --as-of "$AS_OF" \
  --protocol implementation/prospective-2027/protocol/protocol.json

# 4b. Grade (auto-ingests if --labels-dir omitted)
$PY -m model.pretip_grade grade \
  --store data/eval/prospective-2027/capture-v2/store \
  --universe data/eval/prospective-2027/capture-v2/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/capture-v2/capture-manifest.json \
  --db "$SNAPSHOT_V2" --as-of "$AS_OF" \
  --protocol implementation/prospective-2027/protocol/protocol.json

$PY -m model.pretip_grade show
```

The grade JSON/scorecard reports (all data-blocked live):

- `study.protocolVersion=2`, `study.firstEligibleSlotUtc=2027-01-01T18:00:00Z`,
  `study.coverageBasis="capture_conditional"`, `study.fitCutoffPolicy`
  (rolling + per-arm floors), `study.storeVersion`, `study.captureRoot`.
- `releaseEligibility`: package/slot checks; denied reasons such as
  `fit_cutoff_not_before_record_origin`, `fit_cutoff_before_declared_floor`,
  `fit_cutoff_after_publication_commit`, `publication_*`, diagnostic-clock
  reasons; leakage findings are global (`label_leakage_findings:N`).
- `coverage.accountancy`: captured slots/cases; missed slots/cases derived
  from label evidence and optional capture-manifest `expectedSlots`; capture
  manifest slots without universe rows; declared missed slots;
  `predecessorGap` (10 v1 slots, 9 uncaptured, 306/354 through
  `2026-12-31T02:00:00Z`, 23:00Z v1 captured) — reported separately and never
  added to `coverage.fullEligible`/`primaryEligible` denominators, matched
  pairs or gates. Label-derived cases are a lower bound; do not present them
  as a full schedule enumeration.
- `baselineComponentFallbacks`: actual v2 fallback rows/reasons, abstentions
  and component applied/unavailable counts from the live store
  (`provenance.fitComponents`/`fallback`), with `liveCounts.status` moving
  from `pending_data_restore` only when the frozen protocol is replaced by a
  later version (the frozen declaration keeps the historical first-pair and
  scratch evidence labelled as historical, not v2 counts).
- Outcomes pending until verified finals exist: `pending_no_verified_played_outcomes`
  / `pending_no_release_eligible_pairs`; after verified finals:
  `pending_headline_minimum` until 500 distinct verified played outcomes over
  8 ISO weeks. `activationAllowed=false`; reviewer owns release.
- Corrected finals: re-run §4a with the newer snapshot, then §4b; a new label
  revision → new `lbl-…` package → new revision-keyed `grade-…` directory;
  earlier packages/grades/forecasts are retained. Repeating the same commands
  on the same DB state replays identical bytes (`replayed=true`).

### Declaring missed v2 slots that are not label-visible

The grader reports the label-derived lower bound and any declared gaps.
Full enumeration of a missed in-window slot that involves no captured case
player requires explicit evidence. Two supported routes (do not hand-edit the
frozen protocol/capture manifest):

1. **Producer evidence (preferred, future enhancement):** capture/preflight
   records `expectedSlots` (list of `{originSlot, scheduledOriginUtc,
   targetDate, gameIds, eligibleCaseCount}`) in the capture manifest for every
   expected eligible slot; the grader treats an expected entry without
   capture/universe evidence as missed. Current Fix 1 capture does not emit
   this field, so this needs a capture change (not in this freeze).
2. **New protocol version declaring the gap:** add the slot to
   `coverageAccountancy.declaredMissedSlots` (`originSlot`, `scheduledOriginUtc`,
   `targetDate`, `gameIds`, `eligibleCases`, `reason`) and freeze a new version
   under a new manifest/store without editing the frozen v2 bytes. The v2
   duration covers `firstEligibleSlotUtc .. stopDate 2027-04-11`.

Do not backfill missed slots into the store, do not add them to the
capture-conditional denominators, and do not present capture-conditional
coverage as schedule coverage.

---

## 5. Quick do-not list

- Do not edit `protocol.json` (v2), `protocol.sha256`, `manifest.json`,
  `manifest.sha256`, `protocol.v2-draft.json` or the archived v1 files after
  the freeze; a rule change is a new protocol version + manifest.
- Do not use the v1 store/capture root for v2 records, or the v2 protocol to
  grade the v1 pair; v1 regrade uses the archived v1 protocol and v1 paths.
- Do not pass `--now`, `--fixture-clock`, `--clock-mode`, `--allow-draft` or
  `--allow-outside-window` on the live capture area; fixture/audited clocks
  are diagnostic and denied for release.
- Do not run `ingest-labels` or `grade` against a writable DB path; never
  hand-edit label packages, grade directories or forecast records.
- Do not retro-publish missed slots or count them in capture-conditional
  coverage/matched pairs/gates; report them separately.
- Do not reuse the v1 snapshot (`a5ec3230…`) for v2; capture refuses to mix
  snapshots. A newer snapshot needs a new store root (and protocol version if
  eligibility/fit rules change).
- Do not treat the synthetic successor fixture / frozen-v2 rehearsal as
  prospective evidence or as a release decision (`activationAllowed=false`
  always).
