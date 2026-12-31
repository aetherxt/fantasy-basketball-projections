# Part II.8 shared sequence minutes benchmark — data inventory

Generated 2026-12-31T06:18:02Z; `retrospective/diagnostic only; activationAllowed=false`.

## Conclusion

- Sufficient legal input for rolling-origin fits: **True** (basis: date-cutoff origin-known histories (Task 2 point-in-time basis)).
- Blocker: none.
- Only a bounded retrospective diagnostic on already-inspected Task 2 blocks is legal; no release claim.

## Coverage (Task 2 source snapshot, read-only)

- `/home/aether/Documents/fantasy/fantasy-projections/data/eval/20261229/dec16-29/working/coverage.sqlite3` SHA-256 `af3dfb9077372fdd2f6a40fff18cbf3cdc76a9b9d8d346f741a1f0af7b35493d`
- 45,075 appearance rows = 37,247 played (0 with min=0) + 7,828 non-played (dnd 1,128, dnp 6,247, inactive 365, nwt 88)
- 1,711 games, 229 dates (2025-10-21..2026-12-28), 676 players; team_games 3,422 rows / 1,711 completed games; finalized games 1,711

## Verified vs legacy observation times

- **appearanceBodies**: Every current appearances row carries the snapshot import known_from (Task 2 source snapshot 2026-12-29T07:01:34Z; main DB snapshot 2026-12-30T14:16:22Z).
- **pre2026_12_16**: Appearance bodies dated before 2026-12-16 resolve through 42,546 legacy blank known_from revision bodies: available by date cutoff but not a verified original ingestion vintage. The 70,010 nonblank revision bodies are migration/refresh writes at 2026-12-16T11:25:07Z / 12:30:02Z, not original ingestion times.
- **post2026_12_16**: All 112,556 appearance-revision rows cover game dates 2025-10-21..2026-12-15; there are 0 revision rows for game dates on or after 2026-12-16. Rows dated 2026-12-16..2026-12-28 in the Task 2 source snapshot therefore have no revision history; their only recorded observation time is the 2026-12-29T07:01:34Z archive import. The main DB re-imported through 2026-12-29 at 2026-12-30T14:16:22Z. Live observed times exist only in the prospective-2027 working capture: 44,931 appearance rows are the 2026-12-28T10:29:11Z archive-import batch and 40 rows are live refresh observations (18 at 11:29:31Z + 22 at 12:49:29Z; 44,931+18+22 = 44,971 working-capture rows), plus injury report refresh observations.
- **finals**: All finalized games have final_known_from/final_observed_at equal to the archive import cutoff (1,711 games in the Task 2 source snapshot); final coverage carries no original observation time.
- **injuryEditions**: Archived injury editions carry the original published_at but were observed at the archive import cutoff (1,257 editions in the Task 2 source snapshot plus 1 live refresh observation). Strict origin-verified injury evidence therefore does not exist before the import; the model does not use injury-status inputs.
- **legalBasis**: Date-cutoff availability (strict noon-UTC known-date bound): an appearance dated d is known at a noon-UTC origin O iff d <= O-1 (games finish before 12:00 UTC the next day). This is the same basis as the Task 2 point-in-time dataset; verified above against hist_minutes_mean_l3/l8 and history_played_count.

## Scored blocks (shared Task 2 case labels)

| Block | Target dates | Cases | Outcomes | Auth. played cases / outcomes | Debut eligible / auth. | Held-out cases |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| development | 2025-11-22..2026-01-15 | 29,172 | 9,724 | 11,043 / 3,681 | 103 / 17 | 5,874 |
| confirmation | 2026-01-16..2026-04-12 | 48,738 | 16,246 | 18,654 / 6,218 | 214 / 61 | 9,705 |
| final_validation | 2026-10-21..2026-12-15 | 30,831 | 10,277 | 14,667 / 4,889 | 779 / 138 | 6,528 |
| diagnostic_repeat | 2026-12-16..2026-12-28 | 7,584 | 2,528 | 3,174 / 1,058 | 35 / 5 | 1,608 |

Outcome states per block: development: {'authoritative_played': 11043, 'verified_dnp': 4884, 'provisional_played': 13245}; confirmation: {'verified_dnp': 8688, 'authoritative_played': 18654, 'provisional_played': 21396}; final_validation: {'authoritative_played': 14667, 'verified_dnp': 5730, 'provisional_played': 10434}; diagnostic_repeat: {'authoritative_played': 3174, 'verified_dnp': 1095, 'provisional_played': 3315}

## Per-player history depth

- 658 players with a played appearance; played games per player min 0, median 60, max 116; at least 1/5/10/20/45: 658/618/569/511/393
- Depth buckets: {'0': 18, '1': 10, '2-5': 42, '6-20': 100, '21-44': 113, '45+': 393}

## DNP handling

- **historyRule**: Played rows only (status=played and minutes>0). DNP/dnd/inactive/nwt rows are excluded from the minutes sequence, lags, EWMAs and training targets; absence is encoded only through missed-team-game / return-run / rest features.
- **targetRule**: Accuracy labels are authoritative_played outcomes only (actualMinutes present and >0). verified_dnp and provisional_played labels carry no actuals and are excluded from accuracy, never zero-filled. Forecasts are issued for all eligible cases so coverage is counted over the full cohort; DNP outcomes count only in coverage.

## As-of history rule verification

- Rule: played appearances with date <= origin_date - 1 day (strict noon-UTC known-date bound); checked 11 confirmation authoritative played cases against the 283-feature dataset: 0 mismatches.

## Rolling-origin folds and budget

| Fold | Fit blocks | Fit target end | Fit rows (after holdout) | Forecast blocks | Forecast cases | Auth. played cases | Held-out auth. |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| fold1_dev_to_confirmation | development | 2026-01-08 | 7,428 (2,476 outcomes) | confirmation | 48,738 | 18,654 | 3,648 |
| fold2_devconf_to_final | development, confirmation | 2026-04-13 | 23,835 (7,945 outcomes) | final_validation, diagnostic_repeat | 38,415 | 17,841 | 3,828 |

- Budget: fit <= 60,000 rows, <= 25 min, <= 2500 MB RAM; planned fit rows total 31,263; forecast cases 87,153. Measured run: diagnostic-run.json.

## Held-out player slice

- Rule: sha256('seq-holdout-v1|<playerId>')[:8] % 5 == 0 (~20% of players, deterministic); applied to 669 case-label players: 142 held out (21.2%; 676 appearance players would give 144, 7 have no scored cases).
- Scored-block slice (all four Task 2 blocks incl. development): 23,715 cases, 9,690 authoritative cases / 3,230 outcomes, 313 eligible debut cases, 53 authoritative debut cases / 23 outcomes.
- Diagnostic forecast slice (confirmation + final_validation + diagnostic_repeat): 17,841 cases, 7,476 authoritative cases / 2,492 outcomes, 281 eligible debut cases, 47 authoritative debut cases / 21 outcomes.

## Missing covariates (selected origin-known groups, shares missing)

- confirmation (24 cases): core_history 0.00%, role_context 20.00%, game_state 50.00%, matchup_quarter 60.00%, advanced_opportunity 100.00%

## Limits

- No verified original ingestion vintage for pre-2026-12-16 appearance bodies or for archived injury editions; only date-cutoff availability is auditable.
- Only authoritative_played labels carry actuals; accuracy sample = 15,846 played outcomes / 47,538 case rows across all blocks (diagnostic blocks: 12,165 outcomes / 36,495 cases).
- Debut authoritative accuracy sample is small (204 cases / 100 outcomes in diagnostic blocks), so debut accuracy is descriptive; debut coverage is reported on the full eligible debut cohort.
- Retrospective diagnostic on already-inspected Task 2 blocks; no release or prospective claim may follow.

