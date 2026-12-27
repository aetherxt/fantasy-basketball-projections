# C18 validated profile donor fixtures

Synthetic contract-only fixtures for assignment C18
(`validated-profile-donors-1`). No raw play-by-play is stored and no real
coverage, OOF fold, comparator pairing or release-gate evidence is claimed.

- `validated_profile_donors_fixture.json` contains the audit reproduction
  (twelve coherent rows with fourth-quarter 2PA +10), valid/mixed quarter rows,
  independently invalid per-stat period-count vectors, edge rows (exposure sum,
  regulation-quarter cap, malformed quarter/count shapes, positive count
  without exposure, malformed box/missing score field, rare zero, low-minute,
  overtime/multi-OT, zero counts, contradictory positive-minute DNP, closing
  availability/rejection) and two historical origin/revision vintages for
  C10b/C11/C12 cache identity and C15a/b history handoff.
- Expected profile/coverage/identity fields were produced by the C18
  `fantasy_projections.profile_donors` / `model.make_profile` / `model.forecast`
  implementation on the frozen baseline (`20261223-180348`).
- Consumers must not use these rows as authoritative real evidence.
