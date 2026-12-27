"""Top-level entry point for the A01a shared point-in-time contract fixture.

The fixture package lives under ``fantasy_projections/fixtures/pit_cutoff``
together with its own ``README.md`` and ``SHA256SUMS``.  Re-exporting the
test case here keeps the standard top-level test discovery pattern
(``test_*.py``) running the published producer/consumer contract checks.
"""
from __future__ import annotations

import unittest

from fantasy_projections.fixtures.pit_cutoff.test_contract import (
    PitCutoffContractTest,
)

__all__ = ["PitCutoffContractTest"]


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
