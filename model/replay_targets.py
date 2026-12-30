"""Compatibility shim preserving C16a ``replay_targets`` imports.

The canonical merged C16 replay target-label adapter lives in
:mod:`fantasy_projections.replay_labels`; all C16a form/weekly consumers keep
using ``replay_targets.<name>`` through this module alias surface.
"""
from . import replay_labels as _canonical

for _name in dir(_canonical):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_canonical, _name)
del _name
