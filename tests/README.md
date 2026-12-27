# Regression tests

The editable test modules live here. Run them from the project root using their existing package-qualified names. The `fantasy_projections/test_*.py` entries are compatibility links, so historical commands, relative imports between suites and regression manifests still work.

```bash
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python -m unittest \
  fantasy_projections.test_d16_snapshot_identity

mapfile -t suites < <(printf '%s\n' fantasy_projections/test_*.py | sed 's/\.py$//;s@/@.@g')
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python -m unittest "${suites[@]}"
```

HTTP tests require local loopback. Tests use the system temporary directory. Set `TMPDIR` to an existing writable directory to choose another filesystem. The links to fixtures, OpenAPI and the CLI source support tests that resolve their own filesystem location. The targets under `fantasy_projections/` remain canonical for those files. [Project directory](../plan/directory.md)
