# D41 — Reject non-object refresh request bodies with a JSON client error

- **Assignment:** D41 (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md); roadmap [D41](../plan/next-model-improvements.md#d41--reject-non-object-refresh-request-bodies-with-a-json-client-error)).
- **Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
- **Baseline:** run stamp `20261225-181422`; baseline `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`; main DB SHA-256 `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` (unchanged); baseline backup SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`.
- **Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d41-20261225-181422`.
- **Focused patch:** `implementation/goal-corrective-d41-patch-20261225-214312.diff` (SHA-256 `5e74f5638220e34bd69873f7daa4426af6fbb3cd9220bd5b178a8abc932589475`; 18,053 bytes; 2 changed files).

## 1. Scope and defect fixed

Before D41, the POST `/api/v1/leagues/{league}/refresh` branch of `handler(db_path).API.handle_api` decoded the request body with `request = json.loads(self.rfile.read(length))` and immediately called `request.get("username")`. Valid JSON that decoded to a non-object (`[]`, `null`, `"x"`, numbers, booleans) raised an uncaught `AttributeError`, because `run_api` catches only `LookupError`, `(ValueError, TypeError)` and `OSError`. A direct handler call raised `AttributeError: ... has no attribute 'get'`; on the HTTP server the handler ended with a traceback/closed connection and the client saw `RemoteDisconnected` instead of the documented HTTP 400 JSON validation response. Malformed JSON already raised `JSONDecodeError` (a `ValueError`) and returned 400; wrong content types returned 403.

Probe (`/tmp/opencode/d41-probe.py`, run from the baseline root with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python /tmp/opencode/d41-probe.py`). The probe builds the handler class with `cli_main.handler(db_path)`, creates an instance with `API.__new__(API)`, supplies an `email.message.Message` header set (`Host: 127.0.0.1`, `Content-Type: application/json`, `Content-Length: len(body)`), `io.BytesIO` reader/writer, a capture `reply`, and calls `handle_api` and `run_api` on fresh handlers for each body.

Baseline (before) output:

```text
HANDLE array: raised AttributeError: 'list' object has no attribute 'get'
RUN_API array: propagated AttributeError: 'list' object has no attribute 'get'; replies=[]
HANDLE null: raised AttributeError: 'NoneType' object has no attribute 'get'
RUN_API null: propagated AttributeError: 'NoneType' object has no attribute 'get'; replies=[]
HANDLE string: raised AttributeError: 'str' object has no attribute 'get'
RUN_API string: propagated AttributeError: 'str' object has no attribute 'get'; replies=[]
HANDLE number: raised AttributeError: 'int' object has no attribute 'get'
RUN_API number: propagated AttributeError: 'int' object has no attribute 'get'; replies=[]
HANDLE boolean: raised AttributeError: 'bool' object has no attribute 'get'
RUN_API boolean: propagated AttributeError: 'bool' object has no attribute 'get'; replies=[]
HANDLE malformed: raised JSONDecodeError: Expecting property name enclosed in double quotes: line 1 column 2 (char 1)
RUN_API malformed: returned None; replies=[(400, {'error': 'Expecting property name enclosed in double quotes: line 1 column 2 (char 1)'})]
HANDLE empty_object: raised ValueError: A Sleeper username is required
RUN_API empty_object: returned None; replies=[(400, {'error': 'A Sleeper username is required'})]
RUN_API valid_object: returned None; replies=[(200, {'ok': True})]; refresh_calls=1
```

Track (after) output for the same probe:

```text
HANDLE array: raised ValueError: Refresh request body must be a JSON object
RUN_API array: returned None; replies=[(400, {'error': 'Refresh request body must be a JSON object'})]
HANDLE null: raised ValueError: Refresh request body must be a JSON object
RUN_API null: returned None; replies=[(400, {'error': 'Refresh request body must be a JSON object'})]
HANDLE string: raised ValueError: Refresh request body must be a JSON object
RUN_API string: returned None; replies=[(400, {'error': 'Refresh request body must be a JSON object'})]
HANDLE number: raised ValueError: Refresh request body must be a JSON object
RUN_API number: returned None; replies=[(400, {'error': 'Refresh request body must be a JSON object'})]
HANDLE boolean: raised ValueError: Refresh request body must be a JSON object
RUN_API boolean: returned None; replies=[(400, {'error': 'Refresh request body must be a JSON object'})]
HANDLE malformed: raised JSONDecodeError: Expecting property name enclosed in double quotes: line 1 column 2 (char 1)
RUN_API malformed: returned None; replies=[(400, {'error': 'Expecting property name enclosed in double quotes: line 1 column 2 (char 1)'})]
HANDLE empty_object: raised ValueError: A Sleeper username is required
RUN_API empty_object: returned None; replies=[(400, {'error': 'A Sleeper username is required'})]
RUN_API valid_object: returned None; replies=[(200, {'ok': True})]; refresh_calls=1
```

Implemented: after `json.loads`, `handle_api` now checks `isinstance(request, dict)` and raises `ValueError("Refresh request body must be a JSON object")` when the decoded body is not a JSON object, before reading `username`, `rosterId` or `retentionDays`. Existing `run_api` mapping converts that `ValueError` to the standard HTTP 400 JSON envelope `{"error": "..."}`. No broad `AttributeError` catch was added, so real handler/refresh bugs are not masked. Validation order, all existing error statuses/messages, body-size/content-type/Origin/Host/username/rosterId/retentionDays semantics, and the `service.refresh` call are unchanged.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/__main__.py` | In `handler(db_path).API.handle_api` POST refresh branch, after JSON decoding, reject any non-`dict` body with `ValueError("Refresh request body must be a JSON object")` before reading request keys. |
| `fantasy_projections/test_d41_refresh_request_json.py` | New focused regression module (6 tests): direct handler/class validation with real `reply` serialization, HTTP loopback path, valid object reaching stubbed `service.refresh`, and non-masking of unexpected `AttributeError`. |

No fixtures, `openapi.json`, schema/migrations, plan files, main source or other tracks were changed.

## 3. Implementation contract

- **Location:** `fantasy_projections/__main__.py`, inside `handler(db_path).API.handle_api`, POST `/api/v1/leagues/{league}/refresh` branch.
- **Validation order:** loopback `Host` check (403) → POST refresh path match (404 if unmatched) → `Origin`/JSON content-type check (403) → `Content-Length` must satisfy `0 < length <= 4096` (`ValueError`, 400) → `json.loads` (`JSONDecodeError`/`ValueError`, 400) → **new** `isinstance(request, dict)` check (`ValueError`, 400) → `username` validation (400) → `rosterId` regex (400) → `retentionDays` finite non-negative number validation (400) → `retention.resolve_retention_days` → `service.connect` / `service.refresh`.
- **Rejected non-object bodies:** any decoded JSON value other than an object: arrays (`[]`), `null`, strings (`"x"`), numbers (`123`, `-4.5`), booleans (`true`, `false`).
- **Error response:** HTTP 400 with `Content-Type: application/json; charset=utf-8`, `Cache-Control: no-store`, JSON body `{"error":"Refresh request body must be a JSON object"}` (compact separators, serialized by the existing `reply` method). Every `{"error": ...}` validation envelope keeps the existing single-key shape.
- **Preserved behaviour:** malformed JSON returns 400 with the decoder's error message; empty body / missing or zero `Content-Length` returns 400 `Invalid refresh body size`; body > 4096 or declared length > 4096 returns 400 `Invalid refresh body size`; wrong/missing content type or any `Origin` header returns 403 `Use a local JSON client for refresh`; missing/wrong/lookalike `Host` returns 403 `Use a loopback hostname`; loopback hosts with optional ports (`localhost:...`, `127.0.0.1:...`) remain accepted; missing/blank/non-string/over-64-char `username` returns 400 `A Sleeper username is required`; invalid `rosterId` and invalid `retentionDays` return their existing 400 messages. A valid object reaches `service.refresh(db, league, username, roster=..., retention_days=...)` and returns its payload with HTTP 200.
- **Missing-value/edge behaviour:** the object check occurs before any `.get` access and before `service.connect`/`service.refresh`; `null` decodes to `None` and is rejected; no non-object body can reach the refresh path. `run_api` catches only its existing exception set; unexpected `AttributeError` from downstream code still propagates.
- **Schema/versioning:** no database schema, migration, API schema, `openapi.json`, scoring or forecast contract change. `openapi.json` already documents the refresh request body as `type: "object"` with `required: ["username"]`; the handler now matches that documented contract. No new identifiers, versions or persistent fields were added.

## 4. Verification commands and results

All commands used the pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` from the track root with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.`.

- **New focused regression module:**
  - `python -m unittest fantasy_projections.test_d41_refresh_request_json -v` → **Ran 6 tests in 0.781s, OK**.
  - Same test module copied into a temporary baseline-source mirror (`/tmp/opencode/d41-baseline-check`) → **Ran 6 tests, FAILED (errors=21)** with `AttributeError ... has no attribute 'get'` and `http.client.RemoteDisconnected: Remote end closed connection without response` on non-object bodies, confirming the regression tests reproduce the defect. Temporary mirror removed afterward.
- **Closest existing modules (targeted, not full suite):**
  - `python -m unittest fantasy_projections.test_projections -v` → **Ran 131 tests in 41.262s, OK** (includes `RetentionTest.test_refresh_api_validates_retention_days_before_refresh`, API/CLI parity and schema option tests).
  - `python -m unittest fantasy_projections.test_projections.RetentionTest -v` → **Ran 23 tests in 2.456s, OK** (dedicated refresh API validation plus retention/API/CLI tests).
  - `python -m unittest fantasy_projections.test_thresholds` → **Ran 20 tests in 1.663s, OK** (threshold API/CLI parity and `ThresholdOpenApiDocumentationTest`).
  - Targeted `test_projections` API parity tests (`test_task2_cli_api_shared_resolver_and_snapshot_expiry_immutability`, `test_integration_fixture_cli_api_and_three_one_game_distinctions`, `test_direct_and_persistent_apis_agree_on_identity_revisions_and_coverage`) → **Ran 3 tests in 23.662s, OK** (also covered by the full `test_projections` run).
  - Two unrelated documentation-layout tests (`test_exact_weekly_probability.ExactWeeklyProbabilityTest.test_openapi_and_docs_record_path_version_and_convention` and `test_game_set_coverage.GameSetComparisonCoverageTest.test_openapi_and_docs_document_game_set_coverage_additively`) error in this isolated track because the frozen baseline copy has no track-root `README.md` (`FileNotFoundError: .../README.md`); `openapi.json` was untouched and `ThresholdOpenApiDocumentationTest` passed reading it directly.
- **Static check:** `python -m py_compile fantasy_projections/__main__.py fantasy_projections/test_d41_refresh_request_json.py` → `PY_COMPILE_CHANGED_OK`; generated `__pycache__` removed afterward from the track.
- **Patch application check:** from a fresh baseline copy at `/tmp/opencode/d41-applycheck`, `git apply --check implementation/goal-corrective-d41-patch-20261225-214312.diff` → exit 0 with no output (`APPLY_CHECK_OK`); `git apply <patch>` then `diff -r` against the track was identical after excluding the copied baseline `__pycache__` (`DIFF_R_IDENTICAL`). Patch SHA-256: `5e74f5638220e34bd69873f7daa4426af6fbb3cd9220bd5b178aabc932589475`.
- **Database integrity:** main DB SHA-256 `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` and backup SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` match the baseline manifest and were unchanged.
- **Cleanup:** probe script, baseline mirror, apply-check copy, test log and `/tmp/opencode/d41-*` scratch were removed; track contains only the two changed/new source files relative to baseline.

## 5. Regression coverage

Synthetic/handler-level contract coverage (`test_d41_refresh_request_json.py`; no network, real refresh or main DB writes; `service.refresh`/`service.connect` stubbed where appropriate):

- **Non-object JSON bodies (`[]`, `null`, `"x"`, numbers `123`/`-4.5`, booleans `true`/`false`):** `handle_api` raises explicit `ValueError` containing `Refresh request body must be a JSON object` (never `AttributeError`) with no reply written; `run_api` returns a parsed real HTTP 400 response with JSON error envelope and headers; `service.connect` and `service.refresh` are untouched.
- **Malformed JSON (`{`):** returns 400 JSON envelope with decoder message (preserved).
- **Empty body and missing Content-Length:** returns 400 `Invalid refresh body size` (preserved).
- **Oversized body / declared oversized Content-Length (4097):** returns 400 `Invalid refresh body size` before reading JSON (preserved).
- **Wrong/missing content type and Origin header:** returns 403 `Use a local JSON client for refresh` (preserved).
- **Missing, incorrect and lookalike Host (`example.com`, `localhost.example.com`):** returns 403 `Use a loopback hostname`; loopback `localhost:8000` accepted (preserved).
- **Valid object missing/blank/non-string/too-long username:** returns 400 `A Sleeper username is required` (preserved).
- **Invalid rosterId and invalid retentionDays (negative, boolean, string):** returns existing 400 messages (preserved).
- **Valid object reaching refresh path:** `{"username":"user","rosterId":"7","retentionDays":0.5}` and `{"username":"user"}` return 200 with the stubbed `service.refresh` payload, pass `("1", "user")` and `roster`/`retention_days` kwargs, and resolve omitted optional fields to `None`.
- **No non-object body reaches `service.refresh` (or `service.connect`):** asserted for every non-object subtest.
- **Unexpected handler bug not masked:** a stubbed `AttributeError` inside `service.refresh` propagates through `run_api` with no reply, confirming no broad catch was added.
- **Handler class directly and HTTP loopback path:** direct handler tests exercise the real `reply` serializer and parse status/headers/body/Content-Length; the loopback `ThreadingHTTPServer` test sends non-object, malformed, empty, oversized, wrong-content-type, Origin, bad/missing Host and missing-username requests followed by `GET /api/health` and a valid refresh object on the same `HTTPConnection`, verifying 400/403/200 statuses, JSON envelopes and continued server usability (loopback test ran, not skipped).
- **Contract-only label:** all tests are synthetic handler/contract regressions; no real-data or release-gate evidence is claimed.

## 6. Limitations, handoff and merge instructions

- **Dependency/ownership:** D41 is the local HTTP refresh-request validation slice of `__main__.py`; the integration coordinator must merge it with the local API handler owner (and any other D assignments touching `__main__.py`, e.g. D14 API/JSON and CLI/lookup edits). No code from other D assignments was assumed or implemented here.
- **Shared-file collision point:** the only shared file touched is `fantasy_projections/__main__.py`, a two-line insertion immediately after `request = json.loads(self.rfile.read(length))` in the POST refresh branch of `API.handle_api` (around lines 184–190). No other assignment's function/schema hunks are displaced. The new test module `test_d41_refresh_request_json.py` is unique to D41.
- **Recommended integration order / checks:** apply the D41 patch alongside the local API handler changes, preserve the existing `run_api` exception mapping (do not introduce a broad `AttributeError` catch), then rerun `fantasy_projections.test_d41_refresh_request_json`, `fantasy_projections.test_projections.RetentionTest.test_refresh_api_validates_retention_days_before_refresh`, `fantasy_projections.test_thresholds`, and the project's API/CLI parity and schema/openapi tests from the merged main source. Note those schema/documentation tests that expect root `README.md` could not run in the isolated baseline copy (no track-root README); run them on main or a full source mirror.
- **Portable reproduction command** (run from a baseline or track root; prints baseline `propagated AttributeError ...` vs track `reply 400 {"error": "Refresh request body must be a JSON object"}`):

  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python - <<'PY'
  import email.message, importlib, io, json
  cli_main = importlib.import_module("fantasy_projections.__main__")
  API = cli_main.handler("/tmp/opencode/d41-repro.db")
  for raw in (b"[]", b"null", b'"x"', b"123", b"true"):
      h = API.__new__(API)
      h.headers = email.message.Message()
      h.headers["Host"] = "127.0.0.1"
      h.headers["Content-Type"] = "application/json"
      h.headers["Content-Length"] = str(len(raw))
      h.path = "/api/v1/leagues/1/refresh"
      h.command = "POST"
      h.rfile = io.BytesIO(raw)
      h.wfile = io.BytesIO()
      h.reply = lambda data, status=200: print(f"reply {status} {json.dumps(data)}")
      try:
          h.run_api()
      except Exception as error:
          print(f"propagated {type(error).__name__}: {error}")
  PY
  ```

- **Unresolved limitations:** none for the handler contract. This task requires no real-data validation (synthetic/contract-only is appropriate); loopback HTTP was available and exercised in this environment. No database/migration or forecast/scoring activation work was performed or needed.

Only the report and patch files were written in main `fantasy_projections/implementation/`; no main source, `plan/`, main DB/backups, frozen baseline or other-track files were edited.
