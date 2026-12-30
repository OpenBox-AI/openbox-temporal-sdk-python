# Changelog

All notable changes to OpenBox SDK for Temporal Workflows.

## [2.0.1] - 2026-12-30

### Fixed

- An approval required on `ActivityCompleted` no longer re-runs the activity. The finished activity's result is held across Temporal retry attempts (in its heartbeat details, so any worker can resume) and released unchanged once approved; a rejected or expired approval withholds it. Previously the retry ran the activity body again for every attempt while the approval was pending, so a side-effecting tool such as `CreateInvoice` executed more than once for one approved call.
- Where the result cannot be held across retries (a local activity, or a held record over Temporal's default 2 MiB payload limit), an approval required on `ActivityCompleted` now fails the activity without retrying (`GovernanceBlock`) and withholds the result, instead of re-running the activity body.
- The held result is written **before** the `ActivityCompleted` evaluate is sent, so a worker lost while that request is in flight (a rolling deploy, a crash) no longer re-runs the activity and releases a second, unseen output under the first approval: the retry resumes from the hold. Once Core answers, the hold carries the released (redacted) result, stored once. A rejected, expired or blocked output overwrites the hold with an empty marker before the activity fails. Until it is released the held result is readable by Temporal namespace readers unless a payload codec encrypts it (see README, "Approval on an activity's output").
- Re-sends of one activity event (outage retries, activity retries, the output-approval wait) carry one stable `X-Request-ID`, so Core meters the evaluation once.
- **A Core refusal always blocks (PROD-926).** HTTP 401, 402 or 403, or any response body with `refusal: true`, on activity, workflow or signal events now produces a BLOCK: the activity fails as a non-retryable `GovernanceBlock` whose message carries Core's `message`, `refusal_reason`, status and `upgrade_url`, whatever `governance_policy`/`on_api_error` says. Previously a 402 (evaluation cap reached, invalid licence) and a v1 401/403 went down the `on_api_error` path and, under the default `fail_open`, the activity ran ungoverned. A refusal is never retried. An approval poll that is refused rejects the approval (`ApprovalRejected`) instead of waiting as pending.
- **Outages are retried before `on_api_error` applies (PROD-293).** A timeout, network error or 5xx is retried up to 3 attempts with backoff inside the existing `governance_timeout`, using the base SDK's shared retry. The first attempt gets the whole timeout, so a slow but healthy Core answers as before; retries only use what is left, so they follow fast failures (connection refused/reset, 5xx) and add nothing after a slow timeout. Each attempt is re-signed and all attempts share one `Idempotency-Key`. Other 4xx (400/404/409/413/422) are not retried and keep following `on_api_error`.
- **A fail-open is never silent (PROD-293).** Every fail-open is logged at ERROR: `OpenBox governance unavailable — action allowed without policy evaluation (fail_open): <status or error class>: <Core message>`.
- **A malformed 200 blocks.** A 200 evaluate body that is not a JSON object, or has no verdict in the known vocabulary, is logged at ERROR and treated as `BLOCK` under every policy. It used to read as ALLOW. The same holds for a 2xx whose body cannot be decoded (say a gzip `Content-Encoding` over bytes that are not gzip, from a broken proxy) on activity and workflow events: it used to be read as "unreachable" and, under `fail_open`, allowed. Because the status of an undecodable response is not kept, an undecodable 4xx or 5xx blocks too.
- **An allow that arrives after the approval window is approved.** An approval granted in time but polled after `approval_expiration_time` used to raise `ApprovalExpired`; an allow-shaped decision now wins over the expiry flag, as in the base SDK. An expired approval without an allow still raises `ApprovalExpired`.
- **Only an outage follows `on_api_error`.** A signing failure, a failure to obtain a workload token or bootstrap metadata (unreachable, rejected or timing out), or any other unexpected exception while sending an activity or workflow event now raises, so the activity fails and is retried. Previously these were caught and, under the default `fail_open`, the event was allowed. `governance_timeout=None` works again on the activity-event client.

### Changed

- Raise the base SDK dependency to `openbox-sdk-python>=1.5.0`, the base release with refusal classification and the shared outage retry.
- An Okta (v2) 401/403 on evaluate or approval polling now blocks as a refusal (`GovernanceBlock` / `ApprovalRejected`) instead of raising `OpenBoxAuthError` / `OpenBoxSigningError`, which Temporal retried as an ordinary activity failure. The signing reason code's guidance stays in the message.

## [2.0.0] - 2026-09-21

### Added

- **IAM v3 workload identity support:** `initialize(...)`, `create_openbox_worker(...)`, and `OpenBoxPlugin(...)` accept `workload_private_key` for a Keycloak service account. The credential is forwarded to startup validation, governance evaluation, approval polling, governance activities, and the base instrumentation runtime. The base SDK owns token exchange and Core v3 authentication.
- **Okta AI Agent (v2) identity support:** configure `okta_agent_private_key` alone to bootstrap identity metadata from Core, or supply the complete explicit Okta identity configuration. Governance and validation requests use Core's `/api/v2/*` endpoints with RS256 assertions. RSA key validation and request signing are delegated to the base SDK.
- Regression coverage for workload identity forwarding, Okta bootstrap and explicit configuration, authentication failures, and fail-open result metadata.

### Changed

- Raise the base SDK dependency from `openbox-sdk-python>=1.2.0` to `>=1.3.1`, resolved from PyPI.
- Reuse the resolved Okta identity across lifecycle governance and the base instrumentation runtime.

### Fixed

- Preserve `fallback_used` from the base SDK in workload-authenticated governance responses and activity results so callers can identify fail-open decisions.
- Surface Okta authentication and signing failures as `OpenBoxAuthError` / `OpenBoxSigningError`, including approval polling, instead of treating them as fail-open decisions or pending approvals.
- Cover malformed workload private keys with regression tests requiring an error that names `workload_private_key` without exposing the supplied key.

### Security and release automation

- Update the locked `cryptography` dependency from `49.0.0` to `50.0.1`.
- Update the locked `anyio` dependency from `4.12.1` to `4.14.2` to fix the TLS hostname verification vulnerability reported as `CVE-2026-63374`.
- Publish tagged releases through PyPI OIDC trusted publishing, with package-version validation against the pushed tag.
- Add pull-request security scanning.

### Upgrade notes

- Existing OpenBox DID (v1) configuration remains supported. DID and Okta identity configuration are mutually exclusive.
- Okta private-key-only bootstrap requires server validation; `initialize(..., validate=False)` is supported only when bootstrap is not needed. Partial explicit Okta identity configuration is rejected.
- The legacy `emit_handoff(multi_agent_session_id=..., from_agent_did=...)` interface is unchanged.

## [1.4.0] - 2026-07-23

**BREAKING:** Renames the retryable-BLOCK remediation vocabulary introduced in `1.3.0` to `patch`, matching the cross-repository rename of `retry_plan` → `patch` (see the base SDK `1.2.0` changelog and `docs/proposal-block-patch-workflow-restart.md`). No behavior change — this is a terminology rename plus the required base-SDK wire-key bump.

### Changed (BREAKING)

- **Wire key:** the governance directive field is now `patch` (was `retry_plan`), matching the base SDK `1.2.0` `EvaluationResult.patch` / `ApprovalResult.patch` contract.
- **Public API renames:**
  - `RetryableBlockRequest` → `PatchRequest`; `GOVERNANCE_RETRYABLE_BLOCK_SCHEMA_VERSION` → `GOVERNANCE_PATCH_SCHEMA_VERSION` (public `openbox` exports).
  - `max_retryable_block_restarts` → `max_patch_restarts` (`create_openbox_worker()` / `OpenBoxPlugin` / `GovernanceConfig` kwarg).
  - `GovernanceRetryLimitExceeded` → `GovernancePatchLimitExceeded`; `GovernanceRetryInputInvalid` → `GovernancePatchInputInvalid` (`ApplicationError.type` values).
  - `openbox/retryable_block.py` → `openbox/patch.py`; `openbox/retry_coordinator.py` → `openbox/patch_coordinator.py` (internal modules — import directly only if you bypass the public `openbox` exports).
- **Base SDK dependency raised to `openbox-sdk-python>=1.2.0`** (was `>=1.1.0`) — the patch rename requires `handle_patch` from base SDK `1.2.0`.

### Replay compatibility (not breaking)

- The Temporal patch-version marker value (`openbox-retryable-block-v1`) and the workflow-memo restart-count key (`openbox_retryable_block_restart_count`) are UNCHANGED — already-running restart chains keep replaying deterministically and keep their restart budget across the upgrade.
- The legacy `ApplicationError` type `GovernanceRetryableBlock` is still accepted by every extractor (an in-flight restart chain started before this release may still carry it); new executions only ever emit `GovernancePatch`.

### Migration notes

- If you read the raw governance API response yourself (rather than through this SDK), change `retry_plan` to `patch` in your parsing code.
- Rename `max_retryable_block_restarts=` to `max_patch_restarts=` at any `create_openbox_worker()` / `OpenBoxPlugin(...)` call site.
- Rename any direct import of `RetryableBlockRequest` to `PatchRequest` (from `openbox` or `openbox.patch`).

## [1.3.0] - 2026-07-21

### Added

- **Retryable BLOCK workflow restart:** A governance response carrying `BLOCK` with a valid `retry_plan` (containing `new_input`) now triggers a Continue-As-New restart of the workflow using the replacement input. The restart is event-agnostic (supports WorkflowStarted, WorkflowCompleted, WorkflowFailed, SignalReceived, ActivityStarted, ActivityCompleted, Handoff, hook evaluations, and approval polling) and is bounded by the `max_retryable_block_restarts` configuration (default: 3, minimum: 1). When the bound is exceeded, the workflow fails with a non-retryable `GovernanceRetryLimitExceeded` error. The restart count is tracked across the entire workflow chain via a durable memo counter. Plain BLOCK (without a retry plan), HALT, expired approvals, and malformed plans preserve existing behavior and do not restart.

- **Workflow input capture in `WorkflowStarted`:** The `WorkflowStarted` governance event now carries the Temporal workflow arguments in the `activity_input` field, so OpenBox stores and displays workflow input the same way as activity input. The outer argument list is preserved verbatim (`workflow(a, b)` → `[a, b]`; a single list argument stays nested as `[[...]]`; no arguments → `[]`). Because this changes the `send_governance_event` activity input, it is version-gated by a dedicated patch marker (`openbox-workflow-start-input-v1`): new workflow histories include `activity_input`, while histories created before this change replay their original payload unchanged.

### Changed

- **`openbox-sdk-python` dependency raised to `>=1.1.0`, installed from PyPI.** The retryable-BLOCK restart requires `handle_retryable_block` from base SDK 1.1.0; now that 1.1.0 is published, the dependency resolves from PyPI and the temporary local editable source is removed.

## [1.2.1] - 2026-07-21

### Changed

- **Resolve `openbox-sdk-python` from PyPI.** The dependency now installs from the
  published package (floor raised to `>=1.0.1`) instead of a local editable checkout,
  so `pip install openbox-temporal-sdk-python` works without a sibling source tree.

## [1.2.0] - 2026-07-20

### Changed

- **Depends on `openbox-sdk-python>=0.2.0`** (import package `openbox_core`) — the shared
  base SDK owning contracts, the always-strict gate, identity/signing, the evaluate
  client, context runtime, Core `SpanData` wire serialization, generic instrumentation,
  and the conformance kit. The `0.2.0` floor adds Redis/MongoDB/urllib3/urllib
  instrumentation in the base runtime so no hook coverage is lost in the flip.
- **Hook governance is now owned entirely by the base runtime.** The worker/plugin
  build and own an `openbox_core` runtime and call `install_instrumentation()`;
  HTTP/DB/file/function hooks, payload shape, evaluation, and enforcement all live in
  `openbox_core`. LangGraph and Temporal now emit one identical flat hook interface.
- `request_signing` now shims over `openbox_core.identity`. Signed request bytes are
  UNCHANGED — gated byte-for-byte by a golden fixture generated from the pre-migration
  signer (`tests/test_base_sdk_signing_parity.py`).
- `Verdict`, `GuardrailsCheckResult`, and `WorkflowEventType` re-export the shared
  contracts; `GovernanceVerdictResponse` subclasses the shared `EvaluationResult`
  (same public surface, plus `fallback_used`/`diagnostics`/`raw`/`approval_expiration_time`).
- Workflow lifecycle events route through shared `EventEnvelope` factories
  (sandbox-safe pure contracts; wire payloads unchanged).
- Activity execution binds the shared `ActivityContext` with a guaranteed
  try/finally reset — governance context can no longer leak when an activity raises.

### Behavior changes (regression-gated)

- **Approval decision precedence:** approval poll responses parse via the shared
  `ApprovalResult`; `action` now outranks `verdict` when both are present
  (previously verdict-first), and a response with NEITHER field stays PENDING
  (previously implicit ALLOW). Pinned by `tests/test_approval_action_precedence.py`.

### Known behavior differences in the core runtime

- **Completed-hook semantics:** core completed hooks never raise to the caller —
  stop verdicts mark FUTURE execution blocked (abort/halt flags). Some legacy
  completed hooks could raise after the operation ran (HTTP response hook, file
  close); raising post-hoc cannot undo the operation, so the core model drops it
  by design.
- **Fail-closed shaping:** core maps started-hook evaluation failures under
  `on_api_error="fail_closed"` (and started-hook contract errors, always) to a
  non-retryable `GovernanceHalt` via the adapter — same terminal effect as
  legacy's HALT-shaped `GovernanceBlockedError`, different exception chain.
- **Redaction point for `activity_input`:** the core `ActivityContext` receives
  the post-redaction input (what actually ran); the legacy buffer stored the
  pre-redaction value. Core hook payloads therefore never leak redacted fields.

### Added

- `openbox.governance_state.TemporalGovernanceState` — run-scoped state carrying the
  Temporal effects that must survive past a base hook callback: signal BLOCK/HALT
  verdicts that fail the next activity, HITL pending-approval retry markers, and the
  completed-hook stop bridge (completed BLOCK skips the duplicate completed event;
  completed HALT reaches the terminate path). Consumed on every activity exit path.
- `openbox.core_adapter` — `TemporalFrameworkAdapter` (maps base-SDK verdicts to
  native `ApplicationError` types and the retry-based HITL loop; REQUIRE_APPROVAL marks
  the pending-approval retry marker and degrades to a non-retryable block when HITL is
  disabled/skipped; completed BLOCK/HALT records run-scoped stop state with the resolved
  `ActivityContext`), and `create_core_runtime(...)` which builds and owns the base
  runtime the worker/plugin install. `core_activity_scope` is the sole hook-context
  bridge (guaranteed try/finally reset + trace registration).
- Redis, MongoDB, urllib3, and urllib governance now flow through the base runtime.
- Gates: workflow-sandbox import-safety, base-SDK conformance suite driven by the
  Temporal adapter, public-API compatibility suite, and a deterministic
  `llm_completion` hook-parity test (flat interface via the Temporal runtime, no live
  OpenAI credentials).

### Removed

- `WorkflowSpanProcessor`, `WorkflowSpanBuffer`, and the `setup_opentelemetry_for_governance`
  entry point (public exports). Governance instrumentation is installed by the base
  runtime; there is no Temporal-local OpenTelemetry setup to call.
- Temporal-local hook modules `otel_setup`, `hook_governance`, `http_governance_hooks`,
  `db_governance_hooks`, `file_governance_hooks`, `span_processor`, and the dead
  `context_propagation` helper (its ContextVar-to-executor propagation lives in the base
  runtime). Their payload-shape/instrumentation coverage moved to the base SDK suite.
- `openbox.tracing.traced` now wraps `openbox_core.instrumentation.function.governed`;
  `create_span` remains a plain span helper.

### Fixed (legacy file instrumentation — pre-existing upstream)

- **Runtime RecursionError under file instrumentation:** governance evaluation
  itself opens files (httpx/ssl, package-metadata scans via importlib_metadata/
  zipp) — governing those opens re-evaluated recursively until RecursionError.
  traced_open now (1) passes through any open performed on a thread already
  inside file-governance work (re-entrancy guard) and (2) bypasses
  interpreter-owned trees (venv, stdlib, site-packages — sys.prefix/base_prefix
  + sysconfig paths): those reads are Python machinery, not application data
  access. Application paths (./.env, data files, temp files) remain governed.
  Same guard mirrored in the base SDK's file instrumentation.

### Fixed (HTTP hook payloads — pre-existing upstream)

- **Mangled method on httpx spans:** OTel's httpx instrumentation passes the
  method as BYTES; `str(b"POST")` shipped `http_method: "b'POST'"` on every
  httpx started span. Methods now decode bytes-safely at all client paths.
- **Credential leak in governance payloads:** raw request/response headers
  (`authorization`, `cookie`, `set-cookie`, `x-api-key`, …) were sent to Core
  verbatim — live API keys landed in Core logs. All header dicts are now
  redacted at the span-data builder choke point. Same redaction added to the
  base SDK instrumentation. **Rotate any API keys that appeared in payloads.**

### Migration notes

- Base-runtime instrumentation is the sole hook governance path
  and the legacy in-repo hook stack is removed. Approval-retry, signal BLOCK/HALT, and
  completed-hook BLOCK/HALT behavior are preserved (run-scoped, cleaned after use).
- Dropped coverage vs the legacy stack: direct raw-driver DB queries (psycopg2/mysql/
  pymysql/sqlite3 used WITHOUT SQLAlchemy). The base runtime governs SQLAlchemy (all
  backends), asyncpg, Redis, and MongoDB; activating raw dbapi driver instrumentors
  interferes with SQLAlchemy's own dialect queries, so raw-driver-only governance is a
  base-SDK follow-up.

## [1.1.2] - 2026-04-22

### Security

- **API key no longer flows through workflow history.** `send_governance_event` refactored into a `GovernanceActivities` class that holds credentials on `self`; activity inputs carry only `payload`, `timeout`, and `on_api_error`. Before this change, anyone with Describe permissions on the namespace could read the API key from the recorded activity input.

### Added

- W3C trace propagation through Temporal headers, on by default via `enable_trace_propagation=True` on `OpenBoxPlugin` and `create_openbox_worker()`. Uses `temporalio.contrib.opentelemetry.TracingInterceptor` so spans started by the caller stitch to workflow/activity spans on the worker side.
- `ApplicationError` type constants in `errors.py` (`GOVERNANCE_HALT_ERROR_TYPE`, `GOVERNANCE_BLOCK_ERROR_TYPE`, `GOVERNANCE_API_ERROR_TYPE`, `GOVERNANCE_STOP_ERROR_TYPE`) — single source of truth for governance error routing.
- `openbox.activities.GovernanceActivities` class + `build_governance_activities()` factory.

### Fixed

- **Workflow exception shadowing** — `WorkflowFailed` event send is now wrapped in `try/except`, so a `GovernanceHaltError` from `fail_closed + API down` no longer replaces the real workflow error.
- **String-matching on exception types** — `workflow_interceptor` now inspects `ApplicationError.type` via the exception chain instead of `"GovernanceHalt" in str(e)`. Eliminates false positives when a user workflow happens to emit an error message containing a governance keyword.
- **Race creating governance HTTP client** — `hook_governance._get_sync_client` / `_get_async_client` now use double-checked locking. Previously two concurrent activities could each create a client, with the losing instance getting garbage-collected while its connection pool leaked.
- **Replayer plugin coverage** — `test_plugin_integration.py` now passes `plugins=[plugin]` to `Replayer`, so replay tests validate interceptor determinism, not just user workflow code.
- Version-pin mismatch — comments in `openbox/__init__.py` said `temporalio >= 1.24.0` but pyproject/README pin `1.23.0`. Corrected to `1.23.0`.

### Changed

- `plugin.py` / `worker.py` now use `logging.getLogger(__name__)` for initialization status messages instead of `print()`.

## [1.1.1] - 2026-04-07

### Added

- **OpenBoxPlugin** — drop-in `SimplePlugin` integration for Temporal Workers. Single-line setup: `plugins=[OpenBoxPlugin(openbox_url=..., openbox_api_key=...)]`. Auto-registers interceptors, OTel instrumentation, sandbox passthrough, and `send_governance_event` activity
- Plugin integration guide for Temporal AI Partner Ecosystem (`docs/temporal-plugin-integration-guide.md`)
- HTTP body truncation tests (`tests/test_http_body_truncation.py`)
- Plugin unit tests (`tests/test_plugin.py`) and integration/replay tests (`tests/test_plugin_integration.py`)

### Fixed

- **HTTP body truncation** — enforce `max_body_size` (default 64KB) on request/response bodies in governance spans
- **File I/O spans** — remove raw file content from governance payloads; only `bytes_read`/`bytes_written` metadata sent
- **error_type sanitization** — prevent serialized error objects from being sent as `error.cause.error_type` string in WorkflowFailed payloads
- Remove useless f-strings, redundant `(ImportError, Exception)` clauses, merge nested if statements
- Prefix unused `span` param in urllib hook

### Changed

- `temporalio>=1.23.0` (from 1.8.0) for SimplePlugin support
- `GovernanceConfig.max_body_size` default changed from `None` (unlimited) to `65536` (64KB)
- `\w` regex shorthand in API key pattern

### Refactored

- Reduce cognitive complexity across 7 modules: `activity_interceptor.py` (126→split), `workflow_interceptor.py` (40→split), `activities.py` (20→split), `db_governance_hooks.py` (34→split), `otel_setup.py` (51→split), `tracing.py` (85→split), `verdict_handler.py` (16→15)
- Extract shared helpers: `_run_governed_query_sync/async`, `_build_error_dict`, `_extract_dbapi_context`, `_instrument_sqlalchemy`

### Dependencies

- Bump Pygments 2.19.2 → 2.20.0 (ReDoS fix, CVSS 1.9)

## [1.1.0] - 2026-03-09

### Added

- **Hook-level governance** — real-time, per-operation governance evaluation during activity execution
  - Every HTTP request, database query, file operation, and traced function call is evaluated at `started` (before, can block) and `completed` (after, informational) stages
  - Same `POST /api/v1/governance/evaluate` endpoint with new `hook_trigger` field in payload
  - Automatically enabled when using `create_openbox_worker()`
- **Database query governance** — per-query started/completed evaluations for psycopg2, pymysql, mysql-connector, asyncpg, pymongo, redis, sqlalchemy
- **File I/O governance** — per-operation evaluations for open, read, write, readline, readlines, writelines, close (opt-in via `instrument_file_io=True`)
- **`@traced` decorator** (`openbox.tracing`) — function-level governance with OTel spans; zero overhead when governance not configured
- **`GovernanceBlockedError`** — new exception type for hook-level blocking with verdict, reason, and resource identifier
- **Abort propagation** — once one hook blocks, all subsequent hooks for the same activity short-circuit immediately
- **HALT workflow termination** from hook-level governance via `client.terminate()`
- **REQUIRE_APPROVAL** from hook-level governance enters the same HITL approval polling flow as activity-level approvals
- **`duration_ns`** computed for all hook span types (HTTP, file, function — DB already had it)

### Changed

- **`hook_trigger` simplified to boolean** — was a dict with type/stage/data, now just `true`. All data moved to span root fields
- **Span data consolidation** — all type-specific fields at span root (`hook_type`, `http_method`, `db_system`, `file_path`, `function`, etc.)
- **`attributes` is OTel-original only** — no custom `openbox.*`, `http.request.*`, `db.result.*` fields injected
- Hook governance payloads send only the current span per evaluation (not accumulated history)
- Event-level payloads (ActivityStarted/Completed, Workflow events) no longer include spans
- Simplified `WorkflowSpanProcessor` — removed span buffering, governed span tracking, body data merging; `on_end()` now only forwards to fallback exporters

### Fixed

- HALT verdict from hooks now correctly terminates the workflow (previously only stopped the activity like BLOCK)
- REQUIRE_APPROVAL from hooks now enters the approval polling flow (previously raised unhandled error)
- Stale buffer/verdict from previous workflow run no longer carries over when workflow_id is reused
- Subsequent hooks no longer fire after the first hook blocks an activity

## [1.0.21] - 2026-03-04

### Added

- Human-in-the-loop approval with expiration handling
- Approval polling via `POST /api/v1/governance/approval`
- Guardrails: input/output validation and redaction
- `GovernanceVerdictResponse.from_dict()` with guardrails_result parsing
- Output redaction for activity results
- `_deep_update_dataclass()` for in-place dataclass field updates from redacted dicts

### Fixed

- Temporal Payload objects no longer slip through as non-serializable in governance payloads
- Stale buffer detection via run_id comparison

## [1.0.0] - 2026-02-15

### Added

- Initial release
- 6 event types: WorkflowStarted, WorkflowCompleted, WorkflowFailed, SignalReceived, ActivityStarted, ActivityCompleted
- 5-tier verdict system: ALLOW, CONSTRAIN, REQUIRE_APPROVAL, BLOCK, HALT
- HTTP instrumentation via OpenTelemetry (httpx, requests, urllib3, urllib)
- Database instrumentation (psycopg2, pymysql, asyncpg, pymongo, redis, sqlalchemy)
- File I/O instrumentation (opt-in)
- Zero-code setup via `create_openbox_worker()` factory
- Workflow and activity interceptors for governance
- Span buffering and activity context tracking
- `fail_open` / `fail_closed` error policies
- v1.0 backward compatibility for legacy verdict strings
