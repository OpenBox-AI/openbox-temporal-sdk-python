"""Core refusals always block; outages retry inside the timeout, then follow
on_api_error; every fail-open is logged at ERROR.

Refusal contract (core PR #258): HTTP 401/402/403, or any body with
``refusal: true``, blocks whatever ``on_api_error`` says and is never retried.
Timeouts, network errors and 5xx are retried within ``api_timeout`` — the first
attempt gets all of it, retries only what is left; other 4xx are not retried. A real local HTTP server stands in for Core — no HTTP mocks.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import pytest
from temporalio import activity, workflow
from temporalio.client import WorkflowFailureError
from temporalio.common import RetryPolicy
from temporalio.exceptions import ApplicationError
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from openbox.types import Verdict

# Not a credential: assembled so secret scanners do not read a literal key in the test source.
FAKE_API_KEY = "obx_test_" + "refusalsandoutages"

FAIL_OPEN_LOG = (
    "OpenBox governance unavailable — action allowed without policy evaluation (fail_open)"
)
GOVERNED = "ChargeCard"

QUOTA_BODY = {
    "code": 402,
    "message": "evaluation limit reached (1000/1000 this month). Visit Billing to activate your plan.",
    "refusal": True,
    "refusal_reason": "EVALUATION_CAP_REACHED",
    "error": "quota_exceeded",
    "current": 1000,
    "limit": 1000,
    "upgrade_url": "https://platform.openbox.ai/billing",
}

REFUSALS = [
    pytest.param(402, QUOTA_BODY, "EVALUATION_CAP_REACHED", id="402-quota"),
    pytest.param(
        401,
        {"code": 401, "message": "invalid token or agent identity", "refusal": True,
         "refusal_reason": "AUTH_REJECTED"},
        "AUTH_REJECTED",
        id="401-auth-rejected",
    ),
    pytest.param(403, None, None, id="403-no-body"),
    pytest.param(
        503,
        {"code": 503, "message": "licence", "refusal": True, "refusal_reason": "LICENSE_INVALID"},
        "LICENSE_INVALID",
        id="503-refusal-flag-wins",
    ),
]


# A 200 whose body claims gzip but is plain JSON (a broken proxy/CDN): it
# cannot be decoded. The JSON underneath says allow.
UNDECODABLE = object()
TRUNCATED = object()


class ScriptedCore:
    """Local fake Core. ``script(body, nth)`` → (status, body | None, delay_s)."""

    def __init__(self, script):
        self.script = script
        self.lock = threading.Lock()
        self.requests: list[tuple[str, dict, dict]] = []  # (path, body, headers)

    def serve(self) -> str:
        core = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                self._respond(200, {"valid": True})

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length)) if length else {}
                with core.lock:
                    core.requests.append((self.path, body, dict(self.headers)))
                    nth = len(core.requests)
                status, payload, delay = core.script(self.path, body, nth)
                if delay:
                    time.sleep(delay)
                if status is None:
                    self.close_connection = True  # drop it: a fast network failure
                    return
                self._respond(status, payload)

            def _respond(self, code, payload):
                undecodable = payload is UNDECODABLE
                truncated = payload is TRUNCATED
                if undecodable or truncated:
                    payload = {"verdict": "allow"}
                data = b"" if payload is None else json.dumps(payload).encode()
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    if undecodable:
                        self.send_header("Content-Encoding", "gzip")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data[:1] if truncated else data)
                    if truncated:
                        self.close_connection = True
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the client timed out and hung up

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def shutdown(self):
        self.server.shutdown()

    def evaluate_requests(self, event_type=None):
        return [
            (body, headers)
            for path, body, headers in self.requests
            if path.endswith("/governance/evaluate")
            and (event_type is None or body.get("event_type") == event_type)
        ]


@pytest.fixture
def core_factory():
    started = []

    def make(script):
        core = ScriptedCore(script)
        url = core.serve()
        started.append(core)
        return core, url

    yield make
    for core in started:
        core.shutdown()


def GovernanceClient(**kwargs):  # noqa: N802 — lazy: keeps httpx out of the workflow sandbox
    from openbox.client import GovernanceClient as Client

    return Client(**kwargs)


async def send_governance_event(input):
    from openbox.activities import send_governance_event as send

    return await send(input)


def always(status, body=None, delay=0.0):
    return lambda path, req, nth: (status, body, delay)


# ── GovernanceClient (activity events): refusal → BLOCK, never retried ────


@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
@pytest.mark.parametrize(("status", "body", "refusal_reason"), REFUSALS)
async def test_client_refusal_blocks_once(core_factory, status, body, refusal_reason, on_api_error):
    core, url = core_factory(always(status, body))
    client = GovernanceClient(api_url=url, api_key=FAKE_API_KEY, on_api_error=on_api_error)

    verdict = await client.evaluate_event({"event_type": "ActivityStarted"})

    assert verdict.verdict is Verdict.BLOCK
    assert f"HTTP {status}" in verdict.reason
    if refusal_reason:
        assert refusal_reason in verdict.reason
    assert len(core.evaluate_requests()) == 1


@pytest.mark.parametrize("status", [401, 402, 403])
async def test_interrupted_refusal_blocks_evaluation_and_poll_once(core_factory, status):
    core, url = core_factory(always(status, TRUNCATED))
    client = GovernanceClient(api_url=url, api_key=FAKE_API_KEY, on_api_error="fail_open")
    verdict = await client.evaluate_event({"event_type": "ActivityStarted"})
    assert verdict is not None and verdict.verdict is Verdict.BLOCK
    assert f"HTTP {status}" in verdict.reason
    decision = await client.poll_approval("wf", "run", "act")
    assert decision is not None and decision["verdict"] == "block"
    assert len(core.requests) == 2


async def test_client_refusal_reason_carries_message_and_upgrade_url(core_factory):
    _, url = core_factory(always(402, QUOTA_BODY))
    verdict = await GovernanceClient(api_url=url, api_key=FAKE_API_KEY).evaluate_event(
        {"event_type": "ActivityStarted"}
    )
    assert "evaluation limit reached (1000/1000 this month)" in verdict.reason
    assert "https://platform.openbox.ai/billing" in verdict.reason


@pytest.mark.parametrize("status", [401, 402, 403])
async def test_approval_poll_refusal_rejects_instead_of_pending(core_factory, status):
    _, url = core_factory(always(status, {"code": status, "message": "no", "refusal": True}))
    decision = await GovernanceClient(api_url=url, api_key=FAKE_API_KEY).poll_approval(
        "wf", "run", "act"
    )
    assert decision is not None and decision["verdict"] == "block"


# ── Outages: retried inside the timeout, then on_api_error, loudly ────────


async def test_slow_but_healthy_core_answers_on_the_first_attempt(core_factory):
    """The first attempt gets the whole governance timeout, as before."""
    core, url = core_factory(always(200, {"verdict": "block", "reason": "slow"}, delay=0.8))
    client = GovernanceClient(api_url=url, api_key=FAKE_API_KEY, timeout=1.2)
    verdict = await client.evaluate_event({"event_type": "ActivityStarted"})
    assert verdict.verdict is Verdict.BLOCK
    assert len(core.evaluate_requests()) == 1


async def test_slow_timeout_is_not_retried_then_fail_open_logs_error(core_factory, caplog):
    core, url = core_factory(always(200, {"verdict": "block"}, delay=1.5))
    client = GovernanceClient(api_url=url, api_key=FAKE_API_KEY, timeout=1.2)

    started = time.monotonic()
    with caplog.at_level(logging.ERROR):
        verdict = await client.evaluate_event({"event_type": "ActivityStarted"})

    assert verdict is None  # fail_open: allowed …
    assert len(core.evaluate_requests()) == 1  # … the timeout used the whole budget …
    assert time.monotonic() - started < 1.2 + 0.5  # … so no extra latency …
    assert any(FAIL_OPEN_LOG in r.getMessage() for r in caplog.records)  # … loudly


async def test_slow_timeout_under_fail_closed_halts(core_factory):
    core, url = core_factory(always(200, {"verdict": "allow"}, delay=1.5))
    client = GovernanceClient(
        api_url=url, api_key=FAKE_API_KEY, timeout=1.2, on_api_error="fail_closed"
    )
    verdict = await client.evaluate_event({"event_type": "ActivityStarted"})
    assert verdict.verdict is Verdict.HALT
    assert len(core.evaluate_requests()) == 1


async def test_dropped_connection_retried_then_fail_open_logs_error(core_factory, caplog):
    core, url = core_factory(always(None))
    with caplog.at_level(logging.ERROR):
        verdict = await GovernanceClient(api_url=url, api_key=FAKE_API_KEY).evaluate_event(
            {"event_type": "ActivityStarted"}
        )
    assert verdict is None
    assert len(core.evaluate_requests()) == 3
    assert any(FAIL_OPEN_LOG in r.getMessage() for r in caplog.records)


async def test_503_retried_then_succeeds_with_one_idempotency_key(core_factory):
    core, url = core_factory(
        lambda path, req, nth: (503, None, 0) if nth == 1 else (200, {"verdict": "block"}, 0)
    )
    verdict = await GovernanceClient(api_url=url, api_key=FAKE_API_KEY).evaluate_event(
        {"event_type": "ActivityStarted"}
    )
    assert verdict.verdict is Verdict.BLOCK
    (first, h1), (second, h2) = core.evaluate_requests()
    assert first == second
    assert h1["Idempotency-Key"] == h2["Idempotency-Key"]


async def test_503_retried_then_fail_open(core_factory, caplog):
    core, url = core_factory(always(503, {"code": 503, "message": "upstream down"}))
    with caplog.at_level(logging.ERROR):
        verdict = await GovernanceClient(api_url=url, api_key=FAKE_API_KEY).evaluate_event(
            {"event_type": "ActivityStarted"}
        )
    assert verdict is None
    assert len(core.evaluate_requests()) == 3
    assert any(
        FAIL_OPEN_LOG in r.getMessage() and "upstream down" in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.parametrize("status", [400, 404, 409, 413, 422])
async def test_other_4xx_not_retried_fail_open_logged(core_factory, caplog, status):
    core, url = core_factory(always(status, {"code": status, "message": "invalid event_type"}))
    with caplog.at_level(logging.ERROR):
        verdict = await GovernanceClient(api_url=url, api_key=FAKE_API_KEY).evaluate_event(
            {"event_type": "ActivityStarted"}
        )
    assert verdict is None
    assert len(core.evaluate_requests()) == 1
    assert any(FAIL_OPEN_LOG in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("verdict", ["allow", "constrain", "require_approval", "block", "halt"])
async def test_normal_verdict_unchanged(core_factory, caplog, verdict):
    core, url = core_factory(always(200, {"verdict": verdict, "reason": "policy"}))
    with caplog.at_level(logging.ERROR):
        result = await GovernanceClient(api_url=url, api_key=FAKE_API_KEY).evaluate_event(
            {"event_type": "ActivityStarted"}
        )
    assert result.verdict.value == verdict
    assert len(core.evaluate_requests()) == 1
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


# ── send_governance_event (workflow-level events) ─────────────────────────


@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
@pytest.mark.parametrize(("status", "body", "refusal_reason"), REFUSALS)
async def test_workflow_event_refusal_is_a_non_retryable_block(
    core_factory, status, body, refusal_reason, on_api_error
):
    core, url = core_factory(always(status, body))
    with pytest.raises(ApplicationError) as exc_info:
        await send_governance_event(
            {
                "api_url": url,
                "api_key": "obx_test_refusal",
                "payload": {"event_type": "WorkflowStarted", "workflow_id": "wf"},
                "on_api_error": on_api_error,
            }
        )
    assert exc_info.value.type == "GovernanceBlock"
    assert exc_info.value.non_retryable is True
    assert f"HTTP {status}" in str(exc_info.value)
    assert len(core.evaluate_requests()) == 1


async def test_workflow_event_outage_retried_then_fail_open_logged(core_factory, caplog):
    core, url = core_factory(always(502, None))
    with caplog.at_level(logging.ERROR):
        result = await send_governance_event(
            {
                "api_url": url,
                "api_key": "obx_test_outage",
                "payload": {"event_type": "WorkflowStarted", "workflow_id": "wf"},
                "on_api_error": "fail_open",
            }
        )
    assert result["success"] is False
    assert len(core.evaluate_requests()) == 3
    assert any(FAIL_OPEN_LOG in r.getMessage() for r in caplog.records)


# ── A 401/403 is still the base's 1.4.0 auth error (published dependents) ─


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
async def test_v3_auth_refusal_is_an_openbox_auth_error_and_blocks(status, on_api_error):
    """The base raises a 401/403 refusal that is ALSO its OpenBoxAuthError, so
    Temporal 2.0.0 (which only catches the auth class on the v3 path) still
    raises instead of retrying; this version turns it into a BLOCK."""
    from unittest.mock import AsyncMock, MagicMock

    from openbox_core.errors import GovernanceRefusedError as CoreRefusedError
    from openbox_core.errors import OpenBoxAuthError as CoreAuthError
    from openbox_core.errors import classify_refusal

    body = json.dumps({"code": status, "message": "no", "refusal": True,
                       "refusal_reason": "AUTH_REJECTED"}).encode()
    refusal = classify_refusal(status, body)
    assert isinstance(refusal, CoreAuthError)
    assert isinstance(refusal, CoreRefusedError)
    assert refusal.refusal_reason == "AUTH_REJECTED"

    client = GovernanceClient(api_url="https://core.test", api_key=FAKE_API_KEY,
                              on_api_error=on_api_error)
    client._workload_client = MagicMock(aevaluate=AsyncMock(side_effect=refusal))
    verdict = await client.evaluate_event({"event_type": "ActivityStarted"})
    assert verdict.verdict is Verdict.BLOCK
    assert "AUTH_REJECTED" in verdict.reason


# ── timeout=None: httpx "no timeout" still reaches Core ───────────────────


async def test_no_timeout_still_asks_core(core_factory):
    core, url = core_factory(always(200, {"verdict": "block", "reason": "policy"}))
    client = GovernanceClient(api_url=url, api_key=FAKE_API_KEY, timeout=None)
    verdict = await client.evaluate_event({"event_type": "ActivityStarted"})
    assert verdict.verdict is Verdict.BLOCK  # not a fail-open None
    assert len(core.evaluate_requests()) == 1


async def test_no_timeout_outage_is_retried_up_to_the_attempt_limit(core_factory):
    core, url = core_factory(always(503, None))
    client = GovernanceClient(api_url=url, api_key=FAKE_API_KEY, timeout=None)
    assert await client.evaluate_event({"event_type": "ActivityStarted"}) is None
    assert len(core.evaluate_requests()) == 3


# ── A malformed 200 is a contract violation: BLOCK in every mode ─────────

MALFORMED_200 = [
    pytest.param({}, id="empty"),
    pytest.param({"status": "ok"}, id="no-verdict"),
    pytest.param({"verdict": None}, id="null"),
    pytest.param({"verdict": "deny"}, id="unknown"),
    pytest.param({"verdict": "BLOCKED"}, id="unknown-uppercase"),
    pytest.param([{"verdict": "allow"}], id="not-an-object"),
    pytest.param({"verdict": " block "}, id="padded-block"),
    pytest.param({"verdict": "Block "}, id="mixed-case-padded"),
    pytest.param({"verdict": " halt"}, id="leading-space-halt"),
    pytest.param({"verdict": None, "action": "continue"}, id="null-verdict-with-action"),
    pytest.param({"verdict": "__proto__"}, id="proto"),
]


@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
@pytest.mark.parametrize("body", MALFORMED_200)
async def test_malformed_200_blocks_activity_events(core_factory, caplog, body, on_api_error):
    core, url = core_factory(always(200, body))
    client = GovernanceClient(api_url=url, api_key=FAKE_API_KEY, on_api_error=on_api_error)
    with caplog.at_level(logging.ERROR):
        verdict = await client.evaluate_event({"event_type": "ActivityStarted"})
    assert verdict.verdict is Verdict.BLOCK
    assert len(core.evaluate_requests()) == 1
    assert any("contract violation" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
async def test_malformed_200_blocks_workflow_events(core_factory, on_api_error):
    _, url = core_factory(always(200, {"verdict": "deny"}))
    event = {"api_url": url, "api_key": "obx_test_bad", "on_api_error": on_api_error}
    with pytest.raises(ApplicationError) as exc_info:
        await send_governance_event(
            {**event, "payload": {"event_type": "WorkflowStarted", "workflow_id": "wf"}}
        )
    assert exc_info.value.type == "GovernanceBlock"
    # A signal gets the BLOCK result its handler enforces.
    result = await send_governance_event(
        {**event, "payload": {"event_type": "SignalReceived", "workflow_id": "wf"}}
    )
    assert result["verdict"] == "block"


@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
async def test_undecodable_200_blocks_activity_events(core_factory, caplog, on_api_error):
    core, url = core_factory(always(200, UNDECODABLE))
    client = GovernanceClient(api_url=url, api_key=FAKE_API_KEY, on_api_error=on_api_error)
    with caplog.at_level(logging.ERROR):
        verdict = await client.evaluate_event({"event_type": "ActivityStarted"})
    assert verdict.verdict is Verdict.BLOCK
    assert verdict.fallback_used is False
    assert len(core.evaluate_requests()) == 1  # not retried as an outage
    assert any("contract violation" in r.getMessage() for r in caplog.records)
    assert not any(FAIL_OPEN_LOG in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
async def test_undecodable_200_blocks_workflow_events(core_factory, on_api_error):
    core, url = core_factory(always(200, UNDECODABLE))
    event = {"api_url": url, "api_key": "obx_test_bad", "on_api_error": on_api_error}
    with pytest.raises(ApplicationError) as exc_info:
        await send_governance_event(
            {**event, "payload": {"event_type": "WorkflowStarted", "workflow_id": "wf"}}
        )
    assert exc_info.value.type == "GovernanceBlock"
    assert len(core.evaluate_requests()) == 1


# ── Credentials: a failure to obtain or attach them blocks, never fails open ─


@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
async def test_signing_failure_raises_and_sends_nothing(core_factory, on_api_error):
    core, url = core_factory(always(200, {"verdict": "allow"}))
    client = GovernanceClient(api_url=url, api_key=FAKE_API_KEY, on_api_error=on_api_error)
    with patch(
        "openbox.request_signing.prepare_signed_request",
        side_effect=RuntimeError("signer unavailable"),
    ):
        with pytest.raises(RuntimeError, match="signer unavailable"):
            await client.evaluate_event({"event_type": "ActivityStarted"})
    assert core.evaluate_requests() == []


@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
async def test_signing_failure_on_a_workflow_event_raises(core_factory, on_api_error):
    core, url = core_factory(always(200, {"verdict": "allow"}))
    with patch(
        "openbox.request_signing.prepare_signed_request",
        side_effect=RuntimeError("signer unavailable"),
    ):
        with pytest.raises(RuntimeError, match="signer unavailable"):
            await send_governance_event(
                {
                    "api_url": url,
                    "api_key": "obx_test_sign",
                    "payload": {"event_type": "WorkflowStarted", "workflow_id": "wf"},
                    "on_api_error": on_api_error,
                }
            )
    assert core.evaluate_requests() == []


@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
@pytest.mark.parametrize(
    "failure",
    [
        "OpenBox workload identity bootstrap is unavailable (ConnectError)",
        "Keycloak workload token exchange is unavailable (ReadTimeout)",
    ],
)
async def test_v3_credential_failure_raises_in_every_mode(failure, on_api_error):
    """Workload bootstrap / token exchange unreachable or timing out: the base
    raises OpenBoxNetworkError; this client raises too — never a fail-open
    None, never a fail-closed HALT that hides the cause."""
    from unittest.mock import AsyncMock, MagicMock

    from openbox_core.errors import OpenBoxNetworkError as CoreNetworkError

    from openbox.errors import OpenBoxNetworkError

    client = GovernanceClient(api_url="https://core.test", api_key=FAKE_API_KEY,
                              on_api_error=on_api_error)
    client._workload_client = MagicMock(
        aevaluate=AsyncMock(side_effect=CoreNetworkError(failure)),
        apoll_approval=AsyncMock(side_effect=CoreNetworkError(failure)),
    )
    with pytest.raises(OpenBoxNetworkError, match="unavailable"):
        await client.evaluate_event({"event_type": "ActivityStarted"})
    # An approval poll without credentials stays pending — never approved.
    assert await client.poll_approval("wf", "run", "act") is None


async def test_v3_credential_failure_blocks_a_workflow_event():
    from unittest.mock import AsyncMock, MagicMock

    from openbox_core.errors import OpenBoxNetworkError as CoreNetworkError

    from openbox.activities import GovernanceActivities
    from openbox.errors import OpenBoxNetworkError

    activities = GovernanceActivities(
        "https://core.test", "obx_test_v3", workload_private_key="unused-in-test"
    )
    base = MagicMock(
        aevaluate=AsyncMock(side_effect=CoreNetworkError("token exchange timed out")),
        aclose=AsyncMock(),
    )
    with patch("openbox_core.client.EvaluationClient", return_value=base):
        with pytest.raises(OpenBoxNetworkError):
            await activities.send_governance_event(
                {"payload": {"event_type": "WorkflowStarted", "workflow_id": "wf"},
                 "on_api_error": "fail_open"}
            )


# ── X-Request-ID: re-sends of one activity event are metered once ─────────


async def test_activity_event_request_id_is_stable_across_calls(core_factory):
    core, url = core_factory(always(200, {"verdict": "require_approval"}))
    client = GovernanceClient(api_url=url, api_key=FAKE_API_KEY)
    event = {"workflow_id": "wf", "run_id": "run", "activity_id": "7"}
    for _ in range(2):  # the output-approval wait re-sends the same event
        await client.evaluate_event({**event, "event_type": "ActivityCompleted"})
    await client.evaluate_event({**event, "event_type": "ActivityStarted"})
    await client.evaluate_event({**event, "event_type": "ActivityStarted", "hook_trigger": True})

    completed = [h["X-Request-ID"] for _, h in core.evaluate_requests("ActivityCompleted")]
    started = [h["X-Request-ID"] for b, h in core.evaluate_requests("ActivityStarted")]
    assert completed[0] == completed[1]
    assert started[0] != completed[0]  # a different event is a different evaluation
    assert started[1] != started[0]  # a hook evaluation is never deduplicated
    idempotency = [h["Idempotency-Key"] for _, h in core.evaluate_requests("ActivityCompleted")]
    assert idempotency[0] != idempotency[1]  # verdict replay stays per call


async def test_outage_retries_share_the_request_id(core_factory):
    core, url = core_factory(
        lambda path, req, nth: (503, None, 0) if nth == 1 else (200, {"verdict": "allow"}, 0)
    )
    await GovernanceClient(api_url=url, api_key=FAKE_API_KEY).evaluate_event(
        {"event_type": "WorkflowStarted"}
    )
    (_, h1), (_, h2) = core.evaluate_requests()
    assert h1["X-Request-ID"] == h2["X-Request-ID"]


# ── End to end: a refused activity body runs 0 times ──────────────────────


class Body:
    runs = 0


@activity.defn(name=GOVERNED)
async def charge_card(amount: int) -> str:
    Body.runs += 1
    return f"charged {amount}"


@workflow.defn
class ChargeWorkflow:
    @workflow.run
    async def run(self, amount: int) -> str:
        return await workflow.execute_activity(
            GOVERNED,
            amount,
            start_to_close_timeout=timedelta(seconds=30),
            retry_policy=RetryPolicy(maximum_attempts=5, initial_interval=timedelta(milliseconds=50)),
        )


@pytest.fixture
async def env():
    async with await WorkflowEnvironment.start_local() as env:
        yield env


async def _run_charge(env, url):
    from openbox.plugin import OpenBoxPlugin

    with patch("openbox.plugin.validate_api_key"):
        plugin = OpenBoxPlugin(openbox_url=url, openbox_api_key="obx_test_" + "refusale2e")
    task_queue = f"tq-{uuid.uuid4()}"
    async with Worker(
        env.client,
        task_queue=task_queue,
        workflows=[ChargeWorkflow],
        activities=[charge_card],
        plugins=[plugin],
    ):
        return await env.client.execute_workflow(
            ChargeWorkflow.run,
            42,
            id=f"wf-{uuid.uuid4()}",
            task_queue=task_queue,
            execution_timeout=timedelta(seconds=60),
        )


def _refuse_governed_start(status, body):
    def script(path, req, nth):
        if req.get("event_type") == "ActivityStarted" and req.get("activity_type") == GOVERNED:
            return status, body, 0
        return 200, {"verdict": "allow"}, 0

    return script


@pytest.mark.parametrize(("status", "body", "refusal_reason"), REFUSALS)
async def test_e2e_refused_activity_runs_zero_times_under_fail_open(
    env, core_factory, status, body, refusal_reason
):
    Body.runs = 0
    core, url = core_factory(_refuse_governed_start(status, body))

    with pytest.raises(WorkflowFailureError) as failure:
        await _run_charge(env, url)

    chain, cause = [], failure.value.cause
    while cause is not None:
        chain.append(cause)
        cause = getattr(cause, "cause", None)
    block = next(c for c in chain if getattr(c, "type", None) == "GovernanceBlock")
    assert block.non_retryable is True
    assert f"HTTP {status}" in str(block)
    assert Body.runs == 0
    # Non-retryable: one refused start, no activity retries, no HTTP retries.
    assert len(core.evaluate_requests("ActivityStarted")) == 1


async def test_e2e_outage_under_fail_open_runs_the_activity_and_logs_error(
    env, core_factory, caplog
):
    Body.runs = 0

    def script(path, req, nth):
        if req.get("event_type") == "ActivityStarted" and req.get("activity_type") == GOVERNED:
            return 503, None, 0
        return 200, {"verdict": "allow"}, 0

    core, url = core_factory(script)
    with caplog.at_level(logging.ERROR):
        result = await _run_charge(env, url)

    assert result == "charged 42"
    assert Body.runs == 1
    assert len(core.evaluate_requests("ActivityStarted")) == 3
    assert any(FAIL_OPEN_LOG in r.getMessage() for r in caplog.records)
