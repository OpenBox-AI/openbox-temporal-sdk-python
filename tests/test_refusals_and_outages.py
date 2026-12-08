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
                data = b"" if payload is None else json.dumps(payload).encode()
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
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
    client = GovernanceClient(api_url=url, api_key="obx_test_refusal", on_api_error=on_api_error)

    verdict = await client.evaluate_event({"event_type": "ActivityStarted"})

    assert verdict.verdict is Verdict.BLOCK
    assert f"HTTP {status}" in verdict.reason
    if refusal_reason:
        assert refusal_reason in verdict.reason
    assert len(core.evaluate_requests()) == 1


async def test_client_refusal_reason_carries_message_and_upgrade_url(core_factory):
    _, url = core_factory(always(402, QUOTA_BODY))
    verdict = await GovernanceClient(api_url=url, api_key="obx_test_refusal").evaluate_event(
        {"event_type": "ActivityStarted"}
    )
    assert "evaluation limit reached (1000/1000 this month)" in verdict.reason
    assert "https://platform.openbox.ai/billing" in verdict.reason


@pytest.mark.parametrize("status", [401, 402, 403])
async def test_approval_poll_refusal_rejects_instead_of_pending(core_factory, status):
    _, url = core_factory(always(status, {"code": status, "message": "no", "refusal": True}))
    decision = await GovernanceClient(api_url=url, api_key="obx_test_refusal").poll_approval(
        "wf", "run", "act"
    )
    assert decision is not None and decision["verdict"] == "block"


# ── Outages: retried inside the timeout, then on_api_error, loudly ────────


async def test_slow_but_healthy_core_answers_on_the_first_attempt(core_factory):
    """The first attempt gets the whole governance timeout, as before."""
    core, url = core_factory(always(200, {"verdict": "block", "reason": "slow"}, delay=0.8))
    client = GovernanceClient(api_url=url, api_key="obx_test_slow", timeout=1.2)
    verdict = await client.evaluate_event({"event_type": "ActivityStarted"})
    assert verdict.verdict is Verdict.BLOCK
    assert len(core.evaluate_requests()) == 1


async def test_slow_timeout_is_not_retried_then_fail_open_logs_error(core_factory, caplog):
    core, url = core_factory(always(200, {"verdict": "block"}, delay=1.5))
    client = GovernanceClient(api_url=url, api_key="obx_test_outage", timeout=1.2)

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
        api_url=url, api_key="obx_test_outage", timeout=1.2, on_api_error="fail_closed"
    )
    verdict = await client.evaluate_event({"event_type": "ActivityStarted"})
    assert verdict.verdict is Verdict.HALT
    assert len(core.evaluate_requests()) == 1


async def test_dropped_connection_retried_then_fail_open_logs_error(core_factory, caplog):
    core, url = core_factory(always(None))
    with caplog.at_level(logging.ERROR):
        verdict = await GovernanceClient(api_url=url, api_key="obx_test_outage").evaluate_event(
            {"event_type": "ActivityStarted"}
        )
    assert verdict is None
    assert len(core.evaluate_requests()) == 3
    assert any(FAIL_OPEN_LOG in r.getMessage() for r in caplog.records)


async def test_503_retried_then_succeeds_with_one_idempotency_key(core_factory):
    core, url = core_factory(
        lambda path, req, nth: (503, None, 0) if nth == 1 else (200, {"verdict": "block"}, 0)
    )
    verdict = await GovernanceClient(api_url=url, api_key="obx_test_outage").evaluate_event(
        {"event_type": "ActivityStarted"}
    )
    assert verdict.verdict is Verdict.BLOCK
    (first, h1), (second, h2) = core.evaluate_requests()
    assert first == second
    assert h1["Idempotency-Key"] == h2["Idempotency-Key"]


async def test_503_retried_then_fail_open(core_factory, caplog):
    core, url = core_factory(always(503, {"code": 503, "message": "upstream down"}))
    with caplog.at_level(logging.ERROR):
        verdict = await GovernanceClient(api_url=url, api_key="obx_test_outage").evaluate_event(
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
        verdict = await GovernanceClient(api_url=url, api_key="obx_test_4xx").evaluate_event(
            {"event_type": "ActivityStarted"}
        )
    assert verdict is None
    assert len(core.evaluate_requests()) == 1
    assert any(FAIL_OPEN_LOG in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("verdict", ["allow", "constrain", "require_approval", "block", "halt"])
async def test_normal_verdict_unchanged(core_factory, caplog, verdict):
    core, url = core_factory(always(200, {"verdict": verdict, "reason": "policy"}))
    with caplog.at_level(logging.ERROR):
        result = await GovernanceClient(api_url=url, api_key="obx_test_ok").evaluate_event(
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
