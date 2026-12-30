"""End-to-end HITL tests: one approved tool call executes the tool body once.

These drive the REAL plugin, workflow interceptor and activity interceptor on an
ephemeral Temporal server against a fake OpenBox Core that models the parts of
Core's behaviour the approval flow depends on:

- an activity event is stored per (workflow_id, run_id, activity_id, event_type);
  re-sending a stored event replays its CURRENT verdict (Core's idempotency
  check), so a decided approval replays as allow (approve) or halt (reject);
- a REQUIRE_APPROVAL verdict opens one approval request for that event;
- the approval poll looks an event up by (workflow_id, run_id, activity_id)
  only, and answers with the EARLIEST event of the activity. Core's lookup has
  no event_type filter and no ordering, which in practice returns the first
  row; once an activity has both an ActivityStarted and an ActivityCompleted
  event, the poll can therefore only report on the start.

A policy that matches both ActivityStarted and ActivityCompleted (the default
"event type unrestricted" rule form) makes Core ask twice for one tool call:
before the tool runs and again for its output. Core decides that; what the SDK
owns is that the second (output-time) approval never re-runs a tool that has
already run, and that the released result is the one that was approved.
"""

import json
import threading
import uuid
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import pytest
from temporalio import activity, workflow
from temporalio.client import WorkflowFailureError
from temporalio.common import RetryPolicy
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

GOVERNED_ACTIVITY = "CreateInvoice"
STARTED = "ActivityStarted"
COMPLETED = "ActivityCompleted"


class FakeCore:
    """In-memory OpenBox Core: evaluate + approval poll + human decisions."""

    def __init__(self, approval_on=(), decisions=None, late_reads=None):
        # Event types of the governed activity that the policy sends to approval.
        self.approval_on = set(approval_on)
        # event_type -> "approve" | "reject" | None (never decided).
        self.decisions = dict(decisions or {})
        # event_type -> status reads (poll or replay) its approval stays
        # pending for before the decision lands: a human who decides late.
        self.late_reads = dict(late_reads or {})
        self.lock = threading.Lock()
        self.events = {}  # (wf, run, act, event_type) -> event dict
        self.order = []  # insertion order of the event keys
        self.approval_requests = []  # event_type of each approval opened
        self.evaluate_calls = []  # (event_type, attempt) of activity events
        self.request_ids = []  # (event_type, X-Request-ID) of activity events
        self.polls = 0

    # -- model ------------------------------------------------------------
    def _read(self, event):
        """One status read of an event; applies a late decision when due."""
        if event["verdict"] == "require_approval":
            event["reads"] += 1
            decision = self.decisions.get(event["event_type"])
            due = event["reads"] > self.late_reads.get(event["event_type"], 0)
            if decision and due:
                event["verdict"] = "allow" if decision == "approve" else "halt"
                event["reason"] = f"approval {decision}"
        return {
            "verdict": event["verdict"],
            "reason": event["reason"],
            "governance_event_id": event["id"],
        }

    def evaluate(self, body):
        activity_id = body.get("activity_id")
        event_type = body.get("event_type")
        if not activity_id or body.get("hook_trigger"):
            return {"verdict": "allow"}
        key = (body["workflow_id"], body["run_id"], activity_id, event_type)
        with self.lock:
            self.evaluate_calls.append((event_type, body.get("attempt")))
            if key in self.events:
                return self._read(self.events[key])
            governed = body.get("activity_type") == GOVERNED_ACTIVITY
            needs_approval = governed and event_type in self.approval_on
            event = {
                "id": str(uuid.uuid4()),
                "event_type": event_type,
                "verdict": "require_approval" if needs_approval else "allow",
                "reason": (
                    "Invoice creation requires approval" if needs_approval else None
                ),
                "reads": 0,
            }
            self.events[key] = event
            self.order.append(key)
            if needs_approval:
                self.approval_requests.append(event_type)
            return {
                "verdict": event["verdict"],
                "reason": event["reason"],
                "governance_event_id": event["id"],
            }

    def poll(self, body):
        with self.lock:
            self.polls += 1
            for key in self.order:
                if key[:3] == (
                    body["workflow_id"],
                    body["run_id"],
                    body["activity_id"],
                ):
                    status = self._read(self.events[key])
                    return {
                        "id": status["governance_event_id"],
                        "action": status["verdict"],
                        "reason": status["reason"],
                    }
        return None

    def decide(self, event_type, decision):
        """A human decides a pending approval now."""
        with self.lock:
            self.decisions[event_type] = decision
            self.late_reads.pop(event_type, None)

    def completion_hold_seen(self):
        with self.lock:
            return COMPLETED in self.approval_requests

    # -- HTTP -------------------------------------------------------------
    def serve(self):
        core = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 (BaseHTTPRequestHandler dispatch name)
                self._respond(200, {"valid": True})

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length)) if length else {}
                if self.path.endswith("/governance/approval"):
                    status = core.poll(body)
                    if status is None:
                        self._respond(404, {"error": "not found"})
                    else:
                        self._respond(200, status)
                else:
                    if body.get("activity_id") and not body.get("hook_trigger"):
                        with core.lock:
                            core.request_ids.append(
                                (
                                    body.get("event_type"),
                                    self.headers.get("X-Request-ID"),
                                )
                            )
                    self._respond(200, core.evaluate(body))

            def _respond(self, code, payload):
                data = json.dumps(payload).encode("utf-8")
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the worker went away mid-request

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server


class ToolBody:
    """Counts real executions of the tool body across all attempts."""

    lock = threading.Lock()
    executions = 0

    @classmethod
    def reset(cls):
        with cls.lock:
            cls.executions = 0

    @classmethod
    def run(cls) -> int:
        with cls.lock:
            cls.executions += 1
            return cls.executions


@activity.defn(name=GOVERNED_ACTIVITY)
async def create_invoice(amount: int) -> dict:
    run_number = ToolBody.run()
    return {"invoice_id": f"inv-{run_number}", "amount": amount}


@activity.defn(name=GOVERNED_ACTIVITY)
async def create_large_invoice(amount: int) -> dict:
    """A result that fits Temporal's payload limit on its own, but not once
    base64-encoded into the held record."""
    run_number = ToolBody.run()
    return {"invoice_id": f"inv-{run_number}", "pdf": "x" * (1600 * 1024)}


@activity.defn(name=GOVERNED_ACTIVITY)
async def lookup_customer(amount: int) -> dict:
    ToolBody.run()
    return {"name": "Jane Roe", "ssn": "123-45-6789", "amount": amount}


class RedactingCore(FakeCore):
    """Core whose output guardrail redacts the SSN of the governed activity."""

    def evaluate(self, body):
        out = super().evaluate(body)
        if (
            body.get("event_type") == COMPLETED
            and body.get("activity_type") == GOVERNED_ACTIVITY
        ):
            out["guardrails_result"] = {
                "input_type": "activity_output",
                "redacted_input": {
                    "name": "Jane Roe",
                    "ssn": "[REDACTED]",
                    "amount": 120,
                },
                "validation_passed": True,
            }
        return out


class SlowFirstCompletionCore(FakeCore):
    """Core that stores the first ActivityCompleted, then is slow to answer it:
    the window in which the worker can be lost mid-request."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.completed_outputs = []
        self._slowed = False

    def evaluate(self, body):
        out = super().evaluate(body)
        if body.get("event_type") == COMPLETED and body.get("activity_type"):
            with self.lock:
                self.completed_outputs.append(body.get("activity_output"))
                slow, self._slowed = not self._slowed, True
            if slow:
                import time

                time.sleep(2.0)
        return out


_RETRY = RetryPolicy(
    initial_interval=timedelta(milliseconds=100),
    backoff_coefficient=1.0,
    maximum_attempts=40,
)


@workflow.defn
class InvoiceWorkflow:
    @workflow.run
    async def run(self, amount: int) -> dict:
        return await workflow.execute_activity(
            GOVERNED_ACTIVITY,
            amount,
            start_to_close_timeout=timedelta(seconds=10),
            retry_policy=_RETRY,
        )


@workflow.defn
class LocalInvoiceWorkflow:
    @workflow.run
    async def run(self, amount: int) -> dict:
        return await workflow.execute_local_activity(
            GOVERNED_ACTIVITY,
            amount,
            start_to_close_timeout=timedelta(seconds=10),
            retry_policy=_RETRY,
        )


def _plugin(core_url: str):
    from openbox.plugin import OpenBoxPlugin

    credential = "obx_test_" + "approvalsingleexecution"
    with patch("openbox.plugin.validate_api_key"):
        return OpenBoxPlugin(openbox_url=core_url, openbox_api_key=credential)


def _worker(env, core_url, task_queue, tool=create_invoice):
    return Worker(
        env.client,
        task_queue=task_queue,
        workflows=[InvoiceWorkflow, LocalInvoiceWorkflow],
        activities=[tool],
        plugins=[_plugin(core_url)],
    )


@pytest.fixture
async def env():
    async with await WorkflowEnvironment.start_local() as env:
        yield env


@pytest.fixture(autouse=True)
def reset_tool_body():
    ToolBody.reset()
    yield
    ToolBody.reset()


async def _run(
    env, core, *, expect_failure=False, wf=InvoiceWorkflow, tool=create_invoice
):
    """Run the workflow; on expected failure, return the innermost cause."""
    server = core.serve()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    task_queue = f"tq-{uuid.uuid4()}"
    try:
        async with _worker(env, url, task_queue, tool):
            run = env.client.execute_workflow(
                wf.run,
                120,
                id=f"wf-{uuid.uuid4()}",
                task_queue=task_queue,
                execution_timeout=timedelta(seconds=60),
            )
            if expect_failure:
                with pytest.raises(WorkflowFailureError) as failure:
                    await run
                cause = failure.value.cause
                while getattr(cause, "cause", None) is not None:
                    cause = cause.cause
                return cause
            return await run
    finally:
        server.shutdown()


class TestOneApprovedToolCallRunsTheToolOnce:
    async def test_start_gated_approval_asks_once_and_runs_once(self, env):
        core = FakeCore(approval_on={STARTED}, decisions={STARTED: "approve"})

        result = await _run(env, core)

        assert core.approval_requests == [STARTED]
        assert ToolBody.executions == 1
        assert result == {"invoice_id": "inv-1", "amount": 120}

    async def test_output_time_approval_does_not_rerun_the_tool(self, env):
        core = FakeCore(
            approval_on={STARTED, COMPLETED},
            decisions={STARTED: "approve", COMPLETED: "approve"},
        )

        result = await _run(env, core)

        # Core asks for the start and for the output; each is asked once.
        assert core.approval_requests == [STARTED, COMPLETED]
        assert ToolBody.executions == 1
        # The released result is the one produced (and approved) by that run.
        assert result == {"invoice_id": "inv-1", "amount": 120}

    async def test_undecided_output_approval_keeps_waiting_without_rerunning(self, env):
        core = FakeCore(
            approval_on={STARTED, COMPLETED},
            decisions={STARTED: "approve", COMPLETED: "approve"},
            late_reads={COMPLETED: 6},
        )

        result = await _run(env, core)

        assert ToolBody.executions == 1
        assert result == {"invoice_id": "inv-1", "amount": 120}
        # The activity was retried while waiting, but never re-announced a
        # start after the tool body had run.
        started_after_run = [
            attempt
            for event_type, attempt in core.evaluate_calls
            if event_type == STARTED and attempt > 2
        ]
        assert started_after_run == []

    async def test_rejected_start_never_runs_the_tool(self, env):
        core = FakeCore(approval_on={STARTED}, decisions={STARTED: "reject"})

        await _run(env, core, expect_failure=True)

        assert ToolBody.executions == 0

    # Core stores a rejection as HALT, and its scheduler turns an approval
    # whose window ran out into HALT ("approval request expired"): both reach
    # the waiting retry as the replayed verdict of the held event.
    @pytest.mark.parametrize("decision", ["reject", "expire"])
    async def test_rejected_or_expired_output_is_withheld_and_the_tool_not_rerun(
        self, env, decision
    ):
        core = FakeCore(
            approval_on={STARTED, COMPLETED},
            decisions={STARTED: "approve", COMPLETED: decision},
        )

        await _run(env, core, expect_failure=True)

        assert ToolBody.executions == 1

    async def test_output_approval_never_decided_withholds_and_never_reruns(self, env):
        """Nobody decides the output approval: every retry waits again, none
        runs the tool, and when the retries run out the result is withheld."""
        core = FakeCore(
            approval_on={STARTED, COMPLETED},
            decisions={STARTED: "approve", COMPLETED: None},
        )

        cause = await _run(env, core, expect_failure=True)

        assert ToolBody.executions == 1
        assert getattr(cause, "type", None) == "ApprovalPending"
        completed_attempts = [a for t, a in core.evaluate_calls if t == COMPLETED]
        assert len(completed_attempts) > 30  # it kept waiting across retries
        assert [a for t, a in core.evaluate_calls if t == STARTED] == [1, 2]


class TestOutputApprovalThatCannotBeHeldFailsClosed:
    """Where the result cannot be held across retries, a retry would run the
    tool again. The output is withheld and the activity fails, never re-run."""

    async def test_local_activity(self, env):
        core = FakeCore(
            approval_on={STARTED, COMPLETED},
            decisions={STARTED: "approve", COMPLETED: "approve"},
        )

        cause = await _run(env, core, expect_failure=True, wf=LocalInvoiceWorkflow)

        assert ToolBody.executions == 1
        assert cause.type == "GovernanceBlock"
        assert cause.non_retryable is True

    async def test_result_too_large_to_hold(self, env):
        core = FakeCore(
            approval_on={STARTED, COMPLETED},
            decisions={STARTED: "approve", COMPLETED: "approve"},
        )

        cause = await _run(env, core, expect_failure=True, tool=create_large_invoice)

        assert ToolBody.executions == 1
        assert cause.type == "GovernanceBlock"
        assert "too large" in str(cause)

    async def test_start_only_approval_on_a_local_activity_still_runs(self, env):
        core = FakeCore(approval_on={STARTED}, decisions={STARTED: "approve"})

        result = await _run(env, core, wf=LocalInvoiceWorkflow)

        assert ToolBody.executions == 1
        assert result == {"invoice_id": "inv-1", "amount": 120}


class TestWorkerLostDuringTheCompletionEvaluate:
    async def test_retry_resumes_the_held_result_instead_of_rerunning(self, env):
        """The result is held BEFORE the ActivityCompleted evaluate is sent. A
        worker lost mid-request (rolling deploy) leaves the hold behind, so the
        retry releases the output the approver saw — the tool never runs a
        second time and no unseen output rides on the first approval."""
        import asyncio

        core = SlowFirstCompletionCore(
            approval_on={STARTED, COMPLETED},
            decisions={STARTED: "approve", COMPLETED: None},
        )
        server = core.serve()
        url = f"http://127.0.0.1:{server.server_address[1]}"
        task_queue = f"tq-{uuid.uuid4()}"
        try:
            async with _worker(env, url, task_queue):
                handle = await env.client.start_workflow(
                    InvoiceWorkflow.run,
                    120,
                    id=f"wf-{uuid.uuid4()}",
                    task_queue=task_queue,
                    execution_timeout=timedelta(seconds=60),
                )
                for _ in range(200):
                    if core.completed_outputs:
                        break
                    await asyncio.sleep(0.05)
                assert ToolBody.executions == 1
                # The worker goes away while that evaluate is still in flight.
            core.decide(COMPLETED, "approve")
            async with _worker(env, url, task_queue):
                result = await handle.result()
        finally:
            server.shutdown()

        assert ToolBody.executions == 1
        assert result == {"invoice_id": "inv-1", "amount": 120}
        assert core.approval_requests == [STARTED, COMPLETED]
        assert {o["invoice_id"] for o in core.completed_outputs} == {"inv-1"}


class TestHeldOutputIsTheReleasedOne:
    async def test_pending_hold_carries_the_redacted_output_only(self, env):
        """While the output approval is pending, the activity's heartbeat
        details (readable by anyone with namespace access, unless a payload
        codec encrypts them) hold the REDACTED output, once — never the raw one."""
        import asyncio

        core = RedactingCore(
            approval_on={STARTED, COMPLETED},
            decisions={STARTED: "approve", COMPLETED: None},
        )
        server = core.serve()
        url = f"http://127.0.0.1:{server.server_address[1]}"
        task_queue = f"tq-{uuid.uuid4()}"
        try:
            async with _worker(env, url, task_queue, tool=lookup_customer):
                handle = await env.client.start_workflow(
                    InvoiceWorkflow.run,
                    120,
                    id=f"wf-{uuid.uuid4()}",
                    task_queue=task_queue,
                    execution_timeout=timedelta(seconds=60),
                )
                for _ in range(200):
                    if core.completion_hold_seen():
                        break
                    await asyncio.sleep(0.05)
                await asyncio.sleep(1.0)  # let a waiting retry park the hold
                description = await handle.describe()
                await handle.terminate("test done")
        finally:
            server.shutdown()

        details = b"".join(
            payload.data
            for pending in description.raw_description.pending_activities
            for payload in pending.heartbeat_details.payloads
        ).decode("utf-8", "replace")
        assert "openbox_held_completion" in details
        assert "123-45-6789" not in details
        assert "activity_output" not in details  # the output is stored once


class TestOutputApprovalWaitIsMeteredOnce:
    async def test_every_resend_of_the_held_event_carries_one_request_id(self, env):
        core = FakeCore(
            approval_on={STARTED, COMPLETED},
            decisions={STARTED: "approve", COMPLETED: "approve"},
            late_reads={COMPLETED: 4},
        )

        await _run(env, core)

        completed = [rid for event, rid in core.request_ids if event == COMPLETED]
        started = [rid for event, rid in core.request_ids if event == STARTED]
        assert len(completed) > 2  # the wait re-sent the event
        assert len(set(completed)) == 1  # … under one X-Request-ID
        assert len(set(started)) == 1
        assert set(started) != set(completed)


class TestHeldResultSurvivesAWorkerChange:
    async def test_output_approval_resumes_on_a_fresh_worker(self, env):
        """The held result lives with the activity on the Temporal server, so a
        retry picked up by another worker (fresh plugin, fresh in-memory state)
        releases it without running the tool again."""
        import asyncio

        core = FakeCore(
            approval_on={STARTED, COMPLETED},
            decisions={STARTED: "approve", COMPLETED: None},
        )
        server = core.serve()
        url = f"http://127.0.0.1:{server.server_address[1]}"
        task_queue = f"tq-{uuid.uuid4()}"
        try:
            async with _worker(env, url, task_queue):
                handle = await env.client.start_workflow(
                    InvoiceWorkflow.run,
                    120,
                    id=f"wf-{uuid.uuid4()}",
                    task_queue=task_queue,
                    execution_timeout=timedelta(seconds=60),
                )
                for _ in range(200):
                    if core.completion_hold_seen():
                        break
                    await asyncio.sleep(0.05)
                assert core.completion_hold_seen()
                # Let at least one retry poll the still-pending output approval
                # on this worker before it goes away.
                await asyncio.sleep(0.5)

            core.decide(COMPLETED, "approve")
            async with _worker(env, url, task_queue):
                result = await handle.result()
        finally:
            server.shutdown()

        assert ToolBody.executions == 1
        assert result == {"invoice_id": "inv-1", "amount": 120}
