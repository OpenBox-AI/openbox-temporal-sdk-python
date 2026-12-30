"""OpenBox Temporal SDK — Governance HTTP Client.

Centralizes governance API HTTP calls for activity-level events.
Used by ActivityGovernanceInterceptor for ActivityStarted/ActivityCompleted.

NOT sandbox-safe — uses logging at module level. Do NOT import from
workflow_interceptor.py or other workflow-context code.

Note: httpx is imported lazily inside methods to avoid loading it at module
level. Module-level httpx import triggers Temporal sandbox restrictions
(os.stat). This mirrors the existing pattern in activity_interceptor.py.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from .types import GovernanceVerdictResponse, Verdict

logger = logging.getLogger(__name__)

# v1 (OpenBox DID / unsigned) routes — byte-compatible, unchanged.
_EVALUATE_PATH = "/api/v1/governance/evaluate"
_APPROVAL_PATH = "/api/v1/governance/approval"
# v2 (Okta AI Agent) routes (proposal §13.7; contract §2.2).
_EVALUATE_PATH_V2 = "/api/v2/governance/evaluate"
_APPROVAL_PATH_V2 = "/api/v2/governance/approval"


def _check_expiration(data: dict) -> dict:
    """Check approval_expiration_time and set expired=True if past.

    Modifies data in-place. Returns data dict.
    Handles formats: ISO Z, ISO offset, space-separated from DB.
    """
    expiration_time_str = data.get("approval_expiration_time")
    if not expiration_time_str:
        return data

    try:
        normalized = expiration_time_str.replace("Z", "+00:00").replace(" ", "T")
        expiration_time = datetime.fromisoformat(normalized)
        if expiration_time.tzinfo is None:
            expiration_time = expiration_time.replace(tzinfo=timezone.utc)
        current_time = datetime.now(timezone.utc)
        if current_time > expiration_time:
            data["expired"] = True
    except (ValueError, TypeError) as e:
        logger.warning(
            f"Failed to parse approval_expiration_time '{expiration_time_str}': {e}"
        )

    return data


def _extract_reason_code(body: Optional[bytes]) -> Optional[str]:
    """Machine reason code from Core's JSON error body, if present."""
    import json

    if not body:
        return None
    try:
        data = json.loads(body.decode("utf-8", errors="replace"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    code = data.get("reason_code") or data.get("code") or data.get("reason")
    return code if isinstance(code, str) else None


def refusal_verdict(response: Any) -> Optional[GovernanceVerdictResponse]:
    """BLOCK verdict for a Core refusal, else None.

    A refusal is HTTP 401/402/403 or any body with ``refusal: true`` (base SDK
    ``classify_refusal``). It always blocks, whatever ``on_api_error`` says,
    and is never retried: the same request gets the same answer until a key,
    plan or licence changes. Returned as a BLOCK verdict so every caller
    enforces it through its existing non-retryable GovernanceBlock path. A
    signing ``reason_code`` (Okta/DID) keeps its actionable guidance.
    """
    from openbox_core.errors import classify_refusal

    detail = None
    if response.status_code in (401, 403):
        reason_code = _extract_reason_code(getattr(response, "content", None))
        if reason_code:
            from openbox_core.errors import map_signing_error as core_map_signing_error

            detail = str(core_map_signing_error(reason_code))
    refusal = classify_refusal(
        response.status_code, getattr(response, "content", None), detail=detail
    )
    if refusal is None:
        return None
    logger.error(
        "OpenBox Core refused the request — action blocked: %s", refusal.reason
    )
    return GovernanceVerdictResponse(verdict=Verdict.BLOCK, reason=refusal.reason)


# Namespace of the stable X-Request-ID of an activity lifecycle event.
_REQUEST_ID_NAMESPACE = uuid.UUID("5f0c8a52-7d0e-4c1e-9b8e-0b6f2d0e7a11")


def activity_request_id(payload: dict) -> Optional[str]:
    """Stable ``X-Request-ID`` for an activity lifecycle event, else None.

    Core meters an evaluation once per ``X-Request-ID`` (billing pre-flight)
    and stores an activity event once per (workflow, run, activity, event
    type). Deriving the id from that same key makes every re-send of one
    event — outage retries, activity retries, the output-approval wait —
    billed once. Hook evaluations share an activity's key but are separate
    evaluations, so they (and workflow-level events) get one id per call.
    """
    if payload.get("hook_trigger"):
        return None
    parts = [
        payload.get(k) for k in ("workflow_id", "run_id", "activity_id", "event_type")
    ]
    if not all(isinstance(part, str) and part for part in parts):
        return None
    return str(uuid.uuid5(_REQUEST_ID_NAMESPACE, "\x1f".join(map(str, parts))))


def verdict_from_response(response: Any) -> GovernanceVerdictResponse:
    """The verdict of a 200 evaluate response.

    The base ``parse_wire_verdict`` is the one source of truth: exact values
    only (no trimming, case folding or null), ``action`` only when the body
    has no ``verdict`` key. Anything else is a contract violation: logged at
    ERROR and a BLOCK in every mode. The lenient parser would read it as
    ALLOW, so schema drift would silently switch governance off.
    """
    from openbox_core.contracts.results import parse_wire_verdict

    try:
        data = response.json()
    except Exception:
        data = None
    verdict = parse_wire_verdict(data)
    if verdict is None:
        reason = (
            "Governance API returned a malformed response (no valid verdict): "
            f"HTTP {response.status_code} {response.text[:200]!r}"
        )
        logger.error(
            "OpenBox governance contract violation — action blocked: %s", reason
        )
        return GovernanceVerdictResponse(verdict=Verdict.BLOCK, reason=reason)
    parsed = GovernanceVerdictResponse.from_dict(data)
    # The strict parser's verdict is the one enforced; from_dict fills the rest.
    parsed.verdict = verdict
    return parsed


class _InterruptedRefusal(Exception):
    """Core already refused, but the connection failed while reading the detail."""

    def __init__(self, status: int) -> None:
        super().__init__(status)
        self.status = status


async def read_refusal(response: Any) -> None:
    """HTTPX response hook, invoked after headers and before post() reads the body."""
    from openbox_core.errors import REFUSAL_STATUS_CODES

    if response.status_code in REFUSAL_STATUS_CODES:
        try:
            await response.aread()
        except Exception as exc:
            # Keep the status even if closing the broken connection also fails.
            from contextlib import suppress

            with suppress(Exception):
                await response.aclose()
            raise _InterruptedRefusal(response.status_code) from exc


async def _post(http: Any, url: str, **kwargs: Any) -> Any:
    try:
        return await http.post(url, **kwargs)
    except _InterruptedRefusal as exc:
        import httpx

        return httpx.Response(exc.status)


async def post_with_outage_retry(
    http: Any,
    url: str,
    prepare,
    timeout: Optional[float],
    *,
    request_id: Optional[str] = None,
) -> Any:
    """POST with the base SDK's outage retry inside ``timeout``.

    ``prepare()`` returns ``(headers, body)`` and runs once per attempt —
    nonces/jtis are single-use, so every attempt is re-signed. The first
    signing runs before the budget starts, so the first attempt gets the
    whole timeout. All attempts share one Idempotency-Key, so Core replays
    the original verdict for an event it already applied, and one
    ``X-Request-ID`` (``request_id``, default one per call), so Core meters
    it once. ``timeout=None`` means no budget: only the attempt limit bounds
    the retries. Returns the first non-outage response; raises base
    ``GovernanceAPIError`` once timeouts/network errors/5xx outlast the
    attempts or the budget. Anything else (a signing failure, a bug) raises.
    """
    import httpx
    from openbox_core.client import (
        IDEMPOTENCY_HEADER,
        REQUEST_ID_HEADER,
        asend_with_outage_retry,
    )

    idempotency_key = uuid.uuid4().hex
    first: Optional[tuple] = prepare()

    async def send(attempt_timeout: Optional[float]) -> Any:
        nonlocal first
        headers, body = first or prepare()
        first = None
        headers[IDEMPOTENCY_HEADER] = idempotency_key
        headers[REQUEST_ID_HEADER] = request_id or idempotency_key
        try:
            return await _post(
                http, url, content=body, headers=headers, timeout=attempt_timeout
            )
        except httpx.DecodingError as error:
            # A body that cannot be decoded (say a gzip header over bytes that
            # are not gzip, from a broken proxy) is never a verdict. Left to
            # the retry helper it reads as "unreachable" and fails open.
            # Refusals were already handled by read_refusal.
            return httpx.Response(
                200, content=f"<undecodable response body: {error}>".encode()
            )

    return await asend_with_outage_retry(send, timeout)


def log_fail_open(error_msg: str) -> None:
    """Every fail-open is logged at ERROR — a bypass is never silent."""
    from openbox_core.client import FAIL_OPEN_LOG_MESSAGE

    logger.error(FAIL_OPEN_LOG_MESSAGE, error_msg)


class GovernanceClient:
    """HTTP client for OpenBox Core governance API.

    Centralizes evaluate_event and poll_approval HTTP calls with
    consistent auth headers and error policy handling.

    Note: Uses per-call httpx.AsyncClient (async with) for test mock
    compatibility. The client object itself provides persistent auth
    header caching and error policy configuration.
    """

    def __init__(
        self,
        *,
        api_url: str,
        api_key: str,
        timeout: Optional[float] = 30.0,
        on_api_error: str = "fail_open",
        agent_did: Optional[str] = None,
        signer=None,
        okta_identity=None,
        workload_private_key: Optional[str] = None,
    ):
        self._api_url = api_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout
        self._on_api_error = on_api_error
        # DID + Ed25519 signer for AIP signed requests (None = unsigned mode).
        # okta_identity (v2, proposal §13.7): a loaded OktaAgentIdentity —
        # mutually exclusive with agent_did/signer. Fall back to the
        # globally-configured identity when ALL THREE are omitted, so manual
        # setups that called initialize() with signing don't send unsigned
        # (or wrong-version) calls.
        from .config import resolve_signing_defaults

        self._agent_did, self._signer, self._okta_identity = resolve_signing_defaults(
            agent_did, signer, okta_identity
        )
        self._workload_client = None
        if workload_private_key:
            from openbox_core.client import EvaluationClient

            from .request_signing import _sdk_identifier

            self._workload_client = EvaluationClient(
                self._api_url,
                self._api_key,
                timeout_seconds=self._timeout,
                on_api_error=self._on_api_error,
                workload_private_key=workload_private_key,
                sdk_version=_sdk_identifier(),
            )

    async def evaluate_event(
        self, payload: dict
    ) -> Optional[GovernanceVerdictResponse]:
        """Send governance event to the version-appropriate evaluate route.

        Args:
            payload: Pre-built governance event payload dict.

        Returns:
            GovernanceVerdictResponse on success.
            GovernanceVerdictResponse(BLOCK) when Core refuses (401/402/403 or
                ``refusal: true``), or answers 200 with no valid verdict — in
                every mode, whatever on_api_error says.
            None on API error with fail_open policy (logged at ERROR), after
                timeouts / network errors / 5xx were retried within the timeout.
            GovernanceVerdictResponse(HALT) on API error with fail_closed policy.

        Raises:
            Anything that is not an outage — a signing failure, an unexpected
            exception — so the activity fails and is retried, never allowed.
        """
        # Lazy import — avoids Temporal sandbox restrictions at module level
        import httpx

        request_id = activity_request_id(payload)

        if self._workload_client is not None:
            try:
                result = await self._workload_client.aevaluate(
                    payload, request_id=request_id
                )
            except Exception as exc:
                return self._handle_workload_error(exc)
            # Preserve the absence of a wire response. Filling in verdict fields
            # below would make a local fallback look like a real Core decision.
            if result.fallback_used and result.verdict is Verdict.ALLOW and not result.raw:
                return GovernanceVerdictResponse(
                    verdict=result.verdict, reason=result.reason, fallback_used=True
                )
            data = dict(result.raw)
            data.setdefault("verdict", result.verdict.value)
            data.setdefault("reason", result.reason)
            data.setdefault("policy_id", result.policy_id)
            data.setdefault("risk_score", result.risk_score)
            data.setdefault("fallback_used", result.fallback_used)
            return GovernanceVerdictResponse.from_dict(data)

        if self._okta_identity is not None:
            from .request_signing import prepare_okta_signed_request

            def prepare():
                return prepare_okta_signed_request(
                    "POST",
                    _EVALUATE_PATH_V2,
                    payload,
                    api_key=self._api_key,
                    okta_identity=self._okta_identity,
                )

            evaluate_path = _EVALUATE_PATH_V2
        else:
            from .request_signing import prepare_signed_request

            def prepare():
                return prepare_signed_request(
                    "POST",
                    _EVALUATE_PATH,
                    payload,
                    api_key=self._api_key,
                    agent_did=self._agent_did,
                    signer=self._signer,
                )

            evaluate_path = _EVALUATE_PATH

        from openbox_core.client import status_detail
        from openbox_core.errors import GovernanceAPIError as CoreGovernanceAPIError

        # Only an OUTAGE (timeouts / network errors / 5xx that outlasted the
        # retries) follows on_api_error. A signing failure or any other
        # exception propagates: the activity fails and retries, as before.
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout, event_hooks={"response": [read_refusal]}
            ) as client:
                response = await post_with_outage_retry(
                    client,
                    f"{self._api_url}{evaluate_path}",
                    prepare,
                    self._timeout,
                    request_id=request_id,
                )
        except CoreGovernanceAPIError as e:
            return self._handle_api_error(str(e))

        refused = refusal_verdict(response)
        if refused is not None:
            return refused

        if not 200 <= response.status_code < 300:
            # 400/404/409/413/422 (and any 1xx/3xx): a request error — not retried.
            return self._handle_api_error(
                f"Governance API rejected the request: {status_detail(response)}"
            )

        verdict = verdict_from_response(response)
        logger.info(
            f"Governance response: verdict={verdict.verdict.value}, reason={verdict.reason}"
        )
        if verdict.verdict.should_stop():
            logger.info(
                f"Governance blocked: {verdict.reason} (policy: {verdict.policy_id})"
            )
        if verdict.guardrails_result:
            logger.info(
                f"Guardrails redaction: input_type={verdict.guardrails_result.input_type}"
            )
        return verdict

    async def poll_approval(
        self, workflow_id: str, run_id: str, activity_id: str
    ) -> Optional[dict]:
        """Poll the version-appropriate approval route for HITL status.

        Returns dict with verdict/action and optional fields, or None on failure.
        Sets expired=True in the dict if approval_expiration_time has passed.

        A Core refusal (401/402/403 or ``refusal: true``) returns a BLOCK
        decision in every mode — never "still pending" polled forever.
        """
        # Lazy import — avoids Temporal sandbox restrictions at module level
        import httpx

        payload = {
            "workflow_id": workflow_id,
            "run_id": run_id,
            "activity_id": activity_id,
        }

        if self._workload_client is not None:
            try:
                result = await self._workload_client.apoll_approval(
                    workflow_id, run_id, activity_id
                )
            except Exception as exc:
                from openbox_core.errors import (
                    GovernanceRefusedError as CoreRefusedError,
                )
                from openbox_core.errors import (
                    OpenBoxNetworkError as CoreOpenBoxNetworkError,
                )

                if isinstance(exc, CoreRefusedError):
                    # A refusal is never "still pending": reject the approval now.
                    return {"verdict": Verdict.BLOCK.value, "reason": exc.reason}
                if isinstance(exc, CoreOpenBoxNetworkError):
                    # No credentials to ask with: still pending, never approved.
                    logger.warning(f"Failed to poll approval status: {exc}")
                    return None
                self._handle_workload_error(exc)
                return None
            return dict(result.raw) if result is not None else None

        if self._okta_identity is not None:
            from .request_signing import prepare_okta_signed_request

            headers, body = prepare_okta_signed_request(
                "POST",
                _APPROVAL_PATH_V2,
                payload,
                api_key=self._api_key,
                okta_identity=self._okta_identity,
            )
            approval_path = _APPROVAL_PATH_V2
        else:
            from .request_signing import prepare_signed_request

            headers, body = prepare_signed_request(
                "POST",
                _APPROVAL_PATH,
                payload,
                api_key=self._api_key,
                agent_did=self._agent_did,
                signer=self._signer,
            )
            approval_path = _APPROVAL_PATH

        try:
            async with httpx.AsyncClient(
                timeout=self._timeout, event_hooks={"response": [read_refusal]}
            ) as client:
                response = await _post(
                    client,
                    f"{self._api_url}{approval_path}",
                    content=body,
                    headers=headers,
                )
        except Exception as e:
            logger.warning(f"Failed to poll approval status: {e}")
            return None

        refused = refusal_verdict(response)
        if refused is not None:
            # A refusal is never "still pending": reject the approval now.
            return {"verdict": refused.verdict.value, "reason": refused.reason}

        if response.status_code != 200:
            logger.warning(
                f"Failed to get approval status: HTTP {response.status_code}"
            )
            return None
        try:
            data = response.json()
        except Exception as e:
            logger.warning(f"Failed to poll approval status: {e}")
            return None
        logger.info(f"Approval status response: {data}")
        _check_expiration(data)
        return data

    async def close(self) -> None:
        """Close the shared base client used for v3 workload requests."""

        if self._workload_client is not None:
            await self._workload_client.aclose()

    def _handle_workload_error(
        self, exc: Exception
    ) -> Optional[GovernanceVerdictResponse]:
        """Translate base-SDK v3 errors into this package's public errors.

        Only an evaluate OUTAGE (base ``GovernanceAPIError``, raised under
        fail_closed) follows on_api_error. A failure to obtain or attach
        credentials — workload bootstrap or token exchange unreachable or
        timing out (base ``OpenBoxNetworkError``), a key or signing error —
        raises in every mode: the activity fails and retries, never allowed.
        """

        from openbox_core.errors import GovernanceAPIError as CoreGovernanceAPIError
        from openbox_core.errors import (
            GovernanceRefusedError as CoreGovernanceRefusedError,
        )
        from openbox_core.errors import OpenBoxAuthError as CoreOpenBoxAuthError
        from openbox_core.errors import OpenBoxNetworkError as CoreOpenBoxNetworkError
        from openbox_core.errors import OpenBoxSigningError as CoreOpenBoxSigningError

        from .errors import OpenBoxAuthError, OpenBoxNetworkError, OpenBoxSigningError

        if isinstance(exc, CoreGovernanceRefusedError):
            # Already logged at ERROR by the base client; blocks in every mode.
            return GovernanceVerdictResponse(verdict=Verdict.BLOCK, reason=exc.reason)
        if isinstance(exc, CoreOpenBoxSigningError):
            raise OpenBoxSigningError(
                str(exc), getattr(exc, "reason_code", None)
            ) from exc
        if isinstance(exc, CoreOpenBoxAuthError):
            raise OpenBoxAuthError(str(exc)) from exc
        if isinstance(exc, CoreOpenBoxNetworkError):
            logger.error("OpenBox credentials unavailable — action blocked: %s", exc)
            raise OpenBoxNetworkError(str(exc)) from exc
        if isinstance(exc, CoreGovernanceAPIError):
            return self._handle_api_error(str(exc))
        raise exc

    def _handle_api_error(self, error_msg: str) -> Optional[GovernanceVerdictResponse]:
        """Apply on_api_error policy. Returns None (fail_open) or HALT (fail_closed)."""
        if self._on_api_error == "fail_closed":
            logger.error(
                "OpenBox governance unavailable — action blocked (fail_closed): %s",
                error_msg,
            )
            return GovernanceVerdictResponse(verdict=Verdict.HALT, reason=error_msg)
        log_fail_open(error_msg)
        return None

    @staticmethod
    def halt_response(reason: str) -> GovernanceVerdictResponse:
        """Build a HALT verdict response."""
        return GovernanceVerdictResponse(verdict=Verdict.HALT, reason=reason)
