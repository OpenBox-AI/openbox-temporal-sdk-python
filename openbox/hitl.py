"""OpenBox Temporal SDK — Human-in-the-Loop (HITL) approval handling.

NOT sandbox-safe — uses temporalio.exceptions. Do NOT import from
workflow_interceptor.py or other workflow-context code.

Temporal HITL uses the retry-based pattern:
  1. First attempt: set buffer.pending_approval=True, raise retryable ApprovalPending
  2. On retry: poll approval status, handle terminal verdict (expired/approved/rejected)
     or raise retryable ApprovalPending again to keep waiting.

handle_approval_response() takes the raw dict from GovernanceClient.poll_approval().
"""

from __future__ import annotations

import logging
from typing import NoReturn, Optional

logger = logging.getLogger(__name__)


def should_skip_hitl(
    activity_type: str,
    *,
    hitl_enabled: bool,
    skip_types: set,
) -> bool:
    """Return True if HITL should not apply to this activity.

    Args:
        activity_type: The Temporal activity type name.
        hitl_enabled: Whether HITL is globally enabled in GovernanceConfig.
        skip_types: Activity types exempt from HITL (e.g. to avoid loops).

    Returns:
        True when HITL should be skipped (not enabled or explicitly excluded).
    """
    return not hitl_enabled or activity_type in skip_types


def handle_approval_response(
    response: Optional[dict],
    activity_type: str,
    workflow_id: str,
    run_id: str,
    activity_id: str,
) -> bool:
    """Process an approval poll response dict from GovernanceClient.poll_approval().

    Raises the same ApplicationError types as the original inline activity_interceptor
    code so that existing Temporal retry policies and test assertions work unchanged.

    Args:
        response: Dict from poll_approval() or None if the API call failed.
        activity_type: Activity type name (for error messages).
        workflow_id: Workflow ID (for error messages).
        run_id: Workflow run ID (for error messages).
        activity_id: Activity ID (for error messages).

    Returns:
        True if the approval was granted (Verdict.ALLOW).

    Raises:
        ApplicationError(type="ApprovalPending", non_retryable=False):
            Response is None (poll failed) or verdict is still pending.
        ApplicationError(type="ApprovalExpired", non_retryable=True):
            Approval window has expired and the decision is not an allow (an
            allow that arrives after the window is still approved).
        ApplicationError(type="GovernancePatch", non_retryable=True):
            A non-expired exact BLOCK verdict carries a valid patch — the
            workflow interceptor catches this and restarts with the
            replacement input instead of rejecting the approval outright.
        ApplicationError(type="ApprovalRejected", non_retryable=True):
            A human explicitly rejected the request (BLOCK/HALT verdict).
    """
    if response is None:
        raise_approval_pending("Failed to check approval status, retrying...")

    from openbox_core.contracts.results import ApprovalResult

    approval = ApprovalResult.from_dict(response)

    # An allow wins over expiry: the approver decided in time, and the clock
    # check (``check_expiration``) only means the poll came late.
    if approval.allow_shaped:
        return True

    if response.get("expired"):
        from temporalio.exceptions import ApplicationError

        raise ApplicationError(
            f"Approval expired for activity {activity_type} "
            f"(workflow_id={workflow_id}, run_id={run_id}, activity_id={activity_id})",
            type="ApprovalExpired",
            non_retryable=True,
        )

    # A non-expired exact BLOCK with a valid patch requests a workflow
    # restart instead of a plain rejection — checked before the stop
    # branch below so a patch request is never first turned into
    # ApprovalRejected. Expiry above still takes precedence. Approvals gate a
    # specific activity, so ActivityStarted is the origin tag (metadata only).
    from .patch import patch_request

    req = patch_request(approval, event_type="ActivityStarted")
    if req is not None:
        from temporalio.exceptions import ApplicationError

        from .errors import GOVERNANCE_PATCH_ERROR_TYPE

        raise ApplicationError(
            "Governance requested workflow restart",
            req.to_dict(),
            type=GOVERNANCE_PATCH_ERROR_TYPE,
            non_retryable=True,
        )

    verdict = approval.verdict

    if verdict is None:
        raise_approval_pending(f"Awaiting approval for activity {activity_type}")

    if verdict.should_stop():
        reason = response.get("reason", "Activity rejected")
        from temporalio.exceptions import ApplicationError

        raise ApplicationError(
            f"Activity rejected: {reason}",
            type="ApprovalRejected",
            non_retryable=True,
        )

    raise_approval_pending(f"Awaiting approval for activity {activity_type}")


def raise_approval_pending(reason: str) -> NoReturn:
    """Raise a retryable Temporal ApplicationError for the HITL retry loop.

    Temporal will retry the activity according to its retry policy, and the
    interceptor will poll again on the next attempt.

    Args:
        reason: Human-readable reason shown in Temporal UI / logs.
    """
    from temporalio.exceptions import ApplicationError

    raise ApplicationError(reason, type="ApprovalPending", non_retryable=False)
