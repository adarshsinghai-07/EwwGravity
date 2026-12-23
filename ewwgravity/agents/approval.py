"""Explicit user approval and content-hash integrity checks for plans."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

from ewwgravity.agents.planner_models import ApprovalEvent, PlanStatus
from ewwgravity.core.workspace import PathTraversalError, resolve_workspace_path

if TYPE_CHECKING:
    from ewwgravity.agents.models import ManagedTask
    from ewwgravity.agents.planner_models import ImplementationPlan

APPROVAL_PHRASE = "start the code"


def compute_content_hash(content: str) -> str:
    """Return the SHA-256 hex digest of plan Markdown content."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def is_exact_approval_phrase(user_input: str) -> bool:
    """Return True only for the exact explicit approval phrase."""
    return user_input.strip() == APPROVAL_PHRASE


class ApprovalManager:
    """Validates plan integrity, explicit user approval, and cancellation."""

    def verify_plan_integrity(
        self,
        plan: ImplementationPlan,
    ) -> tuple[bool, str, str | None]:
        """Verify that the saved plan file exists inside workspace and matches hash."""
        if plan.plan_file_path is None:
            return False, "No plan file path is associated with this plan.", None

        try:
            resolved = resolve_workspace_path(
                plan.workspace_root, plan.plan_file_path
            )
        except PathTraversalError as exc:
            return False, str(exc), None

        candidate = Path(plan.plan_file_path)
        if candidate.is_symlink():
            return (
                False,
                "Refusing to read plan file through a symbolic link.",
                None,
            )

        if not resolved.is_file():
            return False, f"Plan file not found: {resolved}", None

        current_text = resolved.read_text(encoding="utf-8")
        current_hash = compute_content_hash(current_text)

        if plan.content_hash is None or current_hash != plan.content_hash:
            return (
                False,
                "Plan content has changed since it was last generated or reviewed.",
                current_hash,
            )

        return True, "Plan integrity verified.", current_hash

    def invalidate_if_modified(self, plan: ImplementationPlan) -> bool:
        """Invalidate an APPROVED plan if its file on disk was edited externally."""
        if plan.status != PlanStatus.APPROVED:
            return False

        is_valid, _, current_hash = self.verify_plan_integrity(plan)
        if is_valid:
            return False

        if current_hash is not None:
            plan.content_hash = current_hash
        plan.transition_to(PlanStatus.WAITING_FOR_APPROVAL)
        return True

    def process_approval(
        self,
        task: ManagedTask,
        user_input: str,
    ) -> ApprovalEvent:
        """Evaluate user input against the active plan awaiting approval."""
        plan = task.implementation_plan
        if plan is None:
            raise ValueError("No implementation plan exists for this task.")

        if plan.status == PlanStatus.APPROVED and self.invalidate_if_modified(plan):
            task.approval_event = None
            return ApprovalEvent(
                plan_id=plan.plan_id,
                task_id=task.task_id,
                approved=False,
                status=plan.status,
                content_hash=plan.content_hash or "",
                plan_file_path=plan.plan_file_path
                or (plan.workspace_root / "EWW_GRAVITY_PLAN.md"),
                message=(
                    "EWW_GRAVITY_PLAN.md was modified externally, invalidating "
                    "the previous approval. Please review the updated plan and "
                    "type 'start the code' to approve it."
                ),
            )

        if plan.status != PlanStatus.WAITING_FOR_APPROVAL:
            return ApprovalEvent(
                plan_id=plan.plan_id,
                task_id=task.task_id,
                approved=False,
                status=plan.status,
                content_hash=plan.content_hash or "",
                plan_file_path=plan.plan_file_path
                or (plan.workspace_root / "EWW_GRAVITY_PLAN.md"),
                message=(
                    f"Plan is currently in status '{plan.status.value}' and "
                    "cannot be approved."
                ),
            )

        if not is_exact_approval_phrase(user_input):
            return ApprovalEvent(
                plan_id=plan.plan_id,
                task_id=task.task_id,
                approved=False,
                status=plan.status,
                content_hash=plan.content_hash or "",
                plan_file_path=plan.plan_file_path
                or (plan.workspace_root / "EWW_GRAVITY_PLAN.md"),
                message=(
                    "Plan is still waiting for explicit approval. Ordinary "
                    "confirmations do not approve execution. Review "
                    f"{plan.plan_file_path.name if plan.plan_file_path else 'EWW_GRAVITY_PLAN.md'} "
                    "and type 'start the code' to approve, or '/cancel' to cancel."
                ),
            )

        is_valid, reason, current_hash = self.verify_plan_integrity(plan)
        if not is_valid:
            if current_hash is not None:
                plan.content_hash = current_hash
                task.approval_event = None
                msg = (
                    "EWW_GRAVITY_PLAN.md was modified externally after generation. "
                    "Previous hash invalidated. Please review the updated plan and "
                    "type 'start the code' again to approve this version."
                )
            else:
                msg = f"Cannot approve plan: {reason}"
            return ApprovalEvent(
                plan_id=plan.plan_id,
                task_id=task.task_id,
                approved=False,
                status=plan.status,
                content_hash=plan.content_hash or "",
                plan_file_path=plan.plan_file_path
                or (plan.workspace_root / "EWW_GRAVITY_PLAN.md"),
                message=msg,
            )

        plan.transition_to(PlanStatus.APPROVED)
        event = ApprovalEvent(
            plan_id=plan.plan_id,
            task_id=task.task_id,
            approved=True,
            status=plan.status,
            content_hash=current_hash or plan.content_hash or "",
            plan_file_path=plan.plan_file_path
            or (plan.workspace_root / "EWW_GRAVITY_PLAN.md"),
            message=(
                f"Plan {plan.plan_id} is now APPROVED (hash: {(current_hash or '')[:12]}). "
                "Implementation is ready for Phase 9 and will not execute automatically in Phase 8."
            ),
        )
        task.approval_event = event
        return event

    def cancel_plan(self, task: ManagedTask) -> PlanStatus:
        """Cancel a pending plan while preserving EWW_GRAVITY_PLAN.md on disk."""
        plan = task.implementation_plan
        if plan is None:
            raise ValueError("No implementation plan exists to cancel.")

        if plan.status in {
            PlanStatus.GENERATING,
            PlanStatus.VALIDATING,
            PlanStatus.READY_FOR_REVIEW,
            PlanStatus.WAITING_FOR_APPROVAL,
        }:
            plan.transition_to(PlanStatus.CANCELLED)
        return plan.status
