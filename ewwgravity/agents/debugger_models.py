"""Structured Pydantic models for the Phase 11 Debugger Agent."""

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ewwgravity.agents.error_analysis_models import DebuggerHandoff
from ewwgravity.agents.implementation_models import FileOperationResult
from ewwgravity.agents.testing_models import TestingReport

MAX_DEBUG_ATTEMPTS = 3


class DebuggingStatus(StrEnum):
    """Lifecycle states for debugging attempts and overall debug outcome."""

    PENDING = "PENDING"
    ANALYZING = "ANALYZING"
    FIX_PROPOSED = "FIX_PROPOSED"
    FIX_VALIDATED = "FIX_VALIDATED"
    FIX_APPLIED = "FIX_APPLIED"
    VERIFYING = "VERIFYING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"
    RETRY_LIMIT_REACHED = "RETRY_LIMIT_REACHED"


class DebuggingFix(BaseModel):
    """Single targeted file correction proposed by the Debugger Agent."""

    relative_path: str
    operation_type: Literal["modify", "create"] = "modify"
    content: str
    expected_original_hash: str | None = None
    rationale: str = ""


class DebuggingAttempt(BaseModel):
    """Recorded details for a single debugging attempt."""

    attempt_number: int = Field(ge=1)
    error_ids: list[str] = Field(default_factory=list)
    root_cause: str
    proposed_fixes: list[DebuggingFix] = Field(default_factory=list)
    files_modified: list[str] = Field(default_factory=list)
    file_results: list[FileOperationResult] = Field(default_factory=list)
    retest_report: TestingReport | None = None
    regression_detected: bool = False
    status: DebuggingStatus = DebuggingStatus.PENDING
    failure_reason: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class DebuggingRequest(BaseModel):
    """Structured input dispatched from ManagerAgent to DebuggerAgent."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    task_id: str
    plan_id: str
    attempt_number: int = Field(ge=1, le=MAX_DEBUG_ATTEMPTS)
    workspace_root: Path
    handoff: DebuggerHandoff
    previous_attempts: list[DebuggingAttempt] = Field(default_factory=list)


class DebuggingHistory(BaseModel):
    """Persistent retry counter and attempt log stored on ManagedTask."""

    max_attempts: int = MAX_DEBUG_ATTEMPTS
    applied_attempts: int = 0
    attempts: list[DebuggingAttempt] = Field(default_factory=list)


class DebuggingResult(BaseModel):
    """Final structured debugging outcome returned to ManagerAgent."""

    task_id: str
    plan_id: str
    status: DebuggingStatus
    applied_attempts: int = 0
    max_attempts: int = MAX_DEBUG_ATTEMPTS
    latest_attempt: DebuggingAttempt | None = None
    final_testing_report: TestingReport | None = None
    unresolved_issues: list[str] = Field(default_factory=list)
    summary_message: str


class DebuggingSummary(BaseModel):
    """Concise TUI-friendly summary of debugging outcomes."""

    task_id: str
    status: DebuggingStatus
    applied_attempts: int
    max_attempts: int
    files_modified: list[str] = Field(default_factory=list)
    regression_detected: bool = False
    unresolved_issues: list[str] = Field(default_factory=list)
    next_action_prompt: str = ""
