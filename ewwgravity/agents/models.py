"""Structured Pydantic models, specialist registry, and task lifecycle."""

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from ewwgravity.agents.debugger_models import (
    DebuggingHistory,
    DebuggingResult,
)
from ewwgravity.agents.error_analysis_models import (
    DebuggerHandoff,
    ErrorAnalysisReport,
)
from ewwgravity.agents.explorer_models import ProjectAnalysisReport
from ewwgravity.agents.implementation_models import ImplementationReport
from ewwgravity.agents.planner_models import ApprovalEvent, ImplementationPlan
from ewwgravity.agents.testing_models import TestingReport


class TaskCategory(StrEnum):
    """Supported task categories classified by the Manager Agent."""

    NEW_FEATURE = "new_feature_development"
    BUG_FIX = "bug_fixing"
    REFACTORING = "code_refactoring"
    MODIFICATION = "existing_functionality_modification"
    CONFIGURATION = "project_configuration"
    TESTING = "testing_related_tasks"
    DOCUMENTATION = "documentation"
    ANALYSIS = "project_analysis"
    OTHER = "other"


class TaskPriority(StrEnum):
    """Priority levels assigned to analyzed coding tasks."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TaskState(StrEnum):
    """Controlled lifecycle states for a managed task."""

    RECEIVED = "RECEIVED"
    ANALYZING = "ANALYZING"
    UNDERSTOOD = "UNDERSTOOD"
    DECOMPOSED = "DECOMPOSED"
    WAITING_FOR_SPECIALISTS = "WAITING_FOR_SPECIALISTS"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class FinalReviewStatus(StrEnum):
    """Final task status determined by ManagerAgent final review."""

    SUCCESS = "SUCCESS"
    SUCCESS_WITH_WARNINGS = "SUCCESS_WITH_WARNINGS"
    PARTIALLY_COMPLETED = "PARTIALLY_COMPLETED"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"
    CANCELLED = "CANCELLED"


class FinalTaskReport(BaseModel):
    """Comprehensive Phase 12 final review report for a ManagedTask."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    task_id: str
    original_request: str
    workspace_root: Path
    status: FinalReviewStatus
    plan_followed: bool = False
    steps_completed: int = 0
    steps_total: int = 0
    files_created: list[str] = Field(default_factory=list)
    files_modified: list[str] = Field(default_factory=list)
    unapproved_files_modified: list[str] = Field(default_factory=list)
    tests_executed: int = 0
    tests_passed: int = 0
    tests_failed: int = 0
    tests_skipped: int = 0
    acceptance_satisfied: int = 0
    acceptance_total: int = 0
    debugging_attempts_used: int = 0
    retry_limit_respected: bool = True
    unresolved_issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    plan_cleanup_eligible: bool = False
    plan_cleaned_up: bool = False
    summary: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


VALID_TASK_TRANSITIONS: dict[TaskState, frozenset[TaskState]] = {
    TaskState.RECEIVED: frozenset(
        {TaskState.ANALYZING, TaskState.FAILED, TaskState.CANCELLED}
    ),
    TaskState.ANALYZING: frozenset(
        {TaskState.UNDERSTOOD, TaskState.FAILED, TaskState.CANCELLED}
    ),
    TaskState.UNDERSTOOD: frozenset(
        {
            TaskState.DECOMPOSED,
            TaskState.WAITING_FOR_SPECIALISTS,
            TaskState.FAILED,
            TaskState.CANCELLED,
        }
    ),
    TaskState.DECOMPOSED: frozenset(
        {
            TaskState.WAITING_FOR_SPECIALISTS,
            TaskState.FAILED,
            TaskState.CANCELLED,
        }
    ),
    TaskState.WAITING_FOR_SPECIALISTS: frozenset(
        {TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELLED}
    ),
    TaskState.COMPLETED: frozenset(),
    TaskState.FAILED: frozenset(),
    TaskState.CANCELLED: frozenset(),
}


class InvalidTaskTransitionError(ValueError):
    """Raised when an invalid task-state transition is attempted."""


class SpecialistRole(StrEnum):
    """Planned specialist agent roles coordinated by the Manager Agent."""

    EXPLORER = "explorer_agent"
    PLANNER = "planner_agent"
    FILE_MANAGER = "file_manager_agent"
    DEVELOPER = "developer_agent"
    TESTING = "testing_agent"
    ERROR_ANALYSIS = "error_analysis_agent"
    DEBUGGER = "debugger_agent"


class SpecialistDescriptor(BaseModel):
    """Registry entry describing a future specialist agent responsibility."""

    role: SpecialistRole
    display_name: str
    responsibility: str
    available: bool = False
    status: str = "pending_implementation"


SPECIALIST_REGISTRY: dict[SpecialistRole, SpecialistDescriptor] = {
    SpecialistRole.EXPLORER: SpecialistDescriptor(
        role=SpecialistRole.EXPLORER,
        display_name="Explorer Agent",
        responsibility="Understands the project structure and existing code.",
        available=True,
        status="available",
    ),
    SpecialistRole.PLANNER: SpecialistDescriptor(
        role=SpecialistRole.PLANNER,
        display_name="Planner Agent",
        responsibility="Creates step-by-step implementation plans.",
        available=True,
        status="available",
    ),
    SpecialistRole.FILE_MANAGER: SpecialistDescriptor(
        role=SpecialistRole.FILE_MANAGER,
        display_name="File Manager Agent",
        responsibility="Manages safe file and folder creation inside workspace.",
        available=True,
        status="available",
    ),
    SpecialistRole.DEVELOPER: SpecialistDescriptor(
        role=SpecialistRole.DEVELOPER,
        display_name="Developer Agent",
        responsibility="Implements code changes according to the approved plan.",
        available=True,
        status="available",
    ),
    SpecialistRole.TESTING: SpecialistDescriptor(
        role=SpecialistRole.TESTING,
        display_name="Testing Agent",
        responsibility="Runs tests and validates functionality.",
        available=True,
        status="available",
    ),
    SpecialistRole.ERROR_ANALYSIS: SpecialistDescriptor(
        role=SpecialistRole.ERROR_ANALYSIS,
        display_name="Error Analysis Agent",
        responsibility="Analyzes test or runtime failures and root causes.",
        available=True,
        status="available",
    ),
    SpecialistRole.DEBUGGER: SpecialistDescriptor(
        role=SpecialistRole.DEBUGGER,
        display_name="Debugger Agent",
        responsibility="Fixes identified bugs and regressions.",
        available=True,
        status="available",
    ),
}


class SubtaskItem(BaseModel):
    """Single logical subtask produced by task decomposition."""

    step: int = Field(ge=1)
    title: str
    description: str = ""
    depends_on: list[int] = Field(default_factory=list)
    specialist: SpecialistRole = SpecialistRole.EXPLORER


class ManagedTask(BaseModel):
    """Validated structured representation of a Manager Agent task."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    task_id: str = Field(default_factory=lambda: f"task-{uuid4().hex[:8]}")
    instruction: str
    workspace_root: Path
    title: str = "Pending task analysis"
    category: TaskCategory = TaskCategory.OTHER
    description: str = ""
    objectives: list[str] = Field(default_factory=list)
    subtasks: list[SubtaskItem] = Field(default_factory=list)
    required_specialists: list[SpecialistRole] = Field(default_factory=list)
    priority: TaskPriority = TaskPriority.MEDIUM
    dependencies: list[str] = Field(default_factory=list)
    status: TaskState = TaskState.RECEIVED
    workflow_stage: str = "received"
    active_agent: str = "manager_agent"
    exploration_report: ProjectAnalysisReport | None = None
    implementation_plan: ImplementationPlan | None = None
    approval_event: ApprovalEvent | None = None
    implementation_report: ImplementationReport | None = None
    testing_report: TestingReport | None = None
    error_analysis_report: ErrorAnalysisReport | None = None
    debugger_handoff: DebuggerHandoff | None = None
    debugging_history: DebuggingHistory = Field(default_factory=DebuggingHistory)
    debugging_result: DebuggingResult | None = None
    final_report: FinalTaskReport | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def transition_to(self, next_state: TaskState) -> None:
        """Transition task state only along allowed lifecycle edges."""
        allowed = VALID_TASK_TRANSITIONS.get(self.status, frozenset())
        if next_state not in allowed:
            raise InvalidTaskTransitionError(
                f"Invalid task state transition from {self.status.value} "
                f"to {next_state.value}."
            )
        self.status = next_state
