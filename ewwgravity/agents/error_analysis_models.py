"""Structured Pydantic models for Error Analysis and Phase 11 Debugger handoff."""

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from ewwgravity.agents.implementation_models import ImplementationReport
from ewwgravity.agents.planner_models import ImplementationPlan
from ewwgravity.agents.testing_models import (
    AcceptanceCheckResult,
    OverallTestStatus,
    TestFailure,
    TestingReport,
    TestSummary,
)


class ErrorCategory(StrEnum):
    """Standard failure categories assigned by ErrorAnalysisAgent."""

    SYNTAX = "syntax_error"
    RUNTIME = "runtime_error"
    IMPORT = "import_error"
    DEPENDENCY = "dependency_error"
    CONFIGURATION = "configuration_error"
    LOGIC = "logic_error"
    INTEGRATION = "integration_error"
    ASSERTION = "test_assertion_failure"
    TYPE = "type_error"
    PERMISSION = "permission_error"
    FILESYSTEM = "filesystem_error"
    ENVIRONMENT = "environment_error"
    UNKNOWN = "unknown_error"


class ErrorSeverity(StrEnum):
    """Severity of an analyzed failure."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ConfidenceLevel(StrEnum):
    """Confidence in an identified root cause."""

    CONFIRMED = "confirmed"
    SUSPECTED = "suspected"
    UNKNOWN = "unknown"


class AnalyzedError(BaseModel):
    """Detailed classification and root cause for one failure."""

    error_id: str = Field(default_factory=lambda: f"err-{uuid4().hex[:8]}")
    category: ErrorCategory
    severity: ErrorSeverity
    description: str
    file_path: str | None = None
    line_number: int | None = None
    associated_test: str | None = None
    root_cause: str
    confidence: ConfidenceLevel
    suggested_resolution: str
    related_step: int | None = None


class SuggestedFix(BaseModel):
    """Actionable fix recommendation without modifying source files."""

    description: str
    relevant_files: list[str] = Field(default_factory=list)
    expected_outcome: str
    risks: str = ""


class ErrorAnalysisReport(BaseModel):
    """Structured Phase 10 root-cause analysis report."""

    task_id: str
    plan_id: str
    overall_recommendation: OverallTestStatus
    testing_overview: TestSummary
    failed_tests: list[TestFailure] = Field(default_factory=list)
    errors: list[AnalyzedError] = Field(default_factory=list)
    confirmed_root_causes: list[str] = Field(default_factory=list)
    suspected_causes: list[str] = Field(default_factory=list)
    supporting_evidence: list[str] = Field(default_factory=list)
    affected_components: list[str] = Field(default_factory=list)
    impact_summary: str = ""
    suggested_fixes: list[SuggestedFix] = Field(default_factory=list)
    acceptance_status: list[AcceptanceCheckResult] = Field(default_factory=list)
    ai_analysis_used: bool = False
    notes: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class DebuggerHandoff(BaseModel):
    """Structured handoff package prepared for the Phase 11 Debugger Agent."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    task_id: str
    plan_id: str
    original_instruction: str
    workspace_root: Path
    approved_plan: ImplementationPlan
    implementation_report: ImplementationReport
    testing_report: TestingReport
    failed_tests: list[TestFailure] = Field(default_factory=list)
    error_analysis_report: ErrorAnalysisReport
    relevant_source_files: list[str] = Field(default_factory=list)
    suggested_fixes: list[SuggestedFix] = Field(default_factory=list)
    outstanding_acceptance_criteria: list[AcceptanceCheckResult] = Field(
        default_factory=list
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
