"""Structured Pydantic models for the Phase 10 Testing Agent."""

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class TestCategory(StrEnum):
    """Supported testing categories executed or evaluated by TestingAgent."""

    UNIT = "unit"
    INTEGRATION = "integration"
    REGRESSION = "regression"
    FUNCTIONAL = "functional"
    ACCEPTANCE = "acceptance"
    STATIC = "static_validation"


class OverallTestStatus(StrEnum):
    """Overall verification recommendation after testing completes."""

    PASSED = "PASSED"
    PASSED_WITH_WARNINGS = "PASSED_WITH_WARNINGS"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"
    INCOMPLETE = "INCOMPLETE"


class TestExecutionRequest(BaseModel):
    """Controlled request describing a single safe test/validation command."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    test_id: str = Field(default_factory=lambda: f"tst-{uuid4().hex[:8]}")
    name: str
    category: TestCategory
    executable: str
    args: list[str] = Field(default_factory=list)
    working_dir: Path
    timeout_seconds: float = Field(default=60.0, gt=0.0, le=300.0)
    related_step: int | None = None
    associated_files: list[str] = Field(default_factory=list)
    requires_confirmation: bool = False
    confirmation_reason: str | None = None


class TestExecutionResult(BaseModel):
    """Captured result from executing one controlled test/validation request."""

    test_id: str
    name: str
    category: TestCategory
    command_display: str
    status: Literal[
        "passed",
        "failed",
        "skipped",
        "error",
        "timed_out",
        "confirmation_required",
    ]
    exit_code: int | None = None
    duration_seconds: float = 0.0
    stdout: str = ""
    stderr: str = ""
    output_truncated: bool = False
    related_step: int | None = None
    associated_files: list[str] = Field(default_factory=list)
    error: str | None = None


class TestCaseResult(BaseModel):
    """Result for an individual test case parsed from runner output."""

    name: str
    status: Literal["passed", "failed", "skipped", "error"]
    file_path: str | None = None
    message: str | None = None


class TestFailure(BaseModel):
    """Structured details of a failed test case or validation check."""

    test_name: str
    category: TestCategory
    error_message: str
    stack_trace: str = ""
    related_files: list[str] = Field(default_factory=list)
    exit_code: int | None = None
    related_step: int | None = None


class TestSuiteResult(BaseModel):
    """Aggregated suite result for a single test runner invocation."""

    framework: str
    command: str
    exit_code: int | None = None
    duration_seconds: float = 0.0
    passed_count: int = 0
    failed_count: int = 0
    skipped_count: int = 0
    cases: list[TestCaseResult] = Field(default_factory=list)


class AcceptanceCheckResult(BaseModel):
    """Verification status of one acceptance criterion from the approved plan."""

    criterion: str
    status: Literal["satisfied", "unsatisfied", "unverified"]
    evidence: str


class TestSummary(BaseModel):
    """Aggregate pass/fail/skip counts across executed tests."""

    total_executed: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    not_executed: int = 0


class TestingReport(BaseModel):
    """Complete Phase 10 structured report returned by TestingAgent."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    task_id: str
    plan_id: str
    workspace_root: Path
    framework: str
    overall_status: OverallTestStatus
    summary: TestSummary = Field(default_factory=TestSummary)
    executions: list[TestExecutionResult] = Field(default_factory=list)
    suite_results: list[TestSuiteResult] = Field(default_factory=list)
    failures: list[TestFailure] = Field(default_factory=list)
    missing_coverage_notes: list[str] = Field(default_factory=list)
    acceptance_checks: list[AcceptanceCheckResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    confirmation_required_commands: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
