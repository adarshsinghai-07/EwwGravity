"""Structured Pydantic models for Phase 15 Investigation Planner & Code Flow Engine."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class InvestigationType(StrEnum):
    """Supported repository investigation strategies."""

    PROJECT_OVERVIEW = "PROJECT_OVERVIEW"
    API_ANALYSIS = "API_ANALYSIS"
    FUNCTION_CALL_ANALYSIS = "FUNCTION_CALL_ANALYSIS"
    EXECUTION_FLOW_ANALYSIS = "EXECUTION_FLOW_ANALYSIS"


class InvestigationStatus(StrEnum):
    """Lifecycle status of an investigation or individual plan step."""

    PLANNED = "planned"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    PARTIAL = "partial"
    BLOCKED = "blocked"
    NEEDS_CLARIFICATION = "needs_clarification"
    FAILED = "failed"


class EvidenceType(StrEnum):
    """Categorization of verified repository evidence."""

    DEFINITION = "DEFINITION"
    CALL_SITE = "CALL_SITE"
    IMPORT = "IMPORT"
    ROUTE = "ROUTE"
    MIDDLEWARE = "MIDDLEWARE"
    SERVICE_CALL = "SERVICE_CALL"
    DATABASE_OPERATION = "DATABASE_OPERATION"
    CONDITION = "CONDITION"
    RESPONSE = "RESPONSE"
    ERROR_HANDLER = "ERROR_HANDLER"
    TEST = "TEST"
    CONFIGURATION = "CONFIGURATION"


class InvestigationOperation(StrEnum):
    """Application-controlled investigation operations executed by Python."""

    INSPECT_PROJECT_STRUCTURE = "inspect_project_structure"
    INSPECT_CONFIG_MANIFESTS = "inspect_config_manifests"
    FIND_ENTRY_POINTS = "find_entry_points"
    RESOLVE_TARGET_FILE = "resolve_target_file"
    SEARCH_ROUTES = "search_routes"
    FIND_SYMBOL_DEFINITION = "find_symbol_definition"
    FIND_SYMBOL_CALLERS = "find_symbol_callers"
    TRACE_IMPORTS_AND_DEPS = "trace_imports_and_deps"
    TRACE_SERVICE_AND_DB = "trace_service_and_db"
    FIND_MIDDLEWARE_AND_AUTH = "find_middleware_and_auth"
    FIND_RESPONSE_AND_ERRORS = "find_response_and_errors"
    FIND_RELATED_TESTS = "find_related_tests"
    RETRIEVE_CODE_CONTEXT = "retrieve_code_context"


class InvestigationTarget(BaseModel):
    """Normalized subject and parameters for an investigation plan."""

    workspace_root: str
    query: str
    file_path: str | None = None
    symbol_name: str | None = None
    api_topic: str | None = None
    http_method: str | None = None
    keywords: list[str] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    """Source-grounded evidence item collected and verified against disk."""

    evidence_id: str
    relative_path: str
    start_line: int
    end_line: int
    symbol_name: str | None = None
    evidence_type: EvidenceType
    excerpt: str
    reason: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    verified: bool = False
    verification_status: Literal[
        "confirmed", "inferred", "unverified", "invalid"
    ] = "unverified"


class CodeRelationship(BaseModel):
    """Directed relationship between symbols, routes, services, or DB layers."""

    source_file: str
    source_symbol: str
    target_file: str | None = None
    target_symbol: str
    relationship_type: Literal[
        "calls",
        "imports",
        "inherits",
        "routes_to",
        "delegates_to_service",
        "queries_db",
        "middleware_wraps",
        "tests",
    ]
    start_line: int
    end_line: int
    conditional: bool = False
    condition_summary: str | None = None
    confirmed: bool = True


class RouteMatch(BaseModel):
    """API route/endpoint discovery record."""

    relative_path: str
    start_line: int
    end_line: int
    http_method: str
    endpoint_path: str
    handler_name: str | None = None
    middleware_or_deps: list[str] = Field(default_factory=list)
    framework_hint: str = "generic"


class InvestigationStep(BaseModel):
    """Single bounded step inside an InvestigationPlan."""

    step_number: int
    objective: str
    required_information: str
    relevant_files: list[str] = Field(default_factory=list)
    relevant_symbols: list[str] = Field(default_factory=list)
    operation: InvestigationOperation
    expected_evidence: str
    status: InvestigationStatus = InvestigationStatus.PLANNED
    notes: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class InvestigationFinding(BaseModel):
    """Synthesized verified finding derived from collected evidence."""

    finding_id: str
    title: str
    summary: str
    confirmed: bool = True
    limitations: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    relationships: list[CodeRelationship] = Field(default_factory=list)


class InvestigationPlan(BaseModel):
    """Structured plan created by InvestigationPlanner before repository execution."""

    plan_id: str
    investigation_type: InvestigationType
    target: InvestigationTarget
    steps: list[InvestigationStep] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
    clarification_prompt: str | None = None
    max_files_to_scan: int = 120
    max_steps: int = 15


class InvestigationResult(BaseModel):
    """Structured verified outcome of an investigation run."""

    plan: InvestigationPlan
    status: InvestigationStatus
    evidence: list[EvidenceItem] = Field(default_factory=list)
    relationships: list[CodeRelationship] = Field(default_factory=list)
    routes: list[RouteMatch] = Field(default_factory=list)
    findings: list[InvestigationFinding] = Field(default_factory=list)
    unsuccessful_searches: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    progress_events: list[str] = Field(default_factory=list)
    assembled_context_block: str = ""
