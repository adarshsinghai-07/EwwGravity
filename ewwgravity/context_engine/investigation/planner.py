"""Investigation Planner selecting strategy and structured steps from user questions."""

from __future__ import annotations

import re
from uuid import uuid4

from ewwgravity.context_engine.intent.entity_extractor import EntityExtractor
from ewwgravity.context_engine.investigation.models import (
    InvestigationOperation,
    InvestigationPlan,
    InvestigationStep,
    InvestigationTarget,
    InvestigationType,
)
from ewwgravity.context_engine.models import DetectedIntent, IntentType

_FLOW_PHRASES = (
    "flow of",
    "execution flow",
    "request flow",
    "step by step",
    "step-by-step",
    "trace the flow",
    "trace how",
    "end to end",
    "end-to-end",
    "walk through the flow",
    "lifecycle of",
    "starting to end",
    "start to end",
    "start to finish",
    "beginning to end",
    "from start to",
    "complete flow",
    "full flow",
    "entire flow",
)

_CALLER_PATTERNS = [
    re.compile(
        r"\bwhen\s+is\s+(?:the\s+)?`?([A-Za-z_][A-Za-z0-9_]*)`?(?:\s+function|\s+method)?\s+(?:called|invoked|executed|triggered|run)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:who|where|what)\s+(?:calls|invokes|triggers|uses)\s+(?:the\s+)?`?([A-Za-z_][A-Za-z0-9_]*)`?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bcallers?\s+of\s+(?:the\s+)?`?([A-Za-z_][A-Za-z0-9_]*)`?",
        re.IGNORECASE,
    ),
]

_API_PHRASES = (
    " api",
    "api ",
    "endpoint",
    "route",
    "rest ",
    "http ",
    "webhook",
)

_HTTP_METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE")

_TOPIC_STOP_WORDS = frozenset(
    {
        "how",
        "does",
        "do",
        "will",
        "would",
        "can",
        "should",
        "get",
        "gets",
        "being",
        "been",
        "the",
        "work",
        "works",
        "working",
        "api",
        "endpoint",
        "route",
        "give",
        "me",
        "flow",
        "of",
        "explain",
        "trace",
        "when",
        "is",
        "are",
        "called",
        "function",
        "method",
        "this",
        "project",
        "about",
        "in",
        "from",
        "to",
        "starting",
        "start",
        "beginning",
        "end",
        "finish",
        "for",
        "an",
        "a",
    }
)


class InvestigationPlanner:
    """Produces evidence-driven InvestigationPlans without assuming unverified code exists."""

    def __init__(self, entity_extractor: EntityExtractor | None = None) -> None:
        self.entity_extractor = entity_extractor or EntityExtractor()

    def classify_investigation(
        self, query: str, intent: DetectedIntent
    ) -> InvestigationType | None:
        """Select one of the 4 Phase 15 investigation types, or None if not needed."""
        if intent.requires_complete_source or intent.intent == IntentType.SHOW_COMPLETE_FILE:
            return None

        raw = query.strip()
        lowered = f" {raw.lower()} "

        # 1. Explicit caller / invocation analysis ("When is the create_order function called?")
        if self._extract_caller_symbol(raw, intent) is not None:
            return InvestigationType.FUNCTION_CALL_ANALYSIS

        # 2. Sequential end-to-end execution flow ("Give me the flow of the admin order API.")
        if any(phrase in lowered for phrase in _FLOW_PHRASES):
            return InvestigationType.EXECUTION_FLOW_ANALYSIS

        # 3. API / Endpoint / Route analysis ("How does the refund API work?")
        if any(phrase in lowered for phrase in _API_PHRASES):
            return InvestigationType.API_ANALYSIS

        # 4. Whole-project architecture overview ("Explain me about this project.")
        if intent.intent == IntentType.SUMMARIZE_PROJECT:
            return InvestigationType.PROJECT_OVERVIEW

        return None

    def create_plan(
        self,
        *,
        query: str,
        intent: DetectedIntent,
        workspace_root: str,
        investigation_type: InvestigationType | None = None,
        previous_file: str | None = None,
    ) -> InvestigationPlan:
        """Build a structured, multi-step InvestigationPlan for the request."""
        chosen_type = investigation_type or self.classify_investigation(query, intent)
        if chosen_type is None:
            chosen_type = InvestigationType.PROJECT_OVERVIEW

        target_symbol = (
            self._extract_caller_symbol(query, intent) or intent.symbol_name
        )
        api_topic = self._extract_api_topic(query, intent)
        http_method = self._extract_http_method(query)
        target_file = intent.relative_path or intent.filename or previous_file

        keywords = list(intent.search_terms)
        if api_topic:
            for part in api_topic.split():
                if part.lower() not in {k.lower() for k in keywords}:
                    keywords.append(part)
        if target_symbol and target_symbol not in keywords:
            keywords.insert(0, target_symbol)

        target = InvestigationTarget(
            workspace_root=workspace_root,
            query=query.strip(),
            file_path=target_file,
            symbol_name=target_symbol,
            api_topic=api_topic,
            http_method=http_method,
            keywords=keywords[:12],
        )

        uncertainties: list[str] = []
        needs_clarification = False
        clarification_prompt: str | None = None

        if chosen_type == InvestigationType.FUNCTION_CALL_ANALYSIS and not target.symbol_name:
            uncertainties.append("No target function or method name could be identified.")
            needs_clarification = True
            clarification_prompt = (
                "Which function or method name should I trace callers for?"
            )
        elif (
            chosen_type in {InvestigationType.API_ANALYSIS, InvestigationType.EXECUTION_FLOW_ANALYSIS}
            and not target.api_topic
            and not target.symbol_name
            and not target.file_path
            and not target.keywords
        ):
            uncertainties.append("No API endpoint, route, or feature topic was specified.")
            needs_clarification = True
            clarification_prompt = (
                "Which API endpoint, route, or execution flow would you like me to trace?"
            )

        steps = self._build_steps(chosen_type, target)
        return InvestigationPlan(
            plan_id=f"inv-{uuid4().hex[:8]}",
            investigation_type=chosen_type,
            target=target,
            steps=steps,
            uncertainties=uncertainties,
            needs_clarification=needs_clarification,
            clarification_prompt=clarification_prompt,
        )

    @staticmethod
    def _build_steps(
        inv_type: InvestigationType, target: InvestigationTarget
    ) -> list[InvestigationStep]:
        if inv_type == InvestigationType.PROJECT_OVERVIEW:
            return [
                InvestigationStep(
                    step_number=1,
                    objective="Inspect project directory layout and languages",
                    required_information="Directory hierarchy and language distribution",
                    operation=InvestigationOperation.INSPECT_PROJECT_STRUCTURE,
                    expected_evidence="Confirmed directory tree and language counts",
                ),
                InvestigationStep(
                    step_number=2,
                    objective="Inspect safe configuration manifests and dependencies",
                    required_information="Frameworks, dependencies, build/test tools",
                    operation=InvestigationOperation.INSPECT_CONFIG_MANIFESTS,
                    expected_evidence="Declared packages and framework evidence",
                ),
                InvestigationStep(
                    step_number=3,
                    objective="Locate application entry points and core modules",
                    required_information="Main startup files and primary module roles",
                    operation=InvestigationOperation.FIND_ENTRY_POINTS,
                    expected_evidence="Entry point definitions and source excerpts",
                ),
                InvestigationStep(
                    step_number=4,
                    objective="Trace cross-module imports and relationships",
                    required_information="How primary components interact",
                    operation=InvestigationOperation.TRACE_IMPORTS_AND_DEPS,
                    expected_evidence="Verified import and call relationships",
                ),
                InvestigationStep(
                    step_number=5,
                    objective="Retrieve supporting source excerpts for architecture summary",
                    required_information="Representative source code chunks",
                    operation=InvestigationOperation.RETRIEVE_CODE_CONTEXT,
                    expected_evidence="Line-numbered excerpts from core modules",
                ),
            ]

        if inv_type == InvestigationType.API_ANALYSIS:
            return [
                InvestigationStep(
                    step_number=1,
                    objective="Search for matching API route definitions",
                    required_information="HTTP method, endpoint path, and route decorators",
                    relevant_symbols=[target.api_topic] if target.api_topic else [],
                    operation=InvestigationOperation.SEARCH_ROUTES,
                    expected_evidence="Route definitions matching API topic",
                ),
                InvestigationStep(
                    step_number=2,
                    objective="Identify validation, middleware, and auth checks",
                    required_information="Middleware dependencies and request validation",
                    operation=InvestigationOperation.FIND_MIDDLEWARE_AND_AUTH,
                    expected_evidence="Auth/validation hooks on matched endpoints",
                ),
                InvestigationStep(
                    step_number=3,
                    objective="Trace handler to service and database/repository calls",
                    required_information="Controller, service-layer, and DB operations",
                    operation=InvestigationOperation.TRACE_SERVICE_AND_DB,
                    expected_evidence="Call chain from handler to service and storage",
                ),
                InvestigationStep(
                    step_number=4,
                    objective="Inspect response serialization and error handling",
                    required_information="Return formatting, status codes, exceptions",
                    operation=InvestigationOperation.FIND_RESPONSE_AND_ERRORS,
                    expected_evidence="Response/error handling branches in matched code",
                ),
                InvestigationStep(
                    step_number=5,
                    objective="Locate related API tests",
                    required_information="Test coverage exercising the endpoint",
                    operation=InvestigationOperation.FIND_RELATED_TESTS,
                    expected_evidence="Matching test cases and assertions",
                ),
            ]

        if inv_type == InvestigationType.FUNCTION_CALL_ANALYSIS:
            sym = target.symbol_name or "target_symbol"
            return [
                InvestigationStep(
                    step_number=1,
                    objective=f"Locate definition of `{sym}`",
                    required_information="Containing module, class, and exact signature",
                    relevant_symbols=[sym],
                    operation=InvestigationOperation.FIND_SYMBOL_DEFINITION,
                    expected_evidence="Exact function/method definition with line range",
                ),
                InvestigationStep(
                    step_number=2,
                    objective=f"Find direct, conditional, and indirect callers of `{sym}`",
                    required_information="Direct call sites, caller chains, decorators, callbacks",
                    relevant_symbols=[sym],
                    operation=InvestigationOperation.FIND_SYMBOL_CALLERS,
                    expected_evidence="Call sites, conditions, and caller hierarchy",
                ),
                InvestigationStep(
                    step_number=3,
                    objective=f"Inspect imports and cross-file references to `{sym}`",
                    required_information="Modules importing or binding the function",
                    relevant_symbols=[sym],
                    operation=InvestigationOperation.TRACE_IMPORTS_AND_DEPS,
                    expected_evidence="Import and reference evidence across modules",
                ),
                InvestigationStep(
                    step_number=4,
                    objective=f"Locate routes or tests triggering `{sym}`",
                    required_information="API entry points or tests invoking the function",
                    relevant_symbols=[sym],
                    operation=InvestigationOperation.FIND_RELATED_TESTS,
                    expected_evidence="Triggering endpoints, jobs, or test cases",
                ),
            ]

        # EXECUTION_FLOW_ANALYSIS
        return [
            InvestigationStep(
                step_number=1,
                objective="Locate target route or entry handler for execution flow",
                required_information="Endpoint path, HTTP method, and handler definition",
                operation=InvestigationOperation.SEARCH_ROUTES,
                expected_evidence="Entry route definition and handler symbol",
            ),
            InvestigationStep(
                step_number=2,
                objective="Inspect authentication middleware and authorization checks",
                required_information="Role checks, tokens, and middleware chain",
                operation=InvestigationOperation.FIND_MIDDLEWARE_AND_AUTH,
                expected_evidence="Middleware and authorization evidence",
            ),
            InvestigationStep(
                step_number=3,
                objective="Trace controller -> service -> database call sequence",
                required_information="Ordered service and repository invocations",
                operation=InvestigationOperation.TRACE_SERVICE_AND_DB,
                expected_evidence="Sequential execution call chain",
            ),
            InvestigationStep(
                step_number=4,
                objective="Identify conditional branches, responses, and error paths",
                required_information="If/else branches, return payloads, exception handlers",
                operation=InvestigationOperation.FIND_RESPONSE_AND_ERRORS,
                expected_evidence="Conditional, response, and error excerpts",
            ),
            InvestigationStep(
                step_number=5,
                objective="Inspect related tests validating the flow",
                required_information="Test files covering the workflow",
                operation=InvestigationOperation.FIND_RELATED_TESTS,
                expected_evidence="Related test evidence",
            ),
        ]

    @staticmethod
    def _extract_caller_symbol(
        query: str, intent: DetectedIntent
    ) -> str | None:
        for pat in _CALLER_PATTERNS:
            m = pat.search(query)
            if m:
                cand = m.group(1).strip("`")
                if cand.lower() not in _TOPIC_STOP_WORDS:
                    return cand

        lowered = query.lower()
        if intent.symbol_name and any(
            cue in lowered
            for cue in ("when is", "who calls", "call site", "called", "invoked", "triggered")
        ):
            return intent.symbol_name
        return None

    @staticmethod
    def _extract_api_topic(query: str, intent: DetectedIntent) -> str | None:
        path_m = re.search(r"(/[\w/{}.-]+)", query)
        if path_m:
            return path_m.group(1)

        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_-]{1,}", query)
        meaningful = [
            tok.lower()
            for tok in tokens
            if tok.lower() not in _TOPIC_STOP_WORDS
            and tok.upper() not in _HTTP_METHODS
        ]
        if meaningful:
            return " ".join(meaningful[:4])
        if intent.search_terms:
            return " ".join(intent.search_terms[:3])
        return None

    @staticmethod
    def _extract_http_method(query: str) -> str | None:
        upper_tokens = re.findall(r"\b(GET|POST|PUT|PATCH|DELETE)\b", query)
        return upper_tokens[0] if upper_tokens else None
