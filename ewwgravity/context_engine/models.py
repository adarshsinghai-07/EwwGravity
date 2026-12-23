"""Structured Pydantic models for the EWW Gravity Project Context Engine."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class IntentType(str, Enum):
    """Supported user request intents in the Project Context Engine."""

    EXPLAIN_FILE = "EXPLAIN_FILE"
    SHOW_COMPLETE_FILE = "SHOW_COMPLETE_FILE"
    EXPLAIN_SYMBOL = "EXPLAIN_SYMBOL"
    SEARCH_CODE = "SEARCH_CODE"
    SUMMARIZE_PROJECT = "SUMMARIZE_PROJECT"
    SUMMARIZE_FILE = "SUMMARIZE_FILE"
    GENERAL_QUESTION = "GENERAL_QUESTION"


class ContextStatus(str, Enum):
    """Live progress stages emitted during context retrieval and synthesis."""

    RESOLVING_FILE = "Resolving file..."
    ANALYZING_STRUCTURE = "Analyzing code structure..."
    RETRIEVING_CHUNKS = "Retrieving relevant chunks..."
    SUMMARIZING_CHUNKS = "Summarizing large-file chunks..."
    SYNTHESIZING_ANSWER = "Synthesizing answer..."
    NEEDS_DISAMBIGUATION = "Waiting for file selection..."
    COMPLETED = "Completed."
    ERROR = "Context retrieval failed."


class SymbolKind(str, Enum):
    """Categories of code symbols extracted by CodeAnalyzer."""

    FUNCTION = "function"
    ASYNC_FUNCTION = "async_function"
    CLASS = "class"
    METHOD = "method"
    IMPORT = "import"
    EXPORT = "export"
    CONSTANT = "constant"
    SECTION = "section"


class DetectedIntent(BaseModel):
    """Structured result of natural-language intent detection."""

    intent: IntentType = IntentType.GENERAL_QUESTION
    raw_query: str
    filename: str | None = None
    relative_path: str | None = None
    symbol_name: str | None = None
    search_terms: list[str] = Field(default_factory=list)
    line_start: int | None = None
    line_end: int | None = None
    requires_complete_source: bool = False
    confidence: float = 1.0
    used_previous_file: bool = False


class FileMatch(BaseModel):
    """A candidate workspace file matching a user query."""

    relative_path: str
    absolute_path: str
    score: float = 1.0
    reason: str = "exact_basename"


class FileResolutionResult(BaseModel):
    """Outcome of deterministic workspace file resolution."""

    status: Literal["resolved", "ambiguous", "not_found", "blocked"]
    resolved_path: str | None = None
    matches: list[FileMatch] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    message: str = ""


class FileMetadata(BaseModel):
    """Metadata collected safely by FileInspector without crashing on large files."""

    relative_path: str
    extension: str = ""
    size_bytes: int = 0
    line_count: int = 0
    encoding: str = "utf-8"
    is_binary: bool = False
    modified_timestamp: float = 0.0
    content_hash: str = ""
    language: str = "Unknown"
    is_sensitive: bool = False
    is_supported_text: bool = True


class CodeSymbol(BaseModel):
    """A single function, class, method, or section extracted from source code."""

    name: str
    kind: SymbolKind
    start_line: int
    end_line: int
    parent: str | None = None
    signature: str | None = None
    docstring_preview: str | None = None


class FileStructure(BaseModel):
    """Structural outline of a source file."""

    relative_path: str
    language: str
    line_count: int
    imports: list[str] = Field(default_factory=list)
    exports: list[str] = Field(default_factory=list)
    symbols: list[CodeSymbol] = Field(default_factory=list)
    parsed_with: Literal["ast", "regex", "fallback"] = "regex"
    warnings: list[str] = Field(default_factory=list)


class CodeChunk(BaseModel):
    """A bounded source-code chunk with exact line numbers and hash."""

    chunk_id: str
    relative_path: str
    start_line: int
    end_line: int
    symbol_name: str | None = None
    symbol_kind: str | None = None
    parent_symbol: str | None = None
    content: str
    chunk_hash: str
    estimated_tokens: int
    overlap_lines: int = 0


class RankedChunk(BaseModel):
    """A retrieved CodeChunk annotated with score and confidence category."""

    chunk: CodeChunk
    score: float
    match_category: Literal[
        "direct_match", "related_chunk", "supporting_chunk", "uncertain_match"
    ]
    match_reasons: list[str] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    """Structured output of RetrievalEngine distinguishing match confidence."""

    query: str
    target_file: str | None = None
    target_symbol: str | None = None
    direct_matches: list[RankedChunk] = Field(default_factory=list)
    related_chunks: list[RankedChunk] = Field(default_factory=list)
    supporting_chunks: list[RankedChunk] = Field(default_factory=list)
    uncertain_matches: list[RankedChunk] = Field(default_factory=list)
    missing_symbol: str | None = None
    available_symbols: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def all_ranked_chunks(self) -> list[RankedChunk]:
        """Return all matched chunks ordered by confidence category."""
        return (
            self.direct_matches
            + self.related_chunks
            + self.supporting_chunks
            + self.uncertain_matches
        )


class ChunkSummary(BaseModel):
    """Concise structured summary generated during multi-pass analysis."""

    chunk_id: str
    relative_path: str
    start_line: int
    end_line: int
    symbol_name: str | None = None
    summary: str
    key_behaviors: list[str] = Field(default_factory=list)
    from_cache: bool = False


class TokenBudget(BaseModel):
    """Token allocation breakdown enforcing Ollama context window limits."""

    model_context_limit: int
    response_reserve: int
    system_tokens: int
    history_tokens: int
    available_context_tokens: int
    used_context_tokens: int


class PaginatedSourceView(BaseModel):
    """A bounded slice of exact file contents for SHOW_COMPLETE_FILE display."""

    relative_path: str
    total_lines: int
    start_line: int
    end_line: int
    page_size: int
    has_more: bool
    content: str
    numbered_content: str


class ContextResponse(BaseModel):
    """Complete result returned by ProjectContextEngine for a user request."""

    intent: DetectedIntent
    status: ContextStatus
    resolution: FileResolutionResult | None = None
    metadata: FileMetadata | None = None
    structure: FileStructure | None = None
    retrieval: RetrievalResult | None = None
    chunk_summaries: list[ChunkSummary] = Field(default_factory=list)
    source_view: PaginatedSourceView | None = None
    system_context_block: str = ""
    direct_reply: str | None = None
    progress_events: list[str] = Field(default_factory=list)
    token_budget: TokenBudget | None = None
    requires_llm: bool = True
    used_multi_pass: bool = False
    intent_strategy: str | None = None
    tool_action: str | None = None
    intent_latency_ms: float | None = None
    intent_warning: str | None = None
    investigation_type: str | None = None
