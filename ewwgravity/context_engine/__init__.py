"""EWW Gravity Project Context Engine package."""

from ewwgravity.context_engine.chunk_manager import ChunkManager
from ewwgravity.context_engine.code_analyzer import CodeAnalyzer
from ewwgravity.context_engine.context_manager import ContextManager
from ewwgravity.context_engine.engine import ProjectContextEngine
from ewwgravity.context_engine.exceptions import (
    AmbiguousFileError,
    BinaryFileError,
    ContextBudgetExceededError,
    ContextEngineError,
    FileResolutionError,
    SensitiveFileAccessError,
    WorkspaceBoundaryError,
)
from ewwgravity.context_engine.file_inspector import detect_language, inspect_file
from ewwgravity.context_engine.file_reader import (
    DEFAULT_PAGE_LINES,
    format_paginated_source_message,
    read_lines_range,
    safe_resolve_workspace_file,
)
from ewwgravity.context_engine.file_resolver import FileResolver
from ewwgravity.context_engine.intent_detector import IntentDetector
from ewwgravity.context_engine.models import (
    ChunkSummary,
    CodeChunk,
    CodeSymbol,
    ContextResponse,
    ContextStatus,
    DetectedIntent,
    FileMatch,
    FileMetadata,
    FileResolutionResult,
    FileStructure,
    IntentType,
    PaginatedSourceView,
    RankedChunk,
    RetrievalResult,
    SymbolKind,
    TokenBudget,
)
from ewwgravity.context_engine.retrieval_engine import RetrievalEngine
from ewwgravity.context_engine.token_estimator import TokenEstimator

__all__ = [
    "DEFAULT_PAGE_LINES",
    "AmbiguousFileError",
    "BinaryFileError",
    "ChunkManager",
    "ChunkSummary",
    "CodeAnalyzer",
    "CodeChunk",
    "CodeSymbol",
    "ContextBudgetExceededError",
    "ContextEngineError",
    "ContextManager",
    "ContextResponse",
    "ContextStatus",
    "DetectedIntent",
    "FileMatch",
    "FileMetadata",
    "FileResolutionError",
    "FileResolutionResult",
    "FileResolver",
    "FileStructure",
    "IntentDetector",
    "IntentType",
    "PaginatedSourceView",
    "ProjectContextEngine",
    "RankedChunk",
    "RetrievalEngine",
    "RetrievalResult",
    "SensitiveFileAccessError",
    "SymbolKind",
    "TokenBudget",
    "TokenEstimator",
    "WorkspaceBoundaryError",
    "detect_language",
    "format_paginated_source_message",
    "inspect_file",
    "read_lines_range",
    "safe_resolve_workspace_file",
]
