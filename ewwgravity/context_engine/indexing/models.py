"""Pydantic models for Phase 16 Repository Structural Indexing."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from ewwgravity.agents.explorer_models import (
    DEFAULT_IGNORED_DIRECTORIES,
    DEFAULT_SENSITIVE_EXTENSIONS,
    DEFAULT_SENSITIVE_FILENAMES,
)

INDEX_SCHEMA_VERSION = 1
INDEX_PARSER_VERSION = "16.0"

DEFAULT_INDEX_EXCLUDED_DIRS: frozenset[str] = DEFAULT_IGNORED_DIRECTORIES | frozenset(
    {
        ".ewwgravity",
        "vendor",
        ".gradle",
        "out",
        "bin",
        "obj",
        ".turbo",
    }
)


class IndexStatus(StrEnum):
    """Per-file indexing outcome."""

    INDEXED = "indexed"
    PARTIAL = "partial"
    SKIPPED = "skipped"
    UNSUPPORTED = "unsupported"
    ERROR = "error"
    DELETED = "deleted"


class IndexedSymbolKind(StrEnum):
    """Structured code symbol types extracted during indexing."""

    FUNCTION = "function"
    ASYNC_FUNCTION = "async_function"
    CLASS = "class"
    METHOD = "method"
    INTERFACE = "interface"
    ENUM = "enum"
    CONSTANT = "constant"
    VARIABLE = "variable"
    MODULE = "module"
    PACKAGE = "package"
    TYPE_ALIAS = "type_alias"
    PROPERTY = "property"


class ImportResolutionStatus(StrEnum):
    """Classification of static import resolution."""

    RESOLVED_INTERNAL = "resolved_internal"
    EXTERNAL_PACKAGE = "external_package"
    STDLIB = "stdlib"
    UNRESOLVED = "unresolved"
    DYNAMIC = "dynamic"


class CallResolutionStatus(StrEnum):
    """Confidence classification for extracted call expressions."""

    CONFIRMED_DIRECT = "confirmed_direct"
    POSSIBLE_CALL = "possible_call"
    UNRESOLVED = "unresolved"
    DYNAMIC_OR_FRAMEWORK = "dynamic_or_framework"


class RouteResolutionStatus(StrEnum):
    """Confidence classification for framework-discovered API routes."""

    RESOLVED = "resolved"
    PARTIAL = "partial"
    UNRESOLVED = "unresolved"


class IndexConfig(BaseModel):
    """Configurable exclusions, batching, and limits for RepositoryIndexer."""

    max_files: int = Field(default=2000, ge=1, le=25000)
    max_file_size_bytes: int = Field(default=512 * 1024, ge=1024)
    batch_size: int = Field(default=50, ge=1, le=500)
    excluded_directories: frozenset[str] = DEFAULT_INDEX_EXCLUDED_DIRS
    extra_excluded_directories: frozenset[str] = frozenset()
    sensitive_filenames: frozenset[str] = DEFAULT_SENSITIVE_FILENAMES
    sensitive_extensions: frozenset[str] = DEFAULT_SENSITIVE_EXTENSIONS
    schema_version: int = INDEX_SCHEMA_VERSION
    parser_version: str = INDEX_PARSER_VERSION


class IndexedFileRecord(BaseModel):
    """Persistent file metadata & change-tracking record."""

    file_id: str
    workspace_root: str
    relative_path: str
    extension: str = ""
    language: str = "Unknown"
    size_bytes: int = 0
    modified_timestamp: float = 0.0
    content_hash: str = ""
    last_indexed_at: str = ""
    parser_type: str = "none"
    parser_version: str = INDEX_PARSER_VERSION
    status: IndexStatus = IndexStatus.INDEXED
    error_message: str | None = None


class IndexedSymbol(BaseModel):
    """Extracted function, class, method, interface, enum, or constant definition."""

    symbol_id: str
    file_path: str
    name: str
    qualified_name: str
    kind: IndexedSymbolKind
    start_line: int
    end_line: int
    signature: str | None = None
    parameters: list[str] = Field(default_factory=list)
    return_annotation: str | None = None
    visibility: Literal["public", "protected", "private", "internal"] = "public"
    is_async: bool = False
    parent_symbol: str | None = None
    base_classes: list[str] = Field(default_factory=list)
    interfaces: list[str] = Field(default_factory=list)
    decorators: list[str] = Field(default_factory=list)


class ImportRecord(BaseModel):
    """Structured import statement and static resolution classification."""

    import_id: str
    source_file: str
    imported_module: str
    imported_symbol: str | None = None
    alias: str | None = None
    is_relative: bool = False
    line_number: int
    resolved_target_file: str | None = None
    resolution_status: ImportResolutionStatus = ImportResolutionStatus.UNRESOLVED


class SymbolReference(BaseModel):
    """Usage reference of a symbol inside a source file."""

    reference_id: str
    file_path: str
    line_number: int
    symbol_name: str
    enclosing_symbol: str | None = None
    reference_kind: Literal["read", "call", "decorator", "type", "import"] = "read"
    target_symbol_id: str | None = None


class RawCallCandidate(BaseModel):
    """Intermediate per-file call expression awaiting scope-aware resolution."""

    caller_symbol: str
    caller_symbol_id: str | None = None
    caller_file: str
    caller_line: int
    called_expression: str
    is_dynamic: bool = False


class CallRelationship(BaseModel):
    """Resolved or explicitly uncertain caller-to-callee relationship."""

    call_id: str
    caller_symbol: str
    caller_symbol_id: str | None = None
    caller_file: str
    caller_line: int
    called_expression: str
    target_symbol: str | None = None
    target_symbol_id: str | None = None
    target_file: str | None = None
    resolution_method: Literal[
        "local_scope",
        "imported_symbol",
        "class_member",
        "unique_name_fallback",
        "unresolved",
        "dynamic",
    ] = "unresolved"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    resolution_status: CallResolutionStatus = CallResolutionStatus.UNRESOLVED


class ApiRouteRecord(BaseModel):
    """Framework-discovered API route definition."""

    route_id: str
    http_method: str
    route_path: str
    file_path: str
    line_number: int
    handler_name: str | None = None
    handler_symbol_id: str | None = None
    controller_class: str | None = None
    middleware: list[str] = Field(default_factory=list)
    router_name: str | None = None
    framework: str = "unknown"
    resolution_status: RouteResolutionStatus = RouteResolutionStatus.RESOLVED


class ParserErrorRecord(BaseModel):
    """Structured parse error preserved during incremental indexing."""

    file_path: str
    parser_type: str
    error_message: str
    recorded_at: str


class ParsedFileBundle(BaseModel):
    """Complete structural output returned by a language parser for one file."""

    file_record: IndexedFileRecord
    symbols: list[IndexedSymbol] = Field(default_factory=list)
    imports: list[ImportRecord] = Field(default_factory=list)
    references: list[SymbolReference] = Field(default_factory=list)
    raw_calls: list[RawCallCandidate] = Field(default_factory=list)
    routes: list[ApiRouteRecord] = Field(default_factory=list)
    errors: list[ParserErrorRecord] = Field(default_factory=list)


class RepositoryIndexStats(BaseModel):
    """Summary metrics reported after an indexing run."""

    workspace_root: str
    total_eligible_files: int = 0
    newly_indexed_files: int = 0
    modified_files: int = 0
    unchanged_files: int = 0
    deleted_files: int = 0
    skipped_files: int = 0
    extracted_symbols: int = 0
    resolved_imports: int = 0
    call_relationships: int = 0
    api_routes: int = 0
    parsing_errors: int = 0
    duration_ms: float = 0.0
    interrupted: bool = False
    progress_events: list[str] = Field(default_factory=list)


class RepositoryMap(BaseModel):
    """Compact, filterable repository map built from persisted index records."""

    workspace_root: str
    main_directories: list[str] = Field(default_factory=list)
    important_files: list[str] = Field(default_factory=list)
    languages: dict[str, int] = Field(default_factory=dict)
    frameworks: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    entry_points: list[str] = Field(default_factory=list)
    modules: list[str] = Field(default_factory=list)
    top_symbols: list[str] = Field(default_factory=list)
    import_edges: list[str] = Field(default_factory=list)
    routes: list[str] = Field(default_factory=list)
    estimated_tokens: int = 0
    text: str = ""
