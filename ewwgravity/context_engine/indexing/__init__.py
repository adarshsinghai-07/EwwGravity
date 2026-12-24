"""Phase 16 Repository Structural Indexing package."""

from ewwgravity.context_engine.indexing.file_discovery import (
    DiscoveredFile,
    DiscoveryReport,
    FileDiscovery,
    compute_file_sha256,
)
from ewwgravity.context_engine.indexing.indexer import RepositoryIndexer
from ewwgravity.context_engine.indexing.models import (
    INDEX_PARSER_VERSION,
    INDEX_SCHEMA_VERSION,
    ApiRouteRecord,
    CallRelationship,
    CallResolutionStatus,
    ImportRecord,
    ImportResolutionStatus,
    IndexConfig,
    IndexedFileRecord,
    IndexedSymbol,
    IndexedSymbolKind,
    IndexStatus,
    ParsedFileBundle,
    ParserErrorRecord,
    RawCallCandidate,
    RepositoryIndexStats,
    RepositoryMap,
    RouteResolutionStatus,
    SymbolReference,
)
from ewwgravity.context_engine.indexing.parsers import (
    JSAndTSParser,
    ParserRegistry,
    PythonASTParser,
    SystemsBraceParser,
)
from ewwgravity.context_engine.indexing.repo_map import RepositoryMapGenerator
from ewwgravity.context_engine.indexing.store import RepositoryIndexStore

__all__ = [
    "INDEX_PARSER_VERSION",
    "INDEX_SCHEMA_VERSION",
    "ApiRouteRecord",
    "CallRelationship",
    "CallResolutionStatus",
    "DiscoveredFile",
    "DiscoveryReport",
    "FileDiscovery",
    "ImportRecord",
    "ImportResolutionStatus",
    "IndexConfig",
    "IndexStatus",
    "IndexedFileRecord",
    "IndexedSymbol",
    "IndexedSymbolKind",
    "JSAndTSParser",
    "ParsedFileBundle",
    "ParserErrorRecord",
    "ParserRegistry",
    "PythonASTParser",
    "RawCallCandidate",
    "RepositoryIndexStats",
    "RepositoryIndexStore",
    "RepositoryIndexer",
    "RepositoryMap",
    "RepositoryMapGenerator",
    "RouteResolutionStatus",
    "SymbolReference",
    "SystemsBraceParser",
    "compute_file_sha256",
]
