"""Normalized SQLite RepositoryIndexStore sharing WorkflowStorage's workspace DB."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from ewwgravity.context_engine.indexing.models import (
    INDEX_SCHEMA_VERSION,
    ApiRouteRecord,
    CallRelationship,
    CallResolutionStatus,
    ImportRecord,
    ImportResolutionStatus,
    IndexedFileRecord,
    IndexedSymbol,
    IndexedSymbolKind,
    IndexStatus,
    ParsedFileBundle,
    ParserErrorRecord,
    RouteResolutionStatus,
    SymbolReference,
)
from ewwgravity.core.workspace import resolve_workspace_path
from ewwgravity.database.storage import DEFAULT_DB_RELATIVE_PATH

_INDEX_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS repository_index_metadata (
    workspace_root TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    parser_version TEXT NOT NULL,
    index_status TEXT NOT NULL,
    last_indexed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS indexed_files (
    workspace_root TEXT NOT NULL,
    file_id TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    extension TEXT NOT NULL,
    language TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    modified_timestamp REAL NOT NULL,
    content_hash TEXT NOT NULL,
    last_indexed_at TEXT NOT NULL,
    parser_type TEXT NOT NULL,
    parser_version TEXT NOT NULL,
    status TEXT NOT NULL,
    error_message TEXT,
    PRIMARY KEY (workspace_root, relative_path)
);
CREATE TABLE IF NOT EXISTS symbols (
    workspace_root TEXT NOT NULL,
    symbol_id TEXT NOT NULL,
    file_path TEXT NOT NULL,
    name TEXT NOT NULL,
    qualified_name TEXT NOT NULL,
    kind TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    signature TEXT,
    parameters_json TEXT NOT NULL,
    return_annotation TEXT,
    visibility TEXT NOT NULL,
    is_async INTEGER NOT NULL,
    parent_symbol TEXT,
    base_classes_json TEXT NOT NULL,
    interfaces_json TEXT NOT NULL,
    decorators_json TEXT NOT NULL,
    PRIMARY KEY (workspace_root, symbol_id)
);
CREATE TABLE IF NOT EXISTS imports (
    workspace_root TEXT NOT NULL,
    import_id TEXT NOT NULL,
    source_file TEXT NOT NULL,
    imported_module TEXT NOT NULL,
    imported_symbol TEXT,
    alias TEXT,
    is_relative INTEGER NOT NULL,
    line_number INTEGER NOT NULL,
    resolved_target_file TEXT,
    resolution_status TEXT NOT NULL,
    PRIMARY KEY (workspace_root, import_id)
);
CREATE TABLE IF NOT EXISTS symbol_references (
    workspace_root TEXT NOT NULL,
    reference_id TEXT NOT NULL,
    file_path TEXT NOT NULL,
    line_number INTEGER NOT NULL,
    symbol_name TEXT NOT NULL,
    enclosing_symbol TEXT,
    reference_kind TEXT NOT NULL,
    target_symbol_id TEXT,
    PRIMARY KEY (workspace_root, reference_id)
);
CREATE TABLE IF NOT EXISTS call_relationships (
    workspace_root TEXT NOT NULL,
    call_id TEXT NOT NULL,
    caller_symbol TEXT NOT NULL,
    caller_symbol_id TEXT,
    caller_file TEXT NOT NULL,
    caller_line INTEGER NOT NULL,
    called_expression TEXT NOT NULL,
    target_symbol TEXT,
    target_symbol_id TEXT,
    target_file TEXT,
    resolution_method TEXT NOT NULL,
    confidence REAL NOT NULL,
    resolution_status TEXT NOT NULL,
    PRIMARY KEY (workspace_root, call_id)
);
CREATE TABLE IF NOT EXISTS api_routes (
    workspace_root TEXT NOT NULL,
    route_id TEXT NOT NULL,
    http_method TEXT NOT NULL,
    route_path TEXT NOT NULL,
    file_path TEXT NOT NULL,
    line_number INTEGER NOT NULL,
    handler_name TEXT,
    handler_symbol_id TEXT,
    controller_class TEXT,
    middleware_json TEXT NOT NULL,
    router_name TEXT,
    framework TEXT NOT NULL,
    resolution_status TEXT NOT NULL,
    PRIMARY KEY (workspace_root, route_id)
);
CREATE TABLE IF NOT EXISTS parser_errors (
    workspace_root TEXT NOT NULL,
    file_path TEXT NOT NULL,
    parser_type TEXT NOT NULL,
    error_message TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (workspace_root, file_path)
);
CREATE INDEX IF NOT EXISTS idx_symbols_ws_name ON symbols(workspace_root, name);
CREATE INDEX IF NOT EXISTS idx_symbols_ws_file ON symbols(workspace_root, file_path);
CREATE INDEX IF NOT EXISTS idx_imports_ws_src ON imports(workspace_root, source_file);
CREATE INDEX IF NOT EXISTS idx_refs_ws_sym ON symbol_references(workspace_root, symbol_name);
CREATE INDEX IF NOT EXISTS idx_calls_ws_caller ON call_relationships(workspace_root, caller_symbol);
CREATE INDEX IF NOT EXISTS idx_calls_ws_target ON call_relationships(workspace_root, target_symbol);
CREATE INDEX IF NOT EXISTS idx_routes_ws_path ON api_routes(workspace_root, route_path);
"""


class RepositoryIndexStore:
    """Workspace-isolated SQLite persistence reusing WorkflowStorage's DB path."""

    def __init__(
        self,
        workspace_root: Path | str,
        db_relative_path: str = DEFAULT_DB_RELATIVE_PATH,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.workspace_key = str(self.workspace_root)
        self.db_path = resolve_workspace_path(self.workspace_root, db_relative_path)

    def _connect(self, *, create: bool = True) -> sqlite3.Connection | None:
        if not create and not self.db_path.is_file():
            return None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.executescript(_INDEX_SCHEMA_SQL)
        return conn

    def get_metadata(self) -> tuple[int, str, str] | None:
        """Return (schema_version, parser_version, index_status) if indexed."""
        conn = self._connect(create=False)
        if conn is None:
            return None
        with conn:
            row = conn.execute(
                """
                SELECT schema_version, parser_version, index_status
                FROM repository_index_metadata
                WHERE workspace_root = ?
                """,
                (self.workspace_key,),
            ).fetchone()
        conn.close()
        if row is None:
            return None
        return int(row[0]), str(row[1]), str(row[2])

    def set_metadata(
        self, *, schema_version: int = INDEX_SCHEMA_VERSION, parser_version: str, index_status: str
    ) -> None:
        conn = self._connect(create=True)
        assert conn is not None
        now = datetime.now(UTC).isoformat()
        with conn:
            conn.execute(
                """
                INSERT INTO repository_index_metadata (
                    workspace_root, schema_version, parser_version, index_status, last_indexed_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(workspace_root) DO UPDATE SET
                    schema_version = excluded.schema_version,
                    parser_version = excluded.parser_version,
                    index_status = excluded.index_status,
                    last_indexed_at = excluded.last_indexed_at
                """,
                (self.workspace_key, schema_version, parser_version, index_status, now),
            )
        conn.close()

    def get_indexed_files(self) -> dict[str, IndexedFileRecord]:
        """Return persisted IndexedFileRecord mapping keyed by relative_path."""
        conn = self._connect(create=False)
        if conn is None:
            return {}
        with conn:
            rows = conn.execute(
                """
                SELECT file_id, workspace_root, relative_path, extension, language,
                       size_bytes, modified_timestamp, content_hash, last_indexed_at,
                       parser_type, parser_version, status, error_message
                FROM indexed_files
                WHERE workspace_root = ?
                """,
                (self.workspace_key,),
            ).fetchall()
        conn.close()
        result: dict[str, IndexedFileRecord] = {}
        for r in rows:
            rec = IndexedFileRecord(
                file_id=r[0],
                workspace_root=r[1],
                relative_path=r[2],
                extension=r[3],
                language=r[4],
                size_bytes=r[5],
                modified_timestamp=r[6],
                content_hash=r[7],
                last_indexed_at=r[8],
                parser_type=r[9],
                parser_version=r[10],
                status=IndexStatus(r[11]),
                error_message=r[12],
            )
            result[rec.relative_path] = rec
        return result

    def upsert_parsed_batch(self, bundles: list[ParsedFileBundle]) -> None:
        """Persist a batch of parsed file bundles atomically in one transaction."""
        if not bundles:
            return
        conn = self._connect(create=True)
        assert conn is not None
        try:
            with conn:
                for bundle in bundles:
                    rel = bundle.file_record.relative_path
                    self._delete_file_children(conn, rel)
                    fr = bundle.file_record
                    conn.execute(
                        """
                        INSERT INTO indexed_files (
                            workspace_root, file_id, relative_path, extension, language,
                            size_bytes, modified_timestamp, content_hash, last_indexed_at,
                            parser_type, parser_version, status, error_message
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(workspace_root, relative_path) DO UPDATE SET
                            file_id = excluded.file_id,
                            extension = excluded.extension,
                            language = excluded.language,
                            size_bytes = excluded.size_bytes,
                            modified_timestamp = excluded.modified_timestamp,
                            content_hash = excluded.content_hash,
                            last_indexed_at = excluded.last_indexed_at,
                            parser_type = excluded.parser_type,
                            parser_version = excluded.parser_version,
                            status = excluded.status,
                            error_message = excluded.error_message
                        """,
                        (
                            self.workspace_key,
                            fr.file_id,
                            fr.relative_path,
                            fr.extension,
                            fr.language,
                            fr.size_bytes,
                            fr.modified_timestamp,
                            fr.content_hash,
                            fr.last_indexed_at,
                            fr.parser_type,
                            fr.parser_version,
                            fr.status.value,
                            fr.error_message,
                        ),
                    )
                    conn.executemany(
                        """
                        INSERT INTO symbols (
                            workspace_root, symbol_id, file_path, name, qualified_name, kind,
                            start_line, end_line, signature, parameters_json, return_annotation,
                            visibility, is_async, parent_symbol, base_classes_json,
                            interfaces_json, decorators_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                self.workspace_key,
                                s.symbol_id,
                                s.file_path,
                                s.name,
                                s.qualified_name,
                                s.kind.value,
                                s.start_line,
                                s.end_line,
                                s.signature,
                                json.dumps(s.parameters),
                                s.return_annotation,
                                s.visibility,
                                int(s.is_async),
                                s.parent_symbol,
                                json.dumps(s.base_classes),
                                json.dumps(s.interfaces),
                                json.dumps(s.decorators),
                            )
                            for s in bundle.symbols
                        ],
                    )
                    conn.executemany(
                        """
                        INSERT INTO imports (
                            workspace_root, import_id, source_file, imported_module,
                            imported_symbol, alias, is_relative, line_number,
                            resolved_target_file, resolution_status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                self.workspace_key,
                                imp.import_id,
                                imp.source_file,
                                imp.imported_module,
                                imp.imported_symbol,
                                imp.alias,
                                int(imp.is_relative),
                                imp.line_number,
                                imp.resolved_target_file,
                                imp.resolution_status.value,
                            )
                            for imp in bundle.imports
                        ],
                    )
                    conn.executemany(
                        """
                        INSERT INTO symbol_references (
                            workspace_root, reference_id, file_path, line_number,
                            symbol_name, enclosing_symbol, reference_kind, target_symbol_id
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                self.workspace_key,
                                r.reference_id,
                                r.file_path,
                                r.line_number,
                                r.symbol_name,
                                r.enclosing_symbol,
                                r.reference_kind,
                                r.target_symbol_id,
                            )
                            for r in bundle.references
                        ],
                    )
                    conn.executemany(
                        """
                        INSERT INTO api_routes (
                            workspace_root, route_id, http_method, route_path, file_path,
                            line_number, handler_name, handler_symbol_id, controller_class,
                            middleware_json, router_name, framework, resolution_status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                self.workspace_key,
                                rt.route_id,
                                rt.http_method,
                                rt.route_path,
                                rt.file_path,
                                rt.line_number,
                                rt.handler_name,
                                rt.handler_symbol_id,
                                rt.controller_class,
                                json.dumps(rt.middleware),
                                rt.router_name,
                                rt.framework,
                                rt.resolution_status.value,
                            )
                            for rt in bundle.routes
                        ],
                    )
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO parser_errors (
                            workspace_root, file_path, parser_type, error_message, recorded_at
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                self.workspace_key,
                                err.file_path,
                                err.parser_type,
                                err.error_message,
                                err.recorded_at,
                            )
                            for err in bundle.errors
                        ],
                    )
        finally:
            conn.close()

    def delete_files(self, relative_paths: list[str]) -> int:
        """Delete removed files and all dependent structural records atomically."""
        if not relative_paths:
            return 0
        conn = self._connect(create=False)
        if conn is None:
            return 0
        try:
            with conn:
                for rel in relative_paths:
                    self._delete_file_children(conn, rel)
                    conn.execute(
                        "DELETE FROM indexed_files WHERE workspace_root = ? AND relative_path = ?",
                        (self.workspace_key, rel),
                    )
        finally:
            conn.close()
        return len(relative_paths)

    def clear_workspace(self) -> None:
        """Remove all indexed records for this workspace cleanly."""
        conn = self._connect(create=False)
        if conn is None:
            return
        try:
            with conn:
                for tbl in (
                    "indexed_files",
                    "symbols",
                    "imports",
                    "symbol_references",
                    "call_relationships",
                    "api_routes",
                    "parser_errors",
                    "repository_index_metadata",
                ):
                    conn.execute(
                        f"DELETE FROM {tbl} WHERE workspace_root = ?",
                        (self.workspace_key,),
                    )
        finally:
            conn.close()

    def replace_call_relationships(self, calls: list[CallRelationship]) -> None:
        """Replace call relationships for this workspace after cross-file resolution."""
        conn = self._connect(create=True)
        assert conn is not None
        try:
            with conn:
                conn.execute(
                    "DELETE FROM call_relationships WHERE workspace_root = ?",
                    (self.workspace_key,),
                )
                conn.executemany(
                    """
                    INSERT INTO call_relationships (
                        workspace_root, call_id, caller_symbol, caller_symbol_id, caller_file,
                        caller_line, called_expression, target_symbol, target_symbol_id,
                        target_file, resolution_method, confidence, resolution_status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            self.workspace_key,
                            c.call_id,
                            c.caller_symbol,
                            c.caller_symbol_id,
                            c.caller_file,
                            c.caller_line,
                            c.called_expression,
                            c.target_symbol,
                            c.target_symbol_id,
                            c.target_file,
                            c.resolution_method,
                            c.confidence,
                            c.resolution_status.value,
                        )
                        for c in calls
                    ],
                )
        finally:
            conn.close()

    def _delete_file_children(self, conn: sqlite3.Connection, rel_path: str) -> None:
        for table, col in (
            ("symbols", "file_path"),
            ("imports", "source_file"),
            ("symbol_references", "file_path"),
            ("call_relationships", "caller_file"),
            ("api_routes", "file_path"),
            ("parser_errors", "file_path"),
        ):
            conn.execute(
                f"DELETE FROM {table} WHERE workspace_root = ? AND {col} = ?",
                (self.workspace_key, rel_path),
            )

    # ------------------------------------------------------------------
    # Query helpers scoped strictly to workspace_root
    # ------------------------------------------------------------------

    def search_symbols(
        self,
        query: str | None = None,
        *,
        kind: IndexedSymbolKind | None = None,
        file_path: str | None = None,
        limit: int = 100,
    ) -> list[IndexedSymbol]:
        conn = self._connect(create=False)
        if conn is None:
            return []
        clauses = ["workspace_root = ?"]
        params: list[object] = [self.workspace_key]
        if query:
            clauses.append("(LOWER(name) LIKE ? OR LOWER(qualified_name) LIKE ?)")
            pat = f"%{query.lower()}%"
            params.extend([pat, pat])
        if kind:
            clauses.append("kind = ?")
            params.append(kind.value)
        if file_path:
            clauses.append("file_path = ?")
            params.append(file_path)
        sql = (
            "SELECT symbol_id, file_path, name, qualified_name, kind, start_line, end_line, "
            "signature, parameters_json, return_annotation, visibility, is_async, parent_symbol, "
            "base_classes_json, interfaces_json, decorators_json "
            f"FROM symbols WHERE {' AND '.join(clauses)} "
            "ORDER BY file_path, start_line LIMIT ?"
        )
        params.append(limit)
        with conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        conn.close()
        return [
            IndexedSymbol(
                symbol_id=r[0],
                file_path=r[1],
                name=r[2],
                qualified_name=r[3],
                kind=IndexedSymbolKind(r[4]),
                start_line=r[5],
                end_line=r[6],
                signature=r[7],
                parameters=json.loads(r[8]),
                return_annotation=r[9],
                visibility=r[10],
                is_async=bool(r[11]),
                parent_symbol=r[12],
                base_classes=json.loads(r[13]),
                interfaces=json.loads(r[14]),
                decorators=json.loads(r[15]),
            )
            for r in rows
        ]

    def get_imports(self, *, source_file: str | None = None) -> list[ImportRecord]:
        conn = self._connect(create=False)
        if conn is None:
            return []
        clauses = ["workspace_root = ?"]
        params: list[object] = [self.workspace_key]
        if source_file:
            clauses.append("source_file = ?")
            params.append(source_file)
        with conn:
            rows = conn.execute(
                "SELECT import_id, source_file, imported_module, imported_symbol, alias, "
                "is_relative, line_number, resolved_target_file, resolution_status "
                f"FROM imports WHERE {' AND '.join(clauses)} ORDER BY source_file, line_number",
                tuple(params),
            ).fetchall()
        conn.close()
        return [
            ImportRecord(
                import_id=r[0],
                source_file=r[1],
                imported_module=r[2],
                imported_symbol=r[3],
                alias=r[4],
                is_relative=bool(r[5]),
                line_number=r[6],
                resolved_target_file=r[7],
                resolution_status=ImportResolutionStatus(r[8]),
            )
            for r in rows
        ]

    def find_references(self, symbol_name: str) -> list[SymbolReference]:
        conn = self._connect(create=False)
        if conn is None:
            return []
        with conn:
            rows = conn.execute(
                "SELECT reference_id, file_path, line_number, symbol_name, enclosing_symbol, "
                "reference_kind, target_symbol_id "
                "FROM symbol_references WHERE workspace_root = ? AND symbol_name = ? "
                "ORDER BY file_path, line_number",
                (self.workspace_key, symbol_name),
            ).fetchall()
        conn.close()
        return [
            SymbolReference(
                reference_id=r[0],
                file_path=r[1],
                line_number=r[2],
                symbol_name=r[3],
                enclosing_symbol=r[4],
                reference_kind=r[5],
                target_symbol_id=r[6],
            )
            for r in rows
        ]

    def find_callers(
        self, symbol_name: str, *, target_file: str | None = None
    ) -> list[CallRelationship]:
        conn = self._connect(create=False)
        if conn is None:
            return []
        clauses = ["workspace_root = ?", "(target_symbol = ? OR called_expression = ? OR called_expression LIKE ?)"]
        params: list[object] = [self.workspace_key, symbol_name, symbol_name, f"%.{symbol_name}"]
        if target_file:
            clauses.append("(target_file = ? OR target_file IS NULL)")
            params.append(target_file)
        with conn:
            rows = conn.execute(
                "SELECT call_id, caller_symbol, caller_symbol_id, caller_file, caller_line, "
                "called_expression, target_symbol, target_symbol_id, target_file, "
                "resolution_method, confidence, resolution_status "
                f"FROM call_relationships WHERE {' AND '.join(clauses)} ORDER BY caller_file, caller_line",
                tuple(params),
            ).fetchall()
        conn.close()
        return self._rows_to_calls(rows)

    def find_callees(
        self, caller_symbol: str, *, caller_file: str | None = None
    ) -> list[CallRelationship]:
        conn = self._connect(create=False)
        if conn is None:
            return []
        clauses = ["workspace_root = ?", "caller_symbol = ?"]
        params: list[object] = [self.workspace_key, caller_symbol]
        if caller_file:
            clauses.append("caller_file = ?")
            params.append(caller_file)
        with conn:
            rows = conn.execute(
                "SELECT call_id, caller_symbol, caller_symbol_id, caller_file, caller_line, "
                "called_expression, target_symbol, target_symbol_id, target_file, "
                "resolution_method, confidence, resolution_status "
                f"FROM call_relationships WHERE {' AND '.join(clauses)} ORDER BY caller_line",
                tuple(params),
            ).fetchall()
        conn.close()
        return self._rows_to_calls(rows)

    def find_routes(
        self, *, path_filter: str | None = None, method_filter: str | None = None
    ) -> list[ApiRouteRecord]:
        conn = self._connect(create=False)
        if conn is None:
            return []
        clauses = ["workspace_root = ?"]
        params: list[object] = [self.workspace_key]
        if path_filter:
            clauses.append("LOWER(route_path) LIKE ?")
            params.append(f"%{path_filter.lower()}%")
        if method_filter:
            clauses.append("http_method = ?")
            params.append(method_filter.upper())
        with conn:
            rows = conn.execute(
                "SELECT route_id, http_method, route_path, file_path, line_number, "
                "handler_name, handler_symbol_id, controller_class, middleware_json, "
                "router_name, framework, resolution_status "
                f"FROM api_routes WHERE {' AND '.join(clauses)} ORDER BY file_path, line_number",
                tuple(params),
            ).fetchall()
        conn.close()
        return [
            ApiRouteRecord(
                route_id=r[0],
                http_method=r[1],
                route_path=r[2],
                file_path=r[3],
                line_number=r[4],
                handler_name=r[5],
                handler_symbol_id=r[6],
                controller_class=r[7],
                middleware=json.loads(r[8]),
                router_name=r[9],
                framework=r[10],
                resolution_status=RouteResolutionStatus(r[11]),
            )
            for r in rows
        ]

    def get_parser_errors(self) -> list[ParserErrorRecord]:
        conn = self._connect(create=False)
        if conn is None:
            return []
        with conn:
            rows = conn.execute(
                "SELECT file_path, parser_type, error_message, recorded_at "
                "FROM parser_errors WHERE workspace_root = ? ORDER BY file_path",
                (self.workspace_key,),
            ).fetchall()
        conn.close()
        return [
            ParserErrorRecord(
                file_path=r[0],
                parser_type=r[1],
                error_message=r[2],
                recorded_at=r[3],
            )
            for r in rows
        ]

    @staticmethod
    def _rows_to_calls(rows: list[tuple[object, ...]]) -> list[CallRelationship]:
        return [
            CallRelationship(
                call_id=str(r[0]),
                caller_symbol=str(r[1]),
                caller_symbol_id=str(r[2]) if r[2] is not None else None,
                caller_file=str(r[3]),
                caller_line=int(r[4]),  # type: ignore[arg-type]
                called_expression=str(r[5]),
                target_symbol=str(r[6]) if r[6] is not None else None,
                target_symbol_id=str(r[7]) if r[7] is not None else None,
                target_file=str(r[8]) if r[8] is not None else None,
                resolution_method=str(r[9]),  # type: ignore[arg-type]
                confidence=float(r[10]),  # type: ignore[arg-type]
                resolution_status=CallResolutionStatus(str(r[11])),
            )
            for r in rows
        ]
