"""Language-aware static relationship, route, and call-flow analyzer."""

from __future__ import annotations

import ast
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from ewwgravity.agents.explorer_models import ExplorerConfig
from ewwgravity.context_engine.file_inspector import detect_language
from ewwgravity.context_engine.file_reader import (
    detect_file_encoding,
    safe_resolve_workspace_file,
)
from ewwgravity.context_engine.investigation.models import (
    CodeRelationship,
    EvidenceItem,
    EvidenceType,
    RouteMatch,
)

_MAX_ANALYZE_BYTES = 1_500_000

_PY_ROUTE_DECORATOR_RE = re.compile(
    r"^\s*@\s*([A-Za-z_][A-Za-z0-9_.]*)\.(get|post|put|patch|delete|options|head|route|api_route)\(\s*['\"]([^'\"]*)['\"](.*)",
    re.IGNORECASE,
)
_JS_ROUTE_RE = re.compile(
    r"\b[A-Za-z_$][A-Za-z0-9_$]*\.(get|post|put|patch|delete|all|use)\(\s*['\"]([^'\"]+)['\"]\s*,\s*(.+)",
    re.IGNORECASE,
)
_JAVA_ROUTE_RE = re.compile(
    r"@\s*(GetMapping|PostMapping|PutMapping|PatchMapping|DeleteMapping|RequestMapping)\(\s*(?:value\s*=\s*)?['\"]([^'\"]+)['\"]",
    re.IGNORECASE,
)
_GO_ROUTE_RE = re.compile(
    r"\b[A-Za-z_][A-Za-z0-9_]*\.(GET|POST|PUT|PATCH|DELETE|HandleFunc)\(\s*['\"]([^'\"]+)['\"]\s*,\s*([A-Za-z0-9_.*]+)",
)

_AUTH_KEYWORDS = (
    "auth",
    "authenticate",
    "authorize",
    "permission",
    "role",
    "admin",
    "jwt",
    "token",
    "auth_session",
    "user_session",
    "require_",
    "verify_",
    "current_user",
    "middleware",
    "depends",
)
_DB_KEYWORDS = (
    "db.",
    "database",
    "session.",
    "cursor",
    "execute(",
    "executemany",
    "select(",
    "insert(",
    "update(",
    "delete(",
    "commit(",
    "rollback(",
    "repository",
    "repo.",
    ".query(",
    ".save(",
    ".create(",
    "prisma.",
    "mongoose",
    "sqlalchemy",
    "sqlite3",
)
_SERVICE_KEYWORDS = (
    "service",
    "_svc",
    "manager.",
    "processor",
    "usecase",
    "handler",
)
_ERROR_KEYWORDS = (
    "httpexception",
    "raise ",
    "except ",
    "catch ",
    "throw ",
    "abort(",
    "status_code",
    "error",
)
_RESPONSE_KEYWORDS = (
    "return ",
    "jsonresponse",
    "response(",
    "jsonify",
    "res.json",
    "res.status",
    "serialize",
    "model_dump",
)


@dataclass
class FileAnalysisArtifacts:
    """Extracted routes, calls, imports, and layer evidence for a single file."""

    relative_path: str
    language: str
    definitions: list[tuple[str, int, int, str]] = field(default_factory=list)
    imports: list[tuple[str, str | None, int]] = field(default_factory=list)
    routes: list[RouteMatch] = field(default_factory=list)
    relationships: list[CodeRelationship] = field(default_factory=list)
    indirect_references: list[tuple[str, int, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class RelationshipAnalyzer:
    """Extracts AST (Python) and heuristic (other languages) code relationships safely."""

    def __init__(self, config: ExplorerConfig | None = None) -> None:
        self.config = config or ExplorerConfig()

    def analyze_file(
        self, workspace_root: Path | str, relative_path: str
    ) -> FileAnalysisArtifacts | None:
        """Inspect definitions, imports, routes, and calls without executing code."""
        root = Path(workspace_root).resolve()
        try:
            resolved = safe_resolve_workspace_file(
                root, relative_path, config=self.config
            )
        except Exception:  # noqa: BLE001
            return None

        if resolved.stat().st_size > _MAX_ANALYZE_BYTES:
            return FileAnalysisArtifacts(
                relative_path=relative_path,
                language=detect_language(resolved),
                warnings=[
                    f"Skipped full relationship scan for oversized file '{relative_path}'."
                ],
            )

        encoding, is_bin = detect_file_encoding(resolved)
        if is_bin:
            return None

        language = detect_language(resolved)
        text = resolved.read_text(encoding=encoding, errors="replace")
        lines = text.splitlines()

        if language == "Python":
            artifacts = self._analyze_python(relative_path, text, lines)
            if artifacts is not None:
                return artifacts

        return self._analyze_heuristic(relative_path, language, lines)

    def _analyze_python(
        self, relative_path: str, source: str, lines: list[str]
    ) -> FileAnalysisArtifacts | None:
        """Use Python's ast module safely for Python source files."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(source, filename=relative_path)
        except SyntaxError:
            return None

        artifacts = FileAnalysisArtifacts(
            relative_path=relative_path, language="Python"
        )
        alias_map: dict[str, str] = {}
        router_prefixes = self._extract_python_router_prefixes(tree)

        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    alias_map[bound] = alias.name
                    artifacts.imports.append((alias.name, None, node.lineno))
                    artifacts.relationships.append(
                        CodeRelationship(
                            source_file=relative_path,
                            source_symbol="<module>",
                            target_symbol=alias.name,
                            relationship_type="imports",
                            start_line=node.lineno,
                            end_line=node.end_lineno or node.lineno,
                            confirmed=True,
                        )
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for alias in node.names:
                    bound = alias.asname or alias.name
                    alias_map[bound] = f"{mod}.{alias.name}" if mod else alias.name
                    artifacts.imports.append((mod, alias.name, node.lineno))
                    artifacts.relationships.append(
                        CodeRelationship(
                            source_file=relative_path,
                            source_symbol="<module>",
                            target_file=None,
                            target_symbol=alias.name,
                            relationship_type="imports",
                            start_line=node.lineno,
                            end_line=node.end_lineno or node.lineno,
                            confirmed=True,
                        )
                    )
            elif isinstance(node, ast.ClassDef):
                end_ln = node.end_lineno or node.lineno
                artifacts.definitions.append(("class", node.lineno, end_ln, node.name))
                for base in node.bases:
                    base_name = self._expr_name(base)
                    if base_name:
                        artifacts.relationships.append(
                            CodeRelationship(
                                source_file=relative_path,
                                source_symbol=node.name,
                                target_symbol=base_name,
                                relationship_type="inherits",
                                start_line=node.lineno,
                                end_line=node.lineno,
                                confirmed=True,
                            )
                        )
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        qual = f"{node.name}.{child.name}"
                        self._extract_python_callable(
                            relative_path,
                            child,
                            qual,
                            lines,
                            artifacts,
                            router_prefixes=router_prefixes,
                        )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._extract_python_callable(
                    relative_path,
                    node,
                    node.name,
                    lines,
                    artifacts,
                    router_prefixes=router_prefixes,
                )

        # Also catch module-level calls (e.g. if __name__ == "__main__": main() or router registration)
        self._walk_calls_in_body(
            relative_path=relative_path,
            body=[
                stmt
                for stmt in tree.body
                if not isinstance(
                    stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                )
            ],
            caller_name="<module>",
            artifacts=artifacts,
            condition_stack=[],
        )

        return artifacts

    @staticmethod
    def _extract_python_router_prefixes(tree: ast.Module) -> dict[str, str]:
        """Extract FastAPI APIRouter / Flask Blueprint variable prefixes defined in module scope."""
        prefixes: dict[str, str] = {}
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            call = node.value
            if not isinstance(call, ast.Call):
                continue
            ctor_name = ""
            if isinstance(call.func, ast.Name):
                ctor_name = call.func.id
            elif isinstance(call.func, ast.Attribute):
                ctor_name = call.func.attr
            if ctor_name not in {"APIRouter", "Blueprint"}:
                continue
            prefix_val = ""
            for kw in call.keywords:
                if kw.arg in {"prefix", "url_prefix"} and isinstance(
                    kw.value, ast.Constant
                ) and isinstance(kw.value.value, str):
                    prefix_val = kw.value.value
                    break
            if not prefix_val:
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    prefixes[target.id] = prefix_val.rstrip("/")
        return prefixes

    @staticmethod
    def _combine_route_path(prefix: str, path: str) -> str:
        """Join a router prefix and decorator subpath cleanly."""
        clean_prefix = prefix.rstrip("/")
        clean_path = path.strip()
        if not clean_prefix:
            return clean_path or "/"
        if not clean_path or clean_path == "/":
            return clean_prefix or "/"
        return f"{clean_prefix}/{clean_path.lstrip('/')}"

    def _extract_python_callable(
        self,
        relative_path: str,
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        qual_name: str,
        lines: list[str],
        artifacts: FileAnalysisArtifacts,
        *,
        router_prefixes: dict[str, str] | None = None,
    ) -> None:
        end_ln = fn_node.end_lineno or fn_node.lineno
        kind = "async_function" if isinstance(fn_node, ast.AsyncFunctionDef) else "function"
        artifacts.definitions.append((kind, fn_node.lineno, end_ln, qual_name))

        # Inspect decorators for routes or framework/background tasks
        deps_found: list[str] = []
        for arg in fn_node.args.defaults:
            default_src = ast.unparse(arg) if hasattr(ast, "unparse") else ""
            if "Depends" in default_src or "Security" in default_src:
                deps_found.append(default_src[:80])

        prefixes = router_prefixes or {}
        for dec in fn_node.decorator_list:
            dec_src = ast.unparse(dec) if hasattr(ast, "unparse") else ""
            dec_match = _PY_ROUTE_DECORATOR_RE.match("@" + dec_src)
            if dec_match:
                router_var = dec_match.group(1).split(".")[0]
                method = dec_match.group(2).upper()
                tail = dec_match.group(4)
                if method == "ROUTE":
                    m_search = re.search(r"methods\s*=\s*\[([^\]]+)\]", tail or dec_src)
                    method = (
                        m_search.group(1).replace("'", "").replace('"', "").strip().upper()
                        if m_search
                        else "ANY"
                    )
                raw_path = dec_match.group(3)
                path_val = self._combine_route_path(prefixes.get(router_var, ""), raw_path)
                artifacts.routes.append(
                    RouteMatch(
                        relative_path=relative_path,
                        start_line=dec.lineno,
                        end_line=end_ln,
                        http_method=method,
                        endpoint_path=path_val,
                        handler_name=qual_name,
                        middleware_or_deps=deps_found,
                        framework_hint="python_web",
                    )
                )
                artifacts.relationships.append(
                    CodeRelationship(
                        source_file=relative_path,
                        source_symbol=f"{method} {path_val}",
                        target_file=relative_path,
                        target_symbol=qual_name,
                        relationship_type="routes_to",
                        start_line=dec.lineno,
                        end_line=end_ln,
                        confirmed=True,
                    )
                )
            elif any(
                hint in dec_src.lower()
                for hint in ("task", "schedule", "cron", "on_event", "callback", "hook")
            ):
                artifacts.indirect_references.append(
                    (qual_name, dec.lineno, f"Decorator registration: @{dec_src[:100]}")
                )

        # Inspect function body calls with conditional awareness
        self._walk_calls_in_body(
            relative_path=relative_path,
            body=fn_node.body,
            caller_name=qual_name,
            artifacts=artifacts,
            condition_stack=[],
        )

    def _walk_calls_in_body(
        self,
        *,
        relative_path: str,
        body: list[ast.stmt],
        caller_name: str,
        artifacts: FileAnalysisArtifacts,
        condition_stack: list[str],
    ) -> None:
        for stmt in body:
            if isinstance(stmt, ast.If):
                cond = ast.unparse(stmt.test)[:90] if hasattr(ast, "unparse") else "if"
                self._extract_calls_from_exprs(
                    relative_path, stmt.test, caller_name, artifacts, condition_stack
                )
                self._walk_calls_in_body(
                    relative_path=relative_path,
                    body=stmt.body,
                    caller_name=caller_name,
                    artifacts=artifacts,
                    condition_stack=[*condition_stack, cond],
                )
                if stmt.orelse:
                    self._walk_calls_in_body(
                        relative_path=relative_path,
                        body=stmt.orelse,
                        caller_name=caller_name,
                        artifacts=artifacts,
                        condition_stack=[*condition_stack, f"not ({cond})"],
                    )
            elif isinstance(stmt, ast.Try):
                self._walk_calls_in_body(
                    relative_path=relative_path,
                    body=stmt.body,
                    caller_name=caller_name,
                    artifacts=artifacts,
                    condition_stack=condition_stack,
                )
                for handler in stmt.handlers:
                    self._walk_calls_in_body(
                        relative_path=relative_path,
                        body=handler.body,
                        caller_name=caller_name,
                        artifacts=artifacts,
                        condition_stack=[*condition_stack, "except"],
                    )
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
                inner = getattr(stmt, "body", [])
                self._walk_calls_in_body(
                    relative_path=relative_path,
                    body=inner,
                    caller_name=caller_name,
                    artifacts=artifacts,
                    condition_stack=condition_stack,
                )
            else:
                self._extract_calls_from_exprs(
                    relative_path, stmt, caller_name, artifacts, condition_stack
                )

    def _extract_calls_from_exprs(
        self,
        relative_path: str,
        node: ast.AST,
        caller_name: str,
        artifacts: FileAnalysisArtifacts,
        condition_stack: list[str],
    ) -> None:
        is_test_caller = caller_name.startswith("test_") or "/test" in relative_path.lower()
        cond_text = " and ".join(condition_stack) if condition_stack else None

        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                callee = self._expr_name(child.func)
                if not callee:
                    continue
                short_name = callee.split(".")[-1]
                rel_type: str = "calls"
                if is_test_caller:
                    rel_type = "tests"
                elif any(tok in callee.lower() for tok in ("repo", "db", "session", "cursor", "execute")):
                    rel_type = "queries_db"
                elif any(tok in callee.lower() for tok in ("service", "svc")):
                    rel_type = "delegates_to_service"

                artifacts.relationships.append(
                    CodeRelationship(
                        source_file=relative_path,
                        source_symbol=caller_name,
                        target_symbol=callee,
                        relationship_type=rel_type,  # type: ignore[arg-type]
                        start_line=getattr(child, "lineno", 1),
                        end_line=getattr(child, "end_lineno", getattr(child, "lineno", 1))
                        or getattr(child, "lineno", 1),
                        conditional=bool(cond_text),
                        condition_summary=cond_text,
                        confirmed=True,
                    )
                )

                # Detect indirect dispatch or callbacks passed as arguments (e.g. add_task(fn))
                if short_name in {"add_task", "submit", "apply_async", "delay", "register", "getattr"}:
                    for arg in child.args:
                        arg_name = self._expr_name(arg)
                        if arg_name:
                            artifacts.indirect_references.append(
                                (
                                    arg_name,
                                    getattr(child, "lineno", 1),
                                    f"Passed to callback/dispatcher `{callee}(...)` in `{caller_name}`",
                                )
                            )

    def _analyze_heuristic(
        self, relative_path: str, language: str, lines: list[str]
    ) -> FileAnalysisArtifacts:
        """Best-effort static relationship & route inspection for non-Python files."""
        artifacts = FileAnalysisArtifacts(
            relative_path=relative_path,
            language=language,
            warnings=[
                f"Analyzed '{relative_path}' ({language}) using best-effort pattern matching (non-Python AST)."
            ],
        )

        for idx, line in enumerate(lines, start=1):
            js_m = _JS_ROUTE_RE.search(line)
            if js_m:
                method = js_m.group(1).upper()
                ep = js_m.group(2)
                rest = js_m.group(3)
                parts = [p.strip().split(")")[0] for p in rest.split(",")]
                handler = parts[-1] if parts else None
                mws = [p for p in parts[:-1] if p and not p.startswith("(")]
                artifacts.routes.append(
                    RouteMatch(
                        relative_path=relative_path,
                        start_line=idx,
                        end_line=min(len(lines), idx + 20),
                        http_method=method,
                        endpoint_path=ep,
                        handler_name=handler,
                        middleware_or_deps=mws,
                        framework_hint="js_ts",
                    )
                )
            java_m = _JAVA_ROUTE_RE.search(line)
            if java_m:
                raw_method = java_m.group(1).upper().replace("MAPPING", "")
                method = "ANY" if raw_method == "REQUEST" else raw_method
                ep = java_m.group(2)
                artifacts.routes.append(
                    RouteMatch(
                        relative_path=relative_path,
                        start_line=idx,
                        end_line=min(len(lines), idx + 20),
                        http_method=method,
                        endpoint_path=ep,
                        framework_hint="java_spring",
                    )
                )
            go_m = _GO_ROUTE_RE.search(line)
            if go_m:
                method = go_m.group(1).upper()
                artifacts.routes.append(
                    RouteMatch(
                        relative_path=relative_path,
                        start_line=idx,
                        end_line=min(len(lines), idx + 15),
                        http_method=method,
                        endpoint_path=go_m.group(2),
                        handler_name=go_m.group(3),
                        framework_hint="go",
                    )
                )

            # Collect function call patterns heuristically
            for call_match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_.]*)\s*\(", line):
                target = call_match.group(1)
                if target in {"if", "for", "while", "switch", "catch", "return", "function"}:
                    continue
                artifacts.relationships.append(
                    CodeRelationship(
                        source_file=relative_path,
                        source_symbol="<module>",
                        target_symbol=target,
                        relationship_type="calls",
                        start_line=idx,
                        end_line=idx,
                        confirmed=False,
                    )
                )

        return artifacts

    @staticmethod
    def classify_line_evidence_type(line_text: str) -> EvidenceType | None:
        """Classify architectural layer of a source line conservatively."""
        stripped = line_text.strip()
        if not stripped or stripped.startswith(("#", "//", "/*", "*", '"""', "'''", "from ", "import ")):
            return None
        low = stripped.lower()
        if any(k in low for k in _AUTH_KEYWORDS):
            return EvidenceType.MIDDLEWARE
        if any(k in low for k in _DB_KEYWORDS):
            return EvidenceType.DATABASE_OPERATION
        if any(k in low for k in _ERROR_KEYWORDS):
            return EvidenceType.ERROR_HANDLER
        if any(k in low for k in _SERVICE_KEYWORDS):
            return EvidenceType.SERVICE_CALL
        if any(k in low for k in _RESPONSE_KEYWORDS):
            return EvidenceType.RESPONSE
        if low.startswith(("if ", "elif ", "else:", "match ")):
            return EvidenceType.CONDITION
        return None

    @staticmethod
    def make_evidence(
        *,
        evidence_id: str,
        relative_path: str,
        start_line: int,
        end_line: int,
        lines: list[str],
        symbol_name: str | None,
        evidence_type: EvidenceType,
        reason: str,
        confidence: float = 0.95,
        confirmed: bool = True,
    ) -> EvidenceItem:
        """Build an EvidenceItem from bounded numbered lines."""
        lo = max(1, start_line)
        hi = min(len(lines), max(lo, end_line))
        snippet = "\n".join(
            f"{ln:>5} | {lines[ln - 1]}" for ln in range(lo, min(hi, lo + 85) + 1)
        )
        return EvidenceItem(
            evidence_id=evidence_id,
            relative_path=relative_path,
            start_line=lo,
            end_line=hi,
            symbol_name=symbol_name,
            evidence_type=evidence_type,
            excerpt=snippet,
            reason=reason,
            confidence=confidence,
            verified=False,
            verification_status="confirmed" if confirmed else "inferred",
        )

    @staticmethod
    def _expr_name(expr: ast.AST) -> str | None:
        if isinstance(expr, ast.Name):
            return expr.id
        if isinstance(expr, ast.Attribute):
            parent = RelationshipAnalyzer._expr_name(expr.value)
            return f"{parent}.{expr.attr}" if parent else expr.attr
        return None
