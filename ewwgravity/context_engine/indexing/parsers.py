"""Language-aware AST and structured parsers for repository indexing."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import re
import sys
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

from ewwgravity.context_engine.file_reader import detect_file_encoding
from ewwgravity.context_engine.indexing.file_discovery import DiscoveredFile
from ewwgravity.context_engine.indexing.models import (
    ApiRouteRecord,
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
    RouteResolutionStatus,
    SymbolReference,
)


def make_stable_id(prefix: str, *parts: object) -> str:
    """Create a deterministic identifier scoped cleanly by parts."""
    digest = hashlib.sha256(
        "::".join(str(p) for p in parts).encode("utf-8")
    ).hexdigest()[:16]
    return f"{prefix}-{digest}"


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


class BaseLanguageParser(ABC):
    """Abstract base for workspace-safe language parsers."""

    parser_type: str = "base"
    supported_languages: frozenset[str] = frozenset()

    @abstractmethod
    def parse(
        self,
        workspace_root: Path,
        discovered: DiscoveredFile,
        all_workspace_files: set[str],
        config: IndexConfig,
    ) -> ParsedFileBundle:
        """Parse one file and return extracted symbols, imports, calls, and routes."""


class PythonASTParser(BaseLanguageParser):
    """Python structural parser using stdlib ast with safe SyntaxError fallback."""

    parser_type = "python_ast"
    supported_languages = frozenset({"Python"})

    _ROUTE_DEC_RE = re.compile(
        r"^[A-Za-z_][A-Za-z0-9_.]*\.(get|post|put|patch|delete|options|head|route|api_route)\(\s*['\"]([^'\"]+)['\"](.*)",
        re.IGNORECASE | re.DOTALL,
    )
    _DJANGO_PATH_RE = re.compile(
        r"\b(?:path|re_path)\(\s*['\"]([^'\"]*)['\"]\s*,\s*([A-Za-z_][A-Za-z0-9_.]*)"
    )

    def parse(
        self,
        workspace_root: Path,
        discovered: DiscoveredFile,
        all_workspace_files: set[str],
        config: IndexConfig,
    ) -> ParsedFileBundle:
        rel = discovered.relative_path
        resolved = workspace_root / rel
        file_rec = IndexedFileRecord(
            file_id=make_stable_id("file", str(workspace_root), rel),
            workspace_root=str(workspace_root),
            relative_path=rel,
            extension=discovered.extension,
            language="Python",
            size_bytes=discovered.size_bytes,
            modified_timestamp=discovered.modified_timestamp,
            content_hash=discovered.content_hash,
            last_indexed_at=_now_iso(),
            parser_type=self.parser_type,
            parser_version=config.parser_version,
            status=IndexStatus.INDEXED,
        )

        encoding, is_bin = detect_file_encoding(resolved)
        if is_bin:
            file_rec.status = IndexStatus.SKIPPED
            file_rec.error_message = "Binary content detected in .py file."
            return ParsedFileBundle(file_record=file_rec)

        text = resolved.read_text(encoding=encoding, errors="replace")
        lines = text.splitlines()

        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError as exc:
            msg = f"SyntaxError at line {exc.lineno}: {exc.msg}"
            file_rec.status = IndexStatus.PARTIAL
            file_rec.error_message = msg
            err_rec = ParserErrorRecord(
                file_path=rel,
                parser_type=self.parser_type,
                error_message=msg,
                recorded_at=_now_iso(),
            )
            fallback_syms = self._fallback_python_symbols(rel, lines)
            return ParsedFileBundle(
                file_record=file_rec,
                symbols=fallback_syms,
                errors=[err_rec],
            )

        bundle = ParsedFileBundle(file_record=file_rec)
        # Register module symbol itself
        bundle.symbols.append(
            IndexedSymbol(
                symbol_id=make_stable_id("sym", rel, "<module>", "module", 1),
                file_path=rel,
                name=Path(rel).stem,
                qualified_name=rel.removesuffix(".py").replace("/", "."),
                kind=IndexedSymbolKind.MODULE,
                start_line=1,
                end_line=max(1, len(lines)),
            )
        )

        router_prefix = self._detect_router_prefix(tree)
        self._visit_block(
            body=tree.body,
            rel=rel,
            lines=lines,
            scope_parts=[],
            in_class=False,
            all_files=all_workspace_files,
            router_prefix=router_prefix,
            bundle=bundle,
        )
        self._extract_django_urlpatterns(text, lines, rel, bundle)
        return bundle

    def _visit_block(
        self,
        *,
        body: list[ast.stmt],
        rel: str,
        lines: list[str],
        scope_parts: list[str],
        in_class: bool,
        all_files: set[str],
        router_prefix: str,
        bundle: ParsedFileBundle,
    ) -> None:
        for node in body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self._record_import(
                        bundle=bundle,
                        rel=rel,
                        module=alias.name,
                        sym=None,
                        alias=alias.asname,
                        is_relative=False,
                        lineno=node.lineno,
                        all_files=all_files,
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                is_rel = node.level > 0
                for alias in node.names:
                    self._record_import(
                        bundle=bundle,
                        rel=rel,
                        module=mod,
                        sym=alias.name,
                        alias=alias.asname,
                        is_relative=is_rel,
                        lineno=node.lineno,
                        all_files=all_files,
                        level=node.level,
                    )
            elif isinstance(node, ast.ClassDef):
                qual = ".".join([*scope_parts, node.name])
                end_ln = node.end_lineno or node.lineno
                bases = [self._expr_name(b) for b in node.bases if self._expr_name(b)]
                decs = [ast.unparse(d)[:100] for d in node.decorator_list]
                bundle.symbols.append(
                    IndexedSymbol(
                        symbol_id=make_stable_id("sym", rel, qual, "class", node.lineno),
                        file_path=rel,
                        name=node.name,
                        qualified_name=qual,
                        kind=IndexedSymbolKind.CLASS,
                        start_line=node.lineno,
                        end_line=end_ln,
                        signature=self._line_at(lines, node.lineno),
                        visibility=self._python_visibility(node.name),
                        parent_symbol=".".join(scope_parts) if scope_parts else None,
                        base_classes=bases,
                        decorators=decs,
                    )
                )
                self._visit_block(
                    body=node.body,
                    rel=rel,
                    lines=lines,
                    scope_parts=[*scope_parts, node.name],
                    in_class=True,
                    all_files=all_files,
                    router_prefix=router_prefix,
                    bundle=bundle,
                )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = ".".join([*scope_parts, node.name])
                end_ln = node.end_lineno or node.lineno
                is_async = isinstance(node, ast.AsyncFunctionDef)
                decs = [ast.unparse(d)[:120] for d in node.decorator_list]
                is_prop = any(d.endswith("property") or d == "property" for d in decs)
                if in_class:
                    kind = (
                        IndexedSymbolKind.PROPERTY
                        if is_prop
                        else IndexedSymbolKind.METHOD
                    )
                else:
                    kind = (
                        IndexedSymbolKind.ASYNC_FUNCTION
                        if is_async
                        else IndexedSymbolKind.FUNCTION
                    )
                params = self._extract_params(node.args)
                ret_ann = ast.unparse(node.returns) if node.returns else None
                sym_id = make_stable_id("sym", rel, qual, kind.value, node.lineno)
                bundle.symbols.append(
                    IndexedSymbol(
                        symbol_id=sym_id,
                        file_path=rel,
                        name=node.name,
                        qualified_name=qual,
                        kind=kind,
                        start_line=node.lineno,
                        end_line=end_ln,
                        signature=self._line_at(lines, node.lineno),
                        parameters=params,
                        return_annotation=ret_ann,
                        visibility=self._python_visibility(node.name),
                        is_async=is_async,
                        parent_symbol=".".join(scope_parts) if scope_parts else None,
                        decorators=decs,
                    )
                )
                self._extract_python_decorator_routes(
                    node=node,
                    qual=qual,
                    sym_id=sym_id,
                    rel=rel,
                    decs=decs,
                    parent_class=".".join(scope_parts) if in_class else None,
                    router_prefix=router_prefix,
                    bundle=bundle,
                )
                self._extract_calls_and_refs(
                    body=node.body,
                    rel=rel,
                    caller_qual=qual,
                    caller_sym_id=sym_id,
                    bundle=bundle,
                    all_files=all_files,
                )
                # Extract nested classes and functions cleanly
                nested_defs = [
                    stmt
                    for stmt in node.body
                    if isinstance(
                        stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                    )
                ]
                if nested_defs:
                    self._visit_block(
                        body=nested_defs,
                        rel=rel,
                        lines=lines,
                        scope_parts=[*scope_parts, node.name],
                        in_class=False,
                        all_files=all_files,
                        router_prefix=router_prefix,
                        bundle=bundle,
                    )
            elif isinstance(node, ast.Assign) and not scope_parts:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        kind = (
                            IndexedSymbolKind.CONSTANT
                            if target.id.isupper()
                            else IndexedSymbolKind.VARIABLE
                        )
                        bundle.symbols.append(
                            IndexedSymbol(
                                symbol_id=make_stable_id(
                                    "sym", rel, target.id, kind.value, node.lineno
                                ),
                                file_path=rel,
                                name=target.id,
                                qualified_name=target.id,
                                kind=kind,
                                start_line=node.lineno,
                                end_line=node.end_lineno or node.lineno,
                                signature=self._line_at(lines, node.lineno),
                                visibility=self._python_visibility(target.id),
                            )
                        )
                self._extract_calls_and_refs(
                    body=[node],
                    rel=rel,
                    caller_qual="<module>",
                    caller_sym_id=None,
                    bundle=bundle,
                    all_files=all_files,
                )
            elif hasattr(ast, "TypeAlias") and isinstance(node, ast.TypeAlias) and not scope_parts:
                name = node.name.id
                bundle.symbols.append(
                    IndexedSymbol(
                        symbol_id=make_stable_id(
                            "sym", rel, name, "type_alias", node.lineno
                        ),
                        file_path=rel,
                        name=name,
                        qualified_name=name,
                        kind=IndexedSymbolKind.TYPE_ALIAS,
                        start_line=node.lineno,
                        end_line=node.end_lineno or node.lineno,
                        signature=self._line_at(lines, node.lineno),
                    )
                )
            elif not scope_parts:
                # Top-level statements (e.g., module calls, if __name__ == '__main__')
                self._extract_calls_and_refs(
                    body=[node],
                    rel=rel,
                    caller_qual="<module>",
                    caller_sym_id=None,
                    bundle=bundle,
                    all_files=all_files,
                )

    def _extract_calls_and_refs(
        self,
        *,
        body: list[ast.stmt],
        rel: str,
        caller_qual: str,
        caller_sym_id: str | None,
        bundle: ParsedFileBundle,
        all_files: set[str],
    ) -> None:
        for stmt in body:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call):
                    called = self._expr_name(sub.func)
                    if not called:
                        continue
                    ln = getattr(sub, "lineno", 1)
                    is_dyn = called in {
                        "getattr",
                        "__import__",
                        "importlib.import_module",
                    }
                    if called in {"__import__", "importlib.import_module"}:
                        mod_arg = (
                            sub.args[0].value
                            if sub.args
                            and isinstance(sub.args[0], ast.Constant)
                            and isinstance(sub.args[0].value, str)
                            else "<dynamic>"
                        )
                        bundle.imports.append(
                            ImportRecord(
                                import_id=make_stable_id("imp", rel, mod_arg, ln),
                                source_file=rel,
                                imported_module=mod_arg,
                                line_number=ln,
                                resolution_status=ImportResolutionStatus.DYNAMIC,
                            )
                        )
                    bundle.raw_calls.append(
                        RawCallCandidate(
                            caller_symbol=caller_qual,
                            caller_symbol_id=caller_sym_id,
                            caller_file=rel,
                            caller_line=ln,
                            called_expression=called,
                            is_dynamic=is_dyn,
                        )
                    )
                    bundle.references.append(
                        SymbolReference(
                            reference_id=make_stable_id(
                                "ref", rel, caller_qual, called, ln
                            ),
                            file_path=rel,
                            line_number=ln,
                            symbol_name=called.split(".")[-1],
                            enclosing_symbol=caller_qual,
                            reference_kind="call",
                        )
                    )

    def _extract_python_decorator_routes(
        self,
        *,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        qual: str,
        sym_id: str,
        rel: str,
        decs: list[str],
        parent_class: str | None,
        router_prefix: str,
        bundle: ParsedFileBundle,
    ) -> None:
        deps: list[str] = []
        for default_expr in node.args.defaults:
            txt = ast.unparse(default_expr)
            if "Depends" in txt or "Security" in txt:
                deps.append(txt[:80])

        for dec_expr, dec_str in zip(node.decorator_list, decs, strict=False):
            m = self._ROUTE_DEC_RE.match(dec_str)
            if not m:
                continue
            method = m.group(1).upper()
            raw_path = m.group(2)
            full_path = (
                f"{router_prefix.rstrip('/')}/{raw_path.lstrip('/')}"
                if router_prefix and not raw_path.startswith(router_prefix)
                else raw_path
            )
            router_var = dec_str.split(".", 1)[0]
            framework = "flask" if method == "ROUTE" else "fastapi"
            if method in {"ROUTE", "API_ROUTE"}:
                meth_m = re.search(r"methods\s*=\s*\[([^\]]+)\]", dec_str)
                method = (
                    meth_m.group(1)
                    .replace("'", "")
                    .replace('"', "")
                    .strip()
                    .upper()
                    if meth_m
                    else "GET"
                )
            bundle.routes.append(
                ApiRouteRecord(
                    route_id=make_stable_id(
                        "route", rel, method, full_path, dec_expr.lineno
                    ),
                    http_method=method,
                    route_path=full_path,
                    file_path=rel,
                    line_number=dec_expr.lineno,
                    handler_name=qual,
                    handler_symbol_id=sym_id,
                    controller_class=parent_class,
                    middleware=deps,
                    router_name=router_var,
                    framework=framework,
                    resolution_status=RouteResolutionStatus.RESOLVED,
                )
            )

    def _extract_django_urlpatterns(
        self,
        text: str,
        lines: list[str],
        rel: str,
        bundle: ParsedFileBundle,
    ) -> None:
        if "urlpatterns" not in text:
            return
        for idx, line in enumerate(lines, start=1):
            m = self._DJANGO_PATH_RE.search(line)
            if m:
                route_path = "/" + m.group(1).lstrip("/")
                handler = m.group(2)
                bundle.routes.append(
                    ApiRouteRecord(
                        route_id=make_stable_id(
                            "route", rel, "ANY", route_path, idx
                        ),
                        http_method="ANY",
                        route_path=route_path,
                        file_path=rel,
                        line_number=idx,
                        handler_name=handler,
                        framework="django",
                        resolution_status=RouteResolutionStatus.RESOLVED,
                    )
                )

    def _record_import(
        self,
        *,
        bundle: ParsedFileBundle,
        rel: str,
        module: str,
        sym: str | None,
        alias: str | None,
        is_relative: bool,
        lineno: int,
        all_files: set[str],
        level: int = 0,
    ) -> None:
        resolved_target: str | None = None
        if is_relative:
            resolved_target = self._resolve_relative_py_import(
                rel, module, level, all_files
            )
            status = (
                ImportResolutionStatus.RESOLVED_INTERNAL
                if resolved_target
                else ImportResolutionStatus.UNRESOLVED
            )
        else:
            resolved_target = self._resolve_absolute_py_import(
                module, sym, all_files
            )
            top_mod = module.split(".")[0]
            if resolved_target:
                status = ImportResolutionStatus.RESOLVED_INTERNAL
            elif top_mod in sys.stdlib_module_names:
                status = ImportResolutionStatus.STDLIB
            else:
                status = ImportResolutionStatus.EXTERNAL_PACKAGE

        bundle.imports.append(
            ImportRecord(
                import_id=make_stable_id(
                    "imp", rel, module, sym or "", alias or "", lineno
                ),
                source_file=rel,
                imported_module=module,
                imported_symbol=sym,
                alias=alias,
                is_relative=is_relative,
                line_number=lineno,
                resolved_target_file=resolved_target,
                resolution_status=status,
            )
        )

    @staticmethod
    def _resolve_relative_py_import(
        source_rel: str, module: str, level: int, all_files: set[str]
    ) -> str | None:
        base_parts = list(Path(source_rel).parent.parts)
        up = max(0, level - 1)
        if up > len(base_parts):
            return None
        anchor = base_parts[: len(base_parts) - up] if up else base_parts
        mod_parts = module.split(".") if module else []
        candidate_base = "/".join([*anchor, *mod_parts])
        for cand in (f"{candidate_base}.py", f"{candidate_base}/__init__.py"):
            if cand in all_files:
                return cand
        return None

    @staticmethod
    def _resolve_absolute_py_import(
        module: str, sym: str | None, all_files: set[str]
    ) -> str | None:
        mod_path = module.replace(".", "/")
        candidates = [f"{mod_path}.py", f"{mod_path}/__init__.py"]
        if sym and sym != "*":
            candidates.extend(
                [f"{mod_path}/{sym}.py", f"{mod_path}/{sym}/__init__.py"]
            )
        # Also allow src/-rooted Python projects
        src_prefixed = [f"src/{c}" for c in candidates]
        for cand in [*candidates, *src_prefixed]:
            if cand in all_files:
                return cand
        return None

    @staticmethod
    def _detect_router_prefix(tree: ast.AST) -> str:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = PythonASTParser._expr_name(node.func)
                if name and name.endswith("APIRouter"):
                    for kw in node.keywords:
                        if kw.arg == "prefix" and isinstance(
                            kw.value, ast.Constant
                        ) and isinstance(kw.value.value, str):
                            return kw.value.value
        return ""

    @staticmethod
    def _fallback_python_symbols(
        rel: str, lines: list[str]
    ) -> list[IndexedSymbol]:
        out: list[IndexedSymbol] = []
        pat = re.compile(r"^(\s*)(async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
        for idx, line in enumerate(lines, start=1):
            m = pat.match(line)
            if not m:
                continue
            kw, name = m.group(2), m.group(3)
            kind = (
                IndexedSymbolKind.CLASS
                if kw == "class"
                else IndexedSymbolKind.ASYNC_FUNCTION
                if kw.startswith("async")
                else IndexedSymbolKind.FUNCTION
            )
            out.append(
                IndexedSymbol(
                    symbol_id=make_stable_id("sym", rel, name, kind.value, idx),
                    file_path=rel,
                    name=name,
                    qualified_name=name,
                    kind=kind,
                    start_line=idx,
                    end_line=idx,
                    signature=line.strip(),
                )
            )
        return out

    @staticmethod
    def _extract_params(args: ast.arguments) -> list[str]:
        names = [a.arg for a in args.posonlyargs] + [a.arg for a in args.args]
        if args.vararg:
            names.append(f"*{args.vararg.arg}")
        names.extend(a.arg for a in args.kwonlyargs)
        if args.kwarg:
            names.append(f"**{args.kwarg.arg}")
        return names

    @staticmethod
    def _python_visibility(name: str) -> str:
        if name.startswith("__") and not name.endswith("__"):
            return "private"
        if name.startswith("_"):
            return "protected"
        return "public"

    @staticmethod
    def _expr_name(expr: ast.AST) -> str:
        if isinstance(expr, ast.Name):
            return expr.id
        if isinstance(expr, ast.Attribute):
            parent = PythonASTParser._expr_name(expr.value)
            return f"{parent}.{expr.attr}" if parent else expr.attr
        if isinstance(expr, ast.Subscript):
            return PythonASTParser._expr_name(expr.value)
        return ""

    @staticmethod
    def _line_at(lines: list[str], lineno: int) -> str | None:
        if 1 <= lineno <= len(lines):
            return lines[lineno - 1].strip()
        return None


class JSAndTSParser(BaseLanguageParser):
    """Structured JavaScript/TypeScript parser with Express & NestJS route support."""

    parser_type = "js_ts_structured"
    supported_languages = frozenset({"JavaScript", "TypeScript"})

    _CLASS_RE = re.compile(
        r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)(?:\s+extends\s+([A-Za-z0-9_$.]+))?(?:\s+implements\s+([A-Za-z0-9_$. ,]+))?"
    )
    _INTERFACE_RE = re.compile(
        r"^\s*(?:export\s+)?interface\s+([A-Za-z_$][A-Za-z0-9_$]*)"
    )
    _ENUM_RE = re.compile(r"^\s*(?:export\s+)?(?:const\s+)?enum\s+([A-Za-z_$][A-Za-z0-9_$]*)")
    _TYPE_ALIAS_RE = re.compile(r"^\s*(?:export\s+)?type\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=")
    _FUNC_RE = re.compile(
        r"^\s*(?:export\s+)?(?:default\s+)?(?:(async)\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(([^)]*)\)"
    )
    _ARROW_RE = re.compile(
        r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:(async)\s+)?\(([^)]*)\)\s*(?::\s*([^=]+?))?\s*=>"
    )
    _CONST_RE = re.compile(r"^\s*(?:export\s+)?const\s+([A-Z][A-Z0-9_]{2,})\s*=")
    _METHOD_RE = re.compile(
        r"^\s*(?:(public|private|protected)\s+)?(?:(async)\s+)?([A-Za-z_$][A-Za-z0-9_$]*)\s*\(([^)]*)\)\s*(?::\s*([^{]+?))?\s*\{"
    )
    _ES6_IMPORT_RE = re.compile(
        r"^\s*import\s+(?:(?:\{([^}]+)\})|([A-Za-z_$][A-Za-z0-9_$]*)|(\*\s+as\s+[A-Za-z_$][A-Za-z0-9_$]*))\s+from\s+['\"]([^'\"]+)['\"]"
    )
    _REQUIRE_RE = re.compile(
        r"^\s*(?:const|let|var)\s+(?:\{([^}]+)\}|([A-Za-z_$][A-Za-z0-9_$]*))\s*=\s*require\(\s*['\"]([^'\"]+)['\"]\s*\)"
    )
    _EXPRESS_RE = re.compile(
        r"\b([A-Za-z_$][A-Za-z0-9_$]*)\.(get|post|put|patch|delete|all)\(\s*['\"]([^'\"]+)['\"]\s*,\s*(.+)\)",
        re.IGNORECASE,
    )
    _NEST_CTRL_RE = re.compile(r"@Controller\(\s*['\"]([^'\"]*)['\"]\s*\)")
    _NEST_METHOD_RE = re.compile(
        r"@(Get|Post|Put|Patch|Delete)\(\s*(?:['\"]([^'\"]*)['\"])?\s*\)"
    )

    def parse(
        self,
        workspace_root: Path,
        discovered: DiscoveredFile,
        all_workspace_files: set[str],
        config: IndexConfig,
    ) -> ParsedFileBundle:
        rel = discovered.relative_path
        resolved = workspace_root / rel
        file_rec = IndexedFileRecord(
            file_id=make_stable_id("file", str(workspace_root), rel),
            workspace_root=str(workspace_root),
            relative_path=rel,
            extension=discovered.extension,
            language=discovered.language,
            size_bytes=discovered.size_bytes,
            modified_timestamp=discovered.modified_timestamp,
            content_hash=discovered.content_hash,
            last_indexed_at=_now_iso(),
            parser_type=self.parser_type,
            parser_version=config.parser_version,
            status=IndexStatus.INDEXED,
        )
        encoding, is_bin = detect_file_encoding(resolved)
        if is_bin:
            file_rec.status = IndexStatus.SKIPPED
            return ParsedFileBundle(file_record=file_rec)

        lines = resolved.read_text(encoding=encoding, errors="replace").splitlines()
        bundle = ParsedFileBundle(file_record=file_rec)

        class_stack: list[tuple[str, int]] = []
        brace_depth = 0
        nest_base = ""
        pending_nest: tuple[str, str, int] | None = None

        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            nest_c = self._NEST_CTRL_RE.search(stripped)
            if nest_c:
                nest_base = nest_c.group(1)

            nest_m = self._NEST_METHOD_RE.search(stripped)
            if nest_m:
                pending_nest = (
                    nest_m.group(1).upper(),
                    nest_m.group(2) or "",
                    idx,
                )

            # Imports
            imp_m = self._ES6_IMPORT_RE.match(line)
            if imp_m:
                mod = imp_m.group(4)
                syms = imp_m.group(1) or imp_m.group(2) or imp_m.group(3) or ""
                self._record_js_import(rel, mod, syms.strip(), idx, all_workspace_files, bundle)
            req_m = self._REQUIRE_RE.match(line)
            if req_m:
                mod = req_m.group(3)
                syms = req_m.group(1) or req_m.group(2) or ""
                self._record_js_import(rel, mod, syms.strip(), idx, all_workspace_files, bundle)

            # Interfaces, enums, type aliases, constants
            iface_m = self._INTERFACE_RE.match(line)
            if iface_m:
                name = iface_m.group(1)
                bundle.symbols.append(
                    IndexedSymbol(
                        symbol_id=make_stable_id("sym", rel, name, "interface", idx),
                        file_path=rel,
                        name=name,
                        qualified_name=name,
                        kind=IndexedSymbolKind.INTERFACE,
                        start_line=idx,
                        end_line=self._block_end(lines, idx),
                        signature=stripped,
                    )
                )
            enum_m = self._ENUM_RE.match(line)
            if enum_m:
                name = enum_m.group(1)
                bundle.symbols.append(
                    IndexedSymbol(
                        symbol_id=make_stable_id("sym", rel, name, "enum", idx),
                        file_path=rel,
                        name=name,
                        qualified_name=name,
                        kind=IndexedSymbolKind.ENUM,
                        start_line=idx,
                        end_line=self._block_end(lines, idx),
                        signature=stripped,
                    )
                )
            type_m = self._TYPE_ALIAS_RE.match(line)
            if type_m:
                name = type_m.group(1)
                bundle.symbols.append(
                    IndexedSymbol(
                        symbol_id=make_stable_id("sym", rel, name, "type_alias", idx),
                        file_path=rel,
                        name=name,
                        qualified_name=name,
                        kind=IndexedSymbolKind.TYPE_ALIAS,
                        start_line=idx,
                        end_line=idx,
                        signature=stripped,
                    )
                )

            cls_m = self._CLASS_RE.match(line)
            if cls_m:
                cls_name = cls_m.group(1)
                bases = [cls_m.group(2)] if cls_m.group(2) else []
                ifaces = (
                    [x.strip() for x in cls_m.group(3).split(",") if x.strip()]
                    if cls_m.group(3)
                    else []
                )
                end_ln = self._block_end(lines, idx)
                bundle.symbols.append(
                    IndexedSymbol(
                        symbol_id=make_stable_id("sym", rel, cls_name, "class", idx),
                        file_path=rel,
                        name=cls_name,
                        qualified_name=cls_name,
                        kind=IndexedSymbolKind.CLASS,
                        start_line=idx,
                        end_line=end_ln,
                        signature=stripped,
                        base_classes=bases,
                        interfaces=ifaces,
                    )
                )
                class_stack.append((cls_name, brace_depth))

            fn_m = self._FUNC_RE.match(line)
            arr_m = self._ARROW_RE.match(line) if not fn_m else None
            if fn_m or arr_m:
                m = fn_m or arr_m
                assert m is not None
                is_async = bool(m.group(1))
                fn_name = m.group(2)
                raw_params = m.group(3)
                ret_ann = m.group(4).strip() if arr_m and m.group(4) else None
                kind = (
                    IndexedSymbolKind.ASYNC_FUNCTION
                    if is_async
                    else IndexedSymbolKind.FUNCTION
                )
                end_ln = self._block_end(lines, idx)
                bundle.symbols.append(
                    IndexedSymbol(
                        symbol_id=make_stable_id("sym", rel, fn_name, kind.value, idx),
                        file_path=rel,
                        name=fn_name,
                        qualified_name=fn_name,
                        kind=kind,
                        start_line=idx,
                        end_line=end_ln,
                        signature=stripped,
                        parameters=[
                            p.strip().split(":")[0].strip()
                            for p in raw_params.split(",")
                            if p.strip()
                        ],
                        return_annotation=ret_ann,
                        is_async=is_async,
                    )
                )
            elif self._CONST_RE.match(line) and not arr_m:
                cm = self._CONST_RE.match(line)
                if cm:
                    cname = cm.group(1)
                    bundle.symbols.append(
                        IndexedSymbol(
                            symbol_id=make_stable_id("sym", rel, cname, "constant", idx),
                            file_path=rel,
                            name=cname,
                            qualified_name=cname,
                            kind=IndexedSymbolKind.CONSTANT,
                            start_line=idx,
                            end_line=idx,
                            signature=stripped,
                        )
                    )
            elif class_stack:
                meth_m = self._METHOD_RE.match(line)
                if meth_m and meth_m.group(3) not in {"if", "for", "while", "switch", "catch"}:
                    vis = meth_m.group(1) or "public"
                    is_async = bool(meth_m.group(2))
                    mname = meth_m.group(3)
                    raw_params = meth_m.group(4)
                    ret_ann = meth_m.group(5).strip() if meth_m.group(5) else None
                    owner = class_stack[-1][0]
                    qual = f"{owner}.{mname}"
                    sym_id = make_stable_id("sym", rel, qual, "method", idx)
                    bundle.symbols.append(
                        IndexedSymbol(
                            symbol_id=sym_id,
                            file_path=rel,
                            name=mname,
                            qualified_name=qual,
                            kind=IndexedSymbolKind.METHOD,
                            start_line=idx,
                            end_line=self._block_end(lines, idx),
                            signature=stripped,
                            parameters=[
                                p.strip().split(":")[0].strip()
                                for p in raw_params.split(",")
                                if p.strip()
                            ],
                            return_annotation=ret_ann,
                            visibility=vis,  # type: ignore[arg-type]
                            is_async=is_async,
                            parent_symbol=owner,
                        )
                    )
                    if pending_nest:
                        n_method, n_sub, n_line = pending_nest
                        full = f"/{nest_base.strip('/')}/{n_sub.lstrip('/')}".replace("//", "/")
                        bundle.routes.append(
                            ApiRouteRecord(
                                route_id=make_stable_id(
                                    "route", rel, n_method, full, n_line
                                ),
                                http_method=n_method,
                                route_path=full,
                                file_path=rel,
                                line_number=n_line,
                                handler_name=qual,
                                handler_symbol_id=sym_id,
                                controller_class=owner,
                                framework="nestjs",
                                resolution_status=RouteResolutionStatus.RESOLVED,
                            )
                        )
                        pending_nest = None

            # Express route declarations
            exp_m = self._EXPRESS_RE.search(line)
            if exp_m:
                router_var = exp_m.group(1)
                method = exp_m.group(2).upper()
                ep = exp_m.group(3)
                args = [a.strip() for a in exp_m.group(4).split(",") if a.strip()]
                handler = args[-1] if args and "(" not in args[-1] else None
                mws = [a for a in args[:-1] if "(" not in a]
                bundle.routes.append(
                    ApiRouteRecord(
                        route_id=make_stable_id("route", rel, method, ep, idx),
                        http_method=method,
                        route_path=ep,
                        file_path=rel,
                        line_number=idx,
                        handler_name=handler,
                        middleware=mws,
                        router_name=router_var,
                        framework="express",
                        resolution_status=(
                            RouteResolutionStatus.RESOLVED
                            if handler
                            else RouteResolutionStatus.PARTIAL
                        ),
                    )
                )

            # Call expressions
            for cm in re.finditer(r"\b([A-Za-z_$][A-Za-z0-9_$.]*)\s*\(", line):
                expr = cm.group(1)
                if expr in {"if", "for", "while", "switch", "catch", "function", "require", "return"}:
                    continue
                bundle.raw_calls.append(
                    RawCallCandidate(
                        caller_symbol=class_stack[-1][0] if class_stack else "<module>",
                        caller_file=rel,
                        caller_line=idx,
                        called_expression=expr,
                    )
                )

            brace_depth += line.count("{") - line.count("}")
            while class_stack and brace_depth <= class_stack[-1][1]:
                class_stack.pop()

        return bundle

    @staticmethod
    def _record_js_import(
        source_rel: str,
        module: str,
        syms: str,
        lineno: int,
        all_files: set[str],
        bundle: ParsedFileBundle,
    ) -> None:
        is_rel = module.startswith(".")
        resolved: str | None = None
        if is_rel:
            base = (Path(source_rel).parent / module).as_posix()
            # Normalize parent references cleanly
            parts: list[str] = []
            for p in Path(base).parts:
                if p == "..":
                    if parts:
                        parts.pop()
                elif p != ".":
                    parts.append(p)
            norm = "/".join(parts)
            for ext in ("", ".ts", ".tsx", ".js", ".jsx", "/index.ts", "/index.js"):
                cand = f"{norm}{ext}"
                if cand in all_files:
                    resolved = cand
                    break
            status = (
                ImportResolutionStatus.RESOLVED_INTERNAL
                if resolved
                else ImportResolutionStatus.UNRESOLVED
            )
        else:
            status = ImportResolutionStatus.EXTERNAL_PACKAGE

        bundle.imports.append(
            ImportRecord(
                import_id=make_stable_id("imp", source_rel, module, lineno),
                source_file=source_rel,
                imported_module=module,
                imported_symbol=syms or None,
                is_relative=is_rel,
                line_number=lineno,
                resolved_target_file=resolved,
                resolution_status=status,
            )
        )

    @staticmethod
    def _block_end(lines: list[str], start_line: int) -> int:
        depth = 0
        opened = False
        for idx in range(start_line, min(len(lines), start_line + 300) + 1):
            ln = lines[idx - 1]
            o = ln.count("{")
            c = ln.count("}")
            if o > 0:
                opened = True
            depth += o - c
            if opened and depth <= 0:
                return idx
        return start_line


class SystemsBraceParser(BaseLanguageParser):
    """Structured parser for Go, Rust, Java, C#, PHP, and C/C++."""

    parser_type = "brace_structured"
    supported_languages = frozenset({"Go", "Rust", "Java", "C#", "PHP", "C", "C++"})

    _PATTERNS: ClassVar[list[tuple[re.Pattern[str], IndexedSymbolKind]]] = [
        (re.compile(r"^\s*(?:pub\s+)?(?:abstract\s+|final\s+|public\s+|private\s+|protected\s+|internal\s+)*(?:class|struct)\s+([A-Za-z_][A-Za-z0-9_]*)"), IndexedSymbolKind.CLASS),
        (re.compile(r"^\s*(?:pub\s+|public\s+|private\s+|internal\s+|type\s+)*interface\s+([A-Za-z_][A-Za-z0-9_]*)"), IndexedSymbolKind.INTERFACE),
        (re.compile(r"^\s*(?:pub\s+|public\s+)*enum\s+([A-Za-z_][A-Za-z0-9_]*)"), IndexedSymbolKind.ENUM),
        (re.compile(r"^\s*func\s+(?:\([^)]+\)\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)"), IndexedSymbolKind.FUNCTION),
        (re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)"), IndexedSymbolKind.FUNCTION),
        (re.compile(r"^\s*(?:public|private|protected|internal|static|async|\s)+\s*[\w<>\[\], ?]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*\{"), IndexedSymbolKind.METHOD),
    ]
    _IMPORT_RE = re.compile(
        r"^\s*(?:import\s+['\"]?([^'\";]+)|use\s+([^;]+)|using\s+([^;]+)|#include\s+[<\"]([^>\"]+))"
    )
    _SPRING_RE = re.compile(
        r"@(GetMapping|PostMapping|PutMapping|PatchMapping|DeleteMapping)\(\s*['\"]([^'\"]+)['\"]"
    )
    _GO_ROUTE_RE = re.compile(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\.(GET|POST|PUT|PATCH|DELETE|HandleFunc)\(\s*['\"]([^'\"]+)['\"]\s*,\s*([A-Za-z0-9_.*]+)"
    )

    def parse(
        self,
        workspace_root: Path,
        discovered: DiscoveredFile,
        all_workspace_files: set[str],
        config: IndexConfig,
    ) -> ParsedFileBundle:
        rel = discovered.relative_path
        resolved = workspace_root / rel
        file_rec = IndexedFileRecord(
            file_id=make_stable_id("file", str(workspace_root), rel),
            workspace_root=str(workspace_root),
            relative_path=rel,
            extension=discovered.extension,
            language=discovered.language,
            size_bytes=discovered.size_bytes,
            modified_timestamp=discovered.modified_timestamp,
            content_hash=discovered.content_hash,
            last_indexed_at=_now_iso(),
            parser_type=self.parser_type,
            parser_version=config.parser_version,
            status=IndexStatus.INDEXED,
        )
        encoding, is_bin = detect_file_encoding(resolved)
        if is_bin:
            file_rec.status = IndexStatus.SKIPPED
            return ParsedFileBundle(file_record=file_rec)

        lines = resolved.read_text(encoding=encoding, errors="replace").splitlines()
        bundle = ParsedFileBundle(file_record=file_rec)

        for idx, line in enumerate(lines, start=1):
            imp_m = self._IMPORT_RE.match(line)
            if imp_m:
                mod = next(g for g in imp_m.groups() if g is not None).strip()
                bundle.imports.append(
                    ImportRecord(
                        import_id=make_stable_id("imp", rel, mod, idx),
                        source_file=rel,
                        imported_module=mod,
                        line_number=idx,
                        resolution_status=ImportResolutionStatus.EXTERNAL_PACKAGE,
                    )
                )

            spring_m = self._SPRING_RE.search(line)
            if spring_m:
                meth = spring_m.group(1).upper().replace("MAPPING", "")
                ep = spring_m.group(2)
                bundle.routes.append(
                    ApiRouteRecord(
                        route_id=make_stable_id("route", rel, meth, ep, idx),
                        http_method=meth,
                        route_path=ep,
                        file_path=rel,
                        line_number=idx,
                        framework="spring",
                        resolution_status=RouteResolutionStatus.PARTIAL,
                    )
                )

            go_m = self._GO_ROUTE_RE.search(line)
            if go_m:
                bundle.routes.append(
                    ApiRouteRecord(
                        route_id=make_stable_id("route", rel, go_m.group(2), go_m.group(3), idx),
                        http_method=go_m.group(2).upper(),
                        route_path=go_m.group(3),
                        file_path=rel,
                        line_number=idx,
                        handler_name=go_m.group(4),
                        router_name=go_m.group(1),
                        framework="go_web",
                        resolution_status=RouteResolutionStatus.RESOLVED,
                    )
                )

            for pat, kind in self._PATTERNS:
                m = pat.match(line)
                if m:
                    name = m.group(1)
                    raw_params = m.group(2) if m.lastindex and m.lastindex >= 2 else ""
                    bundle.symbols.append(
                        IndexedSymbol(
                            symbol_id=make_stable_id("sym", rel, name, kind.value, idx),
                            file_path=rel,
                            name=name,
                            qualified_name=name,
                            kind=kind,
                            start_line=idx,
                            end_line=JSAndTSParser._block_end(lines, idx),
                            signature=line.strip(),
                            parameters=[
                                p.strip() for p in raw_params.split(",") if p.strip()
                            ],
                        )
                    )
                    break

        return bundle


class ParserRegistry:
    """Selects the appropriate language parser and records partial/unsupported states."""

    def __init__(self) -> None:
        self.tree_sitter_available = importlib.util.find_spec("tree_sitter") is not None
        self._parsers: dict[str, BaseLanguageParser] = {}
        for parser in (PythonASTParser(), JSAndTSParser(), SystemsBraceParser()):
            for lang in parser.supported_languages:
                self._parsers[lang] = parser

    def supported_languages(self) -> list[str]:
        """Return sorted list of languages with registered parser implementations."""
        return sorted(self._parsers.keys())

    def get_parser(self, language: str) -> BaseLanguageParser | None:
        """Return parser for ``language``, or None when unsupported."""
        return self._parsers.get(language)

    def parse_file(
        self,
        workspace_root: Path,
        discovered: DiscoveredFile,
        all_workspace_files: set[str],
        config: IndexConfig,
    ) -> ParsedFileBundle:
        """Parse one discovered file safely, handling unsupported or failing files."""
        parser = self.get_parser(discovered.language)
        if discovered.is_binary:
            return ParsedFileBundle(
                file_record=IndexedFileRecord(
                    file_id=make_stable_id("file", str(workspace_root), discovered.relative_path),
                    workspace_root=str(workspace_root),
                    relative_path=discovered.relative_path,
                    extension=discovered.extension,
                    language="Binary",
                    size_bytes=discovered.size_bytes,
                    modified_timestamp=discovered.modified_timestamp,
                    content_hash=discovered.content_hash,
                    last_indexed_at=_now_iso(),
                    parser_type="none",
                    parser_version=config.parser_version,
                    status=IndexStatus.SKIPPED,
                )
            )
        if parser is None:
            return ParsedFileBundle(
                file_record=IndexedFileRecord(
                    file_id=make_stable_id("file", str(workspace_root), discovered.relative_path),
                    workspace_root=str(workspace_root),
                    relative_path=discovered.relative_path,
                    extension=discovered.extension,
                    language=discovered.language,
                    size_bytes=discovered.size_bytes,
                    modified_timestamp=discovered.modified_timestamp,
                    content_hash=discovered.content_hash,
                    last_indexed_at=_now_iso(),
                    parser_type="metadata_only",
                    parser_version=config.parser_version,
                    status=IndexStatus.UNSUPPORTED,
                )
            )

        try:
            return parser.parse(workspace_root, discovered, all_workspace_files, config)
        except Exception as exc:  # noqa: BLE001
            err_msg = f"Parser '{parser.parser_type}' failed on '{discovered.relative_path}': {exc}"
            return ParsedFileBundle(
                file_record=IndexedFileRecord(
                    file_id=make_stable_id("file", str(workspace_root), discovered.relative_path),
                    workspace_root=str(workspace_root),
                    relative_path=discovered.relative_path,
                    extension=discovered.extension,
                    language=discovered.language,
                    size_bytes=discovered.size_bytes,
                    modified_timestamp=discovered.modified_timestamp,
                    content_hash=discovered.content_hash,
                    last_indexed_at=_now_iso(),
                    parser_type=parser.parser_type,
                    parser_version=config.parser_version,
                    status=IndexStatus.ERROR,
                    error_message=err_msg,
                ),
                errors=[
                    ParserErrorRecord(
                        file_path=discovered.relative_path,
                        parser_type=parser.parser_type,
                        error_message=err_msg,
                        recorded_at=_now_iso(),
                    )
                ],
            )
