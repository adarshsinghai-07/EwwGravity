"""AST and multi-language structural code analyzer preserving exact line numbers."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from ewwgravity.agents.explorer_models import ExplorerConfig
from ewwgravity.context_engine.file_inspector import detect_language
from ewwgravity.context_engine.file_reader import (
    detect_file_encoding,
    safe_resolve_workspace_file,
)
from ewwgravity.context_engine.models import CodeSymbol, FileStructure, SymbolKind

_MAX_AST_BYTES = 2 * 1024 * 1024  # 2 MB cap for full AST parse

_PY_DEF_RE = re.compile(r"^(\s*)(async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(\([^)]*\))?")
_JS_TS_FUNC_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\("
)
_JS_TS_ARROW_RE = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>"
)
_JS_TS_CLASS_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)"
)
_JS_TS_EXPORT_RE = re.compile(
    r"^\s*export\s+(?:default\s+)?(?:const|let|var|function|async\s+function|class|interface|type)\s+([A-Za-z_$][A-Za-z0-9_$]*)"
)
_JS_TS_IMPORT_RE = re.compile(r"^\s*import\s+.*from\s+['\"]([^'\"]+)['\"]")
_GO_FUNC_RE = re.compile(r"^\s*func\s+(?:\([^)]+\)\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_GO_TYPE_RE = re.compile(r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+(?:struct|interface)\b")
_RUST_FN_RE = re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_RUST_TYPE_RE = re.compile(r"^\s*(?:pub\s+)?(?:struct|enum|trait|impl)\s+([A-Za-z_][A-Za-z0-9_]*)")
_JAVA_CS_CLASS_RE = re.compile(
    r"^\s*(?:public|private|protected|internal|abstract|final|static|\s)*\b(?:class|interface|enum|record)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
_JAVA_CS_METHOD_RE = re.compile(
    r"^\s*(?:public|private|protected|internal|static|final|async|override|virtual|\s)+[\w<>\[\], ?]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^;]*\)\s*\{"
)
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")


class CodeAnalyzer:
    """Extracts symbols, imports, exports, and exact line ranges from source files."""

    def __init__(self, config: ExplorerConfig | None = None) -> None:
        self.config = config or ExplorerConfig()

    def analyze_file(
        self,
        workspace_root: Path | str,
        relative_path: str | Path,
    ) -> FileStructure:
        """Analyze structure of a workspace file safely without executing it."""
        root = Path(workspace_root).resolve()
        resolved = safe_resolve_workspace_file(root, relative_path, config=self.config)
        rel_posix = resolved.relative_to(root).as_posix()
        language = detect_language(resolved)
        encoding, is_bin = detect_file_encoding(resolved)

        if is_bin:
            return FileStructure(
                relative_path=rel_posix,
                language="Binary",
                line_count=0,
                parsed_with="fallback",
                warnings=["Binary file skipped during structural analysis."],
            )

        file_size = resolved.stat().st_size
        if file_size > _MAX_AST_BYTES:
            return self._analyze_large_file_streaming(
                resolved, rel_posix, language, encoding
            )

        text = resolved.read_text(encoding=encoding, errors="replace")
        lines = text.splitlines()
        line_count = len(lines)

        if language == "Python":
            structure = self._analyze_python_ast(text, lines, rel_posix, line_count)
            if structure is not None:
                return structure
            return self._analyze_python_fallback(lines, rel_posix, line_count)

        if language in {"JavaScript", "TypeScript"}:
            return self._analyze_js_ts(lines, rel_posix, language, line_count)

        if language == "Markdown":
            return self._analyze_markdown(lines, rel_posix, line_count)

        if language in {"Go", "Rust", "Java", "C#", "C", "C++", "PHP"}:
            return self._analyze_brace_language(lines, rel_posix, language, line_count)

        return FileStructure(
            relative_path=rel_posix,
            language=language,
            line_count=line_count,
            parsed_with="fallback",
        )

    def _analyze_python_ast(
        self,
        source: str,
        lines: list[str],
        rel_posix: str,
        line_count: int,
    ) -> FileStructure | None:
        """Parse Python code via stdlib ast for exact symbol and range metadata."""
        try:
            tree = ast.parse(source, filename=rel_posix)
        except SyntaxError:
            return None

        imports: list[str] = []
        exports: list[str] = []
        symbols: list[CodeSymbol] = []

        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                imported = ", ".join(alias.name for alias in node.names)
                imports.append(f"from {module} import {imported}".strip())
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        exports.extend(self._extract_all_exports(node.value))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                symbols.append(self._build_python_func_symbol(node, lines, parent=None))
            elif isinstance(node, ast.ClassDef):
                end_line = node.end_lineno or node.lineno
                doc = ast.get_docstring(node)
                symbols.append(
                    CodeSymbol(
                        name=node.name,
                        kind=SymbolKind.CLASS,
                        start_line=node.lineno,
                        end_line=end_line,
                        signature=self._line_at(lines, node.lineno),
                        docstring_preview=self._first_line(doc),
                    )
                )
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        symbols.append(
                            self._build_python_func_symbol(
                                child, lines, parent=node.name
                            )
                        )

        return FileStructure(
            relative_path=rel_posix,
            language="Python",
            line_count=line_count,
            imports=imports,
            exports=exports,
            symbols=symbols,
            parsed_with="ast",
        )

    def _analyze_python_fallback(
        self, lines: list[str], rel_posix: str, line_count: int
    ) -> FileStructure:
        """Regex fallback when Python file contains syntax errors."""
        symbols: list[CodeSymbol] = []
        imports: list[str] = []
        raw_defs: list[tuple[int, int, SymbolKind, str, str]] = []

        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped.startswith(("import ", "from ")):
                imports.append(stripped)
                continue
            match = _PY_DEF_RE.match(line)
            if match:
                indent = len(match.group(1))
                keyword = match.group(2)
                name = match.group(3)
                kind = (
                    SymbolKind.CLASS
                    if keyword == "class"
                    else SymbolKind.ASYNC_FUNCTION
                    if keyword.startswith("async")
                    else SymbolKind.FUNCTION
                )
                raw_defs.append((idx, indent, kind, name, stripped))

        current_class: tuple[str, int] | None = None
        for pos, (start_line, indent, kind, name, sig) in enumerate(raw_defs):
            end_line = line_count
            for next_line, next_indent, *_ in raw_defs[pos + 1 :]:
                if next_indent <= indent:
                    end_line = next_line - 1
                    break

            parent: str | None = None
            resolved_kind = kind
            if kind == SymbolKind.CLASS and indent == 0:
                current_class = (name, end_line)
            elif (
                current_class is not None
                and indent > 0
                and start_line <= current_class[1]
            ):
                parent = current_class[0]
                resolved_kind = SymbolKind.METHOD

            symbols.append(
                CodeSymbol(
                    name=name,
                    kind=resolved_kind,
                    start_line=start_line,
                    end_line=max(start_line, end_line),
                    parent=parent,
                    signature=sig,
                )
            )

        return FileStructure(
            relative_path=rel_posix,
            language="Python",
            line_count=line_count,
            imports=imports,
            symbols=symbols,
            parsed_with="fallback",
            warnings=["Python AST parse failed; used line-based regex fallback."],
        )

    def _analyze_large_file_streaming(
        self,
        resolved: Path,
        rel_posix: str,
        language: str,
        encoding: str,
    ) -> FileStructure:
        """Stream-scan huge (>2MB) files line-by-line to locate symbols safely."""
        symbols: list[CodeSymbol] = []
        imports: list[str] = []
        raw_defs: list[tuple[int, SymbolKind, str, str]] = []
        total_lines = 0

        with resolved.open("r", encoding=encoding, errors="replace") as handle:
            for lineno, line in enumerate(handle, start=1):
                total_lines = lineno
                stripped = line.strip()
                if language == "Python":
                    if lineno <= 120 and stripped.startswith(("import ", "from ")):
                        imports.append(stripped)
                    match = _PY_DEF_RE.match(line)
                    if match and len(match.group(1)) == 0:
                        kw = match.group(2)
                        kind = (
                            SymbolKind.CLASS
                            if kw == "class"
                            else SymbolKind.ASYNC_FUNCTION
                            if kw.startswith("async")
                            else SymbolKind.FUNCTION
                        )
                        raw_defs.append((lineno, kind, match.group(3), stripped))
                else:
                    matched = self._match_non_python_header(line, language)
                    if matched is not None:
                        kind, name = matched
                        raw_defs.append((lineno, kind, name, stripped))

        for pos, (start_line, kind, name, sig) in enumerate(raw_defs):
            end_line = (
                raw_defs[pos + 1][0] - 1 if pos + 1 < len(raw_defs) else total_lines
            )
            symbols.append(
                CodeSymbol(
                    name=name,
                    kind=kind,
                    start_line=start_line,
                    end_line=max(start_line, end_line),
                    signature=sig,
                )
            )

        return FileStructure(
            relative_path=rel_posix,
            language=language,
            line_count=total_lines,
            imports=imports[:40],
            symbols=symbols,
            parsed_with="regex",
            warnings=[
                f"Large file ({resolved.stat().st_size} bytes) scanned via streaming structural mode."
            ],
        )

    def _analyze_js_ts(
        self,
        lines: list[str],
        rel_posix: str,
        language: str,
        line_count: int,
    ) -> FileStructure:
        """Analyze JS/TS functions, arrow helpers, classes, imports, and exports."""
        imports: list[str] = []
        exports: list[str] = []
        symbols: list[CodeSymbol] = []

        for idx, line in enumerate(lines, start=1):
            imp = _JS_TS_IMPORT_RE.match(line)
            if imp:
                imports.append(imp.group(1))
            exp = _JS_TS_EXPORT_RE.match(line)
            if exp:
                exports.append(exp.group(1))

            matched = self._match_non_python_header(line, language)
            if matched is None:
                continue
            kind, name = matched
            end_line = self._find_brace_block_end(lines, idx)
            symbols.append(
                CodeSymbol(
                    name=name,
                    kind=kind,
                    start_line=idx,
                    end_line=end_line,
                    signature=line.strip(),
                )
            )

        return FileStructure(
            relative_path=rel_posix,
            language=language,
            line_count=line_count,
            imports=imports,
            exports=exports,
            symbols=symbols,
            parsed_with="regex",
        )

    def _analyze_brace_language(
        self,
        lines: list[str],
        rel_posix: str,
        language: str,
        line_count: int,
    ) -> FileStructure:
        """Analyze Go/Rust/Java/C# symbols using brace matching."""
        symbols: list[CodeSymbol] = []
        for idx, line in enumerate(lines, start=1):
            matched = self._match_non_python_header(line, language)
            if matched is None:
                continue
            kind, name = matched
            end_line = self._find_brace_block_end(lines, idx)
            symbols.append(
                CodeSymbol(
                    name=name,
                    kind=kind,
                    start_line=idx,
                    end_line=end_line,
                    signature=line.strip(),
                )
            )

        return FileStructure(
            relative_path=rel_posix,
            language=language,
            line_count=line_count,
            symbols=symbols,
            parsed_with="regex",
        )

    @staticmethod
    def _analyze_markdown(
        lines: list[str], rel_posix: str, line_count: int
    ) -> FileStructure:
        """Extract Markdown heading sections with line boundaries."""
        headings: list[tuple[int, str]] = []
        for idx, line in enumerate(lines, start=1):
            match = _MD_HEADING_RE.match(line)
            if match:
                headings.append((idx, match.group(2).strip()))

        symbols: list[CodeSymbol] = []
        for pos, (start_line, title) in enumerate(headings):
            end_line = (
                headings[pos + 1][0] - 1 if pos + 1 < len(headings) else line_count
            )
            symbols.append(
                CodeSymbol(
                    name=title,
                    kind=SymbolKind.SECTION,
                    start_line=start_line,
                    end_line=max(start_line, end_line),
                    signature=lines[start_line - 1].strip(),
                )
            )

        return FileStructure(
            relative_path=rel_posix,
            language="Markdown",
            line_count=line_count,
            symbols=symbols,
            parsed_with="regex",
        )

    @staticmethod
    def _match_non_python_header(
        line: str, language: str
    ) -> tuple[SymbolKind, str] | None:
        if language in {"JavaScript", "TypeScript"}:
            cls_match = _JS_TS_CLASS_RE.match(line)
            if cls_match:
                return SymbolKind.CLASS, cls_match.group(1)
            fn_match = _JS_TS_FUNC_RE.match(line)
            if fn_match:
                return SymbolKind.FUNCTION, fn_match.group(1)
            arr_match = _JS_TS_ARROW_RE.match(line)
            if arr_match:
                return SymbolKind.FUNCTION, arr_match.group(1)
        elif language == "Go":
            fn_match = _GO_FUNC_RE.match(line)
            if fn_match:
                return SymbolKind.FUNCTION, fn_match.group(1)
            t_match = _GO_TYPE_RE.match(line)
            if t_match:
                return SymbolKind.CLASS, t_match.group(1)
        elif language == "Rust":
            fn_match = _RUST_FN_RE.match(line)
            if fn_match:
                return SymbolKind.FUNCTION, fn_match.group(1)
            t_match = _RUST_TYPE_RE.match(line)
            if t_match:
                return SymbolKind.CLASS, t_match.group(1)
        elif language in {"Java", "C#", "PHP", "C", "C++"}:
            cls_match = _JAVA_CS_CLASS_RE.match(line)
            if cls_match:
                return SymbolKind.CLASS, cls_match.group(1)
            m_match = _JAVA_CS_METHOD_RE.match(line)
            if m_match:
                return SymbolKind.FUNCTION, m_match.group(1)
        return None

    @staticmethod
    def _find_brace_block_end(lines: list[str], start_line: int) -> int:
        """Estimate block end line by tracking brace balance from start_line."""
        depth = 0
        seen_open = False
        max_scan = min(len(lines), start_line + 400)
        for idx in range(start_line, max_scan + 1):
            line = lines[idx - 1]
            opens = line.count("{")
            closes = line.count("}")
            if opens > 0:
                seen_open = True
            depth += opens - closes
            if seen_open and depth <= 0:
                return idx
        return start_line

    @staticmethod
    def _extract_all_exports(node: ast.AST) -> list[str]:
        if not isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return []
        exports: list[str] = []
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                exports.append(elt.value)
        return exports

    def _build_python_func_symbol(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        lines: list[str],
        *,
        parent: str | None,
    ) -> CodeSymbol:
        kind = (
            SymbolKind.METHOD
            if parent is not None
            else SymbolKind.ASYNC_FUNCTION
            if isinstance(node, ast.AsyncFunctionDef)
            else SymbolKind.FUNCTION
        )
        end_line = node.end_lineno or node.lineno
        doc = ast.get_docstring(node)
        return CodeSymbol(
            name=node.name,
            kind=kind,
            start_line=node.lineno,
            end_line=end_line,
            parent=parent,
            signature=self._line_at(lines, node.lineno),
            docstring_preview=self._first_line(doc),
        )

    @staticmethod
    def _line_at(lines: list[str], lineno: int) -> str | None:
        if 1 <= lineno <= len(lines):
            return lines[lineno - 1].strip()
        return None

    @staticmethod
    def _first_line(text: str | None) -> str | None:
        if not text:
            return None
        first = text.strip().splitlines()[0].strip()
        return first[:140]
