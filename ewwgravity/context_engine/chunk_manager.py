"""Structure-aware code chunker with overlap fallback for large symbols."""

from __future__ import annotations

import hashlib
from pathlib import Path

from ewwgravity.agents.explorer_models import ExplorerConfig
from ewwgravity.context_engine.file_reader import (
    detect_file_encoding,
    safe_resolve_workspace_file,
)
from ewwgravity.context_engine.models import (
    CodeChunk,
    CodeSymbol,
    FileStructure,
    SymbolKind,
)
from ewwgravity.context_engine.token_estimator import TokenEstimator

DEFAULT_MAX_CHUNK_TOKENS = 1100
DEFAULT_LINE_CHUNK_SIZE = 120
DEFAULT_LINE_OVERLAP = 15


class ChunkManager:
    """Divides source files into coherent, token-bounded CodeChunk objects."""

    def __init__(
        self,
        token_estimator: TokenEstimator | None = None,
        *,
        max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
        line_chunk_size: int = DEFAULT_LINE_CHUNK_SIZE,
        overlap_lines: int = DEFAULT_LINE_OVERLAP,
        config: ExplorerConfig | None = None,
    ) -> None:
        self.estimator = token_estimator or TokenEstimator()
        self.max_chunk_tokens = max_chunk_tokens
        self.line_chunk_size = line_chunk_size
        self.overlap_lines = overlap_lines
        self.config = config or ExplorerConfig()

    def chunk_file(
        self,
        workspace_root: Path | str,
        relative_path: str | Path,
        structure: FileStructure,
    ) -> list[CodeChunk]:
        """Build structure-aware chunks for ``relative_path`` with line fallback."""
        root = Path(workspace_root).resolve()
        resolved = safe_resolve_workspace_file(root, relative_path, config=self.config)
        rel_posix = resolved.relative_to(root).as_posix()
        encoding, is_bin = detect_file_encoding(resolved)
        if is_bin:
            return []

        raw_lines = resolved.read_text(encoding=encoding, errors="replace").splitlines()
        if not raw_lines:
            return []

        # Collect top-level structural units; prefer splitting huge classes into methods.
        units = self._select_structural_units(structure, raw_lines)
        if not units:
            return self._chunk_line_range(
                rel_posix,
                raw_lines,
                1,
                len(raw_lines),
                symbol_name=None,
                symbol_kind="module",
                parent_symbol=None,
            )

        chunks: list[CodeChunk] = []
        units.sort(key=lambda s: (s.start_line, s.end_line))

        # Preserve header/imports before first symbol so module context isn't lost.
        first_sym_line = units[0].start_line
        if first_sym_line > 1:
            chunks.extend(
                self._chunk_line_range(
                    rel_posix,
                    raw_lines,
                    1,
                    first_sym_line - 1,
                    symbol_name="__module_header__",
                    symbol_kind="header",
                    parent_symbol=None,
                )
            )

        cursor = first_sym_line
        for sym in units:
            if sym.start_line > cursor:
                # Gap code (module-level constants/glue between symbols)
                chunks.extend(
                    self._chunk_line_range(
                        rel_posix,
                        raw_lines,
                        cursor,
                        sym.start_line - 1,
                        symbol_name=None,
                        symbol_kind="module",
                        parent_symbol=None,
                    )
                )

            sym_start = max(1, sym.start_line)
            sym_end = min(len(raw_lines), max(sym.start_line, sym.end_line))
            chunks.extend(
                self._chunk_line_range(
                    rel_posix,
                    raw_lines,
                    sym_start,
                    sym_end,
                    symbol_name=sym.name,
                    symbol_kind=sym.kind.value,
                    parent_symbol=sym.parent,
                )
            )
            cursor = max(cursor, sym_end + 1)

        if cursor <= len(raw_lines):
            chunks.extend(
                self._chunk_line_range(
                    rel_posix,
                    raw_lines,
                    cursor,
                    len(raw_lines),
                    symbol_name="__module_footer__",
                    symbol_kind="module",
                    parent_symbol=None,
                )
            )

        return chunks

    def _select_structural_units(
        self, structure: FileStructure, raw_lines: list[str]
    ) -> list[CodeSymbol]:
        """Keep classes intact when small, or split large classes into method units."""
        top_symbols = [sym for sym in structure.symbols if sym.parent is None]
        methods_by_class: dict[str, list[CodeSymbol]] = {}
        for sym in structure.symbols:
            if sym.parent:
                methods_by_class.setdefault(sym.parent, []).append(sym)

        units: list[CodeSymbol] = []
        for sym in top_symbols:
            if sym.kind == SymbolKind.CLASS and sym.name in methods_by_class:
                slice_text = "\n".join(
                    raw_lines[max(0, sym.start_line - 1) : sym.end_line]
                )
                if self.estimator.estimate_text(slice_text) > self.max_chunk_tokens:
                    class_methods = sorted(
                        methods_by_class[sym.name], key=lambda m: m.start_line
                    )
                    header_end = max(sym.start_line, class_methods[0].start_line - 1)
                    units.append(
                        CodeSymbol(
                            name=sym.name,
                            kind=SymbolKind.CLASS,
                            start_line=sym.start_line,
                            end_line=header_end,
                            signature=sym.signature,
                            docstring_preview=sym.docstring_preview,
                        )
                    )
                    units.extend(class_methods)
                    continue
            units.append(sym)
        return units

    def _chunk_line_range(
        self,
        rel_posix: str,
        raw_lines: list[str],
        start_line: int,
        end_line: int,
        *,
        symbol_name: str | None,
        symbol_kind: str | None,
        parent_symbol: str | None,
    ) -> list[CodeChunk]:
        """Emit one intact chunk when within token limit, or overlapping sub-chunks."""
        slice_lines = raw_lines[start_line - 1 : end_line]
        if not slice_lines:
            return []

        full_text = "\n".join(slice_lines)
        est_tokens = self.estimator.estimate_text(full_text, is_code=True)
        if est_tokens <= self.max_chunk_tokens:
            return [
                self._make_chunk(
                    rel_posix=rel_posix,
                    start_line=start_line,
                    end_line=end_line,
                    symbol_name=symbol_name,
                    symbol_kind=symbol_kind,
                    parent_symbol=parent_symbol,
                    content=full_text,
                    estimated_tokens=est_tokens,
                    overlap_lines=0,
                )
            ]

        # Split oversized symbols or non-structural regions into overlapping line windows.
        sub_chunks: list[CodeChunk] = []
        step = max(20, self.line_chunk_size - self.overlap_lines)
        cur = start_line
        while cur <= end_line:
            win_end = min(end_line, cur + self.line_chunk_size - 1)
            win_lines = raw_lines[cur - 1 : win_end]
            win_text = "\n".join(win_lines)
            win_tokens = self.estimator.estimate_text(win_text, is_code=True)

            # Shrink window cleanly if a single line block is extremely dense.
            while win_tokens > self.max_chunk_tokens and len(win_lines) > 15:
                shrink = max(15, int(len(win_lines) * 0.7))
                win_end = cur + shrink - 1
                win_lines = raw_lines[cur - 1 : win_end]
                win_text = "\n".join(win_lines)
                win_tokens = self.estimator.estimate_text(win_text, is_code=True)

            overlap = self.overlap_lines if cur > start_line else 0
            sub_chunks.append(
                self._make_chunk(
                    rel_posix=rel_posix,
                    start_line=cur,
                    end_line=win_end,
                    symbol_name=symbol_name,
                    symbol_kind=symbol_kind,
                    parent_symbol=parent_symbol,
                    content=win_text,
                    estimated_tokens=win_tokens,
                    overlap_lines=overlap,
                )
            )
            if win_end >= end_line:
                break
            cur = max(cur + 1, win_end - self.overlap_lines + 1)
            if cur <= start_line and step > 0:
                cur = win_end + 1

        return sub_chunks

    @staticmethod
    def _make_chunk(
        *,
        rel_posix: str,
        start_line: int,
        end_line: int,
        symbol_name: str | None,
        symbol_kind: str | None,
        parent_symbol: str | None,
        content: str,
        estimated_tokens: int,
        overlap_lines: int,
    ) -> CodeChunk:
        chunk_id = f"{rel_posix}:{start_line}-{end_line}"
        return CodeChunk(
            chunk_id=chunk_id,
            relative_path=rel_posix,
            start_line=start_line,
            end_line=end_line,
            symbol_name=symbol_name,
            symbol_kind=symbol_kind,
            parent_symbol=parent_symbol,
            content=content,
            chunk_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            estimated_tokens=estimated_tokens,
            overlap_lines=overlap_lines,
        )
