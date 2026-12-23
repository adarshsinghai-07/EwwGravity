"""Workspace-confined, paginated, and sensitive-guarded file reader."""

from __future__ import annotations

from pathlib import Path

from ewwgravity.agents.explorer import is_sensitive_file
from ewwgravity.agents.explorer_models import ExplorerConfig
from ewwgravity.context_engine.exceptions import (
    BinaryFileError,
    FileResolutionError,
    SensitiveFileAccessError,
    WorkspaceBoundaryError,
)
from ewwgravity.context_engine.models import PaginatedSourceView
from ewwgravity.core.workspace import PathTraversalError, resolve_workspace_path

DEFAULT_PAGE_LINES = 250
DEFAULT_MAX_LINES_PER_READ = 500


def safe_resolve_workspace_file(
    workspace_root: Path | str,
    target_path: Path | str,
    config: ExplorerConfig | None = None,
    *,
    allow_sensitive: bool = False,
) -> Path:
    """Resolve ``target_path`` inside ``workspace_root`` preventing traversal and symlink escapes."""
    root = Path(workspace_root).resolve()
    explorer_cfg = config or ExplorerConfig()

    candidate_input = Path(target_path)
    raw_text = str(target_path).replace("\\", "/")
    if ".." in Path(raw_text).parts and not candidate_input.is_absolute():
        # Still verify canonical destination via resolve_workspace_path first.
        pass

    try:
        resolved = resolve_workspace_path(root, candidate_input)
    except PathTraversalError as exc:
        raise WorkspaceBoundaryError(str(exc)) from exc

    # Verify intermediate symlinked components do not leave workspace root.
    if not candidate_input.is_absolute():
        probe = root
        for part in candidate_input.parts:
            if part in ("", "."):
                continue
            probe = probe / part
            if probe.is_symlink() and not probe.resolve().is_relative_to(root):
                raise WorkspaceBoundaryError(
                    f"Symlink component '{part}' escapes active workspace '{root}'."
                )

    rel = resolved.relative_to(root)
    if not allow_sensitive and is_sensitive_file(rel, explorer_cfg):
        raise SensitiveFileAccessError(
            f"Access to sensitive file '{rel.as_posix()}' is blocked for security reasons."
        )

    if not resolved.exists():
        raise FileResolutionError(f"File does not exist: {rel.as_posix()}")
    if not resolved.is_file():
        raise FileResolutionError(f"Path is not a regular file: {rel.as_posix()}")

    return resolved


def is_binary_sample(sample: bytes) -> bool:
    """Return True if a raw byte sample indicates binary content."""
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    # High ratio of non-printable control bytes suggests binary format.
    control_bytes = sum(
        1 for b in sample if b < 9 or (13 < b < 32)
    )
    return (control_bytes / len(sample)) > 0.15


def detect_file_encoding(resolved_path: Path) -> tuple[str, bool]:
    """Detect whether a file is binary and choose a safe text encoding."""
    with resolved_path.open("rb") as handle:
        sample = handle.read(8192)

    if is_binary_sample(sample):
        return "binary", True

    for encoding in ("utf-8-sig", "utf-8"):
        try:
            sample.decode(encoding)
            return encoding, False
        except UnicodeDecodeError:
            continue

    return "latin-1", False


def read_lines_range(
    workspace_root: Path | str,
    relative_path: str | Path,
    start_line: int = 1,
    end_line: int | None = None,
    *,
    max_lines: int = DEFAULT_PAGE_LINES,
    config: ExplorerConfig | None = None,
) -> PaginatedSourceView:
    """Stream-read a bounded line range without loading huge files completely."""
    root = Path(workspace_root).resolve()
    resolved = safe_resolve_workspace_file(root, relative_path, config=config)
    rel_posix = resolved.relative_to(root).as_posix()

    encoding, is_bin = detect_file_encoding(resolved)
    if is_bin:
        raise BinaryFileError(
            f"Cannot display source for binary file '{rel_posix}'."
        )

    effective_start = max(1, start_line)
    clamped_limit = max(1, min(max_lines, DEFAULT_MAX_LINES_PER_READ))
    effective_end = (
        effective_start + clamped_limit - 1
        if end_line is None
        else min(end_line, effective_start + clamped_limit - 1)
    )
    effective_end = max(effective_end, effective_start)

    selected: list[tuple[int, str]] = []
    total_lines = 0

    with resolved.open("r", encoding=encoding, errors="replace") as handle:
        for lineno, raw_line in enumerate(handle, start=1):
            total_lines = lineno
            if effective_start <= lineno <= effective_end:
                selected.append((lineno, raw_line.rstrip("\r\n")))

    actual_start = min(effective_start, total_lines) if total_lines > 0 else 0
    actual_end = selected[-1][0] if selected else 0
    has_more = total_lines > actual_end

    raw_content = "\n".join(text for _, text in selected)
    numbered_content = "\n".join(f"{num:>5} | {text}" for num, text in selected)

    return PaginatedSourceView(
        relative_path=rel_posix,
        total_lines=total_lines,
        start_line=actual_start,
        end_line=actual_end,
        page_size=clamped_limit,
        has_more=has_more,
        content=raw_content,
        numbered_content=numbered_content,
    )


def format_paginated_source_message(view: PaginatedSourceView) -> str:
    """Format a PaginatedSourceView into a clear, readable source display."""
    if view.total_lines == 0:
        return f"### File: `{view.relative_path}` (empty file, 0 lines)\n"

    header = (
        f"### Complete Source: `{view.relative_path}` "
        f"(lines {view.start_line}–{view.end_line} of {view.total_lines})"
    )
    footer = (
        f"\nShowing lines {view.start_line}–{view.end_line} of {view.total_lines}. "
        f"Type `next section` or click **Next Section** to view lines "
        f"{view.end_line + 1}–{min(view.total_lines, view.end_line + view.page_size)}."
        if view.has_more
        else f"\nEnd of file `{view.relative_path}` ({view.total_lines} lines total)."
    )
    return f"{header}\n```text\n{view.numbered_content}\n```{footer}"
