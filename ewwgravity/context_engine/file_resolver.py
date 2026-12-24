"""Deterministic workspace-confined file resolver with disambiguation."""

from __future__ import annotations

import difflib
import os
from pathlib import Path

from ewwgravity.agents.explorer import is_ignored_directory, is_sensitive_file
from ewwgravity.agents.explorer_models import ExplorerConfig
from ewwgravity.context_engine.exceptions import (
    FileResolutionError,
    SensitiveFileAccessError,
    WorkspaceBoundaryError,
)
from ewwgravity.context_engine.file_reader import safe_resolve_workspace_file
from ewwgravity.context_engine.models import FileMatch, FileResolutionResult


class FileResolver:
    """Discovers and resolves files strictly within the active workspace."""

    def __init__(self, config: ExplorerConfig | None = None) -> None:
        self.config = config or ExplorerConfig()

    def list_workspace_files(self, workspace_root: Path | str) -> list[str]:
        """Collect all non-ignored, non-sensitive relative file paths in workspace."""
        root = Path(workspace_root).resolve()
        if not root.exists() or not root.is_dir():
            return []

        discovered: list[str] = []
        max_files = max(self.config.max_files * 5, 2500)

        for current_dir, dirnames, filenames in os.walk(root):
            # Prune ignored and symlink-escaping directories in place.
            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                if is_ignored_directory(dname, self.config):
                    continue
                dpath = Path(current_dir) / dname
                if dpath.is_symlink() and not dpath.resolve().is_relative_to(root):
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                full_path = Path(current_dir) / fname
                try:
                    resolved = full_path.resolve()
                except OSError:
                    continue
                if not resolved.is_relative_to(root):
                    continue
                rel = resolved.relative_to(root)
                if is_sensitive_file(rel, self.config):
                    continue
                discovered.append(rel.as_posix())
                if len(discovered) >= max_files:
                    return discovered

        return discovered

    def resolve(
        self,
        workspace_root: Path | str,
        query_target: str,
        *,
        previous_file: str | None = None,
    ) -> FileResolutionResult:
        """Resolve a filename or relative path inside ``workspace_root``."""
        root = Path(workspace_root).resolve()
        cleaned = query_target.strip().strip("`\"'")
        if not cleaned:
            return FileResolutionResult(
                status="not_found",
                message="No filename or path was provided.",
            )

        normalized = cleaned.replace("\\", "/").removeprefix("./")

        # Check explicit path traversal or sensitive files before searching.
        rel_candidate = Path(normalized)
        if is_sensitive_file(rel_candidate, self.config):
            return FileResolutionResult(
                status="blocked",
                message=(
                    f"Access to sensitive file '{normalized}' is blocked "
                    "by workspace security rules."
                ),
            )

        if "/" in normalized or rel_candidate.is_absolute():
            return self._resolve_explicit_path(root, normalized)

        # Basename resolution across the active workspace.
        all_files = self.list_workspace_files(root)
        target_lower = normalized.lower()

        exact_case_matches = [
            path for path in all_files if Path(path).name == normalized
        ]
        ci_matches = (
            exact_case_matches
            if exact_case_matches
            else [path for path in all_files if Path(path).name.lower() == target_lower]
        )

        # Check if a named file exists only as a blocked sensitive file.
        if not ci_matches:
            sensitive_hits = self._find_sensitive_matches(root, normalized)
            if sensitive_hits:
                return FileResolutionResult(
                    status="blocked",
                    message=(
                        f"Access to sensitive file '{sensitive_hits[0]}' is blocked "
                        "for security reasons."
                    ),
                )

        if len(ci_matches) == 1:
            matched_rel = ci_matches[0]
            return FileResolutionResult(
                status="resolved",
                resolved_path=matched_rel,
                matches=[
                    FileMatch(
                        relative_path=matched_rel,
                        absolute_path=str((root / matched_rel).resolve()),
                        score=1.0,
                        reason="unique_basename",
                    )
                ],
                message=f"Resolved '{normalized}' to './{matched_rel}'.",
            )

        if len(ci_matches) > 1:
            # Prefer shortest path / root match ordering cleanly.
            ordered = sorted(ci_matches, key=lambda p: (p.count("/"), p))
            file_matches = [
                FileMatch(
                    relative_path=rel,
                    absolute_path=str((root / rel).resolve()),
                    score=1.0,
                    reason="matching_basename",
                )
                for rel in ordered
            ]
            # Still prompt user unless previous_file was explicitly requested via pronoun.
            if previous_file and previous_file in ordered:
                return FileResolutionResult(
                    status="ambiguous",
                    matches=file_matches,
                    message=self.format_ambiguous_message(ordered),
                )
            return FileResolutionResult(
                status="ambiguous",
                matches=file_matches,
                message=self.format_ambiguous_message(ordered),
            )

        suggestions = self._suggest_similar_files(normalized, all_files)
        hint = (
            f" Did you mean: {', '.join(f'./{s}' for s in suggestions)}?"
            if suggestions
            else ""
        )
        return FileResolutionResult(
            status="not_found",
            suggestions=suggestions,
            message=f"File '{normalized}' was not found in active workspace '{root}'.{hint}",
        )

    def _resolve_explicit_path(
        self, root: Path, normalized: str
    ) -> FileResolutionResult:
        """Resolve an explicit relative path safely inside workspace boundaries."""
        try:
            resolved = safe_resolve_workspace_file(root, normalized, config=self.config)
            rel_posix = resolved.relative_to(root).as_posix()
            return FileResolutionResult(
                status="resolved",
                resolved_path=rel_posix,
                matches=[
                    FileMatch(
                        relative_path=rel_posix,
                        absolute_path=str(resolved),
                        score=1.0,
                        reason="explicit_path",
                    )
                ],
                message=f"Resolved './{rel_posix}'.",
            )
        except WorkspaceBoundaryError as exc:
            return FileResolutionResult(status="blocked", message=str(exc))
        except SensitiveFileAccessError as exc:
            return FileResolutionResult(status="blocked", message=str(exc))
        except FileResolutionError:
            all_files = self.list_workspace_files(root)
            suggestions = self._suggest_similar_files(normalized, all_files)
            hint = (
                f" Did you mean: {', '.join(f'./{s}' for s in suggestions)}?"
                if suggestions
                else ""
            )
            return FileResolutionResult(
                status="not_found",
                suggestions=suggestions,
                message=f"File '{normalized}' was not found in active workspace.{hint}",
            )

    def _find_sensitive_matches(self, root: Path, filename: str) -> list[str]:
        """Detect if a requested filename corresponds only to sensitive files."""
        target = filename.lower()
        hits: list[str] = []
        for current_dir, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in dirnames if not is_ignored_directory(d, self.config)
            ]
            for fname in filenames:
                if fname.lower() == target:
                    rel = (Path(current_dir) / fname).relative_to(root)
                    if is_sensitive_file(rel, self.config):
                        hits.append(rel.as_posix())
        return hits

    @staticmethod
    def _suggest_similar_files(target: str, all_files: list[str]) -> list[str]:
        """Suggest close relative paths or basenames using difflib."""
        if not all_files:
            return []
        target_name = Path(target).name
        by_name: dict[str, list[str]] = {}
        for path in all_files:
            by_name.setdefault(Path(path).name, []).append(path)

        close_names = difflib.get_close_matches(
            target_name, list(by_name.keys()), n=3, cutoff=0.55
        )
        suggestions: list[str] = []
        for name in close_names:
            for path in by_name[name]:
                if path not in suggestions:
                    suggestions.append(path)
        if len(suggestions) < 3:
            close_paths = difflib.get_close_matches(
                target, all_files, n=3, cutoff=0.5
            )
            for path in close_paths:
                if path not in suggestions:
                    suggestions.append(path)
        return suggestions[:5]

    def resolve_symbol_files(
        self, workspace_root: Path | str, symbol_name: str
    ) -> list[str]:
        """Look up candidate files defining ``symbol_name`` from the structural index."""
        from ewwgravity.context_engine.indexing.store import RepositoryIndexStore

        root = Path(workspace_root).resolve()
        store = RepositoryIndexStore(root)
        hits = store.search_symbols(query=symbol_name, limit=25)
        verified_paths: list[str] = []
        seen: set[str] = set()
        for sym in hits:
            if sym.name.lower() != symbol_name.lower():
                continue
            if sym.file_path in seen:
                continue
            try:
                safe_resolve_workspace_file(root, sym.file_path, config=self.config)
            except (FileResolutionError, SensitiveFileAccessError, WorkspaceBoundaryError):
                continue
            seen.add(sym.file_path)
            verified_paths.append(sym.file_path)
        return verified_paths

    @staticmethod
    def format_ambiguous_message(relative_paths: list[str]) -> str:
        """Format the interactive selection prompt for multiple matching files."""
        lines = [f"I found {len(relative_paths)} matching files:\n"]
        for idx, rel in enumerate(relative_paths, start=1):
            lines.append(f"{idx}. ./{rel}")
        lines.append("\nPlease select the file you want to inspect (enter number or click an option).")
        return "\n".join(lines)
