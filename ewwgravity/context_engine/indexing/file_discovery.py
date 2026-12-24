"""Workspace-confined file discovery and SHA-256 content-hash tracking."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from ewwgravity.agents.explorer import is_sensitive_file
from ewwgravity.agents.explorer_models import SAFE_DOTENV_TEMPLATES, ExplorerConfig
from ewwgravity.context_engine.file_inspector import BINARY_EXTENSIONS, detect_language
from ewwgravity.context_engine.file_reader import is_binary_sample
from ewwgravity.context_engine.indexing.models import IndexConfig

_SECRET_VALUE_RE = re.compile(
    r"(?:sk_live_|ghp_|AIza[0-9A-Za-z_-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)",
)


@dataclass
class DiscoveredFile:
    """Eligible repository file with hash and OS metadata."""

    relative_path: str
    extension: str
    language: str
    size_bytes: int
    modified_timestamp: float
    content_hash: str
    is_binary: bool = False


@dataclass
class DiscoveryReport:
    """Result of scanning a workspace safely for eligible indexable files."""

    files: list[DiscoveredFile] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class FileDiscovery:
    """Discovers indexable files strictly inside active workspace boundaries."""

    def __init__(self, config: IndexConfig | None = None) -> None:
        self.config = config or IndexConfig()
        self._explorer_cfg = ExplorerConfig(
            ignored_directories=self.config.excluded_directories
            | self.config.extra_excluded_directories,
            sensitive_filenames=self.config.sensitive_filenames,
            sensitive_extensions=self.config.sensitive_extensions,
        )

    def discover(self, workspace_root: Path | str) -> DiscoveryReport:
        """Scan workspace recursively ignoring caches, symlinks out, and secrets."""
        root = Path(workspace_root).resolve()
        report = DiscoveryReport()
        if not root.exists() or not root.is_dir():
            report.warnings.append(f"Workspace directory unavailable: {root}")
            return report

        excluded_lower = {
            d.lower() for d in self._explorer_cfg.ignored_directories
        }
        visited_dirs: set[Path] = {root}

        for current_dir, dirnames, filenames in os.walk(root):
            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                low = dname.lower()
                if dname in self._explorer_cfg.ignored_directories or low in excluded_lower:
                    continue
                if low.endswith(".egg-info"):
                    continue
                dpath = Path(current_dir) / dname
                try:
                    resolved_dir = dpath.resolve()
                except OSError:
                    continue
                if dpath.is_symlink() and not resolved_dir.is_relative_to(root):
                    rel_dir = Path(current_dir, dname).relative_to(root).as_posix()
                    report.skipped.append((rel_dir, "outside_workspace_symlink"))
                    continue
                if resolved_dir in visited_dirs:
                    continue
                visited_dirs.add(resolved_dir)
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                full_path = Path(current_dir) / fname
                try:
                    rel_raw = full_path.relative_to(root)
                except ValueError:
                    continue
                rel_posix = rel_raw.as_posix()

                try:
                    resolved_file = full_path.resolve()
                except OSError:
                    report.skipped.append((rel_posix, "unreadable_path"))
                    continue

                if not resolved_file.is_relative_to(root):
                    report.skipped.append((rel_posix, "outside_workspace_symlink"))
                    continue

                if is_sensitive_file(rel_raw, self._explorer_cfg):
                    report.skipped.append((rel_posix, "sensitive_file"))
                    continue

                try:
                    stat = resolved_file.stat()
                except OSError as exc:
                    report.skipped.append((rel_posix, f"inaccessible:{exc}"))
                    continue

                if stat.st_size > self.config.max_file_size_bytes:
                    report.skipped.append((rel_posix, "exceeds_max_file_size"))
                    continue

                try:
                    content_hash, is_bin, has_real_secret = self._hash_and_check(
                        resolved_file, rel_raw
                    )
                except OSError as exc:
                    report.skipped.append((rel_posix, f"read_error:{exc}"))
                    continue

                if has_real_secret:
                    report.skipped.append((rel_posix, "contains_secret_material"))
                    continue

                ext = resolved_file.suffix.lower()
                if ext in BINARY_EXTENSIONS:
                    is_bin = True

                language = "Binary" if is_bin else detect_language(resolved_file)
                report.files.append(
                    DiscoveredFile(
                        relative_path=rel_posix,
                        extension=ext,
                        language=language,
                        size_bytes=stat.st_size,
                        modified_timestamp=stat.st_mtime,
                        content_hash=content_hash,
                        is_binary=is_bin,
                    )
                )

                if len(report.files) >= self.config.max_files:
                    report.warnings.append(
                        f"Repository discovery capped at {self.config.max_files} files."
                    )
                    return report

        return report

    @staticmethod
    def _hash_and_check(
        resolved_file: Path, rel_raw: Path
    ) -> tuple[str, bool, bool]:
        """Compute SHA-256 hash streamingly, check binary sample and example-env secrets."""
        sha256 = hashlib.sha256()
        first_chunk = b""
        with resolved_file.open("rb") as handle:
            while True:
                chunk = handle.read(65536)
                if not chunk:
                    break
                if not first_chunk:
                    first_chunk = chunk[:8192]
                sha256.update(chunk)

        is_bin = is_binary_sample(first_chunk)
        has_secret = False
        if not is_bin and rel_raw.name.lower() in SAFE_DOTENV_TEMPLATES:
            sample_text = first_chunk.decode("utf-8", errors="ignore")
            if _SECRET_VALUE_RE.search(sample_text):
                has_secret = True

        return sha256.hexdigest(), is_bin, has_secret


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using bounded chunked I/O."""
    sha256 = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            sha256.update(chunk)
    return sha256.hexdigest()
