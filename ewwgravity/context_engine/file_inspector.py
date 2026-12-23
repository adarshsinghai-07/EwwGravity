"""Safe file metadata inspection with streaming hashing and line counting."""

from __future__ import annotations

import hashlib
from pathlib import Path

from ewwgravity.agents.explorer import EXTENSION_LANGUAGES
from ewwgravity.agents.explorer_models import ExplorerConfig
from ewwgravity.context_engine.file_reader import (
    detect_file_encoding,
    safe_resolve_workspace_file,
)
from ewwgravity.context_engine.models import FileMetadata

EXTRA_LANGUAGE_MAP: dict[str, str] = {
    ".md": "Markdown",
    ".markdown": "Markdown",
    ".json": "JSON",
    ".yaml": "YAML",
    ".yml": "YAML",
    ".toml": "TOML",
    ".sql": "SQL",
    ".sh": "Shell",
    ".bash": "Shell",
    ".zsh": "Shell",
    ".ps1": "PowerShell",
    ".bat": "Batch",
    ".cmd": "Batch",
    ".txt": "Text",
    ".xml": "XML",
    ".ini": "Config",
    ".cfg": "Config",
    ".vue": "Vue",
    ".svelte": "Svelte",
}

BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".bmp",
        ".ico",
        ".webp",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".7z",
        ".rar",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".pyc",
        ".pyo",
        ".whl",
        ".sqlite",
        ".db",
        ".mp3",
        ".mp4",
        ".wav",
        ".woff",
        ".woff2",
        ".ttf",
        ".eot",
    }
)


def detect_language(path: Path) -> str:
    """Identify language from file extension or well-known filename."""
    ext = path.suffix.lower()
    if ext in EXTENSION_LANGUAGES:
        return EXTENSION_LANGUAGES[ext]
    if ext in EXTRA_LANGUAGE_MAP:
        return EXTRA_LANGUAGE_MAP[ext]
    lower_name = path.name.lower()
    if lower_name == "dockerfile":
        return "Dockerfile"
    if lower_name == "makefile":
        return "Makefile"
    return "Text" if ext in {".log", ".csv", ".env.example"} else "Unknown"


def inspect_file(
    workspace_root: Path | str,
    relative_path: str | Path,
    *,
    config: ExplorerConfig | None = None,
) -> FileMetadata:
    """Inspect file metadata safely using chunked streaming for huge files."""
    root = Path(workspace_root).resolve()
    resolved = safe_resolve_workspace_file(root, relative_path, config=config)
    rel_posix = resolved.relative_to(root).as_posix()
    stat = resolved.stat()
    ext = resolved.suffix.lower()

    encoding, is_bin = detect_file_encoding(resolved)
    if ext in BINARY_EXTENSIONS:
        is_bin = True
        encoding = "binary"

    sha256 = hashlib.sha256()
    line_count = 0
    last_byte_was_newline = True
    total_read = 0

    with resolved.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            sha256.update(chunk)
            total_read += len(chunk)
            if not is_bin:
                line_count += chunk.count(b"\n")
                last_byte_was_newline = chunk.endswith(b"\n")

    if not is_bin and total_read > 0 and not last_byte_was_newline:
        line_count += 1

    language = "Binary" if is_bin else detect_language(resolved)

    return FileMetadata(
        relative_path=rel_posix,
        extension=ext,
        size_bytes=stat.st_size,
        line_count=line_count,
        encoding=encoding,
        is_binary=is_bin,
        modified_timestamp=stat.st_mtime,
        content_hash=sha256.hexdigest(),
        language=language,
        is_sensitive=False,
        is_supported_text=not is_bin,
    )
