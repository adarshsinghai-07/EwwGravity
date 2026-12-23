"""Tests for Phase 3 workspace detection, validation, isolation, and context."""

from pathlib import Path

import pytest

import ewwgravity
from ewwgravity.core.context import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    OperatingMode,
    create_app_context,
)
from ewwgravity.core.workspace import (
    PathTraversalError,
    WorkspaceValidationError,
    detect_workspace,
    resolve_workspace_path,
    validate_workspace,
)


def test_workspace_detection_uses_current_directory_not_install_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify detect_workspace uses CWD and not EWW Gravity's install dir."""
    install_dir = Path(ewwgravity.__file__).resolve().parent.parent
    external_project = tmp_path / "external_project"
    external_project.mkdir()

    monkeypatch.chdir(external_project)
    detected = detect_workspace()

    assert detected == external_project.resolve()
    assert detected != install_dir


def test_workspace_paths_are_resolved_cleanly(tmp_path: Path) -> None:
    """Verify relative segments in workspace path resolve to an absolute path."""
    nested = tmp_path / "alpha" / "beta"
    nested.mkdir(parents=True)
    unnormalized = nested / ".." / "beta"

    detected = detect_workspace(unnormalized)
    assert detected.is_absolute()
    assert detected == nested.resolve()


def test_valid_workspace_does_not_modify_target_files(tmp_path: Path) -> None:
    """Verify validating a workspace performs no file creation or changes."""
    existing_file = tmp_path / "sample.txt"
    existing_file.write_text("unchanged", encoding="utf-8")

    info = validate_workspace(tmp_path)

    assert info.is_valid is True
    assert info.error is None
    assert info.root == tmp_path.resolve()
    assert list(tmp_path.iterdir()) == [existing_file]
    assert existing_file.read_text(encoding="utf-8") == "unchanged"


def test_invalid_workspace_directory_handled_gracefully(tmp_path: Path) -> None:
    """Verify missing directories and non-directory paths fail cleanly."""
    missing = tmp_path / "does_not_exist"
    missing_info = validate_workspace(missing)
    assert missing_info.is_valid is False
    assert missing_info.error is not None
    assert "does not exist" in missing_info.error

    file_path = tmp_path / "not_a_dir.txt"
    file_path.write_text("hello", encoding="utf-8")
    file_info = validate_workspace(file_path)
    assert file_info.is_valid is False
    assert file_info.error is not None
    assert "not a directory" in file_info.error


def test_permission_error_during_validation_handled_gracefully(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PermissionError when inspecting workspace returns a friendly error."""

    def raise_permission_error(path: Path) -> object:
        raise PermissionError("access denied")

    monkeypatch.setattr("ewwgravity.core.workspace.os.scandir", raise_permission_error)
    info = validate_workspace(tmp_path)

    assert info.is_valid is False
    assert info.error is not None
    assert "Permission denied" in info.error


def test_create_app_context_handles_cwd_os_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify create_app_context does not crash if Path.cwd() raises OSError."""

    def raise_os_error() -> Path:
        raise FileNotFoundError("current directory unavailable")

    monkeypatch.setattr(
        "ewwgravity.core.workspace.Path.cwd",
        staticmethod(raise_os_error),
    )
    context = create_app_context()

    assert context.workspace.is_valid is False
    assert context.workspace.error is not None
    assert "Unable to detect current working directory" in context.workspace.error


def test_relative_paths_resolve_inside_workspace(tmp_path: Path) -> None:
    """Verify relative paths resolve strictly inside the active workspace."""
    subdir = tmp_path / "src"
    subdir.mkdir()

    resolved_root = resolve_workspace_path(tmp_path, ".")
    resolved_file = resolve_workspace_path(tmp_path, "src/main.py")
    resolved_nested = resolve_workspace_path(tmp_path, "src/../README.md")

    assert resolved_root == tmp_path.resolve()
    assert resolved_file == (tmp_path / "src" / "main.py").resolve()
    assert resolved_nested == (tmp_path / "README.md").resolve()


def test_path_traversal_outside_workspace_is_rejected(tmp_path: Path) -> None:
    """Verify relative and absolute paths escaping the workspace are blocked."""
    workspace = tmp_path / "project"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    with pytest.raises(PathTraversalError):
        resolve_workspace_path(workspace, "../outside/secret.txt")

    with pytest.raises(PathTraversalError):
        resolve_workspace_path(workspace, "nested/../../outside/secret.txt")

    with pytest.raises(PathTraversalError):
        resolve_workspace_path(workspace, outside / "secret.txt")


def test_app_context_structure_and_ollama_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AppContext exposes workspace, mode, session, and Ollama defaults."""
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.chdir(tmp_path)

    context = create_app_context()

    assert context.app_version == ewwgravity.__version__
    assert context.workspace_path == tmp_path.resolve()
    assert context.workspace.is_valid is True
    assert context.mode == OperatingMode.STARTUP
    assert context.ollama.base_url == DEFAULT_OLLAMA_BASE_URL
    assert context.ollama.model == DEFAULT_OLLAMA_MODEL
    assert context.ollama.model == "qwen2.5-coder:7b"
    assert context.session.session_id

    assert context.resolve_path("notes.md") == (tmp_path / "notes.md").resolve()


def test_app_context_resolve_path_rejects_invalid_workspace(tmp_path: Path) -> None:
    """Verify AppContext.resolve_path refuses operations on invalid workspaces."""
    context = create_app_context(tmp_path / "missing")

    with pytest.raises(WorkspaceValidationError):
        context.resolve_path("file.txt")
