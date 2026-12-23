"""Tests for the Phase 7 Explorer Agent and Manager Agent delegation."""

import asyncio
import json
import os
from pathlib import Path

import httpx
import pytest

import ewwgravity
from ewwgravity.agents.explorer import (
    ExplorerAgent,
    WorkspaceScanner,
    format_explorer_summary,
    is_sensitive_file,
    safe_read_workspace_file,
)
from ewwgravity.agents.explorer_models import (
    ExplorationRequest,
    ExplorerConfig,
    ProjectAnalysisReport,
)
from ewwgravity.agents.manager import ManagerAgent
from ewwgravity.agents.models import (
    ManagedTask,
    SpecialistRole,
    TaskCategory,
    TaskState,
)
from ewwgravity.core.context import create_app_context
from ewwgravity.core.ollama_client import OllamaClient


def _build_sample_project(root: Path) -> None:
    """Populate a temporary multi-file project for Explorer Agent tests."""
    (root / "src" / "myapp").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / ".git").mkdir()
    (root / "node_modules" / "pkg").mkdir(parents=True)
    (root / "__pycache__").mkdir()
    (root / ".venv" / "lib").mkdir(parents=True)

    (root / "pyproject.toml").write_text(
        (
            '[project]\n'
            'name = "sample-app"\n'
            'version = "1.2.3"\n'
            'description = "Sample project"\n'
            'dependencies = ["fastapi>=0.110.0", "pydantic>=2.0"]\n\n'
            '[project.scripts]\n'
            'sample-cli = "myapp.main:run"\n\n'
            '[tool.pytest.ini_options]\n'
            'testpaths = ["tests"]\n'
        ),
        encoding="utf-8",
    )
    (root / "package.json").write_text(
        json.dumps(
            {
                "name": "sample-web",
                "version": "0.1.0",
                "dependencies": {"react": "^18.0.0"},
                "scripts": {"test": "vitest"},
            }
        ),
        encoding="utf-8",
    )
    (root / ".gitignore").write_text(".env\n__pycache__/\n", encoding="utf-8")
    (root / ".env").write_text("SECRET_TOKEN=top_secret_123\n", encoding="utf-8")
    (root / ".env.example").write_text("APP_ENV=dev\n", encoding="utf-8")
    (root / "private.key").write_text("PRIVATE KEY DATA", encoding="utf-8")
    (root / "credentials.json").write_text('{"password": "123"}', encoding="utf-8")

    (root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (root / "node_modules" / "pkg" / "index.js").write_text("module.exports={};", encoding="utf-8")
    (root / "__pycache__" / "mod.pyc").write_bytes(b"\x00\x01")
    (root / ".venv" / "lib" / "site.py").write_text("", encoding="utf-8")

    (root / "src" / "myapp" / "main.py").write_text(
        'def run() -> None:\n    print("hello")\n',
        encoding="utf-8",
    )
    (root / "src" / "myapp" / "ui.ts").write_text(
        "export const greet = (): string => 'hi';\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_main.py").write_text(
        "def test_ok() -> None:\n    assert True\n",
        encoding="utf-8",
    )


def test_explorer_agent_initialization_and_active_workspace(tmp_path: Path) -> None:
    """Verify ExplorerAgent is read-only and inspects target, not install dir."""
    install_dir = Path(ewwgravity.__file__).resolve().parent.parent
    _build_sample_project(tmp_path)

    explorer = ExplorerAgent()
    assert explorer.read_only is True

    context = create_app_context(tmp_path)
    request = ExplorationRequest(
        task_id="task-1",
        instruction="Inspect sample project",
        workspace_root=tmp_path,
    )

    def offline_handler(request_obj: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request_obj)

    report = asyncio.run(
        explorer.inspect_workspace(
            request,
            context,
            client=OllamaClient(transport=httpx.MockTransport(offline_handler)),
        )
    )

    assert isinstance(report, ProjectAnalysisReport)
    assert report.workspace_root == tmp_path.resolve()
    assert report.workspace_root != install_dir
    assert report.project_name == "sample-app"
    assert report.project_description == "Sample project"


def test_directory_traversal_ignored_dirs_and_sensitive_exclusion(
    tmp_path: Path,
) -> None:
    """Verify traversal discovers nested files while excluding ignored/secret paths."""
    _build_sample_project(tmp_path)
    config = ExplorerConfig()
    scanner = WorkspaceScanner(config)

    dirs, files, skipped, _warnings, _limitations, tree = scanner.scan(tmp_path)
    rel_files = {entry.relative_path for entry in files}

    assert "src" in dirs
    assert "src/myapp" in dirs
    assert "tests" in dirs
    assert "src/myapp/main.py" in rel_files
    assert "src/myapp/ui.ts" in rel_files
    assert "tests/test_main.py" in rel_files
    assert ".gitignore" in rel_files
    assert ".env.example" in rel_files

    assert ".env" not in rel_files
    assert "private.key" not in rel_files
    assert "credentials.json" not in rel_files
    assert ".git/config" not in rel_files
    assert "node_modules/pkg/index.js" not in rel_files

    skipped_map = {item.relative_path: item.reason for item in skipped}
    assert skipped_map[".git"] == "ignored_directory"
    assert skipped_map["node_modules"] == "ignored_directory"
    assert skipped_map["__pycache__"] == "ignored_directory"
    assert skipped_map[".venv"] == "ignored_directory"
    assert skipped_map[".env"] == "sensitive_file"
    assert skipped_map["private.key"] == "sensitive_file"
    assert skipped_map["credentials.json"] == "sensitive_file"

    assert tree[0].endswith("/")
    assert is_sensitive_file(Path(".env"), config) is True
    assert is_sensitive_file(Path(".env.example"), config) is False


def test_large_file_and_path_traversal_prevention(tmp_path: Path) -> None:
    """Verify oversized files and paths escaping workspace are blocked."""
    outside = tmp_path / "outside.txt"
    outside.write_text("external", encoding="utf-8")

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    big_file = workspace / "huge.py"
    big_file.write_text("x = 1\n" * 500, encoding="utf-8")

    config = ExplorerConfig(max_file_size_bytes=256)
    content, reason = safe_read_workspace_file(
        workspace, "huge.py", config.max_file_size_bytes, config
    )
    assert content is None
    assert reason == "file_too_large"

    esc_content, esc_reason = safe_read_workspace_file(
        workspace, "../outside.txt", config.max_file_size_bytes, config
    )
    assert esc_content is None
    assert esc_reason == "outside_workspace"


def test_symlink_boundary_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify symlinks pointing outside the active workspace are never followed."""
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (outside_dir / "secret.py").write_text("SECRET = 1", encoding="utf-8")

    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / "ok.py").write_text("a = 1\n", encoding="utf-8")

    link_path = workspace / "escape_link"
    try:
        os.symlink(outside_dir, link_path, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation not permitted in this Windows environment")

    scanner = WorkspaceScanner(ExplorerConfig())
    dirs, files, skipped, _warnings, _, _ = scanner.scan(workspace)

    assert "escape_link" not in dirs
    assert all("secret.py" not in f.relative_path for f in files)
    assert any(
        s.relative_path == "escape_link"
        and s.reason == "outside_workspace_symlink"
        for s in skipped
    )


def test_symlink_escape_rejected_even_without_os_symlink_privilege(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify safe_read_workspace_file rejects symlinks resolving outside root."""
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "secret.txt"
    outside_file.write_text("secret", encoding="utf-8")

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    link_file = workspace / "link.txt"
    link_file.write_text("placeholder", encoding="utf-8")

    real_resolve = Path.resolve

    def fake_is_symlink(self: Path) -> bool:
        return self == link_file

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self == link_file:
            return outside_file
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)
    monkeypatch.setattr(Path, "resolve", fake_resolve)

    content, reason = safe_read_workspace_file(
        workspace, "link.txt", 1024, ExplorerConfig()
    )
    assert content is None
    assert reason == "outside_workspace"


def test_permission_error_handling_during_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PermissionError during directory scan records warning safely."""
    (tmp_path / "ok.py").write_text("x = 1\n", encoding="utf-8")
    locked = tmp_path / "locked_dir"
    locked.mkdir()

    real_scandir = os.scandir

    def fake_scandir(path: Path | str) -> object:
        if Path(path).resolve() == locked.resolve():
            raise PermissionError("Access denied")
        return real_scandir(path)

    monkeypatch.setattr("ewwgravity.agents.explorer.os.scandir", fake_scandir)

    scanner = WorkspaceScanner(ExplorerConfig())
    _, files, skipped, warnings, _, _ = scanner.scan(tmp_path)

    assert any(f.relative_path == "ok.py" for f in files)
    assert any(
        s.relative_path == "locked_dir" and s.reason == "permission_denied"
        for s in skipped
    )
    assert any("locked_dir" in w for w in warnings)


def test_language_framework_dependency_and_config_detection(tmp_path: Path) -> None:
    """Verify languages, frameworks, dependencies, and entry points are detected."""
    _build_sample_project(tmp_path)

    def offline_handler(request_obj: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request_obj)

    explorer = ExplorerAgent()
    context = create_app_context(tmp_path)
    request = ExplorationRequest(
        task_id="task-2",
        instruction="Analyze tech stack",
        workspace_root=tmp_path,
    )
    report = asyncio.run(
        explorer.inspect_workspace(
            request,
            context,
            client=OllamaClient(transport=httpx.MockTransport(offline_handler)),
        )
    )

    assert report.programming_languages["Python"] == 2
    assert report.programming_languages["TypeScript"] == 1

    tech_names = {t.name: t for t in report.technologies}
    assert tech_names["FastAPI"].confidence == "confirmed"
    assert tech_names["Pydantic"].confidence == "confirmed"
    assert tech_names["React"].confidence == "confirmed"
    assert tech_names["pytest"].confidence == "confirmed"

    assert "fastapi>=0.110.0" in report.dependencies
    assert "react@^18.0.0" in report.dependencies
    assert "sample-cli = myapp.main:run" in report.entry_points
    assert "src/myapp/main.py" in report.entry_points
    assert "tests/test_main.py" in report.test_files
    assert report.ai_insights.available is False
    assert report.limitations


def test_ollama_assisted_source_analysis_and_no_sensitive_leak(
    tmp_path: Path,
) -> None:
    """Verify Ollama analyzes safe source excerpts without receiving .env secrets."""
    _build_sample_project(tmp_path)
    captured_prompts: list[str] = []

    ai_json = json.dumps(
        {
            "likely_entry_points": ["src/myapp/main.py"],
            "main_modules": [
                {
                    "relative_path": "src/myapp/main.py",
                    "responsibility": "Application CLI entry point.",
                    "relationships": ["Tested by tests/test_main.py"],
                }
            ],
            "architectural_observations": [
                "Python backend with TypeScript UI module."
            ],
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
            )
        payload = json.loads(request.content.decode("utf-8"))
        captured_prompts.append(
            "\n".join(m["content"] for m in payload["messages"])
        )
        body = (
            json.dumps(
                {
                    "message": {"role": "assistant", "content": ai_json},
                    "done": True,
                }
            )
            + "\n"
        ).encode("utf-8")
        return httpx.Response(200, content=body)

    explorer = ExplorerAgent()
    context = create_app_context(tmp_path)
    request = ExplorationRequest(
        task_id="task-3",
        instruction="Understand architecture",
        workspace_root=tmp_path,
    )
    report = asyncio.run(
        explorer.inspect_workspace(
            request,
            context,
            client=OllamaClient(transport=httpx.MockTransport(handler)),
        )
    )

    assert report.ai_insights.available is True
    assert report.ai_insights.model_used == "qwen2.5-coder:7b"
    assert report.main_modules[0].relative_path == "src/myapp/main.py"
    assert "Python backend with TypeScript UI module." in (
        report.ai_insights.architectural_observations
    )

    assert len(captured_prompts) == 1
    assert "top_secret_123" not in captured_prompts[0]
    assert "PRIVATE KEY DATA" not in captured_prompts[0]

    summary = format_explorer_summary(report)
    assert "sample-app" in summary
    assert "top_secret_123" not in summary


def test_manager_agent_delegates_to_explorer_and_stays_read_only(
    tmp_path: Path,
) -> None:
    """Verify ManagerAgent dispatches ExplorerAgent and stores the report."""
    _build_sample_project(tmp_path)
    before_files = sorted(
        p.relative_to(tmp_path).as_posix()
        for p in tmp_path.rglob("*")
        if p.is_file()
    )

    explorer_json = json.dumps(
        {
            "likely_entry_points": ["src/myapp/main.py"],
            "main_modules": [
                {
                    "relative_path": "src/myapp/main.py",
                    "responsibility": "Main runner",
                    "relationships": [],
                }
            ],
            "architectural_observations": ["Modular Python + TS structure."],
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
            )
        body = (
            json.dumps(
                {
                    "message": {"role": "assistant", "content": explorer_json},
                    "done": True,
                }
            )
            + "\n"
        ).encode("utf-8")
        return httpx.Response(200, content=body)

    context = create_app_context(tmp_path)
    manager = ManagerAgent()
    task = ManagedTask(
        instruction="Add health check endpoint",
        workspace_root=tmp_path,
        category=TaskCategory.NEW_FEATURE,
        required_specialists=[SpecialistRole.EXPLORER, SpecialistRole.PLANNER],
        status=TaskState.WAITING_FOR_SPECIALISTS,
    )

    assert manager.requires_project_inspection(task) is True
    progress: list[str] = []

    async def on_progress(msg: str) -> None:
        progress.append(msg)

    report = asyncio.run(
        manager.dispatch_explorer(
            task,
            context,
            client=OllamaClient(transport=httpx.MockTransport(handler)),
            on_progress=on_progress,
        )
    )

    assert task.exploration_report is report
    assert report.project_name == "sample-app"
    assert progress[0] == "Explorer Agent started."
    assert progress[-1] == "Returning report to Manager Agent."

    after_files = sorted(
        p.relative_to(tmp_path).as_posix()
        for p in tmp_path.rglob("*")
        if p.is_file()
    )
    assert after_files == before_files
