"""Foundation tests for Phase 1 of EWW Gravity."""

import importlib
import importlib.metadata
import tomllib
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_package_and_subpackages_importable() -> None:
    """Verify the root package and all Phase 1 subpackages can be imported."""
    package = importlib.import_module("ewwgravity")
    assert package.__version__ == "0.1.0"

    subpackages = [
        "ewwgravity.cli",
        "ewwgravity.cli.main",
        "ewwgravity.interface",
        "ewwgravity.agents",
        "ewwgravity.workflow",
        "ewwgravity.tools",
        "ewwgravity.core",
        "ewwgravity.database",
    ]
    for module_name in subpackages:
        module = importlib.import_module(module_name)
        assert module is not None


def test_cli_entry_point_exists_and_is_registered() -> None:
    """Verify the CLI main entry point exists and is registered as a script."""
    from ewwgravity.cli.main import main

    assert callable(main)

    entry_points = importlib.metadata.entry_points(group="console_scripts")
    ewwgravity_eps = [ep for ep in entry_points if ep.name == "ewwgravity"]
    assert len(ewwgravity_eps) == 1
    assert ewwgravity_eps[0].value == "ewwgravity.cli.main:main"


def test_cli_launches_textual_application(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify running main() launches the EWW Gravity Textual application."""
    from ewwgravity.cli.main import main
    from ewwgravity.interface.app import EWWGravityApp

    launched = False

    def fake_run(self: EWWGravityApp) -> None:
        nonlocal launched
        launched = True

    monkeypatch.setattr(EWWGravityApp, "run", fake_run)
    main()
    assert launched is True


def test_cli_launches_from_external_directory_with_active_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify running main() outside source dir sets active workspace to CWD."""
    from ewwgravity.cli.main import main
    from ewwgravity.interface.app import EWWGravityApp

    captured_workspace: Path | None = None

    def fake_run(self: EWWGravityApp) -> None:
        nonlocal captured_workspace
        captured_workspace = self.context.workspace_path

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(EWWGravityApp, "run", fake_run)
    main()

    assert captured_workspace == tmp_path.resolve()


def test_cli_handles_unexpected_application_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify unexpected runtime errors exit with status 1 and stderr message."""
    from ewwgravity.cli.main import main
    from ewwgravity.interface.app import EWWGravityApp

    def fake_run(self: EWWGravityApp) -> None:
        raise RuntimeError("terminal init failure")

    monkeypatch.setattr(EWWGravityApp, "run", fake_run)
    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "Error running EWW Gravity: terminal init failure" in captured.err


def test_env_example_uses_local_ollama_without_cloud_api_keys() -> None:
    """Verify .env.example configures local Ollama and excludes cloud API keys."""
    env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")

    assert "OLLAMA_BASE_URL=http://localhost:11434" in env_example
    assert "OLLAMA_MODEL=qwen2.5-coder:7b" in env_example
    for forbidden_key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY"):
        assert forbidden_key not in env_example


def test_pyproject_configuration_is_valid() -> None:
    """Verify pyproject.toml defines required metadata, dependencies, and scripts."""
    pyproject_path = PROJECT_ROOT / "pyproject.toml"
    assert pyproject_path.is_file()

    with pyproject_path.open("rb") as file:
        data = tomllib.load(file)

    project = data["project"]
    assert project["name"] == "ewwgravity"
    assert project["version"] == "0.1.0"
    assert project["scripts"]["ewwgravity"] == "ewwgravity.cli.main:main"

    dependencies = " ".join(project["dependencies"])
    for package_name in ("textual", "langgraph", "pydantic", "python-dotenv"):
        assert package_name in dependencies

    assert "dev" in project["optional-dependencies"]
