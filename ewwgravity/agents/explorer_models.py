"""Pydantic models and configuration for the Phase 7 Explorer Agent."""

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_IGNORED_DIRECTORIES: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        "env",
        "dist",
        "build",
        ".next",
        ".nuxt",
        ".cache",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".tox",
        ".nox",
        ".idea",
        ".vscode",
        "target",
        "coverage",
        "htmlcov",
        ".eggs",
    }
)

DEFAULT_SENSITIVE_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".env.local",
        ".env.development",
        ".env.production",
        ".env.test",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        ".npmrc",
        ".pypirc",
        ".netrc",
        "credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "service-account.json",
        "htpasswd",
    }
)

DEFAULT_SENSITIVE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".jks",
        ".keystore",
        ".crt",
        ".cer",
        ".kdbx",
        ".ovpn",
    }
)

SAFE_DOTENV_TEMPLATES: frozenset[str] = frozenset(
    {
        ".env.example",
        ".env.sample",
        ".env.template",
    }
)


class ExplorerConfig(BaseModel):
    """Configurable scan limits and exclusion rules for ExplorerAgent."""

    max_depth: int = Field(default=6, ge=1, le=20)
    max_files: int = Field(default=300, ge=1, le=5000)
    max_directories: int = Field(default=150, ge=1, le=2000)
    max_file_size_bytes: int = Field(default=64 * 1024, ge=256)
    max_source_chars_for_model: int = Field(default=12000, ge=500)
    max_files_for_model: int = Field(default=6, ge=1, le=20)
    ignored_directories: frozenset[str] = DEFAULT_IGNORED_DIRECTORIES
    sensitive_filenames: frozenset[str] = DEFAULT_SENSITIVE_FILENAMES
    sensitive_extensions: frozenset[str] = DEFAULT_SENSITIVE_EXTENSIONS


class FileClassification(StrEnum):
    """High-level role of a file inside a project workspace."""

    SOURCE = "source"
    CONFIG = "config"
    TEST = "test"
    DOCUMENTATION = "documentation"
    OTHER = "other"


class FileEntry(BaseModel):
    """Metadata for a single scanned file inside the active workspace."""

    relative_path: str
    extension: str
    size_bytes: int
    classification: FileClassification
    language: str | None = None
    is_important: bool = False
    is_entry_point_candidate: bool = False


class SkippedEntry(BaseModel):
    """Record explaining why a path was excluded or skipped during scanning."""

    relative_path: str
    reason: str


class TechnologyDetection(BaseModel):
    """Technology or framework detection backed by workspace evidence."""

    name: str
    evidence: str
    confidence: Literal["confirmed", "possible"]


class ConfigSummary(BaseModel):
    """Sanitized metadata extracted from a safe project configuration file."""

    relative_path: str
    project_name: str | None = None
    version: str | None = None
    description: str | None = None
    dependencies: list[str] = Field(default_factory=list)
    dev_dependencies: list[str] = Field(default_factory=list)
    entry_points: list[str] = Field(default_factory=list)
    build_tools: list[str] = Field(default_factory=list)
    test_tools: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ModuleExplanation(BaseModel):
    """Summary of a key module and its component relationships."""

    relative_path: str
    responsibility: str
    relationships: list[str] = Field(default_factory=list)


class AIProjectInsights(BaseModel):
    """Model-generated interpretations, kept separate from confirmed facts."""

    available: bool = False
    model_used: str | None = None
    likely_entry_points: list[str] = Field(default_factory=list)
    main_modules: list[ModuleExplanation] = Field(default_factory=list)
    architectural_observations: list[str] = Field(default_factory=list)
    status_note: str = ""


class ExplorationRequest(BaseModel):
    """Structured inspection task dispatched from ManagerAgent to ExplorerAgent."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    task_id: str
    instruction: str
    workspace_root: Path
    max_depth: int | None = None
    max_files: int | None = None


class ProjectAnalysisReport(BaseModel):
    """Validated project-analysis report returned by ExplorerAgent."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    workspace_root: Path
    project_name: str | None = None
    project_description: str | None = None
    directories: list[str] = Field(default_factory=list)
    directory_tree: list[str] = Field(default_factory=list)
    important_files: list[str] = Field(default_factory=list)
    discovered_files: list[str] = Field(default_factory=list)
    programming_languages: dict[str, int] = Field(default_factory=dict)
    technologies: list[TechnologyDetection] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    entry_points: list[str] = Field(default_factory=list)
    main_modules: list[ModuleExplanation] = Field(default_factory=list)
    configurations: list[ConfigSummary] = Field(default_factory=list)
    test_files: list[str] = Field(default_factory=list)
    ai_insights: AIProjectInsights = Field(default_factory=AIProjectInsights)
    skipped_items: list[SkippedEntry] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    scanned_file_count: int = 0
    scanned_dir_count: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
