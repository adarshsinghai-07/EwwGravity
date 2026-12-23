"""Current workspace display component for EWW Gravity."""

from pathlib import Path

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static

from ewwgravity.core.workspace import (
    WorkspaceInfo,
    detect_workspace,
    validate_workspace,
)


class WorkspacePanel(Vertical):
    """Displays the active working directory and validation status."""

    DEFAULT_CSS = """
    WorkspacePanel {
        height: auto;
        padding: 1 2;
        background: #1b1e25;
        border: round #333844;
    }

    WorkspacePanel #workspace-title {
        color: #ff7a59;
        text-style: bold;
    }

    WorkspacePanel #workspace-path {
        width: 100%;
        height: auto;
        color: #e5e9f0;
        margin-top: 0;
    }

    WorkspacePanel #workspace-status {
        width: 100%;
        height: auto;
        margin-top: 1;
    }

    WorkspacePanel #workspace-status.workspace-ok {
        color: #7ee787;
    }

    WorkspacePanel #workspace-status.workspace-error {
        color: #ff7b72;
        text-style: bold;
    }
    """

    def __init__(
        self,
        workspace: WorkspaceInfo | None = None,
        workspace_path: Path | None = None,
        *,
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        """Initialize the workspace panel with validated workspace metadata."""
        super().__init__(id=id, classes=classes)
        if workspace is not None:
            self._workspace = workspace
        else:
            detected = detect_workspace(workspace_path)
            self._workspace = validate_workspace(detected)

    @property
    def workspace_info(self) -> WorkspaceInfo:
        """Return the validated workspace metadata."""
        return self._workspace

    @property
    def workspace_path(self) -> Path:
        """Return the displayed working directory path."""
        return self._workspace.root

    def compose(self) -> ComposeResult:
        """Compose the current project directory and validation status."""
        status_class = (
            "workspace-ok" if self._workspace.is_valid else "workspace-error"
        )
        yield Static("Current Project:", id="workspace-title")
        yield Static(str(self._workspace.root), id="workspace-path")
        yield Static(
            f"Status: {self._workspace.status_message}",
            id="workspace-status",
            classes=status_class,
        )
