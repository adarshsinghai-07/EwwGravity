"""Header branding component for the EWW Gravity terminal interface."""

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Static

from ewwgravity import __version__
from ewwgravity.core.commands import format_mode_label
from ewwgravity.core.ollama_client import OllamaStatusState
from ewwgravity.core.session import OperatingMode


class HeaderPanel(Vertical):
    """Displays EWW Gravity branding, version, active mode, and Ollama status."""

    DEFAULT_CSS = """
    HeaderPanel {
        height: auto;
        padding: 1 2;
        background: #16181d;
        border-bottom: heavy #ff7a59;
    }

    HeaderPanel #header-row {
        height: auto;
        align: left middle;
    }

    HeaderPanel #header-brand {
        width: 1fr;
        height: auto;
    }

    HeaderPanel #header-title {
        color: #ff7a59;
        text-style: bold;
    }

    HeaderPanel #header-version {
        color: #9aa4b2;
    }

    HeaderPanel #header-status-group {
        width: auto;
        height: auto;
        align: right middle;
    }

    HeaderPanel #header-mode {
        width: auto;
        padding: 0 1;
        background: #1b1e25;
        border: round #333844;
        color: #d6dce6;
        text-style: bold;
    }

    HeaderPanel #header-mode.mode-chat {
        border: round #58a6ff;
        color: #79c0ff;
    }

    HeaderPanel #header-mode.mode-agent {
        border: round #ff7a59;
        color: #ff9e85;
    }

    HeaderPanel #ollama-status {
        width: auto;
        color: #8b94a3;
        margin-top: 0;
        text-align: right;
    }

    HeaderPanel #ollama-status.ollama-ok {
        color: #7ee787;
    }

    HeaderPanel #ollama-status.ollama-busy {
        color: #79c0ff;
    }

    HeaderPanel #ollama-status.ollama-error {
        color: #ff7b72;
    }
    """

    def __init__(
        self,
        mode: OperatingMode = OperatingMode.STARTUP,
        ollama_status: OllamaStatusState = OllamaStatusState.CHECKING,
        *,
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        """Initialize the header panel with active mode and Ollama status."""
        super().__init__(id=id, classes=classes)
        self._mode = mode
        self._ollama_status = ollama_status

    def compose(self) -> ComposeResult:
        """Compose branding, version, mode badge, and Ollama status line."""
        with Horizontal(id="header-row"):
            with Vertical(id="header-brand"):
                yield Static("EWW GRAVITY", id="header-title")
                yield Static(f"Version: {__version__}", id="header-version")
            with Vertical(id="header-status-group"):
                yield Static(
                    f"Mode: {format_mode_label(self._mode)}",
                    id="header-mode",
                    classes=f"mode-{self._mode.value}",
                )
                yield Static(
                    f"Ollama: {self._ollama_status.value}",
                    id="ollama-status",
                )

    def set_mode(self, mode: OperatingMode) -> None:
        """Update the displayed operating mode immediately."""
        self._mode = mode
        mode_widget = self.query_one("#header-mode", Static)
        mode_widget.update(f"Mode: {format_mode_label(mode)}")
        for candidate in OperatingMode:
            mode_widget.set_class(candidate == mode, f"mode-{candidate.value}")

    def set_ollama_status(self, status: OllamaStatusState) -> None:
        """Update the displayed local Ollama status label and styling."""
        self._ollama_status = status
        status_widget = self.query_one("#ollama-status", Static)
        status_widget.update(f"Ollama: {status.value}")

        is_ok = status in {
            OllamaStatusState.CONNECTED,
            OllamaStatusState.MODEL_AVAILABLE,
            OllamaStatusState.COMPLETED,
        }
        is_busy = status in {
            OllamaStatusState.CHECKING,
            OllamaStatusState.GENERATING,
        }
        is_error = status in {
            OllamaStatusState.MODEL_MISSING,
            OllamaStatusState.UNAVAILABLE,
            OllamaStatusState.CONNECTION_ERROR,
        }
        status_widget.set_class(is_ok, "ollama-ok")
        status_widget.set_class(is_busy, "ollama-busy")
        status_widget.set_class(is_error, "ollama-error")
