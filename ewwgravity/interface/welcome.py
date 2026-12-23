"""Welcome and getting started component for EWW Gravity."""

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static


class WelcomePanel(Vertical):
    """Displays the welcome message and example starter commands."""

    DEFAULT_CSS = """
    WelcomePanel {
        height: auto;
        padding: 1 2;
        background: #1b1e25;
        border: round #333844;
    }

    WelcomePanel #welcome-title {
        color: #f3f5f9;
        text-style: bold;
    }

    WelcomePanel #welcome-subtitle {
        color: #b4bcc8;
        margin-bottom: 1;
    }

    WelcomePanel #getting-started-title {
        color: #ff7a59;
        text-style: bold;
        margin-top: 1;
        margin-bottom: 0;
    }

    WelcomePanel .example-command {
        color: #d6dce6;
        padding-left: 1;
    }

    WelcomePanel #getting-started-note {
        color: #7d8694;
        margin-top: 1;
    }
    """

    def compose(self) -> ComposeResult:
        """Compose the welcome banner and getting started examples."""
        yield Static("Welcome to EWW Gravity!", id="welcome-title")
        yield Static(
            "Your autonomous AI coding assistant.",
            id="welcome-subtitle",
        )
        yield Static("Getting Started", id="getting-started-title")
        yield Static(
            "/chat Explain how this project works.",
            classes="example-command",
            id="cmd-example-chat",
        )
        yield Static(
            "/agent Create a responsive login page.",
            classes="example-command",
            id="cmd-example-agent",
        )
        yield Static(
            "/help Show available commands.",
            classes="example-command",
            id="cmd-example-help",
        )
        yield Static(
            "Use /chat for read-only Q&A, /agent for coding tasks, or /help for commands.",
            id="getting-started-note",
        )
