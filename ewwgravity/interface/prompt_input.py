"""Interactive prompt input component for EWW Gravity."""

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import Input, Static


class PromptInputPanel(Vertical):
    """Bottom prompt input bar with submission and keyboard hint display."""

    class PromptSubmitted(Message):
        """Posted when the user submits a non-empty prompt."""

        def __init__(self, text: str) -> None:
            """Initialize the message with the submitted prompt text."""
            super().__init__()
            self.text = text

    DEFAULT_CSS = """
    PromptInputPanel {
        height: auto;
        padding: 1 2;
        background: #16181d;
        border-top: solid #333844;
    }

    PromptInputPanel #prompt-row {
        height: auto;
        align: left middle;
        border: round #ff7a59;
        background: #111317;
        padding: 0 1;
    }

    PromptInputPanel #prompt-prefix {
        width: 2;
        color: #ff7a59;
        text-style: bold;
        content-align: left middle;
    }

    PromptInputPanel #prompt-input {
        width: 1fr;
        border: none;
        background: #111317;
        color: #f3f5f9;
        padding: 0;
    }

    PromptInputPanel #prompt-input:focus {
        border: none;
    }

    PromptInputPanel #shortcut-hints {
        color: #8b94a3;
        margin-top: 1;
        padding-left: 1;
    }
    """

    def compose(self) -> ComposeResult:
        """Compose the prompt input box and keyboard shortcut hints."""
        with Horizontal(id="prompt-row"):
            yield Static(">", id="prompt-prefix")
            yield Input(
                placeholder="Write your prompt here...",
                id="prompt-input",
            )
        yield Static(
            "Enter: Submit prompt  •  Ctrl+C: Exit  •  Ctrl+Q: Quit",
            id="shortcut-hints",
        )

    def focus_input(self) -> None:
        """Set focus onto the text input field."""
        self.query_one("#prompt-input", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Handle Enter key submission, clearing input and guarding empty text."""
        event.stop()
        submitted_text = event.value.strip()
        event.input.value = ""

        if not submitted_text:
            return

        self.post_message(self.PromptSubmitted(submitted_text))
