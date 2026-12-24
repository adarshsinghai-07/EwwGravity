"""Ephemeral white-box live execution trace widget for EWW Gravity."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static

MAX_VISIBLE_HISTORY = 12


class LiveTracePanel(Vertical):
    """Displays real-time white-box exploration and extraction steps while processing.

    Mounted temporarily inside the active conversation entry and removed as soon
    as the response completes, leaving only the clean user/assistant exchange.
    """

    DEFAULT_CSS = """
    LiveTracePanel {
        height: auto;
        margin: 0 0 1 0;
        padding: 1 2;
        background: #131720;
        border: round #2f3b52;
    }

    LiveTracePanel .live-trace-title {
        color: #ff9e85;
        text-style: bold;
        margin-bottom: 0;
    }

    LiveTracePanel .live-trace-history {
        height: auto;
    }

    LiveTracePanel .live-trace-done {
        color: #8b94a3;
        height: auto;
    }

    LiveTracePanel .generating-indicator {
        color: #79c0ff;
        text-style: italic;
        height: auto;
    }
    """

    def __init__(
        self,
        initial_status: str = "Starting pipeline...",
        *,
        title: str = "Live Pipeline Trace (White-Box)",
        **kwargs: object,
    ) -> None:
        super().__init__(classes="live-trace-panel", **kwargs)
        self._title = title
        self._active_text = initial_status.strip() or "Starting pipeline..."
        self.events: list[str] = [self._active_text]

    def compose(self) -> ComposeResult:
        """Compose the trace header, completed history stack, and active spinner line."""
        yield Static(self._title, classes="live-trace-title")
        yield Vertical(classes="live-trace-history")
        yield Static(f"  ● {self._active_text}", classes="generating-indicator")

    async def add_event(self, event_text: str) -> None:
        """Promote previous active stage to completed history and display the new stage."""
        cleaned = " ".join(event_text.strip().splitlines())
        if not cleaned or cleaned == self._active_text:
            return
        self.events.append(cleaned)
        if not self.is_mounted:
            self._active_text = cleaned
            return

        history = self.query_one(".live-trace-history", Vertical)
        await history.mount(
            Static(f"  ✓ {self._active_text}", classes="live-trace-done")
        )
        while len(history.children) > MAX_VISIBLE_HISTORY:
            await history.children[0].remove()

        self._active_text = cleaned
        active = self.query_one(".generating-indicator", Static)
        active.update(f"  ● {cleaned}")
