"""Terminal user interface components (Textual) for EWW Gravity."""

from ewwgravity.interface.activity_panel import ActivityPanel
from ewwgravity.interface.app import EWWGravityApp
from ewwgravity.interface.header import HeaderPanel
from ewwgravity.interface.live_trace import LiveTracePanel
from ewwgravity.interface.prompt_input import PromptInputPanel
from ewwgravity.interface.welcome import WelcomePanel
from ewwgravity.interface.workspace_panel import WorkspacePanel

__all__ = [
    "ActivityPanel",
    "EWWGravityApp",
    "HeaderPanel",
    "LiveTracePanel",
    "PromptInputPanel",
    "WelcomePanel",
    "WorkspacePanel",
]
