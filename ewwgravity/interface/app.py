"""Main Textual application and layout for EWW Gravity."""

import asyncio
from pathlib import Path
from typing import ClassVar

from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, OptionList, Static
from textual.widgets.option_list import Option

from ewwgravity import __version__
from ewwgravity.agents.debugger import (
    DebuggerAgent,
    DebuggerError,
    format_debugging_result,
)
from ewwgravity.agents.developer import (
    DeveloperAgent,
    DeveloperError,
    format_implementation_report,
)
from ewwgravity.agents.error_analysis import (
    ErrorAnalysisAgent,
    format_error_analysis_report,
)
from ewwgravity.agents.explorer import ExplorerAgent
from ewwgravity.agents.file_manager import FileManagerError
from ewwgravity.agents.manager import (
    ManagerAgent,
    ManagerAgentError,
    format_final_task_report,
    format_manager_summary,
)
from ewwgravity.agents.models import ManagedTask
from ewwgravity.agents.planner import PlannerAgent, PlannerError
from ewwgravity.agents.testing import TestingAgent, format_testing_report
from ewwgravity.context_engine import ContextStatus
from ewwgravity.core.context import AppContext, create_app_context
from ewwgravity.core.modes import ModeManager, format_repository_index_stats
from ewwgravity.core.ollama_client import (
    OllamaClient,
    OllamaConnectionError,
    OllamaError,
    OllamaModelNotFoundError,
    OllamaStatusState,
    OllamaTimeoutError,
)
from ewwgravity.core.session import (
    AgentTask,
    MessageRole,
    OperatingMode,
    SessionManager,
)
from ewwgravity.database.storage import WorkflowStorage
from ewwgravity.interface.activity_panel import ActivityPanel
from ewwgravity.interface.header import HeaderPanel
from ewwgravity.interface.live_trace import LiveTracePanel
from ewwgravity.interface.prompt_input import PromptInputPanel
from ewwgravity.interface.welcome import WelcomePanel
from ewwgravity.interface.workspace_panel import WorkspacePanel

NARROW_BREAKPOINT = 88


class EWWGravityApp(App[None]):
    """Interactive terminal user interface for EWW Gravity."""

    TITLE = "EWW Gravity"
    SUB_TITLE = f"v{__version__}"

    BINDINGS: ClassVar[list[Binding]] = [
        Binding("ctrl+c", "quit_app", "Exit", show=True, priority=True),
        Binding("ctrl+q", "quit_app", "Quit", show=True, priority=True),
    ]

    CSS = """
    Screen {
        background: #111317;
        color: #f3f5f9;
        layout: vertical;
    }

    #main-scroll {
        height: 1fr;
        padding: 1 2;
    }

    #dashboard-row {
        height: auto;
        layout: horizontal;
        margin-bottom: 1;
    }

    #dashboard-row.narrow {
        layout: vertical;
    }

    #welcome-panel {
        width: 3fr;
        margin-right: 1;
    }

    #dashboard-row.narrow #welcome-panel {
        width: 1fr;
        margin-right: 0;
        margin-bottom: 1;
    }

    #status-column {
        width: 2fr;
        height: auto;
    }

    #dashboard-row.narrow #status-column {
        width: 1fr;
    }

    #workspace-panel {
        margin-bottom: 1;
    }

    #conversation-section {
        height: auto;
        padding: 1 2;
        background: #16181d;
        border: round #333844;
    }

    #conversation-title {
        color: #ff7a59;
        text-style: bold;
        margin-bottom: 1;
    }

    #conversation-empty {
        color: #7d8694;
    }

    #conversation-log {
        height: auto;
    }

    .conversation-entry {
        height: auto;
        margin-bottom: 1;
        padding-left: 1;
        border-left: thick #ff7a59;
    }

    .user-prompt {
        color: #f3f5f9;
        text-style: bold;
    }

    .assistant-response {
        width: 100%;
        height: auto;
        color: #d6dce6;
    }

    .generating-indicator {
        color: #79c0ff;
        text-style: italic;
    }

    .system-note {
        color: #8b94a3;
    }

    .system-notification {
        color: #79c0ff;
    }

    .error-note {
        color: #ff7b72;
    }

    .disambiguation-list {
        height: auto;
        max-height: 10;
        margin-top: 1;
        background: #1b1f27;
        border: round #ff7a59;
    }

    .next-section-btn {
        margin-top: 1;
        width: auto;
    }
    """

    def __init__(
        self,
        context: AppContext | None = None,
        workspace_path: Path | None = None,
        ollama_client: OllamaClient | None = None,
        manager_agent: ManagerAgent | None = None,
        explorer_agent: ExplorerAgent | None = None,
        planner_agent: PlannerAgent | None = None,
        developer_agent: DeveloperAgent | None = None,
        testing_agent: TestingAgent | None = None,
        error_analysis_agent: ErrorAnalysisAgent | None = None,
        debugger_agent: DebuggerAgent | None = None,
    ) -> None:
        """Initialize the EWW Gravity Textual application."""
        super().__init__()
        self.context = context or create_app_context(workspace_path)
        self.session = SessionManager(self.context.session)
        self.storage = (
            WorkflowStorage(self.context.workspace_path)
            if self.context.workspace.is_valid
            else None
        )
        self.mode_manager = ModeManager(
            self.context, self.session, storage=self.storage
        )
        self.ollama_client = ollama_client or OllamaClient(self.context.ollama)
        self.manager_agent = manager_agent or ManagerAgent()
        self.explorer_agent = explorer_agent or ExplorerAgent()
        self.planner_agent = planner_agent or PlannerAgent()
        self.developer_agent = developer_agent or DeveloperAgent()
        self.testing_agent = testing_agent or TestingAgent()
        self.error_analysis_agent = (
            error_analysis_agent or ErrorAnalysisAgent()
        )
        self.debugger_agent = debugger_agent or DebuggerAgent()

    def compose(self) -> ComposeResult:
        """Compose the header, main dashboard, conversation area, and prompt bar."""
        yield HeaderPanel(mode=self.context.mode, id="header-panel")
        with VerticalScroll(id="main-scroll"):
            with Horizontal(id="dashboard-row"):
                yield WelcomePanel(id="welcome-panel")
                with Vertical(id="status-column"):
                    yield WorkspacePanel(
                        workspace=self.context.workspace,
                        id="workspace-panel",
                    )
                    yield ActivityPanel(id="activity-panel")
            with Vertical(id="conversation-section"):
                yield Static("Conversation", id="conversation-title")
                with Vertical(id="conversation-log"):
                    yield Static(
                        "Submitted prompts will appear here.",
                        id="conversation-empty",
                    )
        yield PromptInputPanel(id="prompt-panel")

    def on_mount(self) -> None:
        """Apply layout, focus input, check Ollama, and detect unfinished tasks."""
        self._apply_responsive_layout(self.size.width)
        self.query_one("#prompt-panel", PromptInputPanel).focus_input()
        self.run_worker(self._refresh_ollama_status(), group="ollama-health")
        if self.storage is not None:
            unfinished = self.storage.list_unfinished_tasks()
            if unfinished:
                conversation_log = self.query_one("#conversation-log", Vertical)
                for placeholder in conversation_log.query("#conversation-empty"):
                    placeholder.remove()
                conversation_log.mount(
                    Static(
                        (
                            f"Detected {len(unfinished)} unfinished task(s) from a "
                            "previous session. Type '/resume' to inspect and verify "
                            "before continuing."
                        ),
                        classes="system-notification",
                    )
                )

    def on_resize(self, event: events.Resize) -> None:
        """Adapt the dashboard layout when the terminal is resized."""
        self._apply_responsive_layout(event.size.width)

    def _apply_responsive_layout(self, width: int) -> None:
        """Toggle stacked layout when terminal width is below the breakpoint."""
        dashboard_row = self.query_one("#dashboard-row", Horizontal)
        dashboard_row.set_class(width < NARROW_BREAKPOINT, "narrow")

    async def _refresh_ollama_status(self) -> None:
        """Check local Ollama availability in the background without blocking UI."""
        header = self.query_one("#header-panel", HeaderPanel)
        header.set_ollama_status(OllamaStatusState.CHECKING)
        try:
            health = await self.ollama_client.check_health()
        except Exception:  # noqa: BLE001
            self.mode_manager.last_ollama_status = (
                OllamaStatusState.CONNECTION_ERROR.value
            )
            header.set_ollama_status(OllamaStatusState.CONNECTION_ERROR)
            return

        self.mode_manager.last_ollama_status = health.status.value
        header.set_ollama_status(health.status)

    async def on_prompt_input_panel_prompt_submitted(
        self,
        event: PromptInputPanel.PromptSubmitted,
    ) -> None:
        """Route commands and messages, streaming Chat Mode answers via Ollama."""
        prompt_text = event.text.strip()
        if not prompt_text:
            return

        disambiguation = self.mode_manager.try_resolve_pending_disambiguation(
            prompt_text
        )
        if disambiguation is not None:
            orig_question, chosen_path = disambiguation
            await self._start_chat_stream(
                f"{prompt_text} (./{chosen_path})",
                orig_question,
                None,
                selected_file_override=chosen_path,
            )
            return

        next_page = self.mode_manager.try_next_source_section(prompt_text)
        if next_page is not None:
            await self._mount_paginated_source_entry(prompt_text, next_page)
            return

        is_index_cmd, full_reindex = self.mode_manager.extract_index_request(
            prompt_text
        )
        if is_index_cmd:
            await self._start_repository_index(prompt_text, full_reindex=full_reindex)
            return

        chat_message, switch_response = self.mode_manager.extract_chat_stream_request(
            prompt_text
        )
        if chat_message is not None:
            await self._start_chat_stream(
                prompt_text, chat_message, switch_response
            )
            return

        agent_instruction, agent_switch = (
            self.mode_manager.extract_agent_task_request(prompt_text)
        )
        if agent_instruction is not None:
            await self._start_agent_analysis(
                prompt_text, agent_instruction, agent_switch
            )
            return

        response = self.mode_manager.handle_input(prompt_text)

        conversation_log = self.query_one("#conversation-log", Vertical)
        for placeholder in conversation_log.query("#conversation-empty"):
            placeholder.remove()

        if response.is_error:
            response_class = "error-note"
        elif response.role == MessageRole.SYSTEM:
            response_class = "system-notification"
        else:
            response_class = "system-note"

        entry = Vertical(
            Static(f"> {prompt_text}", classes="user-prompt"),
            Static(response.message, classes=response_class),
            classes="conversation-entry",
        )
        await conversation_log.mount(entry)

        header = self.query_one("#header-panel", HeaderPanel)
        header.set_mode(self.context.mode)

        if self.session.agent_tasks:
            activity = self.query_one("#activity-panel", ActivityPanel)
            await activity.update_tasks(
                self.session.agent_tasks, self.session.managed_tasks
            )

        main_scroll = self.query_one("#main-scroll", VerticalScroll)
        main_scroll.scroll_end(animate=False)

        if response.should_exit:
            self.exit()
            return

        approved_task = self.mode_manager.consume_approved_task_for_execution()
        if approved_task is not None:
            await self._start_implementation(approved_task)

    async def _start_repository_index(
        self, raw_prompt: str, *, full_reindex: bool = False
    ) -> None:
        """Index the active workspace asynchronously without blocking the UI."""
        conversation_log = self.query_one("#conversation-log", Vertical)
        for placeholder in conversation_log.query("#conversation-empty"):
            placeholder.remove()

        trace_panel = LiveTracePanel(
            "Discovering project files...",
            title="Repository Indexing (White-Box)",
        )
        response_widget = Static("", classes="system-notification")
        entry = Vertical(
            Static(f"> {raw_prompt}", classes="user-prompt"),
            trace_panel,
            response_widget,
            classes="conversation-entry",
        )
        await conversation_log.mount(entry)

        main_scroll = self.query_one("#main-scroll", VerticalScroll)
        main_scroll.scroll_end(animate=False)

        self.run_worker(
            self._run_repository_index_worker(
                full_reindex, trace_panel, response_widget
            ),
            exclusive=True,
            group="repo-index",
        )

    async def _run_repository_index_worker(
        self,
        full_reindex: bool,
        trace_panel: LiveTracePanel,
        response_widget: Static,
    ) -> None:
        """Execute incremental RepositoryIndexer in background worker."""
        main_scroll = self.query_one("#main-scroll", VerticalScroll)

        async def on_progress(stage: str) -> None:
            await trace_panel.add_event(stage)
            main_scroll.scroll_end(animate=False)
            await asyncio.sleep(0)

        try:
            stats = await self.mode_manager.context_engine.index_repository(
                self.context.workspace_path,
                full_reindex=full_reindex,
                progress_callback=on_progress,
            )
            summary = format_repository_index_stats(stats)
            self.session.add_message(
                MessageRole.SYSTEM, summary, self.context.mode
            )
            response_widget.update(summary)
        except asyncio.CancelledError:
            if trace_panel.is_mounted:
                await trace_panel.remove()
            raise
        except Exception as exc:  # noqa: BLE001
            response_widget.set_classes("error-note")
            response_widget.update(f"Repository indexing failed: {exc}")
        finally:
            if trace_panel.is_mounted:
                await trace_panel.remove()
            main_scroll.scroll_end(animate=False)

    async def _start_chat_stream(
        self,
        raw_prompt: str,
        chat_message: str,
        switch_response: object | None,
        *,
        selected_file_override: str | None = None,
    ) -> None:
        """Mount conversation entry placeholders and stream Ollama reply in worker."""
        conversation_log = self.query_one("#conversation-log", Vertical)
        for placeholder in conversation_log.query("#conversation-empty"):
            placeholder.remove()

        header = self.query_one("#header-panel", HeaderPanel)
        header.set_mode(self.context.mode)
        header.set_ollama_status(OllamaStatusState.GENERATING)

        trace_panel = LiveTracePanel(OllamaStatusState.GENERATING.value)
        response_widget = Static("", classes="assistant-response")

        children: list[Static | LiveTracePanel] = [
            Static(f"> {raw_prompt}", classes="user-prompt")
        ]
        if switch_response is not None and getattr(switch_response, "message", None):
            children.append(
                Static(switch_response.message, classes="system-notification")
            )
        children.extend([trace_panel, response_widget])

        entry = Vertical(*children, classes="conversation-entry")
        await conversation_log.mount(entry)

        main_scroll = self.query_one("#main-scroll", VerticalScroll)
        main_scroll.scroll_end(animate=False)

        self.run_worker(
            self._stream_chat_worker(
                chat_message,
                entry,
                trace_panel,
                response_widget,
                selected_file_override=selected_file_override,
            ),
            exclusive=True,
            group="chat-stream",
        )

    async def _stream_chat_worker(
        self,
        chat_message: str,
        entry: Vertical,
        trace_panel: LiveTracePanel,
        response_widget: Static,
        *,
        selected_file_override: str | None = None,
    ) -> None:
        """Stream tokens from local Ollama into the Textual conversation area."""
        header = self.query_one("#header-panel", HeaderPanel)
        main_scroll = self.query_one("#main-scroll", VerticalScroll)
        accumulated: list[str] = []

        async def on_context_progress(stage: str) -> None:
            await trace_panel.add_event(stage)
            main_scroll.scroll_end(animate=False)
            await asyncio.sleep(0)

        try:
            async for chunk in self.mode_manager.chat_handler.stream_response(
                chat_message,
                self.context,
                self.session,
                self.ollama_client,
                selected_file_override=selected_file_override,
                on_context_progress=on_context_progress,
            ):
                accumulated.append(chunk)
                response_widget.update("".join(accumulated))
                main_scroll.scroll_end(animate=False)
        except asyncio.CancelledError:
            if trace_panel.is_mounted:
                await trace_panel.remove()
            raise
        except Exception as exc:  # noqa: BLE001
            self._handle_worker_exception(header, response_widget, exc)
        else:
            self.mode_manager.last_ollama_status = OllamaStatusState.COMPLETED.value
            header.set_ollama_status(OllamaStatusState.COMPLETED)

            ctx_resp = self.mode_manager.chat_handler.last_context_response
            if (
                ctx_resp is not None
                and ctx_resp.status == ContextStatus.NEEDS_DISAMBIGUATION
                and ctx_resp.resolution is not None
                and ctx_resp.resolution.matches
            ):
                options = [
                    Option(f"{idx}. ./{m.relative_path}", id=m.relative_path)
                    for idx, m in enumerate(ctx_resp.resolution.matches, start=1)
                ]
                await entry.mount(
                    OptionList(*options, classes="disambiguation-list")
                )
            elif (
                ctx_resp is not None
                and ctx_resp.source_view is not None
                and ctx_resp.source_view.has_more
            ):
                await entry.mount(
                    Button(
                        "Next Section",
                        variant="primary",
                        classes="next-section-btn",
                    )
                )
        finally:
            if trace_panel.is_mounted:
                await trace_panel.remove()
            main_scroll.scroll_end(animate=False)

    async def _mount_paginated_source_entry(
        self, prompt_label: str, formatted_source: str
    ) -> None:
        """Mount the next paginated complete-source block in the conversation."""
        conversation_log = self.query_one("#conversation-log", Vertical)
        for placeholder in conversation_log.query("#conversation-empty"):
            placeholder.remove()

        entry = Vertical(
            Static(f"> {prompt_label}", classes="user-prompt"),
            Static(formatted_source, classes="assistant-response"),
            classes="conversation-entry",
        )
        await conversation_log.mount(entry)
        if self.session.session.active_source_view is not None:
            await entry.mount(
                Button(
                    "Next Section",
                    variant="primary",
                    classes="next-section-btn",
                )
            )
        main_scroll = self.query_one("#main-scroll", VerticalScroll)
        main_scroll.scroll_end(animate=False)

    async def on_option_list_option_selected(
        self, event: OptionList.OptionSelected
    ) -> None:
        """Handle interactive ambiguous-file selection in the TUI."""
        chosen_id = event.option_id
        if not chosen_id:
            return
        resolved = self.mode_manager.try_resolve_pending_disambiguation(chosen_id)
        if resolved is None:
            return
        event.option_list.disabled = True
        orig_question, chosen_path = resolved
        await self._start_chat_stream(
            f"Selected ./{chosen_path}",
            orig_question,
            None,
            selected_file_override=chosen_path,
        )

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        """Advance paginated source views when clicking Next Section."""
        if not event.button.has_class("next-section-btn"):
            return
        event.button.disabled = True
        next_page = self.mode_manager.try_next_source_section("next section")
        if next_page is not None:
            await self._mount_paginated_source_entry("Next Section", next_page)

    async def _start_agent_analysis(
        self,
        raw_prompt: str,
        instruction: str,
        switch_response: object | None,
    ) -> None:
        """Record an Agent Mode task and run Manager Agent analysis in background."""
        conversation_log = self.query_one("#conversation-log", Vertical)
        for placeholder in conversation_log.query("#conversation-empty"):
            placeholder.remove()

        self.session.add_message(
            MessageRole.USER, instruction, OperatingMode.AGENT
        )
        queued_task = self.session.add_agent_task(
            instruction, self.context.workspace_path
        )

        activity = self.query_one("#activity-panel", ActivityPanel)
        await activity.update_tasks(
            self.session.agent_tasks, self.session.managed_tasks
        )

        header = self.query_one("#header-panel", HeaderPanel)
        header.set_mode(self.context.mode)
        header.set_ollama_status(OllamaStatusState.GENERATING)

        trace_panel = LiveTracePanel(
            "Manager Agent: Received coding request.",
            title="Agent Pipeline Trace (White-Box)",
        )
        response_widget = Static("", classes="assistant-response")

        children: list[Static | LiveTracePanel] = [
            Static(f"> {raw_prompt}", classes="user-prompt")
        ]
        if switch_response is not None and getattr(switch_response, "message", None):
            children.append(
                Static(switch_response.message, classes="system-notification")
            )
        children.extend([trace_panel, response_widget])

        entry = Vertical(*children, classes="conversation-entry")
        await conversation_log.mount(entry)

        main_scroll = self.query_one("#main-scroll", VerticalScroll)
        main_scroll.scroll_end(animate=False)

        self.run_worker(
            self._run_manager_agent_worker(
                instruction, queued_task, trace_panel, response_widget
            ),
            exclusive=True,
            group="agent-manager",
        )

    async def _run_manager_agent_worker(
        self,
        instruction: str,
        queued_task: AgentTask,
        trace_panel: LiveTracePanel,
        response_widget: Static,
    ) -> None:
        """Analyze an Agent Mode instruction asynchronously via ManagerAgent."""
        header = self.query_one("#header-panel", HeaderPanel)
        activity = self.query_one("#activity-panel", ActivityPanel)
        main_scroll = self.query_one("#main-scroll", VerticalScroll)

        async def on_progress(step_text: str) -> None:
            await trace_panel.add_event(step_text)
            main_scroll.scroll_end(animate=False)
            await asyncio.sleep(0)

        try:
            managed_task = (
                await self.mode_manager.agent_handler.analyze_with_manager(
                    instruction,
                    self.context,
                    self.session,
                    self.ollama_client,
                    manager_agent=self.manager_agent,
                    explorer_agent=self.explorer_agent,
                    planner_agent=self.planner_agent,
                    include_planner=True,
                    queued_task=queued_task,
                    on_progress=on_progress,
                    on_explorer_progress=on_progress,
                    on_planner_progress=on_progress,
                )
            )
        except asyncio.CancelledError:
            if trace_panel.is_mounted:
                await trace_panel.remove()
            raise
        except Exception as exc:  # noqa: BLE001
            self._handle_worker_exception(header, response_widget, exc)
            await activity.update_tasks(
                self.session.agent_tasks, self.session.managed_tasks
            )
        else:
            if self.storage is not None:
                self.storage.save_task(managed_task)
            response_widget.update(format_manager_summary(managed_task))
            await activity.update_tasks(
                self.session.agent_tasks, self.session.managed_tasks
            )
            self.mode_manager.last_ollama_status = OllamaStatusState.COMPLETED.value
            header.set_ollama_status(OllamaStatusState.COMPLETED)
        finally:
            if trace_panel.is_mounted:
                await trace_panel.remove()
            main_scroll.scroll_end(animate=False)

    def _handle_worker_exception(
        self,
        header: HeaderPanel,
        response_widget: Static,
        exc: Exception,
    ) -> None:
        """Translate Ollama or Manager Agent exceptions into clear UI errors."""
        if isinstance(exc, OllamaModelNotFoundError):
            status = OllamaStatusState.MODEL_MISSING
            message = str(exc)
        elif isinstance(exc, OllamaTimeoutError):
            status = OllamaStatusState.CONNECTION_ERROR
            message = str(exc)
        elif isinstance(exc, OllamaConnectionError):
            status = OllamaStatusState.UNAVAILABLE
            message = str(exc)
        elif isinstance(
            exc,
            (
                OllamaError,
                ManagerAgentError,
                PlannerError,
                DeveloperError,
                FileManagerError,
                DebuggerError,
            ),
        ):
            status = OllamaStatusState.CONNECTION_ERROR
            message = str(exc)
        else:
            status = OllamaStatusState.CONNECTION_ERROR
            message = f"Unexpected error communicating with Ollama: {exc}"

        self._apply_stream_error(header, response_widget, status, message)

    async def _start_implementation(self, task: ManagedTask) -> None:
        """Execute an approved plan asynchronously via Developer & File Manager."""
        conversation_log = self.query_one("#conversation-log", Vertical)
        header = self.query_one("#header-panel", HeaderPanel)
        header.set_ollama_status(OllamaStatusState.GENERATING)

        trace_panel = LiveTracePanel(
            "Developer Agent: Preparing approved plan...",
            title="Execution Pipeline Trace (White-Box)",
        )
        response_widget = Static("", classes="assistant-response")
        entry = Vertical(
            trace_panel,
            response_widget,
            classes="conversation-entry",
        )
        await conversation_log.mount(entry)

        main_scroll = self.query_one("#main-scroll", VerticalScroll)
        main_scroll.scroll_end(animate=False)

        self.run_worker(
            self._run_implementation_worker(task, trace_panel, response_widget),
            exclusive=True,
            group="developer-execution",
        )

    async def _run_implementation_worker(
        self,
        task: ManagedTask,
        trace_panel: LiveTracePanel,
        response_widget: Static,
    ) -> None:
        """Run DeveloperAgent + FileManagerAgent without blocking the TUI."""
        header = self.query_one("#header-panel", HeaderPanel)
        activity = self.query_one("#activity-panel", ActivityPanel)
        main_scroll = self.query_one("#main-scroll", VerticalScroll)

        async def on_progress(step_text: str) -> None:
            await trace_panel.add_event(step_text)
            main_scroll.scroll_end(animate=False)
            await asyncio.sleep(0)

        try:
            report = await self.mode_manager.agent_handler.implement_approved_plan(
                task,
                self.context,
                self.session,
                self.ollama_client,
                manager_agent=self.manager_agent,
                developer_agent=self.developer_agent,
                testing_agent=self.testing_agent,
                error_analysis_agent=self.error_analysis_agent,
                debugger_agent=self.debugger_agent,
                include_testing=True,
                include_debugging=True,
                on_progress=on_progress,
            )
        except asyncio.CancelledError:
            if trace_panel.is_mounted:
                await trace_panel.remove()
            raise
        except Exception as exc:  # noqa: BLE001
            self._handle_worker_exception(header, response_widget, exc)
            await activity.update_tasks(
                self.session.agent_tasks, self.session.managed_tasks
            )
        else:
            sections = [format_implementation_report(report)]
            if task.testing_report is not None:
                sections.append(format_testing_report(task.testing_report))
            if task.error_analysis_report is not None:
                sections.append(
                    format_error_analysis_report(task.error_analysis_report)
                )
            if task.debugging_result is not None:
                sections.append(format_debugging_result(task.debugging_result))
            if task.final_report is not None:
                sections.append(format_final_task_report(task.final_report))
            if self.storage is not None:
                self.storage.save_task(task)
            response_widget.update("\n\n".join(sections))
            await activity.update_tasks(
                self.session.agent_tasks, self.session.managed_tasks
            )
            self.mode_manager.last_ollama_status = OllamaStatusState.COMPLETED.value
            header.set_ollama_status(OllamaStatusState.COMPLETED)
        finally:
            if trace_panel.is_mounted:
                await trace_panel.remove()
            main_scroll.scroll_end(animate=False)

    def _apply_stream_error(
        self,
        header: HeaderPanel,
        response_widget: Static,
        status: OllamaStatusState,
        message: str,
    ) -> None:
        """Render a user-friendly Ollama error without crashing the UI."""
        self.mode_manager.last_ollama_status = status.value
        header.set_ollama_status(status)
        response_widget.set_classes("error-note")
        response_widget.update(message)

    def action_quit_app(self) -> None:
        """Exit the application safely."""
        self.workers.cancel_all()
        self.exit()
