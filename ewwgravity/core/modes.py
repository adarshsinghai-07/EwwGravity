"""Mode management and isolated Chat / Agent handlers for EWW Gravity."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel

from ewwgravity.context_engine import (
    ContextResponse,
    ContextStatus,
    ProjectContextEngine,
    format_paginated_source_message,
)
from ewwgravity.core.commands import (
    CommandName,
    format_help_text,
    format_mode_label,
    format_status_text,
    parse_input,
)
from ewwgravity.core.context import DEFAULT_CHAT_SYSTEM_PROMPT, AppContext
from ewwgravity.core.ollama_client import (
    OllamaClient,
    OllamaConnectionError,
    OllamaMessage,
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

if TYPE_CHECKING:
    from ewwgravity.agents.debugger import DebuggerAgent
    from ewwgravity.agents.developer import DeveloperAgent
    from ewwgravity.agents.error_analysis import ErrorAnalysisAgent
    from ewwgravity.agents.explorer import ExplorerAgent
    from ewwgravity.agents.file_manager import FileManagerAgent
    from ewwgravity.agents.implementation_models import ImplementationReport
    from ewwgravity.agents.manager import ManagerAgent
    from ewwgravity.agents.models import ManagedTask
    from ewwgravity.agents.planner import PlannerAgent
    from ewwgravity.agents.testing import TestingAgent
    from ewwgravity.database.storage import WorkflowStorage


def format_repository_index_stats(stats: object) -> str:
    """Format Phase 16 repository indexing statistics for terminal/TUI display."""
    return "\n".join(
        [
            f"Repository Index ({getattr(stats, 'workspace_root', '')}):",
            f"  Total eligible files:         {getattr(stats, 'total_eligible_files', 0)}",
            f"  Newly indexed files:          {getattr(stats, 'newly_indexed_files', 0)}",
            f"  Modified files:               {getattr(stats, 'modified_files', 0)}",
            f"  Unchanged files:              {getattr(stats, 'unchanged_files', 0)}",
            f"  Deleted files:                {getattr(stats, 'deleted_files', 0)}",
            f"  Extracted symbols:            {getattr(stats, 'extracted_symbols', 0)}",
            f"  Resolved imports:             {getattr(stats, 'resolved_imports', 0)}",
            f"  Discovered call relationships:{getattr(stats, 'call_relationships', 0)}",
            f"  Discovered API routes:        {getattr(stats, 'api_routes', 0)}",
            f"  Parsing errors:               {getattr(stats, 'parsing_errors', 0)}",
        ]
    )


class ModeResponse(BaseModel):
    """Result returned after handling a command or user message."""

    mode: OperatingMode
    message: str
    role: MessageRole = MessageRole.SYSTEM
    should_exit: bool = False
    mode_changed: bool = False
    is_error: bool = False


class ChatModeHandler:
    """Strictly read-only handler for Chat Mode discussions and questions."""

    read_only: bool = True

    def __init__(self, context_engine: ProjectContextEngine | None = None) -> None:
        """Initialize ChatModeHandler with workspace and project context caches."""
        self._cached_workspace_context: tuple[Path, str] | None = None
        self.context_engine = context_engine or ProjectContextEngine()
        self.last_context_response: ContextResponse | None = None

    async def _get_workspace_context(self, context: AppContext) -> str:
        """Return cached read-only summary of the active workspace."""
        from ewwgravity.agents.explorer import collect_readonly_chat_context

        resolved_root = context.workspace_path.resolve()
        if (
            self._cached_workspace_context is not None
            and self._cached_workspace_context[0] == resolved_root
        ):
            return self._cached_workspace_context[1]

        summary = await asyncio.to_thread(
            collect_readonly_chat_context, resolved_root
        )
        self._cached_workspace_context = (resolved_root, summary)
        return summary

    def handle(
        self,
        message: str,
        context: AppContext,
        session: SessionManager,
    ) -> ModeResponse:
        """Record a Chat Mode message synchronously when Ollama is not invoked.

        Does not create, modify, delete, or rename files, run terminal commands,
        or trigger agent workflows.
        """
        session.add_message(MessageRole.USER, message, OperatingMode.CHAT)
        reply = (
            "Chat Mode (read-only): Message recorded. "
            f"Use async Ollama ({context.ollama.model}) streaming (Phase 5+) "
            "for live model responses."
        )
        session.add_message(MessageRole.ASSISTANT, reply, OperatingMode.CHAT)
        return ModeResponse(
            mode=OperatingMode.CHAT,
            message=reply,
            role=MessageRole.ASSISTANT,
        )

    def build_ollama_messages(
        self,
        session: SessionManager,
        system_prompt: str = DEFAULT_CHAT_SYSTEM_PROMPT,
        max_messages: int = 20,
    ) -> list[OllamaMessage]:
        """Build chronological Ollama messages from Chat Mode session history."""
        messages: list[OllamaMessage] = [
            OllamaMessage(role="system", content=system_prompt)
        ]
        for entry in session.get_chat_context_messages(max_messages=max_messages):
            role = "assistant" if entry.role == MessageRole.ASSISTANT else "user"
            messages.append(OllamaMessage(role=role, content=entry.content))
        return messages

    async def stream_response(
        self,
        message: str,
        context: AppContext,
        session: SessionManager,
        client: OllamaClient,
        *,
        selected_file_override: str | None = None,
        on_context_progress: Callable[[str], Awaitable[None]] | None = None,
    ) -> AsyncIterator[str]:
        """Resolve project context and stream a strictly read-only reply."""
        history_dicts = [
            {
                "role": "assistant"
                if entry.role == MessageRole.ASSISTANT
                else "user",
                "content": entry.content,
            }
            for entry in session.get_chat_context_messages()
        ]
        ctx_response = await self.context_engine.prepare_context(
            message,
            context=context,
            previous_file=session.selected_context_file,
            selected_file_override=selected_file_override,
            ollama_client=client,
            history_messages=history_dicts,
            system_base_text=DEFAULT_CHAT_SYSTEM_PROMPT,
            progress_callback=on_context_progress,
            allow_llm_intent_fallback=True,
        )
        self.last_context_response = ctx_response

        if (
            ctx_response.resolution is not None
            and ctx_response.resolution.status == "resolved"
            and ctx_response.resolution.resolved_path
        ):
            session.set_selected_context_file(ctx_response.resolution.resolved_path)

        if (
            ctx_response.status == ContextStatus.NEEDS_DISAMBIGUATION
            and ctx_response.resolution is not None
        ):
            choices = [
                match.relative_path for match in ctx_response.resolution.matches
            ]
            session.set_pending_file_disambiguation(message, choices)
            reply = ctx_response.direct_reply or ""
            session.add_message(MessageRole.USER, message, OperatingMode.CHAT)
            session.add_message(MessageRole.ASSISTANT, reply, OperatingMode.CHAT)
            yield reply
            return

        if not ctx_response.requires_llm and ctx_response.direct_reply is not None:
            if ctx_response.source_view is not None:
                if ctx_response.source_view.has_more:
                    session.set_active_source_view(
                        relative_path=ctx_response.source_view.relative_path,
                        next_start_line=ctx_response.source_view.end_line + 1,
                        page_size=ctx_response.source_view.page_size,
                        total_lines=ctx_response.source_view.total_lines,
                    )
                else:
                    session.clear_active_source_view()
            session.add_message(MessageRole.USER, message, OperatingMode.CHAT)
            session.add_message(
                MessageRole.ASSISTANT, ctx_response.direct_reply, OperatingMode.CHAT
            )
            yield ctx_response.direct_reply
            return

        health = await client.check_health()
        if not health.is_available:
            if health.status == OllamaStatusState.CONNECTION_ERROR:
                raise OllamaTimeoutError(health.detail)
            raise OllamaConnectionError(health.detail)
        if not health.model_installed:
            raise OllamaModelNotFoundError(health.detail)

        if ctx_response.system_context_block:
            system_prompt = (
                f"{DEFAULT_CHAT_SYSTEM_PROMPT}\n\n{ctx_response.system_context_block}"
            )
        else:
            workspace_summary = await self._get_workspace_context(context)
            system_prompt = f"{DEFAULT_CHAT_SYSTEM_PROMPT}\n\n{workspace_summary}"

        session.add_message(MessageRole.USER, message, OperatingMode.CHAT)
        ollama_messages = self.build_ollama_messages(
            session, system_prompt=system_prompt
        )
        chunks: list[str] = []

        if on_context_progress is not None:
            await on_context_progress(
                f"[Model] Streaming response from {context.ollama.model}..."
            )

        try:
            if context.ollama.stream:
                async for token in client.stream_chat(ollama_messages):
                    chunks.append(token)
                    yield token
            else:
                reply = await client.chat(ollama_messages)
                chunks.append(reply)
                yield reply
        except Exception:
            session.remove_last_unanswered_chat_user_message()
            raise

        full_reply = "".join(chunks)
        session.add_message(MessageRole.ASSISTANT, full_reply, OperatingMode.CHAT)


class AgentModeHandler:
    """Handler for Agent Mode coding instructions prior to AI orchestration."""

    def handle(
        self,
        instruction: str,
        context: AppContext,
        session: SessionManager,
    ) -> ModeResponse:
        """Store a coding instruction in the session without executing it."""
        session.add_message(MessageRole.USER, instruction, OperatingMode.AGENT)
        session.add_agent_task(instruction, context.workspace_path)
        reply = (
            "Agent Mode: Coding task received and stored for workspace "
            f"'{context.workspace_path}'. Awaiting AI processing in a future phase."
        )
        session.add_message(MessageRole.ASSISTANT, reply, OperatingMode.AGENT)
        return ModeResponse(
            mode=OperatingMode.AGENT,
            message=reply,
            role=MessageRole.ASSISTANT,
        )

    async def analyze_with_manager(
        self,
        instruction: str,
        context: AppContext,
        session: SessionManager,
        client: OllamaClient,
        *,
        manager_agent: ManagerAgent | None = None,
        explorer_agent: ExplorerAgent | None = None,
        planner_agent: PlannerAgent | None = None,
        include_planner: bool = False,
        queued_task: AgentTask | None = None,
        on_progress: Callable[[str], Awaitable[None]] | None = None,
        on_explorer_progress: Callable[[str], Awaitable[None]] | None = None,
        on_planner_progress: Callable[[str], Awaitable[None]] | None = None,
    ) -> ManagedTask:
        """Route a coding instruction through Manager, Explorer, and Planner."""
        from ewwgravity.agents.manager import ManagerAgent, format_manager_summary

        manager = manager_agent or ManagerAgent()
        cleaned = manager.validate_instruction(instruction)

        task_record = queued_task
        if task_record is None:
            session.add_message(MessageRole.USER, cleaned, OperatingMode.AGENT)
            task_record = session.add_agent_task(cleaned, context.workspace_path)
        task_record.status = "analyzing"

        try:
            managed_task = await manager.analyze_instruction(
                cleaned,
                context,
                client,
                on_progress=on_progress,
            )
            if manager.requires_project_inspection(managed_task):
                await manager.dispatch_explorer(
                    managed_task,
                    context,
                    client=client,
                    explorer=explorer_agent,
                    on_progress=on_explorer_progress,
                )
            if include_planner and manager.requires_planning(managed_task):
                await manager.dispatch_planner(
                    managed_task,
                    context,
                    client=client,
                    planner=planner_agent,
                    on_progress=on_planner_progress,
                )
        except Exception:
            task_record.status = "FAILED"
            raise

        task_record.status = managed_task.status.value
        session.add_managed_task(managed_task)
        summary = format_manager_summary(managed_task)
        session.add_message(MessageRole.ASSISTANT, summary, OperatingMode.AGENT)
        return managed_task

    async def implement_approved_plan(
        self,
        task: ManagedTask,
        context: AppContext,
        session: SessionManager,
        client: OllamaClient,
        *,
        manager_agent: ManagerAgent | None = None,
        developer_agent: DeveloperAgent | None = None,
        file_manager_agent: FileManagerAgent | None = None,
        testing_agent: TestingAgent | None = None,
        error_analysis_agent: ErrorAnalysisAgent | None = None,
        debugger_agent: DebuggerAgent | None = None,
        include_testing: bool = False,
        include_debugging: bool = False,
        on_progress: Callable[[str], Awaitable[None]] | None = None,
    ) -> ImplementationReport:
        """Execute an approved plan with optional verification and debugging."""
        from ewwgravity.agents.debugger import format_debugging_result
        from ewwgravity.agents.developer import format_implementation_report
        from ewwgravity.agents.error_analysis import format_error_analysis_report
        from ewwgravity.agents.implementation_models import ImplementationState
        from ewwgravity.agents.manager import (
            ManagerAgent,
            format_final_task_report,
        )
        from ewwgravity.agents.testing import format_testing_report
        from ewwgravity.agents.testing_models import OverallTestStatus

        manager = manager_agent or ManagerAgent()
        report = await manager.execute_approved_plan(
            task,
            context,
            client=client,
            developer=developer_agent,
            file_manager=file_manager_agent,
            on_progress=on_progress,
        )
        summary_parts = [format_implementation_report(report)]

        if include_testing and report.status in {
            ImplementationState.IMPLEMENTATION_COMPLETED,
            ImplementationState.PARTIALLY_COMPLETED,
        }:
            testing_report, error_report = (
                await manager.run_testing_and_analysis(
                    task,
                    context,
                    client=client,
                    testing_agent=testing_agent,
                    error_analyst=error_analysis_agent,
                    on_progress=on_progress,
                )
            )
            summary_parts.append(format_testing_report(testing_report))
            if error_report is not None:
                summary_parts.append(format_error_analysis_report(error_report))

            if include_debugging and (
                testing_report.overall_status == OverallTestStatus.FAILED
                or testing_report.failures
            ):
                debug_result = await manager.run_debugging_loop(
                    task,
                    context,
                    client=client,
                    debugger=debugger_agent,
                    file_manager=file_manager_agent,
                    testing_agent=testing_agent,
                    error_analyst=error_analysis_agent,
                    on_progress=on_progress,
                )
                summary_parts.append(format_debugging_result(debug_result))

            final_report = manager.perform_final_review(task)
            summary_parts.append(format_final_task_report(final_report))

        session.add_message(
            MessageRole.ASSISTANT,
            "\n\n".join(summary_parts),
            OperatingMode.AGENT,
        )
        return report


class ModeManager:
    """Coordinates slash commands, mode transitions, and message routing."""

    def __init__(
        self,
        context: AppContext,
        session: SessionManager | None = None,
        chat_handler: ChatModeHandler | None = None,
        agent_handler: AgentModeHandler | None = None,
        storage: WorkflowStorage | None = None,
    ) -> None:
        """Initialize the ModeManager with context and mode handlers."""
        self.context = context
        self.session = session or SessionManager(context.session)
        self.chat_handler = chat_handler or ChatModeHandler()
        self.agent_handler = agent_handler or AgentModeHandler()
        self.storage = storage
        self.last_ollama_status: str | None = None
        self.context_engine = self.chat_handler.context_engine
        self._approved_task_pending_execution: ManagedTask | None = None
        self._pending_cleanup_task: ManagedTask | None = None

    def try_resolve_pending_disambiguation(
        self, raw_text: str
    ) -> tuple[str, str] | None:
        """Resolve an ambiguous file selection by number or relative path."""
        choices = self.session.session.pending_file_choices
        question = self.session.session.pending_file_question
        if not choices or not question:
            return None

        stripped = raw_text.strip().lstrip("./").replace("\\", "/")
        chosen: str | None = None
        if stripped.isdigit():
            idx = int(stripped) - 1
            if 0 <= idx < len(choices):
                chosen = choices[idx]
        else:
            for item in choices:
                if item.lower() == stripped.lower():
                    chosen = item
                    break

        if chosen is None:
            return None

        self.session.clear_pending_file_disambiguation()
        self.session.set_selected_context_file(chosen)
        return question, chosen

    def try_next_source_section(self, raw_text: str) -> str | None:
        """Return the next paginated file section when requested by user."""
        view_state = self.session.session.active_source_view
        if not view_state:
            return None
        stripped = raw_text.strip().lower()
        if stripped not in {"next", "next section", "next page", "more"}:
            return None

        view = self.context_engine.read_file_range(
            self.context.workspace_path,
            str(view_state["relative_path"]),
            start_line=int(view_state["next_start_line"]),
            max_lines=int(view_state["page_size"]),
        )
        if view.has_more:
            self.session.set_active_source_view(
                relative_path=view.relative_path,
                next_start_line=view.end_line + 1,
                page_size=view.page_size,
                total_lines=view.total_lines,
            )
        else:
            self.session.clear_active_source_view()

        formatted = format_paginated_source_message(view)
        self.session.add_message(MessageRole.USER, raw_text.strip(), self.context.mode)
        self.session.add_message(MessageRole.ASSISTANT, formatted, self.context.mode)
        return formatted

    def consume_approved_task_for_execution(self) -> ManagedTask | None:
        """Return and clear a task just approved for Phase 9 implementation."""
        task = self._approved_task_pending_execution
        self._approved_task_pending_execution = None
        return task

    def switch_mode(self, target_mode: OperatingMode) -> ModeResponse:
        """Switch active operating mode while preserving session history."""
        previous_mode = self.context.mode
        self.context.mode = target_mode
        label = format_mode_label(target_mode)
        if previous_mode == target_mode:
            message = f"Already in {label}."
        else:
            message = f"Switched to {label}."
        self.session.add_message(MessageRole.SYSTEM, message, target_mode)
        return ModeResponse(
            mode=target_mode,
            message=message,
            role=MessageRole.SYSTEM,
            mode_changed=previous_mode != target_mode,
        )

    def extract_chat_stream_request(
        self,
        raw_text: str,
    ) -> tuple[str | None, ModeResponse | None]:
        """Determine if input should stream through Chat Mode's Ollama handler.

        Returns ``(chat_message, mode_switch_response)``. When ``chat_message``
        is ``None``, the caller should invoke ``handle_input(raw_text)`` instead.
        """
        stripped = raw_text.strip()
        if not stripped:
            return None, None

        parsed = parse_input(stripped)
        if parsed is None:
            if self.context.mode == OperatingMode.CHAT:
                return stripped, None
            return None, None

        if parsed.name == CommandName.CHAT and parsed.argument:
            switch_response = self.switch_mode(OperatingMode.CHAT)
            return parsed.argument, switch_response

        return None, None

    def get_pending_approval_task(self) -> ManagedTask | None:
        """Return the latest task whose plan is waiting for approval."""
        from ewwgravity.agents.planner_models import PlanStatus

        for task in reversed(self.session.managed_tasks):
            plan = getattr(task, "implementation_plan", None)
            if plan is not None and plan.status == PlanStatus.WAITING_FOR_APPROVAL:
                return task
        return None

    def extract_agent_task_request(
        self,
        raw_text: str,
    ) -> tuple[str | None, ModeResponse | None]:
        """Determine if input should be analyzed by the Manager Agent.

        Returns ``(instruction, mode_switch_response)``. When ``instruction``
        is ``None``, the caller handles the input via ``handle_input``.
        """
        stripped = raw_text.strip()
        if not stripped:
            return None, None

        parsed = parse_input(stripped)
        if parsed is None:
            if self.context.mode == OperatingMode.AGENT:
                if (
                    self.get_pending_approval_task() is not None
                    or self._pending_cleanup_task is not None
                ):
                    return None, None
                return stripped, None
            return None, None

        if parsed.name == CommandName.AGENT and parsed.argument:
            switch_response = self.switch_mode(OperatingMode.AGENT)
            return parsed.argument, switch_response

        return None, None

    def extract_index_request(self, raw_text: str) -> tuple[bool, bool]:
        """Return ``(is_index_cmd, full_reindex)`` when user invokes ``/index``."""
        parsed = parse_input(raw_text)
        if parsed is None or parsed.name != CommandName.INDEX:
            return False, False
        full_flag = "full" in parsed.argument.lower() or "rebuild" in parsed.argument.lower()
        return True, full_flag

    def handle_input(self, raw_text: str) -> ModeResponse:
        """Parse and dispatch either a slash command or a normal user input."""
        stripped = raw_text.strip()
        if not stripped:
            return ModeResponse(
                mode=self.context.mode,
                message="Empty input ignored.",
                role=MessageRole.SYSTEM,
            )

        parsed = parse_input(stripped)
        if parsed is not None:
            self._pending_cleanup_task = None
            return self._handle_command(parsed.name, parsed.raw_command, parsed.argument)

        if self._pending_cleanup_task is not None:
            from ewwgravity.agents.manager import ManagerAgent

            target_task = self._pending_cleanup_task
            self._pending_cleanup_task = None
            confirmed = stripped == "confirm delete plan"
            if confirmed:
                _, msg = ManagerAgent().cleanup_completed_plan(
                    target_task, storage=self.storage, confirm=True
                )
            else:
                msg = "Plan cleanup declined; EWW_GRAVITY_PLAN.md was preserved."
            self.session.add_message(
                MessageRole.SYSTEM, msg, self.context.mode
            )
            return ModeResponse(
                mode=self.context.mode,
                message=msg,
                role=MessageRole.SYSTEM,
            )

        if self.context.mode == OperatingMode.CHAT:
            return self.chat_handler.handle(stripped, self.context, self.session)

        if self.context.mode == OperatingMode.AGENT:
            pending_task = self.get_pending_approval_task()
            if pending_task is not None:
                from ewwgravity.agents.approval import ApprovalManager

                event = ApprovalManager().process_approval(pending_task, stripped)
                if event.approved:
                    pending_task.workflow_stage = "approved"
                    self._approved_task_pending_execution = pending_task
                if self.storage is not None:
                    self.storage.save_task(pending_task)
                self.session.add_message(
                    MessageRole.USER, stripped, OperatingMode.AGENT
                )
                self.session.add_message(
                    MessageRole.SYSTEM, event.message, OperatingMode.AGENT
                )
                return ModeResponse(
                    mode=OperatingMode.AGENT,
                    message=event.message,
                    role=MessageRole.SYSTEM,
                )
            return self.agent_handler.handle(stripped, self.context, self.session)

        self.session.add_message(MessageRole.USER, stripped, self.context.mode)
        notice = (
            "No mode selected yet. Use /chat for read-only questions "
            "or /agent for coding tasks (type /help for commands)."
        )
        self.session.add_message(MessageRole.SYSTEM, notice, self.context.mode)
        return ModeResponse(
            mode=self.context.mode,
            message=notice,
            role=MessageRole.SYSTEM,
        )

    def _handle_command(
        self,
        command: CommandName,
        raw_command: str,
        argument: str,
    ) -> ModeResponse:
        """Execute a parsed slash command without breaking session state."""
        if command == CommandName.CHAT:
            switch_result = self.switch_mode(OperatingMode.CHAT)
            if not argument:
                return switch_result
            chat_result = self.chat_handler.handle(
                argument, self.context, self.session
            )
            return ModeResponse(
                mode=OperatingMode.CHAT,
                message=f"{switch_result.message}\n{chat_result.message}",
                role=MessageRole.ASSISTANT,
                mode_changed=switch_result.mode_changed,
            )

        if command == CommandName.AGENT:
            switch_result = self.switch_mode(OperatingMode.AGENT)
            if not argument:
                return switch_result
            agent_result = self.agent_handler.handle(
                argument, self.context, self.session
            )
            return ModeResponse(
                mode=OperatingMode.AGENT,
                message=f"{switch_result.message}\n{agent_result.message}",
                role=MessageRole.ASSISTANT,
                mode_changed=switch_result.mode_changed,
            )

        if command == CommandName.HELP:
            help_text = format_help_text()
            self.session.add_message(
                MessageRole.SYSTEM, help_text, self.context.mode
            )
            return ModeResponse(
                mode=self.context.mode,
                message=help_text,
                role=MessageRole.SYSTEM,
            )

        if command == CommandName.INDEX:
            from ewwgravity.context_engine.indexing import RepositoryIndexer

            full_reindex = "full" in argument.lower()
            stats = RepositoryIndexer().index_workspace_sync(
                self.context.workspace_path, full_reindex=full_reindex
            )
            msg = format_repository_index_stats(stats)
            self.session.add_message(
                MessageRole.SYSTEM, msg, self.context.mode
            )
            return ModeResponse(
                mode=self.context.mode,
                message=msg,
                role=MessageRole.SYSTEM,
            )

        if command == CommandName.STATUS:
            status_text = format_status_text(
                self.context,
                self.session,
                ollama_status=self.last_ollama_status,
            )
            self.session.add_message(
                MessageRole.SYSTEM, status_text, self.context.mode
            )
            return ModeResponse(
                mode=self.context.mode,
                message=status_text,
                role=MessageRole.SYSTEM,
            )

        if command == CommandName.CANCEL:
            pending_task = self.get_pending_approval_task()
            if pending_task is None:
                msg = "No pending implementation plan to cancel."
            else:
                from ewwgravity.agents.manager import ManagerAgent

                plan_status = ManagerAgent().cancel_active_plan(pending_task)
                if self.storage is not None:
                    self.storage.save_task(pending_task)
                plan_path = (
                    pending_task.implementation_plan.plan_file_path
                    if pending_task.implementation_plan
                    else None
                )
                msg = (
                    f"Plan {plan_status.value}. "
                    f"Preserved plan file at {plan_path or 'workspace'}."
                )
            self.session.add_message(
                MessageRole.SYSTEM, msg, self.context.mode
            )
            return ModeResponse(
                mode=self.context.mode,
                message=msg,
                role=MessageRole.SYSTEM,
            )

        if command == CommandName.CLEANUP:
            from ewwgravity.agents.manager import ManagerAgent

            latest_task = (
                self.session.managed_tasks[-1]
                if self.session.managed_tasks
                else None
            )
            if latest_task is None:
                msg = "No completed task available for plan cleanup."
            else:
                ok_or_prompt, msg = ManagerAgent().cleanup_completed_plan(
                    latest_task, storage=self.storage, confirm=False
                )
                if (
                    not ok_or_prompt
                    and latest_task.final_report is not None
                    and latest_task.final_report.plan_cleanup_eligible
                ):
                    self._pending_cleanup_task = latest_task
            self.session.add_message(
                MessageRole.SYSTEM, msg, self.context.mode
            )
            return ModeResponse(
                mode=self.context.mode,
                message=msg,
                role=MessageRole.SYSTEM,
            )

        if command == CommandName.RESUME:
            from ewwgravity.agents.manager import ManagerAgent

            if self.storage is None:
                msg = "Workflow persistence storage is not available."
            else:
                unfinished = self.storage.list_unfinished_tasks()
                if not unfinished:
                    msg = "No unfinished tasks found in this workspace."
                else:
                    recovered = unfinished[0]
                    ok, status_msg = ManagerAgent().verify_resume_readiness(
                        recovered, self.context
                    )
                    self.storage.save_task(recovered)
                    existing_ids = {
                        t.task_id for t in self.session.managed_tasks
                    }
                    if recovered.task_id not in existing_ids:
                        self.session.add_managed_task(recovered)
                    self.context.mode = OperatingMode.AGENT
                    msg = status_msg if ok or status_msg else "Unable to resume task."
            self.session.add_message(
                MessageRole.SYSTEM, msg, self.context.mode
            )
            return ModeResponse(
                mode=self.context.mode,
                message=msg,
                role=MessageRole.SYSTEM,
                mode_changed=self.context.mode == OperatingMode.AGENT,
            )

        if command == CommandName.EXIT:
            exit_msg = "Exiting EWW Gravity safely."
            self.session.add_message(
                MessageRole.SYSTEM, exit_msg, self.context.mode
            )
            return ModeResponse(
                mode=self.context.mode,
                message=exit_msg,
                role=MessageRole.SYSTEM,
                should_exit=True,
            )

        cmd_display = f"/{raw_command}" if raw_command else "/"
        error_msg = (
            f"Unknown command '{cmd_display}'. "
            "Type /help to view available commands."
        )
        self.session.add_message(
            MessageRole.SYSTEM, error_msg, self.context.mode
        )
        return ModeResponse(
            mode=self.context.mode,
            message=error_msg,
            role=MessageRole.SYSTEM,
            is_error=True,
        )
