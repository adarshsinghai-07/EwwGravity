"""Recent activity display component for EWW Gravity."""

from typing import Any

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static

from ewwgravity.core.session import AgentTask


class ActivityPanel(Vertical):
    """Displays recent activity or an empty-state placeholder."""

    DEFAULT_CSS = """
    ActivityPanel {
        height: auto;
        padding: 1 2;
        background: #1b1e25;
        border: round #333844;
    }

    ActivityPanel #activity-title {
        color: #ff7a59;
        text-style: bold;
    }

    ActivityPanel #activity-empty {
        color: #8b94a3;
        margin-top: 0;
    }

    ActivityPanel #activity-items {
        height: auto;
    }

    ActivityPanel .activity-task {
        color: #e5e9f0;
        margin-top: 0;
    }

    ActivityPanel #activity-plan-status {
        color: #79c0ff;
        margin-top: 1;
    }

    ActivityPanel #activity-impl-status {
        color: #7ee787;
        margin-top: 0;
    }

    ActivityPanel #activity-test-status {
        color: #d6dce6;
        margin-top: 0;
    }

    ActivityPanel #activity-debug-status {
        color: #ff9e85;
        margin-top: 0;
    }

    ActivityPanel #activity-final-status {
        color: #7ee787;
        text-style: bold;
        margin-top: 0;
    }
    """

    def compose(self) -> ComposeResult:
        """Compose the recent activity header and empty-state notice."""
        yield Static("Recent Activity", id="activity-title")
        with Vertical(id="activity-items"):
            yield Static("No recent activity.", id="activity-empty")

    async def update_tasks(
        self,
        tasks: list[AgentTask],
        managed_tasks: list[Any] | None = None,
    ) -> None:
        """Render queued Agent Mode instructions and active plan status."""
        container = self.query_one("#activity-items", Vertical)
        await container.remove_children()

        if not tasks:
            await container.mount(
                Static("No recent activity.", id="activity-empty")
            )
            return

        for task in tasks[-3:]:
            prefix = (
                "Queued"
                if task.status in {"awaiting_ai_processing", "analyzing"}
                else task.status
            )
            await container.mount(
                Static(
                    f"[{prefix}] {task.instruction}",
                    classes="activity-task",
                )
            )

        if managed_tasks:
            latest_task = managed_tasks[-1]
            latest_plan = getattr(latest_task, "implementation_plan", None)
            if latest_plan is not None:
                plan_name = (
                    latest_plan.plan_file_path.name
                    if latest_plan.plan_file_path
                    else "EWW_GRAVITY_PLAN.md"
                )
                await container.mount(
                    Static(
                        f"Plan: {latest_plan.status.value} ({plan_name})",
                        id="activity-plan-status",
                    )
                )
            latest_impl = getattr(latest_task, "implementation_report", None)
            if latest_impl is not None:
                await container.mount(
                    Static(
                        f"Implementation: {latest_impl.status.value}",
                        id="activity-impl-status",
                    )
                )
            latest_test = getattr(latest_task, "testing_report", None)
            if latest_test is not None:
                s = latest_test.summary
                await container.mount(
                    Static(
                        (
                            f"Testing: {latest_test.overall_status.value} "
                            f"({s.passed}P/{s.failed}F/{s.skipped}S)"
                        ),
                        id="activity-test-status",
                    )
                )
            latest_debug = getattr(latest_task, "debugging_result", None)
            if latest_debug is not None:
                await container.mount(
                    Static(
                        (
                            f"Debugging: {latest_debug.status.value} "
                            f"({latest_debug.applied_attempts}/{latest_debug.max_attempts})"
                        ),
                        id="activity-debug-status",
                    )
                )
            latest_final = getattr(latest_task, "final_report", None)
            if latest_final is not None:
                await container.mount(
                    Static(
                        f"Final Review: {latest_final.status.value}",
                        id="activity-final-status",
                    )
                )
