"""SQLite persistence for EWW Gravity workflow state and task recovery."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from ewwgravity.agents.models import ManagedTask, TaskState
from ewwgravity.core.workspace import resolve_workspace_path

DEFAULT_DB_RELATIVE_PATH = ".ewwgravity/history.db"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS workflow_tasks (
    task_id TEXT PRIMARY KEY,
    workspace_root TEXT NOT NULL,
    instruction TEXT NOT NULL,
    workflow_stage TEXT NOT NULL,
    active_agent TEXT NOT NULL,
    task_status TEXT NOT NULL,
    is_finished INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class StoredTaskSummary(BaseModel):
    """Lightweight summary of a persisted workflow task."""

    task_id: str
    workspace_root: str
    instruction: str
    workflow_stage: str
    active_agent: str
    task_status: str
    is_finished: bool
    updated_at: str


class WorkflowStorage:
    """Manages SQLite persistence of ManagedTask state inside a workspace."""

    def __init__(
        self,
        workspace_root: Path,
        db_relative_path: str = DEFAULT_DB_RELATIVE_PATH,
    ) -> None:
        """Bind storage to a workspace-confined SQLite database path."""
        self.workspace_root = workspace_root.resolve()
        self.db_path = resolve_workspace_path(
            self.workspace_root, db_relative_path
        )

    def _connect(self) -> sqlite3.Connection:
        """Create parent directory lazily and open SQLite connection."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.execute(_SCHEMA_SQL)
        return conn

    def _is_task_finished(self, task: ManagedTask) -> bool:
        """Determine whether a task has reached a finished terminal state."""
        if task.status in {
            TaskState.COMPLETED,
            TaskState.CANCELLED,
        }:
            return True
        return (
            task.final_report is not None
            and task.final_report.status.value
            in {
                "SUCCESS",
                "SUCCESS_WITH_WARNINGS",
                "CANCELLED",
            }
        )

    def save_task(self, task: ManagedTask) -> None:
        """Persist or update full structured ManagedTask state in SQLite."""
        finished = 1 if self._is_task_finished(task) else 0
        payload_json = task.model_dump_json()
        now_iso = datetime.now(UTC).isoformat()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO workflow_tasks (
                    task_id,
                    workspace_root,
                    instruction,
                    workflow_stage,
                    active_agent,
                    task_status,
                    is_finished,
                    payload_json,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    workspace_root = excluded.workspace_root,
                    instruction = excluded.instruction,
                    workflow_stage = excluded.workflow_stage,
                    active_agent = excluded.active_agent,
                    task_status = excluded.task_status,
                    is_finished = excluded.is_finished,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    task.task_id,
                    str(self.workspace_root),
                    task.instruction,
                    task.workflow_stage,
                    task.active_agent,
                    task.status.value,
                    finished,
                    payload_json,
                    now_iso,
                ),
            )
            conn.commit()

    def load_task(self, task_id: str) -> ManagedTask | None:
        """Load a single persisted ManagedTask by ID, or None if missing."""
        if not self.db_path.is_file():
            return None

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(_SCHEMA_SQL)
            row = conn.execute(
                "SELECT payload_json FROM workflow_tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()

        if row is None:
            return None
        return ManagedTask.model_validate_json(row[0])

    def list_unfinished_tasks(self) -> list[ManagedTask]:
        """Return unfinished tasks for this workspace without creating a DB."""
        if not self.db_path.is_file():
            return []

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(_SCHEMA_SQL)
            rows = conn.execute(
                """
                SELECT payload_json
                FROM workflow_tasks
                WHERE workspace_root = ? AND is_finished = 0
                ORDER BY updated_at DESC
                """,
                (str(self.workspace_root),),
            ).fetchall()

        tasks: list[ManagedTask] = []
        for (payload_json,) in rows:
            try:
                tasks.append(ManagedTask.model_validate_json(payload_json))
            except (ValueError, json.JSONDecodeError):
                continue
        return tasks

    def list_all_summaries(self) -> list[StoredTaskSummary]:
        """Return summary rows for all persisted tasks in this workspace."""
        if not self.db_path.is_file():
            return []

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(_SCHEMA_SQL)
            rows = conn.execute(
                """
                SELECT
                    task_id,
                    workspace_root,
                    instruction,
                    workflow_stage,
                    active_agent,
                    task_status,
                    is_finished,
                    updated_at
                FROM workflow_tasks
                WHERE workspace_root = ?
                ORDER BY updated_at DESC
                """,
                (str(self.workspace_root),),
            ).fetchall()

        return [
            StoredTaskSummary(
                task_id=r[0],
                workspace_root=r[1],
                instruction=r[2],
                workflow_stage=r[3],
                active_agent=r[4],
                task_status=r[5],
                is_finished=bool(r[6]),
                updated_at=r[7],
            )
            for r in rows
        ]
