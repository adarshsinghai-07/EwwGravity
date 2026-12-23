"""Strictly workspace-isolated File Manager Agent with backups and recovery."""

from __future__ import annotations

import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import ewwgravity
from ewwgravity.agents.approval import compute_content_hash
from ewwgravity.agents.explorer import is_sensitive_file
from ewwgravity.agents.explorer_models import ExplorerConfig
from ewwgravity.agents.implementation_models import (
    FileManagerAgentResult,
    FileOperationResult,
    FileOperationStatus,
    FileOperationType,
    FileReadRequest,
    FileWriteRequest,
)
from ewwgravity.core.workspace import PathTraversalError, resolve_workspace_path


class FileManagerError(Exception):
    """Base exception raised for FileManagerAgent safety violations."""


class FileManagerAgent:
    """Performs validated, atomic, workspace-confined file operations."""

    def __init__(
        self,
        workspace_root: Path,
        explorer_config: ExplorerConfig | None = None,
    ) -> None:
        """Bind the FileManagerAgent to a single resolved workspace root."""
        self.workspace_root = workspace_root.resolve()
        self._install_root = Path(ewwgravity.__file__).resolve().parent.parent
        self._config = explorer_config or ExplorerConfig()
        self._history: list[FileOperationResult] = []

    @property
    def history(self) -> list[FileOperationResult]:
        """Return all file operation results recorded by this agent instance."""
        return list(self._history)

    def build_summary(self) -> FileManagerAgentResult:
        """Return an aggregated summary of recorded file operations."""
        succeeded = sum(
            1
            for op in self._history
            if op.status == FileOperationStatus.COMPLETED
        )
        failed = sum(
            1 for op in self._history if op.status == FileOperationStatus.FAILED
        )
        return FileManagerAgentResult(
            workspace_root=self.workspace_root,
            operations=list(self._history),
            succeeded_count=succeeded,
            failed_count=failed,
        )

    def _validate_relative_path(self, relative_path: str) -> Path:
        """Validate path stays inside workspace, non-sensitive, and symlink-safe."""
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise FileManagerError("Target file path must be a non-empty string.")

        cleaned = relative_path.strip().replace("\\", "/")
        candidate = Path(cleaned)

        if candidate.is_absolute() or cleaned.startswith("/") or ":" in cleaned:
            raise FileManagerError(
                f"Absolute or drive-qualified path rejected: '{relative_path}'."
            )

        if ".." in candidate.parts:
            raise FileManagerError(
                f"Path traversal ('..') rejected: '{relative_path}'."
            )

        if is_sensitive_file(candidate, self._config):
            raise FileManagerError(
                f"Access to sensitive file is prohibited: '{relative_path}'."
            )

        try:
            resolved = resolve_workspace_path(self.workspace_root, cleaned)
        except PathTraversalError as exc:
            raise FileManagerError(str(exc)) from exc

        if resolved == self.workspace_root:
            raise FileManagerError(
                "Target path cannot be the workspace root directory itself."
            )

        if (
            self.workspace_root != self._install_root
            and resolved.is_relative_to(self._install_root)
        ):
            raise FileManagerError(
                "Refusing to modify EWW Gravity installation source files."
            )

        # Check every existing segment inside workspace for symlink escapes.
        current = self.workspace_root
        for part in candidate.parts:
            current = current / part
            if current.is_symlink():
                raise FileManagerError(
                    f"Symbolic link path rejected for safety: '{relative_path}'."
                )

        return resolved

    def file_exists(self, relative_path: str) -> bool:
        """Safely check whether a non-sensitive file exists inside workspace."""
        resolved = self._validate_relative_path(relative_path)
        return resolved.is_file()

    def read_file(self, request: FileReadRequest) -> FileOperationResult:
        """Safely read an existing file inside the active workspace."""
        try:
            resolved = self._validate_relative_path(request.relative_path)
        except FileManagerError as exc:
            result = FileOperationResult(
                operation_id=request.operation_id,
                operation_type=FileOperationType.READ,
                relative_path=request.relative_path,
                plan_step=request.plan_step,
                status=FileOperationStatus.FAILED,
                error=str(exc),
            )
            self._history.append(result)
            return result

        if not resolved.exists():
            result = FileOperationResult(
                operation_id=request.operation_id,
                operation_type=FileOperationType.READ,
                relative_path=request.relative_path,
                plan_step=request.plan_step,
                status=FileOperationStatus.FAILED,
                error=f"File not found: {request.relative_path}",
            )
            self._history.append(result)
            return result

        if not resolved.is_file():
            result = FileOperationResult(
                operation_id=request.operation_id,
                operation_type=FileOperationType.READ,
                relative_path=request.relative_path,
                plan_step=request.plan_step,
                status=FileOperationStatus.FAILED,
                error=f"Target is not a regular file: {request.relative_path}",
            )
            self._history.append(result)
            return result

        try:
            text = resolved.read_text(encoding="utf-8")
        except (PermissionError, OSError, UnicodeDecodeError) as exc:
            result = FileOperationResult(
                operation_id=request.operation_id,
                operation_type=FileOperationType.READ,
                relative_path=request.relative_path,
                plan_step=request.plan_step,
                status=FileOperationStatus.FAILED,
                error=f"Unable to read '{request.relative_path}': {exc}",
            )
            self._history.append(result)
            return result

        result = FileOperationResult(
            operation_id=request.operation_id,
            operation_type=FileOperationType.READ,
            relative_path=request.relative_path,
            plan_step=request.plan_step,
            status=FileOperationStatus.COMPLETED,
            original_hash=compute_content_hash(text),
            content=text,
        )
        self._history.append(result)
        return result

    def create_directory(
        self,
        relative_path: str,
        *,
        plan_step: int = 1,
    ) -> FileOperationResult:
        """Create a directory inside the active workspace safely."""
        op_id = f"op-{uuid4().hex[:8]}"
        try:
            resolved = self._validate_relative_path(relative_path)
            resolved.mkdir(parents=True, exist_ok=True)
        except (FileManagerError, PermissionError, OSError) as exc:
            result = FileOperationResult(
                operation_id=op_id,
                operation_type=FileOperationType.MKDIR,
                relative_path=relative_path,
                plan_step=plan_step,
                status=FileOperationStatus.FAILED,
                error=str(exc),
            )
            self._history.append(result)
            return result

        result = FileOperationResult(
            operation_id=op_id,
            operation_type=FileOperationType.MKDIR,
            relative_path=relative_path,
            plan_step=plan_step,
            status=FileOperationStatus.COMPLETED,
        )
        self._history.append(result)
        return result

    def _atomic_write_text(self, target: Path, content: str) -> None:
        """Atomically write UTF-8 text to target using temp file + fsync + replace."""
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=target.parent,
                prefix=".eww_tmp_",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
        except OSError:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def _create_backup(self, target: Path, relative_path: str) -> Path:
        """Save a non-overwriting backup copy inside .ewwgravity/backups."""
        backup_root = self.workspace_root / ".ewwgravity" / "backups"
        rel_clean = Path(relative_path.strip().replace("\\", "/"))
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        backup_dir = backup_root / rel_clean.parent
        backup_dir.mkdir(parents=True, exist_ok=True)

        candidate = backup_dir / f"{rel_clean.name}.{stamp}.bak"
        counter = 1
        while candidate.exists():
            candidate = backup_dir / f"{rel_clean.name}.{stamp}-{counter}.bak"
            counter += 1

        shutil.copy2(target, candidate)
        return candidate

    def create_file(self, request: FileWriteRequest) -> FileOperationResult:
        """Create a brand-new file inside the active workspace without overwriting."""
        if request.operation_type != "create":
            return self._record_failure(
                request,
                FileOperationType.CREATE,
                "Expected operation_type='create' for create_file.",
            )

        try:
            resolved = self._validate_relative_path(request.relative_path)
        except FileManagerError as exc:
            return self._record_failure(
                request, FileOperationType.CREATE, str(exc)
            )

        if resolved.exists():
            return self._record_failure(
                request,
                FileOperationType.CREATE,
                f"Refusing to overwrite existing file: {request.relative_path}",
            )

        try:
            self._atomic_write_text(resolved, request.content)
            written = resolved.read_text(encoding="utf-8")
            if written != request.content:
                raise OSError("Written file verification mismatch.")
        except (PermissionError, OSError) as exc:
            if resolved.exists():
                resolved.unlink(missing_ok=True)
            return self._record_failure(
                request,
                FileOperationType.CREATE,
                f"Failed creating '{request.relative_path}': {exc}",
            )

        result = FileOperationResult(
            operation_id=request.operation_id,
            operation_type=FileOperationType.CREATE,
            relative_path=request.relative_path,
            plan_step=request.plan_step,
            status=FileOperationStatus.COMPLETED,
            new_hash=compute_content_hash(written),
        )
        self._history.append(result)
        return result

    def modify_file(self, request: FileWriteRequest) -> FileOperationResult:
        """Safely modify an existing file with hash check, backup, and recovery."""
        if request.operation_type != "modify":
            return self._record_failure(
                request,
                FileOperationType.MODIFY,
                "Expected operation_type='modify' for modify_file.",
            )

        if not request.expected_original_hash:
            return self._record_failure(
                request,
                FileOperationType.MODIFY,
                "expected_original_hash is required before modifying an existing file.",
            )

        try:
            resolved = self._validate_relative_path(request.relative_path)
        except FileManagerError as exc:
            return self._record_failure(
                request, FileOperationType.MODIFY, str(exc)
            )

        if not resolved.is_file():
            return self._record_failure(
                request,
                FileOperationType.MODIFY,
                f"Cannot modify missing file: {request.relative_path}",
            )

        try:
            current_text = resolved.read_text(encoding="utf-8")
        except (PermissionError, OSError, UnicodeDecodeError) as exc:
            return self._record_failure(
                request,
                FileOperationType.MODIFY,
                f"Unable to read '{request.relative_path}' before modification: {exc}",
            )

        current_hash = compute_content_hash(current_text)
        if current_hash != request.expected_original_hash:
            return self._record_failure(
                request,
                FileOperationType.MODIFY,
                (
                    f"File '{request.relative_path}' changed unexpectedly since "
                    "it was read. Aborting modification."
                ),
            )

        try:
            backup_path = self._create_backup(resolved, request.relative_path)
        except (PermissionError, OSError) as exc:
            return self._record_failure(
                request,
                FileOperationType.MODIFY,
                f"Backup failed for '{request.relative_path}': {exc}",
            )

        backup_rel = backup_path.relative_to(self.workspace_root).as_posix()

        try:
            self._atomic_write_text(resolved, request.content)
            verified_text = resolved.read_text(encoding="utf-8")
            if verified_text != request.content:
                raise OSError("Post-write verification mismatch.")
        except (PermissionError, OSError) as exc:
            recovered = False
            try:
                shutil.copy2(backup_path, resolved)
                recovered = True
            except OSError:
                recovered = False

            result = FileOperationResult(
                operation_id=request.operation_id,
                operation_type=FileOperationType.MODIFY,
                relative_path=request.relative_path,
                plan_step=request.plan_step,
                status=FileOperationStatus.FAILED,
                original_hash=current_hash,
                backup_path=backup_rel,
                recovered=recovered,
                error=f"Write failed for '{request.relative_path}': {exc}",
            )
            self._history.append(result)
            return result

        result = FileOperationResult(
            operation_id=request.operation_id,
            operation_type=FileOperationType.MODIFY,
            relative_path=request.relative_path,
            plan_step=request.plan_step,
            status=FileOperationStatus.COMPLETED,
            original_hash=current_hash,
            new_hash=compute_content_hash(verified_text),
            backup_path=backup_rel,
        )
        self._history.append(result)
        return result

    def apply_write_request(
        self,
        request: FileWriteRequest,
    ) -> FileOperationResult:
        """Dispatch a validated create or modify request."""
        if request.operation_type == "create":
            return self.create_file(request)
        return self.modify_file(request)

    def _record_failure(
        self,
        request: FileWriteRequest,
        op_type: FileOperationType,
        error: str,
    ) -> FileOperationResult:
        """Record and return a failed FileOperationResult."""
        result = FileOperationResult(
            operation_id=request.operation_id,
            operation_type=op_type,
            relative_path=request.relative_path,
            plan_step=request.plan_step,
            status=FileOperationStatus.FAILED,
            original_hash=request.expected_original_hash,
            error=error,
        )
        self._history.append(result)
        return result
