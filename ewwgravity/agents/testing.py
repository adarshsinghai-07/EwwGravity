"""Controlled, workspace-isolated Testing Agent for Phase 10 verification."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING

from ewwgravity.agents.explorer_models import ProjectAnalysisReport
from ewwgravity.agents.implementation_models import ImplementationReport
from ewwgravity.agents.planner_models import ImplementationPlan
from ewwgravity.agents.testing_models import (
    AcceptanceCheckResult,
    OverallTestStatus,
    TestCategory,
    TestExecutionRequest,
    TestExecutionResult,
    TestFailure,
    TestingReport,
    TestSuiteResult,
    TestSummary,
)
from ewwgravity.core.workspace import PathTraversalError, resolve_workspace_path

if TYPE_CHECKING:
    from ewwgravity.agents.models import ManagedTask
    from ewwgravity.core.context import AppContext

ProgressCallback = Callable[[str], Awaitable[None]]

MAX_OUTPUT_CHARS = 8000

ALLOWED_EXECUTABLES: frozenset[str] = frozenset(
    {
        "python",
        "python3",
        "pytest",
        "ruff",
        "mypy",
        "npm",
        "npx",
        "node",
        "cargo",
        "go",
    }
)

DISALLOWED_ARG_PATTERNS: tuple[str, ...] = (
    ";",
    "&&",
    "||",
    "|",
    "`",
    "$(",
    "rm ",
    "del ",
    "format",
    "pip install",
    "npm install",
)

CONFIRMATION_INDICATORS: tuple[str, ...] = (
    "--integration",
    "--live",
    "--network",
    "integration",
    "e2e",
    "migrate",
    "seed",
)

_SENSITIVE_ENV_TOKENS: tuple[str, ...] = (
    "API_KEY",
    "SECRET",
    "PASSWORD",
    "TOKEN",
    "PRIVATE_KEY",
    "CREDENTIAL",
)


class SafeTestRunnerError(ValueError):
    """Raised when a test command violates workspace or execution safety."""


def _redact_sensitive_output(text: str) -> str:
    """Redact common inline secret patterns from captured command output."""
    redacted = re.sub(
        r"(?i)\b([A-Z0-9_]*(?:API_KEY|SECRET|PASSWORD|TOKEN)[A-Z0-9_]*)\s*=\s*\S+",
        r"\1=[REDACTED]",
        text,
    )
    return redacted


def _truncate_output(text: str, limit: int = MAX_OUTPUT_CHARS) -> tuple[str, bool]:
    """Bound captured output length to prevent terminal/memory overflow."""
    cleaned = _redact_sensitive_output(text)
    if len(cleaned) <= limit:
        return cleaned, False
    return cleaned[:limit] + "\n...[output truncated]", True


def _sanitized_env() -> dict[str, str]:
    """Return a subprocess environment stripped of sensitive credential vars."""
    clean_env: dict[str, str] = {}
    for key, value in os.environ.items():
        upper_key = key.upper()
        if any(tok in upper_key for tok in _SENSITIVE_ENV_TOKENS):
            continue
        clean_env[key] = value
    return clean_env


def _normalized_exe_name(executable: str) -> str:
    """Return lowercase executable stem for allowlist checking."""
    return Path(executable).name.lower().removesuffix(".exe")


class SafeTestRunner:
    """Validates and executes safe local test commands inside active workspace."""

    def __init__(self, workspace_root: Path) -> None:
        """Bind the runner to a resolved active workspace root."""
        self.workspace_root = workspace_root.resolve()

    def validate_request(self, request: TestExecutionRequest) -> Path:
        """Verify executable allowlist, safe arguments, and workspace cwd."""
        exe_stem = _normalized_exe_name(request.executable)
        is_current_python = (
            Path(request.executable).resolve() == Path(sys.executable).resolve()
            if Path(request.executable).exists()
            else False
        )
        if not is_current_python and exe_stem not in ALLOWED_EXECUTABLES:
            raise SafeTestRunnerError(
                f"Executable '{request.executable}' is not in the safe test allowlist."
            )

        if (is_current_python or exe_stem in {"python", "python3"}) and (
            "-c" in request.args
        ):
            raise SafeTestRunnerError(
                "Inline Python execution ('-c') is not permitted in test commands."
            )

        for arg in request.args:
            lowered = arg.lower()
            if any(bad in lowered for bad in DISALLOWED_ARG_PATTERNS):
                raise SafeTestRunnerError(
                    f"Unsafe argument pattern rejected: '{arg}'."
                )
            if ".." in Path(arg).parts:
                raise SafeTestRunnerError(
                    f"Path traversal in test argument rejected: '{arg}'."
                )
            if Path(arg).is_absolute():
                try:
                    resolve_workspace_path(self.workspace_root, arg)
                except PathTraversalError as exc:
                    raise SafeTestRunnerError(
                        f"Argument path escapes active workspace: '{arg}'."
                    ) from exc

        try:
            resolved_cwd = resolve_workspace_path(
                self.workspace_root, request.working_dir
            )
        except PathTraversalError as exc:
            raise SafeTestRunnerError(
                f"Working directory escapes workspace: '{request.working_dir}'."
            ) from exc

        if not resolved_cwd.is_dir():
            raise SafeTestRunnerError(
                f"Test working directory does not exist: '{resolved_cwd}'."
            )

        return resolved_cwd

    def requires_user_confirmation(
        self,
        request: TestExecutionRequest,
    ) -> tuple[bool, str | None]:
        """Check if a command involves integration, network, or stateful risks."""
        if request.requires_confirmation:
            return True, request.confirmation_reason or "Marked for confirmation."

        joined = " ".join(request.args).lower()
        for indicator in CONFIRMATION_INDICATORS:
            if indicator in joined:
                return (
                    True,
                    f"Command targets '{indicator}', which requires explicit user confirmation.",
                )
        return False, None

    def execute(
        self,
        request: TestExecutionRequest,
        *,
        allow_confirmed: bool = False,
    ) -> TestExecutionResult:
        """Execute a validated test request synchronously with timeouts."""
        cmd_display = f"{Path(request.executable).name} {' '.join(request.args)}".strip()

        try:
            cwd = self.validate_request(request)
        except SafeTestRunnerError as exc:
            return TestExecutionResult(
                test_id=request.test_id,
                name=request.name,
                category=request.category,
                command_display=cmd_display,
                status="error",
                related_step=request.related_step,
                associated_files=request.associated_files,
                error=str(exc),
            )

        needs_confirm, reason = self.requires_user_confirmation(request)
        if needs_confirm and not allow_confirmed:
            return TestExecutionResult(
                test_id=request.test_id,
                name=request.name,
                category=request.category,
                command_display=cmd_display,
                status="confirmation_required",
                related_step=request.related_step,
                associated_files=request.associated_files,
                error=reason,
            )

        start = time.monotonic()
        try:
            proc = subprocess.run(
                [request.executable, *request.args],
                check=False,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=request.timeout_seconds,
                shell=False,
                env=_sanitized_env(),
            )
            duration = round(time.monotonic() - start, 3)
            stdout, out_trunc = _truncate_output(proc.stdout or "")
            stderr, err_trunc = _truncate_output(proc.stderr or "")
            status: str = "passed" if proc.returncode == 0 else "failed"
            return TestExecutionResult(
                test_id=request.test_id,
                name=request.name,
                category=request.category,
                command_display=cmd_display,
                status=status,  # type: ignore[arg-type]
                exit_code=proc.returncode,
                duration_seconds=duration,
                stdout=stdout,
                stderr=stderr,
                output_truncated=out_trunc or err_trunc,
                related_step=request.related_step,
                associated_files=request.associated_files,
                error=(
                    None
                    if proc.returncode == 0
                    else (stderr or stdout or f"Exited with code {proc.returncode}")
                ),
            )
        except subprocess.TimeoutExpired as exc:
            duration = round(time.monotonic() - start, 3)
            raw_out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            raw_err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            stdout, out_trunc = _truncate_output(raw_out)
            stderr, err_trunc = _truncate_output(raw_err)
            return TestExecutionResult(
                test_id=request.test_id,
                name=request.name,
                category=request.category,
                command_display=cmd_display,
                status="timed_out",
                duration_seconds=duration,
                stdout=stdout,
                stderr=stderr,
                output_truncated=out_trunc or err_trunc,
                related_step=request.related_step,
                associated_files=request.associated_files,
                error=f"Test command timed out after {request.timeout_seconds}s.",
            )
        except FileNotFoundError:
            return TestExecutionResult(
                test_id=request.test_id,
                name=request.name,
                category=request.category,
                command_display=cmd_display,
                status="error",
                related_step=request.related_step,
                associated_files=request.associated_files,
                error=f"Testing tool not found on PATH: '{request.executable}'.",
            )
        except (PermissionError, OSError) as exc:
            return TestExecutionResult(
                test_id=request.test_id,
                name=request.name,
                category=request.category,
                command_display=cmd_display,
                status="error",
                related_step=request.related_step,
                associated_files=request.associated_files,
                error=f"Failed running test command: {exc}",
            )


def parse_pytest_summary(output: str) -> tuple[int, int, int]:
    """Parse passed, failed/error, and skipped counts from pytest output."""
    passed = 0
    failed = 0
    skipped = 0

    for pattern, bucket in (
        (r"(\d+)\s+passed", "passed"),
        (r"(\d+)\s+failed", "failed"),
        (r"(\d+)\s+errors?", "failed"),
        (r"(\d+)\s+skipped", "skipped"),
    ):
        matches = re.findall(pattern, output)
        if matches:
            val = int(matches[-1])
            if bucket == "passed":
                passed = val
            elif bucket == "failed":
                failed += val
            else:
                skipped = val

    return passed, failed, skipped


def extract_pytest_failures(
    output: str,
    associated_files: list[str],
    exit_code: int | None,
) -> list[TestFailure]:
    """Extract individual failed test names and trace snippets from pytest output."""
    failures: list[TestFailure] = []
    failed_names = re.findall(r"^FAILED\s+([^\s]+)(?:\s+-\s+(.+))?$", output, re.MULTILINE)
    for test_id, reason in failed_names:
        file_part = test_id.split("::", 1)[0]
        rel_files = [file_part] if file_part else list(associated_files)
        failures.append(
            TestFailure(
                test_name=test_id,
                category=TestCategory.UNIT,
                error_message=reason.strip() if reason else "Test failed.",
                stack_trace=output,
                related_files=rel_files,
                exit_code=exit_code,
            )
        )

    if not failures and exit_code not in (None, 0):
        failures.append(
            TestFailure(
                test_name="pytest_suite",
                category=TestCategory.REGRESSION,
                error_message=output.strip().splitlines()[-1]
                if output.strip()
                else f"pytest exited with code {exit_code}",
                stack_trace=output,
                related_files=list(associated_files),
                exit_code=exit_code,
            )
        )
    return failures


def format_testing_report(report: TestingReport) -> str:
    """Format a concise TestingReport summary for the TUI."""
    lines = [
        "Testing Agent Report:",
        f"- Framework:      {report.framework}",
        f"- Overall Status: {report.overall_status.value}",
        (
            f"- Results:        {report.summary.passed} passed, "
            f"{report.summary.failed} failed, "
            f"{report.summary.skipped} skipped "
            f"(executed: {report.summary.total_executed})"
        ),
    ]

    if report.failures:
        lines.append("- Failures:")
        for fail in report.failures[:5]:
            lines.append(f"  - {fail.test_name}: {fail.error_message}")

    if report.acceptance_checks:
        sat = sum(
            1 for a in report.acceptance_checks if a.status == "satisfied"
        )
        lines.append(
            f"- Acceptance:     {sat}/{len(report.acceptance_checks)} satisfied"
        )

    if report.missing_coverage_notes:
        lines.append("- Coverage Gaps:")
        for note in report.missing_coverage_notes[:4]:
            lines.append(f"  - {note}")

    if report.warnings:
        lines.append("- Warnings:")
        for warning in report.warnings[:4]:
            lines.append(f"  - {warning}")

    return "\n".join(lines)


class TestingAgent:
    """Executes safe project tests and verifies acceptance criteria."""

    def detect_framework(
        self,
        workspace_root: Path,
        explorer_report: ProjectAnalysisReport | None,
    ) -> str:
        """Identify the project's testing framework from workspace evidence."""
        if explorer_report is not None:
            for tech in explorer_report.technologies:
                if tech.name.lower() == "pytest":
                    return "pytest"
                if tech.name.lower() in {"vitest", "jest"}:
                    return tech.name.lower()
            for cfg in explorer_report.configurations:
                if "pytest" in cfg.test_tools:
                    return "pytest"
                if any("pytest" in d.lower() for d in (*cfg.dependencies, *cfg.dev_dependencies)):
                    return "pytest"

        if (workspace_root / "pyproject.toml").is_file():
            text = (workspace_root / "pyproject.toml").read_text(
                encoding="utf-8", errors="replace"
            )
            if "pytest" in text.lower():
                return "pytest"

        if (workspace_root / "package.json").is_file():
            return "npm-test"
        if (workspace_root / "Cargo.toml").is_file():
            return "cargo-test"
        if (workspace_root / "go.mod").is_file():
            return "go-test"

        if list(workspace_root.glob("tests/test_*.py")) or list(
            workspace_root.glob("test_*.py")
        ):
            return "pytest"

        return "python-static"

    def discover_test_files(
        self,
        workspace_root: Path,
        explorer_report: ProjectAnalysisReport | None,
    ) -> list[str]:
        """Collect relative paths of test files inside the workspace."""
        discovered: list[str] = []
        if explorer_report is not None and explorer_report.test_files:
            discovered.extend(explorer_report.test_files)

        tests_dir = workspace_root / "tests"
        if tests_dir.is_dir():
            for p in sorted(tests_dir.rglob("test_*.py")):
                rel = p.relative_to(workspace_root).as_posix()
                if rel not in discovered:
                    discovered.append(rel)

        for p in sorted(workspace_root.glob("test_*.py")):
            rel = p.relative_to(workspace_root).as_posix()
            if rel not in discovered:
                discovered.append(rel)

        return discovered

    def build_test_requests(
        self,
        workspace_root: Path,
        framework: str,
        test_files: list[str],
        changed_files: list[str],
        explorer_report: ProjectAnalysisReport | None,
    ) -> tuple[list[TestExecutionRequest], list[str]]:
        """Build safe TestExecutionRequests suited to the project and changes."""
        requests: list[TestExecutionRequest] = []
        warnings: list[str] = []

        py_changed = [
            f
            for f in changed_files
            if f.endswith(".py") and (workspace_root / f).is_file()
        ]
        if py_changed:
            requests.append(
                TestExecutionRequest(
                    name="Python Syntax Validation (py_compile)",
                    category=TestCategory.STATIC,
                    executable=sys.executable,
                    args=["-m", "py_compile", *py_changed],
                    working_dir=workspace_root,
                    associated_files=py_changed,
                )
            )

        if framework == "pytest":
            if test_files:
                requests.append(
                    TestExecutionRequest(
                        name="Pytest Suite",
                        category=TestCategory.REGRESSION,
                        executable=sys.executable,
                        args=["-m", "pytest", "-q"],
                        working_dir=workspace_root,
                        associated_files=test_files,
                    )
                )
            else:
                warnings.append(
                    "Pytest is configured, but no test files were found in workspace."
                )
        elif framework == "npm-test":
            if shutil.which("npm") is not None:
                requests.append(
                    TestExecutionRequest(
                        name="NPM Test Suite",
                        category=TestCategory.REGRESSION,
                        executable="npm",
                        args=["test"],
                        working_dir=workspace_root,
                        associated_files=test_files,
                    )
                )
            else:
                warnings.append("npm executable is not available on PATH.")
        elif framework == "cargo-test":
            if shutil.which("cargo") is not None:
                requests.append(
                    TestExecutionRequest(
                        name="Cargo Test Suite",
                        category=TestCategory.REGRESSION,
                        executable="cargo",
                        args=["test"],
                        working_dir=workspace_root,
                        associated_files=test_files,
                    )
                )
            else:
                warnings.append("cargo executable is not available on PATH.")
        elif framework == "go-test":
            if shutil.which("go") is not None:
                requests.append(
                    TestExecutionRequest(
                        name="Go Test Suite",
                        category=TestCategory.REGRESSION,
                        executable="go",
                        args=["test", "./..."],
                        working_dir=workspace_root,
                        associated_files=test_files,
                    )
                )
            else:
                warnings.append("go executable is not available on PATH.")
        elif not py_changed:
            warnings.append(
                "No recognized automated test suite or Python files to validate."
            )

        if (
            explorer_report is not None
            and any(
                t.name.lower() == "ruff" for t in explorer_report.technologies
            )
            and py_changed
            and shutil.which("ruff") is not None
        ):
            requests.append(
                TestExecutionRequest(
                    name="Ruff Static Lint",
                    category=TestCategory.STATIC,
                    executable="ruff",
                    args=["check", *py_changed],
                    working_dir=workspace_root,
                    associated_files=py_changed,
                )
            )

        return requests, warnings

    def _find_missing_coverage(
        self,
        changed_files: list[str],
        test_files: list[str],
    ) -> list[str]:
        """Flag newly created or modified non-test source files lacking tests."""
        notes: list[str] = []
        test_stems = {Path(tf).stem.lower() for tf in test_files}
        for path_str in changed_files:
            p = Path(path_str)
            if p.stem.lower().startswith("test_") or "tests/" in path_str:
                continue
            expected_test_stem = f"test_{p.stem.lower()}"
            if not any(expected_test_stem in ts for ts in test_stems):
                notes.append(
                    f"No dedicated test matching '{expected_test_stem}' found for '{path_str}'."
                )
        return notes

    def _evaluate_acceptance(
        self,
        plan: ImplementationPlan | None,
        impl_report: ImplementationReport | None,
        failures: list[TestFailure],
        suite_executed: bool,
        static_passed: bool,
    ) -> list[AcceptanceCheckResult]:
        """Evaluate plan acceptance criteria honestly from observed evidence."""
        if plan is None:
            return []

        results: list[AcceptanceCheckResult] = []
        for ac in plan.acceptance_criteria:
            if failures:
                results.append(
                    AcceptanceCheckResult(
                        criterion=ac.criterion,
                        status="unsatisfied",
                        evidence=f"{len(failures)} test or validation failure(s) occurred.",
                    )
                )
            elif suite_executed and impl_report is not None:
                results.append(
                    AcceptanceCheckResult(
                        criterion=ac.criterion,
                        status="satisfied",
                        evidence="Automated test suite and implementation checks passed.",
                    )
                )
            elif static_passed and impl_report is not None:
                results.append(
                    AcceptanceCheckResult(
                        criterion=ac.criterion,
                        status="unverified",
                        evidence="Static validation passed, but no automated test suite ran to verify behavior.",
                    )
                )
            else:
                results.append(
                    AcceptanceCheckResult(
                        criterion=ac.criterion,
                        status="unverified",
                        evidence="Insufficient test execution evidence.",
                    )
                )
        return results

    async def run_tests(
        self,
        task: ManagedTask,
        context: AppContext,
        *,
        allow_confirmed: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> TestingReport:
        """Discover, safely execute, and summarize project tests."""

        async def notify(msg: str) -> None:
            if on_progress is not None:
                await on_progress(msg)

        workspace_root = context.workspace_path.resolve()
        plan = task.implementation_plan
        impl_report = task.implementation_report
        explorer_report = task.exploration_report

        await notify("Testing Agent: Detecting project testing framework...")
        framework = self.detect_framework(workspace_root, explorer_report)
        test_files = self.discover_test_files(workspace_root, explorer_report)

        changed_files: list[str] = []
        if impl_report is not None:
            changed_files = [
                *impl_report.created_files,
                *impl_report.modified_files,
            ]

        requests, warnings = self.build_test_requests(
            workspace_root,
            framework,
            test_files,
            changed_files,
            explorer_report,
        )

        runner = SafeTestRunner(workspace_root)
        executions: list[TestExecutionResult] = []
        suite_results: list[TestSuiteResult] = []
        failures: list[TestFailure] = []
        confirmation_cmds: list[str] = []

        total_passed = 0
        total_failed = 0
        total_skipped = 0
        not_executed = 0
        suite_executed = False
        static_passed = False

        for req in requests:
            await notify(f"Testing Agent: Running {req.name}...")
            exec_res = await asyncio.to_thread(
                runner.execute, req, allow_confirmed=allow_confirmed
            )
            executions.append(exec_res)

            if exec_res.status == "confirmation_required":
                not_executed += 1
                confirmation_cmds.append(exec_res.command_display)
                warnings.append(
                    f"Skipped '{exec_res.command_display}': {exec_res.error}"
                )
                continue

            combined_out = "\n".join(
                part for part in (exec_res.stdout, exec_res.stderr) if part
            )

            if req.category == TestCategory.STATIC:
                if exec_res.status == "passed":
                    static_passed = True
                else:
                    total_failed += 1
                    failures.append(
                        TestFailure(
                            test_name=req.name,
                            category=TestCategory.STATIC,
                            error_message=exec_res.error or "Static check failed.",
                            stack_trace=combined_out,
                            related_files=req.associated_files,
                            exit_code=exec_res.exit_code,
                        )
                    )
                continue

            if "pytest" in exec_res.command_display:
                if exec_res.status == "error":
                    not_executed += 1
                    warnings.append(exec_res.error or "pytest unavailable.")
                    continue
                suite_executed = True
                p_cnt, f_cnt, s_cnt = parse_pytest_summary(combined_out)
                if exec_res.status in {"failed", "timed_out"} and f_cnt == 0:
                    f_cnt = 1
                total_passed += p_cnt
                total_failed += f_cnt
                total_skipped += s_cnt
                suite_results.append(
                    TestSuiteResult(
                        framework="pytest",
                        command=exec_res.command_display,
                        exit_code=exec_res.exit_code,
                        duration_seconds=exec_res.duration_seconds,
                        passed_count=p_cnt,
                        failed_count=f_cnt,
                        skipped_count=s_cnt,
                    )
                )
                if exec_res.status != "passed":
                    failures.extend(
                        extract_pytest_failures(
                            combined_out,
                            exec_res.associated_files,
                            exec_res.exit_code,
                        )
                    )
            else:
                if exec_res.status == "passed":
                    suite_executed = True
                    total_passed += 1
                elif exec_res.status == "error":
                    not_executed += 1
                    warnings.append(exec_res.error or f"{req.name} failed to start.")
                else:
                    suite_executed = True
                    total_failed += 1
                    failures.append(
                        TestFailure(
                            test_name=req.name,
                            category=req.category,
                            error_message=exec_res.error or "Test suite failed.",
                            stack_trace=combined_out,
                            related_files=req.associated_files,
                            exit_code=exec_res.exit_code,
                        )
                    )

        missing_coverage = self._find_missing_coverage(changed_files, test_files)
        acceptance_checks = self._evaluate_acceptance(
            plan, impl_report, failures, suite_executed, static_passed
        )

        unverified_acceptance = any(
            ac.status == "unverified" for ac in acceptance_checks
        )
        if failures:
            overall = OverallTestStatus.FAILED
        elif confirmation_cmds and not suite_executed:
            overall = OverallTestStatus.BLOCKED
        elif not suite_executed or unverified_acceptance:
            overall = OverallTestStatus.INCOMPLETE
        elif missing_coverage or warnings or total_skipped > 0:
            overall = OverallTestStatus.PASSED_WITH_WARNINGS
        else:
            overall = OverallTestStatus.PASSED

        total_executed = total_passed + total_failed + total_skipped
        if total_executed == 0 and static_passed and not failures:
            total_executed = 1 if any(e.status == "passed" for e in executions) else 0

        await notify(f"Testing Agent: Finished ({overall.value}).")

        return TestingReport(
            task_id=task.task_id,
            plan_id=plan.plan_id if plan else "no-plan",
            workspace_root=workspace_root,
            framework=framework,
            overall_status=overall,
            summary=TestSummary(
                total_executed=total_executed,
                passed=total_passed,
                failed=total_failed,
                skipped=total_skipped,
                not_executed=not_executed,
            ),
            executions=executions,
            suite_results=suite_results,
            failures=failures,
            missing_coverage_notes=missing_coverage,
            acceptance_checks=acceptance_checks,
            warnings=warnings,
            confirmation_required_commands=confirmation_cmds,
        )
