"""Evidence verification separating confirmed repository facts from inferences."""

from __future__ import annotations

from pathlib import Path

from ewwgravity.agents.explorer_models import ExplorerConfig
from ewwgravity.context_engine.exceptions import ContextEngineError
from ewwgravity.context_engine.file_reader import (
    detect_file_encoding,
    safe_resolve_workspace_file,
)
from ewwgravity.context_engine.investigation.models import (
    CodeRelationship,
    EvidenceItem,
    InvestigationResult,
    InvestigationStatus,
)


class EvidenceVerifier:
    """Verifies collected file paths and line bounds against the active workspace."""

    def __init__(self, config: ExplorerConfig | None = None) -> None:
        self.config = config or ExplorerConfig()

    def verify(
        self,
        workspace_root: Path | str,
        result: InvestigationResult,
    ) -> InvestigationResult:
        """Validate every EvidenceItem against real files and line boundaries."""
        root = Path(workspace_root).resolve()
        line_count_cache: dict[str, int] = {}
        verified_evidence: list[EvidenceItem] = []
        verification_notes: list[str] = []

        for item in result.evidence:
            rel_path = item.relative_path.replace("\\", "/").removeprefix("./")
            try:
                resolved = safe_resolve_workspace_file(
                    root, rel_path, config=self.config
                )
            except (ContextEngineError, OSError):
                verification_notes.append(
                    f"Dropped unverified evidence referencing inaccessible/invalid path '{rel_path}'."
                )
                continue

            total_lines = line_count_cache.get(rel_path)
            if total_lines is None:
                encoding, is_bin = detect_file_encoding(resolved)
                if is_bin:
                    continue
                total_lines = len(
                    resolved.read_text(encoding=encoding, errors="replace").splitlines()
                )
                line_count_cache[rel_path] = total_lines

            if total_lines == 0 or item.start_line < 1 or item.start_line > total_lines:
                verification_notes.append(
                    f"Rejected invalid line reference {rel_path}:{item.start_line}-{item.end_line} (file has {total_lines} lines)."
                )
                continue

            clamped_end = min(total_lines, max(item.start_line, item.end_line))
            updated_status = (
                "confirmed" if item.verification_status != "inferred" else "inferred"
            )
            verified_evidence.append(
                item.model_copy(
                    update={
                        "relative_path": rel_path,
                        "end_line": clamped_end,
                        "verified": True,
                        "verification_status": updated_status,
                    }
                )
            )

        # Keep only relationships whose source files exist inside verified workspace files
        valid_rels: list[CodeRelationship] = []
        for rel in result.relationships:
            src = rel.source_file.replace("\\", "/").removeprefix("./")
            if src not in line_count_cache:
                try:
                    resolved = safe_resolve_workspace_file(root, src, config=self.config)
                    encoding, is_bin = detect_file_encoding(resolved)
                    if is_bin:
                        continue
                    line_count_cache[src] = len(
                        resolved.read_text(encoding=encoding, errors="replace").splitlines()
                    )
                except (ContextEngineError, OSError):
                    continue
            max_ln = line_count_cache[src]
            if 1 <= rel.start_line <= max_ln:
                valid_rels.append(
                    rel.model_copy(
                        update={
                            "source_file": src,
                            "end_line": min(max_ln, max(rel.start_line, rel.end_line)),
                        }
                    )
                )

        final_limitations = list(dict.fromkeys([*result.limitations, *verification_notes]))
        final_status = result.status
        if final_status == InvestigationStatus.IN_PROGRESS:
            final_status = (
                InvestigationStatus.COMPLETED
                if verified_evidence or result.routes or result.findings
                else InvestigationStatus.PARTIAL
            )

        return result.model_copy(
            update={
                "status": final_status,
                "evidence": verified_evidence,
                "relationships": valid_rels,
                "limitations": final_limitations,
            }
        )
