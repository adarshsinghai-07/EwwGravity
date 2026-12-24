"""Compact, filterable, token-budget-aware Repository Map generator."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from ewwgravity.agents.explorer import ConfigurationInspector, TechnologyDetector
from ewwgravity.agents.explorer_models import (
    ExplorerConfig,
    FileClassification,
    FileEntry,
)
from ewwgravity.context_engine.indexing.models import (
    IndexedSymbolKind,
    RepositoryMap,
)
from ewwgravity.context_engine.indexing.store import RepositoryIndexStore
from ewwgravity.context_engine.token_estimator import TokenEstimator


class RepositoryMapGenerator:
    """Generates filterable repository maps from the persisted SQLite structural index."""

    def __init__(self, estimator: TokenEstimator | None = None) -> None:
        self.estimator = estimator or TokenEstimator()

    def generate(
        self,
        workspace_root: Path | str,
        *,
        store: RepositoryIndexStore | None = None,
        directory: str | None = None,
        language: str | None = None,
        module: str | None = None,
        symbol: str | None = None,
        route: str | None = None,
        max_tokens: int = 1200,
    ) -> RepositoryMap:
        """Build a compact RepositoryMap respecting filter predicates and token budget."""
        root = Path(workspace_root).resolve()
        idx_store = store or RepositoryIndexStore(root)
        files_map = idx_store.get_indexed_files()
        all_files = sorted(files_map.values(), key=lambda f: f.relative_path)

        dir_prefix = directory.strip().strip("./").replace("\\", "/") if directory else None
        lang_filter = language.strip().lower() if language else None
        mod_filter = module.strip().lower() if module else None

        filtered_files = []
        for f in all_files:
            if dir_prefix and not f.relative_path.startswith(dir_prefix):
                continue
            if lang_filter and f.language.lower() != lang_filter:
                continue
            if mod_filter and mod_filter not in f.relative_path.lower():
                continue
            filtered_files.append(f)

        main_dirs = sorted(
            {
                Path(f.relative_path).parts[0]
                for f in filtered_files
                if len(Path(f.relative_path).parts) > 1
            }
        )[:15]
        lang_counts = dict(
            Counter(
                f.language
                for f in filtered_files
                if f.language not in {"Unknown", "Binary"}
            )
        )

        # Reuse Explorer config & tech detection safely on discovered relative paths
        entries = [
            FileEntry(
                relative_path=f.relative_path,
                extension=f.extension,
                size_bytes=f.size_bytes,
                classification=FileClassification.CONFIG
                if Path(f.relative_path).name.lower()
                in {"pyproject.toml", "package.json", "requirements.txt", "go.mod", "cargo.toml"}
                else FileClassification.SOURCE,
                language=f.language,
            )
            for f in all_files
        ]
        configs, _, _ = ConfigurationInspector(ExplorerConfig()).inspect_configs(
            root, entries
        )
        techs = TechnologyDetector().detect_technologies(entries, configs, lang_counts)
        frameworks = [t.name for t in techs]
        deps: list[str] = []
        entry_points: list[str] = []
        for cfg in configs:
            deps.extend(cfg.dependencies)
            entry_points.extend(cfg.entry_points)
        for f in filtered_files:
            if Path(f.relative_path).name.lower() in {
                "main.py",
                "app.py",
                "server.py",
                "index.ts",
                "index.js",
                "main.go",
                "main.rs",
            } and f.relative_path not in entry_points:
                entry_points.append(f.relative_path)

        important_files = [
            f.relative_path
            for f in filtered_files
            if Path(f.relative_path).name.lower()
            in {
                "pyproject.toml",
                "package.json",
                "requirements.txt",
                "readme.md",
                "main.py",
                "app.py",
                "index.ts",
            }
        ][:12]

        allowed_paths = {f.relative_path for f in filtered_files}
        symbols = idx_store.search_symbols(query=symbol, limit=120)
        filtered_syms = [
            s
            for s in symbols
            if s.file_path in allowed_paths
            and s.kind != IndexedSymbolKind.MODULE
        ]
        top_symbols = [
            f"{s.file_path}:{s.start_line}-{s.end_line} {s.kind.value} {s.qualified_name}"
            for s in filtered_syms[:35]
        ]

        imports = idx_store.get_imports()
        import_edges = [
            f"{imp.source_file} -> {imp.resolved_target_file or imp.imported_module} [{imp.resolution_status.value}]"
            for imp in imports
            if imp.source_file in allowed_paths
        ][:25]

        routes = idx_store.find_routes(path_filter=route)
        route_lines = [
            f"{rt.http_method} {rt.route_path} -> {rt.handler_name or 'handler'} ({rt.file_path}:{rt.line_number})"
            for rt in routes
            if rt.file_path in allowed_paths
        ][:25]

        modules = [
            f.relative_path
            for f in filtered_files
            if f.language not in {"Unknown", "Binary", "Text"}
        ][:30]

        text = self._render_budgeted_text(
            root=root,
            main_dirs=main_dirs,
            lang_counts=lang_counts,
            frameworks=frameworks,
            deps=list(dict.fromkeys(deps[:15])),
            entry_points=entry_points[:10],
            modules=modules,
            top_symbols=top_symbols,
            import_edges=import_edges,
            routes=route_lines,
            max_tokens=max_tokens,
        )
        est_tokens = self.estimator.estimate_text(text, is_code=False)

        return RepositoryMap(
            workspace_root=str(root),
            main_directories=main_dirs,
            important_files=important_files,
            languages=lang_counts,
            frameworks=frameworks,
            dependencies=list(dict.fromkeys(deps[:15])),
            entry_points=entry_points[:10],
            modules=modules,
            top_symbols=top_symbols,
            import_edges=import_edges,
            routes=route_lines,
            estimated_tokens=est_tokens,
            text=text,
        )

    def _render_budgeted_text(
        self,
        *,
        root: Path,
        main_dirs: list[str],
        lang_counts: dict[str, int],
        frameworks: list[str],
        deps: list[str],
        entry_points: list[str],
        modules: list[str],
        top_symbols: list[str],
        import_edges: list[str],
        routes: list[str],
        max_tokens: int,
    ) -> str:
        sections: list[str] = [
            f"REPOSITORY MAP: {root}",
            f"Directories: {', '.join(main_dirs) or 'root only'}",
            f"Languages: {', '.join(f'{k} ({v})' for k, v in lang_counts.items()) or 'none'}",
        ]
        if frameworks:
            sections.append(f"Frameworks: {', '.join(frameworks)}")
        if deps:
            sections.append(f"Dependencies: {', '.join(deps)}")
        if entry_points:
            sections.append(f"Entry Points: {', '.join(entry_points)}")

        remaining = max(0, max_tokens - self.estimator.estimate_text("\n".join(sections), is_code=False))
        for heading, items in (
            ("API Routes", routes),
            ("Key Symbols", top_symbols),
            ("Modules", modules),
            ("Imports", import_edges),
        ):
            if not items or remaining <= 40:
                continue
            block_lines = [f"{heading}:"]
            for line in items:
                candidate = f"- {line}"
                cost = self.estimator.estimate_text(candidate, is_code=False)
                if cost > remaining:
                    break
                block_lines.append(candidate)
                remaining -= cost
            if len(block_lines) > 1:
                sections.append("\n".join(block_lines))

        return "\n".join(sections)
