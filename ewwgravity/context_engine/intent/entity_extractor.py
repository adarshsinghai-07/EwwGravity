"""Deterministic entity extraction separate from LLM intent classification."""

from __future__ import annotations

import re
from pathlib import Path

from ewwgravity.context_engine.intent.intent_models import (
    MAX_SEARCH_TERMS,
    ExtractedEntities,
    IntentClassification,
)

_COMMON_EXTS = (
    r"py|pyi|js|mjs|cjs|jsx|ts|tsx|java|c|h|cpp|cc|cxx|hpp|cs|go|rs|php|rb|"
    r"html|htm|css|scss|json|yaml|yml|toml|md|txt|sql|sh|ps1|bat|xml|ini|cfg|env\.example"
)

_EXPLICIT_PATH_RE = re.compile(
    rf"(?<![\w.-])([A-Za-z0-9_.-]+(?:[/\\][A-Za-z0-9_.-]+)+\.(?:{_COMMON_EXTS}))(?![\w.])",
    re.IGNORECASE,
)

_FILENAME_RE = re.compile(
    rf"(?<![\w.-])([A-Za-z0-9_.-]+\.(?:{_COMMON_EXTS}))(?![\w.])",
    re.IGNORECASE,
)

_NAMED_CONFIG_FILENAMES = {
    "dockerfile",
    "makefile",
    "readme",
    ".gitignore",
    ".env.example",
}

_LINE_RANGE_RE = re.compile(
    r"(?:lines?\s+|#L)(\d+)(?:\s*(?:-|to|\.\.)\s*L?(\d+))?",
    re.IGNORECASE,
)

_SYMBOL_PATTERNS = [
    re.compile(
        r"\b(?:function|func|method|def|class|struct|interface)\s+`?([A-Za-z_][A-Za-z0-9_]*)`?",
        re.IGNORECASE,
    ),
    re.compile(
        r"`?([A-Za-z_][A-Za-z0-9_]*)`?\s+(?:function|func|method|class|struct|interface)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwhat\s+does\s+(?:the\s+)?`?([A-Za-z_][A-Za-z0-9_]*)`?\s+(?:do|return|handle)\b",
        re.IGNORECASE,
    ),
]

_PREVIOUS_FILE_PHRASES = (
    "this file",
    "that file",
    "the same file",
    "same file",
    "in it",
)

_VALID_SYMBOL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")

_STOP_WORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "in",
        "of",
        "on",
        "to",
        "for",
        "and",
        "or",
        "this",
        "that",
        "project",
        "file",
        "code",
        "explain",
        "me",
        "about",
        "show",
        "give",
        "complete",
        "full",
        "entire",
        "summarize",
        "find",
        "where",
        "how",
        "does",
        "do",
        "work",
        "works",
        "across",
        "function",
        "class",
        "method",
        "what",
        "want",
        "understand",
        "responsible",
        "happens",
        "when",
        "here",
        "initialized",
    }
)


class EntityExtractor:
    """Extracts and sanitizes file paths, symbols, line ranges, and search terms."""

    def extract(
        self,
        query: str,
        *,
        previous_file: str | None = None,
    ) -> ExtractedEntities:
        """Extract structured code entities deterministically from user text."""
        raw_query = query.strip()
        lowered = raw_query.lower()

        relative_path, filename = self.extract_file_reference(raw_query)
        references_prev = any(phrase in lowered for phrase in _PREVIOUS_FILE_PHRASES)
        used_previous = False
        if (
            filename is None
            and relative_path is None
            and previous_file
            and references_prev
        ):
            relative_path = previous_file
            filename = previous_file.split("/")[-1]
            used_previous = True

        symbol_name = self.extract_symbol(raw_query, filename=filename)
        line_start, line_end = self.extract_line_range(raw_query)
        search_terms = self.extract_search_terms(
            raw_query, filename=filename, symbol_name=symbol_name
        )

        return ExtractedEntities(
            filename=filename,
            relative_path=relative_path,
            symbol_name=symbol_name,
            line_start=line_start,
            line_end=line_end,
            search_terms=search_terms,
            references_previous_file=references_prev,
            used_previous_file=used_previous,
        )

    def merge_with_llm(
        self,
        base: ExtractedEntities,
        classification: IntentClassification,
        *,
        previous_file: str | None = None,
    ) -> ExtractedEntities:
        """Merge LLM-suggested entities without letting them override explicit user targets."""
        filename = base.filename
        relative_path = base.relative_path
        used_previous = base.used_previous_file

        # Preserve explicit user filename/path strictly; adopt LLM suggestion only if missing.
        if (
            filename is None
            and relative_path is None
            and classification.file_reference
        ):
            llm_ref = classification.file_reference.strip().replace("\\", "/")
            # Reject obvious traversal or absolute host paths at extraction boundary too.
            if (
                not Path(llm_ref).is_absolute()
                and ".." not in Path(llm_ref).parts
                and (len(llm_ref) > 0)
            ):
                if "/" in llm_ref:
                    cleaned = llm_ref.removeprefix("./")
                    relative_path = cleaned
                    filename = cleaned.split("/")[-1]
                else:
                    filename = llm_ref

        if (
            filename is None
            and relative_path is None
            and base.references_previous_file
            and previous_file
        ):
            relative_path = previous_file
            filename = previous_file.split("/")[-1]
            used_previous = True

        symbol_name = base.symbol_name
        if symbol_name is None and classification.symbol_name:
            cand = classification.symbol_name.strip("`'\"")
            if _VALID_SYMBOL_RE.match(cand) and cand.lower() not in {
                "file",
                "project",
                "code",
                "function",
                "class",
                "method",
            }:
                symbol_name = cand

        merged_terms: list[str] = []
        seen: set[str] = set()
        for term in [*base.search_terms, *classification.search_terms]:
            low = term.lower()
            if low and low not in seen:
                seen.add(low)
                merged_terms.append(term)
            if len(merged_terms) >= MAX_SEARCH_TERMS:
                break

        return ExtractedEntities(
            filename=filename,
            relative_path=relative_path,
            symbol_name=symbol_name,
            line_start=base.line_start,
            line_end=base.line_end,
            search_terms=merged_terms,
            references_previous_file=base.references_previous_file,
            used_previous_file=used_previous,
        )

    @staticmethod
    def extract_file_reference(query: str) -> tuple[str | None, str | None]:
        """Extract an explicit relative path and/or filename from user text."""
        path_match = _EXPLICIT_PATH_RE.search(query)
        if path_match:
            normalized = path_match.group(1).replace("\\", "/").removeprefix("./")
            return normalized, normalized.split("/")[-1]

        file_match = _FILENAME_RE.search(query)
        if file_match:
            return None, file_match.group(1)

        for token in re.findall(r"[A-Za-z0-9_.-]+", query):
            if token.lower() in _NAMED_CONFIG_FILENAMES:
                return None, token

        return None, None

    @staticmethod
    def extract_symbol(query: str, *, filename: str | None = None) -> str | None:
        """Extract a function, class, or method name from user text."""
        file_stem = (
            filename.rsplit(".", 1)[0].lower()
            if filename and "." in filename
            else ""
        )
        for pattern in _SYMBOL_PATTERNS:
            match = pattern.search(query)
            if not match:
                continue
            candidate = match.group(1).strip("`")
            lowered = candidate.lower()
            if lowered in _STOP_WORDS or lowered == file_stem:
                continue
            if lowered in {
                "python",
                "code",
                "file",
                "project",
                "class",
                "function",
                "method",
            }:
                continue
            return candidate
        return None

    @staticmethod
    def extract_line_range(query: str) -> tuple[int | None, int | None]:
        """Extract optional start/end line references such as 'lines 20-60'."""
        match = _LINE_RANGE_RE.search(query)
        if not match:
            return None, None
        start = max(1, int(match.group(1)))
        end = int(match.group(2)) if match.group(2) else start
        end = max(end, start)
        return start, end

    @staticmethod
    def extract_search_terms(
        query: str, *, filename: str | None = None, symbol_name: str | None = None
    ) -> list[str]:
        """Extract meaningful keywords for code search and chunk ranking."""
        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,}", query)
        seen: set[str] = set()
        terms: list[str] = []
        excluded = set(_STOP_WORDS)
        if filename:
            excluded.add(filename.lower())
            excluded.update(part.lower() for part in filename.replace(".", " ").split())
        if symbol_name:
            terms.append(symbol_name)
            seen.add(symbol_name.lower())

        for token in tokens:
            low = token.lower()
            if low in excluded or low in seen:
                continue
            seen.add(low)
            terms.append(token)
            if len(terms) >= MAX_SEARCH_TERMS:
                break
        return terms
