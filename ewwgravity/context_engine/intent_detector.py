"""Deterministic-first natural-language intent detection for Context Engine."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from ewwgravity.context_engine.models import DetectedIntent, IntentType
from ewwgravity.core.ollama_client import OllamaError, OllamaMessage

if TYPE_CHECKING:
    from ewwgravity.core.ollama_client import OllamaClient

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

_COMPLETE_SOURCE_PHRASES = (
    "complete code",
    "full code",
    "entire code",
    "whole code",
    "complete source",
    "full source",
    "entire source",
    "complete file",
    "full file",
    "whole file",
    "show all of",
    "print the file",
    "print complete",
)

_PROJECT_SUMMARY_PHRASES = (
    "summarize the project",
    "summarize this project",
    "summarize complete architecture",
    "summarize the complete architecture",
    "complete architecture of this project",
    "architecture of this project",
    "project architecture",
    "explain this project",
    "explain the project",
    "explain me about this project",
    "explain about this project",
    "overview of this project",
    "overview of the project",
    "how this project works",
    "how does this project work",
    "what does this project do",
    "describe this project",
)

_SUMMARIZE_FILE_PHRASES = (
    "summarize",
    "summary of",
    "explain the entire",
    "explain entire",
    "explain whole",
    "overview of",
    "high level of",
)

_SEARCH_PHRASES = (
    "find where",
    "where is",
    "where are",
    "search for",
    "locate ",
    "which file",
    "across the project",
    "how does",
    "how do",
)

_EXPLAIN_FILE_PHRASES = (
    "explain",
    "describe",
    "inspect",
    "analyze",
    "analyse",
    "review",
    "walk me through",
    "what is in",
    "what does",
    "read ",
    "show ",
)

_PREVIOUS_FILE_PHRASES = (
    "this file",
    "that file",
    "the same file",
    "same file",
    "in it",
)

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
        "initialized",
    }
)


class IntentDetector:
    """Detects user file/code intent deterministically with optional Ollama fallback."""

    def detect(
        self,
        query: str,
        *,
        previous_file: str | None = None,
    ) -> DetectedIntent:
        """Classify user query deterministically without calling any LLM."""
        raw_query = query.strip()
        lowered = raw_query.lower()

        if not raw_query:
            return DetectedIntent(intent=IntentType.GENERAL_QUESTION, raw_query=raw_query)

        relative_path, filename = self._extract_file_reference(raw_query)
        used_previous = False
        if (
            filename is None
            and relative_path is None
            and previous_file
            and any(phrase in lowered for phrase in _PREVIOUS_FILE_PHRASES)
        ):
            relative_path = previous_file
            filename = previous_file.split("/")[-1]
            used_previous = True

        symbol_name = self._extract_symbol(raw_query, filename=filename)
        line_start, line_end = self._extract_line_range(raw_query)
        search_terms = self._extract_search_terms(
            raw_query, filename=filename, symbol_name=symbol_name
        )

        # 1. Explicit request for complete file source
        if (filename or relative_path) and any(
            phrase in lowered for phrase in _COMPLETE_SOURCE_PHRASES
        ):
            return DetectedIntent(
                intent=IntentType.SHOW_COMPLETE_FILE,
                raw_query=raw_query,
                filename=filename,
                relative_path=relative_path,
                symbol_name=symbol_name,
                search_terms=search_terms,
                line_start=line_start,
                line_end=line_end,
                requires_complete_source=True,
                used_previous_file=used_previous,
            )

        # 2. Whole-project summary / architecture request (only if no specific file is named)
        if filename is None and relative_path is None and any(
            phrase in lowered for phrase in _PROJECT_SUMMARY_PHRASES
        ):
            return DetectedIntent(
                intent=IntentType.SUMMARIZE_PROJECT,
                raw_query=raw_query,
                search_terms=search_terms,
            )

        # 3. Specific symbol question (with or without explicit filename)
        if symbol_name and symbol_name.lower() not in {"project", "file", "code", "architecture"}:
            return DetectedIntent(
                intent=IntentType.EXPLAIN_SYMBOL,
                raw_query=raw_query,
                filename=filename,
                relative_path=relative_path,
                symbol_name=symbol_name,
                search_terms=search_terms,
                line_start=line_start,
                line_end=line_end,
                used_previous_file=used_previous,
            )

        # 4. File-level summary ("summarize main.py", "explain entire app.py")
        if (filename or relative_path) and any(
            phrase in lowered for phrase in _SUMMARIZE_FILE_PHRASES
        ):
            return DetectedIntent(
                intent=IntentType.SUMMARIZE_FILE,
                raw_query=raw_query,
                filename=filename,
                relative_path=relative_path,
                search_terms=search_terms,
                line_start=line_start,
                line_end=line_end,
                used_previous_file=used_previous,
            )

        # 5. General explanation or inspection of a named file
        if filename or relative_path:
            if line_start is not None or any(
                phrase in lowered for phrase in _EXPLAIN_FILE_PHRASES
            ):
                intent_type = IntentType.EXPLAIN_FILE
            else:
                intent_type = IntentType.EXPLAIN_FILE
            return DetectedIntent(
                intent=intent_type,
                raw_query=raw_query,
                filename=filename,
                relative_path=relative_path,
                search_terms=search_terms,
                line_start=line_start,
                line_end=line_end,
                used_previous_file=used_previous,
            )

        # 6. Cross-project search ("find where database connection is initialized")
        if any(phrase in lowered for phrase in _SEARCH_PHRASES) and (
            "project" in lowered
            or "where" in lowered
            or "find" in lowered
            or "locate" in lowered
            or "across" in lowered
            or "functionality" in lowered
            or "connection" in lowered
            or "database" in lowered
            or "auth" in lowered
            or "login" in lowered
        ):
            return DetectedIntent(
                intent=IntentType.SEARCH_CODE,
                raw_query=raw_query,
                search_terms=search_terms,
                confidence=0.85,
            )

        return DetectedIntent(
            intent=IntentType.GENERAL_QUESTION,
            raw_query=raw_query,
            search_terms=search_terms,
            confidence=0.9,
        )

    async def detect_async(
        self,
        query: str,
        *,
        previous_file: str | None = None,
        ollama_client: OllamaClient | None = None,
        allow_llm_fallback: bool = False,
    ) -> DetectedIntent:
        """Detect intent deterministically, using local Ollama only when requested."""
        result = self.detect(query, previous_file=previous_file)
        if (
            not allow_llm_fallback
            or ollama_client is None
            or result.intent != IntentType.GENERAL_QUESTION
        ):
            return result

        # Only invoke Ollama fallback when the question mentions project-like concepts.
        lowered = query.lower()
        if not any(
            hint in lowered
            for hint in ("project", "repo", "codebase", "module", "endpoint", "route", "handler")
        ):
            return result

        prompt = (
            "Classify the user coding question into one intent JSON object.\n"
            "Allowed intents: EXPLAIN_FILE, SHOW_COMPLETE_FILE, EXPLAIN_SYMBOL, "
            "SEARCH_CODE, SUMMARIZE_PROJECT, SUMMARIZE_FILE, GENERAL_QUESTION.\n"
            f"User query: {query}\n"
            'Return ONLY valid JSON: {"intent": "...", "filename": null, "symbol_name": null, "search_terms": []}'
        )
        try:
            raw = await ollama_client.chat(
                [OllamaMessage(role="user", content=prompt)]
            )
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end > start:
                parsed = json.loads(raw[start : end + 1])
                raw_intent = str(parsed.get("intent", "GENERAL_QUESTION")).upper()
                if raw_intent in IntentType._value2member_map_:
                    return DetectedIntent(
                        intent=IntentType(raw_intent),
                        raw_query=query.strip(),
                        filename=parsed.get("filename"),
                        symbol_name=parsed.get("symbol_name"),
                        search_terms=[
                            str(t) for t in parsed.get("search_terms", []) if str(t).strip()
                        ]
                        or result.search_terms,
                        confidence=0.75,
                    )
        except (OllamaError, json.JSONDecodeError, TypeError, ValueError):
            pass

        return result

    @staticmethod
    def _extract_file_reference(query: str) -> tuple[str | None, str | None]:
        """Extract an explicit relative path and/or filename from user text."""
        path_match = _EXPLICIT_PATH_RE.search(query)
        if path_match:
            normalized = path_match.group(1).replace("\\", "/").lstrip("./")
            return normalized, normalized.split("/")[-1]

        file_match = _FILENAME_RE.search(query)
        if file_match:
            name = file_match.group(1)
            return None, name

        for token in re.findall(r"[A-Za-z0-9_.-]+", query):
            if token.lower() in _NAMED_CONFIG_FILENAMES:
                return None, token

        return None, None

    @staticmethod
    def _extract_symbol(query: str, *, filename: str | None = None) -> str | None:
        """Extract a function, class, or method name from user text."""
        file_stem = filename.rsplit(".", 1)[0].lower() if filename and "." in filename else ""
        for pattern in _SYMBOL_PATTERNS:
            match = pattern.search(query)
            if not match:
                continue
            candidate = match.group(1).strip("`")
            lowered = candidate.lower()
            if lowered in _STOP_WORDS or lowered == file_stem:
                continue
            if lowered in {"python", "code", "file", "project", "class", "function", "method"}:
                continue
            return candidate
        return None

    @staticmethod
    def _extract_line_range(query: str) -> tuple[int | None, int | None]:
        """Extract optional start/end line references such as 'lines 20-60'."""
        match = _LINE_RANGE_RE.search(query)
        if not match:
            return None, None
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) else start
        if start <= 0:
            start = 1
        end = max(end, start)
        return start, end

    @staticmethod
    def _extract_search_terms(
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
        return terms[:12]
