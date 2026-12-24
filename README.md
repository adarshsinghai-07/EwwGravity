# EWW Gravity

EWW Gravity is a local-first, Python-powered autonomous terminal coding assistant built with Textual, Pydantic, SQLite, and local Ollama (`qwen2.5-coder:7b`).

## Features Overview

- **Local Ollama Runtime (`http://localhost:11434`)**: Uses `qwen2.5-coder:7b` with streaming responses and zero cloud LLM providers or external API keys.
- **Interactive Terminal UI (Textual)**: Live status indicators, workspace detection, active task progress, and scrollable multi-turn conversation history.
- **Workspace Isolation**: Automatically detects the directory where `ewwgravity` is executed (`Path.cwd()`) and prevents path traversal or symlink escapes.
- **Read-Only Chat Mode (`/chat`)**: Explains code, answers questions, and inspects project files strictly read-only.
- **Multi-Agent Agent Mode (`/agent`)**: Coordinates Manager, Explorer, Planner (`EWW_GRAVITY_PLAN.md` + `start the code` approval gate), File Manager, Developer, Testing, Error Analysis, and Debugger agents.

---

## Running EWW Gravity

```powershell
# Launch inside any target project directory
ewwgravity
```

Slash commands:
- `/chat` — Switch to read-only Chat Mode
- `/agent` — Switch to autonomous Agent Mode
- `/help` — Show available commands
- `/status` — Show active workspace, mode, and local Ollama settings
- `/exit` — Exit safely

---

## 21. Project Context Engine & Large-Context Management (Phase 13)

EWW Gravity includes a dedicated **Project Context Engine** (`ewwgravity/context_engine/`) enabling grounded code comprehension across single files, specific functions/classes, multi-file searches, and 10,000+ line files in both Chat Mode and Agent Mode.

### Capabilities

1. **Natural-Language Intent Detection (`IntentDetector`)**
   - Deterministic-first extraction of filenames, relative paths, line ranges, and symbol names (`EXPLAIN_FILE`, `SHOW_COMPLETE_FILE`, `EXPLAIN_SYMBOL`, `SEARCH_CODE`, `SUMMARIZE_PROJECT`, `SUMMARIZE_FILE`, `GENERAL_QUESTION`), with optional local Ollama fallback when uncertain.
2. **Deterministic Workspace File Resolution (`FileResolver`)**
   - Skips `.git`, `node_modules`, `.venv`, `__pycache__`, `dist`, and `build`.
   - Prompts for interactive selection when multiple files share a basename (e.g., `./main.py` vs `./backend/main.py` vs `./frontend/main.py`).
   - Remembers the selected file for follow-up questions such as *"Explain the login function in this file"*.
   - Blocks traversal escapes and sensitive files (`.env`, private keys, credentials).
3. **AST & Multi-Language Structure Analysis + Chunking (`CodeAnalyzer`, `ChunkManager`)**
   - Uses Python's `ast` module (with line-regex fallback on syntax errors) plus lightweight JS/TS/Go/Rust/Java/C#/Markdown structural parsing with exact line boundaries.
   - Keeps functions and small classes intact inside token-bounded chunks, splitting oversized symbols into overlapping line ranges.
4. **Ranked Retrieval & SQLite FTS5 Search (`RetrievalEngine`)**
   - Distinguishes `direct_match`, `related_chunk`, `supporting_chunk`, and `uncertain_match`, and explicitly reports missing symbols instead of guessing.
5. **Token Budgeting & Multi-Pass Summarization (`TokenEstimator`, `ContextManager`)**
   - Enforces `OLLAMA_CONTEXT_LIMIT` (default `8192`) and `OLLAMA_RESPONSE_RESERVE` (default `1500`).
   - Uses Map-Reduce multi-pass chunk summarization with live progress (`Processed: X / Y chunks`) and SQLite hash caching (`context_chunk_cache`) with automatic staleness invalidation when files change.
6. **Paginated Complete Source Display**
   - Requests such as *"Give me the complete code of main.py"* stream exact numbered lines directly from disk (250 lines per page) with `Next Section` navigation and zero LLM regeneration.

### Practical Usage Examples

```text
> Explain the code in backend/main.py
> Explain the authenticate_user function in this file
> Give me the complete code of main.py
> Find where the database connection is initialized
> Summarize the complete architecture of this project
```

---

## 22. Hybrid LLM Intent Detection & Intelligent Request Routing (Phase 14)

EWW Gravity uses a two-stage **Hybrid Intent Detection** architecture (`ewwgravity/context_engine/intent/`) that combines fast deterministic rules with lightweight local Ollama JSON classification (`qwen2.5-coder:7b` at `http://localhost:11434`).

### Architecture & Routing Flow

1. **Special Input Bypass (Pre-Intent)**:
   - Empty prompts, slash commands (`/help`, `/status`, `/exit`, bare `/chat`, bare `/agent`), active file-disambiguation selections (`1`, `2`, clicking an option), and `Next Section` pagination are handled directly without invoking LLM intent classification.
2. **Stage 1 — Deterministic Detection (`DeterministicDetector`) & Entity Extraction (`EntityExtractor`)**:
   - Recognizes explicit filenames, relative paths, line ranges (`Show lines 10–50 of main.py`), direct source requests (`Give me the code of main.py`), symbol explanations, project summaries, and clear search queries locally with zero Ollama calls.
   - Pure general programming questions (`What is Python's GIL?`) also stay deterministic (`GENERAL_QUESTION`) with zero extra Ollama calls.
3. **Stage 2 — Local Ollama Classifier (`LLMIntentClassifier`)**:
   - Invoked only when deterministic classification lands on an **ambiguous** natural-language request that appears project-related (e.g., *"I want to understand how authentication happens in this application."* or *"What happens when this application starts?"*).
   - Uses a non-streaming structured JSON call (`response_format="json"`) through the shared `OllamaClient` with bounded timeout (`classification_timeout_seconds=8.0`) and strict Pydantic validation (`IntentClassification`).
4. **Confidence-Aware `IntentRouter` & Application-Controlled `ToolRouter`**:
   - Maps validated `IntentType` values strictly to predefined internal actions (`ToolAction`: `READ_COMPLETE_SOURCE`, `EXPLAIN_FILE_CONTEXT`, `EXPLAIN_SYMBOL_CONTEXT`, `SUMMARIZE_FILE_CONTEXT`, `SUMMARIZE_PROJECT_CONTEXT`, `SEARCH_PROJECT_CODE`, `NORMAL_CHAT`).
   - Explicit user filenames/paths are never overwritten by LLM guesses, and low-confidence or incomplete results ask for user clarification instead of guessing.
5. **Context-Sensitive Caching (`IntentCache`)**:
   - Caches valid `IntentClassification` results with bounded LRU capacity and TTL, keyed by normalized query, mode, `previous_file`, workspace root, conversation hint, and schema version. Failed or malformed responses are never cached.
6. **Ollama Fallback & Security**:
   - If Ollama times out, is unavailable, or returns malformed JSON, `IntentRouter` degrades safely to deterministic fallback or requests clarification without crashing.
   - All user messages and filenames are treated as untrusted data; `FileResolver` enforces workspace isolation and blocks sensitive files (`.env`, keys, traversal).

### Example Natural-Language Routing

```text
> Give me the code of main.py                         -> Deterministic -> SHOW_COMPLETE_FILE (no LLM call)
> Explain the login function in auth.py              -> Deterministic -> EXPLAIN_SYMBOL (no intent LLM call)
> What happens when this application starts?         -> Hybrid Ollama -> SEARCH_CODE -> Retrieval + Answer
> Where does this application connect to the DB?     -> Hybrid Ollama -> SEARCH_CODE -> Retrieval + Answer
> What is Python's GIL?                              -> Deterministic -> GENERAL_QUESTION (normal Chat)
```

---

## 23. Investigation Planner & Code Flow Analysis Engine (Phase 15)

EWW Gravity includes an **Investigation Planner & Code Flow Analysis Engine** (`ewwgravity/context_engine/investigation/`) for structured, evidence-verified repository investigations using local Ollama (`qwen2.5-coder:7b`).

### Supported Investigation Types

1. **`PROJECT_OVERVIEW`** — e.g. *"Explain me about this project."*
   - Inspects directory layout, languages, safe configuration manifests, dependencies, entry points, and cross-module imports.
2. **`API_ANALYSIS`** — e.g. *"How does the refund API work?"*
   - Locates matching route decorators/registrations, HTTP methods, handlers, auth/middleware checks, service calls, database operations, responses/errors, and tests, keeping multiple matching endpoints distinct.
3. **`FUNCTION_CALL_ANALYSIS`** — e.g. *"When is the create_order function called?"*
   - Locates the symbol definition, direct call sites, conditional execution branches, 2-hop caller chains, decorators/background dispatchers, imports, and related tests.
4. **`EXECUTION_FLOW_ANALYSIS`** — e.g. *"Give me the flow of the admin order API."*
   - Reconstructs sequential request flow from route/middleware/authorization through controller, service, DB operations, conditional branches, response generation, and error paths.

### Architecture, Safety, and Integration

- **Investigation Planner & Executor**: Plans ordered predefined operations (`INSPECT_PROJECT_STRUCTURE`, `SEARCH_ROUTES`, `FIND_SYMBOL_DEFINITION`, `FIND_SYMBOL_CALLERS`, `TRACE_SERVICE_AND_DB`, `FIND_MIDDLEWARE_AND_AUTH`, `FIND_RESPONSE_AND_ERRORS`, `FIND_RELATED_TESTS`) without letting the LLM run arbitrary code or commands.
- **Relationship Analyzer**: Uses Python `ast` for Python modules and best-effort heuristic matching for JS/TS/Java/Go without forcing Python AST onto non-Python source.
- **Evidence Verification**: `EvidenceVerifier` validates every file path and line range against real workspace files, separating confirmed relationships from inferred ones and blocking sensitive/outside files.
- **Chat Mode & Agent Mode**: Chat Mode uses `InvestigationPipeline` strictly read-only with live TUI progress updates; `ManagerAgent.investigate_task(...)` reuses the same pipeline for pre-planning/pre-debugging analysis without bypassing `EWW_GRAVITY_PLAN.md` approval.
- **Limitations**: Static call-site analysis inspects direct calls, decorators, and common dispatchers; dynamic reflection (`getattr`), runtime monkey-patching, or external scheduler triggers are marked as static analysis limitations rather than assuming a function is unused.

---

## 24. Repository Structural Indexing & Code Intelligence Foundation (Phase 16)

EWW Gravity includes a persistent, incremental **Repository Structural Indexing** engine (`ewwgravity/context_engine/indexing/`) inside the shared workspace SQLite database (`.ewwgravity/history.db`).

### Capabilities

1. **Workspace-Confined File Discovery (`FileDiscovery`)**
   - Recursively indexes workspace-relative files while excluding `.git`, `.venv`, `node_modules`, `__pycache__`, `dist`, `build`, `coverage`, `.next`, `.nuxt`, `vendor`, `.gradle`, and configurable exclusions.
   - Blocks traversal, external symlinks, binary files, oversized files, and sensitive files (`.env`, private keys, credentials); `.env.example` templates are skipped if real secret patterns appear.
2. **SHA-256 Incremental Indexing (`RepositoryIndexer`)**
   - Tracks `content_hash`, `size_bytes`, `modified_timestamp`, `parser_version`, and `schema_version` rather than relying on `mtime` alone.
   - Parses only new, modified, or errored files in atomic batches (`batch_size=50`), cleans up deleted files and their symbols/imports/calls/routes, and supports cancellation via `cancel_event`.
3. **Language-Aware Parsers (`ParserRegistry`)**
   - **Python (`PythonASTParser`)**: Stdlib AST extraction of classes, nested classes/functions, methods, `@property`, async functions, parameters, return annotations, decorators, constants, type aliases, imports (internal/stdlib/external/dynamic), call expressions, and FastAPI/Flask/Django routes (with partial regex fallback on syntax errors).
   - **JavaScript & TypeScript (`JSAndTSParser`)**: Extracts classes, methods, functions/arrow helpers, interfaces, enums, type aliases, constants, relative/package ES6 & CommonJS imports, call expressions, and Express/NestJS routes.
   - **Go, Rust, Java, C#, PHP, C/C++ (`SystemsBraceParser`)**: Extracts structs/classes/interfaces/enums/functions/methods, imports, and Go/Spring route declarations cleanly without forcing Python AST onto non-Python source.
   - Unsupported extensions retain metadata (`IndexStatus.UNSUPPORTED`) cleanly without crashing.
4. **Scope- & Import-Aware Call Resolution**
   - Resolves call expressions using local scope, `self` class members, and resolved file imports instead of merging identically named functions across modules. Dynamic dispatch (`getattr`) and ambiguous multi-definition calls are marked explicitly rather than fabricated.
5. **SQLite Schema & Repository Map (`RepositoryIndexStore`, `RepositoryMapGenerator`)**
   - Persists normalized `repository_index_metadata`, `indexed_files`, `symbols`, `imports`, `symbol_references`, `call_relationships`, `api_routes`, and `parser_errors` tables scoped strictly by `workspace_root`.
   - Builds filterable (`directory`, `language`, `module`, `symbol`, `route`) token-budgeted `RepositoryMap` summaries and verifies freshness on disk (`verify_location_freshness`) before trusting indexed line ranges.

### TUI Command & Offline Operation

```text
> /index          # Incremental structural index update with live TUI progress & stats
> /index full     # Full clean re-index of the active workspace
```

Deterministic indexing operates completely offline without requiring Ollama.

---

## Development & Verification

```powershell
# Run full automated test suite
.\.venv\Scripts\pytest.exe -v

# Run linter
.\.venv\Scripts\ruff.exe check .
```
