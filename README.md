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

## Development & Verification

```powershell
# Run full automated test suite
.\.venv\Scripts\pytest.exe -v

# Run linter
.\.venv\Scripts\ruff.exe check .
```
