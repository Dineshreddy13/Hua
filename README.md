# Hua

**Hua** is a local, terminal-based codebase assistant that answers questions about any repository with **verified `file:line` citations**. It runs completely locally using Ollama, ChromaDB, BM25, Tree-sitter, and a local cross-encoder reranker—no cloud LLM API keys required.

---

## Features

- **100% Local & Private:** Uses [Ollama](https://ollama.com) (`qwen2.5-coder:7b` for chat/rewriting/multi-hop planning, `nomic-embed-text` for embeddings), [ChromaDB](https://www.trychroma.com/) for persistent vector storage, and `BAAI/bge-reranker-base` for local reranking.
- **Multi-Language AST Chunking & Outlines:**
  - **Python (`.py`):** AST-based chunking (preserving decorators and leading comments, splitting large classes into methods, packing small units) plus cross-file base-class, subclass, and reverse-import tracking.
  - **16 Additional Code Extensions (Tree-sitter):** `.js`, `.jsx`, `.ts`, `.tsx`, `.java`, `.go`, `.rs`, `.c`, `.h`, `.cpp`, `.hpp`, `.cs`, `.rb`, `.php`, `.kt`, `.swift` get AST-aware chunking, class/impl splitting, and `[Lstart-end]` file outlines.
  - **Documentation:** Heading-aware Markdown/MDX chunking (`.md`, `.mdx`) and `.rst` window chunking.
- **Hybrid Multi-Pass RAG:**
  - Query condensation for multi-turn follow-ups and LLM keyword/identifier query rewriting.
  - Dense cosine vector search fused with code-aware BM25 (`snake_case` & `CamelCase` tokenization) via weighted Reciprocal Rank Fusion (RRF).
  - Intent routing for architecture, explanation, file-specific, and test queries (with test-file downweighting on non-test questions).
  - Cross-encoder reranking with relevance floor filtering.
  - **Two-pass multi-hop lookup:** Automatically resolves missing `SYMBOL:`, `FILE:`, or `GREP:` references when pass-1 snippets aren't enough.
- **Verified Citations:** Prompts feed real line numbers into context, and every `[path:start-end]` citation in the response is verified against the retrieved snippets.
- **Interactive Repo Management & Code Tools:** Prompt to add a repo on first launch, switch or add repos live with `/repo`, and inspect code directly with `/grep`, `/symbol`, `/files`, and `/open`.

---

## Prerequisites

1. **Python 3.10+**
2. **Git**
3. **[Ollama](https://ollama.com/download)** running locally with the default models pulled:

```bash
ollama pull qwen2.5-coder:7b
ollama pull nomic-embed-text
```

---

## Installation

```bash
git clone <your-repo-url>
cd Hua
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Install dependencies:

```bash
pip install -r requirements.txt
```

> **Note:** On first use of a non-Python language or the default `cross-encoder` reranker, `tree-sitter-language-pack` and `sentence-transformers` download and cache their local artifacts into `chroma_db/tree_sitter` and the Hugging Face cache respectively.

---

## Usage

Start Hua:

```bash
python main.py
```

- **First run (no repositories yet):** Hua prompts you to enter a GitHub/Git repository URL or a local directory path.
- **Existing repositories:** If one repository exists, Hua loads it automatically; if multiple exist, Hua loads the last active repository (or lets you pick from a numbered list on first launch).
- **Incremental indexing:** File changes are tracked with SHA-256 chunk hashes in ChromaDB, so re-runs only embed added or modified chunks and remove deleted ones.

### CLI Options

```text
python main.py [options]
```

| Flag | Description |
| --- | --- |
| `--pull` | Pull latest commits if the selected repository is a remote clone |
| `--reset` | Rebuild the vector index from scratch for the selected repository |
| `--model MODEL` | Override the Ollama chat model (default: `qwen2.5-coder:7b`) |
| `--embed-model EMBED_MODEL` | Override the Ollama embedding model (default: `nomic-embed-text`) |
| `--reranker {cross-encoder,llm,none}` | Select reranker backend (default: `cross-encoder`) |
| `--top-k TOP_K` | Number of retrieved chunks for focused queries (default: `6`) |
| `--no-hybrid` | Disable BM25 keyword fusion (vector search only) |
| `--no-rewrite` | Disable LLM query rewriting |
| `--no-overview` | Disable architecture/file overview routing |
| `--no-multihop` | Disable second-hop symbol/file/grep lookup |
| `--debug` | Print intent, rewrite plan, stage counts, chunk scores, and errors |

---

## Interactive Commands

Inside the `hua>` prompt:

| Command | Description |
| --- | --- |
| `/repo [name\|#\|url\|path]` | List repositories, switch active repo, or add a new remote/local repo (`--pull`, `--reset`) |
| `/sources` | Show the retrieved sources and scores for the last answer |
| `/open path:start-end` | Print syntax-highlighted lines from the active repo (e.g. `/open src/flask/app.py:100-130`) |
| `/grep [-E] [-s] [-p path] [-n limit] <pattern>` | Search repository text (`-E` regex, `-s` case-sensitive, `-p` path filter) |
| `/symbol [-e] [-p path] [-o] [-n limit] <name>` | Find symbol definitions across languages (`-e` exact, `-o` open top match; alias `/sym`) |
| `/files [filter]` | List indexed repository files and line counts |
| `/hybrid` | Toggle hybrid vector + BM25 search on/off |
| `/rerank` | Toggle reranking on/off |
| `/rewrite` | Toggle LLM query rewriting on/off |
| `/overview` | Toggle architecture & file overview routing on/off |
| `/multihop` | Toggle two-pass multi-hop lookup on/off |
| `/memory` | Toggle multi-turn conversation memory on/off |
| `/clear` | Clear conversation history |
| `/debug` | Toggle retrieval debug diagnostics on/off |
| `/config` | Display active models and retrieval settings |
| `/help` | Show command summary |
| `/exit` / `/quit` | Exit Hua |

---

## Configuration

Default settings live in [`hua/config.py`](hua/config.py), including chunk sizes (`CODE_CHUNK_LINES = 60`, `MAX_UNIT_LINES = 100`), models (`CHAT_MODEL`, `EMBED_MODEL`, `RERANK_MODEL`, `NUM_CTX = 8192`), retrieval limits (`CANDIDATES = 12`, `TOP_K = 6`, `EXPLAIN_TOP_K = 10`, `MAX_DISTANCE = 0.75`), test downweighting (`TEST_WEIGHT = 0.5`), and multi-hop bounds (`MULTIHOP_CHUNKS = 4`, `MAX_HOP_LINES = 70`).
