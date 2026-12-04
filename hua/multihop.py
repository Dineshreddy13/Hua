import re
from pathlib import Path, PurePosixPath

import ollama

from hua import config
from hua.tools import find_symbols, grep_repo

PROMPT = """You are planning a second-hop lookup for a question about the {repo} codebase.
Review the retrieved snippets below. If they already contain enough implementation details to answer the question accurately, reply with ONLY:
SUFFICIENT

Otherwise, request up to 3 missing symbol definitions, referenced files, or exact grep terms needed to answer the question (for example, a base class, called method, or helper shown in an outline or import).
Reply ONLY with lines using these exact formats (no prose, no numbering):
SYMBOL: ClassOrMethodName
FILE: path/to/file.py
GREP: exact_term

Question: {question}

Retrieved snippets:
{context}
"""

ACTION_RE = re.compile(r"^(SYMBOL|FILE|GREP)\s*:\s*(.+)$", re.IGNORECASE)
_TEST_DIR_PARTS = {"tests", "test", "testing"}
last_error: str = ""


def _is_test(path: str) -> bool:
    parts = PurePosixPath(path).parts
    if set(parts[:-1]) & _TEST_DIR_PARTS:
        return True
    name = parts[-1].lower() if parts else ""
    return name.startswith("test_") or name.endswith("_test.py")


def _overlap_ratio(a: dict, b: dict) -> float:
    if a.get("type") == "overview" or b.get("type") == "overview":
        return 0.0
    if a["path"] != b["path"]:
        return 0.0
    overlap = min(a["end_line"], b["end_line"]) - max(a["start_line"], b["start_line"]) + 1
    if overlap <= 0:
        return 0.0
    smaller = min(
        a["end_line"] - a["start_line"] + 1,
        b["end_line"] - b["start_line"] + 1,
    )
    return overlap / smaller


def _summarize_context(chunks: list[dict], max_chars: int = 3500) -> str:
    parts: list[str] = []
    used = 0
    for c in chunks:
        if c.get("type") == "overview":
            header = f"[overview of {c['path']}]"
            body = "\n".join(c["text"].splitlines()[:30])
        else:
            header = f"[{c['path']}:{c['start_line']}-{c['end_line']}] ({c.get('heading') or c.get('type')})"
            body = "\n".join(c["text"].splitlines()[:10])
        block = f"{header}\n{body}"
        if used + len(block) > max_chars and parts:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


def plan_hops(question: str, chunks: list[dict], repo_name: str) -> list[tuple[str, str]]:
    """Ask the chat model whether follow-up symbol/file/grep lookups are needed."""
    global last_error
    if not chunks:
        return []

    try:
        response = ollama.chat(
            model=config.CHAT_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": PROMPT.format(
                        repo=repo_name,
                        question=question,
                        context=_summarize_context(chunks),
                    ),
                }
            ],
            think=False,
            options={"temperature": 0, "num_predict": 120, "num_ctx": config.NUM_CTX},
        )
        raw = (response["message"]["content"] or "").strip()
    except Exception as e:
        last_error = repr(e)
        return []

    if not raw:
        last_error = "empty multihop reply"
        return []

    if re.search(r"^\s*SUFFICIENT\b", raw, re.IGNORECASE | re.MULTILINE):
        return []

    actions: list[tuple[str, str]] = []
    for line in raw.splitlines():
        line = re.sub(r"^[\-\*\d.\)\s]+", "", line.strip())
        m = ACTION_RE.match(line)
        if not m:
            continue
        kind = m.group(1).upper()
        target = m.group(2).strip().strip("`\"'")
        if not target or target.lower() in {"none", "n/a"}:
            continue
        pair = (kind, target)
        if pair not in actions:
            actions.append(pair)
        if len(actions) >= 3:
            break
    return actions


def _read_slice(
    repo_path: Path,
    rel_path: str,
    start_line: int,
    end_line: int,
    heading: str,
) -> dict | None:
    root = repo_path.resolve()
    full = (root / rel_path).resolve()
    if root not in full.parents or not full.is_file():
        return None
    lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        return None
    s = max(1, start_line)
    e = min(len(lines), end_line, s + config.MAX_HOP_LINES - 1)
    if s > e:
        return None
    return {
        "id": f"{rel_path}:{s}-{e}",
        "path": rel_path,
        "start_line": s,
        "end_line": e,
        "type": "code",
        "heading": heading,
        "text": "\n".join(lines[s - 1 : e]),
        "distance": None,
        "hop": True,
    }


def _resolve_symbol(
    name: str,
    repo_path: Path | None,
    records: dict[str, dict],
    downweight_tests: bool,
) -> list[dict]:
    if repo_path is not None:
        syms, _, _ = find_symbols(repo_path, name, exact=True, max_results=6)
        if not syms:
            syms, _, _ = find_symbols(repo_path, name, exact=False, max_results=6)
        if downweight_tests:
            non_test = [s for s in syms if not _is_test(s["path"])]
            if non_test:
                syms = non_test
        out = []
        for s in syms[:2]:
            end = s["end_line"] if s["end_line"] > s["start_line"] else s["start_line"] + 30
            chunk = _read_slice(repo_path, s["path"], s["start_line"], end, s["qualname"])
            if chunk:
                out.append(chunk)
        return out

    q = name.lower()
    hits = [
        {**rec, "distance": None, "hop": True}
        for rec in records.values()
        if rec.get("type") == "code" and q in (rec.get("heading") or "").lower()
    ]
    if downweight_tests:
        non_test = [h for h in hits if not _is_test(h["path"])]
        if non_test:
            hits = non_test
    return hits[:2]


def _resolve_file(target: str, records: dict[str, dict]) -> list[dict]:
    norm = target.replace("\\", "/").lstrip("./").lower()
    matches = [
        {**rec, "distance": None, "hop": True}
        for rec in records.values()
        if rec["path"].lower() == norm or rec["path"].lower().endswith("/" + norm)
    ]
    # Prefer code chunks first, then file overview
    code_hits = [m for m in matches if m.get("type") != "overview"]
    code_hits.sort(
        key=lambda m: (
            0 if m.get("heading") and m.get("heading") != "module-level" else 1,
            m["path"],
            m["start_line"],
        )
    )
    ov_hits = [
        m for m in matches if m.get("type") == "overview" and m.get("heading") == "file overview"
    ]
    return code_hits[:2] + ov_hits[:1]


def _resolve_grep(
    term: str,
    repo_path: Path | None,
    records: dict[str, dict],
    downweight_tests: bool,
) -> list[dict]:
    if repo_path is not None:
        try:
            matches, _, _ = grep_repo(repo_path, term, max_matches=10)
        except re.error:
            return []
        if downweight_tests:
            non_test = [m for m in matches if not _is_test(m["path"])]
            if non_test:
                matches = non_test
        out = []
        for m in matches[:2]:
            enclosing = next(
                (
                    {**rec, "distance": None, "hop": True}
                    for rec in records.values()
                    if rec.get("type") != "overview"
                    and rec["path"] == m["path"]
                    and rec["start_line"] <= m["line"] <= rec["end_line"]
                ),
                None,
            )
            if enclosing:
                out.append(enclosing)
            else:
                chunk = _read_slice(
                    repo_path,
                    m["path"],
                    max(1, m["line"] - 10),
                    m["line"] + 20,
                    f"match:{term}",
                )
                if chunk:
                    out.append(chunk)
        return out

    q = term.lower()
    hits = [
        {**rec, "distance": None, "hop": True}
        for rec in records.values()
        if rec.get("type") != "overview" and q in rec["text"].lower()
    ]
    return hits[:2]


def resolve_hops(
    actions: list[tuple[str, str]],
    existing_chunks: list[dict],
    repo_path: Path | None,
    records: dict[str, dict],
    downweight_tests: bool = True,
) -> tuple[list[dict], list[str]]:
    """Resolve planned SYMBOL/FILE/GREP lookups into deduplicated context chunks."""
    resolved: list[dict] = []
    labels: list[str] = []

    def try_add(c: dict) -> bool:
        pool = existing_chunks + resolved
        if any(c["id"] == s["id"] for s in pool):
            return False
        if any(_overlap_ratio(c, s) > 0.5 for s in pool):
            return False
        resolved.append(c)
        return True

    for kind, target in actions:
        if kind == "SYMBOL":
            cands = _resolve_symbol(target, repo_path, records, downweight_tests)
        elif kind == "FILE":
            cands = _resolve_file(target, records)
        elif kind == "GREP":
            cands = _resolve_grep(target, repo_path, records, downweight_tests)
        else:
            cands = []

        added_any = False
        for c in cands:
            if len(resolved) >= config.MULTIHOP_CHUNKS:
                break
            if try_add(c):
                added_any = True
        if added_any:
            labels.append(f"{kind.lower()}:{target}")
        if len(resolved) >= config.MULTIHOP_CHUNKS:
            break

    return resolved, labels
