import ast
import re
from pathlib import Path

from hua.chunker import DEF_TYPES, _node_span
from hua.loader import load_repo_files
from hua.treesitter import parse_ts_file

# Language symbol patterns: (extensions, [(kind, regex_with_name_group)])
_JS_TS_EXTS = (".js", ".jsx", ".ts", ".tsx")
_LANG_SYMBOL_PATTERNS: list[tuple[tuple[str, ...], list[tuple[str, re.Pattern]]]] = [
    (
        _JS_TS_EXTS,
        [
            ("class", re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)")),
            ("function", re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)")),
            ("interface", re.compile(r"^\s*(?:export\s+)?interface\s+([A-Za-z_$][\w$]*)")),
            ("type", re.compile(r"^\s*(?:export\s+)?type\s+([A-Za-z_$][\w$]*)\s*(?:<[^>]+>)?\s*=")),
            ("enum", re.compile(r"^\s*(?:export\s+)?enum\s+([A-Za-z_$][\w$]*)")),
            ("function", re.compile(r"^\s*(?:export\s+)?(?:const|let)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>")),
        ],
    ),
    (
        (".go",),
        [
            ("func", re.compile(r"^\s*func\s+(?:\([^)]+\)\s+)?([A-Za-z_]\w*)\s*(?:\[[^\]]+\])?\s*\(")),
            ("struct", re.compile(r"^\s*type\s+([A-Za-z_]\w*)\s+struct\b")),
            ("interface", re.compile(r"^\s*type\s+([A-Za-z_]\w*)\s+interface\b")),
        ],
    ),
    (
        (".rs",),
        [
            ("fn", re.compile(r"^\s*(?:pub(?:\([^)]+\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_]\w*)")),
            ("struct", re.compile(r"^\s*(?:pub(?:\([^)]+\))?\s+)?struct\s+([A-Za-z_]\w*)")),
            ("enum", re.compile(r"^\s*(?:pub(?:\([^)]+\))?\s+)?enum\s+([A-Za-z_]\w*)")),
            ("trait", re.compile(r"^\s*(?:pub(?:\([^)]+\))?\s+)?trait\s+([A-Za-z_]\w*)")),
            ("impl", re.compile(r"^\s*impl(?:<[^>]+>)?\s+(?:[A-Za-z_]\w*\s+for\s+)?([A-Za-z_]\w*)")),
        ],
    ),
    (
        (".java", ".cs", ".kt", ".swift", ".php"),
        [
            ("class", re.compile(r"^\s*(?:(?:public|private|protected|internal|open|abstract|final|sealed|data|static)\s+)*class\s+([A-Za-z_]\w*)")),
            ("interface", re.compile(r"^\s*(?:(?:public|private|protected|internal)\s+)*(?:interface|protocol)\s+([A-Za-z_]\w*)")),
            ("enum", re.compile(r"^\s*(?:(?:public|private|protected|internal)\s+)*enum\s+([A-Za-z_]\w*)")),
            ("struct", re.compile(r"^\s*(?:(?:public|private|internal)\s+)*struct\s+([A-Za-z_]\w*)")),
            ("func", re.compile(r"^\s*(?:(?:public|private|protected|internal|override|open|static|suspend|async)\s+)*(?:fun|func|function)\s+([A-Za-z_]\w*)")),
        ],
    ),
    (
        (".rb",),
        [
            ("class", re.compile(r"^\s*class\s+([A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)")),
            ("module", re.compile(r"^\s*module\s+([A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)")),
            ("def", re.compile(r"^\s*def\s+(?:self\.)?([A-Za-z_]\w*[!?=]?)")),
        ],
    ),
    (
        (".c", ".cpp", ".h", ".hpp"),
        [
            ("class", re.compile(r"^\s*(?:template\s*<[^>]+>\s*)?class\s+([A-Za-z_]\w*)")),
            ("struct", re.compile(r"^\s*(?:typedef\s+)?struct\s+([A-Za-z_]\w*)")),
            ("enum", re.compile(r"^\s*(?:typedef\s+)?enum(?:\s+class)?\s+([A-Za-z_]\w*)")),
        ],
    ),
]

_EXT_PATTERN_MAP: dict[str, list[tuple[str, re.Pattern]]] = {
    ext: patterns for exts, patterns in _LANG_SYMBOL_PATTERNS for ext in exts
}


def _matches_path(rel_path: str, path_filter: str) -> bool:
    if not path_filter:
        return True
    norm_filter = path_filter.replace("\\", "/").lower()
    return norm_filter in rel_path.lower()


def grep_repo(
    repo_path: Path,
    pattern: str,
    path_filter: str = "",
    regex: bool = False,
    case_sensitive: bool = False,
    max_matches: int = 30,
) -> tuple[list[dict], int, bool]:
    """Search indexed repo files for a literal substring or regex.

    Returns (matches, total_matches, truncated).
    """
    if not pattern:
        return [], 0, False

    flags = 0 if case_sensitive else re.IGNORECASE
    compiled = re.compile(pattern, flags) if regex else None
    needle = pattern if case_sensitive else pattern.lower()

    matches: list[dict] = []
    total = 0

    for f in load_repo_files(repo_path):
        if not _matches_path(f["path"], path_filter):
            continue
        for lineno, line in enumerate(f["content"].splitlines(), 1):
            hit = bool(compiled.search(line)) if compiled else (
                needle in line if case_sensitive else needle in line.lower()
            )
            if not hit:
                continue
            total += 1
            if len(matches) < max_matches:
                matches.append({"path": f["path"], "line": lineno, "text": line})

    return matches, total, total > len(matches)


def _extract_python_symbols(file: dict) -> list[dict]:
    try:
        tree = ast.parse(file["content"])
    except Exception:
        return []

    lines = file["content"].splitlines()
    symbols: list[dict] = []

    def visit(body: list, prefix: str = ""):
        for node in body:
            if not isinstance(node, DEF_TYPES):
                continue
            start, end = _node_span(node, lines)
            if isinstance(node, ast.ClassDef):
                kind = "class"
            elif isinstance(node, ast.AsyncFunctionDef):
                kind = "async method" if prefix else "async def"
            else:
                kind = "method" if prefix else "def"

            qualname = f"{prefix}{node.name}"
            sig = lines[node.lineno - 1].strip() if 1 <= node.lineno <= len(lines) else node.name
            symbols.append(
                {
                    "name": node.name,
                    "qualname": qualname,
                    "kind": kind,
                    "path": file["path"],
                    "start_line": start,
                    "end_line": end,
                    "signature": sig,
                }
            )
            if isinstance(node, ast.ClassDef):
                visit(node.body, f"{qualname}.")

    visit(tree.body)
    return symbols


def _extract_regex_symbols(file: dict) -> list[dict]:
    patterns = _EXT_PATTERN_MAP.get(file["ext"])
    if not patterns:
        return []

    symbols: list[dict] = []
    for lineno, line in enumerate(file["content"].splitlines(), 1):
        for kind, pat in patterns:
            m = pat.match(line)
            if m:
                name = m.group(1)
                symbols.append(
                    {
                        "name": name,
                        "qualname": name,
                        "kind": kind,
                        "path": file["path"],
                        "start_line": lineno,
                        "end_line": lineno,
                        "signature": line.strip(),
                    }
                )
                break
    return symbols


def _extract_ts_symbols(file: dict) -> list[dict] | None:
    parsed = parse_ts_file(file["ext"], file["content"])
    if parsed is None:
        return None
    ts_units, _ = parsed
    lines = file["content"].splitlines()
    symbols: list[dict] = []

    def add_unit(u: dict, prefix: str = ""):
        qualname = f"{prefix}{u['name']}"
        def_line = u.get("def_line", u["start"])
        sig = lines[def_line - 1].strip() if 1 <= def_line <= len(lines) else u["name"]
        symbols.append(
            {
                "name": u["name"],
                "qualname": qualname,
                "kind": u["kind"],
                "path": file["path"],
                "start_line": u["start"],
                "end_line": u["end"],
                "signature": sig,
            }
        )
        for ch in u.get("children") or []:
            add_unit(ch, f"{qualname}.")

    for u in ts_units:
        add_unit(u)
    return symbols


def extract_file_symbols(file: dict) -> list[dict]:
    """Extract symbol definitions for Python (AST) and other supported languages (Tree-sitter/regex)."""
    if file["ext"] == ".py":
        return _extract_python_symbols(file)
    if file["type"] == "code":
        ts_syms = _extract_ts_symbols(file)
        if ts_syms is not None:
            return ts_syms
        return _extract_regex_symbols(file)
    return []


def find_symbols(
    repo_path: Path,
    query: str = "",
    path_filter: str = "",
    exact: bool = False,
    max_results: int = 40,
) -> tuple[list[dict], int, bool]:
    """Find class/function/method definitions matching `query`.

    Returns (matches, total_matches, truncated).
    """
    q = query.strip().lower()
    matches: list[dict] = []
    total = 0

    for f in load_repo_files(repo_path):
        if f["type"] != "code" or not _matches_path(f["path"], path_filter):
            continue
        for sym in extract_file_symbols(f):
            if q:
                name_l = sym["name"].lower()
                qual_l = sym["qualname"].lower()
                ok = (name_l == q or qual_l == q) if exact else (q in qual_l)
                if not ok:
                    continue
            total += 1
            matches.append(sym)

    # Sort exact name matches first, then shorter names, then path/line
    if q:
        matches.sort(
            key=lambda s: (
                0 if s["name"].lower() == q or s["qualname"].lower() == q else 1,
                len(s["qualname"]),
                s["path"],
                s["start_line"],
            )
        )
    else:
        matches.sort(key=lambda s: (s["path"], s["start_line"]))

    return matches[:max_results], total, total > max_results


def list_files(
    repo_path: Path, path_filter: str = "", max_results: int = 60
) -> tuple[list[dict], int, bool]:
    """List indexed code/doc files in the repo, optionally filtered by path substring."""
    files = [
        {
            "path": f["path"],
            "type": f["type"],
            "ext": f["ext"],
            "num_lines": f["num_lines"],
        }
        for f in load_repo_files(repo_path)
        if _matches_path(f["path"], path_filter)
    ]
    files.sort(key=lambda f: f["path"])
    total = len(files)
    return files[:max_results], total, total > max_results
