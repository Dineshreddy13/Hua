import ast
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import PurePosixPath

from hua import config
from hua.chunker import _node_span
from hua.treesitter import language_name, parse_ts_file

README_NAMES = {"readme.md", "readme.rst", "readme.mdx"}
UNDERLINE_RE = re.compile(r"([=\-~^\"#*+])\1{2,}")
FUNC_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef)


# ---------- small helpers ----------
@lru_cache(maxsize=512)
def _parse(content: str):
    try:
        return ast.parse(content)
    except Exception:
        return None


@lru_cache(maxsize=512)
def _parse_ts(ext: str, content: str):
    return parse_ts_file(ext, content)


def _line_count(file: dict) -> int:
    return len(file["content"].splitlines())


def _first_line(text: str | None, limit: int = 110) -> str:
    if not text:
        return ""
    line = text.strip().splitlines()[0].strip()
    return line if len(line) <= limit else line[: limit - 3] + "..."


def _first_para(text: str | None, limit: int = 300) -> str:
    if not text:
        return ""
    para = " ".join(text.strip().split("\n\n")[0].split())
    return para if len(para) <= limit else para[: limit - 3] + "..."


def _doc_title(content: str) -> str:
    lines = content.splitlines()
    for i, line in enumerate(lines[:60]):
        s = line.strip()
        if s.startswith("#") and not s.startswith("#!"):
            return s.lstrip("# ").strip()[:80]
        if s and i + 1 < len(lines) and UNDERLINE_RE.fullmatch(lines[i + 1].strip()):
            return s[:80]
    return ""


def _describe_file(file: dict) -> str:
    """One-line description used in directory listings."""
    n = _line_count(file)
    if file["ext"] == ".py":
        tree = _parse(file["content"])
        span = f" [L1-{n}]"
        if tree is None:
            return f"python, {n} lines{span}"
        doc = _first_line(ast.get_docstring(tree))
        if doc:
            return f"python, {n} lines{span}: {doc}"
        names = [x.name for x in tree.body if isinstance(x, (ast.ClassDef, *FUNC_TYPES))]
        if names:
            more = "..." if len(names) > 5 else ""
            return f"python, {n} lines{span}: defines {', '.join(names[:5])}{more}"
        return f"python, {n} lines{span}"
    if file["type"] == "doc":
        title = _doc_title(file["content"])
        return f"docs, {n} lines" + (f": {title}" if title else "")
    lang = language_name(file["ext"])
    span = f" [L1-{n}]"
    parsed = _parse_ts(file["ext"], file["content"])
    if parsed is not None:
        ts_units, _ = parsed
        names = [u["name"] for u in ts_units]
        if names:
            more = "..." if len(names) > 5 else ""
            return f"{lang}, {n} lines{span}: defines {', '.join(names[:5])}{more}"
        return f"{lang}, {n} lines{span}"
    return f"{lang} source, {n} lines"


def _readme_summary(files: list[dict]) -> str:
    readme = next(
        (f for f in files if "/" not in f["path"] and f["path"].lower() in README_NAMES), None
    )
    if not readme:
        return ""
    for para in re.split(r"\n\s*\n", readme["content"]):
        text = " ".join(para.split())
        if len(text) >= 60 and not text.startswith(("#", "[", "!", "<", "..", "=", "-", "*", "|", "`")):
            return text[:500]
    return ""


def _overview_chunk(cid: str, path: str, start: int, end: int, heading: str, text: str) -> dict:
    return {
        "id": cid,
        "path": path,
        "start_line": start,
        "end_line": end,
        "type": "overview",
        "heading": heading,
        "text": text,
    }


# ---------- repo-level chunk: README summary + directory tree ----------
def _repo_chunk(repo_name: str, files: list[dict]) -> dict:
    children: dict[str, set] = defaultdict(set)
    recursive: Counter = Counter()
    root_files = []

    for f in files:
        p = PurePosixPath(f["path"])
        if p.parent.as_posix() == ".":
            root_files.append(p.name)
        node = p.parent
        while node.as_posix() != ".":
            children[node.parent.as_posix()].add(node.name)
            recursive[node.as_posix()] += 1
            node = node.parent

    def render(depth_limit: int) -> list[str]:
        lines = [f"{repo_name}/"]

        def walk(d: str, prefix: str, depth: int):
            kids = sorted(children.get(d, []))
            for i, name in enumerate(kids):
                last = i == len(kids) - 1
                child = name if d == "." else f"{d}/{name}"
                branch = "`-- " if last else "|-- "
                lines.append(f"{prefix}{branch}{name}/  ({recursive[child]} files)")
                if depth < depth_limit:
                    walk(child, prefix + ("    " if last else "|   "), depth + 1)

        walk(".", "", 1)
        return lines

    tree_lines: list[str] = []
    for depth in range(config.TREE_DEPTH, 0, -1):
        tree_lines = render(depth)
        if len(tree_lines) <= config.MAX_TREE_LINES:
            break

    exts = Counter(f["ext"] for f in files)
    parts = [f"Repository overview: {repo_name}"]
    summary = _readme_summary(files)
    if summary:
        parts.append(f"About: {summary}")
    parts.append(
        "File types: " + ", ".join(f"{e} ({n} files)" for e, n in exts.most_common(6))
    )
    parts.append("Directory tree (counts include sub-folders; only code and docs are indexed):")
    parts.extend(tree_lines)
    if root_files:
        parts.append("Top-level files: " + ", ".join(sorted(root_files)[:15]))

    return _overview_chunk("overview:repo", "./", 1, 1, "repository structure", "\n".join(parts))


# ---------- directory chunks ----------
def _directory_chunks(files: list[dict]) -> list[dict]:
    by_dir: dict[str, list[dict]] = defaultdict(list)
    subdirs: dict[str, set] = defaultdict(set)

    for f in files:
        p = PurePosixPath(f["path"])
        by_dir[p.parent.as_posix()].append(f)
        node = p.parent
        while node.as_posix() != ".":
            subdirs[node.parent.as_posix()].add(node.name)
            node = node.parent

    chunks = []
    n = config.MAX_DIR_ENTRIES
    for d in sorted(set(by_dir) | set(subdirs)):
        label = "./" if d == "." else d + "/"
        dir_files = sorted(by_dir.get(d, []), key=lambda f: f["path"])
        subs = sorted(subdirs.get(d, []))
        batches = [dir_files[i : i + n] for i in range(0, len(dir_files), n)] or [[]]

        for part_no, batch in enumerate(batches, 1):
            offset = (part_no - 1) * n
            lines = [f"Directory: {label}"]
            if subs:
                lines.append("Subdirectories: " + ", ".join(s + "/" for s in subs))
            if batch:
                lines.append(
                    f"Files ({len(dir_files)} total, showing {offset + 1}-{offset + len(batch)}):"
                )
                for f in batch:
                    lines.append(f"- {PurePosixPath(f['path']).name}: {_describe_file(f)}")
            chunks.append(
                _overview_chunk(
                    f"overview:dir:{label}:{part_no}", label, 1, 1,
                    f"directory {label}", "\n".join(lines),
                )
            )
    return chunks


# ---------- per-file outline (Python) ----------
def _python_outline(file: dict):
    tree = _parse(file["content"])
    if tree is None:
        return None
    lines = file["content"].splitlines()
    purpose = _first_para(ast.get_docstring(tree))

    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level > 0:
            mod = "." * node.level + (node.module or "")
            names = [a.name for a in node.names]
            entry = f"{mod}({', '.join(names[:4])}{', ...' if len(names) > 4 else ''})"
            if entry not in imports:
                imports.append(entry)

    symbols: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            s, e = _node_span(node, lines)
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            doc = _first_line(ast.get_docstring(node), 90)
            symbols.append(
                f"- class {node.name}{f'({bases})' if bases else ''} [L{s}-{e}]"
                + (f": {doc}" if doc else "")
            )
            methods = [m for m in node.body if isinstance(m, FUNC_TYPES)]
            public = [m for m in methods if not m.name.startswith("_") or m.name == "__init__"]
            shown = public[: config.MAX_METHODS_PER_CLASS]
            for m in shown:
                ms, me = _node_span(m, lines)
                mdoc = _first_line(ast.get_docstring(m), 80)
                symbols.append(
                    f"    - {node.name}.{m.name} [L{ms}-{me}]" + (f": {mdoc}" if mdoc else "")
                )
            hidden = len(methods) - len(shown)
            if hidden > 0:
                symbols.append(f"    - (+{hidden} more methods)")
        elif isinstance(node, FUNC_TYPES):
            s, e = _node_span(node, lines)
            doc = _first_line(ast.get_docstring(node), 90)
            symbols.append(f"- def {node.name} [L{s}-{e}]" + (f": {doc}" if doc else ""))

    if len(symbols) > config.MAX_SUMMARY_SYMBOLS:
        extra = len(symbols) - config.MAX_SUMMARY_SYMBOLS
        symbols = symbols[: config.MAX_SUMMARY_SYMBOLS] + [f"- (+{extra} more entries)"]

    return purpose, imports[:20], symbols


def _resolve_import_target(
    src_path: str,
    node: ast.ImportFrom,
    py_paths: set[str],
    mod_to_path: dict[str, str],
) -> list[str]:
    """Resolve an ImportFrom node to repo file paths when possible."""
    resolved: list[str] = []
    if node.level > 0:
        base = PurePosixPath(src_path).parent
        for _ in range(node.level - 1):
            if base.as_posix() == ".":
                return []
            base = base.parent

        def _check(parts: list[str]) -> str | None:
            if not parts:
                return None
            rel = PurePosixPath(*parts)
            cand_py = (base / rel).with_suffix(".py").as_posix()
            if cand_py in py_paths:
                return cand_py
            cand_pkg = (base / rel / "__init__.py").as_posix()
            if cand_pkg in py_paths:
                return cand_pkg
            return None

        if node.module:
            hit = _check(node.module.split("."))
            if hit:
                resolved.append(hit)
        else:
            for alias in node.names:
                hit = _check([alias.name])
                if hit:
                    resolved.append(hit)
    elif node.module and node.module in mod_to_path:
        resolved.append(mod_to_path[node.module])
    return resolved


def _base_name(expr: ast.expr) -> str:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    if isinstance(expr, ast.Subscript):
        return _base_name(expr.value)
    return ""


def _build_repo_graph(files: list[dict]) -> dict:
    """Build cross-file Python import, base-class, and subclass relationships."""
    py_files = [
        f
        for f in files
        if f["ext"] == ".py"
        and not (set(PurePosixPath(f["path"]).parts[:-1]) & config.SUMMARY_SKIP_PARTS)
    ]
    py_paths = {f["path"] for f in py_files}

    mod_to_path: dict[str, str] = {}
    for p in py_paths:
        pp = PurePosixPath(p)
        stem_parts = list(pp.with_suffix("").parts)
        if stem_parts and stem_parts[-1] == "__init__":
            stem_parts = stem_parts[:-1]
        for start in range(len(stem_parts)):
            mod = ".".join(stem_parts[start:])
            if mod and mod not in mod_to_path:
                mod_to_path[mod] = p

    class_defs: dict[str, list[str]] = defaultdict(list)
    file_imports: dict[str, set[str]] = defaultdict(set)
    imported_by: dict[str, set[str]] = defaultdict(set)
    file_classes: dict[str, list[ast.ClassDef]] = {}

    for f in py_files:
        tree = _parse(f["content"])
        if tree is None:
            continue
        src = f["path"]
        file_classes[src] = [n for n in tree.body if isinstance(n, ast.ClassDef)]
        for cls in file_classes[src]:
            if src not in class_defs[cls.name]:
                class_defs[cls.name].append(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for tgt in _resolve_import_target(src, node, py_paths, mod_to_path):
                    if tgt != src:
                        file_imports[src].add(tgt)
                        imported_by[tgt].add(src)

    base_links: dict[str, list[str]] = defaultdict(list)
    subclass_links: dict[str, list[str]] = defaultdict(list)

    for src, classes in file_classes.items():
        imports_of_src = file_imports.get(src, set())
        for cls in classes:
            for base_expr in cls.bases:
                bname = _base_name(base_expr)
                if not bname or bname not in class_defs:
                    continue
                candidates = class_defs[bname]
                preferred = [p for p in candidates if p in imports_of_src]
                targets = preferred or (candidates if len(candidates) == 1 else [])
                for tgt in targets:
                    if tgt == src:
                        continue
                    entry_base = f"{bname} in {tgt}"
                    if entry_base not in base_links[src]:
                        base_links[src].append(entry_base)
                    entry_sub = f"{cls.name} in {src}"
                    if entry_sub not in subclass_links[tgt]:
                        subclass_links[tgt].append(entry_sub)

    return {
        "imported_by": {k: sorted(v) for k, v in imported_by.items()},
        "base_links": dict(base_links),
        "subclass_links": dict(subclass_links),
    }


def _treesitter_outline(file: dict):
    parsed = _parse_ts(file["ext"], file["content"])
    if parsed is None:
        return None
    ts_units, imports = parsed
    symbols: list[str] = []

    for u in ts_units:
        symbols.append(f"- {u['kind']} {u['name']} [L{u['start']}-{u['end']}]")
        children = u.get("children") or []
        shown = children[: config.MAX_METHODS_PER_CLASS]
        for ch in shown:
            symbols.append(f"    - {u['name']}.{ch['name']} [L{ch['start']}-{ch['end']}]")
        hidden = len(children) - len(shown)
        if hidden > 0:
            symbols.append(f"    - (+{hidden} more members)")

    if len(symbols) > config.MAX_SUMMARY_SYMBOLS:
        extra = len(symbols) - config.MAX_SUMMARY_SYMBOLS
        symbols = symbols[: config.MAX_SUMMARY_SYMBOLS] + [f"- (+{extra} more entries)"]

    return "", imports, symbols


def _file_chunk(file: dict, graph: dict | None = None) -> dict | None:
    is_py = file["ext"] == ".py"
    outline = _python_outline(file) if is_py else _treesitter_outline(file)
    if outline is None:
        return None
    purpose, imports, symbols = outline
    if not (symbols or purpose or imports):
        return None

    n = _line_count(file)
    lang = "python" if is_py else language_name(file["ext"])
    parts = [f"File overview: {file['path']} ({n} lines, {lang})"]
    if purpose:
        parts.append(f"Purpose: {purpose}")
    if imports:
        label = "Imports from the same package" if is_py else "Imports"
        parts.append(f"{label}: " + ", ".join(imports))
    if graph and is_py:
        bases = graph["base_links"].get(file["path"], [])
        if bases:
            parts.append("Base classes defined in repo: " + ", ".join(bases[:8]))
        subs = graph["subclass_links"].get(file["path"], [])
        if subs:
            parts.append("Subclasses in repo: " + ", ".join(subs[:8]))
        importers = graph["imported_by"].get(file["path"], [])
        if importers:
            more = f" (+{len(importers) - 8} more)" if len(importers) > 8 else ""
            parts.append("Imported by: " + ", ".join(importers[:8]) + more)
    if symbols:
        parts.append("Contents (line ranges as [Lstart-end]):")
        parts.extend(symbols)

    return _overview_chunk(
        f"overview:file:{file['path']}", file["path"], 1, n, "file overview", "\n".join(parts)
    )


# ---------- entry point ----------
def build_overview(repo_name: str, files: list[dict]) -> list[dict]:
    chunks = [_repo_chunk(repo_name, files)]
    chunks.extend(_directory_chunks(files))
    graph = _build_repo_graph(files)

    for f in files:
        if f["type"] != "code" or f["num_lines"] < config.MIN_SUMMARY_LINES:
            continue
        if set(PurePosixPath(f["path"]).parts[:-1]) & config.SUMMARY_SKIP_PARTS:
            continue
        chunk = _file_chunk(f, graph=graph)
        if chunk:
            chunks.append(chunk)
    return chunks