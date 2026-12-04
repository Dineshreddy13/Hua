import re
import ast
from hua import config
from hua.treesitter import parse_ts_file

HEADING_RE = re.compile(r"^#{1,6}\s+\S")


def make_chunk(file: dict, start_line: int, end_line: int, text: str, heading: str = "") -> dict:
    """start_line and end_line are 1-based and inclusive."""
    return {
        "id": f"{file['path']}:{start_line}-{end_line}",
        "path": file["path"],
        "start_line": start_line,
        "end_line": end_line,
        "type": file["type"],
        "heading": heading,
        "text": text,
    }


def window_chunks(file, lines, base, size, overlap, heading="") -> list[dict]:
    """Split `lines` into overlapping windows. `base` = 0-based offset of lines[0] in the file."""
    chunks = []
    n = len(lines)
    start = 0

    while start < n:
        end = min(start + size, n)

        # prefer ending the chunk at a blank line (look back up to 15 lines)
        if end < n:
            lower = max(start + size - 15, start + 1)
            for i in range(end, lower, -1):
                if lines[i - 1].strip() == "":
                    end = i
                    break

        text = "\n".join(lines[start:end])
        if len(text.strip()) >= config.MIN_CHUNK_CHARS:
            chunks.append(make_chunk(file, base + start + 1, base + end, text, heading))

        if end >= n:
            break
        start = max(end - overlap, start + 1)

    return chunks

# ---------- Python: AST-based chunking ----------
DEF_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _unit(start: int, end: int, symbol: str = "", node=None) -> dict:
    return {"start": start, "end": end, "symbols": [symbol] if symbol else [], "node": node}


def _node_span(node, lines: list[str]) -> tuple[int, int]:
    """1-based span of a def/class, including decorators and comments directly above it."""
    start = node.lineno
    decorators = getattr(node, "decorator_list", [])
    if decorators:
        start = min(start, min(d.lineno for d in decorators))
    while start > 1 and lines[start - 2].lstrip().startswith("#"):
        start -= 1
    return start, node.end_lineno


def _body_spans(body: list, lines: list[str], prefix: str = "") -> list[tuple]:
    spans = []
    for node in body:
        if isinstance(node, DEF_TYPES):
            s, e = _node_span(node, lines)
            spans.append((s, e, prefix + node.name, node))
    return spans


def _cover(lo: int, hi: int, spans: list[tuple], gap_symbol: str = "") -> list[dict]:
    """Turn spans into contiguous units covering lines lo..hi (gaps become their own units)."""
    units, cur = [], lo
    for s, e, symbol, node in spans:
        s = max(s, cur)
        if s > cur:
            units.append(_unit(cur, s - 1, gap_symbol))
        units.append(_unit(s, e, symbol, node))
        cur = e + 1
    if cur <= hi:
        units.append(_unit(cur, hi, gap_symbol))
    return units


def _expand(unit: dict, lines: list[str]) -> list[dict]:
    """Split an oversized class into header + methods. Other oversized units are windowed later."""
    size = unit["end"] - unit["start"] + 1
    node = unit["node"]
    if size <= config.MAX_UNIT_LINES or not isinstance(node, ast.ClassDef):
        return [unit]

    class_name = unit["symbols"][0]
    spans = _body_spans(node.body, lines, class_name + ".")
    if not spans:
        return [unit]

    out = []
    for sub in _cover(unit["start"], unit["end"], spans, class_name):
        out.extend(_expand(sub, lines))
    return out


def _pack(units: list[dict]) -> list[dict]:
    """Merge tiny units into the following unit so chunks aren't too small to embed well."""
    packed: list[dict] = []
    for u in units:
        if packed:
            p = packed[-1]
            p_size = p["end"] - p["start"] + 1
            u_size = u["end"] - u["start"] + 1
            if p_size < config.MIN_UNIT_LINES and p_size + u_size <= config.CODE_CHUNK_LINES:
                p["end"] = u["end"]
                p["symbols"] = p["symbols"] + u["symbols"]
                p["node"] = None
                continue
        packed.append(dict(u))
    return packed


def _label(unit: dict) -> str:
    names = []
    for n in unit["symbols"]:
        if n not in names:
            names.append(n)
    if not names:
        return "module-level"
    label = ", ".join(names[:3])
    if len(names) > 3:
        label += f" (+{len(names) - 3} more)"
    return label


def _emit_packed_chunks(file: dict, lines: list[str], expanded: list[dict]) -> list[dict]:
    chunks = []
    for u in _pack(expanded):
        label = _label(u)
        size = u["end"] - u["start"] + 1

        if size > config.MAX_UNIT_LINES:
            chunks.extend(
                window_chunks(
                    file, lines[u["start"] - 1 : u["end"]], u["start"] - 1,
                    config.CODE_CHUNK_LINES, config.CODE_OVERLAP, label,
                )
            )
            continue

        text = "\n".join(lines[u["start"] - 1 : u["end"]])
        if len(text.strip()) >= config.MIN_CHUNK_CHARS:
            chunks.append(make_chunk(file, u["start"], u["end"], text, label))

    return chunks


def chunk_python(file: dict) -> list[dict] | None:
    """Return one chunk per logical unit, or None if the file can't be parsed."""
    try:
        tree = ast.parse(file["content"])
    except Exception:
        return None

    lines = file["content"].splitlines()
    if not lines:
        return []

    top_spans = _body_spans(tree.body, lines)
    units = _cover(1, len(lines), top_spans)

    expanded = []
    for u in units:
        expanded.extend(_expand(u, lines))

    return _emit_packed_chunks(file, lines, expanded)


def _expand_ts(unit: dict) -> list[dict]:
    """Split oversized Tree-sitter containers (classes/impls/interfaces) into header + methods."""
    size = unit["end"] - unit["start"] + 1
    ts_node = unit["node"]
    children = ts_node.get("children", []) if isinstance(ts_node, dict) else []
    if size <= config.MAX_UNIT_LINES or not children:
        return [unit]

    parent_name = unit["symbols"][0]
    spans = [(c["start"], c["end"], f"{parent_name}.{c['name']}", c) for c in children]
    out = []
    for sub in _cover(unit["start"], unit["end"], spans, parent_name):
        out.extend(_expand_ts(sub))
    return out


def chunk_treesitter(file: dict) -> list[dict] | None:
    """Return AST-based chunks via Tree-sitter for non-Python code, or None if unavailable."""
    parsed = parse_ts_file(file["ext"], file["content"])
    if parsed is None:
        return None

    ts_units, _ = parsed
    lines = file["content"].splitlines()
    if not lines:
        return []

    top_spans = [(u["start"], u["end"], u["name"], u) for u in ts_units]
    units = _cover(1, len(lines), top_spans)

    expanded = []
    for u in units:
        expanded.extend(_expand_ts(u))

    return _emit_packed_chunks(file, lines, expanded)


def chunk_code(file: dict) -> list[dict]:
    if file["ext"] == ".py":
        chunks = chunk_python(file)
        if chunks is not None:
            return chunks
    else:
        chunks = chunk_treesitter(file)
        if chunks is not None:
            return chunks
    lines = file["content"].splitlines()
    return window_chunks(file, lines, 0, config.CODE_CHUNK_LINES, config.CODE_OVERLAP)


def chunk_markdown(file: dict) -> list[dict]:
    lines = file["content"].splitlines()

    boundaries = []
    in_fence = False
    start = 0
    for i, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        if not in_fence and HEADING_RE.match(line) and i > start:
            boundaries.append((start, i))
            start = i
    boundaries.append((start, len(lines)))

    chunks = []
    for s, e in boundaries:
        section = lines[s:e]
        heading = section[0].lstrip("# ").strip() if section and HEADING_RE.match(section[0]) else ""
        chunks.extend(
            window_chunks(file, section, s, config.DOC_CHUNK_LINES, config.DOC_OVERLAP, heading)
        )
    return chunks


def chunk_file(file: dict) -> list[dict]:
    if file["ext"] in {".md", ".mdx"}:
        return chunk_markdown(file)
    if file["type"] == "doc":
        lines = file["content"].splitlines()
        return window_chunks(file, lines, 0, config.DOC_CHUNK_LINES, config.DOC_OVERLAP)
    return chunk_code(file)


def chunk_all(files: list[dict]) -> list[dict]:
    chunks = []
    for f in files:
        chunks.extend(chunk_file(f))
    return chunks


def verify_chunk(chunk: dict, files_by_path: dict) -> bool:
    """Re-read the cited lines from the original file and compare to the chunk text."""
    lines = files_by_path[chunk["path"]]["content"].splitlines()
    cited = "\n".join(lines[chunk["start_line"] - 1 : chunk["end_line"]])
    return cited == chunk["text"]