from functools import lru_cache
from pathlib import Path

from tree_sitter import Parser
import tree_sitter_language_pack as tslp
from tree_sitter_language_pack import PackConfig

from hua import config

EXT_TO_LANG: dict[str, str] = {
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".kt": "kotlin",
    ".swift": "swift",
}

_WRAPPER_TYPES = {
    "export_statement",
    "type_declaration",
    "namespace_definition",
    "namespace_declaration",
    "module",
    "declaration_list",
    "body_statement",
}

_CONTAINER_TYPES = {
    "class_declaration": "class",
    "class_specifier": "class",
    "class": "class",
    "interface_declaration": "interface",
    "protocol_declaration": "protocol",
    "struct_item": "struct",
    "struct_specifier": "struct",
    "enum_item": "enum",
    "enum_declaration": "enum",
    "enum_specifier": "enum",
    "trait_item": "trait",
    "impl_item": "impl",
    "type_alias_declaration": "type",
    "type_spec": "type",
}

_FUNC_TYPES = {
    "function_declaration": "function",
    "function_definition": "function",
    "function_item": "fn",
    "method_declaration": "method",
    "method_definition": "method",
    "method_signature": "method",
    "method": "method",
    "constructor_declaration": "constructor",
    "protocol_function_declaration": "method",
    "function_signature_item": "fn",
}

_BODY_TYPES = {
    "class_body",
    "interface_body",
    "declaration_list",
    "field_declaration_list",
    "enum_variant_list",
    "body_statement",
    "protocol_body",
    "struct_type",
    "interface_type",
}

_IMPORT_TYPES = {
    "import_statement",
    "import_declaration",
    "use_declaration",
    "preproc_include",
    "using_directive",
    "namespace_use_declaration",
    "import_header",
}

_COMMENT_PREFIXES = ("//", "#", "///", "/**", "/*", "*", "@")
_configured_cache: str | None = None


def _ensure_cache_configured():
    global _configured_cache
    cache = str((Path(config.CHROMA_DIR) / "tree_sitter").resolve())
    if _configured_cache != cache:
        tslp.configure(PackConfig(cache_dir=cache))
        _configured_cache = cache


@lru_cache(maxsize=32)
def _load_language(lang: str):
    _ensure_cache_configured()
    try:
        return tslp.get_language_cache_only(lang)
    except Exception:
        try:
            return tslp.get_language(lang)
        except Exception:
            return None


def get_ts_parser(ext: str) -> Parser | None:
    """Return a configured Tree-sitter Parser for `ext`, or None if unavailable."""
    lang_name = EXT_TO_LANG.get(ext.lower())
    if not lang_name:
        return None
    language = _load_language(lang_name)
    if language is None:
        return None
    return Parser(language)


def language_name(ext: str) -> str:
    return EXT_TO_LANG.get(ext.lower(), ext.lstrip("."))


def _node_text(node) -> str:
    return node.text.decode("utf-8", errors="replace").strip() if node and node.text else ""


def _extract_declarator_name(node) -> str:
    if node is None:
        return ""
    if node.type in {"identifier", "field_identifier", "type_identifier", "simple_identifier"}:
        return _node_text(node)
    if node.type == "qualified_identifier":
        return _node_text(node)
    inner = node.child_by_field_name("declarator")
    if inner is not None:
        return _extract_declarator_name(inner)
    for ch in node.children:
        if ch.type in {"identifier", "field_identifier", "qualified_identifier"}:
            return _node_text(ch)
    return ""


def _extract_name(node) -> str:
    if node.type == "impl_item":
        t_node = node.child_by_field_name("type")
        trait_node = node.child_by_field_name("trait")
        if trait_node and t_node:
            return f"{_node_text(trait_node)} for {_node_text(t_node)}"
        if t_node:
            return _node_text(t_node)
        types = [_node_text(ch) for ch in node.children if ch.type == "type_identifier"]
        return " for ".join(types[:2]) if types else "impl"

    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return _node_text(name_node)

    decl = node.child_by_field_name("declarator")
    if decl is not None:
        name = _extract_declarator_name(decl)
        if name:
            return name

    # Fallback (e.g. Kotlin class_declaration / function_declaration)
    for ch in node.children:
        if ch.type in {"type_identifier", "simple_identifier", "identifier"}:
            return _node_text(ch)
    return ""


def _arrow_decl_name(node) -> str:
    """Return name if `node` is a JS/TS `const foo = (...) => ...` lexical/variable declaration."""
    if node.type not in {"lexical_declaration", "variable_declaration"}:
        return ""
    for ch in node.children:
        if ch.type == "variable_declarator":
            val = ch.child_by_field_name("value")
            if val and val.type in {"arrow_function", "function_expression", "function"}:
                n = ch.child_by_field_name("name")
                if n:
                    return _node_text(n)
    return ""


def _leading_start(start_line: int, lines: list[str]) -> int:
    """Include consecutive leading comment/annotation lines directly above a definition."""
    cur = start_line
    while cur > 1:
        prev = lines[cur - 2].strip()
        if not prev:
            break
        if prev.startswith(_COMMENT_PREFIXES) or prev.endswith("*/"):
            cur -= 1
        else:
            break
    return cur


def _container_body(node):
    for ch in node.children:
        if ch.type in _BODY_TYPES:
            return ch
    # Go `type_spec` wraps `struct_type` / `interface_type` in its type field
    t_node = node.child_by_field_name("type")
    if t_node and t_node.type in _BODY_TYPES:
        return t_node
    return None


def _collect_from_children(children: list, lines: list[str], outer_start: int | None = None) -> list[dict]:
    units: list[dict] = []

    for node in children:
        if not node.is_named:
            continue
        node_start = outer_start if outer_start is not None else (node.start_point.row + 1)
        node_end = node.end_point.row + 1

        if node.type in _CONTAINER_TYPES:
            kind = _CONTAINER_TYPES[node.type]
            if node.type == "type_spec":
                t_node = node.child_by_field_name("type")
                if t_node and t_node.type == "struct_type":
                    kind = "struct"
                elif t_node and t_node.type == "interface_type":
                    kind = "interface"
            name = _extract_name(node)
            if name:
                start = _leading_start(node_start, lines)
                body = _container_body(node)
                nested = _collect_from_children(body.children, lines) if body else []
                units.append(
                    {
                        "name": name,
                        "kind": kind,
                        "start": start,
                        "end": node_end,
                        "def_line": node.start_point.row + 1,
                        "is_container": True,
                        "children": nested,
                    }
                )
            continue

        if node.type in _FUNC_TYPES:
            name = _extract_name(node)
            if name:
                start = _leading_start(node_start, lines)
                units.append(
                    {
                        "name": name,
                        "kind": _FUNC_TYPES[node.type],
                        "start": start,
                        "end": node_end,
                        "def_line": node.start_point.row + 1,
                        "is_container": False,
                        "children": [],
                    }
                )
            continue

        arrow_name = _arrow_decl_name(node)
        if arrow_name:
            start = _leading_start(node_start, lines)
            units.append(
                {
                    "name": arrow_name,
                    "kind": "function",
                    "start": start,
                    "end": node_end,
                    "def_line": node.start_point.row + 1,
                    "is_container": False,
                    "children": [],
                }
            )
            continue

        if node.type in _WRAPPER_TYPES:
            if node.type in {"namespace_definition", "namespace_declaration", "module"}:
                body = node.child_by_field_name("body") or _container_body(node)
                if body:
                    units.extend(_collect_from_children(body.children, lines))
                else:
                    units.extend(_collect_from_children(node.children, lines))
            else:
                units.extend(
                    _collect_from_children(node.children, lines, outer_start=node_start)
                )

    return units


def parse_ts_file(ext: str, content: str) -> tuple[list[dict], list[str]] | None:
    """Parse `content` with Tree-sitter. Returns (top_level_units, imports) or None."""
    parser = get_ts_parser(ext)
    if parser is None:
        return None

    lines = content.splitlines()
    if not lines:
        return [], []

    tree = parser.parse(content.encode("utf-8"))
    root = tree.root_node

    imports: list[str] = []
    for ch in root.children:
        if ch.type in _IMPORT_TYPES:
            txt = " ".join(_node_text(ch).split())
            if txt and txt not in imports:
                imports.append(txt[:100])

    units = _collect_from_children(root.children, lines)
    return units, imports[:20]
