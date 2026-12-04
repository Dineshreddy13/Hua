import re

# matches: path/to/file.py:12-40  or  path/to/file.py:12
CITATION_RE = re.compile(r"([\w./\-]+\.\w+):(\d+)(?:\s*[-–]\s*(\d+))?")

LABEL_RE = re.compile(r"\[?\b(?:Snippet|Source)\s+(\d+)\b\]?", re.IGNORECASE)
RANGE_RE = re.compile(r"\[L(\d+)-(\d+)\]")
PATH_RANGE_RE = re.compile(r"`?([\w./\-]+\.\w+)`?\s*\[L(\d+)-(\d+)\]")

def normalize_ranges(answer: str) -> str:
    """Turn  `src/flask/app.py` [L1-1686]  into  `src/flask/app.py` [src/flask/app.py:1-1686]."""
    return PATH_RANGE_RE.sub(
        lambda m: f"`{m.group(1)}` [{m.group(1)}:{m.group(2)}-{m.group(3)}]", answer
    )

def _supports(chunk: dict, c: dict) -> bool:
    """Does this retrieved chunk back the citation?"""
    if chunk.get("type") == "overview":
        listed = [(int(a), int(b)) for a, b in RANGE_RE.findall(chunk["text"])]

        # file outline: same path, and the range must be one the outline lists
        if chunk["path"] == c["path"]:
            return (c["start"], c["end"]) == (chunk["start_line"], chunk["end_line"]) or (
                (c["start"], c["end"]) in listed
            )

        # directory listing: the cited file must be a direct child, and the range
        # must appear on that file's own line
        if chunk["path"].endswith("/"):
            prefix = "" if chunk["path"] == "./" else chunk["path"]
            name = c["path"][len(prefix):]
            if c["path"].startswith(prefix) and "/" not in name:
                for line in chunk["text"].splitlines():
                    if line.startswith(f"- {name}:"):
                        return (c["start"], c["end"]) in [
                            (int(a), int(b)) for a, b in RANGE_RE.findall(line)
                        ]
        return False

    if chunk["path"] != c["path"]:
        return False
    return chunk["start_line"] <= c["start"] and c["end"] <= chunk["end_line"]


def resolve_labels(answer: str, chunks: list[dict]) -> str:
    """Rewrite 'Snippet N' / 'Source N' references as real [path:start-end] citations."""

    def repl(m: re.Match) -> str:
        i = int(m.group(1))
        if 1 <= i <= len(chunks):
            c = chunks[i - 1]
            if c.get("type") == "overview" and c["path"].endswith("/"):
                return f"[{c['path']}]"  # repo/directory overviews have no line range to cite
            return f"[{c['path']}:{c['start_line']}-{c['end_line']}]"
        return m.group(0)

    return LABEL_RE.sub(repl, answer)

def extract_citations(answer: str) -> list[dict]:
    """Find unique path:line citations in the answer, in order of appearance."""
    seen = set()
    citations = []
    for m in CITATION_RE.finditer(answer):
        path = m.group(1)
        start = int(m.group(2))
        end = int(m.group(3)) if m.group(3) else start
        if end < start:
            start, end = end, start
        key = (path, start, end)
        if key in seen:
            continue
        seen.add(key)
        citations.append({"path": path, "start": start, "end": end})
    return citations


def verify_citations(answer: str, chunks: list[dict]) -> list[dict]:
    """Mark each citation valid only if the snippets the model actually saw support it."""
    return [
        {**c, "valid": any(_supports(ch, c) for ch in chunks)}
        for c in extract_citations(answer)
    ]