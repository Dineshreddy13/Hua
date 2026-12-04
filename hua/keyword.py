import re

from rank_bm25 import BM25Okapi

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
PART_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "do", "does", "did",
    "how", "what", "which", "who", "when", "where", "why", "in", "on", "of", "to",
    "for", "and", "or", "it", "its", "this", "that", "with", "as", "by", "at", "from",
    "i", "me", "my", "can", "you", "about", "there", "if", "not", "no",
}

QUERY_FILLER = {
    "explain", "describe", "summarize", "elaborate", "walk", "through", "tell", "show",
    "give", "work", "works", "working", "used", "using", "use", "class", "function",
    "method", "module", "file", "code", "please",
}


def tokenize(text: str) -> list[str]:
    """Code-aware tokenizer: splits snake_case and CamelCase but keeps the full identifier."""
    tokens = []
    for word in TOKEN_RE.findall(text):
        full = word.lower()
        parts = [p.lower() for p in PART_RE.findall(word.replace("_", " "))]
        tokens.extend(parts)
        if parts and (len(parts) > 1 or full != parts[0]):
            tokens.append(full)  # exact identifier like url_map or __init__
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


class KeywordIndex:
    """BM25 index built from the chunks already stored in ChromaDB."""

    def __init__(self, collection):
        data = collection.get(include=["documents", "metadatas"])
        self.ids: list[str] = data["ids"]
        self.records: dict[str, dict] = {}
        corpus = []

        for cid, doc, meta in zip(self.ids, data["documents"], data["metadatas"]):
            self.records[cid] = {"id": cid, **meta, "text": doc}
            corpus.append(tokenize(f"{meta['path']} {meta.get('heading', '')} {doc}"))

        self.bm25 = BM25Okapi(corpus) if corpus else None

    def search(
        self,
        query: str,
        n: int,
        kind: str = "code",
        path_filters: list[str] | None = None,
    ) -> list[dict]:
        """kind='code' excludes overviews, 'overview' returns all overviews, 'file_overview' returns file outlines."""
        raw_tokens = tokenize(query)
        tokens = [t for t in raw_tokens if t not in QUERY_FILLER] or raw_tokens
        if not self.bm25 or not tokens:
            return []

        targets = [fn.lstrip("./") for fn in path_filters] if path_filters else None
        scores = self.bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)

        results = []
        for i in order:
            if scores[i] <= 0:
                break
            rec = self.records[self.ids[i]]
            rec_type = rec.get("type")
            if kind == "code" and rec_type == "overview":
                continue
            if kind == "overview" and rec_type != "overview":
                continue
            if kind == "file_overview" and not (
                rec_type == "overview" and rec.get("heading") == "file overview"
            ):
                continue
            if targets is not None:
                path_l = rec["path"].lower()
                if not any(path_l == t or path_l.endswith("/" + t) for t in targets):
                    continue
            results.append({**rec, "distance": None, "bm25": float(scores[i])})
            if len(results) == n:
                break
        return results

    def find_file_overviews(self, filenames: list[str], query: str = "") -> list[dict]:
        """Return file-overview chunks matching any mentioned filename/path."""
        if not filenames:
            return []
        targets = [fn.lstrip("./") for fn in filenames]
        matches = []
        for cid in self.ids:
            rec = self.records[cid]
            if rec.get("type") != "overview" or rec.get("heading") != "file overview":
                continue
            path_l = rec["path"].lower()
            if any(path_l == t or path_l.endswith("/" + t) for t in targets):
                matches.append({**rec, "distance": None})
        # Prefer exact path matches and shallower paths (e.g. src/flask/app.py over nested ones)
        matches.sort(
            key=lambda r: (
                0 if r["path"].lower() in targets else 1,
                r["path"].count("/"),
                len(r["path"]),
            )
        )
        return matches