from pathlib import Path, PurePosixPath

from hua import config
from hua.intent import is_architectural, is_explanatory, is_test_query, mentioned_files
from hua.keyword import KeywordIndex
from hua.multihop import plan_hops, resolve_hops
from hua.reranker import make_reranker
from hua.rewriter import rewrite_query
from hua.vectorstore import embed_query

_TEST_DIR_PARTS = {"tests", "test", "testing"}


def _is_test_path(path: str) -> bool:
    parts = PurePosixPath(path).parts
    if set(parts[:-1]) & _TEST_DIR_PARTS:
        return True
    name = parts[-1].lower() if parts else ""
    return (
        name.startswith("test_")
        or name.endswith("_test.py")
        or ".test." in name
        or ".spec." in name
    )


def _overlap_ratio(a: dict, b: dict) -> float:
    """Fraction of the smaller chunk covered by the overlap with the other chunk."""
    if a.get("type") == "overview" or b.get("type") == "overview":
        return 0.0  # an outline spans the whole file, so it is never a duplicate of a code chunk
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


_UNSET = object()


class Retriever:
    """Overview routing + query rewriting + vector search + BM25 (RRF) + reranking."""

    def __init__(
        self,
        collection,
        repo_name: str = "this",
        repo_path: Path | None = None,
        reranker=_UNSET,
    ):
        self.collection = collection
        self.repo_name = repo_name
        self.repo_path = repo_path
        self.keyword = KeywordIndex(collection)
        self.hybrid = config.HYBRID
        self.rewrite = config.REWRITE
        self.overview = config.OVERVIEW
        self.multihop = config.MULTIHOP
        self.reranker = make_reranker() if reranker is _UNSET else reranker
        self.rerank = self.reranker is not None
        self.last_rewrite: dict | None = None
        self.last_intent = "code"
        self.last_stats: dict[str, int] = {}
        self.last_hops: list[str] = []

    def _vector_search(self, query: str, kind: str = "code") -> list[dict]:
        total = self.collection.count()
        if total == 0:
            return []
        if kind == "overview":
            where = {"type": "overview"}
        elif kind == "file_overview":
            where = {"$and": [{"type": "overview"}, {"heading": "file overview"}]}
        else:
            where = {"type": {"$ne": "overview"}}
        res = self.collection.query(
            query_embeddings=[embed_query(query)],
            n_results=min(config.CANDIDATES, total),
            where=where,
        )
        results = []
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            if dist <= config.MAX_DISTANCE:
                results.append({"id": cid, **meta, "text": doc, "distance": dist})
        return results

    def _rerank(
        self, query: str, candidates: list[dict], downweight_tests: bool = False
    ) -> list[dict]:
        if not candidates:
            return []
        pool = candidates[: config.RERANK_POOL]
        scores = self.reranker.score(query, pool)
        min_score = getattr(self.reranker, "min_score", None)

        rescored = []
        for c, s in zip(pool, scores):
            if min_score is not None and s < min_score:
                continue
            rescored.append({**c, "rerank": s})

        if not rescored:
            return []

        rescored.sort(
            key=lambda c: c["rerank"]
            - (config.TEST_RERANK_PENALTY if downweight_tests and _is_test_path(c["path"]) else 0.0),
            reverse=True,
        )
        return rescored + candidates[config.RERANK_POOL :]

    def retrieve(self, query: str, k: int | None = None) -> list[dict]:
        plan = rewrite_query(query, self.repo_name) if self.rewrite else None
        self.last_rewrite = plan

        architectural = self.overview and is_architectural(query)
        explanatory = is_explanatory(query)
        files_mentioned = mentioned_files(query)
        file_overview_mode = self.overview and not architectural and (explanatory or bool(files_mentioned))
        self.last_intent = "architecture" if architectural else ("explain" if explanatory else "code")
        if k is None:
            k = config.EXPLAIN_TOP_K if (architectural or explanatory) else config.TOP_K

        ranked_lists: list[tuple[list[dict], float]] = []
        stats = {
            "vector": 0,
            "vector_rewrite": 0,
            "vector_overview": 0,
            "bm25": 0,
            "bm25_rewrite": 0,
            "bm25_overview": 0,
            "fused": 0,
            "reranked": 0,
            "selected": 0,
        }

        vector_original = self._vector_search(query)
        stats["vector"] = len(vector_original)
        ranked_lists.append((vector_original, config.VECTOR_WEIGHT))

        if plan:
            vector_rewritten = self._vector_search(plan["text"])
            stats["vector_rewrite"] = len(vector_rewritten)
            ranked_lists.append((vector_rewritten, config.VECTOR_WEIGHT * config.REWRITE_WEIGHT))

        if architectural:
            overview_vector = self._vector_search(query, "overview")
            stats["vector_overview"] = len(overview_vector)
            ranked_lists.append((overview_vector, config.VECTOR_WEIGHT * config.OVERVIEW_WEIGHT))
        elif file_overview_mode:
            file_ov_vector = self._vector_search(query, "file_overview")
            stats["vector_overview"] = len(file_ov_vector)
            ranked_lists.append((file_ov_vector, config.VECTOR_WEIGHT * config.FILE_OVERVIEW_WEIGHT))

        if self.hybrid:
            bm25_orig = self.keyword.search(query, config.CANDIDATES)
            stats["bm25"] = len(bm25_orig)
            ranked_lists.append((bm25_orig, config.KEYWORD_WEIGHT))
            if files_mentioned:
                bm25_file = self.keyword.search(
                    query, config.CANDIDATES, kind="code", path_filters=files_mentioned
                )
                if bm25_file:
                    stats["bm25"] += len(bm25_file)
                    ranked_lists.append(
                        (bm25_file, config.KEYWORD_WEIGHT * config.FILE_OVERVIEW_WEIGHT)
                    )
            if plan:
                bm25_rew = self.keyword.search(plan["text"], config.CANDIDATES)
                stats["bm25_rewrite"] = len(bm25_rew)
                ranked_lists.append((bm25_rew, config.KEYWORD_WEIGHT * config.REWRITE_WEIGHT))
            if architectural:
                bm25_ov = self.keyword.search(query, config.CANDIDATES, kind="overview")
                stats["bm25_overview"] = len(bm25_ov)
                ranked_lists.append((bm25_ov, config.KEYWORD_WEIGHT * config.OVERVIEW_WEIGHT))
            elif file_overview_mode:
                bm25_fov = self.keyword.search(query, config.CANDIDATES, kind="file_overview")
                if files_mentioned:
                    direct_fov = self.keyword.find_file_overviews(files_mentioned, query)
                    if direct_fov:
                        stats["bm25_overview"] += len(direct_fov)
                        ranked_lists.append(
                            (direct_fov, config.KEYWORD_WEIGHT * config.FILE_OVERVIEW_WEIGHT * 2.0)
                        )
                stats["bm25_overview"] += len(bm25_fov)
                ranked_lists.append((bm25_fov, config.KEYWORD_WEIGHT * config.FILE_OVERVIEW_WEIGHT))

        if not any(hits for hits, _ in ranked_lists):
            self.last_stats = stats
            return []  # nothing matched semantically or by keyword: treat as off-topic

        downweight_tests = not is_test_query(query)
        ranked = self._fuse(ranked_lists, downweight_tests=downweight_tests)
        stats["fused"] = len(ranked)

        if self.rerank and self.reranker is not None:
            ranked = self._rerank(
                query, ranked, downweight_tests=downweight_tests
            )  # always score against the ORIGINAL question
            stats["reranked"] = min(len(ranked), config.RERANK_POOL)

        selected = self._select(
            ranked,
            k,
            reserve_overview=architectural,
            reserve_file_overview=file_overview_mode,
        )
        self.last_hops = []
        stats["hop_chunks"] = 0

        if self.multihop and selected:
            actions = plan_hops(query, selected, self.repo_name)
            if actions:
                hop_chunks, hop_labels = resolve_hops(
                    actions,
                    selected,
                    self.repo_path,
                    self.keyword.records,
                    downweight_tests=downweight_tests,
                )
                if hop_chunks:
                    if self.rerank and self.reranker is not None:
                        hop_scores = self.reranker.score(query, hop_chunks)
                        min_score = getattr(self.reranker, "min_score", None)
                        hop_chunks = [
                            {**c, "rerank": s}
                            for c, s in zip(hop_chunks, hop_scores)
                            if min_score is None or s >= min_score
                        ]
                        hop_chunks.sort(key=lambda c: c["rerank"], reverse=True)
                    hop_chunks = hop_chunks[: config.MULTIHOP_CHUNKS]
                    if hop_chunks:
                        selected.extend(hop_chunks)
                        self.last_hops = hop_labels
                        stats["hop_chunks"] = len(hop_chunks)

        stats["selected"] = len(selected)
        self.last_stats = stats
        return selected

    @staticmethod
    def _select(
        ranked: list[dict],
        k: int,
        reserve_overview: bool,
        reserve_file_overview: bool = False,
    ) -> list[dict]:
        selected: list[dict] = []

        def add(c: dict) -> bool:
            if any(c["id"] == s["id"] for s in selected):
                return False
            if any(_overlap_ratio(c, s) > 0.5 for s in selected):
                return False
            selected.append(c)
            return True

        if reserve_overview:
            taken = 0
            for c in ranked:
                if c.get("type") == "overview" and add(c):
                    taken += 1
                    if taken == config.OVERVIEW_SLOTS:
                        break
        elif reserve_file_overview:
            taken = 0
            for c in ranked:
                if (
                    c.get("type") == "overview"
                    and c.get("heading") == "file overview"
                    and add(c)
                ):
                    taken += 1
                    if taken == config.FILE_OVERVIEW_SLOTS:
                        break

        for c in ranked:
            if len(selected) >= k:
                break
            if reserve_file_overview and c.get("type") == "overview":
                continue
            add(c)
        return selected

    @staticmethod
    def _fuse(
        ranked_lists: list[tuple[list[dict], float]], downweight_tests: bool = False
    ) -> list[dict]:
        scores: dict[str, float] = {}
        records: dict[str, dict] = {}

        for hits, weight in ranked_lists:
            for rank, hit in enumerate(hits):
                cid = hit["id"]
                scores[cid] = scores.get(cid, 0.0) + weight / (config.RRF_K + rank + 1)
                if cid not in records or (
                    records[cid].get("distance") is None and hit.get("distance") is not None
                ):
                    records[cid] = hit

        if downweight_tests:
            for cid, rec in records.items():
                if _is_test_path(rec["path"]):
                    scores[cid] *= config.TEST_WEIGHT

        order = sorted(scores, key=scores.get, reverse=True)
        return [{**records[cid], "score": scores[cid]} for cid in order]