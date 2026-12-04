import re

import ollama

from hua import config


def rerank_text(chunk: dict) -> str:
    """Give the reranker the same context the embedder gets: path, symbol/section, then code."""
    if chunk.get("type") == "overview":
        return chunk["text"]
    header = f"File: {chunk['path']}"
    if chunk.get("heading"):
        label = "Symbol" if chunk.get("type") == "code" else "Section"
        header += f"\n{label}: {chunk['heading']}"
    return f"{header}\n\n{chunk['text']}"


class CrossEncoderReranker:
    """Scores (query, chunk) pairs jointly with a cross-encoder model."""

    min_score = config.MIN_CROSS_ENCODER_SCORE

    def __init__(self):
        from sentence_transformers import CrossEncoder  # imported lazily: heavy

        self.model = CrossEncoder(config.RERANK_MODEL, max_length=512)

    def score(self, query: str, chunks: list[dict]) -> list[float]:
        pairs = [(query, rerank_text(c)) for c in chunks]
        return [float(s) for s in self.model.predict(pairs)]


class LLMReranker:
    """Asks Qwen to rate each chunk's relevance from 0 to 10."""

    min_score = config.MIN_LLM_RERANK_SCORE

    PROMPT = (
        "Rate how useful the code or documentation snippet below is for answering the question.\n"
        "Scale: 0 = irrelevant, 5 = somewhat related, 10 = directly answers it.\n"
        "Reply with a single integer and nothing else.\n\n"
        "Question: {question}\n\n"
        "Snippet:\n{snippet}\n\n"
        "Rating:"
    )

    def score(self, query: str, chunks: list[dict]) -> list[float]:
        scores = []
        for c in chunks:
            response = ollama.chat(
                model=config.CHAT_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": self.PROMPT.format(
                            question=query, snippet=rerank_text(c)[:3000]
                        ),
                    }
                ],
                think=False,
                options={"temperature": 0, "num_predict": 4, "num_ctx": 4096},
            )
            match = re.search(r"\d+(?:\.\d+)?", response["message"]["content"])
            scores.append(min(float(match.group()), 10.0) if match else 0.0)
        return scores


def make_reranker():
    """Return a reranker instance, or None if reranking is disabled."""
    if config.RERANKER == "cross-encoder":
        return CrossEncoderReranker()
    if config.RERANKER == "llm":
        return LLMReranker()
    return None