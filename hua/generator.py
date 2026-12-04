from typing import Iterator

import ollama

from hua import config
from hua.prompts import build_messages

NO_CONTEXT_MESSAGE = (
    "I couldn't find anything relevant to that question in the indexed repository."
)


def stream_answer(question: str, chunks: list[dict]) -> Iterator[str]:
    """Yield the answer token by token from the local Qwen model."""
    if not chunks:
        yield NO_CONTEXT_MESSAGE
        return

    stream = ollama.chat(
        model=config.CHAT_MODEL,
        messages=build_messages(question, chunks),
        think=False,
        options={"num_ctx": config.NUM_CTX, "temperature": config.TEMPERATURE},
        stream=True,
    )
    for part in stream:
        yield part["message"]["content"]