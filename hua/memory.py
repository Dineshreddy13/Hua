import re

import ollama

from hua import config

PROMPT = """Rewrite the follow-up question as a standalone question about a codebase.

Rules:
- Resolve pronouns and references ("it", "that", "the second one", "what about X?") using the conversation.
- If the reference is unclear, assume it means the most recently discussed function or class from "Code discussed".
- Always include the exact function, class or file name in the rewritten question when you can.
- If the follow-up is already standalone, return it unchanged.
- Do not answer the question. Output only the rewritten question, on one line.

Example
User: How are blueprints registered?
Code discussed: Flask.register_blueprint, Blueprint.register
Follow-up question: where is that defined?
Standalone question: Where is Flask.register_blueprint defined?

Conversation:
{history}

Follow-up question: {question}

Standalone question:"""

FOLLOWUP_RE = re.compile(
    r"\b(it|its|they|them|their|theirs|those|these|that|this|one|ones|"
    r"former|latter|same|previous|above|else|instead)\b|"
    r"\b(what about|how about|what else|anything else|tell me more)\b|"
    r"^(?:and|also|but)\b",
    re.IGNORECASE,
)

# Strict subset: truly ambiguous references that cannot stand alone without prior context
AMBIGUOUS_RE = re.compile(
    r"\b(it|its|they|them|their|theirs|those|these|one|ones|"
    r"former|latter|same|previous|above)\b|"
    r"\b(what about|how about|what else|anything else)\b|"
    r"^(?:why|how|where|and|also)\W*$",
    re.IGNORECASE,
)

last_error: str = ""  # reason for the most recent failure, for debugging


def _symbols_from(chunks: list[dict], limit: int = 6) -> list[str]:
    symbols: list[str] = []
    for c in chunks:
        if c.get("type") != "code":
            continue
        for s in (c.get("heading") or "").split(", "):
            s = s.strip()
            if s and s != "module-level" and "(+" not in s and s not in symbols:
                symbols.append(s)
    return symbols[:limit]


class ConversationMemory:
    def __init__(self):
        self.turns: list[dict] = []

    def add(self, question: str, answer: str, chunks: list[dict] | None = None):
        self.turns.append(
            {
                "q": question,
                "a": answer[: config.MEMORY_ANSWER_CHARS],
                "symbols": _symbols_from(chunks or []),
            }
        )
        self.turns = self.turns[-config.MEMORY_TURNS :]

    def clear(self):
        self.turns = []

    def _history_text(self) -> str:
        blocks = []
        for t in self.turns:
            block = f"User: {t['q']}\nAssistant: {t['a']}"
            if t["symbols"]:
                block += f"\nCode discussed: {', '.join(t['symbols'])}"
            blocks.append(block)
        return "\n\n".join(blocks)

    def _looks_like_followup(self, question: str) -> bool:
        words = question.split()
        return len(words) <= 4 or bool(FOLLOWUP_RE.search(question))

    def condense(self, question: str) -> str:
        """Return a standalone version of the question, or a safe fallback if anything goes wrong."""
        global last_error
        if not self.turns or not self._looks_like_followup(question):
            return question

        standalone = question
        try:
            response = ollama.chat(
                model=config.CHAT_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": PROMPT.format(history=self._history_text(), question=question),
                    }
                ],
                think=False,
                options={"temperature": 0, "num_predict": 100, "num_ctx": config.NUM_CTX},
            )
            raw = (response["message"]["content"] or "").strip()
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]

            if not lines:
                last_error = "empty reply"
            else:
                candidate = re.sub(r"^(standalone question:)\s*", "", lines[0], flags=re.IGNORECASE)
                candidate = candidate.strip().strip('"').strip("'")
                if candidate and len(candidate) <= 300:
                    standalone = candidate
                else:
                    last_error = f"unusable output: {raw[:200]!r}"
        except Exception as e:
            last_error = repr(e)

        # fallback: the model gave back a vague follow-up unchanged, so attach the previous topic
        if standalone == question and AMBIGUOUS_RE.search(question):
            previous = self.turns[-1]
            topic = ", ".join(previous["symbols"][:3]) or previous["q"]
            standalone = f"{question} (regarding: {topic})"

        return standalone