import re

import ollama

from hua import config

PROMPT = """You turn questions about the {repo} codebase into search keywords for a code search engine.

Reply in exactly this format, two lines, nothing else:
KEYWORDS: 5 to 12 words likely to appear in the code or docs
IDENTIFIERS: up to 5 function, class or module names likely involved, comma separated, or none

Do not answer the question. Only list identifiers you are fairly confident exist in {repo}.

Example
Question: how are plugins loaded?
KEYWORDS: plugin loading registration discovery entry points
IDENTIFIERS: load_plugins, PluginManager

Question: {question}
"""

IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_cache: dict[tuple[str, str], dict | None] = {}
last_error: str = ""  # reason for the most recent failure, for debugging


def _call_model(prompt: str) -> str:
    """Call the model with thinking disabled so short replies aren't consumed by reasoning."""
    response = ollama.chat(
        model=config.CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        think=False,
        options={"temperature": 0, "num_predict": 200, "num_ctx": config.NUM_CTX},
    )
    content = (response["message"]["content"] or "").strip()
    if not content:
        raise ValueError("model returned an empty reply")
    return content

GENERIC_IDENTIFIERS = {
    "exception", "error", "errors", "app", "self", "request", "response",
    "object", "string", "list", "dict", "none", "true", "false", "main", "init",
}

def rewrite_query(question: str, repo_name: str) -> dict | None:
    """Return {"search_query", "identifiers", "text"} or None if rewriting fails."""
    global last_error
    key = (repo_name, question)
    if key in _cache:
        return _cache[key]

    result = None
    try:
        raw = _call_model(PROMPT.format(repo=repo_name, question=question))

        keywords_match = re.search(r"KEYWORDS:\s*(.+)", raw, re.IGNORECASE)
        ids_match = re.search(r"IDENTIFIERS:\s*(.+)", raw, re.IGNORECASE)

        search_query = keywords_match.group(1).strip() if keywords_match else ""
        identifiers = []
        if ids_match:
            for part in re.split(r"[,\s]+", ids_match.group(1)):
                part = part.strip("`'\"()[]")
                if part.lower() not in GENERIC_IDENTIFIERS and IDENT_RE.match(part):
                    identifiers.append(part)
        identifiers = identifiers[:5]

        text = " ".join([search_query] + identifiers).strip()
        if text:
            result = {"search_query": search_query, "identifiers": identifiers, "text": text}
        else:
            last_error = f"could not parse model output: {raw[:200]!r}"
    except Exception as e:
        last_error = repr(e)

    if result is not None:  # don't cache failures, so a retry can succeed
        _cache[key] = result
    return result