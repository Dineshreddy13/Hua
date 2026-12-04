import re

ARCH_RE = re.compile(
    r"\b(architecture|architectural|overview|structur\w*|organi[sz]\w*|layout|"
    r"high[- ]level|big picture|components?|modules?|packages?|director(?:y|ies)|folders?|"
    r"codebase|project|moving parts|fit together|main parts|main pieces|"
    r"what files|which files|what does \w+ consist of)\b",
    re.IGNORECASE,
)

EXPLAIN_RE = re.compile(
    r"\b(explain|describe|walk\s*through|summarize|elaborate|break\s*down|"
    r"how\s+does|how\s+do|how\s+is|how\s+are|what\s+does|what\s+is|purpose\s+of)\b",
    re.IGNORECASE,
)

FILE_MENTION_RE = re.compile(
    r"\b[\w./\-]+\.(?:py|js|ts|jsx|tsx|java|go|rs|c|cpp|h|hpp|cs|rb|php|kt|swift|md|rst|mdx)\b",
    re.IGNORECASE,
)

TEST_QUERY_RE = re.compile(
    r"\b(test|tests|testing|pytest|unittest|mock|mocks|mocking|fixture|fixtures|assert|coverage)\b",
    re.IGNORECASE,
)


def is_architectural(question: str) -> bool:
    """Cheap keyword check: does this question ask about overall structure rather than specific code?"""
    return bool(ARCH_RE.search(question))


def is_explanatory(question: str) -> bool:
    """Does the question ask for an explanation or walkthrough rather than a brief lookup?"""
    return bool(EXPLAIN_RE.search(question))


def mentioned_files(question: str) -> list[str]:
    """Return file names or paths explicitly mentioned in the question."""
    return [m.replace("\\", "/").lower() for m in FILE_MENTION_RE.findall(question)]


def mentions_file(question: str) -> bool:
    """Does the question reference a specific file name or path?"""
    return bool(FILE_MENTION_RE.search(question))


def is_test_query(question: str) -> bool:
    """Does the question explicitly ask about tests, fixtures, or mocking?"""
    return bool(TEST_QUERY_RE.search(question))