import re

from hua.intent import is_architectural, is_explanatory

SYSTEM_PROMPT = """You are Hua, an assistant that answers questions about a codebase and its documentation.

Rules:
1. Answer ONLY using the provided context snippets. NEVER add methods, attributes, parameters, or behavior from memory if they do not appear in the snippets.
2. After every claim, cite the source as [path:start-end] copied verbatim from the snippet header or from a [path:start-end] tag inside a file overview, for example [src/flask/app.py:840-878]. You may narrow the range using the exact line numbers printed on the left of a snippet.
3. NEVER invent, extrapolate, or guess line ranges (such as consecutive ranges like 168-180, 182-194), and NEVER attach one file's line numbers to a different file path.
4. NEVER write "Snippet 1", "Source 2" or similar. Always cite the file path and line range instead.
5. Some sources are project overviews (repository tree, directory listings, file outlines). Use them for architecture, layout, and class/file structure. Do NOT invent line citations for directory trees or overview entries without explicit [path:start-end] or [Lstart-end] ranges.
6. If the context does not contain enough information to cover part of a question, omit that part or state plainly what is not shown instead of guessing.
7. Match your depth to the question: give brief, direct answers for narrow lookups, and detailed, well-structured explanations (using clear headings or bullet points) of what is shown in the snippets when asked to explain a class, module, or mechanism.

Example citation style (the file names and numbers below are made up):
The helper `parse_row` converts raw input [pkg/reader.py:45-70] and `Writer.flush` saves it [pkg/writer.py:210-248]."""

def number_lines(text: str, start_line: int) -> str:
    """Prefix each line with its real line number in the original file."""
    lines = text.splitlines()
    width = len(str(start_line + len(lines)))
    return "\n".join(f"{start_line + i:>{width}} | {line}" for i, line in enumerate(lines))


def format_context(chunks: list[dict]) -> str:
    blocks = []
    for i, c in enumerate(chunks, 1):
        if c.get("type") == "overview":
            text = c["text"]
            if c.get("heading") == "file overview":
                text = re.sub(r"\[L(\d+-\d+)\]", rf"[{c['path']}:\1]", text)
            blocks.append(f"### Source {i}: [overview of {c['path']}]\n{text}")
            continue

        header = f"[{c['path']}:{c['start_line']}-{c['end_line']}]"
        if c.get("heading"):
            label = "symbol" if c.get("type") == "code" else "section"
            header += f"  ({label}: {c['heading']})"
        blocks.append(f"### Source {i}: {header}\n{number_lines(c['text'], c['start_line'])}")
    return "\n\n".join(blocks)


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    context = format_context(chunks) if chunks else "(no relevant snippets were found)"

    reminder = (
        "Remember: cite every claim as [path:start-end] using the file paths above. "
        "Never write 'Snippet N' or 'Source N'."
    )
    has_repo_or_dir_overview = any(
        c.get("type") == "overview" and c.get("path", "").endswith("/") for c in chunks
    )
    if is_architectural(question) or has_repo_or_dir_overview:
        reminder += (
            " This is an architecture question: base your answer mainly on the overview "
            "sources (directory tree, directory listings, file outlines). Name the key "
            "directories and files and say what each one does."
        )
    elif is_explanatory(question):
        reminder += (
            " This question asks for an explanation: give a detailed, well-structured "
            "breakdown using headings or bullet points covering ONLY the role, inheritance, "
            "attributes, and methods actually shown in the snippets and file overviews above. "
            "Do not mention or invent any methods or line ranges that are not explicitly shown; "
            "copy each [path:start-end] citation verbatim from the matching file."
        )

    user_content = f"Context snippets:\n\n{context}\n\nQuestion: {question}\n\n{reminder}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]