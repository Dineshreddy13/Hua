import re
import shlex

from hua import memory as memory_mod
from hua import multihop as multihop_mod
from hua import rewriter as rewriter_mod
from hua.citations import normalize_ranges, resolve_labels, verify_citations
from hua.console import console
from hua.display import (
    print_banner,
    print_citation_report,
    print_config,
    print_debug_info,
    print_file_list,
    print_grep_results,
    print_help,
    print_hops,
    print_repos,
    print_rewrite,
    print_sources,
    print_standalone,
    print_symbol_results,
    show_snippet,
)
from hua.generator import stream_answer
from hua.loader import list_repos
from hua.memory import ConversationMemory
from hua.pipeline import build_index
from hua.tools import find_symbols, grep_repo, list_files

OPEN_RE = re.compile(r"^(\S+?):(\d+)(?:\s*-\s*(\d+))?$")


def answer_question(
    retriever, memory, question: str, use_memory: bool = True, debug: bool = False
) -> list[dict]:
    """Condense follow-ups, retrieve, stream the answer, verify citations."""
    memory_mod.last_error = ""
    rewriter_mod.last_error = ""
    multihop_mod.last_error = ""

    standalone = memory.condense(question) if use_memory else question
    print_standalone(question, standalone)

    with console.status("[cyan]Searching the codebase...[/cyan]"):
        chunks = retriever.retrieve(standalone)

    if debug:
        print_debug_info(
            retriever,
            chunks,
            memory_error=memory_mod.last_error,
            rewrite_error=rewriter_mod.last_error,
            multihop_error=multihop_mod.last_error,
        )
    else:
        print_rewrite(retriever.last_rewrite)
        print_hops(getattr(retriever, "last_hops", []))
        if retriever.last_intent == "architecture":
            console.print("[dim]Architecture question: including project overview[/dim]")

    console.print()
    answer = ""
    for token in stream_answer(standalone, chunks):
        answer += token
        console.print(token, end="", markup=False, highlight=False, soft_wrap=True)
    console.print()

    resolved = normalize_ranges(resolve_labels(answer, chunks))
    if resolved != answer:
        console.print("\n[dim]Mapped snippet references to file citations:[/dim]")
        for old, new in zip(answer.splitlines(), resolved.splitlines()):
            if old != new:
                console.print(new, markup=False, highlight=False)

    print_citation_report(verify_citations(resolved, chunks))

    if chunks:  # don't remember refusals
        memory.add(standalone, resolved, chunks)
    return chunks


def handle_open(repo_path, arg: str):
    m = OPEN_RE.match(arg.strip())
    if not m:
        console.print("[yellow]Usage: /open path/to/file.py:start-end[/yellow]")
        return
    start = int(m.group(2))
    end = int(m.group(3)) if m.group(3) else start + 30  # single line: show a little context
    show_snippet(repo_path, m.group(1), start, end)


def _split_args(arg: str) -> list[str]:
    try:
        tokens = shlex.split(arg, posix=False)
    except ValueError:
        tokens = arg.split()
    cleaned = []
    for t in tokens:
        if len(t) >= 2 and ((t[0] == '"' and t[-1] == '"') or (t[0] == "'" and t[-1] == "'")):
            t = t[1:-1]
        cleaned.append(t)
    return cleaned


def _parse_tool_args(arg: str, bool_flags: dict[str, str], value_flags: dict[str, str]):
    """Parse short/long flags plus trailing positional terms."""
    opts: dict[str, object] = {}
    terms: list[str] = []
    tokens = _split_args(arg)
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in bool_flags:
            opts[bool_flags[tok]] = True
        elif tok in value_flags:
            if i + 1 >= len(tokens):
                raise ValueError(f"Missing value after {tok}")
            opts[value_flags[tok]] = tokens[i + 1]
            i += 1
        elif tok.startswith("-") and len(tok) > 1:
            raise ValueError(f"Unknown flag: {tok}")
        else:
            terms.append(tok)
        i += 1
    return opts, " ".join(terms).strip()


def handle_grep(repo_path, arg: str):
    try:
        opts, pattern = _parse_tool_args(
            arg,
            {"-E": "regex", "--regex": "regex", "-s": "case", "--case": "case"},
            {"-p": "path", "--path": "path", "-n": "limit", "--limit": "limit"},
        )
        limit = int(opts.get("limit", 30))
        if limit < 1:
            raise ValueError("--limit must be >= 1")
    except ValueError as e:
        console.print(f"[yellow]{e}[/yellow]")
        return

    if not pattern:
        console.print("[yellow]Usage: /grep [-E] [-s] [-p path] [-n limit] <pattern>[/yellow]")
        return

    try:
        matches, total, truncated = grep_repo(
            repo_path,
            pattern,
            path_filter=str(opts.get("path", "")),
            regex=bool(opts.get("regex", False)),
            case_sensitive=bool(opts.get("case", False)),
            max_matches=limit,
        )
    except re.error as e:
        console.print(f"[red]Invalid regex:[/red] {e}")
        return

    print_grep_results(pattern, matches, total, truncated)


def handle_symbol(repo_path, arg: str):
    try:
        opts, query = _parse_tool_args(
            arg,
            {"-e": "exact", "--exact": "exact", "-o": "open", "--open": "open"},
            {"-p": "path", "--path": "path", "-n": "limit", "--limit": "limit"},
        )
        limit = int(opts.get("limit", 40))
        if limit < 1:
            raise ValueError("--limit must be >= 1")
    except ValueError as e:
        console.print(f"[yellow]{e}[/yellow]")
        return

    if not query and not opts.get("path"):
        console.print("[yellow]Usage: /symbol [-e] [-p path] [-o] [-n limit] <name>[/yellow]")
        return

    symbols, total, truncated = find_symbols(
        repo_path,
        query=query,
        path_filter=str(opts.get("path", "")),
        exact=bool(opts.get("exact", False)),
        max_results=limit,
    )
    print_symbol_results(query, symbols, total, truncated)

    if opts.get("open") and symbols:
        top = symbols[0]
        end = top["end_line"] if top["end_line"] > top["start_line"] else top["start_line"] + 25
        show_snippet(repo_path, top["path"], top["start_line"], end)


def handle_files(repo_path, arg: str):
    path_filter = arg.strip()
    files, total, truncated = list_files(repo_path, path_filter=path_filter)
    print_file_list(files, total, truncated, path_filter=path_filter)


def _resolve_repo_input(raw_arg: str, repos: list[dict], active_key: str | None, current_path):
    """Parse `/repo` flags and target, returning (target_source, pull, reset)."""
    opts, target = _parse_tool_args(
        raw_arg,
        {"-p": "pull", "--pull": "pull", "-r": "reset", "--reset": "reset"},
        {},
    )
    pull = bool(opts.get("pull", False))
    reset = bool(opts.get("reset", False))

    if target.lower() in {"pull", "reset"} and not any(
        r["name"].lower() == target.lower() for r in repos
    ):
        if target.lower() == "pull":
            pull = True
        else:
            reset = True
        target = ""

    if target.isdigit():
        idx = int(target)
        if not (1 <= idx <= len(repos)):
            raise ValueError(f"Invalid repository number: {idx} (expected 1..{len(repos)})")
        target = repos[idx - 1]["collection_key"]

    if not target and (pull or reset):
        if active_key:
            target = active_key
        elif current_path is not None:
            resolved = str(current_path.resolve())
            match = next((r for r in repos if r["path"] == resolved), None)
            target = match["collection_key"] if match else resolved

    return target, pull, reset


def prompt_for_repo(reset: bool = False, pull: bool = False):
    """Select an existing repository or prompt the user to add one when none exist."""
    repos, active_key = list_repos()

    if not repos:
        console.print(
            "[yellow]No repository found.[/yellow] Add a GitHub/Git repo link or local folder path to begin."
        )
        while True:
            try:
                choice = console.input("[bold cyan]Repo URL or path (or /exit):[/bold cyan] ").strip()
            except (EOFError, KeyboardInterrupt):
                return None
            if not choice:
                continue
            if choice.lower() in {"/exit", "/quit", "exit", "quit"}:
                return None
            try:
                return build_index(choice, reset=reset, pull=pull)
            except Exception as e:
                console.print(f"[bold red]Error:[/bold red] {e}")

    if len(repos) == 1:
        return build_index(repos[0]["collection_key"], reset=reset, pull=pull)

    if active_key:
        active_entry = next(r for r in repos if r["collection_key"] == active_key)
        console.print(
            f"[dim]Using active repository: {active_entry['name']} (use /repo to switch or add)[/dim]"
        )
        return build_index(active_entry["collection_key"], reset=reset, pull=pull)

    print_repos(repos)
    while True:
        try:
            choice = console.input(
                "[bold cyan]Select repo #, name, or paste a new URL/path [1]:[/bold cyan] "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if choice.lower() in {"/exit", "/quit"}:
            return None
        if not choice:
            choice = "1"
        try:
            target, _, _ = _resolve_repo_input(choice, repos, None, None)
            return build_index(target, reset=reset, pull=pull)
        except Exception as e:
            console.print(f"[bold red]Error:[/bold red] {e}")


def handle_repo(repo_path, retriever, arg: str):
    """Handle `/repo` to list, switch to, pull/reset, or add a repository."""
    repos, active_key = list_repos()
    try:
        target, pull, reset = _resolve_repo_input(arg, repos, active_key, repo_path)
    except ValueError as e:
        console.print(f"[yellow]{e}[/yellow]")
        return repo_path, retriever, False

    if not target:
        print_repos(repos, active_key)
        try:
            choice = console.input(
                "[bold cyan]Switch to #/name, or paste new URL/path (Enter to cancel):[/bold cyan] "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            return repo_path, retriever, False
        if not choice:
            return repo_path, retriever, False
        try:
            target, pull, reset = _resolve_repo_input(choice, repos, active_key, repo_path)
        except ValueError as e:
            console.print(f"[yellow]{e}[/yellow]")
            return repo_path, retriever, False
        if not target:
            return repo_path, retriever, False

    try:
        new_path, new_retriever = build_index(
            target, reset=reset, pull=pull, reranker=retriever.reranker
        )
    except Exception as e:
        console.print(f"[bold red]Error switching repository:[/bold red] {e}")
        return repo_path, retriever, False

    new_retriever.hybrid = retriever.hybrid
    new_retriever.rerank = retriever.rerank and (new_retriever.reranker is not None)
    new_retriever.rewrite = retriever.rewrite
    new_retriever.overview = retriever.overview
    new_retriever.multihop = retriever.multihop
    print_banner(new_path.name, new_retriever.collection.count())
    return new_path, new_retriever, True


def run_chat(repo_path, retriever, debug: bool = False):
    print_banner(repo_path.name, retriever.collection.count())
    last_chunks: list[dict] = []
    memory = ConversationMemory()
    use_memory = True

    while True:
        try:
            user_input = console.input("\n[bold green]hua>[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Bye![/dim]")
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            command, _, arg = user_input.partition(" ")
            command = command.lower()

            if command in {"/exit", "/quit"}:
                console.print("[dim]Bye![/dim]")
                break
            elif command == "/help":
                print_help()
            elif command == "/sources":
                if last_chunks:
                    print_sources(last_chunks)
                else:
                    console.print("[yellow]Nothing yet. Ask a question first.[/yellow]")
            elif command == "/repo":
                repo_path, retriever, switched = handle_repo(repo_path, retriever, arg)
                if switched:
                    memory.clear()
                    last_chunks = []
            elif command == "/open":
                handle_open(repo_path, arg)
            elif command == "/grep":
                handle_grep(repo_path, arg)
            elif command in {"/symbol", "/sym"}:
                handle_symbol(repo_path, arg)
            elif command == "/files":
                handle_files(repo_path, arg)
            elif command == "/hybrid":
                retriever.hybrid = not retriever.hybrid
                state = "ON (vector + BM25)" if retriever.hybrid else "OFF (vector only)"
                console.print(f"[cyan]Hybrid search: {state}[/cyan]")
            elif command == "/rerank":
                if retriever.reranker is None:
                    console.print("[yellow]Reranker is disabled in config.py (RERANKER = 'none').[/yellow]")
                else:
                    retriever.rerank = not retriever.rerank
                    state = "ON" if retriever.rerank else "OFF"
                    console.print(f"[cyan]Reranking: {state}[/cyan]")
            elif command == "/rewrite":
                retriever.rewrite = not retriever.rewrite
                console.print(f"[cyan]Query rewriting: {'ON' if retriever.rewrite else 'OFF'}[/cyan]")
            elif command == "/clear":
                memory.clear()
                console.print("[cyan]Conversation history cleared.[/cyan]")
            elif command == "/memory":
                use_memory = not use_memory
                console.print(f"[cyan]Chat memory: {'ON' if use_memory else 'OFF'}[/cyan]")
            elif command == "/overview":
                retriever.overview = not retriever.overview
                console.print(f"[cyan]Architecture overview: {'ON' if retriever.overview else 'OFF'}[/cyan]")
            elif command == "/multihop":
                retriever.multihop = not retriever.multihop
                console.print(f"[cyan]Multi-hop lookup: {'ON' if retriever.multihop else 'OFF'}[/cyan]")
            elif command == "/debug":
                debug = not debug
                console.print(f"[cyan]Debug mode: {'ON' if debug else 'OFF'}[/cyan]")
            elif command == "/config":
                print_config(repo_path, retriever, use_memory, debug)
            else:
                console.print(f"[yellow]Unknown command: {command}. Try /help[/yellow]")
            continue

        try:
            last_chunks = answer_question(retriever, memory, user_input, use_memory, debug=debug)
        except KeyboardInterrupt:
            console.print("\n[yellow]Answer interrupted.[/yellow]")
        except Exception as e:
            console.print(f"[bold red]Error:[/bold red] {e}")