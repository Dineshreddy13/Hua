from pathlib import Path

from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from hua import config
from hua.chunker import verify_chunk
from hua.console import console


def print_file_summary(files: list[dict]):
    stats: dict[str, dict] = {}
    for f in files:
        s = stats.setdefault(f["ext"], {"files": 0, "lines": 0})
        s["files"] += 1
        s["lines"] += f["num_lines"]

    table = Table(title="Loaded files by extension")
    table.add_column("Extension")
    table.add_column("Files", justify="right")
    table.add_column("Lines", justify="right")

    for ext, s in sorted(stats.items(), key=lambda x: -x[1]["lines"]):
        table.add_row(ext, str(s["files"]), str(s["lines"]))

    console.print(table)
    console.print(
        f"[bold]Total:[/bold] {len(files)} files, {sum(f['num_lines'] for f in files)} lines"
    )


def print_chunk_summary(chunks: list[dict], files: list[dict]):
    if not chunks:
        console.print("[bold]Chunks:[/bold] 0 total")
        return
    code = [c for c in chunks if c["type"] == "code"]
    docs = [c for c in chunks if c["type"] == "doc"]
    avg_lines = sum(c["end_line"] - c["start_line"] + 1 for c in chunks) / len(chunks)
    console.print(
        f"[bold]Chunks:[/bold] {len(chunks)} total ({len(code)} code, {len(docs)} doc), "
        f"avg {avg_lines:.1f} lines"
    )

    files_by_path = {f["path"]: f for f in files}
    sample = chunks[:: max(1, len(chunks) // 200)]
    ok = sum(verify_chunk(c, files_by_path) for c in sample)
    console.print(f"[bold]Line-number check:[/bold] {ok}/{len(sample)} sampled chunks match the source")

def chunk_label(c: dict) -> str:
    if c.get("type") == "overview":
        return f"overview: {c['path']}"
    return f"{c['path']}:{c['start_line']}-{c['end_line']}"

def _match_label(r: dict, debug: bool = False) -> str:
    parts = []
    if r.get("hop"):
        parts.append("multi-hop")
    elif r.get("distance") is not None:
        parts.append(f"distance {r['distance']:.3f}")
    else:
        parts.append("keyword match")
    if debug and r.get("bm25") is not None:
        parts.append(f"bm25 {r['bm25']:.2f}")
    if debug and r.get("score") is not None:
        parts.append(f"rrf {r['score']:.4f}")
    if r.get("rerank") is not None:
        parts.append(f"rerank {r['rerank']:.2f}")
    return ", ".join(parts)


def print_retrieved(query: str, results: list[dict]):
    console.print(f"\n[bold]Query:[/bold] {query}")
    if not results:
        console.print("  [red]No relevant chunks found.[/red]")
    for r in results:
        console.print(f"  [green]{chunk_label(r)}[/green]  [dim]({r['type']}, {_match_label(r)})[/dim]")


def print_sources(chunks: list[dict]):
    console.print("\n[bold]Retrieved sources:[/bold]")
    for c in chunks:
        console.print(f"  [green]{chunk_label(c)}[/green]  [dim]({_match_label(c)})[/dim]")


def print_citation_report(report: list[dict]):
    if not report:
        console.print("\n[yellow]No citations found in the answer.[/yellow]")
        return

    valid = sum(r["valid"] for r in report)
    console.print(f"\n[bold]Citation check:[/bold] {valid}/{len(report)} verified")
    for r in report:
        mark = "[green]✓[/green]" if r["valid"] else "[red]✗ not in retrieved context[/red]"
        console.print(f"  {mark} {r['path']}:{r['start']}-{r['end']}")
    if valid == 0:
        console.print(
            "[bold red]Warning: none of the citations could be verified. "
            "Treat this answer as unreliable.[/bold red]"
        )
    elif valid < len(report):
        console.print(
            f"[yellow]Warning: {len(report) - valid} citation(s) were not in the retrieved "
            "context and may be inaccurate.[/yellow]"
        )


def print_banner(repo_name: str, num_chunks: int):
    console.print(
        Panel.fit(
            f"[bold]Hua[/bold]: codebase assistant\n"
            f"Repository: [cyan]{repo_name}[/cyan]  |  Indexed chunks: {num_chunks}\n"
            f"Type a question, or [bold]/help[/bold] for commands.",
            border_style="cyan",
        )
    )


def print_help():
    console.print(
        "\n[bold]Commands[/bold]\n"
        "  [green]/sources[/green]               show sources from the last answer\n"
        "  [green]/repo [name|url|path][/green]  list repos, switch active repo, or add a new repo (--pull, --reset)\n"
        "  [green]/open path:start-end[/green]   print code from the repo, e.g. /open src/flask/app.py:100-130\n"
        "  [green]/grep [opts] pattern[/green]   search text in repo (-E regex, -s case, -p path, -n limit)\n"
        "  [green]/symbol [opts] name[/green]    find symbol definitions (-e exact, -p path, -o open top match)\n"
        "  [green]/files [filter][/green]        list indexed repository files\n"
        "  [green]/help[/green]                  show this message\n"
        "  [green]/exit[/green]                  quit\n"
        "  [green]/hybrid[/green]                toggle hybrid search on/off (for comparing results)\n"
        "  [green]/rerank[/green]                toggle reranking on/off (for comparing results)\n"
        "  [green]/rewrite[/green]               toggle query rewriting on/off (for comparing results)\n"
        "  [green]/clear[/green]                 forget the conversation history\n"
        "  [green]/memory[/green]                toggle chat memory on/off\n"
        "  [green]/overview[/green]              toggle architecture overview on/off (for comparing results)\n"
        "  [green]/multihop[/green]              toggle second-hop symbol/file lookup on/off\n"
        "  [green]/debug[/green]                 toggle debug output (scores, stats, errors)\n"
        "  [green]/config[/green]                show active models and retrieval settings\n"
    )


def show_snippet(repo_path: Path, path: str, start: int, end: int):
    """Print lines start..end of a repo file with syntax highlighting and real line numbers."""
    root = repo_path.resolve()
    full = (root / path).resolve()

    # block paths that escape the repo folder (e.g. ../../secret)
    if root not in full.parents or not full.is_file():
        console.print(f"[red]File not found in repo: {path}[/red]")
        return

    lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
    start = max(start, 1)
    end = min(end, len(lines))
    if start > end:
        console.print(f"[red]Invalid range. {path} has {len(lines)} lines.[/red]")
        return

    code = "\n".join(lines[start - 1 : end])
    lexer = Syntax.guess_lexer(str(full), code)
    console.print(
        Panel(
            Syntax(code, lexer, line_numbers=True, start_line=start, word_wrap=False),
            title=f"{path}:{start}-{end}",
            border_style="green",
        )
    )

def print_rewrite(plan: dict | None):
    if not plan:
        return
    console.print(f"[dim]Searching for: {plan['text']}[/dim]")


def print_standalone(original: str, standalone: str):
    if standalone != original:
        console.print(f"[dim]Understood as: {standalone}[/dim]")


def print_hops(hops: list[str]):
    if hops:
        console.print(f"[dim]Multi-hop lookup: {', '.join(hops)}[/dim]")


def print_debug_info(
    retriever,
    chunks: list[dict],
    memory_error: str = "",
    rewrite_error: str = "",
    multihop_error: str = "",
):
    stats = getattr(retriever, "last_stats", {}) or {}
    plan = getattr(retriever, "last_rewrite", None)
    hops = getattr(retriever, "last_hops", []) or []

    console.print("\n[bold magenta]Debug[/bold magenta]")
    console.print(f"  [dim]Intent:[/dim] {retriever.last_intent}")
    if plan:
        ids = ", ".join(plan.get("identifiers") or []) or "none"
        console.print(f"  [dim]Rewrite:[/dim] keywords={plan.get('search_query', '')!r}, ids={ids}")
    elif retriever.rewrite and rewrite_error:
        console.print(f"  [dim]Rewrite error:[/dim] {rewrite_error}")
    if hops:
        console.print(f"  [dim]Multi-hop:[/dim] {', '.join(hops)}")
    elif getattr(retriever, "multihop", False) and multihop_error:
        console.print(f"  [dim]Multi-hop error:[/dim] {multihop_error}")
    if memory_error:
        console.print(f"  [dim]Memory error:[/dim] {memory_error}")
    if stats:
        console.print(
            "  [dim]Counts:[/dim] "
            f"vec={stats.get('vector', 0)} (rw={stats.get('vector_rewrite', 0)}, ov={stats.get('vector_overview', 0)}) | "
            f"bm25={stats.get('bm25', 0)} (rw={stats.get('bm25_rewrite', 0)}, ov={stats.get('bm25_overview', 0)}) | "
            f"fused={stats.get('fused', 0)}, reranked={stats.get('reranked', 0)}, "
            f"hops={stats.get('hop_chunks', 0)}, selected={stats.get('selected', 0)}"
        )
    if chunks:
        console.print("  [dim]Selected chunks:[/dim]")
        for i, c in enumerate(chunks, 1):
            console.print(
                f"    {i}. [green]{chunk_label(c)}[/green] [dim]({c.get('type')}, {_match_label(c, debug=True)})[/dim]"
            )


def print_config(repo_path: Path, retriever, use_memory: bool, debug: bool):
    table = Table(title="Active Configuration", show_header=False)
    table.add_column("Setting", style="cyan")
    table.add_column("Value")
    rows = [
        ("Repository path", str(repo_path)),
        ("Indexed chunks", str(retriever.collection.count())),
        ("Chat model", config.CHAT_MODEL),
        ("Embed model", config.EMBED_MODEL),
        ("Reranker", config.RERANKER if retriever.reranker is not None else "none"),
        ("Top K", str(config.TOP_K)),
        ("Hybrid search", "ON" if retriever.hybrid else "OFF"),
        ("Reranking", "ON" if retriever.rerank else "OFF"),
        ("Query rewrite", "ON" if retriever.rewrite else "OFF"),
        ("Overview routing", "ON" if retriever.overview else "OFF"),
        ("Multi-hop lookup", "ON" if getattr(retriever, "multihop", False) else "OFF"),
        ("Chat memory", "ON" if use_memory else "OFF"),
        ("Debug mode", "ON" if debug else "OFF"),
    ]
    for k, v in rows:
        table.add_row(k, v)
    console.print(table)


def print_grep_results(pattern: str, matches: list[dict], total: int, truncated: bool):
    if not matches:
        console.print(f"[yellow]No matches found for:[/yellow] {pattern}")
        return

    header = f"Grep matches for {pattern!r} ({len(matches)} of {total})" if truncated else f"Grep matches for {pattern!r} ({total})"
    console.print(f"\n[bold]{header}[/bold]")
    for m in matches:
        snippet = m["text"].strip()
        if len(snippet) > 120:
            snippet = snippet[:117] + "..."
        console.print(f"  [green]{m['path']}:{m['line']}[/green]  ", end="")
        console.print(snippet, markup=False, highlight=False)


def print_symbol_results(query: str, symbols: list[dict], total: int, truncated: bool):
    if not symbols:
        msg = f"No symbols matching {query!r}" if query else "No symbols found."
        console.print(f"[yellow]{msg}[/yellow]")
        return

    title = (
        f"Symbols matching {query!r} ({len(symbols)} of {total})"
        if query and truncated
        else (f"Symbols matching {query!r} ({total})" if query else f"Symbols ({len(symbols)} of {total})")
    )
    table = Table(title=title)
    table.add_column("Kind", style="cyan")
    table.add_column("Symbol", style="bold")
    table.add_column("Location", style="green")
    table.add_column("Signature")

    for s in symbols:
        loc = (
            f"{s['path']}:{s['start_line']}-{s['end_line']}"
            if s["end_line"] > s["start_line"]
            else f"{s['path']}:{s['start_line']}"
        )
        sig = s["signature"]
        if len(sig) > 70:
            sig = sig[:67] + "..."
        table.add_row(s["kind"], s["qualname"], loc, sig)

    console.print(table)


def print_file_list(files: list[dict], total: int, truncated: bool, path_filter: str = ""):
    if not files:
        msg = f"No files matching {path_filter!r}" if path_filter else "No indexed files found."
        console.print(f"[yellow]{msg}[/yellow]")
        return

    title = f"Files ({len(files)} of {total})" if truncated else f"Files ({total})"
    if path_filter:
        title += f" matching {path_filter!r}"

    table = Table(title=title)
    table.add_column("Path", style="green")
    table.add_column("Type", style="cyan")
    table.add_column("Lines", justify="right")

    for f in files:
        table.add_row(f["path"], f["type"], str(f["num_lines"]))

    console.print(table)


def print_repos(repos: list[dict], active_key: str | None = None):
    if not repos:
        console.print("[yellow]No repositories added yet.[/yellow]")
        return

    table = Table(title="Repositories")
    table.add_column("#", justify="right", style="cyan")
    table.add_column("Name", style="bold")
    table.add_column("Type", style="cyan")
    table.add_column("Source")

    for i, r in enumerate(repos, 1):
        is_active = active_key and r["collection_key"] == active_key
        name = f"[green]* {r['name']}[/green]" if is_active else f"  {r['name']}"
        table.add_row(str(i), name, r["kind"], r["source"])

    console.print(table)