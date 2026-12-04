import argparse

from hua import config
from hua.cli import prompt_for_repo, run_chat
from hua.console import console


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        prog="hua",
        description="Ask questions about a codebase and get answers with file:line citations.",
    )
    parser.add_argument(
        "--pull",
        action="store_true",
        help="pull latest commits if the selected repository is a remote clone",
    )
    parser.add_argument(
        "--reset", action="store_true", help="rebuild the vector index from scratch"
    )
    parser.add_argument("--model", help=f"Ollama chat model (default: {config.CHAT_MODEL})")
    parser.add_argument(
        "--embed-model", help=f"Ollama embedding model (default: {config.EMBED_MODEL})"
    )
    parser.add_argument(
        "--reranker",
        choices=["cross-encoder", "llm", "none"],
        help=f"reranker backend (default: {config.RERANKER})",
    )
    parser.add_argument(
        "--top-k", type=int, help=f"number of retrieved context chunks (default: {config.TOP_K})"
    )
    parser.add_argument(
        "--no-hybrid", action="store_true", help="disable BM25 keyword fusion (vector only)"
    )
    parser.add_argument("--no-rewrite", action="store_true", help="disable LLM query rewriting")
    parser.add_argument(
        "--no-overview", action="store_true", help="disable architecture overview chunks/routing"
    )
    parser.add_argument(
        "--no-multihop", action="store_true", help="disable second-hop symbol/file lookup"
    )
    parser.add_argument(
        "--debug", action="store_true", help="show retrieval scores, stage counts, and errors"
    )
    args = parser.parse_args(argv)
    if args.top_k is not None and args.top_k < 1:
        parser.error("--top-k must be >= 1")
    return args


def apply_cli_overrides(args):
    if args.model:
        config.CHAT_MODEL = args.model
    if args.embed_model:
        config.EMBED_MODEL = args.embed_model
    if args.reranker:
        config.RERANKER = args.reranker
    if args.top_k is not None:
        config.TOP_K = args.top_k
    if args.no_hybrid:
        config.HYBRID = False
    if args.no_rewrite:
        config.REWRITE = False
    if args.no_overview:
        config.OVERVIEW = False
    if args.no_multihop:
        config.MULTIHOP = False


if __name__ == "__main__":
    args = parse_args()
    apply_cli_overrides(args)
    try:
        selected = prompt_for_repo(reset=args.reset, pull=args.pull)
        if selected is None:
            console.print("[dim]Bye![/dim]")
        else:
            repo_path, retriever = selected
            run_chat(repo_path, retriever, debug=args.debug)
    except Exception as e:
        console.print(f"[bold red]❌ Error:[/bold red] {e}")