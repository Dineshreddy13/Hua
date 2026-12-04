from pathlib import Path

from hua import config
from hua.chunker import chunk_all
from hua.console import console
from hua.loader import load_repo_files, resolve_repo
from hua.overview import build_overview
from hua.retriever import Retriever, _UNSET
from hua.vectorstore import get_collection, index_chunks


def build_index(repo_source: str, reset: bool = False, pull: bool = False, reranker=_UNSET):
    """Resolve/clone, load, chunk, and incrementally index a repo. Returns (repo_path, retriever)."""
    repo_path, collection_key = resolve_repo(repo_source, pull=pull)
    files = load_repo_files(repo_path)
    chunks = chunk_all(files)
    n_code = len(chunks)

    if config.OVERVIEW and files:
        chunks.extend(build_overview(repo_path.name, files))
    console.print(
        f"[bold]{len(files)} files → {n_code} chunks + {len(chunks) - n_code} overview chunks[/bold]"
    )

    collection = get_collection(collection_key, reset=reset)
    index_chunks(collection, chunks)
    console.print(f"[bold]Vector store holds {collection.count()} chunks[/bold]")

    status_msg = (
        "[cyan]Building keyword index...[/cyan]"
        if reranker is not _UNSET
        else "[cyan]Building keyword index and loading reranker...[/cyan]"
    )
    with console.status(status_msg):
        retriever = Retriever(collection, repo_path.name, repo_path=repo_path, reranker=reranker)
    console.print("[bold]Retriever ready[/bold]")
    return repo_path, retriever