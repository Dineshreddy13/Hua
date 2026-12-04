import hashlib
import re

import chromadb
import ollama
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn

from hua import config
from hua.console import console


def get_collection(repo_name: str, reset: bool = False):
    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    name = "hua_" + re.sub(r"[^a-zA-Z0-9_-]", "_", repo_name)

    if reset:
        try:
            client.delete_collection(name)
        except Exception:
            pass

    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


def embed_documents(texts: list[str]) -> list[list[float]]:
    inputs = [("search_document: " + t)[: config.MAX_EMBED_CHARS] for t in texts]
    return ollama.embed(model=config.EMBED_MODEL, input=inputs)["embeddings"]


def embed_query(query: str) -> list[float]:
    text = ("search_query: " + query)[: config.MAX_EMBED_CHARS]
    return ollama.embed(model=config.EMBED_MODEL, input=text)["embeddings"][0]

def embed_text(chunk: dict) -> str:
    """Prepend file path and symbol/section so the embedding knows what the chunk is."""
    if chunk.get("type") == "overview":
        return chunk["text"]  # already starts with its own header
    header = f"File: {chunk['path']}"
    if chunk.get("heading"):
        label = "Symbol" if chunk.get("type") == "code" else "Section"
        header += f"\n{label}: {chunk['heading']}"
    return f"{header}\n\n{chunk['text']}"

def chunk_hash(chunk: dict) -> str:
    """Deterministic content hash used to detect added/modified/unchanged chunks."""
    payload = f"{chunk['type']}\0{chunk.get('heading', '')}\0{embed_text(chunk)}\0{chunk['text']}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def index_chunks(collection, chunks: list[dict]):
    existing_data = collection.get(include=["metadatas"])
    existing_hashes = {
        cid: (meta or {}).get("hash")
        for cid, meta in zip(existing_data["ids"], existing_data["metadatas"])
    }

    desired = {c["id"]: c for c in chunks}
    to_delete = [cid for cid in existing_hashes if cid not in desired]
    to_upsert = [c for c in desired.values() if existing_hashes.get(c["id"]) != chunk_hash(c)]

    if not to_delete and not to_upsert:
        console.print(f"[yellow]Index up to date ({collection.count()} chunks), skipping embedding.[/yellow]")
        return

    console.print(
        f"[cyan]Syncing index: {len(to_upsert)} to embed/update, {len(to_delete)} to remove[/cyan]"
    )

    for i in range(0, len(to_delete), 500):
        collection.delete(ids=to_delete[i : i + 500])

    if not to_upsert:
        return

    with Progress(
        TextColumn("[cyan]Embedding chunks"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("embed", total=len(to_upsert))

        for i in range(0, len(to_upsert), config.EMBED_BATCH):
            batch = to_upsert[i : i + config.EMBED_BATCH]
            embeddings = embed_documents([embed_text(c) for c in batch])
            collection.upsert(
                ids=[c["id"] for c in batch],
                embeddings=embeddings,
                documents=[c["text"] for c in batch],
                metadatas=[
                    {
                        "path": c["path"],
                        "start_line": c["start_line"],
                        "end_line": c["end_line"],
                        "type": c["type"],
                        "heading": c["heading"],
                        "hash": chunk_hash(c),
                    }
                    for c in batch
                ],
            )
            progress.update(task, advance=len(batch))