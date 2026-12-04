import hashlib
import json
import os
import re
from pathlib import Path

from git import GitCommandError, Repo

from hua import config
from hua.console import console

URL_RE = re.compile(r"^(?:https?|ssh|git|file)://|^git@[^:]+:", re.IGNORECASE)


def _norm_url(url: str) -> str:
    return url.rstrip("/").removesuffix(".git").lower()


def _short_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:8]


def _registry_path() -> Path:
    return Path(config.CHROMA_DIR) / "repos.json"


def _load_registry() -> dict:
    reg_path = _registry_path()
    if not reg_path.is_file():
        return {"active": None, "repos": []}
    try:
        data = json.loads(reg_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {
                "active": data.get("active"),
                "repos": data.get("repos") if isinstance(data.get("repos"), list) else [],
            }
    except Exception:
        pass
    return {"active": None, "repos": []}


def _save_registry(data: dict):
    reg_path = _registry_path()
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    reg_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _origin_url(repo_dir: Path) -> str:
    try:
        return Repo(repo_dir).remotes.origin.url
    except Exception:
        return ""


def list_repos() -> tuple[list[dict], str | None]:
    """Return (known_repos, active_collection_key) from repos.json and REPOS_DIR."""
    reg = _load_registry()
    by_path: dict[str, dict] = {}

    for entry in reg["repos"]:
        p = Path(entry.get("path", ""))
        if not p.is_dir():
            continue
        resolved = str(p.resolve())
        by_path[resolved] = {
            "name": entry.get("name") or p.name,
            "source": entry.get("source") or resolved,
            "path": resolved,
            "collection_key": entry.get("collection_key") or p.name,
            "kind": entry.get("kind") or "local",
        }

    if config.REPOS_DIR.is_dir():
        for d in sorted(config.REPOS_DIR.iterdir()):
            if not d.is_dir() or d.name.startswith("."):
                continue
            resolved = str(d.resolve())
            if resolved in by_path:
                continue
            origin = _origin_url(d)
            by_path[resolved] = {
                "name": d.name,
                "source": origin or resolved,
                "path": resolved,
                "collection_key": d.name,
                "kind": "remote" if origin else "local",
            }

    entries = sorted(by_path.values(), key=lambda e: (e["name"].lower(), e["collection_key"]))
    active = reg.get("active")
    if active and not any(e["collection_key"] == active for e in entries):
        active = None
    return entries, active


def register_repo(
    name: str,
    source: str,
    repo_path: Path,
    collection_key: str,
    kind: str,
    set_active: bool = True,
):
    """Persist a repo entry in repos.json and optionally mark it active."""
    entries, active = list_repos()
    resolved = str(repo_path.resolve())
    updated = [
        e for e in entries if e["path"] != resolved and e["collection_key"] != collection_key
    ]
    updated.append(
        {
            "name": name,
            "source": source,
            "path": resolved,
            "collection_key": collection_key,
            "kind": kind,
        }
    )
    updated.sort(key=lambda e: (e["name"].lower(), e["collection_key"]))
    _save_registry(
        {
            "active": collection_key if set_active else active,
            "repos": updated,
        }
    )


def set_active_repo(collection_key: str):
    entries, _ = list_repos()
    _save_registry({"active": collection_key, "repos": entries})


def _find_registered_repo(query: str) -> dict | None:
    entries, _ = list_repos()
    q = query.strip().lower()
    for e in entries:
        if e["collection_key"].lower() == q or e["name"].lower() == q:
            return e
    return None


def resolve_repo(source: str, pull: bool = False) -> tuple[Path, str]:
    """Resolve a registered repo name, local path, or Git URL to (repo_path, collection_key)."""
    source = source.strip()
    if not source:
        raise ValueError("Repository source cannot be empty.")

    if not URL_RE.match(source):
        # Allow switching by registered repo name (e.g. "flask") when it's not an explicit path
        if "/" not in source and "\\" not in source and source not in {".", ".."}:
            match = _find_registered_repo(source)
            if match:
                target = Path(match["path"])
                if pull and match["kind"] == "remote":
                    console.print(f"[cyan]Pulling updates in {target} ...[/cyan]")
                    try:
                        Repo(target).remotes.origin.pull()
                    except GitCommandError as e:
                        console.print(
                            f"[yellow]Warning: git pull failed ({e}); using existing files.[/yellow]"
                        )
                register_repo(
                    match["name"],
                    match["source"],
                    target,
                    match["collection_key"],
                    match["kind"],
                )
                return target, match["collection_key"]

        local = Path(source).expanduser()
        if not local.exists() or not local.is_dir():
            raise FileNotFoundError(f"Repository not found: {source}")
        repo_path = local.resolve()
        collection_key = f"{repo_path.name}_{_short_hash(str(repo_path))}"
        register_repo(repo_path.name, str(repo_path), repo_path, collection_key, "local")
        return repo_path, collection_key

    name = source.rstrip("/").split("/")[-1].removesuffix(".git") or "repo"
    norm_source = _norm_url(source)
    dest = config.REPOS_DIR / name
    collection_key = name

    if dest.exists():
        existing_origin = _norm_url(_origin_url(dest))
        if existing_origin and existing_origin != norm_source:
            suffix = _short_hash(norm_source)
            dest = config.REPOS_DIR / f"{name}_{suffix}"
            collection_key = f"{name}_{suffix}"

    if dest.exists():
        console.print(f"[yellow]Repo already cloned at {dest}, skipping clone.[/yellow]")
        if pull:
            console.print(f"[cyan]Pulling updates in {dest} ...[/cyan]")
            try:
                Repo(dest).remotes.origin.pull()
            except GitCommandError as e:
                console.print(f"[yellow]Warning: git pull failed ({e}); using existing files.[/yellow]")
        register_repo(name, source, dest, collection_key, "remote")
        return dest, collection_key

    config.REPOS_DIR.mkdir(exist_ok=True)
    console.print(f"[cyan]Cloning {source} ...[/cyan]")
    Repo.clone_from(source, dest, depth=1)
    console.print(f"[green]Cloned to {dest}[/green]")
    register_repo(name, source, dest, collection_key, "remote")
    return dest, collection_key


def clone_repo(url: str) -> Path:
    """Backward-compatible wrapper returning just the repo path."""
    repo_path, _ = resolve_repo(url)
    return repo_path


def load_repo_files(repo_path: Path) -> list[dict]:
    files = []

    for root, dirs, filenames in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in config.SKIP_DIRS]

        for filename in filenames:
            path = Path(root) / filename
            ext = path.suffix.lower()

            if ext not in config.ALLOWED_EXTENSIONS:
                continue
            size = path.stat().st_size
            if size > config.MAX_FILE_SIZE or size == 0:
                continue

            try:
                content = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue

            if "\x00" in content:
                continue

            files.append(
                {
                    "path": path.relative_to(repo_path).as_posix(),
                    "content": content,
                    "ext": ext,
                    "type": "doc" if ext in config.DOC_EXTENSIONS else "code",
                    "num_lines": content.count("\n") + 1,
                }
            )

    return files