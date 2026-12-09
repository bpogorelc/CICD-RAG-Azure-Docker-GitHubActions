"""Create and fill the hybrid Azure AI Search index from wine-ratings.csv.

* Writes to HYBRID_SEARCH_INDEX_NAME (or --index), never to an index whose
  schema does not match: an existing index is only read, never deleted or
  updated, so the original notebook index is preserved.
* Embeds build_embedding_text() of every wine with EMBEDDING_DEPLOYMENT at
  EMBEDDING_DIMENSIONS, the same settings the app uses for queries.
* Batches embedding and upload calls, retries transient failures and records
  finished IDs in a checkpoint file, so an interrupted run can be resumed by
  running the same command again.

Examples (PowerShell, from the repository root):
    python scripts/ingest_hybrid_index.py --limit 1000 --dry-run
    python scripts/ingest_hybrid_index.py --create-only
    python scripts/ingest_hybrid_index.py --limit 1000
"""

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from azure.core.exceptions import ResourceNotFoundError  # noqa: E402

from wine_rag import index_schema  # noqa: E402
from wine_rag.config import Settings  # noqa: E402
from wine_rag.embeddings import Embedder  # noqa: E402
from wine_rag.retry import RETRYABLE_STATUS, call_with_retries  # noqa: E402
from wine_rag.wine_data import (  # noqa: E402
    EMBEDDING_TEXT_VERSION,
    WineRecord,
    build_embedding_text,
    iter_wines,
    to_search_document,
)

log = logging.getLogger("ingest")


class IngestError(RuntimeError):
    pass


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=REPO_ROOT / "wine-ratings.csv")
    parser.add_argument("--index", default=None, help="target index (default: HYBRID_SEARCH_INDEX_NAME)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N wines in CSV order")
    parser.add_argument("--batch-size", type=int, default=100, help="wines per embedding/upload batch")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="checkpoint file (default: .ingest_checkpoints/<index>.json)")
    parser.add_argument("--reset-checkpoint", action="store_true",
                        help="ignore an existing checkpoint and start over")
    parser.add_argument("--dry-run", action="store_true",
                        help="parse the CSV and show what would be indexed; no Azure calls")
    parser.add_argument("--create-only", action="store_true",
                        help="create (or validate) the index, then stop without embedding anything")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if not 1 <= args.batch_size <= 1000:
        parser.error("--batch-size must be between 1 and 1000")
    return args


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class Checkpoint:
    path: Path
    index: str
    embedding_deployment: str
    dimensions: int
    text_version: str
    csv_sha256: str
    done_ids: Set[str] = field(default_factory=set)

    def identity(self) -> Dict[str, object]:
        return {
            "index": self.index,
            "embedding_deployment": self.embedding_deployment,
            "dimensions": self.dimensions,
            "text_version": self.text_version,
            "csv_sha256": self.csv_sha256,
        }

    @classmethod
    def load_or_create(cls, path: Path, reset: bool, **identity) -> "Checkpoint":
        fresh = cls(path=path, **identity)
        if reset or not path.exists():
            return fresh
        data = json.loads(path.read_text(encoding="utf-8"))
        stored = {k: data.get(k) for k in fresh.identity()}
        if stored != fresh.identity():
            changed = [k for k in stored if stored[k] != fresh.identity()[k]]
            raise IngestError(
                f"checkpoint {path} was written with different settings ({', '.join(changed)}). "
                "Use --reset-checkpoint to start over, or a different --index."
            )
        fresh.done_ids = set(data.get("done_ids", []))
        return fresh

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(self.identity(), done_ids=sorted(self.done_ids, key=_id_sort_key))
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, self.path)  # atomic, so a crash never leaves a half-written file


def _id_sort_key(wine_id: str) -> Tuple[int, str]:
    return (int(wine_id), "") if wine_id.isdigit() else (sys.maxsize, wine_id)


def ensure_index(index_client, index_name: str, settings: Settings) -> bool:
    """Create the index if it does not exist. Returns True if it was created."""
    try:
        existing = index_client.get_index(index_name)
    except ResourceNotFoundError:
        index_client.create_index(index_schema.build_index(
            index_name, settings.embedding_deployment, settings.embedding_dimensions, EMBEDDING_TEXT_VERSION
        ))
        return True
    problems = index_schema.compatibility_problems(
        existing, settings.embedding_deployment, settings.embedding_dimensions, EMBEDDING_TEXT_VERSION
    )
    if problems:
        raise IngestError(
            f"index '{index_name}' already exists with an incompatible schema and will not be modified: "
            + "; ".join(problems) + ". Choose another HYBRID_SEARCH_INDEX_NAME / --index."
        )
    return False


def upload_documents(search_client, docs: List[dict], sleep: Callable[[float], None] = time.sleep,
                     max_rounds: int = 5) -> Tuple[Set[str], Dict[str, str]]:
    """Upload with retries for both whole-request and per-document failures."""
    pending = {doc[index_schema.ID]: doc for doc in docs}
    succeeded: Set[str] = set()
    failed: Dict[str, str] = {}
    for round_number in range(1, max_rounds + 1):
        batch = list(pending.values())
        results = call_with_retries(lambda: search_client.merge_or_upload_documents(documents=batch),
                                    description=f"upload of {len(batch)} documents", sleep=sleep)
        retry: Dict[str, dict] = {}
        for result in results:
            if result.succeeded:
                succeeded.add(result.key)
            elif result.status_code in RETRYABLE_STATUS and round_number < max_rounds:
                retry[result.key] = pending[result.key]
            else:
                failed[result.key] = f"{result.status_code}: {result.error_message}"
        if not retry:
            break
        pending = retry
        sleep(min(30.0, 2.0 ** round_number))
    return succeeded, failed


def summarize_wines(wines: List[WineRecord]) -> Dict[str, object]:
    sources = Counter(w.grape_source for w in wines)
    chars = sum(len(build_embedding_text(w)) for w in wines)
    return {
        "wines": len(wines),
        "grape_source": dict(sources.most_common()),
        "with_grape": sum(1 for w in wines if w.grapes),
        "embedding_chars": chars,
        "approx_embedding_tokens": chars // 4,
    }


def run(args: argparse.Namespace, settings: Settings, *, index_client=None, search_client=None,
        embedder: Optional[Embedder] = None, sleep: Callable[[float], None] = time.sleep) -> Dict[str, object]:
    index_name = args.index or settings.hybrid_index_name
    wines = list(iter_wines(args.csv, limit=args.limit))
    summary = summarize_wines(wines)
    summary["index"] = index_name

    if args.dry_run:
        summary["sample_embedding_text"] = build_embedding_text(wines[0]) if wines else ""
        return summary

    if not settings.embedding_deployment:
        raise IngestError("EMBEDDING_DEPLOYMENT is not set")
    checkpoint_path = args.checkpoint or REPO_ROOT / ".ingest_checkpoints" / f"{index_name}.json"
    checkpoint = Checkpoint.load_or_create(
        checkpoint_path, args.reset_checkpoint,
        index=index_name,
        embedding_deployment=settings.embedding_deployment,
        dimensions=settings.embedding_dimensions,
        text_version=EMBEDDING_TEXT_VERSION,
        csv_sha256=file_sha256(args.csv),
    )

    summary["index_created"] = ensure_index(index_client, index_name, settings)
    if args.create_only:
        return summary
    todo =[w for w in wines if w.id not in checkpoint.done_ids]
    summary["skipped_from_checkpoint"] = len(wines) - len(todo)
    uploaded = 0
    failed: Dict[str, str] = {}
    for start in range(0, len(todo), args.batch_size):
        batch = todo[start:start + args.batch_size]
        vectors = embedder.embed_documents([build_embedding_text(w) for w in batch])
        docs = [to_search_document(w, v) for w, v in zip(batch, vectors)]
        ok, bad = upload_documents(search_client, docs, sleep=sleep)
        checkpoint.done_ids.update(ok)
        checkpoint.save()
        uploaded += len(ok)
        failed.update(bad)
        log.info("batch %d-%d: %d uploaded, %d failed (%d/%d done)", start + 1, start + len(batch),
                 len(ok), len(bad), summary["skipped_from_checkpoint"] + uploaded, len(wines))

    summary.update(uploaded=uploaded, failed=len(failed), failed_ids=sorted(failed)[:20],
                   checkpoint=str(checkpoint_path))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)

    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env")
    settings = Settings.from_env()

    index_client = search_client = embedder = None
    if not args.dry_run:
        from azure.core.credentials import AzureKeyCredential
        from azure.search.documents import SearchClient
        from azure.search.documents.indexes import SearchIndexClient
        from openai import OpenAI

        if not settings.search_api_key or not settings.openai_api_key:
            log.error("SEARCH_API_KEY and OPENAI_API_KEY must be set (see .env.example)")
            return 2
        index_name = args.index or settings.hybrid_index_name
        credential = AzureKeyCredential(settings.search_api_key)
        index_client = SearchIndexClient(endpoint=settings.search_endpoint, credential=credential)
        search_client = SearchClient(endpoint=settings.search_endpoint, index_name=index_name, credential=credential)
        if settings.embedding_deployment:
            openai_client = OpenAI(base_url=settings.openai_base_url, api_key=settings.openai_api_key)
            embedder = Embedder(openai_client, settings.embedding_deployment, settings.embedding_dimensions)
        log.info("target: %s / index '%s', embeddings: %s (%d dims)", settings.search_endpoint, index_name,
                 settings.embedding_deployment, settings.embedding_dimensions)

    try:
        summary = run(args, settings, index_client=index_client, search_client=search_client, embedder=embedder)
    except IngestError as exc:
        log.error("%s", exc)
        return 1
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if not summary.get("failed") else 1


if __name__ == "__main__":
    sys.exit(main())
