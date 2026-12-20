"""Commands for ingestion, chunk analysis, and Gemini-backed document Q&A."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from docmind.chunk_experiment import (
    collect_documents,
    compare_profiles,
    load_gold_queries,
)
from docmind.chunking import CHUNK_PROFILES
from docmind.config import Settings
from docmind.embeddings import SentenceTransformerEmbedder
from docmind.exceptions import DocMindError
from docmind.generation import GeminiGenerator
from docmind.ingestion import ingest_file, make_chunks
from docmind.loaders import SUPPORTED_EXTENSIONS
from docmind.models import ChunkConfig
from docmind.rag import RagService
from docmind.retrieval import VectorRetriever
from docmind.vector_store import VectorStore


def _input_files(paths: list[str], recursive: bool) -> list[Path]:
    found: list[Path] = []
    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_dir():
            iterator = path.rglob("*") if recursive else path.glob("*")
            found.extend(
                item for item in iterator
                if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS
            )
        elif path.is_file():
            found.append(path)
        else:
            raise DocMindError(f"Input does not exist: {path}")
    result = list(dict.fromkeys(item.resolve() for item in found))
    if not result:
        raise DocMindError("No supported PDF, DOCX, or TXT files found.")
    return result


def _profiles() -> dict[str, ChunkConfig]:
    return {profile.name: profile for profile in CHUNK_PROFILES}


def _selected_profile(name: str, settings: Settings) -> ChunkConfig:
    if name == "default":
        return ChunkConfig("default", settings.chunk_size, settings.chunk_overlap)
    return _profiles()[name]


def _cmd_ingest(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    profile = _selected_profile(args.profile, settings)
    files = _input_files(args.paths, recursive=args.recursive)

    # Dry-run parses/chunks only; it does not download the embedding model.
    if args.dry_run:
        for path in files:
            chunks = make_chunks(path, profile, max_file_mb=settings.max_file_mb)
            average = sum(len(chunk.text) for chunk in chunks) / len(chunks)
            print(f"{path.name}: {len(chunks)} chunks, mean {average:.0f} chars, profile={profile.name}")
        return 0

    embedder = SentenceTransformerEmbedder(
        model_name=settings.embedding_model,
        device=settings.device,
        batch_size=settings.batch_size,
    )
    store = VectorStore(
        settings.collection_name,
        uri=settings.zilliz_uri,
        token=settings.zilliz_token,
    )
    try:
        for path in files:
            result = ingest_file(
                path,
                store=store,
                embedder=embedder,
                profile=profile,
                max_file_mb=settings.max_file_mb,
            )
            print(
                f"Indexed {result.file_name}: {result.chunk_count} chunks "
                f"({result.source_blocks} source blocks), profile={result.profile_name}; "
                f"collection total={result.collection_count}"
            )
    finally:
        store.close()
    return 0


def _cmd_chunk_stats(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    files = _input_files(args.paths, recursive=args.recursive)
    profiles = list(CHUNK_PROFILES) if args.all_profiles else [_selected_profile(args.profile, settings)]
    for path in files:
        for profile in profiles:
            chunks = make_chunks(path, profile, max_file_mb=settings.max_file_mb)
            lengths = sorted(len(chunk.text) for chunk in chunks)
            mean = sum(lengths) / len(lengths)
            median = lengths[len(lengths) // 2]
            print(
                f"{path.name:32} {profile.name:8} chunks={len(chunks):5} "
                f"mean_chars={mean:7.1f} median_chars={median:5}"
            )
    return 0


def _cmd_compare_chunks(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    documents = collect_documents(args.paths, max_file_mb=settings.max_file_mb)
    queries = load_gold_queries(args.queries)
    embedder = SentenceTransformerEmbedder(
        model_name=settings.embedding_model,
        device=settings.device,
        batch_size=settings.batch_size,
    )
    results = compare_profiles(documents, queries, embedder, top_k=args.top_k)
    print(f"Gold queries: {len(queries)} | retrieval metric: vector-only Hit@{args.top_k}, MRR@{args.top_k}")
    print(f"{'profile':10} {'chunks':>8} {'mean chars':>12} {'Hit@k':>9} {'MRR@k':>9}")
    for result in results:
        print(
            f"{result.profile:10} {result.chunk_count:8d} {result.mean_chars:12.1f} "
            f"{result.hit_at_k:9.3f} {result.mrr_at_k:9.3f}"
        )
    print("Choose a profile from these measured results and a manual sample review; there is no preset winner.")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    settings.validate_for_generation()
    store = VectorStore(
        settings.collection_name,
        uri=settings.zilliz_uri,
        token=settings.zilliz_token,
    )
    generator: GeminiGenerator | None = None
    try:
        if not store.collection_exists():
            raise DocMindError("No vector index found. Run the ingest command first.")
        embedder = SentenceTransformerEmbedder(
            model_name=settings.embedding_model,
            device=settings.device,
            batch_size=settings.batch_size,
        )
        generator = GeminiGenerator(settings)
        service = RagService(
            retriever=VectorRetriever(store, embedder),
            generator=generator,
            profile_name=args.profile or settings.active_chunk_profile,
            top_k=args.top_k or settings.retrieval_top_k,
            min_score=settings.min_relevance_score,
        )
        result = service.ask(args.question)
        print(result.answer)
        if result.sources:
            print("\nSources:")
            for source in result.sources:
                print(
                    f"[{source.citation_number}] {source.file_name}, {source.location} "
                    f"(score={source.score:.3f})"
                )
        print(
            f"\nmodel={result.model or settings.gemini_model} "
            f"prompt_tokens={result.prompt_tokens} completion_tokens={result.completion_tokens} "
            f"retrieval_ms={result.retrieval_ms:.1f} generation_ms={result.generation_ms:.1f} "
            f"total_ms={result.total_ms:.1f}"
        )
    finally:
        if generator is not None:
            generator.close()
        store.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docmind", description="DocMind Phase 1 CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Parse, chunk, embed, and index documents")
    ingest_parser.add_argument("paths", nargs="+", help="Files and/or directories")
    ingest_parser.add_argument("--profile", choices=["default", "small", "medium", "large"], default="default")
    ingest_parser.add_argument("--recursive", action="store_true", help="Walk subdirectories")
    ingest_parser.add_argument("--dry-run", action="store_true", help="Parse and chunk without model download or Zilliz writes")
    ingest_parser.set_defaults(func=_cmd_ingest)

    stats_parser = subparsers.add_parser("chunk-stats", help="Compare chunk sizes and counts without embeddings")
    stats_parser.add_argument("paths", nargs="+")
    stats_parser.add_argument("--profile", choices=["default", "small", "medium", "large"], default="default")
    stats_parser.add_argument("--all-profiles", action="store_true", help="Print small/medium/large profiles")
    stats_parser.add_argument("--recursive", action="store_true")
    stats_parser.set_defaults(func=_cmd_chunk_stats)

    compare_parser = subparsers.add_parser("compare-chunks", help="Measure chunk profiles on labelled retrieval queries")
    compare_parser.add_argument("paths", nargs="+", help="Files and/or directories used for retrieval")
    compare_parser.add_argument("--queries", required=True, help="Manually labelled JSONL query file")
    compare_parser.add_argument("--top-k", type=int, default=5)
    compare_parser.set_defaults(func=_cmd_compare_chunks)

    ask_parser = subparsers.add_parser("ask", help="Ask a question using vector retrieval and grounded Gemini answers")
    ask_parser.add_argument("question", help="Question to answer from the indexed documents")
    ask_parser.add_argument("--profile", choices=["default", "small", "medium", "large"])
    ask_parser.add_argument("--top-k", type=int)
    ask_parser.set_defaults(func=_cmd_ask)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (DocMindError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

