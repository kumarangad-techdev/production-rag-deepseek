"""Streamlit Community Cloud interface for DocMind."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import streamlit as st

from docmind.chunking import CHUNK_PROFILES
from docmind.config import Settings
from docmind.embeddings import SentenceTransformerEmbedder
from docmind.exceptions import DocMindError
from docmind.generation import GeminiGenerator
from docmind.ingestion import ingest_file
from docmind.rag import RagService
from docmind.retrieval import VectorRetriever
from docmind.vector_store import VectorStore


SECRET_ENV_NAMES = (
    "ZILLIZ_URI",
    "ZILLIZ_TOKEN",
    "DOCMIND_COLLECTION",
    "DOCMIND_EMBEDDING_MODEL",
    "DOCMIND_DEVICE",
    "DOCMIND_BATCH_SIZE",
    "DOCMIND_RERANKER_ENABLED",
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "GEMINI_TEMPERATURE",
    "GEMINI_MAX_OUTPUT_TOKENS",
    "GEMINI_TIMEOUT_MS",
)


def _apply_streamlit_secrets() -> list[str]:
    applied: list[str] = []
    try:
        secrets = st.secrets
    except Exception:
        return applied

    for name in SECRET_ENV_NAMES:
        try:
            value = secrets.get(name)
        except Exception:
            value = None
        if value is not None:
            os.environ[name] = str(value)
            applied.append(name)
    return applied


@st.cache_resource
def load_embedder(model_name: str, device: str, batch_size: int) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(model_name, device=device, batch_size=batch_size)


@st.cache_resource
def load_store(collection_name: str, uri: str | None, token: str | None) -> VectorStore:
    return VectorStore(collection_name, uri=uri, token=token)


@st.cache_resource
def load_generator(settings: Settings) -> GeminiGenerator:
    return GeminiGenerator(settings)


def _profile(name: str, settings: Settings):
    if name == "default":
        from docmind.models import ChunkConfig

        return ChunkConfig("default", settings.chunk_size, settings.chunk_overlap)
    return next(profile for profile in CHUNK_PROFILES if profile.name == name)


def main() -> None:
    st.set_page_config(page_title="DocMind", page_icon="📄", layout="wide")
    st.title("DocMind")
    st.caption("Upload documents, ingest them into Zilliz, and ask grounded questions.")

    applied_secrets = _apply_streamlit_secrets()
    try:
        settings = Settings.from_env()
        settings.validate_for_generation()
    except (DocMindError, ValueError) as exc:
        st.error(str(exc))
        st.info("Configure ZILLIZ_URI, ZILLIZ_TOKEN, and GEMINI_API_KEY in Streamlit Secrets.")
        st.stop()

    if not settings.zilliz_uri or not settings.zilliz_token:
        st.error("ZILLIZ_URI and ZILLIZ_TOKEN are required.")
        st.stop()

    log_placeholder = st.empty()
    logs: list[str] = []

    def log(message: str) -> None:
        logs.append(message)
        log_placeholder.info("\n".join(logs))

    with st.sidebar:
        st.subheader("Status")
        st.write(f"Secrets loaded: {len(applied_secrets)}")
        st.write(f"Collection: `{settings.collection_name}`")
        st.write(f"Embedding model: `{settings.embedding_model}`")
        st.write(f"Generation model: `{settings.gemini_model}`")

    tab_ingest, tab_ask = st.tabs(["Ingest PDF", "Ask"])

    with tab_ingest:
        uploaded = st.file_uploader(
            "Upload a PDF, DOCX, or TXT file",
            type=["pdf", "docx", "txt"],
        )
        profile_name = st.selectbox(
            "Chunk profile",
            ["default", "small", "medium", "large"],
            index=2,
        )

        if uploaded and st.button("Ingest document", type="primary"):
            suffix = Path(uploaded.name).suffix.lower()
            if suffix not in {".pdf", ".docx", ".txt"}:
                st.error("Unsupported file type.")
            else:
                try:
                    with tempfile.TemporaryDirectory() as temp_directory:
                        temp_path = Path(temp_directory) / uploaded.name
                        temp_path.write_bytes(uploaded.getvalue())

                        log(f"Loading embedding model: {settings.embedding_model}")
                        embedder = load_embedder(
                            settings.embedding_model,
                            settings.device,
                            settings.batch_size,
                        )
                        store = load_store(
                            settings.collection_name,
                            settings.zilliz_uri,
                            settings.zilliz_token,
                        )
                        log("Parsing, chunking, and embedding document...")
                        result = ingest_file(
                            temp_path,
                            store=store,
                            embedder=embedder,
                            profile=_profile(profile_name, settings),
                            max_file_mb=settings.max_file_mb,
                        )
                        log(
                            f"Ingested {result.file_name}: {result.chunk_count} chunks "
                            f"(collection total={result.collection_count})."
                        )
                        st.success(
                            f"Indexed {result.file_name}: {result.chunk_count} chunks "
                            f"(profile={profile_name})."
                        )
                except Exception as exc:
                    log(f"Ingestion failed: {type(exc).__name__}: {exc}")
                    st.error(str(exc))

    with tab_ask:
        question = st.text_input("Ask a question")
        top_k = st.slider("Top-K chunks", min_value=1, max_value=10, value=settings.retrieval_top_k)
        profile_name = st.selectbox(
            "Retrieved chunk profile",
            ["default", "small", "medium", "large"],
            index=["default", "small", "medium", "large"].index(
                settings.active_chunk_profile
                if settings.active_chunk_profile in {"default", "small", "medium", "large"}
                else "medium"
            ),
            key="ask_profile",
        )

        if st.button("Ask DocMind", type="primary") and question.strip():
            try:
                log("Loading embedding model...")
                embedder = load_embedder(
                    settings.embedding_model,
                    settings.device,
                    settings.batch_size,
                )
                store = load_store(
                    settings.collection_name,
                    settings.zilliz_uri,
                    settings.zilliz_token,
                )
                generator = load_generator(settings)
                reranker = None
                if settings.reranker_enabled:
                    from docmind.reranking import CrossEncoderReranker

                    reranker = CrossEncoderReranker(settings.reranker_model, settings.device)

                retriever = VectorRetriever(
                    store,
                    embedder,
                    reranker=reranker,
                    candidate_k=settings.retrieval_candidate_k,
                )
                statuses: list[str] = []
                service = RagService(
                    retriever,
                    generator,
                    profile_name=profile_name,
                    top_k=top_k,
                    min_score=settings.min_relevance_score,
                    on_status=statuses.append,
                )
                log("Retrieving relevant document chunks...")
                response = service.ask(question)
                log("Retrieval and generation complete.")
                for status in statuses:
                    log(status)

                st.subheader("Answer")
                st.write(response.answer)
                st.subheader("Citations")
                if response.sources:
                    for source in response.sources:
                        st.markdown(
                            f"**[{source.citation_number}] {source.file_name} — {source.location}** "
                            f"(score={source.score:.3f})"
                        )
                else:
                    st.caption("No citations.")
                st.caption(
                    f"model={response.model or settings.gemini_model}; "
                    f"retrieval_ms={response.retrieval_ms:.0f}; "
                    f"generation_ms={response.generation_ms:.0f}; "
                    f"total_ms={response.total_ms:.0f}"
                )
            except Exception as exc:
                log(f"Question failed: {type(exc).__name__}: {exc}")
                st.error(str(exc))


if __name__ == "__main__":
    main()
