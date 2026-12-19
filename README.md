# DocMind

DocMind is a document Q&A project. This repository currently implements **Phase 1 and Phase 2**: PDF/DOCX/TXT parsing, recursive chunking, local embeddings, persistent local Qdrant indexing, vector-only retrieval, and grounded DeepSeek answers with inline citations. Hybrid search, reranking, memory, FastAPI, and Streamlit are later phases.

## Phase 1 setup (Windows PowerShell)

Install Python 3.11 first and make sure `python --version` works in a new terminal. Then run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

The first actual indexing run downloads the embedding model from Hugging Face. The default `BAAI/bge-m3` supports multilingual text and is larger/slower on CPU. For English-only documents and smaller local resource use, set `DOCMIND_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5` in `.env`.

The embedding models run locally. Phase 1 needs no API key; Phase 2 sends the question and retrieved text to DeepSeek's external API. Put a newly rotated key and a currently supported model ID in your local `.env`; never commit either value.

## Parse and inspect chunks

There is a fictional, non-sensitive smoke-test file at `examples/sample.txt`. You can also pass your own file/folder path directly:

```powershell
python -m docmind.cli ingest examples/sample.txt --dry-run --profile medium
python -m docmind.cli chunk-stats examples/sample.txt --all-profiles
```

The three built-in profiles use character counts, not tokenizer tokens:

| Profile | Chunk size | Overlap |
| --- | ---: | ---: |
| small | 600 chars | 90 chars |
| medium | 1,000 chars | 150 chars |
| large | 1,400 chars | 210 chars |

The splitter prefers paragraph, line, sentence, and then word boundaries. It does not merge PDF pages, so each PDF chunk retains one exact 1-based page number. DOCX/TXT files do not have stable page numbers; their metadata carries paragraph/table locations instead. Scanned PDFs need OCR and currently return a clear error.

PDF parsing uses `pypdf` (BSD-3-Clause). This keeps the demo's PDF dependency permissively licensed; PyMuPDF is dual-licensed under AGPL-3.0 or a commercial license, which needs a separate distribution decision.

## Compare chunk profiles using your own labels

Chunk count and average size are useful diagnostics but do not establish retrieval quality. To compare retrieval, create `eval/chunk_queries.jsonl` with questions whose evidence location you have checked manually. Use one JSON object per line:

```json
{"query":"Put a real question here","relevant_file":"your-file.pdf","relevant_page":3}
{"query":"Another real question","relevant_file":"your-notes.docx","relevant_paragraph":7}
{"query":"A question answered by a table","relevant_file":"your-notes.docx","relevant_location":"table 1, row 2"}
```

An illustrative label file for the smoke-test document is `eval/chunk_queries.example.jsonl`. Its results only verify that the comparison command runs; they are not representative evaluation results. For your project measurements, replace the example labels with questions and locations you checked against your own documents. PDF pages are 1-based. DOCX paragraph numbers count paragraph blocks in document order; table rows can be labelled with `relevant_location`. Then run:

```powershell
python -m docmind.cli compare-chunks examples/sample.txt --queries eval/chunk_queries.example.jsonl --top-k 5
```

This reports measured vector-only Hit@5 and MRR@5 for all three profiles. It does not print fabricated scores or pick a winner when there are no labels. Review the retrieved evidence and use the best observed profile for indexing.

## Index documents

After choosing a profile from your own documents and labels, index it. For a smoke test, the example document can be indexed with:

```powershell
python -m docmind.cli ingest examples/sample.txt --profile medium
```

Replace `medium` with `small` or `large` if your measured results support that choice. Qdrant data persists under `data/qdrant/`. One profile is kept per file; re-ingesting that file replaces its earlier chunks. Qdrant local mode is for this single-process development stage; Phase 7 will move the project to Docker Compose.

## Ask a grounded question (Phase 2)

Set `DEEPSEEK_API_KEY` and `DEEPSEEK_MODEL` in `.env`. The model name has no code default and should match the current ID in DeepSeek's documentation or account dashboard. The configured `DEEPSEEK_BASE_URL` defaults to `https://api.deepseek.com`.

```powershell
python -m docmind.cli ask "Where does DocMind store its local index?" --profile medium
```

Pass the same `--profile` used by `ingest`, or set `DOCMIND_ACTIVE_CHUNK_PROFILE` to that profile. Phase 2 uses vector-only search and returns up to five chunks by default. A response with no citations or invented citation numbers is replaced with the not-found answer. The optional `DOCMIND_MIN_RELEVANCE_SCORE` is unset by default because a useful threshold needs calibration against your documents.

## Tests

The unit tests use fake vectors and an in-memory Qdrant instance; they do not download BGE-M3 or call an external API:

```powershell
pytest -q
```

## Privacy

Phase 1 parsing, embedding, and indexing happen locally. Phase 2 sends the user's question and retrieved document excerpts to DeepSeek's external server. Use public or dummy documents; do not send confidential material. Scanned PDFs, exact DOCX/TXT page citations, and multi-process local indexing are current limitations. A grounded prompt and valid citation IDs reduce errors, but do not mathematically guarantee each cited claim is supported; later evaluation measures that.
