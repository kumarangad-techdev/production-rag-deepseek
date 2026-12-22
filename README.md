# DocMind

DocMind is a document Q&A project with PDF/DOCX/TXT parsing, recursive chunking, local BGE-M3 embeddings, Zilliz Cloud hybrid search (dense vectors + BM25 with RRF), local cross-encoder reranking, and grounded Gemini answers with inline citations. Gemini responses stream to the terminal. A labelled RAGAS benchmark measures faithfulness, response relevancy, context precision, and context recall.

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

The BGE-M3 embedding model and cross-encoder reranker run locally. Add the Zilliz Cloud endpoint and token to `.env`; DocMind uses the `rag_system_hybrid` collection for dense and BM25 search. The project keeps the earlier `rag_system` collection untouched. Gemini answers and RAGAS scoring need `GEMINI_API_KEY`; those calls send the question and retrieved text to Google's Gemini API. Never commit credentials. The default generation model is `gemini-3.8-flash`.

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

Replace `medium` with `small` or `large` if your measured results support that choice. The first hybrid ingest creates `rag_system_hybrid` with dense and BM25 indexes. Re-ingest each document you want to search there; the earlier `rag_system` collection is left unchanged. One profile is kept per file; re-ingesting that file replaces its earlier chunks.

## Ask a grounded question

Set `GEMINI_API_KEY` in `.env`. `GEMINI_MODEL` defaults to `gemini-3.5-flash-lite`; set it to another currently supported Gemini model ID if needed.

```powershell
python -m docmind.cli ask "Where does DocMind store its local index?" --profile medium
```

Pass the same `--profile` used by `ingest`, or set `DOCMIND_ACTIVE_CHUNK_PROFILE` to that profile. Hybrid retrieval fuses semantic and keyword matches with RRF, then the cross-encoder reranks up to 20 candidates and sends the top five to Gemini. Answers stream by default; use `--no-stream` to wait for the complete answer. The first ask may download the reranker model; set `DOCMIND_RERANKER_ENABLED=false` to disable reranking. A response with no citations or invented citation numbers is replaced with the not-found answer. The optional `DOCMIND_MIN_RELEVANCE_SCORE` is unset by default because a useful hybrid-score threshold needs calibration against your documents.

## Evaluate answer quality with RAGAS

`eval/rag_questions.example.jsonl` contains a small manually labelled benchmark based on the public sample document. Each row has a question, a reference answer, and a relevant evidence snippet. Run it against the configured Zilliz collection:

```powershell
python -m docmind.cli ragas-eval --queries eval/rag_questions.example.jsonl
```

The command reports per-question `faithfulness`, `response_relevancy`, `context_precision`, and `context_recall` scores and writes a CSV to `eval/results/ragas_latest.csv`. It also reports whether retrieval returned the labelled evidence snippet. RAGAS scores are measurements for this benchmark; they do not establish universal 100% accuracy. The evaluator uses Gemini and Google embeddings, so benchmark questions, references, generated answers, and retrieved chunks are sent to Google's API.

### Run from VS Code

Open `main.py` and click **Run Python File**. It prompts for a question in the integrated terminal. Or choose **DocMind: Ask a question** under **Run and Debug** and press F5. Both use the project `.venv` and load settings from the root `.env` file.

## Streamlit Community Cloud

1. Push this repository to GitHub and open Streamlit Community Cloud.
2. Create a new app with the repository, branch, and main file `app.py`.
3. Open **App settings > Secrets** and add values from `.streamlit/secrets.toml.example`.
4. Set at least `ZILLIZ_URI`, `ZILLIZ_TOKEN`, and `GEMINI_API_KEY`.
5. Deploy. Use the **Ingest PDF** tab to upload/index a document, then use **Ask**.

Do not commit `.streamlit/secrets.toml` or API credentials. Streamlit Community Cloud resources can be
limited; BGE-M3 is a large CPU model and may require a paid/higher-memory instance or a smaller
embedding model. The reranker is disabled by default.

## Tests

The unit tests use fake vectors and an in-memory store; they do not download BGE-M3 or call an external API:

```powershell
pytest -q
```

## Privacy

Parsing, BGE-M3 embeddings, and cross-encoder reranking happen on your machine. Document chunks and vectors are uploaded to Zilliz Cloud. Answer generation and RAGAS scoring send questions, references, generated answers, and retrieved text to Google's external Gemini API; RAGAS response-relevancy embeddings reuse local BGE-M3. Google says content submitted on the AI Studio Free Tier may be used to improve its products, so use public or dummy documents and do not send confidential material. Scanned PDFs, exact DOCX/TXT page citations, and multi-process local indexing are current limitations. A grounded prompt and valid citation IDs reduce errors, but do not mathematically guarantee each cited claim is supported; RAGAS helps measure the behavior on a labelled benchmark.
