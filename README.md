# Offline RAG Assistant

[![CI](https://github.com/Amad-F/offline-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/Amad-F/offline-rag-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A document Q&A assistant that runs entirely on a normal office laptop: no GPU, no cloud API, no data leaving the building. You point it at a folder of policies, reports and slide decks, and it answers questions with the exact figures and tells you which file they came from.

![The chat page](docs/chat.png)

<sub>A real run on the bundled sample documents: phi4-mini through Ollama on a Google Colab GPU runtime, answers unedited. Each answer names its source file, and the passages it was based on can be expanded underneath. The GPU is why the timings are well under a second; on the CPU-only laptops the assistant was built for, the first words arrive within a few seconds and the full answer streams in after that.</sub>

## Background

I built this at atomcamp after spending two days shadowing the senior leadership team of a large public children's hospital in Lahore. A lot of their day went on looking things up: procurement thresholds, HR rules, what the governing act says about a committee, the state of a building. The information existed, but it was spread across Word files and PDFs that nobody had time to search.

The constraints shaped every decision:

- **Their laptops had 8 GB of RAM and integrated graphics.** That rules out most open models and anything that loads a large embedding model.
- **Hospital records can't go to a third-party API.** Everything, including the language model, has to run locally.
- **It had to be easy to start.** A one-click launcher on Windows, or one `docker compose up`.

I built it in February 2026 and piloted it with the leadership team on their own documents. It was developed in a private atomcamp repository and uploaded here later (December 2026) as a clean copy without any hospital data, which is why the history starts with a single commit. The real hospital documents are not in this repo: `sample_data/` contains four fictional policy documents for an invented hospital so you can try it straight away.

## How it works

```mermaid
flowchart LR
    A[Documents<br/>docx / pdf / pptx / txt / md] --> B[Extract text<br/>incl. Word tables]
    B --> C[Chunk<br/>800 chars, 120 overlap]
    C --> D[Embed<br/>all-MiniLM-L6-v2]
    D --> E[(LanceDB<br/>on disk)]
    Q[Question] --> V[Vector search]
    Q --> K[BM25 keyword search]
    E --> V
    C --> K
    V --> F[Reciprocal rank fusion]
    K --> F
    F --> P[Top 4 passages + prompt]
    P --> L[Phi-4 Mini via Ollama]
    L --> R[Answer + source file]
```

A few details that took some iteration:

- **Hybrid retrieval.** Embeddings handle paraphrased questions well ("how long is maternity leave?") but are unreliable on exact tokens like "3,000,000", committee names or clause numbers, which are exactly what managers ask about. BM25 is the opposite. The assistant runs both and merges the rankings with reciprocal rank fusion, so neither weakness decides the answer.
- **Incremental indexing.** Re-embedding every document on each upload would be slow on a CPU-only laptop. The indexer compares file modification times and only embeds new or changed files; chunks from deleted files are dropped. Uploads are indexed in the background, and an upload that arrives mid-run triggers another pass so nothing is missed.
- **Streaming answers.** On a CPU a full answer takes a while to generate, but the first words are ready within seconds. The backend streams tokens from Ollama to the browser as newline-delimited JSON, so the answer appears as it's written. The retrieved passages are sent first and can be expanded under each answer, so you can check exactly what the model was given.
- **Small models on purpose.** `all-MiniLM-L6-v2` (about 90 MB) for embeddings and Phi-4 Mini (about 2.5 GB, quantised) for generation fit in 8 GB alongside Windows and a browser.
- **Answer only from the documents.** The system prompt separates greetings, off-topic questions, questions the documents don't cover (it says so instead of guessing) and answerable questions (direct answer plus the source file).
- **Nothing loads from the internet.** The chat page is a single HTML file with its own CSS and inline SVG icons (no CDN fonts, frameworks or icon sets), and the Docker image bakes in the embedding model, so the whole thing works on an air-gapped machine once the Ollama model has been pulled.
- **Word tables are indexed.** Thresholds and approval limits usually live in tables, which naive `.docx` parsing skips.

## Running it

You need [Ollama](https://ollama.com/download) installed for the local model.

### Windows (one click)

Double-click `launch.bat`. The first run creates a virtual environment, installs dependencies, downloads Phi-4 Mini, indexes `sample_data/` and opens the chat page at http://localhost:8000.

### Manually

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

ollama pull phi4-mini
python -m app.indexer                # builds ./vector_db from ./sample_data (optional: the server also does this on first start)
uvicorn app.server:app --port 8000   # then open http://localhost:8000
```

To use your own documents, set `DATA_DIR` (see `.env.example`) or upload files from the sidebar in the chat page. Subfolders are included, and answers cite files by their path inside the folder (`HR/leave_policy.docx`). All settings, including the model names, chunk size and number of passages, are environment variables.

### Docker

```bash
docker compose up --build
```

This starts Ollama, pulls the model once into a volume, builds the app with the embedding model baked into the image, indexes the sample documents and serves the UI on port 8000. Change the volume in `docker-compose.yml` to point at your own folder.

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Chat page |
| `POST` | `/ask/stream` | Same request as `/ask`; streams newline-delimited JSON: the retrieved passages first, then the answer token by token, then the time taken |
| `POST` | `/ask` | `{"prompt": "...", "history": [...]}` → the whole answer at once, with source files, retrieved passages and time taken |
| `POST` | `/upload` | Multipart file upload; the file is saved to `DATA_DIR` and indexed in the background |
| `GET` | `/indexing-status` | Progress of the current indexing run |
| `GET` | `/documents` | Files currently in the index |
| `GET` | `/health` | Model names and number of indexed chunks |

Interactive docs are at `/docs` while the server is running.

There is no login, so the server only listens on localhost (`launch.bat` binds to `127.0.0.1`, and Docker publishes the port on `127.0.0.1` only). Cross-origin requests are off by default: otherwise any website open in the same browser could query the API and read the documents. The original brief included embedding the assistant in an internal dashboard, so `CORS_ORIGINS` can list that one origin.

## Evaluating retrieval

`eval/questions.jsonl` has 30 questions about the sample documents, each with the file and a short phrase the correct passage must contain. Six of them are tagged `exact` because the question itself contains a figure, acronym or committee name taken from the documents ("Who can approve a purchase worth 250,000?"), which is where vector search is expected to be weakest, and the script reports hit@k for those separately. Counting a hit only when the retrieved chunk contains the answer phrase is much stricter than "found the right document", which would be meaningless with four files.

```bash
python -m eval.run_eval                  # keyword vs vector vs hybrid, top 4
python -m eval.run_eval --show-misses    # list the questions each mode got wrong
python -m eval.run_eval --modes keyword  # no model download needed
```

It reports hit@1, hit@k and mean reciprocal rank for each mode as a Markdown table. CI runs it twice with `--min-hit-at-k 0.9`: the keyword-only mode in the test job, and all three modes inside the Docker image with networking switched off, on the same embedding model the app uses. A change that hurts chunking, tokenisation or retrieval fails the build.

Results on the sample set (30 questions, 32 chunks, top 4, `all-MiniLM-L6-v2` embeddings):

| Retrieval | hit@1 | hit@4 | MRR |
|---|---|---|---|
| BM25 only | 93% | 100% | 0.96 |
| Vector only | 83% | 93% | 0.88 |
| Hybrid (RRF) | 90% | 100% | 0.94 |

| Retrieval | hit@4, exact-term questions (6) | hit@4, paraphrased questions (24) |
|---|---|---|
| BM25 only | 100% | 100% |
| Vector only | 100% | 92% |
| Hybrid (RRF) | 100% | 100% |

Vector search missed two questions: "Which safeguarding level do clinical staff need?" and "How quickly must a serious incident be reported?". In both, the passage that answers the question shares a specific term with it ("safeguarding", "serious incident") inside a passage that is mostly about other things, which BM25 picks up and embeddings don't. Hybrid retrieval gets all 30 into the top four. BM25 on its own also does well here because the questions and documents share vocabulary; a bigger, messier document set with more paraphrasing is where the vector side should earn its place.

## Project layout

```
app/
  config.py      settings from environment variables
  loaders.py     text extraction for docx (including tables), pdf, pptx, txt, md
  chunking.py    recursive character splitter
  indexer.py     incremental embedding into LanceDB
  jobs.py        background re-indexing (one run at a time, no lost uploads)
  retrieval.py   BM25 and reciprocal rank fusion (pure Python)
  search.py      hybrid retriever used by the API
  prompts.py     system prompt and message assembly
  llm.py         Ollama calls: streaming and non-streaming, with retries
  server.py      FastAPI app
  static/        chat UI (one self-contained HTML file, no external assets)
eval/            retrieval test set and evaluation script
sample_data/     fictional documents for trying it out
tests/           unit tests (no model download needed)
```

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

56 tests. They need no embedding model or Ollama (the retriever and the model are replaced with fakes), so CI runs them on every push in a few seconds:

| File | Tests | Covers |
|---|---|---|
| `test_utils.py` | 13 | upload filename sanitising, including `../` and Windows path tricks |
| `test_chunking.py` | 9 | size limits, overlap, nothing lost, very long words, bad arguments |
| `test_server.py` | 8 | streaming order, error events, 503 when Ollama is down, upload names and types, no CORS by default |
| `test_retrieval.py` | 7 | tokenising, BM25 ranking, reciprocal rank fusion |
| `test_llm.py` | 6 | streaming order, retries before the first token, failures before and during an answer |
| `test_prompts.py` | 5 | context labelling, history trimming by turns and by length, dropping injected system messages |
| `test_jobs.py` | 3 | an upload during indexing triggers exactly one more pass, errors don't block later runs |
| `test_loaders.py` | 3 | Markdown, text and Word files (including tables), broken files |
| `test_indexer.py` | 2 | finding files in subfolders, skipping hidden folders and Word lock files |

## Limitations and next steps

- Scanned PDFs have no text layer and are skipped; adding OCR would cover them but costs a lot of RAM.
- BM25 is rebuilt in memory after each indexing run. That's instant for a few thousand chunks but wouldn't scale to a whole document archive without a persistent full-text index.
- Small local models are less reliable than large hosted ones at following formatting instructions. `LLM_MODEL` can point at any larger Ollama model if the hardware allows it.

## License

MIT
