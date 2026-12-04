"""FastAPI backend. Serves the chat page and the JSON API.

Run:  uvicorn app.server:app --port 8000
Then open http://localhost:8000
"""

import json
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import config
from .indexer import build_index
from .llm import LLMError, complete, stream
from .prompts import build_messages
from .search import HybridRetriever
from .utils import safe_filename

STATIC = Path(__file__).parent / "static"

retriever = HybridRetriever()
index_lock = threading.Lock()
index_status = {"status": "idle", "progress": 100, "message": ""}
rerun_requested = False


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        retriever.refresh()
    except Exception as exc:
        print(f"Could not open the index: {exc}")
    if not retriever.chunks:
        # First start with an empty index: build it in the background so the UI is usable straight away.
        print(f"No index found, indexing {config.DATA_DIR} in the background")
        threading.Thread(target=run_indexing, daemon=True).start()
    yield


app = FastAPI(title="Offline RAG Assistant", version="1.0.0", lifespan=lifespan)
if config.CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.CORS_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class AskRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    history: list[Message] = []


class Source(BaseModel):
    source: str
    chunk_id: int
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    passages: list[Source]
    processing_time: float


def run_indexing() -> None:
    """Sync the index with the data folder. Safe to call while a run is already going."""
    global rerun_requested
    rerun_requested = True
    if not index_lock.acquire(blocking=False):
        return  # the run in progress will loop once more and pick up the new file
    try:
        while rerun_requested:
            rerun_requested = False
            index_status.update(status="indexing", progress=0, message="")
            build_index(progress=lambda pct: index_status.update(progress=pct))
            retriever.refresh()
        index_status.update(status="idle", progress=100)
    except Exception as exc:
        index_status.update(status="error", message=str(exc))
    finally:
        index_lock.release()


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": config.LLM_MODEL,
        "embedding_model": config.EMBED_MODEL,
        "chunks_indexed": len(retriever.chunks),
    }


@app.get("/documents")
def documents():
    return {"documents": retriever.sources}


@app.post("/upload")
def upload(background: BackgroundTasks, file: UploadFile = File(...)):
    name = safe_filename(file.filename, config.SUPPORTED_EXTENSIONS)
    if name is None:
        allowed = ", ".join(config.SUPPORTED_EXTENSIONS)
        raise HTTPException(status_code=400, detail=f"Unsupported file. Allowed types: {allowed}")

    data = file.file.read(config.MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File is larger than {config.MAX_UPLOAD_MB} MB")

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    (config.DATA_DIR / name).write_bytes(data)

    index_status.update(status="indexing", progress=0, message="")
    background.add_task(run_indexing)
    return {"status": "accepted", "filename": name}


@app.get("/indexing-status")
def indexing_status():
    return index_status


def prepare(req: AskRequest) -> tuple[list[dict], list[dict]]:
    chunks = retriever.search(req.prompt)
    messages = build_messages(req.prompt, chunks, [m.model_dump() for m in req.history], org=config.ORG_NAME)
    return chunks, messages


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """Whole answer as one JSON response. Handy for scripts and other clients."""
    # Plain `def` (not async) so FastAPI runs the blocking embedding and LLM calls in a worker thread.
    start = time.perf_counter()
    chunks, messages = prepare(req)
    try:
        answer = complete(messages)
    except LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return AskResponse(
        answer=answer,
        sources=sorted({c["source"] for c in chunks}),
        passages=[Source(**c) for c in chunks],
        processing_time=round(time.perf_counter() - start, 2),
    )


@app.post("/ask/stream")
def ask_stream(req: AskRequest):
    """Streams the answer as newline-delimited JSON events, which is what the chat page uses.

    {"type": "sources", "sources": [...], "passages": [...]}   sent first, before generation starts
    {"type": "token", "text": "..."}                           repeated as the model writes
    {"type": "done", "processing_time": 3.2}                   or {"type": "error", "message": "..."}
    """
    start = time.perf_counter()
    chunks, messages = prepare(req)

    def events():
        def line(obj: dict) -> str:
            return json.dumps(obj, ensure_ascii=False) + "\n"

        yield line({"type": "sources", "sources": sorted({c["source"] for c in chunks}), "passages": chunks})
        try:
            for text in stream(messages):
                yield line({"type": "token", "text": text})
        except LLMError as exc:
            yield line({"type": "error", "message": str(exc)})
            return
        yield line({"type": "done", "processing_time": round(time.perf_counter() - start, 2)})

    return StreamingResponse(events(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache"})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
