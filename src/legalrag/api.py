"""HTTP API. Interactive docs are at /docs."""

import logging
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from .answer import Answer, _lock, ask
from .config import settings
from .index import index_document
from .ingest import ingest_pdf, list_documents, load_document, slugify
from .ollama import OllamaError, installed_models

MAX_UPLOAD = 50 * 1024 * 1024
log = logging.getLogger(__name__)
app = FastAPI(title="Legal RAG", description="Multimodal RAG for scanned Indonesian regulations")
jobs: dict[str, str] = {}  # doc_id -> status; production replaces this with a queue


class Question(BaseModel):
    question: Annotated[str, Field(min_length=3, max_length=1000)]
    doc_id: str


@app.exception_handler(OllamaError)
def model_unavailable(_request, error: OllamaError):
    log.error("model server problem: %s", error)
    return JSONResponse(status_code=503, content={"detail": str(error)})


def require_document(doc_id: str) -> str:
    if doc_id not in list_documents():
        raise HTTPException(404, f"Unknown document {doc_id!r}")
    return doc_id


@app.get("/health")
def health():
    try:
        installed = installed_models()
    except Exception as error:  # noqa: BLE001 - any failure means the model server is unusable
        return JSONResponse(
            status_code=503, content={"status": "no model server", "detail": str(error)}
        )
    missing = [m for m in (settings.vlm_model, settings.embed_model) if m not in installed]
    status = {"status": "missing models" if missing else "ok", "missing": missing}
    return JSONResponse(status_code=503 if missing else 200, content=status)


@app.post("/ask")
def post_ask(body: Question) -> Answer:
    return ask(body.question, require_document(body.doc_id))


@app.get("/documents")
def get_documents():
    ready = [
        {"doc_id": d, "title": load_document(d).title, "status": "ready"} for d in list_documents()
    ]
    known = {d["doc_id"] for d in ready}
    return ready + [
        {"doc_id": d, "title": d, "status": s} for d, s in jobs.items() if d not in known
    ]


def _run_ingest(path: Path, doc_id: str, name: str) -> None:
    try:
        with _lock:
            log.info("processing %r as %s", name, doc_id)
            document = ingest_pdf(path, doc_id, name=name, log=log.info)
            index_document(document)
        jobs[doc_id] = "ready"
        log.info("%s is ready, %d passages", doc_id, len(document.chunks))
        for warning in document.warnings:
            log.warning("%s: %s", doc_id, warning)
    except Exception as error:
        log.exception("processing %s failed", doc_id)
        jobs[doc_id] = f"failed: {error}"
    finally:
        path.unlink(missing_ok=True)


@app.post("/documents", status_code=202)
def post_document(file: UploadFile, background: BackgroundTasks):
    content = file.file.read(MAX_UPLOAD + 1)
    if len(content) > MAX_UPLOAD:
        raise HTTPException(413, "The file is larger than 50 MB")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(415, "The file is not a PDF")
    try:
        doc_id = slugify(Path(file.filename or "").stem)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    if doc_id in list_documents() or jobs.get(doc_id) == "processing":
        raise HTTPException(409, f"Document {doc_id!r} already exists")
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temporary:
        temporary.write(content)
    jobs[doc_id] = "processing"
    background.add_task(_run_ingest, Path(temporary.name), doc_id, Path(file.filename).name)
    return {"doc_id": doc_id, "status": "processing"}


@app.get("/pages/{doc_id}/{number}")
def get_page(doc_id: str, number: int):
    path = settings.processed_dir / require_document(doc_id) / "pages" / f"{number}.jpg"
    if not path.exists():
        raise HTTPException(404, f"Page {number} does not exist")
    return FileResponse(path, media_type="image/jpeg")
