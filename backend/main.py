"""
BİLGEM AI v3.0 — Asenkron FastAPI Ana Uygulaması.

Hem REST + SSE streaming API uç noktalarını hem de `/frontend` altındaki
modern karanlık tema web arayüzünü tek sunucudan servis eder.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.bilge_engine import BilgeEngine
from backend.config import PROJECT_ROOT, settings
from backend.document_store import DocumentStore
from backend.schemas import (
    AddTextRequest,
    ChatRequest,
    ChatResponse,
    DocumentListResponse,
    DocumentSourceInfo,
    HealthResponse,
)
from backend.tools import get_tr_date_str, get_tr_time_str

# Tekil (singleton) belge deposu ve BİLGE çekirdek motoru
document_store = DocumentStore()
bilge_engine = BilgeEngine(document_store)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Uygulama başlangıcında BİLGE motorunu ve başlangıç indeksini hazırlar."""
    bilge_engine.initialize()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="TÜBİTAK BILGEM-AI/Bilge-embedding-1B tabanlı asenkron Türkçe RAG ve Streaming AI Asistanı",
    lifespan=lifespan,
)

# CORS ayarları (.env üzerinden yapılandırılır)
origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Frontend statik dosyalarını bağla
FRONTEND_DIR = PROJECT_ROOT / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_frontend():
    """Ana sayfada modern web arayüzünü (frontend/index.html) sunar."""
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend dosyası bulunamadı.")
    return FileResponse(str(index_file))


@app.get("/api/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Sistemin çalışma durumunu, aktif BİLGE motorunu ve VRAM özetini döndürür."""
    if bilge_engine.embedder is None:
        bilge_engine.initialize()
    sources = document_store.list_sources()
    return HealthResponse(
        status="ok",
        engine_mode=bilge_engine.engine_mode,
        engine_label=bilge_engine.engine_label,
        device=bilge_engine.device,
        vram_status=bilge_engine.get_vram_status(),
        total_chunks=len(document_store.chunks),
        total_sources=len(sources),
        config=settings.safe_public_dict(),
        server_time_tr=f"{get_tr_date_str()} {get_tr_time_str()}",
    )


@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest) -> ChatResponse:
    """Tek JSON yanıtı döndüren asenkron sohbet uç noktası."""
    if bilge_engine.embedder is None:
        bilge_engine.initialize()

    cleaned = (req.message or "").strip()
    if not cleaned:
        raise HTTPException(status_code=422, detail="Mesaj boş olamaz.")
    if len(cleaned) > settings.max_message_chars:
        raise HTTPException(
            status_code=422,
            detail=f"Mesaj en fazla {settings.max_message_chars} karakter olabilir.",
        )

    try:
        return await bilge_engine.chat(
            message=cleaned,
            top_k=req.top_k,
            min_score=req.min_score,
            use_web=req.use_web,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/api/chat/stream")
async def chat_stream_endpoint(req: ChatRequest) -> StreamingResponse:
    """
    Aşama durumlarını (Embedding -> Retrieval -> Generation) ve yanıt token'larını
    gerçek zamanlı Server-Sent Events (SSE) akışı olarak iletir.
    """
    if bilge_engine.embedder is None:
        bilge_engine.initialize()

    cleaned = (req.message or "").strip()
    if not cleaned:
        raise HTTPException(status_code=422, detail="Mesaj boş olamaz.")
    if len(cleaned) > settings.max_message_chars:
        raise HTTPException(
            status_code=422,
            detail=f"Mesaj en fazla {settings.max_message_chars} karakter olabilir.",
        )

    return StreamingResponse(
        bilge_engine.stream_chat(
            message=cleaned,
            top_k=req.top_k,
            min_score=req.min_score,
            use_web=req.use_web,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/documents", response_model=DocumentListResponse)
async def list_documents() -> DocumentListResponse:
    """Bilgi havuzunda indekslenmiş tüm kaynakları listeler."""
    raw = document_store.list_sources()
    return DocumentListResponse(
        total_sources=len(raw),
        total_chunks=len(document_store.chunks),
        sources=[DocumentSourceInfo(**item) for item in raw],
        embedding_ready=not document_store.is_dirty,
    )


@app.post("/api/documents/text")
async def add_document_text(req: AddTextRequest):
    """Elle yapıştırılan metni parçalara bölerek bilgi havuzuna ekler."""
    if bilge_engine.embedder is None:
        bilge_engine.initialize()
    added = document_store.add_text(req.text, source_name=req.source_name)
    if added == 0:
        raise HTTPException(status_code=422, detail="Eklenecek geçerli metin bulunamadı.")
    bilge_engine.ensure_index()
    return {
        "status": "ok",
        "source": req.source_name,
        "added_chunks": added,
        "total_chunks": len(document_store.chunks),
    }


@app.post("/api/documents/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    """Birden fazla belgeyi (TXT, MD, CSV, PDF, DOCX) okur, parçalar ve indeksler."""
    if bilge_engine.embedder is None:
        bilge_engine.initialize()

    if not files:
        raise HTTPException(status_code=422, detail="En az bir dosya seçilmelidir.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    processed = []
    errors = []
    total_added = 0

    for up in files:
        filename = up.filename or "adsiz.txt"
        raw = await up.read()
        if len(raw) > max_bytes:
            errors.append(
                f"{filename}: Dosya boyutu {settings.max_upload_mb} MB sınırını aşıyor."
            )
            continue
        try:
            clean_name, count = document_store.add_file_bytes(filename, raw)
            processed.append({"file": clean_name, "chunks": count})
            total_added += count
        except Exception as exc:
            errors.append(f"{filename}: {exc}")

    if total_added > 0:
        bilge_engine.ensure_index()

    if not processed and errors:
        raise HTTPException(status_code=400, detail=" | ".join(errors))

    return {
        "status": "ok",
        "processed": processed,
        "total_added_chunks": total_added,
        "total_chunks": len(document_store.chunks),
        "errors": errors,
    }


@app.delete("/api/documents/{source_name}")
async def delete_document(source_name: str):
    """Seçilen kaynağa ait tüm parçaları bilgi havuzundan kaldırır."""
    removed = document_store.delete_source(source_name)
    if removed == 0:
        raise HTTPException(status_code=404, detail=f"'{source_name}' kaynağı bulunamadı.")
    bilge_engine.ensure_index()
    return {
        "status": "ok",
        "deleted_source": source_name,
        "removed_chunks": removed,
        "total_chunks": len(document_store.chunks),
    }


@app.post("/api/documents/reset")
async def reset_documents():
    """Bilgi havuzunu başlangıç örnek belgelerine sıfırlar."""
    document_store.reset_to_defaults()
    bilge_engine.ensure_index()
    return {
        "status": "ok",
        "total_chunks": len(document_store.chunks),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host=settings.host, port=settings.port, reload=False)
