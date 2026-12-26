"""
BİLGEM AI v4.0 Pro — Asenkron FastAPI Ana Uygulaması.

Özellikler:
- Colab T4 GPU (15 GB VRAM) Pre-Load: `Bilge-embedding-1B` (CUDA FP16) + `unsloth/Qwen3-8B-bnb-4bit`
- İki Net Durum: `cuda_8b` (aktif Colab T4 Qwen3-8B) | `no_llm` (LLM bağlı değil — sıfır sahte yanıt)
- Hafif Tek-LLM Ajan Mimarisi (`backend/agent.py`): Fast-Path, birleşik soru ayrıştırıcı, RAG,
  gerçek web okuma, AST matematik, TR saat/tarih, kod doğrulayıcı/onarım, output_guard
- Üç Katmanlı İzole Hafıza (`backend/memory.py`): Çalışma Penceresi + Kalıcı Gerçekler/Kayan Özet + Semantik Geri Çağırma
- PyMuPDF (fitz) hızlı belge okuma (PDF/DOCX/TXT/MD/CSV) & Gerçek Zamanlı SSE Streaming
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.bilge_engine import ASSISTANT_MODES, BilgeEngine
from backend.config import PROJECT_ROOT, settings
from backend.document_store import PDF_ENGINE, SUPPORTED_EXTENSIONS, DocumentStore
from backend.schemas import (
    AddTextRequest,
    AttachmentPrepareResponse,
    ChatRequest,
    ChatResponse,
    DocumentListResponse,
    DocumentSourceInfo,
    HealthResponse,
    HistoryMessage,
    MemorySnapshotResponse,
)
from backend.tools import get_tr_date_str, get_tr_time_str

# Tekil belge deposu ve çekirdek motor
document_store = DocumentStore()
bilge_engine = BilgeEngine(document_store)


class MemorySyncRequest(BaseModel):
    history: List[HistoryMessage] = Field(default_factory=list)
    mode: str = Field(default="genel", pattern="^(genel|analist|kodlama|ozetleyici)$")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Sunucu açılışında çekirdek motoru ön yükler (pre-load)."""
    bilge_engine.initialize()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="TÜBİTAK Bilge-embedding-1B (CUDA FP16) + unsloth/Qwen3-8B-bnb-4bit v4.0 Pro Asistan",
    lifespan=lifespan,
)

origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = PROJECT_ROOT / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_frontend():
    """Ana sayfada 5 temalı web arayüzünü önbelleksiz sunar."""
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend dosyası bulunamadı.")
    return FileResponse(
        str(index_file),
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.get("/api/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Sistemin çalışma durumunu (`cuda_8b` | `no_llm`), VRAM bilgisini ve yapılandırmayı döndürür."""
    if not bilge_engine.models_ready:
        bilge_engine.initialize()
    sources = document_store.list_sources()
    cfg = settings.safe_public_dict()
    if bilge_engine.last_llm_error:
        cfg["last_llm_error"] = bilge_engine.last_llm_error
    return HealthResponse(
        status="ok",
        models_ready=bilge_engine.models_ready,
        embedding_ready=bilge_engine.embedder is not None,
        llm_ready=bilge_engine.llm_model is not None and bilge_engine.engine_mode == "cuda_8b",
        pdf_engine=PDF_ENGINE,
        engine_mode=bilge_engine.engine_mode,
        engine_label=bilge_engine.engine_label,
        device=bilge_engine.device,
        vram_status=bilge_engine.get_vram_status(),
        total_chunks=len(document_store.chunks),
        total_sources=len(sources),
        config=cfg,
        server_time_tr=f"{get_tr_date_str()} {get_tr_time_str()}",
    )


@app.get("/api/modes")
async def list_modes():
    """Tek tıkla seçilebilen 4 asistan modunun yapılandırmasını döndürür."""
    return {
        "modes": [
            {
                "id": cfg["id"],
                "label": cfg["label"],
                "icon": cfg["icon"],
                "description": cfg["description"],
                "temperature": cfg["temperature"],
            }
            for cfg in ASSISTANT_MODES.values()
        ]
    }


@app.get("/api/memory/{session_id}", response_model=MemorySnapshotResponse)
async def get_session_memory(session_id: str) -> MemorySnapshotResponse:
    """Belirli bir oturumun 3 katmanlı hafıza durumunu (gerçekler, tur, özet) döndürür."""
    snap = bilge_engine.memory.get_snapshot(session_id)
    return MemorySnapshotResponse(**snap)


@app.post("/api/memory/{session_id}/sync", response_model=MemorySnapshotResponse)
async def sync_session_memory(session_id: str, req: MemorySyncRequest) -> MemorySnapshotResponse:
    """İstemci `localStorage` geçmişini sunucudaki 3 katmanlı oturum hafızasıyla senkronize eder."""
    if not bilge_engine.models_ready:
        bilge_engine.initialize()
    bilge_engine.memory.sync_from_client_history(session_id, req.history, mode=req.mode)
    snap = bilge_engine.memory.get_snapshot(session_id)
    return MemorySnapshotResponse(**snap)


@app.delete("/api/memory/{session_id}")
async def clear_session_memory(session_id: str):
    """Belirli bir oturumun 3 katmanlı hafızasını tamamen sıfırlar."""
    cleared = bilge_engine.memory.clear_session(session_id)
    return {"status": "ok", "session_id": session_id, "cleared": cleared}


@app.post("/api/attachments/prepare", response_model=AttachmentPrepareResponse)
async def prepare_attachment(file: UploadFile = File(...)) -> AttachmentPrepareResponse:
    """Sohbet kutusundaki '+' butonuyla seçilen belgeyi okur ve toplu vektörleştirir."""
    if not bilge_engine.models_ready:
        bilge_engine.initialize()

    filename = Path(file.filename or "belge.txt").name
    suffix = Path(filename).suffix.lower()
    raw = await file.read()

    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(raw) > max_bytes:
        raise HTTPException(
            status_code=400,
            detail=f"Dosya boyutu {settings.max_upload_mb} MB sınırını aşıyor.",
        )

    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Desteklenmeyen dosya türü '{suffix}'. Yalnızca metin/belge formatları desteklenir: {allowed}",
        )

    try:
        clean_name, added, preview, read_ms = document_store.add_file_bytes(filename, raw)
        index_ms = bilge_engine.ensure_index()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return AttachmentPrepareResponse(
        status="ok",
        filename=clean_name,
        source_name=clean_name,
        chunks_added=added,
        total_chunks=len(document_store.chunks),
        read_ms=read_ms,
        index_ms=index_ms,
        total_ms=round(read_ms + index_ms, 2),
        pdf_engine=PDF_ENGINE,
        preview=preview,
    )


def _validate_chat_request(req: ChatRequest) -> str:
    cleaned = (req.message or "").strip()
    if not cleaned and not req.attached_doc_source:
        raise HTTPException(status_code=422, detail="Mesaj veya ekli belge boş olamaz.")
    if len(cleaned) > settings.max_message_chars:
        raise HTTPException(
            status_code=422,
            detail=f"Mesaj en fazla {settings.max_message_chars} karakter olabilir.",
        )
    return cleaned


@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest) -> ChatResponse:
    """Tek JSON yanıtı döndüren asenkron sohbet uç noktası."""
    if not bilge_engine.models_ready:
        bilge_engine.initialize()
    cleaned = _validate_chat_request(req)
    try:
        return await bilge_engine.chat(
            message=cleaned,
            top_k=req.top_k,
            min_score=req.min_score,
            use_web=req.use_web,
            attached_doc_source=req.attached_doc_source,
            history=req.history,
            session_id=req.session_id,
            mode=req.mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/api/chat/stream")
async def chat_stream_endpoint(req: ChatRequest) -> StreamingResponse:
    """Aşama durumlarını ve yanıt token'larını gerçek zamanlı SSE akışı olarak iletir."""
    if not bilge_engine.models_ready:
        bilge_engine.initialize()
    cleaned = _validate_chat_request(req)

    return StreamingResponse(
        bilge_engine.stream_chat(
            message=cleaned,
            top_k=req.top_k,
            min_score=req.min_score,
            use_web=req.use_web,
            attached_doc_source=req.attached_doc_source,
            history=req.history,
            session_id=req.session_id,
            mode=req.mode,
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
    """Bilgi havuzunda indekslenmiş tüm belgeleri listeler."""
    raw = document_store.list_sources()
    return DocumentListResponse(
        total_sources=len(raw),
        total_chunks=len(document_store.chunks),
        sources=[DocumentSourceInfo(**item) for item in raw],
        embedding_ready=not document_store.is_dirty,
        pdf_engine=PDF_ENGINE,
    )


@app.post("/api/documents/text")
async def add_document_text(req: AddTextRequest):
    """Elle yapıştırılan metni parçalara bölerek bilgi havuzuna ekler ve indeksler."""
    if not bilge_engine.models_ready:
        bilge_engine.initialize()
    t0 = time.perf_counter()
    added = document_store.add_text(req.text, source_name=req.source_name)
    if added == 0:
        raise HTTPException(status_code=422, detail="Eklenecek geçerli metin bulunamadı.")
    read_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    index_ms = bilge_engine.ensure_index()
    return {
        "status": "ok",
        "source": req.source_name,
        "added_chunks": added,
        "total_chunks": len(document_store.chunks),
        "read_ms": read_ms,
        "index_ms": index_ms,
        "total_ms": round(read_ms + index_ms, 2),
    }


@app.post("/api/documents/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    """Birden fazla belgeyi (PDF, DOCX, TXT, MD, CSV) okur ve toplu vektörleştirir."""
    if not bilge_engine.models_ready:
        bilge_engine.initialize()

    if not files:
        raise HTTPException(status_code=422, detail="En az bir belge seçilmelidir.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    processed = []
    errors = []
    total_added = 0
    total_read_ms = 0.0

    for up in files:
        filename = up.filename or "adsiz.txt"
        raw = await up.read()
        if len(raw) > max_bytes:
            errors.append(
                f"{filename}: Dosya boyutu {settings.max_upload_mb} MB sınırını aşıyor."
            )
            continue
        try:
            clean_name, count, _, r_ms = document_store.add_file_bytes(filename, raw)
            processed.append({"file": clean_name, "chunks": count, "read_ms": r_ms})
            total_added += count
            total_read_ms += r_ms
        except Exception as exc:
            errors.append(f"{filename}: {exc}")

    index_ms = bilge_engine.ensure_index() if total_added > 0 else 0.0
    total_read_ms = round(total_read_ms, 2)

    if not processed and errors:
        raise HTTPException(status_code=400, detail=" | ".join(errors))

    return {
        "status": "ok",
        "processed": processed,
        "total_added_chunks": total_added,
        "total_chunks": len(document_store.chunks),
        "read_ms": total_read_ms,
        "index_ms": index_ms,
        "total_ms": round(total_read_ms + index_ms, 2),
        "pdf_engine": PDF_ENGINE,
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
