"""
BİLGEM AI Pro — FastAPI + Uvicorn + SSE Streaming + Cloudflare Quick Tunnel Sunucusu (`bilgem_core.server`).

Özellikler:
  - Harici framework bağımlılığı olmadan saf, hızlı Tek Sayfa Web Arayüzü (`bilgem_core/web/`)
  - Server-Sent Events (`StreamingResponse`) canlı akış + gerçek GPU durdurma (`/api/stop` + `AbortController` + `StoppingCriteria`)
  - Birleşik belge (PDF/DOCX/TXT/MD/CSV) & görsel (PNG/JPG/WEBP) yükleme (`/api/upload`)
  - Oturum izolasyonu, canlı GPU/VRAM sağlık kontrolü (`/api/health`), manuel VRAM temizliği (`/api/vram/clear`)
  - Colab için sıfır port çakışmalı sunucu + Cloudflare Quick Tunnel başlatıcısı (`start_colab_web_server`)
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
import hashlib
import hmac
import html
import io
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

try:
    from dotenv import load_dotenv as _load_dotenv

    _load_dotenv(override=False)
except Exception:  # pragma: no cover
    pass

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from bilgem_core.engine import BilgemPlatform, map_user_friendly_error
from bilgem_core.hardware import get_public_profile_catalog
from bilgem_core.rag import ALLOWED_DOC_EXTENSIONS, MAX_FILE_SIZE_BYTES, sanitize_filename
from bilgem_core.reminders import ReminderManager
from bilgem_core.schemas import BILGEM_CORE_VERSION
from bilgem_core.tunnel import (
    resolve_colab_proxy_url,
    start_tunnel_or_colab_fallback,
    terminate_process_safely,
    wait_for_local_health_ready,
)

logger = logging.getLogger("bilgem.server")

WEB_DIR = Path(__file__).resolve().parent / "web"
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_IMAGE_BYTES = 15 * 1024 * 1024
UPLOAD_READ_CHUNK_BYTES = 1024 * 1024  # 1 MB akışlı boyut kontrolü

# Doğrulanmış resmi Cloudflare GitHub Release sürümü ve SHA-256 özeti
CLOUDFLARED_VERSION = "2026.12.2"
CLOUDFLARED_LINUX_AMD64_SHA256 = "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2"


class _InMemoryRateLimiter:
    """Bellek içi hafif kayan pencereli hız sınırlayıcı (süresi dolan kayıtları budayan LRU korumalı)."""

    MAX_BUCKETS: int = 2048

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: "OrderedDict[Tuple[str, str], Deque[float]]" = OrderedDict()

    def _prune_unlocked(self, now: float, window_sec: float) -> None:
        cutoff = now - window_sec
        stale = [k for k, q in self._buckets.items() if (not q or q[-1] < cutoff)]
        for k in stale:
            self._buckets.pop(k, None)
        while len(self._buckets) >= self.MAX_BUCKETS:
            self._buckets.popitem(last=False)

    def check(self, bucket: str, client_key: str, max_requests: int, window_sec: float = 60.0) -> bool:
        now = time.monotonic()
        cutoff = now - window_sec
        key = (bucket, client_key)
        with self._lock:
            q = self._buckets.get(key)
            if q is None:
                if len(self._buckets) >= self.MAX_BUCKETS // 2:
                    self._prune_unlocked(now, window_sec)
                q = deque()
                self._buckets[key] = q
            else:
                self._buckets.move_to_end(key)
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= max_requests:
                return False
            q.append(now)
            return True


def _resolve_allowed_origins() -> List[str]:
    raw = (os.getenv("BILGEM_ALLOWED_ORIGINS") or "").strip()
    if raw:
        return [o.strip() for o in raw.split(",") if o.strip()]
    return ["http://127.0.0.1:8000", "http://localhost:8000"]


def _client_key_from_request(request: Request) -> str:
    fwd = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    if fwd:
        return fwd
    return request.client.host if request.client else "local"


async def _read_upload_limited(up: UploadFile, max_bytes: int) -> bytes:
    """Tam gövdeyi RAM'e almadan 1 MB bloklarla okuyup boyut sınırını aşan yüklemeyi anında reddeder."""
    buf = bytearray()
    while True:
        chunk = await up.read(UPLOAD_READ_CHUNK_BYTES)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            mb = max_bytes / (1024 * 1024)
            raise ValueError(f"Dosya boyutu {mb:.0f} MB sınırını aşıyor.")
    return bytes(buf)

COMPACT_MODES: List[Dict[str, str]] = [
    {"id": "Otomatik", "label": "Otomatik", "desc": "BİLGEM AI akıllı yönlendirici"},
    {"id": "Hızlı Sohbet", "label": "Hızlı Sohbet", "desc": "Hızlı ve doğal Türkçe sohbet"},
    {"id": "Araştırma", "label": "Araştırma", "desc": "Hibrit RAG + Web + BİLGE-Ground Check"},
    {"id": "Kodlama", "label": "Kodlama", "desc": "Temiz kod üretimi + sözdizimi doğrulama"},
    {"id": "Belge", "label": "Belge", "desc": "Yalnızca yüklenen belgelere dayalı yanıt"},
    {"id": "Görsel Üret", "label": "Görsel Üret", "desc": "BİLGEM Görsel Üretim Motoru"},
    {"id": "Görsel İncele", "label": "Görsel İncele", "desc": "BİLGEM Görsel & OCR Analiz Motoru"},
]
COMPACT_REASONING: List[str] = ["Oto", "Low", "Medium", "High"]

# Canlı Colab oturumunda `importlib.reload` sonrasında bile eski sunucu/tüneli güvenle kapatabilmek için
# tutamaçları süreç düzeyi (`sys`) üzerinde sakla
if not hasattr(sys, "_bilgem_runtime_handles"):
    sys._bilgem_runtime_handles = {"server": None, "thread": None, "tunnel": None}  # type: ignore[attr-defined]
_RUNTIME_HANDLES: Dict[str, Any] = sys._bilgem_runtime_handles  # type: ignore[attr-defined]


class ChatStreamRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=120)
    message: str = Field(default="", max_length=32000)
    mode: str = Field(default="Otomatik", max_length=64)
    reasoning: str = Field(default="Oto", max_length=32)
    use_web: bool = Field(default=True)
    similarity_threshold: float = Field(default=0.25, ge=0.05, le=0.90)
    image_name: Optional[str] = Field(default=None, max_length=200)
    custom_instructions: str = Field(default="", max_length=4000)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=1.2)
    response_length: str = Field(default="balanced", max_length=24)
    tone: str = Field(default="natural", max_length=24)
    memory_profile: Optional[str] = Field(default=None, max_length=32)


class ProfileSelectRequest(BaseModel):
    profile: str = Field(min_length=1, max_length=32)
    preload: bool = Field(default=False)


class SessionSyncMessage(BaseModel):
    role: str = Field(min_length=1, max_length=16)
    content: str = Field(default="", max_length=32000)


class SessionSyncRequest(BaseModel):
    messages: List[SessionSyncMessage] = Field(default_factory=list, max_length=200)


class StopRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=120)


def _sse_frame(event: str, payload: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _safe_session_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_\-]", "", (raw or "").strip())
    return cleaned[:96] or "default"


def create_app(platform: Optional[BilgemPlatform] = None) -> FastAPI:
    """`BilgemPlatform` örneğini FastAPI + SSE + Pro Web Arayüzüne bağlar."""
    state: Dict[str, Optional[BilgemPlatform]] = {"platform": platform}

    def get_platform() -> BilgemPlatform:
        if state["platform"] is None:
            import torch

            state["platform"] = BilgemPlatform(load_real_embedder=torch.cuda.is_available())
        return state["platform"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        plat = get_platform()
        try:
            yield
        finally:
            if platform is None:
                plat.shutdown()
            else:
                plat.models._release_cuda_memory()

    app = FastAPI(
        title="BİLGEM AI · Pro",
        version=BILGEM_CORE_VERSION,
        description="BİLGEM AI Pro — Akıllı Yönlendirici, Hibrit RAG, BİLGE-Ground Check ve Canlı SSE Akışı",
        lifespan=lifespan,
    )

    allowed_origins = _resolve_allowed_origins()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Bilgem-Token"],
    )

    rate_limiter = _InMemoryRateLimiter()
    reminder_mgr = ReminderManager()

    def _guard_request(request: Request, bucket: str, max_requests: int, window_sec: float = 60.0) -> None:
        expected_tok = (os.getenv("BILGEM_ACCESS_TOKEN") or "").strip()
        if expected_tok:
            auth_hdr = (request.headers.get("authorization") or "").strip()
            bearer = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else ""
            provided = (request.headers.get("x-bilgem-token") or "").strip() or bearer
            if not provided or not hmac.compare_digest(provided, expected_tok):
                raise HTTPException(status_code=401, detail="Yetkisiz erişim: geçerli BILGEM_ACCESS_TOKEN gereklidir.")
        if os.getenv("BILGEM_DISABLE_RATE_LIMIT") == "1":
            return
        if not rate_limiter.check(bucket, _client_key_from_request(request), max_requests=max_requests, window_sec=window_sec):
            raise HTTPException(status_code=429, detail="Çok fazla istek gönderildi. Lütfen kısa süre bekleyip tekrar deneyin.")

    if WEB_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_index():
        index_file = WEB_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=404, detail="Web arayüzü dosyası bulunamadı.")
        return FileResponse(
            str(index_file),
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
            },
        )

    def _build_health_payload(include_raw_model_id: bool = False) -> Dict[str, Any]:
        """Model yüklenirken veya değişirken bile ağır kilit almadan anında JSON sağlık durumu üretir."""
        plat = get_platform()
        rt = plat.models.get_runtime_status()
        hw = plat.models.info
        tel = plat.telemetry.summary()
        engine_label = rt["active_engine"]
        payload: Dict[str, Any] = {
            "status": rt["status"],  # "loading" | "ready" | "switching" | "error"
            "ok": rt["status"] != "error",
            "state_detail": rt["state_detail"],
            "version": BILGEM_CORE_VERSION,
            "brand": "BİLGEM AI · Pro",
            "gpu_name": rt["gpu_name"],
            "cuda_available": rt["cuda_available"],
            "tier": rt["tier"],
            "display_name": rt["display_name"],
            "active_profile": rt["active_profile"],
            "active_profile_label": rt["active_profile_label"],
            "selected_profile_mode": rt["selected_profile_mode"],
            "vram_used_gb": rt["vram_used_gb"],
            "vram_total_gb": rt["vram_total_gb"],
            "vram_free_gb": rt["vram_free_gb"],
            "ram_total_gb": rt["ram_total_gb"],
            "process_ram_gb": tel["process_ram_gb"],
            "tf32_enabled": hw.tf32_enabled,
            "compute_dtype": rt["compute_dtype"],
            "active_model": engine_label,
            "active_engine": engine_label,
            "active_sessions": plat.sessions.active_count(),
            "oom_events": rt["oom_events"],
            "fallback_reason": rt["fallback_reason"],
            "last_error": rt["last_error"],
            "last_error_type": rt["last_error_type"],
            "cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
            "modes": COMPACT_MODES,
            "reasoning_levels": COMPACT_REASONING,
            "available_profiles": get_public_profile_catalog(),
        }
        if include_raw_model_id:
            payload["active_model_id"] = rt["active_model_id"]
        return payload

    @app.get("/health")
    async def root_health() -> Dict[str, Any]:
        return _build_health_payload(include_raw_model_id=True)

    @app.get("/api/health")
    async def api_health() -> Dict[str, Any]:
        return _build_health_payload(include_raw_model_id=False)

    @app.get("/api/profiles")
    async def api_list_profiles() -> Dict[str, Any]:
        plat = get_platform()
        rt = plat.models.get_runtime_status()
        return {
            "status": rt["status"],
            "selected_profile_mode": rt["selected_profile_mode"],
            "active_profile": rt["active_profile"],
            "active_profile_label": rt["active_profile_label"],
            "active_engine": rt["active_engine"],
            "fallback_reason": rt["fallback_reason"],
            "vram_used_gb": rt["vram_used_gb"],
            "vram_free_gb": rt["vram_free_gb"],
            "vram_total_gb": rt["vram_total_gb"],
            "profiles": get_public_profile_catalog(),
        }

    @app.post("/api/profile")
    async def api_select_profile(req: ProfileSelectRequest, request: Request) -> Dict[str, Any]:
        _guard_request(request, "profile", max_requests=15, window_sec=60.0)
        plat = get_platform()
        try:
            res = await asyncio.to_thread(plat.set_memory_profile, req.profile, bool(req.preload))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=map_user_friendly_error(exc))
        res.pop("target_model_id", None)
        return res

    @app.post("/api/session")
    async def api_create_session(request: Request) -> Dict[str, str]:
        _guard_request(request, "session", max_requests=60, window_sec=60.0)
        plat = get_platform()
        sid = plat.sessions.create_session_id()
        plat.sessions.get_or_create(sid)
        return {"session_id": sid}

    @app.post("/api/session/{session_id}/clear")
    async def api_clear_session(session_id: str, request: Request) -> Dict[str, Any]:
        _guard_request(request, "session_clear", max_requests=60, window_sec=60.0)
        plat = get_platform()
        sid = _safe_session_id(session_id)
        session = plat.sessions.get_or_create(sid)
        session.reset_chat()
        return {
            "status": "ok",
            "session_id": sid,
            "short_term_messages": len(session.history),
            "archived_turns": session.memory.archive_count(),
        }

    @app.get("/api/session/{session_id}/memory")
    async def api_session_memory(session_id: str, request: Request) -> Dict[str, Any]:
        _guard_request(request, "session_memory", max_requests=120, window_sec=60.0)
        plat = get_platform()
        sid = _safe_session_id(session_id)
        session = plat.sessions.get_or_create(sid)
        return {
            "session_id": sid,
            "total_messages": len(session.history),
            "short_term_messages": len(session.memory.get_short_term_window(session.history)),
            "archived_turns": session.memory.archive_count(),
        }

    @app.post("/api/session/{session_id}/sync")
    async def api_sync_session(session_id: str, req: SessionSyncRequest, request: Request) -> Dict[str, Any]:
        _guard_request(request, "session_sync", max_requests=60, window_sec=60.0)
        plat = get_platform()
        sid = _safe_session_id(session_id)
        session = plat.sessions.get_or_create(sid)
        msg_dicts = [m.model_dump() for m in req.messages]
        await asyncio.to_thread(session.sync_history, msg_dicts)
        return {
            "status": "ok",
            "session_id": sid,
            "total_messages": len(session.history),
            "short_term_messages": len(session.memory.get_short_term_window(session.history)),
            "archived_turns": session.memory.archive_count(),
        }

    @app.delete("/api/session/{session_id}")
    async def api_delete_session(session_id: str, request: Request) -> Dict[str, Any]:
        _guard_request(request, "session_delete", max_requests=60, window_sec=60.0)
        plat = get_platform()
        sid = _safe_session_id(session_id)
        reminder_mgr.clear_session(sid)
        deleted = plat.sessions.delete_session(sid)
        return {"status": "ok", "session_id": sid, "deleted": deleted}

    @app.get("/api/reminders")
    async def api_list_reminders(request: Request, session_id: str = "default") -> Dict[str, Any]:
        _guard_request(request, "reminders", max_requests=120, window_sec=60.0)
        sid = _safe_session_id(session_id)
        items = reminder_mgr.list_reminders(sid)
        return {
            "status": "ok",
            "session_id": sid,
            "tz": reminder_mgr.get_timezone(sid),
            "active_count": len(items),
            "reminders": items,
        }

    @app.get("/api/reminders/due")
    async def api_pop_due_reminders(request: Request, session_id: str = "default") -> Dict[str, Any]:
        _guard_request(request, "reminders_due", max_requests=120, window_sec=60.0)
        sid = _safe_session_id(session_id)
        due_items, remaining = reminder_mgr.pop_due(sid)
        return {
            "status": "ok",
            "session_id": sid,
            "tz": reminder_mgr.get_timezone(sid),
            "due": due_items,
            "active_count": remaining,
        }

    @app.delete("/api/reminders")
    async def api_delete_reminders(
        request: Request,
        session_id: str = "default",
        reminder_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        _guard_request(request, "reminders_delete", max_requests=60, window_sec=60.0)
        sid = _safe_session_id(session_id)
        deleted, remaining = reminder_mgr.delete_reminders(sid, reminder_id=reminder_id)
        return {
            "status": "ok",
            "session_id": sid,
            "tz": reminder_mgr.get_timezone(sid),
            "deleted": deleted,
            "active_count": remaining,
        }

    @app.post("/api/stop")
    async def api_stop_generation(req: StopRequest, request: Request) -> Dict[str, Any]:
        _guard_request(request, "stop", max_requests=40, window_sec=60.0)
        plat = get_platform()
        sid = _safe_session_id(req.session_id)
        session = plat.sessions.get_or_create(sid)
        session.cancel_event.set()
        return {"status": "stopping", "session_id": sid}

    @app.post("/api/vram/clear")
    async def api_clear_vram(request: Request) -> Dict[str, Any]:
        _guard_request(request, "vram_clear", max_requests=10, window_sec=60.0)
        plat = get_platform()
        res = await asyncio.to_thread(plat.clear_vram_and_demote, "ui_vram_clear")
        rt = plat.models.get_runtime_status()
        return {
            "status": "ok",
            "unloaded": res.get("unloaded", []),
            "skipped_in_use": res.get("skipped_in_use", []),
            "freed_gb": res.get("freed_gb", 0.0),
            "vram_used_gb": rt["vram_used_gb"],
            "vram_free_gb": rt["vram_free_gb"],
            "vram_total_gb": rt["vram_total_gb"],
        }

    @app.post("/api/upload")
    async def api_upload(
        request: Request,
        files: List[UploadFile] = File(...),
        session_id: str = Form(default="default"),
    ) -> Dict[str, Any]:
        _guard_request(request, "upload", max_requests=20, window_sec=60.0)
        plat = get_platform()
        sid = _safe_session_id(session_id)
        session = plat.sessions.get_or_create(sid)

        if not files:
            raise HTTPException(status_code=400, detail="Yüklenecek dosya seçilmedi.")
        if len(files) > 10:
            raise HTTPException(status_code=400, detail="Tek istekte en fazla 10 dosya yüklenebilir.")

        docs_ok: List[Dict[str, Any]] = []
        imgs_ok: List[Dict[str, Any]] = []
        errors: List[str] = []

        for up in files:
            raw_name = up.filename or "dosya"
            ext = Path(raw_name).suffix.lower()
            try:
                if ext in ALLOWED_IMAGE_EXTENSIONS:
                    data = await _read_upload_limited(up, MAX_IMAGE_BYTES)
                    if not data:
                        raise ValueError("Boş görsel dosyası.")
                    safe_name = sanitize_filename(raw_name)

                    def _verify_and_save_image(raw_bytes: bytes, dest: Path) -> None:
                        with Image.open(io.BytesIO(raw_bytes)) as im:
                            im.verify()
                        dest.write_bytes(raw_bytes)

                    stamp = int(time.time() * 1000)
                    stored_name = f"img_{stamp}_{safe_name}"
                    out_path = session.artifact_dir / stored_name
                    await asyncio.to_thread(_verify_and_save_image, data, out_path)
                    session.uploaded_images.append(str(out_path))
                    imgs_ok.append(
                        {
                            "kind": "image",
                            "name": safe_name,
                            "stored_name": stored_name,
                            "url": f"/api/artifacts/{sid}/{stored_name}",
                            "size_bytes": len(data),
                        }
                    )
                elif ext in ALLOWED_DOC_EXTENSIONS:
                    data = await _read_upload_limited(up, MAX_FILE_SIZE_BYTES)
                    # Ağır PDF/DOCX/BİLGE-1B indekslemeyi ayrı thread'de çalıştır (event loop ve SSE takılmaz)
                    res = await asyncio.to_thread(session.rag.add_file_bytes, raw_name, data)
                    plat.telemetry.record("doc_index", res["total_ms"], extra={"source": res["source"]})
                    docs_ok.append(
                        {
                            "kind": "document",
                            "name": res["source"],
                            "pages": res["pages"],
                            "chunks": res["chunks_added"],
                            "total_ms": res["total_ms"],
                            "injection_warnings": res["injection_warnings"],
                        }
                    )
                else:
                    allowed_all = sorted(ALLOWED_DOC_EXTENSIONS | ALLOWED_IMAGE_EXTENSIONS)
                    raise ValueError(f"Desteklenmeyen dosya türü ({ext}). İzin verilenler: {', '.join(allowed_all)}")
            except Exception as exc:
                errors.append(f"{raw_name}: {map_user_friendly_error(exc)}")

        if not docs_ok and not imgs_ok and errors:
            raise HTTPException(status_code=400, detail=" ; ".join(errors))

        return {
            "status": "ok",
            "session_id": sid,
            "documents": docs_ok,
            "images": imgs_ok,
            "errors": errors,
            "active_sources": session.rag.list_sources(),
        }

    @app.delete("/api/session/{session_id}/document/{source_name}")
    async def api_remove_document(session_id: str, source_name: str, request: Request) -> Dict[str, Any]:
        _guard_request(request, "doc_delete", max_requests=60, window_sec=60.0)
        plat = get_platform()
        sid = _safe_session_id(session_id)
        session = plat.sessions.get_or_create(sid)
        clean_src = sanitize_filename(source_name)
        removed_chunks = await asyncio.to_thread(session.rag.remove_source, clean_src)
        return {
            "status": "ok",
            "removed_chunks": removed_chunks,
            "active_sources": session.rag.list_sources(),
        }

    @app.get("/api/artifacts/{session_id}/{filename}")
    async def api_get_artifact(session_id: str, filename: str, request: Request):
        _guard_request(request, "artifacts", max_requests=120, window_sec=60.0)
        plat = get_platform()
        sid = _safe_session_id(session_id)
        session = plat.sessions.get_or_create(sid)
        safe_fn = sanitize_filename(filename)
        target = (session.artifact_dir / safe_fn).resolve()
        base = session.artifact_dir.resolve()
        if base not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="Dosya bulunamadı.")
        return FileResponse(str(target))

    @app.post("/api/chat")
    async def api_chat_stream(req: ChatStreamRequest, request: Request):
        _guard_request(request, "chat", max_requests=60, window_sec=60.0)
        plat = get_platform()
        sid = _safe_session_id(req.session_id)
        session = plat.sessions.get_or_create(sid)
        session.settings.similarity_threshold = float(req.similarity_threshold)

        image_path: Optional[str] = None
        if req.image_name:
            safe_img = sanitize_filename(req.image_name)
            cand = (session.artifact_dir / safe_img).resolve()
            if session.artifact_dir.resolve() in cand.parents and cand.is_file():
                image_path = str(cand)

        if not (req.message or "").strip() and not image_path:
            raise HTTPException(status_code=400, detail="Boş mesaj gönderilemez.")

        # Hafif saat dilimi & oturum içi hatırlatıcı kancası (GPU / Bilge-1B / LLM çağırmadan milisaniyede çözer)
        if not image_path and req.mode in ("Otomatik", "Hızlı Sohbet", "Sohbet"):
            t_rem = time.perf_counter()
            rem_res = reminder_mgr.try_handle(req.message, sid)
            if rem_res is not None:
                rem_ms = round((time.perf_counter() - t_rem) * 1000.0, 2)
                ans_txt = str(rem_res["answer"])
                session.record_turn(req.message, ans_txt)

                async def _reminder_sse():
                    payload: Dict[str, Any] = {
                        "text": ans_txt,
                        "answer": ans_txt,
                        "thinking": "",
                        "thinking_open": False,
                        "thinking_duration_sec": 0.0,
                        "sources": [],
                        "ground_check": None,
                        "image_url": None,
                        "decision": {
                            "intent": "datetime_utility" if rem_res["action"] == "datetime_query" else "casual_conversation",
                            "confidence": 1.0,
                            "reasoning_level": "low",
                            "selected_model": "bilgem-deterministik",
                        },
                        "done": True,
                        "active_reminders": int(rem_res["active_count"]),
                        "reminder_tz": rem_res["tz"],
                        "reminder_action": rem_res["action"],
                        "metrics": {
                            "duration_ms": rem_ms,
                            "total_turn_ms": rem_ms,
                            "active_reminders": int(rem_res["active_count"]),
                        },
                        "cancelled": False,
                    }
                    yield _sse_frame("done", payload)

                return StreamingResponse(
                    _reminder_sse(),
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "Connection": "keep-alive",
                        "X-Accel-Buffering": "no",
                    },
                )

        if req.memory_profile:
            req_prof = req.memory_profile.strip().lower()
            cur_rt = plat.models.get_runtime_status()
            if req_prof != cur_rt.get("selected_profile_mode"):
                try:
                    await asyncio.to_thread(plat.set_memory_profile, req_prof, False)
                except ValueError as exc:
                    logger.warning("Geçersiz memory_profile reddedildi (%r): %s", req_prof, exc)
                    raise HTTPException(status_code=400, detail=str(exc))

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Optional[Tuple[str, Dict[str, Any]]]] = asyncio.Queue()

        def _producer() -> None:
            last_sent_answer = ""
            last_sent_thinking = ""
            try:
                for ev in plat.stream_turn(
                    session_id=sid,
                    message=req.message,
                    manual_mode=req.mode,
                    reasoning_choice=req.reasoning,
                    image_path=image_path,
                    use_web=bool(req.use_web),
                    custom_instructions=req.custom_instructions,
                    temperature=req.temperature,
                    response_length=req.response_length,
                    tone=req.tone,
                ):
                    is_done = bool(ev.get("done", False))
                    if not is_done and ev.get("status") and not ev.get("answer") and not ev.get("text"):
                        loop.call_soon_threadsafe(
                            queue.put_nowait,
                            ("status", {"status": str(ev["status"]), "done": False}),
                        )
                        continue

                    img_url: Optional[str] = None
                    if ev.get("image_path"):
                        img_name = Path(ev["image_path"]).name
                        img_url = f"/api/artifacts/{sid}/{img_name}"

                    cur_answer = str(ev.get("answer", ev.get("text", "")) or "")
                    cur_thinking = str(ev.get("thinking", "") or "")

                    if is_done:
                        payload: Dict[str, Any] = {
                            "text": ev.get("text", ""),
                            "answer": cur_answer,
                            "thinking": cur_thinking,
                            "thinking_open": bool(ev.get("thinking_open", False)),
                            "thinking_duration_sec": float(ev.get("thinking_duration_sec", 0.0)),
                            "sources": ev.get("sources", []),
                            "ground_check": ev.get("ground_check"),
                            "image_url": img_url,
                            "decision": ev.get("decision"),
                            "done": True,
                            "metrics": ev.get("metrics", {}),
                            "cancelled": bool(session.cancel_event.is_set()),
                        }
                        loop.call_soon_threadsafe(queue.put_nowait, ("done", payload))
                    else:
                        # Artımlı (delta) SSE çerçevesi: tekrarlı tam metin gönderimini ve tünel gecikmesini önemli ölçüde azaltır
                        chunk_payload: Dict[str, Any] = {
                            "thinking_open": bool(ev.get("thinking_open", False)),
                            "thinking_duration_sec": float(ev.get("thinking_duration_sec", 0.0)),
                            "done": False,
                        }
                        if cur_answer != last_sent_answer:
                            if cur_answer.startswith(last_sent_answer):
                                chunk_payload["answer_delta"] = cur_answer[len(last_sent_answer) :]
                            else:
                                chunk_payload["answer"] = cur_answer
                            last_sent_answer = cur_answer
                        if cur_thinking != last_sent_thinking:
                            if cur_thinking.startswith(last_sent_thinking):
                                chunk_payload["thinking_delta"] = cur_thinking[len(last_sent_thinking) :]
                            else:
                                chunk_payload["thinking"] = cur_thinking
                            last_sent_thinking = cur_thinking
                        if img_url:
                            chunk_payload["image_url"] = img_url
                        loop.call_soon_threadsafe(queue.put_nowait, ("chunk", chunk_payload))
            except Exception as exc:
                logger.exception("SSE akış hatası [%s]: %s", type(exc).__name__, exc)
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    (
                        "error",
                        {
                            "detail": map_user_friendly_error(exc),
                            "error_type": type(exc).__name__,
                            "done": True,
                        },
                    ),
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        producer_future = loop.run_in_executor(None, _producer)

        async def _event_generator():
            stream_started_at = time.monotonic()
            last_emit_at = stream_started_at
            last_status_ping_at = stream_started_at
            has_received_token = False
            buffered_next: Optional[Tuple[str, Dict[str, Any]]] = None
            try:
                while True:
                    if await request.is_disconnected():
                        session.cancel_event.set()
                        break
                    if buffered_next is not None:
                        item = buffered_next
                        buffered_next = None
                    else:
                        try:
                            item = await asyncio.wait_for(queue.get(), timeout=0.2)
                        except asyncio.TimeoutError:
                            now = time.monotonic()
                            # Cloudflare Quick Tunnel ~100s boşta kalma kesintisini kesin önle:
                            # 1) İlk token beklenirken veya model yüklenirken her 10 sn'de canlı JSON durum sinyali gönder
                            if not has_received_token and (now - last_status_ping_at >= 10.0):
                                last_status_ping_at = now
                                last_emit_at = now
                                rt_live = plat.models.get_runtime_status()
                                elapsed_s = int(now - stream_started_at)
                                live_msg = rt_live.get("state_detail") or f"{rt_live['active_engine']} hazırlanıyor..."
                                yield _sse_frame(
                                    "status",
                                    {
                                        "status": f"{live_msg} ({elapsed_s} sn)",
                                        "runtime_status": rt_live["status"],
                                        "active_profile": rt_live["active_profile"],
                                        "active_engine": rt_live["active_engine"],
                                        "vram_used_gb": rt_live["vram_used_gb"],
                                        "vram_total_gb": rt_live["vram_total_gb"],
                                        "elapsed_sec": elapsed_s,
                                        "done": False,
                                    },
                                )
                            elif now - last_emit_at >= 5.0:
                                last_emit_at = now
                                yield ": keepalive\n\n"
                            continue
                    if item is None:
                        break
                    ev_type, payload = item
                    if ev_type == "chunk":
                        has_received_token = True

                    # Kuyrukta birikmiş ardışık delta chunk'larını tek çerçevede birleştir (sıfır geri basınç)
                    if ev_type == "chunk" and "answer" not in payload and "thinking" not in payload and not payload.get("image_url"):
                        while not queue.empty():
                            nxt = queue.get_nowait()
                            if nxt is None:
                                buffered_next = None
                                queue.put_nowait(None)
                                break
                            nxt_type, nxt_payload = nxt
                            if (
                                nxt_type == "chunk"
                                and "answer" not in nxt_payload
                                and "thinking" not in nxt_payload
                                and not nxt_payload.get("image_url")
                            ):
                                if nxt_payload.get("answer_delta"):
                                    payload["answer_delta"] = payload.get("answer_delta", "") + nxt_payload["answer_delta"]
                                if nxt_payload.get("thinking_delta"):
                                    payload["thinking_delta"] = payload.get("thinking_delta", "") + nxt_payload["thinking_delta"]
                                payload["thinking_open"] = nxt_payload.get("thinking_open", payload.get("thinking_open", False))
                                payload["thinking_duration_sec"] = nxt_payload.get(
                                    "thinking_duration_sec", payload.get("thinking_duration_sec", 0.0)
                                )
                            else:
                                buffered_next = nxt
                                break

                    last_emit_at = time.monotonic()
                    yield _sse_frame(ev_type, payload)
            except (asyncio.CancelledError, GeneratorExit):
                session.cancel_event.set()
                raise
            finally:
                if session.cancel_event.is_set():
                    try:
                        await asyncio.wait_for(asyncio.shield(producer_future), timeout=2.5)
                    except Exception:
                        pass
                    await asyncio.to_thread(plat.models._release_cuda_memory)

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def _is_port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.35)
        return s.connect_ex((host, port)) == 0


def stop_web_server(port: int = 8000) -> None:
    """Önceki Uvicorn sunucusunu, Cloudflare tünelini ve varsa harici port çakışmasını temizler."""
    tunnel = _RUNTIME_HANDLES.get("tunnel")
    if tunnel is not None:
        terminate_process_safely(tunnel, timeout_sec=3.0)
        _RUNTIME_HANDLES["tunnel"] = None
    _RUNTIME_HANDLES["tunnel_log"] = None

    srv = _RUNTIME_HANDLES.get("server")
    th = _RUNTIME_HANDLES.get("thread")
    if srv is not None:
        srv.should_exit = True
        if th is not None and th.is_alive():
            th.join(timeout=4)
        _RUNTIME_HANDLES["server"] = None
        _RUNTIME_HANDLES["thread"] = None

    # Linux/Colab ortamında eski cloudflared ve hayalet uvicorn süreçlerini temizle
    if os.name != "nt":
        subprocess.run(["pkill", "-f", "cloudflared"], stderr=subprocess.DEVNULL, check=False)
        my_pid = str(os.getpid())
        probe_uv = subprocess.run(["pgrep", "-f", "uvicorn"], capture_output=True, text=True, check=False)
        for p in (probe_uv.stdout or "").split():
            if p.strip().isdigit() and p.strip() != my_pid:
                subprocess.run(["kill", "-9", p.strip()], stderr=subprocess.DEVNULL, check=False)
        # Port hâlâ başka bir süreç tarafından tutuluyorsa (kendi PID'imizi öldürmeden) boşalt
        if _is_port_open(port):
            probe = subprocess.run(
                ["fuser", f"{port}/tcp"], capture_output=True, text=True, check=False
            )
            pids = [p.strip() for p in (probe.stdout or "").split() if p.strip().isdigit() and p.strip() != my_pid]
            if pids:
                subprocess.run(["fuser", "-k", f"{port}/tcp"], stderr=subprocess.DEVNULL, check=False)
                time.sleep(0.8)


def _ensure_cloudflared() -> str:
    """`cloudflared` kurulu değilse sabit sürümü indirir ve SHA-256 doğrulaması yaparak atomik kurar."""
    existing = shutil.which("cloudflared")
    if existing and os.access(existing, os.X_OK):
        return existing
    target = Path("/usr/local/bin/cloudflared")
    if target.is_file() and os.access(target, os.X_OK):
        return str(target)
    url = f"https://github.com/cloudflare/cloudflared/releases/download/{CLOUDFLARED_VERSION}/cloudflared-linux-amd64"
    tmp_target = target.with_suffix(".tmp")
    try:
        hasher = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=30) as resp, tmp_target.open("wb") as out_f:
            while True:
                blk = resp.read(1024 * 1024)
                if not blk:
                    break
                hasher.update(blk)
                out_f.write(blk)
        actual_sha = hasher.hexdigest().lower()
        if actual_sha != CLOUDFLARED_LINUX_AMD64_SHA256:
            raise RuntimeError(
                f"cloudflared SHA-256 doğrulama hatası: beklenen {CLOUDFLARED_LINUX_AMD64_SHA256[:16]}..., "
                f"alınan {actual_sha[:16]}..."
            )
        tmp_target.chmod(0o755)
        tmp_target.replace(target)
    except Exception:
        tmp_target.unlink(missing_ok=True)
        raise
    return str(target)


def start_colab_web_server(
    platform: BilgemPlatform,
    port: int = 8000,
    open_tunnel: bool = True,
    warmup_on_start: bool = False,
) -> Dict[str, Any]:
    """
    FastAPI + Uvicorn sunucusunu mevcut `BilgemPlatform` örneğiyle başlatır (çift VRAM kullanmaz),
    `/health` gerçekten `"ready"` olana kadar canlı ilerlemeyle bekler, ardından file-backed
    `cloudflared` (`--protocol http2`) tünelini DoH + art arda 2x HTTPS 200 `/health` ile doğrulayıp
    (ve Colab ortamında sıfır-DNS proxy yedeğiyle birlikte) tek seferde ekranda gösterir.
    """
    import uvicorn

    stop_web_server(port=port)
    app = create_app(platform)

    config = uvicorn.Config(
        app,
        host="0.0.0.0",
        port=port,
        log_level="warning",
        access_log=False,
        timeout_keep_alive=120,
    )
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # type: ignore[assignment]

    server_error_box: List[str] = []

    def _run_uvicorn() -> None:
        try:
            server.run()
        except BaseException as exc:
            server_error_box.append(f"{type(exc).__name__}: {exc}")

    th = threading.Thread(target=_run_uvicorn, daemon=True, name="bilgem-uvicorn")
    th.start()
    _RUNTIME_HANDLES["server"] = server
    _RUNTIME_HANDLES["thread"] = th

    # 1) Önce yerel FastAPI /health HTTP 200 doğrulaması
    try:
        boot_payload = wait_for_local_health_ready(
            port=port,
            wait_for_ready=False,
            boot_timeout_sec=25.0,
            server_thread=th,
        )
    except RuntimeError as exc:
        if server_error_box:
            raise RuntimeError(f"{exc} (Uvicorn hatası: {server_error_box[0]})") from exc
        raise

    # 2) WARMUP_ON_START=True iken model yüklenip ısınana kadar (/health == "ready") bekle; erken link basma
    warmup_th: Optional[threading.Thread] = None
    warmup_error_box: List[str] = []
    should_warmup = bool(
        warmup_on_start
        and platform.models.info.cuda_available
        and not platform.models.profile.warm_preload_experts
        and platform.models.get_loaded_artifact("llm") is None
    )
    if should_warmup:
        platform.models._set_runtime_state(
            "loading",
            detail="Birincil sohbet modeli GPU belleğine yükleniyor...",
        )

        def _bg_warmup() -> None:
            try:
                platform.warmup_primary_llm(run_cuda_probe=True)
                if platform.models.get_runtime_status().get("status") == "loading":
                    platform.models._set_runtime_state("ready", detail="Hazır")
            except Exception as exc:
                err_type = type(exc).__name__
                warmup_error_box.append(f"{err_type}: {exc}")
                platform.models._set_runtime_state(
                    "error",
                    detail=f"Başlangıç model yükleme hatası ({err_type})",
                    error=f"{err_type}: {exc}",
                    error_type=err_type,
                )
                logger.error("Başlangıç model ısınması başarısız oldu [%s]: %s", err_type, exc)

        warmup_th = threading.Thread(target=_bg_warmup, daemon=True, name="bilgem-startup-warmup")
        warmup_th.start()

    if should_warmup or str(boot_payload.get("status") or "").lower() in ("loading", "switching"):
        wait_for_local_health_ready(
            port=port,
            wait_for_ready=True,
            boot_timeout_sec=25.0,
            ready_timeout_sec=420.0,
            poll_interval_sec=1.0,
            progress_interval_sec=7.0,
            server_thread=th,
            warmup_thread=warmup_th,
            warmup_error_box=warmup_error_box,
        )

    # 3) Colab ortamındaysak sıfır-DNS yerleşik proxy yedeğini al (lokal/CI'da None döner)
    colab_proxy_url = resolve_colab_proxy_url(port)

    # 4) File-backed cloudflared tüneli (--protocol http2 + 2x HTTPS 200 + Colab Proxy güvenli yedek)
    public_url: Optional[str] = None
    tunnel_url: Optional[str] = None
    tunnel_verified: bool = False
    tunnel_warning: Optional[str] = None
    tunnel_log: Optional[Path] = None
    if open_tunnel:
        cf_bin = _ensure_cloudflared()
        t_res = start_tunnel_or_colab_fallback(
            cf_bin=cf_bin,
            port=port,
            proxy_url=colab_proxy_url,
            max_attempts=3,
        )
        _RUNTIME_HANDLES["tunnel"] = t_res.get("proc")
        tunnel_log = t_res.get("log_path")
        _RUNTIME_HANDLES["tunnel_log"] = str(tunnel_log) if tunnel_log is not None else None
        tunnel_url = t_res.get("tunnel_url")
        public_url = t_res.get("public_url")
        tunnel_verified = bool(t_res.get("tunnel_verified", False))
        tunnel_warning = t_res.get("tunnel_warning")
    elif colab_proxy_url:
        public_url = colab_proxy_url

    # 5) Tüm doğrulamalar bittikten sonra yalnızca TEK SEFER temiz ve tıklanabilir bağlantıları bas
    if public_url or colab_proxy_url or tunnel_url:
        if tunnel_verified and tunnel_url:
            print(f"\nBİLGEM AI Hazır: {tunnel_url}", flush=True)
            if colab_proxy_url:
                print(f"Yedek (DNS Gerekmez — Colab Proxy): {colab_proxy_url}", flush=True)
        else:
            if colab_proxy_url:
                print(f"\nBİLGEM AI Hazır (DNS Gerekmez — Colab Proxy): {colab_proxy_url}", flush=True)
            if tunnel_url:
                print(
                    f"Cloudflare Tünel Adayı (DNS yayılımı sürüyor — henüz doğrulanmadı): {tunnel_url}",
                    flush=True,
                )
        print("", flush=True)
        try:
            from IPython.display import HTML, display

            rt = platform.models.get_runtime_status()
            gpu_esc = html.escape(str(rt.get("gpu_name") or "CPU"))
            primary_html = ""
            secondary_html = ""
            note_html = "Sunucu modeli ısındı ve tünel HTTPS doğrulamasından geçti."
            if tunnel_verified and tunnel_url:
                u_esc = html.escape(tunnel_url, quote=True)
                primary_html = (
                    '<div style="margin-top:8px;font-size:15px;"><b>BİLGEM AI Hazır:</b> '
                    f'<a href="{u_esc}" target="_blank" rel="noopener noreferrer" '
                    'style="color:#DF9A73;font-weight:700;text-decoration:underline;">'
                    f'{u_esc}</a></div>'
                )
                if colab_proxy_url:
                    p_esc = html.escape(colab_proxy_url, quote=True)
                    secondary_html = (
                        '<div style="margin-top:6px;font-size:13px;color:#CFC9C3;">'
                        'Yedek (DNS Gerekmez — Colab Proxy): '
                        f'<a href="{p_esc}" target="_blank" rel="noopener noreferrer" '
                        'style="color:#DF9A73;text-decoration:underline;">'
                        f'{p_esc}</a></div>'
                    )
            else:
                if colab_proxy_url:
                    p_esc = html.escape(colab_proxy_url, quote=True)
                    primary_html = (
                        '<div style="margin-top:8px;font-size:15px;"><b>BİLGEM AI Hazır (DNS Gerekmez — Colab Proxy):</b> '
                        f'<a href="{p_esc}" target="_blank" rel="noopener noreferrer" '
                        'style="color:#DF9A73;font-weight:700;text-decoration:underline;">'
                        f'{p_esc}</a></div>'
                    )
                if tunnel_url:
                    u_esc = html.escape(tunnel_url, quote=True)
                    secondary_html = (
                        '<div style="margin-top:6px;font-size:13px;color:#CFC9C3;">'
                        'Cloudflare Tünel Adayı (DNS yayılımı sürüyor — henüz doğrulanmadı): '
                        f'<a href="{u_esc}" target="_blank" rel="noopener noreferrer" '
                        'style="color:#DF9A73;text-decoration:underline;">'
                        f'{u_esc}</a></div>'
                    )
                if tunnel_warning:
                    note_html = f"Uyarı: {html.escape(tunnel_warning)} — Colab Proxy bağlantısı anında kullanıma hazırdır."
            display(
                HTML(
                    '<div style="padding:18px 22px;border-radius:14px;background:#0B0A0A;'
                    'border:1.5px solid #C87D55;color:#ECE8E3;font-family:Inter,system-ui,sans-serif;margin:10px 0;">'
                    '<div style="font-size:12px;letter-spacing:0.08em;text-transform:uppercase;color:#C87D55;font-weight:700;">'
                    f'BİLGEM AI · Pro · {gpu_esc}</div>'
                    f'{primary_html}{secondary_html}'
                    f'<div style="margin-top:6px;font-size:12px;color:#A19A94;">{note_html}</div></div>'
                )
            )
        except Exception:
            pass

    return {
        "local_url": f"http://127.0.0.1:{port}",
        "public_url": public_url,
        "tunnel_url": tunnel_url,
        "proxy_url": colab_proxy_url,
        "colab_proxy_url": colab_proxy_url,
        "tunnel_verified": tunnel_verified,
        "tunnel_warning": tunnel_warning,
        "tunnel_log": str(tunnel_log) if tunnel_log is not None else None,
        "status": "ready",
    }


# Doğrudan `uvicorn bilgem_core.server:app` CLI çalıştırması için
app = create_app()

__all__ = [
    "app",
    "create_app",
    "stop_web_server",
    "start_colab_web_server",
    "COMPACT_MODES",
    "COMPACT_REASONING",
]
