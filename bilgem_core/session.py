"""
Oturum İzolasyonu (`SessionManager`) ve Performans Telemetri Takibi (`TelemetryTracker`).

Her kullanıcı oturumu:
  - Kendi sohbet geçmişine,
  - Kendi izole `HybridRAGPipeline` belge deposuna,
  - Kendi yüklenen görsel/çıktı dosya listesine,
  - Kendi `RAGSettings` ve iptal bayrağına (`threading.Event`) sahiptir.
Kullanıcılar birbirlerinin oturum verilerine kesinlikle erişemez.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import threading
import uuid
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from bilgem_core.rag import HybridRAGPipeline
from bilgem_core.schemas import RAGSettings, TelemetryEvent

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None

logger = logging.getLogger("bilgem.session")


class SessionContext:
    """Tek bir kullanıcı oturumunun izole çalışma alanı."""

    def __init__(
        self,
        session_id: str,
        embedder: Any,
        batch_size: int = 32,
        output_root: Optional[Path] = None,
    ) -> None:
        self.session_id = session_id
        self.history: List[Dict[str, str]] = []
        self.settings: RAGSettings = RAGSettings()
        self.rag: HybridRAGPipeline = HybridRAGPipeline(
            embedder=embedder,
            rag_settings=self.settings,
            batch_size=batch_size,
        )
        self.uploaded_images: List[str] = []
        self.generated_images: List[str] = []
        self.active_mode: str = "Otomatik"
        self.reasoning_choice: str = "Otomatik"
        self.use_web: bool = True
        self.cancel_event: threading.Event = threading.Event()
        self.gen_lock: threading.Lock = threading.Lock()
        self._temp_dir: Path = (
            (output_root / session_id)
            if output_root is not None
            else Path(tempfile.mkdtemp(prefix=f"bilgem_sess_{session_id[:8]}_"))
        )
        self._temp_dir.mkdir(parents=True, exist_ok=True)

    @property
    def artifact_dir(self) -> Path:
        self._temp_dir.mkdir(parents=True, exist_ok=True)
        return self._temp_dir

    def reset_chat(self) -> None:
        self.cancel_event.set()
        self.history.clear()

    def cleanup(self) -> None:
        """Oturum sona erdiğinde geçici dosyaları ve bellek referanslarını temizler."""
        self.cancel_event.set()
        self.history.clear()
        self.rag.clear()
        self.uploaded_images.clear()
        self.generated_images.clear()
        if self._temp_dir.exists():
            shutil.rmtree(self._temp_dir, ignore_errors=True)


class SessionManager:
    """Sınırlı LRU oturum havuzu — bellek taşmasını ve oturumlar arası veri sızıntısını önler."""

    def __init__(
        self,
        embedder: Any,
        max_sessions: int = 64,
        batch_size: int = 32,
        output_root: Optional[Path] = None,
    ) -> None:
        self.embedder = embedder
        self.max_sessions = max(1, int(max_sessions))
        self.batch_size = batch_size
        self.output_root = output_root
        self._lock = threading.RLock()
        self._sessions: "OrderedDict[str, SessionContext]" = OrderedDict()

    def create_session_id(self) -> str:
        return f"sess_{uuid.uuid4().hex[:12]}"

    def get_or_create(self, session_id: Optional[str] = None) -> SessionContext:
        sid = (session_id or "").strip() or self.create_session_id()
        with self._lock:
            if sid in self._sessions:
                self._sessions.move_to_end(sid)
                return self._sessions[sid]
            ctx = SessionContext(
                session_id=sid,
                embedder=self.embedder,
                batch_size=self.batch_size,
                output_root=self.output_root,
            )
            self._sessions[sid] = ctx
            while len(self._sessions) > self.max_sessions:
                _, evicted = self._sessions.popitem(last=False)
                evicted.cleanup()
            return ctx

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            ctx = self._sessions.pop(session_id, None)
            if ctx is None:
                return False
            ctx.cleanup()
            return True

    def active_count(self) -> int:
        with self._lock:
            return len(self._sessions)


class TelemetryTracker:
    """Model yükleme, TTFT, token/sn, RAG, indeksleme, görsel üretme, VRAM ve RAM ölçümleri."""

    def __init__(self, max_events: int = 500) -> None:
        self._lock = threading.Lock()
        self._events: Deque[TelemetryEvent] = deque(maxlen=max_events)

    @staticmethod
    def current_ram_used_gb() -> float:
        if psutil is None:
            return 0.0
        proc = psutil.Process(os.getpid())
        return round(proc.memory_info().rss / (1024 ** 3), 3)

    def record(
        self,
        operation: str,
        duration_ms: float,
        ttft_ms: Optional[float] = None,
        tokens_per_sec: Optional[float] = None,
        vram_used_gb: float = 0.0,
        extra: Optional[Dict[str, Any]] = None,
    ) -> TelemetryEvent:
        ev = TelemetryEvent(
            operation=operation,
            duration_ms=round(float(duration_ms), 2),
            ttft_ms=round(float(ttft_ms), 2) if ttft_ms is not None else None,
            tokens_per_sec=round(float(tokens_per_sec), 2) if tokens_per_sec is not None else None,
            vram_used_gb=round(float(vram_used_gb), 2),
            ram_used_gb=self.current_ram_used_gb(),
            extra=extra or {},
        )
        with self._lock:
            self._events.append(ev)
        return ev

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            evs = list(self._events)
        by_op: Dict[str, List[TelemetryEvent]] = {}
        for e in evs:
            by_op.setdefault(e.operation, []).append(e)

        stats: Dict[str, Any] = {
            "total_events": len(evs),
            "process_ram_gb": self.current_ram_used_gb(),
            "operations": {},
        }
        for op, items in by_op.items():
            durs = [i.duration_ms for i in items]
            ttfts = [i.ttft_ms for i in items if i.ttft_ms is not None]
            tps = [i.tokens_per_sec for i in items if i.tokens_per_sec is not None]
            stats["operations"][op] = {
                "count": len(items),
                "avg_ms": round(sum(durs) / len(durs), 2),
                "last_ms": durs[-1],
                "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 2) if ttfts else None,
                "avg_tokens_per_sec": round(sum(tps) / len(tps), 2) if tps else None,
            }
        return stats
