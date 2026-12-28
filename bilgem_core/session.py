"""
Oturum İzolasyonu (`SessionManager`), Çift Katmanlı Sohbet Hafızası (`DualLayerMemory`)
ve Performans Telemetri Takibi (`TelemetryTracker`).

Çift Katmanlı Sohbet Hafızası:
  1. Kısa Süreli Pencere (Short-Term Window): Son 10 mesaj (`user`/`assistant` çiftleri)
     doğrudan sohbet şablonuna (`apply_chat_template`) aktarılır.
  2. Uzun Süreli BİLGE-1B Anlamsal Bellek: 10 mesajdan daha eski konuşma turları atılmaz;
     `Bilge-embedding-1B` ile vektörleştirilip hafif CPU belleğinde saklanır. Yeni soru
     geldiğinde kosinüs benzerliği >= 0.45 olan en alakalı 2–3 eski konuşma parçası
     `[Önceki Sohbetten Hatırlananlar]` olarak sistem bağlamına eklenir.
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
from typing import Any, Deque, Dict, List, Optional, Tuple

import torch

from bilgem_core.rag import HybridRAGPipeline
from bilgem_core.schemas import RAGSettings, TelemetryEvent

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None

logger = logging.getLogger("bilgem.session")


class DualLayerMemory:
    """
    Oturum içi Çift Katmanlı Sohbet Hafızası:
      - Kısa süreli pencere: son `short_term_messages` (varsayılan 10) mesaj.
      - Uzun süreli anlamsal bellek: pencere dışına çıkan eski turlar BİLGE-1B ile
        vektörleştirilerek saklanır ve `>= min_similarity` (0.45) eşiğiyle geri çağrılır.
    """

    def __init__(
        self,
        embedder: Any,
        short_term_messages: int = 10,
        max_archive_entries: int = 200,
    ) -> None:
        self.embedder = embedder
        self.short_term_messages = max(2, int(short_term_messages))
        self.max_archive_entries = max(10, int(max_archive_entries))
        self._lock = threading.RLock()
        self._archive_texts: List[str] = []
        self._archive_vectors: Optional[torch.Tensor] = None  # CPU float32 [N, D] — sıfır ek VRAM
        self._archived_msg_count: int = 0

    def _encode_doc_cpu(self, texts: List[str]) -> torch.Tensor:
        with torch.inference_mode():
            emb = self.embedder.encode_document(
                texts, convert_to_tensor=True, normalize_embeddings=True
            )
        if not isinstance(emb, torch.Tensor):
            emb = torch.tensor(emb, dtype=torch.float32)
        emb = emb.detach().to("cpu", dtype=torch.float32)
        if emb.ndim == 1:
            emb = emb.unsqueeze(0)
        norms = emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return emb / norms

    def _encode_query_cpu(self, query: str) -> torch.Tensor:
        with torch.inference_mode():
            emb = self.embedder.encode_query(
                [query], convert_to_tensor=True, normalize_embeddings=True
            )
        if not isinstance(emb, torch.Tensor):
            emb = torch.tensor(emb, dtype=torch.float32)
        emb = emb.detach().to("cpu", dtype=torch.float32)
        if emb.ndim == 1:
            emb = emb.unsqueeze(0)
        norms = emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return emb / norms

    def sync_overflow(self, full_history: List[Dict[str, str]]) -> int:
        """
        Son `short_term_messages` (10) mesaj dışına taşan eski mesaj çiftlerini
        BİLGE-1B vektör arşivine aktarır. Yeni arşivlenen parça sayısını döndürür.
        """
        with self._lock:
            overflow_end = len(full_history) - self.short_term_messages
            if overflow_end <= self._archived_msg_count:
                return 0

            new_entries: List[str] = []
            idx = self._archived_msg_count
            while idx < overflow_end:
                cur = full_history[idx]
                if (
                    idx + 1 < overflow_end
                    and cur.get("role") == "user"
                    and full_history[idx + 1].get("role") == "assistant"
                ):
                    u_txt = str(cur.get("content", "")).strip()[:420]
                    a_txt = str(full_history[idx + 1].get("content", "")).strip()[:420]
                    if u_txt or a_txt:
                        new_entries.append(f"Kullanıcı: {u_txt} | Asistan: {a_txt}")
                    idx += 2
                else:
                    role_lbl = "Kullanıcı" if cur.get("role") == "user" else "Asistan"
                    txt = str(cur.get("content", "")).strip()[:500]
                    if txt:
                        new_entries.append(f"{role_lbl}: {txt}")
                    idx += 1

            self._archived_msg_count = idx
            if not new_entries:
                return 0

            try:
                vecs = self._encode_doc_cpu(new_entries)
            except Exception as exc:
                logger.warning("Anlamsal bellek vektörleştirme hatası: %s", exc)
                return 0

            self._archive_texts.extend(new_entries)
            if self._archive_vectors is None:
                self._archive_vectors = vecs
            else:
                self._archive_vectors = torch.cat([self._archive_vectors, vecs], dim=0)

            # Maksimum arşiv sınırını koru
            if len(self._archive_texts) > self.max_archive_entries:
                excess = len(self._archive_texts) - self.max_archive_entries
                self._archive_texts = self._archive_texts[excess:]
                self._archive_vectors = self._archive_vectors[excess:]

            return len(new_entries)

    def get_short_term_window(self, full_history: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """Model bağlamına verilecek son 10 mesajlık kısa süreli pencereyi döndürür."""
        return list(full_history[-self.short_term_messages :])

    def recall(
        self,
        query: str,
        top_k: int = 3,
        min_similarity: float = 0.45,
    ) -> List[Tuple[str, float]]:
        """
        Mevcut soruyla kosinüs benzerliği >= `min_similarity` (0.45) olan
        en alakalı 2–3 eski konuşma parçasını geri çağırır.
        """
        q = (query or "").strip()
        if not q:
            return []
        with self._lock:
            if not self._archive_texts or self._archive_vectors is None:
                return []
            try:
                q_vec = self._encode_query_cpu(q)
                sims = (q_vec @ self._archive_vectors.T).squeeze(0)
                if sims.ndim == 0:
                    scores = [float(sims.item())]
                else:
                    scores = [float(x) for x in sims.tolist()]
            except Exception as exc:
                logger.warning("Anlamsal bellek geri çağırma hatası: %s", exc)
                return []

            ranked = sorted(
                ((self._archive_texts[i], sc) for i, sc in enumerate(scores) if sc >= min_similarity),
                key=lambda item: item[1],
                reverse=True,
            )
            return ranked[: max(1, min(3, int(top_k)))]

    def archive_count(self) -> int:
        with self._lock:
            return len(self._archive_texts)

    def clear(self) -> None:
        with self._lock:
            self._archive_texts.clear()
            self._archive_vectors = None
            self._archived_msg_count = 0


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
        self._lock = threading.RLock()
        self.history: List[Dict[str, str]] = []
        self.memory: DualLayerMemory = DualLayerMemory(embedder=embedder, short_term_messages=10)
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

    def record_turn(self, user_message: str, assistant_message: str) -> None:
        """Yeni konuşma turunu thread-safe biçimde kaydeder ve 10 mesajı aşan turları BİLGE-1B arşivine aktarır."""
        with self._lock:
            self.history.append({"role": "user", "content": str(user_message or "")})
            self.history.append({"role": "assistant", "content": str(assistant_message or "")})
            self.memory.sync_overflow(self.history)

    def reset_chat(self) -> None:
        """Yeni Sohbet: hem kısa süreli pencereyi hem uzun süreli BİLGE-1B anlamsal belleğini sıfırlar."""
        self.cancel_event.set()
        with self._lock:
            self.history.clear()
            self.memory.clear()

    def sync_history(self, messages: List[Dict[str, str]]) -> None:
        """
        Sohbet geçişi, Düzenle & Tekrar Gönder veya Yeniden Üret sırasında backend
        oturum geçmişini ve BİLGE-1B uzun süreli belleğini istemci durumuyla eşitler.
        """
        with self._lock:
            self.history.clear()
            self.memory.clear()
            for m in messages or []:
                role = str(m.get("role", "")).strip().lower()
                if role not in ("user", "assistant"):
                    continue
                content = str(m.get("content", ""))
                self.history.append({"role": role, "content": content})
            self.memory.sync_overflow(self.history)

    def cleanup(self) -> None:
        """Oturum sona erdiğinde geçici dosyaları ve bellek referanslarını temizler."""
        self.cancel_event.set()
        with self._lock:
            self.history.clear()
            self.memory.clear()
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
