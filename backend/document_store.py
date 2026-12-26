"""
Ultra hızlı belge okuma (PyMuPDF / fitz öncelikli), Türkçe cümle duyarlı
parçalama (chunking) ve bilgi havuzu yönetimi (v4.0 Pro — %100 BİLGE).

Desteklenen formatlar (yalnızca metin & belge): PDF, DOCX, TXT, MD, CSV.
"""

from __future__ import annotations

import io
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from docx import Document as DocxDocument

# En hızlı C++ PDF motoru: PyMuPDF (fitz), kurulu değilse pypdf yedeği
try:
    import fitz  # type: ignore

    PDF_ENGINE = "pymupdf"
except Exception:
    fitz = None
    PDF_ENGINE = "pypdf"

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".pdf", ".docx"}

# Başlangıç örnek bilgi havuzu — sistem açılır açılmaz BİLGE RAG test edilebilir
DEFAULT_KNOWLEDGE_CHUNKS: List[Dict[str, str]] = [
    {
        "text": (
            "TÜBİTAK BİLGEM tarafından geliştirilen Bilge-embedding-1B, Türkçe anlamsal arama, "
            "belge geri getirme (RAG) ve metin benzerliği görevleri için optimize edilmiş "
            "çift yönlü (bidirectional) 1 milyar parametreli yerli bir embedding modelidir. "
            "Sorgular için encode_query, belgeler için encode_document yöntemlerini kullanır."
        ),
        "source": "BİLGEM Teknik Özeti",
    },
    {
        "text": (
            "BİLGEM AI v4.0 Pro mimarisinde merkez anlamsal arama motoru olarak "
            "BILGEM-AI/Bilge-embedding-1B (CUDA FP16), sohbet ve yanıt üretimi için ise "
            "unsloth/Qwen3-8B-bnb-4bit (hazır 4-bit, enable_thinking=False) modeli sunucu açılışında "
            "belleğe ön yüklemeli (pre-load) olarak alınır. Çok turlu hafıza, 4 asistan modu, "
            "0.35 eşikli akıllı web filtresi ve PyMuPDF (fitz) hızlı belge tarama ile yüksek performans sunar."
        ),
        "source": "BİLGEM Teknik Özeti",
    },
    {
        "text": (
            "Grip virüsü her yıl antijenik yapısını değiştirdiği için grip aşısının "
            "her sonbahar döneminde yeniden yaptırılması sağlık uzmanlarınca önerilir."
        ),
        "source": "Sağlık Rehberi",
    },
    {
        "text": (
            "Tetanoz aşısı yaklaşık on yıl boyunca koruyuculuk sağlar; bu süre dolduğunda "
            "bağışıklığın devamı için hatırlatma (rapel) dozu yaptırılması gerekir."
        ),
        "source": "Sağlık Rehberi",
    },
    {
        "text": (
            "4857 sayılı İş Kanunu'na göre yıllık ücretli izin süresi, hizmet süresi "
            "1 yıldan 5 yıla kadar (beş yıl dâhil) olan işçiler için 14 günden az olamaz. "
            "5 yıldan fazla 15 yıldan az olanlar için en az 20 gün, 15 yıl ve daha fazla "
            "olanlar için en az 26 gün yıllık izin hakkı tanınır."
        ),
        "source": "İş Hukuku Özeti",
    },
    {
        "text": (
            "FastAPI, Python tabanlı yüksek performanslı ve asenkron (ASGI) bir web çerçevesidir. "
            "Server-Sent Events (SSE) akışı ile yapay zekâ yanıtlarını token token düşük gecikmeyle "
            "istemciye iletmek ve Pydantic ile otomatik veri doğrulaması yapmak için idealdir."
        ),
        "source": "Mimari Notları",
    },
]


def split_into_chunks(text: str, max_chars: int = 800, overlap: int = 120) -> List[str]:
    """Metni cümle sınırlarını koruyarak örtüşmeli (overlapping) parçalara böler."""
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return []

    chunks: List[str] = []
    start = 0
    total_len = len(cleaned)

    while start < total_len:
        end = min(start + max_chars, total_len)
        if end < total_len:
            boundary = max(
                cleaned.rfind(". ", start, end),
                cleaned.rfind("? ", start, end),
                cleaned.rfind("! ", start, end),
            )
            if boundary > start + max_chars // 2:
                end = boundary + 1

        part = cleaned[start:end].strip()
        if part:
            chunks.append(part)

        if end >= total_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


def _extract_pdf_fast(raw_bytes: bytes) -> str:
    """Önce PyMuPDF (fitz), erişilemezse pypdf ile hızlı PDF metin çıkarımı yapar."""
    if fitz is not None:
        with fitz.open(stream=raw_bytes, filetype="pdf") as pdf_doc:
            pages = [page.get_text("text") or "" for page in pdf_doc]
        return "\n".join(pages).strip()

    reader = PdfReader(io.BytesIO(raw_bytes))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()


def extract_text_from_bytes(filename: str, raw_bytes: bytes) -> str:
    """Yüklenen belge baytlarından uzantıya göre metin çıkarır (yalnızca PDF/DOCX/TXT/MD/CSV)."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Desteklenmeyen dosya türü '{suffix}'. İzin verilenler: {allowed}")

    if not raw_bytes:
        raise ValueError("Yüklenen dosya boş.")

    if suffix in {".txt", ".md", ".csv"}:
        return raw_bytes.decode("utf-8", errors="ignore")

    if suffix == ".pdf":
        return _extract_pdf_fast(raw_bytes)

    if suffix == ".docx":
        doc = DocxDocument(io.BytesIO(raw_bytes))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paragraphs).strip()

    raise ValueError(f"İşlenemeyen dosya türü: {suffix}")


class DocumentStore:
    """Bellek içi belge deposu; yeni belge eklendiğinde toplu embedding indeksini işaretler."""

    def __init__(self) -> None:
        self._chunks: List[Dict[str, str]] = [dict(c) for c in DEFAULT_KNOWLEDGE_CHUNKS]
        self.is_dirty: bool = True

    @property
    def chunks(self) -> List[Dict[str, str]]:
        return self._chunks

    def add_text(self, text: str, source_name: str = "Kullanıcı Metni") -> int:
        """Ham metni parçalara bölerek bilgi havuzuna ekler."""
        parts = split_into_chunks(text)
        if not parts:
            return 0
        clean_source = source_name.strip() or "Kullanıcı Metni"
        self._chunks.extend({"text": p, "source": clean_source} for p in parts)
        self.is_dirty = True
        return len(parts)

    def add_file_bytes(self, filename: str, raw_bytes: bytes) -> Tuple[str, int, str, float]:
        """
        Dosya içeriğini okur, parçalar, havuza ekler ve
        (dosya_adı, parça_sayısı, önizleme, okuma_süresi_ms) döndürür.
        """
        t0 = time.perf_counter()
        text = extract_text_from_bytes(filename, raw_bytes)
        if not text.strip():
            raise ValueError(f"'{filename}' dosyasından okunabilir metin çıkarılamadı.")
        clean_name = Path(filename).name
        count = self.add_text(text, source_name=clean_name)
        read_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        preview = re.sub(r"\s+", " ", text).strip()[:220]
        return clean_name, count, preview, read_ms

    def get_chunks_for_source(self, source_name: str, limit: int = 3) -> List[Dict[str, str]]:
        """Belirli bir kaynak adına ait ilk N parçayı döndürür."""
        return [c for c in self._chunks if c["source"] == source_name][:limit]

    def delete_source(self, source_name: str) -> int:
        """Belirtilen kaynak adına ait tüm parçaları siler."""
        before = len(self._chunks)
        self._chunks = [c for c in self._chunks if c["source"] != source_name]
        removed = before - len(self._chunks)
        if removed > 0:
            self.is_dirty = True
        return removed

    def reset_to_defaults(self) -> None:
        """Bilgi havuzunu başlangıç durumuna sıfırlar."""
        self._chunks = [dict(c) for c in DEFAULT_KNOWLEDGE_CHUNKS]
        self.is_dirty = True

    def list_sources(self) -> List[Dict[str, object]]:
        """Kaynak bazında parça ve karakter sayılarını özetler."""
        grouped: Dict[str, List[str]] = defaultdict(list)
        for chunk in self._chunks:
            grouped[chunk["source"]].append(chunk["text"])
        return [
            {
                "source": src,
                "chunk_count": len(texts),
                "char_count": sum(len(t) for t in texts),
            }
            for src, texts in grouped.items()
        ]
