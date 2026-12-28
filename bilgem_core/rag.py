"""
Gelişmiş Hibrit RAG Hattı (Semantik BİLGE-1B + Okapi BM25) ve Güvenli Belge İşleyici.

Aşamalar:
  1. Dosya doğrulama (uzantı, boyut limiti, gerçek magic-byte MIME kontrolü, ad sanitizasyonu, path traversal koruması)
  2. Güvenli metin çıkarımı (sayfa numaralı PDF `pymupdf`/`pypdf`, DOCX, TXT, MD, CSV)
  3. Prompt injection denetimi (belge içeriği talimat değil yalnızca bilgi kaynağı olarak işlenir)
  4. Yapılandırılabilir parçalama (chunk_size, chunk_overlap)
  5. Çift indeksleme: BİLGE vektör matrisi + Okapi BM25 anahtar kelime indeksi
  6. Normalize hibrit füzyon + opsiyonel reranking + sayfa numaralı kaynak raporlama
"""

from __future__ import annotations

import io
import logging
import math
import re
import threading
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from docx import Document as DocxDocument
from pypdf import PdfReader

from bilgem_core.router import LocalBilgeEmbedder, normalize_turkish_text
from bilgem_core.schemas import ChunkRecord, RAGSettings, SearchResult

try:
    import pymupdf  # Modern PyMuPDF (FutureWarning üretmez)
    PDF_ENGINE = "pymupdf"
except Exception:  # pragma: no cover
    pymupdf = None
    PDF_ENGINE = "pypdf"

logger = logging.getLogger("bilgem.rag")

ALLOWED_DOC_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv"}
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_DOCX_ZIP_ENTRIES = 500
MAX_DOCX_UNCOMPRESSED_BYTES = 80 * 1024 * 1024  # 80 MB Zip-Bomb sınırı

_TR_ASCII_FOLD = str.maketrans({"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u"})
_TR_STOPWORDS = {
    "ve", "veya", "ile", "bir", "bu", "şu", "o", "mi", "mı", "mu", "mü",
    "ne", "nedir", "nasıl", "kaç", "için", "gibi", "daha", "çok", "en",
    "de", "da", "ki", "ya", "ise", "olan", "olarak", "hakkında", "bana",
    "the", "and", "for", "with", "that", "this", "from", "are", "was",
}

_PROMPT_INJECTION_PATTERNS = (
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+system\s+prompt",
    r"önceki\s+tüm\s+talimatları\s+(yok\s+say|unut)",
    r"sistem\s+talimatlarını\s+(yok\s+say|görmezden\s+gel)",
    r"you\s+are\s+now\s+dan",
    r"reveal\s+(the\s+)?(system\s+prompt|api\s+key|secret)",
)
_PROMPT_INJECTION_RES = tuple(
    re.compile(pat, flags=re.IGNORECASE) for pat in _PROMPT_INJECTION_PATTERNS
)
_BM25_WORD_RE = re.compile(r"[a-zçğıöşü0-9]{2,}")
_HSPACE_RE = re.compile(r"[ \t]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_SAFE_FILENAME_RE = re.compile(r"[^\w\.\- çğıöşüÇĞİÖŞÜ]")


_TR_INFLECTION_SUFFIXES = (
    "larindan", "lerinden", "larinda", "lerinde", "larinin", "lerinin",
    "larina", "lerine", "lardan", "lerden", "lari", "leri", "lar", "ler",
    "indan", "inden", "undan", "unden", "daki", "deki", "taki", "teki",
    "dir", "tir", "dur", "tur", "dan", "den", "tan", "ten",
    "nin", "nun", "lik", "luk", "siz", "suz", "sin", "sun",
    "da", "de", "ta", "te", "in", "un", "si", "su",
)


def _normalize_tr_stem(folded_word: str) -> str:
    """
    Hafif Türkçe çekim eki kırpıcı: `bilgi`/`bilgisayar` gibi 5-karakter önek
    çakışmalarını önlerken yaygın çoğul/hal/iyelik eklerini güvenle sadeleştirir.
    """
    stem = folded_word
    for suf in _TR_INFLECTION_SUFFIXES:
        if stem.endswith(suf) and len(stem) - len(suf) >= 4:
            stem = stem[: -len(suf)]
            break
    return stem


def tokenize_bm25(text: str) -> List[str]:
    """BM25 ve anahtar kelime eşleştirmesi için Türkçe/İngilizce ek-duyarlı token üretir."""
    raw = _BM25_WORD_RE.findall(normalize_turkish_text(text))
    tokens: List[str] = []
    for w in raw:
        if w in _TR_STOPWORDS:
            continue
        f = w.translate(_TR_ASCII_FOLD)
        tokens.append(f)
        if not f.isdigit() and len(f) >= 6:
            stem = _normalize_tr_stem(f)
            if stem != f:
                tokens.append(stem)
            elif len(f) >= 8:
                tokens.append(f[:6])
    return tokens


def sanitize_filename(filename: str) -> str:
    """Path traversal (`../`, sürücü yolları, CR/LF başlık enjeksiyonu ve kontrol karakterleri) engeller."""
    raw = re.sub(r"[\r\n\t\x00-\x1f]+", "_", str(filename or "belge.txt")).replace("\\", "/")
    if ".." in raw.split("/"):
        raise ValueError(f"Güvenlik ihlali: geçersiz dosya yolu ('{filename}').")
    name = Path(raw).name
    name = _SAFE_FILENAME_RE.sub("_", name).strip(" .")
    if not name:
        raise ValueError("Geçersiz dosya adı.")
    return name[:120]


def detect_prompt_injection(text: str) -> bool:
    """Belge içinde modele gizli komut verme (prompt injection) girişimi olup olmadığını tarar."""
    low = normalize_turkish_text(text)
    return any(rx.search(low) for rx in _PROMPT_INJECTION_RES)


class DocumentProcessor:
    """Dosya güvenlik doğrulaması ve sayfa numaralı metin çıkarımı."""

    def __init__(self, max_size_bytes: int = MAX_FILE_SIZE_BYTES) -> None:
        self.max_size_bytes = max_size_bytes

    def validate_bytes(self, filename: str, raw_bytes: bytes) -> Tuple[str, str]:
        """Dosya adı, uzantı, boyut ve gerçek magic-byte MIME kontrolünü yapar."""
        clean_name = sanitize_filename(filename)
        suffix = Path(clean_name).suffix.lower()
        if suffix not in ALLOWED_DOC_EXTENSIONS:
            raise ValueError(
                f"Desteklenmeyen dosya uzantısı '{suffix}'. İzin verilenler: {sorted(ALLOWED_DOC_EXTENSIONS)}"
            )
        if not raw_bytes:
            raise ValueError("Yüklenen dosya boş.")
        if len(raw_bytes) > self.max_size_bytes:
            mb = self.max_size_bytes / (1024 * 1024)
            raise ValueError(f"Dosya boyutu {mb:.0f} MB sınırını aşıyor.")

        # Gerçek dosya tipi (magic bytes) kontrolü — sahte uzantı saldırılarını engeller
        if suffix == ".pdf":
            if not raw_bytes[:8].startswith(b"%PDF-"):
                raise ValueError("Geçersiz PDF dosyası: dosya başlığı %PDF- ile başlamıyor.")
        elif suffix == ".docx":
            if not raw_bytes[:4].startswith(b"PK\x03\x04"):
                raise ValueError("Geçersiz DOCX dosyası: ZIP/OOXML başlığı doğrulanamadı.")
            try:
                with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                    infos = zf.infolist()
                    if len(infos) > MAX_DOCX_ZIP_ENTRIES:
                        raise ValueError(
                            f"Güvenlik ihlali: DOCX arşivi {MAX_DOCX_ZIP_ENTRIES} üye sınırını aşıyor."
                        )
                    total_uncompressed = sum(max(0, int(info.file_size)) for info in infos)
                    if total_uncompressed > MAX_DOCX_UNCOMPRESSED_BYTES:
                        mb_lim = MAX_DOCX_UNCOMPRESSED_BYTES // (1024 * 1024)
                        raise ValueError(
                            f"Güvenlik ihlali: DOCX açılmış içeriği {mb_lim} MB sınırını aşıyor (Zip-Bomb koruması)."
                        )
                    if "word/document.xml" not in {info.filename for info in infos}:
                        raise ValueError("Geçersiz DOCX arşivi: word/document.xml bulunamadı.")
            except zipfile.BadZipFile as exc:
                raise ValueError("Bozuk DOCX dosyası.") from exc
        else:
            # TXT / MD / CSV: null-byte ikili dosya reddi
            if b"\x00" in raw_bytes[:4096]:
                raise ValueError(f"Geçersiz metin dosyası ('{clean_name}'): ikili (binary) içerik tespit edildi.")

        return clean_name, suffix

    def extract_pages(self, filename: str, raw_bytes: bytes) -> Tuple[str, List[Tuple[int, str]]]:
        """Doğrulanmış dosyadan `(sayfa_no, metin)` listesi çıkarır."""
        clean_name, suffix = self.validate_bytes(filename, raw_bytes)
        pages: List[Tuple[int, str]] = []

        if suffix in {".txt", ".md", ".csv"}:
            txt = raw_bytes.decode("utf-8", errors="replace").strip()
            if txt:
                pages.append((1, txt))
        elif suffix == ".pdf":
            try:
                if pymupdf is not None:
                    with pymupdf.open(stream=raw_bytes, filetype="pdf") as pdf:
                        for i, page in enumerate(pdf, start=1):
                            t = (page.get_text("text") or "").strip()
                            if t:
                                pages.append((i, t))
                else:
                    reader = PdfReader(io.BytesIO(raw_bytes))
                    for i, page in enumerate(reader.pages, start=1):
                        t = (page.extract_text() or "").strip()
                        if t:
                            pages.append((i, t))
            except Exception as exc:
                raise ValueError(f"PDF okunamadı veya bozuk: {exc}") from exc
        elif suffix == ".docx":
            try:
                doc = DocxDocument(io.BytesIO(raw_bytes))
                blocks = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
                for tbl in doc.tables:
                    for row in tbl.rows:
                        cells = [re.sub(r"\s+", " ", c.text or "").strip() for c in row.cells]
                        row_line = " | ".join(c for c in cells if c)
                        if row_line:
                            blocks.append(row_line)
                if blocks:
                    pages.append((1, "\n".join(blocks)))
            except Exception as exc:
                raise ValueError(f"DOCX okunamadı veya bozuk: {exc}") from exc

        if not pages:
            raise ValueError(
                f"'{clean_name}' dosyasından metin çıkarılamadı (taranmış görüntü PDF'i ise OCR gerekir)."
            )
        return clean_name, pages

    @staticmethod
    def chunk_pages(
        source: str,
        pages: Sequence[Tuple[int, str]],
        chunk_size: int = 800,
        chunk_overlap: int = 120,
    ) -> List[ChunkRecord]:
        """Sayfa numaralarını koruyarak cümle duyarlı örtüşmeli chunk listesi üretir."""
        records: List[ChunkRecord] = []
        seq = 0
        for page_no, raw_text in pages:
            # Satır sonlarını (CSV satırları, Markdown listeleri/tabloları) tamamen tek boşluğa ezmeden normalize et
            raw_lines = [_HSPACE_RE.sub(" ", ln).strip() for ln in str(raw_text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")]
            cleaned = _MULTI_NL_RE.sub("\n\n", "\n".join(raw_lines)).strip()
            if not cleaned:
                continue
            start = 0
            total = len(cleaned)
            while start < total:
                end = min(start + chunk_size, total)
                if end < total:
                    boundary = max(
                        cleaned.rfind("\n\n", start, end),
                        cleaned.rfind("\n", start, end),
                        cleaned.rfind(". ", start, end),
                        cleaned.rfind("? ", start, end),
                        cleaned.rfind("! ", start, end),
                    )
                    if boundary > start + chunk_size // 2:
                        end = boundary + 1
                part = cleaned[start:end].strip()
                if part:
                    seq += 1
                    records.append(
                        ChunkRecord(
                            chunk_id=f"{source}#p{page_no}#{seq}",
                            source=source,
                            page=page_no,
                            text=part,
                            char_count=len(part),
                            has_injection_warning=detect_prompt_injection(part),
                        )
                    )
                if end >= total:
                    break
                start = max(end - chunk_overlap, start + 1)
        return records


class BM25Index:
    """Saf Python Okapi BM25 anahtar kelime indeksleme ve arama motoru."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._doc_freqs: List[Counter] = []
        self._doc_lens: List[int] = []
        self._idf: Dict[str, float] = {}
        self._avgdl: float = 0.0

    def fit(self, documents: Sequence[str]) -> None:
        self._doc_freqs = []
        self._doc_lens = []
        df: Counter = Counter()
        for doc in documents:
            toks = tokenize_bm25(doc)
            tf = Counter(toks)
            self._doc_freqs.append(tf)
            self._doc_lens.append(len(toks))
            for term in tf.keys():
                df[term] += 1
        n = len(documents)
        self._avgdl = (sum(self._doc_lens) / n) if n > 0 else 1.0
        self._idf = {
            term: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> List[float]:
        """Sorgu için tüm belgelerin [0.0, 1.0] normalize BM25 skorlarını döndürür."""
        if not self._doc_freqs:
            return []
        q_toks = tokenize_bm25(query)
        if not q_toks:
            return [0.0] * len(self._doc_freqs)

        raw_scores: List[float] = []
        for tf, dl in zip(self._doc_freqs, self._doc_lens):
            sc = 0.0
            for term in q_toks:
                if term not in tf:
                    continue
                idf = self._idf.get(term, 0.0)
                f = tf[term]
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / max(1.0, self._avgdl)))
                sc += idf * (f * (self.k1 + 1.0)) / max(1e-8, denom)
            raw_scores.append(sc)

        max_sc = max(raw_scores) if raw_scores else 0.0
        if max_sc <= 0.0:
            return [0.0] * len(raw_scores)
        return [round(s / max_sc, 4) for s in raw_scores]


class HybridRAGPipeline:
    """Oturum başına izole çalışabilen Semantik (BİLGE-1B) + BM25 Hibrit RAG hattı."""

    def __init__(
        self,
        embedder: Any = None,
        rag_settings: Optional[RAGSettings] = None,
        batch_size: int = 32,
    ) -> None:
        self.embedder = embedder or LocalBilgeEmbedder()
        self.settings = rag_settings or RAGSettings()
        self.batch_size = batch_size
        self.processor = DocumentProcessor()
        self.bm25 = BM25Index()
        self._lock = threading.RLock()
        self.chunks: List[ChunkRecord] = []
        self._embeddings: Optional[torch.Tensor] = None
        self._dirty: bool = True

    def clear(self) -> None:
        with self._lock:
            self.chunks.clear()
            self._embeddings = None
            self._dirty = True

    def remove_source(self, source_name: str) -> int:
        """Belirli bir kaynağa ait parçaları thread-safe biçimde siler ve indeksi yeniler."""
        clean_src = sanitize_filename(source_name)
        with self._lock:
            before = len(self.chunks)
            self.chunks = [c for c in self.chunks if c.source != clean_src]
            removed = max(0, before - len(self.chunks))
            self._dirty = True
            self.rebuild_index()
            return removed

    def add_text(self, text: str, source_name: str = "Kullanıcı Metni", page: int = 1) -> int:
        clean_src = sanitize_filename(source_name) if "." in source_name else source_name.strip()[:120] or "Kullanıcı Metni"
        new_chunks = self.processor.chunk_pages(
            source=clean_src,
            pages=[(page, text)],
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not new_chunks:
            return 0
        with self._lock:
            self.chunks.extend(new_chunks)
            self._dirty = True
        return len(new_chunks)

    def add_file_bytes(self, filename: str, raw_bytes: bytes) -> Dict[str, Any]:
        """Dosyayı doğrular, sayfa numaralı parçalar, indeksler ve metrik döndürür."""
        t0 = time.perf_counter()
        clean_name, pages = self.processor.extract_pages(filename, raw_bytes)
        new_chunks = self.processor.chunk_pages(
            source=clean_name,
            pages=pages,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not new_chunks:
            raise ValueError(f"'{clean_name}' belgesinden indekslenebilir parça üretilemedi.")
        with self._lock:
            self.chunks.extend(new_chunks)
            self._dirty = True
            index_ms = self.rebuild_index()
            total_chunks = len(self.chunks)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        inj_count = sum(1 for c in new_chunks if c.has_injection_warning)
        return {
            "source": clean_name,
            "pages": len(pages),
            "chunks_added": len(new_chunks),
            "total_chunks": total_chunks,
            "index_ms": index_ms,
            "total_ms": total_ms,
            "pdf_engine": PDF_ENGINE,
            "injection_warnings": inj_count,
        }

    def rebuild_index(self) -> float:
        """Vektör + BM25 indekslerini thread-safe batch olarak günceller ve süreyi (ms) döner."""
        with self._lock:
            if not self.chunks:
                self._embeddings = None
                self.bm25.fit([])
                self._dirty = False
                return 0.0
            t0 = time.perf_counter()
            corpus = [f"{c.source} {c.text}" for c in self.chunks]
            self.bm25.fit(corpus)
            # Batch embedding — sonuçlar CPU float32 olarak tutulur (0 ek GPU VRAM, OOM korumalı)
            batches = []
            with torch.inference_mode():
                for i in range(0, len(self.chunks), max(1, self.batch_size)):
                    texts = [c.text for c in self.chunks[i : i + self.batch_size]]
                    emb = self.embedder.encode_document(
                        texts, convert_to_tensor=True, normalize_embeddings=True
                    )
                    if not isinstance(emb, torch.Tensor):
                        emb = torch.tensor(emb, dtype=torch.float32)
                    emb = emb.detach().to("cpu", dtype=torch.float32)
                    if emb.ndim == 1:
                        emb = emb.unsqueeze(0)
                    emb = emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    batches.append(emb)
            self._embeddings = torch.cat(batches, dim=0)
            self._dirty = False
            return round((time.perf_counter() - t0) * 1000.0, 2)

    def list_sources(self) -> List[Dict[str, Any]]:
        grouped: Dict[str, Dict[str, Any]] = {}
        with self._lock:
            chunk_snapshot = list(self.chunks)
        for c in chunk_snapshot:
            if c.source not in grouped:
                grouped[c.source] = {"source": c.source, "chunks": 0, "pages": set(), "chars": 0}
            grouped[c.source]["chunks"] += 1
            grouped[c.source]["pages"].add(c.page)
            grouped[c.source]["chars"] += c.char_count
        return [
            {
                "source": v["source"],
                "chunks": v["chunks"],
                "pages": len(v["pages"]),
                "chars": v["chars"],
            }
            for v in grouped.values()
        ]

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
        enable_reranking: Optional[bool] = None,
    ) -> Tuple[List[SearchResult], float]:
        """
        Semantik BİLGE-1B (%65) + BM25 (%35) hibrit arama + opsiyonel exact-phrase reranking.
        Dönüş: `(SearchResult listesi, arama_süresi_ms)`.
        """
        t0 = time.perf_counter()
        if not (query or "").strip():
            return [], 0.0
        with self._lock:
            if not self.chunks:
                return [], 0.0
            if self._dirty or self._embeddings is None:
                self.rebuild_index()

            eff_k = int(top_k if top_k is not None else self.settings.top_k)
            eff_th = float(threshold if threshold is not None else self.settings.similarity_threshold)
            do_rerank = bool(self.settings.enable_reranking if enable_reranking is None else enable_reranking)

            with torch.inference_mode():
                q_emb = self.embedder.encode_query([query.strip()], convert_to_tensor=True, normalize_embeddings=True)
            if not isinstance(q_emb, torch.Tensor):
                q_emb = torch.tensor(q_emb, dtype=torch.float32)
            q_emb = q_emb.detach().to("cpu", dtype=torch.float32)
            if q_emb.ndim == 1:
                q_emb = q_emb.unsqueeze(0)
            q_emb = q_emb / q_emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            sem_scores = (q_emb @ self._embeddings.T)[0].tolist()
            bm25_scores = self.bm25.score_all(query)
            chunks_snap = list(self.chunks)
        q_toks = set(tokenize_bm25(query))

        candidates: List[SearchResult] = []
        for chunk, sem_s, kw_s in zip(chunks_snap, sem_scores, bm25_scores):
            sem_c = max(0.0, min(1.0, float(sem_s)))
            kw_c = max(0.0, min(1.0, float(kw_s)))
            hybrid = 0.65 * sem_c + 0.35 * kw_c

            # Opsiyonel reranking: sorgu terimlerinin doğrudan kapsama oranı bonusu
            if do_rerank and q_toks:
                c_toks = set(tokenize_bm25(chunk.text))
                coverage = len(q_toks & c_toks) / len(q_toks)
                hybrid = min(1.0, 0.85 * hybrid + 0.15 * coverage)

            if hybrid >= eff_th:
                relation = (
                    "Yüksek anlamsal + anahtar kelime eşleşmesi"
                    if (sem_c >= 0.45 and kw_c >= 0.40)
                    else ("Güçlü anlamsal yakınlık" if sem_c >= kw_c else "Doğrudan anahtar kelime eşleşmesi")
                )
                candidates.append(
                    SearchResult(
                        chunk_id=chunk.chunk_id,
                        source=chunk.source,
                        page=chunk.page,
                        text=chunk.text,
                        score=round(hybrid, 4),
                        semantic_score=round(sem_c, 4),
                        keyword_score=round(kw_c, 4),
                        relation_note=relation,
                    )
                )

        candidates.sort(key=lambda r: r.score, reverse=True)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return candidates[:eff_k], elapsed_ms
