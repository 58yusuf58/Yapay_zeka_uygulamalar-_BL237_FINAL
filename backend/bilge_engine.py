"""
BİLGE Çekirdek Motoru (v3.2 — %100 BİLGE, Pre-Load & Ultra Hızlı Belge RAG):
- Merkez Embedding & RAG : BILGEM-AI/Bilge-embedding-1B (CUDA, FP16, toplu batch vektörleştirme)
- Merkez Türkçe LLM      : OrkhonAI/Tigin-9B-Instruct (BİLGE-9B tabanlı, 4-bit NF4, float16 compute)
- Pre-Load Mimarisi      : GPU modunda her iki model sunucu açılışında hemen belleğe yüklenir (lazy loading yok)
- Akıllı 4 Rotalı Router : chat | rag | code | web (görsel / Vision kodu tamamen kaldırıldı)
- Gerçek Zamanlı SSE Streaming (TextIteratorStreamer)
"""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import re
import threading
import time
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

import torch

from backend.config import settings
from backend.document_store import DocumentStore
from backend.schemas import ChatResponse, SourceItem
from backend.tools import (
    get_tr_date_str,
    get_tr_time_str,
    safe_math,
    web_search_candidates,
)

# Doğal Türkiye Türkçesi sistem yönergesi ("Ben Sen..." / "tasarlanmışım" bozuk ifadelerini önler)
SYSTEM_PROMPT_TR = (
    "Adın BİLGEM AI. Türkçe konuşan, doğal, samimi ve net yanıtlar veren bir yapay zekâ asistanısın. "
    "Asla 'Ben Sen...' veya 'tasarlanmışım' gibi bozuk ifadeler kullanma; her zaman düzgün, akıcı ve doğal Türkiye Türkçesiyle konuş."
)

# Geçerli 4 router rotası
VALID_ROUTES = ("chat", "rag", "code", "web")

# Türkçe karakter duyarlı küçük harfe çevirme tablosu
_TR_LOWER_MAP = str.maketrans({"I": "ı", "İ": "i", "Ğ": "ğ", "Ü": "ü", "Ş": "ş", "Ö": "ö", "Ç": "ç"})

# Türkçe arama gürültüsünü azaltan durak kelimeler
_TR_STOPWORDS = {
    "ve", "veya", "ile", "bir", "bu", "şu", "o", "mi", "mı", "mu", "mü",
    "ne", "nedir", "nasıl", "kaç", "için", "gibi", "daha", "çok", "en",
    "de", "da", "ki", "ya", "ise", "olan", "olarak", "hakkında", "bana",
    "bilgi", "ver", "söyle", "anlat", "lütfen",
}

# Gündelik Türkçe sohbet ve tanıtım ifadeleri — ASLA web aramasına veya alakasız RAG'a düşmez
_CASUAL_CHAT_PATTERNS = (
    "naber", "ne haber", "n'aber", "selam", "selamlar", "slm", "merhaba", "mrb",
    "hey", "sa", "iyi günler", "kolay gelsin", "hoş geldin", "hoşgeldin",
    "günaydın", "tünaydın", "iyi akşamlar", "iyi geceler", "nasılsın", "nasılsınız",
    "nasıl gidiyor", "günün nasıl geçti", "günün nasıl geçiyor", "gunun nasil gecti", "bugün nasıl",
    "napıyorsun", "napıyon", "ne yapıyorsun", "ne yapıyon", "ne var ne yok", "keyifler nasıl",
    "iyiyim", "ben de iyiyim", "teşekkür", "teşekkürler", "sağol", "sağ ol", "eyvallah",
    "rica ederim", "görüşürüz", "hoşça kal", "bay bay", "kimsin", "sen kimsin", "sen nesin",
    "adın ne", "ismin ne", "kendini tanıt", "kendini tanıtır mısın", "kendinden bahset",
    "ne yapabilirsin", "neler yapabilirsin", "ne işe yararsın", "nasıl yardımcı olabilirsin",
    "sohbet edelim", "canım sıkıldı", "espri yap", "şaka yap", "fıkra anlat",
)

# Kodlama niyeti tetikleyici anahtar kelimeler
_CODE_PATTERNS = (
    "kod yaz", "kodu yaz", "kod örneği", "python kodu", "html kodu", "css kodu",
    "javascript kodu", "js kodu", "c# kodu", "sql sorgusu", "fonksiyon yaz",
    "algoritma yaz", "hata düzelt", "debug et", "buton tasarla", "kart tasarla",
    "html/css", "html ve css", "sse örneği", "fastapi kodu", "react bileşeni",
    "kod bloğu", "kod üret", "web sayfası tasarla", "örnek kod",
)

# Açık belge / RAG sorgu ipuçları
_RAG_HINT_PATTERNS = (
    "belgede", "belgeye göre", "pdf", "docx", "dosyada", "dosyaya göre",
    "raporda", "metinde", "özetle", "kaynaklara göre", "bilgi havuzu",
)


def tr_lower(text: str) -> str:
    """Türkçe I/İ kurallarına uygun küçük harf dönüşümü."""
    return str(text or "").translate(_TR_LOWER_MAP).lower()


def _tr_tokens(text: str) -> List[str]:
    """Metinden anlamlı Türkçe kelimeleri çıkarır."""
    raw = re.findall(r"[a-zçğıöşü0-9]{2,}", tr_lower(text))
    return [w for w in raw if w not in _TR_STOPWORDS]


def turkish_keyword_score(query: str, document: str) -> float:
    """Türkçe eklemeli dil yapısına duyarlı kök önek anahtar kelime skoru (0.0 – 1.0)."""
    q_words = set(_tr_tokens(query))
    if not q_words:
        return 0.0
    d_words = set(_tr_tokens(document))
    if not d_words:
        return 0.0

    matched = 0.0
    for qw in q_words:
        if qw in d_words:
            matched += 1.0
        else:
            stem = qw[:5] if len(qw) >= 5 else qw
            if len(stem) >= 4 and any(
                dw.startswith(stem) or qw.startswith(dw[:5]) for dw in d_words if len(dw) >= 4
            ):
                matched += 0.75
    return min(1.0, matched / len(q_words))


class LocalTurkishSemanticEmbedder:
    """
    Yerel CPU / düşük VRAM ortamları için yüksek hızlı toplu Türkçe vektör motoru.
    BILGEM-AI/Bilge-embedding-1B ile birebir aynı arayüzü (encode_query,
    encode_document, similarity) uygular.
    """

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def _hash_bucket(self, feature: str) -> Tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % self.dim
        sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
        return idx, sign

    def _embed_one(self, text: str) -> torch.Tensor:
        vec = torch.zeros(self.dim, dtype=torch.float32)
        norm_text = tr_lower(text)
        tokens = _tr_tokens(norm_text)

        for tok in tokens:
            idx, sign = self._hash_bucket(f"w:{tok}")
            vec[idx] += sign * 2.2
            if len(tok) >= 5:
                s_idx, s_sign = self._hash_bucket(f"s:{tok[:5]}")
                vec[s_idx] += s_sign * 1.6

        for a, b in zip(tokens, tokens[1:]):
            idx, sign = self._hash_bucket(f"bg:{a}_{b}")
            vec[idx] += sign * 1.5

        compact = re.sub(r"\s+", " ", norm_text).strip()
        for n in (3, 4):
            if len(compact) >= n:
                for i in range(len(compact) - n + 1):
                    gram = compact[i : i + n]
                    if gram.strip():
                        idx, sign = self._hash_bucket(f"c{n}:{gram}")
                        vec[idx] += sign * 0.45

        norm = vec.norm(p=2)
        if norm > 0:
            vec = vec / norm
        return vec

    def encode_query(
        self,
        texts: List[str],
        convert_to_tensor: bool = True,
        normalize_embeddings: bool = True,
        **kwargs: Any,
    ) -> torch.Tensor:
        if not texts:
            return torch.zeros((0, self.dim), dtype=torch.float32)
        return torch.stack([self._embed_one(t) for t in texts])

    def encode_document(
        self,
        texts: List[str],
        convert_to_tensor: bool = True,
        normalize_embeddings: bool = True,
        **kwargs: Any,
    ) -> torch.Tensor:
        return self.encode_query(texts, convert_to_tensor, normalize_embeddings)

    @staticmethod
    def similarity(q_emb: torch.Tensor, d_emb: torch.Tensor) -> torch.Tensor:
        return q_emb @ d_emb.T


class BilgeEngine:
    """
    %100 BİLGE (Bilge-embedding-1B + OrkhonAI/Tigin-9B-Instruct) Pre-Load RAG ve SSE motoru.
    """

    def __init__(self, store: DocumentStore) -> None:
        self.store = store
        self.device: str = "cuda" if torch.cuda.is_available() else "cpu"
        self.engine_mode: str = "local_light"
        self.engine_label: str = "BİLGE-1B Uyumlu Yerel Motor (CPU / Düşük Gecikme)"
        self.embedder: Any = None
        self.llm_model: Any = None
        self.llm_tokenizer: Any = None
        self.models_ready: bool = False
        self._doc_embeddings: Optional[torch.Tensor] = None
        self._init_lock = threading.Lock()

    def get_vram_status(self) -> str:
        """GPU bellek durumunu insan tarafından okunabilir biçimde döndürür."""
        if torch.cuda.is_available():
            try:
                alloc = torch.cuda.memory_allocated() / (1024 ** 2)
                total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
                name = torch.cuda.get_device_name(0)
                return f"{name}: {alloc:.0f} / {total:.0f} MB VRAM"
            except Exception:
                return "CUDA GPU (bilgi okunamadı)"
        return "CPU Modu (Yerel Düşük Gecikme)"

    def _preload_gpu_llm(self) -> bool:
        """
        OrkhonAI/Tigin-9B-Instruct (BİLGE-9B tabanlı, 4-bit NF4, float16 compute)
        modelini sunucu açılışında hemen belleğe yükler (lazy loading yok).
        """
        if settings.enable_llm_generation == "false":
            return False

        try:
            if not hasattr(torch.jit, "script"):
                torch.jit.script = lambda fn, *args, **kwargs: fn

            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                BitsAndBytesConfig,
            )

            mid = settings.bilge_llm_model
            print(f"[BİLGE v3.2] [2/2] {mid} (4-bit NF4) belleğe yükleniyor...", flush=True)
            t0 = time.perf_counter()

            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            self.llm_tokenizer = AutoTokenizer.from_pretrained(
                mid, token=settings.hf_token or None
            )
            self.llm_model = AutoModelForCausalLM.from_pretrained(
                mid,
                quantization_config=bnb_cfg,
                device_map="auto",
                low_cpu_mem_usage=True,
                token=settings.hf_token or None,
            )
            elapsed = time.perf_counter() - t0
            print(
                f"[BİLGE v3.2] [2/2] {mid} hazır! ({elapsed:.1f}s | {self.get_vram_status()})",
                flush=True,
            )
            return True
        except Exception as exc:
            print(f"[BİLGE v3.2] UYARI: LLM ön yükleme başarısız: {exc}", flush=True)
            self.llm_model = None
            self.llm_tokenizer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return False

    def initialize(self) -> None:
        """
        Sunucu açılışında çalışır:
        - `gpu_full` (veya `auto` + >=10 GB CUDA GPU) modunda hem `Bilge-embedding-1B`
          hem `OrkhonAI/Tigin-9B-Instruct` hemen belleğe ön yüklenir (pre-load).
        - Düşük VRAM / CPU ortamlarında yerel hızlı motor anında hazır olur.
        """
        with self._init_lock:
            if self.models_ready and self.embedder is not None:
                return

            mode = settings.bilge_mode
            can_gpu = False
            if torch.cuda.is_available():
                total_mb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
                can_gpu = total_mb >= 10000

            if mode == "gpu_full" or (mode == "auto" and can_gpu):
                try:
                    from sentence_transformers import SentenceTransformer

                    print(
                        f"[BİLGE v3.2] [1/2] {settings.bilge_embedding_model} (FP16) yükleniyor...",
                        flush=True,
                    )
                    t0 = time.perf_counter()
                    self.embedder = SentenceTransformer(
                        settings.bilge_embedding_model,
                        trust_remote_code=True,
                        model_kwargs={
                            "torch_dtype": torch.float16 if self.device == "cuda" else torch.float32
                        },
                        device=self.device,
                        token=settings.hf_token or None,
                    )
                    print(
                        f"[BİLGE v3.2] [1/2] Bilge-embedding-1B hazır! ({time.perf_counter() - t0:.1f}s | {self.get_vram_status()})",
                        flush=True,
                    )
                    self.engine_mode = "gpu_full"
                    self.ensure_index()

                    # Lazy loading yok: Tigin-9B-Instruct açılışta hemen belleğe yüklenir
                    llm_ok = self._preload_gpu_llm()
                    self.engine_label = (
                        "Bilge-1B (FP16) + Tigin-9B-Instruct (4-bit NF4)"
                        if llm_ok
                        else "Bilge-1B (FP16 · Yalnızca RAG Modu)"
                    )
                    self.models_ready = True
                    print(
                        f"[BİLGE v3.2] [HAZIR] Tüm modeller bellekte! ({self.get_vram_status()})",
                        flush=True,
                    )
                    return
                except Exception as exc:
                    print(f"[BİLGE v3.2] GPU yükleme hatası, yerel moda geçiliyor: {exc}", flush=True)

            self.embedder = LocalTurkishSemanticEmbedder()
            self.engine_mode = "local_light"
            self.engine_label = "BİLGE-1B Uyumlu Yerel Motor (CPU / Düşük Gecikme)"
            self.ensure_index()
            self.models_ready = True

    def ensure_index(self) -> float:
        """
        Bilgi havuzu değiştiyse tüm belge parçalarını CUDA/CPU üzerinde toplu (batch)
        olarak vektörleştirir ve indeksleme süresini (ms) döndürür.
        """
        if not self.store.chunks:
            self._doc_embeddings = None
            self.store.is_dirty = False
            return 0.0

        if self.store.is_dirty or self._doc_embeddings is None:
            t0 = time.perf_counter()
            texts = [c["text"] for c in self.store.chunks]
            encode_kwargs: Dict[str, Any] = {
                "convert_to_tensor": True,
                "normalize_embeddings": True,
            }
            if self.engine_mode == "gpu_full":
                encode_kwargs["batch_size"] = settings.embed_batch_size
                encode_kwargs["show_progress_bar"] = False

            self._doc_embeddings = self.embedder.encode_document(texts, **encode_kwargs)
            self.store.is_dirty = False
            return round((time.perf_counter() - t0) * 1000.0, 2)
        return 0.0

    def _is_casual_chat(self, message: str) -> bool:
        """Gündelik sohbet / selamlama / tanıtım mesajlarını kesin doğrulukla tespit eder."""
        low = tr_lower(message).strip()
        cleaned = re.sub(r"[^\wçğıöşü\s']", " ", low)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        for pat in _CASUAL_CHAT_PATTERNS:
            if cleaned == pat or re.search(rf"(^|\s){re.escape(pat)}(\s|$)", cleaned):
                if not any(h in cleaned for h in _RAG_HINT_PATTERNS) and not any(
                    c in cleaned for c in _CODE_PATTERNS
                ):
                    return True
        return False

    def _is_builtin_time(self, low: str) -> bool:
        return any(k in low for k in ("saat kaç", "saat kac", "türkiye saati", "şu an saat", "güncel saat"))

    def _is_builtin_date(self, low: str) -> bool:
        return any(k in low for k in ("bugünün tarihi", "hangi tarihteyiz", "bugün ayın kaçı", "bugün günlerden ne"))

    def detect_intent(
        self,
        message: str,
        attached_doc_source: Optional[str] = None,
    ) -> Tuple[str, float]:
        """
        v3.2 4 Rotalı Akıllı Router (`chat | rag | code | web`):
          1) rag  : Belge eklendiyse veya bilgi havuzu/belge sorusuysa
          2) chat : Gündelik sohbet / tanıtım / yerleşik matematik-saat-tarih -> ASLA web/RAG yok
          3) code : Kod yazma / düzeltme / HTML-CSS-JS / Python -> ASLA web/RAG yok
          4) rag  : Diğer bilgi soruları önce BİLGE-1B havuzunda aranır; yoksa 'web' rotasına geçer
        """
        if attached_doc_source:
            return "rag", 0.99

        low = tr_lower(message).strip()
        if safe_math(message) is not None or self._is_builtin_time(low) or self._is_builtin_date(low):
            return "chat", 0.99

        if self._is_casual_chat(message):
            return "chat", 0.98

        if any(k in low for k in _CODE_PATTERNS):
            return "code", 0.95

        if any(k in low for k in _RAG_HINT_PATTERNS):
            return "rag", 0.92

        return "rag", 0.80

    def hybrid_search(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = 0.18,
        priority_source: Optional[str] = None,
    ) -> List[SourceItem]:
        """
        BİLGE vektör benzerliği (%76) ve Türkçe kök duyarlı anahtar kelime (%24)
        puanlarını birleştirerek en alakalı pasajları getirir.
        """
        if not self.store.chunks:
            return []

        self.ensure_index()
        if self._doc_embeddings is None:
            return []

        clean_q = (query or "").strip()
        results: List[SourceItem] = []

        if clean_q:
            q_emb = self.embedder.encode_query(
                [clean_q], convert_to_tensor=True, normalize_embeddings=True
            )
            vec_scores = self.embedder.similarity(q_emb, self._doc_embeddings)[0].tolist()

            for chunk, vs in zip(self.store.chunks, vec_scores):
                vs_clamped = max(0.0, float(vs))
                ks = turkish_keyword_score(clean_q, chunk["text"])
                final = 0.76 * vs_clamped + 0.24 * ks
                is_priority = bool(priority_source and chunk["source"] == priority_source)
                if is_priority:
                    final = min(1.0, max(final + 0.25, 0.45))
                if final >= float(min_score) or is_priority:
                    results.append(
                        SourceItem(
                            text=chunk["text"],
                            source=chunk["source"],
                            score=round(final, 4),
                            vec_score=round(vs_clamped, 4),
                            kw_score=round(ks, 4),
                        )
                    )
        elif priority_source:
            for chunk in self.store.get_chunks_for_source(priority_source, limit=top_k):
                results.append(
                    SourceItem(
                        text=chunk["text"],
                        source=chunk["source"],
                        score=0.95,
                        vec_score=0.95,
                        kw_score=1.0,
                    )
                )

        results.sort(key=lambda item: item.score, reverse=True)
        return results[: int(top_k)]

    def rank_external_candidates(
        self, query: str, candidates: List[Dict[str, str]], top_k: int = 3
    ) -> List[SourceItem]:
        """Web/Wikipedia adaylarını BİLGE embedding ile yeniden sıralar."""
        if not candidates:
            return []
        q_emb = self.embedder.encode_query(
            [query.strip()], convert_to_tensor=True, normalize_embeddings=True
        )
        d_emb = self.embedder.encode_document(
            [c["text"] for c in candidates],
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        vec_scores = self.embedder.similarity(q_emb, d_emb)[0].tolist()
        scored: List[SourceItem] = []
        for cand, vs in zip(candidates, vec_scores):
            vs_c = max(0.0, float(vs))
            ks = turkish_keyword_score(query, cand["text"])
            final = 0.70 * vs_c + 0.30 * ks
            scored.append(
                SourceItem(
                    text=cand["text"],
                    source=cand["source"],
                    score=round(final, 4),
                    vec_score=round(vs_c, 4),
                    kw_score=round(ks, 4),
                )
            )
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]

    def _synthesize_code_answer(self, message: str) -> str:
        """Yerel modda programlama diline uygun temiz, kopyalanabilir ve önizlenebilir kod üretir."""
        low = tr_lower(message)

        if any(k in low for k in ("html", "css", "buton", "kart", "web sayfası", "animasyon")):
            return (
                "Aşağıdaki **HTML/CSS/JS** kodunu sağ üstteki **Önizle** butonuyla doğrudan "
                "canlı olarak görüntüleyebilir veya **Kopyala** ile alabilirsiniz:\n\n"
                "```html\n"
                "<!DOCTYPE html>\n"
                "<html lang=\"tr\">\n"
                "<head>\n"
                "  <meta charset=\"UTF-8\">\n"
                "  <style>\n"
                "    body { margin: 0; min-height: 100vh; display: grid; place-items: center;\n"
                "           background: radial-gradient(circle at top, #1e293b, #020617);\n"
                "           font-family: system-ui, sans-serif; color: #f8fafc; }\n"
                "    .card { padding: 28px 32px; border-radius: 18px; width: 320px;\n"
                "            background: rgba(15, 23, 42, 0.72); border: 1px solid rgba(56,189,248,0.35);\n"
                "            box-shadow: 0 20px 50px rgba(0,0,0,0.5); text-align: center; }\n"
                "    button { margin-top: 14px; padding: 10px 20px; border: none; border-radius: 10px;\n"
                "             background: linear-gradient(135deg, #38bdf8, #818cf8); color: #020617;\n"
                "             font-weight: 700; cursor: pointer; }\n"
                "  </style>\n"
                "</head>\n"
                "<body>\n"
                "  <div class=\"card\">\n"
                "    <h2>BİLGEM AI v3.2</h2>\n"
                "    <p id=\"msg\">%100 BİLGE canlı önizleme kartı</p>\n"
                "    <button onclick=\"document.getElementById('msg').textContent='Tıklandı!'\">Test Et</button>\n"
                "  </div>\n"
                "</body>\n"
                "</html>\n"
                "```\n\n"
                "Kod kendi içinde tamdır; harici kütüphane gerektirmeden tarayıcıda çalışır."
            )

        if "javascript" in low or "js " in low or "fetch" in low:
            return (
                "Asenkron `fetch` + SSE akışı okuyan modern **JavaScript** örneği:\n\n"
                "```javascript\n"
                "async function askBilgem(message) {\n"
                "  const res = await fetch('/api/chat/stream', {\n"
                "    method: 'POST',\n"
                "    headers: { 'Content-Type': 'application/json' },\n"
                "    body: JSON.stringify({ message, top_k: 4 })\n"
                "  });\n"
                "  const reader = res.body.getReader();\n"
                "  const decoder = new TextDecoder();\n"
                "  while (true) {\n"
                "    const { value, done } = await reader.read();\n"
                "    if (done) break;\n"
                "    console.log(decoder.decode(value, { stream: true }));\n"
                "  }\n"
                "}\n"
                "```"
            )

        if "c#" in low or "csharp" in low:
            return (
                "Temiz bir **C#** sınıf ve LINQ örneği:\n\n"
                "```csharp\n"
                "using System;\n"
                "using System.Linq;\n\n"
                "record Belge(string Baslik, double Skor);\n\n"
                "var belgeler = new[] {\n"
                "    new Belge(\"BİLGE Rehberi\", 0.91),\n"
                "    new Belge(\"Hukuk Özeti\", 0.84)\n"
                "};\n"
                "foreach (var b in belgeler.OrderByDescending(x => x.Skor))\n"
                "    Console.WriteLine($\"{b.Baslik}: %{b.Skor * 100:F0}\");\n"
                "```"
            )

        if "asal" in low:
            return (
                "Aşağıda `O(√n)` zaman karmaşıklığıyla çalışan temiz bir **Python** asal sayı kontrol fonksiyonu yer almaktadır:\n\n"
                "```python\n"
                "import math\n\n"
                "def asal_mi(sayi: int) -> bool:\n"
                '    """Verilen tam sayının asal olup olmadığını O(sqrt(n)) sürede kontrol eder."""\n'
                "    if sayi < 2:\n"
                "        return False\n"
                "    if sayi in (2, 3):\n"
                "        return True\n"
                "    if sayi % 2 == 0 or sayi % 3 == 0:\n"
                "        return False\n\n"
                "    # 6k ± 1 optimizasyonu ile yalnızca gerekli bölenleri dene\n"
                "    sinir = math.isqrt(sayi)\n"
                "    for bolen in range(5, sinir + 1, 6):\n"
                "        if sayi % bolen == 0 or sayi % (bolen + 2) == 0:\n"
                "            return False\n"
                "    return True\n\n"
                "if __name__ == '__main__':\n"
                "    for n in [2, 17, 25, 97, 100]:\n"
                "        print(f'{n} -> {\"Asal\" if asal_mi(n) else \"Asal değil\"}')\n"
                "```\n\n"
                "Kod bloğunun sağ üstündeki **Kopyala** butonuyla tek tıkla panonuza alabilirsiniz."
            )

        return (
            "Aşağıda **BİLGEM AI v3.2 (%100 BİLGE)** mimarisinde kullanılan `BILGEM-AI/Bilge-embedding-1B` "
            "toplu vektörleştirme ve benzerlik örneği yer almaktadır:\n\n"
            "```python\n"
            "import torch\n"
            "from sentence_transformers import SentenceTransformer\n\n"
            "# BİLGE merkez embedding modelini FP16 ile yükle\n"
            "bilge = SentenceTransformer(\n"
            '    "BILGEM-AI/Bilge-embedding-1B",\n'
            "    trust_remote_code=True,\n"
            '    model_kwargs={"torch_dtype": torch.float16},\n'
            ")\n\n"
            'q_emb = bilge.encode_query(["Yıllık izin süresi kaç gündür?"], normalize_embeddings=True)\n'
            'd_emb = bilge.encode_document(["1-5 yıl kıdemli işçinin yıllık izni en az 14 gündür."], batch_size=64, normalize_embeddings=True)\n'
            "print('Benzerlik skoru:', round(float(bilge.similarity(q_emb, d_emb)[0][0]), 4))\n"
            "```\n\n"
            "Kod bloğunun sağ üstündeki **Kopyala** butonuyla tek tıkla panonuza alabilirsiniz."
        )

    def _synthesize_casual_chat(self, message: str) -> str:
        """Gündelik Türkçe sohbet ve tanıtım mesajlarına doğal, akıcı yanıt üretir (Web/RAG yok)."""
        low = tr_lower(message)
        if any(k in low for k in ("teşekkür", "sağol", "sağ ol", "eyvallah")):
            return "Rica ederim! Başka bir sorunuz ya da incelememi istediğiniz bir belgeniz olursa her zaman buradayım."
        if any(k in low for k in ("görüşürüz", "hoşça kal", "bay bay", "iyi geceler")):
            return "Görüşmek üzere, iyi günler dilerim! İhtiyaç duyduğunuzda tekrar yazabilirsiniz."
        if any(k in low for k in ("kimsin", "adın ne", "ismin ne", "kendini tanıt", "kendinden bahset", "ne yapabilirsin", "neler yapabilirsin", "ne işe yararsın")):
            return (
                "Merhaba! Adım **BİLGEM AI** (**v3.2 — %100 BİLGE**). "
                "Çekirdeğimde TÜBİTAK `BILGEM-AI/Bilge-embedding-1B` anlamsal arama motoru ve "
                "BİLGE-9B tabanlı `OrkhonAI/Tigin-9B-Instruct` Türkçe dil modeli bulunuyor.\n\n"
                "Size şu konularda yardımcı olabilirim:\n"
                "- **Ultra Hızlı Belge Tarama (PDF/DOCX/TXT/MD/CSV):** `+` butonuyla eklediğiniz belgeleri PyMuPDF + Bilge-1B ile milisaniyeler içinde tarayıp kaynaklı yanıtlar veririm.\n"
                "- **Doğal Türkçe Sohbet:** Gündelik sorularınıza hızlı ve akıcı Türkçe yanıtlar üretirim.\n"
                "- **Temel Kodlama:** Python, HTML/CSS/JS ve C# kod blokları yazarım."
            )
        if any(k in low for k in ("günün nasıl", "gunun nasil", "nasılsın", "naber", "ne haber", "keyifler nasıl", "nasıl gidiyor")):
            return (
                "İyiyim, çok teşekkür ederim! Her şey yolunda ve yardıma hazırım. "
                "Sizin gününüz nasıl geçiyor? Üzerinde çalışmak istediğiniz bir belgeniz veya sorunuz var mı?"
            )
        return (
            "Selam, hoş geldiniz! Adım **BİLGEM AI**. "
            "Sohbet edebilir, soldaki **`+`** butonuyla PDF/DOCX/TXT belgenizi ekleyip hızlıca soru sorabilir veya kod örneği isteyebilirsiniz."
        )

    def _check_builtin_tool(self, message: str) -> Optional[Tuple[str, str]]:
        """Yerleşik güvenli AST matematik ve TR tarih/saat araçlarını kontrol eder."""
        val = safe_math(message)
        if val is not None:
            return (
                "Yerleşik Güvenli Araç (AST Matematik)",
                f"Hesaplama sonucu: **{val:g}**\n\n*Güvenli AST matematik motoru tarafından doğrulandı.*",
            )
        low = tr_lower(message).strip()
        if self._is_builtin_time(low):
            return (
                "Yerleşik Araç (Türkiye Saati)",
                f"Güncel Türkiye saati (UTC+3): **{get_tr_time_str()}**",
            )
        if self._is_builtin_date(low):
            return (
                "Yerleşik Araç (Türkiye Tarihi)",
                f"Bugünün Türkiye tarihi: **{get_tr_date_str()}**",
            )
        return None

    def _synthesize_local_answer(
        self,
        message: str,
        intent: str,
        sources: List[SourceItem],
        origin: str,
    ) -> str:
        """Yerel/hafif modda her rota için temiz Türkçe yanıt üretir."""
        if intent == "chat":
            return self._synthesize_casual_chat(message)

        if intent == "code":
            return self._synthesize_code_answer(message)

        if sources:
            top = sources[0]
            lines = [
                f"**{origin}** üzerinden BİLGE hibrit anlamsal arama ile en alakalı bilgi bulundu:\n",
                f"> {top.text} **[1]**\n",
            ]
            if len(sources) > 1:
                lines.append("### İlgili Ek Pasajlar")
                for idx, item in enumerate(sources[1:], start=2):
                    lines.append(
                        f"- **{item.source}** (`%{item.score * 100:.0f}`): {item.text} **[{idx}]**"
                    )
            lines.append(
                "\n*Not: Yanıt, halüsinasyon riskini azaltmak için doğrudan doğrulanan kaynak pasajlara dayandırılmıştır.*"
            )
            return "\n".join(lines)

        return (
            "Bilgi havuzunda bu sorguyla yeterli eşleşme bulunamadı. "
            "Alttaki **`+`** butonundan ilgili PDF/DOCX/TXT belgenizi ekleyebilir veya "
            "**Web Araması** seçeneğini açık tutarak tekrar deneyebilirsiniz."
        )

    async def _stream_tigin_llm_tokens(
        self,
        message: str,
        context_text: str = "",
        intent: str = "chat",
    ) -> AsyncGenerator[str, None]:
        """
        Belleğe önceden yüklenmiş (pre-loaded) `OrkhonAI/Tigin-9B-Instruct` (4-bit NF4)
        modelinden `TextIteratorStreamer` ile gerçek zamanlı Türkçe SSE token akışı üretir.
        """
        from transformers import TextIteratorStreamer

        if context_text:
            user_text = (
                f"Aşağıdaki doğrulanmış kaynak bağlamına dayanarak soruyu akıcı ve net Türkçe ile yanıtla:\n"
                f"{context_text}\n\nSoru: {message}"
            )
        else:
            user_text = message

        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT_TR},
            {"role": "user", "content": user_text},
        ]
        prompt = self.llm_tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        inputs = self.llm_tokenizer(prompt, return_tensors="pt").to(self.device)

        streamer = TextIteratorStreamer(
            self.llm_tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        pad_id = (
            self.llm_tokenizer.pad_token_id
            if self.llm_tokenizer.pad_token_id is not None
            else self.llm_tokenizer.eos_token_id
        )
        gen_kwargs: Dict[str, Any] = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": 512 if intent == "code" else 320,
            "temperature": 0.4,
            "top_p": 0.9,
            "repetition_penalty": 1.1,
            "do_sample": True,
            "pad_token_id": pad_id,
            "eos_token_id": self.llm_tokenizer.eos_token_id,
        }

        thread = threading.Thread(
            target=self.llm_model.generate, kwargs=gen_kwargs, daemon=True
        )
        thread.start()

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

        def _pump() -> None:
            try:
                for piece in streamer:
                    loop.call_soon_threadsafe(queue.put_nowait, piece)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=_pump, daemon=True).start()
        while True:
            token = await queue.get()
            if token is None:
                break
            yield token

    @staticmethod
    def _sse(event: str, payload: Dict[str, Any]) -> str:
        """Standart Server-Sent Events (SSE) çerçevesi oluşturur."""
        return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    async def stream_chat(
        self,
        message: str,
        top_k: int = 4,
        min_score: float = 0.18,
        use_web: bool = True,
        attached_doc_source: Optional[str] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Üç aşamalı %100 BİLGE hattını (Embedding -> Retrieval -> Generation)
        gerçek zamanlı SSE olaylarıyla istemciye aktarır.
        """
        t_start = time.perf_counter()
        msg = (message or "").strip()

        if not msg and not attached_doc_source:
            yield self._sse("error", {"detail": "Boş mesaj gönderilemez."})
            return

        if len(msg) > settings.max_message_chars:
            yield self._sse(
                "error",
                {"detail": f"Mesaj en fazla {settings.max_message_chars} karakter olabilir."},
            )
            return

        # AŞAMA 1: EMBEDDING & 4 ROTALI AKILLI ROUTER
        t_emb0 = time.perf_counter()
        yield self._sse(
            "stage",
            {
                "stage": "embedding",
                "label": "BİLGE Akıllı Router niyet analizi yapıyor...",
                "engine_mode": self.engine_mode,
            },
        )
        intent, intent_score = await asyncio.to_thread(
            self.detect_intent, msg, attached_doc_source
        )
        emb_ms = round((time.perf_counter() - t_emb0) * 1000.0, 2)

        # AŞAMA 2: RETRIEVAL (CHAT ve CODE ASLA WEB/RAG'A DÜŞMEZ)
        t_ret0 = time.perf_counter()
        sources: List[SourceItem] = []
        builtin_result = self._check_builtin_tool(msg) if intent == "chat" else None

        if builtin_result is not None:
            origin = builtin_result[0]
            ret_label = "Yerleşik güvenli araç çalıştırılıyor..."
        elif intent == "chat":
            origin = "Doğrudan Sohbet (Tigin-9B · Web/RAG Kapalı)"
            ret_label = "Gündelik sohbet algılandı — doğrudan yanıt üretiliyor..."
        elif intent == "code":
            origin = "Kodlama Asistanı (Tigin-9B)"
            ret_label = "Kodlama görevi algılandı — temiz kod bloğu hazırlanıyor..."
        else:
            origin = "Bilgi Havuzu (BİLGE-1B Hibrit RAG)"
            ret_label = "BİLGE-1B belge havuzu taranıyor..."

        yield self._sse(
            "stage",
            {
                "stage": "retrieval",
                "label": ret_label,
                "intent": intent,
                "intent_score": round(intent_score, 3),
            },
        )

        if intent == "rag":
            sources = await asyncio.to_thread(
                self.hybrid_search, msg, top_k, min_score, attached_doc_source
            )
            if not sources and use_web and not attached_doc_source:
                candidates = await web_search_candidates(msg, max_results=top_k)
                if candidates:
                    ranked = await asyncio.to_thread(
                        self.rank_external_candidates, msg, candidates, top_k
                    )
                    sources = [r for r in ranked if r.score >= 0.12]
                    if sources:
                        intent = "web"
                        origin = "Canlı Web / Wikipedia Araması"

        ret_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)

        yield self._sse(
            "sources",
            {
                "sources": [s.model_dump() for s in sources],
                "origin": origin,
                "intent": intent,
                "intent_score": round(intent_score, 3),
            },
        )

        # AŞAMA 3: GENERATION (PRE-LOADED TİGİN-9B STREAMING VEYA YEREL SENTEZ)
        t_gen0 = time.perf_counter()
        yield self._sse(
            "stage",
            {
                "stage": "generation",
                "label": "BİLGE yanıt akışı (streaming) üretiliyor...",
            },
        )

        context_text = "\n".join(
            f"[{i}] ({s.source} | skor={s.score:.2f}): {s.text}"
            for i, s in enumerate(sources, start=1)
        )

        used_gpu_stream = False
        if (
            builtin_result is None
            and self.engine_mode == "gpu_full"
            and self.llm_model is not None
            and self.llm_tokenizer is not None
        ):
            used_gpu_stream = True
            async for tok in self._stream_tigin_llm_tokens(
                msg, context_text=context_text, intent=intent
            ):
                yield self._sse("token", {"token": tok})

        if not used_gpu_stream:
            answer_text = (
                builtin_result[1]
                if builtin_result is not None
                else self._synthesize_local_answer(msg, intent=intent, sources=sources, origin=origin)
            )
            words = re.findall(r"\S+\s*", answer_text)
            chunk_size = 4
            for idx in range(0, len(words), chunk_size):
                piece = "".join(words[idx : idx + chunk_size])
                yield self._sse("token", {"token": piece})
                await asyncio.sleep(0.006)

        gen_ms = round((time.perf_counter() - t_gen0) * 1000.0, 2)
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        yield self._sse(
            "done",
            {
                "latency_ms": total_ms,
                "stage_timings": {
                    "embedding_ms": emb_ms,
                    "retrieval_ms": ret_ms,
                    "generation_ms": gen_ms,
                },
                "engine_mode": self.engine_mode,
                "intent": intent,
                "intent_score": round(intent_score, 3),
                "origin": origin,
            },
        )

    async def chat(
        self,
        message: str,
        top_k: int = 4,
        min_score: float = 0.18,
        use_web: bool = True,
        attached_doc_source: Optional[str] = None,
    ) -> ChatResponse:
        """Streaming hattını tüketerek tek JSON yanıtı (ChatResponse) üretir."""
        tokens: List[str] = []
        sources: List[SourceItem] = []
        meta: Dict[str, Any] = {}

        async for raw_event in self.stream_chat(
            message=message,
            top_k=top_k,
            min_score=min_score,
            use_web=use_web,
            attached_doc_source=attached_doc_source,
        ):
            lines = raw_event.strip().splitlines()
            if len(lines) < 2:
                continue
            ev_name = lines[0].replace("event:", "", 1).strip()
            ev_data = json.loads(lines[1].replace("data:", "", 1).strip())
            if ev_name == "error":
                raise ValueError(ev_data.get("detail", "Geçersiz istek"))
            elif ev_name == "sources":
                sources = [SourceItem(**s) for s in ev_data.get("sources", [])]
                meta["origin"] = ev_data.get("origin", "")
                meta["intent"] = ev_data.get("intent", "rag")
                meta["intent_score"] = ev_data.get("intent_score", 0.0)
            elif ev_name == "token":
                tokens.append(ev_data.get("token", ""))
            elif ev_name == "done":
                meta.update(ev_data)

        return ChatResponse(
            answer="".join(tokens).strip(),
            intent=meta.get("intent", "rag"),
            intent_score=float(meta.get("intent_score", 0.0)),
            origin=meta.get("origin", "Bilgi Havuzu"),
            sources=sources,
            latency_ms=float(meta.get("latency_ms", 0.0)),
            stage_timings=meta.get("stage_timings", {}),
            engine_mode=meta.get("engine_mode", self.engine_mode),
        )
