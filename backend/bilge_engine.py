"""
BİLGE Çekirdek Motoru (v3.1 — Multimodal):
- Merkez Embedding & RAG: BILGEM-AI/Bilge-embedding-1B (CUDA, FP16)
- Birleşik Çok Modlu Dil Modeli: Qwen/Qwen2.5-VL-7B-Instruct (4-bit NF4, float16 compute,
  max_pixels=512*28*28) — Görsel Analiz + Türkçe Gündelik Sohbet + Kodlama + RAG Sentezi
- Gerçek zamanlı SSE Streaming (TextIteratorStreamer)
- Görsel üretme (SDXL/Diffusers) kesinlikle içermez.
- Akıllı Router: chat | vision | rag | code | web (+ yerleşik math/time/date araçları)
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

import httpx
import torch
from PIL import Image, ImageStat

from backend.config import settings
from backend.document_store import DocumentStore, decode_base64_image
from backend.schemas import ChatResponse, SourceItem
from backend.tools import (
    get_tr_date_str,
    get_tr_time_str,
    safe_math,
    web_search_candidates,
)

# Türkçe karakter duyarlı küçük harfe çevirme tablosu
_TR_LOWER_MAP = str.maketrans({"I": "ı", "İ": "i", "Ğ": "ğ", "Ü": "ü", "Ş": "ş", "Ö": "ö", "Ç": "ç"})

# Türkçe arama gürültüsünü azaltan durak kelimeler
_TR_STOPWORDS = {
    "ve", "veya", "ile", "bir", "bu", "şu", "o", "mi", "mı", "mu", "mü",
    "ne", "nedir", "nasıl", "kaç", "için", "gibi", "daha", "çok", "en",
    "de", "da", "ki", "ya", "ise", "olan", "olarak", "hakkında", "bana",
    "bilgi", "ver", "söyle", "anlat", "lütfen",
}

# Doğal Türkiye Türkçesi sistem yönergesi ("Ben Sen..." / "tasarlanmışım" bozuk ifadelerini önler)
SYSTEM_PROMPT_TR = (
    "Adın BİLGEM AI. Türkçe konuşan, doğal, samimi ve net yanıtlar veren bir yapay zekâ asistanısın. "
    "Asla 'Ben Sen...' veya 'tasarlanmışım' gibi bozuk ifadeler kullanma; her zaman düzgün, akıcı ve doğal Türkiye Türkçesiyle konuş."
)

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
    Yerel CPU / düşük VRAM ortamları için yüksek hızlı Türkçe vektör motoru.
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
    ) -> torch.Tensor:
        if not texts:
            return torch.zeros((0, self.dim), dtype=torch.float32)
        return torch.stack([self._embed_one(t) for t in texts])

    def encode_document(
        self,
        texts: List[str],
        convert_to_tensor: bool = True,
        normalize_embeddings: bool = True,
    ) -> torch.Tensor:
        return self.encode_query(texts, convert_to_tensor, normalize_embeddings)

    @staticmethod
    def similarity(q_emb: torch.Tensor, d_emb: torch.Tensor) -> torch.Tensor:
        return q_emb @ d_emb.T


def _inspect_image_locally(img: Image.Image, image_name: str, question: str) -> str:
    """
    GPU olmadan (local_light modunda) yüklenen görseli PIL ile gerçek verilerle
    analiz eder ve Qwen2.5-VL-7B-Instruct GPU modunu açıklar.
    """
    w, h = img.size
    ratio = round(w / max(1, h), 2)
    orientation = "yatay (landscape)" if w > h else ("dikey (portrait)" if h > w else "kare")
    stat = ImageStat.Stat(img)
    r_avg, g_avg, b_avg = [round(c, 1) for c in stat.mean[:3]]
    brightness = round(0.299 * r_avg + 0.587 * g_avg + 0.114 * b_avg, 1)
    tone = "aydınlık" if brightness > 165 else ("koyu" if brightness < 85 else "dengeli")

    channels = {"kırmızı": r_avg, "yeşil": g_avg, "mavi": b_avg}
    dominant = max(channels, key=channels.get)

    q_display = question.strip() or "Görseli incele"
    return (
        f"### Görsel İnceleme Özeti (`{image_name or 'yüklenen_görsel'}`)\n"
        f"- **Sorgunuz:** {q_display}\n"
        f"- **Çözünürlük ve Yönelim:** `{w} × {h}` piksel ({orientation}, oran: `{ratio}`)\n"
        f"- **Işık & Renk Profili:** Ortalama parlaklık `{brightness}/255` ({tone} ton), "
        f"baskın RGB kanalı **{dominant}** (`R:{r_avg}, G:{g_avg}, B:{b_avg}`).\n\n"
        "> *Not: Şu an yerel düşük VRAM (`local_light`) modunda temel piksel/kompozisyon analizi yapıldı. "
        "Google Colab T4 GPU (`BILGE_MODE=gpu_full`) üzerinde **`Qwen/Qwen2.5-VL-7B-Instruct` (4-bit NF4, "
        "`max_pixels=512*28*28`)** otomatik devreye girerek nesne tanıma, OCR ve ayrıntılı Türkçe sahne yorumlaması üretir.*"
    )


class BilgeEngine:
    """
    BİLGE-1B + Qwen2.5-VL-7B-Instruct birleşik multimodal RAG ve streaming motoru.
    """

    def __init__(self, store: DocumentStore) -> None:
        self.store = store
        self.device: str = "cuda" if torch.cuda.is_available() else "cpu"
        self.engine_mode: str = "local_light"
        self.engine_label: str = "BİLGE-1B Uyumlu Yerel Motor (CPU / Düşük Gecikme)"
        self.embedder: Any = None
        self.vlm_model: Any = None
        self.vlm_processor: Any = None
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

    def initialize(self) -> None:
        """
        Ortam yapılandırmasına (`BILGE_MODE`) ve mevcut GPU VRAM kapasitesine göre
        BİLGE-1B merkez motorunu başlatır.
        """
        with self._init_lock:
            mode = settings.bilge_mode

            if mode == "colab_bridge" and settings.colab_api_url:
                self.engine_mode = "colab_bridge"
                self.engine_label = f"Colab GPU Köprüsü ({settings.bilge_vlm_model.split('/')[-1]})"
                self.embedder = LocalTurkishSemanticEmbedder()
                self.ensure_index()
                return

            can_gpu = False
            if torch.cuda.is_available():
                total_mb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
                can_gpu = total_mb >= 6000

            if mode == "gpu_full" or (mode == "auto" and can_gpu):
                try:
                    from sentence_transformers import SentenceTransformer

                    self.embedder = SentenceTransformer(
                        settings.bilge_embedding_model,
                        trust_remote_code=True,
                        model_kwargs={
                            "torch_dtype": torch.float16 if self.device == "cuda" else torch.float32
                        },
                        device=self.device,
                        token=settings.hf_token or None,
                    )
                    self.engine_mode = "gpu_full"
                    self.engine_label = "Bilge-1B (FP16) + Qwen2.5-VL-7B (4-bit NF4)"
                    self.ensure_index()
                    return
                except Exception:
                    pass

            self.embedder = LocalTurkishSemanticEmbedder()
            self.engine_mode = "local_light"
            self.engine_label = "BİLGE-1B Uyumlu Yerel Motor (CPU / Düşük Gecikme)"
            self.ensure_index()

    def ensure_index(self) -> None:
        """Bilgi havuzu değiştiyse belge embedding matrisini yeniden hesaplar."""
        if not self.store.chunks:
            self._doc_embeddings = None
            self.store.is_dirty = False
            return

        if self.store.is_dirty or self._doc_embeddings is None:
            texts = [c["text"] for c in self.store.chunks]
            self._doc_embeddings = self.embedder.encode_document(
                texts, convert_to_tensor=True, normalize_embeddings=True
            )
            self.store.is_dirty = False

    def _is_casual_chat(self, message: str) -> bool:
        """Gündelik sohbet / selamlama mesajlarını kesin doğrulukla tespit eder."""
        low = tr_lower(message).strip()
        cleaned = re.sub(r"[^\wçğıöşü\s']", " ", low)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        # Doğrudan gündelik sohbet kalıbı eşleşmesi
        for pat in _CASUAL_CHAT_PATTERNS:
            if cleaned == pat or re.search(rf"(^|\s){re.escape(pat)}(\s|$)", cleaned):
                # İçinde açık belge/kod/matematik sorusu yoksa kesinlikle gündelik sohbettir
                if not any(h in cleaned for h in _RAG_HINT_PATTERNS) and not any(c in cleaned for c in _CODE_PATTERNS):
                    return True
        return False

    def detect_intent(
        self,
        message: str,
        has_image: bool = False,
        attached_doc_source: Optional[str] = None,
    ) -> Tuple[str, float]:
        """
        v3.1 Akıllı Router:
          1) vision : Mesajla görsel eklendiyse -> doğrudan Qwen2.5-VL
          2) rag    : Mesajla belge eklendiyse veya açık belge sorgusuysa
          3) math/time/date : Hızlı güvenli yerleşik araçlar
          4) chat   : Gündelik sohbet ('naber', 'selam', 'günün nasıl geçti' vb.) -> Web/RAG YOK
          5) code   : Kod yazma/düzeltme/HTML-CSS-JS/Python -> Web/RAG YOK
          6) rag    : Varsayılan bilgi sorgusu (havuzda sonuç yoksa ve güncel bilgi gerekiyorsa web'e geçer)
        """
        if has_image:
            return "vision", 1.0

        if attached_doc_source:
            return "rag", 0.99

        if safe_math(message) is not None:
            return "math", 0.99

        low = tr_lower(message).strip()
        if any(k in low for k in ("saat kaç", "saat kac", "türkiye saati", "şu an saat", "güncel saat")):
            return "time", 0.97
        if any(k in low for k in ("bugünün tarihi", "hangi tarihteyiz", "bugün ayın kaçı", "bugün günlerden ne")):
            return "date", 0.97

        # Gündelik sohbet önceliği: Web veya alakasız RAG'a ASLA düşmez
        if self._is_casual_chat(message):
            return "chat", 0.98

        # Kodlama istekleri
        if any(k in low for k in _CODE_PATTERNS):
            return "code", 0.95

        # Açık belge/havuz sorgusu
        if any(k in low for k in _RAG_HINT_PATTERNS):
            return "rag", 0.92

        # Diğer bilgi sorularında önce BİLGE RAG havuzunu kontrol et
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
        Sohbetten eklenen bir belge (`priority_source`) varsa bağlamını öne taşır.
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

    def _ensure_gpu_vlm(self) -> bool:
        """
        T4 GPU üzerinde tek birleşik çok modlu model olarak
        `Qwen/Qwen2.5-VL-7B-Instruct` (4-bit NF4, float16 compute, max_pixels=512*28*28)
        modelini lazy-load olarak belleğe yükler (~8.5-9 GB toplam VRAM Bilge-1B ile).
        """
        if self.engine_mode != "gpu_full":
            return False
        if settings.enable_vlm_generation == "false":
            return False
        if self.vlm_model is not None and self.vlm_processor is not None:
            return True

        try:
            if not hasattr(torch.jit, "script"):
                torch.jit.script = lambda fn, *args, **kwargs: fn

            from transformers import (
                AutoProcessor,
                BitsAndBytesConfig,
                Qwen2_5_VLForConditionalGeneration,
            )

            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            mid = settings.bilge_vlm_model
            self.vlm_processor = AutoProcessor.from_pretrained(
                mid,
                max_pixels=settings.vlm_max_pixels,
                token=settings.hf_token or None,
            )
            self.vlm_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                mid,
                quantization_config=bnb_cfg,
                device_map="auto",
                token=settings.hf_token or None,
            )
            return True
        except Exception:
            self.vlm_model = None
            self.vlm_processor = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return False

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
                "    <h2>BİLGEM AI v3.1</h2>\n"
                "    <p id=\"msg\">Cam efektli canlı önizleme kartı</p>\n"
                "    <button onclick=\"document.getElementById('msg').textContent='Tıklandı! 🎉'\">Test Et</button>\n"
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

        return (
            "Aşağıda **BİLGEM AI v3.1** mimarisinde kullanılan `BILGEM-AI/Bilge-embedding-1B` "
            "anlamsal benzerlik örneği yer almaktadır:\n\n"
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
            'd_emb = bilge.encode_document(["1-5 yıl kıdemli işçinin yıllık izni en az 14 gündür."], normalize_embeddings=True)\n'
            "print('Benzerlik skoru:', round(float(bilge.similarity(q_emb, d_emb)[0][0]), 4))\n"
            "```\n\n"
            "Kod bloğunun sağ üstündeki **Kopyala** butonuyla tek tıkla panonuza alabilirsiniz."
        )

    def _synthesize_casual_chat(self, message: str) -> str:
        """Gündelik Türkçe sohbet mesajlarına doğal, samimi ve kısa yanıt üretir (Web/RAG yok)."""
        low = tr_lower(message)
        if any(k in low for k in ("teşekkür", "sağol", "sağ ol", "eyvallah")):
            return "Rica ederim! Başka bir sorunuz, incelememi istediğiniz bir görsel veya belge olursa her zaman buradayım."
        if any(k in low for k in ("görüşürüz", "hoşça kal", "bay bay", "iyi geceler")):
            return "Görüşmek üzere, iyi günler dilerim! İhtiyaç duyduğunuzda tekrar yazabilirsiniz."
        if any(k in low for k in ("kimsin", "adın ne", "kendini tanıt", "ne yapabilirsin", "neler yapabilirsin")):
            return (
                "Ben **BİLGEM AI v3.1**! Çekirdeğimde TÜBİTAK `BILGEM-AI/Bilge-embedding-1B` anlamsal arama "
                "motoru ve çok modlu `Qwen2.5-VL-7B-Instruct` mimarisi bulunuyor.\n\n"
                "Sizin için yapabileceklerim:\n"
                "- **Görsel İnceleme:** `+` butonuyla yüklediğiniz PNG/JPG/WEBP görsellerini analiz ederim.\n"
                "- **PDF & Belge Analizi:** Yüklediğiniz PDF, DOCX, TXT, MD ve CSV dosyalarından kaynaklı yanıtlar üretirim.\n"
                "- **Kodlama & Önizleme:** Python, HTML/CSS/JS ve C# kodları yazarım; HTML/CSS/JS kodlarını canlı önizleyebilirsiniz.\n"
                "- **Gündelik Sohbet & Araçlar:** Doğal Türkçe sohbet, güvenli matematik ve güncel web araması sunarım."
            )
        if any(k in low for k in ("günün nasıl", "gunun nasil", "nasılsın", "naber", "ne haber", "keyifler nasıl", "nasıl gidiyor")):
            return (
                "İyiyim, çok teşekkür ederim! Her şey tıkırında ve yardıma hazırım. "
                "Sizin gününüz nasıl geçiyor? Bugün üzerinde çalışmak istediğiniz bir belge, görsel veya kod var mı?"
            )
        return (
            "Selam, hoş geldiniz! Ben **BİLGEM AI v3.1**. "
            "Sohbet edebilir, alttaki **`+`** butonuyla görsel ya da PDF/belge ekleyip soru sorabilir veya kod örneği isteyebilirsiniz."
        )

    def _synthesize_local_answer(
        self,
        message: str,
        intent: str,
        sources: List[SourceItem],
        origin: str,
        image: Optional[Image.Image] = None,
        image_name: str = "",
    ) -> str:
        """Yerel/hafif modda her niyete özel temiz Türkçe yanıt üretir."""
        if intent == "vision" and image is not None:
            return _inspect_image_locally(image, image_name, message)

        if intent == "chat":
            return self._synthesize_casual_chat(message)

        if intent == "code":
            return self._synthesize_code_answer(message)

        if intent == "math":
            val = safe_math(message)
            if val is not None:
                return f"Hesaplama sonucu: **{val:g}**\n\n*Güvenli AST matematik motoru tarafından doğrulandı.*"

        if intent == "time":
            return f"Güncel Türkiye saati (UTC+3): **{get_tr_time_str()}**"

        if intent == "date":
            return f"Bugünün Türkiye tarihi: **{get_tr_date_str()}**"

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
            "Alttaki **`+`** butonundan ilgili PDF/belgeyi veya görseli ekleyebilir ya da "
            "**Web Araması** seçeneğini açık tutarak tekrar deneyebilirsiniz."
        )

    async def _stream_qwen25_vl_tokens(
        self,
        message: str,
        context_text: str = "",
        image: Optional[Image.Image] = None,
        intent: str = "chat",
    ) -> AsyncGenerator[str, None]:
        """
        Birleşik `Qwen/Qwen2.5-VL-7B-Instruct` (4-bit NF4) modelinden
        hem metin hem görsel istekleri için gerçek zamanlı SSE token akışı üretir.
        """
        from transformers import TextIteratorStreamer

        sys_msg = SYSTEM_PROMPT_TR

        if intent == "vision":
            user_text = message.strip() or "Bu görseli ayrıntılı olarak Türkçe açıkla."
        elif context_text:
            user_text = (
                f"Aşağıdaki doğrulanmış kaynak bağlamına dayanarak soruyu yanıtla:\n"
                f"{context_text}\n\nSoru: {message}"
            )
        else:
            user_text = message

        content_blocks: List[Dict[str, Any]] = []
        if image is not None:
            content_blocks.append({"type": "image"})
        content_blocks.append({"type": "text", "text": user_text})

        msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": content_blocks},
        ]
        prompt = self.vlm_processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )

        if image is not None:
            inputs = self.vlm_processor(
                text=[prompt], images=[image], return_tensors="pt"
            ).to(self.device)
        else:
            inputs = self.vlm_processor(text=[prompt], return_tensors="pt").to(self.device)

        streamer = TextIteratorStreamer(
            self.vlm_processor.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        gen_kwargs: Dict[str, Any] = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": 512 if intent == "code" else 320,
            "temperature": 0.4,
            "top_p": 0.9,
            "repetition_penalty": 1.1,
            "do_sample": True,
        }
        if intent == "vision":
            gen_kwargs["no_repeat_ngram_size"] = 4

        thread = threading.Thread(
            target=self.vlm_model.generate, kwargs=gen_kwargs, daemon=True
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
        image_base64: Optional[str] = None,
        image_name: Optional[str] = None,
        attached_doc_source: Optional[str] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Üç aşamalı BİLGE v3.1 hattını (Embedding -> Retrieval -> Generation)
        gerçek zamanlı SSE olaylarıyla istemciye aktarır.
        """
        t_start = time.perf_counter()
        msg = (message or "").strip()

        pil_image: Optional[Image.Image] = None
        if image_base64:
            try:
                pil_image = await asyncio.to_thread(decode_base64_image, image_base64)
            except ValueError as exc:
                yield self._sse("error", {"detail": str(exc)})
                return

        if not msg and pil_image is None and not attached_doc_source:
            yield self._sse("error", {"detail": "Boş mesaj gönderilemez."})
            return

        if len(msg) > settings.max_message_chars:
            yield self._sse(
                "error",
                {"detail": f"Mesaj en fazla {settings.max_message_chars} karakter olabilir."},
            )
            return

        # AŞAMA 1: EMBEDDING & AKILLI ROUTER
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
            self.detect_intent, msg, pil_image is not None, attached_doc_source
        )
        emb_ms = round((time.perf_counter() - t_emb0) * 1000.0, 2)

        # AŞAMA 2: RETRIEVAL (YALNIZCA RAG / WEB GEREKTİĞİNDE — CHAT/VISION/CODE ASLA WEB'E DÜŞMEZ)
        t_ret0 = time.perf_counter()
        sources: List[SourceItem] = []

        if intent == "vision":
            origin = "Qwen2.5-VL Görsel Analizi"
            ret_label = "Görsel doğrudan Qwen2.5-VL hattına aktarılıyor..."
        elif intent == "chat":
            origin = "Doğrudan Sohbet (Web/RAG Kapalı)"
            ret_label = "Gündelik sohbet algılandı — doğrudan yanıt üretiliyor..."
        elif intent == "code":
            origin = "Kodlama Asistanı"
            ret_label = "Kodlama görevi algılandı — temiz kod bloğu hazırlanıyor..."
        elif intent in {"math", "time", "date"}:
            origin = "Yerleşik Güvenli Araç"
            ret_label = "Yerleşik araç çalıştırılıyor..."
        else:
            origin = "Bilgi Havuzu (BİLGE Hibrit RAG)"
            ret_label = "BİLGE-1B bilgi havuzu taranıyor..."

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
            # Havuzda sonuç yoksa ve web araması açıksa 'web' niyetine geç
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

        # AŞAMA 3: GENERATION (QWEN2.5-VL-7B STREAMING VEYA YEREL HIZLI SENTEZ)
        t_gen0 = time.perf_counter()
        yield self._sse(
            "stage",
            {
                "stage": "generation",
                "label": "Yanıt akışı (streaming) üretiliyor...",
            },
        )

        context_text = "\n".join(
            f"[{i}] ({s.source} | skor={s.score:.2f}): {s.text}"
            for i, s in enumerate(sources, start=1)
        )

        used_gpu_stream = False
        if (
            intent not in {"math", "time", "date"}
            and self.engine_mode == "gpu_full"
            and await asyncio.to_thread(self._ensure_gpu_vlm)
        ):
            used_gpu_stream = True
            async for tok in self._stream_qwen25_vl_tokens(
                msg, context_text=context_text, image=pil_image, intent=intent
            ):
                yield self._sse("token", {"token": tok})

        if not used_gpu_stream:
            answer_text = self._synthesize_local_answer(
                msg,
                intent=intent,
                sources=sources,
                origin=origin,
                image=pil_image,
                image_name=image_name or "",
            )
            words = re.findall(r"\S+\s*", answer_text)
            chunk_size = 4
            for idx in range(0, len(words), chunk_size):
                piece = "".join(words[idx : idx + chunk_size])
                yield self._sse("token", {"token": piece})
                await asyncio.sleep(0.008)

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
        image_base64: Optional[str] = None,
        image_name: Optional[str] = None,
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
            image_base64=image_base64,
            image_name=image_name,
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
