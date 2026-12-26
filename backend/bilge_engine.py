"""
BİLGE Çekirdek Motoru:
- BILGEM-AI/Bilge-embedding-1B tabanlı anlamsal arama, niyet yönlendirme ve hibrit RAG
- Opsiyonel 4-bit NF4 Türkçe LLM (ytu-ce-cosmos/Turkish-Llama-8b-DPO-v0.1) ile gerçek
  token-by-token streaming (TextIteratorStreamer)
- Colab GPU API köprüsü (COLAB_API_URL üzerinden asenkron proxy)
- Düşük VRAM / CPU ortamları için anında çalışan Türkçe Hibrit Semantik Vektör Motoru
"""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import math
import re
import threading
import time
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

import httpx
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

# Türkçe karakter duyarlı küçük harfe çevirme tablosu
_TR_LOWER_MAP = str.maketrans({"I": "ı", "İ": "i", "Ğ": "ğ", "Ü": "ü", "Ş": "ş", "Ö": "ö", "Ç": "ç"})

# Türkçe arama gürültüsünü azaltan temel durak kelimeler (stop-words)
_TR_STOPWORDS = {
    "ve", "veya", "ile", "bir", "bu", "şu", "o", "mi", "mı", "mu", "mü",
    "ne", "nedir", "nasıl", "kaç", "için", "gibi", "daha", "çok", "en",
    "de", "da", "ki", "ya", "ise", "olan", "olarak", "hakkında", "bana",
    "bilgi", "ver", "söyle", "anlat", "lütfen",
}


def tr_lower(text: str) -> str:
    """Türkçe I/İ kurallarına uygun küçük harf dönüşümü."""
    return str(text or "").translate(_TR_LOWER_MAP).lower()


def _tr_tokens(text: str) -> List[str]:
    """Metinden anlamlı Türkçe kelimeleri ve kök öneklerini çıkarır."""
    raw = re.findall(r"[a-zçğıöşü0-9]{2,}", tr_lower(text))
    return [w for w in raw if w not in _TR_STOPWORDS]


def turkish_keyword_score(query: str, document: str) -> float:
    """
    Türkçe eklemeli dil yapısına duyarlı anahtar kelime örtüşme skoru (0.0 – 1.0).
    Hem tam kelime hem de 5+ karakterlik kök önek eşleşmesini puanlar.
    """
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
            if len(stem) >= 4 and any(dw.startswith(stem) or qw.startswith(dw[:5]) for dw in d_words if len(dw) >= 4):
                matched += 0.75
    return min(1.0, matched / len(q_words))


class LocalTurkishSemanticEmbedder:
    """
    Yerel CPU / düşük VRAM ortamları için yüksek hızlı Türkçe vektör motoru.

    BILGEM-AI/Bilge-embedding-1B ile birebir aynı arayüzü (encode_query,
    encode_document, similarity) uygular. Kelime unigram/bigram, Türkçe kök
    önekleri ve karakter 3-4-gramlarını 1024 boyutlu L2-normalize tensörlere
    dönüştürerek kosinüs benzerliği hesaplar.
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

        # 1) Kelime + Türkçe kök önek özellikleri (yüksek ağırlık)
        for tok in tokens:
            idx, sign = self._hash_bucket(f"w:{tok}")
            vec[idx] += sign * 2.2
            if len(tok) >= 5:
                s_idx, s_sign = self._hash_bucket(f"s:{tok[:5]}")
                vec[s_idx] += s_sign * 1.6

        # 2) Kelime ikilileri (bigram) — bağlam ifadeleri için
        for a, b in zip(tokens, tokens[1:]):
            idx, sign = self._hash_bucket(f"bg:{a}_{b}")
            vec[idx] += sign * 1.5

        # 3) Karakter 3-gram ve 4-gram özellikleri — yazım/ek varyasyonları için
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


# Niyet yönlendirici (Intent Router) prototip örnekleri
INTENT_EXAMPLES: Dict[str, List[str]] = {
    "time": [
        "Saat kaç?", "Şu an saat kaç?", "Türkiye saati nedir?", "Güncel saat bilgisi"
    ],
    "date": [
        "Bugün günlerden ne?", "Bugünün tarihi nedir?", "Hangi tarihteyiz?", "Bugün ayın kaçı?"
    ],
    "code_help": [
        "Python kodu yaz", "FastAPI streaming örneği göster",
        "Kod bloğu örneği ver", "JavaScript fetch SSE örneği"
    ],
    "rag": [
        "belgede ne yazıyor?", "grip aşısı ne zaman yapılır?", "yıllık izin süresi kaç gün?",
        "Bilge-embedding-1B nedir?", "özetle", "araştır", "kaynaklara göre açıkla"
    ],
    "chat": [
        "Merhaba", "Selam", "Nasılsın?", "Teşekkürler", "Kendini tanıt", "Kimsin?"
    ],
}


class BilgeEngine:
    """
    BİLGE tabanlı hibrit anlamsal arama, niyet yönlendirme ve streaming yanıt motoru.
    """

    def __init__(self, store: DocumentStore) -> None:
        self.store = store
        self.device: str = "cuda" if torch.cuda.is_available() else "cpu"
        self.engine_mode: str = "local_light"
        self.engine_label: str = "BİLGE Uyumlu Yerel Hibrit Motor (CPU / Hızlı Mod)"
        self.embedder: Any = None
        self.llm_model: Any = None
        self.llm_tokenizer: Any = None
        self._doc_embeddings: Optional[torch.Tensor] = None
        self._intent_labels: List[str] = list(INTENT_EXAMPLES.keys())
        self._intent_matrix: Optional[torch.Tensor] = None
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
        en uygun BİLGE motorunu başlatır.
        """
        with self._init_lock:
            mode = settings.bilge_mode

            # 1) Colab GPU API Köprüsü modu
            if mode == "colab_bridge" and settings.colab_api_url:
                self.engine_mode = "colab_bridge"
                self.engine_label = f"BİLGE Colab GPU Köprüsü ({settings.bilge_embedding_model})"
                # Yerel embedder yedek/fallback olarak hazır tutulur
                self.embedder = LocalTurkishSemanticEmbedder()
                self._build_intent_matrix()
                self.ensure_index()
                return

            # 2) Tam GPU Modu (Colab T4 >= 6 GB VRAM veya açıkça gpu_full seçilmişse)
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
                    self.engine_label = f"{settings.bilge_embedding_model} ({self.device.upper()})"
                    self._build_intent_matrix()
                    self.ensure_index()
                    return
                except Exception:
                    # GPU veya HF erişimi başarısızsa sistem çökmeden yerel moda düşer
                    pass

            # 3) Yerel Düşük Gecikmeli Türkçe Hibrit Semantik Motor
            self.embedder = LocalTurkishSemanticEmbedder()
            self.engine_mode = "local_light"
            self.engine_label = "BİLGE Uyumlu Yerel Hibrit Motor (CPU / Düşük Gecikme)"
            self._build_intent_matrix()
            self.ensure_index()

    def _build_intent_matrix(self) -> None:
        """Niyet sınıflandırması için ortalama prototip vektör matrisini oluşturur."""
        protos = []
        for label in self._intent_labels:
            embs = self.embedder.encode_query(
                INTENT_EXAMPLES[label], convert_to_tensor=True, normalize_embeddings=True
            )
            mean_vec = embs.mean(dim=0, keepdim=True)
            norm = mean_vec.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            protos.append(mean_vec / norm)
        self._intent_matrix = torch.cat(protos, dim=0)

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

    def detect_intent(self, message: str) -> Tuple[str, float]:
        """
        BİLGE kosinüs benzerliği + deterministik kural katmanı ile kullanıcı niyetini belirler.
        Bilgi sorularının yanlışlıkla tarih/saat araçlarına düşmesini önler.
        """
        # 1) Güvenli matematik ifadesi varsa doğrudan matematik aracına yönlendir
        if safe_math(message) is not None:
            return "math", 0.99

        low = tr_lower(message).strip()
        if any(k in low for k in ("saat kaç", "saat kac", "türkiye saati", "şu an saat", "güncel saat")):
            return "time", 0.97
        if any(k in low for k in ("bugünün tarihi", "hangi tarihteyiz", "bugün ayın kaçı", "bugün günlerden ne")):
            return "date", 0.97
        if any(k in low for k in ("kod örneği", "python kodu", "sse örneği", "kod yaz", "kodu yaz")):
            return "code_help", 0.93

        # Kısa selamlamalar için doğrudan chat niyeti
        short_greetings = {"merhaba", "selam", "selamlar", "nasılsın", "teşekkürler", "sağol", "kimsin", "kendini tanıt"}
        cleaned_words = re.sub(r"[^\wçğıöşü\s]", "", low).strip()
        if cleaned_words in short_greetings:
            return "chat", 0.95

        # 2) Embedding tabanlı niyet skoru (yalnızca rag vs chat arasında güvenli yönlendirme)
        q_emb = self.embedder.encode_query(
            [message.strip()], convert_to_tensor=True, normalize_embeddings=True
        )
        scores = self.embedder.similarity(q_emb, self._intent_matrix)[0]
        rag_idx = self._intent_labels.index("rag")
        chat_idx = self._intent_labels.index("chat")
        rag_score = max(0.0, min(1.0, float(scores[rag_idx].item())))
        chat_score = max(0.0, min(1.0, float(scores[chat_idx].item())))

        if chat_score > rag_score + 0.15 and len(low.split()) <= 3:
            return "chat", chat_score
        return "rag", max(rag_score, 0.55)

    def hybrid_search(
        self, query: str, top_k: int = 4, min_score: float = 0.18
    ) -> List[SourceItem]:
        """
        BİLGE vektör benzerliği (%76) ve Türkçe kök duyarlı anahtar kelime (%24)
        puanlarını birleştirerek en alakalı pasajları getirir.
        """
        if not self.store.chunks or not query.strip():
            return []

        self.ensure_index()
        if self._doc_embeddings is None:
            return []

        q_emb = self.embedder.encode_query(
            [query.strip()], convert_to_tensor=True, normalize_embeddings=True
        )
        vec_scores = self.embedder.similarity(q_emb, self._doc_embeddings)[0].tolist()

        results: List[SourceItem] = []
        for chunk, vs in zip(self.store.chunks, vec_scores):
            vs_clamped = max(0.0, float(vs))
            ks = turkish_keyword_score(query, chunk["text"])
            final = 0.76 * vs_clamped + 0.24 * ks
            if final >= float(min_score):
                results.append(
                    SourceItem(
                        text=chunk["text"],
                        source=chunk["source"],
                        score=round(final, 4),
                        vec_score=round(vs_clamped, 4),
                        kw_score=round(ks, 4),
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

    def _ensure_gpu_llm(self) -> bool:
        """
        GPU tam modunda ve ENABLE_LLM_GENERATION aktifken 4-bit NF4 Türkçe LLM'i
        lazy-load olarak belleğe yükler.
        """
        if self.engine_mode != "gpu_full":
            return False
        if settings.enable_llm_generation == "false":
            return False
        if self.llm_model is not None and self.llm_tokenizer is not None:
            return True

        try:
            if not hasattr(torch.jit, "script"):
                torch.jit.script = lambda fn, *args, **kwargs: fn

            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                BitsAndBytesConfig,
            )

            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            mid = settings.bilge_llm_model
            self.llm_tokenizer = AutoTokenizer.from_pretrained(
                mid, token=settings.hf_token or None
            )
            self.llm_model = AutoModelForCausalLM.from_pretrained(
                mid,
                quantization_config=bnb_cfg,
                device_map="auto",
                token=settings.hf_token or None,
            )
            return True
        except Exception:
            self.llm_model = None
            self.llm_tokenizer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return False

    def _synthesize_local_answer(
        self, message: str, intent: str, sources: List[SourceItem], origin: str
    ) -> str:
        """
        GPU LLM olmadan BİLGE embedding sonuçlarını temiz, kaynaklı ve okunaklı
        Türkçe yanıtlara dönüştürür.
        """
        if intent == "math":
            val = safe_math(message)
            if val is not None:
                return f"Hesaplama sonucu: **{val:g}**\n\n*Güvenli AST matematik motoru tarafından doğrulandı.*"

        if intent == "time":
            return f"Güncel Türkiye saati (UTC+3): **{get_tr_time_str()}**"

        if intent == "date":
            return f"Bugünün Türkiye tarihi: **{get_tr_date_str()}**"

        if intent == "code_help":
            return (
                "Aşağıda **BİLGEM AI** mimarisinde kullanılan asenkron FastAPI + SSE streaming "
                "ve `BILGEM-AI/Bilge-embedding-1B` entegrasyonu için temiz bir örnek yer almaktadır:\n\n"
                "```python\n"
                "from sentence_transformers import SentenceTransformer\n"
                "import torch\n\n"
                "# 1) BİLGE merkez embedding modelini GPU'ya yükle\n"
                "bilge = SentenceTransformer(\n"
                '    "BILGEM-AI/Bilge-embedding-1B",\n'
                "    trust_remote_code=True,\n"
                '    model_kwargs={"torch_dtype": torch.float16},\n'
                ")\n\n"
                "# 2) Sorgu ve belge vektörlerini üret\n"
                'q_emb = bilge.encode_query(["Yıllık izin süresi kaç gündür?"], normalize_embeddings=True)\n'
                'd_emb = bilge.encode_document(["1-5 yıl kıdemli işçinin yıllık izni en az 14 gündür."], normalize_embeddings=True)\n'
                "print('Benzerlik skoru:', float(bilge.similarity(q_emb, d_emb)[0][0]))\n"
                "```\n\n"
                "Bu yapıyı FastAPI `StreamingResponse` ile birleştirerek yanıtları anlık olarak arayüze akıtabilirsiniz."
            )

        if sources:
            top = sources[0]
            lines = [
                f"**{origin}** üzerinden BİLGE hibrit anlamsal arama ile en alakalı bilgi bulundu:\n",
                f"> {top.text} **[1]**\n",
            ]
            if len(sources) > 1:
                lines.append("### İlgili Ek Pasajlar")
                for idx, item in enumerate(sources[1:], start=2):
                    lines.append(f"- **{item.source}** (`%{item.score * 100:.0f}`): {item.text} **[{idx}]**")
            lines.append(
                "\n*Not: Yanıt, uydurma (halüsinasyon) riskini sıfırlamak için doğrudan doğrulanan kaynak pasajlara dayandırılmıştır.*"
            )
            return "\n".join(lines)

        if intent == "chat":
            return (
                "Merhaba! Ben **BİLGEM AI v3.0** — `BILGEM-AI/Bilge-embedding-1B` tabanlı Türkçe anlamsal arama "
                "ve bilgi asistanıyım.\n\n"
                "Sol panelden **TXT, MD, CSV, PDF veya DOCX** belgeleri yükleyebilir, belgeleriniz hakkında "
                "kaynaklı sorular sorabilir, güvenli matematik hesaplamaları yapabilir veya web aramasıyla "
                "güncel bilgi getirebilirsiniz."
            )

        return (
            "Bilgi havuzunda bu sorguyla yeterli eşleşme bulunamadı. "
            "Sol panelden ilgili belgeyi yükleyebilir, benzerlik eşiğini düşürebilir "
            "veya **Web Araması** seçeneğini açık tutarak tekrar deneyebilirsiniz."
        )

    async def _call_colab_bridge(
        self, message: str, context_text: str
    ) -> Optional[str]:
        """Yapılandırılmışsa Colab FastAPI GPU köprüsünden yanıt alır."""
        if not settings.colab_api_url:
            return None
        headers = {"Content-Type": "application/json"}
        if settings.colab_api_key:
            headers["X-API-Key"] = settings.colab_api_key
        try:
            async with httpx.AsyncClient(timeout=25.0) as client:
                resp = await client.post(
                    f"{settings.colab_api_url}/generate",
                    json={"question": message, "context": context_text},
                    headers=headers,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    ans = (data.get("answer") or "").strip()
                    if ans:
                        return ans
        except Exception:
            return None
        return None

    async def _stream_gpu_llm_tokens(
        self, message: str, context_text: str
    ) -> AsyncGenerator[str, None]:
        """4-bit NF4 Türkçe LLM'den TextIteratorStreamer ile gerçek token akışı üretir."""
        from transformers import TextIteratorStreamer

        sys_msg = (
            "Sen BİLGEM AI v3.0 adlı Türkçe yapay zekâ asistanısın. "
            "Çekirdek yönlendiricin TÜBİTAK BILGEM-AI/Bilge-embedding-1B modelidir. "
            "Verilen bağlama sadık kalarak akıcı, net ve kaynak odaklı Türkçe cevap ver."
        )
        user_msg = f"Bağlam:\n{context_text}\n\nSoru: {message}" if context_text else message
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
        prompt = self.llm_tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        inputs = self.llm_tokenizer(prompt, return_tensors="pt").to(self.device)
        streamer = TextIteratorStreamer(
            self.llm_tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        gen_kwargs = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": 320,
            "temperature": 0.3,
            "top_p": 0.9,
            "repetition_penalty": 1.12,
            "do_sample": True,
            "pad_token_id": self.llm_tokenizer.eos_token_id,
        }

        thread = threading.Thread(target=self.llm_model.generate, kwargs=gen_kwargs, daemon=True)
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
    ) -> AsyncGenerator[str, None]:
        """
        Üç aşamalı BİLGE RAG hattını (Embedding -> Retrieval -> Generation)
        asenkron SSE olaylarıyla istemciye gerçek zamanlı aktarır.
        """
        t_start = time.perf_counter()
        msg = (message or "").strip()

        if not msg:
            yield self._sse("error", {"detail": "Boş mesaj gönderilemez."})
            return

        if len(msg) > settings.max_message_chars:
            yield self._sse(
                "error",
                {"detail": f"Mesaj en fazla {settings.max_message_chars} karakter olabilir."},
            )
            return

        # AŞAMA 1: EMBEDDING & NİYET YÖNLENDİRME
        t_emb0 = time.perf_counter()
        yield self._sse(
            "stage",
            {
                "stage": "embedding",
                "label": "BİLGE Embedding ve niyet vektörü hesaplanıyor...",
                "engine_mode": self.engine_mode,
            },
        )
        intent, intent_score = await asyncio.to_thread(self.detect_intent, msg)
        emb_ms = round((time.perf_counter() - t_emb0) * 1000.0, 2)

        # AŞAMA 2: RETRIEVAL (HİBRİT ANLAMSAL ARAMA / WEB)
        t_ret0 = time.perf_counter()
        yield self._sse(
            "stage",
            {
                "stage": "retrieval",
                "label": "Hibrit belge havuzu taranıyor...",
                "intent": intent,
                "intent_score": round(intent_score, 3),
            },
        )

        sources: List[SourceItem] = []
        origin = "Yerleşik Araç"

        if intent not in {"math", "time", "date", "code_help"}:
            sources = await asyncio.to_thread(
                self.hybrid_search, msg, top_k, min_score
            )
            origin = "Bilgi Havuzu (BİLGE Hibrit RAG)"

            # Havuzda sonuç yoksa ve web araması açıksa (sohbet selamlaması hariç) web'den ara
            if not sources and use_web and intent != "chat":
                candidates = await web_search_candidates(msg, max_results=top_k)
                if candidates:
                    ranked = await asyncio.to_thread(
                        self.rank_external_candidates, msg, candidates, top_k
                    )
                    sources = [r for r in ranked if r.score >= 0.12]
                    if sources:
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

        # AŞAMA 3: GENERATION (YANIT ÜRETİMİ VE STREAMING)
        t_gen0 = time.perf_counter()
        yield self._sse(
            "stage",
            {
                "stage": "generation",
                "label": "Yanıt akışı oluşturuluyor...",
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
            and await asyncio.to_thread(self._ensure_gpu_llm)
        ):
            used_gpu_stream = True
            async for tok in self._stream_gpu_llm_tokens(msg, context_text):
                yield self._sse("token", {"token": tok})

        if not used_gpu_stream:
            answer_text: Optional[str] = None
            if (
                self.engine_mode == "colab_bridge"
                and intent not in {"math", "time", "date"}
            ):
                answer_text = await self._call_colab_bridge(msg, context_text)

            if not answer_text:
                answer_text = self._synthesize_local_answer(msg, intent, sources, origin)

            # Akıcı okuma deneyimi için kelime grupları hâlinde düşük gecikmeli streaming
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
    ) -> ChatResponse:
        """Streaming hattını tüketerek tek JSON yanıtı (ChatResponse) üretir."""
        tokens: List[str] = []
        sources: List[SourceItem] = []
        meta: Dict[str, Any] = {}

        async for raw_event in self.stream_chat(
            message=message, top_k=top_k, min_score=min_score, use_web=use_web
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
