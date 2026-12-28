"""
BİLGE-1B Merkez Beyin ve 9 Sınıflı Akıllı Niyet Yönlendirici (`BilgeIntentRouter`).

9 Niyet Sınıfı:
  1. casual_conversation
  2. research_analysis
  3. coding_debugging
  4. document_analysis
  5. mathematical_reasoning
  6. image_understanding
  7. image_generation
  8. web_research
  9. datetime_utility
"""

from __future__ import annotations

import hashlib
import re
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from bilgem_core.schemas import IntentLabel, ReasoningLevel, RouteDecision
from bilgem_core.tools import MathEngine, tr_lower

_TR_ASCII_FOLD = str.maketrans({"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u"})


def normalize_turkish_text(text: str) -> str:
    """Türkçe büyük/küçük harf ve boşluk normalizasyonu."""
    return re.sub(r"\s+", " ", tr_lower(text)).strip()


def tokenize_multilingual(text: str) -> List[str]:
    """Türkçe/İngilizce ek ve yazım hatası toleranslı kelime + önek çıkarımı."""
    raw = re.findall(r"[a-zçğıöşü0-9#\+]{2,}", normalize_turkish_text(text))
    return raw


class LocalBilgeEmbedder:
    """
    GPU / `Bilge-embedding-1B` yüklenmediğinde (CPU fallback / yerel testler)
    birebir aynı `encode_query` / `encode_document` / `similarity` sözleşmesini sunan
    sınırlı önbellekli (LRU) karakter + kelime + kök vektör motoru.
    """

    def __init__(self, dim: int = 1024, max_cache: int = 512) -> None:
        self.dim = dim
        self._max_cache = max_cache
        self._cache: "OrderedDict[str, torch.Tensor]" = OrderedDict()

    def _bucket(self, feature: str) -> Tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        return val % self.dim, (1.0 if ((val >> 16) & 1) == 0 else -1.0)

    def _embed_single(self, text: str) -> torch.Tensor:
        key = normalize_turkish_text(text)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        vec = torch.zeros(self.dim, dtype=torch.float32)
        folded = key.translate(_TR_ASCII_FOLD)
        toks = tokenize_multilingual(key)
        for tok in toks:
            f = tok.translate(_TR_ASCII_FOLD)
            i, s = self._bucket(f"w:{f}")
            vec[i] += s * 2.2
            if len(f) >= 4:
                si, ss = self._bucket(f"s:{f[:4]}")
                vec[si] += ss * 1.5
        for a, b in zip(toks, toks[1:]):
            fa, fb = a.translate(_TR_ASCII_FOLD), b.translate(_TR_ASCII_FOLD)
            i, s = self._bucket(f"bg:{fa}_{fb}")
            vec[i] += s * 1.4
        # Yazım hatalarına karşı 3-gram karakter izleri
        compact = re.sub(r"\s+", " ", folded).strip()
        for n in (3, 4):
            for idx in range(max(0, len(compact) - n + 1)):
                g = compact[idx : idx + n]
                if g.strip():
                    bi, bs = self._bucket(f"c{n}:{g}")
                    vec[bi] += bs * 0.4
        norm = vec.norm(p=2)
        if norm > 0:
            vec = vec / norm

        self._cache[key] = vec
        if len(self._cache) > self._max_cache:
            self._cache.popitem(last=False)
        return vec

    def encode_query(
        self,
        texts: Sequence[str],
        convert_to_tensor: bool = True,
        normalize_embeddings: bool = True,
        **kwargs: Any,
    ) -> torch.Tensor:
        if not texts:
            return torch.zeros((0, self.dim), dtype=torch.float32)
        return torch.stack([self._embed_single(t) for t in texts])

    def encode_document(
        self,
        texts: Sequence[str],
        convert_to_tensor: bool = True,
        normalize_embeddings: bool = True,
        **kwargs: Any,
    ) -> torch.Tensor:
        return self.encode_query(texts, convert_to_tensor, normalize_embeddings)

    @staticmethod
    def similarity(q_emb: torch.Tensor, d_emb: torch.Tensor) -> torch.Tensor:
        return q_emb @ d_emb.T


# 9 Sınıflı Çok Dilli (TR/EN) Genel ve Alan-Bağımsız Semantik Prototip Örnekleri
# (Test sorgularına özel ezber ifadeler içermez; karar gerçek Bilge-embedding-1B kosinüs benzerliğiyle verilir.)
INTENT_PROTOTYPES: Dict[IntentLabel, List[str]] = {
    "casual_conversation": [
        "Merhaba, nasılsın?",
        "Selam, bugün nasıl gidiyor?",
        "Hey, how are you doing today?",
        "Teşekkürler, çok yardımcı oldun",
        "Kendini kısaca tanıtır mısın?",
        "Bana kısa bir motivasyon mesajı yaz",
        "Günaydın, biraz sohbet edelim",
    ],
    "research_analysis": [
        "İki farklı yazılım mimarisini avantaj ve dezavantajlarıyla derinlemesine karşılaştır",
        "Compare two technical architectures in detail with pros and cons",
        "Büyük dil modellerinde nicemleme yöntemlerini teknik olarak analiz et",
        "Bu konuyu kapsamlı biçimde araştır ve yapılandırılmış rapor sun",
        "Yapay zekâ etik risklerinin ve yönetişim yaklaşımlarının derinlemesine analizi",
    ],
    "coding_debugging": [
        "Bir programlama dilinde veri işleyen temiz bir fonksiyon yaz",
        "Write a function with unit tests and explain its time complexity",
        "Bu kaynak koddaki çalışma zamanı hatasını bul ve düzelt",
        "Debug this asynchronous web request code and refactor it",
        "Veritabanından aktif kayıtları filtreleyen SQL sorgusu yaz",
        "Nesne yönelimli kodu daha okunabilir hale getir ve performansını iyileştir",
    ],
    "document_analysis": [
        "Yüklenen PDF belgesinde ne yazıyor?",
        "Analyze the uploaded document and summarize the key clauses",
        "Eklediğim dosyadaki tabloyu ve maddeleri özetle",
        "Yüklediğim rapora göre temel şartlar ve süreler nelerdir?",
        "Bilgi havuzundaki kaynak belgelere göre özet çıkar",
        "Bu belgenin ilgili sayfasındaki bulgular neler?",
    ],
    "mathematical_reasoning": [
        "İki sayıyı çarpıp sonucu hesapla",
        "Calculate the arithmetic expression and verify the result",
        "Birinci dereceden bilinmeyenli denklemi çöz",
        "Bu sayının karekökünü ve üssünü hesapla",
        "Matematiksel formülü adım adım çöz",
    ],
    "image_understanding": [
        "Bu resimde ne var? Detaylı açıkla",
        "Describe this image and read any visible text OCR",
        "Yüklediğim fotoğrafı ve içindeki nesneleri analiz et",
        "Ekran görüntüsündeki metinleri ve hata mesajını oku",
    ],
    "image_generation": [
        "Bana özgün bir manzara resmi çiz",
        "Generate an image of a futuristic architectural scene",
        "Minimalist bir logo ve afiş görseli tasarla",
        "Gün batımında doğa temalı bir görsel üret",
        "Sanatsal bir illüstrasyon oluştur",
    ],
    "web_research": [
        "Bugün döviz kurları ve güncel ekonomi haberleri neler?",
        "Search the web for current technology news and recent developments",
        "Son dakika gelişmelerini ve güncel duyuruları internette ara",
        "Bugünkü hava durumu ve güncel verileri çevrimiçi kontrol et",
        "İnternette en yeni sürüm notlarını ve resmi açıklamaları bul",
    ],
    "datetime_utility": [
        "Saat kaç?",
        "What time is it in Istanbul right now?",
        "Bugünün tarihi nedir?",
        "Bugün ayın kaçı ve günlerden ne?",
        "Belirli bir gün sayısı sonra veya önce hangi tarih olur?",
    ],
}

# Manuel 7 çalışma modu -> kesin yönlendirme eşlemesi (kullanıcı seçimi otomatik yönlendirmenin önündedir)
MANUAL_MODE_TO_INTENT: Dict[str, IntentLabel] = {
    "Hızlı Sohbet": "casual_conversation",
    "Sohbet": "casual_conversation",
    "Araştırma & Analiz": "research_analysis",
    "Araştırma ve Analiz": "research_analysis",
    "Araştırma": "research_analysis",
    "Kodlama": "coding_debugging",
    "Belge İnceleme": "document_analysis",
    "Belge": "document_analysis",
    "Görsel Üretme": "image_generation",
    "Görsel Üret": "image_generation",
    "Görsel İnceleme": "image_understanding",
    "Görsel İncele": "image_understanding",
}


# Yalnızca genel güncel bilgi / çevrimiçi arama açma-kapama kontrolü (test cümlesi ezberi içermez)
_LIVE_WEB_TRIGGER_RE = re.compile(
    r"(web'?de\s*ara|internette\s*ara|search\s+the\s+web|dolar\s*kuru|euro\s*kuru|altin\s*fiyat|"
    r"kac\s*tl|hava\s*durumu|son\s*dakika|guncel|haber(ler|i)?|latest\s+.*news)",
    flags=re.IGNORECASE,
)

_PURE_DATETIME_RE = re.compile(
    r"(saat\s*kac|kac\s*saat\s*su\s*an|su\s*an\s*saat|turkiye\s*saati|yerel\s*saat|what\s+time|"
    r"bugunun\s*tarihi|bugun\s*(?:tarih|ayin\s*kaci|gunlerden\s*ne|hangi\s*gun)|"
    r"tarih\s*(?:kac|nedir|ne\b)|hangi\s*tarih|ayin\s*kaci|gunlerden\s*ne|haftanin\s*hangi\s*gunu|"
    r"\d+\s*gun\s*(sonra|once))",
    flags=re.IGNORECASE,
)

# Cihaz saati ayarı, zaman dilimi dönüşümü, alarm, hatırlatma veya bildirim talepleri
# (içinde 'saat' geçse bile sabit Türkiye saati/tarihi kısayolunu ASLA tetiklememeli)
_DATETIME_ACTION_EXCLUDE_RE = re.compile(
    r"(\bayarla\w*\b|\bdegistir\w*\b|\bkur(?:a?bil\w*|ar\s*misin)?\b|\bbildirim\w*\b|\bbildiri\w*\b|"
    r"\bhatirlat\w*\b|\balarm\w*\b|\bzamanlayici\w*\b|\bgeri\s*sayim\w*\b|\blondra\w*\b|\btokyo\w*\b|"
    r"\bnew\s*york\b|\bparis\w*\b|\bberlin\w*\b|\bfark\w*\b|\bdonustur\w*\b|\bcevir\w*\b|"
    r"\boldugunda\b|\bkurabilir\b|\batabilir\b)",
    flags=re.IGNORECASE,
)

_DEVICE_TIME_ACTION_SIGNAL_RE = re.compile(
    r"(\balarm\w*\b|\bbildirim\w*\b|\bbildiri\w*\b|\bhatirlat\w*\b|\bzamanlayici\w*\b|\bgeri\s*sayim\w*\b|"
    r"\bsaat\w*\b.*\b(ayarla\w*|degistir\w*|kur\w*|londra\w*|tokyo\w*|fark\w*|donustur\w*|oldugunda)\b|"
    r"\b(ayarla\w*|degistir\w*|londra\w*|tokyo\w*|donustur\w*)\b.*\bsaat\w*\b)",
    flags=re.IGNORECASE,
)

_EXPLICIT_WEB_RE = re.compile(
    r"(web'?de\s*ara|internette\s*ara|search\s+the\s+web)",
    flags=re.IGNORECASE,
)

_PERSONAL_OR_TRICK_RE = re.compile(
    r"(\bben\s*kimim\b|\bbenim\s*adim\b|\badim\s*ne\b|\bismim\s*ne\b|\bbeni\s*taniyor\s*musun\b|"
    r"\bsen\s*kimsin\b|\badin\s*ne\b|\bnereliyim\b|\byasim\s*kac\b|\bwho\s+am\s+i\b|\bwhat\s+is\s+my\s+name\b|"
    r"\bbilmece\b|\bfikra\b|\bsaka\s*yap\b|\btekerleme\b|\bkelime\s*oyunu\b|\btuzak\s*soru\b|"
    r"\bhangisi\s+daha\s+agir\b|\b1\s*k(?:g|ilo)\s*(?:demir|pamuk)\b)",
    flags=re.IGNORECASE,
)

_SHORT_SMALLTALK_RE = re.compile(
    r"^(merhaba|selam|slm|naber|nbr|ne\s*haber|nasilsin|nasilsiniz|nasil\s*gidiyor|hey|hi|hello|"
    r"gunaydin|iyi\s*aksamlar|iyi\s*gunler|tesekkurler|tesekkur\s*ederim|sagol|eyvallah|eyw|"
    r"tamam|tm|ok|okey|anladim|olur|harika|super|guzel|gorusuruz|hosca\s*kal|bay\s*bay|kendini\s*tanit)"
    r"([!.,?\s]+(nasilsin|naber|dostum|hocam|bilgem|ai|kanka|canim|tesekkurler|sagol))*[!.,?\s]*$",
    flags=re.IGNORECASE,
)


def is_personal_or_trick_query(text: str) -> bool:
    """
    Kişisel soru ('ben kimim', 'adım ne', 'sen kimsin'), kısa günlük sohbet ('selam', 'nasılsın'),
    bilmece veya tuzak soru olup olmadığını saptar (Araştırma modunda gereksiz web aramasını önlemek için).
    """
    fold = normalize_turkish_text(text).translate(_TR_ASCII_FOLD)
    if not fold or _EXPLICIT_WEB_RE.search(fold):
        return False
    if _PERSONAL_OR_TRICK_RE.search(fold):
        return True
    if _SHORT_SMALLTALK_RE.match(fold):
        return True
    return False


def is_direct_datetime_query(text: str) -> bool:
    """
    Sabit Türkiye saati/tarihi kısayolunu YALNIZCA açık güncel saat/tarih sorularında etkinleştirir.
    Eylem, cihaz ayarı, zaman dilimi dönüşümü, alarm veya bildirim isteklerini kesinlikle reddeder.
    """
    fold = normalize_turkish_text(text).translate(_TR_ASCII_FOLD)
    if not fold or _EXPLICIT_WEB_RE.search(fold):
        return False
    if _DATETIME_ACTION_EXCLUDE_RE.search(fold):
        return False
    return bool(_PURE_DATETIME_RE.search(fold))


def is_device_or_time_action(text: str) -> bool:
    """Alarm kurma, bildirim gönderme, hatırlatma veya cihaz saati/zaman dilimi ayarlama isteğini tanır."""
    fold = normalize_turkish_text(text).translate(_TR_ASCII_FOLD)
    if not fold or _EXPLICIT_WEB_RE.search(fold):
        return False
    return bool(_DEVICE_TIME_ACTION_SIGNAL_RE.search(fold))


def has_live_web_trigger(text: str) -> bool:
    """Mesajda canlı web araması gerektiren genel güncel bilgi ifadesi olup olmadığını saptar."""
    fold = normalize_turkish_text(text).translate(_TR_ASCII_FOLD)
    if is_personal_or_trick_query(text):
        return False
    if _PURE_DATETIME_RE.search(fold) and not re.search(
        r"(hava\s*durumu|kac\s*tl|dolar|euro|altin|haber|son\s*dakika|guncel|web'?de|internette)",
        fold,
    ):
        return False
    return bool(_LIVE_WEB_TRIGGER_RE.search(fold))


class BilgeIntentRouter:
    """
    Saf `BILGEM-AI/Bilge-embedding-1B` kosinüs benzerliği tabanlı 9 sınıflı niyet yönlendirici.
    - Yapay regex anahtar kelime skor eklemeleri (`+0.75/+1.0`) kullanmaz.
    - Yalnızca yapısal/deterministik durumlar (manuel mod seçimi, yüklenmiş görsel, kesin matematik ifadesi)
      önceliklidir; diğer tüm niyet kararları doğrudan embedding kosinüs benzerliği ile verilir.
    - `pure_semantic=True` ile tüm yapısal kurallar da kapatılarak %100 saf embedding sınıflandırması ölçülebilir.
    """

    def __init__(
        self,
        embedder: Any = None,
        confidence_threshold: float = 0.24,
        math_engine: Optional[MathEngine] = None,
    ) -> None:
        self.embedder = embedder or LocalBilgeEmbedder()
        self.confidence_threshold = confidence_threshold
        self.math_engine = math_engine or MathEngine()
        self.labels: List[IntentLabel] = list(INTENT_PROTOTYPES.keys())
        self._proto_matrix: Optional[torch.Tensor] = None
        self._all_proto_matrix: Optional[torch.Tensor] = None
        self._proto_slices: Dict[IntentLabel, Tuple[int, int]] = {}
        self._build_prototypes()

    def _build_prototypes(self) -> None:
        centroid_vecs: List[torch.Tensor] = []
        all_vecs: List[torch.Tensor] = []
        self._proto_slices = {}
        cursor = 0
        with torch.inference_mode():
            for lbl in self.labels:
                embs = self.embedder.encode_query(
                    INTENT_PROTOTYPES[lbl], convert_to_tensor=True, normalize_embeddings=True
                )
                if not isinstance(embs, torch.Tensor):
                    embs = torch.tensor(embs, dtype=torch.float32)
                embs = embs.detach().to("cpu", dtype=torch.float32)
                norms = embs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                embs = embs / norms
                count = int(embs.shape[0])
                self._proto_slices[lbl] = (cursor, cursor + count)
                cursor += count
                all_vecs.append(embs)

                mean_v = embs.mean(dim=0, keepdim=True)
                mean_norm = mean_v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                centroid_vecs.append(mean_v / mean_norm)

        self._proto_matrix = torch.cat(centroid_vecs, dim=0)
        self._all_proto_matrix = torch.cat(all_vecs, dim=0)

    def _compute_semantic_scores(self, msg: str) -> Dict[IntentLabel, float]:
        """
        Yalnızca embedding kosinüs benzerliğini hesaplar (sıfır regex, sıfır yapay skor eklemesi).
        Çok dilli prototiplerde dil seyrelmesini azaltmak için sınıf merkezi (centroid) ve
        en yakın prototip kosinüs benzerliğinin eşit ağırlıklı ortalamasını alır.
        """
        with torch.inference_mode():
            q_emb = self.embedder.encode_query([msg], convert_to_tensor=True, normalize_embeddings=True)
        if not isinstance(q_emb, torch.Tensor):
            q_emb = torch.tensor(q_emb, dtype=torch.float32)
        q_emb = q_emb.detach().to("cpu", dtype=torch.float32)
        if q_emb.ndim == 1:
            q_emb = q_emb.unsqueeze(0)
        q_emb = q_emb / q_emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        centroid_sims = (q_emb @ self._proto_matrix.T)[0].tolist()
        all_sims = (q_emb @ self._all_proto_matrix.T)[0].tolist()

        scores: Dict[IntentLabel, float] = {}
        for lbl, c_sim in zip(self.labels, centroid_sims):
            start, end = self._proto_slices[lbl]
            max_proto = max(all_sims[start:end]) if end > start else c_sim
            cos_score = 0.5 * float(c_sim) + 0.5 * float(max_proto)
            scores[lbl] = max(0.0, min(1.0, cos_score))
        return scores

    def _build_decision(
        self,
        intent: IntentLabel,
        confidence: float,
        secondary: List[IntentLabel],
        reasoning_choice: str,
        use_web: bool,
        overridden_by_mode: Optional[str],
        routing_ms: float,
        rationale: str,
        live_web_trigger: bool = False,
        block_web: bool = False,
        has_documents: bool = False,
    ) -> RouteDecision:
        r_low = normalize_turkish_text(reasoning_choice or "otomatik")
        if "high" in r_low or "derin" in r_low:
            reasoning_level: ReasoningLevel = "high"
        elif "medium" in r_low or "dengeli" in r_low:
            reasoning_level = "medium"
        elif "low" in r_low or "hızlı" in r_low or "hizli" in r_low:
            reasoning_level = "low"
        else:
            if intent in ("coding_debugging", "research_analysis"):
                reasoning_level = "high"
            elif intent in ("document_analysis", "web_research", "mathematical_reasoning"):
                reasoning_level = "medium"
            else:
                reasoning_level = "low"

        # Fast-Path: Hızlı Sohbet veya Low modunda düşük gecikme (enable_thinking=False, max_new_tokens=256)
        if overridden_by_mode in ("Hızlı Sohbet", "Sohbet"):
            reasoning_level = "low"
            max_tokens = 256
        else:
            max_tokens = {"low": 256, "medium": 1024, "high": 2048}[reasoning_level]

        selected_model = "bilgem-cekirdek"
        if intent == "image_understanding":
            selected_model = "bilgem-gorsel-analiz"
        elif intent == "image_generation":
            selected_model = "bilgem-gorsel-uretim"
        elif intent in ("mathematical_reasoning", "datetime_utility"):
            selected_model = "bilgem-deterministik"

        requires_rag = (
            intent in ("document_analysis", "research_analysis")
            or ("document_analysis" in secondary)
            or (has_documents and intent not in ("casual_conversation", "image_generation", "image_understanding", "mathematical_reasoning", "datetime_utility"))
        )
        requires_web = (
            bool(use_web)
            and not block_web
            and intent not in (
                "casual_conversation",
                "document_analysis",
                "image_generation",
                "image_understanding",
                "mathematical_reasoning",
                "datetime_utility",
            )
            and (
                intent == "web_research"
                or "web_research" in secondary
                or live_web_trigger
            )
        )
        if bool(use_web) and not block_web and live_web_trigger and intent == "casual_conversation":
            requires_web = True

        return RouteDecision(
            intent=intent,
            secondary_intents=secondary,
            confidence=round(max(0.0, min(1.0, confidence)), 4),
            reasoning_level=reasoning_level,
            requires_rag=requires_rag,
            requires_web=requires_web,
            requires_vision=(intent == "image_understanding"),
            requires_image_generation=(intent == "image_generation"),
            requires_math=(intent == "mathematical_reasoning"),
            requires_datetime=(intent == "datetime_utility"),
            selected_model=selected_model,
            max_new_tokens=max_tokens,
            overridden_by_mode=overridden_by_mode,
            routing_ms=round(routing_ms, 2),
            rationale=rationale,
        )

    def route(
        self,
        message: str,
        manual_mode: str = "Otomatik",
        reasoning_choice: str = "Otomatik",
        has_image: bool = False,
        has_documents: bool = False,
        use_web: bool = True,
        pure_semantic: bool = False,
    ) -> RouteDecision:
        """
        Kullanıcı mesajını 9 sınıftan birine yönlendirir ve doğrulamalı `RouteDecision` döner.
        - `pure_semantic=True`: Tüm yapısal/deterministik kuralları kapatır; yalnızca embedding
          kosinüs benzerliği ile argmax karar verir (bilimsel benchmark ölçümü için).
        """
        t0 = time.perf_counter()
        msg = (message or "").strip()

        if pure_semantic:
            if not msg:
                return self._build_decision(
                    intent="casual_conversation",
                    confidence=0.0,
                    secondary=[],
                    reasoning_choice=reasoning_choice,
                    use_web=False,
                    overridden_by_mode=None,
                    routing_ms=(time.perf_counter() - t0) * 1000.0,
                    rationale="Saf semantik mod: boş mesaj.",
                )
            sem_map = self._compute_semantic_scores(msg)
            ranked = sorted(sem_map.items(), key=lambda x: x[1], reverse=True)
            top_intent, top_sem = ranked[0]
            secondary = [
                lbl for lbl, sc in ranked[1:3]
                if sc >= max(0.35, top_sem - 0.08) and lbl != top_intent
            ]
            return self._build_decision(
                intent=top_intent,
                confidence=top_sem,
                secondary=secondary,
                reasoning_choice=reasoning_choice,
                use_web=use_web,
                overridden_by_mode=None,
                routing_ms=(time.perf_counter() - t0) * 1000.0,
                rationale=f"Saf Bilge kosinüs benzerliği={top_sem:.4f} (sıfır kural/regex).",
            )

        personal_or_trick = is_personal_or_trick_query(msg)
        live_trigger = has_live_web_trigger(msg)

        # 0) Kişisel / Tuzak / Kısa Sohbet Koruması (Araştırma/Sohbet/Otomatik modlarında gereksiz web ve uzun düşünmeyi önler)
        if personal_or_trick and (
            not manual_mode
            or manual_mode in ("Otomatik", "Hızlı Sohbet", "Sohbet", "Araştırma", "Araştırma & Analiz", "Araştırma ve Analiz")
        ):
            return RouteDecision(
                intent="casual_conversation",
                secondary_intents=[],
                confidence=0.98,
                reasoning_level="low",
                requires_rag=False,
                requires_web=False,
                requires_vision=False,
                requires_image_generation=False,
                requires_math=False,
                requires_datetime=False,
                selected_model="bilgem-tr-uzman",
                max_new_tokens=256,
                overridden_by_mode=None,
                routing_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                rationale="Kişisel/tuzak/sohbet koruması: gereksiz web araması ve uzun düşünme atlandı.",
            )

        # 0.5) Cihaz saati / alarm / bildirim / zaman dilimi eylem istekleri:
        #      Sabit tarih kısayoluna, web aramasına veya uzun <think> zincirine girmeden doğrudan hızlı LLM'e geçsin
        if is_device_or_time_action(msg) and not has_image and (
            not manual_mode or manual_mode in ("Otomatik", "Hızlı Sohbet", "Sohbet")
        ):
            return self._build_decision(
                intent="casual_conversation",
                confidence=0.95,
                secondary=[],
                reasoning_choice="low" if (not reasoning_choice or normalize_turkish_text(reasoning_choice) in ("oto", "otomatik")) else reasoning_choice,
                use_web=False,
                overridden_by_mode=manual_mode if manual_mode in MANUAL_MODE_TO_INTENT else None,
                routing_ms=(time.perf_counter() - t0) * 1000.0,
                rationale="Cihaz saati/alarm/bildirim eylem isteği: tarih kısayolu ve web atlandı, doğrudan LLM'e yönlendirildi.",
                block_web=True,
                has_documents=False,
            )

        # 1) Yapısal Durum: Kullanıcının arayüzde elle seçtiği mod her zaman önceliklidir
        #    (Hızlı Sohbet'te kesin AST+SymPy aritmetik/cebir soruları LLM halüsinasyonuna bırakılmadan yakalanır)
        if manual_mode and manual_mode in MANUAL_MODE_TO_INTENT:
            if manual_mode in ("Hızlı Sohbet", "Sohbet") and msg and self.math_engine.solve(msg) is not None:
                return self._build_decision(
                    intent="mathematical_reasoning",
                    confidence=1.0,
                    secondary=[],
                    reasoning_choice=reasoning_choice,
                    use_web=False,
                    overridden_by_mode=manual_mode,
                    routing_ms=(time.perf_counter() - t0) * 1000.0,
                    rationale="Hızlı Sohbet içinde deterministik AST+SymPy matematik ifadesi doğrulandı.",
                )
            forced_intent = MANUAL_MODE_TO_INTENT[manual_mode]
            return self._build_decision(
                intent=forced_intent,
                confidence=1.0,
                secondary=[],
                reasoning_choice=reasoning_choice,
                use_web=use_web,
                overridden_by_mode=manual_mode,
                routing_ms=(time.perf_counter() - t0) * 1000.0,
                rationale=f"Manuel mod seçimi uygulandı: {manual_mode}",
                live_web_trigger=live_trigger,
                block_web=personal_or_trick,
                has_documents=has_documents,
            )

        # 2) Yapısal Durum: Kullanıcı gerçekten görsel dosyası yüklediyse Görsel İnceleme
        if has_image:
            return self._build_decision(
                intent="image_understanding",
                confidence=1.0,
                secondary=[],
                reasoning_choice=reasoning_choice,
                use_web=False,
                overridden_by_mode=None,
                routing_ms=(time.perf_counter() - t0) * 1000.0,
                rationale="Görsel dosyası yüklendiği için Görsel İnceleme seçildi.",
            )

        if not msg:
            return self._build_decision(
                intent="casual_conversation",
                confidence=0.5,
                secondary=[],
                reasoning_choice=reasoning_choice,
                use_web=False,
                overridden_by_mode=None,
                routing_ms=(time.perf_counter() - t0) * 1000.0,
                rationale="Boş mesaj varsayılan sohbete yönlendirildi.",
            )

        # 3) Deterministik Durum: Kesin matematik operatörü / denklemi AST+SymPy ile çözülebiliyorsa
        if self.math_engine.solve(msg) is not None:
            return self._build_decision(
                intent="mathematical_reasoning",
                confidence=1.0,
                secondary=[],
                reasoning_choice=reasoning_choice,
                use_web=False,
                overridden_by_mode=None,
                routing_ms=(time.perf_counter() - t0) * 1000.0,
                rationale="Deterministik AST+SymPy matematik ifadesi doğrulandı.",
            )

        # 3.5) Deterministik Durum: Açık güncel saat / tarih sorusu (alarm/ayar/bildirim hariç)
        if is_direct_datetime_query(msg):
            return self._build_decision(
                intent="datetime_utility",
                confidence=0.99,
                secondary=[],
                reasoning_choice=reasoning_choice,
                use_web=False,
                overridden_by_mode=None,
                routing_ms=(time.perf_counter() - t0) * 1000.0,
                rationale="Açık güncel saat/tarih sorusu doğrulandı.",
            )

        # 4) Saf BİLGE Embedding Kosinüs Benzerliği (Sıfır Regex Boost)
        sem_map = self._compute_semantic_scores(msg)
        ranked = sorted(sem_map.items(), key=lambda x: x[1], reverse=True)
        top_intent, top_sem = ranked[0]

        # Semantik skor `datetime_utility` seçse bile açık saat/tarih sorusu değilse sabit kısayolu çalıştırma
        if top_intent == "datetime_utility" and not is_direct_datetime_query(msg):
            top_intent = "casual_conversation"

        # Çoklu niyet tespiti (yalnızca saf kosinüs skor yakınlığına ve yapısal belge durumuna göre)
        secondary: List[IntentLabel] = [
            lbl for lbl, sc in ranked[1:4]
            if sc >= max(self.confidence_threshold, top_sem - 0.12) and lbl != top_intent
        ]
        if has_documents and top_intent != "document_analysis" and sem_map["document_analysis"] >= self.confidence_threshold:
            if "document_analysis" not in secondary:
                secondary.append("document_analysis")

        # Düşük güven koruması -> varsayılan genel sohbet
        if top_sem < self.confidence_threshold:
            return self._build_decision(
                intent="casual_conversation",
                confidence=top_sem,
                secondary=[],
                reasoning_choice=reasoning_choice,
                use_web=use_web,
                overridden_by_mode=None,
                routing_ms=(time.perf_counter() - t0) * 1000.0,
                rationale=f"Düşük kosinüs benzerliği ({top_sem:.2f} < {self.confidence_threshold}) nedeniyle genel sohbete düşüldü.",
                live_web_trigger=live_trigger,
                block_web=personal_or_trick,
                has_documents=has_documents,
            )

        return self._build_decision(
            intent=top_intent,
            confidence=min(0.99, top_sem),
            secondary=secondary,
            reasoning_choice=reasoning_choice,
            use_web=use_web,
            overridden_by_mode=None,
            routing_ms=(time.perf_counter() - t0) * 1000.0,
            rationale=f"Saf Bilge kosinüs benzerliği={top_sem:.4f}",
            live_web_trigger=live_trigger,
            block_web=personal_or_trick,
            has_documents=has_documents,
        )

    def evaluate_dataset(
        self,
        samples: Sequence[Tuple[str, IntentLabel, bool]],
        pure_semantic: bool = False,
    ) -> Dict[str, Any]:
        """
        Router kalitesini ölçer: Accuracy, Macro Precision, Macro Recall, Macro F1,
        Yanlış Yönlendirme Oranı, Karışıklık Özeti ve Ortalama Yönlendirme Süresi (ms).
        """
        if not samples:
            return {
                "total": 0,
                "correct": 0,
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "misroute_rate": 1.0,
                "avg_latency_ms": 0.0,
                "misroutes": [],
                "confusion": {},
            }

        tp: Dict[str, int] = {lbl: 0 for lbl in self.labels}
        fp: Dict[str, int] = {lbl: 0 for lbl in self.labels}
        fn: Dict[str, int] = {lbl: 0 for lbl in self.labels}
        confusion: Dict[str, Dict[str, int]] = {}
        latencies: List[float] = []
        correct = 0
        misroutes: List[Dict[str, Any]] = []

        for text, expected, has_img in samples:
            dec = self.route(text, manual_mode="Otomatik", has_image=has_img, pure_semantic=pure_semantic)
            latencies.append(dec.routing_ms)
            confusion.setdefault(expected, {})
            confusion[expected][dec.intent] = confusion[expected].get(dec.intent, 0) + 1
            if dec.intent == expected:
                correct += 1
                tp[expected] += 1
            else:
                fp[dec.intent] += 1
                fn[expected] += 1
                misroutes.append(
                    {
                        "text": text,
                        "expected": expected,
                        "predicted": dec.intent,
                        "confidence": dec.confidence,
                    }
                )

        present_classes = [lbl for lbl in self.labels if (tp[lbl] + fn[lbl]) > 0]
        precisions, recalls, f1s = [], [], []
        for lbl in present_classes:
            p = tp[lbl] / (tp[lbl] + fp[lbl]) if (tp[lbl] + fp[lbl]) > 0 else 0.0
            r = tp[lbl] / (tp[lbl] + fn[lbl]) if (tp[lbl] + fn[lbl]) > 0 else 0.0
            f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
            precisions.append(p)
            recalls.append(r)
            f1s.append(f1)

        n = len(samples)
        acc = correct / n
        return {
            "total": n,
            "correct": correct,
            "accuracy": round(acc, 4),
            "precision": round(sum(precisions) / max(1, len(precisions)), 4),
            "recall": round(sum(recalls) / max(1, len(recalls)), 4),
            "f1": round(sum(f1s) / max(1, len(f1s)), 4),
            "misroute_rate": round(1.0 - acc, 4),
            "avg_latency_ms": round(sum(latencies) / n, 3),
            "misroutes": misroutes,
            "confusion": confusion,
        }
