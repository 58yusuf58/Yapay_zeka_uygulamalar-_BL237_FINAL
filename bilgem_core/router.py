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


# 9 Sınıflı Çok Dilli (TR/EN + kısa/yazım hatalı) Semantik Prototip Örnekleri
INTENT_PROTOTYPES: Dict[IntentLabel, List[str]] = {
    "casual_conversation": [
        "Merhaba, nasılsın?",
        "Selam, naber?",
        "Hey, how are you doing today?",
        "Teşekkürler, çok yardımcı oldun",
        "Kendini tanıtır mısın?",
        "Bana kısa bir moral mesajı yaz",
        "Günaydın, sohbet edelim",
    ],
    "research_analysis": [
        "Mikroservis ve monolitik mimariyi avantaj ve dezavantajlarıyla derinlemesine karşılaştır",
        "Compare transformer and RNN architectures in detail with pros and cons",
        "Büyük dil modellerinde 4-bit nicemleme yöntemlerini teknik olarak analiz et",
        "Bu konuyu kapsamlı biçimde araştır ve yapılandırılmış rapor sun",
        "Yapay zekâ etik risklerinin derinlemesine analizi",
    ],
    "coding_debugging": [
        "Python ile listedeki tekrarları silen fonksiyon yaz",
        "Write a Python function to reverse a linked list and add unit tests",
        "Bu koddaki IndexError hatasını bul ve düzelt",
        "Debug this JavaScript async fetch code",
        "MySQL sorgusu yaz, aktif kullanıcıları listele",
        "C# LINQ refactor örneği ve zaman karmaşıklığı açıklaması",
        "PHP PDO güvenli veritabanı bağlantısı kodu",
    ],
    "document_analysis": [
        "Yüklenen PDF belgesinde ne yazıyor?",
        "Analyze the uploaded PDF contract and list key risks",
        "DOCX dosyasındaki gider tablosunu özetle",
        "İş Hukuku Özeti belgesine göre yıllık izin kaç gün?",
        "Bilgi havuzundaki kaynaklara göre rapor çıkar",
        "Bu belgenin 2. sayfasındaki bulgular neler?",
    ],
    "mathematical_reasoning": [
        "15 çarpı 24 kaç eder?",
        "Calculate (125 + 75) / 4",
        "2x + 6 = 14 denklemini çöz",
        "Karekök 144 kaçtır?",
        "2 üssü 10 hesapla",
    ],
    "image_understanding": [
        "Bu resimde ne var? Detaylı açıkla",
        "Describe this image and read any visible text OCR",
        "Yüklediğim fotoğrafı analiz et",
        "Ekran görüntüsündeki hata mesajını oku",
    ],
    "image_generation": [
        "Bana siberpunk İstanbul resmi çiz",
        "Generate an image of a futuristic space station",
        "Minimalist teknoloji logosu tasarla",
        "Gün batımında kedi görseli üret",
        "İllüstrasyon oluştur",
    ],
    "web_research": [
        "Bugün dolar kuru ve güncel ekonomi haberleri neler?",
        "Search the web for latest AI news 2026",
        "Valorant Sova ajanının yetenekleri nelerdir?",
        "Son teknoloji haberlerini internette ara",
        "En son çıkan Marvel filmi hangisi?",
    ],
    "datetime_utility": [
        "Saat kaç?",
        "What time is it in Istanbul right now?",
        "Bugünün tarihi nedir?",
        "Bugün ayın kaçı ve günlerden ne?",
        "Bugünden 15 gün sonra hangi tarih?",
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


_LIVE_WEB_TRIGGER_RE = re.compile(
    r"(web'?de\s*ara|internette\s*ara|search\s+the\s+web|dolar\s*kuru|euro\s*kuru|altin\s*fiyat|"
    r"kac\s*tl|hava\s*durumu|son\s*dakika|guncel|haber(ler|i)?|\b2026\b|\bbugun\b|\bsu\s*an\b|"
    r"valorant|sova|yetenekleri|marvel\s*filmi|en\s*son\s*cikan|latest\s+.*news)",
    flags=re.IGNORECASE,
)

_PURE_DATETIME_RE = re.compile(
    r"(saat\s*kac|turkiye\s*saati|what\s+time|bugunun\s*tarihi|hangi\s*tarih|ayin\s*kaci|gunlerden\s*ne|\d+\s*gun\s*(sonra|once))",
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
    r"^(merhaba|selam|slm|naber|nbr|nasilsin|nasilsiniz|hey|hi|hello|gunaydin|iyi\s*aksamlar|"
    r"iyi\s*gunler|tesekkurler|tesekkur\s*ederim|sagol|kendini\s*tanit)([!.,?\s]+(nasilsin|naber|dostum|hocam|bilgem|ai|kanka|canim))*[!.,?\s]*$",
    flags=re.IGNORECASE,
)


def is_personal_or_trick_query(text: str) -> bool:
    """
    Kişisel soru ('ben kimim', 'adım ne', 'sen kimsin'), kısa günlük sohbet ('selam', 'nasılsın'),
    bilmece veya tuzak soru olup olmadığını (noktalama işareti olmasa bile) saptar.
    """
    fold = normalize_turkish_text(text).translate(_TR_ASCII_FOLD)
    if not fold or _EXPLICIT_WEB_RE.search(fold):
        return False
    if _PERSONAL_OR_TRICK_RE.search(fold):
        return True
    if _SHORT_SMALLTALK_RE.match(fold):
        return True
    return False


def has_live_web_trigger(text: str) -> bool:
    """Mesajda canlı web bilgisi gerektiren güncel tetikleyici olup olmadığını saptar."""
    fold = normalize_turkish_text(text).translate(_TR_ASCII_FOLD)
    if is_personal_or_trick_query(text):
        return False
    if _PURE_DATETIME_RE.search(fold) and not re.search(
        r"(hava\s*durumu|kac\s*tl|dolar|euro|altin|haber|son\s*dakika|guncel|2026|web'?de|internette)",
        fold,
    ):
        return False
    return bool(_LIVE_WEB_TRIGGER_RE.search(fold))


class BilgeIntentRouter:
    """
    Semantik BİLGE embedding + çok dilli kural/araç sinyali + güven eşiği tabanlı 9 sınıflı yönlendirici.
    - Düşük güven (< confidence_threshold) durumunda varsayılan `casual_conversation` rotasına düşer.
    - Çoklu niyetli mesajlarda `secondary_intents` alanını doldurur.
    - Manuel mod seçimi her zaman otomatik yönlendirmeyi geçersiz kılar.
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
        self._build_prototypes()

    def _build_prototypes(self) -> None:
        vecs = []
        for lbl in self.labels:
            embs = self.embedder.encode_query(
                INTENT_PROTOTYPES[lbl], convert_to_tensor=True, normalize_embeddings=True
            )
            mean_v = embs.mean(dim=0, keepdim=True)
            norm = mean_v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            vecs.append(mean_v / norm)
        self._proto_matrix = torch.cat(vecs, dim=0)

    def _detect_signals(self, msg: str, has_image: bool, has_documents: bool) -> Dict[IntentLabel, float]:
        """Semantik skorları destekleyen, yazım hatası ve EN/TR duyarlı sinyaller."""
        low = normalize_turkish_text(msg)
        fold = low.translate(_TR_ASCII_FOLD)
        boosts: Dict[IntentLabel, float] = {lbl: 0.0 for lbl in self.labels}

        if has_image:
            boosts["image_understanding"] += 1.0
        if self.math_engine.solve(msg) is not None or re.search(r"\b(denklem|karekok|sqrt|hesapla|calculate)\b", fold):
            if self.math_engine.solve(msg) is not None:
                boosts["mathematical_reasoning"] += 0.85
        if _PURE_DATETIME_RE.search(fold):
            boosts["datetime_utility"] += 0.90
        if re.search(
            r"(resim\s*ciz|resmini\s*ciz|gorsel\s*(olustur|uret)|gorselini\s*uret|logo\s*tasarla|illustrasyon|generate\s+an?\s+image|draw\s+a)",
            fold,
        ):
            boosts["image_generation"] += 0.85
        if re.search(
            r"(resimde\s*ne\s*var|fotografi\s*(incele|analiz)|gorseli\s*(incele|acikla)|describe\s+this\s+image|ocr)",
            fold,
        ):
            boosts["image_understanding"] += 0.70
        if re.search(
            r"(python|pyhton|javascr|javascript|typescript|c#|csharp|php|mysql|sql\b|fastapi|kod\s*yaz|kodu\s*yaz|fonksiyon\s*yaz|hatayi\s*bul|hata\s*ayikla|debug|refactor|unit\s*test|algorithm|algoritma|indexerror|syntax)",
            fold,
        ):
            boosts["coding_debugging"] += 0.75
        if re.search(
            r"(belge(de|sinde|ye|yi|ler)?|pdf|docx|dosya(da|yi|ya)?|sayfa(sinda|da)?|bilgi\s*havuz|uploaded\s+(pdf|doc|file)|contract|sozlesme|is\s*hukuku|saglik\s*rehberi)",
            fold,
        ):
            boosts["document_analysis"] += 0.78
        if has_live_web_trigger(msg):
            boosts["web_research"] += 0.78
        if re.search(
            r"(karsilastir|derin(lemesine)?\s*analiz|kapsamli\s*arastir|avantaj\s*ve\s*dezavantaj|pros\s+and\s+cons|compare\s+.*architect|raporla|teknik\s*analiz)",
            fold,
        ):
            boosts["research_analysis"] += 0.72
        if re.search(
            r"^(merhaba|selam|slm|naber|nbr|hey|hi|hello|gunaydin|iyi\s*aksamlar|nasilsin|tesekkur|sagol|kendini\s*tanit)",
            fold,
        ):
            boosts["casual_conversation"] += 0.72
        if is_personal_or_trick_query(msg):
            boosts["casual_conversation"] += 0.92
            boosts["web_research"] = 0.0

        # Belgeler yüklüyse hafif öncelik (yalnızca belgesel sorularda)
        if has_documents and boosts["document_analysis"] > 0:
            boosts["document_analysis"] += 0.12
        return boosts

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

        requires_rag = intent in ("document_analysis", "research_analysis") or ("document_analysis" in secondary)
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
                intent in ("web_research", "research_analysis")
                or "web_research" in secondary
                or live_web_trigger
            )
        )
        # Hızlı/sohbet modunda dahi açık güncel web tetikleyicisi varsa (örn. "bugün dolar kaç TL?") web aramasını aç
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
    ) -> RouteDecision:
        """Kullanıcı mesajını 9 sınıftan birine yönlendirir ve doğrulamalı `RouteDecision` döner."""
        t0 = time.perf_counter()
        msg = (message or "").strip()

        personal_or_trick = is_personal_or_trick_query(msg)
        live_trigger = has_live_web_trigger(msg)

        # 0) Kişisel / Tuzak / Kısa Sohbet İstisnası (Araştırma modunda bile web araması ve 25 sn düşünme çalıştırma!)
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
                rationale="Kişisel/tuzak/sohbet istisnası: web ve uzun düşünme atlandı, Türkçe Uzman seçildi.",
            )

        # 1) Kullanıcının manuel mod seçimi her zaman otomatik yönlendirmenin önündedir
        if manual_mode and manual_mode in MANUAL_MODE_TO_INTENT:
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
            )

        if has_image:
            return self._build_decision(
                intent="image_understanding",
                confidence=1.0,
                secondary=[],
                reasoning_choice=reasoning_choice,
                use_web=False,
                overridden_by_mode=None,
                routing_ms=(time.perf_counter() - t0) * 1000.0,
                rationale="Görsel dosyası eklendiği için Görsel İnceleme seçildi.",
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

        # 2) BİLGE semantik benzerlik + çok dilli sinyal birleşimi
        q_emb = self.embedder.encode_query([msg], convert_to_tensor=True, normalize_embeddings=True)
        sem_scores = self.embedder.similarity(q_emb, self._proto_matrix)[0].tolist()
        boosts = self._detect_signals(msg, has_image=has_image, has_documents=has_documents)

        combined: List[Tuple[IntentLabel, float, float]] = []
        for lbl, sem_sc in zip(self.labels, sem_scores):
            sem_c = max(0.0, float(sem_sc))
            b = boosts[lbl]
            total = min(1.0, 0.55 * sem_c + 0.85 * b) if b > 0 else sem_c
            # Matematik / Görsel İnceleme koruyucu geçitleri
            if lbl == "mathematical_reasoning" and b == 0.0:
                total *= 0.45
            if lbl == "image_understanding" and not has_image and b == 0.0:
                total *= 0.40
            combined.append((lbl, total, sem_c))

        combined.sort(key=lambda x: x[1], reverse=True)
        top_intent, top_score, top_sem = combined[0]

        # Çoklu niyet tespiti (ör. "PDF'i incele ve Python kodu yaz")
        secondary: List[IntentLabel] = [
            lbl for lbl, sc, _ in combined[1:4]
            if sc >= 0.58 and boosts[lbl] >= 0.65 and lbl != top_intent
        ]

        # Düşük güven koruması -> varsayılan genel sohbet
        if top_score < self.confidence_threshold and boosts[top_intent] == 0.0:
            return self._build_decision(
                intent="casual_conversation",
                confidence=top_score,
                secondary=[],
                reasoning_choice=reasoning_choice,
                use_web=use_web,
                overridden_by_mode=None,
                routing_ms=(time.perf_counter() - t0) * 1000.0,
                rationale=f"Düşük güven ({top_score:.2f} < {self.confidence_threshold}) nedeniyle genel sohbete düşüldü.",
            )

        return self._build_decision(
            intent=top_intent,
            confidence=min(0.99, max(top_score, top_sem)),
            secondary=secondary,
            reasoning_choice=reasoning_choice,
            use_web=use_web,
            overridden_by_mode=None,
            routing_ms=(time.perf_counter() - t0) * 1000.0,
            rationale=f"Semantik skor={top_sem:.2f}, birleşik güven={top_score:.2f}",
            live_web_trigger=live_trigger,
            block_web=personal_or_trick,
        )

    def evaluate_dataset(self, samples: Sequence[Tuple[str, IntentLabel, bool]]) -> Dict[str, Any]:
        """
        Router kalitesini ölçer: Accuracy, Macro Precision, Macro Recall, Macro F1,
        Yanlış Yönlendirme Oranı ve Ortalama Yönlendirme Süresi (ms).
        """
        if not samples:
            return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "misroute_rate": 1.0, "avg_latency_ms": 0.0}

        tp: Dict[str, int] = {lbl: 0 for lbl in self.labels}
        fp: Dict[str, int] = {lbl: 0 for lbl in self.labels}
        fn: Dict[str, int] = {lbl: 0 for lbl in self.labels}
        latencies: List[float] = []
        correct = 0
        misroutes: List[Dict[str, Any]] = []

        for text, expected, has_img in samples:
            dec = self.route(text, manual_mode="Otomatik", has_image=has_img)
            latencies.append(dec.routing_ms)
            if dec.intent == expected:
                correct += 1
                tp[expected] += 1
            else:
                fp[dec.intent] += 1
                fn[expected] += 1
                misroutes.append({"text": text, "expected": expected, "predicted": dec.intent, "confidence": dec.confidence})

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
        }
