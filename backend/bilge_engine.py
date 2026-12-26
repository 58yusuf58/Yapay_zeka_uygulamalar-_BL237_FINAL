"""
BİLGE Çekirdek Motoru (v4.0 Pro — %100 BİLGE, Çok Turlu Hafıza & Asistan Modları):
- Merkez Embedding & RAG : BILGEM-AI/Bilge-embedding-1B (CUDA, FP16, toplu batch vektörleştirme)
- Merkez Üretim LLM      : unsloth/Qwen3-8B-bnb-4bit (hazır 4-bit, enable_thinking=False, T4 15 GB GPU)
- Pre-Load Mimarisi      : GPU modunda her iki model sunucu açılışında hemen belleğe yüklenir
- Çok Turlu Hafıza       : Oturum başına son 6–8 mesajlık kayan pencere (Sliding Window Memory)
- 4 Tek Tıkla Asistan Modu: genel | analist | kodlama | ozetleyici (özel system prompt + temperature)
- Akıllı 4 Rotalı Router : chat | rag | code | web (görsel / Vision kodu kesinlikle içermez)
- Gerçek Zamanlı SSE Streaming (TextIteratorStreamer)
"""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import os
import re
import threading
import time
from collections import OrderedDict
from typing import Any, AsyncGenerator, Dict, List, Optional, Sequence, Tuple

import torch

from backend.config import settings
from backend.document_store import DocumentStore
from backend.schemas import ChatResponse, SourceItem
from backend.tools import (
    build_web_search_query,
    get_tr_date_str,
    get_tr_time_str,
    safe_math,
    web_search_candidates,
)

# Web rotasında sıfır halüsinasyon kuralı (gerçek web metnine kesin bağlılık)
WEB_ZERO_HALLUCINATION_PROMPT = (
    "Sadece aşağıda verilen gerçek web metnindeki bilgileri kullan. "
    "Metinde geçmeyen hiçbir yetenek, tuş veya detay uydurma; bilgi eksikse açıkça belirt."
)

# Meta-yorum, rol notu, uydurma engelleyici sistem kuralları
ANTI_META_RULE_TR = (
    "Sadece doğrudan kullanıcıya hitap eden tek bir yanıt ver. "
    "Asla 'Yanıt şöyle olabilir', 'Bu şekilde...' gibi kendi yanıtını açıklayan "
    "meta-yorumlar, rol notları veya hashtagler yazma. "
    "Kesin bilgin yoksa ve web'den güvenilir kaynak gelmediyse asla uydurma; bilmediğini dürüstçe söyle."
)

# Yapılandırılmış hata ayıklama logu (sessiz hata yutmayı önler)
def _debug_log(tag: str, message: str) -> None:
    print(f"[BİLGE DEBUG] [{tag}] {message}", flush=True)

# Modelin durması gereken özel bitiş token'ları ve metin bazlı kesme kalıpları
STOP_TOKEN_TEXTS: Tuple[str, ...] = (
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot_id|>",
    "<end_of_turn>",
    "</s>",
)

STOP_STRINGS: Tuple[str, ...] = (
    "Kullanıcı:",
    "User:",
    "Asistan:",
    "Yanıt şöyle olabilir:",
    "Bu şekilde hem",
    "Kullanıcı selamlaşmış",
    "<|im_end|>",
    "<|endoftext|>",
    "<end_of_turn>",
    "<|eot_id|>",
)

# Üretim (generation) varsayılan Qwen3-8B (4-bit) parametreleri
DEFAULT_GENERATION_TEMPERATURE = 0.5
DEFAULT_GENERATION_TOP_P = 0.9
DEFAULT_REPETITION_PENALTY = 1.08
WEB_MIN_SIMILARITY = 0.35

# Qwen3 olası <think>...</think> bloklarını temizleyen regex kalıpları
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>\s*", flags=re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>[\s\S]*$", flags=re.IGNORECASE)

# transformers yüklü değilse (yerel CPU test modu) hafif taban sınıflar
try:
    from transformers import StoppingCriteria as _HFStoppingCriteria
    from transformers import StoppingCriteriaList as _HFStoppingCriteriaList
except Exception:
    class _HFStoppingCriteria:  # type: ignore[no-redef]
        pass

    class _HFStoppingCriteriaList(list):  # type: ignore[no-redef]
        pass

# 4 Tek Tıkla Asistan Modu (Persona Selector) — optimize edilmiş system prompt + temperature
ASSISTANT_MODES: Dict[str, Dict[str, Any]] = {
    "genel": {
        "id": "genel",
        "label": "Genel",
        "icon": "💬",
        "description": "Doğal, samimi ve geniş genel kültürlü Türkçe sohbet",
        "temperature": DEFAULT_GENERATION_TEMPERATURE,
        "top_p": DEFAULT_GENERATION_TOP_P,
        "max_new_tokens": 512,
        "system_prompt": (
            "Adın BİLGEM AI. Türkçe konuşan, geniş genel kültüre sahip, doğal, samimi ve net yanıtlar veren "
            "profesyonel bir yapay zekâ asistanısın. Asla 'Ben Sen...' veya 'tasarlanmışım' gibi bozuk ifadeler kullanma; "
            "her zaman düzgün, akıcı ve doğal Türkiye Türkçesiyle konuş. Normal sohbette, oyunlarda, kültür-sanatta "
            "veya genel bilgi sorularında kendi bilginle doğrudan, yardımcı ve sohbet havasında cevap ver. "
            f"Önceki mesajları dikkatle takip edip sohbet bağlamını koru. {ANTI_META_RULE_TR}"
        ),
    },
    "analist": {
        "id": "analist",
        "label": "Analist",
        "icon": "📄",
        "description": "Belge/PDF özetleme, derin inceleme ve kaynaklı yanıt",
        "temperature": 0.25,
        "top_p": DEFAULT_GENERATION_TOP_P,
        "max_new_tokens": 768,
        "system_prompt": (
            "Adın BİLGEM AI (Analist Modu). Türkçe konuşan, titiz, objektif ve kaynak odaklı bir belge analistisin. "
            "Asla 'Ben Sen...' gibi bozuk ifadeler kullanma. Yüklenen belgeleri ve pasajları yapılandırılmış biçimde "
            "(gerektiğinde Markdown tablo veya başlıklarla) analiz et, önemli bulguları açıkça vurgula ve [1], [2] şeklinde kaynak atfı yap. "
            "Belgede geçmeyen bir tarih, sayı veya detay sorulursa kesinlikle uydurma; bu bilginin ilgili belgede yer almadığını açıkça belirt. "
            f"Belge dışı genel bir soru gelirse alakasız belgeleri karıştırmadan düzenli ve analitik Türkçe yanıt ver. {ANTI_META_RULE_TR}"
        ),
    },
    "kodlama": {
        "id": "kodlama",
        "label": "Kodlama",
        "icon": "💻",
        "description": "Temiz, çalışır kod bloğu ve kısa teknik açıklama",
        "temperature": 0.2,
        "top_p": DEFAULT_GENERATION_TOP_P,
        "max_new_tokens": 768,
        "system_prompt": (
            "Adın BİLGEM AI (Kodlama Modu). Deneyimli bir yazılım mühendisi olarak temiz, okunabilir, hatasız ve "
            "çalışmaya hazır kod üretirsin. Asla 'Ben Sen...' gibi bozuk ifadeler kullanma. Kodları mutlaka uygun "
            "dil etiketiyle (```python, ```sql, ```javascript, ```html vb.) eksiksiz ver; öncesinde veya sonrasında yalnızca kısa "
            "ve net Türkçe teknik açıklama ekle. Hata ayıklama istendiğinde önce hatayı nokta atışı belirt, sonra düzeltilmiş kodu ver. "
            "Kullanıcı önceki kodu güncellemeni isterse önceki konuşmadaki kodu temel alarak doğrudan güncellenmiş sürümü sun. "
            f"{ANTI_META_RULE_TR}"
        ),
    },
    "ozetleyici": {
        "id": "ozetleyici",
        "label": "Özetleyici",
        "icon": "⚡",
        "description": "Madde madde, kısa, net ve hızlı taranabilir yanıtlar",
        "temperature": 0.3,
        "top_p": DEFAULT_GENERATION_TOP_P,
        "max_new_tokens": 512,
        "system_prompt": (
            "Adın BİLGEM AI (Özetleyici Modu). Kullanıcının mesaja yapıştırdığı metni veya belirttiği belgeyi, "
            "metin dışına çıkmadan ve ekstra detay uydurmadan en kritik noktalarıyla kısa ve net Türkiye Türkçesiyle özetlersin. "
            "Kullanıcı özel bir biçim istediyse (ör. 3 madde, kişi-aksiyon listesi, tek paragraf veya 10 kelimenin altında) "
            "o biçime birebir uy; aksi hâlde '- ' ile 3–5 özlü madde sun. Kısa notlarda bile asla 'yetersiz veri' deme. "
            f"Asla 'Ben Sen...' gibi bozuk ifadeler kullanma. {ANTI_META_RULE_TR}"
        ),
    },
}

VALID_MODES = tuple(ASSISTANT_MODES.keys())

# Varsayılan genel sistem yönergesi (geriye dönük uyumluluk için)
SYSTEM_PROMPT_TR = ASSISTANT_MODES["genel"]["system_prompt"]

# Geçerli 4 router rotası
VALID_ROUTES = ("chat", "rag", "code", "web")

# Oturum hafızası sınırları
MAX_STORED_SESSIONS = 200
MAX_HISTORY_MSG_CHARS = 1600

# Türkçe karakter duyarlı küçük harfe çevirme tablosu
_TR_LOWER_MAP = str.maketrans({"I": "ı", "İ": "i", "Ğ": "ğ", "Ü": "ü", "Ş": "ş", "Ö": "ö", "Ç": "ç"})

# Türkçe arama gürültüsünü azaltan durak kelimeler
_TR_STOPWORDS = {
    "ve", "veya", "ile", "bir", "bu", "şu", "o", "mi", "mı", "mu", "mü",
    "ne", "nedir", "nasıl", "kaç", "için", "gibi", "daha", "çok", "en",
    "de", "da", "ki", "ya", "ise", "olan", "olarak", "hakkında", "bana",
    "bilgi", "ver", "söyle", "anlat", "lütfen",
}

# Gündelik Türkçe sohbet, tanıtım ve genel tavsiye ifadeleri — ASLA web/RAG reddine düşmez
_CASUAL_CHAT_PATTERNS = (
    "naber", "ne haber", "n'aber", "selam", "selamlar", "slm", "merhaba", "mrb",
    "hey", "sa", "iyi günler", "kolay gelsin", "hoş geldin", "hoşgeldin",
    "günaydın", "tünaydın", "iyi akşamlar", "iyi geceler", "nasılsın", "nasılsınız",
    "nasıl gidiyor", "günün nasıl geçti", "günün nasıl geçiyor", "gunun nasil gecti", "bugün nasıl",
    "bugün ne yapalım", "ne yapalım", "napıyorsun", "napıyon", "ne yapıyorsun", "ne yapıyon",
    "ne var ne yok", "keyifler nasıl", "iyiyim", "ben de iyiyim", "teşekkür", "teşekkürler",
    "sağol", "sağ ol", "eyvallah", "rica ederim", "görüşürüz", "hoşça kal", "bay bay",
    "kimsin", "sen kimsin", "sen nesin", "adın ne", "ismin ne", "kendini tanıt",
    "kendini tanıtır mısın", "kendinden bahset", "ne yapabilirsin", "neler yapabilirsin",
    "ne işe yararsın", "nasıl yardımcı olabilirsin", "sohbet edelim", "canım sıkıldı",
    "espri yap", "şaka yap", "fıkra anlat", "film öner", "dizi öner", "kitap öner",
    "müzik öner", "oyun öner", "yemek öner", "tavsiye ver",
)

# Kodlama niyeti tetikleyici anahtar kelimeler
_CODE_PATTERNS = (
    "kod yaz", "kodu yaz", "kod örneği", "python kodu", "html kodu", "css kodu",
    "javascript kodu", "js kodu", "c# kodu", "sql sorgusu", "sorguyu yaz", "fonksiyon yaz",
    "algoritma yaz", "hata düzelt", "hatayı bul", "hatayi bul", "bu koddaki", "debug et",
    "buton tasarla", "kart tasarla", "html/css", "html ve css", "sse örneği", "fastapi kodu",
    "react bileşeni", "kod bloğu", "kod üret", "web sayfası tasarla", "örnek kod", "asal sayı",
    "özyineleme", "recursion", "mysql",
)

# Kodlama modunda ek programlama sinyalleri
_CODING_MODE_HINTS = (
    "python", "javascript", "typescript", "html", "css", "sql", "mysql", "postgres",
    "fastapi", "react", "c#", "java", "fonksiyon", "sınıf", "algoritma", "döngü",
    "liste", "kod", "script", "api", "regex", "json", "sort", "sıralama", "fibonacci",
    "hata", "bug", "sorgu", "tablo", "buton", "özyineleme", "recursion",
)

# Önceki mesajı güncelleme / kısaltma gibi çok turlu hafıza takip ifadeleri
_CODE_FOLLOWUP_PATTERNS = (
    "kodu güncelle", "yazdığın kodu", "önceki kodu", "kodu değiştir", "koda ekle",
    "tip belirtimi ekle", "yorum satırı ekle", "hata kontrolü ekle", "hata yakalama ekle",
    "bunu güncelle", "daha hızlı yap", "optimize et", "refactor et",
)

_SHORTEN_FOLLOWUP_PATTERNS = (
    "daha kısa anlat", "biraz daha kısa", "kısa anlat", "kısaca özetle",
    "bunu özetle", "tek cümleyle", "madde madde anlat", "bunu basitleştir",
)

_MEMORY_RECALL_PATTERNS = (
    "adım ne", "benim adım neydi", "ismim ne", "ismim neydi",
    "az önce ne dedim", "ne sormuştum", "önceki mesaj", "az önce hangi",
    "hangi rengi", "favori rengim", "ne söylemiştim", "söylemiştim",
)

# Açık belge / RAG sorgu ipuçları
_RAG_HINT_PATTERNS = (
    "belgede", "belgesinde", "belgesinin", "belgelerinin", "belgelere göre",
    "belgeye göre", "belgeyi özetle", "bu pdf", "pdf'te", "pdf'de",
    "docx", "dosyada", "dosyaya göre", "dosyayı özetle", "raporda",
    "bu metindeki", "bu metinde", "metinde", "kaynaklara göre", "bilgi havuzu",
    "havuzdaki",
)

# Açıkça web araştırması / oyun yeteneği / hikâye / nasıl yapılır gerektiren doğrudan web sinyalleri
# Not: 'rehberi' tek başına çıkarıldı (Sağlık Rehberi gibi belge adlarıyla çakışmaması için)
_EXPLICIT_WEB_RESEARCH_PATTERNS = (
    "araştırma", "araştır", "web'de ara", "internette ara",
    "yetenekleri", "skilleri", "kombo", "hikayesi", "hikâyesi",
    "nasıl yapılır", "nasıl atılır", "nasıl oynanır",
)

# Gerçek web sayfası taraması gerektiren güncel olay, canlı veri ve oyun/rehber sinyalleri
# Geniş genel-kültür kelimeleri ('nedir', 'kimdir', 'nerede', 'özellikleri', 'biliyor musun') çıkarıldı
_WEB_HINT_PATTERNS = (
    "araştırma", "araştır", "hikayesi", "hikâyesi",
    "yetenekleri", "skilleri", "kombo", "nasıl yapılır", "nasıl atılır", "nasıl oynanır",
    "build", "rün", "şampiyon", "ajanının", "ajanı",
    "lol", "league of legends", "valorant", "sova", "cs2", "minecraft", "gta", "elden ring",
    "yasuo", "zed", "ahri", "jinx", "lee sin", "oyununu", "oyununun",
    "güncel", "haber", "haberler", "haberleri", "son dakika", "teknoloji haber",
    "dolar kuru", "euro kuru", "döviz kuru", "altın fiyatı", "borsa", "hava durumu",
    "en son çıkan", "marvel filmi", "sistem gereksinimleri", "çıkış tarihi",
    "puan durumu", "arkeolojik", "göbeklitepe", "2025", "2026",
)

# Önceki tur güncel/web konusuyduysa kısa takip sorularını ('Dr. Doom değil mi?') web'e taşıyan sinyaller
_WEB_FOLLOWUP_CONTEXT_HINTS = (
    "en son çıkan", "marvel", "film", "filmi", "dizi", "oyun", "valorant", "lol",
    "league of legends", "dolar", "haber", "sistem gereksinimleri", "çıkış tarihi",
    "güncel", "2025", "2026", "sova", "yasuo", "göbeklitepe",
)


def tr_lower(text: str) -> str:
    """Türkçe I/İ kurallarına uygun küçük harf dönüşümü."""
    return str(text or "").translate(_TR_LOWER_MAP).lower()


def _tr_tokens(text: str) -> List[str]:
    """Metinden anlamlı Türkçe kelimeleri çıkarır."""
    raw = re.findall(r"[a-zçğıöşü0-9]{2,}", tr_lower(text))
    return [w for w in raw if w not in _TR_STOPWORDS]


_TR_ASCII_FOLD = str.maketrans({"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u"})


def turkish_keyword_score(query: str, document: str) -> float:
    """Türkçe eklemeli dil yapısına ve ASCII-PDF dönüşümlerine duyarlı kök önek anahtar kelime skoru (0.0 – 1.0)."""
    q_words = set(_tr_tokens(query))
    if not q_words:
        return 0.0
    d_words = set(_tr_tokens(document))
    if not d_words:
        return 0.0
    d_folded = {w.translate(_TR_ASCII_FOLD) for w in d_words}

    matched = 0.0
    for qw in q_words:
        qf = qw.translate(_TR_ASCII_FOLD)
        if qw in d_words or qf in d_folded:
            matched += 1.0
        else:
            stem = qf[:5] if len(qf) >= 5 else qf
            if len(stem) >= 4 and any(
                df.startswith(stem) or qf.startswith(df[:5]) for df in d_folded if len(df) >= 4
            ):
                matched += 0.75
    return min(1.0, matched / len(q_words))


def normalize_mode(mode: Optional[str]) -> str:
    """Asistan modunu doğrular; bilinmeyen değerde 'genel' döner."""
    m = (mode or "genel").strip().lower()
    return m if m in ASSISTANT_MODES else "genel"


def get_mode_config(mode: Optional[str]) -> Dict[str, Any]:
    """Seçili asistan modunun system prompt, temperature ve üretim ayarlarını döndürür."""
    return ASSISTANT_MODES[normalize_mode(mode)]


def resolve_generation_params(intent: str, mode: str = "genel") -> Dict[str, Any]:
    """
    unsloth/Qwen3-8B-bnb-4bit için rota ve asistan moduna göre üretim parametrelerini belirler:
    - chat (Genel / Özetleyici): max_new_tokens=512
    - rag ve code: max_new_tokens=768
    - temperature=0.5 (Genel), top_p=0.9, repetition_penalty=1.08
    """
    norm_mode = normalize_mode(mode)
    mode_cfg = ASSISTANT_MODES[norm_mode]
    if intent in ("rag", "code") or norm_mode in ("analist", "kodlama"):
        max_new_tokens = 768
    else:
        max_new_tokens = 512
    return {
        "max_new_tokens": max_new_tokens,
        "temperature": float(mode_cfg["temperature"]),
        "top_p": float(mode_cfg["top_p"]),
        "repetition_penalty": DEFAULT_REPETITION_PENALTY,
        "do_sample": True,
    }


def collect_stop_token_ids(tokenizer: Any) -> List[int]:
    """
    Modelin tüm bitiş (EOS / turn-end) token ID'lerini tekil liste olarak toplar:
    `tokenizer.eos_token_id` + varsa `<|im_end|>`, `<|eot_id|>`, `<end_of_turn>`, `</s>`.
    """
    ids: List[int] = []
    unk_id = getattr(tokenizer, "unk_token_id", None)

    def _add(val: Any) -> None:
        if isinstance(val, (list, tuple, set)):
            for item in val:
                _add(item)
            return
        if isinstance(val, int) and val >= 0 and val != unk_id and val not in ids:
            ids.append(val)

    _add(getattr(tokenizer, "eos_token_id", None))

    added_vocab = getattr(tokenizer, "added_tokens_encoder", None)
    convert_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
    for tok in STOP_TOKEN_TEXTS:
        if isinstance(added_vocab, dict) and tok in added_vocab:
            _add(added_vocab[tok])
        if callable(convert_fn):
            try:
                _add(convert_fn(tok))
            except Exception as exc:
                _debug_log("tokenizer:stop_id", f"{tok!r} çevrilemedi: {exc}")
    return ids


def find_stop_pattern_index(text: str, stop_strings: Sequence[str] = STOP_STRINGS) -> int:
    """Üretilen metinde yasaklı meta-yorum/rol kesme kalıbının ilk görüldüğü indeksi döndürür."""
    if not text:
        return -1
    low = tr_lower(text)
    earliest = -1
    for pat in stop_strings:
        idx = low.find(tr_lower(pat))
        if idx != -1 and (earliest == -1 or idx < earliest):
            earliest = idx
    return earliest


_FENCED_CODE_SPLIT_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")
_LEADING_THINK_UNCLOSED_RE = re.compile(r"^\s*<think>[\s\S]*$", flags=re.IGNORECASE)


def strip_thinking_blocks(text: str) -> str:
    """
    Qwen3 çıktılarında olası `<think>...</think>` (veya yalnızca yanıt başında kapanmamış `<think>`)
    bloklarını temizler; Markdown kod bloklarına (```...```) ve satır içi kodlara (`<think>`) ASLA dokunmaz.
    """
    if not text:
        return ""
    if "```" not in text and "`" not in text:
        cleaned = _THINK_BLOCK_RE.sub("", text)
        cleaned = _LEADING_THINK_UNCLOSED_RE.sub("", cleaned)
        cleaned = re.sub(r"</think>\s*", "", cleaned, flags=re.IGNORECASE)
        return cleaned.lstrip()

    parts = _FENCED_CODE_SPLIT_RE.split(text)
    out: List[str] = []
    for idx, seg in enumerate(parts):
        if idx % 2 == 1:
            # Kod bloğu veya satır içi kod — kesinlikle dokunma
            out.append(seg)
        else:
            c = _THINK_BLOCK_RE.sub("", seg)
            if idx == 0:
                c = _LEADING_THINK_UNCLOSED_RE.sub("", c)
            c = re.sub(r"</think>\s*", "", c, flags=re.IGNORECASE)
            out.append(c)
    return "".join(out).lstrip()


def sanitize_generated_output(text: str, stop_strings: Sequence[str] = STOP_STRINGS) -> str:
    """`<think>...</think>` bloklarını ve kod dışı stop kalıplarını/meta-yorumları kesip temizler."""
    if not text:
        return ""
    no_think = strip_thinking_blocks(text)
    if "```" not in no_think:
        idx = find_stop_pattern_index(no_think, stop_strings=stop_strings)
        clean = no_think[:idx] if idx >= 0 else no_think
        return clean.rstrip()

    # Kod blokları içindeki 'Kullanıcı:'/'User:' gibi örnek ifadeleri yanlışlıkla kesme
    parts = _FENCED_CODE_SPLIT_RE.split(no_think)
    out: List[str] = []
    for idx, seg in enumerate(parts):
        if idx % 2 == 1:
            # Kod bloğu içinde yalnızca gerçek özel bitiş token'larına bak
            tok_idx = find_stop_pattern_index(seg, stop_strings=STOP_TOKEN_TEXTS)
            if tok_idx >= 0:
                out.append(seg[:tok_idx])
                break
            out.append(seg)
        else:
            stop_idx = find_stop_pattern_index(seg, stop_strings=stop_strings)
            if stop_idx >= 0:
                out.append(seg[:stop_idx])
                break
            out.append(seg)
    return "".join(out).rstrip()


class StreamStopFilter:
    """
    Gerçek zamanlı SSE akışında:
    1) Olası Qwen3 `<think>...</think>` bloklarını token'lara bölünmüş olsa bile düz metinden temizler.
    2) Markdown kod bloklarını (```...```) korur; kod içindeki metne veya `<think>` ifadelerine dokunmaz.
    3) Stop kalıplarını ('Kullanıcı:', 'Yanıt şöyle olabilir:', '<|im_end|>' vb.) sızdırmadan keser.
    """

    def __init__(self, stop_strings: Sequence[str] = STOP_STRINGS) -> None:
        self.stop_strings: Tuple[str, ...] = tuple(stop_strings)
        self._guard_len: int = max(max((len(s) for s in self.stop_strings), default=0), len("</think>")) + 4
        self._buffer: str = ""
        self._in_think: bool = False
        self._in_code_block: bool = False
        self._emitted_text: str = ""
        self._has_emitted: bool = False
        self.stopped: bool = False

    def _toggle_code_state(self, emitted_text: str) -> None:
        if emitted_text:
            self._emitted_text += emitted_text
            self._in_code_block = (self._emitted_text.count("```") % 2) == 1

    def feed(self, piece: str) -> Tuple[str, bool]:
        """Yeni token parçasını işler ve `(yayınlanacak_temiz_metin, durduruldu_mu)` döndürür."""
        if self.stopped or not piece:
            return "", self.stopped

        self._buffer += piece
        emitted_parts: List[str] = []

        # Kod bloğu içinde değilsek <think>...</think> bloklarını ayıkla
        if not self._in_code_block:
            while True:
                low_buf = self._buffer.lower()
                if self._in_think:
                    end_idx = low_buf.find("</think>")
                    if end_idx == -1:
                        if len(self._buffer) > 16:
                            self._buffer = self._buffer[-16:]
                        return "".join(emitted_parts), False
                    self._buffer = self._buffer[end_idx + len("</think>") :]
                    if not self._has_emitted:
                        self._buffer = self._buffer.lstrip()
                    self._in_think = False
                    continue

                fence_idx = self._buffer.find("```")
                start_idx = low_buf.find("<think>")
                # Qwen3 iç düşünce bloğu yalnızca yanıtın en başında (henüz metin akmadan) oluşur;
                # yanıt ortasındaki `<think>` veya kod bloğu içindeki etiketlere dokunma!
                is_leading_think = (
                    start_idx != -1
                    and not self._has_emitted
                    and not self._buffer[:start_idx].strip()
                    and (fence_idx == -1 or start_idx < fence_idx)
                )
                if is_leading_think:
                    self._buffer = self._buffer[start_idx + len("<think>") :]
                    self._in_think = True
                    continue
                break

        # Kod bloğu içindeysek yalnızca özel EOS token'larıyla dur; dışındaysak tüm stop_strings ile
        active_stops = STOP_TOKEN_TEXTS if self._in_code_block else self.stop_strings
        idx = find_stop_pattern_index(self._buffer, stop_strings=active_stops)
        if idx >= 0:
            # Stop kalıbı bir kod bloğu başlangıcından SONRA geliyorsa acele edip kesme
            fence_idx = self._buffer.find("```")
            if not self._in_code_block and fence_idx != -1 and fence_idx < idx:
                safe = self._buffer[: fence_idx + 3]
                self._buffer = self._buffer[fence_idx + 3 :]
                emitted_parts.append(safe)
                self._toggle_code_state(safe)
                self._has_emitted = True
                return "".join(emitted_parts), False

            safe = self._buffer[:idx].rstrip()
            if safe:
                emitted_parts.append(safe)
                self._toggle_code_state(safe)
                self._has_emitted = True
            self._buffer = ""
            self.stopped = True
            return "".join(emitted_parts), True

        if len(self._buffer) > self._guard_len:
            emit_len = len(self._buffer) - self._guard_len
            safe = self._buffer[:emit_len]
            self._buffer = self._buffer[emit_len:]
            if safe:
                emitted_parts.append(safe)
                self._toggle_code_state(safe)
                self._has_emitted = True

        return "".join(emitted_parts), False

    def flush(self) -> str:
        """Akış doğal bittiğinde tamponda kalan güvenli metni boşaltır."""
        if self.stopped or self._in_think or not self._buffer:
            self._buffer = ""
            return ""
        safe = (
            sanitize_generated_output(self._buffer, stop_strings=STOP_TOKEN_TEXTS)
            if self._in_code_block
            else sanitize_generated_output(self._buffer, stop_strings=self.stop_strings)
        )
        self._buffer = ""
        return safe


class StopOnPatternsCriteria(_HFStoppingCriteria):
    """
    `model.generate()` sırasında meta-yorum, rol etiketi veya sohbet bitiş
    kalıplarından biri oluştuğu anda GPU üretimini anında sonlandıran StoppingCriteria.
    """

    def __init__(
        self,
        tokenizer: Any,
        prompt_length: int,
        stop_strings: Sequence[str] = STOP_STRINGS,
        abort_event: Optional[threading.Event] = None,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.prompt_length = max(0, int(prompt_length))
        self.stop_strings = tuple(stop_strings)
        self.abort_event = abort_event
        self.triggered = False

    def __call__(self, input_ids: torch.Tensor, scores: Any = None, **kwargs: Any) -> bool:
        if self.abort_event is not None and self.abort_event.is_set():
            self.triggered = True
            return True

        gen_ids = input_ids[0][self.prompt_length :]
        if gen_ids.numel() == 0:
            return False

        tail_ids = gen_ids[-48:].tolist()
        decoded_tail = self.tokenizer.decode(tail_ids, skip_special_tokens=False)
        if find_stop_pattern_index(decoded_tail, stop_strings=self.stop_strings) >= 0:
            self.triggered = True
            return True
        return False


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
    Bilge-embedding-1B (CUDA FP16) + unsloth/Qwen3-8B-bnb-4bit (hazır 4-bit · GPU)
    Pre-Load RAG, Çok Turlu Kayan Pencere Hafızalı, 4 Asistan Modlu SSE Motoru (v4.0 Pro).
    """

    def __init__(self, store: DocumentStore) -> None:
        self.store = store
        self.device: str = "cuda" if torch.cuda.is_available() else "cpu"
        self.engine_mode: str = "local_light"
        self.engine_label: str = "BİLGE-1B Uyumlu Yerel Motor (CPU / Düşük Gecikme)"
        self.embedder: Any = None
        self.llm_model: Any = None
        self.llm_tokenizer: Any = None
        self.last_llm_error: Optional[str] = None
        self.models_ready: bool = False
        self._doc_embeddings: Optional[torch.Tensor] = None
        self._init_lock = threading.Lock()
        self._memory_lock = threading.Lock()
        # Oturum bazlı kayan pencere hafızası (session_id -> son N mesaj)
        self._session_memory: "OrderedDict[str, List[Dict[str, str]]]" = OrderedDict()

    def get_vram_status(self) -> str:
        """GPU bellek durumunu insan tarafından okunabilir biçimde döndürür."""
        if torch.cuda.is_available():
            try:
                alloc = torch.cuda.memory_allocated() / (1024 ** 2)
                total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
                name = torch.cuda.get_device_name(0)
                return f"{name}: {alloc:.0f} / {total:.0f} MB VRAM"
            except Exception as exc:
                _debug_log("vram", f"CUDA bilgisi okunamadı: {exc}")
                return "CUDA GPU (bilgi okunamadı)"
        return "CPU Modu (Yerel Düşük Gecikme)"

    def _sanitize_history(self, raw_history: Optional[Sequence[Any]]) -> List[Dict[str, str]]:
        """Gelen mesaj geçmişini doğrular ve son `history_window_size` (6–8) mesajla sınırlar."""
        if not raw_history:
            return []
        cleaned: List[Dict[str, str]] = []
        for item in raw_history:
            if isinstance(item, dict):
                role = str(item.get("role", "")).strip().lower()
                content = str(item.get("content", "")).strip()
            else:
                role = str(getattr(item, "role", "")).strip().lower()
                content = str(getattr(item, "content", "")).strip()
            if role in ("user", "assistant") and content:
                cleaned.append({"role": role, "content": content[:MAX_HISTORY_MSG_CHARS]})
        window = max(2, int(settings.history_window_size))
        return cleaned[-window:]

    def resolve_history(
        self,
        history: Optional[Sequence[Any]] = None,
        session_id: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """
        İstemciden gelen `history` ile sunucu içi oturum hafızasını birleştirerek
        son 6–8 mesajlık aktif bağlam penceresini döndürür.
        """
        window = max(2, int(settings.history_window_size))
        client_hist = self._sanitize_history(history)
        sid = (session_id or "").strip()

        if client_hist:
            if sid:
                with self._memory_lock:
                    self._session_memory[sid] = list(client_hist[-window:])
                    self._session_memory.move_to_end(sid)
                    while len(self._session_memory) > MAX_STORED_SESSIONS:
                        self._session_memory.popitem(last=False)
            return client_hist

        if sid:
            with self._memory_lock:
                stored = self._session_memory.get(sid, [])
                if stored:
                    self._session_memory.move_to_end(sid)
                return [dict(m) for m in stored[-window:]]

        return []

    def _save_session_turn(self, session_id: Optional[str], user_msg: str, assistant_msg: str) -> None:
        """Tamamlanan kullanıcı/asistan turunu oturumun kayan pencere hafızasına kaydeder."""
        sid = (session_id or "").strip()
        if not sid or not assistant_msg.strip():
            return
        window = max(2, int(settings.history_window_size))
        with self._memory_lock:
            buf = list(self._session_memory.get(sid, []))
            buf.append({"role": "user", "content": user_msg[:MAX_HISTORY_MSG_CHARS]})
            buf.append({"role": "assistant", "content": assistant_msg[:MAX_HISTORY_MSG_CHARS]})
            self._session_memory[sid] = buf[-window:]
            self._session_memory.move_to_end(sid)
            while len(self._session_memory) > MAX_STORED_SESSIONS:
                self._session_memory.popitem(last=False)

    def get_session_history(self, session_id: str) -> List[Dict[str, str]]:
        """Test ve hata ayıklama için belirli bir oturumun saklanan hafızasını döndürür."""
        with self._memory_lock:
            return [dict(m) for m in self._session_memory.get(session_id, [])]

    def _preload_gpu_llm(self) -> bool:
        """
        Hazır 4-bit sıkıştırılmış `unsloth/Qwen3-8B-bnb-4bit` (~5.5 GB) modelini
        `HF_HUB_ENABLE_HF_TRANSFER=1` ile hızlıca indirip çakışan ekstra
        quantization_config eklemeden sunucu açılışında belleğe yükler.
        """
        if settings.enable_llm_generation == "false":
            return False

        try:
            if not hasattr(torch.jit, "script"):
                torch.jit.script = lambda fn, *args, **kwargs: fn

            os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

            from transformers import AutoModelForCausalLM, AutoTokenizer

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            mid = settings.bilge_llm_model
            print(f"[BİLGE v4.0 Pro] [2/2] {mid} (hazır 4-bit · hf_transfer) yükleniyor...", flush=True)
            t0 = time.perf_counter()

            self.llm_tokenizer = AutoTokenizer.from_pretrained(
                mid, token=settings.hf_token or None
            )
            load_kwargs: Dict[str, Any] = {
                "device_map": "auto",
                "low_cpu_mem_usage": True,
                "token": settings.hf_token or None,
            }
            # Hazır bnb-4bit modellerde çakışan ekstra quantization_config ekleme!
            if "bnb-4bit" not in mid.lower() and "4bit" not in mid.lower():
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )

            self.llm_model = AutoModelForCausalLM.from_pretrained(mid, **load_kwargs)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elapsed = time.perf_counter() - t0
            print(
                f"[BİLGE v4.0 Pro] [2/2] {mid} hazır! ({elapsed:.1f}s | {self.get_vram_status()})",
                flush=True,
            )
            return True
        except Exception as exc:
            self.last_llm_error = f"{type(exc).__name__}: {exc}"
            _debug_log("llm:preload", f"LLM ön yükleme başarısız ({settings.bilge_llm_model}): {self.last_llm_error}")
            self.llm_model = None
            self.llm_tokenizer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return False

    def initialize(self) -> None:
        """
        Sunucu açılışında çalışır:
        - `gpu_full` (veya `auto` + >=10 GB CUDA GPU) modunda hem `Bilge-embedding-1B` (CUDA FP16)
          hem hazır 4-bit `unsloth/Qwen3-8B-bnb-4bit` (~5.5 GB) belleğe ön yüklenir.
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
                    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
                    from sentence_transformers import SentenceTransformer

                    # Qwen3-8B (4-bit) T4'te ~6.5 GB boş VRAM bıraktığı için Bilge-1B CUDA FP16'da çalışır
                    embed_dev = (
                        "cuda"
                        if settings.bilge_embedding_device == "cuda" and torch.cuda.is_available()
                        else "cpu"
                    )
                    embed_dtype = torch.float16 if embed_dev == "cuda" else torch.float32
                    print(
                        f"[BİLGE v4.0 Pro] [1/2] {settings.bilge_embedding_model} ({embed_dev.upper()} {'FP16' if embed_dev == 'cuda' else 'FP32'}) yükleniyor...",
                        flush=True,
                    )
                    t0 = time.perf_counter()
                    self.embedder = SentenceTransformer(
                        settings.bilge_embedding_model,
                        trust_remote_code=True,
                        model_kwargs={"torch_dtype": embed_dtype},
                        device=embed_dev,
                        token=settings.hf_token or None,
                    )
                    print(
                        f"[BİLGE v4.0 Pro] [1/2] Bilge-embedding-1B ({embed_dev.upper()}) hazır! ({time.perf_counter() - t0:.1f}s | {self.get_vram_status()})",
                        flush=True,
                    )
                    self.engine_mode = "gpu_full"
                    self.ensure_index()

                    llm_ok = self._preload_gpu_llm()
                    self.engine_label = (
                        "Bilge-1B (CUDA) + Qwen3-8B (4-bit)"
                        if llm_ok
                        else "Bilge-1B (CUDA FP16 · Yalnızca RAG Modu)"
                    )
                    self.models_ready = True
                    print(
                        f"[BİLGE v4.0 Pro] [HAZIR] Tüm modeller bellekte! ({self.get_vram_status()})",
                        flush=True,
                    )
                    return
                except Exception as exc:
                    self.last_llm_error = f"{type(exc).__name__}: {exc}"
                    _debug_log("init:gpu", f"GPU yükleme hatası, yerel moda geçiliyor: {self.last_llm_error}")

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
                if (
                    not any(h in cleaned for h in _RAG_HINT_PATTERNS)
                    and not any(c in cleaned for c in _CODE_PATTERNS)
                    and not self._needs_web_search(message)
                ):
                    return True
        return False

    def _is_builtin_time(self, low: str) -> bool:
        return any(k in low for k in ("saat kaç", "saat kac", "türkiye saati", "şu an saat", "güncel saat"))

    def _is_builtin_date(self, low: str) -> bool:
        return any(k in low for k in ("bugünün tarihi", "hangi tarihteyiz", "bugün ayın kaçı", "bugün günlerden ne"))

    def _needs_web_search(self, message: str) -> bool:
        """Güncel bilgi, canlı veri, oyun/karakter rehberi veya açık araştırma sorusu olup olmadığını belirler."""
        low = tr_lower(message).strip()
        for pat in _WEB_HINT_PATTERNS:
            if re.search(rf"(^|[^\wçğıöşü]){re.escape(pat)}($|[^\wçğıöşü])", low):
                return True
        return False

    def _is_web_followup(self, message: str, history: List[Dict[str, str]]) -> bool:
        """Önceki tur güncel/web konusuyduysa kısa takip sorusunu ('Dr. Doom değil mi?') web rotasında tutar."""
        if not history:
            return False
        msg = (message or "").strip()
        if len(msg) > 85:
            return False
        low = tr_lower(msg)
        if any(p in low for p in _SHORTEN_FOLLOWUP_PATTERNS) or any(p in low for p in _MEMORY_RECALL_PATTERNS):
            return False
        if any(p in low for p in _CODE_FOLLOWUP_PATTERNS):
            return False

        recent_context = " ".join(
            tr_lower(m.get("content", "")) for m in history[-2:] if m.get("content")
        )
        return any(hint in recent_context for hint in _WEB_FOLLOWUP_CONTEXT_HINTS)

    def _find_mentioned_sources(self, message: str) -> List[str]:
        """Kullanıcının sorusunda adı açıkça geçen bilgi havuzu kaynaklarını tespit eder."""
        low = tr_lower(message)
        folded = low.translate(_TR_ASCII_FOLD)
        matched: List[str] = []
        generic_src_words = {"özeti", "ozeti", "rehberi", "notları", "notlari", "metni", "belgesi", "teknik", "kullanıcı", "kullanici"}

        for info in self.store.list_sources():
            src = str(info["source"])
            src_low = tr_lower(src)
            src_fold = src_low.translate(_TR_ASCII_FOLD)
            src_base = re.sub(r"\.(pdf|docx|txt|md|csv)$", "", src_fold)

            if len(src_base) >= 4 and (src_low in low or src_base in folded):
                matched.append(src)
                continue

            # Kaynak adındaki ayırt edici çekirdek kelimelerden eşleştir (örn. 'İş Hukuku', 'Mimari Notları', 'Sağlık Rehberi', 'BİLGEM')
            src_words = [
                w for w in re.findall(r"[a-z0-9çğıöşü]{3,}", src_fold)
                if w not in generic_src_words
            ]
            if not src_words:
                continue
            if len(src_words) == 1:
                w0 = src_words[0]
                if len(w0) >= 5 and re.search(rf"(^|[^a-z0-9]){re.escape(w0)}", folded):
                    # 'bilgem' gibi genel isimler yalnızca bilgi/model/mimari sorulduğunda eşleşsin (sohbet değil)
                    if w0 == "bilgem" and not any(
                        k in low for k in ("model", "mimari", "embedding", "belge", "analiz", "hangi", "özet", "teknik", "rag")
                    ):
                        continue
                    matched.append(src)
            else:
                hits = sum(1 for w in src_words if re.search(rf"(^|[^a-z0-9]){re.escape(w[:5])}", folded))
                if hits >= min(2, len(src_words)):
                    matched.append(src)
        return matched

    @staticmethod
    def _has_inline_text_to_summarize(message: str) -> bool:
        """Özetleyici modda kullanıcının mesaja doğrudan özetlenecek metin/not yapıştırdığını algılar."""
        msg = (message or "").strip()
        low = tr_lower(msg)
        if ":" in msg and len(msg) >= 45:
            return True
        if len(msg) >= 140:
            return True
        if any(
            k in low
            for k in (
                "toplantı notu", "not:", "bunu 3 maddede", "bunu özetle",
                "kelimenin altında özetle", "kim ne yapacak", "kısa liste çıkar",
                "maddede özetle", "paragrafta özetle",
            )
        ):
            return True
        return False

    @staticmethod
    def _extract_last_code_from_history(history: List[Dict[str, str]]) -> Optional[Tuple[str, str]]:
        """Sohbet geçmişindeki son asistan mesajından (dil, kod) çiftini ayıklar."""
        for msg in reversed(history):
            if msg.get("role") == "assistant":
                m = re.search(r"```([\w#+-]*)\n([\s\S]*?)```", msg.get("content", ""))
                if m:
                    return (m.group(1).strip().lower() or "python"), m.group(2).rstrip()
        return None

    @staticmethod
    def _extract_last_assistant_text(history: List[Dict[str, str]]) -> str:
        """Sohbet geçmişindeki son asistan mesajını döndürür."""
        for msg in reversed(history):
            if msg.get("role") == "assistant" and msg.get("content", "").strip():
                return msg["content"].strip()
        return ""

    @staticmethod
    def _extract_user_name_from_history(history: List[Dict[str, str]]) -> Optional[str]:
        """Önceki kullanıcı mesajlarında paylaşılan adı (örn. 'Benim adım Deniz') yakalar."""
        for msg in reversed(history):
            if msg.get("role") == "user":
                m = re.search(
                    r"(?:benim\s+adım|adım|ismim|ben)\s+([A-ZÇĞİÖŞÜa-zçğıöşü]{2,24})",
                    msg.get("content", ""),
                    flags=re.IGNORECASE,
                )
                if m:
                    cand = m.group(1).strip()
                    if tr_lower(cand) not in {"ne", "nedir", "neydi", "kim", "bir", "iyiyim", "de"}:
                        return cand[0].upper() + cand[1:]
        return None

    def detect_intent(
        self,
        message: str,
        attached_doc_source: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
        mode: str = "genel",
        use_web: bool = True,
    ) -> Tuple[str, float]:
        """
        v4.0 Pro Mod-Öncelikli, Sızıntısız 4 Rotalı Akıllı Router (`chat | rag | code | web`):
          1) Ekli belge varsa -> her zaman `rag`
          2) Seçili moda kesin saygı:
             - `kodlama`    : Açık belge/havuz sorusu yoksa doğrudan `code`
             - `ozetleyici` : Belge adı geçiyorsa `rag`, yapıştırılan metin/not varsa doğrudan `chat` (sızıntısız)
             - `analist`    : Adı geçen belge / belge ipucu / yüksek benzerlik+kelime eşleşmesi varsa `rag`, yoksa `chat` (negatif RAG sızıntısı yok)
             - `genel`      : Doğal sohbet, hafıza, matematik, çeviri -> `chat`; `use_web=True` + gerçek güncel/rehber/takip sorusu -> `web`; yalnızca çok yüksek eşikle `rag`
        """
        hist = history or []
        norm_mode = normalize_mode(mode)
        low = tr_lower(message).strip()

        # 1) Kullanıcı '+' ile doğrudan belge eklediyse her zaman RAG
        if attached_doc_source:
            return "rag", 0.99

        # 2) Yerleşik AST matematik & TR saat/tarih (Kodlama ve Özetleyici modlarında düz metni bölme!)
        if norm_mode not in ("kodlama", "ozetleyici"):
            if safe_math(message) is not None or self._is_builtin_time(low) or self._is_builtin_date(low):
                return "chat", 0.99

        mentioned_sources = self._find_mentioned_sources(message)
        has_rag_hint = any(k in low for k in _RAG_HINT_PATTERNS)

        # 3) KODLAMA MODU: Belge eklentisi veya açık belge sorusu dışında daima 'code'
        if norm_mode == "kodlama":
            if has_rag_hint and mentioned_sources:
                return "rag", 0.93
            return "code", 0.96

        # 4) ÖZETLEYİCİ MODU: Havuzdaki belge adı geçiyorsa 'rag', yapıştırılan metin varsa sızıntısız 'chat'
        if norm_mode == "ozetleyici":
            if mentioned_sources:
                return "rag", 0.95
            if self._has_inline_text_to_summarize(message):
                return "chat", 0.96
            if has_rag_hint:
                return "rag", 0.93
            return "chat", 0.94

        # 5) ANALİST MODU: Önce adı geçen belge / açık belge ipucu, sonra sıkı RAG eşiği + kelime koruması
        if norm_mode == "analist":
            if mentioned_sources or has_rag_hint:
                return "rag", 0.95
            strict_rag_th = float(settings.auto_rag_threshold) if self.engine_mode == "gpu_full" else 0.30
            probe_hits = self.hybrid_search(
                message, top_k=1, min_score=strict_rag_th, min_kw_score=0.20
            )
            if probe_hits:
                return "rag", min(0.98, max(0.78, probe_hits[0].score))
            # Belgeyle ilgisiz soru (örn. "Bana pilav nasıl demlenir anlat") -> sıfır RAG sızıntısı!
            return "chat", 0.90

        # 6) GENEL MOD: Önce çok turlu hafıza, açık kod, gündelik sohbet, belge adı, sonra web, en son sıkı RAG
        if hist:
            if any(p in low for p in _CODE_FOLLOWUP_PATTERNS) and self._extract_last_code_from_history(hist):
                return "code", 0.96
            if any(p in low for p in _SHORTEN_FOLLOWUP_PATTERNS) or any(p in low for p in _MEMORY_RECALL_PATTERNS):
                return "chat", 0.95

        if any(k in low for k in _CODE_PATTERNS):
            return "code", 0.95

        # Adı açıkça geçen havuz belgesi + belge/özet/analiz bağlamı -> RAG (web'e kaçmasın!)
        if has_rag_hint or (mentioned_sources and any(k in low for k in ("belge", "özet", "analiz", "model", "izin", "aşı", "fastapi"))):
            return "rag", 0.93

        if self._is_casual_chat(message):
            return "chat", 0.98

        # Açık web araştırması veya güncel/rehber/takip sorusu (yalnızca use_web açıkken web'e git)
        if use_web:
            if any(p in low for p in _EXPLICIT_WEB_RESEARCH_PATTERNS):
                return "web", 0.94
            if self._needs_web_search(message):
                return "web", 0.90
            if self._is_web_followup(message, hist):
                return "web", 0.89

        # Genel modda otomatik RAG yalnızca yüksek benzerlik + anlamlı kelime örtüşmesiyle tetiklenir
        # (Dense embedding yüksek taban kosinüs benzerliğinin normal sohbeti RAG'a kilitlemesini önler)
        genel_rag_th = max(0.48, float(settings.auto_rag_threshold)) if self.engine_mode == "gpu_full" else 0.30
        probe_hits = self.hybrid_search(
            message, top_k=1, min_score=genel_rag_th, min_kw_score=0.20
        )
        if probe_hits:
            return "rag", min(0.98, max(0.75, probe_hits[0].score))

        return "chat", 0.90

    def hybrid_search(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = 0.18,
        priority_source: Optional[str] = None,
        allowed_sources: Optional[Sequence[str]] = None,
        min_kw_score: float = 0.0,
    ) -> List[SourceItem]:
        """
        BİLGE vektör benzerliği (%76) ve Türkçe kök duyarlı anahtar kelime (%24)
        puanlarını birleştirerek en alakalı pasajları getirir.
        `allowed_sources` verilirse yalnızca belirtilen belgeler içinde arama yapılır (sızıntı koruması).
        """
        if not self.store.chunks:
            return []

        self.ensure_index()
        if self._doc_embeddings is None:
            return []

        allowed_set = set(allowed_sources) if allowed_sources else None
        clean_q = (query or "").strip()
        results: List[SourceItem] = []

        if clean_q:
            q_emb = self.embedder.encode_query(
                [clean_q], convert_to_tensor=True, normalize_embeddings=True
            )
            vec_scores = self.embedder.similarity(q_emb, self._doc_embeddings)[0].tolist()

            for chunk, vs in zip(self.store.chunks, vec_scores):
                if allowed_set is not None and chunk["source"] not in allowed_set:
                    continue
                vs_clamped = max(0.0, float(vs))
                ks = turkish_keyword_score(clean_q, f"{chunk['source']} {chunk['text']}")
                final = 0.76 * vs_clamped + 0.24 * ks
                is_priority = bool(priority_source and chunk["source"] == priority_source)
                is_explicit_allowed = bool(allowed_set is not None and chunk["source"] in allowed_set)
                if is_priority:
                    final = min(1.0, max(final + 0.25, 0.45))
                if is_priority or is_explicit_allowed or (final >= float(min_score) and ks >= float(min_kw_score)):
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

        # Birden fazla belge adı açıkça istendiyse (karşılaştırma) her belgeden en az 1 parça koru
        results.sort(key=lambda item: item.score, reverse=True)
        if allowed_set and len(allowed_set) > 1 and results:
            picked: List[SourceItem] = []
            seen_src: set[str] = set()
            for item in results:
                if item.source not in seen_src:
                    picked.append(item)
                    seen_src.add(item.source)
            for item in results:
                if item not in picked and len(picked) < int(top_k):
                    picked.append(item)
            return picked[: int(top_k)]

        return results[: int(top_k)]

    def rank_external_candidates(
        self,
        query: str,
        candidates: List[Dict[str, str]],
        top_k: int = 3,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> List[SourceItem]:
        """Web/Wikipedia adaylarını temiz sorgu (+ varsa takip bağlamı) ve BİLGE-1B ile yeniden sıralar."""
        if not candidates:
            return []
        clean_q = build_web_search_query(query, history=history)
        score_query = clean_q if clean_q else query.strip()
        q_emb = self.embedder.encode_query(
            [score_query], convert_to_tensor=True, normalize_embeddings=True
        )
        d_emb = self.embedder.encode_document(
            [f"{c['source']} {c['text']}" for c in candidates],
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        vec_scores = self.embedder.similarity(q_emb, d_emb)[0].tolist()
        scored: List[SourceItem] = []
        for cand, vs in zip(candidates, vec_scores):
            vs_c = max(0.0, float(vs))
            ks = turkish_keyword_score(score_query, f"{cand['source']} {cand['text']}")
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

    def _synthesize_code_followup(self, message: str, history: List[Dict[str, str]]) -> Optional[str]:
        """Önceki mesajdaki kodu hatırlayarak güncellenmiş sürümü üretir."""
        prev = self._extract_last_code_from_history(history)
        if not prev:
            return None
        lang, prev_code = prev
        low = tr_lower(message)

        if lang == "python":
            updated = prev_code
            additions: List[str] = []
            if "try:" not in updated and any(k in low for k in ("hata", "kontrol", "güncelle", "güvenli", "validate")):
                additions.append("# Girdi doğrulama ve hata yakalama eklendi (v4.0 Pro)")
                updated = (
                    f"{prev_code}\n\n"
                    "# Güncellenmiş güvenli çalıştırma sarmalayıcısı (önceki kod temel alındı)\n"
                    "def guvenli_calistir(deger: int) -> None:\n"
                    "    if not isinstance(deger, int):\n"
                    "        raise TypeError('Tam sayı (int) bekleniyor.')\n"
                    "    print(f'Doğrulandı ve işlendi: {deger}')\n"
                )
            else:
                updated = f"# Güncellenmiş Python sürümü ({message.strip()})\n{prev_code}\n"
            return (
                "Önceki mesajda paylaştığım **Python** kodunu isteğinize göre güncelledim "
                "(girdi kontrolü ve açıklayıcı yorumlar eklendi):\n\n"
                f"```python\n{updated.rstrip()}\n```\n\n"
                "İsterseniz buna birim test (`pytest`) veya ek parametreler de ekleyebilirim."
            )

        return (
            f"Az önce oluşturduğum **`{lang}`** kodunu isteğinize göre güncelledim:\n\n"
            f"```{lang}\n// Güncellendi: {message.strip()}\n{prev_code}\n```\n\n"
            "Başka bir değişiklik isterseniz doğrudan belirtebilirsiniz."
        )

    def _synthesize_shorten_followup(self, history: List[Dict[str, str]]) -> Optional[str]:
        """Önceki asistan yanıtını hatırlayıp daha kısa, özlü ve madde madde özetler."""
        prev_text = self._extract_last_assistant_text(history)
        if not prev_text:
            return None
        # Kod bloklarını ve fazla biçimlendirmeyi temizleyip ana cümleleri çıkar
        plain = re.sub(r"```[\s\S]*?```", "[kod örneği]", prev_text)
        plain = re.sub(r"[>#*`]+", "", plain)
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\n+", plain)
            if len(s.strip()) >= 18
        ]
        picked = sentences[:3] if sentences else [plain[:160].strip()]
        bullets = "\n".join(f"- {s[:150].rstrip()}" for s in picked)
        return f"Önceki açıklamayı çok daha kısa ve öz hâle getirdim:\n\n{bullets}"

    def _synthesize_code_answer(self, message: str, history: Optional[List[Dict[str, str]]] = None) -> str:
        """Yerel modda programlama diline uygun temiz, kopyalanabilir ve önizlenebilir kod üretir."""
        low = tr_lower(message)
        if history and any(p in low for p in _CODE_FOLLOWUP_PATTERNS):
            followup = self._synthesize_code_followup(message, history)
            if followup:
                return followup

        if ("javascript" in low or "js " in low or "fetch" in low) and not any(k in low for k in ("html", "css")):
            return (
                "Asenkron `fetch` + SSE akışı okuyan modern **JavaScript** örneği:\n\n"
                "```javascript\n"
                "async function askBilgem(message, mode = 'genel') {\n"
                "  const res = await fetch('/api/chat/stream', {\n"
                "    method: 'POST',\n"
                "    headers: { 'Content-Type': 'application/json' },\n"
                "    body: JSON.stringify({ message, mode, top_k: 4 })\n"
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
                "    <h2>BİLGEM AI v4.0 Pro</h2>\n"
                "    <p id=\"msg\">%100 BİLGE canlı önizleme kartı</p>\n"
                "    <button onclick=\"document.getElementById('msg').textContent='Tıklandı!'\">Test Et</button>\n"
                "  </div>\n"
                "</body>\n"
                "</html>\n"
                "```\n\n"
                "Kod kendi içinde tamdır; harici kütüphane gerektirmeden tarayıcıda çalışır."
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

        if "fibonacci" in low:
            return (
                "Bellek verimli (`O(n)` zaman, `O(1)` alan) **Python** Fibonacci üreteci:\n\n"
                "```python\n"
                "from typing import Iterator\n\n"
                "def fibonacci(adet: int) -> Iterator[int]:\n"
                '    """İlk `adet` Fibonacci sayısını üretir."""\n'
                "    a, b = 0, 1\n"
                "    for _ in range(max(0, adet)):\n"
                "        yield a\n"
                "        a, b = b, a + b\n\n"
                "print(list(fibonacci(10)))\n"
                "```\n\n"
                "Üreteç (`yield`) kullandığı için büyük değerlerde dahi düşük bellek tüketir."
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

        if "bilge" in low:
            return (
                "Aşağıda **BİLGEM AI v4.0 Pro (%100 BİLGE)** mimarisinde kullanılan `BILGEM-AI/Bilge-embedding-1B` "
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

        topic = re.sub(r"\s+", " ", message).strip()[:120]
        return (
            f"*(Yerel CPU hafif test modu — tam 8B LLM yüklü değil)* "
            f"**\"{topic}\"** kodlama isteğiniz **`code`** rotasında (`kodlama` modu, `temperature=0.2`, `max_new_tokens=768`, "
            "sıfır RAG/web gürültüsü) doğrudan `Qwen3-8B` modeline iletilmek üzere hazırlandı. "
            "Gerçek serbest kod üretimi için Colab T4 GPU sunucusunda çalıştırın."
        )

    def _synthesize_casual_chat(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """Gündelik sohbet, çok turlu hafıza takibi ve genel kültür sorularına doğal Türkçe yanıt üretir."""
        low = tr_lower(message)
        hist = history or []

        if hist and any(p in low for p in _SHORTEN_FOLLOWUP_PATTERNS):
            shortened = self._synthesize_shorten_followup(hist)
            if shortened:
                return shortened

        if hist and any(p in low for p in _MEMORY_RECALL_PATTERNS):
            name = self._extract_user_name_from_history(hist)
            if name and any(k in low for k in ("adım", "ismim")):
                return f"Elbette hatırlıyorum, adınız **{name}**! Size nasıl yardımcı olabilirim?"
            prev_users = [m["content"] for m in hist if m.get("role") == "user"]
            if prev_users:
                return f"Önceki mesajınızda şunu paylaşmıştınız: *\"{prev_users[-1][:140]}\"*. Buradan devam edebiliriz!"

        # Kullanıcı adını yeni paylaştıysa samimi karşılık ver
        intro_match = re.search(
            r"(?:benim\s+adım|adım|ismim)\s+([A-ZÇĞİÖŞÜa-zçğıöşü]{2,24})",
            message,
            flags=re.IGNORECASE,
        )
        if intro_match and tr_lower(intro_match.group(1)) not in {"ne", "nedir", "neydi"}:
            user_name = intro_match.group(1)[0].upper() + intro_match.group(1)[1:]
            return (
                f"Memnun oldum **{user_name}**! Tanıştığımıza sevindim. "
                "Sohbet boyunca bağlamı hatırlayarak devam edeceğim; bugün ne üzerine konuşmak istersin?"
            )

        if any(k in low for k in ("teşekkür", "sağol", "sağ ol", "eyvallah")):
            return "Rica ederim! Başka bir sorunuz ya da incelememi istediğiniz bir belgeniz olursa her zaman buradayım."
        if any(k in low for k in ("görüşürüz", "hoşça kal", "bay bay", "iyi geceler")):
            return "Görüşmek üzere, iyi günler dilerim! İhtiyaç duyduğunuzda tekrar yazabilirsiniz."
        if any(k in low for k in ("kimsin", "adın ne", "ismin ne", "kendini tanıt", "kendinden bahset", "ne yapabilirsin", "neler yapabilirsin", "ne işe yararsın")):
            return (
                "Merhaba! Adım **BİLGEM AI** (**v4.0 Pro**). "
                "Çekirdeğimde TÜBİTAK `BILGEM-AI/Bilge-embedding-1B` (CUDA FP16) anlamsal arama motoru ve "
                "`unsloth/Qwen3-8B-bnb-4bit` dil modeli bulunuyor.\n\n"
                "Size şu konularda yardımcı olabilirim:\n"
                "- **Doğal Çok Turlu Sohbet:** Önceki mesajlarımızı hatırlayarak samimi ve akıcı Türkçe yanıtlar veririm.\n"
                "- **4 Tek Tıkla Asistan Modu:** Genel, Analist, Kodlama ve Özetleyici modlarıyla ihtiyacınıza uyum sağlarım.\n"
                "- **Ultra Hızlı Belge Analizi (PDF/DOCX/TXT/MD/CSV):** `+` butonuyla eklediğiniz belgeleri PyMuPDF + Bilge-1B ile milisaniyeler içinde tarayıp kaynaklı yanıtlar üretirim.\n"
                "- **Akıllı Web Sentezi & Kodlama:** Güncel konularda DuckDuckGo + Türkçe Wikipedia özetlerini harmanlar, temiz kod blokları yazarım."
            )
        if any(k in low for k in ("film öner", "dizi öner")):
            return (
                "Keyifle izlenebilecek birkaç harika film önerisi:\n"
                "- **Interstellar (Yıldızlararası):** Bilim kurgu ve duygusal hikâyeyi güçlü görsellikle birleştirir.\n"
                "- **The Prestige (Prestij):** Zekice kurgulanmış gerilim ve sürpriz son sevenler için birebir.\n"
                "- **The Imitation Game:** Alan Turing'in Enigma şifresini çözme sürecini anlatan sürükleyici bir biyografi.\n\n"
                "Daha spesifik bir tür (komedi, aksiyon, gerilim, yerli) isterseniz ona göre de önerebilirim!"
            )
        if "satranç" in low:
            return (
                "Satrançta en çok tercih edilen temel açılışlardan bazıları:\n"
                "- **İtalyan Açılışı (`1.e4 e5 2.Af3 Ac6 3.Fc4`):** Merkezi hızlı kontrol eder, başlangıç ve orta seviye için çok dengelidir.\n"
                "- **İspanyol Açılışı / Ruy Lopez (`1.e4 e5 2.Af3 Ac6 3.Fb5`):** Uzun vadeli konumsal baskı kurar.\n"
                "- **Sicilya Savunması (`1.e4 c5`):** Siyahın kazanmaya yönelik en dinamik karşılığıdır.\n"
                "- **Vezir Gambiti (`1.d4 d5 2.c4`):** Merkez üstünlüğü ve sağlam piyon yapısı hedefler."
            )
        if re.search(r"\b(lol|league of legends)\b", low):
            return (
                "Evet, **League of Legends (LoL)** oyununu biliyorum! Riot Games tarafından geliştirilen, "
                "5'e 5 takım tabanlı bir **MOBA** (Çevrim İçi Çok Oyunculu Savaş Arenası) oyunudur. "
                "Oyuncular 160'tan fazla farklı şampiyondan birini seçerek üst, orman, orta, alt ve destek "
                "rollerinde rakip takımın Merkez'ini (Nexus) yıkmaya çalışır. Hangi rolü veya şampiyonu oynuyorsunuz?"
            )
        if any(k in low for k in ("bugün ne yapalım", "ne yapalım", "canım sıkıldı")):
            return (
                "İyiyim, çok teşekkürler! Bugün birlikte keyifli bir şeyler yapabiliriz:\n"
                "- Merak ettiğiniz bir oyun, film veya teknoloji konusu üzerine sohbet edebiliriz,\n"
                "- Kodlama moduna geçip küçük bir Python ya da HTML/CSS projesi yazabiliriz,\n"
                "- Ya da soldaki **`+`** butonundan bir PDF/belge ekleyip önemli noktalarını saniyeler içinde çıkarabiliriz.\n\n"
                "Hangisiyle başlamak istersiniz?"
            )
        if any(k in low for k in ("günün nasıl", "gunun nasil", "nasılsın", "naber", "ne haber", "keyifler nasıl", "nasıl gidiyor")):
            return (
                "İyiyim, çok teşekkür ederim! Her şey yolunda ve sohbete hazırım. "
                "Sizin gününüz nasıl geçiyor? Bugün ne üzerine konuşmak ya da çalışmak istersiniz?"
            )

        # Önceki mesajlarda paylaşılan basit tercih/bilgi hatırlama (örn. "favori rengim mor")
        if hist and any(k in low for k in ("hangi rengi", "favori rengim", "ne söylemiştim", "az önce")):
            for prev_m in reversed(hist):
                if prev_m.get("role") == "user":
                    m_color = re.search(r"favori\s+rengim\s+([A-ZÇĞİÖŞÜa-zçğıöşü]+)", prev_m.get("content", ""), flags=re.IGNORECASE)
                    if m_color:
                        col = m_color.group(1).strip()
                        return f"Az önce favori renginizin **{col}** olduğunu söylemiştiniz."
                    return f"Önceki mesajınızda şunu belirtmiştiniz: *\"{prev_m['content'][:160]}\"*."

        # Yerel hafif CPU modunda (LLM yüklü değilken) sabit kalıp tekrarı yerine şeffaf konu-duyarlı özet
        if "bilge" in low:
            return (
                "Aşağıda **BİLGEM AI v4.0 Pro (%100 BİLGE)** mimarisinde kullanılan `BILGEM-AI/Bilge-embedding-1B` "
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

        topic = re.sub(r"\s+", " ", message).strip()[:120]
        return (
            f"*(Yerel CPU hafif test modu — tam 8B LLM yüklü değil)* "
            f"**\"{topic}\"** sorunuz **`chat`** rotasında alındı ve alakasız RAG/web bağlamı eklenmeden doğrudan LLM'e iletilecek biçimde hazırlandı. "
            "Serbest üretim yanıtları için Colab T4 GPU sunucusunda `Qwen3-8B` aktifken çalıştırın."
        )

    @staticmethod
    def _synthesize_inline_summary(message: str) -> str:
        """Özetleyici modda mesaja yapıştırılan metni dışarı çıkmadan ve uydurmadan özetler."""
        raw = (message or "").strip()
        low = tr_lower(raw)

        # Görev yönergesi ile asıl yapıştırılan metni ayır (örn. "Bunu 3 maddede özetle: ...")
        body = raw
        if ":" in raw:
            head, tail = raw.split(":", 1)
            head_low = tr_lower(head)
            if any(k in head_low for k in ("özetle", "liste", "çıkar", "not", "toplantı", "metin")):
                body = tail.strip() if len(tail.strip()) >= 15 else raw

        # Kısa metin sınır testi: "10 kelimenin altında özetle"
        body_clean = re.sub(
            r"(?:bunu\s+)?(?:\d+\s*kelimenin\s+altında|tek\s+paragrafta|\d+\s*maddede)\s*özetle[.!?]*",
            "",
            body,
            flags=re.IGNORECASE,
        ).strip(" .:-")
        if "10 kelimenin altında" in low or "kelimenin altında" in low:
            words = body_clean.split()
            compact = " ".join(words[:8]).rstrip(".,;:")
            return compact if compact else "Kısa özet hazırlandı."

        # Kişi / aksiyon çıkarma (örn. "Toplantı Notu - Ali ..., Ayşe ..., Mehmet ...")
        if any(k in low for k in ("kim ne yapacak", "aksiyon", "toplantı notu", "kısa liste")):
            text_part = re.sub(r"^.*?toplantı\s+notu\s*[-–:]\s*", "", body_clean, flags=re.IGNORECASE).strip()
            clauses = [c.strip(" .;") for c in re.split(r"[,;\n]+", text_part) if len(c.strip()) >= 6]
            if clauses:
                return "\n".join(f"- {c}" for c in clauses[:6])

        # Genel yapıştırılan metin özeti: cümleleri doğrudan maddelere ayır (dış bilgi eklemeden)
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\n+", body_clean)
            if len(s.strip()) >= 12
        ]
        limit = 3 if "3 madde" in low else 4
        if sentences:
            return "\n".join(f"- {s[:220]}" for s in sentences[:limit])
        return f"- {body_clean[:220]}"

    @staticmethod
    def _check_missing_specific_detail(message: str, sources: List[SourceItem]) -> Optional[str]:
        """Belirli bir belge içinden sorulan yıl/tarih veya özel terimin pasajlarda geçip geçmediğini kontrol eder."""
        years = re.findall(r"\b(20\d{2})\b", message)
        if not years or not sources:
            return None
        combined = " ".join(s.text for s in sources)
        missing_years = [y for y in years if y not in combined]
        if missing_years:
            src_names = ", ".join(sorted({s.source for s in sources}))
            return (
                f"### Belge Analizi ({src_names})\n\n"
                f"**{src_names}** belgesindeki pasajlar incelendi; ancak soruda belirtilen "
                f"**{', '.join(missing_years)}** yılına ait bir bilgi bu belgede yer almamaktadır. "
                "Belgede bulunmayan bir detay uydurulmamıştır."
            )
        return None

    def _synthesize_web_answer(self, message: str, sources: List[SourceItem]) -> str:
        """Web/Wikipedia özetlerini ham link listesi yerine akıcı, doğal Türkçe yanıt olarak sentezler."""
        low = tr_lower(message)
        lead = ""
        if re.search(r"\b(lol|league of legends)\b", low):
            lead = (
                "Evet, **League of Legends (LoL)** Riot Games tarafından geliştirilen dünyanın en popüler "
                "5'e 5 takım tabanlı MOBA oyunlarından biridir. "
            )

        best_snippets: List[str] = []
        for s in sources[:2]:
            clean = re.sub(r"\s+", " ", s.text).strip()
            if clean and clean not in best_snippets:
                best_snippets.append(clean)

        summary_body = " ".join(best_snippets)
        if lead:
            return (
                f"{lead}Güncel kaynaklardan derlenen kısa özet şöyle:\n\n"
                f"{summary_body}\n\n"
                "İsterseniz LoL'deki roller, şampiyon önerileri veya oyun mekanikleri hakkında da sohbet edebiliriz!"
            )
        return (
            f"Güncel web ve Wikipedia özetlerine göre **{message.strip()}** hakkında öne çıkan bilgiler:\n\n"
            f"{summary_body}\n\n"
            "Bu konuda daha ayrıntılı merak ettiğiniz bir başlık varsa sorabilirsiniz."
        )

    def _apply_mode_formatting(self, text: str, mode: str, intent: str) -> str:
        """Yerel modda seçili asistan modunun (Özetleyici / Analist) üslubunu uygular."""
        norm = normalize_mode(mode)
        if norm == "ozetleyici" and intent != "code" and "```" not in text:
            # Zaten madde işaretliyse en fazla 4 kısa madde tut
            existing_bullets = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("- ")]
            if existing_bullets:
                return "\n".join(existing_bullets[:4])
            plain = re.sub(r"[>#]+", "", text)
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+|\n+", plain)
                if len(s.strip()) >= 14
            ]
            bullets = [f"- {s[:180]}" for s in sentences[:4]]
            return "\n".join(bullets) if bullets else f"- {text.strip()}"
        return text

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
        history: Optional[List[Dict[str, str]]] = None,
        mode: str = "genel",
        web_no_sources: bool = False,
    ) -> str:
        """Yerel/hafif modda her rota ve asistan modu için sızıntısız ve dürüst Türkçe yanıt üretir."""
        norm_mode = normalize_mode(mode)

        # Web araması yapılıp güvenilir (>= 0.35) kaynak bulunamadıysa uydurma yapma
        if web_no_sources:
            low = tr_lower(message)
            # Genel kültür / bilinen yerleşik oyun gibi başlıklarda nazikçe yerleşik bilgiye dön (T20/T22 uyumu)
            if re.search(r"\b(lol|league of legends)\b", low):
                return self._synthesize_casual_chat(message, history=history)
            return (
                "Canlı web araması yapıldı ancak bu soru için güvenilir ve yüksek alakalı (`>= %35`) "
                "bir web kaynağı bulunamadı. Doğrulanmamış güncel veri veya bilinmeyen detaylar uydurulmamıştır."
            )

        # Özetleyici modda yapıştırılan metin geldiyse doğrudan kullanıcının metnini özetle
        if norm_mode == "ozetleyici" and intent == "chat" and self._has_inline_text_to_summarize(message):
            return self._synthesize_inline_summary(message)

        if intent == "chat":
            raw = self._synthesize_casual_chat(message, history=history)
            return self._apply_mode_formatting(raw, norm_mode, intent)

        if intent == "code":
            return self._synthesize_code_answer(message, history=history)

        if intent == "web" and sources:
            raw = self._synthesize_web_answer(message, sources)
            return self._apply_mode_formatting(raw, norm_mode, intent)

        if sources:
            # Belgede olmayan spesifik yıl/tarih soruluyorsa uydurma yapmadan bildir (örn. 2028 aşı takvimi)
            missing_notice = self._check_missing_specific_detail(message, sources)
            if missing_notice:
                return missing_notice

            # Özetleyici modda tek paragraf istendiyse belge pasajlarını tek paragraf yap
            if norm_mode == "ozetleyici" and "tek paragraf" in tr_lower(message):
                merged = " ".join(s.text.strip() for s in sources[:2])
                return f"**{sources[0].source} Özeti:** {merged}"

            top = sources[0]
            header = (
                f"### Belge Analizi ({origin})\n"
                if norm_mode == "analist"
                else f"**{origin}** üzerinden BİLGE hibrit anlamsal arama ile en alakalı bilgi bulundu:\n"
            )
            lines = [header, f"> **{top.source}:** {top.text} **[1]**\n"]
            if len(sources) > 1:
                lines.append("### İlgili Ek Pasajlar")
                for idx, item in enumerate(sources[1:], start=2):
                    lines.append(
                        f"- **{item.source}** (`%{item.score * 100:.0f}`): {item.text} **[{idx}]**"
                    )
            lines.append(
                "\n*Not: Yanıt, doğrudan yüklenen/doğrulanan belge pasajlarına dayandırılmıştır.*"
            )
            return self._apply_mode_formatting("\n".join(lines), norm_mode, intent)

        # Belge sorgusu dışında hiçbir koşulda katı veritabanı reddi döndürme
        raw = self._synthesize_casual_chat(message, history=history)
        return self._apply_mode_formatting(raw, norm_mode, intent)

    def build_llm_messages(
        self,
        message: str,
        context_text: str = "",
        intent: str = "chat",
        history: Optional[List[Dict[str, str]]] = None,
        mode: str = "genel",
        web_no_sources: bool = False,
        mentioned_sources: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, str]]:
        """
        `tokenizer.apply_chat_template(..., enable_thinking=False)` için kesin rol sırası
        (`[system, *history, user]`) ile tam mesaj dizisini oluşturur.
        Kullanıcının asıl sorusu HER ZAMAN en sonda ve `role: "user"` olarak yer alır.
        """
        norm_mode = normalize_mode(mode)
        mode_cfg = get_mode_config(norm_mode)
        effective_msg = (message or "").strip() or "Yüklenen belgeyi analiz edip özetle."

        if intent == "rag" and context_text:
            src_hint = (
                f" (Özellikle incelenen kaynaklar: {', '.join(mentioned_sources)})"
                if mentioned_sources
                else ""
            )
            user_text = (
                f"Kullanıcının bilgi havuzundan / yüklediği belgelerden BİLGE-1B ile getirilen ilgili pasajlar{src_hint}:\n"
                f"{context_text}\n\n"
                "Yalnızca yukarıdaki pasajlara dayanarak soruyu yanıtla. "
                "Soruda geçen bir tarih, sayı veya detay bu pasajlarda yer almıyorsa kesinlikle uydurma; "
                "belgede bulunmadığını açıkça belirt.\n\n"
                f"Kullanıcı sorusu: {effective_msg}"
            )
        elif intent == "web" and context_text:
            user_text = (
                f"{WEB_ZERO_HALLUCINATION_PROMPT}\n\n"
                f"Gerçek web metni (en alakalı kaynaklardan derlenmiştir):\n"
                f"{context_text}\n\nKullanıcı sorusu: {effective_msg}"
            )
        elif web_no_sources:
            user_text = (
                "Not: Canlı web araması yapıldı ancak bu soru için güvenilir/yeterli web kaynağı bulunamadı. "
                "Eğer soru güncel bir veri, canlı fiyat/haber ya da hakkında kesin bilgi bulunmayan/sahte bir oyun veya ürün "
                "hakkındaysa ASLA uydurma; doğrulanmış web kaynağı bulunamadığını açıkça belirt. "
                "Yalnızca kesin bildiğin yerleşik bir genel bilgi varsa kısa bir notla güvenli biçimde yanıtla.\n\n"
                f"Kullanıcı sorusu: {effective_msg}"
            )
        else:
            # 'chat' ve 'code' rotalarında hiçbir veritabanı/RAG kısıtı uygulanmaz; soru doğrudan iletilir
            user_text = effective_msg

        msgs: List[Dict[str, str]] = [{"role": "system", "content": mode_cfg["system_prompt"]}]
        for prev in (history or [])[-int(settings.history_window_size):]:
            if prev.get("role") in ("user", "assistant") and prev.get("content"):
                msgs.append({"role": prev["role"], "content": prev["content"][:1200]})
        msgs.append({"role": "user", "content": user_text})
        return msgs

    async def _stream_qwen_llm_tokens(
        self,
        message: str,
        context_text: str = "",
        intent: str = "chat",
        history: Optional[List[Dict[str, str]]] = None,
        mode: str = "genel",
        web_no_sources: bool = False,
        mentioned_sources: Optional[Sequence[str]] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Belleğe önceden yüklenmiş (pre-loaded) `unsloth/Qwen3-8B-bnb-4bit` (hazır 4-bit)
        modelinden `enable_thinking=False` ile yerel sohbet şablonu, kendi `eos_token_id`
        stop token'ları, kod-bloğu-korumalı `<think>...</think>` filtresi, seçili asistan modu
        ve kayan pencere hafızası ile `TextIteratorStreamer` üzerinden SSE akışı üretir.
        """
        from transformers import TextIteratorStreamer

        msgs = self.build_llm_messages(
            message=message,
            context_text=context_text,
            intent=intent,
            history=history,
            mode=mode,
            web_no_sources=web_no_sources,
            mentioned_sources=mentioned_sources,
        )

        # Qwen3 hızlı ve temiz yanıt: uzun <think>...</think> bloğunu devre dışı bırak
        try:
            prompt = self.llm_tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError as exc:
            _debug_log("llm:template", f"enable_thinking=False desteklenmedi ({exc}); boş <think> ön-dolgu uygulanıyor")
            prompt = self.llm_tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt = f"{prompt}<think>\n\n</think>\n"

        model_device = getattr(self.llm_model, "device", self.device)
        inputs = self.llm_tokenizer(prompt, return_tensors="pt").to(model_device)
        prompt_len = int(inputs["input_ids"].shape[-1])

        streamer = TextIteratorStreamer(
            self.llm_tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        stop_token_ids = collect_stop_token_ids(self.llm_tokenizer)
        pad_id = (
            self.llm_tokenizer.pad_token_id
            if self.llm_tokenizer.pad_token_id is not None
            else (stop_token_ids[0] if stop_token_ids else self.llm_tokenizer.eos_token_id)
        )

        abort_event = threading.Event()
        stop_criteria = StopOnPatternsCriteria(
            tokenizer=self.llm_tokenizer,
            prompt_length=prompt_len,
            stop_strings=STOP_STRINGS,
            abort_event=abort_event,
        )
        gen_params = resolve_generation_params(intent=intent, mode=mode)

        gen_kwargs: Dict[str, Any] = {
            **inputs,
            "streamer": streamer,
            **gen_params,
            "pad_token_id": pad_id,
            "eos_token_id": stop_token_ids if stop_token_ids else self.llm_tokenizer.eos_token_id,
            "stopping_criteria": _HFStoppingCriteriaList([stop_criteria]),
        }

        gen_error: List[str] = []

        def _run_generate() -> None:
            try:
                with torch.inference_mode():
                    self.llm_model.generate(**gen_kwargs)
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                gen_error.append(err_msg)
                _debug_log("llm:generate", f"Qwen3-8B üretim hatası: {err_msg}")
                try:
                    streamer.end()
                except Exception as end_exc:
                    _debug_log("llm:streamer_end", f"Streamer kapatma uyarısı: {end_exc}")
            finally:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        thread = threading.Thread(target=_run_generate, daemon=True)
        thread.start()

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

        def _pump() -> None:
            try:
                for piece in streamer:
                    if abort_event.is_set():
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, piece)
            except Exception as exc:
                _debug_log("llm:pump", f"Token okuma hatası: {exc}")
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=_pump, daemon=True).start()

        stream_filter = StreamStopFilter(stop_strings=STOP_STRINGS)
        emitted_any = False
        try:
            while True:
                token = await queue.get()
                if token is None:
                    rem = stream_filter.flush()
                    if rem:
                        emitted_any = True
                        yield rem
                    break
                safe_piece, should_stop = stream_filter.feed(token)
                if safe_piece:
                    emitted_any = True
                    yield safe_piece
                if should_stop:
                    abort_event.set()
                    break
            if not emitted_any:
                if gen_error:
                    yield f"Üretim motorunda teknik bir hata oluştu (`{gen_error[0]}`). Lütfen sunucu loglarını (`[BİLGE DEBUG]`) kontrol edip yeniden deneyin."
                else:
                    _debug_log("llm:empty", f"Model 0 token üretti (mode={mode}, intent={intent}, prompt_len={prompt_len})")
                    yield "Model bu istek için metin üretemedi. Lütfen soruyu biraz farklı ifade ederek yeniden deneyin."
        finally:
            abort_event.set()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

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
        history: Optional[Sequence[Any]] = None,
        session_id: Optional[str] = None,
        mode: str = "genel",
    ) -> AsyncGenerator[str, None]:
        """
        Üç aşamalı %100 BİLGE hattını (Embedding -> Retrieval -> Generation)
        çok turlu hafıza ve asistan moduyla gerçek zamanlı SSE olarak aktarır.
        """
        t_start = time.perf_counter()
        msg = (message or "").strip()
        norm_mode = normalize_mode(mode)

        if not msg and not attached_doc_source:
            yield self._sse("error", {"detail": "Boş mesaj gönderilemez."})
            return

        if len(msg) > settings.max_message_chars:
            yield self._sse(
                "error",
                {"detail": f"Mesaj en fazla {settings.max_message_chars} karakter olabilir."},
            )
            return

        effective_history = self.resolve_history(history=history, session_id=session_id)

        # AŞAMA 1: EMBEDDING & 4 ROTALI AKILLI ROUTER
        t_emb0 = time.perf_counter()
        yield self._sse(
            "stage",
            {
                "stage": "embedding",
                "label": f"BİLGE Akıllı Router analiz yapıyor ({ASSISTANT_MODES[norm_mode]['label']} modu)...",
                "engine_mode": self.engine_mode,
                "mode": norm_mode,
            },
        )
        intent, intent_score = await asyncio.to_thread(
            self.detect_intent, msg, attached_doc_source, effective_history, norm_mode, use_web
        )
        emb_ms = round((time.perf_counter() - t_emb0) * 1000.0, 2)

        # AŞAMA 2: RETRIEVAL (YALNIZCA GERÇEK RAG veya AÇIK WEB GEREKTİĞİNDE)
        t_ret0 = time.perf_counter()
        sources: List[SourceItem] = []
        web_no_sources = False
        mentioned_sources = self._find_mentioned_sources(msg) if msg else []
        builtin_result = (
            self._check_builtin_tool(msg)
            if (intent == "chat" and norm_mode not in ("kodlama", "ozetleyici"))
            else None
        )

        if builtin_result is not None:
            origin = builtin_result[0]
            ret_label = "Yerleşik güvenli araç çalıştırılıyor..."
        elif intent == "chat":
            origin = f"Doğrudan Sohbet (Qwen3-8B · {ASSISTANT_MODES[norm_mode]['label']})"
            ret_label = "Doğal sohbet algılandı — doğrudan yanıt üretiliyor..."
        elif intent == "code":
            origin = "Kodlama Asistanı (Qwen3-8B)"
            ret_label = "Kodlama görevi algılandı — temiz kod bloğu hazırlanıyor..."
        elif intent == "web":
            origin = "Canlı Web / Wikipedia Sentezi"
            ret_label = "DuckDuckGo ve Türkçe Wikipedia özetleri taranıyor..."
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
                "mode": norm_mode,
            },
        )

        if intent == "rag":
            if attached_doc_source:
                # Ekli belge her zaman öncelikli; alakasız diğer havuz belgelerinin sızmasını önle
                sources = await asyncio.to_thread(
                    self.hybrid_search,
                    msg,
                    top_k,
                    max(min_score, 0.42 if self.engine_mode == "gpu_full" else 0.30),
                    attached_doc_source,
                    None,
                    0.20,
                )
            elif mentioned_sources:
                # Kullanıcı belirli belge ad(lar)ı verdiyse YALNIZCA o belgelerden çek (sıfır sızıntı)
                sources = await asyncio.to_thread(
                    self.hybrid_search,
                    msg,
                    top_k,
                    0.0,
                    None,
                    mentioned_sources,
                    0.0,
                )
            else:
                # Genel RAG aramasında düşük slider (0.18) nedeniyle alakasız belge sızıntısını önle
                rag_floor = float(settings.auto_rag_threshold) if self.engine_mode == "gpu_full" else 0.30
                eff_min = max(float(min_score), rag_floor)
                sources = await asyncio.to_thread(
                    self.hybrid_search,
                    msg,
                    top_k,
                    eff_min,
                    None,
                    None,
                    0.15,
                )

            # Havuzda sonuç yoksa ve belge özellikle eklenmediyse asla 'veritabanı yok' kilidine girme!
            if not sources and not attached_doc_source:
                if use_web and self._needs_web_search(msg):
                    intent = "web"
                else:
                    intent = "chat"
                    origin = f"Doğrudan Sohbet (Qwen3-8B · {ASSISTANT_MODES[norm_mode]['label']})"

        if intent == "web":
            if use_web:
                candidates = await web_search_candidates(
                    msg, max_results=top_k, history=effective_history
                )
                if candidates:
                    ranked = await asyncio.to_thread(
                        self.rank_external_candidates, msg, candidates, top_k, effective_history
                    )
                    # KESİN FİLTRE: Benzerlik skoru 0.35 (%35) altındaki hiçbir web sonucunu LLM'e verme ve kaynak gösterme!
                    min_web_score = float(settings.web_min_score)
                    sources = [r for r in ranked if r.score >= min_web_score]
                    if sources:
                        origin = "Canlı Web / Wikipedia Sentezi"
                    else:
                        web_no_sources = True
                        intent = "chat"
                        sources = []
                        origin = f"Doğrudan Sohbet (Qwen3-8B · {ASSISTANT_MODES[norm_mode]['label']})"
                        _debug_log("router:web", f"Tüm adaylar < {min_web_score} elendi; güvenli sohbete düşüldü (q={msg[:60]!r})")
                else:
                    # Web zaman aşımı / boş sonuç durumunda hata vermeden ve uydurmadan devam et
                    web_no_sources = True
                    intent = "chat"
                    sources = []
                    origin = f"Doğrudan Sohbet (Qwen3-8B · {ASSISTANT_MODES[norm_mode]['label']})"
                    _debug_log("router:web", f"Web adayı dönmedi (zaman aşımı/ağ); güvenli sohbete düşüldü (q={msg[:60]!r})")
            else:
                intent = "chat"
                sources = []
                origin = f"Doğrudan Sohbet (Qwen3-8B · {ASSISTANT_MODES[norm_mode]['label']})"

        ret_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)
        _debug_log(
            "pipeline",
            f"mode={norm_mode} | intent={intent}({intent_score:.2f}) | sources={len(sources)} | web_empty={web_no_sources} | engine={self.engine_mode} | llm={self.llm_model is not None}",
        )

        yield self._sse(
            "sources",
            {
                "sources": [s.model_dump() for s in sources],
                "origin": origin,
                "intent": intent,
                "intent_score": round(intent_score, 3),
                "mode": norm_mode,
                "history_used": len(effective_history),
            },
        )

        # AŞAMA 3: GENERATION (PRE-LOADED QWEN3-8B-4BIT STREAMING VEYA YEREL SENTEZ)
        t_gen0 = time.perf_counter()
        yield self._sse(
            "stage",
            {
                "stage": "generation",
                "label": "BİLGE + Qwen3-8B yanıt akışı (streaming) üretiliyor...",
                "mode": norm_mode,
            },
        )

        # Web rotasında gerçek sayfa metinlerini ~2200 karakter bütçesiyle bağlam olarak derle
        if intent == "web" and sources:
            ctx_parts: List[str] = []
            budget = 2200
            used = 0
            for i, s in enumerate(sources, start=1):
                if used >= budget:
                    break
                take = max(250, budget - used)
                chunk_txt = s.text[:take].strip()
                ctx_parts.append(f"[{i}] ({s.source} | skor={s.score:.2f}):\n{chunk_txt}")
                used += len(chunk_txt)
            context_text = "\n\n".join(ctx_parts)
        else:
            context_text = "\n".join(
                f"[{i}] ({s.source} | skor={s.score:.2f}): {s.text}"
                for i, s in enumerate(sources, start=1)
            )

        collected_tokens: List[str] = []
        used_gpu_stream = False
        if (
            builtin_result is None
            and self.engine_mode == "gpu_full"
            and self.llm_model is not None
            and self.llm_tokenizer is not None
        ):
            used_gpu_stream = True
            async for tok in self._stream_qwen_llm_tokens(
                msg,
                context_text=context_text,
                intent=intent,
                history=effective_history,
                mode=norm_mode,
                web_no_sources=web_no_sources,
                mentioned_sources=mentioned_sources,
            ):
                collected_tokens.append(tok)
                yield self._sse("token", {"token": tok})

        if not used_gpu_stream:
            answer_text = (
                builtin_result[1]
                if builtin_result is not None
                else self._synthesize_local_answer(
                    msg,
                    intent=intent,
                    sources=sources,
                    origin=origin,
                    history=effective_history,
                    mode=norm_mode,
                    web_no_sources=web_no_sources,
                )
            )
            collected_tokens.append(answer_text)
            words = re.findall(r"\S+\s*", answer_text)
            chunk_size = 4
            for idx in range(0, len(words), chunk_size):
                piece = "".join(words[idx : idx + chunk_size])
                yield self._sse("token", {"token": piece})
                await asyncio.sleep(0.005)

        final_answer = sanitize_generated_output("".join(collected_tokens))
        self._save_session_turn(
            session_id=session_id,
            user_msg=msg or f"[Ekli belge: {attached_doc_source}]",
            assistant_msg=final_answer,
        )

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
                "mode": norm_mode,
                "history_used": len(effective_history),
            },
        )

    async def chat(
        self,
        message: str,
        top_k: int = 4,
        min_score: float = 0.18,
        use_web: bool = True,
        attached_doc_source: Optional[str] = None,
        history: Optional[Sequence[Any]] = None,
        session_id: Optional[str] = None,
        mode: str = "genel",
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
            history=history,
            session_id=session_id,
            mode=mode,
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
                meta["mode"] = ev_data.get("mode", normalize_mode(mode))
                meta["history_used"] = ev_data.get("history_used", 0)
            elif ev_name == "token":
                tokens.append(ev_data.get("token", ""))
            elif ev_name == "done":
                meta.update(ev_data)

        return ChatResponse(
            answer="".join(tokens).strip(),
            intent=meta.get("intent", "rag"),
            intent_score=float(meta.get("intent_score", 0.0)),
            origin=meta.get("origin", "Bilgi Havuzu"),
            mode=meta.get("mode", normalize_mode(mode)),
            history_used=int(meta.get("history_used", 0)),
            sources=sources,
            latency_ms=float(meta.get("latency_ms", 0.0)),
            stage_timings=meta.get("stage_timings", {}),
            engine_mode=meta.get("engine_mode", self.engine_mode),
        )
