"""
Colab T4 (15 GB VRAM) Hafif Tek-LLM Ajan Mimarisi (`backend/agent.py`).

Mimari Kararı — Neden Saf Python Fast-Path + Modüler Araçlar?
  Colab T4 üzerinde `unsloth/Qwen3-8B-bnb-4bit` (~5.5 GB) + `Bilge-embedding-1B`
  CUDA FP16 (~2 GB) birlikte çalışırken kalan ~6.5 GB VRAM ve tek-GPU gecikme bütçesi
  kritiktir. Kıyaslanan çerçeveler:
  - `smolagents`: Kod-çalıştırma ajanı güçlüdür; ancak her soruda 3–5 ek LLM turu ve
    İngilizce ağırlıklı sistem şablonları T4 üzerinde yüksek gecikme ve Türkçe ton kaybı yaratır.
  - `PydanticAI`: Tip güvenliği yüksektir; ancak bulut API tool-calling (OpenAI/Gemini/vLLM)
    odaklıdır, tek T4'te yerel Transformers 4-bit + Bilge-1B ile ekstra sunucu katmanı ister.
  - `LangGraph`: Karmaşık çoklu-ajan durum makineleri için uygundur; tek LLM'li düşük gecikmeli
    sohbet asistanında gereksiz bağımlılık ve graf karmaşıklığı ekler.
  - `LlamaIndex Workflows`: Olay güdümlü RAG akışları sunar; ancak mevcut `%76 vektör + %24 Türkçe kök`
    özel BİLGE-1B hibrit motorumuzla çakışır ve bellek/paket yükünü artırır.
  - SEÇİLEN MİMARİ — Saf Python Fast-Path + Modüler Araçlar (`backend/agent.py`):
    0 ek VRAM, 0 şişkin çerçeve bağımlılığı, basit sohbet ve tekil genel bilgide tek geçiş
    (Fast-Path), yalnızca gerektiğinde devreye giren modüler araçlar:
    `query_decomposer`, `bilge_rag_search`, `web_research`, `safe_math`, `tr_datetime`,
    `code_validator` (tek seferlik otomatik onarım turu) ve `output_guard`.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.tools import get_tr_date_str, get_tr_time_str, safe_math

# Ajan çerçevesi kıyaslama özeti (test raporu ve mimari dokümantasyon için)
AGENT_ARCHITECTURE_COMPARISON: List[Dict[str, str]] = [
    {
        "framework": "Saf Python Fast-Path + Modüler Araçlar (SEÇİLDİ)",
        "vram_overhead": "0 MB (ek model/sunucu yok)",
        "t4_latency": "En düşük (Fast-Path tek geçiş)",
        "turkish_quality": "Çok yüksek (%100 özel Türkçe prompt)",
        "verdict": "Colab T4 15 GB için en hızlı, kararlı ve sıfır bağımlılık şişkinlikli çözüm",
    },
    {
        "framework": "smolagents (Hugging Face)",
        "vram_overhead": "Düşük, fakat 3–5 LLM adımı",
        "t4_latency": "Yüksek (çoklu ReAct turu)",
        "turkish_quality": "Orta (İngilizce ağırlıklı dahili prompt)",
        "verdict": "Basit Türkçe sohbette gereksiz çoklu LLM turu nedeniyle elendi",
    },
    {
        "framework": "PydanticAI",
        "vram_overhead": "Ayrı OpenAI-uyumlu sunucu (vLLM) gerektirir",
        "t4_latency": "Orta",
        "turkish_quality": "Yüksek",
        "verdict": "T4'te Bilge-1B + Qwen3-8B yanında ek inference sunucusu VRAM'i zorlar",
    },
    {
        "framework": "LangGraph",
        "vram_overhead": "Orta paket/bağımlılık yükü",
        "t4_latency": "Orta-Yüksek",
        "turkish_quality": "Yüksek (elle yapılandırılırsa)",
        "verdict": "Tek LLM'li asistan için aşırı mühendislik ve ağır bağımlılık ağacı",
    },
    {
        "framework": "LlamaIndex Workflows",
        "vram_overhead": "Yüksek paket/indeks soyutlaması",
        "t4_latency": "Orta",
        "turkish_quality": "Orta-Yüksek",
        "verdict": "Özel BİLGE-1B hibrit Türkçe kök motorumuzla gereksiz çakışma yaratır",
    },
]

# Web adayları < 0.35 elendiğinde güncel/spesifik/bilinmeyen konularda enjekte edilecek kesin talimat
UNCERTAIN_WEB_FALLBACK_INSTRUCTION = (
    "Canlı web aramasında güvenilir kaynak bulunamadı; güncel/spesifik veya emin olmadığın "
    "detayları kesinlikle uydurma, doğrulanmış kaynak bulunamadığını açıkça belirt."
)

# Bilinen genel bilgi soruları web bulamazsa Qwen3-8B kendi bilgisinden doğal yanıt verebilir;
# güncel/canlı/spesifik/sentetik/bilinmeyen konularda ise asla uydurma yapmamalıdır.
_UNCERTAIN_OR_RECENT_PATTERNS = (
    r"\b202[5-9]\b",
    r"\b203\d\b",
    r"\b(bugün|dün|yarın|şu\s+an|son\s+dakika|güncel|en\s+son\s+(?:ki\s+)?çıkan|yeni\s+çıkan)\b",
    r"\b(dolar\s+kuru|euro\s+kuru|döviz\s+kuru|altın\s+fiyatı|borsa|hava\s+durumu|puan\s+durumu|maç\s+sonucu)\b",
    r"\b(sistem\s+gereksinimleri|çıkış\s+tarihi|fiyatı\s+ne\s+kadar|haberleri|haberler)\b",
    r"\b(fake|sahte|uydurma)\w*\b",
)
# Sentetik/bilinmeyen ürün/oyun adı kalıbı (ör. XyzFakeOyun999, AbcTest2026)
_SYNTHETIC_ENTITY_RE = re.compile(r"\b[A-Za-zÇĞİÖŞÜçğıöşü]*[A-Z][a-z]+[A-Z][A-Za-z]*\d{2,}\b|\b[A-Za-z]+\d{3,}\b")

_TR_LOWER_MAP = str.maketrans({"I": "ı", "İ": "i", "Ğ": "ğ", "Ü": "ü", "Ş": "ş", "Ö": "ö", "Ç": "ç"})


def _tr_lower(text: str) -> str:
    return str(text or "").translate(_TR_LOWER_MAP).lower()


def is_uncertain_or_recent_query(query: str) -> bool:
    """
    Sorgunun güncel/canlı veri, yeni çıkış veya bilinmeyen/sentetik bir varlık
    (ör. `XyzFakeOyun999`, `2026 dolar kuru`, `en son çıkan marvel filmi`) hakkında
    olup olmadığını belirler.
    Yerleşik genel bilgi soruları (`aselsan kim?`, `atomun 7. katmanı nedir`) False döner.
    """
    raw = (query or "").strip()
    if not raw:
        return False
    low = _tr_lower(raw)
    if _SYNTHETIC_ENTITY_RE.search(raw):
        return True
    for pat in _UNCERTAIN_OR_RECENT_PATTERNS:
        if re.search(pat, low):
            return True
    return False


# Alt-soru ayrıştırma (Compound Question Decomposer)
_QUESTION_END_BOUNDARY_RE = re.compile(
    r"\b(kimdir|nedir|nerededir|kaçtır|hangisidir|ne\s+demektir|nasıldır)\b\s+(?=[a-zçğıöşüA-ZÇĞİÖŞÜ0-9])",
    flags=re.IGNORECASE,
)
_EXPLICIT_SPLIT_CONNECTORS_RE = re.compile(
    r"\s*(?:\?\s+(?=\S)|;\s+|\bve\s+ayrıca\b|\bbir\s+de\b|\bayrıca\b|,?\s+peki\s+)",
    flags=re.IGNORECASE,
)
_QUESTION_OR_TASK_CUE_RE = re.compile(
    r"(\?|\b(kimdir|kim|nedir|ne|neler|nelerdir|nerede|nerededir|kaç|kaçtır|hangisi|nasıl|"
    r"saat\s+kaç|tarihi|hesapla|çarpı|bölü|artı|eksi|özetle|yaz|anlat|bul|araştır|çevir)\b)",
    flags=re.IGNORECASE,
)


@dataclass
class SubQueryTask:
    """Birleşik sorudan ayrıştırılmış tek bir alt görev."""

    text: str
    tool: str  # bilgi | web | rag | math | time | code | summary
    intent_score: float = 0.90


@dataclass
class AgentExecutionPlan:
    """Ajanın tekil (Fast-Path) veya çoklu (Compound) çalıştırma planı."""

    is_compound: bool
    agent_path: str  # fast_path | compound_agent | tool_agent
    sub_tasks: List[SubQueryTask] = field(default_factory=list)


def decompose_compound_query(message: str, mode: str = "genel") -> List[str]:
    """
    Birden fazla soru/görev içeren kullanıcı girdilerini (ör.
    `"aselsan kimdir en son ki çıkan marvel filmi ne?"`,
    `"saat kaç? bir de 15 çarpı 4 kaç eder?"`) temiz alt sorulara böler.
    Kod blokları, uzun özet metinleri veya tekil sorular bölünmez (Fast-Path).
    """
    raw = (message or "").strip()
    if not raw or len(raw) < 16 or "```" in raw or mode == "ozetleyici":
        return [raw] if raw else []

    # 1) Soru işareti veya açık birleşik bağlaçlarla böl
    parts = [p.strip(" ,;.-") for p in _EXPLICIT_SPLIT_CONNECTORS_RE.split(raw) if p and p.strip(" ,;.-")]

    # 2) Noktalama olmadan yapışık iki soru kalıbı ("aselsan kimdir en son ki çıkan marvel filmi ne?")
    expanded: List[str] = []
    for part in parts:
        m = _QUESTION_END_BOUNDARY_RE.search(part)
        if m:
            left = part[: m.end(1)].strip(" ,;.-")
            right = part[m.end() :].strip(" ,;.-")
            if len(left) >= 6 and len(right) >= 6 and _QUESTION_OR_TASK_CUE_RE.search(right):
                expanded.append(left)
                expanded.append(right)
                continue
        expanded.append(part)

    # 3) "X ve Y?" biçiminde iki ayrı araç/soru içeren tek " ve " bağlacı
    if len(expanded) == 1 and " ve " in _tr_lower(expanded[0]):
        idx = _tr_lower(expanded[0]).find(" ve ")
        left = expanded[0][:idx].strip(" ,;.-")
        right = expanded[0][idx + 4 :].strip(" ,;.-")
        if (
            len(left) >= 6
            and len(right) >= 6
            and _QUESTION_OR_TASK_CUE_RE.search(left)
            and _QUESTION_OR_TASK_CUE_RE.search(right)
        ):
            # Aynı cümlenin normal özne/nesne bağlacı değil, iki ayrı soru/görev olmalı
            left_has_q = bool(re.search(r"(\?|kim|nedir|kaç|saat|tarih|nerede|hangisi|yaz|özetle|anlat)", _tr_lower(left)))
            right_has_q = bool(re.search(r"(\?|kim|nedir|kaç|saat|tarih|nerede|hangisi|yaz|özetle|anlat)", _tr_lower(right)))
            if left_has_q and right_has_q:
                expanded = [left, right]

    # Sadece gerçek çoklu sorularda bölünmüş listeyi döndür (max 4 alt soru)
    valid = [p for p in expanded if len(p) >= 4]
    if len(valid) <= 1:
        return [raw]

    # Eğer ikinci parça gerçek bir soru/görev değilse (ör. "Naber, bugün canım biraz sıkkın, esprili moral mesajı yaz") bölme
    if not all(_QUESTION_OR_TASK_CUE_RE.search(p) for p in valid):
        return [raw]

    return valid[:4]


def run_builtin_deterministic_tool(query: str) -> Optional[Tuple[str, str, str]]:
    """
    Deterministik yerleşik araçları çalıştırır:
    - `safe_math` (AST matematik)
    - `tr_datetime` (UTC+3 Türkiye saati / tarihi)
    Dönüş: `(tool_name, origin_label, answer_text)` veya `None`.
    """
    val = safe_math(query)
    if val is not None:
        return (
            "math",
            "Yerleşik Güvenli Araç (AST Matematik)",
            f"Hesaplama sonucu: **{val:g}**\n\n*Güvenli AST matematik motoru tarafından doğrulandı.*",
        )
    low = _tr_lower(query).strip()
    if any(k in low for k in ("saat kaç", "saat kac", "türkiye saati", "şu an saat", "güncel saat")):
        return (
            "time",
            "Yerleşik Araç (Türkiye Saati)",
            f"Güncel Türkiye saati (UTC+3): **{get_tr_time_str()}**",
        )
    if any(k in low for k in ("bugünün tarihi", "hangi tarihteyiz", "bugün ayın kaçı", "bugün günlerden ne")):
        return (
            "time",
            "Yerleşik Araç (Türkiye Tarihi)",
            f"Bugünün Türkiye tarihi: **{get_tr_date_str()}**",
        )
    return None


@dataclass
class CodeValidationResult:
    """Üretilen kod bloğunun doğrulama sonucu."""

    ok: bool
    issues: List[str] = field(default_factory=list)
    language: Optional[str] = None
    block_count: int = 0


_HTML_GAME_PROMPT_RE = re.compile(
    r"\b(yılan\s+oyunu|yilan\s+oyunu|snake\s*game|snake\s+oyunu|tetris|pong|breakout|flappy|canvas\s+oyun)\b",
    flags=re.IGNORECASE,
)


def validate_generated_code(answer: str, user_prompt: str, memory_facts: Optional[Dict[str, str]] = None) -> CodeValidationResult:
    """
    Üretilen kod yanıtını doğrular:
    - Eski sahte mavi kart şablonunu (`#38bdf8` + `Test Et`) kesinlikle reddeder.
    - Python kod bloklarında `ast.parse` sözdizimi doğrulaması yapar.
    - HTML/JS oyun isteklerinde (`yılan oyunu`, `snake game` vb.) `<canvas>`, klavye olayı
      (`keydown`), oyun döngüsü (`setInterval`/`requestAnimationFrame`), skor ve çarpışma kontrolünü doğrular.
    """
    text = (answer or "").strip()
    prompt_low = _tr_lower(user_prompt or "")
    blocks = list(re.finditer(r"```([\w#+-]*)\s*\n([\s\S]*?)```", text))
    issues: List[str] = []

    if not blocks:
        if any(k in prompt_low for k in ("kod yaz", "fonksiyon yaz", "html", "python", "javascript", "sql", "yılan oyunu", "snake")):
            issues.append("Yanıtta uygun dil etiketli bir Markdown kod bloğu (```...```) eksik.")
        return CodeValidationResult(ok=len(issues) == 0, issues=issues, block_count=0)

    first_lang = (blocks[0].group(1) or "").strip().lower() or None

    # Eski mavi önizleme kartı yasağı
    if "#38bdf8" in text.lower() and "test et" in text.lower() and "bilgem ai v4.0 pro" in text.lower():
        issues.append("Eski sabit mavi önizleme kartı şablonu tespit edildi; kullanıcı isteğine uygun gerçek kod üretilmeli.")

    # Python AST doğrulaması
    for m in blocks:
        lang = (m.group(1) or "").strip().lower()
        code = m.group(2)
        if lang in ("python", "py"):
            try:
                ast.parse(code)
            except SyntaxError as exc:
                issues.append(f"Python sözdizimi hatası (satır {exc.lineno}): {exc.msg}")

    # HTML/JS oyun kontrolü (ör. yılan oyunu / snake game)
    if _HTML_GAME_PROMPT_RE.search(user_prompt or ""):
        combined_code = "\n".join(m.group(2) for m in blocks)
        c_low = combined_code.lower()
        if "<canvas" not in c_low:
            issues.append("HTML/JS oyunu için `<canvas>` öğesi eksik.")
        if "keydown" not in c_low and "onkeydown" not in c_low:
            issues.append("Klavye yön tuşları için `keydown` dinleyicisi eksik.")
        if "setinterval" not in c_low and "requestanimationframe" not in c_low:
            issues.append("Oyun döngüsü (`setInterval` veya `requestAnimationFrame`) eksik.")
        if "skor" not in c_low and "score" not in c_low:
            issues.append("Skor takibi (`skor`/`score`) eksik.")
        if not any(
            k in c_low
            for k in ("gameover", "game_over", "oyun bitti", "çarp", "collision", "clearinterval", "reset", "alert")
        ):
            issues.append("Duvar/kendine çarpışma ve oyun bitiş/sıfırlama kontrolü eksik.")

    return CodeValidationResult(
        ok=len(issues) == 0,
        issues=issues,
        language=first_lang,
        block_count=len(blocks),
    )


def build_code_repair_prompt(user_prompt: str, broken_answer: str, issues: Sequence[str]) -> str:
    """Tek seferlik otomatik kod onarım turu için odaklanmış onarım talimatı üretir."""
    issue_lines = "\n".join(f"- {item}" for item in issues)
    return (
        "Önceki kod yanıtında aşağıdaki teknik eksikler/hatalar tespit edildi:\n"
        f"{issue_lines}\n\n"
        f"Kullanıcının asıl isteği: {user_prompt}\n\n"
        "Önceki taslak:\n"
        f"{broken_answer[:2200]}\n\n"
        "Lütfen bu eksikleri tek seferde tamamen gidererek eksiksiz, doğrudan çalışır, "
        "temiz ve kapalı Markdown kod bloğu (` ```html ` veya ` ```python `) ile tek bir yanıt ver."
    )


# Çıktı koruyucu (`output_guard`)
_RAW_EN_JUNK_LINE_RE = re.compile(
    r"(protected by hcaptcha|accept all cookies|enable javascript to view|privacy policy and terms|sign in to continue|403 forbidden|access denied)",
    flags=re.IGNORECASE,
)


def collapse_repetition_loops(text: str) -> str:
    """Modelin aynı satırı veya cümleyi 4+ kez arka arkaya tekrarlamasını temizler."""
    if not text or len(text) < 80:
        return text
    lines = text.splitlines()
    cleaned_lines: List[str] = []
    last_norm = ""
    repeat_cnt = 0
    for ln in lines:
        norm = re.sub(r"\s+", " ", ln).strip().lower()
        if norm and norm == last_norm:
            repeat_cnt += 1
            if repeat_cnt >= 2:
                continue
        else:
            repeat_cnt = 0
            last_norm = norm
        cleaned_lines.append(ln)
    return "\n".join(cleaned_lines)


def output_guard(
    text: str,
    sanitize_fn: Any,
    user_prompt: str = "",
) -> Tuple[str, List[str]]:
    """
    Son yanıtı yayına/kayıta almadan önce denetler ve temizler:
    1) `<think>...</think>` ve stop/meta-yorum kalıplarını temizler (`sanitize_fn`).
    2) Ham İngilizce web-kazıma çöp satırlarını ayıklar.
    3) Yarım kalmış Markdown kod bloğu (tek sayıda ` ``` `) varsa temizce kapatır.
    4) Tekrar döngülerini (repetition loop) kırar ve `[BİLGE DEBUG]` ile raporlar.
    """
    notes: List[str] = []
    out = sanitize_fn(text or "")

    # Ham İngilizce kazıma çöpü temizliği (kullanıcı İngilizce çeviri/metin istemediyse)
    if _RAW_EN_JUNK_LINE_RE.search(out):
        filtered = [ln for ln in out.splitlines() if not _RAW_EN_JUNK_LINE_RE.search(ln)]
        out = "\n".join(filtered).strip()
        notes.append("raw_en_junk_stripped")

    # Tekrar döngüsü temizliği
    deduped = collapse_repetition_loops(out)
    if len(deduped) < len(out):
        out = deduped
        notes.append("repetition_trimmed")

    # Yarım kalmış Markdown kod bloğunu kapat
    if out.count("```") % 2 == 1:
        out = out.rstrip() + "\n```"
        notes.append("unclosed_code_fence_closed")

    if notes:
        print(f"[BİLGE DEBUG] [output_guard] Uygulanan düzeltmeler: {', '.join(notes)}", flush=True)

    return out.strip(), notes
