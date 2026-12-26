"""
Yardımcı araçlar: Güvenli AST matematik değerlendirici, Türkiye tarih/saat
ve asenkron Wikipedia/Web araması.
"""

from __future__ import annotations

import ast
import asyncio
import math
import re
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

import httpx

# Türkiye saat dilimi (tzdata olmayan Windows ortamları için güvenli UTC+3 yedeği)
try:
    TZ_TR = ZoneInfo("Europe/Istanbul")
except Exception as _tz_exc:
    print(f"[BİLGE DEBUG] [tools:tz] ZoneInfo fallback UTC+3: {_tz_exc}", flush=True)
    TZ_TR = timezone(timedelta(hours=3))


def get_tr_now() -> datetime:
    """Türkiye yerel zamanını (UTC+3) döndürür."""
    return datetime.now(TZ_TR)


def get_tr_time_str() -> str:
    return get_tr_now().strftime("%H:%M:%S")


def get_tr_date_str() -> str:
    return get_tr_now().strftime("%d.%m.%Y")


# İzin verilen güvenli aritmetik AST operatörleri (kod enjeksiyonuna kapalı)
def _safe_pow(a: float, b: float) -> float:
    if abs(b) > 100 or abs(a) > 1e6:
        raise ValueError("Üs sınırı aşıldı")
    return a ** b


_SAFE_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b if b != 0 else float("nan"),
    ast.FloorDiv: lambda a, b: a // b if b != 0 else float("nan"),
    ast.Mod: lambda a, b: a % b if b != 0 else float("nan"),
    ast.Pow: _safe_pow,
}

# Zararlı Python çağrı kalıplarını erken reddeden filtre
_FORBIDDEN_MATH_TOKENS = ("__", "import", "eval", "exec", "open", "os.", "sys.", "lambda")


def safe_math(text: str) -> Optional[float]:
    """
    Türkçe veya sembolik matematik ifadelerini AST beyaz listesi ile güvenli hesaplar.

    Örnekler:
        "15 çarpı 24 kaç?" -> 360.0
        "(3,5 + 1,5) * 2" -> 10.0
        "__import__('os').system('dir')" -> None (reddedilir)
    """
    if not text or not text.strip():
        return None

    lowered = text.lower()
    if any(tok in lowered for tok in _FORBIDDEN_MATH_TOKENS):
        return None

    # Türkçe işlem kelimelerini standart operatörlere çevir
    s = lowered.replace(",", ".")
    has_math_word = bool(
        re.search(r"\b(çarpı|kere|bölü|artı|eksi|üssü|üstü|hesapla|kaç eder|kaçtır)\b", s)
    )
    replacements = [
        (r"\bçarpı\b|\bkere\b|\bx\b", "*"),
        (r"\bbölü\b", "/"),
        (r"\bartı\b", "+"),
        (r"\beksi\b", "-"),
        (r"\büssü\b|\büstü\b", "**"),
    ]
    for pattern, repl in replacements:
        s = re.sub(pattern, repl, s)

    # Saat aralıklarını ("03:00-04:00") ve kelimelere bitişik tireleri ("Bilge-embedding-1B", "1-5 yıl") işlem sanma
    s_clean = re.sub(r"\b\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}\b", " ", s)
    s_clean = re.sub(r"[a-zçğıöşü]+-[a-zçğıöşü0-9]+", " ", s_clean)
    if not has_math_word:
        # "1-5 yıl", "3-4 gün" gibi Türkçe aralık ifadelerini çıkarma olarak alma
        s_clean = re.sub(r"\b\d+\s*-\s*\d+\s*(yıl|gün|ay|hafta|saat|kişi|parça|madde|kelime)\b", " ", s_clean)

    # Bağımsız matematiksel alt ifadeleri ayıkla (harflere bitişik olmayan)
    candidates = [
        c.strip()
        for c in re.findall(r"(?<![a-zçğıöşü])[0-9\.\s\+\-\*\/\%\(\)]+(?![a-zçğıöşü])", s_clean)
        if re.search(r"\d", c)
    ]
    if not candidates:
        return None

    expr = max(candidates, key=len).strip()
    if not expr or not re.search(r"\d", expr):
        return None

    # En az bir ikili aritmetik işlem içermeli (**, //, +, -, *, /, % dahil; tekli "-1" reddedilir)
    if not re.search(r"\d\s*(?:\*\*|//|[\+\-\*\/\%])\s*[\(\-\+]?\s*\d", expr):
        return None

    # Açık matematik kelimesi veya *,/,+,% yoksa ve metin çok uzunsa (düz yazı) reddet
    non_space = re.sub(r"\s+", "", s)
    expr_ratio = len(re.sub(r"\s+", "", expr)) / max(1, len(non_space))
    if not has_math_word and not re.search(r"[\*\/\+%]", expr) and expr_ratio < 0.45:
        return None

    try:
        tree = ast.parse(expr, mode="eval")

        def _eval_node(node: ast.AST) -> float:
            if isinstance(node, ast.Expression):
                return _eval_node(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return float(node.value)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                val = _eval_node(node.operand)
                return val if isinstance(node.op, ast.UAdd) else -val
            if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
                return _SAFE_OPS[type(node.op)](
                    _eval_node(node.left), _eval_node(node.right)
                )
            raise ValueError("Desteklenmeyen AST düğümü")

        result = _eval_node(tree)
        if math.isnan(result) or math.isinf(result):
            return None
        return result
    except Exception as exc:
        print(f"[BİLGE DEBUG] [tools:safe_math] İfade değerlendirilemedi ({expr!r}): {exc}", flush=True)
        return None


# Web arama sonuçlarında anlamsız giriş/captcha/çöp metinlerini eleyen filtre
_JUNK_SNIPPET_PATTERNS = (
    "protected by hcaptcha",
    "privacy policy and terms",
    "sign in",
    "log in",
    "cookie policy",
    "enable javascript",
    "accept all cookies",
    "subscribe to continue",
    "403 forbidden",
    "404 not found",
    "access denied",
)

# Sorgudaki sohbet dolgu kalıpları (temiz anahtar kelime çıkarımı için)
_WEB_QUERY_NOISE_RE = re.compile(
    r"\b("
    r"biliyor\s+musun|biliyor\s+musunuz|kısaca\s+anlatır\s+mısın|anlatır\s+mısın|"
    r"açıklar\s+mısın|söyler\s+misin|hakkında\s+bilgi\s+ver|hakkında\s+ne\s+biliyorsun|"
    r"bana\s+anlat|bana\s+söyle|hakkında|kısaca|bana|lütfen|acaba|sence|sizce|"
    r"oyununu|oyunu\s+nedir|oyunu|nedir|kimdir|nerededir|ne\s+demek|nasıl\s+bir"
    r")\b",
    flags=re.IGNORECASE,
)


def build_web_search_query(raw_query: str, history: Optional[List[Dict[str, str]]] = None) -> str:
    """
    Sohbet cümlesini ("LoL oyununu biliyor musun? Kısaca anlatır mısın?") veya
    kısa takip sorularını (Tur 1: "En son çıkan Marvel filmi hangisi?" -> Tur 2: "Dr. Doom değil mi?")
    temiz, yüksek isabetli DuckDuckGo/Wikipedia arama anahtar kelimelerine dönüştürür.
    """
    q = (raw_query or "").strip()

    # Kısa takip sorusunda önceki kullanıcı mesajının ana konusunu birleştir
    if history and len(q) <= 70:
        q_clean_words = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9]+", q)
        if len(q_clean_words) <= 6:
            prev_users = [
                str(m.get("content", "")).strip()
                for m in history
                if m.get("role") == "user" and str(m.get("content", "")).strip()
            ]
            if prev_users:
                prev_q = _WEB_QUERY_NOISE_RE.sub(" ", prev_users[-1])
                prev_q = re.sub(r"[?!.,;:\"'()\[\]]+", " ", prev_q)
                prev_words = [w for w in prev_q.split() if len(w) >= 3][:5]
                if prev_words and not all(w.lower() in q.lower() for w in prev_words[:2]):
                    q = f"{' '.join(prev_words)} {q}"

    # Türkçe kesme eklerini (örn. "CS2'de", "Valorant'taki", "Jett'in", "2026'da") temizle
    q = re.sub(r"['’](?:taki|teki|daki|deki|nin|nın|nun|nün|ten|tan|den|dan|de|da|te|ta|in|ın|un|ün|a|e)\b", "", q, flags=re.IGNORECASE)
    # Yaygın kısaltmaları arama kalitesi için genişlet
    q = re.sub(r"\blol\b", "League of Legends", q, flags=re.IGNORECASE)
    q = re.sub(r"\bcs2\b", "Counter-Strike 2", q, flags=re.IGNORECASE)
    q = re.sub(r"\bgta\b", "Grand Theft Auto", q, flags=re.IGNORECASE)
    # Sohbet dolgu kalıplarını temizle
    raw_low = q.lower()
    wants_fresh_year = bool(
        re.search(
            r"\b(şu\s+anki|şu\s+an|mevcut|güncel|son\s+sezon|final\s+sezon|yeni\s+sezon|başkanı|cumhurbaşkanı|başbakanı|şansölyesi)\b",
            raw_low,
        )
    ) and not re.search(r"\b(?:19|20)\d{2}\b", raw_low)

    q = _WEB_QUERY_NOISE_RE.sub(" ", q)
    q = re.sub(r"\b(değil\s+mi|nelerdir|neler|hangisi|var\s+mı)\b", " ", q, flags=re.IGNORECASE)
    q = re.sub(r"[?!.,;:\"'’()\[\]]+", " ", q)
    words = [
        w
        for w in q.split()
        if len(w) >= 2 or w.isdigit() or w.upper() in {"Q", "W", "E", "R", "C", "X"}
    ]
    cleaned = " ".join(words[:10]).strip()
    if wants_fresh_year and cleaned:
        yr = str(get_tr_now().year)
        if yr not in cleaned:
            cleaned = f"{cleaned} {yr}"
    return cleaned or raw_query.strip()


def _is_quality_snippet(title: str, body: str) -> bool:
    if not body or len(body.strip()) < 35:
        return False
    t_low = title.lower().strip()
    b_low = body.lower()
    if t_low in {"bing", "duckduckgo", "google", "yandex", "yahoo"} or "sign in" in t_low:
        return False
    if any(bad in b_low for bad in _JUNK_SNIPPET_PATTERNS):
        return False
    # Aşırı CJK / Kiril alakasız spam sonuçlarını ele
    non_latin_spam = len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff]", body))
    if non_latin_spam > max(6, int(len(body) * 0.15)):
        return False
    return True


# Yüksek kaliteli bilgi/rehber/wiki alan adları (öncelikli tam içerik çekimi)
_PRIORITY_WEB_DOMAINS = (
    "wikipedia.org",
    "fandom.com",
    "wiki.leagueoflegends.com",
    "leagueoflegends.com",
    "liquipedia.net",
    "u.gg",
    "op.gg",
    "mobafire.com",
    "ign.com",
    "tr.wikipedia.org",
    "bilimteknik.tubitak.gov.tr",
    "evrimagaci.org",
)

# Temizlenecek gürültülü HTML etiketleri ve sınıf/kimlik parçaları
_STRIP_HTML_TAGS = (
    "script", "style", "nav", "header", "footer", "aside", "form",
    "noscript", "svg", "iframe", "button", "input", "select", "figure",
)
_NOISE_CLASS_KEYWORDS = (
    "nav", "menu", "sidebar", "footer", "header", "cookie", "banner",
    "advert", "promo", "popup", "modal", "toc", "breadcrumb", "share", "comment",
)


def extract_clean_html_text(html: str, max_chars: int = 2200) -> str:
    """
    HTML sayfasındaki script/nav/menu/footer/reklam etiketlerini BeautifulSoup ile
    temizler ve ana içerikten (~2000 karakterlik) gerçek okunabilir metni döndürür.
    """
    if not html or not html.strip():
        return ""
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup.find_all(_STRIP_HTML_TAGS):
            tag.decompose()

        for el in list(soup.find_all(True)):
            if not getattr(el, "attrs", None):
                continue
            cls_str = " ".join(el.get("class") or []).lower()
            id_str = str(el.get("id") or "").lower()
            combined = f"{cls_str} {id_str}"
            if any(bad in combined for bad in _NOISE_CLASS_KEYWORDS):
                # Ana içerik kapsayıcısını yanlışlıkla silme
                if el.name not in ("main", "article", "body") and "mw-content" not in combined:
                    el.decompose()

        root = (
            soup.find(id="mw-content-text")
            or soup.find("article")
            or soup.find("main")
            or soup.find(attrs={"role": "main"})
            or soup.body
            or soup
        )

        blocks: List[str] = []
        seen: set[str] = set()
        for node in root.find_all(["h1", "h2", "h3", "p", "li"]):
            txt = re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()
            txt = re.sub(r"\[\d+\]", "", txt).strip()
            if len(txt) < 28 or txt in seen:
                continue
            b_low = txt.lower()
            if any(bad in b_low for bad in _JUNK_SNIPPET_PATTERNS):
                continue
            seen.add(txt)
            blocks.append(txt)
            if sum(len(b) for b in blocks) >= max_chars + 400:
                break

        joined = "\n".join(blocks).strip()
        if not joined:
            joined = re.sub(r"\s+", " ", root.get_text(" ", strip=True)).strip()
        return joined[:max_chars].strip()
    except Exception as exc:
        print(f"[BİLGE DEBUG] [tools:html_clean] BeautifulSoup hatası, regex yedeği kullanılıyor: {exc}", flush=True)
        # BeautifulSoup yoksa veya HTML bozuksa basit etiket temizleme yedeği
        plain = re.sub(r"<(script|style|nav|header|footer)[\s\S]*?</\1>", " ", html, flags=re.IGNORECASE)
        plain = re.sub(r"<[^>]+>", " ", plain)
        plain = re.sub(r"\s+", " ", plain).strip()
        return plain[:max_chars].strip()


async def fetch_webpage_text(url: str, timeout: float = 4.0, max_chars: int = 2200) -> str:
    """
    Verilen URL'nin HTML içeriğini 4 saniye zaman aşımıyla indirir,
    gereksiz menü/script etiketlerinden arındırıp gerçek sayfa metnini döndürür.
    """
    if not url or not url.startswith(("http://", "https://")):
        return ""
    try:
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=True,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36 "
                    "BilgemAI/4.0"
                ),
                "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
            },
        ) as client:
            resp = await client.get(url)
            if resp.status_code != 200:
                return ""
            ctype = (resp.headers.get("content-type") or "").lower()
            if "html" not in ctype and "text" not in ctype:
                return ""
            return extract_clean_html_text(resp.text[:250_000], max_chars=max_chars)
    except Exception as exc:
        print(f"[BİLGE DEBUG] [tools:fetch_webpage] Sayfa okunamadı ({url}): {exc}", flush=True)
        return ""


def _url_priority_score(url: str) -> int:
    """Wiki, Fandom, Wikipedia ve rehber sayfalarına öncelik puanı verir."""
    u = (url or "").lower()
    for idx, dom in enumerate(_PRIORITY_WEB_DOMAINS):
        if dom in u:
            return 100 - idx
    if "wiki" in u or "rehber" in u or "guide" in u:
        return 50
    return 10


def _ddgs_search_sync(query: str, max_results: int = 4) -> List[Dict[str, str]]:
    """
    DuckDuckGo aramasını (`ddgs` öncelikli, yoksa `duckduckgo_search` yedeği)
    `region="tr-tr"` ile thread içinde çalıştırıp başlık, URL ve özet döndürür.
    """
    results: List[Dict[str, str]] = []
    try:
        try:
            from ddgs import DDGS  # type: ignore
        except ImportError:
            from duckduckgo_search import DDGS  # type: ignore

        with DDGS() as ddgs:
            raw_items = ddgs.text(
                query,
                region="tr-tr",
                safesearch="moderate",
                max_results=max_results + 4,
            )
            for item in raw_items or []:
                body = re.sub(r"\s+", " ", (item.get("body") or "")).strip()
                title = re.sub(r"\s+", " ", (item.get("title") or "Web")).strip()
                href = (item.get("href") or item.get("url") or "").strip()
                if _is_quality_snippet(title, body):
                    results.append({"source": f"Web: {title}", "text": body[:600], "url": href})
                    if len(results) >= max_results + 2:
                        break
    except Exception as exc:
        print(f"[BİLGE DEBUG] [tools:ddgs] DuckDuckGo araması başarısız ({query!r}): {exc}", flush=True)
    results.sort(key=lambda r: _url_priority_score(r.get("url", "")), reverse=True)
    return results[:max_results]


async def _wiki_search_async(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """
    Türkçe Wikipedia API üzerinden tam giriş metinlerini (`exintro` + `explaintext`, ~2000 krk)
    ve sayfa bağlantılarını çeker.
    """
    results: List[Dict[str, str]] = []
    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            resp = await client.get(
                "https://tr.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": query,
                    "gsrlimit": max_results,
                    "prop": "extracts|info",
                    "inprop": "url",
                    "exintro": 1,
                    "explaintext": 1,
                    "exchars": 2000,
                    "format": "json",
                    "utf8": 1,
                },
                headers={"User-Agent": "BilgemAI/4.0 (BL237-Final)"},
            )
            if resp.status_code == 200:
                pages = resp.json().get("query", {}).get("pages", {})
                ordered = sorted(pages.values(), key=lambda p: p.get("index", 999))
                for page in ordered:
                    title = (page.get("title") or "Wikipedia").strip()
                    extract = re.sub(r"\s+", " ", (page.get("extract") or "")).strip()
                    url = (page.get("fullurl") or "").strip()
                    if _is_quality_snippet(title, extract) and "anlam ayrımı" not in extract.lower():
                        results.append({"source": f"Wikipedia: {title}", "text": extract[:2000], "url": url})
                        if len(results) >= max_results:
                            break
    except Exception as exc:
        print(f"[BİLGE DEBUG] [tools:wiki] Wikipedia TR araması başarısız ({query!r}): {exc}", flush=True)
    return results


async def web_search_candidates(
    query: str,
    max_results: int = 3,
    history: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, str]]:
    """
    Temizlenmiş anahtar kelimelerle DuckDuckGo (`ddgs`, `region="tr-tr"`) ve
    Türkçe Wikipedia API aramalarını paralel çalıştırır; en alakalı ilk 2 web
    sayfasının (özellikle Wiki/Fandom/rehber sayfaları) gerçek HTML içeriğini
    4 saniye zaman aşımıyla çekip temiz ~2000 karakterlik gerçek metne dönüştürür.
    """
    if not query or not query.strip():
        return []

    search_q = build_web_search_query(query, history=history)
    ddg_task = asyncio.wait_for(
        asyncio.to_thread(_ddgs_search_sync, search_q, max(3, max_results)),
        timeout=4.5,
    )
    wiki_task = _wiki_search_async(search_q, max_results=max_results)

    ddg_res, wiki_res = await asyncio.gather(ddg_task, wiki_task, return_exceptions=True)
    if isinstance(ddg_res, Exception):
        print(f"[BİLGE DEBUG] [tools:web] DDGS görev hatası ({search_q!r}): {ddg_res}", flush=True)
    if isinstance(wiki_res, Exception):
        print(f"[BİLGE DEBUG] [tools:web] Wiki görev hatası ({search_q!r}): {wiki_res}", flush=True)
    ddg_list = ddg_res if isinstance(ddg_res, list) else []
    wiki_list = wiki_res if isinstance(wiki_res, list) else []

    # En alakalı ilk 2 web sayfasının tam içeriğini paralel çek (4 sn timeout)
    scrape_targets = [c for c in ddg_list if c.get("url")][:2]
    scraped_ok = 0
    if scrape_targets:
        scraped_texts = await asyncio.gather(
            *(fetch_webpage_text(c["url"], timeout=4.0, max_chars=2100) for c in scrape_targets),
            return_exceptions=True,
        )
        for cand, full_txt in zip(scrape_targets, scraped_texts):
            if isinstance(full_txt, Exception):
                print(f"[BİLGE DEBUG] [tools:scrape] Hata ({cand.get('url')}): {full_txt}", flush=True)
            elif isinstance(full_txt, str) and len(full_txt) > len(cand["text"]) and _is_quality_snippet(cand["source"], full_txt):
                cand["text"] = full_txt[:2000]
                scraped_ok += 1

    print(
        f"[BİLGE DEBUG] [tools:web] raw_q={query!r} | search_q={search_q!r} | ddg={len(ddg_list)} | wiki={len(wiki_list)} | scraped={scraped_ok}",
        flush=True,
    )
    candidates: List[Dict[str, str]] = []
    for item in wiki_list + ddg_list:
        candidates.append({"source": item["source"], "text": item["text"][:2000]})
    return candidates
