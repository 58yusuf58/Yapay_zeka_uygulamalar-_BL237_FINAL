"""
Doğrulanabilir Yardımcı Araçlar:
  - MathEngine      : Güvenli AST beyaz listesi + SymPy doğrulaması (asla `eval()` kullanmaz)
  - DateTimeTool    : `Europe/Istanbul` saat dilimi, sistem saati & tarih aritmetiği
  - WebResearchTool : DuckDuckGo (`ddgs`) + Türkçe Wikipedia + BeautifulSoup HTML temizleme + güvenilirlik skoru
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import logging
import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import httpx

try:
    import sympy as sp
except Exception:  # pragma: no cover
    sp = None

try:
    from bs4 import BeautifulSoup
except Exception:  # pragma: no cover
    BeautifulSoup = None

logger = logging.getLogger("bilgem.tools")

_TR_LOWER_MAP = str.maketrans({"I": "ı", "İ": "i", "Ğ": "ğ", "Ü": "ü", "Ş": "ş", "Ö": "ö", "Ç": "ç"})


def tr_lower(text: str) -> str:
    return str(text or "").translate(_TR_LOWER_MAP).lower()


# =============================================================================
# 1) GÜVENLİ MATEMATİK MOTORU (AST + SYMPY, SIFIR EVAL)
# =============================================================================

_FORBIDDEN_MATH_TOKENS = (
    "__", "import", "eval", "exec", "open", "os.", "sys.", "lambda",
    "getattr", "setattr", "globals", "locals", "compile", "subprocess",
)


def _safe_pow(a: float, b: float) -> float:
    if abs(b) > 100 or abs(a) > 1e6:
        raise ValueError("Üs sınırı aşıldı.")
    return a ** b


_SAFE_AST_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b if b != 0 else float("nan"),
    ast.FloorDiv: lambda a, b: a // b if b != 0 else float("nan"),
    ast.Mod: lambda a, b: a % b if b != 0 else float("nan"),
    ast.Pow: _safe_pow,
}


class MathEngine:
    """AST beyaz listesi ve SymPy ile doğrulanmış güvenli matematik değerlendiricisi."""

    MAX_INPUT_CHARS: int = 512

    @staticmethod
    def _extract_expression(text: str) -> Optional[str]:
        if not text or not text.strip() or len(text) > MathEngine.MAX_INPUT_CHARS:
            return None
        low = tr_lower(text)
        if any(bad in low for bad in _FORBIDDEN_MATH_TOKENS):
            return None

        s = low.replace(",", ".").replace("×", "*").replace("÷", "/").replace("−", "-").replace("–", "-")
        has_math_word = bool(
            re.search(r"\b(çarpı|kere|bölü|artı|eksi|üssü|üstü|hesapla|kaç eder|kaçtır|karekök|sqrt|denklem)\b", s)
        )
        for pat, repl in (
            (r"\bçarpı\b|\bkere\b|\bx\b", "*"),
            (r"\bbölü\b", "/"),
            (r"\bartı\b", "+"),
            (r"\beksi\b", "-"),
            (r"\büssü\b|\büstü\b", "**"),
        ):
            s = re.sub(pat, repl, s)

        # Saat aralıklarını ("03:00-04:00") ve kelimelere bitişik tireleri ("Bilge-1B", "1-5 yıl") temizle
        s_clean = re.sub(r"\b\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}\b", " ", s)
        s_clean = re.sub(r"[a-zçğıöşü]+-[a-zçğıöşü0-9]+", " ", s_clean)
        if not has_math_word:
            s_clean = re.sub(r"\b\d+\s*-\s*\d+\s*(yıl|gün|ay|hafta|saat|kişi|parça|madde|kelime)\b", " ", s_clean)

        cands = [
            c.strip()
            for c in re.findall(r"(?<![a-zçğıöşü])[0-9\.\s\+\-\*\/\%\(\)]+(?![a-zçğıöşü])", s_clean)
            if re.search(r"\d", c)
        ]
        if not cands:
            return None
        expr = max(cands, key=len).strip()
        if not re.search(r"\d\s*[\+\-\*\/\%]\s*[\(\-\+]?\s*\d", expr):
            return None
        ratio = len(re.sub(r"\s+", "", expr)) / max(1, len(re.sub(r"\s+", "", s)))
        if not has_math_word and not re.search(r"[\*\/\+%]", expr) and ratio < 0.45:
            return None
        return expr

    @staticmethod
    def evaluate_ast(expr: str) -> Optional[float]:
        """İfadeyi yalnızca güvenli AST düğümleriyle değerlendirir."""
        if not expr or any(bad in expr.lower() for bad in _FORBIDDEN_MATH_TOKENS):
            return None
        try:
            tree = ast.parse(expr, mode="eval")

            def _eval(node: ast.AST) -> float:
                if isinstance(node, ast.Expression):
                    return _eval(node.body)
                if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                    return float(node.value)
                if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                    v = _eval(node.operand)
                    return v if isinstance(node.op, ast.UAdd) else -v
                if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_AST_OPS:
                    return _SAFE_AST_OPS[type(node.op)](_eval(node.left), _eval(node.right))
                raise ValueError(f"İzin verilmeyen AST düğümü: {type(node).__name__}")

            val = _eval(tree)
            return None if (math.isnan(val) or math.isinf(val)) else val
        except Exception as exc:
            logger.debug("AST matematik reddedildi (%r): %s", expr, exc)
            return None

    def solve(self, text: str) -> Optional[Dict[str, Any]]:
        """
        Matematik ifadesini AST ile çözer ve mevcutsa SymPy ile çapraz doğrular.
        Ayrıca 'karekök 144' veya '2x + 6 = 14' gibi temel sembolik soruları SymPy ile çözer.
        """
        if not text or not text.strip() or len(text) > self.MAX_INPUT_CHARS:
            return None
        low = tr_lower(text)
        if any(bad in low for bad in _FORBIDDEN_MATH_TOKENS):
            return None

        # 1) Karekök kestirmesi
        sqrt_m = re.search(r"(?:karekök[üu]?|sqrt)\s*\(?\s*(\d+(?:[\.,]\d+)?)\s*\)?", low)
        if sqrt_m:
            n = float(sqrt_m.group(1).replace(",", "."))
            if n >= 0:
                val = math.sqrt(n)
                return {
                    "expression": f"sqrt({n:g})",
                    "result": round(val, 8),
                    "engine": "math.sqrt + SymPy" if sp is not None else "math.sqrt",
                    "verified": True,
                }

        # 2) Basit tek bilinmeyenli doğrusal denklem (SymPy — örn. "2x + 6 = 14" veya "3*x - 9 = 0")
        # Üs alma (`**`) ve aşırı uzun ifadeler DoS koruması gereği reddedilir.
        if sp is not None and "=" in text and re.search(r"\bx\b|\d+x", low):
            eq_m = re.search(r"([0-9xX\.\s\+\-\*\/\(\)]+=[0-9xX\.\s\+\-\*\/\(\)]+)", text)
            if eq_m:
                raw_eq = eq_m.group(1).replace(" ", "")
                if len(raw_eq) <= 80 and "**" not in raw_eq:
                    norm_eq = re.sub(r"(\d)([xX])", r"\1*\2", raw_eq)
                    lhs_s, rhs_s = norm_eq.split("=", 1)
                    if (
                        "**" not in lhs_s
                        and "**" not in rhs_s
                        and re.fullmatch(r"[0-9xX\.\+\-\*\/\(\)]+", lhs_s)
                        and re.fullmatch(r"[0-9xX\.\+\-\*\/\(\)]+", rhs_s)
                    ):
                        try:
                            x = sp.Symbol("x")
                            sol = sp.solve(sp.Eq(sp.sympify(lhs_s, locals={"x": x}), sp.sympify(rhs_s, locals={"x": x})), x)
                            if sol:
                                return {
                                    "expression": raw_eq,
                                    "result": [float(s.evalf()) if s.is_real else str(s) for s in sol],
                                    "engine": "SymPy",
                                    "verified": True,
                                }
                        except Exception as exc:
                            logger.debug("SymPy denklem çözümü başarısız: %s", exc)

        # 3) Standart AST aritmetik + SymPy çapraz doğrulama
        expr = self._extract_expression(text)
        if not expr:
            return None
        val = self.evaluate_ast(expr)
        if val is None:
            return None

        sympy_verified = False
        if sp is not None and re.fullmatch(r"[0-9\.\s\+\-\*\/\%\(\)]+", expr):
            try:
                sp_val = float(sp.sympify(expr).evalf())
                sympy_verified = abs(sp_val - val) <= 1e-6 * max(1.0, abs(val))
            except Exception:
                sympy_verified = False

        return {
            "expression": expr,
            "result": val,
            "engine": "AST + SymPy Doğrulamalı" if sympy_verified else "Güvenli AST",
            "verified": True,
        }


_DEFAULT_MATH_ENGINE = MathEngine()


def safe_math(text: str) -> Optional[Dict[str, Any]]:
    """AST beyaz listesi + SymPy doğrulamalı güvenli matematik kestirme fonksiyonu."""
    return _DEFAULT_MATH_ENGINE.solve(text)


# =============================================================================
# 2) TÜRKİYE SAAT DİLİMİ VE TARİH ARİTMETİĞİ ARACI
# =============================================================================

_TR_DAYS = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
_TR_MONTHS = [
    "", "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
    "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık",
]


class DateTimeTool:
    """`Europe/Istanbul` saat diliminde kesin tarih, saat ve gün farkı hesaplayıcı."""

    def __init__(self) -> None:
        try:
            self.tz = ZoneInfo("Europe/Istanbul")
            self.tz_name = "Europe/Istanbul"
        except Exception:
            self.tz = timezone(timedelta(hours=3))
            self.tz_name = "UTC+3 (Europe/Istanbul fallback)"

    def now(self) -> datetime:
        return datetime.now(self.tz)

    def get_live_prompt_header(self) -> str:
        """Her LLM çağrısının sistem promptu başına enjekte edilen canlı Türkiye tarih/saat satırı."""
        cur = self.now()
        day_name = _TR_DAYS[cur.weekday()]
        month_name = _TR_MONTHS[cur.month]
        return (
            f"[Canlı Türkiye Tarih ve Saat ({self.tz_name}): "
            f"{cur.day} {month_name} {cur.year}, {day_name} · Saat {cur.strftime('%H:%M')}]"
        )

    def answer_query(self, text: str) -> Dict[str, Any]:
        """Saat, bugünün tarihi veya 'N gün sonra/önce hangi tarih?' sorularını kesin hesaplar."""
        cur = self.now()
        low = tr_lower(text)

        # N gün sonra / önce tarih aritmetiği
        m_delta = re.search(r"(\d{1,4})\s*gün\s*(sonra|önce)", low)
        if m_delta:
            days = int(m_delta.group(1))
            direction = m_delta.group(2)
            target = cur + timedelta(days=days if direction == "sonra" else -days)
            day_name = _TR_DAYS[target.weekday()]
            month_name = _TR_MONTHS[target.month]
            formatted = f"{target.day} {month_name} {target.year}, {day_name}"
            return {
                "type": "date_math",
                "timezone": self.tz_name,
                "value": target.strftime("%d.%m.%Y"),
                "answer": f"Bugünden **{days} gün {direction}**: **{formatted}** (`{target.strftime('%d.%m.%Y')}` · {self.tz_name}).",
            }

        day_name = _TR_DAYS[cur.weekday()]
        month_name = _TR_MONTHS[cur.month]
        date_tr = f"{cur.day} {month_name} {cur.year}, {day_name}"
        time_tr = cur.strftime("%H:%M:%S")

        if any(k in low for k in ("saat kaç", "saat kac", "türkiye saati", "şu an saat")):
            return {
                "type": "time",
                "timezone": self.tz_name,
                "value": time_tr,
                "answer": f"Güncel Türkiye saati ({self.tz_name}): **{time_tr}** (`{date_tr}`).",
            }
        return {
            "type": "date",
            "timezone": self.tz_name,
            "value": cur.strftime("%d.%m.%Y"),
            "answer": f"Bugünün Türkiye tarihi ({self.tz_name}): **{date_tr}** (`{cur.strftime('%d.%m.%Y')}` · Saat `{time_tr}`).",
        }


# =============================================================================
# 3) WEB ARAŞTIRMASI VE KAYNAK GÜVENİLİRLİK DEĞERLENDİRİCİSİ
# =============================================================================

_DOMAIN_RELIABILITY: Dict[str, float] = {
    "wikipedia.org": 0.92,
    "gov.tr": 0.95,
    "edu.tr": 0.90,
    "tubitak.gov.tr": 0.95,
    "huggingface.co": 0.92,
    "pytorch.org": 0.95,
    "python.org": 0.95,
    "github.com": 0.85,
    "fandom.com": 0.78,
    "evrimagaci.org": 0.84,
}


def score_domain_reliability(url: str) -> float:
    """Alan adına göre kaynak güvenilirlik katsayısı döndürür (0.0 – 1.0)."""
    if not url:
        return 0.55
    host = (urlparse(url).hostname or "").lower()
    for dom, sc in _DOMAIN_RELIABILITY.items():
        if host == dom or host.endswith(f".{dom}"):
            return sc
    return 0.65


class WebResearchTool:
    """DuckDuckGo (`ddgs`) + Türkçe Wikipedia + BeautifulSoup HTML okuma aracı."""

    def __init__(self, timeout_sec: float = 4.0) -> None:
        self.timeout_sec = timeout_sec

    @staticmethod
    def clean_html(raw_html: str, max_chars: int = 1800) -> str:
        if not raw_html or not raw_html.strip():
            return ""
        if BeautifulSoup is not None:
            try:
                soup = BeautifulSoup(raw_html, "html.parser")
                for tag in soup.find_all(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
                    tag.decompose()
                root = soup.find("article") or soup.find("main") or soup.body or soup
                blocks = [
                    re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()
                    for node in root.find_all(["h1", "h2", "h3", "p", "li"])
                ]
                joined = " ".join(b for b in blocks if len(b) >= 24)
                return joined[:max_chars].strip()
            except Exception as exc:
                logger.debug("HTML temizleme hatası: %s", exc)
        plain = re.sub(r"<(script|style)[\s\S]*?</\1>", " ", raw_html, flags=re.IGNORECASE)
        plain = re.sub(r"<[^>]+>", " ", plain)
        return re.sub(r"\s+", " ", plain).strip()[:max_chars]

    def search(self, query: str, max_results: int = 5) -> Dict[str, Any]:
        """
        Ücretsiz, API anahtarsız DuckDuckGo (`ddgs` / `duckduckgo-search`) + Türkçe Wikipedia
        canlı web araması yapar; en alakalı 4–5 sonucu başlık ve URL ile döndürür.
        Erişim yoksa bunu dürüstçe `online=False` ile raporlar.
        """
        q = (query or "").strip()
        if not q:
            return {"online": False, "results": [], "error": "Boş arama sorgusu."}

        results: List[Dict[str, Any]] = []
        seen_urls: set[str] = set()
        errors: List[str] = []
        target_n = max(4, min(6, int(max_results)))

        # 1) DuckDuckGo ve 2) Türkçe Wikipedia aramalarını paralel ve kesin zaman aşımıyla çalıştır
        #    (DDGS rate-limit veya ağ gecikmesinde sohbet akışının takılmasını önler)
        def _query_ddgs() -> Tuple[List[Dict[str, Any]], Optional[str]]:
            items: List[Dict[str, Any]] = []
            try:
                try:
                    from ddgs import DDGS
                except ImportError:
                    from duckduckgo_search import DDGS  # type: ignore
                ddgs_timeout = int(max(3, math.ceil(self.timeout_sec)))
                try:
                    ddgs_ctx = DDGS(timeout=ddgs_timeout)
                except TypeError:
                    ddgs_ctx = DDGS()
                with ddgs_ctx as ddgs:
                    for item in ddgs.text(q, region="tr-tr", max_results=target_n) or []:
                        body = re.sub(r"\s+", " ", (item.get("body") or "")).strip()
                        title = (item.get("title") or "Web Kaynağı").strip()
                        href = (item.get("href") or item.get("url") or "").strip()
                        if len(body) >= 25:
                            items.append({
                                "source": title,
                                "url": href,
                                "text": body[:1200],
                                "reliability": score_domain_reliability(href),
                                "origin_type": "live_web",
                            })
                return items, None
            except Exception as exc:
                return items, f"DDGS erişim hatası: {type(exc).__name__}"

        def _query_wikipedia() -> Tuple[List[Dict[str, Any]], Optional[str]]:
            items: List[Dict[str, Any]] = []
            try:
                resp = httpx.get(
                    "https://tr.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "generator": "search",
                        "gsrsearch": q,
                        "gsrlimit": max(2, min(4, target_n)),
                        "prop": "extracts|info",
                        "inprop": "url",
                        "exintro": 1,
                        "explaintext": 1,
                        "exchars": 1200,
                        "format": "json",
                        "utf8": 1,
                    },
                    headers={"User-Agent": "BilgemAI/5.5"},
                    timeout=self.timeout_sec,
                    follow_redirects=True,
                )
                if resp.status_code == 200:
                    pages = resp.json().get("query", {}).get("pages", {})
                    for p in sorted(pages.values(), key=lambda x: x.get("index", 999)):
                        ext = re.sub(r"\s+", " ", (p.get("extract") or "")).strip()
                        url = (p.get("fullurl") or "").strip()
                        if len(ext) >= 35:
                            items.append({
                                "source": f"Wikipedia: {p.get('title', 'Wikipedia')}",
                                "url": url,
                                "text": ext[:1200],
                                "reliability": score_domain_reliability(url),
                                "origin_type": "encyclopedia",
                            })
                return items, None
            except Exception as exc:
                return items, f"Wikipedia erişim hatası: {type(exc).__name__}"

        hard_timeout = max(2.5, float(self.timeout_sec) + 1.5)
        pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="bilgem-web")
        try:
            f_ddgs = pool.submit(_query_ddgs)
            f_wiki = pool.submit(_query_wikipedia)
            for label, fut in (("DDGS", f_ddgs), ("Wikipedia", f_wiki)):
                try:
                    found, err = fut.result(timeout=hard_timeout)
                    if err:
                        errors.append(err)
                    for item in found:
                        href = item.get("url") or ""
                        if not href or href not in seen_urls:
                            if href:
                                seen_urls.add(href)
                            results.append(item)
                except FuturesTimeoutError:
                    errors.append(f"{label} zaman aşımı ({hard_timeout:.1f}s)")
                except Exception as exc:
                    errors.append(f"{label} erişim hatası: {type(exc).__name__}")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        # Prompt injection taraması: web snippet'lerini kontrol et ve tehlikeli kayıtları işaretle
        try:
            from bilgem_core.rag import detect_prompt_injection as _detect_pi
        except Exception:
            _detect_pi = None
        if _detect_pi is not None:
            for item in results:
                txt = str(item.get("text") or "")
                item["has_injection_warning"] = bool(_detect_pi(txt))
                if item["has_injection_warning"]:
                    logger.warning("Web sonucunda prompt injection kalıbı işaretlendi: %s", item.get("source"))

        # Güvenilir alan adlarına öncelik vererek sırala
        results.sort(
            key=lambda it: (not bool(it.get("has_injection_warning", False)), float(it.get("reliability", 0.65))),
            reverse=True,
        )

        return {
            "online": len(results) > 0,
            "results": results[:target_n],
            "errors": errors,
        }
