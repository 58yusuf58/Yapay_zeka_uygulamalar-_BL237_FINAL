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
except Exception:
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

    # Kelimelere bitişik tireleri (örn. "Bilge-embedding-1B" veya "1-5 yıl") işlem sanma
    s_clean = re.sub(r"[a-zçğıöşü]+-[a-zçğıöşü0-9]+", " ", s)
    if not has_math_word:
        # "1-5 yıl", "3-4 gün" gibi Türkçe aralık ifadelerini çıkarma olarak alma
        s_clean = re.sub(r"\b\d+\s*-\s*\d+\s*(yıl|gün|ay|hafta|saat|kişi|parça)\b", " ", s_clean)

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

    # En az bir ikili aritmetik işlem içermeli (yalnızca "-1" gibi tekli sayı reddedilir)
    if not re.search(r"\d\s*[\+\-\*\/\%]\s*[\(\-\+]?\s*\d", expr):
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
    except Exception:
        return None


def _ddgs_search_sync(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """DuckDuckGo aramasını bloklamadan thread içinde çalıştırmak için yardımcı."""
    results: List[Dict[str, str]] = []
    try:
        from duckduckgo_search import DDGS

        with DDGS() as ddgs:
            for item in ddgs.text(query, region="tr-tr", max_results=max_results):
                body = (item.get("body") or "").strip()
                title = (item.get("title") or "Web").strip()
                # Anlamsız arama motoru anasayfa/yönlendirme çöplerini (örn. "Bing") filtrele
                if body and len(body) >= 25 and title.lower() not in {"bing", "duckduckgo", "google"}:
                    results.append({"source": f"Web: {title}", "text": body})
    except Exception:
        pass
    return results


async def web_search_candidates(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """
    Türkçe Wikipedia API ve DuckDuckGo üzerinden asenkron kaynak adayları toplar.
    Ağ hatalarında sistemi çökertmeden boş liste döner.
    """
    candidates: List[Dict[str, str]] = []
    if not query or not query.strip():
        return candidates

    # 1) Türkçe Wikipedia API (düşük gecikmeli ve kararlı)
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(
                "https://tr.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": max_results,
                    "format": "json",
                    "utf8": 1,
                },
                headers={"User-Agent": "BilgemAI/3.0 (BL237-Final)"},
            )
            if resp.status_code == 200:
                items = resp.json().get("query", {}).get("search", [])
                for item in items:
                    snippet = re.sub(r"<[^>]+>", "", item.get("snippet", "")).strip()
                    title = (item.get("title") or "Wikipedia").strip()
                    if snippet:
                        candidates.append(
                            {"source": f"Wikipedia: {title}", "text": snippet}
                        )
    except Exception:
        pass

    # 2) DuckDuckGo yedek web araması (Wikipedia yeterli sonuç vermezse veya ek bağlam için)
    if len(candidates) < max_results:
        try:
            ddg_hits = await asyncio.wait_for(
                asyncio.to_thread(_ddgs_search_sync, query, max_results),
                timeout=5.0,
            )
            candidates.extend(ddg_hits)
        except Exception:
            pass

    return candidates
