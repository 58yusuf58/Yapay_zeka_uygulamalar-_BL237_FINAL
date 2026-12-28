"""Scenarios 12, 13 & 14: Safe AST+SymPy Math, Europe/Istanbul DateTime & Web Research Reliability."""

from __future__ import annotations

from datetime import timedelta

from bilgem_core.tools import DateTimeTool, MathEngine, WebResearchTool, score_domain_reliability


def test_12_safe_ast_and_sympy_math_blocks_injection():
    """AST + SymPy matematik çözümü ve kod enjeksiyonu reddi."""
    engine = MathEngine()

    r1 = engine.solve("15 çarpı 24 kaç eder?")
    assert r1 is not None and r1["result"] == 360.0 and r1["verified"] is True

    r2 = engine.solve("(12,5 + 7,5) * 4")
    assert r2 is not None and r2["result"] == 80.0

    r3 = engine.solve("Karekök 144 kaçtır?")
    assert r3 is not None and r3["result"] == 12.0

    r4 = engine.solve("2x + 6 = 14 denklemini çöz")
    assert r4 is not None and r4["result"] == [4.0]

    # Saat aralığı, kod enjeksiyonu ve SymPy üs/uzunluk DoS girişimleri reddedilmeli
    assert engine.solve("Sunucu bakımı 03:00-04:00 arası yapılacak") is None
    assert engine.solve("__import__('os').system('dir')") is None
    assert engine.solve("eval('2+2')") is None
    assert engine.solve("9**9**9 + x = 1") is None
    assert engine.solve("x**999999 = 1") is None


def test_13_datetime_europe_istanbul_and_date_arithmetic():
    """Europe/Istanbul saat dilimi, bugünün tarihi ve N gün sonra/önce hesaplaması."""
    dt = DateTimeTool()
    now = dt.now()
    assert now.utcoffset() == timedelta(hours=3)

    t_res = dt.answer_query("Şu an Türkiye saati kaç?")
    assert t_res["type"] == "time" and ":" in t_res["value"]

    d_res = dt.answer_query("Bugünün tarihi nedir?")
    assert d_res["type"] == "date" and "." in d_res["value"]

    m_res = dt.answer_query("Bugünden 10 gün sonra hangi tarih?")
    expected = (now + timedelta(days=10)).strftime("%d.%m.%Y")
    assert m_res["type"] == "date_math" and m_res["value"] == expected


def test_14_web_html_cleaning_reliability_and_offline_honesty():
    """HTML temizleme, güvenilirlik puanlama ve erişim yokken dürüst offline davranışı."""
    html = (
        "<html><head><script>evil()</script><style>body{}</style></head>"
        "<body><nav>Menü</nav><article><h1>BİLGEM AI</h1>"
        "<p>TÜBİTAK BİLGEM tarafından geliştirilen Bilge-embedding-1B Türkçe RAG modeli.</p>"
        "</article><footer>Telif 2026</footer></body></html>"
    )
    cleaned = WebResearchTool.clean_html(html)
    assert "Bilge-embedding-1B" in cleaned
    assert "evil()" not in cleaned and "Telif 2026" not in cleaned

    assert score_domain_reliability("https://tr.wikipedia.org/wiki/Yapay_zeka") >= 0.90
    assert score_domain_reliability("https://example-random-blog.xyz/post") < 0.80

    # Boş sorgu dürüstçe online=False döner
    tool = WebResearchTool(timeout_sec=1.0)
    empty_res = tool.search("")
    assert empty_res["online"] is False and empty_res["results"] == []
