"""Scenario 11: BİLGE-Ground Check Claim Extraction, Verification, Numerical Penalty & Disclaimer."""

from __future__ import annotations

from bilgem_core.ground_check import BilgeGroundChecker
from bilgem_core.schemas import SearchResult


def test_11_ground_check_supported_vs_hallucinated_claims():
    """Kaynakla uyumlu yanıt yüksek destek, uydurma/sayısal çelişkili yanıt düşük destek ve uyarı üretmeli."""
    checker = BilgeGroundChecker()
    sources = [
        SearchResult(
            chunk_id="is#p1#1",
            source="is_hukuku.pdf",
            page=1,
            text="4857 sayılı İş Kanunu'na göre 1 yıldan 5 yıla kadar çalışan işçinin yıllık ücretli izin süresi en az 14 gündür.",
            score=0.88,
            semantic_score=0.85,
            keyword_score=0.92,
        ),
        SearchResult(
            chunk_id="sag#p2#2",
            source="saglik.pdf",
            page=2,
            text="Tetanoz aşısı yaklaşık 10 yıl koruma sağlar ve süre bitiminde hatırlatma dozu önerilir.",
            score=0.81,
            semantic_score=0.80,
            keyword_score=0.84,
        ),
    ]

    grounded_answer = (
        "4857 sayılı İş Kanunu'na göre 1 yıldan 5 yıla kadar çalışan işçinin yıllık ücretli izin süresi en az 14 gündür. "
        "Tetanoz aşısı yaklaşık 10 yıl boyunca koruma sağlar ve süre dolunca hatırlatma dozu önerilir."
    )
    rep_good = checker.verify(grounded_answer, sources)
    assert rep_good.total_claims == 2
    assert rep_good.supported_count >= 2
    assert rep_good.unsupported_count == 0
    assert rep_good.support_ratio_pct >= 80.0
    assert rep_good.needs_regeneration is False

    hallucinated_answer = (
        "Mars gezegenindeki koloni yasalarına göre astronotlara yılda 99 gün uzay izni verilmektedir. "
        "Satürn halkaları saf elmastan oluştuğu için 2085 yılında madencilik başlayacaktır."
    )
    rep_bad = checker.verify(hallucinated_answer, sources)
    assert rep_bad.unsupported_count >= 2
    assert rep_bad.support_ratio_pct < 40.0
    assert rep_bad.needs_regeneration is True

    formatted = checker.format_report_block(rep_good)
    assert "BİLGE-GROUND CHECK" in formatted
    assert "Kaynak desteği:" in formatted
    assert "Desteklenen iddialar:" in formatted
    assert "kalibre edilmiş kesin doğruluk olasılığı değildir" in formatted

    # Olumsuzlama çelişkisi uyarısı ve ondalık sayı doğrulaması
    neg_answer = "4857 sayılı İş Kanunu'na göre 1 yıldan 5 yıla kadar çalışan işçinin yıllık ücretli izin süresi 14 gün değildir."
    rep_neg = checker.verify(neg_answer, sources)
    assert rep_neg.negation_warnings >= 1
    assert "Olumsuzlama uyarısı:" in checker.format_report_block(rep_neg)
