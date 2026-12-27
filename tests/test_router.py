"""Scenario 1: BİLGE-1B 9-Class Intent Router, Confidence Guard, Multi-Intent, Manual Override & Evaluation Metrics."""

from __future__ import annotations

from bilgem_core.router import BilgeIntentRouter


def test_01_nine_class_router_and_evaluation_metrics():
    """Türkçe, İngilizce, yazım hatalı ve kısa mesajlarda 9 sınıf doğrulaması + Accuracy/Precision/Recall/F1 ölçümü."""
    router = BilgeIntentRouter()
    dataset = [
        # 1. Casual Conversation (TR, EN, kısa)
        ("Merhaba, nasılsın?", "casual_conversation", False),
        ("slm", "casual_conversation", False),
        ("Hey, how are you?", "casual_conversation", False),
        # 2. Research & Analysis (TR, EN)
        ("Mikroservis ve monolitik mimariyi avantaj ve dezavantajlarıyla karşılaştır", "research_analysis", False),
        ("Compare transformer and RNN architectures with pros and cons", "research_analysis", False),
        # 3. Coding & Debugging (TR, EN, yazım hatalı 'pyhton')
        ("Pyhton ile asal sayı kontrolü yapan fonksiyon yaz", "coding_debugging", False),
        ("Debug this JavaScript async fetch code", "coding_debugging", False),
        # 4. Document Analysis (TR, EN)
        ("Yüklenen PDF belgesinde yıllık izin kaç gün yazıyor?", "document_analysis", False),
        ("Analyze the uploaded PDF contract risks", "document_analysis", False),
        # 5. Mathematical Reasoning
        ("15 çarpı 24 kaç eder?", "mathematical_reasoning", False),
        ("2x + 6 = 14", "mathematical_reasoning", False),
        # 6. Image Understanding
        ("Bu resimde ne var?", "image_understanding", True),
        ("Describe this image and read OCR text", "image_understanding", True),
        # 7. Image Generation
        ("Bana gün batımında kedi resmi çiz", "image_generation", False),
        ("Generate an image of a futuristic lab", "image_generation", False),
        # 8. Web Research
        ("Bugün dolar kuru ve güncel ekonomi haberleri neler?", "web_research", False),
        ("Search the web for latest AI news", "web_research", False),
        # 9. Date & Time / General Utility
        ("Saat kaç?", "datetime_utility", False),
        ("Bugünden 10 gün sonra hangi tarih?", "datetime_utility", False),
    ]
    metrics = router.evaluate_dataset(dataset)
    assert metrics["accuracy"] >= 0.90, f"Router doğruluğu düşük: {metrics}"
    assert metrics["f1"] >= 0.90, f"Router Macro-F1 düşük: {metrics}"
    assert metrics["misroute_rate"] <= 0.10
    assert metrics["avg_latency_ms"] < 150.0


def test_router_low_confidence_fallback_multi_intent_and_manual_override():
    """Düşük güven -> sohbet fallback; çoklu niyet tespiti; manuel modun otomatik yönlendirmeyi geçmesi."""
    router = BilgeIntentRouter()

    # Düşük güven / anlamsız kısa girdi -> varsayılan genel sohbet
    low_dec = router.route("qwerty zxcvb", manual_mode="Otomatik")
    assert low_dec.intent == "casual_conversation"

    # Çoklu niyet ("Yüklenen PDF belgesini incele ve Python kodu yaz")
    multi_dec = router.route(
        "Yüklenen PDF belgesini incele ve buna göre Python kodu yaz",
        manual_mode="Otomatik",
        has_documents=True,
    )
    all_detected = {multi_dec.intent, *multi_dec.secondary_intents}
    assert "coding_debugging" in all_detected and "document_analysis" in all_detected

    # Manuel mod her zaman otomatik yönlendirmeden önce gelir
    forced = router.route("15 çarpı 24 kaç eder?", manual_mode="Kodlama")
    assert forced.intent == "coding_debugging"
    assert forced.overridden_by_mode == "Kodlama"
    assert forced.confidence == 1.0


def test_personal_and_trick_questions_never_trigger_web_search():
    """'ben kimim', 'adım ne', 'sen kimsin', 'nasılsın', 'selam' gibi ifadeler Araştırma modunda bile web/düşünme çalıştırmamalı."""
    from bilgem_core.router import has_live_web_trigger, is_personal_or_trick_query

    router = BilgeIntentRouter()
    for q in (
        "ben kimim",
        "Ben kimim?",
        "adım ne",
        "sen kimsin",
        "nasılsın",
        "selam",
        "Beni tanıyor musun?",
        "Bana zor bir bilmece sor",
        "1 kg demir mi daha ağır yoksa 1 kg pamuk mu?",
        "Who am I?",
    ):
        assert is_personal_or_trick_query(q) is True, f"Kişisel/tuzak algılanmadı: {q}"
        assert has_live_web_trigger(q) is False
        for mode in ("Otomatik", "Araştırma", "Araştırma & Analiz"):
            dec = router.route(q, manual_mode=mode, use_web=True)
            assert dec.requires_web is False, f"[{mode}] Web araması tetiklenmemeliydi: {q}"
            assert dec.reasoning_level == "low", f"[{mode}] Uzun düşünme açılmamalıydı: {q}"
            assert dec.intent == "casual_conversation"
