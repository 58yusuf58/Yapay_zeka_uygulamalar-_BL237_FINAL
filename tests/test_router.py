"""
Yazılım Birim & Güvenlik Testleri (Mock / CI — Model Başarısı Değildir):
BilgeIntentRouter saf kosinüs benzerliği sözleşmesi, yapısal/deterministik durumlar,
sıfır regex-boost denetimi ve kişisel/tuzak soru web koruması.

NOT: Gerçek `BILGEM-AI/Bilge-embedding-1B` niyet sınıflandırma doğruluğu bu CPU birim testleriyle
değil, Google Colab GPU üzerinde `tests/run_real_colab_benchmark.py` ile ölçülür.
"""

from __future__ import annotations

from pathlib import Path

import torch

from bilgem_core.router import (
    BilgeIntentRouter,
    INTENT_PROTOTYPES,
    has_live_web_trigger,
    is_direct_datetime_query,
    is_personal_or_trick_query,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _ControlledOrthogonalEmbedder:
    """
    Yalnızca birim testi için deterministik vektör sözleşmesi:
    Router'ın hiçbir regex skor eklemesi olmadan yalnızca kosinüs benzerliği argmax'ı ile
    karar verdiğini doğrulamak için 9 sınıfa ortogonal vektörler atar.
    """

    def __init__(self) -> None:
        self._labels = list(INTENT_PROTOTYPES.keys())
        self._dim = len(self._labels)
        self._proto_map: dict[str, int] = {}
        for idx, lbl in enumerate(self._labels):
            for p in INTENT_PROTOTYPES[lbl]:
                self._proto_map[p] = idx

    def _vec(self, text: str) -> torch.Tensor:
        v = torch.zeros(self._dim, dtype=torch.float32)
        if text in self._proto_map:
            v[self._proto_map[text]] = 1.0
            return v
        # Test girdisi "CLS::<label>" etiketiyle hedef sınıf vektörünü taşır (sıfır kelime eşleştirme)
        if text.startswith("CLS::"):
            target = text.split("CLS::", 1)[1].strip()
            if target in self._labels:
                v[self._labels.index(target)] = 1.0
                return v
        return v

    def encode_query(self, texts, convert_to_tensor: bool = True, normalize_embeddings: bool = True, **kwargs):
        return torch.stack([self._vec(t) for t in texts])

    def encode_document(self, texts, convert_to_tensor: bool = True, normalize_embeddings: bool = True, **kwargs):
        return self.encode_query(texts, convert_to_tensor, normalize_embeddings)

    @staticmethod
    def similarity(q_emb: torch.Tensor, d_emb: torch.Tensor) -> torch.Tensor:
        return q_emb @ d_emb.T


def test_01_no_hardcoded_regex_shortcuts_and_pure_cosine_contract():
    """Router'da test cümlesi ezberi/yapay regex boost bulunmamalı; saf kosinüs argmax sözleşmesi çalışmalı."""
    router_src = (PROJECT_ROOT / "bilgem_core" / "router.py").read_text(encoding="utf-8").lower()
    assert not hasattr(BilgeIntentRouter, "_detect_signals"), "_detect_signals yapay regex boost metodu kaldırılmış olmalı!"
    for forbidden in ("valorant", "sova", "marvel", "pyhton", "saglik rehberi", "is hukuku"):
        assert forbidden not in router_src, f"bilgem_core/router.py içinde ezber test kelimesi bulundu: {forbidden!r}"

    # Kontrollü ortogonal embedder ile 9 sınıfın tamamında saf kosinüs argmax ve metrik şeması doğrulaması
    router = BilgeIntentRouter(embedder=_ControlledOrthogonalEmbedder())
    samples = [(f"CLS::{lbl}", lbl, False) for lbl in INTENT_PROTOTYPES.keys()]
    metrics = router.evaluate_dataset(samples, pure_semantic=True)
    assert metrics["total"] == 9
    assert metrics["correct"] == 9
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["misroute_rate"] == 0.0
    assert isinstance(metrics["confusion"], dict) and len(metrics["confusion"]) == 9


def test_router_structural_overrides_and_low_confidence_fallback():
    """Yalnızca yapısal/deterministik durumlar (manuel mod, yüklenen görsel, AST+SymPy matematik, belge) ve düşük güven koruması."""
    router = BilgeIntentRouter()

    # 1) Düşük güven / anlamsız girdi -> varsayılan genel sohbet
    low_dec = router.route("qwerty zxcvb", manual_mode="Otomatik")
    assert low_dec.intent == "casual_conversation"

    # 2) Yapısal: Manuel mod seçimi her zaman otomatik yönlendirmenin önündedir
    forced = router.route("15 çarpı 24 kaç eder?", manual_mode="Kodlama")
    assert forced.intent == "coding_debugging"
    assert forced.overridden_by_mode == "Kodlama"
    assert forced.confidence == 1.0

    # 3) Yapısal: Kullanıcı görsel dosyası yüklediyse deterministik Görsel İnceleme
    img_dec = router.route("Bunu açıklar mısın?", manual_mode="Otomatik", has_image=True)
    assert img_dec.intent == "image_understanding"
    assert img_dec.requires_vision is True
    assert img_dec.confidence == 1.0

    # 4) Deterministik: Kesin matematik operatörü / denklemi AST+SymPy ile yakalanır
    math_dec1 = router.route("15 çarpı 24 kaç eder?", manual_mode="Otomatik")
    math_dec2 = router.route("2x + 6 = 14", manual_mode="Otomatik")
    assert math_dec1.intent == "mathematical_reasoning" and math_dec1.requires_math is True
    assert math_dec2.intent == "mathematical_reasoning" and math_dec2.requires_math is True

    # 5) Yapısal: Oturumda belge yüklüyse belge analiz sorusu RAG'ı etkinleştirir
    doc_dec = router.route(
        "Yüklenen PDF belgesindeki temel şartlar ve süreler nelerdir?",
        manual_mode="Otomatik",
        has_documents=True,
    )
    assert doc_dec.requires_rag is True


def test_personal_and_trick_questions_never_trigger_web_search():
    """'ben kimim', 'adım ne', 'sen kimsin', 'nasılsın', 'selam' gibi ifadeler Araştırma modunda bile web/düşünme çalıştırmamalı."""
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


def test_real_gpu_benchmark_enforces_zero_mock_and_unseen_datasets():
    """Gerçek GPU benchmark betiği CUDA yoksa Blake2b fallback'e düşmeden açık hata vermeli ve veri setleri >=20 görülmemiş örnek içermeli."""
    import pytest
    from unittest import mock
    import tests.run_real_colab_benchmark as bench

    # Veri seti bütünlüğü: >= 20 belge, >= 20 görülmemiş retrieval sorgusu, >= 20 görülmemiş router cümlesi
    assert len(bench.TURKISH_CORPUS) >= 20
    assert len(bench.RETRIEVAL_QUERIES) >= 20
    assert len(bench.UNSEEN_ROUTER_QUERIES) >= 20

    # Router benchmark cümleleri INTENT_PROTOTYPES ile örtüşmemeli (tamamen görülmemiş olmalı)
    proto_norm = {p.strip().lower() for plist in INTENT_PROTOTYPES.values() for p in plist}
    for q_txt, _lbl in bench.UNSEEN_ROUTER_QUERIES:
        assert q_txt.strip().lower() not in proto_norm, f"Router benchmark cümlesi prototipte geçiyor: {q_txt}"

    # Sıfır Mock Kuralı: CUDA yokken LocalBilgeEmbedder'a düşmemeli, açık RuntimeError fırlatmalı
    with mock.patch("torch.cuda.is_available", return_value=False):
        with pytest.raises(RuntimeError, match="SIFIR MOCK KURALI"):
            bench.require_real_cuda_and_bilge()


def test_datetime_shortcut_guards_actions_alarms_and_midword_trim():
    """Sabit tarih/saat kısayolu yalnızca açık saat/tarih sorularında çalışmalı; alarm/ayar/bildirim isteklerini yakalamamalı."""
    from bilgem_core.engine import _trim_midword_truncation

    class _AlwaysDatetimeEmbedder(_ControlledOrthogonalEmbedder):
        """Gerçek embedder bu mesajları `datetime_utility` seçse bile kural kapısı yakalamalı."""

        def _vec(self, text: str) -> torch.Tensor:
            if text in self._proto_map:
                return super()._vec(text)
            v = torch.zeros(self._dim, dtype=torch.float32)
            v[self._labels.index("datetime_utility")] = 1.0
            return v

    for router in (BilgeIntentRouter(), BilgeIntentRouter(embedder=_AlwaysDatetimeEmbedder())):
        # 1) Açık güncel saat sorusu -> kısayol ÇALIŞMALI
        dec_ok = router.route("saat kaç?", manual_mode="Otomatik", use_web=True)
        assert is_direct_datetime_query("saat kaç?") is True
        assert dec_ok.intent == "datetime_utility" and dec_ok.requires_datetime is True

        # 2-4) Eylem, cihaz ayarı, zaman dilimi dönüşümü, bildirim, alarm -> kısayol ÇALIŞMAMALI
        for blocked_q in (
            "saatimi londra saatine göre ayarla",
            "saat 20 oldugunda bıldırı atabılır mısın?",
            "alarm kurabilir misin?",
        ):
            assert is_direct_datetime_query(blocked_q) is False, f"Kısayol tetiklenmemeliydi: {blocked_q}"
            dec = router.route(blocked_q, manual_mode="Otomatik", use_web=True)
            assert dec.requires_datetime is False, f"requires_datetime False olmalıydı: {blocked_q}"
            assert dec.intent != "datetime_utility", f"datetime_utility seçilmemeliydi: {blocked_q}"
            assert dec.requires_web is False and dec.reasoning_level == "low"

    # Kelime ortası kesilme düzeltmesi
    cut = "Merhaba! Size yardımcı olmak isterim. Hangi konuda soru sormak istiyors"
    trimmed = _trim_midword_truncation(cut)
    assert trimmed == "Merhaba! Size yardımcı olmak isterim."
    assert not trimmed.endswith("istiyors")
    assert _trim_midword_truncation("Tek satır kesilen cümle örneği sormak istiyors") == "Tek satır kesilen cümle örneği sormak…"
