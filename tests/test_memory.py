"""Scenario 19: Per-Session Isolation, LRU Eviction, Temp Cleanup & Performance Telemetry."""

from __future__ import annotations

from pathlib import Path

from bilgem_core.router import LocalBilgeEmbedder
from bilgem_core.session import SessionManager, TelemetryTracker


def test_19_session_isolation_lru_and_cleanup(tmp_path: Path):
    """İki ayrı kullanıcı oturumu birbirinin geçmişine, belgelerine ve dosyalarına erişememeli."""
    mgr = SessionManager(embedder=LocalBilgeEmbedder(), max_sessions=2, output_root=tmp_path)

    s1 = mgr.get_or_create("user_alpha")
    s2 = mgr.get_or_create("user_beta")

    s1.history.append({"role": "user", "content": "Gizli proje kodum: ZIRH-77"})
    s1.rag.add_text("Alpha gizli sözleşme bedeli 950.000 TL olarak belirlendi.", source_name="alpha_gizli.txt")
    s1.rag.rebuild_index()

    s2.rag.add_text("Beta kamuya açık eğitim notu: Python listeleri sıralıdır.", source_name="beta_not.txt")
    s2.rag.rebuild_index()

    # Beta kullanıcısı Alpha'nın belgelerini veya geçmişini göremez
    assert s2.history == []
    beta_hits, _ = s2.rag.search("Alpha gizli sözleşme bedeli 950.000 TL", threshold=0.20)
    assert all(h.source != "alpha_gizli.txt" for h in beta_hits)

    # Geçici dosya oluştur ve LRU taşmasıyla (3. oturum) en eski oturumun temizlendiğini doğrula
    alpha_file = s1.artifact_dir / "temp_out.txt"
    alpha_file.write_text("temp", encoding="utf-8")
    assert alpha_file.exists()

    # s2'ye tekrar dokunarak s1'i LRU yap, ardından s3 oluştur -> s1 temizlenmeli
    mgr.get_or_create("user_beta")
    mgr.get_or_create("user_gamma")
    assert mgr.active_count() == 2
    assert not alpha_file.exists(), "Evicted session temp directory was not cleaned up!"

    assert mgr.delete_session("user_beta") is True
    assert mgr.delete_session("user_gamma") is True
    assert mgr.active_count() == 0


def test_telemetry_tracker_records_metrics():
    """Telemetri izleyicisi model yükleme, TTFT, tok/s, RAG ve RAM metriklerini kaydetmeli."""
    tel = TelemetryTracker()
    tel.record("llm_stream", duration_ms=1420.5, ttft_ms=180.2, tokens_per_sec=42.8, vram_used_gb=11.4)
    tel.record("rag_search", duration_ms=14.6)
    summary = tel.summary()
    assert summary["total_events"] == 2
    assert summary["operations"]["llm_stream"]["avg_ttft_ms"] == 180.2
    assert summary["operations"]["llm_stream"]["avg_tokens_per_sec"] == 42.8
    assert summary["operations"]["rag_search"]["avg_ms"] == 14.6


def test_dual_layer_memory_10msg_window_semantic_recall_and_4096_cap(tmp_path: Path):
    """Son 10 mesaj penceresi, >10 eski turların BİLGE-1B anlamsal geri çağırması (>=0.45) ve 4096 token VRAM sınırı."""
    from bilgem_core.engine import BilgemPlatform, MAX_SAFE_INPUT_TOKENS, _estimate_tokens, _trim_messages_to_token_budget

    captured_messages = []

    def _capture_llm(messages, gen_cfg):
        captured_messages.append([dict(m) for m in messages])
        yield "Tamam, not aldım."

    plat = BilgemPlatform(llm_stream_override=_capture_llm, output_root=tmp_path)
    sid = plat.sessions.create_session_id()
    session = plat.sessions.get_or_create(sid)

    # Tur 1 (eski tur — 10 mesaj penceresinin dışına itilecek)
    session.record_turn(
        "Benim özel laboratuvar projem Kutup Yıldızı ve hedef bütçem 85000 TL.",
        "Kutup Yıldızı projesi ve 85000 TL bütçe bilgisini kaydettim.",
    )
    # 6 alakasız ara tur ekleyerek (toplam 14 mesaj) Tur 1'i 10 mesaj penceresinin dışına çıkar
    for i in range(6):
        session.record_turn(f"Gündelik sohbet konusu numara {i}", f"Anlaşıldı, konu {i} yanıtlandı.")

    assert len(session.history) == 14
    assert len(session.memory.get_short_term_window(session.history)) == 10
    assert session.memory.archive_count() >= 2

    # Şimdi Tur 1 ile ilgili soru sor -> sistem promptunda [Önceki Sohbetten Hatırlananlar] + canlı TR tarih olmalı!
    ev = list(
        plat.stream_turn(
            sid,
            "Özel laboratuvar projem Kutup Yıldızı bütçem ne kadardı?",
            manual_mode="Hızlı Sohbet",
            use_web=False,
        )
    )[-1]
    assert ev["done"] is True
    sent = captured_messages[-1]
    sys_txt = sent[0]["content"]
    assert sys_txt.startswith("[Canlı Türkiye Tarih ve Saat (")
    assert "[Önceki Sohbetten Hatırlananlar]" in sys_txt
    assert "Kutup Yıldızı" in sys_txt
    # Kısa süreli pencere en fazla 10 mesaj + 1 system + 1 current user = 12 mesaj
    assert len(sent) <= 12

    # Yeni Sohbet (reset_chat) her iki katmanı da tamamen sıfırlamalı
    session.reset_chat()
    assert len(session.history) == 0 and session.memory.archive_count() == 0

    # 4096 token VRAM güvenlik sınırı testi
    huge_msgs = [{"role": "system", "content": "Sistem talimatı."}]
    for i in range(20):
        huge_msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": ("uzun bağlam kelimesi " * 250)})
    huge_msgs.append({"role": "user", "content": "Son soru nedir?"})
    trimmed = _trim_messages_to_token_budget(huge_msgs, max_tokens=MAX_SAFE_INPUT_TOKENS)
    total_est = sum(_estimate_tokens(m["content"]) for m in trimmed)
    assert total_est <= MAX_SAFE_INPUT_TOKENS
    assert trimmed[0]["role"] == "system" and trimmed[-1]["content"] == "Son soru nedir?"
