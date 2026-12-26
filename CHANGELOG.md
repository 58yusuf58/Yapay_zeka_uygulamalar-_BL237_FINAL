# Sürüm Geçmişi (Changelog)

Bu dosya, **BİLGEM AI** projesinin temel mimari ve kullanıcı deneyimi kilometre taşlarını özetler.

---

## [v4.0 Pro] — 2026-12-26

### Çekirdek Motor, Hafif T4 Ajan & 3 Katmanlı Hafıza
- **Sıfır Sahte Yanıt & İki Net Motor Durumu:** Eski tüm hardcoded/sahte yanıt şablonları (`_synthesize_code_answer`, `_synthesize_casual_chat` ve eski mavi `#38bdf8` kart) tamamen kaldırıldı. Motor artık yalnızca iki net durum tanır: `cuda_8b` (aktif Colab T4 `Qwen3-8B`) ve `no_llm` (LLM bağlı değil — dürüst durum bildirimi).
- **Dinamik Qwen3 `stop_ids`:** Başka model ailelerine ait sabit token ID'leri kaldırıldı; bitiş token'ları yalnızca aktif Qwen3 tokenizer'ının gerçek özel EOS/turn-end token'larından dinamik ve normal metin korumalı olarak üretilir.
- **Hafif T4 Ajan Mimarisi (`backend/agent.py`):** Fast-Path + modüler araçlar eklendi — birleşik/çift soru ayrıştırıcı (`decompose_compound_query`), genel bilgi vs. güncel/bilinmeyen web fallback ayrımı (`is_uncertain_or_recent_query`), Python `ast.parse` + HTML/JS `<canvas>` oyun kod doğrulayıcı ve tek seferlik otomatik onarım turu, `output_guard`.
- **Üç Katmanlı İzole Hafıza (`backend/memory.py`):** Ek GPU modeli indirmeden mevcut `Bilge-embedding-1B` ile Çalışma Penceresi (son 8–10 mesaj) + Kalıcı Sohbet Gerçekleri & Kayan Özet + Semantik Sohbet İçi Geri Çağırma + Zamir/Bağlam Çözümleyici ve `/api/memory/{session_id}` uç noktaları eklendi.
- **Sert Colab T4 Güvenlik Kapısı (`notebooks/bilgem_colab_server.ipynb`):** `torch.cuda.is_available()` ve `llm_ready == True` (`cuda_8b`) doğrulanmadan `[HAZIR]` yazılmaz ve Cloudflare tüneli açılmaz.
- **Tutarlı Eşik (`0.45`):** Frontend ve backend genelinde `Min. Benzerlik Eşiği` varsayılanı `0.45` olarak sabitlendi.

### Arayüz, Repo & Test Otomasyonu
- **Arayüz Rötuşları (`frontend/`):** Dinamik motor etiketi, LLM bağlı değil durum uyarısı, 3 katmanlı **Hafıza** popover paneli (gerçekler + sıfırlama), klavye odaklı canlı HTML/JS oyun önizlemesi ve güvenilir `Kopyalandı ✓` geri bildirimi eklendi.
- **Temiz Repo & Sade Vitrin:** Gereksiz eski belgeler/ekran görüntüleri temizlendi; `README.md` belirgin **Google Colab'da Tek Tıkla Başlat** butonu, 3 adımlı kurulum ve `<details>` teknik bölümleriyle yenilendi.
- **İki Aşamalı Test Döngüsü:** 23 çekirdek + 24 çok alanlı + **120 senaryolu (`test_100_prompts.py` · 100 soru + 20 turlu hafıza stres testi)** + Playwright 3 çözünürlük × 5 tema görsel E2E testi eklendi.

---

## [v3.2] — 2026-12-25
- Tüm görsel (Vision) bağımlılıkları kaldırılarak saf metin/belge RAG ve sohbet mimarisine odaklanıldı.
- `PyMuPDF` (`fitz`) öncelikli hızlı PDF/DOCX/TXT/MD/CSV tarama ve toplu (`batch_size=64`) vektörleştirme eklendi.
- Pre-load, `/tmp/uvicorn.log` canlı izleme ve Cloudflare Quick Tunnel Colab akışı oluşturuldu.

---

## [v3.1] — 2026-12-23
- FastAPI asenkron sunucu + Server-Sent Events (SSE) gerçek zamanlı token akışı ve 3 aşamalı durum çubuğu eklendi.
- Highlight.js sözdizimi renklendirme, tek tıkla kod kopyalama ve korumalı HTML/CSS/JS canlı önizleme penceresi eklendi.
- Güvenli AST matematik aracı, Türkiye tarih/saat aracı ve `.env` tabanlı gizli veri yalıtımı tamamlandı.

---

## [v2.0] — 2026-12-20
- İlk prototip notebook yapısından modüler `backend/` + `frontend/` FastAPI mimarisine geçildi.
- `BILGEM-AI/Bilge-embedding-1B` hibrit anlamsal arama ve temel belge yükleme sistemi oluşturuldu.
