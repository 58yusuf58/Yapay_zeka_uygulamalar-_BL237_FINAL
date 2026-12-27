# Sürüm Geçmişi (Changelog)

Bu dosya, **BİLGEM AI v4.0 Pro** (`bilgem_core` v5.4.0) platformunun temel mimari, performans ve kalite kilometre taşlarını özetler.

---

## [v4.0 Pro · Core 5.4.0] — 2026-12-27

### 60 FPS Akış, GPU-Native CJK Koruması & BL237 Final Denetimi
- **60 FPS Frontend & Non-Blocking Async SSE:** `bilgem_core/web/app.js` içine `requestAnimationFrame` + `35 ms` akış tamponlama ve bitişte tek sefer `hljs.highlightElement` eklendi; `bilgem_core/server.py` `loop.run_in_executor` + `asyncio.Queue` + `X-Accel-Buffering: no` ile tam non-blocking SSE akışına geçirildi.
- **GPU-Native CJK Logits Maskesi:** `_build_cjk_suppress_processor()` model yüklenirken CJK (`[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3000-\u303f]`) token ID'lerini tek seferde GPU tensöründe önbellekler (`scores[:, banned_ids] = -inf`, `~0.01 ms`).
- **BL237 Rubrik Denetimi & Dokümantasyon Eşitlemesi:** Tüm `docs/` belgeleri, mimari diyagram (`assets/architecture.png`), güncel 7-modlu Pro Web UI ekran görüntüleri (`assets/screenshots/`), 14 senaryolu `tests/bilgem_test_raporu.md` ("Karşılaşılan Sorunlar ve Çözümler" dahil) ve 31/31 `pytest` paketi tam olarak senkronize edildi.

---

## [v4.0 Pro · Multi-Expert & Stres Optimizasyonu] — 2026-12-26

### Çok-Uzmanlı A100-80GB Mimarisi & Zombi VRAM Sıfırlama
- **5-Uzmanlı Sıcak VRAM (`A100_80GB_ULTRA`):** `VRAM >= 60 GB` algılandığında `Bilge-embedding-1B` (BF16) + `Qwen3-32B` (4-bit NF4) + `Trendyol-LLM-8B-T1` (native BF16 Türkçe sohbet uzmanı) + `Qwen2-VL-7B` + `SDXL-Base 1.0` (`DPMSolverMultistepScheduler`, 20 adım, `guidance_scale=6.5`) eşzamanlı sıcak VRAM'de (~52.6 / 80 GB) tutulur.
- **Görsel Yönetmen Stil & Cinsiyet Kilitleri:** Sessiz LLM Görsel Yönetmen + deterministik guardrail (`_apply_visual_locks`) ile dizi/film (`photorealistic, 85mm`) ve anime (`2D anime key visual, cel shaded`) stil kilidi, cinsiyet kilidi (`1boy/solo male` ↔ `1girl/female/skirt/dress`) ve aktif `negative_prompt` eklendi.
- **Kişisel / Tuzak Soru İstisnası & BİLGE Web Benzerlik Kapısı:** `"ben kimim"`, `"adım ne"`, `"selam"` gibi sorgular Araştırma modunda bile web/uzun düşünme tetiklemeden Türkçe Uzman'a yönlendirilir; `< 0.45` benzerlikli alakasız web sonuçları bağlama alınmaz.
- **Çift Katmanlı BİLGE-1B Hafıza (`DualLayerMemory`):** Son 10 mesajlık kısa süreli pencere + 10 mesajı aşan eski turların CPU float32 BİLGE-1B vektör arşivi (`>= 0.45` geri çağırma) + 4096 token VRAM güvenlik sınırı eklendi.
- **Tam Otonom Doğrulama:** `tests/run_full_audit.py` (8/8 PASS) ve `tests/stress_test.py` (5/5 PASS; 24 ardışık tur, 6 mod geçişi, race condition, Abort, `tracemalloc` `+0.04 MB`, `0` hayalet klasör) eklendi.

---

## [v3.5 · FastAPI Pro Web Arayüzü & Cloudflare Quick Tunnel] — 2026-12-25
- Eski Gradio arayüzü kaldırılarak sıfır build gerektiren **FastAPI + Uvicorn + SSE + Cloudflare Quick Tunnel** Tek Sayfa Pro Web Arayüzüne (`bilgem_core/server.py`, `bilgem_core/web/`) geçildi.
- Katlanabilir sohbet geçmişi kenar çubuğu, 4 tema (`Pro Bakır & Obsidyen`, `Gece Safiri`, `Zümrüt Koyu`, `Minimal Açık`), 4 sekmeli Ayarlar modalı, TTS/STT, Web Audio bildirim sesi ve gerçek GPU durdurma (`/api/stop` + `StoppingCriteria`) eklendi.
- SDXL Half/Float dtype çakışması (`_image_pipeline_dtype`), L4/T4 öncesi ağır model boşaltma (`_release_heavy_models_for_image_gen`) ve `401 GatedRepoError` Hugging Face otomatik giriş hücresi (`bl237_auth`) çözüldü.

---

## [v2.0 · Modüler `bilgem_core` Çekirdek Mimarisi] — 2026-12-20
- Tek dosyalık prototip defterden tek sorumluluklu `bilgem_core/` paketine geçildi (`hardware.py`, `router.py`, `rag.py`, `ground_check.py`, `tools.py`, `modes.py`, `session.py`, `engine.py`).
- `BILGEM-AI/Bilge-embedding-1B` merkezli 9 sınıflı niyet yönlendirici, Semantik + Okapi BM25 Hibrit RAG, iddia bazlı BİLGE-Ground Check ve sıfır `eval()` AST+SymPy matematik motoru oluşturuldu.
