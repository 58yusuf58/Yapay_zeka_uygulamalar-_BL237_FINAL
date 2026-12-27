# Sürüm Geçmişi (Changelog)

Bu dosya, **BİLGEM AI** (`bilgem_core`) platformundaki temel mimari, performans, güvenlik ve dokümantasyon güncellemelerini özetler.

---

## [v4.0 · Core 5.4.0 — Akış ve Bellek İyileştirmeleri] — 2026-12-27

### Akış Performansı ve Takılma Korumaları
- **Artımlı Delta SSE ve Keepalive:** `bilgem_core/server.py` ve `bilgem_core/web/app.js` ara çerçevelerde tam metin yerine `answer_delta` / `thinking_delta` gönderecek ve kuyrukta biriken parçaları birleştirecek şekilde güncellendi. İlk model yüklemesinde Cloudflare Quick Tunnel zaman aşımını önlemek için 5 saniyelik `: keepalive` ve `event: status` bildirimi eklendi.
- **Kilitlenme (Deadlock) Koruması:** `TextIteratorStreamer` zaman aşımı (`timeout=0.35`), işçi thread `finally` bloğunda garantili `streamer.end()`, `_gpu_exec_lock` ve `stream_turn` çıkışında `gen.close()` ile durdurma ve bağlantı kopması senaryoları güvenli hâle getirildi.
- **Paralel ve Zaman Aşımlı Web Araması:** `WebResearchTool.search()` DuckDuckGo (`ddgs`) ve Türkçe Wikipedia isteklerini paralel `ThreadPoolExecutor` ve kesin duvar saati zaman aşımıyla yürütecek şekilde yenilendi.
- **Bloklamayan Dosya Yükleme:** `/api/upload` üzerindeki PDF/DOCX/görsel doğrulama ve indeksleme adımları `asyncio.to_thread()` ile event loop dışına alındı.

### Donanım, VRAM ve Türkçe Kalite İyileştirmeleri
- **T4 FP16 ve 4-Bit Optimizasyonu:** 4-bit LLM/VLM yüklemelerine `torch_dtype=dtype` ve `model.config.use_cache = True` eklendi; T4 üzerinde ön-nicemlenmiş katmanlar için `_sync_bnb_compute_dtype` ile FP16 hesaplama garanti altına alındı. `T4_ECO` üretim tavanı `1536` tokena çıkarıldı.
- **VRAM ve Önbellek Temizliği:** `_release_cuda_memory()` içine korumalı `torch.cuda.synchronize()` eklendi; CJK `LogitsProcessor` önbelleği `WeakKeyDictionary` yapısına geçirilerek model değişiminde bellek sızıntısı önlendi. RAG ve yönlendirici vektörleri CPU `float32` alanında tutularak ek GPU belleği tüketimi sıfırlandı.
- **Türkçe Yanıt Kalitesi:** Tam genişlikli CJK noktalama işaretleri temizlendi, `Trendyol-LLM-8B-T1` ve `Qwen3` için `enable_thinking=False` şablon kontrolü güçlendirildi, sağ-korumalı bağlam kırpma ve kapanmamış `<think>` yedeği eklendi.
- **Depo ve Dokümantasyon Düzenlemesi:** `README.md`, `CHANGELOG.md` ve `docs/` belgeleri sade ve tutarlı bir akademik Türkçe ile yeniden düzenlendi; test paketi `34/34 pytest`, `8/8 audit` ve `5/5 stres` olarak doğrulandı.

---

## [v4.0 · Çok-Uzmanlı Mimari ve Stres Doğrulaması] — 2026-12-26

- **5 Uzmanlı `A100_80GB_ULTRA` Profili:** `Bilge-embedding-1B`, `Qwen3-32B` (4-bit NF4), `Trendyol-LLM-8B-T1` (BF16), `Qwen2-VL-7B` ve `SDXL-Base 1.0` (`DPMSolverMultistepScheduler`, 20 adım, `guidance_scale=6.5`) aynı anda bellekte (~52.6 / 80 GB) tutulacak şekilde yapılandırıldı.
- **Dinamik Görsel Yönetmen:** Sabit karakter sözlükleri kaldırılarak aktif LLM görsel yönetmen ve genel stil/cinsiyet negatif istem kilitleri (`_apply_visual_locks`) eklendi.
- **Çift Katmanlı Hafıza ve Web Kapısı:** Son 10 mesajlık kısa süreli pencere, taşan turlar için `>= 0.45` benzerlikli CPU vektör arşivi (`DualLayerMemory`) ve `4096` token girdi sınırı eklendi. Kişisel/tuzak sorularda gereksiz web araması kapatıldı.
- **Test Ayrımı:** Mock CPU birim testleri (`tests/test_*.py`, `run_full_audit.py`, `stress_test.py`) ile gerçek GPU bilimsel kıyaslama betiği (`tests/run_real_colab_benchmark.py`) birbirinden kesin olarak ayrıldı.

---

## [v3.5 · FastAPI Web Arayüzü ve Cloudflare Quick Tunnel] — 2026-12-25

- FastAPI, Uvicorn ve SSE tabanlı tek sayfa web arayüzüne (`bilgem_core/server.py`, `bilgem_core/web/`) geçildi.
- Sohbet geçmişi kenar çubuğu, 4 tema, 4 sekmeli Ayarlar paneli, tarayıcı TTS/STT desteği ve gerçek GPU durdurma (`/api/stop` + `StoppingCriteria`) eklendi.
- SDXL dtype uyuşmazlığı (`_image_pipeline_dtype`), L4/T4 üzerinde görsel üretim öncesi bellek boşaltma ve Colab `bl237_auth` Hugging Face giriş hücresi düzenlendi.

---

## [v2.0 · Modüler `bilgem_core` Yapısı] — 2026-12-20

- Tek dosyalık prototip yapıdan modüler `bilgem_core/` paketine geçildi (`hardware.py`, `router.py`, `rag.py`, `ground_check.py`, `tools.py`, `modes.py`, `session.py`, `engine.py`).
- `BILGEM-AI/Bilge-embedding-1B` merkezli 9 sınıflı niyet yönlendirici, Hibrit RAG (Semantik + Okapi BM25), iddia bazlı Ground Check ve `eval()` içermeyen AST+SymPy matematik motoru oluşturuldu.
