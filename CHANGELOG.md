# Sürüm Geçmişi (Changelog)

## [v4.0 · Core 5.5.0] — 2026-12-28
- **VRAM ve OOM Düzeltmesi:** `A100_40GB` uniform 4-bit NF4 (`unsloth/Qwen3-32B-bnb-4bit`), tekil ağır model politikası, CPU embedding ve post-load KV cache boşluk kontrolü eklendi.
- **Otomatik Fallback & Manuel Profil Seçici:** `32B → 14B → 8B → 3B → 1.5B → CPU` fallback merdiveni, deadlock'suz `unload_active_model()` ve Ayarlar panelinde bellek profili seçici eklendi.
- **Bloklanmayan Sağlık & Cloudflare Koruması:** `/health` ve `/api/health` ağır yükleme kilidinden ayrıldı; SSE yükleme sırasında 10 sn'lik canlı durum sinyali eklendi.
- **Dokümantasyon:** Önerilen GPU `NVIDIA L4 (24 GB)` olarak güncellendi, T4 sınırları netleştirildi ve dokümantasyon sadeleştirildi.

## [v4.0 · Core 5.4.0] — 2026-12-27
- Artımlı delta SSE (`answer_delta` / `thinking_delta`), 5 sn `: keepalive`, `TextIteratorStreamer` zaman aşımı (`0.35 sn`) ve bloklamayan `/api/upload` (`asyncio.to_thread`) eklendi.
- Paralel zaman aşımlı web araması, `WeakKeyDictionary` CJK önbelleği ve tam genişlikli CJK noktalama temizliği eklendi.

## [v4.0 · Çok-Uzmanlı Mimari] — 2026-12-26
- `A100_80GB_ULTRA` çok-uzmanlı profil, dinamik LLM görsel yönetmen ve çift katmanlı hafıza (`DualLayerMemory`) eklendi.

## [v3.5 · FastAPI & Cloudflare Tunnel] — 2026-12-25
- FastAPI + Uvicorn + SSE tabanlı tek sayfa web arayüzü (`bilgem_core/server.py`, `bilgem_core/web/`) ve Colab `bl237_auth` HF giriş hücresi eklendi.

## [v2.0 · Modüler `bilgem_core`] — 2026-12-20
- Çekirdek mantık `bilgem_core/` modüllerine ayrıldı (`router`, `rag`, `ground_check`, `hardware`, `tools`, `modes`, `session`, `engine`).
