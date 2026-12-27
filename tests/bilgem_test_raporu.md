# BİLGEM AI — Doğrulama ve Test Raporu

Bu rapor, **BİLGEM AI** modüler çekirdeği (`bilgem_core/`), FastAPI SSE sunucusu (`bilgem_core/server.py`), Tek Sayfa Pro Web Arayüzü (`bilgem_core/web/`) ve Google Colab defteri (`bilgem_v1.ipynb`) için yürütülen 12 uçtan uca senaryoyu ve otomatik birim testlerini belgeler.

- **Geliştirici:** `@58yusuf58`
- **Örnek Belge:** [`tests/ornek_belge.txt`](ornek_belge.txt)
- **Görsel Test Varlıkları:** [`assets/uretilen_gorsel.png`](../assets/uretilen_gorsel.png) · [`assets/incelenen_gorsel.png`](../assets/incelenen_gorsel.png)
- **Test Ortamı:** Python `3.11.9` (CPU deterministik test doğrulaması; canlı ağırlık çıkarımı Google Colab L4 / A100 / T4 GPU üzerinde çalışır)

---

## 1. 12 Senaryolu Girdi / Çıktı Test Tablosu

| # | Alan / Mod | Test Girdisi | Doğrulanan Çıktı & Ölçüm | Durum |
| :---: | :--- | :--- | :--- | :---: |
| **1** | **Hızlı Sohbet (`Fast-Path`)** | `"Merhaba nasılsın?"` (`Low`) | `enable_thinking=False`, `max_new_tokens=256`, canlı SSE akışı (`1.93 ms`) | **PASSED** |
| **2** | **Belge İnceleme (`Hibrit RAG`)** | [`ornek_belge.txt`](ornek_belge.txt) + `"Yıllık ücretli izin süreleri kaç iş günüdür?"` | `+4` parça indekslendi, `1` kaynak eşleşti, BİLGE-Ground Check **`%100`** (`Kaynaklarla uyumlu`) | **PASSED** |
| **3** | **Araştırma & Analiz (`High`)** | `"Bütçe dağılımındaki en yüksek maliyet kalemini ve temel riski analiz et"` | `42.500 TL` (GPU Altyapısı) + OOM riski çıkarıldı, `<think>` süre sayacı `0.1 sn`, Ground Check **`%0`** | **PASSED** |
| **4** | **Halüsinasyon Koruması (Negatif RAG)** | Boş oturum + `"2029 yılı uzay uçuş takvimi belgede nasıl geçiyor?"` (`Belge`) | Belge dışı üretim engellendi: *"Belge İnceleme modunda belge dışı bilgi üretilmez"* | **PASSED** |
| **5** | **Kodlama + AST Doğrulaması** | `"Python'da listedeki tekrarları sırayı bozmadan silen fonksiyon yaz"` | Geçerli Python bloğu (`ast.parse` OK), katlanabilir `<think>` süreci (`0.1 sn`) | **PASSED** |
| **6** | **Düşünme Ağırlığı (`Low / Medium / High`)** | Aynı sorgu 3 düşünme profilinde test edildi | `Low`: `256` tok (`enable_thinking=False`) · `Medium`: `1024` tok · `High`: `2048` tok | **PASSED** |
| **7** | **Güvenli Matematik (`AST + SymPy`)** | `"15 çarpı 24 kaç eder?"` & `"__import__('os').system('id')"` | Kesin sonuç `360` (`AST + SymPy Doğrulamalı`), kod enjeksiyonu reddi: `True` | **PASSED** |
| **8** | **Türkiye Tarih & Saat (`Europe/Istanbul`)** | `"Bugünden 10 gün sonra hangi tarih?"` | Sistem saatiyle deterministik tarih aritmetiği: `Bugünden **10 gün sonra**: **6 Ocak 2027, Çarşamba** (`06.01.2027` · Europe/Istanbul).` | **PASSED** |
| **9** | **Web Araştırması & HTML Temizleme** | `<nav>Menü</nav><article><p>TÜBİTAK BİLGEM...</p></article>` | Navigasyon etiketleri temizlendi: *"TÜBİTAK BİLGEM yerli yapay zekâ araştırma enstitüsüdür."*; çevrimdışı durumda uydurma yapmaz | **PASSED** |
| **10** | **Görsel Üretme (OOM & Dtype Korumalı)** | `"Gün batımında İstanbul Boğazı üzerinde bilim laboratuvarı çiz"` | L4/T4 öncesi LLM+VLM boşaltma, L4 `bfloat16` / T4 `float16+fp16` + `enable_vae_slicing()`, çıktı URL: `/api/artifacts/sess_5455fe116feb/uretilen_ornek.png` | **PASSED** |
| **11** | **Görsel İnceleme & OCR** | [`assets/incelenen_gorsel.png`](../assets/incelenen_gorsel.png) + `"Metinleri (OCR) ve metrikleri açıkla"` | Yükleme `200 OK`, OCR & sahne özeti üretildi (`BL237-PRO-2026`, `NVIDIA L4`, `70.500 TL`, `%94`) | **PASSED** |
| **12** | **SSE Durdurma, VRAM & Markalaşma** | `/api/health`, `/api/stop`, `/api/vram/clear`, HTML/CSS/JS taraması | Aktif motor etiketi: `BİLGEM Çekirdek`, Durdur: `stopping`, VRAM: `ok`, harici model sızıntısı yok: `True` | **PASSED** |

---

## 2. Merkez Yönlendirici (9 Sınıf) Ölçüm Sonuçları

| Metrik | Ölçülen Değer (19 TR/EN/Yazım Hatalı/Kısa Sorgu) |
| :--- | :---: |
| **Accuracy (Doğruluk)** | `%100.0` (`19/19`) |
| **Macro Precision / Recall / F1** | `1.00` / `1.00` / `1.00` |
| **Yanlış Yönlendirme Oranı** | `%0.0` |
| **Ortalama Yönlendirme Gecikmesi** | `3.11 ms` |

---

## 3. Görsel Test Çıktıları ve Referansları

| Üretilen Görsel Örneği (`Görsel Üret` Modu) | İncelenen Görsel Örneği (`Görsel İncele` & OCR Modu) |
| :---: | :---: |
| ![Üretilen Görsel](../assets/uretilen_gorsel.png)<br /><sub>[`assets/uretilen_gorsel.png`](../assets/uretilen_gorsel.png) — OOM & tek tip dtype korumalı görsel üretim çıktısı</sub> | ![İncelenen Görsel](../assets/incelenen_gorsel.png)<br /><sub>[`assets/incelenen_gorsel.png`](../assets/incelenen_gorsel.png) — OCR ve grafik/telemetri yorumlama test kartı</sub> |

---

## 4. Otomatik Test Paketi & Güvenlik Doğrulaması

- **Pytest Modülleri (`tests/`):** `test_router.py`, `test_rag.py`, `test_ground_check.py`, `test_memory.py`, `test_hardware.py`, `test_math.py`, `test_ui.py`, `test_server.py`.
- **Notebook & Arayüz Doğrulaması:** `bilgem_v1.ipynb` geçerli JSON + AST + temiz çıktılar (`outputs: []`, `execution_count: null`); `bilgem_core/web/app.js` `node --check` doğrulamalı.
- **Güvenlik:** Depo genelinde API anahtarı, Hugging Face token, şifre veya kişisel veri taraması **0 sızıntı**.
- **Donanım Dürüstlüğü Notu:** Yerel test makinesinde fiziksel CUDA GPU bulunmadığından, GPU VRAM geçiş/OOM ve ağırlık çıkarımı testleri deterministik simülasyonlarla doğrulanmıştır; canlı GPU çıkarımı Google Colab L4 / A100 / T4 üzerinde gerçekleştirilir.
