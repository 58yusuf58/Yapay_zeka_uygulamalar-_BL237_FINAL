# BİLGEM AI v4.0 Pro — Otomatik Test, Ajan, Hafıza ve Görsel Denetim Raporu

- **Rapor Tarihi:** 26.12.2026 19:35:03 (TR / UTC+3)
- **Çalışma Ortamı:** Windows · Python 3.11.9
- **Test Ayrımı (Dürüst Raporlama):**
  - **Aşama A (Yerel Boru Hattı + Playwright — `BILGE_MODE=no_llm`):** Bu rapordaki tüm yerel testler GPU'suz/yerel ortamda (`engine_mode="no_llm"`) gerçek FastAPI, RAG, ajan, 3 katmanlı hafıza ve Playwright tarayıcı denetimini doğrular. Yerel bilgisayarda 8B LLM yüklenmez ve yerel testler **asla** *gerçek Qwen3-8B geçti* olarak sunulmaz.
  - **Aşama B (Canlı Colab T4 `cuda_8b` — 120 Senaryo):** Gerçek `unsloth/Qwen3-8B-bnb-4bit` + `Bilge-embedding-1B` (CUDA) doğrulaması yalnızca canlı Colab T4 URL'i ile `BILGEM_LIVE_URL=<URL> python tests/test_100_prompts.py` komutuyla yürütülür.
- **Tam Otomatik Pytest + Playwright Özeti:** `PASS` — `29 passed, 2 warnings in 17.68s` (18.97 sn)

---

## 1. Colab T4 (15 GB VRAM) Ajan Mimarisi Kıyaslaması (`backend/agent.py`)

| Yaklaşım / Çerçeve | VRAM / Ek Yük | T4 Gecikmesi | Türkçe Kalitesi | Karar |
| :--- | :--- | :--- | :--- | :--- |
| **Saf Python Fast-Path + Modüler Araçlar (SEÇİLDİ)** | 0 MB (ek model/sunucu yok) | En düşük (Fast-Path tek geçiş) | Çok yüksek (%100 özel Türkçe prompt) | Colab T4 15 GB için en hızlı, kararlı ve sıfır bağımlılık şişkinlikli çözüm |
| **smolagents (Hugging Face)** | Düşük, fakat 3–5 LLM adımı | Yüksek (çoklu ReAct turu) | Orta (İngilizce ağırlıklı dahili prompt) | Basit Türkçe sohbette gereksiz çoklu LLM turu nedeniyle elendi |
| **PydanticAI** | Ayrı OpenAI-uyumlu sunucu (vLLM) gerektirir | Orta | Yüksek | T4'te Bilge-1B + Qwen3-8B yanında ek inference sunucusu VRAM'i zorlar |
| **LangGraph** | Orta paket/bağımlılık yükü | Orta-Yüksek | Yüksek (elle yapılandırılırsa) | Tek LLM'li asistan için aşırı mühendislik ve ağır bağımlılık ağacı |
| **LlamaIndex Workflows** | Yüksek paket/indeks soyutlaması | Orta | Orta-Yüksek | Özel BİLGE-1B hibrit Türkçe kök motorumuzla gereksiz çakışma yaratır |

**Uygulanan Modüler Araçlar (`backend/agent.py`):**
- **Fast-Path:** Gündelik sohbet ve tekil genel bilgi (`aselsan kim?`, `atomun 7. katmanı nedir`) ek araç turu olmadan tek LLM geçişiyle yanıtlanır.
- **`query_decomposer`:** Birleşik soruları (`aselsan kimdir en son ki çıkan marvel filmi ne?`) alt sorulara böler ve her parçayı kendi aracına (`bilgi`, `web`, `rag`, `math`, `time`, `code`) yönlendirir.
- **`bilge_rag_search` & `web_research`:** `0.45` tutarlı RAG eşiği (`min_kw_score` + `allowed_sources`) ve `< 0.35` web eleme; genel bilgi ile güncel/sentetik bilinmeyen (`XyzFakeOyun999`) ayrımı.
- **`code_validator` + Tek Seferlik Onarım & `output_guard`:** Python `ast.parse`, HTML/JS oyunlar için `<canvas>`/`keydown`/döngü/skor/çarpışma kontrolü, `<think>` temizliği, yarım kod bloğu kapatma ve tekrar döngüsü koruması.

---

## 2. Üç Katmanlı Oturum İzoleli Hafıza (`backend/memory.py`)

Ekstra GPU modeli indirmeden mevcut `BILGEM-AI/Bilge-embedding-1B` (CUDA) ile `session_id` bazlı izole hibrit hafıza:
1. **Çalışma Penceresi:** Son 10 mesaj (5 tur) karakter bütçesi ve sıkı `user`/`assistant` rol sırasıyla modele iletilir.
2. **Kalıcı Sohbet Gerçekleri & Kayan Özet:** Pencere dışına düşen ad/hitap (`Kaptan`), kod kısıtı (`Kodlarda yalnızca Türkçe yorum yaz`), favori renk (`turkuaz`), özel sayı (`42`) ve proje/dil bilgileri + eski turların kompakt kayan özeti oturum altında tutulur.
3. **Semantik Sohbet İçi Geri Çağırma:** Her oturumun eski tur çiftleri ayrı vektör indeksinde saklanır; 15–20 tur sonra geçmişe dönük sorgularda (`5. turdaki kod`, `8. tur konusu`) ilgili eski turlar bağlama geri çağrılır.
4. **Zamir / Bağlam Çözümleyici & Senkronizasyon:** `onu güncelle`, `buna skor ekle`, `daha kısasını yaz`, `Dr. Doom değil mi?` ifadeleri hafızayla açık sorguya çevrilir; `GET/POST/DELETE /api/memory/{session_id}` ile `localStorage` ve arayüz **Hafıza** popover'ı tam senkronize kalır.

---

## 3. Playwright Görsel & UI E2E Denetim Sonuçları (`tests/test_ui_visual.py`)

| Denetim Kalemi | Kapsam | Sonuç |
| :--- | :--- | :---: |
| **Çözünürlükler** | `1920x1080` (FHD), `1366x768` (Laptop), `390x844` (Mobil) | **BAŞARILI** |
| **Tema Geçişleri** | `Bakır Grafit`, `Orman Adaçayı`, `Gece İndigo`, `Bordo Antrasit`, `Kağıt` | **5/5 BAŞARILI** |
| **Konsol / Ağ / Yatay Taşma** | 0 konsol hatası, 0 sayfa hatası, 0 HTTP >=400, 0 yatay taşma (`<= 2px`) | **BAŞARILI** |
| **Dinamik Durum & `0.45` Eşiği** | Dinamik `LLM Bağlı Değil` etiketi, uyarı bandı, `Min. Benzerlik Eşiği = 0.45` | **BAŞARILI** |
| **Avatar, Aksiyon & Hafıza UI** | Geometrik SVG monogram, `Kopyala -> Kopyalandı ✓`, Hafıza popover + sıfırlama | **BAŞARILI** |
| **Canlı HTML/JS Önizleme** | `<canvas>` yılan oyunu + klavye `ArrowDown` odak doğrulaması | **BAŞARILI** |

---

## 4. Çekirdek Boru Hattı Testleri (23/23 BAŞARILI — `BILGE_MODE=no_llm`)

| ID | Senaryo | Süre (ms) | Gerçek Çıktı Özeti | Durum |
| :--- | :--- | :---: | :--- | :---: |
| `T01` | Sağlık (`no_llm`, `0.45` eşiği), Dinamik UI & Gizlilik | 36.6 | `mode=no_llm, min_score=0.45, pdf=pymupdf` | **BAŞARILI** |
| `T02` | Normal Türkçe Belge Sorgusu (RAG · Sıfır Sahte Yanıt) | 15.65 | `intent=rag, src=İş Hukuku Özeti` | **BAŞARILI** |
| `T03` | Karmaşık Türkçe Bağlam & Özel Metin İndeksleme | 38.81 | `src_count=1` | **BAŞARILI** |
| `T04` | Uzun Metin Örtüşmeli Parçalama & Derin Arama | 98.07 | `chunks=5, found=True` | **BAŞARILI** |
| `T05` | Çoklu Belge Yükleme (PDF, DOCX, TXT, MD, CSV) | 142.7 | `5/5 dosya, total_ms=106.66` | **BAŞARILI** |
| `T06` | Görsel (.png/.jpg) & Geçersiz Uzantı Reddi | 5.06 | `upload=400, attach=400` | **BAŞARILI** |
| `T07` | Boş, Aşırı Uzun Girdi ve Geçersiz Mod Doğrulaması | 9.66 | `HTTP=(422, 422, 422, 422)` | **BAŞARILI** |
| `T08` | Güvenli AST Matematik (`**` dahil) & Enjeksiyon Koruması | 0.31 | `400, 1024, injection=None, DoS=None` | **BAŞARILI** |
| `T09` | Türkiye Yerel Tarih ve Saat (UTC+3) | 5.35 | `26.12.2026 19:34:43` | **BAŞARILI** |
| `T10` | SSE Streaming & 3 Aşamalı Pipeline Takibi | 9.2 | `embedding -> retrieval -> generation` | **BAŞARILI** |
| `T11` | Genel Bilgi vs. Belirsiz Web Ayrımı & Birleşik Soru Ayrıştırıcı | 0.52 | `sub_queries=['aselsan kimdir', 'en son ki çıkan marvel filmi ne?']` | **BAŞARILI** |
| `T12` | Boru Hattı Gecikme Benchmark — 10 Ardışık Sorgu | 44.0 | `Ort 4.40 ms \| Min 2.19 ms \| P95 6.86 ms` | **BAŞARILI** |
| `T13` | Gündelik Sohbet Koruması (0 Kaynak, 0 Sahte Şablon) | 27.91 | `5/5 chat + dürüst no_llm` | **BAŞARILI** |
| `T14` | PyMuPDF Toplu PDF/DOCX/TXT Tarama & İndeksleme | 426.7 | `Okuma=13.04ms \| İndeks=337.51ms \| Toplam=426.7ms` | **BAŞARILI** |
| `T15` | `+` PDF Eklentisi & Eski Sahte Mavi Kartın Silinmesi | 344.6 | `read=0.93ms \| snake_route=code \| no_fake_card=True` | **BAŞARILI** |
| `T16` | Kod Doğrulayıcı (AST + Canvas Yılan Oyunu) & `output_guard` | 0.18 | `bad_rejected=True, good_ok=True, fence_fixed=True` | **BAŞARILI** |
| `T17` | Fast-Path Genel Bilgi & Sohbet Koruması | 24.57 | `3/3 fast_path, 0 RAG sızıntısı` | **BAŞARILI** |
| `T18` | 3 Katmanlı Hafıza Çıkarımı, İzolasyon & Silme API | 35.19 | `facts=4, isolated=True` | **BAŞARILI** |
| `T19` | 4 Tek Tıkla Asistan Modu (`genel`, `analist`, `kodlama`, `ozetleyici`) | 3.74 | `modes=['analist', 'genel', 'kodlama', 'ozetleyici']` | **BAŞARILI** |
| `T20` | Web Zaman Aşımı Dayanıklılığı | 4.57 | `intent=chat, src=0` | **BAŞARILI** |
| `T21` | Dinamik Qwen3 `stop_ids` & `<think>` Akış Filtresi | 0.05 | `stop_ids=[151645, 151643] (yabancı/metin ID yok)` | **BAŞARILI** |
| `T22` | Kesin Web Kalite Filtresi (`>= 0.35` Benzerlik Eşiği) | 15.85 | `kept=1, score=0.8611` | **BAŞARILI** |
| `T23` | HTML Temizleme (`BeautifulSoup`) & 5 Tema CSS Doğrulaması | 100.72 | `scraped=77 krk, 5_themes=True` | **BAŞARILI** |

---

## 5. Genişletilmiş Test Paketleri Özeti

| Paket | Kapsam | Yerel (`no_llm`) | Canlı Colab T4 (`cuda_8b`) |
| :--- | :--- | :---: | :---: |
| `tests/test_suite.py` | 23 çekirdek API, RAG, PyMuPDF, AST, dinamik `stop_ids`, `<think>` & güvenlik | **23/23 PASS** | — |
| `tests/test_diverse_prompts.py` | 5 temel alanda 24 rastgele & tuzak senaryo (`Q01`–`Q24`) | **24/24 PASS** | `BILGEM_LIVE_URL` ile hazır |
| `tests/test_100_prompts.py` | 10 kategori × 10 = 100 gerçekçi/tuzaklı soru + 20 turlu hafıza stres testi (**120 senaryo**) | **120/120 PASS** | `BILGEM_LIVE_URL` ile hazır |
| `tests/test_ui_visual.py` | Playwright 3 çözünürlük × 5 tema görsel, Hafıza popover & yılan oyunu önizleme E2E | **PASS** | — |

### Canlı Colab T4 Qwen3-8B (120 Senaryo) Çalıştırma Komutu

```bash
BILGEM_LIVE_URL=https://ornek.trycloudflare.com python tests/test_100_prompts.py
```

### Kapatılan Teknik & Canlı Hatalar
- **Sahte/Hardcoded Şablonlar Kaldırıldı:** Eski mavi `#38bdf8` / `Test Et` kartı ve tüm `_synthesize_*` yedekleri silindi; motor yalnızca `cuda_8b` ve `no_llm` durumlarını tanır.
- **Dinamik Qwen3 `stop_ids`:** Sabit yabancı token ID'leri (`2`, `128009`, `107`) kaldırıldı; aktif Qwen3 tokenizer'ından normal metin korumalı dinamik liste üretilir.
- **Colab Defteri Sert Güvenlik Kapısı:** `torch.cuda.is_available()` ve `llm_ready == True` (`cuda_8b`) doğrulanmadan `[HAZIR]` yazılmaz ve tünel açılmaz.
- **Genel Bilgi vs. Belirsiz Web Fallback (`Q24`):** Yerleşik genel bilgi soruları kilitlenmez; `XyzFakeOyun999` gibi güncel/bilinmeyen konularda `< 0.35` sonrası geçici uydurmama talimatı enjekte edilir.
- **Eşik Tutarlılığı & Temiz Markdown:** `Min. Benzerlik Eşiği` her yerde `0.45` olarak sabitlendi; tüm `<think>` etiketleri backtick içine alındı ve kırık `\r\n` satırı düzeltildi.
