# BİLGEM AI v4.0 Pro — Otomatik Test, Ajan, Hafıza ve Görsel Denetim Raporu

- **Rapor Tarihi:** 26.12.2026 19:54:13 (TR / UTC+3)
- **Çalışma Ortamı:** Windows · Python 3.11.9
- **Test Ayrımı (Dürüst Raporlama):**
  - **Aşama A (Yerel Boru Hattı + Playwright — `BILGE_MODE=no_llm`):** Bu rapordaki tüm yerel testler GPU'suz/yerel ortamda (`engine_mode="no_llm"`) gerçek FastAPI, RAG, ajan, 3 katmanlı hafıza ve Playwright tarayıcı denetimini doğrular. Yerel bilgisayarda 8B LLM yüklenmez ve yerel testler **asla** *gerçek Qwen3-8B geçti* olarak sunulmaz.
  - **Aşama B (Canlı Colab T4 `cuda_8b` — 120 Senaryo):** Gerçek `unsloth/Qwen3-8B-bnb-4bit` + `Bilge-embedding-1B` (CUDA) doğrulaması yalnızca canlı Colab T4 URL'i ile `BILGEM_LIVE_URL=<URL> python tests/test_100_prompts.py` komutuyla yürütülür.
- **Tam Otomatik Pytest + Playwright Özeti:** `PASS` — `31 passed, 2 warnings in 18.31s` (19.44 sn)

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
| `T01` | Sağlık (`no_llm`, `0.45` eşiği), Dinamik UI & Gizlilik | 37.96 | `mode=no_llm, min_score=0.45, pdf=pymupdf` | **BAŞARILI** |
| `T02` | Normal Türkçe Belge Sorgusu (RAG · Sıfır Sahte Yanıt) | 18.21 | `intent=rag, src=İş Hukuku Özeti` | **BAŞARILI** |
| `T03` | Karmaşık Türkçe Bağlam & Özel Metin İndeksleme | 77.49 | `src_count=1` | **BAŞARILI** |
| `T04` | Uzun Metin Örtüşmeli Parçalama & Derin Arama | 113.06 | `chunks=5, found=True` | **BAŞARILI** |
| `T05` | Çoklu Belge Yükleme (PDF, DOCX, TXT, MD, CSV) | 153.63 | `5/5 dosya, total_ms=115.07` | **BAŞARILI** |
| `T06` | Görsel (.png/.jpg) & Geçersiz Uzantı Reddi | 7.13 | `upload=400, attach=400` | **BAŞARILI** |
| `T07` | Boş, Aşırı Uzun Girdi ve Geçersiz Mod Doğrulaması | 12.34 | `HTTP=(422, 422, 422, 422)` | **BAŞARILI** |
| `T08` | Güvenli AST Matematik (`**` dahil) & Enjeksiyon Koruması | 0.46 | `400, 1024, injection=None, DoS=None` | **BAŞARILI** |
| `T09` | Türkiye Yerel Tarih ve Saat (UTC+3) | 6.87 | `26.12.2026 19:53:52` | **BAŞARILI** |
| `T10` | SSE Streaming & 3 Aşamalı Pipeline Takibi | 10.91 | `embedding -> retrieval -> generation` | **BAŞARILI** |
| `T11` | Genel Bilgi vs. Belirsiz Web Ayrımı & Birleşik Soru Ayrıştırıcı | 1.35 | `sub_queries=['aselsan kimdir', 'en son ki çıkan marvel filmi ne?']` | **BAŞARILI** |
| `T12` | Boru Hattı Gecikme Benchmark — 10 Ardışık Sorgu | 47.33 | `Ort 4.73 ms \| Min 2.45 ms \| P95 7.54 ms` | **BAŞARILI** |
| `T13` | Gündelik Sohbet Koruması (0 Kaynak, 0 Sahte Şablon) | 28.59 | `5/5 chat + dürüst no_llm` | **BAŞARILI** |
| `T14` | PyMuPDF Toplu PDF/DOCX/TXT Tarama & İndeksleme | 416.23 | `Okuma=11.32ms \| İndeks=330.76ms \| Toplam=416.2ms` | **BAŞARILI** |
| `T15` | `+` PDF Eklentisi & Eski Sahte Mavi Kartın Silinmesi | 299.6 | `read=0.93ms \| snake_route=code \| no_fake_card=True` | **BAŞARILI** |
| `T16` | Kod Doğrulayıcı (AST + Canvas Yılan Oyunu) & `output_guard` | 0.21 | `bad_rejected=True, good_ok=True, fence_fixed=True` | **BAŞARILI** |
| `T17` | Fast-Path Genel Bilgi & Sohbet Koruması | 16.44 | `3/3 fast_path, 0 RAG sızıntısı` | **BAŞARILI** |
| `T18` | 3 Katmanlı Hafıza Çıkarımı, İzolasyon & Silme API | 24.05 | `facts=4, isolated=True` | **BAŞARILI** |
| `T19` | 4 Tek Tıkla Asistan Modu (`genel`, `analist`, `kodlama`, `ozetleyici`) | 2.5 | `modes=['analist', 'genel', 'kodlama', 'ozetleyici']` | **BAŞARILI** |
| `T20` | Web Zaman Aşımı Dayanıklılığı | 3.4 | `intent=chat, src=0` | **BAŞARILI** |
| `T21` | Dinamik Qwen3 `stop_ids` & `<think>` Akış Filtresi | 0.05 | `stop_ids=[151645, 151643] (yabancı/metin ID yok)` | **BAŞARILI** |
| `T22` | Kesin Web Kalite Filtresi (`>= 0.35` Benzerlik Eşiği) | 10.05 | `kept=1, score=0.8611` | **BAŞARILI** |
| `T23` | HTML Temizleme (`BeautifulSoup`) & 5 Tema CSS Doğrulaması | 77.85 | `scraped=77 krk, 5_themes=True` | **BAŞARILI** |

---

## 5. Genişletilmiş Test Paketleri Özeti

| Paket | Kapsam | Yerel (`no_llm`) | Canlı Colab T4 (`cuda_8b`) |
| :--- | :--- | :---: | :---: |
| `tests/test_suite.py` | 23 çekirdek API, RAG, PyMuPDF, AST, dinamik `stop_ids`, `<think>` & güvenlik | **23/23 PASS** | — |
| `tests/test_diverse_prompts.py` | 5 temel alanda 24 rastgele & tuzak senaryo (`Q01`–`Q24`) | **24/24 PASS** | `BILGEM_LIVE_URL` ile hazır |
| `tests/test_100_prompts.py` | 10 kategori × 10 = 100 gerçekçi/tuzaklı soru + 20 turlu hafıza stres testi (**120 senaryo**) | **120/120 PASS** | `BILGEM_LIVE_URL` ile hazır |
| `tests/test_trap_stress.py` | 4 kategori × 8 = **32 bağımsız tuzak sorusu** (liderler, oyun karakterleri, dizi/film, yanlış öncül & 0 sızıntı) | **32/32 PASS** | `BILGEM_LIVE_URL` ile hazır |
| `tests/test_ui_visual.py` | Playwright 3 çözünürlük × 5 tema görsel, Hafıza popover & yılan oyunu önizleme E2E | **PASS** | — |

### Canlı Colab T4 Qwen3-8B Test Komutları

```bash
# 120 senaryo (100 soru + 20 turlu hafıza stres testi)
BILGEM_LIVE_URL=https://ornek.trycloudflare.com python tests/test_100_prompts.py

# 32 bağımsız tuzak stres testi (her biri izole session_id + boş geçmiş)
BILGEM_LIVE_URL=https://ornek.trycloudflare.com python tests/test_trap_stress.py
```

### Kapatılan Teknik & Canlı Hatalar
- **Colab `HF_TOKEN` Tıklanabilir Giriş Akışı:** `SecretNotFoundError` / `NotebookAccessError` durumları temiz yakalanır; token yoksa tıklanabilir `https://huggingface.co/settings/tokens` linkiyle `notebook_login()` / maskeli `getpass` sunulur, doğrulanan token hem `HF_TOKEN` hem `HUGGING_FACE_HUB_TOKEN` olarak `uvicorn` alt sürecine aktarılır ve `401 / 403 / 429` hataları `/tmp/uvicorn.log` içinde maskelenmeden görünür.
- **32 Tuzak Stres Testi İyileştirmeleri:** Güncel liderler/dizi-film/oyun yetenekleri `web` yönlendirmesine alındı; `build_web_search_query` tek karakterli sürüm/tuşları (`CS2` -> `2`, `Q/W/E/R`) ve 2026 yılını koruyacak şekilde güncellendi; tırnak içi sahte varlıklar (`Zorgon`, `Matrix 7`, `Cyber Samuray 2099`) ve `Atlantis Cumhuriyeti` için jenerik sayfa cezası (`< 0.35`) ile yanlış öncül koruma talimatı eklendi.
- **Sahte/Hardcoded Şablonlar Kaldırıldı:** Eski mavi `#38bdf8` / `Test Et` kartı ve tüm `_synthesize_*` yedekleri silindi; motor yalnızca `cuda_8b` ve `no_llm` durumlarını tanır.
- **Dinamik Qwen3 `stop_ids`:** Sabit yabancı token ID'leri (`2`, `128009`, `107`) kaldırıldı; aktif Qwen3 tokenizer'ından normal metin korumalı dinamik liste üretilir.
- **Colab Defteri Sert Güvenlik Kapısı:** `torch.cuda.is_available()` ve `llm_ready == True` (`cuda_8b`) doğrulanmadan `[HAZIR]` yazılmaz ve tünel açılmaz.
- **Genel Bilgi vs. Belirsiz Web Fallback (`Q24`):** Yerleşik genel bilgi soruları kilitlenmez; `XyzFakeOyun999` gibi güncel/bilinmeyen konularda `< 0.35` sonrası geçici uydurmama talimatı enjekte edilir.
- **Eşik Tutarlılığı & Temiz Markdown:** `Min. Benzerlik Eşiği` her yerde `0.45` olarak sabitlendi; tüm `<think>` etiketleri backtick içine alındı ve kırık `\r\n` satırı düzeltildi.
