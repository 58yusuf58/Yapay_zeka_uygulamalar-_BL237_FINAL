[![Open In Colab — T4 GPU Canlı Sunucu](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/notebooks/bilgem_colab_server.ipynb)
![Sürüm](https://img.shields.io/badge/S%C3%BCr%C3%BCm-v4.0%20Pro%20(%25100%20B%C4%B0LGE)-38bdf8)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Async%20SSE-009688?logo=fastapi&logoColor=white)
![Cloudflare Tunnel](https://img.shields.io/badge/Canl%C4%B1%20T%C3%BCnel-Cloudflare%20Quick%20Tunnel-F38020?logo=cloudflare&logoColor=white)
![Testler](https://img.shields.io/badge/Testler-23%2F23%20Ba%C5%9Far%C4%B1l%C4%B1-22c55e)

# BİLGEM AI v4.0 Pro — %100 BİLGE Profesyonel Yapay Zekâ Asistanı

**BİLGEM AI v4.0 Pro**, öğrenci prototipi düzeyinden gerçek bir profesyonel yapay zekâ asistanı seviyesine yükseltilmiş; görsel (Vision) yüklerinden tamamen arındırılmış, **%100 BİLGE ekosistemi** üzerine kurulu, çok turlu hafızalı, çok modlu ve ultra hızlı Türkçe belge/sohbet platformudur.

### v4.0 Pro ile Gelen Yenilikler ve Öne Çıkan Özellikler
- **Özgür Sohbet & Sıfır RAG Kilidi:** *"Yeterli veritabanı yok / bilgi havuzunda bulunamadı"* kilidi `chat` ve `web` rotalarından tamamen kaldırıldı; `unsloth/Qwen3-8B-bnb-4bit` (`enable_thinking=False` + `<think>` güvenlik filtresi) gündelik sohbette ve genel kültür sorularında (*"LoL oyununu biliyor musun?"*, *"satranç açılışları neler?"*, *"naber?"*) hızlı, doğal ve samimi Türkçe yanıt verir; kesin bilmediği konularda uydurmadan dürüstçe belirtir.
- **Gerçek Web Sayfası Okuma & `>= 0.35` Sıfır Halüsinasyon Kalkanı:** *"Web'de ara"* açıkken araştırma, rehber, hikâye, yetenek veya *"nasıl yapılır"* soruları doğrudan `web` rotasına gider; `ddgs` (`region="tr-tr"`) + Türkçe Wikipedia sonuçlarından ilk 2 sayfanın gerçek HTML içeriği `httpx` + `BeautifulSoup` (4 sn timeout) ile temizlenip ~2000 karakterlik metin `Bilge-embedding-1B` ile seçilir (`< 0.35` çöp sonuçlar elenir) ve modele yalnızca bu gerçek metne dayanma talimatı verilir.
- **Çok Turlu Kayan Pencere Hafızası (Sliding Window Memory):** Her oturumda son 6–8 mesaj bağlam olarak korunur; *"az önce yazdığın kodu güncelle"* veya *"bunu biraz daha kısa anlat"* gibi takip komutları önceki mesajları hatırlayarak işlenir.
- **4 Tek Tıkla Asistan Modu (Persona Selector):** `💬 Genel`, `📄 Analist`, `💻 Kodlama` ve `⚡ Özetleyici` modları kendi optimize edilmiş `system_prompt` ve `temperature` değerleriyle çalışır.
- **Çoklu Sohbet Geçmişi (Multi-Chat · `LocalStorage`):** Sol panelde `+ Yeni Sohbet` butonu ve kayıtlı sohbetler arasında geçiş/silme desteği.
- **Dinamik 5 Temalı Ayarlar Paneli (⚙️) & Editöryal Arayüz:** `Bakır Grafit` (varsayılan), `Orman Adaçayı`, `Gece İndigo`, `Bordo Antrasit` ve `Kağıt (Açık Tema)` olmak üzere 5 hazır palet, özel vurgu renk seçicisi (`<input type="color">` + 6 hızlı nokta), yazı boyutu, mesaj aralığı, noktalı grid dokusu, `Plus Jakarta Sans` + `JetBrains Mono` tipografi ve parlamasız (`no-flash`) `LocalStorage` kalıcılığı.
- **Profesyonel UX Dokunuşları:** Hoş geldin ekranında 4 hızlı başlangıç kartı, her AI yanıtı altında **Kopyala** (*"Kopyalandı ✓"*), **Yeniden Üret (Regenerate)** ve **Sohbeti İndir (`.md`)** butonları, varsayılan kapalı açılır-kapanır **Kaynak Çekmecesi (Accordion)**, klavye kısayolları (`Enter`, `Shift+Enter`, `Esc` ile durdurma) ve akıllı scroll kilidi.
- **BİLGE-1B (CUDA FP16) + Qwen3-8B (4-bit) & Ultra Hızlı Kurulum:** Hazır 4-bit sıkıştırılmış `unsloth/Qwen3-8B-bnb-4bit` (~5.5 GB) ve `hf_transfer` ile T4 GPU'da ~6.5 GB boş VRAM kalır; `BILGEM-AI/Bilge-embedding-1B` tam hızda **CUDA (FP16)** üzerinde çalışır, `PyMuPDF (fitz)` ile PDF/DOCX/TXT/MD/CSV tarama milisaniyeler sürer.

---

## 1. Sistem Mimarisi ve BİLGE Entegrasyonu

### Modeller Nerede ve Nasıl Kullanılır?

| Bileşen | Model / Motor | Çalışma Hassasiyeti | Sistemdeki Görevi |
| :--- | :--- | :--- | :--- |
| **Anlamsal Arama & RAG** | `BILGEM-AI/Bilge-embedding-1B` | `CUDA FP16` (`batch_size=64`) | Belgeleri `encode_document()` ile GPU'da toplu vektörleştirir, sorguları `encode_query()` ile karşılaştırarak `%76 vektör + %24 Türkçe kök` hibrit skorlaması yapar. `rag` yalnızca belge eklendiğinde veya yüksek benzerlik (`>= 0.45`) bulunduğunda; web sonuçları ise yalnızca `>= 0.35` benzerlikte kabul edilir. |
| **Türkçe Sohbet, Hafıza & Sentez** | `unsloth/Qwen3-8B-bnb-4bit` | Hazır `4-bit` (~5.5 GB) | `enable_thinking=False` + `<think>...</think>` temizleme filtresi, 4 asistan modu (`chat`: 512 token / `rag` & `code`: 768 token, `T=0.5`, `top_p=0.9`, `rep=1.08`) ve son 8 mesajlık kayan pencere hafızasıyla `TextIteratorStreamer` üzerinden yüksek hızda Türkçe yanıtlar üretir. |
| **Hızlı Belge Okuyucu** | `PyMuPDF (fitz)` + `python-docx` | C++ Yerel Bağlayıcı | Çok sayfalı PDF, DOCX, TXT, MD ve CSV dosyalarını milisaniyeler içinde metne dönüştürür (`pypdf` otomatik yedek). |
| **Asenkron API & Akış** | `FastAPI` + `SSE` | ASGI (`uvicorn`) | `Embedding → Retrieval → Generation` aşama olaylarını, açılır-kapanır kaynak kartlarını ve yanıt token'larını düşük gecikmeyle arayüze aktarır. |

```mermaid
flowchart LR
    UI["v4.0 Pro Karanlık Tema UI<br/>(Multi-Chat · 4 Mod · Accordion · Aksiyonlar)"] -->|"SSE Streaming / + Belge"| API["FastAPI Pre-Load Sunucu<br/>(backend/main.py)"]
    API --> MEM["Kayan Pencere Hafızası<br/>(Son 8 Mesaj / Oturum)"]
    API --> DOC["PyMuPDF (fitz) + DocumentStore<br/>PDF / DOCX / TXT / MD / CSV"]
    API --> RTR["Kesin Ayrımlı 4 Rotalı Router<br/>chat | rag (>=0.45) | code | web"]
    RTR -->|"rag"| EMB["BILGEM-AI/Bilge-embedding-1B<br/>(CUDA FP16 · Batch=64)"]
    RTR -->|"web"| WEB["ddgs (tr-tr) + Wikipedia TR<br/>(>= 0.35 Benzerlik Filtresi)"]
    MEM --> LLM["unsloth/Qwen3-8B-bnb-4bit<br/>(Hazır 4-bit · enable_thinking=False · SSE)"]
    EMB --> LLM
    WEB --> LLM
    RTR -->|"chat / code"| LLM
    LLM -->|"event: stage / sources / token / done"| UI
```

### Güncel Klasör Yapısı

```text
├── backend/
│   ├── __init__.py
│   ├── config.py                  # .env yapılandırması (v4.0 Pro, EMBEDDING=cuda, HF_TRANSFER=1, WEB_MIN=0.35)
│   ├── schemas.py                 # Pydantic v2 istek/yanıt (mode, session_id, history, ms ölçümleri)
│   ├── document_store.py          # PyMuPDF (fitz) + DOCX/TXT/MD/CSV hızlı okuma & parçalama
│   ├── tools.py                   # AST matematik, TR tarih/saat, ddgs + TR Wikipedia + BeautifulSoup HTML sayfa okuma
│   ├── bilge_engine.py            # Pre-loaded Bilge-1B (CUDA FP16) + unsloth/Qwen3-8B-bnb-4bit, <think> filtresi & SSE
│   └── main.py                    # Asenkron FastAPI (/api/chat, /api/chat/stream, /api/modes, /api/documents)
├── frontend/
│   ├── index.html                 # v4.0 Pro UI: 5 Temalı Ayarlar (⚙️) çekmecesi, Multi-Chat, 4 Mod, '+' belge butonu
│   ├── styles.css                 # Dinamik CSS değişkenleri (:root & [data-theme]), editöryal akış, 100dvh scroll
│   └── app.js                     # LocalStorage Tema/Multi-Chat, SSE, Kopyala/Regenerate/.md İndir, Esc, Smart Scroll
├── notebooks/
│   └── bilgem_colab_server.ipynb  # Colab T4 Pre-Load + /tmp/uvicorn.log + Token gerektirmeyen Cloudflare Tunnel
├── tests/
│   ├── test_suite.py              # 23 senaryolu pytest otomatik test paketi
│   └── run_and_report.py          # Otomatik docs/test_raporu.md rapor üreticisi
├── docs/
│   ├── PROJE_RAPORU.md            # v4.0 Pro final proje raporu
│   ├── test_raporu.md             # Gerçek API çağrılarıyla üretilen 20/20 otomatik test raporu
│   ├── canli_sunum_rehberi.md     # Mimari + canlı sunum ve soru-cevap rehberi
│   └── screenshots/               # Uygulama ekran görüntüleri klasörü
├── .env.example                   # Ortam değişkenleri şablonu (gerçek anahtar içermez)
├── .gitignore                     # .env ve geçici dosya koruması
├── requirements.txt               # %100 BİLGE Python bağımlılıkları (PyMuPDF dâhil, Vision yok)
└── README.md
```

---

## 2. Kurulum ve Çalıştırma

### A) Google Colab (Ücretsiz T4 GPU) — Önerilen Canlı Çalıştırma
1. Sayfanın üstündeki **Open In Colab — T4 GPU Canlı Sunucu** rozetine tıklayarak [`notebooks/bilgem_colab_server.ipynb`](notebooks/bilgem_colab_server.ipynb) dosyasını açın.
2. Üst menüden **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçeneğini aktif edin.
3. Sol menüdeki **Secrets (Anahtar)** bölümüne yalnızca Hugging Face erişim anahtarınızı `HF_TOKEN` adıyla ekleyin ve *"Not defteri erişimi"* anahtarını açın (ek ngrok hesabı veya tünel token'ı gerekmez).
4. **Çalışma zamanı → Tümünü çalıştır** seçeneğini başlatın; `/tmp/uvicorn.log` üzerinden model yükleme ilerlemesini canlı olarak izleyebilirsiniz.

> **ÖNEMLİ NOT — İlk Kurulum Süresi:** `hf_transfer` (`HF_HUB_ENABLE_HF_TRANSFER=1`) yüksek hızlı indirme ve hazır 4-bit sıkıştırılmış `unsloth/Qwen3-8B-bnb-4bit` (~5.5 GB) + `Bilge-embedding-1B` (CUDA FP16) ön yüklemesi (*pre-load*) sayesinde ilk başlatma yalnızca **yaklaşık 2–3 dakika** sürer. Bu süre tamamlandığında tıklanabilir `https://....trycloudflare.com` canlı web arayüzü bağlantısı otomatik olarak ekranda görünür ve bundan sonraki tüm belge tarama ve sohbet yanıtları **saniyeler içinde** gelir.

> **Cloudflare Link İpucu:** Oluşan `trycloudflare.com` bağlantısı açılırken geçici bir DNS yayılım gecikmesi (`DNS_PROBE_FINISHED_NXDOMAIN` vb.) görürseniz **15–20 saniye bekleyip** linki **Gizli Sekmede (Incognito)** açın veya cihazınızda **Cloudflare `1.1.1.1` DNS** kullanın.

### B) Yerel Bilgisayarda Hızlı Çalıştırma
```bash
git clone https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL.git
cd Yapay_zeka_uygulamalar-_BL237_FINAL

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env

uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
Tarayıcıdan **`http://localhost:8000`** adresini açarak v4.0 Pro arayüzünü anında kullanabilirsiniz (düşük VRAM'li dizüstü bilgisayarlarda `BILGE_MODE=auto` otomatik olarak yerel hızlı moda geçer).

---

## 3. Test ve Değerlendirme

Sistem, [`tests/test_suite.py`](tests/test_suite.py) ve [`tests/run_and_report.py`](tests/run_and_report.py) ile **23 farklı senaryoda** gerçek FastAPI uç noktaları üzerinden uçtan uca doğrulanmıştır:

```bash
pytest -v tests/test_suite.py
python tests/run_and_report.py
```

| Test Kapsamı | Senaryo ID'leri | Sonuç |
| :--- | :--- | :---: |
| Sağlık (`models_ready`, `pymupdf`), `v4.0 Pro` UI & Gizlilik Sızıntı Kontrolü | `T01` | **BAŞARILI** |
| Normal, Karmaşık ve 4900+ Karakter Uzun Türkçe Belge RAG | `T02`, `T03`, `T04` | **BAŞARILI** |
| Çok Formatlı Yükleme (PDF/DOCX/TXT/MD/CSV) & Görsel/Geçersiz Dosya Reddi | `T05`, `T06` | **BAŞARILI** |
| Boş/Aşırı Uzun Girdi/Geçersiz Mod, AST Kod Enjeksiyonu & TR Tarih/Saat | `T07`, `T08`, `T09` | **BAŞARILI** |
| SSE Streaming (3 Aşama), Canlı Web Sentezi & 10 Sorgu Hız Benchmark | `T10`, `T11`, `T12` | **BAŞARILI** |
| Gündelik Sohbet & Tanıtım Router Koruması (Web/RAG/Bing Kapalı) | `T13` | **BAŞARILI** |
| PyMuPDF Toplu PDF (9 sayfa) + DOCX + TXT Tarama & İndeksleme Hız Testi | `T14` | **BAŞARILI** |
| Sohbet İçi `+` PDF Eklentisi (`read_ms` / `index_ms`) & Kodlama (`code`) | `T15` | **BAŞARILI** |
| Oyun/Genel Bilgi Web Sentezi (`"LoL oyununu biliyor musun?"`) & Özgür Sohbet | `T16`, `T17` | **BAŞARILI** |
| Çok Turlu Kayan Pencere Hafızası (Kod Güncelleme, Kısaltma, 8 Mesaj Sınırı) | `T18` | **BAŞARILI** |
| 4 Tek Tıkla Asistan Modu (`Genel`, `Analist`, `Kodlama`, `Özetleyici`) | `T19` | **BAŞARILI** |
| Web Zaman Aşımı Dayanıklılığı (Graceful Fallback) & Router Kesin Ayrımı | `T20` | **BAŞARILI** |
| Stop Token Listesi, `StoppingCriteria`, Akıllı Token Limitleri & Meta-Yorum Koruması | `T21` | **BAŞARILI** |
| Kesin Web Kalite Filtresi (`>= 0.35` Benzerlik Eşiği ile Çöp Sonuç Eleme) | `T22` | **BAŞARILI** |
| Gerçek Web Sayfası Okuma (BeautifulSoup), Router & 5 Temalı Ayarlar Paneli UI | `T23` | **BAŞARILI** |

- Otomatik üretilen detaylı test raporu: **[docs/test_raporu.md](docs/test_raporu.md)**
- Final proje raporu: **[docs/PROJE_RAPORU.md](docs/PROJE_RAPORU.md)**
- Canlı sunum ve kod hâkimiyeti rehberi: **[docs/canli_sunum_rehberi.md](docs/canli_sunum_rehberi.md)**

---

## 4. Ekran Görüntüleri, Video ve Bağlantılar

- **GitHub Deposu:** https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL
- **YouTube Tanıtım Videosu:** [YouTube Tanıtım Videosu Linki Buraya Eklenecek]

> **Video Çekimi Gizlilik Hatırlatması:** Tanıtım videosu kaydı sırasında `.env` dosyası, terminaldeki gizli değişkenler ve Colab **Secrets** (`HF_TOKEN`) paneli kesinlikle ekranda görünmemelidir.

### Uygulama Ekran Görüntüleri

#### 1. Bakır Grafit (Varsayılan) Editöryal Sohbet Arayüzü (`chat` Rotası)
![Bakır Grafit Editöryal Sohbet ve Canlı Arayüz](docs/screenshots/01_sohbet_ve_arayuz.png)

#### 2. Orman Adaçayı Teması, Analist Modu ve Açılır-Kapanır Kaynak Çekmecesi (`rag` Rotası)
![Orman Adaçayı Teması ve BİLGE-1B Kaynak Çekmecesi](docs/screenshots/02_pdf_okuma_rag.png)

#### 3. Kağıt (Açık Tema), Kodlama Modu ve Yüksek Kontrastlı Kod Bloğu (`code` Rotası)
![Kağıt Açık Tema ve Highlight.js Kod Bloğu](docs/screenshots/03_kod_yazma.png)

#### 4. Dinamik 5 Temalı Ayarlar Paneli (⚙️), Özel Vurgu Rengi ve Hoş Geldin Ekranı
![5 Temalı Ayarlar Paneli ve Hoş Geldin Ekranı](docs/screenshots/04_belge_havuzu_ve_ayarlar.png)

---

## 5. Güvenlik, Yapay Zekâ Desteği ve Kaynakça

### Gizlilik ve Güvenlik Beyanı
- Bu repoda **hiçbir API anahtarı, Hugging Face token'ı, tünel anahtarı, şifre veya kişisel veri bulunmamaktadır**.
- Tüm gizli değişkenler yalnızca yerel `.env` dosyasından (`.gitignore` içinde tanımlıdır) veya Google Colab **Secrets** üzerinden okunur; repoda yalnızca boş şablon olarak [`.env.example`](.env.example) yer alır.
- Otomatik gizli veri taraması (`0` bulgu), görsel uzantı reddi ve AST tabanlı matematik enjeksiyon koruması ile güvenlik doğrulanmıştır.

### Yapay Zekâ Desteği Şeffaflık Bildirimi
Bu projenin v4.0 Pro mimari yükseltmesi, çok turlu hafıza ve mod seçicili FastAPI backend, çoklu sohbetli modern karanlık tema frontend kodlaması, 20 senaryolu otomatik test paketinin hazırlanması ve teknik dokümantasyonun güncellenmesi süreçlerinde yapay zekâ geliştirme asistanından destek alınmıştır. Üretilen tüm kodlar yerel ortamda çalıştırılarak test edilmiş, tespit edilen hatalar düzeltilmiş ve nihai doğrulama yapılmıştır.

### Kaynakça
- **TÜBİTAK BİLGEM — Bilge-embedding-1B:** https://huggingface.co/BILGEM-AI/Bilge-embedding-1B
- **Unsloth / Qwen — Qwen3-8B (Hazır 4-bit BnB):** https://huggingface.co/unsloth/Qwen3-8B-bnb-4bit
- **FastAPI (ASGI & SSE Streaming):** https://fastapi.tiangolo.com/
- **PyMuPDF (`fitz`) Hızlı PDF Motoru:** https://pymupdf.readthedocs.io/
- **Sentence-Transformers & Hugging Face Transformers / BitsAndBytes:** https://www.sbert.net/ · https://huggingface.co/docs/transformers/
- **python-docx & PyPDF:** https://python-docx.readthedocs.io/ · https://pypdf.readthedocs.io/
- **Highlight.js & Cloudflare Quick Tunnel:** https://highlightjs.org/ · https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/
- **Türkçe Wikipedia MediaWiki API & DuckDuckGo Search:** https://tr.wikipedia.org/w/api.php
