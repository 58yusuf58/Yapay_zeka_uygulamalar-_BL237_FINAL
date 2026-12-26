[![Open In Colab — T4 GPU Canlı Sunucu](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/notebooks/bilgem_colab_server.ipynb)
![Sürüm](https://img.shields.io/badge/S%C3%BCr%C3%BCm-v3.2%20(%25100%20B%C4%B0LGE)-38bdf8)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Async%20SSE-009688?logo=fastapi&logoColor=white)
![Cloudflare Tunnel](https://img.shields.io/badge/Canl%C4%B1%20T%C3%BCnel-Cloudflare%20Quick%20Tunnel-F38020?logo=cloudflare&logoColor=white)
![Testler](https://img.shields.io/badge/Testler-17%2F17%20Ba%C5%9Far%C4%B1l%C4%B1-22c55e)

# BİLGEM AI v3.2 — %100 BİLGE Tabanlı Hızlı Belge & Sohbet Asistanı

**BİLGEM AI v3.2**, tüm görsel (Vision) yüklerinden arındırılmış, yalnızca **%100 BİLGE ekosistemi** üzerine inşa edilmiş ultra hızlı bir Türkçe belge tarama (RAG), doğal sohbet ve temel kodlama asistanıdır.

### Öne Çıkan Özellikler
- **%100 BİLGE Çekirdek Yığını:** Semantik arama ve hibrit RAG için **`BILGEM-AI/Bilge-embedding-1B`** (CUDA, FP16), doğal Türkçe sohbet ve üretim için BİLGE-9B tabanlı **`OrkhonAI/Tigin-9B-Instruct`** (4-bit NF4).
- **Ön Yüklemeli (Pre-Load) Mimari:** Her iki model sunucu açılışında GPU belleğine yüklenir; ilk soruda donma veya bekleme yaşanmaz, yanıtlar **Server-Sent Events (SSE)** ile gerçek zamanlı akar.
- **Ultra Hızlı Belge Tarama:** **PDF (`PyMuPDF / fitz`), DOCX, TXT, MD ve CSV** belgelerini milisaniyeler içinde okur, cümle sınırlarını koruyarak parçalar, `Bilge-embedding-1B` ile toplu (`batch_size=64`) vektörleştirir ve okuma/indeksleme süresini (`ms`) kullanıcıya gösterir.
- **4 Rotalı Akıllı Router (`chat | rag | code | web`):** *"naber"*, *"selam"*, *"sen kimsin"* gibi gündelik mesajlar asla web aramasına veya alakasız RAG kaynaklarına düşmez.
- **Temel Kodlama & Canlı Önizleme:** **Highlight.js** sözdizimi renklendirme, dil etiketi, tek tıkla **Kopyala** butonu ve HTML/CSS/JS için korumalı (sandboxed) **Önizle** penceresi.
- **Token Gerektirmeyen Canlı Erişim:** Google Colab T4 GPU üzerinde hesap veya ngrok token gerektirmeyen **Cloudflare Quick Tunnel** (`trycloudflare.com`) bağlantısı.
- **Modern Karanlık Tema Arayüz:** Glassmorphism kartlar, canlı 3 aşamalı durum çubuğu (`Embedding → Retrieval → Generation`), `ms` yanıt süresi sayacı ve mesaj kutusunun solunda `+` belge ekleme butonu.

---

## 1. Sistem Mimarisi ve BİLGE Entegrasyonu

### Modeller Nerede ve Nasıl Kullanılır?

| Bileşen | Model / Motor | Çalışma Hassasiyeti | Sistemdeki Görevi |
| :--- | :--- | :--- | :--- |
| **Anlamsal Arama & RAG** | `BILGEM-AI/Bilge-embedding-1B` | CUDA `FP16` (`batch_size=64`) | Yüklenen belgeleri `encode_document()` ile vektörleştirir, kullanıcı sorgularını `encode_query()` ile karşılaştırarak `%76 vektör + %24 Türkçe kök` hibrit skorlamasıyla en alakalı kaynak pasajları getirir. |
| **Türkçe Sohbet & Sentez** | `OrkhonAI/Tigin-9B-Instruct` | 4-bit `NF4` (`float16` compute) | Gündelik sohbet (`chat`), temel kodlama (`code`) ve BİLGE-1B'nin getirdiği belge/web bağlamını (`rag`, `web`) `TextIteratorStreamer` üzerinden doğal ve akıcı Türkiye Türkçesiyle gerçek zamanlı yanıtlar. |
| **Hızlı Belge Okuyucu** | `PyMuPDF (fitz)` + `python-docx` | C++ Yerel Bağlayıcı | Çok sayfalı PDF, DOCX, TXT, MD ve CSV dosyalarını milisaniyeler içinde metne dönüştürür (`pypdf` otomatik yedek). |
| **Asenkron API & Akış** | `FastAPI` + `SSE` | ASGI (`uvicorn`) | `Embedding → Retrieval → Generation` aşama olaylarını, kaynak kartlarını ve yanıt token'larını düşük gecikmeyle arayüze aktarır. |

```mermaid
flowchart LR
    UI["Modern Karanlık Tema UI<br/>(frontend/ · + Belge · Highlight.js)"] -->|"SSE Streaming / Upload"| API["FastAPI Pre-Load Sunucu<br/>(backend/main.py)"]
    API --> DOC["PyMuPDF (fitz) + DocumentStore<br/>PDF / DOCX / TXT / MD / CSV"]
    API --> RTR["4 Rotalı Akıllı Router<br/>chat | rag | code | web"]
    RTR -->|"rag"| EMB["BILGEM-AI/Bilge-embedding-1B<br/>(CUDA FP16 · Batch=64)"]
    RTR -->|"web (yalnızca güncel bilgi)"| WEB["Wikipedia TR & Web"]
    EMB --> LLM["OrkhonAI/Tigin-9B-Instruct<br/>(BİLGE-9B · 4-bit NF4 · SSE)"]
    WEB --> LLM
    RTR -->|"chat / code"| LLM
    LLM -->|"event: stage / sources / token / done"| UI
```

### Güncel Klasör Yapısı

```text
├── backend/
│   ├── __init__.py
│   ├── config.py                  # .env tabanlı yapılandırma (sıfır hardcoded secret)
│   ├── schemas.py                 # Pydantic v2 istek/yanıt ve ms ölçüm modelleri
│   ├── document_store.py          # PyMuPDF (fitz) + DOCX/TXT/MD/CSV hızlı okuma & parçalama
│   ├── tools.py                   # Güvenli AST matematik, TR tarih/saat, asenkron web araması
│   ├── bilge_engine.py            # Pre-loaded Bilge-1B + Tigin-9B-Instruct + 4 rotalı router + SSE
│   └── main.py                    # Asenkron FastAPI API + önbelleksiz Frontend sunucusu
├── frontend/
│   ├── index.html                 # Modern karanlık tema, v3.2 (%100 BİLGE) rozeti, '+' belge butonu
│   ├── styles.css                 # Glassmorphism, sabit header/composer, ince scrollbar, Highlight.js
│   └── app.js                     # SSE istemcisi, otomatik kaydırma, okuma/indeksleme ms çipi, Kopyala & Önizle
├── notebooks/
│   └── bilgem_colab_server.ipynb  # Colab T4 Pre-Load + /tmp/uvicorn.log + Cloudflare Quick Tunnel
├── tests/
│   ├── test_suite.py              # 17 senaryolu pytest otomatik test paketi
│   └── run_and_report.py          # Otomatik docs/test_raporu.md rapor üreticisi
├── docs/
│   ├── PROJE_RAPORU.md            # Yönergeye %100 uyumlu final proje raporu
│   ├── test_raporu.md             # Gerçek API çağrılarıyla üretilen otomatik test raporu
│   ├── canli_sunum_rehberi.md     # Satır satır mimari + canlı sunum ve soru-cevap rehberi
│   └── screenshots/               # Uygulama ekran görüntüleri klasörü
├── .env.example                   # Ortam değişkenleri şablonu (gerçek anahtar içermez)
├── .gitignore                     # .env ve geçici dosya koruması
├── requirements.txt               # %100 BİLGE Python bağımlılıkları (PyMuPDF dâhil)
└── README.md
```

---

## 2. Kurulum ve Çalıştırma

### A) Google Colab (Ücretsiz T4 GPU) — Önerilen Canlı Çalıştırma
1. Sayfanın üstündeki **Open In Colab — T4 GPU Canlı Sunucu** rozetine tıklayarak [`notebooks/bilgem_colab_server.ipynb`](notebooks/bilgem_colab_server.ipynb) dosyasını açın.
2. Üst menüden **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçeneğini aktif edin.
3. Sol menüdeki **Secrets (Anahtar)** bölümüne yalnızca Hugging Face erişim anahtarınızı `HF_TOKEN` adıyla ekleyin ve *"Not defteri erişimi"* anahtarını açın (ek ngrok hesabı veya tünel token'ı gerekmez).
4. **Çalışma zamanı → Tümünü çalıştır** seçeneğini başlatın; `/tmp/uvicorn.log` üzerinden model yükleme ilerlemesini canlı olarak izleyebilirsiniz.

> **ÖNEMLİ NOT — İlk Kurulum Süresi:** İlk çalıştırmada Python bağımlılıklarının kurulması ve her iki modelin (`Bilge-embedding-1B` + `OrkhonAI/Tigin-9B-Instruct` 4-bit NF4) GPU belleğine ön yüklenmesi (*pre-load*) nedeniyle ilk başlatma **yaklaşık 5 dakika** sürer. Bu süre tamamlandığında tıklanabilir `https://....trycloudflare.com` canlı web arayüzü bağlantısı otomatik olarak ekranda görünür ve bundan sonraki tüm belge tarama ve sohbet yanıtları **saniyeler içinde** gelir.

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
Tarayıcıdan **`http://localhost:8000`** adresini açarak arayüzü anında kullanabilirsiniz (düşük VRAM'li dizüstü bilgisayarlarda `BILGE_MODE=auto` otomatik olarak yerel hızlı moda geçer).

---

## 3. Test ve Değerlendirme

Sistem, [`tests/test_suite.py`](tests/test_suite.py) ve [`tests/run_and_report.py`](tests/run_and_report.py) ile **17 farklı senaryoda** gerçek FastAPI uç noktaları üzerinden uçtan uca doğrulanmıştır:

```bash
pytest -v tests/test_suite.py
python tests/run_and_report.py
```

| Test Kapsamı | Senaryo ID'leri | Sonuç |
| :--- | :--- | :---: |
| Sağlık (`models_ready`, `pymupdf`), `v3.2` Arayüz & Gizlilik Sızıntı Kontrolü | `T01` | **BAŞARILI** |
| Normal, Karmaşık ve 4900+ Karakter Uzun Türkçe Belge RAG | `T02`, `T03`, `T04` | **BAŞARILI** |
| Çok Formatlı Yükleme (PDF/DOCX/TXT/MD/CSV) & Görsel/Geçersiz Dosya Reddi | `T05`, `T06` | **BAŞARILI** |
| Boş/Aşırı Uzun Girdi, AST Kod Enjeksiyonu Engelleme & TR Tarih/Saat | `T07`, `T08`, `T09` | **BAŞARILI** |
| SSE Streaming (3 Aşama), Canlı Web Fallback & 10 Sorgu Hız Benchmark | `T10`, `T11`, `T12` | **BAŞARILI** |
| Gündelik Sohbet & Tanıtım Router Koruması (Web/RAG/Bing Kapalı) | `T13` | **BAŞARILI** |
| PyMuPDF Toplu PDF (9 sayfa) + DOCX + TXT Tarama & İndeksleme Hız Testi | `T14` | **BAŞARILI** |
| Sohbet İçi `+` PDF Eklentisi (`read_ms` / `index_ms`) & Kodlama (`code`) | `T15` | **BAŞARILI** |
| Oyun/Genel Bilgi Web Sentezi (`"LoL oyununu biliyor musun?"`) & Özgür Sohbet | `T16`, `T17` | **BAŞARILI** |

- Otomatik üretilen detaylı test raporu: **[docs/test_raporu.md](docs/test_raporu.md)**
- Final proje raporu: **[docs/PROJE_RAPORU.md](docs/PROJE_RAPORU.md)**
- Canlı sunum ve kod hâkimiyeti rehberi: **[docs/canli_sunum_rehberi.md](docs/canli_sunum_rehberi.md)**

---

## 4. Ekran Görüntüleri, Video ve Bağlantılar

- **GitHub Deposu:** https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL
- **YouTube Tanıtım Videosu:** [YouTube Tanıtım Videosu Linki Buraya Eklenecek]

> **Video Çekimi Gizlilik Hatırlatması:** Tanıtım videosu kaydı sırasında `.env` dosyası, terminaldeki gizli değişkenler ve Colab **Secrets** (`HF_TOKEN`) paneli kesinlikle ekranda görünmemelidir.

### Uygulama Ekran Görüntüleri

#### 1. Gündelik Türkçe Sohbet ve Canlı Arayüz (`chat` Rotası)
Gündelik ve tanıtım soruları web veya alakasız RAG kaynaklarına düşmeden doğrudan `chat` rotasında akıcı Türkçe yanıt verir; üst durum çubuğunda `Embedding → Retrieval → Generation` aşamaları ve `ms` yanıt süresi canlı izlenir.

![Gündelik Türkçe Sohbet ve Canlı Arayüz](docs/screenshots/01_sohbet_ve_arayuz.png)

#### 2. `+` Butonu ile Hızlı PDF Okuma ve BİLGE-1B Kaynaklı RAG (`rag` Rotası)
Mesaj kutusunun solundaki `+` butonundan yüklenen PDF belgesi PyMuPDF (`fitz`) ile milisaniyeler içinde okunup `Bilge-embedding-1B` bilgi havuzuna indekslenir; yanıtın altında benzerlik yüzdeli kaynak kartları gösterilir.

![Hızlı PDF Okuma ve BİLGE-1B Kaynaklı RAG](docs/screenshots/02_pdf_okuma_rag.png)

#### 3. Temel Kodlama, Highlight.js Sözdizimi Renklendirme ve Kopyalama (`code` Rotası)
Kodlama istekleri `code` rotasına yönlendirilir; dil etiketi, Tokyo Night Highlight.js renklendirmesi ve tek tıkla **Kopyala** butonu ile sunulur.

![Temel Kodlama ve Highlight.js Kod Bloğu](docs/screenshots/03_kod_yazma.png)

#### 4. Belge Havuzu, Arama Ayarları ve Durum Çubukları
Sol panelde çoklu belge yükleme alanı, okuma/indeksleme süresi (`ms`), kaynak listesi, Top-K / benzerlik eşiği kaydırıcıları ve web araması anahtarı; üst ve alt kısımda sabit durum ve mesaj yazma çubukları yer alır.

![Belge Havuzu ve Arama Ayarları](docs/screenshots/04_belge_havuzu_ve_ayarlar.png)

---

## 5. Güvenlik, Yapay Zekâ Desteği ve Kaynakça

### Gizlilik ve Güvenlik Beyanı
- Bu repoda **hiçbir API anahtarı, Hugging Face token'ı, tünel anahtarı, şifre veya kişisel veri bulunmamaktadır**.
- Tüm gizli değişkenler yalnızca yerel `.env` dosyasından (`.gitignore` içinde tanımlıdır) veya Google Colab **Secrets** üzerinden okunur; repoda yalnızca boş şablon olarak [`.env.example`](.env.example) yer alır.
- Otomatik gizli veri taraması (`0` bulgu) ve AST tabanlı matematik enjeksiyon koruması ile güvenlik doğrulanmıştır.

### Yapay Zekâ Desteği Şeffaflık Bildirimi
Bu projenin mimari tasarımı, modüler FastAPI backend ve modern karanlık tema frontend kodlaması, 15 senaryolu otomatik test paketinin hazırlanması ve teknik dokümantasyonun düzenlenmesi süreçlerinde yapay zekâ geliştirme asistanından destek alınmıştır. Üretilen tüm kodlar yerel ortamda çalıştırılarak test edilmiş, tespit edilen hatalar düzeltilmiş ve nihai doğrulama yapılmıştır.

### Kaynakça
- **TÜBİTAK BİLGEM — Bilge-embedding-1B:** https://huggingface.co/BILGEM-AI/Bilge-embedding-1B
- **OrkhonAI — Tigin-9B-Instruct (BİLGE-9B Tabanlı):** https://huggingface.co/OrkhonAI/Tigin-9B-Instruct
- **FastAPI (ASGI & SSE Streaming):** https://fastapi.tiangolo.com/
- **PyMuPDF (`fitz`) Hızlı PDF Motoru:** https://pymupdf.readthedocs.io/
- **Sentence-Transformers & Hugging Face Transformers / BitsAndBytes:** https://www.sbert.net/ · https://huggingface.co/docs/transformers/
- **python-docx & PyPDF:** https://python-docx.readthedocs.io/ · https://pypdf.readthedocs.io/
- **Highlight.js & Cloudflare Quick Tunnel:** https://highlightjs.org/ · https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/
- **Türkçe Wikipedia MediaWiki API:** https://tr.wikipedia.org/w/api.php
