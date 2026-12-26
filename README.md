<div align="center">

<img src="assets/bilgem-banner.svg" alt="BİLGEM AI v4.0 Pro Banner" width="100%" />

<br />
<br />

**Türkçe odaklı, `Bilge-embedding-1B` (CUDA) + `Qwen3-8B` (4-bit) tabanlı; hızlı belge analizi (RAG), gerçek web sayfası okuma ve 5 temalı modern arayüz sunan yapay zekâ asistanı.**

<p>
  <a href="https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/notebooks/bilgem_colab_server.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" />
  </a>
  <img src="https://img.shields.io/badge/S%C3%BCr%C3%BCm-v4.0%20Pro-D98245?style=flat" alt="Sürüm v4.0 Pro" />
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/FastAPI-Async%20SSE-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/PyTorch-CUDA%20FP16%20%2F%204--bit-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch CUDA" />
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache%202.0-2FA89B" alt="License Apache 2.0" />
  </a>
  <a href="docs/test_raporu.md">
    <img src="https://img.shields.io/badge/Testler-23%2F23%20Ba%C5%9Far%C4%B1l%C4%B1-22c55e" alt="Testler 23/23 Başarılı" />
  </a>
</p>

</div>

---

## İçindekiler

- [Öne Çıkan Özellikler](#öne-çıkan-özellikler)
- [Sistem Mimarisi](#sistem-mimarisi)
- [Ekran Görüntüleri](#ekran-görüntüleri)
- [Kullanılan Modeller ve Teknoloji Yığını](#kullanılan-modeller-ve-teknoloji-yığını)
- [Hızlı Başlangıç](#hızlı-başlangıç)
- [Proje Klasör Yapısı](#proje-klasör-yapısı)
- [Test ve Performans](#test-ve-performans)
- [Sürüm Geçmişi ve Yol Haritası](#sürüm-geçmişi-ve-yol-haritası)
- [Tanıtım Videosu](#tanıtım-videosu)
- [Geliştirici, Yapay Zekâ Desteği, Lisans ve Kaynakça](#geliştirici-yapay-zekâ-desteği-lisans-ve-kaynakça)

---

## Öne Çıkan Özellikler

- **Türkçe Anlamsal RAG (`Bilge-embedding-1B` · CUDA FP16):** TÜBİTAK BİLGEM tarafından geliştirilen 1B parametreli embedding modeliyle `%76 vektör + %24 Türkçe kök` hibrit skorlaması yapar; `rag` rotası yalnızca belge yüklendiğinde veya yüksek benzerlik (`>= 0.45`) bulunduğunda tetiklenir.
- **Hızlı & Temiz Üretim (`unsloth/Qwen3-8B-bnb-4bit`):** Hazır 4-bit sıkıştırılmış model (`~5.5 GB`) `enable_thinking=False` ayarı, `<think>...</think>` akış temizleyicisi ve çoklu `eos_token_id` + `StoppingCriteria` korumasıyla durma sorunu yaşamadan doğal Türkiye Türkçesi üretir.
- **Ultra Hızlı Belge Tarama (`PyMuPDF`):** Mesaj kutusundaki `+` butonu veya sol panel üzerinden **PDF, DOCX, TXT, MD, CSV** dosyalarını milisaniyeler içinde okur, cümle sınırlarını koruyarak parçalar ve toplu vektörleştirir.
- **Gerçek Web Sayfası Okuma & Sıfır Halüsinasyon Kalkanı:** `ddgs` (`region="tr-tr"`) ve Türkçe Wikipedia API'den gelen en alakalı ilk 2 sayfanın gerçek HTML içeriği `httpx` + `BeautifulSoup` (`4 sn` timeout) ile temizlenip `~2000` karakterlik metne dönüştürülür; `Bilge-1B` benzerliği `< 0.35` olan çöp sonuçlar tamamen elenir ve modele metinde geçmeyen detayları uydurmama kuralı verilir.
- **Çok Turlu Hafıza & 4 Asistan Modu:** Oturum başına son 8 mesajlık kayan pencere hafızası (*Sliding Window Memory*) ve tek tıkla seçilebilen **`💬 Genel`**, **`📄 Analist`**, **`💻 Kodlama`**, **`⚡ Özetleyici`** modları.
- **5 Temalı Dinamik Ayarlar Paneli (`⚙️`):** `Bakır Grafit`, `Orman Adaçayı`, `Gece İndigo`, `Bordo Antrasit` ve `Kağıt (Açık Tema)` hazır paletleri, özel vurgu renk seçicisi, yazı boyutu, mesaj aralığı, noktalı grid dokusu ve parlamasız (`no-flash`) `localStorage` kalıcılığı.
- **Profesyonel Sohbet UX:** Çoklu sohbet geçmişi (`+ Yeni Sohbet`), 4 hızlı başlangıç kartı, açılır-kapanır kaynak çekmecesi, her AI yanıtı altında **Kopyala / Yeniden Üret / `.md` İndir** butonları, Highlight.js + canlı HTML/CSS/JS önizleme, `Esc` ile akış durdurma ve akıllı scroll kilidi.
- **Token Gerektirmeyen Canlı Erişim:** Google Colab T4 GPU üzerinde hesap/token istemeyen **Cloudflare Quick Tunnel** (`trycloudflare.com`).

---

## Sistem Mimarisi

```mermaid
flowchart LR
    U["Kullanıcı Tarayıcısı<br/>5 Temalı Editöryal UI"] -->|"HTTPS / SSE"| CF["Cloudflare Quick Tunnel<br/>(Token Gerektirmez)"]
    CF --> API["FastAPI Pre-Load Sunucu<br/>(backend/main.py)"]
    API --> RTR["Bilge-1B (CUDA FP16)<br/>4 Rotalı Akıllı Router"]
    RTR -->|"chat"| CHAT["Doğrudan Sohbet<br/>(Son 8 Mesaj Hafıza)"]
    RTR -->|"rag (>= 0.45)"| RAG["PyMuPDF + Belge Havuzu<br/>(PDF/DOCX/TXT/MD/CSV)"]
    RTR -->|"code"| CODE["Kodlama Modu<br/>(Highlight.js + Önizle)"]
    RTR -->|"web (>= 0.35)"| WEB["ddgs + Wikipedia TR<br/>+ BeautifulSoup HTML Okuma"]
    CHAT --> LLM["Qwen3-8B (4-bit NF4)<br/>enable_thinking=False"]
    RAG --> LLM
    CODE --> LLM
    WEB --> LLM
    LLM -->|"SSE Stream (stage / sources / token / done)"| U
```

---

## Ekran Görüntüleri

| Görünüm | Görünüm |
| :---: | :---: |
| ![Bakır Grafit Genel Sohbet](docs/screenshots/01_genel_sohbet.png)<br />**1. Genel Sohbet (`Bakır Grafit`):** Sol bakır vurgu çizgili editöryal akış, çoklu sohbet geçmişi ve mesaj aksiyon çubuğu. | ![5 Temalı Ayarlar Çekmecesi](docs/screenshots/02_tema_ayarlari.png)<br />**2. Ayarlar Paneli (`⚙️`):** 5 hazır tema paleti, özel vurgu renk seçicisi, yazı boyutu, mesaj aralığı ve noktalı grid ayarı. |
| ![Belge RAG ve Kaynak Çekmecesi](docs/screenshots/03_belge_rag_analizi.png)<br />**3. Belge / RAG Analizi (`Orman Adaçayı`):** `+` butonuyla belge yükleme, `Analist` modu ve açılır-kapanır kaynak çekmecesi. | ![Kodlama ve Highlight.js](docs/screenshots/04_kod_yazma.png)<br />**4. Kodlama Modu (`Bakır Grafit`):** Sözdizimi renklendirmeli Python kod bloğu ve tek tıkla kopyalama. |

<div align="center">

![Kağıt Açık Tema Görünümü](docs/screenshots/05_acik_tema_kagit.png)

**5. Kağıt (Açık Tema):** Kırık beyaz editöryal zemin üzerinde yüksek kontrastlı okuma ve kod renklendirme görünümü.

</div>

---

## Kullanılan Modeller ve Teknoloji Yığını

> **Lisans Notu:** Bu deponun kaynak kodları [Apache 2.0](LICENSE) lisanslıdır. Kullanılan üçüncü parti yapay zekâ model ağırlıkları kendi yayıncılarının lisans koşullarına tabidir.

| Bileşen | Model / Kütüphane | Görev | Donanım / Hassasiyet | Lisans |
| :--- | :--- | :--- | :--- | :--- |
| **Embedding & RAG** | [`BILGEM-AI/Bilge-embedding-1B`](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) | Türkçe anlamsal belge arama, web skorlama ve yönlendirme | CUDA `FP16` (`batch_size=64`) | Model Kartı Lisansı (TÜBİTAK BİLGEM) |
| **Üretim LLM** | [`unsloth/Qwen3-8B-bnb-4bit`](https://huggingface.co/unsloth/Qwen3-8B-bnb-4bit) | Türkçe sohbet, belge sentezi, kodlama (`enable_thinking=False`) | CUDA Hazır `4-bit` (~5.5 GB VRAM) | Apache 2.0 |
| **API & Streaming** | `FastAPI` + `Uvicorn` | Asenkron REST ve gerçek zamanlı SSE token akışı | ASGI (Python 3.11+) | MIT / BSD |
| **Belge Okuma** | `PyMuPDF (fitz)` + `python-docx` + `pypdf` | PDF, DOCX, TXT, MD, CSV hızlı metin çıkarımı | C++ / CPU | AGPL / MIT / BSD |
| **Web Okuma** | `ddgs` + `httpx` + `BeautifulSoup4` + Wikipedia API | Arama, 4 sn timeout ile HTML temizleme ve `>= 0.35` filtreleme | Asenkron HTTP | MIT / BSD |
| **Canlı Tünel** | `Cloudflare Quick Tunnel` (`cloudflared`) | Colab'dan token gerektirmeyen HTTPS web arayüzü yayını | Ücretsiz Quick Tunnel | Apache 2.0 |

---

## Hızlı Başlangıç

### A) Google Colab (Ücretsiz T4 GPU — Önerilen)

1. Üstteki **Open In Colab** rozetine tıklayarak [`notebooks/bilgem_colab_server.ipynb`](notebooks/bilgem_colab_server.ipynb) dosyasını açın.
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçeneğini seçin.
3. Sol menüdeki **Secrets (Anahtar)** bölümüne Hugging Face erişim anahtarınızı `HF_TOKEN` adıyla ekleyin ve **Not defteri erişimi** anahtarını açın (ek tünel/ngrok token'ı gerekmez).
4. **Çalışma zamanı → Tümünü çalıştır** komutunu verin; `/tmp/uvicorn.log` üzerinden model yükleme ilerlemesini canlı izleyin.

> **İlk Başlatma Süresi Notu:** `hf_transfer` (`HF_HUB_ENABLE_HF_TRANSFER=1`) ile paralel indirme ve hazır 4-bit `unsloth/Qwen3-8B-bnb-4bit` + `Bilge-embedding-1B` ön yüklemesi (*pre-load*) ilk kurulumda **yaklaşık 2–3 dakika** sürer. Hazır olduğunda tıklanabilir `https://....trycloudflare.com` bağlantısı ekranda görünür ve sonraki tüm yanıtlar saniyeler içinde gelir.

<details>
<summary><strong>Sorun Giderme: Cloudflare Quick Tunnel DNS Gecikmesi</strong></summary>

Yeni oluşturulan `*.trycloudflare.com` adresi ilk açılışta tarayıcıda geçici olarak `DNS_PROBE_FINISHED_NXDOMAIN` verirse:
- 15–20 saniye bekleyip sayfayı yenileyin,
- Bağlantıyı **Gizli Sekmede (Incognito)** açın, veya
- Cihazınızda **Cloudflare `1.1.1.1`** DNS sunucusunu kullanın.

</details>

### B) Yerel Bilgisayarda Çalıştırma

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

Tarayıcıda **`http://localhost:8000`** adresini açabilirsiniz. Düşük VRAM'li cihazlarda `BILGE_MODE=auto` otomatik olarak yerel hızlı CPU moduna geçer.

---

## Proje Klasör Yapısı

```text
Yapay_zeka_uygulamalar-_BL237_FINAL/
├── .github/
│   └── workflows/
│       └── ci.yml                       # CPU tabanlı sözdizimi, notebook JSON, SVG ve güvenlik CI
├── assets/
│   ├── bilgem-banner.svg                # Bakır Grafit yatay README banner (1200x320)
│   └── bilgem-logo.svg                  # Minimalist geometrik BİLGE monogramı (512x512)
├── backend/
│   ├── __init__.py
│   ├── bilge_engine.py                  # Bilge-1B (CUDA) + Qwen3-8B (4-bit), 4 mod, hafıza, router & SSE
│   ├── config.py                        # .env tabanlı yapılandırma (HF_TRANSFER=1, WEB_MIN_SCORE=0.35)
│   ├── document_store.py                # PyMuPDF (fitz) + DOCX/TXT/MD/CSV okuma ve parçalama
│   ├── main.py                          # Asenkron FastAPI REST/SSE uç noktaları ve frontend servisi
│   ├── schemas.py                       # Pydantic v2 istek/yanıt veri modelleri
│   └── tools.py                         # AST matematik, TR tarih/saat, ddgs + Wikipedia + BeautifulSoup
├── docs/
│   ├── screenshots/
│   │   ├── 01_genel_sohbet.png          # Bakır Grafit varsayılan sohbet görünümü
│   │   ├── 02_tema_ayarlari.png         # Açık Ayarlar (⚙️) çekmecesi ve 5 tema paleti
│   │   ├── 03_belge_rag_analizi.png     # Belge yükleme, Analist modu ve kaynak çekmecesi
│   │   ├── 04_kod_yazma.png             # Highlight.js kod bloğu ve kopyalama
│   │   └── 05_acik_tema_kagit.png       # Kağıt (Açık Tema) okuma ve kod görünümü
│   ├── PROJE_RAPORU.md                  # Teknik mimari ve final proje raporu
│   ├── canli_sunum_rehberi.md           # Canlı sunum akışı ve soru-cevap notları
│   └── test_raporu.md                   # Otomatik üretilen 23/23 gerçek API test raporu
├── frontend/
│   ├── app.js                           # Multi-Chat, 5 tema kalıcılığı, SSE, aksiyonlar, akıllı scroll
│   ├── index.html                       # Parlamasız tema yükleyici, Ayarlar (⚙️) çekmecesi, mod seçici
│   └── styles.css                       # :root & [data-theme] dinamik CSS değişkenleri ve editöryal akış
├── notebooks/
│   └── bilgem_colab_server.ipynb        # Colab T4 Pre-Load + /tmp/uvicorn.log + Cloudflare Quick Tunnel
├── tests/
│   ├── __init__.py
│   ├── run_and_report.py                # Otomatik docs/test_raporu.md üreticisi
│   └── test_suite.py                    # 23 senaryolu uçtan uca pytest test paketi
├── .env.example                         # Gizli değer içermeyen ortam değişkeni şablonu
├── .gitignore
├── CHANGELOG.md                         # v2.0 -> v4.0 Pro sürüm geçmişi
├── LICENSE                              # Apache License 2.0
├── README.md
└── requirements.txt
```

---

## Test ve Performans

Tüm uç noktalar [`tests/test_suite.py`](tests/test_suite.py) ve [`tests/run_and_report.py`](tests/run_and_report.py) üzerinden gerçek FastAPI `TestClient` ile doğrulanır:

```bash
pytest -v tests/test_suite.py
python tests/run_and_report.py
```

Aşağıdaki ölçümler doğrudan [`docs/test_raporu.md`](docs/test_raporu.md) gerçek test koşumundan alınmıştır:

| Ölçüm | Gerçek Sonuç | Bağlam |
| :--- | :--- | :--- |
| **Otomatik Test Başarısı** | **23 / 23 BAŞARILI** | Sağlık, RAG, PDF/DOCX, AST güvenlik, hafıza, 4 mod, `<think>` filtresi, web scraping, 5 tema UI |
| **10 Ardışık Sorgu Gecikmesi (`T12`)** | Ort. `208.65 ms` (Min `15.25 ms`, P95 `310.64 ms`) | `BILGE_MODE=local_light` uçtan uca API çağrısı |
| **Toplu Belge Tarama (`T14`)** | Okuma `11.73 ms` · İndeks `381.22 ms` · Toplam `466.4 ms` | 9 sayfa PDF (`PyMuPDF`) + 24 paragraf DOCX + 60 satır TXT (`+17` parça) |
| **Tekil `+` PDF Okuma (`T15`)** | `1.25 ms` okuma | `POST /api/attachments/prepare` (`PyMuPDF`) |
| **T4 GPU (15 GB) VRAM Bütçesi** | `Bilge-1B` FP16 (~2 GB) + `Qwen3-8B` 4-bit (~5.5 GB) | ~6.5 GB boş KV cache alanı (OOM korumalı) |

---

## Sürüm Geçmişi ve Yol Haritası

Detaylı sürüm notları için **[CHANGELOG.md](CHANGELOG.md)** dosyasını inceleyebilirsiniz.

### Bilinen Sınırlar
- **8B Model Bilgi Sınırı:** Yerel 4-bit 8B modelin yerleşik bilgisi eğitim kesim tarihiyle sınırlıdır; güncel olaylarda web araması açıksa gerçek sayfa içeriği çekilir, erişilemezse model uydurma yapmadan bilgi eksikliğini belirtir.
- **Web Scraping Zaman Aşımı & Engeller:** Bazı siteler bot koruması veya `4 sn` zaman aşımı nedeniyle tam HTML döndürmeyebilir; bu durumda temiz arama/Wikipedia özetine veya model bilgisine güvenli düşüş yapılır.
- **Taranmış Görüntü PDF'leri:** Dijital metin katmanı olmayan fotoğraf tabanlı PDF'ler için yerleşik OCR bulunmamaktadır.

### Yol Haritası
- [ ] Taranmış PDF belgeleri için opsiyonel hafif OCR katmanı
- [ ] Kalıcı disk tabanlı vektör deposu (oturum kapandığında belgelerin korunması)
- [ ] Çoklu belge karşılaştırma ve tablo çıkarma iyileştirmeleri

---

## Tanıtım Videosu

- **YouTube Tanıtım Videosu:** [YouTube Tanıtım Videosu Linki Buraya Eklenecek]

---

## Geliştirici, Yapay Zekâ Desteği, Lisans ve Kaynakça

- **Geliştirici:** **Yusufu Ziya İnan** ([@58yusuf58](https://github.com/58yusuf58))
- **Akademik Bağlam:** BL237 Yapay Zekâ Uygulamaları Final Projesi · [Proje Raporu](docs/PROJE_RAPORU.md) · [Test Raporu](docs/test_raporu.md)
- **Yapay Zekâ Desteği Şeffaflık Beyanı:** Bu projenin mimari tasarımı, FastAPI backend, çok temalı web arayüzü, otomatik test paketi ve dokümantasyon süreçlerinde yapay zekâ geliştirme asistanından destek alınmıştır. Tüm kodlar yerel ve canlı testlerden geçirilerek doğrulanmıştır.
- **Güvenlik:** Repoda hiçbir API anahtarı, token veya gizli veri bulunmamaktadır; tüm gizli anahtarlar `.env` (Git dışı) veya Colab Secrets üzerinden okunur.
- **Lisans:** Proje kaynak kodu [Apache License 2.0](LICENSE) ile lisanslanmıştır. Üçüncü parti model ağırlıkları kendi lisanslarına tabidir.

### Kaynakça
- TÜBİTAK BİLGEM — [Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B)
- Unsloth / Qwen — [unsloth/Qwen3-8B-bnb-4bit](https://huggingface.co/unsloth/Qwen3-8B-bnb-4bit)
- [FastAPI](https://fastapi.tiangolo.com/) · [PyMuPDF (`fitz`)](https://pymupdf.readthedocs.io/) · [Sentence-Transformers](https://www.sbert.net/) · [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [BeautifulSoup4](https://www.crummy.com/software/BeautifulSoup/) · [Highlight.js](https://highlightjs.org/) · [Cloudflare Quick Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/) · [Türkçe Wikipedia API](https://tr.wikipedia.org/w/api.php)
