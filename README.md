[![Open In Colab — FastAPI GPU Sunucusu](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/notebooks/bilgem_colab_server.ipynb)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Async%20SSE-009688?logo=fastapi&logoColor=white)
![Cloudflare Tunnel](https://img.shields.io/badge/Colab%20Tunnel-Cloudflare%20Quick%20Tunnel-F38020?logo=cloudflare&logoColor=white)
![Architecture](https://img.shields.io/badge/Stack-100%25%20B%C4%B0LGE-38bdf8)
![Tests](https://img.shields.io/badge/Tests-15%2F15%20Passed-22c55e)

# BİLGEM AI v3.2 (%100 BİLGE) — Ultra Hızlı Belge Tarama & Türkçe Sohbet Asistanı

**GitHub Deposu:** https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL  
**YouTube Tanıtım Videosu:** [YouTube Tanıtım Videosu Linki Buraya Eklenecek]

> **Video Çekimi ve Gizlilik Uyarısı:** Tanıtım videosu kaydı sırasında `.env` dosyası, Colab **Secrets** paneli, `HF_TOKEN` ve `COLAB_API_KEY` değerlerinin ekranda görünmemesine dikkat edin.

---

## 1. Sistem Tasarımı (%100 BİLGE Mimarisi)

**BİLGEM AI v3.2**, tüm görsel/Vision bağımlılıklarından arındırılmış, yalnızca **metin & belge tarama** ve **doğal Türkçe sohbet/kodlama** odaklı %100 BİLGE tabanlı bir yapay zekâ platformudur:

- **Merkez Embedding & RAG:** [`BILGEM-AI/Bilge-embedding-1B`](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) (CUDA, FP16, `batch_size=64` toplu vektörleştirme)
- **Türkçe Sohbet & Üretim:** [`OrkhonAI/Tigin-9B-Instruct`](https://huggingface.co/OrkhonAI/Tigin-9B-Instruct) (BİLGE-9B tabanlı, 4-bit NF4, `float16` compute)
- **Pre-Load (Donmasız Başlatma):** Lazy loading yoktur; Colab T4 GPU açılışında her iki model de belleğe ön yüklenir, ilerleme `/tmp/uvicorn.log` üzerinden canlı gösterilir ve modeller %100 hazır olunca Cloudflare Quick Tunnel linki verilir.
- **Ultra Hızlı Belge Motoru:** PDF dosyaları C++ tabanlı **PyMuPDF (`fitz`)** (yedeği `pypdf`) ile milisaniyeler içinde okunur; DOCX, TXT, MD ve CSV desteklenir.

```mermaid
flowchart LR
    UI["Modern Dark Glassmorphism UI<br/>(v3.2 %100 BİLGE · + Belge Ekle · Highlight.js)"] -->|"SSE Streaming / Upload"| API["FastAPI Pre-Load Sunucu<br/>(backend/main.py)"]
    API --> DOC["PyMuPDF (fitz) + DocumentStore<br/>PDF / DOCX / TXT / MD / CSV"]
    API --> RTR["4 Rotalı Akıllı Router<br/>chat | rag | code | web"]
    RTR -->|"rag"| EMB["BILGEM-AI/Bilge-embedding-1B<br/>(CUDA FP16 · Batch=64)"]
    RTR -->|"web (yalnızca güncel bilgi)"| WEB["Wikipedia TR & Web"]
    EMB --> LLM["OrkhonAI/Tigin-9B-Instruct<br/>(BİLGE-9B · 4-bit NF4 · SSE)"]
    WEB --> LLM
    RTR -->|"chat / code"| LLM
    LLM -->|"event: stage / sources / token / done"| UI
```

### Temiz Klasör Yapısı

```text
├── backend/
│   ├── __init__.py
│   ├── config.py                  # .env tabanlı yapılandırma (sıfır hardcoded secret)
│   ├── schemas.py                 # Pydantic v2 istek/yanıt ve ms ölçüm şemaları
│   ├── document_store.py          # PyMuPDF (fitz) + DOCX/TXT/MD/CSV hızlı okuma & parçalama
│   ├── tools.py                   # Güvenli AST matematik, TR tarih/saat, asenkron web araması
│   ├── bilge_engine.py            # Pre-loaded Bilge-1B + Tigin-9B-Instruct + 4 rotalı router + SSE
│   └── main.py                    # Asenkron FastAPI API + önbelleksiz Frontend sunucusu
├── frontend/
│   ├── index.html                 # Modern karanlık tema, v3.2 (%100 BİLGE) rozeti, '+' belge butonu
│   ├── styles.css                 # Glassmorphism, okuma/indeksleme ms çipi, Highlight.js teması
│   └── app.js                     # SSE istemcisi, 3 aşamalı durum çubuğu, Kopyala & Önizle
├── notebooks/
│   └── bilgem_colab_server.ipynb  # Colab T4 Pre-Load + /tmp/uvicorn.log + Cloudflare Quick Tunnel
├── tests/
│   ├── test_suite.py              # 15 senaryolu pytest test paketi (toplu belge hız testi dâhil)
│   └── run_and_report.py          # Otomatik docs/test_raporu.md üreticisi
├── docs/
│   ├── PROJE_RAPORU.md            # Yönergeye tam uyumlu final proje raporu
│   ├── test_raporu.md             # Otomatik üretilen gerçek test raporu
│   ├── canli_sunum_rehberi.md     # Satır satır mimari + canlı sunum & soru-cevap rehberi
│   └── screenshots/               # Uygulama ekran görüntüleri klasörü
├── .env.example                   # Ortam değişkenleri şablonu (gerçek anahtar içermez)
├── .gitignore                     # .env ve geçici dosya koruması
└── requirements.txt               # %100 BİLGE bağımlılıkları (PyMuPDF dâhil, Vision/Pillow yok)
```

---

## 2. BİLGE Entegrasyonu ve Öne Çıkan Özellikler (v3.2)

| Bileşen | Model / Teknoloji | Görevi |
| :--- | :--- | :--- |
| **Merkez Embedding & RAG** | `BILGEM-AI/Bilge-embedding-1B` (FP16) | CUDA toplu (`batch_size=64`) belge vektörleştirme ve hibrit anlamsal arama |
| **Türkçe Üretim Modeli** | `OrkhonAI/Tigin-9B-Instruct` (4-bit NF4) | Doğal, akıcı Türkiye Türkçesi sohbet, kaynaklı RAG sentezi ve temel kodlama |
| **Hızlı Belge Okuyucu** | `PyMuPDF` (`fitz`) + `python-docx` | PDF, DOCX, TXT, MD ve CSV dosyalarını milisaniyeler içinde parçalama ve ms raporu |
| **4 Rotalı Akıllı Router** | `chat`, `rag`, `code`, `web` | Gündelik sohbet ve tanıtım soruları ASLA web/RAG'a düşmez |
| **Modern Web Arayüzü** | Dark Glassmorphism + Highlight.js | Sol `+` belge butonu, okuma/indeksleme `ms` çipi, 3 aşamalı durum çubuğu, Kopyala & Önizle |
| **Colab Canlı Link** | `/tmp/uvicorn.log` + Cloudflare Tunnel | Pre-load tamamlanınca token gerektirmeyen `https://....trycloudflare.com` linki |

---

## 3. Kurulum ve Çalıştırma

### Yerel Ortamda Hızlı Başlatma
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
Tarayıcıda **`http://localhost:8000`** adresini açın.

### Google Colab T4 GPU Üzerinde Çalıştırma (Pre-Load + Token Gerektirmeyen Link)
1. Yukarıdaki **Open In Colab — FastAPI GPU Sunucusu** rozetine tıklayın (`notebooks/bilgem_colab_server.ipynb`).
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçeneğini aktif edin.
3. Colab **Secrets** paneline yalnızca `HF_TOKEN` ekleyin (ngrok hesabı veya tünel token'ı gerekmez).
4. Hücreleri sırayla çalıştırın; `/tmp/uvicorn.log` üzerinden `Bilge-1B` ve `Tigin-9B-Instruct` modellerinin yükleme ilerlemesini canlı izleyin. Her iki model belleğe alındığında **Cloudflare Quick Tunnel** tıklanabilir `https://....trycloudflare.com` adresini ekrana basar.

---

## 4. Uygulama Görüntüleri

> Ekran görüntülerinizi `docs/screenshots/` klasörüne ekleyerek aşağıdaki önizlemeleri etkinleştirebilirsiniz:

- **Ana Arayüz (`v3.2 (%100 BİLGE)`) & Canlı Durum Çubuğu:** `![Ana Arayüz](docs/screenshots/01_ana_ekran_durum_cubugu.png)`
- **Hızlı PDF/DOCX Yükleme Çipi (`ms` Süresi) & Kaynak Kartları:** `![Belge RAG](docs/screenshots/02_belge_rag_kaynaklar.png)`
- **Highlight.js Kod Bloğu, Kopyala & Canlı Önizleme:** `![Kod ve Önizleme](docs/screenshots/03_kod_blok_streaming.png)`

---

## 5. Test ve Değerlendirme

```bash
pytest -v tests/test_suite.py
python tests/run_and_report.py
```

15 kapsamlı test senaryosu (sağlık/pre-load/gizlilik kontrolü, normal/karmaşık/uzun Türkçe RAG, çok formatlı yükleme, desteklenmeyen dosya/görsel uzantı reddi, boş/aşırı uzun girdi, AST kod enjeksiyonu engelleme, TR tarih-saat, 3 aşamalı SSE streaming, canlı web fallback, 10 sorgu hız testi, gündelik sohbet router koruması, **PyMuPDF hızlı PDF/DOCX/TXT toplu tarama & indeksleme hız testi**, sohbet içi `+` PDF eklentisi ve kodlama niyeti) **15/15 BAŞARILI** olarak doğrulanmıştır.

- Detaylı test çıktıları: **[docs/test_raporu.md](docs/test_raporu.md)**
- Final proje raporu: **[docs/PROJE_RAPORU.md](docs/PROJE_RAPORU.md)**
- Canlı sunum ve kod hâkimiyeti rehberi: **[docs/canli_sunum_rehberi.md](docs/canli_sunum_rehberi.md)**

---

## 6. Sonuç, Kazanımlar ve Sınırlılıklar

- **Kazanımlar:** Tüm Vision yükü kaldırılarak %100 BİLGE yığınına (`Bilge-embedding-1B` + `OrkhonAI/Tigin-9B-Instruct` 4-bit NF4) geçildi; sunucu açılışında pre-load + canlı `/tmp/uvicorn.log` izleme ile ilk mesajdaki donma sorunu ortadan kaldırıldı ve PyMuPDF + toplu vektörleştirme ile milisaniyeler içinde belge tarama sağlandı.
- **Sınırlılıklar:** Her iki BİLGE modelinin eşzamanlı GPU ön yüklemesi için Colab T4 (15 GB VRAM) önerilir; 4 GB yerel dizüstü GPU'larda sistem otomatik olarak yerel hızlı moda geçer. Taranmış görüntü PDF'leri için OCR modülü yer almamaktadır.

---

## 7. Yapay Zekâ Desteği ve Kaynakça

### Yapay Zekâ Desteği Bildirimi
Bu projenin %100 BİLGE v3.2 mimari tasarımı, FastAPI pre-load arka uç ve modern web arayüzü geliştirilmesi, 15 senaryolu otomatik test paketinin oluşturulması ve dokümantasyonun hazırlanması aşamalarında yapay zekâ geliştirme asistanından destek alınmıştır. Tüm kodlar yerel ortamda çalıştırılarak doğrulanmış, bulunan hatalar düzeltilmiştir.

### Kaynakça
- TÜBİTAK BİLGEM — [BILGEM-AI/Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B)
- OrkhonAI (BİLGE-9B tabanlı) — [OrkhonAI/Tigin-9B-Instruct](https://huggingface.co/OrkhonAI/Tigin-9B-Instruct)
- [PyMuPDF (fitz)](https://pymupdf.readthedocs.io/) · [FastAPI](https://fastapi.tiangolo.com/) · [Sentence-Transformers](https://www.sbert.net/) · [Hugging Face Transformers](https://huggingface.co/docs/transformers/) · [Highlight.js](https://highlightjs.org/) · [Cloudflare Quick Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/)
