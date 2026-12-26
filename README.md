[![Open In Colab — FastAPI GPU Sunucusu](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/notebooks/bilgem_colab_server.ipynb)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Async%20SSE-009688?logo=fastapi&logoColor=white)
![Cloudflare Tunnel](https://img.shields.io/badge/Colab%20Tunnel-Cloudflare%20Quick%20Tunnel-F38020?logo=cloudflare&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-16%2F16%20Passed-22c55e)

# BİLGEM AI v3.1 — Multimodal BİLGE-1B + Qwen2.5-VL-7B Asistanı

**GitHub Deposu:** https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL  
**YouTube Tanıtım Videosu:** [YouTube Tanıtım Videosu Linki Buraya Eklenecek]

> **Video Çekimi ve Gizlilik Uyarısı:** Tanıtım videosu kaydı sırasında `.env` dosyası, Colab **Secrets** paneli, `HF_TOKEN` ve `COLAB_API_KEY` değerlerinin ekranda görünmemesine dikkat edin.

---

## 1. Sistem Tasarımı

**BİLGEM AI v3.1**, TÜBİTAK BİLGEM tarafından geliştirilen **[BILGEM-AI/Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B)** (CUDA, FP16) çekirdek anlamsal arama motorunu, tek birleşik çok modlu dil modeli olan **[Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)** (4-bit NF4, float16 compute, `max_pixels=512*28*28`) ile birleştiren **FastAPI + SSE Streaming** tabanlı modern bir yapay zekâ uygulamasıdır.

Tek bir ücretsiz **Google Colab T4 GPU (15 GB VRAM)** üzerinde toplam **~8.5–9 GB VRAM** ile görsel inceleme, gündelik Türkçe sohbet, PDF/belge analizi ve temel kodlama işlemlerini görsel üretme (SDXL/Diffusers) yükü olmadan yüksek hızda yürütür.

```mermaid
flowchart LR
    UI["Modern Dark Glassmorphism UI<br/>(+ Görsel/Belge Ekleme · Highlight.js · Önizle)"] -->|"SSE Streaming / Multipart"| API["FastAPI Backend<br/>(backend/main.py)"]
    API --> RTR["Akıllı Router<br/>chat | vision | rag | code | web"]
    RTR -->|"chat / code"| VLM["Qwen2.5-VL-7B-Instruct<br/>(4-bit NF4 · max_pixels=512*28*28)"]
    RTR -->|"vision (PNG/JPG/WEBP)"| VLM
    RTR -->|"rag (PDF/DOCX/TXT)"| RAG["Bilge-embedding-1B (FP16)<br/>+ Hibrit Belge Havuzu"]
    RAG --> VLM
    RTR -->|"web (yalnızca güncel bilgi)"| WEB["Wikipedia TR & Web"]
    WEB --> VLM
```

### Temiz Klasör Yapısı

```text
├── backend/
│   ├── __init__.py
│   ├── config.py                  # .env tabanlı yapılandırma (sıfır hardcoded secret)
│   ├── schemas.py                 # Pydantic v2 multimodal istek/yanıt şemaları
│   ├── document_store.py          # Görsel doğrulama (PNG/JPG/WEBP) + belge parçalama (PDF/DOCX/TXT/MD/CSV)
│   ├── tools.py                   # Güvenli AST matematik, TR tarih/saat, asenkron web araması
│   ├── bilge_engine.py            # Bilge-1B + Qwen2.5-VL-7B (4-bit NF4) + Akıllı Router + SSE Streaming
│   └── main.py                    # Asenkron FastAPI API + Frontend sunucusu
├── frontend/
│   ├── index.html                 # Modern karanlık tema, '+' eklenti butonu ve canlı kod önizleme modalı
│   ├── styles.css                 # Glassmorphism, thumbnail çipi, Highlight.js teması
│   └── app.js                     # SSE istemcisi, 3 aşamalı durum çubuğu, Kopyala & Önizle
├── notebooks/
│   └── bilgem_colab_server.ipynb  # Colab T4 GPU + Token gerektirmeyen Cloudflare Quick Tunnel başlatıcısı
├── tests/
│   ├── test_suite.py              # 16 senaryolu pytest test paketi
│   └── run_and_report.py          # Otomatik docs/test_raporu.md üreticisi
├── docs/
│   ├── PROJE_RAPORU.md            # Yönergeye tam uyumlu final proje raporu
│   ├── test_raporu.md             # Otomatik üretilen gerçek test raporu
│   ├── canli_sunum_rehberi.md     # Satır satır mimari + canlı sunum & soru-cevap rehberi
│   └── screenshots/               # Uygulama ekran görüntüleri klasörü
├── .env.example                   # Ortam değişkenleri şablonu (gerçek anahtar içermez)
├── .gitignore                     # .env ve geçici dosya koruması
└── requirements.txt               # Python bağımlılık listesi (Diffusers/SDXL içermez)
```

---

## 2. BİLGE Entegrasyonu, Akıllı Router ve Modern Arayüz (v3.1)

| Bileşen | Model / Teknoloji | Görevi |
| :--- | :--- | :--- |
| **Merkez Embedding & RAG** | `BILGEM-AI/Bilge-embedding-1B` (FP16) | Türkçe anlamsal arama (`encode_query` / `encode_document`) ve hibrit kaynak getirme |
| **Çok Modlu Dil Modeli** | `Qwen/Qwen2.5-VL-7B-Instruct` (4-bit NF4) | Görsel analiz (`max_pixels=512*28*28`), doğal Türkçe sohbet, RAG sentezi ve temel kodlama |
| **Akıllı Router** | 5 Temiz Niyet (`chat`, `vision`, `rag`, `code`, `web`) | *"naber"*, *"selam"*, *"günün nasıl geçti"* mesajları ASLA web veya alakasız RAG'a düşmez |
| **Sohbet İçi `+` Butonu** | `/api/attachments/prepare` + `/api/chat/stream` | Tek tıkla PNG/JPG/WEBP veya PDF/DOCX/TXT/CSV ekleme, üstte kapatılabilir (`×`) thumbnail/dosya çipi |
| **Kodlama Eklentileri** | Highlight.js + Kopyala + Sandboxed Önizle | Dil etiketi, sözdizimi renklendirme, tek tıkla kopyalama ve HTML/CSS/JS için canlı **Önizle** penceresi |
| **Colab Canlı Link** | Cloudflare Quick Tunnel (`cloudflared`) | Hesap veya ngrok token gerektirmeden anında `https://....trycloudflare.com` bağlantısı |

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

### Google Colab T4 GPU Üzerinde Çalıştırma (Token Gerektirmeyen Canlı Link)
1. Yukarıdaki **Open In Colab — FastAPI GPU Sunucusu** rozetine tıklayın (`notebooks/bilgem_colab_server.ipynb`).
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçeneğini aktif edin.
3. Colab **Secrets** paneline yalnızca `HF_TOKEN` ekleyin (ngrok hesabı veya tünel token'ı gerekmez).
4. Hücreleri sırayla çalıştırın; FastAPI 8000 portunda hazır olunca **Cloudflare Quick Tunnel** (`cloudflared`) anında tıklanabilir `https://....trycloudflare.com` canlı web arayüzü linkini ekrana yazdırır.

---

## 4. Uygulama Görüntüleri

> Ekran görüntülerinizi `docs/screenshots/` klasörüne ekleyerek aşağıdaki önizlemeleri etkinleştirebilirsiniz:

- **Ana Arayüz, `+` Eklenti Butonu & Canlı BİLGE Durum Çubuğu:** `![Ana Arayüz](docs/screenshots/01_ana_ekran_durum_cubugu.png)`
- **Görsel/PDF Ekleme Çipi & Kaynak Kartları:** `![Multimodal RAG](docs/screenshots/02_belge_rag_kaynaklar.png)`
- **Highlight.js Kod Bloğu & Canlı HTML/CSS/JS Önizleme Penceresi:** `![Kod ve Önizleme](docs/screenshots/03_kod_blok_streaming.png)`

---

## 5. Test ve Değerlendirme

```bash
pytest -v tests/test_suite.py
python tests/run_and_report.py
```

16 farklı test senaryosu (sağlık/gizlilik kontrolü, normal/karmaşık/uzun Türkçe RAG, çok formatlı yükleme, hatalı/boş girdi koruması, AST kod enjeksiyonu engelleme, TR tarih-saat, 3 aşamalı SSE streaming, canlı web fallback, hız testi, **gündelik sohbet router koruması**, **görsel yükleme/analiz**, **sohbet içi PDF eklentisi** ve **kodlama + HTML önizleme çıktısı**) **16/16 BAŞARILI** olarak doğrulanmıştır.

- Detaylı test çıktıları: **[docs/test_raporu.md](docs/test_raporu.md)**
- Final proje raporu: **[docs/PROJE_RAPORU.md](docs/PROJE_RAPORU.md)**
- Canlı sunum ve kod hâkimiyeti rehberi: **[docs/canli_sunum_rehberi.md](docs/canli_sunum_rehberi.md)**

---

## 6. Sonuç, Kazanımlar ve Sınırlılıklar

- **Kazanımlar:** Tek T4 15 GB GPU'ya ~8.5–9 GB VRAM ile sığan birleşik multimodal (`Bilge-embedding-1B` + `Qwen2.5-VL-7B-Instruct` 4-bit NF4) mimari, gündelik sohbette web'e düşmeyen akıllı 5 niyetli router, `+` dosya/görsel ekleme akışı, Highlight.js + canlı HTML/CSS/JS önizleme ve token gerektirmeyen Cloudflare Quick Tunnel tek repoda birleştirildi.
- **Sınırlılıklar:** Tam 1B embedding + 7B 4-bit VLM eşzamanlı GPU çalıştırımı için Colab T4 (15 GB VRAM) önerilir; düşük VRAM'li yerel cihazlarda sistem otomatik olarak yerel hızlı moda geçer. Taranmış görüntü PDF'leri için OCR ayrıca eklenmemiştir.

---

## 7. Yapay Zekâ Desteği ve Kaynakça

### Yapay Zekâ Desteği Bildirimi
Bu projenin mimari tasarımı, FastAPI multimodal arka uç ve modern web arayüzü geliştirilmesi, otomatik test paketinin oluşturulması ve dokümantasyonun hazırlanması aşamalarında yapay zekâ geliştirme asistanından destek alınmıştır. Tüm kodlar, API uçları ve test senaryoları yerel ortamda gerçek çalıştırmalarla doğrulanmış, bulunan hatalar düzeltilmiştir.

### Kaynakça
- TÜBİTAK BİLGEM — [BILGEM-AI/Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B)
- Alibaba Qwen — [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)
- [FastAPI](https://fastapi.tiangolo.com/) · [Sentence-Transformers](https://www.sbert.net/) · [Hugging Face Transformers](https://huggingface.co/docs/transformers/) · [Highlight.js](https://highlightjs.org/) · [Cloudflare Quick Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/) · [PyPDF](https://pypdf.readthedocs.io/) · [python-docx](https://python-docx.readthedocs.io/)
