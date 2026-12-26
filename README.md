[![Open In Colab — FastAPI GPU Sunucusu](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/notebooks/bilgem_colab_server.ipynb)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Async%20SSE-009688?logo=fastapi&logoColor=white)
![Cloudflare Tunnel](https://img.shields.io/badge/Colab%20Tunnel-Cloudflare%20Quick%20Tunnel-F38020?logo=cloudflare&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-12%2F12%20Passed-22c55e)

# BİLGEM AI v3.0 — BİLGE Tabanlı Türkçe Semantik Arama & Streaming AI Asistanı

**GitHub Deposu:** https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL  
**YouTube Tanıtım Videosu:** [YouTube Tanıtım Videosu Linki Buraya Eklenecek]

> **Video Çekimi ve Gizlilik Uyarısı:** Tanıtım videosu kaydı sırasında `.env` dosyası, Colab **Secrets** paneli, `HF_TOKEN` ve `COLAB_API_KEY` değerlerinin ekranda görünmemesine dikkat edin.

---

## 1. Sistem Tasarımı

**BİLGEM AI v3.0**, TÜBİTAK BİLGEM tarafından geliştirilen **[BILGEM-AI/Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B)** Türkçe embedding modelini merkez anlamsal arama (RAG) ve niyet yönlendirme motoru olarak kullanan, **FastAPI (ASGI + SSE Streaming)** arka uçlu ve **modern karanlık tema (Glassmorphism)** web arayüzlü modüler bir yapay zekâ uygulamasıdır.

```mermaid
flowchart LR
    UI["Modern Dark Glassmorphism UI<br/>(frontend/)"] -->|"SSE Streaming / REST"| API["FastAPI Backend<br/>(backend/main.py)"]
    API --> ENG["BilgeEngine<br/>Embedding → Retrieval → Generation"]
    ENG --> RAG["DocumentStore<br/>TXT / MD / CSV / PDF / DOCX"]
    ENG --> WEB["Wikipedia TR & Web Fallback"]
    ENG --> MATH["Güvenli AST Matematik & TR Saat/Tarih"]
```

### Temiz Klasör Yapısı

```text
├── backend/
│   ├── __init__.py
│   ├── config.py                  # .env tabanlı yapılandırma (sıfır hardcoded secret)
│   ├── schemas.py                 # Pydantic v2 doğrulama şemaları
│   ├── document_store.py          # Çok formatlı belge okuma ve örtüşmeli parçalama
│   ├── tools.py                   # Güvenli AST matematik, TR tarih/saat, asenkron web arama
│   ├── bilge_engine.py            # Bilge-embedding-1B + 4-bit LLM + Colab Köprüsü + SSE streaming
│   └── main.py                    # Asenkron FastAPI API + Frontend sunucusu
├── frontend/
│   ├── index.html                 # Modern karanlık tema arayüz iskeleti
│   ├── styles.css                 # Glassmorphism, animasyonlar, kod renklendirme teması
│   └── app.js                     # SSE istemcisi, 3 aşamalı durum çubuğu, tek tıkla kopyalama
├── notebooks/
│   └── bilgem_colab_server.ipynb  # Colab T4 GPU + Cloudflare Quick Tunnel canlı sunucu defteri
├── tests/
│   ├── test_suite.py              # 12 senaryolu pytest test paketi
│   └── run_and_report.py          # Otomatik docs/test_raporu.md üreticisi
├── docs/
│   ├── PROJE_RAPORU.md            # Yönergeye tam uyumlu final proje raporu
│   ├── test_raporu.md             # Otomatik üretilen gerçek test raporu
│   ├── canli_sunum_rehberi.md     # Satır satır mimari + canlı sunum & soru-cevap rehberi
│   └── screenshots/               # Uygulama ekran görüntüleri klasörü
├── .env.example                   # Ortam değişkenleri şablonu (gerçek anahtar içermez)
├── .gitignore                     # .env ve geçici dosya koruması
└── requirements.txt               # Python bağımlılık listesi
```

---

## 2. BİLGE Entegrasyonu ve Öne Çıkan Özellikler

| Katman | Teknoloji / Model | Görevi |
| :--- | :--- | :--- |
| **Merkez Embedding & Router** | `BILGEM-AI/Bilge-embedding-1B` | Türkçe anlamsal arama (`encode_query` / `encode_document`) ve niyet yönlendirme |
| **Türkçe Yanıt Üretimi (GPU)** | `ytu-ce-cosmos/Turkish-Llama-8b-DPO-v0.1` (4-bit NF4) | Colab T4 GPU'da `TextIteratorStreamer` ile gerçek zamanlı token akışı |
| **Düşük VRAM / Yerel Mod** | BİLGE Uyumlu Yerel Hibrit Motor | CPU veya 4 GB dizüstü GPU'larda OOM olmadan <50 ms kaynaklı yanıt |
| **Asenkron Backend** | FastAPI + SSE (`text/event-stream`) | `Embedding → Retrieval → Generation` aşama olayları ve düşük gecikmeli akış |
| **Modern Web Arayüzü** | Karanlık Tema + Glassmorphism (HTML/CSS/JS) | Canlı 3 aşamalı durum çubuğu, `ms` yanıt süresi, kod renklendirme ve tek tıkla kopyalama |
| **Güvenlik & Araçlar** | `.env` + AST Beyaz Listesi | Sıfır hardcoded token, kod enjeksiyonuna kapalı matematik, TR UTC+3 saat/tarih |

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

- **Ana Arayüz & Canlı BİLGE Durum Çubuğu:** `![Ana Arayüz](docs/screenshots/01_ana_ekran_durum_cubugu.png)`
- **Belge Yükleme & Kaynak Kartları:** `![Belge RAG](docs/screenshots/02_belge_rag_kaynaklar.png)`
- **Kod Renklendirme & Streaming:** `![Kod ve Streaming](docs/screenshots/03_kod_blok_streaming.png)`

---

## 5. Test ve Değerlendirme

```bash
pytest -v tests/test_suite.py
python tests/run_and_report.py
```

12 farklı test senaryosu (sağlık/gizlilik kontrolü, normal & karmaşık Türkçe RAG, 4000+ karakter uzun metin parçalama, TXT/MD/CSV/PDF/DOCX yükleme, hatalı/boş dosya ve girdi koruması, AST kod enjeksiyonu engelleme, TR tarih-saat, 3 aşamalı SSE streaming, canlı web araması ve 10 sorgu hız testi) **12/12 BAŞARILI** olarak doğrulanmıştır.

- Detaylı test çıktıları: **[docs/test_raporu.md](docs/test_raporu.md)**
- Final proje raporu: **[docs/PROJE_RAPORU.md](docs/PROJE_RAPORU.md)**
- Canlı sunum ve kod hâkimiyeti rehberi: **[docs/canli_sunum_rehberi.md](docs/canli_sunum_rehberi.md)**

---

## 6. Sonuç, Kazanımlar ve Sınırlılıklar

- **Kazanımlar:** Modüler FastAPI + SSE streaming altyapısı, modern karanlık tema glassmorphism arayüzü, 12 senaryolu otomatik test kapsamı ve `.env` tabanlı sıkı gizlilik mimarisi tek repoda birleştirildi.
- **Sınırlılıklar:** Tam 1B embedding + 8B 4-bit LLM eşzamanlı çalıştırımı için T4 düzeyinde (15 GB) VRAM gereklidir; düşük VRAM'li yerel cihazlarda sistem otomatik olarak yerel hibrit vektör moduna geçer. Taranmış (görüntü) PDF'ler için OCR bu sürümde yer almaz.

---

## 7. Yapay Zekâ Desteği ve Kaynakça

### Yapay Zekâ Desteği Bildirimi
Bu projenin mimari tasarımı, FastAPI arka uç ve modern web arayüzü geliştirilmesi, otomatik test paketinin oluşturulması ve teknik dokümantasyonun hazırlanması aşamalarında yapay zekâ geliştirme asistanından destek alınmıştır. Tüm kodlar ve uç noktalar yerel ortamda gerçek test senaryolarıyla doğrulanmış, tespit edilen hatalar giderilerek son hâline getirilmiştir.

### Kaynakça
- TÜBİTAK BİLGEM — [BILGEM-AI/Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B)
- YTÜ CE COSMOS — [ytu-ce-cosmos/Turkish-Llama-8b-DPO-v0.1](https://huggingface.co/ytu-ce-cosmos/Turkish-Llama-8b-DPO-v0.1)
- [FastAPI](https://fastapi.tiangolo.com/) · [Sentence-Transformers](https://www.sbert.net/) · [Hugging Face Transformers](https://huggingface.co/docs/transformers/) · [PyPDF](https://pypdf.readthedocs.io/) · [python-docx](https://python-docx.readthedocs.io/) · [Türkçe Wikipedia API](https://tr.wikipedia.org/w/api.php)
