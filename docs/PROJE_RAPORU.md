# BİLGEM AI v3.2 (%100 BİLGE) — Final Proje Raporu

**Proje:** %100 BİLGE Tabanlı (`Bilge-embedding-1B` + `OrkhonAI/Tigin-9B-Instruct`) Ultra Hızlı Belge Tarama ve Türkçe Sohbet Asistanı  
**GitHub Deposu:** https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL  
**YouTube Tanıtım Videosu:** [YouTube Tanıtım Videosu Linki Buraya Eklenecek]

> **Video Çekimi Gizlilik Uyarısı:** Tanıtım videosu kaydı sırasında `.env` dosyası, terminal ortam değişkenleri, Google Colab **Secrets** paneli, `HF_TOKEN` ve `COLAB_API_KEY` değerleri **kesinlikle ekranda görünmemelidir**.

---

## 1. Proje Özeti ve Amaç

**BİLGEM AI v3.2 (%100 BİLGE)**, tüm görsel/Vision bağımlılıklarını kaldırarak donanım ve hız bütçesinin tamamını Türkçe anlamsal belge tarama (RAG) ve doğal Türkçe yanıt üretimine ayıran modüler bir yapay zekâ platformudur.

Merkez embedding ve geri getirme motoru olarak TÜBİTAK BİLGEM tarafından geliştirilen **`BILGEM-AI/Bilge-embedding-1B`** (CUDA, FP16), Türkçe sohbet ve üretim motoru olarak ise BİLGE-9B tabanlı **`OrkhonAI/Tigin-9B-Instruct`** (4-bit NF4, `float16` compute) modeli kullanılır. Her iki model de sunucu açılışında belleğe ön yüklemeli (**pre-load**) olarak alınır; böylece ilk mesajda donma veya bekleme yaşanmaz.

---

## 2. Sistem Tasarımı

### 2.1. Üst Düzey Mimari Diyagramı

```mermaid
flowchart LR
    U["Kullanıcı Tarayıcısı<br/>Dark Glassmorphism UI (v3.2 %100 BİLGE)"] -->|"POST /api/attachments/prepare<br/>POST /api/chat/stream (SSE)"| API["FastAPI Pre-Load Sunucu<br/>backend/main.py"]
    API --> DOC["PyMuPDF (fitz) + DocumentStore<br/>PDF / DOCX / TXT / MD / CSV"]
    API --> RTR["4 Rotalı Akıllı Router<br/>chat | rag | code | web"]
    RTR -->|"rag"| EMB["BILGEM-AI/Bilge-embedding-1B<br/>(CUDA FP16 · Batch=64)"]
    RTR -->|"web (yalnızca güncel bilgi)"| WEB["Wikipedia TR & DuckDuckGo"]
    EMB --> LLM["OrkhonAI/Tigin-9B-Instruct<br/>(4-bit NF4 · TextIteratorStreamer)"]
    WEB --> LLM
    RTR -->|"chat / code"| LLM
    LLM -->|"SSE: stage / sources / token / done"| U
```

### 2.2. Modüler Klasör Yapısı

| Dizin / Dosya | Görevi |
| :--- | :--- |
| `backend/config.py` | `.env` tabanlı merkezi yapılandırma, `EMBED_BATCH_SIZE` ve gizli veri yalıtımı |
| `backend/schemas.py` | Pydantic v2 istek/yanıt ve belge okuma/indeksleme `ms` ölçüm modelleri |
| `backend/document_store.py` | `PyMuPDF` (`fitz`) öncelikli hızlı PDF/DOCX/TXT/MD/CSV okuma ve parçalama |
| `backend/tools.py` | Güvenli AST matematik değerlendirici, TR tarih/saat ve asenkron web araması |
| `backend/bilge_engine.py` | Pre-loaded `Bilge-1B` + `Tigin-9B-Instruct` (4-bit NF4), 4 rotalı router ve SSE |
| `backend/main.py` | Asenkron FastAPI REST + SSE uç noktaları ve önbelleksiz frontend servisi |
| `frontend/index.html`, `styles.css`, `app.js` | Karanlık tema, `v3.2 (%100 BİLGE)` rozeti, `+` belge butonu, `ms` çipi, Highlight.js ve Önizle |
| `notebooks/bilgem_colab_server.ipynb` | Colab T4 GPU pre-load + `/tmp/uvicorn.log` canlı log + Cloudflare Quick Tunnel |
| `tests/test_suite.py` & `tests/run_and_report.py` | 15 senaryolu otomatik test paketi ve `docs/test_raporu.md` üreticisi |
| `docs/` | Proje raporu, otomatik test raporu ve canlı sunum rehberi |

---

## 3. %100 BİLGE Entegrasyonu, Pre-Load ve Hızlı Belge Tarama

1. **Merkez Embedding (`BILGEM-AI/Bilge-embedding-1B` — CUDA FP16):**
   - Sunucu açılışında FP16 olarak belleğe yüklenir ve belgeleri `batch_size=64` toplu işlemle vektörleştirir.
   - Hibrit skorlama ($0.76 \times \text{Vektör Kosinüs} + 0.24 \times \text{Türkçe Kök Anahtar Kelime}$) ile hem kavram benzerliğini hem de teknik terimleri yakalar.
2. **Türkçe Sohbet & Üretim (`OrkhonAI/Tigin-9B-Instruct` — 4-bit NF4):**
   - BİLGE-9B tabanlı model `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)` ile açılışta ön yüklenir (lazy loading yok).
   - `SYSTEM_PROMPT_TR` ile doğal Türkiye Türkçesi, `temperature=0.4`, `top_p=0.9`, `repetition_penalty=1.1` ayarları ve `TextIteratorStreamer` SSE akışı kullanılır.
3. **Ultra Hızlı Belge Okuma (`PyMuPDF` / `fitz`):**
   - Yalnızca metin/belge formatları (**PDF, DOCX, TXT, MD, CSV**) kabul edilir; görsel/Vision bağımlılıkları tamamen kaldırılmıştır.
   - PDF metin çıkarımı C++ tabanlı `fitz` motoruyla (yedeği `pypdf`) yapılır; her yüklemede okuma (`read_ms`) ve indeksleme (`index_ms`) süreleri kullanıcıya gösterilir.
4. **4 Rotalı Akıllı Router:**
   - `chat`: Gündelik sohbet, kendini tanıtma ve yerleşik AST matematik/TR saat-tarih (ASLA web/RAG yok).
   - `rag`: Ekli belge veya bilgi havuzunda BİLGE-1B anlamsal arama.
   - `code`: Kodlama istekleri (Highlight.js + Kopyala + canlı HTML/CSS/JS Önizle).
   - `web`: Yalnızca güncel bilgi gerektiğinde ve havuzda eşleşme bulunmadığında.

---

## 4. Uygulama Görüntüleri

Aşağıdaki ekran görüntüleri canlı çalışan **BİLGEM AI v3.2 (%100 BİLGE)** web arayüzünden (`1440×900`, karanlık tema) alınmıştır:

### 4.1. Gündelik Türkçe Sohbet ve Canlı Durum Çubuğu (`chat` Rotası)
Tanıtım ve gündelik sohbet istekleri web aramasına düşmeden doğrudan `chat` rotasında yanıtlanır; üst şeritte sürüm rozeti, 3 aşamalı durum çubuğu ve yanıt süresi (`ms`) görüntülenir.

![Gündelik Türkçe Sohbet ve Canlı Durum Çubuğu](screenshots/01_sohbet_ve_arayuz.png)

### 4.2. Hızlı PDF Yükleme, İndeksleme Süresi ve BİLGE-1B Kaynak Kartları (`rag` Rotası)
`+` butonuyla eklenen PDF belgesi PyMuPDF (`fitz`) ile okunup `Bilge-embedding-1B` bilgi havuzuna indekslenir; sol panelde okuma/indeksleme `ms` süreleri, yanıt altında ise yüzde skorlu kaynak kartları gösterilir.

![Hızlı PDF Yükleme ve BİLGE-1B Kaynak Kartları](screenshots/02_pdf_okuma_rag.png)

### 4.3. Kodlama Rotası, Highlight.js Renklendirme ve Tek Tıkla Kopyalama (`code` Rotası)
Python asal sayı kontrol fonksiyonu örneğinde `code` rotası, Highlight.js sözdizimi renklendirmesi, dil etiketi ve **Kopyala** butonu doğrulanmıştır.

![Kodlama Rotası ve Highlight.js Kod Bloğu](screenshots/03_kod_yazma.png)

### 4.4. Belge Havuzu, Arama Ayarları ve Sabit Durum Çubukları
Bilgi havuzu yönetimi, Top-K ve minimum benzerlik eşiği ayarları, hızlı başlangıç kartları ve alt `+` belge ekleme çubuğu tek ekranda sunulur.

![Belge Havuzu ve Arama Ayarları](screenshots/04_belge_havuzu_ve_ayarlar.png)

---

## 5. Gizlilik ve Güvenlik Önlemleri

- **Sıfır Hardcoded Gizli Veri:** `HF_TOKEN` ve `COLAB_API_KEY` yalnızca `.env` veya Colab Secrets üzerinden okunur. Colab canlı bağlantısı için token gerektirmeyen `cloudflared` (Cloudflare Quick Tunnel) kullanılır.
- **`.gitignore` Koruması:** `.env` ve `.env.*` dosyaları Git dışındadır; repoda yalnızca boş şablon `.env.example` bulunur.
- **Format & AST Koruması:** İzin verilenler dışındaki dosyalar (ör. `.png`, `.xyz`) reddedilir; matematik aracı AST beyaz listesiyle kod enjeksiyonu ve DoS girişimlerini engeller.

---

## 6. Test ve Değerlendirme

Sistem `/tests/test_suite.py` (`pytest`) ve `/tests/run_and_report.py` ile **15 farklı senaryoda** uçtan uca test edilmiştir. Tüm girdi, beklenen çıktı, gerçek çıktı ve ms ölçümleri [`docs/test_raporu.md`](test_raporu.md) dosyasında kayıtlıdır.

| Test Grubu | Senaryo ID'leri | Sonuç |
| :--- | :--- | :---: |
| Sağlık (`models_ready`, `pdf_engine=pymupdf`), Frontend `v3.2` & Gizlilik | `T01` | **BAŞARILI** |
| Normal, Karmaşık ve Uzun Metin (4000+ krk) Türkçe RAG | `T02`, `T03`, `T04` | **BAŞARILI** |
| Çoklu Dosya Yükleme (PDF/DOCX/TXT/MD/CSV) & Geçersiz/Görsel Uzantı Reddi | `T05`, `T06` | **BAŞARILI** |
| Boş/Aşırı Uzun Girdi, AST Matematik Enjeksiyonu & TR Tarih-Saat | `T07`, `T08`, `T09` | **BAŞARILI** |
| SSE Streaming (3 Aşama), Canlı Web Fallback & 10 Sorgu Hız Benchmark | `T10`, `T11`, `T12` | **BAŞARILI** |
| Gündelik Sohbet & Tanıtım Router Koruması (Web/RAG/Bing Kapalı) | `T13` | **BAŞARILI** |
| **PyMuPDF Hızlı Toplu Belge Tarama (Çok Sayfalı PDF + DOCX + TXT) & İndeksleme Hız Testi** | `T14` | **BAŞARILI** |
| Sohbet İçi `+` PDF Eklentisi (`read_ms`/`index_ms`) & Kodlama Niyeti (`code`) | `T15` | **BAŞARILI** |

---

## 7. Sonuç, Kazanımlar ve Sınırlılıklar

### Kazanımlar
- Görsel işlem yükü tamamen kaldırılarak %100 BİLGE yığınına (`Bilge-embedding-1B` + `OrkhonAI/Tigin-9B-Instruct`) odaklanıldı.
- Sunucu açılışında pre-load ve `/tmp/uvicorn.log` canlı log akışıyla Colab'daki ilk yanıt donması giderildi.
- PyMuPDF (`fitz`) + toplu vektörleştirme ile PDF/DOCX/TXT belgeleri milisaniyeler içinde okunup aranabilir hâle getirildi.

### Sınırlılıklar
- Her iki BİLGE modelinin eşzamanlı GPU ön yüklemesi için Colab T4 (15 GB VRAM) önerilir; düşük VRAM'li yerel cihazlarda sistem otomatik yerel hızlı moda geçer.
- Dijital metin katmanı bulunmayan taranmış görüntü PDF'leri için OCR modülü yer almamaktadır.

---

## 8. Yapay Zekâ Desteği ve Kaynakça

### Yapay Zekâ Desteği Şeffaflık Bildirimi
Bu projenin v3.2 (%100 BİLGE) mimari geçişi, FastAPI pre-load arka uç ve modern web arayüzü geliştirmesi, 15 senaryolu otomatik test paketi ve dokümantasyon süreçlerinde yapay zekâ kodlama asistanından destek alınmıştır. Tüm kodlar yerel ortamda çalıştırılarak doğrulanmış, tespit edilen hatalar giderilmiştir.

### Kaynakça
1. **TÜBİTAK BİLGEM — Bilge-embedding-1B:** https://huggingface.co/BILGEM-AI/Bilge-embedding-1B
2. **OrkhonAI — Tigin-9B-Instruct (BİLGE-9B Tabanlı):** https://huggingface.co/OrkhonAI/Tigin-9B-Instruct
3. **PyMuPDF (fitz) Dokümantasyonu:** https://pymupdf.readthedocs.io/
4. **FastAPI, Sentence-Transformers & Transformers (4-bit NF4):** https://fastapi.tiangolo.com/ · https://www.sbert.net/ · https://huggingface.co/docs/transformers/
5. **Highlight.js & Cloudflare Quick Tunnel:** https://highlightjs.org/ · https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/
