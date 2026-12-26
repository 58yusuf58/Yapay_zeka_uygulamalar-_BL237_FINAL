# BİLGEM AI v3.1 — Final Proje Raporu

**Proje:** TÜBİTAK BİLGE-1B + Qwen2.5-VL-7B Tabanlı Modüler Multimodal Türkçe RAG ve Streaming Yapay Zekâ Asistanı  
**GitHub Deposu:** https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL  
**YouTube Tanıtım Videosu:** [YouTube Tanıtım Videosu Linki Buraya Eklenecek]

> **Video Çekimi Gizlilik Uyarısı:** Tanıtım videosu kaydı sırasında `.env` dosyası, terminal ortam değişkenleri, Google Colab **Secrets** paneli, `HF_TOKEN` ve `COLAB_API_KEY` değerleri **kesinlikle ekranda görünmemelidir**.

---

## 1. Proje Özeti ve Amaç

**BİLGEM AI v3.1**, TÜBİTAK BİLGEM tarafından geliştirilen **`BILGEM-AI/Bilge-embedding-1B`** Türkçe anlamsal arama modelini, tek birleşik çok modlu dil modeli **`Qwen/Qwen2.5-VL-7B-Instruct`** (4-bit NF4, `max_pixels=512*28*28`) ile birleştirerek tek bir ücretsiz Google Colab T4 (15 GB VRAM) GPU'sunda (~8.5–9 GB VRAM) yüksek hızda çalışan modern bir yapay zekâ asistanı sunar.

Sistem; görsel üretme (SDXL/Diffusers) yükünü kaldırarak tüm VRAM ve hız bütçesini **görsel inceleme**, **PDF/belge anlamsal analizi (RAG)**, **doğal Türkçe gündelik sohbet** ve **temel kodlama (Highlight.js + canlı önizleme)** görevlerine odaklar.

---

## 2. Sistem Tasarımı

### 2.1. Üst Düzey Mimari Diyagramı

```mermaid
flowchart LR
    U["Kullanıcı Tarayıcısı<br/>Dark Glassmorphism UI (+ Eklenti · Highlight.js · Önizle)"] -->|"POST /api/attachments/prepare<br/>POST /api/chat/stream (SSE)"| API["FastAPI Asenkron Sunucu<br/>backend/main.py"]
    API --> DOC["DocumentStore<br/>PNG/JPG/WEBP + PDF/DOCX/TXT/MD/CSV"]
    API --> ENG["BilgeEngine & Akıllı Router<br/>chat | vision | rag | code | web"]
    ENG -->|"rag"| EMB["BILGEM-AI/Bilge-embedding-1B<br/>(CUDA FP16)"]
    ENG -->|"web (yalnızca güncel bilgi)"| WEB["Wikipedia TR & DuckDuckGo"]
    ENG -->|"chat / vision / code / rag / web"| VLM["Qwen/Qwen2.5-VL-7B-Instruct<br/>(4-bit NF4 · max_pixels=512*28*28)"]
    VLM -->|"SSE: stage / sources / token / done"| U
```

### 2.2. Modüler Klasör Yapısı

| Dizin / Dosya | Görevi |
| :--- | :--- |
| `backend/config.py` | `.env` tabanlı merkezi yapılandırma, `VLM_MAX_PIXELS` ve gizli veri yalıtımı |
| `backend/schemas.py` | Pydantic v2 multimodal istek/yanıt veri modelleri (`image_base64`, `attached_doc_source`) |
| `backend/document_store.py` | Görsel doğrulama/ölçekleme (PNG/JPG/WEBP) ve PDF/DOCX/TXT/MD/CSV parçalama |
| `backend/tools.py` | Güvenli AST matematik değerlendirici, TR tarih/saat ve asenkron web araması |
| `backend/bilge_engine.py` | Bilge-1B + Qwen2.5-VL-7B (4-bit NF4), 5 niyetli akıllı router ve SSE streaming |
| `backend/main.py` | FastAPI REST + multipart eklenti (`/api/attachments/prepare`, `/api/chat/multimodal`) + SSE uçları |
| `frontend/index.html`, `styles.css`, `app.js` | Karanlık tema, sol `+` eklenti butonu, kapatılabilir önizleme çipi, Highlight.js ve canlı Önizle modalı |
| `notebooks/bilgem_colab_server.ipynb` | Colab T4 GPU + token gerektirmeyen Cloudflare Quick Tunnel (`trycloudflare.com`) başlatıcı |
| `tests/test_suite.py` & `tests/run_and_report.py` | 16 senaryolu otomatik test paketi ve `docs/test_raporu.md` üreticisi |
| `docs/` | Proje raporu, otomatik test raporu ve canlı sunum rehberi |

---

## 3. BİLGE Entegrasyonu ve Multimodal Mimari (v3.1)

1. **Merkez Embedding (`BILGEM-AI/Bilge-embedding-1B` — CUDA FP16):**
   - `SentenceTransformer(..., trust_remote_code=True, model_kwargs={"torch_dtype": torch.float16})` ile ~2.4 GB VRAM'de sabit tutulur.
   - `encode_query()` ve `encode_document()` ile hibrit skorlama ($0.76 \times \text{Vektör} + 0.24 \times \text{Türkçe Kök}$) yapar.
2. **Birleşik Çok Modlu Model (`Qwen/Qwen2.5-VL-7B-Instruct` — 4-bit NF4):**
   - Eski yalnızca-metin LLM kaldırılmış, görsel + Türkçe sohbet + kodlama tek bir 4-bit NF4 `Qwen2_5_VLForConditionalGeneration` modelinde birleştirilmiştir (`bnb_4bit_compute_dtype=torch.float16`, `max_pixels=512*28*28`).
   - Bilge-1B ile birlikte toplam **~8.5–9 GB VRAM** kullanarak T4 15 GB GPU'ya rahatça sığar ve `TextIteratorStreamer` ile token akışı üretir.
3. **5 Niyetli Akıllı Router:**
   - `chat`: *"naber"*, *"selam"*, *"günün nasıl geçti"*, *"nasılsın"* gibi gündelik mesajlar **asla** web aramasına veya alakasız RAG kaynaklarına düşmez.
   - `vision`: Görsel eklendiğinde doğrudan `Qwen2.5-VL` hattına gider.
   - `rag`: Belge/PDF eklendiğinde veya havuzda eşleşme olduğunda `Bilge-1B` ile kaynaklı sentez yapar.
   - `code`: Kod yazma/düzeltme isteklerinde temiz, dil etiketli kod bloğu üretir.
   - `web`: Yalnızca güncel/dış bilgi gerektiğinde ve bilgi havuzunda bulunamadığında devreye girer.

---

## 4. Uygulama Görüntüleri

> Canlı uygulama ekran görüntülerinizi `docs/screenshots/` klasörüne ekleyebilirsiniz:

1. **Ana Ekran — Karanlık Tema, `+` Butonu ve Canlı BİLGE Durum Çubuğu**  
   `![Ana Ekran ve Canlı Durum Çubuğu](screenshots/01_ana_ekran_durum_cubugu.png)`
2. **Görsel Thumbnail / PDF Çipi ile Çok Modlu Analiz ve Kaynak Kartları**  
   `![Multimodal Analiz ve Kaynak Kartları](screenshots/02_belge_rag_kaynaklar.png)`
3. **Highlight.js Sözdizimi Renklendirme, Kopyala ve Canlı HTML/CSS/JS Önizle Penceresi**  
   `![Kod Renklendirme ve Canlı Önizleme](screenshots/03_kod_blok_streaming.png)`

---

## 5. Gizlilik ve Güvenlik Önlemleri

- **Sıfır Hardcoded Gizli Veri:** Tüm erişim anahtarları (`HF_TOKEN`, `COLAB_API_KEY`) yalnızca `.env` veya Colab Secrets üzerinden okunur. Colab dış erişimi için ek hesap/token gerektirmeyen `cloudflared` (Cloudflare Quick Tunnel) kullanılır.
- **`.gitignore` Koruması:** `.env` ve `.env.*` dosyaları Git dışında tutulur; repoda yalnızca boş şablon `.env.example` bulunur.
- **Sandboxed Önizleme & AST Koruması:** HTML/CSS/JS önizleme penceresi `sandbox="allow-scripts"` izolasyonuyla çalışır; matematik aracı AST beyaz listesiyle kod enjeksiyonu ve DoS girişimlerini reddeder.

---

## 6. Test ve Değerlendirme

Sistem `/tests/test_suite.py` (`pytest`) ve `/tests/run_and_report.py` ile **16 farklı senaryoda** uçtan uca test edilmiştir. Tüm girdi, beklenen çıktı, gerçek çıktı ve ms ölçümleri [`docs/test_raporu.md`](test_raporu.md) dosyasında kayıtlıdır.

| Test Grubu | Senaryo ID'leri | Sonuç |
| :--- | :--- | :---: |
| Sağlık, Frontend & Gizlilik Sızıntı Kontrolü | `T01` | **BAŞARILI** |
| Normal, Karmaşık ve Uzun Metin (4000+ krk) Türkçe RAG | `T02`, `T03`, `T04` | **BAŞARILI** |
| Çoklu Dosya Yükleme (TXT/MD/CSV/PDF/DOCX) & Hatalı Dosya Koruması | `T05`, `T06` | **BAŞARILI** |
| Boş/Aşırı Uzun Girdi, AST Matematik Enjeksiyonu & TR Tarih-Saat | `T07`, `T08`, `T09` | **BAŞARILI** |
| SSE Streaming (3 Aşama), Canlı Web Fallback & 10 Sorgu Hız Benchmark | `T10`, `T11`, `T12` | **BAŞARILI** |
| **Gündelik Sohbet Router Koruması** (`"naber"`, `"selam"`, `"günün nasıl geçti"`) | `T13` | **BAŞARILI** |
| **Görsel Yükleme (PNG) & Multimodal Vision Analizi** | `T14` | **BAŞARILI** |
| **Sohbet İçi `+` PDF Eklentisi (Otomatik İndeks + Bağlam)** | `T15` | **BAŞARILI** |
| **Kodlama Niyeti (`code`) — Python & Önizlenebilir HTML/CSS Çıktısı** | `T16` | **BAŞARILI** |

---

## 7. Sonuç, Kazanımlar ve Sınırlılıklar

### Kazanımlar
- Tek T4 GPU üzerinde hem BİLGE-1B anlamsal aramasını hem de Qwen2.5-VL-7B görsel/sohbet/kodlama yeteneklerini 4-bit NF4 + `max_pixels` optimizasyonuyla verimli biçimde birleştiren sade bir v3.1 mimarisi kuruldu.
- Gündelik sohbetin yanlışlıkla web aramasına düşmesi sorunu 5 niyetli akıllı router ile kesin olarak çözüldü.
- Modern `+` eklenti butonu, kapatılabilir thumbnail/PDF çipleri, Highlight.js ve canlı HTML/CSS/JS önizleme penceresiyle profesyonel kullanıcı deneyimi sağlandı.

### Sınırlılıklar
- Tam GPU modu için Google Colab T4 (15 GB VRAM) önerilir; 4 GB yerel dizüstü GPU'larda sistem otomatik olarak düşük gecikmeli yerel moda geçer.
- PDF metin çıkarımı dijital metin katmanlı dosyaları kapsar; taranmış görüntü PDF'leri için OCR modülü yer almamaktadır.

---

## 8. Yapay Zekâ Desteği ve Kaynakça

### Yapay Zekâ Desteği Şeffaflık Bildirimi
Bu projenin mimari yükseltmesi (v3.1), FastAPI multimodal arka uç ve arayüz kodlaması, 16 senaryolu otomatik test paketi ve dokümantasyon süreçlerinde yapay zekâ kodlama asistanından destek alınmıştır. Tüm kodlar yerel ortamda çalıştırılarak doğrulanmış, tespit edilen hatalar giderilmiştir.

### Kaynakça
1. **TÜBİTAK BİLGEM — Bilge-embedding-1B:** https://huggingface.co/BILGEM-AI/Bilge-embedding-1B
2. **Alibaba Qwen — Qwen2.5-VL-7B-Instruct:** https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct
3. **FastAPI Dokümantasyonu (ASGI & StreamingResponse):** https://fastapi.tiangolo.com/
4. **Sentence-Transformers & Hugging Face Transformers (4-bit NF4):** https://www.sbert.net/ · https://huggingface.co/docs/transformers/
5. **Highlight.js & Cloudflare Quick Tunnel:** https://highlightjs.org/ · https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/
6. **PyPDF & python-docx:** https://pypdf.readthedocs.io/ · https://python-docx.readthedocs.io/
