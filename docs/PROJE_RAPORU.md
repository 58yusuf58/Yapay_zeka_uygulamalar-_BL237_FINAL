# BİLGEM AI v3.0 — Final Proje Raporu

**Proje:** TÜBİTAK BİLGE Tabanlı Modüler Türkçe Anlamsal Arama (RAG) ve Streaming Yapay Zekâ Asistanı  
**GitHub Deposu:** https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL  
**YouTube Tanıtım Videosu:** [YouTube Tanıtım Videosu Linki Buraya Eklenecek]

> **Video Çekimi Gizlilik Uyarısı:** Tanıtım videosu kaydı sırasında `.env` dosyası, terminal ortam değişkenleri, Google Colab **Secrets** paneli, `HF_TOKEN` ve `COLAB_API_KEY` değerleri **kesinlikle ekranda görünmemelidir**.

---

## 1. Proje Özeti ve Amaç

Bu proje, TÜBİTAK BİLGEM tarafından geliştirilen **`BILGEM-AI/Bilge-embedding-1B`** Türkçe embedding modelini merkeze alarak yalnızca basit bir sohbet kutusu yerine; çok formatlı belge yükleme, hibrit anlamsal arama (RAG), kaynak gösterme, güvenli araç kullanımı ve gerçek zamanlı yanıt akışı (SSE streaming) sunan uçtan uca modern bir yapay zekâ uygulaması geliştirmeyi amaçlar.

Sistem, asenkron **FastAPI** arka ucu ile karanlık tema / glassmorphism tabanlı modern web arayüzünü modüler biçimde birleştirir; hem Google Colab T4 GPU üzerinde tam 4-bit NF4 dil modeli desteğiyle hem de düşük VRAM'li yerel bilgisayarlarda sıfır hata ve düşük gecikmeyle çalışacak şekilde tasarlanmıştır.

---

## 2. Sistem Tasarımı

### 2.1. Üst Düzey Mimari Diyagramı

```mermaid
flowchart LR
    U["Kullanıcı Tarayıcısı<br/>Modern Dark Glassmorphism UI"] -->|"POST /api/chat/stream (SSE)<br/>POST /api/documents/upload"| API["FastAPI Asenkron Sunucu<br/>backend/main.py"]
    API --> DOC["DocumentStore<br/>TXT / MD / CSV / PDF / DOCX<br/>800 krk / 120 overlap"]
    API --> ENG["BilgeEngine<br/>backend/bilge_engine.py"]
    ENG -->|"1. Embedding & Niyet"| EMB["BILGEM-AI/Bilge-embedding-1B<br/>(GPU) veya Yerel Hibrit Motor"]
    ENG -->|"2. Retrieval (%76 Vek + %24 Kök)"| DOC
    ENG -->|"Havuzda Yoksa"| WEB["Wikipedia TR API &<br/>DuckDuckGo (Async)"]
    ENG -->|"Hesap / Tarih-Saat"| TOOLS["Güvenli AST Matematik &<br/>TR Saat/Tarih (UTC+3)"]
    ENG -->|"3. Generation (SSE Token Akışı)"| GEN["4-bit NF4 Turkish-Llama-8B-DPO<br/>veya Kaynaklı RAG Sentezleyici"]
    GEN -->|"event: stage / sources / token / done"| U
```

### 2.2. Modüler Klasör Yapısı

| Dizin / Dosya | Görevi |
| :--- | :--- |
| `backend/config.py` | `.env` tabanlı merkezi yapılandırma, gizli veri yalıtımı |
| `backend/schemas.py` | Pydantic v2 istek/yanıt veri modelleri ve sınır doğrulamaları |
| `backend/document_store.py` | TXT, MD, CSV, PDF, DOCX okuma ve örtüşmeli Türkçe parçalama |
| `backend/tools.py` | Güvenli AST matematik değerlendirici, TR tarih/saat ve asenkron web araması |
| `backend/bilge_engine.py` | BİLGE embedding, niyet yönlendirme, hibrit RAG ve SSE streaming motoru |
| `backend/main.py` | FastAPI REST + SSE uç noktaları ve frontend statik servisi |
| `frontend/index.html`, `styles.css`, `app.js` | Karanlık tema, glassmorphism, canlı 3 aşamalı durum çubuğu, kod renklendirme & kopyalama |
| `notebooks/bilgem_colab_server.ipynb` | Colab T4 GPU üzerinde FastAPI + BİLGE + token gerektirmeyen Cloudflare Quick Tunnel (`trycloudflare.com`) başlatıcı |
| `tests/test_suite.py` & `tests/run_and_report.py` | 12 senaryolu otomatik test paketi ve rapor üreticisi |
| `docs/` | Proje raporu, otomatik test raporu ve canlı sunum rehberi |

---

## 3. BİLGE Entegrasyonu

1. **Merkez Embedding ve Yönlendirme (`BILGEM-AI/Bilge-embedding-1B`):**
   - `SentenceTransformer` üzerinden `trust_remote_code=True` ve FP16 hassasiyetiyle yüklenir.
   - Sorgular `encode_query()`, belge parçaları `encode_document()` yöntemleriyle vektörleştirilir; benzerlik `similarity()` ile kosinüs uzayında hesaplanır.
2. **Hibrit Skorlama (Vektör + Türkçe Kök Örtüşmesi):**
   - Türkçe eklemeli dil yapısında hem anlamsal eşleşmeyi hem de teknik terim/kısaltma hassasiyetini korumak için sonuçlar $0.76 \times \text{Vektör} + 0.24 \times \text{Kök Anahtar Kelime}$ formülüyle sıralanır.
3. **4-bit NF4 Yanıt Üretimi ve Akış (Streaming):**
   - Colab T4 GPU (15 GB VRAM) ortamında `ytu-ce-cosmos/Turkish-Llama-8b-DPO-v0.1` modeli `BitsAndBytesConfig` (4-bit NF4, double quant, float16 compute) ile yüklenir ve `TextIteratorStreamer` üzerinden token token SSE akışına bağlanır.
4. **Esnek Çalışma Modları (`BILGE_MODE`):**
   - `gpu_full`: Colab T4 veya >=6 GB CUDA GPU üzerinde tam BİLGE + 4-bit LLM.
   - `colab_bridge`: Yerel arayüzün `.env` içindeki `COLAB_API_URL` üzerinden Colab GPU'ya bağlanması.
   - `local_light`: CPU veya 4 GB dizüstü GPU'larda sistem kilitlenmeden aynı API sözleşmesiyle anında çalışan düşük gecikmeli Türkçe hibrit vektör motoru.

---

## 4. Uygulama Görüntüleri

> Aşağıdaki yer tutucular canlı uygulama açıldığında alınacak ekran görüntüleri için ayrılmıştır (görselleri `docs/screenshots/` klasörüne ekleyebilirsiniz):

1. **Ana Ekran — Karanlık Tema, Glassmorphism & Canlı 3 Aşamalı BİLGE Durum Çubuğu**  
   `![Ana Ekran ve Canlı Durum Çubuğu](screenshots/01_ana_ekran_durum_cubugu.png)`
2. **Belge Yükleme (PDF/DOCX) ve Kaynaklı Anlamsal Arama Sonucu**  
   `![Belge Yükleme ve Kaynak Kartları](screenshots/02_belge_rag_kaynaklar.png)`
3. **Kod Bloğu Sözdizimi Renklendirme, Tek Tıkla Kopyalama ve Streaming Yanıt Süresi (ms)**  
   `![Kod Renklendirme ve Streaming](screenshots/03_kod_blok_streaming.png)`

---

## 5. Gizlilik ve Güvenlik Önlemleri

- **Sıfır Hardcoded Gizli Veri:** Tüm erişim anahtarları (`HF_TOKEN`, `COLAB_API_KEY`) yalnızca `.env` veya Colab Secrets üzerinden okunur. Colab dış erişimi için ek hesap/token gerektirmeyen `cloudflared` (Cloudflare Quick Tunnel) kullanılır.
- **`.gitignore` Koruması:** `.env` ve `.env.*` dosyaları Git takibinin dışında tutulur; repoda yalnızca boş şablon olarak `.env.example` yer alır.
- **API Güvenliği:** `/api/health` çıktısı gizli alanları kesinlikle döndürmez; mesaj uzunluğu (4000 karakter) ve dosya boyutu (10 MB) üst sınırlarla korunur.
- **Kod Enjeksiyonu Koruması:** Matematik aracı `eval()` yerine katı AST beyaz listesi kullanır; `__import__`, `exec` ve aşırı üs alma DoS girişimlerini reddeder.

---

## 6. Test ve Değerlendirme

Sistem, `/tests/test_suite.py` (`pytest`) ve `/tests/run_and_report.py` betikleriyle **12 farklı senaryoda** uçtan uca test edilmiştir. Tüm girdi, beklenen çıktı, gerçek çıktı ve milisaniye ölçümleri otomatik olarak [`docs/test_raporu.md`](test_raporu.md) dosyasında kayıtlıdır.

| Test Grubu | Senaryo ID'leri | Sonuç |
| :--- | :--- | :---: |
| Sağlık, Frontend & Gizlilik Sızıntı Kontrolü | `T01` | **BAŞARILI** |
| Normal, Karmaşık ve Uzun Metin (4000+ krk) Türkçe RAG | `T02`, `T03`, `T04` | **BAŞARILI** |
| Çoklu Dosya Yükleme (TXT/MD/CSV/PDF/DOCX) & Hatalı Dosya Koruması | `T05`, `T06` | **BAŞARILI** |
| Boş/Aşırı Uzun Girdi, AST Matematik Enjeksiyonu & TR Tarih-Saat | `T07`, `T08`, `T09` | **BAŞARILI** |
| SSE Streaming (3 Aşama), Canlı Web Fallback & 10 Sorgu Hız Benchmark | `T10`, `T11`, `T12` | **BAŞARILI** |

**Öne Çıkan Düzeltmeler:** Otomatik testler sırasında yakalanan 3 gerçek hata (`Bilge-embedding-1B` ve `1-5 yıl` ifadelerinin matematik motoruna düşmesi, `"hangi"` kelimesi içeren soruların tarih aracına yönlenmesi ve `/api/health` alan adlandırması) tespit edilerek giderilmiş ve 12/12 başarıya ulaşılmıştır.

---

## 7. Sonuç, Kazanımlar ve Sınırlılıklar

### Kazanımlar
- Yerli Türkçe embedding modeli `BILGEM-AI/Bilge-embedding-1B` etrafında modüler, okunabilir ve test edilebilir bir FastAPI + SSE mimarisi kuruldu.
- Modern karanlık tema web arayüzüyle kullanıcıya yalnızca yanıt değil; sistemin o an hangi BİLGE aşamasında olduğu (`Embedding → Retrieval → Generation`), hangi kaynaktan hangi benzerlik skoruyla yararlandığı ve yanıt süresi (`ms`) şeffaf biçimde sunuldu.
- Otomatik test ve gizli veri taraması süreçleriyle yüksek kod kalitesi sağlandı.

### Sınırlılıklar
- **Donanım / VRAM Sınırı:** 1B embedding + 8B 4-bit LLM'in aynı anda tam hızda çalışması için en az 12–15 GB VRAM (Google Colab T4 GPU) gerekir; 4 GB dizüstü GPU'larda sistem güvenli biçimde yerel hafif vektör moduna geçer.
- **PDF Metin Katmanı:** `pypdf` yalnızca dijital metin katmanı bulunan PDF'leri okur; taranmış görüntü PDF'leri için OCR modülü bu sürümde yer almamaktadır.
- **Bellek İçi İndeks:** Belge deposu sunucu yeniden başladığında sıfırlanır; kurumsal kalıcılık için ileriki sürümlerde Qdrant/FAISS disk kalıcılığı eklenebilir.

---

## 8. Yapay Zekâ Desteği ve Kaynakça

### Yapay Zekâ Desteği Şeffaflık Bildirimi
Bu projenin mimari planlaması, modüler FastAPI backend/frontend kodlaması, otomatik test senaryolarının hazırlanması ve teknik dokümantasyonun düzenlenmesi süreçlerinde yapay zekâ kodlama asistanından destek alınmıştır. Üretilen tüm kodlar yerel ortamda çalıştırılarak 12 senaryolu otomatik testlerle doğrulanmış, tespit edilen hatalar incelenip düzeltilmiş ve nihai doğrulama yapılmıştır.

### Kullanılan Modeller, Kütüphaneler ve Kaynaklar
1. **TÜBİTAK BİLGEM — Bilge-embedding-1B:** https://huggingface.co/BILGEM-AI/Bilge-embedding-1B
2. **YTÜ CE COSMOS — Turkish-Llama-8b-DPO-v0.1:** https://huggingface.co/ytu-ce-cosmos/Turkish-Llama-8b-DPO-v0.1
3. **FastAPI Dokümantasyonu (ASGI & StreamingResponse):** https://fastapi.tiangolo.com/
4. **Sentence-Transformers Dokümantasyonu:** https://www.sbert.net/
5. **Hugging Face Transformers & BitsAndBytes (4-bit NF4):** https://huggingface.co/docs/transformers/
6. **PyPDF & python-docx Belgeleri:** https://pypdf.readthedocs.io/ · https://python-docx.readthedocs.io/
7. **Türkçe Wikipedia MediaWiki API:** https://tr.wikipedia.org/w/api.php
