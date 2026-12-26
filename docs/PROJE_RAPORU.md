# BİLGEM AI v4.0 Pro (%100 BİLGE) — Final Proje Raporu

**Proje:** BİLGE-1B (`Bilge-embedding-1B` CUDA FP16) + `unsloth/Qwen3-8B-bnb-4bit` (Hazır 4-bit · T4 GPU) Çok Turlu Hafızalı, Çok Modlu Profesyonel Yapay Zekâ Asistanı  
**GitHub Deposu:** https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL  
**YouTube Tanıtım Videosu:** [YouTube Tanıtım Videosu Linki Buraya Eklenecek]

> **Video Çekimi Gizlilik Uyarısı:** Tanıtım videosu kaydı sırasında `.env` dosyası, terminal ortam değişkenleri, Google Colab **Secrets** paneli, `HF_TOKEN` ve `COLAB_API_KEY` değerleri **kesinlikle ekranda görünmemelidir**.

---

## 1. Proje Özeti ve Amaç

**BİLGEM AI v4.0 Pro**, önceki sürümü olan v3.2'nin BİLGE-1B çekirdeğini ve ultra hızlı belge tarama mimarisini koruyarak uygulamayı basit bir prototipten gerçek bir profesyonel yapay zekâ asistanı seviyesine taşır. Tüm görsel (Vision) yüklerinden arındırılan sistem; hazır 4-bit sıkıştırılmış **`unsloth/Qwen3-8B-bnb-4bit`** (~5.5 GB) modeli sayesinde 15 GB T4 GPU üzerinde ~6.5 GB boş VRAM bırakarak **`BILGEM-AI/Bilge-embedding-1B`** motorunu tam hızda **CUDA (FP16)** üzerinde çalıştırır.

v4.0 Pro ile birlikte katı *"veritabanı yok / bulunamadı"* kilidi `chat` ve `web` rotalarından tamamen kaldırılmış; **kayan pencere çok turlu hafıza (son 6–8 mesaj)**, **akıllı DuckDuckGo + Türkçe Wikipedia sentezi**, **4 tek tıkla asistan modu (Genel, Analist, Kodlama, Özetleyici)**, **çoklu sohbet geçmişi (`LocalStorage`)**, **mesaj aksiyon çubuğu** ve **açılır-kapanır kaynak çekmecesi** eklenmiştir.

---

## 2. Sistem Tasarımı

### 2.1. Üst Düzey Mimari Diyagramı

```mermaid
flowchart LR
    U["Kullanıcı Tarayıcısı<br/>Dark Glassmorphism UI (v4.0 Pro · Multi-Chat · 4 Mod)"] -->|"POST /api/attachments/prepare<br/>POST /api/chat/stream (SSE)"| API["FastAPI Pre-Load Sunucu<br/>backend/main.py"]
    API --> MEM["Sliding Window Memory<br/>(Oturum Başına Son 8 Mesaj)"]
    API --> DOC["PyMuPDF (fitz) + DocumentStore<br/>PDF / DOCX / TXT / MD / CSV"]
    API --> RTR["Kesin Ayrımlı 4 Rotalı Router<br/>chat | rag (>=0.45) | code | web"]
    RTR -->|"rag"| EMB["BILGEM-AI/Bilge-embedding-1B<br/>(CUDA FP16 · Batch=64)"]
    RTR -->|"web"| WEB["ddgs (tr-tr) + Wikipedia TR<br/>(>= 0.35 Benzerlik Filtresi)"]
    MEM --> LLM["unsloth/Qwen3-8B-bnb-4bit<br/>(Hazır 4-bit · enable_thinking=False · TextIteratorStreamer)"]
    EMB --> LLM
    WEB --> LLM
    RTR -->|"chat / code"| LLM
    LLM -->|"SSE: stage / sources / token / done"| U
```

### 2.2. Modüler Klasör Yapısı

| Dizin / Dosya | Görevi |
| :--- | :--- |
| `backend/config.py` | `.env` tabanlı merkezi yapılandırma (`v4.0 Pro`, `BILGE_EMBEDDING_DEVICE=cuda`, `HF_HUB_ENABLE_HF_TRANSFER=1`, `WEB_MIN_SCORE=0.35`) |
| `backend/schemas.py` | Pydantic v2 istek/yanıt (`mode`, `session_id`, `history`, `history_used` ve `ms` ölçümleri) |
| `backend/document_store.py` | `PyMuPDF` (`fitz`) öncelikli hızlı PDF/DOCX/TXT/MD/CSV okuma ve parçalama |
| `backend/tools.py` | Güvenli AST matematik değerlendirici, TR tarih/saat, `ddgs` + TR Wikipedia + `BeautifulSoup` gerçek HTML sayfa okuyucu |
| `backend/bilge_engine.py` | Pre-loaded `Bilge-1B` (CUDA FP16) + `unsloth/Qwen3-8B-bnb-4bit`, `enable_thinking=False`, `<think>` filtresi, sıfır halüsinasyon web kalkanı & SSE |
| `backend/main.py` | Asenkron FastAPI REST + SSE uç noktaları (`/api/chat`, `/api/chat/stream`, `/api/modes`, `/api/documents`) |
| `frontend/index.html`, `styles.css`, `app.js` | Dinamik 5 Temalı (`Bakır Grafit`, `Orman Adaçayı`, `Gece İndigo`, `Bordo Antrasit`, `Kağıt`) Ayarlar (⚙️) Çekmecesi, Özel Vurgu Rengi, Multi-Chat, 4 Mod, Editöryal Akış |
| `notebooks/bilgem_colab_server.ipynb` | Colab T4 GPU pre-load + `hf_transfer` + `/tmp/uvicorn.log` canlı log + token gerektirmeyen Cloudflare Quick Tunnel |
| `tests/test_suite.py` & `tests/run_and_report.py` | 23 senaryolu otomatik test paketi ve `docs/test_raporu.md` üreticisi |
| `docs/` | Final proje raporu, 20/20 otomatik test raporu ve canlı sunum rehberi |

---

## 3. v4.0 Pro Çekirdek Yetenekleri ve %100 BİLGE Mimarisi

1. **Merkez Embedding (`BILGEM-AI/Bilge-embedding-1B` — CUDA FP16):**
   - Qwen3-8B (4-bit) T4'te ~6.5 GB boş VRAM bıraktığı için sunucu açılışında **CUDA FP16** olarak belleğe ön yüklenir ve belgeleri `batch_size=64` ile yüksek hızda toplu vektörleştirir.
   - Hibrit skorlama ($0.76 \times \text{Vektör Kosinüs} + 0.24 \times \text{Türkçe Kök Anahtar Kelime}$) ile hem kavram benzerliğini hem teknik terimleri yakalar.
   - Kesin router ayrımı gereği `rag` yalnızca belge eklendiğinde veya yüksek benzerlik (`>= 0.45`) bulunduğunda; web sonuçları ise yalnızca `>= 0.35` benzerlikte kabul edilir.
2. **Türkçe Sohbet, Hafıza ve Sentez (`unsloth/Qwen3-8B-bnb-4bit` — Hazır 4-bit · T4 GPU):**
   - Hazır 4-bit sıkıştırılmış (~5.5 GB) model `hf_transfer` (`HF_HUB_ENABLE_HF_TRANSFER=1`) ile hızla indirilip çakışan ekstra `quantization_config` eklenmeden `AutoModelForCausalLM.from_pretrained(..., device_map="auto", low_cpu_mem_usage=True)` ile yüklenir.
   - **Hızlı & Temiz Çıktı (`enable_thinking=False`):** `apply_chat_template(..., enable_thinking=False)` ile uzun `<think>...</think>` blokları devre dışı bırakılır; ek güvenlik ağı olarak `StreamStopFilter` ve `strip_thinking_blocks()` olası `<think>` etiketlerini anında temizler.
   - **Çok Turlu Kayan Pencere Hafızası:** Oturum başına son 8 mesaj (`user`/`assistant`) bağlam olarak sohbet şablonuna aktarılır.
   - **4 Tek Tıkla Asistan Modu & Kararlı Üretim:** `Genel` ($T=0.5$, `max_new_tokens=512`), `Analist` ($T=0.25$, `768`), `Kodlama` ($T=0.20$, `768`) ve `Özetleyici` ($T=0.30$, `512`) modları; `repetition_penalty=1.08`, `top_p=0.9`, çoklu `eos_token_id` listesi (`<|im_end|>`, `<|endoftext|>`, `</s>`) ve `StopOnPatternsCriteria` + halüsinasyon kalkanıyla çalışır.
3. **Gerçek Web Sayfası Okuma (HTML Scraping) & `>= 0.35` Sıfır Halüsinasyon Kalkanı:**
   - Araştırma, hikâye, yetenek, rehber veya *"nasıl yapılır / nasıl atılır"* soruları doğrudan `web` rotasına yönlendirilir; `ddgs` (`region="tr-tr"`) + Türkçe Wikipedia API sonuçlarından en alakalı ilk 2 sayfanın gerçek HTML içeriği `httpx` + `BeautifulSoup` (4 sn timeout) ile temizlenip ~2000 karakterlik metin çıkarılır.
   - `Bilge-embedding-1B` benzerlik skoru **`0.35` altındaki tüm çöp sonuçlar** elenir; modele yalnızca verilen gerçek web metnindeki bilgileri kullanması ve geçmeyen detayları uydurmaması talimatı verilir.
4. **Dinamik 5 Temalı Ayarlar Paneli (⚙️) & Editöryal Web Arayüzü:**
   - Tüm arayüz renkleri CSS değişkenlerine (`:root` & `[data-theme]`) bağlıdır; `Bakır Grafit`, `Orman Adaçayı`, `Gece İndigo`, `Bordo Antrasit` ve `Kağıt (Açık Tema)` hazır paletleri, özel vurgu renk seçici (`<input type="color">` + 6 hızlı nokta), yazı boyutu, mesaj aralığı ve noktalı grid dokusu `LocalStorage` ile kalıcı olarak saklanır.
   - Sol panelde Çoklu Sohbet Geçmişi (`+ Yeni Sohbet`), boş sohbette 4 Hızlı Başlangıç Kartı, 4 Tek Tıkla Mod, her yanıt altında Kopyala / Yeniden Üret / `.md` İndir çubuğu, varsayılan kapalı Kaynak Accordion ve Akıllı Scroll Kilidi yer alır.

---

## 4. Uygulama Görüntüleri

Aşağıdaki ekran görüntüleri canlı çalışan **BİLGEM AI v4.0 Pro** çok temalı web arayüzünden (`1440×900`) alınmıştır:

### 4.1. Bakır Grafit (Varsayılan) Editöryal Sohbet (`chat` Rotası)
![Bakır Grafit Editöryal Sohbet](screenshots/01_genel_sohbet.png)

### 4.2. Dinamik 5 Temalı Ayarlar Çekmecesi (`⚙️`) ve Özel Vurgu Rengi
![5 Temalı Ayarlar Çekmecesi](screenshots/02_tema_ayarlari.png)

### 4.3. Belge / PDF Yükleme ve Açılır-Kapanır BİLGE-1B Kaynak Çekmecesi (`rag` Rotası)
![Belge Yükleme ve BİLGE-1B Kaynak Çekmecesi](screenshots/03_belge_rag_analizi.png)

### 4.4. Kodlama Rotası, Highlight.js Renklendirme ve Tek Tıkla Kopyalama (`code` Rotası)
![Kodlama Rotası ve Highlight.js Kod Bloğu](screenshots/04_kod_yazma.png)

### 4.5. Kağıt (Açık Tema) Yüksek Kontrastlı Okuma ve Kod Görünümü
![Kağıt Açık Tema Görünümü](screenshots/05_acik_tema_kagit.png)

---

## 5. Gizlilik ve Güvenlik Önlemleri

- **Sıfır Hardcoded Gizli Veri:** `HF_TOKEN` ve `COLAB_API_KEY` yalnızca `.env` veya Colab Secrets üzerinden okunur. Colab canlı bağlantısı için token gerektirmeyen `cloudflared` (Cloudflare Quick Tunnel) kullanılır.
- **`.gitignore` Koruması:** `.env` ve `.env.*` dosyaları Git dışındadır; repoda yalnızca boş şablon `.env.example` bulunur.
- **Format & AST Koruması:** Görsel (`.png`, `.jpg`) ve desteklenmeyen dosyalar HTTP 400 ile reddedilir; matematik aracı AST beyaz listesiyle kod enjeksiyonu ve DoS girişimlerini engeller.

---

## 6. Test ve Değerlendirme

Sistem `tests/test_suite.py` (`pytest`) ve `tests/run_and_report.py` ile **23 farklı senaryoda** uçtan uca test edilmiştir. Tüm girdi, beklenen çıktı, gerçek çıktı ve ms ölçümleri [`docs/test_raporu.md`](test_raporu.md) dosyasında kayıtlıdır.

| Test Grubu | Senaryo ID'leri | Sonuç |
| :--- | :--- | :---: |
| Sağlık (`models_ready`, `pymupdf`), Frontend `v4.0 Pro` & Gizlilik | `T01` | **BAŞARILI** |
| Normal, Karmaşık ve Uzun Metin (4000+ krk) Türkçe RAG | `T02`, `T03`, `T04` | **BAŞARILI** |
| Çoklu Dosya Yükleme (PDF/DOCX/TXT/MD/CSV) & Geçersiz/Görsel Uzantı Reddi | `T05`, `T06` | **BAŞARILI** |
| Boş/Aşırı Uzun Girdi/Geçersiz Mod, AST Matematik Enjeksiyonu & TR Tarih-Saat | `T07`, `T08`, `T09` | **BAŞARILI** |
| SSE Streaming (3 Aşama), Canlı Web Sentezi & 10 Sorgu Hız Benchmark | `T10`, `T11`, `T12` | **BAŞARILI** |
| Gündelik Sohbet & Tanıtım Router Koruması (Web/RAG/Bing Kapalı) | `T13` | **BAŞARILI** |
| PyMuPDF Hızlı Toplu Belge Tarama (9 Sayfa PDF + DOCX + TXT) Hız Testi | `T14` | **BAŞARILI** |
| Sohbet İçi `+` PDF Eklentisi (`read_ms`/`index_ms`) & Kodlama Niyeti (`code`) | `T15` | **BAŞARILI** |
| Oyun/Genel Kültür Web Sentezi (`"LoL oyununu biliyor musun?"`) & Özgür Sohbet | `T16`, `T17` | **BAŞARILI** |
| **Çok Turlu Kayan Pencere Hafızası (Kod Güncelleme, Kısaltma, 8 Mesaj Sınırı)** | `T18` | **BAŞARILI** |
| **4 Tek Tıkla Asistan Modu (`Genel`, `Analist`, `Kodlama`, `Özetleyici`)** | `T19` | **BAŞARILI** |
| **Web Zaman Aşımı Dayanıklılığı (Graceful Fallback) & Router Kesin Ayrımı** | `T20` | **BAŞARILI** |
| **Stop Token Listesi, `StoppingCriteria`, Token Limitleri & Meta-Yorum Koruması** | `T21` | **BAŞARILI** |
| **Kesin Web Kalite Filtresi (`>= 0.35` Benzerlik Eşiği ile Çöp Sonuç Eleme)** | `T22` | **BAŞARILI** |
| **Gerçek Web Sayfası Okuma (BeautifulSoup), Router & 5 Temalı Ayarlar Paneli UI** | `T23` | **BAŞARILI** |

---

## 7. Sonuç, Kazanımlar ve Sınırlılıklar

### Kazanımlar
- Görsel işlem yükü olmadan `Bilge-embedding-1B` (CUDA FP16) + `unsloth/Qwen3-8B-bnb-4bit` yığını üzerinde hem hızlı hem yüksek doğruluklu bir profesyonel yapay zekâ asistanı deneyimi oluşturuldu.
- Çok turlu kayan pencere hafızası ve 4 tek tıkla asistan moduyla takip komutları ve farklı kullanım senaryoları (kodlama, özetleme, analiz, sohbet) tek platformda birleştirildi.
- Çoklu sohbet geçmişi, açılır-kapanır kaynak çekmecesi, tek tıkla kopyalama/yeniden üretme/Markdown dışa aktarma ve akıllı scroll kilidiyle kurumsal düzeyde kullanıcı deneyimi sağlandı.

### Sınırlılıklar
- `Bilge-1B` (CUDA FP16) + `unsloth/Qwen3-8B-bnb-4bit` (~5.5 GB) GPU ön yüklemesi için Colab T4 (15 GB VRAM) önerilir (`hf_transfer` ile ilk kurulum **~2–3 dakika** sürer); düşük VRAM'li yerel cihazlarda sistem otomatik yerel hızlı moda geçer.
- Dijital metin katmanı bulunmayan taranmış görüntü PDF'leri için OCR modülü yer almamaktadır.

---

## 8. Yapay Zekâ Desteği ve Kaynakça

### Yapay Zekâ Desteği Şeffaflık Bildirimi
Bu projenin v4.0 Pro (%100 BİLGE) mimari yükseltmesi, çok turlu hafıza ve mod destekli FastAPI arka uç, çoklu sohbetli modern karanlık tema ön yüz geliştirmesi, 20 senaryolu otomatik test paketi ve dokümantasyon süreçlerinde yapay zekâ kodlama asistanından destek alınmıştır. Tüm kodlar yerel ortamda çalıştırılarak doğrulanmış, tespit edilen hatalar giderilmiştir.

### Kaynakça
1. **TÜBİTAK BİLGEM — Bilge-embedding-1B:** https://huggingface.co/BILGEM-AI/Bilge-embedding-1B
2. **Unsloth / Qwen — Qwen3-8B (Hazır 4-bit BnB):** https://huggingface.co/unsloth/Qwen3-8B-bnb-4bit
3. **PyMuPDF (fitz) Dokümantasyonu:** https://pymupdf.readthedocs.io/
4. **FastAPI, Sentence-Transformers & Transformers (4-bit NF4):** https://fastapi.tiangolo.com/ · https://www.sbert.net/ · https://huggingface.co/docs/transformers/
5. **Highlight.js & Cloudflare Quick Tunnel:** https://highlightjs.org/ · https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/
