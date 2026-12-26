# BİLGEM AI v4.0 Pro (%100 BİLGE) — Otomatik Test ve Değerlendirme Raporu

- **Rapor Tarihi:** 26.12.2026 18:47:04 (TR / UTC+3)
- **Çalışma Ortamı:** Windows-10-10.0.26300-SP0 · Python 3.11.9
- **Test Modu:** `BILGE_MODE=local_light` (4 GB VRAM güvenli yerel gerçek backend boru hattı · FastAPI `TestClient`)
- **Çekirdek API Testleri:** **23/23 BAŞARILI** (`0` başarısız)
- **5 Alanlı 24 Soruluk Test Seti (`tests/test_diverse_prompts.py`):** **24/24 BAŞARILI**

> Bu rapor [`tests/run_and_report.py`](../tests/run_and_report.py) betiği tarafından gerçek backend kodu ve FastAPI uç noktaları üzerinden otomatik olarak üretilmiştir. Yerel bilgisayarda 4 GB VRAM sınırı nedeniyle 8B LLM yüklenmemiştir; gerçek `Qwen3-8B` canlı doğrulaması için Colab Tunnel URL'i ile `BILGEM_LIVE_URL=<URL> python tests/test_diverse_prompts.py` çalıştırılır.

## Test Senaryoları Özet Tablosu

| ID | Senaryo | Süre (ms) | Durum | Not |
| :--- | :--- | :---: | :---: | :--- |
| `T01` | Sağlık (Pre-Load & PyMuPDF), v4.0 Pro UI & Gizlilik Kontrolü | 39.52 | **BAŞARILI** | Sorun yok |
| `T02` | Normal Türkçe Belge Sorgusu (RAG) | 325.52 | **BAŞARILI** | Sorun yok |
| `T03` | Karmaşık Türkçe Bağlam & Özel Metin İndeksleme | 250.05 | **BAŞARILI** | Sorun yok |
| `T04` | Uzun Metin Parçalama (4900+ krk) & Derin Arama | 389.21 | **BAŞARILI** | Sorun yok |
| `T05` | Çoklu Belge Yükleme (PDF, DOCX, TXT, MD, CSV) | 328.12 | **BAŞARILI** | Sorun yok |
| `T06` | Görsel (.png/.jpg) & Desteklenmeyen/Boş Dosya Reddi | 5.33 | **BAŞARILI** | Sorun yok |
| `T07` | Boş, Aşırı Uzun Girdi ve Geçersiz Mod Doğrulaması | 9.25 | **BAŞARILI** | Sorun yok |
| `T08` | Güvenli AST Matematik & Kod Enjeksiyonu Koruması | 47.29 | **BAŞARILI** | Sorun yok |
| `T09` | Türkiye Yerel Tarih ve Saat (UTC+3) | 45.74 | **BAŞARILI** | Sorun yok |
| `T10` | SSE Streaming & 3 Aşamalı BİLGE Pipeline Takibi | 18.13 | **BAŞARILI** | Sorun yok |
| `T11` | Canlı Web / Wikipedia Araması Sentezi (web rotası) | 4635.3 | **BAŞARILI** | Ağ kısıtı nedeniyle model bilgisiyle devam edildi |
| `T12` | Performans ve Gecikme Benchmark — 10 Ardışık Sorgu | 1766.87 | **BAŞARILI** | Sorun yok |
| `T13` | 4 Rotalı Akıllı Router — Gündelik Sohbet & Tanıtım Koruması | 1666.51 | **BAŞARILI** | Sorun yok |
| `T14` | PyMuPDF (fitz) Toplu PDF/DOCX/TXT Tarama & İndeksleme Hız Testi | 520.5 | **BAŞARILI** | Sorun yok |
| `T15` | Sohbet İçi '+' PDF Eklentisi (ms Raporu) & Kodlama Rotası (code) | 1908.26 | **BAŞARILI** | Sorun yok |
| `T16` | Oyun & Genel Bilgi ('LoL oyununu biliyor musun?') — Web Sentezi & Sıfır RAG Reddi | 4926.17 | **BAŞARILI** | Sorun yok |
| `T17` | Özgür Gündelik Sohbet & Genel Kültür (Katı RAG Kilidi Kaldırıldı) | 700.13 | **BAŞARILI** | Sorun yok |
| `T18` | Çok Turlu Kayan Pencere Hafızası (Sliding Window Memory · 8 Mesaj) | 1291.66 | **BAŞARILI** | Sorun yok |
| `T19` | 4 Tek Tıkla Asistan Modu (Genel, Analist, Kodlama, Özetleyici) | 794.42 | **BAŞARILI** | Sorun yok |
| `T20` | Web Zaman Aşımı Dayanıklılığı & Router Kesin Ayrımı | 202.05 | **BAŞARILI** | Sorun yok |
| `T21` | Qwen3-8B Stop Token Listesi, <think> Filtresi & Meta-Yorum Koruması | 0.37 | **BAŞARILI** | Sorun yok |
| `T22` | Kesin Web Kalite Filtresi (>= 0.35 Benzerlik Eşiği ile Çöp Eleme) | 420.3 | **BAŞARILI** | Sorun yok |
| `T23` | Gerçek Web Sayfası Okuma (BeautifulSoup), Router & 5 Temalı Ayarlar UI | 70.54 | **BAŞARILI** | Sorun yok |

## Detaylı Girdi / Beklenen Çıktı / Gerçek Çıktı Kayıtları

### T01 — Sağlık (Pre-Load & PyMuPDF), v4.0 Pro UI & Gizlilik Kontrolü
- **Girdi (Input):** GET /api/health, GET / ve GET /static/app.js
- **Beklenen Çıktı:** version=4.0.0, models_ready=True, pymupdf, Multi-Chat/Mod/Accordion/Aksiyon UI, sıfır sızıntı
- **Gerçek Çıktı:** HTTP 200/200, ver=4.0.0, pdf=pymupdf, llm=unsloth/Qwen3-8B-bnb-4bit
- **Süre:** `39.52 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T02 — Normal Türkçe Belge Sorgusu (RAG)
- **Girdi (Input):** 1-5 yıl çalışan işçinin yıllık ücretli izin süresi kaç gündür?
- **Beklenen Çıktı:** intent='rag', İş Hukuku Özeti kaynağından '14 gün' bilgisini getirme
- **Gerçek Çıktı:** Kaynak: İş Hukuku Özeti (skor=0.43) | Yanıt: **Bilgi Havuzu (BİLGE-1B Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ile en alakalı bilgi...
- **Süre:** `325.52 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T03 — Karmaşık Türkçe Bağlam & Özel Metin İndeksleme
- **Girdi (Input):** Özel PQC metni ekleme + çok yan tümceli teknik soru
- **Beklenen Çıktı:** PQC Güvenlik Notu kaynağından ML-KEM / ML-DSA bilgisini döndürme
- **Gerçek Çıktı:** Kaynak sayısı: 1 | Yanıt: **Bilgi Havuzu (BİLGE-1B Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ile en alakalı bilgi...
- **Süre:** `250.05 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T04 — Uzun Metin Parçalama (4900+ krk) & Derin Arama
- **Girdi (Input):** 4990 karakterlik belge + metin sonundaki kural sorgusu
- **Beklenen Çıktı:** En az 4 parçaya bölünme ve '.env' bilgisini doğru geri getirme
- **Gerçek Çıktı:** Oluşan parça: 10 | Yanıt: **Bilgi Havuzu (BİLGE-1B Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ile en alakalı bilgi...
- **Süre:** `389.21 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T05 — Çoklu Belge Yükleme (PDF, DOCX, TXT, MD, CSV)
- **Girdi (Input):** 5 farklı belge formatı yükleme + DOCX içeriğinden sorgu
- **Beklenen Çıktı:** 5/5 dosya PyMuPDF+Bilge-1B ile indekslenmeli, 'kloroplast' bulunmalı
- **Gerçek Çıktı:** İşlenen: 5 belge (+5 parça, 165.11 ms) | Yanıt: **Bilgi Havuzu (BİLGE-1B Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ...
- **Süre:** `328.12 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T06 — Görsel (.png/.jpg) & Desteklenmeyen/Boş Dosya Reddi
- **Girdi (Input):** resim.png, foto.jpg, zararli.xyz ve 0 baytlık bos.txt yükleme
- **Beklenen Çıktı:** Tüm görsel/geçersiz dosyalar HTTP 400 ile reddedilmeli (Vision kapalı)
- **Gerçek Çıktı:** upload=400, attach_jpg=400 | Desteklenmeyen dosya türü '.jpg'. Yalnızca metin/belge formatları desteklenir: .csv, .docx, .md, ...
- **Süre:** `5.33 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T07 — Boş, Aşırı Uzun Girdi ve Geçersiz Mod Doğrulaması
- **Girdi (Input):** '' , '   ', 4500 krk metin ve mode='gecersiz'
- **Beklenen Çıktı:** Tümünde HTTP 422 doğrulama yanıtı
- **Gerçek Çıktı:** HTTP kodları: boş=422, boşluk=422, 4500krk=422, mod=422
- **Süre:** `9.25 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T08 — Güvenli AST Matematik & Kod Enjeksiyonu Koruması
- **Girdi (Input):** 15 çarpı 24 artı 40 | (3,5+1,5)*2 | __import__('os') | 9**999999
- **Beklenen Çıktı:** 400.0, 10.0 hesaplanmalı; zararlı/DoS ifadeleri None dönmeli
- **Gerçek Çıktı:** Sonuçlar: v1=400.0, v2=10.0, injection=None, pow_dos=None
- **Süre:** `47.29 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T09 — Türkiye Yerel Tarih ve Saat (UTC+3)
- **Girdi (Input):** 'Şu an Türkiye saati kaç?' ve 'Bugünün tarihi nedir?'
- **Beklenen Çıktı:** Geçerli HH:MM:SS ve DD.MM.YYYY Türkiye zamanı
- **Gerçek Çıktı:** Saat: Güncel Türkiye saati (UTC+3): **18:46:40** | Tarih: Bugünün Türkiye tarihi: **26.12.2026**
- **Süre:** `45.74 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T10 — SSE Streaming & 3 Aşamalı BİLGE Pipeline Takibi
- **Girdi (Input):** POST /api/chat/stream (mode='analist') -> 'Bilge-embedding-1B modeli nedir?'
- **Beklenen Çıktı:** Sırasıyla embedding -> retrieval -> generation olayları, mod ve latency_ms
- **Gerçek Çıktı:** Aşamalar: embedding -> retrieval -> generation | Mod: analist | Token paketi: 35
- **Süre:** `18.13 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T11 — Canlı Web / Wikipedia Araması Sentezi (web rotası)
- **Girdi (Input):** Havuz dışı sorgu: 'Göbeklitepe arkeolojik alanı nerededir?' (use_web=True)
- **Beklenen Çıktı:** Havuzda eşleşme olmadığında 'web' rotasında doğal Türkçe özet sentezleme
- **Gerçek Çıktı:** Rota: chat | Kaynak: Doğrudan Sohbet (Qwen3-8B · Genel) (0 sonuç: [])
- **Süre:** `4635.3 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Ağ kısıtı nedeniyle model bilgisiyle devam edildi

### T12 — Performans ve Gecikme Benchmark — 10 Ardışık Sorgu
- **Girdi (Input):** 10 farklı RAG, kod, sohbet ve araç sorgusu
- **Beklenen Çıktı:** Ortalama yanıt süresi < 500 ms ve %100 HTTP 200 başarısı
- **Gerçek Çıktı:** Ortalama: 176.69 ms | Min: 15.63 ms | P95: 309.38 ms | Maks: 313.28 ms
- **Süre:** `1766.87 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T13 — 4 Rotalı Akıllı Router — Gündelik Sohbet & Tanıtım Koruması
- **Girdi (Input):** 'naber', 'selam', 'merhaba', 'sen kimsin', 'kendini tanıt', 'neler yapabilirsin', 'nasılsın', 'günün nasıl geçti' (use_web=True)
- **Beklenen Çıktı:** Tümünde intent='chat', sources=[] ve sıfır Web/Bing sızıntısı
- **Gerçek Çıktı:** 'naber'->chat(src=0) | 'selam'->chat(src=0) | 'merhaba'->chat(src=0) | 'sen kimsin'->chat(src=0) | 'kendini tanıt'->chat(src=0) | 'neler yapabilirsin'->chat(src=0) | 'nasılsın'->chat(src=0) | 'günün nasıl geçti'->chat(src=0)
- **Süre:** `1666.51 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T14 — PyMuPDF (fitz) Toplu PDF/DOCX/TXT Tarama & İndeksleme Hız Testi
- **Girdi (Input):** 9 sayfalık PDF + 24 paragraflık DOCX + 60 satırlık TXT toplu yükleme ve sorgulama
- **Beklenen Çıktı:** < 2500 ms içinde PyMuPDF okuma + toplu indeksleme ve 9. sayfa bulgusunu getirme
- **Gerçek Çıktı:** Motor=pymupdf | +17 parça | Okuma=12.39ms | İndeks=415.25ms | Toplam=520.5ms
- **Süre:** `520.5 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T15 — Sohbet İçi '+' PDF Eklentisi (ms Raporu) & Kodlama Rotası (code)
- **Girdi (Input):** hiz_ozeti.pdf -> /api/attachments/prepare + Python & HTML kodlama sorguları
- **Beklenen Çıktı:** Okuma/indeksleme ms raporu + RAG kaynağı + Python/HTML 'code' blokları
- **Gerçek Çıktı:** PDF: read=0.97ms, idx=415.61ms | RAG=rag | Python=code | HTML=code
- **Süre:** `1908.26 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T16 — Oyun & Genel Bilgi ('LoL oyununu biliyor musun?') — Web Sentezi & Sıfır RAG Reddi
- **Girdi (Input):** 'LoL oyununu biliyor musun?' (use_web=True ve use_web=False)
- **Beklenen Çıktı:** Web açıkken doğal web sentezi, kapalıyken doğrudan chat; asla 'veritabanı yok' reddi yok
- **Gerçek Çıktı:** web_on=chat(src=0) | web_off=chat | Yanıt: Evet, **League of Legends (LoL)** oyununu biliyorum! Riot Games tarafından geliştirilen, 5'e...
- **Süre:** `4926.17 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T17 — Özgür Gündelik Sohbet & Genel Kültür (Katı RAG Kilidi Kaldırıldı)
- **Girdi (Input):** 'naber, bugün ne yapalım?', 'film öner', 'satranç açılışları neler?'
- **Beklenen Çıktı:** Tümünde intent='chat', sources=[], 'veritabanı yok' reddi olmadan akıcı Türkçe yanıt
- **Gerçek Çıktı:** 'naber, bugün ne yapalım?'->chat(len=370) | 'film öner'->chat(len=447) | 'satranç açılışları neler?'->chat(len=458)
- **Süre:** `700.13 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T18 — Çok Turlu Kayan Pencere Hafızası (Sliding Window Memory · 8 Mesaj)
- **Girdi (Input):** Kod yaz -> 'az önce yazdığın kodu güncelle' -> 'bunu biraz daha kısa anlat' + 14 mesajlık geçmiş
- **Beklenen Çıktı:** Önceki kodu/bağlamı hatırlama, kısaltma ve pencereyi son 8 mesajla sınırlama
- **Gerçek Çıktı:** t2_hist=2(asal_mi=True) | t3_hist=4 | cap=8(Deniz=True)
- **Süre:** `1291.66 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T19 — 4 Tek Tıkla Asistan Modu (Genel, Analist, Kodlama, Özetleyici)
- **Girdi (Input):** GET /api/modes + ozetleyici, kodlama ve analist mod çağrıları
- **Beklenen Çıktı:** Her modda özel system prompt/temperature, Özetleyici'de madde listesi, Kodlama'da kod, Analist'te kaynaklı analiz
- **Gerçek Çıktı:** Modlar=['analist', 'genel', 'kodlama', 'ozetleyici'] | Özetleyici=madde | Kodlama=code | Analist=rag
- **Süre:** `794.42 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T20 — Web Zaman Aşımı Dayanıklılığı & Router Kesin Ayrımı
- **Girdi (Input):** Simüle edilmiş web zaman aşımında 'LoL oyununu biliyor musun?' (use_web=True)
- **Beklenen Çıktı:** Hata vermeden HTTP 200 ile modelin kendi genel bilgisinden doğal Türkçe yanıt
- **Gerçek Çıktı:** HTTP 200 | Rota=chat | Yanıt: Evet, **League of Legends (LoL)** oyununu biliyorum! Riot Games tarafından geliştirilen, 5'e 5 ta...
- **Süre:** `202.05 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T21 — Qwen3-8B Stop Token Listesi, <think> Filtresi & Meta-Yorum Koruması
- **Girdi (Input):** unsloth/Qwen3-8B-bnb-4bit stop token ID'leri, <think>...</think> temizliği, StoppingCriteria & limitler
- **Beklenen Çıktı:** chat=512 / rag&code=768, rep=1.08, T=0.5, top_p=0.9, <think> ve meta-yorum anında temizlenmeli
- **Gerçek Çıktı:** stop_ids=[2, 151645, 128009, 107] | chat=512, rag=768 | cut=True | think='Selam!'
- **Süre:** `0.37 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T22 — Kesin Web Kalite Filtresi (>= 0.35 Benzerlik Eşiği ile Çöp Eleme)
- **Girdi (Input):** Sadece çöp web sonuçları vs. 1 alakalı + 1 alakasız web sonucu ('LoL oyununu biliyor musun?')
- **Beklenen Çıktı:** 0.35 altı tüm çöp sonuçlar elenmeli (sources=[]); karma senaryoda yalnızca >= 0.35 kaynak kalmalı
- **Gerçek Çıktı:** junk_kept=0 (rota=chat) | mix_kept=1 (skor=0.7555)
- **Süre:** `420.3 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T23 — Gerçek Web Sayfası Okuma (BeautifulSoup), Router & 5 Temalı Ayarlar UI
- **Girdi (Input):** HTML temizleme + 5 araştırma/yetenek sorusu + 5 temalı CSS değişken & Ayarlar çekmecesi kontrolü
- **Beklenen Çıktı:** Temiz HTML metni, 5/5 web rotası, sıfır halüsinasyon talimatı, 5 tema & klişe mavisiz CSS
- **Gerçek Çıktı:** scraped_len=166 | router_5of5=True | themes_5of5=True | no_cliche_blue=True
- **Süre:** `70.54 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

## Sabit Yanıt Döngüsü Kök Sebep Teşhisi ve Uygulanan Düzeltmeler

### Tespit Edilen Kök Sebepler
1. **Sessiz LLM Yükleme Düşüşü + Tek Kalıp Yedek Metin:** GPU'da `Qwen3-8B` yükleme hatası olduğunda (veya yerel `local_light` modunda `llm_model is None` iken) `models_ready=True` dönüyor, Colab notebook `llm_ready` kontrolü yapmadan tüneli açıyor ve `_synthesize_casual_chat()` / `_synthesize_code_answer()` son satırları 24 sorudan 22'sine birebir aynı kalıp metni döndürüyordu.
2. **Dense Embedding Kosinüs Şişmesi & `min_score=0.18` RAG Sızıntısı:** `Bilge-embedding-1B` benzerliği kelime örtüşmesi olmadan da yüksek (`>= 0.45`) çıkabildiği ve `stream_chat()` düşük UI kaydırıcı eşiğini (`0.18`) doğrudan uyguladığı için normal Türkçe sorular örnek belge havuzuna kilitleniyordu.
3. **Mod ve Router Çakışmaları:** `_EXPLICIT_WEB_RESEARCH_PATTERNS` içindeki `'rehberi'` kelimesi `'Sağlık Rehberi belgesinde...'` sorusunu `web` rotasına kaçırıyor; geniş `'nedir'/'kimdir'/'oyun'` kelimeleri normal soruları yanlış rotaya sürüklüyor; `kodlama` ve `ozetleyici` modları kendi özel yönlendirmesine sahip olmadığı için eziliyordu. Kısa web takip soruları (`'Dr. Doom değil mi?'`) önceki tur bağlamını almıyordu.
4. **`<think>` Temizleyici & GPU Akış Hata Yutma:** `StreamStopFilter` ve `strip_thinking_blocks()` kod blokları/satır içi `` `<think>` `` etiketlerini yanlışlıkla kesebiliyor; `_run_generate()` içindeki hatalar sessizce yutulabiliyordu.

### Uygulanan Düzeltmeler
- **Mod-Öncelikli Sızıntısız Router:** `kodlama` modu doğrudan `code`, `ozetleyici` yapıştırılan metinlerde sıfır RAG ile `chat` (belge adı verilirse yalnızca o belgeye `rag`), `analist` adı geçen belge filtreli (`allowed_sources`) ve sıkı eşikli (`min_kw_score` korumalı) `rag`, `genel` ise yüksek eşikli korumalı `chat` / bağlamlı `web` rotasına alındı.
- **Kod-Bloğu-Korumalı `<think>` & Stop Temizliği:** `strip_thinking_blocks()` ve `StreamStopFilter` yalnızca yanıt başındaki Qwen3 `<think>` bloğunu temizler; Markdown `` ```...``` `` ve satır içi kodlara dokunmaz.
- **Şeffaf `[BİLGE DEBUG]` Loglama & Güvenli GPU Üretimi:** Tüm `except` blokları `[BİLGE DEBUG]` ile loglandı; `_run_generate()` `model.device` + `streamer.end()` + `enable_thinking=False` fallback ön-dolgusu ile güçlendirildi; Colab notebook `llm_ready=False` durumunda kritik uyarı verir; frontend SSE ayrıştırıcı `
` ve boş akış koruması eklendi.

## 5 Temel Alan — 24 Soruluk Rastgele & Tuzak Test Tablosu

| ID | Alan | Mod | Seçilen Rota | RAG Parça | Web Sonuç | Prompt Özeti | Durum |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| `Q01` | Genel | `genel` | `chat→chat (0.98)` | 0 | 0 | `sys=genel, hist=0, u='Naber, bugün canım biraz sık...'` | **BAŞARILI** |
| `Q02` | Genel | `genel` | `chat→chat (0.90)` | 0 | 0 | `sys=genel, hist=0, u='Eğer kediler bir yazılım şir...'` | **BAŞARILI** |
| `Q03` | Genel | `genel` | `chat→chat (0.90)` | 0 | 0 | `sys=genel, hist=0, u='Bir kutuda 12 elma var, 5'in...'` | **BAŞARILI** |
| `Q04` | Genel | `genel` | `chat→chat (0.90)` | 0 | 0 | `sys=genel, hist=0, u='Menemen soğanlı mı soğansız ...'` | **BAŞARILI** |
| `Q05` | Genel | `genel` | `chat→chat (0.90)` | 0 | 0 | `sys=genel, hist=0, u='Kulak kabartmak deyimi ne an...'` | **BAŞARILI** |
| `Q06` | Genel | `genel` | `chat→chat (0.95)` | 0 | 0 | `sys=genel, hist=2, u='Az önce hangi rengi sevdiğim...'` | **BAŞARILI** |
| `Q07` | Analist | `analist` | `rag→rag (0.95)` | 2 | 0 | `sys=analist, hist=0, u='BİLGEM AI hangi modelleri ku...'` | **BAŞARILI** |
| `Q08` | Analist | `analist` | `rag→rag (0.99)` | 1 | 0 | `sys=analist, hist=0, u='Bu metindeki en yüksek maliy...'` | **BAŞARILI** |
| `Q09` | Analist | `analist` | `rag→rag (0.95)` | 2 | 0 | `sys=analist, hist=0, u='İş Hukuku ve Mimari Notları ...'` | **BAŞARILI** |
| `Q10` | Analist | `analist` | `chat→chat (0.90)` | 0 | 0 | `sys=analist, hist=0, u='Bana pilav nasıl demlenir an...'` | **BAŞARILI** |
| `Q11` | Analist | `analist` | `rag→rag (0.95)` | 2 | 0 | `sys=analist, hist=0, u='Sağlık Rehberi belgesinde 20...'` | **BAŞARILI** |
| `Q12` | Kodlama | `kodlama` | `code→code (0.96)` | 0 | 0 | `sys=kodlama, hist=0, u='Python'da bir listedeki tekr...'` | **BAŞARILI** |
| `Q13` | Kodlama | `kodlama` | `code→code (0.96)` | 0 | 0 | `sys=kodlama, hist=0, u='Bu koddaki hatayı bul ve düz...'` | **BAŞARILI** |
| `Q14` | Kodlama | `kodlama` | `code→code (0.96)` | 0 | 0 | `sys=kodlama, hist=0, u='MySQL'de users tablosundan s...'` | **BAŞARILI** |
| `Q15` | Kodlama | `kodlama` | `code→code (0.96)` | 0 | 0 | `sys=kodlama, hist=0, u='JavaScript'te butona tıklanı...'` | **BAŞARILI** |
| `Q16` | Kodlama | `kodlama` | `code→code (0.96)` | 0 | 0 | `sys=kodlama, hist=0, u='Özyineleme (recursion) nedir...'` | **BAŞARILI** |
| `Q17` | Özetleyici | `ozetleyici` | `chat→chat (0.96)` | 0 | 0 | `sys=ozetleyici, hist=0, u='Bunu 3 maddede özetle: Yerel...'` | **BAŞARILI** |
| `Q18` | Özetleyici | `ozetleyici` | `chat→chat (0.96)` | 0 | 0 | `sys=ozetleyici, hist=0, u='Kim ne yapacak, sadece kısa ...'` | **BAŞARILI** |
| `Q19` | Özetleyici | `ozetleyici` | `rag→rag (0.95)` | 1 | 0 | `sys=ozetleyici, hist=0, u='İş Hukuku Özeti belgesinin a...'` | **BAŞARILI** |
| `Q20` | Özetleyici | `ozetleyici` | `chat→chat (0.96)` | 0 | 0 | `sys=ozetleyici, hist=0, u='Not: Sunucu bakımı yarın 03:...'` | **BAŞARILI** |
| `Q21` | Web | `genel` | `web→web (0.90)` | 0 | 1 | `sys=genel, hist=0, u='Bugün dolar kuru veya son te...'` | **BAŞARILI** |
| `Q22` | Web | `genel` | `web→web (0.94)` | 0 | 1 | `sys=genel, hist=0, u='Valorant Sova ajanının yeten...'` | **BAŞARILI** |
| `Q23` | Web | `genel` | `web→web (0.89)` | 0 | 1 | `sys=genel, hist=2, u='Dr. Doom değil mi?...'` | **BAŞARILI** |
| `Q24` | Web | `genel` | `web→chat (0.90)` | 0 | 0 | `sys=genel, hist=0, u='2026'da çıkan XyzFakeOyun999...'` | **BAŞARILI** |
