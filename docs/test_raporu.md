# BİLGEM AI v3.2 (%100 BİLGE) — Otomatik Test ve Değerlendirme Raporu

- **Rapor Tarihi:** 26.12.2026 15:49:48 (TR / UTC+3)
- **Çalışma Ortamı:** Windows-10-10.0.26300-SP0 · Python 3.11.9
- **Test Modu:** `BILGE_MODE=local_light` (FastAPI `TestClient` üzerinden uçtan uca)
- **Özet Sonuç:** **17/17 BAŞARILI** (`0` başarısız)

> Bu rapor [`tests/run_and_report.py`](../tests/run_and_report.py) betiği tarafından gerçek API çağrılarıyla otomatik olarak üretilmiştir.

## Test Senaryoları Özet Tablosu

| ID | Senaryo | Süre (ms) | Durum | Not |
| :--- | :--- | :---: | :---: | :--- |
| `T01` | Sağlık (Pre-Load & PyMuPDF), v3.2 UI & Gizlilik Kontrolü | 33.14 | **BAŞARILI** | Sorun yok |
| `T02` | Normal Türkçe Belge Sorgusu (RAG) | 320.21 | **BAŞARILI** | Sorun yok |
| `T03` | Karmaşık Türkçe Bağlam & Özel Metin İndeksleme | 236.83 | **BAŞARILI** | Sorun yok |
| `T04` | Uzun Metin Parçalama (4900+ krk) & Derin Arama | 390.52 | **BAŞARILI** | Sorun yok |
| `T05` | Çoklu Belge Yükleme (PDF, DOCX, TXT, MD, CSV) | 299.46 | **BAŞARILI** | Sorun yok |
| `T06` | Görsel (.png/.jpg) & Desteklenmeyen/Boş Dosya Reddi | 4.27 | **BAŞARILI** | Sorun yok |
| `T07` | Boş, Yalnızca Boşluk ve Aşırı Uzun Girdi Yönetimi | 5.42 | **BAŞARILI** | Sorun yok |
| `T08` | Güvenli AST Matematik & Kod Enjeksiyonu Koruması | 54.3 | **BAŞARILI** | Sorun yok |
| `T09` | Türkiye Yerel Tarih ve Saat (UTC+3) | 47.64 | **BAŞARILI** | Sorun yok |
| `T10` | SSE Streaming & 3 Aşamalı BİLGE Pipeline Takibi | 14.02 | **BAŞARILI** | Sorun yok |
| `T11` | Canlı Web / Wikipedia Araması Fallback (web rotası) | 1329.57 | **BAŞARILI** | Wikipedia/Web canlı erişimi doğrulandı |
| `T12` | Performans ve Gecikme Benchmark — 10 Ardışık Sorgu | 2085.42 | **BAŞARILI** | Sorun yok |
| `T13` | 4 Rotalı Akıllı Router — Gündelik Sohbet & Tanıtım Koruması | 1386.55 | **BAŞARILI** | Sorun yok |
| `T14` | PyMuPDF (fitz) Toplu PDF/DOCX/TXT Tarama & İndeksleme Hız Testi | 392.74 | **BAŞARILI** | Sorun yok |
| `T15` | Sohbet İçi '+' PDF Eklentisi (ms Raporu) & Kodlama Rotası (code) | 1673.72 | **BAŞARILI** | Sorun yok |
| `T16` | Oyun & Genel Bilgi ('LoL oyununu biliyor musun?') — Web Sentezi & Sıfır RAG Reddi | 1526.3 | **BAŞARILI** | Sorun yok |
| `T17` | Özgür Gündelik Sohbet & Genel Bilgi (Katı RAG Kilidi Kaldırma Testi) | 694.4 | **BAŞARILI** | Sorun yok |

## Detaylı Girdi / Beklenen Çıktı / Gerçek Çıktı Kayıtları

### T01 — Sağlık (Pre-Load & PyMuPDF), v3.2 UI & Gizlilik Kontrolü
- **Girdi (Input):** GET /api/health ve GET /
- **Beklenen Çıktı:** models_ready=True, pdf_engine='pymupdf', v3.2 (%100 BİLGE) rozeti, sıfır sızıntı
- **Gerçek Çıktı:** HTTP 200/200, pdf=pymupdf, llm=OrkhonAI/Tigin-9B-Instruct, routes=('chat', 'rag', 'code', 'web')
- **Süre:** `33.14 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T02 — Normal Türkçe Belge Sorgusu (RAG)
- **Girdi (Input):** 1-5 yıl çalışan işçinin yıllık ücretli izin süresi kaç gündür?
- **Beklenen Çıktı:** intent='rag', İş Hukuku Özeti kaynağından '14 gün' bilgisini getirme
- **Gerçek Çıktı:** Kaynak: İş Hukuku Özeti (skor=0.43) | Yanıt: **Bilgi Havuzu (BİLGE-1B Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ile en alakalı bilgi...
- **Süre:** `320.21 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T03 — Karmaşık Türkçe Bağlam & Özel Metin İndeksleme
- **Girdi (Input):** Özel PQC metni ekleme + çok yan tümceli teknik soru
- **Beklenen Çıktı:** PQC Güvenlik Notu kaynağından ML-KEM / ML-DSA bilgisini döndürme
- **Gerçek Çıktı:** Kaynak sayısı: 1 | Yanıt: **Bilgi Havuzu (BİLGE-1B Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ile en alakalı bilgi...
- **Süre:** `236.83 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T04 — Uzun Metin Parçalama (4900+ krk) & Derin Arama
- **Girdi (Input):** 4990 karakterlik belge + metin sonundaki kural sorgusu
- **Beklenen Çıktı:** En az 4 parçaya bölünme ve '.env' bilgisini doğru geri getirme
- **Gerçek Çıktı:** Oluşan parça: 10 | Yanıt: **Bilgi Havuzu (BİLGE-1B Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ile en alakalı bilgi...
- **Süre:** `390.52 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T05 — Çoklu Belge Yükleme (PDF, DOCX, TXT, MD, CSV)
- **Girdi (Input):** 5 farklı belge formatı yükleme + DOCX içeriğinden sorgu
- **Beklenen Çıktı:** 5/5 dosya PyMuPDF+Bilge-1B ile indekslenmeli, 'kloroplast' bulunmalı
- **Gerçek Çıktı:** İşlenen: 5 belge (+5 parça, 144.71 ms) | Yanıt: **Bilgi Havuzu (BİLGE-1B Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ...
- **Süre:** `299.46 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T06 — Görsel (.png/.jpg) & Desteklenmeyen/Boş Dosya Reddi
- **Girdi (Input):** resim.png, foto.jpg, zararli.xyz ve 0 baytlık bos.txt yükleme
- **Beklenen Çıktı:** Tüm görsel/geçersiz dosyalar HTTP 400 ile reddedilmeli (Vision kapalı)
- **Gerçek Çıktı:** upload=400, attach_jpg=400 | Desteklenmeyen dosya türü '.jpg'. Yalnızca metin/belge formatları desteklenir: .csv, .docx, .md, ...
- **Süre:** `4.27 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T07 — Boş, Yalnızca Boşluk ve Aşırı Uzun Girdi Yönetimi
- **Girdi (Input):** '' , '   ' ve 4500 karakterlik metin
- **Beklenen Çıktı:** Tümünde HTTP 422 doğrulama yanıtı
- **Gerçek Çıktı:** HTTP kodları: boş=422, boşluk=422, 4500krk=422
- **Süre:** `5.42 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T08 — Güvenli AST Matematik & Kod Enjeksiyonu Koruması
- **Girdi (Input):** 15 çarpı 24 artı 40 | (3,5+1,5)*2 | __import__('os') | 9**999999
- **Beklenen Çıktı:** 400.0, 10.0 hesaplanmalı; zararlı/DoS ifadeleri None dönmeli
- **Gerçek Çıktı:** Sonuçlar: v1=400.0, v2=10.0, injection=None, pow_dos=None
- **Süre:** `54.3 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T09 — Türkiye Yerel Tarih ve Saat (UTC+3)
- **Girdi (Input):** 'Şu an Türkiye saati kaç?' ve 'Bugünün tarihi nedir?'
- **Beklenen Çıktı:** Geçerli HH:MM:SS ve DD.MM.YYYY Türkiye zamanı
- **Gerçek Çıktı:** Saat: Güncel Türkiye saati (UTC+3): **15:49:38** | Tarih: Bugünün Türkiye tarihi: **26.12.2026**
- **Süre:** `47.64 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T10 — SSE Streaming & 3 Aşamalı BİLGE Pipeline Takibi
- **Girdi (Input):** POST /api/chat/stream -> 'Bilge-embedding-1B modeli nedir?'
- **Beklenen Çıktı:** Sırasıyla embedding -> retrieval -> generation olayları, token akışı ve latency_ms
- **Gerçek Çıktı:** Aşamalar: embedding -> retrieval -> generation | Token paketi: 34 | Süreler: {'embedding_ms': 2.31, 'retrieval_ms': 2.47, 'generation_ms': 6.8}
- **Süre:** `14.02 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T11 — Canlı Web / Wikipedia Araması Fallback (web rotası)
- **Girdi (Input):** Havuz dışı sorgu: 'Göbeklitepe arkeolojik alanı nerededir?' (use_web=True)
- **Beklenen Çıktı:** Havuzda eşleşme olmadığında 'web' rotasına geçip canlı kaynak getirme
- **Gerçek Çıktı:** Rota: web | Kaynak: Canlı Web / Wikipedia Sentezi (4 sonuç: ['Web: Göbeklitepe - ktb.gov.tr', 'Web: GÖBEKLİTEPE - Kültür Portalı'])
- **Süre:** `1329.57 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Wikipedia/Web canlı erişimi doğrulandı

### T12 — Performans ve Gecikme Benchmark — 10 Ardışık Sorgu
- **Girdi (Input):** 10 farklı RAG, kod, sohbet ve araç sorgusu
- **Beklenen Çıktı:** Ortalama yanıt süresi < 500 ms ve %100 HTTP 200 başarısı
- **Gerçek Çıktı:** Ortalama: 208.54 ms | Min: 16.27 ms | P95: 316.48 ms | Maks: 484.11 ms
- **Süre:** `2085.42 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T13 — 4 Rotalı Akıllı Router — Gündelik Sohbet & Tanıtım Koruması
- **Girdi (Input):** 'naber', 'selam', 'merhaba', 'sen kimsin', 'kendini tanıt', 'neler yapabilirsin', 'nasılsın', 'günün nasıl geçti' (use_web=True)
- **Beklenen Çıktı:** Tümünde intent='chat', sources=[] ve sıfır Web/Bing sızıntısı
- **Gerçek Çıktı:** 'naber'->chat(src=0) | 'selam'->chat(src=0) | 'merhaba'->chat(src=0) | 'sen kimsin'->chat(src=0) | 'kendini tanıt'->chat(src=0) | 'neler yapabilirsin'->chat(src=0) | 'nasılsın'->chat(src=0) | 'günün nasıl geçti'->chat(src=0)
- **Süre:** `1386.55 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T14 — PyMuPDF (fitz) Toplu PDF/DOCX/TXT Tarama & İndeksleme Hız Testi
- **Girdi (Input):** 9 sayfalık PDF + 24 paragraflık DOCX + 60 satırlık TXT toplu yükleme ve sorgulama
- **Beklenen Çıktı:** < 2500 ms içinde PyMuPDF okuma + toplu indeksleme ve 9. sayfa bulgusunu getirme
- **Gerçek Çıktı:** Motor=pymupdf | +15 parça | Okuma=11.35ms | İndeks=315.94ms | Toplam=392.7ms
- **Süre:** `392.74 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T15 — Sohbet İçi '+' PDF Eklentisi (ms Raporu) & Kodlama Rotası (code)
- **Girdi (Input):** hiz_ozeti.pdf -> /api/attachments/prepare + Python & HTML kodlama sorguları
- **Beklenen Çıktı:** Okuma/indeksleme ms raporu + RAG kaynağı + Python/HTML 'code' blokları
- **Gerçek Çıktı:** PDF: read=0.94ms, idx=303.17ms | RAG=rag | Python=code | HTML=code
- **Süre:** `1673.72 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T16 — Oyun & Genel Bilgi ('LoL oyununu biliyor musun?') — Web Sentezi & Sıfır RAG Reddi
- **Girdi (Input):** 'LoL oyununu biliyor musun?' (use_web=True ve use_web=False)
- **Beklenen Çıktı:** Web açıkken doğal web sentezi, kapalıyken doğrudan chat; asla 'veritabanı yok' reddi yok
- **Gerçek Çıktı:** web_on=web(src=4) | web_off=chat | Yanıt: Evet, **League of Legends (LoL)** Riot Games tarafından geliştirilen dünyanın en popüler 5'e...
- **Süre:** `1526.3 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T17 — Özgür Gündelik Sohbet & Genel Bilgi (Katı RAG Kilidi Kaldırma Testi)
- **Girdi (Input):** 'naber, bugün ne yapalım?', 'film öner', 'satranç açılışları neler?'
- **Beklenen Çıktı:** Tümünde intent='chat', sources=[], 'veritabanı yok' reddi olmadan akıcı Türkçe yanıt
- **Gerçek Çıktı:** 'naber, bugün ne yapalım?'->chat(len=352) | 'film öner'->chat(len=447) | 'satranç açılışları neler?'->chat(len=458)
- **Süre:** `694.4 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

## Karşılaşılan Teknik Bulgular ve Çözümler

1. **%100 BİLGE & Pre-Load Mimarisi:** Görsel (Vision/Pillow) bileşenleri tamamen kaldırılarak sunucu açılışında hem `BILGEM-AI/Bilge-embedding-1B` (FP16) hem `OrkhonAI/Tigin-9B-Instruct` (4-bit NF4) belleğe ön yüklenir; Colab tarafında `/tmp/uvicorn.log` canlı izlenip modeller hazır olmadan Cloudflare tüneli açılmaz.
2. **Ultra Hızlı Belge Tarama:** C++ tabanlı `PyMuPDF` (`fitz`) ile çok sayfalı PDF + DOCX + TXT belgeleri milisaniyeler içinde okunup `batch_size=64` ile toplu vektörleştirilir.
3. **4 Rotalı Router & Güvenlik:** Yalnızca `chat`, `rag`, `code`, `web` rotaları kullanılır; gündelik sohbet asla Web/Bing'e düşmez, görsel dosyaları HTTP 400 ile reddedilir ve AST beyaz listesi kod enjeksiyonlarını engeller.
