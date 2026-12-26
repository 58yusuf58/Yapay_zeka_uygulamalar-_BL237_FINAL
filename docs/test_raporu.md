# BİLGEM AI v3.2 (%100 BİLGE) — Otomatik Test ve Değerlendirme Raporu

- **Rapor Tarihi:** 26.12.2026 15:10:51 (TR / UTC+3)
- **Çalışma Ortamı:** Windows-10-10.0.26300-SP0 · Python 3.11.9
- **Test Modu:** `BILGE_MODE=local_light` (FastAPI `TestClient` üzerinden uçtan uca)
- **Özet Sonuç:** **15/15 BAŞARILI** (`0` başarısız)

> Bu rapor [`tests/run_and_report.py`](../tests/run_and_report.py) betiği tarafından gerçek API çağrılarıyla otomatik olarak üretilmiştir.

## Test Senaryoları Özet Tablosu

| ID | Senaryo | Süre (ms) | Durum | Not |
| :--- | :--- | :---: | :---: | :--- |
| `T01` | Sağlık (Pre-Load & PyMuPDF), v3.2 UI & Gizlilik Kontrolü | 32.54 | **BAŞARILI** | Sorun yok |
| `T02` | Normal Türkçe Belge Sorgusu (RAG) | 331.0 | **BAŞARILI** | Sorun yok |
| `T03` | Karmaşık Türkçe Bağlam & Özel Metin İndeksleme | 248.59 | **BAŞARILI** | Sorun yok |
| `T04` | Uzun Metin Parçalama (4900+ krk) & Derin Arama | 403.49 | **BAŞARILI** | Sorun yok |
| `T05` | Çoklu Belge Yükleme (PDF, DOCX, TXT, MD, CSV) | 329.45 | **BAŞARILI** | Sorun yok |
| `T06` | Görsel (.png/.jpg) & Desteklenmeyen/Boş Dosya Reddi | 4.82 | **BAŞARILI** | Sorun yok |
| `T07` | Boş, Yalnızca Boşluk ve Aşırı Uzun Girdi Yönetimi | 6.63 | **BAŞARILI** | Sorun yok |
| `T08` | Güvenli AST Matematik & Kod Enjeksiyonu Koruması | 50.92 | **BAŞARILI** | Sorun yok |
| `T09` | Türkiye Yerel Tarih ve Saat (UTC+3) | 47.06 | **BAŞARILI** | Sorun yok |
| `T10` | SSE Streaming & 3 Aşamalı BİLGE Pipeline Takibi | 13.41 | **BAŞARILI** | Sorun yok |
| `T11` | Canlı Web / Wikipedia Araması Fallback (web rotası) | 1660.04 | **BAŞARILI** | Wikipedia/Web canlı erişimi doğrulandı |
| `T12` | Performans ve Gecikme Benchmark — 10 Ardışık Sorgu | 2143.39 | **BAŞARILI** | Sorun yok |
| `T13` | 4 Rotalı Akıllı Router — Gündelik Sohbet & Tanıtım Koruması | 1297.86 | **BAŞARILI** | Sorun yok |
| `T14` | PyMuPDF (fitz) Toplu PDF/DOCX/TXT Tarama & İndeksleme Hız Testi | 413.24 | **BAŞARILI** | Sorun yok |
| `T15` | Sohbet İçi '+' PDF Eklentisi (ms Raporu) & Kodlama Rotası (code) | 1676.78 | **BAŞARILI** | Sorun yok |

## Detaylı Girdi / Beklenen Çıktı / Gerçek Çıktı Kayıtları

### T01 — Sağlık (Pre-Load & PyMuPDF), v3.2 UI & Gizlilik Kontrolü
- **Girdi (Input):** GET /api/health ve GET /
- **Beklenen Çıktı:** models_ready=True, pdf_engine='pymupdf', v3.2 (%100 BİLGE) rozeti, sıfır sızıntı
- **Gerçek Çıktı:** HTTP 200/200, pdf=pymupdf, llm=OrkhonAI/Tigin-9B-Instruct, routes=('chat', 'rag', 'code', 'web')
- **Süre:** `32.54 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T02 — Normal Türkçe Belge Sorgusu (RAG)
- **Girdi (Input):** 1-5 yıl çalışan işçinin yıllık ücretli izin süresi kaç gündür?
- **Beklenen Çıktı:** intent='rag', İş Hukuku Özeti kaynağından '14 gün' bilgisini getirme
- **Gerçek Çıktı:** Kaynak: İş Hukuku Özeti (skor=0.43) | Yanıt: **Bilgi Havuzu (BİLGE-1B Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ile en alakalı bilgi...
- **Süre:** `331.0 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T03 — Karmaşık Türkçe Bağlam & Özel Metin İndeksleme
- **Girdi (Input):** Özel PQC metni ekleme + çok yan tümceli teknik soru
- **Beklenen Çıktı:** PQC Güvenlik Notu kaynağından ML-KEM / ML-DSA bilgisini döndürme
- **Gerçek Çıktı:** Kaynak sayısı: 1 | Yanıt: **Bilgi Havuzu (BİLGE-1B Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ile en alakalı bilgi...
- **Süre:** `248.59 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T04 — Uzun Metin Parçalama (4900+ krk) & Derin Arama
- **Girdi (Input):** 4990 karakterlik belge + metin sonundaki kural sorgusu
- **Beklenen Çıktı:** En az 4 parçaya bölünme ve '.env' bilgisini doğru geri getirme
- **Gerçek Çıktı:** Oluşan parça: 10 | Yanıt: **Bilgi Havuzu (BİLGE-1B Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ile en alakalı bilgi...
- **Süre:** `403.49 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T05 — Çoklu Belge Yükleme (PDF, DOCX, TXT, MD, CSV)
- **Girdi (Input):** 5 farklı belge formatı yükleme + DOCX içeriğinden sorgu
- **Beklenen Çıktı:** 5/5 dosya PyMuPDF+Bilge-1B ile indekslenmeli, 'kloroplast' bulunmalı
- **Gerçek Çıktı:** İşlenen: 5 belge (+5 parça, 151.89 ms) | Yanıt: **Bilgi Havuzu (BİLGE-1B Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ...
- **Süre:** `329.45 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T06 — Görsel (.png/.jpg) & Desteklenmeyen/Boş Dosya Reddi
- **Girdi (Input):** resim.png, foto.jpg, zararli.xyz ve 0 baytlık bos.txt yükleme
- **Beklenen Çıktı:** Tüm görsel/geçersiz dosyalar HTTP 400 ile reddedilmeli (Vision kapalı)
- **Gerçek Çıktı:** upload=400, attach_jpg=400 | Desteklenmeyen dosya türü '.jpg'. Yalnızca metin/belge formatları desteklenir: .csv, .docx, .md, ...
- **Süre:** `4.82 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T07 — Boş, Yalnızca Boşluk ve Aşırı Uzun Girdi Yönetimi
- **Girdi (Input):** '' , '   ' ve 4500 karakterlik metin
- **Beklenen Çıktı:** Tümünde HTTP 422 doğrulama yanıtı
- **Gerçek Çıktı:** HTTP kodları: boş=422, boşluk=422, 4500krk=422
- **Süre:** `6.63 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T08 — Güvenli AST Matematik & Kod Enjeksiyonu Koruması
- **Girdi (Input):** 15 çarpı 24 artı 40 | (3,5+1,5)*2 | __import__('os') | 9**999999
- **Beklenen Çıktı:** 400.0, 10.0 hesaplanmalı; zararlı/DoS ifadeleri None dönmeli
- **Gerçek Çıktı:** Sonuçlar: v1=400.0, v2=10.0, injection=None, pow_dos=None
- **Süre:** `50.92 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T09 — Türkiye Yerel Tarih ve Saat (UTC+3)
- **Girdi (Input):** 'Şu an Türkiye saati kaç?' ve 'Bugünün tarihi nedir?'
- **Beklenen Çıktı:** Geçerli HH:MM:SS ve DD.MM.YYYY Türkiye zamanı
- **Gerçek Çıktı:** Saat: Güncel Türkiye saati (UTC+3): **15:10:43** | Tarih: Bugünün Türkiye tarihi: **26.12.2026**
- **Süre:** `47.06 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T10 — SSE Streaming & 3 Aşamalı BİLGE Pipeline Takibi
- **Girdi (Input):** POST /api/chat/stream -> 'Bilge-embedding-1B modeli nedir?'
- **Beklenen Çıktı:** Sırasıyla embedding -> retrieval -> generation olayları, token akışı ve latency_ms
- **Gerçek Çıktı:** Aşamalar: embedding -> retrieval -> generation | Token paketi: 35 | Süreler: {'embedding_ms': 1.06, 'retrieval_ms': 2.18, 'generation_ms': 7.29}
- **Süre:** `13.41 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T11 — Canlı Web / Wikipedia Araması Fallback (web rotası)
- **Girdi (Input):** Havuz dışı sorgu: 'Göbeklitepe arkeolojik alanı nerededir?' (use_web=True)
- **Beklenen Çıktı:** Havuzda eşleşme olmadığında 'web' rotasına geçip canlı kaynak getirme
- **Gerçek Çıktı:** Rota: web | Kaynak: Canlı Web / Wikipedia Araması (3 sonuç: ['Web: Göbeklitepe - ktb.gov.tr', 'Web: GÖBEKLİTEPE - Kültür Portalı'])
- **Süre:** `1660.04 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Wikipedia/Web canlı erişimi doğrulandı

### T12 — Performans ve Gecikme Benchmark — 10 Ardışık Sorgu
- **Girdi (Input):** 10 farklı RAG, kod, sohbet ve araç sorgusu
- **Beklenen Çıktı:** Ortalama yanıt süresi < 500 ms ve %100 HTTP 200 başarısı
- **Gerçek Çıktı:** Ortalama: 214.34 ms | Min: 15.10 ms | P95: 327.75 ms | Maks: 504.44 ms
- **Süre:** `2143.39 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T13 — 4 Rotalı Akıllı Router — Gündelik Sohbet & Tanıtım Koruması
- **Girdi (Input):** 'naber', 'selam', 'merhaba', 'sen kimsin', 'kendini tanıt', 'neler yapabilirsin', 'nasılsın', 'günün nasıl geçti' (use_web=True)
- **Beklenen Çıktı:** Tümünde intent='chat', sources=[] ve sıfır Web/Bing sızıntısı
- **Gerçek Çıktı:** 'naber'->chat(src=0) | 'selam'->chat(src=0) | 'merhaba'->chat(src=0) | 'sen kimsin'->chat(src=0) | 'kendini tanıt'->chat(src=0) | 'neler yapabilirsin'->chat(src=0) | 'nasılsın'->chat(src=0) | 'günün nasıl geçti'->chat(src=0)
- **Süre:** `1297.86 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T14 — PyMuPDF (fitz) Toplu PDF/DOCX/TXT Tarama & İndeksleme Hız Testi
- **Girdi (Input):** 9 sayfalık PDF + 24 paragraflık DOCX + 60 satırlık TXT toplu yükleme ve sorgulama
- **Beklenen Çıktı:** < 2500 ms içinde PyMuPDF okuma + toplu indeksleme ve 9. sayfa bulgusunu getirme
- **Gerçek Çıktı:** Motor=pymupdf | +15 parça | Okuma=12.32ms | İndeks=332.29ms | Toplam=413.2ms
- **Süre:** `413.24 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T15 — Sohbet İçi '+' PDF Eklentisi (ms Raporu) & Kodlama Rotası (code)
- **Girdi (Input):** hiz_ozeti.pdf -> /api/attachments/prepare + Python & HTML kodlama sorguları
- **Beklenen Çıktı:** Okuma/indeksleme ms raporu + RAG kaynağı + Python/HTML 'code' blokları
- **Gerçek Çıktı:** PDF: read=1.02ms, idx=318.72ms | RAG=rag | Python=code | HTML=code
- **Süre:** `1676.78 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

## Karşılaşılan Teknik Bulgular ve Çözümler

1. **%100 BİLGE & Pre-Load Mimarisi:** Görsel (Vision/Pillow) bileşenleri tamamen kaldırılarak sunucu açılışında hem `BILGEM-AI/Bilge-embedding-1B` (FP16) hem `OrkhonAI/Tigin-9B-Instruct` (4-bit NF4) belleğe ön yüklenir; Colab tarafında `/tmp/uvicorn.log` canlı izlenip modeller hazır olmadan Cloudflare tüneli açılmaz.
2. **Ultra Hızlı Belge Tarama:** C++ tabanlı `PyMuPDF` (`fitz`) ile çok sayfalı PDF + DOCX + TXT belgeleri milisaniyeler içinde okunup `batch_size=64` ile toplu vektörleştirilir.
3. **4 Rotalı Router & Güvenlik:** Yalnızca `chat`, `rag`, `code`, `web` rotaları kullanılır; gündelik sohbet asla Web/Bing'e düşmez, görsel dosyaları HTTP 400 ile reddedilir ve AST beyaz listesi kod enjeksiyonlarını engeller.
