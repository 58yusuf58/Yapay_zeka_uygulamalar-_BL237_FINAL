# BİLGEM AI v4.0 Pro (%100 BİLGE) — Otomatik Test ve Değerlendirme Raporu

- **Rapor Tarihi:** 26.12.2026 16:32:00 (TR / UTC+3)
- **Çalışma Ortamı:** Windows-10-10.0.26300-SP0 · Python 3.11.9
- **Test Modu:** `BILGE_MODE=local_light` (FastAPI `TestClient` üzerinden uçtan uca)
- **Özet Sonuç:** **21/21 BAŞARILI** (`0` başarısız)

> Bu rapor [`tests/run_and_report.py`](../tests/run_and_report.py) betiği tarafından gerçek API çağrılarıyla otomatik olarak üretilmiştir.

## Test Senaryoları Özet Tablosu

| ID | Senaryo | Süre (ms) | Durum | Not |
| :--- | :--- | :---: | :---: | :--- |
| `T01` | Sağlık (Pre-Load & PyMuPDF), v4.0 Pro UI & Gizlilik Kontrolü | 44.83 | **BAŞARILI** | Sorun yok |
| `T02` | Normal Türkçe Belge Sorgusu (RAG) | 323.29 | **BAŞARILI** | Sorun yok |
| `T03` | Karmaşık Türkçe Bağlam & Özel Metin İndeksleme | 233.49 | **BAŞARILI** | Sorun yok |
| `T04` | Uzun Metin Parçalama (4900+ krk) & Derin Arama | 396.56 | **BAŞARILI** | Sorun yok |
| `T05` | Çoklu Belge Yükleme (PDF, DOCX, TXT, MD, CSV) | 330.27 | **BAŞARILI** | Sorun yok |
| `T06` | Görsel (.png/.jpg) & Desteklenmeyen/Boş Dosya Reddi | 5.16 | **BAŞARILI** | Sorun yok |
| `T07` | Boş, Aşırı Uzun Girdi ve Geçersiz Mod Doğrulaması | 10.45 | **BAŞARILI** | Sorun yok |
| `T08` | Güvenli AST Matematik & Kod Enjeksiyonu Koruması | 47.61 | **BAŞARILI** | Sorun yok |
| `T09` | Türkiye Yerel Tarih ve Saat (UTC+3) | 47.91 | **BAŞARILI** | Sorun yok |
| `T10` | SSE Streaming & 3 Aşamalı BİLGE Pipeline Takibi | 15.83 | **BAŞARILI** | Sorun yok |
| `T11` | Canlı Web / Wikipedia Araması Sentezi (web rotası) | 1546.19 | **BAŞARILI** | Wikipedia/Web canlı erişimi doğrulandı |
| `T12` | Performans ve Gecikme Benchmark — 10 Ardışık Sorgu | 2091.18 | **BAŞARILI** | Sorun yok |
| `T13` | 4 Rotalı Akıllı Router — Gündelik Sohbet & Tanıtım Koruması | 1590.87 | **BAŞARILI** | Sorun yok |
| `T14` | PyMuPDF (fitz) Toplu PDF/DOCX/TXT Tarama & İndeksleme Hız Testi | 432.71 | **BAŞARILI** | Sorun yok |
| `T15` | Sohbet İçi '+' PDF Eklentisi (ms Raporu) & Kodlama Rotası (code) | 1695.95 | **BAŞARILI** | Sorun yok |
| `T16` | Oyun & Genel Bilgi ('LoL oyununu biliyor musun?') — Web Sentezi & Sıfır RAG Reddi | 1111.95 | **BAŞARILI** | Sorun yok |
| `T17` | Özgür Gündelik Sohbet & Genel Kültür (Katı RAG Kilidi Kaldırıldı) | 702.96 | **BAŞARILI** | Sorun yok |
| `T18` | Çok Turlu Kayan Pencere Hafızası (Sliding Window Memory · 8 Mesaj) | 1281.08 | **BAŞARILI** | Sorun yok |
| `T19` | 4 Tek Tıkla Asistan Modu (Genel, Analist, Kodlama, Özetleyici) | 788.68 | **BAŞARILI** | Sorun yok |
| `T20` | Web Zaman Aşımı Dayanıklılığı & Router Kesin Ayrımı | 204.21 | **BAŞARILI** | Sorun yok |
| `T21` | Qwen2.5 Stop Token Listesi, StoppingCriteria & Meta-Yorum Koruması | 0.49 | **BAŞARILI** | Sorun yok |

## Detaylı Girdi / Beklenen Çıktı / Gerçek Çıktı Kayıtları

### T01 — Sağlık (Pre-Load & PyMuPDF), v4.0 Pro UI & Gizlilik Kontrolü
- **Girdi (Input):** GET /api/health, GET / ve GET /static/app.js
- **Beklenen Çıktı:** version=4.0.0, models_ready=True, pymupdf, Multi-Chat/Mod/Accordion/Aksiyon UI, sıfır sızıntı
- **Gerçek Çıktı:** HTTP 200/200, ver=4.0.0, pdf=pymupdf, llm=Qwen/Qwen2.5-7B-Instruct
- **Süre:** `44.83 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T02 — Normal Türkçe Belge Sorgusu (RAG)
- **Girdi (Input):** 1-5 yıl çalışan işçinin yıllık ücretli izin süresi kaç gündür?
- **Beklenen Çıktı:** intent='rag', İş Hukuku Özeti kaynağından '14 gün' bilgisini getirme
- **Gerçek Çıktı:** Kaynak: İş Hukuku Özeti (skor=0.43) | Yanıt: **Bilgi Havuzu (BİLGE-1B Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ile en alakalı bilgi...
- **Süre:** `323.29 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T03 — Karmaşık Türkçe Bağlam & Özel Metin İndeksleme
- **Girdi (Input):** Özel PQC metni ekleme + çok yan tümceli teknik soru
- **Beklenen Çıktı:** PQC Güvenlik Notu kaynağından ML-KEM / ML-DSA bilgisini döndürme
- **Gerçek Çıktı:** Kaynak sayısı: 1 | Yanıt: **Bilgi Havuzu (BİLGE-1B Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ile en alakalı bilgi...
- **Süre:** `233.49 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T04 — Uzun Metin Parçalama (4900+ krk) & Derin Arama
- **Girdi (Input):** 4990 karakterlik belge + metin sonundaki kural sorgusu
- **Beklenen Çıktı:** En az 4 parçaya bölünme ve '.env' bilgisini doğru geri getirme
- **Gerçek Çıktı:** Oluşan parça: 10 | Yanıt: **Bilgi Havuzu (BİLGE-1B Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ile en alakalı bilgi...
- **Süre:** `396.56 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T05 — Çoklu Belge Yükleme (PDF, DOCX, TXT, MD, CSV)
- **Girdi (Input):** 5 farklı belge formatı yükleme + DOCX içeriğinden sorgu
- **Beklenen Çıktı:** 5/5 dosya PyMuPDF+Bilge-1B ile indekslenmeli, 'kloroplast' bulunmalı
- **Gerçek Çıktı:** İşlenen: 5 belge (+5 parça, 165.65 ms) | Yanıt: **Bilgi Havuzu (BİLGE-1B Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ...
- **Süre:** `330.27 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T06 — Görsel (.png/.jpg) & Desteklenmeyen/Boş Dosya Reddi
- **Girdi (Input):** resim.png, foto.jpg, zararli.xyz ve 0 baytlık bos.txt yükleme
- **Beklenen Çıktı:** Tüm görsel/geçersiz dosyalar HTTP 400 ile reddedilmeli (Vision kapalı)
- **Gerçek Çıktı:** upload=400, attach_jpg=400 | Desteklenmeyen dosya türü '.jpg'. Yalnızca metin/belge formatları desteklenir: .csv, .docx, .md, ...
- **Süre:** `5.16 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T07 — Boş, Aşırı Uzun Girdi ve Geçersiz Mod Doğrulaması
- **Girdi (Input):** '' , '   ', 4500 krk metin ve mode='gecersiz'
- **Beklenen Çıktı:** Tümünde HTTP 422 doğrulama yanıtı
- **Gerçek Çıktı:** HTTP kodları: boş=422, boşluk=422, 4500krk=422, mod=422
- **Süre:** `10.45 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T08 — Güvenli AST Matematik & Kod Enjeksiyonu Koruması
- **Girdi (Input):** 15 çarpı 24 artı 40 | (3,5+1,5)*2 | __import__('os') | 9**999999
- **Beklenen Çıktı:** 400.0, 10.0 hesaplanmalı; zararlı/DoS ifadeleri None dönmeli
- **Gerçek Çıktı:** Sonuçlar: v1=400.0, v2=10.0, injection=None, pow_dos=None
- **Süre:** `47.61 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T09 — Türkiye Yerel Tarih ve Saat (UTC+3)
- **Girdi (Input):** 'Şu an Türkiye saati kaç?' ve 'Bugünün tarihi nedir?'
- **Beklenen Çıktı:** Geçerli HH:MM:SS ve DD.MM.YYYY Türkiye zamanı
- **Gerçek Çıktı:** Saat: Güncel Türkiye saati (UTC+3): **16:31:48** | Tarih: Bugünün Türkiye tarihi: **26.12.2026**
- **Süre:** `47.91 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T10 — SSE Streaming & 3 Aşamalı BİLGE Pipeline Takibi
- **Girdi (Input):** POST /api/chat/stream (mode='analist') -> 'Bilge-embedding-1B modeli nedir?'
- **Beklenen Çıktı:** Sırasıyla embedding -> retrieval -> generation olayları, mod ve latency_ms
- **Gerçek Çıktı:** Aşamalar: embedding -> retrieval -> generation | Mod: analist | Token paketi: 33
- **Süre:** `15.83 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T11 — Canlı Web / Wikipedia Araması Sentezi (web rotası)
- **Girdi (Input):** Havuz dışı sorgu: 'Göbeklitepe arkeolojik alanı nerededir?' (use_web=True)
- **Beklenen Çıktı:** Havuzda eşleşme olmadığında 'web' rotasında doğal Türkçe özet sentezleme
- **Gerçek Çıktı:** Rota: web | Kaynak: Canlı Web / Wikipedia Sentezi (4 sonuç: ['Web: Göbeklitepe - ktb.gov.tr', 'Web: GÖBEKLİTEPE - Kültür Portalı'])
- **Süre:** `1546.19 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Wikipedia/Web canlı erişimi doğrulandı

### T12 — Performans ve Gecikme Benchmark — 10 Ardışık Sorgu
- **Girdi (Input):** 10 farklı RAG, kod, sohbet ve araç sorgusu
- **Beklenen Çıktı:** Ortalama yanıt süresi < 500 ms ve %100 HTTP 200 başarısı
- **Gerçek Çıktı:** Ortalama: 209.12 ms | Min: 15.92 ms | P95: 313.84 ms | Maks: 487.06 ms
- **Süre:** `2091.18 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T13 — 4 Rotalı Akıllı Router — Gündelik Sohbet & Tanıtım Koruması
- **Girdi (Input):** 'naber', 'selam', 'merhaba', 'sen kimsin', 'kendini tanıt', 'neler yapabilirsin', 'nasılsın', 'günün nasıl geçti' (use_web=True)
- **Beklenen Çıktı:** Tümünde intent='chat', sources=[] ve sıfır Web/Bing sızıntısı
- **Gerçek Çıktı:** 'naber'->chat(src=0) | 'selam'->chat(src=0) | 'merhaba'->chat(src=0) | 'sen kimsin'->chat(src=0) | 'kendini tanıt'->chat(src=0) | 'neler yapabilirsin'->chat(src=0) | 'nasılsın'->chat(src=0) | 'günün nasıl geçti'->chat(src=0)
- **Süre:** `1590.87 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T14 — PyMuPDF (fitz) Toplu PDF/DOCX/TXT Tarama & İndeksleme Hız Testi
- **Girdi (Input):** 9 sayfalık PDF + 24 paragraflık DOCX + 60 satırlık TXT toplu yükleme ve sorgulama
- **Beklenen Çıktı:** < 2500 ms içinde PyMuPDF okuma + toplu indeksleme ve 9. sayfa bulgusunu getirme
- **Gerçek Çıktı:** Motor=pymupdf | +15 parça | Okuma=11.63ms | İndeks=346.62ms | Toplam=432.7ms
- **Süre:** `432.71 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T15 — Sohbet İçi '+' PDF Eklentisi (ms Raporu) & Kodlama Rotası (code)
- **Girdi (Input):** hiz_ozeti.pdf -> /api/attachments/prepare + Python & HTML kodlama sorguları
- **Beklenen Çıktı:** Okuma/indeksleme ms raporu + RAG kaynağı + Python/HTML 'code' blokları
- **Gerçek Çıktı:** PDF: read=1.09ms, idx=313.48ms | RAG=rag | Python=code | HTML=code
- **Süre:** `1695.95 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T16 — Oyun & Genel Bilgi ('LoL oyununu biliyor musun?') — Web Sentezi & Sıfır RAG Reddi
- **Girdi (Input):** 'LoL oyununu biliyor musun?' (use_web=True ve use_web=False)
- **Beklenen Çıktı:** Web açıkken doğal web sentezi, kapalıyken doğrudan chat; asla 'veritabanı yok' reddi yok
- **Gerçek Çıktı:** web_on=web(src=4) | web_off=chat | Yanıt: Evet, **League of Legends (LoL)** Riot Games tarafından geliştirilen dünyanın en popüler 5'e...
- **Süre:** `1111.95 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T17 — Özgür Gündelik Sohbet & Genel Kültür (Katı RAG Kilidi Kaldırıldı)
- **Girdi (Input):** 'naber, bugün ne yapalım?', 'film öner', 'satranç açılışları neler?'
- **Beklenen Çıktı:** Tümünde intent='chat', sources=[], 'veritabanı yok' reddi olmadan akıcı Türkçe yanıt
- **Gerçek Çıktı:** 'naber, bugün ne yapalım?'->chat(len=370) | 'film öner'->chat(len=447) | 'satranç açılışları neler?'->chat(len=458)
- **Süre:** `702.96 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T18 — Çok Turlu Kayan Pencere Hafızası (Sliding Window Memory · 8 Mesaj)
- **Girdi (Input):** Kod yaz -> 'az önce yazdığın kodu güncelle' -> 'bunu biraz daha kısa anlat' + 14 mesajlık geçmiş
- **Beklenen Çıktı:** Önceki kodu/bağlamı hatırlama, kısaltma ve pencereyi son 8 mesajla sınırlama
- **Gerçek Çıktı:** t2_hist=2(asal_mi=True) | t3_hist=4 | cap=8(Yusuf=True)
- **Süre:** `1281.08 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T19 — 4 Tek Tıkla Asistan Modu (Genel, Analist, Kodlama, Özetleyici)
- **Girdi (Input):** GET /api/modes + ozetleyici, kodlama ve analist mod çağrıları
- **Beklenen Çıktı:** Her modda özel system prompt/temperature, Özetleyici'de madde listesi, Kodlama'da kod, Analist'te kaynaklı analiz
- **Gerçek Çıktı:** Modlar=['analist', 'genel', 'kodlama', 'ozetleyici'] | Özetleyici=madde | Kodlama=code | Analist=rag
- **Süre:** `788.68 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T20 — Web Zaman Aşımı Dayanıklılığı & Router Kesin Ayrımı
- **Girdi (Input):** Simüle edilmiş web zaman aşımında 'LoL oyununu biliyor musun?' (use_web=True)
- **Beklenen Çıktı:** Hata vermeden HTTP 200 ile modelin kendi genel bilgisinden doğal Türkçe yanıt
- **Gerçek Çıktı:** HTTP 200 | Rota=chat | Yanıt: Evet, **League of Legends (LoL)** oyununu biliyorum! Riot Games tarafından geliştirilen, 5'e 5 ta...
- **Süre:** `204.21 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T21 — Qwen2.5 Stop Token Listesi, StoppingCriteria & Meta-Yorum Koruması
- **Girdi (Input):** Qwen2.5-7B-Instruct ChatML stop token ID'leri, StoppingCriteria, StreamStopFilter & token limitleri
- **Beklenen Çıktı:** chat=300 / rag&code=768, rep=1.08, T=0.5, top_p=0.9, meta-yorum anında kesilmeli
- **Gerçek Çıktı:** stop_ids=[2, 151645, 128009, 107] | chat=300, rag=768 | cut=True | clean='Selam! İyiyim, teşekkürler.'
- **Süre:** `0.49 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

## Karşılaşılan Teknik Bulgular ve Çözümler (v4.0 Pro)

1. **Özgür Sohbet & Akıllı Web Sentezi:** Katı 'veritabanı yok / bulunamadı' kilidi `chat` ve `web` rotalarından tamamen kaldırıldı; DuckDuckGo + Türkçe Wikipedia özetleri doğal sohbet yanıtına sentezlenir ve zaman aşımında model kendi bilgisiyle hatasız devam eder.
2. **Çok Turlu Kayan Pencere Hafızası (Sliding Window Memory):** Oturum başına son 8 mesaj bağlam olarak korunur; 'az önce yazdığın kodu güncelle' ve 'bunu biraz daha kısa anlat' gibi takip komutları önceki mesajları hatırlayarak işlenir.
3. **4 Tek Tıkla Asistan Modu & Profesyonel UI:** Genel, Analist, Kodlama ve Özetleyici modları optimize system prompt + temperature ile çalışır; çoklu sohbet geçmişi (`LocalStorage`), açılır-kapanır kaynak çekmecesi, mesaj aksiyonları ve akıllı scroll kilidi doğrulandı.
4. **BİLGE-1B + Qwen2.5-7B-Instruct & Güvenlik:** Görsel (Vision) kodu içermez; `Bilge-embedding-1B` (FP16) + `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4, ChatML) ve PyMuPDF (`fitz`) mimarisi korunurken tüm gizlilik, dosya uzantısı ve AST enjeksiyon testleri %100 başarıyla geçildi.
