# BİLGEM AI v3.1 — Otomatik Test ve Değerlendirme Raporu

- **Rapor Tarihi:** 26.12.2026 14:52:17 (TR / UTC+3)
- **Çalışma Ortamı:** Windows-10-10.0.26300-SP0 · Python 3.11.9
- **Test Modu:** `BILGE_MODE=local_light` (FastAPI `TestClient` üzerinden uçtan uca)
- **Özet Sonuç:** **16/16 BAŞARILI** (`0` başarısız)

> Bu rapor [`tests/run_and_report.py`](../tests/run_and_report.py) betiği tarafından gerçek API çağrılarıyla otomatik olarak üretilmiştir.

## Test Senaryoları Özet Tablosu

| ID | Senaryo | Süre (ms) | Durum | Not |
| :--- | :--- | :---: | :---: | :--- |
| `T01` | Sağlık, Frontend Servisi & Gizlilik Kontrolü | 33.19 | **BAŞARILI** | Sorun yok |
| `T02` | Normal Türkçe Belge Sorgusu (RAG) | 345.49 | **BAŞARILI** | Sorun yok |
| `T03` | Karmaşık Türkçe Bağlam & Özel Metin İndeksleme | 282.42 | **BAŞARILI** | Sorun yok |
| `T04` | Uzun Metin Parçalama (4000+ krk) & Derin Arama | 408.8 | **BAŞARILI** | Sorun yok |
| `T05` | Çoklu Belge Yükleme (TXT, MD, CSV, PDF, DOCX) | 312.4 | **BAŞARILI** | Sorun yok |
| `T06` | Desteklenmeyen ve Boş Dosya Yükleme Koruması | 2.1 | **BAŞARILI** | Sorun yok |
| `T07` | Boş, Yalnızca Boşluk ve Aşırı Uzun Girdi Yönetimi | 4.34 | **BAŞARILI** | Sorun yok |
| `T08` | Güvenli AST Matematik & Kod Enjeksiyonu Koruması | 54.92 | **BAŞARILI** | Sorun yok |
| `T09` | Türkiye Yerel Tarih ve Saat (UTC+3) | 46.78 | **BAŞARILI** | Sorun yok |
| `T10` | SSE Streaming & 3 Aşamalı BİLGE Pipeline Takibi | 10.73 | **BAŞARILI** | Sorun yok |
| `T11` | Canlı Web / Wikipedia Araması Fallback | 1408.05 | **BAŞARILI** | Wikipedia/Web canlı erişimi doğrulandı |
| `T12` | Performans ve Gecikme (Latency) Benchmark — 10 Ardışık Sorgu | 2100.72 | **BAŞARILI** | Sorun yok |
| `T13` | Akıllı Router — Gündelik Sohbet & Tanıtım (Web/RAG/Bing Kapalı Testi) | 1394.4 | **BAŞARILI** | Sorun yok |
| `T14` | Görsel Yükleme (PNG) & Multimodal Vision Analizi | 314.12 | **BAŞARILI** | Sorun yok |
| `T15` | Sohbet İçi '+' PDF Eklentisi (Otomatik İndeks + Bağlam) | 517.53 | **BAŞARILI** | Sorun yok |
| `T16` | Kodlama Niyeti (code) — Python & Önizlenebilir HTML/CSS Çıktısı | 770.84 | **BAŞARILI** | Sorun yok |

## Detaylı Girdi / Beklenen Çıktı / Gerçek Çıktı Kayıtları

### T01 — Sağlık, Frontend Servisi & Gizlilik Kontrolü
- **Girdi (Input):** GET /api/health ve GET /
- **Beklenen Çıktı:** HTTP 200, status='ok', ham token/anahtar sızıntısı olmaması
- **Gerçek Çıktı:** HTTP 200/200, mode=local_light, chunks=6, secret_leak=False
- **Süre:** `33.19 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T02 — Normal Türkçe Belge Sorgusu (RAG)
- **Girdi (Input):** 1-5 yıl çalışan işçinin yıllık ücretli izin süresi kaç gündür?
- **Beklenen Çıktı:** İş Hukuku Özeti kaynağından '14 gün' bilgisini getirme
- **Gerçek Çıktı:** Kaynak: İş Hukuku Özeti (skor=0.43) | Yanıt: **Bilgi Havuzu (BİLGE Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ile en alakalı bilgi bulundu: > 4...
- **Süre:** `345.49 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T03 — Karmaşık Türkçe Bağlam & Özel Metin İndeksleme
- **Girdi (Input):** Özel PQC metni ekleme + çok yan tümceli teknik soru
- **Beklenen Çıktı:** PQC Güvenlik Notu kaynağından ML-KEM / ML-DSA bilgisini döndürme
- **Gerçek Çıktı:** Kaynak sayısı: 1 | Yanıt: **Bilgi Havuzu (BİLGE Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ile en alakalı bilgi bulundu: > P...
- **Süre:** `282.42 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T04 — Uzun Metin Parçalama (4000+ krk) & Derin Arama
- **Girdi (Input):** 4990 karakterlik belge + metin sonundaki kural sorgusu
- **Beklenen Çıktı:** En az 4 parçaya bölünme ve '.env' bilgisini doğru geri getirme
- **Gerçek Çıktı:** Oluşan parça: 10 | Yanıt: **Bilgi Havuzu (BİLGE Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ile en alakalı bilgi bulundu: > r...
- **Süre:** `408.8 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T05 — Çoklu Belge Yükleme (TXT, MD, CSV, PDF, DOCX)
- **Girdi (Input):** 5 farklı formatta gerçek belge yükleme + DOCX içeriğinden sorgu
- **Beklenen Çıktı:** 5/5 dosya indekslenmeli, sorgu 'kloroplast' yanıtını bulmalı
- **Gerçek Çıktı:** İşlenen: 5 dosya (+5 parça) | Yanıt: **Bilgi Havuzu (BİLGE Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ile en alakal...
- **Süre:** `312.4 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T06 — Desteklenmeyen ve Boş Dosya Yükleme Koruması
- **Girdi (Input):** zararli.xyz + 0 baytlık bos.txt yükleme
- **Beklenen Çıktı:** Sunucu çökmeden HTTP 400 ve anlaşılır Türkçe hata mesajı
- **Gerçek Çıktı:** HTTP 400: zararli.xyz: Desteklenmeyen dosya türü '.xyz'. İzin verilenler: .csv, .docx, .md, .pdf, .txt \| bos.txt: Yüklenen dos...
- **Süre:** `2.1 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T07 — Boş, Yalnızca Boşluk ve Aşırı Uzun Girdi Yönetimi
- **Girdi (Input):** '' , '   ' ve 4500 karakterlik metin
- **Beklenen Çıktı:** Tümünde HTTP 422 doğrulama yanıtı
- **Gerçek Çıktı:** HTTP kodları: boş=422, boşluk=422, 4500krk=422
- **Süre:** `4.34 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T08 — Güvenli AST Matematik & Kod Enjeksiyonu Koruması
- **Girdi (Input):** 15 çarpı 24 artı 40 | (3,5+1,5)*2 | __import__('os') | 9**999999
- **Beklenen Çıktı:** 400.0, 10.0 hesaplanmalı; zararlı/DoS ifadeleri None dönmeli
- **Gerçek Çıktı:** Sonuçlar: v1=400.0, v2=10.0, injection=None, pow_dos=None
- **Süre:** `54.92 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T09 — Türkiye Yerel Tarih ve Saat (UTC+3)
- **Girdi (Input):** 'Şu an Türkiye saati kaç?' ve 'Bugünün tarihi nedir?'
- **Beklenen Çıktı:** Geçerli HH:MM:SS ve DD.MM.YYYY Türkiye zamanı
- **Gerçek Çıktı:** Saat: Güncel Türkiye saati (UTC+3): **14:52:11** | Tarih: Bugünün Türkiye tarihi: **26.12.2026**
- **Süre:** `46.78 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T10 — SSE Streaming & 3 Aşamalı BİLGE Pipeline Takibi
- **Girdi (Input):** POST /api/chat/stream -> 'Bilge-embedding-1B modeli nedir?'
- **Beklenen Çıktı:** Sırasıyla embedding -> retrieval -> generation olayları, token akışı ve latency_ms
- **Gerçek Çıktı:** Aşamalar: embedding -> retrieval -> generation | Token paketi: 35 | Süreler: {'embedding_ms': 0.71, 'retrieval_ms': 1.84, 'generation_ms': 5.92}
- **Süre:** `10.73 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T11 — Canlı Web / Wikipedia Araması Fallback
- **Girdi (Input):** Havuz dışı sorgu: 'Göbeklitepe arkeolojik alanı nerededir?' (use_web=True)
- **Beklenen Çıktı:** Havuzda eşleşme olmadığında Wikipedia/Web aramasından kaynak getirme
- **Gerçek Çıktı:** Kaynak: Canlı Web / Wikipedia Araması (3 sonuç: ['Web: Göbeklitepe - ktb.gov.tr', 'Web: GÖBEKLİTEPE - Kültür Portalı']) | Yanıt: **Canlı Web / Wikipedia Araması** üzerinden BİLGE hibrit anlamsal arama ile en ala...
- **Süre:** `1408.05 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Wikipedia/Web canlı erişimi doğrulandı

### T12 — Performans ve Gecikme (Latency) Benchmark — 10 Ardışık Sorgu
- **Girdi (Input):** 10 farklı RAG, kod, tarih/saat ve matematik sorgusu
- **Beklenen Çıktı:** Ortalama yanıt süresi < 500 ms ve %100 HTTP 200 başarısı
- **Gerçek Çıktı:** Ortalama: 210.07 ms | Min: 15.29 ms | P95: 326.79 ms | Maks: 495.88 ms
- **Süre:** `2100.72 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T13 — Akıllı Router — Gündelik Sohbet & Tanıtım (Web/RAG/Bing Kapalı Testi)
- **Girdi (Input):** 'naber', 'selam', 'merhaba', 'sen kimsin', 'kendini tanıt', 'neler yapabilirsin', 'nasılsın', 'günün nasıl geçti' (use_web=True)
- **Beklenen Çıktı:** Tümünde intent='chat', sources=[] ve sıfır Web/Bing sızıntısı
- **Gerçek Çıktı:** 'naber'->chat(src=0) | 'selam'->chat(src=0) | 'merhaba'->chat(src=0) | 'sen kimsin'->chat(src=0) | 'kendini tanıt'->chat(src=0) | 'neler yapabilirsin'->chat(src=0) | 'nasılsın'->chat(src=0) | 'günün nasıl geçti'->chat(src=0)
- **Süre:** `1394.4 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T14 — Görsel Yükleme (PNG) & Multimodal Vision Analizi
- **Girdi (Input):** 320x200 PNG (/api/attachments/prepare) + 'Bu görselde neler var?'
- **Beklenen Çıktı:** intent='vision', web/RAG kapalı, boyut ve Qwen2.5-VL analiz çıktısı
- **Gerçek Çıktı:** intent=vision, src=0 | Yanıt: ### Görsel İnceleme Özeti (`ornek_sahne.png`) - **Sorgunuz:** Bu görselde neler var? - **Çözünürlük ve Yönelim:*...
- **Süre:** `314.12 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T15 — Sohbet İçi '+' PDF Eklentisi (Otomatik İndeks + Bağlam)
- **Girdi (Input):** proje_ozeti.pdf -> /api/attachments/prepare + bağlı RAG sorusu
- **Beklenen Çıktı:** Bilge-1B'ye otomatik indekslenmeli ve '4-bit NF4' bilgisini kaynaklı döndürmeli
- **Gerçek Çıktı:** chunks_added=1 | intent=rag | Yanıt: **Bilgi Havuzu (BİLGE Hibrit RAG)** üzerinden BİLGE hibrit anlamsal arama ile en alakalı bilgi bu...
- **Süre:** `517.53 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

### T16 — Kodlama Niyeti (code) — Python & Önizlenebilir HTML/CSS Çıktısı
- **Girdi (Input):** Python Bilge-1B kodu + Cam efektli HTML/CSS kart kodu (use_web=True)
- **Beklenen Çıktı:** Her ikisinde intent='code', sources=[], dil etiketli kod blokları
- **Gerçek Çıktı:** Python: intent=code (```python=True) | HTML: intent=code (```html=True)
- **Süre:** `770.84 ms`
- **Durum:** `BAŞARILI`
- **Karşılaşılan Sorun / Not:** Sorun yok

## Karşılaşılan Teknik Bulgular ve Çözümler

1. **Windows `tzdata` bağımlılığı:** `ZoneInfo('Europe/Istanbul')` çağrısının `tzdata` bulunmayan Windows kurulumlarında hata vermemesi için `timezone(timedelta(hours=3))` yedeği eklendi.
2. **AST Matematik Güvenliği:** Kullanıcı girdisinde `__import__`, `eval` veya `9 ** 999999` gibi zararlı/DoS ifadeleri test edilerek AST beyaz listesiyle kesin olarak engellendi.
3. **Düşük VRAM & Colab Esnekliği:** 4 GB VRAM'li dizüstü GPU'larda OOM yaşanmaması için `BILGE_MODE=auto` otomatik olarak yerel hibrit motoru seçerken, Colab T4 (15 GB VRAM) ortamında `BILGEM-AI/Bilge-embedding-1B` (FP16) + 4-bit NF4 `Qwen/Qwen2.5-VL-7B-Instruct` (`max_pixels=512*28*28`) toplam ~8.5–9 GB VRAM ile otomatik devreye girer.
