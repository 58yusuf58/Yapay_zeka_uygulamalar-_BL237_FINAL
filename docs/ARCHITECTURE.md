# Sistem Mimarisi (`ARCHITECTURE.md`)

## 1. Genel Veri Akışı

BİLGEM AI, kullanıcı isteklerini tek bir monolitik model yerine görev odaklı uzman bileşenler arasında dağıtan katmanlı bir mimari kullanır.

```mermaid
flowchart TB
    U["Web Arayüzü (SPA · 7 Mod · 4 Tema · TTS/STT)"]
    CF["Cloudflare Quick Tunnel (trycloudflare.com)"]
    API["FastAPI + Uvicorn Async Delta SSE<br/>/api/chat · /api/upload · /api/stop · /api/vram/clear · /api/health"]

    subgraph BILGE["BILGEM-AI/Bilge-embedding-1B — 5 Karar Katmanı"]
        B1["1. 9 Sınıflı Niyet Yönlendirici"]
        B2["2. Hibrit RAG Motoru (%65 Semantik + %35 BM25)"]
        B3["3. Çift Katmanlı Hafıza (10 Mesaj + CPU Arşiv)"]
        B4["4. Web Benzerlik Kapısı (Eşik: 0.45)"]
        B5["5. BİLGE-Ground Check (İddia Doğrulama)"]
    end

    subgraph EXPERTS["Donanım Duyarlı Uzman Katmanı (T4 / L4 / A100 / CPU)"]
        TR["Türkçe Sohbet Uzmanı<br/>Trendyol-LLM-8B-T1"]
        DEEP["Derin Analiz & Kodlama<br/>Qwen3-32B / 14B (SDPA · GPU CJK Mask)"]
        VIS["Çoklu-Ortam<br/>Qwen2-VL-7B (OCR) · SDXL"]
        TOOLS["Deterministik Araçlar<br/>AST+SymPy · Europe/Istanbul Saat"]
    end

    U --> CF --> API --> B1
    B1 --> B2 & B3 & B4
    B1 --> TR & DEEP & VIS & TOOLS
    B2 & B3 & B4 --> DEEP
    DEEP --> B5
    TR & B5 & VIS & TOOLS --> API
```

## 2. Modüler Paket Yapısı (`bilgem_core/`)

| Modül | Sorumluluk |
| :--- | :--- |
| `bilgem_core/__init__.py` | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` ayarı ve genel paket dışa aktarımları. |
| `bilgem_core/schemas.py` | Pydantic v2 tabanlı veri sözleşmeleri (`HardwareInfo`, `HardwareProfile`, `RouteDecision`, `ChunkRecord`, `SearchResult`, `GroundCheckReport`, `RAGSettings`, `TelemetryEvent`). |
| `bilgem_core/hardware.py` | Çalışma anı GPU/VRAM ölçümü (`HardwareManager`) ve `threading.RLock` korumalı, OOM kurtarmalı model yaşam döngüsü yöneticisi (`ModelManager`). |
| `bilgem_core/router.py` | `Bilge-embedding-1B` kosinüs benzerliği tabanlı 9 sınıflı niyet yönlendirici (`BilgeIntentRouter`), kişisel/tuzak soru istisnası ve sınıflandırma metrik değerlendiricisi. |
| `bilgem_core/rag.py` | Magic-byte dosya doğrulamalı `DocumentProcessor` (PDF, DOCX, TXT, MD, CSV), Türkçe ek-duyarlı `BM25Index`, prompt-injection tespiti ve CPU vektör tabanlı `HybridRAGPipeline`. |
| `bilgem_core/ground_check.py` | Yanıt içindeki iddiaları kaynak pasajlarla anlamsal (%55) ve sözcüksel (%45) örtüşme ile sayısal tutarsızlık cezası (`0.35`) üzerinden değerlendiren `BilgeGroundChecker`. |
| `bilgem_core/tools.py` | `eval()` kullanmayan AST+SymPy `MathEngine`, `Europe/Istanbul` saat dilimli `DateTimeTool` ve paralel, zaman aşımı korumalı `WebResearchTool`. |
| `bilgem_core/modes.py` | 7 çalışma modu, 3 düşünme profili (`Low`/`Medium`/`High`), kod-bloğu korumalı `<think>` ayrıştırıcı, CJK/meta temizleyicileri, Python `ast.parse` denetimi ve görsel istem guardrail fonksiyonları. |
| `bilgem_core/session.py` | Son 10 mesajlık kısa pencere ile CPU `float32` vektör arşivini birleştiren `DualLayerMemory`, sınırlı LRU `SessionManager` ve `TelemetryTracker`. |
| `bilgem_core/engine.py` | Çok-uzmanlı çıkarım, GPU-native CJK `LogitsProcessor`, zaman aşımı korumalı `TextIteratorStreamer`, `StoppingCriteria`, sağ-korumalı 4096 token bağlam penceresi, VLM ve SDXL orkestrasyonu. |
| `bilgem_core/server.py` | FastAPI + Uvicorn non-blocking artımlı delta SSE sunucusu, `keepalive` kalp atışı, `asyncio.to_thread` dosya yükleme, `/api/stop`, `/api/vram/clear` ve Cloudflare Quick Tunnel başlatıcısı. |
| `bilgem_core/web/` | Harici derleme aracı gerektirmeyen tek sayfa web arayüzü (`index.html`, `styles.css`, `app.js`): 4 tema, 4 sekmeli Ayarlar, sohbet geçmişi, `requestAnimationFrame` (`35 ms`) akış çizimi ve TTS/STT. |

## 3. 9 Sınıflı Niyet Yönlendirici

1. `casual_conversation`: Günlük sohbet ve kişisel/tuzak sorular (A100-80GB'de doğrudan Türkçe sohbet uzmanına yönlendirilir).
2. `research_analysis`: Teknik karşılaştırma ve kapsamlı araştırma (Hibrit RAG + benzerlik filtreli web araması + Ground Check).
3. `coding_debugging`: Kod üretimi, hata ayıklama ve Python `ast.parse` sözdizimi doğrulaması.
4. `document_analysis`: Yalnızca yüklenen belgelere dayalı, sayfa atıflı analiz.
5. `mathematical_reasoning`: Güvenli AST ve SymPy ile deterministik sayısal/sembolik hesaplama.
6. `image_understanding`: `Qwen2-VL-7B-Instruct` ile OCR, nesne ve sahne incelemesi.
7. `image_generation`: LLM destekli görsel istem düzenleme ve negatif istem kurallarıyla SDXL üretimi.
8. `web_research`: DuckDuckGo + Türkçe Wikipedia araması ve `>= 0.45` benzerlik filtresi.
9. `datetime_utility`: `Europe/Istanbul` saat diliminde güncel tarih, saat ve gün farkı hesabı.

## 4. Çıktı Güvenliği ve Doğrulama

- **GPU-Native CJK Maskeleme:** Model yüklenirken sözlükteki CJK karakterleri ve tam genişlikli CJK noktalama token'ları tek seferde GPU tensörüne alınır (`scores[:, banned_ids] = -inf`); önbellek `WeakKeyDictionary` ile tutulduğundan model boşaltıldığında GPU tensörü serbest kalır.
- **Türkçe `<think>` Akordeonu:** Medium ve High profillerinde modelden kısa ve Türkçe düşünmesi istenir; `extract_thinking_and_answer()` kod bloklarına dokunmadan düşünme sürecini ayırır ve varsayılan kapalı `<details>` bloğunda gösterir.
- **BİLGE-Ground Check:** Belge veya web kaynakları kullanıldığında her iddia kaynaklarla karşılaştırılır ve destek oranı kalibrasyon uyarısıyla birlikte sunulur.
