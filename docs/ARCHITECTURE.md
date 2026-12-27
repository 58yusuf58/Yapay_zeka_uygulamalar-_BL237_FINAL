# BİLGEM AI — Sistem Mimarisi (`ARCHITECTURE.md`)

## 1. Genel Veri Akışı ve Çok-Uzmanlı Orkestrasyon

```mermaid
flowchart TB
    U["Kullanıcı Tarayıcısı<br/>Modern Pro SPA · 7 Mod · 4 Tema · TTS/STT · rAF 60fps"]
    CF["Cloudflare Quick Tunnel (trycloudflare.com)"]
    API["FastAPI + Uvicorn Async SSE<br/>/api/chat · /api/upload · /api/stop · /api/vram/clear · /api/health"]

    subgraph BILGE["TÜBİTAK BILGEM-AI/Bilge-embedding-1B — 5 Kritik Karar Katmanı"]
        B1["1. 9-Sınıflı Niyet Yönlendirici<br/>(Kosinüs + Çok Dilli Sinyal + Kişisel İstisna)"]
        B2["2. Hibrit RAG Motoru<br/>(%65 Semantik + %35 Okapi BM25 + Rerank)"]
        B3["3. Uzun Süreli Anlamsal Hafıza<br/>(10 Mesaj Penceresi + >= 0.45 Geri Çağırma)"]
        B4["4. Akıllı Web Benzerlik Kapısı<br/>(DDGS + Wikipedia · < 0.45 Eleme)"]
        B5["5. BİLGE-Ground Check<br/>(İddia Bazlı Doğrulama + Sayısal Ceza)"]
    end

    subgraph EXPERTS["Donanım Duyarlı Uzman Katmanı (A100-80GB / A100-40GB / L4 / T4 / CPU)"]
        TR["Türkçe Uzman<br/>Trendyol-LLM-8B-T1 (BF16 / 4-bit)"]
        DEEP["Derin Akıl & Kodlama<br/>Qwen3-32B / 14B (SDPA · GPU CJK Mask · AST)"]
        VIS["Çoklu-Ortam Katmanı<br/>Qwen2-VL-7B (OCR) · SDXL + Görsel Yönetmen"]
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
| `bilgem_core/__init__.py` | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` başlangıç ayarı ve dışa aktarılan genel API (`__version__ = "5.4.0"`). |
| `bilgem_core/schemas.py` | Pydantic v2 ile doğrulanmış veri sözleşmeleri (`HardwareInfo`, `HardwareProfile`, `RouteDecision`, `ChunkRecord`, `SearchResult`, `ClaimVerification`, `GroundCheckReport`, `RAGSettings`, `TelemetryEvent`). |
| `bilgem_core/hardware.py` | Gerçek VRAM ölçümüyle 5 profilli otomatik ölçekleme (`HardwareManager`) ve `threading.RLock` korumalı, OOM/CPU-offload kurtarmalı, `ipc_collect()` destekli yaşam döngüsü yöneticisi (`ModelManager`). |
| `bilgem_core/router.py` | `BILGEM-AI/Bilge-embedding-1B` merkezli 9 sınıflı niyet yönlendirici (`BilgeIntentRouter`), kişisel/tuzak soru istisnası (`is_personal_or_trick_query`), canlı web tetikleyicisi ve Accuracy/Precision/Recall/F1 değerlendiricisi. |
| `bilgem_core/rag.py` | Magic-byte dosya doğrulamalı `DocumentProcessor` (PDF `pymupdf`/`pypdf`, DOCX, TXT, MD, CSV), saf Python Türkçe `BM25Index`, prompt-injection tarayıcısı ve Semantik (%65) + BM25 (%35) + reranking destekli `HybridRAGPipeline`. |
| `bilgem_core/ground_check.py` | LLM yanıtından doğrulanabilir iddiaları çıkaran, BİLGE-1B anlamsal benzerlik (%55) + sözcüksel örtüşme (%45) - sayısal çelişki cezası (`0.35`) ile `GroundCheckReport` üreten `BilgeGroundChecker`. |
| `bilgem_core/tools.py` | Sıfır `eval()` prensipli `MathEngine` (AST + SymPy), `Europe/Istanbul` saat dilimli `DateTimeTool` ve DuckDuckGo (`ddgs`) + Türkçe Wikipedia + BeautifulSoup temizlemeli `WebResearchTool`. |
| `bilgem_core/modes.py` | 7 çalışma modu, 3 düşünme ağırlığı profili (`Low`/`Medium`/`High`), kod-bloğu korumalı `<think>` ayırıcısı, CJK/meta temizleyicileri, Python `ast.parse` doğrulayıcısı ve Stil/Cinsiyet kilitli Görsel Yönetmen guardrail katmanı. |
| `bilgem_core/session.py` | Çift Katmanlı Hafıza (`DualLayerMemory`: son 10 mesaj + BİLGE-1B CPU vektör arşivi `>= 0.45`), sınırlı LRU oturum izolasyonu (`SessionManager`) ve performans telemetrisi (`TelemetryTracker`). |
| `bilgem_core/engine.py` | Çok-Uzmanlı orkestratör (`BilgemPlatform`): GPU-native `_SuppressCJKLogitsProcessor`, `TextIteratorStreamer` + `StoppingCriteria`, 4096 token kayan pencere, BİLGE Web Benzerlik Kapısı (`>= 0.45`), VLM ve SDXL üretim hattı. |
| `bilgem_core/server.py` | FastAPI + Uvicorn + non-blocking `asyncio.Queue` SSE sunucusu (`X-Accel-Buffering: no`), birleşik `/api/upload`, `/api/stop`, `/api/vram/clear`, oturum senkronizasyonu ve Cloudflare Quick Tunnel başlatıcısı. |
| `bilgem_core/web/` | Harici derleme gerektirmeyen Modern AI SPA (`index.html`, `styles.css`, `app.js`): 4 tema, 4 sekmeli Ayarlar modalı, sohbet geçmişi kenar çubuğu, `requestAnimationFrame` (`35 ms`) 60 FPS akış, TTS/STT ve Markdown/JSON dışa aktarma. |

## 3. 9 Sınıflı BİLGE Intent Router

1. `casual_conversation` — Gündelik sohbet, kısa yanıtlar ve kişisel/tuzak sorular (A100-80GB'de doğrudan Türkçe Uzman `Trendyol-LLM-8B-T1`)
2. `research_analysis` — Derin araştırma, teknik karşılaştırma, Hibrit RAG + BİLGE `>= 0.45` web kapısı + Ground Check
3. `coding_debugging` — Kod yazma, hata ayıklama, refactoring ve Python `ast.parse` doğrulaması
4. `document_analysis` — Yalnızca yüklenen belgelere dayalı sıkı kaynaklı analiz ve sayfa atfı
5. `mathematical_reasoning` — Sıfır `eval()` güvenli AST + SymPy sayısal ve sembolik denklem çözümü
6. `image_understanding` — `Qwen2-VL-7B` OCR, nesne ve sahne analizi
7. `image_generation` — Sessiz LLM Görsel Yönetmen + Stil/Cinsiyet kilidi + aktif `negative_prompt` ile SDXL üretimi
8. `web_research` — DuckDuckGo + Türkçe Wikipedia + BeautifulSoup temizleme + BİLGE `>= 0.45` benzerlik kapısı
9. `datetime_utility` — `Europe/Istanbul` (UTC+3) yerel tarih, saat ve gün farkı hesabı

## 4. Düşünme Güvenliği, CJK Koruması ve BİLGE-Ground Check

- **GPU-Native CJK Engeli:** Model yüklenirken sözlükteki tüm CJK (`\u3400-\u4dbf`, `\u4e00-\u9fff`, `\uf900-\ufaff`, `\u3000-\u303f`) token ID'leri tek seferde GPU tensörüne alınır; her üretim adımında `scores[:, banned_ids] = -inf` (~0.01 ms) ile Çince sızıntı sıfırlanır.
- **Türkçe `<think>` & Kapalı Akordeon:** Sistem promptu iç düşünme sürecini Türkçe olarak zorlar; `extract_thinking_and_answer()` kod bloklarına dokunmadan düşünceyi ayırır ve arayüzde varsayılan kapalı `<details>` akordeonunda sunar.
- **BİLGE-Ground Check:** Belge veya web kaynakları kullanıldığında her doğrulanabilir cümle BİLGE-1B anlamsal yakınlık + sözcüksel örtüşme + sayısal tutarsızlık cezasıyla puanlanır ve kalibrasyon notuyla birlikte raporlanır.
