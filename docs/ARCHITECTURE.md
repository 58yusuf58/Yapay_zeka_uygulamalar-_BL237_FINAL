# BİLGEM AI — Sistem Mimarisi (`ARCHITECTURE.md`)

## 1. Genel Akış

```text
                 USER
                  |
                  v
             GRADIO UI
                  |
                  v
          BILGE INTENT ROUTER
                  |
        +---------+---------+
        |         |         |
        v         v         v
     CHAT       RAG       VISION
        |         |         |
        v         v         v
     QWEN3     BILGE      QWEN2-VL
        |     EMBEDDING
        |         |
        |      HYBRID
        |      SEARCH
        |         |
        +---------+
              |
              v
        GROUND CHECK
              |
              v
         FINAL ANSWER
```

## 2. Modüler Paket Yapısı (`bilgem_core/`)

| Modül | Sorumluluk |
| :--- | :--- |
| `bilgem_core/schemas.py` | Pydantic v2 ile doğrulanmış tüm veri modelleri (`HardwareInfo`, `HardwareProfile`, `RouteDecision`, `ChunkRecord`, `SearchResult`, `GroundCheckReport`, `RAGSettings`, `TelemetryEvent`). |
| `bilgem_core/hardware.py` | Çalışma anı donanım tespiti (`HardwareManager`) ve `threading.RLock` korumalı, OOM kurtarmalı model/VRAM yaşam döngüsü yöneticisi (`ModelManager`). |
| `bilgem_core/router.py` | `BILGEM-AI/Bilge-embedding-1B` semantik temsilleri ve çok dilli sinyallerle çalışan 9 sınıflı yönlendirici (`BilgeIntentRouter`) + Accuracy/Precision/Recall/F1 değerlendirme aracı. |
| `bilgem_core/rag.py` | Magic-byte dosya doğrulamalı `DocumentProcessor`, saf Python Türkçe `BM25Index` ve semantik + BM25 füzyonlu `HybridRAGPipeline`. |
| `bilgem_core/ground_check.py` | LLM yanıtındaki doğrulanabilir iddiaları kaynak pasajlarla karşılaştıran `BilgeGroundChecker` (desteklenen / kısmen desteklenen / desteklenmeyen sayımı + kalibrasyon uyarısı). |
| `bilgem_core/tools.py` | Sıfır `eval()` prensipli `MathEngine` (AST + SymPy), `Europe/Istanbul` zaman ve tarih aritmetiği (`DateTimeTool`) ve güvenilirlik skorlu `WebResearchTool`. |
| `bilgem_core/modes.py` | 7 çalışma modu, 4 düşünme seviyesi (`Otomatik / Low / Medium / High`), düşünme güvenliği (`strip_internal_reasoning` + katlanabilir `🧠 Analiz Özeti`) ve Python AST kod doğrulayıcı. |
| `bilgem_core/session.py` | Kullanıcılar arası veri sızıntısını önleyen sınırlı LRU `SessionManager` ve performans metriklerini kaydeden `TelemetryTracker`. |
| `bilgem_core/engine.py` | Gerçek `TextIteratorStreamer` token akışı, iptal (`threading.Event`), eşzamanlılık kilidi ve kullanıcı dostu hata eşlemesini yöneten `BilgemPlatform`. |
| `bilgem_core/ui.py` | Koyu temalı (`#0f1117` / `#6366f1`), responsive, 7 modlu ve oturum izoleli Gradio arayüzü. |

## 3. 9 Sınıflı BİLGE Intent Router

1. `casual_conversation` — Gündelik sohbet ve kısa yanıtlar
2. `research_analysis` — Derin araştırma, karşılaştırma ve teknik analiz
3. `coding_debugging` — Kod yazma, hata ayıklama, refactoring ve AST kontrolü
4. `document_analysis` — Yüklenen belgeler üzerinden sıkı kaynaklı analiz
5. `mathematical_reasoning` — Güvenli AST + SymPy sayısal/sembolik çözüm
6. `image_understanding` — `Qwen2-VL-7B` görsel & OCR analizi
7. `image_generation` — İstem zenginleştirme + `SDXL-Turbo` / `SDXL 1.0` görsel üretimi
8. `web_research` — Türkçe Wikipedia + DuckDuckGo + HTML temizleme
9. `datetime_utility` — `Europe/Istanbul` yerel tarih, saat ve gün farkı hesabı

Manuel mod seçimi her zaman otomatik yönlendirmeden önce gelir. Düşük güven skorlu belirsiz girdiler varsayılan olarak `casual_conversation` sınıfına düşer.

## 4. Düşünme Güvenliği ve BİLGE-Ground Check

- Modelin ham iç düşünce blokları (`<think>...</think>`) kullanıcıya doğrudan sızdırılmaz; `strip_internal_reasoning()` ile kod bloklarına dokunmadan temizlenir ve yerine şeffaf `🧠 Analiz Özeti` sunulur.
- Belge veya web kaynakları kullanıldığında `BilgeGroundChecker` her cümleyi kaynak pasajlarla karşılaştırır, sayısal tutarsızlıkları cezalandırır ve istatistiksel kalibrasyon uyarısıyla birlikte raporlar.
