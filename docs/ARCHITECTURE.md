# Sistem Mimarisi (`ARCHITECTURE.md`)

## 1. Genel Akış

BİLGEM AI, istekleri görev tipine göre uygun model ve araçlara dağıtan modüler bir Python paketidir (`bilgem_core/`).

```mermaid
flowchart TB
    U["Web Arayüzü (7 Mod · 4 Tema)"] --> CF["Cloudflare Tunnel"]
    CF --> API["FastAPI + Delta SSE"]
    API --> B["Bilge-embedding-1B (5 Katman)"]
    B --> L["LLM (Qwen3-14B / 32B / 8B · 4-bit)"]
    B --> V["Görsel (Qwen2-VL-7B · SDXL, L4/A100)"]
    B --> T["Araçlar (AST+SymPy · Web · TR Saat)"]
    L --> G["BİLGE-Ground Check"]
    G & V & T --> API
```

## 2. Paket Yapısı (`bilgem_core/`)

| Modül | Ne Yapar? |
| :--- | :--- |
| `schemas.py` | Pydantic v2 veri modelleri (`HardwareInfo`, `HardwareProfile`, `RouteDecision`, `SearchResult`, `GroundCheckReport`). |
| `hardware.py` | Gerçek GPU/VRAM ölçümü (`HardwareManager`), model yaşam döngüsü, `unload_active_model()` ve otomatik fallback (`ModelManager`). |
| `router.py` | `BILGEM-AI/Bilge-embedding-1B` kosinüs benzerliği ile 9 sınıflı niyet yönlendirici. |
| `rag.py` | Belge doğrulama (`PDF`, `DOCX`, `TXT`, `MD`, `CSV`), parçalama ve hibrit arama (%65 semantik + %35 Okapi BM25). |
| `ground_check.py` | Yanıt cümlelerini kaynaklarla %55 anlamsal + %45 sözcüksel örtüşme üzerinden puanlar. |
| `tools.py` | `eval()` kullanmayan AST+SymPy matematik çözücü, `Europe/Istanbul` saat servisi ve zaman aşımlı web araması. |
| `reminders.py` | Saf Python stdlib tabanlı, bellek sınırlı (`RLock`) oturum saat dilimi takibi ve sıfır-GPU hatırlatıcı yöneticisi. |
| `tunnel.py` | File-backed (`PIPE`'sız) `--protocol http2` `cloudflared` tünel doğrulaması, bilgilendirici DoH ve sıfır-DNS Colab Proxy yedeği. |
| `modes.py` | 7 çalışma modu, `Low`/`Medium`/`High` düşünme profilleri, `<think>` ayrıştırma, CJK temizliği ve Python AST kontrolü. |
| `session.py` | Son 10 mesaj kısa pencere + CPU `float32` vektör arşivi (`DualLayerMemory`) ve oturum izolasyonu (`SessionManager`). |
| `engine.py` | 4-bit LLM/VLM/SDXL yükleme, GPU-native CJK maskesi, gerçek token akışı ve OOM kurtarma orkestrasyonu. |
| `server.py` | FastAPI + Uvicorn delta SSE sunucusu, `/health`, `/api/health`, `/api/profile`, `/api/vram/clear`, `/api/stop` ve Cloudflare Tunnel başlatıcısı. |
| `web/` | Tek sayfa web arayüzü (`index.html`, `styles.css`, `app.js`). |

## 3. 9 Niyet Sınıfı

1. `casual_conversation` — Günlük sohbet ve kısa sorular
2. `research_analysis` — Karşılaştırma ve detaylı analiz
3. `coding_debugging` — Kod üretimi, hata ayıklama ve Python AST kontrolü
4. `document_analysis` — Yalnızca yüklenen belgelere dayalı sayfa atıflı yanıt
5. `mathematical_reasoning` — AST + SymPy deterministik hesaplama
6. `image_understanding` — `Qwen2-VL-7B-Instruct` ile görsel inceleme ve OCR
7. `image_generation` — SDXL görsel üretimi *(en az L4 GPU gerekir)*
8. `web_research` — DuckDuckGo + Türkçe Wikipedia araması (`>= 0.45` benzerlik filtresi)
9. `datetime_utility` — `Europe/Istanbul` güncel tarih ve saat hesabı
