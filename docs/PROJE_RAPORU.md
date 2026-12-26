# BİLGEM AI v4.0 Pro — Teknik Mimari ve Proje Raporu

**Proje:** `BILGEM-AI/Bilge-embedding-1B` (CUDA FP16) + `unsloth/Qwen3-8B-bnb-4bit` (Colab T4 15 GB GPU) tabanlı; hafif tek-LLM ajan, 3 katmanlı hafıza ve 5 temalı web arayüzü sunan açık kaynak Türkçe yapay zekâ asistanı.  
**Geliştirici:** [@58yusuf58](https://github.com/58yusuf58)  
**GitHub Deposu:** https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL

---

## 1. Proje Özeti ve Tasarım İlkeleri

**BİLGEM AI v4.0 Pro**, doğrudan ücretsiz Google Colab **T4 GPU (15 GB VRAM)** üzerinde çalışmak üzere tasarlanmıştır:
- **Sıfır Sahte Yanıt:** Arka uç yalnızca iki net durum tanır (`cuda_8b` ve `no_llm`). LLM bağlı değilken uydurma şablon yanıtlar üretilmez; şeffaf durum bildirimi yapılır.
- **Hafif Tek-LLM Ajan (`backend/agent.py`):** Ağır çoklu-ajan çerçeveleri yerine Fast-Path + modüler araçlar (`query_decomposer`, `bilge_rag_search`, `web_research`, `safe_math`, `tr_datetime`, `code_validator` + tek seferlik onarım, `output_guard`) kullanılır.
- **Üç Katmanlı İzole Hafıza (`backend/memory.py`):** Ekstra GPU modeli indirmeden mevcut `Bilge-embedding-1B` ile Çalışma Penceresi + Kalıcı Sohbet Gerçekleri/Kayan Özet + Semantik Sohbet İçi Geri Çağırma + Zamir Çözümleyici sunar.
- **Dinamik Qwen3 `stop_ids`:** Yalnızca aktif Qwen3 tokenizer'ının gerçek özel EOS/turn-end token'ları kullanılır; normal metin token'larına denk gelen yabancı model ID'leri engellenir.

---

## 2. Modüler Klasör Yapısı

| Dizin / Dosya | Görevi |
| :--- | :--- |
| `backend/config.py` | `.env` tabanlı yapılandırma (`DEFAULT_MIN_SCORE=0.45`, `WEB_MIN_SCORE=0.35`, `HISTORY_WINDOW_SIZE=10`) |
| `backend/schemas.py` | Pydantic v2 sohbet, belge, sağlık ve 3 katmanlı hafıza şemaları |
| `backend/memory.py` | 3 katmanlı oturum izoleli hibrit hafıza ve zamir/bağlam çözümleyici |
| `backend/agent.py` | Colab T4 hafif ajan: birleşik soru ayrıştırıcı, genel bilgi vs. belirsiz web ayrımı, kod doğrulayıcı/onarım, `output_guard` |
| `backend/bilge_engine.py` | `cuda_8b` \| `no_llm` çekirdek motor, dinamik `stop_ids`, hibrit RAG ve SSE akışı |
| `backend/document_store.py` | `PyMuPDF` (`fitz`) öncelikli PDF/DOCX/TXT/MD/CSV okuma ve örtüşmeli parçalama |
| `backend/tools.py` | Güvenli AST matematik, UTC+3 Türkiye zamanı, `ddgs` + Türkçe Wikipedia + `BeautifulSoup` |
| `backend/main.py` | FastAPI REST, SSE ve `/api/memory/{session_id}` uç noktaları |
| `frontend/index.html`, `styles.css`, `app.js` | 5 temalı editöryal arayüz, dinamik motor durumu, Hafıza popover ve klavye odaklı Önizle |
| `notebooks/bilgem_colab_server.ipynb` | Sert `torch.cuda.is_available()` & `llm_ready` kapılı Colab T4 sunucu defteri |
| `tests/` | 23 çekirdek + 24 çok alanlı + 120 senaryolu (`test_100_prompts.py`) + Playwright görsel E2E testi |

---

## 3. Uygulama Görüntüleri

1. **Genel Sohbet (`Bakır Grafit`):** ![Genel Sohbet](screenshots/01_genel_sohbet.png)
2. **5 Temalı Ayarlar Paneli (`⚙️`):** ![Tema Ayarları](screenshots/02_tema_ayarlari.png)
3. **Belge Analizi & 3 Katmanlı Hafıza (`Orman Adaçayı`):** ![Belge RAG ve Hafıza](screenshots/03_belge_rag_hafiza.png)
4. **Kodlama & Canlı Önizleme (`Bakır Grafit`):** ![Kodlama ve Önizleme](screenshots/04_kodlama_onizleme.png)
5. **Kağıt (Açık Tema):** ![Kağıt Açık Tema](screenshots/05_acik_tema_kagit.png)

---

## 4. Test ve Doğrulama

Tüm yerel boru hattı, 120 senaryo (100 soru + 20 turlu hafıza stres testi), Playwright görsel/E2E denetimi ve canlı Colab T4 doğrulama talimatları [`docs/test_raporu.md`](test_raporu.md) dosyasında güncel olarak tutulur.

---

## 5. Gizlilik ve Lisans

- Repoda hiçbir API anahtarı, token, gerçek ad-soyad veya yerel dosya yolu bulunmaz; yalnızca `@58yusuf58` kullanılır.
- Kaynak kod [Apache License 2.0](../LICENSE) ile lisanslanmıştır. Üçüncü parti model ağırlıkları kendi lisanslarına tabidir.
