# Sürüm Geçmişi (Changelog)

Bu dosya, **BİLGEM AI** projesinin temel mimari ve kullanıcı deneyimi kilometre taşlarını özetler.

---

## [v4.0 Pro] — 2026-12-26

### Üretim Modeli & Çekirdek Motor
- **Hızlı & Kararlı LLM Geçişi:** Üretim modeli hazır 4-bit sıkıştırılmış `unsloth/Qwen3-8B-bnb-4bit` (~5.5 GB) olarak güncellendi; `hf_transfer` (`HF_HUB_ENABLE_HF_TRANSFER=1`) ile Colab T4 kurulumu ~2–3 dakikaya indirildi.
- **CUDA BİLGE-1B:** `BILGEM-AI/Bilge-embedding-1B` tam hızda CUDA FP16 üzerinde konumlandırıldı.
- **Temiz Çıktı & Durma Koruması:** `enable_thinking=False`, `<think>...</think>` akış/çıktı temizleyicisi, çoklu `eos_token_id` listesi ve `StopOnPatternsCriteria` eklendi.
- **Çok Turlu Kayan Pencere Hafızası:** Oturum başına son 8 mesaj bağlam olarak korunur (`history` + `session_id`).
- **4 Tek Tıkla Asistan Modu:** `Genel`, `Analist`, `Kodlama` ve `Özetleyici` modları kendi `system_prompt` ve `temperature` ayarlarıyla eklendi (`/api/modes`).
- **Gerçek Web Sayfası Okuma & Sıfır Halüsinasyon:** `ddgs` (`region="tr-tr"`) + Türkçe Wikipedia giriş API + `httpx`/`BeautifulSoup` ile ilk 2 sayfanın ~2000 karakterlik gerçek HTML içeriği çekilir; `Bilge-embedding-1B` benzerliği `< 0.35` olan çöp sonuçlar tamamen elenir.

### Arayüz & Kullanıcı Deneyimi
- **Dinamik 5 Temalı Ayarlar (⚙️) Çekmecesi:** `Bakır Grafit`, `Orman Adaçayı`, `Gece İndigo`, `Bordo Antrasit` ve `Kağıt (Açık Tema)` paletleri, özel vurgu renk seçicisi (`<input type="color">` + 6 hızlı nokta), yazı boyutu, mesaj aralığı, noktalı grid dokusu ve parlamasız (`no-flash`) `localStorage` kalıcılığı.
- **Çoklu Sohbet & Aksiyon Çubuğu:** Sol panelde `LocalStorage` çoklu sohbet geçmişi (`+ Yeni Sohbet`, geçiş, silme), 4 hızlı başlangıç kartı, açılır-kapanır kaynak çekmecesi (Accordion), Kopyala / Yeniden Üret / `.md` İndir butonları ve akıllı scroll kilidi.

### Test, CI & Dokümantasyon
- Otomatik test paketi **23 senaryoya** (`23/23 PASSED`) genişletildi; hafif GitHub Actions CI, `assets/` SVG logo/banner, `LICENSE` (Apache 2.0) ve yenilenmiş 5 ekran görüntüsü eklendi.

---

## [v3.2] — 2026-12-25
- Tüm görsel (Vision) bağımlılıkları kaldırılarak saf metin/belge RAG ve sohbet mimarisine odaklanıldı.
- `PyMuPDF` (`fitz`) öncelikli milisaniye düzeyinde PDF/DOCX/TXT/MD/CSV tarama ve toplu (`batch_size=64`) vektörleştirme eklendi.
- Sunucu açılışında pre-load, `/tmp/uvicorn.log` canlı izleme ve token gerektirmeyen **Cloudflare Quick Tunnel** Colab akışı kararlı hâle getirildi.
- `chat | rag | code | web` 4 rotalı akıllı yönlendirici ve gündelik sohbette katı veritabanı reddi kaldırma iyileştirmeleri yapıldı.

---

## [v3.1] — 2026-12-23
- FastAPI asenkron sunucu + Server-Sent Events (SSE) gerçek zamanlı token akışı ve 3 aşamalı durum çubuğu (`Embedding → Retrieval → Generation`) eklendi.
- Highlight.js sözdizimi renklendirme, tek tıkla kod kopyalama ve korumalı (sandboxed) HTML/CSS/JS canlı önizleme penceresi eklendi.
- Güvenli AST matematik aracı, Türkiye tarih/saat aracı ve `.env` tabanlı gizli veri yalıtımı tamamlandı.

---

## [v2.0] — 2026-12-20
- İlk prototip notebook yapısından modüler `backend/` + `frontend/` FastAPI mimarisine geçildi.
- `BILGEM-AI/Bilge-embedding-1B` hibrit anlamsal arama (vektör + Türkçe kök anahtar kelime) ve temel belge yükleme sistemi oluşturuldu.
