<a id="top"></a>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bilgem-banner-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/bilgem-banner-light.svg" />
  <img src="assets/bilgem-banner-dark.svg" alt="BİLGEM AI Banner" width="100%" />
</picture>

<br />
<br />

**BİLGEM AI**, TÜBİTAK BİLGEM'in [`Bilge-embedding-1B`](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) modelini merkezi anlamsal yönlendirici, hibrit RAG (Semantik + Okapi BM25) ve **BİLGE-Ground Check** kaynak doğrulama motoru olarak kullanan; Türkçe sohbet, belge analizi, kodlama, web araştırması, görsel inceleme ve görsel üretmeyi tek platformda birleştiren modüler, açık kaynaklı hibrit yapay zekâ uygulamasıdır.

<br />

<a href="https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/bilgem_v1.ipynb">
  <img src="assets/colab-launch-btn.svg" alt="Open in Google Colab (bilgem_v1.ipynb)" width="460" />
</a>

<br />

<p>
  <img src="https://img.shields.io/badge/Python-3.11+-2FA89B?style=flat-square&labelColor=17181C&logo=python&logoColor=ECE8E1" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-D98245?style=flat-square&labelColor=17181C&logo=pytorch&logoColor=ECE8E1" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Arayüz-FastAPI%20%2B%20Pro%20Web%20UI%20%2B%20Cloudflare-C87D55?style=flat-square&labelColor=141211" alt="FastAPI + Cloudflare Tunnel" />
  <img src="https://img.shields.io/badge/Hedef%20GPU-L4%2024GB%20%7C%20A100%20%7C%20T4-2FA89B?style=flat-square&labelColor=17181C" alt="GPU Support" />
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache%202.0-D98245?style=flat-square&labelColor=17181C" alt="Apache 2.0" />
  </a>
</p>

</div>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Mimari Diyagram

<div align="center">
  <img src="assets/architecture.png" alt="BİLGEM AI Sistem Mimarisi" width="100%" />
</div>

```text
                 USER
                  |
                  v
    CLOUDFLARE TUNNEL / PRO WEB UI
          (FastAPI + SSE)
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

Ayrıntılı modül tasarımı için **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** dosyasını inceleyin.

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Model Tablosu

| Katman | Model / Motor | Görev | Doğrulama & Güvenlik |
| :--- | :--- | :--- | :--- |
| **Merkez Router & Embedding** | [`BILGEM-AI/Bilge-embedding-1B`](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) | 9 sınıflı anlamsal niyet yönlendirme, semantik arama ve Ground Check | CUDA `BF16`/`FP16` · CPU'da `LocalBilgeEmbedder` fallback |
| **Ana LLM (L4 / A100 / H100)** | [`unsloth/Qwen3-14B-bnb-4bit`](https://huggingface.co/unsloth/Qwen3-14B-bnb-4bit) | Türkçe sohbet, araştırma sentezi, kodlama ve hata ayıklama | 4-bit NF4 · `SDPA` · `TF32` · `TextIteratorStreamer` |
| **Ekonomik LLM (T4)** | [`unsloth/Qwen3-8B-bnb-4bit`](https://huggingface.co/unsloth/Qwen3-8B-bnb-4bit) | Ücretsiz Colab T4 (16 GB) uyumlu ana dil modeli | OOM sonrası otomatik fallback hedefi |
| **Görsel İnceleme (VLM)** | [`Qwen/Qwen2-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct) | OCR, nesne, sahne ve ekran görüntüsü analizi | 4-bit NF4 · `repetition_penalty=1.2`, `no_repeat_ngram_size=4` |
| **Görsel Üretme** | [`stabilityai/sdxl-turbo`](https://huggingface.co/stabilityai/sdxl-turbo) · `sdxl-base-1.0` | Zenginleştirilmiş Türkçe istemden görsel üretimi | L4 `768×768` (4 adım) · T4 `512×512` (2 adım) · A100 `1024×1024` |
| **Deterministik Araçlar** | `MathEngine` (AST + SymPy) · `DateTimeTool` · `WebResearchTool` | Sıfır `eval()` matematik, `Europe/Istanbul` zaman/tarih, Wikipedia + DDGS | Beyaz listeli AST · Alan güvenilirlik skoru |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## GPU Uyumluluk Tablosu

`HardwareManager` sabit varsayım yapmaz; çalışma anında `torch.cuda.mem_get_info`, compute capability, `BF16`/`TF32` ve sistem RAM'ini ölçer ([docs/HARDWARE.md](docs/HARDWARE.md)):

| Profil | Donanım (Fiziksel VRAM) | LLM | VLM | Görsel Üretme | Bellek Politikası |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`H100_ULTRA`** | NVIDIA H100 (80 GB) | `Qwen3-14B` (16K ctx) | `Qwen2-VL-7B` (`1024px`) | `SDXL 1.0` (`1024px`, 25 adım) | Kontrollü eşzamanlı (`4.0 GB` pay) |
| **`A100_ULTRA`** | NVIDIA A100 (40/80 GB) | `Qwen3-14B` (12K ctx) | `Qwen2-VL-7B` (`1024px`) | `SDXL 1.0` (`1024px`, 25 adım) | Kontrollü eşzamanlı (`3.0 GB` pay) |
| **`L4_PRO`** *(Ana Hedef)* | NVIDIA L4 (24 GB) | `Qwen3-14B` (8K ctx) | `Qwen2-VL-7B` (`768px`) | `SDXL-Turbo` (`768px`, 4 adım) | `Bilge-1B` + LLM öncelikli, VLM/SDXL güvenli swap |
| **`T4_FALLBACK`** | NVIDIA T4 (16 GB) | `Qwen3-8B` (4K ctx) | `Qwen2-VL-7B` (`512px`) | `SDXL-Turbo` (`512px`, 2 adım) | Agresif `clear_vram()` swap (`1.8 GB` pay) |
| **`CPU_FALLBACK`** | GPU yok / `< 10 GB` | Zorla yüklenmez | Yüklenmez | Yüklenmez | Router, Hibrit RAG, Ground Check, AST+SymPy çalışır |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Yedi Çalışma Modu & Düşünme Ağırlığı

1. **Otomatik (BİLGE Router):** 9 sınıflı semantik yönlendirici uygun modu, düşünme seviyesini ve araçları seçer; belirsiz düşük güven skorlarında sohbete düşer.
2. **Hızlı Sohbet:** Düşük gecikmeli doğal Türkçe sohbet (`enable_thinking=False`, `max_new_tokens=256`, gerçek streaming).
3. **Araştırma ve Analiz:** Hibrit RAG + isteğe bağlı web araması + derin analiz + **BİLGE-Ground Check**.
4. **Kodlama:** Yazılım mühendisi talimatları, hata ayıklama, refactoring, birim test önerisi ve Python `ast.parse` sözdizimi doğrulaması.
5. **Belge İnceleme:** Yalnızca yüklenen belgelere dayanır; sayfa numarası, benzerlik skoru ve Ground Check verir; kaynak yoksa belge dışı üretim yapmaz.
6. **Görsel Üretme:** Türkçe istemi zenginleştirip oturuma özel çıktı klasörüne PNG üretir; önizleme, indirme ve parametre özetini sunar.
7. **Görsel İnceleme:** `Qwen2-VL-7B-Instruct` ile OCR, nesne, sahne ve görsel ilişki açıklaması.

**Düşünme Ağırlığı (`Oto` / `Low` / `Medium` / `High`) & Pro Web Arayüzü:**
- **Fast-Path (`Hızlı Sohbet` / `Low`):** `enable_thinking=False`, kısa Türkçe sistem talimatı ve `max_new_tokens=256` ile anında canlı SSE token akışı.
- **Derin Düşünme (`Medium` 1024 / `High` 2048):** `<think>...</think>` blokları canlı süre sayacıyla (`🧠 3.4 sn düşünüldü`) katlanabilir şık bir akordeonda gösterilir.
- **Gerçek Durdurma:** Frontend `AbortController` + backend `/api/stop` (`threading.Event` + `StoppingCriteria`) ile GPU üretimi anında kesilir.
- **Kişiselleştirme (`⚙️ Ayarlar`, `localStorage`):** 4 renk paleti (**Pro Bakır & Obsidyen** varsayılan, **Gece Safiri**, **Zümrüt Koyu**, **Minimal Açık**), MP3 gerektirmeyen **Web Audio API** bildirim sesi, arka plan sekmesi masaüstü bildirimi (`Notification API`), yazı boyutu, RAG eşiği ve tek tıkla **VRAM Temizle**.

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Hibrit RAG ve BİLGE-Ground Check

- **Belge İşleme (`bilgem_core/rag.py`):** PDF (`pymupdf` sayfa numaralı), DOCX, TXT, MD ve CSV formatları magic-byte MIME, boyut limiti (20 MB) ve path-traversal kontrolünden geçer; prompt injection içeren parçalar güvenilmeyen veri olarak etiketlenir.
- **Hibrit Arama:** BİLGE semantik kosinüs benzerliği (`%65`) ile saf Python Okapi BM25 (`%35`) birleştirilir; chunk boyutu, örtüşme, eşik, Top-K ve reranking arayüzden değiştirilebilir.
- **BİLGE-Ground Check (`bilgem_core/ground_check.py`):** Yanıttaki doğrulanabilir iddialar tek tek kaynak pasajlarla karşılaştırılır ve desteklenen / kısmen desteklenen / desteklenmeyen sayılarıyla raporlanır. Skor anlamsal + sözcüksel örtüşme ölçümüdür; istatistiksel doğruluk olasılığı olarak sunulmaz.

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Ekran Görüntüleri & Örnek Çıktı

| Arayüz | Arayüz |
| :---: | :---: |
| ![Genel Sohbet](assets/screenshots/01_genel_sohbet.png)<br />**Genel Sohbet & Editöryal Akış** | ![Tema ve Ayarlar](assets/screenshots/02_tema_ayarlari.png)<br />**Görünüm & Ayarlar Paneli** |
| ![Belge RAG Analizi](assets/screenshots/03_belge_rag_hafiza.png)<br />**Belge RAG & Kaynak İnceleme** | ![Kodlama ve Önizleme](assets/screenshots/04_kodlama_onizleme.png)<br />**Kodlama & Sözdizimi Doğrulama** |

<div align="center">

![Örnek Üretilen Görsel](assets/uretilen_gorsel.png)

*Örnek görsel üretme çıktısı (`assets/uretilen_gorsel.png`)*

</div>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Kurulum & Kullanım

### Google Colab (Önerilen — Cloudflare Quick Tunnel)
1. Üstteki **Open in Colab** butonuna tıklayarak [`bilgem_v1.ipynb`](bilgem_v1.ipynb) defterini açın.
2. **Çalışma zamanı → L4 GPU** (veya A100 / ücretsiz T4 GPU) seçin.
3. Colab **Secrets** menüsüne `HF_TOKEN` ekleyin (ekli değilse Hugging Face Giriş Hücresi etkileşimli `login()` kutusu açar).
4. **Tümünü çalıştır** komutunu verin; FastAPI + Uvicorn başlar, `cloudflared` sessizce indirilir ve tıklanabilir `https://....trycloudflare.com` Pro Web Arayüzü açılır.

### Yerel Kurulum & Testler

```bash
git clone https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL.git
cd Yapay_zeka_uygulamalar-_BL237_FINAL
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1 | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
# Yerel sunucu: uvicorn bilgem_core.server:app --host 127.0.0.1 --port 8000
pytest -v tests/test_router.py tests/test_rag.py tests/test_ground_check.py tests/test_memory.py tests/test_hardware.py tests/test_math.py tests/test_ui.py tests/test_server.py
```

Ayrıntılı kurulum için **[docs/INSTALLATION.md](docs/INSTALLATION.md)**, donanım yönetimi için **[docs/HARDWARE.md](docs/HARDWARE.md)** ve sorun giderme için **[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)** dosyalarına bakın.

<details>
<summary><strong>Proje Klasör Yapısı</strong></summary>

```text
Yapay_zeka_uygulamalar-_BL237_FINAL/
├── bilgem_v1.ipynb                          # Ana Google Colab FastAPI + Cloudflare Tunnel defteri
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── bilgem_core/                             # Modüler çekirdek mimari paketi
│   ├── schemas.py                           # Pydantic v2 veri modelleri
│   ├── hardware.py                          # HardwareManager & thread-safe ModelManager
│   ├── router.py                            # 9 sınıflı BİLGE Intent Router + metrik değerlendirici
│   ├── rag.py                               # DocumentProcessor + BM25Index + HybridRAGPipeline
│   ├── ground_check.py                      # İddia bazlı BİLGE-Ground Check doğrulayıcı
│   ├── tools.py                             # AST+SymPy MathEngine, Europe/Istanbul DateTime, WebResearch
│   ├── modes.py                             # 7 çalışma modu, 4 düşünme seviyesi, <think> ayrıştırıcı, AST kontrolü
│   ├── session.py                           # Oturum izolasyonu (LRU) & TelemetryTracker
│   ├── engine.py                            # BilgemPlatform (gerçek streaming, iptal, hata eşleme)
│   ├── server.py                            # FastAPI + Uvicorn + SSE + Cloudflare Tunnel başlatıcı
│   └── web/                                 # Tek Sayfa Pro Web Arayüzü (index.html, styles.css, app.js)
├── assets/
│   ├── architecture.png                     # Sistem mimarisi diyagramı
│   ├── uretilen_gorsel.png                  # Örnek görsel üretme çıktısı
│   └── screenshots/                         # Arayüz ekran görüntüleri
├── docs/
│   ├── ARCHITECTURE.md
│   ├── INSTALLATION.md
│   ├── HARDWARE.md
│   ├── SECURITY.md
│   └── TROUBLESHOOTING.md
├── tests/
│   ├── test_router.py                       # 9 sınıflı router, çoklu niyet, F1/Accuracy/Latency
│   ├── test_rag.py                          # PDF/DOCX/TXT/MD/CSV, BM25+Semantik, dosya güvenliği
│   ├── test_ground_check.py                 # İddia bazlı Ground Check & halüsinasyon tespiti
│   ├── test_memory.py                       # Oturum izolasyonu, LRU temizlik & telemetri
│   ├── test_hardware.py                     # H100/A100/L4/T4/CPU profilleri, swap & OOM simülasyonu
│   ├── test_math.py                         # AST+SymPy, enjeksiyon reddi, TR zaman & web araçları
│   ├── test_ui.py                           # 7 mod, streaming, iptal, notebook JSON/AST doğrulaması
│   └── test_server.py                       # FastAPI SSE, /api/health, /api/upload, /api/stop, SPA kontrolleri
└── .github/workflows/
    ├── notebook-validation.yml              # Notebook JSON/AST + bilgem_core pytest + gizlilik CI
    └── ci.yml                               # Depo genel bütünlük ve güvenlik kontrolleri
```

*(Ek olarak 5 temalı FastAPI + Cloudflare Tunnel web uygulaması `backend/`, `frontend/` ve `notebooks/bilgem_colab_server.ipynb` altında korunmaktadır.)*

</details>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Güvenlik, Bilinen Kısıtlamalar ve SSS

- **Güvenlik ([docs/SECURITY.md](docs/SECURITY.md)):** Sıfır `eval()`, magic-byte MIME & path-traversal doğrulaması, prompt-injection veri izolasyonu, yalnızca doğrulanmış `TRUSTED_MODEL_IDS` yükleme, oturum izolasyonu ve otomatik CI gizli anahtar taraması.
- **Bilinen Kısıtlamalar:**
  - Yerel GPU'suz (CPU / `< 10 GB VRAM`) ortamlarda 8B/14B dil modelleri ve VLM/SDXL ağırlıkları belleğe zorlanmaz; yalnızca canlı CUDA GPU (Colab L4/A100/T4) üzerinde çalışır.
  - Taranmış (metin katmanı olmayan) görüntü PDF'leri için yerleşik Tesseract OCR yerine **Görsel İnceleme (`Qwen2-VL-7B`)** kullanılmalıdır.
  - `BİLGE-Ground Check` skoru anlamsal + sözcüksel örtüşmeye dayanır; istatistiksel doğruluk olasılığı olarak yorumlanmamalıdır.
  - `1–3 sn` hızlı sohbet gecikmesi yalnızca model önceden GPU'ya yüklü olduğunda hedeflenir; soğuk model yükleme süresi donanıma ve ağ hızına bağlıdır.
- **Sık Sorulan Sorular:** OOM kurtarma, `HF_TOKEN` ekleme, bozuk PDF ve web erişimi konuları için **[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)** sayfasına bakın.

## Katkı Rehberi & Lisans

Katkıda bulunmadan önce:
1. Yeni özellikleri `bilgem_core/` içinde tek sorumluluklu modüller olarak geliştirin.
2. İlgili birim testlerini `tests/` altında ekleyip `pytest` ile çalıştırın.
3. Notebook değişikliği yaptıysanız çıktıları temizleyin (`outputs: []`, `execution_count: null`) ve gizli anahtar sızıntısı olmadığını doğrulayın.

Bu projenin kaynak kodu **[Apache License 2.0](LICENSE)** ile lisanslanmıştır (üçüncü parti model ağırlıkları kendi lisans koşullarına tabidir).

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

<div align="center">
<img src="assets/bilgem-logo.svg" alt="BİLGEM AI Monogram" width="42" /><br />
<sub>© 2026 <a href="https://github.com/58yusuf58">@58yusuf58</a> · Apache License 2.0 · <a href="#top">↑ Başa Dön</a></sub>
</div>
