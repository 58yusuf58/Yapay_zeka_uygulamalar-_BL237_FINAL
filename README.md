<a id="top"></a>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bilgem-banner-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/bilgem-banner-light.svg" />
  <img src="assets/bilgem-banner-dark.svg" alt="BİLGEM AI · Pro Banner" width="100%" />
</picture>

<br />

<h1>BİLGEM AI · Pro</h1>

<p>
  <strong>TÜBİTAK BİLGEM <code>Bilge-embedding-1B</code> Merkezli · Çok-Uzmanlı (Multi-Expert) Hibrit Yapay Zekâ Platformu</strong><br />
  Akıllı 9 Sınıflı Yönlendirme · Hibrit RAG &amp; BİLGE-Ground Check · A100-80GB Sıcak Multi-Expert · Akıcı SSE Web Arayüzü
</p>

<br />

<a href="https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/bilgem_v1.ipynb">
  <img src="assets/colab-launch-btn.svg" alt="Open in Google Colab (bilgem_v1.ipynb)" width="440" />
</a>

<br /><br />

<p>
  <img src="https://img.shields.io/badge/Python-3.11+-2FA89B?style=flat-square&labelColor=141211&logo=python&logoColor=ECE8E3" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/PyTorch-BF16%20%7C%20CUDA-EE4C2C?style=flat-square&labelColor=141211&logo=pytorch&logoColor=ECE8E3" alt="PyTorch" />
  <img src="https://img.shields.io/badge/FastAPI-Live%20SSE-C87D55?style=flat-square&labelColor=141211&logo=fastapi&logoColor=ECE8E3" alt="FastAPI SSE" />
  <img src="https://img.shields.io/badge/T%C3%9CB%C4%B0TAK%20B%C4%B0LGE-Bilge--1B%20Merkez-C87D55?style=flat-square&labelColor=141211" alt="TÜBİTAK BİLGE" />
  <img src="https://img.shields.io/badge/Cloudflare-Quick%20Tunnel-F38020?style=flat-square&labelColor=141211&logo=cloudflare&logoColor=ECE8E3" alt="Cloudflare Tunnel" />
  <img src="https://img.shields.io/badge/CUDA-A100%20%7C%20L4%20%7C%20T4-76B900?style=flat-square&labelColor=141211&logo=nvidia&logoColor=ECE8E3" alt="CUDA A100 L4 T4" />
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache%202.0-2FA89B?style=flat-square&labelColor=141211" alt="Apache 2.0" />
  </a>
</p>

</div>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Sistem Mimarisi

```mermaid
flowchart LR
    U["Kullanıcı Tarayıcısı\n(Modern AI SPA · 4 Tema · TTS/STT)"] --> CF["Cloudflare Quick Tunnel\n(trycloudflare.com)"]
    CF --> API["FastAPI + Uvicorn\n(Akıcı SSE · /api/stop · /api/upload)"]
    API --> R["TÜBİTAK BİLGE-1B\nMerkez Router & Hibrit RAG\n(Semantik + BM25 + Hafıza)"]
    R --> TR["Türkçe Uzman\nTrendyol-LLM-8B-T1 (BF16)\nHızlı Sohbet · Kişisel/Tuzak"]
    R --> Q32["Derin Akıl & Kodlama\nQwen3-32B / 14B (SDPA)\nTürkçe Düşünme · AST Kontrol"]
    R --> VIS["Çoklu-Ortam Katmanı\nQwen2-VL-7B (OCR/Analiz)\nSDXL + Görsel Yönetmen"]
    R --> TOOL["Deterministik Araçlar\nAST+SymPy · TR Saat · Akıllı Web"]
    Q32 --> GC["BİLGE-Ground Check\n& CJK / Meta Koruması"]
    TR --> OUT["Anlık SSE Yanıt Akışı"]
    GC --> OUT
    VIS --> OUT
    TOOL --> OUT
```

<div align="center">
  <img src="assets/architecture.png" alt="BİLGEM AI Sistem Mimarisi" width="96%" />
</div>

> Ayrıntılı mimari tasarım, donanım karar ağaçları ve güvenlik katmanları için **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** ve **[docs/SECURITY.md](docs/SECURITY.md)** belgelerini inceleyin.

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Öne Çıkan Özellikler

- **🧠 Çok-Uzmanlı (Multi-Expert) A100-80GB Mimarisi:** `VRAM >= 60 GB` algılandığında 5 uzman eşzamanlı sıcak VRAM'de tutulur (~52.6 / 80 GB, **sıfır model değişim beklemesi**): `Bilge-embedding-1B` + `Qwen3-32B` (derin analiz/kodlama) + `Trendyol-LLM-8B-T1` (native BF16 Türkçe sohbet uzmanı) + `Qwen2-VL-7B` + `SDXL-Base 1.0`.
- **💬 Modern AI Web Arayüzü (ChatGPT / Gemini Düzeni):** Katlanabilir sohbet geçmişi kenar çubuğu (`localStorage` + backend `session_id` senkronlu), her balonda **Kopyala**, **↻ Yeniden Üret**, **🔊 Türkçe Sesli Oku (TTS)**, **✏️ Düzenle & Tekrar Gönder**, giriş çubuğunda **📎 Sürükle-Bırak Yükleyici**, **🎤 Türkçe Sesli Yazma (STT)** ve kısayollar (`Enter`, `Shift+Enter`, `Esc`, `Ctrl+K`).
- **⚙️ Sekmeli Ayarlar Paneli (`localStorage`):** 4 tema (**Pro Bakır & Obsidyen** varsayılan, **Gece Safiri**, **Zümrüt Koyu**, **Minimal Açık**), yazı boyutu, kalıcı **Özel Talimatlar**, **Temperature** (`0.0–1.2`), **Yanıt Uzunluğu**, **Konuşma Tonu**, Web Audio bildirim sesi, arka plan masaüstü bildirimi, **Markdown (`.md`) / JSON dışa aktarma** ve tek tıkla **VRAM Temizle**.
- **🎨 Karakter, Stil & Cinsiyet Kilitli Görsel Üretimi:** Arka planda sessiz **LLM Görsel Yönetmen**, karakter adıyla yetinmeyip somut fiziksel tarif + stil kilidi (dizi/film → `photorealistic, 85mm photograph`; anime → `2D anime key visual, cel shaded`) + cinsiyet kilidi + aktif `negative_prompt` (`guidance_scale > 0`) üretir; arayüzde yalnızca kullanıcının Türkçe istemi görünür.
- **🛡️ Sıfır CJK, Türkçe Düşünme & Akıllı Web Kapısı:** GPU `LogitsProcessor` + anlık akış filtresi `[\u4e00-\u9fff]` Çince sızıntısını %100 engeller; `<think>` süreci zorunlu Türkçe ve varsayılan kapalı `<details>` akordeonundadır; `"ben kimim"`, `"adım ne"`, `"selam"` gibi kişisel/tuzak sorular **Araştırma modunda bile** web/uzun düşünme çalıştırmadan Türkçe Uzman'a gider; `< 0.45` benzerlikli alakasız web sonuçları bağlama hiç alınmaz.
- **⚡ Sıfır Zombi VRAM & Bellek Sıkıştırma:** Tüm giriş noktalarında `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `device_map={"": 0}`, `SDPA`, `enable_vae_slicing()` + `enable_attention_slicing()`, iptal/hata/kapanışta `try...finally` tensör & `ipc_collect()` temizliği ve 4096 token kayan pencere + çift katmanlı BİLGE hafızası.

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Donanım Otomatik Ölçekleme Tablosu

`HardwareManager` gerçek GPU belleğini (`torch.cuda.mem_get_info`) ölçerek en uygun profili otomatik seçer ([docs/HARDWARE.md](docs/HARDWARE.md)):

| Profil | Hedef Donanım | Merkez & Akıl Yürütme | Türkçe Uzman & Çoklu-Ortam | VRAM Politikası |
| :--- | :--- | :--- | :--- | :--- |
| **`A100_80GB_ULTRA`** *(Hedef Multi-Expert)* | A100 80GB / H100 (`>= 60 GB`) | `Bilge-1B` (BF16) + `Qwen3-32B` (4-bit NF4, `16K` ctx) | **`Trendyol-LLM-8B-T1`** (Native BF16) + `Qwen2-VL-7B` (`768px`) + `SDXL-Base 1.0` (`DPMSolver`, 20 adım, `guidance=6.5`) | **5 uzman sıcak VRAM'de (~52.6 / 80 GB, sıfır swap)** |
| **`A100_40GB`** | A100 40GB (`35–60 GB`) | `Bilge-1B` + `Qwen3-32B` (4-bit NF4, `12K` ctx) | Talep üzerine `Qwen2-VL-7B` (`768px`) & `SDXL-Base 1.0` (`DPMSolver`, `guidance=6.5`) | Kontrollü eşzamanlı (`3.0 GB` pay) |
| **`L4_PRO`** | NVIDIA L4 24GB (`20–35 GB`) | `Bilge-1B` + `Qwen3-14B` (4-bit NF4, `8K` ctx) | Talep üzerine `Qwen2-VL-7B` (`768px`) & `SDXL-Turbo` (`768px`, 4 adım, `guidance=1.5`) | Görsel üretim öncesi LLM/VLM tam temizlik |
| **`T4_ECO`** | NVIDIA T4 16GB (`10–20 GB`) | `Bilge-1B` + `Trendyol-LLM-8B-T1` (4-bit) / `Qwen3-8B` fallback | `Qwen2-VL-7B` (`512px`) + `SDXL-Turbo` (`float16`, `512px`, 4 adım, `guidance=1.5`) | Agresif `del` + GC + `ipc_collect()` swap |
| **`CPU_FALLBACK`** | GPU yok / `< 10 GB` | Zorla yüklenmez | Yüklenmez | Router, Hibrit RAG, Ground Check, AST+SymPy çalışır |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## 7 Çalışma Modu

| Mod | Amaç & Yetenek | Uzman & Doğrulama |
| :--- | :--- | :--- |
| **Otomatik** | 9 sınıflı BİLGE semantik yönlendirici en uygun yolu seçer | Kişisel/tuzak soru istisnası + çoklu niyet tespiti |
| **Hızlı Sohbet** | 1–3 saniyede doğal, akıcı ve hatasız Türkçe sohbet | Türkçe Uzman (`Trendyol-LLM-8B-T1`), `Fast-Path` (`256` tok) |
| **Araştırma** | Hibrit RAG + BİLGE `>= 0.45` filtreli canlı web + derin analiz | `Qwen3-32B/14B` (`High`), Türkçe `<think>` + **BİLGE-Ground Check** |
| **Kodlama** | Temiz kod üretimi, hata ayıklama, refactoring ve birim test | `Qwen3-32B/14B` (`High`) + Python `ast.parse` sözdizimi kontrolü |
| **Belge** | Yalnızca yüklenen PDF/DOCX/TXT/MD/CSV belgelerine dayalı yanıt | Sayfa atfı + Ground Check; belge dışı uydurma yapmaz |
| **Görsel Üret** | Türkçe/İngilizce istemden yüksek kaliteli karakter/sahne üretimi | LLM Görsel Yönetmen + Stil/Cinsiyet Kilidi + Aktif `negative_prompt` |
| **Görsel İncele** | Yüklenen PNG/JPG/WEBP görsellerde OCR, nesne ve sahne analizi | `Qwen2-VL-7B` (`768px`) + izole oturum depolaması |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Görsel Vitrin Galerisi

### Arayüz Ekran Görüntüleri

| Genel Sohbet (Pro Bakır & Obsidyen) | Tema & Ayarlar Paneli |
| :---: | :---: |
| ![Genel Sohbet](assets/screenshots/01_genel_sohbet.png) | ![Tema ve Ayarlar](assets/screenshots/02_tema_ayarlari.png) |

| Belge RAG & Çift Katmanlı Hafıza | Kodlama & Canlı Önizleme | Minimal Açık Tema |
| :---: | :---: | :---: |
| ![Belge RAG ve Hafıza](assets/screenshots/03_belge_rag_hafiza.png) | ![Kodlama Önizleme](assets/screenshots/04_kodlama_onizleme.png) | ![Minimal Açık Tema](assets/screenshots/05_acik_tema_kagit.png) |

### Görsel Üretim & Görsel İnceleme Örnekleri

| Üretilen Görsel (`assets/uretilen_gorsel.png`) | İncelenen Görsel & OCR (`assets/incelenen_gorsel.png`) |
| :---: | :---: |
| ![Üretilen Görsel](assets/uretilen_gorsel.png) | ![İncelenen Görsel](assets/incelenen_gorsel.png) |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Stres Testi & Doğrulama Sonuçları

| Test Paketi | Sonuç | Kapsam |
| :--- | :---: | :--- |
| **[`tests/stress_test.py`](tests/stress_test.py)** | **5/5 PASS** | 24 ardışık tur + BİLGE uzun hafıza, 6 mod geçişi + VRAM swap, Patrick Jane / Natsuki Subaru / Spider-Man stil & cinsiyet kilidi, race condition + Abort + bozuk dosya + CJK/meta sıfır sızıntı, `tracemalloc` bellek sabitliği (`+0.04 MB`, `0` hayalet klasör) |
| **[`tests/run_full_audit.py`](tests/run_full_audit.py)** | **8/8 PASS** | Sözdizimi/AST/notebook, FastAPI SSE başlıkları & DOM `...` temizliği, Multi-Expert donanım & `expandable_segments:True`, `guidance_scale > 0` + negatif prompt, Türkçe düşünme & kapalı `<details>`, 0 CJK / 0 iç etiket, kişisel istisna, saf BİLGEM AI markası & JS `node --check` |
| **`pytest -v tests/`** | **28/28 PASS** | Router, Hibrit RAG, Ground Check, Çift Katmanlı Hafıza, Donanım/OOM, AST+SymPy, FastAPI SSE, Arayüz ve Notebook doğrulama |
| **[`tests/bilgem_test_raporu.md`](tests/bilgem_test_raporu.md)** | **Raporlandı** | 12 senaryolu ayrıntılı değerlendirme ve [`tests/ornek_belge.txt`](tests/ornek_belge.txt) referans belge çıktıları |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## 3 Adımda Hızlı Kurulum

### Google Colab (Önerilen — A100 / L4 / T4)
1. Üstteki **Open in Colab** butonundan **[`bilgem_v1.ipynb`](bilgem_v1.ipynb)** defterini açın ve **A100** (önerilen), **L4** veya **T4 GPU** seçin.
2. Colab **Secrets** bölümüne `HF_TOKEN` ekleyin (ekli değilse Hugging Face Giriş Hücresi etkileşimli giriş açar).
3. **Çalışma zamanı → Tümünü çalıştır** deyin ve oluşan `https://....trycloudflare.com` adresini açın.

### Yerel Kurulum & Testler

```bash
# 1. Depoyu klonla ve sanal ortam oluştur
git clone https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL.git
cd Yapay_zeka_uygulamalar-_BL237_FINAL
python -m venv .venv && pip install -r requirements.txt

# 2. Tüm doğrulama ve stres testlerini çalıştır
pytest -v tests/ && python tests/run_full_audit.py && python tests/stress_test.py

# 3. FastAPI Pro Web Arayüzünü başlat (http://127.0.0.1:8000)
uvicorn bilgem_core.server:app --host 127.0.0.1 --port 8000
```

<details>
<summary><strong>Proje Klasör Ağacı</strong></summary>

```text
Yapay_zeka_uygulamalar-_BL237_FINAL/
├── bilgem_v1.ipynb                  # Google Colab A100/L4/T4 FastAPI + Cloudflare Tunnel defteri
├── README.md
├── requirements.txt
├── CHANGELOG.md
├── LICENSE
├── .env.example
├── .gitignore
├── bilgem_core/                     # Modüler çekirdek mimari + Modern SPA Web Arayüzü
│   ├── __init__.py                  # PYTORCH_CUDA_ALLOC_CONF & paket giriş noktası
│   ├── schemas.py                   # Pydantic v2 veri sözleşmeleri
│   ├── hardware.py                  # HardwareManager & thread-safe Multi-Expert ModelManager
│   ├── router.py                    # 9 sınıflı BİLGE-1B yönlendirici + kişisel/tuzak istisnası
│   ├── rag.py                       # DocumentProcessor + Okapi BM25 + HybridRAGPipeline
│   ├── ground_check.py              # İddia bazlı BİLGE-Ground Check doğrulayıcı
│   ├── tools.py                     # AST+SymPy safe_math, Europe/Istanbul DateTime, WebResearch
│   ├── modes.py                     # 7 mod, Türkçe <think>, CJK/meta temizleyici, Görsel Yönetmen kilitleri
│   ├── session.py                   # Çift Katmanlı Hafıza (DualLayerMemory), LRU izolasyon & Telemetri
│   ├── engine.py                    # BilgemPlatform (Multi-Expert SSE, CJK LogitsProcessor, sıfır zombi VRAM)
│   ├── server.py                    # FastAPI + Uvicorn + SSE + Cloudflare Quick Tunnel sunucusu
│   └── web/                         # Modern SPA (index.html, styles.css, app.js)
├── assets/                          # Banner, logo, diyagram, ekran görüntüleri ve görsel örnekler
├── docs/                            # ARCHITECTURE, HARDWARE, INSTALLATION, SECURITY, TROUBLESHOOTING
├── tests/
│   ├── stress_test.py               # FAZ 1 — 5 senaryolu kapsamlı stres & bellek sızıntısı paketi
│   ├── run_full_audit.py            # 8 zorunlu çıkış kriteri tam otonom denetim betiği
│   ├── bilgem_test_raporu.md        # Ayrıntılı değerlendirme raporu
│   ├── ornek_belge.txt              # Referans Türkçe RAG belgesi
│   └── test_*.py                    # 28 birim ve entegrasyon testi
└── .github/workflows/               # CI sözdizimi, notebook, varlık, link ve gizlilik taramaları
```

</details>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Güvenlik & Lisans

- **Güvenlik ([docs/SECURITY.md](docs/SECURITY.md)):** Sıfır `eval()`, magic-byte MIME & path-traversal doğrulaması, prompt-injection izolasyonu, doğrulanmış model beyaz listesi, oturum izolasyonu ve CI gizli anahtar taraması (**0 sızıntı**).
- **Lisans:** Kaynak kod **[Apache License 2.0](LICENSE)** ile lisanslanmıştır; üçüncü parti açık ağırlıklı modeller kendi lisans koşullarına tabidir.

<div align="center">
<img src="assets/bilgem-logo.svg" alt="BİLGEM AI Monogram" width="42" /><br />
<sub>© 2026 <a href="https://github.com/58yusuf58">@58yusuf58</a> · Apache License 2.0 · <a href="#top">↑ Başa Dön</a></sub>
</div>
