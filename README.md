<a id="top"></a>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bilgem-banner-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/bilgem-banner-light.svg" />
  <img src="assets/bilgem-banner-dark.svg" alt="BİLGEM AI Banner" width="100%" />
</picture>

<br />
<br />

**BİLGEM AI**, TÜBİTAK BİLGEM'in [`Bilge-embedding-1B`](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) modelini merkezi anlamsal yönlendirici, hibrit RAG (Semantik + Okapi BM25) ve **BİLGE-Ground Check** kaynak doğrulama motoru olarak kullanan; Türkçe sohbet, belge analizi, kodlama, web araştırması, görsel inceleme ve görsel üretmeyi tek bir **FastAPI + Pro Web Arayüzü + Cloudflare Tunnel** platformunda birleştiren açık kaynaklı hibrit yapay zekâ uygulamasıdır.

<br />

<a href="https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/bilgem_v1.ipynb">
  <img src="assets/colab-launch-btn.svg" alt="Open in Google Colab (bilgem_v1.ipynb)" width="460" />
</a>

<br />

<p>
  <img src="https://img.shields.io/badge/Python-3.11+-2FA89B?style=flat-square&labelColor=141211&logo=python&logoColor=ECE8E3" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/FastAPI-SSE%20%2B%20Pro%20UI-C87D55?style=flat-square&labelColor=141211&logo=fastapi&logoColor=ECE8E3" alt="FastAPI" />
  <img src="https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-2FA89B?style=flat-square&labelColor=141211&logo=pytorch&logoColor=ECE8E3" alt="PyTorch" />
  <img src="https://img.shields.io/badge/T%C3%9CB%C4%B0TAK%20B%C4%B0LGE-Bilge--1B%20RAG-C87D55?style=flat-square&labelColor=141211" alt="TÜBİTAK BİLGE" />
  <a href="https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/bilgem_v1.ipynb">
    <img src="https://img.shields.io/badge/Google%20Colab-L4%20%7C%20A100%20%7C%20T4-F9AB00?style=flat-square&labelColor=141211&logo=googlecolab&logoColor=ECE8E3" alt="Google Colab" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache%202.0-2FA89B?style=flat-square&labelColor=141211" alt="Apache 2.0" />
  </a>
</p>

</div>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Sistem Mimarisi

<div align="center">
  <img src="assets/architecture.png" alt="BİLGEM AI Sistem Mimarisi" width="100%" />
</div>

```mermaid
flowchart LR
    U["Kullanıcı Tarayıcısı\n(Pro Bakır & 4 Tema SPA)"] --> CF["Cloudflare Quick Tunnel\n(trycloudflare.com)"]
    CF --> API["FastAPI + Uvicorn\n(SSE Akışı · /api/stop · /api/upload)"]
    API --> R["TÜBİTAK BİLGE-1B\n9 Sınıflı Merkez Yönlendirici"]
    R --> C["Sohbet & Kodlama\n(Fast-Path / Thinking Effort)"]
    R --> RAG["Hibrit RAG\n(Semantik + Okapi BM25)"]
    R --> V["Görsel Üretme & İnceleme\n(OOM & Dtype Korumalı)"]
    R --> T["Deterministik Araçlar\n(AST+SymPy · TR Saat · Web)"]
    RAG --> GC["BİLGE-Ground Check\n(İddia Bazlı Kaynak Doğrulama)"]
    C --> OUT["Canlı SSE Yanıtı"]
    GC --> OUT
    V --> OUT
    T --> OUT
```

Ayrıntılı teknik mimari için **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** dosyasını inceleyin.

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## 7 Çalışma Modu & Pro Web Arayüzü

| Mod | Amaç & Yetenek | Düşünme & Doğrulama |
| :--- | :--- | :--- |
| **Otomatik** | 9 sınıflı BİLGE semantik yönlendirici en uygun yolu otomatik seçer | Güven eşiği korumalı çoklu niyet tespiti |
| **Hızlı Sohbet** | Düşük gecikmeli, akıcı ve doğal Türkçe sohbet | `Fast-Path`: `enable_thinking=False`, `256` token |
| **Araştırma** | Hibrit belge RAG + isteğe bağlı web taraması + yapılandırılmış analiz | `High` (`2048` tok) + **BİLGE-Ground Check** |
| **Kodlama** | Temiz kod üretimi, hata ayıklama, refactoring ve birim test | `High` (`2048` tok) + Python `ast.parse` doğrulaması |
| **Belge** | Yalnızca yüklenen PDF/DOCX/TXT/MD/CSV belgelerine dayalı yanıt | Sayfa atfı + Ground Check; belge dışı bilgi üretmez |
| **Görsel Üret** | Türkçe istemden yüksek detaylı görsel üretimi ve indirme | L4/T4 OOM ön temizlik + tek tip `BF16`/`FP16` + VAE slicing |
| **Görsel İncele** | Yüklenen PNG/JPG/WEBP görsellerde OCR, nesne ve sahne analizi | Tekrar önleyici parametreler + izole oturum depolaması |

**Pro Web Arayüzü Özellikleri (`bilgem_core/web/`):**
- **Güncel Bilgi Erişimi (API Anahtarsız):** Her LLM çağrısının başına canlı Türkiye tarih/saati (`Europe/Istanbul`) otomatik enjekte edilir; `bugün`, `güncel`, `son dakika`, `şu an`, `kaç tl`, `hava durumu`, `2026`, `haber` tetikleyicileri veya araştırma/web rotasında `ddgs` + Türkçe Wikipedia üzerinden 4–5 güncel sonuç çekilip yanıt altında tıklanabilir kaynak bağlantılarıyla sunulur.
- **Çift Katmanlı Sohbet Hafızası (`DualLayerMemory`):** Oturum bazlı son **10 mesaj** doğrudan modele iletilir; 10 mesajdan eski turlar `Bilge-embedding-1B` ile vektörleştirilerek saklanır ve kosinüs benzerliği `>= 0.45` olan en alakalı 2–3 eski konuşma `[Önceki Sohbetten Hatırlananlar]` olarak geri çağrılır (toplam girdi bağlamı L4 VRAM güvenliği için en fazla **4096 token** ile sınırlıdır; *Yeni Sohbet* oturum belleğini tamamen sıfırlar).
- **Sade & Markalı Deneyim:** Yalnızca **BİLGEM AI** kimliği; üst ince durum barı, tek kutu akıllı mesaj çubuğu, sürükle-bırak **📎 Ataş** yükleyici ve gerçek GPU **Durdur** (`AbortController` + `/api/stop` + `StoppingCriteria`).
- **⚙️ Ayarlar Paneli (`localStorage`):** **Pro Bakır & Obsidyen** (varsayılan), **Gece Safiri**, **Zümrüt Koyu**, **Minimal Açık** temaları; harici MP3 gerektirmeyen **Web Audio API** bildirim sesi; arka plan sekmesinde masaüstü bildirimi (`Notification API`); yazı boyutu, RAG eşiği ve tek tıkla **VRAM Temizle**.
- **Zengin Markdown & Akordeon:** `marked.js` + `highlight.js` + her kod bloğunda **Kopyala**, canlı süreli `<think>` akordeonu (`🧠 3.4 sn düşünüldü`), akıllı otomatik kaydırma ve **BİLGE-Ground Check** güven rozeti.

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Donanım (A100-80GB Multi-Expert / A100-40GB / L4 / T4) Uyumluluk Tablosu

`HardwareManager` çalışma anında gerçek GPU belleğini (`torch.cuda.mem_get_info`), `BF16`/`TF32` desteğini ve sistem RAM'ini ölçerek **Çok-Uzmanlı (Multi-Expert)** donanım profilini otomatik seçer ([docs/HARDWARE.md](docs/HARDWARE.md)):

| Profil | Hedef Donanım | Merkez & Akıl Yürütme Uzmanları | Türkçe Uzman & Çoklu-Ortam | VRAM Politikası |
| :--- | :--- | :--- | :--- | :--- |
| **`A100_80GB_ULTRA`** *(Hedef Multi-Expert)* | NVIDIA A100 80GB / H100 (`>= 60 GB`) | `Bilge-embedding-1B` (BF16, ~2.4 GB) + `Qwen3-32B` (4-bit NF4, ~20.5 GB, `16K` ctx) | **`Trendyol-LLM-8B-T1`** (Native BF16, ~16.0 GB) + `Qwen2-VL-7B` (4-bit, `768px`, ~6.5 GB) + `SDXL-Turbo` (BF16, 4 adım, ~7.0 GB) | **5 uzman sıcak VRAM'de (~52.4 / 80 GB, sıfır swap)** |
| **`A100_40GB`** | NVIDIA A100 40GB (`35–60 GB`) | `Bilge-embedding-1B` + `Qwen3-32B` (4-bit NF4, `12K` ctx) | Talep üzerine `Qwen2-VL-7B` (`768px`) & `SDXL-Turbo` (`768px`, 4 adım) | Kontrollü eşzamanlı (`3.0 GB` güvenlik payı) |
| **`L4_PRO`** | NVIDIA L4 24GB (`20–35 GB`) | `Bilge-embedding-1B` + `Qwen3-14B` (4-bit NF4, `8K` ctx) | Talep üzerine `Qwen2-VL-7B` (`768px`) & `SDXL-Turbo` (`768px`, 4 adım) | Görsel üretim öncesi LLM/VLM tam temizlik |
| **`T4_ECO`** | NVIDIA T4 16GB (`10–20 GB`) | `Bilge-embedding-1B` + `Trendyol-LLM-8B-T1` (4-bit) / `Qwen3-8B` fallback (`4K` ctx) | `Qwen2-VL-7B` (`512px`) + `SDXL-Turbo` (`float16`, `512px`, 4 adım) | Agresif `del` + GC + `ipc_collect()` swap |
| **`CPU_FALLBACK`** | GPU yok / `< 10 GB` | Zorla yüklenmez | Yüklenmez | Router, Hibrit RAG, Ground Check, AST+SymPy çalışır |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Görsel Çıktı & Analiz Örnekleri

| Üretilen Görsel Örneği | İncelenen Görsel Örneği (OCR & Analiz) |
| :---: | :---: |
| ![Üretilen Görsel Örneği](assets/uretilen_gorsel.png)<br />**Üretilen Görsel Örneği** (`assets/uretilen_gorsel.png`) | ![İncelenen Görsel Örneği](assets/incelenen_gorsel.png)<br />**İncelenen Görsel Örneği** (`assets/incelenen_gorsel.png`) |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Test Raporu & Doğrulama

Tüm 12 senaryonun gerçek girdi/çıktı sonuçları, 9 sınıflı yönlendirici metrikleri, örnek belge testi ([`tests/ornek_belge.txt`](tests/ornek_belge.txt)) ve görsel doğrulama çıktıları için:

👉 **[tests/bilgem_test_raporu.md](tests/bilgem_test_raporu.md)**

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Kurulum & Çalıştırma

### 1. Google Colab (Tek Tıkla — Önerilen)
1. Üstteki **Open in Colab** butonundan [`bilgem_v1.ipynb`](bilgem_v1.ipynb) defterini açın.
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir** menüsünden **L4 GPU** (önerilen), **A100 GPU** veya ücretsiz **T4 GPU** seçin.
3. Colab **Secrets** bölümüne `HF_TOKEN` ekleyin (ekli değilse Hugging Face Giriş Hücresi etkileşimli `login()` kutusu açar).
4. **Tümünü çalıştır** seçeneğine basın; FastAPI + Uvicorn başlar, `cloudflared` sessizce indirilir ve tıklanabilir `https://....trycloudflare.com` bağlantısı ekranda açılır.

### 2. Yerel Kurulum & Testler

```bash
git clone https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL.git
cd Yapay_zeka_uygulamalar-_BL237_FINAL
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1 | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Yerel FastAPI Pro Web Arayüzünü başlat (http://127.0.0.1:8000)
uvicorn bilgem_core.server:app --host 127.0.0.1 --port 8000

# Tüm otomatik testleri çalıştır
pytest -v tests/
```

<details>
<summary><strong>Proje Klasör Yapısı</strong></summary>

```text
Yapay_zeka_uygulamalar-_BL237_FINAL/
├── bilgem_v1.ipynb                          # Ana Google Colab FastAPI + Cloudflare Tunnel defteri
├── README.md
├── requirements.txt
├── CHANGELOG.md
├── LICENSE
├── .env.example
├── .gitignore
├── bilgem_core/                             # Modüler çekirdek mimari + Pro Web UI
│   ├── __init__.py
│   ├── schemas.py                           # Pydantic v2 doğrulamalı veri modelleri
│   ├── hardware.py                          # HardwareManager & thread-safe ModelManager (L4/A100/T4/CPU)
│   ├── router.py                            # 9 sınıflı BİLGE-1B semantik yönlendirici
│   ├── rag.py                               # DocumentProcessor + Okapi BM25 + HybridRAGPipeline
│   ├── ground_check.py                      # İddia bazlı BİLGE-Ground Check doğrulayıcı
│   ├── tools.py                             # AST+SymPy safe_math, Europe/Istanbul DateTime, WebResearch
│   ├── modes.py                             # 7 çalışma modu, düşünme ağırlığı, <think> ayrıştırıcı, AST kontrolü
│   ├── session.py                           # Oturum izolasyonu (LRU) & TelemetryTracker
│   ├── engine.py                            # BilgemPlatform (SSE streaming, SDXL OOM/dtype koruması, iptal)
│   ├── server.py                            # FastAPI + Uvicorn + SSE + Cloudflare Quick Tunnel sunucusu
│   └── web/                                 # Tek Sayfa Pro Web Arayüzü (index.html, styles.css, app.js)
├── assets/
│   ├── uretilen_gorsel.png                  # Üretilen görsel örneği
│   ├── incelenen_gorsel.png                 # İncelenen görsel (OCR/analiz) örneği
│   ├── architecture.png                     # Sistem mimarisi diyagramı
│   ├── bilgem-banner-dark.svg               # Koyu tema README banner
│   ├── bilgem-banner-light.svg              # Açık tema README banner
│   ├── bilgem-logo.svg                      # Geometrik BİLGEM AI monogramı
│   ├── colab-launch-btn.svg                 # Colab başlatma butonu
│   ├── divider.svg                          # Minimalist bölüm ayırıcı
│   ├── social-preview.png                   # Sosyal medya paylaşım kapağı
│   └── screenshots/                         # Arayüz önizleme görüntüleri
├── docs/
│   ├── ARCHITECTURE.md
│   ├── HARDWARE.md
│   ├── INSTALLATION.md
│   ├── SECURITY.md
│   └── TROUBLESHOOTING.md
├── tests/
│   ├── bilgem_test_raporu.md                # 12 senaryolu ayrıntılı test raporu
│   ├── ornek_belge.txt                      # Örnek Türkçe RAG/Ground Check referans belgesi
│   ├── test_router.py
│   ├── test_rag.py
│   ├── test_ground_check.py
│   ├── test_memory.py
│   ├── test_hardware.py
│   ├── test_math.py
│   ├── test_ui.py
│   └── test_server.py
└── .github/workflows/
    ├── notebook-validation.yml              # Notebook JSON/AST + pytest + güvenlik CI
    └── ci.yml                               # Sözdizimi, varlık, bağlantı ve gizlilik CI
```

</details>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Güvenlik & Lisans

- **Güvenlik ([docs/SECURITY.md](docs/SECURITY.md)):** Sıfır `eval()`, magic-byte MIME & path-traversal doğrulaması, prompt-injection veri izolasyonu, doğrulanmış model beyaz listesi, oturum izolasyonu ve CI gizli anahtar taraması (**0 sızıntı**).
- **Lisans:** Kaynak kod **[Apache License 2.0](LICENSE)** ile lisanslanmıştır; üçüncü parti açık ağırlıklı modeller kendi lisans koşullarına tabidir.

<div align="center">
<img src="assets/bilgem-logo.svg" alt="BİLGEM AI Monogram" width="42" /><br />
<sub>© 2026 <a href="https://github.com/58yusuf58">@58yusuf58</a> · Apache License 2.0 · <a href="#top">↑ Başa Dön</a></sub>
</div>
