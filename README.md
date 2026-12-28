<a id="top"></a>

<div align="center">

<img src="assets/hero_banner.svg" alt="BİLGEM AI — Türkçe Multimodal Yapay Zekâ Asistanı" width="100%" />

<br /><br />

<p>
  <img src="assets/badges/python.svg" alt="Python 3.11+" />
  <img src="assets/badges/pytorch.svg" alt="PyTorch CUDA BF16 FP16" />
  <img src="assets/badges/fastapi.svg" alt="FastAPI Async SSE" />
  <img src="assets/badges/bilge.svg" alt="Bilge-embedding-1B" />
  <img src="assets/badges/pytest.svg" alt="Pytest" />
  <a href="LICENSE"><img src="assets/badges/license.svg" alt="Apache License 2.0" /></a>
</p>

<p>
  <a href="https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/bilgem_v1.ipynb">
    <img src="assets/badges/colab.svg" alt="Google Colab'da Aç — bilgem_v1.ipynb" />
  </a>
</p>

<p>
  <a href="#kurulum"><strong>Kurulum &amp; GPU</strong></a> &nbsp;•&nbsp;
  <a href="#donanım-profilleri"><strong>Donanım Profilleri</strong></a> &nbsp;•&nbsp;
  <a href="#özellikler"><strong>Özellikler</strong></a> &nbsp;•&nbsp;
  <a href="#mimari"><strong>Mimari</strong></a> &nbsp;•&nbsp;
  <a href="#ekran-görüntüleri"><strong>Ekran Görüntüleri</strong></a>
</p>

</div>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Proje Ne Yapar?

**BİLGEM AI** (`bilgem_core` **v5.5.0**), 5 karar katmanının tamamında zorunlu `BILGEM-AI/Bilge-embedding-1B` embedding modelini kullanan, FastAPI tabanlı açık kaynaklı Türkçe yapay zekâ uygulamasıdır. **Bilge ile geliştirilmiştir** ([`bilge.gov.tr/license`](https://bilge.gov.tr/license)).

> **Mevcut Odak (Aşama 1 — NVIDIA T4 · ~15 GB VRAM):** Hızlı açılan, kararlı ve yüksek doğruluklu temel Türkçe sohbet + hafif RAG sürümü (`Bilge-embedding-1B` FP16 + `Bilge-9B-Instruct Q4_K_M` / `Qwen3-8B 4-bit` yedek). `L4` ve `A100` profilleri kodda korunmuştur ve sonraki doğrulama aşamalarında test edilecektir.

<a id="kurulum"></a>
## Kurulum ve Çalıştırma

### Google Colab (Aşama 1 — NVIDIA T4)

1. [`bilgem_v1.ipynb`](bilgem_v1.ipynb) defterini üstteki **Colab'da Aç** düğmesiyle açın.
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir** menüsünden **NVIDIA T4 (15 GB)** seçin *(sonraki aşamalar / çok-modlu görsel modlar için: **NVIDIA L4 24 GB** veya **A100 40/80 GB**)*.
3. Colab **Secrets** bölümüne `HF_TOKEN` ekleyin (`BILGEM-AI/Bilge-embedding-1B` kısıtlı erişimli olduğu için Hugging Face model sayfasından erişim izni onaylanmalıdır).
4. **Çalışma zamanı → Tümünü çalıştır** başlatın; `WARMUP_ON_START = True` ile aktif T4 modeli sunucu açılırken arka planda ısınır ve üretilen `https://....trycloudflare.com` adresinden web arayüzüne erişilir.

### T4 (~15 GB VRAM) Aktif Yapılandırma ve Sınırları

- **Zorunlu Embedding (`BILGEM-AI/Bilge-embedding-1B`):** T4'te boş VRAM yeterliyse (`>= 13.1 GB` başlangıç boşluğu) **GPU FP16 (~2.3 GB)**, boş bellek darsa otomatik **CPU `float32`** yedeğinde 5 karar katmanında çalışır.
- **Çift Seçenekli T4 Sohbet LLM (`T4_LLM_PRESET`):**
  - **Preset A (`bilge_9b_q4`, varsayılan — Tam BİLGEM):** `merterbak/Kivilcim-Bilge-9B-Instruct-TR-GGUF` (`Kivilcim-Bilge-9B-Instruct-TR-Q4_K_M.gguf`, `5.15 GiB`, lisans `bilge-community-1.0`, ChatML, `repeat_penalty=1.0`, `temperature=0.6`, `llama-cpp-python` hazır CUDA wheel).
  - **Preset B (`qwen3_8b_4bit`, güvenli yedek & A/B tabanı):** `unsloth/Qwen3-8B-bnb-4bit` (`Hızlı Sohbet`'te `<think>` kapalı). Preset A yüklenemezse çökmeden otomatik Preset B'ye geçilir.
- **T4'te Kapalı Özellikler:** **Görsel Üret** (`SDXL`) ve **Görsel İncele** (`Qwen2-VL-7B`) T4 profilinde kapalıdır; çağrıldığında çökme yerine net Türkçe `L4+` uyarısı döner.
- **12 Soruluk T4 Doğruluk & Hız Kıyaslaması:** Colab'da `RUN_T4_BILGEM_BENCHMARK = True` veya `python tests/t4_bilgem_benchmark.py --preset both` ile Preset A ve Preset B aynı 12 soruda karşılaştırılabilir.

<a id="donanım-profilleri"></a>
### Donanım Profilleri

`HardwareManager` ([`bilgem_core/hardware.py`](bilgem_core/hardware.py)), gerçek boş VRAM'i `torch.cuda.mem_get_info` ile ölçer ve yetersiz bellekte otomatik alt profile geçer ([docs/HARDWARE.md](docs/HARDWARE.md)):

| Profil | Donanım &amp; VRAM | Birincil LLM | Durum &amp; Desteklenen Kullanım |
| :--- | :--- | :--- | :--- |
| **`T4_ECO` (Aşama 1 Aktif)** | NVIDIA T4 (15 GB) | `Kivilcim-Bilge-9B-Instruct-TR-Q4_K_M.gguf` *(yedek: `Qwen3-8B-bnb-4bit`)* | **Aktif odak:** Türkçe sohbet, kodlama, hafif RAG (`Bilge-1B` FP16/CPU). **Görsel Üret ve Görsel İncele kapalıdır (`L4+`).** |
| **`L4_PRO` (Sonraki Aşama)** | NVIDIA L4 (24 GB) | `unsloth/Qwen3-14B-bnb-4bit` | Dengeli 14B sohbet, belge (RAG), görsel inceleme (`Qwen2-VL-7B`) ve `SDXL-Turbo` görsel üretme. |
| **`A100_40GB` (Sonraki Aşama)** | NVIDIA A100 (40 GB) | `unsloth/Qwen3-32B-bnb-4bit` | Yüksek performanslı 32B metin/kodlama (~19–25 GB VRAM, sığmazsa 14B/8B fallback) ve `SDXL-Base 1.0`. |
| **`A100_80GB_ULTRA` (Sonraki Aşama)** | NVIDIA A100 (80 GB) / H100 | `unsloth/Qwen3-32B-bnb-4bit` + `Trendyol/Trendyol-LLM-8B-T1` | Tüm uzman modeller eşzamanlı sıcak VRAM'de tutulur. |
| **`CPU_FALLBACK`** | GPU yok veya `< 3.5 GB` | Ağır LLM yüklenmez | Yerel geliştirme, web arayüzü, RAG, yönlendirici ve testler CPU'da çalışır. |

<details>
<summary><strong>Yerel Kurulum (CPU) ve Temel Komutlar</strong></summary>

<br />

```bash
git clone https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL.git
cd Yapay_zeka_uygulamalar-_BL237_FINAL

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -r requirements.txt

pytest -v tests/
python tests/run_full_audit.py
python tests/stress_test.py

# Yerel FastAPI sunucusu (http://127.0.0.1:8000)
uvicorn bilgem_core.server:app --host 127.0.0.1 --port 8000
```

</details>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

<a id="özellikler"></a>
## Özellikler

- **Sohbet ve Yönlendirme (`bilgem_core/router.py`, `session.py`, `engine.py`):** `Bilge-embedding-1B` ile 9 sınıflı niyet yönlendirme, delta SSE akışı, CJK karakter filtresi ve çift katmanlı sohbet hafızası.
- **Belge Analizi ve Kod Kontrolü (`bilgem_core/rag.py`, `ground_check.py`, `modes.py`):** `PDF`, `DOCX`, `TXT`, `MD`, `CSV` üzerinde hibrit arama (%65 semantik + %35 Okapi BM25), sayfa atfı, Ground Check doğrulaması ve Python AST sözdizimi kontrolü.
- **Görsel İnceleme / OCR (`bilgem_core/server.py`, `engine.py`):** `PNG`, `JPG`, `WEBP` görsellerde `Qwen/Qwen2-VL-7B-Instruct` ile içerik ve OCR analizi *(T4'te kapalıdır; en az L4 gerekir)*.
- **Görsel Üretme (`bilgem_core/modes.py`, `engine.py`):** `stabilityai/sdxl-turbo` (L4) veya `stabilityai/stable-diffusion-xl-base-1.0` (A100) ile PNG üretimi *(T4'te kapalıdır; en az L4 gerekir)*.

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

<a id="mimari"></a>
## Mimari (5 Katmanlı BİLGE Akışı)

| Katman | Görev | Modül | Ne Yapar? |
| :---: | :--- | :--- | :--- |
| **1** | **Niyet Yönlendirici** | [`bilgem_core/router.py`](bilgem_core/router.py) | Mesajı 9 görev sınıfıyla kosinüs benzerliği üzerinden eşleştirir. |
| **2** | **Hibrit RAG** | [`bilgem_core/rag.py`](bilgem_core/rag.py) | Belgelerde %65 `Bilge-1B` + %35 BM25 ile sayfa atıflı arama yapar. |
| **3** | **Çift Katmanlı Hafıza** | [`bilgem_core/session.py`](bilgem_core/session.py) | Son 10 mesajı aktif pencerede, eskileri CPU vektör arşivinde (`>= 0.45`) saklar. |
| **4** | **Web Benzerlik Kapısı** | [`bilgem_core/engine.py`](bilgem_core/engine.py) | Web sonuçlarında `< 0.45` benzerlikli alakasız kayıtları eler. |
| **5** | **Kaynak Doğrulama** | [`bilgem_core/ground_check.py`](bilgem_core/ground_check.py) | Yanıt iddialarını kaynaklarla %55 anlamsal + %45 sözcüksel puanlar. |

### Klasör Yapısı

```text
Yapay_zeka_uygulamalar-_BL237_FINAL/
├── bilgem_v1.ipynb          # Google Colab kurulum ve çalıştırma defteri
├── README.md                # Proje özeti ve kurulum rehberi
├── requirements.txt         # Python bağımlılıkları
├── CHANGELOG.md             # Sürüm geçmişi
├── LICENSE                  # Apache License 2.0
├── bilgem_core/             # Çekirdek paket (hardware, engine, router, rag, ground_check, modes, session, tools, server, web/)
├── docs/                    # Mimari, donanım, kurulum, güvenlik ve sorun giderme belgeleri
├── tests/                   # Birim, denetim, stres ve GPU kıyaslama testleri
├── screenshots/             # Uygulama ekran görüntüleri
├── assets/                  # SVG rozetler, logo ve mimari diyagram
└── .github/workflows/       # Otomatik CI doğrulama ve güvenlik taramaları
```

Belgeler: **[Mimari](docs/ARCHITECTURE.md)** · **[Donanım & VRAM](docs/HARDWARE.md)** · **[Kurulum](docs/INSTALLATION.md)** · **[Güvenlik](docs/SECURITY.md)** · **[Sorun Giderme](docs/TROUBLESHOOTING.md)**

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

<a id="ekran-görüntüleri"></a>
## Ekran Görüntüleri

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="screenshots/01_bilge_rag_sohbet.png" alt="BİLGE Yönlendirme ve RAG Sohbet" width="100%" /><br />
      <strong>1. Yönlendirme ve RAG Sohbet</strong>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="screenshots/02_gorsel_olustur.png" alt="Görsel Oluşturma Ekranı" width="100%" /><br />
      <strong>2. Görsel Oluşturma (L4 / A100)</strong>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="screenshots/03_gorsel_incele.png" alt="Görsel İnceleme ve OCR" width="100%" /><br />
      <strong>3. Görsel İnceleme ve OCR</strong>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="screenshots/04_belge_incele.png" alt="PDF Belge İnceleme ve Ground Check" width="100%" /><br />
      <strong>4. PDF Belge İnceleme ve Ground Check</strong>
    </td>
  </tr>
</table>

<p align="center">
  <img src="assets/architecture.png" alt="BİLGEM AI Sistem Mimarisi" width="100%" /><br />
  <strong>Sistem Mimarisi</strong>
</p>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

<div align="center">
  <img src="assets/bilgem-logo.svg" alt="BİLGEM AI" width="28" /><br />
  <strong>BİLGEM AI · Core 5.5.0</strong><br />
  <sub>
    Bilge ile geliştirilmiştir (<a href="https://bilge.gov.tr/license">bilge.gov.tr/license</a>) &nbsp;·&nbsp;
    <a href="https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL">GitHub Deposu</a> &nbsp;·&nbsp;
    <a href="LICENSE">Apache License 2.0</a> &nbsp;·&nbsp;
    <a href="docs/SECURITY.md">Güvenlik Politikası</a> &nbsp;·&nbsp;
    <a href="#top">Başa Dön ↑</a>
  </sub>
</div>
