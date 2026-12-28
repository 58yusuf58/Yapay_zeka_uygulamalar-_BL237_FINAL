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

<a id="kurulum"></a>
## Kurulum ve Çalıştırma

### Google Colab

**Önerilen GPU: NVIDIA L4 (24 GB).**
Opsiyonel yüksek performans için **NVIDIA A100 (40 GB / 80 GB)** seçilebilir. **NVIDIA T4 (15 GB)** yalnızca temel deneme ve düşük bellek testleri içindir.

1. [`bilgem_v1.ipynb`](bilgem_v1.ipynb) defterini üstteki **Colab'da Aç** düğmesiyle açın.
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir** menüsünden **NVIDIA L4 (24 GB) — Önerilen** seçin *(üst performans için opsiyonel: A100 40/80 GB; yalnızca temel sohbet testi için: T4)*.
3. Colab **Secrets** bölümüne `HF_TOKEN` ekleyin (`BILGEM-AI/Bilge-embedding-1B` kısıtlı erişimli olduğu için Hugging Face model sayfasından erişim onayı gerekir).
4. **Çalışma zamanı → Tümünü çalıştır** başlatın; kurulum sonunda açılan `https://....trycloudflare.com` bağlantısından arayüze girin.

### T4 (15 GB / ~14.6 GB VRAM) Sınırları

**T4'te yapılabilenler (temel işler):**
- Kısa ve basit Türkçe sohbet / metin soru-cevap (`unsloth/Qwen3-8B-bnb-4bit` düşük bellek profili ile)
- Arayüz, Cloudflare bağlantısı ve `BILGEM-AI/Bilge-embedding-1B` yönlendirme testi
- Küçük ve hafif metin/belge arama (RAG) denemeleri
- *Not:* İlk soğuk yükleme ve ilk yanıt uzundur (canlı testte ~230 sn / ~4 dk görülmüştür). Yanıt kalitesi L4 ve A100'e göre belirgin biçimde düşüktür.

**T4'te yapılamayanlar / önerilmeyenler:**
- **Görsel üretme (`Görsel Üret` / SDXL):** T4'te kullanılamaz / desteklenmez (yetersiz VRAM ve donanım). Görsel üretmek için en az **NVIDIA L4 (24 GB)** gerekir.
- Ağır çok-modlu işler, yüksek çözünürlüklü görsel inceleme/OCR, büyük çok sayfalı ağır belge analizleri ve yüksek kaliteli uzun akıl yürütme (`14B` / `32B`) işlemleri için yetersizdir.

<a id="donanım-profilleri"></a>
### Donanım Profilleri

`HardwareManager` ([`bilgem_core/hardware.py`](bilgem_core/hardware.py)), çalışma anında `torch.cuda.mem_get_info` ile gerçek boş VRAM'i ölçer ve yetersiz bellekte otomatik olarak alt profile düşer ([docs/HARDWARE.md](docs/HARDWARE.md)):

| Profil | Donanım &amp; VRAM | Birincil LLM (4-bit NF4) | Desteklenen Kullanım |
| :--- | :--- | :--- | :--- |
| **`L4_PRO` (Önerilen)** | NVIDIA L4 (24 GB) | `unsloth/Qwen3-14B-bnb-4bit` | Dengeli Türkçe sohbet, kodlama, belge (RAG), görsel inceleme (`Qwen2-VL-7B`) ve `SDXL-Turbo` görsel üretme. |
| **`A100_40GB`** | NVIDIA A100 (40 GB) | `unsloth/Qwen3-32B-bnb-4bit` | Opsiyonel yüksek performans; 32B metin/kodlama (~19–25 GB VRAM, sığmazsa otomatik 14B/8B geçişi) ve `SDXL-Base 1.0`. |
| **`A100_80GB_ULTRA`** | NVIDIA A100 (80 GB) / H100 | `unsloth/Qwen3-32B-bnb-4bit` + `Trendyol/Trendyol-LLM-8B-T1` | En üst seviye; tüm uzman modeller eşzamanlı bellekte hazır tutulur. |
| **`T4_ECO`** | NVIDIA T4 (15 GB) | `unsloth/Qwen3-8B-bnb-4bit` | **Görsel üretim desteklenmez; yalnızca temel metin/sohbet ve hafif test.** İlk yanıt ~230 sn sürebilir, kalite düşüktür. |
| **`CPU_FALLBACK`** | GPU yok veya `< 3.5 GB` | Ağır LLM yüklenmez | Yerel geliştirme, arayüz, RAG, yönlendirici ve testler CPU'da çalışır. |

<details>
<summary><strong>Yerel Kurulum (CPU) ve Test Komutları</strong></summary>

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

| Test Paketi | Kapsam | Sonuç |
| :--- | :--- | :---: |
| **`pytest -v tests/`** | Yönlendirici, Hibrit RAG, Ground Check, hafıza, donanım/OOM fallback, AST+SymPy, SSE, notebook doğrulama | **35 test (CI)** |
| **[`tests/run_full_audit.py`](tests/run_full_audit.py)** | Sözdizimi, FastAPI SSE, donanım profilleri, Türkçe `<think>` ve CJK temizliği | **8 / 8 PASS** |
| **[`tests/stress_test.py`](tests/stress_test.py)** | 24 ardışık tur, mod geçişleri, kilit/iptal ve bellek sızıntısı kontrolü | **5 / 5 PASS** |
| **[`tests/run_real_colab_benchmark.py`](tests/run_real_colab_benchmark.py)** | Gerçek GPU + `Bilge-embedding-1B` üzerinde erişim ve TTFT/VRAM ölçümü | **Colab GPU** |

</details>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

<a id="özellikler"></a>
## Özellikler

**BİLGEM AI**, `BILGEM-AI/Bilge-embedding-1B` modelini 5 karar katmanında kullanan açık kaynaklı Türkçe multimodal yapay zekâ uygulamasıdır.

- **Sohbet ve Yönlendirme (`bilgem_core/router.py`, `session.py`, `engine.py`):** 9 sınıflı niyet yönlendirici, delta SSE akışı, CJK karakter filtresi ve çift katmanlı sohbet hafızası.
- **Belge Analizi ve Kod Doğrulama (`bilgem_core/rag.py`, `ground_check.py`, `modes.py`):** `PDF`, `DOCX`, `TXT`, `MD`, `CSV` üzerinde hibrit arama (%65 anlamsal + %35 BM25), sayfa atfı, Ground Check doğrulama ve Python AST kontrolü.
- **Görsel İnceleme / OCR (`bilgem_core/server.py`, `engine.py`):** `PNG`, `JPG`, `WEBP` görsellerde `Qwen/Qwen2-VL-7B-Instruct` ile metin ve içerik analizi *(L4 / A100 önerilir)*.
- **Görsel Üretme (`bilgem_core/modes.py`, `engine.py`):** `stabilityai/sdxl-turbo` (L4) veya `stabilityai/stable-diffusion-xl-base-1.0` (A100) ile PNG görsel üretimi *(T4'te desteklenmez; en az L4 gerekir)*.

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

<a id="mimari"></a>
## Mimari (5 Katmanlı BİLGE Akışı)

| Katman | Görev | Modül | Ne Yapar? |
| :---: | :--- | :--- | :--- |
| **1** | **Niyet Yönlendirici** | [`bilgem_core/router.py`](bilgem_core/router.py) | Mesajı 9 görev sınıfıyla kosinüs benzerliği üzerinden eşleştirir. |
| **2** | **Hibrit RAG** | [`bilgem_core/rag.py`](bilgem_core/rag.py) | Belgelerde %65 `Bilge-1B` + %35 Okapi BM25 ile sayfa atıflı arama yapar. |
| **3** | **Çift Katmanlı Hafıza** | [`bilgem_core/session.py`](bilgem_core/session.py) | Son 10 mesajı aktif pencerede, eskileri CPU vektör arşivinde (`>= 0.45`) tutar. |
| **4** | **Web Benzerlik Kapısı** | [`bilgem_core/engine.py`](bilgem_core/engine.py) | Web sonuçlarında `< 0.45` benzerlikli alakasız kayıtları eler. |
| **5** | **Kaynak Doğrulama** | [`bilgem_core/ground_check.py`](bilgem_core/ground_check.py) | Yanıt iddialarını kaynaklarla %55 anlamsal + %45 sözcüksel olarak puanlar. |

```mermaid
flowchart LR
    U["Web Arayüzü (7 Mod · 4 Tema)"] --> CF["Cloudflare Tunnel"]
    CF --> API["FastAPI + Delta SSE"]
    API --> R["Bilge-embedding-1B (5 Katman)"]
    R --> Q["Qwen3-14B / 32B / 8B (4-bit)"]
    R --> VIS["Qwen2-VL-7B & SDXL (L4/A100)"]
    R --> TOOL["AST+SymPy · Web · TR Saat"]
    Q --> GC["BİLGE-Ground Check"]
    GC & VIS & TOOL --> OUT["SSE Yanıt Akışı"]
```

<details>
<summary><strong>Klasör Yapısı ve Teknik Belgeler</strong></summary>

<br />

```text
Yapay_zeka_uygulamalar-_BL237_FINAL/
├── bilgem_v1.ipynb          # Google Colab çalıştırma defteri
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

</details>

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
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="screenshots/05_belge_olustur.png" alt="Belge ve Kod Oluşturma" width="100%" /><br />
      <strong>5. Belge ve Kod Üretimi</strong>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="assets/architecture.png" alt="BİLGEM AI Sistem Mimarisi" width="100%" /><br />
      <strong>6. Sistem Mimarisi</strong>
    </td>
  </tr>
</table>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

<div align="center">

<table>
  <tr>
    <td align="center" width="100%">
      <img src="assets/bilgem-logo.svg" alt="BİLGEM AI" width="32" /><br />
      <strong>Yusufu Ziya İnan — 2025688033</strong><br />
      <sub>BL237 Yapay Zekâ Uygulamaları · Final Projesi</sub><br /><br />
      <sub>
        <a href="https://github.com/58yusuf58">@58yusuf58</a> &nbsp;·&nbsp;
        <a href="LICENSE">Apache License 2.0</a> &nbsp;·&nbsp;
        <a href="docs/SECURITY.md">Güvenlik Politikası</a> &nbsp;·&nbsp;
        <a href="#top">Başa Dön ↑</a>
      </sub>
    </td>
  </tr>
</table>

</div>
