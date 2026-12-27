<a id="top"></a>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bilgem-banner-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/bilgem-banner-light.svg" />
  <img src="assets/bilgem-banner-dark.svg" alt="BİLGEM AI" width="100%" />
</picture>

<br />

<h1>BİLGEM AI</h1>

<p>
  <strong>TÜBİTAK BİLGEM <code>Bilge-embedding-1B</code> Tabanlı Çok-Uzmanlı Türkçe Yapay Zekâ Platformu</strong><br />
  <sub>BL237 Yapay Zekâ Uygulamaları Final Projesi · Yusufu Ziya İnan (2025688033)</sub>
</p>

<p>
  <a href="https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/bilgem_v1.ipynb">
    <img src="assets/colab-launch-btn.svg" alt="Google Colab'da Aç" width="370" />
  </a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.11+-2A6F6B?style=flat-square&labelColor=181A1F&logo=python&logoColor=D8D5CF" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/PyTorch-CUDA%20%7C%20BF16%20%7C%20FP16-465066?style=flat-square&labelColor=181A1F&logo=pytorch&logoColor=D8D5CF" alt="PyTorch" />
  <img src="https://img.shields.io/badge/FastAPI-Async%20SSE-9A6141?style=flat-square&labelColor=181A1F&logo=fastapi&logoColor=D8D5CF" alt="FastAPI SSE" />
  <img src="https://img.shields.io/badge/B%C4%B0LGE-Bilge--embedding--1B-9A6141?style=flat-square&labelColor=181A1F" alt="Bilge-embedding-1B" />
  <img src="https://img.shields.io/badge/Test-34%2F34%20PASS-2A6F6B?style=flat-square&labelColor=181A1F&logo=pytest&logoColor=D8D5CF" alt="Pytest 34/34 PASS" />
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/Lisans-Apache%202.0-465066?style=flat-square&labelColor=181A1F" alt="Apache 2.0" />
  </a>
</p>

<p>
  <sub>
    <a href="#tanıtım-videosu">Tanıtım Videosu</a> ·
    <a href="#proje-hakkında-ve-bi̇lge-entegrasyonu">BİLGE Entegrasyonu</a> ·
    <a href="#kullanılan-kütüphaneler-ve-teknolojiler">Kütüphaneler</a> ·
    <a href="#kurulum-ve-çalıştırma-talimatları">Kurulum</a> ·
    <a href="#uygulama-ekran-görüntüleri">Ekran Görüntüleri</a> ·
    <a href="#geliştirici-ve-lisans">Geliştirici</a>
  </sub>
</p>

</div>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Tanıtım Videosu

<div align="center">

<a href="https://www.youtube.com/watch?v=uC-PhKHMYAw">
  <img src="https://img.youtube.com/vi/uC-PhKHMYAw/hqdefault.jpg" alt="BİLGEM AI Tanıtım Videosu" width="640" />
</a>

<br /><br />

<a href="https://www.youtube.com/watch?v=uC-PhKHMYAw">
  <img src="https://img.shields.io/badge/YouTube'da%20%C4%B0zle-Tan%C4%B1t%C4%B1m%20Videosu%20(Liste%20D%C4%B1%C5%9F%C4%B1)-8F3A3A?style=for-the-badge&labelColor=181A1F&logo=youtube&logoColor=D8D5CF" alt="YouTube'da İzle" />
</a>

<br />
<sub>Doğrudan izleme bağlantısı: <a href="https://www.youtube.com/watch?v=uC-PhKHMYAw">https://www.youtube.com/watch?v=uC-PhKHMYAw</a></sub>

</div>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Proje Hakkında ve BİLGE Entegrasyonu

**BİLGEM AI**, Türkçe doğal dil işleme, belge analizi, kod üretimi ve çoklu-ortam görevlerini tek bir modüler çatı altında yöneten açık ağırlıklı bir yapay zekâ platformudur. Tüm görevleri tek bir büyük dil modeline yüklemek yerine, gelen isteğin türüne ve anlık GPU belleğine göre en uygun uzman modeli otomatik seçer.

### `BILGEM-AI/Bilge-embedding-1B` 5 Katmanlı Karar Mimarisi

Platformun karar alma katmanı, TÜBİTAK BİLGEM tarafından geliştirilen yerli **`BILGEM-AI/Bilge-embedding-1B`** gömme (embedding) modeli üzerine kurulmuştur:

| Katman | Görev | Modül | Çalışma İlkesi |
| :---: | :--- | :--- | :--- |
| **1** | **9 Sınıflı Niyet Yönlendirici** | [`bilgem_core/router.py`](bilgem_core/router.py) | Kullanıcı girdisini 9 niyet sınıfıyla kosinüs benzerliği üzerinden eşleştirir; manuel mod, görsel ve matematik ifadelerinde yapısal öncelik uygular. |
| **2** | **Hibrit Belge Arama (RAG)** | [`bilgem_core/rag.py`](bilgem_core/rag.py) | PDF, DOCX, TXT, MD ve CSV belgelerinde %65 anlamsal (`Bilge-1B`) ve %35 sözcüksel (Okapi BM25) skor füzyonu ile sayfa atıflı erişim sağlar. |
| **3** | **Çift Katmanlı Sohbet Hafızası** | [`bilgem_core/session.py`](bilgem_core/session.py) | Son 10 mesajı aktif pencerede tutar; taşan eski konuşma turlarını CPU vektör arşivinde saklayıp `>= 0.45` benzerlikle geri çağırır. |
| **4** | **Web Benzerlik Kapısı** | [`bilgem_core/engine.py`](bilgem_core/engine.py) | DuckDuckGo (`ddgs`) ve Türkçe Wikipedia sonuçlarını sorguyla karşılaştırır; `< 0.45` benzerlikli alakasız içerikleri eler. |
| **5** | **Kaynak Doğrulama (Ground Check)** | [`bilgem_core/ground_check.py`](bilgem_core/ground_check.py) | Yanıttaki iddiaları kaynak pasajlarla anlamsal (%55) ve sözcüksel (%45) örtüşme üzerinden puanlar; sayısal uyumsuzlukta halüsinasyon cezası uygular. |

### Kullanılan Modeller ve Donanım Profilleri

`HardwareManager` ([`bilgem_core/hardware.py`](bilgem_core/hardware.py)), `torch.cuda.mem_get_info` ölçümüne göre aşağıdaki profili otomatik belirler ([docs/HARDWARE.md](docs/HARDWARE.md)):

| Profil | Hedef Donanım | Metin / Akıl Yürütme Modeli | Çoklu-Ortam Modelleri | Bellek Politikası |
| :--- | :--- | :--- | :--- | :--- |
| **`T4_ECO`** | NVIDIA T4 16 GB | `Trendyol-LLM-8B-T1` (4-bit NF4) · Yedek: `Qwen3-8B` | `Qwen2-VL-7B` (`512 px`), `SDXL-Turbo` | Başlangıçta yalnızca `Bilge-1B` yüklenir; büyük modeller talep üzerine tekil açılıp temizlenir. |
| **`L4_PRO`** | NVIDIA L4 24 GB | `Qwen3-14B` (4-bit NF4, BF16, 8K bağlam) | `Qwen2-VL-7B` (`768 px`), `SDXL-Turbo` | Başlangıçta `Bilge-1B` hazır tutulur; ağır modeller geçişte bellekten boşaltılır. |
| **`A100_40GB`** | NVIDIA A100 40 GB | `Qwen3-32B` (4-bit NF4, BF16, 12K bağlam) | `Qwen2-VL-7B` (`768 px`), `SDXL-Base 1.0` | Kontrollü eşzamanlı bellek yönetimi (`3.0 GB` güvenlik payı). |
| **`A100_80GB_ULTRA`** | NVIDIA A100 80 GB / H100 | `Qwen3-32B` + `Trendyol-LLM-8B-T1` | `Qwen2-VL-7B` + `SDXL-Base 1.0` | Tüm 5 uzman model eşzamanlı bellekte hazır tutulur. |
| **`CPU_FALLBACK`** | GPU yok veya `< 10 GB` | Yerel deterministik `LocalBilgeEmbedder` | Ağır modeller belleğe yüklenmez | Yerel geliştirme, web arayüzü denetimi ve otomatik CI testleri için kullanılır. |

### Sistem Akış Mimarisi

```mermaid
flowchart LR
    U["Web Arayüzü (7 Mod · 4 Tema)"] --> CF["Cloudflare Tunnel"]
    CF --> API["FastAPI + Delta SSE"]
    API --> R["Bilge-embedding-1B (5 Katman)"]
    R --> TR["Trendyol-LLM-8B-T1"]
    R --> Q["Qwen3-32B / 14B"]
    R --> VIS["Qwen2-VL-7B & SDXL"]
    R --> TOOL["AST+SymPy · Web · TR Saat"]
    Q --> GC["Ground Check"]
    TR & GC & VIS & TOOL --> OUT["SSE Yanıt Akışı"]
```

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Kullanılan Kütüphaneler ve Teknolojiler

Tüm bağımlılıklar [`requirements.txt`](requirements.txt) dosyasında tanımlıdır:

| Kategori | Kütüphaneler ve Araçlar | Kullanım Amacı |
| :--- | :--- | :--- |
| **Çalışma Ortamı** | `Python 3.11+`, `PyTorch`, `CUDA (BF16 / FP16)` | Temel çalışma ortamı ve GPU tensör hesaplamaları |
| **Model & Nicemleme** | `transformers`, `sentence-transformers`, `accelerate`, `bitsandbytes`, `huggingface-hub`, `hf_transfer` | `Bilge-embedding-1B`, `Qwen3`, `Trendyol-LLM` yükleme ve 4-bit NF4 bellek optimizasyonu |
| **Çoklu-Ortam** | `diffusers`, `torchvision`, `pillow` | `Qwen2-VL-7B` görsel analizi/OCR ve `SDXL` görsel üretimi |
| **Web API & Arayüz** | `fastapi`, `uvicorn[standard]`, `pydantic`, `httpx`, `python-multipart`, `python-dotenv`, `HTML/CSS/JS` | Asenkron delta SSE akışı, tek sayfa web arayüzü ve Cloudflare Quick Tunnel erişimi |
| **Belge, Web & Araçlar** | `pymupdf`, `pypdf`, `python-docx`, `ddgs`, `beautifulsoup4`, `requests`, `sympy`, `tzdata`, `psutil` | PDF/DOCX/TXT/MD/CSV ayrıştırma, API anahtarsız web araması, matematik doğrulama ve sistem telemetrisi |
| **Test & Değerlendirme** | `pytest`, `scikit-learn`, `fpdf2` | Birim testleri (`34/34`), denetim (`8/8`), stres testi (`5/5`) ve gerçek GPU kıyaslama raporlaması |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Kurulum ve Çalıştırma Talimatları

### 1. Google Colab (Önerilen — Tek Tık)

1. Üstteki **Google Colab'da Aç** düğmesiyle **[`bilgem_v1.ipynb`](bilgem_v1.ipynb)** defterini açın.
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir** menüsünden **T4**, **L4** veya **A100 GPU** seçin.
3. Colab **Secrets** bölümüne `HF_TOKEN` anahtarınızı ekleyin (`BILGEM-AI/Bilge-embedding-1B` kısıtlı erişimli olduğu için Hugging Face model sayfasından erişim onayı verilmelidir).
4. **Çalışma zamanı → Tümünü çalıştır** seçeneğini başlatın. Kurulum tamamlandığında tıklanabilir `https://....trycloudflare.com` arayüz bağlantısı ekranda görünür.

### 2. Yerel Kurulum ve Testler

CUDA GPU (`>= 10 GB VRAM`) bulunmayan bilgisayarlarda sistem otomatik olarak `CPU_FALLBACK` modunda çalışır; API, web arayüzü, RAG, yönlendirici ve tüm test paketleri doğrudan çalıştırılabilir ([docs/INSTALLATION.md](docs/INSTALLATION.md)).

```bash
git clone https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL.git
cd Yapay_zeka_uygulamalar-_BL237_FINAL

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -r requirements.txt

# Yazılım birim, denetim ve stres testleri
pytest -v tests/
python tests/run_full_audit.py
python tests/stress_test.py

# Yerel FastAPI web sunucusu (http://127.0.0.1:8000)
uvicorn bilgem_core.server:app --host 127.0.0.1 --port 8000
```

| Test Paketi | Kapsam | Sonuç |
| :--- | :--- | :---: |
| **`pytest -v tests/`** | Yönlendirici, Hibrit RAG, Ground Check, çift katmanlı hafıza, OOM simülasyonu, AST+SymPy, delta SSE, notebook doğrulama | **34 / 34 PASS** |
| **[`tests/run_full_audit.py`](tests/run_full_audit.py)** | Sözdizimi, FastAPI SSE, donanım profilleri, görsel kuralları, Türkçe düşünme ve CJK temizliği | **8 / 8 PASS** |
| **[`tests/stress_test.py`](tests/stress_test.py)** | 24 ardışık tur, 6 mod geçişi, eşzamanlı kilit, iptal (`Abort`) ve bellek sızıntısı kontrolü | **5 / 5 PASS** |
| **[`tests/run_real_colab_benchmark.py`](tests/run_real_colab_benchmark.py)** | Gerçek CUDA GPU + `Bilge-embedding-1B` üzerinde 5 yöntemli erişim kıyaslaması ve canlı VRAM/TTFT ölçümü | **Colab GPU** |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Uygulama Ekran Görüntüleri

Canlı FastAPI web arayüzü (`bilgem_core/server.py`) üzerinden sırayla çalıştırılan 5 temel özellik testine ait yüksek çözünürlüklü ekran görüntüleri (`screenshots/`):

| 1. BİLGE Yönlendirme & Hibrit RAG Sohbet | 2. Görsel Oluşturma (İstem ve Çıktı) |
| :---: | :---: |
| ![BİLGE RAG Sohbet](screenshots/01_bilge_rag_sohbet.png) | ![Görsel Oluşturma](screenshots/02_gorsel_olustur.png) |
| *`Bilge-embedding-1B` yönlendirme, metin belgesi yükleme ve sayfa atıflı Türkçe yanıt* | *`Görsel Üret` modunda istem girişi, çözünürlük bilgisi ve indirilebilir görsel çıktısı* |

| 3. Görsel İnceleme ve OCR Analizi | 4. Çok Sayfalı PDF Belge İnceleme |
| :---: | :---: |
| ![Görsel İnceleme](screenshots/03_gorsel_incele.png) | ![Belge İnceleme](screenshots/04_belge_incele.png) |
| *Yüklenen test kartının çözünürlük, telemetri, bütçe ve OCR doğrulama analizi* | *2 sayfalık PDF yükleme, hibrit RAG kaynak listesi ve canlı Ground Check doğrulama rozeti* |

<div align="center">

| 5. Belge ve Dosya Oluşturma Çıktısı | Sistem Mimarisi Diyagramı |
| :---: | :---: |
| ![Belge Oluşturma](screenshots/05_belge_olustur.png) | ![BİLGEM AI Sistem Mimarisi](assets/architecture.png) |
| *Markdown teknik özet belgesi, AST doğrulanmış Python betiği ve `.md`/JSON dışa aktarma* | *BİLGEM AI 5 katmanlı karar mimarisi ve çok-uzmanlı model orkestrasyonu* |

</div>

> Ayrıntılı rehberler: **[Mimari](docs/ARCHITECTURE.md)** · **[Donanım & VRAM](docs/HARDWARE.md)** · **[Kurulum](docs/INSTALLATION.md)** · **[Güvenlik](docs/SECURITY.md)** · **[Sorun Giderme](docs/TROUBLESHOOTING.md)**

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Klasör Yapısı

```text
Yapay_zeka_uygulamalar-_BL237_FINAL/
├── bilgem_v1.ipynb          # Google Colab kurulum ve çalıştırma defteri
├── README.md                # Proje dokümantasyonu
├── requirements.txt         # Python bağımlılık listesi
├── CHANGELOG.md             # Sürüm geçmişi
├── LICENSE                  # Apache License 2.0
├── .env.example             # Ortam değişkenleri şablonu
├── .gitignore               # Git hariç tutma kuralları
├── bilgem_core/             # Çekirdek paket (router, rag, ground_check, hardware, engine, server, web/)
├── docs/                    # Mimari, donanım, kurulum, güvenlik ve sorun giderme belgeleri
├── tests/                   # Birim, denetim, stres ve gerçek GPU kıyaslama testleri
├── screenshots/             # Canlı özellik testlerine ait yüksek çözünürlüklü ekran görüntüleri
├── assets/                  # Banner, mimari diyagram ve örnek görseller
└── .github/workflows/       # Otomatik CI doğrulama ve gizlilik taramaları
```

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Geliştirici ve Lisans

| Bilgi | Detay |
| :--- | :--- |
| **Geliştirici** | **Yusufu Ziya İnan — 2025688033** |
| **Ders / Proje** | BL237 Yapay Zekâ Uygulamaları — 4. Proje Teslimi (Final Projesi) |
| **GitHub** | [`58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL`](https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL) |
| **Tanıtım Videosu** | [YouTube (Liste Dışı)](https://www.youtube.com/watch?v=uC-PhKHMYAw) |
| **Lisans** | [Apache License 2.0](LICENSE) *(üçüncü parti açık ağırlıklı modeller kendi lisans koşullarına tabidir)* |
| **Güvenlik** | Kod tabanında token veya gizli anahtar tutulmaz; CI her gönderimde gizlilik taraması yapar ([docs/SECURITY.md](docs/SECURITY.md)). |

<br />

<div align="center">
  <img src="assets/bilgem-logo.svg" alt="BİLGEM AI Logo" width="34" /><br />
  <sub>Yusufu Ziya İnan — 2025688033 · <a href="https://github.com/58yusuf58">@58yusuf58</a> · Apache License 2.0 · <a href="#top">Başa Dön</a></sub>
</div>
