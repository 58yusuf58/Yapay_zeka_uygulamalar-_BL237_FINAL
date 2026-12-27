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
  <sub>Anlamsal Yönlendirme · Hibrit Belge Arama · Kaynak Doğrulama · Donanım Duyarlı Bellek Yönetimi</sub>
</p>

<p>
  <a href="https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/bilgem_v1.ipynb">
    <img src="assets/colab-launch-btn.svg" alt="Google Colab'da Aç" width="380" />
  </a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.11+-2A6F6B?style=flat-square&labelColor=181A1F&logo=python&logoColor=D8D5CF" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/PyTorch-CUDA%20%7C%20BF16%20%7C%20FP16-465066?style=flat-square&labelColor=181A1F&logo=pytorch&logoColor=D8D5CF" alt="PyTorch" />
  <img src="https://img.shields.io/badge/FastAPI-Async%20SSE-9A6141?style=flat-square&labelColor=181A1F&logo=fastapi&logoColor=D8D5CF" alt="FastAPI SSE" />
  <img src="https://img.shields.io/badge/Embedding-Bilge--embedding--1B-9A6141?style=flat-square&labelColor=181A1F" alt="Bilge-embedding-1B" />
  <img src="https://img.shields.io/badge/Test-34%2F34%20PASS-2A6F6B?style=flat-square&labelColor=181A1F&logo=pytest&logoColor=D8D5CF" alt="Pytest 34/34 PASS" />
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/Lisans-Apache%202.0-465066?style=flat-square&labelColor=181A1F" alt="Apache 2.0" />
  </a>
</p>

<p>
  <sub>
    <a href="#tanıtım-videosu">Tanıtım Videosu</a> ·
    <a href="#proje-özeti">Proje Özeti</a> ·
    <a href="#karar-katmanları">Karar Katmanları</a> ·
    <a href="#modeller-ve-donanım-profilleri">Modeller</a> ·
    <a href="#kurulum-ve-çalıştırma">Kurulum</a> ·
    <a href="#test-ve-doğrulama">Testler</a> ·
    <a href="#geliştirici-ve-lisans">Geliştirici</a>
  </sub>
</p>

</div>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Tanıtım Videosu

<div align="center">

<a href="https://www.youtube.com/watch?v=uC-PhKHMYAw">
  <img src="https://img.youtube.com/vi/uC-PhKHMYAw/maxresdefault.jpg" alt="BİLGEM AI Tanıtım Videosu" width="760" />
</a>

<br /><br />

<a href="https://www.youtube.com/watch?v=uC-PhKHMYAw">
  <img src="https://img.shields.io/badge/YouTube'da%20%C4%B0zle-Tan%C4%B1t%C4%B1m%20Videosu%20(3%20dk)-8F3A3A?style=for-the-badge&labelColor=181A1F&logo=youtube&logoColor=D8D5CF" alt="YouTube'da İzle" />
</a>

<br />
<sub>Doğrudan bağlantı: <a href="https://www.youtube.com/watch?v=uC-PhKHMYAw">https://www.youtube.com/watch?v=uC-PhKHMYAw</a></sub>

</div>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Proje Özeti

**BİLGEM AI**, Türkçe doğal dil işleme, belge arama ve çoklu-ortam görevlerini tek bir modüler çatı altında toplayan açık ağırlıklı bir yapay zekâ platformudur. Tüm görevleri tek bir modele yüklemek yerine, gelen isteğin türüne ve anlık GPU belleğine göre en uygun uzman modeli seçer.

Karar mekanizmasının merkezinde TÜBİTAK BİLGEM tarafından geliştirilen **`BILGEM-AI/Bilge-embedding-1B`** modeli bulunur. Sistem; niyet yönlendirme, belge arama, uzun süreli sohbet hafızası, web sonuç filtresi ve kaynak doğrulama adımlarında bu modeli kullanır.

| Özellik | Açıklama |
| :--- | :--- |
| **5 Katmanlı Vektör Mimarisi** | Niyet yönlendirme, hibrit belge arama, oturum içi anlamsal hafıza, web benzerlik filtresi ve kaynak doğrulama. |
| **Otomatik Bellek Ölçekleme** | Çalışma anında boş GPU belleğini ölçerek T4, L4, A100 veya CPU profilini otomatik belirler. |
| **Kesintisiz Anlık Akış** | Artımlı delta SSE akışı, `keepalive` sinyali, zaman aşımı koruması ve gerçek GPU durdurma (`/api/stop`). |
| **Temiz Türkçe Çıktı** | GPU üzerinde CJK karakter filtresi, Türkçe düşünme (`<think>`) desteği ve deterministik araçlar (`AST+SymPy`, TR saat). |
| **Güvenli Oturum ve Belge** | Magic-byte dosya doğrulaması, yol geçişi engeli, prompt-injection denetimi ve oturum izolasyonu. |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Karar Katmanları

`BILGEM-AI/Bilge-embedding-1B` modeli sistemin beş ayrı karar noktasında görev alır:

| Katman | Görev | Modül | Çalışma İlkesi |
| :---: | :--- | :--- | :--- |
| **1** | **Niyet Yönlendirici** | [`bilgem_core/router.py`](bilgem_core/router.py) | Girdiyi 9 niyet sınıfıyla kosinüs benzerliği üzerinden eşleştirir; manuel mod, görsel ve matematik ifadelerinde yapısal öncelik uygular. |
| **2** | **Hibrit Belge Arama (RAG)** | [`bilgem_core/rag.py`](bilgem_core/rag.py) | PDF, DOCX, TXT, MD ve CSV dosyalarında %65 anlamsal (`Bilge-1B`) ve %35 sözcüksel (Okapi BM25) füzyon uygular. |
| **3** | **Çift Katmanlı Hafıza** | [`bilgem_core/session.py`](bilgem_core/session.py) | Son 10 mesajı aktif pencerede tutar; eski konuşma turlarını CPU vektör arşivinde saklayıp `>= 0.45` benzerlikle geri çağırır. |
| **4** | **Web Benzerlik Kapısı** | [`bilgem_core/engine.py`](bilgem_core/engine.py) | DuckDuckGo (`ddgs`) ve Türkçe Wikipedia sonuçlarını sorguyla karşılaştırır; `< 0.45` benzerlikli alakasız içerikleri eler. |
| **5** | **Kaynak Doğrulama** | [`bilgem_core/ground_check.py`](bilgem_core/ground_check.py) | Yanıttaki iddiaları kaynak pasajlarla anlamsal (%55) ve sözcüksel (%45) örtüşme üzerinden puanlar; sayısal uyumsuzlukta ceza uygular. |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Modeller ve Donanım Profilleri

`HardwareManager`, `torch.cuda.mem_get_info` ölçümüne göre aşağıdaki donanım profilini otomatik seçer ([docs/HARDWARE.md](docs/HARDWARE.md)):

| Profil | Hedef Donanım | Metin / Akıl Yürütme | Çoklu-Ortam | Bellek Politikası |
| :--- | :--- | :--- | :--- | :--- |
| **`T4_ECO`** | NVIDIA T4 16 GB | `Trendyol-LLM-8B-T1` (4-bit) · Yedek: `Qwen3-8B` | `Qwen2-VL-7B` (`512 px`), `SDXL-Turbo` | Başlangıçta yalnızca `Bilge-1B` yüklenir; büyük modeller talep üzerine tekil açılır. |
| **`L4_PRO`** | NVIDIA L4 24 GB | `Qwen3-14B` (4-bit NF4, BF16, 8K) | `Qwen2-VL-7B` (`768 px`), `SDXL-Turbo` | Başlangıçta `Bilge-1B` hazır tutulur; uzman modeller geçişte temizlenir. |
| **`A100_40GB`** | NVIDIA A100 40 GB | `Qwen3-32B` (4-bit NF4, BF16, 12K) | `Qwen2-VL-7B` (`768 px`), `SDXL-Base 1.0` | Kontrollü eşzamanlı bellek kullanımı (`3.0 GB` güvenlik payı). |
| **`A100_80GB_ULTRA`** | NVIDIA A100 80 GB / H100 | `Qwen3-32B` + `Trendyol-LLM-8B-T1` | `Qwen2-VL-7B` + `SDXL-Base 1.0` | Tüm 5 uzman model eşzamanlı bellekte hazır tutulur. |
| **`CPU_FALLBACK`** | GPU yok veya `< 10 GB` | Yerel deterministik `LocalBilgeEmbedder` | Ağır modeller yüklenmez | Yerel geliştirme, arayüz denetimi ve CI testleri için kullanılır. |

<details>
<summary><strong>7 Çalışma Modu Detayı</strong></summary>

<br />

| Mod | Açıklama |
| :--- | :--- |
| **Otomatik** | `Bilge-embedding-1B` kosinüs benzerliği ve yapısal kurallar ile niyet belirler. |
| **Hızlı Sohbet** | Kısa ve doğrudan Türkçe yanıtlar üretir (`enable_thinking=False`, `256` token). |
| **Araştırma** | Hibrit belge arama, benzerlik filtreli web araması ve kaynak doğrulaması uygular. |
| **Kodlama** | Kod üretimi, hata ayıklama ve Python `ast.parse` sözdizimi doğrulaması yapar. |
| **Belge** | Yalnızca yüklenen belgelere dayanarak sayfa atıflı yanıt üretir. |
| **Görsel Üret** | İstem iyileştirme ve negatif istem kurallarıyla SDXL görsel üretir. |
| **Görsel İncele** | Yüklenen PNG, JPG ve WEBP görsellerde OCR ve içerik analizi yapar. |

</details>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Mimari ve Arayüz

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

<details>
<summary><strong>Mimari Diyagram ve Arayüz Ekran Görüntüleri</strong></summary>

<br />

<div align="center">
  <img src="assets/architecture.png" alt="BİLGEM AI Sistem Mimarisi" width="96%" />
</div>

<br />

| Genel Sohbet ve Matematik | Tema ve Ayarlar |
| :---: | :---: |
| ![Genel Sohbet](assets/screenshots/01_genel_sohbet.png) | ![Tema ve Ayarlar](assets/screenshots/02_tema_ayarlari.png) |

| Belge RAG ve Doğrulama | Kodlama ve Düşünme | Minimal Açık Tema |
| :---: | :---: | :---: |
| ![Belge RAG](assets/screenshots/03_belge_rag_hafiza.png) | ![Kodlama Modu](assets/screenshots/04_kodlama_onizleme.png) | ![Açık Tema](assets/screenshots/05_acik_tema_kagit.png) |

| Üretilen Görsel | İncelenen Görsel |
| :---: | :---: |
| ![Üretilen Görsel](assets/uretilen_gorsel.png) | ![İncelenen Görsel](assets/incelenen_gorsel.png) |

</details>

> Teknik rehberler: **[Mimari](docs/ARCHITECTURE.md)** · **[Donanım & VRAM](docs/HARDWARE.md)** · **[Kurulum](docs/INSTALLATION.md)** · **[Güvenlik](docs/SECURITY.md)** · **[Sorun Giderme](docs/TROUBLESHOOTING.md)**

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Kurulum ve Çalıştırma

### 1. Google Colab (Önerilen — Tek Tık)

1. Üstteki **Google Colab'da Aç** düğmesiyle **[`bilgem_v1.ipynb`](bilgem_v1.ipynb)** defterini açın.
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir** menüsünden **T4**, **L4** veya **A100 GPU** seçin.
3. Colab **Secrets** menüsüne `HF_TOKEN` anahtarınızı ekleyin (`BILGEM-AI/Bilge-embedding-1B` için Hugging Face erişim onayı gereklidir).
4. **Çalışma zamanı → Tümünü çalıştır** seçeneğini başlatın. Kurulum tamamlandığında `https://....trycloudflare.com` arayüz bağlantısı ekranda görünür.

### 2. Yerel Kurulum

CUDA GPU (`>= 10 GB VRAM`) bulunmayan sistemlerde uygulama otomatik olarak `CPU_FALLBACK` modunda açılır; API, web arayüzü, belge arama, yönlendirici ve tüm testler doğrudan çalışır ([docs/INSTALLATION.md](docs/INSTALLATION.md)).

```bash
git clone https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL.git
cd Yapay_zeka_uygulamalar-_BL237_FINAL

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -r requirements.txt

# Yerel FastAPI web sunucusu (http://127.0.0.1:8000)
uvicorn bilgem_core.server:app --host 127.0.0.1 --port 8000
```

<details>
<summary><strong>Temel Gereksinimler (<code>requirements.txt</code>)</strong></summary>

<br />

- **Python:** 3.11 ve üzeri
- **Web & API:** `fastapi`, `uvicorn[standard]`, `python-multipart`, `pydantic`, `httpx`, `python-dotenv`
- **Derin Öğrenme & Nicemleme:** `torch`, `torchvision`, `transformers`, `sentence-transformers`, `accelerate`, `bitsandbytes`, `huggingface-hub`, `hf_transfer`
- **Çoklu-Ortam:** `diffusers`, `pillow`
- **Belge, Web & Araçlar:** `pymupdf`, `pypdf`, `python-docx`, `ddgs`, `beautifulsoup4`, `requests`, `sympy`, `tzdata`, `psutil`
- **Test & Değerlendirme:** `pytest`, `fpdf2`, `scikit-learn`

</details>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Test ve Doğrulama

```bash
pytest -v tests/
python tests/run_full_audit.py
python tests/stress_test.py
```

| Test Paketi | Kapsam | Sonuç |
| :--- | :--- | :---: |
| **`pytest -v tests/`** | Yönlendirici, Hibrit RAG, Ground Check, çift katmanlı hafıza, OOM simülasyonu, AST+SymPy, delta SSE, notebook doğrulama | **34 / 34 PASS** |
| **[`tests/run_full_audit.py`](tests/run_full_audit.py)** | Sözdizimi, FastAPI SSE, donanım profilleri, görsel kuralları, Türkçe düşünme ve CJK temizliği | **8 / 8 PASS** |
| **[`tests/stress_test.py`](tests/stress_test.py)** | 24 ardışık tur, 6 mod geçişi, eşzamanlı kilit, iptal (`Abort`) ve bellek sızıntısı kontrolü | **5 / 5 PASS** |
| **[`tests/run_real_colab_benchmark.py`](tests/run_real_colab_benchmark.py)** | Gerçek CUDA GPU + `Bilge-embedding-1B` üzerinde 5 yöntemli erişim kıyaslaması ve canlı VRAM/TTFT ölçümü | **Colab GPU** |

> Ayrıntılı test sonuçları: [`tests/bilgem_test_raporu.md`](tests/bilgem_test_raporu.md)

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Klasör Yapısı

```text
Yapay_zeka_uygulamalar-_BL237_FINAL/
├── bilgem_v1.ipynb          # Google Colab kurulum ve çalıştırma defteri
├── README.md                # Proje dokümantasyonu
├── requirements.txt         # Python bağımlılıkları
├── CHANGELOG.md             # Sürüm geçmişi
├── LICENSE                  # Apache License 2.0
├── .env.example             # Ortam değişkenleri şablonu
├── .gitignore               # Git hariç tutma kuralları
├── bilgem_core/             # Çekirdek paket (router, rag, ground_check, hardware, engine, server, web/)
├── docs/                    # Mimari, donanım, kurulum, güvenlik ve sorun giderme rehberleri
├── tests/                   # Birim, denetim, stres ve gerçek GPU kıyaslama testleri
├── assets/                  # Banner, mimari diyagram ve arayüz ekran görüntüleri
└── .github/workflows/       # Otomatik CI doğrulama ve gizlilik taramaları
```

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Geliştirici ve Lisans

| Bilgi | Detay |
| :--- | :--- |
| **Geliştirici** | **Yusufu Ziya İnan — 2025688033** |
| **Ders / Proje** | BL237 Yapay Zekâ Uygulamaları — Final Projesi |
| **GitHub** | [`@58yusuf58`](https://github.com/58yusuf58) |
| **Lisans** | [Apache License 2.0](LICENSE) *(üçüncü parti açık ağırlıklı modeller kendi lisans koşullarına tabidir)* |
| **Güvenlik** | Kod tabanında token veya gizli anahtar tutulmaz; CI her gönderimde gizlilik taraması uygular ([docs/SECURITY.md](docs/SECURITY.md)). |

<br />

<div align="center">
  <img src="assets/bilgem-logo.svg" alt="BİLGEM AI Logo" width="34" /><br />
  <sub>Yusufu Ziya İnan — 2025688033 · <a href="https://github.com/58yusuf58">@58yusuf58</a> · Apache License 2.0 · <a href="#top">Başa Dön</a></sub>
</div>
