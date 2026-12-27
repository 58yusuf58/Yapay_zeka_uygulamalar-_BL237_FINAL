<a id="top"></a>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bilgem-banner-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/bilgem-banner-light.svg" />
  <img src="assets/bilgem-banner-dark.svg" alt="BİLGEM AI Banner" width="100%" />
</picture>

<br />

<h1>BİLGEM AI</h1>

<p>
  <strong>TÜBİTAK BİLGEM <code>Bilge-embedding-1B</code> Tabanlı Çok-Uzmanlı Türkçe Yapay Zekâ Platformu</strong><br />
  Anlamsal Niyet Yönlendirme · Hibrit RAG &amp; Kaynak Doğrulama · Donanım Duyarlı VRAM Yönetimi · FastAPI SSE Web Arayüzü
</p>

<br />

<a href="https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/bilgem_v1.ipynb">
  <img src="assets/colab-launch-btn.svg" alt="Google Colab'da Aç (bilgem_v1.ipynb)" width="420" />
</a>

<br /><br />

<p>
  <img src="https://img.shields.io/badge/Python-3.11+-2FA89B?style=flat-square&labelColor=141211&logo=python&logoColor=ECE8E3" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/PyTorch-CUDA%20%7C%20BF16%20%7C%20FP16-EE4C2C?style=flat-square&labelColor=141211&logo=pytorch&logoColor=ECE8E3" alt="PyTorch" />
  <img src="https://img.shields.io/badge/FastAPI-Async%20SSE-C87D55?style=flat-square&labelColor=141211&logo=fastapi&logoColor=ECE8E3" alt="FastAPI SSE" />
  <img src="https://img.shields.io/badge/Embedding-Bilge--embedding--1B-C87D55?style=flat-square&labelColor=141211" alt="Bilge-embedding-1B" />
  <img src="https://img.shields.io/badge/Pytest-34%2F34%20PASS%20(Mock%20CI)-2FA89B?style=flat-square&labelColor=141211" alt="Pytest 34/34 PASS" />
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache%202.0-2FA89B?style=flat-square&labelColor=141211" alt="Apache 2.0" />
  </a>
</p>

</div>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Proje Özeti

**BİLGEM AI**, Türkçe doğal dil işleme ve belge analizi ihtiyaçları için geliştirilmiş, açık ağırlıklı modelleri tek bir modüler çatı altında yöneten bir yapay zekâ uygulamasıdır. Tek bir büyük dil modelini tüm görevlere zorlamak yerine, gelen isteğin türüne ve mevcut GPU belleğine göre en uygun modeli ve aracı seçer.

Platformun karar alma katmanı, TÜBİTAK BİLGEM tarafından geliştirilen **`BILGEM-AI/Bilge-embedding-1B`** modeli üzerine kurulmuştur. Sistem; niyet yönlendirme, belge arama, uzun süreli sohbet hafızası, web sonuçlarını filtreleme ve yanıt doğrulama süreçlerinde bu vektör modelini kullanır.

### Temel Özellikler

- **5 Katmanlı `Bilge-embedding-1B` Mimarisi:** Niyet yönlendirme, hibrit belge arama, oturum içi anlamsal bellek, web benzerlik filtresi ve iddia bazlı kaynak doğrulama.
- **Donanıma Göre Otomatik Ölçekleme:** Çalışma anında gerçek GPU belleğini ölçerek T4 (16 GB), L4 (24 GB), A100 (40/80 GB) veya CPU profilini otomatik seçer.
- **Kesintisiz ve Düşük Gecikmeli Akış:** Artımlı delta SSE veri iletimi, `keepalive` kalp atışı, zaman aşımı korumalı akış okuyucu ve gerçek GPU üretim durdurma (`/api/stop`).
- **Türkçe Odaklı Çıktı Kalitesi:** GPU üzerinde CJK karakter ve tam genişlikli noktalama maskelemesi, Türkçe düşünme (`<think>`) desteği ve deterministik araçlar (`AST+SymPy`, `Europe/Istanbul` saat/tarih).
- **Güvenli Belge ve Oturum Yönetimi:** Magic-byte dosya doğrulaması, yol geçişi (path traversal) engeli, prompt-injection tespiti ve oturum izolasyonu.

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## `BILGEM-AI/Bilge-embedding-1B` Karar Katmanları

`Bilge-embedding-1B` modeli sistemde beş farklı görevde doğrudan yer alır:

| Katman | Görev | Modül | Çalışma İlkesi |
| :---: | :--- | :--- | :--- |
| **1** | **9 Sınıflı Niyet Yönlendirici** | [`bilgem_core/router.py`](bilgem_core/router.py) | Kullanıcı girdisini 9 niyet sınıfıyla kosinüs benzerliği üzerinden eşleştirir; yalnızca manuel mod seçimi, yüklenen görsel ve deterministik matematik ifadelerinde yapısal öncelik uygular. |
| **2** | **Hibrit Belge Arama (RAG)** | [`bilgem_core/rag.py`](bilgem_core/rag.py) | PDF, DOCX, TXT, MD ve CSV belgelerinde %65 anlamsal (`Bilge-1B`) ve %35 sözcüksel (Okapi BM25) skor füzyonu ile %15 terim kapsama sıralaması uygular. |
| **3** | **Çift Katmanlı Sohbet Hafızası** | [`bilgem_core/session.py`](bilgem_core/session.py) | Son 10 mesajı kısa süreli pencerede tutar; taşan eski konuşma turlarını CPU `float32` vektör arşivinde saklayıp `>= 0.45` benzerlikle geri çağırır. |
| **4** | **Web Benzerlik Kapısı** | [`bilgem_core/engine.py`](bilgem_core/engine.py) | DuckDuckGo (`ddgs`) ve Türkçe Wikipedia sonuçlarını sorguyla karşılaştırarak `< 0.45` benzerlikli alakasız içerikleri bağlamdan eler. |
| **5** | **Kaynak Doğrulama (Ground Check)** | [`bilgem_core/ground_check.py`](bilgem_core/ground_check.py) | Yanıttaki doğrulanabilir cümleleri kaynak pasajlarla anlamsal (%55) ve sözcüksel (%45) örtüşme üzerinden puanlar; sayısal tutarsızlık durumunda ceza uygular. |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Kullanılan Modeller ve Donanım Profilleri

`HardwareManager`, `torch.cuda.mem_get_info` ölçümüne göre aşağıdaki 5 donanım profilinden birini seçer ([docs/HARDWARE.md](docs/HARDWARE.md)):

| Profil | Hedef Donanım | Metin / Akıl Yürütme Modeli | Çoklu-Ortam Modelleri | Bellek Politikası |
| :--- | :--- | :--- | :--- | :--- |
| **`T4_ECO`** | NVIDIA T4 16 GB (`10–19.5 GB`) | `Trendyol/Trendyol-LLM-8B-T1` (4-bit NF4, FP16) · Yedek: `unsloth/Qwen3-8B-bnb-4bit` | `Qwen2-VL-7B-Instruct` (`512 px`), `SDXL-Turbo` (`512 px`, 4 adım) | Başlangıçta yalnızca `Bilge-1B` (~2.4 GB) yüklenir; ağır modeller talep üzerine tekil açılıp geçişte temizlenir. |
| **`L4_PRO`** | NVIDIA L4 24 GB (`19.5–35 GB`) | `unsloth/Qwen3-14B-bnb-4bit` (4-bit NF4, BF16, SDPA, 8K bağlam) | `Qwen2-VL-7B-Instruct` (`768 px`), `SDXL-Turbo` (`768 px`, 4 adım) | Başlangıçta `Bilge-1B` yüklenir; ağır modeller talep üzerine tekil çalışır. |
| **`A100_40GB`** | NVIDIA A100 40 GB (`35–60 GB`) | `unsloth/Qwen3-32B-unsloth-bnb-4bit` (4-bit NF4, BF16, 12K bağlam) | `Qwen2-VL-7B-Instruct` (`768 px`), `SDXL-Base 1.0` (`1024 px`, 20 adım) | Kontrollü eşzamanlı bellek kullanımı (`3.0 GB` güvenlik payı). |
| **`A100_80GB_ULTRA`** | NVIDIA A100 80 GB / H100 (`>= 60 GB`) | `unsloth/Qwen3-32B-unsloth-bnb-4bit` + `Trendyol/Trendyol-LLM-8B-T1` (BF16) | `Qwen2-VL-7B-Instruct` + `SDXL-Base 1.0` (`DPMSolver`, 20 adım) | Tüm 5 uzman model eşzamanlı bellekte (~52.6 / 80 GB) hazır tutulur. |
| **`CPU_FALLBACK`** | GPU yok veya `< 10 GB` | Yerel deterministik `LocalBilgeEmbedder` | Ağır modeller belleğe yüklenmez | Yerel geliştirme, web arayüzü denetimi ve CI birim testleri için kullanılır. |

### Çalışma Modları

- **Otomatik:** `Bilge-embedding-1B` kosinüs benzerliği ve yapısal koşullar ile niyet belirler.
- **Hızlı Sohbet:** Kısa ve doğrudan Türkçe yanıtlar üretir (`enable_thinking=False`, `256` token).
- **Araştırma:** Hibrit RAG, benzerlik filtreli web araması ve kaynak doğrulamalı analiz sunar.
- **Kodlama:** Kod üretimi, hata ayıklama ve Python `ast.parse` sözdizimi denetimi uygular.
- **Belge:** Yalnızca yüklenen belgelere dayanarak sayfa atıflı yanıt verir; belge dışı bilgi üretmez.
- **Görsel Üret:** LLM destekli görsel istem düzenleme ve negatif istem kurallarıyla SDXL çıktısı oluşturur.
- **Görsel İncele:** Yüklenen PNG/JPG/WEBP görsellerde OCR ve içerik analizi yapar.

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Sistem Mimarisi ve Arayüz

```mermaid
flowchart LR
    U["Web Arayüzü (SPA · 7 Mod · 4 Tema)"] --> CF["Cloudflare Quick Tunnel"]
    CF --> API["FastAPI + Async Delta SSE"]
    API --> R["Bilge-embedding-1B (5 Karar Katmanı)"]
    R --> TR["Trendyol-LLM-8B-T1 (Hızlı Türkçe)"]
    R --> Q["Qwen3-32B / 14B (Derin Analiz & Kodlama)"]
    R --> VIS["Qwen2-VL-7B (OCR) & SDXL (Görsel Üretim)"]
    R --> TOOL["AST+SymPy · Europe/Istanbul · Web"]
    Q --> GC["BİLGE-Ground Check"]
    TR & GC & VIS & TOOL --> OUT["SSE Yanıt Akışı"]
```

<div align="center">
  <img src="assets/architecture.png" alt="BİLGEM AI Sistem Mimarisi" width="96%" />
</div>

<details>
<summary><strong>Arayüz Ekran Görüntüleri ve Görsel Örnekleri</strong></summary>

<br />

| Genel Sohbet ve Matematik | Tema ve Kişiselleştirme Ayarları |
| :---: | :---: |
| ![Genel Sohbet](assets/screenshots/01_genel_sohbet.png) | ![Tema ve Ayarlar](assets/screenshots/02_tema_ayarlari.png) |

| Belge RAG ve Ground Check | Kodlama ve Düşünme Akordeonu | Minimal Açık Tema |
| :---: | :---: | :---: |
| ![Belge RAG](assets/screenshots/03_belge_rag_hafiza.png) | ![Kodlama Modu](assets/screenshots/04_kodlama_onizleme.png) | ![Açık Tema](assets/screenshots/05_acik_tema_kagit.png) |

| Üretilen Görsel (`assets/uretilen_gorsel.png`) | İncelenen Görsel (`assets/incelenen_gorsel.png`) |
| :---: | :---: |
| ![Üretilen Görsel](assets/uretilen_gorsel.png) | ![İncelenen Görsel](assets/incelenen_gorsel.png) |

</details>

> Ayrıntılı teknik dokümantasyon: **[Mimari](docs/ARCHITECTURE.md)** · **[Donanım & VRAM](docs/HARDWARE.md)** · **[Kurulum](docs/INSTALLATION.md)** · **[Güvenlik](docs/SECURITY.md)** · **[Sorun Giderme](docs/TROUBLESHOOTING.md)**

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Google Colab'da Çalıştırma Adımları

1. Üstteki **Google Colab'da Aç** düğmesiyle **[`bilgem_v1.ipynb`](bilgem_v1.ipynb)** defterini açın.
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir** menüsünden **T4**, **L4** veya **A100 GPU** seçin.
3. Colab **Secrets** menüsüne `HF_TOKEN` anahtarınızı ekleyin (ekli değilse `bl237_auth` hücresi etkileşimli giriş penceresi açar). `BILGEM-AI/Bilge-embedding-1B` kısıtlı erişimli bir model olduğu için Hugging Face model sayfasından lisans onayının verilmiş olması gerekir.
4. **Çalışma zamanı → Tümünü çalıştır** seçeneğini başlatın. Kurulum tamamlandığında tıklanabilir `https://....trycloudflare.com` web arayüzü bağlantısı ekranda görünür.

## Yerel Kurulum ve Testler

Yerel kurulumda CUDA GPU (`>= 10 GB VRAM`) bulunmuyorsa sistem otomatik olarak `CPU_FALLBACK` moduna geçer; büyük dil modelleri belleğe yüklenmez ancak API, web arayüzü, RAG, yönlendirici, deterministik araçlar ve tüm yazılım testleri doğrudan çalışır ([docs/INSTALLATION.md](docs/INSTALLATION.md)).

```bash
git clone https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL.git
cd Yapay_zeka_uygulamalar-_BL237_FINAL

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -r requirements.txt

# Yazılım birim, denetim ve stres testleri (Mock / CPU)
pytest -v tests/
python tests/run_full_audit.py
python tests/stress_test.py

# Yerel FastAPI web sunucusu (http://127.0.0.1:8000)
uvicorn bilgem_core.server:app --host 127.0.0.1 --port 8000
```

### Yazılım Testleri ve Gerçek GPU Kıyaslama Ayrımı

Bu projede yazılım doğrulama testleri ile gerçek GPU performans ölçümleri ayrı tutulur ([`tests/bilgem_test_raporu.md`](tests/bilgem_test_raporu.md)):

| Paket | Kapsam | Sonuç |
| :--- | :--- | :---: |
| **`pytest -v tests/`** | Yönlendirici sözleşmesi, Hibrit RAG, Ground Check, çift katmanlı hafıza, donanım/OOM simülasyonu, AST+SymPy, delta SSE, notebook JSON/AST doğrulama | **34 / 34 PASS** |
| **[`tests/run_full_audit.py`](tests/run_full_audit.py)** | Sözdizimi, FastAPI SSE, donanım profilleri, görsel guardrail, Türkçe düşünme, CJK/meta temizliği, marka ve JS kontrolü | **8 / 8 PASS** |
| **[`tests/stress_test.py`](tests/stress_test.py)** | 24 ardışık tur, 6 mod geçişi, eşzamanlı istek kilidi, iptal (Abort), `tracemalloc` bellek ve geçici dosya temizliği | **5 / 5 PASS** |
| **[`tests/run_real_colab_benchmark.py`](tests/run_real_colab_benchmark.py)** | Yalnızca gerçek CUDA GPU + gerçek `Bilge-embedding-1B` üzerinde 5 yöntemli retrieval kıyaslaması, saf semantik router ve canlı VRAM/TTFT ölçümü | **Colab GPU** |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Proje Klasör Ağacı

```text
Yapay_zeka_uygulamalar-_BL237_FINAL/
├── bilgem_v1.ipynb                 # Google Colab kurulum, sunucu ve opsiyonel GPU kıyaslama defteri
├── README.md                       # Proje dokümantasyonu
├── requirements.txt                # Python bağımlılık listesi
├── CHANGELOG.md                    # Sürüm geçmişi
├── LICENSE                         # Apache License 2.0
├── .env.example                    # Örnek ortam değişkenleri şablonu
├── .gitignore                      # Git hariç tutma kuralları
├── bilgem_core/                    # Modüler çekirdek paket ve web istemcisi
│   ├── __init__.py                 # Paket giriş noktası ve CUDA allocator ayarı
│   ├── schemas.py                  # Pydantic v2 veri modelleri
│   ├── hardware.py                 # Donanım tespiti ve thread-safe model/VRAM yöneticisi
│   ├── router.py                   # 9 sınıflı kosinüs tabanlı niyet yönlendirici
│   ├── rag.py                      # Belge doğrulama, Okapi BM25 ve Hibrit RAG
│   ├── ground_check.py             # İddia bazlı kaynak doğrulama motoru
│   ├── tools.py                    # AST+SymPy matematik, TR saat/tarih ve paralel web araması
│   ├── modes.py                    # Çalışma modları, sistem promptları, CJK/meta temizliği
│   ├── session.py                  # Çift katmanlı hafıza, LRU oturum izolasyonu ve telemetri
│   ├── engine.py                   # Çok-uzmanlı çıkarım, SSE streaming ve çoklu-ortam orkestratörü
│   ├── server.py                   # FastAPI REST/SSE sunucusu ve Cloudflare Quick Tunnel başlatıcısı
│   └── web/                        # Tek sayfa web arayüzü (index.html, styles.css, app.js)
├── docs/                           # Mimari, donanım, kurulum, güvenlik ve sorun giderme rehberleri
├── tests/                          # Birim testleri, denetim betiği, stres testi ve GPU benchmark
├── assets/                         # Diyagramlar, ekran görüntüleri ve görsel örnekler
└── .github/workflows/              # Otomatik CI sözdizimi, notebook, bağlantı ve gizlilik taramaları
```

## Temel Gereksinimler (`requirements.txt`)

- **Python:** 3.11 ve üzeri
- **Web & API:** `fastapi`, `uvicorn[standard]`, `python-multipart`, `pydantic`, `httpx`, `python-dotenv`
- **Derin Öğrenme & Nicemleme:** `torch`, `torchvision`, `transformers`, `sentence-transformers`, `accelerate`, `bitsandbytes`, `huggingface-hub`, `hf_transfer`
- **Çoklu-Ortam:** `diffusers`, `pillow`
- **Belge, Web ve Araçlar:** `pymupdf`, `pypdf`, `python-docx`, `ddgs`, `beautifulsoup4`, `requests`, `sympy`, `tzdata`, `psutil`
- **Test ve Değerlendirme:** `pytest`, `fpdf2`, `scikit-learn`

## Güvenlik ve Lisans

- Gizli anahtar, token veya yerel dosya yolu kod tabanında tutulmaz; CI iş akışları her gönderimde gizlilik taraması yapar ([docs/SECURITY.md](docs/SECURITY.md)).
- Kaynak kod **[Apache License 2.0](LICENSE)** ile lisanslanmıştır. Üçüncü parti açık ağırlıklı modeller kendi lisans koşullarına tabidir.

<div align="center">
<img src="assets/bilgem-logo.svg" alt="BİLGEM AI Logo" width="38" /><br />
<sub>© 2026 <a href="https://github.com/58yusuf58">@58yusuf58</a> · Apache License 2.0 · <a href="#top">Başa Dön</a></sub>
</div>
