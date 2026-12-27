<a id="top"></a>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bilgem-banner-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/bilgem-banner-light.svg" />
  <img src="assets/bilgem-banner-dark.svg" alt="BİLGEM AI · Pro Banner" width="100%" />
</picture>

<br />

<h1>BİLGEM AI v4.0 · Pro</h1>

<p>
  <strong>TÜBİTAK BİLGEM <code>Bilge-embedding-1B</code> Merkezli · Çok-Uzmanlı (Multi-Expert) Hibrit Türkçe Yapay Zekâ Platformu</strong><br />
  Saf Kosinüs Benzerliği Tabanlı 5 Karar Katmanı · Hibrit RAG &amp; BİLGE-Ground Check · T4 On-Demand / L4 / A100 Auto-Tiering · Async SSE Web Arayüzü
</p>

<br />

<a href="https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/bilgem_v1.ipynb">
  <img src="assets/colab-launch-btn.svg" alt="Open in Google Colab (bilgem_v1.ipynb)" width="440" />
</a>

<br /><br />

<p>
  <img src="https://img.shields.io/badge/Python-3.11+-2FA89B?style=flat-square&labelColor=141211&logo=python&logoColor=ECE8E3" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/PyTorch-BF16%20%7C%20CUDA-EE4C2C?style=flat-square&labelColor=141211&logo=pytorch&logoColor=ECE8E3" alt="PyTorch" />
  <img src="https://img.shields.io/badge/FastAPI-Async%20SSE-C87D55?style=flat-square&labelColor=141211&logo=fastapi&logoColor=ECE8E3" alt="FastAPI SSE" />
  <img src="https://img.shields.io/badge/T%C3%9CB%C4%B0TAK%20B%C4%B0LGE-Bilge--1B%205%20Katman-C87D55?style=flat-square&labelColor=141211" alt="TÜBİTAK BİLGE" />
  <img src="https://img.shields.io/badge/CI%20Unit%20Tests-34%2F34%20Pytest%20(Mock%20CI)-2FA89B?style=flat-square&labelColor=141211" alt="CI Unit Tests Passing" />
  <img src="https://img.shields.io/badge/CUDA-T4%20%7C%20L4%20%7C%20A100-76B900?style=flat-square&labelColor=141211&logo=nvidia&logoColor=ECE8E3" alt="CUDA T4 L4 A100" />
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache%202.0-2FA89B?style=flat-square&labelColor=141211" alt="Apache 2.0" />
  </a>
</p>

</div>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Projenin Amacı ve Özgün Mimarisi

Genel amaçlı sohbet botları ve tek-modelli açık kaynak arayüzler Türkçe belgelerde **yüksek halüsinasyon**, tek GPU üzerinde **CUDA OOM / zombi VRAM çökmesi**, çok dilli modellerde **Çince (CJK) karakter sızıntısı**, alakasız web gürültüsü ve uzun konuşmalarda bağlam kaybı gibi sorunlar yaşar.

**BİLGEM AI v4.0 Pro**, **TÜBİTAK BİLGEM'in yerli `BILGEM-AI/Bilge-embedding-1B` modelini sistemin 5 karar katmanına yerleştiren**, ücretsiz Colab **T4 (15 GB)**'ten **L4** ve **A100-80GB**'ye kadar kendini otomatik ölçekleyen, şeffaf ve doğrulanabilir bir **Çok-Uzmanlı (Multi-Expert) Türkçe Yapay Zekâ Platformudur**:

| Karşılaştırma Boyutu | Standart Tek-Model Arayüzler | BİLGEM AI v4.0 Pro |
| :--- | :--- | :--- |
| **Yerli Embedding Rolü** | Yok veya yalnızca basit arama | **`BILGEM-AI/Bilge-embedding-1B`** 5 katmanda karar vericidir: Saf Kosinüs Router, Hibrit RAG, Çift Katmanlı Hafıza, Web Benzerlik Kapısı, Ground Check |
| **Model Mimarisi** | Tek LLM tüm görevlere zorlanır | **Çok-Uzmanlı:** Türkçe sohbet (`Trendyol-LLM-8B-T1`), derin analiz & kod (`Qwen3-32B/14B`), OCR/görsel (`Qwen2-VL-7B`), görsel üretim (`SDXL` + Dinamik LLM Görsel Yönetmen) ve deterministik araçlar (`AST+SymPy`, `Europe/Istanbul`) |
| **Halüsinasyon Koruması** | Çıktı doğrulanmadan sunulur | **BİLGE-Ground Check** her cümleyi kaynaklarla anlamsal + sözcüksel + sayısal çelişki cezasıyla puanlar; Belge modunda kaynak yoksa üretim engellenir |
| **T4 / L4 / A100 VRAM Yönetimi** | Sabit ağır yükleme; ücretsiz T4'te sık OOM | **Ücretsiz T4'te başlangıçta yalnızca `Bilge-1B` (~2.4 GB)** yüklenir; ağır modeller ilgili mod ilk kez çağrıldığında tekil/on-demand yüklenip geçişlerde temizlenir (`expandable_segments:True`, `RLock`, `ipc_collect()`) |
| **Sohbet Hafızası** | Mesaj arttıkça unutma veya VRAM taşması | **Çift Katmanlı Hafıza:** Son 10 mesaj penceresi + taşan turların CPU `float32` BİLGE-1B vektör arşivinden `>= 0.45` geri çağırma + `4096` token tavanı |
| **Türkçe Kalite & Güvenlik** | CJK sızıntısı, İngilizce `<think>`, `eval()` riski | GPU-native **CJK + Tam Genişlik Noktalama Logits Mask**, zorunlu kısa Türkçe kapalı `<think>`, artımlı delta SSE + keepalive, sıfır `eval()` AST+SymPy, magic-byte MIME & prompt-injection koruması |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## TÜBİTAK `BILGEM-AI/Bilge-embedding-1B` — 5 Kritik Karar Katmanı

`BILGEM-AI/Bilge-embedding-1B` sistemde 5 ayrı katmanda kullanılır; yönlendirmede test cümlesi ezberleyen hiçbir yapay regex skor eklemesi bulunmaz:

| Katman | Mimari Görev | Modül & Algoritma | Karar İlkesi & Ölçüm |
| :---: | :--- | :--- | :--- |
| **1** | **9-Sınıflı Niyet Yönlendirici (Router)** | [`bilgem_core/router.py`](bilgem_core/router.py) — 9 niyet sınıfına saf `Bilge-embedding-1B` kosinüs benzerliği + yalnızca yapısal/deterministik durumlar (manuel mod, yüklenen görsel, AST+SymPy matematik) | Sıfır regex skor boost; gerçek GPU doğruluğu [`tests/run_real_colab_benchmark.py`](tests/run_real_colab_benchmark.py) ile ölçülür |
| **2** | **Hibrit RAG Belge Arama** | [`bilgem_core/rag.py`](bilgem_core/rag.py) — **%65 BİLGE-1B Semantik** + **%35 Okapi BM25** + **%15 terim kapsama rerank** (PDF/DOCX/TXT/MD/CSV) | `Ctrl+F`, `TF-IDF`, `BM25` ve Saf `Bilge-1B` ile kıyaslanabilir; magic-byte & injection korumalı |
| **3** | **Uzun Süreli Anlamsal Hafıza** | [`bilgem_core/session.py`](bilgem_core/session.py) — Son `10` mesaj dışına çıkan eski turlar CPU `float32` vektör arşivinde tutulur | Kosinüs **`>= 0.45`** geri çağırma (**0 ek VRAM**) |
| **4** | **Akıllı Web Benzerlik Kapısı** | [`bilgem_core/engine.py`](bilgem_core/engine.py) — DuckDuckGo (`ddgs`) + TR Wikipedia sonuçlarını sorguyla karşılaştırır | **`< 0.45`** alakasız web sayfaları bağlama girmeden elenir |
| **5** | **BİLGE-Ground Check Doğrulama** | [`bilgem_core/ground_check.py`](bilgem_core/ground_check.py) — Yanıttaki her iddiayı `%55` semantik + `%45` sözcüksel − `0.35` sayısal çelişki cezasıyla puanlar | Destekli/kısmi/desteksiz sayımı, kalibrasyon uyarısı ve `< %50` yeniden doğrulama bayrağı |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Sistem Mimarisi

```mermaid
flowchart LR
    U["Kullanıcı Tarayıcısı\n(Modern Pro SPA · 7 Mod · 4 Tema · rAF 60fps)"] --> CF["Cloudflare Quick Tunnel\n(trycloudflare.com)"]
    CF --> API["FastAPI + Uvicorn Async SSE\n(/api/chat · /api/upload · /api/stop · /api/vram/clear)"]
    API --> R["TÜBİTAK BİLGE-1B (5 Katman)\nSaf Kosinüs Router · Hibrit RAG · Uzun Hafıza · Web Kapısı"]
    R --> TR["Türkçe Uzman\nTrendyol-LLM-8B-T1 (4-bit / BF16)\nHızlı Sohbet"]
    R --> Q32["Derin Akıl & Kodlama\nQwen3-32B / 14B (SDPA)\nGPU CJK Mask · Türkçe Think · AST"]
    R --> VIS["Çoklu-Ortam Katmanı\nQwen2-VL-7B (OCR/Analiz)\nSDXL + Dinamik Görsel Yönetmen"]
    R --> TOOL["Deterministik Araçlar\nAST+SymPy · Europe/Istanbul · DDGS"]
    Q32 --> GC["BİLGE-Ground Check\n& Sıfır CJK / Meta Koruması"]
    TR --> OUT["Non-Blocking Async SSE Yanıt Akışı"]
    GC --> OUT
    VIS --> OUT
    TOOL --> OUT
```

<div align="center">
  <img src="assets/architecture.png" alt="BİLGEM AI v4.0 Pro Sistem Mimarisi" width="98%" />
</div>

> Ayrıntılı mimari tasarım, donanım karar ağaçları, sorun giderme ve güvenlik katmanları için **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**, **[docs/HARDWARE.md](docs/HARDWARE.md)**, **[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)** ve **[docs/SECURITY.md](docs/SECURITY.md)** belgelerini inceleyin.

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Donanım Otomatik Ölçekleme ve Ücretsiz Colab T4 Ergonomisi

`HardwareManager` gerçek GPU belleğini (`torch.cuda.mem_get_info`) ölçerek 5 profilden en uygununu otomatik seçer ([docs/HARDWARE.md](docs/HARDWARE.md)):

| Profil | Hedef Donanım | Başlangıç Yüklemesi | Talep Üzerine (On-Demand) Uzmanlar | VRAM Politikası |
| :--- | :--- | :--- | :--- | :--- |
| **`T4_ECO`** *(Ücretsiz Colab)* | NVIDIA T4 16GB (`10–19.5 GB`) | **Yalnızca `Bilge-1B` (~2.4 GB)** | `Trendyol-LLM-8B-T1` (4-bit) / `Qwen3-8B` fallback, `Qwen2-VL-7B` (`512px`), `SDXL-Turbo` (`float16+fp16`, `512px`, `guidance=1.5`) | Hızlı başlangıç; her ağır mod çağrısında önceki ağır model `del` + GC + `ipc_collect()` ile boşaltılır |
| **`L4_PRO`** | NVIDIA L4 24GB (`19.5–35 GB`) | **Yalnızca `Bilge-1B` (~2.4 GB)** | `Qwen3-14B` (4-bit NF4, `8K` ctx), `Qwen2-VL-7B` (`768px`), `SDXL-Turbo` (`768px`, `guidance=1.5`) | Tekil ağır model; görsel üretim öncesi LLM+VLM tam temizlik |
| **`A100_40GB`** | A100 40GB (`35–60 GB`) | `Bilge-1B` (~2.4 GB) | `Qwen3-32B` (4-bit NF4, `12K` ctx), `Qwen2-VL-7B` (`768px`), `SDXL-Base 1.0` (`DPMSolver`, `guidance=6.5`) | Kontrollü eşzamanlı (`3.0 GB` pay) |
| **`A100_80GB_ULTRA`** | A100 80GB / H100 (`>= 60 GB`) | 5 uzman sıcak ön yükleme (~52.6 / 80 GB) | `Bilge-1B` + `Qwen3-32B` (4-bit) + `Trendyol-LLM-8B-T1` (BF16) + `Qwen2-VL-7B` + `SDXL-Base 1.0` (`guidance=6.5`) | Eşzamanlı sıcak VRAM, sıfır swap beklemesi |
| **`CPU_FALLBACK`** | GPU yok / `< 10 GB` | Yerel deterministik `LocalBilgeEmbedder` | Ağır modeller zorla yüklenmez | Yalnızca yerel yazılım/UI geliştirme ve CI birim testleri |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## 7 Çalışma Modu

| Mod | Amaç & Yetenek | Uzman & Doğrulama |
| :--- | :--- | :--- |
| **Otomatik** | Saf `Bilge-embedding-1B` kosinüs benzerliği + yapısal durumlar (görsel, AST+SymPy matematik) | Sıfır test-spesifik regex hilesi |
| **Hızlı Sohbet** | Kısa, doğal Türkçe sohbet (`enable_thinking=False`, `256` tok) | Türkçe Uzman (`Trendyol-LLM-8B-T1`) |
| **Araştırma** | Hibrit RAG + BİLGE `>= 0.45` filtreli canlı web + derin analiz | `Qwen3-32B/14B` (`High`), Türkçe `<think>` + **BİLGE-Ground Check** |
| **Kodlama** | Temiz kod üretimi, hata ayıklama, refactoring ve birim test | `Qwen3-32B/14B` (`High`) + Python `ast.parse` sözdizimi kontrolü |
| **Belge** | Yalnızca yüklenen PDF/DOCX/TXT/MD/CSV belgelerine dayalı yanıt | Sayfa atfı + Ground Check; belge dışı uydurma yapmaz |
| **Görsel Üret** | Dinamik aktif LLM Görsel Yönetmen + genel cinsiyet/stil negatif-prompt kilidi | Sabit karakter sözlüğü yok; aktif `negative_prompt` (`guidance_scale > 0`) |
| **Görsel İncele** | Yüklenen PNG/JPG/WEBP görsellerde OCR, nesne ve sahne analizi | `Qwen2-VL-7B` + izole oturum depolaması |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Görsel Vitrin Galerisi

### Web Arayüzü Ekran Görüntüleri

| Genel Sohbet & AST+SymPy (Pro Bakır & Obsidyen) | 4 Sekmeli Tema & Ayarlar Modalı |
| :---: | :---: |
| ![Genel Sohbet](assets/screenshots/01_genel_sohbet.png) | ![Tema ve Ayarlar](assets/screenshots/02_tema_ayarlari.png) |

| Belge RAG & BİLGE-Ground Check | Kodlama, Kapalı Türkçe Think & Syntax Highlight | Minimal Açık Tema & Araştırma |
| :---: | :---: | :---: |
| ![Belge RAG ve Ground Check](assets/screenshots/03_belge_rag_hafiza.png) | ![Kodlama Modu](assets/screenshots/04_kodlama_onizleme.png) | ![Minimal Açık Tema](assets/screenshots/05_acik_tema_kagit.png) |

### Görsel Üretim & Görsel İnceleme (OCR) Örnekleri

| Üretilen Görsel (`assets/uretilen_gorsel.png`) | İncelenen Görsel & OCR (`assets/incelenen_gorsel.png`) |
| :---: | :---: |
| ![Üretilen Görsel](assets/uretilen_gorsel.png) | ![İncelenen Görsel](assets/incelenen_gorsel.png) |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Testler ve Bilimsel Değerlendirme (Mock CI vs. Gerçek GPU)

Bu depoda **yazılım birim testleri (mock/CPU)** ile **gerçek GPU bilimsel kıyaslamaları** kesin olarak ayrılmıştır; hiçbir CPU/Blake2b ölçümü gerçek `Bilge-embedding-1B` veya gerçek LLM performansı olarak sunulmaz ([`tests/bilgem_test_raporu.md`](tests/bilgem_test_raporu.md)).

### 1. Yazılım Birim & Güvenlik Testleri (Mock / CI — Model Başarısı Değildir)

| Test Paketi | Sonuç | Doğrulanan Yazılım Kapsamı |
| :--- | :---: | :--- |
| **`pytest -v tests/`** | **34 / 34 PASS** | Saf kosinüs router sözleşmesi & sıfır regex-boost kontrolü, `run_real_colab_benchmark.py` Sıfır Mock kapısı, Hibrit RAG & dosya güvenliği, Ground Check, Çift Katmanlı Hafıza, T4 On-Demand & OOM fallback simülasyonu, AST+SymPy, FastAPI Artımlı Delta SSE + keepalive, dinamik görsel yönetmen şeması ve Notebook JSON/AST doğrulama |
| **[`tests/run_full_audit.py`](tests/run_full_audit.py)** | **8 / 8 PASS** | Sözdizimi/AST/temiz notebook çıktısı, FastAPI SSE başlıkları & DOM `...` temizliği, donanım profilleri & `expandable_segments:True`, sabit sözlüksüz dinamik görsel yönetmen + `guidance_scale > 0`, Türkçe `<think>` & kapalı `<details>`, 0 CJK / 0 meta etiketi, kişisel soru web koruması, saf BİLGEM AI markası & `node --check` |
| **[`tests/stress_test.py`](tests/stress_test.py)** | **5 / 5 PASS** | 24 ardışık tur + hafıza + `<= 4096` token tavanı, 6 mod geçişi + VRAM swap simülasyonu, dinamik görsel şema & genel cinsiyet/stil negatif-prompt kilidi, race condition + Abort + bozuk dosya + CJK/meta sıfır sızıntı, `tracemalloc` bellek sabitliği & `0` hayalet klasör |

### 2. Gerçek GPU Bilimsel Kıyaslama (Colab T4 / L4 / A100 — Sıfır Mock)

Gerçek `BILGEM-AI/Bilge-embedding-1B`, LLM, VLM ve SDXL ölçümleri yalnızca fiziksel CUDA GPU üzerinde **[`tests/run_real_colab_benchmark.py`](tests/run_real_colab_benchmark.py)** (veya [`bilgem_v1.ipynb`](bilgem_v1.ipynb) içindeki opsiyonel kıyaslama hücresi) ile alınır:

- **Sıfır Mock Kuralı:** CUDA yoksa veya `SentenceTransformer("BILGEM-AI/Bilge-embedding-1B")` yüklenemezse hash/Blake2b fallback'e düşmez, açık hata verip durur.
- **Bölüm A (Retrieval Baseline Comparison):** 24 Türkçe belge × 24 görülmemiş sorgu (eş anlamlı, dolaylı, günlük konuşma, yazım hatalı) üzerinde `Ctrl+F`, `TF-IDF`, `BM25`, **Saf `Bilge-embedding-1B`** ve **Hibrit RAG (`BM25 + Bilge-1B`)** kıyaslaması (`Recall@1`, `Recall@3`, `MRR`, `ms` ve tam hata analizi).
- **Bölüm B (Saf `Bilge-1B` Router — Sıfır Regex):** Kural/regex desteği tamamen kapalı (`pure_semantic=True`) hâlde 27 görülmemiş Türkçe cümlede `Accuracy`, `Macro-F1`, karışıklık özeti, yanlış sınıflanan örnekler ve ortalama `ms`.
- **Bölüm C (Canlı LLM / VLM / SDXL & VRAM Profili):** Gerçek GPU üzerinde her modun `TTFT (ms)`, toplam süre (`sn`), `token/sn` ve tepe VRAM (`GB`) ölçümleri.
- **Otomatik Çıktılar:** `tests/real_gpu_benchmark_results.json` ve `tests/real_gpu_benchmark_report.md`.

```bash
# Google Colab GPU (T4 / L4 / A100) üzerinde gerçek bilimsel kıyaslama:
python tests/run_real_colab_benchmark.py --output-dir tests
```

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Kullanılan Kütüphaneler ve Temel Bağımlılıklar (`requirements.txt`)

| Kategori | Paketler (`requirements.txt`) | Kullanım Amacı |
| :--- | :--- | :--- |
| **Web API & Async SSE** | `fastapi`, `uvicorn[standard]`, `python-multipart`, `pydantic`, `httpx`, `python-dotenv` | Asenkron REST + SSE akışı, çoklu dosya yükleme, Pydantic v2 şema doğrulama, ortam yönetimi |
| **Derin Öğrenme & BİLGE-1B** | `torch`, `torchvision`, `transformers`, `sentence-transformers`, `accelerate`, `bitsandbytes`, `huggingface-hub`, `hf_transfer` | `Bilge-embedding-1B` vektörleştirme, 4-bit NF4 / native BF16 çıkarım, GPU-native CJK LogitsProcessor, SDPA |
| **Çoklu-Ortam (VLM & SDXL)** | `diffusers`, `pillow` | `Qwen2-VL-7B` görsel inceleme/OCR, `SDXL-Base 1.0` / `SDXL-Turbo` görsel üretimi |
| **Belge, Web, Matematik & Saat** | `pymupdf`, `pypdf`, `python-docx`, `ddgs`, `beautifulsoup4`, `requests`, `sympy`, `tzdata`, `psutil` | Sayfa numaralı PDF/DOCX/TXT/MD/CSV okuma, API anahtarsız web araması & HTML temizleme, sıfır `eval()` matematik, `Europe/Istanbul` saat, RAM/telemetri |
| **Test & Bilimsel Kıyaslama** | `pytest`, `fpdf2`, `scikit-learn` | CPU/Mock CI birim testleri, test PDF üretimi ve gerçek GPU TF-IDF retrieval baseline kıyaslaması |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## 3 Adımda Hızlı Kurulum ve Çalıştırma

### Google Colab (Ücretsiz T4 / L4 / A100)
1. Üstteki **Open in Colab** butonundan **[`bilgem_v1.ipynb`](bilgem_v1.ipynb)** defterini açın ve ücretsiz **T4 GPU**, **L4 GPU** veya **A100 GPU** seçin.
2. Colab **Secrets** bölümüne `HF_TOKEN` ekleyin (ekli değilse `bl237_auth` hücresi etkileşimli Hugging Face girişi açar).
3. **Çalışma zamanı → Tümünü çalıştır** deyin: T4'te başlangıçta yalnızca `Bilge-embedding-1B` (~2.4 GB) hızla yüklenir ve tıklanabilir `https://....trycloudflare.com` bağlantısı açılır. (Gerçek GPU bilimsel kıyaslaması için son hücrede `RUN_REAL_GPU_BENCHMARK = True` yapıp çalıştırabilirsiniz.)

### Yerel Kurulum & Yazılım Testleri ([docs/INSTALLATION.md](docs/INSTALLATION.md))

```bash
# 1. Depoyu klonla ve sanal ortam oluştur
git clone https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL.git
cd Yapay_zeka_uygulamalar-_BL237_FINAL
python -m venv .venv
pip install -r requirements.txt

# 2. Yazılım birim, denetim ve stres testlerini çalıştır (Mock / CI)
pytest -v tests/
python tests/run_full_audit.py
python tests/stress_test.py

# 3. FastAPI Pro Web Arayüzünü başlat (http://127.0.0.1:8000)
uvicorn bilgem_core.server:app --host 127.0.0.1 --port 8000
```

<details>
<summary><strong>Proje Klasör Ağacı</strong></summary>

```text
Yapay_zeka_uygulamalar-_BL237_FINAL/
├── bilgem_v1.ipynb                    # Google Colab T4/L4/A100 FastAPI + Cloudflare Tunnel + opsiyonel GPU benchmark hücresi
├── README.md
├── requirements.txt
├── CHANGELOG.md
├── LICENSE
├── .env.example
├── .gitignore
├── bilgem_core/                       # Modüler çekirdek mimari (v5.4.0) + Modern Pro SPA
│   ├── __init__.py                    # PYTORCH_CUDA_ALLOC_CONF & paket giriş noktası
│   ├── schemas.py                     # Pydantic v2 veri sözleşmeleri
│   ├── hardware.py                    # HardwareManager & thread-safe Multi-Expert ModelManager
│   ├── router.py                      # Saf Bilge-1B kosinüs 9-sınıflı yönlendirici (sıfır regex boost)
│   ├── rag.py                         # DocumentProcessor + Okapi BM25 + HybridRAGPipeline
│   ├── ground_check.py                # İddia bazlı BİLGE-Ground Check doğrulayıcı
│   ├── tools.py                       # AST+SymPy safe_math, Europe/Istanbul DateTime, WebResearch
│   ├── modes.py                       # 7 mod, Türkçe <think>, CJK/meta temizleyici, dinamik görsel guardrail
│   ├── session.py                     # Çift Katmanlı Hafıza (DualLayerMemory), LRU izolasyon & Telemetri
│   ├── engine.py                      # BilgemPlatform (Multi-Expert SSE, GPU CJK LogitsProcessor, T4 on-demand)
│   ├── server.py                      # FastAPI + Uvicorn Async SSE + Cloudflare Quick Tunnel sunucusu
│   └── web/                           # Modern Pro SPA (index.html, styles.css, app.js)
├── assets/                            # Banner, logo, mimari diyagram, ekran görüntüleri ve görsel örnekler
├── docs/                              # ARCHITECTURE, HARDWARE, INSTALLATION, SECURITY, TROUBLESHOOTING
├── tests/
│   ├── run_real_colab_benchmark.py    # Gerçek GPU (Sıfır Mock) Retrieval Baseline + Saf Router + Canlı VRAM kıyaslaması
│   ├── bilgem_test_raporu.md          # Mock/CI Birim Testleri vs. Gerçek GPU Değerlendirme ayrımı + sorunlar & çözümler
│   ├── run_full_audit.py              # 8 çıkış kriteri yazılım denetim betiği (Mock / CI)
│   ├── stress_test.py                 # 5 senaryolu yazılım stres & bellek sızıntısı paketi (Mock / CI)
│   ├── ornek_belge.txt                # Referans Türkçe RAG belgesi
│   └── test_*.py                      # 33 yazılım birim ve güvenlik testi (Mock / CI)
└── .github/workflows/                 # CI sözdizimi, notebook, varlık, link ve gizlilik taramaları
```

</details>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Güvenlik & Lisans

- **Güvenlik ([docs/SECURITY.md](docs/SECURITY.md)):** Sıfır `eval()`, magic-byte MIME & path-traversal doğrulaması, prompt-injection izolasyonu, `TRUSTED_MODEL_IDS` beyaz listesi, oturum izolasyonu ve CI gizli anahtar / PII taraması (**0 sızıntı**).
- **Lisans:** Kaynak kod **[Apache License 2.0](LICENSE)** ile lisanslanmıştır; üçüncü parti açık ağırlıklı modeller kendi lisans koşullarına tabidir.

<div align="center">
<img src="assets/bilgem-logo.svg" alt="BİLGEM AI Monogram" width="42" /><br />
<sub>© 2026 <a href="https://github.com/58yusuf58">@58yusuf58</a> · Apache License 2.0 · <a href="#top">↑ Başa Dön</a></sub>
</div>
