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
  5 Karar Katmanlı BİLGE Çekirdeği · Hibrit RAG &amp; BİLGE-Ground Check · A100-80GB Sıcak Multi-Expert · 60 FPS Async SSE Web Arayüzü
</p>

<br />

<a href="https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/bilgem_v1.ipynb">
  <img src="assets/colab-launch-btn.svg" alt="Open in Google Colab (bilgem_v1.ipynb)" width="440" />
</a>

<br /><br />

<p>
  <img src="https://img.shields.io/badge/Python-3.11+-2FA89B?style=flat-square&labelColor=141211&logo=python&logoColor=ECE8E3" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/PyTorch-BF16%20%7C%20CUDA-EE4C2C?style=flat-square&labelColor=141211&logo=pytorch&logoColor=ECE8E3" alt="PyTorch" />
  <img src="https://img.shields.io/badge/FastAPI-60FPS%20SSE-C87D55?style=flat-square&labelColor=141211&logo=fastapi&logoColor=ECE8E3" alt="FastAPI SSE" />
  <img src="https://img.shields.io/badge/T%C3%9CB%C4%B0TAK%20B%C4%B0LGE-Bilge--1B%205%20Katman-C87D55?style=flat-square&labelColor=141211" alt="TÜBİTAK BİLGE" />
  <img src="https://img.shields.io/badge/Tests-31%2F31%20Pytest%20%7C%208%2F8%20Audit%20%7C%205%2F5%20Stress-2FA89B?style=flat-square&labelColor=141211" alt="Tests Passing" />
  <img src="https://img.shields.io/badge/CUDA-A100%20%7C%20L4%20%7C%20T4-76B900?style=flat-square&labelColor=141211&logo=nvidia&logoColor=ECE8E3" alt="CUDA A100 L4 T4" />
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache%202.0-2FA89B?style=flat-square&labelColor=141211" alt="Apache 2.0" />
  </a>
</p>

</div>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Projenin Amacı ve Özgün Değeri (Standart Sohbet Botlarından Farkı)

Mevcut genel amaçlı sohbet botları ve tek-modelli açık kaynak arayüzler Türkçe belgelerde **yüksek halüsinasyon**, tek GPU üzerinde **CUDA OOM / zombi VRAM çökmesi**, çok dilli modellerde **Çince (CJK) karakter sızıntısı**, alakasız web gürültüsü ve kısa bağlam unutkanlığı gibi ciddi pratik sorunlar yaşamaktadır.

**BİLGEM AI v4.0 Pro**, yalnızca bir dil modeline arayüz giydiren standart bir sohbet botu değil; **TÜBİTAK BİLGEM'in yerli `BILGEM-AI/Bilge-embedding-1B` modelini sistemin 5 farklı karar katmanına yerleştiren**, donanım kapasitesine göre kendini otomatik ölçekleyen, doğrulanabilir ve güvenli bir **Çok-Uzmanlı (Multi-Expert) Türkçe Yapay Zekâ Platformudur**:

| Karşılaştırma Boyutu | Standart Sohbet Botları / Tek-Model Arayüzler | BİLGEM AI v4.0 Pro (Özgün Mimari) |
| :--- | :--- | :--- |
| **Yerli Embedding Rolü** | Hiç yok veya yalnızca basit belge araması | **`BILGEM-AI/Bilge-embedding-1B`** sistemin ana karar vericisidir (**5 katman:** 9-sınıflı Router, Hibrit RAG, Çift Katmanlı Hafıza, Web Benzerlik Kapısı, Ground Check) |
| **Model Mimarisi** | Tek LLM tüm görevlere (sohbet, kod, belge) zorlanır | **Çok-Uzmanlı (Multi-Expert):** Hızlı Türkçe sohbet (`Trendyol-LLM-8B-T1` BF16), derin akıl & kod (`Qwen3-32B/14B`), OCR/görsel (`Qwen2-VL-7B`), görsel üretim (`SDXL` + Görsel Yönetmen) ve deterministik araçlar (`AST+SymPy`, `Europe/Istanbul`) |
| **Halüsinasyon Doğrulaması** | Çıktı kontrolsüz sunulur; uydurma fark edilmez | **BİLGE-Ground Check** her cümleyi kaynaklarla anlamsal + sözcüksel + sayısal çelişki cezasıyla doğrular; Belge modunda kaynak yoksa üretim engellenir |
| **Donanım & Bellek Yönetimi** | Sabit model ayarı; T4/L4'te sık CUDA OOM ve zombi VRAM | **5 Profilli Auto-Tiering** (`A100_80GB_ULTRA` ~52.6 GB sıcak VRAM ↔ `A100_40GB` ↔ `L4_PRO` ↔ `T4_ECO` ↔ `CPU_FALLBACK`), `expandable_segments:True`, `RLock`, OOM fallback ve `ipc_collect()` |
| **Sohbet Hafızası** | Mesaj sayısı arttıkça eski bilgi kaybolur veya VRAM taşar | **Çift Katmanlı Hafıza:** Son 10 mesaj penceresi + taşan turların CPU `float32` BİLGE-1B vektör arşivinden `>= 0.45` geri çağırma + `4096` token tavanı |
| **Türkçe Kalite & Güvenlik** | CJK karakter sızıntısı, İngilizce `<think>`, `eval()` riski | GPU-native **CJK Logits Mask** (`~0.01 ms`), zorunlu Türkçe kapalı `<think>`, sıfır `eval()` AST+SymPy, magic-byte MIME & prompt-injection koruması |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## TÜBİTAK `BILGEM-AI/Bilge-embedding-1B` — 5 Kritik Karar Katmanı

`BILGEM-AI/Bilge-embedding-1B` bu projede tek seferlik bir yardımcı çağrı değil, her kullanıcı isteğinin yaşam döngüsünü yöneten **merkez karar çekirdeğidir**:

| Katman | Mimari Görev | Modül & Algoritma | Ölçülen Etkisi / Eşik |
| :---: | :--- | :--- | :--- |
| **1** | **9-Sınıflı Niyet Yönlendirici (Router)** | [`bilgem_core/router.py`](bilgem_core/router.py) — 9 çok-dilli prototip merkezine kosinüs benzerliği + sinyal füzyonu + kişisel/tuzak soru istisnası | **%100.0 Accuracy** (`19/19`), Macro-F1 **`1.00`**, ortalama **`0.63 ms`** |
| **2** | **Hibrit RAG Belge Arama** | [`bilgem_core/rag.py`](bilgem_core/rag.py) — **%65 BİLGE-1B Semantik** + **%35 Okapi BM25** + **%15 terim kapsama rerank** (PDF/DOCX/TXT/MD/CSV) | Sayfa numaralı yüksek isabetli erişim, magic-byte & injection korumalı |
| **3** | **Uzun Süreli Anlamsal Hafıza** | [`bilgem_core/session.py`](bilgem_core/session.py) — Son `10` mesaj dışına çıkan eski turlar CPU `float32` vektör arşivinde tutulur | Kosinüs **`>= 0.45`** geri çağırma (24 tur sonra `0.53` skorla hatırlama, **0 ek VRAM**) |
| **4** | **Akıllı Web Benzerlik Kapısı** | [`bilgem_core/engine.py`](bilgem_core/engine.py) — DuckDuckGo (`ddgs`) + TR Wikipedia sonuçlarını sorguyla karşılaştırır | **`< 0.45`** alakasız web sayfaları bağlama hiç girmeden elenir |
| **5** | **BİLGE-Ground Check Doğrulama** | [`bilgem_core/ground_check.py`](bilgem_core/ground_check.py) — Yanıttaki her iddiayı `%55` semantik + `%45` sözcüksel − `0.35` sayısal çelişki cezasıyla puanlar | Destekli/kısmi/desteksiz sayımı, **`%100`** uyumlu kaynak doğrulama, `< %50` yeniden üretim uyarısı |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Sistem Mimarisi

```mermaid
flowchart LR
    U["Kullanıcı Tarayıcısı\n(Modern Pro SPA · 7 Mod · 4 Tema · rAF 60fps)"] --> CF["Cloudflare Quick Tunnel\n(trycloudflare.com)"]
    CF --> API["FastAPI + Uvicorn Async SSE\n(/api/chat · /api/upload · /api/stop · /api/vram/clear)"]
    API --> R["TÜBİTAK BİLGE-1B (5 Katman)\nRouter · Hibrit RAG · Uzun Hafıza · Web Kapısı"]
    R --> TR["Türkçe Uzman\nTrendyol-LLM-8B-T1 (BF16)\nHızlı Sohbet · Kişisel/Tuzak"]
    R --> Q32["Derin Akıl & Kodlama\nQwen3-32B / 14B (SDPA)\nGPU CJK Mask · Türkçe Think · AST"]
    R --> VIS["Çoklu-Ortam Katmanı\nQwen2-VL-7B (OCR/Analiz)\nSDXL + Görsel Yönetmen"]
    R --> TOOL["Deterministik Araçlar\nAST+SymPy · Europe/Istanbul · DDGS"]
    Q32 --> GC["BİLGE-Ground Check\n& Sıfır CJK / Meta Koruması"]
    TR --> OUT["60 FPS Async SSE Yanıt Akışı"]
    GC --> OUT
    VIS --> OUT
    TOOL --> OUT
```

<div align="center">
  <img src="assets/architecture.png" alt="BİLGEM AI v4.0 Pro Sistem Mimarisi" width="98%" />
</div>

> Ayrıntılı mimari tasarım, donanım karar ağaçları, sorun giderme ve güvenlik katmanları için **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**, **[docs/HARDWARE.md](docs/HARDWARE.md)**, **[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)** ve **[docs/SECURITY.md](docs/SECURITY.md)** belgelerini inceleyin.

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Öne Çıkan Özellikler

- **🧠 Çok-Uzmanlı (Multi-Expert) A100-80GB Mimarisi:** `VRAM >= 60 GB` algılandığında 5 uzman eşzamanlı sıcak VRAM'de tutulur (~52.6 / 80 GB, **sıfır model değişim beklemesi**): `Bilge-embedding-1B` + `Qwen3-32B` (derin analiz/kodlama) + `Trendyol-LLM-8B-T1` (native BF16 Türkçe sohbet uzmanı) + `Qwen2-VL-7B` + `SDXL-Base 1.0`.
- **💬 Modern Pro Web SPA Arayüzü (60 FPS Akış):** Katlanabilir sohbet geçmişi kenar çubuğu (`localStorage` + backend `/sync`), `requestAnimationFrame` (`35 ms`) tamponlu 60 FPS akış, her balonda **Kopyala**, **↻ Yeniden Üret**, **🔊 Türkçe TTS**, **✏️ Düzenle**, girişte **📎 Sürükle-Bırak**, **🎤 Türkçe STT** ve kısayollar (`Enter`, `Shift+Enter`, `Esc`, `Ctrl+K`).
- **⚙️ 4 Sekmeli Ayarlar Paneli (`localStorage`):** 4 tema (**Pro Bakır & Obsidyen**, **Gece Safiri**, **Zümrüt Koyu**, **Minimal Açık**), yazı boyutu, kalıcı **Özel Talimatlar**, **Temperature** (`0.0–1.2`), **Yanıt Uzunluğu**, **Konuşma Tonu**, Web Audio bildirim sesi, masaüstü bildirimi, **Markdown (`.md`) / JSON dışa aktarma** ve tek tıkla **VRAM Temizle**.
- **🎨 Stil & Cinsiyet Kilitli Görsel Üretimi:** Sessiz **LLM Görsel Yönetmen** + deterministik guardrail (`_apply_visual_locks`), karakterleri fiziksel ayrıntılarla tarif eder (dizi/film → `photorealistic, 85mm`; anime → `2D anime key visual, cel shaded`), cinsiyet kilidi ve aktif `negative_prompt` (`guidance_scale > 0`) uygular; arayüzde yalnızca Türkçe istem görünür.
- **🛡️ GPU-Native CJK Engeli, Türkçe Düşünme & Kişisel İstisna:** Model yüklenirken oluşturulan GPU `LogitsProcessor` (`~0.01 ms`) + akış filtresi `[\u4e00-\u9fff]` sızıntısını %100 engeller; `<think>` zorunlu Türkçe ve varsayılan kapalı `<details>` akordeonundadır; `"ben kimim"`, `"selam"` gibi sorular Araştırma modunda bile web/uzun düşünme çalıştırmadan Türkçe Uzman'a gider.
- **⚡ Sıfır Zombi VRAM & Bellek Sıkıştırma:** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `device_map={"": 0}`, `SDPA`, `enable_vae_slicing()` + `enable_attention_slicing()`, iptal/hata/kapanışta `try...finally` + `ipc_collect()` ve `4096` token kayan pencere.

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Donanım Otomatik Ölçekleme Tablosu

`HardwareManager` gerçek GPU belleğini (`torch.cuda.mem_get_info`) ölçerek 5 profilden en uygununu otomatik seçer ([docs/HARDWARE.md](docs/HARDWARE.md)):

| Profil | Hedef Donanım | Merkez & Akıl Yürütme | Türkçe Uzman & Çoklu-Ortam | VRAM Politikası |
| :--- | :--- | :--- | :--- | :--- |
| **`A100_80GB_ULTRA`** *(Hedef Multi-Expert)* | A100 80GB / H100 (`>= 60 GB`) | `Bilge-1B` (BF16) + `Qwen3-32B` (4-bit NF4, `16K` ctx) | **`Trendyol-LLM-8B-T1`** (Native BF16) + `Qwen2-VL-7B` (`768px`) + `SDXL-Base 1.0` (`DPMSolver`, 20 adım, `guidance=6.5`) | **5 uzman sıcak VRAM'de (~52.6 / 80 GB, sıfır swap)** |
| **`A100_40GB`** | A100 40GB (`35–60 GB`) | `Bilge-1B` + `Qwen3-32B` (4-bit NF4, `12K` ctx) | Talep üzerine `Qwen2-VL-7B` (`768px`) & `SDXL-Base 1.0` (`DPMSolver`, `guidance=6.5`) | Kontrollü eşzamanlı (`3.0 GB` pay) |
| **`L4_PRO`** | NVIDIA L4 24GB (`19.5–35 GB`) | `Bilge-1B` + `Qwen3-14B` (4-bit NF4, `8K` ctx) | Talep üzerine `Qwen2-VL-7B` (`768px`) & `SDXL-Turbo` (`768px`, 4 adım, `guidance=1.5`) | Görsel üretim öncesi LLM/VLM tam temizlik |
| **`T4_ECO`** | NVIDIA T4 16GB (`10–19.5 GB`) | `Bilge-1B` + `Trendyol-LLM-8B-T1` (4-bit) / `Qwen3-8B` fallback | `Qwen2-VL-7B` (`512px`) + `SDXL-Turbo` (`float16+fp16`, `512px`, 4 adım, `guidance=1.5`) | Agresif `del` + GC + `ipc_collect()` swap |
| **`CPU_FALLBACK`** | GPU yok / `< 10 GB` | Yerel deterministik `LocalBilgeEmbedder` | Ağır modeller zorla yüklenmez | Router, Hibrit RAG, Hafıza, Ground Check, AST+SymPy & Web UI tam çalışır |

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

### Canlı Pro Web Arayüzü Ekran Görüntüleri

| Genel Sohbet & AST+SymPy (Pro Bakır & Obsidyen) | 4 Sekmeli Tema & Ayarlar Modalı |
| :---: | :---: |
| ![Genel Sohbet](assets/screenshots/01_genel_sohbet.png) | ![Tema ve Ayarlar](assets/screenshots/02_tema_ayarlari.png) |

| Belge RAG & BİLGE-Ground Check (%100) | Kodlama, Kapalı Türkçe Think & Syntax Highlight | Minimal Açık Tema & Araştırma |
| :---: | :---: | :---: |
| ![Belge RAG ve Ground Check](assets/screenshots/03_belge_rag_hafiza.png) | ![Kodlama Modu](assets/screenshots/04_kodlama_onizleme.png) | ![Minimal Açık Tema](assets/screenshots/05_acik_tema_kagit.png) |

### Görsel Üretim & Görsel İnceleme (OCR) Örnekleri

| Üretilen Görsel (`assets/uretilen_gorsel.png`) | İncelenen Görsel & OCR (`assets/incelenen_gorsel.png`) |
| :---: | :---: |
| ![Üretilen Görsel](assets/uretilen_gorsel.png) | ![İncelenen Görsel](assets/incelenen_gorsel.png) |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Test, Denetim ve Stres Doğrulama Sonuçları

| Test Paketi | Sonuç | Kapsam |
| :--- | :---: | :--- |
| **`pytest -v tests/`** | **31 / 31 PASS** | Router, Hibrit RAG, Ground Check, Çift Katmanlı Hafıza, Donanım/OOM, AST+SymPy, FastAPI 60 FPS Async SSE, tüm 7 mod + ayarlar HTTP doğrulaması, 5 BİLGE karar katmanı uçtan uca testi ve Notebook JSON/AST doğrulama |
| **[`tests/run_full_audit.py`](tests/run_full_audit.py)** | **8 / 8 PASS** | Sözdizimi/AST/notebook, FastAPI SSE başlıkları & DOM `...` temizliği, Multi-Expert & `expandable_segments:True`, `guidance_scale > 0` + negative prompt, Türkçe düşünme & kapalı `<details>`, 0 CJK / 0 iç etiket, kişisel istisna, saf BİLGEM AI markası & JS `node --check` |
| **[`tests/stress_test.py`](tests/stress_test.py)** | **5 / 5 PASS** | 24 ardışık tur + BİLGE uzun hafıza (`ORION-99`), 6 mod geçişi + VRAM swap, Patrick Jane / Natsuki Subaru / Spider-Man stil & cinsiyet kilidi, race condition + Abort + bozuk dosya + CJK/meta sıfır sızıntı, `tracemalloc` bellek sabitliği (`+0.04 MB`, `0` hayalet klasör) |
| **[`tests/bilgem_test_raporu.md`](tests/bilgem_test_raporu.md)** | **14 / 14 PASS** | 14 senaryolu (Girdi, Beklenen/Gerçek Çıktı, BİLGE Rolü/Skoru) tablo, [`tests/ornek_belge.txt`](tests/ornek_belge.txt) çıktıları ve **8 maddelik "Karşılaşılan Sorunlar ve Çözümler"** mühendislik günlüğü |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Kullanılan Kütüphaneler ve Temel Bağımlılıklar (`requirements.txt`)

Tüm bağımlılıklar [`requirements.txt`](requirements.txt) dosyasında sürümleriyle birlikte sabitlenmiştir:

| Kategori | Paketler (`requirements.txt`) | Kullanım Amacı |
| :--- | :--- | :--- |
| **Web API & Async SSE** | `fastapi`, `uvicorn[standard]`, `python-multipart`, `pydantic`, `httpx`, `python-dotenv` | Asenkron REST + SSE akışı, çoklu dosya yükleme, Pydantic v2 şema doğrulama, ortam yönetimi |
| **Derin Öğrenme & BİLGE-1B** | `torch`, `torchvision`, `transformers`, `sentence-transformers`, `accelerate`, `bitsandbytes`, `huggingface-hub`, `hf_transfer` | `Bilge-embedding-1B` vektörleştirme, 4-bit NF4 / native BF16 çıkarım, GPU-native CJK LogitsProcessor, SDPA |
| **Çoklu-Ortam (VLM & SDXL)** | `diffusers`, `pillow` | `Qwen2-VL-7B` görsel inceleme/OCR, `SDXL-Base 1.0` / `SDXL-Turbo` görsel üretimi ve görsel doğrulama |
| **Belge, Web, Matematik & Saat** | `pymupdf`, `pypdf`, `python-docx`, `ddgs`, `beautifulsoup4`, `requests`, `sympy`, `tzdata`, `psutil` | Sayfa numaralı PDF/DOCX/TXT/MD/CSV okuma, API anahtarsız web araması & HTML temizleme, sıfır `eval()` matematik, `Europe/Istanbul` saat, RAM/telemetri |
| **Test & Raporlama** | `pytest`, `fpdf2` | Otomatik birim/entegrasyon test paketi ve test PDF üretimi |

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## 3 Adımda Hızlı Kurulum ve Çalıştırma

### Google Colab (Önerilen — A100 / L4 / T4)
1. Üstteki **Open in Colab** butonundan **[`bilgem_v1.ipynb`](bilgem_v1.ipynb)** defterini açın ve **A100** (önerilen), **L4** veya **T4 GPU** seçin.
2. Colab **Secrets** bölümüne `HF_TOKEN` ekleyin (ekli değilse `bl237_auth` hücresi etkileşimli Hugging Face girişi açar).
3. **Çalışma zamanı → Tümünü çalıştır** deyin ve oluşan `https://....trycloudflare.com` adresini açın.

### Yerel Kurulum, Testler & Sunucu ([docs/INSTALLATION.md](docs/INSTALLATION.md))

```bash
# 1. Depoyu klonla ve sanal ortam oluştur
git clone https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL.git
cd Yapay_zeka_uygulamalar-_BL237_FINAL
python -m venv .venv
pip install -r requirements.txt

# 2. Tüm doğrulama, denetim ve stres testlerini çalıştır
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
├── bilgem_v1.ipynb                  # Google Colab A100/L4/T4 FastAPI + Cloudflare Tunnel defteri (temiz çıktılı)
├── README.md
├── requirements.txt
├── CHANGELOG.md
├── LICENSE
├── .env.example
├── .gitignore
├── bilgem_core/                     # Modüler çekirdek mimari (v5.4.0) + Modern Pro SPA
│   ├── __init__.py                  # PYTORCH_CUDA_ALLOC_CONF & paket giriş noktası
│   ├── schemas.py                   # Pydantic v2 veri sözleşmeleri
│   ├── hardware.py                  # HardwareManager & thread-safe Multi-Expert ModelManager
│   ├── router.py                    # 9 sınıflı BİLGE-1B yönlendirici + kişisel/tuzak istisnası
│   ├── rag.py                       # DocumentProcessor + Okapi BM25 + HybridRAGPipeline
│   ├── ground_check.py              # İddia bazlı BİLGE-Ground Check doğrulayıcı
│   ├── tools.py                     # AST+SymPy safe_math, Europe/Istanbul DateTime, WebResearch
│   ├── modes.py                     # 7 mod, Türkçe <think>, CJK/meta temizleyici, Görsel Yönetmen kilitleri
│   ├── session.py                   # Çift Katmanlı Hafıza (DualLayerMemory), LRU izolasyon & Telemetri
│   ├── engine.py                    # BilgemPlatform (Multi-Expert SSE, GPU CJK LogitsProcessor, sıfır zombi VRAM)
│   ├── server.py                    # FastAPI + Uvicorn Async SSE + Cloudflare Quick Tunnel sunucusu
│   └── web/                         # Modern Pro SPA (index.html, styles.css, app.js)
├── assets/                          # Banner, logo, güncel mimari diyagram, ekran görüntüleri ve görsel örnekler
├── docs/                            # ARCHITECTURE, HARDWARE, INSTALLATION, SECURITY, TROUBLESHOOTING
├── tests/
│   ├── bilgem_test_raporu.md        # 14 senaryolu test tablosu + Karşılaşılan Sorunlar ve Çözümler
│   ├── run_full_audit.py            # 8 zorunlu çıkış kriteri tam otonom denetim betiği
│   ├── stress_test.py               # 5 senaryolu kapsamlı stres & bellek sızıntısı paketi
│   ├── ornek_belge.txt              # Referans Türkçe RAG belgesi
│   └── test_*.py                    # 31 birim ve entegrasyon testi
└── .github/workflows/               # CI sözdizimi, notebook, varlık, link ve gizlilik taramaları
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
