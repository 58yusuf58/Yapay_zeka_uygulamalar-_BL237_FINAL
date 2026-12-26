<a id="top"></a>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bilgem-banner-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/bilgem-banner-light.svg" />
  <img src="assets/bilgem-banner-dark.svg" alt="BİLGEM AI v4.0 Pro Banner" width="100%" />
</picture>

<br />
<br />

**BİLGEM AI**, kendi PDF/Word belgelerinizi okuyup analiz edebilen, güncel sorularda interneti araştıran, kod yazabilen, uzun metinleri özetleyen ve sohbet boyunca söylediklerinizi unutmayan ücretsiz, açık kaynaklı bir Türkçe yapay zekâ asistanıdır. Bilgisayarınıza ağır kurulum yapmadan doğrudan **Google Colab** üzerinden ücretsiz **T4 GPU** ile çalışır.

<br />



<a href="https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/notebooks/bilgem_colab_server.ipynb">
  <img src="assets/colab-launch-btn.svg" alt="Google Colab'da Tek Tıkla Başlat" width="480" />
</a>

<br />

> **3 Adımda Kullanıma Hazır:**
> **1.** Yukarıdaki butona tıkla → **2.** Üst menüden **Çalışma Zamanı → T4 GPU** seç ve **Tümünü Çalıştır**'a bas → **3.** Ekranda çıkan `trycloudflare.com` linkine tıkla ve kullanmaya başla.
>
> *İpucu: Kısıtlı modeller veya hız limiti için ücretsiz **Read** Hugging Face token'ınızı [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) adresinden alıp Colab Secrets (`HF_TOKEN`) bölümüne ya da defterdeki giriş kutusuna ekleyebilirsiniz.*

<br />

<p>
  <img src="https://img.shields.io/badge/S%C3%BCr%C3%BCm-v4.0%20Pro-D98245?style=flat-square&labelColor=17181C" alt="Sürüm v4.0 Pro" />
  <img src="https://img.shields.io/badge/Python-3.11+-2FA89B?style=flat-square&labelColor=17181C&logo=python&logoColor=ECE8E1" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/FastAPI-Async%20SSE-2FA89B?style=flat-square&labelColor=17181C&logo=fastapi&logoColor=ECE8E1" alt="FastAPI" />
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/Lisans-Apache%202.0-D98245?style=flat-square&labelColor=17181C" alt="Apache 2.0" />
  </a>
</p>

</div>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Ne İşe Yarar?

1. **Doğal Türkçe Sohbet & Hafıza:** Akıcı Türkiye Türkçesiyle konuşur; adınızı, tercihlerinizi, kod kısıtlarınızı ve 15–20 tur önceki konuşmaları oturum bazlı **3 katmanlı hafıza** ile hatırlar.
2. **Belge Okuma ve Analiz (PDF/Word/TXT):** `+` butonuyla yüklediğiniz PDF, DOCX, TXT, MD ve CSV belgelerini milisaniyeler içinde tarar, kaynak göstererek analiz eder ve belgede olmayan bilgiyi uydurmaz.
3. **Güncel Web Araştırması:** Güncel haber, kur, oyun veya teknik sorularda web sayfalarını gerçekten okuyup özetler; güvenilir kaynak (`>= %35`) bulamazsa uydurma yapmadan açıkça belirtir.
4. **Kod Yazma & Canlı Önizleme:** Python, JavaScript, SQL, C# ve HTML/CSS kodları yazar; HTML/JS oyun ve tasarımlarını doğrudan arayüz içinde **Önizle** penceresinde klavye odağıyla çalıştırır.
5. **5 Farklı Görsel Tema & Sade Arayüz:** Tek tıkla 4 uzman mod (`Genel`, `Analist`, `Kodlama`, `Özetleyici`), 5 hazır renk teması, özel vurgu rengi, çoklu sohbet geçmişi ve `.md` dışa aktarma sunar.

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Arayüzden Görüntüler

<div align="center">
  <img src="assets/theme-swatches.svg" alt="5 Hazır Sohbet Teması Palet Şeridi" width="100%" />
</div>

<br />

| Görünüm | Görünüm |
| :---: | :---: |
| ![Genel Sohbet](docs/screenshots/01_genel_sohbet.png)<br />**1. Genel Sohbet (`Bakır Grafit`):** Sade editöryal mesaj akışı, SVG BİLGE monogramı ve dinamik motor durumu. | ![Tema Ayarları](docs/screenshots/02_tema_ayarlari.png)<br />**2. Ayarlar Paneli (`⚙️`):** 5 hazır tema, özel vurgu renk seçici, yazı boyutu, aralık ve noktalı doku ayarı. |
| ![Belge RAG ve Hafıza](docs/screenshots/03_belge_rag_hafiza.png)<br />**3. Belge Analizi & 3 Katmanlı Hafıza (`Orman Adaçayı`):** Belge kaynak çekmecesi, Analist modu ve canlı Hafıza paneli. | ![Kodlama ve Canlı Önizleme](docs/screenshots/04_kodlama_onizleme.png)<br />**4. Kodlama & Canlı Önizleme (`Bakır Grafit`):** Sözdizimi renklendirmeli kod bloğu ve etkileşimli canlı önizleme penceresi. |

<div align="center">

![Kağıt Açık Tema](docs/screenshots/05_acik_tema_kagit.png)

**5. Kağıt (Açık Tema):** Gündüz kullanımı için yüksek kontrastlı kırık beyaz okuma ve kod görünümü.

</div>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

## Meraklısı İçin Teknik Detaylar

<details>
<summary><strong>Sistem Mimarisi (Hafif T4 Ajan + 3 Katmanlı Hafıza)</strong></summary>

<br />

```mermaid
flowchart LR
    U["Kullanıcı Tarayıcısı<br/>5 Temalı Editöryal UI"] -->|"HTTPS / SSE"| CF["Cloudflare Quick Tunnel"]
    CF --> API["FastAPI Pre-Load Sunucu<br/>(backend/main.py)"]
    API --> MEM["3 Katmanlı Hafıza<br/>(backend/memory.py)"]
    API --> AGT["Hafif T4 Ajanı & Router<br/>(backend/agent.py)"]
    AGT -->|"Fast-Path"| CHAT["Doğrudan Sohbet / Bilgi"]
    AGT -->|"Birleşik Soru"| DEC["Alt Soru Ayrıştırıcı"]
    AGT -->|"rag (>= 0.45)"| RAG["PyMuPDF + Bilge-1B Hibrit RAG"]
    AGT -->|"web (>= 0.35)"| WEB["ddgs + Wikipedia TR + BeautifulSoup"]
    AGT -->|"code"| CODE["Kodlama + AST/Canvas Doğrulayıcı"]
    AGT -->|"math / time"| DET["AST Matematik & TR Zaman (UTC+3)"]
    MEM --> LLM["Qwen3-8B (4-bit · Colab T4)<br/>Dinamik stop_ids · output_guard"]
    CHAT --> LLM
    DEC --> LLM
    RAG --> LLM
    WEB --> LLM
    CODE --> LLM
    LLM -->|"SSE Stream (stage / sources / token / replace / done)"| U
```

</details>

<details>
<summary><strong>⚡ Çok Modlu Gradio Defteri: BİLGEM AI v3.0 (A100 Ultra Boost + Otomatik T4 Uyumlu · <code>bilgem_v1.ipynb</code>)</strong></summary>

<br />

Görsel inceleme (VLM) ve görsel üretme (SDXL) özelliklerini tek defterde isteyen kullanıcılar için kök dizindeki [`bilgem_v1.ipynb`](bilgem_v1.ipynb) defteri **A100 Ultra Boost + Otomatik T4 Uyumlu** Auto-Tiering mimarisiyle çalışır:

<p>
  <a href="https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/bilgem_v1.ipynb">
    <img src="https://img.shields.io/badge/Google%20Colab-bilgem__v1.ipynb%20(A100%20%2F%20T4)-D98245?style=flat-square&labelColor=17181C&logo=googlecolab&logoColor=D98245" alt="Open bilgem_v1.ipynb In Colab" />
  </a>
</p>

| Özellik | ⚡ A100 Ultra Boost (`VRAM ≥ 35 GB`) | 🟢 Otomatik T4 Uyumlu (`VRAM < 35 GB`) |
| :--- | :--- | :--- |
| **Donanım & Hassasiyet** | `TF32` + `BF16`, 4 model eşzamanlı VRAM'de (~25 GB, 0 sn geçiş) | `FP16`, Tek Aktif Eklenti (`clear_vram` ile OOM korumalı) |
| **Merkez Router & RAG** | `BILGEM-AI/Bilge-embedding-1B` (`top_k=6`) | `BILGEM-AI/Bilge-embedding-1B` (`top_k=3`) |
| **Türkçe LLM (Streaming)** | `Qwen/Qwen2.5-14B-Instruct` (4-bit NF4, `sdpa`, `768` token, `TextIteratorStreamer`) | `ytu-ce-cosmos/Turkish-Llama-8b-DPO-v0.1` (4-bit NF4, `250` token, `TextIteratorStreamer`) |
| **Görsel İnceleme (VLM)** | `Qwen/Qwen2-VL-7B-Instruct` (4-bit NF4, `1024×1024`, `384` token) | `Qwen/Qwen2-VL-7B-Instruct` (4-bit NF4, `512×512`, `256` token) |
| **Görsel Üretme** | `stabilityai/stable-diffusion-xl-base-1.0` (`1024×1024`, 25 adım, CFG `7.5`) | `stabilityai/sdxl-turbo` (`512×512`, 2 adım, CFG `0.0`) |

</details>

<details>
<summary><strong>Kullanılan Modeller &amp; Teknoloji Tablosu</strong></summary>

<br />

| Bileşen | Model / Kütüphane | Görev | Ortam | Lisans |
| :--- | :--- | :--- | :--- | :--- |
| **Embedding & Hafıza** | [`BILGEM-AI/Bilge-embedding-1B`](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) | Türkçe RAG, web skorlama ve semantik sohbet içi geri çağırma | Colab T4 CUDA `FP16` | Model Kartı Lisansı (TÜBİTAK BİLGEM) |
| **Üretim LLM** | [`unsloth/Qwen3-8B-bnb-4bit`](https://huggingface.co/unsloth/Qwen3-8B-bnb-4bit) | Türkçe sohbet, birleşik soru sentezi, analiz ve kodlama | Colab T4 Hazır `4-bit` (~5.5 GB) | Apache 2.0 |
| **API & Akış** | `FastAPI` + `Uvicorn` | Asenkron REST ve gerçek zamanlı SSE token akışı | Python 3.11+ | MIT / BSD |
| **Belge Okuma** | `PyMuPDF (fitz)` + `python-docx` + `pypdf` | PDF, DOCX, TXT, MD, CSV hızlı metin çıkarımı | CPU / C++ | AGPL / MIT / BSD |
| **Web Okuma** | `ddgs` + `httpx` + `BeautifulSoup4` + Wikipedia API | Arama, 4 sn timeout ile HTML temizleme ve `>= 0.35` filtre | Asenkron HTTP | MIT / BSD |
| **Canlı Tünel** | `Cloudflare Quick Tunnel` (`cloudflared`) | Hesap/token gerektirmeyen canlı HTTPS yayını | Colab T4 | Apache 2.0 |

</details>

<details>
<summary><strong>API Endpoint Listesi</strong></summary>

<br />

| Metot | Uç Nokta | Açıklama |
| :--- | :--- | :--- |
| `GET` | `/` | 5 temalı önbelleksiz web arayüzünü sunar. |
| `GET` | `/api/health` | Motor durumu (`cuda_8b` / `no_llm`), VRAM, PDF motoru ve eşik ayarlarını döndürür. |
| `GET` | `/api/modes` | 4 tek tıkla asistan modunun (`genel`, `analist`, `kodlama`, `ozetleyici`) ayarlarını döndürür. |
| `POST` | `/api/chat` | Ajan, 3 katmanlı hafıza, RAG ve web okuma destekli tek JSON yanıt üretir. |
| `POST` | `/api/chat/stream` | `stage`, `sources`, `token`, `replace` ve `done` olaylarını gerçek zamanlı SSE akıtır. |
| `GET` | `/api/memory/{session_id}` | Oturumun 3 katmanlı hafıza özetini (gerçekler, tur, semantik indeks) döndürür. |
| `POST` | `/api/memory/{session_id}/sync` | İstemci `localStorage` geçmişini arka uç oturum hafızasıyla senkronize eder. |
| `DELETE` | `/api/memory/{session_id}` | Oturuma ait 3 katmanlı hafızayı tamamen sıfırlar. |
| `POST` | `/api/attachments/prepare` | `+` butonuyla eklenen belgeyi PyMuPDF ile okur ve vektörleştirir. |
| `GET` | `/api/documents` | Bilgi havuzundaki kaynakları ve parça sayılarını listeler. |
| `POST` | `/api/documents/upload` | Birden fazla belgeyi (`PDF`, `DOCX`, `TXT`, `MD`, `CSV`) yükler ve indeksler. |
| `POST` | `/api/documents/text` | Ham metni parçalayıp bilgi havuzuna ekler. |
| `DELETE` | `/api/documents/{source_name}` | Seçilen kaynağı bilgi havuzundan kaldırır. |
| `POST` | `/api/documents/reset` | Bilgi havuzunu başlangıç örnek belgelerine sıfırlar. |

</details>

<details>
<summary><strong>Proje Klasör Yapısı</strong></summary>

<br />

```text
Yapay_zeka_uygulamalar-_BL237_FINAL/
├── .github/workflows/ci.yml             # Sözdizimi, notebook kapısı, SVG, link & gizlilik CI
├── assets/
│   ├── bilgem-banner-dark.svg           # Koyu tema banner (Bakır Grafit)
│   ├── bilgem-banner-light.svg          # Açık tema banner (Kağıt)
│   ├── bilgem-logo.svg                  # Geometrik BİLGE monogramı
│   ├── colab-launch-btn.svg             # Belirgin Google Colab başlatma butonu
│   ├── divider.svg                      # Minimalist ayırıcı çizgi
│   ├── social-preview.png               # GitHub sosyal paylaşım kapağı (1280x640)
│   └── theme-swatches.svg               # 5 hazır tema önizleme şeridi
├── backend/
│   ├── agent.py                         # Hafif T4 ajanı: birleşik soru, kod doğrulayıcı/onarım, output_guard
│   ├── bilge_engine.py                  # cuda_8b | no_llm çekirdek motor, dinamik Qwen3 stop_ids, SSE
│   ├── config.py                        # .env yapılandırma (0.45 RAG / 0.35 Web eşiği)
│   ├── document_store.py                # PyMuPDF (fitz) + DOCX/TXT/MD/CSV okuma ve parçalama
│   ├── main.py                          # FastAPI REST, SSE ve oturum hafızası uç noktaları
│   ├── memory.py                        # 3 katmanlı oturum izoleli hafıza + zamir çözümleyici
│   ├── schemas.py                       # Pydantic v2 istek/yanıt modelleri
│   └── tools.py                         # AST matematik, UTC+3 zaman, ddgs + Wikipedia + BeautifulSoup
├── docs/
│   ├── screenshots/                     # 5 güncel arayüz ekran görüntüsü
│   ├── PROJE_RAPORU.md                  # Teknik mimari raporu
│   └── test_raporu.md                   # Otomatik test, Playwright görsel & 120 senaryo raporu
├── frontend/
│   ├── app.js                           # Multi-Chat, 5 tema, Hafıza popover, SSE & klavye odaklı Önizle
│   ├── index.html                       # Parlamasız tema yükleyici, dinamik motor durumu, 0.45 eşiği
│   └── styles.css                       # 5 temalı CSS değişkenleri & duyarlı editöryal akış
├── notebooks/
│   └── bilgem_colab_server.ipynb        # Sert GPU/llm_ready kapılı Colab T4 canlı sunucu defteri
├── tests/
│   ├── run_and_report.py                # Otomatik docs/test_raporu.md üreticisi
│   ├── test_100_prompts.py              # 100 senaryo + 20 turlu hafıza stres testi (yerel & canlı Colab)
│   ├── test_diverse_prompts.py          # 5 alanda 24 rastgele & tuzak senaryo testi
│   ├── test_suite.py                    # 23 çekirdek API, güvenlik, RAG ve stop_ids testi
│   ├── test_trap_stress.py              # 32 bağımsız tuzak stres testi (liderler, oyunlar, dizi/film, öncül)
│   └── test_ui_visual.py                # Playwright 3 çözünürlük x 5 tema görsel & E2E denetimi
├── .env.example
├── .gitignore
├── CHANGELOG.md
├── LICENSE
├── README.md
├── bilgem_v1.ipynb                      # v3.0 Çok Modlu Gradio (A100 Ultra Boost + Otomatik T4 Uyumlu)
└── requirements.txt
```

</details>

<details>
<summary><strong>Test &amp; Performans Metrikleri (Yerel Boru Hattı vs. Canlı Colab T4)</strong></summary>

<br />

- **Dürüst Test Ayrımı:** Yerel bilgisayarda 8B model yüklenmez (`engine_mode="no_llm"`). Yerel testler gerçek FastAPI boru hattını, ajan yönlendirmesini, 3 katmanlı hafızayı, belge indekslemeyi, web filtresini ve Playwright arayüzünü doğrular; gerçek dil modeli kalitesi ise yalnızca canlı **Colab T4 (`cuda_8b`)** sunucusunda `BILGEM_LIVE_URL` ile ölçülür.
- **Otomatik Test Paketleri:**
  - `tests/test_suite.py` — 23 çekirdek API, belge, AST güvenlik, dinamik `stop_ids` ve SSE testi
  - `tests/test_diverse_prompts.py` — 5 temel alanda 24 rastgele/tuzak senaryo testi
  - `tests/test_100_prompts.py` — 10 kategori × 10 soru + 20 turlu hafıza stres testi (**120 senaryo**)
  - `tests/test_trap_stress.py` — 4 kategori × 8 soru = **32 bağımsız tuzak stres testi** (her biri izole oturum)
  - `tests/test_ui_visual.py` — Playwright ile `1920x1080`, `1366x768`, `390x844` ve 5 temada görsel/E2E testi
- Tüm ayrıntılı sonuçlar ve ölçümler için **[docs/test_raporu.md](docs/test_raporu.md)** dosyasını inceleyebilirsiniz.

```bash
# Yerel boru hattı ve Playwright görsel testleri (no_llm)
pytest -v tests/test_suite.py tests/test_diverse_prompts.py tests/test_100_prompts.py tests/test_trap_stress.py tests/test_ui_visual.py

# Canlı Colab T4 Qwen3-8B üzerinde 120 senaryo + 32 bağımsız tuzak testini çalıştırma
BILGEM_LIVE_URL=https://ornek.trycloudflare.com python tests/test_100_prompts.py
BILGEM_LIVE_URL=https://ornek.trycloudflare.com python tests/test_trap_stress.py
```

</details>

<details>
<summary><strong>Sık Sorulan Sorular &amp; Sorun Giderme</strong></summary>

<br />

- **Colab'da `HF_TOKEN` nereye eklenir?**
  Colab sol menüsündeki **Secrets (Anahtar)** bölümüne `HF_TOKEN` adıyla ekleyin ve *Not defteri erişimi* düğmesini açın. Token hiçbir kod hücresine yazılmaz.
- **Colab defteri hata verip tüneli açmıyorsa?**
  Defterde sert güvenlik kapısı vardır: `T4 GPU` seçili değilse veya `Qwen3-8B` yüklenemezse (`llm_ready=False`) tünel açılmaz ve `/tmp/uvicorn.log` içindeki `[BİLGE DEBUG]` nedeni doğrudan ekrana basılır. **Çalışma Zamanı → T4 GPU** seçili olduğundan emin olun.
- **İlk açılış neden ~2–3 dakika sürer?**
  `hf_transfer` ile `Bilge-embedding-1B` ve hazır 4-bit `Qwen3-8B` (~5.5 GB) ilk seferde Colab GPU belleğine ön yüklenir; hazır olunca tüm yanıtlar anında akmaya başlar.
- **`trycloudflare.com` linki ilk saniyede açılmıyorsa?**
  DNS yayılımı için 10–15 saniye bekleyip yenileyin veya Gizli Sekme deneyin.
- **Arayüzde "LLM Bağlı Değil" uyarısı ne demek?**
  Sunucu GPU'suz (`no_llm`) ortamda çalışıyor demektir; sahte yanıt üretmek yerine şeffaf biçimde Colab T4 bağlantısı gerektiğini bildirir.

</details>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

<div align="center">

<img src="assets/bilgem-logo.svg" alt="BİLGEM AI Monogram" width="44" />

<br />

<sub>Açık kaynak (<a href="LICENSE">Apache License 2.0</a>) · Geliştirici: <a href="https://github.com/58yusuf58">@58yusuf58</a> · <a href="CHANGELOG.md">Sürüm Geçmişi</a> · <a href="docs/test_raporu.md">Test Raporu</a> · <a href="#top">↑ Başa Dön</a></sub>

</div>
