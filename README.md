<a id="top"></a>

<div align="center">

<img src="assets/hero_banner.svg" alt="BİLGEM AI — Türkçe Multimodal Yapay Zekâ Asistanı" width="100%" />

<br /><br />

<p>
  <img src="assets/badges/python.svg" alt="Python 3.11+" />
  <img src="assets/badges/pytorch.svg" alt="PyTorch CUDA BF16 FP16" />
  <img src="assets/badges/fastapi.svg" alt="FastAPI Async SSE" />
  <img src="assets/badges/bilge.svg" alt="Bilge-embedding-1B" />
  <img src="assets/badges/pytest.svg" alt="Pytest 34/34 PASS" />
  <a href="LICENSE"><img src="assets/badges/license.svg" alt="Apache License 2.0" /></a>
</p>

<p>
  <a href="https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/bilgem_v1.ipynb">
    <img src="assets/badges/colab.svg" alt="Google Colab'da Aç — bilgem_v1.ipynb" />
  </a>
  &nbsp;
  <a href="https://www.youtube.com/watch?v=uC-PhKHMYAw">
    <img src="assets/badges/youtube.svg" alt="YouTube'da İzle — Tanıtım Videosu" />
  </a>
</p>

<p>
  <a href="#tanıtım-videosu"><strong>Tanıtım Videosu</strong></a> &nbsp;•&nbsp;
  <a href="#özellikler"><strong>Özellikler</strong></a> &nbsp;•&nbsp;
  <a href="#mimari"><strong>Mimari</strong></a> &nbsp;•&nbsp;
  <a href="#kurulum"><strong>Kurulum</strong></a> &nbsp;•&nbsp;
  <a href="#ekran-görüntüleri"><strong>Ekran Görüntüleri</strong></a>
</p>

</div>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

<a id="tanıtım-videosu"></a>
## Tanıtım Videosu

<div align="center">

<a href="https://www.youtube.com/watch?v=uC-PhKHMYAw">
  <img src="assets/video_kapak.png" alt="BİLGEM AI — BL237 Tanıtım Videosu" width="780" />
</a>

<br /><br />

<a href="https://www.youtube.com/watch?v=uC-PhKHMYAw">
  <img src="assets/badges/youtube.svg" alt="YouTube'da İzle" />
</a>

<br />
<sub>Doğrudan bağlantı (Liste Dışı): <a href="https://www.youtube.com/watch?v=uC-PhKHMYAw">https://www.youtube.com/watch?v=uC-PhKHMYAw</a></sub>

</div>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

<a id="özellikler"></a>
## Özellikler

**BİLGEM AI**, TÜBİTAK BİLGEM'in yerli **`BILGEM-AI/Bilge-embedding-1B`** gömme modelini sistemin 5 ayrı karar katmanına yerleştiren, donanım belleğine göre otomatik ölçeklenen açık ağırlıklı bir Türkçe multimodal yapay zekâ platformudur.

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>RAG Sohbet ve BİLGE Yönlendirme</h3>
      <p>
        <code>Bilge-embedding-1B</code> tabanlı 9 sınıflı kosinüs yönlendirici, gelen isteği en uygun uzman modele ve araca aktarır.
        Asenkron delta SSE akışı, GPU üzerinde CJK karakter filtresi ve çift katmanlı sohbet hafızası ile takılmadan akıcı Türkçe yanıt üretir.
      </p>
      <sub>Modüller: <code>bilgem_core/router.py</code> · <code>bilgem_core/session.py</code> · <code>bilgem_core/engine.py</code></sub>
    </td>
    <td width="50%" valign="top">
      <h3>Görsel Üretme</h3>
      <p>
        Türkçe istemleri görsel yönetmen katmanıyla zenginleştirir, negatif istem kuralları uygular ve donanıma göre
        <code>SDXL-Turbo</code> veya <code>SDXL-Base 1.0</code> ile yüksek kaliteli görseller oluşturur. Üretilen görseller oturum içi güvenli bağlantıdan tek tıkla indirilebilir.
      </p>
      <sub>Modüller: <code>bilgem_core/modes.py</code> · <code>bilgem_core/engine.py</code></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>Görsel İnceleme ve OCR</h3>
      <p>
        Yüklenen <code>PNG</code>, <code>JPG</code> ve <code>WEBP</code> görselleri boyut ve biçim doğrulamasından geçirerek
        <code>Qwen2-VL-7B-Instruct</code> motoruna iletir. Tablo, grafik, donanım kartı ve metin içeren görüntülerde yüksek doğruluklu OCR ve içerik analizi sunar.
      </p>
      <sub>Modüller: <code>bilgem_core/server.py</code> · <code>bilgem_core/engine.py</code></sub>
    </td>
    <td width="50%" valign="top">
      <h3>Belge İşleme ve Dosya Oluşturma</h3>
      <p>
        <code>PDF</code>, <code>DOCX</code>, <code>TXT</code>, <code>MD</code> ve <code>CSV</code> belgelerinde %65 anlamsal (<code>Bilge-1B</code>) + %35 sözcüksel (Okapi BM25) hibrit arama,
        sayfa atıflı özetleme, <strong>BİLGE-Ground Check</strong> kaynak doğrulama, AST kontrollü kod/belge üretimi ve Markdown/JSON dışa aktarma sağlar.
      </p>
      <sub>Modüller: <code>bilgem_core/rag.py</code> · <code>bilgem_core/ground_check.py</code></sub>
    </td>
  </tr>
</table>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

<a id="mimari"></a>
## Mimari ve BİLGE Entegrasyonu

`BILGEM-AI/Bilge-embedding-1B` modeli platformun beş karar noktasında doğrudan görev alır:

| Katman | Görev | Modül | Çalışma İlkesi |
| :---: | :--- | :--- | :--- |
| **1** | **Niyet Yönlendirici** | [`bilgem_core/router.py`](bilgem_core/router.py) | Kullanıcı mesajını 9 görev sınıfıyla kosinüs benzerliği üzerinden eşleştirir; manuel mod, görsel ve matematik ifadelerinde yapısal öncelik uygular. |
| **2** | **Hibrit Belge Arama (RAG)** | [`bilgem_core/rag.py`](bilgem_core/rag.py) | Çok sayfalı belgelerde %65 anlamsal (`Bilge-1B`) ve %35 sözcüksel (Okapi BM25) skor füzyonu ile sayfa atıflı pasaj erişimi sağlar. |
| **3** | **Çift Katmanlı Hafıza** | [`bilgem_core/session.py`](bilgem_core/session.py) | Son 10 mesajı aktif pencerede tutar; eski turları CPU `float32` vektör arşivinde saklayıp `>= 0.45` benzerlikle geri çağırır. |
| **4** | **Web Benzerlik Kapısı** | [`bilgem_core/engine.py`](bilgem_core/engine.py) | DuckDuckGo (`ddgs`) ve Türkçe Wikipedia sonuçlarını sorguyla karşılaştırarak `< 0.45` benzerlikli alakasız içerikleri eler. |
| **5** | **Kaynak Doğrulama** | [`bilgem_core/ground_check.py`](bilgem_core/ground_check.py) | Yanıt cümlelerini kaynaklarla %55 anlamsal ve %45 sözcüksel örtüşme üzerinden puanlar; sayısal uyumsuzlukta ceza uygular. |

```mermaid
flowchart LR
    U["Web Arayüzü (7 Mod · 4 Tema)"] --> CF["Cloudflare Tunnel"]
    CF --> API["FastAPI + Delta SSE"]
    API --> R["Bilge-embedding-1B (5 Katman)"]
    R --> TR["Trendyol-LLM-8B-T1"]
    R --> Q["Qwen3-32B / 14B"]
    R --> VIS["Qwen2-VL-7B & SDXL"]
    R --> TOOL["AST+SymPy · Web · TR Saat"]
    Q --> GC["BİLGE-Ground Check"]
    TR & GC & VIS & TOOL --> OUT["SSE Yanıt Akışı"]
```

<details>
<summary><strong>Donanım Profilleri (T4 / L4 / A100 / CPU) ve Model Eşlemesi</strong></summary>

<br />

`HardwareManager` ([`bilgem_core/hardware.py`](bilgem_core/hardware.py)), çalışma anında `torch.cuda.mem_get_info` ile gerçek boş VRAM'i ölçerek aşağıdaki profili otomatik seçer ([docs/HARDWARE.md](docs/HARDWARE.md)):

| Profil | Hedef Donanım | Metin / Akıl Yürütme Modeli | Çoklu-Ortam | Bellek Politikası |
| :--- | :--- | :--- | :--- | :--- |
| **`T4_ECO`** | NVIDIA T4 16 GB | `Trendyol-LLM-8B-T1` (4-bit NF4) · Yedek: `Qwen3-8B` | `Qwen2-VL-7B` (`512 px`), `SDXL-Turbo` | Başlangıçta yalnızca `Bilge-1B` yüklenir; ağır modeller talep üzerine tekil açılıp temizlenir. |
| **`L4_PRO`** | NVIDIA L4 24 GB | `Qwen3-14B` (4-bit NF4, BF16, 8K) | `Qwen2-VL-7B` (`768 px`), `SDXL-Turbo` | Başlangıçta `Bilge-1B` hazır tutulur; uzman modeller geçişte bellekten boşaltılır. |
| **`A100_40GB`** | NVIDIA A100 40 GB | `Qwen3-32B` (4-bit NF4, BF16, 12K) | `Qwen2-VL-7B` (`768 px`), `SDXL-Base 1.0` | Kontrollü eşzamanlı bellek yönetimi (`3.0 GB` güvenlik payı). |
| **`A100_80GB_ULTRA`** | NVIDIA A100 80 GB / H100 | `Qwen3-32B` + `Trendyol-LLM-8B-T1` | `Qwen2-VL-7B` + `SDXL-Base 1.0` | Tüm 5 uzman model eşzamanlı bellekte hazır tutulur. |
| **`CPU_FALLBACK`** | GPU yok veya `< 10 GB` | Yerel deterministik `LocalBilgeEmbedder` | Ağır modeller yüklenmez | Yerel geliştirme, web arayüzü denetimi ve otomatik CI testleri için kullanılır. |

</details>

<details>
<summary><strong>Kullanılan Kütüphaneler ve Teknolojiler (<code>requirements.txt</code>)</strong></summary>

<br />

| Kategori | Kütüphaneler | Rolü |
| :--- | :--- | :--- |
| **Derin Öğrenme & GPU** | `torch`, `torchvision`, `CUDA (BF16/FP16)` | Tensör hesaplamaları ve bellek telemetrisi |
| **LLM & Nicemleme** | `transformers`, `sentence-transformers`, `accelerate`, `bitsandbytes`, `huggingface-hub`, `hf_transfer` | `Bilge-embedding-1B`, `Qwen3`, `Trendyol-LLM` yükleme ve 4-bit NF4 optimizasyonu |
| **Çoklu-Ortam** | `diffusers`, `pillow` | `SDXL` görsel üretimi ve `Qwen2-VL` ön işleme |
| **Web API & Arayüz** | `fastapi`, `uvicorn[standard]`, `pydantic`, `httpx`, `python-multipart`, `python-dotenv` | Asenkron delta SSE akışı, tek sayfa web istemcisi ve Cloudflare Tunnel |
| **Belge & Araçlar** | `pymupdf`, `pypdf`, `python-docx`, `ddgs`, `beautifulsoup4`, `requests`, `sympy`, `tzdata`, `psutil` | Belge ayrıştırma, API anahtarsız web araması, AST+SymPy matematik ve saat servisi |
| **Test & Kıyaslama** | `pytest`, `scikit-learn`, `fpdf2` | Birim (`34/34`), denetim (`8/8`), stres (`5/5`) ve gerçek GPU kıyaslama raporlaması |

</details>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

<a id="kurulum"></a>
## Kurulum ve Çalıştırma

### Google Colab (Önerilen — Tek Tık)

1. **[`bilgem_v1.ipynb`](bilgem_v1.ipynb)** defterini üstteki **Colab'da Aç** düğmesiyle açın.
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir** menüsünden **T4**, **L4** veya **A100 GPU** seçin.
3. Colab **Secrets** bölümüne `HF_TOKEN` anahtarınızı ekleyin (`BILGEM-AI/Bilge-embedding-1B` kısıtlı erişimli olduğu için Hugging Face model sayfasından erişim onayı verilmelidir).
4. **Çalışma zamanı → Tümünü çalıştır** seçeneğini başlatın; kurulum sonunda `https://....trycloudflare.com` bağlantısı ekranda görünür.

<details>
<summary><strong>Yerel Kurulum, Sunucu Başlatma ve Test Komutları</strong></summary>

<br />

CUDA GPU (`>= 10 GB VRAM`) bulunmayan sistemlerde uygulama otomatik olarak `CPU_FALLBACK` modunda açılır; API, web arayüzü, RAG, yönlendirici ve tüm testler doğrudan çalışır ([docs/INSTALLATION.md](docs/INSTALLATION.md)).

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

</details>

<details>
<summary><strong>Proje Klasör Yapısı ve Teknik Dokümantasyon</strong></summary>

<br />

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
├── docs/                    # Mimari, donanım, kurulum, güvenlik ve sorun giderme rehberleri
├── tests/                   # Birim, denetim, stres ve gerçek GPU kıyaslama testleri
├── screenshots/             # Canlı özellik testlerine ait yüksek çözünürlüklü ekran görüntüleri
├── assets/                  # Özel SVG hero/rozet bileşenleri, video kapağı ve mimari diyagram
└── .github/workflows/       # Otomatik CI doğrulama ve gizlilik taramaları
```

Teknik belgeler: **[Mimari](docs/ARCHITECTURE.md)** · **[Donanım & VRAM](docs/HARDWARE.md)** · **[Kurulum](docs/INSTALLATION.md)** · **[Güvenlik](docs/SECURITY.md)** · **[Sorun Giderme](docs/TROUBLESHOOTING.md)**

</details>

<p align="center"><img src="assets/divider.svg" alt="" width="100%" /></p>

<a id="ekran-görüntüleri"></a>
## Uygulama Ekran Görüntüleri

Canlı FastAPI web uygulaması (`bilgem_core/server.py`) üzerinden sırayla çalıştırılan temel özellik testlerine ait yüksek çözünürlüklü çıktılar:

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="screenshots/01_bilge_rag_sohbet.png" alt="BİLGE Yönlendirme ve RAG Sohbet" width="100%" /><br />
      <strong>1. BİLGE Yönlendirme ve Hibrit RAG Sohbet</strong><br />
      <sub><code>Bilge-embedding-1B</code> yönlendirme, metin belgesi yükleme ve sayfa atıflı Türkçe yanıt</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="screenshots/02_gorsel_olustur.png" alt="Görsel Oluşturma Ekranı" width="100%" /><br />
      <strong>2. Görsel Oluşturma (İstem ve Çıktı)</strong><br />
      <sub><code>Görsel Üret</code> modunda istem girişi, çözünürlük bilgisi ve indirilebilir görsel çıktısı</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="screenshots/03_gorsel_incele.png" alt="Görsel İnceleme ve OCR" width="100%" /><br />
      <strong>3. Görsel İnceleme ve OCR Analizi</strong><br />
      <sub>Yüklenen test kartının donanım telemetrisi, token bütçeleri ve OCR alanlarının analizi</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="screenshots/04_belge_incele.png" alt="PDF Belge İnceleme ve Ground Check" width="100%" /><br />
      <strong>4. Çok Sayfalı PDF Belge İnceleme</strong><br />
      <sub>2 sayfalık PDF yükleme, hibrit RAG kaynak listesi ve canlı Ground Check (%80) doğrulaması</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="screenshots/05_belge_olustur.png" alt="Belge ve Dosya Oluşturma" width="100%" /><br />
      <strong>5. Belge ve Dosya Oluşturma Çıktısı</strong><br />
      <sub>Markdown teknik özet belgesi, AST doğrulanmış Python betiği ve <code>.md</code>/JSON dışa aktarma</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="assets/architecture.png" alt="BİLGEM AI Sistem Mimarisi" width="100%" /><br />
      <strong>6. Sistem Mimarisi Diyagramı</strong><br />
      <sub>5 katmanlı <code>Bilge-embedding-1B</code> karar akışı ve uzman model orkestrasyonu</sub>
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
      <sub>BL237 Yapay Zekâ Uygulamaları · 4. Proje Teslimi (Final Projesi)</sub><br /><br />
      <sub>
        <a href="https://github.com/58yusuf58">@58yusuf58</a> &nbsp;·&nbsp;
        <a href="https://www.youtube.com/watch?v=uC-PhKHMYAw">YouTube Demo</a> &nbsp;·&nbsp;
        <a href="LICENSE">Apache License 2.0</a> &nbsp;·&nbsp;
        <a href="docs/SECURITY.md">Güvenlik Politikası</a> &nbsp;·&nbsp;
        <a href="#top">Başa Dön ↑</a>
      </sub>
    </td>
  </tr>
</table>

</div>
