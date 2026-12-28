# BİLGEM AI v4.0 Pro — Test, Güvenlik Doğrulaması ve Bilimsel Değerlendirme Raporu

Bu belge, **BİLGEM AI v4.0 Pro** (`bilgem_core`) projesinde **iki birbirinden tamamen ayrı doğrulama katmanını** şeffaf biçimde ayırır:

1. **Yazılım Birim & Güvenlik Testleri (Mock / CI — Model Başarısı Değildir):** Yerel CPU ve GitHub Actions üzerinde deterministik mock/override bileşenleriyle çalışan yazılım sözleşmesi, FastAPI SSE, güvenlik, dosya doğrulama, VRAM yaşam döngüsü ve bellek sızıntısı testleri.
2. **Gerçek GPU Bilimsel Değerlendirme & Kıyaslama (Sıfır Mock — Önerilen: Colab L4 / Opsiyonel: A100):** Fiziksel CUDA GPU üzerinde gerçek `BILGEM-AI/Bilge-embedding-1B`, canlı LLM, VLM ve SDXL ağırlıklarıyla çalışan bilimsel retrieval kıyaslaması, sıfır-regex saf router doğruluğu ve gerçek TTFT / token/sn / VRAM profili (`tests/run_real_colab_benchmark.py`). *(Not: NVIDIA T4 yalnızca hafif metin/bağlantı testleri içindir; T4 üzerinde Görsel Üret / SDXL desteklenmez.)*

> **Bilimsel Dürüstlük İlkesi:** Bu raporda hiçbir CPU / Blake2b (`LocalBilgeEmbedder`) veya `llm_stream_override` mock ölçümü gerçek `Bilge-embedding-1B` başarısı veya gerçek LLM yanıt hızı gibi **sunulmaz**. Gerçek model doğruluğu ve gerçek GPU gecikme/VRAM ölçümleri yalnızca CUDA GPU üzerinde `tests/run_real_colab_benchmark.py` çalıştırıldığında üretilir.

- **Geliştirici:** `@58yusuf58`
- **Referans Belge:** [`tests/ornek_belge.txt`](ornek_belge.txt)
- **Görsel Test Varlıkları:** [`assets/uretilen_gorsel.png`](../assets/uretilen_gorsel.png) · [`assets/incelenen_gorsel.png`](../assets/incelenen_gorsel.png)
- **Gerçek GPU Kıyaslama Betiği:** [`tests/run_real_colab_benchmark.py`](run_real_colab_benchmark.py)

---

## 1. Yazılım Birim & Güvenlik Testleri (Mock / CI — Model Başarısı Değildir)

Aşağıdaki otomatik test paketleri **CPU-only CI / yerel geliştirme ortamında** `LocalBilgeEmbedder` (Blake2b hash yedeği) ve `llm_stream_override` / `vlm_override` / `image_gen_override` sahte uçları kullanılarak yalnızca **yazılım mimarisi, veri sözleşmeleri, güvenlik filtreleri ve hata kurtarma akışlarını** doğrular. Bu sonuçlar gerçek dil/embedding modeli başarısını veya gerçek GPU hızını **temsil etmez**.

### 1.1. Otomatik Yazılım Test Paketleri Özeti

| Test Paketi | Ortam | Sonuç | Doğrulanan Yazılım & Güvenlik Kapsamı |
| :--- | :---: | :---: | :--- |
| **`pytest -v tests/`** | CPU / Mock CI | **45 Test** | Saf kosinüs router sözleşmesi & sıfır regex-boost denetimi, yapısal yönlendirme, `run_real_colab_benchmark.py` Sıfır Mock kapısı, Hibrit RAG (PDF/DOCX/TXT/MD/CSV + magic-byte + path traversal + prompt injection), BİLGE-Ground Check formülü, Çift Katmanlı Hafıza & LRU, Donanım Auto-Tiering + otomatik fallback merdiveni + bloklanmayan `/health` ve `/api/profile`, AST+SymPy & `Europe/Istanbul` saat, oturum içi hatırlatıcı (`reminders.py`), file-backed HTTP/2 tünel & Colab Proxy yedeği (`tunnel.py`), FastAPI HTTP/SSE + 60 FPS rAF + GPU CJK maskesi, dinamik görsel yönetmen şeması, Notebook JSON/AST. |
| **[`tests/run_full_audit.py`](run_full_audit.py)** | CPU / Mock CI | **8 / 8 PASS** | Tüm `.py` dosyaları + notebook hücreleri AST & temiz çıktı (`outputs: []`, `execution_count: null`), FastAPI SSE başlıkları (`X-Accel-Buffering: no`, `Cache-Control: no-cache`) & DOM `...` temizliği, Multi-Expert profil & `expandable_segments:True` & `device_map={"": 0}`, sabit karakter sözlüğü olmadan dinamik görsel yönetmen + `guidance_scale > 0`, Türkçe `<think>` & kapalı `<details>`, 0 CJK / 0 meta etiketi, kişisel soru web koruması, saf BİLGEM AI markası & JS `node --check`. |
| **[`tests/stress_test.py`](stress_test.py)** | CPU / Mock CI | **5 / 5 PASS** | 24 ardışık tur (`48` mesaj) + 10-mesaj penceresi & `<= 4096` token sınırı; 6 mod kesintisiz geçişi + L4 VRAM swap simülasyonu; sabit karakter sözlüğü olmadan dinamik LLM görsel yönetmen JSON/metin şeması & genel cinsiyet/stil negatif-prompt kilidi; boş/dev metin (`45.000` krk), bozuk PNG/EXE, eşzamanlı 2 istek race-condition kilidi, Abort + kilit serbest kalması, CJK/meta sıfır sızıntı; `tracemalloc` bellek sabitliği (`< 5 MB` artış, `0` hayalet klasör). |

### 1.2. Uçtan Uca Yazılım Entegrasyon Senaryoları (Mock LLM / CPU Pipeline Doğrulaması)

> **Uyarı:** Bu tablodaki tüm senaryolar FastAPI + `BilgemPlatform` yazılım boru hattını **mock üretim fonksiyonlarıyla** doğrular; gerçek model doğruluğu veya gerçek GPU hızı (ms / tok/sn) ölçümü değildir.

| Test No | Yazılım Senaryosu | Doğrulanan Davranış ve Sözleşme | Durum |
| :---: | :--- | :--- | :---: |
| **S01** | **Fast-Path & SSE Akış Boru Hattı** | `Hızlı Sohbet` (`Low`) seçildiğinde `enable_thinking=False`, `max_new_tokens=256`, `text/event-stream`, `X-Accel-Buffering: no` ve `Cache-Control: no-cache` başlıkları doğrulanır. | **PASS** |
| **S02** | **Belge İnceleme (`Hibrit RAG` + `Ground Check`)** | [`ornek_belge.txt`](ornek_belge.txt) parçalanır, sayfa numarası korunur, kaynak listesi ve `BİLGE-GROUND CHECK` kalibrasyon uyarısıyla birlikte döner. | **PASS** |
| **S03** | **Araştırma & Analiz (`High` + Belge Bağlamı)** | `reasoning_level="high"`, `max_new_tokens=2048` yapılandırması ve kaynaklı yanıtlarda Ground Check akışı doğrulanır. | **PASS** |
| **S04** | **Halüsinasyon Koruması (Negatif RAG Kapısı)** | Boş belge oturumunda `Belge İnceleme` modu belge dışı üretim yapmaz ve `0` kaynakla açık uyarı döner. | **PASS** |
| **S05** | **Kodlama (`ast.parse` + Türkçe `<think>` Ayrımı)** | Üretilen Python bloğu `ast.parse` ile doğrulanır; `<think>...</think>` ana yanıta sızmadan varsayılan kapalı `<details>` bloğuna ayrılır. | **PASS** |
| **S06** | **Çift Katmanlı Hafıza & `4096` Token Tavanı** | 24 ardışık turda kısa pencere `10` mesajda sabitlenir, eski turlar arşive aktarılır ve girdi bağlamı `4096` token sınırını aşmaz. | **PASS** |
| **S07** | **Web Benzerlik Kapısı & HTML Temizleme** | `<script>/<style>/<nav>` temizlenir; benzerlik eşiği (`< 0.45`) altındaki alakasız web sonucu bağlama girmeden elenir. | **PASS** |
| **S08** | **Kişisel / Tuzak Soru Web Koruması** | `Araştırma` modunda `"ben kimim"`, `"selam"` gibi girdiler için gereksiz web araması (`requires_web=False`) ve uzun düşünme engellenir. | **PASS** |
| **S09** | **Güvenli Matematik (`AST + SymPy`) & Enjeksiyon Reddi** | Sıfır `eval()` ile `15 * 24 = 360`, `2x + 6 = 14 → [4.0]` çözülür; `__import__('os')` ve `eval(...)` `None` olarak reddedilir. | **PASS** |
| **S10** | **Türkiye Tarih & Saat (`Europe/Istanbul`)** | `UTC+3` saat dilimi ve deterministik gün aritmetiği doğrulanır. | **PASS** |
| **S11** | **Dinamik Görsel Yönetmen Şeması & Negatif Prompt** | Sabit karakter sözlüğü (`_CHARACTER_VISUAL_PROFILES`) yoktur; aktif LLM JSON/metin çıktısı ayrıştırılır, genel cinsiyet/stil negatif-prompt kilidi ve `%100` Türkçe UI koruması doğrulanır. | **PASS** |
| **S12** | **Görsel Yükleme & İnceleme Akışı (`VLM` Sözleşmesi)** | PNG/JPG/WEBP doğrulaması, bozuk başlık reddi (`400`), `/api/artifacts/...` sunumu ve `has_image=True` yapısal yönlendirmesi doğrulanır. | **PASS** |
| **S13** | **GPU-Native CJK Engeli & Meta-Etiket Koruması** | `_SuppressCJKLogitsProcessor` CJK token logitlerini `-inf` yapar; akış filtresi `[\u4e00-\u9fff]` ve iç meta etiketlerini sıfırlar. | **PASS** |
| **S14** | **Donanım Auto-Tiering, CPU Embedding & OOM Fallback** | `A100_80GB_ULTRA`, `A100_40GB`, `L4_PRO` (önerilen), `T4_ECO` (temel sohbet) ve `CPU_FALLBACK` seçimi, `Bilge-1B` CPU izolasyonu, `32B → 14B → 8B → 3B` OOM fallback, `/api/stop`, `/api/profile` ve `/api/vram/clear` doğrulanır. | **PASS** |

---

## 2. Gerçek GPU Bilimsel Değerlendirme (Önerilen: Colab L4 / Opsiyonel: A100 — Sıfır Mock)

Gerçek `BILGEM-AI/Bilge-embedding-1B` başarısı, retrieval üstünlüğü, sıfır-regex yönlendirme doğruluğu ve canlı LLM / VLM / SDXL hız/VRAM profilleri yalnızca fiziksel CUDA GPU üzerinde **[`tests/run_real_colab_benchmark.py`](run_real_colab_benchmark.py)** ile ölçülür.

- **Sıfır Mock Garantisi:** CUDA bulunamazsa veya `SentenceTransformer("BILGEM-AI/Bilge-embedding-1B")` yüklenemezse betik `LocalBilgeEmbedder`'a düşmeden açık `RuntimeError` vererek durur.
- **Kapsam:**
  - **Bölüm A — Bilimsel Retrieval Kıyaslaması (24 Türkçe Belge × 24 Görülmemiş Sorgu):** `Ctrl+F` vs. `TF-IDF` (Scikit-learn) vs. `BM25` vs. **Saf `Bilge-embedding-1B`** vs. **Hibrit RAG (`BM25 + Bilge-1B`)** (`Recall@1`, `Recall@3`, `MRR`, ortalama `ms`, kategori kırılımı ve hatalı/düşük skorlu vakaların tam listesi).
  - **Bölüm B — Saf `Bilge-1B` Niyet Yönlendirme (`pure_semantic=True`, Sıfır Regex Boost):** 27 görülmemiş Türkçe cümle (9 sınıf × 3 örnek) üzerinde gerçek `Accuracy`, `Macro-F1`, karışıklık özeti, yanlış sınıflanan tüm örnekler ve ortalama `ms`.
  - **Bölüm C — Canlı LLM / VLM / SDXL & VRAM Profili:** Seçili GPU (**önerilen: L4**; opsiyonel: **A100**) üzerinde başlangıç VRAM'i ve her modun gerçek ilk yanıt süresi (`TTFT ms`), toplam süresi (`sn`), `token/sn` hızı ve tepe VRAM (`GB`) değeri. *(T4 yalnızca `--skip-heavy` ile hafif retrieval/router ölçümü için uygundur; SDXL desteklenmez.)*
- **Üretilen Gerçek Çıktılar (Colab GPU çalıştırması sonrası):**
  - `tests/real_gpu_benchmark_results.json`
  - `tests/real_gpu_benchmark_report.md`

```bash
# Google Colab (Önerilen: L4 / Opsiyonel: A100) üzerinde çalıştırma:
python tests/run_real_colab_benchmark.py --output-dir tests

# Yalnızca Bölüm A (Retrieval) + Bölüm B (Saf Router) hızlı ölçümü için (T4 uyumlu):
python tests/run_real_colab_benchmark.py --output-dir tests --skip-heavy
```

> **Durum Notu:** Bu depo yerel CPU ortamında doğrulandığı için sahte `real_gpu_benchmark_results.json` veya sahte `real_gpu_benchmark_report.md` üretilmemiştir. Gerçek sayılar yalnızca Colab GPU çalıştırması (veya [`bilgem_v1.ipynb`](../bilgem_v1.ipynb) sonundaki opsiyonel kıyaslama hücresi) sonrası oluşur.

---

## 3. Karşılaşılan Teknik Sorunlar ve Çözümler

| # | Karşılaşılan Sorun | Kök Neden | Uygulanan Teknik Çözüm |
| :-: | :--- | :--- | :--- |
| **1** | **CUDA Out-of-Memory (OOM) & Zombi VRAM Sızıntısı** | A100-40GB / L4 / T4 GPU'larda yardımcı modellerle eşzamanlı yükleme, traceback referans sızıntısı ve yüksek su izi tamponları VRAM'i tüketiyordu. | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `device_map={"": 0}`, `Bilge-embedding-1B` CPU izolasyonu, tekil ağır model politikası, `unload_active_model()` + `remove_hook_from_submodules` + `ipc_collect()` ve otomatik `32B → 14B → 8B → 3B` fallback uygulandı. |
| **2** | **SDXL `Half / Float` (`dtype`) Uyumsuzluğu** | `StableDiffusionXLPipeline` bileşenlerinin farklı veri tiplerinde kalması `expected scalar type Half but found Float` hatası veriyordu. | `_image_pipeline_dtype()` L4/A100 için `torch.bfloat16` seçer; `pipe.to("cuda", dtype=img_dtype)` ile tüm alt bileşenler eşitlenir ve `enable_vae_slicing()` + `enable_attention_slicing()` açılır. *(Görsel üretme için en az L4 gerekir; T4'te desteklenmez.)* |
| **3** | **SDXL Negative Prompt Etkisizliği & Sabit Sözlük Ezberi** | `guidance_scale=0.0` ile negatif prompt devre dışı kalıyordu; ayrıca sabit karakter sözlüğü dinamik genelleme yerine ezber üretiyordu. | Sabit `_CHARACTER_VISUAL_PROFILES` sözlüğü tamamen kaldırıldı. A100'de `guidance_scale=6.5` (`DPMSolverMultistepScheduler`), L4'te `guidance_scale=1.5` ile negatif prompt aktif edildi; istem zenginleştirme aktif LLM görsel yönetmenine bırakıldı. |
| **4** | **Router Regex Skor Şişirmesi & Mock/Gerçek Karışıklığı** | Test cümlelerine özel regex skor eklemeleri (`+0.75/+1.0`) CPU/Blake2b mock üzerinde yapay `%100` sonuç üretiyordu. | `_detect_signals()` ve tüm test-spesifik regex kelimeleri kaldırıldı. Yönlendirme saf `Bilge-embedding-1B` kosinüs benzerliğine ve yalnızca yapısal/deterministik durumlara (manuel mod, yüklenen görsel, AST+SymPy matematik) indirgendi; gerçek GPU kıyaslaması Sıfır Mock kuralıyla ayrıldı. |
| **5** | **Çince (CJK) Karakter & İç Meta-Etiket Sızıntısı** | Çok dilli modeller Türkçe üretimde zaman zaman `[\u4e00-\u9fff]` karakterleri veya bağlam etiketleri üretebiliyordu. | Model yüklenirken GPU-native `_SuppressCJKLogitsProcessor` (`scores[:, banned_ids] = -inf`) ve akış katmanında `strip_cjk_characters()` + `clean_meta_labels()` eklendi. |
| **6** | **SSE Akış Takılması, DOM Titremesi & `...` Kalıntısı** | Senkron üretim event loop'unu blokluyor, proxy tamponlaması akışı geciktiriyor ve her token'da `hljs.highlightAll()` titreme yapıyordu. | `loop.run_in_executor` + `asyncio.Queue` non-blocking SSE, `X-Accel-Buffering: no`, `requestAnimationFrame` (`35 ms`) batching ve akış bitiminde tek sefer `hljs.highlightElement` uygulandı. |
| **7** | **Hugging Face `401 GatedRepoError` & Colab Modül Önbelleği** | `BILGEM-AI/Bilge-embedding-1B` lisanslı model olduğundan oturum açılmadan inmiyordu; Colab'de eski `bilgem_core` modülleri önbellekte kalabiliyordu. | `bl237_auth` hücresi Colab Secrets / `HF_TOKEN` / etkileşimli `login()` ve `HfApi().whoami()` doğrulaması yapar; `bl237_repo` temiz klonlama + `sys.modules` temizliği uygular. |
| **8** | **Düşünme Bloğu (`<think>`) Sızıntısı** | `enable_thinking=True` iken `<think>` içeriği ana yanıt balonuna karışabiliyordu. | `extract_thinking_and_answer()` kod bloklarına dokunmadan düşünme metnini canlı ayırır ve varsayılan kapalı `<details>` akordeonunda sunar. |

---

## 4. Görsel Test Varlıkları

| Üretilen Görsel Örneği (`Görsel Üret` Modu) | İncelenen Görsel & OCR Test Kartı (`Görsel İncele` Modu) |
| :---: | :---: |
| ![Üretilen Görsel](../assets/uretilen_gorsel.png)<br /><sub>[`assets/uretilen_gorsel.png`](../assets/uretilen_gorsel.png)</sub> | ![İncelenen Görsel](../assets/incelenen_gorsel.png)<br /><sub>[`assets/incelenen_gorsel.png`](../assets/incelenen_gorsel.png)</sub> |

---

## 5. Güvenlik & Gizlilik Denetimi

- Depo genelinde API anahtarı, Hugging Face token'ı (`hf_...`), şifre, yerel işletim sistemi yolu ve öğrenci numarası / kişisel veri taraması **0 sızıntı** ile doğrulanmıştır.
