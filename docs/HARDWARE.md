# Donanım Profilleri ve VRAM Yönetimi (`HARDWARE.md`)

**Önerilen GPU: NVIDIA L4 (24 GB).**
A100 (40 GB / 80 GB) opsiyonel yüksek performans seçeneğidir. NVIDIA T4 (15 GB) yalnızca temel sohbet ve hafif testler içindir.

`HardwareManager` ([`bilgem_core/hardware.py`](../bilgem_core/hardware.py)), çalışma anında `torch.cuda.mem_get_info`, `memory_allocated` ve `memory_reserved` ölçümlerini alarak profili otomatik seçer.

## 1. Donanım Profilleri

| Profil | Donanım & VRAM | Birincil LLM (4-bit NF4) | Bağlam & Güvenlik Payı | Bellek Politikası |
| :--- | :--- | :--- | :--- | :--- |
| **`L4_PRO` (Önerilen)** | `19.5 – 35 GB` (NVIDIA L4 24 GB) | `unsloth/Qwen3-14B-bnb-4bit` (~9.8 GB) | `6144` bağlam · `3.0 GB` pay | Embedding CPU'da; tekil ağır model; VLM (`Qwen2-VL-7B`) ve `SDXL-Turbo` iş bitince boşaltılır. |
| **`A100_40GB`** | `35 – 60 GB` (A100 40 GB) | `unsloth/Qwen3-32B-bnb-4bit` (~20.5 GB) | `8192` bağlam · `6.5 GB` pay (`%82` tavan) | Embedding CPU'da; tekil ağır model (`>= 27 GB` ön kontrol + `>= 5 GB` yükleme sonrası KV payı); `SDXL-Base 1.0`. |
| **`A100_80GB_ULTRA`** | `>= 60 GB` (A100 80 GB / H100) | `unsloth/Qwen3-32B-bnb-4bit` + `Trendyol/Trendyol-LLM-8B-T1` | `16384` bağlam · `6.5 GB` pay | 5 uzman sıcak VRAM'de eşzamanlı tutulur. |
| **`T4_ECO`** | `10 – 19.5 GB` (NVIDIA T4 15 GB) | `unsloth/Qwen3-8B-bnb-4bit` (~5.8 GB) | `4096` bağlam · `1.7 GB` pay | Embedding CPU'da; tekil ağır model. **Görsel üretim desteklenmez; yalnızca temel metin/sohbet ve hafif test.** |
| **Ultra Hafif / Acil** | `3.5 – 10 GB` veya düşük boş VRAM | `Qwen/Qwen2.5-3B-Instruct` (~2.4 GB) → `1.5B` (~1.3 GB) | `2048` bağlam · `0.7 GB` pay | Boş VRAM kritik seviyedeyken otomatik düşüş katmanı. |
| **`CPU_FALLBACK`** | `< 3.5 GB` veya GPU yok | Ağır LLM yüklenmez | `2048` bağlam · `0.5 GB` pay | Web arayüzü, Router, RAG, Ground Check ve testler CPU'da çalışır. |

> **Çalışma Zamanı Koruması (`T4_ECO`):** `bilgem_core/hardware.py` içinde `T4_ECO` (ve `CPU_FALLBACK`) profilleri `image_gen_supported=False` / `image_gen_model_id=None` ile tanımlıdır; T4 üzerinde **Görsel Üret** çağrıldığında SDXL yüklenmeden kullanıcıya açık Türkçe uyarı döndürülür ve **NVIDIA L4 (24 GB — Önerilen)** veya **A100** önerilir.

## 2. T4 (15 GB / ~14.6 GB VRAM) Sınırları

**T4'te yapılabilenler:**
- Kısa ve basit Türkçe sohbet / metin soru-cevap (`Qwen3-8B` 4-bit profili ile)
- Arayüz, Cloudflare tüneli ve `Bilge-embedding-1B` yönlendirme testi
- Küçük ve hafif metin/belge RAG denemeleri
- *Not:* İlk soğuk yükleme ve ilk yanıt uzundur (~230 sn); yanıt kalitesi L4 ve A100'e göre düşüktür.

**T4'te yapılamayanlar / önerilmeyenler:**
- **Görsel üretme (`Görsel Üret` / SDXL):** T4'te kullanılamaz / desteklenmez. En az **NVIDIA L4 (24 GB)** gerekir.
- Ağır çok-modlu işler, yüksek çözünürlüklü OCR, büyük çok sayfalı belge analizleri ve uzun akıl yürütme (`14B` / `32B`) için yetersizdir.

## 3. Otomatik Fallback ve Bellek Güvenliği

- **Fallback zinciri:** `pro_32b (32B)` → `balanced_14b (14B)` → `fast_8b (8B)` → `ultra_light (3B → 1.5B)` → `cpu_fallback`.
- **OOM kurtarma:** Yükleme veya üretimde `OutOfMemoryError` oluşursa traceback referansları temizlenir, `unload_active_model()` çalıştırılır ve en fazla 1 kez alt modelle yeniden denenir.
- **Bloklanmayan durum:** `/health` ve `/api/health` uç noktaları model yüklenirken bile ağır kilidi beklemeden anlık `status`, `active_engine` ve VRAM bilgisi döndürür.
- **Başlangıç ısınması ve dinamik BİLGE-1B yerleşimi:** `bilgem_v1.ipynb` içinde `WARMUP_ON_START = True` varsayılan açıktır; sunucu başlarken birincil LLM arka planda ön-yüklenir ve 1-token CUDA ısınma üretimi yapılır (`/health` bu sırada `"loading"` döner). LLM yüklendikten sonra gerçek boş VRAM `>= 5.0 GB` (ve terfi sonrası `>= 2.0 GB` KV payı) ise `Bilge-embedding-1B` otomatik olarak GPU yarım duyarlılığa (T4: `float16`, L4/A100: `bfloat16`) terfi ettirilir; OOM veya bellek daralmasında tek seferde CPU `float32`'ye sabitlenerek GPU↔CPU ping-pong önlenir.
- **Opsiyonel T4 model seçimi (`BILGEM_T4_LLM_MODEL`):** T4'te varsayılan ön-nicemlenmiş `unsloth/Qwen3-8B-bnb-4bit` modelidir. İsteğe bağlı olarak `BILGEM_T4_LLM_MODEL=Trendyol/Trendyol-LLM-8B-T1` (4-bit NF4) seçilebilir; ancak bu ağırlık anlık nicemlendiği için ücretsiz Colab (~12.7 GB sistem RAM) ortamında RAM baskısı oluşturabilir.
