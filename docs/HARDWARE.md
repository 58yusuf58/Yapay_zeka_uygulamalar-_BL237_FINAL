# Donanım Profilleri ve Akıllı VRAM Yönetimi (`HARDWARE.md`)

`HardwareManager`, çalışma anında sabit varsayım yapmadan gerçek toplam/boş GPU VRAM'i (`torch.cuda.mem_get_info`), compute capability, `BF16` ve `TF32` desteğini, sistem RAM miktarını ve işletim sistemini ölçer. Tüm giriş noktalarında `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` ve `device_map={"": 0}` politikası uygulanır.

## 5 Profilli Otomatik Ölçekleme Matrisi

| Profil | Hedef GPU & VRAM Eşiği | Merkez & Derin Akıl LLM | Türkçe Uzman & Çoklu-Ortam | Bellek & Swap Politikası |
| :--- | :--- | :--- | :--- | :--- |
| **`A100_80GB_ULTRA`** *(Hedef Multi-Expert)* | NVIDIA A100 80GB / H100 (`≥ 60 GB`) | `Bilge-embedding-1B` (`BF16`, CUDA) + `unsloth/Qwen3-32B-unsloth-bnb-4bit` (`SDPA`, `16K` ctx) | **`Trendyol/Trendyol-LLM-8B-T1`** (`Native BF16`) + `Qwen2-VL-7B` (`768px`) + `SDXL-Base 1.0` (`1024px`, `DPMSolver`, 20 adım, `guidance=6.5`) | **5 uzman eşzamanlı sıcak VRAM'de (~52.6 / 80 GB, `4.0 GB` pay, sıfır swap)** |
| **`A100_40GB`** | NVIDIA A100 40GB (`35 – 60 GB`) | `Bilge-embedding-1B` (`BF16`, CUDA) + `unsloth/Qwen3-32B-unsloth-bnb-4bit` (`SDPA`, `12K` ctx) | Talep üzerine `Qwen2-VL-7B` (`768px`) + `SDXL-Base 1.0` (`1024px`, `DPMSolver`, 20 adım, `guidance=6.5`) | Kontrollü eşzamanlı (`3.0 GB` pay) |
| **`L4_PRO`** | NVIDIA L4 24GB (`19.5 – 35 GB`) | Başlangıçta yalnızca `Bilge-embedding-1B` (`BF16`, ~2.4 GB); ilk çağrıda `unsloth/Qwen3-14B-bnb-4bit` (`SDPA`, `8K` ctx) | Talep üzerine `Qwen2-VL-7B` (`768px`) + `SDXL-Turbo` (`768px`, 4 adım, `guidance=1.5`) | On-demand tekil ağır model; görsel üretim öncesi LLM+VLM tam boşaltma (`2.2 GB` pay) |
| **`T4_ECO`** | NVIDIA T4 16GB (`10 – 19.5 GB`) | Başlangıçta yalnızca `Bilge-embedding-1B` (`FP16`, ~2.4 GB); ilk çağrıda `Trendyol/Trendyol-LLM-8B-T1` (4-bit) / `Qwen3-8B` fallback (`4K` ctx) | Talep üzerine `Qwen2-VL-7B` (`512px`) + `SDXL-Turbo` (`float16+fp16`, `512px`, 4 adım, `guidance=1.5`) | Hızlı T4 başlangıcı (~2.4 GB); ağır modeller tekil/on-demand yüklenip geçişte `del` + GC + `ipc_collect()` ile boşaltılır (`1.8 GB` pay) |
| **`CPU_FALLBACK`** | GPU yok / `< 10 GB` | Yerel deterministik `LocalBilgeEmbedder` (CPU) | Ağır LLM/VLM/SDXL zorla yüklenmez | Router, Hibrit RAG, Ground Check, Hafıza, AST+SymPy ve Web UI tam çalışır |

> **Önemli Gerçekçi Not:** Fiziksel 24 GB (L4) veya 16 GB (T4) GPU'larda CUDA bağlamı ~0.8–1.5 GB bellek ayırır. `HardwareManager`, gerçek boş VRAM'i ölçerek her yükleme öncesi güvenlik payı (`safety_margin_gb`) kontrolü yapar.

## `ModelManager` ve Zombi VRAM Koruma Kuralları

1. **Thread-Safe Kilitleme:** Tüm `load_model`, `unload_model`, `switch_model` ve `clear_vram` işlemleri `threading.RLock` ile korunur.
2. **Aktif Üretim Koruması:** `mark_in_use(slot)` işaretli bir model üretim sırasında asla boşaltılmaz.
3. **Sıfır Zombi VRAM Temizliği:** Her üretim, iptal, hata veya sunucu kapanışında `try...finally` bloğu içinde tensörler silinir ve `gc.collect()` + `torch.cuda.empty_cache()` + `torch.cuda.ipc_collect()` çağrılır.
4. **CUDA OOM & CPU-Offload Kurtarma:** Yükleme sırasında CUDA OOM veya `dispatched on the CPU` hatası yakalanırsa kullanılmayan slotlar boşaltılır, tanımlı daha küçük fallback modele (`Qwen3-14B` / `Qwen3-8B` / `SDXL-Turbo`) geçilir ve olay telemetride `oom_events` olarak kaydedilir.
5. **SDXL Tek Tip `dtype` & Slicing:** L4/A100 için `bfloat16`, T4 için `float16 (variant="fp16")` seçilir; `pipe.to("cuda", dtype=img_dtype)` ile tüm alt bileşenler eşitlenir ve `enable_vae_slicing()` + `enable_attention_slicing()` aktif edilir. Boş VRAM `< 2.0 GB` ise çözünürlük otomatik `512×512` seviyesine çekilir.
6. **4096 Token Kayan Pencere:** `_trim_messages_to_token_budget()` girdi bağlamını 4096 token sınırında tutar; eski konuşma turları CPU float32 `DualLayerMemory` arşivine aktarılır (0 ek VRAM).
