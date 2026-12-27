# Donanım Profilleri ve VRAM Yönetimi (`HARDWARE.md`)

`HardwareManager`, çalışma anında sabit donanım varsayımı yapmadan gerçek toplam ve boş GPU belleğini (`torch.cuda.mem_get_info`), CUDA sürümünü, `BF16` ve `TF32` desteğini ve sistem RAM miktarını ölçer. Tüm giriş noktalarında `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` ve `device_map={"": 0}` politikası uygulanır.

## 1. Otomatik Ölçekleme Matrisi

| Profil | VRAM Aralığı | Birincil LLM | Ek Uzman ve Çoklu-Ortam Modelleri | Bellek ve Geçiş Politikası |
| :--- | :--- | :--- | :--- | :--- |
| **`A100_80GB_ULTRA`** | `>= 60 GB` (A100 80 GB / H100) | `unsloth/Qwen3-32B-unsloth-bnb-4bit` (4-bit NF4, BF16, 16K bağlam) | `Bilge-embedding-1B` (BF16) + `Trendyol/Trendyol-LLM-8B-T1` (BF16) + `Qwen2-VL-7B` (`768 px`) + `SDXL-Base 1.0` (`1024 px`, `DPMSolver`, 20 adım, `guidance=6.5`) | 5 uzman model eşzamanlı bellekte (~52.6 / 80 GB, `4.0 GB` güvenlik payı). |
| **`A100_40GB`** | `35 – 60 GB` (A100 40 GB) | `unsloth/Qwen3-32B-unsloth-bnb-4bit` (4-bit NF4, BF16, 12K bağlam) | `Bilge-embedding-1B` (BF16) + talep üzerine `Qwen2-VL-7B` (`768 px`) ve `SDXL-Base 1.0` (`1024 px`, 20 adım, `guidance=6.5`) | Kontrollü eşzamanlı kullanım (`3.0 GB` güvenlik payı). |
| **`L4_PRO`** | `19.5 – 35 GB` (NVIDIA L4 24 GB) | `unsloth/Qwen3-14B-bnb-4bit` (4-bit NF4, BF16, SDPA, 8K bağlam) | Başlangıçta `Bilge-embedding-1B` (~2.4 GB); talep üzerine `Qwen2-VL-7B` (`768 px`) ve `SDXL-Turbo` (`768 px`, 4 adım, `guidance=1.5`) | Tekil ağır model politikası; görsel üretim öncesi aktif LLM ve VLM temizlenir (`2.2 GB` pay). |
| **`T4_ECO`** | `10 – 19.5 GB` (NVIDIA T4 16 GB) | `Trendyol/Trendyol-LLM-8B-T1` (4-bit NF4, FP16, 4K bağlam, `1536` token çıktı tavanı) · Yedek: `unsloth/Qwen3-8B-bnb-4bit` | Başlangıçta `Bilge-embedding-1B` (~2.4 GB, FP16); talep üzerine `Qwen2-VL-7B` (`512 px`) ve `SDXL-Turbo` (`512 px`, `float16+fp16`, 4 adım, `guidance=1.5`) | Başlangıçta yalnızca `Bilge-1B` yüklenir; ağır modeller talep üzerine açılıp geçişlerde tamamen boşaltılır (`1.8 GB` pay). |
| **`CPU_FALLBACK`** | `< 10 GB` veya GPU yok | Yerel `LocalBilgeEmbedder` (CPU) | Ağır LLM, VLM ve SDXL modelleri belleğe yüklenmez | Router, Hibrit RAG, Ground Check, Hafıza, AST+SymPy ve Web UI yerel olarak çalışır. |

> **Not:** Fiziksel 16 GB (T4) veya 24 GB (L4) GPU'larda CUDA bağlamı yaklaşık 0.8–1.5 GB bellek ayırır. `ModelManager`, her yükleme öncesinde gerçek boş VRAM değerini güvenlik payıyla birlikte doğrular.

## 2. `ModelManager` ve Bellek Güvenliği Kuralları

1. **Thread-Safe Yaşam Döngüsü:** Tüm `load_model`, `unload_model`, `switch_model` ve `clear_vram` işlemleri `threading.RLock` ile korunur; eşzamanlı CUDA üretimleri `_gpu_exec_lock` ile serileştirilir.
2. **Aktif Üretim Koruması:** `mark_in_use(slot)` işaretli bir model, aktif üretim tamamlanmadan bellekten kaldırılmaz.
3. **Eksiksiz VRAM Temizliği:** Model boşaltma, iptal, hata ve kapanış adımlarında tensör referansları silinir; ardından korumalı `torch.cuda.synchronize()`, `gc.collect()`, `torch.cuda.empty_cache()` ve `torch.cuda.ipc_collect()` çalıştırılır.
4. **T4 FP16 Compute Dtype Eşitlemesi:** BF16 donanım desteği olmayan T4 GPU'larda ön-nicemlenmiş 4-bit katmanların yavaş yazılımsal BF16 yerine yerel FP16 Tensor Core ile çalışması `_sync_bnb_compute_dtype()` ile sağlanır.
5. **OOM ve CPU-Offload Kurtarma:** Yükleme sırasında CUDA OOM, allocator hatası veya CPU/disk offload uyarısı oluşursa aktif olmayan slotlar temizlenir ve tanımlı daha küçük yedek modele geçilir.
6. **Sıfır Ek VRAM'li Vektör İndeksleri:** Hem `DualLayerMemory` sohbet arşivi hem de `HybridRAGPipeline` belge embedding matrisi CPU `float32` alanında saklanır; girdi bağlamı ise `4096` token üst sınırında sağ-korumalı olarak kırpılır.
