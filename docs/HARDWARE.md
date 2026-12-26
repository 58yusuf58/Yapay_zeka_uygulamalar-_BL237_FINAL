# Donanım Profilleri ve VRAM Yönetimi (`HARDWARE.md`)

`HardwareManager`, çalışma anında sabit varsayım yapmadan gerçek toplam/boş GPU VRAM'i (`torch.cuda.mem_get_info`), compute capability, `BF16` ve `TF32` desteğini, sistem RAM miktarını ve işletim sistemini ölçer.

## Donanım Matrisi

| Profil | Hedef GPU & Fiziksel VRAM | Kullanılabilir VRAM Eşiği | Merkez Embedding | Ana LLM | VLM | Görsel Üretme | Eşzamanlı Model |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :---: |
| **`H100_ULTRA`** | NVIDIA H100 (80 GB) | `≥ 70 GB` | `Bilge-embedding-1B` (`BF16`, CUDA) | `unsloth/Qwen3-14B-bnb-4bit` (`SDPA`, 16K ctx) | `Qwen2-VL-7B` (`1024px`) | `SDXL Base 1.0` (`1024px`, 25 adım) | Evet (4 GB pay) |
| **`A100_ULTRA`** | NVIDIA A100 (40/80 GB) | `≥ 35 GB` | `Bilge-embedding-1B` (`BF16`, CUDA) | `unsloth/Qwen3-14B-bnb-4bit` (`SDPA`, 12K ctx) | `Qwen2-VL-7B` (`1024px`) | `SDXL Base 1.0` (`1024px`, 25 adım) | Evet (3 GB pay) |
| **`L4_PRO`** *(Ana Hedef)* | NVIDIA L4 (24 GB) | `≥ 19.5 GB` | `Bilge-embedding-1B` (`BF16`, CUDA) | `unsloth/Qwen3-14B-bnb-4bit` (`SDPA`, 8K ctx) | `Qwen2-VL-7B` (`768px`, kontrollü swap) | `SDXL-Turbo` (`768px`, 4 adım, kontrollü swap) | Kontrollü Swap (2.2 GB pay) |
| **`T4_FALLBACK`** | NVIDIA T4 (16 GB) | `≥ 10 GB` | `Bilge-embedding-1B` (`FP16`, CUDA) | `unsloth/Qwen3-8B-bnb-4bit` (`SDPA`, 4K ctx) | `Qwen2-VL-7B` (`512px`, agresif swap) | `SDXL-Turbo` (`512px`, 2 adım, agresif swap) | Agresif Swap (1.8 GB pay) |
| **`CPU_FALLBACK`** | GPU yok / `< 10 GB` | `< 10 GB` | Yerel hafif vektör motoru (CPU) | Zorla yüklenmez | Yüklenmez | Yüklenmez | Hayır |

> **Önemli Gerçekçi Not:** Fiziksel 24 GB (L4) veya 16 GB (T4) GPU'larda işletim sistemi ve CUDA bağlamı yaklaşık 0.8–1.5 GB bellek ayırır. `HardwareManager`, gerçek boş VRAM'i ölçüp her yükleme öncesi güvenlik payı (`safety_margin_gb`) kontrolü yapar.

## `ModelManager` Bellek Koruma Kuralları

1. **Thread-Safe Kilitleme:** Tüm `load_model`, `unload_model`, `switch_model` ve `clear_vram` işlemleri `threading.RLock` ile korunur.
2. **Aktif Üretim Koruması:** `mark_in_use(slot)` işaretli bir model üretim sırasında asla boşaltılmaz.
3. **CUDA OOM Kurtarma:** Yükleme veya üretim sırasında CUDA OOM fırlatılırsa aktif olmayan eklentiler serbest bırakılır (`gc.collect()` + `torch.cuda.empty_cache()`), tanımlı daha küçük fallback model (`Qwen3-8B` / `SDXL-Turbo`) devreye alınır ve olay telemetride `oom_events` olarak kaydedilir.
4. **SDXL Çözünürlük Düşürme:** Üretim anında boş VRAM `< 2.0 GB` ise çözünürlük otomatik `512×512` seviyesine çekilir.
