# Donanım Profilleri ve VRAM Yönetimi (`HARDWARE.md`)

**Önerilen GPU: NVIDIA L4 (24 GB).**
A100 (40 GB / 80 GB) opsiyonel yüksek performans seçeneğidir. NVIDIA T4 (15 GB) yalnızca temel sohbet ve hafif testler içindir.

`HardwareManager` ([`bilgem_core/hardware.py`](../bilgem_core/hardware.py)), çalışma anında `torch.cuda.mem_get_info`, `memory_allocated` ve `memory_reserved` ölçümlerini alarak profili otomatik seçer.

## 1. Donanım Profilleri

| Profil | Donanım & VRAM | Birincil LLM (4-bit NF4) | Desteklenen Kullanım | Bellek Politikası |
| :--- | :--- | :--- | :--- | :--- |
| **`L4_PRO` (Önerilen)** | `19.5 – 35 GB` (NVIDIA L4 24 GB) | `unsloth/Qwen3-14B-bnb-4bit` (~9.8 GB) | Sohbet, kodlama, RAG, görsel inceleme (`Qwen2-VL-7B`) ve `SDXL-Turbo` görsel üretme | Embedding CPU'da; tekil ağır model (`3.0 GB` pay); iş bitince VLM/SDXL boşaltılır. |
| **`A100_40GB`** | `35 – 60 GB` (A100 40 GB) | `unsloth/Qwen3-32B-bnb-4bit` (~20.5 GB) | 32B akıl yürütme/kodlama, RAG, görsel inceleme ve `SDXL-Base 1.0` | Embedding CPU'da; tekil ağır model (`>= 27 GB` ön kontrol + `>= 5 GB` yükleme sonrası KV payı). |
| **`A100_80GB_ULTRA`** | `>= 60 GB` (A100 80 GB / H100) | `unsloth/Qwen3-32B-bnb-4bit` + `Trendyol/Trendyol-LLM-8B-T1` | Tüm uzmanlar eşzamanlı | 5 uzman sıcak VRAM'de tutulur. |
| **`T4_ECO`** | `10 – 19.5 GB` (NVIDIA T4 15 GB) | `unsloth/Qwen3-8B-bnb-4bit` (~5.8 GB) | **Görsel üretim desteklenmez; yalnızca temel metin/sohbet ve hafif test** | Embedding CPU'da; tekil ağır model; ilk yanıt ~230 sn sürebilir, kalite düşüktür. |
| **Ultra Hafif / Acil** | `3.5 – 10 GB` veya düşük boş VRAM | `Qwen/Qwen2.5-3B-Instruct` (~2.4 GB) → `1.5B` (~1.3 GB) | Acil düşük bellek metin sohbeti | Boş VRAM kritik seviyedeyken otomatik düşüş katmanı. |
| **`CPU_FALLBACK`** | `< 3.5 GB` veya GPU yok | Ağır LLM yüklenmez | Web arayüzü, Router, RAG, Ground Check ve testler | Yerel CPU çalışması. |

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
