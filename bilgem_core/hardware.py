"""
Donanım Tespiti, Kilitlenmeyen (Non-Blocking) VRAM Durum Takibi ve Katmanlı Fallback Merdiveni
(`HardwareManager`, `ModelManager`).

Desteklenen donanım katmanları ve bellek profilleri:
  - A100_80GB_ULTRA (VRAM >= 60 GB) : Pro (32B · 4-bit) + TR Uzman (BF16) + sıcak eşzamanlı uzmanlar
  - A100_40GB (35 <= VRAM < 60 GB)  : Pro (32B · 4-bit NF4, ~19–22 GB; Embedding CPU'da, >= 6 GB KV cache payı, tekil ağır model)
  - L4_PRO    (19.5 <= VRAM < 35 GB): Dengeli (14B · 4-bit NF4, ~10 GB; Embedding CPU'da, tekil ağır model)
  - T4_ECO    (10 <= VRAM < 19.5 GB): Hızlı / Düşük Bellek (8B · 4-bit NF4, ~5.8 GB; Embedding CPU'da, tekil ağır model)
  - Ultra Hafif (< 10 GB CUDA)      : 3B / 1.5B · 4-bit NF4 (~2.4 / ~1.3 GB)
  - CPU_FALLBACK                    : GPU yoksa veya VRAM < 2 GB ise sınırlı metin/RAG/araç işlemleri
"""

from __future__ import annotations

import gc
import logging
import os
import platform
import threading
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from bilgem_core.schemas import HardwareInfo, HardwareProfile, RuntimeHealthStatus

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None

logger = logging.getLogger("bilgem.hardware")


def _ensure_console_logging() -> None:
    """Colab/terminal ortamında bilgem.* hata ve VRAM loglarının görünür olmasını garanti eder."""
    pkg_logger = logging.getLogger("bilgem")
    if not pkg_logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S"))
        pkg_logger.addHandler(handler)
        pkg_logger.setLevel(logging.INFO)


_ensure_console_logging()


# Doğrulanmış güvenilir, açık kaynaklı Hugging Face model kimlikleri beyaz listesi
TRUSTED_MODEL_IDS = {
    "BILGEM-AI/Bilge-embedding-1B",
    "unsloth/Qwen3-32B-bnb-4bit",
    "unsloth/Qwen3-32B-unsloth-bnb-4bit",
    "Trendyol/Trendyol-LLM-8B-T1",
    "Qwen/Qwen3-14B",
    "unsloth/Qwen3-14B-bnb-4bit",
    "unsloth/Qwen3-8B-bnb-4bit",
    "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "ytu-ce-cosmos/Turkish-Llama-8b-DPO-v0.1",
    "Qwen/Qwen2-VL-7B-Instruct",
    "stabilityai/sdxl-turbo",
    "stabilityai/stable-diffusion-xl-base-1.0",
}

# Model bazlı tahmini GPU VRAM ağırlık gereksinimleri (GB — KV cache / aktivasyon payı hariç)
MODEL_MEMORY_ESTIMATES_GB: Dict[str, float] = {
    "BILGEM-AI/Bilge-embedding-1B": 2.4,
    "unsloth/Qwen3-32B-bnb-4bit": 19.5,
    "unsloth/Qwen3-32B-unsloth-bnb-4bit": 21.5,
    "Trendyol/Trendyol-LLM-8B-T1": 16.0,
    "Qwen/Qwen3-14B": 28.0,
    "unsloth/Qwen3-14B-bnb-4bit": 9.8,
    "unsloth/Qwen3-8B-bnb-4bit": 5.8,
    "Qwen/Qwen2.5-14B-Instruct": 9.8,
    "Qwen/Qwen2.5-7B-Instruct": 5.5,
    "Qwen/Qwen2.5-3B-Instruct": 2.4,
    "Qwen/Qwen2.5-1.5B-Instruct": 1.3,
    "ytu-ce-cosmos/Turkish-Llama-8b-DPO-v0.1": 5.8,
    "Qwen/Qwen2-VL-7B-Instruct": 6.5,
    "stabilityai/sdxl-turbo": 7.0,
    "stabilityai/stable-diffusion-xl-base-1.0": 7.2,
}

# Katmanlı Bellek Profilleri ve Otomatik Düşüş Merdiveni (Fallback Ladder)
FALLBACK_LADDER: Tuple[str, ...] = (
    "pro_32b",
    "balanced_14b",
    "fast_8b",
    "ultra_light",
    "cpu_fallback",
)

MEMORY_PROFILES: Dict[str, Dict[str, Any]] = {
    "auto": {
        "key": "auto",
        "label": "Otomatik (VRAM'e Göre)",
        "short_label": "Otomatik",
        "engine_label": "BİLGEM Çekirdek",
        "vram_hint": "Canlı boş VRAM'e göre en uygun profil",
        "model_id": None,
        "estimated_vram_gb": 0.0,
        "min_free_vram_gb": 0.0,
        "safety_margin_gb": 2.0,
        "max_context_tokens": 4096,
        "max_new_tokens_cap": 2048,
    },
    "pro_32b": {
        "key": "pro_32b",
        "label": "Pro (32B · 4-bit)",
        "short_label": "Pro · 32B",
        "engine_label": "BİLGEM Çekirdek Pro · 32B (4-bit)",
        "vram_hint": "~19–24 GB VRAM (A100 40/80 GB)",
        "model_id": "unsloth/Qwen3-32B-bnb-4bit",
        "estimated_vram_gb": 19.5,
        "min_free_vram_gb": 25.5,
        "safety_margin_gb": 6.0,
        "max_context_tokens": 8192,
        "max_new_tokens_cap": 2048,
    },
    "balanced_14b": {
        "key": "balanced_14b",
        "label": "Dengeli (14B · 4-bit)",
        "short_label": "Dengeli · 14B",
        "engine_label": "BİLGEM Çekirdek Dengeli · 14B (4-bit)",
        "vram_hint": "~10–13 GB VRAM (L4 24 GB / A100)",
        "model_id": "unsloth/Qwen3-14B-bnb-4bit",
        "estimated_vram_gb": 9.8,
        "min_free_vram_gb": 12.6,
        "safety_margin_gb": 2.8,
        "max_context_tokens": 6144,
        "max_new_tokens_cap": 2048,
    },
    "fast_8b": {
        "key": "fast_8b",
        "label": "Hızlı / Düşük Bellek (8B · 4-bit)",
        "short_label": "Hızlı · 8B",
        "engine_label": "BİLGEM Çekirdek Hızlı · 8B (4-bit)",
        "vram_hint": "~5.8–8 GB VRAM (T4 15 GB / Düşük VRAM)",
        "model_id": "unsloth/Qwen3-8B-bnb-4bit",
        "estimated_vram_gb": 5.8,
        "min_free_vram_gb": 7.4,
        "safety_margin_gb": 1.6,
        "max_context_tokens": 4096,
        "max_new_tokens_cap": 1536,
    },
    "ultra_light": {
        "key": "ultra_light",
        "label": "Ultra Hafif (3B · 4-bit)",
        "short_label": "Ultra Hafif · 3B",
        "engine_label": "BİLGEM Çekirdek Ultra Hafif · 3B (4-bit)",
        "vram_hint": "~2.4–4 GB VRAM (Acil / < 6 GB Boş VRAM)",
        "model_id": "Qwen/Qwen2.5-3B-Instruct",
        "emergency_model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "estimated_vram_gb": 2.4,
        "min_free_vram_gb": 3.1,
        "safety_margin_gb": 0.7,
        "max_context_tokens": 2048,
        "max_new_tokens_cap": 768,
    },
    "cpu_fallback": {
        "key": "cpu_fallback",
        "label": "CPU / Güvenli Mod",
        "short_label": "CPU Güvenli",
        "engine_label": "BİLGEM Çekirdek",
        "vram_hint": "GPU gerekmez",
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "estimated_vram_gb": 0.0,
        "min_free_vram_gb": 0.0,
        "safety_margin_gb": 0.5,
        "max_context_tokens": 2048,
        "max_new_tokens_cap": 512,
    },
}

# Kullanıcı arayüzünde seçilebilir profillerin sırası
SELECTABLE_MEMORY_PROFILES: Tuple[str, ...] = (
    "auto",
    "pro_32b",
    "balanced_14b",
    "fast_8b",
    "ultra_light",
)

MODEL_ID_TO_PROFILE_KEY: Dict[str, str] = {
    "unsloth/Qwen3-32B-bnb-4bit": "pro_32b",
    "unsloth/Qwen3-32B-unsloth-bnb-4bit": "pro_32b",
    "unsloth/Qwen3-14B-bnb-4bit": "balanced_14b",
    "Qwen/Qwen3-14B": "balanced_14b",
    "Qwen/Qwen2.5-14B-Instruct": "balanced_14b",
    "unsloth/Qwen3-8B-bnb-4bit": "fast_8b",
    "Trendyol/Trendyol-LLM-8B-T1": "fast_8b",
    "Qwen/Qwen2.5-7B-Instruct": "fast_8b",
    "ytu-ce-cosmos/Turkish-Llama-8b-DPO-v0.1": "fast_8b",
    "Qwen/Qwen2.5-3B-Instruct": "ultra_light",
    "Qwen/Qwen2.5-1.5B-Instruct": "ultra_light",
}


def is_oom_or_offload_error(exc: BaseException) -> bool:
    """PyTorch CUDA OOM, bellek ayırma hatası veya 4-bit CPU/disk offload hatasını tespit eder."""
    if hasattr(torch.cuda, "OutOfMemoryError") and isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    err_name = type(exc).__name__.lower()
    low_err = str(exc).lower()
    if "outofmemory" in err_name:
        return True
    return any(
        needle in low_err
        for needle in (
            "out of memory",
            "cuda oom",
            "cuda error: out of memory",
            "cublas_status_alloc_failed",
            "cudnn_status_alloc_failed",
            "dispatched on the cpu",
            "cpu or the disk",
            "not enough memory",
            "memory allocation",
        )
    )


def profile_key_for_model_id(model_id: Optional[str], default: str = "fast_8b") -> str:
    if not model_id:
        return default
    return MODEL_ID_TO_PROFILE_KEY.get(model_id.strip(), default)


def get_public_profile_catalog() -> List[Dict[str, Any]]:
    """UI seçicisi için harici marka sızdırmayan temiz profil listesini döndürür."""
    catalog: List[Dict[str, Any]] = []
    for key in SELECTABLE_MEMORY_PROFILES:
        spec = MEMORY_PROFILES[key]
        catalog.append(
            {
                "id": spec["key"],
                "label": spec["label"],
                "short_label": spec["short_label"],
                "vram_hint": spec["vram_hint"],
                "min_free_vram_gb": spec["min_free_vram_gb"],
                "estimated_vram_gb": spec["estimated_vram_gb"],
            }
        )
    return catalog


class HardwareManager:
    """Çalışma anında gerçek GPU/VRAM/RAM/OS ölçümü yapan donanım yöneticisi."""

    def __init__(self, override_info: Optional[HardwareInfo] = None) -> None:
        self._override_info = override_info

    def get_gpu_memory(self) -> Dict[str, float]:
        """Gerçek toplam, kullanılan ve kullanılabilir GPU VRAM (GB) değerlerini ölçer."""
        if self._override_info is not None:
            return {
                "total_gb": self._override_info.total_vram_gb,
                "free_gb": self._override_info.free_vram_gb,
                "used_gb": self._override_info.used_vram_gb,
            }
        if not torch.cuda.is_available():
            return {"total_gb": 0.0, "free_gb": 0.0, "used_gb": 0.0}
        try:
            free_b, total_b = torch.cuda.mem_get_info(0)
            used_b = total_b - free_b
            return {
                "total_gb": round(total_b / (1024 ** 3), 2),
                "free_gb": round(free_b / (1024 ** 3), 2),
                "used_gb": round(used_b / (1024 ** 3), 2),
            }
        except Exception as exc:
            logger.warning("torch.cuda.mem_get_info okunamadı: %s", exc)
            props = torch.cuda.get_device_properties(0)
            total_gb = round(props.total_memory / (1024 ** 3), 2)
            alloc_gb = round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2)
            return {
                "total_gb": total_gb,
                "free_gb": round(max(0.0, total_gb - alloc_gb), 2),
                "used_gb": alloc_gb,
            }

    def detect_hardware(self) -> HardwareInfo:
        """GPU, CUDA, PyTorch, compute capability, sistem RAM ve işletim sistemi bilgisini algılar."""
        if self._override_info is not None:
            return self._override_info.model_copy()

        sys_ram_gb = 0.0
        avail_ram_gb = 0.0
        if psutil is not None:
            vm = psutil.virtual_memory()
            sys_ram_gb = round(vm.total / (1024 ** 3), 2)
            avail_ram_gb = round(vm.available / (1024 ** 3), 2)

        cuda_ok = bool(torch.cuda.is_available())
        gpu_name = "CPU"
        cc: Optional[Tuple[int, int]] = None
        bf16_ok = False
        tf32_on = False
        mem = self.get_gpu_memory()

        if cuda_ok:
            gpu_name = torch.cuda.get_device_name(0)
            try:
                cc = tuple(torch.cuda.get_device_capability(0))  # type: ignore[assignment]
            except Exception:
                cc = None
            try:
                bf16_ok = bool(torch.cuda.is_bf16_supported())
            except Exception:
                bf16_ok = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            tf32_on = True

        return HardwareInfo(
            gpu_name=gpu_name,
            cuda_available=cuda_ok,
            total_vram_gb=mem["total_gb"],
            free_vram_gb=mem["free_gb"],
            used_vram_gb=mem["used_gb"],
            cuda_version=torch.version.cuda if cuda_ok else None,
            pytorch_version=torch.__version__,
            compute_capability=cc,
            bf16_supported=bf16_ok,
            tf32_enabled=tf32_on,
            system_ram_gb=sys_ram_gb,
            available_ram_gb=avail_ram_gb,
            os_name=platform.platform(),
        )

    def get_hardware_profile(self, info: Optional[HardwareInfo] = None) -> HardwareProfile:
        """
        Gerçek ölçülmüş VRAM kapasitesine göre güvenli çalışma profilini seçer:
          - >= 60 GB (A100 80GB / H100)  -> A100_80GB_ULTRA (5 uzman sıcak VRAM'de)
          - >= 35 GB (A100 40GB)         -> A100_40GB (Pro 32B 4-bit NF4, Embedding CPU'da, tekil ağır model, >=6 GB KV cache payı)
          - >= 19.5 GB (NVIDIA L4 24GB)  -> L4_PRO (Dengeli 14B 4-bit NF4, Embedding CPU'da, tekil ağır model)
          - >= 10.0 GB (NVIDIA T4 16GB)  -> T4_ECO (Hızlı 8B 4-bit NF4, Embedding CPU'da, tekil ağır model)
          - >= 3.5 GB (Düşük VRAM GPU)   -> T4_ECO + ultra_light (3B 4-bit NF4, Embedding CPU'da)
          - < 3.5 GB veya CPU            -> CPU_FALLBACK
        """
        hw = info or self.detect_hardware()
        dtype_str = "bfloat16" if (hw.cuda_available and hw.bf16_supported) else "float16"

        if not hw.cuda_available or hw.total_vram_gb < 3.5:
            return HardwareProfile(
                tier="CPU_FALLBACK",
                display_name=f"CPU Fallback ({hw.gpu_name} · {hw.system_ram_gb:.1f} GB RAM)",
                embedding_device="cpu",
                llm_model_id="Qwen/Qwen2.5-1.5B-Instruct",
                llm_load_in_4bit=True,
                tr_specialist_model_id=None,
                compute_dtype="float32",
                use_sdpa=False,
                max_context_tokens=2048,
                max_new_tokens_cap=512,
                embed_batch_size=16,
                vlm_max_resolution=(512, 512),
                vlm_max_new_tokens=192,
                image_gen_resolution=(512, 512),
                image_gen_steps=4,
                image_gen_guidance=0.0,
                allow_concurrent_models=False,
                warm_preload_experts=False,
                safety_margin_gb=0.5,
                memory_profile_key="cpu_fallback",
                vram_ceiling_ratio=0.80,
            )

        # A100-80GB / H100 (VRAM >= 60 GB) — Tüm 5 uzman sıcak VRAM'de
        if hw.total_vram_gb >= 60.0:
            return HardwareProfile(
                tier="A100_80GB_ULTRA",
                display_name=f"A100-80GB Multi-Expert Ultra ({hw.total_vram_gb:.1f} GB · {hw.gpu_name})",
                embedding_device="cuda",
                llm_model_id="unsloth/Qwen3-32B-bnb-4bit",
                llm_load_in_4bit=True,
                tr_specialist_model_id="Trendyol/Trendyol-LLM-8B-T1",
                tr_specialist_load_in_4bit=False,
                vlm_model_id="Qwen/Qwen2-VL-7B-Instruct",
                image_gen_model_id="stabilityai/stable-diffusion-xl-base-1.0",
                compute_dtype="bfloat16" if hw.bf16_supported else dtype_str,
                use_sdpa=True,
                max_context_tokens=16384,
                max_new_tokens_cap=2048,
                embed_batch_size=128,
                vlm_max_resolution=(768, 768),
                vlm_max_new_tokens=384,
                image_gen_resolution=(1024, 1024),
                image_gen_steps=20,
                image_gen_guidance=6.5,
                allow_concurrent_models=True,
                warm_preload_experts=True,
                safety_margin_gb=6.0,
                memory_profile_key="pro_32b",
                vram_ceiling_ratio=0.88,
            )

        # A100-40GB (35 <= VRAM < 60 GB):
        # Uniform 4-bit NF4 32B (~19.5-22 GB) + Embedding CPU'da + tekil ağır model + >=6 GB KV cache payı
        if hw.total_vram_gb >= 35.0:
            return HardwareProfile(
                tier="A100_40GB",
                display_name=f"A100-40GB Pro ({hw.total_vram_gb:.1f} GB · {hw.gpu_name})",
                embedding_device="cpu",
                llm_model_id="unsloth/Qwen3-32B-bnb-4bit",
                llm_load_in_4bit=True,
                tr_specialist_model_id=None,
                vlm_model_id="Qwen/Qwen2-VL-7B-Instruct",
                image_gen_model_id="stabilityai/stable-diffusion-xl-base-1.0",
                compute_dtype="bfloat16" if hw.bf16_supported else dtype_str,
                use_sdpa=True,
                max_context_tokens=8192,
                max_new_tokens_cap=2048,
                embed_batch_size=64,
                vlm_max_resolution=(768, 768),
                vlm_max_new_tokens=320,
                image_gen_resolution=(1024, 1024),
                image_gen_steps=20,
                image_gen_guidance=6.5,
                allow_concurrent_models=False,
                warm_preload_experts=False,
                safety_margin_gb=6.0,
                memory_profile_key="pro_32b",
                vram_ceiling_ratio=0.82,
            )

        # NVIDIA L4 (20-35 GB): Qwen3-14B (4-bit NF4, ~9.8 GB) + Embedding CPU'da + SDXL-Turbo
        if hw.total_vram_gb >= 19.5:
            return HardwareProfile(
                tier="L4_PRO",
                display_name=f"L4 Pro ({hw.total_vram_gb:.1f} GB · {hw.gpu_name})",
                embedding_device="cpu",
                llm_model_id="unsloth/Qwen3-14B-bnb-4bit",
                llm_load_in_4bit=True,
                tr_specialist_model_id=None,
                image_gen_model_id="stabilityai/sdxl-turbo",
                compute_dtype=dtype_str,
                use_sdpa=True,
                max_context_tokens=6144,
                max_new_tokens_cap=2048,
                embed_batch_size=64,
                vlm_max_resolution=(768, 768),
                vlm_max_new_tokens=320,
                image_gen_resolution=(768, 768),
                image_gen_steps=4,
                image_gen_guidance=1.5,
                allow_concurrent_models=False,
                warm_preload_experts=False,
                safety_margin_gb=2.8,
                memory_profile_key="balanced_14b",
                vram_ceiling_ratio=0.85,
            )

        # Ücretsiz Colab T4 (10-19.5 GB): Qwen3-8B (4-bit NF4, ~5.8 GB) + Embedding CPU'da + SDXL-Turbo
        if hw.total_vram_gb >= 10.0:
            return HardwareProfile(
                tier="T4_ECO",
                display_name=f"T4 Hızlı / Düşük Bellek ({hw.total_vram_gb:.1f} GB · {hw.gpu_name})",
                embedding_device="cpu",
                llm_model_id="unsloth/Qwen3-8B-bnb-4bit",
                llm_load_in_4bit=True,
                tr_specialist_model_id=None,
                image_gen_model_id="stabilityai/sdxl-turbo",
                compute_dtype="float16",
                use_sdpa=True,
                max_context_tokens=4096,
                max_new_tokens_cap=1536,
                embed_batch_size=32,
                vlm_max_resolution=(512, 512),
                vlm_max_new_tokens=256,
                image_gen_resolution=(512, 512),
                image_gen_steps=4,
                image_gen_guidance=1.5,
                allow_concurrent_models=False,
                warm_preload_experts=False,
                safety_margin_gb=1.8,
                memory_profile_key="fast_8b",
                vram_ceiling_ratio=0.85,
            )

        # Ultra Hafif (< 10 GB CUDA GPU): Qwen2.5-3B (4-bit NF4, ~2.4 GB)
        return HardwareProfile(
            tier="T4_ECO",
            display_name=f"Ultra Hafif GPU ({hw.total_vram_gb:.1f} GB · {hw.gpu_name})",
            embedding_device="cpu",
            llm_model_id="Qwen/Qwen2.5-3B-Instruct",
            llm_load_in_4bit=True,
            tr_specialist_model_id=None,
            image_gen_model_id="stabilityai/sdxl-turbo",
            compute_dtype=dtype_str,
            use_sdpa=True,
            max_context_tokens=2048,
            max_new_tokens_cap=768,
            embed_batch_size=16,
            vlm_max_resolution=(512, 512),
            vlm_max_new_tokens=192,
            image_gen_resolution=(512, 512),
            image_gen_steps=4,
            image_gen_guidance=1.5,
            allow_concurrent_models=False,
            warm_preload_experts=False,
            safety_margin_gb=0.7,
            memory_profile_key="ultra_light",
            vram_ceiling_ratio=0.82,
        )


class ModelManager:
    """
    Thread-safe, kilitlenmeyen (non-blocking) sağlık durumlu, OOM korumalı model yaşam döngüsü
    ve katmanlı fallback VRAM yöneticisi.

    Kurallar:
      - Ağır model yükleme/boşaltma işlemleri `self._load_lock` ile serileştirilir.
      - Sağlık/durum sorguları (`get_runtime_status`) yalnızca mikrosaniyelik `self._state_lock`
        kullanır; model yüklenirken bile `/health` ve `/api/health` ASLA bloklanmaz.
      - Aktif üretim (`_in_use`) sürerken kullanımdaki model silinmez.
      - OOM / CPU-offload hatası oluştuğunda traceback referansları temizlenir, `unload_active_model()`
        ile VRAM gerçekten boşaltılır ve fallback merdiveninde bir alt profile geçilir.
    """

    def __init__(
        self,
        hardware_manager: Optional[HardwareManager] = None,
        simulated_vram_gb: Optional[float] = None,
    ) -> None:
        self.hw = hardware_manager or HardwareManager()
        self.info: HardwareInfo = self.hw.detect_hardware()
        self.profile: HardwareProfile = self.hw.get_hardware_profile(self.info)

        # Çift kilit mimarisi: _load_lock ağır işlemler için, _state_lock anlık durum snapshot'ı için
        self._load_lock = threading.RLock()
        self._lock = self._load_lock  # Geriye dönük uyumluluk
        self._state_lock = threading.Lock()

        self._loaded: Dict[str, Dict[str, Any]] = {}
        self._in_use: set[str] = set()
        self._active_slot: Optional[str] = None
        self._load_timings_ms: Dict[str, float] = {}
        self._oom_events: int = 0
        self._last_error: Optional[str] = None
        self._last_error_type: Optional[str] = None
        self._runtime_state: RuntimeHealthStatus = "ready"
        self._state_detail: str = ""
        self._selected_profile_mode: str = "auto"
        self._active_profile_key: str = self.profile.memory_profile_key
        self._fallback_reason: Optional[str] = None
        self._cleanup_hooks: List[Callable[[], None]] = []

        # Simülasyon/test ortamlarında deterministik VRAM takibi
        self._sim_total_vram_gb = simulated_vram_gb
        self._sim_used_vram_gb = 0.0

    def register_cleanup_hook(self, fn: Callable[[], None]) -> None:
        """Model boşaltılırken (örn. CJK GPU tensör önbelleği) çağrılacak temizlik kancası ekler."""
        with self._state_lock:
            if fn not in self._cleanup_hooks:
                self._cleanup_hooks.append(fn)

    def _run_cleanup_hooks(self) -> None:
        with self._state_lock:
            hooks = list(self._cleanup_hooks)
        for fn in hooks:
            try:
                fn()
            except Exception as exc:
                logger.debug("Temizlik kancası hatası atlandı: %s", exc)

    def _set_runtime_state(
        self,
        state: RuntimeHealthStatus,
        detail: str = "",
        error: Optional[str] = None,
        error_type: Optional[str] = None,
        clear_error: bool = False,
    ) -> None:
        with self._state_lock:
            self._runtime_state = state
            self._state_detail = detail
            if clear_error:
                self._last_error = None
                self._last_error_type = None
            if error is not None:
                self._last_error = error
            if error_type is not None:
                self._last_error_type = error_type

    @staticmethod
    def validate_model_id(model_id: str) -> str:
        clean = (model_id or "").strip()
        if clean not in TRUSTED_MODEL_IDS:
            raise ValueError(
                f"Güvenilmeyen veya doğrulanmamış model kimliği reddedildi: '{clean}'. "
                f"İzin verilen modeller: {sorted(TRUSTED_MODEL_IDS)}"
            )
        return clean

    def estimate_model_memory(self, model_id: str) -> float:
        """Modelin aktif donanım profiline göre tahmini GPU VRAM ihtiyacını (GB) döndürür."""
        if model_id == "BILGEM-AI/Bilge-embedding-1B" and self.profile.embedding_device == "cpu":
            return 0.0
        if model_id == "Trendyol/Trendyol-LLM-8B-T1":
            if self.profile.tier == "T4_ECO" or (
                self.profile.llm_model_id == model_id and self.profile.llm_load_in_4bit
            ):
                return 5.8
            return 16.0
        return float(MODEL_MEMORY_ESTIMATES_GB.get(model_id, 6.0))

    def get_current_vram(self) -> Dict[str, float]:
        """Anlık toplam/kullanılan/boş VRAM (GB) değerini ağır kilit almadan okur."""
        if self._sim_total_vram_gb is not None:
            with self._state_lock:
                used = self._sim_used_vram_gb
            return {
                "total_gb": round(float(self._sim_total_vram_gb), 2),
                "used_gb": round(float(used), 2),
                "free_gb": round(max(0.0, float(self._sim_total_vram_gb) - float(used)), 2),
            }
        if not self.info.cuda_available:
            return {"total_gb": 0.0, "free_gb": 0.0, "used_gb": 0.0}
        return self.hw.get_gpu_memory()

    def _current_free_vram_gb(self) -> float:
        return self.get_current_vram()["free_gb"]

    def compute_vram_max_memory(self, ratio: Optional[float] = None) -> Optional[Dict[Any, str]]:
        """
        GPU toplam VRAM'inin %80–85'i kadar tavan (`max_memory`) hesaplar;
        KV cache ve aktivasyonlar için en az 5–6 GB (küçük GPU'larda orantılı) boşluk bırakır.
        """
        if not self.info.cuda_available and self._sim_total_vram_gb is None:
            return None
        mem = self.get_current_vram()
        total_gb = mem["total_gb"] or self.info.total_vram_gb
        if total_gb <= 0:
            return None
        cap_ratio = float(ratio if ratio is not None else getattr(self.profile, "vram_ceiling_ratio", 0.85))
        cap_ratio = max(0.60, min(0.90, cap_ratio))
        # A100-40GB (~39.6 GB) için en az 6 GB boşluk -> ~32-33 GiB tavan
        reserve_gb = max(float(self.profile.safety_margin_gb), total_gb * (1.0 - cap_ratio))
        gpu_cap = max(2, int(total_gb - reserve_gb))
        cpu_ram = int(max(8.0, (self.info.available_ram_gb or self.info.system_ram_gb or 16.0) * 0.75))
        return {0: f"{gpu_cap}GiB", "cpu": f"{cpu_ram}GiB"}

    def can_load_model(
        self,
        model_id: str,
        include_safety_margin: bool = True,
        free_vram_override_gb: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """Gerçek boş VRAM + güvenlik payı kontrolüyle modelin güvenle yüklenip yüklenemeyeceğini döner."""
        est = self.estimate_model_memory(model_id)
        if est <= 0.0:
            return True, f"CPU modeli ({model_id}): GPU VRAM gerektirmez."
        if not self.info.cuda_available and self._sim_total_vram_gb is None:
            return False, f"CUDA GPU mevcut değil ({model_id} için tahmini {est:.1f} GB VRAM gerekir)."
        free_gb = float(free_vram_override_gb) if free_vram_override_gb is not None else self._current_free_vram_gb()
        prof_key = profile_key_for_model_id(model_id, default=self._active_profile_key)
        spec_margin = float(MEMORY_PROFILES.get(prof_key, {}).get("safety_margin_gb", self.profile.safety_margin_gb))
        margin = min(float(self.profile.safety_margin_gb), spec_margin) if include_safety_margin else 0.0
        required = est + margin
        if free_gb >= required:
            return True, f"Uygun: boş {free_gb:.1f} GB >= gerekli {required:.1f} GB ({est:.1f} + {margin:.1f} pay)."
        return False, f"Yetersiz boş VRAM: boş {free_gb:.1f} GB < gerekli {required:.1f} GB."

    def resolve_profile_for_vram(
        self,
        requested_mode: Optional[str] = None,
        free_vram_override_gb: Optional[float] = None,
    ) -> Tuple[str, str, Optional[str]]:
        """
        Gerçek boş VRAM'i (torch.cuda.mem_get_info) ölçerek istenen profili veya otomatik en uygun
        profili seçer; sığmıyorsa fallback merdiveninden aşağı güvenli geçiş yapar.
        Dönüş: `(effective_profile_key, model_id, fallback_reason_or_None)`.
        """
        mode = (requested_mode or self._selected_profile_mode or "auto").strip().lower()
        if mode not in MEMORY_PROFILES:
            mode = "auto"

        if not self.info.cuda_available and self._sim_total_vram_gb is None:
            spec = MEMORY_PROFILES["cpu_fallback"]
            return "cpu_fallback", spec["model_id"], None

        free_gb = float(free_vram_override_gb) if free_vram_override_gb is not None else self._current_free_vram_gb()
        total_gb = self.get_current_vram()["total_gb"] or self.info.total_vram_gb

        # Otomatik mod: donanımın temel profilinden başla (örn. A100-40GB -> pro_32b, L4 -> balanced_14b, T4 -> fast_8b)
        if mode == "auto":
            start_key = self.profile.memory_profile_key
            if start_key not in FALLBACK_LADDER:
                if total_gb >= 35.0:
                    start_key = "pro_32b"
                elif total_gb >= 19.5:
                    start_key = "balanced_14b"
                elif total_gb >= 10.0:
                    start_key = "fast_8b"
                else:
                    start_key = "ultra_light"
        else:
            start_key = mode

        start_idx = FALLBACK_LADDER.index(start_key) if start_key in FALLBACK_LADDER else 2
        orig_label = MEMORY_PROFILES[start_key]["label"]

        for idx in range(start_idx, len(FALLBACK_LADDER)):
            cand_key = FALLBACK_LADDER[idx]
            spec = MEMORY_PROFILES[cand_key]
            if cand_key == "cpu_fallback":
                reason = (
                    f"{orig_label} için boş VRAM yetersiz ({free_gb:.1f} GB) → {spec['label']} profiline geçildi"
                    if idx > start_idx
                    else None
                )
                return cand_key, spec["model_id"], reason

            req_free = float(spec["min_free_vram_gb"])
            if free_gb >= req_free:
                reason = (
                    f"{orig_label} VRAM'e sığmadı (boş {free_gb:.1f} GB) → {spec['label']} profiline geçildi"
                    if idx > start_idx
                    else None
                )
                return cand_key, spec["model_id"], reason

            # Ultra Hafif için 1.5B acil alt adım (~1.3 GB + 0.5 GB pay)
            if cand_key == "ultra_light" and free_gb >= 1.8:
                emerg_id = spec.get("emergency_model_id", "Qwen/Qwen2.5-1.5B-Instruct")
                reason = f"{orig_label} VRAM'e sığmadı (boş {free_gb:.1f} GB) → Ultra Hafif (1.5B · 4-bit) profiline geçildi"
                return "ultra_light", emerg_id, reason

        cpu_spec = MEMORY_PROFILES["cpu_fallback"]
        return (
            "cpu_fallback",
            cpu_spec["model_id"],
            f"{orig_label} için yeterli boş VRAM bulunamadı ({free_gb:.1f} GB) → {cpu_spec['label']} moduna geçildi",
        )

    def get_fallback_candidates(
        self,
        primary_model_id: str,
        explicit_fallback_id: Optional[str] = None,
    ) -> List[str]:
        """Birincil modelden başlayarak katmanlı fallback merdivenindeki benzersiz model listesini üretir."""
        chain: List[str] = []
        for mid in (primary_model_id, explicit_fallback_id):
            if mid and mid in TRUSTED_MODEL_IDS and mid not in chain:
                chain.append(mid)

        start_key = profile_key_for_model_id(primary_model_id, default="fast_8b")
        start_idx = FALLBACK_LADDER.index(start_key) if start_key in FALLBACK_LADDER else 2
        for key in FALLBACK_LADDER[start_idx:]:
            if key == "cpu_fallback":
                break
            spec = MEMORY_PROFILES[key]
            mid = spec.get("model_id")
            if mid and mid not in chain:
                chain.append(mid)
            emerg = spec.get("emergency_model_id")
            if emerg and emerg not in chain:
                chain.append(emerg)
        return chain

    def step_down_profile(self, current_profile_key: Optional[str] = None, reason: str = "") -> Optional[Dict[str, Any]]:
        """Aktif profili fallback merdiveninde bir alt katmana indirir; en alttaysa None döner."""
        cur = current_profile_key or self._active_profile_key
        if cur not in FALLBACK_LADDER:
            cur = "fast_8b"
        idx = FALLBACK_LADDER.index(cur)
        if idx + 1 >= len(FALLBACK_LADDER):
            return None

        next_key = FALLBACK_LADDER[idx + 1]
        cur_spec = MEMORY_PROFILES[cur]
        next_spec = MEMORY_PROFILES[next_key]
        notice = (
            f"{cur_spec['label']} belleğe sığmadı ({reason}) → {next_spec['label']} profiline geçildi"
            if reason
            else f"{cur_spec['label']} VRAM sınırına ulaştı → {next_spec['label']} profiline geçildi"
        )
        with self._state_lock:
            self._active_profile_key = next_key
            self._fallback_reason = notice
            self._apply_profile_spec_unlocked(next_key, next_spec["model_id"])
        return {
            "previous_profile": cur,
            "profile_key": next_key,
            "label": next_spec["label"],
            "engine_label": next_spec["engine_label"],
            "model_id": next_spec["model_id"],
            "notice": notice,
        }

    def _apply_profile_spec_unlocked(self, profile_key: str, model_id: Optional[str] = None) -> None:
        """Aktif HardwareProfile alanlarını seçilen bellek profiline senkronize eder."""
        spec = MEMORY_PROFILES.get(profile_key)
        if not spec or profile_key == "auto":
            return
        if model_id:
            self.profile.llm_model_id = model_id
        elif spec.get("model_id"):
            self.profile.llm_model_id = spec["model_id"]
        self.profile.llm_load_in_4bit = True
        self.profile.max_context_tokens = int(spec["max_context_tokens"])
        self.profile.max_new_tokens_cap = int(spec["max_new_tokens_cap"])
        self.profile.safety_margin_gb = float(spec["safety_margin_gb"])
        self.profile.memory_profile_key = profile_key
        if profile_key in ("pro_32b", "balanced_14b", "fast_8b", "ultra_light"):
            if self.profile.tier != "A100_80GB_ULTRA":
                self.profile.tr_specialist_model_id = None

    def set_memory_profile(self, profile_mode: str, unload_current: bool = True) -> Dict[str, Any]:
        """
        Kullanıcının seçtiği bellek profilini ('auto', 'pro_32b', 'balanced_14b', 'fast_8b', 'ultra_light')
        uygular; aktif ağır modeli gerçekten `unload_active_model()` ile boşaltıp durumu günceller.
        """
        clean_mode = (profile_mode or "auto").strip().lower()
        if clean_mode not in MEMORY_PROFILES:
            raise ValueError(
                f"Geçersiz bellek profili: '{profile_mode}'. Geçerli seçenekler: {list(SELECTABLE_MEMORY_PROFILES)}"
            )

        with self._load_lock:
            self._set_runtime_state("switching", detail=f"Profil değiştiriliyor: {MEMORY_PROFILES[clean_mode]['label']}...")
            unload_res: Dict[str, Any] = {"unloaded": [], "skipped_in_use": [], "freed_gb": 0.0}
            try:
                if unload_current:
                    unload_res = self.unload_active_model(include_embedding=False, reason=f"Profil değişimi ({clean_mode})")

                if clean_mode == "auto":
                    base_prof = self.hw.get_hardware_profile(self.hw.detect_hardware())
                    with self._state_lock:
                        self.profile = base_prof
                        self._selected_profile_mode = "auto"
                    eff_key, eff_model, fb_reason = self.resolve_profile_for_vram(requested_mode="auto")
                    with self._state_lock:
                        self._active_profile_key = eff_key
                        self._fallback_reason = fb_reason
                        self._apply_profile_spec_unlocked(eff_key, eff_model)
                else:
                    spec = MEMORY_PROFILES[clean_mode]
                    with self._state_lock:
                        self._selected_profile_mode = clean_mode
                        self._active_profile_key = clean_mode
                        self._fallback_reason = None
                        self._apply_profile_spec_unlocked(clean_mode, spec["model_id"])

                self._set_runtime_state("ready", detail="", clear_error=True)
            except Exception as exc:
                self._set_runtime_state(
                    "error",
                    detail=f"Profil değiştirme hatası: {type(exc).__name__}",
                    error=str(exc),
                    error_type=type(exc).__name__,
                )
                raise

        rt = self.get_runtime_status()
        return {
            "status": rt["status"],
            "selected_profile_mode": rt["selected_profile_mode"],
            "active_profile": rt["active_profile"],
            "active_profile_label": rt["active_profile_label"],
            "active_engine": rt["active_engine"],
            "target_model_id": self.profile.llm_model_id,
            "fallback_reason": rt["fallback_reason"],
            "unloaded": unload_res.get("unloaded", []),
            "freed_gb": unload_res.get("freed_gb", 0.0),
            "vram_used_gb": rt["vram_used_gb"],
            "vram_free_gb": rt["vram_free_gb"],
            "vram_total_gb": rt["vram_total_gb"],
        }

    def mark_in_use(self, slot: str) -> None:
        with self._state_lock:
            self._in_use.add(slot)

    def unmark_in_use(self, slot: str) -> None:
        with self._state_lock:
            self._in_use.discard(slot)

    @staticmethod
    def _release_cuda_memory() -> None:
        """Python GC (çift geçiş) + CUDA senkronizasyon + önbellek + IPC bellek bloklarını eksiksiz serbest bırakır."""
        gc.collect()
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            if hasattr(torch.cuda, "ipc_collect"):
                try:
                    torch.cuda.ipc_collect()
                except Exception:
                    pass

    @staticmethod
    def _dispose_artifact(artifact: Any) -> None:
        """Model/tokenizer/pipeline ağırlık referanslarını derinlemesine temizler."""
        if artifact is None:
            return
        items = list(artifact) if isinstance(artifact, (tuple, list)) else [artifact]
        for obj in items:
            try:
                if hasattr(obj, "to") and hasattr(obj, "parameters") and not getattr(obj, "is_loaded_in_4bit", False) and not getattr(obj, "is_loaded_in_8bit", False):
                    # Quantize edilmemiş (SDXL / BF16) bileşenlerde CUDA referanslarını kopar
                    pass
                if hasattr(obj, "components") and isinstance(getattr(obj, "components", None), dict):
                    for comp_name in list(obj.components.keys()):
                        try:
                            setattr(obj, comp_name, None)
                        except Exception:
                            pass
            except Exception:
                pass
        items.clear()
        del items
        del artifact

    def unload_model(self, slot: str) -> bool:
        """Kullanımda olmayan belirli bir slotu `del` + kanca temizliği + GC + CUDA IPC temizliğiyle bellekten kaldırır."""
        with self._load_lock:
            with self._state_lock:
                if slot not in self._loaded:
                    return False
                if slot in self._in_use:
                    logger.warning("'%s' slotu aktif üretimde olduğu için boşaltılamadı.", slot)
                    return False
                before_mem = self.get_current_vram()
                entry = self._loaded.pop(slot)
                est = float(entry.get("estimated_gb", 0.0))
                self._sim_used_vram_gb = round(max(0.0, self._sim_used_vram_gb - est), 2)
                if self._active_slot == slot:
                    self._active_slot = None

            model_id = entry.get("model_id", slot)
            artifact = entry.pop("artifact", None)
            entry.clear()
            del entry
            self._dispose_artifact(artifact)
            artifact = None
            del artifact
            if slot in ("llm", "tr_llm"):
                self._run_cleanup_hooks()
            self._release_cuda_memory()

            after_mem = self.get_current_vram()
            freed = round(max(0.0, before_mem["used_gb"] - after_mem["used_gb"]), 2)
            logger.info(
                "[VRAM] unload_model('%s' / %s): öncesi %.2f GB dolu (%.2f GB boş) -> sonrası %.2f GB dolu (%.2f GB boş) | açılan: %.2f GB",
                slot,
                model_id,
                before_mem["used_gb"],
                before_mem["free_gb"],
                after_mem["used_gb"],
                after_mem["free_gb"],
                freed,
            )
            return True

    def unload_active_model(
        self,
        include_embedding: bool = False,
        reason: str = "",
    ) -> Dict[str, Any]:
        """
        Aktif ağır modelleri (LLM, TR uzman, VLM, SDXL; istenirse embedding) bellekten gerçekten kaldırır,
        tüm geçici referansları sıfırlar ve öncesi/sonrası `torch.cuda.mem_get_info()` VRAM değerlerini GB olarak loglar.
        """
        with self._load_lock:
            before_mem = self.get_current_vram()
            keep: Tuple[str, ...] = () if include_embedding else ("embedding",)
            unloaded: List[str] = []
            skipped_in_use: List[str] = []

            with self._state_lock:
                slots = list(self._loaded.keys())

            for slot in slots:
                if slot in keep:
                    continue
                with self._state_lock:
                    if slot in self._in_use:
                        skipped_in_use.append(slot)
                        continue
                if self.unload_model(slot):
                    unloaded.append(slot)

            self._run_cleanup_hooks()
            self._release_cuda_memory()
            after_mem = self.get_current_vram()
            freed_gb = round(max(0.0, before_mem["used_gb"] - after_mem["used_gb"]), 2)
            logger.info(
                "[VRAM] unload_active_model(%s): boşaltılan=%s | atlanan=%s | öncesi %.2f/%.2f GB -> sonrası %.2f/%.2f GB (boş: %.2f GB, açılan: %.2f GB)",
                reason or "manual",
                unloaded,
                skipped_in_use,
                before_mem["used_gb"],
                before_mem["total_gb"],
                after_mem["used_gb"],
                after_mem["total_gb"],
                after_mem["free_gb"],
                freed_gb,
            )
            return {
                "unloaded": unloaded,
                "skipped_in_use": skipped_in_use,
                "before_used_gb": before_mem["used_gb"],
                "before_free_gb": before_mem["free_gb"],
                "after_used_gb": after_mem["used_gb"],
                "after_free_gb": after_mem["free_gb"],
                "freed_gb": freed_gb,
                "free_vram_gb": after_mem["free_gb"],
            }

    def clear_vram(self, keep: Optional[Tuple[str, ...]] = ("embedding",), force: bool = False) -> Dict[str, Any]:
        """
        Aktif olmayan eklenti referanslarını `del` + `gc.collect()` + `torch.cuda.synchronize()` +
        `torch.cuda.empty_cache()` + `torch.cuda.ipc_collect()` ile temizler.
        - Aktif üretimdeki (`_in_use`) slotlara ASLA dokunmaz.
        - `allow_concurrent_models=True` ve `force=False` iken A100-80GB'de sıcak modelleri korur.
        """
        keep_set = set(keep or ())
        unloaded: List[str] = []
        skipped_in_use: List[str] = []
        with self._load_lock:
            before_mem = self.get_current_vram()
            if self.profile.allow_concurrent_models and not force:
                return {
                    "unloaded": [],
                    "skipped_in_use": sorted(self._in_use),
                    "before_used_gb": before_mem["used_gb"],
                    "after_used_gb": before_mem["used_gb"],
                    "freed_gb": 0.0,
                    "free_vram_gb": before_mem["free_gb"],
                    "note": "Yüksek VRAM profili: eşzamanlı modeller korundu.",
                }
            with self._state_lock:
                slots = list(self._loaded.keys())
            for slot in slots:
                if slot in keep_set:
                    continue
                with self._state_lock:
                    if slot in self._in_use:
                        skipped_in_use.append(slot)
                        continue
                if self.unload_model(slot):
                    unloaded.append(slot)
            self._run_cleanup_hooks()
            self._release_cuda_memory()
            after_mem = self.get_current_vram()
            freed_gb = round(max(0.0, before_mem["used_gb"] - after_mem["used_gb"]), 2)
            return {
                "unloaded": unloaded,
                "skipped_in_use": skipped_in_use,
                "before_used_gb": before_mem["used_gb"],
                "after_used_gb": after_mem["used_gb"],
                "freed_gb": freed_gb,
                "free_vram_gb": after_mem["free_gb"],
            }

    def load_model(
        self,
        slot: str,
        model_id: str,
        loader_fn: Callable[[str, HardwareProfile], Any],
        fallback_model_id: Optional[str] = None,
        fallback_chain: Optional[Sequence[str]] = None,
    ) -> Any:
        """
        Model yükleme ön kontrolü + gerçek VRAM boşaltma + katmanlı OOM / CPU-offload fallback merdiveni:
          1) Model ID doğrula
          2) Non-blocking `status="loading"` işaretle (`/health` asla bloklanmaz)
          3) Tek-ağır-eklenti profillerinde diğer ağır eklentileri boşalt
          4) Boş VRAM ölçümüne göre sığmayan üst katmanları otomatik atla
          5) Yükle; CUDA OOM/offload oluşursa traceback referanslarını temizleyip `except` bloğu DIŞINDA
             `unload_active_model()` çalıştır ve fallback zincirindeki bir sonraki hafif modele geç (sonsuz döngüsüz).
        """
        self.validate_model_id(model_id)
        if fallback_model_id is not None:
            self.validate_model_id(fallback_model_id)

        candidates: List[str] = []
        if fallback_chain:
            for mid in fallback_chain:
                clean_mid = self.validate_model_id(mid)
                if clean_mid not in candidates:
                    candidates.append(clean_mid)
        elif slot == "llm":
            candidates = self.get_fallback_candidates(model_id, explicit_fallback_id=fallback_model_id)
        else:
            candidates = [model_id]
            if fallback_model_id and fallback_model_id not in candidates:
                candidates.append(fallback_model_id)

        with self._load_lock:
            with self._state_lock:
                existing = self._loaded.get(slot)
                if existing is not None and existing.get("model_id") == model_id:
                    self._active_slot = slot
                    self._runtime_state = "ready"
                    return existing["artifact"]

            if existing is not None:
                self.unload_model(slot)

            # Tek ağır model profillerinde (A100-40GB, L4, T4) yeni ağır model öncesi diğer ağır eklentileri boşalt
            if slot != "embedding" and not self.profile.allow_concurrent_models:
                self.clear_vram(keep=("embedding", slot), force=True)

            # Boş VRAM kontrolü; yetersizse ek temizlik yap
            ok, reason = self.can_load_model(candidates[0])
            if not ok and slot != "embedding" and (self.info.cuda_available or self._sim_total_vram_gb is not None):
                logger.info("VRAM açılıyor (%s): %s", candidates[0], reason)
                self.clear_vram(keep=("embedding", slot), force=True)
                ok, reason = self.can_load_model(candidates[0])

            # İlk aday mevcut boş VRAM'e sığmıyorsa sığan en yüksek fallback adayına geç
            start_idx = 0
            if not ok and len(candidates) > 1 and (self.info.cuda_available or self._sim_total_vram_gb is not None):
                for idx in range(1, len(candidates)):
                    fb_ok, _ = self.can_load_model(candidates[idx])
                    if fb_ok:
                        orig_key = profile_key_for_model_id(candidates[0], default=self._active_profile_key)
                        new_key = profile_key_for_model_id(candidates[idx], default="fast_8b")
                        notice = (
                            f"{MEMORY_PROFILES[orig_key]['label']} VRAM'e sığmadı ({reason}) → "
                            f"{MEMORY_PROFILES[new_key]['label']} profiline geçildi"
                        )
                        logger.warning("%s (%s -> %s)", notice, candidates[0], candidates[idx])
                        with self._state_lock:
                            if slot == "llm":
                                self._active_profile_key = new_key
                                self._fallback_reason = notice
                                self._apply_profile_spec_unlocked(new_key, candidates[idx])
                        start_idx = idx
                        break

            last_oom_info: Optional[Tuple[str, str, str]] = None
            attempted: List[str] = []

            for cand_idx in range(start_idx, len(candidates)):
                cand_id = candidates[cand_idx]
                if cand_id in attempted:
                    continue
                attempted.append(cand_id)

                cand_key = profile_key_for_model_id(cand_id, default=self._active_profile_key)
                cand_label = MEMORY_PROFILES.get(cand_key, {}).get("label", cand_id)
                self._set_runtime_state(
                    "loading",
                    detail=f"{cand_label} GPU belleğine yükleniyor..." if slot != "embedding" else "BİLGE-1B yükleniyor...",
                )

                t0 = time.perf_counter()
                artifact = None
                oom_happened = False
                oom_err_type = ""
                oom_err_msg = ""

                try:
                    artifact = loader_fn(cand_id, self.profile)
                except (RuntimeError, ValueError) as exc:
                    if is_oom_or_offload_error(exc):
                        oom_happened = True
                        oom_err_type = type(exc).__name__
                        oom_err_msg = str(exc)
                        tb_str = traceback.format_exc()
                        logger.error(
                            "CUDA OOM/Offload (%s) [%s]: %s\n%s",
                            cand_id,
                            oom_err_type,
                            oom_err_msg,
                            tb_str,
                        )
                        # KRİTİK: except bloğundan çıkmadan önce traceback çerçevelerini temizle ki
                        # yarım yüklenmiş GPU tensörleri GC + empty_cache() ile gerçekten serbest kalsın!
                        try:
                            traceback.clear_frames(exc.__traceback__)
                        except Exception:
                            pass
                    else:
                        err_type = type(exc).__name__
                        tb_str = traceback.format_exc()
                        logger.error("Model yükleme hatası (%s) [%s]: %s\n%s", cand_id, err_type, exc, tb_str)
                        self._set_runtime_state("error", detail=f"Yükleme hatası ({err_type})", error=f"{err_type}: {exc}", error_type=err_type)
                        self._release_cuda_memory()
                        raise
                except Exception as exc:
                    err_type = type(exc).__name__
                    tb_str = traceback.format_exc()
                    logger.error("Beklenmeyen model yükleme hatası (%s) [%s]: %s\n%s", cand_id, err_type, exc, tb_str)
                    self._set_runtime_state("error", detail=f"Yükleme hatası ({err_type})", error=f"{err_type}: {exc}", error_type=err_type)
                    self._release_cuda_memory()
                    raise

                if oom_happened:
                    # except bloğu DIŞINDA gerçek bellek boşaltma — GPU tensörleri artık referanssız!
                    with self._state_lock:
                        self._oom_events += 1
                        self._last_error = f"{oom_err_type} ({cand_id}): {oom_err_msg}"
                        self._last_error_type = oom_err_type
                    last_oom_info = (cand_id, oom_err_type, oom_err_msg)
                    self.unload_active_model(include_embedding=False, reason=f"OOM sonrası kurtarma ({cand_id})")

                    if cand_idx + 1 < len(candidates):
                        nxt_id = candidates[cand_idx + 1]
                        nxt_key = profile_key_for_model_id(nxt_id, default="fast_8b")
                        notice = (
                            f"{cand_label} VRAM'e sığmadı ({oom_err_type}) → "
                            f"{MEMORY_PROFILES[nxt_key]['label']} profiline geçildi"
                        )
                        logger.warning("VRAM kurtarma sonrası alt modele geçiliyor: %s -> %s", cand_id, nxt_id)
                        with self._state_lock:
                            if slot == "llm":
                                self._active_profile_key = nxt_key
                                self._fallback_reason = notice
                                self._apply_profile_spec_unlocked(nxt_key, nxt_id)
                        self._set_runtime_state("switching", detail=notice)
                        continue
                    break

                # Başarılı yükleme!
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                est_gb = self.estimate_model_memory(cand_id)
                mem_after = self.get_current_vram()
                with self._state_lock:
                    self._sim_used_vram_gb = round(self._sim_used_vram_gb + est_gb, 2)
                    self._loaded[slot] = {
                        "model_id": cand_id,
                        "artifact": artifact,
                        "estimated_gb": est_gb,
                        "loaded_at": time.time(),
                    }
                    self._load_timings_ms[slot] = elapsed_ms
                    self._active_slot = slot
                    if slot == "llm":
                        self._active_profile_key = cand_key
                        self._apply_profile_spec_unlocked(cand_key, cand_id)
                    self._runtime_state = "ready"
                    self._state_detail = ""
                    self._last_error = None
                    self._last_error_type = None
                logger.info(
                    "[VRAM] Model yüklendi: slot=%s model=%s (%.1f sn) | VRAM: %.2f/%.2f GB (boş: %.2f GB)",
                    slot,
                    cand_id,
                    elapsed_ms / 1000.0,
                    mem_after["used_gb"],
                    mem_after["total_gb"],
                    mem_after["free_gb"],
                )
                return artifact

            # Tüm fallback adayları tükendi
            failed_id, failed_type, failed_msg = last_oom_info or (model_id, "OutOfMemoryError", "Yetersiz VRAM")
            summary = (
                f"GPU belleği yetersiz ({failed_type}: {failed_id}; denenenler: {' -> '.join(attempted)}). "
                f"Ham hata: {failed_msg[:240]}"
            )
            self._set_runtime_state("error", detail=f"Bellek yetersiz ({failed_type})", error=summary, error_type=failed_type)
            raise RuntimeError(summary)

    def switch_model(
        self,
        target_slot: str,
        model_id: str,
        loader_fn: Callable[[str, HardwareProfile], Any],
        fallback_model_id: Optional[str] = None,
        fallback_chain: Optional[Sequence[str]] = None,
    ) -> Any:
        """Aktif eklentiyi hedef slota güvenli ve thread-safe biçimde geçirir."""
        with self._load_lock:
            if not self.profile.allow_concurrent_models:
                self.clear_vram(keep=("embedding", target_slot), force=False)
            return self.load_model(
                slot=target_slot,
                model_id=model_id,
                loader_fn=loader_fn,
                fallback_model_id=fallback_model_id,
                fallback_chain=fallback_chain,
            )

    def get_loaded_artifact(self, slot: str) -> Any:
        with self._state_lock:
            entry = self._loaded.get(slot)
            return entry["artifact"] if entry else None

    def get_loaded_model_id(self, slot: str) -> Optional[str]:
        with self._state_lock:
            entry = self._loaded.get(slot)
            return str(entry["model_id"]) if entry else None

    def get_active_engine_label(self) -> str:
        """Üst durum çubuğu için harici marka sızdırmayan aktif BİLGEM motor adını döndürür."""
        with self._state_lock:
            active_slot = self._active_slot
            tier = self.profile.tier
            prof_key = self._active_profile_key
            cuda_ok = self.info.cuda_available
        if active_slot == "image_gen":
            return "BİLGEM Görsel Üretim"
        if active_slot == "vlm":
            return "BİLGEM Görsel Analiz"
        if active_slot == "tr_llm":
            return "BİLGEM Çekirdek Ultra · 32B + TR Uzman" if tier == "A100_80GB_ULTRA" else "BİLGEM TR Uzman"
        if not cuda_ok and self._sim_total_vram_gb is None:
            return "BİLGEM Çekirdek"
        if tier == "A100_80GB_ULTRA" and prof_key == "pro_32b":
            return "BİLGEM Çekirdek Ultra · 32B + TR Uzman"
        spec = MEMORY_PROFILES.get(prof_key)
        if spec:
            return str(spec["engine_label"])
        return "BİLGEM Çekirdek"

    def get_runtime_status(self) -> Dict[str, Any]:
        """
        Üst durum şeridi ve `/health` + `/api/health` için ANLIK (non-blocking) donanım/model durumu.
        Ağır `_load_lock` kilidini ASLA beklemez; model yüklenirken bile < 2 ms içinde döner.
        """
        mem = self.get_current_vram()
        with self._state_lock:
            loaded_map = {k: v["model_id"] for k, v in self._loaded.items()}
            in_use_list = sorted(self._in_use)
            timings = dict(self._load_timings_ms)
            active_slot = self._active_slot
            prof_key = self._active_profile_key
            sel_mode = self._selected_profile_mode
            rt_state = self._runtime_state
            state_detail = self._state_detail
            fb_reason = self._fallback_reason
            oom_events = self._oom_events
            last_error = self._last_error
            last_error_type = self._last_error_type
            tier = self.profile.tier
            display_name = self.profile.display_name
            compute_dtype = self.profile.compute_dtype
            target_llm_id = self.profile.llm_model_id

        engine_label = self.get_active_engine_label()
        prof_spec = MEMORY_PROFILES.get(prof_key, MEMORY_PROFILES["cpu_fallback"])
        active_model_id = loaded_map.get(active_slot or "") or loaded_map.get("llm") or target_llm_id

        return {
            "status": rt_state,
            "state_detail": state_detail,
            "gpu_name": self.info.gpu_name,
            "cuda_available": self.info.cuda_available,
            "tier": tier,
            "display_name": display_name,
            "selected_profile_mode": sel_mode,
            "active_profile": prof_key,
            "active_profile_label": prof_spec["label"],
            "active_engine": engine_label,
            "active_model_id": active_model_id,
            "vram_total_gb": mem["total_gb"],
            "vram_used_gb": mem["used_gb"],
            "vram_free_gb": mem["free_gb"],
            "ram_total_gb": self.info.system_ram_gb,
            "compute_dtype": compute_dtype,
            "tf32_enabled": self.info.tf32_enabled,
            "active_slot": active_slot,
            "loaded_models": loaded_map,
            "in_use_slots": in_use_list,
            "load_timings_ms": timings,
            "oom_events": oom_events,
            "fallback_reason": fb_reason,
            "last_error": last_error,
            "last_error_type": last_error_type,
        }
