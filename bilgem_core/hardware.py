"""
Donanım Tespiti, Deterministik VRAM Ölçümü (`mem_get_info` + `allocated` + `reserved`) ve
Kilitlenmeyen (Non-Blocking) Model Yaşam Döngüsü Yöneticisi (`HardwareManager`, `ModelManager`).

Tasarım ilkeleri:
  - Tüm bellek kararları gerçek `torch.cuda.mem_get_info()`, `memory_allocated()` ve
    `memory_reserved()` ölçümlerine dayanır; hayalet/zombi GPU kullanımı ayrıca raporlanır.
  - Çift kilit mimarisi: `_load_lock` (RLock) yalnızca yükleme/boşaltma işlemlerini serileştirir;
    `_state_lock` (RLock) yalnızca mikrosaniyelik durum okumaları için tutulur ve içinde ASLA
    CUDA sürücü çağrısı yapılmaz (sıfır deadlock, bloklanmayan `/health` ve `/api/health`).
  - `unload_active_model()` tüm `accelerate` hook döngülerini (`remove_hook_from_submodules`),
    diffusers bileşenlerini, CJK GPU tensör kancalarını ve model referanslarını temizleyip
    `gc.collect()` + `torch.cuda.synchronize()` + `empty_cache()` + `ipc_collect()` çalıştırır.
  - Katmanlı fallback merdiveni: `pro_32b` (32B 4-bit) -> `balanced_14b` (14B 4-bit) ->
    `fast_8b` (8B 4-bit) -> `ultra_light` (3B -> 1.5B 4-bit) -> `cpu_fallback`.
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
    """Colab/terminal çıktısında bilgem.* bellek ve hata loglarının görünür olmasını sağlar."""
    pkg_logger = logging.getLogger("bilgem")
    if not pkg_logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
        )
        pkg_logger.addHandler(handler)
        pkg_logger.setLevel(logging.INFO)


_ensure_console_logging()


# Repoda doğrulanmış açık kaynaklı Hugging Face model kimlikleri beyaz listesi
TRUSTED_MODEL_IDS = {
    "BILGEM-AI/Bilge-embedding-1B",
    "merterbak/Kivilcim-Bilge-9B-Instruct-TR-GGUF",
    "DenizDius/Bilge-9B-Talimat-GGUF",
    "aydndglr/aydn-Bilge-9B-Instruct-TR-GGUF",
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

# Doğrulanmış T4 sohbet LLM preset'leri (Preset A: Tam BİLGEM GGUF Q4_K_M | Preset B: Qwen3-8B 4-bit yedek)
T4_LLM_PRESETS: Dict[str, Dict[str, Any]] = {
    "bilge_9b_q4": {
        "key": "bilge_9b_q4",
        "backend": "llama_cpp",
        "model_id": "merterbak/Kivilcim-Bilge-9B-Instruct-TR-GGUF",
        "gguf_filename": "Kivilcim-Bilge-9B-Instruct-TR-Q4_K_M.gguf",
        "license": "bilge-community-1.0",
        "estimated_vram_gb": 5.8,
        "repetition_penalty": 1.0,
        "temperature": 0.6,
        "top_p": 0.9,
        "default_n_ctx": 4096,
        "engine_label": "BİLGEM Çekirdek T4 · Bilge-9B (Q4)",
    },
    "qwen3_8b_4bit": {
        "key": "qwen3_8b_4bit",
        "backend": "transformers",
        "model_id": "unsloth/Qwen3-8B-bnb-4bit",
        "gguf_filename": None,
        "license": "apache-2.0",
        "estimated_vram_gb": 5.8,
        "repetition_penalty": 1.07,
        "temperature": 0.55,
        "top_p": 0.9,
        "default_n_ctx": 4096,
        "engine_label": "BİLGEM Çekirdek Hızlı · 8B (4-bit)",
    },
}

GGUF_FILENAMES: Dict[str, str] = {
    "merterbak/Kivilcim-Bilge-9B-Instruct-TR-GGUF": "Kivilcim-Bilge-9B-Instruct-TR-Q4_K_M.gguf",
    "DenizDius/Bilge-9B-Talimat-GGUF": "Bilge-9B-Talimat-Q4_K_M.gguf",
    "aydndglr/aydn-Bilge-9B-Instruct-TR-GGUF": "aydn-Bilge-9B-Instruct-TR-Q4_K_M.gguf",
}


def resolve_t4_llm_preset(preset_name: Optional[str] = None) -> Dict[str, Any]:
    """`T4_LLM_PRESET` ortam değişkenine veya argümana göre doğrulanmış T4 preset sözlüğünü döndürür."""
    raw = (preset_name or os.getenv("T4_LLM_PRESET") or "bilge_9b_q4").strip().lower()
    return T4_LLM_PRESETS.get(raw, T4_LLM_PRESETS["bilge_9b_q4"])


# Model bazlı gerçekçi GPU ağırlık ayak izi tahmini (GB — KV cache / aktivasyon hariç)
MODEL_MEMORY_ESTIMATES_GB: Dict[str, float] = {
    "BILGEM-AI/Bilge-embedding-1B": 2.3,
    "merterbak/Kivilcim-Bilge-9B-Instruct-TR-GGUF": 5.8,
    "DenizDius/Bilge-9B-Talimat-GGUF": 5.8,
    "aydndglr/aydn-Bilge-9B-Instruct-TR-GGUF": 5.8,
    "unsloth/Qwen3-32B-bnb-4bit": 20.5,
    "unsloth/Qwen3-32B-unsloth-bnb-4bit": 22.5,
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

# Katmanlı bellek profilleri ve tek yönlü düşüş merdiveni (sonsuz döngü imkânsız)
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
        "post_load_min_free_gb": 1.5,
        "safety_margin_gb": 2.0,
        "max_context_tokens": 4096,
        "max_new_tokens_cap": 2048,
    },
    "pro_32b": {
        "key": "pro_32b",
        "label": "Pro (32B · 4-bit)",
        "short_label": "Pro · 32B",
        "engine_label": "BİLGEM Çekirdek Pro · 32B (4-bit)",
        "vram_hint": "~19–25 GB VRAM (A100 40/80 GB)",
        "model_id": "unsloth/Qwen3-32B-bnb-4bit",
        "estimated_vram_gb": 20.5,
        "min_free_vram_gb": 27.0,
        "post_load_min_free_gb": 5.0,
        "safety_margin_gb": 6.5,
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
        "min_free_vram_gb": 12.8,
        "post_load_min_free_gb": 2.5,
        "safety_margin_gb": 3.0,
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
        "min_free_vram_gb": 7.5,
        "post_load_min_free_gb": 1.5,
        "safety_margin_gb": 1.7,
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
        "post_load_min_free_gb": 0.6,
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
        "post_load_min_free_gb": 0.0,
        "safety_margin_gb": 0.5,
        "max_context_tokens": 2048,
        "max_new_tokens_cap": 512,
    },
}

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
    "merterbak/Kivilcim-Bilge-9B-Instruct-TR-GGUF": "fast_8b",
    "DenizDius/Bilge-9B-Talimat-GGUF": "fast_8b",
    "aydndglr/aydn-Bilge-9B-Instruct-TR-GGUF": "fast_8b",
    "Trendyol/Trendyol-LLM-8B-T1": "fast_8b",
    "Qwen/Qwen2.5-7B-Instruct": "fast_8b",
    "ytu-ce-cosmos/Turkish-Llama-8b-DPO-v0.1": "fast_8b",
    "Qwen/Qwen2.5-3B-Instruct": "ultra_light",
    "Qwen/Qwen2.5-1.5B-Instruct": "ultra_light",
}


def is_oom_or_offload_error(exc: BaseException) -> bool:
    """PyTorch CUDA OOM, bellek yetersizliği veya 4-bit CPU/disk offload hatasını kesin tanır."""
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
            "post-load headroom",
            "yetersiz boş vram",
        )
    )


def profile_key_for_model_id(model_id: Optional[str], default: str = "fast_8b") -> str:
    if not model_id:
        return default
    return MODEL_ID_TO_PROFILE_KEY.get(model_id.strip(), default)


def get_public_profile_catalog() -> List[Dict[str, Any]]:
    """Mevcut API sözleşmesi için temiz bellek profil listesi döndürür."""
    return [
        {
            "id": MEMORY_PROFILES[key]["key"],
            "label": MEMORY_PROFILES[key]["label"],
            "short_label": MEMORY_PROFILES[key]["short_label"],
            "vram_hint": MEMORY_PROFILES[key]["vram_hint"],
            "min_free_vram_gb": MEMORY_PROFILES[key]["min_free_vram_gb"],
            "estimated_vram_gb": MEMORY_PROFILES[key]["estimated_vram_gb"],
        }
        for key in SELECTABLE_MEMORY_PROFILES
    ]


def format_vram_snapshot(mem: Dict[str, float]) -> str:
    """Loglar için tek satırlık `used/total (free | alloc | res | ext)` özeti üretir."""
    return (
        f"used={mem.get('used_gb', 0.0):.2f}/{mem.get('total_gb', 0.0):.2f} GB "
        f"(free={mem.get('free_gb', 0.0):.2f} GB, alloc={mem.get('allocated_gb', 0.0):.2f} GB, "
        f"res={mem.get('reserved_gb', 0.0):.2f} GB, ext={mem.get('external_used_gb', 0.0):.2f} GB)"
    )


class HardwareManager:
    """Gerçek CUDA bellek ayrımı (`mem_get_info`, `allocated`, `reserved`) ve donanım tespiti."""

    def __init__(self, override_info: Optional[HardwareInfo] = None) -> None:
        self._override_info = override_info

    def get_gpu_memory(self) -> Dict[str, float]:
        """
        Gerçek GPU VRAM ölçümünü döndürür:
          - `total_gb`, `free_gb`, `used_gb`: sürücü seviyesi `torch.cuda.mem_get_info(0)`
          - `allocated_gb`: canlı PyTorch tensörleri (`torch.cuda.memory_allocated(0)`)
          - `reserved_gb`: PyTorch caching allocator havuzu (`torch.cuda.memory_reserved(0)`)
          - `external_used_gb`: CUDA bağlamı + harici/zombi süreçlerin tuttuğu bellek tahmini
        """
        if self._override_info is not None:
            used = round(float(self._override_info.used_vram_gb), 2)
            return {
                "total_gb": round(float(self._override_info.total_vram_gb), 2),
                "free_gb": round(float(self._override_info.free_vram_gb), 2),
                "used_gb": used,
                "allocated_gb": used,
                "reserved_gb": used,
                "external_used_gb": 0.0,
            }
        if not torch.cuda.is_available():
            return {
                "total_gb": 0.0,
                "free_gb": 0.0,
                "used_gb": 0.0,
                "allocated_gb": 0.0,
                "reserved_gb": 0.0,
                "external_used_gb": 0.0,
            }

        gib = float(1024 ** 3)
        alloc_gb = 0.0
        res_gb = 0.0
        try:
            alloc_gb = round(torch.cuda.memory_allocated(0) / gib, 2)
            res_gb = round(torch.cuda.memory_reserved(0) / gib, 2)
        except Exception:
            pass

        try:
            free_b, total_b = torch.cuda.mem_get_info(0)
            total_gb = round(total_b / gib, 2)
            free_gb = round(free_b / gib, 2)
            used_gb = round((total_b - free_b) / gib, 2)
            ext_gb = round(max(0.0, used_gb - res_gb), 2)
            return {
                "total_gb": total_gb,
                "free_gb": free_gb,
                "used_gb": used_gb,
                "allocated_gb": alloc_gb,
                "reserved_gb": res_gb,
                "external_used_gb": ext_gb,
            }
        except Exception as exc:
            logger.warning("torch.cuda.mem_get_info okunamadı: %s", exc)
            props = torch.cuda.get_device_properties(0)
            total_gb = round(props.total_memory / gib, 2)
            used_gb = max(alloc_gb, res_gb)
            return {
                "total_gb": total_gb,
                "free_gb": round(max(0.0, total_gb - used_gb), 2),
                "used_gb": used_gb,
                "allocated_gb": alloc_gb,
                "reserved_gb": res_gb,
                "external_used_gb": 0.0,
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
        Gerçek donanım kapasitesine göre güvenli çalışma profili seçer:
          - >= 60 GB (A100-80GB/H100): A100_80GB_ULTRA (eşzamanlı uzmanlar)
          - >= 35 GB (A100-40GB)     : A100_40GB (4-bit NF4 32B, Embedding CPU, tekil ağır model, >=6.5 GB pay)
          - >= 19.5 GB (L4-24GB)     : L4_PRO (4-bit NF4 14B, Embedding CPU, tekil ağır model)
          - >= 10.0 GB (T4-15GB)     : T4_ECO (4-bit NF4 8B, Embedding CPU, tekil ağır model)
          - >= 3.5 GB (<10 GB GPU)   : T4_ECO + ultra_light (4-bit NF4 3B, Embedding CPU)
          - < 3.5 GB veya CPU        : CPU_FALLBACK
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
                vlm_model_id=None,
                vlm_supported=False,
                image_gen_model_id=None,
                image_gen_supported=False,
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
                vlm_supported=True,
                image_gen_model_id="stabilityai/stable-diffusion-xl-base-1.0",
                image_gen_supported=True,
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
                safety_margin_gb=6.5,
                memory_profile_key="pro_32b",
                vram_ceiling_ratio=0.88,
            )

        if hw.total_vram_gb >= 35.0:
            return HardwareProfile(
                tier="A100_40GB",
                display_name=f"A100-40GB Pro ({hw.total_vram_gb:.1f} GB · {hw.gpu_name})",
                embedding_device="cpu",
                llm_model_id="unsloth/Qwen3-32B-bnb-4bit",
                llm_load_in_4bit=True,
                tr_specialist_model_id=None,
                vlm_model_id="Qwen/Qwen2-VL-7B-Instruct",
                vlm_supported=True,
                image_gen_model_id="stabilityai/stable-diffusion-xl-base-1.0",
                image_gen_supported=True,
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
                safety_margin_gb=6.5,
                memory_profile_key="pro_32b",
                vram_ceiling_ratio=0.82,
            )

        if hw.total_vram_gb >= 19.5:
            return HardwareProfile(
                tier="L4_PRO",
                display_name=f"L4 Pro ({hw.total_vram_gb:.1f} GB · {hw.gpu_name})",
                embedding_device="cpu",
                llm_model_id="unsloth/Qwen3-14B-bnb-4bit",
                llm_load_in_4bit=True,
                tr_specialist_model_id=None,
                vlm_model_id="Qwen/Qwen2-VL-7B-Instruct",
                vlm_supported=True,
                image_gen_model_id="stabilityai/sdxl-turbo",
                image_gen_supported=True,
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
                safety_margin_gb=3.0,
                memory_profile_key="balanced_14b",
                vram_ceiling_ratio=0.85,
            )

        if hw.total_vram_gb >= 10.0:
            preset = resolve_t4_llm_preset()
            try:
                t4_ctx = max(4096, min(8192, int(os.getenv("BILGEM_T4_N_CTX") or preset["default_n_ctx"])))
            except ValueError:
                t4_ctx = int(preset["default_n_ctx"])
            # T4'te LLM (~5.8 GB) + Bilge-1B FP16 (~2.3 GB) = ~8.1 GB; >= 5.0 GB boş pay kalıyorsa GPU FP16 kullan
            emb_dev = "cuda" if hw.free_vram_gb >= 13.1 else "cpu"
            return HardwareProfile(
                tier="T4_ECO",
                display_name=f"T4 BİLGEM ({hw.total_vram_gb:.1f} GB · {hw.gpu_name})",
                embedding_device=emb_dev,
                llm_model_id=preset["model_id"],
                llm_load_in_4bit=True,
                llm_backend=preset["backend"],
                llm_gguf_filename=preset["gguf_filename"],
                t4_llm_preset=preset["key"],
                tr_specialist_model_id=None,
                vlm_model_id=None,
                vlm_supported=False,
                image_gen_model_id=None,
                image_gen_supported=False,
                compute_dtype="float16",
                use_sdpa=True,
                max_context_tokens=t4_ctx,
                max_new_tokens_cap=1536,
                embed_batch_size=32,
                vlm_max_resolution=(512, 512),
                vlm_max_new_tokens=256,
                image_gen_resolution=(512, 512),
                image_gen_steps=4,
                image_gen_guidance=0.0,
                allow_concurrent_models=False,
                warm_preload_experts=False,
                safety_margin_gb=1.7,
                memory_profile_key="fast_8b",
                vram_ceiling_ratio=0.85,
            )

        return HardwareProfile(
            tier="T4_ECO",
            display_name=f"Ultra Hafif GPU ({hw.total_vram_gb:.1f} GB · {hw.gpu_name})",
            embedding_device="cpu",
            llm_model_id="Qwen/Qwen2.5-3B-Instruct",
            llm_load_in_4bit=True,
            tr_specialist_model_id=None,
            vlm_model_id=None,
            vlm_supported=False,
            image_gen_model_id=None,
            image_gen_supported=False,
            compute_dtype=dtype_str,
            use_sdpa=True,
            max_context_tokens=2048,
            max_new_tokens_cap=768,
            embed_batch_size=16,
            vlm_max_resolution=(512, 512),
            vlm_max_new_tokens=192,
            image_gen_resolution=(512, 512),
            image_gen_steps=4,
            image_gen_guidance=0.0,
            allow_concurrent_models=False,
            warm_preload_experts=False,
            safety_margin_gb=0.7,
            memory_profile_key="ultra_light",
            vram_ceiling_ratio=0.82,
        )


class ModelManager:
    """
    Deterministik, sıfır-deadlock, non-blocking sağlık durumlu ve otomatik OOM kurtarmalı
    GPU bellek & model yaşam döngüsü yöneticisi.
    """

    def __init__(
        self,
        hardware_manager: Optional[HardwareManager] = None,
        simulated_vram_gb: Optional[float] = None,
    ) -> None:
        self.hw = hardware_manager or HardwareManager()
        self.info: HardwareInfo = self.hw.detect_hardware()
        self.profile: HardwareProfile = self.hw.get_hardware_profile(self.info)

        # Çift kilit mimarisi (her ikisi de RLock — sıfır deadlock; _state_lock içinde CUDA çağrısı yapılmaz)
        self._load_lock = threading.RLock()
        self._lock = self._load_lock
        self._state_lock = threading.RLock()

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

        self._sim_total_vram_gb = simulated_vram_gb
        self._sim_used_vram_gb = 0.0

        # Açılışta harici/zombi GPU bellek işgali varsa anında tespit et ve uyar
        if self.info.cuda_available and simulated_vram_gb is None:
            init_mem = self.get_current_vram()
            if init_mem["external_used_gb"] >= 1.5:
                logger.warning(
                    "[VRAM] Başlangıçta başka süreç veya önceki oturum %.2f GB GPU belleği tutuyor (%s).",
                    init_mem["external_used_gb"],
                    format_vram_snapshot(init_mem),
                )

    def register_cleanup_hook(self, fn: Callable[[], None]) -> None:
        """Model boşaltılırken (örn. CJK GPU tensör önbelleği) çağrılacak kancayı kaydeder."""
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
        """Modelin aktif donanım profiline göre tahmini GPU VRAM ağırlık ihtiyacını (GB) döndürür."""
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
        """Anlık `used / free / total / allocated / reserved / external_used` (GB) ölçümünü kilitsiz okur."""
        if self._sim_total_vram_gb is not None:
            with self._state_lock:
                used = round(float(self._sim_used_vram_gb), 2)
                total = round(float(self._sim_total_vram_gb), 2)
            return {
                "total_gb": total,
                "used_gb": used,
                "free_gb": round(max(0.0, total - used), 2),
                "allocated_gb": used,
                "reserved_gb": used,
                "external_used_gb": 0.0,
            }
        if not self.info.cuda_available:
            return {
                "total_gb": 0.0,
                "free_gb": 0.0,
                "used_gb": 0.0,
                "allocated_gb": 0.0,
                "reserved_gb": 0.0,
                "external_used_gb": 0.0,
            }
        return self.hw.get_gpu_memory()

    def _current_free_vram_gb(self) -> float:
        return self.get_current_vram()["free_gb"]

    def compute_vram_max_memory(self, ratio: Optional[float] = None) -> Optional[Dict[Any, str]]:
        """
        GPU toplam VRAM'inin %80–85'i kadar hedef VRAM bütçesini raporlar.
        Not: 4-bit LLM yüklemesinde katmanların yavaş CPU/disk offload'a bölünmesini önlemek için
        `device_map={"": 0}` kullanılır; gerçek bellek sınırı yükleme öncesi `can_load_model()` ve
        yükleme sonrası `post_load_min_free_gb` KV-cache boşluk kontrolüyle uygulanır.
        """
        if not self.info.cuda_available and self._sim_total_vram_gb is None:
            return None
        mem = self.get_current_vram()
        total_gb = mem["total_gb"] or self.info.total_vram_gb
        if total_gb <= 0:
            return None
        cap_ratio = float(ratio if ratio is not None else getattr(self.profile, "vram_ceiling_ratio", 0.85))
        cap_ratio = max(0.60, min(0.90, cap_ratio))
        reserve_gb = max(float(self.profile.safety_margin_gb), total_gb * (1.0 - cap_ratio))
        gpu_cap = max(2, int(total_gb - reserve_gb))
        cpu_ram = int(max(8.0, (self.info.available_ram_gb or self.info.system_ram_gb or 16.0) * 0.75))
        return {0: f"{gpu_cap}GiB", "cpu": f"{cpu_ram}GiB"}

    def get_post_load_min_free_gb(self, model_id: str) -> float:
        """Model yüklendikten sonra KV cache ve aktivasyonlar için bırakılması gereken minimum boş VRAM (GB)."""
        key = profile_key_for_model_id(model_id, default=self._active_profile_key)
        return float(MEMORY_PROFILES.get(key, {}).get("post_load_min_free_gb", 1.5))

    def can_load_model(
        self,
        model_id: str,
        include_safety_margin: bool = True,
        free_vram_override_gb: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """Gerçek boş VRAM + güvenlik payıyla modelin güvenle sığıp sığmayacağını kontrol eder."""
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
        Gerçek boş VRAM'e (`torch.cuda.mem_get_info`) göre istenen profili doğrular;
        yeterli boş bellek yoksa fallback merdiveninde güvenli alt modele iner.
        """
        mode = (requested_mode or self._selected_profile_mode or "auto").strip().lower()
        if mode not in MEMORY_PROFILES:
            mode = "auto"

        if not self.info.cuda_available and self._sim_total_vram_gb is None:
            spec = MEMORY_PROFILES["cpu_fallback"]
            return "cpu_fallback", spec["model_id"], None

        free_gb = float(free_vram_override_gb) if free_vram_override_gb is not None else self._current_free_vram_gb()
        total_gb = self.get_current_vram()["total_gb"] or self.info.total_vram_gb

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

            if free_gb >= float(spec["min_free_vram_gb"]):
                chosen_id = (
                    self.profile.llm_model_id
                    if (cand_key == "fast_8b" and self.profile.tier == "T4_ECO" and self.profile.llm_model_id in TRUSTED_MODEL_IDS)
                    else spec["model_id"]
                )
                reason = (
                    f"{orig_label} VRAM'e sığmadı (boş {free_gb:.1f} GB) → {spec['label']} profiline geçildi"
                    if idx > start_idx
                    else None
                )
                return cand_key, chosen_id, reason

            if cand_key == "ultra_light" and free_gb >= 1.8:
                emerg_id = spec.get("emergency_model_id", "Qwen/Qwen2.5-1.5B-Instruct")
                reason = (
                    f"{orig_label} VRAM'e sığmadı (boş {free_gb:.1f} GB) → Ultra Hafif (1.5B · 4-bit) profiline geçildi"
                )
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
        """Birincil modelden aşağı doğru tek yönlü, tekrarsız fallback model zinciri üretir."""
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
            for mid in (spec.get("model_id"), spec.get("emergency_model_id")):
                if mid and mid not in chain:
                    chain.append(mid)
        return chain

    def _apply_profile_spec_unlocked(self, profile_key: str, model_id: Optional[str] = None) -> None:
        spec = MEMORY_PROFILES.get(profile_key)
        if not spec or profile_key == "auto":
            return
        if model_id:
            self.profile.llm_model_id = model_id
        elif spec.get("model_id"):
            self.profile.llm_model_id = spec["model_id"]
        if self.profile.llm_model_id in GGUF_FILENAMES:
            self.profile.llm_backend = "llama_cpp"
            self.profile.llm_gguf_filename = GGUF_FILENAMES[self.profile.llm_model_id]
        else:
            self.profile.llm_backend = "transformers"
            self.profile.llm_gguf_filename = None
        self.profile.llm_load_in_4bit = True
        self.profile.max_context_tokens = int(spec["max_context_tokens"])
        self.profile.max_new_tokens_cap = int(spec["max_new_tokens_cap"])
        self.profile.safety_margin_gb = float(spec["safety_margin_gb"])
        self.profile.memory_profile_key = profile_key
        if profile_key in ("pro_32b", "balanced_14b", "fast_8b", "ultra_light"):
            if self.profile.tier != "A100_80GB_ULTRA":
                self.profile.tr_specialist_model_id = None

    def step_down_profile(self, current_profile_key: Optional[str] = None, reason: str = "") -> Optional[Dict[str, Any]]:
        """Aktif profili fallback merdiveninde bir basamak aşağı indirir; en alttaysa None döner."""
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

    def set_memory_profile(self, profile_mode: str, unload_current: bool = True) -> Dict[str, Any]:
        """İstenen bellek profilini uygular; aktif ağır modeli `unload_active_model()` ile boşaltır."""
        clean_mode = (profile_mode or "auto").strip().lower()
        if clean_mode not in MEMORY_PROFILES:
            raise ValueError(
                f"Geçersiz bellek profili: '{profile_mode}'. Geçerli seçenekler: {list(SELECTABLE_MEMORY_PROFILES)}"
            )

        with self._load_lock:
            self._set_runtime_state(
                "switching",
                detail=f"Profil değiştiriliyor: {MEMORY_PROFILES[clean_mode]['label']}...",
            )
            unload_res: Dict[str, Any] = {"unloaded": [], "skipped_in_use": [], "freed_gb": 0.0}
            try:
                if unload_current:
                    unload_res = self.unload_active_model(
                        include_embedding=False, reason=f"Profil değişimi ({clean_mode})"
                    )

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
        """Python GC (2 geçiş) + CUDA synchronize + empty_cache + ipc_collect."""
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
        """
        Model, tokenizer ve diffusers pipeline'larının CUDA referanslarını ve `accelerate`
        `_hf_hook` döngüsel bağlarını eksiksiz koparır.
        """
        if artifact is None:
            return
        try:
            from accelerate.hooks import remove_hook_from_submodules as _rm_hooks
        except Exception:
            _rm_hooks = None

        items = list(artifact) if isinstance(artifact, (tuple, list)) else [artifact]
        for obj in items:
            if obj is None:
                continue
            try:
                # llama-cpp-python Llama nesnesi için CUDA bağlamını derhal kapat
                if hasattr(obj, "close") and callable(obj.close) and not isinstance(obj, torch.nn.Module):
                    obj.close()
            except Exception:
                pass
            try:
                if _rm_hooks is not None and isinstance(obj, torch.nn.Module):
                    _rm_hooks(obj, recurse=True)
            except Exception:
                pass
            try:
                # Diffusers pipeline bileşenlerini CPU'ya indirip referansları kır
                if hasattr(obj, "components") and isinstance(getattr(obj, "components", None), dict):
                    try:
                        obj.to("cpu")
                    except Exception:
                        pass
                    for comp_name in list(obj.components.keys()):
                        try:
                            setattr(obj, comp_name, None)
                        except Exception:
                            pass
                elif (
                    isinstance(obj, torch.nn.Module)
                    and not getattr(obj, "is_loaded_in_4bit", False)
                    and not getattr(obj, "is_loaded_in_8bit", False)
                ):
                    try:
                        obj.to("cpu")
                    except Exception:
                        pass
            except Exception:
                pass
        items.clear()
        del items
        del artifact

    def unload_model(self, slot: str) -> bool:
        """
        Belirli bir slotu deadlock riski olmadan (CUDA ölçümü `_state_lock` dışında)
        derin temizlikle GPU belleğinden kaldırır ve öncesi/sonrası VRAM loglar.
        """
        with self._load_lock:
            before_mem = self.get_current_vram()
            with self._state_lock:
                if slot not in self._loaded:
                    return False
                if slot in self._in_use:
                    logger.warning("'%s' slotu aktif üretimde olduğu için boşaltılamadı.", slot)
                    return False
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
                "[VRAM] unload_model('%s' / %s): öncesi [%s] -> sonrası [%s] | açılan: %.2f GB",
                slot,
                model_id,
                format_vram_snapshot(before_mem),
                format_vram_snapshot(after_mem),
                freed,
            )
            return True

    def unload_active_model(
        self,
        include_embedding: bool = False,
        reason: str = "",
    ) -> Dict[str, Any]:
        """
        Aktif ağır modelleri (LLM, TR uzman, VLM, SDXL; istenirse embedding) bellekten kaldırır,
        tüm referans/hook/önbellek bağlarını sıfırlar ve öncesi/sonrası `mem_get_info` GB loglar.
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
                "[VRAM] unload_active_model(%s): boşaltılan=%s | atlanan=%s | öncesi [%s] -> sonrası [%s] | açılan: %.2f GB",
                reason or "manual",
                unloaded,
                skipped_in_use,
                format_vram_snapshot(before_mem),
                format_vram_snapshot(after_mem),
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
        """Aktif olmayan slotları bellekten temizler; kullanımdaki (`_in_use`) slotlara dokunmaz."""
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
        Deterministik model yükleme + gerçek boş VRAM ön kontrolü + traceback-sızıntısız OOM fallback:
          1) Model ID beyaz liste doğrulaması.
          2) Tekil-ağır-model profillerinde (A100-40GB, L4, T4) önceki ağır modellerin boşaltılması.
          3) Gerçek boş VRAM ölçümüyle sığmayan üst katmanların baştan atlanması.
          4) Yükleme sırasında OOM/offload/post-load-headroom hatası oluşursa:
             - Tam `traceback.format_exc()` logla,
             - `traceback.clear_frames(exc.__traceback__)` ile GPU tensör bağlarını kopar,
             - `except` bloğu DIŞINDA `unload_active_model()` çalıştır,
             - Fallback merdiveninde bir sonraki hafif modele tek yönlü geç.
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

            if slot != "embedding" and not self.profile.allow_concurrent_models:
                self.clear_vram(keep=("embedding", slot), force=True)

            ok, reason = self.can_load_model(candidates[0])
            if not ok and slot != "embedding" and (self.info.cuda_available or self._sim_total_vram_gb is not None):
                logger.info("[VRAM] Yer açılıyor (%s): %s", candidates[0], reason)
                self.clear_vram(keep=("embedding", slot), force=True)
                ok, reason = self.can_load_model(candidates[0])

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
                mem_before = self.get_current_vram()
                artifact = None
                oom_happened = False
                oom_err_type = ""
                oom_err_msg = ""

                try:
                    artifact = loader_fn(cand_id, self.profile)
                except (RuntimeError, ValueError, ImportError, OSError) as exc:
                    is_gguf_fallback = (
                        cand_id in GGUF_FILENAMES
                        and cand_idx + 1 < len(candidates)
                    )
                    if is_oom_or_offload_error(exc) or is_gguf_fallback:
                        oom_happened = True
                        oom_err_type = type(exc).__name__
                        oom_err_msg = str(exc)
                        logger.error(
                            "[VRAM] Model yükleme kurtarma (%s) [%s]: %s | VRAM=[%s]\n%s",
                            cand_id,
                            oom_err_type,
                            oom_err_msg,
                            format_vram_snapshot(self.get_current_vram()),
                            traceback.format_exc(),
                        )
                        try:
                            traceback.clear_frames(exc.__traceback__)
                        except Exception:
                            pass
                    else:
                        err_type = type(exc).__name__
                        logger.error(
                            "Model yükleme hatası (%s) [%s]: %s\n%s",
                            cand_id,
                            err_type,
                            exc,
                            traceback.format_exc(),
                        )
                        self._set_runtime_state(
                            "error",
                            detail=f"Yükleme hatası ({err_type})",
                            error=f"{err_type}: {exc}",
                            error_type=err_type,
                        )
                        self._release_cuda_memory()
                        raise
                except Exception as exc:
                    err_type = type(exc).__name__
                    logger.error(
                        "Beklenmeyen model yükleme hatası (%s) [%s]: %s\n%s",
                        cand_id,
                        err_type,
                        exc,
                        traceback.format_exc(),
                    )
                    self._set_runtime_state(
                        "error",
                        detail=f"Yükleme hatası ({err_type})",
                        error=f"{err_type}: {exc}",
                        error_type=err_type,
                    )
                    self._release_cuda_memory()
                    raise

                if oom_happened:
                    with self._state_lock:
                        self._oom_events += 1
                        self._last_error = f"{oom_err_type} ({cand_id}): {oom_err_msg}"
                        self._last_error_type = oom_err_type
                    last_oom_info = (cand_id, oom_err_type, oom_err_msg)
                    self.unload_active_model(include_embedding=False, reason=f"OOM kurtarma ({cand_id})")

                    if cand_idx + 1 < len(candidates):
                        nxt_id = candidates[cand_idx + 1]
                        nxt_key = profile_key_for_model_id(nxt_id, default="fast_8b")
                        notice = (
                            f"{cand_label} VRAM'e sığmadı ({oom_err_type}) → "
                            f"{MEMORY_PROFILES[nxt_key]['label']} profiline geçildi"
                        )
                        logger.warning("[VRAM] Alt modele geçiliyor: %s -> %s", cand_id, nxt_id)
                        with self._state_lock:
                            if slot == "llm":
                                self._active_profile_key = nxt_key
                                self._fallback_reason = notice
                                self._apply_profile_spec_unlocked(nxt_key, nxt_id)
                        self._set_runtime_state("switching", detail=notice)
                        continue
                    break

                # Yükleme sonrası geçici caching-allocator tamponlarını temizle ve gerçek VRAM'i doğrula
                if slot != "embedding" and torch.cuda.is_available():
                    self._release_cuda_memory()

                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                est_gb = self.estimate_model_memory(cand_id)
                mem_after = self.get_current_vram()

                # Post-load KV-cache boşluk koruması: model yüklendikten sonra gerçek GPU'da
                # yeterli boş VRAM kalmadıysa (ve daha hafif aday varsa) hemen düş
                if (
                    slot == "llm"
                    and torch.cuda.is_available()
                    and self._sim_total_vram_gb is None
                    and cand_idx + 1 < len(candidates)
                ):
                    min_post_free = self.get_post_load_min_free_gb(cand_id)
                    if mem_after["free_gb"] < min_post_free:
                        logger.warning(
                            "[VRAM] Post-load headroom yetersiz (%s): boş %.2f GB < hedef %.2f GB [%s]; "
                            "model boşaltılıp alt profile geçiliyor.",
                            cand_id,
                            mem_after["free_gb"],
                            min_post_free,
                            format_vram_snapshot(mem_after),
                        )
                        self._dispose_artifact(artifact)
                        artifact = None
                        self._run_cleanup_hooks()
                        self._release_cuda_memory()
                        with self._state_lock:
                            self._oom_events += 1
                            nxt_id = candidates[cand_idx + 1]
                            nxt_key = profile_key_for_model_id(nxt_id, default="fast_8b")
                            notice = (
                                f"{cand_label} yükleme sonrası KV cache payı yetersiz "
                                f"(boş {mem_after['free_gb']:.1f} GB < {min_post_free:.1f} GB) → "
                                f"{MEMORY_PROFILES[nxt_key]['label']} profiline geçildi"
                            )
                            self._active_profile_key = nxt_key
                            self._fallback_reason = notice
                            self._apply_profile_spec_unlocked(nxt_key, nxt_id)
                        self._set_runtime_state("switching", detail=notice)
                        last_oom_info = (
                            cand_id,
                            "OutOfMemoryError",
                            f"post-load headroom {mem_after['free_gb']:.2f} GB < {min_post_free:.2f} GB",
                        )
                        continue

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
                    "[VRAM] Model yüklendi: slot=%s model=%s (%.1f sn) | öncesi [%s] -> sonrası [%s]",
                    slot,
                    cand_id,
                    elapsed_ms / 1000.0,
                    format_vram_snapshot(mem_before),
                    format_vram_snapshot(mem_after),
                )
                return artifact

            failed_id, failed_type, failed_msg = last_oom_info or (model_id, "OutOfMemoryError", "Yetersiz VRAM")
            summary = (
                f"GPU belleği yetersiz ({failed_type}: {failed_id}; denenenler: {' -> '.join(attempted)}). "
                f"Ham hata: {failed_msg[:240]}"
            )
            self._set_runtime_state(
                "error", detail=f"Bellek yetersiz ({failed_type})", error=summary, error_type=failed_type
            )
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
        with self._state_lock:
            cur_llm = (self._loaded.get("llm") or {}).get("model_id") or self.profile.llm_model_id
        if cur_llm in GGUF_FILENAMES:
            return T4_LLM_PRESETS["bilge_9b_q4"]["engine_label"]
        spec = MEMORY_PROFILES.get(prof_key)
        return str(spec["engine_label"]) if spec else "BİLGEM Çekirdek"

    def get_runtime_status(self) -> Dict[str, Any]:
        """`/health` ve `/api/health` için bloklanmayan (< 2 ms) anlık donanım/model durumu."""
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
            "vram_allocated_gb": mem["allocated_gb"],
            "vram_reserved_gb": mem["reserved_gb"],
            "vram_external_gb": mem["external_used_gb"],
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
