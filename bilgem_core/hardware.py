"""
Donanım Tespiti ve Thread-Safe Akıllı Çok-Uzmanlı (Multi-Expert) VRAM / Model Yöneticisi (`HardwareManager`, `ModelManager`).

Desteklenen donanım profilleri:
  - A100_80GB_ULTRA (VRAM >= 60 GB) : Tüm 5 uzman sıcak VRAM'de (~52.4 GB / 80 GB, sıfır swap beklemesi):
                                      Bilge-1B (BF16) + Qwen3-32B (4-bit) + Trendyol-LLM-8B-T1 (BF16) +
                                      Qwen2-VL-7B (4-bit) + SDXL-Turbo (BF16)
  - A100_40GB (35 <= VRAM < 60 GB)  : Bilge-1B + Qwen3-32B (4-bit) + talep üzerine VLM / SDXL-Turbo
  - L4_PRO    (20 <= VRAM < 35 GB)  : Bilge-1B + Qwen3-14B (4-bit) + talep üzerine VLM / SDXL-Turbo
  - T4_ECO    (10 <= VRAM < 20 GB)  : Bilge-1B + Trendyol-LLM-8B-T1 (4-bit) veya Qwen3-8B (4-bit)
  - CPU_FALLBACK                    : GPU yoksa sınırlı metin/RAG/araç işlemleri
"""

from __future__ import annotations

import gc
import logging
import os
import platform
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from bilgem_core.schemas import HardwareInfo, HardwareProfile

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None

logger = logging.getLogger("bilgem.hardware")


# Doğrulanmış güvenilir Hugging Face model kimlikleri beyaz listesi
TRUSTED_MODEL_IDS = {
    "BILGEM-AI/Bilge-embedding-1B",
    "unsloth/Qwen3-32B-unsloth-bnb-4bit",
    "Trendyol/Trendyol-LLM-8B-T1",
    "Qwen/Qwen3-14B",
    "unsloth/Qwen3-14B-bnb-4bit",
    "unsloth/Qwen3-8B-bnb-4bit",
    "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "ytu-ce-cosmos/Turkish-Llama-8b-DPO-v0.1",
    "Qwen/Qwen2-VL-7B-Instruct",
    "stabilityai/sdxl-turbo",
    "stabilityai/stable-diffusion-xl-base-1.0",
}

# Model bazlı tahmini VRAM gereksinimleri (GB — KV cache / çalışma payı öncesi taban tahmin)
MODEL_MEMORY_ESTIMATES_GB: Dict[str, float] = {
    "BILGEM-AI/Bilge-embedding-1B": 2.4,
    "unsloth/Qwen3-32B-unsloth-bnb-4bit": 20.5,
    "Trendyol/Trendyol-LLM-8B-T1": 16.0,
    "Qwen/Qwen3-14B": 28.0,
    "unsloth/Qwen3-14B-bnb-4bit": 9.8,
    "unsloth/Qwen3-8B-bnb-4bit": 5.8,
    "Qwen/Qwen2.5-14B-Instruct": 9.8,
    "Qwen/Qwen2.5-7B-Instruct": 5.5,
    "ytu-ce-cosmos/Turkish-Llama-8b-DPO-v0.1": 5.8,
    "Qwen/Qwen2-VL-7B-Instruct": 6.5,
    "stabilityai/sdxl-turbo": 7.0,
    "stabilityai/stable-diffusion-xl-base-1.0": 7.2,
}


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
            # CUDA TF32 matmul ve cuDNN hızlandırmalarını aç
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
        Gerçek ölçülmüş VRAM kapasitesine göre Çok-Uzmanlı (Multi-Expert) çalışma profilini seçer:
          - >= 60 GB (A100 80GB / H100)  -> A100_80GB_ULTRA (5 uzman sıcak VRAM'de: Bilge-1B + Qwen3-32B + Trendyol-8B BF16 + VLM + SDXL-Turbo)
          - >= 35 GB (A100 40GB)         -> A100_40GB (Bilge-1B + Qwen3-32B 4-bit + talep üzerine VLM/SDXL)
          - >= 19.5 GB (NVIDIA L4 24GB)  -> L4_PRO (Bilge-1B + Qwen3-14B 4-bit + talep üzerine VLM/SDXL)
          - >= 10.0 GB (NVIDIA T4 16GB)  -> T4_ECO (Bilge-1B + Trendyol-LLM-8B-T1 4-bit / Qwen3-8B fallback)
          - < 10.0 GB veya CPU           -> CPU_FALLBACK
        """
        hw = info or self.detect_hardware()
        dtype_str = "bfloat16" if (hw.cuda_available and hw.bf16_supported) else "float16"

        if not hw.cuda_available or hw.total_vram_gb < 10.0:
            return HardwareProfile(
                tier="CPU_FALLBACK",
                display_name=f"CPU Fallback ({hw.gpu_name} · {hw.system_ram_gb:.1f} GB RAM)",
                embedding_device="cpu",
                llm_model_id="unsloth/Qwen3-8B-bnb-4bit",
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
                safety_margin_gb=1.0,
            )

        # Hedef Profil: NVIDIA A100-80GB / H100 (VRAM >= 60 GB) — Tüm 5 uzman sıcak VRAM'de (~52.6 GB / 80 GB)
        if hw.total_vram_gb >= 60.0:
            return HardwareProfile(
                tier="A100_80GB_ULTRA",
                display_name=f"A100-80GB Multi-Expert Ultra ({hw.total_vram_gb:.1f} GB · {hw.gpu_name})",
                embedding_device="cuda",
                llm_model_id="unsloth/Qwen3-32B-unsloth-bnb-4bit",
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
                safety_margin_gb=4.0,
            )

        # A100-40GB (35 <= VRAM < 60 GB): Bilge-1B + Qwen3-32B (4-bit) + talep üzerine VLM / SDXL-Base (DPMSolver 6.5)
        if hw.total_vram_gb >= 35.0:
            return HardwareProfile(
                tier="A100_40GB",
                display_name=f"A100-40GB Pro ({hw.total_vram_gb:.1f} GB · {hw.gpu_name})",
                embedding_device="cuda",
                llm_model_id="unsloth/Qwen3-32B-unsloth-bnb-4bit",
                llm_load_in_4bit=True,
                tr_specialist_model_id=None,
                vlm_model_id="Qwen/Qwen2-VL-7B-Instruct",
                image_gen_model_id="stabilityai/stable-diffusion-xl-base-1.0",
                compute_dtype="bfloat16" if hw.bf16_supported else dtype_str,
                use_sdpa=True,
                max_context_tokens=12288,
                max_new_tokens_cap=2048,
                embed_batch_size=64,
                vlm_max_resolution=(768, 768),
                vlm_max_new_tokens=320,
                image_gen_resolution=(1024, 1024),
                image_gen_steps=20,
                image_gen_guidance=6.5,
                allow_concurrent_models=True,
                warm_preload_experts=False,
                safety_margin_gb=3.0,
            )

        # NVIDIA L4 (fiziksel 24 GB; kullanılabilir ~20-23 GB): Bilge-1B + Qwen3-14B (4-bit) + SDXL-Turbo (guidance 1.5)
        if hw.total_vram_gb >= 19.5:
            return HardwareProfile(
                tier="L4_PRO",
                display_name=f"L4 Pro ({hw.total_vram_gb:.1f} GB · {hw.gpu_name})",
                embedding_device="cuda",
                llm_model_id="unsloth/Qwen3-14B-bnb-4bit",
                llm_load_in_4bit=True,
                tr_specialist_model_id=None,
                image_gen_model_id="stabilityai/sdxl-turbo",
                compute_dtype=dtype_str,
                use_sdpa=True,
                max_context_tokens=8192,
                max_new_tokens_cap=2048,
                embed_batch_size=64,
                vlm_max_resolution=(768, 768),
                vlm_max_new_tokens=320,
                image_gen_resolution=(768, 768),
                image_gen_steps=4,
                image_gen_guidance=1.5,
                allow_concurrent_models=False,
                warm_preload_experts=False,
                safety_margin_gb=2.2,
            )

        # Ücretsiz Colab T4 (fiziksel 16 GB; kullanılabilir ~14.7-15 GB): Trendyol-LLM-8B-T1 (4-bit) + SDXL-Turbo (guidance 1.5)
        return HardwareProfile(
            tier="T4_ECO",
            display_name=f"T4 Ekonomik Mod ({hw.total_vram_gb:.1f} GB · {hw.gpu_name})",
            embedding_device="cuda",
            llm_model_id="Trendyol/Trendyol-LLM-8B-T1",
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
        )


class ModelManager:
    """
    Thread-safe, OOM korumalı model yaşam döngüsü ve akıllı VRAM yöneticisi.

    Kurallar:
      - Tüm yükleme/boşaltma/geçiş işlemleri `threading.RLock` ile korunur.
      - Aktif üretim (in-flight generation) sürerken kullanımdaki model asla silinmez.
      - Yalnızca doğrulanmış `TRUSTED_MODEL_IDS` modelleri kabul edilir.
      - CUDA OOM oluştuğunda bellek serbest bırakılır ve kontrollü fallback profiline düşülür.
    """

    def __init__(
        self,
        hardware_manager: Optional[HardwareManager] = None,
        simulated_vram_gb: Optional[float] = None,
    ) -> None:
        self.hw = hardware_manager or HardwareManager()
        self.info: HardwareInfo = self.hw.detect_hardware()
        self.profile: HardwareProfile = self.hw.get_hardware_profile(self.info)
        self._lock = threading.RLock()
        self._loaded: Dict[str, Dict[str, Any]] = {}
        self._in_use: set[str] = set()
        self._active_slot: Optional[str] = None
        self._load_timings_ms: Dict[str, float] = {}
        self._oom_events: int = 0
        self._last_error: Optional[str] = None
        # Simülasyon/test ortamlarında deterministik VRAM takibi
        self._sim_total_vram_gb = simulated_vram_gb
        self._sim_used_vram_gb = 0.0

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
        """Modelin aktif donanım profiline göre tahmini VRAM ihtiyacını (GB) döndürür."""
        if model_id == "Trendyol/Trendyol-LLM-8B-T1":
            # T4_ECO'da 4-bit (~5.8 GB), A100_80GB_ULTRA'da native BF16 (~16.0 GB)
            if self.profile.tier == "T4_ECO" or (
                self.profile.llm_model_id == model_id and self.profile.llm_load_in_4bit
            ):
                return 5.8
            return 16.0
        return float(MODEL_MEMORY_ESTIMATES_GB.get(model_id, 6.0))

    def _current_free_vram_gb(self) -> float:
        if self._sim_total_vram_gb is not None:
            return round(max(0.0, self._sim_total_vram_gb - self._sim_used_vram_gb), 2)
        if not self.info.cuda_available:
            return 0.0
        return self.hw.get_gpu_memory()["free_gb"]

    def can_load_model(self, model_id: str, include_safety_margin: bool = True) -> Tuple[bool, str]:
        """Gerçek boş VRAM + güvenlik payı kontrolüyle modelin güvenle yüklenip yüklenemeyeceğini döner."""
        est = self.estimate_model_memory(model_id)
        if not self.info.cuda_available and self._sim_total_vram_gb is None:
            return False, f"CUDA GPU mevcut değil ({model_id} için tahmini {est:.1f} GB VRAM gerekir)."
        free_gb = self._current_free_vram_gb()
        margin = self.profile.safety_margin_gb if include_safety_margin else 0.0
        required = est + margin
        if free_gb >= required:
            return True, f"Uygun: boş {free_gb:.1f} GB >= gerekli {required:.1f} GB ({est:.1f} + {margin:.1f} pay)."
        return False, f"Yetersiz boş VRAM: boş {free_gb:.1f} GB < gerekli {required:.1f} GB."

    def mark_in_use(self, slot: str) -> None:
        with self._lock:
            self._in_use.add(slot)

    def unmark_in_use(self, slot: str) -> None:
        with self._lock:
            self._in_use.discard(slot)

    @staticmethod
    def _release_cuda_memory() -> None:
        """Python GC + CUDA senkronizasyon + önbellek + IPC bellek bloklarını eksiksiz serbest bırakır."""
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()

    def unload_model(self, slot: str) -> bool:
        """Kullanımda olmayan belirli bir slotu `del` + GC + CUDA IPC temizliğiyle bellekten kaldırır."""
        with self._lock:
            if slot not in self._loaded:
                return False
            if slot in self._in_use:
                logger.warning("'%s' slotu aktif üretimde olduğu için boşaltılamadı.", slot)
                return False
            entry = self._loaded.pop(slot)
            est = float(entry.get("estimated_gb", 0.0))
            self._sim_used_vram_gb = round(max(0.0, self._sim_used_vram_gb - est), 2)
            artifact = entry.pop("artifact", None)
            if isinstance(artifact, (tuple, list)):
                for item in artifact:
                    del item
            del artifact
            entry.clear()
            del entry
            if self._active_slot == slot:
                self._active_slot = None
            self._release_cuda_memory()
            return True

    def clear_vram(self, keep: Optional[Tuple[str, ...]] = ("embedding",), force: bool = False) -> Dict[str, Any]:
        """
        Aktif olmayan eklenti referanslarını `del` + `gc.collect()` + `torch.cuda.empty_cache()`
        + `torch.cuda.ipc_collect()` ile temizler.
        - Aktif üretimdeki (`_in_use`) slotlara ASLA dokunmaz.
        - `allow_concurrent_models=True` ve `force=False` iken yüksek VRAM profilinde modelleri korur.
        """
        keep_set = set(keep or ())
        unloaded: list[str] = []
        skipped_in_use: list[str] = []
        with self._lock:
            if self.profile.allow_concurrent_models and not force:
                return {
                    "unloaded": [],
                    "skipped_in_use": list(self._in_use),
                    "free_vram_gb": self._current_free_vram_gb(),
                    "note": "Yüksek VRAM profili: eşzamanlı modeller korundu.",
                }
            for slot in list(self._loaded.keys()):
                if slot in keep_set:
                    continue
                if slot in self._in_use:
                    skipped_in_use.append(slot)
                    continue
                if self.unload_model(slot):
                    unloaded.append(slot)
            self._release_cuda_memory()
            return {
                "unloaded": unloaded,
                "skipped_in_use": skipped_in_use,
                "free_vram_gb": self._current_free_vram_gb(),
            }

    def load_model(
        self,
        slot: str,
        model_id: str,
        loader_fn: Callable[[str, HardwareProfile], Any],
        fallback_model_id: Optional[str] = None,
    ) -> Any:
        """
        Model yükleme ön kontrolü + L4/T4 öncesi kesin VRAM boşaltma + CUDA OOM / CPU-offload kurtarma:
          1) Model ID doğrula
          2) L4/T4 gibi tek-ağır-eklenti profillerinde yeni ağır model öncesi diğer ağır eklentileri temizle
          3) Yükle ve gerçek yükleme süresini ölç
          4) CUDA OOM veya CPU/disk offload hatası oluşursa belleği temizleyip fallback modele düş
        """
        self.validate_model_id(model_id)
        if fallback_model_id is not None:
            self.validate_model_id(fallback_model_id)

        with self._lock:
            existing = self._loaded.get(slot)
            if existing is not None and existing.get("model_id") == model_id:
                self._active_slot = slot
                return existing["artifact"]

            # Aynı slotta farklı model varsa önce boşalt
            if existing is not None:
                self.unload_model(slot)

            # L4 (22.5 GB) ve T4 (15 GB) üzerinde yeni ağır model (LLM/VLM/SDXL) yüklemeden önce
            # mevcut diğer ağır eklentiyi mutlaka del + gc + empty_cache + ipc_collect ile temizle
            if slot != "embedding" and not self.profile.allow_concurrent_models:
                self.clear_vram(keep=("embedding", slot), force=True)

            # Boş VRAM kontrolü; hâlâ yetersizse ek temizlik yap
            ok, reason = self.can_load_model(model_id)
            if not ok and (self.info.cuda_available or self._sim_total_vram_gb is not None):
                logger.info("VRAM açılıyor (%s): %s", model_id, reason)
                self.clear_vram(keep=("embedding", slot), force=True)
                ok, reason = self.can_load_model(model_id)

            target_id = model_id
            if not ok and fallback_model_id:
                fb_ok, _ = self.can_load_model(fallback_model_id)
                if fb_ok:
                    logger.warning("'%s' sığmadı (%s); fallback '%s' seçiliyor.", model_id, reason, fallback_model_id)
                    target_id = fallback_model_id

            t0 = time.perf_counter()
            try:
                artifact = loader_fn(target_id, self.profile)
            except (RuntimeError, ValueError) as exc:
                low_err = str(exc).lower()
                is_oom_or_offload = (
                    "out of memory" in low_err
                    or "cuda oom" in low_err
                    or "cublas_status_alloc_failed" in low_err
                    or "cudnn_status_alloc_failed" in low_err
                    or "dispatched on the cpu" in low_err
                    or "cpu or the disk" in low_err
                )
                if is_oom_or_offload:
                    self._oom_events += 1
                    self._last_error = f"CUDA OOM/Offload ({target_id}): {exc}"
                    logger.error(self._last_error)
                    self.clear_vram(keep=("embedding",), force=True)
                    if fallback_model_id and fallback_model_id != target_id:
                        logger.warning("VRAM kurtarma sonrası fallback model deneniyor: %s", fallback_model_id)
                        try:
                            artifact = loader_fn(fallback_model_id, self.profile)
                            target_id = fallback_model_id
                        except Exception as fb_exc:
                            self._last_error = f"Fallback yükleme hatası ({fallback_model_id}): {fb_exc}"
                            self._release_cuda_memory()
                            raise RuntimeError(
                                f"GPU belleği yetersiz (CUDA OOM / fallback hatası: {target_id} -> {fallback_model_id}). "
                                "Daha kısa bağlam veya VRAM temizliği sonrası yeniden deneyin."
                            ) from fb_exc
                    else:
                        raise RuntimeError(
                            f"GPU belleği yetersiz (CUDA OOM / CPU-offload: {target_id}). "
                            "Daha küçük bir model veya T4 uyumlu profil kullanın."
                        ) from exc
                else:
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    self._release_cuda_memory()
                    raise
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._release_cuda_memory()
                raise

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            est_gb = self.estimate_model_memory(target_id)
            self._sim_used_vram_gb = round(self._sim_used_vram_gb + est_gb, 2)
            self._loaded[slot] = {
                "model_id": target_id,
                "artifact": artifact,
                "estimated_gb": est_gb,
                "loaded_at": time.time(),
            }
            self._load_timings_ms[slot] = elapsed_ms
            self._active_slot = slot
            return artifact

    def switch_model(
        self,
        target_slot: str,
        model_id: str,
        loader_fn: Callable[[str, HardwareProfile], Any],
        fallback_model_id: Optional[str] = None,
    ) -> Any:
        """Aktif eklentiyi hedef slota güvenli ve thread-safe biçimde geçirir."""
        with self._lock:
            if not self.profile.allow_concurrent_models:
                self.clear_vram(keep=("embedding", target_slot), force=False)
            return self.load_model(
                slot=target_slot,
                model_id=model_id,
                loader_fn=loader_fn,
                fallback_model_id=fallback_model_id,
            )

    def get_loaded_artifact(self, slot: str) -> Any:
        with self._lock:
            entry = self._loaded.get(slot)
            return entry["artifact"] if entry else None

    def get_runtime_status(self) -> Dict[str, Any]:
        """Üst durum şeridi ve mühendislik debug raporu için canlı donanım/model durumu."""
        with self._lock:
            mem = (
                {
                    "total_gb": self._sim_total_vram_gb,
                    "used_gb": self._sim_used_vram_gb,
                    "free_gb": round(max(0.0, self._sim_total_vram_gb - self._sim_used_vram_gb), 2),
                }
                if self._sim_total_vram_gb is not None
                else self.hw.get_gpu_memory()
            )
            return {
                "gpu_name": self.info.gpu_name,
                "cuda_available": self.info.cuda_available,
                "tier": self.profile.tier,
                "display_name": self.profile.display_name,
                "vram_total_gb": mem["total_gb"],
                "vram_used_gb": mem["used_gb"],
                "vram_free_gb": mem["free_gb"],
                "ram_total_gb": self.info.system_ram_gb,
                "compute_dtype": self.profile.compute_dtype,
                "tf32_enabled": self.info.tf32_enabled,
                "active_slot": self._active_slot,
                "loaded_models": {k: v["model_id"] for k, v in self._loaded.items()},
                "in_use_slots": sorted(self._in_use),
                "load_timings_ms": dict(self._load_timings_ms),
                "oom_events": self._oom_events,
                "last_error": self._last_error,
            }
