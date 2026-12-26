"""Scenarios 15, 16 & 17: Hardware Auto-Tiering (H100/A100/L4/T4/CPU), Thread-Safe Model Switching & CUDA OOM Recovery.

NOT: Bu makinede fiziksel CUDA GPU bulunmadığından GPU VRAM/OOM senaryoları deterministik simülasyonla
doğrulanır; gerçek GPU testi olarak raporlanmaz.
"""

from __future__ import annotations

import threading
import pytest

from bilgem_core.hardware import HardwareManager, ModelManager
from bilgem_core.schemas import HardwareInfo


def _sim_hw(gpu_name: str, total_gb: float, free_gb: float, cuda: bool = True, bf16: bool = True) -> HardwareInfo:
    return HardwareInfo(
        gpu_name=gpu_name,
        cuda_available=cuda,
        total_vram_gb=total_gb,
        free_vram_gb=free_gb,
        used_vram_gb=round(total_gb - free_gb, 2),
        cuda_version="12.4" if cuda else None,
        pytorch_version="2.5.0",
        compute_capability=(8, 9) if cuda else None,
        bf16_supported=bf16,
        tf32_enabled=cuda,
        system_ram_gb=32.0,
        available_ram_gb=24.0,
        os_name="Simulated-Linux",
    )


def test_15_hardware_profiles_l4_a100_h100_t4_and_cpu_fallback():
    """Tüm 5 donanım profili (H100, A100, L4 Pro, T4 Fallback, CPU Fallback) doğru seçilmeli."""
    p_h100 = HardwareManager(_sim_hw("NVIDIA H100 80GB", 79.2, 78.0)).get_hardware_profile()
    p_a100 = HardwareManager(_sim_hw("NVIDIA A100-SXM4-40GB", 39.6, 38.5)).get_hardware_profile()
    p_l4 = HardwareManager(_sim_hw("NVIDIA L4", 22.5, 21.8)).get_hardware_profile()
    p_t4 = HardwareManager(_sim_hw("Tesla T4", 14.7, 14.0, bf16=False)).get_hardware_profile()
    p_cpu = HardwareManager(_sim_hw("CPU", 0.0, 0.0, cuda=False, bf16=False)).get_hardware_profile()

    assert p_h100.tier == "H100_ULTRA" and p_h100.allow_concurrent_models is True
    assert p_a100.tier == "A100_ULTRA" and p_a100.allow_concurrent_models is True
    assert p_l4.tier == "L4_PRO" and p_l4.llm_model_id == "unsloth/Qwen3-14B-bnb-4bit" and p_l4.image_gen_resolution == (768, 768) and p_l4.image_gen_steps == 4
    assert p_t4.tier == "T4_FALLBACK" and p_t4.llm_model_id == "unsloth/Qwen3-8B-bnb-4bit" and p_t4.vlm_max_resolution == (512, 512) and p_t4.image_gen_resolution == (512, 512)
    assert p_cpu.tier == "CPU_FALLBACK" and p_cpu.embedding_device == "cpu"


def test_16_model_switching_in_use_protection_and_untrusted_rejection():
    """L4 simülasyonunda kontrollü model geçişi, aktif model koruma ve güvenilmeyen model reddi."""
    hw = HardwareManager(_sim_hw("NVIDIA L4", 22.5, 22.5))
    mm = ModelManager(hw, simulated_vram_gb=22.5)

    # Güvenilmeyen model kimliği reddedilmeli
    with pytest.raises(ValueError):
        mm.load_model("llm", "evil-user/untrusted-backdoor-model", lambda m, p: object())

    # Embedding sabit + LLM yükle
    mm.load_model("embedding", "BILGEM-AI/Bilge-embedding-1B", lambda m, p: f"emb:{m}")
    mm.load_model("llm", "unsloth/Qwen3-14B-bnb-4bit", lambda m, p: f"llm:{m}")
    assert "embedding" in mm.get_runtime_status()["loaded_models"]
    assert "llm" in mm.get_runtime_status()["loaded_models"]

    # Aktif üretimdeyken LLM silinmemeli
    mm.mark_in_use("llm")
    res_protected = mm.clear_vram(keep=("embedding",), force=True)
    assert "llm" in res_protected["skipped_in_use"]
    assert mm.get_loaded_artifact("llm") is not None
    mm.unmark_in_use("llm")

    # VLM'e geçişte L4 profilinde LLM boşaltılmalı, embedding sabit kalmalı
    mm.switch_model("vlm", "Qwen/Qwen2-VL-7B-Instruct", lambda m, p: f"vlm:{m}")
    loaded = mm.get_runtime_status()["loaded_models"]
    assert "embedding" in loaded and "vlm" in loaded and "llm" not in loaded

    # Thread-safety eşzamanlı durum okuma & geçiş kontrolü
    errors = []
    def _worker():
        try:
            _ = mm.get_runtime_status()
        except Exception as exc:
            errors.append(exc)
    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def test_17_cuda_oom_recovery_and_fallback():
    """CUDA OOM oluştuğunda bellek temizlenip daha küçük fallback modele (Qwen3-8B) güvenli geçiş yapılmalı."""
    hw = HardwareManager(_sim_hw("NVIDIA L4", 22.5, 22.5))
    mm = ModelManager(hw, simulated_vram_gb=22.5)
    mm.load_model("embedding", "BILGEM-AI/Bilge-embedding-1B", lambda m, p: "emb")

    def _flaky_loader(model_id: str, profile):
        if "14B" in model_id:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return f"fallback_loaded:{model_id}"

    art = mm.load_model(
        slot="llm",
        model_id="unsloth/Qwen3-14B-bnb-4bit",
        loader_fn=_flaky_loader,
        fallback_model_id="unsloth/Qwen3-8B-bnb-4bit",
    )
    assert art == "fallback_loaded:unsloth/Qwen3-8B-bnb-4bit"
    rt = mm.get_runtime_status()
    assert rt["oom_events"] == 1
    assert rt["loaded_models"]["llm"] == "unsloth/Qwen3-8B-bnb-4bit"

    # Quantization CPU-offload ValueError yakalanıp temizlenerek fallback'e düşmeli
    def _offload_loader(model_id: str, profile):
        if "14B" in model_id:
            raise ValueError("Some modules are dispatched on the CPU or the disk.")
        return f"gpu_only_loaded:{model_id}"

    mm.unload_model("llm")
    art2 = mm.load_model(
        slot="llm",
        model_id="unsloth/Qwen3-14B-bnb-4bit",
        loader_fn=_offload_loader,
        fallback_model_id="unsloth/Qwen3-8B-bnb-4bit",
    )
    assert art2 == "gpu_only_loaded:unsloth/Qwen3-8B-bnb-4bit"
    assert mm.get_runtime_status()["oom_events"] == 2
