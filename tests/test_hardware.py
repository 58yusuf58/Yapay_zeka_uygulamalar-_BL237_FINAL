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
    """Tüm 5 donanım profili (A100_80GB_ULTRA Multi-Expert, A100_40GB, L4_PRO, T4_ECO, CPU) doğru seçilmeli."""
    p_h100 = HardwareManager(_sim_hw("NVIDIA H100 80GB", 79.2, 78.0)).get_hardware_profile()
    p_a100_80 = HardwareManager(_sim_hw("NVIDIA A100-SXM4-80GB", 79.2, 78.0)).get_hardware_profile()
    p_a100_40 = HardwareManager(_sim_hw("NVIDIA A100-SXM4-40GB", 39.6, 38.5)).get_hardware_profile()
    p_l4 = HardwareManager(_sim_hw("NVIDIA L4", 22.5, 21.8)).get_hardware_profile()
    p_t4 = HardwareManager(_sim_hw("Tesla T4", 14.7, 14.0, bf16=False)).get_hardware_profile()
    p_cpu = HardwareManager(_sim_hw("CPU", 0.0, 0.0, cuda=False, bf16=False)).get_hardware_profile()

    # A100-80GB / H100: Multi-Expert Ultra (5 uzman sıcak VRAM'de)
    for prof in (p_h100, p_a100_80):
        assert prof.tier == "A100_80GB_ULTRA"
        assert prof.allow_concurrent_models is True and prof.warm_preload_experts is True
        assert prof.llm_model_id == "unsloth/Qwen3-32B-bnb-4bit" and prof.llm_load_in_4bit is True
        assert prof.tr_specialist_model_id == "Trendyol/Trendyol-LLM-8B-T1" and prof.tr_specialist_load_in_4bit is False
        assert prof.vlm_model_id == "Qwen/Qwen2-VL-7B-Instruct" and prof.vlm_max_resolution == (768, 768)
        assert prof.image_gen_model_id == "stabilityai/stable-diffusion-xl-base-1.0" and prof.image_gen_steps == 20 and prof.image_gen_guidance == 6.5

    # A100-40GB: Uniform 4-bit NF4 32B (~19.5 GB) + Embedding CPU'da + tekil ağır model + >=6 GB KV cache payı
    assert p_a100_40.tier == "A100_40GB" and p_a100_40.allow_concurrent_models is False and p_a100_40.warm_preload_experts is False
    assert p_a100_40.embedding_device == "cpu" and p_a100_40.safety_margin_gb >= 6.0
    assert p_a100_40.llm_model_id == "unsloth/Qwen3-32B-bnb-4bit" and p_a100_40.tr_specialist_model_id is None
    assert p_a100_40.image_gen_model_id == "stabilityai/stable-diffusion-xl-base-1.0" and p_a100_40.image_gen_guidance == 6.5

    # L4 Pro (19.5-35 GB): Qwen3-14B 4-bit + Embedding CPU'da + SDXL-Turbo (guidance=1.5)
    assert p_l4.tier == "L4_PRO" and p_l4.embedding_device == "cpu" and p_l4.llm_model_id == "unsloth/Qwen3-14B-bnb-4bit" and p_l4.llm_load_in_4bit is True
    assert p_l4.image_gen_supported is True and p_l4.image_gen_model_id == "stabilityai/sdxl-turbo"
    assert p_l4.image_gen_resolution == (768, 768) and p_l4.image_gen_steps == 4 and p_l4.image_gen_guidance == 1.5

    # T4 Eco (10-19.5 GB): Varsayılan Tam BİLGEM (Kivilcim-Bilge-9B GGUF Q4) + FP16 Bilge-1B (boş VRAM >= 13.1 GB) + Görsel/VLM kapalı
    assert p_t4.tier == "T4_ECO" and p_t4.llm_model_id == "merterbak/Kivilcim-Bilge-9B-Instruct-TR-GGUF"
    assert p_t4.llm_backend == "llama_cpp" and p_t4.llm_gguf_filename == "Kivilcim-Bilge-9B-Instruct-TR-Q4_K_M.gguf"
    assert p_t4.embedding_device == "cuda" and p_t4.vlm_supported is False and p_t4.vlm_model_id is None
    assert p_t4.image_gen_supported is False and p_t4.image_gen_model_id is None

    # T4'te boş VRAM daraldığında (< 13.1 GB) Bilge-1B otomatik CPU yedeğine geçmeli
    p_t4_tight = HardwareManager(_sim_hw("Tesla T4", 14.7, 11.0, bf16=False)).get_hardware_profile()
    assert p_t4_tight.tier == "T4_ECO" and p_t4_tight.embedding_device == "cpu"

    assert p_cpu.tier == "CPU_FALLBACK" and p_cpu.embedding_device == "cpu" and p_cpu.image_gen_supported is False and p_cpu.image_gen_model_id is None and p_cpu.vlm_supported is False


def test_a100_80gb_multi_expert_routing_and_warm_budget():
    """A100-80GB üzerinde Qwen3-32B (Kodlama/Araştırma) ve Trendyol-LLM-8B-T1 (Sohbet/Kişisel) doğru seçilmeli."""
    from bilgem_core.engine import BilgemPlatform

    a100_80 = _sim_hw("NVIDIA A100-SXM4-80GB", 79.2, 78.0, cuda=True, bf16=True)
    plat = BilgemPlatform(hardware_manager=HardwareManager(a100_80))

    # 1) Kişisel soru Araştırma modunda bile Türkçe Uzman'a (Trendyol-LLM-8B-T1) gitmeli
    dec_personal = plat.router.route("ben kimim", manual_mode="Araştırma", use_web=True)
    assert dec_personal.requires_web is False and dec_personal.reasoning_level == "low"
    slot_p, mdl_p = plat.select_llm_expert(dec_personal, "Araştırma", "ben kimim")
    assert slot_p == "tr_llm" and mdl_p == "Trendyol/Trendyol-LLM-8B-T1"

    # 2) Hızlı Sohbet -> Trendyol-LLM-8B-T1
    dec_fast = plat.router.route("selam nasılsın", manual_mode="Hızlı Sohbet", use_web=True)
    slot_f, mdl_f = plat.select_llm_expert(dec_fast, "Hızlı Sohbet", "selam nasılsın")
    assert slot_f == "tr_llm" and mdl_f == "Trendyol/Trendyol-LLM-8B-T1"

    # 3) Kodlama & Araştırma -> Qwen3-32B
    dec_code = plat.router.route("Python ile kırmızı-siyah ağaç yaz", manual_mode="Kodlama", use_web=False)
    slot_c, mdl_c = plat.select_llm_expert(dec_code, "Kodlama", "Python ile kırmızı-siyah ağaç yaz")
    assert slot_c == "llm" and mdl_c == "unsloth/Qwen3-32B-bnb-4bit"

    dec_res = plat.router.route("Kuantum bilgisayarlarda hata düzeltme kodlarını analiz et", manual_mode="Araştırma", use_web=False)
    slot_r, mdl_r = plat.select_llm_expert(dec_res, "Araştırma", "Kuantum bilgisayarlarda hata düzeltme kodlarını analiz et")
    assert slot_r == "llm" and mdl_r == "unsloth/Qwen3-32B-bnb-4bit"

    # 4) Toplam 5 uzman VRAM tahmini 80 GB altında kalmalı (~52.4 GB)
    mm = plat.models
    total_warm = sum(
        mm.estimate_model_memory(m)
        for m in (
            mm.profile.embedding_model_id,
            mm.profile.llm_model_id,
            mm.profile.tr_specialist_model_id,
            mm.profile.vlm_model_id,
            mm.profile.image_gen_model_id,
        )
    )
    assert 48.0 <= total_warm <= 58.0, f"Beklenmeyen sıcak VRAM toplamı: {total_warm} GB"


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


def test_sdxl_oom_pre_unload_and_unified_dtype_selection():
    """L4/T4'te SDXL öncesi LLM+VLM temizlenmeli; L4/A100 -> bfloat16, T4 -> float16+fp16 seçilmeli."""
    import torch
    from bilgem_core.engine import BilgemPlatform

    # 1) Unified dtype kontrolü (Half/Float çakışma koruması)
    l4_info = _sim_hw("NVIDIA L4", 22.5, 21.0, cuda=True, bf16=True)
    l4_prof = HardwareManager(l4_info).get_hardware_profile()
    assert BilgemPlatform._image_pipeline_dtype(l4_prof, l4_info) == (torch.bfloat16, None)

    t4_info = _sim_hw("Tesla T4", 14.7, 13.8, cuda=True, bf16=False)
    t4_prof = HardwareManager(t4_info).get_hardware_profile()
    assert BilgemPlatform._image_pipeline_dtype(t4_prof, t4_info) == (torch.float16, "fp16")

    cpu_info = _sim_hw("CPU", 0.0, 0.0, cuda=False, bf16=False)
    cpu_prof = HardwareManager(cpu_info).get_hardware_profile()
    assert BilgemPlatform._image_pipeline_dtype(cpu_prof, cpu_info) == (torch.float32, None)

    # 2) L4 üzerinde SDXL öncesi aktif LLM ve VLM bellekten tamamen kaldırılmalı (embedding kalmalı)
    l4_plat = BilgemPlatform(hardware_manager=HardwareManager(l4_info))
    l4_plat.models._sim_total_vram_gb = 22.5
    l4_plat.models.load_model("embedding", "BILGEM-AI/Bilge-embedding-1B", lambda m, p: "emb")
    l4_plat.models.load_model("llm", "unsloth/Qwen3-14B-bnb-4bit", lambda m, p: ("tok", "mdl"))
    assert "llm" in l4_plat.models.get_runtime_status()["loaded_models"]

    l4_plat._release_heavy_models_for_image_gen()
    loaded_after = l4_plat.models.get_runtime_status()["loaded_models"]
    assert "embedding" in loaded_after and "llm" not in loaded_after and "vlm" not in loaded_after

    # 3) A100-40GB üzerinde SDXL öncesi LLM boşaltılmalı; yalnızca A100-80GB'de eşzamanlı modeller korunmalı
    a100_40_info = _sim_hw("NVIDIA A100-SXM4-40GB", 39.6, 38.0, cuda=True, bf16=True)
    a100_40_plat = BilgemPlatform(hardware_manager=HardwareManager(a100_40_info))
    a100_40_plat.models._sim_total_vram_gb = 39.6
    a100_40_plat.models.load_model("llm", "unsloth/Qwen3-32B-bnb-4bit", lambda m, p: ("tok", "mdl"))
    a100_40_plat._release_heavy_models_for_image_gen()
    assert "llm" not in a100_40_plat.models.get_runtime_status()["loaded_models"]

    a100_80_info = _sim_hw("NVIDIA A100-SXM4-80GB", 79.2, 78.0, cuda=True, bf16=True)
    a100_80_plat = BilgemPlatform(hardware_manager=HardwareManager(a100_80_info))
    a100_80_plat.models._sim_total_vram_gb = 79.2
    a100_80_plat.models.load_model("embedding", "BILGEM-AI/Bilge-embedding-1B", lambda m, p: "emb")
    a100_80_plat.models.load_model("llm", "unsloth/Qwen3-14B-bnb-4bit", lambda m, p: ("tok", "mdl"))
    a100_80_plat._release_heavy_models_for_image_gen()
    assert "llm" in a100_80_plat.models.get_runtime_status()["loaded_models"]


def test_fallback_ladder_and_non_blocking_health_during_load():
    """Düşük boş VRAM'de 32B -> 14B -> 8B -> 3B otomatik düşüşü ve yükleme sırasında bloklanmayan durum kontrolü."""
    a100_40 = _sim_hw("NVIDIA A100-SXM4-40GB", 39.6, 39.0, cuda=True, bf16=True)
    mm = ModelManager(HardwareManager(a100_40), simulated_vram_gb=39.6)

    p1, m1, r1 = mm.resolve_profile_for_vram(requested_mode="pro_32b", free_vram_override_gb=30.0)
    assert p1 == "pro_32b" and m1 == "unsloth/Qwen3-32B-bnb-4bit" and r1 is None

    p2, m2, r2 = mm.resolve_profile_for_vram(requested_mode="pro_32b", free_vram_override_gb=14.0)
    assert p2 == "balanced_14b" and m2 == "unsloth/Qwen3-14B-bnb-4bit" and r2 is not None

    p3, m3, r3 = mm.resolve_profile_for_vram(requested_mode="pro_32b", free_vram_override_gb=9.0)
    assert p3 == "fast_8b" and m3 == "unsloth/Qwen3-8B-bnb-4bit" and r3 is not None

    p4, m4, r4 = mm.resolve_profile_for_vram(requested_mode="pro_32b", free_vram_override_gb=4.0)
    assert p4 == "ultra_light" and m4 == "Qwen/Qwen2.5-3B-Instruct" and r4 is not None

    # Manuel profil seçici unload_active_model() akışını deadlock olmadan tetiklemeli
    mm.load_model("llm", "unsloth/Qwen3-32B-bnb-4bit", lambda m, p: ("tok", "mdl"))
    sw = mm.set_memory_profile("fast_8b", unload_current=True)
    assert "llm" in sw["unloaded"] and sw["active_profile"] == "fast_8b" and sw["status"] == "ready"
    assert mm.get_current_vram()["used_gb"] == 0.0 and "allocated_gb" in mm.get_current_vram()

    # Yükleme sürerken get_runtime_status() ASLA _load_lock'ta bloklanmamalı ve status="loading" dönmeli
    started = threading.Event()
    release = threading.Event()
    def _slow_loader(mid, prof):
        started.set()
        release.wait(timeout=3.0)
        return ("tok", mid)

    th = threading.Thread(target=mm.load_model, args=("llm", "unsloth/Qwen3-8B-bnb-4bit", _slow_loader))
    th.start()
    assert started.wait(timeout=2.0)
    rt_loading = mm.get_runtime_status()
    assert rt_loading["status"] == "loading"
    release.set()
    th.join(timeout=3.0)
    assert mm.get_runtime_status()["status"] == "ready"


def test_t4_eco_startup_loads_only_bilge_and_defers_heavy_models():
    """Ücretsiz Colab T4 (15 GB) profilinde başlangıçta yalnızca Bilge-1B yüklenmeli; ağır modeller talep üzerine (on-demand) yüklenmeli."""
    from bilgem_core.engine import BilgemPlatform

    t4_info = _sim_hw("Tesla T4", 14.7, 13.8, cuda=True, bf16=False)
    t4_plat = BilgemPlatform(hardware_manager=HardwareManager(t4_info))
    t4_plat.models._sim_total_vram_gb = 14.7
    assert t4_plat.models.profile.tier == "T4_ECO"
    assert t4_plat.models.profile.warm_preload_experts is False
    assert t4_plat.models.profile.allow_concurrent_models is False

    # Başlangıçta yalnızca Bilge-1B (~2.4 GB) yüklü; warmup_experts ağır modelleri önceden yüklememeli
    t4_plat.models.load_model("embedding", "BILGEM-AI/Bilge-embedding-1B", lambda m, p: "emb")
    warm_res = t4_plat.warmup_experts()
    assert "skipped" in warm_res.get("status", "")
    assert list(t4_plat.models.get_runtime_status()["loaded_models"].keys()) == ["embedding"]
    assert t4_plat.models.get_runtime_status()["vram_used_gb"] <= 3.0

    # T4'te henüz LLM yüklü değilken görsel istem hazırlığı boş yere 8B LLM indirmemeli/yüklememeli
    pos, neg = t4_plat._prepare_image_prompts("Gün batımında deniz feneri çiz")
    assert pos and neg
    assert list(t4_plat.models.get_runtime_status()["loaded_models"].keys()) == ["embedding"]

    # T4_ECO profilinde hem Görsel Üret hem Görsel İncele (VLM) çalışma zamanında engellenmeli ve temiz uyarı dönmeli
    sid = t4_plat.sessions.create_session_id()
    sess = t4_plat.sessions.get_or_create(sid)
    with pytest.raises(RuntimeError, match="L4"):
        t4_plat.generate_image("Gün batımında deniz feneri çiz", sess)
    evs = list(t4_plat.stream_turn(sid, "Gün batımında deniz feneri çiz", manual_mode="Görsel Üret", use_web=False))
    assert evs and evs[-1]["done"] is True and evs[-1]["image_path"] is None
    assert "NVIDIA L4" in evs[-1]["answer"] and "T4_ECO" in evs[-1]["answer"]
    assert "image_gen" not in t4_plat.models.get_runtime_status()["loaded_models"]

    evs_vlm = list(t4_plat.stream_turn(sid, "Bu görseli incele", manual_mode="Görsel İncele", use_web=False))
    assert evs_vlm and evs_vlm[-1]["done"] is True and "NVIDIA L4" in evs_vlm[-1]["answer"] and "T4_ECO" in evs_vlm[-1]["answer"]

    # Preset A (Bilge-9B GGUF) yüklenemezse (örn. llama-cpp-python yoksa) Preset B (Qwen3-8B 4-bit) yedeğine düşmeli
    def _gguf_missing_loader(mid, prof):
        if mid.endswith("-GGUF"):
            raise ImportError("llama_cpp wheel missing")
        return ("tok", f"fallback:{mid}")

    fb_art = t4_plat.models.load_model("llm", "merterbak/Kivilcim-Bilge-9B-Instruct-TR-GGUF", _gguf_missing_loader)
    assert fb_art == ("tok", "fallback:unsloth/Qwen3-8B-bnb-4bit")
    assert t4_plat.models.get_runtime_status()["loaded_models"]["llm"] == "unsloth/Qwen3-8B-bnb-4bit"

    # Ultra Hafif (<10 GB VRAM) profilinde VLM (Görsel İncele) devre dışı bırakılmalı
    ul_info = _sim_hw("NVIDIA GTX 1660", 6.0, 5.2, cuda=True, bf16=False)
    ul_prof = HardwareManager(ul_info).get_hardware_profile()
    assert ul_prof.vlm_supported is False and ul_prof.vlm_model_id is None
    assert ul_prof.image_gen_supported is False and ul_prof.image_gen_model_id is None
