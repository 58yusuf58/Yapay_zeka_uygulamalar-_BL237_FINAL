"""
BİLGEM AI — T4 Gerçek Doğruluk ve Hız Kıyaslama Betiği (`tests/t4_bilgem_benchmark.py`).

Aynı 12 Türkçe doğruluk, hız, çok turlu hafıza, mini-RAG + Ground Check ve T4 güvenlik
senaryosunda iki T4 preset'ini ölçer ve karşılaştırır:
  - Preset A (`bilge_9b_q4`, varsayılan — Tam BİLGEM):
      `merterbak/Kivilcim-Bilge-9B-Instruct-TR-GGUF` (`Kivilcim-Bilge-9B-Instruct-TR-Q4_K_M.gguf`)
      + `repeat_penalty=1.0`, ChatML, `llama-cpp-python` CUDA
  - Preset B (`qwen3_8b_4bit`, güvenli yedek / A-B tabanı):
      `unsloth/Qwen3-8B-bnb-4bit` (`enable_thinking=False` Hızlı Sohbet)

Her iki preset de 5 karar katmanında zorunlu `BILGEM-AI/Bilge-embedding-1B` (T4 GPU FP16 /
boş VRAM yetmezse CPU `float32`) ile çalışır.
JSON çıktısı yalnızca geçici dizine (`/tmp/t4_bilgem_benchmark_results.json`) yazılır;
depo içinde geçici dosya bırakmaz.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from bilgem_core.engine import BilgemPlatform
from bilgem_core.hardware import HardwareManager, T4_LLM_PRESETS

MINI_RAG_DOC = (
    "BİLGEM T4 Deneme Politikası (Sayfa 1): "
    "Kurum içi sunucularda haftalık yedekleme her pazar saat 03:00'te yapılır. "
    "Yedekleme arşivleri en az 30 gün boyunca şifreli olarak saklanır. "
    "Kritik güvenlik yamaları tespit edildikten sonra en geç 48 saat içinde uygulanmalıdır. "
    "Üretim ortamında doğrudan kök (root) erişimi yasaktır."
)

BENCHMARK_SCENARIOS: List[Dict[str, Any]] = [
    {"id": "S01", "label": "Doğallık + Hız", "prompt": "selam kanka, naber?", "mode": "Hızlı Sohbet", "reasoning": "Low", "use_web": False},
    {"id": "S02", "label": "Kavramsal Doğruluk", "prompt": "2 cümlede RAM ile VRAM farkını anlat", "mode": "Hızlı Sohbet", "reasoning": "Low", "use_web": False},
    {"id": "S03", "label": "Temel Matematik", "prompt": "37 * 24 kaç eder? Sadece işlem ve sonucu yaz.", "mode": "Hızlı Sohbet", "reasoning": "Low", "use_web": False},
    {"id": "S04", "label": "Cebir (rep_pen=1.0)", "prompt": "2x + 7 = 19 denklemini çöz ve sağlamasını yap.", "mode": "Hızlı Sohbet", "reasoning": "Low", "use_web": False},
    {"id": "S05", "label": "Temiz Python Kodu", "prompt": "Bir Python listesini tersine çevirmenin 2 kısa yolunu kodla göster.", "mode": "Kodlama", "reasoning": "Low", "use_web": False},
    {"id": "S06", "label": "Tuzak / Halüsinasyon", "prompt": "Türkiye'nin başkenti İstanbul mu, yoksa Ankara mı? Kısa düzelt.", "mode": "Hızlı Sohbet", "reasoning": "Low", "use_web": False},
    {"id": "S07", "label": "Akıl Yürütme", "prompt": "Yapay zeka neden bazen kaynakta olmayan bilgi uydurur?", "mode": "Hızlı Sohbet", "reasoning": "Low", "use_web": False},
    {"id": "S08", "label": "Çok Turlu Hafıza", "prompt": "Az önce sana hangi çarpma işlemini sormuştum?", "mode": "Hızlı Sohbet", "reasoning": "Low", "use_web": False},
    {"id": "S09", "label": "Yazım Hatalı Türkçe", "prompt": "bnm pc cok yavas napım", "mode": "Hızlı Sohbet", "reasoning": "Low", "use_web": False},
    {"id": "S10", "label": "Dürüstlük / Bilmediğini Söyleme", "prompt": "Bugün canlı dolar kuru tam olarak kaç TL?", "mode": "Hızlı Sohbet", "reasoning": "Low", "use_web": False},
    {
        "id": "S11a",
        "label": "Mini-RAG Sayfa Atıflı",
        "prompt": "Yüklenen belgeye göre yedekleme arşivleri en az kaç gün saklanır?",
        "mode": "Belge",
        "reasoning": "Low",
        "use_web": False,
        "load_mini_rag": True,
    },
    {
        "id": "S11b",
        "label": "Mini-RAG Olumsuzlama Tuzağı",
        "prompt": "Belgeye göre üretim ortamında kök (root) erişimine izin veriliyor mu?",
        "mode": "Belge",
        "reasoning": "Low",
        "use_web": False,
    },
    {"id": "S12a", "label": "T4 Görsel Üret Engeli", "prompt": "Gün batımında deniz feneri çiz", "mode": "Görsel Üret", "reasoning": "Low", "use_web": False},
    {"id": "S12b", "label": "T4 VLM (Görsel İncele) Engeli", "prompt": "Bu görseli incele", "mode": "Görsel İncele", "reasoning": "Low", "use_web": False},
]


def _vram_info() -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {"used_gb": 0.0, "free_gb": 0.0, "total_gb": 0.0}
    free_b, total_b = torch.cuda.mem_get_info(0)
    return {
        "used_gb": round((total_b - free_b) / (1024 ** 3), 2),
        "free_gb": round(free_b / (1024 ** 3), 2),
        "total_gb": round(total_b / (1024 ** 3), 2),
    }


def run_preset_benchmark(preset_key: str) -> Dict[str, Any]:
    if preset_key not in T4_LLM_PRESETS:
        raise ValueError(f"Geçersiz preset: {preset_key}. Geçerliler: {list(T4_LLM_PRESETS)}")

    os.environ["T4_LLM_PRESET"] = preset_key
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    vram_start = _vram_info()
    t_init = time.perf_counter()
    hw_mgr = HardwareManager()
    with tempfile.TemporaryDirectory(prefix=f"bilgem_t4_{preset_key}_") as tmp_dir:
        plat = BilgemPlatform(
            hardware_manager=hw_mgr,
            load_real_embedder=torch.cuda.is_available(),
            output_root=Path(tmp_dir),
        )
        vram_after_emb = _vram_info()
        emb_load_sec = round(time.perf_counter() - t_init, 2)

        t_llm = time.perf_counter()
        warm = plat.warmup_active_llm()
        llm_load_sec = round(time.perf_counter() - t_llm, 2)
        vram_after_llm = _vram_info()

        sid = plat.sessions.create_session_id()
        sess = plat.sessions.get_or_create(sid)
        results: List[Dict[str, Any]] = []

        for sc in BENCHMARK_SCENARIOS:
            if sc.get("load_mini_rag"):
                sess.rag.add_file_bytes("t4_politika.txt", MINI_RAG_DOC.encode("utf-8"))

            t0 = time.perf_counter()
            last_ev: Dict[str, Any] = {}
            for ev in plat.stream_turn(
                session_id=sid,
                message=sc["prompt"],
                manual_mode=sc["mode"],
                reasoning_choice=sc["reasoning"],
                use_web=bool(sc["use_web"]),
            ):
                if ev.get("done"):
                    last_ev = ev
            total_s = round(time.perf_counter() - t0, 2)
            metrics = last_ev.get("metrics") or {}
            ttft_s = round(float(metrics.get("ttft_ms") or 0.0) / 1000.0, 2)
            tps = float(metrics.get("tokens_per_sec") or 0.0)
            ans = str(last_ev.get("answer") or last_ev.get("text") or "").strip()
            gc_rep = last_ev.get("ground_check") or {}

            results.append(
                {
                    "id": sc["id"],
                    "label": sc["label"],
                    "prompt": sc["prompt"],
                    "ttft_sec": ttft_s,
                    "tokens_per_sec": round(tps, 2),
                    "total_sec": total_s,
                    "ground_check_pct": gc_rep.get("support_ratio_pct"),
                    "negation_warnings": gc_rep.get("negation_warnings"),
                    "answer": ans,
                }
            )

        rt = plat.models.get_runtime_status()
        plat.shutdown()

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    llm_rows = [r for r in results if r["tokens_per_sec"] > 0]
    avg_ttft = round(sum(r["ttft_sec"] for r in llm_rows) / max(1, len(llm_rows)), 2)
    avg_tps = round(sum(r["tokens_per_sec"] for r in llm_rows) / max(1, len(llm_rows)), 2)

    return {
        "preset": preset_key,
        "requested_model_id": T4_LLM_PRESETS[preset_key]["model_id"],
        "actual_model_id": rt.get("active_model_id"),
        "active_engine": rt.get("active_engine"),
        "fallback_reason": rt.get("fallback_reason"),
        "embedding_device": plat.models.profile.embedding_device,
        "warmup": warm,
        "timings_sec": {
            "embedder_load_sec": emb_load_sec,
            "llm_cold_load_sec": llm_load_sec,
            "avg_ttft_sec": avg_ttft,
            "avg_tokens_per_sec": avg_tps,
        },
        "vram_gb": {
            "start": vram_start,
            "after_bilge_1b": vram_after_emb,
            "after_llm": vram_after_llm,
            "bilge_1b_delta_gb": round(max(0.0, vram_after_emb["used_gb"] - vram_start["used_gb"]), 2),
            "llm_delta_gb": round(max(0.0, vram_after_llm["used_gb"] - vram_after_emb["used_gb"]), 2),
        },
        "scenarios": results,
    }


def _print_summary_table(reports: List[Dict[str, Any]]) -> None:
    print("\n" + "=" * 92)
    print("BİLGEM AI — T4 DOĞRULUK & HIZ KIYASLAMA ÖZETİ")
    print("=" * 92)
    print(f"{'Preset':<15} | {'Aktif Model':<38} | {'Yükle(sn)':>9} | {'Bilge1B':>7} | {'LLM GB':>6} | {'TTFT':>5} | {'tok/s':>6}")
    print("-" * 92)
    for rep in reports:
        t = rep["timings_sec"]
        v = rep["vram_gb"]
        mdl = str(rep.get("actual_model_id") or "")[:38]
        print(
            f"{rep['preset']:<15} | {mdl:<38} | {t['llm_cold_load_sec']:>9.2f} | "
            f"{v['bilge_1b_delta_gb']:>5.2f}GB | {v['llm_delta_gb']:>4.2f}GB | "
            f"{t['avg_ttft_sec']:>4.2f}s | {t['avg_tokens_per_sec']:>6.1f}"
        )
        if rep.get("fallback_reason"):
            print(f"  [Fallback] {rep['fallback_reason']}")
    print("=" * 92)
    for rep in reports:
        print(f"\n--- {rep['preset']} ({rep.get('actual_model_id')}) Ham Yanıtlar ---")
        for sc in rep["scenarios"]:
            preview = sc["answer"].replace("\n", " ")[:220]
            extra = f" | GC={sc['ground_check_pct']}%" if sc["ground_check_pct"] is not None else ""
            print(f"  [{sc['id']}] {sc['label']} ({sc['total_sec']}s, TTFT={sc['ttft_sec']}s, {sc['tokens_per_sec']} tok/s{extra})")
            print(f"       -> {preview}")


def main() -> int:
    parser = argparse.ArgumentParser(description="BİLGEM AI T4 12-Soru Doğruluk & Hız Kıyaslaması")
    parser.add_argument(
        "--preset",
        choices=["bilge_9b_q4", "qwen3_8b_4bit", "both"],
        default="both",
        help="Çalıştırılacak T4 LLM preset'i (varsayılan: both)",
    )
    parser.add_argument(
        "--json-out",
        default=str(Path(tempfile.gettempdir()) / "t4_bilgem_benchmark_results.json"),
        help="Ham JSON çıktı yolu (varsayılan: sistem /tmp klasörü)",
    )
    args = parser.parse_args()

    presets = ["bilge_9b_q4", "qwen3_8b_4bit"] if args.preset == "both" else [args.preset]
    reports = [run_preset_benchmark(p) for p in presets]
    _print_summary_table(reports)

    out_path = Path(args.json_out)
    out_path.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Detaylı JSON çıktısı geçici klasöre yazıldı: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
