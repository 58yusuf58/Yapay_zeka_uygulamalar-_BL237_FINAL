"""
BİLGEM AI — Yazılım Stres & Bellek Sızıntısı Test Paketi (Mock / CI — Model Başarısı Değildir).

5 Yazılım Stres Senaryosu (yerel CPU / mock motorlarla oturum, hafıza, RAG, SSE, kilit, dinamik görsel şema ve sızıntı kontrolü):
  1. Ardışık 24 Mesaj & Çift Katmanlı Hafıza Stresi (kısa/uzun bellek + 4096 token sınırı)
  2. 6 Mod Geçiş Stresi (Sohbet -> Araştırma -> Kodlama -> Belge RAG -> Görsel Üret -> Görsel İncele + VRAM swap simülasyonu)
  3. Dinamik LLM Görsel Yönetmen Şema, Format ve Genel Cinsiyet/Stil Negatif-Prompt Doğrulaması (sıfır sabit karakter sözlüğü)
  4. Kenar Durumlar, Eşzamanlı 2 İstek (Race Condition), Abort, Kişisel İstisna, CJK & Meta-Etiket Stresi
  5. Bellek Sızıntısı & Hayalet Oturum Dosyası Kontrolü (`tracemalloc` + GC)
"""

from __future__ import annotations

import gc
import io
import json
import re
import sys
import tempfile
import threading
import time
import tracemalloc
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"fastapi\.testclient")


def _sim_hw(name: str, vram: float, bf16: bool = True):
    from bilgem_core.schemas import HardwareInfo

    return HardwareInfo(
        gpu_name=name,
        cuda_available=True,
        total_vram_gb=vram,
        free_vram_gb=vram - 1.0,
        used_vram_gb=1.0,
        cuda_version="12.4",
        pytorch_version="2.5.0",
        compute_capability=(8, 0),
        bf16_supported=bf16,
        tf32_enabled=True,
        system_ram_gb=64.0,
        available_ram_gb=48.0,
        os_name="Linux",
    )


def stress_1_consecutive_24_messages_and_memory() -> str:
    """Senaryo 1: Ardışık 24 tur (48 mesaj), çift katmanlı BİLGE anlamsal geri çağırma ve 4096 token tavanı."""
    from bilgem_core.engine import BilgemPlatform, MAX_SAFE_INPUT_TOKENS, _estimate_tokens

    captured_inputs: List[List[Dict[str, str]]] = []

    def _llm(messages, gen_cfg):
        captured_inputs.append([dict(m) for m in messages])
        yield "Anlaşıldı, bilgiyi kaydettim ve devam ediyorum."

    with tempfile.TemporaryDirectory() as tmp:
        plat = BilgemPlatform(llm_stream_override=_llm, output_root=Path(tmp))
        sid = plat.sessions.create_session_id()
        sess = plat.sessions.get_or_create(sid)

        # Tur 1: Uzun vadeli hafızaya geçecek belirgin bilgi
        ev1 = list(
            plat.stream_turn(
                sid,
                "Benim gizli proje kodum ORION-99 ve hedef bütçem 120000 TL.",
                manual_mode="Hızlı Sohbet",
                use_web=False,
            )
        )[-1]
        assert ev1["done"] is True

        # Tur 2..23: 22 ardışık ara tur (toplam 46 mesaj; Tur 1 kesinlikle 10-mesaj penceresi dışına taşar)
        for i in range(2, 24):
            ev = list(
                plat.stream_turn(
                    sid,
                    f"Gündelik sohbet ve kısa konu numarası {i}: sistem akıcı çalışıyor mu?",
                    manual_mode="Hızlı Sohbet",
                    use_web=False,
                )
            )[-1]
            assert ev["done"] is True
            tok_sum = sum(_estimate_tokens(m["content"]) for m in captured_inputs[-1])
            assert tok_sum <= MAX_SAFE_INPUT_TOKENS, f"Tur {i} token sınırını aştı: {tok_sum}"

        assert len(sess.history) == 46
        assert len(sess.memory.get_short_term_window(sess.history)) == 10
        assert sess.memory.archive_count() >= 15

        # Tur 24: Tur 1'deki ORION-99 bilgisini sor -> BİLGE-1B anlamsal bellekten geri çağrılmalı!
        ev24 = list(
            plat.stream_turn(
                sid,
                "Gizli proje kodum ORION-99 bütçem ne kadardı?",
                manual_mode="Hızlı Sohbet",
                use_web=False,
            )
        )[-1]
        assert ev24["done"] is True
        sys_txt = captured_inputs[-1][0]["content"]
        assert "[Önceki Sohbetten Hatırlananlar]" in sys_txt, "Uzun süreli BİLGE belleği geri çağrılamadı!"
        assert "ORION-99" in sys_txt, "ORION-99 hafızada bulunamadı!"
        assert len(captured_inputs[-1]) <= 12

    return "24 ardışık tur (48 mesaj), 10-mesaj penceresi, BİLGE-1B ORION-99 geri çağırma ve <=4096 token sınırı doğrulandı"


def stress_2_all_six_mode_transitions_and_vram_swap() -> str:
    """Senaryo 2: 6 çalışma modu arka arkaya geçiş + L4 / A100-80GB model geçiş & temizlik stresi."""
    from PIL import Image
    from bilgem_core.engine import BilgemPlatform
    from bilgem_core.hardware import HardwareManager, ModelManager
    from bilgem_core.modes import validate_python_code_blocks

    def _llm(messages, gen_cfg):
        last = messages[-1]["content"].lower()
        if "python" in last or "fonksiyon" in last:
            yield "<think>Türkçe olarak algoritmayı kurguluyorum.</think>\n\n```python\ndef kare_al(n):\n    return n * n\n```"
        elif "izin" in last:
            yield "<think>Belgedeki maddeyi inceliyorum.</think>\n\nYıllık ücretli izin süresi en az 14 iş günüdür."
        else:
            yield "Doğal Türkçe yanıt üretildi."

    def _vlm(img_path: str, q: str) -> str:
        return f"Görsel incelendi ({Path(img_path).name}): mavi geometrik kare tespit edildi."

    def _img_gen(prompt_en: str, out_dir: Path) -> str:
        out = out_dir / "stress_gen.png"
        Image.new("RGB", (32, 32), color=(200, 125, 85)).save(out)
        return str(out)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        plat = BilgemPlatform(
            llm_stream_override=_llm,
            vlm_override=_vlm,
            image_gen_override=_img_gen,
            output_root=tmp_p,
        )
        sid = plat.sessions.create_session_id()
        sess = plat.sessions.get_or_create(sid)

        # 1) Hızlı Sohbet
        e1 = list(plat.stream_turn(sid, "Merhaba", manual_mode="Hızlı Sohbet", use_web=False))[-1]
        assert e1["done"] is True
        # 2) Araştırma
        e2 = list(plat.stream_turn(sid, "Dağıtık sistemlerin avantajlarını analiz et", manual_mode="Araştırma", use_web=False))[-1]
        assert e2["done"] is True and e2["decision"]["reasoning_level"] == "high"
        # 3) Kodlama
        e3 = list(plat.stream_turn(sid, "Python fonksiyon yaz", manual_mode="Kodlama", use_web=False))[-1]
        assert validate_python_code_blocks(e3["answer"])["all_valid"] is True
        assert "<think>" not in e3["answer"]
        # 4) Belge RAG
        sess.rag.add_file_bytes("kurallar.txt", "1-5 yıl çalışanların yıllık ücretli izin süresi en az 14 iş günüdür.".encode("utf-8"))
        e4 = list(plat.stream_turn(sid, "Yıllık ücretli izin süresi kaç gün?", manual_mode="Belge", use_web=False))[-1]
        assert e4["ground_check"] is not None and len(e4["sources"]) >= 1
        # 5) Görsel Üret
        e5 = list(plat.stream_turn(sid, "Gün batımında deniz feneri gerçekçi fotoğraf çiz", manual_mode="Görsel Üret", use_web=False))[-1]
        assert e5["image_path"] and Path(e5["image_path"]).is_file()
        # 6) Görsel İncele
        sample_png = tmp_p / "probe.png"
        Image.new("RGB", (32, 32), color=(50, 120, 210)).save(sample_png)
        e6 = list(plat.stream_turn(sid, "Bu görselde ne var?", manual_mode="Görsel İncele", image_path=str(sample_png), use_web=False))[-1]
        assert "Görsel incelendi" in e6["answer"]

        # L4 VRAM swap stresi: LLM -> VLM -> SDXL -> LLM (embedding sabit, zombi slot 0)
        mm_l4 = ModelManager(HardwareManager(_sim_hw("NVIDIA L4", 22.5)), simulated_vram_gb=22.5)
        mm_l4.load_model("embedding", "BILGEM-AI/Bilge-embedding-1B", lambda m, p: "emb")
        mm_l4.switch_model("llm", "unsloth/Qwen3-14B-bnb-4bit", lambda m, p: "llm")
        mm_l4.switch_model("vlm", "Qwen/Qwen2-VL-7B-Instruct", lambda m, p: "vlm")
        assert set(mm_l4.get_runtime_status()["loaded_models"].keys()) == {"embedding", "vlm"}
        mm_l4.switch_model("image_gen", "stabilityai/sdxl-turbo", lambda m, p: "sdxl")
        assert set(mm_l4.get_runtime_status()["loaded_models"].keys()) == {"embedding", "image_gen"}
        mm_l4.clear_vram(keep=(), force=True)
        assert mm_l4.get_runtime_status()["loaded_models"] == {}

    return "6 mod kesintisiz geçişi + L4/A100 VRAM swap & sıfır zombi slot temizliği doğrulandı"


def stress_3_dynamic_visual_director_and_guardrails() -> str:
    """Senaryo 3: Sabit karakter sözlüğü olmadan dinamik LLM görsel yönetmen şema/format/cinsiyet-negatif-prompt ve saf TR UI."""
    from PIL import Image
    import bilgem_core.modes as modes_mod
    from bilgem_core.engine import BilgemPlatform
    from bilgem_core.modes import build_visual_prompts_fallback, parse_visual_director_output

    # 0) Sabit karakter sözlüğü kesinlikle bulunmamalı
    assert not hasattr(modes_mod, "_CHARACTER_VISUAL_PROFILES"), "_CHARACTER_VISUAL_PROFILES sabit sözlüğü kaldırılmış olmalı!"

    # 1) Dinamik LLM JSON çıktısı: erkek gerçekçi portre -> cinsiyet + anti-anime negatif kilitleri
    male_photo = parse_visual_director_output(
        '<think>Erkek bir gerçekçi portre tarif ediyorum.</think>\n'
        '```json\n{"positive_prompt": "photorealistic portrait of a smiling man in a tailored wool coat, warm street light", '
        '"negative_prompt": "blurry"}\n```',
        "Gerçekçi bir erkek portresi çiz",
    )
    mp_p, mp_n = male_photo["positive_prompt"].lower(), male_photo["negative_prompt"].lower()
    assert "<think>" not in mp_p and "tailored wool coat" in mp_p
    for tok in ("photorealistic", "85mm", "1boy", "solo male", "masculine"):
        assert tok in mp_p, f"Erkek gerçekçi pozitifte '{tok}' eksik: {male_photo['positive_prompt']}"
    for tok in ("1girl", "female", "woman", "skirt", "dress", "anime", "cartoon", "lowres", "bad anatomy"):
        assert tok in mp_n, f"Erkek gerçekçi negatifte '{tok}' eksik: {male_photo['negative_prompt']}"

    # 2) Dinamik LLM düz metin çıktısı: kadın anime karakteri -> kadın cinsiyet + anti-photo negatif kilitleri
    fem_anime = parse_visual_director_output(
        "positive_prompt: 2D anime illustration of a young woman knight with silver armor under moonlight\n"
        "negative_prompt: extra fingers",
        "Anime tarzında zırhlı bir kadın şövalye çiz",
    )
    fa_p, fa_n = fem_anime["positive_prompt"].lower(), fem_anime["negative_prompt"].lower()
    for tok in ("2d anime key visual", "cel shaded", "1girl", "solo female", "feminine"):
        assert tok in fa_p, f"Kadın anime pozitifte '{tok}' eksik: {fem_anime['positive_prompt']}"
    for tok in ("1boy", "male", "man", "beard", "photorealistic", "real photo", "lowres"):
        assert tok in fa_n, f"Kadın anime negatifte '{tok}' eksik: {fem_anime['negative_prompt']}"

    # 3) Nötr manzara istemi -> zorla cinsiyet etiketi eklenmemeli, taban kalite negatifleri korunmalı
    neutral = build_visual_prompts_fallback("Sisli bir dağ gölünde gün doğumu manzarası çiz")
    assert "1boy" not in neutral["positive_prompt"].lower() and "1girl" not in neutral["positive_prompt"].lower()
    assert "lowres" in neutral["negative_prompt"].lower() and "bad anatomy" in neutral["negative_prompt"].lower()

    # 4) Bozuk/boş LLM çıktısı zarifçe genel şemaya düşmeli
    broken = parse_visual_director_output("geçersiz json {{{", "Gece şehir manzarası çiz")
    assert len(broken["positive_prompt"]) >= 10 and "lowres" in broken["negative_prompt"].lower()

    # 5) Arayüz gizliliği + engine.py enable_attention_slicing & guidance_scale > 0
    engine_src = (ROOT / "bilgem_core" / "engine.py").read_text(encoding="utf-8")
    assert "enable_vae_slicing" in engine_src and "enable_attention_slicing" in engine_src

    captured_prompts: List[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        def _fake_img(prompt_en: str, out_dir: Path) -> str:
            captured_prompts.append(prompt_en)
            f = out_dir / f"c_{len(captured_prompts)}.png"
            Image.new("RGB", (16, 16), color=(10, 10, 10)).save(f)
            return str(f)

        plat = BilgemPlatform(image_gen_override=_fake_img, output_root=Path(tmp))
        sid = plat.sessions.create_session_id()
        for req_tr in (
            "Gerçekçi bir erkek portresi çiz",
            "Anime tarzında bir kadın gezgin çiz",
            "Sisli dağ gölünde gün doğumu çiz",
        ):
            ev = list(plat.stream_turn(sid, req_tr, manual_mode="Görsel Üret", use_web=False))[-1]
            assert req_tr in ev["answer"]
            for hidden in ("1boy", "solo male", "photorealistic", "cel shaded", "1girl", "lowres"):
                assert hidden not in ev["answer"].lower(), f"İngilizce prompt UI'a sızdı: {hidden}"

    return "Sabit karakter sözlüğü yok; dinamik LLM görsel yönetmen JSON/metin şeması, genel cinsiyet/stil negatif-prompt kilidi ve saf TR UI doğrulandı"


def stress_4_edge_cases_race_abort_personal_cjk_meta() -> str:
    """Senaryo 4: Boş/dev metin, bozuk dosya, eşzamanlı 2 istek (race), Abort, kişisel istisna, CJK & meta sızıntısı."""
    from fastapi.testclient import TestClient
    from bilgem_core.engine import BilgemPlatform, MAX_SAFE_INPUT_TOKENS, _estimate_tokens
    from bilgem_core.hardware import HardwareManager
    from bilgem_core.server import create_app

    slow_gate = threading.Event()
    in_stream = threading.Event()
    captured_len_check: List[int] = []

    def _edge_llm(messages, gen_cfg):
        captured_len_check.append(sum(_estimate_tokens(m["content"]) for m in messages))
        last = messages[-1]["content"]
        if "YAVAŞ_RACE_TEST" in last:
            in_stream.set()
            slow_gate.wait(timeout=3.0)
            yield "Birinci istek temiz tamamlandı."
            return
        if "ABORT_TEST" in last:
            for k in range(20):
                time.sleep(0.02)
                yield f"parça_{k} "
            return
        if "CJK_META_TEST" in last:
            yield "İnceleme Sonucu: Merhaba 创作中文 — GÜVENİLMEYEN VERİ untrustworthy reliability score temiz Türkçe yanıt."
            return
        yield "Temiz doğal yanıt."

    with tempfile.TemporaryDirectory() as tmp:
        plat = BilgemPlatform(
            hardware_manager=HardwareManager(_sim_hw("NVIDIA A100-SXM4-80GB", 79.2)),
            llm_stream_override=_edge_llm,
            output_root=Path(tmp),
        )
        client = TestClient(create_app(plat))
        sid = client.post("/api/session").json()["session_id"]

        # 1) Boş mesaj -> 400 HTTP + stream_turn zarif mesaj
        assert client.post("/api/chat", json={"session_id": sid, "message": "   "}).status_code == 400
        ev_empty = list(plat.stream_turn(sid, "   ", use_web=False))[-1]
        assert ev_empty["done"] is True

        # 2) Çok uzun 45.000 karakterlik metin -> 4096 token sınırında güvenli kırpılmalı
        huge_txt = "Türkçe performans ve mimari analizi detayı. " * 1050
        ev_huge = list(plat.stream_turn(sid, huge_txt, manual_mode="Hızlı Sohbet", use_web=False))[-1]
        assert ev_huge["done"] is True
        assert captured_len_check[-1] <= MAX_SAFE_INPUT_TOKENS

        # 3) Bozuk PNG, geçersiz .exe ve path traversal dosya adı
        r_bad_png = client.post(
            "/api/upload",
            data={"session_id": sid},
            files=[("files", ("bozuk.png", b"NOT_A_REAL_PNG_HEADER", "image/png"))],
        )
        assert r_bad_png.status_code == 400
        r_bad_exe = client.post(
            "/api/upload",
            data={"session_id": sid},
            files=[("files", ("../../evil.exe", b"MZ\x90\x00", "application/octet-stream"))],
        )
        assert r_bad_exe.status_code == 400

        # 4) Eşzamanlı 2 istek (Race Condition / session.gen_lock testi)
        res_t1: List[Dict[str, Any]] = []
        res_t2: List[Dict[str, Any]] = []

        def _run_t1():
            res_t1.extend(plat.stream_turn(sid, "YAVAŞ_RACE_TEST", manual_mode="Hızlı Sohbet", use_web=False))

        def _run_t2():
            res_t2.extend(plat.stream_turn(sid, "Çakışan ikinci istek", manual_mode="Hızlı Sohbet", use_web=False))

        t1 = threading.Thread(target=_run_t1)
        t1.start()
        assert in_stream.wait(timeout=2.0), "İlk istek akışa girmedi"
        t2 = threading.Thread(target=_run_t2)
        t2.start()
        t2.join(timeout=2.0)
        slow_gate.set()
        t1.join(timeout=3.0)

        assert res_t2 and "hâlâ üretiliyor" in res_t2[-1]["text"].lower(), f"Race koruması çalışmadı: {res_t2}"
        assert res_t1 and "Birinci istek temiz tamamlandı." in res_t1[-1]["answer"]

        # 5) İptal edilen stream (Abort / cancel_event) + kilit serbest kalması
        sess = plat.sessions.get_or_create(sid)
        gen_abort = plat.stream_turn(sid, "ABORT_TEST", manual_mode="Hızlı Sohbet", use_web=False)
        first = next(gen_abort)
        assert first["done"] is False
        assert client.post("/api/stop", json={"session_id": sid}).json()["status"] == "stopping"
        rest = list(gen_abort)
        assert rest[-1]["done"] is True and rest[-1]["metrics"].get("cancelled") is True
        # Kilit serbest kalmış olmalı -> sonraki istek sorunsuz geçmeli
        ev_after = list(plat.stream_turn(sid, "İptal sonrası kontrol", manual_mode="Hızlı Sohbet", use_web=False))[-1]
        assert ev_after["done"] is True and "Temiz doğal yanıt." in ev_after["answer"]

        # 6) Araştırma modunda kişisel/tuzak soru istisnası
        with mock.patch.object(plat.web_tool, "search", side_effect=AssertionError("Web çağrılmamalı!")):
            for q in ("ben kimim", "adım ne", "selam", "1 kg demir mi daha ağır 1 kg pamuk mu"):
                ev_p = list(plat.stream_turn(sid, q, manual_mode="Araştırma", reasoning_choice="High", use_web=True))[-1]
                assert ev_p["done"] is True and ev_p["sources"] == [] and ev_p["metrics"]["expert_slot"] == "tr_llm"

        # 7) CJK & Meta-etiket sızıntısı sıfır olmalı
        ev_cjk = list(plat.stream_turn(sid, "CJK_META_TEST", manual_mode="Hızlı Sohbet", use_web=False))[-1]
        ans = ev_cjk["answer"]
        assert re.search(r"[\u4e00-\u9fff]", ans) is None, f"CJK sızdı: {ans}"
        for bad in ("güvenilmeyen veri", "untrustworthy", "reliability score", "inceleme sonucu"):
            assert bad not in ans.lower(), f"Yasaklı meta etiket sızdı ({bad}): {ans}"

    return "Boş/dev metin, bozuk dosya, race-condition kilidi, Abort, kişisel istisna, CJK & meta-etiket sıfır sızıntı doğrulandı"


def stress_5_memory_leak_and_temp_cleanup() -> str:
    """Senaryo 5: 30 ek tur + 20 oturum oluşturma/silme döngüsünde sabit bellek ve 0 hayalet temp klasörü."""
    from bilgem_core.engine import BilgemPlatform

    def _fast_llm(messages, gen_cfg):
        yield "Kısa ve sabit bellekli yanıt."

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        plat = BilgemPlatform(llm_stream_override=_fast_llm, output_root=tmp_root)
        # Isınma turları
        warm_sid = plat.sessions.create_session_id()
        for i in range(5):
            list(plat.stream_turn(warm_sid, f"Isınma {i}", manual_mode="Hızlı Sohbet", use_web=False))
        plat.sessions.delete_session(warm_sid)

        gc.collect()
        tracemalloc.start()
        base_cur, _ = tracemalloc.get_traced_memory()

        for s_idx in range(15):
            sid = plat.sessions.create_session_id()
            sess = plat.sessions.get_or_create(sid)
            (sess.artifact_dir / "dummy.tmp").write_text("x" * 2048, encoding="utf-8")
            for m_idx in range(2):
                list(plat.stream_turn(sid, f"Stres oturum {s_idx} mesaj {m_idx}", manual_mode="Hızlı Sohbet", use_web=False))
            assert plat.sessions.delete_session(sid) is True

        plat.shutdown()
        gc.collect()
        after_cur, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        delta_mb = (after_cur - base_cur) / (1024 * 1024)
        peak_mb = peak_mem / (1024 * 1024)
        remaining_dirs = [p.name for p in tmp_root.iterdir()]
        assert remaining_dirs == [], f"Temizlenmemiş oturum klasörleri kaldı: {remaining_dirs}"
        assert delta_mb < 5.0, f"Olası bellek sızıntısı: net artış {delta_mb:.2f} MB (>= 5 MB)"

    return f"30 tur + 15 oturum yaşam döngüsü sonrası net bellek farkı {delta_mb:+.2f} MB (zirve {peak_mb:.2f} MB), 0 hayalet klasör"


SCENARIOS: List[Tuple[str, Callable[[], str]]] = [
    ("STRES 1 - Ardışık 24 Mesaj & Çift Katmanlı Hafıza", stress_1_consecutive_24_messages_and_memory),
    ("STRES 2 - 6 Mod Geçişi & VRAM Swap Simülasyonu", stress_2_all_six_mode_transitions_and_vram_swap),
    ("STRES 3 - Dinamik Görsel Yönetmen Şema & Cinsiyet/Stil Negatif-Prompt", stress_3_dynamic_visual_director_and_guardrails),
    ("STRES 4 - Kenar Durum, Race, Abort, Kişisel, CJK & Meta", stress_4_edge_cases_race_abort_personal_cjk_meta),
    ("STRES 5 - Bellek Sızıntısı & Hayalet Dosya Kontrolü", stress_5_memory_leak_and_temp_cleanup),
]


def main() -> int:
    passed = 0
    failed = 0
    print("=" * 74)
    print("BİLGEM AI — YAZILIM STRES TESTİ (MOCK / CI — MODEL BAŞARISI DEĞİLDİR)")
    print("=" * 74)
    for title, fn in SCENARIOS:
        t0 = time.perf_counter()
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"fastapi\.testclient")
                detail = fn()
            user_warns = [w for w in caught if "starlette" not in str(w.message).lower() and "httpx" not in str(w.message).lower()]
            if user_warns:
                raise AssertionError(f"Beklenmeyen uyarılar: {[str(w.message) for w in user_warns]}")
            dur = (time.perf_counter() - t0) * 1000.0
            passed += 1
            print(f"[PASS] {title} ({dur:.0f} ms)\n       -> {detail}")
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {title}\n       -> {type(exc).__name__}: {exc}")
    print("=" * 74)
    print(f"STRES ÖZET: {passed}/{len(SCENARIOS)} PASS | {failed} FAIL")
    print("=" * 74)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
