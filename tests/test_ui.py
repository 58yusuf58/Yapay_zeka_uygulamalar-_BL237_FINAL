"""Scenarios 2–8, 20 & Notebook Validation: 7 Modes, Low/Medium/High, Safe Reasoning, Real Streaming, Cancel & bilgem_v1.ipynb."""

from __future__ import annotations

import ast
import importlib
import inspect
import json
from pathlib import Path
from typing import Dict, List

from bilgem_core.engine import BilgemPlatform
from bilgem_core.modes import (
    OPERATING_MODES,
    REASONING_PROFILES,
    extract_thinking_and_answer,
    format_thinking_details,
    strip_internal_reasoning,
    validate_python_code_blocks,
)
from bilgem_core.server import COMPACT_MODES, COMPACT_REASONING, create_app, start_colab_web_server, stop_web_server

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_platform(tmp_path: Path, captured_cfgs: List[Dict] | None = None) -> BilgemPlatform:
    def _fake_stream(messages, gen_cfg):
        if captured_cfgs is not None:
            captured_cfgs.append(dict(gen_cfg))
        u_txt = messages[-1]["content"]
        if "tekrar" in u_txt.lower() or "python" in u_txt.lower():
            pieces = [
                "<think>Önce algoritmayı ve O(n) karmaşıklığını doğrula.</think>\n\n",
                "İşte sırayı koruyan Python fonksiyonu:\n\n",
                "```python\ndef tekrarsiz(liste):\n    return list(dict.fromkeys(liste))\n```",
            ]
        elif "izin" in u_txt.lower() or "madde" in u_txt.lower():
            pieces = [
                "<think>Belge pasajlarını eşleştir.</think>\n\n",
                "Yüklenen belgeye göre 1-5 yıl çalışan işçinin yıllık ücretli izin süresi en az 14 iş günüdür.",
            ]
        else:
            pieces = ["Merhaba! ", "BİLGEM AI ", "hızlı ", "sohbet ", "modunda ", "hazır."]
        for p in pieces:
            yield p

    def _fake_vlm(image_path: str, question: str) -> str:
        return f"Görsel incelendi ({Path(image_path).name}): BİLGEM AI telemetri kartı, NVIDIA L4 ve OCR metinleri okundu."

    def _fake_img_gen(enriched_prompt: str, out_dir: Path) -> str:
        out_file = out_dir / "test_gen.png"
        out_file.write_bytes(b"\x89PNG\r\n\x1a\n")
        return str(out_file)

    return BilgemPlatform(
        llm_stream_override=_fake_stream,
        vlm_override=_fake_vlm,
        image_gen_override=_fake_img_gen,
        output_root=tmp_path,
    )


def test_02_to_08_all_seven_modes_and_reasoning_levels(tmp_path: Path):
    """7 Çalışma Modu (Hızlı Sohbet, Araştırma, Kodlama+AST, Belge İnceleme, Görsel Üretme/İnceleme) + Low/Medium/High."""
    cfgs: List[Dict] = []
    platform = _make_platform(tmp_path, captured_cfgs=cfgs)
    sid = platform.sessions.create_session_id()

    # Fast-Path — Hızlı Sohbet ve Low modu (enable_thinking=False, max_new_tokens=256)
    ev_chat = list(platform.stream_turn(sid, "Merhaba nasılsın?", manual_mode="Hızlı Sohbet", use_web=False))[-1]
    assert ev_chat["done"] is True
    assert cfgs[-1]["enable_thinking"] is False and cfgs[-1]["max_new_tokens"] == 256
    assert "<think>" not in ev_chat["text"]

    ev_low = list(platform.stream_turn(sid, "Kısaca yapay zekâ nedir?", manual_mode="Otomatik", reasoning_choice="Low", use_web=False))[-1]
    assert ev_low["done"] is True
    assert cfgs[-1]["enable_thinking"] is False and cfgs[-1]["max_new_tokens"] == 256

    # Kodlama (High=2048) + AST doğrulaması + katlanabilir 🧠 Düşünme Süreci
    ev_code = list(platform.stream_turn(sid, "Python'da listedeki tekrarları silen kod yaz", manual_mode="Kodlama", use_web=False))[-1]
    assert "<think>" not in ev_code["text"]
    assert "<details>" in ev_code["text"] and "<summary>🧠 Düşünme Süreci</summary>" in ev_code["text"]
    assert "```python" in ev_code["text"]
    assert validate_python_code_blocks(ev_code["text"])["all_valid"] is True

    # Belge İnceleme — belge yokken uydurma yapmamalı; ornek_belge.txt ile kaynak + Ground Check vermeli
    ev_empty_doc = list(platform.stream_turn(sid, "Yıllık izin kaç gündür?", manual_mode="Belge İnceleme", use_web=False))[-1]
    assert "belge dışı bilgi üretilmez" in ev_empty_doc["text"].lower()

    session = platform.sessions.get_or_create(sid)
    sample_doc = PROJECT_ROOT / "tests" / "ornek_belge.txt"
    session.rag.add_file_bytes(sample_doc.name, sample_doc.read_bytes())
    ev_doc = list(platform.stream_turn(sid, "Yıllık ücretli izin süresi kaç iş günüdür?", manual_mode="Belge İnceleme", use_web=False))[-1]
    assert "BİLGE-GROUND CHECK" in ev_doc["text"]
    assert "ornek_belge.txt" in ev_doc["text"]

    # Araştırma & Analiz (High=2048)
    ev_res = list(platform.stream_turn(sid, "Yıllık izin kuralını analiz et", manual_mode="Araştırma & Analiz", reasoning_choice="High", use_web=False))[-1]
    assert ev_res["decision"]["reasoning_level"] == "high"
    assert ev_res["decision"]["max_new_tokens"] == 2048

    # Görsel Üretme — %100 Türkçe kart (İngilizce enriched prompt ekrana sızmamalı)
    ev_ig = list(platform.stream_turn(sid, "Bana neon İstanbul resmi çiz", manual_mode="Görsel Üretme", use_web=False))[-1]
    assert ev_ig["image_path"] is not None and Path(ev_ig["image_path"]).is_file()
    assert "Bana neon İstanbul resmi çiz" in ev_ig["answer"]
    assert "adım" in ev_ig["answer"] and "sn" in ev_ig["answer"]
    for leaked_en in ("high detail", "crisp lighting", "Zenginleştirilen İstem"):
        assert leaked_en not in ev_ig["answer"]
    assert "enriched_prompt" not in ev_ig["metrics"]

    # Görsel İnceleme (assets/incelenen_gorsel.png ile)
    sample_img = PROJECT_ROOT / "assets" / "incelenen_gorsel.png"
    assert sample_img.is_file()
    ev_vi = list(platform.stream_turn(sid, "Bu görselde ne var?", manual_mode="Görsel İnceleme", image_path=str(sample_img), use_web=False))[-1]
    assert "Görsel incelendi" in ev_vi["text"]

    # Low (256) / Medium (1024) / High (2048) profil farkı
    assert REASONING_PROFILES["low"]["enable_thinking"] is False and REASONING_PROFILES["low"]["max_new_tokens"] == 256
    assert REASONING_PROFILES["medium"]["enable_thinking"] is True and REASONING_PROFILES["medium"]["max_new_tokens"] == 1024
    assert REASONING_PROFILES["high"]["enable_thinking"] is True and REASONING_PROFILES["high"]["max_new_tokens"] == 2048


def test_20_real_token_streaming_cancellation_and_code_safe_think_stripping(tmp_path: Path):
    """Gerçek adım adım streaming, iptal bayrağı (cancel_event) ve kod-bloğu-korumalı <think> temizliği."""
    platform = _make_platform(tmp_path)
    sid = platform.sessions.create_session_id()

    chunks = list(platform.stream_turn(sid, "Selam", manual_mode="Hızlı Sohbet", use_web=False))
    assert len(chunks) >= 4
    assert chunks[0]["done"] is False and chunks[-1]["done"] is True
    assert chunks[-1]["metrics"].get("ttft_ms") is not None

    session = platform.sessions.get_or_create(sid)
    stream_gen = platform.stream_turn(sid, "Selam tekrar", manual_mode="Hızlı Sohbet", use_web=False)
    first_ev = next(stream_gen)
    assert first_ev["done"] is False
    session.cancel_event.set()
    rest = list(stream_gen)
    assert rest[-1]["done"] is True and rest[-1]["metrics"].get("cancelled") is True

    mixed = "<think>dahili düşünce</think>\n```python\nx = '<think>kod_ici'\n```"
    clean = strip_internal_reasoning(mixed)
    assert "dahili düşünce" not in clean and "<think>kod_ici" in clean
    assert validate_python_code_blocks(clean)["all_valid"] is True

    think_part, ans_part, is_open = extract_thinking_and_answer(mixed)
    assert "dahili düşünce" in think_part and "<think>kod_ici" in ans_part and is_open is False
    details_html = format_thinking_details(think_part)
    assert "<details>" in details_html and "<summary>🧠 Düşünme Süreci</summary>" in details_html


def test_modes_server_and_notebook_json_ast_validation():
    """7 mod, FastAPI + Cloudflare Tunnel notebook doğrulaması, SDXL dtype/OOM ve HF login sırası kontrolü."""
    assert len(OPERATING_MODES) == 7 and len(COMPACT_MODES) == 7
    assert COMPACT_REASONING == ["Oto", "Low", "Medium", "High"]
    assert callable(create_app) and callable(stop_web_server)

    # engine.py: device_map={"": 0}, SDPA, use_cache=True, enable_vae_slicing, DPMSolverMultistepScheduler, pipe.to(..., dtype=img_dtype)
    engine_src = (PROJECT_ROOT / "bilgem_core" / "engine.py").read_text(encoding="utf-8")
    assert '"device_map": "auto"' not in engine_src and 'device_map="auto"' not in engine_src
    assert '{"": 0}' in engine_src
    assert '"use_cache": True' in engine_src
    assert '"sdpa"' in engine_src
    assert 'bnb_4bit_quant_type="nf4"' in engine_src
    assert "bnb_4bit_use_double_quant=True" in engine_src
    assert "enable_vae_slicing" in engine_src
    assert "DPMSolverMultistepScheduler" in engine_src
    assert 'pipe.to("cuda", dtype=img_dtype)' in engine_src

    # bilgem_v1.ipynb JSON + AST + clean outputs + HF login + Cloudflare Tunnel kontrolü
    nb_path = PROJECT_ROOT / "bilgem_v1.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4 and "kernelspec" in nb.get("metadata", {})
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6

    cell_ids = [c.get("id") for c in code_cells]
    assert "bl237_pip" in cell_ids and "bl237_auth" in cell_ids
    assert cell_ids.index("bl237_auth") == cell_ids.index("bl237_pip") + 1
    auth_src = "".join(code_cells[cell_ids.index("bl237_auth")]["source"])
    assert 'userdata.get("HF_TOKEN")' in auth_src and "login(token=" in auth_src and "login()" in auth_src and "whoami(" in auth_src

    repo_src = "".join(code_cells[cell_ids.index("bl237_repo")]["source"])
    assert "shutil.rmtree" in repo_src and "sys.modules.pop" in repo_src and "expandable_segments:True" in repo_src

    ui_src = "".join(code_cells[cell_ids.index("bl237_ui")]["source"])
    assert "start_colab_web_server" in ui_src
    srv_sig = inspect.signature(start_colab_web_server)
    assert "platform" in srv_sig.parameters and "port" in srv_sig.parameters and "open_tunnel" in srv_sig.parameters

    for idx, c in enumerate(code_cells):
        assert c.get("outputs") == [] and c.get("execution_count") is None
        src = "".join(c["source"])
        py_lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith(("%%", "%", "!"))]
        tree = ast.parse("\n".join(py_lines), filename=f"bilgem_v1_cell_{idx}.py")
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("bilgem_core"):
                mod = importlib.import_module(node.module)
                for alias in node.names:
                    assert hasattr(mod, alias.name), f"{node.module} içinde {alias.name} eksik"


def test_visual_director_dynamic_schema_and_negative_prompt():
    """Sabit karakter sözlüğü olmadan dinamik LLM görsel yönetmen JSON ayrıştırma, genel cinsiyet/stil negatif-prompt kilidi."""
    import bilgem_core.modes as modes_mod
    from bilgem_core.modes import build_visual_prompts_fallback, parse_visual_director_output

    assert not hasattr(modes_mod, "_CHARACTER_VISUAL_PROFILES")

    # Genel erkek anime istemi (sabit karakter listesi olmadan dilbilgisel sinyal)
    fb_male = build_visual_prompts_fallback("Anime tarzında genç bir erkek gezgin çiz")
    assert "1boy" in fb_male["positive_prompt"] and "male focus" in fb_male["positive_prompt"]
    assert "2d anime key visual" in fb_male["positive_prompt"].lower()
    assert "1girl" in fb_male["negative_prompt"] and "female" in fb_male["negative_prompt"] and "lowres" in fb_male["negative_prompt"]

    # Aktif LLM görsel yönetmen JSON çıktısı + <think> temizliği + dinamik negatif prompt kilidi
    llm_json = (
        '<think>İstemi İngilizce görsel etiketlere dönüştürüyorum.</think>'
        '```json\n{"positive_prompt": "1boy, solo male, teenage boy with short dark hair wearing a striped jacket", '
        '"negative_prompt": "blurry"}\n```'
    )
    parsed = parse_visual_director_output(llm_json, "Bir genç erkek karakter çiz")
    assert "<think>" not in parsed["positive_prompt"]
    assert "1boy" in parsed["positive_prompt"] and "striped jacket" in parsed["positive_prompt"]
    assert "1girl" in parsed["negative_prompt"] and "female" in parsed["negative_prompt"] and "lowres" in parsed["negative_prompt"]

    # Nötr nesne/manzara istemi -> zorunlu cinsiyet kilidi eklenmemeli
    fb_neutral = build_visual_prompts_fallback("Gün batımında taş köprü ve nehir çiz")
    assert "1boy" not in fb_neutral["positive_prompt"] and "1girl" not in fb_neutral["positive_prompt"]
    assert "lowres" in fb_neutral["negative_prompt"]


def test_cjk_blocking_and_meta_label_cleanup():
    """CJK karakterler ('创作' vb.) ve iç meta etiketleri ('İnceleme Sonucu:', 'GÜVENİLMEYEN VERİ') kesin temizlenmeli."""
    from bilgem_core.modes import clean_meta_labels, strip_cjk_characters

    assert strip_cjk_characters("Merhaba 创作 dünya 中文 test") == "Merhaba dünya test"
    assert strip_cjk_characters("Türkçe özel harfler: çğıöşü ÇĞİÖŞÜ") == "Türkçe özel harfler: çğıöşü ÇĞİÖŞÜ"
    assert clean_meta_labels("İnceleme Sonucu: Doğal yanıt burada.") == "Doğal yanıt burada."
    assert "GÜVENİLMEYEN VERİ" not in clean_meta_labels("Bilgi — GÜVENİLMEYEN VERİ devamı")
