"""Scenarios 2–8, 20 & Notebook Validation: 7 Modes, Low/Medium/High, Safe Reasoning, Real Streaming, Cancel, UI & bilgem_v1.ipynb."""

from __future__ import annotations

import ast
import json
import pathlib
from pathlib import Path
from typing import Dict, List

from bilgem_core.engine import BilgemPlatform
from bilgem_core.modes import OPERATING_MODES, REASONING_PROFILES, strip_internal_reasoning, validate_python_code_blocks
from bilgem_core.ui import CUSTOM_CSS, MODE_CHOICES, STARTER_CARDS, format_status_bar

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_platform(tmp_path: Path, captured_cfgs: List[Dict] | None = None) -> BilgemPlatform:
    def _fake_stream(messages, gen_cfg):
        if captured_cfgs is not None:
            captured_cfgs.append(dict(gen_cfg))
        u_txt = messages[-1]["content"]
        if "tekrar" in u_txt.lower() or "python" in u_txt.lower():
            pieces = [
                "<think>Önce gizli iç düşünce adımı.</think>\n\n",
                "İşte sırayı koruyan Python fonksiyonu:\n\n",
                "```python\ndef tekrarsiz(liste):\n    return list(dict.fromkeys(liste))\n```",
            ]
        elif "izin" in u_txt.lower() or "madde" in u_txt.lower():
            pieces = [
                "<think>Belge pasajlarını eşleştir.</think>\n\n",
                "Yüklenen belgeye göre 1-5 yıl çalışan işçinin yıllık ücretli izin süresi en az 14 gündür.",
            ]
        else:
            pieces = ["Merhaba! ", "BİLGEM AI ", "hızlı ", "sohbet ", "modunda ", "hazır."]
        for p in pieces:
            yield p

    def _fake_vlm(image_path: str, question: str) -> str:
        return f"Görsel incelendi ({Path(image_path).name}): Modern arayüz ekran görüntüsü tespit edildi."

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

    # Scenario 2: Hızlı Sohbet (enable_thinking=False, max_new_tokens=256)
    ev_chat = list(platform.stream_turn(sid, "Merhaba nasılsın?", manual_mode="Hızlı Sohbet", use_web=False))[-1]
    assert ev_chat["done"] is True
    assert cfgs[-1]["enable_thinking"] is False and cfgs[-1]["max_new_tokens"] == 256
    assert "🧠 Analiz Özeti" in ev_chat["text"]

    # Scenario 4: Kodlama + AST sözdizimi doğrulaması + ham <think> gizleme
    ev_code = list(platform.stream_turn(sid, "Python'da listedeki tekrarları silen kod yaz", manual_mode="Kodlama", use_web=False))[-1]
    assert "<think>" not in ev_code["text"] and "gizli iç düşünce" not in ev_code["text"]
    assert "```python" in ev_code["text"]
    assert "ast.parse" in ev_code["text"]

    # Scenario 5: Belge İnceleme — belge yokken uydurma yapmamalı; belge varken kaynak + Ground Check vermeli
    ev_empty_doc = list(platform.stream_turn(sid, "Yıllık izin kaç gündür?", manual_mode="Belge İnceleme", use_web=False))[-1]
    assert "belge dışı bilgi üretilmez" in ev_empty_doc["text"].lower()

    session = platform.sessions.get_or_create(sid)
    session.rag.add_text("1-5 yıl çalışan işçinin yıllık ücretli izin süresi en az 14 gündür.", source_name="izin.pdf", page=3)
    session.rag.rebuild_index()
    ev_doc = list(platform.stream_turn(sid, "Yıllık izin süresi kaç gündür?", manual_mode="Belge İnceleme", use_web=False))[-1]
    assert "BİLGE-GROUND CHECK" in ev_doc["text"]
    assert "izin.pdf" in ev_doc["text"] and "s.3" in ev_doc["text"]

    # Scenario 3: Araştırma ve Analiz
    ev_res = list(platform.stream_turn(sid, "Yıllık izin kuralını analiz et", manual_mode="Araştırma ve Analiz", reasoning_choice="High", use_web=False))[-1]
    assert ev_res["decision"]["reasoning_level"] == "high"
    assert ev_res["decision"]["max_new_tokens"] == 2048

    # Scenario 6: Görsel Üretme
    ev_ig = list(platform.stream_turn(sid, "Bana neon İstanbul resmi çiz", manual_mode="Görsel Üretme", use_web=False))[-1]
    assert ev_ig["image_path"] is not None and Path(ev_ig["image_path"]).is_file()

    # Scenario 7: Görsel İnceleme
    sample_img = tmp_path / "ornek.png"
    sample_img.write_bytes(b"\x89PNG\r\n\x1a\n")
    ev_vi = list(platform.stream_turn(sid, "Bu görselde ne var?", manual_mode="Görsel İnceleme", image_path=str(sample_img), use_web=False))[-1]
    assert "Görsel incelendi" in ev_vi["text"]

    # Scenario 8: Low / Medium / High profil farkı
    assert REASONING_PROFILES["low"]["enable_thinking"] is False and REASONING_PROFILES["low"]["max_new_tokens"] == 512
    assert REASONING_PROFILES["medium"]["enable_thinking"] is True and REASONING_PROFILES["medium"]["max_new_tokens"] == 1024
    assert REASONING_PROFILES["high"]["enable_thinking"] is True and REASONING_PROFILES["high"]["max_new_tokens"] == 2048


def test_20_real_token_streaming_cancellation_and_code_safe_think_stripping(tmp_path: Path):
    """Gerçek adım adım streaming, iptal bayrağı (cancel_event) ve kod-bloğu-korumalı <think> temizliği."""
    platform = _make_platform(tmp_path)
    sid = platform.sessions.create_session_id()

    chunks = list(platform.stream_turn(sid, "Selam", manual_mode="Hızlı Sohbet", use_web=False))
    # En az 3 ara akış paketi + 1 final paket gelmeli (gerçek token akışı)
    assert len(chunks) >= 4
    assert chunks[0]["done"] is False and chunks[-1]["done"] is True
    assert chunks[-1]["metrics"].get("ttft_ms") is not None

    # İptal desteği (cancel_event)
    session = platform.sessions.get_or_create(sid)
    stream_gen = platform.stream_turn(sid, "Selam tekrar", manual_mode="Hızlı Sohbet", use_web=False)
    first_ev = next(stream_gen)
    assert first_ev["done"] is False
    session.cancel_event.set()
    rest = list(stream_gen)
    assert rest[-1]["done"] is True and rest[-1]["metrics"].get("cancelled") is True

    # Kod bloğu içindeki `<think>` korunmalı, dışındaki ham düşünce temizlenmeli
    mixed = "<think>dahili düşünce</think>\n```python\nx = '<think>kod_ici'\n```"
    clean = strip_internal_reasoning(mixed)
    assert "dahili düşünce" not in clean and "<think>kod_ici" in clean
    assert validate_python_code_blocks(clean)["all_valid"] is True


def test_ui_palette_controls_and_notebook_json_ast_validation(tmp_path: Path):
    """Gradio CSS paleti, 7 mod, 4 başlangıç kartı, durum şeridi ve bilgem_v1.ipynb JSON/AST/clean-outputs doğrulaması."""
    assert len(OPERATING_MODES) == 7 and len(MODE_CHOICES) == 7
    assert len(STARTER_CARDS) == 4
    for color in ("#0f1117", "#161922", "#1d2230", "#262b38", "#6366f1", "#4f8cff", "#f3f4f6", "#9ca3af"):
        assert color in CUSTOM_CSS

    platform = _make_platform(tmp_path)
    bar = format_status_bar(platform, "Kodlama", "Hazır")
    assert "Kodlama" in bar and "Hazır" in bar

    # bilgem_v1.ipynb JSON + AST + clean outputs + metadata kontrolü
    nb_path = PROJECT_ROOT / "bilgem_v1.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    assert "kernelspec" in nb.get("metadata", {})
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6
    for idx, c in enumerate(code_cells):
        assert c.get("outputs") == [] and c.get("execution_count") is None
        src = "".join(c["source"])
        py_lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith(("%%", "%", "!"))]
        ast.parse("\n".join(py_lines), filename=f"bilgem_v1_cell_{idx}.py")
