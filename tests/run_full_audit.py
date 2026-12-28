"""
BİLGEM AI — 8 Zorunlu Çıkış Kriteri Tam Otonom Doğrulama Betiği (`tests/run_full_audit.py`).

Tüm 8 kriter 0 hata / 0 uyarı ile PASS dönmeden çıkış kodu 0 vermez:
  [1] Sözdizimi & Import (.py dosyaları + bilgem_v1.ipynb AST & import + temiz çıktı)
  [2] FastAPI & Akıcı SSE (/, /api/health, /api/chat, /api/upload, başlıklar, sıfır '...')
  [3] Donanım & Çok-Uzmanlı Mimari (A100_80GB_ULTRA, A100_40GB, L4_PRO, T4_ECO, ALLOC_CONF, device_map)
  [4] Görsel Üretim & Negative Prompt (1boy/solo male, 1girl/female/skirt/dress, guidance>0, DPMSolver, Türkçe UI)
  [5] Türkçe Düşünme & Kapalı Akordeon (TR thinking zorunluluğu, <think> sızıntısız, <details> kapalı)
  [6] Sıfır Çince (CJK) & Sıfır Meta Sızıntısı ([\u4e00-\u9fff] %100 engel, iç etiketler kod & çıktıda 0)
  [7] Kişisel / Tuzak Soru İstisnası (Araştırma modunda bile web=False, low, TR Uzman)
  [8] Saf BİLGEM AI Markası & Standart AI Arayüzü (0 harici model adı, tam özellik doğrulaması)
"""

from __future__ import annotations

import ast
import importlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Callable, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# FastAPI TestClient'in harici StarletteDeprecationWarning uyarısını bastırmadan kendi kodumuzun 0 uyarı vermesini doğrula
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"fastapi\.testclient")


def _parse_sse(raw: str) -> List[Tuple[str, dict]]:
    events: List[Tuple[str, dict]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_type = "chunk"
        data_lines: List[str] = []
        for ln in block.splitlines():
            if ln.startswith("event:"):
                ev_type = ln[6:].strip()
            elif ln.startswith("data:"):
                data_lines.append(ln[5:].strip())
        if data_lines:
            events.append((ev_type, json.loads("\n".join(data_lines))))
    return events


def criterion_1_syntax_and_imports() -> str:
    py_files = sorted(
        p for p in ROOT.rglob("*.py")
        if ".venv" not in p.parts and ".git" not in p.parts and "__pycache__" not in p.parts
    )
    assert py_files, "Hiç .py dosyası bulunamadı"
    for p in py_files:
        src = p.read_text(encoding="utf-8")
        ast.parse(src, filename=str(p))

    core_modules = [
        "bilgem_core",
        "bilgem_core.schemas",
        "bilgem_core.hardware",
        "bilgem_core.tools",
        "bilgem_core.router",
        "bilgem_core.rag",
        "bilgem_core.ground_check",
        "bilgem_core.modes",
        "bilgem_core.session",
        "bilgem_core.engine",
        "bilgem_core.server",
    ]
    for mod_name in core_modules:
        importlib.import_module(mod_name)

    nb_path = ROOT / "bilgem_v1.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    assert len(code_cells) >= 6, "bilgem_v1.ipynb kod hücresi eksik"
    for idx, cell in enumerate(code_cells):
        assert cell.get("outputs") == [], f"Hücre #{idx} çıktısı temiz değil"
        assert cell.get("execution_count") is None, f"Hücre #{idx} execution_count null değil"
        raw_src = "".join(cell.get("source", []))
        py_lines = [ln for ln in raw_src.splitlines() if not ln.lstrip().startswith(("%%", "%", "!"))]
        tree = ast.parse("\n".join(py_lines), filename=f"bilgem_v1_cell_{idx}.py")
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("bilgem_core"):
                mod = importlib.import_module(node.module)
                for alias in node.names:
                    assert hasattr(mod, alias.name), f"{node.module}.{alias.name} eksik"

    return f"{len(py_files)} .py dosyası, {len(core_modules)} modül ve {len(code_cells)} notebook hücresi temiz"


def criterion_2_fastapi_and_smooth_sse() -> str:
    from fastapi.testclient import TestClient
    from PIL import Image
    from bilgem_core.engine import BilgemPlatform
    from bilgem_core.server import create_app

    def _fake_stream(messages, gen_cfg):
        for piece in ("Merhaba! ", "Akıcı ", "SSE ", "çalışıyor."):
            yield piece

    with tempfile.TemporaryDirectory() as tmp:
        plat = BilgemPlatform(llm_stream_override=_fake_stream, output_root=Path(tmp))
        client = TestClient(create_app(plat))

        assert client.get("/").status_code == 200
        rh = client.get("/api/health")
        assert rh.status_code == 200 and rh.json()["status"] == "ready" and rh.json()["ok"] is True

        sid = client.post("/api/session").json()["session_id"]

        # /api/upload (belge + görsel)
        buf = io.BytesIO()
        Image.new("RGB", (24, 24), color=(200, 125, 85)).save(buf, format="PNG")
        ru = client.post(
            "/api/upload",
            data={"session_id": sid},
            files=[
                ("files", ("not.txt", "Test belge içeriği burada yer alır.".encode("utf-8"), "text/plain")),
                ("files", ("resim.png", buf.getvalue(), "image/png")),
            ],
        )
        assert ru.status_code == 200 and len(ru.json()["documents"]) == 1 and len(ru.json()["images"]) == 1

        # /api/chat SSE + başlıklar
        rc = client.post(
            "/api/chat",
            json={"session_id": sid, "message": "Selam", "mode": "Hızlı Sohbet", "reasoning": "Low", "use_web": False},
        )
        assert rc.status_code == 200
        assert rc.headers.get("x-accel-buffering") == "no", f"X-Accel-Buffering eksik: {rc.headers}"
        assert rc.headers.get("cache-control") == "no-cache", f"Cache-Control eksik: {rc.headers}"
        evs = _parse_sse(rc.text)
        assert len(evs) >= 2 and evs[-1][0] == "done"
        assert "Akıcı SSE çalışıyor." in evs[-1][1]["answer"]

        # Frontend typing indicator DOM'dan tamamen silinmeli (asla '...' kalmamalı)
        app_js = (ROOT / "bilgem_core" / "web" / "app.js").read_text(encoding="utf-8")
        styles_css = (ROOT / "bilgem_core" / "web" / "styles.css").read_text(encoding="utf-8")
        assert "removeTypingIndicator" in app_js and "removeChild(slot.typingEl)" in app_js
        assert "[hidden] { display: none !important; }" in styles_css

    return "/, /api/health, /api/upload, /api/chat SSE (X-Accel-Buffering: no, Cache-Control: no-cache) ve DOM '...' temizliği doğrulandı"


def criterion_3_hardware_and_multi_expert() -> str:
    import bilgem_core  # noqa: F401
    from bilgem_core.engine import BilgemPlatform
    from bilgem_core.hardware import HardwareManager
    from bilgem_core.schemas import HardwareInfo

    assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True", (
        f"PYTORCH_CUDA_ALLOC_CONF ayarlı değil: {os.environ.get('PYTORCH_CUDA_ALLOC_CONF')!r}"
    )

    engine_src = (ROOT / "bilgem_core" / "engine.py").read_text(encoding="utf-8")
    assert '{"": 0}' in engine_src and 'device_map="auto"' not in engine_src and '"device_map": "auto"' not in engine_src

    def _hw(name: str, vram: float, bf16: bool = True) -> HardwareInfo:
        return HardwareInfo(
            gpu_name=name, cuda_available=True, total_vram_gb=vram, free_vram_gb=vram - 1.0, used_vram_gb=1.0,
            cuda_version="12.4", pytorch_version="2.5.0", compute_capability=(8, 0),
            bf16_supported=bf16, tf32_enabled=True, system_ram_gb=64.0, available_ram_gb=48.0, os_name="Linux",
        )

    p80 = HardwareManager(_hw("NVIDIA A100-SXM4-80GB", 79.2)).get_hardware_profile()
    p40 = HardwareManager(_hw("NVIDIA A100-SXM4-40GB", 39.6)).get_hardware_profile()
    pl4 = HardwareManager(_hw("NVIDIA L4", 22.5)).get_hardware_profile()
    pt4 = HardwareManager(_hw("Tesla T4", 14.7, bf16=False)).get_hardware_profile()

    assert p80.tier == "A100_80GB_ULTRA" and p80.warm_preload_experts is True
    assert p80.llm_model_id == "unsloth/Qwen3-32B-bnb-4bit"
    assert p80.tr_specialist_model_id == "Trendyol/Trendyol-LLM-8B-T1" and p80.tr_specialist_load_in_4bit is False
    assert p80.vlm_model_id == "Qwen/Qwen2-VL-7B-Instruct"
    assert p40.tier == "A100_40GB" and p40.llm_model_id == "unsloth/Qwen3-32B-bnb-4bit"
    assert pl4.tier == "L4_PRO" and pl4.llm_model_id == "unsloth/Qwen3-14B-bnb-4bit"
    assert pt4.tier == "T4_ECO" and pt4.llm_model_id in ("merterbak/Kivilcim-Bilge-9B-Instruct-TR-GGUF", "unsloth/Qwen3-8B-bnb-4bit")
    assert pt4.vlm_supported is False and pt4.image_gen_supported is False

    plat80 = BilgemPlatform(hardware_manager=HardwareManager(_hw("NVIDIA A100-SXM4-80GB", 79.2)))
    dec_code = plat80.router.route("Python binary search yaz", manual_mode="Kodlama")
    assert plat80.select_llm_expert(dec_code, "Kodlama", "Python binary search yaz") == ("llm", "unsloth/Qwen3-32B-bnb-4bit")
    dec_chat = plat80.router.route("selam", manual_mode="Hızlı Sohbet")
    assert plat80.select_llm_expert(dec_chat, "Hızlı Sohbet", "selam") == ("tr_llm", "Trendyol/Trendyol-LLM-8B-T1")

    return "A100_80GB_ULTRA (32B+TR8B+warm VLM/SDXL), A100_40GB, L4_PRO, T4_ECO, ALLOC_CONF & device_map={'': 0} doğrulandı"


def criterion_4_image_gen_and_negative_prompt() -> str:
    from PIL import Image
    from bilgem_core.engine import BilgemPlatform
    from bilgem_core.hardware import HardwareManager
    from bilgem_core.modes import build_visual_prompts_fallback, parse_visual_director_output
    from bilgem_core.schemas import HardwareInfo

    def _hw(name: str, vram: float, bf16: bool = True) -> HardwareInfo:
        return HardwareInfo(
            gpu_name=name, cuda_available=True, total_vram_gb=vram, free_vram_gb=vram - 1.0, used_vram_gb=1.0,
            cuda_version="12.4", pytorch_version="2.5.0", compute_capability=(8, 0),
            bf16_supported=bf16, tf32_enabled=True, system_ram_gb=64.0, available_ram_gb=48.0, os_name="Linux",
        )

    # Donanım bazlı SDXL modeli ve guidance_scale > 0 (negative_prompt aktif!)
    p80 = HardwareManager(_hw("NVIDIA A100-SXM4-80GB", 79.2)).get_hardware_profile()
    p40 = HardwareManager(_hw("NVIDIA A100-SXM4-40GB", 39.6)).get_hardware_profile()
    pl4 = HardwareManager(_hw("NVIDIA L4", 22.5)).get_hardware_profile()
    pt4 = HardwareManager(_hw("Tesla T4", 14.7, bf16=False)).get_hardware_profile()

    assert p80.image_gen_supported is True and p80.image_gen_model_id == "stabilityai/stable-diffusion-xl-base-1.0" and p80.image_gen_guidance == 6.5
    assert p40.image_gen_supported is True and p40.image_gen_model_id == "stabilityai/stable-diffusion-xl-base-1.0" and p40.image_gen_guidance == 6.5
    assert pl4.image_gen_supported is True and pl4.image_gen_model_id == "stabilityai/sdxl-turbo" and pl4.image_gen_guidance == 1.5
    assert pt4.image_gen_supported is False and pt4.image_gen_model_id is None

    engine_src = (ROOT / "bilgem_core" / "engine.py").read_text(encoding="utf-8")
    assert "DPMSolverMultistepScheduler" in engine_src
    assert 'pipe_kwargs["negative_prompt"]' in engine_src

    # Sabit karakter sözlüğü kaldırılmış olmalı; genel cinsiyet/stil negatif-prompt kilidi dinamik çalışmalı
    import bilgem_core.modes as modes_mod
    assert not hasattr(modes_mod, "_CHARACTER_VISUAL_PROFILES"), "_CHARACTER_VISUAL_PROFILES hâlâ duruyor!"

    male_anime = build_visual_prompts_fallback("Anime tarzında genç bir erkek gezgin çiz")
    pos_low = male_anime["positive_prompt"].lower()
    neg_low = male_anime["negative_prompt"].lower()
    assert "1boy" in pos_low and "solo male" in pos_low, f"Eksik positive: {male_anime['positive_prompt']}"
    for req_neg in ("1girl", "female", "skirt", "dress"):
        assert req_neg in neg_low, f"Eksik negative ({req_neg}): {male_anime['negative_prompt']}"

    # Dinamik LLM JSON çıktı ayrıştırma + cinsiyet/stil koruması
    parsed = parse_visual_director_output(
        '{"positive_prompt": "2D anime key visual of a teenage boy with black hair in a dark jacket", "negative_prompt": "blurry"}',
        "Genç bir anime karakteri çiz",
    )
    assert "1boy" in parsed["positive_prompt"].lower() and "solo male" in parsed["positive_prompt"].lower()
    for req_neg in ("1girl", "female", "skirt", "dress", "photorealistic"):
        assert req_neg in parsed["negative_prompt"].lower()

    # Arayüzde yalnızca kullanıcının Türkçe istemi görünmeli
    with tempfile.TemporaryDirectory() as tmp:
        def _fake_img(prompt_en: str, out_dir: Path) -> str:
            f = out_dir / "gen_test.png"
            Image.new("RGB", (16, 16), color=(10, 20, 30)).save(f)
            return str(f)

        plat = BilgemPlatform(image_gen_override=_fake_img, output_root=Path(tmp))
        sid = plat.sessions.create_session_id()
        ev = list(plat.stream_turn(sid, "Anime tarzında genç bir erkek gezgin çiz", manual_mode="Görsel Üret", use_web=False))[-1]
        assert "Anime tarzında genç bir erkek gezgin çiz" in ev["answer"]
        for secret in ("1boy", "solo male", "1girl", "cel shaded", "negative_prompt"):
            assert secret not in ev["answer"].lower(), f"İngilizce görsel prompt arayüze sızdı: {secret}"

    return "Sabit sözlük yok; dinamik LLM görsel yönetmen şema/cinsiyet/stil negatif-prompt kilidi, A100 sdxl-base 6.5/DPMSolver, L4/T4 1.5 ve saf TR UI doğrulandı"


def criterion_5_turkish_thinking_and_closed_accordion() -> str:
    from bilgem_core.engine import BilgemPlatform
    from bilgem_core.modes import build_system_prompt, format_thinking_details

    sp = build_system_prompt("research_analysis", mode_name="Araştırma", reasoning_level="high")
    assert "Türkçe düşün" in sp, f"Sistem promptunda Türkçe düşünme zorunluluğu eksik: {sp}"

    # <details> asla varsayılan açık ('<details open>') olmamalı
    d_live = format_thinking_details("İç analiz adımları", in_progress=True)
    d_done = format_thinking_details("İç analiz adımları", in_progress=False)
    assert "<details open" not in d_live.lower() and "<details open" not in d_done.lower()

    app_js = (ROOT / "bilgem_core" / "web" / "app.js").read_text(encoding="utf-8")
    index_html = (ROOT / "bilgem_core" / "web" / "index.html").read_text(encoding="utf-8")
    assert "thinkBox.open = true" not in app_js, "app.js içinde thinkBox.open = true bulundu!"
    assert "<details open" not in index_html.lower(), "index.html içinde açık details bulundu!"

    # Streaming sırasında <think> ana yanıta asla sızmamalı
    def _think_stream(messages, gen_cfg):
        yield "<think>Önce Türkçe olarak sorunu analiz ediyorum."
        yield " Adımları kontrol ettim.</think>\n\n"
        yield "Temiz nihai Türkçe yanıt."

    with tempfile.TemporaryDirectory() as tmp:
        plat = BilgemPlatform(llm_stream_override=_think_stream, output_root=Path(tmp))
        sid = plat.sessions.create_session_id()
        evs = list(plat.stream_turn(sid, "Mimari karşılaştırma yap", manual_mode="Araştırma", reasoning_choice="High", use_web=False))
        for ev in evs:
            ans = ev.get("answer", "")
            assert "<think>" not in ans and "</think>" not in ans and "sorunu analiz ediyorum" not in ans
        assert "Temiz nihai Türkçe yanıt." in evs[-1]["answer"]
        assert "sorunu analiz ediyorum" in evs[-1]["thinking"]

    return "Türkçe düşünme zorunluluğu, sızıntısız <think> ayrımı ve varsayılan kapalı <details> akordeonu doğrulandı"


def criterion_6_zero_cjk_and_zero_meta_leakage() -> str:
    from bilgem_core.engine import BilgemPlatform
    from bilgem_core.modes import strip_cjk_characters

    # CJK engelleyici %100 temizlik
    assert strip_cjk_characters("Merhaba 创作 dünya 中文测试 漢字") == "Merhaba dünya "
    assert re.search(r"[\u4e00-\u9fff]", strip_cjk_characters("Test 创作文字 Türkçe çğıöşü")) is None

    # Kod tabanında (bilgem_core/) yasaklı iç meta etiketler SIFIR olmalı
    forbidden_meta = ("GÜVENİLMEYEN VERİ", "reliability score", "untrustworthy", "İnceleme Sonucu:")
    for p in sorted((ROOT / "bilgem_core").rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        content = p.read_text(encoding="utf-8")
        low = content.lower()
        for bad in forbidden_meta:
            assert bad.lower() not in low, f"{p.relative_to(ROOT)} içinde yasaklı iç etiket bulundu: {bad!r}"

    # Canlı akışta model CJK veya meta etiket üretse bile çıktıda sıfır sızıntı
    def _leaky_llm(messages, gen_cfg):
        yield "İnceleme Sonucu: Merhaba 创作 doğal Türkçe yanıt."

    with tempfile.TemporaryDirectory() as tmp:
        plat = BilgemPlatform(llm_stream_override=_leaky_llm, output_root=Path(tmp))
        sid = plat.sessions.create_session_id()
        done_ev = list(plat.stream_turn(sid, "Kısa bilgi ver", manual_mode="Hızlı Sohbet", use_web=False))[-1]
        ans = done_ev["answer"]
        assert re.search(r"[\u4e00-\u9fff]", ans) is None, f"CJK sızdı: {ans}"
        assert "inceleme sonucu" not in ans.lower(), f"Meta etiket sızdı: {ans}"

    return "CJK %100 engeli ve bilgem_core/ + çıktılarda 0 iç meta etiketi doğrulandı"


def criterion_7_personal_and_trick_override() -> str:
    from unittest import mock
    from bilgem_core.engine import BilgemPlatform
    from bilgem_core.hardware import HardwareManager
    from bilgem_core.schemas import HardwareInfo

    a100_80 = HardwareInfo(
        gpu_name="NVIDIA A100-SXM4-80GB", cuda_available=True, total_vram_gb=79.2, free_vram_gb=78.0, used_vram_gb=1.2,
        cuda_version="12.4", pytorch_version="2.5.0", compute_capability=(8, 0),
        bf16_supported=True, tf32_enabled=True, system_ram_gb=80.0, available_ram_gb=64.0, os_name="Linux",
    )

    captured_cfgs = []
    def _fake_tr(messages, gen_cfg):
        captured_cfgs.append(dict(gen_cfg))
        yield "Sen bu sohbeti benimle paylaşan kullanıcısın; adını söylersen memnuniyetle hatırlarım!"

    with tempfile.TemporaryDirectory() as tmp:
        plat = BilgemPlatform(
            hardware_manager=HardwareManager(a100_80),
            llm_stream_override=_fake_tr,
            output_root=Path(tmp),
        )
        sid = plat.sessions.create_session_id()
        with mock.patch.object(plat.web_tool, "search", side_effect=AssertionError("Web araması tetiklenmemeli!")):
            for q in ("ben kimim", "adım ne", "selam"):
                ev = list(plat.stream_turn(sid, q, manual_mode="Araştırma", reasoning_choice="High", use_web=True))[-1]
                assert ev["done"] is True
                assert ev["sources"] == []
                assert captured_cfgs[-1]["enable_thinking"] is False
                assert captured_cfgs[-1]["expert_slot"] == "tr_llm"
                assert captured_cfgs[-1]["expert_model_id"] == "Trendyol/Trendyol-LLM-8B-T1"

    return "Araştırma modunda 'ben kimim', 'adım ne', 'selam' için web=False, thinking=False ve TR Uzman doğrulandı"


def criterion_8_pure_brand_and_modern_ui() -> str:
    from fastapi.testclient import TestClient
    from bilgem_core.engine import BilgemPlatform
    from bilgem_core.server import create_app

    html = (ROOT / "bilgem_core" / "web" / "index.html").read_text(encoding="utf-8")
    css = (ROOT / "bilgem_core" / "web" / "styles.css").read_text(encoding="utf-8")
    js = (ROOT / "bilgem_core" / "web" / "app.js").read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmp:
        client = TestClient(create_app(BilgemPlatform(output_root=Path(tmp))))
        health_json = json.dumps(client.get("/api/health").json(), ensure_ascii=False)

    combined = "\n".join([html, css, js, health_json]).lower()
    for bad in ("qwen", "sdxl", "unsloth", "trendyol"):
        assert bad not in combined, f"Frontend/health içinde yasaklı harici marka sızıntısı: {bad!r}"

    # Tüm standart modern AI özellikleri HTML & JS'te mevcut ve kablolu olmalı
    assert 'data-theme="copper"' in html
    assert "Pro Bakır" in html and "Gece Safiri" in html and "Zümrüt Koyu" in html and "Minimal Açık" in html
    for dom_id in re.findall(r'\$\("([a-z0-9\-]+)"\)', js):
        assert f'id="{dom_id}"' in html, f"Eksik DOM id: {dom_id}"

    required_js_features = (
        "chat-sidebar",
        "chat-history-list",
        "AudioContext",
        "Notification",
        "pref-temperature",
        "pref-custom-instructions",
        "tone-group",
        "export-md-btn",
        "export-json-btn",
        "speechSynthesis",
        "SpeechRecognition",
        "regenerateFromIndex",
        "startInlineEditUserMessage",
    )
    for feat in required_js_features:
        assert feat in js or feat in html, f"Eksik UI özelliği: {feat}"

    # Node varsa gerçek JS sözdizimi doğrulaması
    node_bin = None
    for cand in ("node", "node.exe"):
        try:
            r = subprocess.run([cand, "--check", str(ROOT / "bilgem_core" / "web" / "app.js")], capture_output=True, text=True)
            if r.returncode == 0:
                node_bin = cand
                break
            raise AssertionError(f"JS sözdizimi hatası: {r.stderr}")
        except FileNotFoundError:
            continue

    return f"Saf BİLGEM AI markası (0 harici isim), tam modern UI & Ayarlar ve JS check ({node_bin or 'static'}) doğrulandı"


CRITERIA: List[Tuple[str, Callable[[], str]]] = [
    ("KRİTER 1 - Sözdizimi & Import", criterion_1_syntax_and_imports),
    ("KRİTER 2 - FastAPI & Akıcı SSE", criterion_2_fastapi_and_smooth_sse),
    ("KRİTER 3 - Donanım & Çok-Uzmanlı Mimari", criterion_3_hardware_and_multi_expert),
    ("KRİTER 4 - Görsel Üretim & Negative Prompt", criterion_4_image_gen_and_negative_prompt),
    ("KRİTER 5 - Türkçe Düşünme & Kapalı Akordeon", criterion_5_turkish_thinking_and_closed_accordion),
    ("KRİTER 6 - Sıfır Çince (CJK) & Sıfır Meta Sızıntısı", criterion_6_zero_cjk_and_zero_meta_leakage),
    ("KRİTER 7 - Kişisel / Tuzak Soru İstisnası", criterion_7_personal_and_trick_override),
    ("KRİTER 8 - Saf BİLGEM AI Markası & Standart AI Arayüzü", criterion_8_pure_brand_and_modern_ui),
]


def main() -> int:
    passed = 0
    failed = 0
    print("=" * 72)
    print("BİLGEM AI — 8 ZORUNLU ÇIKIŞ KRİTERİ OTONOM DENETİM RAPORU")
    print("=" * 72)
    for title, fn in CRITERIA:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"fastapi\.testclient")
                detail = fn()
            user_warns = [w for w in caught if "starlette" not in str(w.message).lower() and "httpx" not in str(w.message).lower()]
            if user_warns:
                raise AssertionError(f"Beklenmeyen uyarılar: {[str(w.message) for w in user_warns]}")
            passed += 1
            print(f"[PASS] {title}\n       -> {detail}")
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {title}\n       -> {type(exc).__name__}: {exc}")
    print("=" * 72)
    print(f"ÖZET: {passed}/{len(CRITERIA)} PASS | {failed} FAIL")
    print("=" * 72)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
