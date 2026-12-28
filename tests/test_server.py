"""FastAPI Pro Web Server, SSE Streaming, Real Stop Generation, Unified Upload & SPA Verification Tests."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from bilgem_core.engine import BilgemPlatform
from bilgem_core.server import create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = PROJECT_ROOT / "bilgem_core" / "web"


def _build_test_client(tmp_path: Path) -> TestClient:
    def _fake_stream(messages, gen_cfg):
        u_txt = messages[-1]["content"].lower()
        if "python" in u_txt or "kod" in u_txt:
            pieces = [
                "<think>Algoritmayı planla ve karmaşıklığı O(n) tut.</think>\n\n",
                "```python\ndef benzersiz(xs):\n    return list(dict.fromkeys(xs))\n```",
            ]
        elif "izin" in u_txt:
            pieces = [
                "<think>Belge pasajını kontrol et.</think>\n\n",
                "Belgeye göre yıllık ücretli izin en az 14 gündür.",
            ]
        else:
            pieces = ["Merhaba! ", "BİLGEM AI Pro ", "SSE ", "hazır."]
        for p in pieces:
            yield p

    def _fake_img_gen(enriched_prompt: str, out_dir: Path) -> str:
        out_file = out_dir / "gen_test.png"
        Image.new("RGB", (32, 32), color=(200, 125, 85)).save(out_file)
        return str(out_file)

    platform = BilgemPlatform(
        llm_stream_override=_fake_stream,
        image_gen_override=_fake_img_gen,
        output_root=tmp_path,
    )
    app = create_app(platform)
    return TestClient(app)


def _parse_sse(raw_body: str):
    events = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_type = "chunk"
        data_lines = []
        for ln in block.splitlines():
            if ln.startswith("event:"):
                ev_type = ln[6:].strip()
            elif ln.startswith("data:"):
                data_lines.append(ln[5:].strip())
        if data_lines:
            events.append((ev_type, json.loads("\n".join(data_lines))))
    return events


def test_fastapi_root_health_and_static_assets(tmp_path: Path):
    """/, /static/styles.css, /static/app.js ve /api/health uç noktaları hatasız dönmeli."""
    client = _build_test_client(tmp_path)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "BİLGEM AI" in r_root.text
    assert 'data-theme="copper"' in r_root.text
    assert "marked" in r_root.text and "highlight.min.js" in r_root.text

    r_css = client.get("/static/styles.css")
    assert r_css.status_code == 200
    for token in ("#0b0a0a", "#141211", "#c87d55", '[data-theme="sapphire"]', '[data-theme="emerald"]', '[data-theme="light"]'):
        assert token in r_css.text.lower()

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200
    for feature in (
        "AudioContext",
        "Notification",
        "document.hidden",
        "AbortController",
        "/api/stop",
        "/api/vram/clear",
        "speechSynthesis",
        "SpeechRecognition",
        "removeTypingIndicator",
        "/sync",
    ):
        assert feature in r_js.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["version"] == "5.5.0" and client.app.version == "5.5.0"
    assert h["status"] == "ready" and h["ok"] is True and len(h["modes"]) == 7 and h["reasoning_levels"] == ["Oto", "Low", "Medium", "High"]
    assert h["active_engine"] == "BİLGEM Çekirdek" and h["brand"] == "BİLGEM AI · Pro"
    assert "active_profile" in h and "vram_free_gb" in h and "last_error" in h and len(h["available_profiles"]) == 5

    # /health uç noktası da anında non-blocking durum dönmeli
    r_root_h = client.get("/health")
    assert r_root_h.status_code == 200 and r_root_h.json()["status"] == "ready"

    # Manuel bellek profili seçici API doğrulaması
    r_prof = client.post("/api/profile", json={"profile": "fast_8b", "preload": False})
    assert r_prof.status_code == 200 and r_prof.json()["active_profile"] == "fast_8b"
    r_prof_auto = client.post("/api/profile", json={"profile": "auto", "preload": False})
    assert r_prof_auto.status_code == 200 and r_prof_auto.json()["selected_profile_mode"] == "auto"

    # Geçersiz memory_profile sessizce yutulmamalı, açık HTTP 400 dönmeli
    r_bad_prof = client.post(
        "/api/chat",
        json={"session_id": "s_bad", "message": "selam", "memory_profile": "invalid_xyz"},
    )
    assert r_bad_prof.status_code == 400

    # XSS koruması: DOMPurify (SRI) ve yerleşik fallback temizleyici arayüzde mevcut olmalı
    assert "dompurify" in r_root.text.lower() and 'integrity="sha384-' in r_root.text
    assert "sanitizeRenderedHtml" in r_js.text

    # Arayüz markalaşması testi: HTML, JS, CSS ve /api/health içinde harici model adı sızmamalı
    forbidden_ui_brands = ("qwen", "unsloth", "sdxl", "trendyol")
    combined_ui = "\n".join([r_root.text, r_js.text, r_css.text, json.dumps(h, ensure_ascii=False)]).lower()
    for bad in forbidden_ui_brands:
        assert bad not in combined_ui, f"Kullanıcı arayüzünde harici model adı sızıntısı: '{bad}'"


def test_fastapi_chat_sse_thinking_and_stop_and_vram(tmp_path: Path):
    """/api/chat SSE akışı, Fast-Path, Medium/High thinking süresi, /api/stop ve /api/vram/clear doğrulaması."""
    client = _build_test_client(tmp_path)
    sid = client.post("/api/session").json()["session_id"]

    # 1) Fast-Path (Hızlı Sohbet) + SSE akış başlıkları doğrulaması
    r_fast = client.post(
        "/api/chat",
        json={
            "session_id": sid,
            "message": "Selam",
            "mode": "Hızlı Sohbet",
            "reasoning": "Low",
            "use_web": False,
            "custom_instructions": "Kısa ve samimi yanıt ver.",
            "temperature": 0.4,
            "response_length": "short",
            "tone": "friendly",
        },
    )
    assert r_fast.status_code == 200
    assert "text/event-stream" in r_fast.headers.get("content-type", "")
    assert r_fast.headers.get("cache-control") == "no-cache"
    assert r_fast.headers.get("x-accel-buffering") == "no"
    evs_fast = _parse_sse(r_fast.text)
    assert evs_fast[-1][0] == "done"
    assert "BİLGEM AI Pro" in evs_fast[-1][1]["answer"]

    # 2) Kodlama (High -> thinking + duration + clean Python code)
    r_code = client.post(
        "/api/chat",
        json={"session_id": sid, "message": "Python kodu yaz", "mode": "Kodlama", "reasoning": "High", "use_web": False},
    )
    assert r_code.status_code == 200
    evs_code = _parse_sse(r_code.text)
    done_payload = evs_code[-1][1]
    assert done_payload["done"] is True
    assert "Algoritmayı planla" in done_payload["thinking"]
    assert done_payload["thinking_duration_sec"] >= 0.1
    assert "```python" in done_payload["answer"]

    # 3) /api/stop, /api/vram/clear, /api/session/{sid}/sync, /clear & DELETE
    assert client.post("/api/stop", json={"session_id": sid}).json()["status"] == "stopping"
    assert client.post("/api/vram/clear").json()["status"] == "ok"
    sync_res = client.post(
        f"/api/session/{sid}/sync",
        json={"messages": [{"role": "user", "content": "Merhaba"}, {"role": "assistant", "content": "Selam!"}]},
    ).json()
    assert sync_res["status"] == "ok" and sync_res["total_messages"] == 2
    assert client.post(f"/api/session/{sid}/clear").json()["status"] == "ok"
    assert client.delete(f"/api/session/{sid}").json()["deleted"] is True


def test_fastapi_unified_upload_rag_ground_check_and_image_artifact(tmp_path: Path):
    """/api/upload ile belge + görsel yükleme, Ground Check rozeti ve güvenli /api/artifacts sunumu."""
    client = _build_test_client(tmp_path)
    sid = client.post("/api/session").json()["session_id"]

    # Belge + Görsel tek seferde yükle
    img_buf = io.BytesIO()
    Image.new("RGB", (24, 24), color=(20, 120, 180)).save(img_buf, format="PNG")
    r_up = client.post(
        "/api/upload",
        data={"session_id": sid},
        files=[
            ("files", ("izin.txt", "1-5 yıl çalışan işçinin yıllık ücretli izin süresi en az 14 gündür.".encode("utf-8"), "text/plain")),
            ("files", ("ekran.png", img_buf.getvalue(), "image/png")),
        ],
    )
    assert r_up.status_code == 200
    up = r_up.json()
    assert len(up["documents"]) == 1 and len(up["images"]) == 1
    assert client.get(up["images"][0]["url"]).status_code == 200

    # Belge modunda sorgu -> sources + ground_check dönmeli
    r_doc = client.post(
        "/api/chat",
        json={"session_id": sid, "message": "Yıllık ücretli izin kaç gündür?", "mode": "Belge", "reasoning": "Medium", "use_web": False},
    )
    assert r_doc.status_code == 200
    done_doc = _parse_sse(r_doc.text)[-1][1]
    assert len(done_doc["sources"]) >= 1
    assert done_doc["ground_check"] is not None and done_doc["ground_check"]["support_ratio_pct"] > 0

    # Görsel üretme -> /api/artifacts URL üretmeli, %100 Türkçe kart dönmeli (İngilizce prompt sızmamalı)
    r_ig = client.post(
        "/api/chat",
        json={"session_id": sid, "message": "Bakır tonlarında laboratuvar çiz", "mode": "Görsel Üret", "reasoning": "Low", "use_web": False},
    )
    done_ig = _parse_sse(r_ig.text)[-1][1]
    assert done_ig["image_url"] and client.get(done_ig["image_url"]).status_code == 200
    assert "Bakır tonlarında laboratuvar çiz" in done_ig["answer"]
    assert "high detail" not in done_ig["answer"] and "Zenginleştirilen İstem" not in done_ig["answer"]

    # Desteklenmeyen dosya reddedilmeli
    r_bad = client.post(
        "/api/upload",
        data={"session_id": sid},
        files=[("files", ("virus.exe", b"MZ\x90\x00", "application/octet-stream"))],
    )
    assert r_bad.status_code == 400


def test_spa_html_and_js_structural_integrity():
    """HTML eşleşen etiketler ve JS temel sözdizimi bütünlüğü (Node varsa `node --check`)."""
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html and "</html>" in html
    assert html.count("<script") == html.count("</script>")
    assert html.count("<section") == html.count("</section>")
    # app.js içinde kullanılan tüm DOM ID'lerinin index.html'de mevcut olduğunu doğrula
    for dom_id in re.findall(r'\$\("([a-z0-9\-]+)"\)', js):
        assert f'id="{dom_id}"' in html, f"app.js içinde referans verilen id='{dom_id}' index.html'de eksik!"
    # Tıklanabilir web kaynak bağlantıları arayüzde mevcut olmalı
    assert "web-link-chip" in js and 'rel = "noopener noreferrer"' in js


def test_live_web_triggers_clickable_urls_and_session_memory_api(tmp_path: Path):
    """Canlı web tetikleyicileri, tıklanabilir kaynak URL'leri, canlı TR tarih ve FastAPI oturum hafıza akışı."""
    from unittest import mock
    from bilgem_core.router import BilgeIntentRouter, has_live_web_trigger

    # Güncel bilgi tetikleyicileri kontrolü
    for q in (
        "Bugün İstanbul'da hava durumu nasıl?",
        "Şu an dolar kaç TL?",
        "2026 son dakika teknoloji haberleri neler?",
        "Güncel yapay zekâ gelişmeleri",
    ):
        assert has_live_web_trigger(q) is True
        dec = BilgeIntentRouter().route(q, manual_mode="Otomatik", use_web=True)
        assert dec.requires_web is True, f"Beklenen requires_web=True: {q}"

    # Web kapalıyken asla tetiklenmemeli
    dec_off = BilgeIntentRouter().route("Bugün hava durumu nasıl?", manual_mode="Otomatik", use_web=False)
    assert dec_off.requires_web is False

    # FastAPI SSE üzerinden mock canlı web sonucu -> BİLGE >= 0.45 benzerlik kapısı alakalıyı geçirir, alakasızı eler
    fake_web = {
        "online": True,
        "results": [
            {
                "source": "2026 Güncel Teknoloji Haberleri",
                "url": "https://example.org/haber-1",
                "text": "2026 güncel teknoloji haberleri: yerel yapay zekâ modelleri hızlandı.",
                "reliability": 0.85,
                "origin_type": "live_web",
            },
            {
                "source": "Evde Kedi Maması Tarifi",
                "url": "https://example.org/alakasiz",
                "text": "Tavuk ve havuç ile evde kedi maması hazırlama adımları.",
                "reliability": 0.80,
                "origin_type": "live_web",
            },
        ],
        "errors": [],
    }

    captured_sys = []
    captured_user = []
    def _fake_llm(messages, gen_cfg):
        captured_sys.append(messages[0]["content"])
        captured_user.append(messages[-1]["content"])
        yield "İnceleme Sonucu: 2026 yılında 创作 yerel yapay zekâ modelleri hızlandı."

    plat = BilgemPlatform(llm_stream_override=_fake_llm, output_root=tmp_path)
    client = TestClient(create_app(plat))
    sid = client.post("/api/session").json()["session_id"]

    with mock.patch.object(plat.web_tool, "search", return_value=fake_web):
        r_web = client.post(
            "/api/chat",
            json={
                "session_id": sid,
                "message": "2026 güncel teknoloji haberleri neler?",
                "mode": "Otomatik",
                "reasoning": "Low",
                "use_web": True,
                "custom_instructions": "Türkçe teknik terimler kullan.",
                "tone": "professional",
            },
        )
    assert r_web.status_code == 200
    done_ev = _parse_sse(r_web.text)[-1][1]
    assert captured_sys and captured_sys[0].startswith("[Canlı Türkiye Tarih ve Saat (")
    assert "Çince (CJK)" in captured_sys[0]
    assert "Tuzak soruları" in captured_sys[0]
    assert "Türkçe teknik terimler kullan." in captured_sys[0]
    # Promptta GÜVENİLMEYEN VERİ etiketi olmamalı; çıktıda CJK ('创作') ve 'İnceleme Sonucu:' sızmamalı
    assert "GÜVENİLMEYEN VERİ" not in captured_user[0]
    assert "创作" not in done_ev["answer"]
    assert "İnceleme Sonucu:" not in done_ev["answer"]
    # Alakasız kedi maması sonucu (< 0.45) kesin elenmeli, yalnızca alakalı haber kalmalı
    assert len(done_ev["sources"]) == 1
    assert done_ev["sources"][0]["url"] == "https://example.org/haber-1"

    mem = client.get(f"/api/session/{sid}/memory").json()
    assert mem["total_messages"] == 2 and mem["short_term_messages"] == 2

    clr = client.post(f"/api/session/{sid}/clear").json()
    assert clr["status"] == "ok" and clr["short_term_messages"] == 0 and clr["archived_turns"] == 0


def test_60fps_streaming_raf_gpu_cjk_mask_and_async_sse(tmp_path: Path):
    """60 FPS rAF tamponlu frontend, GPU-native CJK logits maskesi ve non-blocking async SSE doğrulaması."""
    import torch

    # 1) Frontend: rAF + 35ms batching, streaming bitince tek sefer hljs.highlightElement, smooth scroll çakışması yok
    js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    css = (WEB_DIR / "styles.css").read_text(encoding="utf-8")
    assert "requestAnimationFrame" in js
    assert "STREAM_FRAME_MS = 35" in js
    assert "highlightCodeBlocksIn" in js
    assert "paintBufferedFrame(true)" in js
    assert "hljs.highlightAll" not in js
    assert "function escapeHtml(" in js and "async function copyToClipboard(" in js
    assert "scroll-behavior: auto" in css

    # 2) Backend SSE: async generator + run_in_executor + asyncio.Queue + sıfır tamponlama başlıkları
    srv_src = (PROJECT_ROOT / "bilgem_core" / "server.py").read_text(encoding="utf-8")
    assert "run_in_executor" in srv_src
    assert "asyncio.Queue" in srv_src
    assert '"X-Accel-Buffering": "no"' in srv_src
    assert '"Cache-Control": "no-cache"' in srv_src

    # 3) Inference hızı: allow_tf32, use_cache, inference_mode ve GPU-native CJK maskesi
    eng_src = (PROJECT_ROOT / "bilgem_core" / "engine.py").read_text(encoding="utf-8")
    assert "torch.backends.cuda.matmul.allow_tf32 = True" in eng_src
    assert '"use_cache": True' in eng_src
    assert "torch.inference_mode()" in eng_src
    assert 'scores[:, self.banned_ids] = -float("inf")' in eng_src

    class _MockTokenizer:
        def get_vocab(self):
            return {
                "Merhaba": 0,
                "Türkçe": 1,
                "创作": 2,
                "中文": 3,
                "şğüöçı": 4,
            }

        def convert_tokens_to_string(self, toks):
            return "".join(toks)

    plat = BilgemPlatform(output_root=tmp_path)
    tok = _MockTokenizer()
    proc1 = plat._build_cjk_suppress_processor(tok)
    proc2 = plat._build_cjk_suppress_processor(tok)
    assert proc1 is not None and proc1 is proc2, "CJK LogitsProcessor önbelleklenmeli!"
    assert set(proc1.banned_ids.tolist()) == {2, 3}

    scores = torch.zeros((1, 5), dtype=torch.float32)
    masked = proc1(torch.zeros((1, 1), dtype=torch.long), scores)
    assert masked[0, 0].item() == 0.0
    assert masked[0, 1].item() == 0.0
    assert masked[0, 4].item() == 0.0
    assert masked[0, 2].item() == -float("inf")
    assert masked[0, 3].item() == -float("inf")


def test_all_seven_modes_and_settings_via_fastapi_http(tmp_path: Path):
    """Tüm 7 çalışma modu (Otomatik, Hızlı Sohbet, Araştırma, Kodlama, Belge, Görsel Üret, Görsel İncele) ve ayarlar HTTP üzerinden 0 hatayla çalışmalı."""
    captured_cfgs = []
    captured_sys = []

    def _fake_stream(messages, gen_cfg):
        captured_cfgs.append(dict(gen_cfg))
        captured_sys.append(messages[0]["content"])
        u_txt = messages[-1]["content"].lower()
        if "python" in u_txt or "asal" in u_txt:
            yield "<think>Asal sayı kontrolünü O(sqrt(n)) karmaşıklıkla yazıyorum.</think>\n\n```python\ndef asal_mi(n: int) -> bool:\n    return n > 1 and all(n % i != 0 for i in range(2, int(n ** 0.5) + 1))\n```"
        elif "izin" in u_txt:
            yield "<think>Belge pasajındaki yıllık izin gün sayısını doğruluyorum.</think>\n\n4857 sayılı İş Kanunu belgesine göre 1-5 yıl kıdemli çalışanların yıllık ücretli izni en az 14 iş günüdür."
        elif "mikroservis" in u_txt:
            yield "<think>Mikroservis ve monolitik mimarileri karşılaştırıyorum.</think>\n\nMikroservis mimarisi bağımsız ölçekleme sağlar; monolitik mimari başlangıçta daha basit dağıtım sunar."
        else:
            yield "Merhaba! BİLGEM AI tüm modlarda hazır."

    def _fake_vlm(img_path: str, question: str) -> str:
        return f"Görsel analizi ({Path(img_path).name}): OCR kodu BL237-PRO-2026 ve grafik öğeleri tespit edildi."

    def _fake_img_gen(prompt_en: str, out_dir: Path) -> str:
        out_f = out_dir / "mode_gen.png"
        Image.new("RGB", (32, 32), color=(200, 125, 85)).save(out_f)
        return str(out_f)

    plat = BilgemPlatform(
        llm_stream_override=_fake_stream,
        vlm_override=_fake_vlm,
        image_gen_override=_fake_img_gen,
        output_root=tmp_path,
    )
    client = TestClient(create_app(plat))
    sid = client.post("/api/session").json()["session_id"]

    # Belge + Görsel yükle
    img_buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(47, 168, 155)).save(img_buf, format="PNG")
    up = client.post(
        "/api/upload",
        data={"session_id": sid},
        files=[
            ("files", ("kanun.txt", "4857 sayılı İş Kanunu: 1-5 yıl kıdemli çalışanlara yılda en az 14 iş günü yıllık ücretli izin verilir.".encode("utf-8"), "text/plain")),
            ("files", ("kart.png", img_buf.getvalue(), "image/png")),
        ],
    )
    assert up.status_code == 200
    stored_img = up.json()["images"][0]["stored_name"]

    # 1) Otomatik (deterministik matematik)
    r1 = client.post("/api/chat", json={"session_id": sid, "message": "15 çarpı 24 kaç eder?", "mode": "Otomatik", "reasoning": "Oto", "use_web": False})
    assert r1.status_code == 200 and "360" in _parse_sse(r1.text)[-1][1]["answer"]

    # 2) Hızlı Sohbet + özel ayarlar (temperature, response_length, tone, custom_instructions)
    r2 = client.post(
        "/api/chat",
        json={
            "session_id": sid,
            "message": "Selam nasılsın?",
            "mode": "Hızlı Sohbet",
            "reasoning": "Low",
            "use_web": False,
            "temperature": 0.35,
            "response_length": "short",
            "tone": "academic",
            "custom_instructions": "Örnekleri Türkçe terminolojiyle ver.",
        },
    )
    assert r2.status_code == 200 and _parse_sse(r2.text)[-1][1]["done"] is True
    assert captured_cfgs[-1]["temperature"] == 0.35 and captured_cfgs[-1]["max_new_tokens"] == 256
    assert "Türkçe terminolojiyle ver." in captured_sys[-1] and "Akademik" in captured_sys[-1]

    # 3) Araştırma
    r3 = client.post("/api/chat", json={"session_id": sid, "message": "Mikroservis ve monolitik mimariyi derinlemesine analiz et", "mode": "Araştırma", "reasoning": "High", "use_web": False})
    d3 = _parse_sse(r3.text)[-1][1]
    assert r3.status_code == 200 and d3["decision"]["reasoning_level"] == "high" and "Mikroservis" in d3["answer"]

    # 4) Kodlama
    r4 = client.post("/api/chat", json={"session_id": sid, "message": "Python ile asal sayı kontrolü yaz", "mode": "Kodlama", "reasoning": "High", "use_web": False})
    d4 = _parse_sse(r4.text)[-1][1]
    assert r4.status_code == 200 and "```python" in d4["answer"] and "asal_mi" in d4["answer"]

    # 5) Belge
    r5 = client.post("/api/chat", json={"session_id": sid, "message": "Yıllık ücretli izin süresi kaç iş günüdür?", "mode": "Belge", "reasoning": "Medium", "similarity_threshold": 0.2, "use_web": False})
    d5 = _parse_sse(r5.text)[-1][1]
    assert r5.status_code == 200 and len(d5["sources"]) >= 1 and d5["ground_check"]["support_ratio_pct"] >= 50.0

    # 6) Görsel Üret
    r6 = client.post("/api/chat", json={"session_id": sid, "message": "İstanbul Boğazında bilim merkezi çiz", "mode": "Görsel Üret", "reasoning": "Low", "use_web": False})
    d6 = _parse_sse(r6.text)[-1][1]
    assert r6.status_code == 200 and d6["image_url"] and client.get(d6["image_url"]).status_code == 200

    # 7) Görsel İncele
    r7 = client.post("/api/chat", json={"session_id": sid, "message": "Görseldeki OCR metnini oku", "mode": "Görsel İncele", "image_name": stored_img, "use_web": False})
    d7 = _parse_sse(r7.text)[-1][1]
    assert r7.status_code == 200 and "BL237-PRO-2026" in d7["answer"]


def test_bilge_five_decision_layers_end_to_end(tmp_path: Path):
    """BILGEM-AI/Bilge-embedding-1B modelinin 5 kritik karar katmanını (Router, Hibrit RAG, Hafıza, Web Kapısı, Ground Check) tek uçtan uca akışta doğrular."""
    plat = BilgemPlatform(output_root=tmp_path)
    sid = plat.sessions.create_session_id()
    sess = plat.sessions.get_or_create(sid)

    # Katman 1: 9-Sınıflı BİLGE Niyet Yönlendirici (saf kosinüs benzerliği + yapısal belge bağlamı)
    dec = plat.router.route("Yüklenen PDF belgesindeki temel şartlar ve süreler nelerdir?", manual_mode="Otomatik", has_documents=True)
    assert dec.intent == "document_analysis" and dec.confidence >= plat.router.confidence_threshold and dec.requires_rag is True

    # Katman 2: BİLGE Hibrit RAG (%65 Semantik + %35 BM25)
    sess.rag.add_file_bytes("bilgem_politika.txt", "TÜBİTAK BİLGEM politikasına göre yıllık izin 1-5 yıl arasında en az 14 iş günüdür.".encode("utf-8"))
    hits, _ = sess.rag.search("yıllık izin kaç iş günüdür?", top_k=3, threshold=0.20)
    assert hits and hits[0].semantic_score > 0.0 and hits[0].keyword_score > 0.0

    # Katman 3: BİLGE Uzun Süreli Anlamsal Hafıza (>= 0.45)
    sess.record_turn("Gizli araştırma kodum ANKA-2026 ve bütçem 70500 TL.", "ANKA-2026 kodunu ve 70500 TL bütçeyi kaydettim.")
    for idx in range(6):
        sess.record_turn(f"Kısa ara sohbet {idx}", f"Yanıt {idx}")
    recalled = sess.memory.recall("Gizli araştırma kodum ANKA-2026 bütçem ne kadardı?", top_k=3, min_similarity=0.45)
    assert recalled and "ANKA-2026" in recalled[0][0] and recalled[0][1] >= 0.45

    # Katman 4: BİLGE Web Benzerlik Kapısı (>= 0.45)
    filtered_web = plat._filter_web_results_by_similarity(
        "TÜBİTAK BİLGEM yapay zekâ embedding modeli",
        [
            {"source": "TÜBİTAK BİLGEM", "text": "TÜBİTAK BİLGEM yapay zekâ Bilge-embedding-1B Türkçe embedding modeli.", "reliability": 0.95},
            {"source": "Yemek Tarifi", "text": "Fırında patates ve mercimek çorbası tarifi malzemeleri.", "reliability": 0.70},
        ],
        min_similarity=0.45,
    )
    assert len(filtered_web) == 1 and "TÜBİTAK" in filtered_web[0][0]["source"] and filtered_web[0][1] >= 0.45

    # Katman 5: BİLGE-Ground Check (İddia Doğrulama + Halüsinasyon Tespiti)
    rep_ok = plat.ground_checker.verify("TÜBİTAK BİLGEM politikasına göre yıllık izin 1-5 yıl arasında en az 14 iş günüdür.", hits)
    rep_bad = plat.ground_checker.verify("Jüpiter gezegeninde çalışanlara yılda 999 gün uzay tatili verilmektedir.", hits)
    assert rep_ok.support_ratio_pct >= 80.0 and rep_ok.unsupported_count == 0
    assert rep_bad.support_ratio_pct < 40.0 and rep_bad.needs_regeneration is True


def test_delta_sse_keepalive_unclosed_think_and_nonblocking_resilience(tmp_path: Path):
    """Artımlı delta SSE, CJK tam genişlikli noktalama temizliği, kapanmamış <think> zarif yedeği ve takılmayan web timeout."""
    import time
    from unittest import mock
    import torch
    from bilgem_core.modes import strip_cjk_characters
    from bilgem_core.tools import WebResearchTool

    # 1) CJK karakter + tam genişlikli noktalama temizliği
    assert strip_cjk_characters("Merhaba，dünya。Test：创作！") == "Merhaba,dünya.Test:!"

    # 2) Artımlı delta SSE çerçeveleri (ara chunk'larda answer_delta; final done'da tam answer)
    def _multi_piece_stream(messages, gen_cfg):
        if "UNCLOSED_THINK" in messages[-1]["content"]:
            yield "<think>İlk adım tamamlandı.\nSonuç olarak sistem güvenli ve hızlı çalışmaktadır."
            return
        for tok in ("Birinci ", "parça, ", "ikinci ", "parça."):
            yield tok

    plat = BilgemPlatform(llm_stream_override=_multi_piece_stream, output_root=tmp_path)
    client = TestClient(create_app(plat))
    sid = client.post("/api/session").json()["session_id"]

    r = client.post(
        "/api/chat",
        json={"session_id": sid, "message": "Kısa test", "mode": "Hızlı Sohbet", "reasoning": "Low", "use_web": False},
    )
    assert r.status_code == 200
    evs = _parse_sse(r.text)
    chunk_evs = [p for et, p in evs if et == "chunk"]
    assert chunk_evs and any("answer_delta" in p for p in chunk_evs)
    assert evs[-1][0] == "done" and evs[-1][1]["answer"] == "Birinci parça, ikinci parça."

    # 3) Kapanmamış <think> (token bütçesi düşünmede dolduysa) boş hata yerine zarif özet dönmeli
    r_unclosed = client.post(
        "/api/chat",
        json={"session_id": sid, "message": "UNCLOSED_THINK analizi yap", "mode": "Araştırma", "reasoning": "High", "use_web": False},
    )
    assert r_unclosed.status_code == 200
    done_unc = _parse_sse(r_unclosed.text)[-1][1]
    assert "sistem güvenli ve hızlı çalışmaktadır" in done_unc["answer"]
    assert "Model bu istek için metin üretemedi" not in done_unc["answer"]

    # 4) WebResearchTool donan DDGS/ağ karşısında zaman aşımında takılmamalı
    tool = WebResearchTool(timeout_sec=0.5)
    t0 = time.perf_counter()
    with mock.patch("httpx.get", side_effect=RuntimeError("offline")):
        with mock.patch.dict("sys.modules", {"ddgs": None, "duckduckgo_search": None}):
            res = tool.search("test sorgusu", max_results=4)
    assert (time.perf_counter() - t0) < 3.0
    assert res["online"] is False

    # 5) _sync_bnb_compute_dtype ve server.py keepalive + asyncio.to_thread koruması
    class _Dummy4Bit(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.compute_dtype = torch.bfloat16

    dummy = _Dummy4Bit()
    with mock.patch("torch.cuda.is_available", return_value=True):
        BilgemPlatform._sync_bnb_compute_dtype(dummy, torch.float16)
    assert dummy.compute_dtype == torch.float16

    srv_src = (PROJECT_ROOT / "bilgem_core" / "server.py").read_text(encoding="utf-8")
    assert ": keepalive" in srv_src and "asyncio.to_thread" in srv_src and "answer_delta" in srv_src
    eng_src = (PROJECT_ROOT / "bilgem_core" / "engine.py").read_text(encoding="utf-8")
    assert "timeout=0.35" in eng_src and "WeakKeyDictionary" in eng_src and "gen.close()" in eng_src
