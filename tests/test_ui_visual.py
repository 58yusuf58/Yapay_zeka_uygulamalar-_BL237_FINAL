"""
BİLGEM AI v4.0 Pro — Playwright Görsel, Duyarlılık ve UI E2E Test Paketi.

Kapsam:
- 3 çözünürlükte (`1920x1080`, `1366x768`, `390x844`) ve 5 temada (`copper-graphite`,
  `forest-sage`, `night-indigo`, `bordeaux-anthracite`, `paper-light`) otomatik tarama
- 0 konsol hatası, 0 sayfa hatası, 0 başarısız ağ isteği (>= 400)
- 0 yatay taşma (`scrollWidth <= clientWidth + 2`)
- Dinamik motor etiketi (`LLM Bağlı Değil`), uyarı bandı, `0.45` eşiği, SVG monogram avatar,
  4 mod geçişi, Hafıza popover + sıfırlama, `Kopyala -> Kopyalandı ✓` ve klavye odaklı
  HTML/JS yılan oyunu canlı önizlemesi doğrulaması
- `--screenshots` bayrağıyla `docs/screenshots/` (5 taze görsel) ve `assets/social-preview.png` (1280x640) üretimi

Çalıştırma:
    pytest -v tests/test_ui_visual.py
    python tests/test_ui_visual.py --screenshots
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Generator, List, Tuple

import pytest
import uvicorn

os.environ.setdefault("BILGE_MODE", "no_llm")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from playwright.sync_api import sync_playwright  # noqa: E402

VIEWPORTS: List[Tuple[str, int, int]] = [
    ("desktop_fhd", 1920, 1080),
    ("laptop_hd", 1366, 768),
    ("mobile_390", 390, 844),
]

THEMES: List[str] = [
    "copper-graphite",
    "forest-sage",
    "night-indigo",
    "bordeaux-anthracite",
    "paper-light",
]

SNAKE_DEMO_HTML = """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<style>
  body { margin:0; min-height:100vh; display:flex; flex-direction:column; align-items:center; justify-content:center;
         background:#111214; color:#ECE8E1; font-family:system-ui,sans-serif; gap:10px; }
  canvas { background:#17181C; border:2px solid #D98245; border-radius:10px; display:block; }
  .hud { font-family:monospace; font-size:15px; color:#2FA89B; }
</style>
</head>
<body>
  <div class="hud" id="skor">Skor: 0 · Yön: Sağ</div>
  <canvas id="oyun" width="320" height="320"></canvas>
  <script>
    const cv = document.getElementById('oyun');
    const ctx = cv.getContext('2d');
    const g = 16;
    let snake = [{x:8, y:8}, {x:7, y:8}, {x:6, y:8}];
    let dir = {x:1, y:0};
    let food = {x:12, y:8};
    let skor = 0;
    window.__lastKey = '';
    document.addEventListener('keydown', (e) => {
      window.__lastKey = e.key;
      if (e.key === 'ArrowUp' && dir.y === 0) dir = {x:0, y:-1};
      if (e.key === 'ArrowDown' && dir.y === 0) dir = {x:0, y:1};
      if (e.key === 'ArrowLeft' && dir.x === 0) dir = {x:-1, y:0};
      if (e.key === 'ArrowRight' && dir.x === 0) dir = {x:1, y:0};
      document.getElementById('skor').textContent = 'Skor: ' + skor + ' · Tuş: ' + e.key;
    });
    function draw() {
      const head = {x: snake[0].x + dir.x, y: snake[0].y + dir.y};
      if (head.x < 0 || head.y < 0 || head.x >= 20 || head.y >= 20) {
        snake = [{x:8, y:8}, {x:7, y:8}, {x:6, y:8}]; dir = {x:1, y:0}; skor = 0;
      } else {
        snake.unshift(head);
        if (head.x === food.x && head.y === food.y) {
          skor += 10; food = {x: (food.x + 5) % 18 + 1, y: (food.y + 3) % 18 + 1};
        } else { snake.pop(); }
      }
      ctx.fillStyle = '#17181C'; ctx.fillRect(0, 0, 320, 320);
      ctx.fillStyle = '#D98245'; ctx.fillRect(food.x*g+2, food.y*g+2, g-4, g-4);
      ctx.fillStyle = '#2FA89B';
      snake.forEach((s, i) => { ctx.fillStyle = i === 0 ? '#ECE8E1' : '#2FA89B'; ctx.fillRect(s.x*g+1, s.y*g+1, g-2, g-2); });
    }
    draw();
    setInterval(draw, 140);
  </script>
</body>
</html>"""


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _LiveUvicornServer:
    def __init__(self) -> None:
        self.port = _find_free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> str:
        from backend.main import app

        config = uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()

        import httpx

        deadline = time.time() + 20.0
        while time.time() < deadline:
            try:
                r = httpx.get(f"{self.url}/api/health", timeout=1.0)
                if r.status_code == 200:
                    return self.url
            except Exception:
                time.sleep(0.15)
        raise RuntimeError("Yerel test uvicorn sunucusu zamanında başlamadı.")

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5.0)


@pytest.fixture(scope="module")
def live_ui_url() -> Generator[str, None, None]:
    srv = _LiveUvicornServer()
    url = srv.start()
    yield url
    srv.stop()


def test_ui_visual_3_viewports_and_5_themes(live_ui_url: str):
    """Playwright ile 3 çözünürlük x 5 temada 0 konsol/ağ hatası, 0 yatay taşma ve dinamik UI doğrulaması."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            for vp_name, w, h in VIEWPORTS:
                context = browser.new_context(viewport={"width": w, "height": h})
                page = context.new_page()
                console_errors: List[str] = []
                page_errors: List[str] = []
                failed_reqs: List[str] = []

                page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
                page.on("pageerror", lambda err: page_errors.append(str(err)))
                page.on(
                    "response",
                    lambda resp: failed_reqs.append(f"{resp.status} {resp.url}")
                    if resp.status >= 400 and "127.0.0.1" in resp.url
                    else None,
                )

                page.goto(live_ui_url, wait_until="networkidle")
                page.wait_for_function("() => document.getElementById('engineChip').textContent.trim() !== 'Bağlanıyor...'")

                # 1) Dinamik motor etiketi, LLM uyarı bandı ve 0.45 eşiği
                assert page.locator("#engineChip").inner_text().strip() == "LLM Bağlı Değil", f"{vp_name}: dinamik etiket yanlış"
                assert page.locator("#brandEngineSub").inner_text().strip() == "LLM Bağlı Değil"
                assert page.locator("#llmNoticeBanner").is_visible()
                assert page.locator("#minScoreVal").inner_text().strip() == "0.45"
                assert page.locator("#minScoreSlider").input_value() == "0.45"

                # 2) Yatay taşma kontrolü
                overflow = page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
                assert overflow <= 2, f"{vp_name}: yatay taşma tespit edildi ({overflow}px)"

                # 3) 5 tema geçişi (Ayarlar çekmecesi üzerinden tıklayarak)
                page.locator("#settingsBtn").click()
                assert page.locator("#settingsDrawer").is_visible()
                for tid in THEMES:
                    page.locator(f'.theme-option[data-theme-id="{tid}"]').click()
                    active_theme = page.evaluate("() => document.documentElement.getAttribute('data-theme')")
                    assert active_theme == tid, f"{vp_name}: tema {tid} uygulanamadı"
                    ov = page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
                    assert ov <= 2, f"{vp_name}/{tid}: yatay taşma ({ov}px)"
                page.locator('.theme-option[data-theme-id="copper-graphite"]').click()
                page.locator("#settingsCloseBtn").click()
                assert not page.locator("#settingsDrawer").is_visible()

                # 4) 4 mod geçişi
                for mode_id in ("analist", "kodlama", "ozetleyici", "genel"):
                    btn = page.locator(f'.mode-pill[data-mode="{mode_id}"]')
                    btn.click()
                    assert btn.get_attribute("aria-checked") == "true"

                # 5) Mesaj gönder + SVG avatar + Hafıza popover + Sıfırlama + Kopyala -> Kopyalandı ✓
                if vp_name == "desktop_fhd":
                    page.locator("#messageInput").fill("Bana Kaptan de. Favori rengim turkuaz ve sayım 42.")
                    page.locator("#sendBtn").click()
                    page.wait_for_selector(".msg-row.assistant .msg-actions:not(.hidden)", timeout=10000)

                    # SVG BİLGE monogram avatarı doğrula (düz 'B' metni yok)
                    assert page.locator(".msg-row.assistant .msg-avatar svg").count() >= 1
                    assert page.locator(".msg-row.assistant .msg-avatar").first.inner_text().strip() == ""

                    # Kopyala -> Kopyalandı ✓
                    copy_btn = page.locator(".msg-row.assistant .action-copy").first
                    copy_btn.click()
                    page.wait_for_function(
                        "() => document.querySelector('.msg-row.assistant .action-copy')?.innerText.includes('Kopyalandı ✓')",
                        timeout=3000,
                    )
                    assert "Kopyalandı ✓" in copy_btn.inner_text()

                    # Hafıza popover doğrula
                    page.wait_for_function("() => Number(document.getElementById('memoryCountBadge').textContent) >= 3")
                    page.locator("#memoryBtn").click()
                    assert page.locator("#memoryPopover").is_visible()
                    pop_text = page.locator("#memoryFactsList").inner_text()
                    assert "Kaptan" in pop_text and "turkuaz" in pop_text and "42" in pop_text

                    # Popover viewport dışına taşmamalı
                    box = page.locator("#memoryPopover").bounding_box()
                    assert box is not None and box["x"] >= 0 and box["x"] + box["width"] <= w + 2

                    # Hafızayı Sıfırla
                    page.locator("#resetMemoryBtn").click()
                    page.wait_for_function("() => document.getElementById('memoryCountBadge').textContent.trim() === '0'")
                    page.locator("#memoryCloseBtn").click()

                    # Canlı HTML Önizleme (Yılan oyunu + klavye keydown odak testi)
                    page.evaluate("(html) => openCodePreview('html', html)", SNAKE_DEMO_HTML)
                    assert page.locator("#previewModal").is_visible()
                    frame_loc = page.frame_locator("#previewFrame")
                    frame_loc.locator("#oyun").wait_for(state="visible", timeout=5000)
                    frame_loc.locator("#oyun").click()
                    page.keyboard.press("ArrowDown")
                    page.wait_for_timeout(120)
                    hud_text = frame_loc.locator("#skor").inner_text()
                    assert "ArrowDown" in hud_text, f"Canlı önizleme klavye keydown almadı: {hud_text}"
                    page.locator("#previewCloseBtn").click()
                    assert not page.locator("#previewModal").is_visible()

                assert console_errors == [], f"{vp_name}: konsol hataları: {console_errors}"
                assert page_errors == [], f"{vp_name}: sayfa hataları: {page_errors}"
                assert failed_reqs == [], f"{vp_name}: başarısız ağ istekleri: {failed_reqs}"
                context.close()
        finally:
            browser.close()


def capture_fresh_screenshots_and_social_preview() -> None:
    """
    docs/screenshots/ altına 5 taze ekran görüntüsü (1440x900) ve
    assets/social-preview.png (1280x640) kapağını Playwright ile üretir.
    """
    srv = _LiveUvicornServer()
    url = srv.start()
    shots_dir = PROJECT_ROOT / "docs" / "screenshots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = PROJECT_ROOT / "assets"

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
            page = context.new_page()
            page.goto(url, wait_until="networkidle")
            page.wait_for_function("() => document.getElementById('engineChip').textContent.trim() !== 'Bağlanıyor...'")

            # Gerçek önizleme için temiz oturum verilerini (gerçek frontend render + gerçek /api/memory sync) hazırla
            # 1) 01_genel_sohbet.png (Bakır Grafit — Genel Sohbet + Dinamik Motor + SVG Avatar)
            page.evaluate(
                """() => {
                  const chat = getActiveChat();
                  chat.title = "ASELSAN & Genel Sohbet";
                  chat.mode = "genel";
                  chat.messages = [
                    { role: "user", content: "Merhaba! ASELSAN kimdir ve bugün 25 çarpı 16 kaç eder?" },
                    {
                      role: "assistant",
                      content: "**1) ASELSAN:** 1975 yılında kurulan, Türk Silahlı Kuvvetlerini Güçlendirme Vakfı'na bağlı lider savunma elektroniği ve teknoloji şirketidir. Haberleşme, radar, elektro-optik ve aviyonik sistemler geliştirir.\\n\\n**2) Hesaplama:** `25 × 16 = 400` (AST matematik aracıyla doğrulandı).",
                      meta: { intent: "chat", intent_score: 0.96, mode: "genel", latency_ms: 412 },
                      sources: [],
                      origin: "BİLGE Birleşik Soru Ajanı",
                      mode: "genel"
                    }
                  ];
                  saveChatsToStorage();
                  renderChatHistorySidebar();
                  renderActiveChatMessages();
                  document.getElementById("latencyVal").textContent = "412 ms";
                }"""
            )
            page.wait_for_timeout(300)
            page.screenshot(path=str(shots_dir / "01_genel_sohbet.png"))

            # 2) 02_tema_ayarlari.png (5 Temalı Ayarlar Çekmecesi)
            page.locator("#settingsBtn").click()
            page.wait_for_timeout(280)
            page.screenshot(path=str(shots_dir / "02_tema_ayarlari.png"))
            page.locator("#settingsCloseBtn").click()

            # 3) 03_belge_rag_hafiza.png (Orman Adaçayı + Belge RAG Kaynak Çekmecesi + 3 Katmanlı Hafıza Popover)
            page.evaluate(
                """() => {
                  appearance.theme = "forest-sage";
                  appearance.customAccent = null;
                  applyAppearance(true);
                  setActiveMode("analist", true);
                  const chat = getActiveChat();
                  chat.title = "İş Hukuku & Hafıza Analizi";
                  chat.messages = [
                    { role: "user", content: "Bana Kaptan de. Kodlarda yalnızca Türkçe yorum yaz. Favori rengim turkuaz ve sayım 42." },
                    { role: "assistant", content: "Anlaşıldı **Kaptan**! Türkçe yorum kısıtınızı, favori renginiz **turkuaz** ve özel sayınız **42** bilgilerini 3 katmanlı oturum hafızasına kaydettim.", meta: { intent: "chat", intent_score: 0.95, mode: "genel", latency_ms: 195 }, sources: [], mode: "genel" },
                    { role: "user", content: "1-5 yıl çalışan işçinin yıllık ücretli izin süresi kaç gündür? Kaynaklı analiz et." },
                    {
                      role: "assistant",
                      content: "### Belge Analizi — İş Hukuku Özeti\\n\\n4857 sayılı İş Kanunu'na göre hizmet süresi **1 yıldan 5 yıla kadar (5 yıl dâhil)** olan işçilerin yıllık ücretli izin süresi **en az 14 gündür** **[1]**.\\n\\n- **5–15 yıl arası:** En az 20 gün\\n- **15 yıl ve üzeri:** En az 26 gün",
                      meta: { intent: "rag", intent_score: 0.95, mode: "analist", latency_ms: 284 },
                      sources: [
                        { source: "İş Hukuku Özeti", score: 0.89, text: "4857 sayılı İş Kanunu'na göre yıllık ücretli izin süresi, hizmet süresi 1 yıldan 5 yıla kadar (beş yıl dâhil) olan işçiler için 14 günden az olamaz." }
                      ],
                      origin: "Bilgi Havuzu (BİLGE-1B Hibrit RAG)",
                      mode: "analist"
                    }
                  ];
                  saveChatsToStorage();
                  renderChatHistorySidebar();
                  renderActiveChatMessages();
                  const acc = document.querySelector(".sources-accordion");
                  if (acc) acc.setAttribute("open", "");
                }"""
            )
            page.evaluate("() => syncActiveChatMemory(getActiveChat())")
            page.wait_for_timeout(350)
            page.locator("#memoryBtn").click()
            page.wait_for_timeout(300)
            page.screenshot(path=str(shots_dir / "03_belge_rag_hafiza.png"))
            page.locator("#memoryCloseBtn").click()

            # 4) 04_kodlama_onizleme.png (Bakır Grafit + Kodlama Modu + Canlı HTML/JS Yılan Oyunu Önizlemesi)
            page.evaluate(
                """(snakeHtml) => {
                  appearance.theme = "copper-graphite";
                  appearance.customAccent = null;
                  applyAppearance(true);
                  setActiveMode("kodlama", true);
                  const chat = getActiveChat();
                  chat.title = "HTML Yılan Oyunu (Canvas)";
                  chat.messages = [
                    { role: "user", content: "HTML ile basit ve oynanabilir bir yılan oyunu yap" },
                    {
                      role: "assistant",
                      content: "Klavye yön tuşlarıyla oynanabilen, `<canvas>` tabanlı, skor ve duvar çarpışma kontrollü tek dosya **HTML/JS Yılan Oyunu**:\\n\\n```html\\n" + snakeHtml + "\\n```\\n\\nSağ üstteki **Önizle** butonuyla doğrudan oynayabilirsiniz.",
                      meta: { intent: "code", intent_score: 0.96, mode: "kodlama", latency_ms: 680 },
                      sources: [],
                      origin: "Kodlama Asistanı (Qwen3-8B)",
                      mode: "kodlama"
                    }
                  ];
                  saveChatsToStorage();
                  renderChatHistorySidebar();
                  renderActiveChatMessages();
                  openCodePreview("html", snakeHtml);
                }""",
                SNAKE_DEMO_HTML,
            )
            page.wait_for_timeout(500)
            page.screenshot(path=str(shots_dir / "04_kodlama_onizleme.png"))
            page.locator("#previewCloseBtn").click()

            # 5) 05_acik_tema_kagit.png (Kağıt Açık Tema)
            page.evaluate(
                """() => {
                  appearance.theme = "paper-light";
                  appearance.customAccent = null;
                  applyAppearance(true);
                  const chat = getActiveChat();
                  chat.title = "Kağıt Tema · Python Kodlama";
                  chat.messages = [
                    { role: "user", content: "Python ile tekrar eden elemanları sırayı bozmadan silen kısa fonksiyon yaz." },
                    {
                      role: "assistant",
                      content: "Sözlük anahtarlarının ekleme sırasını koruyan `dict.fromkeys()` yaklaşımı `O(n)` sürede çalışır:\\n\\n```python\\ndef tekilleri_koru(liste: list) -> list:\\n    # Tekrar eden öğeleri sırayı bozmadan eler\\n    return list(dict.fromkeys(liste))\\n\\nprint(tekilleri_koru([3, 1, 2, 3, 2, 4]))  # [3, 1, 2, 4]\\n```",
                      meta: { intent: "code", intent_score: 0.96, mode: "kodlama", latency_ms: 310 },
                      sources: [],
                      origin: "Kodlama Asistanı (Qwen3-8B)",
                      mode: "kodlama"
                    }
                  ];
                  saveChatsToStorage();
                  renderChatHistorySidebar();
                  renderActiveChatMessages();
                }"""
            )
            page.wait_for_timeout(300)
            page.screenshot(path=str(shots_dir / "05_acik_tema_kagit.png"))

            # 6) assets/social-preview.png (1280x640) — GitHub Social Preview
            sp_page = browser.new_page(viewport={"width": 1280, "height": 640}, device_scale_factor=1)
            sp_html = """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    width: 1280px; height: 640px; overflow: hidden;
    background: radial-gradient(circle at 18% 45%, rgba(217,130,69,0.22), transparent 45%),
                radial-gradient(circle at 86% 22%, rgba(47,168,155,0.18), transparent 40%),
                #111214;
    background-image: radial-gradient(rgba(236,232,225,0.06) 1.2px, transparent 1.2px),
                      radial-gradient(circle at 18% 45%, rgba(217,130,69,0.22), transparent 45%),
                      radial-gradient(circle at 86% 22%, rgba(47,168,155,0.18), transparent 40%);
    background-size: 24px 24px, 100% 100%, 100% 100%;
    color: #ECE8E1;
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    padding: 56px 68px;
    display: flex; flex-direction: column; justify-content: space-between;
  }
  .top { display: flex; justify-content: space-between; align-items: center; }
  .rule { display: flex; gap: 10px; align-items: center; }
  .r1 { width: 72px; height: 4px; border-radius: 99px; background: #D98245; }
  .r2 { width: 22px; height: 4px; border-radius: 99px; background: #2FA89B; }
  .pill {
    display: inline-flex; align-items: center; gap: 10px;
    padding: 9px 18px; border-radius: 999px;
    background: #17181C; border: 1.5px solid rgba(47,168,155,0.55);
    font-family: Consolas, monospace; font-size: 16px; font-weight: 600;
  }
  .dot { width: 10px; height: 10px; border-radius: 50%; background: #2FA89B; }
  .hero { display: flex; align-items: center; gap: 46px; }
  .logo-box {
    width: 184px; height: 184px; border-radius: 36px; flex-shrink: 0;
    background: #17181C; border: 1.8px solid rgba(236,232,225,0.14);
    display: grid; place-items: center;
    box-shadow: 0 24px 60px rgba(0,0,0,0.5);
  }
  h1 { font-size: 76px; font-weight: 800; letter-spacing: -2px; line-height: 1.05; }
  .sub { margin-top: 14px; font-size: 25px; color: #B4AFA6; line-height: 1.45; max-width: 820px; }
  .tags { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 28px; }
  .tag {
    display: inline-flex; align-items: center; gap: 9px;
    padding: 10px 18px; border-radius: 11px;
    background: #1D1F24; border: 1.2px solid rgba(236,232,225,0.14);
    font-family: Consolas, monospace; font-size: 16px; font-weight: 600;
  }
  .t-dot { width: 8px; height: 8px; border-radius: 50%; }
  .bottom {
    display: flex; justify-content: space-between; align-items: center;
    padding-top: 20px; border-top: 1px solid rgba(236,232,225,0.12);
    font-size: 17px; color: #98938B;
  }
  .colab-cta {
    padding: 10px 20px; border-radius: 10px;
    background: linear-gradient(135deg, #E6945A, #C46D34);
    color: #141210; font-weight: 800; font-size: 16px;
  }
</style>
</head>
<body>
  <div class="top">
    <div class="rule"><div class="r1"></div><div class="r2"></div></div>
    <div class="pill"><span class="dot"></span>v4.0 Pro · Colab T4 GPU</div>
  </div>
  <div class="hero">
    <div class="logo-box">
      <svg width="128" height="128" viewBox="0 0 168 168" fill="none">
        <polygon points="84,12 146,48 146,120 84,156 22,120 22,48" fill="#1D1F24" stroke="#D98245" stroke-width="5" stroke-linejoin="round"/>
        <polygon points="84,26 134,55 134,113 84,142 34,113 34,55" fill="none" stroke="#2FA89B" stroke-opacity="0.45" stroke-width="1.8" stroke-linejoin="round"/>
        <path d="M62 50H90C102 50 110 56 110 67C110 75 104.5 81 97 83.5C106 86 112.5 93 112.5 103C112.5 115 103 121 90 121H62V50Z" fill="none" stroke="#ECE8E1" stroke-width="7" stroke-linejoin="round"/>
        <line x1="62" y1="84" x2="97" y2="84" stroke="#D98245" stroke-width="6.5" stroke-linecap="round"/>
      </svg>
    </div>
    <div>
      <h1>BİLGEM AI</h1>
      <p class="sub">Belgelerinizi okuyan, web'de araştırma yapan, kod yazan ve 3 katmanlı hafızaya sahip ücretsiz Türkçe yapay zekâ asistanı.</p>
      <div class="tags">
        <span class="tag"><span class="t-dot" style="background:#D98245"></span>Bilge-embedding-1B</span>
        <span class="tag"><span class="t-dot" style="background:#2FA89B"></span>Qwen3-8B (4-bit)</span>
        <span class="tag"><span class="t-dot" style="background:#D98245"></span>3 Katmanlı Hafıza</span>
        <span class="tag"><span class="t-dot" style="background:#2FA89B"></span>Hafif T4 Ajan</span>
        <span class="tag"><span class="t-dot" style="background:#D4A373"></span>5 Tema UI</span>
      </div>
    </div>
  </div>
  <div class="bottom">
    <span>@58yusuf58 · Açık Kaynak (Apache 2.0)</span>
    <span class="colab-cta">Google Colab'da Tek Tıkla Başlat →</span>
  </div>
</body>
</html>"""
            sp_page.set_content(sp_html)
            sp_page.wait_for_timeout(200)
            sp_page.screenshot(path=str(assets_dir / "social-preview.png"))

            browser.close()
    finally:
        srv.stop()
    print("[OK] 5 güncel ekran görüntüsü ve 1280x640 social-preview.png üretildi.")


if __name__ == "__main__":
    if "--screenshots" in sys.argv:
        capture_fresh_screenshots_and_social_preview()
        raise SystemExit(0)
    raise SystemExit(pytest.main(["-v", __file__]))
