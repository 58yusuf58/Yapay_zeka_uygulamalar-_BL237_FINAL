#!/usr/bin/env python3
"""
BİLGEM AI — 3 Dakikalık (180 sn) Otomatik YouTube Tanıtım Kayıt Botu (`video_demo_bot.py`).

Özellikler:
  - Taşınabilir (portable) OBS Studio'yu otomatik tespit eder; açık değilse başlatır.
  - Harici paket gerektirmeyen dahili OBS WebSocket v5 (port 4455) istemcisiyle kaydı
    otomatik başlatır ve 3:00 (180 sn) sonunda otomatik durdurur.
  - WebSocket kapalıysa otomatik olarak `--startrecording` + kısayol (F9 / pyautogui)
    yedeğine geçer ve OBS WebSocket'in nasıl açılacağını ekranda kısaca gösterir.
  - Playwright Chromium ile 4 sahneyi tam 3 dakikaya yayarak akıcı kaydırma ve
    insan benzeri yazma animasyonuyla oynatır:
      * 0:00 - 0:30 : GitHub repo sayfası ve README akıcı vitrin kaydırma
      * 0:30 - 1:15 : bilgem_v1.ipynb ve donanım/model mimarisi (docs/HARDWARE.md)
      * 1:15 - 2:30 : Canlı arayüz (FastAPI Pro Web UI veya Gradio) — 2 örnek soru & yanıt
      * 2:30 - 3:00 : Özel BİLGEM AI Pro kapanış ekranı

Kurulum (yalnızca bir kez):
    pip install playwright
    playwright install chromium

Çalıştırma:
    1. Aşağıdaki `GRADIO_URL` değişkenine canlı Gradio veya trycloudflare.com adresini yapıştırın.
    2. `python video_demo_bot.py` komutunu çalıştırın.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, Optional

# =============================================================================
# KULLANICI AYARLARI (Canlı kayıt öncesi yalnızca GRADIO_URL'yi güncelleyin)
# =============================================================================

# Canlı çalışan Gradio (https://xxxx.gradio.live) veya Colab Cloudflare Web Arayüzü
# (https://xxxx.trycloudflare.com) adresini buraya yapıştırın:
GRADIO_URL: str = os.environ.get(
    "BILGEM_DEMO_URL",
    "https://BURAYA-CANLI-GRADIO-VEYA-TRYCLOUDFLARE-URL.trycloudflare.com",
)

# GitHub Repo ve Mimari Sayfaları
GITHUB_REPO_URL: str = "https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL"
GITHUB_NOTEBOOK_URL: str = f"{GITHUB_REPO_URL}/blob/main/bilgem_v1.ipynb"
GITHUB_HARDWARE_URL: str = f"{GITHUB_REPO_URL}/blob/main/docs/HARDWARE.md"

# Taşınabilir (Portable) OBS Studio yolu
# Varsayılan: <Ev Klasörü>\Desktop\BILGEM_AI_v2_Teslim\OBS-Studio-33.0.3-Windows-x64\bin\64bit\obs64.exe
OBS_EXE_PATH: str = os.environ.get(
    "BILGEM_OBS_PATH",
    str(
        Path.home()
        / "Desktop"
        / "BILGEM_AI_v2_Teslim"
        / "OBS-Studio-33.0.3-Windows-x64"
        / "bin"
        / "64bit"
        / "obs64.exe"
    ),
)

# OBS WebSocket v5 Bağlantı Ayarları (OBS -> Araçlar -> WebSocket Sunucusu Ayarları)
OBS_WS_HOST: str = os.environ.get("OBS_WS_HOST", "127.0.0.1")
OBS_WS_PORT: int = int(os.environ.get("OBS_WS_PORT", "4455"))
OBS_WS_PASSWORD: str = os.environ.get("OBS_WS_PASSWORD", "")

# WebSocket kapalıysa kullanılacak alternatif kayıt başlat/durdur kısayolu (OBS Ayarlar -> Kısayollar)
OBS_FALLBACK_HOTKEY: str = os.environ.get("OBS_FALLBACK_HOTKEY", "f9")

# Zaman Çizelgesi Hedefleri (Toplam 180 sn = tam 3 dakika)
SCENE_1_END: float = 30.0   # 0:00 - 0:30 : GitHub Repo & README
SCENE_2_END: float = 75.0   # 0:30 - 1:15 : bilgem_v1.ipynb & Donanım Mimarisi
SCENE_3_END: float = 150.0  # 1:15 - 2:30 : Canlı Arayüz Demo (2 Örnek Soru)
TOTAL_DURATION: float = 180.0  # 2:30 - 3:00 : Kapanış Ekranı

# Canlı Arayüzde Sorulacak 2 Örnek Türkçe Demo Sorusu
DEMO_PROMPT_1: str = "Merhaba BİLGEM AI, kendi 5 katmanlı mimarini 3 kısa maddede özetler misin?"
DEMO_PROMPT_2: str = (
    "Python'da bir listedeki tekrar eden elemanları sırayı bozmadan temizleyen fonksiyon ve kısa test yaz."
)

# Tarayıcı çözünürlüğü (Full HD 1080p YouTube standardı)
VIEWPORT_WIDTH: int = 1920
VIEWPORT_HEIGHT: int = 1080


# =============================================================================
# 1) SIFIR BAĞIMLILIKLI OBS WEBSOCKET v5 İSTEMCİSİ + PORTABLE OBS YÖNETİCİSİ
# =============================================================================

class MinimalOBSWebSocketV5:
    """OBS Studio 28–33+ dahili obs-websocket v5 protokolü için saf Python stdlib istemcisi."""

    def __init__(self, host: str = "127.0.0.1", port: int = 4455, password: str = "", timeout: float = 4.0) -> None:
        self.host = host
        self.port = port
        self.password = password
        self.timeout = timeout
        self._sock: Optional[socket.socket] = None
        self._req_seq = 0

    def connect(self) -> None:
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        sock.settimeout(self.timeout)
        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        handshake = (
            f"GET / HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {ws_key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n"
            f"\r\n"
        )
        sock.sendall(handshake.encode("ascii"))

        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = sock.recv(4096)
            if not chunk:
                sock.close()
                raise ConnectionError("OBS WebSocket el sıkışması kapandı.")
            resp += chunk
        header_line = resp.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
        if "101" not in header_line:
            sock.close()
            raise ConnectionError(f"OBS WebSocket 101 dönmedi: {header_line}")

        self._sock = sock
        # OBS Hello (op=0) mesajını al
        hello = self._recv_json()
        if hello.get("op") != 0:
            raise ConnectionError(f"Beklenmeyen OBS Hello yanıtı: {hello}")

        identify_data: Dict[str, Any] = {"rpcVersion": 1}
        auth_info = (hello.get("d") or {}).get("authentication")
        if auth_info:
            if not self.password:
                raise PermissionError(
                    "OBS WebSocket şifre istiyor! OBS_WS_PASSWORD ortam değişkenini ayarlayın "
                    "veya OBS WebSocket ayarlarından kimlik doğrulamayı kapatın."
                )
            salt = auth_info["salt"]
            challenge = auth_info["challenge"]
            secret_b64 = base64.b64encode(
                hashlib.sha256((self.password + salt).encode("utf-8")).digest()
            ).decode("ascii")
            auth_b64 = base64.b64encode(
                hashlib.sha256((secret_b64 + challenge).encode("utf-8")).digest()
            ).decode("ascii")
            identify_data["authentication"] = auth_b64

        self._send_json({"op": 1, "d": identify_data})
        ident_resp = self._recv_json()
        if ident_resp.get("op") != 2:
            raise PermissionError(f"OBS WebSocket kimlik doğrulaması başarısız: {ident_resp}")

    def _recv_exact(self, n: int) -> bytes:
        assert self._sock is not None
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("OBS WebSocket bağlantısı kesildi.")
            buf.extend(chunk)
        return bytes(buf)

    def _send_frame(self, payload: bytes, opcode: int = 0x1) -> None:
        assert self._sock is not None
        mask_key = os.urandom(4)
        length = len(payload)
        header = bytearray([0x80 | opcode])
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def _send_json(self, obj: Dict[str, Any]) -> None:
        self._send_frame(json.dumps(obj).encode("utf-8"), opcode=0x1)

    def _recv_json(self) -> Dict[str, Any]:
        while True:
            b1, b2 = self._recv_exact(2)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask_key = self._recv_exact(4) if masked else b""
            data = self._recv_exact(length)
            if masked:
                data = bytes(b ^ mask_key[i % 4] for i, b in enumerate(data))
            if opcode == 0x9:  # Ping -> Pong
                self._send_frame(data, opcode=0xA)
                continue
            if opcode == 0x8:  # Close
                raise ConnectionError("OBS WebSocket oturumu kapattı.")
            if opcode == 0x1:
                return json.loads(data.decode("utf-8"))

    def request(self, request_type: str, request_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._req_seq += 1
        req_id = f"bilgem-{self._req_seq}"
        payload: Dict[str, Any] = {"requestType": request_type, "requestId": req_id}
        if request_data:
            payload["requestData"] = request_data
        self._send_json({"op": 6, "d": payload})
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            msg = self._recv_json()
            if msg.get("op") == 7 and (msg.get("d") or {}).get("requestId") == req_id:
                return msg["d"]
        raise TimeoutError(f"OBS isteği zaman aşımına uğradı: {request_type}")

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._send_frame(b"", opcode=0x8)
            except Exception:
                pass
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None


class OBSRecorderController:
    """Taşınabilir OBS'i başlatır, WebSocket (4455) veya yedek kısayol ile kaydı yönetir."""

    def __init__(self, exe_path: str, host: str, port: int, password: str, fallback_hotkey: str) -> None:
        self.exe_path = Path(exe_path)
        self.host = host
        self.port = port
        self.password = password
        self.fallback_hotkey = fallback_hotkey
        self.ws: Optional[MinimalOBSWebSocketV5] = None
        self.mode: str = "none"  # "websocket" | "cli_hotkey" | "manual"
        self.output_video_path: Optional[str] = None

    @staticmethod
    def _is_obs_running() -> bool:
        try:
            out = subprocess.run(
                ["tasklist", "/FI", "IMAGENAME eq obs64.exe"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout
            return "obs64.exe" in (out or "").lower()
        except Exception:
            return False

    def _try_connect_ws(self, wait_sec: float = 0.0) -> bool:
        deadline = time.time() + wait_sec
        while True:
            client = MinimalOBSWebSocketV5(self.host, self.port, self.password, timeout=3.0)
            try:
                client.connect()
                self.ws = client
                self.mode = "websocket"
                return True
            except PermissionError as exc:
                print(f"[OBS UYARI] {exc}")
                return False
            except Exception:
                client.close()
                if time.time() >= deadline:
                    return False
                time.sleep(0.8)

    def _launch_obs(self, start_recording_flag: bool = False) -> bool:
        if not self.exe_path.is_file():
            print(f"[OBS HATA] obs64.exe bulunamadı: {self.exe_path}")
            return False
        cmd = [str(self.exe_path), "--portable", "--disable-updater"]
        if start_recording_flag:
            cmd.append("--startrecording")
        # Taşınabilir OBS'in dil/eklenti dosyalarını bulabilmesi için cwd=bin\64bit ZORUNLUDUR!
        subprocess.Popen(cmd, cwd=str(self.exe_path.parent))
        return True

    def start(self) -> None:
        print("\n=== OBS KAYIT DENETLEYİCİSİ ===")
        running = self._is_obs_running()

        if running:
            print("[OBS] OBS Studio zaten açık. WebSocket (port 4455) bağlantısı deneniyor...")
            if self._try_connect_ws(wait_sec=2.0):
                self._ws_start_record()
                return
        else:
            print(f"[OBS] OBS kapalı — taşınabilir sürümden başlatılıyor: {self.exe_path.name}")
            if self._launch_obs(start_recording_flag=False):
                print("[OBS] OBS açılıyor, WebSocket (4455) bekleniyor (en fazla 12 sn)...")
                if self._try_connect_ws(wait_sec=12.0):
                    self._ws_start_record()
                    return

        # WebSocket kapalıysa kullanıcıyı bilgilendir ve kısayol/CLI yedeğine geç
        print(
            "\n[OBS BİLGİ] OBS WebSocket (port 4455) kapalı görünüyor.\n"
            "  WebSocket'i kalıcı açmak için OBS içinde:\n"
            "    1) Üst menü: Araçlar -> WebSocket Sunucusu Ayarları\n"
            "    2) 'WebSocket Sunucusunu Etkinleştir' kutusunu işaretleyin (Port: 4455)\n"
            "    3) İsterseniz 'Kimlik Doğrulamayı Etkinleştir' seçeneğini kapatın veya\n"
            "       OBS_WS_PASSWORD ortam değişkenine şifrenizi yazın -> Tamam.\n"
        )

        # Yedek yöntem: OBS açık değilse --startrecording ile başlat, açıksa kısayol tuşu gönder
        if not self._is_obs_running() and self._launch_obs(start_recording_flag=True):
            self.mode = "cli_hotkey"
            time.sleep(5.0)
            print("[OBS YEDEK] OBS `--startrecording` ile başlatıldı.")
            return

        if self._send_hotkey():
            self.mode = "cli_hotkey"
            print(f"[OBS YEDEK] Kayıt başlatma kısayolu gönderildi: [{self.fallback_hotkey.upper()}]")
            print(
                f"  (Not: OBS -> Ayarlar -> Kısayollar bölümünde 'Kaydı Başlat / Durdur' tuşunu "
                f"{self.fallback_hotkey.upper()} olarak tanımlayabilirsiniz.)"
            )
        else:
            self.mode = "manual"
            print("[OBS MANUEL] Otomatik tetiklenemedi — OBS'te 'Kaydı Başlat'a basabilirsiniz.")

    def _ws_start_record(self) -> None:
        assert self.ws is not None
        st = self.ws.request("GetRecordStatus")
        if (st.get("responseData") or {}).get("outputActive"):
            print("[OBS WebSocket] Kayıt zaten aktif; devam ediliyor.")
        else:
            self.ws.request("StartRecord")
            print("[OBS WebSocket] Kayıt otomatik BAŞLATILDI (port 4455).")

    def _send_hotkey(self) -> bool:
        try:
            import pyautogui

            pyautogui.press(self.fallback_hotkey)
            return True
        except Exception:
            return False

    def stop(self) -> Optional[str]:
        if self.mode == "websocket" and self.ws is not None:
            try:
                resp = self.ws.request("StopRecord")
                out_path = (resp.get("responseData") or {}).get("outputPath")
                self.output_video_path = out_path
                print(f"[OBS WebSocket] Kayıt otomatik DURDURULDU. Kaydedilen video: {out_path or '(OBS Videolar klasörü)'}")
            except Exception as exc:
                print(f"[OBS WebSocket] Durdurma uyarısı: {exc}")
            finally:
                self.ws.close()
                self.ws = None
            return self.output_video_path

        if self.mode == "cli_hotkey":
            if self._send_hotkey():
                print(f"[OBS YEDEK] Kayıt durdurma kısayolu gönderildi: [{self.fallback_hotkey.upper()}]")
            else:
                print("[OBS YEDEK] Lütfen OBS penceresinden 'Kaydı Durdur' butonuna basın.")
        return None


# =============================================================================
# 2) ZAMAN SENKRONİZASYONLU PLAYWRIGHT SAHNE YARDIMCILARI
# =============================================================================

def elapsed_since(t0: float) -> float:
    return time.perf_counter() - t0


def sleep_until(t0: float, target_sec: float) -> None:
    rem = target_sec - elapsed_since(t0)
    if rem > 0:
        time.sleep(rem)


def smooth_scroll_until(page: Any, t0: float, end_sec: float, target_ratio: float = 0.88, step_ms: int = 80) -> None:
    """Sayfayı `end_sec` anına kadar titreşimsiz ve eşit hızla aşağı kaydırır."""
    start_sec = elapsed_since(t0)
    duration = max(0.5, end_sec - start_sec)
    try:
        max_scroll = page.evaluate(
            "() => Math.max(0, document.documentElement.scrollHeight - window.innerHeight)"
        )
    except Exception:
        max_scroll = 2400
    dest_y = int(max_scroll * max(0.0, min(1.0, target_ratio)))
    try:
        start_y = int(page.evaluate("() => window.scrollY") or 0)
    except Exception:
        start_y = 0

    while True:
        now = elapsed_since(t0)
        if now >= end_sec:
            break
        progress = min(1.0, max(0.0, (now - start_sec) / duration))
        # Yumuşak ease-in-out eğrisi
        eased = 0.5 - 0.5 * __import__("math").cos(progress * 3.14159265)
        y = int(start_y + (dest_y - start_y) * eased)
        try:
            page.evaluate(f"window.scrollTo(0, {y})")
        except Exception:
            break
        time.sleep(step_ms / 1000.0)


def is_placeholder_url(url: str) -> bool:
    u = (url or "").strip()
    if not u or not u.startswith(("http://", "https://")):
        return True
    upper = u.upper()
    return "BURAYA-" in upper or "EXAMPLE.COM" in upper


def build_closing_screen_html() -> str:
    """2:30 - 3:00 kapanış sahnesi için BİLGEM AI Pro bakır/obsidyen tam ekran kapanış slaytı."""
    return """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<title>BİLGEM AI · Pro — Kapanış</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    width: 100vw; height: 100vh; overflow: hidden;
    background: radial-gradient(circle at 22% 18%, rgba(200, 125, 85, 0.22), transparent 46%),
                radial-gradient(circle at 80% 82%, rgba(47, 168, 155, 0.16), transparent 48%),
                #0B0A0A;
    color: #ECE8E3;
    font-family: "Segoe UI", Inter, system-ui, -apple-system, sans-serif;
    display: flex; align-items: center; justify-content: center;
  }
  .card {
    width: 1280px; padding: 64px 72px; border-radius: 28px;
    background: rgba(20, 18, 17, 0.92);
    border: 1.5px solid rgba(200, 125, 85, 0.45);
    box-shadow: 0 32px 96px rgba(0, 0, 0, 0.65);
    text-align: center;
    animation: fadeUp 0.9s ease-out both;
  }
  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(22px); }
    to { opacity: 1; transform: translateY(0); }
  }
  .badge {
    display: inline-block; padding: 8px 20px; border-radius: 999px;
    border: 1px solid rgba(200, 125, 85, 0.55);
    color: #DF9A73; font-size: 15px; font-weight: 600; letter-spacing: 0.08em;
    text-transform: uppercase; margin-bottom: 24px;
  }
  h1 {
    font-size: 62px; font-weight: 800; letter-spacing: -0.02em; margin-bottom: 18px;
    background: linear-gradient(90deg, #ECE8E3 0%, #DF9A73 60%, #2FA89B 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .subtitle {
    font-size: 24px; color: #B8B0A8; max-width: 960px; margin: 0 auto 42px; line-height: 1.5;
  }
  .grid {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 18px; margin-bottom: 42px;
  }
  .stat {
    padding: 22px 16px; border-radius: 16px;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.09);
  }
  .stat-val { font-size: 28px; font-weight: 700; color: #DF9A73; margin-bottom: 6px; }
  .stat-lbl { font-size: 14px; color: #A19A94; }
  .repo-box {
    display: inline-flex; align-items: center; gap: 14px;
    padding: 16px 32px; border-radius: 14px;
    background: rgba(200, 125, 85, 0.14);
    border: 1px solid rgba(200, 125, 85, 0.5);
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 20px; color: #F5E6DC; margin-bottom: 30px;
  }
  .thanks { font-size: 26px; font-weight: 600; color: #2FA89B; }
  .footer { margin-top: 14px; font-size: 15px; color: #8B847E; }
</style>
</head>
<body>
  <div class="card">
    <div class="badge">BL237 Yapay Zekâ Uygulamaları · Final Projesi</div>
    <h1>BİLGEM AI v4.0 · Pro</h1>
    <p class="subtitle">
      TÜBİTAK BİLGEM <strong>Bilge-embedding-1B</strong> Merkezli · Çok-Uzmanlı Türkçe Yapay Zekâ Platformu<br/>
      5 Karar Katmanı · Hibrit RAG &amp; BİLGE-Ground Check · T4 / L4 / A100 Otomatik Ölçekleme
    </p>
    <div class="grid">
      <div class="stat"><div class="stat-val">5 Katman</div><div class="stat-lbl">Yerli Bilge-1B Karar Motoru</div></div>
      <div class="stat"><div class="stat-val">T4 · L4 · A100</div><div class="stat-lbl">Akıllı VRAM &amp; Quantization</div></div>
      <div class="stat"><div class="stat-val">34 / 34 PASS</div><div class="stat-lbl">Pytest · 8/8 Audit · 5/5 Stres</div></div>
      <div class="stat"><div class="stat-val">Apache 2.0</div><div class="stat-lbl">Açık Kaynak · Tek Tık Colab</div></div>
    </div>
    <div class="repo-box">github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL</div>
    <div class="thanks">İzlediğiniz için teşekkürler!</div>
    <div class="footer">Videonun açıklamasındaki GitHub ve Open in Colab bağlantılarından hemen deneyebilirsiniz.</div>
  </div>
</body>
</html>"""


def _send_prompt_on_live_ui(page: Any, prompt_text: str, mode_name: Optional[str] = None) -> bool:
    """
    Hem BİLGEM AI FastAPI Pro Web Arayüzünü (`#prompt-input`, `#send-btn`)
    hem de standart Gradio arayüzlerini (`textarea`, Gönder butonu) otomatik algılayıp soruyu gönderir.
    """
    # 1) BİLGEM AI Pro Web Arayüzü denemesi
    try:
        if mode_name:
            mode_btn = page.locator(f'#mode-pills button[data-mode="{mode_name}"]')
            if mode_btn.count() > 0:
                mode_btn.first.click()
                time.sleep(0.5)

        pro_input = page.locator("#prompt-input")
        if pro_input.count() > 0 and pro_input.first.is_visible():
            pro_input.first.click()
            pro_input.first.fill("")
            pro_input.first.type(prompt_text, delay=38)
            time.sleep(0.4)
            send_btn = page.locator("#send-btn")
            if send_btn.count() > 0:
                send_btn.first.click()
            else:
                pro_input.first.press("Enter")
            return True
    except Exception:
        pass

    # 2) Standart Gradio arayüzü yedeği
    try:
        for sel in (
            'textarea[data-testid="textbox"]',
            "textarea[placeholder]",
            "textarea",
        ):
            box = page.locator(sel)
            if box.count() > 0 and box.first.is_visible():
                box.first.click()
                box.first.fill("")
                box.first.type(prompt_text, delay=38)
                time.sleep(0.4)
                # Önce Gradio Gönder butonunu dene, yoksa Enter ile gönder
                for btn_sel in (
                    'button:has-text("Gönder")',
                    'button:has-text("Submit")',
                    'button:has-text("Send")',
                    "button.primary",
                ):
                    btn = page.locator(btn_sel)
                    if btn.count() > 0 and btn.first.is_visible():
                        btn.first.click()
                        return True
                box.first.press("Enter")
                return True
    except Exception as exc:
        print(f"[DEMO UYARI] Metin kutusuna yazılamadı: {exc}")
    return False


def _wait_for_stream_or_deadline(page: Any, t0: float, deadline_sec: float) -> None:
    """Pro Web UI streaming bitene veya hedef saniyeye gelene kadar canlı akışı izler."""
    time.sleep(1.5)
    while elapsed_since(t0) < deadline_sec:
        try:
            # Pro Web UI'da #send-btn streaming sırasında .streaming sınıfını taşır
            is_streaming = page.evaluate(
                "() => { const b = document.getElementById('send-btn'); return !!(b && b.classList.contains('streaming')); }"
            )
            page.evaluate(
                "() => { const v = document.getElementById('chat-viewport'); if (v) v.scrollTop = v.scrollHeight; }"
            )
            if not is_streaming and elapsed_since(t0) > deadline_sec - 12.0:
                break
        except Exception:
            pass
        time.sleep(0.6)
    sleep_until(t0, deadline_sec)


def run_demo_recording() -> None:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print(
            "[HATA] `playwright` kurulu değil!\n"
            "Kurmak için sırasıyla çalıştırın:\n"
            "    pip install playwright\n"
            "    playwright install chromium"
        )
        sys.exit(1)

    obs = OBSRecorderController(
        exe_path=OBS_EXE_PATH,
        host=OBS_WS_HOST,
        port=OBS_WS_PORT,
        password=OBS_WS_PASSWORD,
        fallback_hotkey=OBS_FALLBACK_HOTKEY,
    )

    with sync_playwright() as p:
        print("[PLAYWRIGHT] Full HD (1920x1080) Chromium penceresi açılıyor...")
        browser = p.chromium.launch(
            headless=False,
            args=[
                "--start-maximized",
                "--disable-infobars",
                "--window-position=0,0",
                f"--window-size={VIEWPORT_WIDTH},{VIEWPORT_HEIGHT}",
            ],
        )
        context = browser.new_context(
            viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
            locale="tr-TR",
        )
        page = context.new_page()

        # İlk sayfayı kayıt başlamadan önce önceden yükle (0:00 anı tertemiz başlasın)
        print(f"[HAZIRLIK] GitHub repo sayfası yükleniyor: {GITHUB_REPO_URL}")
        page.goto(GITHUB_REPO_URL, wait_until="domcontentloaded", timeout=30000)
        page.wait_for_timeout(1500)

        # Kaydı başlat ve ana kronometreyi sıfırla
        obs.start()
        t0 = time.perf_counter()

        try:
            # ------------------------------------------------------------------
            # SAHNE 1 (0:00 - 0:30): GitHub Repo & README Kaydırma
            # ------------------------------------------------------------------
            print("[0:00 - 0:30] Sahne 1: GitHub repo vitrini ve README kaydırma...")
            sleep_until(t0, 4.0)  # Banner ve başlığı 4 sn sabit göster
            smooth_scroll_until(page, t0, SCENE_1_END, target_ratio=0.72, step_ms=70)

            # ------------------------------------------------------------------
            # SAHNE 2 (0:30 - 1:15): bilgem_v1.ipynb & Mimari / Donanım Detayları
            # ------------------------------------------------------------------
            print("[0:30 - 1:15] Sahne 2: bilgem_v1.ipynb ve donanım mimarisi...")
            page.goto(GITHUB_NOTEBOOK_URL, wait_until="domcontentloaded", timeout=30000)
            sleep_until(t0, 35.0)
            smooth_scroll_until(page, t0, 56.0, target_ratio=0.78, step_ms=75)

            page.goto(GITHUB_HARDWARE_URL, wait_until="domcontentloaded", timeout=30000)
            sleep_until(t0, 60.0)
            smooth_scroll_until(page, t0, SCENE_2_END, target_ratio=0.90, step_ms=75)

            # ------------------------------------------------------------------
            # SAHNE 3 (1:15 - 2:30): Canlı Arayüz (Gradio / Pro Web UI) Demo
            # ------------------------------------------------------------------
            print(f"[1:15 - 2:30] Sahne 3: Canlı arayüz demosu ({GRADIO_URL})...")
            live_ok = False
            if not is_placeholder_url(GRADIO_URL):
                try:
                    page.goto(GRADIO_URL, wait_until="domcontentloaded", timeout=30000)
                    page.wait_for_timeout(2000)
                    live_ok = True
                except Exception as exc:
                    print(f"[UYARI] Canlı URL açılamadı ({exc}); yedek ekran görüntüsü galerisine geçiliyor.")

            if live_ok:
                # 1:15 - 1:24: Arayüz genel görünümü
                sleep_until(t0, 84.0)

                # 1:24 - 1:52: Örnek Soru 1 (Hızlı Sohbet / Mimari Özeti)
                print("  -> Örnek Soru 1 gönderiliyor...")
                _send_prompt_on_live_ui(page, DEMO_PROMPT_1, mode_name="Hızlı Sohbet")
                _wait_for_stream_or_deadline(page, t0, 112.0)

                # 1:52 - 2:30: Örnek Soru 2 (Kodlama + Türkçe Think + AST)
                print("  -> Örnek Soru 2 gönderiliyor...")
                _send_prompt_on_live_ui(page, DEMO_PROMPT_2, mode_name="Kodlama")
                _wait_for_stream_or_deadline(page, t0, SCENE_3_END)
            else:
                print(
                    "[BİLGİ] GRADIO_URL henüz güncellenmediği için 1:15-2:30 arasında README "
                    "Görsel Vitrin & Arayüz Ekran Görüntüleri gösteriliyor."
                )
                page.goto(f"{GITHUB_REPO_URL}#g%C3%B6rsel-vitrin-galerisi", wait_until="domcontentloaded", timeout=30000)
                sleep_until(t0, 82.0)
                smooth_scroll_until(page, t0, SCENE_3_END, target_ratio=0.95, step_ms=80)

            # ------------------------------------------------------------------
            # SAHNE 4 (2:30 - 3:00): Kapanış Ekranı
            # ------------------------------------------------------------------
            print("[2:30 - 3:00] Sahne 4: Kapanış ekranı gösteriliyor...")
            closing_data_url = "data:text/html;charset=utf-8," + urllib.parse.quote(build_closing_screen_html())
            page.goto(closing_data_url, wait_until="load")
            sleep_until(t0, TOTAL_DURATION)

        finally:
            total_s = elapsed_since(t0)
            print(f"\n[TAMAMLANDI] Toplam sahne süresi: {total_s:.1f} sn")
            video_path = obs.stop()
            if video_path:
                print(f"[SONRAKİ ADIM] `video_birlestir.bat \"{video_path}\"` ile ses.mp3 + altyazi.srt birleştirebilirsiniz.")
            else:
                print("[SONRAKİ ADIM] `ses.mp3` dosyasını bu klasöre koyup `video_birlestir.bat` betiğini çalıştırın.")
            time.sleep(1.5)
            browser.close()


if __name__ == "__main__":
    run_demo_recording()
