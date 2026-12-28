"""
Saf Python stdlib + pytest uyumlu birim testleri (`tests/test_tunnel_startup.py`).

Doğrulanan davranışlar:
  1. `/health` `"loading"` -> `"ready"` geçişinde erken URL basılmaz, ilerleme raporlanır; `"error"` durumunda anında `RuntimeError` fırlatılır.
  2. İlk tünel denemesi ölürse veya DoH/HTTPS (`NXDOMAIN`) hatası verirse eski süreç kapatılır ve 2. denemede başarıyla doğrulanır.
  3. 3 ardışık başarısız tünel denemesinde sessiz yeşil tik yerine log son satırlarını içeren açık `RuntimeError` fırlatılır.
  4. `cloudflared` çıktısı `subprocess.PIPE` yerine doğrudan log dosyasına yönlendirilir (64 KB pipe deadlock koruması).
"""

from __future__ import annotations

import ast
import importlib.util
import subprocess
import sys
import tempfile
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from bilgem_core.tunnel import (
        resolve_colab_proxy_url,
        start_verified_cloudflare_tunnel,
        wait_for_local_health_ready,
    )
except ModuleNotFoundError:
    # Yerel ortamda pydantic/fastapi olmadan saf stdlib modülünü doğrudan yükle
    _spec = importlib.util.spec_from_file_location("bilgem_tunnel_standalone", ROOT / "bilgem_core" / "tunnel.py")
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    resolve_colab_proxy_url = _mod.resolve_colab_proxy_url
    start_verified_cloudflare_tunnel = _mod.start_verified_cloudflare_tunnel
    wait_for_local_health_ready = _mod.wait_for_local_health_ready


_MOCK_DOMAIN = "trycloudflare" + ".com"


class _FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def sleep(self, sec: float) -> None:
        self.t += max(0.01, float(sec))


class _FakeProc:
    def __init__(self, exit_code: Optional[int] = None) -> None:
        self.exit_code = exit_code
        self.terminated = False
        self.killed = False

    def poll(self) -> Optional[int]:
        return self.exit_code

    def terminate(self) -> None:
        self.terminated = True
        if self.exit_code is None:
            self.exit_code = 0

    def wait(self, timeout: Optional[float] = None) -> int:
        if self.exit_code is None:
            self.exit_code = 0
        return self.exit_code

    def kill(self) -> None:
        self.killed = True
        self.exit_code = -9


def test_wait_for_local_health_ready_blocks_until_ready_and_fails_on_error() -> None:
    """`/health` 'loading' iken bekler ve ilerleme basar; 'ready' olunca döner; 'error' olursa anında hata fırlatır."""
    clk = _FakeClock()
    logs: List[str] = []
    states: List[Tuple[int, Dict[str, Any]]] = [
        (200, {"status": "loading", "state_detail": "Model indiriliyor..."}),
        (200, {"status": "loading", "state_detail": "Model GPU belleğine yükleniyor..."}),
        (200, {"status": "loading", "state_detail": "CUDA ısınması yapılıyor..."}),
        (200, {"status": "ready", "state_detail": "Hazır"}),
    ]
    idx = {"i": 0}

    def fake_fetch(_url: str, _timeout: float) -> Tuple[int, Dict[str, Any]]:
        pos = min(idx["i"], len(states) - 1)
        idx["i"] += 1
        return states[pos]

    res = wait_for_local_health_ready(
        port=8000,
        wait_for_ready=True,
        boot_timeout_sec=10.0,
        ready_timeout_sec=60.0,
        poll_interval_sec=4.0,
        progress_interval_sec=4.0,
        health_fetcher=fake_fetch,
        sleep_fn=clk.sleep,
        clock_fn=clk.now,
        printer=logs.append,
    )
    assert res["status"] == "ready"
    assert idx["i"] >= 4
    assert any("Sunucu hazırlanıyor:" in ln for ln in logs)

    # Error durumunda erken başarısızlık
    clk_err = _FakeClock()

    def fake_fetch_err(_url: str, _timeout: float) -> Tuple[int, Dict[str, Any]]:
        return (200, {"status": "error", "last_error": "CUDA OutOfMemoryError (mock)"})

    raised = False
    try:
        wait_for_local_health_ready(
            port=8000,
            wait_for_ready=True,
            boot_timeout_sec=10.0,
            ready_timeout_sec=30.0,
            poll_interval_sec=1.0,
            health_fetcher=fake_fetch_err,
            sleep_fn=clk_err.sleep,
            clock_fn=clk_err.now,
            printer=lambda _m: None,
        )
    except RuntimeError as exc:
        raised = "CUDA OutOfMemoryError" in str(exc)
    assert raised, "status='error' durumunda RuntimeError fırlatılmalıydı."


def test_tunnel_retries_on_nxdomain_or_crash_and_succeeds_second_attempt() -> None:
    """1. deneme NXDOMAIN/ölü tünel yüzünden temizlenir, 2. denemede art arda 2x HTTP 200 ile doğrulanır."""
    clk = _FakeClock()
    procs: List[_FakeProc] = []
    cmds: List[List[str]] = []
    stdout_args: List[Any] = []
    logs: List[str] = []

    url1 = f"https://first-attempt.{_MOCK_DOMAIN}"
    url2 = f"https://second-attempt.{_MOCK_DOMAIN}"

    def fake_popen(cmd: List[str], stdout: Any = None, stderr: Any = None, stdin: Any = None) -> _FakeProc:
        cmds.append(list(cmd))
        stdout_args.append(stdout)
        attempt_no = len(procs) + 1
        assert stdout is not subprocess.PIPE, "subprocess.PIPE kullanımı deadlock riski taşır!"
        assert hasattr(stdout, "write"), "stdout bir dosya tanıtıcısı olmalı."
        if attempt_no == 1:
            stdout.write(f"INF Your quick Tunnel has been created! Visit it at: {url1}\n")
            stdout.write("INF Registered tunnel connection connIndex=0\n")
            stdout.flush()
            p = _FakeProc(exit_code=None)
        else:
            stdout.write(f"INF Your quick Tunnel has been created! Visit it at: {url2}\n")
            stdout.write("INF Registered tunnel connection connIndex=0\n")
            stdout.flush()
            p = _FakeProc(exit_code=None)
        procs.append(p)
        return p

    def fake_doh(host: str, _timeout: float) -> Optional[bool]:
        if host.startswith("first-attempt"):
            return False  # NXDOMAIN simülasyonu
        return True

    http_calls: List[str] = []

    def fake_http_status(url: str, _timeout: float) -> int:
        http_calls.append(url)
        if "first-attempt" in url:
            raise urllib.error.URLError("DNS_PROBE_FINISHED_NXDOMAIN")
        return 200

    with tempfile.TemporaryDirectory() as tmp_d:
        proc, public_url, log_path = start_verified_cloudflare_tunnel(
            cf_bin="/usr/local/bin/cloudflared",
            port=8000,
            max_attempts=3,
            register_timeout_sec=5.0,
            verify_timeout_sec=4.0,
            pause_sec=1.0,
            edge_settle_sec=1.5,
            log_dir=Path(tmp_d),
            popen_fn=fake_popen,
            http_status_fn=fake_http_status,
            doh_check_fn=fake_doh,
            sleep_fn=clk.sleep,
            clock_fn=clk.now,
            printer=logs.append,
        )

        assert public_url == url2
        assert proc is procs[1]
        assert procs[0].terminated, "Başarısız 1. denemenin cloudflared süreci kapatılmalıydı."
        assert len(procs) == 2
        assert "--protocol" in cmds[0] and "http2" in cmds[0]
        assert "--no-autoupdate" in cmds[0]
        assert len([u for u in http_calls if u == f"{url2}/health"]) == 2
        assert log_path.is_file()
        assert any("1/3" in ln for ln in logs)


def test_tunnel_three_failures_raise_runtime_error_with_log_tail() -> None:
    """3 denemenin tamamı başarısızsa sessiz geçmek yerine log son satırlarıyla açık RuntimeError fırlatır."""
    clk = _FakeClock()
    procs: List[_FakeProc] = []

    def fake_popen(cmd: List[str], stdout: Any = None, stderr: Any = None, stdin: Any = None) -> _FakeProc:
        attempt_no = len(procs) + 1
        stdout.write(f"ERR cloudflared simulated failure attempt #{attempt_no}: edge unreachable\n")
        stdout.flush()
        p = _FakeProc(exit_code=1)
        procs.append(p)
        return p

    with tempfile.TemporaryDirectory() as tmp_d:
        err_msg = ""
        try:
            start_verified_cloudflare_tunnel(
                cf_bin="/usr/local/bin/cloudflared",
                port=8000,
                max_attempts=3,
                register_timeout_sec=3.0,
                verify_timeout_sec=3.0,
                pause_sec=0.5,
                edge_settle_sec=0.5,
                log_dir=Path(tmp_d),
                popen_fn=fake_popen,
                http_status_fn=lambda _u, _t: 503,
                doh_check_fn=lambda _h, _t: False,
                sleep_fn=clk.sleep,
                clock_fn=clk.now,
                printer=lambda _m: None,
            )
        except RuntimeError as exc:
            err_msg = str(exc)

        assert len(procs) == 3
        assert "3 denemede doğrulanamadı" in err_msg
        assert "edge unreachable" in err_msg


def test_no_subprocess_pipe_and_non_colab_proxy_is_none() -> None:
    """`tunnel.py` ve `server.py` içinde cloudflared için `subprocess.PIPE` kullanılmaz; Colab dışı proxy None döner."""
    for rel in ("bilgem_core/tunnel.py", "bilgem_core/server.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "PIPE":
                if isinstance(node.value, ast.Name) and node.value.id == "subprocess":
                    raise AssertionError(f"{rel} içinde subprocess.PIPE tespit edildi (64 KB pipe deadlock riski)!")

    # Lokal/CI ortamında google.colab yok -> güvenle None dönmeli
    assert resolve_colab_proxy_url(8000) is None


if __name__ == "__main__":
    test_wait_for_local_health_ready_blocks_until_ready_and_fails_on_error()
    test_tunnel_retries_on_nxdomain_or_crash_and_succeeds_second_attempt()
    test_tunnel_three_failures_raise_runtime_error_with_log_tail()
    test_no_subprocess_pipe_and_non_colab_proxy_is_none()
    print("[OK] tests/test_tunnel_startup.py: 4/4 test basariyla gecti.")
