"""
Saf Python stdlib + pytest uyumlu birim testleri (`tests/test_tunnel_startup.py`).

Doğrulanan davranışlar:
  1. `/health` `"loading"` -> `"ready"` geçişinde erken URL basılmaz, ilerleme raporlanır; `"error"` durumunda anında `RuntimeError` fırlatılır.
  2. DoH `False` (veya boş A / CNAME / erişilemez) dönse bile HTTPS `/health` art arda 2x `200` verdiğinde tünel BAŞARILI sayılır.
  3. 1. denemede HTTPS/DNS (`NXDOMAIN`) hatası olursa eski süreç kapatılır ve 2. denemede başarıyla doğrulanır.
  4. 3 deneme de HTTPS doğrulamasını geçemediğinde:
     - Colab dışı (`proxy_url=None`) ortamda `RuntimeError` + log kuyruğu fırlatılır,
     - Colab içi (`proxy_url` mevcut) ortamda hücre çökmeden `proxy_url` + uyarı + `tunnel_verified=False` + canlı aday tünel URL'si döner.
  5. `cloudflared` çıktısı `subprocess.PIPE` yerine doğrudan log dosyasına yönlendirilir (64 KB pipe deadlock koruması).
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
        start_tunnel_or_colab_fallback,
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
    start_tunnel_or_colab_fallback = _mod.start_tunnel_or_colab_fallback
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


def test_doh_false_does_not_block_healthy_https_tunnel() -> None:
    """DoH False (boş A / negatif önbellek) dönmesine rağmen HTTPS /health HTTP 200 verirse tünel ilk denemede geçer."""
    clk = _FakeClock()
    procs: List[_FakeProc] = []
    http_calls: List[str] = []
    url_ok = f"https://healthy-edge.{_MOCK_DOMAIN}"

    def fake_popen(cmd: List[str], stdout: Any = None, stderr: Any = None, stdin: Any = None) -> _FakeProc:
        assert stdout is not subprocess.PIPE
        stdout.write(f"INF Your quick Tunnel has been created! Visit it at: {url_ok}\n")
        stdout.write("INF Registered tunnel connection connIndex=0 protocol=http2\n")
        stdout.flush()
        p = _FakeProc(exit_code=None)
        procs.append(p)
        return p

    def fake_http_status(url: str, _timeout: float) -> int:
        http_calls.append(url)
        return 200

    with tempfile.TemporaryDirectory() as tmp_d:
        proc, public_url, log_path = start_verified_cloudflare_tunnel(
            cf_bin="/usr/local/bin/cloudflared",
            port=8000,
            max_attempts=3,
            register_timeout_sec=5.0,
            verify_timeout_sec=10.0,
            pause_sec=1.0,
            edge_settle_sec=1.0,
            log_dir=Path(tmp_d),
            popen_fn=fake_popen,
            http_status_fn=fake_http_status,
            doh_check_fn=lambda _h, _t: False,  # DoH False olsa bile HTTPS engellenmemeli!
            sleep_fn=clk.sleep,
            clock_fn=clk.now,
            printer=lambda _m: None,
        )

        assert public_url == url_ok
        assert proc is procs[0]
        assert len(procs) == 1, "Sağlam 1. tünel gereksiz yere öldürülmemeliydi."
        assert not procs[0].terminated
        assert len([u for u in http_calls if u == f"{url_ok}/health"]) == 2
        assert log_path.is_file()


def test_tunnel_retries_on_nxdomain_and_succeeds_second_attempt() -> None:
    """1. deneme HTTPS/DNS (NXDOMAIN) hatası verirse kapatılır, 2. denemede art arda 2x HTTP 200 ile doğrulanır."""
    clk = _FakeClock()
    procs: List[_FakeProc] = []
    cmds: List[List[str]] = []
    logs: List[str] = []

    url1 = f"https://first-attempt.{_MOCK_DOMAIN}"
    url2 = f"https://second-attempt.{_MOCK_DOMAIN}"

    def fake_popen(cmd: List[str], stdout: Any = None, stderr: Any = None, stdin: Any = None) -> _FakeProc:
        cmds.append(list(cmd))
        attempt_no = len(procs) + 1
        assert stdout is not subprocess.PIPE, "subprocess.PIPE kullanımı deadlock riski taşır!"
        assert hasattr(stdout, "write"), "stdout bir dosya tanıtıcısı olmalı."
        target_url = url1 if attempt_no == 1 else url2
        stdout.write(f"INF Your quick Tunnel has been created! Visit it at: {target_url}\n")
        stdout.write("INF Registered tunnel connection connIndex=0\n")
        stdout.flush()
        p = _FakeProc(exit_code=None)
        procs.append(p)
        return p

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
            doh_check_fn=lambda _h, _t: False,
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


def test_three_failures_raise_without_proxy_and_fallback_with_colab_proxy() -> None:
    """
    3 deneme de HTTPS doğrulamasını geçemediğinde:
      - Colab dışı (`proxy_url=None`) ortamda log kuyruklu `RuntimeError` fırlatılır.
      - Colab içi (`proxy_url` mevcut) ortamda hücre çökmeden `proxy_url` + uyarı + `tunnel_verified=False` döner
        ve sağlam kayıtlı son `cloudflared` süreci canlı bırakılır.
    """
    # A) Colab dışı (proxy_url=None) -> RuntimeError + log son satırları
    clk_no_proxy = _FakeClock()
    procs_no_proxy: List[_FakeProc] = []

    def fake_popen_dead(cmd: List[str], stdout: Any = None, stderr: Any = None, stdin: Any = None) -> _FakeProc:
        attempt_no = len(procs_no_proxy) + 1
        stdout.write(f"ERR cloudflared simulated failure attempt #{attempt_no}: edge unreachable\n")
        stdout.flush()
        p = _FakeProc(exit_code=1)
        procs_no_proxy.append(p)
        return p

    with tempfile.TemporaryDirectory() as tmp_d:
        err_msg = ""
        try:
            start_tunnel_or_colab_fallback(
                cf_bin="/usr/local/bin/cloudflared",
                port=8000,
                proxy_url=None,
                max_attempts=3,
                register_timeout_sec=3.0,
                verify_timeout_sec=3.0,
                pause_sec=0.5,
                edge_settle_sec=0.5,
                log_dir=Path(tmp_d),
                popen_fn=fake_popen_dead,
                http_status_fn=lambda _u, _t: 503,
                doh_check_fn=lambda _h, _t: False,
                sleep_fn=clk_no_proxy.sleep,
                clock_fn=clk_no_proxy.now,
                printer=lambda _m: None,
            )
        except RuntimeError as exc:
            err_msg = str(exc)

        assert len(procs_no_proxy) == 3
        assert "3 denemede doğrulanamadı" in err_msg
        assert "edge unreachable" in err_msg

    # B) Colab içi (proxy_url mevcut) -> Çökme yok, Colab Proxy + uyarı + tunnel_verified=False + canlı aday URL
    clk_colab = _FakeClock()
    procs_colab: List[_FakeProc] = []
    colab_logs: List[str] = []
    proxy_mock = "https://8000-mock-colab.googleusercontent.com"

    def fake_popen_registered_slow_dns(cmd: List[str], stdout: Any = None, stderr: Any = None, stdin: Any = None) -> _FakeProc:
        n = len(procs_colab) + 1
        cand_url = f"https://slow-dns-{n}.{_MOCK_DOMAIN}"
        stdout.write(f"INF Your quick Tunnel has been created! Visit it at: {cand_url}\n")
        stdout.write("INF Registered tunnel connection connIndex=0 protocol=http2\n")
        stdout.flush()
        p = _FakeProc(exit_code=None)
        procs_colab.append(p)
        return p

    def fake_http_nxdomain(_url: str, _timeout: float) -> int:
        raise urllib.error.URLError("Name or service not known")

    with tempfile.TemporaryDirectory() as tmp_d:
        res = start_tunnel_or_colab_fallback(
            cf_bin="/usr/local/bin/cloudflared",
            port=8000,
            proxy_url=proxy_mock,
            max_attempts=3,
            register_timeout_sec=3.0,
            verify_timeout_sec=2.5,
            pause_sec=0.5,
            edge_settle_sec=0.5,
            log_dir=Path(tmp_d),
            popen_fn=fake_popen_registered_slow_dns,
            http_status_fn=fake_http_nxdomain,
            doh_check_fn=lambda _h, _t: False,
            sleep_fn=clk_colab.sleep,
            clock_fn=clk_colab.now,
            printer=colab_logs.append,
        )

        assert len(procs_colab) == 3
        assert procs_colab[0].terminated and procs_colab[1].terminated
        assert not procs_colab[2].terminated, "Colab Proxy varken kayıtlı 3. tünel canlı bırakılmalıydı."
        assert res["proc"] is procs_colab[2]
        assert res["proxy_url"] == proxy_mock
        assert res["public_url"] == proxy_mock
        assert res["tunnel_url"] == f"https://slow-dns-3.{_MOCK_DOMAIN}"
        assert res["tunnel_verified"] is False
        assert res["tunnel_warning"] and "DNS çözümleme gecikmesi" in res["tunnel_warning"]
        assert any("Colab Proxy" in ln for ln in colab_logs)


def test_no_subprocess_pipe_and_non_colab_proxy_is_none() -> None:
    """`tunnel.py` ve `server.py` içinde cloudflared için `subprocess.PIPE` kullanılmaz; Colab dışı proxy None döner."""
    for rel in ("bilgem_core/tunnel.py", "bilgem_core/server.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "PIPE":
                if isinstance(node.value, ast.Name) and node.value.id == "subprocess":
                    raise AssertionError(f"{rel} içinde subprocess.PIPE tespit edildi (64 KB pipe deadlock riski)!")

    assert resolve_colab_proxy_url(8000) is None


if __name__ == "__main__":
    test_wait_for_local_health_ready_blocks_until_ready_and_fails_on_error()
    test_doh_false_does_not_block_healthy_https_tunnel()
    test_tunnel_retries_on_nxdomain_and_succeeds_second_attempt()
    test_three_failures_raise_without_proxy_and_fallback_with_colab_proxy()
    test_no_subprocess_pipe_and_non_colab_proxy_is_none()
    print("[OK] tests/test_tunnel_startup.py: 5/5 test basariyla gecti.")
