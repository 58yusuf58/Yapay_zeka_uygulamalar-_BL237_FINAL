"""
Kurşun Geçirmez Sunucu Hazırlık Bekleme, File-Backed `cloudflared` Tünel Yönetimi,
DoH/HTTPS Çift Doğrulama ve Sıfır-DNS Colab Proxy Yardımcıları (`bilgem_core.tunnel`).

Tasarım ilkeleri:
  - Saf Python stdlib (sıfır ek pip bağımlılığı).
  - Alt süreç çıktıları asla `subprocess.PIPE` üzerinden tutulmaz (64 KB tampon deadlock'ı imkânsız);
    doğrudan geçici log dosyalarına (`/tmp/...`) yönlendirilir.
  - Sunucu `/health` gerçekten `"ready"` olana ve `trycloudflare.com` tüneli `Registered tunnel connection`
    + DoH/DNS + art arda 2 kez HTTPS `200` `/health` doğrulamasını geçene kadar URL basılmaz.
  - Başarısız denemede ölü süreç temizlenip en fazla 3 kez otomatik yeniden denenir; tüm denemeler
    başarısızsa sessiz yeşil tik yerine log son 30 satırıyla açık `RuntimeError` fırlatılır.
"""

from __future__ import annotations

import json
import logging
import os
import re
import socket
import ssl
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("bilgem.tunnel")

TRYCF_URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
REGISTERED_CONN_RE = re.compile(r"registered\s+tunnel\s+connection", re.IGNORECASE)
UNSUPPORTED_PROTO_RE = re.compile(
    r"(flag\s+provided\s+but\s+not\s+defined.*protocol|unknown\s+flag.*protocol|invalid.*protocol)",
    re.IGNORECASE,
)


def tail_log(log_path: Path, max_lines: int = 30) -> str:
    """Log dosyasının son `max_lines` satırını bellek dostu biçimde okur."""
    try:
        if not log_path.is_file():
            return ""
        raw = log_path.read_text(encoding="utf-8", errors="replace")
        lines = raw.splitlines()
        return "\n".join(lines[-max(1, int(max_lines)) :]).strip()
    except Exception as exc:
        return f"(log okunamadı: {exc})"


def terminate_process_safely(proc: Any, timeout_sec: float = 3.0) -> None:
    """Alt süreci güvenle sonlandırır; yanıt vermezse `kill()` uygular."""
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout_sec)
            except Exception:
                proc.kill()
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def fetch_json_url(url: str, timeout_sec: float = 3.0, headers: Optional[Dict[str, str]] = None) -> Tuple[int, Dict[str, Any]]:
    """Stdlib `urllib.request` ile kısa zaman aşımında HTTP durum kodu ve JSON gövdesi döner."""
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "BilgemStartupCheck/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        status = int(getattr(resp, "status", 200))
        body = resp.read().decode("utf-8", errors="replace")
        data = json.loads(body) if body.strip() else {}
        return status, data if isinstance(data, dict) else {}


def fetch_http_status(url: str, timeout_sec: float = 5.0) -> int:
    """Stdlib `urllib.request` ile yalnızca HTTP durum kodunu döner."""
    req = urllib.request.Request(url, headers={"User-Agent": "BilgemStartupCheck/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return int(getattr(resp, "status", 200))


def wait_for_local_health_ready(
    port: int,
    wait_for_ready: bool = True,
    boot_timeout_sec: float = 25.0,
    ready_timeout_sec: float = 420.0,
    poll_interval_sec: float = 1.0,
    progress_interval_sec: float = 7.0,
    server_thread: Optional[threading.Thread] = None,
    warmup_thread: Optional[threading.Thread] = None,
    warmup_error_box: Optional[List[str]] = None,
    health_fetcher: Callable[[str, float], Tuple[int, Dict[str, Any]]] = fetch_json_url,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    printer: Callable[[str], None] = lambda msg: print(msg, flush=True),
) -> Dict[str, Any]:
    """
    1) `http://127.0.0.1:<port>/health` HTTP 200 dönene kadar bekler.
    2) `wait_for_ready=True` iken `/health` durumu `"ready"` olana kadar bekler; her ~7 sn'de
       tek satır sade Türkçe ilerleme basar. Hata/OOM olursa anında `RuntimeError` fırlatır.
    """
    health_url = f"http://127.0.0.1:{int(port)}/health"
    t_start = clock_fn()
    boot_deadline = t_start + boot_timeout_sec
    last_payload: Dict[str, Any] = {}
    http_up = False

    while clock_fn() < boot_deadline:
        if server_thread is not None and not server_thread.is_alive():
            raise RuntimeError(f"FastAPI/Uvicorn sunucu süreci 127.0.0.1:{port} üzerinde beklenmedik biçimde sonlandı.")
        try:
            code, data = health_fetcher(health_url, 2.5)
            if code == 200:
                http_up = True
                last_payload = data
                break
        except Exception:
            pass
        sleep_fn(min(0.35, poll_interval_sec))

    if not http_up:
        raise RuntimeError(f"FastAPI sunucusu 127.0.0.1:{port} üzerinde {boot_timeout_sec:.0f} sn içinde ayağa kalkmadı.")

    if not wait_for_ready:
        return last_payload

    ready_deadline = clock_fn() + ready_timeout_sec
    last_print_at = t_start - progress_interval_sec

    while clock_fn() < ready_deadline:
        if server_thread is not None and not server_thread.is_alive():
            raise RuntimeError(f"FastAPI/Uvicorn sunucusu model ısınması sırasında çöktü (port {port}).")
        if warmup_error_box:
            raise RuntimeError(f"Başlangıç model yüklemesi başarısız oldu: {warmup_error_box[0]}")

        try:
            code, data = health_fetcher(health_url, 3.0)
            if code == 200:
                last_payload = data
                st = str(data.get("status") or "").strip().lower()
                if st == "error":
                    err_txt = data.get("last_error") or data.get("state_detail") or "Bilinmeyen yükleme hatası"
                    raise RuntimeError(f"Sunucu hazırlığı sırasında hata oluştu: {err_txt}")
                warmup_alive = warmup_thread is not None and warmup_thread.is_alive()
                if st == "ready" and not warmup_alive:
                    return data
                now_t = clock_fn()
                if now_t - last_print_at >= progress_interval_sec:
                    last_print_at = now_t
                    elapsed_s = int(max(0.0, now_t - t_start))
                    detail = str(data.get("state_detail") or "model yükleniyor...").strip()
                    printer(f"Sunucu hazırlanıyor: {detail} ({elapsed_s} sn)")
        except RuntimeError:
            raise
        except Exception:
            pass
        sleep_fn(poll_interval_sec)

    raise RuntimeError(
        f"Sunucu {ready_timeout_sec:.0f} sn içinde 'ready' durumuna geçemedi "
        f"(son durum: {last_payload.get('status')!r} / {last_payload.get('state_detail')!r})."
    )


class TunnelVerificationError(RuntimeError):
    """Tüm tünel denemeleri doğrulamayı geçemediğinde teşhis ve aday süreç bilgisiyle fırlatılır."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "",
        log_path: Optional[Path] = None,
        log_tail: str = "",
        candidate_proc: Any = None,
        candidate_url: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason or message
        self.log_path = log_path
        self.log_tail = log_tail
        self.candidate_proc = candidate_proc
        self.candidate_url = candidate_url


def _classify_http_error(exc: BaseException) -> str:
    """HTTPS doğrulama hatasını DNS / TLS / HTTP / zaman aşımı olarak okunaklı sınıflandırır."""
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code} ({exc.reason})"
    reason = getattr(exc, "reason", None)
    if isinstance(exc, socket.gaierror) or isinstance(reason, socket.gaierror):
        return f"DNS çözümleme gecikmesi ({reason or exc})"
    if isinstance(exc, ssl.SSLError) or isinstance(reason, ssl.SSLError):
        return f"TLS/SSL hatası ({reason or exc})"
    if isinstance(exc, (TimeoutError, socket.timeout)) or isinstance(reason, (TimeoutError, socket.timeout)):
        return f"HTTPS zaman aşımı ({reason or exc})"
    low = str(reason or exc).lower()
    if any(k in low for k in ("nxdomain", "name or service not known", "nodename nor servname", "getaddrinfo", "temporary failure in name resolution")):
        return f"DNS çözümleme gecikmesi ({reason or exc})"
    if "ssl" in low or "tls" in low or "certificate" in low:
        return f"TLS/SSL hatası ({reason or exc})"
    return f"{type(exc).__name__}: {reason or exc}"


def check_cloudflare_doh(
    host: str,
    timeout_sec: float = 3.0,
    json_fetcher: Callable[[str, float, Optional[Dict[str, str]]], Tuple[int, Dict[str, Any]]] = fetch_json_url,
) -> Optional[bool]:
    """
    Bilgilendirici DoH / DNS kontrolü (`A`, `AAAA`, `CNAME` destekli; `1.1.1.1` ve `dns.google`).
    Asla tek başına tüneli reddetmez veya HTTPS `/health` yoklamasını bloklamaz.
    """
    q_host = urllib.parse.quote(host)
    hdrs = {"Accept": "application/dns-json", "User-Agent": "BilgemStartupCheck/1.0"}
    endpoints = (
        f"https://1.1.1.1/dns-query?name={q_host}&type=A",
        f"https://1.1.1.1/dns-query?name={q_host}&type=AAAA",
        f"https://1.1.1.1/dns-query?name={q_host}&type=CNAME",
        f"https://dns.google/resolve?name={q_host}&type=A",
    )
    saw_valid_response = False
    for doh_url in endpoints:
        try:
            code, data = json_fetcher(doh_url, timeout_sec, hdrs)
            if code == 200 and isinstance(data, dict):
                saw_valid_response = True
                if int(data.get("Status", -1)) == 0 and bool(data.get("Answer")):
                    return True
        except Exception:
            continue
    try:
        socket.getaddrinfo(host, 443)
        return True
    except OSError:
        return False if saw_valid_response else None


def verify_public_health_consecutive(
    public_url: str,
    proc: Any,
    required_ok: int = 2,
    pause_sec: float = 2.0,
    edge_settle_sec: float = 2.0,
    timeout_sec: float = 45.0,
    http_status_fn: Callable[[str, float], int] = fetch_http_status,
    doh_check_fn: Callable[[str, float], Optional[bool]] = check_cloudflare_doh,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> Tuple[bool, str]:
    """
    Uçtan uca HTTPS tünel doğrulaması:
      1) DoH yalnızca bilgilendirici teşhis olarak çalıştırılır; `False` dönse bile
         `GET <public_url>/health` isteğini ASLA engellemez.
      2) `GET <public_url>/health` üzerinden art arda `required_ok` (2) kez HTTP 200 alır.
      3) Kısa kenar yayılma payı (`edge_settle_sec`) sonrası sürecin hâlâ ayakta olduğunu doğrular.
    """
    parsed = urllib.parse.urlparse(public_url)
    host = (parsed.hostname or "").strip()
    if not host:
        return False, "Geçersiz tünel URL'si."

    health_url = f"{public_url.rstrip('/')}/health"
    deadline = clock_fn() + timeout_sec
    doh_status: Optional[bool] = None
    doh_probed = False
    consecutive_ok = 0
    last_err = "HTTPS doğrulama zaman aşımı"

    while clock_fn() < deadline:
        if proc is not None and proc.poll() is not None:
            return False, f"cloudflared süreci doğrulama sırasında kapandı (kod={proc.poll()})."

        # DoH yalnızca tek sefer bilgilendirici teşhis içindir; HTTPS denemesini kesinlikle bloklamaz
        if not doh_probed:
            doh_probed = True
            try:
                doh_status = doh_check_fn(host, 3.0)
            except Exception:
                doh_status = None

        try:
            code = http_status_fn(health_url, 8.0)
            if code == 200:
                consecutive_ok += 1
                if consecutive_ok >= required_ok:
                    if edge_settle_sec > 0:
                        sleep_fn(edge_settle_sec)
                    if proc is not None and proc.poll() is not None:
                        return False, f"cloudflared süreci yayılma beklemesi sırasında kapandı (kod={proc.poll()})."
                    return True, "ok"
            else:
                consecutive_ok = 0
                last_err = f"HTTP {code}"
        except Exception as exc:
            consecutive_ok = 0
            err_desc = _classify_http_error(exc)
            if doh_status is False:
                last_err = f"{err_desc} (DoH kaydı henüz yayılmamıştı)"
            else:
                last_err = err_desc

        sleep_fn(pause_sec)

    return False, last_err


def start_verified_cloudflare_tunnel(
    cf_bin: str,
    port: int,
    max_attempts: int = 3,
    register_timeout_sec: float = 35.0,
    verify_timeout_sec: float = 45.0,
    pause_sec: float = 2.0,
    edge_settle_sec: float = 2.0,
    log_dir: Optional[Path] = None,
    keep_last_registered_on_fail: bool = False,
    popen_fn: Callable[..., Any] = subprocess.Popen,
    http_status_fn: Callable[[str, float], int] = fetch_http_status,
    doh_check_fn: Callable[[str, float], Optional[bool]] = check_cloudflare_doh,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    printer: Callable[[str], None] = lambda msg: print(msg, flush=True),
) -> Tuple[Any, str, Path]:
    """
    `cloudflared` tünelini log dosyasına yönlendirerek (`PIPE` deadlock'ı olmadan) başlatır,
    `--protocol http2` uygular, `Registered tunnel connection` + art arda 2x HTTPS 200
    doğrulamasını yapar; başarısızlıkta en fazla `max_attempts` (3) kez yeniden dener.
    """
    base_dir = Path(log_dir) if log_dir is not None else Path(tempfile.gettempdir())
    base_dir.mkdir(parents=True, exist_ok=True)
    use_http2 = True
    last_reason = "Bilinmeyen tünel hatası"
    last_log_tail = ""
    last_log_path: Optional[Path] = None
    kept_proc: Any = None
    kept_url: Optional[str] = None

    for attempt in range(1, max(1, int(max_attempts)) + 1):
        log_path = base_dir / f"bilgem_cloudflared_p{int(port)}_a{attempt}_{int(time.time())}.log"
        last_log_path = log_path
        cmd: List[str] = [
            cf_bin,
            "tunnel",
            "--url",
            f"http://127.0.0.1:{int(port)}",
            "--no-autoupdate",
        ]
        if use_http2:
            cmd.extend(["--protocol", "http2"])

        proc = None
        log_fh = None
        try:
            log_fh = log_path.open("w+", encoding="utf-8", errors="replace")
            proc = popen_fn(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
        except Exception as exc:
            if log_fh is not None:
                try:
                    log_fh.close()
                except Exception:
                    pass
            last_reason = f"cloudflared başlatılamadı ({type(exc).__name__}: {exc})"
            continue

        # Alt süreç dosya tanıtıcısını miras aldı; kendi tarafımızdaki yazma tanıtıcısını kapatabiliriz
        try:
            log_fh.close()
        except Exception:
            pass

        public_url: Optional[str] = None
        registered = False
        reg_deadline = clock_fn() + register_timeout_sec
        unsupported_http2 = False

        while clock_fn() < reg_deadline:
            text = ""
            try:
                if log_path.is_file():
                    text = log_path.read_text(encoding="utf-8", errors="replace")
            except Exception:
                text = ""

            if not public_url and text:
                m = TRYCF_URL_RE.search(text)
                if m:
                    public_url = m.group(0)
            if not registered and text and REGISTERED_CONN_RE.search(text):
                registered = True

            if public_url and registered and proc.poll() is None:
                break

            if proc.poll() is not None:
                if use_http2 and text and UNSUPPORTED_PROTO_RE.search(text):
                    unsupported_http2 = True
                    use_http2 = False
                last_reason = f"cloudflared erken kapandı (kod={proc.poll()})"
                break

            sleep_fn(0.3)

        if unsupported_http2:
            terminate_process_safely(proc)
            printer(f"Uyarı: cloudflared '--protocol http2' bayrağını desteklemedi; varsayılan protokolle yeniden deneniyor ({attempt}/{max_attempts})...")
            cmd_fb = [cf_bin, "tunnel", "--url", f"http://127.0.0.1:{int(port)}", "--no-autoupdate"]
            log_path = base_dir / f"bilgem_cloudflared_p{int(port)}_a{attempt}_fb_{int(time.time())}.log"
            last_log_path = log_path
            log_fh = log_path.open("w+", encoding="utf-8", errors="replace")
            proc = popen_fn(cmd_fb, stdout=log_fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            try:
                log_fh.close()
            except Exception:
                pass
            public_url = None
            registered = False
            reg_deadline = clock_fn() + register_timeout_sec
            while clock_fn() < reg_deadline:
                text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
                if not public_url and text:
                    m = TRYCF_URL_RE.search(text)
                    if m:
                        public_url = m.group(0)
                if not registered and text and REGISTERED_CONN_RE.search(text):
                    registered = True
                if public_url and registered and proc.poll() is None:
                    break
                if proc.poll() is not None:
                    last_reason = f"cloudflared (fallback) erken kapandı (kod={proc.poll()})"
                    break
                sleep_fn(0.3)

        if public_url and registered and proc.poll() is None:
            ok, v_reason = verify_public_health_consecutive(
                public_url=public_url,
                proc=proc,
                required_ok=2,
                pause_sec=pause_sec,
                edge_settle_sec=edge_settle_sec,
                timeout_sec=verify_timeout_sec,
                http_status_fn=http_status_fn,
                doh_check_fn=doh_check_fn,
                sleep_fn=sleep_fn,
                clock_fn=clock_fn,
            )
            if ok:
                return proc, public_url, log_path
            last_reason = f"Tünel uçtan uca HTTPS doğrulamasını geçemedi ({v_reason})"
        elif not public_url:
            last_reason = "cloudflared geçerli bir trycloudflare.com adresi üretmedi"
        elif not registered:
            last_reason = "cloudflared 'Registered tunnel connection' onayını vermedi"

        last_log_tail = tail_log(log_path, max_lines=30)
        is_last = attempt >= max_attempts
        if is_last and keep_last_registered_on_fail and public_url and registered and proc is not None and proc.poll() is None:
            # Colab Proxy mevcutken sağlam ve kayıtlı son tüneli öldürme; DNS yayılımı sürerken çalışır kalsın
            kept_proc = proc
            kept_url = public_url
        else:
            terminate_process_safely(proc)

        if not is_last:
            printer(
                f"Tünel denemesi {attempt}/{max_attempts} başarısız ({last_reason}); "
                f"eski süreç temizlendi, yeni tünel açılıyor..."
            )

    tail_section = f"\n\n--- cloudflared son log satırları ---\n{last_log_tail}" if last_log_tail else ""
    raise TunnelVerificationError(
        f"Cloudflare Quick Tunnel {max_attempts} denemede doğrulanamadı: {last_reason}{tail_section}",
        reason=last_reason,
        log_path=last_log_path,
        log_tail=last_log_tail,
        candidate_proc=kept_proc,
        candidate_url=kept_url,
    )


def start_tunnel_or_colab_fallback(
    cf_bin: str,
    port: int,
    proxy_url: Optional[str] = None,
    max_attempts: int = 3,
    register_timeout_sec: float = 35.0,
    verify_timeout_sec: float = 45.0,
    pause_sec: float = 2.0,
    edge_settle_sec: float = 2.0,
    log_dir: Optional[Path] = None,
    popen_fn: Callable[..., Any] = subprocess.Popen,
    http_status_fn: Callable[[str, float], int] = fetch_http_status,
    doh_check_fn: Callable[[str, float], Optional[bool]] = check_cloudflare_doh,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    printer: Callable[[str], None] = lambda msg: print(msg, flush=True),
) -> Dict[str, Any]:
    """
    Cloudflare Quick Tunnel'i başlatıp doğrular.
    - Tüm denemeler başarısız olsa bile `proxy_url` (Colab Proxy) mevcutsa hücreyi çökertmez;
      sıfır-DNS Colab Proxy adresini ve (sağlam/kayıtlıysa) aday tünel URL'sini uyarı ile döner.
    - `proxy_url` yoksa (Colab dışı ortam) `TunnelVerificationError` (`RuntimeError`) fırlatır.
    """
    try:
        proc, public_url, log_path = start_verified_cloudflare_tunnel(
            cf_bin=cf_bin,
            port=port,
            max_attempts=max_attempts,
            register_timeout_sec=register_timeout_sec,
            verify_timeout_sec=verify_timeout_sec,
            pause_sec=pause_sec,
            edge_settle_sec=edge_settle_sec,
            log_dir=log_dir,
            keep_last_registered_on_fail=bool(proxy_url),
            popen_fn=popen_fn,
            http_status_fn=http_status_fn,
            doh_check_fn=doh_check_fn,
            sleep_fn=sleep_fn,
            clock_fn=clock_fn,
            printer=printer,
        )
        return {
            "proc": proc,
            "tunnel_url": public_url,
            "public_url": public_url,
            "proxy_url": proxy_url,
            "colab_proxy_url": proxy_url,
            "tunnel_verified": True,
            "tunnel_warning": None,
            "log_path": log_path,
        }
    except TunnelVerificationError as exc:
        if proxy_url:
            printer(
                f"Uyarı: Cloudflare tüneli HTTPS doğrulamasını tamamlayamadı ({exc.reason}). "
                f"Sıfır-DNS Colab Proxy bağlantısını hemen kullanabilirsiniz."
            )
            return {
                "proc": exc.candidate_proc,
                "tunnel_url": exc.candidate_url,
                "public_url": proxy_url,
                "proxy_url": proxy_url,
                "colab_proxy_url": proxy_url,
                "tunnel_verified": False,
                "tunnel_warning": exc.reason,
                "log_path": exc.log_path,
            }
        terminate_process_safely(exc.candidate_proc)
        raise


def resolve_colab_proxy_url(port: int) -> Optional[str]:
    """
    Yalnızca Google Colab çalışma zamanında yerleşik sıfır-DNS proxy adresini alır.
    CI / yerel / Windows ortamlarında etkisizdir ve sessizce `None` döner.
    """
    try:
        from google.colab import output as colab_output  # type: ignore[import-not-found]

        url = colab_output.eval_js(f"google.colab.kernel.proxyPort({int(port)})")
        clean = str(url or "").strip()
        if clean.startswith(("http://", "https://")):
            return clean
    except Exception:
        return None
    return None
