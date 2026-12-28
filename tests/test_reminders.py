"""Saf Python & Pytest uyumlu Saat Dilimi + Oturum İçi Hatırlatıcı Birim Testleri (`tests/test_reminders.py`)."""

from __future__ import annotations

import importlib.util
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from bilgem_core.reminders import (
        DEFAULT_TZ_NAME,
        MAX_LABEL_CHARS,
        MAX_REMINDERS_PER_SESSION,
        MAX_SESSIONS_TZ,
        ReminderManager,
    )
except ModuleNotFoundError:
    # Saf stdlib yerel çalıştırma: bilgem_core/__init__.py (pydantic/torch) olmadan reminders.py'yi doğrudan yükle
    _spec = importlib.util.spec_from_file_location("bilgem_reminders_standalone", ROOT / "bilgem_core" / "reminders.py")
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    DEFAULT_TZ_NAME = _mod.DEFAULT_TZ_NAME
    MAX_LABEL_CHARS = _mod.MAX_LABEL_CHARS
    MAX_REMINDERS_PER_SESSION = _mod.MAX_REMINDERS_PER_SESSION
    MAX_SESSIONS_TZ = _mod.MAX_SESSIONS_TZ
    ReminderManager = _mod.ReminderManager


def test_timezone_queries_and_switch():
    """'saat kaç?', 'saatimi londra saatine göre ayarla' ve 'londrada saat kaç?' doğrulaması."""
    mgr = ReminderManager()
    # Sabit UTC referansı: 2026-01-15 12:30:00 UTC -> İstanbul 15:30, Londra 12:30 (kış saati)
    fixed_now = datetime(2026, 1, 15, 12, 30, 0, tzinfo=timezone.utc)

    r_tr = mgr.try_handle("saat kaç?", "s1", now=fixed_now)
    assert r_tr is not None
    assert r_tr["action"] == "datetime_query"
    assert r_tr["tz"] == DEFAULT_TZ_NAME
    assert "15:30:00" in r_tr["answer"]

    r_set = mgr.try_handle("saatimi londra saatine göre ayarla", "s1", now=fixed_now)
    assert r_set is not None
    assert r_set["action"] == "set_timezone"
    assert r_set["tz"] == "Europe/London"
    assert mgr.get_timezone("s1") == "Europe/London"
    assert "12:30" in r_set["answer"]
    assert "cihaz/windows" in r_set["answer"].lower()

    r_lon = mgr.try_handle("londrada saat kaç?", "s2", now=fixed_now)
    assert r_lon is not None
    assert r_lon["action"] == "datetime_query"
    assert r_lon["tz"] == "Europe/London"
    assert "12:30:00" in r_lon["answer"]


def test_absolute_and_relative_reminders_and_atomic_pop():
    """Kesin saat (geçtiyse ertesi gün), göreli süre (+60 sn) ve atomik pop_due() RAM temizliği."""
    mgr = ReminderManager()
    # İstanbul 21:00 (UTC 18:00) -> 'saat 20 oldugunda' ertesi gün 20:00 olmalı!
    now_late = datetime(2026, 1, 15, 18, 0, 0, tzinfo=timezone.utc)

    r_abs = mgr.try_handle("saat 20 oldugunda bıldırı atabılır mısın?", "s_abs", now=now_late)
    assert r_abs is not None
    assert r_abs["action"] == "create_reminder"
    assert r_abs["active_count"] == 1
    assert r_abs["reminder"]["time_local"] == "20:00"
    assert "16 Ocak 2026" in r_abs["reminder"]["date_local"]
    assert "7/24 bulut push değildir" in r_abs["answer"]

    # Göreli süre: 1 dakika sonra su iç hatırlat
    now_rel = datetime(2026, 1, 15, 10, 0, 0, tzinfo=timezone.utc)
    r_rel = mgr.try_handle("1 dakika sonra su iç hatırlat", "s_rel", now=now_rel)
    assert r_rel is not None
    assert r_rel["action"] == "create_reminder"
    assert r_rel["reminder"]["label"] == "su iç"
    assert r_rel["active_count"] == 1

    # 30 saniye sonra henüz zamanı gelmemiş olmalı
    due_early, rem_early = mgr.pop_due("s_rel", now=now_rel + timedelta(seconds=30))
    assert due_early == [] and rem_early == 1

    # 60 saniye sonra ilk pop_due -> 1 kayıt döner ve RAM'den silinir
    due_hit, rem_after = mgr.pop_due("s_rel", now=now_rel + timedelta(seconds=60))
    assert len(due_hit) == 1 and due_hit[0]["label"] == "su iç" and rem_after == 0

    # İkinci pop_due -> boş dönmeli (çift bildirim ve RAM birikimi yok)
    due_again, rem_again = mgr.pop_due("s_rel", now=now_rel + timedelta(seconds=65))
    assert due_again == [] and rem_again == 0


def test_help_list_cancel_and_unrelated_messages():
    """Yetenek sorusu, listeleme, iptal ve alakasız cümlelerin None döndürmesi."""
    mgr = ReminderManager()
    now = datetime(2026, 1, 15, 10, 0, 0, tzinfo=timezone.utc)

    r_help = mgr.try_handle("alarm kurabilir misin?", "s_h", now=now)
    assert r_help is not None and r_help["action"] == "reminder_help"
    assert "hatırlatıcı" in r_help["answer"].lower()

    mgr.try_handle("15 dakika sonra toplantı hatırlat", "s_h", now=now)
    r_list = mgr.try_handle("hatırlatıcılarım neler?", "s_h", now=now)
    assert r_list is not None and r_list["action"] == "list_reminders"
    assert r_list["active_count"] == 1 and "toplantı" in r_list["answer"]

    r_cancel = mgr.try_handle("tüm alarmları iptal et", "s_h", now=now)
    assert r_cancel is not None and r_cancel["action"] == "cancel_reminders"
    assert r_cancel["active_count"] == 0 and mgr.active_count("s_h", now=now) == 0

    # Alakasız cümleler kesinlikle None dönüp LLM'e geçmeli
    for unrelated in ("akıllı saat öner", "sınav 2 saat sürdü", "kaç saatlik yol?", "Merhaba nasılsın?"):
        assert mgr.try_handle(unrelated, "s_h", now=now) is None, f"None dönmeliydi: {unrelated}"


def test_memory_bounds_label_truncation_session_eviction_and_xss_safety():
    """20 kayıt limiti, 120 karakter etiketi, 50 oturum TZ budaması, 48 saat temizliği ve XSS ham saklama."""
    mgr = ReminderManager()
    now = datetime(2026, 1, 15, 10, 0, 0, tzinfo=timezone.utc)

    # 1) Oturum başına 20 kayıt sınırı + 21. kaydın reddi
    for i in range(MAX_REMINDERS_PER_SESSION):
        mgr.add_reminder("s_cap", f"Görev {i}", now + timedelta(minutes=i + 1), now=now)
    assert mgr.active_count("s_cap", now=now) == MAX_REMINDERS_PER_SESSION

    limit_hit = False
    try:
        mgr.add_reminder("s_cap", "Taşan görev", now + timedelta(minutes=99), now=now)
    except ValueError:
        limit_hit = True
    assert limit_hit is True

    # 2) 120 karakter etiket sınırı + XSS etiketi ham metin olarak korunur (frontend textContent ile güvenli basar)
    long_xss = "<img src=x onerror=alert(1)> " + ("A" * 200)
    rec = mgr.add_reminder("s_xss", long_xss, now + timedelta(minutes=5), now=now)
    assert len(rec["label"]) == MAX_LABEL_CHARS
    assert rec["label"].startswith("<img src=x onerror=alert(1)>")

    # 3) 48 saatten eski kayıtların otomatik budanması
    assert mgr.active_count("s_xss", now=now + timedelta(hours=49)) == 0

    # 4) En fazla 50 oturum saat dilimi budaması
    for idx in range(MAX_SESSIONS_TZ + 12):
        mgr.set_timezone(f"tz_sess_{idx}", "Europe/London")
    assert len(mgr._session_tzs) == MAX_SESSIONS_TZ
    assert "tz_sess_0" not in mgr._session_tzs
    assert f"tz_sess_{MAX_SESSIONS_TZ + 11}" in mgr._session_tzs


def main() -> int:
    tests = [
        test_timezone_queries_and_switch,
        test_absolute_and_relative_reminders_and_atomic_pop,
        test_help_list_cancel_and_unrelated_messages,
        test_memory_bounds_label_truncation_session_eviction_and_xss_safety,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} REMINDER TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
