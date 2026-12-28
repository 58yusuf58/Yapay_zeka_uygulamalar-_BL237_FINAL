"""
Hafif, Saf Stdlib Oturum Saat Dilimi ve Bellek Sınırlı Hatırlatıcı Yöneticisi (`bilgem_core.reminders`).

Özellikler:
  - Harici paket, arka plan thread'i, `threading.Timer` veya GPU/LLM çağrısı kullanmaz.
  - `zoneinfo.ZoneInfo` + yaygın bölgeler için `timezone(timedelta(...))` yedeği.
  - `threading.RLock` korumalı ve sıkı bellek sınırlı:
      * En fazla 50 oturum saat dilimi (`OrderedDict` LRU)
      * Oturum başına en fazla 20, global toplamda en fazla 100 aktif hatırlatıcı
      * Etiket uzunluğu en fazla 120 karakter
      * 48 saatten eski / süresi geçmiş kayıtların otomatik temizlenmesi
      * `pop_due()` ile zamanı gelenlerin atomik olarak silinerek teslimi
"""

from __future__ import annotations

import re
import threading
import uuid
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DEFAULT_TZ_NAME = "Europe/Istanbul"
MAX_SESSIONS_TZ = 50
MAX_REMINDERS_PER_SESSION = 20
MAX_REMINDERS_GLOBAL = 100
MAX_LABEL_CHARS = 120
MAX_AGE_SECONDS = 48 * 3600
MAX_PARSE_CHARS = 400

_TR_LOWER_MAP = str.maketrans({"I": "ı", "İ": "i", "Ğ": "ğ", "Ü": "ü", "Ş": "ş", "Ö": "ö", "Ç": "ç"})
_TR_ASCII_FOLD = str.maketrans({"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u"})

_TR_DAYS = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
_TR_MONTHS = [
    "", "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
    "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık",
]

# `ZoneInfoNotFoundError` durumunda yaygın bölgeler için sabit UTC sapması yedeği
_FALLBACK_UTC_OFFSETS: Dict[str, int] = {
    "Europe/Istanbul": 3,
    "Europe/London": 0,
    "Europe/Berlin": 1,
    "Europe/Paris": 1,
    "Europe/Moscow": 3,
    "UTC": 0,
    "America/New_York": -5,
    "Asia/Tokyo": 9,
    "Asia/Dubai": 4,
}

# Türkçe şehir/bölge -> (IANA TZ, kullanıcı dostu ad)
_CITY_TZ_ENTRIES: Tuple[Tuple[str, str, str], ...] = (
    ("istanbul", "Europe/Istanbul", "İstanbul (Europe/Istanbul)"),
    ("turkiye", "Europe/Istanbul", "Türkiye (Europe/Istanbul)"),
    ("ankara", "Europe/Istanbul", "Türkiye (Europe/Istanbul)"),
    ("izmir", "Europe/Istanbul", "Türkiye (Europe/Istanbul)"),
    ("londra", "Europe/London", "Londra (Europe/London)"),
    ("london", "Europe/London", "Londra (Europe/London)"),
    ("ingiltere", "Europe/London", "Londra (Europe/London)"),
    ("berlin", "Europe/Berlin", "Berlin (Europe/Berlin)"),
    ("almanya", "Europe/Berlin", "Berlin (Europe/Berlin)"),
    ("paris", "Europe/Paris", "Paris (Europe/Paris)"),
    ("fransa", "Europe/Paris", "Paris (Europe/Paris)"),
    ("tokyo", "Asia/Tokyo", "Tokyo (Asia/Tokyo)"),
    ("japonya", "Asia/Tokyo", "Tokyo (Asia/Tokyo)"),
    ("new york", "America/New_York", "New York (America/New_York)"),
    ("moskova", "Europe/Moscow", "Moskova (Europe/Moscow)"),
    ("dubai", "Asia/Dubai", "Dubai (Asia/Dubai)"),
    ("utc", "UTC", "UTC"),
    ("gmt", "UTC", "UTC"),
)

_WS_RE = re.compile(r"\s+")
_EXPLICIT_WEB_RE = re.compile(r"(web'?de\s*ara|internette\s*ara|search\s+the\s+web)", re.IGNORECASE)
_NON_REMINDER_RE = re.compile(
    r"(\bakilli\s+saat|\bkol\s+saati|\bduvar\s+saati|\bsaat\s+surdu|\bsaatlik\b|\bsaat\s+calistim|\bsaat\s+uyudum)",
    re.IGNORECASE,
)
_TZ_SET_VERB_RE = re.compile(
    r"(\bsaatimi\b|\bsaat\s*dilim\w*|\bayarla\w*|\bdegistir\w*|\byap\b|\bdon\b|\bgec\b|\bgore\s+ayarla)",
    re.IGNORECASE,
)
_REMINDER_WORD_RE = re.compile(
    r"(\bhatirlatici\w*|\bhatirlat\w*|\balarm\w*|\bbildirim\w*|\bbildiri\w*|\bzamanlayici\w*|\buyar\w*|\bhaber\s+ver\w*)",
    re.IGNORECASE,
)
_CANCEL_WORD_RE = re.compile(r"(\biptal\w*|\bsil\b|\btemizle\w*|\bkapat\w*|\bkaldir\w*)", re.IGNORECASE)
_LIST_WORD_RE = re.compile(r"(\bneler\b|\bliste\w*|\bgoster\w*|\baktif\b|\bkac\s+tane|\bvar\s*mi)", re.IGNORECASE)
_CAPABILITY_RE = re.compile(r"(\bkurabilir|\batabilir|\byapabilir|\bmisin\b|\bmusun\b|\bnasil\b|\bvar\s*mi)", re.IGNORECASE)
_RELATIVE_TIME_RE = re.compile(
    r"\b(\d{1,3})\s*(saniye|sn|dakika|dk|saat)\s*(sonra|icinde)\b",
    re.IGNORECASE,
)
_HHMM_RE = re.compile(r"\b([01]?\d|2[0-3])\s*:\s*([0-5]\d)\b")
_SAAT_HOUR_RE = re.compile(r"\bsaat\s*([01]?\d|2[0-3])(?:\s*[:.]\s*([0-5]\d))?(?:\s*'?(?:da|de|ta|te))?\b", re.IGNORECASE)
_TOMORROW_RE = re.compile(r"\byarin\b", re.IGNORECASE)
_DATE_MATH_RE = re.compile(r"\b(\d{1,4})\s*gun\s*(sonra|once)\b", re.IGNORECASE)
_DIRECT_DT_RE = re.compile(
    r"(saat\s*kac|kac\s*saat\s*su\s*an|su\s*an\s*saat|turkiye\s*saati|yerel\s*saat|what\s+time|"
    r"bugunun\s*tarihi|bugun\s*(?:tarih|ayin\s*kaci|gunlerden\s*ne|hangi\s*gun)|"
    r"tarih\s*(?:kac|nedir|ne\b)|hangi\s*tarih|ayin\s*kaci|gunlerden\s*ne|haftanin\s*hangi\s*gunu|"
    r"\d+\s*gun\s*(sonra|once))",
    re.IGNORECASE,
)
_ACTION_BLOCK_FOR_DT_RE = re.compile(
    r"(\bayarla\w*|\bdegistir\w*|\bkur\w*|\bbildirim\w*|\bbildiri\w*|\bhatirlat\w*|"
    r"\balarm\w*|\bzamanlayici\w*|\bgeri\s*sayim\w*|\bfark\w*|\bdonustur\w*|\bcevir\w*|\boldugunda\b)",
    re.IGNORECASE,
)
_LABEL_NOISE_RE = re.compile(
    r"\b(bana|lutfen|lütfen|bir|tane|saat|oldugunda|olduğunda|yarin|yarın|icin|için|"
    r"bildiri\w*|bıldırı\w*|bildirim\w*|hatirlat\w*|hatırlat\w*|alarm\w*|zamanlayici\w*|zamanlayıcı\w*|"
    r"kur\w*|atabilir\w*|atabılır\w*|kurabilir\w*|uyar\w*|haber\s+ver\w*|misin|mısın|musun|müsün|edebilir|verir)\b",
    re.IGNORECASE,
)


def _fold(text: str) -> str:
    low = str(text or "").translate(_TR_LOWER_MAP).lower()
    return _WS_RE.sub(" ", low).strip().translate(_TR_ASCII_FOLD)


def resolve_timezone(tz_name: str) -> Tuple[Any, str]:
    """`zoneinfo.ZoneInfo` döndürür; sistemde tzdata yoksa yaygın bölgeler için UTC sapması yedeği sunar."""
    clean = (tz_name or DEFAULT_TZ_NAME).strip() or DEFAULT_TZ_NAME
    try:
        return ZoneInfo(clean), clean
    except (ZoneInfoNotFoundError, Exception):
        hours = _FALLBACK_UTC_OFFSETS.get(clean)
        if hours is not None:
            return timezone(timedelta(hours=hours)), clean
        return timezone(timedelta(hours=3)), DEFAULT_TZ_NAME


def _find_city_tz(folded_text: str) -> Optional[Tuple[str, str]]:
    for key, tz_id, display in _CITY_TZ_ENTRIES:
        if re.search(rf"\b{re.escape(key)}\w*\b", folded_text):
            return tz_id, display
    return None


def _friendly_tz_label(tz_name: str) -> str:
    for _, tz_id, display in _CITY_TZ_ENTRIES:
        if tz_id == tz_name:
            return display
    return tz_name


def _format_tr_datetime(dt_local: datetime) -> Tuple[str, str]:
    day_name = _TR_DAYS[dt_local.weekday()]
    month_name = _TR_MONTHS[dt_local.month]
    date_tr = f"{dt_local.day} {month_name} {dt_local.year}, {day_name}"
    time_tr = dt_local.strftime("%H:%M")
    return date_tr, time_tr


def _extract_clean_label(original_text: str, time_spans: List[Tuple[int, int]]) -> str:
    """Kullanıcının orijinal metninden zaman ve komut sözcüklerini çıkarıp sade etiketi (<=120 krk) döndürür."""
    # Orijinal metinden zaman kalıplarını temizle
    cleaned = str(original_text or "")
    cleaned = _RELATIVE_TIME_RE.sub(" ", cleaned)
    cleaned = _HHMM_RE.sub(" ", cleaned)
    cleaned = _SAAT_HOUR_RE.sub(" ", cleaned)
    # Ekleriyle kalan kesme/ek parçalarını temizle
    cleaned = re.sub(r"['’](?:da|de|ta|te|a|e)\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = _LABEL_NOISE_RE.sub(" ", cleaned)
    cleaned = re.sub(r"^[?.,!:;\-\s]+|[?.,!:;\-\s]+$", "", _WS_RE.sub(" ", cleaned)).strip()
    if len(cleaned) < 2:
        return "Hatırlatıcı"
    return cleaned[:MAX_LABEL_CHARS]


class ReminderManager:
    """Thread-safe (`RLock`), bellek sınırlı oturum saat dilimi ve hatırlatıcı yöneticisi."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._session_tzs: "OrderedDict[str, str]" = OrderedDict()
        self._reminders: Dict[str, List[Dict[str, Any]]] = {}

    @staticmethod
    def _now_utc(now: Optional[datetime] = None) -> datetime:
        if now is None:
            return datetime.now(timezone.utc)
        if now.tzinfo is None:
            return now.replace(tzinfo=timezone.utc)
        return now.astimezone(timezone.utc)

    def _prune_unlocked(self, now_utc: datetime) -> None:
        """48 saatten eski kayıtları ve boş oturum anahtarlarını bellekten hemen temizler."""
        cutoff_age = now_utc - timedelta(seconds=MAX_AGE_SECONDS)
        empty_sids: List[str] = []
        for sid, items in self._reminders.items():
            kept = [
                it for it in items
                if it["created_at_utc"] >= cutoff_age and it["trigger_at_utc"] >= cutoff_age
            ]
            if kept:
                self._reminders[sid] = kept
            else:
                empty_sids.append(sid)
        for sid in empty_sids:
            self._reminders.pop(sid, None)

    def _total_count_unlocked(self) -> int:
        return sum(len(items) for items in self._reminders.values())

    def get_timezone(self, session_id: str) -> str:
        sid = (session_id or "default").strip() or "default"
        with self._lock:
            tz_name = self._session_tzs.get(sid, DEFAULT_TZ_NAME)
            if sid in self._session_tzs:
                self._session_tzs.move_to_end(sid)
            return tz_name

    def set_timezone(self, session_id: str, tz_name: str) -> str:
        sid = (session_id or "default").strip() or "default"
        _, resolved = resolve_timezone(tz_name)
        with self._lock:
            self._session_tzs[sid] = resolved
            self._session_tzs.move_to_end(sid)
            while len(self._session_tzs) > MAX_SESSIONS_TZ:
                self._session_tzs.popitem(last=False)
            return resolved

    def add_reminder(
        self,
        session_id: str,
        label: str,
        trigger_at_utc: datetime,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        sid = (session_id or "default").strip() or "default"
        now_u = self._now_utc(now)
        trig_u = self._now_utc(trigger_at_utc)
        safe_label = _WS_RE.sub(" ", str(label or "")).strip()[:MAX_LABEL_CHARS] or "Hatırlatıcı"

        with self._lock:
            self._prune_unlocked(now_u)
            cur_list = self._reminders.get(sid, [])
            if len(cur_list) >= MAX_REMINDERS_PER_SESSION:
                raise ValueError(
                    f"Bu oturumda en fazla {MAX_REMINDERS_PER_SESSION} aktif hatırlatıcı tanımlanabilir."
                )
            if self._total_count_unlocked() >= MAX_REMINDERS_GLOBAL:
                raise ValueError(
                    f"Sunucu genelinde aktif hatırlatıcı üst sınırına ({MAX_REMINDERS_GLOBAL}) ulaşıldı."
                )
            tz_name = self._session_tzs.get(sid, DEFAULT_TZ_NAME)
            tz_obj, tz_resolved = resolve_timezone(tz_name)
            rec: Dict[str, Any] = {
                "id": f"rem_{uuid.uuid4().hex[:10]}",
                "session_id": sid,
                "label": safe_label,
                "trigger_at_utc": trig_u,
                "created_at_utc": now_u,
                "tz_name": tz_resolved,
            }
            self._reminders.setdefault(sid, []).append(rec)
            self._reminders[sid].sort(key=lambda r: r["trigger_at_utc"])
            return self._serialize_item(rec, tz_obj)

    @staticmethod
    def _serialize_item(rec: Dict[str, Any], tz_obj: Any) -> Dict[str, Any]:
        local_dt = rec["trigger_at_utc"].astimezone(tz_obj)
        date_tr, time_tr = _format_tr_datetime(local_dt)
        return {
            "id": rec["id"],
            "label": rec["label"],
            "tz": rec["tz_name"],
            "trigger_at_iso": local_dt.isoformat(),
            "date_local": date_tr,
            "time_local": time_tr,
        }

    def list_reminders(self, session_id: str, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
        sid = (session_id or "default").strip() or "default"
        now_u = self._now_utc(now)
        with self._lock:
            self._prune_unlocked(now_u)
            tz_name = self._session_tzs.get(sid, DEFAULT_TZ_NAME)
            tz_obj, _ = resolve_timezone(tz_name)
            items = self._reminders.get(sid, [])
            return [self._serialize_item(r, tz_obj) for r in items]

    def active_count(self, session_id: str, now: Optional[datetime] = None) -> int:
        sid = (session_id or "default").strip() or "default"
        now_u = self._now_utc(now)
        with self._lock:
            self._prune_unlocked(now_u)
            return len(self._reminders.get(sid, []))

    def pop_due(self, session_id: str, now: Optional[datetime] = None) -> Tuple[List[Dict[str, Any]], int]:
        """Zamanı gelen hatırlatıcıları atomik olarak listeden SİLEREK döndürür."""
        sid = (session_id or "default").strip() or "default"
        now_u = self._now_utc(now)
        with self._lock:
            self._prune_unlocked(now_u)
            items = self._reminders.get(sid, [])
            if not items:
                return [], 0
            tz_name = self._session_tzs.get(sid, DEFAULT_TZ_NAME)
            tz_obj, _ = resolve_timezone(tz_name)
            due_recs: List[Dict[str, Any]] = []
            keep_recs: List[Dict[str, Any]] = []
            for r in items:
                if r["trigger_at_utc"] <= now_u:
                    due_recs.append(r)
                else:
                    keep_recs.append(r)
            if keep_recs:
                self._reminders[sid] = keep_recs
            else:
                self._reminders.pop(sid, None)
            return [self._serialize_item(r, tz_obj) for r in due_recs], len(keep_recs)

    def delete_reminders(self, session_id: str, reminder_id: Optional[str] = None) -> Tuple[int, int]:
        """Tek bir hatırlatıcıyı (`reminder_id`) veya oturumdaki tüm kayıtları siler."""
        sid = (session_id or "default").strip() or "default"
        with self._lock:
            items = self._reminders.get(sid, [])
            if not items:
                return 0, 0
            if reminder_id:
                rem_id = reminder_id.strip()
                kept = [r for r in items if r["id"] != rem_id]
                deleted = len(items) - len(kept)
                if kept:
                    self._reminders[sid] = kept
                else:
                    self._reminders.pop(sid, None)
                return deleted, len(kept)
            deleted = len(items)
            self._reminders.pop(sid, None)
            return deleted, 0

    def clear_session(self, session_id: str) -> None:
        sid = (session_id or "default").strip() or "default"
        with self._lock:
            self._reminders.pop(sid, None)
            self._session_tzs.pop(sid, None)

    def try_handle(
        self,
        message: str,
        session_id: str,
        now: Optional[datetime] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Saat dilimi ayarı, doğrudan saat/tarih sorusu ve oturum içi hatırlatıcı/alarm
        komutlarını LLM/GPU kullanmadan milisaniyede çözer. Alakasız mesajlarda `None` döner.
        """
        raw = (message or "").strip()
        if not raw or len(raw) > MAX_PARSE_CHARS:
            return None

        folded = _fold(raw)
        if not folded or _EXPLICIT_WEB_RE.search(folded):
            return None

        has_rem_word = bool(_REMINDER_WORD_RE.search(folded))
        city_match = _find_city_tz(folded)
        has_tz_verb = bool(_TZ_SET_VERB_RE.search(folded))

        # Alakasız günlük 'saat' kullanımları ('akıllı saat öner', 'sınav 2 saat sürdü' vb.) -> LLM'e bırak
        if _NON_REMINDER_RE.search(folded) and not has_rem_word and not has_tz_verb:
            return None

        now_u = self._now_utc(now)

        # 1) Oturum saat dilimini değiştirme ('saatimi londra saatine göre ayarla', 'saat dilimini istanbul yap')
        if city_match and has_tz_verb and ("saat" in folded or "dilim" in folded or "zaman" in folded):
            tz_id, tz_disp = city_match
            resolved_tz = self.set_timezone(session_id, tz_id)
            tz_obj, _ = resolve_timezone(resolved_tz)
            cur_local = now_u.astimezone(tz_obj)
            date_tr, time_tr = _format_tr_datetime(cur_local)
            cnt = self.active_count(session_id, now=now_u)
            answer = (
                f"Oturum saat dilimi **{tz_disp}** olarak güncellendi.\n\n"
                f"- **Güncel saat:** **{time_tr}** (`{date_tr}`)\n"
                f"- *Not: Cihaz/Windows saatinizi değil, yalnızca bu uygulamadaki oturum saat dilimini güncelledim.*"
            )
            return {"action": "set_timezone", "answer": answer, "tz": resolved_tz, "active_count": cnt}

        # 2) Hatırlatıcı / alarm iptal etme
        if has_rem_word and _CANCEL_WORD_RE.search(folded):
            deleted, remaining = self.delete_reminders(session_id)
            tz_name = self.get_timezone(session_id)
            if deleted > 0:
                answer = f"Oturumunuzdaki **{deleted}** aktif hatırlatıcı/alarm iptal edildi."
            else:
                answer = "İptal edilecek aktif bir hatırlatıcınız bulunmuyor."
            return {"action": "cancel_reminders", "answer": answer, "tz": tz_name, "active_count": remaining}

        # 3) Aktif hatırlatıcıları listeleme
        if has_rem_word and _LIST_WORD_RE.search(folded) and not _RELATIVE_TIME_RE.search(folded) and not _HHMM_RE.search(folded) and not _SAAT_HOUR_RE.search(folded):
            items = self.list_reminders(session_id, now=now_u)
            tz_name = self.get_timezone(session_id)
            if not items:
                answer = f"Şu anda aktif hatırlatıcınız bulunmuyor *(aktif saat dilimi: `{tz_name}`)*."
            else:
                lines = [f"**Aktif Hatırlatıcılarınız ({len(items)} · `{tz_name}`):**"]
                for idx, it in enumerate(items, start=1):
                    lines.append(f"{idx}. **{it['time_local']}** ({it['date_local']}) — {it['label']}")
                answer = "\n".join(lines)
            return {"action": "list_reminders", "answer": answer, "tz": tz_name, "active_count": len(items)}

        # 4) Hatırlatıcı / alarm kurma (göreli süre veya kesin saat)
        rel_m = _RELATIVE_TIME_RE.search(folded)
        hhmm_m = _HHMM_RE.search(folded)
        saat_m = _SAAT_HOUR_RE.search(folded)
        has_trigger_cue = (
            has_rem_word
            or ("oldugunda" in folded and (hhmm_m or saat_m))
            or (bool(_TOMORROW_RE.search(folded)) and bool(hhmm_m))
            or ("kur" in folded and (rel_m or hhmm_m or saat_m))
        )
        if has_trigger_cue and (rel_m or hhmm_m or saat_m):
            tz_name = self.get_timezone(session_id)
            tz_obj, _ = resolve_timezone(tz_name)
            now_local = now_u.astimezone(tz_obj)
            trigger_local: Optional[datetime] = None

            if rel_m:
                amount = int(rel_m.group(1))
                unit = rel_m.group(2).lower()
                if amount <= 0:
                    return {
                        "action": "reminder_error",
                        "answer": "Lütfen 0'dan büyük bir süre belirtin (ör. `5 dakika sonra hatırlat`).",
                        "tz": tz_name,
                        "active_count": self.active_count(session_id, now=now_u),
                    }
                if unit in ("saniye", "sn"):
                    delta = timedelta(seconds=amount)
                elif unit in ("dakika", "dk"):
                    delta = timedelta(minutes=amount)
                else:
                    delta = timedelta(hours=amount)
                if delta.total_seconds() > MAX_AGE_SECONDS:
                    return {
                        "action": "reminder_error",
                        "answer": "Oturum içi hatırlatıcı en fazla 48 saat ileriye kurulabilir.",
                        "tz": tz_name,
                        "active_count": self.active_count(session_id, now=now_u),
                    }
                trigger_local = now_local + delta
            else:
                if hhmm_m:
                    hour, minute = int(hhmm_m.group(1)), int(hhmm_m.group(2))
                else:
                    assert saat_m is not None
                    hour = int(saat_m.group(1))
                    minute = int(saat_m.group(2) or 0)
                cand = now_local.replace(hour=hour, minute=minute, second=0, microsecond=0)
                if _TOMORROW_RE.search(folded) or cand <= now_local:
                    cand = cand + timedelta(days=1)
                trigger_local = cand

            label = _extract_clean_label(raw, [])
            try:
                created = self.add_reminder(
                    session_id=session_id,
                    label=label,
                    trigger_at_utc=trigger_local.astimezone(timezone.utc),
                    now=now_u,
                )
            except ValueError as exc:
                return {
                    "action": "reminder_limit",
                    "answer": str(exc),
                    "tz": tz_name,
                    "active_count": self.active_count(session_id, now=now_u),
                }

            cnt = self.active_count(session_id, now=now_u)
            answer = (
                f"Hatırlatıcı kuruldu: **{created['time_local']}** ({created['date_local']} · `{tz_name}`) — **{created['label']}**.\n\n"
                "*Not: Bu sekme ve Colab oturumu açık kaldığı sürece hatırlatılır (7/24 bulut push değildir).*"
            )
            return {
                "action": "create_reminder",
                "answer": answer,
                "reminder": created,
                "tz": tz_name,
                "active_count": cnt,
            }

        # 5) Yetenek sorusu ('alarm kurabilir misin?', 'bildirim atabilir misin?')
        if has_rem_word and _CAPABILITY_RE.search(folded):
            tz_name = self.get_timezone(session_id)
            cnt = self.active_count(session_id, now=now_u)
            answer = (
                "Evet, bu sohbet oturumu içinde hafif hatırlatıcı ve tarayıcı bildirimi kurabilirim "
                f"*(aktif saat dilimi: `{tz_name}`)*.\n\n"
                "Örnekler:\n"
                "- `15 dakika sonra su iç hatırlat`\n"
                "- `saat 20:30'da toplantı hatırlat`\n\n"
                "*Not: Bu sekme ve Colab oturumu açık kaldığı sürece hatırlatılır (7/24 bulut push değildir).*"
            )
            return {"action": "reminder_help", "answer": answer, "tz": tz_name, "active_count": cnt}

        # 6) Doğrudan saat / tarih sorusu (şehir belirtildiyse o şehir, yoksa aktif oturum TZ)
        if _DIRECT_DT_RE.search(folded) and not _ACTION_BLOCK_FOR_DT_RE.search(folded):
            session_tz = self.get_timezone(session_id)
            target_tz = city_match[0] if city_match else session_tz
            tz_obj, resolved_tz = resolve_timezone(target_tz)
            cur_local = now_u.astimezone(tz_obj)
            cnt = self.active_count(session_id, now=now_u)

            m_delta = _DATE_MATH_RE.search(folded)
            if m_delta:
                days = int(m_delta.group(1))
                direction = m_delta.group(2)
                target_dt = cur_local + timedelta(days=days if direction == "sonra" else -days)
                date_tr, _ = _format_tr_datetime(target_dt)
                dir_tr = "sonra" if direction == "sonra" else "önce"
                answer = (
                    f"Bugünden **{days} gün {dir_tr}**: **{date_tr}** "
                    f"(`{target_dt.strftime('%d.%m.%Y')}` · `{resolved_tz}`)."
                )
            elif any(k in folded for k in ("saat kac", "su an saat", "turkiye saati", "yerel saat", "what time")):
                date_tr, _ = _format_tr_datetime(cur_local)
                time_sec = cur_local.strftime("%H:%M:%S")
                tz_lbl = _friendly_tz_label(resolved_tz)
                answer = f"Güncel saat (**{tz_lbl}**): **{time_sec}** (`{date_tr}`)."
            else:
                date_tr, _ = _format_tr_datetime(cur_local)
                time_sec = cur_local.strftime("%H:%M:%S")
                tz_lbl = _friendly_tz_label(resolved_tz)
                answer = f"Bugünün tarihi (**{tz_lbl}**): **{date_tr}** (`{cur_local.strftime('%d.%m.%Y')}` · Saat `{time_sec}`)."

            return {"action": "datetime_query", "answer": answer, "tz": resolved_tz, "active_count": cnt}

        return None
