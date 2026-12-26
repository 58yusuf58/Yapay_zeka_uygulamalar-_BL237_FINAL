"""
Üç Katmanlı Oturum İzoleli Hibrit Sohbet Hafızası (`backend/memory.py`).

Ekstra GPU modeli indirmeden mevcut `BILGEM-AI/Bilge-embedding-1B` (CUDA) veya
uyumlu yerel Türkçe embedder ile her sohbet (`session_id`) için izole hafıza sunar:
  1. Çalışma Penceresi (Working Window): Son 8–10 mesaj (4–5 tur), token/karakter bütçeli
     doğru `user`/`assistant` rol sırasıyla modele verilir.
  2. Kalıcı Sohbet Gerçekleri & Kayan Özet (Facts & Rolling Summary): Pencere dışına
     düşen kullanıcı adı/hitap, kısıtlar, tercihler, proje/dil ve özel değerleri
     + eski turların kompakt kayan özetini saklar.
  3. Semantik Sohbet İçi Geri Çağırma (Semantic Turn Recall): Her oturumun eski
     (kullanıcı, asistan) tur çiftlerini ayrı vektör indeksinde tutar; 15–20 tur sonra
     geçmişe dönük sorularda ilgili eski turları çekip bağlama ekler.
  4. Zamir / Bağlam Çözümleyici (Coreference Resolver): "onu güncelle", "buna skor ekle",
     "daha kısasını yaz", "Dr. Doom değil mi?" gibi takip ifadelerini araçlara gitmeden
     önce hafızayla açık bir sorguya çevirir.
"""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

MAX_STORED_SESSIONS = 250
MAX_SESSION_TURNS = 100
MAX_HISTORY_MSG_CHARS = 1800
WORKING_WINDOW_CHAR_BUDGET = 7200
MAX_ROLLING_SUMMARY_ITEMS = 18

_TR_LOWER_MAP = str.maketrans({"I": "ı", "İ": "i", "Ğ": "ğ", "Ü": "ü", "Ş": "ş", "Ö": "ö", "Ç": "ç"})
_TR_ASCII_FOLD = str.maketrans({"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u"})
_TR_STOPWORDS = {
    "ve", "veya", "ile", "bir", "bu", "şu", "o", "mi", "mı", "mu", "mü",
    "ne", "nedir", "nasıl", "kaç", "için", "gibi", "daha", "çok", "en",
    "de", "da", "ki", "ya", "ise", "olan", "olarak", "hakkında", "bana",
    "bilgi", "ver", "söyle", "anlat", "lütfen",
}

_INTERROGATIVE_NON_NAMES = {
    "ne", "nedir", "neydi", "neymiş", "neyi", "kim", "kimdir", "bir", "iyiyim", "de", "da",
    "ve", "veya", "ile", "ya", "ki", "ama", "fakat", "hangisi", "hangi", "kaç", "kaçtı", "kaçtır",
    "nasıl", "nasılsın", "mi", "mı", "mu", "mü", "var", "yok", "bu", "şu",
    "burada", "sana", "bana", "kısa", "uzun", "yardım", "yardımcı", "oldu", "olsun",
}

# Takip / zamir ifadeleri
_CODE_UPDATE_PRONOUN_RE = re.compile(
    r"\b(onu\s+güncelle|bunu\s+güncelle|kodu\s+güncelle|önceki\s+kodu|yazdığın\s+kodu|"
    r"buna\s+[\wçğıöşü\s]{1,25}ekle|koda\s+[\wçğıöşü\s]{1,25}ekle|onu\s+düzelt|"
    r"onu\s+optimize\s+et|onu\s+refactor\s+et|daha\s+kısasını\s+yaz|kısasını\s+yaz)\b",
    flags=re.IGNORECASE,
)
_TURN_REFERENCE_RE = re.compile(
    r"(?:\b(\d{1,2})\s*\.\s*tur|\btur\s*#?\s*(\d{1,2})\b)",
    flags=re.IGNORECASE,
)
_FOLLOWUP_PRONOUN_RE = re.compile(
    r"^(?:peki\s+)?(?:onu|bunu|ona|buna|onun|bunun|o\s+konuda|daha\s+kısa|kısaca|devam\s+et|örnek\s+ver)\b",
    flags=re.IGNORECASE,
)


def _tr_lower(text: str) -> str:
    return str(text or "").translate(_TR_LOWER_MAP).lower()


def _kw_overlap(query: str, doc: str) -> float:
    q_words = {
        w.translate(_TR_ASCII_FOLD)
        for w in re.findall(r"[a-zçğıöşü0-9]{2,}", _tr_lower(query))
        if w not in _TR_STOPWORDS
    }
    if not q_words:
        return 0.0
    d_words = {
        w.translate(_TR_ASCII_FOLD)
        for w in re.findall(r"[a-zçğıöşü0-9]{2,}", _tr_lower(doc))
        if w not in _TR_STOPWORDS
    }
    if not d_words:
        return 0.0
    matched = 0.0
    for qw in q_words:
        if qw in d_words:
            matched += 1.0
        elif len(qw) >= 4 and any(dw.startswith(qw[:5]) or qw.startswith(dw[:5]) for dw in d_words if len(dw) >= 4):
            matched += 0.75
    return min(1.0, matched / len(q_words))


def _extract_code_block(text: str) -> Optional[Tuple[str, str]]:
    m = re.search(r"```([\w#+-]*)\n([\s\S]*?)```", text or "")
    if not m:
        return None
    lang = (m.group(1) or "code").strip().lower() or "code"
    return lang, m.group(2).rstrip()


def extract_facts_from_text(text: str) -> Dict[str, str]:
    """
    Kullanıcı mesajından kalıcı sohbet gerçeklerini çıkarır:
    isim/hitap, kod yorum kısıtı, favori renk, özel sayı, proje/dil ve genel tercihler.
    """
    raw = (text or "").strip()
    if not raw:
        return {}
    found: Dict[str, str] = {}

    # 1) İsim / Hitap ("Bana Kaptan de", "Benim adım Deniz", "İsmim Ali")
    nick_m = re.search(
        r"bana\s+[\"']?([A-ZÇĞİÖŞÜa-zçğıöşü0-9_-]{2,24})[\"']?\s+(?:de|diye\s+hitap\s+et|olarak\s+hitap\s+et)\b",
        raw,
        flags=re.IGNORECASE,
    )
    if nick_m:
        cand = nick_m.group(1).strip()
        if _tr_lower(cand) not in _INTERROGATIVE_NON_NAMES:
            found["kullanici_adi"] = cand[0].upper() + cand[1:]
    else:
        name_m = re.search(
            r"(?:benim\s+adım|adım|ismim)\s+[\"']?([A-ZÇĞİÖŞÜa-zçğıöşü]{2,24})[\"']?(?:\b|[.,!?])",
            raw,
            flags=re.IGNORECASE,
        )
        if name_m:
            cand = name_m.group(1).strip()
            if _tr_lower(cand) not in _INTERROGATIVE_NON_NAMES:
                found["kullanici_adi"] = cand[0].upper() + cand[1:]

    # 2) Kod yorum / yazım kısıtları
    low = _tr_lower(raw)
    if re.search(
        r"(kodlarda|kod\s+yazarken|tüm\s+kodlarda).{0,25}(yalnızca|sadece|hep|daima).{0,20}türkçe\s+yorum",
        low,
    ) or re.search(r"(yalnızca|sadece)\s+türkçe\s+yorum\s+(yaz|kullan|ekle)", low):
        found["kod_yorum_kisiti"] = "Kodlarda yalnızca Türkçe yorum satırı yaz"
    elif re.search(r"yorum(lar|ları)?\s+türkçe\s+olsun", low):
        found["kod_yorum_kisiti"] = "Kodlarda yalnızca Türkçe yorum satırı yaz"

    # 3) Favori renk ("favori rengim turkuaz", "en sevdiğim renk mor")
    color_m = re.search(
        r"(?:favori\s+rengim|en\s+sevdiğim\s+renk)\s*[:=]?\s*([A-ZÇĞİÖŞÜa-zçğıöşü]{2,24})",
        raw,
        flags=re.IGNORECASE,
    )
    if color_m:
        col = color_m.group(1).strip()
        if _tr_lower(col) not in _INTERROGATIVE_NON_NAMES:
            found["favori_renk"] = col.lower()

    # 4) Özel / şanslı sayı ("sayım 42", "şanslı sayım 42", "uğurlu sayım 42", "hatırlaman gereken sayı 42")
    num_m = re.search(
        r"(?:şanslı\s+sayım|uğurlu\s+sayım|favori\s+sayım|özel\s+sayım|hatırlaman\s+gereken\s+sayı|sayım|numaram)\s*[:=]?\s*(-?\d+(?:[.,]\d+)?)",
        raw,
        flags=re.IGNORECASE,
    )
    if num_m:
        found["ozel_sayi"] = num_m.group(1).strip()

    # 5) Proje / tercih edilen programlama dili
    lang_m = re.search(
        r"(?:projemde|tercih\s+ettiğim\s+dil|kullandığım\s+dil|programlama\s+dilim)\s*[:=]?\s*(Python|JavaScript|TypeScript|C#|Java|Rust|Go|C\+\+|HTML/JS)",
        raw,
        flags=re.IGNORECASE,
    )
    if lang_m:
        found["proje_dili"] = lang_m.group(1).strip()

    # 6) Kullanıcı rolü / mesleği
    role_m = re.search(
        r"(bilgisayar\s+mühendisliği\s+öğrencisiyim|yazılım\s+mühendisiyim|yazılım\s+geliştiriciyim|veri\s+bilimcisiyim|öğrenciyim)",
        raw,
        flags=re.IGNORECASE,
    )
    if role_m:
        found["kullanici_rolu"] = role_m.group(1).strip()

    # 7) Genel üslup / yanıt kısıtı
    if re.search(r"(her\s+zaman|daima|hep)\s+(kısa|özlü|madde\s+madde)\s+(yaz|yanıtla|cevap\s+ver|anlat)", low):
        found["uslup_kisiti"] = "Kısa ve özlü yanıt ver"

    return found


@dataclass
class TurnRecord:
    """Tek bir (kullanıcı, asistan) tur kaydı."""

    turn_index: int
    user: str
    assistant: str
    mode: str = "genel"
    timestamp: float = field(default_factory=time.time)
    code_lang: Optional[str] = None
    code_snippet: Optional[str] = None


@dataclass
class CoreferenceResolution:
    """Zamir/bağlam çözümleme sonucu."""

    original: str
    resolved: str
    was_resolved: bool = False
    referenced_code: Optional[Tuple[str, str]] = None
    referenced_turn_index: Optional[int] = None
    reason: str = ""


@dataclass
class SessionMemoryState:
    """Tek bir `session_id` için tamamen izole 3 katmanlı hafıza durumu."""

    session_id: str
    turns: List[TurnRecord] = field(default_factory=list)
    facts: Dict[str, str] = field(default_factory=dict)
    rolling_summary: List[str] = field(default_factory=list)
    turn_embeddings: Optional[torch.Tensor] = None
    last_topic: str = ""
    last_code: Optional[Tuple[str, str]] = None
    updated_at: float = field(default_factory=time.time)


class ThreeLayerMemoryManager:
    """
    Oturum başına izole 3 katmanlı hafıza yöneticisi.
    Mevcut `Bilge-embedding-1B` (veya yerel uyumlu embedder) dışında hiçbir ek model indirmez.
    """

    def __init__(
        self,
        embedder_provider: Callable[[], Any],
        window_size: int = 10,
    ) -> None:
        self._embedder_provider = embedder_provider
        self._window_size = max(4, int(window_size))
        self._lock = threading.Lock()
        self._sessions: "OrderedDict[str, SessionMemoryState]" = OrderedDict()

    @property
    def window_size(self) -> int:
        return self._window_size

    def _get_or_create_unlocked(self, session_id: str) -> SessionMemoryState:
        sid = session_id.strip()
        if sid in self._sessions:
            st = self._sessions[sid]
            self._sessions.move_to_end(sid)
            st.updated_at = time.time()
            return st
        st = SessionMemoryState(session_id=sid)
        self._sessions[sid] = st
        while len(self._sessions) > MAX_STORED_SESSIONS:
            self._sessions.popitem(last=False)
        return st

    def _embed_text(self, text: str) -> Optional[torch.Tensor]:
        embedder = self._embedder_provider()
        if embedder is None or not text.strip():
            return None
        try:
            vec = embedder.encode_document(
                [text[:1200]], convert_to_tensor=True, normalize_embeddings=True
            )
            return vec.detach().cpu().float()
        except Exception as exc:
            print(f"[BİLGE DEBUG] [memory:embed] Tur vektörleştirme hatası: {exc}", flush=True)
            return None

    def _embed_query(self, text: str) -> Optional[torch.Tensor]:
        embedder = self._embedder_provider()
        if embedder is None or not text.strip():
            return None
        try:
            vec = embedder.encode_query(
                [text[:800]], convert_to_tensor=True, normalize_embeddings=True
            )
            return vec.detach().cpu().float()
        except Exception as exc:
            print(f"[BİLGE DEBUG] [memory:query_embed] Sorgu vektörleştirme hatası: {exc}", flush=True)
            return None

    def _summarize_turn_line(self, turn: TurnRecord) -> str:
        u_short = re.sub(r"\s+", " ", turn.user).strip()[:110]
        a_plain = re.sub(r"```[\s\S]*?```", "[kod]", turn.assistant)
        a_short = re.sub(r"\s+", " ", a_plain).strip()[:110]
        code_tag = f" [kod:{turn.code_lang}]" if turn.code_lang else ""
        return f"Tur #{turn.turn_index} ({turn.mode}){code_tag}: Kullanıcı '{u_short}' -> Asistan '{a_short}'"

    def _rebuild_rolling_summary_unlocked(self, st: SessionMemoryState) -> None:
        window_turns = max(2, self._window_size // 2)
        if len(st.turns) <= window_turns:
            st.rolling_summary = []
            return
        older_turns = st.turns[:-window_turns]
        lines = [self._summarize_turn_line(t) for t in older_turns[-MAX_ROLLING_SUMMARY_ITEMS:]]
        st.rolling_summary = lines

    def _append_turn_unlocked(
        self,
        st: SessionMemoryState,
        user_msg: str,
        assistant_msg: str,
        mode: str = "genel",
    ) -> TurnRecord:
        u_clean = (user_msg or "").strip()[:MAX_HISTORY_MSG_CHARS]
        a_clean = (assistant_msg or "").strip()[:MAX_HISTORY_MSG_CHARS]
        extracted = extract_facts_from_text(u_clean)
        if extracted:
            st.facts.update(extracted)

        code_info = _extract_code_block(a_clean)
        if code_info:
            st.last_code = code_info

        if len(u_clean) >= 8:
            st.last_topic = re.sub(r"\s+", " ", u_clean)[:140]

        next_idx = (st.turns[-1].turn_index + 1) if st.turns else 1
        rec = TurnRecord(
            turn_index=next_idx,
            user=u_clean,
            assistant=a_clean,
            mode=mode,
            code_lang=code_info[0] if code_info else None,
            code_snippet=code_info[1][:1400] if code_info else None,
        )
        st.turns.append(rec)

        is_no_llm_stub = "aktif qwen3-8b bağlı değil" in _tr_lower(a_clean)
        pair_text = (
            f"Tur {rec.turn_index} ({mode}): {u_clean}"
            if is_no_llm_stub
            else f"Tur {rec.turn_index} ({mode}): {u_clean}\nYanıt: {a_clean[:700]}"
        )
        emb = self._embed_text(pair_text)
        if emb is not None:
            if st.turn_embeddings is None:
                st.turn_embeddings = emb
            else:
                st.turn_embeddings = torch.cat([st.turn_embeddings, emb], dim=0)

        # Kapasite sınırı (en eski turları temizle, gerçekler kalıcı kalsın)
        if len(st.turns) > MAX_SESSION_TURNS:
            overflow = len(st.turns) - MAX_SESSION_TURNS
            st.turns = st.turns[overflow:]
            if st.turn_embeddings is not None and st.turn_embeddings.shape[0] > MAX_SESSION_TURNS:
                st.turn_embeddings = st.turn_embeddings[overflow:]

        self._rebuild_rolling_summary_unlocked(st)
        st.updated_at = time.time()
        return rec

    def sync_from_client_history(
        self,
        session_id: Optional[str],
        raw_history: Optional[Sequence[Any]],
        mode: str = "genel",
    ) -> None:
        """
        İstemcinin `localStorage` geçmişini arka uç hafızasıyla senkronize eder.
        Sunucu zaten daha zengin (eski turlu) hafızaya sahipse eski turları/gerçekleri
        ASLA ezmez; yalnızca yeni gerçekleri çıkarır ve eksik turları tamamlar.
        """
        if not raw_history:
            return
        cleaned: List[Dict[str, str]] = []
        for item in raw_history:
            if isinstance(item, dict):
                role = str(item.get("role", "")).strip().lower()
                content = str(item.get("content", "")).strip()
            else:
                role = str(getattr(item, "role", "")).strip().lower()
                content = str(getattr(item, "content", "")).strip()
            if role in ("user", "assistant") and content:
                cleaned.append({"role": role, "content": content[:MAX_HISTORY_MSG_CHARS]})
        if not cleaned:
            return

        # Kullanıcı-asistan çiftlerine dönüştür
        pairs: List[Tuple[str, str]] = []
        pending_user: Optional[str] = None
        for m in cleaned:
            if m["role"] == "user":
                pending_user = m["content"]
            elif m["role"] == "assistant" and pending_user is not None:
                pairs.append((pending_user, m["content"]))
                pending_user = None

        sid = (session_id or "").strip()
        if not sid:
            return

        with self._lock:
            st = self._get_or_create_unlocked(sid)
            # Kullanıcı mesajlarından olası gerçekleri her zaman yakala
            for m in cleaned:
                if m["role"] == "user":
                    st.facts.update(extract_facts_from_text(m["content"]))

            # Sunucu hafızası boşsa istemci geçmişini tam olarak içeri aktar
            if not st.turns and pairs:
                for u_txt, a_txt in pairs:
                    self._append_turn_unlocked(st, u_txt, a_txt, mode=mode)
            elif pairs and st.turns:
                # Mevcut son turla örtüşmeyen yeni çiftler varsa ekle (yeniden başlatma / sekme senkronu)
                existing_sigs = {(t.user[:120], t.assistant[:120]) for t in st.turns}
                for u_txt, a_txt in pairs:
                    if (u_txt[:120], a_txt[:120]) not in existing_sigs:
                        self._append_turn_unlocked(st, u_txt, a_txt, mode=mode)

    def record_turn(
        self,
        session_id: Optional[str],
        user_msg: str,
        assistant_msg: str,
        mode: str = "genel",
    ) -> None:
        """Tamamlanan bir sohbet turunu 3 katmanlı oturum hafızasına kaydeder."""
        sid = (session_id or "").strip()
        if not sid or not (user_msg or "").strip():
            return
        with self._lock:
            st = self._get_or_create_unlocked(sid)
            # Kullanıcı mesajından gerçekleri çıkar (asistan yanıtı kısa olsa bile sakla)
            st.facts.update(extract_facts_from_text(user_msg))
            if (assistant_msg or "").strip():
                self._append_turn_unlocked(st, user_msg, assistant_msg, mode=mode)

    def record_user_facts_early(self, session_id: Optional[str], user_msg: str) -> Dict[str, str]:
        """Mesaj işlenmeden önce kullanıcı mesajındaki yeni gerçekleri oturuma işler."""
        extracted = extract_facts_from_text(user_msg)
        sid = (session_id or "").strip()
        if sid and extracted:
            with self._lock:
                st = self._get_or_create_unlocked(sid)
                st.facts.update(extracted)
        return extracted

    def get_working_window(
        self,
        session_id: Optional[str],
        fallback_history: Optional[Sequence[Any]] = None,
    ) -> List[Dict[str, str]]:
        """
        Katman 1 — Çalışma Penceresi: Son `window_size` (8–10) mesajı token/karakter
        bütçesine göre sıkı `user`/`assistant` rol sırasıyla döndürür.
        """
        msgs: List[Dict[str, str]] = []
        sid = (session_id or "").strip()
        if sid:
            with self._lock:
                st = self._sessions.get(sid)
                if st and st.turns:
                    self._sessions.move_to_end(sid)
                    for t in st.turns:
                        msgs.append({"role": "user", "content": t.user})
                        msgs.append({"role": "assistant", "content": t.assistant})

        if not msgs and fallback_history:
            for item in fallback_history:
                role = (item.get("role") if isinstance(item, dict) else getattr(item, "role", "")).strip().lower()
                content = (item.get("content") if isinstance(item, dict) else getattr(item, "content", "")).strip()
                if role in ("user", "assistant") and content:
                    msgs.append({"role": role, "content": content[:MAX_HISTORY_MSG_CHARS]})

        # Son window_size mesajı al ve karakter bütçesini uygula
        sliced = msgs[-self._window_size :]
        budgeted: List[Dict[str, str]] = []
        used_chars = 0
        for m in reversed(sliced):
            c_len = len(m["content"])
            if budgeted and used_chars + c_len > WORKING_WINDOW_CHAR_BUDGET:
                break
            budgeted.append(dict(m))
            used_chars += c_len
        budgeted.reverse()

        # İlk mesaj 'assistant' ise rol sırasını düzelt (user ile başlamalı)
        while budgeted and budgeted[0]["role"] != "user":
            budgeted.pop(0)
        return budgeted

    def get_facts(
        self,
        session_id: Optional[str],
        fallback_history: Optional[Sequence[Any]] = None,
    ) -> Dict[str, str]:
        """Katman 2 — Oturumun kalıcı gerçeklerini döndürür."""
        facts: Dict[str, str] = {}
        if fallback_history:
            for item in fallback_history:
                role = (item.get("role") if isinstance(item, dict) else getattr(item, "role", "")).strip().lower()
                content = (item.get("content") if isinstance(item, dict) else getattr(item, "content", "")).strip()
                if role == "user" and content:
                    facts.update(extract_facts_from_text(content))
        sid = (session_id or "").strip()
        if sid:
            with self._lock:
                st = self._sessions.get(sid)
                if st:
                    facts.update(st.facts)
        return facts

    def semantic_recall(
        self,
        session_id: Optional[str],
        query: str,
        top_k: int = 2,
        min_score: float = 0.24,
    ) -> List[Tuple[TurnRecord, float]]:
        """
        Katman 3 — Semantik Sohbet İçi Geri Çağırma:
        Çalışma penceresi dışına düşmüş eski turları oturuma özel vektör indeksi ve
        varsa açık tur numarası atfıyla (`5. turdaki kod`, `tur 8`) geri çağırır.
        """
        sid = (session_id or "").strip()
        if not sid or not (query or "").strip():
            return []

        with self._lock:
            st = self._sessions.get(sid)
            if not st or not st.turns:
                return []
            window_turns = max(2, self._window_size // 2)
            # Açık tur numarası atfı varsa tüm turlarda arayabiliriz
            explicit_turns: List[int] = []
            for m in _TURN_REFERENCE_RE.finditer(query):
                num_str = m.group(1) or m.group(2)
                if num_str and num_str.isdigit():
                    explicit_turns.append(int(num_str))

            older_count = max(0, len(st.turns) - window_turns)
            older_turns = list(st.turns[:older_count])
            all_turns = list(st.turns)
            embs = st.turn_embeddings.clone() if st.turn_embeddings is not None else None

        recalled: List[Tuple[TurnRecord, float]] = []
        seen_idx: set[int] = set()

        # 1) Açık tur numarası atfı ("5. turdaki kodu güncelle", "8. turu özetle")
        for tnum in explicit_turns:
            for t in all_turns:
                if t.turn_index == tnum and t.turn_index not in seen_idx:
                    recalled.append((t, 0.99))
                    seen_idx.add(t.turn_index)

        # 2) Eski turlar üzerinde BİLGE vektör + Türkçe kök benzerliği
        if older_turns:
            q_emb = self._embed_query(query)
            scored: List[Tuple[TurnRecord, float]] = []
            vec_list: List[float] = [0.0] * len(older_turns)
            if q_emb is not None and embs is not None and embs.shape[0] >= len(older_turns):
                try:
                    sims = (q_emb @ embs[: len(older_turns)].T)[0].tolist()
                    vec_list = [max(0.0, float(v)) for v in sims]
                except Exception as exc:
                    print(f"[BİLGE DEBUG] [memory:recall] Benzerlik hatası: {exc}", flush=True)

            # Kod güncelleme sorgusunda eski kodlu turlara bonus ver
            wants_code = any(k in _tr_lower(query) for k in ("kod", "fonksiyon", "script", "python", "html", "oyun", "skor"))
            for idx, turn in enumerate(older_turns):
                if turn.turn_index in seen_idx:
                    continue
                pair_txt = f"{turn.user} {turn.assistant[:600]}"
                kw = _kw_overlap(query, pair_txt)
                vec_s = vec_list[idx]
                score = 0.72 * vec_s + 0.28 * kw
                if wants_code and turn.code_snippet:
                    score = min(1.0, score + 0.12)
                if score >= min_score:
                    scored.append((turn, round(score, 4)))

            scored.sort(key=lambda pair: pair[1], reverse=True)
            for item in scored:
                if len(recalled) >= top_k:
                    break
                recalled.append(item)

        return recalled[:top_k]

    def resolve_coreference(
        self,
        session_id: Optional[str],
        message: str,
        fallback_history: Optional[Sequence[Any]] = None,
    ) -> CoreferenceResolution:
        """
        Zamir / Bağlam Çözümleyici:
        "onu güncelle", "buna skor ekle", "daha kısasını yaz", "Dr. Doom değil mi?" gibi
        kısa veya zamirli takip mesajlarını araçlara/router'a gitmeden önce oturum
        hafızasıyla açık bir sorguya dönüştürür.
        """
        raw = (message or "").strip()
        if not raw:
            return CoreferenceResolution(original="", resolved="", was_resolved=False)

        sid = (session_id or "").strip()
        st: Optional[SessionMemoryState] = None
        with self._lock:
            if sid and sid in self._sessions:
                st = self._sessions[sid]

        window = self.get_working_window(sid, fallback_history=fallback_history)
        low = _tr_lower(raw)

        # 1) Açık tur numarası atfı ("5. turdaki kodu güncelle", "8. turu özetle")
        turn_m = _TURN_REFERENCE_RE.search(raw)
        if turn_m and st is not None:
            tnum = int(turn_m.group(1) or turn_m.group(2))
            target_turn = next((t for t in st.turns if t.turn_index == tnum), None)
            if target_turn is not None:
                ref_code = (
                    (target_turn.code_lang, target_turn.code_snippet)
                    if target_turn.code_lang and target_turn.code_snippet
                    else None
                )
                resolved = f"{raw} (Bağlam — Tur #{tnum}: {target_turn.user[:120]})"
                return CoreferenceResolution(
                    original=raw,
                    resolved=resolved,
                    was_resolved=True,
                    referenced_code=ref_code,
                    referenced_turn_index=tnum,
                    reason=f"turn_ref:#{tnum}",
                )

        # 2) Kod takip / güncelleme zamiri ("onu güncelle", "buna skor ekle", "daha kısasını yaz")
        last_code: Optional[Tuple[str, str]] = st.last_code if st is not None else None
        if last_code is None:
            for m in reversed(window):
                if m["role"] == "assistant":
                    c = _extract_code_block(m["content"])
                    if c:
                        last_code = c
                        break

        if _CODE_UPDATE_PRONOUN_RE.search(raw) and last_code is not None:
            lang, _ = last_code
            topic_hint = (st.last_topic if st and st.last_topic else "")[:90]
            resolved = f"Önceki {lang} kodunu ({topic_hint}) şu isteğe göre güncelle: {raw}"
            return CoreferenceResolution(
                original=raw,
                resolved=resolved,
                was_resolved=True,
                referenced_code=last_code,
                reason="code_coref",
            )

        # 3) Kısa takip sorusu ("Dr. Doom değil mi?", "peki bunun fiyatı ne?", "daha kısasını yaz")
        words = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9]+", raw)
        if window and len(raw) <= 75 and (len(words) <= 6 or _FOLLOWUP_PRONOUN_RE.search(low)):
            prev_users = [m["content"] for m in window if m["role"] == "user"]
            if prev_users:
                prev_u = re.sub(r"\s+", " ", prev_users[-1]).strip()
                if prev_u and _tr_lower(prev_u) != low:
                    # Önceki konuyla açıkça bağlantılı takip ise genişletilmiş sorgu üret
                    if (
                        "değil mi" in low
                        or "mı?" in low
                        or "mi?" in low
                        or _FOLLOWUP_PRONOUN_RE.search(low)
                        or any(k in low for k in ("daha kısa", "kısasını", "özetle", "skor ekle", "renk ekle"))
                    ):
                        resolved = f"{prev_u[:100]} — Takip: {raw}"
                        return CoreferenceResolution(
                            original=raw,
                            resolved=resolved,
                            was_resolved=True,
                            referenced_code=last_code if any(k in low for k in ("kod", "skor", "güncelle", "kısasını")) else None,
                            reason="short_followup",
                        )

        return CoreferenceResolution(original=raw, resolved=raw, was_resolved=False)

    def build_memory_context_block(
        self,
        session_id: Optional[str],
        query: str,
        fallback_history: Optional[Sequence[Any]] = None,
    ) -> Tuple[str, Dict[str, str], List[TurnRecord]]:
        """
        LLM sistem/bağlam enjeksiyonu için 3 katmanlı kompakt Türkçe hafıza özetini üretir:
        - Kalıcı sohbet gerçekleri (isim, kısıt, tercih, sayı, dil)
        - Kayan özet (pencere dışına düşen turların kısa özeti)
        - Semantik olarak geri çağrılan ilgili eski turlar
        """
        facts = self.get_facts(session_id, fallback_history=fallback_history)
        sid = (session_id or "").strip()

        rolling: List[str] = []
        if sid:
            with self._lock:
                st = self._sessions.get(sid)
                if st:
                    rolling = list(st.rolling_summary[-8:])

        recalled_pairs = self.semantic_recall(sid, query, top_k=2) if sid else []
        recalled_turns = [t for t, _ in recalled_pairs]

        sections: List[str] = []
        if facts:
            fact_labels = {
                "kullanici_adi": "Kullanıcı adı / hitap",
                "kod_yorum_kisiti": "Kod yazma kısıtı (MUTLAKA UY)",
                "favori_renk": "Favori renk",
                "ozel_sayi": "Kullanıcının özel sayısı",
                "proje_dili": "Proje / tercih edilen dil",
                "kullanici_rolu": "Kullanıcı rolü",
                "uslup_kisiti": "Üslup kısıtı",
            }
            fact_lines = [f"- {fact_labels.get(k, k)}: {v}" for k, v in facts.items()]
            sections.append("Kalıcı Oturum Bilgileri:\n" + "\n".join(fact_lines))

        if rolling:
            sections.append("Önceki Turların Kayan Özeti:\n" + "\n".join(f"- {ln}" for ln in rolling[-6:]))

        if recalled_pairs:
            rec_lines: List[str] = []
            for turn, sc in recalled_pairs:
                snippet = turn.assistant[:420].replace("\n", " ")
                rec_lines.append(
                    f"- [Tur #{turn.turn_index} | alaka={sc:.2f}] Kullanıcı: {turn.user[:160]} | Asistan: {snippet}"
                )
            sections.append("Geçmişten İlgili Geri Çağrılan Turlar:\n" + "\n".join(rec_lines))

        return "\n\n".join(sections), facts, recalled_turns

    def clear_session(self, session_id: str) -> bool:
        """Belirtilen oturumun tüm 3 katmanlı hafızasını siler."""
        sid = (session_id or "").strip()
        if not sid:
            return False
        with self._lock:
            return self._sessions.pop(sid, None) is not None

    def get_snapshot(self, session_id: str) -> Dict[str, Any]:
        """Oturumun güncel 3 katmanlı hafıza durumunu JSON uyumlu sözlük olarak döndürür."""
        sid = (session_id or "").strip()
        with self._lock:
            st = self._sessions.get(sid)
            if not st:
                return {
                    "session_id": sid,
                    "facts": {},
                    "turn_count": 0,
                    "window_messages": 0,
                    "rolling_summary_count": 0,
                    "rolling_summary": [],
                    "semantic_indexed_turns": 0,
                    "last_topic": "",
                    "has_code": False,
                }
            window_msgs = min(len(st.turns) * 2, self._window_size)
            indexed = int(st.turn_embeddings.shape[0]) if st.turn_embeddings is not None else 0
            return {
                "session_id": sid,
                "facts": dict(st.facts),
                "turn_count": len(st.turns),
                "window_messages": window_msgs,
                "rolling_summary_count": len(st.rolling_summary),
                "rolling_summary": list(st.rolling_summary[-6:]),
                "semantic_indexed_turns": indexed,
                "last_topic": st.last_topic,
                "has_code": st.last_code is not None,
            }
