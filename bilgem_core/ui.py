"""
Modern, Minimalist Koyu Antrasit Gradio Arayüzü (`bilgem_core.ui`).

Özellikler:
  - Standart turuncu Gradio görünümünü `gr.themes.Base` + özel `CUSTOM_CSS` ile tamamen kaldırır
  - Palet: zemin `#0b0e14`, kartlar `#131722`, ince kenarlıklar `#23293a`, vurgu `#6366f1` -> `#4f8cff`
  - Tipografi: `Inter`, `system-ui` ve `JetBrains Mono`
  - Üstte tek satırlık şık durum şeridi (GPU adı, anlık VRAM, aktif modeller)
  - Sol panel (`scale=1`): belge yükleme, görsel yükleme ve kapalı `gr.Accordion` içinde teknik ayarlar
  - Sağ merkez sohbet alanı (`scale=4`, `height=580`): kompakt Mod Seçici (7 mod) + Düşünme Ağırlığı
    (`Otomatik`, `Low`, `Medium`, `High`), 4 tıklanabilir hızlı başlangıç kartı, `Enter` anında gönderim,
    otomatik giriş temizleme ve tek tıkla "Sohbeti Temizle"
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from bilgem_core.engine import BilgemPlatform, map_user_friendly_error
from bilgem_core.modes import OPERATING_MODES

CUSTOM_CSS = """
:root, .dark {
  --bg: #0b0e14;
  --surface: #131722;
  --surface-elevated: #191f2e;
  --border: #23293a;
  --accent: #6366f1;
  --accent-secondary: #4f8cff;
  --text-primary: #f3f4f6;
  --text-secondary: #9ca3af;
  --body-background-fill: #0b0e14 !important;
  --background-fill-primary: #131722 !important;
  --background-fill-secondary: #0f131d !important;
  --block-background-fill: #131722 !important;
  --block-border-color: #23293a !important;
  --border-color-primary: #23293a !important;
  --border-color-accent: #6366f1 !important;
  --color-accent: #6366f1 !important;
  --color-accent-soft: rgba(99, 102, 241, 0.16) !important;
  --button-primary-background-fill: linear-gradient(135deg, #6366f1 0%, #4f8cff 100%) !important;
  --button-primary-background-fill-hover: linear-gradient(135deg, #5457e6 0%, #3d7cf5 100%) !important;
  --button-primary-text-color: #ffffff !important;
  --checkbox-background-color-selected: #6366f1 !important;
  --checkbox-border-color-selected: #6366f1 !important;
  --slider-color: #6366f1 !important;
}

html, body, .gradio-container {
  background-color: #0b0e14 !important;
  color: #f3f4f6 !important;
  font-family: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
  -webkit-font-smoothing: antialiased;
}

.gradio-container {
  max-width: 1480px !important;
  margin: 0 auto !important;
  padding: 14px 18px 20px !important;
}

/* Kalın Gradio çerçevelerini ve varsayılan alt bilgiyi temizle */
footer, .built-with {
  display: none !important;
}

.gr-box, .gr-panel, .block {
  border-color: #23293a !important;
  box-shadow: none !important;
}

/* Üst tek satır durum şeridi */
#bilgem-status-bar {
  background: linear-gradient(180deg, #151a27 0%, #131722 100%) !important;
  border: 1px solid #23293a !important;
  border-radius: 12px !important;
  padding: 10px 16px !important;
  margin-bottom: 14px !important;
  font-size: 0.86rem !important;
  color: #e5e7eb !important;
  white-space: nowrap;
  overflow-x: auto;
}

#bilgem-status-bar p {
  margin: 0 !important;
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: nowrap;
}

#bilgem-status-bar code {
  background: #1b2131 !important;
  color: #dbe4ff !important;
  border: 1px solid #283047 !important;
  border-radius: 6px !important;
  padding: 2px 7px !important;
  font-family: 'JetBrains Mono', ui-monospace, monospace !important;
  font-size: 0.80rem !important;
}

/* Sol panel ve merkez kartları */
.bilgem-sidebar {
  background: #131722 !important;
  border: 1px solid #23293a !important;
  border-radius: 14px !important;
  padding: 14px !important;
  gap: 10px !important;
}

.bilgem-brand {
  padding-bottom: 8px;
  border-bottom: 1px solid #23293a;
  margin-bottom: 4px;
}

.bilgem-brand h3 {
  margin: 0 !important;
  font-size: 1.05rem !important;
  font-weight: 700 !important;
  letter-spacing: -0.01em;
  background: linear-gradient(135deg, #f3f4f6 20%, #8ea8ff 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}

.bilgem-brand p {
  margin: 3px 0 0 !important;
  font-size: 0.78rem !important;
  color: #9ca3af !important;
}

.bilgem-control-bar {
  background: #131722 !important;
  border: 1px solid #23293a !important;
  border-radius: 14px !important;
  padding: 10px 14px !important;
  margin-bottom: 10px !important;
}

/* Kompakt chip/pill Radio tasarımı (turuncu noktaları tamamen kaldır) */
.bilgem-chip-radio fieldset,
.bilgem-chip-radio .wrap {
  border: none !important;
  background: transparent !important;
  padding: 0 !important;
}

.bilgem-chip-radio span.svelte-1gfkn6j,
.bilgem-chip-radio > label > span {
  color: #9ca3af !important;
  font-size: 0.74rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.03em;
  text-transform: uppercase;
  margin-bottom: 6px !important;
}

.bilgem-chip-radio .wrap {
  display: flex !important;
  flex-wrap: wrap !important;
  gap: 6px !important;
}

.bilgem-chip-radio label {
  background: #0f131d !important;
  border: 1px solid #23293a !important;
  border-radius: 9px !important;
  padding: 5px 11px !important;
  font-size: 0.82rem !important;
  font-weight: 500 !important;
  color: #cbd5e1 !important;
  cursor: pointer !important;
  transition: all 140ms ease !important;
}

.bilgem-chip-radio label:hover {
  background: #191f2e !important;
  border-color: #394463 !important;
  color: #f3f4f6 !important;
}

.bilgem-chip-radio label.selected,
.bilgem-chip-radio label:has(input:checked) {
  background: linear-gradient(135deg, #6366f1 0%, #4f8cff 100%) !important;
  border-color: transparent !important;
  color: #ffffff !important;
  font-weight: 600 !important;
}

.bilgem-chip-radio input[type="radio"] {
  display: none !important;
}

/* 4 Tıklanabilir Hızlı Başlangıç Kartı */
.bilgem-starter-row {
  gap: 8px !important;
  margin-bottom: 10px !important;
}

.bilgem-starter-btn {
  background: #131722 !important;
  border: 1px solid #23293a !important;
  color: #e5e7eb !important;
  border-radius: 12px !important;
  padding: 10px 12px !important;
  font-size: 0.84rem !important;
  font-weight: 500 !important;
  text-align: left !important;
  transition: transform 140ms ease, background 140ms ease, border-color 140ms ease !important;
}

.bilgem-starter-btn:hover {
  background: #191f2e !important;
  border-color: #6366f1 !important;
  color: #ffffff !important;
  transform: translateY(-1px);
}

/* Modern gradyan ana butonlar (#6366f1 -> #4f8cff) */
button.primary, .bilgem-primary-btn {
  background: linear-gradient(135deg, #6366f1 0%, #4f8cff 100%) !important;
  border: none !important;
  color: #ffffff !important;
  border-radius: 11px !important;
  font-weight: 600 !important;
  letter-spacing: 0.01em;
  transition: filter 140ms ease, transform 120ms ease !important;
}

button.primary:hover, .bilgem-primary-btn:hover {
  filter: brightness(1.08);
}

.bilgem-subtle-btn {
  background: #161b28 !important;
  border: 1px solid #23293a !important;
  color: #cbd5e1 !important;
  border-radius: 11px !important;
  font-weight: 500 !important;
  transition: background 140ms ease, border-color 140ms ease, color 140ms ease !important;
}

.bilgem-subtle-btn:hover {
  background: #1f2638 !important;
  border-color: #3b4663 !important;
  color: #ffffff !important;
}

/* Geniş Sohbet Alanı & Yuvarlatılmış 14px Sohbet Balonları */
#bilgem-chatbot {
  background: #0f131d !important;
  border: 1px solid #23293a !important;
  border-radius: 14px !important;
  padding: 8px !important;
}

#bilgem-chatbot .message,
#bilgem-chatbot .message-bubble-border,
#bilgem-chatbot [data-testid="bot"],
#bilgem-chatbot [data-testid="user"] {
  border-radius: 14px !important;
  line-height: 1.62 !important;
  font-size: 0.94rem !important;
}

#bilgem-chatbot .user,
#bilgem-chatbot [data-testid="user"] {
  background: linear-gradient(135deg, rgba(99, 102, 241, 0.22), rgba(79, 140, 255, 0.16)) !important;
  border: 1px solid rgba(99, 102, 241, 0.36) !important;
  color: #f3f4f6 !important;
  border-radius: 14px !important;
  padding: 11px 15px !important;
}

#bilgem-chatbot .bot,
#bilgem-chatbot [data-testid="bot"] {
  background: #131722 !important;
  border: 1px solid #23293a !important;
  color: #f3f4f6 !important;
  border-radius: 14px !important;
  padding: 13px 16px !important;
}

/* Katlanabilir Düşünme Süreci / Analiz Özeti Akordeonu */
#bilgem-chatbot details {
  background: #0b0e14 !important;
  border: 1px solid #23293a !important;
  border-left: 3px solid #6366f1 !important;
  border-radius: 10px !important;
  padding: 8px 12px !important;
  margin-bottom: 10px !important;
  color: #cbd5e1 !important;
  font-size: 0.86rem !important;
}

#bilgem-chatbot details summary {
  cursor: pointer !important;
  font-weight: 600 !important;
  color: #a5b4fc !important;
  list-style: none;
}

#bilgem-chatbot pre, #bilgem-chatbot code {
  font-family: 'JetBrains Mono', ui-monospace, monospace !important;
}

/* Alt Mesaj Giriş Çubuğu */
.bilgem-input-bar {
  background: #131722 !important;
  border: 1px solid #23293a !important;
  border-radius: 14px !important;
  padding: 8px 10px !important;
  margin-top: 10px !important;
  align-items: center !important;
  gap: 8px !important;
  transition: border-color 150ms ease !important;
}

.bilgem-input-bar:focus-within {
  border-color: #6366f1 !important;
}

.bilgem-input-bar textarea {
  background: #0b0e14 !important;
  border: 1px solid #23293a !important;
  border-radius: 10px !important;
  color: #f3f4f6 !important;
  font-size: 0.94rem !important;
  padding: 10px 12px !important;
}

.bilgem-input-bar textarea:focus {
  border-color: #6366f1 !important;
  box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.20) !important;
  outline: none !important;
}

/* Sol panel Accordion & giriş bileşenleri */
.bilgem-accordion {
  background: #0f131d !important;
  border: 1px solid #23293a !important;
  border-radius: 12px !important;
}

.bilgem-sidebar input[type="range"] {
  accent-color: #6366f1 !important;
}

.bilgem-sidebar input[type="checkbox"] {
  accent-color: #6366f1 !important;
}

@media (max-width: 900px) {
  .gradio-container { padding: 8px 10px !important; }
  #bilgem-status-bar { font-size: 0.78rem !important; }
}
"""

MODE_CHOICES: List[str] = list(OPERATING_MODES.keys())
REASONING_CHOICES: List[str] = ["Otomatik", "Low", "Medium", "High"]

STARTER_CARDS: List[Dict[str, str]] = [
    {
        "title": "💬 Sohbet",
        "mode": "Hızlı Sohbet",
        "prompt": "Merhaba BİLGEM AI, bana kendi mimarini 3 kısa maddede özetler misin?",
    },
    {
        "title": "💻 Kodlama",
        "mode": "Kodlama",
        "prompt": "Python'da bir listedeki tekrar eden elemanları sırayı bozmadan silen kısa bir fonksiyon ve pytest örneği yaz.",
    },
    {
        "title": "📄 Belge Analizi",
        "mode": "Belge İnceleme",
        "prompt": "Yüklenen belgelerdeki temel bulguları sayfa numaralarıyla birlikte özetle.",
    },
    {
        "title": "🎨 Görsel Üretme",
        "mode": "Görsel Üretme",
        "prompt": "Gün batımında İstanbul Boğazı üzerinde fütüristik bilim laboratuvarı çiz.",
    },
]


def build_dark_theme():
    """Standart turuncu Gradio görünümünü tamamen kaldıran özel koyu antrasit `gr.themes.Base`."""
    import gradio as gr

    indigo = gr.themes.Color(
        c50="#eef2ff",
        c100="#e0e7ff",
        c200="#c7d2fe",
        c300="#a5b4fc",
        c400="#818cf8",
        c500="#6366f1",
        c600="#4f8cff",
        c700="#4338ca",
        c800="#3730a3",
        c900="#312e81",
        c950="#1e1b4b",
        name="bilgem_indigo",
    )
    slate = gr.themes.Color(
        c50="#f3f4f6",
        c100="#e5e7eb",
        c200="#cbd5e1",
        c300="#9ca3af",
        c400="#64748b",
        c500="#475569",
        c600="#334155",
        c700="#23293a",
        c800="#191f2e",
        c900="#131722",
        c950="#0b0e14",
        name="bilgem_anthracite",
    )

    theme = gr.themes.Base(
        primary_hue=indigo,
        secondary_hue=indigo,
        neutral_hue=slate,
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "-apple-system", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    )

    style_tokens = dict(
        body_background_fill="#0b0e14",
        body_background_fill_dark="#0b0e14",
        body_text_color="#f3f4f6",
        body_text_color_dark="#f3f4f6",
        body_text_color_subdued="#9ca3af",
        body_text_color_subdued_dark="#9ca3af",
        background_fill_primary="#131722",
        background_fill_primary_dark="#131722",
        background_fill_secondary="#0f131d",
        background_fill_secondary_dark="#0f131d",
        block_background_fill="#131722",
        block_background_fill_dark="#131722",
        block_border_color="#23293a",
        block_border_color_dark="#23293a",
        block_border_width="1px",
        block_label_background_fill="#131722",
        block_label_background_fill_dark="#131722",
        block_label_text_color="#9ca3af",
        block_label_text_color_dark="#9ca3af",
        block_shadow="none",
        block_shadow_dark="none",
        border_color_primary="#23293a",
        border_color_primary_dark="#23293a",
        border_color_accent="#6366f1",
        border_color_accent_dark="#6366f1",
        color_accent="#6366f1",
        color_accent_soft="rgba(99, 102, 241, 0.16)",
        color_accent_soft_dark="rgba(99, 102, 241, 0.18)",
        button_primary_background_fill="linear-gradient(135deg, #6366f1 0%, #4f8cff 100%)",
        button_primary_background_fill_dark="linear-gradient(135deg, #6366f1 0%, #4f8cff 100%)",
        button_primary_background_fill_hover="linear-gradient(135deg, #5457e6 0%, #3d7cf5 100%)",
        button_primary_background_fill_hover_dark="linear-gradient(135deg, #5457e6 0%, #3d7cf5 100%)",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        button_primary_border_color="#6366f1",
        button_primary_border_color_dark="#6366f1",
        button_secondary_background_fill="#161b28",
        button_secondary_background_fill_dark="#161b28",
        button_secondary_background_fill_hover="#1f2638",
        button_secondary_background_fill_hover_dark="#1f2638",
        button_secondary_border_color="#23293a",
        button_secondary_border_color_dark="#23293a",
        button_secondary_text_color="#e5e7eb",
        button_secondary_text_color_dark="#e5e7eb",
        input_background_fill="#0b0e14",
        input_background_fill_dark="#0b0e14",
        input_border_color="#23293a",
        input_border_color_dark="#23293a",
        input_border_color_focus="#6366f1",
        input_border_color_focus_dark="#6366f1",
        checkbox_background_color_selected="#6366f1",
        checkbox_background_color_selected_dark="#6366f1",
        checkbox_border_color_selected="#6366f1",
        checkbox_border_color_selected_dark="#6366f1",
        slider_color="#6366f1",
        slider_color_dark="#6366f1",
    )
    # Farklı Gradio sürümlerinde bilinmeyen token varsa güvenle filtrele
    valid_params = set(inspect.signature(theme.set).parameters.keys())
    filtered = {k: v for k, v in style_tokens.items() if k in valid_params}
    return theme.set(**filtered)


def format_status_bar(platform: BilgemPlatform, active_mode: str = "Otomatik", state_label: str = "Hazır") -> str:
    """Üstte tek satırlık şık durum şeridi (GPU adı, anlık VRAM, aktif modeller, aktif mod)."""
    rt = platform.models.get_runtime_status()
    loaded = ", ".join(rt["loaded_models"].values()) if rt["loaded_models"] else rt["display_name"]
    vram_txt = (
        f"{rt['vram_used_gb']:.1f} / {rt['vram_total_gb']:.1f} GB VRAM"
        if rt["cuda_available"]
        else f"CPU · {rt['ram_total_gb']:.1f} GB RAM"
    )
    return (
        f"**GPU** `{rt['gpu_name']}` &nbsp;·&nbsp; "
        f"**VRAM** `{vram_txt}` &nbsp;·&nbsp; "
        f"**Aktif Modeller** `{loaded}` &nbsp;·&nbsp; "
        f"**Mod** `{active_mode}` &nbsp;·&nbsp; "
        f"**Durum** `{state_label}`"
    )


def format_file_list(platform: BilgemPlatform, session_id: str) -> str:
    session = platform.sessions.get_or_create(session_id)
    srcs = session.rag.list_sources()
    if not srcs:
        return "*Bu oturumda henüz belge yok.*"
    return "\n".join(f"- **{s['source']}** ({s['pages']}s · {s['chunks']} parça)" for s in srcs)


def build_gradio_app(platform: BilgemPlatform):
    """Modern koyu antrasit, responsive ve oturum izoleli Gradio Blocks uygulamasını oluşturur."""
    import gradio as gr

    theme = build_dark_theme()
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs: Dict[str, Any] = {"title": "BİLGEM AI — Hibrit Türkçe Yapay Zekâ Platformu"}
    theme_in_blocks = False
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = theme
        theme_in_blocks = True
    if "css" in blocks_params:
        blocks_kwargs["css"] = CUSTOM_CSS

    chatbot_params = inspect.signature(gr.Chatbot.__init__).parameters
    chatbot_kwargs: Dict[str, Any] = {
        "height": 580,
        "elem_id": "bilgem-chatbot",
        "show_label": False,
    }
    if "type" in chatbot_params:
        chatbot_kwargs["type"] = "messages"
    if "show_copy_button" in chatbot_params:
        chatbot_kwargs["show_copy_button"] = True
    elif "buttons" in chatbot_params:
        chatbot_kwargs["buttons"] = ["copy"]
    if "placeholder" in chatbot_params:
        chatbot_kwargs["placeholder"] = (
            "### BİLGEM AI'a Hoş Geldiniz\n"
            "Yukarıdan bir **Hızlı Başlangıç Kartı** seçin veya aşağıya mesajınızı yazıp `Enter`'a basın."
        )

    def _init_session() -> Tuple[str, str, str]:
        sid = platform.sessions.create_session_id()
        platform.sessions.get_or_create(sid)
        return sid, format_status_bar(platform, "Otomatik", "Hazır"), format_file_list(platform, sid)

    def _handle_upload(
        files: Any,
        session_id: str,
        chunk_size: int,
        chunk_overlap: int,
        sim_threshold: float,
        top_k: int,
        rerank: bool,
    ) -> Tuple[str, str]:
        if not files:
            return "Yüklenecek dosya seçilmedi.", format_file_list(platform, session_id)
        session = platform.sessions.get_or_create(session_id)
        session.settings.chunk_size = int(chunk_size)
        session.settings.chunk_overlap = int(chunk_overlap)
        session.settings.similarity_threshold = float(sim_threshold)
        session.settings.top_k = int(top_k)
        session.settings.enable_reranking = bool(rerank)

        ok_msgs: List[str] = []
        err_msgs: List[str] = []
        for item in files:
            fpath = Path(item if isinstance(item, str) else item.name)
            try:
                res = session.rag.add_file_bytes(fpath.name, fpath.read_bytes())
                platform.telemetry.record("doc_index", res["total_ms"], extra={"source": res["source"]})
                warn = f" ⚠️ {res['injection_warnings']} uyarı" if res["injection_warnings"] else ""
                ok_msgs.append(f"{res['source']} ({res['pages']}s, +{res['chunks_added']} parça){warn}")
            except Exception as exc:
                err_msgs.append(f"{fpath.name}: {map_user_friendly_error(exc)}")

        status = ""
        if ok_msgs:
            status += "İndekslendi: " + " | ".join(ok_msgs)
        if err_msgs:
            status += (" — Hata: " if status else "Hata: ") + " ; ".join(err_msgs)
        return status, format_file_list(platform, session_id)

    def _handle_send(
        message: str,
        history: Optional[List[Dict[str, str]]],
        session_id: str,
        mode: str,
        reasoning: str,
        image_path: Optional[str],
        use_web: bool,
        sim_threshold: float,
        top_k: int,
        rerank: bool,
    ):
        chat_hist = list(history or [])
        msg = (message or "").strip()
        if not msg and not image_path:
            yield chat_hist, "", None, format_status_bar(platform, mode, "Hazır"), gr.update(interactive=True)
            return

        session = platform.sessions.get_or_create(session_id)
        session.settings.similarity_threshold = float(sim_threshold)
        session.settings.top_k = int(top_k)
        session.settings.enable_reranking = bool(rerank)

        # Gönderim anında giriş kutusunu anında temizle ve canlı akışı başlat
        chat_hist.append({"role": "user", "content": msg or "Görseli incele"})
        chat_hist.append({"role": "assistant", "content": "⏳ *Yanıt akışı başlıyor...*"})
        yield chat_hist, "", None, format_status_bar(platform, mode, "Üretiliyor..."), gr.update(interactive=False)

        last_img: Optional[str] = None
        for ev in platform.stream_turn(
            session_id=session_id,
            message=msg,
            manual_mode=mode,
            reasoning_choice=reasoning,
            image_path=image_path,
            use_web=bool(use_web),
        ):
            chat_hist[-1]["content"] = ev["text"]
            if ev.get("image_path"):
                last_img = ev["image_path"]
            st = "Tamamlandı" if ev.get("done") else "Akış sürüyor..."
            yield chat_hist, "", last_img, format_status_bar(platform, mode, st), gr.update(interactive=bool(ev.get("done")))

    def _handle_cancel(session_id: str, mode: str) -> str:
        session = platform.sessions.get_or_create(session_id)
        session.cancel_event.set()
        return format_status_bar(platform, mode, "Durduruldu")

    def _handle_clear(session_id: str, mode: str):
        session = platform.sessions.get_or_create(session_id)
        session.reset_chat()
        return [], "", None, format_status_bar(platform, mode, "Sohbet temizlendi")

    def _get_sys_info() -> str:
        hw = platform.models.info
        rt = platform.models.get_runtime_status()
        tel = platform.telemetry.summary()
        return (
            f"**OS:** `{hw.os_name}`\n"
            f"**PyTorch / CUDA:** `{hw.pytorch_version}` / `{hw.cuda_version or 'CPU'}`\n"
            f"**Profil:** `{rt['tier']}` (`{rt['compute_dtype']}`, TF32=`{hw.tf32_enabled}`)\n"
            f"**Sistem RAM:** `{hw.available_ram_gb:.1f} / {hw.system_ram_gb:.1f} GB` · Süreç: `{tel['process_ram_gb']} GB`\n"
            f"**OOM / Aktif Oturum:** `{rt['oom_events']}` / `{platform.sessions.active_count()}`"
        )

    with gr.Blocks(**blocks_kwargs) as demo:
        session_state = gr.State(value=platform.sessions.create_session_id())

        # 1) Üst tek satırlık durum şeridi
        status_bar = gr.Markdown(
            value=format_status_bar(platform, "Otomatik", "Hazır"),
            elem_id="bilgem-status-bar",
        )

        with gr.Row(equal_height=False):
            # 2) Daraltılmış Sol Panel (scale=1)
            with gr.Column(scale=1, min_width=255, elem_classes=["bilgem-sidebar"]):
                gr.Markdown(
                    "### BİLGEM AI\nBilge-1B · Qwen3 · Hibrit RAG",
                    elem_classes=["bilgem-brand"],
                )

                file_input = gr.File(
                    label="Belgeler (PDF, DOCX, TXT, MD, CSV)",
                    file_count="multiple",
                    file_types=[".pdf", ".docx", ".txt", ".md", ".csv"],
                )
                upload_btn = gr.Button("Belgeleri İndeksle", variant="primary", elem_classes=["bilgem-primary-btn"])
                upload_status = gr.Textbox(label="İndeksleme Durumu", interactive=False, lines=2)
                file_list_md = gr.Markdown("*Bu oturumda henüz belge yok.*")

                img_input = gr.Image(type="filepath", label="Görsel Yükle (İnceleme)")
                img_output = gr.Image(label="Üretilen Görsel")

                with gr.Accordion("⚙️ Teknik Ayarlar & Sistem", open=False, elem_classes=["bilgem-accordion"]):
                    use_web_chk = gr.Checkbox(value=True, label="Web Araştırması Etkin")
                    sim_slider = gr.Slider(0.05, 0.85, value=0.25, step=0.05, label="RAG Benzerlik Eşiği")
                    topk_slider = gr.Slider(1, 10, value=5, step=1, label="Top-K Kaynak")
                    chunk_size_num = gr.Slider(300, 1600, value=800, step=100, label="Chunk Boyutu")
                    chunk_overlap_num = gr.Slider(0, 300, value=120, step=20, label="Chunk Örtüşme")
                    rerank_chk = gr.Checkbox(value=True, label="Reranking Etkin")
                    sys_info_md = gr.Markdown(value=_get_sys_info())
                    refresh_sys_btn = gr.Button("Sistem Bilgisini Yenile", elem_classes=["bilgem-subtle-btn"])

            # 3) Geniş Merkez Sohbet Alanı (scale=4, height=580)
            with gr.Column(scale=4, min_width=520):
                with gr.Column(elem_classes=["bilgem-control-bar"]):
                    mode_selector = gr.Radio(
                        choices=MODE_CHOICES,
                        value="Otomatik",
                        label="Çalışma Modu",
                        elem_classes=["bilgem-chip-radio"],
                    )
                    reasoning_sel = gr.Radio(
                        choices=REASONING_CHOICES,
                        value="Otomatik",
                        label="Düşünme Ağırlığı",
                        elem_classes=["bilgem-chip-radio"],
                    )

                # 4 Tıklanabilir Hızlı Başlangıç Kartı
                with gr.Row(elem_classes=["bilgem-starter-row"]):
                    starter_btns = [
                        gr.Button(card["title"], elem_classes=["bilgem-starter-btn"])
                        for card in STARTER_CARDS
                    ]

                chatbot = gr.Chatbot(**chatbot_kwargs)

                with gr.Row(elem_classes=["bilgem-input-bar"]):
                    msg_box = gr.Textbox(
                        placeholder="Mesajınızı yazın (Enter: Gönder · Shift+Enter: Yeni satır)...",
                        show_label=False,
                        container=False,
                        lines=1,
                        max_lines=6,
                        scale=7,
                    )
                    send_btn = gr.Button(
                        "Gönder",
                        variant="primary",
                        elem_classes=["bilgem-primary-btn"],
                        scale=1,
                        min_width=90,
                    )
                    cancel_btn = gr.Button(
                        "Durdur",
                        elem_classes=["bilgem-subtle-btn"],
                        scale=1,
                        min_width=80,
                    )
                    clear_btn = gr.Button(
                        "Sohbeti Temizle",
                        elem_classes=["bilgem-subtle-btn"],
                        scale=1,
                        min_width=135,
                    )

        demo.load(_init_session, outputs=[session_state, status_bar, file_list_md])
        refresh_sys_btn.click(_get_sys_info, outputs=[sys_info_md])

        for btn, card in zip(starter_btns, STARTER_CARDS):
            btn.click(
                lambda m=card["mode"], p=card["prompt"]: (m, p),
                outputs=[mode_selector, msg_box],
            )

        upload_btn.click(
            _handle_upload,
            inputs=[file_input, session_state, chunk_size_num, chunk_overlap_num, sim_slider, topk_slider, rerank_chk],
            outputs=[upload_status, file_list_md],
        )

        send_inputs = [
            msg_box,
            chatbot,
            session_state,
            mode_selector,
            reasoning_sel,
            img_input,
            use_web_chk,
            sim_slider,
            topk_slider,
            rerank_chk,
        ]
        send_outputs = [chatbot, msg_box, img_output, status_bar, send_btn]

        send_btn.click(_handle_send, inputs=send_inputs, outputs=send_outputs)
        msg_box.submit(_handle_send, inputs=send_inputs, outputs=send_outputs)
        cancel_btn.click(_handle_cancel, inputs=[session_state, mode_selector], outputs=[status_bar])
        clear_btn.click(
            _handle_clear,
            inputs=[session_state, mode_selector],
            outputs=[chatbot, msg_box, img_output, status_bar],
        )

    demo._bilgem_theme = theme  # type: ignore[attr-defined]
    demo._bilgem_css = CUSTOM_CSS  # type: ignore[attr-defined]
    demo._bilgem_theme_in_blocks = theme_in_blocks  # type: ignore[attr-defined]
    return demo


def launch_gradio_app(platform: BilgemPlatform, share: bool = True, **launch_overrides: Any):
    """Gradio 5 ve Gradio 6 uyumlu başlatıcı (özel koyu tema ve CSS otomatik bağlanır)."""
    demo = build_gradio_app(platform)
    launch_params = inspect.signature(demo.launch).parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in launch_params.values())
    theme_in_blocks = bool(getattr(demo, "_bilgem_theme_in_blocks", False))

    kwargs: Dict[str, Any] = {"share": share}
    if "theme" in launch_params or (accepts_var_kw and not theme_in_blocks):
        kwargs["theme"] = getattr(demo, "_bilgem_theme", None)
    if "css" in launch_params or (accepts_var_kw and not theme_in_blocks):
        kwargs["css"] = getattr(demo, "_bilgem_css", CUSTOM_CSS)
    kwargs.update(launch_overrides)
    return demo.queue().launch(**kwargs)


build_ui = build_gradio_app

__all__ = [
    "CUSTOM_CSS",
    "MODE_CHOICES",
    "REASONING_CHOICES",
    "STARTER_CARDS",
    "build_dark_theme",
    "format_status_bar",
    "format_file_list",
    "build_gradio_app",
    "build_ui",
    "launch_gradio_app",
]
