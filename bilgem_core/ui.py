"""
Modern, Responsive, ChatGPT/Gemini Tarzı Gradio Arayüzü (`bilgem_core.ui`).

Özellikler:
  - Özel koyu tema CSS paleti (`#0f1117`, `#161922`, `#1d2230`, `#262b38`, `#6366f1`, `#4f8cff`, `#f3f4f6`, `#9ca3af`)
  - Tek satır canlı üst durum şeridi (GPU, VRAM, aktif model, aktif mod, sistem durumu)
  - Sol panel (`scale=1`): belge yükleme, görsel yükleme, dosya listesi, `gr.Accordion` gelişmiş ayarlar, GPU/telemetri
  - Merkez sohbet (`scale=4`, ~560px): 7 mod seçici, 4 tıklanabilir başlangıç kartı, gerçek streaming, iptal & temizle
  - Oturum bazlı `gr.State` izolasyonu (her tarayıcı sekmesi ayrı `session_id` kullanır)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from bilgem_core.engine import BilgemPlatform, map_user_friendly_error
from bilgem_core.modes import OPERATING_MODES

CUSTOM_CSS = """
:root {
  --bg: #0f1117;
  --surface: #161922;
  --surface-hover: #1d2230;
  --border: #262b38;
  --accent: #6366f1;
  --accent-secondary: #4f8cff;
  --text-primary: #f3f4f6;
  --text-secondary: #9ca3af;
}
body, .gradio-container {
  background: var(--bg) !important;
  color: var(--text-primary) !important;
  font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif !important;
}
#bilgem-status-bar {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  padding: 10px 16px !important;
  margin-bottom: 12px !important;
  font-size: 0.9rem !important;
  color: var(--text-primary) !important;
  white-space: nowrap;
  overflow-x: auto;
}
.bilgem-panel {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
  padding: 14px !important;
}
.bilgem-starter-btn {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  color: var(--text-primary) !important;
  border-radius: 12px !important;
  transition: background 150ms ease, border-color 150ms ease !important;
}
.bilgem-starter-btn:hover {
  background: var(--surface-hover) !important;
  border-color: var(--accent) !important;
}
.bilgem-primary-btn {
  background: linear-gradient(135deg, var(--accent), var(--accent-secondary)) !important;
  border: none !important;
  color: #ffffff !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
}
#bilgem-chatbot {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
}
@media (max-width: 900px) {
  #bilgem-status-bar { font-size: 0.78rem !important; }
}
"""

MODE_CHOICES: List[str] = list(OPERATING_MODES.keys())
REASONING_CHOICES: List[str] = ["Otomatik", "Low", "Medium", "High"]

STARTER_CARDS: List[Dict[str, str]] = [
    {
        "title": "💬 Hızlı Sohbet",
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


def format_status_bar(platform: BilgemPlatform, active_mode: str = "Otomatik", state_label: str = "Hazır") -> str:
    """Tek satır canlı üst durum şeridini oluşturur."""
    rt = platform.models.get_runtime_status()
    loaded = ", ".join(rt["loaded_models"].values()) if rt["loaded_models"] else rt["display_name"]
    vram_txt = (
        f"{rt['vram_used_gb']:.1f} / {rt['vram_total_gb']:.1f} GB VRAM"
        if rt["cuda_available"]
        else f"CPU · {rt['ram_total_gb']:.1f} GB RAM"
    )
    return (
        f"**GPU:** `{rt['gpu_name']}` &nbsp;|&nbsp; "
        f"**Bellek:** `{vram_txt}` &nbsp;|&nbsp; "
        f"**Model:** `{loaded}` &nbsp;|&nbsp; "
        f"**Mod:** `{active_mode}` &nbsp;|&nbsp; "
        f"**Durum:** `{state_label}`"
    )


def format_file_list(platform: BilgemPlatform, session_id: str) -> str:
    session = platform.sessions.get_or_create(session_id)
    srcs = session.rag.list_sources()
    if not srcs:
        return "Henüz bu oturuma belge yüklenmedi."
    return "\n".join(f"- **{s['source']}** ({s['pages']} sayfa · {s['chunks']} parça · {s['chars']} krk)" for s in srcs)


def build_gradio_app(platform: BilgemPlatform):
    """Modern, responsive ve oturum izoleli Gradio Blocks uygulamasını oluşturur."""
    import gradio as gr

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
                warn = f" ⚠️ {res['injection_warnings']} olası prompt-injection uyarısı etiketlendi" if res["injection_warnings"] else ""
                ok_msgs.append(f"{res['source']} ({res['pages']}s, +{res['chunks_added']} parça, {res['total_ms']}ms){warn}")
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
            yield chat_hist, "", None, format_status_bar(platform, mode, "Boş mesaj engellendi"), gr.update(interactive=True)
            return

        session = platform.sessions.get_or_create(session_id)
        session.settings.similarity_threshold = float(sim_threshold)
        session.settings.top_k = int(top_k)
        session.settings.enable_reranking = bool(rerank)

        chat_hist.append({"role": "user", "content": msg or "Görseli incele"})
        chat_hist.append({"role": "assistant", "content": "⏳ *Yanıt hazırlanıyor...*"})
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
        return format_status_bar(platform, mode, "İptal edildi")

    def _handle_clear(session_id: str, mode: str):
        session = platform.sessions.get_or_create(session_id)
        session.reset_chat()
        return [], None, format_status_bar(platform, mode, "Sohbet temizlendi")

    def _get_sys_info() -> str:
        hw = platform.models.info
        rt = platform.models.get_runtime_status()
        tel = platform.telemetry.summary()
        return (
            f"**OS:** `{hw.os_name}`\n"
            f"**PyTorch / CUDA:** `{hw.pytorch_version}` / `{hw.cuda_version or 'CPU'}`\n"
            f"**Profil:** `{rt['tier']}` (`{rt['compute_dtype']}`, TF32=`{hw.tf32_enabled}`)\n"
            f"**Sistem RAM:** `{hw.available_ram_gb:.1f} / {hw.system_ram_gb:.1f} GB` · Süreç: `{tel['process_ram_gb']} GB`\n"
            f"**OOM Sayısı:** `{rt['oom_events']}` · **Aktif Oturum:** `{platform.sessions.active_count()}`"
        )

    with gr.Blocks(title="BİLGEM AI — Hibrit Türkçe Yapay Zekâ Platformu", css=CUSTOM_CSS) as demo:
        session_state = gr.State(value=platform.sessions.create_session_id())

        # Tek satır canlı üst durum şeridi
        status_bar = gr.Markdown(
            value=format_status_bar(platform, "Otomatik", "Hazır"),
            elem_id="bilgem-status-bar",
        )

        with gr.Row():
            # Sol Panel (scale=1)
            with gr.Column(scale=1, elem_classes=["bilgem-panel"]):
                gr.Markdown("### 📂 Belgeler & Görsel")
                file_input = gr.File(
                    label="Belge Yükle (PDF, DOCX, TXT, MD, CSV)",
                    file_count="multiple",
                    file_types=[".pdf", ".docx", ".txt", ".md", ".csv"],
                )
                upload_btn = gr.Button("Belgeleri İndeksle", elem_classes=["bilgem-primary-btn"])
                upload_status = gr.Textbox(label="İndeksleme Durumu", interactive=False, lines=2)
                file_list_md = gr.Markdown("Henüz bu oturuma belge yüklenmedi.")

                img_input = gr.Image(type="filepath", label="Görsel Yükle (Görsel İnceleme)")
                img_output = gr.Image(label="Üretilen Görsel Önizleme & İndirme")

                with gr.Accordion("⚙️ Gelişmiş Ayarlar & Sistem", open=False):
                    reasoning_sel = gr.Radio(
                        choices=REASONING_CHOICES,
                        value="Otomatik",
                        label="Düşünme Ağırlığı",
                    )
                    use_web_chk = gr.Checkbox(value=True, label="Web Araştırması Etkin")
                    sim_slider = gr.Slider(0.05, 0.85, value=0.25, step=0.05, label="RAG Benzerlik Eşiği")
                    topk_slider = gr.Slider(1, 10, value=5, step=1, label="Top-K Kaynak")
                    chunk_size_num = gr.Slider(300, 1600, value=800, step=100, label="Chunk Boyutu")
                    chunk_overlap_num = gr.Slider(0, 300, value=120, step=20, label="Chunk Örtüşme")
                    rerank_chk = gr.Checkbox(value=True, label="Reranking Etkin")
                    sys_info_md = gr.Markdown(value=_get_sys_info())
                    refresh_sys_btn = gr.Button("Sistem Bilgisini Yenile")

            # Merkez Sohbet Alanı (scale=4)
            with gr.Column(scale=4):
                mode_selector = gr.Radio(
                    choices=MODE_CHOICES,
                    value="Otomatik",
                    label="Çalışma Modu (7 Mod)",
                )

                # 4 Tıklanabilir Başlangıç Kartı
                with gr.Row():
                    starter_btns = [
                        gr.Button(card["title"], elem_classes=["bilgem-starter-btn"])
                        for card in STARTER_CARDS
                    ]

                chatbot = gr.Chatbot(height=560, elem_id="bilgem-chatbot", label="BİLGEM AI Sohbet")

                with gr.Row():
                    msg_box = gr.Textbox(
                        placeholder="Mesajınızı yazın (Enter: Gönder · Shift+Enter: Yeni satır)...",
                        show_label=False,
                        lines=2,
                        max_lines=6,
                        scale=6,
                    )
                    send_btn = gr.Button("Gönder", elem_classes=["bilgem-primary-btn"], scale=1)
                    cancel_btn = gr.Button("İptal", variant="stop", scale=1)
                    clear_btn = gr.Button("Temizle", scale=1)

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

        send_inputs = [msg_box, chatbot, session_state, mode_selector, reasoning_sel, img_input, use_web_chk, sim_slider, topk_slider, rerank_chk]
        send_outputs = [chatbot, msg_box, img_output, status_bar, send_btn]

        send_btn.click(_handle_send, inputs=send_inputs, outputs=send_outputs)
        msg_box.submit(_handle_send, inputs=send_inputs, outputs=send_outputs)
        cancel_btn.click(_handle_cancel, inputs=[session_state, mode_selector], outputs=[status_bar])
        clear_btn.click(_handle_clear, inputs=[session_state, mode_selector], outputs=[chatbot, img_output, status_bar])

    return demo
