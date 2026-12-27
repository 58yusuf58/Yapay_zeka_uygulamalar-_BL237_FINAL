/* ==========================================================================
   BİLGEM AI Pro — Tek Sayfa Web Arayüzü İstemcisi (SSE, Web Audio, Notify)
   ========================================================================== */

(function () {
  "use strict";

  const PREFS_KEY = "bilgem_pro_prefs_v1";
  const DEFAULT_PREFS = {
    theme: "copper",
    sound: true,
    notify: false,
    webSearch: true,
    ragThreshold: 0.25,
    fontSize: "normal",
  };

  const state = {
    sessionId: null,
    mode: "Otomatik",
    reasoning: "Oto",
    streaming: false,
    abortController: null,
    userScrolledUp: false,
    attachments: [], // { kind: "document"|"image", name, storedName?, meta }
    prefs: loadPrefs(),
    audioCtx: null,
  };

  // DOM referansları
  const $ = (id) => document.getElementById(id);
  const el = {
    statusDot: $("status-dot"),
    statusText: $("status-text"),
    drawerVramInfo: $("drawer-vram-info"),
    newChatBtn: $("new-chat-btn"),
    settingsOpenBtn: $("settings-open-btn"),
    settingsCloseBtn: $("settings-close-btn"),
    settingsDrawer: $("settings-drawer"),
    settingsBackdrop: $("settings-backdrop"),
    chatViewport: $("chat-viewport"),
    welcomeView: $("welcome-view"),
    messagesList: $("messages-list"),
    scrollBottomBtn: $("scroll-bottom-btn"),
    attachmentsBar: $("attachments-bar"),
    fileInput: $("file-input"),
    attachBtn: $("attach-btn"),
    promptInput: $("prompt-input"),
    sendBtn: $("send-btn"),
    sendIcon: $("send-icon"),
    stopIcon: $("stop-icon"),
    modePills: $("mode-pills"),
    reasoningPills: $("reasoning-pills"),
    themeGrid: $("theme-grid"),
    prefSound: $("pref-sound"),
    testSoundBtn: $("test-sound-btn"),
    prefNotify: $("pref-notify"),
    prefWeb: $("pref-web"),
    prefRagThreshold: $("pref-rag-threshold"),
    ragThresholdVal: $("rag-threshold-val"),
    fontSizeGroup: $("font-size-group"),
    clearVramBtn: $("clear-vram-btn"),
    dropOverlay: $("drop-overlay"),
    toast: $("toast"),
    hljsDark: $("hljs-dark-css"),
    hljsLight: $("hljs-light-css"),
  };

  /* ------------------------------------------------------------------------
     Tercihler (localStorage) & Tema
     ------------------------------------------------------------------------ */
  function loadPrefs() {
    try {
      const saved = JSON.parse(localStorage.getItem(PREFS_KEY) || "{}");
      return Object.assign({}, DEFAULT_PREFS, saved);
    } catch (_) {
      return Object.assign({}, DEFAULT_PREFS);
    }
  }

  function savePrefs() {
    try {
      localStorage.setItem(PREFS_KEY, JSON.stringify(state.prefs));
    } catch (_) {}
  }

  function applyPrefsToUI() {
    const { theme, fontSize, sound, notify, webSearch, ragThreshold } = state.prefs;
    document.documentElement.setAttribute("data-theme", theme);
    document.documentElement.setAttribute("data-font", fontSize);

    const isLight = theme === "light";
    if (el.hljsDark && el.hljsLight) {
      el.hljsDark.disabled = isLight;
      el.hljsLight.disabled = !isLight;
    }

    el.themeGrid.querySelectorAll(".theme-card").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.themeChoice === theme);
    });
    el.fontSizeGroup.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.fontChoice === fontSize);
    });

    el.prefSound.checked = Boolean(sound);
    el.prefNotify.checked = Boolean(notify);
    el.prefWeb.checked = Boolean(webSearch);
    el.prefRagThreshold.value = String(ragThreshold);
    el.ragThresholdVal.textContent = Number(ragThreshold).toFixed(2);
  }

  /* ------------------------------------------------------------------------
     Web Audio API — Yumuşak, MP3 gerektirmeyen Chime Sesi
     ------------------------------------------------------------------------ */
  function playChime() {
    if (!state.prefs.sound) return;
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return;
      if (!state.audioCtx) state.audioCtx = new AudioCtx();
      const ctx = state.audioCtx;
      if (ctx.state === "suspended") ctx.resume();

      const now = ctx.currentTime;
      const notes = [
        { freq: 880, start: 0.0, dur: 0.22, gain: 0.055 },   // A5
        { freq: 1174.66, start: 0.09, dur: 0.30, gain: 0.048 }, // D6
      ];
      notes.forEach((n) => {
        const osc = ctx.createOscillator();
        const g = ctx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(n.freq, now + n.start);
        g.gain.setValueAtTime(0.0001, now + n.start);
        g.gain.exponentialRampToValueAtTime(n.gain, now + n.start + 0.025);
        g.gain.exponentialRampToValueAtTime(0.0001, now + n.start + n.dur);
        osc.connect(g);
        g.connect(ctx.destination);
        osc.start(now + n.start);
        osc.stop(now + n.start + n.dur + 0.02);
      });
    } catch (_) {}
  }

  /* ------------------------------------------------------------------------
     Tarayıcı Bildirimi (Yalnızca başka sekmedeyken — document.hidden)
     ------------------------------------------------------------------------ */
  function sendDesktopNotification(previewText) {
    if (!state.prefs.notify || !document.hidden) return;
    if (!("Notification" in window) || Notification.permission !== "granted") return;
    try {
      const clean = (previewText || "Yanıtınız hazır.")
        .replace(/[#*`>_~]/g, "")
        .replace(/\s+/g, " ")
        .trim()
        .slice(0, 110);
      new Notification("BİLGEM AI yanıtladı", { body: clean });
    } catch (_) {}
  }

  /* ------------------------------------------------------------------------
     Yardımcılar (Toast, Scroll, Markdown + Highlight.js + Kopyala)
     ------------------------------------------------------------------------ */
  let toastTimer = null;
  function showToast(msg) {
    el.toast.textContent = msg;
    el.toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      el.toast.hidden = true;
    }, 2600);
  }

  function isNearBottom() {
    const v = el.chatViewport;
    return v.scrollHeight - v.scrollTop - v.clientHeight < 76;
  }

  function smartScrollBottom(force) {
    if (force || !state.userScrolledUp) {
      el.chatViewport.scrollTop = el.chatViewport.scrollHeight;
      el.scrollBottomBtn.hidden = true;
    } else {
      el.scrollBottomBtn.hidden = false;
    }
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function copyToClipboard(text, btn, defaultLabel) {
    try {
      await navigator.clipboard.writeText(text);
      btn.classList.add("copied");
      btn.textContent = "Kopyalandı ✓";
      setTimeout(() => {
        btn.classList.remove("copied");
        btn.textContent = defaultLabel;
      }, 1500);
    } catch (_) {
      showToast("Panoya kopyalanamadı.");
    }
  }

  function renderMarkdownInto(container, markdownText) {
    const raw = String(markdownText || "");
    if (window.marked) {
      window.marked.setOptions({ breaks: true, gfm: true });
      container.innerHTML = window.marked.parse(raw);
    } else {
      container.innerHTML = "<p>" + escapeHtml(raw).replace(/\n/g, "<br/>") + "</p>";
    }

    // Her kod bloğunu başlık + tek tıkla Kopyala butonu + highlight.js ile zenginleştir
    container.querySelectorAll("pre").forEach((pre) => {
      if (pre.parentElement && pre.parentElement.classList.contains("code-block-wrap")) return;
      const codeEl = pre.querySelector("code");
      const rawCode = codeEl ? codeEl.textContent || "" : pre.textContent || "";

      let lang = "kod";
      if (codeEl) {
        const cls = Array.from(codeEl.classList).find((c) => c.startsWith("language-"));
        if (cls) lang = cls.replace("language-", "");
        if (window.hljs) {
          try {
            window.hljs.highlightElement(codeEl);
          } catch (_) {}
        }
      }

      const wrap = document.createElement("div");
      wrap.className = "code-block-wrap";

      const head = document.createElement("div");
      head.className = "code-block-head";
      const langSpan = document.createElement("span");
      langSpan.textContent = lang;

      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "code-copy-btn";
      copyBtn.textContent = "Kopyala";
      copyBtn.addEventListener("click", () => copyToClipboard(rawCode, copyBtn, "Kopyala"));

      head.appendChild(langSpan);
      head.appendChild(copyBtn);

      pre.parentNode.insertBefore(wrap, pre);
      wrap.appendChild(head);
      wrap.appendChild(pre);
    });
  }

  /* ------------------------------------------------------------------------
     API Sağlık Durumu & Oturum Yönetimi
     ------------------------------------------------------------------------ */
  async function refreshHealth() {
    try {
      const resp = await fetch("/api/health", { cache: "no-store" });
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const data = await resp.json();
      el.statusDot.classList.remove("busy");
      el.statusDot.classList.add("online");
      const vramLabel = data.cuda_available
        ? `${data.vram_used_gb.toFixed(1)}/${data.vram_total_gb.toFixed(1)} GB VRAM`
        : `CPU · ${data.ram_total_gb.toFixed(0)} GB RAM`;
      const engineName = data.active_engine || data.active_model || "BİLGEM Çekirdek";
      el.statusText.textContent = `${data.gpu_name} · ${vramLabel} · Aktif Motor: ${engineName}`;
      el.drawerVramInfo.textContent = vramLabel;
    } catch (_) {
      el.statusDot.classList.remove("online", "busy");
      el.statusText.textContent = "Bağlantı bekleniyor...";
    }
  }

  async function ensureSession() {
    if (state.sessionId) return state.sessionId;
    try {
      const resp = await fetch("/api/session", { method: "POST" });
      const data = await resp.json();
      state.sessionId = data.session_id || "sess_" + Date.now();
    } catch (_) {
      state.sessionId = "sess_" + Date.now();
    }
    return state.sessionId;
  }

  /* ------------------------------------------------------------------------
     Dosya / Görsel Yükleme (📎 Ataş & Sürükle-Bırak)
     ------------------------------------------------------------------------ */
  function renderAttachmentChips() {
    el.attachmentsBar.innerHTML = "";
    if (!state.attachments.length) {
      el.attachmentsBar.hidden = true;
      return;
    }
    el.attachmentsBar.hidden = false;
    state.attachments.forEach((att, idx) => {
      const chip = document.createElement("div");
      chip.className = "att-chip";
      const icon = att.kind === "image" ? "🖼️" : "📄";
      chip.innerHTML =
        `<span>${icon} ${escapeHtml(att.name)}</span>` +
        `<span class="att-meta">${escapeHtml(att.meta || "")}</span>`;

      const rmBtn = document.createElement("button");
      rmBtn.type = "button";
      rmBtn.title = "Kaldır";
      rmBtn.textContent = "×";
      rmBtn.addEventListener("click", async () => {
        const removed = state.attachments.splice(idx, 1)[0];
        renderAttachmentChips();
        if (removed && removed.kind === "document" && state.sessionId) {
          fetch(`/api/session/${encodeURIComponent(state.sessionId)}/document/${encodeURIComponent(removed.name)}`, {
            method: "DELETE",
          }).catch(() => {});
        }
      });
      chip.appendChild(rmBtn);
      el.attachmentsBar.appendChild(chip);
    });
  }

  async function uploadFiles(fileList) {
    if (!fileList || !fileList.length) return;
    const sid = await ensureSession();
    const form = new FormData();
    form.append("session_id", sid);
    Array.from(fileList).forEach((f) => form.append("files", f));

    showToast("Dosyalar işleniyor...");
    try {
      const resp = await fetch("/api/upload", { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok) {
        showToast(data.detail || "Yükleme hatası.");
        return;
      }

      (data.documents || []).forEach((d) => {
        state.attachments = state.attachments.filter((a) => !(a.kind === "document" && a.name === d.name));
        state.attachments.push({
          kind: "document",
          name: d.name,
          meta: `${d.pages}s · ${d.chunks} parça`,
        });
      });

      (data.images || []).forEach((im) => {
        state.attachments = state.attachments.filter((a) => a.kind !== "image");
        state.attachments.push({
          kind: "image",
          name: im.name,
          storedName: im.stored_name,
          url: im.url,
          meta: "Görsel",
        });
      });

      renderAttachmentChips();
      const count = (data.documents || []).length + (data.images || []).length;
      if (count > 0) showToast(`${count} dosya hazır.`);
      if (data.errors && data.errors.length) showToast(data.errors[0]);
    } catch (_) {
      showToast("Dosya yüklenirken bağlantı hatası oluştu.");
    } finally {
      el.fileInput.value = "";
    }
  }

  /* ------------------------------------------------------------------------
     Mesaj Oluşturma & Canlı SSE Streaming + Gerçek Durdurma
     ------------------------------------------------------------------------ */
  function appendUserMessage(text, attSnapshot) {
    el.welcomeView.hidden = true;
    const row = document.createElement("div");
    row.className = "msg-row user";

    const bubble = document.createElement("div");
    bubble.className = "user-bubble";

    if (attSnapshot.length) {
      const attWrap = document.createElement("div");
      attWrap.className = "user-attachments";
      attSnapshot.forEach((a) => {
        const span = document.createElement("span");
        span.className = "user-att-chip";
        span.textContent = (a.kind === "image" ? "🖼️ " : "📄 ") + a.name;
        attWrap.appendChild(span);
      });
      bubble.appendChild(attWrap);
    }

    const txtNode = document.createElement("div");
    txtNode.textContent = text || "Görseli incele";
    bubble.appendChild(txtNode);
    row.appendChild(bubble);
    el.messagesList.appendChild(row);
  }

  function createAssistantMessageSlot() {
    const row = document.createElement("div");
    row.className = "msg-row assistant";

    const avatar = document.createElement("div");
    avatar.className = "ai-avatar";
    avatar.innerHTML =
      '<svg width="16" height="16" viewBox="0 0 32 32" fill="none">' +
      '<path d="M11 9.5H17.2C19.5 9.5 21 10.8 21 12.8C21 14.3 20.1 15.3 18.8 15.7C20.5 16.1 21.6 17.3 21.6 19C21.6 21.2 19.9 22.5 17.4 22.5H11V9.5Z" stroke="currentColor" stroke-width="2.2" stroke-linejoin="round"/>' +
      '<circle cx="24" cy="8" r="2.6" fill="currentColor"/></svg>';

    const body = document.createElement("div");
    body.className = "ai-body";

    const thinkBox = document.createElement("details");
    thinkBox.className = "think-box";
    thinkBox.hidden = true;
    const thinkSummary = document.createElement("summary");
    const thinkContent = document.createElement("div");
    thinkContent.className = "think-content";
    thinkBox.appendChild(thinkSummary);
    thinkBox.appendChild(thinkContent);

    const typingEl = document.createElement("div");
    typingEl.className = "typing-dots";
    typingEl.innerHTML = "<span></span><span></span><span></span>";

    const mdEl = document.createElement("div");
    mdEl.className = "md-content";

    const mediaEl = document.createElement("div");
    const sourcesEl = document.createElement("div");
    const footerEl = document.createElement("div");
    footerEl.className = "msg-footer";
    footerEl.hidden = true;

    body.appendChild(thinkBox);
    body.appendChild(typingEl);
    body.appendChild(mdEl);
    body.appendChild(mediaEl);
    body.appendChild(sourcesEl);
    body.appendChild(footerEl);

    row.appendChild(avatar);
    row.appendChild(body);
    el.messagesList.appendChild(row);

    return { row, thinkBox, thinkSummary, thinkContent, typingEl, mdEl, mediaEl, sourcesEl, footerEl };
  }

  function setStreamingUI(active) {
    state.streaming = active;
    el.sendBtn.classList.toggle("streaming", active);
    el.sendBtn.title = active ? "Üretimi durdur" : "Gönder";
    el.sendIcon.hidden = active;
    el.stopIcon.hidden = !active;
    el.statusDot.classList.toggle("busy", active);
  }

  async function stopGeneration() {
    if (!state.streaming) return;
    if (state.sessionId) {
      fetch("/api/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: state.sessionId }),
      }).catch(() => {});
    }
    if (state.abortController) {
      state.abortController.abort();
    }
  }

  async function sendMessage() {
    if (state.streaming) {
      await stopGeneration();
      return;
    }

    const msg = el.promptInput.value.trim();
    const imgAtt = state.attachments.find((a) => a.kind === "image");
    if (!msg && !imgAtt) return;

    const sid = await ensureSession();
    const attSnapshot = state.attachments.slice();

    // Gönderim anında kutuyu anında temizle
    el.promptInput.value = "";
    autoResizeInput();

    // Tek seferlik görsel ekini gönderim sonrası temizle (belgeler RAG oturumunda kalır)
    if (imgAtt) {
      state.attachments = state.attachments.filter((a) => a.kind !== "image");
      renderAttachmentChips();
    }

    appendUserMessage(msg, attSnapshot);
    const slot = createAssistantMessageSlot();
    state.userScrolledUp = false;
    smartScrollBottom(true);

    setStreamingUI(true);
    const tStart = performance.now();
    let liveThinkStart = null;
    let liveThinkTimer = null;
    let finalAnswerRaw = "";

    state.abortController = new AbortController();

    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: state.abortController.signal,
        body: JSON.stringify({
          session_id: sid,
          message: msg,
          mode: state.mode,
          reasoning: state.reasoning,
          use_web: Boolean(state.prefs.webSearch),
          similarity_threshold: Number(state.prefs.ragThreshold),
          image_name: imgAtt ? imgAtt.storedName : null,
        }),
      });

      if (!resp.ok || !resp.body) {
        const errData = await resp.json().catch(() => ({}));
        throw new Error(errData.detail || `Sunucu hatası (HTTP ${resp.status})`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      const handleEvent = (evType, data) => {
        slot.typingEl.hidden = true;

        if (evType === "error") {
          renderMarkdownInto(slot.mdEl, `**Hata:** ${data.detail || "Bilinmeyen hata"}`);
          return;
        }

        // Düşünme Süreci Akordeonu + Canlı Süre Sayacı
        if (data.thinking) {
          slot.thinkBox.hidden = false;
          slot.thinkContent.textContent = data.thinking;
          if (data.thinking_open) {
            slot.thinkBox.open = true;
            if (!liveThinkStart) {
              liveThinkStart = performance.now();
              liveThinkTimer = setInterval(() => {
                const sec = ((performance.now() - liveThinkStart) / 1000).toFixed(1);
                slot.thinkSummary.textContent = `🧠 ${sec} sn düşünülüyor…`;
              }, 150);
            }
          } else {
            if (liveThinkTimer) {
              clearInterval(liveThinkTimer);
              liveThinkTimer = null;
            }
            slot.thinkBox.open = false;
            const sec = data.thinking_duration_sec > 0
              ? Number(data.thinking_duration_sec).toFixed(1)
              : liveThinkStart
                ? ((performance.now() - liveThinkStart) / 1000).toFixed(1)
                : "0.1";
            slot.thinkSummary.textContent = `🧠 ${sec} sn düşünüldü`;
          }
        }

        const answerText = data.answer !== undefined ? data.answer : data.text || "";
        if (answerText) {
          finalAnswerRaw = answerText;
          renderMarkdownInto(slot.mdEl, answerText);
        }

        if (data.image_url) {
          slot.mediaEl.innerHTML =
            `<div class="gen-image-wrap">` +
            `<img src="${escapeHtml(data.image_url)}" alt="Üretilen görsel" loading="lazy" />` +
            `<a class="gen-image-dl" href="${escapeHtml(data.image_url)}" download>Görseli indir</a>` +
            `</div>`;
        }

        if (data.done) {
          if (liveThinkTimer) {
            clearInterval(liveThinkTimer);
            liveThinkTimer = null;
          }

          // Tıklanabilir Web Kaynak Bağlantıları & Kaynaklar Çekmecesi
          if (Array.isArray(data.sources) && data.sources.length) {
            slot.sourcesEl.innerHTML = "";

            const webLinks = data.sources.filter(
              (s) => s.url && /^https?:\/\//i.test(String(s.url))
            );
            if (webLinks.length) {
              const linkBar = document.createElement("div");
              linkBar.className = "web-links-bar";
              webLinks.forEach((s, i) => {
                const a = document.createElement("a");
                a.className = "web-link-chip";
                a.href = s.url;
                a.target = "_blank";
                a.rel = "noopener noreferrer";
                a.title = s.url;
                a.textContent = `🌐 [${i + 1}] ${String(s.source || "Kaynak").slice(0, 42)} ↗`;
                linkBar.appendChild(a);
              });
              slot.sourcesEl.appendChild(linkBar);
            }

            const det = document.createElement("details");
            det.className = "sources-box";
            const sum = document.createElement("summary");
            sum.textContent = `📚 ${data.sources.length} Kaynak Kullanıldı ▾`;
            const list = document.createElement("div");
            list.className = "sources-list";
            data.sources.forEach((s, i) => {
              const item = document.createElement("div");
              item.className = "source-item";
              const pct = Math.round((Number(s.score) || 0) * 100);
              const snip = String(s.text || "").slice(0, 180);
              const hasSafeUrl = s.url && /^https?:\/\//i.test(String(s.url));
              const titleHtml = hasSafeUrl
                ? `<a class="source-link" href="${escapeHtml(s.url)}" target="_blank" rel="noopener noreferrer">[${i + 1}] ${escapeHtml(s.source)} ↗</a>`
                : `<strong>[${i + 1}] ${escapeHtml(s.source)} (s.${escapeHtml(s.page)})</strong>`;
              item.innerHTML =
                `${titleHtml} — %${pct}<br/>` +
                `<span>${escapeHtml(snip)}${String(s.text || "").length > 180 ? "…" : ""}</span>`;
              list.appendChild(item);
            });
            det.appendChild(sum);
            det.appendChild(list);
            slot.sourcesEl.appendChild(det);
          }

          // Yanıt Alt Aksiyon & Güven Rozetleri
          slot.footerEl.innerHTML = "";
          const copyAnsBtn = document.createElement("button");
          copyAnsBtn.type = "button";
          copyAnsBtn.className = "msg-action-btn";
          copyAnsBtn.textContent = "Yanıtı Kopyala";
          copyAnsBtn.addEventListener("click", () =>
            copyToClipboard(finalAnswerRaw, copyAnsBtn, "Yanıtı Kopyala")
          );
          slot.footerEl.appendChild(copyAnsBtn);

          const totalSec = data.metrics && data.metrics.total_turn_ms
            ? (Number(data.metrics.total_turn_ms) / 1000).toFixed(2)
            : ((performance.now() - tStart) / 1000).toFixed(2);
          const durBadge = document.createElement("span");
          durBadge.className = "meta-badge";
          durBadge.textContent = `⚡ ${totalSec} sn`;
          slot.footerEl.appendChild(durBadge);

          if (data.ground_check) {
            const gc = data.ground_check;
            const pct = Math.round(Number(gc.support_ratio_pct) || 0);
            const gcBadge = document.createElement("span");
            gcBadge.className = "meta-badge " + (pct >= 70 ? "ground-ok" : "ground-mid");
            gcBadge.title = gc.disclaimer || "BİLGE-Ground Check kaynak örtüşme ölçümü";
            gcBadge.textContent = `🛡️ Ground Check %${pct} · ${gc.status_label}`;
            slot.footerEl.appendChild(gcBadge);
          }

          slot.footerEl.hidden = false;

          if (!data.cancelled) {
            playChime();
            sendDesktopNotification(finalAnswerRaw);
          }
        }

        smartScrollBottom(false);
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split("\n\n");
        buffer = parts.pop() || "";

        for (const frame of parts) {
          let evType = "chunk";
          const dataLines = [];
          for (const line of frame.split("\n")) {
            if (line.startsWith("event:")) evType = line.slice(6).trim();
            else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
          }
          if (!dataLines.length) continue;
          try {
            handleEvent(evType, JSON.parse(dataLines.join("\n")));
          } catch (_) {}
        }
      }
    } catch (err) {
      slot.typingEl.hidden = true;
      if (err && err.name === "AbortError") {
        if (!finalAnswerRaw) {
          renderMarkdownInto(slot.mdEl, "*Üretim kullanıcı tarafından durduruldu.*");
        }
        showToast("Üretim durduruldu.");
      } else {
        renderMarkdownInto(slot.mdEl, `**Bağlantı Hatası:** ${escapeHtml(err.message || String(err))}`);
      }
    } finally {
      if (liveThinkTimer) clearInterval(liveThinkTimer);
      setStreamingUI(false);
      state.abortController = null;
      refreshHealth();
    }
  }

  /* ------------------------------------------------------------------------
     Textarea Otomatik Yükseklik & Olay Bağlantıları
     ------------------------------------------------------------------------ */
  function autoResizeInput() {
    el.promptInput.style.height = "auto";
    el.promptInput.style.height = Math.min(el.promptInput.scrollHeight, 180) + "px";
  }

  function openSettings() {
    el.settingsBackdrop.hidden = false;
    el.settingsDrawer.hidden = false;
    refreshHealth();
  }

  function closeSettings() {
    el.settingsBackdrop.hidden = true;
    el.settingsDrawer.hidden = true;
  }

  function bindEvents() {
    el.promptInput.addEventListener("input", autoResizeInput);
    el.promptInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });
    el.sendBtn.addEventListener("click", sendMessage);

    // Akıllı otomatik kaydırma izleyici
    el.chatViewport.addEventListener("scroll", () => {
      state.userScrolledUp = !isNearBottom();
      el.scrollBottomBtn.hidden = !state.userScrolledUp;
    });
    el.scrollBottomBtn.addEventListener("click", () => {
      state.userScrolledUp = false;
      smartScrollBottom(true);
    });

    // Mod ve Düşünme Seçicileri
    el.modePills.addEventListener("click", (e) => {
      const btn = e.target.closest(".pill-btn");
      if (!btn) return;
      state.mode = btn.dataset.mode;
      el.modePills.querySelectorAll(".pill-btn").forEach((b) => b.classList.toggle("active", b === btn));
    });

    el.reasoningPills.addEventListener("click", (e) => {
      const btn = e.target.closest(".pill-btn");
      if (!btn) return;
      state.reasoning = btn.dataset.reasoning;
      el.reasoningPills.querySelectorAll(".pill-btn").forEach((b) => b.classList.toggle("active", b === btn));
    });

    // 4 Başlangıç Kartı
    document.querySelectorAll(".starter-card").forEach((card) => {
      card.addEventListener("click", () => {
        const mode = card.dataset.mode || "Otomatik";
        const prompt = card.dataset.prompt || "";
        state.mode = mode;
        el.modePills.querySelectorAll(".pill-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
        el.promptInput.value = prompt;
        autoResizeInput();
        el.promptInput.focus();
      });
    });

    // Yeni Sohbet
    el.newChatBtn.addEventListener("click", async () => {
      if (state.streaming) await stopGeneration();
      if (state.sessionId) {
        fetch(`/api/session/${encodeURIComponent(state.sessionId)}/clear`, { method: "POST" }).catch(() => {});
      }
      state.sessionId = null;
      state.attachments = [];
      renderAttachmentChips();
      el.messagesList.innerHTML = "";
      el.welcomeView.hidden = false;
      await ensureSession();
      showToast("Yeni sohbet başlatıldı.");
    });

    // 📎 Ataş + Sürükle-Bırak
    el.attachBtn.addEventListener("click", () => el.fileInput.click());
    el.fileInput.addEventListener("change", () => uploadFiles(el.fileInput.files));

    let dragDepth = 0;
    window.addEventListener("dragenter", (e) => {
      e.preventDefault();
      dragDepth++;
      el.dropOverlay.classList.add("visible");
    });
    window.addEventListener("dragover", (e) => e.preventDefault());
    window.addEventListener("dragleave", () => {
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) el.dropOverlay.classList.remove("visible");
    });
    window.addEventListener("drop", (e) => {
      e.preventDefault();
      dragDepth = 0;
      el.dropOverlay.classList.remove("visible");
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
        uploadFiles(e.dataTransfer.files);
      }
    });

    // ⚙️ Ayarlar Paneli
    el.settingsOpenBtn.addEventListener("click", openSettings);
    el.settingsCloseBtn.addEventListener("click", closeSettings);
    el.settingsBackdrop.addEventListener("click", closeSettings);
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (!el.settingsDrawer.hidden) closeSettings();
        else if (state.streaming) stopGeneration();
      }
    });

    el.themeGrid.addEventListener("click", (e) => {
      const card = e.target.closest(".theme-card");
      if (!card) return;
      state.prefs.theme = card.dataset.themeChoice;
      savePrefs();
      applyPrefsToUI();
    });

    el.fontSizeGroup.addEventListener("click", (e) => {
      const btn = e.target.closest(".seg-btn");
      if (!btn) return;
      state.prefs.fontSize = btn.dataset.fontChoice;
      savePrefs();
      applyPrefsToUI();
    });

    el.prefSound.addEventListener("change", () => {
      state.prefs.sound = el.prefSound.checked;
      savePrefs();
    });

    el.testSoundBtn.addEventListener("click", () => {
      const prev = state.prefs.sound;
      state.prefs.sound = true;
      playChime();
      state.prefs.sound = prev;
    });

    el.prefNotify.addEventListener("change", async () => {
      if (el.prefNotify.checked && "Notification" in window) {
        const perm = await Notification.requestPermission();
        if (perm !== "granted") {
          el.prefNotify.checked = false;
          state.prefs.notify = false;
          savePrefs();
          showToast("Tarayıcı bildirim izni verilmedi.");
          return;
        }
      }
      state.prefs.notify = el.prefNotify.checked;
      savePrefs();
    });

    el.prefWeb.addEventListener("change", () => {
      state.prefs.webSearch = el.prefWeb.checked;
      savePrefs();
    });

    el.prefRagThreshold.addEventListener("input", () => {
      const v = Number(el.prefRagThreshold.value);
      el.ragThresholdVal.textContent = v.toFixed(2);
      state.prefs.ragThreshold = v;
      savePrefs();
    });

    el.clearVramBtn.addEventListener("click", async () => {
      el.clearVramBtn.disabled = true;
      try {
        const resp = await fetch("/api/vram/clear", { method: "POST" });
        const data = await resp.json();
        const freed = (data.unloaded || []).length
          ? `Temizlendi: ${data.unloaded.join(", ")}`
          : "VRAM önbelleği tazelendi";
        showToast(`${freed} (Boş: ${Number(data.vram_free_gb || 0).toFixed(1)} GB)`);
        refreshHealth();
      } catch (_) {
        showToast("VRAM temizleme isteği başarısız.");
      } finally {
        el.clearVramBtn.disabled = false;
      }
    });
  }

  // Başlat
  applyPrefsToUI();
  bindEvents();
  ensureSession();
  refreshHealth();
})();
