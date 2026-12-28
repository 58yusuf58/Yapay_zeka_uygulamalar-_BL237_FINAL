/* ==========================================================================
   BİLGEM AI Pro — Modern AI Web İstemcisi
   Sohbet Geçmişi, Sekmeli Ayarlar, TTS, Sesli Yazma, Akıcı SSE & Durdurma
   ========================================================================== */

(function () {
  "use strict";

  const PREFS_KEY = "bilgem_pro_prefs_v1";
  const CHATS_KEY = "bilgem_pro_chats_v1";
  const ACTIVE_CHAT_KEY = "bilgem_pro_active_chat_v1";

  const DEFAULT_PREFS = {
    theme: "copper",
    fontSize: "normal",
    sound: true,
    notify: false,
    webSearch: true,
    ragThreshold: 0.25,
    customInstructions: "",
    temperature: 0.5,
    responseLength: "balanced",
    tone: "natural",
    memoryProfile: "auto",
  };

  const state = {
    chats: loadChats(), // [{ id, sessionId, title, updatedAt, messages: [] }]
    activeChatId: null,
    sessionId: null,
    mode: "Otomatik",
    reasoning: "Oto",
    streaming: false,
    abortController: null,
    userScrolledUp: false,
    attachments: [], // { kind: "document"|"image", name, storedName?, meta }
    prefs: loadPrefs(),
    audioCtx: null,
    recognition: null,
    recording: false,
    speakingBtn: null,
    healthTimer: null,
    healthInFlight: false,
    lastHealthStatus: "unknown",
    lastFallbackNotice: "",
  };

  // DOM referansları
  const $ = (id) => document.getElementById(id);
  const el = {
    appLayout: $("app-layout"),
    chatSidebar: $("chat-sidebar"),
    sidebarBackdrop: $("sidebar-backdrop"),
    sidebarToggleBtn: $("sidebar-toggle-btn"),
    sidebarCloseBtn: $("sidebar-close-btn"),
    sidebarNewChatBtn: $("sidebar-new-chat-btn"),
    sidebarSettingsBtn: $("sidebar-settings-btn"),
    chatHistoryList: $("chat-history-list"),
    chatCountBadge: $("chat-count-badge"),
    statusDot: $("status-dot"),
    statusText: $("status-text"),
    statusPill: $("status-pill"),
    drawerVramInfo: $("drawer-vram-info"),
    memoryProfileGroup: $("memory-profile-group"),
    profileActiveBadge: $("profile-active-badge"),
    profileFallbackNote: $("profile-fallback-note"),
    newChatBtn: $("new-chat-btn"),
    settingsOpenBtn: $("settings-open-btn"),
    settingsCloseBtn: $("settings-close-btn"),
    settingsDrawer: $("settings-drawer"),
    settingsBackdrop: $("settings-backdrop"),
    settingsTabs: $("settings-tabs"),
    chatViewport: $("chat-viewport"),
    welcomeView: $("welcome-view"),
    messagesList: $("messages-list"),
    scrollBottomBtn: $("scroll-bottom-btn"),
    attachmentsBar: $("attachments-bar"),
    fileInput: $("file-input"),
    attachBtn: $("attach-btn"),
    voiceInputBtn: $("voice-input-btn"),
    promptInput: $("prompt-input"),
    sendBtn: $("send-btn"),
    sendIcon: $("send-icon"),
    stopIcon: $("stop-icon"),
    modePills: $("mode-pills"),
    reasoningPills: $("reasoning-pills"),
    themeGrid: $("theme-grid"),
    fontSizeGroup: $("font-size-group"),
    prefCustomInstructions: $("pref-custom-instructions"),
    prefTemperature: $("pref-temperature"),
    temperatureVal: $("temperature-val"),
    tempPresets: $("temp-presets"),
    lengthGroup: $("length-group"),
    toneGroup: $("tone-group"),
    prefSound: $("pref-sound"),
    testSoundBtn: $("test-sound-btn"),
    prefNotify: $("pref-notify"),
    prefWeb: $("pref-web"),
    prefRagThreshold: $("pref-rag-threshold"),
    ragThresholdVal: $("rag-threshold-val"),
    exportMdBtn: $("export-md-btn"),
    exportJsonBtn: $("export-json-btn"),
    clearVramBtn: $("clear-vram-btn"),
    deleteAllChatsBtn: $("delete-all-chats-btn"),
    dropOverlay: $("drop-overlay"),
    toast: $("toast"),
    hljsDark: $("hljs-dark-css"),
    hljsLight: $("hljs-light-css"),
  };

  /* ------------------------------------------------------------------------
     Tercihler & Sohbet Geçmişi (localStorage)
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

  function loadChats() {
    try {
      const parsed = JSON.parse(localStorage.getItem(CHATS_KEY) || "[]");
      return Array.isArray(parsed) ? parsed : [];
    } catch (_) {
      return [];
    }
  }

  function saveChats() {
    try {
      localStorage.setItem(CHATS_KEY, JSON.stringify(state.chats));
      if (state.activeChatId) {
        localStorage.setItem(ACTIVE_CHAT_KEY, state.activeChatId);
      }
    } catch (_) {}
    updateChatCountBadge();
  }

  function updateChatCountBadge() {
    if (el.chatCountBadge) {
      el.chatCountBadge.textContent = `${state.chats.length} sohbet`;
    }
  }

  function getActiveChat() {
    return state.chats.find((c) => c.id === state.activeChatId) || null;
  }

  function deriveChatTitle(text) {
    const clean = String(text || "").replace(/\s+/g, " ").trim();
    if (!clean) return "Yeni Sohbet";
    return clean.length > 36 ? clean.slice(0, 36).trim() + "…" : clean;
  }

  function applyPrefsToUI() {
    const {
      theme,
      fontSize,
      sound,
      notify,
      webSearch,
      ragThreshold,
      customInstructions,
      temperature,
      responseLength,
      tone,
    } = state.prefs;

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
    el.lengthGroup.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.lengthChoice === responseLength);
    });
    el.toneGroup.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.toneChoice === tone);
    });

    el.prefCustomInstructions.value = customInstructions || "";
    el.prefTemperature.value = String(temperature);
    el.temperatureVal.textContent = Number(temperature).toFixed(2);
    el.tempPresets.querySelectorAll(".mini-btn").forEach((b) => {
      const target = Number(b.dataset.temp);
      b.classList.toggle("active", Math.abs(target - Number(temperature)) < 0.06);
    });

    el.prefSound.checked = Boolean(sound);
    el.prefNotify.checked = Boolean(notify);
    el.prefWeb.checked = Boolean(webSearch);
    el.prefRagThreshold.value = String(ragThreshold);
    el.ragThresholdVal.textContent = Number(ragThreshold).toFixed(2);

    const memProf = state.prefs.memoryProfile || "auto";
    if (el.memoryProfileGroup) {
      el.memoryProfileGroup.querySelectorAll(".profile-card").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.profileChoice === memProf);
      });
    }
  }

  /* ------------------------------------------------------------------------
     Web Audio API — Yumuşak Chime & Masaüstü Bildirimi & Türkçe TTS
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
        { freq: 880, start: 0.0, dur: 0.22, gain: 0.055 },
        { freq: 1174.66, start: 0.09, dur: 0.30, gain: 0.048 },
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

  function stopSpeaking() {
    if ("speechSynthesis" in window) {
      try {
        window.speechSynthesis.cancel();
      } catch (_) {}
    }
    if (state.speakingBtn) {
      state.speakingBtn.classList.remove("speaking");
      state.speakingBtn.textContent = "🔊 Sesli Oku";
      state.speakingBtn = null;
    }
  }

  function toggleSpeakText(rawText, btn) {
    if (!("speechSynthesis" in window)) {
      showToast("Tarayıcınız sesli okuma (TTS) özelliğini desteklemiyor.");
      return;
    }
    if (state.speakingBtn === btn) {
      stopSpeaking();
      return;
    }
    stopSpeaking();

    const plain = String(rawText || "")
      .replace(/```[\s\S]*?```/g, " kod bloğu ")
      .replace(/[#*_`>~]/g, "")
      .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
      .replace(/\s+/g, " ")
      .trim();
    if (!plain) return;

    const utter = new SpeechSynthesisUtterance(plain);
    utter.lang = "tr-TR";
    utter.rate = 1.02;
    const voices = window.speechSynthesis.getVoices ? window.speechSynthesis.getVoices() : [];
    const trVoice = voices.find((v) => v.lang && v.lang.toLowerCase().startsWith("tr"));
    if (trVoice) utter.voice = trVoice;

    btn.classList.add("speaking");
    btn.textContent = "⏹ Durdur";
    state.speakingBtn = btn;

    utter.onend = () => stopSpeaking();
    utter.onerror = () => stopSpeaking();
    window.speechSynthesis.speak(utter);
  }

  /* ------------------------------------------------------------------------
     🎤 Sesli Yazma (Web Speech API tr-TR)
     ------------------------------------------------------------------------ */
  function toggleVoiceInput() {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      showToast("Bu tarayıcı sesli yazmayı (Web Speech API) desteklemiyor.");
      return;
    }
    if (state.recording && state.recognition) {
      try {
        state.recognition.stop();
      } catch (_) {}
      return;
    }

    const rec = new SpeechRec();
    rec.lang = "tr-TR";
    rec.interimResults = true;
    rec.continuous = false;
    state.recognition = rec;

    const baseVal = el.promptInput.value.trim();
    rec.onstart = () => {
      state.recording = true;
      el.voiceInputBtn.classList.add("recording");
      el.voiceInputBtn.title = "Dinleniyor… Durdurmak için tıklayın";
      showToast("🎤 Dinleniyor (Türkçe)...");
    };
    rec.onresult = (event) => {
      let transcript = "";
      for (let i = 0; i < event.results.length; i++) {
        transcript += event.results[i][0].transcript;
      }
      el.promptInput.value = baseVal ? `${baseVal} ${transcript.trim()}` : transcript.trim();
      autoResizeInput();
    };
    rec.onerror = () => {
      showToast("Mikrofon erişimi alınamadı veya ses algılanamadı.");
    };
    rec.onend = () => {
      state.recording = false;
      el.voiceInputBtn.classList.remove("recording");
      el.voiceInputBtn.title = "Sesli yazma (Türkçe mikrofon)";
      el.promptInput.focus();
    };
    try {
      rec.start();
    } catch (_) {
      state.recording = false;
      el.voiceInputBtn.classList.remove("recording");
    }
  }

  /* ------------------------------------------------------------------------
     Hafif Oturum İçi Hatırlatıcı Yoklaması (Boşta 0 istek, aktifken 20 sn)
     ------------------------------------------------------------------------ */
  let reminderPollTimer = null;
  let reminderPollInFlight = false;

  function stopReminderPolling() {
    if (reminderPollTimer !== null) {
      clearInterval(reminderPollTimer);
      reminderPollTimer = null;
    }
  }

  function appendPlainReminderMessage(bodyText) {
    const chat = getActiveChat();
    if (!chat) return;
    el.welcomeView.hidden = true;
    const slot = createAssistantMessageSlot(false);
    const p = document.createElement("p");
    p.textContent = String(bodyText || "");
    slot.mdEl.textContent = "";
    slot.mdEl.appendChild(p);
    chat.messages.push({
      role: "assistant",
      text: String(bodyText || ""),
      answer: String(bodyText || ""),
      thinking: "",
      thinkingDurationSec: 0,
      sources: [],
      groundCheck: null,
      totalSec: "0.00",
    });
    chat.updatedAt = Date.now();
    saveChats();
    smartScrollBottom(false);
  }

  async function pollDueReminders() {
    if (reminderPollInFlight || !state.sessionId) return;
    reminderPollInFlight = true;
    try {
      const resp = await fetch(`/api/reminders/due?session_id=${encodeURIComponent(state.sessionId)}`, {
        cache: "no-store",
      });
      if (!resp.ok) return;
      const data = await resp.json();
      const dueList = Array.isArray(data.due) ? data.due : [];
      for (const item of dueList) {
        const tStr = item && item.time_local ? String(item.time_local) : "";
        const lbl = item && item.label ? String(item.label) : "Hatırlatıcı";
        const body = tStr ? `⏰ Hatırlatıcı (${tStr}): ${lbl}` : `⏰ Hatırlatıcı: ${lbl}`;
        if ("Notification" in window && Notification.permission === "granted") {
          try {
            new Notification("BİLGEM AI", { body });
          } catch (_) {}
        }
        showToast(body);
        appendPlainReminderMessage(body);
      }
      if (Number(data.active_count || 0) <= 0) {
        stopReminderPolling();
      }
    } catch (_) {
    } finally {
      reminderPollInFlight = false;
    }
  }

  function syncReminderPolling(activeCount, fromUserAction) {
    const count = Number(activeCount || 0);
    if (count > 0) {
      if (fromUserAction && "Notification" in window && Notification.permission === "default") {
        try {
          const p = Notification.requestPermission();
          if (p && typeof p.catch === "function") p.catch(() => {});
        } catch (_) {}
      }
      if (reminderPollTimer === null) {
        reminderPollTimer = setInterval(pollDueReminders, 20000);
      }
    } else {
      stopReminderPolling();
    }
  }

  window.addEventListener("beforeunload", stopReminderPolling);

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

  function smartScrollBottom(force, smooth) {
    if (force || !state.userScrolledUp) {
      if (smooth && typeof el.chatViewport.scrollTo === "function") {
        el.chatViewport.scrollTo({ top: el.chatViewport.scrollHeight, behavior: "smooth" });
      } else {
        el.chatViewport.scrollTop = el.chatViewport.scrollHeight;
      }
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
    } catch (_) {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }
    if (btn) {
      btn.textContent = "Kopyalandı ✓";
      setTimeout(() => {
        btn.textContent = defaultLabel || "Kopyala";
      }, 1500);
    }
  }

  let markedConfigured = false;
  function highlightCodeBlocksIn(container) {
    if (!window.hljs || !container) return;
    container.querySelectorAll("pre code").forEach((codeEl) => {
      if (codeEl.dataset.highlighted === "yes") return;
      try {
        window.hljs.highlightElement(codeEl);
        codeEl.dataset.highlighted = "yes";
      } catch (_) {}
    });
  }

  function sanitizeRenderedHtml(dirtyHtml) {
    const html = String(dirtyHtml || "");
    if (window.DOMPurify && typeof window.DOMPurify.sanitize === "function") {
      return window.DOMPurify.sanitize(html, {
        USE_PROFILES: { html: true },
        FORBID_TAGS: ["script", "style", "iframe", "object", "embed", "form", "input", "textarea", "base", "meta", "link"],
        FORBID_ATTR: ["style", "onerror", "onload", "onclick", "onmouseover", "onfocus", "onblur", "onanimationstart", "srcdoc"],
      });
    }
    // Yerleşik güvenli yedek temizleyici (CDN/DOMPurify erişilemezse: sıkı etiket + URL beyaz listesi)
    const tpl = document.createElement("template");
    tpl.innerHTML = html;
    const blockedTags = new Set([
      "script", "style", "iframe", "object", "embed", "form", "input", "textarea",
      "svg", "math", "base", "meta", "link", "noscript", "template",
    ]);
    const urlAttrs = new Set(["href", "src", "xlink:href", "formaction", "action", "poster", "background"]);
    const blockedAttrs = new Set(["style", "srcdoc", "srcset", "dynsrc", "lowsrc"]);
    const isSafeUrl = (raw) => {
      const compact = String(raw || "").replace(/[\u0000-\u0020]+/g, "").toLowerCase();
      if (!compact) return true;
      return (
        compact.startsWith("https://") ||
        compact.startsWith("http://") ||
        compact.startsWith("mailto:") ||
        compact.startsWith("/") ||
        compact.startsWith("#")
      );
    };
    const walk = (node) => {
      const children = Array.from(node.childNodes || []);
      for (const child of children) {
        if (child.nodeType === 1) {
          const tag = child.tagName.toLowerCase();
          if (blockedTags.has(tag)) {
            child.remove();
            continue;
          }
          for (const attr of Array.from(child.attributes || [])) {
            const name = attr.name.toLowerCase();
            if (name.startsWith("on") || blockedAttrs.has(name)) {
              child.removeAttribute(attr.name);
            } else if (urlAttrs.has(name) && !isSafeUrl(attr.value)) {
              child.removeAttribute(attr.name);
            }
          }
          walk(child);
        }
      }
    };
    walk(tpl.content);
    return tpl.innerHTML;
  }

  function renderMarkdownInto(container, markdownText, options) {
    const opts = options || {};
    const doHighlight = opts.highlight !== false;
    const raw = String(markdownText || "");
    if (window.marked) {
      if (!markedConfigured) {
        window.marked.setOptions({ breaks: true, gfm: true });
        markedConfigured = true;
      }
      container.innerHTML = sanitizeRenderedHtml(window.marked.parse(raw));
    } else {
      container.innerHTML = "<p>" + escapeHtml(raw).replace(/\n/g, "<br/>") + "</p>";
    }

    container.querySelectorAll("pre").forEach((pre) => {
      if (pre.parentElement && pre.parentElement.classList.contains("code-block-wrap")) return;
      const codeEl = pre.querySelector("code");
      const rawCode = codeEl ? codeEl.textContent || "" : pre.textContent || "";

      let lang = "kod";
      if (codeEl) {
        const cls = Array.from(codeEl.classList).find((c) => c.startsWith("language-"));
        if (cls) lang = cls.replace("language-", "");
        if (doHighlight && window.hljs) {
          try {
            window.hljs.highlightElement(codeEl);
            codeEl.dataset.highlighted = "yes";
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
     API Sağlık Durumu, Oturum ve Sohbet Geçmişi Senkronizasyonu
     ------------------------------------------------------------------------ */
  async function fetchWithTimeout(url, options, timeoutMs) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs || 8000);
    try {
      return await fetch(url, Object.assign({}, options || {}, { signal: ctrl.signal }));
    } finally {
      clearTimeout(timer);
    }
  }

  function scheduleHealthPoll(delayMs) {
    if (state.healthTimer) {
      clearTimeout(state.healthTimer);
      state.healthTimer = null;
    }
    if (document.hidden) return;
    state.healthTimer = setTimeout(() => {
      refreshHealth();
    }, delayMs);
  }

  function applyHealthSnapshot(data) {
    if (!data) return;
    const rtStatus = String(data.status || "ready").toLowerCase();
    state.lastHealthStatus = rtStatus;

    el.statusDot.classList.remove("online", "busy", "error");
    if (rtStatus === "loading" || rtStatus === "switching" || state.streaming) {
      el.statusDot.classList.add("busy");
    } else if (rtStatus === "error") {
      el.statusDot.classList.add("error");
    } else {
      el.statusDot.classList.add("online");
    }

    const vramUsed = Number(data.vram_used_gb || 0);
    const vramTotal = Number(data.vram_total_gb || 0);
    const ramTotal = Number(data.ram_total_gb || 0);
    const vramLabel = data.cuda_available
      ? `${vramUsed.toFixed(1)}/${vramTotal.toFixed(1)} GB VRAM`
      : `CPU · ${ramTotal.toFixed(0)} GB RAM`;
    const engineName = data.active_engine || data.active_model || "BİLGEM Çekirdek";
    const gpuName = data.gpu_name || "CPU";

    if (rtStatus === "loading" || rtStatus === "switching") {
      const detail = data.state_detail || `${engineName} hazırlanıyor...`;
      el.statusText.textContent = `${detail} · ${vramLabel}`;
    } else if (rtStatus === "error" && data.last_error_type) {
      el.statusText.textContent = `${gpuName} · ${vramLabel} · Hata (${data.last_error_type})`;
    } else if (data.fallback_reason) {
      el.statusText.textContent = `${gpuName} · ${vramLabel} · Aktif Motor: ${engineName} (Otomatik Geçiş)`;
    } else {
      el.statusText.textContent = `${gpuName} · ${vramLabel} · Aktif Motor: ${engineName}`;
    }

    if (el.statusPill) {
      const tipParts = [`Durum: ${rtStatus}`, `Motor: ${engineName}`, vramLabel];
      if (data.fallback_reason) tipParts.push(data.fallback_reason);
      if (data.last_error) tipParts.push(`Son hata: ${data.last_error}`);
      el.statusPill.title = tipParts.join(" · ");
    }

    if (el.drawerVramInfo) {
      el.drawerVramInfo.textContent = vramLabel;
    }

    if (el.profileActiveBadge && data.active_profile_label) {
      const modePrefix = data.selected_profile_mode === "auto" ? "Oto → " : "";
      el.profileActiveBadge.textContent = `${modePrefix}${data.active_profile_label}`;
    }
    if (el.memoryProfileGroup && data.selected_profile_mode) {
      state.prefs.memoryProfile = data.selected_profile_mode;
      el.memoryProfileGroup.querySelectorAll(".profile-card").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.profileChoice === data.selected_profile_mode);
      });
    }
    if (el.profileFallbackNote) {
      if (data.fallback_reason) {
        el.profileFallbackNote.textContent = `ℹ️ ${data.fallback_reason}`;
        el.profileFallbackNote.classList.add("profile-fallback-badge");
        el.profileFallbackNote.hidden = false;
      } else {
        el.profileFallbackNote.hidden = true;
      }
    }
  }

  async function refreshHealth() {
    if (state.healthInFlight) return;
    state.healthInFlight = true;
    try {
      const resp = await fetchWithTimeout("/api/health", { cache: "no-store" }, 8000);
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const data = await resp.json();
      applyHealthSnapshot(data);
      const isTransient = data.status === "loading" || data.status === "switching";
      scheduleHealthPoll(isTransient ? 3500 : 15000);
    } catch (_) {
      state.lastHealthStatus = "disconnected";
      el.statusDot.classList.remove("online", "busy", "error");
      el.statusText.textContent = "Bağlantı bekleniyor...";
      scheduleHealthPoll(3500);
    } finally {
      state.healthInFlight = false;
    }
  }

  async function selectMemoryProfile(profileKey) {
    if (!profileKey) return;
    if (state.streaming) {
      showToast("Yanıt üretilirken bellek profili değiştirilemez; önce Durdur'a basın.");
      return;
    }
    const btns = el.memoryProfileGroup ? Array.from(el.memoryProfileGroup.querySelectorAll(".profile-card")) : [];
    btns.forEach((b) => { b.disabled = true; });
    el.statusDot.classList.remove("online", "error");
    el.statusDot.classList.add("busy");
    el.statusText.textContent = "Bellek profili değiştiriliyor, VRAM temizleniyor...";
    try {
      const resp = await fetchWithTimeout(
        "/api/profile",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ profile: profileKey, preload: false }),
        },
        15000
      );
      const data = await resp.json();
      if (!resp.ok) {
        showToast(data.detail || "Bellek profili değiştirilemedi.");
        return;
      }
      state.prefs.memoryProfile = data.selected_profile_mode || profileKey;
      savePrefs();
      applyPrefsToUI();
      const freedTxt = Number(data.freed_gb || 0) > 0 ? ` · ${Number(data.freed_gb).toFixed(1)} GB VRAM açıldı` : "";
      showToast(`Aktif Profil: ${data.active_profile_label || profileKey}${freedTxt}`);
      await refreshHealth();
    } catch (_) {
      showToast("Profil değiştirme isteği zaman aşımına uğradı.");
      refreshHealth();
    } finally {
      btns.forEach((b) => { b.disabled = false; });
    }
  }

  async function allocateBackendSession() {
    try {
      const resp = await fetchWithTimeout("/api/session", { method: "POST" }, 8000);
      const data = await resp.json();
      return data.session_id || "sess_" + Date.now();
    } catch (_) {
      return "sess_" + Date.now();
    }
  }

  async function syncChatToBackend(chat) {
    if (!chat || !chat.sessionId) return;
    const compact = (chat.messages || []).map((m) => ({
      role: m.role,
      content: m.role === "assistant" ? (m.answer || m.text || "") : (m.text || ""),
    }));
    try {
      await fetch(`/api/session/${encodeURIComponent(chat.sessionId)}/sync`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: compact }),
      });
    } catch (_) {}
  }

  async function createNewChat(silent) {
    if (state.streaming) await stopGeneration();
    stopSpeaking();
    const sid = await allocateBackendSession();
    const chat = {
      id: "chat_" + Date.now() + "_" + Math.random().toString(36).slice(2, 6),
      sessionId: sid,
      title: "Yeni Sohbet",
      updatedAt: Date.now(),
      messages: [],
    };
    state.chats.unshift(chat);
    state.activeChatId = chat.id;
    state.sessionId = sid;
    state.attachments = [];
    renderAttachmentChips();
    saveChats();
    renderSidebarHistory();
    renderActiveChatMessages();
    closeMobileSidebar();
    if (!silent) showToast("Yeni sohbet başlatıldı.");
    el.promptInput.focus();
    return chat;
  }

  async function switchToChat(chatId) {
    if (state.streaming) await stopGeneration();
    stopSpeaking();
    const target = state.chats.find((c) => c.id === chatId);
    if (!target) return;
    state.activeChatId = target.id;
    state.sessionId = target.sessionId;
    state.attachments = [];
    renderAttachmentChips();
    saveChats();
    renderSidebarHistory();
    renderActiveChatMessages();
    closeMobileSidebar();
    await syncChatToBackend(target);
  }

  async function renameChat(chatId) {
    const target = state.chats.find((c) => c.id === chatId);
    if (!target) return;
    const nextTitle = window.prompt("Sohbet adını düzenleyin:", target.title || "Yeni Sohbet");
    if (nextTitle === null) return;
    const clean = nextTitle.trim();
    if (!clean) return;
    target.title = clean.slice(0, 64);
    target.updatedAt = Date.now();
    saveChats();
    renderSidebarHistory();
  }

  async function deleteChat(chatId) {
    if (state.streaming && state.activeChatId === chatId) await stopGeneration();
    const idx = state.chats.findIndex((c) => c.id === chatId);
    if (idx === -1) return;
    const [removed] = state.chats.splice(idx, 1);
    if (removed && removed.sessionId) {
      fetch(`/api/session/${encodeURIComponent(removed.sessionId)}`, { method: "DELETE" }).catch(() => {});
    }
    if (state.activeChatId === chatId) {
      if (state.chats.length > 0) {
        await switchToChat(state.chats[0].id);
      } else {
        await createNewChat(true);
      }
    } else {
      saveChats();
      renderSidebarHistory();
    }
    showToast("Sohbet silindi.");
  }

  function renderSidebarHistory() {
    el.chatHistoryList.innerHTML = "";
    updateChatCountBadge();
    if (!state.chats.length) {
      const empty = document.createElement("div");
      empty.className = "history-empty";
      empty.textContent = "Henüz kayıtlı sohbet yok.";
      el.chatHistoryList.appendChild(empty);
      return;
    }

    const sorted = state.chats.slice().sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
    sorted.forEach((chat) => {
      const row = document.createElement("div");
      row.className = "history-item" + (chat.id === state.activeChatId ? " active" : "");
      row.dataset.chatId = chat.id;

      const titleSpan = document.createElement("span");
      titleSpan.className = "history-item-title";
      titleSpan.textContent = chat.title || "Yeni Sohbet";
      titleSpan.title = chat.title || "Yeni Sohbet";

      const actions = document.createElement("div");
      actions.className = "history-item-actions";

      const renBtn = document.createElement("button");
      renBtn.type = "button";
      renBtn.className = "history-mini-btn";
      renBtn.title = "Yeniden adlandır";
      renBtn.textContent = "✏️";
      renBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        renameChat(chat.id);
      });

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "history-mini-btn del";
      delBtn.title = "Sohbeti sil";
      delBtn.textContent = "🗑️";
      delBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        deleteChat(chat.id);
      });

      actions.appendChild(renBtn);
      actions.appendChild(delBtn);

      row.appendChild(titleSpan);
      row.appendChild(actions);
      row.addEventListener("click", () => switchToChat(chat.id));
      el.chatHistoryList.appendChild(row);
    });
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

  async function ensureActiveChat() {
    let chat = getActiveChat();
    if (!chat) {
      chat = await createNewChat(true);
    }
    if (!chat.sessionId) {
      chat.sessionId = await allocateBackendSession();
      state.sessionId = chat.sessionId;
      saveChats();
    }
    state.sessionId = chat.sessionId;
    return chat;
  }

  async function uploadFiles(fileList) {
    if (!fileList || !fileList.length) return;
    const chat = await ensureActiveChat();
    const form = new FormData();
    form.append("session_id", chat.sessionId);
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
        state.attachments.push({ kind: "document", name: d.name, meta: `${d.pages}s · ${d.chunks} parça` });
      });

      (data.images || []).forEach((im) => {
        state.attachments = state.attachments.filter((a) => a.kind !== "image");
        state.attachments.push({ kind: "image", name: im.name, storedName: im.stored_name, url: im.url, meta: "Görsel" });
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
     Mesaj Oluşturma, Geçmişi Çizme, Düzenle & Tekrar Gönder, Yeniden Üret
     ------------------------------------------------------------------------ */
  function removeTypingIndicator(slot) {
    if (slot && slot.typingEl) {
      if (slot.typingEl.parentNode) {
        slot.typingEl.parentNode.removeChild(slot.typingEl);
      }
      slot.typingEl = null;
    }
  }

  function appendUserMessage(text, attSnapshot, msgIndex) {
    el.welcomeView.hidden = true;
    const row = document.createElement("div");
    row.className = "msg-row user";
    row.dataset.msgIndex = String(msgIndex);

    const bubble = document.createElement("div");
    bubble.className = "user-bubble";

    if (attSnapshot && attSnapshot.length) {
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

    const actions = document.createElement("div");
    actions.className = "user-msg-actions";

    const editBtn = document.createElement("button");
    editBtn.type = "button";
    editBtn.className = "msg-action-btn";
    editBtn.textContent = "✏️ Düzenle";
    editBtn.addEventListener("click", () => startInlineEditUserMessage(row, msgIndex, text));

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "msg-action-btn";
    copyBtn.textContent = "Kopyala";
    copyBtn.addEventListener("click", () => copyToClipboard(text || "", copyBtn, "Kopyala"));

    actions.appendChild(editBtn);
    actions.appendChild(copyBtn);

    row.appendChild(bubble);
    row.appendChild(actions);
    el.messagesList.appendChild(row);
    return row;
  }

  function startInlineEditUserMessage(row, msgIndex, currentText) {
    if (state.streaming) {
      showToast("Yanıt üretilirken düzenleme yapılamaz.");
      return;
    }
    row.innerHTML = "";
    const wrap = document.createElement("div");
    wrap.className = "inline-edit-wrap";

    const ta = document.createElement("textarea");
    ta.className = "inline-edit-textarea";
    ta.value = currentText || "";

    const actRow = document.createElement("div");
    actRow.className = "inline-edit-actions";

    const cancelBtn = document.createElement("button");
    cancelBtn.type = "button";
    cancelBtn.className = "msg-action-btn";
    cancelBtn.textContent = "İptal";
    cancelBtn.addEventListener("click", () => renderActiveChatMessages());

    const saveBtn = document.createElement("button");
    saveBtn.type = "button";
    saveBtn.className = "primary-btn";
    saveBtn.textContent = "Kaydet ve Gönder";
    saveBtn.addEventListener("click", async () => {
      const updated = ta.value.trim();
      if (!updated) return;
      const chat = getActiveChat();
      if (!chat) return;
      // Bu mesaj ve sonrasını temizle, backend geçmişini eşitle, yeniden gönder
      chat.messages = chat.messages.slice(0, msgIndex);
      saveChats();
      await syncChatToBackend(chat);
      renderActiveChatMessages();
      await sendMessage(updated);
    });

    actRow.appendChild(cancelBtn);
    actRow.appendChild(saveBtn);
    wrap.appendChild(ta);
    wrap.appendChild(actRow);
    row.appendChild(wrap);
    ta.focus();
  }

  function createAssistantMessageSlot(withTyping) {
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

    let typingEl = null;
    if (withTyping) {
      typingEl = document.createElement("div");
      typingEl.className = "typing-dots";
      typingEl.innerHTML = "<span></span><span></span><span></span>";
    }

    const mdEl = document.createElement("div");
    mdEl.className = "md-content";

    const mediaEl = document.createElement("div");
    const sourcesEl = document.createElement("div");
    const footerEl = document.createElement("div");
    footerEl.className = "msg-footer";
    footerEl.hidden = true;

    body.appendChild(thinkBox);
    if (typingEl) body.appendChild(typingEl);
    body.appendChild(mdEl);
    body.appendChild(mediaEl);
    body.appendChild(sourcesEl);
    body.appendChild(footerEl);

    row.appendChild(avatar);
    row.appendChild(body);
    el.messagesList.appendChild(row);

    return { row, thinkBox, thinkSummary, thinkContent, typingEl, mdEl, mediaEl, sourcesEl, footerEl };
  }

  function renderSourcesInto(sourcesEl, sources) {
    sourcesEl.innerHTML = "";
    if (!Array.isArray(sources) || !sources.length) return;

    const webLinks = sources.filter((s) => s.url && /^https?:\/\//i.test(String(s.url)));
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
      sourcesEl.appendChild(linkBar);
    }

    const det = document.createElement("details");
    det.className = "sources-box";
    const sum = document.createElement("summary");
    sum.textContent = `📚 ${sources.length} Kaynak Kullanıldı ▾`;
    const list = document.createElement("div");
    list.className = "sources-list";
    sources.forEach((s, i) => {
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
    sourcesEl.appendChild(det);
  }

  function renderAssistantFooter(footerEl, opts) {
    footerEl.innerHTML = "";

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "msg-action-btn";
    copyBtn.textContent = "Kopyala";
    copyBtn.addEventListener("click", () => copyToClipboard(opts.answerText || "", copyBtn, "Kopyala"));
    footerEl.appendChild(copyBtn);

    const regenBtn = document.createElement("button");
    regenBtn.type = "button";
    regenBtn.className = "msg-action-btn";
    regenBtn.textContent = "↻ Yeniden Üret";
    regenBtn.addEventListener("click", () => regenerateFromIndex(opts.msgIndex));
    footerEl.appendChild(regenBtn);

    const speakBtn = document.createElement("button");
    speakBtn.type = "button";
    speakBtn.className = "msg-action-btn";
    speakBtn.textContent = "🔊 Sesli Oku";
    speakBtn.addEventListener("click", () => toggleSpeakText(opts.answerText || "", speakBtn));
    footerEl.appendChild(speakBtn);

    if (opts.totalSec) {
      const durBadge = document.createElement("span");
      durBadge.className = "meta-badge";
      durBadge.textContent = `⚡ ${opts.totalSec} sn`;
      footerEl.appendChild(durBadge);
    }

    if (opts.fallbackReason) {
      const fbBadge = document.createElement("span");
      fbBadge.className = "meta-badge ground-mid";
      fbBadge.title = opts.fallbackReason;
      fbBadge.textContent = `🔄 ${opts.fallbackReason}`;
      footerEl.appendChild(fbBadge);
    } else if (opts.activeEngine) {
      const engBadge = document.createElement("span");
      engBadge.className = "meta-badge";
      engBadge.textContent = `⚙️ ${opts.activeEngine}`;
      footerEl.appendChild(engBadge);
    }

    if (opts.groundCheck) {
      const gc = opts.groundCheck;
      const pct = Math.round(Number(gc.support_ratio_pct) || 0);
      const gcBadge = document.createElement("span");
      gcBadge.className = "meta-badge " + (pct >= 70 ? "ground-ok" : "ground-mid");
      gcBadge.title = gc.disclaimer || "BİLGE-Ground Check kaynak örtüşme ölçümü";
      gcBadge.textContent = `🛡️ Ground Check %${pct} · ${gc.status_label}`;
      footerEl.appendChild(gcBadge);
    }

    footerEl.hidden = false;
  }

  async function regenerateFromIndex(assistantIndex) {
    if (state.streaming) {
      showToast("Önce mevcut üretimi durdurun.");
      return;
    }
    const chat = getActiveChat();
    if (!chat || !chat.messages.length) return;
    // Asistan mesajından hemen önceki kullanıcı mesajını bul
    let userIdx = assistantIndex - 1;
    while (userIdx >= 0 && chat.messages[userIdx].role !== "user") {
      userIdx--;
    }
    if (userIdx < 0) return;
    const promptToResend = chat.messages[userIdx].text || "";
    if (!promptToResend) return;

    chat.messages = chat.messages.slice(0, userIdx);
    saveChats();
    await syncChatToBackend(chat);
    renderActiveChatMessages();
    await sendMessage(promptToResend);
  }

  function renderActiveChatMessages() {
    el.messagesList.innerHTML = "";
    const chat = getActiveChat();
    if (!chat || !chat.messages.length) {
      el.welcomeView.hidden = false;
      return;
    }
    el.welcomeView.hidden = true;

    chat.messages.forEach((m, idx) => {
      if (m.role === "user") {
        appendUserMessage(m.text, m.attachments || [], idx);
      } else {
        const slot = createAssistantMessageSlot(false);
        if (m.thinking) {
          slot.thinkBox.hidden = false;
          slot.thinkBox.open = false;
          slot.thinkContent.textContent = m.thinking;
          const sec = Number(m.thinkingDurationSec || 0.1).toFixed(1);
          slot.thinkSummary.textContent = `🧠 ${sec} sn düşünüldü`;
        }
        renderMarkdownInto(slot.mdEl, m.answer || m.text || "");
        if (m.imageUrl) {
          slot.mediaEl.innerHTML =
            `<div class="gen-image-wrap">` +
            `<img src="${escapeHtml(m.imageUrl)}" alt="Üretilen görsel" loading="lazy" />` +
            `<a class="gen-image-dl" href="${escapeHtml(m.imageUrl)}" download>Görseli indir</a>` +
            `</div>`;
        }
        renderSourcesInto(slot.sourcesEl, m.sources || []);
        renderAssistantFooter(slot.footerEl, {
          msgIndex: idx,
          answerText: m.answer || m.text || "",
          totalSec: m.totalSec,
          groundCheck: m.groundCheck,
          activeEngine: m.activeEngine,
          fallbackReason: m.fallbackReason,
        });
      }
    });
    smartScrollBottom(true);
  }

  function setStreamingUI(active) {
    state.streaming = active;
    el.sendBtn.classList.toggle("streaming", active);
    el.sendBtn.title = active ? "Üretimi durdur (Esc)" : "Gönder (Enter)";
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

  async function sendMessage(overrideText) {
    if (state.streaming) {
      await stopGeneration();
      return;
    }

    const msg = typeof overrideText === "string" ? overrideText.trim() : el.promptInput.value.trim();
    const imgAtt = state.attachments.find((a) => a.kind === "image");
    if (!msg && !imgAtt) return;

    const chat = await ensureActiveChat();
    const sid = chat.sessionId;
    const attSnapshot = state.attachments.slice();

    if (typeof overrideText !== "string") {
      el.promptInput.value = "";
      autoResizeInput();
    }

    if (imgAtt) {
      state.attachments = state.attachments.filter((a) => a.kind !== "image");
      renderAttachmentChips();
    }

    // Kullanıcı mesajını sohbet geçmişine kaydet
    const userMsgObj = {
      role: "user",
      text: msg || "Görseli incele",
      attachments: attSnapshot.map((a) => ({ kind: a.kind, name: a.name })),
    };
    const userIndex = chat.messages.length;
    chat.messages.push(userMsgObj);
    if (chat.messages.length === 1 || chat.title === "Yeni Sohbet") {
      chat.title = deriveChatTitle(userMsgObj.text);
    }
    chat.updatedAt = Date.now();
    saveChats();
    renderSidebarHistory();

    appendUserMessage(userMsgObj.text, attSnapshot, userIndex);
    const slot = createAssistantMessageSlot(true);
    state.userScrolledUp = false;
    smartScrollBottom(true);

    setStreamingUI(true);
    const tStart = performance.now();
    let liveThinkStart = null;
    let liveThinkTimer = null;
    let finalAnswerRaw = "";
    let finalThinking = "";
    let finalThinkSec = 0;
    let finalImageUrl = null;
    let finalSources = [];
    let finalGroundCheck = null;
    let finalTotalSec = null;

    state.abortController = new AbortController();

    // 60 FPS Akıcı Render: tokenları tamponla, requestAnimationFrame + 35ms throttle ile çiz;
    // pahalı highlight.js renklendirmesini yalnızca streaming tamamlandığında bir kez çalıştır.
    const STREAM_FRAME_MS = 35;
    let rafId = null;
    let flushTimer = null;
    let lastPaintAt = 0;
    let pendingAnswer = null;
    let lastRenderedAnswer = "";
    let pendingThinking = null;
    let lastRenderedThinking = "";
    let pendingThinkingOpen = false;
    let pendingThinkSec = 0;

    const cancelScheduledRender = () => {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      if (flushTimer !== null) {
        clearTimeout(flushTimer);
        flushTimer = null;
      }
    };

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
          custom_instructions: state.prefs.customInstructions || "",
          temperature: Number(state.prefs.temperature),
          response_length: state.prefs.responseLength || "balanced",
          tone: state.prefs.tone || "natural",
          memory_profile: state.prefs.memoryProfile || "auto",
        }),
      });

      if (!resp.ok || !resp.body) {
        const errData = await resp.json().catch(() => ({}));
        throw new Error(errData.detail || `Sunucu hatası (HTTP ${resp.status})`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let receivedDoneEvent = false;

      const paintBufferedFrame = (isFinal) => {
        rafId = null;
        flushTimer = null;
        lastPaintAt = performance.now();
        let didPaint = false;

        if (pendingThinking !== null) {
          if (pendingThinking !== lastRenderedThinking) {
            lastRenderedThinking = pendingThinking;
            slot.thinkBox.hidden = false;
            slot.thinkContent.textContent = pendingThinking;
            didPaint = true;
          }
          if (pendingThinkingOpen && !isFinal) {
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
            const sec = pendingThinkSec > 0
              ? Number(pendingThinkSec).toFixed(1)
              : liveThinkStart
                ? ((performance.now() - liveThinkStart) / 1000).toFixed(1)
                : "0.1";
            finalThinkSec = Number(sec);
            slot.thinkSummary.textContent = `🧠 ${sec} sn düşünüldü`;
          }
        }

        if (pendingAnswer !== null && (isFinal || pendingAnswer !== lastRenderedAnswer)) {
          lastRenderedAnswer = pendingAnswer;
          renderMarkdownInto(slot.mdEl, pendingAnswer, { highlight: isFinal });
          didPaint = true;
        } else if (isFinal) {
          highlightCodeBlocksIn(slot.mdEl);
        }

        if (didPaint || isFinal) {
          smartScrollBottom(false);
        }
      };

      const scheduleStreamingPaint = () => {
        if (rafId !== null || flushTimer !== null) return;
        const elapsed = performance.now() - lastPaintAt;
        if (elapsed >= STREAM_FRAME_MS) {
          rafId = requestAnimationFrame(() => paintBufferedFrame(false));
        } else {
          flushTimer = setTimeout(() => {
            flushTimer = null;
            rafId = requestAnimationFrame(() => paintBufferedFrame(false));
          }, STREAM_FRAME_MS - elapsed);
        }
      };

      const handleEvent = (evType, data) => {
        if (evType === "status" && data && data.status) {
          if (slot && slot.typingEl) {
            let stEl = slot.typingEl.querySelector(".typing-status");
            if (!stEl) {
              stEl = document.createElement("span");
              stEl.className = "typing-status";
              slot.typingEl.appendChild(stEl);
            }
            stEl.textContent = " " + String(data.status);
          }
          if (data.active_engine && data.vram_total_gb !== undefined) {
            el.statusDot.classList.remove("online", "error");
            el.statusDot.classList.add("busy");
            const vramTxt = Number(data.vram_total_gb) > 0
              ? `${Number(data.vram_used_gb || 0).toFixed(1)}/${Number(data.vram_total_gb).toFixed(1)} GB VRAM`
              : "CPU";
            el.statusText.textContent = `${data.status} · ${vramTxt}`;
          }
          return;
        }

        // İlk token, düşünme, görsel veya hata geldiği an yükleniyor noktalarını DOM'dan tamamen sil
        removeTypingIndicator(slot);

        if (evType === "error") {
          receivedDoneEvent = true;
          cancelScheduledRender();
          finalAnswerRaw = `**Hata:** ${data.detail || "Bilinmeyen hata"}`;
          renderMarkdownInto(slot.mdEl, finalAnswerRaw, { highlight: true });
          smartScrollBottom(false);
          return;
        }

        if (data.thinking_delta) {
          finalThinking += String(data.thinking_delta);
          pendingThinking = finalThinking;
          pendingThinkingOpen = Boolean(data.thinking_open);
          pendingThinkSec = Number(data.thinking_duration_sec || 0);
        } else if (data.thinking) {
          finalThinking = String(data.thinking);
          pendingThinking = finalThinking;
          pendingThinkingOpen = Boolean(data.thinking_open);
          pendingThinkSec = Number(data.thinking_duration_sec || 0);
        } else if (data.thinking_open !== undefined && pendingThinking !== null) {
          pendingThinkingOpen = Boolean(data.thinking_open);
          if (data.thinking_duration_sec !== undefined) {
            pendingThinkSec = Number(data.thinking_duration_sec || 0);
          }
        }

        if (data.answer_delta) {
          finalAnswerRaw += String(data.answer_delta);
          pendingAnswer = finalAnswerRaw;
        } else {
          const answerText = data.answer !== undefined ? data.answer : data.text || "";
          if (answerText) {
            finalAnswerRaw = answerText;
            pendingAnswer = answerText;
          }
        }

        if (data.image_url) {
          finalImageUrl = data.image_url;
          slot.mediaEl.innerHTML =
            `<div class="gen-image-wrap">` +
            `<img src="${escapeHtml(data.image_url)}" alt="Üretilen görsel" loading="lazy" />` +
            `<a class="gen-image-dl" href="${escapeHtml(data.image_url)}" download>Görseli indir</a>` +
            `</div>`;
        }

        if (data.done) {
          receivedDoneEvent = true;
          cancelScheduledRender();
          if (liveThinkTimer) {
            clearInterval(liveThinkTimer);
            liveThinkTimer = null;
          }
          // Nihai kareyi tek seferde tam highlight.js renklendirmesiyle çiz
          paintBufferedFrame(true);

          finalSources = Array.isArray(data.sources) ? data.sources : [];
          finalGroundCheck = data.ground_check || null;
          finalTotalSec = data.metrics && data.metrics.total_turn_ms
            ? (Number(data.metrics.total_turn_ms) / 1000).toFixed(2)
            : ((performance.now() - tStart) / 1000).toFixed(2);

          renderSourcesInto(slot.sourcesEl, finalSources);

          const activeEngine = data.metrics && data.metrics.active_engine ? String(data.metrics.active_engine) : "";
          const fallbackReason = data.metrics && data.metrics.fallback_reason ? String(data.metrics.fallback_reason) : "";
          if (fallbackReason && fallbackReason !== state.lastFallbackNotice) {
            state.lastFallbackNotice = fallbackReason;
            showToast(fallbackReason);
          }

          const assistantIdx = chat.messages.length;
          chat.messages.push({
            role: "assistant",
            text: finalAnswerRaw,
            answer: finalAnswerRaw,
            thinking: finalThinking,
            thinkingDurationSec: finalThinkSec,
            imageUrl: finalImageUrl,
            sources: finalSources,
            groundCheck: finalGroundCheck,
            totalSec: finalTotalSec,
            activeEngine,
            fallbackReason,
          });
          chat.updatedAt = Date.now();
          saveChats();
          renderSidebarHistory();

          renderAssistantFooter(slot.footerEl, {
            msgIndex: assistantIdx,
            answerText: finalAnswerRaw,
            totalSec: finalTotalSec,
            groundCheck: finalGroundCheck,
            activeEngine,
            fallbackReason,
          });

          smartScrollBottom(false);

          if (data.active_reminders !== undefined) {
            syncReminderPolling(Number(data.active_reminders), true);
          }

          if (!data.cancelled) {
            playChime();
            sendDesktopNotification(finalAnswerRaw);
          }
          return;
        }

        // Streaming sırasında her tokenda DOM dövmek yerine rAF + 35ms tamponlu çizim
        scheduleStreamingPaint();
      };

      const dispatchFrame = (frame) => {
        let evType = "chunk";
        const dataLines = [];
        for (const line of frame.split(/\r?\n/)) {
          if (line.startsWith("event:")) evType = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
        }
        if (!dataLines.length) return;
        try {
          handleEvent(evType, JSON.parse(dataLines.join("\n")));
        } catch (_) {}
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split(/\r?\n\r?\n/);
        buffer = parts.pop() || "";

        for (const frame of parts) {
          dispatchFrame(frame);
        }
      }
      buffer += decoder.decode();
      if (buffer.trim()) {
        for (const frame of buffer.split(/\r?\n\r?\n/)) {
          dispatchFrame(frame);
        }
      }
      cancelScheduledRender();
      if (!receivedDoneEvent) {
        removeTypingIndicator(slot);
        if (!finalAnswerRaw) {
          finalAnswerRaw = "*Bağlantı yanıt tamamlanmadan kesildi. Lütfen Yeniden Üret ile tekrar deneyin.*";
        }
        pendingAnswer = finalAnswerRaw;
        paintBufferedFrame(true);
        const fallbackSec = ((performance.now() - tStart) / 1000).toFixed(2);
        const assistantIdx = chat.messages.length;
        chat.messages.push({
          role: "assistant",
          text: finalAnswerRaw,
          answer: finalAnswerRaw,
          thinking: finalThinking,
          thinkingDurationSec: finalThinkSec,
          totalSec: fallbackSec,
        });
        saveChats();
        renderAssistantFooter(slot.footerEl, {
          msgIndex: assistantIdx,
          answerText: finalAnswerRaw,
          totalSec: fallbackSec,
          groundCheck: null,
        });
        showToast("Akış bağlantısı erken kesildi.");
      } else if (pendingAnswer !== null && pendingAnswer !== lastRenderedAnswer) {
        paintBufferedFrame(true);
      }
    } catch (err) {
      cancelScheduledRender();
      removeTypingIndicator(slot);
      if (err && err.name === "AbortError") {
        if (!finalAnswerRaw) {
          finalAnswerRaw = "*Üretim kullanıcı tarafından durduruldu.*";
        }
        renderMarkdownInto(slot.mdEl, finalAnswerRaw, { highlight: true });
        const assistantIdx = chat.messages.length;
        chat.messages.push({
          role: "assistant",
          text: finalAnswerRaw,
          answer: finalAnswerRaw,
          thinking: finalThinking,
          thinkingDurationSec: finalThinkSec,
          totalSec: ((performance.now() - tStart) / 1000).toFixed(2),
        });
        saveChats();
        renderAssistantFooter(slot.footerEl, {
          msgIndex: assistantIdx,
          answerText: finalAnswerRaw,
          totalSec: ((performance.now() - tStart) / 1000).toFixed(2),
          groundCheck: null,
        });
        showToast("Üretim durduruldu.");
      } else {
        renderMarkdownInto(slot.mdEl, `**Bağlantı Hatası:** ${escapeHtml(err.message || String(err))}`, { highlight: true });
      }
    } finally {
      cancelScheduledRender();
      removeTypingIndicator(slot);
      if (liveThinkTimer) clearInterval(liveThinkTimer);
      setStreamingUI(false);
      state.abortController = null;
      refreshHealth();
    }
  }

  /* ------------------------------------------------------------------------
     Sohbeti Dışa Aktarma (.md / .json)
     ------------------------------------------------------------------------ */
  function triggerFileDownload(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function exportActiveChat(format) {
    const chat = getActiveChat();
    if (!chat || !chat.messages.length) {
      showToast("Dışa aktarılacak mesaj bulunamadı.");
      return;
    }
    const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
    if (format === "json") {
      triggerFileDownload(
        `bilgem-sohbet-${stamp}.json`,
        JSON.stringify(chat, null, 2),
        "application/json;charset=utf-8"
      );
      showToast("Sohbet JSON olarak indirildi.");
      return;
    }
    const lines = [`# ${chat.title || "BİLGEM AI Sohbeti"}`, ""];
    chat.messages.forEach((m) => {
      const who = m.role === "user" ? "## Kullanıcı" : "## BİLGEM AI";
      lines.push(who, "", m.role === "assistant" ? (m.answer || m.text || "") : (m.text || ""), "");
    });
    triggerFileDownload(
      `bilgem-sohbet-${stamp}.md`,
      lines.join("\n"),
      "text/markdown;charset=utf-8"
    );
    showToast("Sohbet Markdown (.md) olarak indirildi.");
  }

  /* ------------------------------------------------------------------------
     Kenar Çubuğu, Ayarlar Modalı & Kısayollar
     ------------------------------------------------------------------------ */
  function autoResizeInput() {
    el.promptInput.style.height = "auto";
    el.promptInput.style.height = Math.min(el.promptInput.scrollHeight, 180) + "px";
  }

  function isMobileViewport() {
    return window.matchMedia("(max-width: 900px)").matches;
  }

  function toggleSidebar() {
    if (isMobileViewport()) {
      const open = el.appLayout.classList.toggle("sidebar-mobile-open");
      el.sidebarBackdrop.hidden = !open;
    } else {
      el.appLayout.classList.toggle("sidebar-collapsed");
    }
  }

  function closeMobileSidebar() {
    el.appLayout.classList.remove("sidebar-mobile-open");
    el.sidebarBackdrop.hidden = true;
  }

  function openSettings() {
    el.settingsBackdrop.hidden = false;
    el.settingsDrawer.hidden = false;
    updateChatCountBadge();
    refreshHealth();
  }

  function closeSettings() {
    el.settingsBackdrop.hidden = true;
    el.settingsDrawer.hidden = true;
  }

  function switchSettingsTab(tabName) {
    el.settingsTabs.querySelectorAll(".settings-tab").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    el.settingsDrawer.querySelectorAll(".settings-panel").forEach((panel) => {
      panel.hidden = panel.dataset.panel !== tabName;
    });
  }

  function bindEvents() {
    el.promptInput.addEventListener("input", autoResizeInput);
    el.promptInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });
    el.sendBtn.addEventListener("click", () => sendMessage());
    el.voiceInputBtn.addEventListener("click", toggleVoiceInput);

    // Kenar Çubuğu
    el.sidebarToggleBtn.addEventListener("click", toggleSidebar);
    el.sidebarCloseBtn.addEventListener("click", closeMobileSidebar);
    el.sidebarBackdrop.addEventListener("click", closeMobileSidebar);
    el.sidebarNewChatBtn.addEventListener("click", () => createNewChat(false));
    el.sidebarSettingsBtn.addEventListener("click", () => {
      closeMobileSidebar();
      openSettings();
    });
    el.newChatBtn.addEventListener("click", () => createNewChat(false));

    // Akıllı otomatik kaydırma izleyici (passive: 60 FPS akıcılık)
    el.chatViewport.addEventListener(
      "scroll",
      () => {
        state.userScrolledUp = !isNearBottom();
        el.scrollBottomBtn.hidden = !state.userScrolledUp;
      },
      { passive: true }
    );
    el.scrollBottomBtn.addEventListener("click", () => {
      state.userScrolledUp = false;
      smartScrollBottom(true, true);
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

    // Klavye kısayolları: Esc (Durdur/Kapat), Ctrl+K (Yeni Sohbet)
    window.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        createNewChat(false);
        return;
      }
      if (e.key === "Escape") {
        if (!el.settingsDrawer.hidden) closeSettings();
        else if (state.streaming) stopGeneration();
      }
    });

    // ⚙️ Ayarlar Paneli & Sekmeler
    el.settingsOpenBtn.addEventListener("click", openSettings);
    el.settingsCloseBtn.addEventListener("click", closeSettings);
    el.settingsBackdrop.addEventListener("click", closeSettings);
    el.settingsTabs.addEventListener("click", (e) => {
      const tabBtn = e.target.closest(".settings-tab");
      if (!tabBtn) return;
      switchSettingsTab(tabBtn.dataset.tab);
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

    if (el.memoryProfileGroup) {
      el.memoryProfileGroup.addEventListener("click", (e) => {
        const card = e.target.closest(".profile-card");
        if (!card) return;
        selectMemoryProfile(card.dataset.profileChoice);
      });
    }

    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) {
        refreshHealth();
      } else if (state.healthTimer) {
        clearTimeout(state.healthTimer);
        state.healthTimer = null;
      }
    });

    el.prefCustomInstructions.addEventListener("input", () => {
      state.prefs.customInstructions = el.prefCustomInstructions.value;
      savePrefs();
    });

    el.prefTemperature.addEventListener("input", () => {
      const v = Number(el.prefTemperature.value);
      state.prefs.temperature = v;
      savePrefs();
      applyPrefsToUI();
    });

    el.tempPresets.addEventListener("click", (e) => {
      const btn = e.target.closest(".mini-btn");
      if (!btn) return;
      state.prefs.temperature = Number(btn.dataset.temp);
      savePrefs();
      applyPrefsToUI();
    });

    el.lengthGroup.addEventListener("click", (e) => {
      const btn = e.target.closest(".seg-btn");
      if (!btn) return;
      state.prefs.responseLength = btn.dataset.lengthChoice;
      savePrefs();
      applyPrefsToUI();
    });

    el.toneGroup.addEventListener("click", (e) => {
      const btn = e.target.closest(".seg-btn");
      if (!btn) return;
      state.prefs.tone = btn.dataset.toneChoice;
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

    el.exportMdBtn.addEventListener("click", () => exportActiveChat("md"));
    el.exportJsonBtn.addEventListener("click", () => exportActiveChat("json"));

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

    el.deleteAllChatsBtn.addEventListener("click", async () => {
      if (!window.confirm("Tüm sohbet geçmişi silinsin mi?")) return;
      if (state.streaming) await stopGeneration();
      stopSpeaking();
      const oldSessions = state.chats.map((c) => c.sessionId).filter(Boolean);
      oldSessions.forEach((sid) => {
        fetch(`/api/session/${encodeURIComponent(sid)}`, { method: "DELETE" }).catch(() => {});
      });
      state.chats = [];
      state.activeChatId = null;
      state.sessionId = null;
      saveChats();
      await createNewChat(true);
      closeSettings();
      showToast("Tüm sohbet geçmişi temizlendi.");
    });
  }

  async function initApp() {
    applyPrefsToUI();
    bindEvents();
    const savedActive = localStorage.getItem(ACTIVE_CHAT_KEY);
    if (state.chats.length > 0) {
      const target = state.chats.find((c) => c.id === savedActive) || state.chats[0];
      state.activeChatId = target.id;
      state.sessionId = target.sessionId;
      renderSidebarHistory();
      renderActiveChatMessages();
      syncChatToBackend(target);
    } else {
      await createNewChat(true);
    }
    refreshHealth();
  }

  initApp();
})();
