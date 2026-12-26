/**
 * BİLGEM AI v4.0 Pro (%100 BİLGE) — Profesyonel Çoklu Sohbet & Streaming İstemcisi
 *
 * Özellikler:
 * 1. Çoklu Sohbet Geçmişi (Multi-Chat · LocalStorage) — yeni sohbet, geçiş, silme
 * 2. Hoş Geldin Ekranı & 4 Hızlı Başlangıç Kartı
 * 3. Tek Tıkla 4 Asistan Modu (Genel, Analist, Kodlama, Özetleyici)
 * 4. Mesaj Aksiyon Çubuğu (Kopyala + "Kopyalandı ✓", Yeniden Üret, Sohbeti İndir .md)
 * 5. Akıllı Kaynak Kartları (Varsayılan kapalı açılır-kapanır Accordion)
 * 6. Klavye Kısayolları (Enter, Shift+Enter, Esc) & Akıllı Scroll Kilidi
 * 7. '+' Belge Ekleme (yalnızca PDF, DOCX, TXT, MD, CSV) & Highlight.js + Canlı Önizle
 */

const STORAGE_CHATS_KEY = "bilgem_ai_v4_chats";
const STORAGE_ACTIVE_KEY = "bilgem_ai_v4_active_chat";
const STORAGE_APPEARANCE_KEY = "bilgem_ai_v4_appearance";

const THEME_DEFAULT_ACCENTS = {
  "copper-graphite": "#D98245",
  "forest-sage": "#6FAF84",
  "night-indigo": "#7C8CFF",
  "bordeaux-anthracite": "#C96A7A",
  "paper-light": "#C46D34",
};

const DEFAULT_APPEARANCE = {
  theme: "copper-graphite",
  customAccent: null,
  fontSize: "md",
  density: "relaxed",
  grid: true,
};

const MODE_META = {
  genel: {
    label: "Genel",
    icon: "💬",
    placeholder: "BİLGEM AI'ya bir şey sorun veya + ile PDF / DOCX / TXT belge ekleyin...",
  },
  analist: {
    label: "Analist",
    icon: "📄",
    placeholder: "Belge / PDF sorunuzu yazın veya + ile dosya ekleyip kaynaklı analiz alın...",
  },
  kodlama: {
    label: "Kodlama",
    icon: "💻",
    placeholder: "Yazmak veya güncellemek istediğiniz kodu tarif edin (Python, HTML/CSS/JS, C#)...",
  },
  ozetleyici: {
    label: "Özetleyici",
    icon: "⚡",
    placeholder: "Kısa ve madde madde özetlenmesini istediğiniz konuyu veya metni yazın...",
  },
};

const state = {
  chats: [],
  activeChatId: null,
  activeMode: "genel",
  isStreaming: false,
  abortController: null,
  pendingDoc: null, // { filename, source_name, chunks_added, read_ms, index_ms, total_ms, pdf_engine }
  autoScroll: true,
};

const el = {
  sidebar: document.getElementById("sidebar"),
  mobileMenuBtn: document.getElementById("mobileMenuBtn"),
  newChatBtn: document.getElementById("newChatBtn"),
  chatCountBadge: document.getElementById("chatCountBadge"),
  chatHistoryList: document.getElementById("chatHistoryList"),
  healthDot: document.getElementById("healthDot"),
  healthText: document.getElementById("healthText"),
  brandEngineSub: document.getElementById("brandEngineSub"),
  engineChip: document.getElementById("engineChip"),
  welcomeEngineBadge: document.getElementById("welcomeEngineBadge"),
  llmNoticeBanner: document.getElementById("llmNoticeBanner"),
  llmNoticeText: document.getElementById("llmNoticeText"),
  memoryBtn: document.getElementById("memoryBtn"),
  memoryDot: document.getElementById("memoryDot"),
  memoryCountBadge: document.getElementById("memoryCountBadge"),
  memoryPopover: document.getElementById("memoryPopover"),
  memoryCloseBtn: document.getElementById("memoryCloseBtn"),
  memoryStatsText: document.getElementById("memoryStatsText"),
  memoryFactsList: document.getElementById("memoryFactsList"),
  resetMemoryBtn: document.getElementById("resetMemoryBtn"),
  latencyVal: document.getElementById("latencyVal"),
  stageHintText: document.getElementById("stageHintText"),
  vramHintText: document.getElementById("vramHintText"),
  chunkBadge: document.getElementById("chunkBadge"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("fileInput"),
  uploadFeedback: document.getElementById("uploadFeedback"),
  manualSource: document.getElementById("manualSource"),
  manualText: document.getElementById("manualText"),
  addTextBtn: document.getElementById("addTextBtn"),
  sourceList: document.getElementById("sourceList"),
  topKSlider: document.getElementById("topKSlider"),
  topKVal: document.getElementById("topKVal"),
  minScoreSlider: document.getElementById("minScoreSlider"),
  minScoreVal: document.getElementById("minScoreVal"),
  useWebToggle: document.getElementById("useWebToggle"),
  resetDocsBtn: document.getElementById("resetDocsBtn"),
  clearChatBtn: document.getElementById("clearChatBtn"),
  chatScroll: document.getElementById("chatScroll"),
  scrollBottomBtn: document.getElementById("scrollBottomBtn"),
  welcomeCard: document.getElementById("welcomeCard"),
  messagesList: document.getElementById("messagesList"),
  modeSelector: document.getElementById("modeSelector"),
  modePills: Array.from(document.querySelectorAll(".mode-pill")),
  chatForm: document.getElementById("chatForm"),
  attachBtn: document.getElementById("attachBtn"),
  chatAttachInput: document.getElementById("chatAttachInput"),
  attachmentStrip: document.getElementById("attachmentStrip"),
  messageInput: document.getElementById("messageInput"),
  sendBtn: document.getElementById("sendBtn"),
  stopBtn: document.getElementById("stopBtn"),
  stepPills: Array.from(document.querySelectorAll(".step-pill")),
  previewModal: document.getElementById("previewModal"),
  previewTitle: document.getElementById("previewTitle"),
  previewFrame: document.getElementById("previewFrame"),
  previewCloseBtn: document.getElementById("previewCloseBtn"),
  settingsBtn: document.getElementById("settingsBtn"),
  settingsBackdrop: document.getElementById("settingsBackdrop"),
  settingsDrawer: document.getElementById("settingsDrawer"),
  settingsCloseBtn: document.getElementById("settingsCloseBtn"),
  themeOptions: Array.from(document.querySelectorAll(".theme-option")),
  customAccentInput: document.getElementById("customAccentInput"),
  customAccentHex: document.getElementById("customAccentHex"),
  quickAccentDots: Array.from(document.querySelectorAll(".accent-dot")),
  resetThemeBtn: document.getElementById("resetThemeBtn"),
  fontSizeBtns: Array.from(document.querySelectorAll("#fontSizeControl .seg-btn")),
  densityBtns: Array.from(document.querySelectorAll("#densityControl .seg-btn")),
  bgGridToggle: document.getElementById("bgGridToggle"),
};

let appearance = { ...DEFAULT_APPEARANCE };

function applyCustomAccentVars(hex) {
  const root = document.documentElement;
  if (!hex || !/^#[0-9a-fA-F]{6}$/.test(hex)) {
    root.style.removeProperty("--accent");
    root.style.removeProperty("--accent-hover");
    root.style.removeProperty("--accent-soft");
    root.style.removeProperty("--ai-line");
    return;
  }
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  const isLight = appearance.theme === "paper-light";
  const shift = isLight ? -18 : 18;
  const hr = Math.max(0, Math.min(255, r + shift));
  const hg = Math.max(0, Math.min(255, g + shift));
  const hb = Math.max(0, Math.min(255, b + shift));
  root.style.setProperty("--accent", hex);
  root.style.setProperty("--accent-hover", `rgb(${hr}, ${hg}, ${hb})`);
  root.style.setProperty("--accent-soft", `rgba(${r}, ${g}, ${b}, ${isLight ? 0.13 : 0.16})`);
  root.style.setProperty("--ai-line", hex);
}

function applyAppearance(persist = true) {
  const root = document.documentElement;
  root.setAttribute("data-theme", appearance.theme);
  root.setAttribute("data-font-size", appearance.fontSize);
  root.setAttribute("data-density", appearance.density);
  root.setAttribute("data-grid", appearance.grid ? "on" : "off");
  applyCustomAccentVars(appearance.customAccent);

  const effectiveHex = (
    appearance.customAccent ||
    THEME_DEFAULT_ACCENTS[appearance.theme] ||
    "#D98245"
  ).toUpperCase();

  if (el.customAccentInput) el.customAccentInput.value = effectiveHex;
  if (el.customAccentHex) el.customAccentHex.textContent = effectiveHex;
  if (el.bgGridToggle) el.bgGridToggle.checked = Boolean(appearance.grid);

  el.themeOptions.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.themeId === appearance.theme);
  });
  el.quickAccentDots.forEach((dot) => {
    dot.classList.toggle("active", (dot.dataset.color || "").toUpperCase() === effectiveHex);
  });
  el.fontSizeBtns.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.size === appearance.fontSize);
  });
  el.densityBtns.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.density === appearance.density);
  });

  if (persist) {
    try {
      localStorage.setItem(STORAGE_APPEARANCE_KEY, JSON.stringify(appearance));
    } catch {
      // Depolama erişilemezse sessiz geç
    }
  }
}

function loadAppearanceFromStorage() {
  try {
    const raw = localStorage.getItem(STORAGE_APPEARANCE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      appearance = {
        theme: THEME_DEFAULT_ACCENTS[parsed.theme] ? parsed.theme : DEFAULT_APPEARANCE.theme,
        customAccent:
          typeof parsed.customAccent === "string" && /^#[0-9a-fA-F]{6}$/.test(parsed.customAccent)
            ? parsed.customAccent
            : null,
        fontSize: ["sm", "md", "lg"].includes(parsed.fontSize) ? parsed.fontSize : "md",
        density: ["relaxed", "compact"].includes(parsed.density) ? parsed.density : "relaxed",
        grid: typeof parsed.grid === "boolean" ? parsed.grid : true,
      };
    }
  } catch {
    appearance = { ...DEFAULT_APPEARANCE };
  }
  applyAppearance(false);
}

function openSettingsDrawer() {
  if (!el.settingsDrawer || !el.settingsBackdrop) return;
  el.settingsBackdrop.classList.remove("hidden");
  el.settingsDrawer.classList.remove("hidden");
}

function closeSettingsDrawer() {
  if (!el.settingsDrawer || !el.settingsBackdrop) return;
  el.settingsBackdrop.classList.add("hidden");
  el.settingsDrawer.classList.add("hidden");
}

// =========================== YARDIMCI FONKSİYONLAR ===========================

function generateId() {
  return `chat_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function highlightCode(rawCode, lang) {
  if (window.hljs) {
    try {
      if (lang && window.hljs.getLanguage(lang)) {
        return window.hljs.highlight(rawCode, { language: lang, ignoreIllegals: true }).value;
      }
      return window.hljs.highlightAuto(rawCode).value;
    } catch {
      // Dahili fallback'e geç
    }
  }

  let html = escapeHtml(rawCode);
  const placeholders = [];
  const stash = (cls, match) => {
    const id = `@@TOK_${placeholders.length}@@`;
    placeholders.push(`<span class="${cls}">${match}</span>`);
    return id;
  };
  html = html.replace(/(#[^\n]*|\/\/[^\n]*)/g, (m) => stash("tok-com", m));
  html = html.replace(/(&quot;[^&]*?&quot;|'[^']*?')/g, (m) => stash("tok-str", m));
  const kw = /\b(def|class|return|import|from|as|if|elif|else|for|while|try|except|with|async|await|yield|const|let|var|function|true|false|True|False|None|null|in|not|and|or|using|record|foreach)\b/g;
  html = html.replace(kw, '<span class="tok-kw">$1</span>');
  html = html.replace(/\b([a-zA-Z_][a-zA-Z0-9_]*)(?=\s*\()/g, '<span class="tok-fn">$1</span>');
  html = html.replace(/\b(\d+(?:\.\d+)?)\b/g, '<span class="tok-num">$1</span>');
  placeholders.forEach((snippet, i) => { html = html.replace(`@@TOK_${i}@@`, snippet); });
  return html;
}

const PREVIEWABLE_LANGS = new Set(["html", "htm", "css", "js", "javascript"]);

function renderMarkdown(markdownText) {
  const codeBlocks = [];
  const text = String(markdownText || "").replace(
    /```([\w#+-]*)\n([\s\S]*?)```/g,
    (_, lang, code) => {
      const idx = codeBlocks.length;
      const cleanLang = (lang || "kod").toLowerCase();
      codeBlocks.push({ lang: cleanLang, code: code.replace(/\n$/, "") });
      return `@@CODEBLOCK_${idx}@@`;
    }
  );

  const lines = escapeHtml(text).split("\n");
  const out = [];
  let inList = false;

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      if (inList) { out.push("</ul>"); inList = false; }
      continue;
    }
    if (/^@@CODEBLOCK_\d+@@$/.test(line)) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(line);
      continue;
    }

    const fmt = (s) =>
      s
        .replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>')
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/\*([^*]+)\*/g, "<em>$1</em>");

    if (line.startsWith("### ")) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<h3>${fmt(line.slice(4))}</h3>`);
    } else if (line.startsWith("## ")) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<h3>${fmt(line.slice(3))}</h3>`);
    } else if (line.startsWith("&gt; ")) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<blockquote>${fmt(line.slice(5))}</blockquote>`);
    } else if (line.startsWith("- ") || line.startsWith("• ")) {
      if (!inList) { out.push("<ul>"); inList = true; }
      out.push(`<li>${fmt(line.slice(2))}</li>`);
    } else {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<p>${fmt(line)}</p>`);
    }
  }
  if (inList) out.push("</ul>");

  let rendered = out.join("\n");
  codeBlocks.forEach((blk, idx) => {
    const encodedRaw = encodeURIComponent(blk.code);
    const previewBtn = PREVIEWABLE_LANGS.has(blk.lang)
      ? `<button type="button" class="preview-code-btn" data-lang="${escapeHtml(blk.lang)}" data-code="${encodedRaw}">Önizle</button>`
      : "";
    const blockHtml = `
      <div class="code-block">
        <div class="code-header">
          <span class="code-lang-badge">${escapeHtml(blk.lang)}</span>
          <div class="code-actions">
            ${previewBtn}
            <button type="button" class="copy-code-btn" data-code="${encodedRaw}">Kopyala</button>
          </div>
        </div>
        <pre><code class="hljs language-${escapeHtml(blk.lang)}">${highlightCode(blk.code, blk.lang)}</code></pre>
      </div>`;
    rendered = rendered.replace(`@@CODEBLOCK_${idx}@@`, blockHtml);
  });

  return rendered;
}

function injectPreviewKeyboardHelper(htmlSource) {
  const helper = `<script>(function(){window.addEventListener('keydown',function(e){if(['ArrowUp','ArrowDown','ArrowLeft','ArrowRight',' '].includes(e.key)){e.preventDefault();}},{passive:false});document.addEventListener('pointerdown',function(){try{window.focus();}catch(_){}});})();<\/script>`;
  if (/<\/body>/i.test(htmlSource)) {
    return htmlSource.replace(/<\/body>/i, helper + "</body>");
  }
  return htmlSource + helper;
}

function openCodePreview(lang, rawCode) {
  let srcdoc = rawCode;
  if (lang === "css") {
    srcdoc = `<!DOCTYPE html><html><head><style>${rawCode}</style></head><body style="padding:24px;font-family:system-ui;"><h2>CSS Önizleme</h2><div class="card box demo">Örnek öğe</div><button>Örnek Buton</button></body></html>`;
  } else if (lang === "js" || lang === "javascript") {
    srcdoc = `<!DOCTYPE html><html><body style="background:#111214;color:#ECE8E1;font-family:monospace;padding:16px;"><pre id="out">Konsol çıktısı:\n</pre><script>const log=(...a)=>{document.getElementById('out').textContent+=a.join(' ')+'\\n';};console.log=log;try{${rawCode}}catch(e){log('Hata:',e.message);}<\/script></body></html>`;
  } else {
    srcdoc = injectPreviewKeyboardHelper(rawCode);
  }
  el.previewTitle.textContent = `Canlı Kod Önizleme (${lang.toUpperCase()})`;
  el.previewFrame.onload = () => {
    try {
      el.previewFrame.focus();
      el.previewFrame.contentWindow?.focus();
    } catch {
      // Sandbox kısıtı varsa sessiz geç
    }
  };
  el.previewFrame.srcdoc = srcdoc;
  el.previewModal.classList.remove("hidden");
  setTimeout(() => {
    try {
      el.previewFrame.focus();
    } catch {
      // Sessiz geç
    }
  }, 60);
}

async function copyTextReliable(text) {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Yedek kopyalama yoluna düş
    }
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  } catch {
    return false;
  }
}

function closeCodePreview() {
  el.previewModal.classList.add("hidden");
  el.previewFrame.srcdoc = "";
}

function setPipelineStage(activeStage) {
  const order = ["embedding", "retrieval", "generation"];
  const activeIdx = order.indexOf(activeStage);

  el.stepPills.forEach((pill) => {
    const stage = pill.dataset.stage;
    const idx = order.indexOf(stage);
    pill.classList.remove("active", "done");

    if (activeStage === "done") {
      pill.classList.add("done");
    } else if (activeIdx >= 0) {
      if (idx < activeIdx) pill.classList.add("done");
      else if (idx === activeIdx) pill.classList.add("active");
    }
  });
}

// =========================== AKILLI SCROLL KİLİDİ ===========================

function isNearBottom(threshold = 64) {
  if (!el.chatScroll) return true;
  const { scrollHeight, scrollTop, clientHeight } = el.chatScroll;
  return scrollHeight - scrollTop - clientHeight <= threshold;
}

function updateScrollButton() {
  if (!el.scrollBottomBtn) return;
  const shouldShow = !state.autoScroll && el.messagesList.children.length > 0;
  el.scrollBottomBtn.classList.toggle("hidden", !shouldShow);
}

function scrollToBottom(instant = false, force = false) {
  if (!el.chatScroll) return;
  if (!force && !state.autoScroll) return;
  if (force) {
    state.autoScroll = true;
    updateScrollButton();
  }

  const applyScroll = () => {
    if (!force && !state.autoScroll) return;
    if (instant) {
      const prev = el.chatScroll.style.scrollBehavior;
      el.chatScroll.style.scrollBehavior = "auto";
      el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
      el.chatScroll.style.scrollBehavior = prev;
    } else {
      el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
    }
  };
  applyScroll();
  requestAnimationFrame(applyScroll);
}

// =========================== ÇOKLU SOHBET YÖNETİMİ (LocalStorage) ===========================

function getActiveChat() {
  return state.chats.find((c) => c.id === state.activeChatId) || null;
}

function saveChatsToStorage() {
  try {
    localStorage.setItem(STORAGE_CHATS_KEY, JSON.stringify(state.chats));
    if (state.activeChatId) {
      localStorage.setItem(STORAGE_ACTIVE_KEY, state.activeChatId);
    }
  } catch {
    // Depolama kotası aşılırsa sessizce geç
  }
}

function createChatSession(initialMode = state.activeMode) {
  const chat = {
    id: generateId(),
    title: "Yeni Sohbet",
    mode: initialMode || "genel",
    updatedAt: Date.now(),
    messages: [], // { role, content, doc?, meta?, sources?, origin?, mode? }
  };
  state.chats.unshift(chat);
  state.activeChatId = chat.id;
  saveChatsToStorage();
  return chat;
}

function loadChatsFromStorage() {
  try {
    const raw = localStorage.getItem(STORAGE_CHATS_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    if (Array.isArray(parsed) && parsed.length > 0) {
      state.chats = parsed;
      const savedActive = localStorage.getItem(STORAGE_ACTIVE_KEY);
      state.activeChatId = state.chats.some((c) => c.id === savedActive)
        ? savedActive
        : state.chats[0].id;
    } else {
      createChatSession("genel");
    }
  } catch {
    state.chats = [];
    createChatSession("genel");
  }
}

function renderChatHistorySidebar() {
  el.chatHistoryList.innerHTML = "";
  el.chatCountBadge.textContent = `${state.chats.length} sohbet`;

  for (const chat of state.chats) {
    const item = document.createElement("div");
    item.className = `chat-item${chat.id === state.activeChatId ? " active" : ""}`;
    item.dataset.chatId = chat.id;
    const msgCount = chat.messages.length;
    const modeIcon = (MODE_META[chat.mode] || MODE_META.genel).icon;
    const subLabel = msgCount > 0 ? `${modeIcon} ${msgCount} mesaj` : `${modeIcon} Boş sohbet`;

    item.innerHTML = `
      <div class="chat-item-main">
        <span class="chat-item-title" title="${escapeHtml(chat.title)}">${escapeHtml(chat.title)}</span>
        <span class="chat-item-sub">${subLabel}</span>
      </div>
      <button type="button" class="chat-del-btn" title="Sohbeti sil" aria-label="Sohbeti sil">✕</button>
    `;

    item.addEventListener("click", (ev) => {
      if (ev.target.closest(".chat-del-btn")) return;
      if (state.isStreaming) return;
      switchChat(chat.id);
    });

    item.querySelector(".chat-del-btn").addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (state.isStreaming) return;
      deleteChat(chat.id);
    });

    el.chatHistoryList.appendChild(item);
  }
}

function switchChat(chatId) {
  const target = state.chats.find((c) => c.id === chatId);
  if (!target) return;
  state.activeChatId = target.id;
  setActiveMode(target.mode || "genel", false);
  saveChatsToStorage();
  renderChatHistorySidebar();
  renderActiveChatMessages();
  syncActiveChatMemory(target);
  el.sidebar.classList.remove("open");
}

function deleteChat(chatId) {
  deleteBackendMemory(chatId);
  state.chats = state.chats.filter((c) => c.id !== chatId);
  if (state.chats.length === 0) {
    createChatSession(state.activeMode);
  } else if (state.activeChatId === chatId) {
    state.activeChatId = state.chats[0].id;
  }
  saveChatsToStorage();
  renderChatHistorySidebar();
  renderActiveChatMessages();
  syncActiveChatMemory(getActiveChat());
}

function buildApiHistoryFromChat(chat, upToIndex = null) {
  if (!chat) return [];
  const slice = upToIndex === null ? chat.messages : chat.messages.slice(0, upToIndex);
  return slice
    .filter((m) => (m.role === "user" || m.role === "assistant") && m.content)
    .slice(-10)
    .map((m) => ({ role: m.role, content: m.content }));
}

function exportActiveChatMarkdown() {
  const chat = getActiveChat();
  if (!chat || chat.messages.length === 0) return;

  const nowStr = new Date().toLocaleString("tr-TR");
  const lines = [
    `# BİLGEM AI v4.0 Pro — Sohbet Kaydı`,
    "",
    `- **Başlık:** ${chat.title}`,
    `- **Asistan Modu:** ${(MODE_META[chat.mode] || MODE_META.genel).label}`,
    `- **Dışa Aktarım:** ${nowStr}`,
    "",
    "---",
    "",
  ];

  for (const m of chat.messages) {
    if (m.role === "user") {
      lines.push(`## 👤 Kullanıcı`, "");
      if (m.doc && m.doc.filename) {
        lines.push(`> 📎 Ekli Belge: \`${m.doc.filename}\``, "");
      }
      lines.push(m.content, "");
    } else {
      lines.push(`## 🤖 BİLGEM AI`, "");
      lines.push(m.content, "");
      if (m.sources && m.sources.length > 0) {
        lines.push(`**Kullanılan Kaynaklar (${m.sources.length}):**`);
        m.sources.forEach((s, idx) => {
          lines.push(`- [${idx + 1}] **${s.source}** (%${Math.round(s.score * 100)})`);
        });
        lines.push("");
      }
    }
    lines.push("---", "");
  }

  const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const safeSlug = (chat.title || "sohbet")
    .toLowerCase()
    .replace(/[^a-z0-9çğıöşü]+/gi, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 36) || "sohbet";
  const a = document.createElement("a");
  a.href = url;
  a.download = `bilgem-ai-${safeSlug}.md`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// =========================== ASİSTAN MODU SEÇİCİ ===========================

function setActiveMode(modeId, persistOnChat = true) {
  const valid = MODE_META[modeId] ? modeId : "genel";
  state.activeMode = valid;

  el.modePills.forEach((pill) => {
    const isAct = pill.dataset.mode === valid;
    pill.classList.toggle("active", isAct);
    pill.setAttribute("aria-checked", isAct ? "true" : "false");
  });

  el.messageInput.placeholder = MODE_META[valid].placeholder;

  if (persistOnChat) {
    const chat = getActiveChat();
    if (chat) {
      chat.mode = valid;
      saveChatsToStorage();
      renderChatHistorySidebar();
    }
  }
}

// =========================== '+' BELGE EKLENTİ YÖNETİMİ ===========================

function renderAttachmentChip() {
  const doc = state.pendingDoc;
  if (!doc) {
    el.attachmentStrip.innerHTML = "";
    el.attachmentStrip.classList.add("hidden");
    return;
  }

  el.attachmentStrip.classList.remove("hidden");
  const ext = (doc.filename.split(".").pop() || "DOC").toUpperCase();
  el.attachmentStrip.innerHTML = `
    <div class="attach-chip">
      <div class="attach-chip-icon">${escapeHtml(ext)}</div>
      <div class="attach-chip-info">
        <span class="attach-chip-name" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</span>
        <span class="attach-chip-sub">+${doc.chunks_added} parça · Okuma ${doc.read_ms}ms · İndeks ${doc.index_ms}ms (⚡ ${doc.total_ms}ms)</span>
      </div>
      <button type="button" class="attach-chip-remove" id="removeAttachBtn" title="Kaldır">✕</button>
    </div>`;

  const rmBtn = document.getElementById("removeAttachBtn");
  if (rmBtn) {
    rmBtn.addEventListener("click", () => {
      state.pendingDoc = null;
      renderAttachmentChip();
    });
  }
}

async function handleChatDocumentFile(file) {
  if (!file) return;
  const form = new FormData();
  form.append("file", file);

  el.attachBtn.disabled = true;
  el.stageHintText.textContent = `"${file.name}" okunuyor ve Bilge-1B ile vektörleştiriliyor...`;
  try {
    const res = await fetch("/api/attachments/prepare", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Belge işlenemedi.");

    state.pendingDoc = data;
    renderAttachmentChip();
    const timingMsg = `"${data.filename}" (+${data.chunks_added} parça) · Okuma: ${data.read_ms} ms · İndeks: ${data.index_ms} ms (Toplam: ${data.total_ms} ms)`;
    setUploadFeedback(timingMsg, false);
    el.stageHintText.textContent = `Belge hazır · ${timingMsg}`;
    await refreshDocuments();
    el.messageInput.focus();
  } catch (err) {
    setUploadFeedback(err.message, true);
    el.stageHintText.textContent = `Belge hatası: ${err.message}`;
  } finally {
    el.attachBtn.disabled = false;
  }
}

// =========================== API İŞLEMLERİ ===========================

const MEMORY_FACT_LABELS = {
  kullanici_adi: "Kullanıcı Adı / Hitap",
  kod_yorum_kisiti: "Kod Kısıtı",
  favori_renk: "Favori Renk",
  ozel_sayi: "Özel Sayı",
  proje_dili: "Proje Dili",
  kullanici_rolu: "Rol",
  uslup_kisiti: "Üslup Kısıtı",
};

function renderMemorySnapshot(snap) {
  const facts = (snap && snap.facts) || {};
  const entries = Object.entries(facts);
  if (el.memoryCountBadge) el.memoryCountBadge.textContent = String(entries.length);
  if (el.memoryDot) el.memoryDot.classList.toggle("has-facts", entries.length > 0 || (snap?.turn_count || 0) > 0);
  if (el.memoryStatsText) {
    el.memoryStatsText.textContent = `${snap?.turn_count || 0} tur · ${snap?.window_messages || 0} pencere · ${snap?.semantic_indexed_turns || 0} semantik`;
  }
  if (!el.memoryFactsList) return;
  if (entries.length === 0) {
    el.memoryFactsList.innerHTML = `<p class="memory-empty">Bu sohbette henüz kayıtlı kişisel bilgi veya kısıt yok.</p>`;
    return;
  }
  el.memoryFactsList.innerHTML = entries
    .map(
      ([k, v]) => `
      <div class="memory-fact-item">
        <span class="memory-fact-key">${escapeHtml(MEMORY_FACT_LABELS[k] || k)}</span>
        <span class="memory-fact-val">${escapeHtml(v)}</span>
      </div>`
    )
    .join("");
}

async function refreshActiveMemorySnapshot() {
  const chat = getActiveChat();
  if (!chat) {
    renderMemorySnapshot(null);
    return;
  }
  try {
    const res = await fetch(`/api/memory/${encodeURIComponent(chat.id)}`);
    if (res.ok) {
      renderMemorySnapshot(await res.json());
    }
  } catch {
    // Sessiz geç
  }
}

async function syncActiveChatMemory(chat) {
  if (!chat) {
    renderMemorySnapshot(null);
    return;
  }
  const hist = (chat.messages || [])
    .filter((m) => (m.role === "user" || m.role === "assistant") && m.content)
    .map((m) => ({ role: m.role, content: m.content }));
  try {
    if (hist.length > 0) {
      const res = await fetch(`/api/memory/${encodeURIComponent(chat.id)}/sync`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ history: hist, mode: chat.mode || state.activeMode }),
      });
      if (res.ok) {
        renderMemorySnapshot(await res.json());
        return;
      }
    }
    await refreshActiveMemorySnapshot();
  } catch {
    // Sessiz geç
  }
}

async function deleteBackendMemory(sessionId) {
  if (!sessionId) return;
  try {
    await fetch(`/api/memory/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
  } catch {
    // Sessiz geç
  }
}

function toggleMemoryPopover(forceState = null) {
  if (!el.memoryPopover || !el.memoryBtn) return;
  const isHidden = el.memoryPopover.classList.contains("hidden");
  const shouldOpen = forceState === null ? isHidden : Boolean(forceState);
  el.memoryPopover.classList.toggle("hidden", !shouldOpen);
  el.memoryBtn.classList.toggle("active", shouldOpen);
  el.memoryBtn.setAttribute("aria-expanded", shouldOpen ? "true" : "false");
  if (shouldOpen) {
    refreshActiveMemorySnapshot();
  }
}

async function refreshHealth() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error("API yanıt vermedi");
    const data = await res.json();
    const llmReady = Boolean(data.llm_ready && data.engine_mode === "cuda_8b");
    const shortLabel = llmReady ? "Colab T4 · Qwen3-8B" : "LLM Bağlı Değil";

    el.healthDot.className = llmReady ? "pulse-dot online" : "pulse-dot";
    el.healthText.textContent = llmReady ? "Çevrimiçi" : "LLM Bekleniyor";
    if (el.brandEngineSub) {
      el.brandEngineSub.textContent = shortLabel;
      el.brandEngineSub.title = data.vram_status || shortLabel;
    }
    if (el.engineChip) {
      el.engineChip.textContent = data.engine_label || shortLabel;
      el.engineChip.classList.toggle("no-llm", !llmReady);
    }
    if (el.welcomeEngineBadge) {
      el.welcomeEngineBadge.textContent = llmReady
        ? "BİLGEM AI v4.0 Pro · Colab T4 · Qwen3-8B"
        : "BİLGEM AI v4.0 Pro · LLM Bağlı Değil";
    }
    if (el.llmNoticeBanner) {
      el.llmNoticeBanner.classList.toggle("hidden", llmReady);
    }
    el.chunkBadge.textContent = `${data.total_chunks} parça`;
    el.vramHintText.textContent = `${data.vram_status || ""} · PDF: ${data.pdf_engine || "pymupdf"}`;
  } catch {
    el.healthDot.className = "pulse-dot offline";
    el.healthText.textContent = "Bağlantı Yok";
    if (el.brandEngineSub) el.brandEngineSub.textContent = "Sunucu Bağlantısı Yok";
    if (el.engineChip) el.engineChip.textContent = "Bağlantı Yok";
  }
}

async function refreshDocuments() {
  try {
    const res = await fetch("/api/documents");
    if (!res.ok) return;
    const data = await res.json();
    el.chunkBadge.textContent = `${data.total_chunks} parça`;
    el.sourceList.innerHTML = "";

    for (const src of data.sources) {
      const row = document.createElement("div");
      row.className = "source-row";
      row.innerHTML = `
        <div class="source-row-meta">
          <span class="source-row-name" title="${escapeHtml(src.source)}">${escapeHtml(src.source)}</span>
          <span class="source-row-count">${src.chunk_count} parça · ${src.char_count} krk</span>
        </div>
        <button type="button" class="source-del-btn" title="Kaynağı sil" data-src="${escapeHtml(src.source)}">✕</button>
      `;
      row.querySelector(".source-del-btn").addEventListener("click", () => deleteSource(src.source));
      el.sourceList.appendChild(row);
    }
  } catch {
    // Sessiz geç
  }
}

async function deleteSource(sourceName) {
  try {
    const res = await fetch(`/api/documents/${encodeURIComponent(sourceName)}`, { method: "DELETE" });
    if (res.ok) {
      setUploadFeedback(`"${sourceName}" havuzdan kaldırıldı.`, false);
      await refreshDocuments();
    }
  } catch {
    setUploadFeedback("Kaynak silinirken hata oluştu.", true);
  }
}

function setUploadFeedback(msg, isError) {
  el.uploadFeedback.textContent = msg;
  el.uploadFeedback.classList.toggle("error", Boolean(isError));
}

async function uploadSelectedFiles(fileList) {
  if (!fileList || fileList.length === 0) return;
  const form = new FormData();
  for (const file of fileList) form.append("files", file);

  setUploadFeedback("Belgeler PyMuPDF + Bilge-1B ile taranıyor...", false);
  try {
    const res = await fetch("/api/documents/upload", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      setUploadFeedback(data.detail || "Yükleme başarısız.", true);
      return;
    }
    let msg = `${data.processed.length} belge indekslendi (+${data.total_added_chunks} parça) · Okuma: ${data.read_ms} ms · İndeks: ${data.index_ms} ms (Toplam: ${data.total_ms} ms).`;
    if (data.errors && data.errors.length) msg += ` Uyarı: ${data.errors.join("; ")}`;
    setUploadFeedback(msg, false);
    await refreshDocuments();
  } catch {
    setUploadFeedback("Sunucuya belge yüklenemedi.", true);
  }
}

// =========================== MESAJ RENDER & AKSİYON ÇUBUĞU ===========================

function appendUserMessageDom(text, doc) {
  el.welcomeCard.classList.add("hidden");
  const row = document.createElement("div");
  row.className = "msg-row user";

  const attachHtml = doc
    ? `<div class="user-attach-preview"><span>📄 ${escapeHtml(doc.filename)} (+${doc.chunks_added} parça · ${doc.total_ms} ms)</span></div>`
    : "";

  const displayText = text || "Bu belgeyi özetle.";
  row.innerHTML = `<div class="msg-bubble">${attachHtml}${escapeHtml(displayText).replace(/\n/g, "<br>")}</div>`;
  el.messagesList.appendChild(row);
  return row;
}

function renderSourcesAccordion(sourcesEl, sources, origin) {
  if (!sources || sources.length === 0) {
    sourcesEl.innerHTML = "";
    sourcesEl.classList.add("hidden");
    return;
  }
  sourcesEl.classList.remove("hidden");
  const cardsHtml = sources
    .map(
      (s, i) => `
      <div class="source-card">
        <div class="source-card-top">
          <span class="source-card-name">[${i + 1}] ${escapeHtml(s.source)}</span>
          <span class="source-card-score">%${Math.round(s.score * 100)}</span>
        </div>
        <div class="source-card-snippet">${escapeHtml(s.text)}</div>
      </div>`
    )
    .join("");

  // Varsayılan KAPALI (open özniteliği yok) açılır-kapanır kaynak çekmecesi
  sourcesEl.innerHTML = `
    <details class="sources-accordion">
      <summary class="sources-summary">
        <span class="sources-summary-left">
          <span>📚 ${sources.length} Kaynak Kullanıldı</span>
          <span class="sources-caret">▾</span>
        </span>
        <span class="sources-origin-pill">${escapeHtml(origin || "BİLGE RAG")}</span>
      </summary>
      <div class="sources-grid">${cardsHtml}</div>
    </details>
  `;
}

function renderMessageActionsBar(actionsEl, rawMarkdown, msgIndex) {
  actionsEl.classList.remove("hidden");
  const encoded = encodeURIComponent(rawMarkdown || "");
  actionsEl.innerHTML = `
    <button type="button" class="msg-action-btn action-copy" data-text="${encoded}" title="Yanıtı panoya kopyala">
      <span>📋</span><span class="action-label">Kopyala</span>
    </button>
    <button type="button" class="msg-action-btn action-regen" data-msg-index="${msgIndex}" title="Bu yanıtı yeniden üret">
      <span>↻</span><span>Yeniden Üret</span>
    </button>
    <button type="button" class="msg-action-btn action-export" title="Tüm sohbeti Markdown (.md) olarak indir">
      <span>⬇</span><span>Sohbeti İndir (.md)</span>
    </button>
  `;
}

function createAssistantMessageShell() {
  const row = document.createElement("div");
  row.className = "msg-row assistant";
  row.innerHTML = `
    <div class="msg-avatar" aria-hidden="true">
      <svg width="17" height="17" viewBox="0 0 24 24" fill="none">
        <polygon points="12,2 21,7 21,17 12,22 3,17 3,7" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/>
        <path d="M9 7.5H13.2C14.7 7.5 15.8 8.3 15.8 9.6C15.8 10.6 15.1 11.4 14.1 11.7C15.3 12 16.2 12.9 16.2 14.2C16.2 15.7 15 16.5 13.3 16.5H9V7.5Z" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/>
        <line x1="9" y1="11.9" x2="14" y2="11.9" stroke="currentColor" stroke-width="1.5"/>
      </svg>
    </div>
    <div class="msg-bubble">
      <div class="msg-meta hidden"></div>
      <div class="md-body">
        <div class="typing-dots"><span></span><span></span><span></span></div>
      </div>
      <div class="sources-box hidden"></div>
      <div class="msg-actions hidden"></div>
    </div>
  `;
  el.messagesList.appendChild(row);
  return {
    row,
    metaEl: row.querySelector(".msg-meta"),
    bodyEl: row.querySelector(".md-body"),
    sourcesEl: row.querySelector(".sources-box"),
    actionsEl: row.querySelector(".msg-actions"),
  };
}

function renderMetaTags(metaEl, meta) {
  if (!meta) return;
  metaEl.classList.remove("hidden");
  const modeInfo = MODE_META[meta.mode || "genel"] || MODE_META.genel;
  const parts = [];
  if (meta.intent) {
    parts.push(`<span class="meta-tag">BİLGE Router → ${escapeHtml(meta.intent)} (${meta.intent_score ?? ""})</span>`);
  }
  parts.push(`<span class="meta-tag mode-tag">${modeInfo.icon} ${escapeHtml(modeInfo.label)}</span>`);
  if (meta.latency_ms !== undefined && meta.latency_ms !== null) {
    parts.push(`<span class="meta-tag time-tag">⚡ ${Math.round(meta.latency_ms)} ms</span>`);
  }
  metaEl.innerHTML = parts.join("");
}

function renderActiveChatMessages() {
  const chat = getActiveChat();
  el.messagesList.innerHTML = "";
  setPipelineStage("idle");
  el.latencyVal.textContent = "— ms";

  if (!chat || chat.messages.length === 0) {
    el.welcomeCard.classList.remove("hidden");
    state.autoScroll = true;
    updateScrollButton();
    return;
  }

  el.welcomeCard.classList.add("hidden");
  chat.messages.forEach((m, idx) => {
    if (m.role === "user") {
      appendUserMessageDom(m.content, m.doc || null);
    } else {
      const shell = createAssistantMessageShell();
      if (m.meta) renderMetaTags(shell.metaEl, m.meta);
      shell.bodyEl.innerHTML = renderMarkdown(m.content);
      if (m.sources && m.sources.length > 0) {
        renderSourcesAccordion(shell.sourcesEl, m.sources, m.origin);
      }
      renderMessageActionsBar(shell.actionsEl, m.content, idx);
    }
  });
  scrollToBottom(true, true);
}

// =========================== SOHBET & SSE STREAMING ===========================

async function streamAssistantReply({ chat, text, doc, historyPayload, mode }) {
  state.isStreaming = true;
  state.abortController = new AbortController();
  el.sendBtn.disabled = true;
  el.attachBtn.disabled = true;
  el.stopBtn.classList.remove("hidden");

  const assistant = createAssistantMessageShell();
  scrollToBottom(false, true);
  setPipelineStage("embedding");
  el.stageHintText.textContent = `BİLGE Akıllı Router analiz yapıyor (${MODE_META[mode].label} modu)...`;

  let fullText = "";
  let latestSources = [];
  let latestOrigin = "";
  const latestMeta = { mode };
  const startClient = performance.now();

  try {
    const bodyPayload = {
      message: text,
      history: historyPayload,
      session_id: chat.id,
      mode,
      top_k: Number(el.topKSlider.value),
      min_score: Number(el.minScoreSlider.value),
      use_web: Boolean(el.useWebToggle.checked),
      attached_doc_source: doc ? doc.source_name : null,
    };

    const response = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: state.abortController.signal,
      body: JSON.stringify(bodyPayload),
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({ detail: "Sunucu hatası" }));
      throw new Error(err.detail || `HTTP ${response.status}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      buffer = buffer.replace(/\r\n/g, "\n");

      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        const lines = frame.split("\n");
        let evName = "message";
        let evData = "";
        for (const ln of lines) {
          if (ln.startsWith("event:")) evName = ln.slice(6).trim();
          if (ln.startsWith("data:")) evData += ln.slice(5).trim();
        }
        if (!evData) continue;
        const payload = JSON.parse(evData);

        if (evName === "stage") {
          setPipelineStage(payload.stage);
          el.stageHintText.textContent = payload.label || "İşleniyor...";
        } else if (evName === "sources") {
          latestSources = payload.sources || [];
          latestOrigin = payload.origin || "";
          latestMeta.intent = payload.intent;
          latestMeta.intent_score = payload.intent_score;
          latestMeta.mode = payload.mode || mode;
          renderMetaTags(assistant.metaEl, latestMeta);
          renderSourcesAccordion(assistant.sourcesEl, latestSources, latestOrigin);
          scrollToBottom(true);
        } else if (evName === "token") {
          fullText += payload.token || "";
          assistant.bodyEl.innerHTML = `${renderMarkdown(fullText)}<span class="stream-cursor"></span>`;
          scrollToBottom(true);
        } else if (evName === "replace") {
          fullText = payload.content || fullText;
          assistant.bodyEl.innerHTML = renderMarkdown(fullText);
          scrollToBottom(true);
        } else if (evName === "done") {
          setPipelineStage("done");
          const ms = Math.round(payload.latency_ms ?? (performance.now() - startClient));
          latestMeta.latency_ms = ms;
          latestMeta.intent = payload.intent || latestMeta.intent;
          latestMeta.intent_score = payload.intent_score ?? latestMeta.intent_score;
          el.latencyVal.textContent = `${ms} ms`;
          const timings = payload.stage_timings || {};
          el.stageHintText.textContent = `Tamamlandı · Emb ${timings.embedding_ms ?? 0}ms · Ret ${timings.retrieval_ms ?? 0}ms · Gen ${timings.generation_ms ?? 0}ms`;
          assistant.bodyEl.innerHTML = renderMarkdown(fullText);
          renderMetaTags(assistant.metaEl, latestMeta);
          refreshActiveMemorySnapshot();
          scrollToBottom(false);
        } else if (evName === "error") {
          throw new Error(payload.detail || "Bilinmeyen hata");
        }
      }
    }

    if (!fullText.trim()) {
      fullText = "*Sunucudan metin akışı alınamadı. Lütfen yeniden deneyin veya sunucu loglarını kontrol edin.*";
    }
    assistant.bodyEl.innerHTML = renderMarkdown(fullText);
    const assistantIdx = chat.messages.length;
    chat.messages.push({
      role: "assistant",
      content: fullText,
      meta: latestMeta,
      sources: latestSources,
      origin: latestOrigin,
      mode,
    });
    chat.updatedAt = Date.now();
    saveChatsToStorage();
    renderChatHistorySidebar();
    renderMessageActionsBar(assistant.actionsEl, fullText, assistantIdx);
  } catch (err) {
    console.error("[BİLGE DEBUG] SSE/chat hatası:", err);
    setPipelineStage("idle");
    if (err.name === "AbortError") {
      const partial = fullText || "*Yanıt üretimi kullanıcı tarafından durduruldu (Esc).*";
      assistant.bodyEl.innerHTML = renderMarkdown(partial);
      el.stageHintText.textContent = "Üretim durduruldu (Esc).";
      if (fullText) {
        const assistantIdx = chat.messages.length;
        chat.messages.push({
          role: "assistant",
          content: fullText,
          meta: latestMeta,
          sources: latestSources,
          origin: latestOrigin,
          mode,
        });
        saveChatsToStorage();
        renderChatHistorySidebar();
        renderMessageActionsBar(assistant.actionsEl, fullText, assistantIdx);
      }
    } else {
      assistant.bodyEl.innerHTML = `<p style="color:#fb7185">Hata: ${escapeHtml(err.message)}</p>`;
      el.stageHintText.textContent = "İstek tamamlanamadı.";
    }
  } finally {
    state.isStreaming = false;
    state.abortController = null;
    el.sendBtn.disabled = false;
    el.attachBtn.disabled = false;
    el.stopBtn.classList.add("hidden");
    scrollToBottom(false);
  }
}

async function sendMessage(rawText) {
  const text = rawText.trim();
  const doc = state.pendingDoc;
  if ((!text && !doc) || state.isStreaming) return;

  let chat = getActiveChat();
  if (!chat) chat = createChatSession(state.activeMode);

  const historyPayload = buildApiHistoryFromChat(chat);

  state.pendingDoc = null;
  renderAttachmentChip();
  el.messageInput.value = "";
  el.messageInput.style.height = "auto";

  const userContent = text || "Bu belgeyi özetle.";
  if (chat.messages.length === 0) {
    chat.title = userContent.slice(0, 42) + (userContent.length > 42 ? "…" : "");
  }
  chat.mode = state.activeMode;
  chat.updatedAt = Date.now();
  chat.messages.push({ role: "user", content: userContent, doc: doc || null });
  saveChatsToStorage();
  renderChatHistorySidebar();

  appendUserMessageDom(userContent, doc);
  await streamAssistantReply({
    chat,
    text,
    doc,
    historyPayload,
    mode: state.activeMode,
  });
}

async function regenerateAtMessageIndex(assistantMsgIndex) {
  if (state.isStreaming) return;
  const chat = getActiveChat();
  if (!chat || assistantMsgIndex <= 0) return;

  // İlgili kullanıcı mesajını bul
  let userIdx = assistantMsgIndex - 1;
  while (userIdx >= 0 && chat.messages[userIdx].role !== "user") {
    userIdx -= 1;
  }
  if (userIdx < 0) return;

  const userMsg = chat.messages[userIdx];
  const historyPayload = buildApiHistoryFromChat(chat, userIdx);

  // Bu kullanıcı mesajından sonraki eski asistan yanıtlarını temizle ve tekrar üret
  chat.messages = chat.messages.slice(0, userIdx + 1);
  saveChatsToStorage();
  renderActiveChatMessages();

  await streamAssistantReply({
    chat,
    text: userMsg.content,
    doc: userMsg.doc || null,
    historyPayload,
    mode: state.activeMode,
  });
}

// =========================== OLAY DİNLEYİCİLERİ ===========================

// Akıllı scroll kilidi: Kullanıcı yukarı kaydırırsa otomatik aşağı çekmeyi bırak
el.chatScroll.addEventListener("scroll", () => {
  state.autoScroll = isNearBottom(64);
  updateScrollButton();
});

el.scrollBottomBtn.addEventListener("click", () => {
  scrollToBottom(false, true);
});

// Mesaj alanı delegasyonu: Kod kopyala, Önizle, Yanıt Kopyala, Yeniden Üret, .md İndir
el.messagesList.addEventListener("click", async (ev) => {
  const copyCodeBtn = ev.target.closest(".copy-code-btn");
  if (copyCodeBtn) {
    const raw = decodeURIComponent(copyCodeBtn.dataset.code || "");
    const ok = await copyTextReliable(raw);
    if (ok) {
      copyCodeBtn.textContent = "Kopyalandı ✓";
      copyCodeBtn.classList.add("copied");
      setTimeout(() => {
        copyCodeBtn.textContent = "Kopyala";
        copyCodeBtn.classList.remove("copied");
      }, 1500);
    } else {
      copyCodeBtn.textContent = "Kopyalanamadı";
    }
    return;
  }

  const prevBtn = ev.target.closest(".preview-code-btn");
  if (prevBtn) {
    const lang = prevBtn.dataset.lang || "html";
    const raw = decodeURIComponent(prevBtn.dataset.code || "");
    openCodePreview(lang, raw);
    return;
  }

  const actionCopy = ev.target.closest(".action-copy");
  if (actionCopy) {
    const raw = decodeURIComponent(actionCopy.dataset.text || "");
    const lbl = actionCopy.querySelector(".action-label");
    const ok = await copyTextReliable(raw);
    if (ok) {
      if (lbl) lbl.textContent = "Kopyalandı ✓";
      actionCopy.classList.add("copied");
      setTimeout(() => {
        if (lbl) lbl.textContent = "Kopyala";
        actionCopy.classList.remove("copied");
      }, 1500);
    } else if (lbl) {
      lbl.textContent = "Hata";
    }
    return;
  }

  const actionRegen = ev.target.closest(".action-regen");
  if (actionRegen) {
    const idx = Number(actionRegen.dataset.msgIndex);
    if (!Number.isNaN(idx)) {
      regenerateAtMessageIndex(idx);
    }
    return;
  }

  const actionExport = ev.target.closest(".action-export");
  if (actionExport) {
    exportActiveChatMarkdown();
  }
});

// Tek Tıkla Asistan Modları
el.modePills.forEach((pill) => {
  pill.addEventListener("click", () => {
    if (state.isStreaming) return;
    setActiveMode(pill.dataset.mode || "genel", true);
    el.stageHintText.textContent = `Mod değiştirildi: ${MODE_META[state.activeMode].icon} ${MODE_META[state.activeMode].label}`;
  });
});

// Yeni Sohbet Butonu
el.newChatBtn.addEventListener("click", () => {
  if (state.isStreaming) return;
  createChatSession(state.activeMode);
  state.pendingDoc = null;
  renderAttachmentChip();
  renderChatHistorySidebar();
  renderActiveChatMessages();
  renderMemorySnapshot(null);
  el.messageInput.focus();
  el.sidebar.classList.remove("open");
});

// Hafıza Popover Olay Dinleyicileri
if (el.memoryBtn) {
  el.memoryBtn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    toggleMemoryPopover();
  });
}
if (el.memoryCloseBtn) {
  el.memoryCloseBtn.addEventListener("click", () => toggleMemoryPopover(false));
}
if (el.resetMemoryBtn) {
  el.resetMemoryBtn.addEventListener("click", async () => {
    const chat = getActiveChat();
    if (chat) {
      await deleteBackendMemory(chat.id);
    }
    renderMemorySnapshot(null);
    el.stageHintText.textContent = "Aktif oturum hafızası sıfırlandı.";
  });
}
document.addEventListener("click", (ev) => {
  if (
    el.memoryPopover &&
    !el.memoryPopover.classList.contains("hidden") &&
    !ev.target.closest(".memory-anchor")
  ) {
    toggleMemoryPopover(false);
  }
});

// Ayarlar Çekmecesi (⚙️) Olay Dinleyicileri
if (el.settingsBtn) el.settingsBtn.addEventListener("click", openSettingsDrawer);
if (el.settingsCloseBtn) el.settingsCloseBtn.addEventListener("click", closeSettingsDrawer);
if (el.settingsBackdrop) el.settingsBackdrop.addEventListener("click", closeSettingsDrawer);

el.themeOptions.forEach((btn) => {
  btn.addEventListener("click", () => {
    appearance.theme = btn.dataset.themeId || "copper-graphite";
    appearance.customAccent = null;
    applyAppearance(true);
  });
});

if (el.customAccentInput) {
  el.customAccentInput.addEventListener("input", () => {
    appearance.customAccent = el.customAccentInput.value;
    applyAppearance(true);
  });
}

el.quickAccentDots.forEach((dot) => {
  dot.addEventListener("click", () => {
    appearance.customAccent = dot.dataset.color || null;
    applyAppearance(true);
  });
});

if (el.resetThemeBtn) {
  el.resetThemeBtn.addEventListener("click", () => {
    appearance = { ...DEFAULT_APPEARANCE };
    applyAppearance(true);
  });
}

el.fontSizeBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    appearance.fontSize = btn.dataset.size || "md";
    applyAppearance(true);
  });
});

el.densityBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    appearance.density = btn.dataset.density || "relaxed";
    applyAppearance(true);
  });
});

if (el.bgGridToggle) {
  el.bgGridToggle.addEventListener("change", () => {
    appearance.grid = Boolean(el.bgGridToggle.checked);
    applyAppearance(true);
  });
}

// Kod önizleme modalı & Klavye kısayolu: Esc = ayarları kapat / önizlemeyi kapat / üretimi durdur
el.previewCloseBtn.addEventListener("click", closeCodePreview);
el.previewModal.addEventListener("click", (ev) => {
  if (ev.target === el.previewModal) closeCodePreview();
});
document.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape") {
    if (el.memoryPopover && !el.memoryPopover.classList.contains("hidden")) {
      toggleMemoryPopover(false);
    } else if (el.settingsDrawer && !el.settingsDrawer.classList.contains("hidden")) {
      closeSettingsDrawer();
    } else if (!el.previewModal.classList.contains("hidden")) {
      closeCodePreview();
    } else if (state.isStreaming && state.abortController) {
      state.abortController.abort();
    }
  }
});

// '+' butonu belge seçici (yalnızca PDF/DOCX/TXT/MD/CSV)
el.attachBtn.addEventListener("click", () => el.chatAttachInput.click());
el.chatAttachInput.addEventListener("change", () => {
  const file = el.chatAttachInput.files?.[0];
  if (file) handleChatDocumentFile(file);
  el.chatAttachInput.value = "";
});

el.chatForm.addEventListener("submit", (ev) => {
  ev.preventDefault();
  sendMessage(el.messageInput.value);
});

el.messageInput.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && !ev.shiftKey) {
    ev.preventDefault();
    sendMessage(el.messageInput.value);
  }
});

el.messageInput.addEventListener("input", () => {
  el.messageInput.style.height = "auto";
  el.messageInput.style.height = `${Math.min(el.messageInput.scrollHeight, 150)}px`;
});

el.stopBtn.addEventListener("click", () => {
  if (state.abortController) state.abortController.abort();
});

// Hoş Geldin 4 Hızlı Başlangıç Kartı
document.querySelectorAll(".prompt-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    if (state.isStreaming) return;
    if (chip.dataset.mode) setActiveMode(chip.dataset.mode, true);
    if (chip.dataset.web === "true") el.useWebToggle.checked = true;
    sendMessage(chip.dataset.prompt || "");
  });
});

el.topKSlider.addEventListener("input", () => { el.topKVal.textContent = el.topKSlider.value; });
el.minScoreSlider.addEventListener("input", () => { el.minScoreVal.textContent = Number(el.minScoreSlider.value).toFixed(2); });

el.fileInput.addEventListener("change", () => {
  uploadSelectedFiles(el.fileInput.files);
  el.fileInput.value = "";
});

["dragenter", "dragover"].forEach((evt) =>
  el.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    el.dropzone.classList.add("dragover");
  })
);
["dragleave", "drop"].forEach((evt) =>
  el.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    el.dropzone.classList.remove("dragover");
  })
);
el.dropzone.addEventListener("drop", (e) => uploadSelectedFiles(e.dataTransfer.files));

el.addTextBtn.addEventListener("click", async () => {
  const text = el.manualText.value.trim();
  const source = el.manualSource.value.trim() || "Kullanıcı Metni";
  if (!text) {
    setUploadFeedback("Lütfen eklenecek metni girin.", true);
    return;
  }
  try {
    const res = await fetch("/api/documents/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, source_name: source }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Ekleme başarısız.");
    el.manualText.value = "";
    el.manualSource.value = "";
    setUploadFeedback(`"${data.source}" eklendi (+${data.added_chunks} parça · ${data.total_ms} ms).`, false);
    await refreshDocuments();
  } catch (err) {
    setUploadFeedback(err.message, true);
  }
});

el.resetDocsBtn.addEventListener("click", async () => {
  await fetch("/api/documents/reset", { method: "POST" });
  setUploadFeedback("Bilgi havuzu varsayılan belgelere sıfırlandı.", false);
  await refreshDocuments();
});

el.clearChatBtn.addEventListener("click", async () => {
  if (state.isStreaming) return;
  const chat = getActiveChat();
  if (chat) {
    await deleteBackendMemory(chat.id);
    chat.messages = [];
    chat.title = "Yeni Sohbet";
    chat.updatedAt = Date.now();
    saveChatsToStorage();
  }
  state.pendingDoc = null;
  renderAttachmentChip();
  renderChatHistorySidebar();
  renderActiveChatMessages();
  renderMemorySnapshot(null);
  el.stageHintText.textContent = "Aktif sohbet ve oturum hafızası temizlendi · Yeni soru sorabilirsiniz";
});

el.mobileMenuBtn.addEventListener("click", () => el.sidebar.classList.toggle("open"));

// =========================== BAŞLATMA ===========================

loadAppearanceFromStorage();
loadChatsFromStorage();
const initialChat = getActiveChat();
setActiveMode(initialChat?.mode || "genel", false);
renderChatHistorySidebar();
renderActiveChatMessages();
refreshHealth();
refreshDocuments();
syncActiveChatMemory(initialChat);
setInterval(refreshHealth, 20000);
