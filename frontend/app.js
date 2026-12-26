/**
 * BİLGEM AI v3.0 — Modern Karanlık Tema İstemci Mantığı
 *
 * Özellikler:
 * - FastAPI /api/chat/stream üzerinden gerçek zamanlı SSE streaming
 * - 3 aşamalı canlı BİLGE durum çubuğu (Embedding -> Retrieval -> Generation)
 * - Yanıt süresi (ms) ve aşama bazlı süre ölçümü
 * - Sözdizimi renklendirmeli Markdown ve tek tıkla kod kopyalama
 * - Çoklu belge yükleme (TXT/MD/CSV/PDF/DOCX) ve kaynak kartları
 */

const state = {
  history: [],
  isStreaming: false,
  abortController: null,
};

// DOM Elemanları
const el = {
  sidebar: document.getElementById("sidebar"),
  mobileMenuBtn: document.getElementById("mobileMenuBtn"),
  healthDot: document.getElementById("healthDot"),
  healthText: document.getElementById("healthText"),
  engineChip: document.getElementById("engineChip"),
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
  welcomeCard: document.getElementById("welcomeCard"),
  messagesList: document.getElementById("messagesList"),
  chatForm: document.getElementById("chatForm"),
  messageInput: document.getElementById("messageInput"),
  sendBtn: document.getElementById("sendBtn"),
  stopBtn: document.getElementById("stopBtn"),
  stepPills: Array.from(document.querySelectorAll(".step-pill")),
};

// =========================== YARDIMCI FONKSİYONLAR ===========================

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/**
 * Çevrimdışı çalışan hafif sözdizimi renklendirici (Python/JS/JSON/Bash uyumlu).
 */
function highlightCode(rawCode) {
  let html = escapeHtml(rawCode);
  const placeholders = [];
  const stash = (cls, match) => {
    const id = `@@TOK_${placeholders.length}@@`;
    placeholders.push(`<span class="${cls}">${match}</span>`);
    return id;
  };

  // Yorum satırları ve dizgeler önce maskelenir ki içindeki kelimeler bozulmasın
  html = html.replace(/(#[^\n]*|\/\/[^\n]*)/g, (m) => stash("tok-com", m));
  html = html.replace(/(&quot;[^&]*?&quot;|'[^']*?')/g, (m) => stash("tok-str", m));

  // Anahtar kelimeler, fonksiyon çağrıları ve sayılar
  const kw = /\b(def|class|return|import|from|as|if|elif|else|for|while|try|except|with|async|await|yield|const|let|var|function|true|false|True|False|None|null|in|not|and|or)\b/g;
  html = html.replace(kw, '<span class="tok-kw">$1</span>');
  html = html.replace(/\b([a-zA-Z_][a-zA-Z0-9_]*)(?=\s*\()/g, '<span class="tok-fn">$1</span>');
  html = html.replace(/\b(\d+(?:\.\d+)?)\b/g, '<span class="tok-num">$1</span>');

  placeholders.forEach((snippet, i) => {
    html = html.replace(`@@TOK_${i}@@`, snippet);
  });
  return html;
}

/**
 * Markdown metnini güvenli HTML'e çevirir; kod bloklarına kopyalama butonu ekler.
 */
function renderMarkdown(markdownText) {
  const codeBlocks = [];
  let text = String(markdownText || "").replace(
    /```(\w*)\n([\s\S]*?)```/g,
    (_, lang, code) => {
      const idx = codeBlocks.length;
      const cleanLang = (lang || "kod").toLowerCase();
      codeBlocks.push({ lang: cleanLang, code: code.replace(/\n$/, "") });
      return `@@CODEBLOCK_${idx}@@`;
    }
  );

  // Satır satır HTML üretimi
  const lines = escapeHtml(text).split("\n");
  const out = [];
  let inList = false;

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      continue;
    }

    if (/^@@CODEBLOCK_\d+@@$/.test(line)) {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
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
    const blockHtml = `
      <div class="code-block">
        <div class="code-header">
          <span>${escapeHtml(blk.lang)}</span>
          <button type="button" class="copy-code-btn" data-code="${encodedRaw}">
            Kopyala
          </button>
        </div>
        <pre><code>${highlightCode(blk.code)}</code></pre>
      </div>`;
    rendered = rendered.replace(`@@CODEBLOCK_${idx}@@`, blockHtml);
  });

  return rendered;
}

/**
 * 3 aşamalı BİLGE pipeline durum çubuğunu günceller.
 */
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

function scrollToBottom() {
  el.chatScroll.scrollTo({ top: el.chatScroll.scrollHeight, behavior: "smooth" });
}

// =========================== API İŞLEMLERİ ===========================

async function refreshHealth() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error("API yanıt vermedi");
    const data = await res.json();
    el.healthDot.className = "pulse-dot online";
    el.healthText.textContent = "Çevrimiçi";
    el.engineChip.textContent = data.engine_label || data.engine_mode;
    el.chunkBadge.textContent = `${data.total_chunks} parça`;
    el.vramHintText.textContent = data.vram_status || "";
  } catch {
    el.healthDot.className = "pulse-dot offline";
    el.healthText.textContent = "Bağlantı Yok";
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

  setUploadFeedback("Belgeler okunuyor ve indeksleniyor...", false);
  try {
    const res = await fetch("/api/documents/upload", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      setUploadFeedback(data.detail || "Yükleme başarısız.", true);
      return;
    }
    let msg = `${data.processed.length} dosya indekslendi (+${data.total_added_chunks} parça).`;
    if (data.errors && data.errors.length) {
      msg += ` Uyarı: ${data.errors.join("; ")}`;
    }
    setUploadFeedback(msg, false);
    await refreshDocuments();
  } catch {
    setUploadFeedback("Sunucuya dosya yüklenemedi.", true);
  }
}

// =========================== SOHBET & SSE STREAMING ===========================

function appendUserMessage(text) {
  el.welcomeCard.classList.add("hidden");
  const row = document.createElement("div");
  row.className = "msg-row user";
  row.innerHTML = `<div class="msg-bubble">${escapeHtml(text).replace(/\n/g, "<br>")}</div>`;
  el.messagesList.appendChild(row);
  scrollToBottom();
}

function createAssistantMessageShell() {
  const row = document.createElement("div");
  row.className = "msg-row assistant";
  row.innerHTML = `
    <div class="msg-avatar">B</div>
    <div class="msg-bubble">
      <div class="msg-meta hidden"></div>
      <div class="md-body">
        <div class="typing-dots"><span></span><span></span><span></span></div>
      </div>
      <div class="sources-box hidden"></div>
    </div>
  `;
  el.messagesList.appendChild(row);
  scrollToBottom();
  return {
    row,
    metaEl: row.querySelector(".msg-meta"),
    bodyEl: row.querySelector(".md-body"),
    sourcesEl: row.querySelector(".sources-box"),
  };
}

function renderSourcesBox(sourcesEl, sources, origin) {
  if (!sources || sources.length === 0) return;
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

  sourcesEl.innerHTML = `
    <div class="sources-title">Kaynaklar · ${escapeHtml(origin || "BİLGE RAG")}</div>
    <div class="sources-grid">${cardsHtml}</div>
  `;
}

async function sendMessage(rawText) {
  const text = rawText.trim();
  if (!text || state.isStreaming) return;

  state.isStreaming = true;
  state.abortController = new AbortController();
  el.sendBtn.disabled = true;
  el.stopBtn.classList.remove("hidden");
  el.messageInput.value = "";
  el.messageInput.style.height = "auto";

  appendUserMessage(text);
  const assistant = createAssistantMessageShell();
  setPipelineStage("embedding");
  el.stageHintText.textContent = "BİLGE Embedding hesaplanıyor...";

  let fullText = "";
  const startClient = performance.now();

  try {
    const response = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: state.abortController.signal,
      body: JSON.stringify({
        message: text,
        history: state.history.slice(-8),
        top_k: Number(el.topKSlider.value),
        min_score: Number(el.minScoreSlider.value),
        use_web: Boolean(el.useWebToggle.checked),
      }),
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
          assistant.metaEl.classList.remove("hidden");
          assistant.metaEl.innerHTML = `<span class="meta-tag">BİLGE Router → ${escapeHtml(payload.intent)} (${payload.intent_score})</span>`;
          renderSourcesBox(assistant.sourcesEl, payload.sources, payload.origin);
        } else if (evName === "token") {
          fullText += payload.token || "";
          assistant.bodyEl.innerHTML = `${renderMarkdown(fullText)}<span class="stream-cursor"></span>`;
          scrollToBottom();
        } else if (evName === "done") {
          setPipelineStage("done");
          const ms = Math.round(payload.latency_ms ?? (performance.now() - startClient));
          el.latencyVal.textContent = `${ms} ms`;
          const timings = payload.stage_timings || {};
          el.stageHintText.textContent = `Tamamlandı · Emb ${timings.embedding_ms ?? 0}ms · Ret ${timings.retrieval_ms ?? 0}ms · Gen ${timings.generation_ms ?? 0}ms`;
          assistant.bodyEl.innerHTML = renderMarkdown(fullText);
          assistant.metaEl.classList.remove("hidden");
          assistant.metaEl.innerHTML += `<span class="meta-tag time-tag">⚡ ${ms} ms</span>`;
        } else if (evName === "error") {
          throw new Error(payload.detail || "Bilinmeyen hata");
        }
      }
    }

    if (fullText) {
      assistant.bodyEl.innerHTML = renderMarkdown(fullText);
      state.history.push({ role: "user", content: text });
      state.history.push({ role: "assistant", content: fullText });
    }
  } catch (err) {
    setPipelineStage("idle");
    if (err.name === "AbortError") {
      assistant.bodyEl.innerHTML = renderMarkdown(fullText || "*Yanıt akışı kullanıcı tarafından durduruldu.*");
      el.stageHintText.textContent = "Akış durduruldu.";
    } else {
      assistant.bodyEl.innerHTML = `<p style="color:#fb7185">Hata: ${escapeHtml(err.message)}</p>`;
      el.stageHintText.textContent = "İstek tamamlanamadı.";
    }
  } finally {
    state.isStreaming = false;
    state.abortController = null;
    el.sendBtn.disabled = false;
    el.stopBtn.classList.add("hidden");
    scrollToBottom();
  }
}

// =========================== OLAY DİNLEYİCİLERİ ===========================

// Tek tıkla kod bloğu kopyalama (Event delegation)
el.messagesList.addEventListener("click", async (ev) => {
  const btn = ev.target.closest(".copy-code-btn");
  if (!btn) return;
  const raw = decodeURIComponent(btn.dataset.code || "");
  try {
    await navigator.clipboard.writeText(raw);
    btn.textContent = "✓ Kopyalandı";
    btn.classList.add("copied");
    setTimeout(() => {
      btn.textContent = "Kopyala";
      btn.classList.remove("copied");
    }, 1800);
  } catch {
    btn.textContent = "Kopyalanamadı";
  }
});

// Form gönderimi & Enter tuşu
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

// Otomatik textarea yüksekliği
el.messageInput.addEventListener("input", () => {
  el.messageInput.style.height = "auto";
  el.messageInput.style.height = `${Math.min(el.messageInput.scrollHeight, 150)}px`;
});

// Akışı durdur
el.stopBtn.addEventListener("click", () => {
  if (state.abortController) state.abortController.abort();
});

// Hızlı başlangıç soruları
document.querySelectorAll(".prompt-chip").forEach((chip) => {
  chip.addEventListener("click", () => sendMessage(chip.dataset.prompt || ""));
});

// Slider değer güncelleme
el.topKSlider.addEventListener("input", () => { el.topKVal.textContent = el.topKSlider.value; });
el.minScoreSlider.addEventListener("input", () => { el.minScoreVal.textContent = Number(el.minScoreSlider.value).toFixed(2); });

// Dosya yükleme (Tıkla & Sürükle-Bırak)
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

// Elle metin ekleme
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
    setUploadFeedback(`"${data.source}" eklendi (+${data.added_chunks} parça).`, false);
    await refreshDocuments();
  } catch (err) {
    setUploadFeedback(err.message, true);
  }
});

// Havuzu sıfırla & Sohbeti temizle
el.resetDocsBtn.addEventListener("click", async () => {
  await fetch("/api/documents/reset", { method: "POST" });
  setUploadFeedback("Bilgi havuzu varsayılan belgelere sıfırlandı.", false);
  await refreshDocuments();
});

el.clearChatBtn.addEventListener("click", () => {
  state.history = [];
  el.messagesList.innerHTML = "";
  el.welcomeCard.classList.remove("hidden");
  setPipelineStage("idle");
  el.latencyVal.textContent = "— ms";
  el.stageHintText.textContent = "Sohbet temizlendi · Yeni soru sorabilirsiniz";
});

// Mobil kenar çubuğu
el.mobileMenuBtn.addEventListener("click", () => el.sidebar.classList.toggle("open"));

// Başlangıç verilerini çek
refreshHealth();
refreshDocuments();
setInterval(refreshHealth, 20000);
