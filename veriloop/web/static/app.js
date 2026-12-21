/* VeriLoop Console Frontend (Vanilla ES6, zero external CDN dependencies) */

const state = {
  kbs: [],
  activeKbId: "default",
  sessionId: "web-default",
  config: null,
  isStreaming: false,
  activeRequestId: null,
  sessionTokens: 0,
  sessionCached: 0,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

// Per-assistant-message citation lookup: card root element -> { "c1": {...}, "d1": {...} }
const citationsByCard = new WeakMap();

// ---------------------------------------------------------------------------
// Toast & API Helpers
// ---------------------------------------------------------------------------

function showToast(msg, kind = "info") {
  const box = $("#toast-container");
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  box.appendChild(el);
  setTimeout(() => el.remove(), 3600);
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const data = await res.json();
      if (data.detail) detail = data.detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Lightweight safe Markdown renderer with citation chip highlighting
function renderMarkdown(md) {
  if (!md) return "";
  const codeBlocks = [];
  let text = String(md).replace(/```([\w-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push(`<pre><code class="lang-${escapeHtml(lang)}">${escapeHtml(code.trimEnd())}</code></pre>`);
    return `@@CODEBLOCK_${idx}@@`;
  });

  text = escapeHtml(text);

  // Markdown tables
  text = text.replace(
    /(^\|.+\|\n\|[\s:|-]+\|\n(?:\|.+\|\n?)*)/gm,
    (block) => {
      const rows = block.trim().split("\n");
      if (rows.length < 2) return block;
      const parseRow = (r) => r.replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      const headers = parseRow(rows[0]);
      const bodyRows = rows.slice(2).map(parseRow);
      const thead = `<thead><tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead>`;
      const tbody = `<tbody>${bodyRows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody>`;
      return `<table>${thead}${tbody}</table>`;
    }
  );

  // Headings
  text = text.replace(/^#### (.+)$/gm, "<h4>$1</h4>");
  text = text.replace(/^### (.+)$/gm, "<h3>$1</h3>");
  text = text.replace(/^## (.+)$/gm, "<h2>$1</h2>");
  text = text.replace(/^# (.+)$/gm, "<h1>$1</h1>");

  // Bold, italic, inline code
  text = text.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/`([^`]+)`/g, "<code>$1</code>");

  // Highlight VeriLoop citations [c1], [d1], [art://1] and make them clickable for provenance
  text = text.replace(
    /\[(c\d+|d\d+|art:\/\/\d+)\]/g,
    '<span class="cite-chip" data-cite="$1" title="点击查看引文溯源">[$1]</span>'
  );

  // Lists
  text = text.replace(/^(?:- |\* )(.+)$/gm, "<li>$1</li>");
  text = text.replace(/(<li>[\s\S]*?<\/li>)(?!\n<li>)/g, "<ul>$1</ul>");

  // Paragraphs & line breaks
  text = text
    .split(/\n{2,}/)
    .map((p) => {
      const trimmed = p.trim();
      if (!trimmed) return "";
      if (/^<(h[1-4]|ul|ol|table|pre|@@CODEBLOCK)/.test(trimmed) || trimmed.startsWith("@@CODEBLOCK_")) {
        return trimmed;
      }
      return `<p>${trimmed.replace(/\n/g, "<br/>")}</p>`;
    })
    .join("\n");

  codeBlocks.forEach((html, idx) => {
    text = text.replace(`@@CODEBLOCK_${idx}@@`, html);
  });
  return text;
}

// ---------------------------------------------------------------------------
// Navigation
// ---------------------------------------------------------------------------

function switchView(viewName) {
  $$(".nav-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });
  $$(".view").forEach((v) => {
    v.classList.toggle("active", v.id === `view-${viewName}`);
  });
  if (viewName === "kb") {
    refreshActiveKbItems();
  } else if (viewName === "config") {
    loadConfig();
  } else if (viewName === "governance") {
    loadGovernance();
  }
}

// ---------------------------------------------------------------------------
// Knowledge Base Management
// ---------------------------------------------------------------------------

async function loadKBs() {
  const data = await apiFetch("/api/kbs");
  state.kbs = data.kbs || [];
  if (!state.kbs.some((k) => k.kb_id === state.activeKbId)) {
    state.activeKbId = state.kbs[0]?.kb_id || "default";
  }
  renderSidebarKB();
  renderKBCards();
  await refreshActiveKbItems();
  await loadSessions();
}

function getActiveKB() {
  return state.kbs.find((k) => k.kb_id === state.activeKbId) || { kb_id: "default", name: "默认研究库" };
}

function renderSidebarKB() {
  const select = $("#sidebar-kb-select");
  select.innerHTML = state.kbs
    .map((k) => `<option value="${escapeHtml(k.kb_id)}">${escapeHtml(k.name)} (${k.doc_count}文档 / ${k.dataset_count}表)</option>`)
    .join("");
  select.value = state.activeKbId;

  const kb = getActiveKB();
  $("#chat-kb-badge").textContent = kb.name;
  $("#active-kb-title").textContent = kb.name;
  $("#sidebar-kb-stats").innerHTML = `文档: <b>${kb.doc_count || 0}</b> · 分块: <b>${kb.chunk_count || 0}</b> · 数据表: <b>${kb.dataset_count || 0}</b> · ${kb.has_vectors ? "混合向量+BM25" : "BM25"}`;
}

function renderKBCards() {
  const grid = $("#kb-cards-grid");
  grid.innerHTML = state.kbs
    .map((k) => {
      const isActive = k.kb_id === state.activeKbId;
      const delBtn =
        k.kb_id !== "default"
          ? `<button class="btn btn-danger btn-sm" data-del-kb="${escapeHtml(k.kb_id)}">删除</button>`
          : `<span class="badge">默认</span>`;
      return `
        <div class="kb-card ${isActive ? "active" : ""}" data-select-kb="${escapeHtml(k.kb_id)}">
          <div class="kb-card-head">
            <span class="kb-card-name">${escapeHtml(k.name)}</span>
            ${delBtn}
          </div>
          <div class="muted">${escapeHtml(k.description || "暂无简介")}</div>
          <div class="kb-card-meta">
            <span>📄 ${k.doc_count} 文档</span>
            <span>🧩 ${k.chunk_count} 分块</span>
            <span>📊 ${k.dataset_count} 表</span>
          </div>
        </div>
      `;
    })
    .join("");

  $$("[data-select-kb]").forEach((card) => {
    card.addEventListener("click", async (e) => {
      if (e.target.closest("[data-del-kb]")) return;
      state.activeKbId = card.dataset.selectKb;
      renderSidebarKB();
      renderKBCards();
      await refreshActiveKbItems();
      await loadSessions();
      if ($("#view-governance").classList.contains("active")) await loadGovernance();
    });
  });

  $$("[data-del-kb]").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const id = btn.dataset.delKb;
      if (!confirm(`确定删除知识库「${id}」及其全部文档与历史？`)) return;
      try {
        await apiFetch(`/api/kbs/${encodeURIComponent(id)}`, { method: "DELETE" });
        showToast("知识库已删除", "ok");
        await loadKBs();
      } catch (err) {
        showToast(`删除失败: ${err.message}`, "err");
      }
    });
  });
}

async function refreshActiveKbItems() {
  const data = await apiFetch(`/api/kbs/${encodeURIComponent(state.activeKbId)}/items`);
  const docs = data.documents || [];
  const datasets = data.datasets || [];

  $("#doc-count").textContent = docs.length;
  $("#ds-count").textContent = datasets.length;
  const vecBadge = $("#vector-status-badge");
  vecBadge.textContent = data.has_vectors ? "Vector + BM25" : "BM25 Only";
  vecBadge.className = `badge ${data.has_vectors ? "badge-ok" : "badge-warn"}`;

  const docBody = $("#doc-table-body");
  if (!docs.length) {
    docBody.innerHTML = `<tr><td colspan="4" class="muted center">当前知识库暂无文档，可拖拽上传或点击右上角一键导入内置语料。</td></tr>`;
  } else {
    docBody.innerHTML = docs
      .map(
        (d) => `
        <tr>
          <td><strong>${escapeHtml(d.title)}</strong></td>
          <td>${d.total_chunks}</td>
          <td>${d.vector_chunks > 0 ? `<span class="badge badge-ok">${d.vector_chunks}</span>` : `<span class="badge">0</span>`}</td>
          <td>
            <button class="btn btn-ghost btn-sm" data-view-doc="${escapeHtml(d.doc_id)}">分块</button>
            <button class="btn btn-danger btn-sm" data-del-doc="${escapeHtml(d.doc_id)}">删除</button>
          </td>
        </tr>
      `
      )
      .join("");
  }

  const dsBody = $("#ds-table-body");
  if (!datasets.length) {
    dsBody.innerHTML = `<tr><td colspan="4" class="muted center">暂无已注册的 CSV / TSV / Parquet 数据表。</td></tr>`;
  } else {
    dsBody.innerHTML = datasets
      .map(
        (ds) => `
        <tr>
          <td><code>${escapeHtml(ds.dataset_id)}</code></td>
          <td>${escapeHtml(ds.title)}</td>
          <td><span class="badge badge-info">${escapeHtml(ds.file_type)}</span></td>
          <td><button class="btn btn-danger btn-sm" data-del-ds="${escapeHtml(ds.dataset_id)}">移除</button></td>
        </tr>
      `
      )
      .join("");
  }

  $$("[data-view-doc]").forEach((btn) => {
    btn.addEventListener("click", () => openChunkModal(btn.dataset.viewDoc));
  });
  $$("[data-del-doc]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!confirm("确定删除这篇文档及其分块索引？")) return;
      try {
        await apiFetch(`/api/kbs/${encodeURIComponent(state.activeKbId)}/documents/${encodeURIComponent(btn.dataset.delDoc)}`, { method: "DELETE" });
        showToast("文档已删除", "ok");
        await loadKBs();
      } catch (err) {
        showToast(`删除失败: ${err.message}`, "err");
      }
    });
  });
  $$("[data-del-ds]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        await apiFetch(`/api/kbs/${encodeURIComponent(state.activeKbId)}/datasets/${encodeURIComponent(btn.dataset.delDs)}`, { method: "DELETE" });
        showToast("数据表已移除", "ok");
        await loadKBs();
      } catch (err) {
        showToast(`移除失败: ${err.message}`, "err");
      }
    });
  });
}

async function openChunkModal(docId) {
  try {
    const data = await apiFetch(`/api/kbs/${encodeURIComponent(state.activeKbId)}/documents/${encodeURIComponent(docId)}`);
    $("#chunk-modal-title").textContent = `${data.title}（共 ${data.chunks.length} 个分块）`;
    $("#chunk-modal-body").innerHTML = data.chunks
      .map(
        (c) => `
        <div class="chunk-card">
          <div class="chunk-card-head">
            <span>#${c.chunk_index} · ${escapeHtml(c.section_path || "Root")}</span>
            <span>${c.has_vector ? "✓ Vector" : "BM25"}</span>
          </div>
          <pre>${escapeHtml(c.content)}</pre>
        </div>
      `
      )
      .join("");
    $("#chunk-modal").classList.remove("hidden");
  } catch (err) {
    showToast(`读取分块失败: ${err.message}`, "err");
  }
}

// Reuse the chunk inspector modal to show provenance for a clickable [cN] / [dN] citation.
function openCitationModal(cite) {
  if (!cite) return;
  const modal = $("#chunk-modal");
  const titleEl = $("#chunk-modal-title");
  const bodyEl = $("#chunk-modal-body");

  if (cite.kind === "doc") {
    titleEl.textContent = `${cite.doc_title || "未知文档"} · [${cite.handle}]`;
    bodyEl.innerHTML = `
      <div class="chunk-card">
        <div class="chunk-card-head">
          <span>文档级引文 · doc_id=${escapeHtml(cite.doc_id || "")}</span>
          <span>共 ${cite.total_chunks ?? 0} 个分块</span>
        </div>
        <div class="cite-meta muted">文档：${escapeHtml(cite.doc_title || "未知文档")}</div>
        <p class="muted">该引文指向整篇文档，未定位到单一分块。</p>
        <button type="button" class="btn btn-secondary btn-sm" data-cite-open-doc="${escapeHtml(cite.doc_id || "")}">查看该文档全部分块</button>
      </div>
    `;
    modal.classList.remove("hidden");
    const opener = bodyEl.querySelector("[data-cite-open-doc]");
    if (opener) {
      opener.addEventListener(
        "click",
        () => {
          modal.classList.add("hidden");
          openChunkModal(opener.dataset.citeOpenDoc);
        },
        { once: true }
      );
    }
    return;
  }

  titleEl.textContent = `${cite.doc_title || "未知文档"} · [${cite.handle}]`;
  bodyEl.innerHTML = `
    <div class="chunk-card">
      <div class="chunk-card-head">
        <span>#${cite.chunk_index ?? 0} · ${escapeHtml(cite.section_path || "Root")}</span>
        <span>[${escapeHtml(cite.handle || "")}]</span>
      </div>
      <div class="cite-meta muted">文档：${escapeHtml(cite.doc_title || "未知文档")} ｜ doc_id：${escapeHtml(cite.doc_id || "")} ｜ chunk_id：${escapeHtml(cite.chunk_id || "")}</div>
      <pre>${escapeHtml(cite.content || "")}</pre>
    </div>
  `;
  modal.classList.remove("hidden");
}

function handleCitationClick(event) {
  const chip = event.target.closest(".cite-chip");
  if (!chip) return;
  const rowEl = chip.closest(".msg-row.assistant") || chip.closest(".msg-card-assistant");
  const citations = (rowEl && citationsByCard.get(rowEl)) || {};
  const alias = chip.dataset.cite || "";
  const cite = citations[alias];
  if (!cite) {
    showToast(`引文 [${alias}] 暂无溯源信息（历史消息或该句柄未命中本次检索）`, "err");
    return;
  }
  openCitationModal(cite);
}

async function handleFileUpload(fileList) {
  if (!fileList || !fileList.length) return;
  const form = new FormData();
  for (const f of fileList) {
    form.append("files", f);
  }
  const prog = $("#upload-progress");
  prog.classList.remove("hidden");
  prog.textContent = `正在上传并建索引（共 ${fileList.length} 个文件）...`;
  try {
    const res = await apiFetch(`/api/kbs/${encodeURIComponent(state.activeKbId)}/upload`, {
      method: "POST",
      body: form,
    });
    showToast(`成功入库 ${res.uploaded.length} 个文件`, "ok");
    await loadKBs();
  } catch (err) {
    showToast(`上传失败: ${err.message}`, "err");
  } finally {
    prog.classList.add("hidden");
    $("#file-input").value = "";
  }
}

// ---------------------------------------------------------------------------
// Governance & Memory (HITL Approvals + Long-Term Memory)
// ---------------------------------------------------------------------------

function memoryStatusBadge(status) {
  const normalized = String(status || "").toLowerCase();
  const labels = {
    pending: ["badge-warn", "待审核 pending"],
    active: ["badge-ok", "已生效 active"],
    rejected: ["badge-err", "已拒绝 rejected"],
  };
  const [cls, label] = labels[normalized] || ["badge", normalized || "unknown"];
  return `<span class="badge ${cls}">${escapeHtml(label)}</span>`;
}

function renderApprovalCard(item) {
  const args =
    item.arguments && Object.keys(item.arguments).length
      ? JSON.stringify(item.arguments, null, 2)
      : "";
  return `
    <div class="gov-card">
      <div class="gov-card-head">
        <div>
          <strong>${escapeHtml(item.tool_name || "unknown_tool")}</strong>
          <span class="badge badge-warn">HITL · ${escapeHtml(String(item.risk || "unknown").toUpperCase())}</span>
        </div>
        <span class="badge">${escapeHtml(item.status || "pending")}</span>
      </div>
      <div class="gov-meta">
        <span>prompt: ${escapeHtml(item.prompt_id || "")}</span>
        <span>session: ${escapeHtml(item.session_id || "")}</span>
        <span>${escapeHtml(item.created_at || "")}</span>
      </div>
      ${item.summary ? `<div class="gov-content">${escapeHtml(item.summary)}</div>` : ""}
      ${args ? `<pre class="gov-args">${escapeHtml(args)}</pre>` : ""}
      <div class="gov-actions">
        <button class="btn btn-primary btn-sm" data-approve-id="${escapeHtml(item.prompt_id || "")}">批准（允许本会话）</button>
        <button class="btn btn-danger btn-sm" data-reject-id="${escapeHtml(item.prompt_id || "")}">拒绝</button>
      </div>
    </div>
  `;
}

function renderMemoryCard(item) {
  const isPending = String(item.status || "").toLowerCase() === "pending";
  return `
    <div class="gov-card">
      <div class="gov-card-head">
        <div>
          <span class="badge badge-info">${escapeHtml(item.category || "fact")}</span>
          ${memoryStatusBadge(item.status)}
        </div>
        <span class="gov-meta">${escapeHtml(item.updated_at || item.created_at || "")}</span>
      </div>
      <div class="gov-content">${escapeHtml(item.content || "")}</div>
      <div class="gov-meta">
        <span>memory: ${escapeHtml(item.memory_id || "")}</span>
        <span>user: ${escapeHtml(item.user_id || "default")}</span>
        ${item.source_session_id ? `<span>session: ${escapeHtml(item.source_session_id)}</span>` : ""}
      </div>
      ${
        isPending
          ? `<div class="gov-actions">
               <button class="btn btn-primary btn-sm" data-confirm-memory="${escapeHtml(item.memory_id || "")}">确认生效</button>
               <button class="btn btn-danger btn-sm" data-reject-memory="${escapeHtml(item.memory_id || "")}">拒绝并抑制</button>
             </div>`
          : ""
      }
    </div>
  `;
}

async function loadApprovals() {
  const listEl = $("#gov-approvals-list");
  const countEl = $("#approval-count");
  if (!listEl) return;
  listEl.innerHTML = `<div class="muted center">加载中...</div>`;
  try {
    const data = await apiFetch(`/api/kbs/${encodeURIComponent(state.activeKbId)}/approvals`);
    const items = data.approvals || [];
    if (countEl) countEl.textContent = items.length;
    listEl.innerHTML = items.length
      ? items.map(renderApprovalCard).join("")
      : `<div class="muted center">当前没有待审批的高危操作。</div>`;
  } catch (err) {
    listEl.innerHTML = `<div class="muted center">加载失败：${escapeHtml(err.message)}</div>`;
    showToast(`加载审批列表失败: ${err.message}`, "err");
  }
}

async function loadMemories() {
  const listEl = $("#gov-memories-list");
  const countEl = $("#memory-count");
  if (!listEl) return;
  const userId = ($("#gov-memory-user")?.value || "default").trim() || "default";
  listEl.innerHTML = `<div class="muted center">加载中...</div>`;
  try {
    const data = await apiFetch(
      `/api/kbs/${encodeURIComponent(state.activeKbId)}/memories?user_id=${encodeURIComponent(userId)}`
    );
    const items = data.memories || [];
    if (countEl) countEl.textContent = items.length;
    listEl.innerHTML = items.length
      ? items.map(renderMemoryCard).join("")
      : `<div class="muted center">该用户还没有长期记忆条目，可在下方手动添加。</div>`;
  } catch (err) {
    listEl.innerHTML = `<div class="muted center">加载失败：${escapeHtml(err.message)}</div>`;
    showToast(`加载记忆列表失败: ${err.message}`, "err");
  }
}

async function loadGovernance() {
  const kb = getActiveKB();
  const badge = $("#gov-kb-badge");
  if (badge) badge.textContent = kb.name || kb.kb_id;
  await Promise.all([loadApprovals(), loadMemories()]);
}

async function resolveApproval(promptId, approved) {
  try {
    await apiFetch(
      `/api/kbs/${encodeURIComponent(state.activeKbId)}/approvals/${encodeURIComponent(promptId)}/resolve`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          approved,
          reason: approved ? "approved from web governance console" : "rejected from web governance console",
          allow_in_session: Boolean(approved),
        }),
      }
    );
    showToast(approved ? "已批准（本会话内放行）" : "已拒绝该高危操作", approved ? "ok" : "err");
    await loadApprovals();
  } catch (err) {
    showToast(`审批操作失败: ${err.message}`, "err");
  }
}

async function updateMemoryStatus(memoryId, action) {
  try {
    await apiFetch(
      `/api/kbs/${encodeURIComponent(state.activeKbId)}/memories/${encodeURIComponent(memoryId)}/${action}`,
      { method: "POST" }
    );
    showToast(action === "confirm" ? "记忆已确认生效" : "记忆已拒绝并抑制", action === "confirm" ? "ok" : "err");
    await loadMemories();
  } catch (err) {
    showToast(`记忆操作失败: ${err.message}`, "err");
  }
}

async function addMemoryFromForm(event) {
  event.preventDefault();
  const userId = ($("#gov-memory-user")?.value || "default").trim() || "default";
  const category = $("#gov-memory-category")?.value || "fact";
  const content = ($("#gov-memory-content")?.value || "").trim();
  const status = $("#gov-memory-status")?.value || "pending";
  if (!content) return;
  try {
    const created = await apiFetch(`/api/kbs/${encodeURIComponent(state.activeKbId)}/memories`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: userId, category, content, status }),
    });
    $("#gov-memory-content").value = "";
    showToast(`记忆已写入（${created.status}）`, "ok");
    await loadMemories();
  } catch (err) {
    showToast(`添加记忆失败: ${err.message}`, "err");
  }
}

// ---------------------------------------------------------------------------
// API & Model Config
// ---------------------------------------------------------------------------

async function loadConfig() {
  const cfg = await apiFetch("/api/config");
  state.config = cfg;
  renderSidebarConfig(cfg);
  renderConfigForm(cfg);
}

function renderSidebarConfig(cfg) {
  $("#sidebar-api-info").innerHTML = `
    <div><b>Provider:</b> ${escapeHtml(cfg.provider)}</div>
    <div><b>Strong:</b> ${escapeHtml(cfg.strong_model)}</div>
    <div><b>Fast:</b> ${escapeHtml(cfg.fast_model)}</div>
    <div><b>Key:</b> ${cfg.api_key_configured ? escapeHtml(cfg.api_key_masked) : '<span style="color:#fca5a5">未配置</span>'}</div>
  `;

  const flags = [
    ["Router", cfg.enable_adaptive_router],
    ["Verifier", cfg.enable_verifier],
    ["Guardrail", cfg.enable_guardrail],
    ["Handle", cfg.enable_handle_isolation],
    ["Compact", cfg.enable_compaction],
    ["Redact", cfg.enable_history_redaction],
  ];
  $("#sidebar-ablation-pills").innerHTML = flags
    .map(([label, on]) => `<span class="mini-pill ${on ? "on" : ""}">${label}</span>`)
    .join("");
}

function renderConfigForm(cfg) {
  const presetGrid = $("#preset-grid");
  presetGrid.innerHTML = (cfg.presets || [])
    .map(
      (p) => `
      <div class="preset-card ${cfg.provider === p.id ? "active" : ""}" data-preset-id="${escapeHtml(p.id)}">
        <strong>${escapeHtml(p.name)}</strong>
        <span>${escapeHtml(p.note)}</span>
      </div>
    `
    )
    .join("");

  $$("[data-preset-id]").forEach((card) => {
    card.addEventListener("click", () => {
      const preset = (cfg.presets || []).find((p) => p.id === card.dataset.presetId);
      if (!preset) return;
      state.config.provider = preset.id;
      $$("[data-preset-id]").forEach((c) => c.classList.toggle("active", c === card));
      if (preset.id !== "custom") {
        $("#cfg-base-url").value = preset.base_url;
        $("#cfg-strong-model").value = preset.strong_model;
        $("#cfg-fast-model").value = preset.fast_model;
        $("#cfg-embed-model").value = preset.embed_model;
        $("#cfg-rerank-model").value = preset.rerank_model;
        $("#cfg-offline-bm25").checked = Boolean(preset.offline_bm25);
      }
      showToast(`已填充预设：${preset.name}（点击“保存配置”生效）`);
    });
  });

  $("#cfg-base-url").value = cfg.base_url || "";
  $("#cfg-api-key").value = "";
  $("#cfg-api-key").placeholder = cfg.api_key_configured
    ? `当前已配置：${cfg.api_key_masked}（留空保持不变）`
    : "请填入 API Key";
  $("#cfg-strong-model").value = cfg.strong_model || "";
  $("#cfg-fast-model").value = cfg.fast_model || "";
  $("#cfg-embed-model").value = cfg.embed_model || "";
  $("#cfg-rerank-model").value = cfg.rerank_model || "";
  $("#cfg-max-iter").value = cfg.max_iterations || 15;
  $("#cfg-max-ctx").value = cfg.max_context_tokens || 64000;
  $("#cfg-offline-bm25").checked = Boolean(cfg.offline_bm25);

  $("#flag-router").checked = Boolean(cfg.enable_adaptive_router);
  $("#flag-verifier").checked = Boolean(cfg.enable_verifier);
  $("#flag-guardrail").checked = Boolean(cfg.enable_guardrail);
  $("#flag-handle").checked = Boolean(cfg.enable_handle_isolation);
  $("#flag-compaction").checked = Boolean(cfg.enable_compaction);
  $("#flag-redaction").checked = Boolean(cfg.enable_history_redaction);

  const badge = $("#env-key-badge");
  if (cfg.api_key_configured) {
    badge.textContent = cfg.api_key_from_env ? `已加载 .env Key (${cfg.api_key_masked})` : `自定义 Key (${cfg.api_key_masked})`;
    badge.className = "badge badge-ok";
  } else {
    badge.textContent = "未配置 API Key";
    badge.className = "badge badge-err";
  }
}

async function saveConfig() {
  const payload = {
    provider: state.config?.provider || "siliconflow",
    base_url: $("#cfg-base-url").value.trim(),
    api_key: $("#cfg-api-key").value.trim() || null,
    strong_model: $("#cfg-strong-model").value.trim(),
    fast_model: $("#cfg-fast-model").value.trim(),
    embed_model: $("#cfg-embed-model").value.trim(),
    rerank_model: $("#cfg-rerank-model").value.trim(),
    offline_bm25: $("#cfg-offline-bm25").checked,
    max_iterations: Number($("#cfg-max-iter").value) || 15,
    max_context_tokens: Number($("#cfg-max-ctx").value) || 64000,
    enable_adaptive_router: $("#flag-router").checked,
    enable_verifier: $("#flag-verifier").checked,
    enable_guardrail: $("#flag-guardrail").checked,
    enable_handle_isolation: $("#flag-handle").checked,
    enable_compaction: $("#flag-compaction").checked,
    enable_history_redaction: $("#flag-redaction").checked,
  };
  try {
    const updated = await apiFetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.config = updated;
    renderSidebarConfig(updated);
    renderConfigForm(updated);
    showToast("API 与消融配置已保存并生效", "ok");
  } catch (err) {
    showToast(`保存失败: ${err.message}`, "err");
  }
}

async function testApiConnection() {
  const statusEl = $("#api-test-status");
  statusEl.textContent = "正在测试连通性...";
  try {
    const res = await apiFetch("/api/config/test", { method: "POST" });
    if (res.ok) {
      statusEl.innerHTML = `<span class="badge badge-ok">连通正常 · ${escapeHtml(res.model)} · ${res.latency_ms}ms</span>`;
      showToast(`API 测试成功 (${res.latency_ms}ms)`, "ok");
    } else {
      statusEl.innerHTML = `<span class="badge badge-err">连接失败: ${escapeHtml(res.error)}</span>`;
      showToast("API 测试失败，请检查 Key 或 Base URL", "err");
    }
  } catch (err) {
    statusEl.innerHTML = `<span class="badge badge-err">${escapeHtml(err.message)}</span>`;
  }
}

// ---------------------------------------------------------------------------
// Sessions & Streaming Chat
// ---------------------------------------------------------------------------

async function loadSessions() {
  const data = await apiFetch(`/api/kbs/${encodeURIComponent(state.activeKbId)}/sessions`);
  const sessions = data.sessions || [];
  const select = $("#session-select");

  const options = new Map();
  options.set(state.sessionId, `${state.sessionId} (当前)`);
  for (const s of sessions) {
    const preview = s.first_query ? ` · ${s.first_query.slice(0, 14)}` : "";
    options.set(s.session_id, `${s.session_id} (${s.turn_count}轮${preview})`);
  }

  select.innerHTML = Array.from(options.entries())
    .map(([id, label]) => `<option value="${escapeHtml(id)}">${escapeHtml(label)}</option>`)
    .join("");
  select.value = state.sessionId;
  await loadSessionHistory(state.sessionId);
}

async function loadSessionHistory(sessionId) {
  const data = await apiFetch(
    `/api/kbs/${encodeURIComponent(state.activeKbId)}/sessions/${encodeURIComponent(sessionId)}`
  );
  const turns = data.turns || [];
  const container = $("#chat-messages");
  const empty = $("#chat-empty-state");

  // Clear existing message rows but keep empty-state node
  Array.from(container.querySelectorAll(".msg-row")).forEach((n) => n.remove());
  state.sessionTokens = 0;
  state.sessionCached = 0;

  if (!turns.length) {
    empty.classList.remove("hidden");
    updateTelemetry();
    return;
  }

  empty.classList.add("hidden");
  for (const t of turns) {
    appendUserMessage(t.query);
    const card = createAssistantCard();
    card.answerEl.innerHTML = renderMarkdown(t.final_answer);
    const u = t.total_usage || {};
    state.sessionTokens += u.total_tokens || 0;
    state.sessionCached += u.cached_tokens || 0;
    const hitRate = u.prompt_tokens > 0 ? ((u.cached_tokens || 0) / u.prompt_tokens * 100).toFixed(1) : "0.0";
    card.footerEl.textContent = `Rounds: ${t.rounds || 0} | Tokens: ${u.total_tokens || 0} (Cache: ${hitRate}%)`;
  }
  updateTelemetry();
  scrollToBottom();
}

function updateTelemetry() {
  $("#session-telemetry").textContent = `Session Tokens: ${state.sessionTokens.toLocaleString()} (Cached: ${state.sessionCached.toLocaleString()})`;
}

function scrollToBottom() {
  const box = $("#chat-messages");
  box.scrollTop = box.scrollHeight;
}

function appendUserMessage(text) {
  $("#chat-empty-state").classList.add("hidden");
  const row = document.createElement("div");
  row.className = "msg-row user";
  row.innerHTML = `<div class="msg-bubble-user">${escapeHtml(text)}</div>`;
  $("#chat-messages").appendChild(row);
  scrollToBottom();
}

function createAssistantCard() {
  const row = document.createElement("div");
  row.className = "msg-row assistant";
  row.innerHTML = `
    <div class="msg-card-assistant">
      <div class="msg-meta-bar">
        <span class="badge badge-info route-badge">思考中...</span>
        <span class="badge verifier-badge hidden"></span>
      </div>
      <details class="trace-details thought-details hidden">
        <summary>思考过程 (Thought)</summary>
        <div class="thought-box"></div>
      </details>
      <details class="trace-details tool-details hidden" open>
        <summary>工具执行轨迹 (<span class="tool-count">0</span>)</summary>
        <div class="tool-list"></div>
      </details>
      <div class="answer-body"></div>
      <div class="msg-footer">等待响应...</div>
    </div>
  `;
  $("#chat-messages").appendChild(row);
  citationsByCard.set(row, {});
  scrollToBottom();
  return {
    row,
    citations: {},
    routeBadge: row.querySelector(".route-badge"),
    verifierBadge: row.querySelector(".verifier-badge"),
    thoughtDetails: row.querySelector(".thought-details"),
    thoughtBox: row.querySelector(".thought-box"),
    toolDetails: row.querySelector(".tool-details"),
    toolCount: row.querySelector(".tool-count"),
    toolList: row.querySelector(".tool-list"),
    answerEl: row.querySelector(".answer-body"),
    footerEl: row.querySelector(".msg-footer"),
  };
}

async function sendQuery(queryText) {
  const query = (queryText || "").trim();
  if (!query || state.isStreaming) return;

  state.isStreaming = true;
  state.activeRequestId = null;
  $("#btn-send-chat").disabled = true;
  $("#chat-input").value = "";
  $("#steer-bar").classList.remove("hidden");

  appendUserMessage(query);
  const card = createAssistantCard();

  let rawThought = "";
  let rawAnswer = "";
  let toolIdx = 0;

  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        kb_id: state.activeKbId,
        session_id: state.sessionId,
        query,
        auto_approve: $("#chk-auto-approve").checked,
      }),
    });

    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const chunk of parts) {
        const line = chunk.trim();
        if (!line.startsWith("data:")) continue;
        const payloadStr = line.slice(5).trim();
        if (!payloadStr) continue;

        let evt;
        try {
          evt = JSON.parse(payloadStr);
        } catch (_) {
          continue;
        }

        const type = evt.type;
        const data = evt.data || {};

        if (type === "meta") {
          state.activeRequestId = data.request_id;
        } else if (type === "thought_delta") {
          rawThought += data.delta || "";
          card.thoughtDetails.classList.remove("hidden");
          card.thoughtBox.textContent = rawThought;
          scrollToBottom();
        } else if (type === "answer_delta") {
          rawAnswer += data.delta || "";
          card.answerEl.innerHTML = renderMarkdown(rawAnswer);
          scrollToBottom();
        } else if (type === "tool_call_start") {
          toolIdx += 1;
          card.toolDetails.classList.remove("hidden");
          card.toolCount.textContent = toolIdx;
          const item = document.createElement("div");
          item.className = "tool-item";
          item.dataset.toolName = data.tool_name || "";
          item.innerHTML = `
            <div class="tool-item-head">
              <span>[R${evt.round_index ?? 0}] <b>${escapeHtml(data.tool_name)}</b></span>
              <span class="badge badge-warn">执行中...</span>
            </div>
            <div class="tool-args">${escapeHtml(data.arguments_raw || "")}</div>
            <div class="tool-preview"></div>
          `;
          card.toolList.appendChild(item);
          scrollToBottom();
        } else if (type === "tool_result") {
          const items = card.toolList.querySelectorAll(".tool-item");
          const last = items[items.length - 1];
          if (last) {
            const badge = last.querySelector(".badge");
            badge.className = `badge ${data.success ? "badge-ok" : "badge-err"}`;
            badge.textContent = data.success ? `OK · ${data.duration_ms || 0}ms` : `ERR · ${data.duration_ms || 0}ms`;
            const previewEl = last.querySelector(".tool-preview");
            previewEl.textContent = data.error ? `Error: ${data.error}` : (data.output_preview || "");
          }
          scrollToBottom();
        } else if (type === "verify_result") {
          card.verifierBadge.classList.remove("hidden");
          if (data.passed) {
            card.verifierBadge.className = "badge badge-ok verifier-badge";
            card.verifierBadge.textContent = "Verifier: PASS";
          } else {
            card.verifierBadge.className = "badge badge-warn verifier-badge";
            card.verifierBadge.textContent = `Verifier: REVISE (${data.feedback || "修正引文"})`;
          }
        } else if (type === "summary") {
          const mode = (data.route_mode || "react_agent").toUpperCase();
          // Persist this assistant message's citation map for clickable [cN] / [dN] provenance.
          const citations = data.citations || {};
          card.citations = citations;
          citationsByCard.set(card.row, citations);
          card.routeBadge.textContent = `Route: ${mode}`;
          card.routeBadge.title = `${data.route_decided_by || ""}: ${data.route_reason || ""}`;
          if (data.final_answer && !rawAnswer) {
            card.answerEl.innerHTML = renderMarkdown(data.final_answer);
          }
          if (toolIdx > 0) {
            card.toolDetails.open = false;
          }
          const u = data.total_usage || {};
          state.sessionTokens += u.total_tokens || 0;
          state.sessionCached += u.cached_tokens || 0;
          updateTelemetry();
          const hitRate = u.prompt_tokens > 0 ? ((u.cached_tokens || 0) / u.prompt_tokens * 100).toFixed(1) : "0.0";
          card.footerEl.textContent = `Route: ${mode} | Rounds: ${data.rounds ?? 0} | Tokens: ${u.total_tokens ?? 0} (Cache: ${hitRate}%) | Latency: ${((data.latency_ms || 0) / 1000).toFixed(2)}s`;
        } else if (type === "error") {
          card.routeBadge.className = "badge badge-err route-badge";
          card.routeBadge.textContent = "ERROR";
          card.answerEl.innerHTML = `<p style="color:#fca5a5">执行出错：${escapeHtml(data.error || "Unknown error")}</p>`;
          card.footerEl.textContent = "请检查 API 配置或网络连接";
        }
      }
    }
  } catch (err) {
    card.routeBadge.className = "badge badge-err route-badge";
    card.routeBadge.textContent = "ERROR";
    card.answerEl.innerHTML = `<p style="color:#fca5a5">请求失败：${escapeHtml(err.message)}</p>`;
  } finally {
    state.isStreaming = false;
    state.activeRequestId = null;
    $("#btn-send-chat").disabled = false;
    $("#steer-bar").classList.add("hidden");
    $("#steer-input").value = "";
    scrollToBottom();
  }
}

// ---------------------------------------------------------------------------
// Event Wiring & Bootstrap
// ---------------------------------------------------------------------------

function bindEvents() {
  // Nav tabs
  $$(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  // Sidebar KB switch
  $("#sidebar-kb-select").addEventListener("change", async (e) => {
    state.activeKbId = e.target.value;
    renderSidebarKB();
    renderKBCards();
    await refreshActiveKbItems();
    await loadSessions();
    if ($("#view-governance").classList.contains("active")) await loadGovernance();
  });

  // Session actions
  $("#session-select").addEventListener("change", async (e) => {
    state.sessionId = e.target.value;
    await loadSessionHistory(state.sessionId);
  });

  $("#btn-new-session").addEventListener("click", async () => {
    state.sessionId = `web-${Date.now().toString(36).slice(-5)}`;
    await loadSessions();
    showToast(`已切换至新会话：${state.sessionId}`);
  });

  $("#btn-clear-session").addEventListener("click", async () => {
    if (!confirm(`确定清空会话「${state.sessionId}」的全部历史记录？`)) return;
    await apiFetch(`/api/kbs/${encodeURIComponent(state.activeKbId)}/sessions/${encodeURIComponent(state.sessionId)}`, {
      method: "DELETE",
    });
    await loadSessionHistory(state.sessionId);
    showToast("会话历史已清空", "ok");
  });

  // Starter prompts
  $$(".starter-btn").forEach((btn) => {
    btn.addEventListener("click", () => sendQuery(btn.dataset.prompt));
  });

  // Chat composer
  $("#btn-send-chat").addEventListener("click", () => sendQuery($("#chat-input").value));
  $("#chat-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendQuery($("#chat-input").value);
    }
  });

  // Mid-run Steer
  $("#btn-send-steer").addEventListener("click", async () => {
    const msg = $("#steer-input").value.trim();
    if (!msg || !state.activeRequestId) return;
    try {
      await apiFetch("/api/chat/steer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request_id: state.activeRequestId, message: msg }),
      });
      $("#steer-input").value = "";
      showToast("已注入纠偏指令，将在下一轮 ReAct 生效", "ok");
    } catch (err) {
      showToast(`纠偏失败: ${err.message}`, "err");
    }
  });

  // Create KB
  $("#create-kb-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const name = $("#new-kb-name").value.trim();
    const description = $("#new-kb-desc").value.trim();
    if (!name) return;
    try {
      const created = await apiFetch("/api/kbs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, description }),
      });
      $("#new-kb-name").value = "";
      $("#new-kb-desc").value = "";
      state.activeKbId = created.kb_id;
      showToast(`知识库「${created.name}」创建成功`, "ok");
      await loadKBs();
    } catch (err) {
      showToast(`创建失败: ${err.message}`, "err");
    }
  });

  // Import demo corpus
  $("#btn-import-demo").addEventListener("click", async () => {
    const btn = $("#btn-import-demo");
    btn.disabled = true;
    btn.textContent = "正在导入...";
    try {
      const res = await apiFetch(`/api/kbs/${encodeURIComponent(state.activeKbId)}/import-demo`, {
        method: "POST",
      });
      showToast(`导入完成：+${res.imported_docs} 篇文档，+${res.imported_datasets} 张数据表（共 ${res.total_chunks} 分块）`, "ok");
      await loadKBs();
    } catch (err) {
      showToast(`导入失败: ${err.message}`, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "一键导入内置论文与 CSV";
    }
  });

  // File dropzone
  const dz = $("#dropzone");
  const fileInput = $("#file-input");
  dz.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => handleFileUpload(fileInput.files));
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    handleFileUpload(e.dataTransfer.files);
  });

  // Paste Markdown note
  $("#btn-toggle-note").addEventListener("click", () => {
    $("#note-form").classList.toggle("hidden");
  });
  $("#btn-cancel-note").addEventListener("click", () => {
    $("#note-form").classList.add("hidden");
  });
  $("#note-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const title = $("#note-title").value.trim();
    const content = $("#note-content").value.trim();
    if (!title || !content) return;
    try {
      const res = await apiFetch(`/api/kbs/${encodeURIComponent(state.activeKbId)}/notes`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title, content }),
      });
      $("#note-title").value = "";
      $("#note-content").value = "";
      $("#note-form").classList.add("hidden");
      showToast(`笔记「${res.title}」已入库（${res.total_chunks} 分块）`, "ok");
      await loadKBs();
    } catch (err) {
      showToast(`入库失败: ${err.message}`, "err");
    }
  });

  // Config actions
  $("#btn-save-config").addEventListener("click", saveConfig);
  $("#btn-test-api").addEventListener("click", testApiConnection);
  $("#btn-toggle-key").addEventListener("click", () => {
    const inp = $("#cfg-api-key");
    const isPwd = inp.type === "password";
    inp.type = isPwd ? "text" : "password";
    $("#btn-toggle-key").textContent = isPwd ? "隐藏" : "显示";
  });

  // Citation chips -> reuse chunk modal for provenance
  $("#chat-messages").addEventListener("click", handleCitationClick);

  // Governance & Memory actions
  $("#btn-refresh-approvals").addEventListener("click", loadApprovals);
  $("#btn-refresh-memories").addEventListener("click", loadMemories);
  $("#btn-filter-memories").addEventListener("click", loadMemories);
  $("#gov-memory-user").addEventListener("change", loadMemories);
  $("#gov-approvals-list").addEventListener("click", (event) => {
    const approveBtn = event.target.closest("[data-approve-id]");
    const rejectBtn = event.target.closest("[data-reject-id]");
    if (approveBtn) {
      resolveApproval(approveBtn.dataset.approveId, true);
    } else if (rejectBtn) {
      resolveApproval(rejectBtn.dataset.rejectId, false);
    }
  });
  $("#gov-memories-list").addEventListener("click", (event) => {
    const confirmBtn = event.target.closest("[data-confirm-memory]");
    const rejectBtn = event.target.closest("[data-reject-memory]");
    if (confirmBtn) {
      updateMemoryStatus(confirmBtn.dataset.confirmMemory, "confirm");
    } else if (rejectBtn) {
      updateMemoryStatus(rejectBtn.dataset.rejectMemory, "reject");
    }
  });
  $("#gov-memory-form").addEventListener("submit", addMemoryFromForm);

  // Chunk modal close
  $("#chunk-modal-close").addEventListener("click", () => $("#chunk-modal").classList.add("hidden"));
  $("#chunk-modal-backdrop").addEventListener("click", () => $("#chunk-modal").classList.add("hidden"));
}

async function bootstrap() {
  bindEvents();
  try {
    await apiFetch("/api/health");
    $("#health-dot").classList.add("ok");
    $("#health-text").textContent = "后端服务在线";
  } catch (err) {
    $("#health-dot").classList.add("err");
    $("#health-text").textContent = "后端未连接";
    return;
  }
  await Promise.all([loadConfig(), loadKBs()]);
}

bootstrap();
