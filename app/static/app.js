"use strict";

// ---------- state & helpers ----------
const state = { token: sessionStorage.getItem("token"), me: null, view: "dashboard", patientId: null, taskId: null };
const $ = (sel) => document.querySelector(sel);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const can = (perm) => state.me?.permissions.includes(perm);
const fmtDate = (s) => (s ? new Date(s.endsWith("Z") || s.includes("+") ? s : s + "Z").toLocaleString() : "—");
const pill = (cls, text) => `<span class="pill ${cls}">${esc(text)}</span>`;
const TASK_LABELS = { summary: "Document summary", missing_info: "Missing-info check", admin_note: "Admin note draft" };

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.add("hidden"), 3500);
}

async function api(path, opts = {}) {
  const headers = { ...(opts.headers || {}) };
  if (state.token) headers.Authorization = `Bearer ${state.token}`;
  if (opts.json !== undefined) {
    headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(opts.json);
  }
  const res = await fetch(path, { ...opts, headers });
  if (res.status === 401 && state.token) { logout(); throw new Error("Session expired"); }
  const data = res.headers.get("content-type")?.includes("json") ? await res.json() : await res.text();
  if (!res.ok) throw new Error(typeof data === "object" ? (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail)) : data);
  return data;
}

// ---------- auth ----------
$("#login-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("#login-error").textContent = "";
  try {
    const data = await api("/api/auth/token", { method: "POST", body: new URLSearchParams(new FormData(e.target)) });
    state.token = data.access_token;
    sessionStorage.setItem("token", state.token);
    await boot();
  } catch (err) { $("#login-error").textContent = err.message; }
});

function logout() {
  state.token = null; state.me = null;
  sessionStorage.removeItem("token");
  $("#app-view").classList.add("hidden");
  $("#login-view").classList.remove("hidden");
}
$("#logout").addEventListener("click", logout);

const VIEWS = [
  { id: "dashboard", label: "Bottlenecks", perm: "rules:run", render: renderDashboard },
  { id: "patients", label: "Patients", perm: "patient:read", render: renderPatients },
  { id: "reviews", label: "Review queue", perm: "review:read", render: renderReviews },
  { id: "metrics", label: "Quality & feedback", perm: "metrics:read", render: renderMetrics },
  { id: "integrations", label: "Integrations", perm: "integration:run", render: renderIntegrations },
  { id: "audit", label: "Audit trail", perm: "audit:read", render: renderAudit },
];

async function boot() {
  if (!state.token) return logout();
  try { state.me = await api("/api/auth/me"); } catch { return logout(); }
  $("#login-view").classList.add("hidden");
  $("#app-view").classList.remove("hidden");
  $("#whoami").innerHTML = `<b>${esc(state.me.full_name)}</b> · ${esc(state.me.role)}${state.me.department_name ? " · " + esc(state.me.department_name) : " · all departments"}`;
  const views = VIEWS.filter((v) => can(v.perm));
  if (!views.some((v) => v.id === state.view)) state.view = views[0]?.id;
  $("#nav").innerHTML = views.map((v) => `<button data-view="${v.id}">${v.label}</button>`).join("");
  $("#nav").onclick = (e) => { if (e.target.dataset.view) go(e.target.dataset.view); };
  go(state.view);
}

function go(view, extra = {}) {
  Object.assign(state, { view }, extra);
  document.querySelectorAll("#nav button").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  $("#main").innerHTML = `<p class="muted">Loading…</p>`;
  VIEWS.find((v) => v.id === view).render().catch((err) => { $("#main").innerHTML = `<div class="card error">${esc(err.message)}</div>`; });
}

// ---------- dashboard ----------
async function renderDashboard() {
  const findings = await api("/api/rules/bottlenecks?window_days=14");
  const count = (s) => findings.filter((f) => f.severity === s).length;
  const appts = new Set(findings.map((f) => f.appointment_id)).size;
  $("#main").innerHTML = `
    <div class="stats">
      <div class="card stat"><div class="n">${count("high")}</div><div class="l">High-severity gaps</div></div>
      <div class="card stat"><div class="n">${count("medium")}</div><div class="l">Medium</div></div>
      <div class="card stat"><div class="n">${count("low")}</div><div class="l">Low</div></div>
      <div class="card stat"><div class="n">${appts}</div><div class="l">Appointments affected (14 days)</div></div>
    </div>
    <div class="card">
      <div class="row spread"><h2>Operational bottlenecks</h2>
        ${can("ai:run") ? `<button class="btn primary" id="scan">Scan &amp; queue AI readiness checks</button>` : ""}</div>
      <p class="muted">Deterministic rules engine over upcoming appointments. Queued AI checks land in the review queue as <b>PENDING_REVIEW</b>.</p>
      <div class="table-wrap"><table>
        <thead><tr><th>Severity</th><th>Patient</th><th>Issue</th><th>Suggested action</th><th>Owner</th><th>Due</th></tr></thead>
        <tbody>${findings.map((f) => `
          <tr class="clickable" data-pid="${f.patient_id}">
            <td>${pill("sev-" + f.severity, f.severity)}</td><td>${esc(f.patient_label)}</td>
            <td>${esc(f.message)}</td><td>${esc(f.suggested_action)}</td><td>${esc(f.owner_role)}</td>
            <td>${f.days_until != null ? `in ${esc(f.days_until)}d` : "—"}</td></tr>`).join("") ||
          `<tr><td colspan="6" class="muted">No bottlenecks in the window.</td></tr>`}</tbody>
      </table></div>
    </div>`;
  $("#scan")?.addEventListener("click", async (e) => {
    e.target.disabled = true;
    try {
      const r = await api("/api/rules/scan?window_days=14", { method: "POST" });
      toast(`${r.findings} findings · ${r.tasks_created.length} AI check(s) queued for review`);
    } catch (err) { toast(err.message); }
    e.target.disabled = false;
  });
  if (can("patient:read")) {
    $("#main tbody").onclick = (e) => { const tr = e.target.closest("tr[data-pid]"); if (tr) go("patients", { patientId: +tr.dataset.pid }); };
  }
}

// ---------- patients ----------
async function renderPatients() {
  const patients = await api("/api/patients");
  if (!state.patientId && patients.length) state.patientId = patients[0].id;
  $("#main").innerHTML = `
    <div class="grid cols-2">
      <div class="card"><h2>Patients</h2>
        <input id="pfilter" placeholder="Filter by name or MRN" style="width:100%;margin-bottom:10px">
        <div class="list" id="plist"></div></div>
      <div id="pdetail"></div>
    </div>`;
  const drawList = (q = "") => {
    $("#plist").innerHTML = patients
      .filter((p) => `${p.first_name} ${p.last_name} ${p.mrn}`.toLowerCase().includes(q.toLowerCase()))
      .map((p) => `<div class="list-item ${p.id === state.patientId ? "selected" : ""}" data-id="${p.id}">
        <div><b>${esc(p.last_name)}, ${esc(p.first_name)}</b></div><div class="sub">${esc(p.mrn)} · DOB ${esc(p.dob)}</div></div>`).join("") ||
      `<p class="muted">No patients.</p>`;
  };
  drawList();
  $("#pfilter").oninput = (e) => drawList(e.target.value);
  $("#plist").onclick = (e) => {
    const item = e.target.closest(".list-item");
    if (!item) return;
    state.patientId = +item.dataset.id;
    drawList($("#pfilter").value);
    renderPatientDetail();
  };
  if (state.patientId) await renderPatientDetail();
}

async function renderPatientDetail() {
  const pid = state.patientId;
  const [p, docs, tasks] = await Promise.all([
    api(`/api/patients/${pid}`),
    api(`/api/documents?patient_id=${pid}`),
    can("review:read") ? api(`/api/reviews?status=&patient_id=${pid}&limit=20`) : Promise.resolve([]),
  ]);
  const aiButtons = (apptId) => can("ai:run") ? Object.entries(TASK_LABELS).map(([k, label]) =>
    `<button class="btn small" data-run="${k}" data-appt="${apptId ?? ""}">${label}</button>`).join(" ") : "";
  const list = (arr) => (arr.length ? arr.map(esc).join(", ") : "—");
  $("#pdetail").innerHTML = `
    <div class="card">
      <div class="row spread"><h2>${esc(p.first_name)} ${esc(p.last_name)}</h2><span class="muted">${esc(p.mrn)}</span></div>
      <dl class="kv">
        <dt>DOB</dt><dd>${esc(p.dob)}</dd><dt>Phone</dt><dd>${esc(p.phone || "—")}</dd>
        <dt>Email</dt><dd>${esc(p.email || "—")}</dd><dt>Insurance</dt><dd>${esc(p.insurance_provider || "— missing —")} ${esc(p.insurance_member_id || "")}</dd>
      </dl>

      <div class="section"><h3>Appointments</h3>
        ${p.appointments.map((a) => `
          <div class="card" style="margin-bottom:10px">
            <div class="row spread"><b>${esc(a.appointment_type)}</b><span class="muted">${fmtDate(a.scheduled_at)}</span></div>
            <dl class="kv" style="margin:8px 0">
              <dt>Pre-auth</dt><dd>${a.requires_preauth ? pill(a.preauth_status === "approved" ? "st-APPROVED" : "sev-high", a.preauth_status) : "not required"}</dd>
              <dt>Referral</dt><dd>${a.requires_referral ? (a.referral_received ? "received" : pill("sev-medium", "missing")) : "not required"}</dd>
              <dt>Labs</dt><dd>required: ${list(a.required_labs)} · done: ${list(a.completed_labs)}</dd>
              <dt>Forms</dt><dd>required: ${list(a.required_forms)} · done: ${list(a.completed_forms)}</dd>
            </dl>
            <div class="row">${aiButtons(a.id)}
              ${can("patient:write") && a.requires_preauth && a.preauth_status !== "approved" ?
                `<button class="btn small ghost" data-preauth="${a.id}">Mark pre-auth approved</button>` : ""}</div>
          </div>`).join("") || `<p class="muted">No appointments.</p>`}
        ${can("ai:run") ? `<div class="row">Patient-level: ${aiButtons(null)}</div>` : ""}
      </div>

      <div class="section"><h3>Documents</h3>
        <table><thead><tr><th>File</th><th>Type</th><th>Status</th><th>PHI masked</th><th></th></tr></thead><tbody>
        ${docs.map((d) => `<tr><td>${esc(d.filename)}</td><td>${esc(d.doc_type)}</td><td>${pill("st-" + d.status, d.status)}</td>
          <td>${d.phi_entities_found}</td><td><button class="btn small" data-doc="${d.id}">View masked</button>
          ${can("phi:view") ? `<button class="btn small ghost" data-doc="${d.id}" data-reveal="1">View original</button>` : ""}</td></tr>`).join("") ||
          `<tr><td colspan="5" class="muted">No documents.</td></tr>`}
        </tbody></table>
        <div id="docview"></div>
        ${can("document:upload") ? `
          <form id="upload" class="row" style="margin-top:10px">
            <input type="file" name="file" accept=".txt,.md,.pdf,.csv,.json,.hl7" required>
            <select name="doc_type"><option>clinical_note</option><option>discharge_summary</option><option>referral</option>
              <option>lab_report</option><option>authorization</option><option>schedule</option></select>
            <button class="btn">Upload &amp; index</button></form>` : ""}
      </div>

      ${tasks.length ? `<div class="section"><h3>AI tasks for this patient</h3>
        <table><tbody>${tasks.map((t) => `<tr class="clickable" data-task="${t.id}"><td>#${t.id}</td><td>${TASK_LABELS[t.task_type]}</td>
          <td>${pill("st-" + t.status, t.status)}</td><td class="muted">${fmtDate(t.created_at)}</td></tr>`).join("")}</tbody></table></div>` : ""}
    </div>`;

  $("#pdetail").onclick = async (e) => {
    const t = e.target;
    if (t.dataset.run) {
      t.disabled = true;
      try {
        const task = await api("/api/ai/tasks", { method: "POST", json: {
          task_type: t.dataset.run, patient_id: pid, appointment_id: t.dataset.appt ? +t.dataset.appt : null } });
        toast(`Task #${task.id} queued → review queue (${task.status})`);
        setTimeout(renderPatientDetail, 800);
      } catch (err) { toast(err.message); t.disabled = false; }
    } else if (t.dataset.doc) {
      const d = await api(`/api/documents/${t.dataset.doc}${t.dataset.reveal ? "?reveal=true" : ""}`);
      $("#docview").innerHTML = `<div class="banner">${d.revealed ? "Original text (PHI visible — access logged)" : "De-identified text as stored in the vector index and sent to the LLM"}</div><pre>${esc(d.text)}</pre>`;
    } else if (t.dataset.preauth) {
      await api(`/api/appointments/${t.dataset.preauth}`, { method: "PATCH", json: { preauth_status: "approved" } });
      toast("Pre-authorization marked approved");
      renderPatientDetail();
    } else if (t.closest("tr[data-task]")) {
      go("reviews", { taskId: +t.closest("tr[data-task]").dataset.task, reviewStatus: "" });
    }
  };
  $("#upload")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const fd = new FormData(e.target);
    fd.append("patient_id", pid);
    try {
      const d = await api("/api/documents", { method: "POST", body: fd });
      toast(`Uploaded ${d.filename} (${d.status})`);
      setTimeout(renderPatientDetail, 800);
    } catch (err) { toast(err.message); }
  });
}

// ---------- review queue ----------
async function renderReviews() {
  const status = state.reviewStatus ?? "PENDING_REVIEW";
  const reveal = can("phi:view");
  const tasks = await api(`/api/reviews?status=${status}&reveal=${reveal}`);
  $("#main").innerHTML = `
    <div class="grid cols-2">
      <div class="card">
        <div class="row spread"><h2>Review queue</h2>
          <select id="status">${["PENDING_REVIEW", "APPROVED", "REJECTED", "FAILED", ""].map((s) =>
            `<option value="${s}" ${s === status ? "selected" : ""}>${s || "All"}</option>`).join("")}</select></div>
        <div class="list">${tasks.map((t) => `
          <div class="list-item ${t.id === state.taskId ? "selected" : ""}" data-id="${t.id}">
            <div class="row spread"><b>#${t.id} ${TASK_LABELS[t.task_type]}</b>${pill("st-" + t.status, t.status)}</div>
            <div class="sub">${esc(t.patient_label)} · ${fmtDate(t.created_at)}${t.guardrail_flags.length ? " · ⚠ flagged" : ""}</div>
          </div>`).join("") || `<p class="muted">Nothing here.</p>`}</div>
      </div>
      <div id="tdetail"><div class="card muted">Select a task to review.</div></div>
    </div>`;
  $("#status").onchange = (e) => go("reviews", { reviewStatus: e.target.value, taskId: null });
  $("#main .list").onclick = (e) => {
    const item = e.target.closest(".list-item");
    if (!item) return;
    state.taskId = +item.dataset.id;
    document.querySelectorAll("#main .list-item").forEach((el) => el.classList.toggle("selected", el === item));
    renderTaskDetail();
  };
  if (state.taskId) renderTaskDetail();
}

function renderOutput(type, o) {
  if (!o) return `<p class="muted">No output.</p>`;
  const ul = (arr) => (arr?.length ? `<ul>${arr.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : `<p class="muted">None</p>`);
  if (type === "summary") return `<h3>Summary</h3><p>${esc(o.summary)}</p><h3>Key points</h3>${ul(o.key_points)}<h3>Pending items</h3>${ul(o.pending_items)}<p class="muted">Sources: ${esc(o.sources.join(", "))}</p>`;
  if (type === "missing_info") return `<p>${o.ready_for_appointment ? pill("st-APPROVED", "Ready for appointment") : pill("sev-high", "Not ready")} ${esc(o.rationale)}</p>
    <table><thead><tr><th>Severity</th><th>Item</th><th>Action</th><th>Owner</th></tr></thead><tbody>${o.items.map((i) =>
      `<tr><td>${pill("sev-" + i.severity, i.severity)}</td><td><b>${esc(i.field)}</b><br>${esc(i.description)}</td><td>${esc(i.suggested_action)}</td><td>${esc(i.owner_role)}</td></tr>`).join("")}</tbody></table>`;
  return `<p><b>To:</b> ${esc(o.recipient_role)}<br><b>Subject:</b> ${esc(o.subject)}</p><p>${esc(o.body)}</p><h3>Action items</h3>${ul(o.action_items)}`;
}

async function renderTaskDetail() {
  const t = await api(`/api/reviews/${state.taskId}?reveal=${can("phi:view")}`);
  const output = t.final_output || t.ai_output;
  const decidable = t.status === "PENDING_REVIEW" && can("review:decide");
  const own = t.requested_by === state.me.id;
  $("#tdetail").innerHTML = `
    <div class="card">
      <div class="row spread"><h2>#${t.id} ${TASK_LABELS[t.task_type]}</h2>${pill("st-" + t.status, t.status)}</div>
      <p class="muted">${esc(t.patient_label)} · provider: ${esc(t.llm_provider || "—")} · ${t.revealed ? "identifiers re-inserted for your role" : "de-identified view"}</p>
      <div class="banner">AI-generated draft — non-diagnostic. Verify against source records before use.</div>
      ${t.guardrail_flags.length ? `<div class="flags"><b>Guardrail flags</b><ul>${t.guardrail_flags.map((f) => `<li>${esc(f)}</li>`).join("")}</ul></div>` : ""}
      ${t.error ? `<div class="flags"><b>Error:</b> ${esc(t.error)}</div>` : ""}
      <div class="output">${renderOutput(t.task_type, output)}</div>
      ${t.status === "APPROVED" || t.status === "REJECTED" ? `<p class="muted">Reviewed ${fmtDate(t.reviewed_at)} by user #${t.reviewer_id}
        ${t.was_modified ? ` · modified (similarity ${t.edit_similarity})` : ""}${t.review_comment ? ` · “${esc(t.review_comment)}”` : ""}</p>` : ""}

      ${decidable ? (own && state.me.role !== "admin" ? `<p class="muted">You requested this task — another reviewer must decide (separation of duties).</p>` : `
        <div class="section"><h3>Decision</h3>
          <details><summary>Edit output before approving</summary>
            <textarea id="edit">${esc(JSON.stringify(output, null, 2))}</textarea></details>
          <label style="margin-top:8px">Comment (required for rejection)<input id="comment" style="width:100%"></label>
          <div class="row" style="margin-top:10px">
            <button class="btn primary" data-act="approve">Approve</button>
            <button class="btn" data-act="modify">Approve with edits</button>
            <button class="btn danger" data-act="reject">Reject</button>
          </div></div>`) : ""}

      ${renderEvaluations(t.evaluations)}
      <details class="section"><summary>Exact prompt sent to the LLM (de-identified)</summary><pre>${esc(t.prompt_masked || "—")}</pre></details>
      <details><summary>Raw JSON</summary><pre>${esc(JSON.stringify(output, null, 2))}</pre></details>
    </div>`;
  $("#tdetail").querySelectorAll("[data-act]").forEach((b) => b.addEventListener("click", async () => {
    const body = { action: b.dataset.act, comment: $("#comment").value || null };
    if (body.action === "modify") {
      try { body.modified_output = JSON.parse($("#edit").value); } catch { return toast("Edited output is not valid JSON"); }
    }
    try {
      const r = await api(`/api/reviews/${t.id}/decision`, { method: "POST", json: body });
      toast(`Task #${t.id} → ${r.status}`);
      go("reviews", { taskId: t.id });
    } catch (err) { toast(err.message); }
  }));
}

// ---------- metrics ----------
const METRICS = [["faithfulness", "Faithfulness"], ["answer_relevancy", "Answer relevancy"],
  ["context_precision", "Context precision"], ["context_recall", "Context recall"], ["answer_correctness", "Answer correctness"]];
const score = (v) => (v == null ? `<span class="muted">—</span>` :
  pill(v >= 0.8 ? "st-APPROVED" : v >= 0.5 ? "sev-medium" : "sev-high", v.toFixed(2)));

function renderEvaluations(evals) {
  if (!evals?.length) return "";
  const last = evals[evals.length - 1].details || {};
  const bad = [...(last.unsupported_claims || []).map((c) => `Unsupported: ${c}`),
    ...(last.off_topic_claims || []).map((c) => `Off-topic: ${c}`)];
  return `<div class="section"><h3>Quality scores (RAGAS-style)</h3>
    <div class="table-wrap"><table><thead><tr><th>Stage</th><th>Judge</th>${METRICS.map(([, l]) => `<th>${l}</th>`).join("")}</tr></thead>
    <tbody>${evals.map((e) => `<tr><td>${esc(e.stage)}</td><td class="muted">${esc(e.evaluator)}</td>
      ${METRICS.map(([k]) => `<td>${score(e[k])}</td>`).join("")}</tr>`).join("")}</tbody></table></div>
    ${bad.length ? `<div class="flags"><b>Claims to check</b><ul>${bad.map((b) => `<li>${esc(b)}</li>`).join("")}</ul></div>` : ""}
  </div>`;
}

async function renderMetrics() {
  const [m, quality] = await Promise.all([api("/api/reviews/metrics"), api("/api/evaluations/summary")]);
  const pct = (v) => (v == null ? "—" : `${Math.round(v * 100)}%`);
  $("#main").innerHTML = `<div class="card"><h2>Human feedback loop</h2>
    <p class="muted">How reviewers treat AI drafts. Low acceptance or low edit similarity signals a prompt or retrieval problem worth fixing.</p>
    <div class="table-wrap"><table><thead><tr><th>Task type</th><th>Total</th><th>Pending</th><th>Approved as-is</th><th>Approved w/ edits</th>
      <th>Rejected</th><th>Failed</th><th>Guardrail-flagged</th><th>Acceptance</th><th>Rejection</th><th>Avg edit similarity</th></tr></thead>
    <tbody>${Object.entries(m).map(([k, s]) => `<tr><td><b>${TASK_LABELS[k]}</b></td><td>${s.total}</td><td>${s.pending}</td>
      <td>${s.approved_unmodified}</td><td>${s.modified}</td><td>${s.rejected}</td><td>${s.failed}</td><td>${s.flagged}</td>
      <td>${pct(s.acceptance_rate)}</td><td>${pct(s.rejection_rate)}</td><td>${s.avg_edit_similarity ?? "—"}</td></tr>`).join("")}</tbody></table></div></div>
    <div class="card section"><div class="row spread"><h2>RAG quality (RAGAS-style metrics)</h2>
      <div class="row">${can("eval:run") ? `<button class="btn" id="rescore">Re-score all</button>
        <button class="btn" id="dataset">Export dataset (JSONL)</button>` : ""}</div></div>
      <p class="muted"><b>Generation</b> scores each draft against what the model saw. <b>Review</b> re-scores approved tasks using the
        human-approved output as ground truth, which adds context recall and answer correctness. All scoring uses de-identified text.</p>
      <div class="table-wrap"><table><thead><tr><th>Task type</th><th>Stage</th><th>Tasks</th>${METRICS.map(([, l]) => `<th>${l}</th>`).join("")}</tr></thead>
      <tbody>${quality.map((q) => `<tr><td><b>${TASK_LABELS[q.task_type]}</b></td><td>${q.stage}</td><td>${q.evaluated_tasks}</td>
        ${METRICS.map(([k]) => `<td>${score(q[k])}</td>`).join("")}</tr>`).join("")}</tbody></table></div></div>`;
  $("#rescore")?.addEventListener("click", async (e) => {
    e.target.disabled = true;
    try { const r = await api("/api/evaluations/run", { method: "POST", json: {} }); toast(`Re-scored ${r.length} task(s)`); renderMetrics(); }
    catch (err) { toast(err.message); e.target.disabled = false; }
  });
  $("#dataset")?.addEventListener("click", async () => {
    try {
      const text = await api("/api/evaluations/dataset");
      const a = Object.assign(document.createElement("a"), {
        href: URL.createObjectURL(new Blob([text], { type: "application/x-ndjson" })), download: "ragas_dataset.jsonl" });
      a.click();
      URL.revokeObjectURL(a.href);
    } catch (err) { toast(err.message); }
  });
}

// ---------- integrations ----------
const HL7_EXAMPLE = [
  "MSH|^~\\&|EPIC|MAINHOSP|CLINOPS|CLINOPS|20260919090000||ADT^A04^ADT_A01|MSG0001|P|2.5.1",
  "PID|1||MRN-300501^^^MAINHOSP^MR||Herrera^Tomas^J||19670415|M|||18 Birch Road^^Springfield^IL^62701||^PRN^PH^^^555^4430192",
  "PV1|1|O|Cardiology^^^MAINHOSP",
  "IN1|1|PLAN01|BCBS01|BlueCross||||||||||||||||||||||||||||||||BCX-555100",
].join("\n");

async function renderIntegrations() {
  $("#main").innerHTML = `
    <div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(340px,1fr))">
      <div class="card"><h2>HL7 v2 message</h2>
        <p class="muted">ADT (A01/A04/A05/A08/A28/A31), SIU (S12–S15, S26), ORU^R01, MDM (T02…T10). Production feeds use the MLLP
          listener (<code>python -m scripts.mllp_listener</code>). Sample messages are in <code>samples/hl7</code>.</p>
        <textarea id="hl7">${esc(HL7_EXAMPLE)}</textarea>
        <div class="row" style="margin-top:8px"><button class="btn primary" id="send-hl7">Process message</button></div></div>
      <div class="card"><h2>FHIR R4</h2>
        <p class="muted">Paste a Bundle (Patient, Coverage, Appointment, ServiceRequest, DiagnosticReport, DocumentReference), e.g.
          <code>samples/fhir_bundle_cardiology.json</code>, or pull one patient from the configured server (<code>FHIR_BASE_URL</code>).</p>
        <textarea id="fhir" placeholder='{"resourceType": "Bundle", "type": "collection", "entry": [...]}'></textarea>
        <div class="row" style="margin-top:8px"><button class="btn primary" id="send-fhir">Import bundle</button>
          <input id="mrn" placeholder="MRN"><button class="btn" id="sync-fhir">Sync from FHIR server</button></div></div>
    </div>
    <div class="card section"><h3>Result</h3><pre id="int-result">—</pre></div>`;
  const show = (r) => { $("#int-result").textContent = JSON.stringify(r, null, 2); };
  const run = async (fn) => { try { show(await fn()); } catch (err) { show({ error: err.message }); } };
  $("#send-hl7").onclick = () => run(() => api("/api/integrations/hl7", { method: "POST", json: { message: $("#hl7").value } }));
  $("#send-fhir").onclick = () => run(() => {
    let bundle;
    try { bundle = JSON.parse($("#fhir").value); } catch { throw new Error("Bundle is not valid JSON"); }
    return api("/api/integrations/fhir/import", { method: "POST", json: bundle });
  });
  $("#sync-fhir").onclick = () => run(() => api("/api/integrations/fhir/sync", { method: "POST", json: { mrn: $("#mrn").value } }));
}

// ---------- audit ----------
async function renderAudit() {
  const [rows, chain] = await Promise.all([api("/api/audit?limit=300"), api("/api/audit/verify")]);
  $("#main").innerHTML = `<div class="card">
    <div class="row spread"><h2>Audit trail</h2>
      ${chain.valid ? pill("st-APPROVED", `Hash chain intact · ${chain.entries_checked} entries`) : pill("st-FAILED", `Chain broken at #${chain.first_invalid_id}`)}</div>
    <p class="muted">Append-only and hash-chained. Contains no unmasked PHI.</p>
    <div class="table-wrap"><table><thead><tr><th>#</th><th>Time</th><th>User</th><th>Action</th><th>Resource</th><th>Outcome</th><th>Details</th></tr></thead>
    <tbody>${rows.map((r) => `<tr><td>${r.id}</td><td class="muted">${fmtDate(r.timestamp)}</td><td>${esc(r.username || "—")}</td>
      <td><code>${esc(r.action)}</code></td><td>${esc(r.resource_type || "")}${r.resource_id ? " #" + esc(r.resource_id) : ""}</td>
      <td>${pill(r.outcome === "success" ? "st-APPROVED" : "st-FAILED", r.outcome)}</td>
      <td><code>${esc(JSON.stringify(r.details))}</code></td></tr>`).join("")}</tbody></table></div></div>`;
}

boot();
