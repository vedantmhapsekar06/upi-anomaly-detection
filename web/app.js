"use strict";
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

// Payee names come from uploaded files, so text is only ever set through
// textContent (never innerHTML).
function el(tag, attrs = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...kids.filter((k) => k !== null && k !== undefined));
  return node;
}
function svg(tag, attrs = {}, ...kids) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...kids);
  return node;
}

const num = (x, d = 0) => x.toLocaleString("en-IN", { maximumFractionDigits: d, minimumFractionDigits: d });
const rupees = (x) => "₹" + num(x);
const pct = (x, d = 0) => num(x * 100, d) + "%";
const day = (d) => d.toLocaleDateString("en-IN", { day: "numeric", month: "short", year: "numeric" });
const clock = (d) => d.toLocaleTimeString("en-IN", { hour: "numeric", minute: "2-digit" });
const stamp = (d, hasTime) => (hasTime ? `${day(d)}, ${clock(d)}` : day(d));

function tiles(target, list) {
  $(target).replaceChildren(...list.map(([label, value, sub]) =>
    el("div", { class: "tile" }, el("div", { class: "label" }, label), el("div", { class: "value" }, value),
      sub ? el("div", { class: "sub" }, sub) : null)));
}
function bars(target, rows, max = Math.max(...rows.map((r) => r.value))) {
  $(target).replaceChildren(...rows.map((r) => {
    const fill = el("div", { class: "fill" });
    fill.style.width = `${(r.value / max) * 100}%`;
    return el("div", { class: "barrow" }, el("div", { class: "names" }, el("span", {}, r.name), el("span", {}, r.text)),
      el("div", { class: "track" }, fill));
  }));
}
function table(target, head, rows, best = -1) {
  const cell = (tag, v, i) => el(tag, i ? { class: "n" } : {}, v);
  $(target).replaceChildren(el("thead", {}, el("tr", {}, ...head.map((h, i) => cell("th", h, i)))),
    el("tbody", {}, ...rows.map((r, j) => el("tr", j === best ? { class: "best" } : {}, ...r.map((v, i) => cell("td", v, i))))));
}

/* ---------- tabs and toggles ---------- */
const tabs = $$("[role=tab]");
function openTab(tab) {
  for (const t of tabs) {
    const on = t === tab;
    t.setAttribute("aria-selected", on);
    t.tabIndex = on ? 0 : -1;
    $("#" + t.getAttribute("aria-controls")).hidden = !on;
  }
}
tabs.forEach((t, i) => {
  t.addEventListener("click", () => openTab(t));
  t.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    const next = tabs[(i + 1) % tabs.length];
    openTab(next);
    next.focus();
  });
});
function toggle(attr, onChange) {
  const buttons = $$(`[data-${attr}]`);
  buttons.forEach((b) => b.addEventListener("click", () => {
    buttons.forEach((x) => x.setAttribute("aria-pressed", x === b));
    onChange(b.dataset[attr]);
  }));
}

/* ---------- checking a statement ---------- */
const state = { file: null, columns: null, password: "", level: "balanced", result: null, run: 0 };
const ROLES = { date: "Date", time: "Time", payee: "Who was paid", debit: "Money out",
  amount: "Amount (if in and out share a column)", type: "Debit/credit marker" };

function fail(text) {
  $("#message").textContent = text || "";
  $("#message").hidden = !text;
}
function choose(file) {
  if (!file) return;
  Object.assign(state, { file, columns: null, password: "" });
  $("#filename").textContent = file.name;
  $("#password").value = "";
  $("#pdf").hidden = !/\.pdf$/i.test(file.name);
  check();
}
async function check() {
  const run = ++state.run; // a newer request makes older answers irrelevant
  fail("");
  $("#busy").hidden = false;
  let body, ok = false;
  try {
    const opts = { name: state.file.name, sensitivity: state.level, columns: state.columns, password: state.password };
    const res = await fetch("/api/check", { method: "POST", body: state.file,
      headers: { "Content-Type": "application/octet-stream", "X-Options": encodeURIComponent(JSON.stringify(opts)) } });
    ok = res.ok;
    body = await res.json();
  } catch {
    body = { error: "Could not reach the server, or it failed on this file. Check that it is still running and try again." };
  }
  if (run !== state.run) return;
  $("#busy").hidden = true;
  $("#results").hidden = !ok;
  showColumns(body, ok);
  if (!ok) return fail(body.error || "Something went wrong.");
  state.result = body;
  show(body);
}
function showColumns(body, ok) {
  $("#columns").hidden = !body.columns;
  if (!body.columns) return;
  $("#columns").open = !ok;
  $("#column-form").replaceChildren(...Object.entries(ROLES).map(([role, label]) => {
    const select = el("select", { name: role }, el("option", { value: "" }, "(none)"),
      ...body.columns.map((c) => el("option", { value: c }, c)));
    select.value = (body.chosen && body.chosen[role]) || "";
    return el("label", {}, label, select);
  }), el("button", { class: "btn" }, "Use these columns"));
}

function show(r) {
  const s = r.summary;
  $("#period").textContent = `${day(new Date(s.first))} to ${day(new Date(s.last))}`;
  $("#notime").hidden = r.has_time;
  $("#skipped").hidden = !r.skipped;
  $("#skipped").textContent = `${r.skipped} payments were skipped because their date could not be read.`;
  tiles("#alert-tiles", [
    ["Payments checked", num(s.checked), `${s.learning} more used to learn your habits`],
    ["Suspicious", num(s.suspicious)],
    ["Unusual for you", num(s.unusual)],
    ["Value of flagged payments", rupees(s.flagged_value), `${pct(s.flagged_value / s.total)} of all spending`],
  ]);
  tiles("#spend-tiles", [
    ["Total spent", rupees(s.total), `${num(s.payments)} payments`],
    ["Average per day", rupees(s.per_day), `over ${num(s.days)} days`],
    ["Typical payment", rupees(s.median), "half are smaller, half larger"],
    ["Largest payment", rupees(s.largest.amount), s.largest.payee],
    ["People and shops paid", num(s.payees), `${num(s.paid_once)} paid only once`],
  ]);
  const month = (m) => new Date(m + "-01T00:00").toLocaleDateString("en-IN", { month: "long", year: "numeric" });
  bars("#monthly", s.monthly.map((m) => ({ name: month(m.month), value: m.total, text: `${rupees(m.total)}, ${num(m.count)} payment${m.count === 1 ? "" : "s"}` })));
  bars("#payees", s.top_payees.map((p) => ({ name: p.payee, value: p.total, text: `${rupees(p.total)}, ${num(p.count)} payment${p.count === 1 ? "" : "s"}` })));
  drawTimeline(r);

  const flagged = r.payments.filter((p) => p.reasons.length)
    .sort((a, b) => (b.status === "Suspicious") - (a.status === "Suspicious") || b.when.localeCompare(a.when));
  $("#flagged").replaceChildren(...(flagged.length ? flagged.map((p) =>
    el("article", { class: "pay" },
      el("div", {}, el("div", { class: "amount" }, rupees(p.amount)), el("div", {}, p.payee),
        el("div", { class: "muted" }, stamp(new Date(p.when), r.has_time))),
      el("ul", {}, ...p.reasons.map((x) => el("li", {}, x))),
      el("span", { class: `badge ${p.status.split(" ")[0]}` }, p.status)))
    : [el("p", { class: "note" }, "Nothing stood out.")]));

  table("#all", ["Paid to", "Date", "Amount", "Status", "Model score"], r.payments.map((p) =>
    [p.payee, stamp(new Date(p.when), r.has_time), rupees(p.amount), p.status, p.score === null ? "–" : num(p.score, 2)]));
}

/* ---------- timeline ---------- */
const MARKS = {
  Learning: { color: "#c3cad3", r: 3 }, Normal: { color: "#8fbbee", r: 3.5 },
  "Unusual for you": { color: "#f2a600", d: "M0-7L7 0L0 7L-7 0Z" },
  Suspicious: { color: "#c9282d", d: "M-6-3L-3-6L0-3L3-6L6-3L3 0L6 3L3 6L0 3L-3 6L-6 3L-3 0Z" },
};
function mark(status, x, y) {
  const m = MARKS[status];
  return m.d ? svg("path", { d: m.d, transform: `translate(${x} ${y})`, fill: m.color, stroke: "#fff" })
    : svg("circle", { cx: x, cy: y, r: m.r, fill: m.color, stroke: "#fff" });
}
$("#legend").append(...Object.keys(MARKS).map((k) =>
  el("span", {}, svg("svg", { width: 14, height: 14, "aria-hidden": "true" }, mark(k, 7, 7)), k)));

function drawTimeline(r) {
  const box = $("#timeline"), W = Math.max(320, box.clientWidth), H = 300, L = 62, R = 12, T = 12, B = 28;
  const times = r.payments.map((p) => +new Date(p.when)), t0 = Math.min(...times), t1 = Math.max(...times, t0 + 864e5);
  const logs = r.payments.map((p) => Math.log10(p.amount));
  const y0 = Math.floor(Math.min(...logs)), y1 = Math.max(y0 + 1, Math.ceil(Math.max(...logs)));
  const X = (t) => L + 8 + ((t - t0) / (t1 - t0)) * (W - L - R - 16);
  const Y = (v) => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "group", "aria-label": "Payments over time by amount, on a log scale. The table below lists them all." });
  for (let v = y0; v <= y1; v++) {
    root.append(svg("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: "#e9edf2" }),
      svg("text", { x: L - 8, y: Y(v) + 4, "text-anchor": "end" }, v < 0 ? "₹" + 10 ** v : rupees(10 ** v)));
  }
  const n = Math.max(2, Math.floor((W - L) / 130));
  for (let i = 0; i < n; i++) {
    const t = t0 + ((t1 - t0) * i) / (n - 1);
    root.append(svg("text", { x: X(t), y: H - 8, "text-anchor": i === 0 ? "start" : i === n - 1 ? "end" : "middle" },
      new Date(t).toLocaleDateString("en-IN", { day: "numeric", month: "short" })));
  }
  const order = Object.keys(MARKS); // flagged payments are drawn last, on top
  r.payments.map((p, i) => [p, i]).sort((a, b) => order.indexOf(a[0].status) - order.indexOf(b[0].status))
    .forEach(([p, i]) => {
      const x = X(times[i]), node = mark(p.status, x, Y(logs[i]));
      node.classList.add("hit");
      if (p.reasons.length) {
        node.setAttribute("tabindex", 0);
        node.setAttribute("role", "img");
        node.setAttribute("aria-label", `${rupees(p.amount)} to ${p.payee}, ${p.status}`);
      }
      const lines = [`${rupees(p.amount)} to ${p.payee}`, `${stamp(new Date(p.when), r.has_time)} · ${p.status}`, ...p.reasons];
      const on = () => tip(node, lines), off = () => ($("#tip").hidden = true);
      node.addEventListener("pointerenter", on);
      node.addEventListener("pointerleave", off);
      node.addEventListener("focus", on);
      node.addEventListener("blur", off);
      root.append(node);
    });
  box.replaceChildren(root);
}
function tip(node, lines) {
  const t = $("#tip"), b = node.getBoundingClientRect();
  t.replaceChildren(...lines.map((x, i) => el(i ? "div" : "b", {}, x)));
  t.hidden = false;
  t.style.left = Math.max(8, Math.min(b.left + 14, innerWidth - t.offsetWidth - 8)) + "px";
  t.style.top = (b.top - t.offsetHeight - 8 < 0 ? b.bottom + 8 : b.top - t.offsetHeight - 8) + "px";
}

function download() {
  const r = state.result;
  const cell = (v) => {
    let s = String(v ?? "");
    if (typeof v === "string" && /^[=+\-@\t\r]/.test(s)) s = "'" + s; // would run as a formula in Excel
    return `"${s.replace(/"/g, '""')}"`;
  };
  const rows = [["Date", "Paid to", "Amount", "Status", "Model score", "Reasons"],
    ...r.payments.map((p) => [r.has_time ? p.when.replace("T", " ") : p.when.slice(0, 10), p.payee, p.amount, p.status, p.score, p.reasons.join("; ")])];
  const url = URL.createObjectURL(new Blob(["\ufeff" + rows.map((x) => x.map(cell).join(",")).join("\r\n")], { type: "text/csv" }));
  el("a", { href: url, download: "upi_check.csv" }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

$("#file").addEventListener("change", (e) => { choose(e.target.files[0]); e.target.value = ""; });
$("#sample").addEventListener("click", async () => {
  try {
    const res = await fetch("/api/sample");
    if (!res.ok) throw new Error();
    choose(new File([await res.blob()], "sample_statement.csv"));
  } catch { fail("Could not load the sample. Check that the server is still running."); }
});
$("#pdf").addEventListener("submit", (e) => { e.preventDefault(); state.password = $("#password").value; check(); });
$("#column-form").addEventListener("submit", (e) => {
  e.preventDefault();
  state.columns = Object.fromEntries([...new FormData(e.target)].filter(([, v]) => v));
  check();
});
$("#download").addEventListener("click", download);
const drop = $("#drop");
for (const ev of ["dragover", "dragleave", "drop"]) drop.addEventListener(ev, (e) => {
  e.preventDefault();
  drop.classList.toggle("over", ev === "dragover");
  if (ev === "drop") choose(e.dataTransfer.files[0]);
});
toggle("level", (v) => { state.level = v; check(); });
let resizing;
addEventListener("resize", () => {
  clearTimeout(resizing);
  resizing = setTimeout(() => state.result && $("#timeline").clientWidth && drawTimeline(state.result), 150);
});

/* ---------- model numbers ---------- */
const view = { mode: "full", level: "balanced", data: null };
const METHOD = { lightgbm: "LightGBM (used here)", lightgbm_live: "LightGBM, past payments only", surprise: "Rarity checks (used here)", rules: "Hand-written rules",
  isolation_forest: "Isolation Forest", zscore: "Amount z-score" };
const KIND = { unusual_amount: "Unusual amount", odd_hour: "Odd hour", new_payee: "New payee", burst: "Burst of payments" };
const CONDITION = { test: "Main test", test_unseen_users: "Users it never saw", shifted_population: "Different kind of users",
  novel_attacks: "Attack types it never trained on" };

function showModel() {
  const d = view.data[view.mode], a = d.app[view.level];
  $("#model-intro").textContent = `Tested on ${num(d.payments)} later payments that were not used for training, of which ${num(a.anomalies)} (${pct(d.anomaly_rate, 1)}) were anomalies.`;
  tiles("#model-tiles", [
    ["Alerts that are real", pct(a.precision), "precision"],
    ["Anomalous payments caught", pct(a.recall), "recall"],
    ["Incidents caught", pct(a.episode_recall), "at least one payment flagged"],
    ["F1 score", num(a.f1, 2), "balance of precision and recall"],
    ["Alerts per user", num(a.alerts_per_user_month, 1), "a month"],
  ]);
  bars("#kinds", Object.entries(a.by_type).map(([k, v]) => ({ name: KIND[k], value: v, text: pct(v) })), 1);
  const normal = d.payments - a.anomalies, wrong = a.alerts - a.true_alerts;
  table("#confusion", ["", "Flagged", "Not flagged"], [
    ["Anomalous", num(a.true_alerts), num(a.anomalies - a.true_alerts)],
    ["Normal", num(wrong), num(normal - wrong)]]);
  $("#confusion").append(el("caption", { class: "muted", style: "caption-side:bottom;text-align:left;padding-top:12px" },
    `${pct(a.false_alarm_rate, 1)} of normal payments are flagged by mistake.`));
  $("#base").textContent = num(d.anomaly_rate, 2);
  const row = (name, m) => [name, num(m.pr_auc, 2), pct(m.precision), pct(m.recall), num(m.f1, 2)];
  const head = ["", "PR-AUC", "Precision", "Recall", "F1"];
  table("#methods", head, Object.keys(METHOD).map((k) => row(METHOD[k], d.methods[k])), 0);
  table("#conditions", head, Object.keys(CONDITION).map((k) => row(CONDITION[k], d.conditions[k])));
  $("#novel").textContent = `On attack types it never trained on, LightGBM alone catches ${pct(d.novel.lightgbm.episode_recall)} of incidents. ` +
    `With the rarity checks added, as in this app, ${pct(d.novel.app_both_layers.episode_recall)} are caught.`;
}
toggle("mode", (v) => { view.mode = v; showModel(); });
toggle("mlevel", (v) => { view.level = v; showModel(); });
fetch("/api/metrics").then((r) => r.json()).then((d) => { view.data = d; showModel(); })
  .catch(() => { $("#model-intro").textContent = "Could not load the numbers. Check that the server is still running."; });
