// CLARE demo front end. It calls the same API documented at /docs.
// State lives in S; the application object S.app is the single source of truth for the form and the JSON box.
"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const isNum = (x) => typeof x === "number" && isFinite(x);
const pct = (x, d = 1) => (isNum(x) ? (100 * x).toFixed(d) + "%" : "–");
const usd = (x, d = 0) => (isNum(x) ? (x < 0 ? "−$" : "$") + Math.abs(x).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }) : "–");
const rate2 = (x) => (isNum(x) ? x.toFixed(2) + "%" : "–");
const FICO_MAX = 850;
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

// ---------- field definitions ----------
const FULL = [
  { group: "Credit profile", items: [
    { key: "fico_range_low", label: "FICO score", short: "FICO", kind: "num", hint: (p) => `Low end of the reported range. Policy minimum ${p.min_fico}.` },
    { key: "revol_util", label: "Revolving utilisation (%)", short: "Utilisation", kind: "num", hint: () => "Share of card limits in use." },
    { key: "inq_last_6mths", label: "Credit enquiries, last 6 months", short: "Enquiries", kind: "num", hint: () => "Hard enquiries on the credit file." },
    { key: "earliest_cr_line", label: "Earliest credit line", short: "First credit line", kind: "date", hint: () => "Month and year, e.g. Aug-2003." },
  ] },
  { group: "Income and debt", items: [
    { key: "annual_inc", label: "Annual income ($)", short: "Income", kind: "money", hint: () => "Before tax." },
    { key: "dti", label: "Debt-to-income (%)", short: "DTI", kind: "num", hint: (p) => `Monthly debts ÷ income, excluding this loan. Must be below ${p.max_dti}%.` },
  ] },
  { group: "Loan and applicant", items: [
    { key: "loan_amnt", label: "Loan amount ($)", short: "Loan", kind: "money", hint: (p) => `${usd(p.min_amount)}–${usd(p.max_amount)} over 36 months.` },
    { key: "purpose", label: "Purpose", short: "Purpose", kind: "select", cat: "purpose" },
    { key: "home_ownership", label: "Home ownership", short: "Home", kind: "select", cat: "home_ownership" },
    { key: "emp_length", label: "Employment length", short: "Employment", kind: "select", cat: "emp_length", optional: true },
  ] },
];
const SHARED = [
  { group: "Rejected-applicant fields", items: [
    { key: "fico", label: "FICO score", short: "FICO", kind: "num", hint: (p) => `Policy minimum ${p.min_fico}.` },
    { key: "dti", label: "Debt-to-income (%)", short: "DTI", kind: "num", hint: (p) => `Must be below ${p.max_dti_shared}% on this route.` },
    { key: "loan_amnt", label: "Loan amount ($)", short: "Loan", kind: "money", hint: (p) => `${usd(p.min_amount)}–${usd(p.max_amount)} over 36 months.` },
    { key: "purpose_group", label: "Purpose", short: "Purpose", kind: "select", cat: "purpose" },
  ] },
];
const ITEMS = { full: FULL.flatMap((g) => g.items), shared: SHARED.flatMap((g) => g.items) };
const PREFIX = { full: "f-", shared: "s-" };
const LABELS = { fico_range_low: "FICO score", fico_range_high: "FICO score (high end)", annual_inc: "Annual income", dti: "Debt-to-income",
  loan_amnt: "Loan amount", revol_util: "Revolving utilisation", inq_last_6mths: "Credit enquiries", earliest_cr_line: "Earliest credit line",
  purpose: "Purpose", home_ownership: "Home ownership", emp_length: "Employment length", fico: "FICO score", purpose_group: "Purpose",
  term: "Term", application_type: "Application type", verification_status: "Income verification", rate: "Rate" };
const label = (f) => LABELS[f] || f.replaceAll("_", " ");
const PRETTY_CAT = (v) => (/^[A-Z]+$/.test(v) ? v[0] + v.slice(1).toLowerCase() : v.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase()));
const DECLINE_TEXT = { hard_rule: "Fails a policy rule", risk_limit: "Risk above the portfolio limit", unprofitable: "Not profitable at this price",
  no_price: "No rate under the cap covers the risk", stress: "Fails the reject-inference stress test" };

const WHATIF = {
  fico_range_low: { noun: "the FICO score", label: "FICO", axis: "FICO score (low end)", from: 600, to: 850, step: 10 },
  annual_inc: { noun: "income", label: "Income", axis: "Annual income", from: 10000, to: 250000, step: 10000, money: true },
  dti: { noun: "debt-to-income", label: "Debt-to-income", axis: "Debt-to-income (%)", from: 0, to: 48, step: 2 },
  loan_amnt: { noun: "the loan amount", label: "Loan amount", axis: "Loan amount", from: 1000, to: 38000, step: 1000, money: true },
  revol_util: { noun: "utilisation", label: "Utilisation", axis: "Revolving utilisation (%)", from: 0, to: 150, step: 5 },
  inq_last_6mths: { noun: "enquiries", label: "Enquiries", axis: "Credit enquiries, last 6 months", from: 0, to: 12, step: 1 },
};

const S = { examples: [], schema: null, policy: null, idx: 0, route: "full", app: {}, date: null, baseline: null, baselinePrice: null,
  clientErrors: new Set(), jsonError: false, timer: null, decideCtl: null, decideSeq: 0, whatCtl: null, whatSeq: 0,
  whatField: "fico_range_low", lastWhatIf: null, replay: null, changeFilter: "all" };

// ---------- tabs (click, arrow keys, #hash deep links) ----------
const TABS = $$(".tab");
function showTab(name, focus = false) {
  if (!TABS.some((t) => t.dataset.tab === name)) name = "decide";
  TABS.forEach((t) => { const on = t.dataset.tab === name; t.setAttribute("aria-selected", on); t.tabIndex = on ? 0 : -1; if (on && focus) t.focus(); });
  $$(".panel").forEach((p) => p.classList.toggle("active", p.id === name));
  try { history.replaceState(null, "", name === "decide" ? location.pathname : "#" + name); } catch (e) { /* file:// or sandbox */ }
  if (name === "replay") drawReplay();
  if (name === "about") drawAbout();
  requestAnimationFrame(() => $$(`#${name} .js-plotly-plot`).forEach((c) => Plotly.Plots.resize(c)));
}
TABS.forEach((t, i) => {
  t.addEventListener("click", () => showTab(t.dataset.tab));
  t.addEventListener("keydown", (e) => {
    const k = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: TABS.length - 1 }[e.key];
    if (k === undefined) return;
    e.preventDefault(); showTab(TABS[(k + TABS.length) % TABS.length].dataset.tab, true);
  });
});

// ---------- theme ----------
const darkQuery = matchMedia("(prefers-color-scheme: dark)");
const effectiveTheme = () => document.documentElement.dataset.theme || (darkQuery.matches ? "dark" : "light");
function syncThemeButton() { $("#theme").setAttribute("aria-label", effectiveTheme() === "dark" ? "Switch to light theme" : "Switch to dark theme"); }
$("#theme").addEventListener("click", () => {
  const next = effectiveTheme() === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("clare-theme", next); } catch (e) { /* storage blocked: theme lasts for this visit */ }
  syncThemeButton(); redrawCharts();
});
darkQuery.addEventListener("change", () => { if (!document.documentElement.dataset.theme) { syncThemeButton(); redrawCharts(); } });
function redrawCharts() { if (S.lastWhatIf) drawWhatIf(); if (S.replay) drawReplayCharts(); }

// ---------- chart styling ----------
const CFG = { displayModeBar: false, responsive: true };
function layout(extra = {}) {
  const ax = () => ({ gridcolor: css("--grid"), linecolor: css("--axis"), zeroline: false, tickfont: { color: css("--ink-3") },
    title: { font: { size: 12, color: css("--ink-2") } }, automargin: true });
  const base = {
    margin: { l: 50, r: 14, t: 36, b: 40 }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: "Inter, system-ui, sans-serif", size: 12, color: css("--ink-2") },
    hovermode: "x unified", showlegend: true, legend: { orientation: "h", y: 1.02, yanchor: "bottom", x: 0, font: { size: 12 } },
    hoverlabel: { bgcolor: css("--surface"), bordercolor: css("--border-strong"), font: { color: css("--ink"), family: "Inter, system-ui, sans-serif" } },
  };
  const out = Object.assign(base, extra);
  out.xaxis = Object.assign(ax(), extra.xaxis || {});
  out.yaxis = Object.assign(ax(), extra.yaxis || {});
  if (extra.xaxis?.title) out.xaxis.title = Object.assign(ax().title, typeof extra.xaxis.title === "string" ? { text: extra.xaxis.title } : extra.xaxis.title);
  if (extra.yaxis?.title) out.yaxis.title = Object.assign(ax().title, typeof extra.yaxis.title === "string" ? { text: extra.yaxis.title } : extra.yaxis.title);
  return out;
}
const chartTitle = (text) => ({ text, x: 0, xanchor: "left", y: 0.98, yanchor: "top", font: { size: 13, color: css("--ink"), family: "Inter, system-ui, sans-serif" } });
const line = (x, y, name, color, extra = {}) => Object.assign({ x, y, name, type: "scatter", mode: "lines", line: { color, width: 2.2 } }, extra);
const hline = (y, color, dash = "dot", width = 1) => ({ type: "line", xref: "paper", x0: 0, x1: 1, y0: y, y1: y, line: { color, width, dash }, layer: "below" });
const hlabel = (y, text, color) => ({ xref: "paper", x: 1, y, xanchor: "right", yanchor: "bottom", text, showarrow: false, font: { size: 11, color } });

// ---------- input helpers ----------
function parseNum(str) {
  const s = String(str ?? "").replace(/[,\s$%]/g, "");
  if (s === "") return { v: null };
  const n = Number(s);
  return isFinite(n) ? { v: n } : { err: "Enter a number" };
}
function normDate(s) {
  const m = /^([A-Za-z]{3})-(\d{4})$/.exec(s.trim());
  if (!m) return null;
  const mon = MONTHS.find((x) => x.toLowerCase() === m[1].toLowerCase());
  return mon ? `${mon}-${m[2]}` : null;
}
const fmtInput = (item, v) => (v == null ? "" : item.kind === "money" && isNum(+v) && v !== "" ? Number(v).toLocaleString("en-US") : String(v));
const sameVal = (a, b) => (a == null || a === "") && (b == null || b === "") ? true : isNum(a) && isNum(b) ? Math.abs(a - b) < 1e-9 : String(a) === String(b);
const inputOf = (key, route = S.route) => document.getElementById(PREFIX[route] + key);

function buildForms() {
  const build = (groups, route) => groups.map((g) => `
    <fieldset class="group"><legend>${g.group}</legend><div class="fields">${g.items.map((it) => {
      const id = PREFIX[route] + it.key;
      const ctrl = it.kind === "select"
        ? `<select id="${id}" aria-describedby="${id}-hint ${id}-err">${it.optional || route === "full" ? `<option value="">${it.optional ? "Not given" : "Missing"}</option>` : ""}${
            S.schema.categorical[it.cat].map((v) => `<option value="${esc(v)}">${esc(PRETTY_CAT(v))}</option>`).join("")}</select>`
        : `<input id="${id}" type="text" inputmode="${it.kind === "date" ? "text" : "decimal"}" ${it.kind === "date" ? 'placeholder="Aug-2003"' : ""} aria-describedby="${id}-hint ${id}-err">`;
      const hint = it.hint ? it.hint(S.policy) : "";
      return `<div class="field" data-key="${it.key}"><label for="${id}">${it.label}</label>${ctrl}<p class="hint" id="${id}-hint">${hint}</p><p class="field-error" id="${id}-err" hidden></p></div>`;
    }).join("")}</div></fieldset>`).join("");
  $("#full-fields").innerHTML = build(FULL, "full");
  $("#shared-fields").insertAdjacentHTML("beforeend", build(SHARED, "shared"));
  for (const route of ["full", "shared"]) {
    for (const it of ITEMS[route]) {
      const el = inputOf(it.key, route);
      el.addEventListener(it.kind === "select" ? "change" : "input", () => onFieldInput(it, el));
      if (it.kind === "money") el.addEventListener("blur", () => { if (!S.clientErrors.has(it.key)) el.value = fmtInput(it, S.app[it.key]); });
    }
  }
}

function setFieldError(key, msg, route = S.route) {
  const el = inputOf(key, route); if (!el) return false;
  const err = document.getElementById(el.id + "-err");
  el.setAttribute("aria-invalid", msg ? "true" : "false");
  err.textContent = msg || ""; err.hidden = !msg;
  return true;
}
function clearFieldErrors() { for (const r of ["full", "shared"]) ITEMS[r].forEach((it) => setFieldError(it.key, null, r)); }

function onFieldInput(it, el) {
  const key = it.key;
  if (it.kind === "num" || it.kind === "money") {
    const r = parseNum(el.value);
    if (r.err) { S.clientErrors.add(key); setFieldError(key, r.err); setLive("error", "Fix the highlighted field"); return; }
    S.app[key] = r.v;
  } else if (it.kind === "date") {
    const v = el.value.trim();
    if (v && !normDate(v)) { S.clientErrors.add(key); setFieldError(key, "Use month and year, e.g. Aug-2003"); setLive("error", "Fix the highlighted field"); return; }
    S.app[key] = v ? normDate(v) : null;
  } else {
    S.app[key] = el.value === "" ? null : el.value;
  }
  S.clientErrors.delete(key); setFieldError(key, null);
  if (key === "fico_range_low" && S.route === "full") {
    S.app.fico_range_high = S.app.fico_range_low == null ? null : Math.min(S.app.fico_range_low + 4, FICO_MAX);
  }
  syncJson(); markChanged();
  schedule(it.kind === "select" ? 0 : 350);
}

function fillForm() {
  for (const it of ITEMS[S.route]) {
    const el = inputOf(it.key);
    if (it.kind === "select") {
      const v = S.app[it.key] ?? "";
      el.value = v;
      if (el.value !== String(v)) {   // a value the list doesn't have (e.g. typed into the JSON): show it so the server can flag it
        el.insertAdjacentHTML("beforeend", `<option value="${esc(v)}">${esc(v)}</option>`); el.value = v;
      }
    } else el.value = fmtInput(it, S.app[it.key]);
  }
}
function syncJson(force = false) { const j = $("#json"); if (force || document.activeElement !== j) j.value = JSON.stringify(S.app, null, 2); }

$("#json").addEventListener("input", () => {
  let obj;
  try { obj = JSON.parse($("#json").value); } catch (e) { obj = undefined; }
  const bad = !obj || typeof obj !== "object" || Array.isArray(obj);
  S.jsonError = bad;
  $("#json").setAttribute("aria-invalid", bad);
  $("#json-error").hidden = !bad; $("#json-error").textContent = bad ? "This isn't valid JSON yet: fix it to update the decision." : "";
  if (bad) { setLive("error", "Fix the JSON"); return; }
  S.app = obj; S.clientErrors.clear(); clearFieldErrors(); fillForm(); markChanged(); schedule(500);
});
$("#json").addEventListener("blur", () => { if (!S.jsonError) syncJson(true); });

// ---------- changes vs the example ----------
const preset = () => S.examples[S.idx].application;
function diffs() {
  const p = preset(), shown = ITEMS[S.route].map((it) => it.key);
  const list = ITEMS[S.route].filter((it) => !sameVal(S.app[it.key], p[it.key]))
    .map((it) => ({ it, from: p[it.key], to: S.app[it.key] }));
  const keys = new Set([...Object.keys(p), ...Object.keys(S.app)]);
  const other = [...keys].filter((k) => !shown.includes(k) && k !== "fico_range_high" && !sameVal(S.app[k], p[k])).length
    + (!sameVal(S.app.fico_range_high, p.fico_range_high) && !list.some((d) => d.it.key === "fico_range_low") ? 1 : 0);
  return { list, other };
}
function markChanged() {
  const d = diffs();
  ITEMS[S.route].forEach((it) => inputOf(it.key).closest(".field").classList.toggle("changed", d.list.some((x) => x.it.key === it.key)));
  $("#reset").disabled = !d.list.length && !d.other;
}
const showVal = (it, v) => (v == null || v === "" ? "blank" : it.kind === "money" ? usd(+v) : it.kind === "select" ? PRETTY_CAT(String(v)) : String(v));

// ---------- pricing controls ----------
const givenMode = () => S.route === "full" && $("input[name=price]:checked").value === "given";
function readPrice() {
  if (!givenMode()) return { rate: null, label: "engine" };
  const r = parseNum($("#given-rate").value), p = S.policy;
  const err = r.err || (r.v == null ? "Enter a rate" : r.v < p.min_rate || r.v > p.max_rate ? `Enter a rate between ${p.min_rate}% and ${p.max_rate}% (e.g. 12.39)` : null);
  $("#given-rate").setAttribute("aria-invalid", !!err);
  $("#given-rate-error").textContent = err || ""; $("#given-rate-error").hidden = !err;
  return err ? { err } : { rate: r.v, label: "given " + r.v.toFixed(2) };
}
$$("input[name=price]").forEach((r) => r.addEventListener("change", () => { $("#given-wrap").hidden = !givenMode(); schedule(0); }));
$("#given-rate").addEventListener("input", () => schedule(400));
$("#counteroffer").addEventListener("change", () => schedule(0));
$("#example").addEventListener("change", () => load(+$("#example").value));
$("#reset").addEventListener("click", () => load(S.idx));
$("#form").addEventListener("submit", (e) => { e.preventDefault(); decide(); });

function schedule(ms) { clearTimeout(S.timer); S.timer = setTimeout(decide, ms); }
function setLive(kind, text) {
  const l = $("#live"); l.className = "live " + (kind === "ok" ? "" : kind); $(".live-text", l).textContent = text;
}
function setBusy(on) {
  $("#result").setAttribute("aria-busy", on); $("#decide-btn").classList.toggle("busy", on);
  if (on) setLive("busy", "Updating…");
}

// ---------- load an example ----------
function load(i) {
  S.idx = i; const ex = S.examples[i];
  S.route = ex.route; S.app = structuredClone(ex.application); S.date = ex.application_date; S.baseline = null;
  S.clientErrors.clear(); S.jsonError = false; $("#json-error").hidden = true; $("#json").removeAttribute("aria-invalid");
  const shared = S.route === "shared";
  $("#full-fields").hidden = shared; $("#json-box").hidden = shared; $("#shared-fields").hidden = !shared;
  $$("input[name=price]").forEach((r) => (r.disabled = shared));
  $("#given-wrap").hidden = !givenMode();
  $("#whatif-fields").hidden = shared;
  clearFieldErrors(); fillForm(); syncJson(true); markChanged();
  if (+$("#example").value !== i) $("#example").value = String(i);
  decide();
}

// ---------- decide ----------
function normalizeDetail(detail) {
  if (Array.isArray(detail)) return detail.map((d) => (typeof d === "string" ? d : d && d.msg ? `${(d.loc || []).slice(1).join(".") || "request"}: ${d.msg}` : JSON.stringify(d)));
  return [typeof detail === "string" ? detail : "The service returned an unexpected error."];
}
function pretty(msg) {
  return msg
    .replace(/^missing fields: \[(.*)\]$/, (_, l) => "Missing fields: " + l.replace(/'/g, "").split(", ").map(label).join(", "))
    .replace(/^([a-z_0-9]+)=(\S+) is outside the valid range \[([^,]+), ([^\]]+)\]$/, (_, f, v, lo, hi) => `${label(f)} ${v} is outside the valid range ${lo}–${hi}`)
    .replace(/^([a-z_0-9]+) is required$/, (_, f) => `${label(f)} is required`)
    .replace(/^([a-z_0-9]+) must look like 'Aug-2003', got (.*)$/, (_, f, v) => `${label(f)} must look like Aug-2003 (got ${v})`)
    .replace(/^([a-z_0-9]+) is after the application date$/, (_, f) => `${label(f)} is after the application date (${S.date})`)
    .replace(/^([a-z_0-9]+) must be a number, got (.*)$/, (_, f, v) => `${label(f)} must be a number (got ${v})`)
    .replace(/^([a-z_0-9]+)=(.*) is not one of .*$/, (_, f, v) => `${label(f)} ${v} is not an allowed value`)
    .replace(/^fico_range_low is above fico_range_high$/, "FICO score: the low end is above the high end");
}
function fieldOfProblem(msg) {
  const m = /^([a-z_0-9]+)/.exec(msg); if (!m) return null;
  return m[1] === "fico_range_high" ? "fico_range_low" : m[1];
}

async function decide() {
  clearTimeout(S.timer);
  if (S.clientErrors.size || S.jsonError) { setLive("error", S.jsonError ? "Fix the JSON" : "Fix the highlighted field"); return; }
  const price = readPrice();
  if (price.err) { setLive("error", "Fix the rate"); return; }
  const body = { application: S.app, route: S.route, application_date: S.date, counteroffer: $("#counteroffer").checked, rate: price.rate };
  S.decideCtl?.abort();
  const ctl = (S.decideCtl = new AbortController()), seq = ++S.decideSeq;
  setBusy(true);
  let r, out;
  try {
    r = await fetch("/v1/decide", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: ctl.signal });
    out = await r.json().catch(() => ({ detail: `The service answered ${r.status} without details.` }));
  } catch (e) {
    if (e.name === "AbortError" || seq !== S.decideSeq) return;
    setBusy(false); renderProblems(["Couldn't reach the decision service. Check your connection and try again."], "Service unavailable");
    whatIfEmpty("The what-if needs the decision service."); return;
  }
  if (seq !== S.decideSeq) return;           // a newer request is on its way: drop this answer
  setBusy(false);
  clearFieldErrors();
  if (!r.ok) {
    const problems = r.status === 429 ? ["Too many requests: the public demo allows 60 a minute. Try again shortly."] : normalizeDetail(out.detail);
    problems.forEach((p) => { const f = fieldOfProblem(p); if (f) setFieldError(f, pretty(p)); });
    renderProblems(problems.map(pretty), r.status === 422 ? "Can't decide this application yet" : "Something went wrong", out.request_id);
    whatIfEmpty("Fix the application to see the what-if.");
    return;
  }
  if (!S.baseline) { S.baseline = out; S.baselinePrice = price.label; }
  renderResult(out, price);
  setLive("ok", "Live");
  if (S.route === "full") whatIf(price.rate);
  else whatIfEmpty("The what-if varies fields of a full application. The rejected-applicant route has only 4 fields: change them on the left to see the decision move.");
}

// ---------- result ----------
const ICON = {
  approve: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m5 12.5 4.5 4.5L19 7.5"/></svg>',
  decline: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg>',
  error: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 8v5M12 16.5h.01"/><path d="M10.3 3.9 2.4 17.6A2 2 0 0 0 4.1 20.6h15.8a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/></svg>',
};
function pdCeiling() {
  const p = S.policy;
  if (S.route === "shared") return p.reject_pd_max;
  return givenMode() ? p.pd_max_given_rate : p.pd_max_risk_based;
}
function delta(cur, base, kind, upIs) {
  if (!S.baseline || S.baseline === S.lastOut) return "";
  if (!isNum(cur) || !isNum(base)) return "";
  const d = cur - base, tiny = kind === "pts" ? Math.abs(d) < 0.0005 : kind === "rate" ? Math.abs(d) < 0.005 : Math.abs(d) < 0.5;
  if (tiny) return `<div class="d">same as the example</div>`;
  const arrow = d > 0 ? "▲" : "▼";
  const txt = kind === "pts" ? `${(Math.abs(d) * 100).toFixed(1)} pts` : kind === "rate" ? `${Math.abs(d).toFixed(2)} pts` : usd(Math.abs(d));
  const cls = upIs ? (d > 0 ? `up-${upIs}` : `down-${upIs === "bad" ? "good" : "bad"}`) : "";
  return `<div class="d ${cls}">${arrow} ${txt} vs example</div>`;
}
function renderResult(o, price) {
  S.lastOut = o;
  const ok = o.decision === "approve", b = S.baseline;
  const pricing = price.rate == null ? (S.route === "shared" ? "engine's price (rejected-applicant route)" : "engine's risk-based price") : `given rate ${price.rate.toFixed(2)}%`;
  let main, sub;
  if (ok) {
    main = `${usd(o.amount_offered)} at ${rate2(o.rate)}`;
    sub = `${usd(o.monthly_payment)} a month for 36 months · ${pricing}`;
  } else {
    main = DECLINE_TEXT[o.decline_type] || "Declined";
    sub = o.decline_type === "hard_rule" ? `Requested ${usd(o.amount_requested)} · ${esc(o.reasons[0] || "")}`
      : `Requested ${usd(o.amount_requested)} · PD ${pct(o.pd)} at ${rate2(o.rate)} · ${pricing}`;
  }
  const d = diffs(), priceChanged = S.baselinePrice !== price.label;
  const chips = [...d.list.map((x) => `<span class="chip">${x.it.short} <b>${esc(showVal(x.it, x.from))} → ${esc(showVal(x.it, x.to))}</b></span>`),
    ...(d.other ? [`<span class="chip"><b>${d.other}</b> other field${d.other > 1 ? "s" : ""} (JSON)</span>`] : []),
    ...(priceChanged ? [`<span class="chip">Price <b>${price.rate == null ? "engine's" : rate2(price.rate)}</b></span>`] : [])];
  const changed = chips.length > 0;
  const showDelta = (html) => (changed ? html : "");
  const ceil = pdCeiling(), scale = 0.5;
  const meter = isNum(o.pd) ? `<div class="meter" aria-hidden="true"><i class="${ceil < 1 && o.pd > ceil ? "over" : ""}" style="width:${Math.min(o.pd / scale, 1) * 100}%"></i>${ceil < 1 ? `<b style="left:${Math.min(ceil / scale, 1) * 100}%"></b>` : ""}</div>
      <div class="meter-cap">${ceil < 1 ? `Ceiling ${pct(ceil, ceil < 0.2 ? 1 : 0)}` : "No PD ceiling at a given rate"}</div>` : `<div class="meter-cap">Not scored: a policy rule decides first</div>`;
  const co = o.counteroffer, notice = o.adverse_action_notice;
  const explain = S.route === "full" && price.rate == null && o.decline_type !== "hard_rule";
  $("#result").innerHTML = `<div class="result-body">
    <div class="hero ${ok ? "approve" : "decline"}">
      <div class="hero-icon">${ICON[ok ? "approve" : "decline"]}</div>
      <div><div class="hero-label">${ok ? "Approved" : "Declined"}</div><div class="hero-main">${main}</div><div class="hero-sub">${sub}</div></div>
    </div>
    ${changed ? `<div class="result-section"><div class="changes-row"><span class="lbl">Changed from the example:</span>${chips.join("")}</div></div>` : ""}
    <div class="result-section">
      <div class="metrics">
        <div class="metric"><div class="k">Probability of default</div><div class="v">${pct(o.pd)}</div>${showDelta(delta(o.pd, b.pd, "pts", "bad"))}${meter}</div>
        <div class="metric"><div class="k">Rate</div><div class="v">${rate2(o.rate)}</div>${showDelta(delta(o.rate, b.rate, "rate", null))}</div>
        <div class="metric"><div class="k">Expected loss</div><div class="v">${usd(o.el)}</div>${showDelta(delta(o.el, b.el, "usd", "bad"))}</div>
        <div class="metric"><div class="k">Expected NPV to lender</div><div class="v">${usd(o.e_npv)}</div>${showDelta(delta(o.e_npv, b.e_npv, "usd", "good"))}</div>
      </div>
      ${explain ? `<details class="explain"><summary>Why does expected NPV hardly change when I edit the inputs?</summary>
        <p>At the engine's price, every approved loan is priced at the lowest rate that earns the ${(100 * S.policy.hurdle).toFixed(2)}% hurdle return, so extra risk raises the PD and the rate, not the lender's NPV (which mostly follows the loan amount). The decision flips at a policy rule (FICO ≥ ${S.policy.min_fico}, DTI below ${S.policy.max_dti}%, ${usd(S.policy.min_amount)}–${usd(S.policy.max_amount)}) or when PD passes the ${pct(S.policy.pd_max_risk_based, 0)} ceiling. Choose <b>A given rate</b> to fix the price and see NPV absorb the risk.</p></details>` : ""}
    </div>
    ${o.reasons.length ? `<div class="result-section"><h3>${ok ? "Notes" : "Principal reasons"}</h3><ol class="reasons">${o.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ol></div>` : ""}
    ${co ? `<div class="result-section"><h3>Counteroffer</h3><div class="offer"><div><div class="big">${usd(co.amount)} at ${rate2(co.rate)}</div>
      <div class="hint">${usd(co.monthly_payment)} a month · expected NPV ${usd(co.e_npv)}</div></div></div><p class="hint" style="margin-top:8px">${esc(co.note)}</p></div>` : ""}
    ${notice ? `<div class="result-section"><details><summary>Adverse action notice (illustrative)</summary><div class="notice">
      <p><b>${esc(notice.action)}</b> · ${esc(notice.date)}</p>
      <p>Principal reasons: ${esc(notice.principal_reasons.join("; ") || "–")}</p>
      ${notice.credit_score_disclosure ? `<p>Credit score used: ${esc(notice.credit_score_disclosure.score)} (range 300–850). Key factors: ${esc(notice.credit_score_disclosure.key_factors.join("; ") || "–")}.</p>` : ""}
      <p>${esc(notice.your_rights)}</p><p>${esc(notice.ecoa_notice)}</p><p class="hint">${esc(notice.disclaimer)}</p></div></details></div>` : ""}
    <div class="result-section meta">Request ${esc(o.request_id)} · ${o.latency_ms.toFixed(1)} ms · model ${esc(o.model_versions.stage1_model)}</div>
  </div>`;
}
function renderProblems(problems, title, rid) {
  $("#result").innerHTML = `<div class="result-body">
    <div class="hero error"><div class="hero-icon">${ICON.error}</div>
      <div><div class="hero-label">Needs attention</div><div class="hero-main">${esc(title)}</div><div class="hero-sub">No decision yet: the previous result is cleared so it can't be mistaken for this one.</div></div></div>
    <div class="result-section"><h3>What to fix</h3><ul class="problems">${problems.map((p) => `<li>${esc(p)}</li>`).join("")}</ul></div>
    ${rid ? `<div class="result-section meta">Request ${esc(rid)}</div>` : ""}</div>`;
  setLive("error", "Needs fixing");
}

// ---------- what-if ----------
function buildWhatIfChips() {
  $("#whatif-fields").innerHTML = Object.entries(WHATIF).filter(([k]) => S.policy.sensitivity_fields.includes(k))
    .map(([k, w]) => `<button type="button" role="radio" data-field="${k}" aria-checked="${k === S.whatField}">${w.label}</button>`).join("");
  $$("#whatif-fields button").forEach((btn) => btn.addEventListener("click", () => {
    S.whatField = btn.dataset.field;
    $$("#whatif-fields button").forEach((x) => x.setAttribute("aria-checked", x === btn));
    if (S.lastOut && S.route === "full" && !S.clientErrors.size) whatIf(readPrice().rate ?? null);
  }));
}
function whatIfValues(field) {
  const w = WHATIF[field], vals = [];
  for (let v = w.from; v <= w.to + 1e-9; v += w.step) vals.push(+v.toFixed(4));
  const cur = S.app[field];
  if (isNum(cur) && !vals.some((v) => Math.abs(v - cur) < 1e-9)) vals.push(cur);
  return vals.sort((a, b) => a - b).slice(0, 60);
}
function whatIfEmpty(msg) {
  S.whatCtl?.abort(); S.lastWhatIf = null;
  $("#whatif-body").hidden = true; $("#whatif-empty").hidden = false; $("#whatif-empty").textContent = msg;
  $("#whatif-note").hidden = true;
  Plotly.purge("whatif-pd"); Plotly.purge("whatif-2");
}
async function whatIf(rate) {
  const field = S.whatField, values = whatIfValues(field);
  S.whatCtl?.abort();
  const ctl = (S.whatCtl = new AbortController()), seq = ++S.whatSeq;
  let r, out;
  try {
    r = await fetch("/v1/sensitivity", { method: "POST", headers: { "Content-Type": "application/json" }, signal: ctl.signal,
      body: JSON.stringify({ application: S.app, field, values, rate, application_date: S.date }) });
    out = await r.json();
  } catch (e) { if (e.name !== "AbortError" && seq === S.whatSeq) whatIfEmpty("Couldn't load the what-if."); return; }
  if (seq !== S.whatSeq) return;
  if (!r.ok) return whatIfEmpty(normalizeDetail(out.detail).map(pretty).join(" "));
  S.lastWhatIf = { out, rate, field, current: S.app[field] };
  $("#whatif-body").hidden = false; $("#whatif-empty").hidden = true; $("#whatif-note").hidden = false;
  $("#whatif-note").textContent = `Same application, ${WHATIF[field].noun} varied, everything else held fixed${rate == null ? ", priced by the engine" : `, priced at the given ${rate.toFixed(2)}%`}.`;
  drawWhatIf();
}
function drawWhatIf() {
  const { out, rate, field, current } = S.lastWhatIf, w = WHATIF[field];
  const pts = out.points.filter((p) => p.decision !== "invalid");
  const x = pts.map((p) => p.value);
  const rule = pts.map((p) => p.decision === "decline" && p.decline_type === "hard_rule");
  // Shaded bands where a policy rule declines (no PD is computed there).
  const shapes = [], ann = [];
  for (let i = 0; i < pts.length; i++) {
    if (!rule[i] || (i > 0 && rule[i - 1])) continue;
    let j = i; while (j + 1 < pts.length && rule[j + 1]) j++;
    const x0 = i > 0 ? (x[i - 1] + x[i]) / 2 : x[i], x1 = j < pts.length - 1 ? (x[j] + x[j + 1]) / 2 : x[j];
    shapes.push({ type: "rect", xref: "x", yref: "paper", x0, x1, y0: 0, y1: 1, fillcolor: css("--sunken"), line: { width: 0 }, layer: "below" });
    ann.push({ xref: "x", yref: "paper", x: (x0 + x1) / 2, y: 0.02, yanchor: "bottom", text: "policy<br>rule", showarrow: false, font: { size: 10.5, color: css("--ink-3") } });
  }
  const curLine = isNum(current) ? [{ type: "line", xref: "x", yref: "paper", x0: current, x1: current, y0: 0, y1: 1, line: { color: css("--ink-2"), width: 1.4, dash: "dot" } }] : [];
  const colors = pts.map((p) => (p.decision === "approve" ? css("--s1") : css("--bad")));
  const sym = pts.map((p) => (p.decision === "approve" ? "circle" : "x-thin-open"));
  const fmtX = w.money ? "$,.0f" : field === "fico_range_low" || field === "inq_last_6mths" ? ".0f" : ".1f";
  const trace = (y, name, yfmt) => [{ x, y, type: "scatter", mode: "lines+markers", name, connectgaps: false,
    line: { color: css("--s1"), width: 2.2, shape: "linear" },
    marker: { size: pts.map((p) => (p.decision === "approve" ? 7 : 10)), symbol: sym, color: colors, line: { color: colors, width: 2 } },
    customdata: pts.map((p) => (p.decision === "approve" ? "approved" : `declined (${(p.decline_type || "").replaceAll("_", " ")})`)),
    hovertemplate: `${w.axis} %{x:${fmtX}}<br>${name} %{y:${yfmt}}<br>%{customdata}<extra></extra>` }];
  const xaxis = { title: w.axis, ...(w.money ? { tickprefix: "$", tickformat: "~s" } : {}) };
  const base = (title, yaxis, extraShapes = [], extraAnn = []) => layout({ showlegend: false, hovermode: "closest", margin: { l: 48, r: 12, t: 34, b: 44 },
    title: chartTitle(title), xaxis, yaxis, shapes: [...shapes, ...curLine, ...extraShapes], annotations: [...ann, ...extraAnn] });

  const ceil = out.pd_ceiling, pdMax = Math.max(...pts.map((p) => p.pd ?? 0), ceil < 1 ? ceil : 0);
  const ceilShapes = ceil < 1 ? [hline(ceil, css("--bad"), "dash", 1.2)] : [];
  const ceilAnn = ceil < 1 ? [hlabel(ceil, `PD ceiling ${pct(ceil, 0)}`, css("--bad-ink"))] : [];
  Plotly.react("whatif-pd", trace(pts.map((p) => p.pd), "PD", ".1%"),
    base("Probability of default", { tickformat: ".0%", range: [0, pdMax * 1.12 || 0.1] }, ceilShapes, ceilAnn), CFG);

  if (rate == null) {
    const cap = S.policy.rate_cap / 100, rates = pts.map((p) => (p.rate == null ? null : p.rate / 100));
    const rMax = Math.max(...rates.filter(isNum), 0);
    const nearCap = rMax > cap * 0.75;
    Plotly.react("whatif-2", trace(rates, "Rate", ".2%"),
      base("Engine's risk-based rate", { tickformat: ".0%", rangemode: "tozero", range: [0, Math.max(rMax, nearCap ? cap : 0) * 1.12 || 0.1] },
        nearCap ? [hline(cap, css("--ink-3"), "dash")] : [], nearCap ? [hlabel(cap, `Rate cap ${S.policy.rate_cap}%`, css("--ink-2"))] : []), CFG);
  } else {
    Plotly.react("whatif-2", trace(pts.map((p) => p.e_npv), "Expected NPV", "$,.0f"),
      base(`Expected NPV to lender at ${rate.toFixed(2)}%`, { tickprefix: "$", tickformat: "~s" }, [hline(0, css("--axis"), "solid")]), CFG);
  }
}

// ---------- replay tab ----------
async function drawReplay() {
  if (S.replay || S.replayLoading) return;
  S.replayLoading = true;
  let r;
  try { r = await fetch("/v1/monitoring"); } catch (e) { r = null; }
  S.replayLoading = false;
  if (!r || !r.ok) { $("#tiles").innerHTML = `<p class="empty">The replay summary isn't available on this server.</p>`; return; }
  S.replay = await r.json();
  const s = S.replay, m = s.monthly;
  $("#tiles").innerHTML = s.headline.map((t) => `<div class="tile"><div class="v">${esc(t.value)}</div><div class="k">${esc(t.label)}</div>${t.note ? `<div class="n">${esc(t.note)}</div>` : ""}</div>`).join("");
  drawReplayCharts();
  $("#curse-note").textContent = s.curse_note || "";

  const checks = [["Market A/E", "status_market_ae"], ["Own-book A/E", "status_own_ae"], ["PD drift", "status_psi_pd"],
    ["Input drift", "status_psi_inputs"], ["Risk appetite", "status_appetite"], ["Fairness", "status_fairness"],
    ["Reasons", "status_side_check"], ["Operations", "status_operations"]];
  const count = (k, v) => m.filter((d) => d[k] === v).length;
  $("#status-summary").innerHTML = checks.map(([n, k]) => {
    const red = count(k, "red"), amber = count(k, "amber");
    return `<span class="chip">${n} <b>${red ? `${red} red` : amber ? `${amber} amber` : "all green"}</b>${red && amber ? ` · ${amber} amber` : ""}</span>`;
  }).join("");
  const st = (v, month, n) => `<span class="st ${esc(v)}" title="${esc(month)} · ${esc(n)}: ${esc(v)}">${esc(v)}</span>`;
  $("#status").innerHTML = `<table><thead><tr><th>Month</th>${checks.map(([n]) => `<th>${n}</th>`).join("")}<th>PD ceiling</th><th style="text-align:left">Actions</th></tr></thead><tbody>` +
    m.map((d) => `<tr><td>${esc(d.month)}</td>${checks.map(([n, k]) => `<td>${st(d[k], d.month, n)}</td>`).join("")}<td>${isNum(d.ceiling) ? d.ceiling.toFixed(2) : "–"}</td>
      <td class="act">${(d.actions || "").split(";").map((a) => a.trim()).filter(Boolean).map((a) => `<span class="tag">${esc(a.replaceAll("_", " "))}</span>`).join("")}</td></tr>`).join("") + "</tbody></table>";

  const types = [...new Set(s.change_log.map((c) => c.type))];
  $("#change-filter").innerHTML = [["all", `All (${s.change_log.length})`], ...types.map((t) => [t, `${t.replaceAll("_", " ")} (${s.change_log.filter((c) => c.type === t).length})`])]
    .map(([v, l]) => `<button type="button" role="radio" data-type="${esc(v)}" aria-checked="${v === S.changeFilter}">${esc(l)}</button>`).join("");
  $$("#change-filter button").forEach((btn) => btn.addEventListener("click", () => {
    S.changeFilter = btn.dataset.type; $$("#change-filter button").forEach((x) => x.setAttribute("aria-checked", x === btn)); renderChanges();
  }));
  renderChanges();

  const sc = s.scorecard.filter((d) => d.vintage === "2016-18" || d.vintage === "2016" || d.vintage === 2016);
  $("#scorecard").innerHTML = `<table><thead><tr><th>Book</th><th>Vintage</th><th>Loans</th><th>Mean rate</th><th>Charged off so far</th><th>A/E</th><th>NPV $M</th></tr></thead><tbody>` +
    sc.map((d) => `<tr><td>${esc(d.book)}</td><td>${esc(d.vintage)}</td><td>${Math.round(d.loans).toLocaleString("en-US")}</td><td>${rate2(d.mean_rate)}</td><td>${pct(d.charged_off_to_date)}</td><td>${isNum(d.ae_at_snapshot) ? d.ae_at_snapshot.toFixed(2) : "–"}</td><td>${isNum(d["npv_$m"]) ? d["npv_$m"].toFixed(1) : "–"}</td></tr>`).join("") + "</tbody></table>";
}
function renderChanges() {
  const list = S.replay.change_log.filter((c) => S.changeFilter === "all" || c.type === S.changeFilter);
  $("#changes").innerHTML = list.map((c) => `<li><span class="when">${esc(c.month)}</span><span class="tag">${esc(c.type.replaceAll("_", " "))}</span>${
    c.to != null ? ` → <b>${esc(typeof c.to === "number" ? c.to.toFixed(2) : c.to)}</b>` : ""}<span class="ev">${esc(c.evidence)}</span></li>`).join("") || "<li>No actions.</li>";
}
function drawReplayCharts() {
  const s = S.replay, m = s.monthly, x = m.map((d) => d.month);
  const tr = [["Lending Club mean rate", "mean_lc_rate", "--s2", "solid"], ["Engine mean rate (approved)", "mean_engine_rate", "--s1", "solid"], ["Cost of funds", "cost_of_funds", "--s3", "dot"]]
    .map(([n, k, c, dash]) => line(x, m.map((d) => (k === "cost_of_funds" ? d[k] : d[k] / 100)), n, css(c), { line: { color: css(c), width: 2.2, dash }, hovertemplate: "%{y:.2%}" }));
  Plotly.react("c-rates", tr, layout({ yaxis: { tickformat: ".0%", rangemode: "tozero" } }), CFG);

  const tw = [["Approved", "approval_rate", "--s1"], ["Won (cheaper than Lending Club)", "win_rate", "--s2"]]
    .map(([n, k, c]) => line(x, m.map((d) => d[k]), n, css(c), { hovertemplate: "%{y:.1%}" }));
  Plotly.react("c-win", tw, layout({ yaxis: { tickformat: ".0%", range: [0, 1] } }), CFG);

  const band = [line(x, m.map((d) => d.market_ae_hi), "95% interval", "rgba(0,0,0,0)", { showlegend: false, hoverinfo: "skip" }),
    line(x, m.map((d) => d.market_ae_lo), "Market 95% interval", "rgba(0,0,0,0)", { fill: "tonexty", fillcolor: css("--s1") + "26", hoverinfo: "skip" })];
  const ta = [line(x, m.map((d) => d.market_ae_ae), "Market (model)", css("--s1"), { hovertemplate: "%{y:.3f}" }),
    line(x, m.map((d) => d.own_ae_ae), "Own book (portfolio)", css("--s2"), { hovertemplate: "%{y:.3f}" })];
  Plotly.react("c-ae", [...band, ...ta], layout({ shapes: [hline(1, css("--axis"), "solid"), hline(0.9, css("--warn"), "dot"), hline(1.1, css("--warn"), "dot")] }), CFG);

  const tp = [line(x, m.map((d) => d.psi_pd), "PD", css("--s1"), { hovertemplate: "%{y:.3f}" }),
    line(x, m.map((d) => d.psi_max_input), "Largest input shift", css("--s2"), { customdata: m.map((d) => d.psi_max_input_name), hovertemplate: "%{y:.3f} (%{customdata})" })];
  Plotly.react("c-psi", tp, layout({ yaxis: { rangemode: "tozero" }, shapes: [hline(0.1, css("--warn"), "dot"), hline(0.25, css("--bad"), "dash")],
    annotations: [hlabel(0.1, "0.10", css("--ink-3")), hlabel(0.25, "0.25", css("--ink-3"))] }), CFG);

  const wc = s.winners_curse.filter((d) => d.grade !== "all"), grades = [...new Set(wc.map((d) => d.grade))];
  const bars = [["won", "Won by the engine", "--s2"], ["lost to Lending Club", "Lost to Lending Club", "--s1"]].map(([o, n, c]) => {
    const rows = grades.map((g) => wc.find((d) => d.grade === g && d.outcome === o) || {});
    return { x: grades, y: rows.map((d) => d.ae), name: n, type: "bar", marker: { color: css(c), line: { color: css("--surface"), width: 1 } },
      error_y: { type: "data", symmetric: false, array: rows.map((d) => d.ae_hi - d.ae), arrayminus: rows.map((d) => d.ae - d.ae_lo), color: css("--ink-2"), thickness: 1, width: 4 },
      customdata: rows.map((d) => [d.loans, d.engine_rate, d.lc_rate]),
      hovertemplate: "Grade %{x}: A/E %{y:.2f}<br>%{customdata[0]:,} loans · engine %{customdata[1]:.1f}% vs LC %{customdata[2]:.1f}%<extra>" + n + "</extra>" };
  });
  Plotly.react("c-curse", bars, layout({ barmode: "group", bargap: 0.35, bargroupgap: 0.08, hovermode: "closest",
    xaxis: { title: "Lending Club grade" }, yaxis: { title: "actual ÷ expected", rangemode: "tozero" }, shapes: [hline(1, css("--ink-3"), "solid")] }), CFG);
}

// ---------- about tab ----------
function drawAbout() {
  if (!S.policy || $("#steps").children.length) return;
  const p = S.policy;
  const steps = [
    ["Validate", "The raw application is checked field by field. Every problem is listed; nothing is silently guessed."],
    ["Policy rules", `FICO ≥ ${p.min_fico}, debt-to-income below ${p.max_dti}%, ${usd(p.min_amount)}–${usd(p.max_amount)}, 36-month term.`],
    ["Probability of default", "A calibrated, monotone XGBoost model trained on 2007–13 loans (Stage 1). At a known price, a price-aware adjustment (Stage 3); for rejected applicants, a reject-inference uplift (Stage 2)."],
    ["Price", `The lowest rate whose expected return after funding, servicing and expected losses reaches the ${(100 * p.hurdle).toFixed(2)}% hurdle, from ${p.rate_floor}% up to a ${p.rate_cap}% cap.`],
    ["Approve", `If expected NPV is positive and PD is within the portfolio ceiling: ${pct(p.pd_max_risk_based, 0)} at the engine's price, ${pct(p.reject_pd_max, 1)} for rejected applicants.`],
    ["Explain", "Up to 3 reasons from the features that raised PD most (SHAP), worded for the applicant's side. A declined applicant gets an adverse action notice."],
  ];
  $("#steps").innerHTML = steps.map(([t, d]) => `<li><b>${t}</b><span>${esc(d)}</span></li>`).join("");
  $("#npv-explainer").innerHTML = `With the engine's own price, each approved loan gets the lowest rate that earns the ${(100 * p.hurdle).toFixed(2)}% hurdle return. A riskier applicant gets a higher PD and a higher rate rather than a lower NPV, so NPV stays roughly level and grows with the loan amount. The decision changes at a policy rule or at the PD ceiling. To see NPV respond to risk, choose <b>A given rate</b>: the price is then fixed and the profit has to absorb the risk.`;
}

// ---------- start ----------
async function init() {
  syncThemeButton();
  try {
    const get = (u) => fetch(u).then((r) => { if (!r.ok) throw new Error(u + " " + r.status); return r.json(); });
    [S.examples, S.schema, S.policy] = await Promise.all([get("/v1/examples"), get("/v1/schema"), get("/v1/policy")]);
  } catch (e) {
    renderProblems(["Couldn't load the examples and schema from the decision service. Reload the page to try again. (The free hosting tier sleeps when idle; the first load can take about a minute.)"], "Service unavailable");
    return;
  }
  $("#example").innerHTML = S.examples.map((e, i) => `<option value="${i}">${esc(e.label)}</option>`).join("");
  buildForms(); buildWhatIfChips();
  fetch("/v1/version").then((r) => r.json()).then((v) => {
    $("#versions").innerHTML = Object.entries(v).map(([k, x]) => `<span class="chip">${esc(k.replaceAll("_", " "))} <b>${esc(x)}</b></span>`).join("");
  }).catch(() => {});
  load(0);
  const hash = location.hash.slice(1);
  if (hash) showTab(hash);
}
init();
