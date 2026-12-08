// CLARE demo front end: calls the same API documented at /docs.
const $ = (s) => document.querySelector(s);
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const pct = (x, d = 1) => (x == null || isNaN(x) ? "–" : (100 * x).toFixed(d) + "%");
const usd = (x) => (x == null || isNaN(x) ? "–" : (x < 0 ? "−$" : "$") + Math.abs(x).toLocaleString(undefined, { maximumFractionDigits: 0 }));
const FIELDS = ["fico_range_low", "annual_inc", "dti", "loan_amnt", "revol_util", "inq_last_6mths", "earliest_cr_line",
  "purpose", "home_ownership", "emp_length"];
let examples = [], schema = null, current = null, replayDrawn = false;

// ---------- tabs ----------
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => { x.classList.toggle("active", x === t); x.setAttribute("aria-selected", x === t); });
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === t.dataset.tab));
  if (t.dataset.tab === "replay" && !replayDrawn) drawReplay();
}));

// ---------- chart styling (recessive axes, thin marks, hover on) ----------
function layout(extra = {}) {
  return Object.assign({
    margin: { l: 52, r: 86, t: 8, b: 36 }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: "system-ui, -apple-system, Segoe UI, sans-serif", size: 12, color: css("--ink-2") },
    xaxis: { gridcolor: css("--grid"), linecolor: css("--axis"), zeroline: false },
    yaxis: { gridcolor: css("--grid"), linecolor: css("--axis"), zeroline: false },
    hovermode: "x unified", showlegend: true, legend: { orientation: "h", y: 1.12, x: 0 },
    hoverlabel: { bgcolor: css("--surface"), font: { color: css("--ink") } },
  }, extra);
}
const CFG = { displayModeBar: false, responsive: true };
const line = (x, y, name, color, extra = {}) => Object.assign({ x, y, name, type: "scatter", mode: "lines",
  line: { color, width: 2 } }, extra);
function endLabel(x, y, text, color) {            // direct label at the line end (identity not by colour alone)
  return { x: x[x.length - 1], y: y[y.length - 1], text, xanchor: "left", xshift: 6, showarrow: false,
    font: { color: css("--ink"), size: 11 }, bgcolor: "rgba(0,0,0,0)", bordercolor: color };
}

// ---------- decision tab ----------
async function init() {
  [examples, schema] = await Promise.all([fetch("/v1/examples").then((r) => r.json()), fetch("/v1/schema").then((r) => r.json())]);
  $("#example").innerHTML = examples.map((e, i) => `<option value="${i}">${e.label}</option>`).join("");
  for (const f of ["purpose", "home_ownership", "emp_length"]) {
    document.querySelector(`[name=${f}]`).innerHTML = `<option value="">(missing)</option>` +
      schema.categorical[f].map((v) => `<option>${v}</option>`).join("");
  }
  document.querySelector("[name=s_purpose_group]").innerHTML = schema.categorical.purpose.map((v) => `<option>${v}</option>`).join("");
  $("#example").addEventListener("change", () => load(+$("#example").value));
  load(0);
  fetch("/v1/version").then((r) => r.json()).then((v) => {
    $("#versions").textContent = "Model versions: " + Object.entries(v).map(([k, x]) => `${k} ${x}`).join(" · ");
  });
}

function load(i) {
  current = structuredClone(examples[i]);
  const shared = current.route === "shared";
  $("#full-fields").hidden = shared; $("#shared-fields").hidden = !shared;
  document.querySelectorAll("[name=price]").forEach((r) => (r.disabled = shared));
  if (shared) {
    for (const f of ["fico", "dti", "loan_amnt", "purpose_group"]) document.querySelector(`[name=s_${f}]`).value = current.application[f];
  } else {
    for (const f of FIELDS) document.querySelector(`[name=${f}]`).value = current.application[f] ?? "";
    $("#json").value = JSON.stringify(current.application, null, 1);
  }
  decide();
}

function readApplication() {
  if (current.route === "shared") {
    const a = {};
    for (const f of ["fico", "dti", "loan_amnt"]) a[f] = +document.querySelector(`[name=s_${f}]`).value;
    a.purpose_group = document.querySelector("[name=s_purpose_group]").value;
    return a;
  }
  let a;
  try { a = JSON.parse($("#json").value); } catch { throw new Error("The JSON fields are not valid JSON"); }
  for (const f of FIELDS) {
    const el = document.querySelector(`[name=${f}]`), v = el.value;
    a[f] = v === "" ? null : el.type === "number" ? +v : v;
  }
  if (a.fico_range_low != null) a.fico_range_high = a.fico_range_low + 4;
  $("#json").value = JSON.stringify(a, null, 1);
  return a;
}

$("#form").addEventListener("submit", (e) => { e.preventDefault(); decide(); });

async function decide() {
  $("#form-error").hidden = true;
  let app;
  try { app = readApplication(); } catch (err) { return showError(err.message); }
  const given = current.route === "full" && document.querySelector("[name=price]:checked").value === "given";
  const body = { application: app, route: current.route, application_date: current.application_date,
    counteroffer: $("#counteroffer").checked, rate: given ? +$("#given-rate").value : null };
  const r = await fetch("/v1/decide", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const out = await r.json();
  if (!r.ok) return showError(Array.isArray(out.detail) ? out.detail.map((d) => d.msg || d).join("\n") : out.detail);
  renderResult(out);
  if (current.route === "full") whatIf(app, given ? body.rate : null);
  else { Plotly.purge("whatif-pd"); Plotly.purge("whatif-rate"); }
}

function showError(msg) { $("#form-error").textContent = msg; $("#form-error").hidden = false; }

function renderResult(o) {
  const ok = o.decision === "approve";
  const notice = o.adverse_action_notice;
  const co = o.counteroffer;
  $("#result").innerHTML = `
    <span class="badge ${o.decision}">${ok ? "✓ Approved" : "✕ Declined"}</span>
    ${o.decline_type ? `<span class="note"> · ${o.decline_type.replace("_", " ")}</span>` : ""}
    <div class="kv">
      <div><div class="k">Amount</div><div class="v">${usd(ok ? o.amount_offered : o.amount_requested)}</div></div>
      <div><div class="k">Rate</div><div class="v">${o.rate == null ? "–" : o.rate.toFixed(2) + "%"}</div></div>
      <div><div class="k">Monthly payment</div><div class="v">${o.monthly_payment == null ? "–" : usd(o.monthly_payment)}</div></div>
      <div><div class="k">Probability of default</div><div class="v">${pct(o.pd)}</div></div>
      <div><div class="k">Expected loss</div><div class="v">${usd(o.el)}</div></div>
      <div><div class="k">Expected NPV to the lender</div><div class="v">${usd(o.e_npv)}</div></div>
    </div>
    ${o.reasons.length ? `<h3>${ok ? "Notes" : "Principal reasons"}</h3><ul class="reasons">${o.reasons.map((r) => `<li>${r}</li>`).join("")}</ul>` : ""}
    ${co ? `<h3 style="margin-top:12px">Counteroffer</h3><p>${usd(co.amount)} at ${co.rate.toFixed(2)}% (${usd(co.monthly_payment)} a month), expected NPV ${usd(co.e_npv)}.</p><p class="note">${co.note}</p>` : ""}
    ${notice ? `<details><summary>Adverse action notice</summary><div class="notice">
      <p><b>${notice.action}</b> · ${notice.date}</p>
      <p>Principal reasons: ${notice.principal_reasons.join("; ")}</p>
      ${notice.credit_score_disclosure ? `<p>Credit score used: ${notice.credit_score_disclosure.score} (range 300–850). Key factors: ${notice.credit_score_disclosure.key_factors.join("; ") || "–"}.</p>` : ""}
      <p>${notice.your_rights}</p><p>${notice.ecoa_notice}</p><p class="note">${notice.disclaimer}</p></div></details>` : ""}
    <p class="note">Request ${o.request_id} · ${o.latency_ms.toFixed(1)} ms · model ${o.model_versions.stage1_model}</p>`;
}

async function whatIf(app, rate) {
  const values = []; for (let v = 600; v <= 830; v += 10) values.push(v);
  const r = await fetch("/v1/sensitivity", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ application: app, field: "fico_range_low", values, application_date: current.application_date }) });
  if (!r.ok) return;
  const pts = (await r.json()).points.filter((p) => p.decision !== "invalid");
  const x = pts.map((p) => p.value), cur = app.fico_range_low;
  const sym = pts.map((p) => (p.decision === "approve" ? "circle" : "x"));
  const mk = (y, title, fmt) => [
    { x, y, type: "scatter", mode: "lines+markers", name: title, line: { color: css("--s1"), width: 2 },
      marker: { size: 8, symbol: sym, color: css("--s1"), line: { color: css("--surface"), width: 2 } },
      customdata: pts.map((p) => p.decision), hovertemplate: `FICO %{x}<br>${title} %{y:${fmt}}<br>%{customdata}<extra></extra>` }];
  const shape = { type: "line", x0: cur, x1: cur, yref: "paper", y0: 0, y1: 1, line: { color: css("--axis"), width: 1, dash: "dot" } };
  const base = (t, yfmt) => layout({ showlegend: false, hovermode: "closest", margin: { l: 48, r: 12, t: 26, b: 36 },
    title: { text: t, font: { size: 13, color: css("--ink") }, x: 0, xanchor: "left" },
    xaxis: { title: "FICO (low end)", gridcolor: css("--grid"), linecolor: css("--axis") },
    yaxis: { tickformat: yfmt, gridcolor: css("--grid"), linecolor: css("--axis"), rangemode: "tozero" }, shapes: [shape] });
  Plotly.react("whatif-pd", mk(pts.map((p) => p.pd), "PD", ".1%"), base("Probability of default (✕ = declined)", ".0%"), CFG);
  Plotly.react("whatif-rate", mk(pts.map((p) => (p.rate == null ? null : p.rate / 100)), "Rate", ".2%"),
    base(rate ? "Rate (given)" : "Engine's risk-based rate", ".0%"), CFG);
}

// ---------- replay tab ----------
async function drawReplay() {
  replayDrawn = true;
  const r = await fetch("/v1/monitoring");
  if (!r.ok) { $("#tiles").innerHTML = `<p class="note">Replay summary not available.</p>`; return; }
  const s = await r.json(), m = s.monthly, x = m.map((d) => d.month);
  $("#tiles").innerHTML = s.headline.map((t) => `<div class="tile"><div class="v">${t.value}</div><div class="k">${t.label}</div>${t.note ? `<div class="note">${t.note}</div>` : ""}</div>`).join("");

  const rates = [["Lending Club mean rate", "mean_lc_rate", "--s2"], ["Engine mean rate (approved)", "mean_engine_rate", "--s1"], ["Cost of funds", "cost_of_funds", "--s3"]];
  const tr = rates.map(([n, k, c]) => line(x, m.map((d) => (k === "cost_of_funds" ? d[k] : d[k] / 100)), n, css(c), { hovertemplate: "%{y:.2%}" }));
  Plotly.react("c-rates", tr, layout({ yaxis: { tickformat: ".0%", gridcolor: css("--grid"), rangemode: "tozero" },
    annotations: tr.map((t, i) => endLabel(t.x, t.y, ["Lending Club", "Engine", "Funding"][i], t.line.color)) }), CFG);

  const w = [["Approved", "approval_rate", "--s1"], ["Won (cheaper than Lending Club)", "win_rate", "--s2"]];
  const tw = w.map(([n, k, c]) => line(x, m.map((d) => d[k]), n, css(c), { hovertemplate: "%{y:.1%}" }));
  Plotly.react("c-win", tw, layout({ yaxis: { tickformat: ".0%", range: [0, 1], gridcolor: css("--grid") },
    annotations: tw.map((t, i) => endLabel(t.x, t.y, ["Approved", "Won"][i], t.line.color)) }), CFG);

  const band = [line(x, m.map((d) => d.market_ae_hi), "95% interval", "rgba(0,0,0,0)", { showlegend: false, hoverinfo: "skip" }),
    line(x, m.map((d) => d.market_ae_lo), "Market 95% interval", "rgba(0,0,0,0)",
      { fill: "tonexty", fillcolor: css("--s1") + "26", hoverinfo: "skip" })];
  const ta = [line(x, m.map((d) => d.market_ae_ae), "Market (model)", css("--s1"), { hovertemplate: "%{y:.3f}" }),
    line(x, m.map((d) => d.own_ae_ae), "Own book (portfolio)", css("--s2"), { hovertemplate: "%{y:.3f}" })];
  const ref = (y, dash) => ({ type: "line", xref: "paper", x0: 0, x1: 1, y0: y, y1: y, line: { color: css("--axis"), width: 1, dash } });
  Plotly.react("c-ae", [...band, ...ta], layout({ shapes: [ref(1, "solid"), ref(0.9, "dot"), ref(1.1, "dot")],
    annotations: ta.map((t, i) => endLabel(t.x, t.y.filter((v) => v != null).length ? t.x.slice(0, t.y.length) : t.x, ["Market", "Own book"][i], t.line.color))
      .map((a, i) => Object.assign(a, { y: lastFinite(ta[i].y) })) }), CFG);

  const tp = [line(x, m.map((d) => d.psi_pd), "PD", css("--s1"), { hovertemplate: "%{y:.3f}" }),
    line(x, m.map((d) => d.psi_max_input), "Largest input shift", css("--s2"),
      { customdata: m.map((d) => d.psi_max_input_name), hovertemplate: "%{y:.3f} (%{customdata})" })];
  Plotly.react("c-psi", tp, layout({ shapes: [ref(0.1, "dot"), ref(0.25, "dash")], yaxis: { rangemode: "tozero", gridcolor: css("--grid") },
    annotations: tp.map((t, i) => endLabel(t.x, t.y, ["PD", "Top input"][i], t.line.color)) }), CFG);

  const wc = s.winners_curse.filter((d) => d.grade !== "all");
  const grades = [...new Set(wc.map((d) => d.grade))];
  const bars = [["won", "Won by the engine", "--s2"], ["lost to Lending Club", "Lost to Lending Club", "--s1"]].map(([o, n, c]) => {
    const rows = grades.map((g) => wc.find((d) => d.grade === g && d.outcome === o) || {});
    return { x: grades, y: rows.map((d) => d.ae), name: n, type: "bar", marker: { color: css(c), line: { color: css("--surface"), width: 2 } },
      error_y: { type: "data", symmetric: false, array: rows.map((d) => d.ae_hi - d.ae), arrayminus: rows.map((d) => d.ae - d.ae_lo), color: css("--ink-2"), thickness: 1 },
      customdata: rows.map((d) => [d.loans, d.engine_rate, d.lc_rate]),
      hovertemplate: "Grade %{x}: A/E %{y:.2f}<br>%{customdata[0]:,} loans · engine %{customdata[1]:.1f}% vs LC %{customdata[2]:.1f}%<extra>" + n + "</extra>" };
  });
  Plotly.react("c-curse", bars, layout({ barmode: "group", bargap: 0.35, bargroupgap: 0.08, hovermode: "closest",
    xaxis: { title: "Lending Club grade", gridcolor: css("--grid") }, yaxis: { title: "actual ÷ expected", gridcolor: css("--grid"), rangemode: "tozero" },
    shapes: [ref(1, "solid")], margin: { l: 56, r: 16, t: 8, b: 44 } }), CFG);
  $("#curse-note").textContent = s.curse_note || "";

  const checks = [["Market A/E", "status_market_ae"], ["Own-book A/E", "status_own_ae"], ["PD drift", "status_psi_pd"],
    ["Input drift", "status_psi_inputs"], ["Risk appetite", "status_appetite"], ["Fairness", "status_fairness"],
    ["Reasons", "status_side_check"], ["Operations", "status_operations"]];
  $("#status").innerHTML = `<table><thead><tr><th>Month</th>${checks.map(([n]) => `<th>${n}</th>`).join("")}<th>PD ceiling</th><th>Action</th></tr></thead><tbody>` +
    m.map((d) => `<tr><td>${d.month}</td>${checks.map(([, k]) => `<td><span class="st ${d[k]}">${d[k]}</span></td>`).join("")}<td>${d.ceiling.toFixed(2)}</td><td>${(d.actions || "").replaceAll("_", " ")}</td></tr>`).join("") + "</tbody></table>";
  $("#changes").innerHTML = s.change_log.map((c) => `<li><b>${c.month} · ${c.type.replaceAll("_", " ")}</b>${c.to != null ? ` → ${typeof c.to === "number" ? c.to.toFixed(2) : c.to}` : ""}<br><span class="note">${c.evidence}</span></li>`).join("") || "<li>No actions.</li>";
  const sc = s.scorecard.filter((d) => d.vintage === "2016-18" || d.vintage === "2016" || d.vintage === 2016);
  $("#scorecard").innerHTML = `<table><thead><tr><th>Book</th><th>Vintage</th><th>Loans</th><th>Mean rate</th><th>Charged off so far</th><th>A/E</th><th>NPV $M</th></tr></thead><tbody>` +
    sc.map((d) => `<tr><td>${d.book}</td><td>${d.vintage}</td><td>${Math.round(d.loans).toLocaleString()}</td><td>${d.mean_rate.toFixed(2)}%</td><td>${pct(d.charged_off_to_date)}</td><td>${d.ae_at_snapshot.toFixed(2)}</td><td>${d["npv_$m"].toFixed(1)}</td></tr>`).join("") + "</tbody></table>";
}
const lastFinite = (a) => [...a].reverse().find((v) => v != null && !isNaN(v));

init();
