"use strict";
const $ = (s) => document.querySelector(s);
const form = $("#price-form");
const TIER_COLOR = { T0: "#7f7f7f", T1: "#1f77b4", T2: "#2ca02c", T3: "#d62728" };
const quotes = [];
let presets = {};
let lastQuote = null;

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
const fmt = (x, d = 3) => (x === null || x === undefined ? "—" : Number(x).toFixed(d));

function headers() {
  const h = { "Content-Type": "application/json" };
  const key = form.api_key.value.trim();
  if (key) h["X-API-Key"] = key;
  return h;
}

async function api(path, opts = {}) {
  const r = await fetch(path, { ...opts, headers: { ...headers(), ...(opts.headers || {}) } });
  const body = r.headers.get("content-type")?.includes("json") ? await r.json() : null;
  if (!r.ok) throw Object.assign(new Error(body?.title || r.statusText), { problem: body, status: r.status });
  return body;
}

function showError(err) {
  const box = $("#error");
  const p = err.problem;
  let html = `<b>${esc(p?.title || err.message)}</b>${p?.status ? ` (HTTP ${p.status})` : ""}`;
  if (p?.detail) html += ` — ${esc(p.detail)}`;
  if (p?.errors?.length) html += "<ul>" + p.errors.map((e) => `<li><code>${esc(e.loc.join("."))}</code>: ${esc(e.msg)}</li>`).join("") + "</ul>";
  box.innerHTML = html;
  box.hidden = false;
}

function fill(preset) {
  const b = preset.body;
  form.bond_id.value = b.bond.bond_id || "";
  form.current_coupon.value = b.bond.current_coupon;
  form.time_to_maturity.value = b.bond.time_to_maturity;
  form.is_callable.checked = b.bond.is_callable;
  form.trade_size.value = b.trade.trade_size;
  form.trade_type.value = b.trade.trade_type;
  form.reporting_delay.value = b.trade.reporting_delay;
  form.curve_based_price.value = b.reference.curve_based_price;
  form.history.value = JSON.stringify(b.history, null, 1);
  $("#realized").value = preset.realized;
}

function buildRequest() {
  let history;
  try { history = JSON.parse(form.history.value || "[]"); }
  catch (e) { throw Object.assign(new Error("History is not valid JSON"), { problem: { title: "History is not valid JSON", detail: e.message } }); }
  const num = (v) => (v === "" ? null : Number(v));
  return {
    bond: { bond_id: form.bond_id.value || null, current_coupon: num(form.current_coupon.value),
            time_to_maturity: num(form.time_to_maturity.value), is_callable: form.is_callable.checked },
    trade: { trade_size: num(form.trade_size.value), trade_type: form.trade_type.value,
             reporting_delay: num(form.reporting_delay.value || 0) },
    reference: { curve_based_price: num(form.curve_based_price.value) },
    history,
    levels: [0.8, 0.95],
  };
}

function intervalSvg(q) {
  const [i80, i95] = q.intervals;
  const ref = q.explanation.reference_price;
  const lo = Math.min(i95.lower, ref), hi = Math.max(i95.upper, ref);
  const pad = (hi - lo) * 0.12 || 1;
  const a = lo - pad, b = hi + pad, W = 520, H = 74;
  const x = (v) => 10 + ((v - a) / (b - a)) * (W - 20);
  return `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="80% and 95% intervals with point and reference price">
    <rect x="${x(i95.lower)}" y="22" width="${x(i95.upper) - x(i95.lower)}" height="20" fill="var(--c95)" rx="3"/>
    <rect x="${x(i80.lower)}" y="22" width="${x(i80.upper) - x(i80.lower)}" height="20" fill="var(--c80)" rx="3"/>
    <line x1="${x(q.point_price)}" x2="${x(q.point_price)}" y1="16" y2="48" stroke="#111" stroke-width="2.5"/>
    <line x1="${x(ref)}" x2="${x(ref)}" y1="14" y2="50" stroke="var(--ref)" stroke-width="1.5" stroke-dasharray="3 2"/>
    <text x="${x(ref)}" y="10" text-anchor="middle" style="fill:var(--ref)">ref ${fmt(ref, 2)}</text>
    <text x="${x(i95.lower)}" y="62" text-anchor="middle">${fmt(i95.lower, 2)}</text>
    <text x="${x(i95.upper)}" y="62" text-anchor="middle">${fmt(i95.upper, 2)}</text>
    <text x="${x(i80.lower)}" y="${H - 1}" text-anchor="middle" style="fill:var(--c80)">${fmt(i80.lower, 2)}</text>
    <text x="${x(i80.upper)}" y="${H - 1}" text-anchor="middle" style="fill:var(--c80)">${fmt(i80.upper, 2)}</text>
  </svg>
  <div class="small muted"><span style="color:var(--c80)">■</span> 80% &nbsp; <span style="color:var(--c95)">■</span> 95% &nbsp; ▍ point &nbsp; <span style="color:var(--ref)">┆</span> reference</div>`;
}

function shapHtml(top) {
  const m = Math.max(...top.map((f) => Math.abs(f.contribution)), 1e-9);
  return '<div class="shap">' + top.map((f) => {
    const w = (Math.abs(f.contribution) / m) * 100;
    const c = f.contribution >= 0 ? "var(--ok)" : "var(--bad)";
    const val = f.value === null || f.value === undefined ? "missing" : fmt(f.value, 3);
    return `<span title="feature value: ${val}">${esc(f.name)} <span class="muted">= ${val}</span></span><div><div class="bar" style="width:${w}%;background:${c}"></div></div><span class="num">${f.contribution >= 0 ? "+" : ""}${fmt(f.contribution, 3)}</span>`;
  }).join("") + "</div>";
}

const GRADE_TEXT = {
  strong: "well supported: the calibrated 80% interval is narrower than for half of the calibration quotes",
  moderate: "moderately supported: interval width between the 50th and 90th percentile of calibration quotes",
  weak: "weakly supported: among the widest 10% of intervals, or an input outside the training range",
};

function confidenceHtml(q) {
  const c = q.confidence;
  if (!c || !c.evidence) return "";
  const age = c.seconds_since_last_trade === null ? "no previous trade" : `${fmt(c.seconds_since_last_trade / 3600, 1)} h ago`;
  return `<h3>Confidence <span class="chip grade-${c.evidence}">${c.evidence}</span></h3>
    <p class="small">${esc(GRADE_TEXT[c.evidence])}. A descriptive label, not a probability; the intervals carry the calibrated coverage.</p>
    <table class="kv">
      <tr><td>interval width percentile (vs calibration set)</td><td class="num">${fmt(c.width_percentile, 1)}</td></tr>
      <tr><td>last trade</td><td class="num">${age}</td></tr>
      <tr><td>trades in history / same-type trade present</td><td class="num">${c.history_trades} / ${c.same_type_history ? "yes" : "no"}</td></tr>
    </table>`;
}

function fixedIncomeHtml(q, callable) {
  const e = q.explanation;
  if (e.fair_yield_pct === null || e.fair_yield_pct === undefined) return "";
  const sp = e.spread_vs_curve_bp;
  return `<h3>Fixed-income view</h3>
    <table class="kv">
      <tr><td>yield of curve price → fair yield</td><td class="num">${fmt(e.reference_yield_pct, 3)}% → ${fmt(e.fair_yield_pct, 3)}%</td></tr>
      <tr><td>spread vs curve</td><td class="num">${sp >= 0 ? "+" : ""}${fmt(sp, 1)} bp (${sp >= 0 ? "cheap" : "rich"} to curve)</td></tr>
      <tr><td>modified duration</td><td class="num">${fmt(e.modified_duration, 2)} y</td></tr>
      <tr><td>DV01 (per 100 par, 1 bp)</td><td class="num">${fmt(e.dv01, 4)}</td></tr>
    </table>
    <p class="small muted">Semiannual yield-to-maturity of a bullet bond; accrued interest ignored.${callable ? " <b>Callable bond: the call option is not modelled, so yield, spread and DV01 are to maturity, not option-adjusted.</b>" : ""}</p>`;
}

function renderQuote(q) {
  const f = q.flags;
  const chips = [`<span class="chip tier" style="background:${TIER_COLOR[q.liquidity_tier]}">${q.liquidity_tier}</span>`];
  if (f.abstained) chips.push(`<span class="chip bad">abstained: ${esc(f.abstain_reason)}</span>`);
  if (f.ood) chips.push(`<span class="chip warn" title="${esc(f.ood_features.join(", "))}">OOD: ${esc(f.ood_features.slice(0, 3).join(", "))}${f.ood_features.length > 3 ? "…" : ""}</span>`);
  if (f.crossing_fixed) chips.push('<span class="chip warn">quantile crossing fixed</span>');
  if (f.tier_merged) chips.push('<span class="chip warn">tier merged for calibration</span>');
  if (!f.abstained && !f.ood) chips.push('<span class="chip ok">in distribution</span>');
  let html = `<div class="chips">${chips.join("")}</div>`;
  if (f.abstained) {
    html += `<p>No price returned: the model abstains rather than quote an interval it cannot back (<code>${esc(f.abstain_reason)}</code>).</p>`;
  } else {
    const [i80, i95] = q.intervals;
    html += `<div class="point">${fmt(q.point_price, 3)}<small>% of par</small></div>${intervalSvg(q)}
    <table class="kv">
      <tr><td>80% interval</td><td class="num">${fmt(i80.lower)} – ${fmt(i80.upper)} (±${fmt((i80.upper - i80.lower) / 2)})</td></tr>
      <tr><td>95% interval</td><td class="num">${fmt(i95.lower)} – ${fmt(i95.upper)} (±${fmt((i95.upper - i95.lower) / 2)})</td></tr>
      <tr><td>Reference + predicted residual</td><td class="num">${fmt(q.explanation.reference_price)} ${q.explanation.predicted_residual >= 0 ? "+" : "−"} ${fmt(Math.abs(q.explanation.predicted_residual))}</td></tr>
      <tr><td>Calibration</td><td class="num">${esc(q.calibration.method)}${q.calibration.adaptive ? " + ACI" : ""}; α<sub>t</sub> ${Object.entries(q.calibration.alpha_t).map(([k, v]) => `${k}: ${fmt(v, 4)}`).join(", ")}</td></tr>
      <tr><td>Model / latency</td><td class="num">${esc(q.model_version)} · ${fmt(q.latency_ms, 1)} ms</td></tr>
    </table>
    ${confidenceHtml(q)}
    ${fixedIncomeHtml(q, form.is_callable.checked)}
    <h3>Why this price (TreeSHAP, top 3)</h3>${q.explanation.top_features.length ? shapHtml(q.explanation.top_features) : '<p class="small muted">Explanations skipped (<code>?explain=false</code>).</p>'}`;
  }
  $("#result").innerHTML = html;
  $("#result").classList.remove("muted");
  $("#observe").hidden = f.abstained;
  $("#observe-result").textContent = "";
}

function renderCompare() {
  const ok = quotes.filter((q) => !q.flags.abstained);
  if (!ok.length) return;
  const maxHalf = Math.max(...ok.map((q) => Math.max(q.point_price - q.intervals[1].lower, q.intervals[1].upper - q.point_price)));
  const W = 360, rowH = 26;
  const cx = W / 2, s = (W / 2 - 10) / maxHalf;
  const rows = ok.slice(-8).reverse().map((q, i) => {
    const y = i * rowH + 6, p = q.point_price;
    const [i80, i95] = q.intervals;
    return `<text x="0" y="${y + 13}" style="fill:${TIER_COLOR[q.liquidity_tier]}">${q.liquidity_tier}</text>
      <text x="22" y="${y + 13}">${esc((q._label || "").slice(0, 12))}</text>
      <g transform="translate(110,0)">
      <rect x="${cx + (i95.lower - p) * s}" y="${y + 2}" width="${(i95.upper - i95.lower) * s}" height="14" fill="var(--c95)" rx="2"/>
      <rect x="${cx + (i80.lower - p) * s}" y="${y + 2}" width="${(i80.upper - i80.lower) * s}" height="14" fill="var(--c80)" rx="2"/>
      <line x1="${cx}" x2="${cx}" y1="${y}" y2="${y + 18}" stroke="#111" stroke-width="2"/>
      <text x="${W + 6}" y="${y + 13}">±${fmt((i95.upper - i95.lower) / 2, 2)}</text></g>`;
  }).join("");
  const n = Math.min(ok.length, 8);
  $("#compare").innerHTML = `<svg viewBox="0 0 ${W + 160} ${n * rowH + 8}" width="100%" role="img" aria-label="Recent quotes' interval widths">${rows}</svg>`;
}

async function loadModel() {
  try {
    const r = await fetch("/ready");
    const st = $("#status");
    const body = await r.json();
    st.textContent = r.ok ? `ready · model ${body.model_version}` : `not ready: ${body.detail}`;
    st.className = "status " + (r.ok ? "ok" : "bad");
    if (!r.ok) { $("#model").textContent = body.detail; return; }
    const m = await api("/v1/models/current");
    const real = m.data_source === "kaggle";
    $("#data-banner").innerHTML = real
      ? "<b>Real-data model</b>: trained on 2012 US corporate bond trades (Kaggle Benchmark Bond Trade Price Challenge). Not calibrated to the Indian market. The presets below are synthetic example bonds."
      : "<b>Synthetic demo model</b>: trained on seeded synthetic trades so the demo runs without a data licence. Prices are not market observations. Real-data results are in MODEL_EVALUATION.md.";
    $("#data-banner").className = "banner " + (real ? "real" : "synthetic");
    const met = m.metrics || {};
    const cov = met.coverage || {};
    const covRows = Object.entries(cov).map(([k, v]) => `<tr><td>coverage ${esc(k)}</td><td class="num">${fmt(v)}</td></tr>`).join("");
    const dur = (s) => (s < 120 ? `${s.toFixed(0)} s` : s < 7200 ? `${(s / 60).toFixed(0)} min` : s < 172800 ? `${(s / 3600).toFixed(1)} h` : `${(s / 86400).toFixed(1)} d`);
    const cuts = (m.tier_cuts_seconds || []).map(dur).join(" / ");
    $("#model").innerHTML = `<table class="kv">
      <tr><td>version</td><td class="num">${esc(m.model_version)}</td></tr>
      <tr><td>training data</td><td class="num">${esc(m.data_source || "unknown")} · ${(m.feature_names || []).length} features</td></tr>
      <tr><td>trained</td><td class="num">${esc(m.trained_at)}</td></tr>
      <tr><td>train / calib rows</td><td class="num">${m.train_rows} / ${m.calib_rows}</td></tr>
      <tr><td>tier cuts (time since last trade)</td><td class="num">${cuts}</td></tr>
      <tr><td>calibration rows T0/T1/T2/T3/OOD</td><td class="num">${(m.calib_tier_counts || []).join(" / ")}</td></tr>
      <tr><td>test wMAE (model)</td><td class="num">${fmt(met.wmae_model, 4)}</td></tr>
      <tr><td>lift vs best baseline</td><td class="num">${fmt(met.lift_vs_best_baseline_wmae_pct, 2)}% (${esc(met.best_baseline || "")})</td></tr>
      ${covRows}
    </table><p class="small muted">data fingerprint ${esc((m.data_fingerprint || "").slice(0, 16))}…</p>`;
    $("#model").classList.remove("muted");
  } catch (e) {
    $("#model").textContent = e.status === 401 ? "Enter the API key to load the model card." : `Could not load model card: ${e.message}`;
  }
}

form.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  $("#error").hidden = true;
  try {
    const q = await api("/v1/price", { method: "POST", body: JSON.stringify(buildRequest()) });
    q._label = form.bond_id.value;
    lastQuote = q;
    quotes.push(q);
    renderQuote(q);
    renderCompare();
  } catch (e) { showError(e); }
});

$("#observe-btn").addEventListener("click", async () => {
  if (!lastQuote) return;
  try {
    const r = await api("/v1/observations", { method: "POST",
      body: JSON.stringify({ request_id: lastQuote.request_id, realized_price: Number($("#realized").value) }) });
    const t = lastQuote.liquidity_tier, rc = r.rolling_coverage[t] || {};
    $("#observe-result").innerHTML = `Covered: 80% ${r.covered["0.8"] ? "✔" : "✘"} · 95% ${r.covered["0.95"] ? "✔" : "✘"} · |error| ${fmt(r.abs_error)}<br>
      Rolling coverage ${t}: 80% ${fmt(rc["0.8"])} · 95% ${fmt(rc["0.95"])} (n=${rc.n ?? 0})`;
  } catch (e) { $("#observe-result").innerHTML = `<span style="color:var(--bad)">${esc(e.problem?.detail || e.message)}</span>`; }
});

document.querySelectorAll("[data-preset]").forEach((btn) =>
  btn.addEventListener("click", () => { if (presets[btn.dataset.preset]) { fill(presets[btn.dataset.preset]); form.requestSubmit(); } }));

fetch("/static/presets.json").then((r) => r.json()).then((p) => { presets = p; fill(p.T1); });
loadModel();
