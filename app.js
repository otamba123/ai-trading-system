// Dashboard AI Trading System — se connecte réellement à /api/dashboard/state
// (voir backend/api/main.py). Aucune donnée n'est générée côté client : tout
// vient de la réponse JSON du backend.

const API_BASE = window.location.origin;
const POLL_INTERVAL_MS = 1500;

let priceChart = null;
let equityChart = null;

function el(id) { return document.getElementById(id); }

function fmtPct(x, digits = 1) {
  if (x === null || x === undefined) return "—";
  return (x * 100).toFixed(digits) + "%";
}
function fmtPctRaw(x, digits = 2) {
  if (x === null || x === undefined) return "—";
  return x.toFixed(digits) + "%";
}
function fmtNum(x, digits = 2) {
  if (x === null || x === undefined) return "—";
  return x.toFixed(digits);
}

function regimeClass(regime) {
  if (!regime) return "";
  if (regime.includes("hausse")) return "up";
  if (regime.includes("baisse")) return "down";
  return "";
}

function renderMarket(state) {
  el("symbol").textContent = state.symbol;
  el("price").textContent = fmtNum(state.price, 4);
  el("timeframe").textContent = state.timeframe;

  const labels = state.price_history.map(p => new Date(p.t).toLocaleTimeString());
  const values = state.price_history.map(p => p.price);

  if (!priceChart) {
    const ctx = el("price-chart").getContext("2d");
    priceChart = new Chart(ctx, {
      type: "line",
      data: { labels, datasets: [{ data: values, borderColor: "#E8A33D", backgroundColor: "rgba(232,163,61,0.08)", fill: true, tension: 0.25, pointRadius: 0, borderWidth: 1.6 }] },
      options: {
        responsive: true,
        animation: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { display: false },
          y: { grid: { color: "#232838" }, ticks: { color: "#7A8194", font: { family: "IBM Plex Mono", size: 10 } } },
        },
      },
    });
  } else {
    priceChart.data.labels = labels;
    priceChart.data.datasets[0].data = values;
    priceChart.update("none");
  }
}

function renderSignal(state) {
  const badge = el("signal-badge");
  badge.textContent = state.signal === "SIGNAL_VALIDE" ? `SIGNAL VALIDÉ — ${state.proba_hausse > state.proba_baisse ? "HAUSSE" : "BAISSE"}` : "PAS DE SIGNAL";
  badge.className = "signal-badge" + (state.signal === "SIGNAL_VALIDE" ? (state.proba_hausse > state.proba_baisse ? " up" : " down") : "");

  el("proba-hausse-bar").style.width = fmtPct(state.proba_hausse);
  el("proba-neutre-bar").style.width = fmtPct(state.proba_neutre);
  el("proba-baisse-bar").style.width = fmtPct(state.proba_baisse);
  el("proba-hausse-val").textContent = fmtPct(state.proba_hausse);
  el("proba-neutre-val").textContent = fmtPct(state.proba_neutre);
  el("proba-baisse-val").textContent = fmtPct(state.proba_baisse);

  el("uncertainty").textContent = fmtPct(state.overall_uncertainty);
  el("agreement").textContent = state.model_agreement;
  el("data-quality").textContent = fmtPct(state.data_quality_score);
}

function renderRegimeDrift(state) {
  const rb = el("regime-badge");
  rb.textContent = state.market_regime.replaceAll("_", " ");
  rb.className = "regime-badge " + regimeClass(state.market_regime);

  const db = el("drift-badge");
  const driftLabel = { OK: "OK", MODEL_WARNING: "AVERTISSEMENT", MODEL_WARNING_NO_SIGNAL: "DRIFT SÉVÈRE" }[state.drift_status] || state.drift_status;
  db.textContent = driftLabel;
  db.className = "drift-badge " + { OK: "ok", MODEL_WARNING: "warning", MODEL_WARNING_NO_SIGNAL: "severe" }[state.drift_status];
}

function renderCritic(state) {
  const badge = el("critic-verdict");
  badge.textContent = "Verdict : " + state.critic_verdict;
  badge.className = "verdict-badge " + state.critic_verdict;

  const list = el("critic-reasons");
  list.innerHTML = "";
  if (state.critic_reasons.length === 0) {
    list.innerHTML = '<li class="empty">Aucune objection</li>';
  } else {
    state.critic_reasons.forEach(r => { const li = document.createElement("li"); li.textContent = r; list.appendChild(li); });
  }
}

function renderRisk(state) {
  const badge = el("risk-verdict");
  badge.textContent = state.risk_approved ? "Approuvé" : "Bloqué";
  badge.className = "verdict-badge " + (state.risk_approved ? "confirmation" : "rejet");
  el("risk-level").textContent = state.risk_level;

  const list = el("risk-reasons");
  list.innerHTML = "";
  if (state.risk_reasons.length === 0) {
    list.innerHTML = '<li class="empty">Aucun veto</li>';
  } else {
    state.risk_reasons.forEach(r => { const li = document.createElement("li"); li.textContent = r; list.appendChild(li); });
  }
}

function renderEntryExit(state) {
  el("entry-status").textContent = state.entry_status || "—";
  el("exit-recommendation").textContent = state.exit_recommendation || "—";
}

function renderExplanation(state) {
  const list = el("explanation-list");
  list.innerHTML = "";
  state.explanation_factors.forEach(r => { const li = document.createElement("li"); li.textContent = r; list.appendChild(li); });
}

function renderModelVotes(state) {
  const tbody = document.querySelector("#model-votes-table tbody");
  tbody.innerHTML = "";
  state.model_votes.forEach(v => {
    const tr = document.createElement("tr");
    const cls = v.predicted === "hausse" ? "tag-up" : v.predicted === "baisse" ? "tag-down" : "tag-neutral";
    tr.innerHTML = `<td>${v.model}</td><td>${v.role}</td><td class="${cls}">${v.predicted}</td>`;
    tbody.appendChild(tr);
  });
}

function renderPaperTrading(state) {
  el("pnl").textContent = fmtPctRaw(state.paper_trading_pnl_pct);
  el("pnl").className = "metric-value " + (state.paper_trading_pnl_pct >= 0 ? "tag-up" : "tag-down");
  el("drawdown").textContent = fmtPctRaw(state.paper_trading_drawdown_pct);
  el("n-trades").textContent = state.n_closed_trades;
  el("win-rate").textContent = state.win_rate !== null ? fmtPct(state.win_rate) : "—";

  const labels = state.equity_history.map(p => new Date(p.t).toLocaleTimeString());
  const values = state.equity_history.map(p => p.equity);

  if (!equityChart) {
    const ctx = el("equity-chart").getContext("2d");
    equityChart = new Chart(ctx, {
      type: "line",
      data: { labels, datasets: [{ data: values, borderColor: "#3ECF8E", backgroundColor: "rgba(62,207,142,0.08)", fill: true, tension: 0.2, pointRadius: 0, borderWidth: 1.6 }] },
      options: {
        responsive: true,
        animation: false,
        plugins: { legend: { display: false } },
        scales: { x: { display: false }, y: { grid: { color: "#232838" }, ticks: { color: "#7A8194", font: { family: "IBM Plex Mono", size: 10 } } } },
      },
    });
  } else {
    equityChart.data.labels = labels;
    equityChart.data.datasets[0].data = values;
    equityChart.update("none");
  }
}

function renderChampion(state) {
  el("champion-version").textContent = state.champion_version ?? "aucun";
  el("champion-accuracy").textContent = state.champion_accuracy !== null && state.champion_accuracy !== undefined ? fmtPct(state.champion_accuracy) : "—";
  el("challenger-active").textContent = state.challenger_active ? "oui" : "non";
}

function renderAlerts(state) {
  const list = el("alerts-list");
  list.innerHTML = "";
  if (state.active_alerts.length === 0) {
    list.innerHTML = '<li class="empty">Aucune alerte</li>';
  } else {
    state.active_alerts.forEach(a => { const li = document.createElement("li"); li.className = "alert-item"; li.textContent = a; list.appendChild(li); });
  }
}

function renderKillSwitch(state) {
  const pill = el("kill-switch-indicator");
  pill.textContent = "Kill Switch: " + (state.kill_switch_halted ? "ARRÊT" : "actif");
  pill.className = "kill-switch-pill " + (state.kill_switch_halted ? "halted" : "active");
}

function renderHistory(state) {
  const tbody = document.querySelector("#history-table tbody");
  tbody.innerHTML = "";
  state.recent_decisions.forEach(d => {
    const tr = document.createElement("tr");
    const time = new Date(d.time).toLocaleTimeString();
    const signalCls = d.signal === "SIGNAL_VALIDE" ? "tag-signal" : "tag-nosignal";
    const classCls = d.class === "hausse" ? "tag-up" : d.class === "baisse" ? "tag-down" : "tag-neutral";
    tr.innerHTML = `<td>${time}</td><td class="${signalCls}">${d.signal}</td><td class="${classCls}">${d.class ?? "—"}</td><td>${d.regime.replaceAll("_", " ")}</td>`;
    tbody.appendChild(tr);
  });
}

function renderAll(state) {
  el("source-note").textContent = state.data_source_note;
  renderMarket(state);
  renderSignal(state);
  renderRegimeDrift(state);
  renderCritic(state);
  renderRisk(state);
  renderEntryExit(state);
  renderExplanation(state);
  renderModelVotes(state);
  renderPaperTrading(state);
  renderChampion(state);
  renderAlerts(state);
  renderKillSwitch(state);
  renderHistory(state);
}

async function poll() {
  try {
    const res = await fetch(`${API_BASE}/api/dashboard/state`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const state = await res.json();
    renderAll(state);
  } catch (err) {
    el("source-note").textContent = "Backend injoignable — lance : uvicorn backend.api.main:app --reload";
    console.error(err);
  }
}

el("reset-btn").addEventListener("click", async () => {
  await fetch(`${API_BASE}/api/dashboard/reset`, { method: "POST" });
  priceChart = null;
  equityChart = null;
  poll();
});

poll();
setInterval(poll, POLL_INTERVAL_MS);
