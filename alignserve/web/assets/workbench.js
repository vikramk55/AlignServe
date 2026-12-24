"use strict";
const $ = (id) => document.getElementById(id);
const strategies = {
  small: "135M baseline",
  reject: "Reward rejection",
  large: "360M baseline",
  blend: "Alternating blend",
  adaptive: "Adaptive escalation",
};
const strategyHints = {
  small: "Generate once from the 135M model.",
  reject: "Retry with a sampled 135M reply below threshold.",
  large: "Generate once from the 360M model.",
  blend:
    "Alternate 135M and 360M across turns, preserving conversation history.",
  adaptive: "Escalate to 360M if the first 135M reward is below the threshold.",
};
const modeHints = {
  chat: "Inspect the model response and selection trace.",
  blind:
    "Compare two responses with identities and rewards hidden. The serving strategy applies only to conversation mode.",
  retry:
    "Compare the original and a sampled 135M alternative in order. The serving strategy applies only to conversation mode.",
};
const fullCommands =
  "py -3.12 setup_local.py --profile full\r\npy -3.12 start_local.py --profile full";
const maxRuns = 100;
let history = [],
  pending = null,
  busy = false,
  info = null,
  runs = [],
  lastRun = null,
  candidateRevision = 0;

function text(id, value) {
  $(id).textContent = value;
}
function node(tag, cls, value) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (value != null) n.textContent = value;
  return n;
}
function finite(v) {
  return typeof v === "number" && Number.isFinite(v);
}
function num(v, d = 2) {
  return finite(v) ? v.toFixed(d) : "—";
}
function pct(v, d = 1) {
  return finite(v) ? (100 * v).toFixed(d) + "%" : "—";
}
function signed(v, d = 2, suffix = "") {
  if (!finite(v)) return "—";
  if (Math.abs(v) < 0.5 * 10 ** -d) return (0).toFixed(d) + suffix;
  return (v > 0 ? "+" : "") + v.toFixed(d) + suffix;
}
function ratio(n, d) {
  return finite(n) && finite(d) && d > 0 ? n / d : null;
}
function headName(run) {
  return run.head === "candidate"
    ? "Candidate (#" + run.revision + ")"
    : "Original";
}
function isThreshold(s) {
  return s === "reject" || s === "adaptive";
}
function fullAvailable() {
  return !!info && info.models.includes("360M");
}
async function api(path, body) {
  const res = await fetch(
    path,
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
  const data = await res.json();
  if (!res.ok)
    throw Error(
      typeof data.detail === "string"
        ? data.detail
        : JSON.stringify(data.detail),
    );
  return data;
}

function updateHints() {
  const strategy = $("strategy").value,
    mode = $("mode").value;
  text(
    "strategyHint",
    strategyHints[strategy] +
      (mode === "chat" ? "" : " (Conversation mode only.)"),
  );
  text("modeHint", modeHints[mode]);
  text(
    "thresholdHint",
    mode === "chat" && isThreshold(strategy)
      ? "Retry below this score; the higher-scoring reply wins. Not a probability."
      : "Used only for rejection or adaptive conversation mode.",
  );
  text(
    "conversationHint",
    mode === "chat"
      ? "Generate a response from local weights."
      : mode === "blind"
        ? "Compare two responses without seeing model scores."
        : "Compare the original and sampled alternative.",
  );
}

function updateControls() {
  const groups = info?.unique_prompt_groups || 0,
    present = fullAvailable();
  for (const opt of $("strategy").options) {
    const needsFull = ["large", "blend", "adaptive"].includes(opt.value);
    opt.disabled = needsFull && !present;
    opt.textContent =
      {
        small: "135M baseline",
        reject: "Reward rejection (135M)",
        large: "360M baseline",
        blend: "Alternating model blend",
        adaptive: "Adaptive escalation",
      }[opt.value] + (needsFull && !present ? " (full profile required)" : "");
  }
  if ($("strategy").selectedOptions[0]?.disabled) $("strategy").value = "small";
  $("head").options[1].disabled = !info?.candidate_available;
  $("head").options[1].textContent =
    "Feedback-trained candidate" +
    (!info?.candidate_available ? " (train first)" : "");
  if ($("head").selectedOptions[0]?.disabled) $("head").value = "baseline";
  text(
    "profileSummary",
    present
      ? "Both models available"
      : "Why three strategies need the full profile",
  );
  text(
    "profileReason",
    present
      ? "135M and 360M are loaded. All five serving strategies are available."
      : info
        ? "Only the 135M model is loaded. The 360M baseline, blending and escalation require the second model."
        : "The model service must be connected to determine availability.",
  );
  $("fullCommands").hidden = present;
  $("profileHelp").hidden = present;
  text(
    "headHint",
    info?.candidate_available
      ? "Choose either trained head for a new experiment."
      : "Train after 12 distinct usable preference histories.",
  );
  $("send").disabled = busy || pending !== null || !info;
  $("clear").disabled = busy;
  $("train").disabled = busy || !info || groups < 12 || pending !== null;
  $("collect").disabled = busy || !info || pending !== null;
  $("clearMetrics").disabled = busy || runs.length === 0;
  for (const id of [
    "strategy",
    "mode",
    "head",
    "tokens",
    "threshold",
    "consent",
    "message",
  ])
    $(id).disabled = busy;
  document
    .querySelectorAll("#comparison button")
    .forEach((b) => (b.disabled = busy));
  const progress = Math.min(12, groups);
  text("progressLabel", groups + " / 12");
  $("progressBar").setAttribute("aria-valuenow", String(progress));
  $("progressFill").style.width = (progress / 12) * 100 + "%";
  const reason = !info
    ? "Connect to the model service to check eligibility."
    : busy
      ? "A model operation is in progress."
      : pending
        ? "Finish or clear the current comparison before training."
        : groups < 12
          ? "Training locked: " +
            (12 - groups) +
            " more distinct opted-in, non-tie prompt " +
            (12 - groups === 1 ? "history is" : "histories are") +
            " required. This allows separate fit, validation and holdout groups."
          : "Ready to train: at least 12 distinct usable prompt histories are available.";
  text("trainReason", reason);
  $("trainReason").className =
    "note " + (info && groups >= 12 && !busy && !pending ? "good" : "");
  text(
    "candidateStatus",
    info?.candidate_available
      ? "Candidate checkpoint available. Original retained; choose the candidate manually in Experiment setup."
      : "Training preserves the original reward head. Select the candidate manually after training.",
  );
  updateHints();
}

function setBusy(active, msg = "") {
  busy = active;
  text("busy", msg);
  updateControls();
}
async function refresh() {
  try {
    info = await api("/status");
    $("dot").className = "dot ready";
    text(
      "status",
      "Local models: " +
        info.models.join(" + ") +
        " · " +
        info.profile +
        " profile",
    );
    text(
      "serviceMetrics",
      "Service operations: " +
        info.model_operations +
        " · Failed: " +
        info.failed_operations +
        " · Busy rejections: " +
        info.busy_rejections,
    );
    text("pairs", info.usable_pairs);
    text("comparisons", info.consented_comparisons);
    text("votes", info.votes);
  } catch (e) {
    info = null;
    $("dot").className = "dot failed";
    text("status", "Cannot connect to local model service: " + e.message);
    for (const id of ["pairs", "comparisons", "votes"]) text(id, "—");
  }
  updateControls();
}

function renderHistory() {
  const c = $("chat");
  c.replaceChildren();
  if (!history.length)
    c.append(
      node(
        "div",
        "empty",
        "Enter a prompt to begin a real local inference request.",
      ),
    );
  else
    for (const item of history) {
      const m = node("div", "msg " + item.role);
      m.append(node("small", "", item.role === "user" ? "YOU" : "MODEL"));
      m.append(document.createTextNode(item.content));
      c.append(m);
    }
  c.scrollTop = c.scrollHeight;
}
function addPair(message, response) {
  history.push(
    { role: "user", content: message },
    { role: "assistant", content: response || "(empty model response)" },
  );
  renderHistory();
}

function showLatest(data) {
  const seconds = data.policy_seconds ?? data.seconds;
  text("latency", num(seconds) + " s");
  text("totalTokens", data.generated_tokens);
  text("attemptCount", data.mode === "chat" ? data.attempts.length : 2);
  text(
    "selectedReward",
    data.mode === "chat"
      ? num(data.attempts[data.selected_index].reward, 3)
      : "Hidden",
  );
  const rate = ratio(data.generated_tokens, seconds);
  text("throughput", rate === null ? "—" : num(rate, 1) + " t/s");
}
function renderTrace(data, req) {
  showLatest(data);
  const box = $("trace");
  box.replaceChildren();
  if (data.mode !== "chat") {
    box.append(
      node(
        "div",
        "decision",
        data.mode === "blind"
          ? "Blind preference comparison: model identities and rewards stay hidden."
          : "Retry comparison: compare the original and alternative before choosing.",
      ),
    );
    box.append(
      node(
        "p",
        "hint",
        "The total elapsed time and generated tokens are measured across both responses. Preference labels are saved only for opted-in, usable comparisons.",
      ),
    );
    return;
  }
  const attempts = data.attempts,
    selected = attempts[data.selected_index],
    first = attempts[0],
    threshold = isThreshold(req.strategy);
  box.append(
    node(
      "div",
      "run-meta",
      strategies[req.strategy] +
        " · " +
        (req.head === "candidate"
          ? "Feedback-trained candidate"
          : "Original reward") +
        " · " +
        req.max_tokens +
        " token cap",
    ),
  );
  const decision = node("div", "decision");
  const steps = node("div", "steps");
  steps.append(node("span", "step", "Generate A"));
  if (threshold) {
    steps.append(
      node("span", "arrow", "→"),
      node(
        "span",
        "step " + (attempts.length > 1 ? "fail" : "pass"),
        attempts.length > 1 ? "Retry triggered" : "First accepted",
      ),
    );
    if (attempts.length > 1)
      steps.append(
        node("span", "arrow", "→"),
        node("span", "step", "Generate B"),
      );
  }
  steps.append(
    node("span", "arrow", "→"),
    node(
      "span",
      "step pass",
      "Select " + String.fromCharCode(65 + data.selected_index),
    ),
  );
  decision.append(
    steps,
    node(
      "strong",
      "",
      threshold
        ? attempts.length > 1
          ? "Additional candidate generated"
          : "No extra generation needed"
        : "Single-candidate strategy",
    ),
  );
  if (threshold) {
    decision.append(
      node(
        "p",
        "",
        attempts.length > 1
          ? "The initial reward fell below " +
              num(data.threshold, 4) +
              ". Final displayed scores were evaluated together; the higher reward wins."
          : "First reward " +
              num(first.reward, 4) +
              " met the threshold " +
              num(data.threshold, 4) +
              ". No alternative was needed.",
      ),
    );
  } else
    decision.append(
      node("p", "", "The threshold is not used by this strategy."),
    );
  if (attempts.length > 1)
    decision.append(
      node(
        "p",
        "hint",
        "Selected − first reward: " +
          signed(selected.reward - first.reward, 4) +
          ". Candidate score gap: " +
          num(Math.abs(attempts[0].reward - attempts[1].reward), 4) +
          ".",
      ),
    );
  box.append(decision);
  for (const [i, a] of attempts.entries()) {
    const chosen = i === data.selected_index,
      card = node("div", "attempt" + (chosen ? " selected" : "")),
      top = node("div", "attempt-top");
    top.append(
      node("h3", "", String.fromCharCode(65 + i) + " · " + a.model),
      node(
        "span",
        "badge" + (chosen ? " selected" : ""),
        chosen ? "Selected" : "Not selected",
      ),
    );
    card.append(top);
    const values = node("div", "attempt-values");
    for (const [label, value] of [
      ["Reward", num(a.reward, 3)],
      ["Tokens", a.tokens],
      ["Generation", num(a.seconds) + " s"],
    ]) {
      const v = node("div", "");
      v.append(node("small", "", label), node("b", "", value));
      values.append(v);
    }
    card.append(values);
    const detail = node("details", "");
    detail.append(
      node("summary", "", "Read candidate response"),
      node("p", "response-text", a.text || "(empty output)"),
    );
    card.append(detail);
    box.append(card);
  }
  const generation = attempts.reduce((s, a) => s + a.seconds, 0);
  box.append(
    node(
      "p",
      "hint",
      "Total candidate generation: " +
        num(generation) +
        " s · Other policy time (scoring and overhead): " +
        num(Math.max(0, data.policy_seconds - generation)) +
        " s. Reward is a learned proxy, not an accuracy score.",
    ),
  );
}

async function matchKey(req) {
  // Only the comparison fingerprint and aggregate measurements survive a new conversation in this tab.
  // No browser storage, file writes or prompt exports are performed.
  if (!globalThis.crypto?.subtle) return null;
  try {
    const input = JSON.stringify([
      info?.profile,
      req.head,
      req.head === "candidate" ? candidateRevision : 0,
      req.max_tokens,
      req.history,
      req.message,
    ]);
    const hash = await crypto.subtle.digest(
      "SHA-256",
      new TextEncoder().encode(input),
    );
    return Array.from(new Uint8Array(hash), (b) =>
      b.toString(16).padStart(2, "0"),
    ).join("");
  } catch {
    return null;
  }
}
function rememberRun(data, req, key) {
  if (data.mode !== "chat") {
    lastRun = null;
    renderBaseline();
    return;
  }
  const run = {
    key,
    strategy: req.strategy,
    head: req.head,
    revision: req.head === "candidate" ? candidateRevision : 0,
    profile: info?.profile || "unknown",
    tokens: data.generated_tokens,
    seconds: data.policy_seconds,
    attempts: data.attempts.length,
    model: data.selected.model,
    reward: data.attempts[data.selected_index].reward,
    threshold: req.threshold,
    maxTokens: req.max_tokens,
  };
  runs.push(run);
  if (runs.length > maxRuns) runs.shift();
  lastRun = run;
  renderBaseline();
  renderSession();
}
function metricBlock(label, value, detail) {
  const n = node("div", "comparison-metric");
  n.append(
    node("small", "", label),
    node("b", "", value),
    node("p", "", detail),
  );
  return n;
}
function bar(label, value, max, valueText, accent = false) {
  const row = node("div", "bar-row"),
    track = node("div", "track"),
    fill = node("div", "fill" + (accent ? " accent" : ""));
  fill.style.width =
    (max > 0 && finite(value)
      ? Math.max(0, Math.min(100, (100 * value) / max))
      : 0) + "%";
  track.append(fill);
  row.append(node("span", "", label), track, node("b", "", valueText));
  return row;
}
function renderBaseline() {
  const target = $("baselineComparison");
  target.replaceChildren();
  const key = lastRun?.key;
  if (
    !lastRun ||
    !key ||
    !["small", "reject", "adaptive"].includes(lastRun.strategy)
  ) {
    target.append(
      node(
        "div",
        "trace-placeholder",
        "Run a 135M baseline, then repeat the same prompt with Reward rejection or Adaptive escalation in a new conversation. Matching requires identical settings and history.",
      ),
    );
    return;
  }
  const matches = runs.filter((r) => r.key === key);
  const baseline =
    lastRun.strategy === "small"
      ? lastRun
      : matches.findLast((r) => r.strategy === "small");
  const experiment = isThreshold(lastRun.strategy)
    ? lastRun
    : matches.findLast((r) => isThreshold(r.strategy));
  if (!baseline || !experiment) {
    target.append(
      node(
        "div",
        "trace-placeholder",
        lastRun.strategy === "small"
          ? "Baseline recorded. Start a new conversation, select Reward rejection or Adaptive escalation, and repeat the identical prompt."
          : "No matching 135M baseline found in this session. Start a new conversation, select 135M baseline, and repeat the identical prompt with unchanged token cap and reward head.",
      ),
    );
    return;
  }
  target.append(
    node(
      "p",
      "hint",
      strategies[experiment.strategy] +
        " vs. 135M baseline · Threshold " +
        num(experiment.threshold, 4) +
        " · " +
        headName(experiment) +
        " reward head",
    ),
  );
  const deltaTime = ratio(
      experiment.seconds - baseline.seconds,
      baseline.seconds,
    ),
    deltaTokens = ratio(experiment.tokens - baseline.tokens, baseline.tokens),
    grid = node("div", "compare-grid");
  grid.append(
    metricBlock(
      "Policy time difference",
      deltaTime === null ? "—" : signed(deltaTime * 100, 1, "%"),
      num(baseline.seconds) + " s → " + num(experiment.seconds) + " s",
    ),
    metricBlock(
      "Generated token difference",
      deltaTokens === null ? "—" : signed(deltaTokens * 100, 1, "%"),
      baseline.tokens + " → " + experiment.tokens + " tokens",
    ),
    metricBlock(
      "Selected reward difference",
      signed(experiment.reward - baseline.reward, 4),
      num(baseline.reward, 3) + " → " + num(experiment.reward, 3),
    ),
    metricBlock(
      "Candidate count",
      baseline.attempts + " → " + experiment.attempts,
      "Generation attempts",
    ),
  );
  target.append(grid, node("h3", "bar-title", "Measured policy time"));
  const maxTime = Math.max(baseline.seconds, experiment.seconds),
    maxTokens = Math.max(baseline.tokens, experiment.tokens);
  target.append(
    bar("Baseline", baseline.seconds, maxTime, num(baseline.seconds) + " s"),
    bar(
      "Experiment",
      experiment.seconds,
      maxTime,
      num(experiment.seconds) + " s",
      true,
    ),
    node("h3", "bar-title", "Generated tokens"),
    bar("Baseline", baseline.tokens, maxTokens, baseline.tokens),
    bar("Experiment", experiment.tokens, maxTokens, experiment.tokens, true),
  );
}
function median(values) {
  const sorted = [...values].sort((a, b) => a - b),
    n = sorted.length,
    center = Math.floor(n / 2);
  return n % 2 ? sorted[center] : (sorted[center - 1] + sorted[center]) / 2;
}
function nearestRank(values, p) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.ceil(p * sorted.length) - 1];
}
function sessionLabel(run) {
  return (
    strategies[run.strategy] +
    " / " +
    headName(run) +
    " · cap " +
    run.maxTokens +
    (isThreshold(run.strategy) ? " · threshold " + run.threshold : "")
  );
}
function renderSessionCharts(groups) {
  const target = $("sessionCharts");
  target.replaceChildren();
  if (!groups.length) return;
  for (const [title, measure, format] of [
    ["Mean policy latency", (g) => g.seconds / g.n, (v) => num(v) + " s"],
    [
      "Aggregate policy throughput",
      (g) => ratio(g.tokens, g.seconds),
      (v) => num(v, 1) + " t/s",
    ],
    ["Additional candidate rate", (g) => g.extra / g.n, (v) => pct(v)],
  ]) {
    const card = node("div", "session-chart");
    card.append(node("h3", "", title));
    const max =
      title === "Additional candidate rate"
        ? 1
        : Math.max(...groups.map(measure));
    for (const g of groups) {
      const value = measure(g);
      card.append(bar(sessionLabel(g.r), value, max, format(value), true));
    }
    target.append(card);
  }
}
function renderSession() {
  const body = $("sessionRows");
  body.replaceChildren();
  const groups = new Map();
  for (const r of runs) {
    const key = JSON.stringify([
      r.profile,
      r.strategy,
      r.head,
      r.revision,
      r.maxTokens,
      isThreshold(r.strategy) ? r.threshold : null,
    ]);
    if (!groups.has(key))
      groups.set(key, {
        r,
        n: 0,
        seconds: 0,
        tokens: 0,
        extra: 0,
        times: [],
        models: new Map(),
      });
    const g = groups.get(key);
    g.n++;
    g.seconds += r.seconds;
    g.tokens += r.tokens;
    g.extra += Number(r.attempts > 1);
    g.times.push(r.seconds);
    g.models.set(r.model, (g.models.get(r.model) || 0) + 1);
  }
  if (!groups.size) {
    const row = node("tr", ""),
      cell = node("td", "", "No conversation runs yet.");
    cell.colSpan = 9;
    cell.style.textAlign = "left";
    row.append(cell);
    body.append(row);
  } else
    for (const g of groups.values()) {
      const r = g.r,
        row = node("tr", "");
      for (const v of [
        sessionLabel(r) + " · " + r.profile,
        g.n,
        num(g.seconds / g.n) + " s",
        num(median(g.times)) + " s",
        g.n >= 20 ? num(nearestRank(g.times, 0.95)) + " s" : "—",
        num(g.tokens / g.n, 1),
        isThreshold(r.strategy) ? pct(g.extra / g.n) : "—",
        num(ratio(g.tokens, g.seconds), 1),
        [...g.models].map(([name, count]) => name + ": " + count).join(", "),
      ])
        row.append(node("td", "", v));
      body.append(row);
    }
  renderSessionCharts([...groups.values()]);
  text(
    "sessionNote",
    runs.length +
      " recorded conversation runs (up to " +
      maxRuns +
      " latest). In-memory only; refresh clears these observations. Mixed workloads are descriptive, not a fair policy benchmark.",
  );
  $("clearMetrics").disabled = busy || !runs.length;
}

function renderComparison(data, message) {
  pending = { data, message };
  const p = $("comparison");
  p.hidden = false;
  p.replaceChildren();
  p.append(
    node(
      "h2",
      "",
      data.mode === "retry" ? "Retry comparison" : "Blind comparison",
    ),
  );
  const pair = node("div", "pair");
  for (const side of ["A", "B"]) {
    const c = node("div", "candidate"),
      label =
        data.mode === "retry"
          ? side === "A"
            ? "Original A"
            : "Alternative B"
          : "Response " + side;
    c.append(
      node("h3", "", label),
      node("p", "", data[side] || "(empty output)"),
    );
    const b = node("button", "btn primary", "Choose " + side + " and continue");
    b.type = "button";
    b.onclick = () => choose(side);
    c.append(b);
    pair.append(c);
  }
  const tie = node("button", "btn full", "Tie / no preference");
  tie.type = "button";
  tie.onclick = () => choose("TIE");
  p.append(
    pair,
    tie,
    node(
      "p",
      "hint",
      data.stored
        ? "Opted-in comparison. Choosing a response records a preference."
        : "Not recorded: consent absent or responses identical/empty. You may still choose a response.",
    ),
  );
  updateControls();
}
async function choose(side) {
  if (!pending || busy) return;
  const { data, message } = pending;
  setBusy(true, "Recording selection…");
  text("error", "");
  try {
    if (data.comparison_id && $("consent").checked)
      await api("/vote", {
        comparison_id: data.comparison_id,
        winner: side,
        consent: true,
      });
    if (side !== "TIE") addPair(message, data[side]);
    pending = null;
    $("comparison").hidden = true;
    $("comparison").replaceChildren();
    $("message").value = "";
    await refresh();
  } catch (e) {
    text("error", e.message);
  } finally {
    setBusy(false);
  }
}
$("sendForm").onsubmit = async (e) => {
  e.preventDefault();
  if (busy || pending || !info) return;
  const message = $("message").value.trim();
  if (!message) return;
  const req = {
    history: history.slice(-24),
    message,
    strategy: $("strategy").value,
    mode: $("mode").value,
    head: $("head").value,
    threshold: Number($("threshold").value),
    max_tokens: Number($("tokens").value),
    consent: $("consent").checked,
  };
  if (!$("tokens").checkValidity() || !$("threshold").checkValidity()) {
    $("tokens").reportValidity();
    $("threshold").reportValidity();
    return;
  }
  setBusy(true, "Generating with local model weights…");
  text("error", "");
  try {
    const key = req.mode === "chat" ? await matchKey(req) : null;
    const data = await api("/turn", req);
    renderTrace(data, req);
    rememberRun(data, req, key);
    if (data.mode === "chat") {
      addPair(message, data.selected.text);
      $("message").value = "";
    } else renderComparison(data, message);
    await refresh();
  } catch (e) {
    text("error", e.message);
  } finally {
    setBusy(false);
  }
};
$("clear").onclick = () => {
  if (busy) return;
  history = [];
  pending = null;
  $("comparison").hidden = true;
  $("comparison").replaceChildren();
  renderHistory();
  text("error", "");
  setBusy(false);
};
$("strategy").onchange = updateHints;
$("mode").onchange = updateHints;
$("collect").onclick = () => {
  if (busy || pending || !info) return;
  $("mode").value = "blind";
  updateHints();
  $("settings").scrollIntoView({ block: "start" });
  $("consent").focus();
};
$("clearMetrics").onclick = () => {
  if (busy) return;
  runs = [];
  lastRun = null;
  renderBaseline();
  renderSession();
};
$("copySetup").onclick = async () => {
  try {
    await navigator.clipboard.writeText(fullCommands);
    text("copyStatus", "Commands copied.");
  } catch {
    text("copyStatus", "Copy the commands manually from the box above.");
  }
};

function renderTraining(r) {
  const panel = $("training");
  panel.replaceChildren();
  const section = node("div", "training-result");
  section.append(
    node("h3", "", "Candidate checkpoint saved"),
    node(
      "p",
      "compact",
      "Original reward head retained. Fit / validation / holdout pairs: " +
        r.pair_counts.join(" / ") +
        ". Distinct groups: " +
        r.group_counts.join(" / ") +
        ".",
    ),
  );
  const grid = node("div", "compare-grid");
  grid.append(
    metricBlock(
      "Held-out accuracy",
      pct(r.baseline_test_accuracy) + " → " + pct(r.candidate_test_accuracy),
      signed(
        (r.candidate_test_accuracy - r.baseline_test_accuracy) * 100,
        1,
        " pp",
      ) + " change",
    ),
    metricBlock(
      "Validation accuracy",
      pct(r.baseline_validation_accuracy) +
        " → " +
        pct(r.candidate_validation_accuracy),
      signed(
        (r.candidate_validation_accuracy - r.baseline_validation_accuracy) *
          100,
        1,
        " pp",
      ) + " change",
    ),
  );
  section.append(
    grid,
    node("h3", "bar-title", "Held-out preference accuracy"),
    bar("Original", r.baseline_test_accuracy, 1, pct(r.baseline_test_accuracy)),
    bar(
      "Candidate",
      r.candidate_test_accuracy,
      1,
      pct(r.candidate_test_accuracy),
      true,
    ),
    node("h3", "bar-title", "Training loss by epoch"),
  );
  const loss = node("div", "loss-grid"),
    maxLoss = Math.max(...r.train_loss);
  for (const [i, v] of r.train_loss.entries()) {
    const b = node("div", "loss-item");
    const column = node("div", "loss-column"),
      fill = node("div", "loss-fill");
    fill.style.height = (maxLoss > 0 ? (100 * v) / maxLoss : 0) + "%";
    column.append(fill);
    b.append(
      node("b", "", num(v, 4)),
      column,
      node("small", "", "Epoch " + (i + 1)),
    );
    loss.append(b);
  }
  section.append(
    loss,
    node(
      "p",
      "hint",
      "Fit-pair loss: " +
        num(r.train_loss[0], 4) +
        " → " +
        num(r.train_loss.at(-1), 4) +
        ". Lower fit loss alone does not establish better held-out performance.",
    ),
  );
  const counts = Object.entries(r.source_counts || {})
    .map(([source, count]) => source.replaceAll("_", " ") + ": " + count)
    .join(" · ");
  if (counts)
    section.append(node("p", "compact", "Preference sources: " + counts));
  section.append(node("p", "note warn", r.warning));
  panel.append(section);
}
$("train").onclick = async () => {
  if (busy || pending || !info || info.unique_prompt_groups < 12) return;
  setBusy(true, "Training a new reward head; this may take a few minutes…");
  text("trainingError", "");
  try {
    const r = await api("/train", {});
    candidateRevision++;
    renderTraining(r);
    await refresh();
  } catch (e) {
    text("trainingError", e.message);
  } finally {
    setBusy(false);
  }
};
refresh();
