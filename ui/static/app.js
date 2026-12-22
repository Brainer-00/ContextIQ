import {$, el, icon, pct, label, names, badge, bar, feeling, panel, request} from "./components.js";
import {renderResearch} from "./research.js";

const examples = [
  ["Declined payment", "card", "My card payment was declined and I am worried."],
  ["Missing transfer", "transfer", "My transfer went through but the recipient never received the money. I am really worried."],
  ["ATM problem", "lock", "I am furious because the ATM swallowed my card."],
  ["Refund received", "check", "Thank you, my refund finally arrived!"],
  ["Change PIN", "hash", "How do I change my banking PIN?"],
  ["Outside banking", "globe", "I lost my dog yesterday and I feel devastated."],
];
const message = $("#message"), form = $("#message-form"), button = $("#analyze-button");
const results = $("#decision-results"), details = $("#emotion-details"), error = $("#form-error");
const mode = () => $('input[name="mode"]:checked').value;
let generation = 0, controller, research;

function reset() {
  generation++;
  controller?.abort();
  button.disabled = false;
  button.firstElementChild.textContent = "Analyze message";
  $("#result-panel").setAttribute("aria-busy", "false");
  results.hidden = details.hidden = $("#result-mode").hidden = error.hidden = true;
  results.replaceChildren();
  details.replaceChildren();
  $("#empty-result").hidden = false;
}

function updateCount() {
  $("#word-count").textContent = message.value.length.toLocaleString() + " / 4,000 characters";
}
for (const [title, glyph, text] of examples) {
  const example = el("button", "example", icon(glyph), el("span", "", title), icon("arrow"));
  example.type = "button";
  example.addEventListener("click", () => { reset(); message.value = text; updateCount(); message.focus(); });
  $("#examples").append(example);
}
message.addEventListener("input", () => { updateCount(); reset(); });
$("#clear-message").addEventListener("click", () => { message.value = ""; updateCount(); reset(); message.focus(); });
form.addEventListener("change", event => {
  if (event.target.name !== "mode") return;
  reset();
  $("#mode-help").textContent = mode() === "strict" ? "Higher precision priority; more messages may need review." : "More coverage while withholding uncertain classifications.";
});
message.addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") { event.preventDefault(); form.requestSubmit(); }
});

function resultHeader(title, glyph, status) {
  return el("div", "result-label", el("span", "", icon(glyph), title), status);
}
function evidence(title, value) {
  return el("div", "evidence-row", el("span", "", title), el("strong", "", value));
}
function modelCard(name, result) {
  return el("div", "model-card", el("div", "model-name " + name, icon(name === "mlp" ? "layers" : "branch"), names[name]),
    el("strong", "", pct(result.score)), el("p", "", label(result.label)), bar(result.score, name));
}
function scoreList(items, useFaces = false) {
  return el("div", "score-list", items.map(item => el("div", "score-row " + (useFaces ? item.label : ""),
    useFaces ? feeling(item) : el("span", "", item.display || label(item.label)), bar(item.score), el("strong", "", pct(item.score)))));
}

function show(data, selectedMode) {
  const intent = data.intent, emotion = data.emotion;
  const exact = intent.suggestion_level === "exact", topic = intent.suggestion_level === "topic";
  const accepted = exact ? label(intent.suggested) : topic ? intent.topic : "No supported intent";
  const status = exact ? badge("Exact suggestion", "good", "check") : topic ? badge("Broader topic", "topic", "layers") : badge("Needs review", "warn", "alert");
  const models = Object.entries(intent.models || {}).map(([name, result]) => modelCard(name, result));
  const diagnostics = [];
  if (intent.topic && exact) diagnostics.push(evidence("Banking topic", intent.topic));
  if (Number.isFinite(intent.scope_score)) diagnostics.push(evidence("Banking scope score", pct(intent.scope_score)));
  if (Number.isFinite(intent.evidence_score)) diagnostics.push(evidence("Exact-intent evidence", pct(intent.evidence_score)));
  if (Number.isFinite(intent.topic_score)) diagnostics.push(evidence("Topic evidence", pct(intent.topic_score)));
  if (intent.normalized_text) diagnostics.push(evidence("Spelling recovery", intent.normalized_text));
  if (intent.multiple_requests) diagnostics.push(evidence("Multiple requests", "Detected"));
  const intentSection = el("section", "result-section", resultHeader("Banking intent", "card", status),
    el("h3", "result-title", accepted), el("p", "reason", intent.reason),
    models.length ? el("div", "model-grid", models) : null,
    models.length ? el("p", "muted small", "Raw model candidates and scores, not final decisions.") : null,
    diagnostics.length ? el("div", "evidence", diagnostics) : null);
  const suggested = emotion.suggested || [];
  const emotionSection = el("section", "result-section",
    resultHeader("Emotion in text", "heart", suggested.length ? badge("Supported emotion", "good", "check") : badge("Needs review", "warn", "alert")),
    el("h3", "result-title", suggested.length ? suggested.map(feeling) : "No supported emotion"),
    el("p", "reason", emotion.reason));
  results.replaceChildren(intentSection, emotionSection);
  results.hidden = false;
  $("#empty-result").hidden = true;
  $("#result-mode").textContent = label(selectedMode);
  $("#result-mode").hidden = false;
  if (emotion.scores?.length) {
    const fine = emotion.fine_scores || [];
    details.replaceChildren(panel("Emotion evidence", "heart",
      el("p", "muted small", "Family and fine-label scores are independent evidence, not percentages of a person's emotions or a distribution that must sum to 100%."),
      el("div", "emotion-grid",
        el("div", "", el("h3", "", "Emotion families"), scoreList(emotion.scores, true)),
        el("div", "", el("h3", "", "Leading fine labels"), scoreList(fine, true),
          Number.isFinite(emotion.neutral_evidence) ? el("div", "evidence", evidence("Neutral specialist evidence", pct(emotion.neutral_evidence))) : null))));
    details.hidden = false;
  }
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  reset();
  const text = message.value.trim(), selectedMode = mode();
  if (!text) { error.textContent = "Enter a message to analyze."; error.hidden = false; message.focus(); return; }
  const current = generation;
  controller = new AbortController();
  button.disabled = true;
  button.firstElementChild.textContent = "Analyzing…";
  $("#result-panel").setAttribute("aria-busy", "true");
  try {
    const data = await request("/api/analyze", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({message:text, mode:selectedMode}), signal:controller.signal});
    if (current === generation) show(data, selectedMode);
  } catch (err) {
    if (current === generation) { error.textContent = err.message; error.hidden = false; }
  } finally {
    if (current === generation) {
      button.disabled = false;
      button.firstElementChild.textContent = "Analyze message";
      $("#result-panel").setAttribute("aria-busy", "false");
    }
  }
});

function themeUI() {
  const dark = document.documentElement.dataset.theme === "dark";
  const toggle = $("#theme");
  toggle.replaceChildren(icon(dark ? "sun" : "moon"), el("span", "", dark ? "Light mode" : "Dark mode"));
  toggle.setAttribute("aria-label", dark ? "Switch to light mode" : "Switch to dark mode");
}
$("#theme").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("contextiq-theme", next); } catch {}
  themeUI();
  document.dispatchEvent(new Event("themechange"));
});
themeUI();

async function navigate() {
  const links = [...document.querySelectorAll("[data-view]")];
  const key = links.some(link => link.dataset.view === location.hash.slice(1)) ? location.hash.slice(1) : "analyzer";
  for (const link of links) {
    if (link.dataset.view === key) {
      link.setAttribute("aria-current", "page");
      $("#breadcrumb").textContent = link.textContent.trim();
    } else link.removeAttribute("aria-current");
  }
  for (const view of document.querySelectorAll(".view")) view.hidden = view.id !== key;
  window.scrollTo(0, 0);
  if (key !== "analyzer") {
    try {
      research ||= request("/api/experiment");
      const data = await research;
      if ($("#" + key + "-content").dataset.ready !== "true") {
        renderResearch(key, data);
        $("#" + key + "-content").dataset.ready = "true";
      }
    } catch (err) {
      research = null;
      $("#" + key + "-content").replaceChildren(el("div", "panel error", err.message));
    }
  }
}
window.addEventListener("hashchange", navigate);
navigate();
updateCount();
request("/api/status").then(status => {
  if (!status.models_present) { $("#model-error").textContent = "Model files are missing. Extract the final ContextIQ model archive into the repository before analyzing."; $("#model-error").hidden = false; }
}).catch(() => { $("#model-error").textContent = "The local backend is unavailable."; $("#model-error").hidden = false; });
