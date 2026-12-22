export const $ = (selector, root = document) => root.querySelector(selector);
export const pct = value => Number.isFinite(value) ? (100 * value).toFixed(2) + "%" : "—";
export const num = value => Number.isFinite(value) ? value.toLocaleString("en-US") : "—";
export const label = value => value ? value.replaceAll("_", " ").replace(/^./, c => c.toUpperCase()) : "—";
export const names = {mlp: "MLP", cnn: "1D CNN"};

export function el(tag, cls, ...children) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  for (const child of children.flat()) if (child !== null && child !== undefined) node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  return node;
}

export function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "#i-" + name);
  svg.setAttribute("aria-hidden", "true");
  svg.append(use);
  return svg;
}

export function panel(title, glyph, ...children) {
  return el("section", "panel", el("div", "panel-heading", el("h2", "", icon(glyph), title)), ...children);
}

export function table(headers, rows) {
  return el("div", "table-wrap", el("table", "",
    el("thead", "", el("tr", "", headers.map(h => el("th", "", h)))),
    el("tbody", "", rows.map(row => el("tr", "", row.map(c => el("td", "", c)))))));
}

export function bar(value, cls = "") {
  const fill = el("div", "fill " + cls);
  fill.style.width = Math.max(0, Math.min(100, Number.isFinite(value) ? value * 100 : 0)) + "%";
  return el("div", "track", fill);
}

export function badge(text, cls, glyph) {
  return el("span", "badge " + cls, icon(glyph), text);
}

export function metric(title, value, note, glyph = "compare") {
  return el("div", "metric", icon(glyph), el("span", "", title), el("strong", "", value), el("p", "", note));
}

export function row(title, value, cls, formatted = pct(value)) {
  return el("div", "chart-row", el("span", "", title), bar(value, cls), el("strong", "", formatted));
}

const families = {
  anger: ["anger","annoyance","disapproval"], disgust: ["disgust"],
  fear: ["fear","nervousness"], joy: ["joy","amusement","approval","excitement","gratitude","love","optimism","relief","pride","admiration","desire","caring"],
  neutral: ["neutral"], sadness: ["sadness","disappointment","embarrassment","grief","remorse"],
  surprise: ["surprise","realization","confusion","curiosity"]
};
export function feeling(item) {
  const family = Object.keys(families).find(name => families[name].includes(item.label));
  return el("span", "feeling " + (family || ""), family ? icon(family) : null, item.display || label(item.label));
}

export function note(message) {
  return el("div", "notice", icon("info"), el("p", "", message));
}

export async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Check the message and try again.");
  return data;
}
