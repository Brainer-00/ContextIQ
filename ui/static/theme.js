"use strict";
try {
  const saved = localStorage.getItem("contextiq-theme");
  document.documentElement.dataset.theme = ["light", "dark"].includes(saved)
    ? saved : (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
} catch {
  document.documentElement.dataset.theme = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}
