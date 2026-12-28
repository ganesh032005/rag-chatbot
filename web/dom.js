// Small helpers for building the page. Text always goes in as text, never as HTML,
// so nothing a document, user or LLM writes can run as code.

export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (key === "class") el.className = value;
    else if (key in el && key !== "list" && key !== "form") el[key] = value;
    else el.setAttribute(key, value === true ? "" : value);
  }
  return fill(el, ...children);
}

/** Replaces what is inside an element. Skips null, undefined and false, so `test && node` works. */
export function fill(el, ...children) {
  el.replaceChildren(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}

const ICONS = {
  plus: "M12 5v14M5 12h14",
  chat: "M4 5h16v11H9l-5 4z",
  library: "M5 4h5v16H5zM10 4h4v16h-4zM15 5l4-1 3 15-4 1z",
  send: "M12 19V5M6 11l6-6 6 6",
  stop: "M7 7h10v10H7z",
  clip: "M20 11l-8.5 8.5a5 5 0 0 1-7-7L13 4a3.3 3.3 0 0 1 4.700 4.700l-8.500 8.500a1.700 1.700 0 0 1-2.400-2.400L14.500 7",
  search: "M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM16 16l5 5",
  copy: "M9 9h11v11H9zM5 15H4V4h11v1",
  check: "M5 13l4 4L19 7",
  up: "M7 11v9H4v-9zM7 11l4-8a2 2 0 0 1 3 2l-1 5h6a2 2 0 0 1 2 2.400l-1.300 6A2 2 0 0 1 17.700 20H7",
  down: "M17 13V4h3v9zM17 13l-4 8a2 2 0 0 1-3-2l1-5H5a2 2 0 0 1-2-2.400l1.300-6A2 2 0 0 1 6.300 4H17",
  retry: "M4 12a8 8 0 1 1 2.500 5.800M4 20v-5h5",
  close: "M6 6l12 12M18 6L6 18",
  menu: "M4 7h16M4 12h16M4 17h16",
  edit: "M4 20l1-5L16 4l4 4L9 19z",
  trash: "M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13",
  sources: "M5 4h14v16H5zM9 9h6M9 13h6",
  filter: "M4 6h16M7 12h10M10 18h4",
  download: "M12 4v11M7 11l5 5 5-5M5 20h14",
  file: "M6 3h8l5 5v13H6zM14 3v5h5",
  warn: "M12 4l9 16H3zM12 10v4M12 17v.5",
};

export function icon(name) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", ICONS[name]);
  svg.append(path);
  return svg;
}

export const iconButton = (name, label, onclick, props = {}) =>
  h("button", { type: "button", class: "icon-btn", title: label, "aria-label": label, onclick, ...props }, icon(name));

export function toast(message, kind = "info") {
  const el = h("div", { class: `toast ${kind}` }, message);
  document.getElementById("toasts").append(el);
  setTimeout(() => el.remove(), 5000);
}

/** Opens a dialog and resolves with what `build` passes to `close`, or undefined if dismissed. */
export function dialog(title, build) {
  return new Promise((resolve) => {
    const el = h("dialog", { "aria-label": title });
    const close = (value) => { el.close(); resolve(value); el.remove(); };
    el.append(
      h("header", {}, h("h2", {}, title), iconButton("close", "Close", () => close())),
      build(close),
    );
    el.addEventListener("cancel", (e) => { e.preventDefault(); close(); });
    el.addEventListener("click", (e) => { if (e.target === el) close(); });
    document.body.append(el);
    el.showModal();
  });
}

export const confirmDialog = (title, text, action) =>
  dialog(title, (close) => h("div", { class: "stack" },
    h("p", {}, text),
    h("div", { class: "row end" },
      h("button", { type: "button", class: "btn", onclick: () => close(false) }, "Cancel"),
      h("button", { type: "button", class: "btn danger", onclick: () => close(true) }, action))));
