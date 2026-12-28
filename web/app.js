import { api, whenSignedOut } from "./api.js";
import { confirmDialog, dialog, fill, h, icon, iconButton, toast } from "./dom.js";
import { renderMarkdown } from "./markdown.js";

const root = document.getElementById("root");
const state = {
  config: null, user: null,
  conversations: [], documents: [],
  view: "chat",        // "chat" or "library"
  conv: null,          // the open conversation, or null for a new chat
  messages: [],
  scope: new Set(),    // document ids to search; empty means all
  live: null,          // the answer being written: { convId, messages, controller }
  panel: null,         // the source panel: { message, n }
  filter: "",
};
let ui = {};           // the main page areas, created by renderApp()

const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const report = (e) => toast(e.message, "error");
const readyDocs = () => state.documents.filter((d) => d.status === "ready");
const finePointer = matchMedia("(pointer: fine)").matches;

// ------------------------------------------------------------------ start up
async function start() {
  try {
    state.config = await api.config();
  } catch (e) {
    fill(root, h("main", { class: "fatal" }, h("h1", {}, "The app isn't available"), h("p", {}, e.message),
      h("button", { class: "btn primary", onclick: () => location.reload() }, "Try again")));
    return;
  }
  document.title = state.config.app_name;
  whenSignedOut(() => { if (state.user) toast("Your session has ended. Sign in again."); signedOut(); });
  try {
    state.user = await api.me();
  } catch {
    return renderAuth("login");
  }
  await signedIn();
}

async function signedIn() {
  renderApp();
  try {
    [state.conversations, state.documents] = await Promise.all([api.conversations(), api.documents()]);
  } catch (e) { report(e); }
  drawSidebar();
  await route();
  watchDocuments();
}

function signedOut() {
  state.live?.controller.abort();
  Object.assign(state, { user: null, conversations: [], documents: [], conv: null, messages: [], live: null, panel: null,
    scope: new Set(), filter: "" });
  renderAuth("login");
}

const brand = () => h("span", { class: "brand" }, h("img", { src: "icon.svg", alt: "", width: 28, height: 28 }), state.config.app_name);

// ------------------------------------------------------------------- sign in
function renderAuth(mode) {
  document.title = state.config.app_name;
  const signup = mode === "signup";
  const error = h("p", { class: "form-error", role: "alert" });
  const submit = h("button", { class: "btn primary wide" }, signup ? "Create account" : "Sign in");
  const field = (label, name, props) => h("label", { class: "field" }, label, h("input", { name, required: true, ...props }));
  const form = h("form", {
    class: "auth-form",
    async onsubmit(e) {
      e.preventDefault();
      error.textContent = "";
      submit.disabled = true;
      try {
        state.user = await api[mode](Object.fromEntries(new FormData(form)));
        await signedIn();
      } catch (err) {
        error.textContent = err.message;
        submit.disabled = false;
      }
    },
  },
    h("h1", {}, signup ? "Create your account" : "Sign in"),
    h("p", { class: "muted" }, signup ? "Your documents and chats are visible only to you." : "Pick up where you left off."),
    signup && field("Name", "name", { autocomplete: "name", maxLength: 60 }),
    field("Work email", "email", { type: "email", autocomplete: "email" }),
    field("Password", "password", signup
      ? { type: "password", autocomplete: "new-password", minLength: 8, maxLength: 128 }
      : { type: "password", autocomplete: "current-password" }),
    signup && h("p", { class: "hint" }, "Use at least 8 characters."),
    error, submit,
    (signup || state.config.allow_signup) && h("p", { class: "switch" }, signup ? "Already have an account? " : "New here? ",
      h("button", { type: "button", class: "link", onclick: () => renderAuth(signup ? "login" : "signup") },
        signup ? "Sign in" : "Create an account")));

  fill(root, h("div", { class: "auth" },
    h("main", {}, brand(), form),
    h("aside", { "aria-hidden": "true" },
      h("p", { class: "claim" }, "Answers you can check, from your own documents."),
      h("div", { class: "art" },
        h("div", { class: "paper" },
          h("b", {}, "Travel policy"), h("i"), h("i"), h("i", { class: "short" }),
          h("p", {}, h("mark", {}, "Rail tickets booked 14 days ahead need no approval.")),
          h("i"), h("i"), h("i", { class: "short" }), h("span", {}, "Page 7")),
        h("div", { class: "bubble" },
          h("p", {}, "You don't need approval if you book the train at least 14 days ahead ", h("span", { class: "cite" }, "1")),
          h("span", { class: "chip" }, icon("file"), "travel-policy.pdf, p. 7"))))));
  if (finePointer) form.querySelector("input").focus();
}

// ---------------------------------------------------------------- page frame
function renderApp() {
  ui = {
    sidebar: h("nav", { class: "sidebar", "aria-label": "Chats" }),
    main: h("main", { class: "main" }),
    panel: h("aside", { class: "panel", hidden: true, "aria-label": "Sources" }),
  };
  fill(root, h("div", { class: "app" }, ui.sidebar,
    h("div", { class: "scrim", onclick: () => toggleMenu(false) }), ui.main, ui.panel));
}

const toggleMenu = (open) => ui.sidebar.parentElement.classList.toggle("menu-open", open);

async function route() {
  if (!state.user) return;
  toggleMenu(false);
  state.panel = null;
  const id = location.hash.match(/^#\/c\/(\w+)$/)?.[1];
  state.view = location.hash === "#/library" ? "library" : "chat";
  if (state.view === "chat") {
    state.conv = null;
    state.messages = [];
    if (id && state.live?.convId === id) {
      state.conv = state.conversations.find((c) => c.id === id);
      state.messages = state.live.messages;
    } else if (id) {
      try {
        const { messages, ...conv } = await api.conversation(id);
        if (!location.hash.endsWith(id)) return; // another chat was opened meanwhile
        state.conv = conv;
        state.messages = messages;
      } catch (e) {
        report(e);
        history.replaceState(null, "", "#/");
      }
    }
  }
  drawSidebar();
  drawMain();
  drawPanel();
}
addEventListener("hashchange", route);

function newChat() {
  if (location.hash === "#/" || location.hash === "") route();
  else location.hash = "#/";
}

// ------------------------------------------------------------------- sidebar
function dayGroup(iso) {
  const day = (d) => new Date(d.getFullYear(), d.getMonth(), d.getDate());
  const age = Math.round((day(new Date()) - day(new Date(iso))) / 86400000);
  return age <= 0 ? "Today" : age === 1 ? "Yesterday" : age <= 7 ? "Last 7 days" : "Older";
}

function drawSidebar() {
  const list = h("div", { class: "chats" });
  const drawList = () => {
    const q = state.filter.toLowerCase();
    const found = state.conversations.filter((c) => c.title.toLowerCase().includes(q));
    let group = "";
    fill(list, ...found.flatMap((c) => {
      const g = dayGroup(c.updated_at);
      const heading = g !== group && h("h2", {}, g);
      group = g;
      const current = state.view === "chat" && state.conv?.id === c.id;
      return [heading, h("div", { class: `chat-row${current ? " current" : ""}` },
        h("a", { href: `#/c/${c.id}`, title: c.title, "aria-current": current ? "page" : null }, c.title),
        iconButton("edit", `Rename ${c.title}`, () => renameChat(c)),
        iconButton("trash", `Delete ${c.title}`, () => deleteChat(c)))].filter(Boolean);
    }));
    if (!found.length) list.append(h("p", { class: "muted empty" }, q ? "No chats match your search." : "Your chats will appear here."));
  };
  const processing = state.documents.filter((d) => d.status === "processing").length;
  fill(ui.sidebar,
    h("div", { class: "side-top" }, brand(), iconButton("close", "Close menu", () => toggleMenu(false), { class: "icon-btn only-small" })),
    h("button", { class: "btn primary wide", onclick: newChat }, icon("plus"), "New chat"),
    h("a", { class: `nav-link${state.view === "library" ? " current" : ""}`, href: "#/library" }, icon("library"), "Documents",
      h("span", { class: "count" }, processing ? h("span", { class: "spinner", title: "Reading documents" }) : state.documents.length || "")),
    state.conversations.length > 5 && h("label", { class: "search" }, icon("search"),
      h("input", { type: "search", placeholder: "Search chats", "aria-label": "Search chats", value: state.filter,
        oninput: (e) => { state.filter = e.target.value; drawList(); } })),
    list,
    h("button", { class: "account", onclick: openSettings },
      h("span", { class: "avatar" }, state.user.name.trim()[0].toUpperCase()),
      h("span", {}, h("b", {}, state.user.name), h("small", {}, state.user.email))));
  drawList();
}

async function renameChat(conv) {
  const title = await dialog("Rename chat", (close) => {
    const input = h("input", { value: conv.title, maxLength: 100, required: true, "aria-label": "Chat name" });
    return h("form", { class: "stack", onsubmit: (e) => { e.preventDefault(); close(input.value.trim()); } }, input,
      h("div", { class: "row end" }, h("button", { class: "btn primary" }, "Save name")));
  });
  if (!title || title === conv.title) return;
  try {
    await api.rename(conv.id, title);
    conv.title = title;
    if (state.conv?.id === conv.id) state.conv.title = title;
    drawSidebar();
    if (state.view === "chat") drawHeader();
  } catch (e) { report(e); }
}

async function deleteChat(conv) {
  if (!await confirmDialog("Delete this chat?", `"${conv.title}" and its answers will be deleted for good.`, "Delete chat")) return;
  try {
    if (state.live?.convId === conv.id) state.live.controller.abort();
    await api.deleteConversation(conv.id);
    state.conversations = state.conversations.filter((c) => c.id !== conv.id);
    if (state.conv?.id === conv.id) newChat(); else drawSidebar();
  } catch (e) { report(e); }
}

// ---------------------------------------------------------------------- main
function drawMain() {
  if (state.view === "library") return drawLibrary();
  ui.header = h("header", { class: "bar" });
  ui.thread = h("div", { class: "thread" });
  ui.scroller = h("div", { class: "scroller" }, ui.thread);
  ui.composer = h("div", { class: "composer" });
  fill(ui.main, ui.header, ui.scroller, ui.composer);
  drawHeader();
  drawThread();
  drawComposer();
  ui.scroller.scrollTop = ui.scroller.scrollHeight;
}

const menuButton = () => iconButton("menu", "Open menu", () => toggleMenu(true), { class: "icon-btn only-small" });

function drawHeader() {
  document.title = state.conv ? `${state.conv.title} | ${state.config.app_name}` : state.config.app_name;
  fill(ui.header, menuButton(), h("h1", {}, state.conv?.title ?? "New chat"),
    state.messages.length ? iconButton("download", "Download this chat", exportChat) : "");
}

function drawThread() {
  if (!state.messages.length) return fill(ui.thread, welcome());
  fill(ui.thread, ...state.messages.map(messageNode));
  const last = state.messages.at(-1);
  if (last.role === "user") { // the answer failed or was stopped before any text arrived
    ui.thread.append(h("div", { class: "msg notice" }, "This question has no answer yet.", retryButton()));
  }
}

function welcome() {
  const first = state.user.name.split(" ")[0];
  if (!state.documents.length) {
    return h("section", { class: "welcome" }, h("h2", {}, `Add a document to begin, ${first}`),
      h("p", { class: "muted" }, "Then ask questions in plain language. Every answer shows the page it came from."), dropzone());
  }
  // One question from each document in turn, so every document gets a chance to appear.
  const ideas = [0, 1, 2].flatMap((i) => readyDocs().map((d) => d.questions[i] && { q: d.questions[i], d })).filter(Boolean).slice(0, 4);
  return h("section", { class: "welcome" }, h("h2", {}, `What do you want to know, ${first}?`),
    h("p", { class: "muted" }, readyDocs().length ? `Answers come from your ${plural(readyDocs().length, "document")}.` : "Your documents are being read. This can take a minute."),
    ideas.length > 0 && h("div", { class: "ideas" }, ideas.map(({ q, d }) =>
      h("button", { type: "button", onclick: () => ask(q) }, q, h("small", {}, icon("file"), d.filename)))));
}

// ------------------------------------------------------------------ messages
function messageNode(m) {
  if (m.role === "user") return h("div", { class: "msg user" }, h("p", {}, m.content));
  m.node = h("article", { class: "msg assistant" });
  fillAnswer(m);
  return m.node;
}

const cite = (m) => (n) => (n >= 1 && n <= m.sources.length
  ? h("button", { type: "button", class: "cite", title: m.sources[n - 1].label, "aria-label": `Source ${n}: ${m.sources[n - 1].label}`,
    onclick: () => openSource(m, n) }, String(n))
  : null);

function fillAnswer(m) {
  const writing = m.status === "searching" || m.status === "writing";
  const isLast = state.messages.at(-1) === m;
  const parts = [];
  if (m.standalone) parts.push(h("p", { class: "searched" }, icon("search"), "Searched for: ", m.standalone));
  if (m.content) parts.push(h("div", { class: `prose${writing ? " writing" : ""}` }, renderMarkdown(m.content, cite(m))));
  else if (writing) {
    parts.push(h("p", { class: "progress" }, h("span", { class: "spinner" }),
      m.slow ? "Still waiting. The AI service is busy right now" : m.status === "searching" ? "Searching your documents" : m.sources.length ? `Reading ${plural(m.sources.length, "passage")}` : "Writing"));
  }
  if (m.status === "error") parts.push(h("p", { class: "msg-error", role: "alert" }, icon("warn"), m.error));
  if (m.status === "stopped") parts.push(h("p", { class: "muted small" }, "You stopped this answer."));
  if (!writing) {
    const used = m.sources.filter((s) => m.cited.includes(s.index));
    if (used.length) parts.push(h("div", { class: "chips" }, used.map((s) =>
      h("button", { type: "button", class: "chip", onclick: () => openSource(m, s.index) }, h("span", { class: "cite" }, s.index), s.label))));
    const vote = (value, name, label) => iconButton(name, label, () => rate(m, m.feedback === value ? 0 : value),
      { "aria-pressed": String(m.feedback === value) });
    parts.push(h("div", { class: "actions" },
      m.content && iconButton("copy", "Copy answer", (e) => copyAnswer(m, e.currentTarget)),
      m.id && [vote(1, "up", "Good answer"), vote(-1, "down", "Bad answer")],
      isLast && !state.live && retryButton(m.status === "error"),
      m.sources.length > 0 && h("button", { type: "button", class: "text-btn", onclick: () => openSource(m) },
        icon("sources"), plural(m.sources.length, "source"))));
  }
  fill(m.node, ...parts);
}

const retryButton = (labelled = true) => (labelled
  ? h("button", { type: "button", class: "text-btn", onclick: () => ask(null) }, icon("retry"), "Try again")
  : iconButton("retry", "Answer again", () => ask(null)));

async function copyAnswer(m, button) {
  const sources = m.sources.filter((s) => m.cited.includes(s.index)).map((s) => `[${s.index}] ${s.label}`);
  try {
    await navigator.clipboard.writeText([m.content, ...sources].join("\n"));
    fill(button, icon("check"));
    setTimeout(() => fill(button, icon("copy")), 1500);
  } catch { toast("Your browser blocked copying. Select the text and copy it instead.", "error"); }
}

async function rate(m, value) {
  try {
    await api.feedback(m.id, value);
    m.feedback = value;
    fillAnswer(m);
    if (value === -1) toast("Thanks. Your feedback was saved.");
  } catch (e) { report(e); }
}

function exportChat() {
  const text = [`# ${state.conv.title}`, ...state.messages.map((m) => {
    const sources = (m.sources ?? []).filter((s) => m.cited.includes(s.index)).map((s) => `> [${s.index}] ${s.label}`);
    return [`**${m.role === "user" ? "You" : state.config.app_name}:** ${m.content}`, ...sources].join("\n\n");
  })].join("\n\n");
  const url = URL.createObjectURL(new Blob([text], { type: "text/markdown" }));
  h("a", { href: url, download: `${state.conv.title.replace(/[^\p{L}\p{N} -]/gu, "").slice(0, 50) || "chat"}.md` }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// -------------------------------------------------------------------- asking
/** Sends a question. With `null`, asks the last question of this chat again. */
async function ask(question) {
  if (state.live) return toast("Wait for the current answer to finish.");
  const again = question === null;
  if (again) {
    while (state.messages.length && state.messages.at(-1).role !== "user") state.messages.pop();
    question = state.messages.pop()?.content;
  }
  const answer = { role: "assistant", content: "", sources: [], cited: [], feedback: 0, status: "searching" };
  const messages = state.messages;
  const before = messages.length;
  messages.push({ role: "user", content: question }, answer);
  const controller = new AbortController();
  const live = state.live = { convId: state.conv?.id, messages, controller };
  let begun = false;
  closePanel();
  drawThread();
  drawComposer();
  ui.scroller.scrollTop = ui.scroller.scrollHeight;

  let scheduled = false;
  const redraw = () => { // at most once per frame, however fast tokens arrive
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => {
      scheduled = false;
      if (!answer.node?.isConnected) return;
      const s = ui.scroller;
      const atBottom = s.scrollHeight - s.scrollTop - s.clientHeight < 80;
      fillAnswer(answer);
      if (atBottom) s.scrollTop = s.scrollHeight;
    });
  };

  const slow = setTimeout(() => { answer.slow = true; redraw(); }, 8000);
  const handlers = {
    start({ conversation }) {
      begun = true;
      const isNew = !live.convId;
      live.convId = conversation.id;
      const known = state.conversations.find((c) => c.id === conversation.id) ?? conversation;
      known.updated_at = new Date().toISOString();
      state.conversations = [known, ...state.conversations.filter((c) => c !== known)];
      if (isNew && state.messages === messages) { // still looking at this chat
        state.conv = known;
        history.replaceState(null, "", `#/c/${known.id}`);
        drawHeader();
      }
      drawSidebar();
    },
    sources({ sources, standalone }) { Object.assign(answer, { sources, standalone, status: "writing" }); redraw(); },
    token(text) { answer.content += text; redraw(); },
    done({ message_id, cited }) { Object.assign(answer, { id: message_id, cited, status: "complete" }); },
    error(message) { Object.assign(answer, { status: "error", error: message }); },
  };
  try {
    const doc_ids = state.scope.size ? [...state.scope] : null;
    await api.chat({ question: again ? "" : question, conversation_id: live.convId ?? null, doc_ids, regenerate: again },
      (name, data) => handlers[name]?.(data), controller.signal);
    if (answer.status === "searching" || answer.status === "writing") throw new Error("The connection was lost before the answer finished.");
  } catch (e) {
    if (e.name === "AbortError") answer.status = "stopped";
    else if (begun || again) Object.assign(answer, { status: "error", error: e.message });
    else { // the server refused the question: give the text back
      messages.length = before;
      ui.draft = question;
      report(e);
    }
  }
  clearTimeout(slow);
  if (state.live === live) state.live = null;
  if (!state.user || state.view !== "chat") return;
  drawComposer();
  if (state.messages === messages) {
    if (answer.status === "stopped" && !answer.content) messages.pop();
    const { scrollTop, scrollHeight, clientHeight } = ui.scroller;
    drawThread();
    ui.scroller.scrollTop = scrollHeight - scrollTop - clientHeight < 80 ? ui.scroller.scrollHeight : scrollTop;
  }
}

// ------------------------------------------------------------------ composer
function drawComposer() {
  if (!ui.composer) return;
  const usable = state.documents.some((d) => d.status !== "failed");
  const draft = ui.input?.isConnected ? ui.input.value : "";
  const send = h("button", { class: "send", "aria-label": "Send" }, icon("send"));
  const input = ui.input = h("textarea", {
    rows: 1, maxLength: 4000, value: ui.draft ?? draft, "aria-label": "Your question",
    placeholder: usable ? "Ask about your documents" : "Add a document first",
    onkeydown: (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); form.requestSubmit(); } },
    oninput: resize,
  });
  ui.draft = null;
  function resize() {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 200)}px`;
    send.disabled = !input.value.trim() || !readyDocs().length;
  }
  const form = h("form", {
    onsubmit: (e) => {
      e.preventDefault();
      const text = input.value.trim();
      if (!text || state.live || send.disabled) return;
      input.value = "";
      ask(text);
    },
  }, input, h("div", { class: "tools" },
    iconButton("clip", "Add documents", pickFiles),
    readyDocs().length > 1 && h("button", { type: "button", class: `text-btn${state.scope.size ? " on" : ""}`, onclick: chooseScope },
      icon("filter"), state.scope.size ? `Searching ${plural(state.scope.size, "document")}` : "All documents"),
    h("span", { class: "grow" }),
    state.live
      ? h("button", { type: "button", class: "send", "aria-label": "Stop", title: "Stop", onclick: () => state.live?.controller.abort() }, icon("stop"))
      : send));
  const reading = state.documents.filter((d) => d.status === "processing");
  fill(ui.composer,
    reading.length ? h("p", { class: "reading" }, h("span", { class: "spinner" }),
      reading.length === 1 ? `Reading ${reading[0].filename}` : `Reading ${reading.length} documents`) : "",
    form, h("p", { class: "fine" }, "AI can make mistakes. Check important facts in the sources."));
  resize();
  if (finePointer) input.focus();
}

async function chooseScope() {
  const chosen = await dialog("Search only in", (close) => {
    const boxes = readyDocs().map((d) => h("input", { type: "checkbox", value: d.doc_id, checked: state.scope.has(d.doc_id) }));
    return h("form", { class: "stack", onsubmit: (e) => { e.preventDefault(); close(boxes.filter((b) => b.checked).map((b) => b.value)); } },
      h("div", { class: "options" }, readyDocs().map((d, i) => h("label", {}, boxes[i], d.filename))),
      h("div", { class: "row end" },
        h("button", { type: "button", class: "btn", onclick: () => close([]) }, "Search all"),
        h("button", { class: "btn primary" }, "Apply")));
  });
  if (chosen) { state.scope = new Set(chosen); drawComposer(); }
}

// ------------------------------------------------------------------- sources
const words = (s) => new Set((s.toLowerCase().match(/\p{L}{4,}|\p{N}{2,}/gu) ?? []).map((w) => w.replace(/s$/, "")));

/** PDF text breaks lines mid-sentence. Join them so passages read normally, but keep headings and lists apart. */
const reflow = (text) => text.replace(/-\n(?=\p{Ll})/gu, "")
  .replace(/^#{1,6}\s+(.+)$/gm, "\n\n$1\n\n")
  .replace(/([^\n])\n(?!\n|\s*(?:[-*•]|\d+[.)])\s)/g, "$1 ")
  .replace(/ *\n{2,} */g, "\n\n").trim();

/** For each claim that cites a passage, highlights the sentence that shares most words with it. */
function highlight(m, source) {
  const text = reflow(source.text);
  const claims = m.content.split(/(?<=[.!?\]])\s+|\n/).filter((s) => s.trim());
  const mine = [];
  let uncited = []; // a marker standing alone covers the lines above it that have no marker
  for (const s of claims) {
    if (!/\[\d+\]/.test(s)) { uncited.push(s); continue; }
    if (s.includes(`[${source.index}]`)) mine.push(...(words(s.replace(/\[\d+\]/g, "")).size ? [s] : uncited));
    uncited = [];
  }
  const sentences = text.split(/(?<=[.!?])(?=\s)|(?=\n)/);
  const marked = new Set();
  for (const claim of mine) {
    const wanted = words(claim);
    let best = null, bestScore = 1; // at least two shared words
    sentences.forEach((s, i) => {
      const shared = [...words(s)].filter((w) => wanted.has(w)).length;
      if (shared > bestScore) { best = i; bestScore = shared; }
    });
    if (best !== null) marked.add(best);
  }
  return sentences.map((s, i) => (marked.has(i) ? [s.match(/^\s*/)[0], h("mark", {}, s.trim())] : s));
}

function openSource(m, n) {
  state.panel = { message: m, n };
  drawPanel();
}
function closePanel() { state.panel = null; drawPanel(); }

function drawPanel() {
  const p = state.panel;
  ui.panel.hidden = !p;
  ui.panel.parentElement.classList.toggle("with-panel", Boolean(p));
  if (!p) return fill(ui.panel);
  const m = p.message;
  const card = (s) => h("section", { class: `source${s.index === p.n ? " current" : ""}`, id: `source-${s.index}` },
    h("h3", {}, h("span", { class: "cite" }, s.index), s.source, s.page ? h("small", {}, `Page ${s.page}`) : ""),
    h("p", {}, highlight(m, s)));
  const used = m.sources.filter((s) => m.cited.includes(s.index));
  const rest = m.sources.filter((s) => !m.cited.includes(s.index));
  fill(ui.panel,
    h("header", { class: "bar" }, h("h2", {}, "Sources"), iconButton("close", "Close sources", closePanel)),
    h("div", { class: "source-list" },
      used.length > 0 && [h("h4", {}, "Used in this answer"), used.map(card)],
      rest.length > 0 && [h("h4", {}, "Also found"), rest.map(card)]));
  ui.panel.querySelector(".current")?.scrollIntoView({ block: "start" });
}
addEventListener("keydown", (e) => { if (e.key === "Escape" && state.panel && !document.querySelector("dialog")) closePanel(); });

// ----------------------------------------------------------------- documents
const fileSize = (n) => (n < 1024 * 1024 ? `${Math.max(1, Math.round(n / 1024))} KB` : `${(n / 1024 / 1024).toFixed(1)} MB`);

function pickFiles() {
  const input = h("input", { type: "file", multiple: true, accept: state.config.extensions.join(",") });
  input.addEventListener("change", () => uploadFiles([...input.files]));
  input.click();
}

async function uploadFiles(files) {
  const { max_upload_mb: maxMb, max_files: maxFiles } = state.config;
  if (!files.length) return;
  if (files.length > maxFiles) return toast(`Add up to ${maxFiles} files at a time.`, "error");
  const big = files.filter((f) => f.size > maxMb * 1024 * 1024);
  big.forEach((f) => toast(`${f.name} is larger than ${maxMb} MB.`, "error"));
  const good = files.filter((f) => !big.includes(f));
  if (!good.length) return;
  try {
    const { results } = await api.upload(good);
    for (const r of results) {
      if (r.status === "error") toast(`${r.filename}: ${r.error}`, "error");
      if (r.status === "duplicate") toast(`${r.filename} is already in your documents.`);
    }
    await refreshDocuments();
    watchDocuments();
  } catch (e) { report(e); }
}

async function refreshDocuments() {
  const before = new Map(state.documents.map((d) => [d.doc_id, d.status]));
  state.documents = await api.documents();
  let changed = before.size !== state.documents.length;
  for (const d of state.documents) {
    const old = before.get(d.doc_id);
    if (old === d.status) continue;
    changed = true;
    if (old === "processing" && d.status === "ready") toast(`${d.filename} is ready.`, "success");
    if (old === "processing" && d.status === "failed") toast(d.error.includes(d.filename) ? d.error : `${d.filename}: ${d.error}`, "error");
  }
  const ready = new Set(readyDocs().map((d) => d.doc_id));
  state.scope = new Set([...state.scope].filter((id) => ready.has(id)));
  if (!changed) return;
  drawSidebar();
  if (state.view === "library") drawLibrary();
  else { drawComposer(); if (!state.messages.length) drawThread(); }
}

let watching = false;
/** Checks every 1.5 seconds while any document is being read. */
async function watchDocuments() {
  if (watching) return;
  watching = true;
  while (state.user && state.documents.some((d) => d.status === "processing")) {
    await new Promise((r) => setTimeout(r, 1500));
    try { if (state.user) await refreshDocuments(); } catch {}
  }
  watching = false;
}

function dropzone() {
  const { extensions, max_upload_mb: mb } = state.config;
  return h("button", { type: "button", class: "dropzone", onclick: pickFiles }, icon("file"),
    h("b", {}, "Choose files or drop them here"),
    h("small", {}, `${extensions.map((e) => e.slice(1).toUpperCase()).join(", ")}, up to ${mb} MB each`));
}

function drawLibrary() {
  document.title = `Documents | ${state.config.app_name}`;
  ui.composer = null;
  const status = (d) => (d.status === "processing" ? h("span", { class: "status" }, h("span", { class: "spinner" }), "Reading")
    : d.status === "failed" ? h("span", { class: "status bad" }, "Failed") : null);
  const row = (d) => h("li", { class: "doc" },
    h("span", { class: `filetype ${d.filename.split(".").pop().toLowerCase()}` }, d.filename.split(".").pop().toUpperCase()),
    h("div", { class: "grow" },
      h("h3", {}, d.filename, status(d)),
      h("p", { class: "muted small" }, [fileSize(d.size_bytes), d.status === "ready" && d.num_pages > 1 && plural(d.num_pages, "page"),
        `Added ${new Date(d.created_at).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" })}`].filter(Boolean).join("  ·  ")),
      d.error && h("p", { class: "msg-error" }, d.error),
      d.summary && h("p", {}, d.summary)),
    d.status === "ready" && h("button", { type: "button", class: "btn", onclick: () => { state.scope = new Set([d.doc_id]); newChat(); } }, "Ask about this"),
    d.status !== "processing" && iconButton("trash", `Delete ${d.filename}`, () => deleteDocument(d)));
  fill(ui.main,
    h("header", { class: "bar" }, menuButton(), h("h1", {}, "Documents")),
    h("div", { class: "scroller" }, h("div", { class: "library" }, dropzone(),
      state.documents.length ? h("ul", {}, state.documents.map(row)) : h("p", { class: "muted empty" }, "Documents you add will be listed here."))));
}

async function deleteDocument(d) {
  if (!await confirmDialog("Delete this document?", `"${d.filename}" will no longer be used in answers. Past answers keep the passages they quoted.`, "Delete document")) return;
  try {
    await api.deleteDocument(d.doc_id);
    await refreshDocuments();
  } catch (e) { report(e); }
}

const hasFiles = (e) => e.dataTransfer?.types.includes("Files");
addEventListener("dragover", (e) => { if (state.user && hasFiles(e)) { e.preventDefault(); document.body.classList.add("dragging"); } });
addEventListener("dragleave", (e) => { if (!e.relatedTarget) document.body.classList.remove("dragging"); });
addEventListener("drop", (e) => {
  document.body.classList.remove("dragging");
  if (state.user && hasFiles(e)) { e.preventDefault(); uploadFiles([...e.dataTransfer.files]); }
});

// ------------------------------------------------------------------ settings
function openSettings() {
  const theme = document.documentElement.dataset.theme ?? "system";
  const setTheme = (value) => {
    if (value === "system") delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = value;
    try { localStorage.setItem("theme", value); } catch {}
  };
  const password = (label, name, autocomplete, min) => h("label", { class: "field" }, label,
    h("input", { type: "password", name, autocomplete, minLength: min ?? 0, maxLength: 128, required: true }));
  const handle = (action) => async (e) => {
    e.preventDefault();
    const form = e.currentTarget;
    const error = form.querySelector(".form-error");
    error.textContent = "";
    try { await action(Object.fromEntries(new FormData(form)), form); } catch (err) { error.textContent = err.message; }
  };
  dialog("Settings", (close) => h("div", { class: "stack" },
    h("p", { class: "muted" }, "Signed in as ", h("b", {}, state.user.email)),
    h("fieldset", { class: "segments" }, h("legend", {}, "Appearance"), ["system", "light", "dark"].map((t) =>
      h("label", {}, h("input", { type: "radio", name: "theme", checked: t === theme, onchange: () => setTheme(t) }), t[0].toUpperCase() + t.slice(1)))),
    h("details", {}, h("summary", {}, "Change password"),
      h("form", { class: "stack", onsubmit: handle(async (body, form) => {
        await api.changePassword(body);
        form.reset();
        toast("Password changed. Other devices were signed out.", "success");
      }) }, password("Current password", "current", "current-password"), password("New password", "new", "new-password", 8),
      h("p", { class: "form-error", role: "alert" }), h("button", { class: "btn" }, "Change password"))),
    h("details", {}, h("summary", {}, "Delete account"),
      h("form", { class: "stack", onsubmit: handle(async (body) => {
        await api.deleteAccount(body.password);
        close();
        location.hash = "";
        signedOut();
        toast("Your account and all its data were deleted.");
      }) }, h("p", {}, "This deletes your account, documents and chats for good."),
      password("Password", "password", "current-password"),
      h("p", { class: "form-error", role: "alert" }), h("button", { class: "btn danger" }, "Delete my account"))),
    h("button", { type: "button", class: "btn", onclick: async () => {
      try { await api.logout(); } catch (e) { return report(e); }
      close();
      location.hash = "";
      signedOut();
    } }, "Sign out")));
}

start();
