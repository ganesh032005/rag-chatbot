// A small Markdown renderer for LLM answers. It creates DOM nodes instead of HTML strings,
// so an answer can't inject scripts. Supports what the prompt asks for: headings, lists,
// tables, code, bold, italic, links and [n] citations.
import { h } from "./dom.js";

const INLINE = /(`+)([\s\S]+?)\1|\*\*([\s\S]+?)\*\*|\*(?!\s)([^*\n]+?)\*|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)|\[(\d+)\]|<br\s*\/?>/g;

function inline(text, cite) {
  const out = [];
  let last = 0;
  for (const m of text.matchAll(INLINE)) {
    out.push(text.slice(last, m.index));
    last = m.index + m[0].length;
    if (m[2] !== undefined) out.push(h("code", {}, m[2]));
    else if (m[3] !== undefined) out.push(h("strong", {}, inline(m[3], cite)));
    else if (m[4] !== undefined) out.push(h("em", {}, inline(m[4], cite)));
    else if (m[5] !== undefined) out.push(h("a", { href: m[6], target: "_blank", rel: "noopener noreferrer" }, m[5]));
    else if (m[7] !== undefined) out.push(cite(Number(m[7])) ?? "");
    else out.push(h("br"));
  }
  out.push(text.slice(last));
  return out;
}

const LIST = /^(\s*)([-*+•]|\d+[.)])\s+(.*)$/;
const indent = (line) => line.match(/^\s*/)[0].length;

function list(lines, cite) {
  const [, base, marker] = lines[0].match(LIST);
  const ordered = /\d/.test(marker);
  const el = h(ordered ? "ol" : "ul", ordered ? { start: parseInt(marker, 10) } : {});
  let i = 0;
  while (i < lines.length) {
    const first = lines[i++].match(LIST)?.[3] ?? "";
    const inner = [];
    while (i < lines.length && (indent(lines[i]) > base.length || !LIST.test(lines[i]))) inner.push(lines[i++]);
    const cut = Math.min(...inner.filter((l) => l.trim()).map(indent), 99);
    el.append(h("li", {}, inline(first, cite), blocks(inner.map((l) => l.slice(cut)), cite)));
  }
  return el;
}

// A | inside `code`, or written \|, is text and not a column border.
const cells = (line) => line.trim().replace(/^\||\|$/g, "")
  .replace(/`[^`]*`|\\\|/g, (part) => part.replace(/\\?\|/g, "\0"))
  .split("|").map((c) => c.trim().replaceAll("\0", "|"));

function blocks(lines, cite) {
  const out = [];
  let i = 0;
  const starts = (l, next) => /^\s*(```|#{1,6}\s|>)/.test(l) || LIST.test(l) || /^\s*([-*_])(\s*\1){2,}\s*$/.test(l)
    || (l.includes("|") && /^\s*\|?\s*:?-{2,}/.test(next ?? ""));
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    let m;
    if ((m = line.match(/^\s*```/))) {
      const code = [];
      for (i++; i < lines.length && !/^\s*```/.test(lines[i]); i++) code.push(lines[i]);
      i++;
      out.push(h("pre", {}, h("code", {}, code.join("\n"))));
    } else if ((m = line.match(/^\s*(#{1,6})\s+(.*?)#*$/))) {
      out.push(h(m[1].length < 3 ? "h3" : "h4", {}, inline(m[2], cite)));
      i++;
    } else if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) {
      out.push(h("hr"));
      i++;
    } else if (line.includes("|") && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1] ?? "")) {
      const head = cells(line);
      const body = [];
      for (i += 2; i < lines.length && lines[i].includes("|"); i++) body.push(cells(lines[i]));
      out.push(h("div", { class: "table" }, h("table", {},
        h("thead", {}, h("tr", {}, head.map((c) => h("th", {}, inline(c, cite))))),
        h("tbody", {}, body.map((r) => h("tr", {}, r.map((c) => h("td", {}, inline(c, cite)))))))));
    } else if (/^\s*>/.test(line)) {
      const quote = [];
      for (; i < lines.length && /^\s*>/.test(lines[i]); i++) quote.push(lines[i].replace(/^\s*>\s?/, ""));
      out.push(h("blockquote", {}, blocks(quote, cite)));
    } else if (LIST.test(line)) {
      const items = [];
      const base = indent(line);
      const ordered = /^\s*\d/.test(line);
      for (; i < lines.length; i++) {
        const l = lines[i];
        if (!l.trim()) { // a blank line ends the list unless it clearly goes on
          const next = lines[i + 1] ?? "";
          if (!(indent(next) > base || (LIST.test(next) && /^\s*\d/.test(next) === ordered))) break;
          continue;
        }
        if (indent(l) <= base && !LIST.test(l) && starts(l, lines[i + 1])) break;
        if (indent(l) === base && LIST.test(l) && /^\s*\d/.test(l) !== ordered) break;
        items.push(l);
      }
      out.push(list(items, cite));
    } else {
      const para = [line.trim()];
      for (i++; i < lines.length && lines[i].trim() && !starts(lines[i], lines[i + 1]); i++) para.push(lines[i].trim());
      out.push(h("p", {}, inline(para.join("\n"), cite)));
    }
  }
  return out;
}

/** `cite(n)` returns the node for a citation, or null to leave it out. */
export const renderMarkdown = (text, cite) => blocks(text.replace(/\r/g, "").split("\n"), cite);
