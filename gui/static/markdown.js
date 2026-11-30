"use strict";

// Minimal, dependency-free Markdown renderer for the Orbit GUI.
// Scope: headings, fenced code blocks, inline code, bold, italic, links
// (http/https only), unordered/ordered lists, blockquotes, rules.
// Everything else stays as plain text. Input is always escaped first, so
// model output can never inject HTML into the page.

function escapeHtml(text) {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function safeHref(url) {
  const trimmed = url.trim();
  if (/^https?:\/\//i.test(trimmed)) return trimmed;
  return null;
}

function renderInline(text, sources = {}) {
  // Inline code first: its content must not be further processed.
  let out = "";
  let rest = text;
  const code = /`([^`\n]+)`/;
  const bold = /\*\*([^*\n]+)\*\*/;
  const italic = /(^|[^*])\*([^*\n]+)\*(?!\*)/;
  const evidence = /\bevidence:[ \t]*(ev_[a-f0-9]{12}_[a-f0-9]{16})\b( \[unresolved evidence reference\])?/;
  const link = /\[([^\]\n]+)\]\(([^)\s]+)\)/;
  for (;;) {
    const candidates = [];
    const plainUrl = rest.match(/https?:\/\/[^\s<>"`]+/);
    if (plainUrl) candidates.push({ i: plainUrl, kind: "url" });
    const named = /\[?\b(ev_[a-f0-9]{12}_[a-f0-9]{16})\]?(?![a-f0-9_])/g;
    for (const ref of rest.matchAll(named)) {
      if (sources && Object.hasOwn(sources, ref[1])) { candidates.push({ i: ref, kind: "source" }); break; }
    }
    const ev = rest.match(evidence); if (ev) candidates.push({ i: ev, kind: "evidence" });
    const c = rest.match(code); if (c) candidates.push({ i: c, kind: "code" });
    const b = rest.match(bold); if (b) candidates.push({ i: b, kind: "bold" });
    const it = rest.match(italic); if (it) candidates.push({ i: it, kind: "italic" });
    const l = rest.match(link); if (l) candidates.push({ i: l, kind: "link" });
    if (!candidates.length) { out += escapeHtml(rest); return out; }
    candidates.sort((a, x) => a.i.index - x.i.index);
    const { i, kind } = candidates[0];
    out += escapeHtml(rest.slice(0, i.index));
    if (kind === "evidence" && i[2]) {
      out += '<span class="evidence-ref" role="note">Source unavailable</span>';
    } else if (kind === "source" || (kind === "evidence" && sources && Object.hasOwn(sources, i[1]))) {
      const row = sources[i[1]];
      const links = row && Array.isArray(row.links) ? row.links.slice(0, 3) : [];
      const safe = links.filter(link => link && typeof link.url === "string" && safeHref(link.url));
      if (safe.length) {
        out += safe.map((link, index) => '<a class="evidence-ref" href="' + escapeHtml(safeHref(link.url)) + '" target="_blank" rel="noopener noreferrer" title="' + escapeHtml(typeof link.title === "string" ? link.title : "Source") + '">Source' + (safe.length > 1 ? ' ' + (index + 1) : '') + '</a>').join(' ');
      } else {
        out += '<span class="evidence-ref" tabindex="0" role="note" title="Observed tool result: ' + escapeHtml(i[1]) + '">Source</span>';
      }
    } else if (kind === "evidence") {
      out += '<span class="evidence-ref" tabindex="0" role="note" title="Evidence reference: ' + escapeHtml(i[0]) + '" aria-label="Evidence reference: ' + escapeHtml(i[0]) + '">Source</span>';
    } else if (kind === "url") {
      let url = i[0].replace(/[.,;!?]+$/, "");
      // A surrounding prose parenthesis is not part of the link. Balanced
      // parentheses inside a URL remain valid, including at the end.
      let excessClosing = (url.match(/\)/g) || []).length - (url.match(/\(/g) || []).length;
      let urlEnd = url.length;
      while (urlEnd > 0 && url[urlEnd - 1] === ")" && excessClosing > 0) {
        urlEnd--;
        excessClosing--;
      }
      url = url.slice(0, urlEnd);
      out += '<a href="' + escapeHtml(url) + '" target="_blank" rel="noopener noreferrer">' + escapeHtml(url) + '</a>' + escapeHtml(i[0].slice(url.length));
    } else if (kind === "code") {
      out += "<code>" + escapeHtml(i[1]) + "</code>";
    } else if (kind === "bold") {
      out += "<strong>" + renderInline(i[1], sources) + "</strong>";
    } else if (kind === "italic") {
      // The leading non-* char (group 1) may be absent at line start.
      out += escapeHtml(i[1] || "") + "<em>" + renderInline(i[2], sources) + "</em>";
    } else {
      const href = safeHref(i[2]);
      if (href) {
        out += '<a href="' + escapeHtml(href) + '" target="_blank" rel="noopener noreferrer">'
             + escapeHtml(i[1]) + "</a>";
      } else {
        out += escapeHtml(i[0]);
      }
    }
    rest = rest.slice(i.index + i[0].length);
  }
}

function renderMarkdown(text, sources = {}) {
  if (!text) return "";
  // Fenced code blocks come out first, untouched by inline rules.
  const blocks = [];
  let source = text.replace(/```[a-zA-Z0-9_+-]*\n([\s\S]*?)(?:```|$)/g, (_m, body) => {
    blocks.push(body.replace(/\n$/, ""));
    return "\x00CODE" + (blocks.length - 1) + "\x00";
  });

  const lines = source.split("\n");
  const out = [];
  let listKind = null; // "ul" | "ol" | null
  let inQuote = false;
  let para = [];

  const flushPara = () => {
    if (para.length) {
      out.push("<p>" + renderInline(para.join("\n"), sources) + "</p>");
      para = [];
    }
  };
  const closeList = () => {
    if (listKind) { out.push(`</${listKind}>`); listKind = null; }
  };
  const closeQuote = () => {
    if (inQuote) { out.push("</blockquote>"); inQuote = false; }
  };

  for (let lineIndex = 0; lineIndex < lines.length; lineIndex++) {
    const raw = lines[lineIndex];
    const line = raw.replace(/\s+$/, "");
    const codeBlock = line.match(/^\x00CODE(\d+)\x00$/);
    if (codeBlock) {
      flushPara(); closeList(); closeQuote();
      out.push('<pre><code>' + escapeHtml(blocks[Number(codeBlock[1])] || '') + '</code></pre>');
      continue;
    }
    const nextLine = lines[lineIndex + 1] || '';
    if (line.includes('|') && /^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(nextLine)) {
      flushPara(); closeList(); closeQuote();
      const cells = value => value.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(cell => cell.trim());
      const headers = cells(line);
      let table = '<div class="table-scroll"><table><thead><tr>' + headers.map(cell => '<th>' + renderInline(cell, sources) + '</th>').join('') + '</tr></thead><tbody>';
      lineIndex += 2;
      while (lineIndex < lines.length && lines[lineIndex].trim() && lines[lineIndex].includes('|')) {
        const row = cells(lines[lineIndex]);
        table += '<tr>' + headers.map((_, i) => '<td>' + renderInline(row[i] || '', sources) + '</td>').join('') + '</tr>';
        lineIndex++;
      }
      lineIndex--;
      out.push(table + '</tbody></table></div>');
      continue;
    }
    if (!line.trim()) {
      flushPara(); closeList(); closeQuote();
      continue;
    }
    const heading = line.match(/^(#{1,6})\s+(.*)$/);
    if (heading) {
      flushPara(); closeList(); closeQuote();
      const level = heading[1].length;
      out.push(`<h${level}>` + renderInline(heading[2], sources) + `</h${level}>`);
      continue;
    }
    if (/^\s*(?:---|\*\*\*|___)\s*$/.test(line)) {
      flushPara(); closeList(); closeQuote();
      out.push("<hr>");
      continue;
    }
    // Input is still raw here (escaping happens per-piece inside
    // renderInline), so the plain '>' form is what matches.
    const q = line.match(/^>\s?(.*)$/);
    if (q) {
      flushPara(); closeList();
      if (!inQuote) { out.push("<blockquote>"); inQuote = true; }
      out.push("<p>" + renderInline(q[1], sources) + "</p>");
      continue;
    }
    const ul = line.match(/^\s*[-*+]\s+(.*)$/);
    if (ul) {
      flushPara(); closeQuote();
      if (listKind !== "ul") { closeList(); out.push("<ul>"); listKind = "ul"; }
      out.push("<li>" + renderInline(ul[1], sources) + "</li>");
      continue;
    }
    const ol = line.match(/^\s*\d+[.)]\s+(.*)$/);
    if (ol) {
      flushPara(); closeQuote();
      if (listKind !== "ol") { closeList(); out.push("<ol>"); listKind = "ol"; }
      out.push("<li>" + renderInline(ol[1], sources) + "</li>");
      continue;
    }
    closeList(); closeQuote();
    para.push(line);
  }
  flushPara(); closeList(); closeQuote();

  let html = out.join("\n");
  // Restore code blocks after all other processing.
  html = html.replace(/\x00CODE(\d+)\x00/g, (_m, idx) => {
    const body = blocks[Number(idx)] ?? "";
    return '<pre><code>' + escapeHtml(body) + "</code></pre>";
  });
  return html;
}

// Browser/Node dual export so the renderer can be unit-tested with node.
if (typeof window !== "undefined") {
  window.renderMarkdown = renderMarkdown;
}
if (typeof module !== "undefined" && module.exports) {
  module.exports = { renderMarkdown, renderInline };
}
