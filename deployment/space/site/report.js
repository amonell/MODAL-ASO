"use strict";

// Report text comes from the model and may contain pasted HTML. Only create
// known elements. Links, image references and unsupported syntax stay literal.
function renderReport(target, source) {
  const lines = source.split(/\r?\n/);
  const preview = document.createDocumentFragment();
  let remaining = 16000;
  function add(parent, name) {
    if (--remaining < 0) throw new RangeError("Large report");
    const node = document.createElement(name);
    parent.append(node);
    return node;
  }
  function inline(parent, text) {
    let offset = 0;
    for (const match of text.matchAll(/\*\*([^*\n]+)\*\*|\x60([^\x60\n]+)\x60/g)) {
      parent.append(text.slice(offset, match.index));
      add(parent, match[1] ? "strong" : "code").textContent = match[1] || match[2];
      offset = match.index + match[0].length;
    }
    parent.append(text.slice(offset));
  }
  function cells(line) {
    if (!line || !line.includes("|")) return [];
    const parts = line.trim().split(/(?<!\\)\|/);
    if (parts[0] === "") parts.shift();
    if (parts.at(-1) === "") parts.pop();
    return parts.map(cell => cell.trim().replaceAll("\\|", "|"));
  }
  function table(i) {
    const header = cells(lines[i]);
    const rule = cells(lines[i + 1]);
    if (!header.length || header.length > 80 || header.length !== rule.length ||
        !rule.every(cell => /^:?-+:?$/.test(cell))) return i;
    const rows = [];
    let end = i + 2;
    while (end < lines.length && lines[end].includes("|")) {
      const row = cells(lines[end]);
      if (row.length !== header.length) break;
      rows.push(row);
      end++;
    }
    const box = add(preview, "div");
    box.className = "table-scroll";
    box.tabIndex = 0;
    box.setAttribute("role", "region");
    box.setAttribute("aria-label", "Report table. Scroll horizontally for more columns.");
    const grid = add(box, "table");
    // Short summary tables remain grids. Wider records need a label next
    // to each value when the report column is narrower than a phone.
    if (header.length > 3 && header.every(Boolean)) grid.className = "wide";
    const numeric = header.map((_, j) => rows.length && rows.every(row =>
      /^[+\-−]?[\d,.]+(?:%|\/\d+)?$/.test(row[j])));
    function row(section, values, tag) {
      const tr = add(section, "tr");
      values.forEach((value, j) => {
        const cell = add(tr, tag);
        if (tag === "th") cell.scope = "col";
        else if (grid.className === "wide") cell.dataset.label = grid.tHead.rows[0].cells[j].textContent;
        if (numeric[j]) cell.className = "numeric";
        inline(tag === "td" && grid.className === "wide" ? add(cell, "span") : cell, value);
      });
    }
    row(add(grid, "thead"), header, "th");
    const body = add(grid, "tbody");
    for (const values of rows) row(body, values, "td");
    return end;
  }
  try {
    let list, paragraph;
    for (let i = 0; i < lines.length;) {
      const line = lines[i];
      const heading = /^(#{1,6})\s+(.+)/.exec(line);
      const bullet = /^[-*+]\s+(.+)/.exec(line);
      const fence = /^(\x60{3,}|~{3,})/.exec(line);
      const end = !fence && table(i);
      if (!bullet || end > i) list = null;
      if (!line.trim() || heading || bullet || fence || end > i) paragraph = null;
      if (end > i) {
        i = end;
        continue;
      }
      i++;
      if (fence) {
        const start = i;
        while (i < lines.length && !lines[i].startsWith(fence[1])) i++;
        add(preview, "pre").textContent = lines.slice(start, i++).join("\n");
      } else if (heading) {
        inline(add(preview, "h" + Math.min(4, heading[1].length + 1)), heading[2]);
      } else if (bullet) {
        list ||= add(preview, "ul");
        inline(add(list, "li"), bullet[1]);
      } else if (line.trim()) {
        if (paragraph) paragraph.append("\n");
        else paragraph = add(preview, "p");
        inline(paragraph, line);
      }
    }
    target.replaceChildren(preview);
  } catch {
    // Preserve access to the full response even if preview limits are reached.
    const raw = document.createElement("pre");
    raw.textContent = source;
    target.replaceChildren(raw);
  }
}
