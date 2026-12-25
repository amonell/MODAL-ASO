"use strict";

// Only the pending proposal lives in memory. Keep the worker's original order
// when changing pages or narrowing the visible set.
function createReview(el, send, panel) {
  const pageSize = 6, filters = ["find", "from", "to", "low", "high"];
  const number = n => n.toLocaleString("en-US");
  let round, proposal, chosen, matches, offset, action, active, reopen;
  const svgNS = "http://www.w3.org/2000/svg";
  function element(tag, text) {
    const node = document.createElement(tag);
    node.textContent = text;
    return node;
  }
  function draw(parent, tag, attrs, text) {
    const node = document.createElementNS(svgNS, tag);
    Object.entries(attrs).forEach(([name, value]) => node.setAttribute(name, value));
    if (text) node.textContent = text;
    parent.append(node);
    return node;
  }

  function map() {
    if (!proposal?.axis || el("binding").hidden) return;
    const width = el("plot").clientWidth;
    if (!width) return;
    const {rows, exons, axis} = proposal;
    let left = Infinity, right = 0;
    for (const i of matches.length ? matches : rows.keys()) {
      left = Math.min(left, rows[i][1]);
      right = Math.max(right, rows[i][2]);
    }
    const x = pos => 6 + (width - 12) * (pos - left) / (right + 1 - left);
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("width", width);
    svg.setAttribute("height", 117);
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", axis + ", positions " + number(left) + " to " + number(right) +
      ". Candidate positions and selection are listed below.");
    draw(svg, "path", {d:"M6 13 H" + (width-6), stroke:"#92a4ae"});
    let previous = -1;
    for (const [a,b,name] of exons) {
      if (a > right || b < left) continue;
      const start = x(Math.max(a,left)), end = x(Math.min(b,right)+1);
      const rect = draw(svg, "rect", {x:start, width:Math.max(1,end-start-1), y:4, height:18, rx:2, fill:"#cee1e8"});
      draw(rect, "title", {}, "Exon " + name + " · " + number(a) + "–" + number(b));
      if (name && end-start > 32 && start > previous) {
        draw(svg, "text", {x:(start+end)/2, y:17, "text-anchor":"middle", fill:"#234953"}, "E"+name);
        previous = end-1;
      }
    }
    // Pack overlapping spans onto separate tracks. The highlighted row always
    // gets the front track, even in dense sets with thousands of candidates.
    const lanes = Array(7).fill(-1);
    const traces = [[], []];
    for (const i of matches) {
      const [,a,b] = rows[i], start = x(a), end = Math.max(start+2, x(b+1));
      const lane = lanes.findIndex(last => last + 2 <= start);
      const level = lane < 0 ? i % lanes.length : lane;
      lanes[level] = end;
      traces[Number(chosen[i])].push("M"+start.toFixed(2)+" "+(32+level*7)+"H"+end.toFixed(2));
    }
    traces.forEach((trace, n) => draw(svg, "path", {d:trace.join(" "), stroke:n?"#386777":"#d4d9de", "stroke-width":4}));
    const current = rows[active];
    if (current) {
      const [,a,b] = current;
      const start = x(a), length = Math.max(2, x(b+1)-start);
      draw(svg, "rect", {x:start-1, y:25, width:length+2, height:53, fill:"#e7ae58", opacity:".26"});
      draw(svg, "rect", {x:start, y:81, width:length, height:5, rx:2, fill:"#9e5e09"});
    }
    const count = Math.min(right-left, Math.max(1,Math.floor(width/119)));
    for (let i=0; i<=count; i++) {
      const fraction = i / (count || 1), pos = left + Math.round((right-left)*fraction);
      const px = 5 + (width-10)*fraction;
      draw(svg,"path",{d:"M"+px+" 90v5", stroke:"#abb3bc"});
      draw(svg,"text",{x:px,y:110,fill:"#535b60","text-anchor":!i?"start":i===count?"end":"middle"},number(pos));
    }
    el("plot").replaceChildren(svg);
    el("position").textContent = current ? current[0]+"  ·  "+number(current[1])+"–"+number(current[2])+
      "  ·  "+(chosen[active]?"selected":"excluded") : "No matches";
  }
  new ResizeObserver(map).observe(el("plot"));

  function controls() {
    if (!proposal) return;
    const isPlan = proposal.kind === "plan";
    const selected = isPlan ? 0 : chosen.reduce((sum, value) => sum + value, 0);
    const more = !isPlan && proposal.first + chosen.length < proposal.total;
    const total = selected + (proposal.retained || 0);
    const approve = el("approve"), revise = el("revise"), deny = el("deny");
    approve.textContent = action === "deny" ? "Decline and stop" : action === "revise" ? "Send changes" :
      isPlan ? "Approve plan" : more ? "Save and review next set" :
      "Evaluate " + number(total) + (total === 1 ? " candidate" : " candidates");
    approve.disabled = action === "revise" ? !el("change").value.trim() :
      !action && !isPlan && !more && !total;
    deny.hidden = Boolean(action);
    revise.textContent = action ? "Back" : "Request changes";
    el("reason").hidden = !action;
    if (isPlan) return;
    el("counts").textContent = number(selected) + " of " + number(chosen.length) + " selected";
    const visible = matches.slice(offset,offset+pageSize);
    const count = visible.filter(i => chosen[i]).length;
    el("page-all").checked = Boolean(count) && count === visible.length;
    el("page-all").indeterminate = count > 0 && count < visible.length;
    el("page-all").disabled = !visible.length;
    el("restore").disabled = selected === chosen.length;
    el("keep").disabled = !matches.length;
    map();
  }

  function highlight(i) {
    if (active === i) return;
    active = i;
    map();
  }

  function page() {
    const visible = matches.slice(offset,offset+pageSize);
    active = visible[0];
    el("items").replaceChildren();
    for (const i of visible) {
      const [name,a,b,seq,gc] = proposal.rows[i];
      const row = element("label","");
      row.className = "candidate";
      const box = document.createElement("input");
      box.type = "checkbox";
      box.checked = chosen[i];
      box.onchange = () => { chosen[i] = Number(box.checked); active = i; controls(); };
      row.onmouseenter = box.onfocus = () => highlight(i);
      const bases = element("code",seq || "—");
      row.append(box, element("span",name), bases, element("span", a ? number(a)+"–"+number(b) : "—"),
                 element("span",gc ?? "—"));
      el("items").append(row);
    }
    el("shown").textContent = visible.length ? number(offset+1)+"–"+number(offset+visible.length)+
      " of "+number(matches.length) : "No candidates match. Try widening the filters.";
    el("back").disabled = !offset;
    el("next").disabled = offset+pageSize >= matches.length;
    controls();
  }

  function filter() {
    const term = el("find").value.trim().toLowerCase();
    const val = id => el(id).value ? el(id).valueAsNumber : null;
    const a = val("from"), b = val("to"), low = val("low"), high = val("high");
    const invalid = filters.some(id => !el(id).validity.valid) ||
      (a !== null && b !== null && a > b) || (low !== null && high !== null && low > high);
    matches = [];
    if (!invalid) proposal.rows.forEach(([name,start,end,seq,gc], i) => {
      if (term && !(name+" "+seq).toLowerCase().includes(term)) return;
      if ((a !== null && end < a) || (b !== null && start > b)) return;
      if (low !== null && (gc === null || gc < low)) return;
      if (high !== null && (gc === null || gc > high)) return;
      matches.push(i);
    });
    el("filter-hint").textContent = invalid ? "Check the ranges. Enter positive positions and GC values from 0 to 100." :
      "Filtering only changes the view. Keep only matches excludes the rest of this set.";
    el("matched").textContent = number(matches.length) + (matches.length === 1 ? " match" : " matches");
    offset = 0;
    page();
  }
  filters.forEach(id => { el(id).oninput = filter; });
  function clear() {
    filters.forEach(id => { el(id).value = ""; });
    filter();
  }
  el("clear").onclick = clear;
  el("keep").onclick = () => { chosen.fill(0); matches.forEach(i => { chosen[i]=1; }); page(); };
  el("restore").onclick = () => { chosen.fill(1); clear(); };
  el("page-all").onchange = () => {
    matches.slice(offset,offset+pageSize).forEach(i => { chosen[i]=Number(el("page-all").checked); });
    page();
  };
  el("back").onclick = () => { offset -= pageSize; page(); };
  el("next").onclick = () => { offset += pageSize; page(); };

  function explain(choice) {
    action = choice;
    const stop = action === "deny";
    el("reason").querySelector("label").textContent = stop ? "Reason for declining (optional)" : "What should change?";
    el("change-hint").textContent = stop ?
      "This ends the request. The reason stays in this session and won’t be sent to the model." :
      !el("demo").hidden ? "The demo will repeat the example plan. Live runs use your changes." :
      "The worker will use your request, earlier answers and this change to prepare a new plan for approval. This can use credits.";
    el("change").value = "";
    controls();
    if (action) el("change").focus();
    else el("revise").focus();
  }
  el("change").oninput = controls;
  el("revise").onclick = () => explain(action ? null : "revise");
  el("deny").onclick = () => explain("deny");
  el("approve").onclick = () => {
    const body = {round, action: action || "approve", note: el("change").value.trim()};
    if (!action && chosen) {
      const bytes = new Uint8Array(Math.ceil(chosen.length/8));
      chosen.forEach((yes,i) => { if (yes) bytes[i>>3] |= 1 << (i%8); });
      body.selection = btoa(String.fromCharCode(...bytes));
    }
    send("decide", body);
  };

  function show(job) {
    if (job.status !== "review") {
      if (!round) return;
      el("review").hidden = true;
      for (const id of ["items","plan","plot"]) el(id).replaceChildren();
      for (const id of [...filters,"change"]) el(id).value = "";
      for (const id of ["position","axis","group","batch"]) el(id).textContent = "";
      proposal = chosen = matches = round = undefined;
      if (reopen && innerWidth > 800) panel(true);
      window.scrollTo(0,0);
      return;
    }
    if (round === job.round) return;
    proposal = job.review;
    round = job.round;
    reopen = !el("activity").hidden;
    panel(false);
    el("review").hidden = false;
    el("change").value = "";
    action = null;
    const plan = proposal.kind === "plan";
    el("plan").hidden = !plan;
    el("picking").hidden = plan;
    if (plan) {
      el("plan").replaceChildren();
      for (const [term, text] of proposal.fields)
        el("plan").append(element("dt",term),element("dd",text));
      controls();
    } else {
      const {rows, axis, title, profile, first, total, retained} = proposal;
      chosen = new Uint8Array(rows.length).fill(1);
      el("group").textContent = [title,profile].filter(Boolean).join(" · ");
      el("batch").hidden = total === rows.length;
      el("batch").textContent = "Candidates "+number(first+1)+"–"+number(first+rows.length)+" of "+number(total)+
        ". "+number(retained)+" selected in earlier sets. Evaluation waits for the last set.";
      el("axis").textContent = axis+" · 1-based, inclusive";
      el("binding").hidden = !axis;
      el("unmapped").hidden = Boolean(axis);
      el("from").parentNode.hidden = el("to").parentNode.hidden = !axis;
      el("low").parentNode.hidden = el("high").parentNode.hidden = !rows.some(row => row[4] !== null);
      el("seq-title").textContent = axis ? "ASO sequence · 5′ to 3′" : "Provided sequence";
      clear();
    }
    window.scrollTo(0,0);
    el("status").focus({preventScroll:true});
  }
  return {show, get round(){return round;}, get kind(){return proposal?.kind;}};
}
