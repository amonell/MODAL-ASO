"use strict";
const el = id => document.getElementById(id);
const states = {
  waiting: ["Waiting for the worker", "Your design request is queued."],
  running: ["Design in progress", "Worker connected. Keep this tab open for follow-up questions."],
  answered: ["Answers submitted", "Waiting for the worker to resume."],
  review: ["Review the design plan", "Check the target, references and approach before the worker starts the design."],
  decided: ["Decision submitted", "Waiting for the worker to continue."],
  stopping: ["Stopping the design request", "Waiting for the worker to stop."],
  question: ["Follow-up questions", "Answer each question to continue."],
  cancelled: ["Design request cancelled", "You can start a new design request."],
  complete: ["Report ready", "Download your report within an hour. A restart clears saved reports."],
  paused: ["Design request paused", "Ask the operator to check the run ID before trying again."],
  failed: ["Design request incomplete", "The worker stopped before it could return a complete report. Give the run ID to the operator to check the log."],
  disconnected: ["Worker disconnected", "The worker stopped responding. Check with the operator before submitting again."],
  out_of_scope: ["Outside the scope of Modal ASO", "Start a new design request with a target and intended RNA outcome."],
  timeout: ["Design request timed out", "The one-hour time limit includes time spent waiting for answers."],
  expired: ["Design request expired", "The Space restarted or this request expired. It was not submitted again."],
};
const availability = {
  offline: ["Worker offline", "You can draft a design request while you wait for the worker."],
  busy: ["Worker busy", "You can submit a design request when the current run finishes."],
  paused: ["Requests paused", "The worker is not accepting design requests right now."],
  ready: ["Available", ""],
};
const storageKey = "modal-job";
const localSite = location.hostname === "127.0.0.1";
const access = localSite && new URLSearchParams(location.hash.slice(1)).get("pilot");
if (access && /^[a-f0-9]{64}$/.test(access)) {
  sessionStorage.setItem("pilot-access", access);
  history.replaceState(null, "", location.pathname + location.search);
}
const localAccess = localSite && sessionStorage.getItem("pilot-access");
const narrow = matchMedia("(max-width: 800px)");
let key = sessionStorage.getItem(storageKey);
let timer, file, draft, round;
let sending = false, available = false, canReview = false, unconfirmed = false;
let revision = 0, cursor = 0, following = true, started = false, lastStatus = "";

function message(id, value) {
  if (el(id).textContent !== value) el(id).textContent = value;
  el(id).hidden = !value;
}

async function api(action, body = {}) {
  const response = await fetch("/api/" + action, {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Modal-ASO": "1",
              ...(localAccess ? {"X-Local-Access": localAccess} : {})},
    body: JSON.stringify({...body, key, after: cursor, seen_review: review.round}),
    cache: "no-store",
    signal: AbortSignal.timeout(action === "upload" ? 60000 : 15000)
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw Object.assign(new Error("Request unavailable"), {code: response.status, problem: error.problem});
  }
  return response.json();
}

function busy(value) {
  sending = value;
  el("submit").disabled = sending || !available || Boolean(key) || (el("manual").checked && !canReview);
  el("request").readOnly = sending;
  el("answer").disabled = el("cancel").disabled = sending;
  el("manual").disabled = sending;
  el("review").inert = sending;
  el("attach").disabled = el("remove").disabled = el("undo").disabled = sending;
  document.querySelectorAll(".example").forEach(row => { row.disabled = sending; });
  el("submit-text").textContent = sending && unconfirmed ? "Submitting…" : "Submit request";
}

function setFile(value) {
  file = value;
  el("picker").value = "";
  el("attachment").hidden = !file;
  el("filename").textContent = file ? file.name : "";
  el("size").textContent = file ? (file.size < 1024 ? file.size + " bytes" :
    file.size < 1048576 ? (file.size / 1024).toFixed(1) + " KiB" : (file.size / 1048576).toFixed(2) + " MiB") : "";
  el("attach-text").textContent = file ? "Replace file" : "Attach file";
  message("file-error", "");
}

function select(files) {
  if (sending || !files.length) return;
  let problem;
  if (files.length > 1) problem = "Attach just one SnapGene .dna file.";
  else if (!/\.dna$/i.test(files[0].name)) problem = "Choose a SnapGene file with a .dna extension.";
  else if (!files[0].size) problem = "This file is empty. Choose a SnapGene .dna file.";
  else if (files[0].size > 5 * 1024 * 1024) problem = "The SnapGene file exceeds 5 MiB.";
  if (problem) {
    el("picker").value = "";
    message("file-error", problem + (file ? " The existing attachment is unchanged." : ""));
  } else setFile(files[0]);
}

el("attach").onclick = () => el("picker").click();
el("picker").onchange = event => select(event.target.files);
el("remove").onclick = () => { setFile(null); el("attach").focus(); };
for (const type of ["dragover", "drop"]) {
  document.addEventListener(type, event => {
    if (event.dataTransfer.types.includes("Files")) event.preventDefault();
  });
}
el("composer").ondragover = event => {
  if (event.dataTransfer.types.includes("Files")) el("composer").classList.add("drag");
};
el("composer").ondragleave = event => {
  if (!el("composer").contains(event.relatedTarget)) el("composer").classList.remove("drag");
};
el("composer").ondrop = event => {
  el("composer").classList.remove("drag");
  select(event.dataTransfer.files);
};

function encode(value) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = reader.onabort = () => reject(new Error("File unavailable"));
    reader.readAsDataURL(value);
  });
}

const input = el("request");
function fill(value) {
  input.value = value;
  input.focus();
  input.scrollTop = 0;
  message("alert", "");
}
document.querySelectorAll(".example").forEach(button => {
  button.onclick = () => {
    if (!draft && input.value.trim()) draft = input.value;
    el("undo").hidden = !draft;
    fill(button.textContent.trim());
  };
});
el("undo").onclick = () => {
  fill(draft);
  draft = null;
  el("undo").hidden = true;
};

const scrollBox = el("scroll");
function latest() {
  following = true;
  scrollBox.scrollTop = scrollBox.scrollHeight;
  el("jump").hidden = true;
}
el("jump").onclick = () => { latest(); scrollBox.focus({preventScroll:true}); };
scrollBox.onscroll = () => {
  if (el("activity").hidden) return;
  following = scrollBox.scrollHeight - scrollBox.scrollTop - scrollBox.clientHeight < 6;
  el("jump").hidden = following;
};

function panel(open, moveFocus = false) {
  const drawer = open && narrow.matches;
  el("activity").hidden = !open;
  el("toggle").hidden = open && !narrow.matches;
  el("toggle").setAttribute("aria-expanded", String(open));
  el("work").classList.toggle("closed", !open);
  el("shade").hidden = !drawer;
  document.body.classList.toggle("drawer", drawer);
  document.querySelector("header").inert = el("main-run").inert = drawer;
  if (open && following) latest();
  if (moveFocus) el(open ? "collapse" : "toggle").focus({preventScroll:true});
}
el("toggle").onclick = () => panel(true, true);
el("shade").onclick = el("collapse").onclick = () => panel(false, true);
narrow.onchange = () => { if (started) panel(!narrow.matches && !review.round); };
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && !el("activity").hidden) panel(false, true);
});

function activity(job, running, status) {
  if (job.first_id > cursor + 1) el("truncated").hidden = false;
  for (const item of job.activity || []) {
    if (item.id <= cursor) continue;
    cursor = item.id;
    const line = document.createElement("p");
    line.textContent = item.line;
    el("log").append(line);
  }
  el("dots").hidden = !running;
  message("activity-state", status);
  if (following && !el("activity").hidden) latest();
}

function questions(job) {
  if (job.status !== "question") {
    round = undefined;
    el("clarify").hidden = true;
    el("questions").replaceChildren();
    message("background", "");
    return;
  }
  const nextRound = job.round ?? JSON.stringify(job.questions);
  if (round === nextRound) return;
  round = nextRound;
  if (narrow.matches) panel(false);
  el("clarify").hidden = false;
  message("background", job.background || "");
  el("questions").replaceChildren();
  job.questions.forEach((text, i) => {
    const label = document.createElement("label");
    label.textContent = text;
    const heading = document.createElement("strong");
    heading.textContent = "Why we’re asking";
    const why = document.createElement("p");
    why.id = "why" + i;
    why.textContent = job.explanations?.[i] ||
      "This part of the design request is still open. Describe the option to use or explain what you meant.";
    const answer = document.createElement("textarea");
    answer.required = true;
    answer.maxLength = 2000;
    answer.rows = 2;
    answer.autocomplete = "off";
    answer.id = label.htmlFor = "answer" + i;
    const help = (job.background ? "background " : "") + why.id;
    answer.setAttribute("aria-describedby", help);
    const note = document.createElement("p");
    note.id = "edge-note" + i;
    note.className = "edge-note";
    note.hidden = true;
    note.setAttribute("role", "status");
    answer.oninput = () => {
      const edge = /^[ \t]*\n|\n[ \t]*$/.test(answer.value);
      message(note.id, edge ? "Empty lines at the start or end are removed. To count a missing row, mark it with a word such as “missing”." : "");
      answer.setAttribute("aria-describedby", edge ? help + " " + note.id : help);
    };
    el("questions").append(label, heading, why, answer, note);
  });
  el("answer0").focus({preventScroll:true});
  const label = el("questions").firstElementChild;
  const last = job.questions.length === 1 ? el("answer") : el("answer0");
  const top = label.getBoundingClientRect().top;
  const bottom = last.getBoundingClientRect().bottom;
  if (top < 0) {
    label.scrollIntoView({block:"start"});
  } else if (bottom > innerHeight - 16) {
    // Keep the prompt visible when the whole decision needs only a small nudge.
    window.scrollBy(0, Math.min(top - 16, bottom - innerHeight + 16));
  }
}

function show(job) {
  const status = job.status;
  unconfirmed = false;
  el("entry").hidden = true;
  el("work").hidden = false;
  if (!started) {
    started = true;
    setFile(null);
    draft = null;
    input.value = "";
    panel(!narrow.matches);
    window.scrollTo(0, 0);
    el("status").focus({preventScroll:true});
  }
  if (job.request) {
    el("submitted").hidden = false;
    message("prompt", job.request);
  }
  const reconnecting = job.heartbeat > 15 && !["question", "stopping"].includes(status);
  const picking = status === "review" && (job.review?.kind || review.kind) === "candidates";
  const title = reconnecting ? "Reconnecting to the worker" : picking ? "Choose candidates to evaluate" : states[status][0];
  message("status", title);
  message("detail", reconnecting ? "Keep this tab open while the worker reconnects." :
    picking ? "Screening can take minutes. Selecting fewer candidates can save time. Only selected candidates will be evaluated." : states[status][1]);
  if (job.run) message("run", "Run ID " + job.run);
  const active = ["waiting", "running", "answered", "question", "review", "decided", "stopping"].includes(status);
  el("cancel").hidden = !active || status === "stopping";
  el("reset").hidden = active;
  el("results").hidden = status !== "complete";
  if (status === "complete") {
    el("report-source").textContent = job.report;
    renderReport(el("report"), job.report);
  }
  const running = status === "running" && !reconnecting;
  const elapsed = Math.floor(job.elapsed / 60) + "m " + job.elapsed % 60 + "s";
  activity(job, running, running ? "Running · " + elapsed : status === "question" ? "Waiting for your answer" : title);
  questions(job);
  review.show(job);
  if (["question", "review"].includes(lastStatus) && !["question", "review"].includes(status))
    el("status").focus({preventScroll:true});
  lastStatus = status;
  if (active) timer = setTimeout(refresh, 1800);
}

function releaseDraft() {
  sessionStorage.removeItem(storageKey);
  key = null;
  unconfirmed = false;
}
function reconnect(error) {
  if (key && error.code === 404) {
    if (!unconfirmed) return show({status:"expired"});
    releaseDraft();
    message("alert", "The worker did not receive the design request. Your draft is ready to retry.");
  } else {
    el("dots").hidden = true;
    message("activity-state", "Reconnecting");
    const denied = localSite && error.code === 403;
    const info = denied ? "Use the private link printed in the current pilot terminal." :
      "Reconnecting to the Space. Checking design request status before retrying.";
    if (started) {
      message("status", "Reconnecting");
      message("detail", info);
    } else {
      message("availability", "Offline");
      message("alert", info);
    }
  }
  available = false;
  el("submit").disabled = true;
  timer = setTimeout(refresh, 2500);
}

async function refresh() {
  const current = revision;
  if (sending) return;
  try {
    const response = await api(key ? "status" : "availability");
    if (current !== revision) return;
    el("demo").hidden = !response.demo;
    if (key) {
      message("alert", "");
      show(response);
    } else {
      const [label, notice] = availability[response.status];
      message("availability", label);
      message("notice", notice);
      available = response.status === "ready";
      canReview = response.reviews === true;
      if (available && !canReview && el("manual").checked)
        message("notice", "This worker needs an update to review plans. You can still use automatic mode.");
      el("availability").classList.toggle("ready", available);
      if (el("alert").textContent.startsWith("Reconnecting")) message("alert", "");
      busy(false);
      timer = setTimeout(refresh, 5000);
    }
  } catch (err) {
    if (current === revision) reconnect(err);
  }
}

async function send(action, data) {
  if (sending) return;
  revision++;
  clearTimeout(timer);
  message("alert", "");
  unconfirmed = action === "submit" || action === "upload";
  busy(true);
  try {
    if (action === "upload") {
      try {
        data.attachment = await encode(file);
        data.filename = file.name;
      } catch {
        message("file-error", "Could not read the attachment. Choose the file again.");
        unconfirmed = false;
        timer = setTimeout(refresh, 2500);
        return;
      }
    }
    if (unconfirmed) {
      key = Array.from(crypto.getRandomValues(new Uint8Array(32)), b => b.toString(16).padStart(2, "0")).join("");
      sessionStorage.setItem(storageKey, key);
    }
    const response = await api(action, data);
    show(response);
  } catch (err) {
    if (unconfirmed && [400, 403, 409, 413, 422, 503].includes(err.code)) {
      releaseDraft();
      if (action === "upload" && [413, 422].includes(err.code))
        message("file-error", err.problem || "The SnapGene file exceeds 5 MiB.");
      else message("alert", "The worker could not accept this design request. Check availability and try again.");
      timer = setTimeout(refresh, 1000);
    } else reconnect(err);
  } finally {
    busy(false);
  }
}

const review = createReview(el, send, panel);
el("manual").onchange = () => {
  if (available && !canReview)
    message("notice", el("manual").checked ? "This worker needs an update to review plans. You can still use automatic mode." : "");
  busy(sending);
  message("mode-hint", el("manual").checked ? "Approve the plan and choose which candidates to evaluate." :
    "Automatic mode skips both approvals. Follow-up questions still pause the run.");
};
el("compose").onsubmit = event => {
  event.preventDefault();
  if (sending || key) return;
  if (el("manual").checked && !canReview) return;
  const request = input.value.trim();
  if (!request) {
    message("alert", "Enter a design request first.");
    input.focus();
    return;
  }
  send(file ? "upload" : "submit", {request, reviews: el("manual").checked});
};
el("clarify").onsubmit = event => {
  event.preventDefault();
  const fields = Array.from(el("questions").querySelectorAll("textarea"));
  const empty = fields.find(field => !field.value.trim());
  if (empty) return empty.focus();
  send("answer", {answers: fields.map(field => field.value.trim()), round: Number.isInteger(round) ? round : undefined});
};
el("cancel").onclick = () => send("cancel");
el("reset").onclick = () => {
  releaseDraft();
  // A reload would otherwise restore the bottom of a long report over the
  // new request form. Leave normal same-tab recovery alone.
  window.scrollTo(0, 0);
  location.reload();
};
el("download").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([el("report-source").textContent], {type:"text/plain;charset=utf-8"}));
  link.download = "MODAL-ASO-report.md";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
};
if (key) el("entry").hidden = true;
refresh();
