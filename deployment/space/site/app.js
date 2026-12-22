"use strict";

const el = name => document.getElementById(name);
const states = {
  waiting: ["Waiting for the worker", "Your request is next."],
  running: ["Analysis in progress", "This can take several minutes. Keep this tab open for follow-up questions."],
  answered: ["Answers submitted", "The worker will continue the analysis."],
  stopping: ["Stopping the request", "Waiting for the worker to stop. Calls already sent may incur charges."],
  question: ["More information needed", "Answer each question to continue."],
  cancelled: ["Request cancelled", "Calls already sent may incur charges."],
  complete: ["Report ready", "Save your text report now. Reports expire within an hour or when this Space restarts. Local artifact links require the original run folder."],
  paused: ["Analysis paused", "The worker could not finish. Ask the operator to check provider access and project credits before starting a new request."],
  failed: ["Analysis incomplete", "The worker could not return a complete text report. Contact the project operator."],
  disconnected: ["Connection lost", "The worker stopped responding. Check with the operator before submitting again."],
  out_of_scope: ["Outside the scope of MODAL-ASO", "Try a question about ASO research or interpreting a result."],
  timeout: ["Time limit reached", "The pilot allows up to one hour per request, including follow-up questions."],
  expired: ["Request unavailable", "The Space may have restarted or the report expired. The request was not resubmitted."],
};
const availability = {
  offline: ["Worker offline", "The project worker is offline. You can draft a question while you wait."],
  busy: ["Worker busy", "A request is in progress. This pilot runs one at a time."],
  paused: ["Requests paused", "The project cannot cover another model call. Please contact the operator."],
  ready: ["Ready for requests", ""],
};
const storageKey = "modal-job";
let key = sessionStorage.getItem(storageKey);
let timer;
let sending = false;
let lastQuestions;

async function api(action, body) {
  const reply = await fetch("/api/" + action, {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Modal-ASO": "1"},
    body: JSON.stringify({...body, key}),
    cache: "no-store",
    signal: AbortSignal.timeout(15000)
  });
  if (!reply.ok) throw Object.assign(new Error("Request unavailable"), {code: reply.status});
  return reply.json();
}

function warn(message) {
  el("alert").textContent = message;
  el("alert").hidden = !message;
}

function show(job) {
  const status = job.status;
  el("entry").hidden = true;
  el("work").hidden = false;
  [el("status").textContent, el("detail").textContent] = states[status];
  if (status === "running") {
    const duration = Math.floor(job.elapsed / 60) + "m " + job.elapsed % 60 + "s";
    const health = job.heartbeat > 15 ? "Waiting for the worker to reconnect." : "Worker connected.";
    el("detail").textContent = duration + " elapsed. " + health + " Keep this tab open for follow-up questions.";
  }
  const active = ["waiting", "running", "answered", "question", "stopping"].includes(status);
  el("cancel").hidden = !active || status === "stopping";
  el("reset").hidden = active;
  el("results").hidden = status !== "complete";
  el("clarify").hidden = status !== "question";
  if (status === "complete") el("report").textContent = job.report;
  if (status === "question" && lastQuestions !== JSON.stringify(job.questions)) {
    lastQuestions = JSON.stringify(job.questions);
    el("questions").replaceChildren();
    job.questions.forEach((question, i) => {
      const label = document.createElement("label");
      label.textContent = question;
      const answer = document.createElement("textarea");
      answer.required = true;
      answer.maxLength = 2000;
      answer.rows = 2;
      answer.id = label.htmlFor = "answer" + i;
      el("questions").append(label, answer);
    });
  } else if (status !== "question") {
    lastQuestions = null;
    el("questions").replaceChildren();
  }
  if (active) timer = setTimeout(refresh, 2500);
}

async function refresh() {
  const current = key;
  if (sending) return;
  try {
    const response = await api(key ? "status" : "availability");
    if (current !== key || sending) return;
    warn("");
    if (key) {
      show(response);
    } else {
      [el("availability").textContent, el("notice").textContent] = availability[response.status];
      el("availability").classList.toggle("ready", response.status === "ready");
      el("submit").disabled = response.status !== "ready";
      timer = setTimeout(refresh, 5000);
    }
  } catch (err) {
    if (current !== key || sending) return;
    if (key && err.code === 404) return show({status:"expired"});
    el("submit").disabled = true;
    warn("Unable to reach the Space. Checking again shortly.");
    timer = setTimeout(refresh, 5000);
  }
}

async function send(action, data) {
  if (sending) return;
  sending = true;
  clearTimeout(timer);
  el("submit").disabled = true;
  try {
    const response = await api(action, data);
    warn("");
    show(response);
  } catch (err) {
    if (action === "submit" && [400, 409, 413, 503].includes(err.code)) {
      sessionStorage.removeItem(storageKey);
      key = null;
      warn("The worker did not accept your request. Check the text and worker availability.");
    } else {
      warn("Checking request status. Please wait before trying again.");
    }
    timer = setTimeout(refresh, 2500);
  } finally {
    sending = false;
  }
}

el("compose").onsubmit = event => {
  event.preventDefault();
  const request = el("request").value.trim();
  if (!request || sending || key) return;
  key = Array.from(crypto.getRandomValues(new Uint8Array(32)), b => b.toString(16).padStart(2, "0")).join("");
  sessionStorage.setItem(storageKey, key);
  send("submit", {request});
};
el("clarify").onsubmit = event => {
  event.preventDefault();
  const answers = Array.from(el("questions").querySelectorAll("textarea"), field => field.value.trim());
  if (answers.every(Boolean)) send("answer", {answers});
};
el("cancel").onclick = () => send("cancel");
el("reset").onclick = () => {
  sessionStorage.removeItem(storageKey);
  location.reload();
};
el("download").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([el("report").textContent], {type:"text/plain;charset=utf-8"}));
  link.download = "MODAL-ASO-report.md";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
};
document.querySelectorAll("[data-prompt]").forEach(button => {
  button.onclick = () => {
    el("request").value = button.dataset.prompt;
    el("request").focus();
  };
});
refresh();
