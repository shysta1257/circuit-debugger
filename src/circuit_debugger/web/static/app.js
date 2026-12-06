// Circuit Debugger demo: send the upload to /api/check, draw clickable boxes over the
// board image, and link each box to the issues that mention it (and back).

const form = document.getElementById("form");
const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");
const overlay = document.getElementById("overlay");
const board = document.getElementById("board");
const issuesEl = document.getElementById("issues");
const examples = document.getElementById("examples");

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.className = isError ? "error" : "";
}

function pct(value, total) {
  return `${(100 * value) / total}%`;
}

function clearActive() {
  document.querySelectorAll(".active").forEach((el) => el.classList.remove("active"));
  document.querySelectorAll(".hole").forEach((el) => el.remove());
}

function showHoles(data, holes) {
  for (const h of holes) {
    const pos = data.holes[h];
    if (!pos) continue;
    const dot = document.createElement("div");
    dot.className = "hole";
    dot.style.left = pct(pos[0], data.width);
    dot.style.top = pct(pos[1], data.height);
    overlay.appendChild(dot);
  }
}

function selectIssue(data, index) {
  clearActive();
  const issue = data.issues[index];
  issuesEl.children[index].classList.add("active");
  for (const id of issue.components) {
    overlay.querySelector(`[data-id="${CSS.escape(id)}"]`)?.classList.add("active");
  }
  showHoles(data, issue.holes);
}

function selectComponent(data, id) {
  clearActive();
  overlay.querySelector(`[data-id="${CSS.escape(id)}"]`)?.classList.add("active");
  let first = null;
  data.issues.forEach((issue, i) => {
    if (issue.components.includes(id)) {
      issuesEl.children[i].classList.add("active");
      first ??= issuesEl.children[i];
    }
  });
  first?.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

function render(data) {
  resultEl.hidden = false;
  const errors = data.issues.filter((i) => i.severity === "error").length;
  const warnings = data.issues.length - errors;
  const summary = document.getElementById("summary");
  if (data.issues.length === 0) {
    summary.textContent = data.mode === "compare" ? "Matches the design." : "No problems found.";
    summary.className = "ok";
  } else {
    summary.textContent = `${errors} error(s), ${warnings} warning(s). Click a problem or a part.`;
    summary.className = errors ? "bad" : "";
  }

  board.src = data.image;
  overlay.innerHTML = "";
  const flagged = new Set(data.issues.flatMap((i) => i.components));
  for (const c of data.components) {
    const [x1, y1, x2, y2] = c.box;
    const box = document.createElement("button");
    box.type = "button";
    box.className = "box" + (flagged.has(c.id) ? " flagged" : "");
    box.dataset.id = c.id;
    box.title = `${c.description}: ${Object.entries(c.holes).map(([p, h]) => `${p}→${h}`).join(", ")}`;
    box.style.left = pct(x1, data.width);
    box.style.top = pct(y1, data.height);
    box.style.width = pct(x2 - x1, data.width);
    box.style.height = pct(y2 - y1, data.height);
    const label = document.createElement("span");
    label.textContent = c.id;
    box.appendChild(label);
    box.addEventListener("click", () => selectComponent(data, c.id));
    overlay.appendChild(box);
  }

  issuesEl.innerHTML = "";
  data.issues.forEach((issue, i) => {
    const li = document.createElement("li");
    li.className = `issue ${issue.severity}`;
    li.tabIndex = 0;
    li.innerHTML = '<div class="tag"></div><div class="msg"></div><div class="why"></div>';
    li.querySelector(".tag").textContent = `${issue.severity} · ${issue.rule}`;
    li.querySelector(".msg").textContent = issue.message;
    li.querySelector(".why").textContent = issue.explanation;
    li.addEventListener("click", () => selectIssue(data, i));
    li.addEventListener("keydown", (e) => e.key === "Enter" && selectIssue(data, i));
    issuesEl.appendChild(li);
  });

  const notes = document.getElementById("notes");
  notes.innerHTML = "";
  for (const n of data.notes) {
    const li = document.createElement("li");
    li.textContent = n;
    notes.appendChild(li);
  }
  document.getElementById("circuit-json").textContent = JSON.stringify(data.circuit, null, 2);
}

async function submit(formData) {
  const button = form.querySelector("button");
  button.disabled = true;
  setStatus("Checking…");
  try {
    const res = await fetch("/api/check", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `server error ${res.status}`);
    setStatus("");
    render(data);
  } catch (err) {
    setStatus(err.message, true);
  } finally {
    button.disabled = false;
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  submit(new FormData(form));
});

examples.addEventListener("change", async () => {
  if (!examples.value) return;
  const text = await (await fetch(`/api/examples/${examples.value}`)).text();
  const fd = new FormData();
  fd.append("file", new Blob([text], { type: "application/json" }), `${examples.value}.json`);
  submit(fd);
});

fetch("/api/examples")
  .then((r) => r.json())
  .then((list) => {
    for (const ex of list) examples.add(new Option(ex.name, ex.id));
  });
