// saetta.dev: theme toggle, tabs, copy buttons, and the terminal replays (what `saetta auto` and the
// local API print; simulated, labelled as such on the page).

const root = document.documentElement;
document.getElementById("theme").addEventListener("click", () => {
  const t = root.dataset.theme === "light" ? "dark" : "light";
  root.dataset.theme = t;
  try { localStorage.setItem("theme", t); } catch (e) {}
});
// phone width: the page links open from the menu button
const navBar = document.querySelector(".nav");
const navBtn = navBar?.querySelector(".nav-menu");
if (navBtn) {
  const setNav = (open) => { navBar.classList.toggle("open", open); navBtn.setAttribute("aria-expanded", String(open)); };
  navBtn.addEventListener("click", () => setNav(!navBar.classList.contains("open")));
  for (const a of navBar.querySelectorAll(".nav-pages a")) a.addEventListener("click", () => setNav(false));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") setNav(false); });
  document.addEventListener("click", (e) => { if (!navBar.contains(e.target)) setNav(false); });
}


// tabs: the install box (which command block shows; Copy follows it) and the session captures
for (const box of document.querySelectorAll(".install")) {
  const copy = box.querySelector(".copy");
  for (const t of box.querySelectorAll(".itab")) {
    t.addEventListener("click", () => {
      for (const o of box.querySelectorAll(".itab")) {
        const on = o === t;
        o.setAttribute("aria-selected", on ? "true" : "false");
        document.getElementById(o.getAttribute("aria-controls")).hidden = !on;
      }
      copy.dataset.copy = t.getAttribute("aria-controls");
    });
  }
}
for (const fig of document.querySelectorAll("[data-tabs]")) {
  const title = fig.querySelector("[data-title]");
  for (const t of fig.querySelectorAll("button[data-shot]")) {
    t.addEventListener("click", () => {
      for (const o of fig.querySelectorAll("button[data-shot]")) o.setAttribute("aria-selected", o === t ? "true" : "false");
      for (const img of fig.querySelectorAll("img[data-shot]")) img.hidden = img.dataset.shot !== t.dataset.shot;
      title.textContent = t.textContent;
    });
  }
}

for (const b of document.querySelectorAll(".copy")) {
  b.addEventListener("click", async () => {
    const text = document.getElementById(b.dataset.copy).innerText.split("\n").filter((l) => !l.startsWith("#")).join("\n");
    try {
      await navigator.clipboard.writeText(text);
      b.classList.add("done"); b.setAttribute("aria-label", "Copied"); b.title = "Copied";
      setTimeout(() => { b.classList.remove("done"); b.setAttribute("aria-label", "Copy"); b.title = "Copy"; }, 1500);
    } catch (e) { b.title = "Select the text to copy it"; }
  });
}

const term = document.getElementById("term");
const metaL = document.getElementById("meta-l");
const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
const pad = (s, n) => s + " ".repeat(Math.max(0, n - s.length));
let run = 0; // bumped on tab change: an older replay stops at its next step

const models = [["coder", "downloaded, recommended"], ["full", "105 GB"], ["27b-turbo", "20 GB"], ["27b-8bit", "29 GB"], ["27b-4bit", "16 GB"]];
const agents = [["Saetta Code", "built in, recommended"], ["Claude Code", "installed"], ["pi", "installed"], ["opencode", "not installed"]];
const menu = (title, rows, sel) =>
  `${title}\n` + rows.map(([a, b], i) => i === sel
    ? `  <span class="sel"><span class="a">&gt;</span> ${pad(a, 16)}${b} </span>`
    : `    ${pad(a, 16)}<span class="d">${b}</span>`).join("\n");

async function type(id, prefix, text) {
  for (let i = 0; i <= text.length; i++) {
    if (id !== run) return false;
    term.innerHTML = prefix + esc(text.slice(0, i)) + '<span class="cursor"></span>';
    await sleep(45 + Math.random() * 40);
  }
  return true;
}
async function show(id, html, ms) {
  if (id !== run) return false;
  term.innerHTML = html;
  await sleep(ms);
  return id === run;
}

async function auto(id) {
  const p = '<span class="d">~/project</span> <span class="a">$</span> ';
  if (!(await type(id, p, "saetta auto"))) return;
  const intro = p + "saetta auto\nsaetta: local coding models for this Mac\n\n" +
    '<span class="d">  Apple M5 Max, 128 GB memory, 297 GB free disk</span>\n\n';
  for (const s of [0, 1, 2, 1, 0]) if (!(await show(id, intro + menu("Choose a model", models, s), s ? 380 : 1100))) return;
  const m = intro + 'Choose a model: <span class="g">coder</span> (downloaded)\n\n';
  if (!(await show(id, m + menu("Choose a coding agent", agents, 0), 1300))) return;
  const s = m + "Starting Saetta Code on coder (next time: saetta start code --pack coder)\n\n";
  if (!(await show(id, s + '<span class="cursor"></span>', 1400))) return;
  await show(id, s + '<span class="d">the model loads in the agent&rsquo;s process: no server, no HTTP</span>\n\n' +
    '<span class="a">&gt;</span> fix the failing test<span class="cursor"></span>', 4000);
}

async function api(id) {
  const p = '<span class="d">~/project</span> <span class="a">$</span> ';
  const cmd = 'curl -sN localhost:8080/v1/chat/completions -d \'{"messages":[{"role":"user","content":"Write is_prime in Python"}],"stream":true}\'';
  if (!(await type(id, p, cmd))) return;
  const head = p + esc(cmd) + "\n";
  const words = ["def", " is_prime", "(n", "):", "\\n", "    if", " n", " <", " 2", ":", " return", " False", "\\n", "    i", " =", " 2", "\\n", "    while", " i", " *", " i", " <=", " n", ":"];
  let out = "";
  for (const w of words) {
    out += `<span class="d">data:</span> {"choices":[{"delta":{"content":"<span class="a">${esc(w)}</span>"}}]}\n`;
    const lines = out.split("\n");
    if (!(await show(id, head + lines.slice(-14).join("\n") + '<span class="cursor"></span>', 70))) return;
  }
  await show(id, head + out.split("\n").slice(-13).join("\n") + '<span class="d">data:</span> [DONE]\n\n' +
    '<span class="d"># the same server answers Anthropic\'s /v1/messages: Claude Code uses that one</span>', 4200);
}

const tabs = { auto: [auto, "Qwen3.8-Flash-Next Coder on an M5 Max, 128 GB"], api: [api, "the local server, streaming, on 127.0.0.1:8080"] };
let current = "auto";

async function loop() {
  const id = ++run;
  if (reduce) {
    term.innerHTML = '<span class="a">$</span> saetta auto\n\n' + menu("Choose a model", models, 0);
    return;
  }
  while (id === run) await tabs[current][0](id);
}

for (const t of document.querySelectorAll(".tab")) {
  t.addEventListener("click", () => {
    for (const o of document.querySelectorAll(".tab")) o.setAttribute("aria-selected", o === t ? "true" : "false");
    current = t.dataset.tab;
    metaL.textContent = tabs[current][1];
    loop();
  });
}
loop();

// tour carousel: arrows, dots, swipe, keyboard; auto-advance every 5 s while visible, paused on hover or focus
for (const c of document.querySelectorAll(".carousel")) {
  const slides = [...c.querySelectorAll(".slide")], dots = [...c.querySelectorAll(".dot")];
  let i = 0, timer = null, paused = false;
  const show = (n) => {
    i = (n + slides.length) % slides.length;
    slides.forEach((s, k) => s.classList.toggle("on", k === i));
    dots.forEach((d, k) => d.classList.toggle("on", k === i));
  };
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const start = () => { if (!reduce && !timer) timer = setInterval(() => { if (!paused) show(i + 1); }, 5000); };
  const stop = () => { clearInterval(timer); timer = null; };
  c.querySelector(".prev").addEventListener("click", () => { show(i - 1); stop(); start(); });
  c.querySelector(".next").addEventListener("click", () => { show(i + 1); stop(); start(); });
  dots.forEach((d, k) => d.addEventListener("click", () => { show(k); stop(); start(); }));
  c.addEventListener("mouseenter", () => { paused = true; });
  c.addEventListener("mouseleave", () => { paused = false; });
  c.addEventListener("focusin", () => { paused = true; });
  c.addEventListener("focusout", () => { paused = false; });
  c.tabIndex = 0;
  c.addEventListener("keydown", (e) => { if (e.key === "ArrowLeft") show(i - 1); if (e.key === "ArrowRight") show(i + 1); });
  let x0 = null;
  c.addEventListener("touchstart", (e) => { x0 = e.touches[0].clientX; }, { passive: true });
  c.addEventListener("touchend", (e) => { if (x0 === null) return; const dx = e.changedTouches[0].clientX - x0; if (Math.abs(dx) > 40) show(i + (dx < 0 ? 1 : -1)); x0 = null; });
  if ("IntersectionObserver" in window) new IntersectionObserver((es) => es.forEach((en) => en.isIntersecting ? start() : stop())).observe(c);
  else start();
}

// the launch video: the YouTube player loads only when it is asked for (no third-party request before)
for (const b of document.querySelectorAll(".yt-play")) {
  b.addEventListener("click", () => {
    const f = document.createElement("iframe");
    f.src = `https://www.youtube-nocookie.com/embed/${b.dataset.yt}?autoplay=1&rel=0`;
    f.title = "Saetta video";
    f.allow = "autoplay; encrypted-media; picture-in-picture; fullscreen";
    f.allowFullscreen = true;
    b.replaceWith(f);
  });
}
