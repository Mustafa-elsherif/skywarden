import "./styles.css";
import { CLASSES, detect, isReady, loadModel, type Detection } from "./detector";
import { assess, localExplain, suggestions, type Threat } from "./threat";

const BASE = import.meta.env.BASE_URL;
const MODEL_URL = `${BASE}models/skywarden.onnx`;
const SAMPLE_URL = `${BASE}samples/sample.jpg`;
const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/$/, "") || "";
const REPO = "https://github.com/Mustafa-elsherif/skywarden";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const canvas = $<HTMLCanvasElement>("canvas");
const ctx = canvas.getContext("2d")!;

type Media =
  | { kind: "image"; el: HTMLImageElement }
  | { kind: "video"; el: HTMLVideoElement };

let media: Media | null = null;
let lastDetections: Detection[] = [];
let lastThreat: Threat | null = null;
let scanning = false;
let scanRAF = 0;
let lastInferAt = 0;

($("repo-link") as HTMLAnchorElement).href = REPO;

/* ---------- theme ---------- */
const root = document.documentElement;
try {
  const saved = localStorage.getItem("skywarden-theme");
  if (saved) root.setAttribute("data-theme", saved);
} catch { /* storage may be unavailable */ }
$("theme-btn").addEventListener("click", () => {
  const next = root.getAttribute("data-theme") === "light" ? "dark" : "light";
  root.setAttribute("data-theme", next);
  try { localStorage.setItem("skywarden-theme", next); } catch { /* ignore */ }
});

/* ---------- engine ---------- */
async function initEngine() {
  try {
    await loadModel(MODEL_URL);
    $("engine-dot").classList.add("live");
    $("engine-status").textContent = "Engine ready";
    if (media) ($("run-btn") as HTMLButtonElement).disabled = false;
  } catch {
    $("engine-status").textContent = "Model unavailable";
  }
}
initEngine();

/* ---------- source dimensions ---------- */
function srcDims(): { w: number; h: number } {
  if (!media) return { w: 1, h: 1 };
  return media.kind === "image"
    ? { w: media.el.naturalWidth, h: media.el.naturalHeight }
    : { w: media.el.videoWidth, h: media.el.videoHeight };
}

/* ---------- media loading ---------- */
function mountMedia(m: Media, w: number, h: number) {
  media = m;
  stopScan();
  canvas.width = w;
  canvas.height = h;
  canvas.classList.remove("hidden");
  $("placeholder").classList.add("hidden");
  drawBase();
  $("dims").textContent = `${w}×${h}`;
  const ready = isReady();
  ($("run-btn") as HTMLButtonElement).disabled = !ready;
  ($("clear-btn") as HTMLButtonElement).disabled = false;
  const scanBtn = $<HTMLButtonElement>("scan-btn");
  scanBtn.classList.toggle("hidden", m.kind !== "video");
  scanBtn.disabled = !ready;
  resetReadout();
}

function loadImageFromSrc(src: string) {
  const img = new Image();
  img.crossOrigin = "anonymous";
  img.onload = () => mountMedia({ kind: "image", el: img }, img.naturalWidth, img.naturalHeight);
  img.onerror = () => { $("engine-status").textContent = "Image failed to load"; };
  img.src = src;
}

function loadVideoFromSrc(src: string) {
  const v = document.createElement("video");
  v.crossOrigin = "anonymous";
  v.muted = true;
  v.playsInline = true;
  v.preload = "auto";
  v.src = src;
  v.onloadeddata = () => {
    v.currentTime = 0;
    mountMedia({ kind: "video", el: v }, v.videoWidth, v.videoHeight);
  };
  v.onerror = () => { $("engine-status").textContent = "Video failed to load"; };
  v.onended = () => stopScan();
}

function loadFromFile(file: File) {
  if (file.type.startsWith("image/")) {
    const reader = new FileReader();
    reader.onload = () => loadImageFromSrc(reader.result as string);
    reader.readAsDataURL(file);
  } else if (file.type.startsWith("video/")) {
    loadVideoFromSrc(URL.createObjectURL(file));
  }
}

/* ---------- drawing ---------- */
function drawBase() {
  if (!media) return;
  ctx.drawImage(media.el, 0, 0, canvas.width, canvas.height);
}

function drawBoxes(dets: Detection[]) {
  const accent = getComputedStyle(root).getPropertyValue("--accent").trim() || "#e4572e";
  const lw = Math.max(2, Math.round(canvas.width / 400));
  const font = Math.max(13, Math.round(canvas.width / 45));
  ctx.lineWidth = lw;
  ctx.strokeStyle = accent;
  ctx.font = `600 ${font}px "IBM Plex Mono", monospace`;
  dets.forEach((d, i) => {
    const [x1, y1, x2, y2] = d.box;
    const w = x2 - x1, h = y2 - y1;
    const c = Math.min(w, h) * 0.28; // corner-bracket reticle, not a full box
    ctx.beginPath();
    ctx.moveTo(x1, y1 + c); ctx.lineTo(x1, y1); ctx.lineTo(x1 + c, y1);
    ctx.moveTo(x2 - c, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + c);
    ctx.moveTo(x2, y2 - c); ctx.lineTo(x2, y2); ctx.lineTo(x2 - c, y2);
    ctx.moveTo(x1 + c, y2); ctx.lineTo(x1, y2); ctx.lineTo(x1, y2 - c);
    ctx.stroke();
    const label = `${String(i + 1).padStart(2, "0")} ${d.label} ${Math.round(d.score * 100)}%`;
    const tw = ctx.measureText(label).width;
    const ly = y1 - font - 6 < 0 ? y1 + 4 : y1 - font - 6;
    ctx.fillStyle = accent;
    ctx.fillRect(x1 - lw / 2, ly, tw + 12, font + 8);
    ctx.fillStyle = "#fff";
    ctx.fillText(label, x1 + 6 - lw / 2, ly + font + 1);
  });
}

function render(dets: Detection[]) {
  drawBase();
  drawBoxes(dets);
}

/* ---------- detection ---------- */
function thresholds() {
  return {
    conf: parseInt(($("conf") as HTMLInputElement).value, 10) / 100,
    iou: parseInt(($("iou") as HTMLInputElement).value, 10) / 100,
  };
}

async function detectCurrent(): Promise<number> {
  const { w, h } = srcDims();
  const { conf, iou } = thresholds();
  const t0 = performance.now();
  lastDetections = await detect(media!.el, w, h, conf, iou);
  const ms = performance.now() - t0;
  lastThreat = assess(lastDetections, w, h);
  return ms;
}

async function run() {
  if (!media || !isReady() || scanning) return;
  const btn = $<HTMLButtonElement>("run-btn");
  btn.disabled = true;
  btn.innerHTML = '<span class="spin"></span> Scanning';
  try {
    const ms = await detectCurrent();
    render(lastDetections);
    renderThreat(lastThreat!, ms);
    renderDetections(lastDetections);
    renderChips();
  } catch {
    /* ignore a single failed pass */
  }
  btn.textContent = "Run detection";
  btn.disabled = false;
}

/* ---------- live video scan ---------- */
function stopScan() {
  scanning = false;
  if (scanRAF) cancelAnimationFrame(scanRAF);
  scanRAF = 0;
  if (media?.kind === "video") media.el.pause();
  const b = $<HTMLButtonElement>("scan-btn");
  b.textContent = "Scan video";
  b.classList.remove("primary");
  ($("run-btn") as HTMLButtonElement).disabled = !media || !isReady();
}

async function scanTick() {
  if (!scanning || media?.kind !== "video") return;
  drawBase();
  const now = performance.now();
  if (now - lastInferAt > 90) { // throttle inference; redraw every frame
    lastInferAt = now;
    try {
      const ms = await detectCurrent();
      renderThreat(lastThreat!, ms);
      renderDetections(lastDetections);
      renderChips();
    } catch { /* skip frame */ }
  }
  drawBoxes(lastDetections);
  if (media.el.ended || media.el.paused) { stopScan(); return; }
  scanRAF = requestAnimationFrame(scanTick);
}

function toggleScan() {
  if (media?.kind !== "video" || !isReady()) return;
  if (scanning) { stopScan(); return; }
  scanning = true;
  lastInferAt = 0;
  const b = $<HTMLButtonElement>("scan-btn");
  b.textContent = "Stop scan";
  b.classList.add("primary");
  ($("run-btn") as HTMLButtonElement).disabled = true;
  if (media.el.ended) media.el.currentTime = 0;
  media.el.play().then(() => { scanRAF = requestAnimationFrame(scanTick); }).catch(() => stopScan());
}

/* ---------- read-out ---------- */
function resetReadout() {
  lastDetections = []; lastThreat = null;
  $("det-list").innerHTML = '<div class="empty-note">No detections yet.</div>';
  $("det-n").textContent = "";
  ["stat-count", "stat-conf", "stat-ms"].forEach((id) => ($(id).textContent = "—"));
  const t = $("threat"); t.setAttribute("data-level", "clear");
  $("threat-level").textContent = "Standby";
  $("threat-headline").textContent = "Ready";
  $("threat-detail").textContent = "Run detection to assess the airspace.";
  ($("threat-meter") as HTMLElement).style.width = "0%";
  renderChips();
}

function renderThreat(t: Threat, ms: number) {
  const el = $("threat");
  el.setAttribute("data-level", t.level);
  $("threat-level").textContent = t.level.toUpperCase();
  $("threat-headline").textContent = t.headline;
  $("threat-detail").textContent = t.detail;
  ($("threat-meter") as HTMLElement).style.width = `${Math.round((t.level === "clear" ? 0 : t.score) * 100)}%`;
  $("stat-count").textContent = String(t.count);
  $("stat-conf").textContent = t.count ? `${Math.round(t.maxConfidence * 100)}%` : "—";
  $("stat-ms").textContent = `${ms.toFixed(0)} ms`;
}

function renderDetections(dets: Detection[]) {
  const list = $("det-list");
  $("det-n").textContent = dets.length ? `${dets.length}` : "";
  if (!dets.length) { list.innerHTML = '<div class="empty-note">No drone signature found.</div>'; return; }
  list.innerHTML = dets
    .map((d, i) => {
      const [x1, y1, x2, y2] = d.box.map(Math.round);
      return `<div class="det-row"><span class="idx">${String(i + 1).padStart(2, "0")}</span>
        <span>${d.label}<br><span class="coords">x${x1} y${y1} · ${x2 - x1}×${y2 - y1}px</span></span>
        <span class="conf">${Math.round(d.score * 100)}%</span></div>`;
    })
    .join("");
}

/* ---------- assistant ---------- */
function renderChips() {
  const chips = $("chips");
  chips.innerHTML = suggestions(lastThreat)
    .map((s) => `<button class="chip" data-q="${escapeHtml(s.q)}">${escapeHtml(s.label)}</button>`)
    .join("");
}

function addMsg(who: "user" | "bot", text: string, sources?: string[]) {
  const div = document.createElement("div");
  div.className = `msg ${who}`;
  div.innerHTML = `<span class="who">${who === "user" ? "You" : "Assistant"}</span>${escapeHtml(text)}`;
  if (sources?.length) {
    const s = document.createElement("span");
    s.className = "src";
    s.textContent = `Sources: ${sources.join(" · ")}`;
    div.appendChild(s);
  }
  $("asst-log").appendChild(div);
  $("asst-log").scrollTop = $("asst-log").scrollHeight;
}

function escapeHtml(s: string) {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]!));
}

async function ask(question: string) {
  if (!question.trim()) return;
  addMsg("user", question);
  const context = lastThreat
    ? { level: lastThreat.level, headline: lastThreat.headline, detail: lastThreat.detail, count: lastThreat.count }
    : {};
  const pending = document.createElement("div");
  pending.className = "msg bot";
  pending.innerHTML = '<span class="who">Assistant</span><span class="spin"></span> Thinking…';
  $("asst-log").appendChild(pending);
  $("asst-log").scrollTop = $("asst-log").scrollHeight;

  if (API_BASE) {
    try {
      const r = await fetch(`${API_BASE}/explain`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, context }),
      });
      if (r.ok) {
        const data = await r.json();
        pending.remove();
        $("asst-backend").textContent = data.backend;
        addMsg("bot", data.answer, data.sources);
        return;
      }
    } catch { /* fall back to local */ }
  }
  pending.remove();
  $("asst-backend").textContent = "local";
  addMsg("bot", localExplain(question, lastThreat ?? assess([], 1, 1)), ["Counter-UAS knowledge base"]);
}

/* ---------- wiring ---------- */
$("upload-btn").addEventListener("click", () => $("file-input").click());
$("file-input").addEventListener("change", (e) => {
  const f = (e.target as HTMLInputElement).files?.[0];
  if (f) loadFromFile(f);
});
$("sample-btn").addEventListener("click", () => loadImageFromSrc(SAMPLE_URL));
$("run-btn").addEventListener("click", run);
$("scan-btn").addEventListener("click", toggleScan);
$("clear-btn").addEventListener("click", () => {
  stopScan();
  if (media?.kind === "video") URL.revokeObjectURL(media.el.src);
  media = null;
  canvas.classList.add("hidden");
  $("placeholder").classList.remove("hidden");
  $("dims").textContent = "";
  ($("run-btn") as HTMLButtonElement).disabled = true;
  ($("clear-btn") as HTMLButtonElement).disabled = true;
  $("scan-btn").classList.add("hidden");
  resetReadout();
});

for (const el of [$("conf"), $("iou")]) {
  el.addEventListener("input", () => {
    $("conf-val").textContent = (parseInt(($("conf") as HTMLInputElement).value, 10) / 100).toFixed(2);
    $("iou-val").textContent = (parseInt(($("iou") as HTMLInputElement).value, 10) / 100).toFixed(2);
  });
}

const vp = $("viewport");
["dragenter", "dragover"].forEach((ev) =>
  vp.addEventListener(ev, (e) => { e.preventDefault(); vp.classList.add("dragover"); })
);
["dragleave", "drop"].forEach((ev) =>
  vp.addEventListener(ev, (e) => { e.preventDefault(); vp.classList.remove("dragover"); })
);
vp.addEventListener("drop", (e) => {
  const f = (e as DragEvent).dataTransfer?.files?.[0];
  if (f) loadFromFile(f);
});

$("chips").addEventListener("click", (e) => {
  const q = (e.target as HTMLElement).dataset.q;
  if (q) ask(q);
});
$("ask-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const input = $("ask-input") as HTMLInputElement;
  ask(input.value);
  input.value = "";
});

renderChips();
$("model-tag").textContent = `model: YOLOv8n · ${CLASSES.join(", ")}`;
