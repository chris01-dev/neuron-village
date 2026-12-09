// village.js: the village on a 480 x 320 canvas (30 x 20 tiles of 16 px) at integer nearest-neighbour scale, the
// panels beside it, and the controls. Everything shown comes from /api/poll and the per-villager endpoints.
import { sprite, emote, SW, SH } from "/static/sprites.js";
import { openBrain } from "/static/neurons.js";

const T = 16, W = 30, H = 20;
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const get = async url => (await fetch(url)).json();
const post = async url => (await fetch(url, { method: "POST" })).json();

const canvas = $("world"), ctx = canvas.getContext("2d");
const back = document.createElement("canvas"); back.width = W * T; back.height = H * T;
let map = null, state = null, lastId = 0, selected = null, scale = 2;
const actors = new Map();      // name -> {x, y (pixels), tx, ty, dir, moving, emote, emoteUntil, look}
const bubbles = new Map();     // name -> {el, until}
const tags = new Map();        // name -> element

// ---------- a small seeded random, so the scenery is the same on every load ----------
function rng(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }

// ---------- scenery ----------
function tile(g, x, y, base, specks, r) {
  g.fillStyle = base; g.fillRect(x * T, y * T, T, T);
  for (const [col, n] of specks) { g.fillStyle = col; for (let i = 0; i < n; i++) g.fillRect(x * T + Math.floor(r() * T), y * T + Math.floor(r() * T), 1, 1); }
}
function rectOutline(g, x, y, w, h, col) { g.fillStyle = col; g.fillRect(x, y, w, 1); g.fillRect(x, y + h - 1, w, 1); g.fillRect(x, y, 1, h); g.fillRect(x + w - 1, y, 1, h); }

function paintScenery() {
  const g = back.getContext("2d"), r = rng(7);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) tile(g, x, y, "#4f9a52", [["#458a49", 7], ["#62ad5e", 5], ["#3f7f45", 2]], r);
  const fill = ([x, y, w, h], base, specks) => { for (let j = y; j < y + h; j++) for (let i = x; i < x + w; i++) tile(g, i, j, base, specks, r); };
  const A = map.areas;
  // dirt paths between the places
  const path = (x0, y0, x1, y1) => { for (let x = Math.min(x0, x1); x <= Math.max(x0, x1); x++) tile(g, x, y0, "#c9a36a", [["#b98f58", 5], ["#d8b57e", 4]], r);
    for (let y = Math.min(y0, y1); y <= Math.max(y0, y1); y++) tile(g, x1, y, "#c9a36a", [["#b98f58", 5], ["#d8b57e", 4]], r); };
  path(4, 4, 14, 10); path(4, 5, 4, 8); path(14, 6, 14, 8); path(20, 5, 24, 7); path(19, 10, 24, 12); path(8, 14, 12, 12); path(14, 13, 14, 15); path(17, 13, 17, 15); path(8, 4, 12, 4);
  // plaza: cobbles
  fill(A.plaza, "#9d97a8", [["#8a8496", 9], ["#b3adbd", 6]]);
  { const [x, y, w, h] = A.plaza; g.fillStyle = "#7d7789"; for (let j = 0; j < h * T; j += 8) for (let i = (j / 8 % 2) * 8; i < w * T; i += 16) g.fillRect(x * T + i, y * T + j, 1, 8);
    for (let j = 0; j < h * T; j += 8) g.fillRect(x * T, y * T + j, w * T, 1); rectOutline(g, x * T, y * T, w * T, h * T, "#6c6678");
    for (const bx of [x + 1, x + w - 3]) { g.fillStyle = "#8a5a2b"; g.fillRect(bx * T + 2, (y + h - 1) * T + 6, 28, 4); g.fillStyle = "#6e4520"; g.fillRect(bx * T + 3, (y + h - 1) * T + 10, 2, 4); g.fillRect(bx * T + 27, (y + h - 1) * T + 10, 2, 4); } }
  // well
  { const [x, y] = A.well, cx = x * T + 16, cy = y * T + 18; g.fillStyle = "#5d5868"; g.beginPath(); g.ellipse(cx, cy, 11, 8, 0, 0, 7); g.fill();
    g.fillStyle = "#2f6fb3"; g.beginPath(); g.ellipse(cx, cy, 7, 5, 0, 0, 7); g.fill(); g.fillStyle = "#6ab7ff"; g.fillRect(cx - 3, cy - 2, 3, 1);
    g.fillStyle = "#6e4520"; g.fillRect(cx - 11, cy - 16, 2, 16); g.fillRect(cx + 9, cy - 16, 2, 16); g.fillStyle = "#a3462f"; g.fillRect(cx - 13, cy - 20, 26, 5); g.fillStyle = "#c25a3d"; g.fillRect(cx - 12, cy - 20, 24, 2); }
  // kitchen: a floor with a stove and a counter
  fill(A.kitchen, "#d9b98a", [["#c9a877", 6]]);
  { const [x, y, w, h] = A.kitchen; g.fillStyle = "#b99562"; for (let i = 0; i < w * T; i += 8) g.fillRect(x * T + i, y * T, 1, h * T); rectOutline(g, x * T, y * T, w * T, h * T, "#7a5a36");
    g.fillStyle = "#7a5a36"; g.fillRect(x * T, y * T, w * T, 5); g.fillStyle = "#4a4458"; g.fillRect(x * T + 6, y * T + 4, 22, 14); g.fillStyle = "#ff8a3d"; g.fillRect(x * T + 10, y * T + 8, 4, 4); g.fillRect(x * T + 19, y * T + 8, 4, 4);
    g.fillStyle = "#a57f52"; g.fillRect(x * T + 38, y * T + 5, 36, 10); g.fillStyle = "#e8d9b5"; g.fillRect(x * T + 42, y * T + 7, 6, 4); g.fillRect(x * T + 56, y * T + 7, 8, 5); }
  // garden: beds behind a fence
  fill(A.garden, "#7a5334", [["#6a4529", 8], ["#8b6240", 5]]);
  { const [x, y, w, h] = A.garden; g.fillStyle = "#5e3d22"; for (let j = 1; j < h; j++) g.fillRect(x * T, y * T + j * T - 1, w * T, 2);
    g.fillStyle = "#e9dcc0"; for (let i = 0; i <= w * T; i += 8) { g.fillRect(x * T + i - 1, y * T - 3, 2, 6); g.fillRect(x * T + i - 1, (y + h) * T - 3, 2, 6); } g.fillRect(x * T, y * T - 1, w * T, 1); g.fillRect(x * T, (y + h) * T - 1, w * T, 1); }
  // playground: sand, a swing, a ball
  fill(A.playground, "#e6d08f", [["#d6bf7c", 7], ["#f1dfa6", 5]]);
  { const [x, y, w, h] = A.playground; rectOutline(g, x * T, y * T, w * T, h * T, "#b9a165"); const sx = x * T + 20, sy = y * T + 14;
    g.fillStyle = "#b5493a"; g.fillRect(sx, sy, 2, 34); g.fillRect(sx + 40, sy, 2, 34); g.fillRect(sx - 2, sy, 46, 3); g.fillStyle = "#3a3346"; g.fillRect(sx + 12, sy + 3, 1, 20); g.fillRect(sx + 28, sy + 3, 1, 20);
    g.fillStyle = "#6ab7ff"; g.fillRect(sx + 10, sy + 23, 21, 3); g.fillStyle = "#ff6b6b"; g.beginPath(); g.arc((x + w - 2) * T, (y + h - 2) * T, 5, 0, 7); g.fill(); g.fillStyle = "#fff"; g.fillRect((x + w - 2) * T - 2, (y + h - 2) * T - 3, 2, 2); }
  // pond (the water itself is animated in draw())
  { const [x, y, w, h] = A.pond; g.fillStyle = "#d8c690"; g.beginPath(); g.ellipse((x + w / 2) * T, (y + h / 2) * T, w * T / 2 + 3, h * T / 2 + 3, 0, 0, 7); g.fill(); }
  // homes: an open floor, a back wall with a roof edge, a bed
  map.homes.forEach(([x, y, w, h], i) => {
    fill([x, y, w, h], "#c79f6b", [["#b78d59", 5]]);
    g.fillStyle = "#a9814f"; for (let j = 0; j < h * T; j += 8) g.fillRect(x * T, y * T + j, w * T, 1);
    const roof = ["#c0503a", "#4f7fc2", "#7b9a3f", "#b0773a", "#8e5fb0", "#3f9a94"][i % 6];
    g.fillStyle = roof; g.fillRect(x * T - 2, y * T - 6, w * T + 4, 8); g.fillStyle = "#0003"; g.fillRect(x * T - 2, y * T, w * T + 4, 2);
    rectOutline(g, x * T - 1, y * T - 6, w * T + 2, h * T + 7, "#5a3d25");
    g.clearRect(0, 0, 0, 0); g.fillStyle = "#c79f6b"; g.fillRect(x * T + 20, (y + h) * T - 1, 10, 2);       // the doorway
    g.fillStyle = "#f3ead7"; g.fillRect(x * T + 3, y * T + 5, 12, 20); g.fillStyle = roof; g.fillRect(x * T + 3, y * T + 12, 12, 13); g.fillStyle = "#fff"; g.fillRect(x * T + 5, y * T + 6, 8, 4);
  });
  // trees and flowers on the open grass
  const taken = (x, y) => Object.values(A).concat(map.homes).some(([ax, ay, aw, ah]) => x >= ax - 1 && x < ax + aw + 1 && y >= ay - 1 && y < ay + ah + 1);
  for (let i = 0; i < 46; i++) {
    const x = Math.floor(r() * W), y = Math.floor(r() * H);
    if (taken(x, y)) continue;
    const px = x * T + 8, py = y * T + 8;
    if (r() < 0.45) { g.fillStyle = "#6e4520"; g.fillRect(px - 1, py + 2, 3, 6); g.fillStyle = "#2f7a3e"; g.beginPath(); g.arc(px, py - 1, 7, 0, 7); g.fill(); g.fillStyle = "#3c9450"; g.beginPath(); g.arc(px - 2, py - 3, 4, 0, 7); g.fill(); }
    else { g.fillStyle = ["#ffd95e", "#ff9ec4", "#ffffff", "#a9d4ff"][Math.floor(r() * 4)]; g.fillRect(px, py, 2, 2); g.fillStyle = "#2f7a3e"; g.fillRect(px, py + 2, 1, 2); }
  }
}

// ---------- the frame ----------
function fit() {
  const stage = $("stage"), s = Math.max(1, Math.floor(Math.min(stage.clientWidth / (W * T), stage.clientHeight / (H * T))));
  scale = s; canvas.style.width = W * T * s + "px"; canvas.style.height = H * T * s + "px";
  const r = canvas.getBoundingClientRect(), p = stage.getBoundingClientRect();
  const b = $("bubbles"); b.style.left = r.left - p.left + "px"; b.style.top = r.top - p.top + "px";
}
addEventListener("resize", fit);

function actor(v) {
  let a = actors.get(v.name);
  if (!a) { a = { x: v.x * T, y: v.y * T, dir: "down", moving: false, emote: null, emoteUntil: 0 }; actors.set(v.name, a); }
  a.tx = v.x * T; a.ty = v.y * T; a.v = v;
  return a;
}

let lastT = performance.now();
function draw(now) {
  const dt = Math.min(0.1, (now - lastT) / 1000); lastT = now;
  if (map && state) {
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(back, 0, 0);
    // pond water, two-frame shimmer, and what can be gathered
    { const [x, y, w, h] = map.areas.pond, cx = (x + w / 2) * T, cy = (y + h / 2) * T, f = Math.floor(now / 600) % 2;
      ctx.fillStyle = "#2f6fb3"; ctx.beginPath(); ctx.ellipse(cx, cy, w * T / 2 - 2, h * T / 2 - 2, 0, 0, 7); ctx.fill();
      ctx.fillStyle = "#4a8fd6"; ctx.beginPath(); ctx.ellipse(cx - 4, cy - 3, w * T / 2 - 12, h * T / 2 - 12, 0, 0, 7); ctx.fill();
      ctx.fillStyle = "#9fd0ff"; const r = rng(3); for (let i = 0; i < 9; i++) { const a = r() * 6.28, d = r() * 0.7; ctx.fillRect(Math.round(cx + Math.cos(a) * d * (w * T / 2 - 8)) + (f ? 1 : 0), Math.round(cy + Math.sin(a) * d * (h * T / 2 - 8)), 3, 1); }
      for (let i = 0; i < Math.min(state.pond, 8); i++) { const a = i * 0.9 + now / 4000, fx = Math.round(cx + Math.cos(a) * 28), fy = Math.round(cy + Math.sin(a * 1.3) * 22); ctx.fillStyle = "#ffb547"; ctx.fillRect(fx, fy, 4, 2); ctx.fillRect(fx + (Math.cos(a) > 0 ? -2 : 4), fy - 1, 2, 4); } }
    { const [x, y, w, h] = map.areas.garden; for (let i = 0; i < Math.min(state.garden, 12); i++) { const gx = (x + 0.5 + (i % w)) * T, gy = (y + 0.4 + Math.floor(i / w) * 1.6) * T; ctx.fillStyle = "#3c9450"; ctx.fillRect(gx, gy, 5, 3); ctx.fillStyle = "#ff8a3d"; ctx.fillRect(gx + 1, gy + 3, 3, 4); } }
    // villagers, back to front
    const list = state.villagers.map(actor).sort((a, b) => a.y - b.y);
    for (const a of list) {
      const dx = a.tx - a.x, dy = a.ty - a.y, d = Math.hypot(dx, dy);
      a.moving = d > 0.5;
      if (a.moving) { const stepLen = Math.min(d, 70 * dt); a.x += dx / d * stepLen; a.y += dy / d * stepLen; a.dir = Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? "right" : "left") : (dy > 0 ? "down" : "up"); }
      const s = sprite(a.v.look), step = a.moving ? 1 + Math.floor(now / 160) % 2 : 0;
      const bob = !a.moving && !a.v.asleep && Math.floor((now + a.v.name.length * 137) / 520) % 2 ? 1 : 0;
      const px = Math.round(a.x), py = Math.round(a.y) - (SH - T);
      ctx.fillStyle = "#0003"; ctx.fillRect(px + 3, py + SH - 2, 10, 2);
      if (a.v.asleep) { ctx.save(); ctx.translate(px + 8, py + 12); ctx.rotate(Math.PI / 2); ctx.drawImage(s.down[0], -8, -10); ctx.restore(); a.emote = "zzz"; a.emoteUntil = now + 300; }
      else ctx.drawImage(s[a.dir][step], px, py + bob);
      if (selected === a.v.name) { ctx.fillStyle = "#ffcc57"; ctx.fillRect(px + 6, py - 4, 4, 2); ctx.fillRect(px + 7, py - 2, 2, 1); }
      if (a.emote && now < a.emoteUntil) { const e = emote(a.emote); if (e) ctx.drawImage(e, px + 10, py - 6 - Math.floor(now / 300) % 2); }
      const tag = tags.get(a.v.name); if (tag) { tag.style.left = (px + 8) * scale + "px"; tag.style.top = (py + SH + 1) * scale + "px"; tag.className = "nametag" + (selected === a.v.name ? " sel" : ""); }
      const b = bubbles.get(a.v.name); if (b) { if (now > b.until) { b.el.remove(); bubbles.delete(a.v.name); } else { b.el.style.left = (px + 8) * scale + "px"; b.el.style.top = (py - 4) * scale + "px"; } }
    }
    // night
    const c = state.clock, dark = c >= 1260 || c < 300 ? 0.5 : c < 360 ? 0.5 * (360 - c) / 60 : c >= 1140 ? 0.5 * (c - 1140) / 120 : 0;
    if (dark > 0) { ctx.fillStyle = `rgba(18,16,60,${dark})`; ctx.fillRect(0, 0, W * T, H * T); }
  }
  requestAnimationFrame(draw);
}

function say(name, text) {
  const old = bubbles.get(name); if (old) old.el.remove();
  const el = document.createElement("div"); el.className = "bubble"; el.textContent = text.length > 420 ? text.slice(0, 419) + "…" : text;
  $("bubbles").appendChild(el);
  bubbles.set(name, { el, until: performance.now() + Math.min(16000, 2500 + text.length * 45) });
}
function emo(name, kind, ms = 2600) { const a = actors.get(name); if (a) { a.emote = kind; a.emoteUntil = performance.now() + ms; } }

// ---------- events ----------
const clockOf = e => `${String(Math.floor(e.minute % 1440 / 60)).padStart(2, "0")}:${String(e.minute % 60).padStart(2, "0")}`;
function feed(cls, e, html, kind) {
  const d = document.createElement("div"); d.className = "feed " + cls; d.innerHTML = `<span class="t">D${e.day} ${clockOf(e)}</span>${html}`;
  if (kind) d.onclick = () => showDebug(kind, e.id);
  const f = $("feed"); f.prepend(d); while (f.children.length > 400) f.lastChild.remove();
}
function onEvent(e) {
  if (e.kind === "turn") {
    const a = e.args || {};
    if (e.tool === "talk" && e.ok) { say(e.name, a.text); feed("", e, `<span class="who">${esc(e.name)}</span> to ${esc(a.to)}: “${esc(a.text)}”`, "turn"); }
    else {
      const what = { move_to: `walks to ${a.place}`, look: "looks around", eat: `eats ${a.item}`, gather: "gathers", cook: "cooks", sleep: "goes to sleep", wash: "washes", play: "plays",
        give: `gives ${a.item} to ${a.to}`, propose_family: `proposes a family to ${a.to}`, wait: "waits", talk: `tries to talk to ${a.to}` }[e.tool] || e.tool;
      feed(e.ok ? "" : "fail", e, `<span class="who">${esc(e.name)}</span> ${esc(what)}${e.ok ? "" : " — " + esc(named(e.result, e.name))}${e.retries ? ` (${e.retries} retr${e.retries > 1 ? "ies" : "y"})` : ""}`, "turn");
      if (e.ok) emo(e.name, { eat: "food", cook: "food", gather: "food", wash: "drop", play: "note", give: "gift", propose_family: "heart", sleep: "zzz" }[e.tool]);
      else if (e.tool !== "wait") emo(e.name, "exclaim", 1500);
    }
  } else if (e.kind === "interaction" && e.type === "ignored") { emo(e.participants[0], "exclaim");
  } else if (e.kind === "experience") {
    const bits = Object.entries(e.verdicts).map(([n, v]) => `${esc(n)} ${v.valence >= 0 ? "+" : ""}${v.valence.toFixed(1)}${e.changes[n] && e.changes[n].neurons ? ` (${e.changes[n].neurons} neurons)` : ""}`);
    feed("exp", e, `${e.type}: ${bits.join(", ")}`, "verdict");
    for (const [n, v] of Object.entries(e.verdicts)) if (v.valence > 0.5 && v.intensity > 0.5) emo(n, "heart", 1800);
  } else if (e.kind === "rollback") { feed("exp", e, `<span class="who">${esc(e.name)}</span> rolled back: its language broke (${esc(e.why)})`); emo(e.name, "exclaim");
  } else if (e.kind === "night") { feed("night", e, `<span class="who">${esc(e.name)}</span> sleeps. ${esc(e.summary || "")}`);
  } else if (e.kind === "wake") { emo(e.name, "spark", 1500);
  } else if (e.kind === "day") { feed("night", e, `— Day ${e.number} —`);
  } else if (e.kind === "fitness") { feed("gen", e, "fitness: " + Object.entries(e.fitness).map(([n, f]) => `${esc(n)} ${f.toFixed(2)}`).join(", ") + ` · similarity ${e.convergence}`);
  } else if (e.kind === "genetics") { feed("gen", e, esc(e.text));
  } else if (e.kind === "pregnancy") { feed("gen", e, `${esc(e.a)} and ${esc(e.b)} are starting a family${e.arranged ? " (paired by the village: nobody had proposed)" : ""}`); emo(e.a, "heart", 4000); emo(e.b, "heart", 4000);
  } else if (e.kind === "pregnancy_failed") { feed("gen", e, `the pregnancy of ${esc(e.parents.join(" and "))} failed: the child took after A ${Math.round(e.final.a * 100)}%, B ${Math.round(e.final.b * 100)}%, the plain species ${Math.round(e.final.plain * 100)}%`);
  } else if (e.kind === "birth") { feed("birth", e, `${esc(e.child)} is born to ${esc(e.parents.join(" and "))} (${esc(e.child_species)}): takes after A ${Math.round(e.final.a * 100)}%, B ${Math.round(e.final.b * 100)}%. ${esc(e.retired)} retires.`); emo(e.child, "spark", 6000);
  } else if (e.kind === "proposal") { feed("gen", e, `${esc(e.from)} proposed a family to ${esc(e.to)}${e.mutual ? " — mutual!" : ""}`); }
}

// ---------- panels ----------
function heat(table, cv) {   // a chromosome as a heat strip: themes across, depth bands down; red = positive, blue = negative
  const bands = table.length, n = table[0].length; cv.width = n; cv.height = bands;
  const g = cv.getContext("2d"), m = Math.max(1e-9, ...table.flat().map(Math.abs));
  table.forEach((row, b) => row.forEach((v, t) => { const k = Math.sqrt(Math.abs(v) / m), c = Math.round(40 + 215 * k);
    g.fillStyle = v >= 0 ? `rgb(${c},${Math.round(40 + 60 * k)},${Math.round(50 + 30 * k)})` : `rgb(${Math.round(40 + 40 * k)},${Math.round(50 + 90 * k)},${c})`; g.fillRect(t, b, 1, 1); }));
}
function strip(title, table, themes) {
  if (!table) return `<h3>${title}</h3><p class="hint">not computed yet</p>`;
  const id = "s" + Math.random().toString(36).slice(2);
  setTimeout(() => { const cv = $(id); if (!cv) return; heat(table, cv);
    cv.onmousemove = ev => { const r = cv.getBoundingClientRect(), t = Math.floor((ev.clientX - r.left) / r.width * themes.length), b = Math.floor((ev.clientY - r.top) / r.height * table.length);
      if (themes[t] && table[b]) $(id + "l").textContent = `${themes[t]} · depth band ${b + 1}: ${table[b][t].toExponential(2)}`; }; }, 0);
  return `<h3>${title}</h3><canvas class="strip" id="${id}"></canvas><div class="striplabel" id="${id}l">themes across, depth bands down</div>`;
}
const stamp = (m, day) => `${Math.floor(m / 1440) + 1 === day ? "" : "D" + (Math.floor(m / 1440) + 1) + " "}${String(Math.floor(m % 1440 / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`;
function describe(c) {     // one line of the change log, from its recorded cause
  const k = c.cause || {}, to = k.valence >= 0 ? "toward" : "away from";
  if (k.kind === "influence") return [`after ${k.type === "conversation" ? "talking with" : "an encounter with"} ${k.with}: stepped ${to} ${k.with}'s manner`, "influence"];
  if (k.kind === "reinforcement") return [`after ${k.type === "conversation" ? "talking with" : k.type === "gift" ? "a gift with" : "an encounter with"} ${k.with} (it went ${k.valence >= 0 ? "well" : "badly"}): stepped ${to} the state it was in`, "reinforcement"];
  if (k.kind === "rollback") return [`rolled back: ${k.why || ""}`, "rollback"];
  if (k.kind === "founder") return [`seeded as a founder (origin: ${k.origin})`, "founder"];
  if (k.kind === "nature") return ["born: nature (its parents' chromosomes, crossed)", "nature"];
  if (k.kind === "nurture") return [`before birth: imitated parent ${String(k.toward).toUpperCase()}`, "nature"];
  if (k.kind === "gestation") return [`before birth: ${k.why}`, "nature"];
  if (k.kind === "prune") return ["asleep: tiny doses pruned", "prune"];
  if (k.kind === "bound") return ["total push kept within its bound", "prune"];
  return [k.kind || "changed", ""];
}
// What the world tells a villager is written to it ("You walked ..."). On the page a villager goes by its name.
function named(text, name) {
  const fix = [[/\bYou are\b/g, name + " is"], [/\bYou were\b/g, name + " was"], [/\bYou have\b/g, name + " has"], [/\bYou do not\b/g, name + " does not"],
    [/\bYou carry\b/g, name + " carries"], [/\byou are\b/g, name + " is"], [/\byou were\b/g, name + " was"],
    [/\byou have\b/g, name + " has"], [/\byou do not\b/g, name + " does not"], [/\bYour\b/g, name + "'s"], [/\byour\b/g, name + "'s"],
    [/\bYou\b/g, name], [/\byou\b/g, name]];
  // what was said stays as it was said: only the text outside quotation marks is changed
  return String(text ?? "").split(/("[^"]*")/).map((part, i) => i % 2 ? part : fix.reduce((t, [re, to]) => t.replace(re, to), part)).join("");
}
let panelFor = null, panelAt = 0;
async function showVillager(name, force) {
  if (!name) return;
  if (!force && panelFor === name && performance.now() - panelAt < 2500) return;
  panelFor = name; panelAt = performance.now();
  const d = await get("/api/villager/" + encodeURIComponent(name)), v = state.villagers.find(x => x.name === name);
  if (panelFor !== name) return;
  const need = (k, val) => `<div class="bar"><span>${k}</span><div class="track"><div class="fill ${val < 25 ? "low" : val < 50 ? "mid" : ""}" style="width:${val}%"></div></div><span class="val">${val}${d.since[k] >= 1 ? ` · ${Math.round(d.since[k])}h` : ""}</span></div>`;
  const last = d.readouts[d.readouts.length - 1], first = d.readouts[0];
  const scales = [["cold", "warm"], ["gloomy", "cheerful"], ["timid", "bold"], ["quiet", "talkative"], ["serious", "playful"], ["anxious", "calm"]];
  const readout = last ? scales.map(([lo, hi]) => `<div class="scale"><span>${lo}</span><div class="track">${first && first !== last && first[hi] != null ? `<div class="was" style="left:${first[hi] / 9 * 100}%"></div>` : ""}<div class="dot" style="left:${(last[hi] ?? 4.5) / 9 * 100}%"></div></div><span>${hi}</span></div>`).join("")
    + `<div class="striplabel">read on day ${last.day} from ${last.lines} things it said${first !== last ? "; the small mark is the first reading" : ""}</div>` : `<p class="hint">read at its first sleep, from what it said that day</p>`;
  const rel = Object.entries(d.relationships).map(([o, r]) => `<div class="bar"><span>${esc(o)}</span><div class="track"><div class="mid0"></div><div class="fill ${r.affinity < 0 ? "low" : ""}" style="left:${r.affinity < 0 ? 50 + r.affinity * 50 : 50}%;width:${Math.abs(r.affinity) * 50}%"></div></div><span class="val">${r.affinity >= 0 ? "+" : ""}${r.affinity.toFixed(2)}</span></div>`).join("") || `<p class="hint">has met nobody yet</p>`;
  const mem = list => list.map(m => `<div class="mem"><span class="t">${stamp(m.minute, state.day)}</span>${esc(named(m.text, name))}</div>`).join("") || `<p class="hint">nothing</p>`;
  const changes = d.changes.map(c => { const [what, cls] = describe(c), k = c.cause || {};
    const top = c.top.map(([s, n, a, b]) => `L${s} N${n} ${b - a >= 0 ? "+" : ""}${(b - a).toFixed(3)}`).join(", ");
    return `<div class="change ${cls}"><div class="what">${esc(what)}</div><div class="n">${k.day ? "day " + k.day + " · " : ""}${c.neurons} neurons${top ? ": " + top + (c.neurons > c.top.length ? " …" : "") : ""}${k.heard && k.heard.length ? `<br>heard: “${esc(k.heard[0])}”` : ""}</div></div>`; }).join("") || `<p class="hint">no change yet</p>`;
  const el = $("tab-villager");
  const scroll = el.scrollTop;
  el.innerHTML = `<div class="who"><canvas id="face" width="${SW}" height="${SH}" style="width:${SW * 5}px;height:${SH * 5}px"></canvas><div><div class="name">${esc(d.name)}</div>
      <div class="sub">${esc(v ? v.label : d.species)} · born day ${d.born}${d.parents.length ? " · child of " + esc(d.parents.join(" and ")) : " · founder"}</div>
      <div class="sub">at ${esc(d.place)} · carries ${esc(Object.entries(d.carries).map(([k, n]) => n + " " + k).join(", ") || "nothing")}</div>
      <div class="sub">${d.fitness != null ? "fitness " + d.fitness.toFixed(2) : "fitness after the first day"} · ${v ? v.neurons : 0} neurons pushed</div>
      <button class="big on" id="see">OPEN NEURON EXPLORER</button></div></div>
    <h3>NEEDS</h3>${Object.entries(d.needs).map(([k, x]) => need(k, x)).join("")}
    <h3>PERSONALITY READOUT</h3>${readout}
    ${strip("CHROMOSOME", d.table, d.themes)}
    <h3>RELATIONSHIPS</h3>${rel}
    <h3>CHANGE LOG</h3>${changes}
    <h3>RECENT EVENTS</h3>${mem(d.recent)}
    <h3>MEMORIES</h3>${mem(d.memories)}`;
  el.scrollTop = scroll;
  if (v) $("face").getContext("2d").drawImage(sprite(v.look).down[0], 0, 0);
  $("see").onclick = () => openBrain(name);
}

async function showVillage() {
  const d = await get("/api/lineage"), el = $("tab-village");
  const kids = n => Object.entries(d.lineage).filter(([, x]) => (x.parents || []).includes(n)).map(([k]) => k);
  const node = n => { const x = d.lineage[n] || {}, r = x.resemblance;
    return `<div class="tree"><span class="${x.retired ? "gone" : ""}">${esc(n)}</span> <span class="hint">${esc(x.species || "")}${r ? ` · takes after ${Math.round(r.a * 100)}% / ${Math.round(r.b * 100)}%` : ""}${x.retired ? " · retired day " + x.retired : ""}</span>${kids(n).map(k => `<div class="kid">${node(k)}</div>`).join("")}</div>`; };
  const roots = Object.entries(d.lineage).filter(([, x]) => !(x.parents || []).length).map(([k]) => k);
  const p = state.pregnancy;
  const hist = d.history.slice(-8).map(h => `<tr><td>day ${h.day}</td>${Object.keys(d.history[d.history.length - 1].fitness).map(n => `<td>${h.fitness[n] != null ? h.fitness[n].toFixed(2) : ""}</td>`).join("")}<td>${h.convergence}</td></tr>`).join("");
  const names = d.history.length ? Object.keys(d.history[d.history.length - 1].fitness) : [];
  el.innerHTML = `<h3>FAMILY</h3>${p ? `<p>${esc(p.a)} and ${esc(p.b)} are expecting${p.child_species ? " a " + esc(p.child_species) : ""} · ${esc(p.stage || "")} · ${p.gpu_seconds || 0} s of gestation</p>` : `<p class="hint">no child on the way</p>`}
    <p class="hint">${d.births.length} born, ${d.failed.length} pregnancies failed. A pair forms when two of the fitter villagers who like each other both propose.</p>
    <h3>LINEAGE</h3>${roots.map(node).join("") || `<p class="hint">nobody yet</p>`}
    ${d.births.map(b => `<div class="change nature"><div class="what">${esc(b.child)}: ${esc(b.parents[0])} (${esc(b.parent_species[0])}) × ${esc(b.parents[1])} (${esc(b.parent_species[1])}) → ${esc(b.child_species)}</div>
      <div class="n">picked as parent A ${Math.round(b.final.a * 100)}%, parent B ${Math.round(b.final.b * 100)}%, the plain species ${Math.round(b.final.plain * 100)}% · ${esc(b.nature.picked || "")} · ${b.gestation_gpu_seconds} s</div></div>`).join("")}
    ${d.failed.map(b => `<div class="change rollback"><div class="what">failed: ${esc(b.parents[0])} × ${esc(b.parents[1])} → ${esc(b.child_species)}</div><div class="n">A ${Math.round(b.final.a * 100)}%, B ${Math.round(b.final.b * 100)}%, plain ${Math.round(b.final.plain * 100)}%</div></div>`).join("")}
    ${strip("VILLAGE CONSENSUS" + (d.woc ? "" : " (not used: Wisdom of Crowds is off)"), d.consensus, d.themes || [])}
    <h3>FITNESS</h3>${hist ? `<table><tr><th></th>${names.map(n => `<th>${esc(n)}</th>`).join("")}<th>similarity</th></tr>${hist}</table>` : `<p class="hint">computed when the first village day ends</p>`}`;
}

async function showDebug(kind, id) {
  tab("debug");
  const el = $("tab-debug");
  try {
    const r = await fetch(`/api/${kind}/${id}`); if (!r.ok) throw new Error((await r.json()).detail);
    const d = await r.json();
    if (kind === "turn") el.innerHTML = `<h3>${esc(d.name)} · ${esc(d.time)}</h3><div class="row"><span class="k">call</span><span>${esc(d.tool)} ${esc(JSON.stringify(d.args))}</span></div><div class="row"><span class="k">result</span><span>${esc(d.result)}</span></div>`
      + d.tries.map((t, i) => `<h3>ATTEMPT ${i + 1}${t.error ? " — rejected: " + esc(t.error) : ""}</h3><div class="hint">raw output</div><pre>${esc(t.raw)}</pre><div class="hint">the exact prompt, as the model received it</div><pre>${esc(t.prompt)}</pre>`).join("");
    else el.innerHTML = `<h3>THE ORCHESTRATOR'S VERDICT</h3><pre>${esc(JSON.stringify(d.verdicts, null, 1))}</pre><h3>WHAT CHANGED</h3><pre>${esc(JSON.stringify(d.changes, null, 1))}</pre><h3>WHAT IT WAS ASKED</h3><pre>${esc(d.asked)}</pre>`;
  } catch (err) { el.innerHTML = `<p class="hint">${esc(err.message)}</p>`; }
}

function tab(name) {
  document.querySelectorAll("#tabs button").forEach(b => b.classList.toggle("on", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("on", t.id === "tab-" + name));
  if (name === "village") showVillage();
}
document.querySelectorAll("#tabs button").forEach(b => b.onclick = () => tab(b.dataset.tab));

// ---------- controls ----------
$("play").onclick = async () => { await post("/api/control/" + (state && state.paused ? "play" : "pause")); poll(); };
$("step").onclick = () => post("/api/control/step");
$("speed").onchange = e => post("/api/control/speed?value=" + e.target.value);
$("save").onclick = async () => { $("status").textContent = "saving…"; await post("/api/control/save"); $("status").textContent = "saved"; };
$("load").onclick = async () => { $("status").textContent = "loading the last save…"; const r = await fetch("/api/control/load", { method: "POST" }); $("status").textContent = r.ok ? "loaded" : "could not load: " + (await r.json()).detail; actors.clear(); };
$("neurons").onclick = () => { if (selected) openBrain(selected); };
canvas.ondblclick = () => { if (selected) openBrain(selected); };
canvas.onclick = ev => {
  const r = canvas.getBoundingClientRect(), x = (ev.clientX - r.left) / scale, y = (ev.clientY - r.top) / scale;
  let best = null, bd = 14;
  for (const [name, a] of actors) { const d = Math.hypot(a.x + 8 - x, a.y + 4 - y); if (d < bd) { bd = d; best = name; } }
  if (best) { selected = best; tab("villager"); showVillager(best, true); }
};

// ---------- the loop ----------
async function poll() {
  try {
    const d = await get("/api/poll?after=" + lastId);
    state = d.state;
    for (const e of d.events) { lastId = Math.max(lastId, e.id); onEvent(e); }
    $("clock").textContent = state.time;
    $("play").innerHTML = state.paused ? "&#9654;" : "&#10074;&#10074;";
    $("speed").value = state.speed;
    const st = $("status"); st.className = state.error ? "bad" : "";
    st.textContent = state.error ? "stopped: " + state.error : state.pregnancy ? `a child is on the way (${state.pregnancy.a} × ${state.pregnancy.b}): ${state.pregnancy.stage || ""}` : state.paused ? "paused" : `turn ${state.turns}`;
    const living = new Set(state.villagers.map(v => v.name));
    for (const v of state.villagers) if (!tags.has(v.name)) { const t = document.createElement("div"); t.className = "nametag"; t.textContent = v.name; $("bubbles").appendChild(t); tags.set(v.name, t); }
    for (const [n, t] of tags) if (!living.has(n)) { t.remove(); tags.delete(n); actors.delete(n); }
    if (selected && living.has(selected) && document.querySelector("#tab-villager.on")) showVillager(selected);
  } catch (err) { $("status").textContent = "the village is not answering"; $("status").className = "bad"; }
}

(async function start() {
  map = await get("/api/map");
  paintScenery(); fit();
  await poll();
  if (state.villagers.length) { selected = state.villagers[0].name; showVillager(selected, true); }
  setInterval(poll, 700);
  requestAnimationFrame(draw);
})();
