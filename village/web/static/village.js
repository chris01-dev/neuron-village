// village.js: the village (48 x 32 tiles of 16 px) seen through a camera at a whole-number zoom, the panels beside
// it, and the controls. Everything shown comes from /api/map, /api/poll and the per-villager endpoints.
//   drag: move the view      wheel: zoom      click: select a villager      double click: its neurons
import { sprite, emote, SW, SH } from "/static/sprites.js";
import { openBrain } from "/static/neurons.js?v=5";
import { T, paintGround, things, ground, flame, lights, findPath, sky, onDisplay } from "/static/scene.js?v=13";
import { iconURL, artPicture, artObject, paintScene } from "/static/items.js?v=13";

const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const get = async url => (await fetch(url)).json();
const post = async url => (await fetch(url, { method: "POST" })).json();

const canvas = $("world"), ctx = canvas.getContext("2d");
let map = null, back = null, state = null, lastId = 0, selected = null, scale = 2;
const cam = { x: 0, y: 0 };    // the view's top left corner, in world pixels
const actors = new Map();      // name -> {x, y (pixels), path, dir, moving, emote, emoteUntil}
const bubbles = new Map();     // name -> {el, until}
const tags = new Map();        // name -> element
const SPEED = 64;              // pixels a second

// ---------- the view ----------
function fit(keep) {
  const stage = $("stage"), w = stage.clientWidth, h = stage.clientHeight;
  if (!keep) scale = Math.max(1, Math.min(4, Math.round(Math.min(w / (map.w * T), h / (map.h * T)) + 0.35)));
  canvas.width = Math.ceil(w / scale); canvas.height = Math.ceil(h / scale);
  canvas.style.width = canvas.width * scale + "px"; canvas.style.height = canvas.height * scale + "px";
  clamp();
}
function clamp() {
  const W = map.w * T, H = map.h * T;
  cam.x = W <= canvas.width ? -Math.floor((canvas.width - W) / 2) : Math.max(0, Math.min(W - canvas.width, cam.x));
  cam.y = H <= canvas.height ? -Math.floor((canvas.height - H) / 2) : Math.max(0, Math.min(H - canvas.height, cam.y));
}
addEventListener("resize", () => map && fit(true));

function actor(v) {
  let a = actors.get(v.name);
  if (!a) { a = { x: v.x * T, y: v.y * T, tile: [v.x, v.y], path: [], dir: "down", moving: false, emote: null, emoteUntil: 0 }; actors.set(v.name, a); }
  if (a.tile[0] !== v.x || a.tile[1] !== v.y) {      // a new destination: walk there around the walls, from wherever it is now
    const from = [Math.round(a.x / T), Math.round(a.y / T)];
    a.path = findPath(map, from, [v.x, v.y]).slice(1);
    a.tile = [v.x, v.y];
  }
  a.v = v;
  return a;
}

function walk(a, dt) {
  let left = SPEED * dt * (state && ["fast", "faster", "fastest"].includes(state.speed) ? 2 : 1);
  a.moving = a.path.length > 0;
  while (left > 0 && a.path.length) {
    const [tx, ty] = a.path[0], dx = tx * T - a.x, dy = ty * T - a.y, d = Math.hypot(dx, dy);
    if (d <= left) { a.x = tx * T; a.y = ty * T; a.path.shift(); left -= d; continue; }
    a.x += dx / d * left; a.y += dy / d * left; left = 0;
    a.dir = Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? "right" : "left") : (dy > 0 ? "down" : "up");
  }
}

let lastT = performance.now();
function draw(now) {
  const dt = Math.min(0.1, (now - lastT) / 1000); lastT = now;
  if (map && state && back) {
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = "#12101a"; ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.save(); ctx.translate(-cam.x, -cam.y);
    ctx.drawImage(back, 0, 0);
    ground(ctx, map, state, now);
    // everything that stands up, back to front: trees, furniture, villagers
    const list = things(map, state, now).map(t => ({ base: t.base, thing: t }));
    for (const v of state.villagers) { const a = actor(v); if (!(carry && carry.name === v.name)) { amble(a, now); walk(a, dt); } list.push({ base: a.y + T + 0.5, actor: a }); }
    list.sort((p, q) => p.base - q.base);
    for (const item of list) {
      if (item.thing) { ctx.drawImage(item.thing.img, item.thing.x, item.thing.y); continue; }
      const a = item.actor, s = sprite(a.v.look), step = a.moving ? 1 + Math.floor(now / 150) % 2 : 0;
      const bob = !a.moving && !a.v.asleep && Math.floor((now + a.v.name.length * 137) / 520) % 2 ? 1 : 0;
      const px = Math.round(a.x), py = Math.round(a.y) - (SH - T);
      if (carry && carry.name === a.v.name) { ctx.fillStyle = "rgba(0,0,0,0.25)"; ctx.fillRect(px + 3, py + SH + 4, 10, 2); ctx.drawImage(s.down[1], px, py - 4); }
      else if (a.v.asleep && !a.moving) { ctx.save(); ctx.translate(px + 8, py + 10); ctx.rotate(Math.PI / 2); ctx.drawImage(s.down[0], -8, -10); ctx.restore(); a.emote = "zzz"; a.emoteUntil = now + 300; }
      else { ctx.fillStyle = "rgba(0,0,0,0.2)"; ctx.fillRect(px + 3, py + SH - 2, 10, 2); ctx.drawImage(s[a.dir][step], px, py + bob); }
      if (selected === a.v.name) { ctx.fillStyle = "#ffcc57"; ctx.fillRect(px + 6, py - 5, 4, 2); ctx.fillRect(px + 7, py - 3, 2, 1); }
      if (a.emote && now < a.emoteUntil) { const e = emote(a.emote); if (e) ctx.drawImage(e, px + 10, py - 7 - Math.floor(now / 300) % 2); }
      else if (a.busy && !a.moving) { const e = emote(a.busy); if (e) { ctx.globalAlpha = 0.6 + 0.2 * Math.sin(now / 400 + px); ctx.drawImage(e, px + 10, py - 6); ctx.globalAlpha = 1; } }
      const sx = (px + 8 - cam.x) * scale, tag = tags.get(a.v.name);
      if (tag) { tag.style.left = sx + "px"; tag.style.top = (py + SH + 1 - cam.y) * scale + "px"; tag.className = "nametag" + (selected === a.v.name ? " sel" : ""); }
      const b = bubbles.get(a.v.name); if (b) { if (now > b.until) { b.el.remove(); bubbles.delete(a.v.name); } else { b.el.style.left = sx + "px"; b.el.style.top = (py - 6 - cam.y) * scale + "px"; } }
    }
    flame(ctx, map, state, now);
    // night: a blue dusk over everything, with warm light from windows and the fire
    const light = sky(state.clock), dark = light.dark;
    if (light.a > 0.004) { ctx.fillStyle = `rgba(${light.r},${light.g},${light.b},${light.a})`; ctx.fillRect(cam.x, cam.y, canvas.width, canvas.height); }
    if (dark > 0) {
      for (const [sx, sy, k] of light.stars) { if ((Math.floor(now / 700) + k) % 5) { ctx.fillStyle = `rgba(255,255,255,${0.5 * dark})`; ctx.fillRect(cam.x + Math.round(sx * canvas.width), cam.y + Math.round(sy * canvas.height), 1, 1); } }
      ctx.globalCompositeOperation = "lighter";
      for (const l of lights(map, state)) for (let k = 3; k >= 1; k--) { ctx.fillStyle = `rgba(${l.col},${0.1 * dark})`; const r = Math.round(l.r * k / 3); ctx.fillRect(l.x - r, l.y - Math.round(r * 0.7), r * 2, Math.round(r * 1.4)); }
      ctx.globalCompositeOperation = "source-over";
    }
    ctx.restore();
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
// what a villager is busy with stays over its head, faintly, until its next turn: several are seen at something at once
const BUSY = { eat: "food", cook: "food", gather: "food", wash: "drop", play: "note", work: "coin", sell: "coin", buy: "coin", make_art: "gift", sleep: "zzz", use: "spark" };
function busy(name, tool) { const a = actors.get(name); if (a) a.busy = BUSY[tool] || null; }
// and between turns an idle villager shifts a tile this way or that within reach of where the village has it
function amble(a, now) {
  if (a.moving || a.v.asleep || (carry && carry.name === a.v.name) || bubbles.has(a.v.name)) return;
  if (!a.nextAmble) a.nextAmble = now + 2500 + Math.random() * 5000;
  if (now < a.nextAmble) return;
  a.nextAmble = now + 3000 + Math.random() * 6000;
  const [hx, hy] = a.tile, here = [Math.round(a.x / T), Math.round(a.y / T)];
  const at = Math.abs(here[0] - hx) + Math.abs(here[1] - hy) > 0, opts = at ? [[hx, hy]] : [[hx + 1, hy], [hx - 1, hy], [hx, hy + 1], [hx, hy - 1]];
  const free = opts.filter(([x, y]) => map.solid[y] && map.solid[y][x] === "." && ![...actors.values()].some(o => o !== a && o.tile[0] === x && o.tile[1] === y));
  if (free.length) { const to = free[Math.floor(Math.random() * free.length)], p = findPath(map, here, to).slice(1); if (p.length && p.length <= 3) a.path = p; }
}

// ---------- events ----------
const clockOf = e => `${String(Math.floor(e.minute % 1440 / 60)).padStart(2, "0")}:${String(e.minute % 60).padStart(2, "0")}`;
function feed(cls, e, html, kind) {
  const d = document.createElement("div"); d.className = "feed " + cls; d.innerHTML = `<span class="t">D${e.day} ${clockOf(e)}</span>${html}`;
  if (typeof kind === "function") { d.onclick = kind; d.classList.add("link"); }
  else if (kind) d.onclick = () => showDebug(kind, e.id);
  const box = $("tab-log"), f = $("feed"), atEnd = box.scrollHeight - box.scrollTop - box.clientHeight < 60;
  f.appendChild(d); while (f.children.length > 400) f.firstChild.remove();
  if (atEnd || !box.classList.contains("on")) box.scrollTop = box.scrollHeight;       // stays at the newest line unless you scrolled up to read
}
const GESTURE = { wave: "waves to", bow: "bows to", thank: "thanks", apologize: "apologizes to", hug: "hugs", comfort: "comforts", pat: "pats", cheer: "cheers for",
  high_five: "high-fives", dance: "dances with", play_tag: "plays tag with", race: "races", share_meal: "shares food with", tease: "teases", glare: "glares at", push: "pushes" };
const GESTURE_EMOTE = { wave: "spark", bow: "spark", thank: "heart", apologize: "drop", hug: "heart", comfort: "heart", pat: "spark", cheer: "note", high_five: "spark",
  dance: "note", play_tag: "note", race: "note", share_meal: "food", tease: "exclaim", glare: "anger", push: "anger" };
const FEEL = { happy: "heart", grateful: "heart", amused: "note", proud: "spark", comforted: "heart", curious: "spark", hurt: "drop", sad: "drop", lonely: "drop",
  afraid: "exclaim", angry: "anger", embarrassed: "drop", jealous: "anger", guilty: "drop" };
const GOOD = new Set(["happy", "grateful", "amused", "proud", "comforted", "curious", "calm"]);
const line = t => t.length > 2 ? `<i>${esc(t[0])} ${esc(t[1])}</i>` : `${esc(t[0])}: “${esc(t[1])}”`;
function onEvent(e) {
  if (e.kind === "turn") {
    const a = e.args || {};
    busy(e.name, e.ok ? e.tool : null);
    if (e.tool === "talk" && e.ok) { say(e.name, a.text); feed("", e, `<span class="who">${esc(e.name)}</span> to ${esc(a.to)}: “${esc(a.text)}”`, "turn"); }
    else {
      const what = { move_to: `walks to ${a.place}`, look: "looks around", eat: `eats ${a.item}`, gather: "gathers", cook: "cooks", sleep: "goes to sleep", wash: "washes", play: "plays",
        give: `gives ${a.item} to ${a.to}`, use: `uses the ${a.object}`, propose_family: `proposes a family to ${a.to}`, wait: "waits", talk: `tries to talk to ${a.to}`,
        interact: `${GESTURE[a.action] || a.action} ${a.to}${a.action === "push" ? " out of the way" : ""}`, invite: `asks ${a.to} to come to the ${a.place}`, knock: `knocks on ${a.on}'s door`,
        open_door: "opens the door", make_art: `makes a ${a.form}: “${a.title}”`, work: "works", sell: `sells ${a.item}`, buy: `buys a ${a.item}`,
        trade: `offers ${a.to} ${a.give} for ${a.want}`, accept: "accepts the trade" }[e.tool] || e.tool;
      if (e.ok && ["work", "sell", "buy", "accept"].includes(e.tool)) { feed("coin", e, `<span class="who">${esc(e.name)}</span> ${esc(named(e.result, e.name).replace(new RegExp("^" + e.name + " "), ""))}`, "turn"); emo(e.name, "coin"); return; }
      feed(e.ok ? "" : "fail", e, `<span class="who">${esc(e.name)}</span> ${esc(what)}${e.ok ? "" : " — " + esc(named(e.result, e.name))}${e.retries ? ` (${e.retries} retr${e.retries > 1 ? "ies" : "y"})` : ""}`, "turn");
      if (e.ok) emo(e.name, { interact: GESTURE_EMOTE[a.action] || "spark", invite: "spark", knock: "exclaim", open_door: "spark", make_art: "gift", eat: "food", cook: "food", gather: "food", wash: "drop", play: "note", give: "gift", propose_family: "heart", sleep: "zzz", use: { lute: "note", swing: "note", ball: "note", fire: "spark", bench: "zzz", hammock: "zzz", workbench: "gift", desk: "gift", stove: "food" }[a.object] || "spark" }[e.tool]);
      else if (e.tool !== "wait") emo(e.name, "exclaim", 1500);
    }
  } else if (e.kind === "interaction" && e.type === "ignored") { emo(e.participants[0], "exclaim");
  } else if (e.kind === "experience") {
    const bits = Object.entries(e.verdicts).map(([n, v]) => { const c = e.changes[n] || {};
      return `<span class="who">${esc(n)}</span> felt <b class="${GOOD.has(v.feeling) ? "up" : v.feeling === "indifferent" || v.feeling === "bored" ? "" : "down"}">${esc(v.feeling || "")}</b>`
        + (v.lesson && v.lesson !== "none" ? ` → <b class="lesson">${esc(v.lesson)}</b>` : "") + (c.neurons ? ` <span class="t">(${c.neurons} neurons moved)</span>` : ""); });
    feed("exp", e, `${esc(TYPE[e.type] || e.type)} · ${bits.join(" · ")}`, "verdict");
    for (const [n, v] of Object.entries(e.verdicts)) if (FEEL[v.feeling] && v.intensity >= 0.3) emo(n, FEEL[v.feeling], 3200);
    if (selected && e.participants.includes(selected)) showVillager(selected, true);
  } else if (e.kind === "interaction" && e.type !== "conversation" && e.type !== "ignored" && e.transcript.length > 1) {
    feed("act", e, e.transcript.map(line).join(" — "));
  } else if (e.kind === "art") { feed("art", e, `<span class="who">${esc(e.by)}</span> made a ${esc(e.form)}, “${esc(e.title)}”, about ${esc(e.about)}`, () => showArt(e.art_id));
  } else if (e.kind === "artwork") { feed("art", e, `“${esc(e.title)}” came out <b>${esc(e.quality)}</b>: ${esc(e.description || "")}`, () => showArt(e.art_id));
  } else if (e.kind === "rollback") { feed("exp", e, `<span class="who">${esc(e.name)}</span> rolled back: its language broke (${esc(e.why)})`); emo(e.name, "exclaim");
  } else if (e.kind === "night") { feed("night", e, `<span class="who">${esc(e.name)}</span> sleeps. ${esc(e.summary || "")}`);
  } else if (e.kind === "wake") { emo(e.name, "spark", 1500);
  } else if (e.kind === "day") { feed("night", e, `— Day ${e.number} —`);
  } else if (e.kind === "fitness") { feed("gen", e, "fitness: " + Object.entries(e.fitness).map(([n, f]) => `${esc(n)} ${f.toFixed(2)}`).join(", ") + ` · similarity ${e.convergence}`);
  } else if (e.kind === "genetics") { feed("gen", e, esc(e.text));
  } else if (e.kind === "pregnancy") { feed("gen", e, `${esc(e.a)} and ${esc(e.b)} are starting a family${e.arranged ? " (paired by the village: nobody had proposed)" : ""}`); emo(e.a, "heart", 4000); emo(e.b, "heart", 4000);
  } else if (e.kind === "pregnancy_failed") { feed("gen", e, `the pregnancy of ${esc(e.parents.join(" and "))} failed: the child took after A ${Math.round(e.final.a * 100)}%, B ${Math.round(e.final.b * 100)}%, the plain species ${Math.round(e.final.plain * 100)}%`);
  } else if (e.kind === "birth") { feed("birth", e, `${esc(e.child)} is born to ${esc(e.parents.join(" and "))} (${esc(e.child_species)}): takes after A ${Math.round(e.final.a * 100)}%, B ${Math.round(e.final.b * 100)}%. ${esc(e.retired)} retires.`); emo(e.child, "spark", 6000);
  } else if (e.kind === "admin") { feed("admin", e, "by hand · " + esc(e.text), /masterwork/.test(e.text) ? async () => { const so = await get("/api/society"), a = so.artworks.find(x => e.text.includes("“" + x.title + "”")); if (a) showArt(a.id); } : null);
  } else if (e.kind === "couple") { feed("birth", e, `${esc(e.a)} and ${esc(e.b)} are a couple now, after ${e.dates} dates`); emo(e.a, "heart", 5000); emo(e.b, "heart", 5000);
  } else if (e.kind === "proposal") { feed("gen", e, `${esc(e.from)} proposed a family to ${esc(e.to)}${e.mutual ? " — mutual!" : ""}`); }
}

const TYPE = { conversation: "a conversation", gesture: "a moment", gift: "a gift", ignored: "no answer", refused: "a proposal turned down", invitation: "an invitation",
  knock: "a knock at the door", visit: "a visit", trade: "a trade", purchase: "something it wanted", date: "a date", "by hand": "a trait given by hand" };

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
  if (k.kind === "lesson") return [`after ${TYPE[k.type] || "an encounter"} with ${k.with}: became ${k.lesson}`, "lesson"];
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
  const rel = Object.entries(d.relationships).sort((p, q) => q[1].affinity - p[1].affinity).map(([o, r]) => `<div class="rel"><div class="bar"><span>${esc(o)}</span><div class="track"><div class="mid0"></div><div class="fill ${r.affinity < 0 ? "low" : ""}" style="left:${r.affinity < 0 ? 50 + r.affinity * 50 : 50}%;width:${Math.abs(r.affinity) * 50}%"></div></div><span class="val">${r.affinity >= 0 ? "+" : ""}${r.affinity.toFixed(2)}</span></div>
      <div class="n">${esc(name)} sees ${esc(o)} as <b>${esc(r.bond.replace(" with you", "").replace("someone you have met", "someone met in passing").replace("someone you know well", "someone known well"))}</b>${r.back != null ? ` · ${esc(o)} feels ${r.back >= 0 ? "+" : ""}${r.back.toFixed(2)} back` : ""}${r.shared.length ? `<br>last: ${esc(named(r.shared[r.shared.length - 1].text, name))}` : ""}</div></div>`).join("") || `<p class="hint">has met nobody yet</p>`;
  // what experience has done to it, in words: each interaction, how it felt, what it left, how many neurons moved
  const marks = d.marks.map(m => `<div class="mark ${m.valence > 0.2 ? "good" : m.valence < -0.2 ? "bad" : ""}">
      <div class="what"><span class="t">${m.day === state.day ? "" : "D" + m.day + " "}${String(Math.floor(m.minute % 1440 / 60)).padStart(2, "0")}:${String(m.minute % 60).padStart(2, "0")}</span>${esc(TYPE[m.type] || m.type)}${m.with === "nobody" ? "" : " with " + esc(m.with)} · felt <b>${esc(m.feeling)}</b>${m.lesson !== "none" ? ` · became <b class="lesson">${esc(m.lesson)}</b>` : ""}</div>
      <div class="n">${m.what.map(esc).join(" / ")}</div>
      ${m.lesson !== "none" && m.why ? `<div class="n">why: ${esc(m.why)}</div>` : ""}
      <div class="n">${m.neurons ? `${m.neurons} neurons moved` + [m.lesson_neurons ? `${m.lesson_neurons} for the lesson` : "", m.reinforcement ? `${m.reinforcement} ${m.valence >= 0 ? "toward" : "away from"} the state it was in` : "", m.influence ? `${m.influence} ${m.valence >= 0 ? "toward" : "away from"} ${esc(m.with)}'s manner` : ""].filter(Boolean).map(x => " · " + x).join("") : "no neurons moved"}
        ${m.with === "nobody" ? "" : `· feeling toward ${esc(m.with)} ${m.affinity_change >= 0 ? "+" : ""}${m.affinity_change.toFixed(2)}`}</div></div>`).join("") || `<p class="hint">nothing has happened to it yet</p>`;
  const dmax = Math.max(0.05, ...d.drift.map(x => Math.abs(x.value)));
  const drift = d.drift.map(x => `<div class="scale"><span>${x.lo}</span><div class="track"><div class="mid0"></div><div class="lean" style="left:${x.value < 0 ? 50 + x.value / dmax * 50 : 50}%;width:${Math.abs(x.value) / dmax * 50}%"></div></div><span>${x.hi}</span></div>`).join("")
    + `<div class="striplabel">${d.drift.some(x => x.value) ? `the push its lessons have added along each scale (full bar = ${dmax.toFixed(2)}; its whole personality is ${d.push ?? "?"})` : "no lesson has moved it yet"}</div>`;
  const SRC = { founder: "seeded at the start", nature: "inherited from its parents", nurture: "learned from a parent before birth", gestation: "adjusted before birth", lesson: "lessons from what happened to it",
    reinforcement: "habits: what went well, more; what went badly, less", influence: "taking after (or turning from) others", rollback: "rolled back", prune: "tidied asleep", bound: "kept within bounds" };
  const stot = Object.values(d.sources).reduce((a, x) => a + x.moved, 0) || 1;
  const sources = Object.entries(d.sources).filter(([k]) => SRC[k] && !["rollback", "prune", "bound"].includes(k)).sort((p, q) => q[1].moved - p[1].moved)
    .map(([k, x]) => `<div class="bar"><span title="${esc(SRC[k])}">${esc(k)}</span><div class="track"><div class="fill src-${k}" style="width:${x.moved / stot * 100}%"></div></div><span class="val">${x.steps} step${x.steps > 1 ? "s" : ""}</span></div><div class="n" style="margin:-2px 0 3px 76px">${esc(SRC[k])}</div>`).join("") || `<p class="hint">nothing yet</p>`;
  let genes = "";
  if (d.table) {       // the chromosome in words: each theme of talk, summed over depth, the strongest first
    const tot = d.themes.map((t, i) => [t, d.table.reduce((a, row) => a + row[i], 0)]).sort((p, q) => Math.abs(q[1]) - Math.abs(p[1])).slice(0, 8), gm = Math.max(1e-9, ...tot.map(x => Math.abs(x[1])));
    genes = tot.map(([t, v]) => `<div class="scale"><span>${v < 0 ? esc(t) : ""}</span><div class="track"><div class="mid0"></div><div class="lean gene" style="left:${v < 0 ? 50 + v / gm * 50 : 50}%;width:${Math.abs(v) / gm * 50}%"></div></div><span>${v >= 0 ? esc(t) : ""}</span></div>`).join("")
      + `<div class="striplabel">its eight strongest genes. Each gene is how far its neurons move it, in a shared space all species can be read in, when the talk turns to that theme (right: more than a plain model of its species, left: less). A child gets each gene from one parent or the other.</div>`;
  }
  const mem = list => list.map(m => `<div class="mem"><span class="t">${stamp(m.minute, state.day)}</span>${esc(named(m.text, name))}</div>`).join("") || `<p class="hint">nothing</p>`;
  const changes = d.changes.map(c => { const [what, cls] = describe(c), k = c.cause || {};
    const top = c.top.map(([s, n, a, b]) => `L${s} N${n} ${b - a >= 0 ? "+" : ""}${(b - a).toFixed(3)}`).join(", ");
    return `<div class="change ${cls}"><div class="what">${esc(what)}</div><div class="n">${k.day ? "day " + k.day + " · " : ""}${c.neurons} neurons${top ? ": " + top + (c.neurons > c.top.length ? " …" : "") : ""}${k.heard && k.heard.length ? `<br>heard: “${esc(k.heard[0])}”` : ""}</div></div>`; }).join("") || `<p class="hint">no change yet</p>`;
  const el = $("tab-villager");
  const scroll = el.scrollTop, inner = {};
  el.querySelectorAll(".scrollbox").forEach(b => { inner[b.id] = b.scrollTop; });
  el.innerHTML = `<div class="who"><canvas id="face" width="${SW}" height="${SH}" style="width:${SW * 5}px;height:${SH * 5}px"></canvas><div><div class="name">${esc(d.name)}</div>
      <div class="sub">${esc(v ? v.label : d.species)} · born day ${d.born}${d.parents.length ? " · child of " + esc(d.parents.join(" and ")) : " · founder"}</div>
      <div class="sub">at ${esc(d.place)} · <img class="ic" src="${iconURL("coins")}"> ${d.coins} coins</div>
      <div class="sub">${d.fitness != null ? "fitness " + d.fitness.toFixed(2) : "fitness after the first day"} · ${v ? v.neurons : 0} neurons pushed</div>
      <div class="sub">usual bedtime ${String(Math.floor(d.bedtime / 60)).padStart(2, "0")}:${String(d.bedtime % 60).padStart(2, "0")}</div>
      ${v && v.feeling ? `<div class="sub">last felt <b>${esc(v.feeling.feeling)}</b> (with ${esc(v.feeling.with)})</div>` : ""}
      <button class="big on" id="see">OPEN NEURON EXPLORER</button></div></div>
    <h3>NEEDS</h3>${Object.entries(d.needs).map(([k, x]) => need(k, x)).join("")}
    <h3>BELONGINGS</h3>
    <div class="inv">${Object.entries(d.carries).map(([k, n]) => `<span class="slot" title="${esc(k)}"><img src="${iconURL(k)}">${n > 1 ? `<b>${n}</b>` : ""}<i>${esc(k)}</i></span>`).join("") || `<span class="hint">carries nothing</span>`}</div>
    <div class="n dim">at home: ${d.furniture.length ? d.furniture.map(f => `<span class="slot small" title="${esc(f)}"><img src="${iconURL(f)}"><i>${esc(f)}</i></span>`).join("") : "a bed and nothing else"}</div>
    <div class="n dim">work: ${Object.keys(d.skills).length ? Object.entries(d.skills).map(([p, n]) => `${n} turn${n > 1 ? "s" : ""} at the ${esc(p)}`).join(", ") : "has not worked yet"}${d.money_share != null ? ` · ${Math.round(d.money_share * 100)}% of its turns go on earning, buying, selling and trading` : ""}</div>
    <div class="n dim">would like: ${d.wants.length ? d.wants.map(x => x.startsWith("gift for ") ? "to give " + esc(x.slice(9)) + " a gift" : "a " + esc(x)).join("; ") : "nothing just now"}</div>
    <h3>HOW ${esc(d.name.toUpperCase())} COMES ACROSS</h3>${readout}
    <h3>WHAT HAS SHAPED ${esc(d.name.toUpperCase())}</h3>
    <p class="hint">${esc(d.name)}'s personality is ${v ? v.neurons : 0} neurons of its model, each pushed a little up or down. Nothing in its prompt says what it is like. After every interaction a reader model says how it felt and what it left behind, and a few neurons are moved to match.</p>
    <div class="scrollbox" id="sb-marks">${marks}</div>
    <h3>WHERE ITS LESSONS HAVE LEANED IT</h3>${drift}
    <h3>WHERE ITS PERSONALITY CAME FROM</h3>${sources}
    <h3>RELATIONSHIPS</h3>${rel}
    <h3>CHROMOSOME</h3>${genes || ""}
    ${strip("ALL GENES", d.table, d.themes)}
    <h3>NEURON CHANGE LOG</h3><div class="scrollbox" id="sb-changes">${changes}</div>
    <h3>RECENT EVENTS</h3><div class="scrollbox" id="sb-recent">${mem(d.recent)}</div>
    <h3>MEMORIES</h3><div class="scrollbox" id="sb-mem">${mem(d.memories)}</div>`;
  el.scrollTop = scroll;
  el.querySelectorAll(".scrollbox").forEach(b => { if (inner[b.id]) b.scrollTop = inner[b.id]; });
  if (v) $("face").getContext("2d").drawImage(sprite(v.look).down[0], 0, 0);
  $("see").onclick = () => openBrain(name);
}

async function showVillage() {
  const d = await get("/api/lineage"), so = await get("/api/society"), el = $("tab-village");
  const cell = (a, b) => { const r = (so.relations[a] || {})[b]; if (a === b) return `<td class="self"></td>`; if (!r) return `<td></td>`;
    const k = Math.min(1, Math.abs(r.affinity)); return `<td title="${esc(a)} sees ${esc(b)} as ${esc(r.bond)}" style="background:${r.affinity >= 0 ? `rgba(123,214,106,${0.15 + 0.6 * k})` : `rgba(255,107,107,${0.15 + 0.6 * k})`}">${r.affinity >= 0 ? "+" : ""}${r.affinity.toFixed(1)}</td>`; };
  const web = so.names.length ? `<table class="web"><tr><th></th>${so.names.map(n => `<th>${esc(n.slice(0, 4))}</th>`).join("")}</tr>${so.names.map(a => `<tr><td>${esc(a)}</td>${so.names.map(b => cell(a, b)).join("")}</tr>`).join("")}</table><div class="striplabel">how the villager in each row feels toward the one in each column</div>` : "";
  const gallery = so.artworks.slice(0, 30).map(a => `<div class="change art" data-art="${a.id}"><div class="what">“${esc(a.title)}” · ${a.quality ? esc(a.quality) + " " : ""}${esc(a.form)} by ${esc(a.by)}</div>
      <div class="n">day ${a.day}, at the ${esc(a.place)} · about ${esc(a.about)}${a.description ? `<br>${esc(a.description)}` : ""}${a.words ? `<br><i>“${esc(a.words)}”</i>` : ""}</div></div>`).join("") || `<p class="hint">nobody has made anything yet. Paintings, sculptures and carvings are made in the workshop, poems and stories in the library, songs in the plaza.</p>`;
  const kids = n => Object.entries(d.lineage).filter(([, x]) => (x.parents || []).includes(n)).map(([k]) => k);
  const node = n => { const x = d.lineage[n] || {}, r = x.resemblance;
    return `<div class="tree"><span class="${x.retired ? "gone" : ""}">${esc(n)}</span> <span class="hint">${esc(x.species || "")}${r ? ` · takes after ${Math.round(r.a * 100)}% / ${Math.round(r.b * 100)}%` : ""}${x.retired ? " · retired day " + x.retired : ""}</span>${kids(n).map(k => `<div class="kid">${node(k)}</div>`).join("")}</div>`; };
  const roots = Object.entries(d.lineage).filter(([, x]) => !(x.parents || []).length).map(([k]) => k);
  const p = state.pregnancy;
  const hist = d.history.slice(-8).map(h => `<tr><td>day ${h.day}</td>${Object.keys(d.history[d.history.length - 1].fitness).map(n => `<td>${h.fitness[n] != null ? h.fitness[n].toFixed(2) : ""}</td>`).join("")}<td>${h.convergence}</td></tr>`).join("");
  const names = d.history.length ? Object.keys(d.history[d.history.length - 1].fitness) : [];
  const purse = state.villagers.slice().sort((p, q) => q.coins - p.coins).map(v => `<div class="bar"><span>${esc(v.name)}</span><div class="track"><div class="fill src-lesson" style="width:${Math.min(100, v.coins * 2)}%"></div></div><span class="val">${v.coins} coins</span></div>`).join("");
  const stock = Object.entries(state.market || {}).map(([k, n]) => `<span class="slot small" title="${esc(k)}"><img src="${iconURL(k)}"><b>${n}</b><i>${esc(k)}</i></span>`).join("") || `<span class="hint">nothing yet: it holds what villagers sell to it</span>`;
  el.innerHTML = `<h3>MONEY</h3>${purse}<div class="n dim">at the market stall, sold by villagers: ${stock}</div><h3>WHO FEELS WHAT TOWARD WHOM</h3>${web}<h3>WORKS OF ART</h3>${gallery}<h3>FAMILY</h3>${p ? `<p>${esc(p.a)} and ${esc(p.b)} are expecting${p.child_species ? " a " + esc(p.child_species) : ""} · ${esc(p.stage || "")} · ${p.gpu_seconds || 0} s of gestation</p>` : `<p class="hint">no child on the way</p>`}
    <p class="hint">${d.births.length} born, ${d.failed.length} pregnancies failed. A pair forms when two of the fitter villagers who like each other both propose.</p>
    <h3>LINEAGE</h3>${roots.map(node).join("") || `<p class="hint">nobody yet</p>`}
    ${d.births.map(b => `<div class="change nature"><div class="what">${esc(b.child)}: ${esc(b.parents[0])} (${esc(b.parent_species[0])}) × ${esc(b.parents[1])} (${esc(b.parent_species[1])}) → ${esc(b.child_species)}</div>
      <div class="n">picked as parent A ${Math.round(b.final.a * 100)}%, parent B ${Math.round(b.final.b * 100)}%, the plain species ${Math.round(b.final.plain * 100)}% · ${esc(b.nature.picked || "")} · ${b.gestation_gpu_seconds} s</div></div>`).join("")}
    ${d.failed.map(b => `<div class="change rollback"><div class="what">failed: ${esc(b.parents[0])} × ${esc(b.parents[1])} → ${esc(b.child_species)}</div><div class="n">A ${Math.round(b.final.a * 100)}%, B ${Math.round(b.final.b * 100)}%, plain ${Math.round(b.final.plain * 100)}%</div></div>`).join("")}
    ${strip("VILLAGE CONSENSUS" + (d.woc ? "" : " (not used: Wisdom of Crowds is off)"), d.consensus, d.themes || [])}
    <h3>FITNESS</h3>${hist ? `<table><tr><th></th>${names.map(n => `<th>${esc(n)}</th>`).join("")}<th>similarity</th></tr>${hist}</table>` : `<p class="hint">computed when the first village day ends</p>`}`;
  el.querySelectorAll("[data-art]").forEach(x => { x.style.cursor = "pointer"; x.onclick = () => showArt(+x.dataset.art); });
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
  if (name === "admin") showAdmin();
  if (name === "log") { const box = $("tab-log"); box.scrollTop = box.scrollHeight; }      // the newest line first
}
document.querySelectorAll("#tabs button").forEach(b => b.onclick = () => tab(b.dataset.tab));

// a work of art, seen close: click one on the map or in the gallery
async function showArt(id) {
  const so = await get("/api/society"), a = so.artworks.find(x => x.id === id); if (!a) return;
  let box = $("art"); if (!box) { box = document.createElement("div"); box.id = "art"; document.body.appendChild(box); box.onclick = ev => { if (ev.target === box) box.classList.add("hidden"); }; }
  let pic;
  if (a.scene) pic = paintScene(a).toDataURL();
  else pic = (a.form === "painting" ? artPicture(a) : artObject(a)).toDataURL();
  const drawn = ["painting", "sculpture", "carving", "toy", "arrangement"].includes(a.form);
  box.className = "";
  box.innerHTML = `<div class="frame"><button id="art-close">CLOSE</button>
    <div class="canvas ${drawn ? "painting " + esc(a.quality || "") : ""}"><img src="${pic}"></div>
    <div class="title">“${esc(a.title)}”</div>
    <div class="by">${a.quality ? esc(a.quality) + " " : ""}${esc(a.form)} by ${esc(a.by)} · day ${a.day} · on display at the ${esc(a.place)}${a.paid ? ` · the village paid ${a.paid} coins for it` : ""}</div>
    <div class="about"><span class="k">${esc(a.by)} says it is about</span> ${esc(a.about)}</div>
    ${a.description ? `<div class="about"><span class="k">seen up close</span> ${esc(a.description)}</div>` : `<div class="about"><span class="k">not looked over yet</span></div>`}
    ${a.words ? `<div class="words">${esc(a.words)}</div>` : ""}
    ${a.thoughts && a.thoughts.length ? `<div class="about"><span class="k">what was on ${esc(a.by)}'s mind</span><div class="thoughts">${a.thoughts.map(t => "· " + esc(named(t, a.by))).join("<br>")}</div></div>` : ""}
    ${a.scene ? `<div class="about"><span class="k">what ${esc(a.by)} put in it</span><div class="thoughts">${esc(a.scene.background.join(" above, ") + " below")}<br>${a.scene.things.map(t => "· " + esc(`${t.size} ${t.colour} ${t.thing}, ${t.row} ${t.col}`)).join("<br>")}</div></div>` : ""}
    <div class="hint">${a.scene ? `Composed by ${esc(a.by)}'s own model, with its personality as it was that day and those thoughts in front of it: it chose every thing in the picture, its colour, its size and its place. The page only paints what it listed.`
      : drawn ? `${esc(a.by)}'s model did not produce a picture that could be read, so this one is drawn by the page from the words.`
      : a.words ? `Written by ${esc(a.by)}'s own model.` : ""}</div></div>`;
  $("art-close").onclick = () => box.classList.add("hidden");
}

// ---------- the admin panel: things done by hand ----------
let adminOpts = null;
const adminOn = () => !!document.querySelector("#tab-admin.on");
async function admin(action, body) {
  const r = await fetch("/api/admin/" + action, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const d = await r.json(); $("admin-said").textContent = r.ok ? d.queued + "… (the result shows in the log)" : "could not: " + d.detail; poll();
}
async function showAdmin() {
  adminOpts = adminOpts || await get("/api/admin");
  const el = $("tab-admin"), names = state.villagers.map(v => v.name), who = selected && names.includes(selected) ? selected : names[0];
  const opt = (list, sel) => list.map(x => { const [v, t] = Array.isArray(x) ? x : [x, x]; return `<option value="${esc(v)}"${v === sel ? " selected" : ""}>${esc(t)}</option>`; }).join("");
  el.innerHTML = `<p class="hint">Things done to the village by hand. Each is carried out between turns (also while paused) and reported in the log.</p>
    <h3>PICK UP AND SET DOWN</h3><p class="hint">With this tab open, drag a villager on the map and let go where it should stand.</p>
    <h3>VILLAGER</h3><div class="arow"><select id="ad-who">${opt(names, who)}</select></div>
    <h3>GIVE A TRAIT</h3><div class="arow"><select id="ad-trait">${opt(adminOpts.traits.map(([p, s]) => [p, s]))}</select><select id="ad-strength"><option value="0.08">a little</option><option value="0.15" selected>clearly</option><option value="0.3">a lot</option></select><button id="ad-trait-go">GIVE</button></div>
    <p class="hint">Moves neurons toward that trait, the same way a lesson from an experience does, then checks that the villager still speaks and acts well (rolled back if not). Takes up to a minute.</p>
    <h3>GIVE A HOBBY OR A THING</h3><div class="arow"><select id="ad-item">${opt(adminOpts.items)}</select><button id="ad-item-go">GIVE</button><button id="ad-coins-go">+20 COINS</button><button id="ad-needs-go">FILL NEEDS</button></div>
    <p class="hint">A fishing rod makes a fisher, paints a painter, a flute a player of tunes, a kite or a book a pastime; furniture is carried home when used.</p>
    <h3>MAKE A MASTERWORK</h3><div class="arow"><select id="ad-form">${opt(adminOpts.forms)}</select><button id="ad-form-go">MAKE</button></div>
    <p class="hint">The villager's own model names it, says what it is about and makes it from what is on its mind. Only how it came out is decided for it.</p>
    <h3>BETWEEN TWO VILLAGERS</h3><div class="arow"><select id="ad-a">${opt(names, who)}</select><select id="ad-b">${opt(names, names.find(n => n !== who))}</select></div>
    <div class="arow"><button id="ad-like">MAKE THEM CLOSE FRIENDS</button><button id="ad-dislike">MAKE THEM RIVALS</button><button id="ad-child">HAVE A CHILD</button></div>
    <p class="hint">A child takes several minutes of model work, spread between turns: the village must be playing. One of the two parents retires when it is born.</p>
    <div id="admin-said" class="hint"></div>`;
  const w = () => $("ad-who").value;
  $("ad-who").onchange = () => { selected = w(); };
  $("ad-trait-go").onclick = () => admin("trait", { name: w(), trait: $("ad-trait").value, strength: +$("ad-strength").value });
  $("ad-item-go").onclick = () => admin("give", { name: w(), item: $("ad-item").value });
  $("ad-coins-go").onclick = () => admin("coins", { name: w(), amount: 20 });
  $("ad-needs-go").onclick = () => admin("needs", { name: w() });
  $("ad-form-go").onclick = () => admin("masterwork", { name: w(), form: $("ad-form").value });
  $("ad-like").onclick = () => admin("affinity", { a: $("ad-a").value, b: $("ad-b").value, value: 0.8 });
  $("ad-dislike").onclick = () => admin("affinity", { a: $("ad-a").value, b: $("ad-b").value, value: -0.7 });
  $("ad-child").onclick = () => admin("offspring", { a: $("ad-a").value, b: $("ad-b").value });
}

// ---------- controls ----------
$("play").onclick = async () => { await post("/api/control/" + (state && state.paused ? "play" : "pause")); poll(); };
$("step").onclick = () => post("/api/control/step");
$("speed").onchange = e => post("/api/control/speed?value=" + e.target.value);
$("save").onclick = async () => { $("status").textContent = "saving…"; await post("/api/control/save"); $("status").textContent = "saved"; };
$("load").onclick = async () => { $("status").textContent = "loading the last save…"; const r = await fetch("/api/control/load", { method: "POST" }); $("status").textContent = r.ok ? "loaded" : "could not load: " + (await r.json()).detail; actors.clear(); };
$("neurons").onclick = () => { if (selected) openBrain(selected); };
canvas.ondblclick = () => { if (selected) openBrain(selected); };
// the map: drag to move the view, wheel to zoom, click to select, double click for the neurons
let drag = null;
let carry = null;      // a villager being carried (admin tab): {name}
const worldAt = ev => { const r = canvas.getBoundingClientRect(); return [(ev.clientX - r.left) / scale + cam.x, (ev.clientY - r.top) / scale + cam.y]; };
canvas.onmousedown = ev => {
  if (adminOn()) { const [x, y] = worldAt(ev); for (const [name, a] of actors) if (Math.hypot(a.x + 8 - x, a.y + 4 - y) < 14) { carry = { name }; canvas.style.cursor = "grabbing"; return; } }
  drag = { x: ev.clientX, y: ev.clientY, cx: cam.x, cy: cam.y, moved: false };
};
addEventListener("mousemove", ev => {
  if (carry) { const a = actors.get(carry.name), [x, y] = worldAt(ev); if (a) { a.x = x - 8; a.y = y - 8; a.path = []; } return; }
  if (!drag) return;
  const dx = ev.clientX - drag.x, dy = ev.clientY - drag.y;
  if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = true;
  if (drag.moved) { cam.x = drag.cx - Math.round(dx / scale); cam.y = drag.cy - Math.round(dy / scale); clamp(); }
});
addEventListener("mouseup", ev => {
  if (carry) { const [x, y] = worldAt(ev), name = carry.name; carry = null; canvas.style.cursor = "";
    const a = actors.get(name); if (a) a.tile = [-1, -1];       // wherever the village puts it, it walks the last steps from here
    admin("move", { name, x: Math.floor(x / T), y: Math.floor(y / T) }); return; }
  if (!drag) return;
  const was = drag; drag = null;
  if (was.moved || ev.target !== canvas) return;
  const r = canvas.getBoundingClientRect(), x = (ev.clientX - r.left) / scale + cam.x, y = (ev.clientY - r.top) / scale + cam.y;
  let best = null, bd = 16;
  for (const [name, a] of actors) { const d = Math.hypot(a.x + 8 - x, a.y + 4 - y); if (d < bd) { bd = d; best = name; } }
  if (best) { selected = best; tab("villager"); showVillager(best, true); return; }
  const tx = Math.floor(x / T), ty = Math.floor(y / T), work = onDisplay(state).find(o => o.tile[0] === tx && (o.tile[1] === ty || o.tile[1] - 1 === ty));
  if (work) showArt(work.a.id);
});
canvas.addEventListener("wheel", ev => {
  ev.preventDefault();
  const next = Math.max(1, Math.min(4, scale + (ev.deltaY < 0 ? 1 : -1)));
  if (next === scale) return;
  const r = canvas.getBoundingClientRect(), wx = (ev.clientX - r.left) / scale + cam.x, wy = (ev.clientY - r.top) / scale + cam.y;
  scale = next; fit(true);
  cam.x = Math.round(wx - (ev.clientX - r.left) / scale); cam.y = Math.round(wy - (ev.clientY - r.top) / scale); clamp();
}, { passive: false });

// ---------- the loop ----------
async function poll() {
  try {
    const d = await get("/api/poll?after=" + lastId);
    state = d.state;
    for (const e of d.events) { lastId = Math.max(lastId, e.id); onEvent(e); }
    const c = state.clock; $("clock").textContent = (c >= 1260 || c < 300 ? "☾ " : c < 420 ? "☼ dawn · " : c >= 1110 ? "☼ dusk · " : "☀ ") + state.time;
    $("play").innerHTML = state.paused ? "&#9654;" : "&#10074;&#10074;";
    $("speed").value = state.speed;
    const st = $("status"); st.className = state.error ? "bad" : "";
    st.textContent = state.error ? "stopped: " + state.error : state.pregnancy ? `a child is on the way (${state.pregnancy.a} × ${state.pregnancy.b}), done so far: ${state.pregnancy.stage || "nothing yet"}${state.paused ? " — paused: press play for it to go on" : ""}` : state.paused ? "paused" : `turn ${state.turns}`;
    // what the village is busy with: what, how far through, for how long; red when nothing has moved for a long while
    const dg = state.doing, box = $("doing");
    box.classList.toggle("hidden", !dg || !dg.what);
    if (dg && dg.what) {
      const stuck = dg.quiet != null && dg.quiet > 120 && dg.seconds > 120, part = dg.of > 1 && dg.done < dg.of;
      $("doing-text").textContent = dg.what + (dg.queued ? ` (+${dg.queued} waiting)` : "");
      $("doing-bar").className = part ? "" : "busy"; $("doing-bar").firstChild.style.width = part ? Math.max(4, dg.done / dg.of * 100) + "%" : "";
      $("doing-time").textContent = (dg.seconds >= 60 ? Math.floor(dg.seconds / 60) + " min " : "") + Math.round(dg.seconds % 60) + " s" + (part ? ` · ${dg.done}/${dg.of}` : "") + (stuck ? ` · nothing has moved for ${Math.round(dg.quiet)} s: it may be stuck` : "");
      box.classList.toggle("stuck", stuck);
    }
    const living = new Set(state.villagers.map(v => v.name));
    for (const v of state.villagers) if (!tags.has(v.name)) { const t = document.createElement("div"); t.className = "nametag"; t.textContent = v.name; $("bubbles").appendChild(t); tags.set(v.name, t); }
    for (const [n, t] of tags) if (!living.has(n)) { t.remove(); tags.delete(n); actors.delete(n); }
    for (const v of state.villagers) { const t = tags.get(v.name), f = v.feeling && state.minute - v.feeling.minute < 45 ? v.feeling.feeling : ""; const text = v.name + (f && f !== "indifferent" ? " · " + f : ""); if (t.textContent !== text) t.textContent = text; }
    if (selected && living.has(selected) && document.querySelector("#tab-villager.on")) showVillager(selected);
  } catch (err) { $("status").textContent = "the village is not answering"; $("status").className = "bad"; }
}

(async function start() {
  map = await get("/api/map");
  back = paintGround(map); fit();
  await poll();
  if (state.villagers.length) { selected = state.villagers[0].name; showVillager(selected, true); }
  setInterval(poll, 700);
  requestAnimationFrame(draw);
})();
