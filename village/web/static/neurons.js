// neurons.js: a villager's internal neurons. The Neuron Explorer's 3D map, adapted to the village's pixel look:
// the same layout (layers run left to right along the residual stream; each layer is a token-mixer slab and then
// the MLP drawn as a sheet of its neurons) and the same colour meanings (amber = pushed up, magenta = pushed down,
// cyan / violet = firing above / below), but drawn at a third of the screen's resolution with square points, hard
// lines and no glow, and scaled up without smoothing.
//
// What is shown: every MLP neuron of the villager's model as a dim dot; the neurons its personality pushes, sized by
// dose; and its last turn replayed token by token (per site, the neurons furthest from their usual activation).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const SHEET = 4.2, GAP = 1.9, SHEET_Y0 = 0.7, ATTN_DX = -0.62, MLP_DX = 0.18, PX = 3, TOKENS_PER_S = 5;
const COL = { idle: [0.11, 0.13, 0.17], up: [1.0, 0.71, 0.28], down: [1.0, 0.28, 0.84], fireUp: [0.62, 0.94, 1.0], fireDown: [0.69, 0.42, 1.0],
  wire: 0x39445a, sheet: 0x4b5a78, slab: 0x2a3348, pick: 0xffffff };
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// square points of a whole number of screen pixels: no round sprite, no halo
function pixelPoints(sized) {
  return new THREE.RawShaderMaterial({
    uniforms: { px: { value: 1 } },
    vertexShader: `precision highp float; uniform mat4 modelViewMatrix, projectionMatrix; uniform float px;
      attribute vec3 position; attribute vec3 color; ${sized ? "attribute float size;" : ""} varying vec3 vC;
      void main() { vC = color; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); gl_PointSize = floor(px${sized ? " * size" : ""} + 0.5); }`,
    fragmentShader: "precision highp float; varying vec3 vC; void main() { gl_FragColor = vec4(vC, 1.0); }",
    depthTest: !sized, depthWrite: !sized,
  });
}

let view = null;

function build(canvas, data) {
  const L = data.sites, N = data.inter, side = Math.ceil(Math.sqrt(N));
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false });
  renderer.setPixelRatio(1);
  renderer.setClearColor(0x07060c);
  const scene = new THREE.Scene();
  const span = (L - 1) * GAP, mid = new THREE.Vector3(span / 2, SHEET_Y0 + SHEET / 2 - 0.3, 0);
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, -500, 1000);
  camera.position.copy(mid).add(new THREE.Vector3(0.55, 0.42, 1).normalize().multiplyScalar(120));
  const controls = new OrbitControls(camera, canvas);
  controls.target.copy(mid); controls.enableDamping = false; controls.zoomSpeed = 0.8; controls.update();

  const at = (l, n) => { const i = n % side, j = Math.floor(n / side);
    return [l * GAP + MLP_DX, SHEET_Y0 + (j / (side - 1)) * SHEET, (i / (side - 1) - 0.5) * SHEET]; };

  // every neuron, one draw call
  const pos = new Float32Array(L * N * 3), col = new Float32Array(L * N * 3);
  for (let l = 0; l < L; l++) for (let n = 0; n < N; n++) { const k = (l * N + n) * 3, p = at(l, n); pos[k] = p[0]; pos[k + 1] = p[1]; pos[k + 2] = p[2]; col[k] = COL.idle[0]; col[k + 1] = COL.idle[1]; col[k + 2] = COL.idle[2]; }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3)); geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
  scene.add(new THREE.Points(geo, pixelPoints(false)));

  // structure: the residual wire, each layer's sheet outline and stems, the token-mixer slabs
  const wires = [], slabs = [];
  const seg = (a, b, into) => into.push(a[0], a[1], a[2], b[0], b[1], b[2]);
  seg([ATTN_DX - 1.6, 0, 0], [span + MLP_DX + 1.4, 0, 0], wires);
  for (let l = 0; l < L; l++) {
    const x = l * GAP, mx = x + MLP_DX, ax = x + ATTN_DX, h = SHEET / 2, y0 = SHEET_Y0, y1 = SHEET_Y0 + SHEET;
    const c = [[mx, y0, -h], [mx, y0, h], [mx, y1, h], [mx, y1, -h]];
    for (let i = 0; i < 4; i++) seg(c[i], c[(i + 1) % 4], wires);
    seg([mx, 0, 0], [mx, y0, 0], wires); seg([ax, 0, 0], [ax, y0, 0], wires);
    const s = SHEET * 0.46, d = [[ax, y0 + 0.2, -s], [ax, y0 + 0.2, s], [ax, y1 - 0.2, s], [ax, y1 - 0.2, -s]];
    for (let i = 0; i < 4; i++) seg(d[i], d[(i + 1) % 4], slabs);
  }
  const lines = (arr, color) => { const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(arr, 3)); const o = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color })); scene.add(o); return o; };
  lines(wires, COL.sheet); lines(slabs, COL.slab);

  // the personality: pushed neurons, sized by dose
  const B = data.bias, bp = new Float32Array(B.length * 3), bc = new Float32Array(B.length * 3), bs = new Float32Array(B.length);
  const top = Math.max(1e-6, ...B.map(b => Math.abs(b[2])));
  B.forEach(([s, n, d], i) => { const p = at(s, n), c = d >= 0 ? COL.up : COL.down; bp.set(p, i * 3); bc.set(c, i * 3); bs[i] = 2 + Math.round(3 * Math.sqrt(Math.abs(d) / top)); });
  const bg = new THREE.BufferGeometry();
  bg.setAttribute("position", new THREE.BufferAttribute(bp, 3)); bg.setAttribute("color", new THREE.BufferAttribute(bc, 3)); bg.setAttribute("size", new THREE.BufferAttribute(bs, 1));
  const biasPts = new THREE.Points(bg, pixelPoints(true)); biasPts.renderOrder = 2; scene.add(biasPts);

  // the last turn: what fires at the current token (and, dimmer, at the two before it)
  const per = data.frames.length ? data.frames[0].length : 0, FMAX = Math.max(1, per * 3);
  const fp = new Float32Array(FMAX * 3), fc = new Float32Array(FMAX * 3), fs = new Float32Array(FMAX);
  const fg = new THREE.BufferGeometry();
  fg.setAttribute("position", new THREE.BufferAttribute(fp, 3)); fg.setAttribute("color", new THREE.BufferAttribute(fc, 3)); fg.setAttribute("size", new THREE.BufferAttribute(fs, 1));
  const firePts = new THREE.Points(fg, pixelPoints(true)); firePts.renderOrder = 3; scene.add(firePts);
  // links between what fires in neighbouring layers: the strongest of each layer joined to the next layer's
  const lp = new Float32Array(L * 6), lg = new THREE.BufferGeometry();
  lg.setAttribute("position", new THREE.BufferAttribute(lp, 3));
  const links = new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: 0x2f6f86 })); links.renderOrder = 1; scene.add(links);
  // the picked neuron
  const pickG = new THREE.BufferGeometry(); pickG.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3), 3));
  pickG.setAttribute("color", new THREE.BufferAttribute(new Float32Array([1, 1, 1]), 3)); pickG.setAttribute("size", new THREE.BufferAttribute(new Float32Array([7]), 1));
  const pickPt = new THREE.Points(pickG, pixelPoints(true)); pickPt.visible = false; pickPt.renderOrder = 4; scene.add(pickPt);

  function showToken(t) {
    let k = 0;
    const strongest = new Array(L).fill(null);
    for (let back = 0; back < 3; back++) {
      const f = data.frames[t - back]; if (!f) continue;
      const fade = [1, 0.5, 0.25][back], scaleMax = Math.max(1e-6, ...f.map(r => Math.abs(r[2])));
      for (const [s, n, v] of f) {
        const p = at(s, n), c = v >= 0 ? COL.fireUp : COL.fireDown;
        fp.set(p, k * 3); fc[k * 3] = c[0] * fade; fc[k * 3 + 1] = c[1] * fade; fc[k * 3 + 2] = c[2] * fade;
        fs[k] = back ? 2 : 2 + Math.round(2 * Math.abs(v) / scaleMax); k++;
        if (!back && (!strongest[s] || Math.abs(v) > Math.abs(strongest[s][1]))) strongest[s] = [p, v];
      }
    }
    fg.setDrawRange(0, k); fg.attributes.position.needsUpdate = fg.attributes.color.needsUpdate = fg.attributes.size.needsUpdate = true;
    let m = 0;
    for (let l = 0; l + 1 < L; l++) if (strongest[l] && strongest[l + 1]) { lp.set(strongest[l][0], m * 6); lp.set(strongest[l + 1][0], m * 6 + 3); m++; }
    lg.setDrawRange(0, m * 2); lg.attributes.position.needsUpdate = true;
  }

  function resize() {
    const w = Math.max(1, Math.floor(canvas.clientWidth / PX)), h = Math.max(1, Math.floor(canvas.clientHeight / PX));
    renderer.setSize(w, h, false);
    const half = (span + 9) / 2, aspect = w / h;
    camera.left = -half; camera.right = half; camera.top = half / aspect; camera.bottom = -half / aspect; camera.updateProjectionMatrix();
  }

  // click: the nearest pushed neuron on screen
  const v3 = new THREE.Vector3();
  function pick(ev) {
    const r = canvas.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
    let best = -1, bd = 14;
    B.forEach(([s, n], i) => { v3.set(...at(s, n)).project(camera); const d = Math.hypot((v3.x + 1) / 2 * r.width - mx, (1 - v3.y) / 2 * r.height - my); if (d < bd) { bd = d; best = i; } });
    if (best < 0) { pickPt.visible = false; return null; }
    pickG.attributes.position.array.set(at(B[best][0], B[best][1])); pickG.attributes.position.needsUpdate = true; pickPt.visible = true;
    return B[best];
  }

  // hover: a lit neuron near the pointer (pushed, or firing at this token), else the neuron under it on the nearest sheet
  const o3 = new THREE.Vector3(), d3 = new THREE.Vector3();
  function hover(ev) {
    const r = canvas.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
    let best = null, bd = 9;
    const near = (s, n) => { v3.set(...at(s, n)).project(camera); const d = Math.hypot((v3.x + 1) / 2 * r.width - mx, (1 - v3.y) / 2 * r.height - my); if (d < bd) { bd = d; best = [s, n]; } };
    for (const [s, n] of B) near(s, n);
    for (const [s, n] of (data.frames[Math.max(0, shown)] || [])) near(s, n);
    if (!best) {       // the sheet the pointer's ray meets first
      o3.set(mx / r.width * 2 - 1, 1 - my / r.height * 2, -1).unproject(camera); camera.getWorldDirection(d3);
      let bt = Infinity;
      for (let l = 0; l < L; l++) {
        if (Math.abs(d3.x) < 1e-6) break;
        const t = (l * GAP + MLP_DX - o3.x) / d3.x, y = o3.y + d3.y * t, z = o3.z + d3.z * t;
        const j = Math.round((y - SHEET_Y0) / SHEET * (side - 1)), i = Math.round((z / SHEET + 0.5) * (side - 1));
        if (t < bt && i >= 0 && j >= 0 && i < side && j < side && j * side + i < N) { bt = t; best = [l, j * side + i]; }
      }
    }
    if (best) { pickG.attributes.position.array.set(at(best[0], best[1])); pickG.attributes.position.needsUpdate = true; }
    pickPt.visible = !!best;
    return best;
  }

  let raf = 0, t0 = performance.now(), shown = -1, alive = true;
  function frame(now) {
    if (!alive) return;
    if (data.frames.length) {
      const t = Math.floor((now - t0) / 1000 * TOKENS_PER_S) % (data.frames.length + 8);      // a pause at the end of each replay
      const cur = Math.min(t, data.frames.length - 1);
      if (cur !== shown) { shown = cur; showToken(cur); view.onToken(cur); }
    }
    renderer.render(scene, camera);
    raf = requestAnimationFrame(frame);
  }
  resize(); showToken(0); raf = requestAnimationFrame(frame);
  return { resize, pick, hover, replay() { t0 = performance.now(); shown = -1; }, dispose() { alive = false; cancelAnimationFrame(raf); controls.dispose(); renderer.dispose(); scene.traverse(o => { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); }); } };
}

export async function openBrain(name) {
  const box = $("brain"), canvas = $("brain-canvas");
  box.classList.remove("hidden");
  $("brain-title").textContent = "NEURONS · " + name.toUpperCase();
  $("brain-info").textContent = "loading…"; $("brain-token").textContent = "";
  const r = await fetch("/api/neurons/" + encodeURIComponent(name));
  if (!r.ok) { $("brain-info").textContent = "this villager has no model behind it"; return; }
  const data = await r.json();
  if (view) view.dispose();
  // a fresh canvas each time: a WebGL context cannot be handed over
  const fresh = canvas.cloneNode(false); canvas.replaceWith(fresh);
  $("brain-legend").innerHTML = `${esc(data.species)} · ${data.sites} layers × ${data.inter} neurons · ${data.bias.length} pushed`
    + `<i style="background:#ffb547"></i>pushed up<i style="background:#ff47d6"></i>pushed down<i style="background:#9eefff"></i>fires above its usual<i style="background:#b06cff"></i>below`;
  const info = `Drag to turn, scroll to zoom, hover over a neuron to see what it is. ${data.frames.length ? "The last turn is replaying token by token." : "No turn recorded yet: it shows once the villager has acted."}`;
  $("brain-info").textContent = info;
  view = build(fresh, data);
  view.onToken = t => { $("brain-token").innerHTML = data.tokens.map((x, i) => i === t ? `<b>${esc(x)}</b>` : i < t ? esc(x) : `<span style="opacity:.35">${esc(x)}</span>`).join(""); };
  fresh.onclick = ev => { const b = view.pick(ev); $("brain-info").textContent = b ? `layer ${b[0]} · neuron ${b[1]} · dose ${b[2] >= 0 ? "+" : ""}${b[2]} (in units of the layer's median residual norm)` : info; };
  // hover: what the neuron under the pointer is
  let tip = $("brain-tip");
  if (!tip) { tip = document.createElement("div"); tip.id = "brain-tip"; box.appendChild(tip); }
  tip.style.display = "none";
  const known = new Map();
  let want = null, timer = 0;
  const cause = c => c.kind === "founder" ? `seeded as a founder (${c.origin})` : c.kind === "influence" ? `took after ${c.with} (day ${c.day})` : c.kind === "reinforcement" ? `an experience with ${c.with} that went ${c.valence >= 0 ? "well" : "badly"} (day ${c.day})` : c.kind === "nature" ? "inherited from its parents" : c.kind === "nurture" ? "learned from a parent before birth" : c.kind;
  const paint = (s, n, d) => {
    const dose = data.bias.find(b => b[0] === s && b[1] === n);
    let html = `<b>layer ${s} · neuron ${n}</b>` + (dose ? ` · pushed ${dose[2] >= 0 ? "up" : "down"} (${dose[2] >= 0 ? "+" : ""}${dose[2]})` : " · not pushed");
    if (!d) html += `<br><span class="dim">reading…</span>`;
    else {
      if (d.causes.length) html += `<br><span class="dim">why:</span> ${d.causes.map(c => esc(cause(c)) + ` ${c.by >= 0 ? "+" : ""}${c.by}`).join("; ")}`;
      html += `<br><span class="dim">writes toward:</span> ${d.raises.map(t => `<i>${esc(t.trim() || "␣")}</i>`).join(" ")}`;
      html += `<br><span class="dim">and away from:</span> ${d.lowers.map(t => `<i>${esc(t.trim() || "␣")}</i>`).join(" ")}`;
      if (d.fired.length) html += `<br><span class="dim">fired unusually at:</span> ${d.fired.map(([t, v]) => `<i>${esc(t.trim() || "␣")}</i> ${v >= 0 ? "+" : ""}${v}`).join(" ")}`;
    }
    tip.innerHTML = html;
  };
  fresh.onmousemove = ev => {
    if (ev.buttons) { tip.style.display = "none"; return; }
    const h = view.hover(ev);
    if (!h) { tip.style.display = "none"; want = null; return; }
    const [s, n] = h, k = s + ":" + n;
    tip.style.display = "block"; tip.style.left = Math.min(innerWidth - 380, ev.clientX + 16) + "px"; tip.style.top = Math.min(innerHeight - 150, ev.clientY + 16) + "px";
    paint(s, n, known.get(k));
    if (known.has(k) || want === k) return;
    want = k; clearTimeout(timer);
    timer = setTimeout(async () => {       // only when the pointer rests: the read-out waits for the model to be free
      const res = await fetch(`/api/neuron/${encodeURIComponent(name)}/${s}/${n}`);
      if (res.ok) { known.set(k, await res.json()); if (want === k) paint(s, n, known.get(k)); }
    }, 220);
  };
  fresh.onmouseleave = () => { tip.style.display = "none"; want = null; };
  $("brain-replay").onclick = () => view.replay();
  $("brain-close").onclick = () => { box.classList.add("hidden"); if (view) { view.dispose(); view = null; } };
  addEventListener("resize", () => view && view.resize());
}
