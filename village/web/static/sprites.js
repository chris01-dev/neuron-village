// sprites.js: every villager sprite is drawn here, in code, from the numbers the server derives (looks.py):
// body shape from the species, palette and features from the chromosome. 16 x 20 pixels, four directions, a two-frame
// walk. Original little creatures: a round body, ears by species, a face.

export const SW = 16, SH = 20;

function hsl(h, s, l) {
  h = ((h % 360) + 360) % 360; s /= 100; l /= 100;
  const k = n => (n + h / 30) % 12, a = s * Math.min(l, 1 - l);
  const f = n => Math.round(255 * (l - a * Math.max(-1, Math.min(k(n) - 3, Math.min(9 - k(n), 1)))));
  return `rgb(${f(0)},${f(8)},${f(4)})`;
}

const BUILD = {            // rx, ry, centre y, superellipse power
  round: [5.6, 5.4, 12.2, 2.2], tall: [4.6, 6.6, 11.2, 2.4], small: [4.6, 4.5, 13.2, 2.2], slim: [4.1, 5.8, 11.9, 2.3], square: [5.3, 5.2, 12.3, 4.5],
};

export function palette(look) {
  const h = look.body_hue * 360, L = 46 + 22 * look.body_light, ah = look.accent_hue * 360;
  return { body: hsl(h, 56, L), shade: hsl(h, 56, L - 11), line: hsl(h, 45, L * 0.38), belly: hsl(h, 38, Math.min(93, L + 24)),
    accent: hsl(ah, 72, 60), accentDark: hsl(ah, 60, 38), eye: "#1d1826", white: "#ffffff", cheek: "#ff8fa8", foot: hsl(h, 40, L * 0.55) };
}

// one frame: dir in down | up | left | right, step 0 (standing) | 1 | 2 (the two walk frames)
function frame(look, dir, step) {
  const c = document.createElement("canvas"); c.width = SW; c.height = SH;
  const g = c.getContext("2d"), P = palette(look);
  const [rx0, ry0, cy, pw] = BUILD[look.build] || BUILD.round;
  const k = 0.92 + 0.14 * look.size, rx = rx0 * k, ry = ry0 * k, cx = 7.5;
  const inside = (x, y) => Math.pow(Math.abs((x - cx) / rx), pw) + Math.pow(Math.abs((y - cy) / ry), pw) <= 1;
  const px = (x, y, col) => { if (x >= 0 && x < SW && y >= 0 && y < SH) { g.fillStyle = col; g.fillRect(x, y, 1, 1); } };
  const side = dir === "left" || dir === "right", back = dir === "up";
  const top = Math.round(cy - ry), bottom = Math.round(cy + ry);

  // tail first (behind the body)
  if (look.tail !== "none" && (side || back)) {
    const tx = side ? Math.round(cx + rx) : 7, ty = Math.round(cy + 2);
    if (look.tail === "puff") { for (const [dx, dy] of [[0, 0], [1, 0], [0, 1], [1, 1], [2, 0]]) px(tx + dx - (back ? 0 : 0), ty + dy, P.accent); }
    if (look.tail === "long") { for (const [dx, dy] of [[0, 1], [1, 0], [2, -1], [3, -2], [3, -3]]) px(tx + dx, ty + dy, P.accentDark); }
    if (look.tail === "zigzag") { for (const [dx, dy] of [[0, 1], [1, 0], [1, -1], [2, -1], [3, -2], [3, -3]]) px(tx + dx, ty + dy, P.accent); }
  }
  // ears (behind the head's outline)
  const earL = Math.round(cx - rx * 0.6), earR = Math.round(cx + rx * 0.6);
  const ears = {
    antenna: () => { for (const x of [earL + 1, earR - 1]) { px(x, top, P.line); px(x, top - 1, P.line); px(x, top - 2, P.line); px(x, top - 3, P.accent); } },
    pointy: () => { for (const [x, s] of [[earL, 1], [earR, -1]]) { px(x, top + 1, P.body); px(x, top, P.body); px(x + s, top, P.body); px(x, top - 1, P.body); px(x, top - 2, P.line); px(x - s, top, P.line); px(x - s, top - 1, P.line); px(x + s, top - 1, P.line); } },
    cat: () => { for (const [x, s] of [[earL, 1], [earR, -1]]) { px(x, top, P.cheek); px(x + s, top, P.body); px(x, top - 1, P.line); px(x - s, top, P.line); px(x + s, top - 1, P.line); } },
    round: () => { for (const x of [earL - 1, earR]) { px(x, top, P.body); px(x + 1, top, P.body); px(x, top - 1, P.line); px(x + 1, top - 1, P.line); px(x - 1, top, P.line); px(x + 2, top, P.line); } },
    long: () => { for (const x of [earL, earR]) { for (let d = 0; d < 4; d++) { px(x, top - d, d === 3 ? P.line : P.body); px(x - 1, top - d, P.line); px(x + 1, top - d, P.line); } px(x, top - 1, P.cheek); } },
    floppy: () => { for (const [x, s] of [[Math.round(cx - rx), -1], [Math.round(cx + rx), 1]]) { for (let d = 0; d < 4; d++) px(x + s, Math.round(cy - 3) + d, d === 3 ? P.line : P.accentDark); px(x + 2 * s, Math.round(cy - 2), P.line); px(x + 2 * s, Math.round(cy - 1), P.line); } },
    horn: () => { px(7, top, P.accent); px(8, top, P.accent); px(7, top - 1, P.accent); px(8, top - 1, P.accentDark); px(8, top - 2, P.accentDark); },
    none: () => {},
  };
  (ears[look.ears] || ears.none)();

  // body with outline and a little shade
  for (let y = 0; y < SH; y++) for (let x = 0; x < SW; x++) {
    if (!inside(x, y)) continue;
    const edge = !inside(x - 1, y) || !inside(x + 1, y) || !inside(x, y - 1) || !inside(x, y + 1);
    px(x, y, edge ? P.line : (y - cy > ry * 0.45 || x - cx > rx * 0.55) ? P.shade : P.body);
  }
  // belly
  if (!back && look.belly > 0.3) {
    const bx = side ? cx - rx * 0.35 : cx, bw = rx * (side ? 0.4 : 0.56), bh = ry * 0.46, by = cy + ry * 0.3;
    for (let y = 0; y < SH; y++) for (let x = 0; x < SW; x++)
      if (inside(x, y) && inside(x - 1, y) && inside(x + 1, y) && inside(x, y + 1) && Math.pow((x - bx) / bw, 2) + Math.pow((y - by) / bh, 2) <= 1) px(x, y, P.belly);
  }
  // marks
  if (look.mark > 0.66) { for (let x = 0; x < SW; x++) for (const y of [top + 1, top + 3]) if (inside(x, y) && inside(x - 1, y) && inside(x + 1, y) && inside(x, y - 1)) px(x, y, P.accent); }
  else if (look.mark > 0.33 && !back) { px(7, top + 2, P.accent); px(8, top + 2, P.accent); }
  if (back && look.mark > 0.33) { px(7, Math.round(cy), P.accent); px(8, Math.round(cy), P.accent); px(7, Math.round(cy) + 1, P.accent); }
  // face
  if (!back) {
    const ey = Math.round(cy - ry * 0.18), ex = side ? [Math.round(cx - rx * 0.5)] : [Math.round(cx - rx * 0.42), Math.round(cx + rx * 0.42)];
    for (const x of ex) {
      if (look.eyes < 0.33) px(x, ey, P.eye);
      else if (look.eyes < 0.66) { px(x, ey, P.eye); px(x, ey - 1, P.eye); }
      else { px(x, ey, P.eye); px(x, ey - 1, P.eye); px(x - 1, ey, P.eye); px(x - 1, ey - 1, P.white); }
    }
    if (look.cheeks > 0.55) { if (side) px(ex[0] - 1, ey + 2, P.cheek); else { px(ex[0] - 1, ey + 2, P.cheek); px(ex[1] + 1, ey + 2, P.cheek); } }
    if (!side) { px(7, ey + 2, P.line); px(8, ey + 2, P.line); } else px(ex[0] - 1, ey + 1, P.line);
  }
  // feet: both down when standing, one lifted in each walk frame
  const fy = Math.min(SH - 1, bottom + 1), fl = Math.round(cx - rx * 0.5), fr = Math.round(cx + rx * 0.5) - 1;
  for (const [x, lifted] of [[fl, step === 1], [fr, step === 2]]) { const y = lifted ? fy - 1 : fy; px(x, y, P.foot); px(x + 1, y, P.foot); }

  if (dir === "right") {      // drawn facing left: mirror
    const m = document.createElement("canvas"); m.width = SW; m.height = SH;
    const mg = m.getContext("2d"); mg.translate(SW, 0); mg.scale(-1, 1); mg.drawImage(c, 0, 0);
    return m;
  }
  return c;
}

const cache = new Map();
export function sprite(look) {
  const key = JSON.stringify(look);
  if (!cache.has(key)) {
    const s = {};
    for (const dir of ["down", "up", "left", "right"]) s[dir] = [0, 1, 2].map(step => frame(look, dir, step));
    cache.set(key, s);
    if (cache.size > 200) cache.delete(cache.keys().next().value);
  }
  return cache.get(key);
}

// emotes: 7 x 7 bitmaps
const EMOTES = {
  heart: ["#ff5d7a", [".XX.XX.", "XXXXXXX", "XXXXXXX", "XXXXXXX", ".XXXXX.", "..XXX..", "...X..."]],
  zzz: ["#cfd8ff", ["XXXX...", "..X....", ".X..XXX", "XXXX.X.", "....XXX", ".......", "......."]],
  exclaim: ["#ffcc57", ["..XXX..", "..XXX..", "..XXX..", "..XXX..", "...X...", ".......", "..XXX.."]],
  note: ["#8fe3ff", ["...XXXX", "...X..X", "...X..X", "...X..X", ".XXX.XX", "XXXX.XX", ".XX...."]],
  gift: ["#ffb547", ["..X.X..", ".XXXXX.", "XXXXXXX", ".X.X.X.", ".X.X.X.", ".XXXXX.", "......."]],
  food: ["#7bd66a", ["...XX..", "..X....", ".XXXXX.", "XXXXXXX", "XXXXXXX", ".XXXXX.", "..XXX.."]],
  drop: ["#6ab7ff", ["...X...", "..XXX..", "..XXX..", ".XXXXX.", ".XXXXX.", ".XXXXX.", "..XXX.."]],
  coin: ["#ffcc57", ["..XXX..", ".XXXXX.", "XXX.XXX", "XX.X.XX", "XXX.XXX", ".XXXXX.", "..XXX.."]],
  anger: ["#ff5d5d", ["X.X.X.X", ".X...X.", "X.XXX.X", "..XXX..", "X.XXX.X", ".X...X.", "X.X.X.X"]],
  spark: ["#fff3a0", ["...X...", "...X...", ".X.X.X.", "..XXX..", "XXXXXXX", "..XXX..", ".X.X.X."]],
};
const ecache = {};
export function emote(kind) {
  if (!EMOTES[kind]) return null;
  if (!ecache[kind]) {
    const [col, rows] = EMOTES[kind], c = document.createElement("canvas"); c.width = 9; c.height = 9;
    const g = c.getContext("2d");
    g.fillStyle = "#1d1826";
    rows.forEach((r, y) => [...r].forEach((ch, x) => { if (ch === "X") g.fillRect(x, y, 3, 3); }));
    g.fillStyle = col;
    rows.forEach((r, y) => [...r].forEach((ch, x) => { if (ch === "X") g.fillRect(x + 1, y + 1, 1, 1); }));
    ecache[kind] = c;
  }
  return ecache[kind];
}
