// items.js: everything a villager can carry or put in its home, drawn in code.
//   icon(name)       a 12 x 12 picture of an item, for the inventory in the panel
//   furniture(name)  a 16 x 24 piece of furniture, as it stands in a home
//   stall()          the market stall, 48 x 40
const W = "#f3ead7", K = "#2a2233", WOOD = "#8a5a2b", WOODD = "#5e3d22", WOODL = "#b5803f", GOLD = "#ffcc57", RED = "#e2493f", GREEN = "#5aa84f",
  LEAF = "#3c9450", BLUE = "#6ab7ff", DEEP = "#3a78c2", PINK = "#ff8fc7", GREY = "#9d97a8", METAL = "#8b87a0", ORANGE = "#ff8a3d", SHADOW = "rgba(0,0,0,0.22)";
const cache = {};
function canvas(key, w, h, paint) {
  if (!cache[key]) { const c = document.createElement("canvas"); c.width = w; c.height = h; const g = c.getContext("2d"); paint((x, y, a, b, col) => { g.fillStyle = col; g.fillRect(x, y, a, b); }); cache[key] = c; }
  return cache[key];
}
const disc = (px, cx, cy, r, col) => { for (let y = -r; y <= r; y++) { const h = Math.round(Math.sqrt(r * r - y * y)); px(cx - h, cy + y, h * 2 + 1, 1, col); } };

const ICON = {
  coins: px => { disc(px, 4, 7, 3, "#c79a2e"); disc(px, 4, 6, 3, GOLD); disc(px, 8, 5, 3, "#c79a2e"); disc(px, 8, 4, 3, GOLD); px(7, 3, 1, 3, "#fff3a0"); },
  vegetable: px => { px(5, 1, 1, 3, LEAF); px(7, 1, 1, 3, LEAF); px(6, 2, 1, 2, GREEN); px(4, 4, 5, 2, ORANGE); px(5, 6, 3, 3, ORANGE); px(6, 9, 1, 2, "#d96a1e"); },
  fish: px => { px(2, 5, 6, 3, BLUE); px(3, 4, 4, 1, BLUE); px(3, 8, 4, 1, DEEP); px(8, 4, 2, 5, DEEP); px(9, 3, 1, 1, DEEP); px(9, 9, 1, 1, DEEP); px(3, 5, 1, 1, K); },
  apple: px => { disc(px, 6, 7, 3, RED); px(4, 5, 1, 2, "#ff8a80"); px(6, 2, 1, 2, WOODD); px(7, 2, 2, 1, LEAF); },
  berry: px => { disc(px, 4, 7, 2, "#8e5fb0"); disc(px, 8, 7, 2, "#8e5fb0"); disc(px, 6, 4, 2, "#a678c8"); px(6, 1, 1, 2, LEAF); },
  mushroom: px => { px(2, 4, 8, 3, RED); px(3, 3, 6, 1, RED); px(4, 4, 1, 1, W); px(7, 5, 1, 1, W); px(5, 7, 2, 4, W); },
  wood: px => { px(1, 4, 10, 4, WOOD); px(1, 4, 10, 1, WOODL); px(1, 4, 2, 4, "#d9b780"); px(4, 6, 4, 1, WOODD); },
  flower: px => { px(6, 6, 1, 5, LEAF); px(4, 8, 2, 1, LEAF); disc(px, 6, 4, 2, PINK); px(6, 4, 1, 1, GOLD); },
  meal: px => { px(1, 8, 10, 2, GREY); px(2, 6, 8, 2, W); px(3, 4, 6, 2, ORANGE); px(4, 3, 3, 1, GREEN); },
  stew: px => { px(1, 4, 10, 1, WOODD); px(2, 5, 8, 4, WOOD); px(3, 9, 6, 1, WOODD); px(3, 4, 6, 1, "#c0503a"); px(4, 1, 1, 2, W); px(7, 2, 1, 2, W); },
  pie: px => { px(1, 6, 10, 3, "#d9a05a"); px(2, 5, 8, 1, "#e9bd7c"); px(3, 9, 6, 1, WOOD); px(4, 6, 1, 1, RED); px(7, 6, 1, 1, RED); px(5, 2, 1, 2, W); },
  toy: px => { px(4, 2, 4, 3, WOODL); px(3, 5, 6, 4, WOOD); px(3, 9, 2, 2, WOODD); px(7, 9, 2, 2, WOODD); px(5, 3, 1, 1, K); px(7, 3, 1, 1, K); },
  note: px => { px(3, 1, 7, 10, W); px(3, 1, 7, 1, "#d9d0bd"); px(4, 3, 5, 1, GREY); px(4, 5, 5, 1, GREY); px(4, 7, 3, 1, GREY); },
  "fishing rod": px => { for (let k = 0; k < 9; k++) px(1 + k, 10 - k, 2, 1, WOOD); px(10, 2, 1, 6, GREY); px(9, 8, 2, 2, RED); },
  basket: px => { px(2, 6, 8, 5, WOODL); px(2, 6, 8, 1, WOOD); px(3, 8, 6, 1, WOOD); px(3, 10, 6, 1, WOODD); px(3, 2, 1, 4, WOOD); px(8, 2, 1, 4, WOOD); px(4, 1, 4, 1, WOOD); },
  paints: px => { disc(px, 6, 6, 4, WOODL); px(8, 7, 2, 2, "#1b1726"); px(3, 4, 2, 2, RED); px(6, 3, 2, 2, GOLD); px(4, 7, 2, 2, BLUE); px(7, 5, 1, 1, GREEN); },
  flute: px => { for (let k = 0; k < 9; k++) px(1 + k, 9 - k, 2, 2, k % 3 === 1 ? K : WOODL); },
  kite: px => { for (let y = 0; y < 4; y++) { px(6 - y, 1 + y, 1 + y * 2, 1, RED); px(6 - (3 - y), 5 + y, 1 + (3 - y) * 2, 1, GOLD); } px(6, 9, 1, 1, W); px(7, 10, 1, 1, W); px(8, 11, 1, 1, W); },
  book: px => { px(2, 2, 8, 9, DEEP); px(2, 2, 1, 9, "#28507f"); px(3, 9, 7, 1, W); px(4, 4, 4, 1, GOLD); },
  soap: px => { px(2, 6, 8, 4, PINK); px(2, 6, 8, 1, "#ffc2e0"); disc(px, 4, 3, 1, W); disc(px, 8, 2, 1, W); },
  tea: px => { px(2, 5, 6, 5, W); px(8, 6, 2, 3, W); px(9, 7, 1, 1, "#1b1726"); px(3, 5, 4, 1, "#a8703a"); px(4, 1, 1, 3, GREY); px(6, 2, 1, 2, GREY); },
  seeds: px => { px(3, 3, 6, 8, "#d9c8a0"); px(3, 3, 6, 2, GREEN); px(5, 6, 2, 3, LEAF); px(4, 1, 4, 2, "#c7b58c"); },
  "honey cake": px => { px(2, 6, 8, 4, "#c9892f"); px(2, 5, 8, 1, GOLD); px(3, 4, 6, 1, "#fff3a0"); px(6, 1, 1, 3, W); px(6, 1, 1, 1, ORANGE); },
  ribbon: px => { px(2, 3, 3, 4, PINK); px(7, 3, 3, 4, PINK); px(5, 4, 2, 2, "#ff5d9e"); px(4, 7, 1, 4, PINK); px(7, 7, 1, 4, PINK); },
  bouquet: px => { disc(px, 4, 3, 2, PINK); disc(px, 8, 3, 2, GOLD); disc(px, 6, 5, 2, "#ff5d7a"); px(5, 7, 2, 4, LEAF); px(4, 9, 4, 1, W); },
  "music box": px => { px(2, 6, 8, 5, WOOD); px(2, 6, 8, 1, WOODL); px(2, 3, 8, 3, WOODD); px(5, 8, 2, 1, GOLD); px(10, 7, 1, 2, GREY); px(4, 1, 1, 2, BLUE); px(7, 2, 1, 1, BLUE); },
  rug: px => { px(1, 3, 10, 6, RED); px(2, 4, 8, 4, GOLD); px(4, 5, 4, 2, RED); px(0, 3, 1, 6, W); px(11, 3, 1, 6, W); },
  plant: px => { px(4, 8, 4, 3, "#b5653a"); px(3, 7, 6, 1, "#c97a4a"); px(5, 2, 2, 5, LEAF); px(3, 3, 2, 3, GREEN); px(7, 4, 2, 3, GREEN); },
  lamp: px => { px(3, 1, 6, 4, GOLD); px(4, 0, 4, 1, "#fff3a0"); px(5, 5, 2, 5, METAL); px(3, 10, 6, 1, METAL); },
  picture: px => { px(1, 2, 10, 8, GOLD); px(2, 3, 8, 6, BLUE); px(2, 7, 8, 2, GREEN); px(7, 4, 2, 2, "#fff3a0"); },
  table: px => { px(1, 4, 10, 2, WOODL); px(1, 6, 10, 1, WOODD); px(2, 7, 1, 4, WOOD); px(9, 7, 1, 4, WOOD); },
  armchair: px => { px(2, 2, 8, 5, DEEP); px(1, 5, 2, 5, "#28507f"); px(9, 5, 2, 5, "#28507f"); px(3, 7, 6, 3, BLUE); px(2, 10, 2, 1, WOODD); px(8, 10, 2, 1, WOODD); },
  shelf: px => { px(1, 1, 10, 10, WOODD); px(2, 2, 8, 3, "#3a2a18"); px(2, 6, 8, 4, "#3a2a18"); px(3, 2, 1, 3, RED); px(5, 3, 1, 2, GOLD); px(7, 2, 2, 3, GREEN); px(3, 7, 3, 3, BLUE); px(8, 8, 1, 2, PINK); },
  "fish tank": px => { px(1, 3, 10, 7, "#2f6fb0"); px(1, 3, 10, 1, W); px(1, 10, 10, 1, WOODD); px(3, 6, 3, 2, ORANGE); px(6, 6, 1, 2, ORANGE); px(8, 5, 1, 1, W); px(2, 8, 1, 2, LEAF); px(9, 7, 1, 3, LEAF); },
};
export function icon(name) {
  const paint = ICON[name] || (px => { px(3, 3, 6, 6, GREY); px(3, 3, 6, 1, W); });
  return canvas("i:" + name, 12, 12, paint);
}
export const iconURL = name => icon(name).toDataURL();

const FURN = {
  rug: px => { px(0, 9, 16, 13, "#b5493a"); px(1, 10, 14, 11, GOLD); px(3, 12, 10, 7, "#b5493a"); px(6, 14, 4, 3, GOLD); for (let k = 0; k < 16; k += 2) { px(k, 8, 1, 1, W); px(k, 22, 1, 1, W); } },
  plant: px => { px(3, 21, 10, 2, SHADOW); px(5, 16, 6, 6, "#b5653a"); px(4, 15, 8, 2, "#c97a4a"); px(7, 4, 2, 11, LEAF); px(3, 6, 4, 5, GREEN); px(9, 8, 4, 5, GREEN); px(5, 2, 3, 4, "#6bb866"); px(10, 4, 2, 3, "#6bb866"); },
  lamp: px => { px(4, 21, 8, 2, SHADOW); px(7, 9, 2, 12, METAL); px(5, 20, 6, 2, METAL); px(3, 2, 10, 7, GOLD); px(4, 1, 8, 1, "#fff3a0"); px(4, 3, 3, 4, "#fff3a0"); },
  picture: px => { px(2, 4, 12, 10, GOLD); px(3, 5, 10, 8, BLUE); px(3, 10, 10, 3, GREEN); px(10, 6, 2, 2, "#fff3a0"); px(5, 8, 3, 2, W); },
  table: px => { px(1, 21, 14, 2, SHADOW); px(0, 10, 16, 4, WOODL); px(0, 10, 16, 1, "#d9b780"); px(0, 14, 16, 1, WOODD); px(1, 15, 2, 7, WOOD); px(13, 15, 2, 7, WOOD); px(6, 6, 4, 4, W); px(7, 4, 2, 2, PINK); },
  armchair: px => { px(1, 21, 14, 2, SHADOW); px(2, 5, 12, 10, DEEP); px(3, 6, 10, 3, BLUE); px(0, 11, 3, 10, "#28507f"); px(13, 11, 3, 10, "#28507f"); px(3, 14, 10, 6, BLUE); px(3, 14, 10, 1, "#a6d5ff"); px(1, 21, 2, 1, WOODD); px(13, 21, 2, 1, WOODD); },
  shelf: px => { px(0, 2, 16, 21, WOODD); px(1, 3, 14, 5, "#3a2a18"); px(1, 9, 14, 5, "#3a2a18"); px(1, 15, 14, 7, "#3a2a18"); px(2, 3, 2, 5, RED); px(5, 4, 2, 4, GOLD); px(8, 3, 3, 5, GREEN); px(12, 5, 2, 3, W); px(2, 10, 4, 4, BLUE); px(8, 11, 2, 3, PINK); px(11, 9, 3, 5, "#8e5fb0"); px(3, 17, 5, 5, "#b5653a"); px(10, 16, 3, 6, GREY); },
  "fish tank": px => { px(1, 21, 14, 2, SHADOW); px(1, 14, 14, 8, WOODD); px(1, 14, 14, 1, WOOD); px(0, 4, 16, 10, "#2f6fb0"); px(0, 4, 16, 1, W); px(0, 4, 1, 10, "#a6d5ff"); px(4, 8, 4, 2, ORANGE); px(8, 8, 1, 2, ORANGE); px(10, 6, 3, 2, GOLD); px(13, 6, 1, 2, GOLD); px(2, 10, 1, 4, LEAF); px(12, 9, 1, 5, LEAF); px(6, 5, 1, 1, W); },
};
export function furniture(name) { return canvas("f:" + name, 16, 24, FURN[name] || (px => px(3, 10, 10, 12, GREY))); }
// where each piece stands in a home: [tile dx, tile dy from the home's corner, pixel dy, behind everything?]
export const FURN_SPOT = { rug: [2, 2, -8, true], picture: [3, 0, 3, true], lamp: [3, 1, -8], table: [2, 1, -8], plant: [1, 3, -8], armchair: [3, 3, -8], shelf: [3, 2, -8], "fish tank": [1, 2, -8] };

export function stall() {
  return canvas("stall", 48, 40, px => {
    px(2, 37, 44, 2, SHADOW);
    px(1, 8, 2, 30, WOODD); px(45, 8, 2, 30, WOODD);
    for (let k = 0; k < 8; k++) px(k * 6, 0, 6, 9, k % 2 ? W : RED);                 // the awning
    for (let k = 0; k < 8; k++) px(k * 6, 9, 6, 2, k % 2 ? "#d9d0bd" : "#b5362d");
    px(0, 22, 48, 4, WOODL); px(0, 22, 48, 1, "#d9b780"); px(0, 26, 48, 11, WOOD); px(0, 26, 48, 1, WOODD);
    for (let k = 1; k < 6; k++) px(k * 8, 27, 1, 10, WOODD);
    px(4, 17, 6, 5, ORANGE); px(5, 15, 1, 2, LEAF); px(8, 15, 1, 2, LEAF);           // what is for sale
    px(13, 16, 5, 6, DEEP); px(14, 17, 3, 1, GOLD);
    px(21, 14, 1, 8, WOOD); px(22, 14, 4, 1, GREY);
    px(28, 17, 6, 5, "#c9892f"); px(28, 16, 6, 1, GOLD);
    px(37, 15, 3, 7, LEAF); px(36, 13, 5, 3, PINK); px(38, 14, 1, 1, GOLD);
    px(42, 19, 4, 3, GOLD); px(43, 18, 2, 1, "#fff3a0");
  });
}

// ---------- a work of art, seen close ----------
// A painting is drawn from what it is about: the words choose the sky, the ground and what stands in it; the rest
// (where things stand, the colours of the strokes) comes from the work's number, so each is its own and stays the same.
const has = (t, ...words) => words.some(w => t.includes(w));
function seeded(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }
export function artPicture(a) {
  const W2 = 64, H2 = 48, text = ((a.title || "") + " " + (a.about || "")).toLowerCase();
  return canvas("pic:" + a.id + ":" + (a.quality || ""), W2, H2, px => {
    const r = seeded(a.id * 9973 + text.length * 31), pick = list => list[Math.floor(r() * list.length)];
    const night = has(text, "night", "star", "moon", "dark", "dream", "sleep"), dusk = has(text, "dusk", "sunset", "evening", "fire", "gone", "decay", "memory", "memories", "echo"),
      dawn = has(text, "dawn", "morning", "sunrise", "light", "hope", "new");
    const sky = night ? ["#141a4a", "#1f2a6b", "#2b3a86"] : dusk ? ["#3b2a6b", "#b0506a", "#ff9a5a"] : dawn ? ["#ffd9a0", "#ffc2a8", "#a9d4ff"] : ["#6ab7ff", "#8fcaff", "#cfe9ff"];
    const horizon = 26 + Math.floor(r() * 6);
    for (let y = 0; y < horizon; y++) px(0, y, W2, 1, sky[Math.min(2, Math.floor(y / horizon * 3))]);
    if (night) { for (let k = 0; k < 26; k++) px(Math.floor(r() * W2), Math.floor(r() * (horizon - 3)), 1, 1, "#ffffff"); disc(px, 50, 8, 4, "#f3ead7"); disc(px, 52, 7, 3, sky[0]); }
    else { disc(px, 10 + Math.floor(r() * 44), dusk || dawn ? horizon - 3 : 8, 5, dusk ? "#ffcc57" : "#fff3a0"); for (let k = 0; k < 3; k++) { const cx = Math.floor(r() * W2), cy = 4 + Math.floor(r() * 10); px(cx, cy, 10, 2, "#ffffff"); px(cx + 2, cy - 1, 6, 1, "#ffffff"); } }
    if (has(text, "hill", "mountain", "beyond", "far")) for (let x = 0; x < W2; x++) { const h = Math.round(6 + 5 * Math.sin(x / 9 + a.id)); px(x, horizon - h, 1, h, night ? "#26306b" : "#7fa6c9"); }
    const water = has(text, "pond", "water", "fish", "well", "river", "rain", "wash"), garden = has(text, "garden", "carrot", "vegetable", "harvest", "soil", "grow"),
      meadow = has(text, "meadow", "flower", "bloom", "spring");
    const ground = night ? ["#1d4a3a", "#173d30"] : garden ? ["#7a5334", "#5e3d22"] : ["#4c9a50", "#3d8443"];
    for (let y = horizon; y < H2; y++) px(0, y, W2, 1, ground[(y - horizon) % 4 < 2 ? 0 : 1]);
    for (let k = 0; k < 40; k++) px(Math.floor(r() * W2), horizon + Math.floor(r() * (H2 - horizon)), 2, 1, ground[1]);
    if (water) { const wy = horizon + 5, wh = 10; for (let y = 0; y < wh; y++) { const half = Math.round(22 * Math.sqrt(1 - ((y - wh / 2) / (wh / 2)) ** 2)); px(32 - half, wy + y, half * 2, 1, night ? "#2b3a86" : "#3a78c2"); }
      for (let k = 0; k < 6; k++) px(14 + Math.floor(r() * 34), wy + 2 + Math.floor(r() * 6), 3, 1, "#a6d5ff");
      if (has(text, "fish")) for (let k = 0; k < 3; k++) { const fx = 18 + k * 10, fy = wy + 3 + (k % 2) * 3; px(fx, fy, 4, 2, ORANGE); px(fx + 4, fy - 1, 1, 4, ORANGE); } }
    if (garden) for (let k = 0; k < 9; k++) { const gx = 4 + k * 7, gy = horizon + 6 + (k % 2) * 6; px(gx, gy - 3, 1, 3, LEAF); px(gx + 2, gy - 4, 1, 4, LEAF); px(gx, gy, 3, 2, ORANGE); }
    if (meadow) for (let k = 0; k < 22; k++) { const fx = Math.floor(r() * W2), fy = horizon + 2 + Math.floor(r() * (H2 - horizon - 4)); px(fx, fy + 1, 1, 2, LEAF); px(fx, fy, 1, 1, pick([PINK, GOLD, W, "#a9d4ff"])); }
    const tree = (x, y, s) => { px(x - 1, y - 5 * s, 2 * s, 5 * s, WOODD); disc(px, x, y - 7 * s, 4 * s, night ? "#1f5a3f" : LEAF); disc(px, x - s, y - 8 * s, 2 * s, night ? "#2a7350" : GREEN); if (has(text, "apple", "orchard")) { px(x - 2, y - 7 * s, 2, 2, RED); px(x + 2, y - 9 * s, 2, 2, RED); } };
    if (has(text, "tree", "forest", "orchard", "apple", "wood", "oak", "leaf", "leaves")) for (let k = 0; k < (has(text, "forest") ? 5 : 2); k++) tree(6 + Math.floor(r() * 52), horizon + 3 + Math.floor(r() * 5), 1 + (k % 2));
    if (has(text, "home", "house", "village", "roof", "door", "window", "hearth")) for (let k = 0; k < (has(text, "village") ? 3 : 1); k++) { const hx = 6 + k * 19 + Math.floor(r() * 5), hy = horizon + 1;
      px(hx, hy - 8, 12, 9, "#b5803f"); px(hx - 1, hy - 11, 14, 3, pick(["#c0503a", "#4f7fc2", "#8e5fb0"])); px(hx + 1, hy - 12, 10, 1, "#7d2f24"); px(hx + 5, hy - 4, 3, 5, WOODD); px(hx + 1, hy - 6, 3, 3, night || dusk ? GOLD : "#a9d4ff"); }
    if (has(text, "fire", "campfire", "flame", "warm")) { const fx = 30 + Math.floor(r() * 10), fy = H2 - 8; px(fx - 3, fy + 3, 9, 2, WOODD); px(fx, fy - 3, 3, 6, ORANGE); px(fx + 1, fy - 1, 1, 4, GOLD); px(fx - 1, fy, 1, 3, ORANGE); px(fx + 3, fy, 1, 3, ORANGE); }
    const figure = (x, y, col) => { px(x - 2, y - 9, 5, 5, col); px(x - 3, y - 4, 7, 5, col); px(x - 1, y - 7, 1, 1, K); px(x + 1, y - 7, 1, 1, K); px(x - 2, y + 1, 2, 2, K); px(x + 1, y + 1, 2, 2, K); px(x - 2, y - 11, 1, 2, col); px(x + 2, y - 11, 1, 2, col); };
    const people = has(text, "together", "friends", "villagers", "shared", "us ", "we ", "our ", "bond", "love", "dance") ? 3 : has(text, "alone", "lonely", "quiet", "i ", "self", "friend", "gruff", "mim", "suni", "tink", "pip", "lull", "someone") ? 1 : 0;
    for (let k = 0; k < people; k++) figure(20 + k * 12 + Math.floor(r() * 4), H2 - 6 - (k % 2) * 3, pick(["#f6c453", "#6ab7ff", "#ff8fc7", "#7bd66a", "#b06cff", "#e8e4f0"]));
    if (has(text, "bird", "sky", "free", "kite", "wind")) for (let k = 0; k < 4; k++) { const bx = 8 + Math.floor(r() * 48), by = 5 + Math.floor(r() * 12); px(bx, by, 2, 1, K); px(bx + 3, by, 2, 1, K); px(bx + 2, by + 1, 1, 1, K); }
    const strokes = a.quality === "masterwork" ? 0 : a.quality === "splendid" ? 4 : a.quality === "fine" ? 10 : a.quality === "plain" ? 22 : 40;   // a rougher hand leaves more stray strokes
    for (let k = 0; k < strokes; k++) px(Math.floor(r() * W2), Math.floor(r() * H2), 2 + Math.floor(r() * 4), 1, pick(["rgba(255,255,255,0.25)", "rgba(0,0,0,0.2)", "rgba(255,200,120,0.25)"]));
  });
}
// the other forms, seen close: a figure on a plinth, a carved post, or a sheet with the first of its words
export function artObject(a) {
  return canvas("obj:" + a.id + ":" + (a.quality || ""), 64, 48, px => {
    const r = seeded(a.id * 4409 + 7), fine = ["splendid", "masterwork"].includes(a.quality);
    px(0, 0, 64, 48, "#1e1929");
    if (a.form === "sculpture") { const c = fine ? "#e8e4f0" : "#a9a3ba", d = "#77718a"; px(18, 40, 28, 6, "#5d5868"); px(18, 40, 28, 1, d); px(26, 14, 12, 26, c); px(22, 18, 20, 10, c); disc(px, 32, 9, 6, c); px(26, 14, 2, 26, "#ffffff"); px(36, 20, 2, 18, d);
      px(18 + Math.floor(r() * 3), 16, 5, 4, c); px(41, 14 + Math.floor(r() * 6), 5, 4, c); px(29, 8, 2, 2, d); px(34, 8, 2, 2, d); }
    else if (a.form === "carving") { px(24, 4, 16, 42, WOOD); px(24, 4, 3, 42, WOODL); px(37, 4, 3, 42, WOODD); px(21, 2, 22, 4, WOODD); for (let k = 0; k < 5; k++) { const y = 8 + k * 8; px(27, y, 10, 1, WOODD); px(28 + Math.floor(r() * 5), y + 2, 3, 3, [RED, GOLD, BLUE, GREEN, PINK][k]); px(27, y + 6, 10, 1, WOODL); } if (fine) disc(px, 32, 2, 2, GOLD); }
    else { px(10, 3, 44, 42, "#f3ead7"); px(8, 2, 48, 3, fine ? GOLD : "#d9c8a0"); px(8, 43, 48, 3, fine ? GOLD : "#d9c8a0"); const n = Math.min(11, 4 + Math.floor(((a.words || a.about || "").length) / 28));
      for (let k = 0; k < n; k++) px(14, 8 + k * 3, 14 + Math.floor(r() * 22), 1, "#6a6480"); if (a.form === "song") for (let k = 0; k < 5; k++) { const nx = 16 + k * 8, ny = 34 + Math.floor(r() * 5); px(nx, ny, 3, 2, K); px(nx + 2, ny - 6, 1, 6, K); } }
  });
}

// ---------- a picture as its maker composed it ----------
// a.scene = {background: [above, below], things: [{size, colour, thing, row, col}]}: every thing, colour, size and place
// is the villager's model's own choice; this only paints them.
const HUE = { red: "#e2493f", orange: "#ff8a3d", yellow: "#ffd95e", green: "#5aa84f", blue: "#4f8fd6", purple: "#8e5fb0", pink: "#ff8fc7", brown: "#8a5a2b", grey: "#9d97a8", white: "#f3ead7", black: "#1b1726" };
const SHADE = { red: "#a52f28", orange: "#c9601c", yellow: "#c9a52e", green: "#2f6b3a", blue: "#2c5a96", purple: "#5e3a7a", pink: "#c95a92", brown: "#5e3d22", grey: "#6a6480", white: "#c9c0ad", black: "#000000" };
export function paintScene(a) {
  const W3 = 96, H3 = 72, sc = a.scene;
  return canvas("scene:" + a.id, W3, H3, px => {
    const r = seeded(a.id * 7 + 3), [above, below] = sc.background, horizon = 44;
    px(0, 0, W3, horizon, HUE[above] || HUE.blue); px(0, horizon, W3, H3 - horizon, HUE[below] || HUE.green);
    for (let k = 0; k < 60; k++) px(Math.floor(r() * W3), horizon + Math.floor(r() * (H3 - horizon)), 2, 1, SHADE[below] || SHADE.green);
    const used = {};
    sc.things.forEach(t => {
      const key = t.row + t.col, n = used[key] = (used[key] || 0) + 1;                 // things given the same place stand side by side
      const cx = { left: 18, centre: 48, right: 78 }[t.col] + ((n - 1) % 3 - (n > 1 ? 1 : 0)) * 11, cy = { top: 12, middle: 36, bottom: 60 }[t.row] + Math.floor((n - 1) / 3) * 6;
      const s = { small: 1, medium: 2, large: 3 }[t.size] || 2, c = HUE[t.colour] || HUE.white, d = SHADE[t.colour] || SHADE.white;
      const T2 = {
        sun: () => { disc(px, cx, cy, 3 * s, c); for (let k = 0; k < 8; k++) { const an = k * Math.PI / 4; px(Math.round(cx + Math.cos(an) * (4 * s + 2)), Math.round(cy + Math.sin(an) * (4 * s + 2)), s, s, c); } },
        moon: () => { disc(px, cx, cy, 3 * s, c); disc(px, cx + 2 * s, cy - s, 3 * s - 1, HUE[above] || HUE.blue); },
        star: () => { for (let k = 0; k < 2 + s * 2; k++) { const x = cx + Math.round((r() - 0.5) * 14 * s), y = cy + Math.round((r() - 0.5) * 8 * s); px(x, y - 1, 1, 3, c); px(x - 1, y, 3, 1, c); } },
        cloud: () => { disc(px, cx - 3 * s, cy, 2 * s, c); disc(px, cx, cy - s, 3 * s, c); disc(px, cx + 3 * s, cy, 2 * s, c); px(cx - 5 * s, cy, 10 * s, 2 * s, c); },
        hill: () => { for (let x = -9 * s; x <= 9 * s; x++) { const h = Math.round(6 * s * Math.cos(x / (9 * s) * Math.PI / 2)); px(cx + x, cy + 3 * s - h, 1, h, c); } },
        tree: () => { px(cx - s, cy, 2 * s, 5 * s, SHADE.brown); disc(px, cx, cy - 2 * s, 4 * s, d); disc(px, cx - s, cy - 3 * s, 3 * s, c); },
        flower: () => { for (let k = 0; k < 1 + s; k++) { const x = cx + (k - s / 2) * 5; px(x, cy, 1, 3 * s, HUE.green); disc(px, x, cy - s, s, c); px(x, cy - s, 1, 1, HUE.yellow); } },
        house: () => { px(cx - 4 * s, cy - 2 * s, 8 * s, 6 * s, c); for (let k = 0; k < 4 * s; k++) px(cx - 5 * s + k, cy - 2 * s - k, 10 * s - 2 * k, 1, d); px(cx - s, cy + s, 2 * s, 3 * s, SHADE.brown); px(cx + 2 * s, cy - s, s + 1, s + 1, HUE.yellow); },
        villager: () => { px(cx - 2 * s, cy - 5 * s, 4 * s, 4 * s, c); px(cx - 3 * s, cy - s, 6 * s, 4 * s, d); px(cx - s, cy - 4 * s, 1, 1, K); px(cx + s, cy - 4 * s, 1, 1, K); px(cx - 2 * s, cy + 3 * s, s, s, K); px(cx + s, cy + 3 * s, s, s, K); px(cx - 2 * s, cy - 6 * s, s, s, c); px(cx + s, cy - 6 * s, s, s, c); },
        fish: () => { px(cx - 2 * s, cy - s, 4 * s, 2 * s, c); px(cx - s, cy - s - 1, 2 * s, 1, c); px(cx + 2 * s, cy - 2 * s, s, 4 * s, d); px(cx - s, cy - s + 1, 1, 1, K); },
        bird: () => { for (let k = 0; k < s + 1; k++) { const x = cx + (k - s / 2) * 8, y = cy + (k % 2) * 3; px(x - 3, y, 3, 1, c); px(x + 1, y, 3, 1, c); px(x, y + 1, 1, 1, c); } },
        water: () => { for (let y = -2 * s; y <= 2 * s; y++) { const half = Math.round(9 * s * Math.sqrt(1 - (y / (2 * s + 0.5)) ** 2)); px(cx - half, cy + y, half * 2, 1, c); } for (let k = 0; k < 3 * s; k++) px(cx - 6 * s + Math.floor(r() * 12 * s), cy - s + Math.floor(r() * 2 * s), 3, 1, "#ffffff88"); },
        fire: () => { px(cx - 2 * s, cy + 2 * s, 5 * s, s, SHADE.brown); px(cx - s, cy - 2 * s, 3 * s, 4 * s, c); px(cx, cy - 3 * s, s, 5 * s, HUE.yellow); px(cx - 2 * s, cy, s, 2 * s, c); px(cx + 2 * s, cy - s, s, 3 * s, c); },
        heart: () => { disc(px, cx - s, cy - s, s, c); disc(px, cx + s, cy - s, s, c); for (let k = 0; k <= 2 * s; k++) px(cx - 2 * s + k, cy - s + k + 1, 4 * s - 2 * k + 1, 1, c); },
        stone: () => { disc(px, cx, cy, 2 * s, c); px(cx - 2 * s, cy, 4 * s + 1, 2 * s, d); px(cx - s, cy - s, s, 1, "#ffffff66"); },
        path: () => { for (let k = 0; k < 10 * s; k++) px(cx - 5 * s + k, cy + Math.round(Math.sin(k / 3) * s), 2, 2 * s, c); },
      };
      (T2[t.thing] || T2.stone)();
    });
  });
}
