// scene.js: the village's ground, buildings and things, painted in code from the ground plan the server sends
// (world/layout.py), and the way-finding on it. Everything is drawn on a 16 px grid with a small fixed palette.
//
//   paintGround(map)            the static layer: grass, paths, plaza, floors, walls, water bed, fences
//   things(map, state, now)     what is drawn in depth order with the villagers: trees, furniture, the fire ...
//   lights(map, state)          where light comes from at night
//   findPath(map, from, to)     the tiles to walk, around everything solid

export const T = 16;
const PAL = {
  grass: ["#4c9a50", "#479249", "#52a257"], tuft: "#3d8443", tuftLight: "#6bb866", flower: ["#ffd95e", "#ff9ec4", "#ffffff", "#a9d4ff"],
  dirt: "#c9a36a", dirtDark: "#b28a55", dirtLight: "#d9b780", cobble: "#9d97a8", cobbleDark: "#7d7789", cobbleLight: "#b6b0c0",
  sand: "#e6d08f", sandDark: "#d2ba77", soil: "#7a5334", soilDark: "#5e3d22", soilLight: "#8e6542",
  plank: "#c79f6b", plankDark: "#a9814f", plankLight: "#d6b07c", tile: "#d9cfc0", tileDark: "#bdb2a2",
  wall: "#8a6a4a", wallTop: "#5e4630", wallLight: "#a98560", stone: "#77718a", stoneTop: "#55506a", stoneLight: "#9892a8",
  water: "#2f6fb3", waterLight: "#4a8fd6", waterDeep: "#255c99", foam: "#9fd0ff", shore: "#d8c690",
  trunk: "#6e4520", leaf: "#2f7a3e", leafLight: "#3f9a52", leafDark: "#235f31", pine: "#1f6a4a", pineLight: "#2c8a5f", apple: "#e2493f",
  wood: "#8a5a2b", woodDark: "#6e4520", woodLight: "#a8743c", metal: "#4a4458", red: "#c0503a", cloth: "#f3ead7", shadow: "rgba(0,0,0,0.22)",
};
const ROOFS = ["#c0503a", "#4f7fc2", "#7b9a3f", "#b0773a", "#8e5fb0", "#3f9a94"];

function rng(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }
const key = (x, y) => x + "," + y;

// ---------- the static layer ----------
export function paintGround(map) {
  const c = document.createElement("canvas"); c.width = map.w * T; c.height = map.h * T;
  const g = c.getContext("2d"), r = rng(7);
  const px = (x, y, w, h, col) => { g.fillStyle = col; g.fillRect(x, y, w, h); };
  const inRect = ([x, y, w, h], i, j) => i >= x && i < x + w && j >= y && j < y + h;
  const paths = new Set(map.paths.map(([x, y]) => key(x, y))), water = new Set(map.water.map(([x, y]) => key(x, y)));
  const walls = new Set(map.walls.map(([x, y]) => key(x, y)));
  const rooms = Object.entries(map.buildings).map(([name, rect]) => ({ name, rect })).concat(map.homes.map((rect, i) => ({ name: "home", rect, i })));
  const roomAt = (i, j) => rooms.find(b => inRect(b.rect, i, j));
  const kind = (i, j) => {
    if (water.has(key(i, j))) return "water";
    if (roomAt(i, j)) return "room";
    for (const [name, rect] of Object.entries(map.open)) if (name !== "well" && name !== "pond" && inRect(rect, i, j)) return name === "market" ? "path" : name;
    return paths.has(key(i, j)) ? "path" : "grass";
  };
  // ground, tile by tile
  for (let j = 0; j < map.h; j++) for (let i = 0; i < map.w; i++) {
    const x = i * T, y = j * T, k = kind(i, j);
    if (k === "grass" || k === "orchard" || k === "forest" || k === "meadow" || k === "campfire" || k === "water") {
      px(x, y, T, T, PAL.grass[Math.floor(r() * 3)]);
      for (let n = 0; n < 5; n++) px(x + Math.floor(r() * T), y + Math.floor(r() * T), 1, 1, r() < 0.5 ? PAL.tuft : PAL.tuftLight);
      if (r() < 0.16) { const tx = x + 2 + Math.floor(r() * 11), ty = y + 4 + Math.floor(r() * 9); px(tx, ty, 1, 3, PAL.tuft); px(tx + 2, ty + 1, 1, 2, PAL.tuft); px(tx + 1, ty - 1, 1, 2, PAL.tuftLight); }
      if (k === "meadow" || (k === "grass" && r() < 0.05)) { const n = k === "meadow" ? 2 : 1; for (let q = 0; q < n; q++) { const fx = x + 2 + Math.floor(r() * 12), fy = y + 2 + Math.floor(r() * 11); px(fx, fy + 1, 1, 2, PAL.tuft); px(fx - 1, fy, 3, 1, PAL.flower[Math.floor(r() * 4)]); px(fx, fy - 1, 1, 1, PAL.flower[Math.floor(r() * 4)]); } }
      if (k === "forest") for (let n = 0; n < 3; n++) px(x + Math.floor(r() * T), y + Math.floor(r() * T), 2, 1, "#3a7a45");
    } else if (k === "path") {
      px(x, y, T, T, PAL.dirt);
      for (let n = 0; n < 6; n++) px(x + Math.floor(r() * T), y + Math.floor(r() * T), 1, 1, r() < 0.5 ? PAL.dirtDark : PAL.dirtLight);
      if (r() < 0.2) px(x + 3 + Math.floor(r() * 9), y + 3 + Math.floor(r() * 9), 2, 2, PAL.dirtDark);
    } else if (k === "plaza") {
      px(x, y, T, T, PAL.cobble);
      for (let q = 0; q < 2; q++) for (let p = 0; p < 2; p++) { const ox = x + p * 8 + (q ? 4 : 0), oy = y + q * 8; px(ox, oy, 8, 1, PAL.cobbleDark); px(ox, oy, 1, 8, PAL.cobbleDark); px(ox + 2, oy + 2, 3, 1, PAL.cobbleLight); }
    } else if (k === "playground") {
      px(x, y, T, T, PAL.sand); for (let n = 0; n < 7; n++) px(x + Math.floor(r() * T), y + Math.floor(r() * T), 1, 1, r() < 0.6 ? PAL.sandDark : "#f4e4ad");
    } else if (k === "garden") {
      px(x, y, T, T, PAL.soil); px(x, y + 5, T, 1, PAL.soilDark); px(x, y + 11, T, 1, PAL.soilDark); px(x, y + 6, T, 1, PAL.soilLight); px(x, y + 12, T, 1, PAL.soilLight);
      for (let n = 0; n < 4; n++) px(x + Math.floor(r() * T), y + Math.floor(r() * T), 1, 1, PAL.soilDark);
    } else if (k === "room") {
      const b = roomAt(i, j), stone = b.name === "kitchen";
      if (stone) { px(x, y, T, T, PAL.tile); px(x, y, T, 1, PAL.tileDark); px(x, y + 8, T, 1, PAL.tileDark); px(x + (j % 2 ? 4 : 12), y, 1, 8, PAL.tileDark); px(x + (j % 2 ? 12 : 4), y + 8, 1, 8, PAL.tileDark); }
      else { px(x, y, T, T, PAL.plank); px(x, y + 7, T, 1, PAL.plankDark); px(x, y + 15, T, 1, PAL.plankDark); px(x + ((i * 5 + j * 3) % 12) + 2, y, 1, 7, PAL.plankDark); px(x + ((i * 3 + j * 7) % 12) + 2, y + 8, 1, 7, PAL.plankDark); px(x + 1, y + 1, 5, 1, PAL.plankLight); }
    }
  }
  // edges: grass creeping over paths and sand, a darker rim where a surface meets grass
  for (let j = 0; j < map.h; j++) for (let i = 0; i < map.w; i++) {
    const k = kind(i, j); if (k === "grass" || k === "room" || k === "water" || k === "orchard" || k === "forest" || k === "meadow" || k === "campfire") continue;
    const rim = k === "plaza" ? PAL.cobbleDark : k === "garden" ? PAL.soilDark : k === "playground" ? PAL.sandDark : PAL.dirtDark;
    const grassy = (a, b) => { const q = kind(i + a, j + b); return q !== k && q !== "room" && !(k === "path" && q !== "grass" && q !== "orchard" && q !== "forest" && q !== "meadow" && q !== "campfire" && q !== "water"); };
    const x = i * T, y = j * T;
    if (grassy(0, -1)) { px(x, y, T, 1, rim); for (let n = 0; n < 4; n++) px(x + Math.floor(r() * T), y, 1, 2, PAL.grass[1]); }
    if (grassy(0, 1)) { px(x, y + T - 1, T, 1, rim); for (let n = 0; n < 4; n++) px(x + Math.floor(r() * T), y + T - 2, 1, 2, PAL.grass[1]); }
    if (grassy(-1, 0)) { px(x, y, 1, T, rim); for (let n = 0; n < 4; n++) px(x, y + Math.floor(r() * T), 2, 1, PAL.grass[1]); }
    if (grassy(1, 0)) { px(x + T - 1, y, 1, T, rim); for (let n = 0; n < 4; n++) px(x + T - 2, y + Math.floor(r() * T), 2, 1, PAL.grass[1]); }
  }
  // the pond: a sandy shore, then water with a darker middle
  for (const [i, j] of map.water) { const x = i * T, y = j * T; px(x - 3, y - 3, T + 6, T + 6, PAL.shore); }
  for (const [i, j] of map.water) { const x = i * T, y = j * T; px(x, y, T, T, PAL.water);
    const edge = (a, b) => !water.has(key(i + a, j + b));
    if (edge(0, -1)) px(x, y, T, 2, PAL.foam); if (edge(-1, 0)) px(x, y, 2, T, PAL.waterLight); if (edge(1, 0)) px(x + T - 2, y, 2, T, PAL.waterDeep); if (edge(0, 1)) px(x, y + T - 2, T, 2, PAL.waterDeep);
    if (!edge(0, -1) && !edge(0, 1) && !edge(-1, 0) && !edge(1, 0) && !edge(0, -2) && !edge(0, 2)) px(x, y, T, T, PAL.waterDeep); }
  // garden fence
  { const [x, y, w, h] = map.open.garden;
    for (let i = 0; i <= w * T; i += 8) { px(x * T + i - 1, y * T - 5, 2, 7, "#e9dcc0"); px(x * T + i - 1, (y + h) * T - 3, 2, 7, "#e9dcc0"); }
    px(x * T, y * T - 3, w * T, 1, "#cdbf9f"); px(x * T, (y + h) * T - 1, w * T, 1, "#cdbf9f"); px(x * T + 4 * T, (y + h) * T - 4, T, 8, PAL.soil); }
  // walls: the far wall shows its face, the others their top; a roof-coloured band for each home
  for (const b of rooms) {
    const [x, y, w, h] = b.rect, stone = b.name !== "home", face = stone ? PAL.stone : PAL.wall, top = stone ? PAL.stoneTop : PAL.wallTop, lite = stone ? PAL.stoneLight : PAL.wallLight;
    const band = b.name === "home" ? ROOFS[b.i % 6] : b.name === "kitchen" ? "#b5653a" : b.name === "library" ? "#4f6fa8" : "#6b8a4a";
    for (let j = y; j < y + h; j++) for (let i = x; i < x + w; i++) {
      if (!walls.has(key(i, j))) continue;
      const X = i * T, Y = j * T;
      if (j === y) { px(X, Y, T, T, face); px(X, Y, T, 5, band); px(X, Y + 5, T, 1, top); for (let q = 0; q < 2; q++) px(X + (q ? 4 : 12), Y + 7 + q * 4, 1, 4, top); px(X, Y + 10, T, 1, top); px(X, Y + 15, T, 1, top); px(X + 1, Y + 6, 6, 1, lite);
        if ((i - x) % 2 === 1 && i > x && i < x + w - 1) { px(X + 4, Y + 7, 8, 6, "#2a3350"); px(X + 4, Y + 7, 8, 1, top); px(X + 7, Y + 7, 1, 6, top); px(X + 5, Y + 8, 2, 2, "#5a78b0"); } }
      else { px(X, Y, T, T, top); px(X + 1, Y + 1, T - 2, 2, lite); px(X, Y + T - 2, T, 2, "rgba(0,0,0,0.25)"); if (j === y + h - 1) px(X, Y + T - 5, T, 5, face); }
    }
    const [dx, dy] = b.name === "home" ? map.doors.homes[b.i] : map.doors[b.name];
    px(dx * T, dy * T, T, T, stone ? PAL.tile : PAL.plank); px(dx * T + 2, dy * T + 9, 12, 5, "#b5493a"); px(dx * T + 3, dy * T + 10, 10, 3, "#d46a55"); px(dx * T, dy * T, 1, T, top); px(dx * T + T - 1, dy * T, 1, T, top);
    px(x * T, (y + h) * T, w * T, 3, PAL.shadow);
  }
  return c;
}

import { furniture, FURN_SPOT, stall } from "/static/items.js?v=10";
// ---------- sprites for things ----------
const cache = {};
function made(name, w, h, paint) {
  if (!cache[name]) { const c = document.createElement("canvas"); c.width = w; c.height = h; const g = c.getContext("2d"); paint((x, y, a, b, col) => { g.fillStyle = col; g.fillRect(x, y, a, b); }, g); cache[name] = c; }
  return cache[name];
}
function blob(px, cx, cy, rx, ry, col) { for (let y = -ry; y <= ry; y++) { const half = Math.round(rx * Math.sqrt(Math.max(0, 1 - (y * y) / (ry * ry)))); px(cx - half, cy + y, half * 2 + 1, 1, col); } }
const tree = (kind, fruit) => made("tree" + kind + (fruit ? "f" : ""), 24, 32, px => {
  px(7, 29, 11, 3, PAL.shadow);
  if (kind === "pine") { px(11, 22, 3, 8, PAL.trunk); for (let k = 0; k < 4; k++) { const w = 6 + k * 4, y = 2 + k * 5; for (let q = 0; q < 7; q++) { const ww = Math.round(w * (q + 1) / 7); px(12 - Math.floor(ww / 2), y + q, ww, 1, q < 2 ? PAL.pineLight : PAL.pine); } } px(10, 4, 2, 2, PAL.pineLight); }
  else { px(10, 20, 4, 10, PAL.trunk); px(10, 20, 1, 10, PAL.woodLight); blob(px, 12, 13, 10, 9, PAL.leafDark); blob(px, 11, 11, 9, 8, PAL.leaf); blob(px, 9, 8, 5, 4, PAL.leafLight); px(15, 15, 3, 2, PAL.leafDark); px(5, 14, 2, 2, PAL.leafDark);
    if (fruit) for (const [x, y] of [[6, 10], [14, 7], [17, 13], [9, 16], [13, 12]]) { px(x, y, 2, 2, PAL.apple); px(x, y, 1, 1, "#ff8a80"); } }
});
const THING = {
  bed: (roof) => made("bed" + roof, 16, 24, px => { px(1, 2, 14, 21, PAL.woodDark); px(2, 3, 12, 19, PAL.cloth); px(2, 9, 12, 13, roof); px(2, 9, 12, 1, "rgba(255,255,255,0.35)"); px(4, 4, 8, 4, "#ffffff"); px(4, 7, 8, 1, "#d9d0bd"); }),
  bench: () => made("bench", 32, 16, px => { px(2, 14, 28, 2, PAL.shadow); px(2, 5, 28, 4, PAL.wood); px(2, 5, 28, 1, PAL.woodLight); px(2, 1, 28, 3, PAL.woodDark); px(3, 9, 2, 6, PAL.woodDark); px(27, 9, 2, 6, PAL.woodDark); }),
  "notice board": () => made("board", 16, 24, px => { px(3, 21, 10, 2, PAL.shadow); px(2, 8, 2, 14, PAL.woodDark); px(12, 8, 2, 14, PAL.woodDark); px(0, 2, 16, 12, PAL.wood); px(1, 3, 14, 10, "#d9c8a0"); px(3, 5, 4, 5, "#fff"); px(9, 4, 4, 3, "#fff"); px(9, 9, 4, 3, "#ffe08a"); px(4, 5, 1, 1, PAL.red); px(10, 4, 1, 1, PAL.red); px(0, 0, 16, 2, PAL.red); }),
  lute: () => made("lute", 16, 24, px => { px(4, 21, 9, 2, PAL.shadow); px(3, 14, 10, 8, PAL.woodDark); blob(px, 8, 14, 4, 5, PAL.woodLight); px(7, 3, 2, 9, PAL.wood); px(6, 2, 4, 2, PAL.woodDark); px(7, 13, 2, 2, "#3a2a18"); px(8, 4, 1, 14, "#f3ead7"); }),
  swing: () => made("swing", 48, 40, px => { px(4, 37, 42, 2, PAL.shadow); px(3, 4, 3, 34, "#b5493a"); px(42, 4, 3, 34, "#b5493a"); px(1, 2, 46, 4, "#c95a48"); px(1, 2, 46, 1, "#e07a66"); px(16, 6, 1, 20, "#3a3346"); px(31, 6, 1, 20, "#3a3346"); px(14, 26, 20, 3, "#6ab7ff"); px(14, 26, 20, 1, "#a6d5ff"); }),
  ball: () => made("ball", 16, 16, px => { px(4, 13, 9, 2, PAL.shadow); blob(px, 8, 8, 5, 5, "#ff6b6b"); px(5, 5, 3, 2, "#ffffff"); px(3, 8, 11, 1, "#ffd95e"); px(8, 3, 1, 11, "#ffd95e"); }),
  bookshelf: () => made("books", 16, 24, px => { px(0, 2, 16, 22, PAL.woodDark); px(1, 3, 14, 20, "#3a2a18"); const cols = ["#c0503a", "#4f7fc2", "#7b9a3f", "#e0b84a", "#8e5fb0", "#3f9a94"]; for (let s = 0; s < 3; s++) { px(1, 9 + s * 7, 14, 1, PAL.wood); for (let b = 0; b < 6; b++) px(2 + b * 2, 4 + s * 7 + (b % 3 === 1 ? 1 : 0), 2, 5 - (b % 3 === 1 ? 1 : 0), cols[(b + s * 2) % 6]); } }),
  desk: () => made("desk", 16, 24, px => { px(1, 21, 14, 2, PAL.shadow); px(0, 8, 16, 6, PAL.wood); px(0, 8, 16, 1, PAL.woodLight); px(1, 14, 2, 8, PAL.woodDark); px(13, 14, 2, 8, PAL.woodDark); px(3, 5, 7, 4, "#fff"); px(4, 6, 5, 1, "#9aa"); px(11, 3, 1, 6, "#3a3346"); px(11, 2, 3, 2, "#e2493f"); }),
  workbench: () => made("workbench", 32, 24, px => { px(1, 21, 30, 2, PAL.shadow); px(0, 8, 32, 6, PAL.woodLight); px(0, 8, 32, 1, "#c79052"); px(0, 13, 32, 1, PAL.woodDark); px(2, 14, 3, 8, PAL.woodDark); px(27, 14, 3, 8, PAL.woodDark); px(5, 4, 8, 4, PAL.wood); px(16, 5, 2, 3, PAL.metal); px(18, 6, 7, 1, PAL.wood); px(24, 3, 4, 5, "#9aa"); }),
  hammock: () => made("hammock", 32, 24, px => { px(2, 21, 28, 2, PAL.shadow); px(1, 4, 2, 18, PAL.trunk); px(29, 4, 2, 18, PAL.trunk); for (let x = 3; x < 29; x++) { const y = 8 + Math.round(5 * Math.sin((x - 3) / 26 * Math.PI)); px(x, y, 1, 3, x % 4 < 2 ? "#e07a66" : "#f3ead7"); } }),
  stove: () => made("stove", 16, 24, px => { px(0, 4, 16, 19, PAL.metal); px(0, 4, 16, 2, "#6a6480"); px(2, 7, 5, 4, "#2a2638"); px(9, 7, 5, 4, "#2a2638"); px(3, 8, 3, 2, "#ff8a3d"); px(10, 8, 3, 2, "#ff8a3d"); px(2, 14, 12, 7, "#2a2638"); px(4, 16, 8, 3, "#ffb547"); px(6, 0, 3, 4, "#3a3346"); }),
  well: () => made("well", 32, 36, px => { px(3, 32, 27, 3, PAL.shadow); blob(px, 16, 26, 13, 7, "#5d5868"); blob(px, 16, 25, 13, 7, "#77718a"); blob(px, 16, 25, 9, 4, PAL.waterDeep); px(13, 24, 4, 1, PAL.foam); px(3, 6, 3, 20, PAL.trunk); px(26, 6, 3, 20, PAL.trunk); px(0, 0, 32, 7, "#a3462f"); px(1, 0, 30, 2, "#c25a3d"); px(15, 7, 1, 10, "#d9d0bd"); px(13, 17, 5, 4, PAL.wood); }),
  logs: () => made("logs", 16, 16, px => { px(2, 13, 13, 2, PAL.shadow); for (let k = 0; k < 8; k++) px(2 + k * 1.5, 11 - (k % 2), 2, 2, "#77718a"); px(3, 8, 10, 3, PAL.woodDark); px(5, 6, 3, 6, PAL.wood); px(9, 7, 2, 5, PAL.woodLight); }),
};

export function things(map, state, now) {
  // every drawable: {img, x, y (top left, world px), base (the y it is sorted by)}
  const out = [], put = (img, tx, ty, ox = 0, oy = 0) => out.push({ img, x: tx * T + ox, y: ty * T + oy, base: (ty + 1) * T });
  for (const [x, y] of map.trees) put(tree((x * 3 + y) % 4 === 0 ? "pine" : "oak"), x, y, -4, -16);
  const apples = state.stock ? state.stock.apple : 0;
  map.orchard.forEach(([x, y], i) => put(tree("oak", i < apples), x, y, -4, -16));
  for (const [x, y] of map.forest) put(tree("pine"), x, y, -4, -16);
  map.beds.forEach(([x, y], i) => put(THING.bed(ROOFS[i % 6]), x, y, 0, -8));
  put(THING.well(), map.open.well[0], map.open.well[1], 0, -6);
  const size = { bench: [0, 0], "notice board": [0, -8], lute: [0, -8], swing: [-8, -24], ball: [0, 0], bookshelf: [0, -8], desk: [0, -8], workbench: [0, -8], hammock: [-8, -8], stove: [0, -8] };
  for (const [name, o] of Object.entries(map.objects)) {
    if (name === "fire") { put(THING.logs(), o.tile[0], o.tile[1]); continue; }
    put(THING[name](), o.tile[0], o.tile[1], ...size[name]);
  }
  if (map.stall) put(stall(), map.stall[0][0], map.stall[0][1], 0, -24);
  // what each villager has put in its home
  for (const v of state.villagers) {
    const home = map.homes[v.slot % map.homes.length];
    for (const f of v.furniture || []) { const s = FURN_SPOT[f]; if (!s) continue;
      out.push({ img: furniture(f), x: (home[0] + s[0]) * T, y: (home[1] + s[1]) * T + s[2], base: s[3] ? (home[1] + s[1]) * T - 20 : (home[1] + s[1] + 1) * T }); }
  }
  // what the villagers have made, on display where it was made: the newest in each place
  for (const { a, tile } of onDisplay(state)) put(art(a), tile[0], tile[1], 0, -8);
  return out;
}
const ART_SPOTS = { workshop: [[44, 4], [45, 4], [45, 6], [42, 7], [44, 7]], library: [[35, 3], [36, 3], [33, 6], [37, 6], [35, 6]], plaza: [[26, 18], [25, 18], [24, 18], [23, 18]] };
// the works standing on the map right now, and the tile each stands on (the page asks which one was clicked)
export function onDisplay(state) {
  const out = [];
  for (const [place, tiles] of Object.entries(ART_SPOTS)) (state.artworks || []).filter(a => a.place === place).slice(-tiles.length).forEach((a, i) => out.push({ a, tile: tiles[i] }));
  return out;
}
const HUES = ["#e2493f", "#ffb547", "#ffd95e", "#7bd66a", "#3f9a94", "#6ab7ff", "#8e5fb0", "#ff8fc7", "#f3ead7", "#3a3346"];
function art(a) {
  const r = rng(a.id * 7919 + 13), c = () => HUES[Math.floor(r() * HUES.length)], fine = ["splendid", "masterwork"].includes(a.quality);
  return made("art" + a.id + (a.quality || ""), 16, 24, px => {
    px(3, 21, 10, 2, PAL.shadow);
    if (a.form === "painting") { px(7, 12, 2, 10, PAL.woodDark); px(3, 18, 2, 4, PAL.woodDark); px(11, 18, 2, 4, PAL.woodDark); px(1, 2, 14, 12, fine ? "#ffcc57" : PAL.wood); px(2, 3, 12, 10, c());
      for (let k = 0; k < 7; k++) px(2 + Math.floor(r() * 10), 3 + Math.floor(r() * 8), 2 + Math.floor(r() * 3), 1 + Math.floor(r() * 3), c()); }
    else if (a.form === "sculpture") { const col = fine ? "#e8e4f0" : "#a9a3ba"; px(3, 17, 10, 5, "#5d5868"); px(3, 17, 10, 1, "#77718a"); px(6, 8, 4, 9, col); px(5, 10, 6, 4, col); px(6, 4, 4, 4, col); px(6, 4, 1, 12, "#ffffff"); px(4 + Math.floor(r() * 2), 9, 2, 2, col); px(10, 8 + Math.floor(r() * 3), 2, 2, col); }
    else if (a.form === "carving") { px(5, 6, 6, 16, PAL.wood); px(5, 6, 1, 16, PAL.woodLight); px(4, 4, 8, 3, PAL.woodDark); for (let k = 0; k < 4; k++) { px(6, 8 + k * 3, 4, 1, PAL.woodDark); px(6 + Math.floor(r() * 3), 9 + k * 3, 1, 1, c()); } if (fine) px(7, 2, 2, 2, "#ffcc57"); }
    else if (a.form === "song") { px(7, 8, 2, 14, PAL.woodDark); px(2, 2, 12, 8, "#fff8e8"); px(2, 2, 12, 1, PAL.wood); px(2, 9, 12, 1, PAL.wood); px(4, 4, 1, 4, "#2a2233"); px(3, 7, 2, 1, "#2a2233"); px(8, 3, 1, 4, "#2a2233"); px(7, 6, 2, 1, "#2a2233"); px(11, 5, 1, 3, c()); }
    else { px(6, 14, 4, 8, PAL.woodDark); px(2, 4, 12, 11, "#f3ead7"); px(1, 3, 14, 2, fine ? "#ffcc57" : "#d9c8a0"); px(1, 14, 14, 2, fine ? "#ffcc57" : "#d9c8a0"); for (let k = 0; k < 4; k++) px(4, 6 + k * 2, 5 + Math.floor(r() * 4), 1, "#6a6480"); }
  });
}

// what moves or changes: drawn straight onto the frame (ground level, before the depth-sorted things)
export function ground(ctx, map, state, now) {
  const f = Math.floor(now / 500);
  // water: drifting glints, and fish
  const w = map.water; for (let i = 0; i < w.length; i += 3) { const [x, y] = w[(i + f) % w.length]; ctx.fillStyle = PAL.foam; ctx.fillRect(x * T + ((i * 5 + f) % 12), y * T + ((i * 7) % 13), 3, 1); }
  const [px, py, pw, ph] = map.open.pond, cx = (px + pw / 2) * T, cy = (py + ph / 2) * T;
  for (let i = 0; i < Math.min(state.pond, 8); i++) { const a = i * 0.9 + now / 4000, fx = Math.round(cx + Math.cos(a) * (pw * T / 2 - 34)), fy = Math.round(cy + Math.sin(a * 1.3) * (ph * T / 2 - 30)); ctx.fillStyle = "#ffb547"; ctx.fillRect(fx, fy, 4, 2); ctx.fillRect(fx + (Math.cos(a) > 0 ? -2 : 4), fy - 1, 2, 4); }
  // what is ripe in the garden, and what blooms in the meadow
  { const [x, y, gw] = map.open.garden; for (let i = 0; i < Math.min(state.garden, 12); i++) { const gx = (x + 0.4 + (i % gw)) * T, gy = (y + 0.5 + Math.floor(i / gw) * 2) * T; ctx.fillStyle = "#3c9450"; ctx.fillRect(gx, gy - 3, 2, 4); ctx.fillRect(gx + 3, gy - 4, 2, 5); ctx.fillStyle = "#ff8a3d"; ctx.fillRect(gx + 1, gy + 1, 3, 4); } }
  if (state.stock) { const [x, y, mw, mh] = map.open.meadow, r = rng(5); for (let i = 0; i < state.stock.flower; i++) { const fx = Math.round((x + 0.3 + r() * (mw - 0.6)) * T), fy = Math.round((y + 0.4 + r() * (mh - 0.6)) * T); ctx.fillStyle = "#2f7a3e"; ctx.fillRect(fx + 1, fy + 2, 1, 4); ctx.fillStyle = ["#ff5d7a", "#ffd95e", "#c79bff"][i % 3]; ctx.fillRect(fx, fy, 3, 3); ctx.fillStyle = "#fff8c0"; ctx.fillRect(fx + 1, fy + 1, 1, 1); } }
}

// the campfire's flame, drawn after the logs
export function flame(ctx, map, state, now) {
  if (!state.fire) return;
  const [x, y] = map.objects.fire.tile, f = Math.floor(now / 120) % 3, X = x * T, Y = y * T;
  ctx.fillStyle = "#ff8a3d"; ctx.fillRect(X + 5, Y + 2 - f, 6, 8 + f); ctx.fillStyle = "#ffcc57"; ctx.fillRect(X + 6, Y + 5 - (f % 2), 4, 5); ctx.fillStyle = "#fff3a0"; ctx.fillRect(X + 7, Y + 7, 2, 3);
  ctx.fillStyle = "#ff8a3d"; ctx.fillRect(X + 4 + f * 3, Y - 2 - f * 2, 1, 1);
}

export function lights(map, state) {
  const out = [];
  for (const rect of Object.values(map.buildings).concat(map.homes)) { const [x, y, w] = rect; for (let i = x + 1; i < x + w - 1; i += 2) out.push({ x: i * T + 8, y: y * T + 10, r: 26, col: "255,214,130" }); }
  if (state.fire) { const [x, y] = map.objects.fire.tile; out.push({ x: x * T + 8, y: y * T + 6, r: 70, col: "255,160,70" }); }
  return out;
}

// ---------- the light of the day ----------
// the tint laid over the village at each time of day: [minute, r, g, b, alpha]; in between, a straight blend
const SKY = [[0, 16, 18, 66, 0.58], [285, 16, 18, 66, 0.58], [330, 96, 60, 120, 0.4], [375, 255, 150, 110, 0.2], [450, 255, 214, 160, 0.07], [540, 255, 255, 255, 0],
  [930, 255, 255, 255, 0], [1020, 255, 200, 110, 0.08], [1095, 255, 140, 60, 0.2], [1155, 190, 80, 110, 0.3], [1215, 70, 40, 120, 0.44], [1275, 16, 18, 66, 0.58], [1440, 16, 18, 66, 0.58]];
const STARS = (() => { const r = rng(77); return Array.from({ length: 70 }, (_, k) => [r(), r(), k]); })();
export function sky(clock) {
  let i = 0; while (i < SKY.length - 2 && clock >= SKY[i + 1][0]) i++;
  const p = SKY[i], q = SKY[i + 1], k = Math.max(0, Math.min(1, (clock - p[0]) / (q[0] - p[0]))), mix = j => p[j] + (q[j] - p[j]) * k;
  const a = mix(4), night = clock < 400 || clock > 1140;
  return { r: Math.round(mix(1)), g: Math.round(mix(2)), b: Math.round(mix(3)), a, dark: night ? Math.max(0, Math.min(1, (a - 0.24) / 0.34)) : 0, stars: STARS };
}

// ---------- way-finding ----------
export function findPath(map, from, to) {
  // breadth-first over the tiles that are not solid; the two ends may be solid themselves (a bed, a hammock)
  const W = map.w, H = map.h, free = (x, y) => x >= 0 && y >= 0 && x < W && y < H && (map.solid[y][x] === "." || (x === to[0] && y === to[1]) || (x === from[0] && y === from[1]));
  const prev = new Map([[key(from[0], from[1]), null]]), todo = [from];
  for (let n = 0; n < todo.length; n++) {
    const [x, y] = todo[n];
    if (x === to[0] && y === to[1]) { const out = []; let k = key(x, y); while (k) { const [a, b] = k.split(",").map(Number); out.push([a, b]); k = prev.get(k); } return out.reverse(); }
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { const nx = x + dx, ny = y + dy, nk = key(nx, ny); if (free(nx, ny) && !prev.has(nk)) { prev.set(nk, key(x, y)); todo.push([nx, ny]); } }
  }
  return [from, to];
}
