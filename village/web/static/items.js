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
