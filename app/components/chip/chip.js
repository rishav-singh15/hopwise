// The chip view: cores, neurons and messages on one canvas. No libraries.
//
// Python sends positions, layer numbers, connections (yes or no) and the traffic between cores.
// It sends no weights. See data.py for the exact shape of the data.
//
// Three modes:  show  one mapping, no controls (Home)
//               map   before and after, replay, hover and click (Map)
//               game  drag the cores yourself (Map, "Can you beat it?")

const GLIDE = 600;            // ms, cores moving between two mappings
const HOLD = 700;             // ms, pause after each round of the replay
const SPEED = 42;             // px per second, moving messages
const HEAVIEST = 15;          // links drawn unless the visitor asks for all
const MONO = '"JetBrains Mono", ui-monospace, monospace';

// ------------------------------------------------------------------ geometry, without any drawing

export function hops(a, b) {
  return Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]);
}

// The cost model: a message over d hops costs d * (router + link) + router
export function energyOf(links, position, port, cost) {
  let energy = 0;
  for (const [from, to, messages] of links) {
    const d = hops(from < 0 ? port : position[from], position[to]);
    energy += messages * (d * (cost.router + cost.link) + cost.router);
  }
  return energy;
}

// Links run along the grid, first in x and then in y. Links that share a stretch lie side by side,
// so a bundle is as wide as all its messages together. Returns the widest half of a bundle.
export function layLanes(routes, scale, gap) {
  const corridors = new Map();
  const put = (key, route, part, lo, hi) => {
    if (lo === hi) return;
    if (!corridors.has(key)) corridors.set(key, []);
    corridors.get(key).push({ route, part, lo, hi, width: Math.max(route.messages * scale, 0.8), offset: 0 });
  };
  for (const r of routes) {
    r.row = r.column = 0;
    put("row" + r.a[1], r, "row", Math.min(r.a[0], r.b[0]), Math.max(r.a[0], r.b[0]));
    put("column" + r.b[0], r, "column", Math.min(r.a[1], r.b[1]), Math.max(r.a[1], r.b[1]));
  }
  let widest = 0;
  for (const lanes of corridors.values()) {
    lanes.sort((p, q) => q.width - p.width);
    const done = [];
    for (const lane of lanes) {
      const near = done.filter((o) => o.lo < lane.hi && lane.lo < o.hi);
      const free = (at) => near.every((o) => Math.abs(at - o.offset) >= (o.width + lane.width) / 2 + gap - 1e-6);
      const tries = [0];
      for (const o of near) {
        const d = (o.width + lane.width) / 2 + gap;
        tries.push(o.offset + d, o.offset - d);
      }
      tries.sort((p, q) => Math.abs(p) - Math.abs(q));
      lane.offset = tries.find(free);
      lane.route[lane.part] = lane.offset;
      widest = Math.max(widest, Math.abs(lane.offset) + lane.width / 2);
      done.push(lane);
    }
  }
  return widest;
}

// All links together: the messages that cross every stretch between two neighbouring positions.
// The sum over all stretches is messages x hops, which is what the links cost.
export function crossings(links, position, port) {
  const stretches = new Map();
  const add = (x, y, down, messages) => {
    const key = `${x},${y},${down}`;
    stretches.set(key, (stretches.get(key) || 0) + messages);
  };
  for (const [from, to, messages] of links) {
    const a = from < 0 ? port : position[from], b = position[to];
    for (let x = Math.min(a[0], b[0]); x < Math.max(a[0], b[0]); x++) add(x, a[1], 0, messages);
    for (let y = Math.min(a[1], b[1]); y < Math.max(a[1], b[1]); y++) add(b[0], y, 1, messages);
  }
  return [...stretches].map(([key, messages]) => [...key.split(",").map(Number), messages]);
}

// Rows and columns for the neurons on a core. Full rows come first, so that a full core also looks full.
export function seats(count, width, height) {
  let best = [count, 1, 0];
  for (let columns = 1; columns <= count; columns++) {
    const rows = Math.ceil(count / columns);
    const size = Math.min(width / columns, height / rows) * (rows * columns === count ? 1.5 : 1);
    if (size > best[2]) best = [columns, rows, size];
  }
  return best;
}

const mix = (a, b, p) => a + (b - a) * p;
const ease = (p) => (p < 0.5 ? 4 * p * p * p : 1 - (-2 * p + 2) ** 3 / 2);
const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
const between = (a, b, p) => `rgb(${rgb(a).map((v, i) => Math.round(mix(v, rgb(b)[i], p))).join()})`;
const fill = (template, values) => template.replace(/\{(\w+)\}/g, (_, key) => values[key]);
// at least two digits, like number() in hopwise/report.py: 913, 4.2, 0.0058
export const amount = (x) => {
  const size = Math.abs(Number(x.toPrecision(2)));
  const decimals = size ? Math.min(12, Math.max(0, 1 - Math.floor(Math.log10(size)))) : 0;
  return x.toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
};

// ------------------------------------------------------------------ one chip on one canvas

class Chip {
  constructor(canvas, data, first) {
    this.canvas = canvas;
    this.pen = canvas.getContext("2d");
    this.still = document.createElement("canvas");      // everything that does not move by itself
    this.all = data.mode !== "map";                     // draw all links, not only the heaviest
    this.moving = true;                                 // messages move
    this.focus = null;                                  // {neuron} or {core}
    this.drag = null;
    this.load(data, first);
  }

  load(data, first) {
    this.data = data;
    this.index = first;
    this.glide = null;
    this.focus = null;
    const neurons = data.layerOf.length;
    for (const f of data.frames) {
      f.load = f.position.map(() => 0);
      for (const [from, to, messages] of f.links) {
        f.load[to] += messages;
        if (from >= 0) f.load[from] += messages;
      }
      // neurons sit on their core sorted by layer, which their numbers already are
      f.seat = new Array(neurons);
      f.members = f.position.map(() => []);
      f.coreOf.forEach((core, neuron) => {
        f.seat[neuron] = f.members[core].length;
        f.members[core].push(neuron);
      });
    }
    this.mostLoad = Math.max(1e-9, ...data.frames.flatMap((f) => f.load));
    this.reach = decodeConnections(data.connections, neurons);
    this.resize();
  }

  get frame() {
    return this.data.frames[this.index];
  }

  resize() {
    const { grid, port } = this.data;
    const width = this.canvas.clientWidth;
    if (!width) return;
    const side = port && edgeOf(port, grid);            // leave space for the arrow of the input port
    const above = side === "top" ? 24 : 2, below = side === "bottom" ? 24 : 2;
    const tallest = this.data.maxHeight || 440;
    const pitch = Math.min((width - 52) / (grid[0] + 0.24), (tallest - above - below) / (grid[1] + 0.24), 150);
    this.pitch = pitch;
    this.gutter = pitch * 0.24;
    this.tile = pitch - this.gutter;
    this.left = (width - (grid[0] * pitch + this.gutter)) / 2;
    this.top = above;
    this.width = width;
    this.height = grid[1] * pitch + this.gutter + above + below;
    this.canvas.style.height = `${this.height}px`;
    this.ratio = Math.min(window.devicePixelRatio || 1, 2);
    for (const c of [this.canvas, this.still]) {
      c.width = Math.round(this.width * this.ratio);
      c.height = Math.round(this.height * this.ratio);
    }
    this.titled = this.tile >= 52;                      // small tiles have no room for a number
    const pad = this.tile * 0.1;
    this.inside = { pad, top: this.titled ? this.tile * 0.24 : pad, bottom: this.titled ? this.tile * 0.16 : pad };
    const roomForNeurons = [this.tile - 2 * pad, this.tile - this.inside.top - this.inside.bottom];
    [this.columns, this.rows] = seats(this.data.perCore, ...roomForNeurons);
    this.cell = Math.min(roomForNeurons[0] / this.columns, roomForNeurons[1] / this.rows);
    this.inside.x = (this.tile - this.cell * this.columns) / 2;
    this.inside.y = this.inside.top + (roomForNeurons[1] - this.cell * this.rows) / 2;
    this.dot = Math.max(this.cell * 0.36, 0.7);
    this.lay();
    this.dirty = true;
  }

  // Line thickness on one scale for all frames, so that they can be compared
  lay() {
    const { frames, port } = this.data;
    const limit = this.gutter / 2 - 1;
    for (const f of frames) this.routes(f);
    if (this.all) return this.bundle();
    const heaviest = Math.max(1e-9, ...frames.flatMap((f) => f.routes.map((r) => r.messages)));
    const guess = 10 / heaviest;                        // a first try, to see how wide the bundles get
    this.scale = (this.gutter * 0.42) / heaviest;
    for (const f of frames) {
      const widest = layLanes(f.routes, guess, 0);
      if (widest) this.scale = Math.min(this.scale, (guess * limit) / widest);
    }
    for (const f of frames) {
      const gap = Math.min(1.4, this.gutter * 0.05) / (f.routes.length > 2 * HEAVIEST ? 4 : 1);
      const widest = layLanes(f.routes, this.scale, gap);
      if (widest > limit) for (const r of f.routes) [r.row, r.column] = [(r.row * limit) / widest, (r.column * limit) / widest];
      for (const r of f.routes) this.trace(r, port);
    }
  }

  // Every stretch as thick as all the messages that cross it
  bundle() {
    const { frames, port } = this.data;
    for (const f of frames) f.stretches = crossings(f.links, f.position, port);
    const most = Math.max(1e-9, ...frames.flatMap((f) => f.stretches.map((s) => s[3])));
    this.scale = (this.gutter - 2) / Math.max(most, this.mostEver || 0);
    for (const f of frames) {
      const crossing = new Map(f.stretches.map(([x, y, down, messages]) => [`${x},${y},${down}`, messages]));
      for (const r of f.routes) {                       // moving dots stay inside the thinnest stretch of their way
        const own = crossings([[0, 1, 0]], [r.a, r.b]).map(([x, y, down]) => crossing.get(`${x},${y},${down}`));
        r.row = r.column = own.length ? (r.phase - 0.5) * 0.7 * Math.min(...own) * this.scale : 0;
        this.trace(r, port);
      }
    }
  }

  routes(f) {
    const { port } = this.data;
    const links = f.links.slice(0, this.all ? 150 : HEAVIEST);
    f.routes = links.map(([from, to, messages], i) => ({
      from, to, messages, a: from < 0 ? port : f.position[from], b: f.position[to], phase: (i * 0.618) % 1,
    }));
  }

  router([x, y]) {                                      // messages travel between the tiles, corner to corner
    return [this.left + this.gutter / 2 + x * this.pitch, this.top + this.gutter / 2 + y * this.pitch];
  }

  corner([x, y]) {
    return [this.left + this.gutter + x * this.pitch, this.top + this.gutter + y * this.pitch];
  }

  // The path of one link in pixels, and the length up to every point
  trace(r) {
    const [ax, ay] = this.router(r.a);
    const [bx, by] = this.router(r.b);
    const inset = this.gutter / 2 + this.tile * 0.06;
    const points = [];
    if (r.from >= 0) points.push([ax + inset, ay + inset]);
    if (ax !== bx) points.push([ax + (r.from >= 0 ? Math.sign(bx - ax) * 0.25 * this.gutter : 0), ay + r.row]);
    else if (ay !== by || r.from < 0) points.push([ax + r.column, ay]);
    if (ax !== bx && ay !== by) points.push([bx + r.column, ay + r.row]);
    if (ay !== by) points.push([bx + r.column, by]);
    else if (ax !== bx) points.push([bx, ay + r.row]);
    points.push([bx + inset, by + inset]);
    r.points = points;
    r.length = [0];
    for (let i = 1; i < points.length; i++) {
      r.length.push(r.length[i - 1] + Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]));
    }
    r.width = Math.max(r.messages * this.scale, 0.8);
  }

  along(r, d) {
    let i = 1;
    while (i < r.length.length - 1 && r.length[i] < d) i++;
    const p = (d - r.length[i - 1]) / (r.length[i] - r.length[i - 1] || 1);
    return [mix(r.points[i - 1][0], r.points[i][0], p), mix(r.points[i - 1][1], r.points[i][1], p)];
  }

  seatOf(f, neuron, tileCorner) {
    const seat = f.seat[neuron];
    return [tileCorner[0] + this.inside.x + (seat % this.columns + 0.5) * this.cell,
            tileCorner[1] + this.inside.y + (Math.floor(seat / this.columns) + 0.5) * this.cell];
  }

  // ---------------------------------------------------------------- moving between frames

  show(index, glide = true) {
    if (index === this.index && !this.glide) return;
    if (glide && !reducedMotion()) this.glide = { from: this.index, began: performance.now() };
    this.index = index;
    this.focus = null;
    this.dirty = true;
  }

  // ---------------------------------------------------------------- drawing

  draw(now) {
    let p = 1;
    if (this.glide) {
      p = Math.min(1, (now - this.glide.began) / GLIDE);
      this.paint(ease(p));
      if (p === 1) this.glide = null;
      this.dirty = p === 1;
    } else if (this.dirty) {
      this.paint(1);
      this.dirty = false;
    }
    const pen = this.pen;
    pen.setTransform(1, 0, 0, 1, 0, 0);
    pen.clearRect(0, 0, this.canvas.width, this.canvas.height);
    pen.drawImage(this.still, 0, 0);
    pen.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
    if (this.moving && !this.glide && !this.drag) this.messages(pen, now);
  }

  // Small dots that travel along the links. The more messages a link has, the closer its dots.
  messages(pen, now) {
    const time = reducedMotion() ? 0 : now / 1000;
    const c = this.data.colors;
    if (this.focus?.routes) {                           // hovering a neuron: one dot per message
      pen.fillStyle = c.blue;
      const longest = Math.max(...this.focus.routes.map((r) => r.length.at(-1)));
      const travelled = reducedMotion() ? Infinity : ((now - this.focus.began) / 1000 * 150) % (longest + 90);
      for (const r of this.focus.routes) {
        const at = this.along(r, Math.min(travelled, r.length.at(-1)));
        pen.beginPath();
        pen.arc(...at, Math.max(3.2, this.gutter * 0.15), 0, 7);
        pen.fill();
      }
      return;
    }
    pen.fillStyle = c.ink;
    for (const r of this.frame.routes) {
      if (this.focus && r.from !== this.focus.core && r.to !== this.focus.core) continue;
      const total = r.length.at(-1);
      const spacing = 27 / Math.max(r.messages / this.mostMessages(), 0.02);
      const radius = Math.min(Math.max(r.width * 0.3, 1.1), 2.4);
      for (let d = ((time * SPEED + r.phase * spacing) % spacing); d < total; d += spacing) {
        const [x, y] = this.along(r, d);
        pen.beginPath();
        pen.arc(x, y, radius, 0, 7);
        pen.fill();
      }
    }
  }

  mostMessages() {
    return (this.most ??= Math.max(1e-9, ...this.data.frames.flatMap((f) => f.links.map((l) => l[2]))));
  }

  paint(p) {
    const pen = this.still.getContext("2d");
    const { grid, port, colors: c, perCore, layers, layerOf } = this.data;
    const f = this.frame;
    const before = this.glide ? this.data.frames[this.glide.from] : f;
    pen.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
    pen.clearRect(0, 0, this.width, this.height);

    // the board and the empty positions
    const board = [this.left, this.top, grid[0] * this.pitch + this.gutter, grid[1] * this.pitch + this.gutter];
    round(pen, ...board, this.gutter * 0.5);
    pen.fillStyle = c.board;
    pen.fill();
    pen.strokeStyle = c.line;
    pen.lineWidth = 1;
    pen.stroke();
    for (let x = 0; x < grid[0]; x++) {
      for (let y = 0; y < grid[1]; y++) {
        round(pen, ...this.corner([x, y]), this.tile, this.tile, this.tile * 0.09);
        pen.stroke();
      }
    }
    if (port) this.arrow(pen, port, c);

    // links fade out and in while the cores glide
    const chosen = this.focus;
    const near = chosen && new Set(chosen.cores);
    const lines = (frame, strength) => {
      if (strength <= 0) return;
      if (this.all && !chosen) return this.bundles(pen, frame, between(c.board, c.ink, 0.36 * Math.min(strength, 1)));
      const mine = (r) => chosen && (chosen.core === r.from || chosen.core === r.to);
      const shade = between(c.board, c.ink, 0.36 * Math.min(strength, 1));       // one flat colour, so nothing darkens where lines meet
      const faint = between(c.board, c.ink, 0.1);
      for (const r of frame.routes) if (!mine(r)) this.stroke(pen, r, chosen ? faint : shade, r.width);
      for (const r of frame.routes) if (mine(r)) this.stroke(pen, r, between(c.board, c.ink, 0.5), r.width);
    };
    lines(before, this.glide ? 1 - 2.4 * p : 0);
    lines(f, this.glide ? 2.4 * p - 1.4 : 1);
    if (chosen?.routes) for (const r of chosen.routes) this.stroke(pen, r, c.blue, Math.max(2, this.gutter * 0.1));

    // cores
    const places = f.position.map((to, core) => {
      if (this.drag?.core === core) return this.drag.at;
      const from = before.position[core] ?? to;
      const [x1, y1] = this.corner(from), [x2, y2] = this.corner(to);
      return [mix(x1, x2, p), mix(y1, y2, p)];
    });
    const order = f.position.map((_, core) => core);
    if (this.drag) order.push(order.splice(this.drag.core, 1)[0]);
    for (const core of order) {
      const [x, y] = places[core];
      const load = mix(before.load[core] ?? 0, f.load[core], p) / this.mostLoad;
      pen.globalAlpha = near && !near.has(core) ? 0.42 : 1;
      if (this.drag?.core === core) [pen.shadowColor, pen.shadowBlur, pen.shadowOffsetY] = ["rgba(31,41,55,.28)", 14, 5];
      round(pen, x, y, this.tile, this.tile, this.tile * 0.09);
      pen.fillStyle = between(c.load[0], c.load[1], Math.sqrt(load));
      pen.fill();
      pen.shadowColor = "transparent";
      if (this.titled) {
        pen.fillStyle = c.ink;
        pen.font = `500 ${Math.max(9, this.tile * 0.115)}px ${MONO}`;
        pen.textBaseline = "middle";
        pen.textAlign = "left";
        pen.fillText(core, x + this.inside.pad, y + this.tile * 0.135);
      }
      // how full the core is
      const full = f.members[core].length / perCore;
      const bar = [x + this.inside.pad, y + this.tile * (this.titled ? 0.915 : 0.94), this.tile - 2 * this.inside.pad];
      const thick = Math.max(1.5, this.tile * 0.03);
      if (this.tile >= 30) {
        pen.fillStyle = "rgba(255,255,255,.75)";
        round(pen, bar[0], bar[1], bar[2], thick, thick / 2);
        pen.fill();
        pen.fillStyle = c.ink;
        round(pen, bar[0], bar[1], Math.max(bar[2] * full, thick), thick, thick / 2);
        pen.fill();
      }
      const ring = chosen && (chosen.core === core || chosen.home === core || chosen.reached?.has(core));
      if (ring) {
        round(pen, x, y, this.tile, this.tile, this.tile * 0.09);
        pen.strokeStyle = c.blue;
        pen.lineWidth = chosen.core === core || chosen.home === core ? 2.5 : 1.75;
        pen.stroke();
      }
    }
    pen.globalAlpha = 1;

    // neurons, grouped by layer so that the pen changes colour only a few times
    const byLayer = new Map();
    f.coreOf.forEach((core, neuron) => {
      const to = this.seatOf(f, neuron, places[core]);
      let at = to;
      if (p < 1) {
        const from = this.seatOf(before, neuron, this.corner(before.position[before.coreOf[neuron]]));
        at = [mix(from[0], to[0], p), mix(from[1], to[1], p)];
      }
      const layer = layerOf[neuron];
      if (!byLayer.has(layer)) byLayer.set(layer, []);
      byLayer.get(layer).push([at, core, neuron]);
    });
    for (const [layer, dots] of byLayer) {
      const { color, shape } = layers[layer];
      for (const [strength, wanted] of near ? [[0.35, false], [1, true]] : [[1, null]]) {
        pen.globalAlpha = strength;
        pen.beginPath();
        for (const [at, core] of dots) if (wanted === null || near.has(core) === wanted) shapeAt(pen, shape, ...at, this.dot);
        if (shape === "ring") [pen.strokeStyle, pen.lineWidth] = [color, Math.max(0.8, this.dot * 0.36)], pen.stroke();
        else (pen.fillStyle = color), pen.fill();
      }
    }
    pen.globalAlpha = 1;

    // the neuron under the pointer and its targets
    if (chosen?.neuron !== undefined) {
      const spot = (neuron) => this.seatOf(f, neuron, places[f.coreOf[neuron]]);
      pen.strokeStyle = c.blue;
      pen.lineWidth = Math.max(1.2, this.dot * 0.42);
      pen.beginPath();
      for (const t of chosen.targets) {
        const [x, y] = spot(t);
        pen.moveTo(x + this.dot * 1.45, y);
        pen.arc(x, y, this.dot * 1.45, 0, 7);
      }
      pen.stroke();
      const [x, y] = spot(chosen.neuron);
      pen.beginPath();
      pen.arc(x, y, this.dot * 1.9, 0, 7);
      pen.fillStyle = c.blue;
      pen.fill();
      pen.strokeStyle = "#fff";
      pen.stroke();
    }
  }

  bundles(pen, f, color) {
    pen.strokeStyle = color;
    pen.lineCap = "round";
    const line = (from, to, messages) => {
      pen.lineWidth = Math.max(messages * this.scale, 0.8);
      pen.beginPath();
      pen.moveTo(...from);
      pen.lineTo(...to);
      pen.stroke();
    };
    for (const [x, y, down, messages] of f.stretches) line(this.router([x, y]), this.router(down ? [x, y + 1] : [x + 1, y]), messages);
    f.position.forEach((at, core) => {                  // from the crossing into the core
      if (this.drag?.core === core || !f.load[core]) return;
      const [x, y] = this.router(at), inset = this.gutter / 2 + this.tile * 0.06;
      line([x, y], [x + inset, y + inset], Math.min(f.load[core], (this.gutter * 0.6) / this.scale));
    });
  }

  stroke(pen, r, color, width) {
    pen.strokeStyle = color;
    pen.lineWidth = width;
    pen.lineCap = pen.lineJoin = "round";
    pen.beginPath();
    pen.moveTo(...r.points[0]);
    for (let i = 1; i < r.points.length - 1; i++) pen.arcTo(...r.points[i], ...r.points[i + 1], Math.min(5, this.gutter * 0.2));
    pen.lineTo(...r.points.at(-1));
    pen.stroke();
  }

  // The input port: an arrow from outside, on the nearest edge of the grid
  arrow(pen, port, c) {
    const { grid } = this.data;
    const [x, y] = this.router(port);
    const right = this.left + grid[0] * this.pitch + this.gutter, bottom = this.top + grid[1] * this.pitch + this.gutter;
    const [dx, dy] = { left: [1, 0], right: [-1, 0], top: [0, 1], bottom: [0, -1] }[edgeOf(port, grid)];
    const edge = [dx ? (dx > 0 ? this.left : right) : x, dy ? (dy > 0 ? this.top : bottom) : y];
    const s = Math.min(8, this.gutter * 0.42 + 3);
    pen.strokeStyle = pen.fillStyle = c.ink;
    pen.lineWidth = 2;
    pen.beginPath();
    pen.moveTo(edge[0] - dx * 20, edge[1] - dy * 20);
    pen.lineTo(edge[0] - dx * 5, edge[1] - dy * 5);
    pen.stroke();
    pen.beginPath();
    pen.moveTo(edge[0] + dx * 1, edge[1] + dy * 1);
    pen.lineTo(edge[0] - dx * s * 1.3 - dy * s * 0.7, edge[1] - dy * s * 1.3 - dx * s * 0.7);
    pen.lineTo(edge[0] - dx * s * 1.3 + dy * s * 0.7, edge[1] - dy * s * 1.3 + dx * s * 0.7);
    pen.fill();
  }

  // ---------------------------------------------------------------- pointing

  // What is at this point: a neuron, a core, or nothing
  pick(x, y) {
    const f = this.frame;
    for (let core = 0; core < f.position.length; core++) {
      const [cx, cy] = this.corner(f.position[core]);
      if (x < cx || y < cy || x > cx + this.tile || y > cy + this.tile) continue;
      const column = Math.floor((x - cx - this.inside.x) / this.cell);
      const row = Math.floor((y - cy - this.inside.y) / this.cell);
      const seat = row * this.columns + column;
      const hit = column >= 0 && column < this.columns && row >= 0 && this.cell >= 5;
      return { core, neuron: hit ? f.members[core][seat] : undefined };
    }
    return null;
  }

  focusNeuron(neuron) {
    const f = this.frame;
    const home = f.coreOf[neuron];
    const targets = this.reach ? this.reach(neuron) : [];
    const reached = new Set(targets.map((t) => f.coreOf[t]));
    const own = reached.delete(home);
    const routes = [...reached].map((to) => ({ from: home, to, messages: 0, a: f.position[home], b: f.position[to], row: 0, column: 0 }));
    for (const r of routes) this.trace(r);
    this.focus = { neuron, home, targets, reached, own, routes, cores: [home, ...reached], began: performance.now() };
    this.dirty = true;
  }

  focusCore(core) {
    const partners = new Map();
    let sends = 0, receives = 0;
    for (const [from, to, messages] of this.frame.links) {
      if (from === core) sends += messages;
      if (to === core) receives += messages;
      if (from === core) partners.set(to, (partners.get(to) || 0) + messages);
      if (to === core && from >= 0) partners.set(from, (partners.get(from) || 0) + messages);
    }
    const ranked = [...partners].sort((a, b) => b[1] - a[1]);
    this.focus = { core, sends, receives, partners: ranked, cores: [core, ...ranked.map((x) => x[0])] };
    this.dirty = true;
  }

  clearFocus() {
    if (!this.focus) return;
    this.focus = null;
    this.dirty = true;
  }
}

// The side of the grid on which the arrow of the input port is drawn
function edgeOf(port, grid) {
  return port[0] === 0 ? "left" : port[0] === grid[0] - 1 ? "right" : port[1] === 0 ? "top" : "bottom";
}

function round(pen, x, y, w, h, r) {
  pen.beginPath();
  pen.roundRect(x, y, w, h, r);
}

function shapeAt(pen, shape, x, y, r) {
  if (shape === "square") pen.rect(x - r * 0.9, y - r * 0.9, r * 1.8, r * 1.8);
  else if (shape === "diamond") {
    const d = r * 1.25;
    pen.moveTo(x, y - d);
    pen.lineTo(x + d, y);
    pen.lineTo(x, y + d);
    pen.lineTo(x - d, y);
    pen.closePath();
  } else {
    pen.moveTo(x + r, y);
    pen.arc(x, y, r, 0, 7);
  }
}

// Connections arrive as one bit per pair. Returns a function: neuron -> its targets
function decodeConnections(blocks, neurons) {
  if (!blocks) return null;
  const rows = new Array(neurons);
  for (const block of blocks) {
    const bytes = Uint8Array.from(atob(block.bits), (ch) => ch.charCodeAt(0));
    const stride = Math.ceil(block.width / 8);
    for (let i = 0; i < block.count; i++) rows[block.from + i] = { bytes, at: i * stride, block };
  }
  return (neuron) => {
    const { bytes, at, block } = rows[neuron];
    const out = [];
    for (let i = 0; i < block.width; i++) if (bytes[at + (i >> 3)] & (128 >> (i & 7))) out.push(block.low + i);
    return out;
  };
}

function reducedMotion() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

// ------------------------------------------------------------------ the component around it

function make(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attributes)) {
    if (key.startsWith("on")) node[key] = value;
    else if (value !== undefined) node.setAttribute(key, value);
  }
  node.append(...children);
  return node;
}

class View {
  constructor(root) {
    this.root = root;
    this.box = make("div", { class: "chip" });
    root.append(this.box);
    this.frameLoop = this.frameLoop.bind(this);
    this.sizes = new ResizeObserver(() => {
      if (this.chip && this.chip.canvas.clientWidth !== this.chip.width) this.chip.resize();
    });
    this.seen = new IntersectionObserver(([entry]) => {
      this.visible = entry.isIntersecting;
      if (this.visible) this.wake();
    });
    this.sizes.observe(this.box);
    this.seen.observe(this.box);
  }

  update(data) {
    if (data.id === this.id) return;                     // the same result again, keep what the visitor is looking at
    const old = this.id;
    this.id = data.id;
    this.data = data;
    this.t = data.text;
    this.stopReplay();
    this.box.replaceChildren();
    this.canvas = make("canvas", { role: "img", "aria-label": this.t.canvas, tabindex: data.mode === "show" ? undefined : "0" });
    ({ show: () => this.buildShow(), map: () => this.buildMap(), game: () => this.buildGame() })[data.mode]();
    this.chip = new Chip(this.canvas, data, data.mode === "map" ? data.frames.length - 1 : data.first || 0);
    if (data.mode === "map") {
      this.listen();
      this.refresh();
      // a new result opens with the simple rule and glides to the hop-aware mapping
      if (data.frames.length > 1 && !reducedMotion()) {
        this.chip.index = 0;
        this.refresh();
        clearTimeout(this.opening);
        this.opening = setTimeout(() => this.go(data.frames.length - 1), old === undefined ? 900 : 700);
      }
    }
    if (data.mode === "game") this.startGame();
    document.fonts?.load(`500 12px ${MONO}`).then(() => (this.chip.dirty = true));
    this.wake();
  }

  wake() {
    if (this.running || !this.visible) return;
    this.running = true;
    requestAnimationFrame(this.frameLoop);
  }

  frameLoop(now) {
    if (!this.visible || !this.box.isConnected) {
      this.running = false;
      return;
    }
    if (this.chip.canvas.clientWidth && this.chip.canvas.clientWidth !== this.chip.width) this.chip.resize();
    this.chip.draw(now);
    requestAnimationFrame(this.frameLoop);
  }

  stop() {
    this.sizes.disconnect();
    this.seen.disconnect();
    this.visible = false;
    clearTimeout(this.opening);
    this.stopReplay();
  }

  // ---------------------------------------------------------------- Home

  buildShow() {
    this.box.append(this.canvas);
  }

  // ---------------------------------------------------------------- Map

  buildMap() {
    const { frames } = this.data;
    const t = this.t;
    const last = frames.length - 1;
    this.tabs = [[0, t.simple], [last, t.loop]].map(([index, label]) =>
      make("button", { type: "button", role: "radio", onclick: () => { this.stopReplay(); this.go(index); } }, label));
    const all = make("input", { type: "checkbox" });
    all.onchange = () => {
      this.chip.all = all.checked;
      this.chip.lay();
      this.chip.dirty = true;
    };
    const move = make("input", { type: "checkbox" });
    move.checked = true;
    move.onchange = () => (this.chip.moving = move.checked);
    this.box.append(
      make("div", { class: "top" },
        make("div", { class: "tabs", role: "radiogroup", "aria-label": t.which }, ...this.tabs),
        make("div", { class: "options" }, make("label", {}, all, t.all), make("label", {}, move, t.moving))),
      this.canvas);
    this.hint = matchMedia("(hover: none)").matches ? t.hintTouch : t.hint;
    this.info = make("p", { class: "info", "aria-live": "polite" }, this.hint);
    this.box.append(this.info);

    if (frames.length > 2 && frames[0].position.length > 1) {      // with one core there is nothing to replay
      const step = (d) => () => { this.stopReplay(); this.go(Math.min(last, Math.max(0, this.chip.index + d))); };
      this.back = make("button", { type: "button", class: "round", "aria-label": t.back, onclick: step(-1) }, "‹");
      this.next = make("button", { type: "button", class: "round", "aria-label": t.next, onclick: step(1) }, "›");
      this.play = make("button", { type: "button", class: "play", onclick: () => (this.replay ? this.stopReplay() : this.startReplay()) }, t.play);
      this.curve = make("div", { class: "curve" });
      this.box.append(make("div", { class: "replay" }, this.back, this.play, this.next, this.curve));
    }
    this.box.append(this.legend());
  }

  legend() {
    const { layers, layerOf } = this.data;
    const used = [...new Set(layerOf)].sort((a, b) => a - b);
    const keys = used.map((i) => {
      const dot = make("canvas", { width: 28, height: 28, "aria-hidden": "true" });
      const pen = dot.getContext("2d");
      pen.beginPath();
      shapeAt(pen, layers[i].shape, 14, 14, 8.5);
      if (layers[i].shape === "ring") [pen.strokeStyle, pen.lineWidth] = [layers[i].color, 3], pen.stroke();
      else (pen.fillStyle = layers[i].color), pen.fill();
      const name = layers[i].name;
      return make("span", {}, dot, name[0].toUpperCase() + name.slice(1));
    });
    const { legend, legendPort, legendRoute } = this.t;
    const words = [legend, this.data.port ? legendPort : "", legendRoute].filter(Boolean).join(" ");
    return make("div", { class: "legend" }, make("div", { class: "keys" }, ...keys), make("p", {}, words));
  }

  go(index) {
    this.chip.show(index);
    this.pinned = null;
    this.info.textContent = this.hint;
    this.refresh();
  }

  refresh() {
    const { frames } = this.data;
    const { index } = this.chip;
    const last = frames.length - 1;
    this.tabs.forEach((tab, i) => tab.setAttribute("aria-checked", index === (i ? last : 0)));
    if (!this.curve) return;
    this.back.disabled = index === 0;
    this.next.disabled = index === last;
    this.play.textContent = this.replay ? this.t.stop : this.t.play;
    this.drawCurve();
  }

  // Energy after every round. Click a point to see that mapping.
  drawCurve() {
    const { frames, colors: c } = this.data;
    const { index } = this.chip;
    const W = 320, H = 74, left = 14, right = 14, top = 22, bottom = 18;
    const low = Math.min(...frames.map((f) => f.energy)), high = Math.max(...frames.map((f) => f.energy));
    const x = (i) => left + (i / (frames.length - 1)) * (W - left - right);
    const y = (e) => top + (1 - (e - low) / (high - low || 1)) * (H - top - bottom);
    const svg = (tag, attributes, words) => {
      const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
      if (words !== undefined) node.textContent = words;
      return node;
    };
    const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": this.t.curve });
    const line = frames.slice(1).map((f, i) => `${i ? "L" : "M"}${x(i + 1)} ${y(f.energy)}`).join("");
    chart.append(svg("path", { d: `M${x(0)} ${y(frames[0].energy)}L${x(1)} ${y(frames[1].energy)}`, stroke: c.muted, "stroke-width": 1.5, "stroke-dasharray": "3 4", fill: "none" }));
    chart.append(svg("path", { d: line, stroke: c.blue, "stroke-width": 2, fill: "none", "stroke-linejoin": "round" }));
    frames.forEach((f, i) => {
      const here = i === index;
      const dot = svg("circle", { cx: x(i), cy: y(f.energy), r: here ? 5.5 : 4, fill: i ? c.blue : c.muted, stroke: c.paper, "stroke-width": 2 });
      const hit = svg("rect", { x: x(i) - 22, y: 0, width: 44, height: H, fill: "transparent", class: "hit" });
      hit.onclick = () => { this.stopReplay(); this.go(i); };
      const anchor = i === 0 ? "start" : i === frames.length - 1 ? "end" : "middle";
      const labelX = i === 0 ? x(i) - 8 : i === frames.length - 1 ? x(i) + 8 : x(i);
      if (here) chart.append(svg("text", { x: labelX, y: y(f.energy) - 9, "text-anchor": anchor, class: "value" }, `${amount(f.energy)} pJ`));
      if (i === 0 || i === frames.length - 1 || here) {
        const near = !here && Math.abs(index - i) === 1 && frames.length > 4 && index !== 0 && index !== frames.length - 1;
        if (!near) chart.append(svg("text", { x: labelX, y: H - 3, "text-anchor": anchor, class: here ? "name here" : "name" }, f.label));
      }
      chart.append(dot, hit);
    });
    this.curve.replaceChildren(chart);
  }

  startReplay() {
    const last = this.data.frames.length - 1;
    const first = Math.min(1, last);
    this.replay = true;
    if (this.chip.index !== first) this.go(first);
    const step = () => {
      if (this.chip.index >= last) return this.stopReplay();
      this.go(this.chip.index + 1);
      this.timer = setTimeout(step, GLIDE + HOLD);
    };
    this.timer = setTimeout(step, GLIDE + HOLD);
    this.refresh();
  }

  stopReplay() {
    clearTimeout(this.timer);
    clearTimeout(this.opening);
    if (!this.replay) return;
    this.replay = false;
    this.refresh();
  }

  listen() {
    const canvas = this.canvas;
    const point = (event) => {
      const box = canvas.getBoundingClientRect();
      return this.chip.pick(event.clientX - box.left, event.clientY - box.top);
    };
    canvas.onpointermove = (event) => {
      if (this.chip.glide) return;
      const hit = point(event);
      canvas.style.cursor = hit ? "pointer" : "default";
      if (hit?.neuron !== undefined) {
        if (this.chip.focus?.neuron !== hit.neuron) this.aboutNeuron(hit.neuron);
      } else this.rest();
    };
    canvas.onpointerleave = () => this.rest();
    canvas.onclick = (event) => {
      const hit = point(event);
      this.pinned = hit && this.pinned !== hit.core ? hit.core : null;
      if (event.pointerType === "touch" && hit?.neuron !== undefined) {       // a finger cannot hover
        this.pinned = null;
        this.aboutNeuron(hit.neuron);
      } else this.rest();
    };
    canvas.onkeydown = (event) => {
      const cores = this.chip.frame.position.length;
      if (event.key === "Escape") this.pinned = null;
      else if (event.key === "ArrowRight" || event.key === "ArrowDown") this.pinned = ((this.pinned ?? -1) + 1) % cores;
      else if (event.key === "ArrowLeft" || event.key === "ArrowUp") this.pinned = ((this.pinned ?? cores) - 1 + cores) % cores;
      else return;
      event.preventDefault();
      this.rest();
    };
  }

  // Back to the core that was clicked, or to nothing
  rest() {
    if (this.pinned === null || this.pinned === undefined) {
      this.chip.clearFocus();
      this.info.textContent = this.hint;
    } else if (this.chip.focus?.core !== this.pinned) this.aboutCore(this.pinned);
  }

  aboutNeuron(neuron) {
    const { t, data } = this;
    this.chip.focusNeuron(neuron);
    const { targets, reached, own } = this.chip.focus;
    const rate = data.rates[neuron];
    const rare = rate < 0.005 && Math.max(...data.rates) > 0.1;        // in other units, the number itself says more
    const values = {
      neuron: neuron + data.firstNeuron, layer: data.layers[data.layerOf[neuron]].name, rate: amount(rate),
      targets: targets.length, cores: reached.size + (own ? 1 : 0), messages: reached.size,
    };
    const words = [fill(rate === 0 ? t.silent : rare ? t.rare : t.neuron, values)];
    if (!this.chip.reach) words.push(t.tooMany);
    else if (!targets.length) words.push(t.noTargets);
    else {
      words.push(fill(targets.length === 1 ? t.oneTarget : values.cores === 1 ? t.targetsOneCore : t.targets, values));
      if (own) words.push(t.ownCore);
      words.push(fill(values.messages === 0 ? t.noMessage : values.messages === 1 ? t.oneMessage : t.messages, values));
    }
    this.info.textContent = words.join(" ");
  }

  aboutCore(core) {
    const { t, data } = this;
    this.chip.focusCore(core);
    const { sends, receives, partners } = this.chip.focus;
    const members = this.chip.frame.members[core];
    const count = new Map();
    for (const n of members) count.set(data.layerOf[n], (count.get(data.layerOf[n]) || 0) + 1);
    const layers = [...count].map(([layer, n]) => fill(t.fromLayer, { n, layer: data.layers[layer].name })).join(", ");
    const words = [fill(t.core, { core, held: members.length, limit: data.perCore, layers }),
                   fill(t.traffic, { sends: amount(sends), receives: amount(receives) })];
    if (partners.length) {
      const top = partners.slice(0, 2).map(([other, messages]) => fill(t.partner, { other, messages: amount(messages) }));
      words.push(fill(t.partners, { list: top.join(t.and) }));
    }
    this.info.textContent = words.join(" ");
  }

  // ---------------------------------------------------------------- Can you beat it?

  buildGame() {
    const t = this.t;
    this.mine = make("strong", { class: "number" });
    this.best = make("strong", { class: "number" });
    this.message = make("p", { class: "info", "aria-live": "polite" }, t.gameHint);
    this.reveal = make("button", { type: "button", class: "plain", onclick: () => this.showOptimiser() }, t.reveal);
    const again = make("button", { type: "button", class: "plain", onclick: () => this.startGame() }, t.again);
    this.box.append(
      make("div", { class: "score" }, make("span", {}, t.yours, " ", this.mine), make("span", {}, t.optimiser, " ", this.best)),
      this.canvas, this.message, make("div", { class: "buttons" }, this.reveal, again));
    this.canvas.style.touchAction = "none";
    this.canvas.onpointerdown = (event) => this.pickUp(event);
    this.canvas.onpointermove = (event) => this.dragTo(event);
    this.canvas.onpointerup = this.canvas.onpointercancel = () => this.drop();
    this.canvas.onkeydown = (event) => this.gameKeys(event);
  }

  startGame() {
    const chip = this.chip;
    this.start ??= this.data.frames[0].position.map((p) => [...p]);
    if (this.startId !== this.id) [this.startId, this.start] = [this.id, this.data.frames[0].position.map((p) => [...p])];
    chip.moving = false;
    chip.index = 0;
    chip.glide = null;
    chip.drag = null;
    chip.frame.position = this.start.map((p) => [...p]);
    chip.mostEver = 0;
    this.moves = 0;
    this.revealed = false;
    this.reveal.disabled = false;
    this.message.textContent = this.t.gameHint;
    chip.lay();
    chip.mostEver = 1.15 * Math.max(...chip.frame.stretches.map((s) => s[3]), 1e-9);      // one scale for the whole game
    chip.lay();
    chip.dirty = true;
    this.count();
  }

  energy(position) {
    return energyOf(this.data.frames[0].links, position, this.data.port, this.data.cost);
  }

  count() {
    this.mine.textContent = `${amount(this.energy(this.chip.frame.position))} pJ`;
    this.best.textContent = this.revealed ? `${amount(this.energy(this.data.frames[1].position))} pJ` : "?";
  }

  cellAt(event) {
    const box = this.canvas.getBoundingClientRect();
    const { left, top, gutter, pitch } = this.chip;
    const cell = [event.clientX - box.left - left, event.clientY - box.top - top].map((v) => Math.floor((v - gutter / 2) / pitch));
    return cell.every((v, i) => v >= 0 && v < this.data.grid[i]) ? cell : null;
  }

  pickUp(event) {
    if (this.revealed || this.chip.glide) return;
    const cell = this.cellAt(event);
    const core = cell && this.chip.frame.position.findIndex((p) => p[0] === cell[0] && p[1] === cell[1]);
    if (core === null || core < 0) return;
    this.canvas.setPointerCapture(event.pointerId);
    const box = this.canvas.getBoundingClientRect();
    const [x, y] = this.chip.corner(this.chip.frame.position[core]);
    this.hold = { core, before: this.chip.frame.position.map((p) => [...p]), dx: event.clientX - box.left - x, dy: event.clientY - box.top - y };
    this.chip.drag = { core, at: [x, y] };
    this.chip.dirty = true;
  }

  dragTo(event) {
    if (!this.hold) {
      this.canvas.style.cursor = this.revealed ? "default" : "grab";
      return;
    }
    const box = this.canvas.getBoundingClientRect();
    this.canvas.style.cursor = "grabbing";
    this.chip.drag.at = [event.clientX - box.left - this.hold.dx, event.clientY - box.top - this.hold.dy];
    const cell = this.cellAt(event);
    if (cell) this.put(this.hold.core, cell, this.hold.before);
    this.chip.dirty = true;
  }

  // Move a core to a cell. If the cell is taken, the two cores swap.
  put(core, cell, before) {
    const position = before.map((p) => [...p]);
    const other = position.findIndex((p) => p[0] === cell[0] && p[1] === cell[1]);
    if (other >= 0) position[other] = [...before[core]];
    position[core] = cell;
    this.chip.frame.position = position;
    this.chip.lay();
    this.chip.dirty = true;
    this.count();
  }

  drop() {
    if (!this.hold) return;
    const { core, before } = this.hold;
    const now = this.chip.frame.position[core];
    if (hops(now, before[core])) this.moves += 1;
    this.hold = this.chip.drag = null;
    this.chip.dirty = true;
    this.message.textContent = this.moves === 1 ? this.t.oneMove : this.moves ? fill(this.t.moves, { n: this.moves }) : this.t.gameHint;
  }

  // Arrow keys move the chosen core, Tab-like keys N and P choose another one
  gameKeys(event) {
    if (this.revealed) return;
    const cores = this.chip.frame.position.length;
    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    if (event.key === "n" || event.key === "p") {
      this.chosen = ((this.chosen ?? -1) + (event.key === "n" ? 1 : cores - 1)) % cores;
      this.chip.focusCore(this.chosen);
    } else if (step && this.chosen !== undefined) {
      const at = this.chip.frame.position[this.chosen];
      const cell = [at[0] + step[0], at[1] + step[1]];
      if (cell.some((v, i) => v < 0 || v >= this.data.grid[i])) return;
      this.put(this.chosen, cell, this.chip.frame.position);
      this.moves += 1;
      this.chip.focusCore(this.chosen);
      this.message.textContent = this.moves === 1 ? this.t.oneMove : fill(this.t.moves, { n: this.moves });
    } else return;
    event.preventDefault();
  }

  showOptimiser() {
    const mine = this.energy(this.chip.frame.position);
    const best = this.energy(this.data.frames[1].position);
    this.revealed = true;
    this.reveal.disabled = true;
    this.chip.clearFocus();
    this.count();
    const gap = mine - best;
    const same = Math.abs(gap) < best / 1000;
    this.message.textContent = fill(same ? this.t.tied : gap > 0 ? this.t.lost : this.t.won,
      { gap: amount(Math.abs(gap)), percent: amount(Math.abs(gap / mine) * 100) });
    this.chip.lay();
    this.chip.show(1);
  }
}

const views = new WeakMap();

export default function render({ data, parentElement }) {
  if (!views.has(parentElement)) views.set(parentElement, new View(parentElement));
  views.get(parentElement).update(data);
  return () => {
    views.get(parentElement)?.stop();
    views.delete(parentElement);
  };
}
